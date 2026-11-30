"""The residency pool's segments: layers of a split model that another Mac
placed here.

A segment is a pool entry of its own kind (``SEGMENT_KIND``) on the chat
build path. The pool prices it at the tensors of its layers plus the KV
room its load names, gates it as it gates a model of this Mac, and evicts
it: an idle segment goes before any idle model of this Mac. Unlike this
Mac's own models it never overcommits the budget; a segment that the
idle entries cannot make room for is refused, and nothing is evicted for
it. Its host (``gmlx.cluster.host.SegmentHost``) loads it, runs its ops
and tears it down, each on the segment's own thread.

A segment is busy while its links hold live request caches; the host
counts them into ``busy``. While a link holds it, it has no idle TTL;
once the last link drops, the reaper may unload it after the time its
host keeps it.

A load of this Mac's own that the idle entries cannot make room for
drains busy segments, least recently used first, when they can make it:
each is marked ``draining``, its links' replies carry the DRAINING flag,
and it is torn down the moment its last live cache goes. The load waits
for that with no lock held, up to ``drain_wait_s``, and then takes the
normal path; a segment past the limit keeps draining, so a retry finds
the room. An acquire for a draining entry's key waits for its teardown
and builds fresh; a draining segment's own load is refused.

The memory governor takes idle segments too, for its peer bytes
(``gmlx.cluster.memory``): each leaves the pool at once and tears down on
a thread of its own under the build lock, and its bytes count in
``shed_segment_bytes`` until that teardown ends.
"""

from __future__ import annotations

import os
import threading
import time

from .residency_types import (SEGMENT_KIND, SegmentNoRoom, _Drained, _Entry,
                              _log, _victim_order)


def _sheddable(e: _Entry) -> bool:
    """Whether the governor may take ``e`` for its peer bytes: an idle
    segment that is not draining."""
    return (e.kind == SEGMENT_KIND and e.busy == 0 and not e.draining
            and not e.pinned)


def _names(entries) -> str:
    """The segments ``entries`` by file and layer range, for a log line."""
    return ", ".join(f"{os.path.basename(str(e.model_path))} layers "
                     f"{e.cache_key[3]}-{e.cache_key[4]}" for e in entries)


def _peer_room(e: _Entry) -> bool:
    """Whether a segment's load may count ``e`` as room: any idle entry
    that is not pinned, this Mac's own models too. Idle segments go
    first (``_victim_order``), so a rule of idle segments only changes
    here."""
    return not e.pinned and e.busy == 0


class _Segments:
    """The pool's side of the segments other Macs place here."""

    # Seconds a load waits for the segments it drains; None reads the
    # cluster config's default.
    drain_wait_s: float | None = None
    # The bytes of the segments the governor took whose teardown runs.
    _shed_tearing: int = 0
    # The bytes of this Mac's loads that drained segments, from the mark
    # until each reaches the eviction or gives up: a segment's load counts
    # them as held, so the room a drain frees stays its load's.
    _drain_held: int = 0

    def _drain_wait_limit(self) -> float:
        if self.drain_wait_s is not None:
            return float(self.drain_wait_s)
        from gmlx.config import ClusterCfg

        return float(ClusterCfg.drain_wait_s)

    def _not_draining(self, entry: _Entry) -> None:
        """Under _lock, at an acquire's lookup that found ``entry``: a
        draining segment is refused, and a draining entry of this Mac's
        raises ``_Drained``, which the acquire waits out with no lock
        held."""
        if not entry.draining:
            return
        if entry.kind == SEGMENT_KIND:
            raise SegmentNoRoom(
                f"the layers of {os.path.basename(str(entry.model_path))} on "
                "this Mac are draining for a load of its own")
        raise _Drained(entry.gone)

    def _drain_for(self, incoming: int) -> list:
        """Under _lock: the busy segments a load of ``incoming`` bytes must
        drain, each marked ``draining``. The walk is the evictors': the
        idle entries ``_evict_for_room`` takes, in its order, under the
        same ``_over_capacity``, and a load the pool empties for fits, as
        it loads alone there; then the busy segments, least recently used
        first, which among busy ones is the one busy the longest, until
        the load fits. Empty, with none marked, when the idle entries make
        the room or the busy segments cannot."""
        held = self._resident_bytes()
        count = len(self._entries)

        def fits() -> bool:
            return count == 0 or not self._over_capacity(incoming, held, count)

        for e in sorted((e for e in self._entries.values()
                         if not e.pinned and e.busy == 0),
                        key=_victim_order):
            if fits():
                return []
            held -= self._entry_bytes(e)
            count -= 1
        if fits():
            return []
        drain = []
        for e in sorted((e for e in self._entries.values()
                         if e.kind == SEGMENT_KIND and e.busy > 0),
                        key=_victim_order):
            drain.append(e)
            held -= self._entry_bytes(e)
            count -= 1
            if fits():
                break
        else:
            return []
        for e in drain:
            e.draining = True
        return drain

    def _drain_wait(self, incoming: int, model_path) -> int:
        """Drain the busy segments a load of ``incoming`` bytes needs the
        room of, and wait for their teardowns with no lock held, up to
        ``drain_wait_s``. Past it the load takes the normal path and they
        keep draining. Returns the bytes it holds in ``_drain_held``, which
        the caller lets go with ``_drain_done``."""
        with self._lock:
            drain = self._drain_for(incoming)
            if not drain:
                return 0
            self._drain_held += incoming
            self._publish()
        names = _names(drain)
        _log.info("draining %d busy segment(s) of other Macs to fit %.1f GB "
                  "of %s: %s", len(drain), incoming / 1e9,
                  os.path.basename(str(model_path)), names)
        self._hit("draining")
        limit = self._drain_wait_limit()
        deadline = time.monotonic() + limit
        for e in drain:
            if not e.gone.wait(max(0.0, deadline - time.monotonic())):
                _log.warning(
                    "segments still draining after %.0f s; %s loads on the "
                    "normal path and they keep draining: %s", limit,
                    os.path.basename(str(model_path)), names)
                break
        return incoming

    def _drain_done(self, held: int) -> None:
        """Under _lock: a load that drained reached the eviction or gave
        up; the room it held is anyone's again."""
        self._drain_held -= held

    def _retire_if_drained(self, entry: _Entry) -> None:
        """Under _lock, once a segment's use falls to 0: a draining one is
        torn down now, on a thread of its own, as the build lock it waits
        for may be held."""
        if (entry.kind == SEGMENT_KIND and entry.draining and entry.busy == 0
                and self._in_pool(entry)):
            threading.Thread(target=self._retire_drained, args=(entry,),
                             daemon=True, name="gmlx-segment-drained").start()

    def _retire_drained(self, entry: _Entry) -> None:
        """``retire_draining`` on a thread of its own. A teardown that
        fails logged its traceback; this adds one line."""
        try:
            self.retire_draining(entry)
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the drained segment of %s did not tear down: %s",
                         os.path.basename(str(entry.model_path)), e)

    def mark_draining(self, entry: _Entry) -> None:
        """Mark ``entry`` draining: no acquire returns it from now on, and
        one for its key waits for its teardown. For a split entry whose
        follower drains its segment."""
        with self._lock:
            entry.draining = True
            self._publish()

    def retire_draining(self, entry: _Entry) -> bool:
        """Tear draining ``entry`` down once it has no live use, under the
        build lock as every teardown is. False when it is not draining,
        not in the pool or still in use. Its waiters wake however the
        teardown ends."""
        released: list = []
        torn: list = []
        with self._teardown_window(released, lambda e: e is entry):
            try:
                with self._lock:
                    if (not entry.draining or not self._in_pool(entry)
                            or self._live_count(entry, ignore_retained=True)):
                        return False
                    self._detach(entry, torn)
                    self._publish()
            finally:
                self._teardown_all(torn, released)
        return True

    def idle_segment_bytes(self) -> int:
        """The bytes of the idle segments the governor may take, as of
        ``figures``: read with no lock, as the governor runs on an engine
        thread. ``shed_segments`` checks each one again under the lock."""
        return sum(self._entry_bytes(e) for e in self.figures.entries
                   if _sheddable(e))

    def shed_segment_bytes(self) -> int:
        """The bytes of the segments ``shed_segments`` took whose teardown
        has not ended."""
        return self._shed_tearing

    def shed_segments(self, want: int) -> int:
        """Take idle segments out of the pool, least recently used first,
        until their bytes cover ``want``, for the governor. Each tears down
        on a thread of its own, under the build lock as every teardown is,
        and its bytes count in ``shed_segment_bytes`` until that ends; the
        caller never waits for the build lock. Returns the bytes taken."""
        if want <= 0:
            return 0
        taken: list = []
        with self._lock:
            got = 0
            for e in sorted((e for e in self._entries.values()
                             if _sheddable(e)), key=_victim_order):
                if got >= want:
                    break
                self._detach(e, taken)
                got += e.tearing
            if not taken:
                return 0
            sizes = [(e, e.tearing) for e in taken]
            self._shed_tearing += got
            self._publish()
        names = _names(taken)
        _log.info("memory governor: evicting %d idle segment(s) of other "
                  "Macs, %.1f GB: %s", len(taken), got / 1e9, names)
        for e, n in sizes:
            threading.Thread(target=self._shed_teardown, args=(e, n),
                             daemon=True, name="gmlx-segment-shed").start()
        return got

    def _shed_teardown(self, entry: _Entry, nbytes: int) -> None:
        """Tear down a segment ``shed_segments`` took, under the build lock,
        and take its bytes off ``shed_segment_bytes`` however that ends."""
        released: list = []
        try:
            with self._teardown_window(released, lambda e: e is entry):
                self._teardown_all([entry], released)
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the segment of %s the memory governor took did not "
                         "tear down: %s",
                         os.path.basename(str(entry.model_path)), e)
        finally:
            with self._lock:
                self._shed_tearing -= nbytes

    def _segment_room(self, incoming: int, model_path) -> None:
        """Under _lock: raise SegmentNoRoom unless the idle entries a
        segment's load may take (``_peer_room``), in the evictors' order,
        make ``incoming`` bytes fit the budget and the count cap beside the
        room the drains of this Mac's loads hold for them. Evicts
        nothing."""
        held = self._resident_bytes() + self._drain_held
        count = len(self._entries)
        for e in sorted((e for e in self._entries.values() if _peer_room(e)),
                        key=_victim_order):
            if not self._over_capacity(incoming, held, count):
                return
            held -= self._entry_bytes(e)
            count -= 1
        if not self._over_capacity(incoming, held, count):
            return
        bound = (f"the {self._budget / 1e9:.1f} GB budget" if self._budget
                 else "the model count cap")
        raise SegmentNoRoom(
            f"the layers of {os.path.basename(str(model_path))} priced at "
            f"{incoming / 1e9:.1f} GB do not fit {bound} beside "
            f"{held / 1e9:.1f} GB of models in use or pinned; nothing was "
            "evicted for them")

    def _build_segment(self, cache_key, model_path, footprint, *, ttl=None,
                       build_spec=None) -> _Entry:
        """Gate the segment's bytes, then load its layers on a thread of its
        own. A gate's refusal is SegmentNoRoom. What the load registers as
        untracked weight bytes is the entry's, as a chat build's is: its
        teardown forgets them, and so does a load that fails."""
        from gmlx.cluster.host import SegmentHost
        from gmlx.gen.prefill_decay import (forget_untracked_weights,
                                            set_untracked_weights_owner)

        try:
            self._gate(footprint, model_path)
        except RuntimeError as e:
            raise SegmentNoRoom(str(e)) from e
        host = SegmentHost(build_spec)
        # The window reaches the segment's thread as a chat build's reaches
        # the engine's; the build lock keeps one open at a time.
        set_untracked_weights_owner(cache_key)
        try:
            host.load()
        except BaseException:
            try:
                host.stop()
            finally:
                forget_untracked_weights(cache_key)
            raise
        finally:
            set_untracked_weights_owner(None)
        return self._new_entry(cache_key, model_path, footprint, ttl,
                               kind=SEGMENT_KIND, segment=host)

    def _teardown_segment(self, entry: _Entry) -> None:
        """Stop the segment's host: it ends the ops it has queued, then
        drops its caches and layers on its own thread, and this waits for
        that. Its untracked weight bytes leave the estimate however the
        stop ends."""
        from gmlx.gen.prefill_decay import forget_untracked_weights

        host = entry.segment
        try:
            if host is not None:
                host.stop()
        finally:
            forget_untracked_weights(entry.cache_key)

    def segment_rows(self, entry: _Entry, delta: int) -> bool:
        """Count ``delta`` more live request caches on segment ``entry``. A
        segment with any is busy, and no evictor takes it. The count's
        fall to 0 is the segment's last use, which orders the idle
        segments the evictors take. False, with nothing counted, for a
        count that grows on a segment the pool no longer holds. A draining
        segment's fall to 0 tears it down, on a thread of its own."""
        with self._lock:
            if delta > 0 and not self._in_pool(entry):
                return False
            entry.busy = max(0, entry.busy + int(delta))
            if delta < 0:
                if entry.busy == 0:
                    self._clock += 1
                    entry.seq = self._clock
                    self._retire_if_drained(entry)
                self._releases += 1
                self._idle.notify_all()
        return True

    def segment_link(self, entry: _Entry, delta: int, keep_s: float) -> None:
        """A link attached to (``delta`` 1) or left (-1) segment ``entry``.
        While any link holds it the segment has no idle TTL. Once none
        does, the reaper may unload it ``keep_s`` after, so a link that
        comes back meanwhile finds its layers loaded."""
        with self._lock:
            host = entry.segment
            host.links = max(0, host.links + int(delta))
            if host.links:
                entry.ttl = None
            else:
                entry.ttl = keep_s
                entry.last_access = self._time_fn()

    def unload_segment(self, entry: _Entry) -> bool:
        """Tear segment ``entry`` down now, when it is idle and no link
        holds it, as the last link's UNLOAD asks. It tears down under the
        build lock, as every teardown does, so no load's gate measures
        while it frees, and on its own thread, which this waits for.
        False when it stays."""
        released: list = []
        torn: list = []
        with self._teardown_window(released, lambda e: e is entry):
            try:
                with self._lock:
                    host = entry.segment
                    if (not self._in_pool(entry) or entry.busy
                            or (host is not None and host.links)):
                        return False
                    self._detach(entry, torn)
                    self._publish()
            finally:
                self._teardown_all(torn, released)
        return True
