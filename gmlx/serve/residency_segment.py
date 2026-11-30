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
"""

from __future__ import annotations

import os

from .residency_types import SEGMENT_KIND, SegmentNoRoom, _Entry, _victim_order


def _peer_room(e: _Entry) -> bool:
    """Whether a segment's load may count ``e`` as room: any idle entry
    that is not pinned, this Mac's own models too. Idle segments go
    first (``_victim_order``), so a rule of idle segments only changes
    here."""
    return not e.pinned and e.busy == 0


class _Segments:
    """The pool's side of the segments other Macs place here."""

    def _segment_room(self, incoming: int, model_path) -> None:
        """Under _lock: raise SegmentNoRoom unless the idle entries a
        segment's load may take (``_peer_room``), in the evictors' order,
        make ``incoming`` bytes fit the budget and the count cap. Evicts
        nothing."""
        held = self._resident_bytes()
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
        count that grows on a segment the pool no longer holds."""
        with self._lock:
            if delta > 0 and not self._in_pool(entry):
                return False
            entry.busy = max(0, entry.busy + int(delta))
            if delta < 0:
                if entry.busy == 0:
                    self._clock += 1
                    entry.seq = self._clock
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
