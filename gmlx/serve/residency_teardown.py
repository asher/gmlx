"""The residency pool's teardown of the entries it took out."""

from __future__ import annotations

import atexit
import contextlib
import threading
import time

from gmlx.stream.installs import streaming_owner as _streaming_owner

from .residency_build import _clear_table_step
from .residency_types import (SEGMENT_KIND, _Entry, _Scratch, _build_scratch,
                              _log)
from .residency_workers import _holds_worker

# How long the server's stop and the process's exit wait, together, for
# the splits that still send their UNLOADs: one deadline, set by the first
# of the two to wait, after which the links of the closes still sending
# are hung up. It fits the cluster's share of gmlx serve stop's 15 s.
CLOSE_WAIT_S = 2.0
# How long a close whose links were hung up gets to end.
_HUNG_UP_JOIN_S = 0.5
# The threads of those closes and their splits, by the id of the split.
_CLOSES: dict = {}
_CLOSES_LOCK = threading.Lock()
_AT_EXIT: list = []
# The deadline the stop or the exit set and the closes in flight then, as
# (deadline, ids). It holds only while one of those closes is in flight.
_DEADLINE: list = []


class _Teardown:
    """Teardown of the entries the pool took out, with no _lock held."""

    def close_splits(self, timeout_s: float = CLOSE_WAIT_S, *,
                     shutdown: bool = True) -> bool:
        """At the server's stop: close every split the pool holds, so each
        follower frees its layers at once, and wait up to ``timeout_s``
        for those closes and any a teardown began (:func:`end_split_closes`);
        False when one was still sending, and its links were hung up. A
        closed split's entry drains: no request takes it, and it is torn
        down once its last one ends. With ``shutdown=False``, leaves
        ``_splits_closed`` unchanged so non-split requests keep serving."""
        with self._lock:
            if shutdown:
                self._splits_closed = True
            self._cancel_rehomes()
            splits = []
            for run in self._rehome_runs.values():
                kept = run.kept
                if kept is not None and not kept.taken:
                    run.kept = None
                    splits.append(kept)
            for e in self._entries.values():
                if e.split is None or e.split.closed:
                    continue
                splits.append(e.split)
                if not e.draining:
                    e.draining = True
                    self._retire_if_drained(e)
            if splits:
                self._publish()
        for split in splits:
            close_split_soon(split)
        return end_split_closes(timeout_s)

    def _teardown_all(self, torn: list, released: list) -> None:
        """Tear down the entries taken out of the pool, with no _lock held:
        every one is tried, and the first failure raises after. Each one's
        bytes leave the tearing count once its teardown ends, an image
        entry's once its pipeline's release ends. An exit past the loop,
        such as an interrupt, leaves the rest untried, and their waiters
        wake all the same."""
        first = None
        try:
            while torn:
                entry = torn.pop(0)
                try:
                    self._teardown(entry, released)
                except Exception as e:  # noqa: BLE001 - raised after the rest
                    _log.warning("teardown of %s failed", entry.model_path,
                                 exc_info=True)
                    first = first or e
                finally:
                    # An image entry's bytes went with its pipeline. A
                    # draining entry's teardown, by any path, counts as a
                    # release: the turns and loads that wait for its room
                    # wake.
                    with self._lock:
                        n, entry.tearing = entry.tearing, 0
                        if entry.kind == SEGMENT_KIND:
                            self._seg_tearing = max(0, self._seg_tearing - n)
                        self._torn(entry.kind if entry.is_image else None, n)
                        if entry.draining:
                            self._releases += 1
                            self._idle.notify_all()
        finally:
            if torn:
                with self._lock:
                    for entry in torn:
                        n, entry.tearing = entry.tearing, 0
                        if entry.kind == SEGMENT_KIND:
                            self._seg_tearing = max(0, self._seg_tearing - n)
                        self._torn(entry.kind if entry.is_image else None, n)
                        entry.gone.set()
                    if any(e.draining for e in torn):
                        self._releases += 1
                        self._idle.notify_all()
        if first is not None:
            raise first

    def _discard_failed_build(self, cache_key, model_path, scratch) -> None:
        """Tear down what a failed build left in its scratch: the stock
        cache entry, the feeders, the pin. A build that fails after the
        stock load (a kv policy refusal) otherwise leaves a whole model
        resident behind the exception. Best-effort."""
        mc = scratch.model_cache
        if not hasattr(mc, "get") or mc.get("model") is None:
            return
        entry = _Entry(cache_key=cache_key, model_path=model_path,
                       model_cache=scratch.model_cache,
                       response_generator=scratch.response_generator,
                       apc_manager=scratch.apc_manager)
        scratch.model_cache = {}
        scratch.response_generator = None
        scratch.apc_manager = None
        try:
            self._teardown(entry)
        except Exception:
            _log.warning("failed build teardown skipped", exc_info=True)

    def _teardown(self, entry: _Entry, released=None):
        """Tear ``entry`` down. An image entry's pipeline goes to
        ``released``, which the caller hands to :meth:`_release_images`
        once it drops ``_lock``: the release waits on its worker, and
        a collection there can finalize a hold whose release takes
        ``_lock``. Called with no _lock held. ``gone`` is set however it
        ends, so a caller that waits on it is never left waiting."""
        try:
            self._hit("teardown")
            if entry.is_image:
                pipe, entry.pipeline = entry.pipeline, None
                # The bytes it counts as tearing go with the pipeline.
                item, entry.tearing = (entry.kind, pipe, entry.tearing), 0
                if released is None:
                    self._release_images([item])
                else:
                    released.append(item)
                return
            if entry.kind == SEGMENT_KIND:
                self._teardown_segment(entry)
                return
            self._teardown_chat(entry)
        finally:
            entry.gone.set()

    @contextlib.contextmanager
    def _teardown_window(self, released: list, which=None):
        """The worker reservation and the build lock for a teardown of the
        idle entries ``which(entry)`` picks, under _lock (every idle one
        when None): only their workers are held. An
        image entry busy when the reservation was decided can be idle and
        torn down under the lock: without the worker held, its pipeline is
        released after the lock drops, as a release would queue on the
        worker behind a reservation that waits on the lock."""
        try:
            with self._worker_for(teardown=which), self._build_lock:
                try:
                    yield
                finally:
                    held = [r for r in released if _holds_worker(r[0])]
                    released[:] = [r for r in released
                                   if not _holds_worker(r[0])]
                    self._release_images(held)
        finally:
            self._release_images(released)

    def _teardown_chat(self, entry: _Entry):
        from . import bridge_vlm as _serving

        split, entry.split = entry.split, None
        if split is not None:
            # Its UNLOADs go out on a thread of their own: a teardown holds
            # the build lock, and a follower's reply never waits on it.
            close_split_soon(split)

        # Drop any stashed in-memory MTP drafter for this path, or its weights
        # stay referenced after the model is gone.
        _serving.drop_mtp_stash(entry.model_path)
        _clear_table_step(entry.model_path)
        # Capture the expert prefetcher before the stock unload empties
        # model_cache; it holds one open fd per GGUF shard and nothing else
        # closes it (repeated load/unload cycles would creep toward EMFILE).
        owner = _streaming_owner(entry.model_cache.get("model"))
        _prefetcher = getattr(owner, "_kq_prefetcher", None)
        # Same for the prefill feeder: shard fds + staging pools + ~GBs of
        # host ring slots that must not outlive the model.
        _feeder = getattr(owner, "_kq_feeder", None)
        # And the decode feeder: its mlocked wired arena (a large fraction of
        # RAM on hybrid over-RAM MoE models), read pool, and shard fds sit in
        # a feeder<->module reference cycle, so refcounting alone won't
        # reclaim them before the next model sizes its own arena.
        _decode_feeder = getattr(owner, "_kq_decode_feeder", None)
        if _decode_feeder is not None:
            from gmlx.memory.reclaim import unregister_arena

            unregister_arena(_decode_feeder)
        from gmlx.memory.peaks import forget_model
        from gmlx.memory.reclaim import unregister_apc, unregister_spec_prefix_of

        forget_model(entry.model_cache.get("model"))
        unregister_spec_prefix_of(entry.model_cache.get("model"))
        if entry.apc_manager is not None:
            unregister_apc(entry.apc_manager)
        # And the every-token weight pin: mlocked file-backed ranges, which
        # stay file-backed and so still read as reclaimable to vm_stat. The
        # next model's arena sizes against that snapshot, so an unreleased
        # pin is budget the next load believes it has.
        _weights_pin = getattr(owner, "_kq_weights_pin", None)
        _resident_holders = [
            m for m in (entry.model_cache.get("model"), owner)
            if getattr(m, "_kq_resident_arrays", None)
        ]
        scratch = _Scratch()
        scratch.response_generator = entry.response_generator
        scratch.model_cache = entry.model_cache
        scratch.apc_manager = entry.apc_manager
        token = _build_scratch.set(scratch)
        try:
            self._stock_unload()
        finally:
            _build_scratch.reset(token)
        # The stock unload only clear()s the APC's in-memory blocks; close() drains
        # and stops the disk writer thread so a reaped model doesn't leak a daemon
        # writer. The on-disk SSD-KV shards persist either way (close never deletes
        # them) - a later reload of this model warm-restores from them.
        # Best-effort: teardown runs every closer to completion; one failing
        # close must not leak the others' fds/arenas.
        for owner in (entry.apc_manager, _prefetcher, _feeder, _decode_feeder,
                      _weights_pin):
            close = getattr(owner, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception:
                _log.warning("teardown: %s close failed",
                             type(owner).__name__, exc_info=True)
        # A larger-than-RAM model leaves a page-cache remnant that taxes
        # whoever faults next (gmlx.stream.pagecache). Process exit sweeps it for
        # CLI runs; a long-lived server sweeps at eviction, before the next
        # model loads against the stale cache. No-op for in-RAM models.
        try:
            from gmlx.stream.pagecache import release_streaming_for
            release_streaming_for(entry.model_path)
        except Exception:  # noqa: S110 - page-cache sweep is advisory
            pass
        # Every eviction and reap funnels through here: drop this entry's
        # untracked-weights attributions so an evicted model stops taxing
        # headroom_bytes(). The registry forgets exactly the keys this
        # entry's build registered; bytes leave the estimate only at zero
        # owners, so a resident sibling sharing shards keeps them counted.
        from gmlx.gen.prefill_decay import forget_untracked_weights
        forget_untracked_weights(entry.cache_key)
        # The model modules sit in reference cycles (feeder<->module among
        # others) that refcounting cannot reclaim, and an idle server may not
        # run a gen-2 GC for a long time. The next load's preload_gate
        # re-measures headroom immediately, so a swap on a near-full box
        # defers against hundreds of GB of already-dead arrays unless the
        # cycles are collected here. A collection while this frame or the
        # entry still points at the model frees nothing (the closer loop's
        # last bound method alone pins the feeder and, through it, every
        # expert weight): drop every reference first, then collect.
        for m in _resident_holders:
            try:
                import mlx_kquant as kq

                if getattr(kq, "residency_erase", None):
                    for a in m._kq_resident_arrays:
                        kq.residency_erase(a)
                    kq.residency_commit()
            except Exception:
                _log.warning("teardown: residency erase failed; the wired "
                             "accounting may be stale", exc_info=True)
            m._kq_resident_arrays = None
        entry.model_cache = {}
        entry.response_generator = None
        entry.apc_manager = None
        del scratch, owner, close, _prefetcher, _feeder, _decode_feeder
        del _weights_pin
        m = None
        del m, _resident_holders
        import gc
        gc.collect()
        # A generator of this model the collection found unclosed marked
        # its throttle; nothing of this model ticks again to drop it.
        from gmlx.memory.policy import drop_gone_throttles

        drop_gone_throttles()


def _close_split(split) -> None:
    """Unload a torn-down split's remote segments and close its links."""
    try:
        split.close()
    except Exception:  # noqa: BLE001 - the thread's end
        _log.warning("cluster: the remote segments of a split did not unload",
                     exc_info=True)


def close_split_soon(split) -> threading.Thread:
    """Close ``split`` on a thread of its own, which the server's stop
    and the process's exit wait for up to CLOSE_WAIT_S in all
    (:func:`end_split_closes`): each follower then frees the layers at
    once, as an UNLOAD asks, where a link that only drops leaves them for
    the follower's keep time. A split already closing keeps its thread."""
    key = id(split)

    def run() -> None:
        try:
            _close_split(split)
        finally:
            with _CLOSES_LOCK:
                _CLOSES.pop(key, None)
                if not _CLOSES:
                    _DEADLINE.clear()

    with _CLOSES_LOCK:
        got = _CLOSES.get(key)
        if got is not None:
            return got[0]
        if not _AT_EXIT:
            _AT_EXIT.append(atexit.register(end_split_closes))
        t = threading.Thread(target=run, daemon=True, name="gmlx-split-close")
        # Snapshot hops before starting t so Prepared.close() clearing self.hops
        # cannot hide stuck links from end_split_closes() during shutdown.
        hops = tuple(getattr(split, "hops", ()))
        # Started under the lock: a wait never joins a thread not started.
        _CLOSES[key] = (t, split, hops)
        t.start()
    return t


def wait_split_closes(timeout_s: float = CLOSE_WAIT_S) -> bool:
    """Wait up to ``timeout_s`` for the split closes in flight; False when
    one is still sending."""
    return _wait_until(time.monotonic() + timeout_s)


def _wait_until(end: float) -> bool:
    while True:
        with _CLOSES_LOCK:
            pending = [entry[0] for entry in _CLOSES.values()]
        if not pending:
            return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        pending[0].join(left)


def end_split_closes(timeout_s: float = CLOSE_WAIT_S) -> bool:
    """At the server's stop and at the process's exit: wait for the split
    closes in flight until one deadline, ``timeout_s`` from the first of
    these calls, then hang up the links of the closes still sending, so
    each ends at once and its follower frees the layers at its keep time.
    A later call while one of them is still in flight waits only what is
    left of that deadline. False when a close was still sending at the
    deadline."""
    with _CLOSES_LOCK:
        if not _CLOSES:
            _DEADLINE.clear()
            return True
        if not _DEADLINE or not (_DEADLINE[0][1] & _CLOSES.keys()):
            # No deadline yet, or every close it was set for has ended: a
            # close begun since gets a deadline of its own.
            _DEADLINE[:] = [(time.monotonic() + timeout_s, set(_CLOSES))]
        end = _DEADLINE[0][0]
    if _wait_until(end):
        return True
    with _CLOSES_LOCK:
        pending = list(_CLOSES.values())
    for _t, split, hops in pending:
        seen_hops: set = set()
        for hop in (*hops, *getattr(split, "hops", ())):
            if id(hop) in seen_hops:
                continue
            seen_hops.add(id(hop))
            try:
                hop.link.close("this Mac's server stops")
            except Exception:  # noqa: BLE001 - the stop goes on
                _log.debug("cluster: a split's link did not close", exc_info=True)
    _wait_until(time.monotonic() + _HUNG_UP_JOIN_S)
    return False
