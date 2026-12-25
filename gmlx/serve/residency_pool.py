"""The residency pool's core: entries, ledgers, load, unload and the idle reaper."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

import gmlx.load.loadlog as loadlog
from gmlx.cluster.errors import NeedsPeers, SplitDeferred, SplitYielded
from gmlx.memory.policy import DrainDeferred, LoadDeferred, _defer
from gmlx.stream import table_hold as _table_hold
from .residency_build import _clear_table_step
from .residency_footprint import (_decode_feeder_of, _gguf_footprint_bytes,
                                  _plain_footprint, _prefill_feeder_of,
                                  _ring_room, _streaming_footprint,
                                  text_adapter_bytes)
from .residency_rehome import _Rebuild, _RehomeCancelled
from .residency_segment import _dead_segment, _names
from .residency_types import (IMAGE_KIND, SEGMENT_KIND, STORE, VIDEO_KIND,
                              ClusterSplitReloadError, ModelBusyError,
                              ReloadTimeoutError, _STOCK_IMAGE_KINDS,
                              _WORKER_KINDS, _WORKER_ORDER, _Drained,
                              _DrainWait, _Entry, _Figures, _Ledger, _log,
                              _Rehoming, _ReloadGate, _Reloading,
                              _mine, _victim_order, building_split,
                              drained_raises, profile_label, rehoming,
                              rehoming_whole)
from .residency_workers import _holds_worker


class _ColdWait:
    """In-flight split-make wait handle carrying only the drain-wait seconds
    spent by the owning cold load (never weight or remote segment load time)."""

    def __init__(
        self,
        drain_box: list[tuple[float, float | None]] | None = None,
    ) -> None:
        self._ev = threading.Event()
        self._drain_box = drain_box if drain_box is not None else [(0.0, None)]

    @property
    def drain_spent(self) -> float:
        done, since = self._drain_box[0]
        if since is not None:
            return done + max(0.0, time.monotonic() - since)
        return done

    @drain_spent.setter
    def drain_spent(self, value: float) -> None:
        self._drain_box[0] = (float(value), None)

    def wait(self, timeout: float | None = None) -> bool:
        return self._ev.wait(timeout)

    def set(self) -> None:
        self._ev.set()

    def is_set(self) -> bool:
        return self._ev.is_set()


def _wait_cold(wait_ev: _ColdWait | threading.Event) -> float:
    """Wait for an in-flight cold load with no load timeout and return only
    the drain-wait seconds spent during the wait."""
    d0 = float(getattr(wait_ev, "drain_spent", 0.0))
    t0 = time.monotonic()
    wait_ev.wait()
    waited = max(0.0, time.monotonic() - t0)
    d1 = float(getattr(wait_ev, "drain_spent", 0.0))
    return min(waited, max(0.0, d1 - d0))


class _CoalesceRetry(Exception):
    """Another thread is already making a split for this cache_key (or has
    cached it); wait on ``event`` if set and retry ``_acquire``."""

    def __init__(self, event: _ColdWait | threading.Event | None):
        super().__init__()
        self.event = event


class _PoolCore:
    """Entries, ledgers, cold load, eviction, unload and the idle reaper."""

    def __init__(
        self,
        proxy,
        stock_get,
        stock_unload,
        budget_bytes,
        pinned_paths,
        *,
        max_models=None,
        footprint_fn=_gguf_footprint_bytes,
        time_fn=None,
        in_flight_fn=None,
        image_fns=None,
        video_fns=None,
    ):
        self._proxy = proxy
        self._stock_get = stock_get
        self._stock_unload = stock_unload
        # (footprint, load, release) of an image entry, each taking what
        # the pool holds: the spec, the spec, a one-item list with the
        # pipeline. Injectable so eviction across kinds tests on the CPU.
        self._image_fns = image_fns
        self._video_fns = video_fns
        # Primary bound: total resident weight bytes. Secondary (optional) bound:
        # model count. ``max_models=None`` means bytes alone govern.
        self._budget = max(0, int(budget_bytes))
        self._max = None if max_models is None else max(1, int(max_models))
        self._footprint_fn = footprint_fn
        # Wall clock for idle-TTL accounting + the server-wide in-flight reader the
        # reaper gates on (both injectable so the reaper is testable without a GPU).
        self._time_fn = time_fn or time.monotonic
        self._in_flight_fn = in_flight_fn
        self._pinned_paths = set(pinned_paths or ())
        # A softer tier than a pin: paths kept resident through the idle-TTL reaper
        # but still LRU-evictable under memory pressure (see reap_idle vs
        # _evict_for_room). Mutated at runtime by set_keep (the /v1/keep route).
        self._keep_paths: set = set()
        self._entries: "OrderedDict[tuple, _Entry]" = OrderedDict()
        self._lock = threading.RLock()
        self._build_lock = threading.Lock()
        self._clock = 0
        # The footprint of the cold build in flight, counted resident from
        # its room check to its insert, and the model it loads.
        self._building = 0
        self._loading: str | None = None
        # A turn that waits for a chat model in use to go idle waits here;
        # release() notifies it.
        self._idle = threading.Condition(self._lock)
        self._releases = 0
        # The bytes of the victims taken out of the pool whose teardown,
        # or pipeline release, runs, and of the upload bodies admitted and
        # not put yet.
        self._tearing = 0
        self._incoming = 0
        # The tearing bytes of the pipelines each worker kind releases.
        self._tearing_kind = dict.fromkeys(_WORKER_KINDS, 0)
        # The running count of the tearing bytes each worker kind freed.
        self._freed_kind = dict.fromkeys(_WORKER_KINDS, 0)
        # Injectable for tests: the measured room; an entry's LoRA figures
        # ({request key: bytes}, own bytes) from its caches; the shed of an
        # entry's request LoRA bytes and of the idle uploads, each returning
        # the bytes it let go; the uploads' bytes, one int read with no
        # lock; the Retry-After of a turn's 503, which bounds its waits.
        self._headroom_fn: Callable[[], Any] | None = None
        self._lora_figures: Callable[[Any], Any] | None = None
        self._lora_shed: Callable[..., int] | None = None
        self._store_shed: Callable[[int, tuple], int] | None = None
        self._store_live: Callable[[], int] | None = None
        self._retry_fn: Callable[[], int] | None = None
        # A test's hook on a ledger's bytes past its booking.
        self.overrun_hook: Callable[[str, int], None] | None = None
        # A test's pause at a named point of a turn or a cold build, and
        # its check at each teardown and measure.
        self._seam = None
        self.figures = _Figures(budget=self._budget)
        # This Mac's side of the splits it coordinates
        # (gmlx.cluster.prepare.Splits), set while the cluster runs.
        self.splits = None
        self._splits_closed = False
        # By entry key, the re-homes in a row that found the whole model
        # short or ended split again, which double its wait, and the time
        # of the last (``rehome_idle``).
        self._rehome_misses: dict = {}
        # By entry key, the re-homes running, each with the event its end
        # sets (``_rehome_pending``).
        self._rehomes: dict = {}
        self._rehome_runs: dict = {}
        # Coalesce concurrent cold split preparations on the same cache_key so
        # a second request waits for the first instead of re-planning against
        # the first load's in-flight follower _building reservation.
        self._cold_events: dict = {}
        # Active in-place adapter reloads keyed by cache_key -> _ReloadGate.
        self._reloading: dict[tuple, _ReloadGate] = {}
        # Process-lifetime preload holds registered via mark_retained(), kept
        # so re-home transfers them onto the replacement entry and forced
        # teardowns prune stale holds.
        self._retained_holds: list = []
        # The check a held table's failed drop starts (``_refit_tables``).
        self._refit: threading.Thread | None = None
        _table_hold.on_drop_failed(self._table_drop_failed)

    # public
    def acquire(self, model_path, adapter_path, model_kind, *,
                ttl=None, cache_key_extra=(), env=None, build_spec=None,
                loaded_as=None, attaching: bool = False) -> _Entry:
        """The entry for the key, resident or built now, with one more
        in-flight reference for the caller to :meth:`release`. A draining
        entry is never returned, and the acquire never waits for its
        teardown: the caller may hold the entry itself, as a warmed route's
        resolve holds the warm's, and the teardown waits for every hold.
        It is the retryable ``DrainDeferred``, on an event loop or off it.
        Where ``drained_raises`` is set, the caller holds nothing: it gets
        ``_Drained``, waits for the teardown and builds fresh. A draining
        segment is refused (``SegmentNoRoom``). An acquire of a model
        whose re-home runs waits for that re-home to end, with no lock
        held and no limit of its own, and looks again
        (``_rehome_pending``)."""
        while True:
            try:
                return self._acquire(model_path, adapter_path, model_kind, ttl=ttl,
                                     cache_key_extra=cache_key_extra, env=env,
                                     build_spec=build_spec, loaded_as=loaded_as,
                                     attaching=attaching)
            except _Rehoming as r:
                self._hit("rehome-wait")
                r.done.wait()
            except _Reloading:
                self._hit("reloading")
                if drained_raises.get():
                    raise
                name = os.path.basename(str(model_path))
                raise DrainDeferred(
                    f"model load deferred: {name} is reloading adapters. "
                    "Retry shortly.") from None
            except _Drained as d:
                self._hit("drained")
                if drained_raises.get():
                    raise
                name = os.path.basename(str(model_path))
                if d.why:
                    raise DrainDeferred(
                        f"model load deferred: {name} is torn down: a hop of its split "
                        f"broke ({d.why}). Retry: the next load plans the split "
                        "again.") from None
                raise DrainDeferred(
                    f"model load deferred: {name} is draining for a load on another "
                    "Mac it is split across. Retry when it is unloaded.") from None

    def _acquire(self, model_path, adapter_path, model_kind, *,
                 ttl=None, cache_key_extra=(), env=None, build_spec=None,
                 loaded_as=None, attaching: bool = False) -> _Entry:
        # ``cache_key_extra`` (a model's load_signature) distinguishes two ids
        # backed by the same GGUF but loaded with different params (kv bits,
        # mmproj, drafter) - they become separate resident entries.
        cache_key = (model_path, adapter_path, model_kind) + tuple(cache_key_extra)
        # Every acquire returns with the entry's in-flight refcount incremented;
        # the caller pairs it with release() when the request finishes (the
        # pooled get_cached_model wraps it in a _BusyHold).
        # Fast path: already resident - never blocks on a cold build. A
        # segment whose thread has ended goes on the cold path, which
        # takes it out. A model whose re-home runs waits for it. When
        # another thread is already making a split for this cache_key, wait
        # for it to finish so concurrent cold requests do not race against
        # the follower's in-flight _building reservation.
        drain_spent = 0.0
        while True:
            with self._lock:
                entry = self._entries.get(cache_key)
                if entry is not None and not _dead_segment(entry):
                    self._not_draining(entry)
                    self._not_reloading(entry)
                    if ttl is not None:
                        entry.ttl = ttl          # latest acquire's TTL wins
                    self._touch(entry)
                    entry.busy += 1
                    if attaching:
                        entry.attaching += 1
                    self._publish()
                    return entry
                reload_gate = self._reloading.get(cache_key)
                if reload_gate is not None:
                    raise _Reloading(reload_gate)
                self._rehome_pending(cache_key)
                cold_map = getattr(self, "_cold_events", None)
                wait_ev = (cold_map.get(cache_key)
                           if (cold_map is not None and rehoming.get() is None)
                           else None)
            if wait_ev is not None:
                # Wait for the in-flight load to finish with no load timeout
                # (a large model load can exceed drain_wait_s with no drain);
                # carry forward only the drain time spent while waiting.
                drain_spent += _wait_cold(wait_ev)
                continue
            try:
                return self._acquire_cold(
                    cache_key, model_path, adapter_path, model_kind,
                    ttl=ttl, env=env, build_spec=build_spec,
                    loaded_as=loaded_as, drain_spent=drain_spent,
                    attaching=attaching)
            except _CoalesceRetry as retry:
                if retry.event is not None:
                    drain_spent += _wait_cold(retry.event)

    def _claim_split_make(
        self,
        cache_key,
        owned: list,
        drain_box: list[tuple[float, float | None]] | None = None,
    ) -> None:
        """Reserve ``cache_key`` in ``_cold_events`` before calling
        ``Splits.make`` so concurrent cold requests for the same model wait
        for this split instead of re-planning against the follower's in-flight
        ``_building`` footprint."""
        if owned[0] is not None or rehoming.get() is not None:
            return
        cold_map = getattr(self, "_cold_events", None)
        if cold_map is None:
            return
        with self._lock:
            entry = self._entries.get(cache_key)
            if entry is not None and not _dead_segment(entry):
                raise _CoalesceRetry(None)
            in_flight = cold_map.get(cache_key)
            if in_flight is not None:
                raise _CoalesceRetry(in_flight)
            ev = _ColdWait(drain_box)
            cold_map[cache_key] = ev
            owned[0] = ev

    def _acquire_cold(self, cache_key, model_path, adapter_path, model_kind, *,
                      ttl=None, env=None, build_spec=None, loaded_as=None,
                      drain_spent: float = 0.0,
                      attaching: bool = False) -> _Entry:
        if model_kind in _STOCK_IMAGE_KINDS:
            raise ValueError(f"model kind {model_kind!r} loads mlx-vlm's own "
                             f"image pipelines; gmlx loads {IMAGE_KIND!r}")
        # Cold path: one build at a time (bounds peak memory).
        file_bytes, incoming = self._price(model_path, model_kind, build_spec,
                                           env)
        if getattr(build_spec, "stream", None) == "experts":
            _log.info("streaming entry priced at %.1f GB resident of a %.1f GB file",
                      incoming / 1e9, file_bytes / 1e9)
        # Refuse an unloadable GGUF *before* evicting healthy residents for
        # room - a corrupt/unsupported file would otherwise cost every LRU
        # victim a full cold reload for a build that was never going to work.
        # Header-only, so the cost is milliseconds; the loader re-validates.
        if (model_kind not in _WORKER_KINDS and isinstance(model_path, str)
                and model_path.endswith(".gguf")
                and os.path.isfile(model_path)):
            from gmlx.load.preflight import preflight
            preflight(model_path)
            # An adapter the base cannot take is refused from the headers,
            # so it evicts nothing. A segment loads none.
            if model_kind != SEGMENT_KIND:
                from gmlx.load.adapter import adapter_load_refusal
                from gmlx.load.cvec import cvec_load_refusal
                effective = getattr(build_spec, "effective_adapters", None)
                adapter_load_refusal(
                    model_path, effective() if callable(effective) else ())
                effective_cv = getattr(
                    build_spec, "effective_control_vectors", None)
                cvec_load_refusal(
                    model_path, effective_cv() if callable(effective_cv) else ())
        # Image pipelines a post-build refit evicts. The worker reservation
        # was decided before the build, which may have seen them busy, so
        # they are released after the build lock drops: a reservation taken
        # since waits on that lock, and a release would queue behind it.
        late: list = []
        # The room the drains hold for this load until its eviction, in a
        # box its attempts and waits share.
        drained = [0]
        whole = incoming
        # The split this load may take, before any lock: under
        # cluster: always it is made now (after claiming _cold_events), and its
        # remote segments load. A refused make ends its own claim.
        prep = self._prepare_split(model_path, model_kind, build_spec, env)
        cold_ev: list = [None]
        own_drain: list[tuple[float, float | None]] = [(0.0, None)]
        token = None
        try:
            if prep is not None and not prep.tried:
                if prep.policy == "always":
                    with self._lock:
                        if self._splits_closed:
                            _defer("server is shutting down; retry shortly")
                    self._claim_split_make(cache_key, cold_ev, own_drain)
                    prep.offer_room = self.local_offer_bytes()
                    prep.splits.make(prep, None)
                else:
                    # A model that can never be resident here, dense or MoE,
                    # splits before any drain or eviction, which then cover
                    # only this Mac's share. One with no split to make goes on
                    # as it does without one.
                    why = self._wont_fit(model_path, file_bytes, env, build_spec)
                    if why is not None:
                        from .capacity import streamed_expert_bytes

                        with self._lock:
                            if self._splits_closed:
                                _defer("server is shutting down; retry shortly")
                        self._claim_split_make(cache_key, cold_ev, own_drain)
                        self._hit("split")
                        prep.streams_alone = bool(streamed_expert_bytes(model_path))
                        prep.offer_room = self.local_offer_bytes()
                        prep.splits.make(prep, why)
            if prep is not None and prep.ready:
                incoming = self._split_incoming(prep)
            token = building_split.set(prep)
            # Every wait of the load shares one deadline. A measure that
            # finds the room busy segments or peer snapshots hold takes it
            # and leaves the build lock and the worker reservation; the
            # load waits with no lock held and starts again. A MoE build
            # whose resident set does not fit leaves them the same way,
            # and the split is made with no lock held before it builds
            # again; the make spends none of the deadline. A split that
            # gives way to a Mac of a lower node id unloads its hops and
            # builds the model as it does without a cluster, as does one
            # made for the memory free now whose own gate defers.
            until = (time.monotonic() + max(0.0, self._drain_wait_limit() - drain_spent)
                     if drain_spent > 0 else None)
            with self._deadline_scope(until, spent=own_drain):
                while True:
                    try:
                        if prep is not None and prep.ready and prep.yielded is not None:
                            raise SplitYielded(prep.yielded)
                        return self._cold_load(
                            cache_key, model_path, adapter_path, model_kind,
                            file_bytes, incoming, ttl=ttl, env=env,
                            build_spec=build_spec, loaded_as=loaded_as,
                            drained=drained, late=late, attaching=attaching)
                    except _DrainWait as w:
                        self._wait_drain(w, incoming, model_path, drained,
                                         cache_key)
                    except NeedsPeers as w:
                        if prep is None:
                            # A re-home's whole load: its split forms
                            # again from the segments it kept.
                            raise
                        with self._lock:
                            if self._splits_closed:
                                _defer("server is shutting down; retry shortly")
                        self._claim_split_make(cache_key, cold_ev, own_drain)
                        self._hit("split")
                        t0 = time.monotonic()
                        prep.offer_room = self.local_offer_bytes()
                        prep.splits.make(prep, w.short, w.room_bytes)
                        self._extend_deadline(time.monotonic() - t0)
                        if prep.ready:
                            incoming = self._split_incoming(prep)
                    except SplitYielded:
                        prep.give_way()
                        incoming = whole
                    except SplitDeferred as w:
                        prep.fall_back(w.why)
                        incoming = whole
        finally:
            if token is not None:
                building_split.reset(token)
            try:
                if prep is not None:
                    prep.close()
            finally:
                try:
                    if drained[0]:
                        with self._lock:
                            self._drain_done(drained[0], cache_key)
                    self._release_images(late)
                finally:
                    if cold_ev[0] is not None:
                        with self._lock:
                            cold_map = getattr(self, "_cold_events", None)
                            if (cold_map is not None
                                    and cold_map.get(cache_key) is cold_ev[0]):
                                del cold_map[cache_key]
                        cold_ev[0].set()

    def _prepare_split(self, model_path, model_kind, build_spec, env):
        """The split a cold load of a chat model may take
        (``gmlx.cluster.prepare.Splits.prepare``), or None: no cluster, a
        worker kind or a segment. A re-home's whole load takes none, and
        the split it forms again is the one it closed, over the segments
        it kept loaded."""
        if model_kind in _WORKER_KINDS or model_kind == SEGMENT_KIND:
            return None
        run = rehoming.get()
        if run is not None:
            if run.forming:
                with self._lock:
                    if run.cancelled or self.splits is None or run.kept is None:
                        raise _RehomeCancelled("the cluster stopped while re-forming")
                    return run.kept
            return None
        splits = self.splits
        if splits is None:
            return None
        return splits.prepare(model_path, build_spec, env, defer_make=True)

    @staticmethod
    def _split_incoming(prep) -> int:
        """The bytes a split's build holds on this Mac: its own layers'
        weights, with the embedding and the head."""
        return int(prep.local.weight_bytes)

    def _wait_drain(self, w: _DrainWait, incoming: int, model_path,
                    drained: list, key=None) -> None:
        """With no lock held: a measure of the load took peer snapshots
        or drained busy segments. Hold the load's room for its eviction,
        as a budget drain does, and wait for the segments' teardowns up to
        its deadline. The snapshots taken are no wait: the next measure
        reads them as free while their drops run (``_coming_free``). The
        hold is one per cache key ``key`` (``_hold_drain``)."""
        with self._lock:
            self._hold_drain(key, incoming, drained)
        self._hit("drain-wait")
        if w.drain:
            names = _names(w.drain)
            _log.info("waiting for %d draining segment(s) of other Macs for "
                      "the measured room of %s: %s", len(w.drain),
                      os.path.basename(str(model_path)), names)
            self._wait_gone(w.drain, os.path.basename(str(model_path)), names)

    def _cold_load(self, cache_key, model_path, adapter_path, model_kind,
                   file_bytes, incoming, *, ttl, env, build_spec, loaded_as,
                   drained: list, late: list,
                   attaching: bool = False) -> _Entry:
        """One attempt at a cold load, from the budget drain to the insert.
        Raises _DrainWait out of the build lock and the worker reservation
        for :meth:`_acquire` to wait."""
        # A load of this Mac's own that needs the room of busy segments
        # another Mac placed here drains them, and waits for them with
        # no lock held, on every attempt up to its deadline. A re-home's
        # whole load takes room from nothing: it splits again first.
        if model_kind != SEGMENT_KIND:
            with self._lock:
                self._rehome_room(incoming, model_path)
            self._drain_wait(incoming, model_path, drained, cache_key)
        # A worker entry busy when the worker reservations are decided
        # can be idle at the eviction. Its release would queue on its
        # worker behind a reservation that waits on the build lock, so
        # that attempt evicts nothing and the next takes the
        # reservation of that entry's worker, and no other.
        force: frozenset = frozenset()
        from gmlx.stream.table_hold import loading

        for _attempt in range(len(_WORKER_ORDER) + 1):
            # A table a reclaim drops for the build reads its rows into
            # the row cache once the build ends (``loading``).
            if model_kind == SEGMENT_KIND:
                with self._lock:
                    reserve_est = self._segment_extra()
            else:
                reserve_est = 0
            with self._worker_for(model_kind, incoming=incoming,
                                  force=force, extra=reserve_est), \
                    self._build_lock, loading():
                released: list = []
                torn: list = []
                with self._lock:
                    built = cache_key in self._entries
                    if not built and model_kind == SEGMENT_KIND:
                        # A LOAD refused for room drops no table first.
                        self._segment_room(incoming, model_path)
                if not built:
                    self._reclaim_tables(incoming)
                reserved_build = False
                try:
                    with self._lock:
                        entry = self._entries.get(cache_key)
                        dead_seg = 0
                        if entry is not None and _dead_segment(entry):
                            # Its thread has ended: it goes with the
                            # victims, and the build makes it afresh.
                            self._detach(entry, torn)
                            dead_seg = entry.tearing
                            entry = None
                        if entry is not None:
                            # A draining entry's teardown takes the build
                            # lock: its waiter leaves it and the worker
                            # reservation before it waits.
                            self._not_draining(entry)
                            self._not_reloading(entry)
                            if ttl is not None:
                                entry.ttl = ttl
                            self._touch(entry)
                            entry.busy += 1
                            if attaching:
                                entry.attaching += 1
                            self._publish()
                            return entry
                        self._rehome_pending(cache_key)
                        if model_kind != SEGMENT_KIND:
                            self._rehome_room(incoming, model_path)
                        body_snap = self._body_bytes
                        is_seg = model_kind == SEGMENT_KIND
                        reserve = (self._segment_extra(body_bytes=body_snap,
                                                       exclude_tearing=dead_seg)
                                   if is_seg else 0)
                        fallback_budget = 0
                        eff_budget = self._segment_budget() if is_seg else self._budget
                        if not eff_budget and (
                                (is_seg and not getattr(self, "_explicit_budget", True))
                                or reserve > 0):
                            from gmlx.cluster.placement import local_room_bytes

                            fallback_budget = local_room_bytes()
                        missing = frozenset(
                            k for k in self._victim_kinds(
                                incoming, extra=reserve,
                                fallback_budget=fallback_budget,
                                segment=is_seg)
                            if not _holds_worker(k))
                        if missing:
                            force = force | missing
                            continue
                        if is_seg:
                            self._segment_room(
                                incoming, model_path,
                                body_bytes=body_snap,
                                fallback_budget=fallback_budget,
                                exclude_tearing=dead_seg)
                        self._drain_done(drained[0], cache_key)
                        drained[0] = 0
                        try:
                            self._evict_for_room(
                                incoming, model_path=model_path,
                                streaming=getattr(build_spec, "stream", None) == "experts",
                                torn=torn, extra=reserve,
                                fallback_budget=fallback_budget,
                                segment=is_seg)
                        finally:
                            self._publish()
                        self._hit("room")
                        # The build's room, in the hold that found it, so
                        # a LoRA turn cannot take it before the insert.
                        self._building = incoming
                        self._building_key = cache_key
                        self._loading = (loaded_as or
                                         os.path.basename(str(model_path)))
                        reserved_build = True
                        self._publish()
                    self._hit("roomed")
                    reserved_build = False
                finally:
                    # The victims go after _lock drops, under the
                    # build lock; a failure before build or during teardown
                    # releases the pipelines all the same and clears the
                    # build reservation.
                    teardown_failed = False
                    try:
                        self._teardown_all(torn, released)
                    except BaseException:
                        teardown_failed = True
                        raise
                    finally:
                        try:
                            if teardown_failed or reserved_build:
                                with self._lock:
                                    self._building = 0
                                    self._building_key = None
                                    self._loading = None
                                    self._publish()
                        finally:
                            self._release_images(released)
                inserted = False
                try:
                    prep_now = building_split.get()
                    if prep_now is not None and prep_now.ready:
                        with self._lock:
                            if self._splits_closed:
                                _defer("server is shutting down; retry shortly")
                    try:
                        entry = self._build(cache_key, model_path, adapter_path,
                                            model_kind, file_bytes, ttl=ttl, env=env,
                                            build_spec=build_spec)
                    except BaseException:
                        # Free the failed build before the lock drops: a waiting
                        # acquire gates on live memory next. A segment
                        # latched no table step; a model of the same file
                        # may have.
                        _collect_failed_build()
                        if model_kind != SEGMENT_KIND:
                            _clear_table_step(model_path)
                        raise
                    if entry.priced_up:
                        self._fit_repriced(entry, model_path, late)
                    # The id that built the entry names it for the process lifetime
                    # (a metrics label wants a name fixed per entry; aliases sharing
                    # the signature reuse this entry and keep the first name).
                    entry.loaded_as = loaded_as
                    prep = building_split.get()
                    if entry.split is None and prep is not None:
                        entry.gave_way_to = prep.gave_way_to
                    # The LoRA figures are read before the hold: no
                    # cache lock is taken inside it. Keep split watcher and
                    # rebuild wiring inside the same teardown guard so an
                    # interrupt after prep.taken = True still tears down entry.
                    try:
                        self._hit("inserting")
                        lora = self._new_ledger(entry)
                        if entry.split is not None:
                            self._watch_split(entry)
                            # Its acquire, which loads it whole once it fits,
                            # and its split's plan and price, which form it
                            # again when that load fails.
                            entry.rebuild = _Rebuild(
                                adapter_path=adapter_path, model_kind=model_kind,
                                extra=tuple(cache_key[3:]), env=env,
                                build_spec=build_spec, loaded_as=loaded_as,
                                prep=prep.template())
                    except BaseException:
                        self._teardown(entry, late)
                        raise
                    try:
                        with self._lock:
                            if entry.split is not None and self._splits_closed:
                                _defer("server is shutting down; retry shortly")
                            self._rehome_insert_check(model_path)
                            self._hit("insert")
                            entry.lora = lora
                            self._entries[cache_key] = entry
                            self._building = 0
                            self._building_key = None
                            self._loading = None
                            inserted = True
                            self._touch(entry)
                            self._rehome_carry(entry)
                            entry.busy += 1
                            if attaching:
                                entry.attaching += 1
                            self._publish()
                    except BaseException:
                        if not inserted:
                            self._teardown(entry, late)
                        raise
                    return entry
                finally:
                    if not inserted:
                        with self._lock:
                            self._building = 0
                            self._building_key = None
                            self._loading = None
                            self._publish()
        # Without a byte budget, only the count cap evicts.
        bound = (f"the {self._budget / 1e9:.1f} GB budget"
                 if self._budget else "the model count cap")
        _defer(
            f"model load deferred: {model_path} priced at "
            f"{incoming / 1e9:.1f} GB resident does not fit {bound} "
            "unless an idle image or video model is evicted, and its "
            "worker could not be held to release it. Retry when a slot "
            "frees.")
        raise AssertionError("unreachable: _defer raises")

    def _price(self, model_path, model_kind, build_spec, env,
               held: int | None = None) -> tuple:
        """(file bytes, resident bytes) of a cold load of ``model_path``: a
        worker kind's weights and activation reserve, a streamed model's
        every-token weights and arena beside ``held`` resident bytes (the
        pool's now when None, past the landed peer snapshots, which its
        eviction takes first), else the file less the tables read from
        it. A segment's are its layers' tensors and the KV room its load
        names."""
        if model_kind == SEGMENT_KIND:
            w = int(build_spec.weight_bytes)
            return w, w
        if model_kind in _WORKER_KINDS:
            # From the headers: a file that is no model of the kind is
            # refused here, before any eviction.
            file_bytes = incoming = int(self._kind_fn(model_kind, 0)(build_spec))
        else:
            file_bytes = incoming = self._footprint_fn(model_path)
        stream = getattr(build_spec, "stream", None)
        if stream == "experts":
            if held is None:
                with self._lock:
                    held = self._resident_bytes() - self._ready_snaps()
            incoming = _streaming_footprint(model_path, file_bytes, env,
                                            held_bytes=held)
        elif stream is None and model_kind not in _WORKER_KINDS:
            incoming = _plain_footprint(model_path, file_bytes, env)
        if model_kind not in _WORKER_KINDS:
            incoming += text_adapter_bytes(build_spec)
        return file_bytes, incoming

    def resident_chat_entry(self, model_path, signature) -> _Entry | None:
        """From ``figures`` with no lock: the resident chat entry built for
        ``model_path`` under ``signature`` (a load signature), or None. The
        entry may be mid-teardown."""
        for e in self.figures.entries:
            if (e.is_chat and str(e.model_path) == str(model_path)
                    and tuple(e.cache_key[3:]) == tuple(signature)):
                return e
        return None

    def load_entry(self, model_path, spec, env=None) -> _Entry:
        """For a route's check, from ``figures`` with no lock: the resident
        chat entry of ``model_path``, or one outside the pool at the bytes
        a cold load of it books."""
        f = self.figures
        for e in f.entries:
            if e.is_chat and str(e.model_path) == str(model_path):
                return e
        _file, price = self._price(model_path, "auto", spec, env,
                                   f.resident - f.snapshots_ready)
        return _Entry(cache_key=(model_path,), model_path=model_path,
                      footprint=int(price), loaded_as=getattr(spec, "id", None))

    def _fit_repriced(self, entry: _Entry, model_path, released) -> None:
        """The install streamed less than the header predicted, so the
        entry holds more than the budget admitted. Evict for the new price
        as for any build; when only pinned or busy models remain and it
        cannot fit, unload the new model and defer the request. The busy
        segments other Macs placed here that would make the room drain
        first, as for a load, so a retry finds it. Evicted image
        pipelines go to ``released`` for the caller to release outside
        the build lock."""
        torn: list = []
        try:
            try:
                # A table whose drop failed defers the request and
                # unloads the new model, as a fit that cannot evict does.
                self._reclaim_tables(entry.footprint - self._building)
                with self._lock:
                    # The build counts at its new price once, in this hold.
                    self._building = 0
                    self._rehome_room(entry.footprint, model_path)
                    try:
                        self._evict_for_room(entry.footprint,
                                             model_path=model_path,
                                             streaming=True, torn=torn)
                    except LoadDeferred:
                        drain = self._drain_for(entry.footprint)
                        if drain:
                            self._publish()
                            _log.info(
                                "draining %d busy segment(s) of other Macs "
                                "for the retry of %s at %.1f GB: %s",
                                len(drain), os.path.basename(str(model_path)),
                                entry.footprint / 1e9, _names(drain))
                        raise
                    self._building = entry.footprint
                    self._publish()
            finally:
                self._teardown_all(torn, released)
        except BaseException:
            try:
                self._teardown(entry)
            except Exception:
                _log.warning("repriced build teardown skipped",
                             exc_info=True)
            _collect_failed_build()
            raise

    def _hit(self, name: str) -> None:
        if self._seam is not None:
            self._seam(name)

    def _publish(self) -> None:
        """Rebind ``figures`` to what the pool holds now. Under _lock, at
        the end of each hold that changes the entries, a ledger, a booking,
        the build in flight or a pin."""
        es = tuple(self._entries.values())
        held = tuple(0 if e.lora is None else e.lora.held for e in es)
        pending = sum(e.lora.pending for e in es if e.lora is not None)
        self.figures = _Figures(
            budget=self._budget, entries=es, held=held,
            footprints=sum(e.footprint for e in es),
            lora=sum(held) + pending, building=self._building,
            tearing=self._tearing, incoming=self._incoming,
            snapshots=sum(e.snapshot_bytes for e in es),
            snapshots_ready=self._ready_snaps(),
            entry_snapshots=tuple(e.snapshot_bytes for e in es),
            takes=self._takes)

    def _read_lora(self, entry):
        """({request key: bytes}, own bytes) the LoRA caches of ``entry``
        hold now, or None for an entry without them. Each read takes its
        cache's lock: call with no pool lock."""
        if entry is STORE or not getattr(entry, "is_image", False):
            return None
        return (self._lora_figures or _default_lora_figures)(entry)

    def _new_ledger(self, entry):
        """The ledger of a new image or video entry, set from its caches,
        or None. Before the insert's hold."""
        figs = self._read_lora(entry)
        if figs is None:
            return None
        led = _Ledger(int(getattr(entry.pipeline, "lora_own_term", 0) or 0))
        led.set(figs)
        led.base = led.held
        return led

    def _in_pool(self, entry) -> bool:
        return self._entries.get(entry.cache_key) is entry

    def _entry_bytes(self, e) -> int:
        # A split's footprint, its share's layer costs, already counts a
        # table its share holds in memory, so a failed drop adds nothing.
        led = e.lora
        failed = 0 if e.split is not None else _failed_table_bytes(e)
        return (e.footprint + e.snapshot_bytes + failed
                + (0 if led is None else led.held + led.pending))

    def release(self, entry: _Entry) -> None:
        """Drop one in-flight reference taken by :meth:`acquire`. At zero the
        entry becomes LRU-evictable again, and a draining segment goes."""
        with self._lock:
            entry.busy = max(0, entry.busy - 1)
            self._retire_if_drained(entry)
            self._releases += 1
            self._idle.notify_all()

    def resident_adapter(self, model_path):
        """Adapter path of a resident entry for ``model_path`` (adapter
        inheritance), or None."""
        with self._lock:
            for entry in self._entries.values():
                if (entry.model_path == model_path
                        and entry.kind != SEGMENT_KIND):
                    return entry.cache_key[1]
        return None

    def _not_reloading(self, entry: _Entry) -> None:
        """Under _lock: fence new acquires while ``entry`` is undergoing an
        in-place adapter reload. A nested handler acquire whose request
        context already holds ``entry`` passes through without blocking."""
        gate = self._reloading.get(entry.cache_key)
        if gate is None:
            return
        from . import residency as _residency

        hold = _residency._active_hold.get()
        if hold is not None and getattr(hold, "_entry", None) is entry:
            return
        raise _Reloading(gate)

    @staticmethod
    def _live_count(entry: _Entry, ignore_retained: bool,
                    *, ignore_reload_pin: bool = False) -> int:
        if not ignore_retained:
            return entry.busy
        pin = entry.reload_pin if ignore_reload_pin else 0
        return max(0, entry.busy - entry.retained - pin)

    def fenced_reload(self, cache_key: tuple, swap_fn: Callable[[_Entry], tuple[Any, int]],
                      *, wait: bool = True, timeout_s: float = 30.0,
                      expected_entry: _Entry | None = None) -> tuple[str, Any]:
        """Drain in-flight requests on ``cache_key``, run ``swap_fn(entry)``
        under ``_build_lock`` with zero live requests, update ``entry.footprint``
        by the returned byte delta, and release the fence.

        Must run off the event loop (e.g. ``asyncio.to_thread``). Returns
        ``("not_resident", None)`` when ``cache_key`` is not resident,
        ``("stale_entry", None)`` when ``expected_entry`` is given and the
        resident entry has been replaced before the swap runs, or
        ``("ok", result)`` when ``swap_fn`` succeeds. Raises
        :class:`ClusterSplitReloadError`, :class:`ModelBusyError`, or
        :class:`ReloadTimeoutError` without mutating the entry; if ``swap_fn``
        itself raises after partial mutation, evicts ``entry`` before releasing
        the fence so waiting callers reload cleanly.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        gate: _ReloadGate | None = None
        entry: _Entry | None = None
        pinned = False

        while True:
            prev_gate: _ReloadGate | None = None
            remaining = 0.0
            with self._lock:
                entry = self._entries.get(cache_key)
                if entry is None or _dead_segment(entry):
                    return "not_resident", None
                if expected_entry is not None and entry is not expected_entry:
                    return "stale_entry", None
                if entry.split is not None:
                    raise ClusterSplitReloadError(
                        "in-place adapter reload is not supported on "
                        "cluster-split models; use POST /unload")
                if entry.draining:
                    live = max(1, self._live_count(
                        entry, ignore_retained=True, ignore_reload_pin=True))
                    raise ModelBusyError(entry.model_path, live)
                prev_gate = self._reloading.get(cache_key)
                if prev_gate is not None:
                    live = max(1, self._live_count(
                        entry, ignore_retained=True, ignore_reload_pin=True))
                    if not wait:
                        raise ModelBusyError(entry.model_path, live)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ReloadTimeoutError(
                            entry.model_path, live, timeout_s)
                else:
                    live = self._live_count(
                        entry, ignore_retained=True, ignore_reload_pin=True)
                    if not wait and live > 0:
                        raise ModelBusyError(entry.model_path, live)
                    gate = _ReloadGate()
                    self._reloading[cache_key] = gate
                    entry.busy += 1
                    entry.reload_pin += 1
                    pinned = True
                    self._publish()
                    break
            if prev_gate is not None:
                prev_gate.wait(remaining)

        assert gate is not None and entry is not None
        try:
            self._hit("reload-fenced")
            with self._lock:
                while True:
                    live = self._live_count(
                        entry, ignore_retained=True, ignore_reload_pin=True)
                    if live == 0:
                        break
                    if not wait:
                        raise ModelBusyError(entry.model_path, live)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ReloadTimeoutError(
                            entry.model_path, live, timeout_s)
                    self._idle.wait(remaining)

            self._hit("reload-drained")
            # Strict lock order: _build_lock -> _lock. Bound the _build_lock
            # wait by the remaining deadline so a concurrent cold load cannot
            # hold the reload fence past timeout_s.
            if not wait:
                acquired = self._build_lock.acquire(blocking=False)
            else:
                left = deadline - time.monotonic()
                acquired = (self._build_lock.acquire(timeout=left)
                            if left > 0.0
                            else self._build_lock.acquire(blocking=False))
            if not acquired:
                reason = (
                    "another model is loading or unloading; retry or set wait=true"
                    if not wait else
                    f"another model is loading or unloading; timed out after "
                    f"{timeout_s:g}s")
                raise ReloadTimeoutError(
                    entry.model_path, 0, timeout_s, reason=reason)
            try:
                with self._lock:
                    cur = self._entries.get(cache_key)
                    if cur is None or _dead_segment(cur):
                        return "not_resident", None
                    if expected_entry is not None and cur is not expected_entry:
                        return "stale_entry", None
                    if cur is not entry:
                        return "stale_entry", None
                    live = self._live_count(
                        cur, ignore_retained=True, ignore_reload_pin=True)
                    if live != 0:
                        raise ModelBusyError(cur.model_path, live)
                from .engine_jobs import (
                    JobTimeout,
                    has_live_engine,
                    run_when_idle,
                )

                rg = getattr(entry, "response_generator", None)
                try:
                    if has_live_engine(rg):
                        idle_handoff_s = 0.25
                        left = deadline - time.monotonic()
                        if wait and timeout_s > 0.0 and left <= 0.0:
                            raise ReloadTimeoutError(
                                entry.model_path, 1, timeout_s,
                                reason=(
                                    "generation engine did not finish its "
                                    f"active step within {timeout_s:g}s"))
                        handoff = (
                            idle_handoff_s
                            if (not wait or timeout_s <= 0.0)
                            else left
                        )
                        try:
                            result, footprint_delta = run_when_idle(
                                rg, lambda: swap_fn(entry),
                                timeout_s=handoff, what="adapter reload")
                        except JobTimeout:
                            reason = (
                                "generation engine is still finishing an "
                                "active step; retry or set wait=true"
                                if not wait else
                                "generation engine did not finish its "
                                f"active step within {timeout_s:g}s"
                            )
                            raise ReloadTimeoutError(
                                entry.model_path, 1, timeout_s,
                                reason=reason) from None
                    else:
                        result, footprint_delta = swap_fn(entry)
                except ReloadTimeoutError:
                    # The swap never started (timed out before running on the
                    # engine thread); keep entry intact and release the fence.
                    raise
                except BaseException:
                    # Evict entry before releasing the reload gate so waiting
                    # callers never observe half-swapped weights.
                    torn: list = []
                    with self._lock:
                        if pinned:
                            entry.reload_pin = max(0, entry.reload_pin - 1)
                            entry.busy = max(0, entry.busy - 1)
                            pinned = False
                            self._releases += 1
                            self._idle.notify_all()
                        if self._in_pool(entry):
                            self._detach(entry, torn)
                            self._publish()
                    if torn:
                        self._drop_retained_holds(torn)
                        released: list = []
                        try:
                            self._teardown_all(torn, released)
                        except Exception:
                            _log.warning(
                                "adapter reload: teardown after failed swap "
                                "raised", exc_info=True)
                        finally:
                            self._release_images(released)
                    raise
                if footprint_delta:
                    with self._lock:
                        if self._in_pool(entry):
                            entry.footprint = max(
                                0, int(entry.footprint) + int(footprint_delta))
                            self._publish()
                return "ok", result
            finally:
                self._build_lock.release()
        finally:
            with self._lock:
                if pinned:
                    entry.reload_pin = max(0, entry.reload_pin - 1)
                    entry.busy = max(0, entry.busy - 1)
                    pinned = False
                    self._releases += 1
                if self._reloading.get(cache_key) is gate:
                    del self._reloading[cache_key]
                self._publish()
                self._idle.notify_all()
            gate.set()

    def entry_resident(self, entry) -> bool:
        """Whether ``entry`` (a hold's ``_entry``) is still in the pool -
        false once an eviction tore it down."""
        with self._lock:
            return any(e is entry for e in self._entries.values())

    def clear(self, *, ignore_retained: bool = False) -> bool:
        """Tear down every resident entry that has no in-flight request. A busy
        entry (a client is mid-stream on it) is skipped, not stopped - tearing
        it down would kill that client's running generation; the TTL reaper or
        a later unload collects it once released. Returns whether anything was
        torn down. ``ignore_retained`` as in :meth:`evict`."""
        released: list = []
        torn: list = []
        with self._teardown_window(released):
            try:
                with self._lock:
                    kept_keys = set()
                    for entry in list(self._entries.values()):
                        if self._live_count(entry, ignore_retained) > 0:
                            kept_keys.add(entry.cache_key)
                            loadlog.verbose_print(
                                f"[residency] unload skipping busy model "
                                f"{os.path.basename(str(entry.model_path))} "
                                f"({entry.busy} in-flight)")
                            continue
                        self._detach(entry, torn)
                    if not ignore_retained:
                        for rk, rrun in self._rehome_runs.items():
                            if rrun.retained_holds:
                                kept_keys.add(rk)
                    cancelled = self._cancel_rehomes(
                        skip_keys=() if ignore_retained else kept_keys)
                    cleared = bool(torn) or cancelled
                    self._publish()
            finally:
                if ignore_retained and torn:
                    self._drop_retained_holds(torn)
                self._teardown_all(torn, released)
            return cleared

    def busy_segments(self) -> list:
        """The segments other Macs placed here that hold live request
        caches, as ``{"file", "start", "end"}``."""
        with self._lock:
            return [{"file": os.path.basename(str(e.model_path)),
                     "start": e.segment.spec.start, "end": e.segment.spec.end}
                    for e in self._entries.values()
                    if e.kind == SEGMENT_KIND and e.busy > 0 and e.segment is not None]

    def busy_paths(self) -> list:
        """Model paths that currently have in-flight requests. A segment
        another Mac placed here is none of this Mac's models."""
        with self._lock:
            return sorted({str(e.model_path) for e in self._entries.values()
                           if e.busy > 0 and e.kind != SEGMENT_KIND})

    def local_offer_bytes(self) -> int:
        """The room this Mac offers for its own split coordinator placement:
        ``local_room_bytes(budget)`` less non-evictable resident bytes (pinned
        or busy non-segment entries, in-flight builds and drain holds)."""
        from gmlx.cluster.placement import local_room_bytes

        with self._lock:
            held = (self._resident_bytes() + self._drains_hold()
                    + self._body_bytes + self._tearing + self._incoming
                    - self._ready_snaps())
            for e in self._entries.values():
                if e.kind == SEGMENT_KIND or (not e.pinned and e.busy == 0):
                    held -= self._entry_bytes(e) - self._ready_of(e)
            budget = self._budget if getattr(self, "_explicit_budget", True) else 0
        ceiling = (local_room_bytes(int(budget)) if budget
                   else local_room_bytes())
        return max(0, int(ceiling) - max(0, int(held)))

    def mark_retained(self, hold) -> None:
        """Count ``hold`` (a ``_BusyHold`` the caller keeps for the process
        lifetime, e.g. the primary preload) as retained, so ``stats()`` can
        report ``in_flight`` = busy minus retained: the streams actually
        generating, which is what a dispatcher or the menu bar wants."""
        with self._lock:
            entry = getattr(hold, "_entry", None)
            if entry is None:
                return
            if hasattr(hold, "_pool") and getattr(hold, "_pool", None) is not self:
                return
            entry.retained += 1
            holds = getattr(self, "_retained_holds", None)
            if holds is not None and hold not in holds:
                holds.append(hold)

    def unmark_retained(self, hold) -> None:
        """Undo :meth:`mark_retained` before the hold is released (an
        explicit unload drops the preload's lifetime hold)."""
        with self._lock:
            entry = getattr(hold, "_entry", None)
            holds = getattr(self, "_retained_holds", None)
            if holds is not None and hold in holds:
                holds.remove(hold)
            if entry is not None:
                entry.retained = max(0, entry.retained - 1)

    def _pop_retained_holds(self, entry: _Entry) -> list:
        """Under _lock: remove and return retained holds attached to ``entry``
        so a re-home can transfer them onto the replacement entry."""
        holds = getattr(self, "_retained_holds", None)
        if not holds:
            return []
        mine = [h for h in holds if getattr(h, "_entry", None) is entry]
        for h in mine:
            holds.remove(h)
        entry.retained = max(0, entry.retained - len(mine))
        return mine

    def _transfer_retained_holds(self, holds: list, target: _Entry) -> None:
        """Under _lock: re-bind ``holds`` onto ``target`` so a re-homed preload
        stays eviction-proof and ``_PRELOAD_HOLDS`` tracks the live entry."""
        if not holds:
            return
        store = getattr(self, "_retained_holds", None)
        moved = False
        for h in holds:
            # Skip any hold already released or neutered while re-home was unlocked.
            if getattr(h, "_pool", None) is not self:
                continue
            h._entry = target
            h._pool = self
            target.busy += 1
            target.retained += 1
            if store is not None and h not in store:
                store.append(h)
            moved = True
        if moved:
            self._publish()

    def take_retained_hold(self, hold, path=None, *, only_evicted: bool = False):
        """Atomically inspect and detach a retained ``_BusyHold`` under ``_lock``.

        Returns ``(action, entry, end)`` where ``action`` is ``"gone"`` (already
        neutered), ``"skip"`` (wrong path, still resident, or transferring in an
        uncancelled re-home under ``only_evicted=True``), or ``"release"`` (unmarked
        and detached under ``_lock``, leaving the caller to release ``entry`` and
        run ``end``).
        """
        with self._lock:
            entry = getattr(hold, "_entry", None)
            if entry is None:
                return "gone", None, None
            if path is not None and str(entry.model_path) != str(path):
                return "skip", None, None
            if only_evicted:
                if any(e is entry for e in self._entries.values()):
                    return "skip", None, None
                if any(not r.cancelled and hold in r.retained_holds
                       for r in self._rehome_runs.values()):
                    return "skip", None, None
            holds = getattr(self, "_retained_holds", None)
            if holds is not None and hold in holds:
                holds.remove(hold)
            for r in self._rehome_runs.values():
                if hold in r.retained_holds:
                    r.retained_holds.remove(hold)
            entry.retained = max(0, entry.retained - 1)
            hp = getattr(hold, "_pool", None)
            end = getattr(hold, "_end", None)
            hold._pool = None
            hold._entry = None
            hold._end = None
            return "release", (entry if hp is self else None), end

    def _drop_retained_holds(self, entries: list) -> None:
        """Neuter and prune retained holds belonging to detached ``entries``."""
        if not entries:
            return
        dead = {id(e) for e in entries}
        with self._lock:
            holds = getattr(self, "_retained_holds", None)
            dropped = ([h for h in holds if id(getattr(h, "_entry", None)) in dead]
                       if holds else [])
            for h in dropped:
                holds.remove(h)
                h._pool = None
                h._entry = None
        if dropped:
            try:
                from gmlx.serve.patches.routes import _prune_preload_holds

                _prune_preload_holds(dropped)
            except Exception:  # noqa: BLE001, S110 - standalone pool tests
                pass

    def resident_entry(self, model_path):
        """The resident entry backing ``model_path`` (the one carrying the
        resident adapter when several profiles are loaded), or None. Never
        loads: a dry-run must not pull a model in."""
        with self._lock:
            hits = [e for e in self._entries.values()
                    if str(e.model_path) == str(model_path)
                    and e.kind != SEGMENT_KIND]
        if not hits:
            return None
        return max(hits, key=lambda e: e.last_access)

    def model_path_for_generator(self, rg) -> str | None:
        """The resident model path whose ``response_generator`` is ``rg``
        (identity match), or None. The live-request view labels engine
        rows with a model id this way; the engine itself has no notion
        of which configured id it serves."""
        with self._lock:
            for e in self._entries.values():
                if e.response_generator is rg:
                    return str(e.model_path)
        return None

    def apc_managers(self, model_path=None) -> list:
        """``(model_path, apc_manager)`` for every resident entry that has
        one, or just the entries at ``model_path``. The per-model cache
        reset walks this; ``runtime.apc_manager`` alone resolves to the
        current request context's entry, which is one model at most."""
        with self._lock:
            return [(str(e.model_path), e.apc_manager)
                    for e in self._entries.values()
                    if e.apc_manager is not None
                    and (model_path is None
                         or str(e.model_path) == str(model_path))]

    def response_generators(self) -> list:
        """``(model_path, response_generator)`` for every resident entry
        that has an engine. The waiting census sums every engine's
        queue; ``runtime.response_generator`` outside a request context
        resolves to the last-used entry only."""
        with self._lock:
            return [(str(e.model_path), e.response_generator)
                    for e in self._entries.values()
                    if e.response_generator is not None]

    def evict(self, model_path, *, ignore_retained: bool = False,
              keep_mark: bool = False) -> bool:
        """Tear down every resident entry backing ``model_path`` (a GGUF abspath),
        across all of its load profiles. Returns whether anything was evicted;
        raises :class:`ModelBusyError` if the model has in-flight requests (an
        unload must never stop another client's running generation).
        ``ignore_retained`` discounts process-lifetime holds (the preload's,
        see :meth:`mark_retained`) from that count, so an explicit unload can
        judge busy-ness on real streams alone without dropping the hold first
        - a 409 must leave the preload exactly as pinned as it found it.

        Also drops any keep mark - an explicit unload is a full release, so the
        path won't be silently re-kept (and TTL-exempted) on a later reload.
        ``keep_mark`` leaves it, for an unload that only reloads the model
        another way, as a cluster pin does. A segment of the same file that
        another Mac placed here stays."""
        released: list = []
        torn: list = []
        with self._teardown_window(
                released, lambda e: e.model_path == model_path
                and e.kind != SEGMENT_KIND):
            with self._lock:
                if not keep_mark:
                    self._keep_paths.discard(model_path)
                keys = [k for k, e in self._entries.items()
                        if e.model_path == model_path
                        and e.kind != SEGMENT_KIND]
                in_flight = sum(
                    self._live_count(self._entries[k], ignore_retained)
                    for k in keys)
                if in_flight:
                    raise ModelBusyError(model_path, in_flight)
                for k in keys:
                    self._detach(self._entries[k], torn)
                skip_keys = set()
                if not ignore_retained:
                    for rk, rrun in self._rehome_runs.items():
                        if rrun.entry.model_path == model_path and rrun.retained_holds:
                            skip_keys.add(rk)
                cancelled = self._cancel_rehomes(model_path, skip_keys=skip_keys)
                self._publish()
            if ignore_retained and torn:
                self._drop_retained_holds(torn)
            self._teardown_all(torn, released)
            return bool(keys) or cancelled

    def set_keep(self, model_path, keep: bool) -> None:
        """Mark/unmark a path as kept resident through the idle-TTL reaper. A kept
        model is not pinned: it stays LRU-evictable under memory pressure. Path-based
        so it survives a re-acquire that would otherwise re-arm the entry's TTL."""
        with self._lock:
            if keep:
                self._keep_paths.add(model_path)
            else:
                self._keep_paths.discard(model_path)

    def flush_all(self) -> int:
        """Drain and stop every resident model's APC disk writer so shard
        writes still queued land before the process exits. Eviction already
        flushes per-model (see _teardown). This covers models left resident
        at graceful shutdown, where nothing else calls close(). Returns the
        number of managers flushed."""
        with self._lock:
            managers = [e.apc_manager for e in self._entries.values()
                        if e.apc_manager is not None]
        n = 0
        for mgr in managers:
            _close = getattr(mgr, "close", None)
            if not callable(_close):
                continue
            try:
                _close()
                n += 1
            except Exception:  # noqa: S110 - best-effort sweep; count only the successful closes
                pass
        return n

    def stats(self) -> dict:
        with self._lock:
            now = self._time_fn()
            return {
                "budget_bytes": self._budget,
                "resident_bytes": self._resident_bytes(),
                "max_models": self._max,
                "resident": [
                    {
                        "model_path": e.model_path,
                        "kind": ("video" if e.kind == VIDEO_KIND else
                                 "image" if e.is_image else
                                 "segment" if e.kind == SEGMENT_KIND else
                                 "chat"),
                        "loaded_as": e.loaded_as,
                        "profile": profile_label(e.cache_key),
                        "pinned": e.pinned,
                        # A keep mark is of this Mac's model, not of a
                        # segment of the file (see _reapable).
                        "kept": (e.model_path in self._keep_paths
                                 and e.kind != SEGMENT_KIND),
                        "seq": e.seq,
                        "busy": e.busy,
                        "retained": e.retained,
                        "in_flight": max(0, e.busy - e.retained - e.reload_pin),
                        "footprint_bytes": e.footprint,
                        "ttl_s": e.ttl,
                        "idle_s": max(0.0, now - e.last_access),
                        "kv_quant": (e.kv_policy.to_json()
                                     if e.kv_policy is not None else None),
                        # A split model's caches on its followers, as their
                        # last forwards reported them: never in this Mac's
                        # bytes.
                        **({"remote_bytes": e.split.remote_bytes()}
                           if e.split is not None else {}),
                    }
                    for e in self._entries.values()
                ],
            }

    def reap_idle(self) -> list:
        """Tear down non-pinned entries idle past their TTL when the server
        is drained (zero in-flight requests), so an idle reap never races a
        live generation. Returns the unloaded model paths. A server that has
        stopped serving reaps nothing: its models go with the process, and a
        worker asked to release one may take no job by then."""
        from .subservice import serving_ended

        if serving_ended():
            return []
        in_flight = self._server_in_flight()
        if in_flight is None or in_flight != 0:
            return []                    # busy or unknown -> skip this tick
        now = self._time_fn()
        reaped = []
        released: list = []
        torn: list = []
        with self._teardown_window(released,
                                   lambda e: self._reapable(e, now)):
            try:
                with self._lock:
                    self._reap_locked(now, torn, reaped)
                    self._publish()
            finally:
                if torn:
                    self._drop_retained_holds(torn)
                self._teardown_all(torn, released)
        return reaped

    def _reapable(self, entry, now) -> bool:
        """Under _lock: whether the reaper takes ``entry``, idle past its
        TTL and neither pinned, kept nor held past a preload's lifetime
        hold. A keep mark is of this Mac's model, not of a segment of it."""
        kept = (entry.model_path in self._keep_paths
                and entry.kind != SEGMENT_KIND)
        if (entry.split is not None and entry.split.broken
                and entry.busy <= entry.retained):
            # A split that cannot run is reaped idle, pinned or not; the
            # next request plans it again.
            return True
        if entry.pinned or kept or not entry.ttl or entry.ttl <= 0:
            return False
        if now - entry.last_access < entry.ttl:
            return False
        # A job is not in the server's in-flight count; its hold is: an
        # image or video job, and the chat model one rewrites its prompt
        # or encodes through.
        return entry.busy <= entry.retained

    def _reap_locked(self, now, torn: list, reaped: list) -> None:
        """Under _lock: take the entries idle past their TTL out of the
        pool into ``torn``."""
        for entry in list(self._entries.values()):
            if not self._reapable(entry, now):
                continue
            broken = entry.split.broken if entry.split is not None else None
            if broken:
                _log.warning("cluster: %s is torn down idle and planned again at the "
                             "next request: %s",
                             os.path.basename(str(entry.model_path)), broken)
            else:
                _log.info("idle TTL unload (%.0fs): %s",
                          entry.ttl, entry.model_path)
            self._detach(entry, torn)
            reaped.append(entry.model_path)

    def _server_in_flight(self):
        """The server-wide in-flight request count (mlx-vlm's metrics store), or
        ``None`` if it can't be read - in which case the reaper conservatively
        skips (never reaps when it can't confirm the server is drained)."""
        if self._in_flight_fn is not None:
            return self._in_flight_fn()
        try:
            return int(self._proxy.metrics._in_flight)
        except Exception:
            return None

    # internals
    def _touch(self, entry: _Entry):
        self._clock += 1
        entry.seq = self._clock
        entry.last_access = self._time_fn()   # resets the idle-TTL timer
        # A pin is of this Mac's model, not of a segment of the same file.
        if entry.model_path in self._pinned_paths and entry.kind != SEGMENT_KIND:
            entry.pinned = True
        self._entries.move_to_end(entry.cache_key)
        if entry.is_chat:
            # The proxy's fallback outside a request is the last chat
            # entry; an image entry or a segment has no stock state to read.
            self._proxy._last_entry = entry

    def _resident_bytes(self) -> int:
        """The footprints, the LoRA ledgers and bookings and the cold
        build in flight."""
        with self._lock:
            return sum(self._entry_bytes(e)
                       for e in self._entries.values()) + self._building

    def plan_beside(self, owner) -> int:
        """What the pool holds beside a request plan on entry ``owner``,
        from ``figures`` with no lock: the resident bytes less its weights
        and its held LoRA bytes, which the plan counts itself, and less the
        landed peer snapshots, which the governor frees first."""
        f = self.figures
        mine = next((h for e, h in zip(f.entries, f.held) if e is owner), 0)
        return f.resident - f.snapshots_ready - owner.footprint - mine

    def _stream_reservations(self, entries=None) -> tuple[int, int, int, int]:
        """``(room, ceiling margin, host overhead, host floor)`` the
        resident streamed models keep but have not filled. The room is a
        released prefill ring and the priced KV room. The host floor and
        the host overhead are what each arena was sized to leave in RAM,
        and the ceiling margin the part of them its ceiling leg charged,
        past the RAM outside the ceiling. The margins are the machine's
        and the process's, so they count once."""
        room = ceiling = host = floor = 0
        for e in (self._entries.values() if entries is None else entries):
            rg = e.response_generator
            feeder = _decode_feeder_of(rg)
            if feeder is None:
                continue
            room += int(getattr(feeder, "_room_bytes", 0) or 0)
            ceiling = max(ceiling,
                          int(getattr(feeder, "_outside_bytes", 0) or 0))
            host = max(host, int(getattr(feeder, "_host_bytes", 0) or 0))
            floor = max(floor, int(getattr(feeder, "_floor_bytes", 0) or 0))
            ring = _prefill_feeder_of(rg)
            if ring is not None and not getattr(ring, "_slots", None):
                room += max(0, _ring_room(ring)
                            - int(getattr(feeder, "_ring_share", 0) or 0))
        return room, ceiling, host, floor

    def _reserved_room_bytes(self) -> int:
        """What the resident streams keep under the ceiling: their room
        and the margin their ceiling leg charged. The headroom measure
        reads it as free; a load into it sheds the stream's arena at its
        next prefill."""
        room, ceiling, _, _ = self._stream_reservations()
        return room + ceiling

    def _reclaim_tables(self, incoming: int) -> None:
        """With no pool lock: drop the tables resident models hold in
        memory (``stream.table_hold``) that ``incoming`` more bytes need.
        The footprints leave them out, as room; they go before any model
        is evicted for room. Tables a load that cannot hold them reads
        from the file (``table_hold.hold``, early) go first, and the load
        does not wait for a drop its ask leaves to another worker's next
        step boundary, such as one a prefill chunk holds up: the load
        reads its memory with the table in it, and waits for the drop
        only when that memory is short (``capacity.preload_gate``,
        ``_ChatBuild._keep_check``). Any other table drops after them,
        the load waiting for it. A re-home's whole load drops none: it
        raises NeedsPeers, and its split forms again."""
        from gmlx.stream.table_hold import Held, reclaim_held_tables

        tables = Held()
        held = tables.nbytes
        if not held or not self._budget:
            return
        need = self._resident_bytes() + held + incoming - self._budget
        if need <= 0:
            return
        if rehoming_whole():
            # A re-home takes room from nothing: its split forms again.
            raise NeedsPeers("the whole model does not fit beside the tables "
                             "models resident here hold in memory")
        want = min(need, held)
        first = tables.only(early=True)
        if first.nbytes and tables.freed() < want:
            from .residency_keepalive import stop_for_load

            stop_for_load()
            reclaim_held_tables(want - tables.freed(), wait=False,
                                early=True)
        if tables.freed() + first.dropping() < want:
            reclaim_held_tables(want - tables.freed() - first.dropping(),
                                early=False)
        if tables.freed() + first.dropping() < want:
            # The footprints leave out a table still in memory.
            _defer(f"model load deferred: {incoming / 1e9:.1f} GB wait for "
                   "a lookup table another model holds in memory to be "
                   "dropped. Retry shortly.")

    def _table_drop_failed(self) -> None:
        """A held table's drop failed (``table_hold.on_drop_failed``): it
        stays in memory, a weight from then on (``_entry_bytes``), where a
        load that asked for it went on with its room. Judge the budget
        again at once, on a thread of its own: the failing worker must not
        wait for the build lock."""
        t = threading.Thread(target=self._refit_tables, daemon=True,
                             name="gmlx-table-refit")
        self._refit = t
        t.start()

    def _refit_tables(self) -> None:
        """Fit the pool's byte budget with the tables whose drop failed,
        as a load over the budget does: the tables other models hold in
        memory count, and are asked to drop first, without a wait; then
        the landed peer snapshots are taken, and idle entries are evicted
        in the evictors' order (``_victim_order``) for what those leave
        over. A pinned or busy model is never taken: with only those left,
        the pool stays over, as a load beside them does, and the next load
        judges it."""
        if not self._budget:
            return
        from gmlx.stream.table_hold import Held, reclaim_held_tables

        tables = Held()
        over = self._resident_bytes() + tables.nbytes - self._budget
        if over > 0 and tables.nbytes:
            reclaim_held_tables(min(over, tables.nbytes), wait=False)
        released: list = []
        torn: list = []
        with self._teardown_window(released):
            try:
                with self._lock:
                    try:
                        self._free_snaps(
                            self._resident_bytes() - self._budget,
                            "for a held table whose drop failed", mine=False)
                        while self._resident_bytes() > self._budget:
                            victim = min(
                                (e for e in self._entries.values()
                                 if not e.pinned and e.busy == 0),
                                key=_victim_order, default=None)
                            if victim is None:
                                _log.warning(
                                    "a held table's drop failed: %.1f GB "
                                    "resident exceed the %.1f GB budget "
                                    "beside pinned or busy models only",
                                    self._resident_bytes() / 1e9,
                                    self._budget / 1e9)
                                break
                            _log.info("evicting LRU model (%.1f GB) for a "
                                      "held table whose drop failed: %s",
                                      victim.footprint / 1e9,
                                      victim.model_path)
                            self._detach(victim, torn)
                    finally:
                        self._publish()
            finally:
                self._teardown_all(torn, released)

    def _over_capacity(self, incoming: int, held: int | None = None,
                       count: int | None = None, *,
                       existing: bool = False) -> bool:
        """True if admitting ``incoming`` more weight bytes would exceed the
        byte budget or the optional count cap. ``held`` and ``count`` stand
        for the resident bytes and entries when given. ``existing`` skips the
        count cap when growing an entry already in the pool."""
        if held is None:
            held = self._resident_bytes()
        if count is None:
            count = len(self._entries)
        if self._budget and held + incoming > self._budget:
            return True
        if not existing and self._max is not None and count >= self._max:
            return True
        return False

    def _victim_kinds(self, incoming: int, extra: int = 0, *,
                      existing: bool = False,
                      fallback_budget: int | None = None,
                      segment: bool = False) -> frozenset:
        """Under _lock: the worker kinds of the entries
        :meth:`_evict_for_room` would evict to fit ``incoming`` plus
        ``extra``, taking the landed peer snapshots first, then victims
        in its order. Evicts nothing."""
        cap = self._segment_budget() if segment else self._budget
        if not cap and (extra > 0 or (segment and not getattr(self, "_explicit_budget", True))):
            if fallback_budget is None:
                if (segment and not getattr(self, "_explicit_budget", True)) or self._segment_extra() > 0:
                    from gmlx.cluster.placement import local_room_bytes

                    cap = local_room_bytes()
            else:
                cap = fallback_budget
        held = self._resident_bytes() - self._ready_snaps()
        count = len(self._entries)
        kinds = set()
        for e in sorted((e for e in self._entries.values()
                         if not e.pinned and e.busy == 0),
                        key=_victim_order):
            if segment:
                over = (bool(cap) and held + incoming + extra > cap) or (
                    not existing and self._max is not None and count >= self._max
                )
            else:
                over = (bool(cap) and held + incoming + extra > cap) or (
                    self._over_capacity(incoming + extra, held, count,
                                        existing=existing)
                )
            if not over:
                break
            if e.is_image:
                kinds.add(e.kind)
            held -= self._entry_bytes(e) - self._ready_of(e)
            count -= 1
        return frozenset(kinds)

    def _evict_for_room(self, incoming: int, *, model_path=None,
                        streaming: bool = False, torn: list,
                        strict: bool = False, extra: int = 0,
                        kind: str | None = None,
                        existing: bool = False,
                        fallback_budget: int | None = None,
                        segment: bool = False) -> bool:
        """Under _lock: take the landed peer snapshots, then LRU idle
        unpinned entries out of the pool, into ``torn``, until ``incoming``
        more bytes fit. The caller tears them down after _lock drops, under
        the build lock. Returns whether it fits.

        A cold load (not ``strict``) fits the budget and the optional count
        cap. It never evicts a pinned or busy (in-flight generation) model;
        if only those remain, it exceeds the budget rather than refuse the
        request or kill a live generation. A streaming model is the
        exception: its arena is sized to the ceiling, so an overcommit
        takes the room the live generation's KV needs and the governor
        sheds it. That one defers with the typed 503 instead, once the
        idle entries are gone, and takes no peer snapshot for room it
        cannot make.

        A LoRA turn (``strict``) fits the budget alone, with ``extra``
        upload bytes, and takes no entry unless the entries it takes make
        the room. It takes chat entries and those of its own worker
        ``kind`` only, whose release runs inline on that worker; the other
        worker's idle entries are named by its 503."""
        why = f"to fit {incoming / 1e9:.1f} GB"
        if strict:
            if not self._budget:
                return True
            short = self._lora_resident(extra) + incoming - self._budget
            if short <= 0:
                return True
            ready = self._ready_snaps()
            if ready >= short:
                self._free_snaps(short, why)
                return True
            victims, freed = [], ready
            for e in sorted((e for e in self._entries.values()
                             if not e.pinned and e.busy == 0
                             and (kind is None or _mine(e, kind))),
                            key=_victim_order):
                if freed >= short:
                    break
                victims.append(e)
                freed += self._entry_bytes(e) - self._ready_of(e)
            if freed < short:
                return False
            self._free_snaps(ready, why)
            for v in victims:
                _log.info("evicting LRU model (%.1f GB) for LoRA bytes: %s",
                          v.footprint / 1e9, v.model_path)
                self._detach(v, torn)
            return True
        cap = self._segment_budget() if segment else self._budget
        if not cap and (extra > 0 or (segment and not getattr(self, "_explicit_budget", True))):
            if fallback_budget is None:
                if (segment and not getattr(self, "_explicit_budget", True)) or self._segment_extra() > 0:
                    # When budget_gb is 0 and a segment load carries reserve,
                    # drain, or pending body/tearing holds, evict idle models
                    # and snapshots against local_room_bytes() to match
                    # _segment_room.
                    from gmlx.cluster.placement import local_room_bytes

                    cap = local_room_bytes()
            else:
                cap = fallback_budget
        if cap:
            # A streaming load that the landed peer snapshots and every
            # idle entry cannot make room for takes no snapshot: it evicts
            # the idle entries and defers below, as without a cluster.
            defers = False
            if streaming:
                held = (self._resident_bytes() - self._ready_snaps()
                        - sum(self._entry_bytes(e) - self._ready_of(e)
                              for e in self._entries.values()
                              if not e.pinned and e.busy == 0))
                defers = held + incoming > cap
            if not defers:
                self._free_snaps(
                    self._resident_bytes() + incoming + extra - cap, why)

        def _over_room() -> bool:
            if cap and self._resident_bytes() + incoming + extra > cap:
                return True
            if segment:
                return (not existing and self._max is not None
                        and len(self._entries) >= self._max)
            return self._over_capacity(incoming + extra, existing=existing)

        while self._entries and _over_room():
            victim = min(
                (e for e in self._entries.values() if not e.pinned and e.busy == 0),
                key=_victim_order,
                default=None,
            )
            if victim is None:
                held = self._resident_bytes()
                if (streaming and self._budget
                        and held + incoming > self._budget):
                    _defer(
                        f"model load deferred: {model_path} priced at "
                        f"{incoming / 1e9:.1f} GB resident (every-token weights "
                        f"plus decode arena and prefill ring) does not fit the "
                        f"{self._budget / 1e9:.1f} GB budget beside "
                        f"{held / 1e9:.1f} GB of pinned or busy models. Retry "
                        "when a slot frees, or cap the arena with "
                        "GMLX_DECODE_ARENA_GB.")
                _log.warning(
                    "all %d resident models pinned or busy (%.1f GB); incoming "
                    "%.1f GB will exceed the %.1f GB budget",
                    len(self._entries), self._resident_bytes() / 1e9,
                    incoming / 1e9, cap / 1e9,
                )
                return False
            _log.info(
                "evicting LRU model (%.1f GB) to fit %.1f GB: %s",
                victim.footprint / 1e9, incoming / 1e9, victim.model_path,
            )
            self._detach(victim, torn)
        return True

    def _detach(self, entry: _Entry, torn: list) -> None:
        """Under _lock: take ``entry`` out of the pool, with its ledger,
        for a teardown after _lock drops. Its bytes count as tearing until
        that teardown ends, so no grant takes them first."""
        del self._entries[entry.cache_key]
        run = rehoming.get()
        if run is None or entry is not run.entry:
            # A model that unloads tries a re-home afresh.
            self._rehome_misses.pop(entry.cache_key, None)
        if self._proxy._last_entry is entry:
            self._proxy._last_entry = None
        entry.tearing = self._entry_bytes(entry)
        self._tearing += entry.tearing
        if entry.kind == SEGMENT_KIND:
            self._seg_tearing += entry.tearing
        if entry.is_image:
            self._tearing_kind[entry.kind] += entry.tearing
        entry.lora = None
        torn.append(entry)

    def _build(self, cache_key, model_path, adapter_path, model_kind, footprint,
               *, ttl=None, env=None, build_spec=None) -> _Entry:
        """Build one entry of ``model_kind``: the shared gate and
        bookkeeping, around the build of its kind."""
        if model_kind in _WORKER_KINDS:
            return self._build_image(cache_key, model_path, footprint,
                                     ttl=ttl, build_spec=build_spec,
                                     kind=model_kind)
        if model_kind == SEGMENT_KIND:
            return self._build_segment(cache_key, model_path, footprint,
                                       ttl=ttl, build_spec=build_spec)
        return self._build_chat(cache_key, model_path, adapter_path,
                                model_kind, footprint, ttl=ttl, env=env,
                                build_spec=build_spec)

    def _new_entry(self, cache_key, model_path, footprint, ttl,
                   **fields) -> _Entry:
        return _Entry(cache_key=cache_key, model_path=model_path,
                      pinned=(model_path in self._pinned_paths
                              and fields.get("kind") != SEGMENT_KIND),
                      footprint=footprint, ttl=ttl,
                      last_access=self._time_fn(), **fields)


def _table_models(entry) -> tuple:
    """The models a table hold of ``entry`` names: the text tower, which
    is the model or its ``language_model``. Empty when it has none."""
    top = getattr(entry.response_generator, "model", None)
    if top is None:
        return ()
    return (top, getattr(top, "language_model", None))


def _failed_table_bytes(entry) -> int:
    """Bytes of the held tables of ``entry``'s model whose drop failed
    (``table_hold.failed_bytes``): in memory, a weight."""
    models = _table_models(entry)
    return _table_hold.failed_bytes(*models) if models else 0


def _default_lora_figures(entry):
    from . import image_service

    return image_service.lora_figures(entry)


def _collect_failed_build() -> None:
    import gc

    gc.collect()
    try:
        import mlx.core as mx

        (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
    except Exception:  # noqa: S110 - cache release is advisory
        pass
