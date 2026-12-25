"""The coordinator's end of a split model.

The coordinator loads the model with its own segment (any contiguous
range allowed by the adapter), plus the embedding, the final norm and the
head; the followers hold the other segments, each loaded over its own
link (``gmlx.cluster.hop.load``). :func:`install` then makes that model
the whole model's forward, and leaves its ``__call__`` untouched:

- The trunk's class becomes a subclass whose ``__call__`` runs the
  adapter's ``begin``, each segment in layer order (remote hops before
  the coordinator, the local layers, and remote hops after it), then
  ``end``. Each segment gets the adapter's ``carry_for`` its range, and
  ``merge_carry`` joins what it returns to the carry held here; a
  follower's carry that is not what its segment makes closes that link.
  It keeps the trunk's signature, module and name, so the engine's probes
  of the trunk read as before.
  The last segment returns every column and ``end`` runs on the shape the
  whole model's trunk runs it on: a norm of fewer columns is not bit for
  bit the same at more than one row, so no column is cut before it. An
  adapter in the trunk's order (``trunk_order``) cuts the ``keep_last``
  columns where the trunk does, and its last segment still replies at
  the width it was sent.
- The model's class becomes a subclass whose ``make_cache`` gives the
  caches in layer order (one ``RemoteSegmentCache`` per remote segment
  and the local layers' caches), plus any coordinator-only extra caches,
  and whose ``fused_greedy_decode``, where the model has one, is None, as
  that path runs every layer here.

While a split model's forward runs, its thread reads the followers'
headroom through the memory hooks (``gmlx.memory.reclaim.bound``).
"""
from __future__ import annotations

import functools
import logging
import threading
import time

import mlx.core as mx

from gmlx.memory import reclaim as memory
from .cache import RemoteSegmentCache
from .errors import ClusterProtocolError
from .ledger import HopLedger, Stage
from .placement import KIND_SPLIT

_log = logging.getLogger(__name__)

# The subclasses made for a split, by (base class, role), made once each.
_CLASSES: dict = {}
_CLASSES_LOCK = threading.Lock()
_LOCAL_SAMPLE_EVERY = 32


class Split:
    """A split model as installed: its adapter, its plan and the hop of
    each remote segment, in layer order."""

    def __init__(self, owner, trunk, adapter, plan, hops, *, costs=None):
        self.owner = owner
        self.trunk = trunk
        self.adapter = adapter
        self.plan = plan
        self.hops = list(hops)
        self.spec = adapter.spec(trunk)
        self.coord_index = plan.coordinator_index
        coord = plan.coordinator
        self.local_start = coord.start
        self.local_end = coord.end
        self.local_caches = adapter.cache_count(trunk, self.local_start, self.local_end)
        self.pre_hops = [h for h in self.hops if h.end <= self.local_start]
        self.post_hops = [h for h in self.hops if h.start >= self.local_end]
        self.extra_cache_count = len(adapter.extra_caches(owner, self.local_start, self.local_end))
        self.local_ledger = (
            HopLedger(coord.node, self.local_start, self.local_end)
            if self.pre_hops else None
        )
        self._local_decode_steps = 0
        self._local_after_prefill = False
        self.closed = False
        # What a decode step reads of the head, in this Mac's layers, and
        # what runs after the close (gmlx.cluster.profile).
        self.head_layers = 0.0
        self.on_close = None
        # Whether a prefill's input embeddings run before this Mac's layers:
        # a split with vision builds an image's rows there, in its tower.
        self.embeds_first = False
        remotes = plan.remote_placements
        self._shares = [_share(p, coord) for p in remotes]
        if costs is not None:
            from .placement import range_kv_costs

            self._peer_kv_costs: list | None = [
                range_kv_costs(costs, p.start, p.end) for p in remotes
            ]
        else:
            self._peer_kv_costs = None

    # The forward.

    def forward(self, trunk, args, kwargs):
        # A trunk that takes keep_last gets its columns cut after ``end``,
        # or where the trunk cuts them under an adapter in its order.
        adapter = self.adapter
        keep = None if adapter.trunk_order else kwargs.pop("keep_last", None)
        inputs, cache, kw = adapter.bind(trunk, args, kwargs)
        with memory.bound(self):
            out = self._run(trunk, adapter, inputs, cache, kw)
        if keep and out.ndim == 3 and out.shape[1] > int(keep):
            out = out[:, -int(keep):]
        return out

    def _run_hop(self, adapter, trunk, hop, rc, h, carry, phase, row_keys):
        if rc is not None:
            if not isinstance(rc, RemoteSegmentCache):
                raise TypeError(f"layers {hop.start}-{hop.end} take a remote segment "
                                f"cache, got {type(rc).__name__}")
            if rc.segment is None:
                rc.segment = hop
            elif rc.segment is not hop:
                raise ValueError(f"a cache of another segment for layers "
                                 f"{hop.start}-{hop.end}")
        given = adapter.carry_for(trunk, carry, hop.start, hop.end)
        run_kw = {"row_keys": row_keys} if row_keys is not None else {}
        h, back = hop.run(h, given, rc, carry_roles=self.spec.carry_roles,
                          phase=phase, **run_kw)
        try:
            carry = adapter.merge_carry(trunk, carry, back, hop.start, hop.end)
        except ClusterProtocolError as e:
            raise hop.bad_reply(str(e)) from None
        return h, carry

    def _run(self, trunk, adapter, inputs, cache, kw):
        s, e = self.local_start, self.local_end
        n_pre, n_local, n_post = len(self.pre_hops), self.local_caches, len(self.post_hops)
        n_extra = self.extra_cache_count
        total = n_pre + n_local + n_post + n_extra
        if cache is None:
            pre_remote = [None] * n_pre
            local = None
            post_remote = [None] * n_post
            extra: list = []
        else:
            cache = list(cache)
            if len(cache) != total:
                raise ValueError(f"this split model takes {total} caches, "
                                 f"got {len(cache)}")
            pre_remote = cache[:n_pre]
            local = cache[n_pre:n_pre + n_local]
            post_remote = cache[n_pre + n_local:n_pre + n_local + n_post]
            extra = cache[n_pre + n_local + n_post:]
        from .hop import _tokens, needs_row_keys
        from .host import _row_sizes

        if extra:
            kw = {**kw, "_gmlx_history_slot": extra[0]}
        begin_cache = (
            cache if (cache is None or s == 0)
            else [*([None] * s), *local]
        )
        h, carry = adapter.begin(trunk, inputs, begin_cache, kw)
        if self.embeds_first and _phase(h) == "prefill":
            # The tower runs here, so the first hop's local time, which
            # the profile learns as this Mac's layers, holds them alone.
            mx.eval(h)
        row_keys = None
        if local and h.ndim > 1 and h.shape[0] > 1 and needs_row_keys(adapter):
            rows, cols = int(h.shape[0]), int(h.shape[1])
            pre = _row_sizes(local, rows)
            if pre is not None:
                row_keys = tuple(sz + cols for sz in pre)
        phase = _phase(h)
        for hop, rc in zip(self.pre_hops, pre_remote):
            h, carry = self._run_hop(adapter, trunk, hop, rc, h, carry, phase, row_keys)
        sample_local = False
        if self.local_ledger is not None:
            if phase != "decode":
                sample_local = True
                self._local_after_prefill = True
            else:
                sample_local = (
                    self._local_decode_steps < 2
                    or self._local_after_prefill
                    or self._local_decode_steps % _LOCAL_SAMPLE_EVERY == 0
                )
                self._local_after_prefill = False
                self._local_decode_steps += 1
        t0 = time.perf_counter_ns() if sample_local else 0
        given = adapter.carry_for(trunk, carry, s, e)
        aux = adapter.local_aux(trunk, h, local, s, e, given)
        h, back = adapter.layers(trunk, h, local, s, e, aux, given)
        carry = adapter.merge_carry(trunk, carry, back, s, e)
        if sample_local:
            mx.eval(h, *(v for v in carry.values() if isinstance(v, mx.array)))
            t_eval = time.perf_counter_ns()
            self.local_ledger.record(phase, Stage(
                local_us=(t_eval - t0) / 1e3,
                serialize_us=0.0, rtt_us=0.0,
                follower_queue_us=0.0, follower_compute_us=0.0,
                wire_us=0.0, deserialize_us=0.0,
                bytes_out=0, bytes_in=0, tokens=_tokens(h),
            ))
        for hop, rc in zip(self.post_hops, post_remote):
            h, carry = self._run_hop(adapter, trunk, hop, rc, h, carry, phase, row_keys)
        return adapter.end(trunk, h, carry, kw)

    def make_cache(self) -> list:
        local = self.adapter.make_cache(self.owner, self.local_start, self.local_end)
        extra = self.adapter.extra_caches(self.owner, self.local_start, self.local_end)
        return [*(RemoteSegmentCache(hop) for hop in self.pre_hops),
                *local,
                *(RemoteSegmentCache(hop) for hop in self.post_hops),
                *extra]

    # What the memory hooks and the metrics read.

    def peer_headrooms(self) -> list:
        """``(peer, headroom)`` of each follower, as its last forward
        reported it, or None before one did."""
        return [(hop.peer, hop.headroom_bytes) for hop in self.hops]

    def reclaim_peers(self, want_bytes: int, stages, *,
                      reason: str = "") -> tuple[int, int]:
        """Ask followers to run remote ``stages`` (``['c']`` or ``['d']``).

        When a follower reports ``pending_bytes > 0`` (e.g. an idle segment
        tearing down asynchronously during Step c), waits briefly (bounded
        by ``GMLX_PREFILL_WAIT_S``) before returning so the caller does not
        immediately escalate into Step d prompt-cache eviction.
        """
        want = max(0, int(want_bytes))
        if want <= 0 or self.closed:
            return 0, 0
        freed = 0
        pending = 0
        per_hop: list[tuple] = []
        for hop in self.hops:
            if hop.broken:
                continue
            reply = hop.reclaim(want, stages, reason=reason)
            hf = int(reply.get("freed_bytes", 0) or 0)
            hp = int(reply.get("pending_bytes", 0) or 0)
            freed += hf
            pending += hp
            per_hop.append((hop, hf, hp))
        if pending > 0 and "c" in stages and "d" not in stages:
            # Wait briefly only when at least one hop's own pending bytes can
            # cover the shortfall (evaluated per hop, never summed across hops).
            can_cover = any(
                hp > 0
                and (
                    hf + hp >= want
                    or hop.headroom_bytes is None
                    or hop.headroom_bytes + hf + hp >= want
                )
                for hop, hf, hp in per_hop
            )
            if can_cover:
                from gmlx.memory.policy import _prefill_wait_s

                wait_s = min(0.25, _prefill_wait_s())
                if wait_s > 0:
                    time.sleep(wait_s)
        return freed, pending

    def peer_snapshot_bytes(self) -> dict[str, int]:
        """``{peer: snapshots_ready_bytes}`` as each follower last reported
        its landed evictable peer snapshots."""
        out: dict[str, int] = {}
        for hop in self.hops:
            sb = max(0, int(getattr(hop, "snapshots_ready_bytes", 0)))
            out[hop.peer] = max(out.get(hop.peer, 0), sb)
        return out

    def peer_shares(self) -> list:
        """``(peer, share, headroom)`` of each follower: its KV bytes per
        byte of this Mac's KV, from the plan, and its headroom."""
        return [(hop.peer, share, hop.headroom_bytes)
                for hop, share in zip(self.hops, self._shares)]

    def peer_kv_costs(self) -> list | None:
        """``(peer, kv_costs, live_bytes, headroom)`` for each follower when
        per-layer KV costs were attached at install, else None."""
        if self._peer_kv_costs is None:
            return None
        return [(hop.peer, entries, float(getattr(hop, "live_bytes", hop.cache_bytes)),
                 hop.headroom_bytes)
                for hop, entries in zip(self.hops, self._peer_kv_costs)]

    def remote_bytes(self) -> int:
        """The bytes of the segments' caches on the followers, as their last
        forwards reported them."""
        return sum(int(hop.cache_bytes) for hop in self.hops)

    @property
    def broken(self) -> str | None:
        """Why a hop broke, naming its Mac, or None."""
        for hop in self.hops:
            if hop.broken:
                return hop.broken
        return None

    def check_links(self) -> str | None:
        """``broken``, after a look at each hop's link while no op holds
        it (``Hop.check_link``), so a split whose follower closed a link
        between requests takes no new request."""
        for hop in self.hops:
            hop.check_link()
        return self.broken

    @property
    def draining(self) -> bool:
        return any(hop.draining for hop in self.hops)

    def watch_draining(self, fn) -> None:
        """Call ``fn()`` when a reply of a hop first says its follower
        drains the segment, on the thread of that request."""
        for hop in self.hops:
            hop.link.on_draining = fn

    # The end.

    def close(self) -> None:
        """Unload every remote segment and close its link, then call
        ``on_close(split)`` once, whose failure is logged. The model's
        forward fails from then on; the memory hooks leave it out."""
        self.closed = True
        try:
            for hop in self.hops:
                hop.unload()
        finally:
            fn, self.on_close = self.on_close, None
            if fn is not None:
                try:
                    fn(self)
                except Exception:  # noqa: BLE001 - the close goes on
                    _log.warning("cluster: a split's close hook failed", exc_info=True)

    def uninstall(self) -> None:
        """Give the trunk and the model their own classes back."""
        for obj in (self.trunk, self.owner):
            base = getattr(type(obj), "_gmlx_split_base", None)
            if base is not None:
                obj.__class__ = base
            obj.__dict__.pop("_gmlx_split", None)


def install(model, adapter, plan, hops, *, costs=None) -> Split:
    """Make ``model``, loaded with the coordinator's segment of ``plan``,
    run the whole split forward, through ``hops``: one loaded hop per
    remote placement of the plan, in order. Raises ValueError for a plan
    that is not a split, hops that do not match its placements, or a model
    already split, and ClusterRefusal for a trunk the adapter does not
    know."""
    if plan.kind != KIND_SPLIT:
        raise ValueError(f"install takes a split plan, not {plan.kind!r}")
    adapter.check(model)
    trunk = adapter.trunk_of(model)
    segments = plan.segments(adapter.spec(trunk))
    remote_segments = [s for s in segments if not s.on_coordinator]
    hops = list(hops)
    if len(hops) != len(remote_segments):
        raise ValueError(f"the plan has {len(remote_segments)} remote segments, "
                         f"got {len(hops)} hops")
    for seg, hop in zip(remote_segments, hops):
        if (hop.start, hop.end) != (seg.start, seg.end):
            raise ValueError(f"a hop of layers {hop.start}-{hop.end} where the plan has "
                             f"{seg.start}-{seg.end}")
    if "_gmlx_split" in model.__dict__ or "_gmlx_split" in trunk.__dict__:
        raise ValueError("this model is already split")
    split = Split(model, trunk, adapter, plan, hops, costs=costs)
    object.__setattr__(trunk, "_gmlx_split", split)
    object.__setattr__(model, "_gmlx_split", split)
    trunk.__class__ = _trunk_class(type(trunk))
    model.__class__ = _owner_class(type(model))
    return split


def _share(p, p0) -> float:
    """``p``'s KV bytes per byte of ``p0``'s, by layers when ``p0``'s
    are 0."""
    if p0.kv_bytes > 0:
        return p.kv_bytes / p0.kv_bytes
    return (p.end - p.start) / max(1, p0.end - p0.start)


def _phase(h) -> str:
    """The calling thread's phase, or one by the forward's width. A
    single-token forward runs as decode even if the batch wrapper tagged
    a VLM generate step as prefill."""
    from gmlx.serve import cb_phase

    if h.ndim > 1 and h.shape[1] <= 1:
        return "decode"
    ph = cb_phase.snapshot()[0]
    if ph in ("prefill", "decode"):
        return ph
    return "prefill" if h.ndim > 1 and h.shape[1] > 1 else "decode"


def _derived(base, role: str, ns: dict):
    """The subclass of ``base`` for ``role``, made once, with ``base``'s
    module, name and qualified name."""
    with _CLASSES_LOCK:
        cls = _CLASSES.get((base, role))
        if cls is None:
            cls = type(base.__name__, (base,), {
                "__module__": base.__module__, "__qualname__": base.__qualname__,
                "_gmlx_split_base": base, **ns})
            _CLASSES[(base, role)] = cls
        return cls


def _trunk_class(base):
    call = base.__call__

    @functools.wraps(call)
    def __call__(self, *args, **kwargs):
        return self.__dict__["_gmlx_split"].forward(self, args, kwargs)
    return _derived(base, "trunk", {"__call__": __call__})


def _owner_class(base):
    def make_cache(self):
        return self.__dict__["_gmlx_split"].make_cache()

    ns: dict = {"make_cache": make_cache}
    if callable(getattr(base, "fused_greedy_decode", None)):
        ns["fused_greedy_decode"] = None
    return _derived(base, "owner", ns)
