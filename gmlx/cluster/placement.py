"""Where each layer of a split model runs.

:func:`plan_split` places contiguous layer ranges on this Mac (the
coordinator) and on the paired Macs that offer room. Each layer is priced
from the GGUF: the bytes of its ``blk.N.`` tensors and its KV per token
(``capacity.boot_costs``) at the planned context and width. The
coordinator holds the first range, the embedding and the head; each other
Mac holds one range. The hidden state goes out to each follower and comes
back to the coordinator in turn, so the Macs form a star.

The preference order:

1. No split when the model fits this Mac (``split: auto``).
2. The fewest Macs.
3. The least estimated time, from a profile's per-node layer times and,
   for a Mac it does not cover, the chip estimates (``gmlx.cluster.prior``):
   by ``objective``, the time of a decode token, of a prefill chunk, or
   (``balanced``) their weighted sum, each over its time on this Mac
   alone. A hop costs its link's round trip, and in a prefill chunk what
   the chunk crosses it as out and back (its hidden state and the
   family's carry for that hop's layers, ``ClusterSpec.hop``) at the
   link's rate. Without a profile, Macs of one chip tie here, as do Macs
   of a chip the estimates do not know.
4. A thin coordinator when one paired Mac fits the whole model: this Mac
   keeps the embedding, the head and the fewest layers it may, and that
   Mac holds every other layer. Where that Mac is the faster, the times
   reach this cut by themselves.
5. The most layers on the coordinator, then on each Mac in turn.

Ties after that break on the node names, so the same inputs always give
the same plan. :func:`plan_for` prices a GGUF and plans it.
"""
from __future__ import annotations

import logging
import math
import os
import re
import statistics
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Sequence

from .contract import ClusterSpec, HopWire
from .segment import Segment, block_of, split

_log = logging.getLogger(__name__)
_CHIP_GEN_RE = re.compile(r"\bM(\d+)\b", re.IGNORECASE)


def _chip_nax(chip: str) -> bool | None:
    """Whether ``chip`` (e.g. 'Apple M5 Max') supports NAX (M5+), or None if unknown."""
    m = _CHIP_GEN_RE.search(chip or "")
    if m is None:
        return None
    return int(m.group(1)) >= 5

KIND_LOCAL = "local"
KIND_SPLIT = "split"
# A whole request sent to a Mac that holds the model is a later plan kind,
# "replica"; no plan has it yet.
KINDS = (KIND_LOCAL, KIND_SPLIT)
POLICIES = ("auto", "never", "always")
# What the times choose the cuts for, and the prefill share of balanced.
OBJECTIVES = ("balanced", "decode", "prefill")
PREFILL_WEIGHT = 0.5
# The prefill chunk a plan prices when the server's step is not set.
CHUNK = 2048
# The most orders of the paired Macs one plan ranks, and the most partial
# orders its search may visit to find them.
MAX_ORDERS = 2000
MAX_STEPS = 50000
# A link's transport when the profile names none.
_TRANSPORT = "tcp"
# Balanced costs are fractions of this Mac's time alone, as integers.
_SCALE = 10**12


@dataclass(frozen=True)
class LayerCosts:
    """What a model costs, layer by layer. ``kv`` holds each layer's KV
    cost entries ``(window, bytes_per_token)`` (``mem_preflight``);
    ``spread_kv`` holds entries no one layer owns, charged to each range
    by its share of the layers. ``overhead_bytes`` is held on every node
    beside its weights and KV: the prefill transient at the planned
    depth."""

    weights: tuple[int, ...]
    kv: tuple[tuple, ...]
    head_bytes: int = 0
    shared_bytes: int = 0
    extra_bytes: int = 0
    spread_kv: tuple = ()
    overhead_bytes: int = 0
    # What a decode step reads of each layer (its routed experts at the
    # share a token picks), the parameters a token runs through in each,
    # and what a step reads of the head: the chip estimates read them
    # (gmlx.cluster.prior), and so does this Mac's measured layer time.
    step_bytes: tuple = ()
    step_params: tuple = ()
    head_step_bytes: int = 0
    # What one token crosses each hop as, out and back, by its layers.
    hop: HopWire = HopWire()
    # Optional per-offer transient overhead estimator (pricing a peer's own
    # room cap and NAX capability instead of the coordinator's).
    overhead_for: Callable[..., int] | None = field(
        default=None, compare=False, repr=False)

    def __post_init__(self):
        if len(self.kv) != len(self.weights):
            raise ValueError(f"{len(self.weights)} layer weights and {len(self.kv)} "
                             f"layer KV costs")

    @property
    def n_layers(self) -> int:
        return len(self.weights)


@dataclass(frozen=True)
class Offer:
    """The room one Mac offers this model, in bytes. ``local`` marks this
    Mac. ``estimated`` marks a room priced from the Mac's RAM, when its
    server quoted no offer. ``chip`` and ``gpu_cores`` are what the Mac
    reports of its chip, 0 cores when it reports none."""

    name: str
    room_bytes: int
    local: bool = False
    estimated: bool = False
    node_id: str = ""
    chip: str = ""
    gpu_cores: int = 0
    ram_bytes: int = field(default=0, compare=False)


@dataclass(frozen=True)
class Pins:
    """Placement fixed by config or the command line: the Macs by name in
    layer order (including this Mac and at least one paired Mac), and the
    layer each Mac after the first starts at."""

    nodes: tuple[str, ...] = ()
    cuts: tuple[int, ...] = ()

    @classmethod
    def of(cls, setting) -> "Pins | None":
        """The pins of a model's cluster setting, or None."""
        nodes = tuple(getattr(setting, "nodes", ()) or ())
        cuts = tuple(getattr(setting, "cuts", ()) or ())
        return cls(nodes, cuts) if nodes or cuts else None


@dataclass(frozen=True)
class Profile:
    """Times by node name: seconds per layer per decode token
    (``layer_s``), seconds per layer per prefill token (``prefill_s``)
    and per prefill chunk whatever its tokens (``prefill_fixed_s``, 0 when
    absent), the round trip of one hop to the node, and the rate of its
    link in bytes per second, a rate under 1 read as none. A node with a
    round trip and no rate takes the median rate of the rated nodes on its
    link's ``transport`` (tcp when absent). ``source`` names where they
    came from, for the plan's reason."""

    layer_s: Mapping[str, float] = field(default_factory=dict)
    hop_s: Mapping[str, float] = field(default_factory=dict)
    source: str = "profile"
    prefill_s: Mapping[str, float] = field(default_factory=dict)
    prefill_fixed_s: Mapping[str, float] = field(default_factory=dict)
    link_bytes_per_s: Mapping[str, float] = field(default_factory=dict)
    transport: Mapping[str, str] = field(default_factory=dict)

    def rates(self) -> dict:
        """Each timed node's link rate, as the planner reads it."""
        rated = {n: float(r) for n, r in self.link_bytes_per_s.items()
                 if isinstance(r, (int, float)) and not isinstance(r, bool)
                 and math.isfinite(r) and r >= 1.0}
        via = self.transport
        out = dict(rated)
        for name in self.hop_s:
            if name in out:
                continue
            same = [r for n, r in rated.items()
                    if via.get(n, _TRANSPORT) == via.get(name, _TRANSPORT)]
            if same:
                out[name] = statistics.median(same)
        return out


@dataclass(frozen=True)
class Placement:
    """Layers ``[start, end)`` on ``node``, and what they need there."""

    node: str
    start: int
    end: int
    weight_bytes: int
    kv_bytes: int
    need_bytes: int
    room_bytes: int
    estimated: bool = False

    @property
    def fits(self) -> bool:
        return self.need_bytes <= self.room_bytes

    def to_json(self) -> dict:
        return {"node": self.node, "start": self.start, "end": self.end,
                "weight_bytes": self.weight_bytes, "kv_bytes": self.kv_bytes,
                "need_bytes": self.need_bytes, "room_bytes": self.room_bytes,
                "room_estimated": self.estimated, "fits": self.fits}


@dataclass(frozen=True)
class Plan:
    """A placement and the reason for each choice. ``kind`` is local (the
    model stays on this Mac, whether or not it fits) or split. A split
    always has two Macs or more in layer order from layer 0, with
    ``coordinator_index`` naming this Mac (which handles requests, the
    embedding and the head)."""

    kind: str
    placements: tuple[Placement, ...]
    ctx: int
    width: int
    fits: bool
    thin: bool = False
    est_token_s: float | None = None
    reasons: tuple[str, ...] = ()
    # The estimated time of one prefill chunk of ``chunk`` tokens, and
    # what the cuts were chosen for.
    est_prefill_s: float | None = None
    objective: str = "decode"
    chunk: int = CHUNK
    # Largest context (<= ctx) that fits weights + KV + transient.
    fit_ctx: int | None = None
    coordinator_index: int = 0

    def __post_init__(self):
        if self.kind == KIND_SPLIT and (
            len(self.placements) < 2
            or self.placements[0].start != 0
            or not 0 <= self.coordinator_index < len(self.placements)
        ):
            raise ValueError(
                "a split places layers from 0 on at least two Macs with a valid "
                "coordinator_index"
            )

    @property
    def cuts(self) -> tuple[int, ...]:
        return tuple(p.start for p in self.placements[1:])

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(p.node for p in self.placements)

    @property
    def coordinator(self) -> Placement:
        return self.placements[self.coordinator_index]

    @property
    def remote_placements(self) -> tuple[Placement, ...]:
        return tuple(p for i, p in enumerate(self.placements) if i != self.coordinator_index)

    @property
    def remote_nodes(self) -> tuple[str, ...]:
        return tuple(p.node for p in self.remote_placements)

    def segments(self, spec: ClusterSpec) -> list[Segment]:
        """The segments of a split in layer order, with ``coordinator_index`` marked."""
        return split(spec, self.cuts, coordinator_index=self.coordinator_index)

    def to_json(self) -> dict:
        out = {"kind": self.kind, "fits": self.fits, "thin": self.thin,
               "ctx": self.ctx, "width": self.width, "nodes": list(self.nodes),
               "cuts": list(self.cuts),
               "coordinator_index": self.coordinator_index,
               "coordinator": self.coordinator.node if self.placements else None,
               "est_token_s": self.est_token_s,
               "est_prefill_s": self.est_prefill_s, "objective": self.objective,
               "chunk": self.chunk,
               "placements": [
                   {**p.to_json(), "coordinator": i == self.coordinator_index}
                   for i, p in enumerate(self.placements)
               ],
               "reasons": list(self.reasons)}
        if self.fit_ctx is not None:
            out["fit_ctx"] = self.fit_ctx
        return out


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


def _span(layers) -> str:
    a, b = layers
    return f"layer {a}" if b - a == 1 else f"layers {a}-{b - 1}"


def _coord_ok(spec: ClusterSpec | None, a: int, b: int, coord_idx: int) -> bool:
    if spec is None:
        return True
    if spec.coordinator_first_only and coord_idx != 0:
        return False
    if spec.coordinator_needs_any and not any(a <= i < b for i in spec.coordinator_needs_any):
        return False
    return True


class _Pricer:
    """Bytes and times of layer ranges, from prefix sums."""

    def __init__(self, costs: LayerCosts, ctx: int, width: int, profile: Profile | None,
                 objective: str = "decode", weight: float = PREFILL_WEIGHT,
                 chunk: int = CHUNK, *, weights_only: bool = False,
                 hold_at_cap: bool = False, overcommit: bool = False):
        from gmlx.serve.mem_preflight import span_tokens

        n = costs.n_layers
        self.costs, self.n, self.profile = costs, n, profile
        self.ctx, self.width = int(ctx), int(width)
        self.weights_only = weights_only
        self.hold_at_cap = hold_at_cap
        self.overcommit = overcommit
        self.weight, self.chunk = float(weight), max(1, int(chunk))
        # A prefill-only profile plans for prefill when objective is prefill;
        # a profile with decode times requires prefill times for every decoded
        # node before switching off decode, and balanced always needs both.
        has_decode = profile is not None and bool(profile.layer_s)
        has_prefill = profile is not None and bool(profile.prefill_s)
        all_prefill = (
            profile is not None
            and has_prefill
            and (not has_decode or all(k in profile.prefill_s for k in profile.layer_s))
        )
        if objective == "prefill":
            self.prefill = all_prefill
            self.objective = "prefill" if all_prefill else "decode"
        elif objective == "balanced":
            self.prefill = has_decode and all_prefill
            self.objective = "balanced" if self.prefill else "decode"
        else:
            self.prefill = has_decode and all_prefill
            self.objective = "decode"
        self.w = [0] * (n + 1)
        self.k = [0.0] * (n + 1)
        for i in range(n):
            kv = sum(bpt * span_tokens(win, ctx) for win, bpt in costs.kv[i])
            self.w[i + 1] = self.w[i] + int(costs.weights[i])
            self.k[i + 1] = self.k[i] + kv * width
        self.spread = sum(bpt * span_tokens(win, ctx) for win, bpt in costs.spread_kv) * width
        # A hop's bytes per token out and back: a part per layer before
        # its range and a part per layer in it.
        hw = costs.hop
        self.hop_each = 2 * int(hw.each) + int(hw.out_each)
        # A prefill chunk's planned next-chunk ids, per token of the chunk,
        # which only a prefill chunk's per-byte cost reads.
        self.planned = hw.sent_planned(self.chunk, self.chunk) / self.chunk
        self.before = [0] * (n + 1)
        self.inside = [0] * (n + 1)
        for i in range(n):
            self.before[i + 1] = self.before[i] + (
                int(hw.out_before[i]) if i < len(hw.out_before) else 0)
            self.inside[i + 1] = self.inside[i] + sum(int(t[i]) for t in (
                hw.out_layer, hw.back_layer) if i < len(t))
        self.rates = profile.rates() if profile is not None else {}

    def wire(self, a: int, b: int) -> int:
        """The bytes one token crosses the hop of layers ``[a, b)`` as, out
        and back (``LayerCosts.hop``)."""
        return self.hop_each + self.before[a] + self.inside[b] - self.inside[a]

    def weights(self, a: int, b: int, coordinator: bool) -> int:
        c = self.costs
        return (self.w[b] - self.w[a] + c.shared_bytes + c.extra_bytes
                + (c.head_bytes if coordinator else 0))

    def kv(self, a: int, b: int) -> int:
        if self.weights_only or self.ctx <= 0:
            return 0
        return int(self.k[b] - self.k[a] + self.spread * (b - a) / max(1, self.n))

    def kv_at(self, a: int, b: int, ctx: int) -> int:
        if ctx <= 0:
            return 0
        from gmlx.serve.mem_preflight import span_tokens

        total = 0.0
        for i in range(a, b):
            total += sum(bpt * span_tokens(win, ctx) for win, bpt in self.costs.kv[i])
        spread = sum(bpt * span_tokens(win, ctx)
                     for win, bpt in self.costs.spread_kv) * ((b - a) / max(1, self.n))
        return int((total + spread) * self.width)

    def overhead(self, offer: Offer, *, ctx: int | None = None,
                 hold_at_cap: bool | None = None) -> int:
        if self.weights_only:
            return 0
        eff_ctx = self.ctx if ctx is None else ctx
        eff_hold = self.hold_at_cap if hold_at_cap is None else hold_at_cap
        ov_fn = self.costs.overhead_for
        if ov_fn is None:
            return int(self.costs.overhead_bytes)
        if ctx is None and not eff_hold:
            return int(ov_fn(offer))
        try:
            return int(ov_fn(offer, ctx=eff_ctx, hold_at_cap=eff_hold))
        except TypeError:
            return int(ov_fn(offer))

    def place(self, offer: Offer, a: int, b: int, coordinator: bool, *,
              ctx: int | None = None, hold_at_cap: bool | None = None) -> Placement:
        w = self.weights(a, b, coordinator)
        kv = self.kv(a, b) if ctx is None else self.kv_at(a, b, ctx)
        ov = self.overhead(offer, ctx=ctx, hold_at_cap=hold_at_cap)
        return Placement(offer.name, a, b, w, kv, w + kv + ov,
                         int(offer.room_bytes), offer.estimated)

    def weights_fit(self, offer: Offer, a: int, b: int, coordinator: bool, *,
                    overcommit: bool | None = None) -> bool:
        oc = self.overcommit if overcommit is None else overcommit
        if oc:
            return True
        return self.weights(a, b, coordinator) <= int(offer.room_bytes)

    def fits(self, offer: Offer, a: int, b: int, coordinator: bool) -> bool:
        if self.overcommit and self.weights_only:
            return True
        return self.place(offer, a, b, coordinator).fits

    def fit_ctx_for(self, order: Sequence[Offer], cuts: Sequence[int], *,
                    coord_idx: int = 0, overcommit: bool = False) -> int:
        """Largest context (0..``self.ctx``) that fits every Mac in ``order``,
        or -1 when weights alone do not fit (unless ``overcommit``)."""
        bounds = list(zip((0, *cuts), (*cuts, self.n)))
        if not all(self.weights_fit(o, a, b, j == coord_idx, overcommit=overcommit)
                   for j, (o, (a, b)) in enumerate(zip(order, bounds))):
            return -1
        if all(self.place(o, a, b, j == coord_idx).fits
               for j, (o, (a, b)) in enumerate(zip(order, bounds))):
            return self.ctx

        def fits_at(d: int) -> bool:
            return all(
                self.place(o, a, b, j == coord_idx, ctx=d, hold_at_cap=True).fits
                for j, (o, (a, b)) in enumerate(zip(order, bounds))
            )

        if not fits_at(0):
            return 0
        lo, hi = 0, max(0, self.ctx - 1)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits_at(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _phase(self, order: Sequence[Offer], phase: str):
        """Seconds per layer, per hop and per byte a token crosses the hop
        as of each node of ``order``, for one decode token or one prefill
        chunk."""
        p = self.profile
        hops = [float(p.hop_s.get(o.name, 0.0)) for o in order]
        if phase == "decode":
            return [float(p.layer_s[o.name]) for o in order], hops, [0.0] * len(order)
        # The chunk crosses each hop out and back at its link's rate, past
        # the round trip.
        per_byte = [self.chunk / self.rates[o.name] if o.name in self.rates else 0.0
                    for o in order]
        return [float(p.prefill_fixed_s.get(o.name) or 0.0)
                + float(p.prefill_s[o.name]) * self.chunk for o in order], hops, per_byte

    def times(self, order: Sequence[Offer], phase: str | None = None, *,
              coord_idx: int = 0):
        """Costs per layer and per hop for each node of ``order``, integer
        nanoseconds of a decode token or of a prefill chunk, or under
        ``balanced`` their weighted sum, each over its time with every
        layer on ``order[coord_idx]``; and the cost per byte of what a token
        crosses the hop as (:meth:`wire`). None when the profile does not
        cover every node."""
        p = self.profile
        if p is None:
            return None
        mode = phase or self.objective
        if mode == "prefill":
            if any(o.name not in p.prefill_s for o in order):
                return None
        elif mode == "balanced":
            if any(o.name not in p.layer_s or o.name not in p.prefill_s for o in order):
                return None
        elif any(o.name not in p.layer_s for o in order):
            return None
        if mode != "balanced":
            per, hop, per_byte = self._phase(order, mode)
            return ([round(x * 1e9) for x in per], [round(x * 1e9) for x in hop],
                    [x * 1e9 for x in per_byte])
        (dp, dh, _), (pp, ph, pb) = self._phase(order, "decode"), self._phase(order, "prefill")
        d0, p0 = dp[coord_idx] * self.n, pp[coord_idx] * self.n
        if d0 <= 0 or p0 <= 0:
            # Only a Profile made by hand gets here: planner_profile's
            # times are all above 0 (load, measure and the estimates drop
            # the rest).
            return self.times(order, "decode", coord_idx=coord_idx)
        w = self.weight
        mix = [((1 - w) * a / d0 + w * b / p0) * _SCALE for a, b in zip(dp, pp)]
        hops = [((1 - w) * a / d0 + w * b / p0) * _SCALE for a, b in zip(dh, ph)]
        return [round(x) for x in mix], [round(x) for x in hops], [w * x / p0 * _SCALE
                                                                    for x in pb]

    def hop_cost(self, times, j: int, a: int, b: int, *, coord_idx: int = 0) -> int:
        """The cost of node ``j``'s hop for layers ``[a, b)`` (0 for the
        coordinator's range), in the units of ``times``."""
        if j == coord_idx:
            return 0
        return times[1][j] + (round(times[2][j] * (self.wire(a, b) + self.planned))
                              if times[2][j] else 0)


def _token_ns(pr: _Pricer, times, order_len: int, bounds, *, coord_idx: int = 0) -> int:
    return sum((b - a) * times[0][j] + pr.hop_cost(times, j, a, b, coord_idx=coord_idx)
               for j, (a, b) in enumerate(bounds[:order_len]))


def _rank(pr: _Pricer, order: Sequence[Offer], cuts: Sequence[int], timed: bool = True, *,
          coord_idx: int = 0):
    """The rank :func:`_best_cuts` gives ``cuts`` of ``order``."""
    t = pr.times(order, coord_idx=coord_idx) if timed else None
    bounds = list(zip((0, *cuts), (*cuts, pr.n)))
    return (0, _token_ns(pr, t, len(order), bounds, coord_idx=coord_idx)) if t else (1, 0)


def _best_cuts(pr: _Pricer, order: Sequence[Offer], legal: Sequence[int], timed: bool = True, *,
               coord_idx: int = 0, spec: ClusterSpec | None = None):
    """The cuts of ``order`` (coordinator at ``coord_idx``) that fit, by
    least weight overflow when overcommitting, then least token time when
    ``timed``, then the most layers early. ``(rank, cuts)`` or None."""
    k, n = len(order), pr.n
    bnd = [0, *legal, n]
    last = len(bnd) - 1
    times = pr.times(order, coord_idx=coord_idx) if timed else None
    memo: dict = {}

    def best(j: int, x: int):
        key = (j, x)
        if key in memo:
            return memo[key]
        a = bnd[x]
        is_coord = j == coord_idx
        out = None

        def took(b: int) -> int:
            return (0 if times is None
                    else (b - a) * times[0][j] + pr.hop_cost(times, j, a, b,
                                                             coord_idx=coord_idx))

        def overflow(b: int) -> int:
            if not (pr.overcommit and pr.weights_only):
                return 0
            return max(0, pr.weights(a, b, is_coord) - int(order[j].room_bytes))

        if j == k - 1:
            if pr.fits(order[j], a, n, is_coord) and (
                    not is_coord or _coord_ok(spec, a, n, coord_idx)):
                out = (overflow(n), took(n), ())
        else:
            # Leave one boundary for each Mac after this one.
            for y in range(x + 1, last - (k - 2 - j)):
                b = bnd[y]
                if not pr.fits(order[j], a, b, is_coord):
                    break
                if is_coord and not _coord_ok(spec, a, b, coord_idx):
                    continue
                sub = best(j + 1, y)
                if sub is None:
                    continue
                cand = (overflow(b) + sub[0], took(b) + sub[1], (-b,) + sub[2])
                if out is None or cand < out:
                    out = cand
        memo[key] = out
        return out

    got = best(0, 0)
    if got is None:
        return None
    _ov, t, neg = got
    return ((0, t) if times is not None else (1, 0)), tuple(-c for c in neg)


def _placements(pr: _Pricer, order: Sequence[Offer], cuts: Sequence[int], *,
                ctx: int | None = None, coord_idx: int = 0):
    bounds = list(zip((0, *cuts), (*cuts, pr.n)))
    return tuple(pr.place(o, a, b, j == coord_idx, ctx=ctx)
                 for j, (o, (a, b)) in enumerate(zip(order, bounds)))


def _est(pr: _Pricer, order, cuts, phase: str = "decode", *,
         coord_idx: int = 0) -> float | None:
    if phase == "prefill" and not pr.prefill:
        return None
    times = pr.times(order, phase, coord_idx=coord_idx)
    if times is None:
        return None
    bounds = list(zip((0, *cuts), (*cuts, pr.n)))
    return _token_ns(pr, times, len(order), bounds, coord_idx=coord_idx) / 1e9


def _orders(pr: _Pricer, me: Offer, peers: Sequence[Offer], r: int, legal: Sequence[int],
            budget: list, pinned: bool = False, *, coord_idx: int = 0,
            spec: ClusterSpec | None = None):
    """The full orders of ``r`` of ``peers`` plus ``me`` at ``coord_idx``
    that may hold the model, each of the others ranked the same as one of
    these. ``budget[0]`` is the orders still to give and ``budget[1]`` the
    partial orders still to visit; at 0 either one stops the search.
    ``pinned``: ``legal`` are the pinned cuts, and each Mac holds the one
    range between two of them its place in the order gives it."""
    n = pr.n
    k = r + 1
    bnd = [0, *legal, n]
    last = len(bnd) - 1
    c = pr.costs
    base_each = int(c.shared_bytes) + int(c.extra_bytes)
    range_pairs = zip(bnd, bnd[1:]) if coord_idx > 0 else zip(bnd[1:], bnd[2:])
    least_base = min(pr.w[b] - pr.w[a] + pr.kv(a, b) + base_each
                     for a, b in range_pairs)
    p = pr.profile
    ov_by_name = {o.name: pr.overhead(o) for o in peers}

    def eff(o: Offer) -> int:
        return int(o.room_bytes) - ov_by_name[o.name]

    def same(o: Offer):
        t = None if p is None else (
            p.layer_s.get(o.name), p.hop_s.get(o.name), p.prefill_s.get(o.name),
            p.prefill_fixed_s.get(o.name), pr.rates.get(o.name))
        return int(o.room_bytes), ov_by_name[o.name], o.estimated, t

    skip_room_prune = bool(pr.overcommit and pr.weights_only)
    groups: dict = {}
    for o in peers:
        if skip_room_prune or eff(o) >= least_base:
            groups.setdefault(same(o), []).append(o)
    kinds = sorted(groups.values(),
                   key=lambda g: (-eff(g[0]), -int(g[0].room_bytes), g[0].name))
    used = [0] * len(kinds)
    order: list = []

    def reach_raw(o: Offer, x: int, is_coord: bool) -> int:
        y = x
        while y < last and pr.fits(o, bnd[x], bnd[y + 1], is_coord):
            y += 1
        return y

    def max_reach(o: Offer, x: int, j: int, is_coord: bool) -> int:
        if pinned:
            if x >= last:
                return -1
            if not pr.fits(o, bnd[x], bnd[x + 1], is_coord):
                return -1
            if is_coord and not _coord_ok(spec, bnd[x], bnd[x + 1], coord_idx):
                return -1
            return x + 1
        hi_x = min(x, last - (k - j))
        hi_y = last - (k - 1 - j)
        if hi_x < j:
            return -1
        if x == hi_x and x < hi_y:
            y = x
            while y < hi_y and pr.fits(o, bnd[x], bnd[y + 1], is_coord):
                y += 1
            if y > x and (not is_coord or _coord_ok(spec, bnd[x], bnd[y], coord_idx)):
                return y
        best = -1
        for xx in range(hi_x, j - 1, -1):
            y = xx
            while y < hi_y and pr.fits(o, bnd[xx], bnd[y + 1], is_coord):
                y += 1
            if y > xx and (not is_coord or _coord_ok(spec, bnd[xx], bnd[y], coord_idx)):
                if y > best:
                    best = y
                if best == hi_y:
                    return best
        return best

    def span(g) -> int:
        o, y, most = g[0], 0, 0
        start_x = 0 if coord_idx > 0 else 1
        for x in range(start_x, last):
            y = max(y, x)
            while y < last and pr.fits(o, bnd[x], bnd[y + 1], False):
                y += 1
            most = max(most, y - x)
        return most

    spans = [span(g) for g in kinds]
    me_span = max(
        (y - xx for xx in range(0, last)
         for y in [reach_raw(me, xx, True)]
         if y > xx and _coord_ok(spec, bnd[xx], bnd[y], coord_idx)),
        default=0,
    )
    if me_span == 0:
        return
    me_eff = int(me.room_bytes) - pr.overhead(me) - int(c.head_bytes)

    def walk(x: int):
        j = len(order)
        if budget[0] <= 0 or budget[1] <= 0:
            return
        if j == k:
            if x == last:
                budget[0] -= 1
                yield tuple(order)
            return
        slots = k - j
        a = bnd[x]
        # Less a byte a range for the rounding of each range's KV.
        need = pr.w[n] - pr.w[a] + pr.kv(a, n) + slots * (base_each - 1)
        if not skip_room_prune:
            left = [eff(g[i]) for g, u in zip(kinds, used) for i in range(u, len(g))]
            if j <= coord_idx:
                left.append(me_eff)
            left.sort(reverse=True)
            if len(left) < slots or sum(left[:slots]) < need:
                return
        # The legal ranges left need as many from the Macs still to place.
        most = sorted((s for s, g, u in zip(spans, kinds, used) for _ in range(u, len(g))),
                      reverse=True)
        if j <= coord_idx:
            if me_span + sum(most[:slots - 1]) < last - x:
                return
        elif sum(most[:slots]) < last - x:
            return
        if j == coord_idx:
            y = max_reach(me, x, j, True)
            if y < 0:
                return
            order.append(me)
            yield from walk(y)
            order.pop()
            return
        for i, g in enumerate(kinds):
            if used[i] < len(g):
                o = g[used[i]]
                y = max_reach(o, x, j, False)
                if y < 0:
                    continue
                if budget[1] <= 0:
                    return
                budget[1] -= 1
                used[i] += 1
                order.append(o)
                yield from walk(y)
                order.pop()
                used[i] -= 1

    yield from walk(0)


def _split_plan(pr: _Pricer, order, cuts, ctx, width, fits, reasons, *, thin=False,
                timed=True, fit_ctx: int | None = None, coord_idx: int = 0) -> Plan:
    prefill = _est(pr, order, cuts, "prefill", coord_idx=coord_idx) if timed else None
    unrated = [o.name for j, o in enumerate(order) if j != coord_idx and o.name not in pr.rates] \
        if prefill is not None and pr.hop_each else []
    if unrated:
        reasons = [*reasons, f"the {pr.profile.source} has no link rate for "
                   f"{', '.join(unrated)}, so a prefill chunk's hop there costs only its "
                   "round trip"]
    placed_ctx = fit_ctx if (fit_ctx is not None and fit_ctx < ctx) else None
    return Plan(KIND_SPLIT, _placements(pr, order, cuts, ctx=placed_ctx, coord_idx=coord_idx),
                ctx, width, fits, thin=thin,
                est_token_s=_est(pr, order, cuts, coord_idx=coord_idx) if timed else None,
                reasons=tuple(reasons),
                est_prefill_s=prefill, objective=pr.objective, chunk=pr.chunk,
                fit_ctx=fit_ctx, coordinator_index=coord_idx)


def _chose(pr: _Pricer) -> str:
    """What the cuts were chosen for, for the plan's reason."""
    chunk = f"prefill time per {pr.chunk}-token chunk"
    if pr.objective == "prefill":
        return f"the least estimated {chunk}"
    if pr.objective == "balanced":
        return (f"the least sum of token time and {chunk}, each over its time on this "
                f"Mac alone, weighted {1 - pr.weight:g} and {pr.weight:g}")
    return "the least estimated token time"


def _room_notes(offers: Sequence[Offer]) -> list[str]:
    return [f"{o.name}'s room is estimated from its RAM: its server quotes no offer"
            for o in offers if o.estimated]


def plan_split(layer_costs: LayerCosts, spec: ClusterSpec, offers: Sequence[Offer], *,
               ctx: int, width: int = 1, policy: str = "auto", pins: Pins | None = None,
               profile: Profile | None = None, short: str | None = None,
               objective: str = "balanced", prefill_weight: float = PREFILL_WEIGHT,
               chunk: int = CHUNK, overcommit: bool | None = None) -> Plan:
    """The plan for a model of ``layer_costs`` cut as ``spec`` allows,
    over ``offers`` (this Mac's is the one marked ``local``), with KV for
    ``width`` requests of ``ctx`` tokens. ``policy`` is the model's split
    setting. ``pins`` fix the Macs, the cuts or both. ``short``, under
    ``auto``, says why a load of the whole model on this Mac fell short
    as its build measured it: the plan splits it whatever the priced fit
    says. ``objective`` is what the profile's times choose the cuts for:
    ``decode`` the least token time, ``prefill`` the least time of a
    ``chunk``-token prefill chunk, ``balanced`` their sum weighted
    ``prefill_weight`` for prefill. A profile without prefill times plans
    for decode."""
    if policy not in POLICIES:
        raise ValueError(f"split policy {policy!r} is not one of {', '.join(POLICIES)}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective {objective!r} is not one of {', '.join(OBJECTIVES)}")
    if not 0.0 <= float(prefill_weight) <= 1.0:
        raise ValueError(f"prefill weight {prefill_weight!r} is not between 0 and 1")
    if layer_costs.n_layers != spec.n_layers:
        raise ValueError(f"costs for {layer_costs.n_layers} layers, and the model has "
                         f"{spec.n_layers}")
    pins = pins or Pins()
    if len(pins.nodes) == 1:
        raise ValueError(f"the pinned nodes name only {pins.nodes[0]}: a split takes this "
                         "Mac and at least one paired Mac")
    offers = list(offers)
    mine = [o for o in offers if o.local]
    if len(mine) != 1:
        raise ValueError("exactly one offer is this Mac's")
    me = mine[0]
    peers = sorted((o for o in offers if not o.local), key=lambda o: o.name)
    if len({o.name for o in offers}) != len(offers):
        raise ValueError("two offers carry the same name")
    ctx, width = int(ctx), max(1, int(width))
    if ctx < 1:
        raise ValueError(f"ctx must be >= 1, got {ctx}")
    if overcommit is None:
        from gmlx.memory.ceiling import overcommit as _overcommit

        overcommit = _overcommit()
    pr = _Pricer(layer_costs, ctx, width, profile, objective, prefill_weight, chunk)
    n = spec.n_layers
    whole = pr.place(me, 0, n, True)
    whole_weights_fit = whole.weight_bytes <= whole.room_bytes
    at = f"at {ctx} tokens x {width}"

    def local(fits: bool, *why: str, fit_ctx: int | None = None) -> Plan:
        return Plan(KIND_LOCAL, (whole,), ctx, width, fits, reasons=tuple(why),
                    objective=pr.objective, chunk=pr.chunk, fit_ctx=fit_ctx)

    if policy == "never":
        return local(bool(overcommit) or whole_weights_fit,
                     "split: never keeps the model on this Mac")
    here = f"{'fits' if whole.fits else 'does not fit'} this Mac {at}: needs " \
           f"{_gb(whole.need_bytes)} of {_gb(whole.room_bytes)}"
    if policy == "auto" and short:
        here = f"does not fit this Mac: {short}"
    elif policy == "auto" and whole_weights_fit:
        if whole.fits:
            return local(True, here, fit_ctx=ctx)
        fit_ctx = pr.fit_ctx_for((me,), (), overcommit=bool(overcommit))
        note = (f"weights fit this Mac ({_gb(whole.weight_bytes)} of "
                f"{_gb(whole.room_bytes)}), up to {fit_ctx} tokens of {ctx}")
        return local(True, note, fit_ctx=fit_ctx)
    reasons = [here if policy == "auto" else f"split: always splits it ({here})"]
    if not spec.cuts:
        return local(whole_weights_fit, *reasons, "this model has no legal cut")
    if not peers:
        return local(whole_weights_fit, *reasons, "no paired Mac offers room")

    pinned_coord: int | None = None
    if pins.nodes:
        if len(set(pins.nodes)) != len(pins.nodes):
            seen: set = set()
            dup = next(m for m in pins.nodes if m in seen or seen.add(m))
            return local(whole_weights_fit, *reasons,
                         f"the pinned nodes name {dup} more than once")
        if me.name not in pins.nodes:
            return local(whole_weights_fit, *reasons,
                         f"the pinned nodes ({', '.join(pins.nodes)}) do not include this "
                         f"Mac, {me.name}")
        pinned_coord = pins.nodes.index(me.name)
        if spec.coordinator_first_only and pinned_coord != 0:
            why = spec.coordinator_reason or "this model keeps layer 0 on the coordinator"
            return local(whole_weights_fit, *reasons,
                         f"the pinned nodes place {me.name} at position "
                         f"{pinned_coord + 1}, but {why}")
        by_name = {o.name: o for o in peers}
        missing = [m for m in pins.nodes if m != me.name and m not in by_name]
        if missing:
            return local(whole_weights_fit, *reasons, f"pinned {missing[0]} offers no room: it is "
                         f"not paired or not up")
        orders = [tuple(me if m == me.name else by_name[m] for m in pins.nodes)]
        reasons.append(f"nodes pinned: {', '.join(pins.nodes)}")
    else:
        orders = None
    if pins.cuts:
        try:
            split(spec, pins.cuts)
        except ValueError as e:
            return local(whole_weights_fit, *reasons, f"the pinned cuts: {e}")
        if pins.nodes and len(pins.cuts) != len(pins.nodes) - 1:
            return local(whole_weights_fit, *reasons, f"{len(pins.nodes)} pinned nodes take "
                         f"{len(pins.nodes) - 1} cuts, and {len(pins.cuts)} are pinned")
        if pinned_coord is not None:
            bnds = list(zip((0, *pins.cuts), (*pins.cuts, n)))
            ca, cb = bnds[pinned_coord]
            if not _coord_ok(spec, ca, cb, pinned_coord):
                why = spec.coordinator_reason or "the coordinator needs different layers"
                return local(whole_weights_fit, *reasons,
                             f"the pinned cuts place {me.name} on {_span((ca, cb))}, but {why}")
        reasons.append(f"cuts pinned: {', '.join(map(str, pins.cuts))}")
    reasons += _room_notes(peers)

    # A thin coordinator: this Mac keeps the fewest layers it may and one
    # Mac that fits the whole model holds the rest. It breaks a tie of the
    # times, never a difference; pinned cuts are never thin.
    def thin_cut_for(coord_idx: int) -> tuple[int, ...] | None:
        if coord_idx == 0:
            return (spec.cuts[0],)
        if coord_idx == 1:
            return (spec.cuts[-1],)
        return None

    def thin_ok(full, coord_idx: int) -> bool:
        if pins.cuts or len(full) != 2 or not spec.cuts:
            return False
        tc = thin_cut_for(coord_idx)
        if tc is None:
            return False
        c_thin = tc[0]
        peer = full[1 - coord_idx]
        span = (0, c_thin) if coord_idx == 0 else (c_thin, n)
        return (pr.place(peer, 0, n, True).fits
                and pr.fits(me, span[0], span[1], True)
                and _coord_ok(spec, span[0], span[1], coord_idx))

    # The orders are counted over the whole search; the partial orders
    # visited anew for each count of Macs, so one count that holds none
    # leaves the next its whole search.
    budget = [MAX_ORDERS, MAX_STEPS]
    cut_short = []

    def stopped(found: bool) -> list:
        at = ([f"{MAX_ORDERS} orders of the paired Macs"] if budget[0] <= 0 else []) + \
            ([f"{MAX_STEPS} partial orders for a split over "
              f"{', '.join(map(str, cut_short))} Macs"] if cut_short else [])
        tail = "the plan is the best of those" if found else "none of those holds it"
        return [f"the search stopped at {', and at '.join(at)}: {tail}"] if at else []

    if pins.cuts:
        counts = [len(pins.cuts) + 1]
    elif orders is not None:
        counts = [len(orders[0])]
    else:
        counts = list(range(2, len(peers) + 2))
    for k in counts:
        if k - 1 > len(spec.cuts):
            break
        budget[1] = MAX_STEPS
        coord_indices = (
            [pinned_coord] if pinned_coord is not None
            else ([0] if spec.coordinator_first_only else list(range(k)))
        )

        def ranked(full, coord_idx: int, timed: bool):
            """``(rank, thin, cuts, broke)``: ``thin`` 0 for a thin
            coordinator whose rank ties the best cuts', else 1; ``broke``
            when that tie replaced other cuts."""
            if pins.cuts:
                bnds = list(zip((0, *pins.cuts), (*pins.cuts, n)))
                if not _coord_ok(spec, bnds[coord_idx][0], bnds[coord_idx][1], coord_idx):
                    return None
                return _rank(pr, full, pins.cuts, timed, coord_idx=coord_idx), 1, tuple(pins.cuts), False
            got = _best_cuts(pr, full, spec.cuts, timed, coord_idx=coord_idx, spec=spec)
            if got is None:
                return None
            tc = thin_cut_for(coord_idx)
            if tc is not None and thin_ok(full, coord_idx) and _rank(
                    pr, full, tc, timed, coord_idx=coord_idx) == got[0]:
                return got[0], 0, tc, got[1] != tc
            return got[0], 1, got[1], False

        found = []
        for coord_idx in coord_indices:
            # Pinned cuts are the only ranges a walk may give, one a Mac.
            pool = orders if orders is not None else _orders(
                pr, me, peers, k - 1, pins.cuts or spec.cuts, budget, bool(pins.cuts),
                coord_idx=coord_idx, spec=spec)
            for full in pool:
                if pins.cuts:
                    placed = _placements(pr, full, pins.cuts, coord_idx=coord_idx)
                    if not all(p.fits for p in placed):
                        if orders is not None:     # nodes and cuts both pinned
                            if all(pr.weights_fit(o, p.start, p.end, j == coord_idx,
                                                  overcommit=bool(overcommit))
                                   for j, (o, p) in enumerate(zip(full, placed))):
                                fc = pr.fit_ctx_for(full, pins.cuts,
                                                    coord_idx=coord_idx,
                                                    overcommit=bool(overcommit))
                                over = any(p.weight_bytes > p.room_bytes for p in placed)
                                msg = ("GMLX_OVERCOMMIT=1 skipped the weight fit refusal"
                                       if over else f"weights fit, up to {fc} tokens of {ctx}")
                                return _split_plan(
                                    pr, full, pins.cuts, ctx, width, True,
                                    reasons + [msg],
                                    fit_ctx=fc, coord_idx=coord_idx)
                            why = [f"{p.node} needs {_gb(p.weight_bytes)} of weights for "
                                   f"{_span((p.start, p.end))} and offers {_gb(p.room_bytes)}"
                                   for p in placed
                                   if p.weight_bytes > p.room_bytes]
                            return _split_plan(pr, full, pins.cuts, ctx, width, False,
                                               reasons + ["the pinned plan does not fit: "
                                                          + "; ".join(why)
                                                          + " (GMLX_OVERCOMMIT=1 skips this refusal)"],
                                               coord_idx=coord_idx)
                        continue
                got = ranked(full, coord_idx, True)
                if got is not None:
                    found.append((coord_idx, full, got))
        if budget[1] <= 0:
            cut_short.append(k)
        # Times rank the orders only when the profile times every order
        # that fits; else each is ranked as without a profile.
        timed = [pr.times(full, coord_idx=ci) is not None for ci, full, _g in found]
        best = None
        for ci, full, got in found:
            if not all(timed):
                got = ranked(full, ci, False)
                if got is None:
                    continue
            # The times first, then a thin coordinator, then coordinator
            # earlier on a tie, then the most layers early.
            key = (got[0], got[1], ci, tuple(-c for c in got[2]), tuple(o.name for o in full))
            if best is None or key < best[0]:
                best = (key, ci, full, got[2], got[3])
        if best is not None:
            _key, ci, full, cuts, tie = best
            tc = thin_cut_for(ci)
            thin = tc is not None and thin_ok(full, ci) and tuple(cuts) == tc
            most_early = "the most layers on this Mac" if ci == 0 else "the most layers early"
            then = "a thin coordinator" if thin else most_early
            reasons += stopped(True)
            if orders is None and not pins.cuts:
                reasons.append(f"the fewest Macs that hold it: {k}")
            if ci != 0 and orders is None:
                bnds = list(zip((0, *cuts), (*cuts, n)))
                reasons.append(f"{me.name} handles requests on {_span(bnds[ci])}")
            if profile is not None and all(timed) and (orders is None or not pins.cuts):
                if pins.cuts:
                    reasons.append(f"the Macs chosen for {_chose(pr)} from the "
                                   f"{profile.source}")
                else:
                    reasons.append(f"cuts chosen for {_chose(pr)} from the "
                                   f"{profile.source}, "
                                   + ("which does not tell them apart: a thin coordinator"
                                      if tie else f"then {most_early}"))
                if pr.objective != objective:
                    what = "Macs" if pins.cuts else "cuts"
                    reasons.append(f"the {profile.source} has no prefill time for every Mac, "
                                   f"so the {what} are chosen for decode, not {objective}")
            elif profile is not None and any(timed) and not all(timed):
                reasons.append(f"the {profile.source} does not time every Mac a split here "
                               "could use, so it is not read: "
                               + ("the cuts are pinned" if pins.cuts else then))
            elif not pins.cuts:
                reasons.append(f"no profile covers these Macs: {then}")
            if thin and tc is not None:
                peer = full[1 - ci].name
                c_thin = tc[0]
                kept_span = (0, c_thin) if ci == 0 else (c_thin, n)
                reasons.append(f"{peer} fits the whole model: a thin coordinator, this Mac "
                               f"keeps the embedding, the head and {_span(kept_span)}; "
                               f"{peer} holds the rest")
            return _split_plan(pr, full, cuts, ctx, width, True, reasons, thin=thin,
                               timed=all(timed), fit_ctx=ctx, coord_idx=ci)
    # No layout holds the full planned context: if weights fit (or overcommit
    # is set), split anyway using the bounded order search and pick the
    # layout allowing the most context.
    w_pr = _Pricer(layer_costs, ctx, width, profile, objective, prefill_weight,
                   chunk, weights_only=True, overcommit=bool(overcommit))
    w_budget = [MAX_ORDERS, MAX_STEPS]
    w_cut_short: list[int] = []
    pr_cache: dict[int, _Pricer] = {}

    def w_stopped(found: bool) -> list:
        at = ([f"{MAX_ORDERS} orders of the paired Macs"] if w_budget[0] <= 0 else []) + \
            ([f"{MAX_STEPS} partial orders for a split over "
              f"{', '.join(map(str, w_cut_short))} Macs"] if w_cut_short else [])
        tail = "the plan is the best of those" if found else "none of those holds it"
        return [f"the search stopped at {', and at '.join(at)}: {tail}"] if at else []

    def pr_at(d: int) -> _Pricer:
        got = pr_cache.get(d)
        if got is None:
            got = pr_cache[d] = _Pricer(
                layer_costs, d, width, profile, objective, prefill_weight,
                chunk, hold_at_cap=True, overcommit=bool(overcommit))
        return got

    def best_for_order(full, coord_idx: int, min_fc: int):
        if pins.cuts:
            cuts = tuple(pins.cuts)
            bnds = list(zip((0, *cuts), (*cuts, n)))
            if not _coord_ok(spec, bnds[coord_idx][0], bnds[coord_idx][1], coord_idx):
                return None
            fc = pr.fit_ctx_for(full, cuts, coord_idx=coord_idx,
                                overcommit=bool(overcommit))
            if fc < 0:
                return None
            return fc, cuts
        w_got = _best_cuts(w_pr, full, spec.cuts, True, coord_idx=coord_idx, spec=spec)
        if w_got is None:
            return None
        probe_d = max(0, min_fc)
        if _best_cuts(pr_at(probe_d), full, spec.cuts, True,
                      coord_idx=coord_idx, spec=spec) is None:
            if min_fc > 0:
                return None
            return 0, w_got[1]
        lo, hi = probe_d, max(0, ctx - 1)
        best_cuts = (_best_cuts(pr_at(lo), full, spec.cuts, True,
                                coord_idx=coord_idx, spec=spec) or w_got)[1]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            got = _best_cuts(pr_at(mid), full, spec.cuts, True,
                             coord_idx=coord_idx, spec=spec)
            if got is not None:
                lo, best_cuts = mid, got[1]
            else:
                hi = mid - 1
        return lo, best_cuts

    w_found = []
    best_fc = -1
    for k in counts:
        if k - 1 > len(spec.cuts):
            break
        w_budget[1] = MAX_STEPS
        coord_indices = (
            [pinned_coord] if pinned_coord is not None
            else ([0] if spec.coordinator_first_only else list(range(k)))
        )
        for coord_idx in coord_indices:
            w_pool = orders if orders is not None else _orders(
                w_pr, me, peers, k - 1, pins.cuts or spec.cuts, w_budget,
                bool(pins.cuts), coord_idx=coord_idx, spec=spec)
            for full in w_pool:
                got = best_for_order(full, coord_idx, best_fc)
                if got is None:
                    continue
                fc, cuts = got
                if fc > best_fc:
                    best_fc = fc
                w_found.append((k, coord_idx, full, cuts, fc))
        if w_budget[1] <= 0:
            w_cut_short.append(k)
    if w_found:
        timed_all = all(
            pr.times(full, coord_idx=ci) is not None
            for _k, ci, full, _c, _fc in w_found
        )
        best_w = None
        for k, ci, full, cuts, fc in w_found:
            rk = _rank(pr, full, cuts, timed_all, coord_idx=ci)
            ov = sum(
                max(0, pr.weights(a, b, j == ci) - int(o.room_bytes))
                for j, (o, (a, b)) in enumerate(
                    zip(full, zip((0, *cuts), (*cuts, n)))))
            tc = thin_cut_for(ci)
            thin = tc is not None and thin_ok(full, ci) and tuple(cuts) == tc
            cand = (-fc, ov, k, rk, 0 if thin else 1, ci,
                    tuple(-c for c in cuts), tuple(o.name for o in full))
            if best_w is None or cand < best_w[0]:
                best_w = (cand, ci, full, cuts, fc, thin)
        assert best_w is not None
        _cand, ci, full, cuts, fc, thin = best_w
        reasons += w_stopped(True)
        if overcommit and not all(
                pr.weights_fit(o, a, b, j == ci, overcommit=False)
                for j, (o, (a, b)) in enumerate(
                    zip(full, zip((0, *cuts), (*cuts, n))))):
            reasons.append("GMLX_OVERCOMMIT=1 skipped the weight fit refusal")
        else:
            reasons.append(f"weights fit, up to {fc} tokens of {ctx}")
        if orders is None and not pins.cuts:
            reasons.append(f"the fewest Macs that hold it: {len(full)}")
        if ci != 0 and orders is None:
            bnds = list(zip((0, *cuts), (*cuts, n)))
            reasons.append(f"{me.name} handles requests on {_span(bnds[ci])}")
        return _split_plan(pr, full, cuts, ctx, width, True, reasons,
                           thin=thin, timed=timed_all, fit_ctx=fc, coord_idx=ci)
    reasons += w_stopped(False)
    if (spec.coordinator_first_only or spec.coordinator_needs_any) and spec.coordinator_reason:
        reasons.append(spec.coordinator_reason)
    rooms = ", ".join(f"{o.name} {_gb(o.room_bytes)}" for o in (me, *peers))
    return local(whole_weights_fit, *reasons,
                 f"no split over the paired Macs holds the weights {at} "
                 f"(rooms: {rooms}, model weights need "
                 f"{_gb(whole.weight_bytes)}, GMLX_OVERCOMMIT=1 skips this refusal)")


# Pricing a GGUF.

def _per_layer_kv(cfg: dict, costs, n_layers: int):
    """Each layer's KV cost entries, and the entries no one layer owns.
    The entries follow the config's cache geometry: one geometry entry per
    layer that holds a cache, and none for a block that holds none (a
    Nemotron-H MLP or MoE block). A stack of another shape is charged
    evenly."""
    from types import SimpleNamespace

    from gmlx.serve.mem_preflight import _config_kinds, _lm_config, config_geometry

    costs = list(costs or ())
    try:
        lm = _lm_config(SimpleNamespace(config=cfg))
        geo = config_geometry(lm)
        holds = [k is not None for k in _config_kinds(lm, n_layers)]
    except Exception:
        geo = None
    if geo and len(holds) == n_layers and sum(holds) == len(geo):
        per, i, entries = [], 0, iter(geo)
        for held in holds:
            g = next(entries) if held else None
            k = 0 if g is None else int(bool(g.attn)) + int(bool(g.state)) + int(bool(g.pool))
            per.append(tuple(costs[i:i + k]))
            i += k
        if i <= len(costs):
            return tuple(per), tuple(costs[i:])
    return tuple(() for _ in range(n_layers)), tuple(costs)


def model_spec(gguf_path: str, cfg: dict | None = None):
    """``(model_type, ClusterSpec)`` of a GGUF, from a skeleton built from
    its header (no weights are read). Raises ClusterRefusal for a model
    type a cluster does not split."""
    from gmlx.commands.tool_preflight import _synth_config
    from gmlx.load.loader import build_model

    from .contract import adapter_for, unsupported_reason
    from .errors import ClusterRefusal

    cfg = cfg if cfg is not None else _synth_config(gguf_path)
    if not cfg:
        raise ClusterRefusal(f"the header of {gguf_path} cannot be read")
    model_type = cfg.get("model_type") or ""
    adapter = adapter_for(model_type)
    if adapter is None:
        raise ClusterRefusal(f"{model_type} is not split: {unsupported_reason(model_type)}")
    owner, _ = build_model(dict(cfg))
    adapter.check(owner)
    spec = adapter.spec(adapter.trunk_of(owner))
    spec = replace(spec, hop=_hop_wire(adapter, owner, model_type))
    del owner
    return model_type, spec


def _hop_wire(adapter, owner, model_type: str) -> HopWire:
    """What a token crosses a hop of the model as, at this Mac's
    activation dtype; nothing when its config gives no hidden width."""
    from gmlx.load.dtypes import activation_dtype

    from .errors import ClusterRefusal

    try:
        return adapter.hop_wire(owner, activation_dtype(model_type).size)
    except ClusterRefusal:
        return HopWire()


def layer_costs_of(gguf_path: str, spec: ClusterSpec, *, ctx: int, width: int = 1,
                   env: dict | None = None, priced=None) -> LayerCosts:
    """The costs of a GGUF's layers: tensor bytes from the headers of
    every shard, KV from ``capacity.boot_costs`` under ``env``, and the
    prefill transient at ``ctx`` for ``width`` rows. A lookup table a
    segment's load reads from the file is held by no node."""
    import sys

    from gmlx.commands.tool_preflight import _shards
    from gmlx.envflags import env_value
    from gmlx.load.headerscan import scan_gguf
    from gmlx.serve import capacity
    from gmlx.stream.table_pread import deferred_tables
    from gmlx.stream.table_stream import segment_table_context

    from .segment import _matches

    if int(ctx) < 1:
        raise ValueError(f"ctx must be >= 1, got {ctx}")
    n = spec.n_layers
    weights = [0] * n
    head = shared = extra = 0
    # Each block tensor's (layer, bytes, parameters, experts), and the
    # bytes of the head and of the embedding a tied head reads.
    blocks: list = []
    edges: dict = {}
    edge = tuple(spec.embed_tensors) + tuple(spec.head_tensors)
    shards = list(_shards(gguf_path))
    scans = [scan_gguf(shard, array_limit=0) for shard in shards]
    arch = scans[0].kv.get("general.architecture") if scans else None
    # A load defers its tables when the rest of it is under the node's
    # stream budget, and an offer's room sits under that budget: every
    # range that fits its node reads them from the file, and one that
    # does not fits neither way. The node's LOAD prices them by its own
    # budget (segment.held_bytes). Isolate from process-global table latches.
    tbl = env_value("GMLX_STREAM_PLE", env)
    with segment_table_context(shards[0] if shards else None, tbl):
        unheld = (deferred_tables(shards, arch, budget=sys.maxsize, latched=False, env=env,
                                  holds=lambda name: True) if arch else {})
    for h in scans:
        for t in h.tensors:
            if t.name in unheld:
                continue
            b = block_of(t.name)
            if b is not None:
                # Each charge matches Segment.holds: an extra tensor on every
                # node, a trunk block on the node of its layer. A block past
                # the trunk (an MTP or nextn head) is read by no segment, so
                # a split model runs without it and no node pays for it.
                if _matches(t.name, spec.segment_extra_tensors):
                    extra += int(t.nbytes)
                elif b < n:
                    weights[b] += int(t.nbytes)
                    blocks.append((b, int(t.nbytes), math.prod(t.shape),
                                   t.shape[2] if "_exps" in t.name and len(t.shape) == 3
                                   else 0))
            elif _matches(t.name, edge):
                head += int(t.nbytes)
                edges[t.name] = int(t.nbytes)
            else:
                shared += int(t.nbytes)
    priced = priced if priced is not None else capacity.boot_costs(gguf_path, env)
    if priced is None:
        raise ValueError(f"the KV cost of {gguf_path} cannot be priced from its header")
    cfg, costs, heads, kv_fp16 = priced
    per, spread = _per_layer_kv(cfg, costs, n)
    step, params = [0.0] * n, [0.0] * n
    k = _top_k(cfg)
    for b, nbytes, elems, experts in blocks:
        share = min(1.0, k / experts) if k and experts else 1.0
        step[b] += nbytes * share
        params[b] += elems * share
    # A head tied to the embedding is read from it (no output.weight).
    head_step = edges.get("output.weight", edges.get("token_embd.weight", 0))
    overhead = 0.0
    overhead_for = None
    try:
        from gmlx.gen.prefill_decay import transient_declaration

        decl = transient_declaration(cfg)
        ctx_i = int(ctx)
        rows_i = max(1, int(width))
        overhead = capacity._transient_bytes(heads, ctx_i, decl=decl,
                                             kv_fp16=kv_fp16, rows=rows_i,
                                             scale_dense_rows=True,
                                             hold_at_cap=False)

        def _node_overhead(offer: Offer, *, ctx: int | None = None,
                           hold_at_cap: bool = False) -> int:
            eff_ctx = ctx_i if ctx is None else int(ctx)
            if offer.local:
                if ctx is None and not hold_at_cap:
                    return int(overhead)
                return int(capacity._transient_bytes(
                    heads, eff_ctx, decl=decl, kv_fp16=kv_fp16, rows=rows_i,
                    scale_dense_rows=True, hold_at_cap=hold_at_cap))
            # Unknown chip defaults conservatively to non-NAX.
            nax = bool(_chip_nax(offer.chip))
            from gmlx.memory import ceiling as mem_ceiling
            if offer.ram_bytes > 0:
                peer_ws = mem_ceiling.working_set_for_ram(float(offer.ram_bytes))
                peer_cap = max(2e9, 0.05 * float(peer_ws))
            else:
                peer_cap = None
            try:
                return int(capacity._transient_bytes(
                    heads, eff_ctx, decl=decl, kv_fp16=kv_fp16, rows=rows_i,
                    cap=peer_cap, nax=nax, scale_dense_rows=True,
                    hold_at_cap=hold_at_cap))
            except Exception:
                _log.debug("cluster: per-node overhead estimate failed for %s",
                           offer.name, exc_info=True)
                return int(overhead)

        overhead_for = _node_overhead
    except Exception:
        _log.debug("cluster: transient overhead estimate failed for %s",
                   gguf_path, exc_info=True)
        overhead = 0.0
    return LayerCosts(tuple(weights), per, head, shared, extra, spread, int(overhead),
                      tuple(step), tuple(params), int(head_step), spec.hop or HopWire(),
                      overhead_for=overhead_for)


def _top_k(cfg) -> int:
    """The routed experts a token picks, from the config (or its
    ``text_config``), or 0."""
    from gmlx.serve.mem_preflight import _get
    from gmlx.stream.budget import _TOP_K, _width

    if not cfg:
        return 0
    text = _get(cfg, "text_config")
    return _width(text if text is not None else cfg, *_TOP_K)


def local_room_bytes(budget_bytes: int | None = None) -> int:
    """What this Mac can hold for one model with nothing else loaded: the
    serve working budget less the admission reserve, capped by
    ``budget_bytes`` (``server.budget_gb``) when set. Without Metal, the
    budget a Mac of this RAM plans under."""
    from gmlx.memory import ceiling as mem_ceiling
    from gmlx.memory.policy import admit_reserve_bytes

    from .identity import ram_bytes

    ws = mem_ceiling.working_set_bytes()
    budget = mem_ceiling.wired_cap_bytes(ws) if ws else None
    if not ws or budget is None:
        ram = float(ram_bytes())
        ws, budget = mem_ceiling.working_set_for_ram(ram), mem_ceiling.ram_budget_bytes(ram)
    room = max(0, int(budget - admit_reserve_bytes(ws)))
    if budget_bytes:
        room = min(room, max(0, int(budget_bytes)))
    return room


# The most bytes a peer's STAT may quote as its room or its RAM.
MAX_PEER_BYTES = 1 << 50


def _peer_bytes(stat: Mapping, key: str) -> int | None:
    """``stat[key]`` as a count of bytes, None when absent. Raises
    ValueError for a value that is not a number from 0 to
    ``MAX_PEER_BYTES``."""
    v = stat.get(key)
    if v is None:
        return None
    if (isinstance(v, bool) or not isinstance(v, (int, float))
            or not 0 <= v <= MAX_PEER_BYTES):
        raise ValueError(f"its {key} is not a byte count")
    return int(v)


def peer_offer(name: str, stat: Mapping, node_id: str = "") -> Offer | None:
    """A peer's offer from its STAT reply: the ``offer_bytes`` it quotes,
    else the budget of a Mac of its RAM, marked estimated, with the chip
    and GPU cores it reports. None when it reports neither room nor
    RAM. Raises ValueError for a room or RAM that is not a byte count."""
    from gmlx.memory import ceiling as mem_ceiling
    from gmlx.memory.policy import admit_reserve_bytes

    from .identity import clean_cores, peer_text

    chip = peer_text(stat.get("chip"))
    cores = clean_cores(stat.get("gpu_cores"))
    quoted = _peer_bytes(stat, "offer_bytes")
    if quoted is not None:
        try:
            ram_q = _peer_bytes(stat, "ram") or 0
        except ValueError:
            ram_q = 0
        return Offer(name, quoted, node_id=node_id, chip=chip, gpu_cores=cores,
                     ram_bytes=ram_q)
    ram = _peer_bytes(stat, "ram")
    if not ram:
        return None
    ram_f = float(ram)
    ws_peer = mem_ceiling.working_set_for_ram(ram_f)
    room = mem_ceiling.ram_budget_bytes(ram_f) - admit_reserve_bytes(ws_peer, tight=False)
    return Offer(name, max(0, int(room)), estimated=True, node_id=node_id, chip=chip,
                 gpu_cores=cores, ram_bytes=ram)


@dataclass(frozen=True)
class Priced:
    """A GGUF priced for a plan: its facts (``path``, ``model_type``,
    ``n_layers``, ``cuts``), its spec, its layer costs, and the context
    and width they are priced at. ``refusal`` says why a cluster does not
    split its model type, which is then priced whole, as one range with
    no cut."""

    facts: dict
    spec: ClusterSpec
    costs: LayerCosts
    ctx: int
    width: int
    refusal: str | None = None


def price_for(gguf_path: str, *, ctx: int | None = None, width: int | None = None,
              env: dict | None = None, vision=None, rope=None) -> Priced:
    """Price ``gguf_path`` for a plan. ``ctx`` defaults to the model's
    context, under the rope options ``rope`` (a RopeOverride) when given,
    ``width`` to 1. ``vision`` (``gmlx.cluster.vision.VisionSplit``)
    prices the split of the container's language model: its spec, and the
    mmproj's bytes on the coordinator beside the embedding and the head."""
    from gmlx.serve import capacity

    from .errors import ClusterRefusal

    priced = capacity.boot_costs(gguf_path, env)
    cfg = priced[0] if priced else None
    width = max(1, int(width or 1))
    if ctx is None:
        ctx = capacity.effective_context_length(gguf_path, rope) or 4096
    elif int(ctx) < 1:
        raise ValueError(f"ctx must be >= 1, got {ctx}")
    facts: dict = {"path": gguf_path, "model_type": (cfg or {}).get("model_type")}
    try:
        if vision is not None:
            from .vision import spec_of

            model_type, spec = spec_of(vision)
        else:
            model_type, spec = model_spec(gguf_path, cfg)
    except ClusterRefusal as e:
        text_cfg = ((cfg or {}).get("text_config")
                    if isinstance((cfg or {}).get("text_config"), dict) else None)
        layers = ((cfg or {}).get("num_hidden_layers")
                  or (text_cfg or {}).get("num_hidden_layers"))
        if not isinstance(layers, int) or layers <= 0:
            raise
        spec = ClusterSpec(n_layers=layers, cuts=())
        costs = layer_costs_of(gguf_path, spec, ctx=int(ctx), width=width, env=env,
                               priced=priced)
        facts.update(n_layers=layers, cuts=[])
        return Priced(facts, spec, costs, int(ctx), width, refusal=str(e))
    facts.update(model_type=model_type, n_layers=spec.n_layers, cuts=list(spec.cuts))
    costs = layer_costs_of(gguf_path, spec, ctx=int(ctx), width=width, env=env, priced=priced)
    if vision is not None:
        from .vision import mmproj_bytes

        facts["mmproj"] = os.path.basename(vision.mmproj)
        costs = replace(costs, head_bytes=costs.head_bytes + mmproj_bytes(vision.mmproj))
    return Priced(facts, spec, costs, int(ctx), width)


def plan_priced(priced: Priced, offers: Sequence[Offer], *, policy: str = "auto",
                pins: Pins | None = None, profile: Profile | None = None,
                short: str | None = None, **objective) -> Plan:
    """:func:`plan_split` of a priced GGUF; ``objective`` passes its
    ``objective``, ``prefill_weight`` and ``chunk``. A model type a
    cluster does not split plans local, with the reason."""
    if priced.refusal is not None:
        plan = plan_split(priced.costs, priced.spec, offers, ctx=priced.ctx,
                          width=priced.width, policy="never")
        return replace(plan, reasons=(priced.refusal,))
    return plan_split(priced.costs, priced.spec, offers, ctx=priced.ctx, width=priced.width,
                      policy=policy, pins=pins, profile=profile, short=short, **objective)


def _step(raw) -> int | None:
    raw = str(raw if raw is not None else "").strip()
    return int(raw) if raw.isascii() and raw.isdigit() and int(raw) > 0 else None


def prefill_chunk(env: Mapping | None = None, step: int | None = None) -> int:
    """The prefill chunk a plan prices: ``PREFILL_STEP_SIZE`` from ``env``,
    else the config's ``server.prefill_step_size`` (``step``), which a
    server's start puts over the process's, else the process's, else the
    server's default step."""
    for raw in ((env or {}).get("PREFILL_STEP_SIZE"), step,
                os.environ.get("PREFILL_STEP_SIZE")):
        got = _step(raw)
        if got is not None:
            return got
    return CHUNK


def objective_of(setting, ccfg, env: Mapping | None = None, step: int | None = None) -> dict:
    """The ``objective``, ``prefill_weight`` and ``chunk`` a plan takes: a
    model's ``cluster`` setting over the ``cluster`` block's. ``step`` is
    the config's ``server.prefill_step_size``, for a plan made outside the
    server (:func:`prefill_chunk`)."""
    objective = getattr(setting, "optimize", None) or getattr(ccfg, "optimize", None)
    weight = getattr(setting, "prefill_weight", None)
    if weight is None:
        weight = getattr(ccfg, "prefill_weight", None)
    return {"objective": objective or "balanced",
            "prefill_weight": PREFILL_WEIGHT if weight is None else float(weight),
            "chunk": prefill_chunk(env, step)}


def plan_for(gguf_path: str, offers: Sequence[Offer], *, ctx: int | None = None,
             width: int | None = None, policy: str = "auto", pins: Pins | None = None,
             profile: Profile | None = None, env: dict | None = None, vision=None,
             rope=None) -> tuple[Plan, dict]:
    """Price ``gguf_path`` and plan it over ``offers``. Returns the plan
    and the model facts it was made from (``model_type``, ``n_layers``,
    ``cuts``). A model type a cluster does not split plans local, with
    the reason. ``ctx``, ``width``, ``vision`` and ``rope`` are
    :func:`price_for`'s."""
    priced = price_for(gguf_path, ctx=ctx, width=width, env=env, vision=vision, rope=rope)
    return plan_priced(priced, offers, policy=policy, pins=pins, profile=profile), priced.facts


def range_kv_costs(costs: LayerCosts, start: int, end: int) -> list:
    """The KV cost entries ``(window, bytes per token)`` of layers
    ``[start, end)``: their own, and their share of the entries no one layer
    owns."""
    out = [e for layer in costs.kv[start:end] for e in layer]
    share = max(0, end - start) / max(1, costs.n_layers)
    out += [(win, bpt * share) for win, bpt in costs.spread_kv]
    return out


def local_kv_costs(costs: LayerCosts, end: int) -> list:
    """The KV cost entries ``(window, bytes per token)`` of layers
    ``[0, end)``: their own, and their share of the entries no one layer
    owns."""
    return range_kv_costs(costs, 0, end)
