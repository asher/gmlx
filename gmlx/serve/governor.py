"""Runtime memory governor for the batched serve loop (GMLX_GOVERNOR).

Owns the decode tail between the admission gate (which prices joins)
and the tick guard (which contains the error that means everything
else failed). Per tick it computes ticks-to-collision from the one
shared accounting and walks a band ladder whose rungs each declare
the byte or peak class they move and are measured before/after:

    headroom(n) = WS x (1 - M) - tracked(n)     [tracked = active
                  minus zero-copy weights; prefill_decay.headroom
                  minus the margin M x WS]
    rate(n)     = recurring next-tick growth: per-token KV rates x
                  rows x measured tokens/tick, clamped to 8x the
                  measured per-tick active-growth EMA (a wrong model
                  can throttle, only observed growth can shed)
    oneshot(n)  = one-time costs: the last admission projection while
                  a join is pending or its prompt batch is in flight,
                  plus the priced transient of a scheduled shed.
                  Charged against headroom once, never multiplied
                  into the rate math.
    ttc(n)      = max(0, headroom(n) - oneshot(n)) / max(rate(n), 1)

Bands are rates, not levels: a deep batch at flat headroom is green;
a shallow one growing fast is not.

  green   ttc > K_y for d_y consecutive ticks (dwell inside the
          trigger, so entry and exit share hysteresis)
  yellow  ttc <= K_y: stop admitting; arm the throttle
          (mx.set_memory_limit on band entry only, restored on exit,
          never at boot: armed value and reclaim threshold are
          coupled) and shrink the MLX buffer cache; then demand
          rungs on measured miss: halve the prefill chunk, clamp
          speculative width. Demand rungs declare a peak class:
          success is a lower get_peak_memory delta across the
          following ticks (reset on band entry), never freed bytes.
  orange  headroom - oneshot - k_o x rate < shed_transient(largest
          row) + reserve (the threshold includes orange's own cost so
          the shed can still afford itself): evict registered caches
          by fraction, then retire the largest row through the tick
          guard's ledger (remove + requeue same uid; APC turns the
          replay into a prefix hit), gated on the APC disk tier
          being armed; without it a retire is a cold re-prefill,
          worse for the victim than red's contained failure.
  red     clock running and next-tick headroom negative, or orange
          measured-failed:
          contained-fail the largest removable row (U1a path,
          on_row_failed callbacks carry the client contract).
          Largest, deterministically; the tiebreak never victimizes
          the same uid twice in a row and victim repeats are counted
          in /v1/metrics so starvation is visible.

A join over the budget does not wait for the ladder. In green and
yellow the admission gate asks cover_admission_shortfall to evict what
the join is short of by yellow's own test (pending shed + projection +
K_y x rate - headroom, plus the gate's slack): peer bytes first
(gmlx.cluster.memory: the prefix-cache snapshots this Mac holds for
other Macs, then their idle segments), then the prompt cache pool by
bytes, the coldest first, then the drafter's prefix layer, and admits
when that covers it. Caches that cannot cover it together are not
touched. A segment's bytes come back when its teardown ends, so the
join waits for that, deferring each pass with no retry back-off, and
is admitted on the first pass after it lands when the measured
shortfall is gone. Orange and red keep all of these to their rungs.

Anti-thrash: minimum dwell per band and a cap on shed actions per
minute, or orange fights a decode loop that immediately
re-allocates. Every shed reports measured recovery (before/after
active bytes, and the peer bytes it took).

Registered-cache protocol: anything holding resident GPU bytes
registers ``bytes()`` (backed by the _BaseCache.nbytes contract) and
``evict(fraction) -> freed bytes``. The governor trusts neither
beyond the counters. The serve APC manager self-registers at first
governed tick, and so does a streaming model's decode arena
(DecodeFeeder.governor_evict shrinks it toward its pressure floor;
it regrows only into headroom the governor is not using), so orange
and red reclaim decode speed before they fail a row. A drafter's
prefix layer (SpecPrefixCache, whole-prompt snapshots and hiddens)
registers when it comes up (register_spec_prefix) and evicts least
recently used first. Peer bytes are not registered: every shed takes
them first, up to its need (the floor dip's byte deficit, else its
fraction of the registered and peer bytes), and the registered caches
shed only what is left of it; a full-fraction shed takes all of both.
With no peer bytes each cache sheds the fraction as given. A shed's peer
bytes still coming back count as freed in every read of the memory after
it (the tick's headroom, a red reclaim's read again, the kernel floor),
and its measured recovery adds them and the zero-copy weights of the
segments it tore down, which MLX's active bytes never held. Registered
bytes are sampled on a slow cadence (every 16 ticks and at band
transitions), and so is the kernel's unwired count while it sits above
twice the floor with no prompt step near; the per-tick trajectory rides
the free counters and
the admission-path rate stash, never a vars() walk.

Threading: everything here runs on the engine thread inside the
``_next`` wrapper; remove() is engine-stream-scoped by upstream and
the tick guard's ledger is harvested on the same thread.

Knobs (all calib values are U5's to tighten):
    GMLX_GOVERNOR=0          kill switch, checked at install
    GMLX_GOV_MARGIN          M, margin fraction of WS (default 0.05,
                             D-4's decision; mirrors 1 - wired frac)
    GMLX_GOV_RESERVE_GB      absolute bytes left to the kernel and every
                             other process: the ceiling on tracked
                             bytes is min(WS x (1 - M), RAM - reserve)
                             (default max(2, 10% of RAM))
    GMLX_GOV_KERNEL_FLOOR_GB kernel floor on the memory not wired (free
                             + pageable anonymous + file-backed pages,
                             read live every tick; other apps' memory
                             counts, since the kernel compresses or
                             swaps it): below it, the band is red at
                             once, whatever the MLX-side rate math
                             says (default: lower of 4 and 10% of RAM;
                             0 disables). These are the counters that
                             predict the free-page livelock panic; MLX
                             cannot see them because its buffer cache
                             reads as free inside the process and wired
                             to the kernel
    GMLX_GOV_THROTTLE_CACHE_GB
                             MLX cache limit while a throttle band
                             (yellow and up) is armed (default 2; 0 =
                             disable caching entirely, the pre-fix
                             behavior)
    GMLX_GOV_KY              yellow entry ttc in ticks (default 16)
    GMLX_GOV_DY              green dwell ticks to de-escalate
                             (default 8)
    GMLX_GOV_KO              orange lookahead ticks (default 4)
    GMLX_GOV_RUNG_TICKS      measured-miss window per demand rung
                             (default 4)
    GMLX_GOV_SHEDS_PER_MIN   shed rate cap (default 4)
    GMLX_GOV_REFUSAL_BACKOFF_S
                             seconds orange and red wait to try a shed
                             again, and the kernel floor collapse to
                             try its failure again, after the
                             allocator refused a removal at every try
                             (default 5, at most 60; 0 turns it off)
    GMLX_GOV_MIN_DWELL_S     min seconds in a band before
                             de-escalating (default 2.0)
"""

from __future__ import annotations

from collections import deque
import enum
import logging
import math
import os
import sys
import threading
import time
import weakref

import mlx.core as mx

from gmlx.cluster import memory as cluster_memory
from gmlx.upstream.patching import link, wrapped_with

from . import capacity
from .batch_rows import batch_rows
from .short_rows import admit_group

_log = logging.getLogger(__name__)

_INSTALLED_FLAG = "_kq_gguf_governor"

GREEN, YELLOW, ORANGE, RED = 0, 1, 2, 3
_BAND_NAMES = ("green", "yellow", "orange", "red")

# Registered caches: name -> (bytes_fn, evict_fn). Values may be dead
# weakref-bound callables; a registrant that raises is dropped. Readers
# skip a name gone since their snapshot: another model's teardown can
# unregister while a tick is inside a registrant.
_REG: dict = {}

# Server-wide counters for /v1/metrics.
_STATS = {
    "band": "green",
    "band_changed_at": 0.0,
    "yellow_entries": 0,
    "orange_evictions": 0,
    "orange_retires": 0,
    "retires_deferred": 0,
    "removals_refused": 0,
    "red_failures": 0,
    "victim_repeats": 0,
    "sheds_suppressed": 0,
    "last_action": None,
    "last_recovered_bytes": 0,
    "kernel_unwired_bytes": None,
    "kernel_free_page_waiters": None,
    "kernel_floor_reds": 0,
    "kernel_floor": None,
    "kernel_floor_bytes": 0,
    "kernel_floor_actions_total": 0,
    "kernel_floor_released_bytes_total": 0,
    "kernel_floor_last": None,
    "shortfall_evictions": 0,
    "outside_wired_bytes": None,
}

# kind -> [evictions_total, evicted_bytes_total] for /v1/metrics owner rows.
_EVICTED: dict[str, list[int]] = {}
# id(gen) -> (weakref(gen), prompt_kv_bytes, decode_kv_bytes) for /v1/metrics.
_LIVE_KV: dict[int, tuple] = {}


def _record_eviction(kind: str, nbytes: float) -> None:
    if nbytes <= 0:
        return
    rec = _EVICTED.setdefault(kind, [0, 0])
    rec[0] += 1
    rec[1] += int(nbytes)


def evicted_by_kind() -> dict[str, tuple[int, int]]:
    """Return kind -> (evictions_total, evicted_bytes_total)."""
    return {k: (v[0], v[1]) for k, v in list(_EVICTED.items())}


def registered_holders(kind: str) -> list:
    """Live holders registered under ``apc``, ``arena``, or ``spec_prefix``."""
    refs = {
        "apc": _APC_REFS,
        "arena": _ARENA_REFS,
        "spec_prefix": _SPEC_PREFIX_REFS,
    }.get(kind, {})
    return [h for h in (r() for r in list(refs.values())) if h is not None]


def _sample_live_kv(gen, rows_bytes: float | None) -> None:
    prompt = getattr(gen, "_prompt_batch", None)
    prompt_b = 0 if prompt is None else int(_joined_bytes(prompt))
    rows_b = int(rows_bytes or 0)
    try:
        ref = weakref.ref(gen)
    except TypeError:
        ref = None
    _LIVE_KV[id(gen)] = (ref, prompt_b, rows_b)


def live_kv_bytes() -> int | None:
    """Last sampled KV cache bytes across governed generators (None if off)."""
    if not governor_enabled():
        return None
    total = 0
    for key, (ref, prompt_b, rows_b) in list(_LIVE_KV.items()):
        gen = ref() if ref is not None else None
        if ref is not None and gen is None:
            _LIVE_KV.pop(key, None)
            continue
        try:
            prefills = ref is None or getattr(gen, "_prompt_batch", None) is not None
            has_rows = ref is None or bool(batch_rows(gen))
        except Exception:
            prefills = has_rows = True
        total += (prompt_b if prefills else 0) + (rows_b if has_rows else 0)
    return int(total)


def _record_kernel_floor_action(
    before: float,
    after: float | None,
    evicted: float,
    cleared: float,
    failed_request: bool,
) -> None:
    _STATS["kernel_floor_actions_total"] += 1
    _STATS["kernel_floor_released_bytes_total"] += int(evicted + cleared)
    _STATS["kernel_floor_last"] = {
        "at": time.time(),
        "unwired_before_bytes": int(before),
        "unwired_after_bytes": None if after is None else int(after),
        "evicted_bytes": int(evicted),
        "cleared_bytes": int(cleared),
        "failed_request": bool(failed_request),
    }


def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


_inject_memo: tuple[str, tuple] = ("", ())


def _inject_directives() -> tuple:
    """Parsed GMLX_OOM_INJECT directives (U5 fault injection): a
    comma-separated list of kind@tick, e.g. ``yellow@40,orange@120,
    red@200``. The governor forces the named band's condition at that
    tick, once; ``throw``, ``cbfail`` and ``kill`` belong to the tick
    guard.
    Never set in production."""
    global _inject_memo
    raw = os.environ.get("GMLX_OOM_INJECT", "")
    if raw == _inject_memo[0]:
        return _inject_memo[1]
    out = []
    for part in raw.split(","):
        if "@" not in part:
            continue
        kind, _, t = part.partition("@")
        if kind.strip() in ("throw", "cbfail", "kill"):
            continue  # the tick guard's
        try:
            out.append((kind.strip(), int(t)))
        except ValueError:
            _log.warning("GMLX_OOM_INJECT: unparsable directive %r", part)
    _inject_memo = (raw, tuple(out))
    return _inject_memo[1]


# Directives fire once per process, not per batch generator: tick
# counters restart with every batch cycle, and a soak crosses the
# trigger tick once per cycle.
_INJECT_FIRED: set = set()


def _fire_injections(st: "_GovState") -> set:
    fired = set()
    for kind, tick in _inject_directives():
        key = (kind, tick)
        if st.tick_no >= tick and key not in _INJECT_FIRED:
            _INJECT_FIRED.add(key)
            st.injected.add(key)
            if kind in ("yellow", "orange", "red"):
                fired.add(kind)
                _log.warning("[governor] INJECT: forcing %s at tick %d",
                             kind, st.tick_no)
    return fired


def governor_enabled() -> bool:
    return os.environ.get("GMLX_GOVERNOR", "1") != "0"


def register_cache(name: str, bytes_fn, evict_fn) -> None:
    """Register a resident-byte holder: bytes() and evict(fraction)."""
    _REG[name] = (bytes_fn, evict_fn)


def unregister_cache(name: str) -> None:
    _REG.pop(name, None)


def governor_stats() -> dict:
    # enabled distinguishes guards-off from guards-quiet in metrics
    out = dict(_STATS, enabled=governor_enabled())
    last = out.get("kernel_floor_last")
    if isinstance(last, dict):
        out["kernel_floor_last"] = dict(last)
    floor_now = armed_kernel_floor_bytes()
    out["kernel_floor_bytes"] = int(floor_now)
    # The tick samples the kernel only while a batch decodes. A read at
    # idle gets a live sample, not the last tick's. It runs on the event
    # loop, so it never clears MLX's cache: the landed peer bytes it may
    # hold read as unwired, as the tick's cleared read finds them.
    if floor_now > 0:
        try:
            unw, waiters = _kernel_unwired(), _kernel_waiters()
        except Exception:
            unw = waiters = None
        if unw is not None:
            out["kernel_unwired_bytes"] = int(unw) + cluster_memory.landed_wired()
        if waiters is not None:
            out["kernel_free_page_waiters"] = int(waiters)
    return out


class _GovState:
    def __init__(self):
        self.band = GREEN
        self.band_entered = time.perf_counter()
        self.tick_no = 0
        self.green_streak = 0
        self.tok_ema = 1.0
        self.rows_prev = 0
        # yellow arm/restore
        self.saved_mem_limit = None
        self.saved_cache_limit = None
        # the limits the throttle set in their place
        self.throttle_mem_limit = None
        self.throttle_cache_limit = None
        # the held tables' bytes the throttle's memory limit counts
        self.throttle_table_bytes = 0
        # the generator was collected unclosed (_drop_gone)
        self.gone = False
        self.saved_prefill_step = None
        self.width_clamped = False
        # demand-rung measurement (peak rate per tick)
        self.rung = 0
        self.rung_tick = 0
        self.rung_peak = 0.0
        self.rung_rate_before = None
        # orange
        self.evict_fraction = 0.5
        self.orange_failed = False
        self.shed_times: list = []
        self.pending_shed_bytes = 0.0
        self.shed_measure_from = None
        # the ``cluster_memory.Shed`` the last shed booked its peer bytes
        # to, which its measure reads, or None
        self.shed_peer_from = None
        # time.monotonic() when the last tick, and the last shed's tick,
        # began asking for table drops: a shed counts as recovered only
        # the drops asked at or after its tick began.
        self.tick_asked_from = None
        self.shed_asked_from = None
        # The held tables whose drop had not begun at the last shed
        # (``watch_drops``): one that drops before the next tick for
        # another asker is no recovery of the shed's.
        self.shed_watch = None
        # observed per-tick active growth (EMA); clamps claimed rate
        self.obs_delta_ema = 0.0
        self.last_active = None
        # this model's recent per-tick live cache growth (window decays spikes)
        self.last_live: float | None = None
        self.last_live_rows = 0
        self.last_live_uids: tuple = ()
        self.live_sampled_tick = -999
        self.step_growth_window: deque[float] = deque(maxlen=16)
        # cached slow samples
        self.reg_bytes = 0.0
        self.reg_sampled_tick = -999
        self.last_victim_uid = None
        # a shed whose removal the allocator refused: no retry before
        self.refused_until = 0.0
        # kernel-floor trend: last sub-floor sample of the memory not
        # wired, and the last wall time a stable (non-collapsing) breach
        # was logged
        self.floor_prev = None
        self.kernel_sampled_tick = None
        self.kernel_last = None
        self.kernel_prompt_prev = False
        self.prompt_time_seen = None
        self.floor_warned_at = 0.0
        # last time the pool could not cover a join's shortfall
        self.shortfall_missed_at = None
        # the uids of the join whose shortfall waits for peer segments'
        # teardowns, until the pass after they land or the join leaves
        # the queue
        self.shortfall_pending: frozenset | None = None
        # the uids whose last shortfall pass deferred on an async peer
        # teardown while still over the governed budget
        self.shortfall_deferred_uids: frozenset | None = None
        # the count of landed takes of peer bytes at the last pass that
        # looked: a count that moved since makes the next pass measure
        self.landings_seen = cluster_memory.peer_landings()
        # U5 fault injection: (kind, tick) directives already fired
        self.injected: set = set()


def _state(gen) -> _GovState:
    st = getattr(gen, "_kq_governor", None)
    if st is None:
        st = gen._kq_governor = _GovState()
    return st


def admission_hold_reason(gen) -> str | None:
    """Non-green bands stop admitting; the admit gate consults this."""
    st = getattr(gen, "_kq_governor", None)
    if st is None or st.band == GREEN:
        return None
    return f"governor {_BAND_NAMES[st.band]}"


def _clear_cache() -> None:
    """Clear MLX's buffer cache and reset cluster landed-cache dirty state so
    subsequent headroom and governor reads do not over-credit cleared buffers."""
    mx.clear_cache()
    cluster_memory.note_cache_cleared()


def make_room_for_admission(gen) -> None:
    """The 60 s admit-ceiling handoff: shed, then the gate admits.

    Supersedes blind admission: before the one-row past-ceiling admit,
    evict registered caches outright and reclaim the buffer pool so
    the admit lands into recovered headroom. No-op when disabled."""
    if not governor_enabled():
        return
    st = _state(gen)
    freed = _evict_registered(1.0)
    _clear_cache()
    _STATS["last_action"] = "ceiling-handoff evict"
    _log.warning("[governor] admit-ceiling handoff: evicted %.2f GB of "
                 "registered caches before past-ceiling admit",
                 freed / 1e9)
    st.pending_shed_bytes = 0.0


# A join the pool could not cover asks again this often, since the answer
# walks every block of the pool.
_SHORTFALL_RETRY_S = 1.0

class _Booking:
    """The peer bytes one pass took for the join of ``uids`` on ``st``:
    the consumer the takes are booked to in the pool
    (``cluster_memory.evict_peer_bytes``), which counts them as coming
    back for this booking alone, item by item, until each lands."""

    __slots__ = ("st", "uids")

    def __init__(self, st: "_GovState", uids):
        self.st = st
        self.uids = frozenset(uids)


# The bookings of the passes whose peer bytes are coming back, oldest
# first. A join counts as its own only the bytes of its bookings' takes
# not yet landed; bytes taken for anything else, another join, a load, a
# LoRA turn, an upload or a shed, count for it as none.
_PEER_BOOK: list = []
_PEER_BOOK_LOCK = threading.Lock()


def _own_pending(st: "_GovState", uids) -> int:
    """The peer bytes coming back that the join of ``uids`` took: those of
    its bookings' takes not landed yet. A booking all of whose takes
    landed, or count as used again, leaves the book."""
    with _PEER_BOOK_LOCK:
        mine = [b for b in _PEER_BOOK
                if b.st is st and not b.uids.isdisjoint(uids)]
    total, done = 0, []
    for b in mine:
        n = cluster_memory.peer_pending_bytes(owner=b)
        total += n
        if n <= 0:
            done.append(b)
    if done:
        with _PEER_BOOK_LOCK:
            _PEER_BOOK[:] = [b for b in _PEER_BOOK
                             if not any(b is d for d in done)]
    return total


def _booked(st: "_GovState") -> bool:
    """Whether a join of ``st`` has a booking in the book."""
    return any(b.st is st for b in _PEER_BOOK)


def _book_pending(booking: _Booking, nbytes: int) -> None:
    """Keep ``booking`` while ``nbytes`` of its takes are coming back."""
    if nbytes > 0:
        with _PEER_BOOK_LOCK:
            _PEER_BOOK.append(booking)


def _unbook(st: "_GovState", gone) -> None:
    """Drop the bookings of the joins of ``st`` that ``gone(uids)`` says
    were admitted or left the queue: their bytes coming back count for no
    join from now on."""
    with _PEER_BOOK_LOCK:
        _PEER_BOOK[:] = [b for b in _PEER_BOOK
                         if b.st is not st or not gone(b.uids)]


def _unbook_closed(gen) -> None:
    """A generator that closes drops every booking of its joins: their
    bytes coming back count for no join."""
    st = getattr(gen, "_kq_governor", None)
    if st is not None and _PEER_BOOK:
        _unbook(st, lambda u: True)


def _unbook_gone() -> None:
    """Drop the bookings of generators collected unclosed, which take no
    lock as they go (``drop_gone_throttles``)."""
    if any(b.st.gone for b in list(_PEER_BOOK)):
        with _PEER_BOOK_LOCK:
            _PEER_BOOK[:] = [b for b in _PEER_BOOK if not b.st.gone]


def _peer_landed(st: "_GovState") -> bool:
    """Whether a take of peer bytes of this Mac's landed since this
    generator's last look, whoever it was taken for; the look is taken
    now either way."""
    n = cluster_memory.peer_landings()
    landed = n != st.landings_seen
    st.landings_seen = n
    return landed


def _clear_landed() -> None:
    """Under the wired cap, where MLX's buffer cache reads as used, clear
    it once before a measure when a take of peer bytes landed since the
    last clear (``cluster_memory.clear_if_dirty``): the landed buffers may
    sit there."""
    cluster_memory.clear_if_dirty(capacity.cap_applies)


def _admission_shortfall(gen, st: "_GovState", projected: float):
    """Bytes a join of ``projected`` is over the budget by yellow's own
    test: what the clock needs with the join charged, less the headroom
    there is, a held table this worker asked for counted as room until its
    drop. Negative when the join fits. None without a reading."""
    from .capacity import margin as _cap_margin

    _clear_landed()
    head, _ = _headroom_and_ws(_cap_margin())
    if head is None:
        return None
    from gmlx.stream.table_hold import dropping

    head += dropping(mine=True)
    rate, _ = _demand_bytes(gen, st)
    rate = min(rate, max(8.0 * st.obs_delta_ema, 64e6))
    ky = _env_f("GMLX_GOV_KY", 16.0)
    return st.pending_shed_bytes + projected + ky * rate - head


def admission_over_budget(gen, projected: float) -> bool:
    """Whether a join of ``projected`` is over the governed budget by
    yellow's test (``_admission_shortfall``). False when the governor is
    off, has not run on ``gen`` or has no reading."""
    st = getattr(gen, "_kq_governor", None)
    if st is None or not governor_enabled():
        return False
    short = _admission_shortfall(gen, st, projected)
    return short is not None and short >= 0


def _shortfall_pool(gen):
    """The prompt cache pool a join's shortfall can take from, or None."""
    mgr = getattr(gen, "apc_manager", None)
    return mgr if hasattr(mgr, "evict_bytes") else None


def _shortfall_spec(gen):
    """The drafter's prefix layer a join's shortfall can take from, or
    None."""
    spec = spec_prefix_of(gen)
    return spec if hasattr(spec, "evict_bytes") else None


def _peer_bytes_held() -> bool:
    """Whether this Mac holds peer bytes, or has some coming back."""
    return (cluster_memory.peer_reclaimable_bytes() > 0
            or cluster_memory.peer_pending_bytes() > 0)


def shortfall_eviction_due(gen, uids=()) -> bool:
    """Whether ``cover_admission_shortfall`` may evict for the join of
    ``uids`` now: a governed batch with a prompt cache pool, a drafter's
    prefix layer or peer bytes, in green or yellow, that has not just
    found them short; the join that waits for peer segments' teardowns;
    or, while a join of its generator waits or has peer bytes of its own
    coming back, any join once a take of peer bytes landed since the
    generator's last look, whose pass measures again. The last two take
    no retry back-off. Orange and red own the caches with their own
    rungs."""
    if not governor_enabled():
        return False
    st = getattr(gen, "_kq_governor", None)
    if st is None or st.band > YELLOW:
        return False
    if _waits(st, uids):
        return True
    if ((st.shortfall_pending is not None or _booked(st))
            and cluster_memory.peer_landings() != st.landings_seen):
        return True
    return _evicts(gen, st)


def _evicts(gen, st: "_GovState") -> bool:
    """Whether a pass may evict: a prompt cache pool, a drafter's prefix
    layer or peer bytes, and no retry back-off."""
    if (_shortfall_pool(gen) is None and _shortfall_spec(gen) is None
            and not _peer_bytes_held()):
        return False
    missed = st.shortfall_missed_at
    return (missed is None
            or time.perf_counter() - missed >= _SHORTFALL_RETRY_S)


def shortfall_join_admitted(gen, uids) -> None:
    """Clear the wait of the join a peer teardown held once any of its
    ``uids`` is admitted, and the bytes booked to it."""
    st = getattr(gen, "_kq_governor", None)
    if st is None:
        return
    flag = st.shortfall_pending
    if flag is not None and not flag.isdisjoint(uids):
        st.shortfall_pending = None
    dflag = st.shortfall_deferred_uids
    if dflag is not None and not dflag.isdisjoint(uids):
        st.shortfall_deferred_uids = (dflag - frozenset(uids)) or None
    if _PEER_BOOK:
        _unbook(st, lambda u: not u.isdisjoint(uids))


def shortfall_join_queued(gen, queued) -> None:
    """Clear the wait of the join a peer teardown held once none of its
    uids is in ``queued``, the uids still waiting for admission, and the
    bytes booked to each such join."""
    st = getattr(gen, "_kq_governor", None)
    if st is None:
        return
    flag = st.shortfall_pending
    if flag is not None and flag.isdisjoint(queued):
        st.shortfall_pending = None
    dflag = st.shortfall_deferred_uids
    if dflag is not None:
        st.shortfall_deferred_uids = (dflag & frozenset(queued)) or None
    if _PEER_BOOK:
        _unbook(st, lambda u: u.isdisjoint(queued))


def _clear_deferred_uids(st: "_GovState", uids) -> None:
    dflag = st.shortfall_deferred_uids
    if dflag is not None and not dflag.isdisjoint(uids):
        st.shortfall_deferred_uids = (dflag - frozenset(uids)) or None


def shortfall_waiting(gen, uids) -> bool:
    """Whether ``uids`` deferred on an async peer-segment teardown started
    by :func:`cover_admission_shortfall` while still over the governed
    budget."""
    st = getattr(gen, "_kq_governor", None)
    if st is None:
        return False
    flag = st.shortfall_deferred_uids
    return (flag is not None and not flag.isdisjoint(uids)
            and _own_pending(st, uids) > 0)


def _waits(st: "_GovState", uids) -> bool:
    """Whether the join of ``uids`` is the one that waits for peer
    segments' teardowns: one with any of its rows, such as the rest of a
    waiting join the defer ceiling admitted the head of. The gate clears
    the wait once that join is admitted or leaves the queue; until then
    another join can come first, as a row the tick guard requeues at the
    head of the queue does, and it waits for nothing."""
    flag = st.shortfall_pending
    return flag is not None and not flag.isdisjoint(uids)


def _landing(st: "_GovState", uids) -> bool:
    """Whether this pass is the first of the waiting join, ``uids``, after
    the takes it waits for, its own, landed. Another join's pass never
    lands, and the wait stays the join's: it measures again once bytes
    landed, and a join that fits then takes the room."""
    return _waits(st, uids) and _own_pending(st, uids) == 0


def _fits_without_tables(gen, st: "_GovState", projected: float) -> bool:
    """Whether a join of ``projected`` fits by yellow's test with no table
    held in memory to ask for and none of this worker's dropping: the
    headroom counts those as room, and the gate asks for them before a
    join that needs their room is admitted."""
    left = _admission_shortfall(gen, st, projected)
    if left is None or left >= 0:
        return False
    from gmlx.stream.table_hold import dropping, reclaimable_bytes

    return not reclaimable_bytes() and not dropping(mine=True)


def cover_admission_shortfall(gen, projected: float, slack: float,
                              uids=()) -> bool:
    """Evict what a pending join of ``uids`` is over budget: peer bytes
    first, then the prompt cache pool, the coldest first, then the
    drafter's prefix layer, least recently used first, so the gate admits
    the join now and not after the deferral. ``slack`` is the gate's price
    of what the batch grows by before the join lands. True when the
    eviction gave the shortfall and the join then fits.

    Nothing is evicted when the join fits already or when all of them
    cannot cover the whole shortfall: the deferral and its handoff stand.
    Peer bytes still coming back count as freed for the join they were
    taken for alone (``_PEER_BOOK``). While any count toward the
    shortfall the join defers, with no retry back-off for the join that
    waits, and the first pass after they land measures it again. The
    first pass of any join after a take of peer bytes landed measures
    again too, and a join that fits then takes the room; the wait stays
    the waiting join's, whose own pass lands. A held table counted as
    room keeps those passes from admitting: the gate asks for its drop
    first, as for a join with no peer bytes. A waiting join whose bytes
    coming back cover it defers without reading the caches. Every measure
    under the wired cap clears MLX's cache first once a take landed
    (``_clear_landed``)."""
    if not shortfall_eviction_due(gen, uids):
        return False
    st = gen._kq_governor
    landed = _peer_landed(st)
    if _landing(st, uids):
        st.shortfall_pending = None
        if _fits_without_tables(gen, st, projected):
            _clear_deferred_uids(st, uids)
            st.shortfall_missed_at = None
            _log.info("[governor] the peer bytes a join waited for are "
                      "back; the join fits")
            return True
    elif landed:
        if _fits_without_tables(gen, st, projected):
            _clear_deferred_uids(st, uids)
            st.shortfall_missed_at = None
            _log.info("[governor] peer bytes are back; the join fits")
            return True
        if not _waits(st, uids) and not _evicts(gen, st):
            return False
    mgr, spec = _shortfall_pool(gen), _shortfall_spec(gen)
    short = _admission_shortfall(gen, st, projected)
    if short is None or short < 0:
        _clear_deferred_uids(st, uids)
        return False
    now = time.perf_counter()
    want = short + max(0.0, slack)
    from gmlx.stream.table_hold import (dropping, reclaim_held_tables,
                                        reclaimable_bytes)

    # The headroom counts the tables held in memory as room, and those
    # this worker asked for until they drop: they are dropped before peer
    # bytes or the prompt cache give any. The ask does not wait, so the
    # model's running rows go on; a join that counts on the room of a drop
    # this worker asked for is judged again at a later tick, once it ran.
    # The room of a drop another load or cache asked for is theirs: the
    # join neither counts on it nor waits for it.
    held = reclaimable_bytes()
    if held:
        reclaim_held_tables(held, wait=False)
    if dropping(mine=True):
        return False
    # The bytes coming back belong to the join they were freed for.
    theirs = st.shortfall_pending is not None and not _waits(st, uids)
    pending = _own_pending(st, uids)
    if pending and pending >= want:
        # They cover it: the join waits, and nothing needs the pool's walk.
        return _cover_with_peer_bytes(gen, st, projected, uids, want, short,
                                      pending, theirs)
    peer = cluster_memory.peer_reclaimable_bytes()
    room = ((mgr.reclaimable_bytes() if mgr is not None else 0)
            + (spec.governor_bytes() if spec is not None else 0)
            + peer + pending)
    if room < want:
        st.shortfall_missed_at = now
        return False
    if peer or pending:
        return _cover_with_peer_bytes(gen, st, projected, uids, want, short,
                                      pending, theirs)
    pool_freed = mgr.evict_bytes(want) if mgr is not None else 0
    spec_freed = (spec.evict_bytes(want - pool_freed)
                  if spec is not None and pool_freed < want else 0)
    _record_eviction("apc", pool_freed)
    _record_eviction("spec_prefix", spec_freed)
    freed = pool_freed + spec_freed
    _clear_cache()
    _STATS["shortfall_evictions"] += 1
    _STATS["last_action"] = (
        f"admission shortfall evict freed {freed / 1e9:.2f} GB")
    left = _admission_shortfall(gen, st, projected)
    fits = left is not None and left < 0
    st.shortfall_missed_at = None if fits else now
    _log.info("[governor] admission shortfall %.2f GB: evicted %.2f GB of "
              "the prompt cache pool, coldest first, and %.2f GB of the "
              "drafter's prefix layer; the join %s",
              short / 1e9, pool_freed / 1e9, spec_freed / 1e9,
              "fits" if fits else "is still over budget")
    return fits


def _cover_with_peer_bytes(gen, st: "_GovState", projected: float, uids,
                           want: float, short: float, pending: int,
                           theirs: bool = False) -> bool:
    """The rest of ``cover_admission_shortfall`` when peer bytes count:
    the ones still coming back come off ``want`` first, then peer bytes
    are evicted, then the prompt cache pool and the drafter's prefix layer
    give what is still short. ``theirs``: another join waits for the bytes
    coming back, so a pass with bytes of its own coming back defers with
    the retry back-off and leaves that join's wait as it is; its later
    passes count them as freed and evict no more for them."""
    mgr, spec = _shortfall_pool(gen), _shortfall_spec(gen)
    rest = want - pending
    peer_freed = peer_pending = 0
    if rest > 0:
        booking = _Booking(st, uids)
        peer_freed, peer_pending = cluster_memory.evict_peer_bytes(
            math.ceil(rest), owner=booking)
        rest -= peer_freed + peer_pending
        _book_pending(booking, peer_pending)
    pool_freed = mgr.evict_bytes(rest) if mgr is not None and rest > 0 else 0
    spec_freed = (spec.evict_bytes(rest - pool_freed)
                  if spec is not None and pool_freed < rest else 0)
    _record_eviction("peer_snapshots", peer_freed)
    _record_eviction("peer_segments", peer_pending)
    _record_eviction("apc", pool_freed)
    _record_eviction("spec_prefix", spec_freed)
    freed = peer_freed + pool_freed + spec_freed
    if freed or peer_pending:
        # A pass that only waits evicts and logs nothing.
        if freed:
            _clear_cache()
        _STATS["shortfall_evictions"] += 1
        _STATS["last_action"] = (
            f"admission shortfall evict freed {freed / 1e9:.2f} GB, "
            f"{(pending + peer_pending) / 1e9:.2f} GB coming back")
        _log.info("[governor] admission shortfall %.2f GB: evicted %.2f GB "
                  "of peer bytes now and %.2f GB in teardown, %.2f GB of the "
                  "prompt cache pool and %.2f GB of the drafter's prefix "
                  "layer; %.2f GB were already coming back",
                  short / 1e9, peer_freed / 1e9, peer_pending / 1e9,
                  pool_freed / 1e9, spec_freed / 1e9, pending / 1e9)
    if pending or peer_pending:
        st.shortfall_deferred_uids = (
            (st.shortfall_deferred_uids or frozenset()) | frozenset(uids)
        )
        if theirs:
            st.shortfall_missed_at = time.perf_counter()
            return False
        # The join waits for the teardowns: no retry stamp, and no cache
        # is evicted for the bytes they give back.
        st.shortfall_pending = frozenset(uids)
        return False
    left = _admission_shortfall(gen, st, projected)
    fits = left is not None and left < 0
    if fits:
        _clear_deferred_uids(st, uids)
    st.shortfall_missed_at = None if fits else time.perf_counter()
    return fits


# ---------------------------------------------------------------- sampling

def _ceiling_bytes(ws: float, margin: float) -> float:
    """The governed ceiling (``capacity.wired_cap_bytes``)."""
    from .capacity import wired_cap_bytes

    return wired_cap_bytes(ws, margin) or 0.0


def _read_outside_wired() -> None:
    """Read the memory wired outside the server, live, once a tick, in a
    process under the wired cap: the kernel's wired count (one
    host_statistics64 call) less what the server holds wired
    (``prefill_decay.own_wired_bytes``), booked in
    ``capacity.note_live_outside_wired``. The wired cap, and with it the
    headroom every reader admits against, is priced from it while it sits
    above the startup reading."""
    from .capacity import (cap_applies, note_live_outside_wired,
                           priced_outside_wired_bytes)

    if not cap_applies():
        return
    from gmlx.gen.prefill_decay import own_wired_bytes

    from .kernel_vm import wired_bytes

    wired = wired_bytes()
    own = None if wired is None else own_wired_bytes()
    if own is None:
        return
    note_live_outside_wired(wired, own)
    _STATS["outside_wired_bytes"] = int(priced_outside_wired_bytes())


def _headroom_and_ws(margin: float):
    """The headroom under the governed ceiling, and the working set."""
    from gmlx.gen.prefill_decay import headroom_bytes

    from .capacity import cap_applies, working_set_bytes

    engaged = cap_applies()
    head = headroom_bytes(margin) if engaged else headroom_bytes()
    if head is None:
        return None, 0.0
    ws = working_set_bytes()
    if ws is None:
        return None, 0.0
    if engaged:
        # Measured under the wired cap already.
        return head, ws
    # headroom_bytes is measured against the full WS; shift it down to
    # the governed ceiling
    return head - (ws - _ceiling_bytes(ws, margin)), ws


def _headroom_again(margin: float):
    """The headroom read again within a tick, a held table asked for
    counted as room until its holder's next step boundary drops it, and a
    shed's peer bytes until they are back, as in the tick's first read."""
    back = _shed_pending()
    head, _ = _headroom_and_ws(margin)
    if head is None:
        return None
    from gmlx.stream.table_hold import dropping

    return head + dropping() + back


def _floor_collapsing(cur: float, prev, floor: float) -> bool:
    return bool(cur < 0.25 * floor
                or (prev is not None
                    and (cur < 0.5 * floor or prev - cur > 1e9)))


def _kernel_unwired():
    from gmlx.memory import kernel as _mem_kernel

    return _mem_kernel.unwired_bytes()


def _kernel_waiters():
    from gmlx.memory import kernel as _mem_kernel

    return _mem_kernel.free_page_waiters()


def _kernel_floor_bytes() -> float:
    from gmlx.memory import kernel as _mem_kernel

    return _mem_kernel.kernel_floor_bytes()


# Compatibility mirror of gmlx.memory.kernel._ARMED_FLOOR.
_ARMED_FLOOR = float(
    getattr(sys.modules.get("gmlx.memory.kernel"), "_ARMED_FLOOR", 0.0)
)


def armed_kernel_floor_bytes() -> float:
    return _ARMED_FLOOR


def _sample_registered(st: _GovState) -> float:
    if st.tick_no - st.reg_sampled_tick < 16:
        return st.reg_bytes
    st.reg_sampled_tick = st.tick_no
    total = 0.0
    for name in list(_REG):
        entry = _REG.get(name)
        if entry is None:
            continue
        bytes_fn, _ = entry
        try:
            total += float(bytes_fn())
        except Exception:
            _log.warning("[governor] registered cache %r bytes() failed; "
                         "dropping registrant", name, exc_info=True)
            _REG.pop(name, None)
    st.reg_bytes = total
    return total


def _demand_bytes(gen, st: _GovState) -> tuple:
    """(rate, oneshot). Rate recurs every tick and may be multiplied
    by lookahead factors. Oneshot (admission projection, pending shed
    transient) is charged against headroom once; multiplying it into
    the rate math turns a deep pending prompt batch into a false
    collision."""
    from .mem_preflight import FixedRows

    rates = getattr(gen, "_kq_admit_kv_rates", None)
    state_only = bool(getattr(gen, "_kq_admit_state_only", False))
    if not rates and not state_only:
        from .capacity import boot_kv_rates

        rates = boot_kv_rates(getattr(gen, "model", None))
    rate_sum = sum(
        k.get("rate", 0.0) for k in (rates or {}).values()
        if not isinstance(k.get("window"), FixedRows)
    )
    rows = batch_rows(gen)
    rate = rate_sum * rows * max(st.tok_ema, 1.0)
    oneshot = st.pending_shed_bytes
    proj = getattr(gen, "_kq_admit_last_projection", None)
    if proj is not None:
        oneshot += _join_charge(gen, proj)
    return rate, oneshot


# How long a projection prices a join that has not started.
_JOIN_WAIT_S = 30.0


def _join_charge(gen, proj) -> float:
    """What the join the admission projection ``proj`` priced has still
    to take from the headroom. ``proj`` is ``(stamp, projected, uids)``,
    the uids those of the join's candidates. The gate projects no join
    while a prompt batch runs, so the batch is that join's when it holds
    one of them: what its caches hold already came out of the headroom,
    and only the rest is still to come, however long its prefill runs. A
    join the gate admitted without a projection is not the one priced,
    and neither is a join that has gone: the stamp charges for neither.
    A join still waiting, or a stamp with no uids, charges for
    ``_JOIN_WAIT_S`` after it."""
    projected = proj[1]
    uids = set(proj[2]) if len(proj) > 2 else None
    batch = gen._prompt_batch
    if batch is not None and uids is not None and uids & set(
            getattr(batch, "uids", ()) or ()):
        return max(0.0, projected - _joined_bytes(batch))
    if time.perf_counter() - proj[0] >= _JOIN_WAIT_S:
        return 0.0
    if batch is not None and uids is None:
        return max(0.0, projected - _joined_bytes(batch))
    pending = gen._unprocessed_sequences
    if pending and (uids is None or uids & {s[0] for s in pending}):
        return projected
    return 0.0


def _joined_bytes(batch) -> float:
    """Bytes the caches of an in-flight prompt batch hold, from array
    metadata (no eval, no sync)."""
    from gmlx.cache.kv_cache import cache_nbytes

    try:
        return float(cache_nbytes(getattr(batch, "prompt_cache", None)))
    except Exception:
        return 0.0


def _shed_transient_bytes(gen, st: _GovState) -> float:
    """Priced cost of orange's own action: extract of the largest row
    plus the per-cache filter gather, summed (extract runs first)."""
    live = float(getattr(gen, "_kq_admit_live_bytes", 0.0))
    rows = max(1, batch_rows(gen))
    n_caches = max(1, int(getattr(gen, "_kq_admit_n_caches", 1)))
    row_bytes = 2.0 * live / rows  # largest row bounded by 2x the mean
    gather = live / (rows * n_caches)
    return row_bytes + gather


# ---------------------------------------------------------------- rungs

def _pause_admission(gen, st: _GovState) -> None:
    pass  # the hold is the band itself; admit_gate reads admission_hold_reason


# The throttles that hold a memory or cache limit they set, oldest
# first: only the newest that holds a limit puts its saved one back
# (_disarm_throttle). A generator's close takes its throttle off
# (release_throttle), and one collected unclosed goes at the next arm,
# disarm or tick of any generator, or at a model's unload
# (drop_gone_throttles).
_HOLDERS: list = []
_HOLDERS_LOCK = threading.Lock()


def _drop_gone() -> None:
    """Disarm the throttles whose generator was collected unclosed. The
    collection only marks them, since it can run on a thread that holds
    a lock; the caller holds _HOLDERS_LOCK."""
    for h in [h for h in _HOLDERS if h.gone]:
        _disarm_locked(h)


def drop_gone_throttles() -> None:
    """Put back the limits of the throttles whose generator was collected
    unclosed (``_drop_gone``). Each tick calls it, so a new generator that
    ticks green from its start still drops them, and a model's unload
    calls it after its collection, when no generator may tick again. The
    caller holds no limit lock. The bookings of those generators' joins
    go too (``_unbook_gone``)."""
    if _PEER_BOOK:
        _unbook_gone()
    if not any(h.gone for h in list(_HOLDERS)):
        return
    with _HOLDERS_LOCK:
        _drop_gone()


def _arm_throttle(gen, st: _GovState, ws: float, margin: float) -> None:
    from gmlx.memory import limits as _limits

    key = ("throttle", id(st))
    with _HOLDERS_LOCK, _limits.LIMIT_LOCK:
        _drop_gone()
        if st.saved_mem_limit is None:
            tables = _tables_in_memory_as_room()
            limit = _throttle_limit(ws, margin, tables)
            try:
                st.saved_mem_limit = _limits.hold_memory_limit(
                    key, limit, how="set", holder="throttle"
                )
                st.throttle_mem_limit = limit
                st.throttle_table_bytes = tables
            except Exception:
                st.saved_mem_limit = None
                _log.warning("[governor] set_memory_limit failed",
                             exc_info=True)
        if st.saved_cache_limit is None:
            cap = int(_env_f("GMLX_GOV_THROTTLE_CACHE_GB", 2.0) * 1e9)
            try:
                st.saved_cache_limit = _limits.hold_cache_limit(
                    key, cap, how="lower", holder="throttle"
                )
                st.throttle_cache_limit = cap
            except Exception:
                st.saved_cache_limit = None
        held = (st.saved_mem_limit is not None
                or st.saved_cache_limit is not None)
        if held and not any(h is st for h in _HOLDERS):
            _HOLDERS.append(st)


def _tables_in_memory_as_room() -> int:
    """Bytes of the tables held in memory that count as room: those a
    reclaim can drop, and those a reclaim asked for that are still in
    memory until their holder's next step boundary."""
    from gmlx.stream.table_hold import dropping, reclaimable_bytes

    return reclaimable_bytes() + dropping()


def _throttle_limit(ws: float, margin: float, tables: int) -> int:
    """The throttle's MLX memory limit: the governed ceiling in allocator
    terms. Allocator-tracked streamed expert bytes sit inside it without
    occupying working set, and ``tables``, the tables held in memory, sit
    inside it as room, as in headroom_bytes."""
    from gmlx.gen.prefill_decay import streamed_tracked_bytes, untracked_weight_bytes

    return int(_ceiling_bytes(ws, margin) + untracked_weight_bytes()
               + streamed_tracked_bytes() + tables)


def _rearm_throttle(st: _GovState) -> None:
    """An armed throttle's limit follows the held tables: one dropped
    since the arm leaves the room it stood for. The other terms keep
    their values from the arm."""
    from gmlx.memory import limits as _limits

    tables = _tables_in_memory_as_room()
    with _HOLDERS_LOCK, _limits.LIMIT_LOCK:
        ours = st.throttle_mem_limit
        if ours is None or tables == st.throttle_table_bytes:
            return
        limit = int(ours + tables - st.throttle_table_bytes)
        try:
            if _limits.update_if_top("memory", ("throttle", id(st)), limit):
                st.throttle_mem_limit = limit
                st.throttle_table_bytes = tables
        except Exception:
            _log.warning("[governor] set_memory_limit failed",
                         exc_info=True)


def _disarm_throttle(gen, st: _GovState) -> None:
    """Release this throttle's memory and cache limit holds."""
    with _HOLDERS_LOCK:
        _drop_gone()
        _disarm_locked(st)


def _disarm_locked(st: _GovState) -> None:
    from gmlx.memory import limits as _limits

    i = next((k for k, h in enumerate(_HOLDERS) if h is st), None)
    if i is not None:
        del _HOLDERS[i]
    key = ("throttle", id(st))
    for which in ("mem", "cache"):
        saved = getattr(st, f"saved_{which}_limit")
        setattr(st, f"saved_{which}_limit", None)
        setattr(st, f"throttle_{which}_limit", None)
        if saved is None:
            continue
        try:
            if which == "mem":
                _limits.release_memory_limit(key)
            else:
                _limits.release_cache_limit(key)
        except Exception:
            _log.warning("[governor] %s limit restore failed; the "
                         "throttle limit stays",
                         "memory" if which == "mem" else "cache",
                         exc_info=True)


def release_throttle(gen) -> None:
    """Take the throttle of ``gen`` off the holders when the generator
    closes (each batch's end, and the model's unload): its saved limits go
    back, or pass to the next holder, as at its disarm
    (``_disarm_throttle``), so the limits the oldest throttle found come
    back when the last one goes. A closed generator never ticks green
    again to disarm."""
    st = getattr(gen, "_kq_governor", None)
    if st is not None and (st.saved_mem_limit is not None
                           or st.saved_cache_limit is not None):
        _disarm_throttle(gen, st)


def _arm_demand_rung(gen, st: _GovState) -> None:
    """Advance the yellow demand ladder one rung. Rung 1 halves the
    prefill chunk (the serve peak is the last chunk's score transient,
    linear in step); rung 2 clamps speculative width (verify transient
    is width x block x vocab). Client cost is latency only."""
    if st.rung == 0:
        step = getattr(gen, "prefill_step_size", None)
        if isinstance(step, int) and step > 512:
            st.saved_prefill_step = step
            gen.prefill_step_size = max(512, step // 2)
            _STATS["last_action"] = f"prefill step {step}->{step // 2}"
            _log.warning("[governor] yellow rung: prefill step %d -> %d",
                         step, gen.prefill_step_size)
        st.rung = 1
        return
    if st.rung == 1:
        if not st.width_clamped and getattr(gen, "draft_model", None) \
                is not None:
            from gmlx.spec.speculative import set_governor_width_clamp

            clamp = max(1, batch_rows(gen) // 2)
            set_governor_width_clamp(clamp)
            st.width_clamped = True
            _STATS["last_action"] = f"spec width clamp {clamp}"
            _log.warning("[governor] yellow rung: speculative width "
                         "clamped to %d", clamp)
        st.rung = 2


def _restore_demand_rungs(gen, st: _GovState) -> None:
    if st.saved_prefill_step is not None:
        gen.prefill_step_size = st.saved_prefill_step
        st.saved_prefill_step = None
    if st.width_clamped:
        try:
            from gmlx.spec.speculative import set_governor_width_clamp

            set_governor_width_clamp(0)
        except Exception:
            _log.warning("[governor] speculative width clamp release failed",
                         exc_info=True)
        st.width_clamped = False
    st.rung = 0
    st.rung_rate_before = None


def _refusal_backoff(st: _GovState) -> bool:
    """Whether a refused removal's back-off holds. Orange and red skip
    their whole shed step until it ends: the evict, the reclaim and the
    removal would each repeat at tick rate against the same refusal.
    The kernel floor collapse skips only its failure; its evict and
    cache clear still run."""
    return time.perf_counter() < st.refused_until


def _refused(st: _GovState, what: str, victim) -> None:
    """Book a shed whose removal the allocator refused at every try: the
    row still decodes, so nothing is shed, and the next try waits out
    the back-off. Logged once per back-off window; with the back-off
    off, a refusal that persists logs at every tick."""
    backoff = _refusal_backoff_s()
    st.refused_until = time.perf_counter() + backoff
    _STATS["removals_refused"] += 1
    _STATS["last_action"] = f"{what} uid={victim} refused"
    _log.warning("[governor] %s of row %s refused at every try; the row "
                 "still decodes, trying again in %.3g s", what, victim,
                 backoff)


_REFUSAL_BACKOFF_MAX_S = 60.0


def _refusal_backoff_s() -> float:
    """GMLX_GOV_REFUSAL_BACKOFF_S, at most a minute so no value blocks
    every shed; 0, a negative value or NaN turns the back-off off."""
    v = _env_f("GMLX_GOV_REFUSAL_BACKOFF_S", 5.0)
    if not v > 0.0:
        return 0.0
    return min(v, _REFUSAL_BACKOFF_MAX_S)


def _shed_allowed(st: _GovState) -> bool:
    now = time.perf_counter()
    cap = int(_env_f("GMLX_GOV_SHEDS_PER_MIN", 4))
    st.shed_times = [t for t in st.shed_times if now - t < 60.0]
    if len(st.shed_times) >= cap:
        _STATS["sheds_suppressed"] += 1
        return False
    return True


def _registered_bytes() -> float:
    total = 0.0
    for name in list(_REG):
        entry = _REG.get(name)
        if entry is None:
            continue
        bytes_fn, _ = entry
        try:
            total += float(bytes_fn() or 0)
        except Exception:
            _log.warning("[governor] registered cache %r bytes() failed; "
                         "dropping registrant", name, exc_info=True)
            _REG.pop(name, None)
    return total


def _floor_deficit(recl: float, floor: float) -> float:
    """Bytes a first sub-floor sample reclaims: the deficit plus half a
    floor of margin. A decode arena is tens of GB; taking all of it for a
    50 MB dip costs every later token."""
    return (floor - recl) + 0.5 * floor


def _bytes_fraction(want: float, have: float) -> float:
    """Share of ``have`` registered bytes that frees ``want``: all of it
    with nothing registered."""
    if have <= 0:
        return 1.0
    return min(1.0, max(0.0, want / have))


# The sheds whose takes of peer bytes are still coming back
# (``cluster_memory.Shed``), oldest first.
_SHEDS: list = []
_SHEDS_LOCK = threading.Lock()


def _book_shed(shed) -> None:
    """Keep ``shed`` while any of its takes is coming back."""
    if cluster_memory.peer_pending_bytes(owner=shed) > 0:
        with _SHEDS_LOCK:
            _SHEDS.append(shed)


def _shed_pending() -> int:
    """The peer bytes the governor's sheds took that are still coming back:
    segments tearing down, snapshots not dropped yet. Every read of the
    memory after a shed counts them as freed, as it counts a held table
    asked for, and reads them first: a byte that leaves memory between the
    two reads counts twice, never not at all. A shed none of whose takes
    is coming back leaves the book. 0 without a cluster."""
    if not _SHEDS:
        return 0
    with _SHEDS_LOCK:
        sheds = list(_SHEDS)
    total, done = 0, []
    for shed, (n, _) in zip(sheds, cluster_memory.peer_shed_figures(sheds)):
        total += n
        if n <= 0:
            done.append(shed)
    if done:
        with _SHEDS_LOCK:
            _SHEDS[:] = [x for x in _SHEDS if not any(x is d for d in done)]
    return total


def _peer_recovered(shed) -> float:
    """The peer bytes ``shed`` freed that MLX's active bytes do not show:
    its takes still coming back, which count as freed, and the zero-copy
    weights of its segments whose teardown landed, which MLX's active
    bytes never held, read as one. A take that counts as used again adds
    nothing. 0 for None."""
    if shed is None:
        return 0.0
    (pending, landed), = cluster_memory.peer_shed_figures([shed])
    return float(pending + landed)


def _took_peer_bytes(shed) -> bool:
    """Whether ``shed`` took any peer bytes."""
    return shed.weights > 0 or cluster_memory.peer_pending_bytes(owner=shed) > 0


def _evict_peer_first(want: float, local: float, shed) -> tuple:
    """Take up to ``want`` bytes of peer bytes for ``shed``, then the
    fraction of the ``local`` registered bytes that sheds the rest. A
    segment in teardown counts as freed."""
    freed, pending = cluster_memory.evict_peer_bytes(math.ceil(want), shed)
    _record_eviction("peer_snapshots", freed)
    _record_eviction("peer_segments", pending)
    took = float(freed + pending)
    rest = want - took
    if rest <= 0 or local <= 0:
        return took, 0.0
    return took, min(1.0, rest / local)


def _wired_limit_raised() -> bool:
    from gmlx.stream.wired_limit import wired_limit_raised

    return wired_limit_raised()


def _shed_pending_wired() -> int:
    """:func:`_shed_pending` as the kernel's memory not wired counts it:
    those bytes while MLX's wired limit is raised, where they read as
    wired until back; 0 at limit 0, where they read as unwired already
    (``cluster_memory.landed_wired``)."""
    back = _shed_pending()
    return back if back and _wired_limit_raised() else 0


def _evict_registered(fraction: float | None = None, *,
                      want: float | None = None, shed=None) -> float:
    """Shed the registered caches, after asking for the drop of the tables
    models hold in memory. The headroom counted those as room already, so
    the caches give what the caller needs, as on main. The need is
    ``want`` bytes, or ``fraction`` of the registered and peer reclaimable
    bytes. Peer bytes go first, booked to ``shed`` (a fresh
    ``cluster_memory.Shed`` when None), and the caches shed the rest; a
    full fraction takes all of both. Returns the bytes freed."""
    from gmlx.stream.table_hold import reclaim_held_tables, reclaimable_bytes

    # Asked without a wait: the worker's running rows go on, and the
    # tables leave at their holder's next step boundary.
    held = reclaimable_bytes()
    if held:
        dropped_tbl = reclaim_held_tables(held, wait=False)
        if dropped_tbl:
            _record_eviction("table_hold", dropped_tbl)
    freed = 0.0
    peer = cluster_memory.peer_reclaimable_bytes()
    if peer > 0:
        local = _registered_bytes()
        if shed is None:
            shed = cluster_memory.Shed()
        if want is None and fraction >= 1.0:
            got, pending = cluster_memory.evict_peer_bytes(peer, shed)
            _record_eviction("peer_snapshots", got)
            _record_eviction("peer_segments", pending)
            freed = float(got + pending)
        else:
            need = want if want is not None else fraction * (local + peer)
            freed, fraction = _evict_peer_first(need, local, shed)
        _book_shed(shed)
        if fraction <= 0.0:
            return freed
    elif want is not None:
        fraction = _bytes_fraction(want, _registered_bytes())
    for name in list(_REG):
        entry = _REG.get(name)
        if entry is None:
            continue
        _, evict_fn = entry
        try:
            took = float(evict_fn(fraction) or 0)
            freed += took
            if took > 0:
                _record_eviction(name.split(":", 1)[0], took)
        except Exception:
            _log.warning("[governor] registered cache %r evict() failed; "
                         "dropping registrant", name, exc_info=True)
            _REG.pop(name, None)
    return freed


def _apc_disk_armed(gen) -> bool:
    mgr = getattr(gen, "apc_manager", None)
    return mgr is not None and getattr(mgr, "disk", None) is not None


class RetireOutcome(enum.Enum):
    """What ``_retire_largest`` did. Compare by identity: an outcome has
    no truth value."""

    RETIRED = "retired"
    NONE = "none"          # every row was passed over
    REFUSED = "refused"    # the allocator refused the removal

    def __bool__(self):
        raise TypeError("compare a RetireOutcome by identity")


def _retire_largest(gen, st: _GovState) -> RetireOutcome:
    """Orange's width lever: remove the largest decode row and requeue
    it as itself through the tick guard's ledger (replay = prompt +
    delivered; APC makes the re-prefill warm). A row in the middle of a
    forced close is passed over: the retire can wait, and a close is a
    few tokens long. A speaking row is passed over too: it cannot
    replay, so a retire would end its reply. Returns REFUSED when the
    allocator refused the removal at every try and the row still
    decodes."""
    from gmlx.stream.table_hold import watch_drops

    from . import tick_guard as tg

    tg_st = tg._state(gen)
    victim = tg._pick_victim(gen, tg_st, spare=tg.mid_close,
                             spare_uid=lambda uid: tg.speaks(gen, uid))
    if victim is None:
        return RetireOutcome.NONE
    st.shed_asked_from = st.tick_asked_from
    # The memory first: a table watched after it was in it.
    before = mx.get_active_memory()
    st.shed_watch = watch_drops()
    pending = _shed_transient_bytes(gen, st)
    if not tg._rebuild_row(gen, tg_st, victim):
        _refused(st, "retire", victim)
        return RetireOutcome.REFUSED
    if victim == st.last_victim_uid:
        _STATS["victim_repeats"] += 1
    st.last_victim_uid = victim
    tg_st.last_victim = victim
    st.pending_shed_bytes = pending
    st.shed_times.append(time.perf_counter())
    st.shed_measure_from = float(before)
    st.shed_peer_from = None
    _STATS["orange_retires"] += 1
    _STATS["last_action"] = f"retire uid={victim}"
    return RetireOutcome.RETIRED


def _live_rows(gen) -> bool:
    from . import tick_guard as tg

    return bool(tg._live_decode_rows(gen))


def _fail_largest(gen, st: _GovState, why: str) -> bool:
    """Red: fail the largest decode row for good. False when there is
    none, or when the allocator refused its removal at every try and the
    row still decodes; nothing is booked then."""
    from gmlx.stream.table_hold import watch_drops

    from . import tick_guard as tg

    tg_st = tg._state(gen)
    victim = tg._pick_victim(gen, tg_st)
    if victim is None:
        return False
    st.shed_asked_from = st.tick_asked_from
    # The memory first: a table watched after it was in it.
    before = mx.get_active_memory()
    st.shed_watch = watch_drops()
    if not tg._fail_row_permanently(gen, tg_st, victim, why):
        _refused(st, "red fail", victim)
        return False
    if victim == st.last_victim_uid:
        _STATS["victim_repeats"] += 1
    st.last_victim_uid = victim
    tg_st.last_victim = victim
    st.shed_times.append(time.perf_counter())
    st.shed_measure_from = float(before)
    st.shed_peer_from = None
    _STATS["red_failures"] += 1
    _STATS["last_action"] = f"red fail uid={victim}"
    return True


# ---------------------------------------------------------------- bands

def _enter(gen, st: _GovState, band: int, ws: float, margin: float) -> None:
    global _PEAK_HIGH
    if band == st.band:
        return
    up = band > st.band
    _log.warning("[governor] band %s -> %s", _BAND_NAMES[st.band],
                 _BAND_NAMES[band])
    st.band = band
    st.band_entered = time.perf_counter()
    _STATS["band"] = _BAND_NAMES[band]
    # wall-clock stamp: the band is per batch cycle and goes stale when
    # the engine idles; metrics readers get the age, not a false green
    _STATS["band_changed_at"] = time.time()
    if band >= YELLOW and up:
        try:
            mx.reset_peak_memory()
        except Exception:  # noqa: S110 - peak reset is advisory
            pass
        _PEAK_HIGH = 0.0
        st.rung_peak = 0.0
        st.rung_tick = st.tick_no
        st.rung_rate_before = None
    if band >= YELLOW:
        if st.saved_mem_limit is None and st.saved_cache_limit is None:
            _STATS["yellow_entries"] += 1
        _arm_throttle(gen, st, ws, margin)
    if band == GREEN:
        _disarm_throttle(gen, st)
        _restore_demand_rungs(gen, st)
        st.evict_fraction = 0.5
        st.orange_failed = False
        # a refusal before the pressure passed says nothing of the next
        st.refused_until = 0.0


_PEAK_HIGH = 0.0


def note_peak_reset(peak: float) -> None:
    """Keep the highest peak seen before an external mx.reset_peak_memory()
    so yellow demand-rung measurement never observes a spurious drop."""
    global _PEAK_HIGH
    if peak > _PEAK_HIGH:
        _PEAK_HIGH = float(peak)


def _measure_rung(gen, st: _GovState) -> None:
    """Escalate the yellow demand ladder only on a measured miss: the
    peak-growth rate over the rung window did not fall."""
    window = max(2, int(_env_f("GMLX_GOV_RUNG_TICKS", 4)))
    if st.tick_no - st.rung_tick < window:
        return
    try:
        peak = max(float(mx.get_peak_memory()), _PEAK_HIGH)
    except Exception:
        return
    rate = (peak - st.rung_peak) / max(1, st.tick_no - st.rung_tick)
    st.rung_peak = peak
    st.rung_tick = st.tick_no
    if st.rung_rate_before is None:
        st.rung_rate_before = rate
        return
    if rate >= st.rung_rate_before and st.rung < 2:
        _arm_demand_rung(gen, st)
    st.rung_rate_before = rate


def _prompt_may_step(gen) -> bool:
    """A prompt chunk can run on this tick: one is in flight, or the queue
    holds a prompt the gate is not holding and the batch has at least one
    free decode slot."""
    if getattr(gen, "_prompt_batch", None) is not None:
        return True
    if not getattr(gen, "_unprocessed_sequences", None):
        return False
    if admission_hold_reason(gen) is not None:
        return False
    room = getattr(gen, "completion_batch_size", None)
    if room is None:
        return True
    if room - batch_rows(gen) <= 0:
        return False
    admit_group(gen)
    return True


def _kernel_sample(gen, st: "_GovState", floor: float):
    """The kernel's unwired bytes for this tick. Read live on the first
    tick, every 16 ticks after, on a tick where a prompt chunk can run
    and on the tick after any step that ran one (the tick runs before the
    step, a chunk can wire GBs, and a request inserted mid-step is
    admitted at the end of the same step), and on every tick while the
    last read sat under twice the floor; a plain decode tick between
    reuses the last read, since a decode step moves memory by a few MB
    and the read is three sysctl calls. A read that failed is retried
    next tick. A floor of 0 reads nothing."""
    if floor <= 0:
        return None
    last = st.kernel_last
    prompt_now = _prompt_may_step(gen)
    st.prompt_time_seen = getattr(gen, "_prompt_time_counter", None)
    due = (st.kernel_sampled_tick is None
           or last is None
           or st.tick_no - st.kernel_sampled_tick >= 16
           or last < 2 * floor
           or prompt_now
           or st.kernel_prompt_prev)
    st.kernel_prompt_prev = prompt_now
    if due:
        # The buffers of peer bytes that landed read as wired while a
        # generation holds MLX's wired limit raised, cap or not: the floor
        # rung would evict for them.
        cluster_memory.clear_if_dirty()
        st.kernel_last = _kernel_unwired()
        st.kernel_sampled_tick = st.tick_no
    return st.kernel_last


def _fail_prefill_batch(gen, st: _GovState, why: str) -> bool:
    """Red with no decode rows to fail: stop the in-flight prompt batch
    alone with ``why`` so other queued requests and the server carry on."""
    pb = getattr(gen, "_prompt_batch", None)
    if pb is None:
        return False
    uids = list(getattr(pb, "uids", ()) or ())
    from . import tick_guard as tg

    tg_st = tg._state(gen)
    tg._drop_prompt_batch(gen, RuntimeError(why))
    for uid in uids:
        tg._fail_row_permanently(gen, tg_st, uid, why, remove=False)
    _STATS["red_failures"] += len(uids) or 1
    _STATS["last_action"] = f"red fail prefill uids={uids}"
    return bool(uids)


def _governor_tick(gen) -> None:
    from .capacity import margin as _cap_margin

    drop_gone_throttles()
    st = _state(gen)
    st.tick_no += 1
    margin = _cap_margin()
    ky = _env_f("GMLX_GOV_KY", 16.0)
    dy = int(_env_f("GMLX_GOV_DY", 8))
    ko = _env_f("GMLX_GOV_KO", 4.0)
    min_dwell = _env_f("GMLX_GOV_MIN_DWELL_S", 2.0)

    _maybe_register_apc(gen)
    _maybe_register_arena(gen)
    _maybe_register_snaps()
    _read_outside_wired()
    _clear_landed()
    back = _shed_pending()
    seen_land = cluster_memory.peer_landings()
    head, ws = _headroom_and_ws(margin)
    if cluster_memory.peer_landings() != seen_land:
        _clear_landed()
        back = _shed_pending()
        head, ws = _headroom_and_ws(margin)
    if head is None:
        return
    from gmlx.stream.table_hold import (dropped_for_others, dropping,
                                        reclaim_held_tables,
                                        reclaimable_bytes, watch_drops)

    # A held table asked for is room until its holder's next step
    # boundary drops it, as it was before the ask, and so are the peer
    # bytes a shed took until they are back (``_headroom_again``).
    head += dropping() + back
    from .memory import admit_reserve_bytes, live_cache_bytes, walk_changed_batch

    # Walk full rates/live figures only when the batch membership changes,
    # keeping steady-state decode ticks free of repeated update_kv_rates walks.
    walk_changed_batch(gen)
    rows_now = batch_rows(gen)
    _sample_registered(st)
    rate, oneshot = _demand_bytes(gen, st)
    # observation clamp: claimed rate may exceed measured growth by at
    # most 8x, so a wrong demand model can throttle but cannot shed
    # until real allocations corroborate it
    active = float(mx.get_active_memory())
    active_grew = st.last_active is not None and (active - st.last_active) > 1e6
    if st.last_active is not None:
        delta = max(0.0, active - st.last_active)
        st.obs_delta_ema = 0.8 * st.obs_delta_ema + 0.2 * delta
    st.last_active = active
    uids_now = tuple(
        getattr(getattr(gen, "_generation_batch", None), "uids", None) or ()
    )
    if rows_now > 0:
        same_batch = (
            st.last_live is not None
            and rows_now == st.last_live_rows
            and uids_now == st.last_live_uids
        )
        # Re-read cache metadata only on batch change, active growth > 1 MB,
        # or every 16 ticks, avoiding a full layer walk on quiet decode ticks.
        if (not same_batch or active_grew
                or st.tick_no - st.live_sampled_tick >= 16):
            cur_live = live_cache_bytes(gen)
            st.live_sampled_tick = st.tick_no
            if same_batch:
                st.step_growth_window.append(max(0.0, cur_live - (st.last_live or 0.0)))
            st.last_live = cur_live
            st.last_live_rows = rows_now
            st.last_live_uids = uids_now
        else:
            st.step_growth_window.append(0.0)
        if st.step_growth_window:
            gen._kq_step_growth_bytes = max(st.step_growth_window)
    else:
        st.last_live = None
        st.last_live_rows = 0
        st.last_live_uids = ()
        st.live_sampled_tick = -999
    _sample_live_kv(gen, st.last_live)
    rate = min(rate, max(8.0 * st.obs_delta_ema, 64e6))
    demand = rate + oneshot
    # The headroom counts the tables held in memory as room. Where the
    # memory without them would read yellow, they are asked for first,
    # without a wait: the worker's running rows go on.
    st.tick_asked_from = time.monotonic()
    held = reclaimable_bytes()
    reserve = admit_reserve_bytes(ws, gen)
    # A waiting deferred prompt clear holds scratch in MLX's cache, which
    # counts as used under the wired cap. Flush it and re-read headroom
    # whenever the tick would otherwise reclaim tables or leave green, while
    # leaving comfortable green ticks free to overlap the clear with the GPU.
    from gmlx.gen import deferred_clear as _dc

    if _dc.pending():
        _ttc = max(0.0, head - oneshot) / max(rate, 1.0)
        _clock = head / max(rate, 1.0)
        _would_act = (
            _ttc <= ky
            or (held and max(0.0, head - held - oneshot) / max(rate, 1.0) <= ky)
            or (_clock <= ky and (
                head - oneshot - ko * rate
                < _shed_transient_bytes(gen, st) + reserve
                or head - demand < 0.0
            ))
        )
        if _would_act:
            _dc.run()
            head2, ws2 = _headroom_and_ws(margin)
            if head2 is not None:
                head = head2 + dropping() + back
                ws = ws2
                reserve = admit_reserve_bytes(ws, gen)
    if held and max(0.0, head - held - oneshot) / max(rate, 1.0) <= ky:
        reclaim_held_tables(held, wait=False)
    if st.throttle_mem_limit is not None:
        _rearm_throttle(st)
    # ttc: recurring growth against the headroom left after the
    # pending one-shot lands
    ttc = max(0.0, head - oneshot) / max(rate, 1.0)

    # escalation clock is rate-only: an oversized pending one-shot is
    # the admission gate's problem (it declines), and tight-but-stable
    # levels hold and throttle. Only observed recurring growth can run
    # the clock that sheds resident rows.
    clock = head / max(rate, 1.0)
    orange_now = (clock <= ky
                  and head - oneshot - ko * rate
                  < _shed_transient_bytes(gen, st) + reserve)
    red_now = (clock <= ky and head - demand < 0.0) or st.orange_failed

    # measured recovery for the last shed. Escalates only from orange
    # and only while the orange condition still holds: concurrent
    # refill of an evicted cache makes the byte delta negative with
    # the pressure gone.
    if st.shed_measure_from is not None:
        # A table the shed asked for counts as recovered while its drop
        # waits for its holder's next step boundary, as where the evict
        # waited for the drop. One another load or cache asked for, or
        # this worker before the shed's tick, for a join, is no recovery
        # of the shed's, pending or dropped since.
        # Peer bytes the shed took count wherever they are: still
        # coming back, or gone from the zero-copy weight bytes. Read
        # before MLX's active bytes, as the headroom reads them.
        peer = _peer_recovered(st.shed_peer_from)
        recovered = (st.shed_measure_from - float(mx.get_active_memory())
                     + dropping(mine=True, since=st.shed_asked_from)
                     - dropped_for_others(st.shed_watch,
                                          st.shed_asked_from)
                     + peer)
        _STATS["last_recovered_bytes"] = int(recovered)
        # A watch made while a table's bytes were leaving reads back more
        # than left the shed's measure (``watch_drops``): its recovery is
        # not measured, and no row fails for it.
        unmeasured = getattr(st.shed_watch, "leaving", False)
        if (recovered <= 0 and st.band == ORANGE and orange_now
                and not unmeasured):
            st.orange_failed = True
            red_now = True
        st.shed_measure_from = None
        st.shed_peer_from = None
        st.shed_watch = None
        st.pending_shed_bytes = 0.0

    forced = _fire_injections(st)
    if "yellow" in forced:
        ttc = 0.0
        st.green_streak = 0
    if "orange" in forced:
        orange_now = True
    if "red" in forced:
        red_now = True

    dwelled = time.perf_counter() - st.band_entered >= min_dwell
    if ttc > ky:
        st.green_streak += 1
    else:
        st.green_streak = 0

    # Kernel floor: the box's memory not wired, not the process's view.
    # Other apps' memory counts as not wired, since the kernel
    # compresses or swaps it. Below the floor nothing else in this tick
    # matters: the rate math can read green while the kernel is a few
    # hundred MB from a livelock (2026-08-24: active 87 GB + cache 27 GB
    # on a 128 GB box, governor green throughout).
    floor = _kernel_floor_bytes()
    back = _shed_pending_wired() if floor > 0 else 0
    seen_kland = cluster_memory.peer_landings()
    unw = _kernel_sample(gen, st, floor)
    if floor > 0 and cluster_memory.peer_landings() != seen_kland:
        back = _shed_pending_wired()
        unw = _kernel_sample(gen, st, floor)
    if unw is not None:
        # The peer bytes a shed took count as not wired until they are
        # back, as if they had left now, while they read as wired.
        unw += back
    _STATS["kernel_unwired_bytes"] = None if unw is None else int(unw)
    if unw is not None and unw < floor and _dc.pending():
        _dc.run()
        unw2 = _kernel_unwired()
        if unw2 is not None:
            unw = unw2 + back
            st.kernel_last = unw2
            _STATS["kernel_unwired_bytes"] = int(unw)
    if unw is not None and unw < floor:
        _STATS["kernel_floor_reds"] += 1
        # Reclaim on the first sub-floor sample and while collapsing. A
        # stable breach holds; evicting every tick would only walk the
        # decode arena to its floor for nothing.
        prev = st.floor_prev
        collapsing = _floor_collapsing(unw, prev, floor)
        reclaimed_now = prev is None or collapsing
        cleared = 0.0
        if reclaimed_now:
            # A collapse takes everything; a first dip takes the deficit,
            # peer bytes first at any wired limit.
            freed = (_evict_registered(1.0) if collapsing
                     else _evict_registered(want=_floor_deficit(unw, floor)))
            try:
                cache_before = float(mx.get_cache_memory())
            except Exception:
                cache_before = 0.0
            _clear_cache()
            try:
                cache_after = float(mx.get_cache_memory())
            except Exception:
                cache_after = cache_before
            cleared = max(0.0, cache_before - cache_after)
            back = _shed_pending_wired()
            unw2 = _kernel_unwired()
            if unw2 is not None:
                # A table the evict asked for leaves at its holder's next
                # step boundary, as if it had left now.
                unw2 += dropping()
            st.kernel_last = unw2
            if unw2 is not None:
                unw2 += back
        else:
            freed = 0.0
            unw2 = unw
        if unw2 is not None and unw2 >= floor:
            _enter(gen, st, RED, ws, margin)
            if reclaimed_now:
                _record_kernel_floor_action(unw, unw2, freed, cleared, False)
            _log.warning("[governor] kernel floor: memory not wired "
                         "%.2f GB < %.2f GB; evicted %.2f GB, cache "
                         "cleared, now %.2f GB", unw / 1e9, floor / 1e9,
                         freed / 1e9, unw2 / 1e9)
            _STATS["last_action"] = (
                f"kernel floor reclaim freed {freed / 1e9:.2f} GB")
            st.floor_prev = None
            st.orange_failed = False
            return
        cur = (unw2 or 0)
        st.floor_prev = cur
        if not _floor_collapsing(cur, prev, floor):
            if reclaimed_now:
                _record_kernel_floor_action(unw, unw2, freed, cleared, False)
            now = time.perf_counter()
            if now - st.floor_warned_at >= 30.0:
                st.floor_warned_at = now
                _log.warning("[governor] kernel floor: memory not wired "
                             "%.2f GB < %.2f GB but stable; nothing to "
                             "reclaim (evicted %.2f GB); holding, no "
                             "shed", cur / 1e9, floor / 1e9, freed / 1e9)
            _STATS["last_action"] = "kernel floor stable; no shed"
            return
        _enter(gen, st, RED, ws, margin)
        _log.warning("[governor] kernel floor: memory not wired %.2f GB "
                     "< %.2f GB and collapsing (prev %.2f GB); evicted "
                     "%.2f GB", cur / 1e9, floor / 1e9,
                     (prev or 0) / 1e9, freed / 1e9)
        failed_req = False
        if not _refusal_backoff(st) and _shed_allowed(st):
            why = (f"governor red: memory not wired "
                   f"{cur / 1e9:.2f} GB below floor "
                   f"{floor / 1e9:.2f} GB and collapsing")
            if batch_rows(gen) > 0:
                failed_req = bool(_fail_largest(gen, st, why))
            elif getattr(gen, "_prompt_batch", None) is not None:
                failed_req = bool(_fail_prefill_batch(gen, st, why))
        _record_kernel_floor_action(unw, unw2, freed, cleared, failed_req)
        st.orange_failed = False
        return
    st.floor_prev = None

    if red_now and batch_rows(gen) == 0 and getattr(gen, "_prompt_batch", None) is not None:
        # Never stop a prompt-only batch on an estimate, max_tokens join
        # projection, or a stale orange_failed from an earlier batch.
        head_macos, ws_macos = _headroom_and_ws(0.0)
        if head_macos is not None:
            head_macos += dropping() + back
        if head_macos is not None and head_macos <= 0.0:
            _evict_registered(want=-head_macos if head_macos < 0.0 else 64e6)
            _clear_cache()
            head_macos, ws_macos = _headroom_and_ws(0.0)
            if head_macos is not None:
                head_macos += dropping() + _shed_pending()
            if head_macos is not None and head_macos <= 0.0:
                pb = gen._prompt_batch
                cur_step = (getattr(pb, "_kq_prefill_step_cap", None)
                            or getattr(pb, "prefill_step_size", None))
                min_step = max(1, int(_env_f("GMLX_PREFILL_MIN_STEP", 256)))
                if not (isinstance(cur_step, int) and cur_step > min_step):
                    from gmlx.gen import prefill_decay as _pd

                    head_macos, ws_macos = _pd._wait_for_macos_room(
                        sys.modules[__name__], head_macos, ws_macos or ws
                    )
            if head_macos is not None and head_macos <= 0.0:
                _enter(gen, st, RED, ws, margin)
                if not _refusal_backoff(st) and _shed_allowed(st):
                    pb = gen._prompt_batch
                    cur_step = (getattr(pb, "_kq_prefill_step_cap", None)
                                or getattr(pb, "prefill_step_size", None))
                    min_step = max(1, int(_env_f("GMLX_PREFILL_MIN_STEP", 256)))
                    if isinstance(cur_step, int) and cur_step > min_step:
                        nxt = max(min_step, cur_step // 2)
                        pb._kq_prefill_step_cap = nxt
                        _STATS["last_action"] = (
                            f"red prefill shrink {cur_step}->{nxt} "
                            f"(free {head_macos / 1e9:.2f} GB)"
                        )
                    else:
                        lim = _ceiling_bytes(ws_macos or ws, 0.0)
                        why = (f"governor red: measured free memory "
                               f"{head_macos / 1e9:.2f} GB at limit "
                               f"{lim / 1e9:.2f} GB")
                        _fail_prefill_batch(gen, st, why)
                st.orange_failed = False
                return
        # Fall through so yellow entry, rung measurement, and green recovery
        # continue while the prompt prefills.
        st.orange_failed = False
    if red_now and batch_rows(gen) > 0:
        _enter(gen, st, RED, ws, margin)
        if not _refusal_backoff(st) and _shed_allowed(st):
            static_red = head - demand < 0.0
            if static_red and not st.orange_failed:
                # Reclaim before destroying work: registered caches and
                # the MLX buffer pool can hold tens of GB. The
                # orange-failed path already ran and failed an evict.
                freed = _evict_registered(1.0)
                _clear_cache()
                head2 = _headroom_again(margin)
                if head2 is not None and head2 - demand >= 0.0:
                    _STATS["last_action"] = (
                        f"red reclaim freed {freed / 1e9:.2f} GB, "
                        "shed skipped")
                    st.orange_failed = False
                    return
                head = head2 if head2 is not None else head
            elif st.orange_failed:
                # Orange's full evict ran dry a tick ago, but rows
                # finish and caches regenerate between ticks: reclaim
                # and re-check the orange shortfall against current
                # headroom before failing a row permanently (122B
                # run-5 shed: red fail while the burst was already
                # draining). Pressure that survives the re-check still
                # sheds.
                freed = _evict_registered(1.0)
                _clear_cache()
                head2 = _headroom_again(margin)
                if (head2 is not None and head2 - demand >= 0.0
                        and head2 - oneshot - ko * rate
                        >= _shed_transient_bytes(gen, st) + reserve):
                    _STATS["last_action"] = (
                        f"red retry freed {freed / 1e9:.2f} GB, "
                        "shed skipped")
                    st.orange_failed = False
                    return
                head = head2 if head2 is not None else head
            why = (f"headroom {head / 1e9:.2f} GB below next-tick "
                   f"demand {demand / 1e9:.2f} GB"
                   if static_red else
                   f"orange recovery failed with headroom "
                   f"{head / 1e9:.2f} GB, demand {demand / 1e9:.2f} GB")
            if batch_rows(gen) > 0:
                _fail_largest(gen, st, f"governor red: {why}")
            else:
                _fail_prefill_batch(gen, st, f"governor red: {why}")
        st.orange_failed = False
        return
    if orange_now and batch_rows(gen) > 0:
        _enter(gen, st, ORANGE, ws, margin)
        if not _refusal_backoff(st) and _shed_allowed(st):
            st.shed_asked_from = st.tick_asked_from
            # The memory first: a table watched after it was in it.
            before = mx.get_active_memory()
            st.shed_watch = watch_drops()
            shed = cluster_memory.Shed()
            freed = _evict_registered(st.evict_fraction, shed=shed)
            st.shed_peer_from = shed if _took_peer_bytes(shed) else None
            _clear_cache()
            _STATS["orange_evictions"] += 1
            _STATS["last_action"] = (
                f"evict {st.evict_fraction:.1f} freed {freed / 1e9:.2f} GB")
            st.shed_times.append(time.perf_counter())
            st.shed_measure_from = float(before)
            # dry: a full-fraction evict cannot clear the orange
            # condition's shortfall
            shortfall = (_shed_transient_bytes(gen, st) + reserve
                         + oneshot + ko * rate - head)
            if st.evict_fraction >= 1.0 and freed < shortfall:
                # registered caches are dry; the width lever is next
                if _apc_disk_armed(gen):
                    outcome = _retire_largest(gen, st)
                    if outcome is RetireOutcome.REFUSED:
                        # The removal never ran, so the dry evict before
                        # it is no shed either: nothing is measured, and
                        # orange samples again after the back-off.
                        st.shed_times.pop()
                        st.shed_measure_from = None
                        st.shed_peer_from = None
                    elif outcome is RetireOutcome.NONE and _live_rows(gen):
                        # Every row is in a forced close. A dry evict while
                        # they finish is not a shed, so it neither counts
                        # against the cap nor is measured as a failed
                        # recovery. Orange tries again next tick; red still
                        # guards the headroom.
                        st.shed_times.pop()
                        st.shed_measure_from = None
                        st.shed_peer_from = None
                        _STATS["retires_deferred"] += 1
                        _STATS["last_action"] = (
                            "retire deferred: every row is in a forced close")
                else:
                    st.orange_failed = True  # fall through to red next tick
            st.evict_fraction = min(1.0, st.evict_fraction + 0.5)
        return
    if ttc <= ky:
        _enter(gen, st, YELLOW, ws, margin)
        if st.rung_rate_before is None and st.tick_no - st.rung_tick >= 1:
            try:
                st.rung_peak = max(float(mx.get_peak_memory()), _PEAK_HIGH)
            except Exception:  # noqa: S110 - peak read is advisory; the rung measures without it
                pass
        _measure_rung(gen, st)
        return
    if st.band != GREEN and st.green_streak >= dy and dwelled:
        _enter(gen, st, GREEN, ws, margin)


def _harvest_tick(gen, st: _GovState, out) -> None:
    """Post-tick: fold emitted tokens per row into the tokens/tick EMA
    the demand model uses, and mark a step that ran a prompt chunk so the
    next tick reads the kernel live."""
    seen = st.prompt_time_seen
    if seen is not None and getattr(gen, "_prompt_time_counter", seen) != seen:
        st.kernel_prompt_prev = True
    try:
        responses = out[1]
    except Exception:
        return
    rows = max(1, batch_rows(gen))
    per_row = len(responses) / rows if responses else 0.0
    st.tok_ema = 0.8 * st.tok_ema + 0.2 * per_row if per_row else st.tok_ema


def _register_weak(refs: dict, name: str, holder) -> None:
    """Register ``holder``'s governor_bytes and governor_evict under
    ``name`` through a weak reference, kept in ``refs``. Idempotent for a
    live holder; a dead one at the same address is replaced."""
    live = refs.get(name)
    if name in _REG and live is not None and live() is holder:
        return
    ref = weakref.ref(holder)
    refs[name] = ref

    def _bytes():
        h = ref()
        return h.governor_bytes() if h is not None else 0

    def _evict(fraction):
        h = ref()
        return h.governor_evict(fraction) if h is not None else 0

    register_cache(name, _bytes, _evict)


_APC_REFS: dict = {}       # registry name -> weakref of the manager


def _apc_name(mgr) -> str:
    return f"apc:{id(mgr)}"


def _maybe_register_apc(gen) -> None:
    """Self-register the serve APC manager the first time a governed
    tick sees it: each model's own, so the pool of a model loaded after a
    swap, or beside another, gives way too. The model's teardown
    unregisters it (``unregister_apc``)."""
    mgr = getattr(gen, "apc_manager", None)
    if mgr is None or not hasattr(mgr, "governor_bytes"):
        return
    _register_weak(_APC_REFS, _apc_name(mgr), mgr)


def unregister_apc(mgr) -> None:
    name = _apc_name(mgr)
    unregister_cache(name)
    _APC_REFS.pop(name, None)


_ARENA_REFS: dict = {}     # registry name -> weakref of the feeder


def _arena_name(feeder) -> str:
    return f"arena:{id(feeder)}"


def _maybe_register_arena(gen) -> None:
    """Self-register a streaming model's decode arena the first time a
    governed tick sees it. The arena is MLX-tracked and the largest
    reclaimable block on an over-RAM model; shrinking it costs decode
    speed, where a shed costs a request."""
    model = getattr(gen, "model", None)
    if model is None:
        return
    try:
        from gmlx.stream.installs import streaming_owner

        feeder = getattr(streaming_owner(model), "_kq_decode_feeder", None)
    except Exception:
        return
    if feeder is None or not hasattr(feeder, "governor_evict"):
        return
    _register_weak(_ARENA_REFS, _arena_name(feeder), feeder)


def unregister_arena(feeder) -> None:
    name = _arena_name(feeder)
    unregister_cache(name)
    _ARENA_REFS.pop(name, None)


_SNAPS_NAME = "decode_snaps"


def _maybe_register_snaps() -> None:
    """Register the decode snapshot rings of every live request, which
    a ckpt model's rows fill while they decode: one registrant for all
    models, holding nothing once no request runs."""
    if _SNAPS_NAME in _REG:
        return
    from gmlx.cache.snapshot import evict_snapshot_rings, snapshot_ring_bytes

    register_cache(_SNAPS_NAME, snapshot_ring_bytes, evict_snapshot_rings)


_SPEC_PREFIX_REFS: dict = {}   # registry name -> weakref of the cache


def _spec_prefix_name(cache) -> str:
    return f"spec_prefix:{id(cache)}"


def register_spec_prefix(cache) -> None:
    """Register a drafter's prefix layer (``SpecPrefixCache``, its
    whole-prompt snapshots and hiddens) when it comes up, so orange, red,
    the kernel floor and the admit-ceiling handoff evict it, least
    recently used first. Idempotent; a dead cache at the same address is
    replaced."""
    _register_weak(_SPEC_PREFIX_REFS, _spec_prefix_name(cache), cache)


def unregister_spec_prefix(cache) -> None:
    name = _spec_prefix_name(cache)
    unregister_cache(name)
    _SPEC_PREFIX_REFS.pop(name, None)


def unregister_spec_prefix_of(model) -> None:
    """Unregister the drafter's prefix layer of a model at its teardown.
    It rides the generator's model, the language model on the serve
    path."""
    for holder in (model, getattr(model, "language_model", None)):
        cache = getattr(holder, "_spec_prefix_cache", None)
        if cache is not None:
            unregister_spec_prefix(cache)


def spec_prefix_of(gen):
    """The drafter's prefix layer on the generator's model, or None."""
    return getattr(getattr(gen, "model", None), "_spec_prefix_cache", None)


def install_governor() -> bool:
    """Wrap BatchGenerator._next with the band ladder. Install after
    the trace wrapper and before the tick guard, so the guard contains
    any memory error a governor action itself trips. Idempotent."""
    if not governor_enabled():
        return False
    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    if wrapped_with(_ar.BatchGenerator._next, _INSTALLED_FLAG):
        return True
    _orig = _ar.BatchGenerator._next
    harvest_warned = [False]

    def _governed_next(self, **kwargs):
        try:
            _governor_tick(self)
        except Exception:
            _log.warning("[governor] tick decision failed; running "
                         "ungoverned", exc_info=True)
        out = _orig(self, **kwargs)
        try:
            _harvest_tick(self, _state(self), out)
        except Exception:
            if not harvest_warned[0]:
                harvest_warned[0] = True
                _log.warning("[governor] harvest failed; band inputs may "
                             "go stale (warn-once)", exc_info=True)
        return out

    setattr(_governed_next, _INSTALLED_FLAG, True)
    _ar.BatchGenerator._next = link(_governed_next, _orig)
    _orig_close = _ar.BatchGenerator.close

    def _governed_close(self):
        try:
            release_throttle(self)
        except Exception:
            _log.warning("[governor] throttle release at close failed",
                         exc_info=True)
        _LIVE_KV.pop(id(self), None)
        _unbook_closed(self)
        return _orig_close(self)

    def _collected(self):
        # A collection can run on a thread that holds a limit lock, so a
        # generator collected unclosed takes none: it marks its throttle,
        # and the next arm, disarm or tick, or the model's unload, drops
        # it (drop_gone_throttles).
        st = getattr(self, "_kq_governor", None)
        if st is not None:
            st.gone = True
        _LIVE_KV.pop(id(self), None)
        _orig_close(self)

    _ar.BatchGenerator.close = link(_governed_close, _orig_close)
    _ar.BatchGenerator.__del__ = link(_collected, _ar.BatchGenerator.__del__)
    from gmlx.memory import ceiling as _mem_ceiling
    from gmlx.memory import kernel as _mem_kernel

    armed_floor, floor_note = _mem_kernel.arm_kernel_floor()
    _STATS["kernel_floor"] = floor_note
    _STATS["kernel_floor_bytes"] = int(armed_floor)
    global _ARMED_FLOOR
    _ARMED_FLOOR = armed_floor
    try:
        margin = _mem_ceiling.margin()
        ws = _mem_ceiling.working_set_bytes()
        ceiling = (
            f"{_ceiling_bytes(ws, margin) / 1e9:.1f} GB"
            if ws is not None
            else "unknown"
        )
    except Exception:
        ceiling = "unknown"
    # Startup banner, not an ops message: install runs before uvicorn's
    # dictConfig wires the gmlx logger, so an INFO record here would be
    # dropped silently (the 2026-08-24 crash log has no governor line
    # at all). print keeps the armed state visible.
    print(f"[governor] installed: ceiling {ceiling}, kernel floor "
          f"{floor_note}")
    return True
