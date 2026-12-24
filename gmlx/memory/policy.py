"""Memory policy owner: governor, idle release, admission projections, and gates.

Owns every memory decision in gmlx.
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
from typing import Any, NoReturn

from gmlx.serve.batch_rows import batch_rows
from gmlx.serve.short_rows import admit_group
from gmlx.upstream.patching import link, wrapped_with

from . import ceiling as _ceiling
from . import kernel as _kernel
from . import reclaim as _reclaim

_GB = 1e9


def _mx():
    import mlx.core as mx

    return mx


_log = logging.getLogger(__name__)

_INSTALLED_FLAG = "_kq_gguf_governor"

GREEN, YELLOW, ORANGE, RED = 0, 1, 2, 3
_BAND_NAMES = ("green", "yellow", "orange", "red")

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


# id(gen) -> (weakref(gen), prompt_kv_bytes, decode_kv_bytes) for /v1/metrics.
_LIVE_KV: dict[int, tuple] = {}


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



def governor_stats() -> dict:
    # enabled distinguishes guards-off from guards-quiet in metrics
    out: dict[str, Any] = dict(_STATS, enabled=governor_enabled())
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
            out["kernel_unwired_bytes"] = int(unw) + _reclaim.landed_wired()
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
        self.saved_mem_limit: int | None = None
        self.saved_cache_limit: int | None = None
        # the limits the throttle set in their place
        self.throttle_mem_limit: int | None = None
        self.throttle_cache_limit: int | None = None
        # the held tables' bytes the throttle's memory limit counts
        self.throttle_table_bytes = 0
        # the generator was collected unclosed (_drop_gone)
        self.gone = False
        self.saved_prefill_step: int | None = None
        self.width_clamped = False
        # demand-rung measurement (peak rate per tick)
        self.rung = 0
        self.rung_tick = 0
        self.rung_peak = 0.0
        self.rung_rate_before: float | None = None
        # orange
        self.evict_fraction = 0.5
        self.orange_failed = False
        self.shed_times: list = []
        self.pending_shed_bytes = 0.0
        self.shed_measure_from: float | None = None
        # the ``_reclaim.Shed`` the last shed booked its peer bytes
        # to, which its measure reads, or None
        self.shed_peer_from: Any = None
        # time.monotonic() when the last tick, and the last shed's tick,
        # began asking for table drops: a shed counts as recovered only
        # the drops asked at or after its tick began.
        self.tick_asked_from: float | None = None
        self.shed_asked_from: float | None = None
        # The held tables whose drop had not begun at the last shed
        # (``watch_drops``): one that drops before the next tick for
        # another asker is no recovery of the shed's.
        self.shed_watch: list | None = None
        # observed per-tick active growth (EMA); clamps claimed rate
        self.obs_delta_ema = 0.0
        self.last_active: float | None = None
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
        self.floor_prev: int | None = None
        self.kernel_sampled_tick: int | None = None
        self.kernel_last: int | None = None
        self.kernel_prompt_prev = False
        self.prompt_time_seen: float | None = None
        self.floor_warned_at = 0.0
        # last time the pool could not cover a join's shortfall
        self.shortfall_missed_at: float | None = None
        # the uids of the join whose shortfall waits for peer segments'
        # teardowns, until the pass after they land or the join leaves
        # the queue
        self.shortfall_pending: frozenset | None = None
        # the uids whose last shortfall pass deferred on an async peer
        # teardown while still over the governed budget
        self.shortfall_deferred_uids: frozenset | None = None
        # the count of landed takes of peer bytes at the last pass that
        # looked: a count that moved since makes the next pass measure
        self.landings_seen = _reclaim.peer_landings()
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
    _mx().clear_cache()
    _reclaim.note_cache_cleared()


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
    (``_reclaim.evict_peer_bytes``), which counts them as coming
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
        n = _reclaim.peer_pending_bytes(owner=b)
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
    n = _reclaim.peer_landings()
    landed = n != st.landings_seen
    st.landings_seen = n
    return landed


def _clear_landed() -> None:
    """Under the wired cap, where MLX's buffer cache reads as used, clear
    it once before a measure when a take of peer bytes landed since the
    last clear (``_reclaim.clear_if_dirty``): the landed buffers may
    sit there."""
    _reclaim.clear_if_dirty(_ceiling.cap_applies)


def _admission_shortfall(gen, st: "_GovState", projected: float):
    """Bytes a join of ``projected`` is over the budget by yellow's own
    test: what the clock needs with the join charged, less the headroom
    there is, a held table this worker asked for counted as room until its
    drop. Negative when the join fits. None without a reading."""
    from gmlx.memory.ceiling import margin as _cap_margin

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
    spec = _reclaim.spec_prefix_of(gen)
    return spec if hasattr(spec, "evict_bytes") else None


def _peer_bytes_held() -> bool:
    """Whether this Mac holds peer bytes, or has some coming back."""
    return (_reclaim.peer_reclaimable_bytes() > 0
            or _reclaim.peer_pending_bytes() > 0)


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
            and _reclaim.peer_landings() != st.landings_seen):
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
    peer = _reclaim.peer_reclaimable_bytes()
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
    _reclaim._record_eviction("apc", pool_freed)
    _reclaim._record_eviction("spec_prefix", spec_freed)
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
        peer_freed, peer_pending = _reclaim.evict_peer_bytes(
            math.ceil(rest), owner=booking)
        rest -= peer_freed + peer_pending
        _book_pending(booking, peer_pending)
    pool_freed = mgr.evict_bytes(rest) if mgr is not None and rest > 0 else 0
    spec_freed = (spec.evict_bytes(rest - pool_freed)
                  if spec is not None and pool_freed < rest else 0)
    _reclaim._record_eviction("peer_snapshots", peer_freed)
    _reclaim._record_eviction("peer_segments", peer_pending)
    _reclaim._record_eviction("apc", pool_freed)
    _reclaim._record_eviction("spec_prefix", spec_freed)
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
    """The governed ceiling (``_ceiling.wired_cap_bytes``)."""
    from gmlx.memory.ceiling import wired_cap_bytes

    return wired_cap_bytes(ws, margin) or 0.0


def _read_outside_wired() -> None:
    """Read the memory wired outside the server, live, once a tick, in a
    process under the wired cap: the kernel's wired count (one
    host_statistics64 call) less what the server holds wired
    (``prefill_decay.own_wired_bytes``), booked in
    ``capacity.note_live_outside_wired``. The wired cap, and with it the
    headroom every reader admits against, is priced from it while it sits
    above the startup reading."""
    from gmlx.memory.ceiling import (cap_applies, note_live_outside_wired,
                                   priced_outside_wired_bytes)

    if not cap_applies():
        return
    from gmlx.memory.ceiling import own_wired_bytes

    from gmlx.memory.kernel import wired_bytes

    wired = wired_bytes()
    own = None if wired is None else own_wired_bytes()
    if wired is None or own is None:
        return
    note_live_outside_wired(wired, own)
    _STATS["outside_wired_bytes"] = int(priced_outside_wired_bytes())


def _headroom_and_ws(margin: float):
    """The headroom under the governed ceiling, and the working set."""
    from gmlx.memory.ceiling import headroom_bytes

    from gmlx.memory.ceiling import cap_applies, working_set_bytes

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
    return _kernel.unwired_bytes()


def _kernel_waiters():
    return _kernel.free_page_waiters()


def _kernel_floor_bytes() -> float:
    return _kernel.kernel_floor_bytes()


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
    with _reclaim._REG_LOCK:
        names = list(_reclaim._REG)
    for name in names:
        with _reclaim._REG_LOCK:
            entry = _reclaim._REG.get(name)
        if entry is None:
            continue
        bytes_fn, _ = entry
        try:
            total += float(bytes_fn())
        except Exception:
            _log.warning("[governor] registered cache %r bytes() failed; "
                         "dropping registrant", name, exc_info=True)
            _reclaim.unregister_cache(name)
    st.reg_bytes = total
    return total


def _demand_bytes(gen, st: _GovState) -> tuple:
    """(rate, oneshot). Rate recurs every tick and may be multiplied
    by lookahead factors. Oneshot (admission projection, pending shed
    transient) is charged against headroom once; multiplying it into
    the rate math turns a deep pending prompt batch into a false
    collision."""
    from gmlx.serve.mem_preflight import FixedRows

    rates = getattr(gen, "_kq_admit_kv_rates", None)
    state_only = bool(getattr(gen, "_kq_admit_state_only", False))
    if not rates and not state_only:
        from gmlx.serve.capacity import boot_kv_rates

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
    from . import limits as _limits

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
    from gmlx.memory.ceiling import streamed_tracked_bytes, untracked_weight_bytes

    return int(_ceiling_bytes(ws, margin) + untracked_weight_bytes()
               + streamed_tracked_bytes() + tables)


def _rearm_throttle(st: _GovState) -> None:
    """An armed throttle's limit follows the held tables: one dropped
    since the arm leaves the room it stood for. The other terms keep
    their values from the arm."""
    from . import limits as _limits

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
    from . import limits as _limits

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
    with _reclaim._REG_LOCK:
        names = list(_reclaim._REG)
    for name in names:
        with _reclaim._REG_LOCK:
            entry = _reclaim._REG.get(name)
        if entry is None:
            continue
        bytes_fn, _ = entry
        try:
            total += float(bytes_fn() or 0)
        except Exception:
            _log.warning("[governor] registered cache %r bytes() failed; "
                         "dropping registrant", name, exc_info=True)
            _reclaim.unregister_cache(name)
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
# (``_reclaim.Shed``), oldest first.
_SHEDS: list = []
_SHEDS_LOCK = threading.Lock()


def _book_shed(shed) -> None:
    """Keep ``shed`` while any of its takes is coming back."""
    if _reclaim.peer_pending_bytes(owner=shed) > 0:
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
    for shed, (n, _) in zip(sheds, _reclaim.peer_shed_figures(sheds)):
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
    (pending, landed), = _reclaim.peer_shed_figures([shed])
    return float(pending + landed)


def _took_peer_bytes(shed) -> bool:
    """Whether ``shed`` took any peer bytes."""
    return shed.weights > 0 or _reclaim.peer_pending_bytes(owner=shed) > 0


def _evict_peer_first(want: float, local: float, shed) -> tuple:
    """Take up to ``want`` bytes of peer bytes for ``shed``, then the
    fraction of the ``local`` registered bytes that sheds the rest. A
    segment in teardown counts as freed."""
    freed, pending = _reclaim.evict_peer_bytes(math.ceil(want), shed)
    _reclaim._record_eviction("peer_snapshots", freed)
    _reclaim._record_eviction("peer_segments", pending)
    took = float(freed + pending)
    rest = want - took
    if rest <= 0 or local <= 0:
        return took, 0.0
    return took, min(1.0, rest / local)


def _wired_limit_raised() -> bool:
    from gmlx.memory.limits import wired_limit_raised

    return wired_limit_raised()


def _shed_pending_wired() -> int:
    """:func:`_shed_pending` as the kernel's memory not wired counts it:
    those bytes while MLX's wired limit is raised, where they read as
    wired until back; 0 at limit 0, where they read as unwired already
    (``_reclaim.landed_wired``)."""
    back = _shed_pending()
    return back if back and _wired_limit_raised() else 0


def _evict_registered(fraction: float | None = None, *,
                      want: float | None = None, shed=None) -> float:
    """Shed the registered caches, after asking for the drop of the tables
    models hold in memory. The headroom counted those as room already, so
    the caches give what the caller needs, as on main. The need is
    ``want`` bytes, or ``fraction`` of the registered and peer reclaimable
    bytes. Peer bytes go first, booked to ``shed`` (a fresh
    ``_reclaim.Shed`` when None), and the caches shed the rest; a
    full fraction takes all of both. Returns the bytes freed."""
    from gmlx.stream.table_hold import reclaim_held_tables, reclaimable_bytes

    # Asked without a wait: the worker's running rows go on, and the
    # tables leave at their holder's next step boundary.
    held = reclaimable_bytes()
    if held:
        dropped_tbl = reclaim_held_tables(held, wait=False)
        if dropped_tbl:
            _reclaim._record_eviction("table_hold", dropped_tbl)
    freed = 0.0
    peer = _reclaim.peer_reclaimable_bytes()
    if peer > 0:
        local = _registered_bytes()
        if shed is None:
            shed = _reclaim.Shed()
        if want is None and fraction >= 1.0:
            got, pending = _reclaim.evict_peer_bytes(peer, shed)
            _reclaim._record_eviction("peer_snapshots", got)
            _reclaim._record_eviction("peer_segments", pending)
            freed = float(got + pending)
        else:
            need = want if want is not None else fraction * (local + peer)
            freed, fraction = _evict_peer_first(need, local, shed)
        _book_shed(shed)
        if fraction <= 0.0:
            return freed
    elif want is not None:
        fraction = _bytes_fraction(want, _registered_bytes())
    with _reclaim._REG_LOCK:
        names = list(_reclaim._REG)
    for name in names:
        with _reclaim._REG_LOCK:
            entry = _reclaim._REG.get(name)
        if entry is None:
            continue
        _, evict_fn = entry
        try:
            took = float(evict_fn(fraction) or 0)
            freed += took
            if took > 0:
                _reclaim._record_eviction(name.split(":", 1)[0], took)
        except Exception:
            _log.warning("[governor] registered cache %r evict() failed; "
                         "dropping registrant", name, exc_info=True)
            _reclaim.unregister_cache(name)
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

    from gmlx.serve import tick_guard as tg

    tg_st = tg._state(gen)
    victim = tg._pick_victim(gen, tg_st, spare=tg.mid_close,
                             spare_uid=lambda uid: tg.speaks(gen, uid))
    if victim is None:
        return RetireOutcome.NONE
    st.shed_asked_from = st.tick_asked_from
    # The memory first: a table watched after it was in it.
    before = _mx().get_active_memory()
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
    from gmlx.serve import tick_guard as tg

    return bool(tg._live_decode_rows(gen))


def _fail_largest(gen, st: _GovState, why: str) -> bool:
    """Red: fail the largest decode row for good. False when there is
    none, or when the allocator refused its removal at every try and the
    row still decodes; nothing is booked then."""
    from gmlx.stream.table_hold import watch_drops

    from gmlx.serve import tick_guard as tg

    tg_st = tg._state(gen)
    victim = tg._pick_victim(gen, tg_st)
    if victim is None:
        return False
    st.shed_asked_from = st.tick_asked_from
    # The memory first: a table watched after it was in it.
    before = _mx().get_active_memory()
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
            _mx().reset_peak_memory()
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
        peak = max(float(_mx().get_peak_memory()), _PEAK_HIGH)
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
        _reclaim.clear_if_dirty()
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
    from gmlx.serve import tick_guard as tg

    tg_st = tg._state(gen)
    tg._drop_prompt_batch(gen, RuntimeError(why))
    for uid in uids:
        tg._fail_row_permanently(gen, tg_st, uid, why, remove=False)
    _STATS["red_failures"] += len(uids) or 1
    _STATS["last_action"] = f"red fail prefill uids={uids}"
    return bool(uids)


def _governor_tick(gen) -> None:
    from gmlx.memory.ceiling import margin as _cap_margin

    drop_gone_throttles()
    st = _state(gen)
    st.tick_no += 1
    margin = _cap_margin()
    ky = _env_f("GMLX_GOV_KY", 16.0)
    dy = int(_env_f("GMLX_GOV_DY", 8))
    ko = _env_f("GMLX_GOV_KO", 4.0)
    min_dwell = _env_f("GMLX_GOV_MIN_DWELL_S", 2.0)

    _reclaim._maybe_register_apc(gen)
    _reclaim._maybe_register_arena(gen)
    _reclaim._maybe_register_snaps()
    _read_outside_wired()
    _clear_landed()
    back = _shed_pending()
    seen_land = _reclaim.peer_landings()
    head, ws = _headroom_and_ws(margin)
    if _reclaim.peer_landings() != seen_land:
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

    # Walk full rates/live figures only when the batch membership changes,
    # keeping steady-state decode ticks free of repeated update_kv_rates walks.
    walk_changed_batch(gen)
    rows_now = batch_rows(gen)
    _sample_registered(st)
    rate, oneshot = _demand_bytes(gen, st)
    # observation clamp: claimed rate may exceed measured growth by at
    # most 8x, so a wrong demand model can throttle but cannot shed
    # until real allocations corroborate it
    active = float(_mx().get_active_memory())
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
        recovered = (st.shed_measure_from - float(_mx().get_active_memory())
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
    seen_kland = _reclaim.peer_landings()
    unw = _kernel_sample(gen, st, floor)
    if floor > 0 and _reclaim.peer_landings() != seen_kland:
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
                cache_before = float(_mx().get_cache_memory())
            except Exception:
                cache_before = 0.0
            _clear_cache()
            try:
                cache_after = float(_mx().get_cache_memory())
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
                    head_macos, ws_macos = _wait_for_macos_room(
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
            before = _mx().get_active_memory()
            st.shed_watch = watch_drops()
            shed = _reclaim.Shed()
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
                st.rung_peak = max(float(_mx().get_peak_memory()), _PEAK_HIGH)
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
    
    

    armed_floor, floor_note = _kernel.arm_kernel_floor()
    _STATS["kernel_floor"] = floor_note
    _STATS["kernel_floor_bytes"] = int(armed_floor)
    global _ARMED_FLOOR
    _ARMED_FLOOR = armed_floor
    try:
        margin = _ceiling.margin()
        ws = _ceiling.working_set_bytes()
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


# =============================================================================
# Section 2: Idle buffer release (moved from gmlx/serve/idle_release.py)
# =============================================================================

_IDLE_INSTALLED_FLAG = "_kq_idle_release"
_IDLE_CHECK_S = 1.0
_IDLE_MIN_BYTES = 64 << 20
_idle_last_check = 0.0


def keep_buffers() -> bool:
    from gmlx.envflags import env_bool

    return env_bool("GMLX_SPEC_KEEP_BUFFERS", False)


def _idle_pressure_level() -> int:
    from gmlx.stream.decode_feeder import _pressure_level as level

    return level()


def _idle_unwired():
    # Cleared first when a take of peer bytes landed since the last clear.
    _reclaim.clear_if_dirty()
    return _kernel.unwired_bytes()


def _idle_floor() -> float:
    return _kernel_floor_bytes()


def idle_release(why: str) -> int:
    """Clear MLX's cache; the bytes it held."""
    import mlx.core as mx
    from gmlx.gen import deferred_clear

    held = int(mx.get_cache_memory())
    # Clear pending before mx.clear_cache() so a concurrent worker arming a
    # new deferred clear after the cache flush is not wiped out.
    deferred_clear.settled()
    _ceiling.note_own_before_clear()
    mx.clear_cache()
    _log.info(
        "[idle-release] %s: released %.2f GB of kept buffers",
        why,
        held / 1e9,
    )
    return held


def before_load_gate() -> int:
    """A model load is measured with kept or deferred buffers given back,
    as it is with the lever off. The bytes released."""
    import mlx.core as mx
    from gmlx.gen import deferred_clear

    if deferred_clear.pending():
        return idle_release("model load")
    if not keep_buffers() or int(mx.get_cache_memory()) < _IDLE_MIN_BYTES:
        return 0
    return idle_release("model load")


def idle_check(now: float | None = None) -> int:
    """One check from the idle engine loop: release deferred prompt clears
    immediately, or kept buffers when the kernel reports memory pressure
    or little memory not wired. The bytes released."""
    global _idle_last_check
    from gmlx.gen import deferred_clear

    if deferred_clear.pending():
        return idle_release("idle deferred clear")
    if not keep_buffers():
        return 0
    now = time.monotonic() if now is None else now
    if now - _idle_last_check < _IDLE_CHECK_S:
        return 0
    _idle_last_check = now
    import mlx.core as mx

    if int(mx.get_cache_memory()) < _IDLE_MIN_BYTES:
        return 0
    level = _idle_pressure_level()
    if level > 1:
        return idle_release(f"memory pressure level {level}")
    unwired, floor = _idle_unwired(), _idle_floor()
    if unwired is not None and floor > 0 and unwired < 2 * floor:
        return idle_release(
            f"memory not wired {unwired / 1e9:.2f} GB under "
            f"{2 * floor / 1e9:.2f} GB"
        )
    return 0


def install_idle_release() -> None:
    """Wrap the engine loop's request wait: an idle pass (no active row,
    nothing queued) runs ``idle_check`` and the residency keep-alive's
    tick, and any other pass marks the engine active for it. Idempotent."""
    from gmlx._vendor.mlx_vlm.server import generation as _generation
    from gmlx.serve import residency_keepalive

    cls = _generation.ResponseGenerator
    original = cls._collect_pending_requests
    if wrapped_with(original, _IDLE_INSTALLED_FLAG):
        return

    def _collect_pending_requests(self, *, active: bool, **kwargs):
        pending, should_stop = original(self, active=active, **kwargs)
        if active or pending:
            residency_keepalive.note_active()
        elif not should_stop:
            try:
                idle_check()
            except Exception:
                _log.warning("[idle-release] check failed", exc_info=True)
            try:
                residency_keepalive.idle_tick()
            except Exception:
                _log.warning(
                    "[residency] keep-alive tick failed", exc_info=True
                )
        return pending, should_stop

    _collect_pending_requests.__dict__[_IDLE_INSTALLED_FLAG] = True
    _collect_pending_requests.__wrapped__ = original  # type: ignore[attr-defined]
    cls._collect_pending_requests = _collect_pending_requests


# =============================================================================
# Section 3: Admission projections & growth reserve (moved from serve/memory.py)
# =============================================================================

#
# Byte arithmetic for the admission gate (admit_gate): how much would
# admitting the candidate rows commit, against the measured free headroom.
# The KV term is measured, never derived: per cache kind, bytes per row
# token from a walk of the live decode batch's allocations, folded into an
# exponentially weighted mean on the generator. It self-corrects as
# kv_bits, pooling, or quantized storage change underneath.
#
# The projection is the padded form: every row is priced at the batch's
# maximum row length rounded up to the allocation block, or to the point
# of the capacity grid for caches that grow on it, because batched caches
# allocate rows to a shared padded length and under-projection is the
# direction that fails to prevent an abort. Rotating-window kinds are
# capped at their window so deep prompts do not price linear growth a ring
# will never hold.

_KV_EWM_ALPHA = 0.3
_STEP_BLOCK = 256
_MODEL_NOW_TOL = 1.5


def _round_block(n: float) -> int:
    return -(-int(n) // _STEP_BLOCK) * _STEP_BLOCK


def _reserve_env() -> float | None:
    env = os.environ.get("GMLX_ADMIT_RESERVE_GB", "")
    if env:
        try:
            return max(0.0, float(env)) * 1e9
        except ValueError:
            pass
    return None


def admit_reserve_bytes(ws_bytes: float, gen=None, *,
                        tight: bool | None = None) -> float:
    """Headroom held back beyond the projection.

    Explicit ``GMLX_ADMIT_RESERVE_GB`` always wins. At the default macOS
    wired limit, or when a raised limit leaves at least 32 GB of RAM
    outside, nothing is held back at load or split-offer time (``gen`` is
    None), and while running only the measured next-step room is kept. When
    a raised limit leaves less than 32 GB outside (``tight``), the legacy
    values stand: geometry-derived ``max(1e9, max_cache + shed_term)``
    once walked, or ``max(2e9, 0.05 * ws_bytes)`` before the first walk.
    Decimal GB (1e9) throughout; GiB consumers convert at the edge."""
    from gmlx.memory.ceiling import tight_raised_limit

    env = _reserve_env()
    if env is not None:
        return env
    if tight is None:
        tight = tight_raised_limit(ws_bytes)
    max_cache = getattr(gen, "_kq_admit_max_cache_bytes", 0.0) if gen \
        else 0.0
    step_bytes = float(getattr(gen, "_kq_step_growth_bytes", 0.0) or 0.0) \
        if gen else 0.0
    if max_cache > 0:
        live = getattr(gen, "_kq_admit_live_bytes", 0.0)
        rows = max(1, batch_rows(gen))
        n_caches = max(1, getattr(gen, "_kq_admit_n_caches", 1))
        shed_term = live / (rows * n_caches)
        if tight:
            return max(1e9, max_cache + shed_term)
        return max(max_cache + shed_term, step_bytes)
    if not tight:
        return step_bytes if gen is not None else 0.0
    return max(2e9, 0.05 * ws_bytes)


def _priced_rate(kind: dict) -> float:
    """Bytes per row token a kind is priced at: per capacity token for a
    cache on the capacity grid, which is priced at the grid point, and per
    content token otherwise, the padded form."""
    if kind.get("grid"):
        return kind["rate"] * kind.get("fill", 1.0)
    return kind["rate"]


def _span(kind: dict, tokens: int) -> int:
    """Tokens of capacity a kind holds at ``tokens`` of context."""
    from gmlx.serve.mem_preflight import FixedRows, StepTokens

    window = kind.get("window")
    if isinstance(window, FixedRows):
        return int(window) if tokens > 0 else 0
    if isinstance(window, StepTokens):
        step = int(window)
        return -(-max(int(tokens), 1) // step) * step if tokens > 0 else 0
    if kind.get("grid"):
        from gmlx.cache.kv_append import grid_capacity

        cap = grid_capacity(max(int(tokens), 1), _STEP_BLOCK)
    else:
        cap = _round_block(tokens)
    return cap if window is None else min(cap, _round_block(window))


def join_reserve_bytes(gen, ws_bytes: float, joiners: int, prompt: int,
                       depth: int, width: int, scale: float = 1.0) -> float:
    """Bytes a join holds beyond the steady KV of the joined batch, which
    the projection prices on its own. At the join: the joiners' own caches
    at their prompt, which go only when the join returns, beside one live
    layer's old buffers. Later: one layer at the joined width and the
    final depth, whose old and new buffers a regrow or a finish holds
    together. The larger of the two, as the moments do not coincide.
    ``scale`` is the projection's rescale of the rates. Before a measured
    walk, and under GMLX_ADMIT_RESERVE_GB, as admit_reserve_bytes."""
    env = _reserve_env()
    if env is not None:
        return env
    layer_now = float(getattr(gen, "_kq_admit_max_cache_bytes", 0.0) or 0.0)
    rates = getattr(gen, "_kq_admit_kv_rates", None)
    if layer_now <= 0 or not rates:
        return admit_reserve_bytes(ws_bytes, gen)
    row = sum(_priced_rate(k) * _span(k, prompt) for k in rates.values())
    row += getattr(gen, "_kq_admit_spec_row_const", 0.0)
    held_join = joiners * row * scale + layer_now
    rate, window, fill, grid = getattr(gen, "_kq_admit_layer",
                                       (0.0, None, 1.0, False))
    one = {"rate": rate, "window": window, "fill": fill, "grid": grid}
    per_row = max(_priced_rate(one) * _span(one, depth),
                  getattr(gen, "_kq_admit_layer_state", 0.0))
    held_later = width * per_row * scale
    return max(1e9, held_join, held_later)


def priced_admit_reserve_bytes(costs, depth: int, rows: int) -> float:
    """``admit_reserve_bytes`` priced from the header before any walk: the
    same one-cache transient plus whole-shed term, for a batch of
    ``rows`` rows at ``depth`` tokens over the per-layer KV ``costs``
    (``mem_preflight.kv_layer_costs``). GMLX_ADMIT_RESERVE_GB overrides.
    Decimal GB (1e9)."""
    env = os.environ.get("GMLX_ADMIT_RESERVE_GB", "")
    if env:
        try:
            return max(0.0, float(env)) * 1e9
        except ValueError:
            pass
    from gmlx.serve.mem_preflight import span_tokens

    per_row = [bpt * span_tokens(w, depth) for w, bpt in costs or ()]
    if not per_row:
        return 1e9
    rows = max(1, int(rows))
    shed_term = sum(per_row) / len(per_row)
    return max(1e9, rows * max(per_row) + shed_term)


def _cache_arrays(c):
    """The arrays a cache holds, each once: the in-place append keeps a
    second handle on a cache's buffers (``_kv_own``)."""
    from gmlx.serve.memtrace import _arrays

    seen = set()
    for v in vars(c).values():
        for a in _arrays(v):
            if id(a) not in seen:
                seen.add(id(a))
                yield a


def _held_buffers(prompt_cache, buffer_id) -> dict:
    """The memory a batch's caches hold, by ``mlx_kquant.buffer_id``: the
    most bytes one cache array counts of each. An array not yet evaluated
    has no id and adds nothing."""
    from gmlx.serve.memtrace import _leaf_caches

    held: dict = {}
    for c in _leaf_caches(prompt_cache):
        for a in _cache_arrays(c):
            bid = buffer_id(a)
            if bid is not None:
                held[bid] = max(held.get(bid, 0), a.nbytes)
    return held


def spec_state_bytes(gen):
    """Speculative-batch resident bytes the cache walk cannot see:
    the parked batch attrs (hidden, shared KV snapshot, prompt tokens,
    first tokens) and the drafter's own head KV. Returns
    ``(depth_scaled, row_const)``: bytes that grow with context depth
    (the shared KV snapshot and the drafter cache) and bytes that are
    per-row constants. Both zero when the batch is not speculative.
    The snapshot bytes the cache walk already counts are left out
    (``_spec_state``)."""
    return _spec_state(gen)[:2]


def _spec_state(gen):
    """``spec_state_bytes`` and the shared KV snapshot bytes it leaves
    out, as ``(depth_scaled, row_const, shared_held)``.

    The shared KV snapshot views the KV cache of the last layer of each
    attention type until that cache moves to new memory, and the cache
    walk already counts that memory. A snapshot array whose memory a
    cache array holds, at no fewer bytes, goes to ``shared_held``; one
    that mlx-kquant cannot place (a release without ``buffer_id``, or an
    array not yet evaluated) counts in full."""
    from gmlx.serve.memtrace import _arrays, _leaf_caches

    batch = gen._generation_batch
    depth_scaled = 0.0
    row_const = 0.0
    shared_held = 0.0
    shared = list(_arrays(getattr(batch, "shared_kv_states", None), 3))
    if shared:
        import mlx_kquant as kq

        buffer_id = getattr(kq, "buffer_id", None)
        held: dict = {}
        if buffer_id is not None:
            held = _held_buffers(getattr(batch, "prompt_cache", None),
                                 buffer_id)
        for a in shared:
            if (held and buffer_id is not None
                    and held.get(buffer_id(a), 0) >= a.nbytes):
                shared_held += a.nbytes
            else:
                depth_scaled += a.nbytes
    for name in ("hidden", "prompt_tokens", "first_tokens"):
        row_const += sum(a.nbytes for a in _arrays(
            getattr(batch, name, None), 3))
    draft = getattr(gen, "draft_model", None)
    dcache = getattr(draft, "_cache", None)
    if dcache:
        for c in _leaf_caches(dcache):
            nbytes = sum(a.nbytes for a in _cache_arrays(c))
            win = getattr(c, "max_size", None)
            windowed = isinstance(win, int) and win > 0
            if not windowed and _cache_depth(c) > 0:
                depth_scaled += nbytes
            else:
                row_const += nbytes
    return depth_scaled, row_const, shared_held


def _cache_depth(c) -> int:
    """Token depth of a cache for the rate model: its integer ``offset``,
    else ``_offset`` for rotating batch caches (whose ``_idx`` is a ring
    write cursor that wraps to 1 on rotation), else the batch classes'
    integer ``_idx`` watermark (their ``offset`` is a per-row vector, and
    reading it would sync), else 0, which marks constant-size state."""
    off = getattr(c, "offset", None)
    if isinstance(off, int):
        return off
    boff = getattr(c, "_offset", None)
    if isinstance(boff, int):
        return boff
    idx = getattr(c, "_idx", None)
    return idx if isinstance(idx, int) else 0


def _fold_window(kind: dict, c) -> None:
    window = getattr(c, "max_size", None)
    if isinstance(window, int) and window > 0:
        kind["window"] = (window if kind["window"] is None
                          else min(kind["window"], window))


def _held_rows(batch) -> tuple:
    """The rows the batch's cache holds, from its metadata: the leading
    dims of the arrays of the first cache that holds any, or the row count
    of a cache that holds one cache per row (``holds_row_caches``). A
    speculative batch's uids move at a finish or an injection, and its
    cache rows at the end of the round after."""
    from gmlx.serve.memtrace import _arrays

    for entry in getattr(batch, "prompt_cache", None) or ():
        for c in getattr(entry, "caches", None) or (entry,):
            if getattr(c, "holds_row_caches", False):
                return (len(c.rows),)
            dims = tuple(int(a.shape[0])
                         for v in (getattr(c, "__dict__", None) or {}).values()
                         for a in _arrays(v) if a.ndim)
            if dims:
                return dims
    return ()


def _walk_key(gen) -> tuple:
    """The rows a walk measures: the active row count, the batch's uids,
    so a leave and a join in the same step change it too, and the rows
    its cache holds, which a speculative batch sheds and merges a round
    after its uids move."""
    batch = getattr(gen, "_generation_batch", None)
    return (batch_rows(gen), tuple(getattr(batch, "uids", None) or ()),
            _held_rows(batch))


def update_kv_rates(gen, fold: bool = True) -> None:
    """Fold a fresh per-kind KV bytes-per-row-token measurement of the live
    decode batch into the generator's running estimate (``_kq_admit_``
    attrs, the same convention the gate's defer state uses). Speculative
    state is folded in the same pass: depth-scaled spec bytes (shared KV
    snapshot, drafter head KV) become a synthetic per-kind rate so the
    projection prices their growth, and per-row constants land in
    ``_kq_admit_spec_row_const``. The rate prices the shared KV snapshot
    in full, since a join or a leave copies it out of the cache it views,
    while the live bytes leave out the part the cache walk already counts
    (``_kq_admit_spec_shared``). Offset-less caches (recurrent and conv
    state) are constant-size: they join the per-row constant, never the
    rate map. A cache that owns its accounting (``admit_bytes``, the kvarn
    classes) supplies its record rate, depth and per-row bytes directly,
    because its arrays' time axis is not its token count. With no row
    decoding, the live bytes and depth go to 0: the batch they measured
    has finished. ``_kq_admit_walk_key`` records the rows the call saw,
    so the governor walks again after a join or a leave
    (``walk_changed_batch``). With ``fold`` False the walk refreshes the
    live figures and leaves the rate estimate as it was."""
    batch = gen._generation_batch
    rows = batch_rows(gen)
    pc = getattr(batch, "prompt_cache", None)
    gen._kq_admit_walk_key = _walk_key(gen)
    if rows <= 0:
        gen._kq_admit_live_bytes = 0.0
        gen._kq_admit_live_depth = 0
        gen._kq_admit_spec_shared = 0.0
        return
    if not pc:
        return
    from gmlx.serve.memtrace import _leaf_caches

    fresh: dict = {}
    live_bytes = 0.0
    live_depth = 0
    state_row_bytes = 0.0
    max_cache_bytes = 0.0
    n_caches = 0
    # The largest single layer, per row token, and the largest constant
    # state per row: the layer a regrow or a finish holds twice.
    layer = (0.0, None, 1.0, False)
    layer_state = 0.0
    for c in _leaf_caches(pc):
        if getattr(c, "cluster_remote", False):
            # Remote layers hold their KV on the follower (local nbytes == 0),
            # but their token depth still sets the batch padding depth when
            # local layers are state-only (ArraysCache).
            rsize: Any = getattr(c, "size", None)
            if callable(rsize):
                try:
                    raw_rd: Any = rsize()
                    rd = int(raw_rd)
                except Exception:
                    rd = 0
                if rd > 0:
                    live_depth = max(live_depth, rd)
            continue
        acct: Any = getattr(c, "admit_bytes", None)
        if callable(acct):
            acct_res: Any = acct()
            per_token, depth, row_bytes = acct_res
            nbytes = per_token * depth + row_bytes
            if not nbytes:
                continue
            live_bytes += nbytes
            max_cache_bytes = max(max_cache_bytes, float(nbytes))
            n_caches += 1
            state_row_bytes += row_bytes
            layer_state = max(layer_state, row_bytes / rows)
            if depth > 0 and per_token > 0:
                live_depth = max(live_depth, depth)
                kind = fresh.setdefault(type(c).__name__,
                                        {"rate": 0.0, "window": None})
                kind["rate"] += per_token / rows
                _fold_window(kind, c)
                if per_token / rows > layer[0]:
                    layer = (per_token / rows, kind["window"], 1.0, False)
            continue
        nbytes = 0
        alen = 0
        for a in _cache_arrays(c):
            nbytes += a.nbytes
            if a.ndim >= 3:
                alen = max(alen, int(a.shape[-2]))
        if not nbytes:
            continue
        live_bytes += nbytes
        max_cache_bytes = max(max_cache_bytes, float(nbytes))
        n_caches += 1
        off = _cache_depth(c)
        if off <= 0:
            # No token offset means constant-size state, not KV: charge
            # per row, never per token. A bytes/state_dim rate would
            # scale constant state with depth.
            state_row_bytes += nbytes
            layer_state = max(layer_state, nbytes / rows)
            continue
        live_depth = max(live_depth, off)
        tokens = min(off, alen) if alen else off
        kind = fresh.setdefault(type(c).__name__,
                                {"rate": 0.0, "window": None})
        kind["rate"] += nbytes / tokens / rows
        _fold_window(kind, c)
        # Content tokens over capacity tokens, so a cache on the grid is
        # priced per token of capacity at the grid point.
        fill = tokens / alen if alen else 1.0
        kind["fill"] = min(kind.get("fill", 1.0), fill)
        kind["grid"] = bool(getattr(c, "_kv_grid", False))
        if nbytes / tokens / rows > layer[0]:
            layer = (nbytes / tokens / rows, kind["window"], fill,
                     kind["grid"])
    if not fresh and not state_row_bytes:
        if live_depth > 0:
            gen._kq_admit_live_depth = live_depth
        return
    spec_depth_bytes, spec_row_const, spec_shared = _spec_state(gen)
    if (spec_depth_bytes or spec_shared) and live_depth > 0:
        fresh["_spec_state"] = {
            "rate": (spec_depth_bytes + spec_shared) / live_depth / rows,
            "window": None}
    live_bytes += spec_depth_bytes + spec_row_const
    gen._kq_admit_spec_shared = spec_shared
    if fold:
        if fresh:
            prev = getattr(gen, "_kq_admit_kv_rates", None) or {}
            merged = {}
            for name, k in fresh.items():
                old = prev.get(name)
                rate = (k["rate"] if old is None else
                        (1 - _KV_EWM_ALPHA) * old["rate"]
                        + _KV_EWM_ALPHA * k["rate"])
                merged[name] = {"rate": rate, "window": k["window"]}
                for key in ("fill", "grid"):
                    if key in k:
                        merged[name][key] = k[key]
            gen._kq_admit_kv_rates = merged
            gen._kq_admit_state_only = False
            model = getattr(gen, "model", None)
            if model is not None:
                try:
                    model._kq_admit_kv_rates = dict(merged)
                except Exception:  # noqa: S110 - model may reject dynamic attrs
                    pass
        elif state_row_bytes > 0:
            gen._kq_admit_kv_rates = {}
            gen._kq_admit_state_only = True
            model = getattr(gen, "model", None)
            if model is not None:
                try:
                    model._kq_admit_kv_rates = {}
                except Exception:  # noqa: S110 - model may reject dynamic attrs
                    pass
    gen._kq_admit_live_bytes = live_bytes
    gen._kq_admit_live_depth = live_depth
    row_const = spec_row_const + state_row_bytes
    gen._kq_admit_spec_row_const = row_const / rows if row_const else 0.0
    gen._kq_admit_max_cache_bytes = max_cache_bytes
    gen._kq_admit_n_caches = n_caches
    gen._kq_admit_layer = layer
    gen._kq_admit_layer_state = layer_state


def live_cache_bytes(gen) -> float:
    """Live cache bytes held by this generator's active decode batch, read
    from array metadata and ``admit_bytes`` only (no sync, no rate fold)."""
    batch = getattr(gen, "_generation_batch", None)
    pc = getattr(batch, "prompt_cache", None) if batch is not None else None
    if not pc:
        return float(getattr(gen, "_kq_admit_live_bytes", 0.0) or 0.0)
    from gmlx.serve.memtrace import _leaf_caches

    total = 0.0
    for c in _leaf_caches(pc):
        if getattr(c, "cluster_remote", False):
            continue
        acct: Any = getattr(c, "admit_bytes", None)
        if callable(acct):
            acct_res: Any = acct()
            per_token, depth, row_bytes = acct_res
            total += float(per_token * depth + row_bytes)
            continue
        for a in _cache_arrays(c):
            total += float(a.nbytes)
    return total


def walk_changed_batch(gen) -> None:
    """Walk the batch for its live figures when its rows are not the ones
    the last walk saw: a join or a leave since then, in the batch or in
    its cache, a join at an idle server among them. The gate walks only
    while a request waits, and the governor's shed and reserve read these
    figures between its walks. The rate estimate still folds only at the
    gate's walks, so the projection prices as it did. Reads array
    metadata and integer depths, never a value."""
    if _walk_key(gen) != getattr(gen, "_kq_admit_walk_key", (0, (), ())):
        update_kv_rates(gen, fold=False)


def project_admission(gen, candidates):
    """Projected bytes committing ``candidates`` on top of the live batch,
    against measured headroom.

    Returns ``(projected, headroom, parts)`` for this Mac, with parts a
    human-readable breakdown, as a :class:`Projection` whose ``peer``
    holds the follower of a split model with the least room left; or None
    when there is no basis to project (no boot table and no measured
    batch, probe failure): the gate must admit then. A
    fresh model prices from the boot table's rates until the first batch
    is measured.
    ``candidates`` are pending-queue tuples (uid, prompt, max_tokens, ...).
    """
    from gmlx.memory.reclaim import bound as cluster_bound
    from gmlx.gen.prefill_decay import score_transient_bytes
    from gmlx.memory.ceiling import split_headroom_bytes
    from gmlx.memory.reclaim import split_of as cluster_split_of

    update_kv_rates(gen)
    rates = getattr(gen, "_kq_admit_kv_rates", None)
    state_only = bool(getattr(gen, "_kq_admit_state_only", False))
    if not rates and not state_only:
        from gmlx.serve.capacity import boot_kv_rates

        rates = boot_kv_rates(getattr(gen, "model", None))
    if not rates and not state_only:
        return None
    rates = rates or {}
    head = split_headroom_bytes()
    if head is None:
        return None
    cand_tokens = []
    prompts = []
    for s in candidates:
        try:
            prompt_toks = len(s[1])
        except TypeError:
            prompt_toks = 0
        max_toks = s[2] if isinstance(s[2], int) else 0
        prompts.append(prompt_toks)
        cand_tokens.append(prompt_toks + max_toks)
    if not cand_tokens:
        return None
    rows = batch_rows(gen)
    # With no row decoding there is no live KV to subtract and no batch
    # depth to price at, whatever the last walk left.
    live_bytes = getattr(gen, "_kq_admit_live_bytes", 0.0) if rows else 0.0
    live_depth = getattr(gen, "_kq_admit_live_depth", 0) if rows else 0
    # The rates price the whole shared KV snapshot, and the join copies the
    # part that now views the cache into memory of its own.
    shared = getattr(gen, "_kq_admit_spec_shared", 0.0) if rows else 0.0
    width = rows + len(cand_tokens)
    tokens = max([live_depth] + cand_tokens)
    kv_total = 0.0
    for k in rates.values():
        kv_total += _priced_rate(k) * width * _span(k, tokens)
    kv_total += getattr(gen, "_kq_admit_spec_row_const", 0.0) * width
    # Self-consistency: the rate model evaluated at the live batch must
    # reproduce the measured bytes. A model that overstates the present
    # overstates the future by the same factor; rescale and say so.
    from gmlx.serve.mem_preflight import FixedRows, StepTokens

    model_now = getattr(gen, "_kq_admit_spec_row_const", 0.0) * rows
    for k in rates.values():
        w = k["window"]
        if isinstance(w, FixedRows):
            capped = int(w) if live_depth > 0 or rows > 0 else 0
        elif isinstance(w, StepTokens):
            step = int(w)
            capped = -(-live_depth // step) * step if live_depth > 0 else 0
        else:
            capped = live_depth if w is None else min(live_depth, _round_block(w))
        model_now += k["rate"] * rows * capped
    scale = 1.0
    measured = live_bytes + shared
    if measured > 0 and model_now > 0 and not (
            measured / _MODEL_NOW_TOL <= model_now
            <= _MODEL_NOW_TOL * measured):
        scale = measured / model_now
        kv_total *= scale
        _log.warning(
            "[admit] projection rescaled x%.3f: model %.1f GB vs measured"
            " %.1f GB", scale, model_now / 1e9, measured / 1e9)
    kv_new = max(0.0, kv_total - live_bytes)
    with cluster_bound(cluster_split_of(getattr(gen, "model", None))):
        transient = score_transient_bytes(
            gen.model, getattr(gen._generation_batch, "prompt_cache", None),
            max(cand_tokens), prefill_rows=len(cand_tokens),
            base_step=getattr(gen, "prefill_step_size", None))
    ws = _ceiling.working_set_bytes() or 0.0
    reserve = join_reserve_bytes(gen, ws, len(cand_tokens), max(prompts),
                                 tokens, width, scale)
    projected = kv_new + transient + reserve
    parts = (f"kv {kv_new / 1e9:.1f} + transient {transient / 1e9:.1f}"
             f" + reserve {reserve / 1e9:.1f}")
    # Stash for the governor's per-tick demand model: while a join is
    # pending (or its prompt batch is in flight) the declared next-tick
    # peak includes this projection, without re-walking anything. The
    # candidates' uids tie it to that join.
    gen._kq_admit_last_projection = (time.perf_counter(), projected,
                                     tuple(c[0] for c in candidates))
    head, peer = _reclaim.split_admission(getattr(gen, "model", None), kv_new,
                                 transient, head, width=width, tokens=tokens,
                                 live_rows=rows, live_depth=live_depth)
    out = Projection((projected, head, parts))
    if peer is not None:
        theirs, room, node, kv = peer
        peer_t = max(0.0, theirs - kv)
        out.peer = (theirs, room, f"kv {kv / 1e9:.1f} + transient"
                    f" {peer_t / 1e9:.1f} on {node}")
    return out


class Projection(tuple):
    """``(projected, headroom, parts)`` of a join on this Mac. ``peer`` is
    the same triple for the follower of a split model with the least room
    left, or None: a follower holds no reserve of this Mac's, so its parts
    are its share of the new KV and the transient."""

    peer: tuple[float, float, str] | None = None


def admission_slack_bytes(gen, n_candidates: int) -> float:
    """What an eviction for a join takes beyond the join's shortfall: one
    more block of KV for every row of the joined batch, at the rates the
    projection prices with. The rows decoding grow by less than that
    before the join lands."""
    from gmlx.serve.mem_preflight import FixedRows

    rates = getattr(gen, "_kq_admit_kv_rates", None)
    state_only = bool(getattr(gen, "_kq_admit_state_only", False))
    if not rates and not state_only:
        from gmlx.serve.capacity import boot_kv_rates

        rates = boot_kv_rates(getattr(gen, "model", None))
    width = batch_rows(gen) + n_candidates
    per_token = sum(
        k["rate"] for k in (rates or {}).values()
        if not isinstance(k.get("window"), FixedRows)
    )
    return per_token * width * _STEP_BLOCK



# =============================================================================
# Section 4: Load admission and boot gates (moved from serve/capacity.py)
# =============================================================================

class LoadDeferred(RuntimeError):
    """The load gate's retryable refusal: the weights would fit this box,
    but not next to what is resident and pinned or busy right now. A
    ``RuntimeError`` so every existing handler still sees a load failure;
    the chat pre-warm turns it into a typed 503 with ``Retry-After``.
    ``short_bytes`` is what the measured room was short by, where a
    measure refused."""

    short_bytes: float | None = None


class DrainDeferred(LoadDeferred):
    """A request's resolve on the event loop met its model draining for a
    load on another Mac it is split across. Its 503 takes the floor
    ``Retry-After``: the readiness read would hold the loop."""


# Bytes already let go of and not yet freed, which a measure reads as
# free: a number, or a callable the measure reads after its memory read.
Freeing = Any


def freeing_now(freeing: Any) -> float:
    """``freeing``, a number or a callable read now, as bytes. A measure
    reads it after it reads memory: bytes that free in between are no
    longer in it, so no byte reads as free twice."""
    v: Any = freeing() if callable(freeing) else freeing
    return max(0.0, float(v or 0.0))


def over_budget(weight_bytes: float) -> float | None:
    """The working budget ``weight_bytes`` exceed, which the load gate
    refuses outright whatever is resident, or None: they fit it, it
    cannot be read, or GMLX_OVERCOMMIT=1 skips the gate."""
    if _ceiling.overcommit() or weight_bytes <= 0:
        return None
    budget = _ceiling.working_budget_bytes()
    if budget is None or weight_bytes <= budget:
        return None
    return float(budget)


def preload_gate(weight_bytes: float, model_id: str, *,
                 streaming: bool = False, image: bool = False,
                 reserved_bytes: float = 0.0,
                 reserved_ram_bytes: float = 0.0,
                 ram_floor_bytes: float = 0.0,
                 quiet: bool = False,
                 freeing_bytes: Freeing = 0.0, ask: bool = False,
                 reclaim: bool = True) -> None:
    """The same headroom check a request takes, at model load and swap:
    a build whose weights cannot fit the measured free working set (the
    pool has already evicted what it may) refuses with numbers instead
    of aborting the box's biggest allocation. GMLX_OVERCOMMIT=1 skips.
    ``streaming`` names the bytes as the every-token weights: the routed
    experts are already discounted, so a smaller quant of the rest is
    the fix, not streaming. ``reserved_bytes`` is room a resident
    streamed model keeps under the ceiling but has not filled (its
    prefill ring, its KV room, and the host margins its ceiling leg
    charged); the measure reads it as free, the load may not take it.
    ``reserved_ram_bytes`` is the same model's room and host overhead in
    RAM and ``ram_floor_bytes`` the host floor its arena leaves free; the
    kernel gate holds both back from the memory not wired.
    ``image`` names the bytes as an image model's weights and the memory
    of one image at its default size. ``quiet`` defers without the log
    line, for a caller that asks whether a build fits. ``freeing_bytes``
    are bytes already let go of and not yet freed, which both measures
    read as free, after each memory read (``freeing_now``). ``ask``
    measures for a question before a load, which changes nothing: the
    kept buffers and the memory the residency keep-alive holds read as
    held, and the memory not wired is read once, with no wait for it to
    settle. ``reclaim`` False drops no table another model holds in
    memory: the load defers where it would drop one, and a question
    reads those tables as held."""
    if _ceiling.overcommit() or weight_bytes <= 0:
        return
    if image:
        what = "weights and one image at its default size"
        fix = ("set a smaller defaults.size or encoder_release: always, "
               "or pick a smaller quant of the DiT.")
    elif streaming:
        what = "every-token weights"
        fix = ("The routed experts already stream from disk; pick a quant "
               "with smaller every-token tensors (docs/streaming.md).")
    else:
        what = "weights"
        fix = "for MoE models --stream-experts serves the experts from disk."
    from gmlx.memory.ceiling import headroom_bytes

    from gmlx.serve.residency_keepalive import yield_for_load

    if not ask:
        # Buffers GMLX_SPEC_KEEP_BUFFERS holds read as used below; the
        # load is measured without them, as it is with the lever off.
        before_load_gate()
        # The memory the residency keep-alive holds wired reads as used
        # by the kernel gate; the load waits until it has lapsed.
        yield_for_load()
    engaged = _ceiling.cap_applies()
    budget = _ceiling.working_budget_bytes()
    ws = _ceiling.working_set_bytes()

    def measure():
        head = headroom_bytes()
        if head is not None:
            head += freeing_now(freeing_bytes)
        if (not engaged and head is not None and budget is not None
                and ws is not None):
            # headroom_bytes() is measured against Metal's full
            # recommended working set; a load is judged against the serve
            # ceiling (margin and kernel reserve, ceiling_bytes), the same
            # ceiling the boot table and request admission use. Judged
            # raw, the gate admitted an 86.7 GB load next to a pinned
            # 31.5 GB resident (118 GB on a 112 GB wire limit) and Metal
            # OOM'd in the mmap warm (2026-08-25). Under the wired cap,
            # the headroom is measured against the cap.
            head -= max(0.0, ws - budget)
        if head is not None and reserved_bytes > 0:
            head -= reserved_bytes
        return head

    from gmlx.stream.table_hold import (Held, await_dropping, dropping,
                                        reclaim_held_tables,
                                        reclaimable_bytes)

    head = measure()
    if head is not None and weight_bytes > head and dropping():
        # A table a reclaim asked for without waiting is still in memory
        # until its worker's next step: the load short of it waits, and a
        # question reads it as freed.
        if ask:
            head += dropping()
        else:
            await_dropping()
            head = measure()
    kept = (f" less the {reserved_bytes / _GB:.1f} GB ring and KV room a "
            "resident streamed model keeps"
            if reserved_bytes > 0 else "")
    # The refusal over_budget names, whatever is resident.
    if budget is not None and weight_bytes > budget:
        lower = (", or RAM less the reserve and the memory wired outside "
                 "the server when lower" if engaged else "")
        m = _ceiling.margin(ws)
        limit_desc = (f"working set x {1 - m:.2f}{lower}" if m > 0
                      else f"working set{lower}")
        raise RuntimeError(
            f"model does not fit: {model_id} {what} "
            f"{weight_bytes / _GB:.1f} GB exceed this box's working "
            f"budget {budget / _GB:.1f} GB ({limit_desc}). GMLX_OVERCOMMIT=1 "
            f"overrides; {fix}")
    if head is not None and weight_bytes > head:
        _defer(
            f"model load deferred: {model_id} {what} "
            f"{weight_bytes / _GB:.1f} GB exceed the measured free "
            f"working set {head / _GB:.1f} GB{kept} (resident models are "
            f"pinned or busy). Retry when a slot frees, or "
            f"GMLX_OVERCOMMIT=1 overrides.", quiet=quiet,
            short=weight_bytes - head)
    if ask:
        if not reclaim and head is not None:
            # The headroom counts the held tables as room, which a load
            # that drops none never gets: the question reads them as
            # held, as that load's check below does.
            held = reclaimable_bytes()
            if held and weight_bytes > head - held:
                _defer(f"model load deferred: {model_id} {what} "
                       f"{weight_bytes / _GB:.1f} GB need room a lookup "
                       "table another model holds in memory takes.",
                       quiet=quiet, short=weight_bytes - (head - held))
        # A question takes nothing and waits for nothing: the tables a
        # reclaim would drop, and those it asked for, read as freed, as
        # the load drops them before it judges the memory not wired.
        _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                     ram_floor_bytes, streaming=streaming, quiet=quiet,
                     freeing_bytes=lambda: (freeing_now(freeing_bytes)
                                            + (reclaimable_bytes()
                                               if reclaim else 0)
                                            + dropping()),
                     settle=False)
        return
    # The headroom counts the tables held in memory as room: the load
    # takes it only once they are dropped. One that left since the read
    # is freed room.
    tables = Held()
    held = tables.nbytes
    if held and head is not None and weight_bytes > head - held:
        want = int(weight_bytes - (head - held))
        if reclaim and tables.freed() < want:
            reclaim_held_tables(want - tables.freed())
        if tables.freed() < want:
            _defer(f"model load deferred: {model_id} {what} "
                   f"{weight_bytes / _GB:.1f} GB wait for a lookup table "
                   "another model holds in memory to be dropped. Retry "
                   "shortly.", quiet=quiet)
    if Held(early=True).nbytes or dropping(early=True):
        # Beside tables a load that cannot hold them reads from the file
        # (``table_hold.hold``, early), the memory is judged first as it
        # is now: a load they leave short has them dropped before any
        # wait for memory to settle, and is judged as beside such a load.
        try:
            _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                         ram_floor_bytes, streaming=streaming, quiet=True,
                         freeing_bytes=freeing_bytes, settle=False)
            return
        except LoadDeferred:
            if reclaim:
                reclaim_held_tables(reclaimable_bytes(early=True),
                                    early=True)
            await_dropping(early=True)
    tables = Held()
    try:
        _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                     ram_floor_bytes, streaming=streaming,
                     quiet=quiet or (reclaim and bool(tables.nbytes)),
                     freeing_bytes=freeing_bytes)
    except LoadDeferred:
        # The memory not wired holds the tables: drop them, and judge
        # again.
        if not ((reclaim and reclaim_held_tables(reclaimable_bytes()))
                or tables.freed()):
            raise
        _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                     ram_floor_bytes, streaming=streaming, quiet=quiet,
                     freeing_bytes=freeing_bytes)


_DEFER_WARN_S = 10.0
_defer_warned_at = 0.0


def _defer(msg: str, *, quiet: bool = False,
           short: float | None = None) -> NoReturn:
    """Log and raise a LoadDeferred. The 503 body reaches only the client,
    so without this line a refusing gate leaves no server-side trace at
    all (2026-08-26: two bench arms deferred for their whole 240 s startup
    window with an empty log). Rate-limited so a client retry loop cannot
    flood. ``quiet`` raises without the line; ``short`` is the measured
    room's shortfall (``LoadDeferred.short_bytes``)."""
    err = LoadDeferred(msg)
    err.short_bytes = short
    if not quiet:
        say_deferred(err)
    raise err


def say_deferred(err: LoadDeferred) -> None:
    """The line of a deferral raised quiet, for a caller that logs only
    the last of several reads; rate limited with every other."""
    global _defer_warned_at
    import time

    now = time.monotonic()
    if now - _defer_warned_at >= _DEFER_WARN_S:
        _defer_warned_at = now
        _log.warning("[capacity] %s", err)


_SETTLE_S = 3.0          # how long a short load waits for memory on its way
_SETTLE_STEP_S = 0.25
_SETTLE_RISE = 256 * 1024 * 1024   # a sample must gain this much to count as rising


def _settle_unwired(sample, free, need: float):
    """Re-sample the memory not wired while it is still rising, for at
    most ``_SETTLE_S``. The kernel unwires a torn-down model's pages
    asynchronously: a request that arrives right after an unload (a
    reload, or the switch that caused the eviction) would otherwise read
    the pre-release number and be deferred for memory that lands a moment
    later (2026-08-25: a 104 GB reload deferred straight after its own
    unload). Two consecutive samples that do not rise, or ``need``
    reached, end the wait; the caller re-judges the returned reading."""
    import time

    deadline = time.monotonic() + _SETTLE_S
    flat = 0
    while free is not None and free < need and time.monotonic() < deadline:
        time.sleep(_SETTLE_STEP_S)
        new = sample()
        if new is None:
            return free
        if new < free + _SETTLE_RISE:
            flat += 1
            if flat >= 2:
                return max(free, new)
        else:
            flat = 0
        free = max(free, new)
    return free


def _kernel_gate(weight_bytes: float, model_id: str,
                 reserved_bytes: float = 0.0,
                 floor_bytes: float = 0.0, *,
                 streaming: bool = False, quiet: bool = False,
                 freeing_bytes: Freeing = 0.0, settle: bool = True) -> None:
    """The kernel's side of the same question: MLX accounting cannot see
    other processes' pages (2026-08-25: another process's wired memory
    let an 81 GB load through and Metal OOM'd). The weights wire once
    they run, so a load that would leave less than the governor's kernel
    floor unwired is deferred, not started. Reads the armed floor (0
    without a governor: CLI paths, tests) and the memory not wired
    (``kernel_vm.unwired_bytes``): other apps' memory counts, since the
    kernel compresses or swaps it, and so do the model's own cached
    pages, once. ``reserved_bytes`` is the RAM a resident streamed model
    keeps (``preload_gate``), held back too, and ``floor_bytes`` the host
    floor its arena leaves free. Both floors are free RAM kept for the
    system, so the larger one applies. ``streaming`` marks a load whose
    every-token weights are mlocked. ``freeing_bytes`` read as unwired,
    after each sample. Each sample clears MLX's cache first when a take of
    peer bytes landed since the last clear, cap or not: while a generation
    holds MLX's wired limit raised, the cache reads as wired
    (``gmlx.cluster.memory.clear_if_dirty``). ``settle`` False judges the
    memory once, without waiting for it to rise (``_settle_unwired``)."""
    try:
        from gmlx.memory import reclaim as cluster_memory


        floor = max(float(armed_kernel_floor_bytes() or 0.0),
                    float(floor_bytes))
        if floor <= 0 and reserved_bytes <= 0:
            return
        def sample():
            cluster_memory.clear_if_dirty()
            v = _kernel.unwired_bytes()
            return None if v is None else v + freeing_now(freeing_bytes)
        free = sample()
    except Exception:
        return
    need = float(weight_bytes)
    hold = floor + max(0.0, float(reserved_bytes))
    if need <= 0 or free is None or need <= free - hold:
        return
    if settle:
        free = _settle_unwired(sample, free, need + hold)
    if free is None or need <= free - hold:
        return
    kept = (f" and the {reserved_bytes / _GB:.1f} GB of KV room, ring and "
            "host overhead a resident streamed model keeps"
            if reserved_bytes > 0 else "")
    what = "every-token weights" if streaming else "weights"
    _defer(
        f"model load deferred: {model_id} {what} {weight_bytes / _GB:.1f} GB "
        f"exceed the {free / _GB:.1f} GB of memory not wired less the "
        f"{floor / _GB:.1f} GB floor{kept} (other processes hold the rest "
        f"wired). Retry when memory frees, or GMLX_OVERCOMMIT=1 "
        f"overrides.", quiet=quiet, short=need - (free - hold))




def check_boot_table_fit(t: dict, model_id: str) -> None:
    """Refuse a boot capacity table whose width-1 context is <= 0 unless overcommit."""
    if t.get("overcommit"):
        return
    if t["max_ctx"].get(1, 0) <= 0:
        raise RuntimeError(
            f"model cannot fit at width 1: {model_id} weights "
            f"{t['weight_bytes'] / _GB:.1f} GB + reserve "
            f"{t['reserve_bytes'] / _GB:.1f} GB leave no context inside "
            f"the {t['budget_bytes'] / _GB:.1f} GB working budget "
            f"(working set {t['working_set_bytes'] / _GB:.1f} GB, margin "
            f"{t['margin']:.2f}). GMLX_OVERCOMMIT=1 overrides; for MoE "
            f"models --stream-experts serves the experts from disk."
        )


# =============================================================================
# Section 5: Request preflight refusal hooks (moved from serve/mem_preflight.py)
# =============================================================================


_PREFLIGHT_INSTALLED_FLAG = "_kq_gguf_mem_preflight"


def _mp_prompt_kv_bytes(costs, tokens: int) -> float:
    from gmlx.serve import mem_preflight as _mp

    return _mp.prompt_kv_bytes(costs, tokens)


def _mp_policy_costs(rg, model):
    from gmlx.serve import mem_preflight as _mp

    return _mp._policy_costs(rg, model)


def _mp_preflight_error_cls():
    from gmlx.serve import mem_preflight as _mp

    return _mp._preflight_error_cls()


def _mp_stack_geometry(model, stack):
    from gmlx.serve import mem_preflight as _mp

    return _mp.stack_geometry(model, stack)


def _mp_kv_layer_costs(model, bpe, *, geometry=None):
    from gmlx.serve import mem_preflight as _mp

    return _mp.kv_layer_costs(model, bpe, geometry=geometry)

def available_drained_bytes():
    """Governed ceiling minus zero-copy weights, minus a streaming model's
    decode arena: all the room a lone request could hold with the batch
    drained (no admission reserve subtracted). None when the device cannot
    be read."""
    from gmlx.memory.reclaim import idle_segment_owner_keys
    from gmlx.memory.ceiling import untracked_weight_bytes_excluding
    from gmlx.stream.installs import live_arena_bytes
    from gmlx.memory.ceiling import cap_applies, ceiling_bytes, wired_cap_bytes, working_set_bytes

    untracked = untracked_weight_bytes_excluding(idle_segment_owner_keys())
    if cap_applies():
        cap = wired_cap_bytes()
        if cap is None:
            return None
        return cap - untracked - live_arena_bytes()
    ws = working_set_bytes()
    if ws is None:
        return None
    return ceiling_bytes(ws) - untracked - live_arena_bytes()


def _measured_kv_bytes(rg, prompt_tokens: int) -> float | None:
    """KV bytes predicted from this model's measured per-cache rates, or
    None when no batch walk has measured rates yet."""
    model = getattr(rg, "model", None)
    rates = getattr(model, "_kq_admit_kv_rates", None) if model is not None else None
    if not rates:
        return None
    try:
        return float(sum(_priced_rate(k) * _span(k, prompt_tokens)
                         for k in rates.values()))
    except Exception:
        return None


def _need_bytes(model, costs, prompt_tokens: int, gen_tokens: int = 0,
                *, rg=None):
    """Prompt KV bytes alone for up-front refusal: the lower of the
    computed cost and what this model has measured (when available). No
    prefill estimate or output budget is added up front."""
    del model, gen_tokens
    kv = _mp_prompt_kv_bytes(costs, prompt_tokens)
    measured = _measured_kv_bytes(rg, prompt_tokens) if rg is not None else None
    if measured is not None and measured > 0:
        return min(kv, measured)
    return kv


def _audio_cost(model, audio) -> tuple[int, int] | None:
    """``(audio tokens, encoder bytes)`` of ``audio`` from the model's
    ``audio_preflight`` hook, ``(0, 0)`` without audio, None for audio a
    model without the hook takes (the check skips it)."""
    if not audio:
        return 0, 0
    hook: Any = getattr(
        model, "audio_preflight", None)
    # Clips the route has not decoded yet (the route that decodes them
    # runs the check itself).
    import numpy as np
    if not callable(hook) or not all(isinstance(c, np.ndarray) for c in audio):
        return None
    out: Any = hook(audio)
    return out


def _token_ids(prompt) -> list | None:
    """``prompt`` when it is a list of token ids, else None."""
    if isinstance(prompt, list) and all(
            isinstance(t, int) and not isinstance(t, bool) for t in prompt):
        return prompt
    return None


def preflight_prompt_memory(rg, prompt, images=None, audio=None,
                            videos=None, args=None, held_bytes: int = 0) -> None:
    """Raise MemoryPreflightError when the prompt cannot fit. Best
    effort: any probe failure admits. Audio counts only on a model that
    prices it (``audio_preflight``); ``held_bytes`` is memory other
    requests hold outside the KV cache."""
    try:
        if os.environ.get("GMLX_PREFLIGHT_MEM", "1") == "0":
            return
        if images or videos:
            return
        model = getattr(rg, "model", None)
        ids = _token_ids(prompt)
        if model is None or not (isinstance(prompt, str) or ids is not None):
            return
        cost = _audio_cost(model, audio)
        if cost is None:
            return
        audio_tokens, extra = cost
        if _check_request_fit(rg, model, prompt, audio_tokens, extra,
                              held_bytes, args):
            return
        costs = _mp_policy_costs(rg, model)
        if not costs:
            return
        avail = available_drained_bytes()
        if avail is None:
            return
        avail -= extra + held_bytes
        # A text token is at least one character, so the character count
        # bounds the token count; most requests never pay a tokenize.
        bound = len(prompt) + audio_tokens
        if _need_bytes(model, costs, bound, rg=rg) <= avail:
            return
        if ids is not None:
            tokens = len(ids) + audio_tokens
        elif audio:
            tok = getattr(rg, "tokenizer", None)
            tokens = len(tok.encode(prompt)) + audio_tokens
        else:
            from gmlx._vendor.mlx_vlm.server.generation import _count_prompt_tokens
            tokens = _count_prompt_tokens(rg._preprocess_request(prompt))
        if tokens <= 0:
            return
        need = _need_bytes(model, costs, tokens, rg=rg)
        if need <= avail:
            return
        raise _mp_preflight_error_cls()(
            f"prompt is too long for the memory available: prompt KV needs an "
            f"estimated {need / _GB:.1f} GB, but only "
            f"{max(0.0, avail) / _GB:.1f} GB remains with the batch drained "
            f"(prompt_tokens={tokens}). Reduce the prompt"
            + (", its audio" if audio else "")
            + ", or set GMLX_PREFLIGHT_MEM=0 to skip this check.")
    except Exception as e:
        from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError
        if isinstance(e, PromptTooLongError):
            raise
        _log.warning("memory preflight failed; admitting", exc_info=True)


def scoring_kv_costs(model):
    """kv_layer_costs of a scoring job's cache: the model's own cache types
    at full precision, priced uniform fp16 whatever the server's KV policy."""
    from gmlx.serve.kv_policy import _probe_stack

    geometry = None
    try:
        geometry = _mp_stack_geometry(model, _probe_stack(model))
    except Exception:
        _log.debug("cache stack probe failed; pricing from the config",
                   exc_info=True)
    return _mp_kv_layer_costs(model, 2.0, geometry=geometry or None)


def preflight_scoring(rg, tokens: int, reader=None) -> None:
    """Raise MemoryPreflightError when a scoring job of ``tokens`` prompt
    tokens cannot fit with the batch drained: its fp16 cache plus the
    transient of ``score_reader.price_bytes``. Any probe failure admits."""
    from gmlx.gen.score_reader import price_bytes

    try:
        if os.environ.get("GMLX_PREFLIGHT_MEM", "1") == "0":
            return
        model = getattr(rg, "model", None)
        if model is None or tokens <= 0:
            return
        costs = scoring_kv_costs(model)
        transient = price_bytes(model, tokens, reader)
        avail = available_drained_bytes()
        if not costs or transient is None or avail is None:
            return
        need = _mp_prompt_kv_bytes(costs, tokens) + transient
        if need <= avail:
            return
        raise _mp_preflight_error_cls()(
            f"prompt is too long for the memory available: scoring it needs "
            f"an estimated {need / _GB:.1f} GB of KV and transient, but only "
            f"{avail / _GB:.1f} GB remains with the batch drained "
            f"(prompt_tokens={tokens}). Reduce the prompt, or set "
            f"GMLX_PREFLIGHT_MEM=0 to skip this check.")
    except Exception as e:
        from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError
        if isinstance(e, PromptTooLongError):
            raise
        _log.warning("scoring memory preflight failed; admitting", exc_info=True)


def preflight_decision(rg, lengths, *, media_peak: int = 0,
                       media_held: int = 0, cap: int = 64):
    """The row cap of a d1 decision's batches: a function of a batch's
    longest prompt that gives the most rows whose forward fits with the
    batch drained, beside the media features and at most ``cap``. Raises
    MemoryPreflightError when the longest prompt does not fit alone, or a
    tower pass does not fit. Without a memory probe, every batch holds
    one row."""
    from gmlx.models.lfm3.decision import price_bytes
    from gmlx.systemone.d1 import text_of

    one = lambda n: 1  # noqa: E731
    if os.environ.get("GMLX_PREFLIGHT_MEM", "1") == "0" or not lengths:
        return one
    try:
        args = text_of(rg.model).args
        avail = available_drained_bytes()
    except Exception:
        _log.warning("decision memory preflight failed; one row a batch",
                     exc_info=True)
        return one
    if avail is None:
        return one
    room = avail - media_held
    embeds = media_peak > 0
    longest = max(lengths)
    need = max(price_bytes(args, 1, longest, embeds=embeds), media_peak)
    if need > room:
        raise _mp_preflight_error_cls()(
            f"this decision needs an estimated {need / _GB:.2f} GB beside the "
            f"model weights for a prompt of {longest:,} tokens, but only "
            f"{max(room, 0) / _GB:.2f} GB is left under this Mac's memory "
            "ceiling. Shorten the state or send fewer media.")

    def max_rows(n: int) -> int:
        rows = 1
        while rows < cap and price_bytes(args, rows + 1, n, embeds=embeds) <= room:
            rows += 1
        return rows

    return max_rows


def _check_request_fit(rg, model, prompt, audio_tokens: int,
                       encode_bytes: int, others: int, args) -> bool:
    """Up-front refusal checks prompt KV alone against drained room
    (``preflight_prompt_memory``), never a prefill chunk estimate or
    output budget."""
    del rg, model, prompt, audio_tokens, encode_bytes, others, args
    return False


def _pinned_max_tokens(args):
    """The request's max_tokens, only when the client pinned it away
    from the server default."""
    mt = getattr(args, "max_tokens", None)
    if not isinstance(mt, int) or mt <= 0:
        return 0
    try:
        from gmlx._vendor.mlx_vlm.server.generation import get_server_max_tokens
        if mt == get_server_max_tokens():
            return 0
    except Exception:
        return 0
    return mt


def _check_media(images, audio, videos) -> None:
    """Refuse a media path or URL that reached the generation path, and
    media past the limits of one request, with the rules of
    :mod:`gmlx.serve.patches.media_gate`, before anything decodes. The
    refusal is a PromptTooLongError, which the generation routes answer
    with 400."""
    from gmlx.serve.patches.media_gate import MediaRefused, check_media_lists, route_refusal

    try:
        check_media_lists(images, audio, videos)
    except MediaRefused as e:
        raise route_refusal(e) from None


def install_memory_preflight() -> None:
    """Run the memory preflight on both request entry points.

    ``validate_context_budget`` covers streaming routes before the SSE
    stream opens; ``generate`` covers non-streaming handlers and the
    gmlx completions route, which call it before any response starts.
    Idempotent."""
    from gmlx._vendor.mlx_vlm.server.generation import ResponseGenerator

    if wrapped_with(ResponseGenerator.generate, _PREFLIGHT_INSTALLED_FLAG):
        return

    _orig_generate = ResponseGenerator.generate
    _orig_validate = ResponseGenerator.validate_context_budget

    def _generate(self, prompt, images=None, audio=None, args=None,
                  videos=None):
        _check_media(images, audio, videos)
        preflight_prompt_memory(self, prompt, images, audio, videos, args)
        return _orig_generate(self, prompt, images=images, audio=audio,
                              args=args, videos=videos)

    def _validate(self, prompt, images=None, audio=None, args=None,
                  videos=None):
        _check_media(images, audio, videos)
        _orig_validate(self, prompt, images=images, audio=audio,
                       args=args, videos=videos)
        preflight_prompt_memory(self, prompt, images, audio, videos, args)

    _generate.__dict__[_PREFLIGHT_INSTALLED_FLAG] = True
    _validate.__dict__[_PREFLIGHT_INSTALLED_FLAG] = True
    ResponseGenerator.generate = link(_generate, _orig_generate)
    ResponseGenerator.validate_context_budget = link(_validate, _orig_validate)
    _log.info("memory preflight installed")

# =============================================================================
# Section 6: Prefill chunk guard (moved from gen/prefill_decay.py)
# =============================================================================


def _env_int(name: str, default: int) -> int:
    from gmlx.envflags import env_int

    return env_int(name, default)


def _pd_resolve_score_profile(model, cache):
    from gmlx.gen import prefill_decay as _pd

    return _pd.resolve_score_profile(model, cache)


def _pd_score_heads(model):
    from gmlx.gen import prefill_decay as _pd

    return _pd.score_heads(model)


def _pd_kv_depth(cache):
    from gmlx.gen import prefill_decay as _pd

    return _pd.kv_depth(cache)


def _pd_transient_price(profile, depth, heads, step):
    from gmlx.gen import prefill_decay as _pd

    return _pd._transient_price(profile, depth, heads, step)


def _pd_folds(batch):
    from gmlx.gen import prefill_decay as _pd

    return _pd._folds(batch)

class PrefillMemoryError(RuntimeError):
    """A prompt chunk cannot run within measured free memory even at
    ``GMLX_PREFILL_MIN_STEP``. Carries ``_kq_prefill_fail`` so the tick
    guard fails only that prompt's row(s) without disturbing other work."""

    _kq_prefill_broken: list | None = None
    _kq_prefill_fail: bool = False


_PREFILL_WAIT_S = 2.0
_PREFILL_POLL_S = 0.05
_poll_sleep = time.sleep


def _chunk_est_bytes(batch, step: int) -> float:
    model = getattr(batch, "model", None)
    cache = getattr(batch, "prompt_cache", None)
    if model is None:
        return 0.0
    profile = _pd_resolve_score_profile(model, cache)
    heads = _pd_score_heads(model)
    depth = _pd_kv_depth(cache)
    return float(_pd_transient_price(profile, depth, heads, max(1, int(step))))


def _chunk_peaks(batch) -> dict[int, float]:
    peaks = getattr(batch, "_kq_chunk_peaks", None)
    return peaks if isinstance(peaks, dict) else {}


def _chunk_need_bytes(batch, step: int) -> tuple[float, bool]:
    """``(bytes, measured)`` for a prompt chunk of ``step`` tokens. Uses only
    a peak measured at ``step`` itself (never scaled up from a smaller chunk);
    otherwise returns the score transient estimate."""
    size = max(1, int(step))
    peaks = _chunk_peaks(batch)
    if size in peaks:
        return float(peaks[size]), True
    return _chunk_est_bytes(batch, size), False


def _credit_pending(head: float | None, governor=None) -> float | None:
    if head is None:
        return None
    gov = sys.modules[__name__] if governor is None else governor
    try:
        from gmlx.stream.table_hold import dropping

        return head + dropping() + gov._shed_pending()
    except Exception:
        return head


def _remaining_cols(batch, step: int) -> int:
    embeds = getattr(batch, "_inputs_embeds", None)
    if embeds is not None and getattr(embeds, "ndim", 0) >= 2:
        rem = int(embeds.shape[1]) - (0 if _pd_folds(batch) else 1)
        if rem > 0:
            return min(int(step), rem)
    return int(step)


def _evict_want(head: float, need: float, measured: bool) -> float:
    deficit = (need if measured else 0.0) - head
    if deficit > 0:
        return deficit
    # At exact head == 0 with unmeasured need, evict a bounded quantum rather
    # than zero or an unverified multi-GB estimate.
    return min(need, 256e6) if need > 0 else 64e6


def _chunk_tiers(min_step: int, step: int) -> list[int]:
    if step <= min_step:
        return [step]
    tiers: list[int] = []
    t = min_step
    while t < step:
        tiers.append(t)
        t *= 2
    tiers.append(step)
    return tiers


def _choose_chunk_step(batch, head: float, step: int,
                       min_step: int) -> tuple[int, bool]:
    """Return ``(chosen_step, should_evict)``. Never scales a small chunk's
    peak up to a larger size; grows one doubling at a time across unmeasured
    tiers; evicts only when ``head <= 0`` or the smallest chunk is measured
    over ``head``."""
    tiers = _chunk_tiers(min_step, step)
    if head <= 0:
        return tiers[0], True
    peaks = _chunk_peaks(batch)
    if not any(t in peaks for t in tiers):
        for t in reversed(tiers):
            if _chunk_est_bytes(batch, _remaining_cols(batch, t)) <= head:
                return t, False
        return tiers[0], False
    best_fit: int | None = None
    for t in tiers:
        if t in peaks:
            if peaks[t] <= head:
                best_fit = t
            else:
                if best_fit is not None:
                    return best_fit, False
                smaller = [s for s in tiers if s < t and s not in peaks]
                if smaller:
                    return smaller[-1], False
                return tiers[0], True
        elif best_fit is not None:
            # Grow one doubling above the largest fitting measured tier.
            return t, False
    return (best_fit if best_fit is not None else tiers[0]), False


def _prefill_wait_s() -> float:
    raw = os.environ.get("GMLX_PREFILL_WAIT_S")
    if raw is None or raw == "":
        return _PREFILL_WAIT_S
    try:
        val = float(raw)
    except ValueError:
        return _PREFILL_WAIT_S
    if not math.isfinite(val):
        return _PREFILL_WAIT_S
    return min(max(0.0, val), 60.0)


def _wait_for_macos_room(governor, head_macos: float,
                         ws_macos: float) -> tuple[float, float]:
    wait_s = _prefill_wait_s()
    if wait_s <= 0:
        return head_macos, ws_macos
    gov = sys.modules[__name__] if governor is None else governor
    deadline = time.monotonic() + wait_s
    while head_macos <= 0 and time.monotonic() < deadline:
        _poll_sleep(min(_PREFILL_POLL_S, max(0.0, deadline - time.monotonic())))
        gov._clear_cache()
        head2, ws2 = gov._headroom_and_ws(0.0)
        if head2 is not None:
            credited = _credit_pending(head2, gov)
            if credited is not None:
                head_macos, ws_macos = credited, ws2
    return head_macos, ws_macos


def _prefill_chunk_guard(batch, step: int) -> int:
    """Before running a prompt chunk, choose a chunk size from real free
    memory under the governor's ceiling and peaks measured at each size
    (never scaled up from a smaller chunk). Evict only when headroom is
    non-positive or the smallest chunk is measured over the ceiling. Never
    stop a prompt on a chunk peak: at the smallest chunk, run whenever free
    memory under the macOS limit is above zero, and otherwise wait briefly
    for other in-process work to release memory before stopping."""
    if not step or step <= 0:
        return step

    margin = _ceiling.margin()
    head, ws = _headroom_and_ws(margin)
    head = _credit_pending(head)
    if head is None:
        return step
    min_step = max(1, _env_int("GMLX_PREFILL_MIN_STEP", 256))
    cur, need_evict = _choose_chunk_step(batch, head, int(step), min_step)
    # A waiting deferred prompt clear holds scratch in MLX's cache, which
    # counts against headroom under the wired cap. Flush it and re-read
    # headroom whenever the guard would otherwise shrink the chunk or evict,
    # while leaving comfortable chunks free to overlap the clear with the GPU.
    from gmlx.gen import deferred_clear as _dc

    if _dc.pending() and (cur < int(step) or need_evict):
        _dc.run()
        head2, ws2 = _headroom_and_ws(margin)
        head2 = _credit_pending(head2)
        if head2 is not None:
            head, ws = head2, ws2
            cur, need_evict = _choose_chunk_step(batch, head, int(step), min_step)
    if not need_evict:
        return cur
    peaks = _chunk_peaks(batch)
    measured = cur in peaks
    need = peaks[cur] if measured else _chunk_est_bytes(
        batch, _remaining_cols(batch, cur))
    want = _evict_want(head, need, measured)
    _evict_registered(want=want)
    _clear_cache()
    head_macos, ws_macos = _headroom_and_ws(0.0)
    head_macos = _credit_pending(head_macos)
    if head_macos is None:
        head_macos, ws_macos = head, ws
    if head_macos is not None and head_macos <= 0:
        head_macos, ws_macos = _wait_for_macos_room(
            None, head_macos, ws_macos)
    if head_macos is not None and head_macos <= 0:
        limit_b = _ceiling_bytes(ws_macos, 0.0) if ws_macos else 0.0
        err = PrefillMemoryError(
            f"prompt stopped mid-prefill: measured free memory "
            f"{head_macos / 1e9:.2f} GB under the {limit_b / 1e9:.2f} GB "
            f"limit cannot run a {cur}-token chunk"
        )
        err._kq_prefill_broken = list(getattr(batch, "uids", ()) or ())
        err._kq_prefill_fail = True
        raise err
    return cur


def _chunk_cache_bytes(batch) -> float | None:
    from gmlx.cache.kv_cache import cache_nbytes

    cache = getattr(batch, "prompt_cache", None)
    if cache is None:
        return None
    try:
        return float(cache_nbytes(cache))
    except Exception:
        return None


def _chunk_mem_before(batch) -> tuple[float | None, float | None, float | None]:
    before_cache = _chunk_cache_bytes(batch)
    try:
        before_active = float(_mx().get_active_memory())
        outer_peak = float(_mx().get_peak_memory())
        _mx().reset_peak_memory()
    except Exception:
        before_active = None
        outer_peak = None
    return before_cache, before_active, outer_peak


def _record_chunk_growth(batch, cols: int, before_cache: float | None,
                         before_active: float | None = None,
                         outer_peak: float | None = None,
                         step_ran: int | None = None) -> None:
    after_peak = None
    if outer_peak is not None:
        try:
            after_peak = float(_mx().get_peak_memory())
        except Exception:
            after_peak = None
        try:
            note_peak_reset(max(outer_peak, after_peak or 0.0))
        except Exception:  # noqa: S110 - peak relay is advisory
            pass
    if cols <= 0:
        return
    kv_delta = 0.0
    if before_cache is not None:
        after_cache = _chunk_cache_bytes(batch)
        if after_cache is not None:
            kv_delta = max(0.0, after_cache - before_cache)
    peak_delta = 0.0
    if before_active is not None and after_peak is not None:
        peak_delta = max(0.0, after_peak - before_active)
    used = max(kv_delta, peak_delta)
    if used <= 0:
        return
    size = int(step_ran if step_ran and step_ran > 0 else cols)
    min_step = max(1, _env_int("GMLX_PREFILL_MIN_STEP", 256))
    # Only record full/majority chunks under their own tier so short boundary
    # cuts never overwrite a larger tier's peak.
    if cols < min(64, min_step) or cols * 2 <= size:
        return
    peaks = getattr(batch, "_kq_chunk_peaks", None)
    if not isinstance(peaks, dict):
        peaks = {}
        batch._kq_chunk_peaks = peaks
    peaks[size] = used


def _chunk_cols(res) -> int:
    return res if isinstance(res, int) and not isinstance(res, bool) else 0


# =============================================================================
# Section 7: Tool preflight refusal hook (routed from commands/tool_preflight)
# =============================================================================


def check_tool_fit(est: dict | None, refusal_text_fn) -> None:
    """Exit 2 with refusal text when a one-shot tool estimate does not fit."""
    if est is not None and not est["fits"]:
        print(f"error: {refusal_text_fn(est)}", file=sys.stderr)
        raise SystemExit(2)


