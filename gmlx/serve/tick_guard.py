"""Engine-tick OOM containment for the batched serve loop.

A memory error inside ``BatchGenerator._next`` (an allocator refusal,
or a command-buffer execution failure resurfacing at a wait) aborts
the whole serve process today. The guard wraps the tick outermost.
On a memory error it drains the streams in the measured-safe order
(eval_guard), reclaims the buffer pool, and lets the loop retry; a
repeat failure removes the largest decoding row, rebuilds it from
committed state (prompt ids plus every token already delivered), and
requeues it at the head of the admission queue under the same uid, so
the request resumes as itself after a re-prefill (APC turns the
replay into a prefix hit). A row that fails again after its own
rebuild is failed permanently through the ``on_row_failed``
callbacks. Rows the throw did not land in keep their committed state
untouched; nothing is ever rebuilt from arrays that survived a
failed tape.

Bookkeeping: per live uid, the original prompt ids and every
committed token, harvested from the responses of successful ticks.
This is the per-row delivered-token ledger any retire-and-requeue
action needs, kept engine-side because response objects are consumed
by the HTTP layer and gone.

A command buffer that failed for a reason other than memory is a
different animal: a timeout or a page fault says the submitted work
was wrong, not that the box is full. Those get one contained retry
so a driver hiccup cannot take the server down, and then propagate
with the Metal error in the log, because no amount of reclaim fixes
them and shedding a row would file a kernel bug under capacity.
A command buffer failure of either kind inside a row's removal (the
guard's victim, the governor's retire or red failure, a cancel) drops
the engine and requeues every row but the one leaving for good: a
cancelled row or a victim being failed stays out. That failure is never
propagated itself, but a fault there adds to the fault streak, so a
fault on the next tick propagates.
Every other exception propagates unchanged. GMLX_TICK_GUARD=0
disables.
"""

from __future__ import annotations

import collections
import gc
import itertools
import logging
import os
import sys
import threading
import time
import weakref

import mlx.core as mx

from gmlx.upstream.patching import link, wrapped_with

_log = logging.getLogger(__name__)

_INSTALLED_FLAG = "_kq_gguf_tick_guard"

# Running out of memory is what the ladder below can actually fix, so the
# memory class holds only the allocator's own words. Every other command
# buffer failure is a fault in the work that was submitted: a timeout means
# a kernel hung or the launch was oversized, a page fault means it read out
# of bounds. Reclaiming buffers cannot fix either one, and answering them
# with a re-prefill throws away a request and files the bug under capacity.
_MEM_MARKS = ("metal::malloc", "Insufficient Memory",
              "Attempting to allocate",
              "kIOGPUCommandBufferCallbackErrorOutOfMemory",
              "PagePool out of memory",
              "PagePool exhausted")

_GPU_MARKS = ("Command buffer execution failed", "kIOGPUCommand")

_row_failed_callbacks: list = []
def prefill_step_cap_for(model, uids) -> int | None:
    """Smallest retry step cap recorded on ``model`` for ``uids`` after
    follower ``E_NO_ROOM`` refusals, or None."""
    table = getattr(model, "_kq_prefill_step_caps", None)
    if not table:
        return None
    caps = [table[u] for u in (uids or ()) if u in table]
    return min(caps) if caps else None


def _set_model_step_cap(gen, uid, step: int | None) -> None:
    model = getattr(gen, "model", None)
    if model is None:
        return
    table = getattr(model, "_kq_prefill_step_caps", None)
    if step is None:
        if table:
            table.pop(uid, None)
        return
    if table is None:
        try:
            table = {}
            model._kq_prefill_step_caps = table
        except Exception:
            return
    table[uid] = int(step)


def _clear_model_step_caps(gen) -> None:
    model = getattr(gen, "model", None)
    table = getattr(model, "_kq_prefill_step_caps", None) if model is not None else None
    if table:
        table.clear()


def _peer_out_of_memory(e: BaseException) -> bool:
    """A split model's follower ran out of memory running its layers."""
    from gmlx.cluster.errors import ClusterMemoryError

    return isinstance(e, ClusterMemoryError)


def _paged_pool_out_of_memory(e: BaseException) -> bool:
    """A paged KV pool exhausted its memory budget or table capacity."""
    pp = sys.modules.get("gmlx.cache.page_pool")
    if pp is None:
        return False
    err_cls = getattr(pp, "PagePoolOutOfMemoryError", None)
    return err_cls is not None and isinstance(e, err_cls)


def _is_paged_context_limit(e: BaseException) -> bool:
    """A paged KV row exceeded PagePool's static context_length limit."""
    pp = sys.modules.get("gmlx.cache.page_pool")
    if pp is None:
        return False
    err_cls = getattr(pp, "PagePoolContextLimitError", None)
    return err_cls is not None and isinstance(e, err_cls)


def _is_paged_capacity_limit(e: BaseException) -> bool:
    """A paged KV request hit a fixed PagePool structural limit
    (context_length, MAX_EXTENTS slots, or max_rows table rows) rather than a
    Metal/host allocator refusal."""
    pp = sys.modules.get("gmlx.cache.page_pool")
    if pp is None:
        return False
    err_cls = getattr(pp, "PagePoolCapacityLimitError", None)
    return err_cls is not None and isinstance(e, err_cls)


def _dense_only_uids(gen) -> set:
    uids = getattr(gen, "_kq_dense_only_uids", None)
    if uids is None:
        uids = set()
        gen._kq_dense_only_uids = uids
    return uids


def _mark_dense_only(gen, uids) -> set:
    """Mark uids to replay with dense caches; return newly marked uids."""
    dense_only = _dense_only_uids(gen)
    added = set()
    for u in uids:
        if u not in dense_only:
            dense_only.add(u)
            added.add(u)
    return added


def _clear_dense_only(gen, uid) -> None:
    dense_only = getattr(gen, "_kq_dense_only_uids", None)
    if dense_only:
        dense_only.discard(uid)


def _pool_max_non_window_rows(kv_pool) -> int:
    if kv_pool is None:
        return 0
    pp = sys.modules.get("gmlx.cache.page_pool")
    iter_pools = getattr(pp, "iter_pools", None) if pp is not None else None
    pools = list(iter_pools(kv_pool)) if callable(iter_pools) else [kv_pool]
    limits = []
    for p in pools:
        if getattr(p, "pool_kind", "dense") == "window":
            continue
        mr = int(getattr(p, "max_pages_per_row", 0) or 0) * int(
            getattr(p, "page_size", 0) or 0
        )
        if mr > 0:
            limits.append(mr)
    return min(limits) if limits else 0


def _pick_context_limit_uids(gen, st: _TickState, cands) -> list:
    uids = list(dict.fromkeys(cands))
    if not uids:
        return []
    dense_only = getattr(gen, "_kq_dense_only_uids", None) or ()
    cands_eff = [u for u in uids if u not in dense_only] or uids
    max_rows = _pool_max_non_window_rows(getattr(gen, "kv_pool", None))
    if max_rows > 0:
        over = []
        for u in cands_eff:
            row = st.ledger.get(u)
            if row is not None and (len(row.prompt_ids) + len(row.committed)) >= max_rows:
                over.append(u)
        if over:
            return over
    return [_largest(st, cands_eff)]


def is_memory_error(e: BaseException) -> bool:
    """The allocator refused, Metal reported it ran out of memory, the
    prefill chunk guard stopped a prompt, or a split model's follower did."""
    return _paged_pool_out_of_memory(e) or (
        isinstance(e, RuntimeError)
        and (
            any(m in str(e) for m in _MEM_MARKS)
            or _peer_out_of_memory(e)
            or bool(getattr(e, "_kq_prefill_fail", False))
        )
    )


def _peer_command_buffer(e: BaseException) -> bool:
    """A command buffer failed on a split model's follower, not for
    memory."""
    from gmlx.cluster.errors import ClusterCommandBufferError

    return isinstance(e, ClusterCommandBufferError)


def is_gpu_fault(e: BaseException) -> bool:
    """A command buffer failed for a reason other than memory, here or on
    a split model's follower."""
    return (isinstance(e, RuntimeError)
            and not is_memory_error(e)
            and (any(m in str(e) for m in _GPU_MARKS) or _peer_command_buffer(e)))


def _is_prefill_no_room(e: BaseException) -> bool:
    """A follower E_NO_ROOM raised in the prefill arm alone, before any
    decode or extend mutation spoiled the batch."""
    from gmlx.cluster.errors import ClusterNoRoomError

    return (isinstance(e, ClusterNoRoomError)
            and bool(getattr(e, "_kq_prefill_broken", None))
            and not getattr(e, "_kq_broken", None))


def is_command_buffer_failure(e: BaseException) -> bool:
    """A command buffer failed, for memory or any other reason. Its
    outputs are not valid, and the wait that reports it can come a step
    after the failed work. A follower's counts: the layers before its own
    ran, so the tick's caches are spoiled, except a clean prefill-arm
    E_NO_ROOM, which rebuilds only the joining row(s)."""
    return isinstance(e, RuntimeError) and (
        any(m in str(e) for m in _GPU_MARKS)
        or (_peer_out_of_memory(e) and not _is_prefill_no_room(e))
        or _peer_command_buffer(e))


def is_allocator_refusal(e: BaseException) -> bool:
    """The allocator refused before any work ran. Only then are the
    arrays the tick computed valid. A command buffer that ran out of
    memory reports it at a wait, after its outputs were spoiled."""
    return is_memory_error(e) and not is_command_buffer_failure(e)


def salvage(exc: BaseException, responses, *, ahead: bool = False) -> None:
    """Responses a failed tick computed. They ride the exception, so the
    guard can deliver them and nothing stale outlives the tick. ``ahead``
    puts them before what an inner frame salvaged."""
    if not responses:
        return
    got = getattr(exc, "_kq_salvage", None)
    if got is None:
        got = []
        exc._kq_salvage = got
    if ahead:
        got[:0] = list(responses)
    else:
        got.extend(responses)


def mark_broken(exc: BaseException, uids) -> None:
    """Decode rows whose engine state a retry cannot reuse. The guard
    removes them and rebuilds them as a group."""
    got = getattr(exc, "_kq_broken", None)
    if got is None:
        got = []
        exc._kq_broken = got
    got.extend(u for u in uids if u not in got)


def mark_prefill_broken(exc: BaseException, uids, apc_meta=None) -> None:
    """Rows of a prompt batch, or rows taken from the queue for one, that a
    retry cannot reuse. ``apc_meta`` is the prefix-block metadata of rows
    whose prompt batch was never built. The guard drops the prompt batch
    and rebuilds the rows as a group."""
    got = getattr(exc, "_kq_prefill_broken", None)
    if got is None:
        got = []
        exc._kq_prefill_broken = got
        exc._kq_prefill_meta = []
    got.extend(u for u in uids if u not in got)
    if apc_meta:
        exc._kq_prefill_meta.extend(apc_meta)


def on_row_failed(fn) -> None:
    """Register ``fn(uid, info: dict)`` for permanently failed rows.
    info carries prompt_len, delivered, and the triggering error text;
    the server layer maps it to the client-contract shape."""
    _row_failed_callbacks.append(fn)


_ADMIT_SEQ = itertools.count(1)
_PAUSED_LOCK = threading.Lock()
# gen_id -> (weakref.ref(gen) | None, set[uid])
_PAUSED_BY_GEN: dict[int, tuple[weakref.ref | None, set]] = {}
_PAUSED_STATS: dict[str, float | int] = {
    "current": 0,
    "paused_total": 0,
    "resumed_total": 0,
    "skipped_speech_total": 0,
    "wait_seconds_total": 0.0,
    "wait_seconds_max": 0.0,
}


def _prune_dead_paused_locked() -> None:
    dead = [
        gid
        for gid, (ref, uids) in _PAUSED_BY_GEN.items()
        if not uids or (ref is not None and ref() is None)
    ]
    for gid in dead:
        _PAUSED_BY_GEN.pop(gid, None)


def _live_paused_count_locked() -> int:
    _prune_dead_paused_locked()
    return sum(len(uids) for _ref, uids in _PAUSED_BY_GEN.values())


def _pause_mark(gen, uid, *, count_pause: bool = True) -> None:
    gid = id(gen)
    # Use a plain weakref with no GC callback so garbage collection never
    # acquires _PAUSED_LOCK or mutates _PAUSED_BY_GEN re-entrantly; dead
    # engines are pruned on every normal call via _prune_dead_paused_locked().
    try:
        ref: weakref.ref | None = weakref.ref(gen)
        ref_is_gen = True
    except TypeError:
        st_obj = getattr(gen, "_kq_tick_guard", None)
        ref = weakref.ref(st_obj) if st_obj is not None else None
        ref_is_gen = False
    with _PAUSED_LOCK:
        _prune_dead_paused_locked()
        slot = _PAUSED_BY_GEN.get(gid)
        same = (
            slot is not None
            and (
                slot[0] is None
                or (slot[0]() is gen if ref_is_gen else slot[0]() is getattr(gen, "_kq_tick_guard", None))
            )
        )
        if not same:
            _PAUSED_BY_GEN[gid] = (ref, {uid})
        else:
            assert slot is not None
            slot[1].add(uid)
        _PAUSED_STATS["current"] = _live_paused_count_locked()
        if count_pause:
            _PAUSED_STATS["paused_total"] += 1


def _pause_unmark(gen, uid) -> None:
    gid = id(gen)
    with _PAUSED_LOCK:
        slot = _PAUSED_BY_GEN.get(gid)
        if slot is not None:
            slot[1].discard(uid)
            if not slot[1]:
                _PAUSED_BY_GEN.pop(gid, None)
        _PAUSED_STATS["current"] = _live_paused_count_locked()


def forget_engine(gen) -> None:
    """Drop all paused tracking for an engine that closed or was collected."""
    if gen is None:
        return
    dense_only = getattr(gen, "_kq_dense_only_uids", None)
    if dense_only:
        dense_only.clear()
    gid = id(gen)
    with _PAUSED_LOCK:
        _PAUSED_BY_GEN.pop(gid, None)
        _PAUSED_STATS["current"] = _live_paused_count_locked()


def is_paused(uid, gen=None) -> bool:
    """Whether ``uid`` is currently parked in the paused queue.

    When ``gen`` is given, checks only that engine's paused set so uids on
    different models never collide.
    """
    with _PAUSED_LOCK:
        _prune_dead_paused_locked()
        if gen is not None:
            slot = _PAUSED_BY_GEN.get(id(gen))
            st_obj = getattr(gen, "_kq_tick_guard", None)
            if slot is None:
                return False
            ref = slot[0]
            target = None if ref is None else ref()
            return bool(
                (ref is None or target is gen or (st_obj is not None and target is st_obj))
                and uid in slot[1]
            )
        return any(uid in uids for _ref, uids in _PAUSED_BY_GEN.values())


def paused_count(gen=None) -> int:
    """Number of live requests currently paused (for ``gen`` or all engines)."""
    with _PAUSED_LOCK:
        _prune_dead_paused_locked()
        if gen is not None:
            slot = _PAUSED_BY_GEN.get(id(gen))
            st_obj = getattr(gen, "_kq_tick_guard", None)
            if slot is None:
                return 0
            ref = slot[0]
            target = None if ref is None else ref()
            if ref is not None and target is not gen and (st_obj is None or target is not st_obj):
                return 0
            return len(slot[1])
        return sum(len(uids) for _ref, uids in _PAUSED_BY_GEN.values())


def paused_stats() -> dict[str, float | int]:
    """Snapshot of pause/resume counters for /v1/metrics."""
    with _PAUSED_LOCK:
        cur = _live_paused_count_locked()
        _PAUSED_STATS["current"] = cur
        return {
            "current": cur,
            "paused_total": int(_PAUSED_STATS["paused_total"]),
            "resumed_total": int(_PAUSED_STATS["resumed_total"]),
            "skipped_speech_total": int(_PAUSED_STATS["skipped_speech_total"]),
            "wait_seconds_total": float(_PAUSED_STATS["wait_seconds_total"]),
            "wait_seconds_max": float(_PAUSED_STATS["wait_seconds_max"]),
        }


def reset_paused_stats() -> None:
    """Reset process-wide pause tracking (tests only)."""
    with _PAUSED_LOCK:
        _PAUSED_BY_GEN.clear()
        _PAUSED_STATS["current"] = 0
        _PAUSED_STATS["paused_total"] = 0
        _PAUSED_STATS["resumed_total"] = 0
        _PAUSED_STATS["skipped_speech_total"] = 0
        _PAUSED_STATS["wait_seconds_total"] = 0.0
        _PAUSED_STATS["wait_seconds_max"] = 0.0


def has_paused(gen) -> bool:
    """Whether ``gen`` has rows waiting in its paused queue."""
    st = getattr(gen, "_kq_tick_guard", None)
    return bool(st is not None and st.paused)


def is_resumed(gen, uid) -> bool:
    """Whether ``uid`` was resumed from ``st.paused`` and may pass the paused barrier."""
    st = getattr(gen, "_kq_tick_guard", None)
    return bool(st is not None and uid in st.resumed_uids)


def forget(gen, uid) -> None:
    """Drop ``uid``'s ledger entry: the request ended without a finish
    response, so no requeue may bring it back."""
    st = getattr(gen, "_kq_tick_guard", None)
    if st is None:
        return
    st.ledger.pop(uid, None)
    st.rebuilt.discard(uid)
    st.resumed_uids.discard(uid)
    st.resumed_reserved_bytes.pop(uid, None)
    if st.solo_retry_uid == uid:
        st.solo_retry_uid = None
    st.prefill_split_strikes.pop(uid, None)
    st.speech_skipped_uids.discard(uid)
    st.prefill_step_caps.pop(uid, None)
    st.prefill_peer_reclaim_stage.pop(uid, None)
    if st.paused:
        kept = collections.deque(p for p in st.paused if p[0] != uid)
        if len(kept) != len(st.paused):
            st.paused = kept
            _pause_unmark(gen, uid)
    _set_model_step_cap(gen, uid, None)
    _clear_dense_only(gen, uid)


def drop_prompt_batch(gen) -> None:
    """Take the prompt batch out of the engine and give back the prefix
    blocks it holds."""
    _drop_prompt_batch(gen, None)


class _Row:
    __slots__ = ("prompt_ids", "max_tokens", "kwargs", "lp", "tc",
                 "committed", "admitted_seq")

    def __init__(self, prompt_ids, max_tokens, kwargs, lp, tc):
        self.prompt_ids = list(prompt_ids)
        self.max_tokens = max_tokens
        self.kwargs = kwargs
        self.lp = lp
        self.tc = tc
        self.committed: list = []
        self.admitted_seq = next(_ADMIT_SEQ)


class _TickState:
    def __init__(self):
        self.ledger: dict = {}
        self.fail_streak = 0
        self.fault_streak = 0
        self.rebuilt: set = set()
        self.last_victim = None
        self.ticks = 0
        self.injected: set = set()
        self.prefill_step_caps: dict = {}
        self.prefill_peer_reclaim_stage: dict = {}
        # FIFO queue of paused rows: (uid, entry_tuple, paused_at, est_kv_bytes)
        self.paused: collections.deque = collections.deque()
        # Uids popped from paused and waiting at head of _unprocessed_sequences
        self.resumed_uids: set = set()
        # Estimated bytes committed to resumed rows that have not finished prefill yet
        self.resumed_reserved_bytes: dict = {}
        # Uid of a solo prompt split from a failing multi-row prompt batch
        self.solo_retry_uid = None
        # Count of multi-row prefill splits per uid (bounds retries)
        self.prefill_split_strikes: dict = {}
        # Speaking uids already counted in skipped_speech_total
        self.speech_skipped_uids: set = set()


_INJECT_FIRED: set = set()
_INJECT_TICK = [0]
_REFUSAL = ("[metal::malloc] Attempting to allocate 1 bytes "
            "(GMLX_OOM_INJECT synthetic)")
_CB_OOM = ("[METAL] Command buffer execution failed: Insufficient Memory "
           "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory) "
           "(GMLX_OOM_INJECT synthetic)")
_SITES = ("", "decode", "prefill", "round")


def _inject_directives() -> list:
    """The tick guard's GMLX_OOM_INJECT directives, as (kind, tick, site).
    Band directives belong to the governor."""
    out = []
    for part in os.environ.get("GMLX_OOM_INJECT", "").split(","):
        kind, _, rest = part.partition("@")
        kind = kind.strip()
        if kind not in ("throw", "cbfail", "kill"):
            continue
        t, _, site = rest.partition(":")
        site = site.strip()
        try:
            tick = int(t)
        except ValueError:
            continue
        if site in _SITES and not (kind == "kill" and site):
            out.append((kind, tick, site))
    return out


def _inject_due(site: str):
    """The directive due at ``site`` now, marked fired, or None. Each fires
    once per process: tick counters restart per batch cycle."""
    if not os.environ.get("GMLX_OOM_INJECT"):
        return None
    for d in _inject_directives():
        kind, tick, at = d
        if at == site and _INJECT_TICK[0] >= tick and d not in _INJECT_FIRED:
            _INJECT_FIRED.add(d)
            return d
    return None


def _inject_error(d) -> RuntimeError:
    kind, tick, site = d
    where = f" at {site}" if site else ""
    if kind == "cbfail":
        _log.warning("[tick-guard] INJECT: synthetic command buffer OOM%s, "
                     "tick %d", where, _INJECT_TICK[0])
        return RuntimeError(_CB_OOM)
    _log.warning("[tick-guard] INJECT: synthetic allocator throw%s, tick %d",
                 where, _INJECT_TICK[0])
    return RuntimeError(_REFUSAL)


class _FailingRound:
    """A rounds iterator whose next round raises ``err`` inside the rounds
    generator, as a failure in the round would."""

    def __init__(self, inner, err):
        self.inner, self.err = inner, err

    def __iter__(self):
        return self

    def __next__(self):
        err, self.err = self.err, None
        if err is not None:
            return self.inner.throw(err)
        return next(self.inner)

    def close(self):
        self.inner.close()


def _maybe_inject(gen, st: _TickState) -> None:
    """Fault injection, never set in production. GMLX_OOM_INJECT takes
    ``kind@N`` or ``kind@N:site``. ``throw`` raises an allocator refusal,
    ``cbfail`` a command buffer out of memory, and ``kill`` sends SIGKILL
    to the worker. With no site the error comes at the start of tick N.
    The sites fire the first time they are reached at or after tick N:
    ``decode`` at the end of a tick that decoded, ``prefill`` as a prompt
    batch's ``prompt_step`` returns, after the chunk's forward, and
    ``round`` inside the next round of a speculative batch. Band directives belong to the
    governor."""
    if not os.environ.get("GMLX_OOM_INJECT"):
        return
    _INJECT_TICK[0] = st.ticks
    d = _inject_due("")
    if d is not None:
        st.injected.add(d)
        if d[0] == "kill":
            _log.error("[tick-guard] INJECT: SIGKILL at tick %d", st.ticks)
            import signal

            os.kill(os.getpid(), signal.SIGKILL)
        raise _inject_error(d)
    gb = getattr(gen, "_generation_batch", None)
    rounds = getattr(gb, "_rounds_iter", None)
    if rounds is not None and not isinstance(rounds, _FailingRound):
        d = _inject_due("round")
        if d is not None:
            st.injected.add(d)
            gb._rounds_iter = _FailingRound(rounds, _inject_error(d))


def _inject_after_decode(st: _TickState, out) -> None:
    if not os.environ.get("GMLX_OOM_INJECT") or not out[1]:
        return
    d = _inject_due("decode")
    if d is not None:
        st.injected.add(d)
        e = _inject_error(d)
        salvage(e, out[1])
        raise e


def _inject_in_prefill() -> None:
    if not os.environ.get("GMLX_OOM_INJECT"):
        return
    d = _inject_due("prefill")
    if d is not None:
        raise _inject_error(d)


def _state(gen) -> _TickState:
    st = getattr(gen, "_kq_tick_guard", None)
    if st is None:
        st = gen._kq_tick_guard = _TickState()
    return st


def _harvest_pending(gen, st: _TickState) -> None:
    for uid, ids, m, kw, lp, tc in gen._unprocessed_sequences:
        if uid not in st.ledger:
            st.ledger[uid] = _Row(ids, m, kw, lp, tc)


def _live_decode_rows(gen) -> list:
    gb = gen._generation_batch
    uids = list(getattr(gb, "uids", ()))
    toks = getattr(gb, "_num_tokens", None)
    if toks is None:
        return [(u, 0) for u in uids]
    all_uids = getattr(gb, "_all_uids", uids)
    per = dict(zip(all_uids, toks))
    return [(u, per.get(u, 0)) for u in uids]


def mid_close(row) -> bool:
    """Whether a row's thinking-budget close has an id out: its MTP hook's
    or its criteria's. A stood-down hook is never closing."""
    tc = getattr(row, "tc", None)
    if tc is None:
        return False
    hook = getattr(tc, "_kq_mtp_hook", None)
    if hook is not None and hook.closing():
        return True
    closing = getattr(tc, "closing", None)
    return bool(closing is not None and closing())


def speaks(gen, uid) -> bool:
    """Whether ``uid`` is a speaking row. It never requeues: the orange
    retire passes over it, and every other requeue fails it."""
    from . import speech_rows

    return speech_rows.speaks(gen, uid)


def _pick_victim(gen, st: _TickState, spare=None, spare_uid=None):
    """Largest live decode row by resident tokens (prompt + emitted);
    deterministic, avoiding an immediate repeat victim on ties. A row
    ``spare(row)`` or ``spare_uid(uid)`` holds is passed over."""
    rows = []
    for uid, ntok in _live_decode_rows(gen):
        row = st.ledger.get(uid)
        if spare is not None and row is not None and spare(row):
            continue
        if spare_uid is not None and spare_uid(uid):
            continue
        plen = len(row.prompt_ids) if row else 0
        rows.append((plen + ntok, uid))
    if not rows:
        return None
    rows.sort(reverse=True)
    if len(rows) > 1 and rows[0][1] == st.last_victim \
            and rows[1][0] == rows[0][0]:
        return rows[1][1]
    return rows[0][1]


_REMOVE_TRIES = 3
_STAYS = object()     # a removal refused through every retry
_DROPPED = object()   # a command buffer failed in the removal; engine dropped


def _take_out(gen, uid):
    """``gen.remove(uid)`` under an allocator refusal at a host read inside
    it. Returns ``(removed, swept)``: what remove returned, and the other
    decode rows taken out with the row, which the caller requeues.

    A refusal before the filter changed the batch leaves the row in it, so
    the pool is reclaimed and the removal tried again, up to
    ``_REMOVE_TRIES`` times; after that the row stays and ``removed`` is
    ``_STAYS``. A refusal inside one layer's own filter leaves the layers
    disagreeing, and no filter can finish that batch: it is dropped whole,
    and the rows left in it are swept. Any other error, a command buffer
    failure among them, propagates."""
    from gmlx.eval_guard import drain_for

    for _ in range(_REMOVE_TRIES):
        try:
            return gen.remove(uid), []
        except RuntimeError as e:
            if not is_allocator_refusal(e):
                raise
            gb = gen._generation_batch
            if getattr(gb, "_kq_torn", False):
                # A row that finished on a tick whose filter failed has
                # delivered its finish already.
                done = getattr(gb, "_kq_pending_drop", None) or ()
                swept = [u for u in getattr(gb, "uids", ())
                         if u != uid and u not in done]
                _log.warning("[tick-guard] removing row %s stopped a layer's "
                             "filter half way; dropping the batch and "
                             "requeueing its %d other row(s): %s", uid,
                             len(swept), str(e).splitlines()[0][:200])
                gen._kq_empty_generation_batch()
                mx.clear_cache()
                _close_speech(gen, uid)
                return True, swept
            _log.warning("[tick-guard] removing row %s was refused before "
                         "the batch changed; reclaiming and retrying: %s",
                         uid, str(e).splitlines()[0][:200])
            drain_for("engine-remove")
            mx.clear_cache()
    _log.error("[tick-guard] row %s stays in the batch: its removal was "
               "refused %d times", uid, _REMOVE_TRIES)
    return _STAYS, []


def _close_speech(gen, uid) -> None:
    from . import speech_rows

    speech_rows.close_row(gen, uid)


def _take_out_or_drop(gen, st: _TickState, uid, *, keep_out: bool,
                      carry: BaseException | None = None, also=(), leave=()):
    """``_take_out``, with a command buffer failure inside the removal sent
    to the command buffer recovery: nothing the engine holds is valid, so
    it is dropped and every row requeues, except ``uid`` when ``keep_out``
    and any rows in ``leave``. ``carry`` is the error being contained, whose
    prefill rows go too, and ``also`` rows the caller took out already. A
    fault that is not a memory error counts toward the guard's one contained
    fault. Returns ``(_DROPPED, [])`` then."""
    from gmlx.eval_guard import drain_for

    try:
        return _take_out(gen, uid)
    except RuntimeError as err:
        if not is_command_buffer_failure(err):
            raise
        if is_gpu_fault(err):
            st.fault_streak += 1
        _log.error("[tick-guard] removing row %s hit a command buffer "
                   "failure; dropping the engine: %s", uid,
                   str(err).splitlines()[0][:200])
        if carry is not None:
            for name in ("_kq_prefill_broken", "_kq_prefill_meta"):
                if getattr(carry, name, None) and not getattr(err, name, None):
                    setattr(err, name, list(getattr(carry, name)))
        drain_for("engine-remove")
        mx.clear_cache()
        # The filter can have taken the row out before the failure.
        leave_uids = (
            tuple(dict.fromkeys((*leave, uid)))
            if keep_out
            else tuple(dict.fromkeys(leave))
        )
        also_uids = list(also) if keep_out else [*also, uid]
        _drop_engine(gen, st, err, leave=leave_uids, also=also_uids)
        if keep_out:
            _close_speech(gen, uid)
    # Out here the error's frames, which hold the dropped batch, are gone.
    gc.collect()
    return _DROPPED, []


def remove_row(gen, uid) -> bool:
    """Take ``uid`` out of the engine, for a caller outside the tick (a
    cancel). A refusal or a command buffer failure inside the removal
    never tears the batch or fails the rows beside it: they requeue as
    themselves. False when the row is not out, so the caller retries it."""
    st = getattr(gen, "_kq_tick_guard", None)
    if st is None:
        return gen.remove(uid)
    removed, swept = _take_out_or_drop(gen, st, uid, keep_out=True)
    if removed is _DROPPED:
        return True
    _requeue_rows(gen, st, swept)
    return removed is not _STAYS and bool(removed)


def _fail_row_permanently(gen, st: _TickState, uid, err: str, *,
                          remove: bool = True, strike: bool = False) -> bool:
    """Fail ``uid`` for good. ``strike`` is the guard's own repeat
    failure, which sheds the row even when its removal stays refused; any
    other caller (the governor) leaves the row decoding then. Returns
    whether the row failed."""
    from gmlx.cache.snapshot import retirement_blocked

    swept = []
    if remove:
        # The row never replays, so a retirement record of it would only
        # copy back into the pool the memory its failure frees.
        with retirement_blocked():
            removed, swept = _take_out_or_drop(gen, st, uid, keep_out=True)
            if removed is _STAYS:
                if not strike:
                    return False
                # The pool refuses even the filter: the batch goes without
                # one, so the strike still sheds this row.
                swept = [u for u in _drop_decode_batch(gen) if u != uid]
    row = st.ledger.pop(uid, None)
    st.resumed_uids.discard(uid)
    st.resumed_reserved_bytes.pop(uid, None)
    if st.solo_retry_uid == uid:
        st.solo_retry_uid = None
    st.prefill_split_strikes.pop(uid, None)
    st.speech_skipped_uids.discard(uid)
    st.prefill_step_caps.pop(uid, None)
    st.prefill_peer_reclaim_stage.pop(uid, None)
    if st.paused:
        kept = collections.deque(p for p in st.paused if p[0] != uid)
        if len(kept) != len(st.paused):
            st.paused = kept
            _pause_unmark(gen, uid)
    _set_model_step_cap(gen, uid, None)
    _clear_dense_only(gen, uid)
    _requeue_rows(gen, st, swept)
    # A spoken reply's record closes on every path that ends its row.
    from . import speech_rows

    speech_rows.close_row(gen, uid)
    info = {
        "prompt_len": len(row.prompt_ids) if row else None,
        "delivered": len(row.committed) if row else None,
        "error": err[:300],
    }
    _log.error("[tick-guard] row %s failed permanently after rebuild "
               "(%s delivered)", uid, info["delivered"])
    for fn in _row_failed_callbacks:
        try:
            fn(uid, info)
        except Exception:
            _log.warning("[tick-guard] row-failed callback error",
                         exc_info=True)
    return True


def _resumed_processors(lp, committed):
    """The row's processors for its replay. The replay's prompt ends with
    the delivered tokens, so the presence and frequency penalties start
    afresh from them, and a grammar resumes after them."""
    if not lp:
        return lp
    return [p.resumed(committed) if hasattr(p, "resumed") else p
            for p in lp]


def can_pause(gen, st: _TickState, uid, *, count_skip: bool = False) -> bool:
    """Pure read-only pre-removal check: whether ``uid`` can be paused and
    replayed cleanly without failing it. Skips speech rows, rows in a
    thinking-budget close, and rows with ``inputs_embeds`` lacking a text
    embedder."""
    row = st.ledger.get(uid)
    if row is None:
        return False
    if speaks(gen, uid):
        if count_skip and uid not in st.speech_skipped_uids:
            st.speech_skipped_uids.add(uid)
            with _PAUSED_LOCK:
                _PAUSED_STATS["skipped_speech_total"] += 1
        return False
    if mid_close(row):
        return False
    if (
        row.committed
        and row.kwargs
        and row.kwargs.get("inputs_embeds") is not None
        and getattr(gen, "_kq_embed_text", None) is None
    ):
        return False
    return True


def _build_pause_entry(gen, st: _TickState, uid):
    """Build ``(uid, replay_ids, remaining, kwargs, lp, tc)`` for ``uid``,
    or None if the row already completed its token budget. Raises ValueError
    if the row is speaking or otherwise cannot replay cleanly."""
    row = st.ledger.get(uid)
    if row is None:
        return None
    if speaks(gen, uid):
        raise ValueError(f"row {uid} is producing speech and cannot replay")
    if mid_close(row):
        raise ValueError(f"row {uid} is closing its thinking budget and cannot replay")
    remaining = None
    if isinstance(row.max_tokens, int):
        remaining = max(row.max_tokens - len(row.committed), 0)
        if remaining == 0:
            st.ledger.pop(uid, None)
            st.prefill_step_caps.pop(uid, None)
            _set_model_step_cap(gen, uid, None)
            _clear_dense_only(gen, uid)
            return None
    kwargs = _replay_kwargs(gen, uid, row)
    rewind = getattr(row.tc, "rewind", None)
    if rewind is not None:
        try:
            rewind(list(row.committed))
        except Exception:
            _log.warning("[tick-guard] row %s: criteria rewind failed",
                         uid, exc_info=True)
    return (
        uid,
        row.prompt_ids + row.committed,
        remaining,
        kwargs,
        _resumed_processors(row.lp, row.committed),
        row.tc,
    )


def pick_newest_pauseable(gen, st: _TickState, *, count_skip: bool = False):
    """Select the newest pauseable live decode row (max ``admitted_seq``),
    skipping speaking and unreplayable rows cleanly."""
    candidates = []
    for uid, _ntok in _live_decode_rows(gen):
        if not can_pause(gen, st, uid, count_skip=count_skip):
            continue
        row = st.ledger[uid]
        candidates.append((row.admitted_seq, uid))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _estimate_live_kv(gen) -> float:
    try:
        from gmlx.memory.policy import live_cache_bytes

        return max(0.0, float(live_cache_bytes(gen) or 0.0))
    except Exception:
        return 0.0


def pause_newest(gen, est_kv_bytes: float = 0.0):
    """Pause the newest pauseable decode row into ``st.paused`` without
    marking ``st.rebuilt``. Returns the paused uid or None if no pauseable
    row exists."""
    st = _state(gen)
    victim = pick_newest_pauseable(gen, st, count_skip=True)
    if victim is None:
        return None
    est_kv = max(0.0, float(est_kv_bytes))
    live_before = 0.0
    victim_share = 0.0
    if est_kv <= 0.0:
        live_before = _estimate_live_kv(gen)
        if live_before > 0.0:
            rows_info = _live_decode_rows(gen)
            total_toks = sum(max(1, int(nt)) for _u, nt in rows_info)
            vic_toks = next(
                (max(1, int(nt)) for u, nt in rows_info if u == victim), 0
            )
            if total_toks > 0 and vic_toks > 0:
                victim_share = live_before * (float(vic_toks) / float(total_toks))
    removed, swept = _take_out_or_drop(gen, st, victim, keep_out=False)
    if removed is _DROPPED:
        # _drop_engine already dropped and requeued the batch; victim was not paused.
        return None
    if removed is _STAYS:
        return None
    if est_kv <= 0.0:
        if swept:
            # Whole decode batch was dropped: use victim's token share instead
            # of attributing all swept rows' KV bytes to victim.
            est_kv = victim_share
        else:
            live_after = _estimate_live_kv(gen)
            measured_drop = max(0.0, live_before - live_after)
            est_kv = measured_drop if measured_drop > 0.0 else victim_share
    if swept:
        _requeue(gen, st, swept, mark_rebuilt=False)
    # Defer _build_pause_entry until resume time so a mid-tick pause during
    # prefill still sees any token or finish_reason harvested at tick end.
    st.resumed_uids.discard(victim)
    st.resumed_reserved_bytes.pop(victim, None)
    if st.solo_retry_uid == victim:
        st.solo_retry_uid = None
    now = time.monotonic()
    st.paused.append((victim, None, now, est_kv))
    _pause_mark(gen, victim, count_pause=True)
    row = st.ledger.get(victim)
    if row is not None:
        _log.warning(
            "[tick-guard] row %s paused for memory: will replay %d prompt + "
            "%d delivered tokens when room returns",
            victim,
            len(row.prompt_ids),
            len(row.committed),
        )
    return victim


def maybe_resume_paused(
    gen,
    room_bytes: float | None,
    next_step_need: float = 0.0,
    *,
    reclaim_solo_fn=None,
) -> int:
    """Resume oldest paused rows (FIFO) when room fits or when nothing else
    is running (solo anti-deadlock rule). Returns number of rows resumed."""
    st = getattr(gen, "_kq_tick_guard", None)
    if st is None or not st.paused:
        return 0
    gb = getattr(gen, "_generation_batch", None)
    pb = getattr(gen, "_prompt_batch", None)
    unproc = getattr(gen, "_unprocessed_sequences", ())
    gb_uids = set(getattr(gb, "uids", ()) or ()) if gb is not None else set()
    pb_uids = set(getattr(pb, "uids", ()) or ()) if pb is not None else set()
    unproc_uids = {s[0] for s in unproc}
    # Prune reservations for rows that already finished prefill (entered decode)
    # or left the engine altogether.
    for u in list(st.resumed_reserved_bytes):
        if u in gb_uids or u not in st.ledger or (u not in unproc_uids and u not in pb_uids):
            st.resumed_reserved_bytes.pop(u, None)
    if st.solo_retry_uid is not None:
        if (
            st.solo_retry_uid in gb_uids
            or st.solo_retry_uid not in st.ledger
            or (st.solo_retry_uid not in unproc_uids and st.solo_retry_uid not in pb_uids)
        ):
            st.solo_retry_uid = None
        else:
            # Wait for the solo retry prompt to finish prefill before resuming
            # another paused prompt behind it.
            return 0
    # Ignore non-resumed arrivals blocked behind the paused barrier so they
    # cannot deadlock the oldest paused row when all other work has finished.
    resumed_pending = any(s[0] in st.resumed_uids for s in unproc)
    solo_idle = (
        (gb is None or len(gb) == 0)
        and pb is None
        and not resumed_pending
    )
    reserved_in_flight = sum(st.resumed_reserved_bytes.values())
    eff_room = (
        None if room_bytes is None else float(room_bytes) - reserved_in_flight
    )
    resumed = 0
    now = time.monotonic()
    while st.paused:
        uid, entry, paused_at, est_kv = st.paused[0]
        if uid not in st.ledger:
            st.paused.popleft()
            _pause_unmark(gen, uid)
            continue
        need = max(0.0, float(est_kv)) + max(0.0, float(next_step_need))
        short = eff_room is None or eff_room < need
        if short:
            if solo_idle and resumed == 0:
                if reclaim_solo_fn is not None:
                    try:
                        reclaim_solo_fn(need)
                    except Exception:
                        _log.debug("[tick-guard] solo paused reclaim failed",
                                   exc_info=True)
            else:
                break
        st.paused.popleft()
        if entry is None:
            try:
                entry = _build_pause_entry(gen, st, uid)
            except Exception as e:
                _log.error("[tick-guard] paused row %s cannot build replay: %s",
                           uid, e)
                _pause_unmark(gen, uid)
                _fail_row_permanently(gen, st, uid, f"replay unsupported: {e}",
                                      remove=False)
                continue
            if entry is None:
                _pause_unmark(gen, uid)
                continue
        st.resumed_uids.add(uid)
        st.resumed_reserved_bytes[uid] = max(0.0, float(est_kv))
        gen._unprocessed_sequences.insert(0, entry)
        wait_s = max(0.0, now - paused_at)
        _pause_unmark(gen, uid)
        with _PAUSED_LOCK:
            _PAUSED_STATS["resumed_total"] += 1
            _PAUSED_STATS["wait_seconds_total"] += wait_s
            if wait_s > _PAUSED_STATS["wait_seconds_max"]:
                _PAUSED_STATS["wait_seconds_max"] = wait_s
        resumed += 1
        # Resume one paused row per tick so live room is re-measured before
        # bringing back the next paused row.
        break
    return resumed


def _requeue(gen, st: _TickState, uids, *, mark_rebuilt: bool = True) -> list:
    """Put rows the caller took out of the engine back at the head of the
    queue, in order. Each replays its prompt plus every token it
    delivered, with its criteria rewound and its processors resumed to
    that point. Every requeue goes through here, so none skips a step.
    Returns the uids requeued."""
    entries, done = [], []
    for uid in uids:
        row = st.ledger.get(uid)
        if row is None:
            _log.error("[tick-guard] no ledger entry for %s; removed without "
                       "requeue", uid)
            continue
        remaining = None
        if isinstance(row.max_tokens, int):
            remaining = max(row.max_tokens - len(row.committed), 0)
            if remaining == 0:
                # the row had already delivered its budget; it is done
                st.ledger.pop(uid, None)
                st.prefill_step_caps.pop(uid, None)
                _set_model_step_cap(gen, uid, None)
                _clear_dense_only(gen, uid)
                continue
        try:
            if speaks(gen, uid):
                # A frame's token does not carry its codes, and a prompt
                # without embeddings would replay with no error.
                raise ValueError("a spoken reply cannot replay its frames")
            kwargs = _replay_kwargs(gen, uid, row)
        except Exception as e:
            # A wrong replay is worse than a failed row: the client gets an
            # error, not a corrupt answer.
            _log.error("[tick-guard] row %s cannot replay: %s", uid, e)
            _fail_row_permanently(gen, st, uid, f"replay unsupported: {e}",
                                  remove=False)
            continue
        rewind = getattr(row.tc, "rewind", None)
        if rewind is not None:
            # This runs inside the memory-error handler: a failed rewind
            # still requeues the row.
            try:
                rewind(list(row.committed))
            except Exception:
                _log.warning("[tick-guard] row %s: criteria rewind failed",
                             uid, exc_info=True)
        entries.append((uid, row.prompt_ids + row.committed, remaining,
                        kwargs, _resumed_processors(row.lp, row.committed),
                        row.tc))
        if mark_rebuilt:
            st.rebuilt.add(uid)
        done.append(uid)
    gen._unprocessed_sequences[:0] = entries
    for uid in done:
        row = st.ledger[uid]
        _log.warning("[tick-guard] row %s retired and requeued: replaying "
                     "%d prompt + %d delivered tokens", uid,
                     len(row.prompt_ids), len(row.committed))
    return done


def _replay_kwargs(gen, uid, row):
    """The row's prompt kwargs for its replay. The ledger keeps the
    prompt's, so a later requeue extends from them again."""
    from .replay_prompt import replay_prompt_kwargs

    if not row.committed or not row.kwargs \
            or row.kwargs.get("inputs_embeds") is None:
        return row.kwargs
    embed = getattr(gen, "_kq_embed_text", None)
    if embed is None:
        raise ValueError("no text embedder on the generator")
    settings = (getattr(gen, "_row_settings", None) or {}).get(uid)
    return replay_prompt_kwargs(
        row.kwargs, len(row.prompt_ids), row.committed,
        lambda ids: embed(ids, settings), getattr(gen, "model", None))


def _requeue_rows(gen, st: _TickState, uids) -> None:
    """Requeue rows the caller took out of the engine, failing each when
    the requeue itself throws."""
    if not uids:
        return
    try:
        _requeue(gen, st, uids)
    except Exception as e:
        # The rows are out of the engine, and the governor drops whatever
        # escapes its tick: fail them here, so their clients hear of it.
        _log.error("[tick-guard] requeue of %s failed", list(uids),
                   exc_info=True)
        gone = set(uids)
        gen._unprocessed_sequences[:] = [
            q for q in gen._unprocessed_sequences if q[0] not in gone]
        for uid in uids:
            st.rebuilt.discard(uid)
            _fail_row_permanently(gen, st, uid, f"requeue failed: {e}",
                                  remove=False)


def _rebuild_row(gen, st: _TickState, uid, err: str = "", *,
                 strike: bool = False) -> bool:
    """Take ``uid`` out and requeue it as itself. ``strike`` is the
    guard's own repeat failure, and ``err`` its error: a removal that
    stays refused then drops the batch and rebuilds its rows together.
    Any other caller (the governor's retire, which passes over rows that
    cannot replay) leaves every row decoding then, and samples again.
    Returns whether the row left the engine."""
    removed, swept = _take_out_or_drop(gen, st, uid, keep_out=False)
    if removed is _DROPPED:
        return True  # every row, this one too, requeued with the engine
    if removed is _STAYS and not strike:
        return False
    if removed is _STAYS:
        # The pool refuses even the filter: the batch goes without one,
        # and its rows are rebuilt together, so a repeat sheds a row.
        rest = [u for u in _drop_decode_batch(gen) if u != uid]
        _rebuild_group(gen, st, [uid] + rest, err)
        return True
    _requeue_rows(gen, st, [uid] + swept)
    return True


def _largest(st: _TickState, uids):
    """The largest of ``uids`` by prompt plus delivered tokens, ranked as
    ``_pick_victim`` ranks."""
    rows = []
    for uid in uids:
        row = st.ledger.get(uid)
        size = len(row.prompt_ids) + len(row.committed) if row else 0
        rows.append((size, uid))
    rows.sort(reverse=True)
    if len(rows) > 1 and rows[0][1] == st.last_victim \
            and rows[1][0] == rows[0][0]:
        return rows[1][1]
    return rows[0][1]


def _rebuild_group(
    gen, st: _TickState, uids, err: str, *, mark_rebuilt: bool = True
) -> list:
    """Requeue rows the caller took out of the engine together. When some
    were rebuilt before, the largest of those fails for good and the rest
    requeue, so each repeat failure sheds one row. Returns the uids
    requeued."""
    uids = list(dict.fromkeys(uids))
    if mark_rebuilt:
        again = [u for u in uids if u in st.rebuilt]
        if again:
            victim = _largest(st, again)
            st.last_victim = victim
            _fail_row_permanently(gen, st, victim, err, remove=False)
            uids.remove(victim)
    return _requeue(gen, st, uids, mark_rebuilt=mark_rebuilt)


def _drop_prompt_batch(gen, e: BaseException) -> None:
    """Take the prompt batch out of the engine and give back the prefix
    blocks it held, as its own error path does."""
    from gmlx.cache.kv_cache import release_prompt_cache

    pb = getattr(gen, "_prompt_batch", None)
    if pb is not None:
        pb._apc_harvest_enabled = False
        try:
            pb._release_apc_meta_blocks()
        except Exception:
            _log.warning("[tick-guard] prompt batch APC release failed",
                         exc_info=True)
        pb._apc_meta = []
        release_prompt_cache(getattr(pb, "prompt_cache", None))
        pb.prompt_cache = []
        gen._prompt_batch = None
    meta = getattr(e, "_kq_prefill_meta", None) or []
    apc = getattr(gen, "apc_manager", None)
    if apc is not None:
        for m in meta:
            if m is not None:
                try:
                    apc.release(m.get("apc_blocks", []))
                except Exception:
                    _log.warning("[tick-guard] APC release failed",
                                 exc_info=True)


def _rebuild_broken(
    gen,
    st: _TickState,
    e: BaseException,
    *,
    mark_rebuilt: bool = True,
    fail_victim=None,
) -> bool:
    """Rebuild the rows the failed tick marked broken: decode rows whose
    state a retry would reuse wrongly, and the rows of the prefill arm.
    When ``fail_victim`` is set, fail that row permanently instead of
    requeueing it. Returns True when the tick marked any."""
    decode = list(getattr(e, "_kq_broken", ()))
    prefill = getattr(e, "_kq_prefill_broken", None)
    if not decode and prefill is None:
        return False
    gb = gen._generation_batch
    swept = []
    if getattr(gb, "_kq_extending", False) or getattr(gb, "_kq_torn", False):
        # extend threw half way, or a layer's filter did: the batch's
        # fields disagree, so no filter can run on it. Every row in it is
        # marked; drop it whole.
        gen._kq_empty_generation_batch()
    else:
        from gmlx.cache.snapshot import retirement_blocked

        decode_order = list(decode)
        if fail_victim is not None and fail_victim in decode_order:
            decode_order.remove(fail_victim)
            decode_order.insert(0, fail_victim)
        leave_victim = (fail_victim,) if fail_victim is not None else ()
        for i, uid in enumerate(decode_order):
            is_victim = fail_victim is not None and uid == fail_victim
            prior = [u for u in decode_order[:i] if u != fail_victim]
            if is_victim:
                with retirement_blocked():
                    removed, out = _take_out_or_drop(
                        gen,
                        st,
                        uid,
                        keep_out=True,
                        carry=e,
                        also=prior,
                        leave=leave_victim,
                    )
            else:
                removed, out = _take_out_or_drop(
                    gen,
                    st,
                    uid,
                    keep_out=False,
                    carry=e,
                    also=prior,
                    leave=leave_victim,
                )
            if removed is _DROPPED:
                if fail_victim is not None:
                    _fail_row_permanently(
                        gen, st, fail_victim, str(e), remove=False
                    )
                return True  # every row requeued with the engine
            if removed is _STAYS:
                # Refused through every retry: the row and every marked
                # row after it leave with the batch.
                out = _drop_decode_batch(gen)
            if out:
                # The batch went whole; the marked rows still in it are
                # rebuilt with the group, the rest requeue as themselves.
                swept = [u for u in out if u not in decode_order]
                break
    if prefill is not None:
        # Explicit prefill-guard failure (already at min step with no real
        # free memory): only fail permanently when a single prompt runs alone.
        # For a multi-row prompt batch, pause pauseable newer rows (with a
        # non-zero KV reservation and retry strike cap) and retry one row solo.
        if getattr(e, "_kq_prefill_fail", False):
            pb_before = getattr(gen, "_prompt_batch", None)
            pb_kv = 0.0
            if pb_before is not None:
                pc = getattr(pb_before, "prompt_cache", None)
                if pc is not None:
                    try:
                        from gmlx.cache.kv_cache import cache_nbytes

                        pb_kv = float(cache_nbytes(pc))
                    except Exception:
                        pb_kv = 0.0
            _drop_prompt_batch(gen, e)
            uids_unique = [u for u in dict.fromkeys(prefill) if u in st.ledger]
            if len(uids_unique) > 1:
                ordered = sorted(
                    uids_unique,
                    key=lambda u: (
                        st.ledger[u].admitted_seq if u in st.ledger else 0
                    ),
                )
                per_row_est = max(pb_kv / len(ordered), float(1 << 30))
                unpauseable = [
                    u for u in ordered if not can_pause(gen, st, u, count_skip=True)
                ]
                pauseable = [u for u in ordered if u not in unpauseable]
                to_fail = list(unpauseable)
                if not pauseable:
                    for uid in to_fail:
                        st.prefill_step_caps.pop(uid, None)
                        st.prefill_peer_reclaim_stage.pop(uid, None)
                        _set_model_step_cap(gen, uid, None)
                        _fail_row_permanently(gen, st, uid, str(e), remove=False)
                    _requeue_rows(gen, st, swept)
                    return True
                survivor = pauseable[0]
                to_pause = []
                for u in pauseable[1:]:
                    if st.prefill_split_strikes.get(u, 0) >= 1:
                        to_fail.append(u)
                    else:
                        to_pause.append(u)
                now = time.monotonic()
                for uid in to_pause:
                    if uid in st.ledger:
                        st.prefill_split_strikes[uid] = (
                            st.prefill_split_strikes.get(uid, 0) + 1
                        )
                        st.resumed_uids.discard(uid)
                        st.resumed_reserved_bytes.pop(uid, None)
                        st.paused.append((uid, None, now, per_row_est))
                        _pause_mark(gen, uid, count_pause=True)
                for uid in to_fail:
                    st.prefill_step_caps.pop(uid, None)
                    st.prefill_peer_reclaim_stage.pop(uid, None)
                    _set_model_step_cap(gen, uid, None)
                    _fail_row_permanently(gen, st, uid, str(e), remove=False)
                st.resumed_uids.add(survivor)
                st.resumed_reserved_bytes[survivor] = per_row_est
                st.solo_retry_uid = survivor
                _requeue(gen, st, [survivor], mark_rebuilt=True)
                _requeue_rows(gen, st, swept)
                _log.warning(
                    "[tick-guard] multi-row prefill out of room: paused %d, "
                    "failed %d unpauseable/repeat prompt(s), retrying row %s alone",
                    len(to_pause),
                    len(to_fail),
                    survivor,
                )
                return True
            for uid in uids_unique:
                st.prefill_step_caps.pop(uid, None)
                st.prefill_peer_reclaim_stage.pop(uid, None)
                _set_model_step_cap(gen, uid, None)
                _fail_row_permanently(gen, st, uid, str(e), remove=False)
            _requeue_rows(gen, st, swept)
            return True
        if _is_prefill_no_room(e):
            pb = getattr(gen, "_prompt_batch", None)
            min_step = max(1, int(os.environ.get("GMLX_PREFILL_MIN_STEP", "256") or 256))
            raw_caps = [st.prefill_step_caps.get(u) for u in prefill
                        if st.prefill_step_caps.get(u)]
            cur_step = (min(raw_caps) if raw_caps else
                        getattr(pb, "_kq_prefill_step_cap", None)
                        or getattr(pb, "prefill_step_size", None)
                        or 2048)
            cur_step = int(cur_step)
            _drop_prompt_batch(gen, e)
            from gmlx.memory import reclaim as _mem_reclaim

            split = _mem_reclaim.split_of(getattr(gen, "model", None))
            peer_reclaim = (
                getattr(split, "reclaim_peers", None)
                if split is not None
                else None
            )
            want_peer = int(max(512 * (1 << 20), getattr(e, "need_bytes", 0) or 0))
            uids_unique = list(dict.fromkeys(prefill))
            if cur_step <= min_step:
                # Before failing at min_step, ask followers to run Steps c and d
                # in order (only after the coordinator has shrunk the chunk).
                if callable(peer_reclaim):
                    tried = min(
                        (st.prefill_peer_reclaim_stage.get(u, 0) for u in uids_unique),
                        default=0,
                    )
                    freed_peer = 0
                    if tried < 1:
                        try:
                            rc = peer_reclaim(want_peer, ["c"], reason="prefill_no_room")
                            if isinstance(rc, tuple) and len(rc) == 2:
                                freed_peer = int(rc[0] or 0) + int(rc[1] or 0)
                            elif isinstance(rc, dict):
                                freed_peer = int(rc.get("freed_bytes", 0) or 0) + int(
                                    rc.get("pending_bytes", 0) or 0
                                )
                            else:
                                freed_peer = int(rc or 0)
                        except Exception:
                            freed_peer = 0
                        for u in uids_unique:
                            st.prefill_peer_reclaim_stage[u] = 1
                        if freed_peer > 0:
                            done = _requeue(gen, st, uids_unique, mark_rebuilt=False)
                            _requeue_rows(gen, st, swept)
                            _log.warning(
                                "[tick-guard] follower E_NO_ROOM at %d-token chunk; "
                                "remote Step c freed %.2f GB, retrying %d row(s)",
                                cur_step,
                                freed_peer / 1e9,
                                len(done),
                            )
                            return True
                        tried = 1
                    if tried < 2:
                        try:
                            rd = peer_reclaim(want_peer, ["d"], reason="prefill_no_room")
                            if isinstance(rd, tuple) and len(rd) == 2:
                                freed_peer = int(rd[0] or 0) + int(rd[1] or 0)
                            elif isinstance(rd, dict):
                                freed_peer = int(rd.get("freed_bytes", 0) or 0) + int(
                                    rd.get("pending_bytes", 0) or 0
                                )
                            else:
                                freed_peer = int(rd or 0)
                        except Exception:
                            freed_peer = 0
                        for u in uids_unique:
                            st.prefill_peer_reclaim_stage[u] = 2
                        if freed_peer > 0:
                            done = _requeue(gen, st, uids_unique, mark_rebuilt=False)
                            _requeue_rows(gen, st, swept)
                            _log.warning(
                                "[tick-guard] follower E_NO_ROOM at %d-token chunk; "
                                "remote Step d freed %.2f GB, retrying %d row(s)",
                                cur_step,
                                freed_peer / 1e9,
                                len(done),
                            )
                            return True
                for uid in uids_unique:
                    st.prefill_step_caps.pop(uid, None)
                    st.prefill_peer_reclaim_stage.pop(uid, None)
                    _set_model_step_cap(gen, uid, None)
                    _fail_row_permanently(
                        gen, st, uid,
                        f"follower out of room even at {cur_step}-token chunk: {e}",
                        remove=False)
                _requeue_rows(gen, st, swept)
                return True
            next_step = max(min_step, cur_step // 2)
            if callable(peer_reclaim) and next_step <= 512:
                tried = min(
                    (st.prefill_peer_reclaim_stage.get(u, 0) for u in uids_unique),
                    default=0,
                )
                if tried < 1:
                    try:
                        peer_reclaim(want_peer, ["c"], reason="prefill_no_room")
                    except Exception:
                        _log.debug(
                            "[tick-guard] remote Step c during shrink failed",
                            exc_info=True,
                        )
                    for u in uids_unique:
                        st.prefill_peer_reclaim_stage[u] = 1
            for uid in uids_unique:
                st.prefill_step_caps[uid] = next_step
                _set_model_step_cap(gen, uid, next_step)
            done = _requeue(gen, st, uids_unique,
                            mark_rebuilt=False)
            _requeue_rows(gen, st, swept)
            _log.warning("[tick-guard] follower E_NO_ROOM during prefill. "
                         "Retrying %d row(s) with %d-token chunks",
                         len(done), next_step)
            return True
        _drop_prompt_batch(gen, e)
    group = list(dict.fromkeys(decode + list(prefill or ())))
    if fail_victim is not None and fail_victim in group:
        group.remove(fail_victim)
        _fail_row_permanently(gen, st, fail_victim, str(e), remove=False)
    done = _rebuild_group(
        gen, st, group, str(e), mark_rebuilt=mark_rebuilt
    )
    _requeue_rows(gen, st, swept)
    _log.warning("[tick-guard] rebuilt %d row(s) whose engine state cannot "
                 "resume", len(done))
    return True


def _drop_decode_batch(gen) -> list:
    """Take the decode batch out of the engine without evaluating or
    filtering it. Returns the uids it served that had not finished."""
    from gmlx.cache.kv_cache import release_prompt_cache

    gb = gen._generation_batch
    if hasattr(gb, "_finished") and hasattr(gb, "_all_uids"):
        uids = [u for u, done in zip(gb._all_uids, gb._finished) if not done]
        for other in getattr(gb, "_pending_injections", None) or ():
            uids += list(getattr(other, "_all_uids", ()))
            release_prompt_cache(getattr(other, "prompt_cache", None))
        gb._pending_injections = []
        injections = getattr(getattr(gb, "model", None),
                             "_generator_injections", None)
        if injections:
            for inj in injections:
                if isinstance(inj, dict):
                    release_prompt_cache(inj.get("prompt_cache"))
            injections.clear()
        gb._finished = [True] * len(gb._finished)
        gb._refresh_uids()
        release = getattr(gb, "_kq_release_heavy_state", None)
        if release is not None:
            release()
        else:
            rounds, gb._rounds_iter = getattr(gb, "_rounds_iter", None), None
            if rounds is not None:
                try:
                    rounds.close()
                except Exception:
                    _log.warning("[tick-guard] rounds close failed",
                                 exc_info=True)
            release_prompt_cache(getattr(gb, "prompt_cache", None))
    else:
        uids = list(getattr(gb, "uids", ()))
        release_prompt_cache(getattr(gb, "prompt_cache", None))
    gen._kq_empty_generation_batch()
    return uids


def _drop_engine(gen, st: _TickState, e: BaseException, leave=(),
                 also=()) -> None:
    """A command buffer failed: nothing the engine holds is valid, nor
    what the window's stores wrote. Drop the decode and prompt batches
    without evaluating them, take back the window's stores, and requeue
    every row from what it delivered, with the rows ``also`` names and
    except the rows ``leave`` names."""
    from gmlx.cache.snapshot import retirement_blocked

    pb = getattr(gen, "_prompt_batch", None)
    with retirement_blocked():
        uids = _drop_decode_batch(gen)
        if pb is not None:
            uids += list(getattr(pb, "uids", ()))
        uids += list(getattr(e, "_kq_prefill_broken", ()))
        # A row the failed tick finished has left the batch, and its finish
        # is dropped with the salvage.
        uids += [r.uid for r in getattr(e, "_kq_salvage", ())
                 if getattr(r, "uid", None) in st.ledger]
        _drop_prompt_batch(gen, e)
    evicted = 0
    evict = getattr(getattr(gen, "apc_manager", None), "kq_evict", None)
    if evict is not None:
        try:
            evicted = evict(st.ticks - 1, owner=pb)
        except Exception:
            _log.warning("[tick-guard] APC window eviction failed",
                         exc_info=True)
    kv_pool = getattr(gen, "kv_pool", None)
    if kv_pool is not None:
        from gmlx.cache.page_pool import iter_pools

        for p in iter_pools(kv_pool):
            drain = getattr(p, "drain", None)
            if callable(drain):
                try:
                    drain()
                except Exception:
                    _log.warning("[tick-guard] kv_pool drain failed", exc_info=True)
    uids = [u for u in dict.fromkeys(uids + list(also)) if u not in leave]
    st.prefill_step_caps.clear()
    st.prefill_peer_reclaim_stage.clear()
    st.solo_retry_uid = None
    _clear_model_step_caps(gen)
    done = _rebuild_group(gen, st, uids, str(e))
    _log.warning("[tick-guard] command buffer failure: requeued %d row(s), "
                 "evicted %d APC entries stored since tick %d", len(done),
                 evicted, st.ticks - 1)


def _contain_fault(st: _TickState, e: RuntimeError) -> bool:
    """A non-memory command buffer failure. Contain the first one, since a
    driver hiccup should not take the server down, and let a second one
    through: reclaiming buffers cannot fix a fault in the work itself, so
    retrying past that only hides the kernel bug behind a wedged loop.
    Returns True when the tick was contained."""
    from gmlx.eval_guard import drain_for

    st.fault_streak += 1
    if st.fault_streak < 2:
        _log.error("[tick-guard] GPU fault, not a memory error, containing "
                   "one retry: %s", str(e).splitlines()[0][:200])
        drain_for("engine-tick")
        mx.clear_cache()
        return True
    _log.error("[tick-guard] GPU fault repeated; not containing it, because "
               "reclaiming memory cannot fix a fault in the submitted work: "
               "%s", str(e).splitlines()[0][:200])
    return False


def _contain(gen, st: _TickState, e: RuntimeError) -> None:
    from gmlx.eval_guard import drain_for

    st.fail_streak += 1
    _log.warning("[tick-guard] engine tick memory error (streak %d): %s",
                 st.fail_streak, str(e).splitlines()[0][:200])
    drain_for("engine-tick")
    ctx_limit = _is_paged_context_limit(e)
    cap_limit = _is_paged_capacity_limit(e)
    if (
        not cap_limit
        and not getattr(e, "_kq_prefill_fail", False)
        and not _is_prefill_no_room(e)
    ):
        try:
            from gmlx.memory.policy import on_oom as _mem_on_oom

            _mem_on_oom(gen)
        except Exception:
            _log.debug("[tick-guard] memory on_oom failed", exc_info=True)
            mx.clear_cache()
    else:
        mx.clear_cache()
    if is_command_buffer_failure(e):
        _drop_engine(gen, st, e)
        return  # every row is requeued; no victim on this strike
    if cap_limit:
        decode_b = list(getattr(e, "_kq_broken", ()) or ())
        prefill_b = list(getattr(e, "_kq_prefill_broken", ()) or ())
        cands = list(dict.fromkeys([*prefill_b, *decode_b]))
        limit_kind = "context" if ctx_limit else "capacity"
        if cands:
            if ctx_limit:
                culprits = _pick_context_limit_uids(gen, st, cands)
            else:
                dense_only = getattr(gen, "_kq_dense_only_uids", None) or ()
                prefill_eff = [
                    u for u in dict.fromkeys(prefill_b) if u not in dense_only
                ]
                pick_pool = (
                    prefill_eff
                    if prefill_eff
                    else [u for u in cands if u not in dense_only]
                    or list(dict.fromkeys(prefill_b))
                    or cands
                )
                culprits = [_largest(st, pick_pool)]
            newly_dense = _mark_dense_only(gen, culprits)
            if newly_dense:
                st.fail_streak = 0
                _log.warning(
                    "[tick-guard] paged %s limit hit; switching %s to "
                    "dense cache on replay",
                    limit_kind,
                    sorted(newly_dense),
                )
                _rebuild_broken(gen, st, e, mark_rebuilt=False)
                return
            victim = _largest(st, culprits)
            st.last_victim = victim
            _rebuild_broken(
                gen, st, e, mark_rebuilt=False, fail_victim=victim
            )
            return
        live_uids = [u for u, _nt in _live_decode_rows(gen)]
        if ctx_limit:
            culprits = _pick_context_limit_uids(gen, st, live_uids)
        else:
            dense_only = getattr(gen, "_kq_dense_only_uids", None) or ()
            live_eff = [
                u for u in dict.fromkeys(live_uids) if u not in dense_only
            ] or list(dict.fromkeys(live_uids))
            culprits = [_largest(st, live_eff)] if live_eff else []
        if not culprits:
            victim = _pick_victim(gen, st)
            culprits = [victim] if victim is not None else []
        if not culprits:
            _log.error(
                "[tick-guard] paged %s limit with no removable row", limit_kind
            )
            return
        newly_dense = _mark_dense_only(gen, culprits)
        if not newly_dense:
            victim = _largest(st, culprits)
            st.last_victim = victim
            _fail_row_permanently(gen, st, victim, str(e), strike=True)
            return
        st.fail_streak = 0
        _log.warning(
            "[tick-guard] paged %s limit hit; isolating %s for dense "
            "replay",
            limit_kind,
            sorted(newly_dense),
        )
        swept_all: list = []
        removed_uids: list = []
        for uid in culprits:
            if uid in swept_all:
                continue
            removed, swept = _take_out_or_drop(
                gen,
                st,
                uid,
                keep_out=False,
                also=removed_uids + swept_all,
            )
            if removed is _DROPPED:
                return
            if removed is _STAYS:
                rest = [u for u in _drop_decode_batch(gen) if u != uid]
                _requeue(
                    gen,
                    st,
                    list(
                        dict.fromkeys([*removed_uids, *swept_all, uid, *rest])
                    ),
                    mark_rebuilt=False,
                )
                return
            removed_uids.append(uid)
            swept_all.extend(swept)
        requeue_uids = list(dict.fromkeys(removed_uids + swept_all))
        if requeue_uids:
            _requeue(gen, st, requeue_uids, mark_rebuilt=False)
        return
    if _rebuild_broken(gen, st, e):
        return  # those rows' memory is freed; no victim on this strike
    if st.fail_streak < 2:
        return  # pool reclaimed; the serve loop retries the tick
    victim = _pick_victim(gen, st)
    if victim is None:
        _log.error("[tick-guard] repeat failure with no removable row")
        return
    st.last_victim = victim
    if victim in st.rebuilt:
        _fail_row_permanently(gen, st, victim, str(e), strike=True)
    else:
        _rebuild_row(gen, st, victim, str(e), strike=True)


def _harvest_responses(st: _TickState, generation_responses, gen=None) -> None:
    for r in generation_responses:
        row = st.ledger.get(getattr(r, "uid", None))
        if row is None:
            continue
        tok = getattr(r, "token", None)
        if tok is not None:
            row.committed.append(tok)
        if getattr(r, "finish_reason", None):
            st.ledger.pop(r.uid, None)
            st.rebuilt.discard(r.uid)
            st.resumed_uids.discard(r.uid)
            st.resumed_reserved_bytes.pop(r.uid, None)
            if st.solo_retry_uid == r.uid:
                st.solo_retry_uid = None
            st.prefill_split_strikes.pop(r.uid, None)
            st.speech_skipped_uids.discard(r.uid)
            st.prefill_step_caps.pop(r.uid, None)
            st.prefill_peer_reclaim_stage.pop(r.uid, None)
            if st.paused:
                kept = collections.deque(p for p in st.paused if p[0] != r.uid)
                if len(kept) != len(st.paused):
                    st.paused = kept
                    _pause_unmark(gen, r.uid)
            if gen is not None:
                _set_model_step_cap(gen, r.uid, None)
                _clear_dense_only(gen, r.uid)


def _install_store_owner(cls) -> None:
    """A prompt batch's APC stores belong to it, so dropping it after a
    command buffer failure takes them back whatever their tick."""
    for name in ("prompt_step", "generate"):
        orig = getattr(cls, name)
        if wrapped_with(orig, _INSTALLED_FLAG):
            continue

        def owned(self, *a, _orig=orig, _name=name, **k):
            scope = getattr(getattr(self, "_apc_manager", None), "kq_scope",
                            None)
            if scope is None:
                out = _orig(self, *a, **k)
            else:
                with scope(self):
                    out = _orig(self, *a, **k)
            if _name == "prompt_step":
                # After the chunk's forward: the batch still holds its rows.
                _inject_in_prefill()
            return out

        setattr(owned, _INSTALLED_FLAG, True)
        setattr(cls, name, link(owned, orig))


def install_tick_guard() -> bool:
    """Wrap BatchGenerator._next outermost. Idempotent."""
    if os.environ.get("GMLX_TICK_GUARD", "1") == "0":
        return False
    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    if wrapped_with(_ar.BatchGenerator._next, _INSTALLED_FLAG):
        return True
    _orig = _ar.BatchGenerator._next

    def _guarded_next(self, **kwargs):
        st = _state(self)
        st.ticks += 1
        _harvest_pending(self, st)
        pb = getattr(self, "_prompt_batch", None)
        if pb is not None and st.prefill_step_caps:
            caps = [st.prefill_step_caps[u]
                    for u in (getattr(pb, "uids", ()) or ())
                    if u in st.prefill_step_caps]
            if caps:
                pb._kq_prefill_step_cap = min(caps)
        mark = getattr(getattr(self, "apc_manager", None), "kq_mark_tick", None)
        if mark is not None:
            mark(st.ticks, getattr(self, "_prompt_batch", None))
        try:
            _maybe_inject(self, st)
            out = _orig(self, **kwargs)
            _inject_after_decode(st, out)
        except RuntimeError as e:
            if is_gpu_fault(e):
                if not _contain_fault(st, e):
                    raise
                _drop_engine(self, st, e)
                contained = [], []
            else:
                if not is_memory_error(e):
                    raise
                # A refusal ran no work, so what the tick computed goes
                # out, and a rebuild below replays after it.
                saved = (list(getattr(e, "_kq_salvage", ()))
                         if is_allocator_refusal(e) else [])
                _harvest_responses(st, saved, self)
                _contain(self, st, e)
                contained = [], saved
        else:
            st.fail_streak = 0
            st.fault_streak = 0
            _harvest_responses(st, out[1], self)
            return out
        # The error's frames held the batches the guard dropped, and they
        # are gone only out here.
        gc.collect()
        return contained

    setattr(_guarded_next, _INSTALLED_FLAG, True)
    _ar.BatchGenerator._next = link(_guarded_next, _orig)
    _install_store_owner(_ar.PromptProcessingBatch)
    _log.info("engine tick guard installed")
    return True
