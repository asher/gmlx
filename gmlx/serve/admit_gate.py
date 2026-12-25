"""Memory-headroom gate on serve admission (GMLX_ADMIT_HEADROOM).

Before the stock admission arm of ``BatchGenerator._next`` forms a prompt
batch, the gate checks the paused-request barrier and projects the bytes the
candidate rows would commit (``gmlx.memory.policy.project_admission``) against
measured free headroom. While the projection does not fit, the pending list is
hidden for that tick so decode runs unpaced. The request is never failed: it
keeps its queue position and retries next tick while SSE keepalives keep the
stream open.

Two rules prevent deadlock:
- An idle server (no live decode rows) admits immediately to make progress.
- A request deferred past ``GMLX_ADMIT_DEFER_MAX_S`` admits one row per tick
  after running Step a (cheap buffer cache and peer snapshot reclaim).
The paused-request barrier overrides ``GMLX_ADMIT_DEFER_MAX_S`` so new
arrivals cannot starve rows paused for memory.

Knobs:
    GMLX_ADMIT_HEADROOM=0       kill switch, checked at install
    GMLX_ADMIT_DEFER_MAX_S      defer ceiling, admit one row per tick past it
                                (default 60)
"""

from __future__ import annotations

import logging
import os
import time

from gmlx.upstream.patching import link, wrapped_with

from .batch_rows import batch_rows
from .short_rows import admit_group, admit_width

_log = logging.getLogger(__name__)

_INSTALLED_FLAG = "_kq_gguf_admit_headroom"
_LOG_EVERY_S = 5.0
_MAX_TICK_CREDIT_S = 1.0
_SHORTFALL_RETRY_S = 1.0

# Server-wide gate counters for /v1/metrics. A deferral counts once per
# request group entering the deferred state, not per declined tick.
_DEFERRALS = 0
_LAST_DEFER = ""


def admit_stats() -> dict:
    return {"deferrals": _DEFERRALS,
            "last_defer_reason": _LAST_DEFER or None}


def _defer_max_s() -> float:
    try:
        return float(os.environ.get("GMLX_ADMIT_DEFER_MAX_S", "60"))
    except ValueError:
        return 60.0


def _candidate_uids(gen) -> list:
    cbs = getattr(gen, "completion_batch_size", None)
    cap = (max(0, cbs - batch_rows(gen)) if cbs is not None
           else len(gen._unprocessed_sequences))
    n = min(admit_width(gen), cap, len(gen._unprocessed_sequences))
    return [s[0] for s in gen._unprocessed_sequences[:n]]


def _prune_state(gen, pending_uids) -> None:
    deferred = getattr(gen, "_kq_admit_deferred_s", None)
    if deferred:
        for uid in [u for u in deferred if u not in pending_uids]:
            del deferred[uid]


def _note_decline(gen, uids, now: float) -> None:
    deferred = getattr(gen, "_kq_admit_deferred_s", None)
    if deferred is None:
        deferred = gen._kq_admit_deferred_s = {}
    last = getattr(gen, "_kq_admit_last_decline", 0.0)
    credit = min(max(now - last, 0.0), _MAX_TICK_CREDIT_S) if last else 0.0
    for uid in uids:
        deferred[uid] = deferred.get(uid, 0.0) + credit
    gen._kq_admit_last_decline = now


def _should_decline(gen) -> bool:
    """Decide this tick. Runs only when the stock body could form a prompt
    batch; otherwise the gate is not the reason anyone waits."""
    pending = gen._unprocessed_sequences
    if not pending or gen._prompt_batch is not None:
        return False
    num_to_add = gen.completion_batch_size - batch_rows(gen)
    if num_to_add <= 0:
        return False
    admit_group(gen)

    global _DEFERRALS, _LAST_DEFER
    from gmlx.memory import reclaim as _reclaim
    from gmlx.memory.policy import (
        admission_slack_bytes,
        cover_admission_shortfall,
        paused_barrier_holds,
        project_admission,
    )
    from gmlx.serve import tick_guard as _tg

    # Solo retry prompt split from a failing multi-row prompt batch always runs
    # alone, even when paused_count() == 0 or another resumed row is queued.
    st_tg = getattr(gen, "_kq_tick_guard", None)
    solo_uid = getattr(st_tg, "solo_retry_uid", None) if st_tg is not None else None
    if solo_uid is not None and any(s[0] == solo_uid for s in pending):
        gen._kq_admit_resumed_only = True
        gen._kq_admit_barrier_uids = None
        return False

    cands_uids = _candidate_uids(gen)
    if paused_barrier_holds(gen, cands_uids):
        if any(_tg.is_resumed(gen, u) for u in cands_uids):
            gen._kq_admit_resumed_only = True
            gen._kq_admit_barrier_uids = None
            return False
        _LAST_DEFER = "requests paused for memory; holding new arrivals"
        key = frozenset(cands_uids)
        if getattr(gen, "_kq_admit_barrier_uids", None) != key:
            gen._kq_admit_barrier_uids = key
            _DEFERRALS += 1
        return True
    gen._kq_admit_barrier_uids = None

    if batch_rows(gen) == 0:
        return False

    uids = cands_uids
    _prune_state(gen, {s[0] for s in pending})
    now = time.perf_counter()
    deferred = getattr(gen, "_kq_admit_deferred_s", {})
    cands = pending[: len(uids)]

    from gmlx.stream.table_hold import Held

    tables = Held()
    verdict = project_admission(gen, cands)
    if verdict is None:
        _log_admit(gen, uids, deferred)
        return False
    projected, headroom, parts = verdict
    tables = tables | Held()
    peer = _short_peer(verdict)
    waiting_async = False
    if peer is not None:
        projected, headroom, parts = peer
    elif _fits_with_tables(projected, headroom, tables):
        gen._kq_admit_reclaim_uids = None
        _log_admit(gen, uids, deferred)
        return False
    elif projected > headroom:
        cand_key = frozenset(uids)
        prev_uids = getattr(gen, "_kq_admit_reclaim_uids", None)
        prev_at = float(getattr(gen, "_kq_admit_reclaim_at", 0.0) or 0.0)
        due = prev_uids != cand_key or (now - prev_at) >= _SHORTFALL_RETRY_S
        if due:
            short = max(0.0, float(projected - headroom))
            slack = float(admission_slack_bytes(gen, len(cands)) or 0.0)
            made_progress, waiting_async = cover_admission_shortfall(
                gen, short, slack
            )
            gen._kq_admit_reclaim_uids = cand_key
            gen._kq_admit_reclaim_at = now
            if made_progress and not waiting_async:
                verdict2 = project_admission(gen, cands)
                if verdict2 is not None and _short_peer(verdict2) is None:
                    p2, h2, parts = verdict2
                    if _fits_with_tables(p2, h2, tables | Held()):
                        gen._kq_admit_reclaim_uids = None
                        _log_admit(gen, uids, deferred)
                        return False
                    projected, headroom = p2, h2

    waited = max((deferred.get(u, 0.0) for u in uids), default=0.0)
    if waited > _defer_max_s():
        if peer is None:
            short = int(max(64e6, projected - headroom))
            _reclaim.run_step_a(short, include_arena=False)
        gen._kq_admit_ceiling_tick = True
        _log.warning(
            "[admit] defer ceiling %.0fs hit: admitting one row past "
            "ceiling uid=%s (%s; projected %.1f GB > headroom %.1f GB; "
            "%d more candidates re-project next tick)",
            _defer_max_s(), uids[0] if uids else None, parts,
            projected / 1e9, headroom / 1e9, max(0, len(uids) - 1))
        return False

    first = any(u not in deferred for u in uids)
    _note_decline(gen, uids, now)
    from gmlx.stream.table_hold import dropping

    if peer is None and dropping():
        _LAST_DEFER = ("a lookup table another model holds in memory is "
                       "dropped at its next step")
    else:
        _LAST_DEFER = (f"projected {projected / 1e9:.1f} GB ({parts}) > "
                       f"headroom {headroom / 1e9:.1f} GB")
    if first:
        _DEFERRALS += 1
    last_log = getattr(gen, "_kq_admit_last_log", 0.0)
    if first or now - last_log > _LOG_EVERY_S:
        gen._kq_admit_last_log = now
        _log.info(
            "[admit] deferred uid=%s: %s; waiting=%d, decoding=%d",
            uids, _LAST_DEFER, len(pending), batch_rows(gen))
    return True


def _short_peer(verdict):
    """The ``(projected, headroom, parts)`` of the follower of a split
    model that has no room for its share of the join, or None."""
    peer = getattr(verdict, "peer", None)
    return peer if peer is not None and peer[0] > peer[1] else None


def _fits_with_tables(projected: float, headroom: float, tables) -> bool:
    """Whether a join of ``projected`` fits ``headroom``, which counts
    ``tables`` (a ``table_hold.Held`` read before it) as room."""
    if projected > headroom:
        return False
    from gmlx.stream.table_hold import dropping, reclaim_held_tables

    want = int(projected - (headroom - tables.nbytes))
    if want <= 0:
        return True
    ask = want - tables.freed() - dropping(mine=True)
    if ask > 0:
        reclaim_held_tables(ask, wait=False)
    return tables.freed() >= want


def _log_admit(gen, uids, deferred) -> None:
    waited = {u: deferred[u] for u in uids if u in deferred}
    gen._kq_admit_announce = waited or None


def _log_taken(gen, waited) -> None:
    pending = {s[0] for s in gen._unprocessed_sequences}
    taken = [u for u in waited if u not in pending]
    if taken:
        _log.info("[admit] admitting uid=%s after %.1fs deferred",
                  taken, max(waited[u] for u in taken))


def _one_row_next(gen, orig_next, kwargs):
    """Run one tick with pending trimmed to the head row (defer-ceiling
    admission)."""
    stash_pending = gen._unprocessed_sequences
    head = stash_pending[0]
    gen._unprocessed_sequences = [head]
    try:
        return orig_next(gen, **kwargs)
    finally:
        leftover = gen._unprocessed_sequences
        gen._unprocessed_sequences = stash_pending
        if not any(s is head for s in leftover):
            stash_pending.pop(0)
        arrived = [s for s in leftover if s is not head]
        if arrived:
            stash_pending.extend(arrived)


def _resumed_only_next(gen, orig_next, kwargs):
    """Run ``orig_next`` with only resumed rows visible, keeping non-resumed
    new arrivals stashed behind the paused barrier. If a solo retry prompt is
    pending, admit only that one row."""
    from gmlx.serve import tick_guard as _tg

    stash_pending = gen._unprocessed_sequences
    st = getattr(gen, "_kq_tick_guard", None)
    solo_uid = getattr(st, "solo_retry_uid", None) if st is not None else None
    resumed = [s for s in stash_pending if _tg.is_resumed(gen, s[0])]
    if solo_uid is not None:
        solo_entries = [s for s in resumed if s[0] == solo_uid]
        if solo_entries:
            resumed = solo_entries[:1]
    resumed_set = {id(s) for s in resumed}
    held = [s for s in stash_pending if id(s) not in resumed_set]
    if not resumed:
        return orig_next(gen, **kwargs)
    gen._unprocessed_sequences = list(resumed)
    try:
        return orig_next(gen, **kwargs)
    finally:
        leftover = gen._unprocessed_sequences
        resumed_ids = {id(s) for s in resumed}
        ledger = st.ledger if st is not None else {}
        priority = [
            s
            for s in leftover
            if id(s) in resumed_ids
            or _tg.is_resumed(gen, s[0])
            or s[0] in ledger
        ]
        priority_ids = {id(s) for s in priority}
        arrived = [s for s in leftover if id(s) not in priority_ids]
        stash_pending[:] = priority + held + arrived
        gen._unprocessed_sequences = stash_pending


def install_admit_headroom_gate() -> None:
    """Gate prompt-batch formation on projected memory headroom.

    Late-bound monkeypatch on ``BatchGenerator._next``; idempotent via a flag
    attribute, env kill switch checked at install. Must install after
    ``install_decode_priority_sched``.
    """
    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    if wrapped_with(_ar.BatchGenerator._next, _INSTALLED_FLAG):
        return
    if os.environ.get("GMLX_ADMIT_HEADROOM", "1") == "0":
        return

    _orig_next = _ar.BatchGenerator._next

    def _gated_next(self, **kwargs):
        self._kq_admit_announce = None
        try:
            decline = _should_decline(self)
        except Exception:
            _log.warning("admit gate decision failed; admitting",
                         exc_info=True)
            decline = False
        ceiling = getattr(self, "_kq_admit_ceiling_tick", False)
        if ceiling:
            self._kq_admit_ceiling_tick = False
        resumed_only = getattr(self, "_kq_admit_resumed_only", False)
        if resumed_only:
            self._kq_admit_resumed_only = False
        if not decline:
            if resumed_only:
                return _resumed_only_next(self, _orig_next, kwargs)
            if ceiling and len(self._unprocessed_sequences) > 1:
                return _one_row_next(self, _orig_next, kwargs)
            out = _orig_next(self, **kwargs)
            if self._kq_admit_announce:
                _log_taken(self, self._kq_admit_announce)
            return out
        stash_pending = self._unprocessed_sequences
        self._unprocessed_sequences = []
        self._kq_admit_holding = True
        try:
            return _orig_next(self, **kwargs)
        finally:
            self._kq_admit_holding = False
            arrived = self._unprocessed_sequences
            self._unprocessed_sequences = stash_pending
            if arrived:
                stash_pending.extend(arrived)

    setattr(_gated_next, _INSTALLED_FLAG, True)
    _ar.BatchGenerator._next = link(_gated_next, _orig_next)
    _log.info("admission headroom gate installed")
