"""Memory-headroom gate on serve admission (GMLX_ADMIT_HEADROOM).

No knob setting should be able to kill the server. Under decode-heavy
pacing a burst of concurrent requests on a near-RAM-size model can run
the box past the Metal working set mid-decode and the process dies with
an Insufficient Memory abort; the queued requests themselves hold almost
nothing, so the exposure is the moment a prompt batch is formed and its
KV plus prefill transient are committed on top of the live batch.

The gate sits exactly there: before the stock admission arm of
``BatchGenerator._next`` forms a prompt batch, it projects the bytes the
candidate rows would commit (server_memory.project_admission) against
the measured free headroom (prefill_decay.headroom_bytes). While the
projection does not fit, the pending list is hidden for that tick with
the same stash-and-restore the pacer uses, so the stock body runs decode
and never forms the batch. The request is never failed: it keeps its
queue position and is retried next tick; from the client it is a longer
time to first token, which the SSE keepalive already covers.

Two rules keep it from deadlocking. With no live decode rows and no
prompt batch in flight, admitting is the only way to make progress, so
the gate never declines an idle server. And a request deferred longer
than GMLX_ADMIT_DEFER_MAX_S seconds is admitted anyway, loudly: a gate
that silently holds a request forever is a worse failure than the one it
prevents. That blind admission is one row per tick, not a full prompt
batch: the ceiling tick trims the pending list to its head row, and the
rest re-project next tick, so past-ceiling admission stays serialized
for as long as the projection keeps failing.

Before it declines, the gate has the governor evict what the join is
over the governed budget: the bytes this Mac holds for other Macs of a
cluster first, then the prompt cache pool, the coldest blocks first,
then a drafter's prefix layer (governor.cover_admission_shortfall), and
admits on the same tick when that covers it. All of them are plain
active memory to the budget, so full caches would otherwise defer every
join. Caches that cannot cover the whole shortfall together are left
alone and the deferral above stands. When the bytes come back only as a
peer's segment finishes its teardown, the join defers until it does and
is admitted on the governor's measure on the pass after; the gate passes
the governor the join's uids, and clears that wait once one of them is
admitted or none is still queued.

A split model's join also runs on its followers. The projection prices
each follower's share against that follower's last reported headroom
plus its reported evictable peer snapshot bytes, and a join the tightest
follower has no room for defers before the governor is asked: local
model or non-split evictions do not free follower room, though dropping
prefix entries holding remote snapshots on this Mac can free those
snapshots. The deferral line names that follower and its price, and past
the ceiling the handoff sheds here only when this Mac's own projection
is short too, over its working set or its governed budget. When a
request reaches the follower and hits its headroom limit, the follower
tries to evict landed peer snapshots before answering ``E_NO_ROOM``,
which arrives as ``ClusterNoRoomError`` (a ``ClusterMemoryError``
subclass). The tick guard contains a clean prefill-arm ``E_NO_ROOM`` to
the joining row(s) without dropping live decode rows, while a
decode-step or mid-extend refusal drops and replays the engine.

The projection is conservative in one direction by design: a finished
batch that has not yet released its footprint makes measured headroom
look smaller than it will be, which biases toward deferring. That is the
safe side, not a bug.

State lives on the generator under ``_kq_admit_`` attributes (the
``_kq_`` convention), read by auto pacing through getattr defaults:
``_kq_admit_deferred_s`` maps uid to cumulative seconds declined by the
gate, and ``_kq_admit_last_decline`` stamps the most recent declined
tick.

Install after the pacer (install_decode_priority_sched) so this wrapper
runs outside it: on a declined tick the pacer sees no prefill work and
passes straight through, decode runs unpaced while admission waits, and
``_kq_admit_holding`` has the pacer count that decode toward the next
chunk, so the join is not paced again once the gate lets it through. The
pacer may still hold a join for the rest of what it owes, so the
admitting line is logged only once the tick has taken the join. Both
wrappers merge-never-clobber the pending list on restore, so an insert
from a handler thread mid-call survives one stash nested in the other.

Knobs:
    GMLX_ADMIT_HEADROOM=0       kill switch, checked at install
    GMLX_ADMIT_RESERVE_GB       headroom held back beyond the projection
                                    (server_memory; default
                                    max(2, 0.05 x working set))
    GMLX_ADMIT_DEFER_MAX_S      defer ceiling, admit one row blind per
                                    tick past it (default 60)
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
    cap = max(0, cbs - batch_rows(gen)) if cbs is not None else len(gen._unprocessed_sequences)
    n = min(admit_width(gen), cap, len(gen._unprocessed_sequences))
    return [s[0] for s in gen._unprocessed_sequences[:n]]


def _prune_state(gen, pending_uids) -> None:
    from gmlx.memory.policy import shortfall_join_queued

    shortfall_join_queued(gen, pending_uids)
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
    """Decide this tick. Runs only when the stock body could actually form
    a prompt batch; otherwise the gate is not the reason anyone waits and
    it must not charge deferred time."""
    pending = gen._unprocessed_sequences
    if not pending or gen._prompt_batch is not None:
        return False
    num_to_add = gen.completion_batch_size - batch_rows(gen)
    if num_to_add <= 0:
        return False
    # Before any pricing: the group is what the stock body takes.
    admit_group(gen)
    # Starvation prevention: while any request is paused for memory, hold all
    # new arriving requests (overriding GMLX_ADMIT_DEFER_MAX_S) while
    # allowing rows resumed from st.paused to enter without non-resumed rows
    # piggybacking into the same prompt batch.
    global _DEFERRALS, _LAST_DEFER
    from gmlx.memory.policy import paused_barrier_holds
    from gmlx.serve import tick_guard as _tg

    # Solo retry prompt split from a failing multi-row prompt batch always runs
    # alone, even when paused_count() == 0 or another resumed row is also queued.
    st_tg = getattr(gen, "_kq_tick_guard", None)
    solo_uid = getattr(st_tg, "solo_retry_uid", None) if st_tg is not None else None
    if solo_uid is not None and any(s[0] == solo_uid for s in pending):
        gen._kq_admit_resumed_only = True
        gen._kq_admit_barrier_uids = None
        return False

    cands_uids = _candidate_uids(gen)
    if paused_barrier_holds(gen, cands_uids):
        if any(_tg.is_resumed(gen, u) for u in cands_uids):
            # Admitting resumed rows only: skip projection on blocked new
            # arrivals so they cannot stall or clear shortfall state.
            gen._kq_admit_resumed_only = True
            gen._kq_admit_barrier_uids = None
            return False
        else:
            _LAST_DEFER = "requests paused for memory; holding new arrivals"
            key = frozenset(cands_uids)
            if getattr(gen, "_kq_admit_barrier_uids", None) != key:
                gen._kq_admit_barrier_uids = key
                _DEFERRALS += 1
            return True
    else:
        gen._kq_admit_barrier_uids = None
    # Nothing to wait for: admitting is the only way to make progress.
    if batch_rows(gen) == 0:
        _price_lone_join(gen)
        # The join admits alone: a wait for peer bytes and their booking
        # end with it, as on the admitting line.
        from gmlx.memory.policy import shortfall_join_admitted

        shortfall_join_admitted(gen, _candidate_uids(gen))
        return False

    uids = _candidate_uids(gen)
    _prune_state(gen, {s[0] for s in pending})
    now = time.perf_counter()
    deferred = getattr(gen, "_kq_admit_deferred_s", {})

    from gmlx.memory.policy import admission_hold_reason
    from gmlx.memory.policy import project_admission

    cands = pending[: len(uids)]
    hold = admission_hold_reason(gen)
    peer = None
    waiting_peer = False
    if hold:
        projected, headroom, parts = 0.0, 0.0, hold
        if _evict_shortfall_held(gen, cands):
            _log_admit(gen, uids, deferred)
            return False
    else:
        from gmlx.stream.table_hold import Held

        # The tables the headroom counts as room, read before it: the
        # shortfall's cover may ask for them before the fit is judged.
        tables = Held()
        verdict = project_admission(gen, cands)
        if verdict is None:
            # No basis to project (nothing measured yet): admit. The
            # first request on a freshly loaded model cannot be the one
            # that exhausts a box sized for the model.
            _log_admit(gen, uids, deferred)
            return False
        projected, headroom, parts = verdict
        # A holder that took its first step since that read is in the
        # headroom too: the tables of both reads stand.
        tables = tables | Held()
        # A follower of a split model with no room for its share (including
        # its reported evictable peer snapshots) declines before the governor
        # runs: evicting local models here does not free follower room, though
        # dropping coordinator prefix entries can free remote snapshots.
        peer = _short_peer(verdict)
        if peer is not None:
            here = projected
            here_fits = projected <= headroom
            projected, headroom, parts = peer
        # A join over the governed budget takes its shortfall from the
        # prompt cache pool first, also when it fits the working set: the
        # governor would hold every join behind it. When cover started an
        # async peer-segment teardown for this join, defer until it lands
        # rather than falling through to _fits_with_tables.
        else:
            from gmlx.memory.policy import shortfall_waiting

            if _evict_shortfall(gen, cands, projected):
                _log_admit(gen, uids, deferred)
                return False
            waiting_peer = shortfall_waiting(gen, uids)
            if not waiting_peer and _fits_with_tables(projected, headroom, tables):
                _log_admit(gen, uids, deferred)
                return False

    waited = max((deferred.get(u, 0.0) for u in uids), default=0.0)
    if waited > _defer_max_s():
        # Past the ceiling the gate no longer admits blind: the governor
        # sheds first (registered-cache evict + pool reclaim), then the
        # admit lands into recovered headroom. Admission is still one
        # row, not a full prompt batch: flag the tick so the wrapper
        # trims pending to the head row, and the rest re-project next
        # tick (admitting one by one only while the projection fails).
        from gmlx.memory.policy import admission_over_budget, make_room_for_admission

        # Only for this Mac's own shortfall, over the working set or the
        # governed budget: a short follower's is not this Mac's to shed
        # for.
        if (hold or peer is None or not here_fits
                or admission_over_budget(gen, here)):
            try:
                make_room_for_admission(gen)
            except Exception:
                _log.warning("[admit] ceiling handoff shed failed",
                             exc_info=True)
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

    if hold:
        _LAST_DEFER = hold
    elif waiting_peer and projected <= headroom:
        _LAST_DEFER = (f"waiting for peer teardown to cover governed shortfall "
                       f"(projected {projected / 1e9:.1f} GB, {parts})")
    elif peer is None and dropping():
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


def _price_lone_join(gen) -> None:
    """Project the join an idle server admits without a decision: the
    projection's stamp is what the governor charges a deep prefill with
    while it runs alone."""
    from gmlx.memory.policy import project_admission

    try:
        project_admission(
            gen, gen._unprocessed_sequences[:len(_candidate_uids(gen))])
    except Exception:
        _log.debug("[admit] lone join projection failed", exc_info=True)


def _short_peer(verdict):
    """The ``(projected, headroom, parts)`` of the follower of a split
    model that has no room for its share of the join, or None."""
    peer = getattr(verdict, "peer", None)
    return peer if peer is not None and peer[0] > peer[1] else None


def _fits_with_tables(projected: float, headroom: float, tables) -> bool:
    """Whether a join of ``projected`` fits the ``headroom``, which counts
    ``tables`` (a ``table_hold.Held`` read before it) as room. A join that
    fits only in their room asks for their drop without waiting, and
    waits for a later tick: the model's running rows go on decoding while
    the holder's worker reaches its next step boundary. A drop this
    worker asked for already gives its room first, and only the rest asks
    for another table."""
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


def _evict_shortfall(gen, cands, projected: float) -> bool:
    """Have the governor evict what the join is over budget from the
    prompt cache pool and the drafter's prefix layer. True when the join
    then fits."""
    from gmlx.memory.policy import cover_admission_shortfall, shortfall_eviction_due
    from gmlx.memory.policy import admission_slack_bytes

    if not shortfall_eviction_due(gen, [s[0] for s in cands]):
        return False
    return cover_admission_shortfall(
        gen, projected, admission_slack_bytes(gen, len(cands)),
        [s[0] for s in cands])


def _evict_shortfall_held(gen, cands) -> bool:
    """The same under a yellow hold, where the gate does not project. A
    join still held keeps the stamp of its last projection, so the
    governor's charge for it ages as it does today."""
    from gmlx.memory.policy import shortfall_eviction_due
    from gmlx.memory.policy import project_admission

    if not shortfall_eviction_due(gen, [s[0] for s in cands]):
        return False
    stamp = getattr(gen, "_kq_admit_last_projection", None)
    verdict = project_admission(gen, cands)
    if (verdict is not None and _short_peer(verdict) is None
            and _evict_shortfall(gen, cands, verdict[0])):
        return True
    gen._kq_admit_last_projection = stamp
    return False


def _log_admit(gen, uids, deferred) -> None:
    """Mark deferred candidates for the admitting line, which the wrapper
    logs once the tick has taken them (_log_taken). The pacer inside the
    gate can still hold a join the gate lets through. A join the governor
    held for a peer's teardown no longer waits for it."""
    from gmlx.memory.policy import shortfall_join_admitted

    shortfall_join_admitted(gen, uids)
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
    blind admission). The stock body sees a one-row pending list, so the
    blind prompt batch is one row instead of up to prefill_batch_size
    rows; the trimmed rows keep their queue positions and re-project
    next tick. Same merge-never-clobber restore as the decline path:
    an insert() from a handler thread mid-call lands at the tail."""
    stash_pending = gen._unprocessed_sequences
    head = stash_pending[0]
    gen._unprocessed_sequences = [head]
    try:
        return orig_next(gen, **kwargs)
    finally:
        leftover = gen._unprocessed_sequences
        gen._unprocessed_sequences = stash_pending
        if not any(s is head for s in leftover):
            stash_pending.pop(0)  # the stock body consumed the head row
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

    Late-bound monkeypatch on ``BatchGenerator._next``, same pattern as
    the apc_pooling gates: idempotent via a flag attribute, env kill
    switch checked at install, and the per-tick decision wrapped so a
    probe failure degrades to stock admission rather than a crash. Must
    install after install_decode_priority_sched (see module docstring).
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
        # The pacer inside counts this tick's decode toward the next chunk.
        self._kq_admit_holding = True
        try:
            return _orig_next(self, **kwargs)
        finally:
            self._kq_admit_holding = False
            # insert() may have appended to (or rebound) the temp list
            # from a handler thread mid-call; merge, never clobber.
            arrived = self._unprocessed_sequences
            self._unprocessed_sequences = stash_pending
            if arrived:
                stash_pending.extend(arrived)

    setattr(_gated_next, _INSTALLED_FLAG, True)
    _ar.BatchGenerator._next = link(_gated_next, _orig_next)
    _log.info("admission headroom gate installed")
