"""Short-lived rows on checkpoint-tier models.

A row is short-lived when its client capped its reply at
``_SHORT_LIMIT`` tokens or fewer and its prompt is at most ``_SHORT_CAP``
tokens. A missing cap, the server default and a profile value never
count. A gen-args transform (``serve.patches.sampling``) marks the
request, and ``RowSettings.short_lived`` carries the mark to the row.

On a model whose prompt cache runs the checkpoint tier, a short-lived
row makes no prompt cache lookup and stores nothing: a record holds the
whole recurrent state at any prompt length, and these rows are rarely
extended. On a layout with recurrent state, short-lived rows that are
text-only, with no drafter and no kvarn KV, also prefill together: ``admit_group`` moves up to
``min(saved width, free slots)`` of them to the head of the pending list,
and the admission sites slice pending by ``admit_width``. Every other row
prefills alone, as before. Block-tier and exact-tier models keep their
admission unchanged.
"""

from __future__ import annotations

import os

from .batch_rows import batch_rows

_SHORT_LIMIT = 16
_SHORT_CAP = 128  # must stay under GMLX_APC_FRESH_MIN (fresh_gate)
_COLD_GROUP_CAP = 512


def _cold_group_enabled() -> bool:
    return os.environ.get("GMLX_COLD_PREFILL_GROUP", "1") != "0"


def _cold_group_cap() -> int:
    try:
        return max(0, int(os.environ.get("GMLX_COLD_PREFILL_MAX_TOKENS",
                                         str(_COLD_GROUP_CAP))))
    except ValueError:
        return _COLD_GROUP_CAP


def client_short_lived(client_set: bool, max_tokens) -> bool:
    """Whether a request whose client set its output cap (``client_set``)
    and whose final cap is ``max_tokens`` is short-lived."""
    return (client_set and isinstance(max_tokens, int)
            and not isinstance(max_tokens, bool)
            and max_tokens <= _SHORT_LIMIT)


def is_short_lived(gen, seq) -> bool:
    """Whether pending ``seq`` is a short-lived row on a checkpoint-tier
    generator without a drafter."""
    if not getattr(gen, "_kq_ckpt_tier", False):
        return False
    if getattr(gen, "draft_model", None) is not None:
        return False
    settings = (getattr(gen, "_row_settings", None) or {}).get(seq[0])
    if settings is None or not getattr(settings, "short_lived", False):
        return False
    try:
        return len(seq[1]) <= _SHORT_CAP
    except TypeError:
        return False


def mark_short_meta(gen, sequences, apc_meta) -> None:
    """Mark the cold meta of each short-lived row in ``sequences``."""
    if not apc_meta or not getattr(gen, "_kq_ckpt_tier", False):
        return
    for meta, seq in zip(apc_meta, sequences):
        if meta is not None and is_short_lived(gen, seq):
            meta["short_lived"] = True


def all_short_lived(apc_meta) -> bool:
    """Whether every row of a prompt batch's meta is short-lived."""
    return bool(apc_meta) and all(
        m is not None and m.get("short_lived") for m in apc_meta)


def _media_ids(gen) -> set:
    ids = getattr(gen, "_kq_short_media_ids", None)
    if ids is None:
        from gmlx.spec.mtp_prefill import media_token_ids

        ids = gen._kq_short_media_ids = media_token_ids(
            getattr(gen, "model", None))
    return ids


def _text_only(gen, seq) -> bool:
    from gmlx.spec.mtp_prefill import row_carries_media

    kwargs = seq[3] or {}
    deltas = kwargs.get("rope_deltas")
    if deltas is not None:
        import mlx.core as mx

        if bool(mx.any(mx.array(deltas) != 0).item()):
            return False
    ids = seq[1]
    if not isinstance(ids, list):
        ids = ids.tolist()
    return not row_carries_media(kwargs, ids, _media_ids(gen))


def _eligible(gen, seq) -> bool:
    if not is_short_lived(gen, seq):
        return False
    if getattr(gen, "kv_quant_scheme", None) == "kvarn":
        return False
    settings = gen._row_settings[seq[0]]
    if getattr(settings, "speech", None) is not None:
        return False
    try:
        return _text_only(gen, seq)
    except Exception:
        return False


def _cold_eligible(gen, seq, cap: int) -> bool:
    """Whether ``seq`` is a non-short-lived, text-only, cold row eligible to
    join a contiguous FCFS cold prefill burst."""
    if getattr(gen, "draft_model", None) is not None:
        return False
    if getattr(gen, "kv_quant_scheme", None) == "kvarn":
        return False
    if is_short_lived(gen, seq):
        return False
    settings = (getattr(gen, "_row_settings", None) or {}).get(seq[0])
    if settings is not None and getattr(settings, "speech", None) is not None:
        return False
    try:
        n_toks = len(seq[1])
    except TypeError:
        return False
    if n_toks <= 0 or n_toks > cap:
        return False
    try:
        if not _text_only(gen, seq):
            return False
    except Exception:
        return False
    manager = getattr(gen, "apc_manager", None)
    if manager is not None:
        # Warm checkpoint/prefix hits always prefill alone so they restore.
        try:
            from gmlx.cache.fresh_gate import _covered_len
            from gmlx.cache.snapshot import ckpt_peek

            extra = (gen._apc_extra_hash(seq[3] or {})
                     if hasattr(gen, "_apc_extra_hash") else 0)
            # Only treat a substantial warm in-memory prefix as a warm restore
            # worth serializing at B=1; for prompts within the <= 512 cold cap,
            # batched GPU prefill is faster than serial disk skeleton restores
            # or a tiny shared chat header.
            warm_floor = min(64, (n_toks + 1) // 2)
            if ckpt_peek(manager, seq[1], extra_hash=extra) >= warm_floor:
                return False
            bs = int(getattr(manager, "block_size", 0) or 0)
            if bs > 0 and _covered_len(manager, seq[1], extra) >= max(bs, warm_floor):
                return False
        except Exception:
            return False
    return True


def _cold_burst_count(gen, pending, width: int) -> int:
    """Length of the contiguous FCFS cold burst at the head of ``pending``."""
    if width <= 1 or len(pending) < 2 or not _cold_group_enabled():
        return 1
    cap = _cold_group_cap()
    if cap <= 0 or not _cold_eligible(gen, pending[0], cap):
        return 1
    step_limit = int(getattr(gen, "prefill_step_size", 0) or 0)
    max_len = len(pending[0][1])
    count = 1
    limit = min(width, len(pending))
    for i in range(1, limit):
        seq = pending[i]
        if not _cold_eligible(gen, seq, cap):
            break
        cand_max = max(max_len, len(seq[1]))
        if step_limit > 0 and (count + 1) * cand_max > step_limit:
            break
        max_len = cand_max
        count += 1
    return count


def admit_group(gen) -> int | None:
    """Form this tick's group on a checkpoint-tier (or clamped-width)
    generator and return its size, or None when the generator keeps its
    stock admission.

    On a checkpoint-tier generator: short-lived heads group up to
    ``min(_kq_short_group_width, free slots)`` eligible short-lived rows in
    arrival order. A non-short-lived head keeps strict FCFS order and groups
    only a contiguous run of cold, text-only prompts within the cold-burst
    cap so warm APC hits still restore alone. Off the checkpoint tier, only
    a generator whose ``prefill_batch_size`` was clamped to 1 with no APC
    manager groups contiguous cold bursts. The size is kept for
    ``admit_width`` until the next call."""
    ckpt_tier = bool(getattr(gen, "_kq_ckpt_tier", False))
    clamped_cold = (not ckpt_tier
                    and bool(getattr(gen, "_kq_pbs_clamped", False))
                    and int(getattr(gen, "prefill_batch_size", 0) or 0) <= 1
                    and getattr(gen, "apc_manager", None) is None)
    if not ckpt_tier and not clamped_cold:
        if getattr(gen, "_kq_admit_n", None) is not None:
            gen._kq_admit_n = None
        return None
    gen._kq_admit_n = None
    pending = gen._unprocessed_sequences
    if not pending or getattr(gen, "_prompt_batch", None) is not None:
        return None
    free = gen.completion_batch_size - batch_rows(gen)
    if free < 1:
        return None
    width = min(int(getattr(gen, "_kq_short_group_width", 1) or 1), free)
    if width <= 1:
        gen._kq_admit_n = 1
        return 1
    if ckpt_tier and _eligible(gen, pending[0]):
        snap = list(pending)
        picked = [0]
        for i in range(1, len(snap)):
            if len(picked) == width:
                break
            if _eligible(gen, snap[i]):
                picked.append(i)
        if picked[-1] != len(picked) - 1:
            chosen = set(picked)
            # Only the rows seen here move; a row appended meanwhile stays last.
            pending[:len(snap)] = ([snap[i] for i in picked]
                                   + [s for i, s in enumerate(snap)
                                      if i not in chosen])
        gen._kq_admit_n = len(picked)
        return len(picked)
    # Cold bursts can fill up to free decode slots (not capped at default pbs=8
    # when GMLX_DECODE_BATCH=16), bounded by prefill_step_size inside _cold_burst_count.
    cold_width = min(int(gen.completion_batch_size), free)
    n_cold = _cold_burst_count(gen, pending, cold_width)
    gen._kq_admit_n = n_cold
    return n_cold


def admit_width(gen) -> int:
    """Rows the admission sites take from the head of pending this tick."""
    k = getattr(gen, "_kq_admit_n", None)
    return gen.prefill_batch_size if k is None else k
