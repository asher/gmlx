"""Checkpoint-tier arming, exact anchors, and the plain ckpt decode path.

Split out of ``gmlx.spec.engine``; the engine keeps the L1 view, layout
probes, and env flags these helpers read.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import types
from collections.abc import Callable
from typing import Any

from gmlx.cache.media_salt import as_salt
from gmlx.envflags import env_int
from gmlx.spec.engine import (
    _L1View,
    _SPEC_APC_DISABLED,
    _SPEC_APC_RETIRE_DISABLED,
    _SPEC_APC_SIDECAR_DISABLED,
    _bind_l1_view,
    _ckpt_active,
    _ckpt_layout_for,
    _ckpt_layout_live,
    _live_kv_quant_config,
    _trim_prompt_columns,
)
from gmlx.upstream.patching import link, wrapped_with

_log = logging.getLogger(__name__)


def _ckpt_live_ok(batch, block_size: int) -> bool:
    """Whether the checkpoint tier can store this batch's live cache.

    The model-level probe reads an unconverted ``make_cache``, but a
    request can run on layer types the tier has no tag for, such as the
    affine-quantized layers of ``--kv-bits``. Such a batch is not armed,
    stores nothing and logs the reason once per model, so the zero-stores
    tripwire does not fire for it."""
    from gmlx.spec.engine import _LAYOUT_UNSUPPORTED
    if _ckpt_layout_live(batch, block_size) != _LAYOUT_UNSUPPORTED:
        return True
    batch._apc_harvest_enabled = False
    from gmlx.cache.kv_policy import note_once
    if note_once(batch.model, "ckpt-live-layout"):
        kinds = sorted({type(c).__name__
                        for c in getattr(batch, "prompt_cache", None) or ()})
        quantized = any("Quantized" in k for k in kinds)
        _log.warning(
            "APC ckpt tier off for this model: its cache layers (%s) %s, "
            "so no prompt prefix is cached.%s", ", ".join(kinds),
            ("are affine-quantized by --kv-bits" if quantized
             else "have a type the checkpoint tier cannot store"),
            (" --kv-quant-scheme kvarn quantizes the cache and keeps "
             "prompt caching." if quantized else ""))
    return False


def l1_peek(batch, manager, mode, floor: int) -> int:
    """The deepest checkpoint record past ``floor`` that
    _l1_lookup_and_arm_store would restore for this batch, or 0. A dry
    run: same salt, layout and guards as the lookup, nothing assembled."""
    bs = int(manager.block_size)
    if not (_ckpt_active(batch.model, mode, bs) and _ckpt_live_ok(batch, bs)):
        return 0
    view: Any = _L1View(batch.model, manager, mode)
    ids_list = [int(t) for t in batch._mtp_full_input_ids[0].tolist()]
    cold = (getattr(batch, "_apc_meta", None) or [None])[0]
    if isinstance(cold, dict) and "extra_hash" in cold:
        extra_hash = as_salt(cold["extra_hash"])
    else:
        extra_hash = view._apc_extra_hash(batch._prompt_kwargs or {})
    from gmlx.cache.snapshot import ckpt_peek

    p = ckpt_peek(
        manager, ids_list, extra_hash=extra_hash,
        min_prefix_tokens=max(int(floor),
                              view._apc_safe_prefix_lookup_min(ids_list)),
        layout=_ckpt_layout_live(batch, bs))
    if p > floor and view._apc_suffix_is_text_only(ids_list, p):
        return int(p)
    return 0


# Drafter seeds a manager keeps beside its retire records
# (GMLX_SPEC_APC_LONGER): each is the packed target hidden of the last
# rows of one finished request.
_TAIL_SEEDS = 4


def tail_seed_store(manager, ids, extra_hash, hidden) -> None:
    """Keep ``hidden`` (1, rows, width), the target hidden of the last
    ``rows`` positions of ``ids``, for the request that restores exactly
    ``ids`` from the shared cache."""
    seeds = getattr(manager, "_kq_tail_seeds", None)
    if seeds is None:
        seeds = manager._kq_tail_seeds = {}
    key = (as_salt(extra_hash), tuple(int(t) for t in ids))
    seeds.pop(key, None)
    seeds[key] = hidden
    while len(seeds) > _TAIL_SEEDS:
        seeds.pop(next(iter(seeds)))


def tail_seed_lookup(manager, ids, extra_hash):
    """The hidden ``tail_seed_store`` kept for exactly ``ids``, or None."""
    seeds = getattr(manager, "_kq_tail_seeds", None)
    if not seeds:
        return None
    key = (as_salt(extra_hash), tuple(int(t) for t in ids))
    hidden = seeds.pop(key, None)
    if hidden is not None:
        seeds[key] = hidden
    return hidden


def _maybe_detach_force_dense_warm(batch, manager, warm):
    """Detach paged warm caches and stamp _kq_force_dense when the target batch
    was forced dense (over-length or kv_pool=None on a pool-backed manager)."""
    from gmlx._vendor.mlx_vlm.generate import ar as _ar_mod

    batch_force_dense = bool(getattr(batch, "_kq_force_dense", False)) or (
        getattr(batch, "_kv_pool", None) is None
        and getattr(manager, "kv_pool", None) is not None
        and not _ar_mod._has_paged_cache_entry(batch.prompt_cache)
    )
    if not batch_force_dense:
        return warm
    if _ar_mod._has_paged_cache_entry(warm):
        from gmlx.cache.kv_cache import release_prompt_cache

        old_warm = warm
        try:
            dense_warm = [
                _ar_mod._detach_paged_cache_entry(c) for c in old_warm
            ]
        except BaseException:
            release_prompt_cache(old_warm)
            raise
        release_prompt_cache(old_warm, exclude=dense_warm)
        warm = dense_warm
    _ar_mod._mark_force_dense(warm)
    return warm


def _l1_lookup_and_arm_store(batch, manager, mode, l0_prefix) -> int:
    """Consult the shared APCManager below L0 and arm the stock post-prefill
    store (mid-prefill exact checkpoints + post-prefill exact store / block
    harvest, all owned by stock ``PromptProcessingBatch.generate``) by
    populating ``_apc_manager`` / ``_apc_mode`` / ``_apc_meta``.

    Returns the restored L1 prefix length (0 on miss, or when L0 already
    restored -- L0 carries full-prompt hidden and is always preferred).

    ``meta["prefix_len"]`` stays 0 by design: the owned prefill keeps
    ``_processed_prompt_columns`` in absolute token space (it trims
    ``_input_ids`` in place, unlike stock warm batches which are constructed
    with suffix-only rows), and ``_row_real_tokens_processed`` -- which gates
    the mid-prefill checkpoint store -- is only correct in that space with a
    zero meta prefix. The one cost is that a block-tier harvest re-walks
    restored prefix blocks, but ``store_kv_blocks`` dedups by hash chain
    (acquire+release of existing blocks, no data copies).
    """
    # The lookup helpers are grafted onto _L1View at bind time.
    view: Any = _L1View(batch.model, manager, mode)
    ids_list = [int(t) for t in batch._mtp_full_input_ids[0].tolist()]
    prompt_kwargs = batch._prompt_kwargs or {}
    cold = (getattr(batch, "_apc_meta", None) or [None])[0]
    if isinstance(cold, dict) and "extra_hash" in cold:
        # The stock merge drops `_apc_semantic_hash` from the batch kwargs
        # and the server never forwards pixel_values, so a salt computed
        # from them misses the image, tenant and LoRA salt. The cold meta
        # holds the row's salt; the stock helpers read it back from
        # `_apc_semantic_hash`.
        extra_hash = as_salt(cold["extra_hash"])
        prompt_kwargs = {**prompt_kwargs, "_apc_semantic_hash": extra_hash}
    else:
        extra_hash = view._apc_extra_hash(prompt_kwargs)
    ckpt = _ckpt_active(batch.model, mode, int(manager.block_size))
    # A ckpt model whose live cache the tier cannot store caches nothing:
    # its exact-tier stores stay off, as on every ckpt model.
    ckpt_off = ckpt and not _ckpt_live_ok(batch, int(manager.block_size))
    ckpt = ckpt and not ckpt_off
    held_blocks: list[Any] = []
    l1_prefix = 0
    warm = None
    blocks: list[Any] = []
    cw = None
    aw = None
    side = None
    install_warm = False
    prefix_len = 0
    tier = "exact"
    prev_manager = getattr(batch, "_apc_manager", None)
    prev_mode = getattr(batch, "_apc_mode", None)
    prev_anchor_armed = getattr(batch, "_kq_anchor_armed", False)
    try:
        if l0_prefix == 0 and len(ids_list) >= 2:
            pick = view._apc_pick_for((0, ids_list, 0, prompt_kwargs, None, None))
            # Same trivial-pick floor as the admission wrapper: a sub-block
            # exact restore saves nothing and its nonzero l1_prefix would skip
            # the L0 hidden store for this request.
            if (pick is not None and not pick.get("matched_blocks")
                    and 0 < int(pick.get("prefix_len") or 0)
                    < int(manager.block_size)):
                old_pick, pick = pick, None
                if old_pick.get("warm_cache") is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(old_pick["warm_cache"])
            if pick is not None:
                warm = pick.get("warm_cache")
                blocks = list(pick.get("matched_blocks") or ())
                prefix_len = int(pick.get("prefix_len") or 0)
                extra_hash = as_salt(pick.get("extra_hash", extra_hash))
                if warm is None and blocks:
                    from gmlx._vendor.mlx_vlm import apc as _apc

                    warm = _apc.make_warm_kv_cache(
                        blocks, min_capacity_tokens=len(ids_list) + 1
                    )
                    tier = "block"
            if ckpt:
                # Checkpoint tier: the longest salted sidecar + block chain
                # wins only when strictly longer than the exact-tier pick.
                # Media guards mirror the stock exact probe.
                from gmlx.cache.snapshot import ckpt_lookup
                min_p = max(prefix_len,
                            view._apc_safe_prefix_lookup_min(ids_list))
                cw, cp = ckpt_lookup(
                    manager,
                    ids_list,
                    extra_hash=extra_hash,
                    min_prefix_tokens=min_p,
                    layout=_ckpt_layout_live(batch, int(manager.block_size)),
                )
                if (
                    cw is not None
                    and cp > prefix_len
                    and view._apc_suffix_is_text_only(ids_list, cp)
                ):
                    if blocks:
                        b_rel, blocks = blocks, []
                        manager.release(b_rel)
                    if warm is not None and warm is not cw:
                        from gmlx.cache.kv_cache import release_prompt_cache

                        w_rel, warm = warm, None
                        release_prompt_cache(w_rel, exclude=cw)
                    warm, cw, prefix_len, tier = cw, None, cp, "ckpt"
                elif cw is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    cw_rel, cw = cw, None
                    release_prompt_cache(cw_rel)
            elif mode == "exact" and not ckpt_off:
                # Exact-tier anchor: the shared-system-prefix clone in the
                # gmlx anchor LRU wins only when strictly longer than the
                # stock exact pick. Media guards mirror the stock probe.
                from gmlx.cache.snapshot import anchor_exact_lookup
                min_p = max(prefix_len,
                            view._apc_safe_prefix_lookup_min(ids_list))
                aw, ap = anchor_exact_lookup(
                    manager, ids_list, extra_hash=extra_hash,
                    min_prefix_tokens=min_p)
                if (aw is not None and ap > prefix_len
                        and view._apc_suffix_is_text_only(ids_list, ap)):
                    if blocks:
                        b_rel, blocks = blocks, []
                        manager.release(b_rel)
                    if warm is not None and warm is not aw:
                        from gmlx.cache.kv_cache import release_prompt_cache

                        w_rel, warm = warm, None
                        release_prompt_cache(w_rel, exclude=aw)
                    warm, aw, prefix_len, tier = aw, None, ap, "anchor"
                elif aw is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    aw_rel, aw = aw, None
                    release_prompt_cache(aw_rel)
            if warm and 0 < prefix_len < len(ids_list) and tier in (
                    "exact", "anchor"):
                # Same batch-aware merge admission applies to its picks: raw
                # exact/anchor clones carry single-row leaves (left_padding
                # None, scalar offsets) and crash the batch cache classes'
                # update path (mx.depends on a None) when the suffix forwards.
                # The merged row must also carry the live batch layer types, or
                # it cannot join a batch. The merge keeps a packed row packed,
                # and kv_quant_config converts a float row to the live packed
                # types. With no live config (MTP batches run float KV under
                # uniform KV_BITS), packed rows from the B=1 round recover to
                # float first.
                # A cold B=1 batch on single-stream caches (the owned MTP
                # build) takes the clone as it is: the classes of its own
                # prefill, which a model whose caches refuse batching (Hy4)
                # needs, and its drafter's taps read.
                from gmlx._vendor.mlx_vlm import apc as _apc
                cfg = _live_kv_quant_config(batch.model)
                if cfg is None:
                    from gmlx.spec.kv_quant import dequantize_exact_row
                    warm_deq = dequantize_exact_row(warm)
                    if warm_deq is not warm:
                        from gmlx.cache.kv_cache import release_prompt_cache

                        w_rel, warm = warm, warm_deq
                        release_prompt_cache(w_rel, exclude=warm)
                if _apc._prompt_cache_is_batch_shaped(batch.prompt_cache):
                    warm_merged, _ = _apc.make_warm_batch_exact_cache_multi(
                        [warm], prefix_lens=[prefix_len], kv_quant_config=cfg)
                    if warm_merged is not warm:
                        from gmlx.cache.kv_cache import release_prompt_cache

                        w_rel, warm = warm, warm_merged
                        release_prompt_cache(w_rel, exclude=warm)
            if warm and 0 < prefix_len < len(ids_list):
                l1_prefix = prefix_len
                install_warm = True
                # Drafter-KV sidecar: a plain L1 hit restores target KV but
                # not hidden, so the drafter would re-seed from suffix-only
                # hidden at the wrong positions (acceptance erodes at depth).
                # A sidecar covering exactly the restored prefix hands the
                # owned round a warm drafter start. Stash rides the first
                # cache entry, same discipline as the retirement context.
                if not _SPEC_APC_SIDECAR_DISABLED:
                    from gmlx.cache.snapshot import drafter_sidecar_lookup
                    side = drafter_sidecar_lookup(
                        manager, ids_list, prefix_len, extra_hash)
            else:
                if warm is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    w_rel, warm = warm, None
                    release_prompt_cache(w_rel)
                if blocks:
                    b_rel, blocks = blocks, []
                    manager.release(b_rel)

        batch._apc_manager = manager
        batch._apc_mode = mode
        guard = int(view._apc_exact_checkpoint_len(ids_list) or 0)
        meta = {
            "full_input_ids": ids_list,
            "prefix_len": 0,
            "extra_hash": extra_hash,
            "apc_blocks": held_blocks,
            "checkpoint_len": guard,
        }
        if ckpt:
            # The checkpoint tier replaces the stock exact-tier stores: the
            # post-prefill full-cache clone is suppressed here, and the
            # mid-prefill checkpoint store is superseded by the cursor riding
            # the wrapped stock store (_install_ckpt_checkpoint_store; the
            # stock body is suppressed by the cursor's advance). Column
            # alignment itself still runs on the stock machinery, which
            # requires _apc_mode == "exact".
            _ckpt_arm_schedule(batch, meta, guard,
                               max(l0_prefix, l1_prefix),
                               int(manager.block_size))
        elif mode == "exact" and not ckpt_off:
            _exact_anchor_arm(batch, meta, guard,
                              max(l0_prefix, l1_prefix))
        if ckpt:
            from gmlx.cache.snapshot import ckpt_note_armed
            ckpt_note_armed(manager)
        if install_warm and warm is not None:
            warm = _maybe_detach_force_dense_warm(batch, manager, warm)
            # The formation stamp sits on the caches this restore replaces;
            # a plain batch restores before it is stamped, this one after.
            from gmlx.upstream.cascade_sdpa import stamp_restored
            stamp_restored(batch.prompt_cache, warm, ids_list)
            setter = getattr(batch, "set_prompt_cache", None)
            if callable(setter):
                setter(warm)
            else:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(batch.prompt_cache, exclude=warm)
                batch.prompt_cache = warm
            warm = None
            # Observability only: the live request view reads the
            # restored prefix from here (meta keeps prefix_len 0 so the
            # stock machinery does not account it twice).
            batch._kq_apc_restored = (int(prefix_len), str(tier))
            _log.info(
                "APC L1 hit: prefix=%d suffix=%d tier=%s",
                prefix_len,
                len(ids_list) - prefix_len,
                tier,
            )
            if side:
                head: Any = batch.prompt_cache[0]
                head._kq_apc_drafter_warm = side
                _log.info("APC sidecar hit: prefix=%d", prefix_len)
        # Matched blocks stay acquired until the stock post-prefill
        # harvest releases them (the warm-cache concatenation is
        # lazy; the pool must not recycle these blocks before it
        # materializes).
        held_blocks, blocks = blocks, []
        meta["apc_blocks"] = held_blocks
        batch._mtp_l1_prefix_len = l1_prefix
        batch._apc_meta = [meta]
        if ckpt:
            batch._apc_harvest_enabled = False
            batch._kq_ckpt_armed = True
        return l1_prefix
    except BaseException:
        batch._apc_manager = prev_manager
        batch._apc_mode = prev_mode
        batch._kq_anchor_armed = prev_anchor_armed
        if cw is not None and cw is not warm:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(cw, exclude=warm)
        if aw is not None and aw is not warm:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(aw, exclude=warm)
        if warm is not None:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(warm)
        if blocks:
            manager.release(blocks)
        raise


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _media_safe(batch, ids) -> Callable[[int], bool]:
    """Whether a store or cut at a position passes the APC media guard:
    at or past the end of the prompt's last media span, or, for ids the
    guard reads as whole blocks, outside every span
    (``gmlx.cache.apc_media``). Any other position leaves a suffix no L1
    lookup restores.
    """
    from gmlx.cache.apc_media import safe_prefix

    _bind_l1_view()
    view: Any = _L1View(getattr(batch, "model", None), None, None)
    return safe_prefix(ids, view._apc_media_token_ids())


def _ckpt_run_step(batch, block_size: int = 16) -> int:
    """The step the grid follows, from the batch's base step: the decay
    wrapper swaps a chunk's width in around the MTP body and keeps the
    base in ``_gmlx_base_step``, so a schedule armed there gets the grid a
    plain batch arms in its constructor. A resident model takes that
    step, or without recurrent state the MoE wide step its loop runs from
    in place of the stock one (``prefill_decay.moe_base_step``), so no
    boundary splits a chunk and a warm turn chunks as a cold one does.
    Recurrent state keeps the batch's grid, since its records snap to the
    grid: a record there may split a wide chunk, and the gated-delta scan
    carries its state across a cut on a 64-token multiple exactly. A
    streamed one, where a cut off the loop's chunk edges costs a full
    expert pass, takes the step the loop runs from: the base step, or the
    arch profile's over a default one (``prefill_decay._run_base``)."""
    from gmlx.stream.expert_streaming import experts_streamed

    model = getattr(batch, "model", None)
    step = int(getattr(batch, "_gmlx_base_step", None)
               or getattr(batch, "prefill_step_size", 0) or 0)
    if not experts_streamed(model):
        return _resident_run_step(batch, model, step, block_size)
    if step <= 0:
        return step
    from gmlx.gen import prefill_decay

    if not prefill_decay._enabled():
        return step
    try:
        profile = prefill_decay.resolve_score_profile(
            model, getattr(batch, "prompt_cache", None))
        return int(prefill_decay._run_base(model, profile, step))
    except Exception:
        return step


def _resident_run_step(batch, model, step: int, block_size: int) -> int:
    """The batch's step, or the MoE wide step in place of the stock one.
    An arch profile's base step keeps the batch's grid, and so does
    recurrent state: its records snap to the grid, so a coarser grid drops
    them."""
    from gmlx.gen import prefill_decay as pd

    if step != pd._STOCK_BASE or not pd._default_base(model, step):
        return step
    if "arr" in (_ckpt_layout_live(batch, block_size) or ()):
        return step
    try:
        profile = pd.resolve_score_profile(
            model, getattr(batch, "prompt_cache", None))
        if profile is not None and profile.base_step:
            return step
        return pd.moe_base_step(model, pd.prompt_rows(batch)) or step
    except Exception:
        return step


# The shortest prompt of a recurrent layout that stores the N-1 replay
# record for an identical resend. The system-prefix anchor keeps its own
# floor of 1024 unless GMLX_APC_CKPT_REPLAY_MIN is set.
_REPLAY_MIN_TOKENS = 32


def _lcm_unit(step: int, block_size: int) -> int:
    return block_size if step <= 0 else \
        step * block_size // _gcd(step, block_size)


def _ckpt_unit(batch, block_size: int) -> int:
    """The natural chunk grid: lcm(the step the loop runs, block_size)."""
    return _lcm_unit(_ckpt_run_step(batch, block_size), block_size)


def _ckpt_origin(batch, restored: int, block_size: int,
                 anchor: int | None = None) -> int:
    """Where the boundary grid starts: 0, or the first chunk edge of this
    prefill on a model that streams its experts. There every chunk reads
    all of them, so a boundary off the prefill's own chunk edges costs a
    full pass. Its chunks start at the restored prefix, then at the
    system prefix ``anchor`` when one cuts the prompt above it. The arm
    prices this grid against the others and keeps the cheapest.
    Recurrent layouts keep the absolute grid, since off-grid chunking
    drifts their state. An off-block prefix below a rotating window
    snaps down to its block, though the store keeps a rot tail there
    too."""
    start = max(restored, anchor or 0)
    if start <= 0:
        return 0
    from gmlx.stream.expert_streaming import experts_streamed

    if not experts_streamed(getattr(batch, "model", None)):
        return 0
    tags = _ckpt_layout_live(batch, block_size) or ()
    if "arr" in tags:
        return 0
    ws = [int(t.split(":")[1]) for t in tags if t.startswith("rot")]
    if start % block_size and ws and start < max(ws):
        return start // block_size * block_size
    return start


def _ckpt_chunks(batch, cuts, restored: int, n: int,
                 start: int | None = None,
                 stop: int | None = None) -> list[int]:
    """The chunk widths the prefill loop runs over an ``n``-token prompt
    from ``restored``, pausing at each of ``cuts``: all of them, or those
    from ``start`` (a pause) up to the pause ``stop``. Each chunk is sized
    as ``prefill_decay.decayed_for_batch`` sizes it. The MTP body sizes
    each chunk again from the width the decay wrapper swapped in, and on
    its first call that width came from the prompt before the restore:
    the batch's step while the schedule arms."""
    from gmlx.gen import prefill_decay as pd

    model = getattr(batch, "model", None)
    cache = getattr(batch, "prompt_cache", None)
    live = int(getattr(batch, "prefill_step_size", 0) or 0)
    base = int(getattr(batch, "_gmlx_base_step", None) or live)
    mtp = getattr(batch, "draft_kind", None) == "mtp"
    folds = pd._folds(batch)
    on = pd._enabled()
    profile = pd.resolve_score_profile(model, cache) if on else None
    min_tail = env_int("GMLX_PREFILL_MIN_TAIL", 48) if mtp else 0
    first = restored if start is None else start
    pending = sorted({int(c) for c in cuts if first < c < n})
    pos, out = first, []

    def size(step: int, col: int | None) -> int:
        if not step or not on:
            return step
        cols = n - pos - (0 if folds else 1)

        def cut(s: int) -> int:
            k = min(s, cols)
            return k if col is None else min(k, col - pos)

        return pd.size_chunk(model, profile, step, pos, lambda: cols,
                             cut, pd.prompt_rows(batch),
                             request=lambda b: pd.batch_request_step(batch, b))[0]

    while stop is None or pos < stop:
        col = pending[0] if pending else None
        rem = n - pos
        if mtp:
            outer = live if pos == restored else size(base, col)
            if col is None and rem <= 1:
                break
            s = size(outer, col) or rem
        else:
            s = size(base, col) or rem
            if col is None and not (rem > s if folds else rem > 1):
                break
        k = min(s, rem - 1)
        if col is not None:
            k = min(k, col - pos)
        elif 0 < rem - 1 - k < min_tail:
            k = rem - 1
        if k <= 0:
            break
        out.append(k)
        pos += k
        while pending and pending[0] <= pos:
            pending.pop(0)
    if stop is None:
        out.append(n - pos)
    return out


def _ckpt_cost(batch, cuts, restored: int, n: int,
               start: int | None = None,
               stop: int | None = None) -> tuple[int, int]:
    """Expert passes and routed partial calls of the prefill loop with a
    pause at each of ``cuts`` (see ``_ckpt_chunks``). A chunk over the
    arena's stage width reads every expert; one from
    ``_STREAM_PREFETCH_MIN_TOKENS`` up to that width reads the routed
    ones."""
    from gmlx.load.loader import (
        _STREAM_PREFETCH_MIN_TOKENS,
        _arena_stage_max_tokens,
    )

    small = _arena_stage_max_tokens()
    chunks = _ckpt_chunks(batch, cuts, restored, n, start, stop)
    return (sum(c > small for c in chunks),
            sum(_STREAM_PREFETCH_MIN_TOKENS <= c <= small for c in chunks))


def _ckpt_drop_tail_cuts(batch, bounds: list, turn: list, n: int,
                         restored: int) -> tuple[int, int]:
    """Drop the grid points whose cut costs the prefill loop an expert
    pass or a partial call, and return the schedule's cost. The loop
    widens a chunk by up to an eighth so a short tail joins it
    (``merge_prefill_tail``), and a grid point inside that tail cuts it
    in two. The turn's last record stays. Points that each cost nothing
    alone may cost a pass together, so the rest go together too when
    that is cheaper. A chunk depends only on where it starts and the
    pauses ahead, so a point is priced over the stretch between its
    neighbours."""

    def cost(bs):
        return _ckpt_cost(batch, [b for b, _ in bs], restored, n)

    def span(a, c, cuts):
        return _ckpt_cost(batch, cuts, restored, n, start=a, stop=c)

    def droppable(b, kind):
        if kind != "boundary" or b <= restored:
            return False
        if b in turn and not any(p > b for p in turn):
            return False
        return any(q > b for q, _ in bounds)

    for b, kind in list(bounds):
        if not droppable(b, kind):
            continue
        a = max([restored] + [q for q, _ in bounds if q < b])
        c = min(q for q, _ in bounds if q > b)
        kept = tuple(map(sum, zip(span(a, b, [b]), span(b, c, [c]))))
        if span(a, c, [c]) < kept:
            bounds.remove((b, kind))
            if b in turn:
                turn.remove(b)
    best = cost(bounds)
    rest = [x for x in bounds if droppable(*x)]
    if len(rest) > 1:
        trial = [x for x in bounds if x not in rest]
        c = cost(trial)
        if c < best:
            best = c
            for x in rest:
                bounds.remove(x)
                if x[0] in turn:
                    turn.remove(x[0])
    return best


def _ckpt_pick(cands: list, costs: list, p_stable: int | None) -> int:
    """The cheapest candidate schedule whose deepest record at or below
    ``p_stable`` is main's (the last candidate's): the next turn restores
    there, so a cheaper prefill now costs it nothing later."""
    def deep(c):
        return max([b for b, _ in c[0] if b <= p_stable], default=0)

    ok = range(len(cands))
    if p_stable is not None:
        ok = [i for i in ok if deep(cands[i]) == deep(cands[-1])]
    return min(ok, key=lambda i: costs[i])


def _ckpt_text_only(batch, ids) -> bool:
    """Whether the prompt holds no media tokens (unknown: no)."""
    try:
        from gmlx._vendor.mlx_vlm import apc

        _bind_l1_view()
        view: Any = _L1View(getattr(batch, "model", None), None, None)
        return not apc.media_token_spans(ids, view._apc_media_token_ids())
    except Exception:
        return False


def _ckpt_grids(batch, restored: int, block_size: int, anchor: int | None,
                ids) -> tuple[list[tuple[int, int]], bool]:
    """The (origin, unit) grids the schedule may follow, first the one
    to keep on a tie, and whether the loop's cost picks among them
    (``_ckpt_drop_tail_cuts``): on a streamed text prompt over a layout
    without recurrent state. The candidates there are the grid from the
    system prefix anchor, from the restored prefix, from 0 at the step
    the loop runs, and from 0 at the batch's step, which a media prompt
    keeps. That last grid is main's own schedule at the batch's live step,
    which on an MTP batch is the decay wrapper's width, and the pick's
    floor and the disk skeletons key on it. A resident model keeps the
    grid from 0 at the step its loop runs from (``_ckpt_run_step``). The
    loop's cost is known at arm time only while the score cap is fixed,
    not while it follows the live headroom. Without turn records
    (GMLX_APC_CKPT_TURN=0) the pick cannot see which record the next turn
    restores, so main's grid stays."""
    from gmlx.gen import prefill_decay
    from gmlx.stream.expert_streaming import experts_streamed

    batch_unit = _lcm_unit(int(getattr(batch, "prefill_step_size", 0) or 0),
                           block_size)
    if not experts_streamed(getattr(batch, "model", None)):
        return [(0, _ckpt_unit(batch, block_size))], False
    run_unit = _ckpt_unit(batch, block_size)
    if "arr" in (_ckpt_layout_live(batch, block_size) or ()):
        return [(0, run_unit)], False
    if (_ckpt_run_step(batch) <= 0 or prefill_decay.cap_follows_headroom()
            or env_int("GMLX_APC_CKPT_TURN", 1) == 0
            or not _ckpt_text_only(batch, ids)):
        return [(0, batch_unit)], False
    out = []
    if anchor is not None and anchor > restored:
        out.append((_ckpt_origin(batch, restored, block_size, anchor),
                    run_unit))
    out += [(_ckpt_origin(batch, restored, block_size), run_unit),
            (0, run_unit)]
    main = (0, batch_unit)
    return [g for g in dict.fromkeys(out) if g != main] + [main], True


def _ckpt_cursor_init(batch, guard: int, restored: int, block_size: int,
                      grid: tuple[int, int] | None = None,
                      ) -> tuple[list, int, int]:
    """Boundary schedule for the checkpoint cursor: an ordered
    ``[(position, kind), ...]`` list plus ``(terminal, interval)``.

    Boundaries sit on the natural chunk grid, lcm(the step the loop runs
    from, block_size) -- an off-grid boundary truncates a chunk, and gated-delta
    state is chunk-shape sensitive (certified: any grid change drifts).
    Interval points above the restored prefix, then the terminal (the
    grid point at or below the stock guard column). GMLX_APC_CKPT_INTERVAL
    tokens, default 4096, snapped up to the grid; 0 = terminal-only.
    ``grid`` is (origin, unit), by default from ``_ckpt_origin`` and
    ``_ckpt_unit``. The origin itself is no grid point.
    Later stages add store positions by appending boundaries here, never
    by new store mechanisms.
    """
    origin, unit = grid or (_ckpt_origin(batch, restored, block_size),
                            _ckpt_unit(batch, block_size))
    terminal = origin + ((guard - origin) // unit) * unit
    if terminal <= max(0, restored, origin):
        return [], 0, 0
    raw = env_int("GMLX_APC_CKPT_INTERVAL", 4096)
    interval = 0 if raw <= 0 else max(unit, (raw // unit) * unit)
    bounds = []
    if interval:
        b = origin + ((max(0, restored, origin) - origin) // interval
                      + 1) * interval
        while b < terminal:
            bounds.append((b, "boundary"))
            b += interval
    bounds.append((terminal, "boundary"))
    return bounds, terminal, interval


def _ckpt_replay_boundary(batch, meta, restored: int,
                          block_size: int) -> int | None:
    """N-1 replay boundary, or None when it cannot earn its pause.

    An identical resend can only adopt a record strictly below the
    query, and the interval/terminal schedule never places one there
    for prompts under one interval (the depth e2e's bug 1); N-1 is the
    deepest position that is both adoptable and drift-free (the warm
    turn forwards exactly one token). On the cold side the pause is free
    where the loop already stops at N-1 to feed the first decode step:
    the MTP body, and a model that projects every column. A model that
    keeps only the last logits runs the last chunk and the first token
    in one forward, so there the boundary costs a split at N-1 and
    changes the chunk shape. arr layouts gate on a minimum N
    (GMLX_APC_CKPT_REPLAY_MIN): recurrent state is
    prompt-length-independent (>100 MB per record on 27B-class). A
    short prompt's replay stands in as its record once prefill ends; the
    store caps the ones that stay replays
    (snapshot._CKPT_SHORT_REPLAYS). Rotating layouts
    arm N-1 only at or past the window, though the store keeps a rot
    tail below it. Kill switch: GMLX_APC_CKPT_REPLAY=0.

    An MTP batch whose last chunk runs the last token
    (GMLX_SPEC_LAST_IN_CHUNK) has no pause at N-1: its first cache level
    holds the whole prompt with the first token's logits for the resend.
    """
    if env_int("GMLX_APC_CKPT_REPLAY", 1) == 0:
        return None
    if getattr(batch, "_kq_last_in", False):
        return None
    n = len(meta.get("full_input_ids") or ())
    replay = n - 1
    if replay < 2 or replay <= max(0, restored):
        return None
    tags = _ckpt_layout_live(batch, block_size) or ()
    if "arr" in tags and n < env_int("GMLX_APC_CKPT_REPLAY_MIN",
                                     _REPLAY_MIN_TOKENS):
        return None
    for t in tags:
        if t.startswith("rot") and replay < int(t.split(":")[1]):
            return None
    return replay


def _ckpt_turn_boundaries(batch, meta, restored: int, block_size: int,
                          grid: tuple[int, int] | None = None) -> list[int]:
    """Render-stable turn boundary positions for the schedule.

    p_stable is the deepest prompt position a next-turn re-render keeps;
    the gen-prompt/think tail past it is re-rendered away, so records
    stored only above it can never serve turn 2 (how multi-turn adoption
    silently died). Every layout gets the grid point at or below
    p_stable (drift-free for chunk-shape-sensitive state); rot-only
    layouts also pause exactly at p_stable (attention splits exactly),
    armed only once the window has wrapped, though the store keeps a rot
    tail below the wrap. GMLX_APC_CKPT_TURN=0 disables these and
    with them the p=N drop gate. ``grid`` as in ``_ckpt_cursor_init``.
    """
    grid = grid or (_ckpt_origin(batch, restored, block_size),
                    _ckpt_unit(batch, block_size))
    p_stable = _ckpt_p_stable(batch, meta, block_size, grid[1])
    if p_stable is None:
        return []
    return _ckpt_turn_points(batch, p_stable, restored, block_size, grid)


def _ckpt_p_stable(batch, meta, block_size: int, unit: int) -> int | None:
    """The render-stable prefix length (see ``_ckpt_turn_boundaries``),
    recorded in the meta, or None. ``unit`` is the finest grid armed."""
    if env_int("GMLX_APC_CKPT_TURN", 1) == 0:
        return None
    ids = meta.get("full_input_ids") or ()
    tags = _ckpt_layout_live(batch, block_size) or ()
    ws = [int(t.split(":")[1]) for t in tags if t.startswith("rot")]
    # Cheapest boundary this layout could arm: the grid needs one unit
    # of stable prefix; rot-only layouts can also pause exactly at
    # p_stable once the window wraps. Below that no boundary can land,
    # so skip the render+tokenize prediction entirely.
    need = unit if ("arr" in tags or not ws) else min(unit, max(ws))
    if len(ids) - 1 < need:
        return None
    from gmlx.cache.retire_key import lookup_render_ctx, prompt_stable_lcp
    ctx = lookup_render_ctx(ids)
    p_stable = prompt_stable_lcp(ctx, ids) if ctx else None
    if not p_stable or p_stable < 2:
        return None
    p_stable = min(int(p_stable), len(ids) - 1)
    meta["ckpt_p_stable"] = p_stable
    return p_stable


def _ckpt_turn_points(batch, p_stable: int, restored: int, block_size: int,
                      grid: tuple[int, int]) -> list[int]:
    """The records a next turn restores from: the grid point at or below
    ``p_stable``, and ``p_stable`` itself where a rotating window would
    keep the grid point out."""
    origin, unit = grid
    tags = _ckpt_layout_live(batch, block_size) or ()
    ws = [int(t.split(":")[1]) for t in tags if t.startswith("rot")]
    floor = max(0, restored)
    out = []
    point = origin + ((p_stable - origin) // unit) * unit
    # The origin is the anchor's own record, not a turn point.
    if point > max(floor, origin):
        out.append(point)
    if ws and "arr" not in tags and p_stable != point \
            and p_stable > floor and p_stable >= max(ws):
        out.append(p_stable)
    return out


# A replay this near the turn record gives way to it: the resend
# forwards the few tokens between in its one chunk.
_EXACT_TURN_REPLAY_GAP = 16


def _ckpt_exact_turn(batch, meta, replay: int | None,
                     block_size: int) -> int | None:
    """Where the next turn's record goes on a recurrent layout whose
    template drops part of the generation prompt from history, or None.

    Such a template (an empty think block the past turn renders without)
    leaves the N-1 replay past what the next turn shares, the retirement
    record diverges the same way, and recurrent state cannot be cut
    back. Where the grid holds no turn point (``_ckpt_turn_points``),
    the record lands at the length the next turn keeps
    (``reply_stable_lcp``): off the grid, as the replay is. A template
    that keeps the whole prompt needs none: its replay and its
    retirement serve the next turn. Layouts with a rotating window keep
    their own rule. GMLX_APC_CKPT_TURN=0 turns it off with the other
    turn records."""
    if replay is None or env_int("GMLX_APC_CKPT_TURN", 1) == 0:
        return None
    tags = _ckpt_layout_live(batch, block_size) or ()
    if "arr" not in tags or any(t.startswith("rot") for t in tags):
        return None
    ids = meta.get("full_input_ids") or ()
    from gmlx.cache.retire_key import lookup_render_ctx, reply_stable_lcp
    ctx = lookup_render_ctx(ids)
    kept = reply_stable_lcp(ctx, ids) if ctx else None
    if kept is None or kept >= replay or kept < 2:
        return None
    return int(kept)


def _ckpt_sys_boundary(batch, meta, restored: int,
                       block_size: int) -> int | None:
    """Anchor stop at the end of the shared system prefix.

    Sibling fan-out requests share the system prompt and tool schemas
    and diverge at the first user message, generally between grid
    points, so the interval schedule alone wastes up to one interval of
    sibling recompute, and strip-on-extend removes the early boundary
    the siblings need as the chain deepens (the anchor exemption in
    _record_insert keeps this one). arr layouts snap the stop down to
    the chunk grid (off-grid chunking drifts GDN state) and keep the
    replay byte floor (recurrent state is prompt-length-independent, so
    a tiny anchor costs the same >100 MB clone as a deep one);
    attention layouts snap to the block grid. GMLX_APC_CKPT_SYS=0
    disables; GMLX_APC_CKPT_SYS_MIN floors the position (a sub-floor
    shared prefix re-prefills in milliseconds and is not worth a
    record).
    """
    if env_int("GMLX_APC_CKPT_SYS", 1) == 0:
        return None
    ids = meta.get("full_input_ids") or ()
    tags = _ckpt_layout_for(getattr(batch, "model", None), block_size) or ()
    floor_min = max(block_size, env_int("GMLX_APC_CKPT_SYS_MIN", 256))
    if "arr" in tags:
        floor_min = max(floor_min,
                        env_int("GMLX_APC_CKPT_REPLAY_MIN", 1024))
    # Below the floor no anchor can land; skip the render+tokenize
    # prediction entirely (same rule as the turn boundaries).
    if len(ids) - 1 < floor_min:
        return None
    from gmlx.cache.retire_key import lookup_render_ctx, system_prefix_lcp
    ctx = lookup_render_ctx(ids)
    lcp = system_prefix_lcp(ctx, ids) if ctx else None
    if not lcp:
        return None
    unit = _ckpt_unit(batch, block_size) if "arr" in tags else block_size
    pos = (min(int(lcp), len(ids) - 1) // unit) * unit
    if pos < floor_min or pos <= max(0, restored):
        return None
    meta["ckpt_sys_bound"] = pos
    return pos


def _exact_anchor_boundary(batch, meta, guard: int,
                           restored: int) -> int | None:
    """Anchor position for an exact-tier (non-ckpt) model: the sibling
    divergence point, ungridded (exact clones restore at any position).
    Clamped to the stock guard column, so the prefill pauses at most
    twice: once for the anchor, once for the stock guard store. None
    where the media guard refuses a store (``_media_safe``).
    GMLX_APC_CKPT_SYS=0 disables (one switch for both tiers);
    GMLX_APC_CKPT_SYS_MIN floors the position (a sub-floor shared
    prefix re-prefills in milliseconds and is not worth a clone).
    """
    if env_int("GMLX_APC_CKPT_SYS", 1) == 0:
        return None
    ids = meta.get("full_input_ids") or ()
    floor_min = max(2, env_int("GMLX_APC_CKPT_SYS_MIN", 256))
    if len(ids) - 1 < floor_min:
        return None
    from gmlx.cache.retire_key import lookup_render_ctx, system_prefix_lcp
    ctx = lookup_render_ctx(ids)
    lcp = system_prefix_lcp(ctx, ids) if ctx else None
    if not lcp:
        _log.info("APC anchor declined: no measurable system prefix "
                  "(render ctx %s)", "present" if ctx else "missing")
        return None
    pos = min(int(lcp), len(ids) - 1)
    if guard > 0:
        pos = min(pos, guard)
    if pos < floor_min or pos <= max(0, restored):
        return None
    if not _media_safe(batch, ids)(pos):
        return None
    return pos


def _exact_anchor_arm(batch, meta, guard: int, restored: int) -> None:
    """Schedule the anchor pause by mirroring its position into
    ``checkpoint_len`` (the key the stock column truncation reads once
    the stock ``checkpoint_lengths`` schedule is dropped).
    ``_exact_anchor_store`` hands the column back to the stock guard
    after firing, so the stock store still runs exactly as unarmed."""
    pos = _exact_anchor_boundary(batch, meta, guard, restored)
    if pos is None:
        return
    meta.pop("checkpoint_lengths", None)
    meta["anchor_len"] = pos
    meta["anchor_guard"] = guard
    if pos != guard:
        meta["checkpoint_len"] = pos
    batch._kq_anchor_armed = True
    _log.info("APC anchor armed: pos=%d guard=%d", pos, guard)


def _exact_anchor_store(batch) -> None:
    """Anchor store for exact-tier models: one whole-prefix clone at the
    sibling divergence, into the gmlx anchor LRU. Runs from the wrapped
    stock store immediately before the stock body; after firing it
    restores ``checkpoint_len`` to the stock guard column without
    latching ``checkpoint_done``, so the stock guard store (and its
    latch) fire untouched."""
    manager = getattr(batch, "_apc_manager", None)
    meta_list = getattr(batch, "_apc_meta", None) or []
    if manager is None or not meta_list or meta_list[0] is None:
        return
    meta = meta_list[0]
    pos = int(meta.get("anchor_len") or 0)
    if pos <= 0 or meta.get("anchor_done"):
        return
    if batch._row_real_tokens_processed(0) != pos:
        return
    meta["anchor_done"] = True
    guard = int(meta.get("anchor_guard") or 0)
    if int(meta.get("checkpoint_len") or 0) == pos and pos != guard:
        meta["checkpoint_len"] = guard
    cache = batch._apc_prompt_cache_for_store(0)
    if cache is None:
        return
    from gmlx.cache.snapshot import anchor_exact_store
    anchor_exact_store(manager, meta["full_input_ids"][:pos], cache,
                       extra_hash=as_salt(meta.get("extra_hash", 0)))


def _sched_insert(bounds: list, pos: int, kind: str, *,
                  upgrade: bool = False) -> None:
    """Insert (pos, kind) keeping order. On collision the existing entry
    keeps its kind: a colliding position is always grid-aligned or an
    exact turn boundary, where a plain boundary record adopts freely --
    identical resend included -- while flipping it to replay would gate
    turn-2 and branch adoption out on recurrent layouts (and satisfy the
    p=N drop with a record turn 2 cannot use). ``upgrade`` lets an
    anchor replace a plain boundary at the same position (strictly more
    retention, same free adoption), never a replay."""
    import bisect

    pts = [b for b, _ in bounds]
    i = bisect.bisect_left(pts, pos)
    if i < len(pts) and pts[i] == pos:
        if upgrade and bounds[i][1] == "boundary":
            bounds[i] = (pos, kind)
        return
    bounds.insert(i, (pos, kind))


def _ckpt_arm_schedule(batch, meta, guard: int, restored: int,
                       block_size: int) -> None:
    """Publish the boundary schedule into the request meta. The head
    mirrors into ``checkpoint_len`` (an int) because the stock
    checkpoint-column truncation and store read exactly that key once
    the stock ``checkpoint_lengths`` schedule is dropped (it takes
    precedence when present). ``ckpt_stored_boundaries`` collects every boundary whose store
    landed (record verified in the index) -- the settled variable the
    post-prefill p=N decision and the sidecar key set both read;
    ``ckpt_p_stable_bounds`` is the qualifying set for the p=N drop;
    ``ckpt_skeletons`` lists the records that take a disk skeleton on a
    heavy layout."""
    ids = meta.get("full_input_ids") or ()
    # The media guard refuses a store inside an image; a refused anchor
    # cuts no chunk, so the grid cannot start there.
    safe = _media_safe(batch, ids)
    sysb = _ckpt_sys_boundary(batch, meta, restored, block_size)
    anchor = sysb if sysb is not None and sysb < guard and safe(sysb) \
        else None
    replay = _ckpt_replay_boundary(batch, meta, restored, block_size)
    grids, priced = _ckpt_grids(batch, restored, block_size, anchor, ids)
    p_stable = _ckpt_p_stable(batch, meta, block_size,
                              min(u for _, u in grids))

    def grid_turn(grid):
        return [] if p_stable is None else _ckpt_turn_points(
            batch, p_stable, restored, block_size, grid)

    # The render behind the exact turn record runs only where it can
    # matter: a grid with no turn point. A restore from that record
    # leaves none, since the grid's points sit below it.
    kept = _ckpt_exact_turn(batch, meta, replay, block_size) \
        if not all(grid_turn(g) for g in grids) else None
    exact = kept if kept is not None and kept > max(0, restored) \
        and safe(kept) else None
    # A resend that restored from its prompt's turn record stores nothing:
    # the replay and the whole-prompt record would be second records of
    # the one prompt (ckpt_full_store_redundant).
    held = kept is not None and kept == restored \
        and replay - kept <= _EXACT_TURN_REPLAY_GAP
    if held:
        replay = None
    if priced and p_stable is None and replay is None:
        # With no turn record and no replay record, nothing shows which
        # record a longer next prompt restores, and dropping one can cost
        # it more than this prefill saves. Main's grid stays.
        grids, priced = grids[-1:], False

    def build(grid):
        bounds, terminal, interval = _ckpt_cursor_init(
            batch, guard, restored, block_size, grid)
        turn = grid_turn(grid)
        at = exact if not turn else None
        if at is not None:
            turn = [at]
        for pos in turn:
            _sched_insert(bounds, pos, "boundary")
        if sysb is not None:
            _sched_insert(bounds, sysb, "anchor", upgrade=True)
        if replay is not None and not (
                at is not None and replay - at <= _EXACT_TURN_REPLAY_GAP):
            # Colliding with the anchor keeps the anchor (default
            # no-upgrade): it adopts identical resends freely, replay
            # semantics add nothing.
            _sched_insert(bounds, replay, "replay")
        # No boundary the media guard refuses, the terminal included: a
        # prompt whose only grid point falls inside an image stores no
        # terminal record.
        return ([b for b in bounds if safe(b[0])], terminal, interval,
                [p for p in turn if safe(p)])

    cands = [build(g) for g in grids]
    # On a heavy layout main's records at or past its terminal take a
    # disk skeleton, the replay aside. Read before pricing drops any.
    main_skel = [b for b, k in cands[-1][0]
                 if k != "replay" and b >= cands[-1][1]]
    main_turn = bool(cands[-1][3])
    pick = cands[0]
    if priced:
        try:
            costs = [_ckpt_drop_tail_cuts(batch, c[0], c[3], len(ids),
                                          restored) for c in cands]
            pick = cands[_ckpt_pick(cands, costs, p_stable)]
        except Exception:
            _log.debug("APC ckpt schedule pricing failed", exc_info=True)
            pick = build(grids[-1])
    bounds, terminal, interval, turn = pick
    pos = [b for b, _ in bounds]
    if main_turn and not turn and p_stable is not None:
        # A landed turn record skips the whole-prompt store after
        # prefill. Where the pick's grid has no turn point, the record
        # the next turn restores (main's, by the pick) stands in.
        turn = [b for b in pos if b <= p_stable][-1:]
    # Each of main's skeletons goes to the shallowest kept record at or
    # past it, else to the deepest, a replay included (an attention-only
    # replay adopts on extension). The cursor writes no more heavy
    # skeletons than main's, and where a kept record reaches one, a
    # restart restores no shallower.
    skel = sorted({min([b for b in pos if b >= m], default=pos[-1])
                   for m in main_skel}) if pos else []
    if sysb is not None and not safe(sysb):
        meta.pop("ckpt_sys_bound", None)
    meta["ckpt_boundaries"] = bounds
    meta.pop("checkpoint_lengths", None)
    meta["checkpoint_len"] = int(bounds[0][0]) if bounds else 0
    meta["ckpt_terminal"] = terminal
    meta["ckpt_skeletons"] = skel
    meta["ckpt_interval"] = interval
    meta["ckpt_last_stored"] = 0
    meta["ckpt_stored_boundaries"] = []
    meta["ckpt_p_stable_bounds"] = turn
    meta["ckpt_turn_held"] = bool(held)


def _ckpt_mid_prefill_store(batch) -> None:
    """Checkpoint-tier replacement for the stock mid-prefill exact store.

    Fires at the schedule head, pops it, and mirrors the next head into
    ``checkpoint_len``, latching ``checkpoint_done`` when the schedule
    empties. The advance is what suppresses the stock store;
    ``_install_ckpt_checkpoint_store`` wraps the stock method so the
    cursor always runs immediately before it -- the ordering is
    structural, not positional. Advances past failed stores;
    ``ckpt_last_stored`` records only boundaries that landed.
    """
    if not getattr(batch, "_kq_ckpt_armed", False):
        return
    manager = getattr(batch, "_apc_manager", None)
    meta_list = getattr(batch, "_apc_meta", None) or []
    if manager is None or not meta_list or meta_list[0] is None:
        return
    meta = meta_list[0]
    if meta.get("checkpoint_done"):
        return
    checkpoint_len = int(meta.get("checkpoint_len") or 0)
    if checkpoint_len <= 0:
        return
    if batch._row_real_tokens_processed(0) != checkpoint_len:
        return
    bounds = meta.get("ckpt_boundaries") or []
    kind = "boundary"
    if bounds and int(bounds[0][0]) == checkpoint_len:
        kind = str(bounds.pop(0)[1])
    # Inline-heavy skeletons (GDN state >100 MB; kvarn state scales with p
    # across every attention layer) earn disk only on the records the arm
    # lists, not on boundaries superseded within the same prefill.
    layout = _ckpt_layout_live(batch, int(manager.block_size)) or ()
    heavy = "arr" in layout or any(t.startswith("kvarn") for t in layout)
    skel = not heavy or checkpoint_len in (meta.get("ckpt_skeletons") or ())
    from gmlx.cache.snapshot import ckpt_store

    if ckpt_store(
            manager, meta["full_input_ids"][:checkpoint_len],
            batch.prompt_cache, extra_hash=as_salt(meta.get("extra_hash", 0)),
            skeleton_disk=skel, kind=kind, keep=meta.get("ckpt_p_stable"),
            eval_async=bool(getattr(batch, "_kq_ckpt_async", False))):
        meta["ckpt_last_stored"] = checkpoint_len
        meta.setdefault("ckpt_stored_boundaries", []).append(checkpoint_len)
    if bounds:
        meta["checkpoint_len"] = int(bounds[0][0])
    else:
        meta["checkpoint_done"] = True


_CKPT_STORE_FLAG = "_kq_ckpt_cursor_store"


def _install_ckpt_checkpoint_store() -> None:
    """Wrap the stock mid-prefill checkpoint store so the cursor runs
    immediately before it on armed batches (both the owned MTP prefill
    and the stock prompt_step call the stock method, so one wrap covers
    both paths). The cursor's advance of ``checkpoint_len`` is what
    suppresses the stock store -- wrapping makes that ordering
    structural. Exact-tier anchor batches ride the same wrap with their
    own single-stop hook. Idempotent."""
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    if wrapped_with(PromptProcessingBatch._store_apc_exact_checkpoints,
                    _CKPT_STORE_FLAG):
        return
    _orig = PromptProcessingBatch._store_apc_exact_checkpoints

    def _store_with_ckpt_cursor(self):
        if getattr(self, "_kq_ckpt_armed", False):
            _ckpt_mid_prefill_store(self)
        elif getattr(self, "_kq_anchor_armed", False):
            _exact_anchor_store(self)
        _orig(self)

    _store_with_ckpt_cursor.__dict__[_CKPT_STORE_FLAG] = True
    PromptProcessingBatch._store_apc_exact_checkpoints = link(
        _store_with_ckpt_cursor, _orig)


def _snap_fields(batch, manager) -> dict:
    """Decode-time snapshot ring parameters for a retirement stash.

    ``snap_grid`` anchors snapshot positions to the prefill chunk grid
    (lcm of step and block size), so a restore replays chunk-exact --
    but only while one grid unit fits inside the snapshot interval; a
    serve-sized step (2048) would otherwise push the first snapshot far
    past prompt end + interval, so it falls back to the block size (the
    off-grid restore is the scoped-benign case). ``layout`` is the signature
    the request's lookup signed with, which its retirement must match to
    be of any use (``snapshot._ckpt_retirement``); None when the live
    cache had no supported signature, which checks nothing.
    """
    import math
    from gmlx.cache.snapshot import _DECODE_CKPT_DEFAULT
    from gmlx.spec.engine import _LAYOUT_UNSUPPORTED
    bs = int(manager.block_size)
    tags = _ckpt_layout_live(batch, bs) or ()
    step = int(getattr(batch, "prefill_step_size", 0) or 0)
    grid = math.lcm(step, bs) if step > 0 else bs
    if grid > env_int("GMLX_APC_DECODE_CKPT", _DECODE_CKPT_DEFAULT):
        grid = bs
    return {
        "layout": tags if tags and tags != _LAYOUT_UNSUPPORTED else None,
        "snap_ok": bool(tags),
        "snap_grid": grid,
    }


def _plain_ckpt_init(batch) -> None:
    """Checkpoint-tier lookup + arming for a stock (non-speculative)
    prompt batch.

    The stock path reaches the tier only here: exact-tier stores are
    suppressed on ckpt models, so admission's own lookup ladder misses
    and every ckpt-tier request arrives as a cold single-request batch.
    Lookup and in-place prefix trim mirror the owned MTP prefill
    (single-row caches throughout; the batched warm-merge machinery
    never runs). B=1 unbatched batches only; anything else stays stock.
    """
    manager = getattr(batch, "_apc_manager", None)
    mode = getattr(batch, "_apc_mode", None)
    meta_list = getattr(batch, "_apc_meta", None) or []
    if (
        manager is None
        or mode != "exact"
        or len(meta_list) != len(batch.uids)
        or not batch.uids
        or batch._right_pad_per_row is not None
        or batch._inputs_embeds is None
    ):
        return
    bs = int(manager.block_size)
    if not _ckpt_active(batch.model, mode, bs):
        return
    if len(batch.uids) > 1:
        # Contiguous cold burst on a checkpoint-tier model: suppress stock
        # exact-tier harvest and arm per-row retirement stashes so each row
        # still publishes its checkpoint when generation finishes.
        from gmlx.cache.kv_cache import (
            BatchKVCache,
            BatchRotatingKVCache,
            KVCache,
            RotatingKVCache,
        )
        from gmlx.serve.short_rows import all_short_lived
        from gmlx.spec.engine import _LAYOUT_UNSUPPORTED

        if all_short_lived(meta_list):
            return
        if any(m is None or int(m.get("prefix_len") or 0) for m in meta_list):
            return
        # Check single-row compatibility by unwrapping known unquantized batch
        # containers while keeping quantized/unsupported live caches intact so
        # _ckpt_layout_live rejects them.
        live = getattr(batch, "prompt_cache", None) or ()
        sample_layers = []
        for c in live:
            if getattr(c, "holds_row_caches", False) and getattr(c, "rows", None):
                sample_layers.append(c.rows[0])
            elif type(c) is BatchKVCache:
                sample_layers.append(KVCache())
            elif type(c) is BatchRotatingKVCache:
                sample_layers.append(RotatingKVCache(max_size=c.max_size))
            else:
                sample_layers.append(c)
        probe = types.SimpleNamespace(
            prompt_cache=sample_layers,
            prefill_step_size=getattr(batch, "prefill_step_size", 0),
        )
        tags = _ckpt_layout_live(probe, bs)
        if not tags or tags == _LAYOUT_UNSUPPORTED:
            batch._apc_harvest_enabled = False
            return
        batch._apc_harvest_enabled = False
        stashes = {}
        snap_kw = _snap_fields(probe, manager)
        snap_kw["layout"] = tags
        snap_kw["snap_ok"] = True
        from gmlx.cache.retire_key import lookup_render_ctx

        for uid, meta in zip(batch.uids, meta_list):
            meta["checkpoint_len"] = 0
            meta["checkpoint_lengths"] = []
            meta["checkpoint_done"] = True
            if meta.get("short_lived") or _SPEC_APC_RETIRE_DISABLED:
                continue
            ids_list = [int(t) for t in meta["full_input_ids"]]
            if len(ids_list) < 2:
                continue
            stashes[uid] = {
                "full_ids": ids_list,
                "extra_hash": as_salt(meta.get("extra_hash", 0)),
                "mode": "ckpt",
                "checkpoint_len": 0,
                "apc_meta": meta,
                "render_ctx": lookup_render_ctx(ids_list),
                "manager": manager,
                "gen": [],
                **snap_kw,
            }
        if stashes and batch.prompt_cache:
            batch.prompt_cache[0]._kq_apc_retire_multi = stashes
        return
    if not _ckpt_live_ok(batch, bs):
        return
    if meta_list[0] is None:
        return
    meta = meta_list[0]
    if int(meta.get("prefix_len") or 0):
        return  # stock warm row: leave it stock
    ids_list = [int(t) for t in meta["full_input_ids"]]
    if len(ids_list) < 2:
        return
    extra_hash = as_salt(meta.get("extra_hash", 0))
    view: Any = _L1View(batch.model, manager, mode)
    restored = 0
    from gmlx.cache.snapshot import ckpt_lookup
    warm, cp = ckpt_lookup(
        manager,
        ids_list,
        extra_hash=extra_hash,
        min_prefix_tokens=view._apc_safe_prefix_lookup_min(ids_list),
        layout=_ckpt_layout_live(batch, bs),
    )
    if (
        warm is not None
        and 0 < cp < len(ids_list)
        and view._apc_suffix_is_text_only(ids_list, cp)
    ):
        try:
            warm = _maybe_detach_force_dense_warm(batch, manager, warm)
            setter = getattr(batch, "set_prompt_cache", None)
            if callable(setter):
                setter(warm)
            else:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(batch.prompt_cache, exclude=warm)
                batch.prompt_cache = warm
            warm = None
        except BaseException:
            if warm is not None:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(warm)
            raise
        _trim_prompt_columns(batch, cp)
        batch._processed_prompt_columns = cp
        restored = cp
        batch._kq_apc_restored = (int(cp), "ckpt")     # live request view
        _log.info("APC L1 hit: prefix=%d suffix=%d tier=ckpt",
                  cp, len(ids_list) - cp)
    elif warm is not None:
        from gmlx.cache.kv_cache import release_prompt_cache

        release_prompt_cache(warm)
    guard = int(meta.get("checkpoint_len") or 0)
    _ckpt_arm_schedule(batch, meta, guard, restored, bs)
    batch._apc_harvest_enabled = False
    batch._kq_ckpt_armed = True
    from gmlx.cache.snapshot import ckpt_note_armed
    ckpt_note_armed(manager)
    if not _SPEC_APC_RETIRE_DISABLED and batch.prompt_cache:
        from gmlx.cache.retire_key import lookup_render_ctx
        batch.prompt_cache[0]._kq_apc_retire = {
            "full_ids": ids_list,
            "extra_hash": extra_hash,
            "mode": "ckpt",
            "checkpoint_len": int(meta.get("checkpoint_len") or 0),
            "apc_meta": meta,
            "render_ctx": lookup_render_ctx(ids_list),
            "manager": manager,
            "gen": [],
            **_snap_fields(batch, manager),
        }


def _plain_anchor_init(batch) -> None:
    """Arm the exact-tier anchor stop on a stock prompt batch (non-ckpt
    exact models: DeepSeek-V4-class pooling stacks).

    Restores come from the admission pick (_install_exact_anchor_pick),
    so this only schedules the store. Warm and right-padded rows are
    included: a restored prefix is usually far short of the divergence
    (a bare bos match off some unrelated request), and upstream's
    checkpoint column and row extraction handle both shapes. Refusing
    them would skip every row that rides a warm batch, which on a busy
    server is nearly all of them. The restored prefix becomes the
    boundary floor, so a row already past the divergence arms nothing.
    """
    manager = getattr(batch, "_apc_manager", None)
    mode = getattr(batch, "_apc_mode", None)
    meta_list = getattr(batch, "_apc_meta", None) or []
    if (manager is None or mode != "exact" or len(meta_list) != 1
            or meta_list[0] is None or len(batch.uids) != 1
            or batch._inputs_embeds is None):
        return
    if _ckpt_active(batch.model, mode, int(manager.block_size)):
        return                          # ckpt tier owns these models
    meta = meta_list[0]
    if len(meta.get("full_input_ids") or ()) < 2:
        return
    _exact_anchor_arm(batch, meta, int(meta.get("checkpoint_len") or 0),
                      int(meta.get("prefix_len") or 0))
    # Retirement stash, independent of the anchor outcome: exact-tier
    # rows retire their full post-decode row at filter (the per-turn
    # store the post-prefill exact store cannot cover), warm rows
    # included -- the decode cache holds the full sequence either way.
    if not _SPEC_APC_RETIRE_DISABLED and batch.prompt_cache:
        from gmlx.cache.retire_key import lookup_render_ctx
        ids_list = [int(t) for t in meta["full_input_ids"]]
        batch.prompt_cache[0]._kq_apc_retire = {
            "full_ids": ids_list,
            "extra_hash": as_salt(meta.get("extra_hash", 0)),
            "mode": "exact",
            "manager": manager,
            "render_ctx": lookup_render_ctx(ids_list),
            "gen": [],
        }


_RESTORED_PROGRESS_FLAG = "_kq_restored_prompt_progress"


def _owned_restore_len(batch) -> int:
    """Tokens a gmlx-owned tier (the checkpoint tier, the MTP L0 or L1
    ladder) restored into a single-row prompt batch. These trim the
    prompt in place and leave stock's per-row cached count at 0. The
    stock ``generate`` empties ``uids`` before the server reads the
    progress, so the rows come from ``_prompt_uids``."""
    rows = getattr(batch, "_prompt_uids", None)
    if rows is None:
        rows = getattr(batch, "uids", None)
    if len(rows or ()) != 1:
        return 0
    rec = getattr(batch, "_kq_apc_restored", None)
    n = int(rec[0]) if rec else 0
    return max(n, int(getattr(batch, "_mtp_apc_prefix_len", 0) or 0))


def _install_restored_prompt_progress() -> None:
    """Report a gmlx-owned restore as the row's cached tokens, which the
    server's usage and its "Prefill completed" log line read. Idempotent.
    """
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    orig = PromptProcessingBatch.prompt_progress
    if wrapped_with(orig, _RESTORED_PROGRESS_FLAG):
        return

    def prompt_progress(self):
        out = orig(self)
        n = _owned_restore_len(self)
        if n and len(out) == 1 and n > int(out[0].cached_tokens or 0):
            out = [dataclasses.replace(out[0], cached_tokens=n)]
        return out

    prompt_progress.__dict__[_RESTORED_PROGRESS_FLAG] = True
    PromptProcessingBatch.prompt_progress = link(prompt_progress, orig)


_ANCHOR_PICK_FLAG = "_kq_exact_anchor_pick"


def _install_exact_anchor_pick() -> None:
    """Consult the anchor LRU inside the stock admission pick.

    The pick is where a warm prefix belongs: admission builds the batch
    from it (suffix rows, right padding, warm-cache merge) and every
    downstream path treats an anchor restore exactly like a stock exact
    one. The anchor wins only when strictly longer than the stock pick,
    so it never shortens a restore. Idempotent.
    """
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
    if wrapped_with(BatchGenerator._apc_pick_for, _ANCHOR_PICK_FLAG):
        return
    _orig = BatchGenerator._apc_pick_for

    def _pick_with_anchor(self, sequence):
        pick = _orig(self, sequence)
        manager = getattr(self, "apc_manager", None)
        warm = None
        try:
            if _SPEC_APC_DISABLED or getattr(self, "apc_mode", None) != "exact":
                return pick
            if manager is None or _ckpt_active(
                    getattr(self, "model", None), "exact",
                    int(manager.block_size)):
                return pick
            _uid, ids_list, _mt, prompt_kwargs, _lps, _crit = sequence
            if not ids_list or len(ids_list) < 2:
                return pick
            # Floor trivial exact picks: a sub-block restore (a bare-BOS
            # match off an unrelated request) saves nothing but suffix-
            # constructs the batch, knocking the spec path's ids out of
            # render space (anchor + retirement keys). Real warm picks are
            # thousands of tokens and pass untouched.
            if (pick is not None and not pick.get("matched_blocks")
                    and 0 < int(pick.get("prefix_len") or 0)
                    < int(manager.block_size)):
                old_pick, pick = pick, None
                if old_pick.get("warm_cache") is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(old_pick["warm_cache"])
            have = int((pick or {}).get("prefix_len") or 0)
            extra_hash = self._apc_extra_hash(prompt_kwargs or {})
            floor = max(have, self._apc_safe_prefix_lookup_min(ids_list))
            from gmlx.cache.snapshot import anchor_exact_lookup
            warm, ap = anchor_exact_lookup(
                manager, ids_list, extra_hash=extra_hash,
                min_prefix_tokens=floor)
            if warm is None or ap <= have or ap >= len(ids_list):
                if warm is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    w_rel, warm = warm, None
                    release_prompt_cache(w_rel)
                return pick
            if not self._apc_suffix_is_text_only(ids_list, ap):
                from gmlx.cache.kv_cache import release_prompt_cache

                w_rel, warm = warm, None
                release_prompt_cache(w_rel)
                return pick
            old_pick, pick = pick, None
            if old_pick and old_pick.get("matched_blocks"):
                manager.release(old_pick["matched_blocks"])
            if old_pick and old_pick.get("warm_cache") is not None:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(old_pick["warm_cache"], exclude=warm)
            _log.info("APC L1 hit: prefix=%d suffix=%d tier=anchor",
                      ap, len(ids_list) - ap)
            ret_warm, warm = warm, None
            return {
                "matched_blocks": [],
                "warm_cache": ret_warm,
                "prefix_len": ap,
                "extra_hash": extra_hash,
                "full_input_ids": list(ids_list),
            }
        except Exception:
            if warm is not None:
                from gmlx.cache.kv_cache import release_prompt_cache

                w_rel, warm = warm, None
                release_prompt_cache(w_rel)
            _log.warning("APC anchor pick failed, continuing",
                         exc_info=True)
            return pick
        except BaseException:
            if warm is not None:
                from gmlx.cache.kv_cache import release_prompt_cache

                release_prompt_cache(warm)
            if pick is not None:
                if manager is not None and pick.get("matched_blocks"):
                    manager.release(pick["matched_blocks"])
                if pick.get("warm_cache") is not None:
                    from gmlx.cache.kv_cache import release_prompt_cache

                    release_prompt_cache(pick["warm_cache"])
            raise

    _pick_with_anchor.__dict__[_ANCHOR_PICK_FLAG] = True
    BatchGenerator._apc_pick_for = link(_pick_with_anchor, _orig)


_PLAIN_DECODE_FLAG = "_kq_ckpt_plain_decode"


def _retire_rows(gb) -> dict:
    """uid -> retire-stash registry on a generation batch.

    Stashes arm on the B=1 prompt batch's cache object (the only stable
    home before the decode batch exists); the first decode-side touch
    lifts them here so they survive ``extend`` rebuilding the cache
    objects at continuous-batch injection."""
    reg = getattr(gb, "_kq_apc_retire_rows", None)
    if reg is None:
        reg = {}
        gb._kq_apc_retire_rows = reg
    return reg


def _lift_cache_stash(gb) -> None:
    if not getattr(gb, "prompt_cache", None):
        return
    c0 = gb.prompt_cache[0]
    multi = getattr(c0, "_kq_apc_retire_multi", None)
    if multi is not None:
        c0._kq_apc_retire_multi = None
        _retire_rows(gb).update(multi)
    if len(gb.uids) != 1:
        return
    stash = getattr(c0, "_kq_apc_retire", None)
    if stash is not None:
        c0._kq_apc_retire = None
        _retire_rows(gb)[gb.uids[0]] = stash


def _speaks(gb, uid) -> bool:
    from gmlx.serve import speech_rows

    return speech_rows.speaks(gb, uid)


def _plain_step_tick(gb, out) -> None:
    """Per-token accounting + snapshot tick for stock-path retire rows.

    Rows are tracked per uid so accounting survives ``extend`` merges.
    Runs per step, so a deterministic failure disables the hook for that
    row on first strike instead of emitting a traceback per token;
    dropping ``gen`` also quiets retirement (its offset check would skip
    anyway on a broken count). A row in a batch of two or more takes its
    decode-time snapshots from its own row of the batch's states, so its
    retirement, which extracts the row, can store at a next-turn key the
    reply's render diverges inside."""
    try:
        _lift_cache_stash(gb)
        reg = getattr(gb, "_kq_apc_retire_rows", None)
    except Exception:
        _log.warning("APC plain decode hook failed; continuing",
                     exc_info=True)
        return
    if not reg:
        return
    # _step returns (tokens, lps, top_idx, top_lp); slot 0 is the flat
    # per-row token list.
    rows = out[0] if isinstance(out, tuple) else out
    if rows is None:
        return
    solo = len(gb.uids) == 1
    for i, uid in enumerate(gb.uids):
        stash = reg.get(uid)
        if stash is None or "gen" not in stash:
            continue
        if _speaks(gb, uid):
            # A spoken reply's token ids do not describe its KV: a frame
            # fed its codes, not its token. It leaves no decode snapshot
            # and no retirement entry.
            dropped = reg.pop(uid, None)
            if isinstance(dropped, dict) and dropped.get("snaps"):
                from gmlx.cache.snapshot import release_decode_snaps

                release_decode_snaps(dropped.get("snaps"))
            continue
        tok = rows[i] if i < len(rows) else None
        if tok is None:
            continue                    # no emission for this row this tick
        try:
            if isinstance(tok, (list, tuple)):
                tok = tok[0]
            stash["gen"].append(int(tok))
            if stash.get("mode") == "ckpt":
                from gmlx.cache.snapshot import decode_ckpt_tick
                decode_ckpt_tick(stash, gb.prompt_cache, stash["gen"],
                                 row=None if solo else i)
        except Exception:
            stash.pop("gen", None)
            stash["snap_ok"] = False
            _log.warning("APC plain decode hook failed; disabled for "
                         "this request", exc_info=True)


def _plain_retire(stash: dict, prompt_cache: list) -> None:
    """Retire a finished stock-path row off a single-row cache list.

    Offset invariants mirror ``speculative._retire_b1``: the stock step
    loop forwards each token as it emits it, so a clean finish leaves
    ``offset == len(seq)`` (an abort between steps leaves the same).
    A step on which every row ends skips that forward, so its finish
    leaves ``offset == len(seq) - 1`` and the key drops the last token.
    ``stash["mode"]`` picks the tier arm: "ckpt" stores blocks +
    sidecar, "exact" a whole-row snapshot (DeepSeek-V4-class pooling
    stacks).
    """
    try:
        manager = stash.get("manager")
        if manager is None:
            return
        gen = [int(t) for t in stash.get("gen") or ()]
        if not gen:
            return
        seq = [int(t) for t in stash["full_ids"]] + gen
        from gmlx.cache.snapshot import _cache_offset_max, retirement_store
        offset = _cache_offset_max(prompt_cache)
        if offset == len(seq) - 1:
            seq = seq[:-1]
        elif offset != len(seq):
            _log.info(
                "APC retire skipped: cache offset %d != tokens %d", offset, len(seq)
            )
            return
        lcp = None
        if os.environ.get("GMLX_APC_RETIRE_LCP") != "0":
            cached = stash.pop("_precomputed_lcp", None)
            if cached is not None and cached[0] == len(seq):
                lcp = cached[1]
            else:
                from gmlx.cache.retire_key import next_turn_lcp
                lcp = next_turn_lcp(stash.get("render_ctx"), seq, gen)
        max_len = lcp if lcp is not None and lcp < len(seq) else None
        _log.info("APC retire: seq=%d ctx=%s lcp=%s cap=%s",
                  len(seq), stash.get("render_ctx") is not None,
                  lcp, max_len)
        ok = retirement_store(
            manager, stash.get("mode") or "ckpt", seq, prompt_cache,
            row=0,
            extra_hash=as_salt(stash.get("extra_hash", 0)), max_len=max_len,
            decode_snaps=stash.get("snaps"), layout=stash.get("layout"))
        if ok:
            _log.info("APC retire store: tokens=%d", ok)
    except Exception:
        _log.warning("APC retire failed; continuing", exc_info=True)
    finally:
        snaps = stash.get("snaps") if isinstance(stash, dict) else None
        if snaps:
            from gmlx.cache.snapshot import release_decode_snaps

            release_decode_snaps(snaps)


def _batched_ckpt_retire_suppressed(
    stash: dict, prompt_cache: list, row: int
) -> bool:
    """Skip row_snapshot extraction for a leaving batched ckpt row when its
    predicted next-turn LCP suppresses retirement and no decode snapshot sits
    at or below that LCP. Bumps the same suppression counter and logs as
    ``_plain_retire`` without copying multi-GB row caches."""
    try:
        if (stash.get("mode") or "ckpt") != "ckpt":
            return False
        manager = stash.get("manager")
        ctx = stash.get("render_ctx")
        if manager is None or ctx is None or os.environ.get("GMLX_APC_RETIRE_LCP") == "0":
            return False
        gen = [int(t) for t in stash.get("gen") or ()]
        if not gen:
            snaps = stash.get("snaps")
            if snaps:
                from gmlx.cache.snapshot import release_decode_snaps

                release_decode_snaps(snaps)
            return True
        seq = [int(t) for t in stash["full_ids"]] + gen
        from gmlx.cache.snapshot import retirement_store, row_kv_len
        offset = row_kv_len(prompt_cache, row)
        if offset is None:
            return False
        if offset == len(seq) - 1:
            seq = seq[:-1]
        elif offset != len(seq):
            return False
        if len(seq) < 2:
            return False
        from gmlx.cache.retire_key import next_turn_lcp
        lcp = next_turn_lcp(ctx, seq, gen)
        stash["_precomputed_lcp"] = (len(seq), lcp)
        if lcp is None or lcp >= len(seq):
            return False
        snaps = stash.get("snaps")
        if snaps:
            from gmlx.cache.snapshot import _RING_LOCK

            with _RING_LOCK:
                live_snaps = [
                    s for s in snaps if not getattr(s, "_released", False)
                ]
            if any(2 <= s[0] <= lcp for s in live_snaps):
                return False
        _log.info("APC retire: seq=%d ctx=True lcp=%s cap=%s",
                  len(seq), lcp, lcp)
        retirement_store(
            manager, "ckpt", seq, [],
            row=0,
            extra_hash=as_salt(stash.get("extra_hash", 0)), max_len=lcp,
            decode_snaps=snaps, layout=stash.get("layout"))
        if snaps:
            from gmlx.cache.snapshot import release_decode_snaps

            release_decode_snaps(snaps)
        return True
    except Exception:
        _log.debug("APC batched ckpt suppression check failed; falling back", exc_info=True)
        return False


def _retires_live(stash: dict, prompt_cache: list) -> bool:
    """Whether a lone row retires off its live caches. A row that was
    joined keeps its batch classes after the other rows leave, and the
    checkpoint store takes single-row classes only."""
    if stash.get("mode") != "ckpt":
        return True
    from gmlx.cache.snapshot import ckpt_supported
    bs = int(getattr(stash.get("manager"), "block_size", 0) or 16)
    return ckpt_supported(prompt_cache, bs)


def _install_plain_ckpt_decode() -> None:
    """Stock-path decode hooks for the retirement store (ckpt + exact).

    Token accounting rides ``_step``; retirement fires from ``filter``
    for every leaving row (finish or client abort). A lone row retires
    off its live single-row caches; a row leaving a B>1 batch, or left
    alone on batch classes after a join, is first extracted via
    ``row_snapshot`` (padding-trimmed clones with row-true offsets), so
    retirement survives concurrency instead of firing only when the
    batch happens to drain to one row. Stashes live in a
    uid-keyed registry lifted across ``extend`` (the seam that rebuilds
    cache objects at continuous-batch injection).
    GMLX_APC_RETIRE_BATCH=0 turns the extract off: only a lone row
    retires, off its live caches, and in ckpt mode only while they are
    single-row classes.
    Idempotent."""
    from gmlx._vendor.mlx_vlm.generate.ar import GenerationBatch

    if wrapped_with(GenerationBatch._step, _PLAIN_DECODE_FLAG):
        return
    _orig_step = GenerationBatch._step
    _orig_filter = GenerationBatch.filter
    _orig_extend = GenerationBatch.extend

    def _step_with_ckpt(self):
        out = _orig_step(self)
        _plain_step_tick(self, out)
        return out

    def _filter_with_ckpt(self, keep):
        try:
            from gmlx.cache.snapshot import retirement_is_blocked

            _lift_cache_stash(self)
            reg = getattr(self, "_kq_apc_retire_rows", None)
            if reg and self.prompt_cache:
                keep_set = set(keep)
                solo = len(self.uids) == 1
                batched_ok = os.environ.get(
                    "GMLX_APC_RETIRE_BATCH") != "0"
                for i, uid in enumerate(self.uids):
                    if i in keep_set:
                        continue
                    stash = reg.pop(uid, None)
                    if stash is None:
                        continue
                    if retirement_is_blocked():
                        # A blocked retirement stores nothing, so the row
                        # is neither extracted nor offered; still release any
                        # decode snapshot spans it pinned.
                        snaps = stash.get("snaps")
                        if snaps:
                            from gmlx.cache.snapshot import release_decode_snaps

                            release_decode_snaps(snaps)
                        continue
                    if solo and _retires_live(stash, self.prompt_cache):
                        _plain_retire(stash, self.prompt_cache)
                    elif batched_ok:
                        if _batched_ckpt_retire_suppressed(
                            stash, self.prompt_cache, i
                        ):
                            continue
                        from gmlx.cache.snapshot import _row_snapshot, row_snapshot
                        if any(
                            getattr(c, "is_paged_batch", False)
                            for c in self.prompt_cache
                        ):
                            # Borrow live PagedKVCache / PagedWindowKVCache rows
                            # so both exact and ckpt retirement store zero-copy
                            # PageSpans instead of copying the leaving row dense.
                            paged_rows = []
                            for c in self.prompt_cache:
                                bsz = (
                                    int(getattr(c, "batch_size", 0))
                                    if hasattr(c, "batch_size")
                                    else len(getattr(c, "rows", ()))
                                )
                                if getattr(c, "is_paged_batch", False) and 0 <= i < bsz:
                                    rc = c.row_cache(i)
                                    if getattr(rc, "is_paged", False):
                                        paged_rows.append(rc)
                                        continue
                                one = _row_snapshot([c], i, lazy=True)
                                if one is None or len(one) != 1:
                                    paged_rows = None
                                    break
                                paged_rows.append(one[0])
                            rows = paged_rows
                        elif stash.get("mode") == "exact" and any(
                                getattr(c, "cluster_remote", False)
                                for c in self.prompt_cache):
                            # An exact store copies a lazy row once: a
                            # remote segment's row is one clone there.
                            rows = _row_snapshot(self.prompt_cache, i, lazy=True)
                        else:
                            rows = row_snapshot(self.prompt_cache, i)
                        if rows is None:
                            _log.info("APC retire skipped: row %d "
                                      "extract unavailable", i)
                            snaps = stash.get("snaps")
                            if snaps:
                                from gmlx.cache.snapshot import release_decode_snaps

                                release_decode_snaps(snaps)
                        else:
                            _plain_retire(stash, rows)
                    else:
                        _log.info("APC retire skipped: row %d needs a row "
                                  "extract, GMLX_APC_RETIRE_BATCH=0", i)
                        snaps = stash.get("snaps")
                        if snaps:
                            from gmlx.cache.snapshot import release_decode_snaps

                            release_decode_snaps(snaps)
        except Exception:
            _log.warning("APC plain retire hook failed; continuing", exc_info=True)
        _orig_filter(self, keep)

    def _extend_with_ckpt(self, other):
        try:
            _lift_cache_stash(self)
            _lift_cache_stash(other)
            other_reg = getattr(other, "_kq_apc_retire_rows", None)
            if other_reg:
                _retire_rows(self).update(other_reg)
                other._kq_apc_retire_rows = {}
        except Exception:
            _log.warning("APC retire stash carry failed; continuing",
                         exc_info=True)
        _orig_extend(self, other)

    _step_with_ckpt.__dict__[_PLAIN_DECODE_FLAG] = True
    _filter_with_ckpt.__dict__[_PLAIN_DECODE_FLAG] = True
    _extend_with_ckpt.__dict__[_PLAIN_DECODE_FLAG] = True
    GenerationBatch._step = link(_step_with_ckpt, _orig_step)
    GenerationBatch.filter = link(_filter_with_ckpt, _orig_filter)
    GenerationBatch.extend = link(_extend_with_ckpt, _orig_extend)
