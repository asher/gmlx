# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Recorded layers for DeepSeek-V4.1 at decode and verify widths.

A call of 1 to 8 rows on the GPU fused hyper-connection route runs each
layer's attention middle plain (cache append, compressor pool, indexer
score/select, attention core) and everything between two middles as a kq
recorded graph: the previous layer's attention epilogue, FFN, lagged HC
transitions, and this layer's attention front projections, RoPE and QAT.
At an engram layer the boundary splits into ``close_engram`` and ``front``
with the engram lookup plain between them. The last layer ends in
``close_head``, which also runs the final 4-stream collapse and RMSNorm.

A layout runs plain on its first use (letting lazy caches and probes
settle), records on its second, and replays directly as Metal command
encoders after that. Any record kq refuses to replay directly falls back
to plain building. ``invalidate`` drops every record when weights or
modules change.

On by default when mlx-kquant provides the direct graph and lagged HC
primitives; ``GMLX_DS41_RECORDS=0`` turns it off.
"""

from __future__ import annotations

import operator

import mlx.core as mx

from gmlx.envflags import env_bool, env_int
from gmlx.models.deepseek_v4.hyper_connection import hc_expand_m1
from gmlx.models.kq_levers import (
    RecordTable,
    has_lora,
    module_leaves,
    record_graph,
    replay_graph,
)
from gmlx.stream.moe_experts import control_dicts, controls_on

MIN_ROWS, MAX_ROWS = 1, 8

_ON: list = [None]
_EPOCH = [0]
_BLOCKED = [False]
_HELD = [0]
_MAX: list = [None]
STATS = {"recorded": 0, "replayed": 0, "built": 0, "plain": 0}
DIRECT_ONLY = [True]
LEVEL = 1
_CHECKED: set = set()


def enabled() -> bool:
    """Whether recorded direct replay is enabled for DeepSeek-V4.1."""
    if _ON[0] is None:
        on = env_bool("GMLX_DS41_RECORDS", True)
        if on:
            try:
                import mlx_kquant as kq

                on = (
                    hasattr(kq, "fuse_graph")
                    and hasattr(kq, "env_cache")
                    and hasattr(kq, "hc_sinkhorn_collapse_lag")
                )
            except ImportError:
                on = False
        _ON[0] = on
    return _ON[0]


def invalidate(block: bool = False) -> None:
    """Drop every recorded graph. ``block`` disables recording for the
    process when weights are swapped around layer calls."""
    _EPOCH[0] += 1
    if block:
        _BLOCKED[0] = True


def _max_handles() -> int:
    if _MAX[0] is None:
        _MAX[0] = max(1, env_int("GMLX_DS41_RECORDS_MAX", 2048))
    return _MAX[0]


def _release(table: dict) -> None:
    import mlx_kquant as kq

    for segs in table.values():
        if isinstance(segs, dict):
            _release_segs(kq, segs)
    table.clear()


def _release_segs(kq, segs: dict) -> None:
    for rec in segs.values():
        if isinstance(rec, tuple):
            _CHECKED.discard(rec[0])
            kq.fuse_release(rec[0])
            _HELD[0] -= 1
    segs.clear()


def _leaves(layers, heads):
    """(containers, keys, values) frozen by the records: every array and
    module under ``layers`` (except ``engram``) and ``heads``."""
    import mlx.nn as nn

    out = []
    for head in heads:
        module_leaves(head, out)
    for i, layer in enumerate(layers):
        out.append((layers, i, layer))
        for k, v in layer.items():
            if k == "engram":
                continue
            if isinstance(v, mx.array):
                out.append((layer, k, v))
            elif isinstance(v, (dict, list, tuple)):
                if isinstance(v, nn.Module):
                    out.append((layer, k, v))
                module_leaves(v, out)
    return tuple(zip(*out))


def _same(leaves) -> bool:
    conts, keys, vals = leaves
    try:
        return all(map(operator.is_, map(operator.getitem, conts, keys),
                       vals))
    except (KeyError, IndexError):
        return False


def _table(model):
    """(records by layout, MoE control dicts), cleared when the epoch
    moves or any frozen array/module is replaced."""
    layers = model.layers
    heads = (model.norm,)
    recs = vars(model).get("_ds41_records")
    if (recs is None or recs[0] != _EPOCH[0] or recs[3] is not layers
            or not all(map(operator.is_, recs[5], heads))
            or not _same(recs[2])):
        if recs is not None:
            _release(recs[1])
        dicts = [d for layer in layers for d in control_dicts(layer.ffn)]
        recs = (_EPOCH[0], RecordTable(_release), _leaves(layers, heads),
                layers, dicts, heads)
        object.__setattr__(model, "_ds41_records", recs)
    return recs[1], recs[4]


@mx.compile
def _hc_collapse_4(x: mx.array, pre: mx.array) -> mx.array:
    """Four-stream collapse without Sum so close_head stays on kq's
    direct-replay primitive list."""
    xf = x.astype(mx.float32)
    p = pre[..., None]
    y = p[:, :, 0] * xf[:, :, 0]
    y = y + p[:, :, 1] * xf[:, :, 1]
    y = y + p[:, :, 2] * xf[:, :, 2]
    y = y + p[:, :, 3] * xf[:, :, 3]
    return y.astype(x.dtype)


def _warm_constants(model) -> None:
    """Materialize lazy RoPE frequency tables and QAT probes before
    recording so tapes capture constant buffers instead of setup ops."""
    from gmlx.models.deepseek_v41 import model as dm

    dm._qat_fused("kv")
    dm._qat_fused("indexer")
    freqs = []
    for layer in model.layers:
        attn = layer.attn
        freqs.append(attn.rope._get_freqs(attn.head_dim, False))
        freqs.append(attn.rope._get_freqs(attn.head_dim, True))
        freqs.append(attn.rope.tail_freqs(inverse=False))
        freqs.append(attn.rope.tail_freqs(inverse=True))
        if attn.is_index_source:
            freqs.append(attn.rope._get_freqs(attn.indexer.head_dim, False))
    if freqs:
        mx.eval(*freqs)


def _refused(kq, segs: dict, name, rec) -> bool:
    state = kq.fused_direct_info(rec[0]).get("state")
    if state == "replay":
        _CHECKED.add(rec[0])
    elif state == "refused":
        kq.fuse_release(rec[0])
        _HELD[0] -= 1
        segs[name] = "built"
        return True
    return False


def _segment(segs: dict, name, ins: list, build, epoch: int) -> list:
    if epoch != _EPOCH[0]:
        STATS["built"] += 1
        return build(*ins)
    rec = segs.get(name)
    if isinstance(rec, tuple):
        if rec[0] not in _CHECKED and DIRECT_ONLY[0]:
            import mlx_kquant as kq

            if _refused(kq, segs, name, rec):
                STATS["built"] += 1
                return build(*ins)
        STATS["replayed"] += 1
        return replay_graph(rec, ins)
    outs = build(*ins)
    if rec is None:
        made = None
        if _HELD[0] < _max_handles():
            made = record_graph(ins, outs, DIRECT_ONLY[0], LEVEL)
        if made is None:
            segs[name] = "built"
        else:
            segs[name] = made
            _HELD[0] += 1
            STATS["recorded"] += 1
            return outs
    STATS["built"] += 1
    return outs


def run(
    model,
    h: mx.array,
    pre_mix: mx.array,
    mask,
    cache,
    offset,
    row_ids,
    slot_rows,
    layer_rows,
    engram_mask,
    capture_layers,
):
    """Run ``DeepseekV41Model`` layers through kq records, or return None
    when the plain fused walk must run."""
    if _BLOCKED[0]:
        recs = vars(model).pop("_ds41_records", None)
        if recs is not None:
            _release(recs[1])
        return None
    B, L, H = h.shape[0], h.shape[1], h.shape[2]
    if (
        B < 1
        or L < 1
        or not MIN_ROWS <= B * L <= MAX_ROWS
        or H != 4
        or model.training
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None
    if isinstance(offset, int):
        at = mx.array(offset, dtype=mx.int32)
    elif isinstance(offset, mx.array) and (
        offset.ndim == 0 or (offset.ndim == 1 and offset.shape[0] == B)
    ):
        at = mx.contiguous(
            offset if offset.dtype == mx.int32 else offset.astype(mx.int32)
        )
    else:
        return None
    layers = model.layers
    if any(
        layer.ffn.gate.hash
        or layer.attn.sharding_group is not None
        or layer.ffn.sharding_group is not None
        for layer in layers
    ):
        return None
    table, dicts = _table(model)
    if controls_on(dicts):
        return None
    need_idx = _need_indexer(model, cache, L)
    key = (B, L, h.dtype, row_ids is not None, at.ndim, need_idx)
    segs = table.get(key)
    if segs is None:
        table[key] = "plain" if any(map(has_lora, layers)) else False
        STATS["plain"] += 1
        return None
    if segs == "plain":
        STATS["plain"] += 1
        return None
    if segs is False:
        _warm_constants(model)
        segs = table[key] = {}
    return _walk(
        model, segs, h, pre_mix, mask, cache, offset, at, row_ids,
        slot_rows, layer_rows, engram_mask, capture_layers, _EPOCH[0],
        need_idx,
    )


def _need_indexer(model, cache, L: int) -> bool:
    """Whether any kv-source pool can exceed index_topk after this step."""
    args = model.args
    if not args.index_source_layers or not args.kv_source_layers:
        return False
    from gmlx.cache.kv_cache import CacheList

    topk = int(args.index_topk)
    for src in args.kv_source_layers:
        if src >= len(cache) or cache[src] is None:
            continue
        _, pool_cache, _ = model._split_cache(src, cache[src], CacheList)
        ratio = max(1, int(args.compress_ratios[src]))
        cur = 0 if pool_cache is None else int(pool_cache.size())
        if cur + (L + ratio - 1) // ratio + 1 > topk:
            return True
    return False


def _walk(
    model,
    segs: dict,
    h: mx.array,
    pre_mix: mx.array,
    mask,
    cache,
    offset,
    at: mx.array,
    row_ids,
    slot_rows,
    layer_rows,
    engram_mask,
    capture_layers,
    epoch: int,
    need_idx: bool,
):
    from gmlx.cache.kv_cache import CacheList
    from gmlx.models.deepseek_v41 import model as dm
    from gmlx.models.deepseek_v41.model import SharedStreams

    layers = model.layers
    hook = dm._VERIFY_LAYER_HOOK
    streams = SharedStreams()
    shared_rows = None
    cap_set = set(capture_layers) if capture_layers is not None else ()
    captures = {} if cap_set else None
    carry = None

    for i, layer in enumerate(layers):
        prev = layers[i - 1] if i else None
        engram = layer.engram is not None and row_ids is not None
        if carry is None or engram:
            if carry is not None:
                def close_engram(raw, hp, apre, apost, acomb, at_in, p=prev):
                    x = p.attn.epilogue(raw, at_in)
                    h_mid, (x_ffn, fpre, fpost, fcomb) = (
                        p.ffn_hc.fused_lag_expand(
                            (x, hp, apost, acomb), p.ffn_norm.weight, apre
                        )
                    )
                    y = p.ffn(x_ffn, None, None)
                    return [hc_expand_m1(y, h_mid, fpost, fcomb), fpre]

                h, pre_mix = _segment(
                    segs, ("close_engram", i - 1), [*carry, at],
                    close_engram, epoch,
                )
            if hook is not None:
                h = hook(i, h)
            if engram:
                rows = None
                if slot_rows is not None:
                    rows = slot_rows[layer.engram_slot]
                elif i in layer_rows:
                    rows = layer_rows[i]
                elif model.engram_embed is not None:
                    if shared_rows is None:
                        shared_rows = model.engram_embed(row_ids)
                    rows = shared_rows[:, :, layer.engram_slot]
                h = layer.engram(
                    h, row_ids[:, :, layer.engram_slot, :],
                    engram_mask, rows=rows,
                )
            if i in cap_set:
                captures[i] = h.mean(axis=2)

            def front(h_in, p_in, at_in, lyr=layer):
                mixes_raw, ssq = lyr.attn_hc.front_m1(h_in)
                x, apre, apost, acomb = lyr.attn_hc.lag_collapse_m1(
                    h_in, mixes_raw, ssq, lyr.attn_norm.weight, p_in
                )
                return [
                    apre, apost, acomb,
                    *lyr.attn.front(x, at_in, want_indexer=need_idx),
                ]

            outs = _segment(
                segs, ("front", i), [h, pre_mix, at], front, epoch,
            )
            attn_pre, attn_post, attn_comb, q, kv = outs[:5]
            extra = outs[5:]
        else:
            def boundary(
                raw, hp, apre, apost, acomb, at_in, lyr=layer, p=prev
            ):
                x = p.attn.epilogue(raw, at_in)
                h_mid, (x_ffn, fpre, fpost, fcomb) = (
                    p.ffn_hc.fused_lag_expand(
                        (x, hp, apost, acomb), p.ffn_norm.weight, apre
                    )
                )
                y = p.ffn(x_ffn, None, None)
                h_next, (x_attn, npre, npost, ncomb) = (
                    lyr.attn_hc.fused_lag_expand(
                        (y, h_mid, fpost, fcomb), lyr.attn_norm.weight, fpre
                    )
                )
                return [
                    h_next, npre, npost, ncomb,
                    *lyr.attn.front(x_attn, at_in, want_indexer=need_idx),
                ]

            outs = _segment(
                segs, ("boundary", i), [*carry, at], boundary, epoch,
            )
            h, attn_pre, attn_post, attn_comb, q, kv = outs[:6]
            extra = outs[6:]
            if hook is not None:
                q = hook(i, q)
            if i in cap_set:
                captures[i] = h.mean(axis=2)

        caches = model._split_cache(i, cache[i], CacheList)
        raw = layer.attn.middle(
            q, kv, extra, mask, caches, offset, streams,
            want_indexer=need_idx,
        )
        carry = (raw, h, attn_pre, attn_post, attn_comb)

    last = layers[-1]

    def close_head(raw, hp, apre, apost, acomb, at_in):
        x = last.attn.epilogue(raw, at_in)
        h_mid, (x_ffn, fpre, fpost, fcomb) = last.ffn_hc.fused_lag_expand(
            (x, hp, apost, acomb), last.ffn_norm.weight, apre
        )
        y = last.ffn(x_ffn, None, None)
        h_last = hc_expand_m1(y, h_mid, fpost, fcomb)
        return [model.norm(_hc_collapse_4(h_last, fpre))]

    out = _segment(
        segs, ("close_head", len(layers) - 1), [*carry, at], close_head, epoch,
    )[0]
    if capture_layers is not None:
        return out, [captures[i] for i in capture_layers]
    return out


def stats(model) -> dict:
    """Counts and direct-replay info for records held under ``model``."""
    import mlx_kquant as kq

    out = {
        "records": 0,
        "states": {},
        "refused": {},
        "replays": 0,
        "plain_runs": 0,
        "opened": 0,
        "kept_bytes": 0,
        "scratch_max_bytes": 0,
        "pool_bytes": 0,
        **STATS,
    }
    recs = vars(model).get("_ds41_records")
    for segs in (recs[1].values() if recs is not None else ()):
        if not isinstance(segs, dict):
            continue
        for rec in segs.values():
            if not isinstance(rec, tuple):
                continue
            out["records"] += 1
            info = kq.fused_direct_info(rec[0])
            st = info.get("state", "")
            out["states"][st] = out["states"].get(st, 0) + 1
            for k in ("replays", "plain_runs", "opened", "kept_bytes"):
                out[k] += int(info.get(k) or 0)
            out["scratch_max_bytes"] = max(
                out["scratch_max_bytes"], int(info.get("scratch_bytes") or 0)
            )
            out["pool_bytes"] = int(info.get("pool_bytes") or 0)
            if st == "refused":
                why = (
                    info.get("reason", ""),
                    tuple(info.get("primitives", ()) or ()),
                )
                out["refused"][why] = out["refused"].get(why, 0) + 1
    return out
