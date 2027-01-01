# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Recorded layers and whole-layer direct replay for DeepSeek-V4.1.

A call of 1 to 8 rows on the GPU fused hyper-connection route runs each
layer's attention middle plain on kv/index source layers and replays the
segments between them as kq recorded graphs. When mlx-kquant provides
``kv_append``, non-source layers at steady-state window depth (full
exclusively-owned sliding window, and either window-only or sparse top-k
attention over the fixed-capacity pool backing buffer) fold their KV update
and attention core into whole-layer direct records evaluated lazily in the
same MLX command buffer as the rest of the step.

A layout runs plain on its first use (letting lazy caches and probes
settle), records on its second, learns on its next two calls, and replays
directly as Metal command encoders after that. Any record kq refuses falls
back cleanly to split or plain building. ``invalidate`` drops every record
when weights or modules change.

On by default when mlx-kquant provides the direct graph and lagged HC
primitives. ``GMLX_DS41_RECORDS=0`` turns recording off.
"""

from __future__ import annotations

import operator

import mlx.core as mx
import numpy as np

from gmlx.envflags import env_bool, env_int
from gmlx.models.deepseek_v4.hyper_connection import hc_expand_m1
from gmlx.models.deepseek_v41 import ffn_in_kernel as _ffn_in
from gmlx.models.kq_levers import (
    RecordTable,
    has_lora,
    lever_cache_on,
    module_leaves,
    record_graph,
    replay_graph,
)
from gmlx.stream.moe_experts import control_dicts, controls_on

MIN_ROWS, MAX_ROWS = 1, 8

_ON: list = [None]
_WHOLE_ON: list = [None]
_EPOCH = [0]
_HELD = [0]
_MAX: list = [None]
STATS = {
    "recorded": 0,
    "replayed": 0,
    "built": 0,
    "plain": 0,
    "whole_steps": 0,
    "bound_steps": 0,
    "bound_chains": 0,
}
DIRECT_ONLY = [True]
LEVEL = 1
_CHECKED: set = set()
_SLOT_P: dict[int, mx.array] = {}
_WIN_EMPTY: dict[tuple, tuple[mx.array, mx.array]] = {}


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


def _whole_enabled() -> bool:
    """Whether whole-layer direct replay (with kv_append) is available."""
    if not enabled():
        return False
    if _WHOLE_ON[0] is None:
        try:
            import mlx_kquant as kq

            _WHOLE_ON[0] = hasattr(kq, "kv_append")
        except ImportError:
            _WHOLE_ON[0] = False
    return _WHOLE_ON[0]


def invalidate() -> None:
    """Drop every recorded graph."""
    _EPOCH[0] += 1


def _bind_cls_plain_call(mod, cls):
    raw = getattr(cls, "_kq_plain_call", None)
    if raw is None:
        return None
    bind = getattr(raw, "__get__", None)
    bound = bind(mod, cls) if bind is not None else raw
    return bound if callable(bound) else None


def _mod_streamed_or_swapped(mod, d, is_dict: bool, cls, cls_pc, n_tokens: int) -> bool:
    if (
        d.get("_kq_cpu_only")
        or d.get("_kq_weights_swapped")
        or d.get("_kq_feeder") is not None
        or d.get("_kq_decode_feeder") is not None
        or d.get("_kq_stacks_unmapped") is not None
        or (is_dict and dict.get(mod, "_kq_stacks_unmapped") is not None)
    ):
        return True
    if type(mod) is not cls:
        pc = getattr(mod, "_kq_plain_call", None)
    elif "_kq_plain_call" in d:
        pc = d["_kq_plain_call"]
    else:
        pc = cls_pc
    return pc is not None and callable(pc) and not pc(n_tokens)


def _stream_entries(layers):
    """Cached per-module descriptors for each layer's MoE block (``ffn`` and
    ``ffn.switch_mlp``). Reading instance dicts avoids
    ``mlx.nn.Module.__getattr__`` misses on every decode step."""
    entries = []
    for layer in layers:
        ffn = getattr(layer, "ffn", None)
        if ffn is None:
            continue
        for mod in (ffn, getattr(ffn, "switch_mlp", None)):
            if mod is None:
                continue
            cls = type(mod)
            entries.append((
                mod,
                vars(mod),
                isinstance(mod, dict),
                cls,
                _bind_cls_plain_call(mod, cls),
            ))
    return tuple(entries)


def _stream_entries_blocked(entries, n_tokens: int) -> bool:
    """True when any cached MoE block marks streaming, weight swapping, or
    a non-plain ``_CPUOffload`` call at ``n_tokens``."""
    for mod, d, is_dict, cls, cls_pc in entries:
        if _mod_streamed_or_swapped(mod, d, is_dict, cls, cls_pc, n_tokens):
            return True
    return False


def _layers_streamed_or_swapped(layers, n_tokens: int) -> bool:
    """True when any layer's MoE block streams experts, swaps weights, or
    runs a non-plain ``_CPUOffload`` route at ``n_tokens``."""
    for layer in layers:
        ffn = getattr(layer, "ffn", None)
        if ffn is None:
            continue
        for mod in (ffn, getattr(ffn, "switch_mlp", None)):
            if mod is None:
                continue
            cls = type(mod)
            if _mod_streamed_or_swapped(
                mod,
                vars(mod),
                isinstance(mod, dict),
                cls,
                _bind_cls_plain_call(mod, cls),
                n_tokens,
            ):
                return True
    return False


def _max_handles() -> int:
    if _MAX[0] is None:
        _MAX[0] = max(1, env_int("GMLX_DS41_RECORDS_MAX", 2048))
    return _MAX[0]


def _win_empty(B: int, L: int, D: int, dtype) -> tuple[mx.array, mx.array]:
    key = (B, L, D, dtype)
    pair = _WIN_EMPTY.get(key)
    if pair is None:
        ep = mx.zeros((B, 1, D), dtype=dtype)
        ei = mx.zeros((B, L, 0), dtype=mx.int32)
        mx.eval(ep, ei)
        pair = (ep, ei)
        _WIN_EMPTY[key] = pair
    return pair


def _slot_param(slot: int) -> mx.array:
    p = _SLOT_P.get(slot)
    if p is None:
        p = mx.array([slot], dtype=mx.int32)
        mx.eval(p)
        _SLOT_P[slot] = p
    return p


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
                if isinstance(v, nn.Module):
                    # Freeze engram projection/gate weights when folded. Skip
                    # the file/embedding table which stays outside the graph.
                    for ek, ev in v.items():
                        if ek == "embed":
                            continue
                        if isinstance(ev, mx.array):
                            out.append((v, ek, ev))
                        elif isinstance(ev, (dict, list, tuple)):
                            if isinstance(ev, nn.Module):
                                out.append((v, ek, ev))
                            module_leaves(ev, out)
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
        return all(map(operator.is_, map(operator.getitem, conts, keys), vals))
    except (KeyError, IndexError):
        return False


def _table(model):
    """(records by layout, MoE control dicts, MoE stream entries), cleared
    when the epoch moves or any frozen array/module is replaced."""
    layers = model.layers
    heads = (model.norm,)
    recs = vars(model).get("_ds41_records")
    if (
        recs is None
        or recs[0] != _EPOCH[0]
        or recs[3] is not layers
        or not all(map(operator.is_, recs[5], heads))
        or not _same(recs[2])
    ):
        if recs is not None:
            _release(recs[1])
        dicts = [d for layer in layers for d in control_dicts(layer.ffn)]
        stream_entries = _stream_entries(layers)
        recs = (
            _EPOCH[0],
            RecordTable(_release),
            _leaves(layers, heads),
            layers,
            dicts,
            heads,
            stream_entries,
        )
        object.__setattr__(model, "_ds41_records", recs)
    return recs[1], recs[4], recs[6]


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


@mx.compile
def _hc_mean_4(h: mx.array) -> mx.array:
    """Mean over the 4 residual streams as a direct-listed Compiled op."""
    return h.mean(axis=2)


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


def _bound_enabled() -> bool:
    """Whether DeepSeek-V4.1 records run on kq bound sessions."""
    return env_bool("GMLX_DS41_BOUND", True)


def _vb_mod():
    if not _bound_enabled():
        return None
    from gmlx.models.qwen4_exp import verify_bound as _vb

    return _vb


def _record_raw(
    ins: list,
    outs: list,
    *,
    params_idx: int = -1,
    param_ranges: list | None = None,
):
    """Record a direct tape keeping exact input/output order."""
    import mlx_kquant as kq

    if len({id(a) for a in ins}) != len(ins):
        return None
    lever_cache_on()
    kw = {"direct": True, "level": LEVEL}
    vb = _vb_mod()
    if vb is not None:
        kw.update(vb.record_kw())
    if params_idx >= 0:
        kw["params"] = params_idx
        kw["param_ranges"] = param_ranges or []
    try:
        handle = kq.fuse_graph(ins, outs, **kw)
    except (ValueError, RuntimeError, TypeError):
        return None
    if (
        DIRECT_ONLY[0]
        and kq.fused_direct_info(handle).get("state") == "refused"
    ):
        kq.fuse_release(handle)
        return None
    return (handle,)


def _segment(segs: dict, name, ins: list, build, epoch: int, vb=None) -> list:
    if epoch != _EPOCH[0]:
        STATS["built"] += 1
        return build(*ins)
    rec = segs.get(name)
    if isinstance(rec, tuple):
        if rec[0] not in _CHECKED and DIRECT_ONLY[0]:
            import mlx_kquant as kq

            if _refused(kq, segs, name, rec):
                STATS["built"] += 1
                if vb is not None and vb.live:
                    vb.flush()
                return build(*ins)
        STATS["replayed"] += 1
        b0 = vb.bound if (vb is not None and vb.live) else -1
        res = replay_graph(rec, ins, vb=vb)
        if b0 >= 0 and vb.bound > b0:
            STATS["bound_steps"] += 1
        return res
    if vb is not None and vb.live:
        vb.flush()
    outs = build(*ins)
    if rec is None:
        made = None
        if _HELD[0] < _max_handles():
            vbm = _vb_mod()
            bound_kw = bool(vbm is not None and vbm.record_kw())
            made = record_graph(
                ins, outs, DIRECT_ONLY[0], LEVEL, bound=bound_kw
            )
        if made is None:
            segs[name] = "built"
        else:
            segs[name] = made
            _HELD[0] += 1
            STATS["recorded"] += 1
            return outs
    STATS["built"] += 1
    return outs


def _pool_backing(streams):
    """Fixed-capacity backing buffer(s) for a sparse pool cache, or None."""
    from gmlx.models.deepseek_v4.cache import (
        DS4BatchPoolingCache,
        DS4PoolingCache,
    )

    pc = streams.pool_cache
    if pc is None:
        return None
    if isinstance(pc, DS4PoolingCache):
        if pc._pbuf is None or pc._plen <= 0:
            return None
        if pc._fp4:
            codes, scales = pc._pbuf
            return codes, scales, int(codes.shape[1])
        if pc._qbits is not None:
            return None
        return pc._pbuf, None, int(pc._pbuf.shape[1])
    if isinstance(pc, DS4BatchPoolingCache):
        buf = pc.buffer
        if buf is None or pc._n <= 0:
            return None
        return buf, None, int(buf.shape[1])
    return None


def _run_ffn_step(layer, x, hp, apost, acomb, apre):
    """Run lagged FFN HC + FFN norm + MoE, using the fused FFN-in Metal kernel
    when eligible and falling back to separate HC + MoE otherwise."""
    if _ffn_in.ffn_in_fused_ok(layer, x, hp, apost, acomb, apre):
        h_mid, x_ffn, fpre, fpost, fcomb, inds, scores = (
            _ffn_in.run_ffn_in_fused(layer, x, hp, apost, acomb, apre)
        )
        y = layer.ffn._routed(x_ffn, inds, scores)
        y = layer.ffn._with_shared(x_ffn, y, scores)
        return h_mid, y, fpre, fpost, fcomb
    h_mid, (x_ffn, fpre, fpost, fcomb) = layer.ffn_hc.fused_lag_expand(
        (x, hp, apost, acomb), layer.ffn_norm.weight, apre
    )
    y = layer.ffn(x_ffn, None, None)
    return h_mid, y, fpre, fpost, fcomb


_SDPA_ROPE_CAP: list = [None]


def _sdpa_rope_supported() -> bool:
    if _SDPA_ROPE_CAP[0] is None:
        import mlx_kquant as kq

        doc = getattr(getattr(kq, "sdpa_sparse_decode", None), "__doc__", "") or ""
        _SDPA_ROPE_CAP[0] = "rope_freqs" in doc and "o_groups" in doc
    return bool(_SDPA_ROPE_CAP[0])


def _sdpa_rope_env_ok(B: int, L: int) -> bool:
    """Per-step environment and device gate for fused ``sdpa_sparse_decode`` RoPE."""
    if (
        B < 1
        or not (1 <= L <= 16)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or not env_bool("GMLX_DS41_SDPA_ROPE", True)
        or not env_bool("GMLX_DS4_ROPE_KERNELS", True)
        or not _sdpa_rope_supported()
    ):
        return False
    from gmlx.models.deepseek_v4 import model as _v4

    return _v4._sparse_kernel_ok()


def _sdpa_rope_ok_attn(
    attn, B: int, L: int, *, env_ok: bool | None = None
) -> bool:
    """True when fused Q tail-RoPE + O inv-tail-RoPE + grouped store inside
    ``kq.sdpa_sparse_decode`` is eligible for ``attn`` at shape ``(B, L)``."""
    if env_ok is None:
        if not _sdpa_rope_env_ok(B, L):
            return False
    elif not env_ok:
        return False
    rope = attn.rope
    rdims = int(getattr(rope, "dims", 0) or 0)
    return (
        not attn.training
        and hasattr(rope, "tail_freqs")
        and not getattr(rope, "traditional", False)
        and rdims > 0
        and attn.o_groups > 0
        and attn.n_heads % attn.o_groups == 0
        and attn.n_heads > attn.o_groups
        and attn.head_dim in (128, 256, 512)
        and (attn.head_dim - rdims) >= 0
        and (attn.head_dim - rdims) % 8 == 0
    )


def _sdpa_rope_ok(
    layer, B: int, L: int, *, env_ok: bool | None = None
) -> bool:
    """True when fused Q tail-RoPE + O inv-tail-RoPE + grouped store inside
    ``kq.sdpa_sparse_decode`` is eligible for ``layer`` at shape ``(B, L)``."""
    return _sdpa_rope_ok_attn(layer.attn, B, L, env_ok=env_ok)


_WHOLE_DEPS: list = [None]


def _whole_deps():
    deps = _WHOLE_DEPS[0]
    if deps is None:
        from gmlx.cache.host_rows import shift_host_row
        from gmlx.cache.kv_append import mark_ring_own, release_ring, ring_owned
        from gmlx.cache.kv_cache import (
            BatchRotatingKVCache,
            MTP_UNDO_WIDTH,
            RotatingKVCache,
            _ROTATING_UNDO_FIELDS,
            _UNDO_ARMED,
            _rows_unpadded,
            _sliding_notrim,
            _stash_value,
        )
        from gmlx.models.deepseek_v4 import model as _v4
        from gmlx.models.deepseek_v41 import model as dm

        deps = (
            ring_owned,
            mark_ring_own,
            release_ring,
            shift_host_row,
            RotatingKVCache,
            BatchRotatingKVCache,
            _rows_unpadded,
            _sliding_notrim,
            MTP_UNDO_WIDTH,
            _ROTATING_UNDO_FIELDS,
            _UNDO_ARMED,
            _stash_value,
            _v4,
            dm,
        )
        _WHOLE_DEPS[0] = deps
    return deps


def _whole_layer_plan(
    i: int,
    layer,
    prev,
    B: int,
    L: int,
    h_dtype,
    mask,
    offset,
    local_cache,
    streams,
    engram: bool,
    engram_rows,
    engram_mask,
    want_cap: bool,
    small_pool_cache: dict,
    deps,
):
    """Build a whole-layer step descriptor for non-source layer ``i``, or None."""
    (
        ring_owned,
        _,
        _,
        _,
        RotatingKVCache,
        BatchRotatingKVCache,
        _rows_unpadded,
        _sliding_notrim,
        _,
        _,
        _,
        _,
        _v4,
        dm,
    ) = deps

    if layer.attn.is_kv_source or layer.attn.is_index_source:
        return None
    if (
        local_cache is None
        or type(local_cache) not in (RotatingKVCache, BatchRotatingKVCache)
        or local_cache.keys is None
    ):
        return None
    if engram:
        if engram_rows is None or engram_mask is not None:
            return None
    keys = local_cache.keys
    vals = local_cache.values
    max_sz = int(local_cache.max_size)
    if (
        keys.dtype != h_dtype
        or vals is None
        or vals.shape[3] != 0
        or keys.shape[0] != B
        or keys.shape[1] != 1
        or (keys.shape[2] != max_sz if L == 1 else keys.shape[2] < max_sz)
    ):
        return None

    win_mask = None
    cap_key = max_sz
    if L == 1:
        # In-place kv_append mutates the ring buffer, so require sealed
        # exclusive ring ownership (identity-checked via WeakKeyDictionary)
        # and an unmasked full-window step.
        if not ring_owned(local_cache, keys):
            return None
        if type(local_cache) is RotatingKVCache:
            if (
                B != 1
                or mask is not None
                or local_cache.keep != 0
                or max_sz > layer.attn.config.sliding_window
                or local_cache.offset < max_sz
                or local_cache._mtp_undo is not None
            ):
                return None
            slot = 0 if local_cache._idx == max_sz else int(local_cache._idx)
            kv_mode = "kv_append_1"
        elif type(local_cache) is BatchRotatingKVCache:
            # BatchRotatingKVCache.make_mask(..., return_array=True) returns an
            # all-True mask whenever _lengths is None, max_sz <= sliding_window,
            # and every row is unpadded, so win_mask=None is exact here.
            if (
                local_cache._lengths is not None
                or max_sz > layer.attn.config.sliding_window
                or local_cache._offset < max_sz
                or local_cache._mtp_undo is not None
                or not _rows_unpadded(local_cache)
            ):
                return None
            slot = 0 if local_cache._idx == max_sz else int(local_cache._idx)
            kv_mode = "kv_append_b"
        else:
            return None
    else:
        win_len = max_sz - 1 + L
        if (
            B != 1
            or type(local_cache) is not RotatingKVCache
            or local_cache.keep != 0
            or _sliding_notrim()
            or local_cache._idx != keys.shape[2]
            or not isinstance(mask, mx.array)
            or mask.dtype != mx.bool_
            or mask.ndim not in (2, 4)
            or mask.shape[-1] != win_len
            or mask.size not in (L * win_len, B * L * win_len)
        ):
            return None
        if keys.shape[2] > max_sz:
            # _update_concat only reads the last max_sz - 1 rows. Slice a local
            # contiguous view without mutating local_cache until commit so every
            # verify step reuses one tape and plan declines stay side-effect-free.
            keys = mx.contiguous(keys[..., -max_sz:, :])
        slot = -1
        win_mask = mask
        kv_mode = "concat"

    # Determine attention core mode.
    def _win_nax_ok() -> bool:
        if (
            layer.attn.head_dim != 512
            or L > 16
            or h_dtype not in _v4._SPARSE_KERNEL_DTYPES
            or not _v4._sparse_kernel_ok()
        ):
            return False
        return dm._nax_sparse_decode_enabled()

    if not layer.attn.compress_ratio:
        if not _win_nax_ok():
            return None
        attn_mode = "win"
        pool_buf = pool_scales = topk = smask = None
        pool_cap = 0
    else:
        pooled = streams.pooled
        plen = 0 if pooled is None else int(pooled.shape[1])
        if plen == 0:
            if not _win_nax_ok():
                return None
            attn_mode = "win"
            pool_buf = pool_scales = topk = smask = None
            pool_cap = 0
        elif (
            1 <= plen <= layer.attn.index_topk
            and _win_nax_ok()
            and layer.attn.head_dim in _v4._SPARSE_KERNEL_DIMS
            and h_dtype in _v4._SPARSE_KERNEL_DTYPES
            and _v4._sparse_kernel_ok()
        ):
            bk = _pool_backing(streams)
            if bk is None:
                return None
            pool_buf, pool_scales, pool_cap = bk
            k_pad = min(
                int(layer.attn.index_topk),
                1 << max(6, (plen - 1).bit_length()),
            )
            ckey = (id(pooled), plen, k_pad, B, L, streams.ratio)
            cached = small_pool_cache.get(ckey)
            if cached is not None:
                topk, smask = cached
            else:
                pmask = dm._pool_mask(
                    streams.pool_cache, plen, L, offset, streams.ratio
                )
                ar_np = np.arange(k_pad, dtype=np.int32)
                tk_np = np.broadcast_to(
                    np.minimum(ar_np, plen - 1)[None, None, :], (B, L, k_pad)
                ).copy()
                tk = mx.array(tk_np)
                if pmask is None:
                    val_np = np.broadcast_to(
                        (ar_np < plen)[None, None, None, :], (B, 1, L, k_pad)
                    ).copy()
                    smask = mx.array(val_np)
                else:
                    valid = mx.array((ar_np < plen)[None, None, :])
                    smask = mx.contiguous((valid & pmask.sparse(tk))[:, None, :, :])
                topk = tk
                small_pool_cache[ckey] = (topk, smask)
            attn_mode = "sparse"
        elif (
            plen > layer.attn.index_topk
            and streams.topk is not None
            and layer.attn.head_dim in _v4._SPARSE_KERNEL_DIMS
            and h_dtype in _v4._SPARSE_KERNEL_DTYPES
            and streams.topk.dtype in (mx.int32, mx.uint32)
            and streams.topk.ndim == 3
            and streams.topk.shape[:2] == (B, L)
            and _v4._sparse_kernel_ok()
        ):
            bk = _pool_backing(streams)
            if bk is None:
                return None
            pool_buf, pool_scales, pool_cap = bk
            topk = streams.topk
            smask = streams.sparse_mask
            attn_mode = "sparse"
        else:
            return None

    return (
        i,
        layer,
        prev,
        kv_mode,
        slot,
        cap_key,
        attn_mode,
        local_cache,
        keys,
        pool_buf,
        pool_scales,
        pool_cap,
        topk,
        smask,
        engram,
        engram_rows,
        want_cap,
        win_mask,
    )


def _whole_key(
    plan, carry_present: bool, prev_grouped: bool = False, out_grouped: bool = False
) -> tuple:
    (
        i,
        _,
        _,
        kv_mode,
        _,
        cap_key,
        attn_mode,
        _,
        _,
        _,
        pool_scales,
        pool_cap,
        topk,
        smask,
        engram,
        _,
        want_cap,
        _,
    ) = plan
    k_sel = int(topk.shape[-1]) if topk is not None else 0
    return (
        "whole" if carry_present else "whole0",
        i,
        kv_mode,
        cap_key,
        attn_mode,
        pool_cap,
        k_sel,
        pool_scales is not None,
        smask is not None,
        engram,
        want_cap,
        prev_grouped,
        out_grouped,
    )


def _evict_stale_pool_caps(segs: dict, rec_key: tuple) -> None:
    """Release older whole-layer records for the same layer when pool_cap or k_sel grew."""
    tag, layer_i = rec_key[0], rec_key[1]
    cap, k_sel = rec_key[5], rec_key[6]
    if cap <= 0 and k_sel <= 0:
        return
    import mlx_kquant as kq

    stale = [
        k
        for k in list(segs.keys())
        if isinstance(k, tuple)
        and len(k) == len(rec_key)
        and k[0] == tag
        and k[1] == layer_i
        and k[2:5] == rec_key[2:5]
        and k[7:] == rec_key[7:]
        and (
            (cap > 0 and k[5] > 0 and k[5] != cap)
            or (k_sel > 0 and k[6] > 0 and k[6] != k_sel)
        )
    ]
    for k in stale:
        rec = segs.pop(k, None)
        if isinstance(rec, tuple):
            _CHECKED.discard(rec[0])
            kq.fuse_release(rec[0])
            _HELD[0] -= 1


def _whole_extras(plan, at: mx.array, mask) -> list:
    """Fast extra-input list for a warmed whole-layer replay (no closure or
    import allocations)."""
    kv_mode = plan[3]
    slot = plan[4]
    attn_mode = plan[6]
    keys = plan[8]
    extras: list = [at, keys]
    if kv_mode != "concat":
        extras.append(_slot_param(slot))
    else:
        win_mask = plan[17]
        extras.append(win_mask if win_mask is not None else mask)
    if plan[14]:  # engram
        extras.append(plan[15])
    if attn_mode == "sparse":
        extras.append(plan[9])  # pool_buf
        ps = plan[10]
        if ps is not None:
            extras.append(ps)
        extras.append(plan[12])  # topk
        sm = plan[13]
        if sm is not None:
            extras.append(sm)
    return extras


def _build_whole_step(
    plan,
    carry_present: bool,
    at: mx.array,
    mask,
    B: int,
    L: int,
    *,
    prev_grouped: bool = False,
    prev_gf: bool = False,
    out_grouped: bool = False,
    out_gf: bool = False,
):
    """Build (extras, params_offset_in_extras, param_ranges, build_fn, n_carry_out)."""
    import mlx_kquant as kq
    from gmlx.models.deepseek_v4 import rope_kernels as _rk

    (
        _,
        layer,
        prev,
        kv_mode,
        slot,
        cap_key,
        attn_mode,
        _,
        _,
        _,
        pool_scales,
        _,
        _,
        smask,
        engram,
        _,
        want_cap,
        _,
    ) = plan

    extras = _whole_extras(plan, at, mask)
    params_off = 2 if kv_mode != "concat" else -1
    param_ranges = [(0, 0, cap_key - 1)] if kv_mode != "concat" else []

    scale = layer.attn.scale
    has_ps = pool_scales is not None
    has_sm = smask is not None
    has_win_mask = kv_mode == "concat"
    rope_freqs = layer.attn.rope.tail_freqs(inverse=False) if out_grouped else None
    o_groups = layer.attn.o_groups if out_grouped else 0
    _cached_sink = layer.attn._cached_sink

    def _run_attn_core(q, kv_new, p_arg, m_arg, sp_args, at_in):
        if kv_mode != "concat":
            kv_use = kq.kv_append(
                kv_new[0], kv_new[1], slot, params=p_arg, offset_slot=0
            )
            kv_out = (kv_use,)
        else:
            kv_use = mx.concatenate(
                [kv_new[0][..., 1:, :], kv_new[1]], axis=2
            )
            new_keys = mx.contiguous(kv_use[..., -cap_key:, :])
            kv_out = (new_keys, kv_new[1])
        snk = _cached_sink(q.dtype)
        rkw = {}
        if out_grouped:
            rkw = {
                "rope_freqs": rope_freqs,
                "rope_offsets": _rk._offset_vec(
                    at_in, B, layer.attn.rope.freq_scale
                ),
                "rope_o_inv": True,
                "o_groups": o_groups,
                "o_group_first": out_gf,
            }
        if attn_mode == "win":
            ep, ei = _win_empty(B, L, layer.attn.head_dim, q.dtype)
            raw = kq.sdpa_sparse_decode(
                q,
                kv_use,
                ep,
                ei,
                scale,
                sinks=snk,
                win_mask=m_arg if has_win_mask else None,
                **rkw,
            )
        else:
            j = 0
            pbuf = sp_args[j]
            j += 1
            ps = sp_args[j] if has_ps else None
            if has_ps:
                j += 1
            tk = sp_args[j]
            j += 1
            sm = sp_args[j] if has_sm else None
            raw = kq.sdpa_sparse_decode(
                q,
                kv_use,
                pbuf,
                tk,
                scale,
                sinks=snk,
                win_mask=m_arg if has_win_mask else None,
                sel_mask=sm,
                pool_scales=ps,
                **rkw,
            )
        return raw, kv_out

    def build_fn(*args):
        pos = 0
        if carry_present:
            raw_p, hp, apre, apost, acomb = args[0:5]
            pos = 5
        else:
            h_in, p_in = args[0:2]
            pos = 2
        at_in = args[pos]
        old_k = args[pos + 1]
        pos += 2
        if kv_mode != "concat":
            p_arg = args[pos]
            m_arg = None
        else:
            p_arg = None
            m_arg = args[pos]
        pos += 1
        erows = args[pos] if engram else None
        if engram:
            pos += 1
        sp_args = args[pos:]

        if not carry_present:
            h_next = (
                layer.engram(h_in, None, None, rows=erows) if engram else h_in
            )
            mixes_raw, ssq = layer.attn_hc.front_m1(h_next)
            x_attn, npre, npost, ncomb = layer.attn_hc.lag_collapse_m1(
                h_next, mixes_raw, ssq, layer.attn_norm.weight, p_in
            )
        elif engram:
            x = (
                prev.attn.epilogue_grouped(raw_p, B, L, group_first=prev_gf)
                if prev_grouped
                else prev.attn.epilogue(raw_p, at_in)
            )
            h_mid, y, fpre, fpost, fcomb = _run_ffn_step(
                prev, x, hp, apost, acomb, apre
            )
            h_pre = hc_expand_m1(y, h_mid, fpost, fcomb)
            h_next = layer.engram(h_pre, None, None, rows=erows)
            mixes_raw, ssq = layer.attn_hc.front_m1(h_next)
            x_attn, npre, npost, ncomb = layer.attn_hc.lag_collapse_m1(
                h_next, mixes_raw, ssq, layer.attn_norm.weight, fpre
            )
        else:
            x = (
                prev.attn.epilogue_grouped(raw_p, B, L, group_first=prev_gf)
                if prev_grouped
                else prev.attn.epilogue(raw_p, at_in)
            )
            h_mid, y, fpre, fpost, fcomb = _run_ffn_step(
                prev, x, hp, apost, acomb, apre
            )
            h_next, (x_attn, npre, npost, ncomb) = (
                layer.attn_hc.fused_lag_expand(
                    (y, h_mid, fpost, fcomb), layer.attn_norm.weight, fpre
                )
            )

        q, kv = layer.attn.front(
            x_attn, at_in, want_indexer=False, raw_q=out_grouped
        )
        raw, kv_out = _run_attn_core(
            q, (old_k, kv), p_arg, m_arg, sp_args, at_in
        )
        outs = [raw, h_next, npre, npost, ncomb, *kv_out]
        if want_cap:
            outs.append(_hc_mean_4(h_next))
        return outs

    return extras, params_off, param_ranges, build_fn, 5


def _commit_whole_cache_meta(
    plan, step_outs: list, L: int, captures, *, raw_out: mx.array, fused: bool, deps
) -> None:
    """Apply host-side RotatingKVCache / BatchRotatingKVCache metadata updates."""
    (
        _,
        mark_ring_own,
        release_ring,
        shift_host_row,
        _,
        _,
        _,
        _,
        MTP_UNDO_WIDTH,
        _ROTATING_UNDO_FIELDS,
        _UNDO_ARMED,
        _stash_value,
        _,
        _,
    ) = deps

    (
        i,
        _,
        _,
        kv_mode,
        slot,
        max_sz,
        _,
        local_cache,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        want_cap,
        _,
    ) = plan

    if kv_mode == "kv_append_1":
        new_k = step_outs[0] if fused else mx.depends(step_outs[0], raw_out)
        local_cache.keys = new_k
        mark_ring_own(local_cache, new_k, sealed=True)
        local_cache.offset += 1
        local_cache._idx = slot + 1
        if want_cap:
            captures[i] = step_outs[1]
    elif kv_mode == "kv_append_b":
        new_k = step_outs[0] if fused else mx.depends(step_outs[0], raw_out)
        local_cache.keys = new_k
        mark_ring_own(local_cache, new_k, sealed=True)
        if local_cache._idx == max_sz:
            local_cache.rotated = True
        if local_cache.rotated:
            shift_host_row(local_cache, "left_padding", -1)
        local_cache._offset += 1
        shift_host_row(local_cache, "offset", 1)
        local_cache._idx = slot + 1
        if want_cap:
            captures[i] = step_outs[1]
    else:
        new_keys, kv = step_outs[0], step_outs[1]
        if 2 <= L <= MTP_UNDO_WIDTH and getattr(_UNDO_ARMED, "value", False):
            snap = {
                f: _stash_value(f, getattr(local_cache, f))
                for f in _ROTATING_UNDO_FIELDS
            }
            zero_v = mx.zeros(
                (1, 1, L, 0), dtype=local_cache.values.dtype
            )
            local_cache._mtp_undo = (snap, kv, zero_v)
        elif local_cache._mtp_undo is not None:
            local_cache._mtp_undo = None
        local_cache.keys = new_keys
        if local_cache.values.shape[2] != max_sz:
            local_cache.values = mx.zeros(
                (1, local_cache.values.shape[1], max_sz, 0),
                dtype=local_cache.values.dtype,
            )
        release_ring(local_cache)
        local_cache.offset += L
        local_cache._idx = max_sz
        if want_cap:
            captures[i] = step_outs[2]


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
    layers = model.layers
    if vars(model).get("_kq_streaming"):
        recs = vars(model).pop("_ds41_records", None)
        if recs is not None:
            _release(recs[1])
        return None
    if vars(model).get("_ds41_records") is None and _layers_streamed_or_swapped(
        layers, B * L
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
    if any(
        layer.ffn.gate.hash
        or layer.attn.sharding_group is not None
        or layer.ffn.sharding_group is not None
        for layer in layers
    ):
        return None
    table, dicts, stream_entries = _table(model)
    if _stream_entries_blocked(stream_entries, B * L):
        vars(model).pop("_ds41_records", None)
        _release(table)
        return None
    if controls_on(dicts):
        return None
    need_idx = _need_indexer(model, cache, L)
    key = (
        B,
        L,
        h.dtype,
        row_ids is not None,
        at.ndim,
        repr(mx.default_stream(mx.gpu)),
        need_idx,
    )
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
        model,
        segs,
        h,
        pre_mix,
        mask,
        cache,
        offset,
        at,
        row_ids,
        slot_rows,
        layer_rows,
        engram_mask,
        capture_layers,
        _EPOCH[0],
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


def _resolve_engram_rows(model, layer, i, row_ids, slot_rows, layer_rows, shared_box):
    if slot_rows is not None:
        return slot_rows[layer.engram_slot]
    if i in layer_rows:
        return layer_rows[i]
    if model.engram_embed is not None:
        if shared_box[0] is None:
            shared_box[0] = model.engram_embed(row_ids)
        return shared_box[0][:, :, layer.engram_slot]
    return None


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
    n_layers = len(layers)
    B, L = int(h.shape[0]), int(h.shape[1])
    hook = dm._VERIFY_LAYER_HOOK
    streams = SharedStreams()
    shared_box = [None]
    cap_set = set(capture_layers) if capture_layers is not None else ()
    captures = {} if cap_set else None
    carry = None
    carry_grouped = False
    carry_gf = False

    whole_on = (
        _whole_enabled() and DIRECT_ONLY[0] and epoch == _EPOCH[0]
    )
    rope_env_ok = _sdpa_rope_env_ok(B, L)
    small_pool_cache: dict = {}
    deps = _whole_deps() if whole_on else None
    kq = None
    if whole_on:
        import mlx_kquant as kq

    vbm = _vb_mod()
    vb = None
    if vbm is not None and L == 1 and not cap_set:
        vb = vbm.begin_decode(B)

    def _plan_at(idx: int):
        lyr = layers[idx]
        prv = layers[idx - 1] if idx else None
        eng = lyr.engram is not None and row_ids is not None
        er = (
            _resolve_engram_rows(
                model, lyr, idx, row_ids, slot_rows, layer_rows, shared_box
            )
            if eng
            else None
        )
        cw = model._split_cache(idx, cache[idx], CacheList)
        return _whole_layer_plan(
            idx,
            lyr,
            prv,
            B,
            L,
            h.dtype,
            mask,
            offset,
            cw[0],
            streams,
            eng,
            er,
            engram_mask,
            idx in cap_set,
            small_pool_cache,
            deps,
        )

    plan_cache: dict = {}

    def _get_plan(idx: int):
        if idx in plan_cache:
            return plan_cache[idx]
        pl = _plan_at(idx)
        plan_cache[idx] = pl
        return pl

    try:
        i = 0
        while i < n_layers:
            if (
                whole_on
                and vb is not None
                and vb.live
                and hasattr(kq, "bound_call_chain")
            ):
                # Batch consecutive warmed whole-layer records into one
                # GIL-released bound_call_chain call.
                handles: list = []
                step_extras: list = []
                out_carry_counts: list = []
                commit_before: list = []
                plans: list = []
                pl_grps: list = []
                pl_gfs: list = []
                cur_grp = carry_grouped
                j = i
                while j < n_layers:
                    pl = _get_plan(j)
                    if pl is None:
                        break
                    cp = (carry is not None) if j == i else True
                    og = _sdpa_rope_ok(pl[1], B, L, env_ok=rope_env_ok)
                    ogf = og and B > 1 and hasattr(pl[1].attn.wo_a, "call_folded")
                    rk = _whole_key(pl, cp, cur_grp, og)
                    rc_rec = segs.get(rk)
                    if not isinstance(rc_rec, tuple):
                        break
                    if rc_rec[0] not in _CHECKED and _refused(kq, segs, rk, rc_rec):
                        break
                    handles.append(rc_rec[0])
                    step_extras.append(_whole_extras(pl, at, mask))
                    out_carry_counts.append(5)
                    commit_before.append(False)
                    plans.append(pl)
                    pl_grps.append(og)
                    pl_gfs.append(ogf)
                    cur_grp = og
                    j += 1
                if len(handles) >= 2:
                    init_c = list(carry) if carry is not None else [h, pre_mix]
                    done, rc_code, new_c, all_ex = vb.call_chain(
                        handles, init_c, step_extras, out_carry_counts, commit_before
                    )
                    if done > 0:
                        vb.li = i + done - 1
                        STATS["bound_chains"] += 1
                        STATS["bound_steps"] += done
                        for k in range(done):
                            plan_cache.pop(i + k, None)
                            _commit_whole_cache_meta(
                                plans[k],
                                all_ex[k],
                                L,
                                captures,
                                raw_out=new_c[0],
                                fused=True,
                                deps=deps,
                            )
                            STATS["replayed"] += 1
                            STATS["whole_steps"] += 1
                        carry = tuple(new_c)
                        carry_grouped = pl_grps[done - 1]
                        carry_gf = pl_gfs[done - 1]
                        h = carry[1]
                        i += done
                    if rc_code == 0:
                        continue
                    if rc_code not in (4, 5):
                        vb._end(rc_code)

            layer = layers[i]
            prev = layers[i - 1] if i else None
            engram = layer.engram is not None and row_ids is not None
            vb_live = vb is not None and vb.live

            if whole_on:
                plan = plan_cache.pop(i, None) if i in plan_cache else _plan_at(i)
                if plan is not None:
                    c_pres = carry is not None
                    out_grp = _sdpa_rope_ok(layer, B, L, env_ok=rope_env_ok)
                    out_gf = (
                        out_grp
                        and B > 1
                        and hasattr(layer.attn.wo_a, "call_folded")
                    )
                    rkey = _whole_key(plan, c_pres, carry_grouped, out_grp)
                    rec = segs.get(rkey)
                    if isinstance(rec, tuple) and rec[0] not in _CHECKED:
                        if _refused(kq, segs, rkey, rec):
                            rec = "built"
                    if rec != "built":
                        if hook is not None and not vb_live:
                            # The hook only places a buffer boundary, so any
                            # carry member is valid.
                            if carry is not None:
                                carry = (hook(i, carry[0]),) + carry[1:]
                            else:
                                h = hook(i, h)
                        init_in = list(carry) if c_pres else [h, pre_mix]
                        if isinstance(rec, tuple):
                            full_ins = init_in + _whole_extras(plan, at, mask)
                            if vb_live:
                                vb.layer(i)
                                b0 = vb.bound
                                outs = vb.call(rec[0], full_ins)
                                if vb.bound > b0:
                                    STATS["bound_steps"] += 1
                            else:
                                outs = kq.fused_call(rec[0], full_ins)
                            STATS["replayed"] += 1
                            fused = True
                        else:
                            extras, p_off, p_rng, build_fn, _ = _build_whole_step(
                                plan,
                                c_pres,
                                at,
                                mask,
                                B,
                                L,
                                prev_grouped=carry_grouped,
                                prev_gf=carry_gf,
                                out_grouped=out_grp,
                                out_gf=out_gf,
                            )
                            full_ins = init_in + extras
                            if vb_live:
                                vb.flush()
                            outs = build_fn(*full_ins)
                            _evict_stale_pool_caps(segs, rkey)
                            made = None
                            if _HELD[0] < _max_handles():
                                p_idx = len(init_in) + p_off if p_off >= 0 else -1
                                made = _record_raw(
                                    full_ins,
                                    outs,
                                    params_idx=p_idx,
                                    param_ranges=p_rng,
                                )
                            if made is None:
                                segs[rkey] = "built"
                                STATS["built"] += 1
                            else:
                                segs[rkey] = made
                                _HELD[0] += 1
                                STATS["recorded"] += 1
                            fused = False
                        carry = tuple(outs[:5])
                        carry_grouped = out_grp
                        carry_gf = out_gf
                        h = carry[1]
                        _commit_whole_cache_meta(
                            plan,
                            outs[5:],
                            L,
                            captures,
                            raw_out=outs[0],
                            fused=fused,
                            deps=deps,
                        )
                        STATS["whole_steps"] += 1
                        i += 1
                        continue

            if vb_live:
                vb.layer(i)
            src_rope = _sdpa_rope_ok(layer, B, L, env_ok=rope_env_ok)
            if carry is None or engram:
                if carry is not None:
                    cg, cgf = carry_grouped, carry_gf

                    def close_engram(
                        raw, hp, apre, apost, acomb, at_in, p=prev, _g=cg, _gf=cgf
                    ):
                        x = (
                            p.attn.epilogue_grouped(raw, B, L, group_first=_gf)
                            if _g
                            else p.attn.epilogue(raw, at_in)
                        )
                        h_mid, y, fpre, fpost, fcomb = _run_ffn_step(
                            p, x, hp, apost, acomb, apre
                        )
                        return [hc_expand_m1(y, h_mid, fpost, fcomb), fpre]

                    h, pre_mix = _segment(
                        segs,
                        ("close_engram", i - 1, cg),
                        [*carry, at],
                        close_engram,
                        epoch,
                        vb=vb,
                    )
                if hook is not None and not (vb is not None and vb.live):
                    h = hook(i, h)
                if engram:
                    if vb is not None and vb.live:
                        vb.flush()
                    rows = _resolve_engram_rows(
                        model, layer, i, row_ids, slot_rows, layer_rows, shared_box
                    )
                    h = layer.engram(
                        h,
                        row_ids[:, :, layer.engram_slot, :],
                        engram_mask,
                        rows=rows,
                    )
                if i in cap_set:
                    if vb is not None and vb.live:
                        vb.flush()
                    captures[i] = h.mean(axis=2)

                def front(h_in, p_in, at_in, lyr=layer, _rq=src_rope):
                    mixes_raw, ssq = lyr.attn_hc.front_m1(h_in)
                    x, apre, apost, acomb = lyr.attn_hc.lag_collapse_m1(
                        h_in, mixes_raw, ssq, lyr.attn_norm.weight, p_in
                    )
                    return [
                        apre,
                        apost,
                        acomb,
                        *lyr.attn.front(
                            x, at_in, want_indexer=need_idx, raw_q=_rq
                        ),
                    ]

                outs = _segment(
                    segs,
                    ("front", i, src_rope),
                    [h, pre_mix, at],
                    front,
                    epoch,
                    vb=vb,
                )
                attn_pre, attn_post, attn_comb, q, kv = outs[:5]
                extra = outs[5:]
            else:
                cg, cgf = carry_grouped, carry_gf

                def boundary(
                    raw,
                    hp,
                    apre,
                    apost,
                    acomb,
                    at_in,
                    lyr=layer,
                    p=prev,
                    _g=cg,
                    _gf=cgf,
                    _rq=src_rope,
                ):
                    x = (
                        p.attn.epilogue_grouped(raw, B, L, group_first=_gf)
                        if _g
                        else p.attn.epilogue(raw, at_in)
                    )
                    h_mid, y, fpre, fpost, fcomb = _run_ffn_step(
                        p, x, hp, apost, acomb, apre
                    )
                    h_next, (x_attn, npre, npost, ncomb) = (
                        lyr.attn_hc.fused_lag_expand(
                            (y, h_mid, fpost, fcomb),
                            lyr.attn_norm.weight,
                            fpre,
                        )
                    )
                    return [
                        h_next,
                        npre,
                        npost,
                        ncomb,
                        *lyr.attn.front(
                            x_attn, at_in, want_indexer=need_idx, raw_q=_rq
                        ),
                    ]

                outs = _segment(
                    segs,
                    ("boundary", i, cg, src_rope),
                    [*carry, at],
                    boundary,
                    epoch,
                    vb=vb,
                )
                h, attn_pre, attn_post, attn_comb, q, kv = outs[:6]
                extra = outs[6:]
                if hook is not None and not (vb is not None and vb.live):
                    q = hook(i, q)
                if i in cap_set:
                    if vb is not None and vb.live:
                        vb.flush()
                    captures[i] = h.mean(axis=2)

            if vb is not None and vb.live:
                vb.flush()
            caches = model._split_cache(i, cache[i], CacheList)
            if src_rope:
                raw, mid_grp = layer.attn.middle(
                    q,
                    kv,
                    extra,
                    mask,
                    caches,
                    offset,
                    streams,
                    want_indexer=need_idx,
                    raw_q=True,
                    want_grouped_out=True,
                )
                carry_grouped = mid_grp
                carry_gf = bool(
                    mid_grp
                    and B > 1
                    and hasattr(layer.attn.wo_a, "call_folded")
                )
            else:
                raw = layer.attn.middle(
                    q,
                    kv,
                    extra,
                    mask,
                    caches,
                    offset,
                    streams,
                    want_indexer=need_idx,
                )
                carry_grouped = False
                carry_gf = False
            if whole_on and layer.attn.is_index_source:
                # Normalize size-1 slice strides once per index source block so
                # consumer whole-layer records see canonical contiguous layouts.
                if streams.topk is not None:
                    tk_c = mx.contiguous(streams.topk)
                    streams.topk = tk_c.reshape(-1).reshape(tk_c.shape)
                if streams.sparse_mask is not None:
                    sm_c = mx.contiguous(streams.sparse_mask)
                    streams.sparse_mask = sm_c.reshape(-1).reshape(sm_c.shape)
            carry = (raw, h, attn_pre, attn_post, attn_comb)
            i += 1
    finally:
        if vb is not None:
            vbm.end(vb)

    last = layers[-1]
    cg_last, cgf_last = carry_grouped, carry_gf

    def close_head(raw, hp, apre, apost, acomb, at_in, _g=cg_last, _gf=cgf_last):
        x = (
            last.attn.epilogue_grouped(raw, B, L, group_first=_gf)
            if _g
            else last.attn.epilogue(raw, at_in)
        )
        h_mid, y, fpre, fpost, fcomb = _run_ffn_step(
            last, x, hp, apost, acomb, apre
        )
        h_last = hc_expand_m1(y, h_mid, fpost, fcomb)
        return [model.norm(_hc_collapse_4(h_last, fpre))]

    out = _segment(
        segs,
        ("close_head", n_layers - 1, cg_last),
        [*carry, at],
        close_head,
        epoch,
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
