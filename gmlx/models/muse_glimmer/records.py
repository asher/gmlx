# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Whole-layer direct and bound Metal replay for Muse Glimmer.

At decode and speculative-verify widths (1 <= B <= 16, 1 <= L <= 16,
B * L <= 32) on GPU, each dense layer runs as one kq recorded graph holding
projections, fused QK-norm + RoPE (or NoPE), in-place KV append
(``kq.kv_append``), single-dispatch GQA attention (``kq.sdpa_fa_verify``),
attention gate, o_proj, sandwich norm handoff (``kq.add_rmsnorm_norm``),
MLP, and FFN->next-layer norm handoff.

A layout runs plain on its first use (letting caches initialize and seal
exclusive buffer ownership), records on its next call, learns its Metal call
program over the next two calls, and replays all layers through one
GIL-released ``kq.bound_call_chain`` call thereafter. Any cache growth,
compaction, LoRA install, weight swap, or record refusal falls back cleanly
to the fused eager path in ``model.py``.

``GMLX_MUSE_RECORDS=0`` turns recording off.
"""

from __future__ import annotations

import operator
from typing import Any, Optional

import mlx.core as mx

from gmlx.cache.kv_append import (
    INPLACE as _KV_INPLACE,
    mark_ring_own,
    ring_owned,
)
from gmlx.cache.kv_cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    KVCache,
    RotatingKVCache,
    _rows_unpadded,
    shift_host_row,
)
from gmlx.envflags import env_bool, env_int
from gmlx.models.kq_levers import (
    RecordTable,
    gpu_stream_key,
    has_lora,
    lever_cache_on,
    module_leaves,
)

MAX_BATCH = 16
MAX_ROWS = 16
MAX_TOKENS = 32
LEVEL = 2

_ON: list = [None]
_EPOCH = [0]
_HELD = [0]
_MAX: list = [None]
_CHECKED: set = set()
_VB_MOD: list = [None]
_SLOT_P: dict[int, mx.array] = {}
_ENDS_1: dict[int, mx.array] = {}
_ENDS_B: dict[tuple[int, int], mx.array] = {}
_OFF_1: dict[int, mx.array] = {}

STATS = {
    "recorded": 0,
    "replayed": 0,
    "bound_chains": 0,
    "bound_steps": 0,
    "plain": 0,
}

# Command-buffer commit marks ahead of layers in verify chains so the GPU
# starts executing immediately while the host finishes encoding the suffix.
_VERIFY_COMMIT_MARKS = frozenset((2, 6, 16, 32))


def enabled() -> bool:
    if _ON[0] is None:
        on = env_bool("GMLX_MUSE_RECORDS", True)
        if on:
            try:
                import mlx_kquant as kq

                qknr_doc = getattr(getattr(kq, "qk_norm_rope", None), "__doc__", "") or ""
                fa_doc = getattr(getattr(kq, "sdpa_fa_verify", None), "__doc__", "") or ""
                arn_doc = (
                    getattr(getattr(kq, "add_rmsnorm_norm", None), "__doc__", "") or ""
                )
                on = (
                    _KV_INPLACE
                    and hasattr(kq, "fuse_graph")
                    and hasattr(kq, "env_cache")
                    and hasattr(kq, "kv_append")
                    and "next_eps" in arn_doc
                    and "offsets" in qknr_doc
                    and "apply_rope" in qknr_doc
                    and "q_chunks" in fa_doc
                )
            except ImportError:
                on = False
        _ON[0] = on
    return bool(_ON[0])


def invalidate() -> None:
    """Drop every recorded Muse Glimmer graph."""
    _EPOCH[0] += 1


def _max_handles() -> int:
    if _MAX[0] is None:
        _MAX[0] = max(64, env_int("GMLX_MUSE_RECORDS_MAX", 2048))
    return _MAX[0]


def _vb_mod():
    if _VB_MOD[0] is None:
        try:
            from gmlx.models.qwen4_exp import verify_bound as vb

            _VB_MOD[0] = vb if vb.decode_on() else False
        except ImportError:
            _VB_MOD[0] = False
    return _VB_MOD[0] or None


def _slot_param(slot: int) -> mx.array:
    p = _SLOT_P.get(slot)
    if p is None:
        p = mx.array([slot], dtype=mx.int32)
        mx.eval(p)
        if len(_SLOT_P) < 4096:
            _SLOT_P[slot] = p
    return p


def _ends_b1(val: int) -> mx.array:
    e = _ENDS_1.get(val)
    if e is None:
        e = mx.array([val], dtype=mx.int32)
        mx.eval(e)
        if len(_ENDS_1) < 4096:
            _ENDS_1[val] = e
    return e


def _ends_b(B: int, val: int) -> mx.array:
    key = (B, val)
    e = _ENDS_B.get(key)
    if e is None:
        e = mx.full((B,), val, dtype=mx.int32)
        mx.eval(e)
        if len(_ENDS_B) < 4096:
            _ENDS_B[key] = e
    return e


def _off_b1(val: int) -> mx.array:
    o = _OFF_1.get(val)
    if o is None:
        o = mx.array([val], dtype=mx.int32)
        mx.eval(o)
        if len(_OFF_1) < 4096:
            _OFF_1[val] = o
    return o


def _release(table: dict) -> None:
    import mlx_kquant as kq

    for segs in table.values():
        if isinstance(segs, dict):
            _release_segs(kq, segs)
    table.clear()


def _release_segs(kq, segs: dict) -> None:
    for rec in segs.values():
        if isinstance(rec, int):
            _CHECKED.discard(rec)
            kq.fuse_release(rec)
            _HELD[0] -= 1
    segs.clear()


def _leaves(layers, norm):
    out: list = []
    module_leaves(norm, out)
    for i, layer in enumerate(layers):
        out.append((layers, i, layer))
        module_leaves(layer, out)
    return tuple(zip(*out))


def _same(leaves) -> bool:
    conts, keys, vals = leaves
    try:
        return all(map(operator.is_, map(operator.getitem, conts, keys), vals))
    except (KeyError, IndexError):
        return False


def _table(model) -> dict:
    layers = model.layers
    norm = model.norm
    recs = vars(model).get("_mg_records")
    if (
        recs is None
        or recs[0] != _EPOCH[0]
        or recs[3] is not layers
        or recs[4] is not norm
        or not _same(recs[2])
    ):
        if recs is not None:
            _release(recs[1])
        recs = (_EPOCH[0], RecordTable(_release), _leaves(layers, norm), layers, norm)
        object.__setattr__(model, "_mg_records", recs)
    return recs[1]


def _linear_owned(c, prev: int, L: int, dtype) -> bool:
    ks, vs = c.keys, c.values
    if ks is None or vs is None or ks.dtype != dtype or vs.dtype != dtype:
        return False
    if prev + L > ks.shape[2]:
        return False
    own = getattr(c, "_kv_own", None)
    return (
        own is not None
        and own[0] == id(c)
        and own[1] is ks
        and own[2] is vs
        and getattr(c, "_kv_hw", None) == prev
    )


def _plan_layer(layer, c, B: int, L: int, dtype, shared_cache: dict):
    """Validate and describe one layer's cache state for whole-layer replay, or
    return None when the step must run on the eager path."""
    if c is None:
        return None
    tc = type(c)
    if tc is KVCache:
        if B != 1 or layer.use_sliding:
            return None
        prev = int(c.offset)
        if not _linear_owned(c, prev, L, dtype) or c.keys.shape[0] != B:
            return None
        cap = int(c.keys.shape[2])
        end_val = prev + L
        p = _slot_param(prev)
        en = _ends_b1(end_val)
        return ("kv", c, cap, prev, p, en, None, None, 0)

    if tc is BatchKVCache:
        if layer.use_sliding or c._row_ends is not None or c._right_padding is not None:
            return None
        prev = int(c._idx)
        if not _linear_owned(c, prev, L, dtype) or c.keys.shape[0] != B:
            return None
        cap = int(c.keys.shape[2])
        p = _slot_param(prev)
        en = _ends_b(B, prev + L)
        starts = None
        if not _rows_unpadded(c):
            lp = c.left_padding
            if lp.dtype == mx.int32:
                starts = lp
            else:
                key = ("st", id(lp))
                starts = shared_cache.get(key)
                if starts is None:
                    starts = lp.astype(mx.int32)
                    mx.eval(starts)
                    shared_cache[key] = starts
        return ("bkv", c, cap, prev, p, en, None, starts, 0)

    if tc is BufferedRotatingKVCache:
        if B != 1 or c.keep != 0:
            return None
        ks, vs = c.keys, c.values
        if (
            ks is None
            or vs is None
            or ks.shape[0] != B
            or ks.dtype != dtype
            or vs.dtype != dtype
        ):
            return None
        if c._planned_drop(L) != 0 or c._idx + L > ks.shape[2]:
            return None
        if not ring_owned(c, ks, vs):
            return None
        cap = int(ks.shape[2])
        slot = int(c._idx)
        p = _slot_param(slot)
        en = _ends_b1(slot + L)
        off = _off_b1(int(c.offset)) if layer.use_sliding else None
        win = int(layer.self_attn.window or 0)
        return ("buf_rot", c, cap, slot, p, en, off, None, win)

    if tc is RotatingKVCache:
        if B != 1 or L != 1 or c.keep != 0:
            return None
        if layer.self_attn.window is not None and c.max_size > layer.self_attn.window:
            return None
        ks, vs = c.keys, c.values
        if (
            ks is None
            or vs is None
            or ks.shape[0] != B
            or ks.dtype != dtype
            or vs.dtype != dtype
        ):
            return None
        cap = int(ks.shape[2])
        if cap > c.max_size or c._idx > cap or (c._idx >= cap and cap < c.max_size):
            return None
        if not ring_owned(c, ks, vs):
            return None
        slot = 0 if c._idx == c.max_size else int(c._idx)
        valid = min(int(c.offset) + 1, int(c.max_size))
        p = _slot_param(slot)
        en = _ends_b1(valid)
        off = _off_b1(int(c.offset)) if layer.use_sliding else None
        return ("rot1", c, cap, slot, p, en, off, None, 0)

    if tc is BatchRotatingKVCache:
        if L != 1 or c._lengths is not None:
            return None
        if layer.self_attn.window is not None and c.max_size > layer.self_attn.window:
            return None
        ks, vs = c.keys, c.values
        if (
            ks is None
            or vs is None
            or ks.shape[0] != B
            or ks.dtype != dtype
            or vs.dtype != dtype
        ):
            return None
        cap = int(ks.shape[2])
        if cap > c.max_size or c._idx > cap or (c._idx >= cap and cap < c.max_size):
            return None
        unpadded = _rows_unpadded(c)
        if not unpadded and (c.rotated or c._idx >= c.max_size):
            return None
        if not ring_owned(c, ks, vs):
            return None
        slot = 0 if c._idx == c.max_size else int(c._idx)
        valid = min(int(c._offset) + 1, int(c.max_size))
        p = _slot_param(slot)
        en = _ends_b(B, valid)
        off = None
        if layer.use_sliding:
            co = c.offset
            if co.dtype == mx.int32:
                off = co
            else:
                key = ("off", id(co))
                off = shared_cache.get(key)
                if off is None:
                    off = co.astype(mx.int32)
                    mx.eval(off)
                    shared_cache[key] = off
        starts = None
        if not unpadded:
            lp = c.left_padding
            if lp.dtype == mx.int32:
                starts = lp
            else:
                key = ("st", id(lp))
                starts = shared_cache.get(key)
                if starts is None:
                    starts = lp.astype(mx.int32)
                    mx.eval(starts)
                    shared_cache[key] = starts
        return ("brot1", c, cap, slot, p, en, off, starts, 0)

    return None


def _commit_plan(plan, k_out: mx.array, v_out: mx.array, L: int) -> None:
    mode, c, _, slot, _, _, _, _, _ = plan
    if mode == "kv":
        end = slot + L
        c.keys, c.values = k_out, v_out
        c._kv_own = (id(c), k_out, v_out)
        c._kv_hw = end
        c.offset = end
    elif mode == "bkv":
        end = slot + L
        c.keys, c.values = k_out, v_out
        c._kv_own = (id(c), k_out, v_out)
        c._kv_hw = end
        c.offset = c.offset + L
        c._idx = end
    elif mode == "buf_rot":
        c.keys, c.values = k_out, v_out
        mark_ring_own(c, k_out, values=v_out, sealed=True)
        c._idx = slot + L
        c.offset += L
    elif mode == "rot1":
        c.keys, c.values = k_out, v_out
        mark_ring_own(c, k_out, values=v_out, sealed=True)
        c._idx = slot + 1
        c.offset += 1
    elif mode == "brot1":
        c.keys, c.values = k_out, v_out
        mark_ring_own(c, k_out, values=v_out, sealed=True)
        if c._idx == c.max_size:
            c.rotated = True
        if c.rotated:
            shift_host_row(c, "left_padding", -1)
        c._offset += 1
        shift_host_row(c, "offset", 1)
        c._idx = slot + 1


def _build_whole_layer(
    kq,
    mg,
    layer,
    next_norm,
    B: int,
    L: int,
    q_chunks: int,
    n_rows: int,
    win: int,
    want_cap: bool,
    ins: list,
) -> list:
    """Build one whole Muse Glimmer layer graph from symbolic ``ins``."""
    h, x_in, k_buf, v_buf, params, ends = ins[:6]
    idx = 6
    attn = layer.self_attn
    if attn.use_sliding:
        offsets = ins[idx]
        idx += 1
    else:
        offsets = None
    starts = ins[idx] if idx < len(ins) else None

    qq, kk = attn._qk_project_norm_rope(x_in, None, offsets=offsets)
    vv = attn.v_proj(x_in).reshape(B, L, attn.n_kv_heads, attn.head_dim).transpose(
        0, 2, 1, 3
    )
    kb2 = kq.kv_append(k_buf, kk, 0, params=params, offset_slot=0)
    vb2 = kq.kv_append(v_buf, vv, 0, params=params, offset_slot=0)

    q_fold = qq.reshape(B, attn.n_kv_heads * q_chunks, n_rows, attn.head_dim)
    ao = kq.sdpa_fa_verify(
        q_fold, kb2, vb2, attn.scale, L, starts=starts, ends=ends, window=win
    )
    ao = ao.reshape(B, attn.n_heads, L, attn.head_dim).transpose(0, 2, 1, 3).reshape(
        B, L, -1
    )
    ao = mg._gated_mul(ao, attn.gate_proj(x_in))
    r = attn.o_proj(ao)

    h_mid, x_ffn = kq.add_rmsnorm_norm(
        r,
        h,
        layer.post_attention_layernorm.weight,
        layer.pre_feedforward_layernorm.weight,
        layer.post_attention_layernorm.eps,
        next_eps=layer.pre_feedforward_layernorm.eps,
    )
    r_ffn = layer.mlp(x_ffn)
    h_out, x_next = kq.add_rmsnorm_norm(
        r_ffn,
        h_mid,
        layer.post_feedforward_layernorm.weight,
        next_norm.weight,
        layer.post_feedforward_layernorm.eps,
        next_eps=next_norm.eps,
    )
    outs = [h_out, x_next, kb2, vb2]
    if want_cap:
        outs.append(mx.stop_gradient(h_out))
    return outs


def _refused(kq, segs: dict, rkey, handle: int) -> bool:
    state = kq.fused_direct_info(handle).get("state")
    if state == "replay":
        _CHECKED.add(handle)
        return False
    if state == "refused":
        kq.fuse_release(handle)
        _HELD[0] -= 1
        segs[rkey] = "built"
        return True
    return False


def run(
    model,
    h: mx.array,
    cache: list,
    capture_layers: Optional[tuple],
) -> Optional[Any]:
    """Run all Muse Glimmer layers via direct/bound kq records, or return None
    to fall back to the fused eager path."""
    if not enabled() or model.training or not model.layers:
        return None
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    B, L, D_model = h.shape
    if (
        not 1 <= B <= MAX_BATCH
        or not 1 <= L <= MAX_ROWS
        or B * L > MAX_TOKENS
        or h.dtype not in (mx.float16, mx.bfloat16)
        or D_model > 16384
    ):
        return None

    from gmlx.models.muse_glimmer import model as mg

    if not mg._muse_kq_on():
        return None
    args = model.args
    if args.head_dim not in (64, 128, 256) or args.num_attention_heads % args.num_key_value_heads != 0:
        return None
    fold = mg._fa_verify_fold(
        args.num_attention_heads // args.num_key_value_heads, L, args.head_dim
    )
    if fold is None:
        return None
    q_chunks, n_rows = fold

    layers = model.layers
    n_layers = len(layers)
    table = _table(model)
    layout_key = gpu_stream_key(B, L, h.dtype)
    segs = table.get(layout_key)
    if segs is None:
        # First call for this layout runs plain so caches initialize and seal.
        bad = any(
            has_lora(lay)
            or not lay.self_attn._can_fused_qknr(h.dtype)
            or not mg._add_rmsnorm_norm_ok(
                h, h, lay.post_attention_layernorm, lay.pre_feedforward_layernorm
            )
            or not mg._add_rmsnorm_norm_ok(
                h,
                h,
                lay.post_feedforward_layernorm,
                layers[i + 1].input_layernorm if i + 1 < n_layers else model.norm,
            )
            for i, lay in enumerate(layers)
        )
        table[layout_key] = "plain" if bad else False
        STATS["plain"] += 1
        return None
    if segs == "plain":
        STATS["plain"] += 1
        return None

    shared_cache: dict = {}
    plans = []
    for lay, c in zip(layers, cache):
        pl = _plan_layer(lay, c, B, L, h.dtype, shared_cache)
        if pl is None:
            STATS["plain"] += 1
            return None
        plans.append(pl)

    if segs is False:
        segs = table[layout_key] = {}

    import mlx_kquant as kq

    cap_set = set(capture_layers) if capture_layers is not None else set()
    epoch = _EPOCH[0]
    x_norm = layers[0].input_layernorm(h)

    # Check whether every layer already has a warmed, direct-replayable handle.
    rkeys = []
    handles = []
    step_extras = []
    all_ready = True
    for i, (lay, pl) in enumerate(zip(layers, plans)):
        mode, c, cap, slot, p, en, off, starts, win = pl
        want_cap = i in cap_set
        has_starts = starts is not None
        off_shape = None if off is None else off.shape
        rkey = (i, cap, has_starts, off_shape, win, want_cap)
        rkeys.append(rkey)
        ex = [c.keys, c.values, p, en]
        if off is not None:
            ex.append(off)
        if starts is not None:
            ex.append(starts)
        step_extras.append(ex)
        rec = segs.get(rkey)
        if isinstance(rec, int):
            if rec not in _CHECKED:
                _refused(kq, segs, rkey, rec)
            if rec in _CHECKED:
                handles.append(rec)
            else:
                all_ready = False
        else:
            all_ready = False

    captures_by_idx: dict[int, mx.array] = {}

    # Fast path: encode layers 0..n_layers-2 in one GIL-released bound_call_chain
    # and finish layer n_layers-1 via fused_call (giving outputs a real MLX event
    # while running the last layer directly as Metal calls).
    vbm = _vb_mod()
    if (
        all_ready
        and vbm is not None
        and hasattr(kq, "bound_call_chain")
        and n_layers >= 2
    ):
        vb = vbm.begin_decode(B)
        if vb is not None:
            chain_n = n_layers - 1
            commit_before = [
                (L > 1 and j in _VERIFY_COMMIT_MARKS) for j in range(chain_n)
            ]
            out_carry_counts = [2] * chain_n
            try:
                done, _, carry, all_ex = vb.call_chain(
                    handles[:chain_n],
                    [h, x_norm],
                    step_extras[:chain_n],
                    out_carry_counts,
                    commit_before,
                )
            finally:
                vbm.end(vb)
            if done > 0:
                STATS["bound_chains"] += 1
                STATS["bound_steps"] += done
                STATS["replayed"] += done
                for k_idx in range(done):
                    ex_out = all_ex[k_idx]
                    _commit_plan(plans[k_idx], ex_out[0], ex_out[1], L)
                    if k_idx in cap_set:
                        captures_by_idx[k_idx] = ex_out[2]
                h, x_norm = carry[0], carry[1]
            # Run remaining layer(s) via direct fused_call (always at least layer n-1).
            for i in range(done, n_layers):
                outs = kq.fused_call(handles[i], [h, x_norm, *step_extras[i]])
                h, x_norm = outs[0], outs[1]
                _commit_plan(plans[i], outs[2], outs[3], L)
                if i in cap_set:
                    captures_by_idx[i] = outs[4]
                STATS["replayed"] += 1
            if capture_layers is not None:
                return x_norm, [
                    captures_by_idx[idx]
                    for idx in capture_layers
                    if idx in captures_by_idx
                ]
            return x_norm

    # Record / learn path: replay warmed handles via fused_call, record missing ones.
    for i, (lay, pl, rkey, ex) in enumerate(zip(layers, plans, rkeys, step_extras)):
        next_norm = layers[i + 1].input_layernorm if i + 1 < n_layers else model.norm
        want_cap = i in cap_set
        ins = [h, x_norm, *ex]
        rec = segs.get(rkey)
        if isinstance(rec, int) and epoch == _EPOCH[0]:
            if rec in _CHECKED or not _refused(kq, segs, rkey, rec):
                outs = kq.fused_call(rec, ins)
                h, x_norm = outs[0], outs[1]
                _commit_plan(pl, outs[2], outs[3], L)
                if want_cap:
                    captures_by_idx[i] = outs[4]
                STATS["replayed"] += 1
                continue

        outs = _build_whole_layer(
            kq, mg, lay, next_norm, B, L, q_chunks, n_rows, pl[8], want_cap, ins
        )
        if rec is None and epoch == _EPOCH[0] and _HELD[0] < _max_handles():
            lever_cache_on()
            try:
                handle = kq.fuse_graph(
                    ins,
                    outs,
                    direct=True,
                    bound=True,
                    level=LEVEL,
                    params=4,
                    param_ranges=[(0, 0, pl[2] - L)],
                )
            except (ValueError, RuntimeError, TypeError):
                handle = None
            if handle is not None:
                if kq.fused_direct_info(handle).get("state") == "refused":
                    kq.fuse_release(handle)
                    segs[rkey] = "built"
                else:
                    segs[rkey] = handle
                    _HELD[0] += 1
                    STATS["recorded"] += 1
            else:
                segs[rkey] = "built"
        h, x_norm = outs[0], outs[1]
        k_out, v_out = outs[2], outs[3]
        if pl[0] in ("buf_rot", "rot1", "brot1"):
            # Seal unfused build outputs after fuse_graph so Depends stays out of
            # the recorded tape while still ordering the next in-place append.
            k_out = mx.depends(k_out, h)
            v_out = mx.depends(v_out, h)
        _commit_plan(pl, k_out, v_out, L)
        if want_cap:
            captures_by_idx[i] = outs[4]

    if capture_layers is not None:
        return x_norm, [
            captures_by_idx[idx]
            for idx in capture_layers
            if idx in captures_by_idx
        ]
    return x_norm


def stats(model) -> dict:
    """Return record counts and direct-replay states for ``model``."""
    import mlx_kquant as kq

    out = {"records": 0, "states": {}, "refused": {}, **STATS}
    recs = vars(model).get("_mg_records")
    if recs is None:
        return out
    for segs in recs[1].values():
        if not isinstance(segs, dict):
            continue
        for handle in segs.values():
            if not isinstance(handle, int):
                continue
            out["records"] += 1
            info = kq.fused_direct_info(handle)
            st = info.get("state", "")
            out["states"][st] = out["states"].get(st, 0) + 1
            if st == "refused":
                why = (
                    info.get("reason", ""),
                    tuple(info.get("primitives", ()) or ()),
                )
                out["refused"][why] = out["refused"].get(why, 0) + 1
    return out
