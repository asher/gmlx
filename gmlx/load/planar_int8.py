"""Planar INT8 runtime modules and fused MoE blocks.

Loads zero-copy ``GGML_TYPE_I8`` weight tensors paired with separate
``.qscale`` tensors (per-channel F32 ``[N]`` / ``[E, N]`` or grouped F16/BF16/F32
``[N, G]`` / ``[E, N, G]``) and dispatches through ``mlx_kquant.planar_int8_*``.

``KQuantInt8Linear`` intentionally omits ``kquant_type`` so legacy K-quant
wire-byte fast paths never pass ``int8`` tensors to ``kq.quantized_matmul``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

PLANAR_INT8_CODEC = "planar_i8"


def _require_kq_planar_int8():
    import mlx_kquant as kq

    if not hasattr(kq, "planar_int8_matmul"):
        raise RuntimeError(
            "Planar INT8 GGUF weights require an mlx-kquant build with "
            "planar_int8_* ops (mlx-kquant >= 0.5.22)."
        )
    return kq


class KQuantInt8Linear(nn.Module):
    """Linear layer backed by zero-copy planar int8 weights + qscale."""

    is_planar_int8 = True

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        bias: bool = False,
        qscale_shape: tuple[int, ...] | None = None,
        qscale_dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        self.weight = mx.zeros((output_dims, input_dims), dtype=mx.int8)
        self.qscale = mx.zeros(
            qscale_shape if qscale_shape is not None else (output_dims,),
            dtype=qscale_dtype,
        )
        if bias:
            self.bias = mx.zeros((output_dims,))
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        kq: Any = _require_kq_planar_int8()
        w = self["weight"]
        qs = self["qscale"]
        # Mirror KQuantLinear: float32 activations promote to bfloat16 so
        # downstream fused attention/GDN/HC kernels stay in 16-bit and M>=2
        # takes NAX rows_nax instead of reading weights M times.
        if x.dtype == mx.float32:
            x = x.astype(mx.bfloat16)
        y = kq.planar_int8_matmul(x, w, qs)
        if "bias" in self:
            y = y + self["bias"]
        return y

    def _extra_repr(self) -> str:
        n, k = self.weight.shape
        g = self.qscale.shape[-1] if self.qscale.ndim == 2 else 1
        return (
            f"input_dims={k}, output_dims={n}, groups={g}, "
            f"qscale_dtype={self.qscale.dtype}, bias={'bias' in self}"
        )


class KQuantInt8Embedding(nn.Module):
    """Embedding table backed by zero-copy planar int8 weights + qscale."""

    is_planar_int8 = True

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        qscale_shape: tuple[int, ...] | None = None,
        qscale_dtype: mx.Dtype = mx.float32,
        out_dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.dims = dims
        self.out_dtype = out_dtype
        self.weight = mx.zeros((num_embeddings, dims), dtype=mx.int8)
        self.qscale = mx.zeros(
            qscale_shape if qscale_shape is not None else (num_embeddings,),
            dtype=qscale_dtype,
        )
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        kq: Any = _require_kq_planar_int8()
        if x.size == 0:
            return mx.zeros((*x.shape, self.dims), dtype=self.out_dtype)
        idx = x.reshape(-1)
        y = kq.planar_int8_dequantize(
            self["weight"][idx], self["qscale"][idx], dtype=self.out_dtype
        )
        return y.reshape(*x.shape, self.dims)

    def as_linear(self, x: mx.array) -> mx.array:
        kq: Any = _require_kq_planar_int8()
        w = self["weight"]
        qs = self["qscale"]
        if x.dtype == mx.float32:
            x = x.astype(mx.bfloat16)
        return kq.planar_int8_matmul(x, w, qs)

    def _extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, dims={self.dims}, "
            f"qscale_dtype={self.qscale.dtype}"
        )


class KQuantInt8SwitchLinear(nn.Module):
    """MoE expert linear backed by zero-copy planar int8 stack + qscale."""

    is_planar_int8 = True

    def __init__(
        self,
        num_experts: int,
        output_dims: int,
        input_dims: int,
        bias: bool = False,
        qscale_shape: tuple[int, ...] | None = None,
        qscale_dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        self.weight = mx.zeros((num_experts, output_dims, input_dims), dtype=mx.int8)
        self.qscale = mx.zeros(
            qscale_shape
            if qscale_shape is not None
            else (num_experts, output_dims),
            dtype=qscale_dtype,
        )
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        self.freeze()

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        kq: Any = _require_kq_planar_int8()
        w = self["weight"]
        qs = self["qscale"]
        e, n, k = w.shape
        orig_lead = indices.shape
        idx_flat = indices.reshape(-1)
        rows = int(idx_flat.shape[0])
        if rows == 0:
            out_dt = mx.bfloat16 if x.dtype == mx.float32 else x.dtype
            return mx.zeros((*orig_lead, 1, n), dtype=out_dt)

        # Broadcast x to [rows, k] matching SwitchLinear semantics.
        if x.ndim >= 2 and x.shape[-2] == 1:
            x_b = mx.broadcast_to(x, (*orig_lead, 1, k)).reshape(rows, k)
        else:
            x_b = x.reshape(rows, k)

        use_seg = (
            (sorted_indices or rows >= 64)
            and mx.default_device().type == mx.DeviceType.gpu
            and hasattr(kq, "planar_int8_gather_seg")
            and hasattr(kq, "expert_tile_map")
            and x_b.dtype in (mx.bfloat16, mx.float16, mx.float32)
        )
        if use_seg:
            if x_b.dtype == mx.float32:
                x_b = x_b.astype(mx.bfloat16)
            if sorted_indices:
                se = idx_flat.astype(mx.uint32)
                tr = 32 if rows <= 4096 else 64
                tmap, cnt = kq.expert_tile_map(se, e, tile_rows=tr)
                y = kq.planar_int8_gather_seg(x_b, w, qs, tmap, cnt, tile_rows=tr)
            else:
                order = mx.argsort(idx_flat)
                se = idx_flat[order].astype(mx.uint32)
                tr = 32 if rows <= 4096 else 64
                tmap, cnt = kq.expert_tile_map(se, e, tile_rows=tr)
                y_s = kq.planar_int8_gather_seg(
                    x_b, w, qs, tmap, cnt, tile_rows=tr, x_rows=order.astype(mx.uint32)
                )
                inv = mx.argsort(order)
                y = y_s[inv]
        else:
            w_sel = kq.planar_int8_dequantize(w[idx_flat], qs[idx_flat], dtype=x_b.dtype)
            y = (x_b[:, None, :] @ mx.swapaxes(w_sel, -1, -2)).squeeze(-2)

        y = y.reshape(*orig_lead, 1, n)
        if "bias" in self:
            y = y + mx.expand_dims(self["bias"][indices], -2)
        return y

    def _extra_repr(self) -> str:
        e, n, k = self.weight.shape
        g = self.qscale.shape[-1] if self.qscale.ndim == 3 else 1
        return (
            f"num_experts={e}, output_dims={n}, input_dims={k}, groups={g}, "
            f"qscale_dtype={self.qscale.dtype}, bias={'bias' in self}"
        )


def view_int8_rows(
    mods: Sequence[Any], weight: mx.array, qscale: mx.array | None
) -> Optional[KQuantInt8Linear]:
    """One KQuantInt8Linear viewing a merged weight + qscale with no copy."""
    if qscale is None or len(mods) < 2:
        return None
    if any(type(m) is not KQuantInt8Linear or "bias" in m for m in mods):
        return None
    if weight.ndim != 2 or weight.dtype != mx.int8:
        return None
    if sum(m.weight.shape[0] for m in mods) != weight.shape[0]:
        return None
    if qscale.shape[0] != weight.shape[0]:
        return None
    if any(m.weight.shape[1] != weight.shape[1] for m in mods):
        return None
    if any(m.qscale.dtype != qscale.dtype or m.qscale.ndim != qscale.ndim for m in mods):
        return None
    if qscale.ndim == 2 and any(m.qscale.shape[1] != qscale.shape[1] for m in mods):
        return None
    fused = KQuantInt8Linear(
        weight.shape[1],
        weight.shape[0],
        bias=False,
        qscale_shape=tuple(qscale.shape),
        qscale_dtype=qscale.dtype,
    )
    fused.weight = weight
    fused.qscale = qscale
    return fused


def _pi8_act_name(switch_glu: Any) -> Optional[str]:
    act = getattr(switch_glu, "activation", None)
    if act is None:
        return None
    name, mod = type(act).__name__, type(act).__module__
    if name == "SwiGLU" and "switch_layers" in mod:
        return "silu"
    if name == "GeGLU" and "gemma4" in mod:
        return "gelu_tanh"
    return None


def _is_pi8_switch_glu(m: Any) -> Optional[str]:
    act = _pi8_act_name(m)
    if act is None:
        return None
    for name in ("gate_proj", "up_proj", "down_proj"):
        p = getattr(m, name, None)
        if type(p) is not KQuantInt8SwitchLinear or "bias" in p:
            return None
    if (
        m.gate_proj.qscale.ndim != m.up_proj.qscale.ndim
        or m.gate_proj.qscale.dtype != m.up_proj.qscale.dtype
        or m.gate_proj.qscale.shape != m.up_proj.qscale.shape
    ):
        return None
    return act


def _is_pi8_shared_expert(sh: Any, n_inter: int, k_hidden: int) -> bool:
    if sh is None:
        return False
    for name in ("gate_proj", "up_proj", "down_proj"):
        p = getattr(sh, name, None)
        if type(p) is not KQuantInt8Linear or "bias" in p:
            return False
    if (
        sh.gate_proj.weight.shape != (n_inter, k_hidden)
        or sh.up_proj.weight.shape != (n_inter, k_hidden)
        or sh.down_proj.weight.shape != (k_hidden, n_inter)
    ):
        return False
    return (
        sh.gate_proj.qscale.shape == sh.up_proj.qscale.shape
        and sh.gate_proj.qscale.dtype == sh.up_proj.qscale.dtype
    )


def _apply_act(g: mx.array, u: mx.array, act: str) -> mx.array:
    if act == "gelu_tanh":
        return nn.gelu_approx(g) * u
    return nn.silu(g) * u


def _pi8_seg_glu_down(
    kq: Any,
    x_act: mx.array,
    inds: mx.array,
    scores: mx.array,
    sm: Any,
    act: str,
    x8_u: Optional[mx.array] = None,
    xs_u: Optional[mx.array] = None,
) -> mx.array:
    """Sorted segmented MoE prefill for planar INT8 experts."""
    wg, sg = sm.gate_proj["weight"], sm.gate_proj["qscale"]
    wu, su = sm.up_proj["weight"], sm.up_proj["qscale"]
    wd, sd = sm.down_proj["weight"], sm.down_proj["qscale"]
    e, _, k_in = wg.shape
    t_tokens, top_k = inds.shape
    rows = t_tokens * top_k

    pack_fn = getattr(kq, "moe_pack_tiles", None)
    if pack_fn is not None:
        tr = 16 if t_tokens <= 256 else (32 if t_tokens <= 512 else 64)
        idx_p = (inds if inds.dtype in (mx.uint32, mx.int32)
                 else inds.astype(mx.uint32))
        tmap, cnt, x_rows, inv_order = pack_fn(idx_p, e, tile_rows=tr)
    else:
        inds_flat = inds.reshape(-1)
        order = mx.argsort(inds_flat)
        sorted_e = inds_flat[order].astype(mx.uint32)
        x_rows = (order // top_k).astype(mx.uint32)
        tr = 32 if t_tokens <= 512 else 64
        tmap, cnt = kq.expert_tile_map(sorted_e, e, tile_rows=tr)
        inv_order = None

    # Quantize unique x rows once for gate+up (reusing caller's x8_u if given).
    gate_g = sg.shape[-1] if sg.ndim == 3 else 1
    up_g = su.shape[-1] if su.ndim == 3 else 1
    if x8_u is None or xs_u is None:
        nax_fn = getattr(kq, "nax_available", None)
        use_preq = (
            mx.default_device().type == mx.DeviceType.gpu
            and callable(nax_fn)
            and bool(nax_fn())
            and hasattr(kq, "int8_quantize_rows")
            and gate_g == up_g
            and rows >= 4096
            and x_act.dtype in (mx.bfloat16, mx.float16, mx.float32)
        )
        if use_preq:
            gs_opt = (k_in // gate_g) if gate_g > 1 else None
            x8_u, xs_u = kq.int8_quantize_rows(x_act, group_size=gs_opt)

    if (
        hasattr(kq, "planar_int8_gather_seg_glu")
        and gate_g == up_g
        and sg.dtype == su.dtype
    ):
        if x8_u is not None and xs_u is not None:
            h = kq.planar_int8_gather_seg_glu(
                x_act, wg, sg, wu, su, tmap, cnt,
                tile_rows=tr, activation=act,
                x_rows=x_rows, x8=x8_u, x_scales=xs_u,
            )
        else:
            h = kq.planar_int8_gather_seg_glu(
                x_act, wg, sg, wu, su, tmap, cnt,
                tile_rows=tr, activation=act, x_rows=x_rows,
            )
    elif x8_u is not None and xs_u is not None:
        x8_s = mx.take(x8_u, x_rows, axis=0)
        xs_s = mx.take(xs_u, x_rows, axis=0)
        g = kq.planar_int8_gather_seg(
            x_act, wg, sg, tmap, cnt, tile_rows=tr, x8=x8_s, x_scales=xs_s
        )
        u = kq.planar_int8_gather_seg(
            x_act, wu, su, tmap, cnt, tile_rows=tr, x8=x8_s, x_scales=xs_s
        )
        h = _apply_act(g, u, act)
    else:
        g = kq.planar_int8_gather_seg(
            x_act, wg, sg, tmap, cnt, tile_rows=tr, x_rows=x_rows
        )
        u = kq.planar_int8_gather_seg(
            x_act, wu, su, tmap, cnt, tile_rows=tr, x_rows=x_rows
        )
        h = _apply_act(g, u, act)

    y_sorted = kq.planar_int8_gather_seg(h, wd, sd, tmap, cnt, tile_rows=tr)
    if inv_order is None:
        inv_order = mx.argsort(order).astype(mx.uint32)
    if hasattr(kq, "gather_mix") and y_sorted.dtype in (mx.bfloat16, mx.float16) and y_sorted.shape[-1] % 4 == 0:
        return kq.gather_mix(y_sorted, inv_order, scores[:, :top_k])
    y_tok = y_sorted[inv_order].reshape(t_tokens, top_k, -1)
    return (y_tok * scores[:, :top_k, None].astype(y_tok.dtype)).sum(axis=1)


_UNSUPPORTED_MOE_BLOCK_ATTRS = (
    "shared_experts",
    "shared_mlp",
    "expert_bias",
    "use_expert_bias",
    "e_score_correction_bias",
    "routed_scaling_factor",
    "gate_act",
    "scoring_func",
    "n_group",
    "shared_expert_combination_strategy",
)


def install_planar_int8_moe_fusion(model: nn.Module) -> int:
    """Swap planar INT8 MoE blocks and SwitchGLUs onto fused planar INT8 paths."""
    import mlx_kquant as kq

    for _op in (
        "planar_int8_moe_glu_gather",
        "planar_int8_gather_qmv_mix",
        "planar_int8_gather_seg",
        "planar_int8_dequantize",
        "expert_tile_map",
    ):
        if not hasattr(kq, _op):
            return 0

    from gmlx.stream.moe_experts import expert_controls_active

    from . import modules as _modules
    from . import router_one as _router_one
    from .modules import (
        _build_router_cat,
        _router_topk,
        router_lane_rows,
        switch_layer_types,
    )

    _, switch_glu_types = switch_layer_types()
    block_cache: dict[tuple[type, str, bool], type] = {}
    glu_cache: dict[tuple[type, str], type] = {}
    swapped_glus: set[int] = set()
    n_swapped = 0

    def _make_block_cls(base: type, act: str, with_shexp: bool) -> type:
        key = (base, act, with_shexp)
        cls = block_cache.get(key)
        if cls is not None:
            return cls

        class _FusedPlanarInt8MoeBlock(base):  # type: ignore[valid-type, misc]
            _is_fused_pi8 = True
            kq_f32_act = mx.bfloat16

            def __call__(self, x: mx.array) -> mx.array:
                if (
                    self.training
                    or not _modules._FUSED_MOE_ENABLED
                    or not _modules._FUSED_MOE_BLOCK_ENABLED
                    or not _modules._kq_fused_device_ok(self, self.switch_mlp)
                    or getattr(self, "sharding_group", None) is not None
                    or expert_controls_active(self)
                    or getattr(self, "_kq_route_replay", None) is not None
                ):
                    return base.__call__(self, x)
                orig_shape = x.shape
                d = orig_shape[-1]
                t_tokens = x.size // d
                if t_tokens == 0:
                    return x
                xf = x.reshape(t_tokens, d)
                x_act = xf.astype(mx.bfloat16) if xf.dtype == mx.float32 else xf

                # Router: mirror _FusedMoeBlock's cat + _router_topk.
                use_router_op = (
                    _modules._FUSED_MOE_ROUTER_ENABLED
                    and hasattr(kq, "moe_router_topk")
                )
                rc = vars(self).get("_kq_router_cat") if use_router_op else False
                if rc is None:
                    rc = _build_router_cat(self)
                    object.__setattr__(self, "_kq_router_cat", rc)
                rc16 = None
                use_mm = bool(getattr(self, "kq_router_mm", False))
                if rc is not False:
                    if (
                        getattr(self, "kq_router_lane", False)
                        and t_tokens <= _router_one.LANE_ROWS
                    ):
                        got = vars(self).get("_kq_router_cat16")
                        if got is None or got[0] is not rc:
                            got = (rc, router_lane_rows(rc))
                            object.__setattr__(self, "_kq_router_cat16", got)
                        rc16 = got[1]
                    inds, scores = _router_topk(
                        kq, x_act, rc, self.top_k, self.norm_topk_prob,
                        mm=use_mm, rc16=rc16,
                    )
                else:
                    logits = self.gate(xf).astype(mx.float32)
                    probs = mx.softmax(logits, axis=-1, precise=True)
                    inds = mx.argpartition(probs, kth=-self.top_k, axis=-1)[
                        ..., -self.top_k :
                    ]
                    top_scores = mx.take_along_axis(probs, inds, axis=-1).astype(
                        mx.float32
                    )
                    if self.norm_topk_prob:
                        top_scores = top_scores / mx.sum(
                            top_scores, axis=-1, keepdims=True
                        )
                    if with_shexp and "shared_expert_gate" in self:
                        sh_g = mx.sigmoid(
                            self.shared_expert_gate(xf).astype(mx.float32)
                        )
                        scores = mx.concatenate([top_scores, sh_g], axis=-1)
                    else:
                        scores = top_scores

                sm = self.switch_mlp
                dedup_max_t = 32 if hasattr(kq, "moe_pack_tiles") else 16
                if t_tokens <= dedup_max_t:
                    if with_shexp:
                        sh = self.shared_expert
                        h = kq.planar_int8_moe_glu_gather(
                            x_act,
                            sm.gate_proj["weight"],
                            sm.gate_proj["qscale"],
                            sm.up_proj["weight"],
                            sm.up_proj["qscale"],
                            inds,
                            activation=act,
                            sw_gate=sh.gate_proj["weight"],
                            ss_gate=sh.gate_proj["qscale"],
                            sw_up=sh.up_proj["weight"],
                            ss_up=sh.up_proj["qscale"],
                        )
                        y = kq.planar_int8_gather_qmv_mix(
                            h,
                            sm.down_proj["weight"],
                            sm.down_proj["qscale"],
                            inds,
                            scores,
                            sw_down=sh.down_proj["weight"],
                            ss_down=sh.down_proj["qscale"],
                        )
                    else:
                        h = kq.planar_int8_moe_glu_gather(
                            x_act,
                            sm.gate_proj["weight"],
                            sm.gate_proj["qscale"],
                            sm.up_proj["weight"],
                            sm.up_proj["qscale"],
                            inds,
                            activation=act,
                        )
                        y = kq.planar_int8_gather_qmv_mix(
                            h,
                            sm.down_proj["weight"],
                            sm.down_proj["qscale"],
                            inds,
                            scores[:, : self.top_k],
                        )
                else:
                    # Quantize unique x_act rows once when NAX W8A8 runs and
                    # share (x8_u, xs_u) across routed MoE and shared expert.
                    sg = sm.gate_proj["qscale"]
                    su = sm.up_proj["qscale"]
                    gate_g = sg.shape[-1] if sg.ndim == 3 else 1
                    up_g = su.shape[-1] if su.ndim == 3 else 1
                    nax_fn = getattr(kq, "nax_available", None)
                    x8_u = xs_u = None
                    if (
                        mx.default_device().type == mx.DeviceType.gpu
                        and callable(nax_fn)
                        and bool(nax_fn())
                        and hasattr(kq, "int8_quantize_rows")
                        and gate_g == up_g
                        and t_tokens * self.top_k >= 4096
                        and x_act.dtype in (mx.bfloat16, mx.float16, mx.float32)
                    ):
                        k_in = sm.gate_proj["weight"].shape[-1]
                        gs_opt = (k_in // gate_g) if gate_g > 1 else None
                        x8_u, xs_u = kq.int8_quantize_rows(x_act, group_size=gs_opt)

                    y = _pi8_seg_glu_down(
                        kq, x_act, inds, scores, sm, act, x8_u=x8_u, xs_u=xs_u
                    )
                    if with_shexp:
                        sh = self.shared_expert
                        sh_pi8 = (
                            "qscale" in sh.gate_proj
                            and "qscale" in sh.up_proj
                            and hasattr(kq, "planar_int8_glu_matmul")
                        )
                        sh_sg = sh.gate_proj["qscale"] if sh_pi8 else None
                        sh_su = sh.up_proj["qscale"] if sh_pi8 else None
                        sh_g = (sh_sg.shape[-1] if sh_sg.ndim == 2 else 1) if sh_sg is not None else 0
                        sh_u = (sh_su.shape[-1] if sh_su.ndim == 2 else 1) if sh_su is not None else -1
                        if (
                            sh_sg is not None
                            and sh_su is not None
                            and sh_g == sh_u
                            and sh_sg.dtype == sh_su.dtype
                        ):
                            if x8_u is not None and sh_g == gate_g:
                                sh_h = kq.planar_int8_glu_matmul(
                                    x_act,
                                    sh.gate_proj["weight"],
                                    sh_sg,
                                    sh.up_proj["weight"],
                                    sh_su,
                                    activation=act,
                                    x8=x8_u,
                                    x_scales=xs_u,
                                )
                            else:
                                sh_h = kq.planar_int8_glu_matmul(
                                    x_act,
                                    sh.gate_proj["weight"],
                                    sh_sg,
                                    sh.up_proj["weight"],
                                    sh_su,
                                    activation=act,
                                )
                            sh_y = sh.down_proj(sh_h)
                        else:
                            sh_y = sh.down_proj(
                                _apply_act(
                                    sh.gate_proj(x_act), sh.up_proj(x_act), act
                                )
                            )
                        if scores.shape[-1] > self.top_k:
                            sh_y = sh_y * scores[:, self.top_k : self.top_k + 1].astype(
                                sh_y.dtype
                            )
                        y = y + sh_y

                return y.reshape(orig_shape)

        _FusedPlanarInt8MoeBlock.__name__ = f"FusedPlanarInt8{base.__name__}"
        block_cache[key] = _FusedPlanarInt8MoeBlock
        return _FusedPlanarInt8MoeBlock

    def _make_glu_cls(base: type, act: str) -> type:
        key = (base, act)
        cls = glu_cache.get(key)
        if cls is not None:
            return cls

        class _FusedPlanarInt8SwitchGLU(base):  # type: ignore[valid-type, misc]
            _is_fused_pi8 = True

            def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
                if (
                    self.training
                    or not _modules._FUSED_MOE_ENABLED
                    or not _modules._kq_fused_device_ok(self)
                ):
                    return _modules._glu_block_call(self, x, indices)
                if indices.ndim >= 2 and x.shape[:-1] == indices.shape[:-1]:
                    k_s = int(indices.shape[-1])
                    t = indices.size // k_s if k_s > 0 else 0
                    if 1 <= t <= 16:
                        lead = indices.shape[:-1]
                        xf = x.reshape(t, x.shape[-1])
                        idx2 = indices.reshape(t, k_s)
                        x_act = (
                            xf.astype(mx.bfloat16)
                            if xf.dtype == mx.float32
                            else xf
                        )
                        h = kq.planar_int8_moe_glu_gather(
                            x_act,
                            self.gate_proj["weight"],
                            self.gate_proj["qscale"],
                            self.up_proj["weight"],
                            self.up_proj["qscale"],
                            idx2,
                            activation=act,
                        )
                        wd = self.down_proj["weight"]
                        sd = self.down_proj["qscale"]
                        k_in = h.shape[-1]
                        idx_f = idx2.reshape(-1)
                        w_sel = kq.planar_int8_dequantize(
                            wd[idx_f], sd[idx_f], dtype=h.dtype
                        )
                        y = (
                            h.reshape(t * k_s, 1, k_in)
                            @ mx.swapaxes(w_sel, -1, -2)
                        ).reshape(*lead, k_s, wd.shape[1])
                        return y.astype(x.dtype) if y.dtype != x.dtype else y
                return _modules._glu_block_call(self, x, indices)

            # Off the GPU this forward is mlx-lm's SwitchGLU body: expert
            # streaming builds that on the CPU stream op by op.
            setattr(__call__, "_kq_glu_body_on_cpu", True)

        _FusedPlanarInt8SwitchGLU.__name__ = f"FusedPlanarInt8{base.__name__}"
        glu_cache[key] = _FusedPlanarInt8SwitchGLU
        return _FusedPlanarInt8SwitchGLU

    # Pass 1: whole MoE blocks (e.g. Qwen4ExpSparseMoeBlock / Qwen3NextSparseMoeBlock).
    for _, m in model.named_modules():
        if getattr(m, "_is_fused_pi8", False):
            sm_done = getattr(m, "switch_mlp", None)
            if sm_done is not None:
                swapped_glus.add(id(sm_done))
            continue
        if type(m).__name__ == "TalkerSparseMoeBlock":
            continue
        if any(hasattr(m, attr) for attr in _UNSUPPORTED_MOE_BLOCK_ATTRS):
            continue
        sm = getattr(m, "switch_mlp", None)
        if sm is None or not isinstance(sm, switch_glu_types):
            continue
        act = _is_pi8_switch_glu(sm)
        if act is None:
            continue
        gate = getattr(m, "gate", None)
        if not (
            isinstance(gate, nn.Linear)
            and "bias" not in gate
            and hasattr(m, "top_k")
            and hasattr(m, "norm_topk_prob")
        ):
            continue
        sh = getattr(m, "shared_expert", None)
        _, n_inter, k_hidden = sm.gate_proj.weight.shape
        if sh is not None:
            sh_gate = getattr(m, "shared_expert_gate", None)
            with_shexp = (
                _is_pi8_shared_expert(sh, n_inter, k_hidden)
                and not hasattr(sh, "activation")
                and not hasattr(sh, "act_fn")
                and isinstance(sh_gate, nn.Linear)
                and "bias" not in sh_gate
            )
            if not with_shexp:
                # Shared expert has a non-planar-int8 dtype, custom activation,
                # or unsupported gate; let SwitchGLU fuse on its own.
                continue
        else:
            if hasattr(m, "shared_expert_gate"):
                continue
            with_shexp = False
        m.__class__ = _make_block_cls(type(m), act, with_shexp)
        swapped_glus.add(id(sm))
        n_swapped += 1

    # Pass 2: remaining standalone planar INT8 SwitchGLU instances.
    for _, m in model.named_modules():
        if (
            id(m) in swapped_glus
            or getattr(m, "_is_fused_pi8", False)
            or not isinstance(m, switch_glu_types)
        ):
            continue
        act = _is_pi8_switch_glu(m)
        if act is None:
            continue
        m.__class__ = _make_glu_cls(type(m), act)
        n_swapped += 1

    return n_swapped
