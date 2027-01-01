# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Model for Mistral NemoChonk (GGUF arch ``nemochonk``): Nano and Flash.

Reference runtime: llama.cpp ``src/models/nemochonk.cpp``.

Architecture components:
  - 3-stream fp32 wide residual (hyper-connections) across the trunk, with
    pre-resolved read, write and 3x3 retention matrices.
  - 32 Gated DeltaProduct (GDP) linear-attention sublayers with ``R = 3``
    generalized Householder updates per token on a ``[DV=64, DK=128]`` state,
    causal depthwise conv1d (``K = 4``), L2-normalized Q and K, scalar
    softplus decay on update 0, query readout on update ``R - 1``, and
    post-gate per-head RMSNorm over ``DV``.
  - 8 NoPE Sparse Multi-Query Attention (MQA, ``Hq = 16, Hkv = 1, D = 256``)
    sublayers paired with a 4-head, 128-dim Lightning indexer selecting
    ``top_k = 2048`` keys past ``n_kv > 2048`` (dense causal MQA up to 2048).
  - 4 dense non-gated FFN sublayers and 28 Shortcut Latent MoE sublayers
    (512 MXFP4 routed experts at latent dim 768, top-10 sigmoid routing with
    score- or logit-space selection bias, plus 1 full-width shared expert),
    all using tanh-clamped squared ReLU ``relu(16 * tanh(x / 16))^2``.
    Shortcut MoE reads its routed branch from the pre-attention residual
    streams and its shared-expert branch from the post-attention streams.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import partial
from typing import Any, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchMLP
from gmlx.cache.apc_pooling import install_pooled_prefill_batch_gate
from gmlx.cache.attention import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from gmlx.cache.kv_cache import ArraysCache
from gmlx.load.modules import _kq_fused_device_ok, _sorted_rows
from gmlx.load.row_fusion import fuse_float_rows, fuse_kquant_rows, split_rows
from gmlx.models.f32_router import router_linear, router_logits
from gmlx.stream.moe_experts import expert_controls_active
from gmlx.upstream.attn_hd512 import note_route

try:
    from mlx_kquant.nn import KQuantSwitchLinear as _KQuantSwitchLinear
except ImportError:
    _KQuantSwitchLinear = None

from .cache import (
    BatchNemochonkAttnCache,
    NemochonkAttnCache,
    install_nemochonk_apc_support,
)
from .gdp_fused import (
    compute_gdp_gates,
    fused_ok as gdp_fused_ok,
    gdp_decode_fused_block,
    gdp_l2_norm,
    gdp_out_norm,
    gdp_scan,
)
from .gdp_tree import gdp_par_fused_block, gdp_par_ok, gdp_tree_fused_block
from .sparse_tree_attn import sparse_tree_attend
from .hc_kernels import (
    Streams,
    hc_init,
    hc_init_read2_norm,
    hc_init_read_norm,
    hc_read2_norm,
    hc_read_norm,
    hc_write,
    hc_write2_head_norm,
    hc_write2_read2_norm,
    hc_write2_read_norm,
    hc_write_head_norm,
    hc_write_read2_norm,
    hc_write_read_norm,
)

# llama.cpp build_moe_ffn clamps the routing weight sum here before dividing.
_WEIGHT_SUM_FLOOR = 6.103515625e-5
_PREFILL_EVAL_ROWS = 64
_MAX_FLOAT_FUSE_ROWS = 1024
# On real NemoChonk routing (~44 unique experts/L at M=8, ~80 at M=16),
# gather_qmm_seg beats both qmv and qmm_sort starting at 80 pairs (M=8).
_FAST_QMV_MAX_PAIRS = 80
_SEG_PREFILL_MIN_PAIRS = 80

PerLayerInt = Union[int, List[int]]


def _at_layer(val: PerLayerInt, idx: int) -> int:
    if isinstance(val, (list, tuple)):
        return int(val[idx]) if 0 <= idx < len(val) else 0
    return int(val)


@partial(mx.compile, shapeless=True)
def _clamped_relu2_16(x: mx.array) -> mx.array:
    xf = mx.tanh(x.astype(mx.float32) * (1.0 / 16.0)) * 16.0
    yf = mx.maximum(xf, 0.0)
    return (yf * yf).astype(x.dtype)


_F32_MIN_NORMAL = 1.1754943508222875e-38
_F32_MAX = 3.4028234663852886e38


def _f32_relu2_limit_ok(limit: float) -> bool:
    return math.isfinite(limit) and (
        limit <= 0.0 or (_F32_MIN_NORMAL <= limit <= _F32_MAX)
    )


def clamped_relu2(x: mx.array, limit: float = 16.0) -> mx.array:
    """``relu(limit * tanh(x / limit))^2`` computed in fp32 and cast back."""
    if limit == 16.0:
        return _clamped_relu2_16(x)
    xf = x.astype(mx.float32)
    if limit > 0.0:
        xf = mx.tanh(xf * (1.0 / limit)) * limit
    yf = mx.maximum(xf, 0.0)
    return (yf * yf).astype(x.dtype)


class ClampedReLU2(nn.Module):
    def __init__(self, limit: float = 16.0):
        super().__init__()
        self.limit = float(limit)

    def __call__(self, x: mx.array) -> mx.array:
        return clamped_relu2(x, self.limit)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "nemochonk"
    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: PerLayerInt = 1
    head_dim: int = 256
    v_head_dim: int = 256
    intermediate_size: PerLayerInt = 0
    moe_intermediate_size: PerLayerInt = 0
    moe_latent_size: int = 768
    num_experts: int = 512
    num_experts_per_tok: int = 10
    num_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    norm_topk_prob: bool = True
    router_bias_space: str = "score"
    rms_norm_eps: float = 1e-5
    layer_norm_eps: float = 1e-6
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_top_k: int = 2048
    ssm_conv_kernel: int = 4
    ssm_n_group: int = 24
    ssm_state_size: int = 128
    ssm_time_step_rank: int = 24
    ssm_inner_size: int = 1536
    ssm_householder_count: int = 3
    ssm_decay_min: float = 0.0
    hyper_connection_count: int = 3
    relu_clamp: float = 16.0
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    layer_types: Optional[List[str]] = None
    mtp_num_hidden_layers: int = 0
    mtp_num_key_value_heads: int = 1
    mtp_intermediate_size: int = 0
    mtp_moe_intermediate_size: int = 4096
    mtp_has_pre_exp_norm: bool = True

    def __post_init__(self):
        if int(self.hyper_connection_count) != 3:
            raise ValueError(
                f"NemoChonk expected hyper_connection_count == 3, "
                f"found {self.hyper_connection_count}"
            )
        if self.layer_types is None:
            self.layer_types = [
                "mamba" if self.is_recurrent(i) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

    def is_recurrent(self, layer_idx: int) -> bool:
        return _at_layer(self.num_key_value_heads, layer_idx) == 0

    def dense_ffn_dim(self, layer_idx: int) -> int:
        return _at_layer(self.intermediate_size, layer_idx)

    def moe_ffn_dim(self, layer_idx: int) -> int:
        return _at_layer(self.moe_intermediate_size, layer_idx)


# Kept fp32 by loader._FP32_KEEP_BY_MODEL_TYPE["nemochonk"].
FP32_KEEP = (
    ".hc.",
    "hc_head_read",
    ".mlp.gate.weight",
    ".e_score_correction_bias",
    ".ssm_a",
    ".dt_bias",
    ".weights_proj.",
)

_KQ_OPS_CACHE: dict[str, Any] = {}
_KQ_ROUTER_SIGMOID: dict[str, bool] = {}


def _kq_op(name: str):
    if name not in _KQ_OPS_CACHE:
        fn = None
        try:
            import mlx_kquant as kq

            fn = getattr(kq, name, None)
        except ImportError:
            pass
        _KQ_OPS_CACHE[name] = fn
    return _KQ_OPS_CACHE[name]


def _kq_router_supports_sigmoid(op_name: str = "moe_router_topk") -> bool:
    cached = _KQ_ROUTER_SIGMOID.get(op_name)
    if cached is None:
        fn = _kq_op(op_name)
        doc = getattr(fn, "__doc__", "") or ""
        if op_name == "moe_router_topk":
            cached = (
                fn is not None
                and "sigmoid" in doc
                and "bias" in doc
                and "scale" in doc
            )
        else:
            cached = (
                fn is not None
                and "scoring" in doc
                and "bias" in doc
                and "scale" in doc
                and _kq_router_supports_sigmoid("moe_router_topk")
            )
        _KQ_ROUTER_SIGMOID[op_name] = cached
    return cached


def _flag_on(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


class _SkinnyRowLinear(nn.Linear):
    """Bias-free half-precision Linear using kq.skinny_matmul on 1-row inputs."""

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight
        k_dim = x.shape[-1]
        if (
            not self.training
            and k_dim > 0
            and x.size == k_dim
            and x.ndim >= 2
            and k_dim % 4 == 0
            and x.dtype in (mx.bfloat16, mx.float16)
            and w.dtype == x.dtype
            and "bias" not in self
            and mx.default_device() == mx.gpu
            and _flag_on("GMLX_KQ_SKINNY", True)
        ):
            fn = _kq_op("skinny_matmul")
            if fn is not None:
                return fn(x.reshape(1, k_dim), w).reshape(
                    *x.shape[:-1], w.shape[0]
                )
        return super().__call__(x)


class NemochonkGDP(nn.Module):
    """Gated DeltaProduct linear-attention mixer."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dim = args.hidden_size
        self.hidden_size = dim
        self.num_heads = int(args.ssm_n_group)
        self.qk_head_dim = int(args.ssm_state_size)
        self.inner_size = int(args.ssm_inner_size)
        self.v_head_dim = self.inner_size // self.num_heads
        self.num_householder = int(args.ssm_householder_count)
        self.conv_kernel = int(args.ssm_conv_kernel)
        self.decay_min = float(args.ssm_decay_min)
        self.rms_norm_eps = float(args.rms_norm_eps)
        self.l2_eps = 1e-6
        self.q_scale = self.qk_head_dim**-0.5

        self.q_dim = self.num_heads * self.qk_head_dim
        self.k_dim = self.num_householder * self.num_heads * self.qk_head_dim
        self.v_dim = self.num_householder * self.inner_size
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim

        self.q_proj = nn.Linear(dim, self.q_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.k_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_size, dim, bias=False)
        self.gate_proj = nn.Linear(dim, self.inner_size, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel,
            padding=0,
            groups=self.conv_dim,
            bias=False,
        )
        self.alpha_proj = nn.Linear(dim, self.num_heads, bias=False)
        self.beta_proj = nn.Linear(
            dim, self.num_heads * self.num_householder, bias=False
        )
        self.ssm_a = -mx.ones((self.num_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_heads,), dtype=mx.float32)
        self.ssm_norm = nn.RMSNorm(self.inner_size, eps=self.rms_norm_eps)

        object.__setattr__(self, "_qkv_fused", None)
        object.__setattr__(self, "_ab_fused", None)

    def _project_qkv(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        qkv_f = self.get("_qkv_fused")
        if qkv_f is not None:
            xq, xk, xv = split_rows(
                qkv_f, (self.q_dim, self.k_dim, self.v_dim), x
            )
            return xq, xk, xv
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    def _project_ab(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        ab_f = self.get("_ab_fused")
        if ab_f is not None:
            a, b = split_rows(
                ab_f,
                (self.num_heads, self.num_heads * self.num_householder),
                x,
            )
            return a, b
        return self.alpha_proj(x), self.beta_proj(x)

    def _conv_eager(
        self,
        qkv: mx.array,
        conv_state: Optional[mx.array],
        mask: Optional[mx.array],
        lengths: Optional[mx.array],
    ) -> Tuple[mx.array, mx.array]:
        B, T, C = qkv.shape
        n_keep = self.conv_kernel - 1
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        if conv_state is None:
            conv_state = mx.zeros((B, n_keep, C), dtype=qkv.dtype)
        elif conv_state.dtype != qkv.dtype:
            conv_state = conv_state.astype(qkv.dtype)

        kda_conv = _kq_op("kda_conv")
        if (
            kda_conv is not None
            and not self.training
            and lengths is None
            and T >= 1
            and 2 <= self.conv_kernel <= 8
            and qkv.dtype in (mx.bfloat16, mx.float16)
            and C > 0
            and C % 64 == 0
        ):
            cw = self.conv1d.weight
            if cw.dtype != qkv.dtype:
                cw = cw.astype(qkv.dtype)
            mixed, new_conv = kda_conv(qkv, conv_state, cw, 64, 0.0, 1e-6)
            return mixed, new_conv

        padded = mx.concatenate([conv_state, qkv], axis=1)
        if lengths is not None:
            t_all = padded.shape[1]
            ends = mx.clip(lengths, 0, t_all - n_keep)
            pos = (ends[:, None] + mx.arange(n_keep))[..., None]
            new_conv = mx.take_along_axis(padded, pos, axis=1)
        else:
            new_conv = padded[:, -n_keep:, :]
        cw = self.conv1d.weight
        if cw.dtype != padded.dtype:
            padded_c = padded.astype(cw.dtype)
            out = nn.silu(mx.conv1d(padded_c, cw, groups=C)).astype(qkv.dtype)
        else:
            out = nn.silu(self.conv1d(padded))
        return out, new_conv

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[ArraysCache] = None,
        ssm_verify_sink: Optional[list] = None,
        tree_parents: Optional[mx.array] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        if cache is not None:
            conv_state = cache[0]
            ssm_state = cache[1]
            lengths = cache.lengths
        else:
            conv_state = None
            ssm_state = None
            lengths = None

        if tree_parents is not None and not self.training:
            if mask is not None:
                raise ValueError("nemochonk tree verify expects mask=None")
            if (
                B != 1
                or self.qk_head_dim != 128
                or self.v_head_dim != 64
                or self.num_householder != 3
                or self.conv_kernel != 4
            ):
                raise ValueError("nemochonk tree verify requires B=1, DK=128, DV=64, R=3, KW=4")
            xq, xk, xv = self._project_qkv(x)
            alpha, b_logit = self._project_ab(x)
            gate = self.gate_proj(x)
            y, conv_tree, ssm_tree = gdp_tree_fused_block(
                xq,
                xk,
                xv,
                conv_state,
                self.conv1d.weight,
                alpha,
                self.dt_bias,
                self.ssm_a,
                b_logit,
                gate,
                ssm_state,
                self.ssm_norm.weight,
                tree_parents,
                decay_min=self.decay_min,
                q_scale=self.q_scale,
                l2_eps=self.l2_eps,
                norm_eps=self.rms_norm_eps,
                num_heads=self.num_heads,
            )
            if ssm_verify_sink is not None and cache is not None:
                ssm_verify_sink.append(
                    {"kind": "gdp", "cache": cache, "conv_tree": conv_tree, "ssm_tree": ssm_tree}
                )
            return self.o_proj(y)

        if ssm_verify_sink is not None and cache is not None:
            ssm_verify_sink.append(
                {
                    "layer": self,
                    "cache": cache,
                    "pre": (conv_state, ssm_state),
                    "pre_adv": (
                        (cache._lengths_advance, cache._left_padding_advance)
                        if hasattr(cache, "_lengths_advance")
                        else None
                    ),
                    "inputs": x,
                    "mask": mask,
                }
            )

        if not self.training and gdp_fused_ok(
            x,
            mask,
            cache,
            num_heads=self.num_heads,
            qk_head_dim=self.qk_head_dim,
            v_head_dim=self.v_head_dim,
            num_householder=self.num_householder,
            conv_kernel=self.conv_kernel,
            norm_dtype=self.ssm_norm.weight.dtype,
        ):
            xq, xk, xv = self._project_qkv(x)
            alpha, b_logit = self._project_ab(x)
            gate = self.gate_proj(x)
            if gdp_par_ok(
                x,
                mask,
                num_heads=self.num_heads,
                qk_head_dim=self.qk_head_dim,
                v_head_dim=self.v_head_dim,
                num_householder=self.num_householder,
                conv_kernel=self.conv_kernel,
            ):
                y, conv_new, ssm_new, ssm_mid = gdp_par_fused_block(
                    xq,
                    xk,
                    xv,
                    conv_state,
                    self.conv1d.weight,
                    alpha,
                    self.dt_bias,
                    self.ssm_a,
                    b_logit,
                    gate,
                    ssm_state,
                    self.ssm_norm.weight,
                    decay_min=self.decay_min,
                    q_scale=self.q_scale,
                    l2_eps=self.l2_eps,
                    norm_eps=self.rms_norm_eps,
                    num_heads=self.num_heads,
                    save_mid=(ssm_verify_sink is not None),
                )
            else:
                y, conv_new, ssm_new, ssm_mid = gdp_decode_fused_block(
                    xq,
                    xk,
                    xv,
                    conv_state,
                    self.conv1d.weight,
                    alpha,
                    self.dt_bias,
                    self.ssm_a,
                    b_logit,
                    gate,
                    ssm_state,
                    self.ssm_norm.weight,
                    decay_min=self.decay_min,
                    q_scale=self.q_scale,
                    l2_eps=self.l2_eps,
                    norm_eps=self.rms_norm_eps,
                    num_heads=self.num_heads,
                    qk_head_dim=self.qk_head_dim,
                    v_head_dim=self.v_head_dim,
                    num_householder=self.num_householder,
                    conv_kernel=self.conv_kernel,
                )
            if ssm_verify_sink is not None and ssm_mid is not None:
                ssm_verify_sink[-1]["fused"] = (
                    conv_state,
                    ssm_state,
                    xq,
                    xk,
                    xv,
                    conv_new,
                    ssm_new,
                    ssm_mid,
                    T,
                    self.conv_kernel - 1,
                )
            cache[0] = conv_new
            cache[1] = ssm_new
            cache.advance(T)
            return self.o_proj(y)

        gdp_chunk = _kq_op("gdp_chunk_nax")
        nax_fn = _kq_op("nax_available")
        if (
            gdp_chunk is not None
            and nax_fn is not None
            and not self.training
            and ssm_verify_sink is None
            and mask is None
            and lengths is None
            and T > 8
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and nax_fn()
            and x.dtype in (mx.bfloat16, mx.float16)
            and self.qk_head_dim == 128
            and self.v_head_dim == 64
            and self.num_householder == 3
            and self.conv_kernel == 4
            and _flag_on("GMLX_GDP_CHUNK_NAX", True)
        ):
            xq, xk, xv = self._project_qkv(x)
            alpha, b_logit = self._project_ab(x)
            gate = self.gate_proj(x)
            c_all = self.q_dim + self.k_dim + self.v_dim
            cs_in = (
                conv_state
                if conv_state is not None
                else mx.zeros((B, self.conv_kernel - 1, c_all), dtype=x.dtype)
            )
            ss_in = (
                ssm_state
                if ssm_state is not None
                else mx.zeros(
                    (B, self.num_heads, self.v_head_dim, self.qk_head_dim),
                    dtype=mx.float32,
                )
            )
            cw_2d = self.conv1d.weight.reshape(c_all, self.conv_kernel)
            y_c, conv_new, ssm_new = gdp_chunk(
                xq,
                xk,
                xv,
                cs_in,
                cw_2d,
                alpha,
                self.dt_bias,
                self.ssm_a,
                b_logit,
                gate,
                ss_in,
                self.ssm_norm.weight,
                decay_min=self.decay_min,
                q_scale=self.q_scale,
                l2_eps=self.l2_eps,
                norm_eps=self.rms_norm_eps,
            )
            if cache is not None:
                cache[0] = conv_new
                cache[1] = ssm_new
                cache.advance(T)
            out = self.o_proj(y_c.reshape(B, T, -1))
            if cache is not None and T >= _PREFILL_EVAL_ROWS:
                cache[0] = cache[0] * 1
                mx.eval(out, [c for c in (cache[0], cache[1]) if c is not None])
            return out

        xq, xk, xv = self._project_qkv(x)
        qkv = mx.concatenate([xq, xk, xv], axis=-1)
        mixed, new_conv = self._conv_eager(qkv, conv_state, mask, lengths)

        H = self.num_heads
        DK = self.qk_head_dim
        DV = self.v_head_dim
        R = self.num_householder

        q_raw = mixed[..., : self.q_dim].reshape(B, T, H, DK)
        k_raw = mixed[..., self.q_dim : self.q_dim + self.k_dim].reshape(
            B, T, R, H, DK
        )
        v = mixed[..., self.q_dim + self.k_dim :].reshape(B, T, R, H, DV)

        # build_gdn_l2_norm(x, 1e-6) = rms_norm(x, 1e-6 / DK) / sqrt(DK),
        # and the readout scales q by an additional 1 / sqrt(DK).
        eps_over_d = self.l2_eps / float(DK)
        q = gdp_l2_norm(q_raw, eps_over_d, self.q_scale * self.q_scale)
        k = gdp_l2_norm(k_raw, eps_over_d, self.q_scale)

        alpha, b_logit = self._project_ab(x)
        b_logit = b_logit.reshape(B, T, R, H)
        log_g, beta = compute_gdp_gates(
            alpha, self.dt_bias, self.ssm_a, b_logit, self.decay_min
        )

        scan_mask = mask
        if lengths is not None and scan_mask is None:
            scan_mask = mx.arange(T)[None, :] < lengths[:, None]

        y, new_ssm = gdp_scan(
            q, k, v, log_g, beta, ssm_state, mask=scan_mask, training=self.training
        )
        if cache is not None:
            cache[0] = new_conv
            cache[1] = new_ssm
            cache.advance(T)

        gate = self.gate_proj(x)
        y_out = gdp_out_norm(y, gate, self.ssm_norm.weight, self.rms_norm_eps)
        out = self.o_proj(y_out)
        if cache is not None and T >= _PREFILL_EVAL_ROWS and not self.training:
            cache[0] = cache[0] * 1
            mx.eval(out, [c for c in (cache[0], cache[1]) if c is not None])
        return out


def _kq_indexer_supports_heads(op: Any, n_heads: int) -> bool:
    if n_heads in (4, 16, 32, 64):
        return True
    if n_heads == 8 and op is not None:
        return "4, 8, 16, 32, 64" in (getattr(op, "__doc__", "") or "")
    return False


class NemochonkIndexer(nn.Module):
    """4-head, 128-dim NoPE Lightning indexer for NemoChonk Sparse MQA."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = int(args.indexer_n_heads)
        self.head_dim = int(args.indexer_head_dim)
        self.top_k = int(args.indexer_top_k)
        self.eps = float(args.layer_norm_eps)
        self.w_scale = (self.n_heads * self.head_dim) ** -0.5

        self.q_norm = nn.LayerNorm(dim, eps=self.eps, bias=True)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=self.eps, bias=True)
        self.wq_b = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(dim, self.n_heads, bias=False)

    def encode_k(self, x: mx.array, raw_k: Optional[mx.array] = None) -> mx.array:
        k = self.wk(x) if raw_k is None else raw_k
        return self.k_norm(k)

    def encode_q_weights(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        q = self.wq_b(self.q_norm(x))
        q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        w = router_linear(self.weights_proj, x) * self.w_scale
        return q, w

    def select_single(
        self,
        x: mx.array,
        cache: NemochonkAttnCache,
        q_len: int,
    ) -> mx.array:
        """Return ``[1, q_len, top_k]`` selected key indices for ``cache.offset > top_k``."""
        iq, iw = self.encode_q_weights(x)
        q_offset = cache.offset - q_len
        on_gpu = (
            not self.training
            and q_len >= 1
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and iq.dtype in (mx.bfloat16, mx.float16)
            and self.head_dim == 128
            and self.n_heads in (4, 8, 16, 32, 64)
            and self.top_k in (512, 2048)
        )
        if on_gpu:
            score_dec = _kq_op("dsa_indexer_score_decode")
            score_dec_pool = _kq_op("dsa_indexer_score_decode_pool")
            topk_op = _kq_op("dsa_topk_indices")
            full_topk = _kq_op("dsa_indexer_topk")
            if (
                1 <= q_len <= 8
                and topk_op is not None
                and score_dec_pool is not None
                and iq.dtype in (mx.bfloat16, mx.float16)
                and getattr(cache, "is_paged_nemochonk", False)
                and not getattr(cache, "_dense_fallback", False)
                and cache.lease.admitted
                and not cache.lease.single_run
                and (streams_c := cache.pool.layer_streams(cache.layer_idx))
                is not None
                and len(streams_c) >= 3
                and streams_c[2].dtype == iq.dtype
                and _kq_indexer_supports_heads(score_dec_pool, self.n_heads)
            ):
                ref, max_kv = cache.make_pool_ref(stream_indices=(2,))
                scores = score_dec_pool(
                    iq, ref, iw, q_offset, 1, stream_idx=0, max_kv_len=max_kv
                )
                sel = topk_op(scores, self.top_k)
                return sel.squeeze(1) if sel.ndim == 4 else sel
            if (
                1 <= q_len <= 8
                and score_dec is not None
                and topk_op is not None
                and _kq_indexer_supports_heads(score_dec, self.n_heads)
            ):
                bb, bt = cache.ik_segments(iq.dtype)
                if bb.shape[1] > 0:
                    kt_arg = bt if bt.shape[1] > 0 else None
                    scores = score_dec(
                        iq, bb, iw, q_offset, 1, keys_tail=kt_arg
                    )
                    sel = topk_op(scores, self.top_k)
                    return sel.squeeze(1) if sel.ndim == 4 else sel
            if full_topk is not None and _kq_indexer_supports_heads(
                full_topk, self.n_heads
            ):
                ik = cache.ik_full()
                if ik.dtype != iq.dtype:
                    ik = ik.astype(iq.dtype)
                sel = full_topk(
                    iq,
                    ik[:, None, :, :],
                    iw,
                    topk=self.top_k,
                    causal=True,
                    causal_q_offset=q_offset,
                    causal_ratio=1,
                )
                return sel.squeeze(1)

        return self.select_cpu(iq, [cache.ik_full()], iw, [q_offset])

    def select_batch(
        self,
        x: mx.array,
        rows: List[NemochonkAttnCache],
        q_len: int,
    ) -> mx.array:
        """Return ``[B_s, q_len, top_k]`` selected indices across sparse batch rows."""
        iq, iw = self.encode_q_weights(x)
        q_offsets = [r.offset - q_len for r in rows]
        batch_sel_pool = _kq_op("qsa_batch_sparse_select_pool")
        if (
            batch_sel_pool is not None
            and not self.training
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and 1 <= q_len <= 8
            and iq.dtype in (mx.bfloat16, mx.float16)
            and self.head_dim == 128
            and _kq_indexer_supports_heads(batch_sel_pool, self.n_heads)
            and self.top_k in (512, 2048)
            and rows
            and all(
                getattr(r, "is_paged_nemochonk", False)
                and not getattr(r, "_dense_fallback", False)
                and r.lease.admitted
                for r in rows
            )
            and len({id(r.pool) for r in rows}) == 1
            and len({r.layer_idx for r in rows}) == 1
            and (streams_c := rows[0].pool.layer_streams(rows[0].layer_idx))
            is not None
            and len(streams_c) >= 3
            and streams_c[2].dtype == iq.dtype
        ):
            pool0 = rows[0].pool
            li0 = rows[0].layer_idx
            ref, max_kv = pool0.make_sdpa_pool_ref(
                [r.lease for r in rows],
                li0,
                [int(r.offset) for r in rows],
                stream_indices=(2,),
            )
            sel = batch_sel_pool(
                iq,
                ref,
                iw,
                q_offsets,
                1,
                self.top_k,
                stream_idx=0,
                max_kv_len=max_kv,
            )
            return sel.squeeze(1) if sel.ndim == 4 else sel
        batch_sel = _kq_op("qsa_batch_sparse_select")
        if (
            batch_sel is not None
            and not self.training
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and 1 <= q_len <= 8
            and iq.dtype in (mx.bfloat16, mx.float16)
            and self.head_dim == 128
            and _kq_indexer_supports_heads(batch_sel, self.n_heads)
            and self.top_k in (512, 2048)
        ):
            segs = [r.ik_segments(iq.dtype) for r in rows]
            bbs = [s[0] for s in segs]
            bts = [s[1] for s in segs]
            sel = batch_sel(iq, bbs, bts, iw, q_offsets, 1, self.top_k)
            return sel.squeeze(1) if sel.ndim == 4 else sel

        iks = [r.ik_full() for r in rows]
        return self.select_cpu(iq, iks, iw, q_offsets)

    def select_cpu(
        self,
        iq: mx.array,
        iks: List[mx.array],
        iw: mx.array,
        q_offsets: List[int],
    ) -> mx.array:
        """Exact fp32 reference Lightning indexer + top-k selection."""
        B, _, L, _ = iq.shape
        k = self.top_k
        sels = []
        for b in range(B):
            qb = iq[b].astype(mx.float32)  # [H, L, D]
            kb = iks[b][0].astype(mx.float32)  # [N, D]
            N = kb.shape[0]
            wb = iw[b].astype(mx.float32).transpose(1, 0)[:, :, None]  # [H, L, 1]
            dots = mx.maximum(qb @ kb.T, 0.0)
            scores = (dots * wb).sum(axis=0)  # [L, N]
            q_pos = q_offsets[b] + mx.arange(L)[:, None]
            k_pos = mx.arange(N)[None, :]
            scores = mx.where(k_pos <= q_pos, scores, -float("inf"))
            sel_b = mx.stop_gradient(
                mx.argpartition(-scores, kth=k - 1, axis=-1)[:, :k].astype(
                    mx.int32
                )
            )
            sels.append(sel_b)
        return mx.stack(sels, axis=0)


class NemochonkSparseMQA(nn.Module):
    """NoPE Multi-Query Attention with Lightning sparse key selection."""

    reads_paged_kv = True

    def __init__(self, args: ModelArgs):
        super().__init__()
        dim = args.hidden_size
        self.hidden_size = dim
        self.n_heads = int(args.num_attention_heads)
        self.n_kv_heads = 1
        self.head_dim = int(args.head_dim)
        self.v_head_dim = int(args.v_head_dim)
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, dim, bias=False)
        self.indexer = NemochonkIndexer(args)

        object.__setattr__(self, "_kvi_fused", None)

    def _project_kvi(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        kvi_f = self.get("_kvi_fused")
        if kvi_f is not None:
            k_dim = self.n_kv_heads * self.head_dim
            v_dim = self.n_kv_heads * self.v_head_dim
            i_dim = self.indexer.head_dim
            k, v, ik_raw = split_rows(kvi_f, (k_dim, v_dim, i_dim), x)
            return k, v, self.indexer.encode_k(x, raw_k=ik_raw)
        return self.k_proj(x), self.v_proj(x), self.indexer.encode_k(x)

    def _sparse_attend(
        self,
        q: mx.array,
        rows: List[NemochonkAttnCache],
        pages: mx.array,
    ) -> mx.array:
        sparse_pool = _kq_op("qsa_batch_sparse_attend_pool")
        if (
            sparse_pool is not None
            and not self.training
            and rows
            and len(rows) == q.shape[0]
            and q.shape[2] >= 1
            and self.head_dim > 0
            and self.head_dim == self.v_head_dim
            and self.head_dim <= 256
            and self.head_dim % 32 == 0
            and all(
                getattr(r, "is_paged_nemochonk", False)
                and not getattr(r, "_dense_fallback", False)
                and r.lease.admitted
                for r in rows
            )
            and len({id(r.pool) for r in rows}) == 1
            and len({r.layer_idx for r in rows}) == 1
        ):
            pool0 = rows[0].pool
            li0 = rows[0].layer_idx
            sts = pool0.layer_streams(li0)
            if (
                sts is not None
                and len(sts) >= 2
                and sts[0].dtype in (mx.bfloat16, mx.float16)
                and sts[1].dtype == sts[0].dtype
                and q.dtype in (sts[0].dtype, mx.float32)
            ):
                ref, max_kv = pool0.make_sdpa_pool_ref(
                    [r.lease for r in rows],
                    li0,
                    [int(r.offset) for r in rows],
                    stream_indices=(0, 1),
                )
                return sparse_pool(
                    q,
                    ref,
                    pages,
                    self.scale,
                    page_rows=1,
                    tail_page=False,
                    causal=True,
                    k_stream_idx=0,
                    v_stream_idx=1,
                    max_kv_len=max_kv,
                )
        sparse_op = _kq_op("qsa_batch_sparse_attend")
        segs = [r.kv_segments() for r in rows]
        kbs = [s[0] for s in segs]
        kts = [s[1] for s in segs]
        vbs = [s[2] for s in segs]
        vts = [s[3] for s in segs]
        bls = [s[4] for s in segs]
        lens = [s[5] for s in segs]
        if (
            sparse_op is not None
            and not self.training
            and len(rows) == q.shape[0]
            and q.shape[2] >= 1
            and self.head_dim > 0
            and self.head_dim == self.v_head_dim
            and self.head_dim <= 256
            and self.head_dim % 32 == 0
            and kbs[0].dtype in (mx.bfloat16, mx.float16)
            and all(
                kb.dtype == kbs[0].dtype and vb.dtype == kbs[0].dtype
                for kb, vb in zip(kbs, vbs)
            )
            and q.dtype in (kbs[0].dtype, mx.float32)
        ):
            return sparse_op(
                q,
                kbs,
                kts,
                vbs,
                vts,
                bls,
                lens,
                pages,
                self.scale,
                page_rows=1,
                tail_page=False,
                causal=True,
            )

        # Pure-MLX fallback for arbitrary synthetic test head dims / float32 caches.
        B, H, L, _ = q.shape
        outs = []
        for b, r in enumerate(rows):
            kf, vf = r.kv_full()  # [1, 1, N, D]
            q_offset = r.offset - L
            row_outs = []
            for l_idx in range(L):
                idx_l = pages[b, l_idx]  # [top_k]
                kg = mx.take(kf[0, 0], idx_l, axis=0)[None, None, :, :]
                vg = mx.take(vf[0, 0], idx_l, axis=0)[None, None, :, :]
                ql = q[b : b + 1, :, l_idx : l_idx + 1, :]
                valid = (idx_l <= (q_offset + l_idx))[None, None, None, :]
                m = mx.where(
                    valid,
                    mx.zeros((1, 1, 1, idx_l.shape[0]), dtype=ql.dtype),
                    mx.array(-float("inf"), dtype=ql.dtype),
                )
                ol = mx.fast.scaled_dot_product_attention(
                    ql, kg, vg, scale=self.scale, mask=m
                )
                row_outs.append(ol)
            outs.append(mx.concatenate(row_outs, axis=2))
        return mx.concatenate(outs, axis=0)

    def _dense_batch_attend(
        self,
        q: mx.array,
        rows: List[NemochonkAttnCache],
    ) -> mx.array:
        dense_pool = _kq_op("qsa_batch_dense_attend_pool")
        if (
            dense_pool is not None
            and not self.training
            and rows
            and len(rows) == q.shape[0]
            and q.shape[2] >= 1
            and self.head_dim > 0
            and self.head_dim == self.v_head_dim
            and self.head_dim <= 256
            and self.head_dim % 32 == 0
            and all(
                getattr(r, "is_paged_nemochonk", False)
                and not getattr(r, "_dense_fallback", False)
                and r.lease.admitted
                for r in rows
            )
            and len({id(r.pool) for r in rows}) == 1
            and len({r.layer_idx for r in rows}) == 1
        ):
            pool0 = rows[0].pool
            li0 = rows[0].layer_idx
            sts = pool0.layer_streams(li0)
            if (
                sts is not None
                and len(sts) >= 2
                and sts[0].dtype in (mx.bfloat16, mx.float16)
                and sts[1].dtype == sts[0].dtype
                and q.dtype in (sts[0].dtype, mx.float32)
            ):
                ref, max_kv = pool0.make_sdpa_pool_ref(
                    [r.lease for r in rows],
                    li0,
                    [int(r.offset) for r in rows],
                    stream_indices=(0, 1),
                )
                return dense_pool(
                    q,
                    ref,
                    self.scale,
                    causal=True,
                    k_stream_idx=0,
                    v_stream_idx=1,
                    max_kv_len=max_kv,
                )
        dense_op = _kq_op("qsa_batch_dense_attend")
        segs = [r.kv_segments() for r in rows]
        kbs = [s[0] for s in segs]
        kts = [s[1] for s in segs]
        vbs = [s[2] for s in segs]
        vts = [s[3] for s in segs]
        bls = [s[4] for s in segs]
        lens = [s[5] for s in segs]
        if (
            dense_op is not None
            and not self.training
            and len(rows) == q.shape[0]
            and q.shape[2] >= 1
            and self.head_dim > 0
            and self.head_dim == self.v_head_dim
            and self.head_dim <= 256
            and self.head_dim % 32 == 0
            and kbs[0].dtype in (mx.bfloat16, mx.float16)
            and all(
                kb.dtype == kbs[0].dtype and vb.dtype == kbs[0].dtype
                for kb, vb in zip(kbs, vbs)
            )
            and q.dtype in (kbs[0].dtype, mx.float32)
        ):
            return dense_op(
                q, kbs, kts, vbs, vts, bls, lens, self.scale, causal=True
            )

        outs = []
        L = q.shape[2]
        for b, r in enumerate(rows):
            kf, vf = r.kv_full()
            m = None if L == 1 else "causal"
            outs.append(
                scaled_dot_product_attention(
                    q[b : b + 1], kf, vf, cache=r, scale=self.scale, mask=m
                )
            )
        return mx.concatenate(outs, axis=0)

    def _tree_attend(
        self,
        x: mx.array,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        ik: mx.array,
        cache: NemochonkAttnCache,
        tree_anc_mask: mx.array,
        ssm_verify_sink: Optional[list],
    ) -> mx.array:
        B, H, L, D = q.shape
        if B != 1:
            raise ValueError(f"nemochonk tree verify expects B=1, got {B}")
        if ssm_verify_sink is not None:
            ssm_verify_sink.append(
                {"kind": "dsa", "cache": cache, "k": k, "v": v, "ik": ik}
            )
        prefix_len = cache.offset
        top_k = self.indexer.top_k
        dt = q.dtype
        anc = tree_anc_mask.astype(mx.bool_).reshape(1, 1, L, L)
        if prefix_len == 0:
            fast = (
                None
                if self.training
                else sparse_tree_attend(
                    q, None, None, None, None, 0, 0, k, v, anc, self.scale
                )
            )
            if fast is not None:
                return fast
            m = mx.where(
                anc, mx.zeros((1, 1, L, L), dtype=dt), mx.array(-float("inf"), dtype=dt)
            )
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=m)
        if prefix_len <= top_k:
            kb, kt, vb, vt, bl, _ln = cache.kv_segments()
            tl = cache.tail_len
            fast = (
                None
                if self.training
                else sparse_tree_attend(
                    q, kb, kt, vb, vt, bl, tl, k, v, anc, self.scale
                )
            )
            if fast is not None:
                return fast
            if tl > 0:
                kp = mx.concatenate([kb[..., :bl, :], kt[..., :tl, :]], axis=2)
                vp = mx.concatenate([vb[..., :bl, :], vt[..., :tl, :]], axis=2)
            else:
                kp = kb[..., :bl, :]
                vp = vb[..., :bl, :]
            k_all = mx.concatenate([kp, k], axis=2)
            v_all = mx.concatenate([vp, v], axis=2)
            pref_ok = mx.ones((1, 1, L, prefix_len), dtype=mx.bool_)
            full_ok = mx.concatenate([pref_ok, anc], axis=-1)
            m = mx.where(
                full_ok,
                mx.zeros(full_ok.shape, dtype=dt),
                mx.array(-float("inf"), dtype=dt),
            )
            return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=m)
        iq, iw = self.indexer.encode_q_weights(x)
        ik_pref = cache.ik_full()
        if ik_pref.dtype != iq.dtype:
            ik_pref = ik_pref.astype(iq.dtype)
        q_off = prefix_len - 1
        on_gpu = (
            not self.training
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and iq.dtype in (mx.bfloat16, mx.float16)
            and self.indexer.head_dim == 128
            and self.indexer.top_k in (512, 2048)
        )
        full_topk = _kq_op("dsa_indexer_topk") if on_gpu else None
        if full_topk is not None and _kq_indexer_supports_heads(full_topk, self.indexer.n_heads):
            sel = full_topk(
                iq,
                ik_pref[:, None, :, :],
                iw,
                topk=top_k,
                causal=False,
                causal_q_offset=-1,
                causal_ratio=1,
            )
            pages = sel.squeeze(1)
        else:
            pages = self.indexer.select_cpu(iq, [ik_pref], iw, [q_off])
        kb, kt, vb, vt, bl, _ln = cache.kv_segments()
        tl = cache.tail_len
        fast = (
            None
            if self.training
            else sparse_tree_attend(
                q, kb, kt, vb, vt, bl, tl, k, v, anc, self.scale, pages=pages
            )
        )
        if fast is not None:
            return fast
        if tl > 0:
            kp = mx.concatenate([kb[..., :bl, :], kt[..., :tl, :]], axis=2)[0, 0]
            vp = mx.concatenate([vb[..., :bl, :], vt[..., :tl, :]], axis=2)[0, 0]
        else:
            kp = kb[0, 0, :bl, :]
            vp = vb[0, 0, :bl, :]
        idx_flat = pages[0].reshape(-1)
        k_sel = mx.take(kp, idx_flat, axis=0).reshape(L, 1, top_k, D)
        v_sel = mx.take(vp, idx_flat, axis=0).reshape(L, 1, top_k, self.v_head_dim)
        k_live_b = mx.broadcast_to(k, (L, 1, L, D))
        v_live_b = mx.broadcast_to(v, (L, 1, L, self.v_head_dim))
        k_cat = mx.concatenate([k_sel, k_live_b], axis=2)
        v_cat = mx.concatenate([v_sel, v_live_b], axis=2)
        q_b = q[0].transpose(1, 0, 2)[:, :, None, :]
        pref_ok = mx.ones((L, 1, 1, top_k), dtype=mx.bool_)
        anc_b = anc[0, 0][:, None, None, :]
        full_ok = mx.concatenate([pref_ok, anc_b], axis=-1)
        m = mx.where(
            full_ok,
            mx.zeros(full_ok.shape, dtype=dt),
            mx.array(-float("inf"), dtype=dt),
        )
        out_b = mx.fast.scaled_dot_product_attention(q_b, k_cat, v_cat, scale=self.scale, mask=m)
        return out_b[:, :, 0, :].transpose(1, 0, 2)[None]

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        tree_parents: Optional[mx.array] = None,
        tree_anc_mask: Optional[mx.array] = None,
        ssm_verify_sink: Optional[list] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_raw, v_raw, ik = self._project_kvi(x)
        k = k_raw.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v_raw.reshape(B, L, self.n_kv_heads, self.v_head_dim).transpose(0, 2, 1, 3)

        if tree_parents is not None:
            if not isinstance(cache, NemochonkAttnCache):
                raise ValueError(
                    f"nemochonk tree verify requires NemochonkAttnCache, got {type(cache).__name__}"
                )
            if tree_anc_mask is None:
                raise ValueError("tree_anc_mask is required when tree_parents is set")
            out = self._tree_attend(x, q, k, v, ik, cache, tree_anc_mask, ssm_verify_sink)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(out)

        top_k = self.indexer.top_k

        if cache is None:
            if L <= top_k:
                out = scaled_dot_product_attention(
                    q, k, v, cache=None, scale=self.scale, mask=mask
                )
            else:
                tmp_rows = []
                for b in range(B):
                    c = NemochonkAttnCache()
                    c.append(k[b : b + 1], v[b : b + 1], ik[b : b + 1])
                    tmp_rows.append(c)
                if B == 1:
                    pages = self.indexer.select_single(x, tmp_rows[0], L)
                else:
                    pages = self.indexer.select_batch(x, tmp_rows, L)
                note_route("qsa_sparse", q, k, "sparse")
                out = self._sparse_attend(q, tmp_rows, pages)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(out)

        if isinstance(cache, NemochonkAttnCache):
            if B != 1:
                raise ValueError(
                    f"NemochonkAttnCache expects batch size 1, found {B}; "
                    "use BatchNemochonkAttnCache for batched calls"
                )
            cache.append(k, v, ik)
            if cache.offset <= top_k:
                is_split_paged = (
                    getattr(cache, "is_paged_nemochonk", False)
                    and not getattr(cache, "_dense_fallback", False)
                    and cache.lease.admitted
                    and not cache.lease.single_run
                )
                if cache.tail_len == 0 and not is_split_paged:
                    n = cache.offset
                    kf = cache._kb[..., :n, :]
                    vf = cache._vb[..., :n, :]
                    m = None if L == 1 else "causal"
                    out = scaled_dot_product_attention(
                        q, kf, vf, cache=cache, scale=self.scale, mask=m
                    )
                else:
                    out = self._dense_batch_attend(q, [cache])
            else:
                pages = self.indexer.select_single(x, cache, L)
                note_route(
                    "qsa_sparse",
                    q,
                    mx.zeros((1, 1, cache.offset, 1), dtype=q.dtype),
                    "sparse",
                )
                out = self._sparse_attend(q, [cache], pages)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(out)

        if isinstance(cache, BatchNemochonkAttnCache):
            cache.append_batch(k, v, ik)
            rows = cache.rows
            dense_idx = [i for i, r in enumerate(rows) if r.offset <= top_k]
            sparse_idx = [i for i, r in enumerate(rows) if r.offset > top_k]
            if not sparse_idx:
                out = self._dense_batch_attend(q, rows)
            elif not dense_idx:
                pages = self.indexer.select_batch(x, rows, L)
                max_off = max(r.offset for r in rows)
                note_route(
                    "qsa_sparse",
                    q,
                    mx.zeros((B, 1, max_off, 1), dtype=q.dtype),
                    "sparse",
                )
                out = self._sparse_attend(q, rows, pages)
            else:
                qd = mx.take(q, mx.array(dense_idx, dtype=mx.int32), axis=0)
                od = self._dense_batch_attend(qd, [rows[i] for i in dense_idx])

                s_arr = mx.array(sparse_idx, dtype=mx.int32)
                xs = mx.take(x, s_arr, axis=0)
                qs = mx.take(q, s_arr, axis=0)
                s_rows = [rows[i] for i in sparse_idx]
                pages = self.indexer.select_batch(xs, s_rows, L)
                os_out = self._sparse_attend(qs, s_rows, pages)

                inv = [0] * B
                for pos, orig in enumerate(dense_idx):
                    inv[orig] = pos
                for pos, orig in enumerate(sparse_idx):
                    inv[orig] = len(dense_idx) + pos
                joined = mx.concatenate([od, os_out], axis=0)
                out = mx.take(joined, mx.array(inv, dtype=mx.int32), axis=0)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(out)

        # Fallback for generic KVCache callers.
        k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class NemochonkDenseMLP(nn.Module):
    """Non-gated 2-layer MLP with tanh-clamped squared ReLU."""

    def __init__(self, hidden_size: int, intermediate_size: int, relu_clamp: float):
        super().__init__()
        self.limit = float(relu_clamp)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        up = self.up_proj
        if (
            not self.training
            and _f32_relu2_limit_ok(self.limit)
            and type(up).__name__ == "KQuantInt8Linear"
            and getattr(up, "bias", None) is None
            and "_gmlx_site_name" not in up.__dict__
            and getattr(up, "_kq_lora", None) is None
            and _kq_fused_device_ok(self, up)
            and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and _flag_on("GMLX_PI8_RELU2_FUSE", True)
        ):
            fn = _kq_op("planar_int8_matmul")
            if fn is not None and "relu2_limit" in (getattr(fn, "__doc__", "") or ""):
                # Match KQuantInt8Linear.__call__: cast float32 activations to bfloat16.
                x_in = x.astype(mx.bfloat16) if x.dtype == mx.float32 else x
                lim = max(0.0, float(self.limit))
                return self.down_proj(fn(x_in, up.weight, up.qscale, relu2_limit=lim))
        return self.down_proj(clamped_relu2(self.up_proj(x), self.limit))


def _select_experts(
    logits: mx.array,
    bias: mx.array,
    top_k: int,
    bias_on_logits: bool,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> Tuple[mx.array, mx.array]:
    probs = mx.sigmoid(logits)
    choice = (logits + bias) if bias_on_logits else (probs + bias)
    inds = mx.stop_gradient(
        mx.argpartition(-choice, kth=top_k - 1, axis=-1)[..., :top_k]
    )
    scores = mx.take_along_axis(probs, inds, axis=-1)
    if norm_topk_prob:
        denom = mx.maximum(scores.sum(axis=-1, keepdims=True), _WEIGHT_SUM_FLOOR)
        scores = scores / denom
    if routed_scaling_factor not in (0.0, 1.0):
        scores = scores * routed_scaling_factor
    return inds, scores


class NemochonkMoEGate(nn.Module):
    """FP32 sigmoid top-k router supporting ``'score'`` and ``'logit'`` bias spaces."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = int(args.num_experts_per_tok)
        self.num_experts = int(args.num_experts)
        self.norm_topk_prob = bool(args.norm_topk_prob)
        self.routed_scaling_factor = float(args.routed_scaling_factor)
        if args.router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"Unsupported NemoChonk router_bias_space: {args.router_bias_space!r}"
            )
        self.bias_on_logits = args.router_bias_space == "logit"
        self.weight = mx.zeros(
            (self.num_experts, args.hidden_size), dtype=mx.float32
        )
        self.e_score_correction_bias = mx.zeros(
            (self.num_experts,), dtype=mx.float32
        )

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        d_in = x.shape[-1]
        if (
            not self.training
            and not self.bias_on_logits
            and d_in > 0
            and 1 <= self.top_k <= self.num_experts
            and self.num_experts <= 1024
            and self.top_k <= 16
            and self.weight.dtype == mx.float32
            and self.e_score_correction_bias.dtype == mx.float32
            and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and _flag_on("GMLX_FUSED_MOE_ROUTER", True)
        ):
            t = x.size // d_in
            scale = (
                1.0
                if self.routed_scaling_factor == 0.0
                else self.routed_scaling_factor
            )
            if (
                1 <= t <= 6
                and d_in % 4 == 0
                and _kq_router_supports_sigmoid("moe_router_matmul_topk")
            ):
                mm_topk = _kq_op("moe_router_matmul_topk")
                if mm_topk is not None:
                    inds, scores = mm_topk(
                        x.reshape(t, d_in),
                        self.weight,
                        self.top_k,
                        norm_topk_prob=self.norm_topk_prob,
                        shared_gate=False,
                        bias=self.e_score_correction_bias,
                        scoring="sigmoid",
                        scale=scale,
                    )
                    out_shape = (*x.shape[:-1], self.top_k)
                    return inds.reshape(out_shape), scores.reshape(out_shape)
            if t >= 1 and _kq_router_supports_sigmoid("moe_router_topk"):
                r_topk = _kq_op("moe_router_topk")
                if r_topk is not None:
                    skinny = (
                        _kq_op("skinny_matmul")
                        if _flag_on("GMLX_KQ_SKINNY", True)
                        else None
                    )
                    if (
                        skinny is not None
                        and 7 <= t <= 16
                        and d_in % 4 == 0
                        and x.dtype in (mx.bfloat16, mx.float16)
                    ):
                        logits = skinny(x.reshape(t, d_in), self.weight)
                    else:
                        logits = router_logits(x, self.weight, self.training)
                    inds, scores = r_topk(
                        logits.reshape(t, self.num_experts),
                        self.top_k,
                        norm_topk_prob=self.norm_topk_prob,
                        shared_gate=False,
                        bias=self.e_score_correction_bias,
                        scoring="sigmoid",
                        scale=scale,
                    )
                    out_shape = (*x.shape[:-1], self.top_k)
                    return inds.reshape(out_shape), scores.reshape(out_shape)

        logits = router_logits(x, self.weight, self.training)
        return _select_experts(
            logits,
            self.e_score_correction_bias,
            self.top_k,
            self.bias_on_logits,
            self.norm_topk_prob,
            self.routed_scaling_factor,
        )


class NemochonkSwitchMLP(SwitchMLP):
    """Non-gated expert SwitchMLP with MXFP4/K-quant decode and prefill fast paths."""

    _kq_mix_scores = True

    def _fast_qmv_ok(self, x: mx.array, indices: mx.array) -> bool:
        if (
            not _flag_on("GMLX_FUSED_MOE", True)
            or self.training
            or indices.size <= 0
            or (
                indices.size >= _FAST_QMV_MAX_PAIRS
                and not getattr(self, "_kq_arena_rows", False)
            )
            or not _kq_fused_device_ok(self, self.fc1, self.fc2)
            or not mx.metal.is_available()
            or x.dtype not in (mx.bfloat16, mx.float16)
            or _KQuantSwitchLinear is None
        ):
            return False
        qmv = _kq_op("gather_qmv_kq")
        mix_ns = _kq_op("gather_qmv_mix_ns_kq")
        has_glu = _kq_op("codec_has_moe_glu")
        if qmv is None or mix_ns is None or has_glu is None:
            return False
        for proj in (self.fc1, self.fc2):
            if (
                type(proj) is not _KQuantSwitchLinear
                or "bias" in proj
                or proj.get("out_scale") is not None
                or "_gmlx_site_name" in proj.__dict__
                or getattr(proj, "_kq_lora", None) is not None
                or not has_glu(proj.kquant_type)
                or proj.weight.shape[1] % 8 != 0
            ):
                return False
        return (
            x.shape[-1] > 0
            and x.shape[-1] % 32 == 0
            and self.fc1.weight.shape[1] > 0
            and self.fc1.weight.shape[1] % 32 == 0
        )

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: Optional[mx.array] = None,
    ) -> mx.array:
        if scores is None:
            return super().__call__(x, indices)

        k = indices.shape[-1]
        t = indices.size // k if k > 0 else 0
        d_in = x.shape[-1]

        if self._fast_qmv_ok(x, indices):
            qmv = _kq_op("gather_qmv_kq")
            mix_ns = _kq_op("gather_qmv_mix_ns_kq")
            idx_2d = indices.reshape(t, k)
            xt = mx.broadcast_to(x.reshape(t, 1, d_in), (t, k, d_in))
            h = qmv(xt, self.fc1.weight, self.fc1.kquant_type, idx_2d)
            h = self.activation(h)
            y = mix_ns(
                h,
                self.fc2.weight,
                self.fc2.kquant_type,
                idx_2d,
                scores.reshape(t, k),
            )
            return y.reshape(*x.shape[:-1], y.shape[-1])

        gather_mix = _kq_op("gather_mix")
        if (
            not self.training
            and _kq_fused_device_ok(self, self.fc1, self.fc2)
            and mx.metal.is_available()
            and not getattr(self, "_kq_arena_rows", False)
            and _flag_on("GMLX_MOE_MIX_PREFILL", True)
            and indices.size >= _FAST_QMV_MAX_PAIRS
            and gather_mix is not None
            and x.dtype in (mx.bfloat16, mx.float16)
            and d_in > 0
            and d_in % 4 == 0
        ):
            xs, idx, inv_order, rkw = _sorted_rows(x, indices, (self.fc1,))
            use_seg = indices.size >= _SEG_PREFILL_MIN_PAIRS
            tmaps: dict = {}
            f1kw = (
                {**rkw, "tile_maps": tmaps}
                if use_seg and getattr(self.fc1, "takes_tile_maps", False)
                else rkw
            )
            f2kw = (
                {"tile_maps": tmaps}
                if use_seg and getattr(self.fc2, "takes_tile_maps", False)
                else {}
            )
            seg_fn = _kq_op("gather_qmm_seg")
            tmap_fn = _kq_op("expert_tile_map")
            tr_fn = _kq_op("seg_tile_rows")
            seg_nax_fn = _kq_op("seg_nax_enabled")
            fused_fc1 = False
            if (
                indices.size >= _SEG_PREFILL_MIN_PAIRS
                and seg_fn is not None
                and tmap_fn is not None
                and tr_fn is not None
                and seg_nax_fn is not None
                and "relu2_limit" in (getattr(seg_fn, "__doc__", "") or "")
                and isinstance(self.activation, ClampedReLU2)
                and _f32_relu2_limit_ok(self.activation.limit)
                and _KQuantSwitchLinear is not None
                and type(self.fc1) is _KQuantSwitchLinear
                and "bias" not in self.fc1
                and "_gmlx_site_name" not in self.fc1.__dict__
                and getattr(self.fc1, "_kq_lora", None) is None
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
                and seg_nax_fn(self.fc1.kquant_type, d_in)
            ):
                idx_u = idx if idx.dtype == mx.uint32 else idx.astype(mx.uint32)
                w1 = self.fc1["weight"]
                s1 = self.fc1["scales"]
                c1 = self.fc1.kquant_type
                tr = tr_fn(idx_u.size, w1.shape[0], d_in, c1)
                key = (w1.shape[0], tr)
                maps = tmaps.get(key)
                if maps is None:
                    maps = tmap_fn(idx_u, w1.shape[0], tile_rows=tr)
                    tmaps[key] = maps
                x_r = rkw.get("x_rows")
                xf = xs.reshape(-1, d_in)
                y1 = seg_fn(
                    xf,
                    w1,
                    s1,
                    c1,
                    *maps,
                    tile_rows=tr,
                    x_rows=x_r,
                    out_scale=self.fc1.get("out_scale"),
                    relu2_limit=max(0.0, float(self.activation.limit)),
                )
                h = y1[:, None, :]
                fused_fc1 = True
            if not fused_fc1:
                h = self.fc1(xs, idx, sorted_indices=True, **f1kw)
                h = self.activation(h)
            y = self.fc2(h, idx, sorted_indices=True, **f2kw)
            y_flat = y.reshape(indices.size, -1)
            if y_flat.dtype in (mx.bfloat16, mx.float16) and y_flat.shape[-1] % 4 == 0:
                mixed = gather_mix(y_flat, inv_order, scores.reshape(t, k))
                return mixed.reshape(*x.shape[:-1], -1)
            unsorted = mx.take(y_flat, inv_order, axis=0).reshape(t, k, -1)
            mixed = (unsorted * scores.reshape(t, k, 1).astype(unsorted.dtype)).sum(axis=-2)
            return mixed.reshape(*x.shape[:-1], -1)

        y = super().__call__(x, indices)
        return (y * scores[..., None].astype(y.dtype)).sum(axis=-2)


class NemochonkMoE(nn.Module):
    """Shortcut Latent MoE + full-width shared expert."""

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        latent = int(args.moe_latent_size)
        exp_ff = args.moe_ffn_dim(layer_idx)
        n_exp = int(args.num_experts)

        self.num_experts_per_tok = int(args.num_experts_per_tok)
        self.gate = NemochonkMoEGate(args)
        self.latent_down = nn.Linear(dim, latent, bias=False)
        self.switch_mlp = NemochonkSwitchMLP(
            latent,
            exp_ff,
            n_exp,
            activation=ClampedReLU2(args.relu_clamp),
            bias=False,
        )
        self.routed_norm = nn.RMSNorm(latent, eps=args.rms_norm_eps)
        self.latent_up = nn.Linear(latent, dim, bias=False)
        self.shared_experts = NemochonkDenseMLP(
            dim, exp_ff * int(args.num_shared_experts), args.relu_clamp
        )

    def _prepare_routed(
        self, routed_x: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array]:
        inds, scores = self.gate(routed_x)

        if expert_controls_active(self):
            from gmlx.stream.moe_experts import _apply_expert_controls

            def weights_at(new_inds):
                probs = mx.sigmoid(
                    router_logits(routed_x, self.gate.weight, self.training)
                )
                w = mx.take_along_axis(probs, new_inds, axis=-1)
                if self.gate.norm_topk_prob:
                    w = w / mx.maximum(
                        w.sum(axis=-1, keepdims=True), _WEIGHT_SUM_FLOOR
                    )
                if self.gate.routed_scaling_factor not in (0.0, 1.0):
                    w = w * self.gate.routed_scaling_factor
                return w

            inds, scores = _apply_expert_controls(self, inds, scores, weights_at)

        if getattr(self.switch_mlp, "_kq_lookahead", None) is not None:
            la_x = routed_x if routed_x.size == routed_x.shape[-1] else None
            object.__setattr__(self.switch_mlp, "_kq_la_input", la_x)

        z = self.latent_down(routed_x)
        return inds, scores, z

    def _call_parts_prepared(
        self,
        shared_x: mx.array,
        inds: mx.array,
        scores: mx.array,
        z: mx.array,
    ) -> Tuple[mx.array, mx.array]:
        if isinstance(self.switch_mlp, NemochonkSwitchMLP) or getattr(
            self.switch_mlp, "_kq_scores_sink", False
        ):
            y = self.switch_mlp(z, inds, scores)
        else:
            y = self.switch_mlp(z, inds)
        if y.ndim == scores.ndim + 1:
            y = (y * scores[..., None].astype(y.dtype)).sum(axis=-2)

        y = self.routed_norm(y)
        routed_out = self.latent_up(y)
        shared_out = self.shared_experts(shared_x)
        return shared_out, routed_out

    def _call_parts(
        self, shared_x: mx.array, routed_x: mx.array
    ) -> Tuple[mx.array, mx.array]:
        inds, scores, z = self._prepare_routed(routed_x)
        return self._call_parts_prepared(shared_x, inds, scores, z)

    def __call__(self, shared_x: mx.array, routed_x: mx.array) -> mx.array:
        shared_out, routed_out = self._call_parts(shared_x, routed_x)
        return shared_out + routed_out


class NemochonkHC(nn.Module):
    """Per-block 3-stream wide-residual parameters."""

    def __init__(self, n_stream: int, has_ffn: bool, has_moe: bool):
        super().__init__()
        self.attn_read = mx.ones((n_stream,), dtype=mx.float32) / float(n_stream)
        self.attn_write = mx.ones((n_stream,), dtype=mx.float32)
        self.attn_mix = mx.eye(n_stream, dtype=mx.float32)
        if has_ffn:
            self.ffn_read = mx.ones((n_stream,), dtype=mx.float32) / float(n_stream)
            self.ffn_write = mx.ones((n_stream,), dtype=mx.float32)
            self.ffn_mix = mx.eye(n_stream, dtype=mx.float32)
        if has_moe:
            self.moe_read = mx.ones((n_stream,), dtype=mx.float32) / float(n_stream)


class NemochonkBlock(nn.Module):
    """One NemoChonk trunk block: GDP or Sparse MQA mixer, plus optional FFN/MoE."""

    _gmlx_checkpoint_refusal = (
        "the model forward runs fused cross-layer hyper-connection handoffs "
        "directly, bypassing NemochonkBlock.__call__"
    )

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        self.is_recurrent = args.is_recurrent(layer_idx)
        dense_ff = args.dense_ffn_dim(layer_idx)
        moe_ff = args.moe_ffn_dim(layer_idx)
        self.has_moe = moe_ff > 0
        self.has_ffn = self.has_moe or dense_ff > 0

        self.hc = NemochonkHC(
            args.hyper_connection_count, self.has_ffn, self.has_moe
        )
        self.input_layernorm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
        if self.is_recurrent:
            self.self_attn = NemochonkGDP(args)
        else:
            self.self_attn = NemochonkSparseMQA(args)

        if self.has_moe:
            self.post_attention_layernorm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
            self.pre_exp_norm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
            self.mlp = NemochonkMoE(args, layer_idx)
        elif dense_ff > 0:
            self.post_attention_layernorm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
            self.mlp = NemochonkDenseMLP(dim, dense_ff, args.relu_clamp)
        else:
            self.mlp = None

    def __call__(
        self,
        streams: Streams,
        act_dtype: mx.Dtype,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        ssm_verify_sink: Optional[list] = None,
    ) -> Streams:
        tr = self.training
        if self.has_moe:
            attn_in, shortcut = hc_read2_norm(
                streams,
                self.hc.attn_read,
                self.input_layernorm,
                self.hc.moe_read,
                self.pre_exp_norm,
                act_dtype,
                training=tr,
            )
        else:
            attn_in = hc_read_norm(
                streams, self.hc.attn_read, self.input_layernorm, act_dtype, training=tr
            )
            shortcut = None

        prep_routed = None
        if (
            self.has_moe
            and not tr
            and shortcut is not None
            and hasattr(self.mlp, "_prepare_routed")
        ):
            prep_routed = self.mlp._prepare_routed(shortcut)

        if self.is_recurrent:
            attn_out = self.self_attn(
                attn_in,
                mask=mask,
                cache=cache,
                ssm_verify_sink=ssm_verify_sink,
            )
        else:
            attn_out = self.self_attn(attn_in, mask=mask, cache=cache)

        if not self.has_ffn:
            return hc_write(
                streams, self.hc.attn_mix, self.hc.attn_write, attn_out, training=tr
            )

        streams, ffn_in = hc_write_read_norm(
            streams,
            self.hc.attn_mix,
            self.hc.attn_write,
            attn_out,
            self.hc.ffn_read,
            self.post_attention_layernorm,
            act_dtype,
            training=tr,
        )
        if self.has_moe:
            if prep_routed is not None:
                so, ro = self.mlp._call_parts_prepared(ffn_in, *prep_routed)
                ffn_out = so + ro
            else:
                ffn_out = self.mlp(ffn_in, shortcut)
        else:
            ffn_out = self.mlp(ffn_in)
        return hc_write(
            streams, self.hc.ffn_mix, self.hc.ffn_write, ffn_out, training=tr
        )


class NemochonkModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            NemochonkBlock(args, i) for i in range(args.num_hidden_layers)
        ]
        self.hc_head_read = mx.ones(
            (args.hyper_connection_count,), dtype=mx.float32
        ) / float(args.hyper_connection_count)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.fa_idx: Optional[int] = next(
            (i for i, lyr in enumerate(self.layers) if not lyr.is_recurrent), None
        )
        self.ssm_idx: Optional[int] = next(
            (i for i, lyr in enumerate(self.layers) if lyr.is_recurrent), None
        )

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        ssm_verify_sink: Optional[list] = None,
        capture_layers: Optional[tuple] = None,
        capture_tap_mode: str = "block_readout",
        tree_parents: Optional[mx.array] = None,
        tree_anc_mask: Optional[mx.array] = None,
    ):
        h = (
            self.embed_tokens(inputs)
            if input_embeddings is None
            else input_embeddings
        )
        act_dtype = h.dtype
        if act_dtype == mx.float32:
            if self.layers:
                norm_dt = getattr(self.layers[0].input_layernorm, "_act_dtype", None)
                if isinstance(norm_dt, mx.Dtype) and norm_dt in (mx.bfloat16, mx.float16):
                    act_dtype = norm_dt
                else:
                    for cand in (
                        getattr(self.layers[0].self_attn.q_proj, "weight", None),
                        getattr(self.layers[0].input_layernorm, "weight", None),
                    ):
                        if cand is not None and cand.dtype in (mx.bfloat16, mx.float16):
                            act_dtype = cand.dtype
                            break
            else:
                norm_dt = getattr(self.norm, "_act_dtype", None)
                if isinstance(norm_dt, mx.Dtype) and norm_dt in (mx.bfloat16, mx.float16):
                    act_dtype = norm_dt
                elif self.norm.weight.dtype in (mx.bfloat16, mx.float16):
                    act_dtype = self.norm.weight.dtype

        if cache is None:
            cache = [None] * len(self.layers)

        fa_mask = (
            create_attention_mask(h, cache[self.fa_idx])
            if self.fa_idx is not None
            else None
        )
        ssm_mask = (
            create_ssm_mask(h, cache[self.ssm_idx])
            if self.ssm_idx is not None
            else None
        )

        tr = self.training
        n_layers = len(self.layers)
        if n_layers == 0:
            return hc_read_norm(
                hc_init(h), self.hc_head_read, self.norm, act_dtype, training=tr
            )

        l0 = self.layers[0]
        if l0.has_moe:
            streams, attn_in, shortcut = hc_init_read2_norm(
                h,
                l0.hc.attn_read,
                l0.input_layernorm,
                l0.hc.moe_read,
                l0.pre_exp_norm,
                act_dtype,
                training=tr,
            )
        else:
            streams, attn_in = hc_init_read_norm(
                h, l0.hc.attn_read, l0.input_layernorm, act_dtype, training=tr
            )
            shortcut = None

        cap_set = set(capture_layers) if capture_layers else None
        if capture_tap_mode not in ("block_readout", "wide_residual_readout"):
            raise ValueError(
                f"nemochonk unsupported capture_tap_mode {capture_tap_mode!r}; "
                "expected 'block_readout' or 'wide_residual_readout'"
            )
        from gmlx.tune.capture import active_recorder

        rec = active_recorder()
        wide_tap = capture_tap_mode == "wide_residual_readout"
        captured: dict[int, mx.array] = {}
        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            m = ssm_mask if layer.is_recurrent else fa_mask
            prep_routed = None
            if (
                layer.has_moe
                and not tr
                and shortcut is not None
                and hasattr(layer.mlp, "_prepare_routed")
            ):
                prep_routed = layer.mlp._prepare_routed(shortcut)
            if layer.is_recurrent:
                attn_out = layer.self_attn(
                    attn_in,
                    mask=m,
                    cache=c,
                    ssm_verify_sink=ssm_verify_sink,
                    tree_parents=tree_parents,
                )
            else:
                attn_out = layer.self_attn(
                    attn_in,
                    mask=m,
                    cache=c,
                    tree_parents=tree_parents,
                    tree_anc_mask=tree_anc_mask,
                    ssm_verify_sink=ssm_verify_sink,
                )

            if not layer.has_ffn:
                mix_w = layer.hc.attn_mix
                write_w = layer.hc.attn_write
                upd1, upd2 = attn_out, None
            else:
                streams, ffn_in = hc_write_read_norm(
                    streams,
                    layer.hc.attn_mix,
                    layer.hc.attn_write,
                    attn_out,
                    layer.hc.ffn_read,
                    layer.post_attention_layernorm,
                    act_dtype,
                    training=tr,
                )
                if prep_routed is not None:
                    upd1, upd2 = layer.mlp._call_parts_prepared(ffn_in, *prep_routed)
                elif layer.has_moe and hasattr(layer.mlp, "_call_parts"):
                    upd1, upd2 = layer.mlp._call_parts(ffn_in, shortcut)
                elif layer.has_moe:
                    upd1, upd2 = layer.mlp(ffn_in, shortcut), None
                else:
                    upd1, upd2 = layer.mlp(ffn_in), None
                mix_w = layer.hc.ffn_mix
                write_w = layer.hc.ffn_write

            if i + 1 < n_layers:
                nxt = self.layers[i + 1]
                if nxt.has_moe:
                    if upd2 is not None:
                        streams, attn_in, shortcut = hc_write2_read2_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            upd2,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            nxt.hc.moe_read,
                            nxt.pre_exp_norm,
                            act_dtype,
                            training=tr,
                        )
                    else:
                        streams, attn_in, shortcut = hc_write_read2_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            nxt.hc.moe_read,
                            nxt.pre_exp_norm,
                            act_dtype,
                            training=tr,
                        )
                else:
                    if upd2 is not None:
                        streams, attn_in = hc_write2_read_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            upd2,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            act_dtype,
                            training=tr,
                        )
                    else:
                        streams, attn_in = hc_write_read_norm(
                            streams,
                            mix_w,
                            write_w,
                            upd1,
                            nxt.hc.attn_read,
                            nxt.input_layernorm,
                            act_dtype,
                            training=tr,
                        )
                    shortcut = None
                if rec is not None:
                    cap_idx = layer.__dict__.get("_gmlx_capture_idx")
                    if cap_idx is not None:
                        rec.record(cap_idx, mx.stack(streams, axis=2))
                if cap_set is not None and i in cap_set:
                    if wide_tap:
                        f = self.hc_head_read
                        captured[i] = (
                            streams[0] * f[0] + streams[1] * f[1] + streams[2] * f[2]
                        ).astype(act_dtype)
                    else:
                        captured[i] = attn_in
            else:
                cap_idx = (
                    layer.__dict__.get("_gmlx_capture_idx")
                    if rec is not None
                    else None
                )
                if (wide_tap and cap_set is not None and i in cap_set) or cap_idx is not None:
                    upd = (
                        upd1.astype(mx.float32) + upd2.astype(mx.float32)
                        if upd2 is not None
                        else upd1
                    )
                    end_streams = hc_write(streams, mix_w, write_w, upd, training=tr)
                    if cap_idx is not None and rec is not None:
                        rec.record(cap_idx, mx.stack(end_streams, axis=2))
                    f = self.hc_head_read
                    tap = (
                        end_streams[0] * f[0]
                        + end_streams[1] * f[1]
                        + end_streams[2] * f[2]
                    )
                    if wide_tap and cap_set is not None and i in cap_set:
                        captured[i] = tap.astype(act_dtype)
                    h_final = self.norm(tap).astype(act_dtype)
                elif upd2 is not None:
                    h_final = hc_write2_head_norm(
                        streams,
                        mix_w,
                        write_w,
                        upd1,
                        upd2,
                        self.hc_head_read,
                        self.norm,
                        act_dtype,
                        training=tr,
                    )
                else:
                    h_final = hc_write_head_norm(
                        streams,
                        mix_w,
                        write_w,
                        upd1,
                        self.hc_head_read,
                        self.norm,
                        act_dtype,
                        training=tr,
                    )
                if cap_set is not None and i in cap_set and i not in captured:
                    captured[i] = h_final
                if capture_layers:
                    return h_final, [captured[idx] for idx in capture_layers]
                return h_final


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        ensure_registered()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.model = NemochonkModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.hidden_size, args.vocab_size, bias=False
            )

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        out = self.model(
            inputs, cache=cache, input_embeddings=input_embeddings
        )
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            ArraysCache(size=2, pooled=True)
            if layer.is_recurrent
            else NemochonkAttnCache()
            for layer in self.layers
        ]

    def sanitize(self, weights):
        return weights

    @property
    def cast_predicate(self):
        def predicate(k: str) -> bool:
            return not any(s in k for s in FP32_KEEP)

        return predicate


def _install_skinny_linears(model: nn.Module) -> int:
    """Swap bias-free half-precision nn.Linear leaves onto _SkinnyRowLinear."""
    if not _flag_on("GMLX_KQ_SKINNY", True) or _kq_op("skinny_matmul") is None:
        return 0
    model = getattr(model, "language_model", model)
    inner = getattr(model, "model", model)
    roots: list[nn.Module] = []
    layers = getattr(inner, "layers", None)
    if layers is not None:
        roots.extend(layers)
    for attr in ("lm_head", "fc"):
        m = getattr(model, attr, None)
        if isinstance(m, nn.Module):
            roots.append(m)
    seen: set[int] = set()
    n = 0
    for root in roots:
        for _, m in root.named_modules():
            mid = id(m)
            if mid in seen:
                continue
            seen.add(mid)
            if (
                type(m) is nn.Linear
                and "bias" not in m
                and m.weight.ndim == 2
                and m.weight.dtype in (mx.bfloat16, mx.float16)
            ):
                m.__class__ = _SkinnyRowLinear
                n += 1
    return n


def _fuse_any_rows(mods, hidden_size: int, max_float_rows: int):
    fused = fuse_kquant_rows(mods, hidden_size)
    if fused is not None:
        return fused
    from gmlx.load.gguf_layout import take_joined_rows
    from gmlx.load.planar_int8 import KQuantInt8Linear, view_int8_rows

    if all(type(m) is KQuantInt8Linear and "bias" not in m for m in mods):
        ws = [m.weight for m in mods]
        qs = [m.qscale for m in mods]
        mw = ws[0]
        mq = qs[0]
        for i in range(1, len(ws)):
            mw = take_joined_rows(mw, ws[i])
            mq = take_joined_rows(mq, qs[i])
            if mw is None or mq is None:
                return None
        return view_int8_rows(mods, mw, mq)
    if sum(m.weight.shape[0] for m in mods) <= max_float_rows:
        return fuse_float_rows(mods)
    return None


def install_row_fusion(model: nn.Module, max_float_rows: int = _MAX_FLOAT_FUSE_ROWS) -> int:
    """Fuse same-input skinny projections and arm 1-row half-precision GEMV."""
    model = getattr(model, "language_model", model)
    n = 0
    if os.environ.get("GMLX_GEMV_FUSE", "1") != "0":
        inner = getattr(model, "model", model)
        layers = getattr(inner, "layers", None)
        if layers is not None:
            root = "model." if inner is not model else ""
            members: set[str] = set()

            for li, layer in enumerate(layers):
                attn = getattr(layer, "self_attn", None)
                if attn is None:
                    continue
                base_path = f"{root}layers.{li}.self_attn"
                if isinstance(attn, NemochonkGDP):
                    if attn.get("_ab_fused") is None:
                        ab_mods = (attn.alpha_proj, attn.beta_proj)
                        fused = _fuse_any_rows(ab_mods, attn.hidden_size, max_float_rows)
                        if fused is not None:
                            attn._ab_fused = fused
                            members |= {
                                f"{base_path}.alpha_proj.weight",
                                f"{base_path}.beta_proj.weight",
                            }
                            n += 1
                    if attn.get("_qkv_fused") is None:
                        qkv_mods = (attn.q_proj, attn.k_proj, attn.v_proj)
                        fused = _fuse_any_rows(qkv_mods, attn.hidden_size, 0)
                        if fused is not None:
                            attn._qkv_fused = fused
                            members |= {
                                f"{base_path}.q_proj.weight",
                                f"{base_path}.k_proj.weight",
                                f"{base_path}.v_proj.weight",
                            }
                            n += 1
                elif isinstance(attn, NemochonkSparseMQA):
                    if attn.get("_kvi_fused") is None:
                        kvi_mods = (attn.k_proj, attn.v_proj, attn.indexer.wk)
                        fused = _fuse_any_rows(kvi_mods, attn.hidden_size, max_float_rows)
                        if fused is not None:
                            attn._kvi_fused = fused
                            members |= {
                                f"{base_path}.k_proj.weight",
                                f"{base_path}.v_proj.weight",
                                f"{base_path}.indexer.wk.weight",
                            }
                            n += 1

            if members:
                from gmlx.stream.pin_weights import FUSED_MEMBERS_ATTR

                prev = getattr(model, FUSED_MEMBERS_ATTR, None) or frozenset()
                object.__setattr__(model, FUSED_MEMBERS_ATTR, prev | members)

    _install_skinny_linears(model)
    return n


_REGISTERED = False
_PREFILL_COSTS_REGISTERED = False
# dsa_indexer_topk caps its score slab at 128 MiB; pages at step 4096 add 32 MiB.
_SPARSE_TRANSIENT_BYTES = 160 * 1024 * 1024


def _row_bytes(cfg) -> float:
    from gmlx.gen import prefill_decay

    def get(name: str, default: int = 0) -> int:
        v = prefill_decay._config_value(cfg, name)
        return int(v or default)

    # Chunked GDP scan holds ~6 fp32 buffers of width (C=64 + DK=128) per head,
    # plus 3-stream fp32 residuals and MoE transient buffers.
    heads = get("ssm_n_group", 24)
    dk = get("ssm_state_size", 128)
    hidden = get("hidden_size", 3072)
    return float(heads * 4 * 6 * (64 + dk) + hidden * 48)


_HALF_DTYPES = (mx.bfloat16, mx.float16)


def _sparse_prefill_half_precision(model, prompt_cache) -> bool:
    """Return False when a live model or cache would run sparse prefill in fp32."""
    from gmlx.gen import prefill_decay

    for c in prefill_decay._walk_caches(prompt_cache):
        if isinstance(c, NemochonkAttnCache):
            if getattr(c, "is_paged_nemochonk", False) and not getattr(
                c, "_dense_fallback", False
            ):
                streams = c.pool.layer_streams(c.layer_idx)
                if streams is not None and any(
                    st.dtype not in _HALF_DTYPES for st in streams
                ):
                    return False
                continue
            for arr in (c._kb, c._vb, c._ib):
                if arr is not None and arr.dtype not in _HALF_DTYPES:
                    return False

    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    embed = getattr(inner, "embed_tokens", None) or getattr(inner, "_input_embed", None)
    layers = getattr(inner, "layers", None)
    if embed is None and not layers:
        return True

    act_dtype = None
    if embed is not None:
        od = getattr(embed, "out_dtype", None)
        if isinstance(od, mx.Dtype):
            act_dtype = od
        else:
            ew = getattr(embed, "weight", None)
            if isinstance(ew, mx.array) and ew.dtype in _HALF_DTYPES + (mx.float32,):
                act_dtype = ew.dtype
    if act_dtype is None or act_dtype == mx.float32:
        if layers:
            l0 = next((lyr for lyr in layers if hasattr(lyr, "self_attn")), None)
            if l0 is not None:
                norm = getattr(l0, "input_layernorm", None)
                norm_dt = getattr(norm, "_act_dtype", None)
                if isinstance(norm_dt, mx.Dtype) and norm_dt in _HALF_DTYPES:
                    act_dtype = norm_dt
                else:
                    for cand in (
                        getattr(getattr(l0, "self_attn", None), "q_proj", None),
                        norm,
                    ):
                        w = getattr(cand, "weight", None)
                        if isinstance(w, mx.array) and w.dtype in _HALF_DTYPES:
                            act_dtype = w.dtype
                            break
                    if act_dtype is None:
                        nw = getattr(norm, "weight", None)
                        if isinstance(nw, mx.array) and nw.dtype == mx.float32:
                            act_dtype = mx.float32
        else:
            norm = getattr(inner, "norm", None)
            norm_dt = getattr(norm, "_act_dtype", None)
            if isinstance(norm_dt, mx.Dtype) and norm_dt in _HALF_DTYPES:
                act_dtype = norm_dt
            else:
                nw = getattr(norm, "weight", None)
                if isinstance(nw, mx.array) and nw.dtype in _HALF_DTYPES + (mx.float32,):
                    act_dtype = nw.dtype
    if act_dtype is not None and act_dtype not in _HALF_DTYPES:
        return False

    if layers:
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if not isinstance(attn, NemochonkSparseMQA):
                continue
            idx = getattr(attn, "indexer", None)
            for proj in (
                getattr(attn, "q_proj", None),
                getattr(attn, "k_proj", None),
                getattr(attn, "v_proj", None),
                getattr(idx, "wq_b", None),
                getattr(idx, "wk", None),
            ):
                w = getattr(proj, "weight", None)
                if isinstance(w, mx.array) and w.dtype == mx.float32:
                    return False
            break
    return True


def _sparse_prefill_ready(cfg) -> bool:
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    if (
        _kq_op("dsa_indexer_topk") is None
        or _kq_op("qsa_batch_sparse_attend") is None
    ):
        return False
    from gmlx.gen import prefill_decay
    from gmlx.load.dtypes import activation_dtype

    if activation_dtype("nemochonk") not in _HALF_DTYPES:
        return False
    for key in ("torch_dtype", "dtype"):
        dt = prefill_decay._config_value(cfg, key)
        if dt is None:
            continue
        if (isinstance(dt, mx.Dtype) and dt == mx.float32) or (
            isinstance(dt, str) and dt.lower() in ("float32", "fp32")
        ):
            return False

    def val(name: str, default: int) -> int:
        v = prefill_decay._config_value(cfg, name)
        return default if v is None else int(v)

    hd = val("head_dim", 0)
    vhd = val("v_head_dim", hd)
    return (
        hd > 0
        and hd == vhd
        and hd <= 256
        and hd % 32 == 0
        and val("indexer_head_dim", 0) == 128
        and val("indexer_n_heads", 0) in (4, 16, 32, 64)
        and val("indexer_top_k", 0) in (512, 2048)
    )


def _register_prefill_costs() -> None:
    """Register side-effect-free prefill cost callbacks on import."""
    global _PREFILL_COSTS_REGISTERED
    if _PREFILL_COSTS_REGISTERED:
        return
    from gmlx.gen import prefill_decay

    sparse_profile = prefill_decay.ScoreTransientProfile(
        heads=1,
        bytes_per_elem=2,
        fixed_bytes=_SPARSE_TRANSIENT_BYTES,
    )
    base_provider = prefill_decay.build_score_profile(
        profile=sparse_profile,
        require_cache=NemochonkAttnCache,
        disarm_cache=BatchNemochonkAttnCache,
    )

    def score_profile(model, prompt_cache):
        cfg = getattr(model, "config", None) or getattr(model, "args", model)
        if not _sparse_prefill_ready(cfg) or not _sparse_prefill_half_precision(
            model, prompt_cache
        ):
            return None
        return base_provider(model, prompt_cache)

    def transient_declaration(config):
        if not _sparse_prefill_ready(config):
            return None
        return prefill_decay.TransientDeclaration(profile=sparse_profile)

    for mt in ("nemochonk", "nemochonk_vl"):
        prefill_decay.register_row_cost(mt, _row_bytes)
        prefill_decay.register_score_profile(mt, score_profile)
        prefill_decay.register_transient_declaration(mt, transient_declaration)
    _PREFILL_COSTS_REGISTERED = True


def ensure_registered() -> None:
    """Register NemoChonk caches, APC hooks and prefill cost profiles."""
    global _REGISTERED
    _register_prefill_costs()
    if _REGISTERED:
        return
    from gmlx.cache import bind as cache_bind

    cache_bind.register(NemochonkAttnCache)
    install_pooled_prefill_batch_gate()
    install_nemochonk_apc_support()
    _REGISTERED = True


_register_prefill_costs()
