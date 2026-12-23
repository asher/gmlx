# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""LoRA modules on a K-quant or switch-linear base, plus Stacked Mode wrappers.

The vendored mlx-lm ``linear_to_lora_layers`` calls ``lora_from_kquant``
for every layer it adapts, before it consults a ``to_lora`` method, so a
``KQuantLinear``, ``KQuantSwitchLinear`` or ``KQuantEmbedding`` base gets an
owned or vendored LoRA module whatever another package has set on those
classes. The base stays frozen K-quant, and mlx-kquant's gradient with
respect to the input of the quantized matmul carries the gradient to the
adapter. Nothing here changes an mlx-kquant class.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn


def _switch_dims(layer: Any) -> tuple[int, int, int]:
    """Return ``(num_experts, in_dims, out_dims)`` for a supported switch leaf."""
    from mlx_kquant.codec_geometry import in_features
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx._vendor.mlx_lm.models.switch_layers import (
        QuantizedSwitchLinear,
        SwitchLinear,
    )
    from gmlx._vendor.mlx_vlm.models import switch_layers as vlm_sl

    if isinstance(layer, KQuantSwitchLinear):
        num_experts, out_dims, row_bytes = layer.weight.shape
        return int(num_experts), int(in_features(layer.kquant_type, row_bytes)), int(out_dims)
    if isinstance(layer, (SwitchLinear, vlm_sl.SwitchLinear)):
        num_experts, out_dims, in_dims = layer.weight.shape
        return int(num_experts), int(in_dims), int(out_dims)
    if isinstance(layer, (QuantizedSwitchLinear, vlm_sl.QuantizedSwitchLinear)):
        return int(layer.num_experts), int(layer.input_dims), int(layer.output_dims)
    raise ValueError(
        f"unsupported switch linear type for LoRA: {type(layer).__name__}"
    )


def _gather_mm_switch_delta(
    x: mx.array,
    a_t: mx.array,
    b_t: mx.array,
    scale: float,
    indices: mx.array,
    *,
    sorted_indices: bool,
    out_dtype: mx.Dtype,
) -> mx.array:
    """Compute ``scale * gather_mm(gather_mm(x, a_t), b_t)`` with CPU f32 guard.

    ``a_t`` has shape ``(E, in_dims, r)`` and ``b_t`` has shape
    ``(E, r, out_dims)``. Trainable factors must be passed directly so inline
    casts stay on the autograd tape.
    """
    dt = mx.float32 if mx.default_device() == mx.cpu else x.dtype
    x_in = x if x.dtype == dt else x.astype(dt)
    a_in = a_t if a_t.dtype == dt else a_t.astype(dt)
    b_in = b_t if b_t.dtype == dt else b_t.astype(dt)
    z = mx.gather_mm(
        x_in,
        a_in,
        rhs_indices=indices,
        sorted_indices=sorted_indices,
    )
    z = mx.gather_mm(
        z,
        b_in,
        rhs_indices=indices,
        sorted_indices=sorted_indices,
    )
    return (float(scale) * z).astype(out_dtype)


class KQuantLoRASwitchLinear(nn.Module):
    """Owned 3D LoRA wrapper for ``KQuantSwitchLinear`` and float/BF16 ``SwitchLinear``.

    Stores contiguous ``lora_a (E, in, r)`` and ``lora_b (E, r, out)`` cast
    inline on every forward (never cached in a dict), upcasts to float32 on
    ``mx.cpu``, accepts ``sorted_indices: bool = False``, and deliberately
    exposes neither ``weight``, ``kquant_type``, nor ``takes_tile_maps`` so
    fused MoE down-stack readers fall back to plain ``down_proj(...)``.
    """

    @staticmethod
    def from_base(
        linear: Any,
        *,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 2.0,
    ) -> KQuantLoRASwitchLinear:
        num_experts, in_dims, out_dims = _switch_dims(linear)
        return KQuantLoRASwitchLinear(
            linear=linear,
            input_dims=in_dims,
            output_dims=out_dims,
            num_experts=num_experts,
            r=r,
            dropout=dropout,
            scale=scale,
        )

    def __init__(
        self,
        linear: Any,
        *,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        r: int = 8,
        dropout: float = 0.0,
        scale: float = 2.0,
    ):
        super().__init__()
        self.linear = linear
        self.dropout = nn.Dropout(p=dropout)
        self.scale = float(scale)
        self.num_experts = int(num_experts)
        self.input_dims = int(input_dims)
        self.output_dims = int(output_dims)
        self.rank = int(r)
        init_scale = 1.0 / math.sqrt(self.input_dims)
        self.lora_a = mx.contiguous(
            mx.random.uniform(
                low=-init_scale,
                high=init_scale,
                shape=(self.num_experts, self.input_dims, self.rank),
            )
        )
        self.lora_b = mx.zeros(
            shape=(self.num_experts, self.rank, self.output_dims)
        )

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        y = self.linear(x, indices, sorted_indices=sorted_indices)
        if self.scale == 0.0:
            return y
        x_d = self.dropout(x)
        delta = _gather_mm_switch_delta(
            x_d,
            self.lora_a,
            self.lora_b,
            self.scale,
            indices,
            sorted_indices=sorted_indices,
            out_dtype=y.dtype,
        )
        return y + delta

    def to_gguf_pair(
        self, *, export_delta_only: bool = False
    ) -> tuple[mx.array, mx.array, int, float]:
        """Return ``(a, b, rank, scale)`` in GGUF orientation ``(E, r, in)`` / ``(E, out, r)``."""
        del export_delta_only
        a_g = mx.swapaxes(self.lora_a, 1, 2)
        b_g = mx.swapaxes(self.lora_b, 1, 2)
        return a_g, b_g, int(self.lora_a.shape[2]), float(self.scale)


class StackedLoRALinear(nn.Module):
    """Bare dense linear wrapped with frozen SFT LoRA plus optional trainable RL LoRA.

    Frozen SFT factors live outside the trainable parameter tree. Setting
    ``self.scale = 0.0`` isolates the exact frozen SFT reference policy.
    """

    _sft_a_t: mx.array
    _sft_b_t: mx.array
    _sft_scale: float
    _sft_rank: int
    _has_rl: bool
    dropout: nn.Dropout
    scale: float
    lora_a: mx.array
    lora_b: mx.array

    def __init__(
        self,
        linear: Any,
        *,
        sft_a_t: mx.array,
        sft_b_t: mx.array,
        sft_scale: float,
        r_rl: int = 0,
        scale_rl: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.linear = linear
        a_sft = mx.contiguous(sft_a_t.astype(mx.float32))
        b_sft = mx.contiguous(sft_b_t.astype(mx.float32))
        mx.eval(a_sft, b_sft)
        object.__setattr__(self, "_sft_a_t", a_sft)       # (in, r_sft)
        object.__setattr__(self, "_sft_b_t", b_sft)       # (r_sft, out)
        object.__setattr__(self, "_sft_scale", float(sft_scale))
        object.__setattr__(self, "_sft_rank", int(a_sft.shape[1]))
        in_dims = int(a_sft.shape[0])
        out_dims = int(b_sft.shape[1])
        self.input_dims = in_dims
        self.output_dims = out_dims
        if int(r_rl) > 0:
            self.dropout = nn.Dropout(p=dropout)
            self.scale = float(scale_rl)
            init_scale = 1.0 / math.sqrt(in_dims)
            self.lora_a = mx.contiguous(
                mx.random.uniform(
                    low=-init_scale,
                    high=init_scale,
                    shape=(in_dims, int(r_rl)),
                )
            )
            self.lora_b = mx.zeros(shape=(int(r_rl), out_dims))
            object.__setattr__(self, "_has_rl", True)
        else:
            self.scale = 0.0
            object.__setattr__(self, "_has_rl", False)

    @property
    def sft_nbytes(self) -> int:
        return int(self._sft_a_t.nbytes + self._sft_b_t.nbytes)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        if self._sft_scale != 0.0:
            sft_delta = (
                self._sft_scale * ((x @ self._sft_a_t) @ self._sft_b_t)
            ).astype(y.dtype)
            y = y + sft_delta
        if self._has_rl and self.scale != 0.0:
            rl_delta = (
                self.scale * ((self.dropout(x) @ self.lora_a) @ self.lora_b)
            ).astype(y.dtype)
            y = y + rl_delta
        return y

    def to_gguf_pair(
        self, *, export_delta_only: bool = False
    ) -> tuple[mx.array, mx.array, int, float] | None:
        """Return ``(a, b, rank, scale)`` in GGUF orientation ``(r, in)`` / ``(out, r)``."""
        if export_delta_only:
            if not self._has_rl:
                return None
            return (
                self.lora_a.T,
                self.lora_b.T,
                int(self.lora_a.shape[1]),
                float(self.scale),
            )
        if not self._has_rl:
            return (
                self._sft_a_t.T,
                self._sft_b_t.T,
                int(self._sft_rank),
                float(self._sft_scale),
            )
        a_sft_g = self._sft_a_t.T.astype(mx.float32)
        a_rl_g = self.lora_a.T.astype(mx.float32)
        b_sft_g = self._sft_b_t.T.astype(mx.float32) * float(self._sft_scale)
        b_rl_g = self.lora_b.T.astype(mx.float32) * float(self.scale)
        a_exp = mx.concatenate([a_sft_g, a_rl_g], axis=0)
        b_folded = mx.concatenate([b_sft_g, b_rl_g], axis=1)
        r_total = int(a_exp.shape[0])
        return a_exp, b_folded, r_total, 1.0


class StackedLoRASwitchLinear(nn.Module):
    """Bare switch linear wrapped with frozen 3D SFT LoRA plus optional trainable 3D RL LoRA.

    Both frozen SFT and trainable RL factors are cast inline per forward (never
    calling ``mx.eval`` mid-graph and never pre-multiplying ``_sft_scale`` into
    half precision). Exposes neither ``weight``, ``kquant_type``, nor
    ``takes_tile_maps`` and accepts ``sorted_indices: bool = False``.
    """

    _sft_a_t: mx.array
    _sft_b_t: mx.array
    _sft_scale: float
    _sft_rank: int
    _has_rl: bool
    dropout: nn.Dropout
    scale: float
    lora_a: mx.array
    lora_b: mx.array

    def __init__(
        self,
        linear: Any,
        *,
        sft_a_t: mx.array,
        sft_b_t: mx.array,
        sft_scale: float,
        r_rl: int = 0,
        scale_rl: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.linear = linear
        num_experts, in_dims, out_dims = _switch_dims(linear)
        a_sft = mx.contiguous(sft_a_t.astype(mx.float32))
        b_sft = mx.contiguous(sft_b_t.astype(mx.float32))
        mx.eval(a_sft, b_sft)
        if a_sft.shape[0] != num_experts or a_sft.shape[1] != in_dims or b_sft.shape[0] != num_experts or b_sft.shape[2] != out_dims or a_sft.shape[2] != b_sft.shape[1]:
            raise ValueError(
                f"stacked SFT expert factor shape mismatch: base ({num_experts}, {in_dims}, {out_dims}), "
                f"got a_t {tuple(a_sft.shape)} / b_t {tuple(b_sft.shape)}"
            )
        object.__setattr__(self, "_sft_a_t", a_sft)       # (E, in, r_sft)
        object.__setattr__(self, "_sft_b_t", b_sft)       # (E, r_sft, out)
        object.__setattr__(self, "_sft_scale", float(sft_scale))
        object.__setattr__(self, "_sft_rank", int(a_sft.shape[2]))
        self.num_experts = num_experts
        self.input_dims = in_dims
        self.output_dims = out_dims
        if int(r_rl) > 0:
            self.dropout = nn.Dropout(p=dropout)
            self.scale = float(scale_rl)
            init_scale = 1.0 / math.sqrt(in_dims)
            self.lora_a = mx.contiguous(
                mx.random.uniform(
                    low=-init_scale,
                    high=init_scale,
                    shape=(num_experts, in_dims, int(r_rl)),
                )
            )
            self.lora_b = mx.zeros(shape=(num_experts, int(r_rl), out_dims))
            object.__setattr__(self, "_has_rl", True)
        else:
            self.scale = 0.0
            object.__setattr__(self, "_has_rl", False)

    @property
    def sft_nbytes(self) -> int:
        return int(self._sft_a_t.nbytes + self._sft_b_t.nbytes)

    def __call__(
        self, x: mx.array, indices: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        y = self.linear(x, indices, sorted_indices=sorted_indices)
        if self._sft_scale != 0.0:
            sft_delta = _gather_mm_switch_delta(
                x,
                self._sft_a_t,
                self._sft_b_t,
                self._sft_scale,
                indices,
                sorted_indices=sorted_indices,
                out_dtype=y.dtype,
            )
            y = y + sft_delta
        if self._has_rl and self.scale != 0.0:
            x_d = self.dropout(x)
            delta = _gather_mm_switch_delta(
                x_d,
                self.lora_a,
                self.lora_b,
                self.scale,
                indices,
                sorted_indices=sorted_indices,
                out_dtype=y.dtype,
            )
            y = y + delta
        return y

    def to_gguf_pair(
        self, *, export_delta_only: bool = False
    ) -> tuple[mx.array, mx.array, int, float] | None:
        """Return ``(a, b, rank, scale)`` in GGUF orientation ``(E, r, in)`` / ``(E, out, r)``."""
        if export_delta_only:
            if not self._has_rl:
                return None
            return (
                mx.swapaxes(self.lora_a, 1, 2),
                mx.swapaxes(self.lora_b, 1, 2),
                int(self.lora_a.shape[2]),
                float(self.scale),
            )
        if not self._has_rl:
            return (
                mx.swapaxes(self._sft_a_t, 1, 2),
                mx.swapaxes(self._sft_b_t, 1, 2),
                int(self._sft_rank),
                float(self._sft_scale),
            )
        a_sft_g = mx.swapaxes(self._sft_a_t, 1, 2).astype(mx.float32)
        a_rl_g = mx.swapaxes(self.lora_a, 1, 2).astype(mx.float32)
        b_sft_g = mx.swapaxes(self._sft_b_t, 1, 2).astype(mx.float32) * float(
            self._sft_scale
        )
        b_rl_g = mx.swapaxes(self.lora_b, 1, 2).astype(mx.float32) * float(self.scale)
        a_exp = mx.concatenate([a_sft_g, a_rl_g], axis=1)
        b_folded = mx.concatenate([b_sft_g, b_rl_g], axis=2)
        r_total = int(a_exp.shape[1])
        return a_exp, b_folded, r_total, 1.0


def is_kquant(layer) -> bool:
    """True iff ``lora_from_kquant`` builds a LoRA module for ``layer``."""
    from mlx_kquant.nn import KQuantEmbedding, KQuantLinear, KQuantSwitchLinear

    return isinstance(layer, (KQuantLinear, KQuantSwitchLinear, KQuantEmbedding))


def lora_from_kquant(layer, *, r: int, scale: float, dropout: float):
    """Owned or vendored LoRA module around the K-quant ``layer``, or None
    when ``layer`` is not a K-quant class. The input width comes from the
    codec geometry, since the K-quant modules store only the packed row
    width."""
    from mlx_kquant.codec_geometry import in_features
    from mlx_kquant.nn import KQuantEmbedding, KQuantLinear, KQuantSwitchLinear

    from gmlx._vendor.mlx_lm.tuner.lora import (
        LoRAEmbedding,
        LoRALinear,
    )

    if isinstance(layer, KQuantSwitchLinear):
        return KQuantLoRASwitchLinear.from_base(
            layer, r=r, dropout=dropout, scale=scale
        )
    if isinstance(layer, KQuantLinear):
        out_dims, row_bytes = layer.weight.shape
        lora = LoRALinear(
            input_dims=in_features(layer.kquant_type, row_bytes),
            output_dims=out_dims, r=r, dropout=dropout, scale=scale)
        return lora.update_modules({"linear": layer})
    if isinstance(layer, KQuantEmbedding):
        lora = LoRAEmbedding(
            num_embeddings=layer.num_embeddings, dims=layer.dims, r=r,
            dropout=dropout, scale=scale)
        return lora.update_modules({"embedding": layer})
    return None
