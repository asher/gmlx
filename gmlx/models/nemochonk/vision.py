# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Pixtral vision encoder for NemoChonk mmproj GGUFs.

Reference runtime: llama.cpp ``tools/mtmd/models/pixtral.cpp`` and
``tools/mtmd/mtmd-graph.cpp`` ``build_rope_2d(..., interleave_freq=true)``.

NemoChonk's Pixtral mmproj converter sets ``is_mistral_format = True``, keeping
``attn_q`` and ``attn_k`` in Mistral's native interleaved rotary layout
(traditional RoPE pairs ``(2k, 2k+1)``):
  - Head dims ``[0 : head_dim // 2]`` rotate by row index ``pos_h`` with even
    frequencies ``freqs[0], freqs[2], ...``.
  - Head dims ``[head_dim // 2 : head_dim]`` rotate by column index ``pos_w``
    with odd frequencies ``freqs[1], freqs[3], ...``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_vlm.models.base import BaseModelConfig


@dataclass
class VisionConfig(BaseModelConfig):
    model_type: str = "pixtral"
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    head_dim: int = 128
    num_channels: int = 3
    image_size: int = 1540
    patch_size: int = 14
    spatial_merge_size: int = 2
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    projection_dim: int = 3072

    def __post_init__(self):
        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_attention_heads


def _apply_interleaved_rope_2d(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Rotate interleaved ``(2i, 2i+1)`` pairs of ``q, k [B, H, S, D]``."""
    B, H, S, D = q.shape
    half = D // 2
    qr = q.reshape(B, H, S, half, 2)
    kr = k.reshape(B, H, S, half, 2)
    q0, q1 = qr[..., 0], qr[..., 1]
    k0, k1 = kr[..., 0], kr[..., 1]
    q_out = mx.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], axis=-1)
    k_out = mx.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], axis=-1)
    return q_out.reshape(B, H, S, D), k_out.reshape(B, H, S, D)


def _block_diagonal_mask(
    patch_counts: Sequence[int], dtype: mx.Dtype
) -> Optional[mx.array]:
    """Return ``None`` for a single image, else a ``[1, 1, S, S]`` additive mask."""
    if len(patch_counts) <= 1:
        return None
    img_ids = mx.concatenate(
        [
            mx.full((int(cnt),), idx, dtype=mx.int32)
            for idx, cnt in enumerate(patch_counts)
        ],
        axis=0,
    )
    same = img_ids[:, None] == img_ids[None, :]
    zero = mx.array(0.0, dtype=dtype)
    neg = mx.array(-float("inf"), dtype=dtype)
    return mx.where(same, zero, neg)[None, None, :, :]


class Pixtral2DRotaryEmbedding:
    """Interleaved 2-D rotary frequencies matching ``mtmd_graph::build_rope_2d``."""

    def __init__(self, head_dim: int, theta: float):
        if head_dim % 4 != 0:
            raise ValueError(
                f"Pixtral2DRotaryEmbedding expected head_dim divisible by 4, "
                f"found {head_dim}"
            )
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        freqs = 1.0 / (
            self.theta
            ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
        )
        self.freqs_h = freqs[::2]
        self.freqs_w = freqs[1::2]

    def __call__(
        self, grid_hw: Sequence[Tuple[int, int]], dtype: mx.Dtype
    ) -> Tuple[mx.array, mx.array]:
        angles_list = []
        for nh, nw in grid_hw:
            h_idx = mx.arange(nh, dtype=mx.float32)
            w_idx = mx.arange(nw, dtype=mx.float32)
            ah = mx.broadcast_to(
                (h_idx[:, None] * self.freqs_h[None, :])[:, None, :],
                (nh, nw, self.freqs_h.shape[0]),
            )
            aw = mx.broadcast_to(
                (w_idx[:, None] * self.freqs_w[None, :])[None, :, :],
                (nh, nw, self.freqs_w.shape[0]),
            )
            angles_list.append(
                mx.concatenate([ah, aw], axis=-1).reshape(nh * nw, -1)
            )
        angles = (
            angles_list[0]
            if len(angles_list) == 1
            else mx.concatenate(angles_list, axis=0)
        )
        cos = mx.cos(angles).astype(dtype)[None, None, :, :]
        sin = mx.sin(angles).astype(dtype)[None, None, :, :]
        return cos, sin


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        dim = config.hidden_size
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        if self.num_heads * self.head_dim != dim:
            raise ValueError(
                f"VisionAttention expected num_heads * head_dim == {dim}, "
                f"found {self.num_heads} * {self.head_dim}"
            )
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def __call__(
        self,
        x: mx.array,
        position_embeddings: Tuple[mx.array, mx.array],
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        cos, sin = position_embeddings
        q, k = _apply_interleaved_rope_2d(q, k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        dim = config.hidden_size
        inter = config.intermediate_size
        self.gate_proj = nn.Linear(dim, inter, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class VisionEncoderLayer(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.attention_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attention = VisionAttention(config)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = VisionMLP(config)

    def __call__(
        self,
        x: mx.array,
        position_embeddings: Tuple[mx.array, mx.array],
        mask: Optional[mx.array] = None,
    ) -> mx.array:
        x = x + self.attention(
            self.attention_norm(x), position_embeddings, mask=mask
        )
        return x + self.feed_forward(self.ffn_norm(x))


class VisionEncoder(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.layers = [
            VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)
        ]


class PixtralVisionModel(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.patch_size = int(config.patch_size)
        self.patch_conv = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False,
        )
        self.ln_pre = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.transformer = VisionEncoder(config)
        self.rope_2d = Pixtral2DRotaryEmbedding(
            config.head_dim, config.rope_theta
        )

    def __call__(
        self,
        x: mx.array,
        output_hidden_states: Optional[bool] = None,
        image_sizes: Optional[Sequence] = None,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, ...]]]:
        """Encode NHWC ``x [N_img, H, W, C]`` into concatenated patch tokens."""
        conv_dtype = self.patch_conv.weight.dtype
        if x.dtype != conv_dtype:
            x = x.astype(conv_dtype)

        if image_sizes is None:
            sizes = [(int(x.shape[1]), int(x.shape[2]))] * int(x.shape[0])
        else:
            sizes = []
            for sz in image_sizes:
                raw = sz.tolist() if hasattr(sz, "tolist") else sz
                sizes.append((int(raw[0]), int(raw[1])))

        if len(sizes) != int(x.shape[0]):
            raise ValueError(
                f"PixtralVisionModel expected {x.shape[0]} image_sizes entries, "
                f"found {len(sizes)}"
            )

        conv_out = self.patch_conv(x)
        grid_hw: List[Tuple[int, int]] = []
        flat_patches: List[mx.array] = []
        patch_counts: List[int] = []
        for img_embed, (h_px, w_px) in zip(conv_out, sizes):
            nh = h_px // self.patch_size
            nw = w_px // self.patch_size
            cropped = img_embed[:nh, :nw, :]
            grid_hw.append((nh, nw))
            patch_counts.append(nh * nw)
            flat_patches.append(cropped.reshape(nh * nw, cropped.shape[-1]))

        tokens = (
            flat_patches[0]
            if len(flat_patches) == 1
            else mx.concatenate(flat_patches, axis=0)
        )[None, :, :]
        tokens = self.ln_pre(tokens)

        pos_emb = self.rope_2d(grid_hw, tokens.dtype)
        mask = _block_diagonal_mask(patch_counts, tokens.dtype)

        states = (tokens,) if output_hidden_states else None
        for layer in self.transformer.layers:
            tokens = layer(tokens, pos_emb, mask=mask)
            if states is not None:
                states = states + (tokens,)
        return tokens, states


class VisionModel(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.vision_model = PixtralVisionModel(config)

    def __call__(
        self,
        x: Union[mx.array, List[mx.array]],
        output_hidden_states: Optional[bool] = None,
        image_sizes: Optional[Sequence] = None,
    ):
        if isinstance(x, list):
            x = mx.concatenate([mx.array(v)[None, ...] for v in x], axis=0)
        return self.vision_model(
            x,
            output_hidden_states=output_hidden_states,
            image_sizes=image_sizes,
        )
