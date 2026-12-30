# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2024 Apple Inc. (mlx-lm afmoe skeleton, MIT)
"""Vendored mlx-lm-style model for Meta Muse Glimmer (GGUF arch ``muse-glimmer``).

mlx-lm has no muse_glimmer class; this module is the runtime for llama.cpp's
``LLM_ARCH_MUSE_GLIMMER`` conversions, built from the pinned mlx-lm 0.31.3
``afmoe`` skeleton - which already has the attention output gate, per-head
QK-norm, sandwich norms and the sliding/full ``layer_types`` split - with the
MoE stripped and the Glimmer-only mechanics added:

  1. RoPE rides the sliding-window layers only; full-attention layers are NoPE.
     That is the inverse of the usual arrangement, and the reason the declared
     131072 context has no extrapolation ceiling: the largest positional offset
     ever resolved is the 2048 window.
  2. an unweighted RMSNorm on the token embeddings, before layer 0.
  3. two norm epsilons: ``rms_norm_eps`` (1e-5) on the pre-norms and the final
     norm, ``post_norm_eps`` (1e-8) on the two post-norms.
  4. ``output_multiplier`` on the logits, then a gemma-style tanh softcap.
  5. Q/K arrive interleaved (llama.cpp tags the arch LLAMA_ROPE_TYPE_NORM and
     the converter un-permutes HF's rotate_half layout), so rope runs
     ``traditional=True`` rather than permuting the wire bytes on load.

The four per-layer norm weights arrive with the +1 already folded in at
conversion, so they load as plain ``nn.RMSNorm`` weights with no gemma-style
unbake; the final norm is not baked. The QK-norm weights are synthesized at
conversion to absorb ``qk_scale_factor`` (q_norm is a uniform 3.87, k_norm is
ones), which is also why the interleaved Q/K layout is safe: a uniform per-head
norm is invariant under the rope permutation.
"""

from dataclasses import dataclass
import functools
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_lm.models.activations import swiglu
from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.rope_utils import initialize_rope

from gmlx.cache.attention import (
    create_attention_mask,
    scaled_dot_product_attention,
)
from gmlx.cache import window_sdpa
from gmlx.cache.kv_append import seal_ring_own
from gmlx.cache.kv_cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    KVCache,
    RotatingKVCache,
    _rows_unpadded,
    create_causal_mask,
    is_plain_kv_cache,
)
from gmlx.envflags import env_bool


_KQ_FUSED_ENV = None
_ZERO_I32: Optional[mx.array] = None
_SKIPPED_MASK = object()


def _muse_kq_on() -> bool:
    global _KQ_FUSED_ENV
    if _KQ_FUSED_ENV is None:
        _KQ_FUSED_ENV = env_bool("GMLX_MUSE_KQ", True)
    return _KQ_FUSED_ENV


def _on_gpu() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu


@functools.cache
def _kq_add_rmsnorm_norm():
    try:
        import mlx_kquant as kq
    except ImportError:
        return None
    fn = getattr(kq, "add_rmsnorm_norm", None)
    doc = getattr(fn, "__doc__", "") or ""
    if fn is None or "next_eps" not in doc:
        return None
    return fn


@functools.cache
def _kq_qk_norm_rope_direct():
    try:
        import mlx_kquant as kq
    except ImportError:
        return None
    fn = getattr(kq, "qk_norm_rope", None)
    doc = getattr(fn, "__doc__", "") or ""
    if fn is None or "offsets" not in doc or "apply_rope" not in doc:
        return None
    return fn


@functools.cache
def _kq_sdpa_fa_verify_chunks():
    try:
        import mlx_kquant as kq
    except ImportError:
        return None
    fn = getattr(kq, "sdpa_fa_verify", None)
    doc = getattr(fn, "__doc__", "") or ""
    if fn is None or "q_chunks" not in doc:
        return None
    return fn


@mx.compile
def _gated_mul(x: mx.array, gate: mx.array) -> mx.array:
    return x * mx.sigmoid(gate)


@mx.compile
def _scale_and_softcap_compiled(
    out: mx.array, multiplier: float, cap: float
) -> mx.array:
    out = out.astype(mx.float32) * multiplier
    return mx.tanh(out / cap) * cap


def _zero_i32() -> mx.array:
    global _ZERO_I32
    if _ZERO_I32 is None:
        _ZERO_I32 = mx.array([0], dtype=mx.int32)
    return _ZERO_I32


def _fa_verify_fold(G: int, qL: int, D: int) -> Optional[tuple[int, int]]:
    """Return ``(q_chunks, n_rows)`` for GQA-folded ``sdpa_fa_verify``, or None."""
    max_rows = 32 if D == 512 else 64
    if not 1 <= qL <= min(32, max_rows):
        return None
    g_per = min(G, max_rows // qL)
    while g_per > 1 and G % g_per != 0:
        g_per -= 1
    if G % g_per != 0:
        return None
    return G // g_per, g_per * qL


def _cache_claims_fa_verify_pre(
    cache,
    B: int,
    qL: int,
    dtype,
    Hq: int,
    Hkv: int,
    D: int,
    window: Optional[int],
) -> bool:
    """True when ``_fa_verify_sdpa`` will claim attention after ``cache`` updates,
    so the caller can skip building an attention mask for this layer group."""
    if not _muse_kq_on() or not _on_gpu() or _kq_sdpa_fa_verify_chunks() is None:
        return False
    if dtype not in (mx.float16, mx.bfloat16) or D not in (64, 128, 256):
        return False
    if Hq % Hkv != 0 or _fa_verify_fold(Hq // Hkv, qL, D) is None:
        return False
    if cache is None:
        return False
    if getattr(cache, "_dense_fallback", False) and getattr(cache, "_dense", None) is not None:
        cache = cache._dense
    if getattr(cache, "is_paged", False):
        if getattr(cache, "is_paged_batch", False):
            return False
        lease = getattr(cache, "lease", None)
        if lease is None or (lease.admitted and not lease.single_run):
            return False
        streams = cache.pool.layer_streams(cache.layer_idx)
        if streams and (
            len(streams) != 2
            or streams[0].dtype != dtype
            or streams[1].dtype != dtype
        ):
            return False
        if getattr(cache, "is_paged_window", False):
            if int(getattr(cache, "keep", 0) or 0) != 0:
                return False
            if qL == 1 and B == 1:
                return min(int(cache.offset) + 1, int(cache.max_size)) >= 2048
            return True
        if is_plain_kv_cache(cache):
            if qL == 1 and B == 1:
                return int(cache.offset) + 1 >= 2048
            return True
        return False
    ks = getattr(cache, "keys", None)
    vs = getattr(cache, "values", None)
    if ks is not None and (
        isinstance(ks, tuple)
        or isinstance(vs, tuple)
        or ks.dtype != dtype
        or vs is None
        or vs.dtype != dtype
    ):
        return False
    tc = type(cache)
    if is_plain_kv_cache(cache):
        if qL == 1 and B == 1:
            return cache.offset + 1 >= 2048
        return True
    if tc is BufferedRotatingKVCache:
        if cache.keep != 0:
            return False
        if qL == 1 and B == 1:
            post_kl = cache._idx - cache._planned_drop(1) + 1
            return post_kl >= 2048
        return True
    if tc is RotatingKVCache:
        if cache.keep != 0:
            return False
        if qL == 1 and window is not None and cache.max_size > window:
            return False
        if qL == 1 and B == 1:
            return min(cache.offset + 1, cache.max_size) >= 2048
        return True
    if tc is BatchKVCache:
        if cache._right_padding is not None:
            return False
        if qL == 1 and B == 1:
            if cache._row_ends is not None:
                return max(cache._row_ends) + 1 >= 2048
            return cache._idx + 1 >= 2048
        return True
    if tc is BatchRotatingKVCache:
        if cache._lengths is not None:
            return False
        if qL == 1:
            if window is not None and cache.max_size > window:
                return False
            if not (
                _rows_unpadded(cache)
                or (not cache.rotated and cache._idx < cache.max_size)
            ):
                return False
            if B == 1:
                return min(cache._offset + 1, cache.max_size) >= 2048
        return True
    return False


def _fa_verify_sdpa(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    cache: Optional[Any],
    scale: float,
    window: Optional[int],
    mask: Optional[Any] = None,
) -> Optional[mx.array]:
    """Single-dispatch ``kq.sdpa_fa_verify`` for Muse Glimmer decode and verify."""
    if not _muse_kq_on() or not _on_gpu():
        return None
    fn = _kq_sdpa_fa_verify_chunks()
    if fn is None:
        return None
    dt = queries.dtype
    if not isinstance(keys, mx.array) or not isinstance(values, mx.array):
        return None
    if dt not in (mx.float16, mx.bfloat16) or keys.dtype != dt or values.dtype != dt:
        return None
    B, Hq, qL, D = queries.shape
    # Never override an explicit custom array mask or a cacheless non-causal call.
    if isinstance(mask, mx.array):
        return None
    if cache is None and qL > 1 and mask != "causal":
        return None
    Hkv = keys.shape[1]
    kL = keys.shape[2]
    if D not in (64, 128, 256) or Hq % Hkv != 0 or kL < qL:
        return None
    # Stock MLX vector SDPA is faster at B=1, qL=1 below 2048 keys.
    if qL == 1 and B == 1 and kL < 2048:
        return None
    fold = _fa_verify_fold(Hq // Hkv, qL, D)
    if fold is None:
        return None
    q_chunks, n_rows = fold

    starts = None
    ends = None
    win = window or 0

    if getattr(cache, "_dense_fallback", False) and getattr(cache, "_dense", None) is not None:
        cache = cache._dense
    if cache is None or is_plain_kv_cache(cache):
        pass
    elif getattr(cache, "is_paged_window", False) and not getattr(cache, "is_paged_batch", False):
        if int(getattr(cache, "keep", 0) or 0) != 0:
            return None
    elif type(cache) is BufferedRotatingKVCache:
        if cache.keep != 0:
            return None
    elif type(cache) is RotatingKVCache:
        if cache.keep != 0:
            return None
        if qL == 1:
            if window is not None and cache.max_size > window:
                return None
            win = 0
    elif type(cache) is BatchKVCache:
        if cache._right_padding is not None:
            return None
        if not _rows_unpadded(cache):
            lp = cache.left_padding
            starts = lp if lp.dtype == mx.int32 else lp.astype(mx.int32)
        if cache._row_ends is not None:
            ends = mx.array(cache._row_ends, dtype=mx.int32)
    elif type(cache) is BatchRotatingKVCache:
        if cache._lengths is not None:
            return None
        if qL == 1:
            if window is not None and cache.max_size > window:
                return None
            if cache.rotated:
                if not _rows_unpadded(cache):
                    return None
                win = 0
            else:
                if not _rows_unpadded(cache):
                    lp = cache.left_padding
                    starts = lp if lp.dtype == mx.int32 else lp.astype(mx.int32)
                win = 0
        else:
            if not _rows_unpadded(cache):
                lp = cache.left_padding
                starts = lp if lp.dtype == mx.int32 else lp.astype(mx.int32)
    else:
        return None

    q_fold = queries.reshape(B, Hkv * q_chunks, n_rows, D)
    out = fn(q_fold, keys, values, scale, qL, starts=starts, ends=ends, window=win)
    return out.reshape(B, Hq, qL, D)


def _add_rmsnorm_norm_ok(
    r: mx.array, h: mx.array, post_norm: nn.RMSNorm, next_norm: nn.RMSNorm
) -> bool:
    if not _muse_kq_on() or not _on_gpu() or _kq_add_rmsnorm_norm() is None:
        return False
    if r.dtype not in (mx.float16, mx.bfloat16) or h.dtype != r.dtype:
        return False
    if r.shape[-1] > 16384:
        return False
    pw = getattr(post_norm, "weight", None)
    nw = getattr(next_norm, "weight", None)
    return (
        isinstance(pw, mx.array)
        and isinstance(nw, mx.array)
        and pw.dtype == r.dtype
        and nw.dtype == r.dtype
    )


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    layer_types: List[str]
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-5
    # Post-attention / post-FFN norms only (llama.cpp muse-glimmer.cpp:68,
    # HF text_config.post_norm_eps). Not carried in the GGUF.
    post_norm_eps: float = 1e-8
    rope_theta: float = 500000.0
    rope_parameters: Optional[dict] = None
    max_position_embeddings: int = 131072
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0
    tie_word_embeddings: bool = False


class Attention(nn.Module):
    reads_paged_kv = True

    def __init__(self, args: ModelArgs, use_sliding: bool):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.use_sliding = use_sliding
        self.window = args.sliding_window if use_sliding else None
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)

        # Interleaved Q/K wire layout => traditional rope. Full-attention
        # layers carry no rope at all.
        self.rope = (
            initialize_rope(
                self.head_dim,
                args.rope_theta,
                True,
                args.rope_parameters,
                args.max_position_embeddings,
            )
            if use_sliding
            else None
        )

    def _can_fused_qknr(self, dtype) -> bool:
        if self.training or not _muse_kq_on() or not _on_gpu():
            return False
        if _kq_qk_norm_rope_direct() is None:
            return False
        if dtype not in (mx.float16, mx.bfloat16):
            return False
        if self.head_dim not in (64, 96, 128, 256):
            return False
        if (
            not isinstance(getattr(self.q_norm, "weight", None), mx.array)
            or not isinstance(getattr(self.k_norm, "weight", None), mx.array)
            or self.q_norm.eps != self.k_norm.eps
        ):
            return False
        if self.rope is not None:
            if (
                type(self.rope) is not nn.RoPE
                or not self.rope.traditional
                or self.rope.dims != self.head_dim
                or self.rope.base is None
            ):
                return False
        return True

    def _qk_project_norm_rope(
        self, x: mx.array, cache: Optional[Any], offsets: Optional[mx.array] = None
    ) -> tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        q_raw = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        k_raw = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

        if self._can_fused_qknr(q_raw.dtype):
            qknr = _kq_qk_norm_rope_direct()
            assert qknr is not None
            if self.rope is None:
                return qknr(
                    q_raw,
                    k_raw,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    eps=self.q_norm.eps,
                    apply_rope=False,
                )
            if offsets is None:
                if cache is None:
                    offsets = _zero_i32()
                else:
                    off = cache.offset
                    if isinstance(off, mx.array):
                        offsets = off if off.dtype == mx.int32 else off.astype(mx.int32)
                    else:
                        offsets = mx.array([int(off)], dtype=mx.int32)
            return qknr(
                q_raw,
                k_raw,
                self.q_norm.weight,
                self.k_norm.weight,
                eps=self.q_norm.eps,
                offsets=offsets,
                base=float(self.rope.base),
                scale=float(self.rope.scale),
                apply_rope=True,
            )

        queries = self.q_norm(q_raw.transpose(0, 2, 1, 3))
        keys = self.k_norm(k_raw.transpose(0, 2, 1, 3))
        if self.rope is not None:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)
        return queries, keys

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        offsets: Optional[mx.array] = None,
    ) -> mx.array:
        B, L, _ = x.shape

        queries, keys = self._qk_project_norm_rope(x, cache, offsets=offsets)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        import sys as _sys

        _paged_mod = _sys.modules.get("gmlx.cache.paged_sdpa")
        if _paged_mod is not None and isinstance(keys, getattr(_paged_mod, "PagedKVView", ())):
            p_mask = None if mask is _SKIPPED_MASK else mask
            output = _paged_mod.paged_attention(
                queries,
                keys.cache,
                self.scale,
                mask=p_mask if p_mask is not None or L == 1 else "causal",
                window=int(self.window or 0),
            )
        else:
            output = window_sdpa.claim(
                queries, keys, values, cache, self.scale, self.window
            )
        if output is None and not self.training:
            output = _fa_verify_sdpa(
                queries, keys, values, cache, self.scale, self.window, mask=mask
            )
        if output is None and getattr(cache, "_row_ends", None) is not None:
            from gmlx.cache.row_ends import row_ends_attention

            output = row_ends_attention(queries, keys, values, cache, self.scale)
        if output is None:
            if mask is _SKIPPED_MASK:
                # Rebuild the mask from post-update key length kL if a fast path
                # unexpectedly bailed after update_and_fetch already advanced cache.
                kL = int(keys.shape[2])
                lp = (
                    cache.left_padding
                    if cache is not None
                    and hasattr(cache, "left_padding")
                    and not _rows_unpadded(cache)
                    else None
                )
                if (
                    L == 1
                    and lp is None
                    and (self.window is None or kL <= self.window)
                ):
                    real_mask = None
                else:
                    real_mask = create_causal_mask(
                        L, offset=kL - L, window_size=self.window, left_padding=lp
                    )
            else:
                real_mask = mask
            output = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self.scale, mask=real_mask
            )
        if cache is not None:
            seal_ring_own(cache, output)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        output = _gated_mul(output, self.gate_proj(x))
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        dim, hidden = args.hidden_size, args.intermediate_size
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, use_sliding: bool):
        super().__init__()
        self.use_sliding = use_sliding
        self.self_attn = Attention(args, use_sliding)
        self.mlp = MLP(args)

        dim, eps, post_eps = args.hidden_size, args.rms_norm_eps, args.post_norm_eps
        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=post_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(dim, eps=eps)
        self.post_feedforward_layernorm = nn.RMSNorm(dim, eps=post_eps)

    def forward_handoff(
        self,
        h: mx.array,
        x_in: mx.array,
        next_norm: nn.RMSNorm,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        offsets: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array]:
        """Run one layer given un-normed ``h`` and pre-normed ``x_in``,
        returning ``(h_out, next_norm(h_out))`` via fused sandwich norms."""
        r = self.self_attn(x_in, mask, cache, offsets=offsets)
        if not self.training and _add_rmsnorm_norm_ok(
            r, h, self.post_attention_layernorm, self.pre_feedforward_layernorm
        ):
            fn = _kq_add_rmsnorm_norm()
            assert fn is not None
            h, x_ffn = fn(
                r,
                h,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.eps,
                next_eps=self.pre_feedforward_layernorm.eps,
            )
        else:
            h = h + self.post_attention_layernorm(r)
            x_ffn = self.pre_feedforward_layernorm(h)

        r = self.mlp(x_ffn)
        if not self.training and _add_rmsnorm_norm_ok(
            r, h, self.post_feedforward_layernorm, next_norm
        ):
            fn = _kq_add_rmsnorm_norm()
            assert fn is not None
            h, x_next = fn(
                r,
                h,
                self.post_feedforward_layernorm.weight,
                next_norm.weight,
                self.post_feedforward_layernorm.eps,
                next_eps=next_norm.eps,
            )
        else:
            h = h + self.post_feedforward_layernorm(r)
            x_next = next_norm(h)
        return h, x_next

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        if not self.training and _add_rmsnorm_norm_ok(
            r, x, self.post_attention_layernorm, self.pre_feedforward_layernorm
        ):
            fn = _kq_add_rmsnorm_norm()
            assert fn is not None
            h, x_ffn = fn(
                r,
                x,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.eps,
                next_eps=self.pre_feedforward_layernorm.eps,
            )
        else:
            h = x + self.post_attention_layernorm(r)
            x_ffn = self.pre_feedforward_layernorm(h)
        r = self.mlp(x_ffn)
        return h + self.post_feedforward_layernorm(r)


def _cache_kv_dtypes_match(c, dtype) -> bool:
    """True when cache ``c`` has no keys yet or its K/V dtypes match ``dtype``,
    reading stream metadata on paged caches without materializing slabs."""
    if getattr(c, "is_paged", False) and not getattr(c, "_dense_fallback", False):
        streams = c.pool.layer_streams(c.layer_idx)
        if not streams:
            return True
        return (
            len(streams) == 2
            and streams[0].dtype == dtype
            and streams[1].dtype == dtype
        )
    ks = getattr(c, "keys", None)
    if ks is None:
        return True
    if not isinstance(ks, mx.array):
        return False
    vs = getattr(c, "values", None)
    return ks.dtype == dtype and isinstance(vs, mx.array) and vs.dtype == dtype


class MuseGlimmerModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.sliding_window = args.sliding_window
        self.layer_types = args.layer_types

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_type == "sliding_attention")
            for layer_type in args.layer_types
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.fa_idx = next(
            (i for i, t in enumerate(args.layer_types) if t != "sliding_attention"),
            None,
        )
        self.swa_idx = next(
            (i for i, t in enumerate(args.layer_types) if t == "sliding_attention"),
            None,
        )

    def _skip_mask(self, caches, use_sliding: bool, h: mx.array) -> bool:
        B, L, _ = h.shape
        args = self.args
        win = self.sliding_window if use_sliding else None
        if use_sliding and L >= 64 and window_sdpa._kq_window_kernel() is not None:
            if (
                _on_gpu()
                and h.dtype in (mx.float16, mx.bfloat16)
                and args.head_dim in (64, 128, 256)
                and env_bool("GMLX_SWA_KQ", True)
                and all(
                    window_sdpa._cache_in_order(c)
                    and _cache_kv_dtypes_match(c, h.dtype)
                    for layer, c in zip(self.layers, caches)
                    if layer.use_sliding
                )
            ):
                return True
        if self.training:
            return False
        return all(
            _cache_claims_fa_verify_pre(
                c,
                B,
                L,
                h.dtype,
                args.num_attention_heads,
                args.num_key_value_heads,
                args.head_dim,
                win,
            )
            for layer, c in zip(self.layers, caches)
            if layer.use_sliding == use_sliding
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        capture_layers: Optional[tuple] = None,
        inputs_embeds: Optional[mx.array] = None,
    ):
        # The embedding norm sits after llama.cpp's build_inp_embd, so injected
        # multimodal embeddings are normed alongside token embeddings.
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        h = mx.fast.rms_norm(h, None, self.args.rms_norm_eps)

        from gmlx.load.cvec_runtime import cvec_active_for_model
        from gmlx.tune.capture import capture_active

        cvec_or_cap = capture_active() or cvec_active_for_model(self)
        if cache is None:
            cache = [None] * len(self.layers)
        elif not cvec_or_cap:
            from . import records as _mg_rec

            rec_out = _mg_rec.run(self, h, cache, capture_layers)
            if rec_out is not None:
                return rec_out

        fa_mask = swa_mask = None
        if self.fa_idx is not None:
            fa_mask = (
                _SKIPPED_MASK
                if self._skip_mask(cache, False, h)
                else create_attention_mask(h, cache[self.fa_idx])
            )
        if self.swa_idx is not None:
            swa_mask = (
                _SKIPPED_MASK
                if self._skip_mask(cache, True, h)
                else create_attention_mask(
                    h, cache[self.swa_idx], window_size=self.sliding_window
                )
            )

        # Share one int32 RoPE offset array across all sliding layers when
        # their offsets match (the common case), avoiding per-layer arrays.
        shared_swa_off = None
        if not self.training and self.swa_idx is not None and _muse_kq_on() and _on_gpu():
            def _is_single_swa(c: Any) -> bool:
                if getattr(c, "_dense_fallback", False) and getattr(c, "_dense", None) is not None:
                    c = c._dense
                return type(c) in (RotatingKVCache, BufferedRotatingKVCache) or (
                    getattr(c, "is_paged_window", False)
                    and not getattr(c, "is_paged_batch", False)
                )

            sc0 = cache[self.swa_idx]
            if sc0 is None:
                shared_swa_off = _zero_i32()
            elif _is_single_swa(sc0):
                o0 = int(sc0.offset)
                if all(
                    _is_single_swa(c) and int(c.offset) == o0
                    for layer, c in zip(self.layers, cache)
                    if layer.use_sliding
                ):
                    shared_swa_off = mx.array([o0], dtype=mx.int32)

        captures = []
        cap_set = capture_layers or ()
        n_layers = len(self.layers)
        if n_layers == 0:
            x_norm = self.norm(h)
        elif self.training or cvec_or_cap:
            for idx, (layer, c) in enumerate(zip(self.layers, cache)):
                h = layer(h, swa_mask if layer.use_sliding else fa_mask, cache=c)
                if idx in cap_set:
                    captures.append(h)
            x_norm = self.norm(h)
        else:
            x_norm = self.layers[0].input_layernorm(h)
            for idx, (layer, c) in enumerate(zip(self.layers, cache)):
                next_norm = (
                    self.layers[idx + 1].input_layernorm
                    if idx + 1 < n_layers
                    else self.norm
                )
                h, x_norm = layer.forward_handoff(
                    h,
                    x_norm,
                    next_norm,
                    swa_mask if layer.use_sliding else fa_mask,
                    cache=c,
                    offsets=shared_swa_off if layer.use_sliding else None,
                )
                if idx in cap_set:
                    captures.append(h)

        if capture_layers is not None:
            return x_norm, captures
        return x_norm


def scale_and_softcap(out: mx.array, multiplier: float, cap: float) -> mx.array:
    """Logit tail shared with the vision-language wrapper: the output multiplier
    then the gemma-style tanh softcap. Computed in fp32 - llama.cpp's parity
    oracle scales and softcaps an fp32 ``result_output``, and the softcap is
    nonlinear enough that bf16 rounding moves argmax at depth."""
    if cap:
        return _scale_and_softcap_compiled(out, float(multiplier), float(cap))
    return out.astype(mx.float32) * multiplier


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MuseGlimmerModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def head(self, h: mx.array) -> mx.array:
        """Logits from a final-normed hidden state: lm_head, output multiplier,
        tanh softcap."""
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(h)
        else:
            out = self.lm_head(h)
        return scale_and_softcap(
            out, self.args.output_multiplier, self.args.final_logit_softcapping)

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None):
        return self.head(self.model(inputs, cache))

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            RotatingKVCache(max_size=self.model.sliding_window)
            if layer.use_sliding
            else KVCache()
            for layer in self.layers
        ]
