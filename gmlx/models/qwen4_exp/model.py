# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2024 Apple Inc. (mlx-lm qwen3_next/qwen3_5 skeleton, MIT)
"""Vendored mlx-lm-style model for Qwen3.8-Flash-Next (GGUF arch ``qwen4exp``).

mlx-lm ships no qwen4_exp class. mlx-vlm ships a qwen4_exp package from
0.7.3, and the vendored vision model (:mod:`gmlx.models.qwen4_exp.vlm_model`)
loads ahead of it. This module is the runtime for llama.cpp's
``LLM_ARCH_QWEN4EXP`` conversions. It is the qwen3.5 hybrid (gated DeltaNet
on three of every four layers, gated full attention on the fourth, a
512-expert top-10 MoE with a sigmoid-gated shared expert on every layer)
plus three mechanisms of its own:

  1. Hyper-connections. The residual is four parallel streams ``[T, 4, D]``
     initialised from the token embedding. Each sub-layer reads one mixed
     ``[T, D]`` row (grouped RMSNorm per stream, low-rank silu down / sigmoid
     up gate, mean over the streams) and writes back ``out * inject``, where
     ``inject = 2 * sigmoid(W xn / 4)`` is one scalar per stream. A final
     mixer without inject replaces output_norm.
  2. QSA sparse attention. A 4-head indexer scores mean-pooled blocks of
     ``compress_ratio`` keys (k_norm + rope at the block start position,
     ``sum_h relu(q_h . k_b)``), keeps the ``budget / ratio`` best complete
     blocks plus the incomplete tail, and attention is masked to that set.
     Dense while at most ``budget / ratio`` complete blocks exist.
  3. PLE n-gram hash embeddings on one layer: 2-gram and 3-gram hashes of the
     token history (EOS resets the context) index a huge quantized table; the
     rows gate into all four streams plus a dilated depthwise conv branch.

Wire facts the forward relies on: every norm weight is already ``(1 + w)``
baked (plain RMSNorm); the GDN output gate is sigmoid; GDN V heads are tiled
(V head ``hv`` reads K head ``hv % Hk``), so q/k are tiled explicitly before
the scan; attention ``q_proj`` carries ``[q | gate]`` per head; rotary is 64
of 256 dims with interleaved mrope sections, which for text-only positions is
plain NEOX rope.
"""

import functools
import importlib
import math
import os
import weakref
from dataclasses import dataclass, field
from typing import Any, List, NamedTuple, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.gated_delta import gated_delta_update

from gmlx.cache import bind, refusals
from gmlx.cache.attention import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from gmlx.cache.kv_cache import ArraysCache, BatchKVCache, KVCache, _BaseCache
from gmlx.envflags import env_bool, env_int
from gmlx.gen import deferred_clear
from gmlx.models.kq_levers import RecordTable, lever_cache_on
from gmlx.stream.table_hold import reading as _table_read
from gmlx.tune.attention import blocked_attention
from gmlx.tune.gdn import training_gated_delta_update
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU, SwitchLinear

from . import verify_bound as _vb
from .hc_jit import hc_jit_mix as _hc_jit_mix
from .hc_fold import fold_form as _hc_fold_form
from .hc_fold import lever_form as _hc_lever_form
from .hc_fold import plan as _hc_fold_plan
from .hc_fold import run as _hc_fold_run


def ensure_registered() -> None:
    """Register this module's ``QSAKVCache`` (gmlx.cache.bind.register):
    prompt-cache save and load resolve cache classes by name, and the APC
    QSA arms check for this class. A cache module that loads later takes it
    too."""
    bind.register(QSAKVCache)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "qwen4_exp"
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    full_attention_interval: int = 4
    layer_types: Optional[List[str]] = None
    linear_num_value_heads: int = 48
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    mrope_section: List[int] = field(default_factory=lambda: [11, 11, 10])
    max_position_embeddings: int = 262144
    num_experts: int = 512
    num_experts_per_tok: int = 10
    # Dense FFN width when num_experts is 0 (Qwen4 dense): one per layer.
    intermediate_size: Optional[Union[int, List[int]]] = None
    mtp_intermediate_size: Optional[int] = None
    # The GGUF's tokenizer.ggml.pre; QWEN4_PRE marks a Qwen4 file.
    tokenizer_pre: str = ""
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    hc_count: int = 4
    hc_lowrank: int = 320
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    compress_ratios: Optional[List[int]] = None
    ple_layer_ids: List[int] = field(default_factory=list)
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_conv_kernel: int = 4
    ple_eos_token_id: int = 0
    ple_image_token_id: Optional[int] = None
    ple_embed_dim: int = 160
    ple_table_rows: int = 0
    ple_layer_multipliers: List[int] = field(default_factory=list)
    ple_head_offsets: List[int] = field(default_factory=list)
    ple_head_vocab_sizes: List[int] = field(default_factory=list)
    tie_word_embeddings: bool = False
    kv_head_layout: str = "tiled"
    # Resolved rope scaling (gmlx.load.rope_scaling), present only when it
    # changes the rope.
    gmlx_rope_scaling: Optional[dict] = None

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "full_attention"
                if (i + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.compress_ratios is None:
            self.compress_ratios = [0] * self.num_hidden_layers
        if self.num_experts == 0:
            ff = self.intermediate_size
            if not ff:
                raise ValueError("qwen4_exp: a model with no experts needs "
                                 "intermediate_size for its dense FFN")
            if isinstance(ff, int):
                ff = [ff] * self.num_hidden_layers
            self.intermediate_size = [int(v) for v in ff]

    def ffn_width(self, layer_idx: int) -> int:
        """The dense FFN width of ``layer_idx`` (a model with no experts)."""
        ff = self.intermediate_size
        return ff[layer_idx] if isinstance(ff, list) else int(ff)


# The tokenizer.ggml.pre of a Qwen4 file. Qwen4 and Qwen3.8-Flash-Next share
# the GGUF arch qwen4exp and the model_type qwen4_exp; Flash-Next's files
# carry "qwen35".
QWEN4_PRE = "qwen4"


def is_qwen4(config) -> bool:
    """Whether ``config`` (ModelArgs, or a config dict, its text_config
    read too) is a Qwen4 file's rather than Qwen3.8-Flash-Next's, for the
    defaults measured on Qwen4 alone."""
    if isinstance(config, dict):
        text = config.get("text_config")
        pre = config.get("tokenizer_pre") or (
            text.get("tokenizer_pre") if isinstance(text, dict) else None)
    else:
        pre = getattr(config, "tokenizer_pre", None)
    return pre == QWEN4_PRE


# Norms


def _grouped_rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """RMSNorm over the last axis of ``[..., hc, D]`` with a ``[hc * D]``
    gamma: one statistic per stream, one gain per element."""
    hc, d = x.shape[-2], x.shape[-1]
    return mx.fast.rms_norm(x, None, eps) * weight.reshape(hc, d)


class GroupedRMSNorm(nn.Module):
    """RMSNorm applied per residual stream, gamma over all streams."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return _grouped_rms_norm(x, self.weight, self.eps)


class RMSNormGatedSigmoid(nn.Module):
    """``rms_norm(x) * sigmoid(gate)``: the GDN output norm (qwen3.5 uses
    silu here; this is the one numerical difference in the GDN)."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps) * mx.sigmoid(gate)


# Hyper-connections


def _plain_hc_lin(mod) -> bool:
    """True when ``mod`` exposes a raw ``weight`` and has no site capture hook."""
    return "weight" in mod and "_gmlx_site_name" not in mod.__dict__


# Every live mixer by id, for _forget_gpu_choices to drop what each keeps.
_MIXERS: "weakref.WeakValueDictionary" = weakref.WeakValueDictionary()


class HyperConnection(nn.Module):
    """Low-rank sigmoid-gated stream mixer (+ optional per-stream inject)."""

    def __init__(self, hidden: int, hc: int, lowrank: int, eps: float,
                 inject: bool = True):
        super().__init__()
        _MIXERS[id(self)] = self
        self.hc = hc
        self.hidden = hidden
        self.norm = GroupedRMSNorm(hc * hidden, eps)
        self.down = nn.Linear(hc * hidden, lowrank, bias=False)
        self.up = nn.Linear(lowrank, hc * hidden, bias=False)
        if inject:
            self.inject = nn.Linear(hc * hidden, hc, bias=False)

    def __call__(self, h: mx.array, x16=None):
        """``x16`` (a list): where the decode kernels write a float32
        mixed row, its copy in the gain's 16-bit dtype is appended."""
        B, T, hc, D = h.shape
        # A LoRA wrapper (training, or a served adapter) has no weight of
        # its own, so the kernels that read one fall back to calling it.
        down, up = self.down, self.up
        inject = self.inject if "inject" in self else None
        plain = (_plain_hc_lin(down) and _plain_hc_lin(up)
                 and (inject is None or _plain_hc_lin(inject)))
        # The kernels have no backward: training takes the ops.
        kern = not self.training
        # Keep the one op up to _kq_hc_mix_max_rows() (16, or 32 with tiled
        # MMA epilogue): faster than the prefill kernels below at those widths.
        if kern and plain and B * T <= _kq_hc_mix_max_rows():
            types = self._hcmix_types(h.dtype)
            if types is not None:
                narrow = (h.dtype == mx.float32
                          and self.norm.weight.dtype == mx.bfloat16
                          and self._readers_cast() and _hc_mix_narrow())
                # A q8_0 down, float32 inject and float up on float32
                # streams: two kernels built for the shapes, the op's bits.
                # On kq builds with the half-float MMA epilogue (which also
                # supports combine_out), kq.hc_lowrank_mix reads up weights
                # once across B=2..16, so keep hc_jit_mix for rows == 1 (or
                # mismatched half dtypes, or older kq builds without half-float
                # MMA).
                use_jit = (
                    types.get("down_type") == "q8_0"
                    and types.get("inject_type") == ""
                    and types.get("up_type") == ""
                    and (B * T == 1
                         or up.weight.dtype != self.norm.weight.dtype
                         or not _kq_hc_mix_can_combine())
                )
                if use_jit:
                    r = _hc_jit_mix(
                        h, self.norm.weight, down.weight, inject.weight,
                        up.weight, self.norm.eps,
                        self.norm.weight.dtype if narrow else None,
                        also16=x16 is not None and not narrow)
                    if r is not None:
                        if len(r) == 3:
                            x16.append(r[2])
                        return r[0], r[1]
                # One op with no copies, for the weights of any codec it
                # reads.
                if narrow:
                    return _kq_hc_mix()(
                        h, self.norm.weight, down.weight, inject.weight,
                        up.weight, self.norm.eps,
                        mixed_dtype=self.norm.weight.dtype, **types)
                return _kq_hc_mix()(h, self.norm.weight, down.weight,
                                    inject.weight, up.weight, self.norm.eps,
                                    **types)
        if kern and B * T <= 8 and plain and self._hclr_ok(h.dtype):
            norm, front, epi = _kq_hc()
            xn = norm(h, self.norm.weight, self.norm.eps)
            lo, inj = front(xn, down.weight, inject.weight,
                            self.norm.weight.dtype)
            return epi(lo, up.weight, xn), inj
        if kern and B * T <= 8 and plain and self._hcfl_ok(h.dtype):
            return _hc_float_mix(self, h)
        use_epi_nax = (kern and plain and B * T > 16
                       and self._hcepi_nax_ok(h.dtype))
        ni = (_hc_norm_inject_kern(h, self.norm.weight, self.norm.eps,
                                   inject.weight, sig_inj=use_epi_nax)
              if kern and inject is not None and _plain_hc_lin(inject) else None)
        if ni is not None:
            xn, inj_out = ni
            xf = xn.reshape(B, T, hc * D)
            lo = nn.silu(down(xf) * (1.0 / hc))
            if use_epi_nax and lo.dtype == xn.dtype:
                return _kq_hc()[2](lo, up.weight, xn), inj_out
            up_out = up(lo)
            if use_epi_nax:
                return _hc_mix(up_out, xn), inj_out
            r = _hc_epi_kern(up_out, xn, inj_out)
            if r is not None:
                return r
            return _hc_mix(up_out, xn), 2.0 * mx.sigmoid(inj_out * (1.0 / hc))
        xn = _hc_norm_kern(h, self.norm.weight, self.norm.eps) if kern else None
        if xn is None:
            xn = self.norm(h)
        xf = xn.reshape(B, T, hc * D)
        lo = nn.silu(down(xf) * (1.0 / hc))
        up_out = up(lo)
        if inject is None:
            return _hc_mix(up_out, xn)
        inj_out = (_hc_inject_kern(xf, inject.weight)
                   if kern and _plain_hc_lin(inject) else None)
        if inj_out is None:
            inj_out = inject(xf)
        r = _hc_epi_kern(up_out, xn, inj_out) if kern else None
        if r is not None:
            return r
        # inj stays eager: compiling this sigmoid shifts its fp32 lsb and
        # the drift compounds across 96 combines per token
        return _hc_mix(up_out, xn), 2.0 * mx.sigmoid(inj_out * (1.0 / hc))

    def fold_prefill_ok(self, h_dtype, hc: int, D: int) -> bool:
        """Whether fold_prefill can take a [B, T, hc, D] stream of h_dtype."""
        if (self.training or _hc_kerns() is None or hc != 4
                or D % 1024 != 0 or not (1 <= D // 1024 <= 4)
                or h_dtype not in (mx.float16, mx.bfloat16)
                or "inject" not in self or not _plain_hc_lin(self.inject)):
            return False
        w_inj = self.inject.weight
        return (w_inj.dtype == mx.float32
                and w_inj.shape == (hc, hc * D)
                and self.norm.weight.shape == (hc * D,))

    def _hcepi_nax_ok(self, h_dtype) -> bool:
        """True when kq.hc_lowrank_epilogue's NAX prefill kernel takes this
        mixer's q8_0 up projection on half-float streams."""
        from gmlx.envflags import env_bool
        if (not _kq_hc_epi_has_nax()
                or not env_bool("GMLX_Q4_HC_EPI_NAX", True)):
            return False
        if (self.hc != 4 or h_dtype not in (mx.float16, mx.bfloat16)
                or self.hidden % 64 != 0
                or not _plain_hc_lin(self.up) or not _plain_hc_lin(self.down)
                or getattr(self.up, "kquant_type", None) != "q8_0"):
            return False
        if (getattr(self.down, "kquant_type", None) is None
                and self.down.weight.dtype != h_dtype):
            return False
        lr = self.down.weight.shape[0]
        return (lr % 64 == 0 and lr <= 512
                and self.up.weight.shape[0] == 4 * self.hidden
                and self.up.weight.shape[1] == (lr // 32) * 34)

    def fold_prefill(self, h: mx.array, out: mx.array, prev_inj: mx.array):
        """Prefill-width combine + norm + inject fusion: returns
        (h_new, mixed, inject), or None when ineligible."""
        if self.training or "inject" not in self:
            return None
        inject = self.inject
        if not _plain_hc_lin(inject):
            return None
        use_epi_nax = self._hcepi_nax_ok(h.dtype)
        r = _hc_combine_norm_inject_kern(
            h, out, prev_inj, self.norm.weight, self.norm.eps, inject.weight,
            sig_inj=use_epi_nax)
        if r is None:
            return None
        hn, xn, inj_out = r
        B, T, hc, D = hn.shape
        xf = xn.reshape(B, T, hc * D)
        lo = nn.silu(self.down(xf) * (1.0 / hc))
        if use_epi_nax and lo.dtype == xn.dtype:
            return hn, _kq_hc()[2](lo, self.up.weight, xn), inj_out
        up_out = self.up(lo)
        if use_epi_nax:
            return hn, _hc_mix(up_out, xn), inj_out
        epi = _hc_epi_kern(up_out, xn, inj_out)
        if epi is not None:
            mixed, inj = epi
        else:
            mixed = _hc_mix(up_out, xn)
            inj = 2.0 * mx.sigmoid(inj_out * (1.0 / hc))
        return hn, mixed, inj

    def _hclr_ok(self, h_dtype) -> bool:
        """Fused-path eligibility: kq hc_lowrank ops present, q8_0 down/up
        wire, f32 inject, half norm gain, kernel-aligned shapes. Cached per
        module after the first call (weights are frozen post-load)."""
        ok = self.__dict__.get("_hclr_cache")
        if ok is None:
            ok = (
                self.hc == 4
                and "inject" in self
                and getattr(self.down, "kquant_type", None) == "q8_0"
                and getattr(self.up, "kquant_type", None) == "q8_0"
                and self.inject.weight.dtype == mx.float32
                and self.norm.weight.dtype in (mx.float16, mx.bfloat16)
                and self.hidden % 64 == 0
                and self.down.weight.shape[0] % 32 == 0
                and self.down.weight.shape[0] <= 512
            )
            self.__dict__["_hclr_cache"] = ok
        return (ok and _kq_hc() is not None
                and (h_dtype == mx.float32
                     or h_dtype == self.norm.weight.dtype))

    def _hcmix_types(self, h_dtype):
        """The codec kwargs of kq hc_lowrank_mix for this mixer's weights,
        or None when it does not take them: a weight codec it does not
        read, up blocks that do not divide the rank, or no inject. Cached
        per module like ``_hclr_ok``."""
        types = self.__dict__.get("_hcmix_cache")
        if types is None:
            if not _on_gpu():
                return None
            types = False
            codecs = _kq_hc_mix_codecs()
            half = self.norm.weight.dtype
            lr = self.down.weight.shape[0]
            if (codecs and self.hc == 4 and "inject" in self
                    and half in (mx.float16, mx.bfloat16)
                    and self.hidden % 64 == 0 and lr % 32 == 0
                    and lr <= 512):
                found = {}
                for name, mod in (("down", self.down),
                                  ("inject", self.inject), ("up", self.up)):
                    c = getattr(mod, "kquant_type", None)
                    if c is None:
                        c = _HC_FLOAT_CODECS.get(mod.weight.dtype)
                    if c is None or c not in codecs:
                        found = None
                        break
                    found[name] = c
                if found is not None and lr % _hc_block(found["up"]) == 0:
                    # A mixer that reads only q8_0 and f32 takes no codec
                    # kwargs.
                    types = {} if codecs == _HC_Q8_MIX else {
                        f"{k}_type": "" if v in _HC_FLOAT_CODEC_NAMES else v
                        for k, v in found.items()}
            self.__dict__["_hcmix_cache"] = types
        if types is False or not (h_dtype == mx.float32
                                  or h_dtype == self.norm.weight.dtype):
            return None
        return types

    def _readers_cast(self) -> bool:
        """Whether the readers of this mixer's row cast a float32 row to
        bfloat16 (``_mixed_row_readers_cast`` on the layer prepare_runtime
        named). Kept until a module of the model is replaced or wrapped;
        a mixer outside a prepared layer never narrows."""
        r = self.__dict__.get("_hcmix_readers")
        if r is None or r[0] != _VERIFY_EPOCH:
            layer, which = self.__dict__.get("_hcmix_owner", (None, ""))
            layer = layer() if layer is not None else None
            r = (_VERIFY_EPOCH,
                 layer is not None and _mixed_row_readers_cast(layer, which))
            if not _on_gpu():
                return r[1]
            self.__dict__["_hcmix_readers"] = r
        return r[1]

    def arm_fold(self, form) -> None:
        """Keep ``form`` (hc_fold.fold_form, read at load; a ``_FoldLater``
        holds it until the first fold on the GPU) for this mixer's fold;
        None turns it off. The plan is built at the first fold, as
        the readers' cast it depends on is (``_readers_cast``, kept for the
        verify epoch from its first read), and again only when the weights
        or the epoch change."""
        self.__dict__["_fold"] = (form, None, None, None)

    def _fold_plan(self):
        """hc_fold.plan of this mixer's weights for the form armed at
        load, while they are the arrays it read and the readers' cast is
        the one it saw; None where the one-row call on float32 streams
        does not run the kq op hc_fold copies (q8_0 down and up, float32
        inject), a LoRA wrapper (no weight of its own), training, or no
        form."""
        c = self.__dict__.get("_fold")
        if c is None or c[0] is None or self.training:
            return None
        try:
            down, inject, up = self["down"], self["inject"], self["up"]
            if not (_plain_hc_lin(down) and _plain_hc_lin(inject)
                    and _plain_hc_lin(up)):
                return None
            w = (self["norm"]["weight"], down["weight"],
                 inject["weight"], up["weight"])
        except KeyError:
            return None
        cw = c[2]
        if (c[1] != _VERIFY_EPOCH or cw is None or cw[0] is not w[0]
                or cw[1] is not w[1] or cw[2] is not w[2]
                or cw[3] is not w[3]):
            if not _on_gpu():
                return None
            if type(c[0]) is _FoldLater:
                c = (c[0].form, None, None, None)
                self.__dict__["_fold"] = c
            plan = None
            if self._hcmix_types(mx.float32) is not None:
                narrow = (w[0].dtype == mx.bfloat16
                          and self._readers_cast() and _hc_mix_narrow())
                plan = _hc_fold_plan(*w, self.norm.eps,
                                     w[0].dtype if narrow else None, c[0])
            c = (c[0], _VERIFY_EPOCH, w, plan)
            self.__dict__["_fold"] = c
        return c[3]

    def foldable(self) -> bool:
        """Whether the mixer has a plan to fold a combine into."""
        return self._fold_plan() is not None

    def kq_foldable(self) -> bool:
        """Whether kq.hc_lowrank_mix can fold a preceding combine into this
        mixer on float32 streams (any codec it reads, up to 32 rows)."""
        if self.training or not _kq_hc_mix_has_combine():
            return False
        down, up = self.down, self.up
        inject = self.inject if "inject" in self else None
        if not (_plain_hc_lin(down) and _plain_hc_lin(up)
                and inject is not None and _plain_hc_lin(inject)):
            return False
        return self._hcmix_types(mx.float32) is not None

    def fold_kq(self, h: mx.array, out: mx.array, prev_inj: mx.array):
        """Combine ``h + out * prev_inj`` inside ``kq.hc_lowrank_mix`` for
        up to 32 rows on float32 or half-float streams: returns
        ``(hn, mixed, inject)``, or None when ineligible."""
        B, T, hc, D = h.shape
        # Half-float streams stay half-float only when rows > 8 (matching
        # _hc_combine_kern); rows <= 8 promote to float32 in _hc_combine_ops.
        h_ok = (h.dtype == mx.float32
                or (B * T > 8 and _kq_hc_mix_can_combine_half()
                    and h.dtype == self.norm.weight.dtype))
        if (self.training or not _kq_hc_mix_has_combine()
                or not (1 <= B * T <= _kq_hc_mix_max_rows())
                or not h_ok
                or prev_inj.dtype != mx.float32
                or prev_inj.shape != (B, T, hc)
                or out.shape != (B, T, D)):
            return None
        down, up = self.down, self.up
        inject = self.inject if "inject" in self else None
        if not (_plain_hc_lin(down) and _plain_hc_lin(up)
                and inject is not None and _plain_hc_lin(inject)):
            return None
        types = self._hcmix_types(h.dtype)
        if types is None:
            return None
        if (out.dtype != h.dtype
                and not (h.dtype == mx.float32
                         and out.dtype == self.norm.weight.dtype)):
            return None
        narrow = (h.dtype == mx.float32
                  and self.norm.weight.dtype == mx.bfloat16
                  and self._readers_cast() and _hc_mix_narrow())
        kw = dict(types, combine_out=out, combine_inj=prev_inj)
        if narrow:
            kw["mixed_dtype"] = self.norm.weight.dtype
        mixed, inj, hn = _kq_hc_mix()(
            h, self.norm.weight, down.weight, inject.weight, up.weight,
            self.norm.eps, **kw)
        return hn, mixed, inj

    def fold(self, h: mx.array, out: mx.array, inject: mx.array, x16=None):
        """``self(_hc_combine(h, out, inject), x16=x16)`` of one row in
        hc_fold's kernels, the combine in the mixer's front, with the bits
        of the combine and the kq op the call runs: (streams, mixed,
        inject), or None where the mixer has no plan or the row is not one
        it takes. ``x16`` (a list) gets the float32 row's copy in the
        gain's dtype from the same kernel."""
        p = self._fold_plan()
        if p is None:
            return None
        r = _hc_fold_run(p, h, out, inject, x16 is not None)
        if r is None:
            return None
        mixed, inj, hn, m16 = r
        if m16 is not None:
            x16.append(m16)
        return hn, mixed, inj

    def narrowed(self, h: mx.array, mixed: mx.array) -> bool:
        """Whether ``mixed`` is this mixer's row for the float32 streams
        ``h`` written in bfloat16. Only the one op writes such a row: the
        ops and the older kernels keep a float32 one."""
        return (h.dtype == mx.float32 and mixed.dtype == mx.bfloat16
                and self._hcmix_types(h.dtype) is not None)

    def _hcfl_ok(self, h_dtype) -> bool:
        """Eligibility of the float-weight fused path: half down, up and
        norm gain of one dtype, an inject of that dtype or float32,
        kernel-aligned shapes. Cached per module like ``_hclr_ok``."""
        ok = self.__dict__.get("_hcfl_cache")
        if ok is None:
            half = self.norm.weight.dtype
            k = self.hc * self.hidden
            ok = (
                self.hc == 4
                and "inject" in self
                and half in (mx.float16, mx.bfloat16)
                and getattr(self.down, "kquant_type", None) is None
                and getattr(self.up, "kquant_type", None) is None
                and self.down.weight.dtype == half
                and self.up.weight.dtype == half
                and self.inject.weight.dtype in (half, mx.float32)
                and self.hidden % 64 == 0
                and k % 256 == 0
                and self.down.weight.shape[0] % 4 == 0
                and self.down.weight.shape == (self.down.weight.shape[0], k)
                and self.up.weight.shape == (k, self.down.weight.shape[0])
            )
            self.__dict__["_hcfl_cache"] = ok
        return (ok and _kq_hc() is not None and _hc_float_kerns() is not None
                and (h_dtype == mx.float32
                     or h_dtype == self.norm.weight.dtype))


# Decode-width HC kernels for float down and up weights (a GGUF that keeps
# the low-rank pair at bf16). The eager chain runs each mixer as a dozen
# ops around three matmuls; here it is the kq norm and two dispatches that
# read each weight once for every row. Rounding points are the eager
# chain's: a dot rounds to the result dtype before its activation, and so
# does each op after it. Accumulation is fp32. GMLX_Q4_HC_FLOAT_KERN=0
# disables.

# Front: 4 output rows per threadgroup, one simdgroup per K segment, 8
# values per lane per 256-column chunk. The last threadgroup does the 4
# inject rows.
_HC_FLOAT_FRONT_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint grp = thread_position_in_grid.y / SG;
    bool down = grp < (uint)(LR / 4);
    int out0 = down ? (int)grp * 4 : 0;
    float result[R * 4];
    for (int i = 0; i < R * 4; i++) result[i] = 0.0f;
    int k0 = (int)sg * (K / SG);
    for (int k = k0; k < k0 + K / SG; k += 256) {
        int kg = k + (int)lane * 8;
        float wt[4][8];
        for (int o = 0; o < 4; o++) {
            if (down) {
                auto wr = wd + (size_t)(out0 + o) * K + kg;
                for (int i = 0; i < 8; i++) wt[o][i] = (float)wr[i];
            } else {
                auto wr = wi + (size_t)o * K + kg;
                for (int i = 0; i < 8; i++) wt[o][i] = (float)wr[i];
            }
        }
        for (int r = 0; r < R; r++) {
            auto xr = xn + (size_t)r * K + kg;
            float xt[8];
            for (int i = 0; i < 8; i++) xt[i] = (float)xr[i];
            for (int o = 0; o < 4; o++) {
                float p = 0.0f;
                for (int i = 0; i < 8; i++) p = metal::fma(xt[i], wt[o][i], p);
                result[r * 4 + o] += p;
            }
        }
    }
    threadgroup float part[SG * R * 4];
    for (int i = 0; i < R * 4; i++) {
        float v = simd_sum(result[i]);
        if (lane == 0) part[sg * R * 4 + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < (uint)(R * 4)) {
        float v = 0.0f;
        for (int g = 0; g < SG; g++) v += part[g * R * 4 + lane];
        int r = (int)lane / 4, o = (int)lane % 4;
        if (down) {
            float t = (float)(LoT)v * 0.25f;
            float sig = (float)(LoT)(1.0f / (1.0f + metal::precise::exp(-t)));
            lo[(size_t)r * LR + out0 + o] = (LoT)(t * sig);
        } else {
            float t = (float)(InjT)v * 0.25f;
            inj[(size_t)r * 4 + o] = (InjT)(2.0f * (float)(InjT)(
                1.0f / (1.0f + metal::precise::exp(-t))));
        }
    }
"""

# Epilogue: one lane per (d, stream) walks its up row once for every row
# of lo. The 4 stream lanes of a d are neighbors in a simdgroup, and each
# reads the other three for the mean.
_HC_FLOAT_EPI_SRC = r"""
    uint gid = thread_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    int s = (int)(gid % 4u);
    int d = (int)(gid / 4u);
    bool live = d < D;
    int dd = live ? d : 0;
    auto w = wu + (size_t)(s * D + dd) * LR;
    float acc[R];
    for (int r = 0; r < R; r++) acc[r] = 0.0f;
    for (int j = 0; j < LR; j += 4) {
        float w0 = (float)w[j], w1 = (float)w[j + 1];
        float w2 = (float)w[j + 2], w3 = (float)w[j + 3];
        for (int r = 0; r < R; r++) {
            auto lor = lo + (size_t)r * LR + j;
            acc[r] += (float)lor[0] * w0 + (float)lor[1] * w1
                    + (float)lor[2] * w2 + (float)lor[3] * w3;
        }
    }
    ushort base = (ushort)(lane & ~3u);
    for (int r = 0; r < R; r++) {
        float a = (float)(LoT)acc[r];
        float g = (float)(LoT)(1.0f / (1.0f + metal::precise::exp(-a)));
        float p = (float)(LoT)(g * (float)xn[(size_t)r * 4 * D + s * D + dd]);
        float m = simd_shuffle(p, base);
        m += simd_shuffle(p, (ushort)(base + 1));
        m += simd_shuffle(p, (ushort)(base + 2));
        m += simd_shuffle(p, (ushort)(base + 3));
        if (s == 0 && live) mixed[(size_t)r * D + d] = (LoT)(m * 0.25f);
    }
"""

_hc_float_kerns_cache = None


def _hc_float_kerns():
    """The decode-width float-weight HC kernels (front, epilogue), or None."""
    global _hc_float_kerns_cache
    if _hc_float_kerns_cache is None:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        if (env_bool("GMLX_Q4_HC_FLOAT_KERN", True)
                and mx.metal.is_available()
                and mx.default_device().type == mx.DeviceType.gpu):
            _hc_float_kerns_cache = (
                mx.fast.metal_kernel(
                    name="gmlx_hc_float_front",
                    input_names=["xn", "wd", "wi"],
                    output_names=["lo", "inj"], source=_HC_FLOAT_FRONT_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_float_epi",
                    input_names=["lo", "wu", "xn"],
                    output_names=["mixed"], source=_HC_FLOAT_EPI_SRC),
            )
        else:
            _hc_float_kerns_cache = False
    return _hc_float_kerns_cache or None


def _hc_float_mix(m, h: mx.array):
    """``HyperConnection.__call__`` for float down and up weights at
    decode width: (mixed, inject) in the eager chain's dtypes."""
    B, T, hc, D = h.shape
    R, K = B * T, hc * D
    LR = m.down.weight.shape[0]
    front, epi = _hc_float_kerns()
    xn = _kq_hc()[0](h, m.norm.weight, m.norm.eps)
    wi = m.inject.weight
    injt = mx.float32 if mx.float32 in (xn.dtype, wi.dtype) else xn.dtype
    sg = next(n for n in (5, 4, 2, 1) if K % (n * 256) == 0)
    lo, inj = front(
        inputs=[xn, m.down.weight, wi],
        template=[("LoT", xn.dtype), ("InjT", injt), ("K", K), ("LR", LR),
                  ("R", R), ("SG", sg)],
        grid=(32, sg * (LR // 4 + 1), 1), threadgroup=(32, sg, 1),
        output_shapes=[(B, T, LR), (B, T, hc)],
        output_dtypes=[xn.dtype, injt])
    mixed = epi(
        inputs=[lo, m.up.weight, xn],
        template=[("LoT", xn.dtype), ("D", D), ("LR", LR), ("R", R)],
        grid=(-(-hc * D // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(B, T, D)], output_dtypes=[xn.dtype])[0]
    return mixed, inj


# Prefill-width HC kernels: the compiled epilogues still run the
# [B, T, hc, D] elementwise chains at ~1/4 of achievable bandwidth (the
# mean-over-streams and broadcast-combine patterns defeat mx.compile's
# fusion), and the inject GEMV's [hc, hc*D] fp32 weight forces the
# stock matmul onto a promoted fp32 path that re-reads x. Four
# single-pass kernels cover the norm, the mix+inject epilogue, the
# combine, and the inject GEMV; each falls back to the op path when
# ineligible. GMLX_Q4_HC_PREFILL_KERN=0 disables all four.

_HC_NORM_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint row  = thread_position_in_grid.z;      // b*T*hc + ...
    uint s_idx = row % HC;
    uint flat = sg * 32 + lane;
    auto x_ = x + (size_t)row * D;
    auto y_ = y + (size_t)row * D;
    auto g_ = gamma + (size_t)s_idx * D;

    threadgroup float ssq[SGS];
    float acc = 0.0f;
    for (uint d = flat * 4; d < (uint)D; d += SGS * 128) {
        float4 xv = float4(*reinterpret_cast<const device vec<InT, 4>*>(x_ + d));
        acc += metal::dot(xv, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) ssq[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int s = 0; s < SGS; ++s) tot += ssq[s];
    float scale = rsqrt(tot / (float)D + eps[0]);
    // normalized value rounds to InT before the gain multiply, matching
    // mx.fast.rms_norm's rounding points
    for (uint d = flat * 4; d < (uint)D; d += SGS * 128) {
        vec<InT, 4> xv = *reinterpret_cast<const device vec<InT, 4>*>(x_ + d);
        vec<InT, 4> gv = *reinterpret_cast<const device vec<InT, 4>*>(g_ + d);
        vec<InT, 4> yv;
        for (int j = 0; j < 4; ++j)
            yv[j] = (InT)((float)(InT)((float)xv[j] * scale) * (float)gv[j]);
        *reinterpret_cast<device vec<InT, 4>*>(y_ + d) = yv;
    }
"""

_HC_EPI_SRC = r"""
    uint gid = thread_position_in_grid.x;       // b*T*(D/4) + ...
    constexpr uint D4 = D / 4;
    uint bt = gid / D4;
    uint d4 = gid % D4;
    uint d = d4 * 4;
    auto u_ = upo + (size_t)bt * HC * D + d;
    auto x_ = xn + (size_t)bt * HC * D + d;
    // InT casts mirror the eager op chain's per-op rounding (sigmoid ->
    // InT gate, gate*xn -> InT product, fp32 mean); without them the
    // fp32 drift compounds across the 96 combines per token
    float4 acc = float4(0.0f);
    for (int s = 0; s < HC; ++s) {
        vec<InT, 4> uv = *reinterpret_cast<const device vec<InT, 4>*>(
            u_ + (size_t)s * D);
        vec<InT, 4> xv = *reinterpret_cast<const device vec<InT, 4>*>(
            x_ + (size_t)s * D);
        for (int j = 0; j < 4; ++j) {
            float sig = (float)(InT)(1.0f / (1.0f + metal::precise::exp(-(float)uv[j])));
            acc[j] += (float)(InT)(sig * (float)xv[j]);
        }
    }
    vec<InT, 4> mv;
    for (int j = 0; j < 4; ++j) mv[j] = (InT)(acc[j] * (1.0f / (float)HC));
    *reinterpret_cast<device vec<InT, 4>*>(mixed + (size_t)bt * D + d) = mv;
    if (d4 == 0) {
        for (int c = 0; c < HC; ++c) {
            float iv = (float)(InT)(injo[(size_t)bt * HC + c]
                                    * (1.0f / (float)HC));
            inj[(size_t)bt * HC + c] =
                2.0f * (float)(InT)(1.0f / (1.0f + metal::precise::exp(-iv)));
        }
    }
"""

_HC_EPI_V8_SRC = r"""
    uint gid = thread_position_in_grid.x;       // b*T*(D/8) + ...
    constexpr uint D8 = D / 8;
    uint bt = gid / D8;
    uint d8 = gid % D8;
    uint d = d8 * 8;
    auto u_ = upo + (size_t)bt * HC * D + d;
    auto x_ = xn + (size_t)bt * HC * D + d;
    const float inv = 1.0f / (float)HC;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (int s = 0; s < HC; ++s) {
        uint4 ur = *reinterpret_cast<const device uint4*>(u_ + (size_t)s * D);
        uint4 xr = *reinterpret_cast<const device uint4*>(x_ + (size_t)s * D);
        vec<InT, 4> u0 = as_type<vec<InT, 4>>(ur.xy);
        vec<InT, 4> u1 = as_type<vec<InT, 4>>(ur.zw);
        vec<InT, 4> x0 = as_type<vec<InT, 4>>(xr.xy);
        vec<InT, 4> x1 = as_type<vec<InT, 4>>(xr.zw);
        for (int j = 0; j < 4; ++j) {
            float s0 = (float)(InT)(1.0f / (1.0f + metal::precise::exp(-(float)u0[j])));
            float s1 = (float)(InT)(1.0f / (1.0f + metal::precise::exp(-(float)u1[j])));
            acc0[j] += (float)(InT)(s0 * (float)x0[j]);
            acc1[j] += (float)(InT)(s1 * (float)x1[j]);
        }
    }
    vec<InT, 4> m0, m1;
    for (int j = 0; j < 4; ++j) {
        m0[j] = (InT)(acc0[j] * inv);
        m1[j] = (InT)(acc1[j] * inv);
    }
    uint4 mr = uint4(as_type<uint2>(m0), as_type<uint2>(m1));
    *reinterpret_cast<device uint4*>(mixed + (size_t)bt * D + d) = mr;
    if (d8 == 0) {
        for (int c = 0; c < HC; ++c) {
            float iv = (float)(InT)(injo[(size_t)bt * HC + c] * inv);
            inj[(size_t)bt * HC + c] =
                2.0f * (float)(InT)(1.0f / (1.0f + metal::precise::exp(-iv)));
        }
    }
"""

_HC_COMBINE_SRC = r"""
    uint gid = thread_position_in_grid.x;       // b*T*(D/4) + ...
    constexpr uint D4 = D / 4;
    uint bt = gid / D4;
    uint d = (gid % D4) * 4;
    vec<InT, 4> ov = *reinterpret_cast<const device vec<InT, 4>*>(
        out + (size_t)bt * D + d);
    // product rounds to InT before the add, mirroring the eager ops
    for (int s = 0; s < HC; ++s) {
        float ij = inj[(size_t)bt * HC + s];
        size_t off = (size_t)(bt * HC + s) * D + d;
        vec<InT, 4> hv = *reinterpret_cast<const device vec<InT, 4>*>(h + off);
        vec<InT, 4> yv;
        for (int j = 0; j < 4; ++j)
            yv[j] = (InT)((float)hv[j] + (float)(InT)((float)ov[j] * ij));
        *reinterpret_cast<device vec<InT, 4>*>(yn + off) = yv;
    }
"""

_HC_INJECT_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint bt   = thread_position_in_grid.z;      // b*T + ...
    uint flat = sg * 32 + lane;
    auto x_ = x + (size_t)bt * N;

    // fp32 accumulation over fp32 weights, matching the stock promoted
    // matmul; only the reduction order differs (fp32 lsb class, rounded
    // to InT by the epi kernel before the sigmoid)
    threadgroup float part[SGS * HC];
    float acc[HC];
    for (int s = 0; s < HC; ++s) acc[s] = 0.0f;
    for (uint i = flat * 4; i < (uint)N; i += SGS * 128) {
        float4 xv = float4(*reinterpret_cast<const device vec<InT, 4>*>(x_ + i));
        for (int s = 0; s < HC; ++s)
            acc[s] += metal::dot(
                xv, *reinterpret_cast<const device float4*>(w + (size_t)s * N + i));
    }
    for (int s = 0; s < HC; ++s) {
        float v = simd_sum(acc[s]);
        if (lane == 0) part[sg * HC + s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < (uint)HC) {
        float tot = 0.0f;
        for (int g = 0; g < SGS; ++g) tot += part[g * HC + lane];
        y[(size_t)bt * HC + lane] = tot;
    }
"""

# Fused norm + inject in one pass: holds the stream slices in registers so
# neither h nor xn is re-read from DRAM.
_HC_NORM_INJECT_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint bt   = thread_position_in_grid.z;
    uint flat = sg * 32 + lane;
    constexpr uint K_ITERS = D / (SGS * 128);
    constexpr uint N = HC * D;

    vec<InT, 4> hv[HC][K_ITERS];
    float ssq[HC];
    for (int s = 0; s < HC; ++s) ssq[s] = 0.0f;
    for (uint it = 0; it < K_ITERS; ++it) {
        uint d0 = (it * SGS * 32 + flat) * 4;
        for (int s = 0; s < HC; ++s) {
            size_t off = (size_t)(bt * HC + s) * D + d0;
            vec<InT, 4> v = *reinterpret_cast<const device vec<InT, 4>*>(h + off);
            hv[s][it] = v;
            float4 vf = float4(v);
            ssq[s] += metal::dot(vf, vf);
        }
    }
    threadgroup float red[SGS * HC];
    for (int s = 0; s < HC; ++s) {
        float v = simd_sum(ssq[s]);
        if (lane == 0) red[sg * HC + s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale[HC];
    for (int s = 0; s < HC; ++s) {
        float tot = 0.0f;
        for (int g = 0; g < SGS; ++g) tot += red[g * HC + s];
        scale[s] = rsqrt(tot / (float)D + eps[0]);
    }
    float iacc[HC];
    for (int c = 0; c < HC; ++c) iacc[c] = 0.0f;
    for (int s = 0; s < HC; ++s) {
        float sc = scale[s];
        for (uint it = 0; it < K_ITERS; ++it) {
            uint d0 = (it * SGS * 32 + flat) * 4;
            uint col = (uint)s * D + d0;
            vec<InT, 4> gv = *reinterpret_cast<const device vec<InT, 4>*>(gamma + col);
            vec<InT, 4> v = hv[s][it];
            vec<InT, 4> xv;
            for (int j = 0; j < 4; ++j)
                xv[j] = (InT)((float)(InT)((float)v[j] * sc) * (float)gv[j]);
            size_t off = (size_t)(bt * HC + s) * D + d0;
            *reinterpret_cast<device vec<InT, 4>*>(xn + off) = xv;
            float4 xf = float4(xv);
            for (int c = 0; c < HC; ++c)
                iacc[c] += metal::dot(
                    xf, *reinterpret_cast<const device float4*>(
                        w + (size_t)c * N + col));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < HC; ++c) {
        float v = simd_sum(iacc[c]);
        if (lane == 0) red[sg * HC + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < (uint)HC) {
        float tot = 0.0f;
        for (int g = 0; g < SGS; ++g) tot += red[g * HC + lane];
        if (SIG_INJ) tot = 2.0f / (1.0f + metal::precise::exp(-tot * (1.0f / (float)HC)));
        inj_out[(size_t)bt * HC + lane] = tot;
    }
"""

# Fused combine + norm + inject in one pass: computes h_new in registers,
# writes h_new and xn once each, and accumulates inject without re-reading
# h_new or xn from DRAM.
_HC_COMBINE_NORM_INJECT_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint bt   = thread_position_in_grid.z;
    uint flat = sg * 32 + lane;
    constexpr uint K_ITERS = D / (SGS * 128);
    constexpr uint N = HC * D;

    float pinj[HC];
    for (int s = 0; s < HC; ++s) pinj[s] = prev_inj[(size_t)bt * HC + s];

    vec<InT, 4> hn[HC][K_ITERS];
    float ssq[HC];
    for (int s = 0; s < HC; ++s) ssq[s] = 0.0f;
    for (uint it = 0; it < K_ITERS; ++it) {
        uint d0 = (it * SGS * 32 + flat) * 4;
        vec<InT, 4> ov = *reinterpret_cast<const device vec<InT, 4>*>(
            out + (size_t)bt * D + d0);
        for (int s = 0; s < HC; ++s) {
            size_t off = (size_t)(bt * HC + s) * D + d0;
            vec<InT, 4> hv = *reinterpret_cast<const device vec<InT, 4>*>(h + off);
            vec<InT, 4> yv;
            float ij = pinj[s];
            for (int j = 0; j < 4; ++j)
                yv[j] = (InT)((float)hv[j] + (float)(InT)((float)ov[j] * ij));
            *reinterpret_cast<device vec<InT, 4>*>(yn + off) = yv;
            hn[s][it] = yv;
            float4 yf = float4(yv);
            ssq[s] += metal::dot(yf, yf);
        }
    }
    threadgroup float red[SGS * HC];
    for (int s = 0; s < HC; ++s) {
        float v = simd_sum(ssq[s]);
        if (lane == 0) red[sg * HC + s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale[HC];
    for (int s = 0; s < HC; ++s) {
        float tot = 0.0f;
        for (int g = 0; g < SGS; ++g) tot += red[g * HC + s];
        scale[s] = rsqrt(tot / (float)D + eps[0]);
    }
    float iacc[HC];
    for (int c = 0; c < HC; ++c) iacc[c] = 0.0f;
    for (int s = 0; s < HC; ++s) {
        float sc = scale[s];
        for (uint it = 0; it < K_ITERS; ++it) {
            uint d0 = (it * SGS * 32 + flat) * 4;
            uint col = (uint)s * D + d0;
            vec<InT, 4> gv = *reinterpret_cast<const device vec<InT, 4>*>(gamma + col);
            vec<InT, 4> v = hn[s][it];
            vec<InT, 4> xv;
            for (int j = 0; j < 4; ++j)
                xv[j] = (InT)((float)(InT)((float)v[j] * sc) * (float)gv[j]);
            size_t off = (size_t)(bt * HC + s) * D + d0;
            *reinterpret_cast<device vec<InT, 4>*>(xn + off) = xv;
            float4 xf = float4(xv);
            for (int c = 0; c < HC; ++c)
                iacc[c] += metal::dot(
                    xf, *reinterpret_cast<const device float4*>(
                        w + (size_t)c * N + col));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < HC; ++c) {
        float v = simd_sum(iacc[c]);
        if (lane == 0) red[sg * HC + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < (uint)HC) {
        float tot = 0.0f;
        for (int g = 0; g < SGS; ++g) tot += red[g * HC + lane];
        if (SIG_INJ) tot = 2.0f / (1.0f + metal::precise::exp(-tot * (1.0f / (float)HC)));
        inj_out[(size_t)bt * HC + lane] = tot;
    }
"""

_hc_prefill_kerns = None


def _hc_kerns():
    """The prefill-width HC kernels, or None."""
    if not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu:
        return None
    global _hc_prefill_kerns
    if _hc_prefill_kerns is None:
        from gmlx.envflags import env_bool
        if env_bool("GMLX_Q4_HC_PREFILL_KERN", True):
            _hc_prefill_kerns = (
                mx.fast.metal_kernel(
                    name="gmlx_hc_norm_v4",
                    input_names=["x", "gamma", "eps"],
                    output_names=["y"], source=_HC_NORM_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_epi_v4",
                    input_names=["upo", "xn", "injo"],
                    output_names=["mixed", "inj"], source=_HC_EPI_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_combine_v4",
                    input_names=["h", "out", "inj"],
                    output_names=["yn"], source=_HC_COMBINE_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_inject_v4",
                    input_names=["x", "w"],
                    output_names=["y"], source=_HC_INJECT_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_norm_inject_v4",
                    input_names=["h", "gamma", "eps", "w"],
                    output_names=["xn", "inj_out"],
                    source=_HC_NORM_INJECT_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_combine_norm_inject_v4",
                    input_names=["h", "out", "prev_inj", "gamma", "eps", "w"],
                    output_names=["yn", "xn", "inj_out"],
                    source=_HC_COMBINE_NORM_INJECT_SRC),
                mx.fast.metal_kernel(
                    name="gmlx_hc_epi_v8",
                    input_names=["upo", "xn", "injo"],
                    output_names=["mixed", "inj"], source=_HC_EPI_V8_SRC),
            )
        else:
            _hc_prefill_kerns = False
    return _hc_prefill_kerns or None


def _hc_norm_kern(x: mx.array, weight: mx.array, eps: float):
    B, T, hc, D = x.shape
    kerns = _hc_kerns()
    SGS = 8
    if kerns is None or B * T <= 8 or D % (SGS * 32) or x.dtype not in (
            mx.float16, mx.bfloat16):
        return None
    return kerns[0](
        inputs=[x, weight.astype(x.dtype), mx.array([eps], dtype=mx.float32)],
        template=[("InT", x.dtype), ("D", D), ("HC", hc), ("SGS", SGS)],
        grid=(32, SGS, B * T * hc), threadgroup=(32, SGS, 1),
        output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


def _hc_epi_kern(up_out: mx.array, xn: mx.array, inj_out: mx.array):
    B, T, hc, D = xn.shape
    kerns = _hc_kerns()
    if (kerns is None or B * T <= 8 or D < hc or D % 4
            or xn.dtype not in (mx.float16, mx.bfloat16)
            or up_out.dtype != xn.dtype):
        return None
    if D % 8 == 0:
        n = B * T * (D // 8)
        kern = kerns[6]
    else:
        n = B * T * (D // 4)
        kern = kerns[1]
    return kern(
        inputs=[up_out, xn, inj_out.astype(mx.float32)],
        template=[("InT", xn.dtype), ("D", D), ("HC", hc)],
        grid=(n, 1, 1), threadgroup=(min(256, n), 1, 1),
        output_shapes=[(B, T, D), (B, T, hc)],
        output_dtypes=[xn.dtype, mx.float32])


def _hc_inject_kern(xf: mx.array, weight: mx.array):
    B, T, N = xf.shape
    kerns = _hc_kerns()
    SGS = 8
    if (kerns is None or B * T <= 8 or N % (SGS * 32)
            or weight.dtype != mx.float32
            or xf.dtype not in (mx.float16, mx.bfloat16)):
        return None
    hc = weight.shape[0]
    return kerns[3](
        inputs=[xf, weight],
        template=[("InT", xf.dtype), ("N", N), ("HC", hc), ("SGS", SGS)],
        grid=(32, SGS, B * T), threadgroup=(32, SGS, 1),
        output_shapes=[(B, T, hc)], output_dtypes=[mx.float32])[0]


def _hc_combine_kern(h: mx.array, out: mx.array, inject: mx.array):
    B, T, hc, D = h.shape
    kerns = _hc_kerns()
    if (kerns is None or D % 4 or h.dtype not in (mx.float16, mx.bfloat16)
            or out.dtype != h.dtype or inject.dtype != mx.float32
            or inject.shape != (B, T, hc)):
        return None
    n = B * T * (D // 4)
    return kerns[2](
        inputs=[h, out, inject],
        template=[("InT", h.dtype), ("D", D), ("HC", hc)],
        grid=(n, 1, 1), threadgroup=(min(256, n), 1, 1),
        output_shapes=[h.shape], output_dtypes=[h.dtype])[0]


def _hc_norm_inject_kern(h: mx.array, gamma: mx.array, eps: float,
                         w_inj: mx.array, sig_inj: bool = False):
    B, T, hc, D = h.shape
    kerns = _hc_kerns()
    SGS = 8
    step = SGS * 128
    if (kerns is None or B * T <= 8 or hc != 4 or D % step != 0
            or not (1 <= D // step <= 4)
            or h.dtype not in (mx.float16, mx.bfloat16)
            or gamma.shape != (hc * D,)
            or w_inj.dtype != mx.float32 or w_inj.shape != (hc, hc * D)):
        return None
    return kerns[4](
        inputs=[h, gamma.astype(h.dtype),
                mx.array([eps], dtype=mx.float32), w_inj],
        template=[("InT", h.dtype), ("D", D), ("HC", hc), ("SGS", SGS),
                  ("SIG_INJ", 1 if sig_inj else 0)],
        grid=(32, SGS, B * T), threadgroup=(32, SGS, 1),
        output_shapes=[h.shape, (B, T, hc)],
        output_dtypes=[h.dtype, mx.float32])


def _hc_combine_norm_inject_kern(h: mx.array, out: mx.array,
                                 prev_inj: mx.array, gamma: mx.array,
                                 eps: float, w_inj: mx.array,
                                 sig_inj: bool = False):
    B, T, hc, D = h.shape
    kerns = _hc_kerns()
    SGS = 8
    step = SGS * 128
    if (kerns is None or B * T <= 16 or hc != 4 or D % step != 0
            or not (1 <= D // step <= 4)
            or h.dtype not in (mx.float16, mx.bfloat16)
            or gamma.shape != (hc * D,)
            or out.dtype != h.dtype or out.shape != (B, T, D)
            or prev_inj.dtype != mx.float32 or prev_inj.shape != (B, T, hc)
            or w_inj.dtype != mx.float32 or w_inj.shape != (hc, hc * D)):
        return None
    return kerns[5](
        inputs=[h, out, prev_inj, gamma.astype(h.dtype),
                mx.array([eps], dtype=mx.float32), w_inj],
        template=[("InT", h.dtype), ("D", D), ("HC", hc), ("SGS", SGS),
                  ("SIG_INJ", 1 if sig_inj else 0)],
        grid=(32, SGS, B * T), threadgroup=(32, SGS, 1),
        output_shapes=[h.shape, h.shape, (B, T, hc)],
        output_dtypes=[h.dtype, h.dtype, mx.float32])


@mx.compile
def _hc_mix(up_out: mx.array, xn: mx.array) -> mx.array:
    B, T, hc, D = xn.shape
    gate = mx.sigmoid(up_out).reshape(B, T, hc, D)
    return (gate * xn).mean(axis=2)


@mx.compile
def _hc_combine_ops(h: mx.array, out: mx.array, inject: mx.array) -> mx.array:
    return h + out[:, :, None, :] * inject[..., None]


def _hc_combine(h: mx.array, out: mx.array, inject: mx.array,
                kern: bool = True) -> mx.array:
    """``kern`` False keeps to the ops, which have a backward."""
    if kern and h.shape[0] * h.shape[1] > 8:
        y = _hc_combine_kern(h, out, inject)
        if y is not None:
            return y
    return _hc_combine_ops(h, out, inject)


class _Pending(NamedTuple):
    """A layer's last residual combine, ``h + out * inject``, left for the
    next layer's mixer to fold into its front (HyperConnection.fold)."""
    h: mx.array
    out: mx.array
    inject: mx.array

    def resolve(self, kern: bool = True) -> mx.array:
        return _hc_combine(self.h, self.out, self.inject, kern=kern)


def _mix_after(hc, h: mx.array, out: mx.array, inject: mx.array,
               x16=None, kern: bool = True, form=None, kq_fold: bool = False):
    """(streams, mixed, inject) of ``hc(_hc_combine(h, out, inject))``.
    With ``form`` (the model's, from hc_fold.fold_form at load) one row
    folds the combine into the mixer (HyperConnection.fold); with ``kq_fold``
    up to 32 rows fold into ``kq.hc_lowrank_mix``
    (HyperConnection.fold_kq); prefill rows fold combine + norm + inject in
    HyperConnection.fold_prefill."""
    rows = h.shape[0] * h.shape[1]
    if form is not None and kern and rows == 1:
        r = hc.fold(h, out, inject, x16)
        if r is not None:
            return r
    if kq_fold and kern and 1 <= rows <= _kq_hc_mix_max_rows():
        r = hc.fold_kq(h, out, inject)
        if r is not None:
            return r
    if kern and rows > 16:
        r = hc.fold_prefill(h, out, inject)
        if r is not None:
            return r
    h = _hc_combine(h, out, inject, kern=kern)
    mixed, inj = hc(h) if x16 is None else hc(h, x16=x16)
    return h, mixed, inj


# A router-only MoE block's tail and the combine after it in one kernel:
# the ops' bf16 products and row-order sum (col_reduce_small's thread rows),
# the shared expert's mix, then h + float(out) * inject with the product
# rounded on its own, as the compiled combine does.
_MOE_TAIL_SRC = r"""
    const uint gid = thread_position_in_grid.x;
    const uint t = gid / D;
    const uint d = gid % D;
    if (t >= T_ROWS) return;
    const device InT* yr = y + (size_t)t * KX * D + d;
    const uint s0 = t * (KX + 1);
    InT m = InT(0);
    for (int j = 0; j < KX; ++j) {
        const InT p = yr[(size_t)j * D] * InT(sc[s0 + j]);
        m = p + m;
    }
    const InT s = InT(sc[s0 + KX]) * sh[(size_t)t * D + d];
    const InT o = m + s;
    for (int c = 0; c < HC; ++c) {
        const size_t i = ((size_t)t * HC + c) * D + d;
        const float q = float(o) * inj[t * HC + c];
        hn[i] = h[i] + q;
    }
"""


@functools.lru_cache(maxsize=1)
def _moe_tail_kernel():
    from gmlx.envflags import env_bool
    if (not env_bool("GMLX_Q4_MOE_TAIL", True)
            or not mx.metal.is_available()):
        return None
    return mx.fast.metal_kernel(
        name="gmlx_q4_moe_tail", input_names=["y", "sc", "sh", "h", "inj"],
        output_names=["hn"], source=_MOE_TAIL_SRC)


def _moe_tail_ops(y, sc, sh):
    """The router-only block's mix, as the block computes it."""
    rows, k = y.shape[:-2], y.shape[-2]
    w = sc.astype(y.dtype)
    y = (y * w[..., :k].reshape(*rows, k, 1)).sum(axis=-2)
    return y + w[..., k:].reshape(*rows, 1) * sh


def _moe_tail_kern(h, y, sc, sh, inject):
    kern = _moe_tail_kernel()
    rows, (k, D) = y.shape[:-2], y.shape[-2:]
    t = 1
    for r in rows:
        t *= r
    if (kern is None or mx.default_device().type != mx.DeviceType.gpu
            or h.dtype != mx.float32 or inject.dtype != mx.float32
            or y.dtype not in (mx.float16, mx.bfloat16)
            or sh.dtype != y.dtype or sh.shape != (*rows, D)
            or sc.size != t * (k + 1) or sc.shape[-1] != k + 1
            or h.ndim != len(rows) + 2 or h.shape[:-2] != rows
            or h.shape[-1] != D or inject.shape != h.shape[:-1]):
        return None
    n = t * D
    return kern(
        inputs=[y, sc, sh, h, inject],
        template=[("InT", y.dtype), ("KX", k), ("D", D),
                  ("HC", h.shape[-2]), ("T_ROWS", t)],
        grid=(n, 1, 1), threadgroup=(min(256, n), 1, 1),
        output_shapes=[h.shape], output_dtypes=[mx.float32])[0]


# The plain q8_0 down gather (kq_q8_0_gather_qmv: 8 values a lane, one
# fma a value, a block's partial times its scale, lanes summed) for every
# routed slot of an output row in one simdgroup, then the tail above. A
# step of 2 to 32 rows is faster through it than through the two kernels;
# one row reads the same.
_MOE_DOWN_TAIL_ROWS = (2, 32)
_MOE_DOWN_TAIL_SRC = r"""
    const uint lane = thread_position_in_grid.x;
    const uint d = thread_position_in_grid.y;
    const uint t = thread_position_in_grid.z;
    constexpr int RB = K / 32 * 34;
    const uint s0 = t * (KX + 1);
    InT m = InT(0);
    for (int j = 0; j < KX; ++j) {
        const size_t e = (size_t)inds[t * KX + j];
        const device uint8_t* wr = w + (e * D + d) * RB;
        const device InT* xs = x + ((size_t)t * KX + j) * K;
        float result = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 256) {
            const int kg = k0 + lane * 8;
            const int blk = kg / 32;
            const int within = kg - blk * 32;
            const device uint8_t* b = wr + blk * 34;
            const float dv = float(*(const device half*)b);
            const device char* qp = (const device char*)(b + 2 + within);
            float partial = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial = fma(float(xs[kg + i]), float(qp[i]), partial);
            result = fma(dv, partial, result);
        }
        const InT yj = InT(simd_sum(result));
        const InT p = yj * InT(sc[s0 + j]);
        m = p + m;
    }
    if (lane < HC) {
        const InT s = InT(sc[s0 + KX]) * sh[(size_t)t * D + d];
        const InT o = m + s;
        const size_t i = ((size_t)t * HC + lane) * D + d;
        const float q = float(o) * inj[t * HC + lane];
        hn[i] = h[i] + q;
    }
"""
_MOE_DOWN_TAIL_HDR = """#include <metal_simdgroup>
using namespace metal;
"""


@functools.lru_cache(maxsize=1)
def _moe_down_tail_kernel():
    from gmlx.envflags import env_bool
    if (not env_bool("GMLX_Q4_MOE_DOWN_TAIL", True)
            or not env_bool("GMLX_Q4_MOE_TAIL", True)
            or not mx.metal.is_available()):
        return None
    return mx.fast.metal_kernel(
        name="gmlx_q4_moe_down_tail",
        input_names=["x", "w", "inds", "sc", "sh", "h", "inj"],
        output_names=["hn"], source=_MOE_DOWN_TAIL_SRC,
        header=_MOE_DOWN_TAIL_HDR)


def _moe_down_tail_kern(h, hx, wd, idx, sc, sh, inject):
    """``_moe_tail_kern`` over the down gather of the GLU rows ``hx``
    [t, k, K] through the q8_0 stack ``wd`` at ``idx`` [t, k], t the rows
    of ``h``. None where the kernel does not take the inputs."""
    kern = _moe_down_tail_kernel()
    if (kern is None or mx.default_device().type != mx.DeviceType.gpu
            or hx.ndim != 3 or h.ndim < 2):
        return None
    rows, (HC, D) = h.shape[:-2], h.shape[-2:]
    t = 1
    for r in rows:
        t *= r
    n, k, K = hx.shape
    rb = K // 32 * 34
    if (h.dtype != mx.float32 or inject.dtype != mx.float32
            or inject.shape != h.shape[:-1]
            or hx.dtype not in (mx.float16, mx.bfloat16)
            or sh.dtype != hx.dtype or sh.shape != (*rows, D)
            or t < 1 or n != t or idx.shape != (n, k)
            or idx.dtype not in (mx.uint32, mx.int32)
            or K < 256 or K % 256 or D % 8
            or wd.dtype != mx.uint8 or wd.size == 0 or wd.size % (D * rb)
            or sc.dtype != mx.float32
            or sc.size != t * (k + 1) or sc.shape[-1] != k + 1):
        return None
    return kern(
        inputs=[hx, wd, idx, sc, sh, h, inject],
        template=[("InT", hx.dtype), ("KX", k), ("K", K), ("D", D),
                  ("HC", HC)],
        grid=(32, D, t), threadgroup=(32, 2, 1),
        output_shapes=[h.shape], output_dtypes=[mx.float32])[0]


def _mlp_combine(layer, h: mx.array, mixed: mx.array, inject: mx.array,
                 kern: bool = True, pend: bool = False):
    """``_hc_combine(h, layer.mlp(mixed), inject)``, with a router-only
    MoE block's tail and the combine in one kernel, and at
    ``_MOE_DOWN_TAIL_ROWS`` rows its q8_0 down gather too, same bits.
    With ``pend``, a combine that would run on its own is returned as a
    _Pending for the next layer's mixer to fold."""
    parts = getattr(layer.mlp, "kq_tail_parts", None) if kern else None
    if parts is None:
        out = layer.mlp(mixed)
        if pend and kern:
            return _Pending(h, out, inject)
        return _hc_combine(h, out, inject, kern=kern)
    dparts = None
    lo, hi = _MOE_DOWN_TAIL_ROWS
    if (lo <= mixed.size // mixed.shape[-1] <= hi
            and _moe_down_tail_kernel() is not None):
        dparts = getattr(layer.mlp, "kq_down_tail_parts", None)
    r = dparts(mixed) if dparts is not None else parts(mixed)
    if not isinstance(r, tuple):
        if pend:
            return _Pending(h, r, inject)
        return _hc_combine(h, r, inject, kern=kern)
    if len(r) == 6:
        hx, wd, idx, ydown, sc, sh = r
        y = _moe_down_tail_kern(h, hx, wd, idx, sc, sh, inject)
        if y is not None:
            return y
        r = (ydown(), sc, sh)
    y = _moe_tail_kern(h, *r, inject)
    if y is not None:
        return y
    return _hc_combine(h, _moe_tail_ops(*r), inject, kern=kern)


# Gated DeltaNet


def _conv_state_in(state: mx.array, dtype) -> mx.array:
    """A conv state in the activation dtype of the call it feeds. Decode
    runs the hc residual float32, and a conv state whose input follows it
    is float32: on the real model the PLE's, and a GDN's after a forward
    its op chain ran (2 to 8 rows with no verify sink, a step wider than
    the kq mixers take). A retire record keeps them. A prefill after its
    restore would concatenate them into its bf16 rows and run float32
    from there on, where the hc prefill kernels decline; the cast keeps
    it in the dtype a fresh prefill runs. A bf16 call always runs bf16,
    and a float32 call (decode, a verify block) gets the state the
    concatenation promoted before."""
    return state if state.dtype == dtype else state.astype(dtype)


@functools.lru_cache(maxsize=1)
def _mixed16() -> bool:
    """``GMLX_Q4_MIXED16=0``: the GDN decode step casts the mixer's
    float32 row for its k-quant rows, as one more dispatch."""
    return env_bool("GMLX_Q4_MIXED16", True)


def _gdn_stream(layer, h: mx.array, mixed: mx.array):
    """The ``stream_dtype`` of a GDN call on ``mixed``, the row
    ``layer.hc_attn`` made of ``h``."""
    return h.dtype if layer.hc_attn.narrowed(h, mixed) else None


class GatedDeltaNet(nn.Module):
    """qwen3.5 gated DeltaNet with a sigmoid output gate and the GGUF tiled
    K->V head pairing applied explicitly. Attribute and cache layout match
    mlx-lm's ``GatedDeltaNet`` so the fused S=1 decode kernel body in
    ``gdn_patches`` (conv -> silu -> q/k norm -> scan -> gated norm in one
    launch) runs unchanged; ``gdn_gate_sigmoid`` selects its gate."""

    gdn_gate_sigmoid = True
    # The fused kernels pair V head hv with K head hv % Hk.
    gdn_kv_tiled = True

    def __init__(self, args: ModelArgs):
        super().__init__()
        self._fused_decode = False
        self._fused_verify = False
        self._verify_v2 = False
        self.hidden_size = args.hidden_size
        self.num_v_heads = args.linear_num_value_heads
        self.num_k_heads = args.linear_num_key_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.eps = args.rms_norm_eps

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
            bias=False,
        )
        self.dt_bias = mx.ones((self.num_v_heads,))
        self.A_log = mx.zeros((self.num_v_heads,))
        self.norm = RMSNormGatedSigmoid(self.head_v_dim, eps=self.eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def _fused_decode_ok(self, B, S, mask, cache) -> bool:
        if not (self._fused_decode and S == 1 and cache is not None):
            return False
        slotted = (
            cache.slotted_gdn() if hasattr(cache, "slotted_gdn") else None
        )
        if slotted is not None:
            if cache.batch_size != B:
                return False
        elif cache[1] is None or cache[1].shape[0] != B:
            return False
        import gmlx.upstream.gdn_patches as _gp

        if (mask is not None and isinstance(mask, mx.array)
                and not _gp._mask_excludes_nothing(mask, cache)):
            return False
        return (
            _gp._gdn_fused_decode_kernel is not None and _gp.gpu_active()
            and self.head_v_dim % _gp.gdn_sg(B) == 0
            and self.head_k_dim % 32 == 0
        )

    def _fused_verify_ok(self, B, mask, cache) -> bool:
        if not (self._fused_verify and cache is not None):
            return False
        if mask is not None and not (
            isinstance(mask, mx.array) and mask.ndim == 2 and mask.shape[0] == B
        ):
            return False
        import gmlx.upstream.gdn_patches as _gp

        return (
            _gp._gdn_fused_verify_kernel is not None and _gp.gpu_active()
            and self.head_v_dim % _gp.gdn_sg(B) == 0
            and _gp.verify_dims_fit(self.head_k_dim, self.head_v_dim)
        )

    def _staged_scan_on(self, S, mask) -> bool:
        """Whether a call of S rows may take the staged prefill scan."""
        from gmlx.models.qwen4_exp import gdn_scan
        return not (self.training or mask is not None or S < 2
                    or not gdn_scan.enabled()
                    or mx.default_device() != mx.gpu)

    def _prefill_fused(self, qkv, conv_state, mask, cache, gdn_sink) -> bool:
        """Whether the prefill kernels of ``gdn_prep`` take this call: one
        unmasked sequence outside a verify forward, with the same bits as
        the op chain."""
        if (self.training or mask is not None or gdn_sink is not None
                or getattr(cache, "lengths", None) is not None
                or mx.default_device() != mx.gpu):
            return False
        from gmlx.models.qwen4_exp import gdn_prep
        return gdn_prep.enabled() and gdn_prep.prepare_supported(
            conv_state, qkv, self.conv1d.weight, self.head_k_dim)

    def _staged_scan(self, q, k, v, a, b, state, mask, ba=None, z=None):
        """The staged prefill scan on untiled q and k, or None when it does
        not take this call (the stock scan then). ``ba`` is the joined
        b | a product, from which the scan computes its gates itself. When
        ``z`` is given and the chunked NAX kernel supports fused output gating,
        returns ``(out, state, True)`` so the caller skips ``gdn_prep.gate``."""
        from gmlx.models.qwen4_exp import gdn_scan
        if not self._staged_scan_on(q.shape[1], mask):
            return None
        # The decay has the shape of a: one scalar gate a value head.
        if not gdn_scan.supported(q, v, a, state):
            return None
        if state is None:
            state = mx.zeros((1, self.num_v_heads, self.head_v_dim,
                              self.head_k_dim), dtype=mx.float32)
        if (ba is not None and gdn_scan.gates_enabled()
                and gdn_scan.gates_supported(q, v, ba, self.A_log,
                                             self.dt_bias)):
            if z is not None:
                res = gdn_scan.scan_staged_gates_out(
                    q, k, v, ba, self.A_log, self.dt_bias, state,
                    z, self.norm.weight, self.norm.eps,
                    tiled=self.gdn_kv_tiled)
                if res is not None:
                    return res[0], res[1], True
            return gdn_scan.scan_staged_gates(q, k, v, ba, self.A_log,
                                              self.dt_bias, state,
                                              tiled=self.gdn_kv_tiled)
        from gmlx._vendor.mlx_lm.models.gated_delta import compute_g
        g = compute_g(self.A_log, a, self.dt_bias)
        return gdn_scan.scan_staged(q, k, v, g, mx.sigmoid(b), state,
                                    tiled=self.gdn_kv_tiled)

    def _ba(self, inputs):
        """b and a, and their joined product when one runs (None else): the
        decode path's b | a concatenation, float or k-quant, while b and a
        are still the modules it was cut from. Training calls them apart."""
        import gmlx.upstream.gdn_patches as _gp
        hv = self.num_v_heads
        if not self.training:
            cat = _gp._live_cat(self, "_gdn_ba_weight", ("in_proj_b", "in_proj_a"))
            if cat is not None:
                ba = inputs @ cat.T
                return ba[..., :hv], ba[..., hv:], ba
            if (kcat := _gp._gdn_ba_kq(self)) is not None:
                ba = kcat(inputs)
                return ba[..., :hv], ba[..., hv:], ba
        return self.in_proj_b(inputs), self.in_proj_a(inputs), None

    def __call__(self, inputs: mx.array, mask: Optional[mx.array] = None,
                 cache=None, gdn_sink=None, stream_dtype=None,
                 x16=None) -> mx.array:
        """``gdn_sink`` (a list) marks the MTP verify forward: every call
        appends the record ``rollback_verify_sink`` needs to rewind this
        layer's cache to a shorter accepted prefix. ``stream_dtype``: the
        residual streams' dtype where the mixer narrowed ``inputs`` from
        it (``_gdn_stream``); the op chain keeps its conv state in it, as
        it did on the row before the narrowing. ``x16``: a float32
        ``inputs`` cast to 16 bits, for the decode step's k-quant rows."""
        B, S, _ = inputs.shape
        if self._fused_decode_ok(B, S, mask, cache):
            import gmlx.upstream.gdn_patches as _gp

            return _gp._gdn_fused_decode_body(self, inputs, cache, x16=x16)
        pre = (cache[0], cache[1]) if cache is not None else (None, None)
        if gdn_sink is not None and S > 1 and self._fused_verify_ok(B, mask, cache):
            import gmlx.upstream.gdn_patches as _gp

            rec: list = []
            out = _gp._gdn_fused_verify_body(self, inputs, mask, cache, rec,
                                             v2=self._verify_v2,
                                             stream_dtype=stream_dtype)
            entry = {
                "kind": "gdn", "layer": self, "cache": cache, "pre": pre,
                "inputs": inputs, "mask": mask, "conv_input": rec[-1][9],
                "inter": rec[-1][11], "K": self.conv_kernel_size,
            }
            if isinstance(rec[-1][11], _gp.GdnRecords):
                # The one-kernel form: the rollback replays records.
                entry.update(conv_input=None, inter=None,
                             conv=rec[-1][9], records=rec[-1][11])
            gdn_sink.append(entry)
            return out
        from gmlx.upstream.gdn_patches import _qkvz_prefill, kquant_multi_or

        qz = _qkvz_prefill(self, inputs)
        if qz is None:
            qz = kquant_multi_or(
                (self.in_proj_qkv, self.in_proj_z), inputs,
                lambda left: [lin(inputs) for lin in left], prefill=True,
                small_rows=(1, 16))
        qkv, z = qz if qz is not None else (self.in_proj_qkv(inputs),
                                            self.in_proj_z(inputs))
        z = z.reshape(B, S, self.num_v_heads, self.head_v_dim)
        b, a, ba = self._ba(inputs)

        n_keep = self.conv_kernel_size - 1
        conv_state = None
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
            if conv_state.shape[0] != B:
                conv_state = None
        state_dtype = stream_dtype or inputs.dtype
        if conv_state is None:
            conv_state = mx.zeros((B, n_keep, self.conv_dim), dtype=state_dtype)
        conv_state = _conv_state_in(conv_state, state_dtype)

        if mask is not None:
            if mask.shape[0] != B:
                mask = None
            else:
                qkv = mx.where(mask[..., None], qkv, 0)
        inv_scale = self.head_k_dim ** -0.5
        state = cache[1] if cache is not None else None
        if state is not None and state.shape[0] != B:
            state = None
        fused = self._prefill_fused(qkv, conv_state, mask, cache, gdn_sink)
        if fused:
            # The prepare kernel: no concat, and q and k leave it tiled
            # when the stock scan runs.
            from gmlx.models.qwen4_exp import gdn_prep
            scan = self._staged_scan_on(S, mask)
            q, k, v = gdn_prep.prepare(
                conv_state, qkv, self.conv1d.weight, self.num_k_heads,
                self.eps, inv_scale ** 2, inv_scale,
                tile=1 if scan else self.num_v_heads // self.num_k_heads)
            v = v.reshape(B, S, self.num_v_heads, self.head_v_dim)
            if cache is not None:
                cache[0] = mx.contiguous(qkv[:, -n_keep:, :])
            staged = (self._staged_scan(q, k, v, a, b, state, mask, ba, z=z)
                      if scan else None)
            return self._scan_and_gate(q, k, v, z, a, b, state, mask, cache,
                                       staged, fused=True)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            lengths = getattr(cache, "lengths", None)
            if lengths is not None:
                ends = mx.clip(lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        if gdn_sink is not None:
            gdn_sink.append({
                "kind": "gdn", "layer": self, "cache": cache, "pre": pre,
                "inputs": inputs, "mask": mask, "conv_input": conv_input,
                "inter": None, "K": self.conv_kernel_size,
                "stream_dtype": stream_dtype,
            })
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1),
                (self.num_k_heads, self.num_k_heads, self.num_v_heads),
                (self.head_k_dim, self.head_k_dim, self.head_v_dim),
            )
        ]
        q = (inv_scale ** 2) * mx.fast.rms_norm(q, None, self.eps)
        k = inv_scale * mx.fast.rms_norm(k, None, self.eps)
        staged = self._staged_scan(q, k, v, a, b, state, mask, ba)
        return self._scan_and_gate(q, k, v, z, a, b, state, mask, cache,
                                   staged, fused=False)

    def _scan_and_gate(self, q, k, v, z, a, b, state, mask, cache, staged,
                       fused):
        """The scan on prepared q, k, v, the cache write and the gated
        output norm. ``fused`` marks a call the prefill kernels take."""
        B, S = v.shape[:2]
        if (staged is None and self.num_v_heads != self.num_k_heads
                and q.shape[2] != self.num_v_heads):
            # GGUF tiled V layout: V head hv pairs with K head hv % Hk.
            r = self.num_v_heads // self.num_k_heads
            q = mx.tile(q, [1, 1, r, 1])
            k = mx.tile(k, [1, 1, r, 1])

        out_gated = False
        if staged is not None:
            out, state = staged[0], staged[1]
            out_gated = len(staged) >= 3 and bool(staged[2])
        elif self.training and cache is None:
            out, state = training_gated_delta_update(
                q, k, v, a, b, self.A_log, self.dt_bias, state, mask
            )
        else:
            out, state = gated_delta_update(
                q, k, v, a, b, self.A_log, self.dt_bias, state, mask,
                use_kernel=not self.training,
            )
        if cache is not None:
            cache[1] = state
            if hasattr(cache, "advance"):
                cache.advance(S)
        if out_gated:
            return self.out_proj(out.reshape(B, S, -1))
        if fused:
            from gmlx.models.qwen4_exp import gdn_prep
            if gdn_prep.gate_supported(out, z, self.norm.weight):
                out = gdn_prep.gate(out, z, self.norm.weight, self.norm.eps)
                return self.out_proj(out.reshape(B, S, -1))
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


_KQ_TOPK_UNSET = object()


def _on_gpu() -> bool:
    """Whether the default device is the GPU. The kq ops and Metal kernels
    of this model run there only, so a resolver or probe asked elsewhere
    answers its fallback and keeps nothing: a first use off the GPU must
    not turn a kernel off for the process or the module."""
    return mx.default_device().type == mx.DeviceType.gpu

# The resolvers and probes whose answer on the GPU is kept, with the
# value of a fresh process: a call off the GPU after calls on it puts them
# back (_forget_gpu_choices).
_GPU_RESOLVED = ("_kq_hc_fns", "_kq_hc_mix_fn", "_kq_paged_fn", "_kq_bs_fn",
                 "_kq_rows_fn", "_kq_topk_fn", "_kq_score_fn")
_GPU_PROBED = ("_kq_hc_mix_tiled", "_kq_hc_epi_nax", "_kq_hc_mix_combines",
               "_kq_hc_mix_combines_half", "_kq_score_wide_ok",
               "_kq_hc_mix_narrows", "_hc_float_kerns_cache",
               "_kv_gather_kernel", "_kv_gather_sel_kernel",
               "_norm_rope_kernel", "_ple_hash_kernel")


def _gpu_choices_kept() -> bool:
    """Whether a resolver or probe keeps an answer made on the GPU. Every
    forward on the GPU leaves one: each layer asks the mixer's."""
    g = globals()
    return (bool(_kq_skinny_dtypes)
            or any(g[n] is not _KQ_TOPK_UNSET for n in _GPU_RESOLVED)
            or any(g[n] is not None for n in _GPU_PROBED))


def _forget_gpu_choices() -> None:
    """Put the kernel choices kept on the GPU back to a fresh process's,
    for a forward off the GPU after forwards on it (the default device
    moved to the CPU: ``stream: cpu`` loaded beside the model). Every
    resolver and probe then answers as on a first call off the GPU, which
    keeps nothing, and the next call on the GPU makes them again. The
    verify epoch moves on, so the fold plans, fold tables and recorded
    graphs of the GPU are made again too, and every mixer drops its codec
    kwargs."""
    g = globals()
    for name in _GPU_RESOLVED:
        g[name] = _KQ_TOPK_UNSET
    for name in _GPU_PROBED:
        g[name] = None
    _kq_skinny_dtypes.clear()
    for m in list(_MIXERS.values()):
        m.__dict__.pop("_hcmix_cache", None)
    invalidate_verify_compile()


_kq_topk_fn = _KQ_TOPK_UNSET
_kq_indexer_topk_fn = _KQ_TOPK_UNSET
_kq_batch_sparse_fns = _KQ_TOPK_UNSET
_kq_score_fn = _KQ_TOPK_UNSET
_kq_hc_fns = _KQ_TOPK_UNSET
_kq_hc_mix_fn = _KQ_TOPK_UNSET
_kq_paged_fn = _KQ_TOPK_UNSET
_kq_bs_fn = _KQ_TOPK_UNSET
_kq_rows_fn = _KQ_TOPK_UNSET


def _kq_hc():
    """kq fused low-rank hyper-connection (norm, front, epilogue) ops, or
    None (eager op chain). ``GMLX_Q4_HC_FUSED=0`` disables."""
    global _kq_hc_fns
    if _kq_hc_fns is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fns = None
        if env_bool("GMLX_Q4_HC_FUSED", True):
            try:
                import mlx_kquant as _kq
                norm = getattr(_kq, "hc_lowrank_norm", None)
                front = getattr(_kq, "hc_lowrank_front", None)
                epi = getattr(_kq, "hc_lowrank_epilogue", None)
                if (norm is not None and front is not None
                        and epi is not None
                        and mx.default_device().type == mx.DeviceType.gpu):
                    fns = (norm, front, epi)
            except ImportError:
                pass
        _kq_hc_fns = fns
    return _kq_hc_fns


def _kq_hc_mix():
    """kq one-op low-rank hyper-connection mixer (hc_lowrank_mix), or None
    on a kq build without it (the three ops then). ``GMLX_Q4_HC_MIX=0``
    disables."""
    global _kq_hc_mix_fn
    if _kq_hc_mix_fn is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if _kq_hc() is not None and env_bool("GMLX_Q4_HC_MIX", True):
            import mlx_kquant as _kq
            fn = getattr(_kq, "hc_lowrank_mix", None)
        _kq_hc_mix_fn = fn
    return _kq_hc_mix_fn


_kq_hc_mix_narrows = None
_kq_hc_mix_combines = None
_kq_hc_mix_combines_half = None
_kq_hc_mix_tiled = None
_kq_hc_epi_nax = None


def _kq_hc_mix_max_rows() -> int:
    """Row cap for kq.hc_lowrank_mix and its combine fold: 32 when kq's MMA
    epilogue tiles past 16 rows (faster than fold_prefill at T=32, while
    fold_prefill NAX wins from T=64), else 16."""
    global _kq_hc_mix_tiled
    if _kq_hc_mix_tiled is None:
        if not _on_gpu():
            return 16
        ok = False
        if _kq_hc_mix() is not None:
            import mlx_kquant as _kq
            ok = "rows <= 256" in (_kq.hc_lowrank_mix.__doc__ or "")
        _kq_hc_mix_tiled = ok
    return 32 if _kq_hc_mix_tiled else 16


def _kq_hc_epi_has_nax() -> bool:
    """True when kq.hc_lowrank_epilogue includes the NAX prefill kernel."""
    global _kq_hc_epi_nax
    if _kq_hc_epi_nax is None:
        if not _on_gpu():
            return False
        ok = False
        if _kq_hc() is not None:
            import mlx_kquant as _kq
            nax = getattr(_kq, "nax_available", None)
            ok = (callable(nax) and bool(nax())
                  and "NAX" in (_kq.hc_lowrank_epilogue.__doc__ or ""))
        _kq_hc_epi_nax = ok
    return _kq_hc_epi_nax


def _kq_hc_mix_can_combine() -> bool:
    """True when kq's hc_lowrank_mix accepts combine_out/combine_inj (and
    includes the half-float front_fn/epilogue_mma fast paths)."""
    global _kq_hc_mix_combines
    if _kq_hc_mix_combines is None:
        if not _on_gpu():
            return False
        ok = False
        if _kq_hc_mix() is not None:
            import mlx_kquant as _kq
            ok = "combine_out" in (_kq.hc_lowrank_mix.__doc__ or "")
        _kq_hc_mix_combines = ok
    return _kq_hc_mix_combines


def _kq_hc_mix_can_combine_half() -> bool:
    """True when kq's hc_lowrank_mix accepts combine_out/combine_inj on
    half-float streams."""
    global _kq_hc_mix_combines_half
    if _kq_hc_mix_combines_half is None:
        if not _on_gpu():
            return False
        ok = False
        if _kq_hc_mix_can_combine():
            import mlx_kquant as _kq
            ok = "half-float streams" in (_kq.hc_lowrank_mix.__doc__ or "")
        _kq_hc_mix_combines_half = ok
    return _kq_hc_mix_combines_half


def _kq_hc_mix_has_combine() -> bool:
    """True when kq's hc_lowrank_mix supports combine folding and HC fold
    is enabled (``GMLX_Q4_HC_FOLD=0`` disables)."""
    if not _kq_hc_mix_can_combine():
        return False
    from gmlx.envflags import env_bool
    return env_bool("GMLX_Q4_HC_FOLD", True)


def _hc_mix_narrow() -> bool:
    """True when a one-op mixer may write the mixed row of float32 streams
    in bfloat16 (hc_lowrank_mix ``mixed_dtype``). It does where the readers
    of the row cast a float32 one to bfloat16 first
    (``_mixed_row_readers_cast``): their operands do not change. The
    indexer's are let through, so past the sparse boundary a few selected
    blocks differ.
    ``GMLX_Q4_HC_MIX_NARROW=0`` keeps the float32 row. Records hold the
    mixer they traced: a flip in a live process needs
    ``invalidate_verify_compile()``."""
    global _kq_hc_mix_narrows
    if _kq_hc_mix_narrows is None:
        if not _on_gpu():
            return False
        ok = False
        if _kq_hc_mix() is not None:
            import mlx_kquant as _kq
            ok = "mixed_dtype" in (_kq.hc_lowrank_mix.__doc__ or "")
        _kq_hc_mix_narrows = ok
    if not _kq_hc_mix_narrows:
        return False
    from gmlx.envflags import env_bool
    return env_bool("GMLX_Q4_HC_MIX_NARROW", True)


def _mixed_row_readers_cast(layer, which: str) -> bool:
    """Whether the readers of a layer's mixed row (``which``: "attn" or
    "ffn") compute a float32 row as bfloat16: a quantized projection (kq
    quantized_matmul promotes its input), the fused MoE block (it casts
    at its entry, and its other forms then read the same row) or a plain
    block on bfloat16 expert stacks (it casts at its entry). A float
    projection reads the row as it is: a GDN's float gate heads, a LoRA
    wrapper. The indexer's float projections are let through: its scorer
    reads 16-bit queries and block keys either way, so a bfloat16 row only
    moves selections near the cut, past the sparse boundary. A GDN's op
    chain keeps its conv state in the stream dtype (``_gdn_stream``)."""
    from gmlx.load.planar_int8 import KQuantInt8Linear
    from gmlx.upstream.gdn_patches import _kquant_linear_cls

    if layer.__dict__.get("_rows_narrow", False):
        return True
    wire = _kquant_linear_cls()

    def cast(*mods) -> bool:
        return all(type(m) in (wire, KQuantInt8Linear) for m in mods)

    if which == "ffn":
        act = getattr(layer.mlp, "kq_f32_act", None)
        return act is not None and act == mx.bfloat16
    if layer.is_linear:
        g = layer.linear_attn
        return cast(g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a)
    a = layer.self_attn
    return cast(a.q_proj, a.k_proj, a.v_proj)


# A float weight's codec name for hc_lowrank_mix.
_HC_FLOAT_CODECS = {mx.float32: "f32", mx.float16: "f16", mx.bfloat16: "bf16"}
_HC_FLOAT_CODEC_NAMES = frozenset(_HC_FLOAT_CODECS.values())


_HC_Q8_MIX = frozenset(("q8_0", "f32"))


def _kq_hc_mix_codecs() -> frozenset:
    """The weight codecs the kq mixer reads: its list on a kq build that
    has one, q8_0 and f32 (_HC_Q8_MIX) on a build whose mixer reads only
    those, and none without the mixer."""
    if _kq_hc_mix() is None:
        return frozenset()
    import mlx_kquant as _kq
    fn = getattr(_kq, "hc_lowrank_mix_codecs", None)
    return frozenset(fn()) if fn is not None else _HC_Q8_MIX


def _hc_block(codec: str) -> int:
    """Values in one block of a mixer weight codec (16 for a float)."""
    if codec in _HC_FLOAT_CODEC_NAMES:
        return 16
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY
    return CODEC_GEOMETRY[codec][3]


def _kq_paged():
    """kq page-gather decode sdpa with 4-row pages at head_dim 256, or
    None (gathered-KV eager path). ``GMLX_Q4_QSA_PAGED_SDPA=0`` disables.
    Requires a kq build whose sdpa_decode_gqa_paged accepts tile_c=4
    (probed once with a dry call)."""
    global _kq_paged_fn
    if _kq_paged_fn is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if env_bool("GMLX_Q4_QSA_PAGED_SDPA", True):
            try:
                import mlx_kquant as _kq
                cand = getattr(_kq, "sdpa_decode_gqa_paged", None)
                if cand is not None and mx.default_device().type == mx.DeviceType.gpu:
                    try:
                        cand(mx.zeros((1, 2, 1, 256), dtype=mx.bfloat16),
                             mx.zeros((1, 1, 8, 256), dtype=mx.bfloat16),
                             mx.zeros((1, 1, 8, 256), dtype=mx.bfloat16),
                             1.0, mx.zeros((1, 1, 2), dtype=mx.int32),
                             tile_c=4)
                        fn = cand
                    except (TypeError, ValueError):
                        fn = None  # older kq: fixed 16-row pages
            except ImportError:
                pass
        _kq_paged_fn = fn
    return _kq_paged_fn


def _kq_bs_prefill():
    """kq block-sparse FA prefill over QSA-selected 4-row pages, or None
    (dense-masked stock FA). ``GMLX_Q4_QSA_BS_PREFILL=0`` disables."""
    global _kq_bs_fn
    if _kq_bs_fn is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if env_bool("GMLX_Q4_QSA_BS_PREFILL", True):
            try:
                import mlx_kquant as _kq
                if mx.default_device().type == mx.DeviceType.gpu:
                    fn = getattr(_kq, "sdpa_prefill_block_sparse", None)
            except ImportError:
                pass
        _kq_bs_fn = fn
    return _kq_bs_fn


# page sizes kq.sdpa_paged_rows walks, by head dim
_KQ_ROWS_PAGES = {64: (32,), 128: (32,), 256: (4, 16), 512: (8,)}


def _kq_paged_rows():
    """kq paged sdpa over a block of queries, each with its own page list,
    K and V read in place from the cache base and its tail, or None (the
    gathered path). ``GMLX_Q4_QSA_ROWS_SDPA=0`` disables."""
    global _kq_rows_fn
    if _kq_rows_fn is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if env_bool("GMLX_Q4_QSA_ROWS_SDPA", True):
            try:
                import mlx_kquant as _kq
                if mx.default_device().type == mx.DeviceType.gpu:
                    fn = getattr(_kq, "sdpa_paged_rows", None)
            except ImportError:
                pass
        _kq_rows_fn = fn
    return _kq_rows_fn


_kq_nax_ok = None
_kq_rows_bmask_ok = None


def _kq_rows_has_bmask() -> bool:
    """True when the loaded mlx-kquant metallib includes the 1-pass NAX
    block-mask prefill kernel (``kq_sdpa_qsa_bmask_nax_bfloat16_t_256``)."""
    global _kq_rows_bmask_ok
    if mx.default_device() != mx.gpu:
        return False
    if _kq_rows_bmask_ok is None:
        ok = False
        try:
            import mlx_kquant as _kq
            if (hasattr(_kq, "nax_available") and _kq.nax_available()
                    and hasattr(_kq, "metallib_kernels")):
                ok = "kq_sdpa_qsa_bmask_nax_bfloat16_t_256" in _kq.metallib_kernels()
        except Exception:
            ok = False
        _kq_rows_bmask_ok = ok
    return _kq_rows_bmask_ok


def _qsa_rows_decode() -> bool:
    """True when a one-row call past the sparse boundary reads K and V in
    place through the kq paged-rows kernel. ``GMLX_Q4_QSA_ROWS_DECODE=0``
    keeps the paged decode kernel, over a gather of the selected rows when
    the cache has rows in its tail."""
    from gmlx.envflags import env_bool
    return env_bool("GMLX_Q4_QSA_ROWS_DECODE", True)


def _qsa_split_rows() -> bool:
    from gmlx.envflags import env_bool
    return env_bool("GMLX_Q4_QSA_SPLIT_ROWS", True)


def _attn_q16() -> bool:
    """``GMLX_Q4_ATTN_Q16=1``: a decode or verify query of float32 streams
    is rounded to the cache's 16-bit dtype before attention."""
    from gmlx.envflags import env_bool
    return env_bool("GMLX_Q4_ATTN_Q16", False)


def _kq_rows_prefill() -> bool:
    """True when a prefill chunk past the sparse boundary takes the kq
    paged-rows kernel, each query walking its own pages, instead of the
    block-sparse prefill kernel and its window unions: on a GPU with
    tensor-op units, where its tensor-op form is the faster of the two.
    ``GMLX_Q4_QSA_ROWS_PREFILL=0`` keeps the block-sparse kernel."""
    global _kq_nax_ok
    from gmlx.envflags import env_bool
    if not env_bool("GMLX_Q4_QSA_ROWS_PREFILL", True):
        return False
    if _kq_nax_ok is None:
        try:
            import mlx_kquant as _kq
            fn = getattr(_kq, "nax_available", None)
            _kq_nax_ok = bool(fn()) if fn is not None else False
        except ImportError:
            _kq_nax_ok = False
    return _kq_nax_ok


_kq_score_w: dict = {}


def _kq_score_weights(B: int, L: int, n_heads: int, head_dim: int, dtype):
    """Head weights of the fused scorer, ``[B, L, H]`` of
    ``1 / sqrt(head_dim)``. Cached for decode/verify widths (L <= 8) to
    avoid one fill dispatch per indexer layer; prefill widths allocate
    fresh so arbitrary prompt lengths do not accumulate."""
    if L > 8:
        return mx.full((B, L, n_heads), 1.0 / math.sqrt(head_dim), dtype=dtype)
    key = (B, L, n_heads, head_dim, dtype)
    w = _kq_score_w.get(key)
    if w is None:
        w = mx.full((B, L, n_heads), 1.0 / math.sqrt(head_dim), dtype=dtype)
        _kq_score_w[key] = w
    return w


_kq_score_wide_ok = None


def _kq_score_wide() -> bool:
    """True when the kq fused scorer takes 5 to 8 query rows and a block
    key tail in one call. Probed once with a call that builds no work."""
    global _kq_score_wide_ok
    if _kq_score_wide_ok is None:
        if not _on_gpu():
            return False
        ok = False
        try:
            import mlx_kquant as _kq
            fn = getattr(_kq, "dsa_indexer_score_decode", None)
            if fn is not None:
                k = mx.zeros((1, 8, 128), dtype=mx.bfloat16)
                fn(mx.zeros((1, 4, 8, 128), dtype=mx.bfloat16), k,
                   mx.zeros((1, 8, 4), dtype=mx.bfloat16), 40, 4,
                   keys_tail=k)
                ok = True
        except (ImportError, TypeError, ValueError):
            ok = False
        _kq_score_wide_ok = ok
    return _kq_score_wide_ok


def _kq_topk():
    """kq radix top-k for the QSA block selection, or None (stock
    argpartition). ``GMLX_Q4_QSA_KQ_TOPK=0`` disables."""
    global _kq_topk_fn
    if _kq_topk_fn is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if env_bool("GMLX_Q4_QSA_KQ_TOPK", True):
            try:
                import mlx_kquant as _kq
                if mx.default_device().type == mx.DeviceType.gpu:
                    fn = getattr(_kq, "dsa_topk_indices", None)
            except ImportError:
                pass
        _kq_topk_fn = fn
    return _kq_topk_fn


def _kq_indexer_topk():
    """kq streaming slab-wise indexer scorer and online top-k
    (dsa_indexer_topk), or None on CPU or older kq builds.
    ``GMLX_Q4_QSA_KQ_INDEXER_TOPK=0`` disables."""
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    global _kq_indexer_topk_fn
    if _kq_indexer_topk_fn is _KQ_TOPK_UNSET:
        from gmlx.envflags import env_bool
        fn = None
        if env_bool("GMLX_Q4_QSA_KQ_INDEXER_TOPK", True):
            try:
                import mlx_kquant as _kq
                fn = getattr(_kq, "dsa_indexer_topk", None)
            except ImportError:
                pass
        _kq_indexer_topk_fn = fn
    return _kq_indexer_topk_fn


def _kq_batch_sparse():
    """kq concurrent batched sparse QSA ops (kv_append_batch,
    qsa_batch_sparse_select, qsa_batch_sparse_attend), or None on CPU or
    older kq builds. ``GMLX_Q4_QSA_BATCH_SPARSE=0`` disables."""
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    global _kq_batch_sparse_fns
    if _kq_batch_sparse_fns is _KQ_TOPK_UNSET:
        from gmlx.envflags import env_bool
        fns = None
        if env_bool("GMLX_Q4_QSA_BATCH_SPARSE", True):
            try:
                import mlx_kquant as _kq
                app = getattr(_kq, "kv_append_batch", None)
                sel = getattr(_kq, "qsa_batch_sparse_select", None)
                att = getattr(_kq, "qsa_batch_sparse_attend", None)
                if app is not None and sel is not None and att is not None:
                    fns = (app, sel, att)
            except ImportError:
                pass
        _kq_batch_sparse_fns = fns
    return _kq_batch_sparse_fns


def _kq_score():
    """kq fused decode-width indexer score (4-head band), or None.
    ``GMLX_Q4_QSA_KQ_SCORE=0`` disables. Requires a kq build whose
    dsa_indexer_score_decode accepts 4 heads (probed once with a dry
    shape check on the host validator)."""
    global _kq_score_fn
    if _kq_score_fn is _KQ_TOPK_UNSET:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if env_bool("GMLX_Q4_QSA_KQ_SCORE", True):
            try:
                import mlx_kquant as _kq
                cand = getattr(_kq, "dsa_indexer_score_decode", None)
                if cand is not None and mx.default_device().type == mx.DeviceType.gpu:
                    try:
                        cand(mx.zeros((1, 4, 1, 128), dtype=mx.bfloat16),
                             mx.zeros((1, 8, 128), dtype=mx.bfloat16),
                             mx.zeros((1, 1, 4), dtype=mx.bfloat16), 0, 4)
                        fn = cand
                    except ValueError:
                        fn = None  # older kq: 64-head band only
            except ImportError:
                pass
        _kq_score_fn = fn
    return _kq_score_fn


_kq_skinny_dtypes: dict = {}


def _kq_skinny(xdt, wdt):
    """kq.skinny_matmul when it takes an ``xdt`` input against a ``wdt``
    weight (probed once per pair with a dry call), else None.
    ``GMLX_KQ_SKINNY=0`` disables."""
    key = (xdt, wdt)
    if key not in _kq_skinny_dtypes:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        fn = None
        if (env_bool("GMLX_KQ_SKINNY", True)
                and mx.default_device().type == mx.DeviceType.gpu):
            try:
                import mlx_kquant as _kq
                cand = getattr(_kq, "skinny_matmul", None)
                if cand is not None:
                    cand(mx.zeros((1, 8), xdt), mx.zeros((8, 8), wdt))
                    fn = cand
            except (ImportError, ValueError):
                fn = None
        _kq_skinny_dtypes[key] = fn
    return _kq_skinny_dtypes[key]


def _indexer_proj(lin, x: mx.array) -> mx.array:
    """``lin(x)`` for an indexer projection. Up to 16 tokens take
    kq.skinny_matmul: MLX's float32 GEMM leaves its GEMV path at 2 rows
    and runs these weights several times under their bytes at verify
    widths. The kernel computes a row as its one-row call does, so a
    row's block selection does not depend on the verify width. The
    indexer only feeds the selection, under stop_gradient, so the kernel
    needs no vjp."""
    if (type(lin) is nn.Linear and "bias" not in lin
            and "_gmlx_site_name" not in lin.__dict__
            and x.ndim >= 2 and x.shape[-2] <= 16 and x.shape[-1] % 4 == 0
            and (fn := _kq_skinny(x.dtype, lin.weight.dtype)) is not None):
        return fn(x, lin.weight)
    return lin(x)


def _indexer_proj_rows(lin, x: mx.array):
    """``_indexer_proj`` of every row of a ``[B, 1, K]`` decode input in one
    kq.skinny_matmul call, ``[B, 1, N]``, or None where the kernel does
    not apply. The kernel computes each row as its one-row call does."""
    B, L, K = x.shape
    if (L != 1 or B > 16 or type(lin) is not nn.Linear or "bias" in lin
            or "_gmlx_site_name" in lin.__dict__
            or K % 4 or (fn := _kq_skinny(x.dtype, lin.weight.dtype)) is None):
        return None
    return fn(x.reshape(1, B, K), lin.weight).reshape(B, 1, -1)


_kq_score_geom: dict = {}


def _kq_score_fits(n_heads: int, head_dim: int) -> bool:
    """Whether the fused scorer takes an indexer of this many heads of this
    dim. Its host validator decides, once per shape."""
    fn = _kq_score()
    if fn is None:
        return False
    ok = _kq_score_geom.get((n_heads, head_dim))
    if ok is None:
        try:
            fn(mx.zeros((1, n_heads, 1, head_dim), dtype=mx.bfloat16),
               mx.zeros((1, 8, head_dim), dtype=mx.bfloat16),
               mx.zeros((1, 1, n_heads), dtype=mx.bfloat16), 0, 4)
            ok = True
        except ValueError:
            ok = False
        _kq_score_geom[(n_heads, head_dim)] = ok
    return ok


# mrope (vision positions). Text-only calls pass positions=None and take the
# scalar-offset mx.fast.rope path; the two agree exactly when the three
# position streams are equal (interleaved sections tile the same frequency
# ladder). The VLM wrapper passes [3, B, L] t/h/w position ids.


def _mrope_selector(sections: List[int], half: int) -> mx.array:
    """``[half]`` stream index per frequency: freq ``j`` reads stream
    ``j % 3`` while ``j < sections[j % 3] * 3`` (HF interleaved layout)."""
    sel = []
    for j in range(half):
        src = j % 3
        assert j < sections[src] * 3, (j, sections)
        sel.append(src)
    return mx.array(sel, dtype=mx.int32)


def _mrope_cos_sin(positions: mx.array, rotary_dims: int, base: float,
                   selector: mx.array, rope=None):
    """``positions [3, B, L]`` -> ``(cos, sin)`` each ``[B, L, rotary_dims]``
    in the non-traditional (rotate-half) layout. ``rope`` (a ``_RopeTable``)
    replaces the plain table and scales cos and sin by its magnitude."""
    half = rotary_dims // 2
    if rope is not None and rope.inv is not None:
        inv = rope.inv
    else:
        inv = mx.power(base, -mx.arange(0, half, dtype=mx.float32) / half)
    freqs = positions.astype(mx.float32)[..., None] * inv  # [3, B, L, half]
    _, B, L, _ = freqs.shape
    idx = mx.broadcast_to(selector[None, None, None, :], (1, B, L, half))
    freqs = mx.take_along_axis(freqs, idx.astype(mx.uint32), axis=0)[0]
    emb = mx.concatenate([freqs, freqs], axis=-1)
    if rope is not None and rope.mscale != 1.0:
        return mx.cos(emb) * rope.mscale, mx.sin(emb) * rope.mscale
    return mx.cos(emb), mx.sin(emb)


class _RopeTable:
    """The scaled rope of one site (gmlx.load.rope_scaling): the
    ``mx.fast.rope`` table, its reciprocal for the cos/sin path, and the
    magnitude llama.cpp multiplies cos and sin by (ggml rope_yarn)."""

    def __init__(self, raw: dict, rotary_dims: int, base: float):
        from gmlx.load import rope_scaling as rs

        scaling = rs.RopeScaling(**raw)
        if scaling.freq_base_override and scaling.freq_base is not None:
            base = scaling.freq_base
        self.dims = rotary_dims
        self.freqs = rs.freqs(rotary_dims, base, scaling)
        self.inv = mx.array(rs.inv_freq(rotary_dims, base, scaling))
        self.mscale = scaling.mscale

    def __call__(self, x, offset, scale=1.0):
        if self.mscale != 1.0:
            d = self.dims
            x = mx.concatenate([x[..., :d] * self.mscale, x[..., d:]], axis=-1)
        return mx.fast.rope(x, self.dims, traditional=False, base=None,
                            scale=scale, offset=offset, freqs=self.freqs)


def _rope_table(args, rotary_dims: int) -> "_RopeTable | None":
    raw = getattr(args, "gmlx_rope_scaling", None)
    return _RopeTable(raw, rotary_dims, args.rope_theta) if raw else None


def _apply_rope_cos_sin(x: mx.array, cos: mx.array, sin: mx.array,
                        rotary_dims: int) -> mx.array:
    """Rotate the first ``rotary_dims`` of ``x [B, H, L, D]`` with
    ``cos/sin [B, L, rotary_dims]`` (rotate-half pairing)."""
    half = rotary_dims // 2
    xr, xp = x[..., :rotary_dims], x[..., rotary_dims:]
    rot = mx.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    c, sn = cos[:, None].astype(x.dtype), sin[:, None].astype(x.dtype)
    return mx.concatenate([xr * c + rot * sn, xp], axis=-1)


# GMLX_DECODE_LAYER_PROFILE=1: eval after each decode-layer part (ple, hc,
# attn, gdn, ffn) and print each part's wall per token at exit. Attribution
# only: the syncs slow the run and stop one step overlapping the next, so a
# cost that needs that overlap does not show. Level 2 also evals inside
# attention: a.proj (q, k, v), a.cache (append), a.blocks (pooled index
# keys), a.score, a.topk, a.core (gather and attention), a.out.
# GMLX_LAYER_PROFILE_PREFILL=1 also marks steps wider than one token.
_LAYER_PROFILE_LEVEL = int(os.environ.get("GMLX_DECODE_LAYER_PROFILE", "0") or 0)
_LAYER_PROFILE = _LAYER_PROFILE_LEVEL >= 1
_SUB_PROFILE = _LAYER_PROFILE_LEVEL >= 2
_PROFILE_WIDE = os.environ.get("GMLX_LAYER_PROFILE_PREFILL", "0") == "1"
_PROF: dict = {}
_PROF_CALLS = [0]
_PROF_LOG: list = []


def _prof_on(width: int) -> bool:
    return _LAYER_PROFILE and (width == 1 or _PROFILE_WIDE)


def _subprof_on(width: int) -> bool:
    return _SUB_PROFILE and (width == 1 or _PROFILE_WIDE)


def _prof_mark(key: str, li: int, arr, t0: float) -> float:
    import time

    mx.eval(arr)
    t1 = time.perf_counter()
    _PROF[(key, li)] = _PROF.get((key, li), 0.0) + (t1 - t0)
    if _SUB_PROFILE:
        w1 = time.time()
        _PROF_LOG.append((key, li, w1 - (t1 - t0), w1))
    return t1


def _prof_reset() -> None:
    _PROF.clear()
    _PROF_LOG.clear()
    _PROF_CALLS[0] = 0


def _prof_summary() -> dict:
    """Per-token milliseconds by part, and by layer for each part."""
    n = _PROF_CALLS[0]
    if not n:
        return {}
    parts: dict = {}
    layers: dict = {}
    for (k, li), v in _PROF.items():
        parts[k] = parts.get(k, 0.0) + 1e3 * v / n
        layers.setdefault(k, {})[li] = 1e3 * v / n
    return {"tokens": n, "parts": parts, "layers": layers}


def _prof_dump() -> None:
    s = _prof_summary()
    if not s:
        return
    parts = s["parts"]
    top = [k for k in ("ple", "hc", "attn", "gdn", "ffn", "head") if k in parts]
    print(
        "[layerprof] per token ms: "
        + " | ".join(f"{k} {parts[k]:.1f}" for k in top)
        + f" | total {sum(parts[k] for k in top):.1f} over {s['tokens']} tokens",
        flush=True,
    )
    for k in ("attn", "gdn", "ffn"):
        rows = sorted(s["layers"].get(k, {}).items())
        if rows:
            print(
                f"[layerprof] {k} by layer ms/token: "
                + " ".join(f"{li}:{v:.2f}" for li, v in rows),
                flush=True,
            )
    subs = sorted(k for k in parts if "." in k)
    if subs:
        print(
            "[layerprof] sub per token ms: "
            + " | ".join(f"{k} {parts[k]:.1f}" for k in subs),
            flush=True,
        )
        for k in subs:
            rows = sorted(s["layers"][k].items())
            print(
                f"[layerprof] {k} by layer ms/token: "
                + " ".join(f"{li}:{v:.2f}" for li, v in rows),
                flush=True,
            )
    path = os.environ.get("GMLX_DECODE_LAYER_PROFILE_LOG")
    if path and _PROF_LOG:
        with open(path, "w") as f:
            for key, li, w0, w1 in _PROF_LOG:
                f.write(f"{key} {li} {w0:.6f} {w1:.6f}\n")


if _LAYER_PROFILE:
    import atexit

    atexit.register(_prof_dump)


# QSA: cache, indexer, attention


def _kv_tail_rows() -> int:
    """Rows in the decode tail of a QSAKVCache (``GMLX_Q4_KV_TAIL``); 0
    appends every step to the one buffer."""
    from gmlx.envflags import env_int
    return max(0, env_int("GMLX_Q4_KV_TAIL", 1024))


def _make_kv_gather_kernel():
    """One-dispatch K and V row gather over two segments: row ``r`` reads
    the base when ``r < meta[0]``, else tail row ``r - meta[0]``. Copies
    only. rows is [B, n] int32; outputs are [B, H, n, D], D a multiple
    of 16."""
    source = """
        const uint gid = thread_position_in_grid.x;
        const int H = kb_shape[1];
        const int D = kb_shape[3];
        const int n = rows_shape[1];
        const int DC = D / 16;
        const int c = gid % DC;
        const int i = (gid / DC) % n;
        const int bh = gid / (uint)(DC * n);
        const int row = rows[(bh / H) * n + i];
        const int bl = meta[0];
        const size_t o = ((size_t)bh * n + i) * D + c * 16;
        if (row < bl) {
            const size_t s = ((size_t)bh * kb_shape[2] + row) * D + c * 16;
            for (int j = 0; j < 16; j++) {
                ko[o + j] = kb[s + j];
                vo[o + j] = vb[s + j];
            }
        } else {
            const size_t s =
                ((size_t)bh * kt_shape[2] + (row - bl)) * D + c * 16;
            for (int j = 0; j < 16; j++) {
                ko[o + j] = kt[s + j];
                vo[o + j] = vt[s + j];
            }
        }
    """
    return mx.fast.metal_kernel(
        name="q4_kv_gather",
        input_names=["kb", "kt", "vb", "vt", "rows", "meta"],
        output_names=["ko", "vo"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_kv_gather_sel_kernel():
    """``_make_kv_gather_kernel`` with the rows made in the kernel from
    the block selection: query ``l``'s rows are the ``R`` members of each
    of its ``K`` blocks in ``sel`` [B, L, K], then its tail rows
    ``tail[l]`` [L, R]. Outputs are [B, H, L * (K + 1) * R, D]."""
    source = """
        const uint gid = thread_position_in_grid.x;
        const int H = kb_shape[1];
        const int D = kb_shape[3];
        const int L = tail_shape[0];
        const int R = tail_shape[1];
        const int K = sel_shape[2];
        const int KR = K * R;
        const int W = KR + R;
        const int n = L * W;
        const int DC = D / 16;
        const int c = gid % DC;
        const int i = (gid / DC) % n;
        const int bh = gid / (uint)(DC * n);
        const int l = i / W;
        const int j = i % W;
        const int row = j < KR
            ? (int)sel[((size_t)(bh / H) * L + l) * K + j / R] * R + j % R
            : tail[l * R + j - KR];
        const int bl = meta[0];
        const size_t o = ((size_t)bh * n + i) * D + c * 16;
        if (row < bl) {
            const size_t s = ((size_t)bh * kb_shape[2] + row) * D + c * 16;
            for (int t = 0; t < 16; t++) {
                ko[o + t] = kb[s + t];
                vo[o + t] = vb[s + t];
            }
        } else {
            const size_t s =
                ((size_t)bh * kt_shape[2] + (row - bl)) * D + c * 16;
            for (int t = 0; t < 16; t++) {
                ko[o + t] = kt[s + t];
                vo[o + t] = vt[s + t];
            }
        }
    """
    return mx.fast.metal_kernel(
        name="q4_kv_gather_sel",
        input_names=["kb", "kt", "vb", "vt", "sel", "tail", "meta"],
        output_names=["ko", "vo"],
        source=source,
        ensure_row_contiguous=True,
    )


_kv_gather_kernel = None
_kv_gather_sel_kernel = None


def _kv_copy_fails(dtype, *arrays) -> bool:
    """Whether the gather kernels' copy of ``arrays`` into ``dtype`` fails
    to compile. They copy by plain assignment, which Metal makes into the
    same type, into float from either 16-bit type and into half from
    float, and no other way: a float32 base (a first write of 8 rows or
    fewer, which run float32 off the hc residual) read by a bf16 query, or
    a read across the two 16-bit types, takes the op path, which casts."""
    if dtype is None or dtype == mx.float32:
        return False
    return any(a.dtype != dtype
               and not (dtype == mx.float16 and a.dtype == mx.float32)
               for a in arrays)


def _kv_gather_sel():
    """The gather kernel that makes its rows from the selection, or None.
    ``GMLX_Q4_GATHER_SEL=0`` disables."""
    global _kv_gather_sel_kernel
    if _kv_gather_sel_kernel is None:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        if (mx.default_device().type == mx.DeviceType.gpu
                and env_bool("GMLX_Q4_GATHER_SEL", True)):
            _kv_gather_sel_kernel = _make_kv_gather_sel_kernel()
        else:
            _kv_gather_sel_kernel = False
    return _kv_gather_sel_kernel or None


def _kv_gather():
    """The fused two-segment gather kernel, or None (take and where)."""
    global _kv_gather_kernel
    if _kv_gather_kernel is None:
        if not _on_gpu():
            return None
        if mx.default_device().type == mx.DeviceType.gpu:
            _kv_gather_kernel = _make_kv_gather_kernel()
        else:
            _kv_gather_kernel = False
    return _kv_gather_kernel or None


_norm_rope_kernel = None


def _norm_rope_source() -> str:
    """Source of the indexer's rms-norm and rope in one dispatch, bit for bit with
    the op chain: mx.fast.rms_norm's reduction and rounding, then
    mx.fast.rope (not traditional) on the first DIMS features.

    NH 0 finishes blocks (QSAIndexer.finish_blocks): each threadgroup
    mean-pools the R raw rows of one block in float32, rounds to the raw
    dtype, then norms and ropes at the block's start position. raw is
    [B, m * R, D]; out [B, m, D].

    NH > 0 makes the queries (QSAIndexer._queries then the cast to the
    scorer's dtype): R is 1, raw is the q projection [B, m, NH * D], row
    l is roped at position start + l, and out is [B, NH, m, D] in T_OUT."""
    return """
    const uint row = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m = meta[0];
    const int start = meta[1];
    const float eps = fp[0];
    const float scale = fp[1];
    const float base_l2 = fp[2];
    const float inv_r = fp[3];
    constexpr int HALF = DIMS / 2;
    int b, i;
    size_t o_row;
    const device T_IN* src;
    if (NH == 0) {
      b = row / m;
      i = row % m;
      src = raw + ((size_t)b * raw_shape[1] + (size_t)i * R) * D;
      o_row = (size_t)b * m + i;
    } else {
      b = row / (m * NH);
      i = (row / NH) % m;
      src = raw + (size_t)row * D;
      o_row = ((size_t)b * NH + row % NH) * m + i;
    }

    threadgroup float local_sums[32];
    threadgroup float local_inv[1];
    threadgroup T ys[D];

    T xv[4];
    float acc = 0;
    for (int k = 0; k < 4; k++) {
      const int e = lid * 4 + k;
      if (e < D) {
        float s = 0;
        if (R == 1) {
          s = static_cast<float>(src[e]);
        } else {
          for (int rr = 0; rr < R; rr++) {
            s = s + static_cast<float>(src[rr * D + e]);
          }
        }
        const T_IN p = static_cast<T_IN>(s * inv_r);
        xv[k] = static_cast<T>(p);
        float xi = xv[k];
        acc += xi * xi;
      }
    }
    acc = simd_sum(acc);
    if (sg == 0) {
      local_sums[lane] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
      local_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      acc = simd_sum(local_sums[lane]);
      if (lane == 0) {
        local_inv[0] = metal::precise::rsqrt(acc / (uint)D + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 4; k++) {
      const int e = lid * 4 + k;
      if (e < D) {
        ys[e] = w[e] * static_cast<T>(xv[k] * local_inv[0]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < 4; k++) {
      const int e = lid * 4 + k;
      if (e >= D) {
        continue;
      }
      T o;
      if (e < DIMS) {
        const int j = e < HALF ? e : e - HALF;
        const float d = static_cast<float>(j) / static_cast<float>(HALF);
        const float inv_freq = metal::exp2(-d * base_l2);
        const float L = scale * static_cast<float>(i + start);
        const float theta = L * inv_freq;
        const float c = metal::fast::cos(theta);
        const float sn = metal::fast::sin(theta);
        const float x1 = static_cast<float>(ys[j]);
        const float x2 = static_cast<float>(ys[j + HALF]);
        float rx;
        if (e < HALF) {
          rx = x1 * c - x2 * sn;
        } else {
          rx = x1 * sn + x2 * c;
        }
        o = static_cast<T>(rx);
      } else {
        o = ys[e];
      }
      out[o_row * D + e] = static_cast<T_OUT>(o);
    }
    """


def _make_norm_rope_kernel():
    return mx.fast.metal_kernel(
        name="q4_norm_rope",
        input_names=["raw", "w", "meta", "fp"],
        output_names=["out"],
        source=_norm_rope_source(),
        ensure_row_contiguous=True,
    )


def _log2f(x: float) -> float:
    """log2 of float32 ``x`` in float32: the libm ``log2f`` mx.fast.rope
    calls on its base, or the rounded double result without it."""
    import ctypes
    import struct

    try:
        fn = ctypes.CDLL(None).log2f
        fn.restype, fn.argtypes = ctypes.c_float, [ctypes.c_float]
        return float(fn(x))
    except (OSError, AttributeError):
        f32 = struct.unpack("f", struct.pack("f", x))[0]
        return struct.unpack("f", struct.pack("f", math.log2(f32)))[0]


def _norm_rope():
    """The fused indexer norm and rope kernel, or None (the op chains).
    ``GMLX_Q4_QSA_NORM_ROPE=0`` disables."""
    global _norm_rope_kernel
    if _norm_rope_kernel is None:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        if (mx.default_device().type == mx.DeviceType.gpu
                and env_bool("GMLX_Q4_QSA_NORM_ROPE", True)):
            _norm_rope_kernel = _make_norm_rope_kernel()
        else:
            _norm_rope_kernel = False
    return _norm_rope_kernel or None


class QSAKVCache(KVCache):
    """KVCache extended with the QSA indexer key stream.

    ``ik`` holds one raw (pre-norm, pre-rope) indexer key per cached token,
    appended in lockstep with K/V so ``offset`` covers all three streams.
    ``blocks`` caches the finished (mean-pooled, normed, roped) block keys
    derived from ``ik``; it is a pure function of the raw stream, so trim and
    state restore just invalidate it. Quantizing would drop the stream, so
    ``to_quantized`` is refused.

    Each stream is stored as two segments. The base holds rows
    ``[0, offset - _tl)`` and changes only when a prefill chunk lands or the
    tail is folded in. Decode steps append to the tail, a buffer of
    ``GMLX_Q4_KV_TAIL`` rows. Serve dispatches a step before the one
    before it has finished, and that pending step still holds the buffers it
    read, so MLX cannot update them in place and copies them whole. With
    one buffer per stream that copy is the full K and V of every layer on
    every token. ``keys``, ``values`` and ``ik`` fold the tail in and read as
    the whole stream.

    ``blocks`` is split the same way: a block that a decode step finishes
    joins a small tail, so the base, one key per block of the whole context,
    is not copied for it.
    """

    kv_quant_unsupported = True
    # The indexer keys and the block keys grow beside K and V; the config
    # prices them as this layer's pools (mem_preflight.pool_bytes_per_token).
    holds_config_pools = True
    # Kept out of stock KV quant arms and single-row extract (gmlx.cache.refusals).
    preserve_auxiliary_kv_state = True
    extract = refusals.no_extract

    def to_batch(self, left_padding):
        """Build a BatchQSAKVCache of empty single-row QSA caches carrying
        per-row left-padding counts for batched cold prefill."""
        if self.dense_lift:
            return refusals.refuse_batch(self, left_padding)
        return BatchQSAKVCache(
            [QSAKVCache(self.ratio) for _ in range(len(left_padding))],
            prefill_left_pad=[int(p) for p in left_padding],
        )

    _kb = _vb = _ib = None  # base segments
    _kt = _vt = _it = None  # decode tails
    _tl = 0                 # rows live in the tails
    _tail_cap = None
    _bt = None              # finished blocks after the first _nbb
    _nbb = 0                # finished blocks live in ``blocks``
    _bt_fixed = False       # _bt is kept at a fixed capacity (qsa_whole)
    _w_mark = None          # the tails this cache alone holds (qsa_whole.own)
    _fence = None           # copies to wait for before the next write
    # Set by a model whose decode batch cannot keep its rows on their own
    # caches (Qwen4ExpModel._qsa_dense_batch): merge lifts such rows dense.
    dense_lift = False

    def __init__(self, ratio: int = 4):
        super().__init__()
        self.ratio = ratio
        self.pos = None      # [3, B, cap] mrope positions (VLM loads only)
        self.blocks = None   # [B, n_blocks, index_dim]
        self.n_blocks = 0

    @property
    def keys(self):
        self._fold()
        return self._kb

    @keys.setter
    def keys(self, v):
        self._kb = self._owned(v)
        self._tl = 0
        self._tail_own = None

    @property
    def values(self):
        self._fold()
        return self._vb

    @values.setter
    def values(self, v):
        self._vb = self._owned(v)
        self._tl = 0
        self._tail_own = None

    @property
    def ik(self):
        self._fold()
        return self._ib

    @ik.setter
    def ik(self, v):
        self._ib = self._owned(v)
        self._tl = 0
        self._tail_own = None

    @staticmethod
    def _owned(v):
        """``v`` as one compact buffer, evaluated. The prompt cache
        evaluates what it assigns and then reads the cache from its disk
        writer thread, which cannot evaluate an array of this thread."""
        if v is None:
            return None
        v = mx.contiguous(v)
        mx.eval(v)
        return v

    def hold_writes(self, arrays: list) -> None:
        """Wait for ``arrays`` before the next append: a copy still in
        flight holds the buffers it reads, and MLX would copy a base whole
        rather than write it in place. The list may grow until then."""
        self._fence = arrays
        self._tail_own = None

    def _tail_rows(self) -> int:
        if self._tail_cap is None:
            self._tail_cap = _kv_tail_rows()
        return self._tail_cap

    @staticmethod
    def _cap_for(need: int) -> int:
        spare = min(16384, max(256, need // 16))
        return -(-(need + spare) // 256) * 256

    @classmethod
    def _write(cls, base, start: int, rows):
        """``base`` with ``rows`` at ``start`` on the token axis, grown
        when it is short. A grown base keeps its dtype, as the write in
        place does: a decode-width step runs float32 off the hc residual,
        and its rows must not widen the whole stream."""
        n = rows.shape[-2]
        if base is None or start + n > base.shape[-2]:
            dt = rows.dtype if base is None else base.dtype
            shape = list(rows.shape)
            shape[-2] = cls._cap_for(start + n) - (start + n)
            parts = [rows.astype(dt), mx.zeros(shape, dt)]
            if base is not None and start:
                parts.insert(0, base[..., :start, :])
            return mx.concatenate(parts, axis=-2)
        base[..., start:start + n, :] = rows
        return base

    def _fold(self) -> None:
        """Move the tail rows into the base."""
        tl = self._tl
        if not tl:
            return
        bl = self.offset - tl
        # A pending step holds the base and would force a copy of it.
        mx.synchronize()
        self._kb = self._write(self._kb, bl, self._kt[..., :tl, :])
        self._vb = self._write(self._vb, bl, self._vt[..., :tl, :])
        self._ib = self._write(self._ib, bl, self._it[..., :tl, :])
        self._tl = 0
        self._tail_own = None

    def append_qsa(self, keys, values, ik, pos=None) -> bool:
        """Append one call's rows to the three streams. True when they went
        to the tail; the caller then reads K and V through ``gather_kv`` or
        ``kv_full``."""
        fence = self._fence
        if fence is not None:
            self._fence = None
            if fence:
                mx.eval(fence)
        prev = self.offset
        B, _, n, _ = keys.shape
        cap = self._tail_rows()
        tail = self._kb is not None and n <= min(8, cap)
        if tail:
            # The tails take the base's dtype, as _write does, so rows a
            # float32 step wrote after a restore keep gather_kv's kernel.
            kdt = self._kb.dtype
            if (self._kt is None or self._kt.shape[0] != B
                    or self._kt.dtype != kdt):
                self._fold()
                idt = ik.dtype if self._ib is None else self._ib.dtype
                self._kt = mx.zeros(keys.shape[:2] + (cap, keys.shape[3]),
                                    kdt)
                self._vt = mx.zeros(values.shape[:2] + (cap, values.shape[3]),
                                    self._vb.dtype)
                self._it = mx.zeros((B, cap, ik.shape[2]), idt)
                self._tail_own = (id(self), self._kt, self._vt, self._it)
                self._tail_hw = 0
            if self._tl + n > cap:
                self._fold()
            tl = self._tl
            kt, vt, it = self._kt, self._vt, self._it
            own = getattr(self, "_tail_own", None)
            from gmlx.cache import kv_append as _kva
            if (_kva.INPLACE and own is not None and own[0] == id(self)
                    and own[1] is kt and own[2] is vt and own[3] is it
                    and getattr(self, "_tail_hw", None) == tl
                    and mx.default_device().type == mx.DeviceType.gpu):
                k_in = keys if keys.dtype == kt.dtype else keys.astype(kt.dtype)
                v_in = values if values.dtype == vt.dtype else values.astype(vt.dtype)
                i_in = ik if ik.dtype == it.dtype else ik.astype(it.dtype)
                kt = _kva._kq.kv_append(kt, k_in, tl)
                vt = _kva._kq.kv_append(vt, v_in, tl)
                it = _kva._kq.kv_append(
                    it.reshape(B, 1, it.shape[1], it.shape[2]),
                    i_in.reshape(B, 1, n, -1), tl).reshape(it.shape)
            else:
                kt, vt, it = kt.__copy__(), vt.__copy__(), it.__copy__()
                kt[..., tl:tl + n, :] = keys
                vt[..., tl:tl + n, :] = values
                it[:, tl:tl + n, :] = ik
            self._kt, self._vt, self._it = kt, vt, it
            self._tail_own = (id(self), kt, vt, it)
            self._tail_hw = tl + n
            self._tl = tl + n
        else:
            self._fold()
            self._kb = self._write(self._kb, prev, keys)
            self._vb = self._write(self._vb, prev, values)
            self._ib = self._write(self._ib, prev, ik)
        self.offset = prev + n
        if pos is None and self.pos is None:
            return tail
        # Once positions exist they cover every row: a text-only prefill
        # or suffix (pos=None) after a restore must not leave pos behind
        # offset, or the next positioned write slices nothing. A row
        # written without positions was roped at its index on every axis.
        if pos is None:
            pos = mx.broadcast_to(
                mx.arange(prev, prev + n, dtype=mx.int32)[None, None],
                (3, B, n))
        if self.pos is None or prev + n > self.pos.shape[2]:
            # Rows past prev are stale after a verify rollback.
            # A restore can hand back pos narrower than offset (an entry
            # stored before this fix): the missing rows were text rows.
            have = 0 if self.pos is None else min(prev, self.pos.shape[2])
            parts = [] if self.pos is None else [self.pos[:, :, :have]]
            if have < prev:
                parts.append(mx.broadcast_to(
                    mx.arange(have, prev, dtype=mx.int32)[None, None],
                    (3, B, prev - have)))
            width = self._cap_for(prev + n) - prev
            parts.append(mx.zeros((3, B, width), mx.int32))
            self.pos = mx.concatenate(parts, axis=2)
        self.pos[:, :, prev:prev + n] = pos.astype(mx.int32)
        return tail

    def update_and_fetch_qsa(self, keys, values, ik, pos=None):
        self.append_qsa(keys, values, ik, pos=pos)
        n = self.offset
        return (self.keys[..., :n, :], self.values[..., :n, :],
                self.ik[:, :n, :])

    def kv_full(self):
        """K and V over all ``offset`` rows. The tail is not folded: with
        rows in it the result is a copy."""
        tl = self._tl
        bl = self.offset - tl
        k, v = self._kb[..., :bl, :], self._vb[..., :bl, :]
        if tl:
            k = mx.concatenate([k, self._kt[..., :tl, :]], axis=2)
            v = mx.concatenate([v, self._vt[..., :tl, :]], axis=2)
        return k, v

    def gather_kv(self, rows: mx.array, dtype=None):
        """K and V at the absolute rows ``[B, n]`` int32, each read from
        the segment that holds it: two ``[B, Hkv, n, D]`` arrays, in
        ``dtype`` when given (a widening is exact)."""
        bl = self.offset - self._tl
        kb, vb, kt, vt = self._kb, self._vb, self._kt, self._vt
        B, H, _, D = kb.shape
        n = rows.shape[1]
        kern = _kv_gather()
        if (kern is not None and D % 16 == 0 and vb.shape == kb.shape
                and kt.dtype == kb.dtype and vt.dtype == vb.dtype
                and not _kv_copy_fails(dtype, kb, vb)):
            total = B * H * n * (D // 16)
            ko, vo = kern(
                inputs=[kb, kt, vb, vt, rows,
                        mx.array([bl], dtype=mx.int32)],
                grid=(total, 1, 1),
                threadgroup=(min(256, total), 1, 1),
                output_shapes=[(B, H, n, D), (B, H, n, D)],
                output_dtypes=[dtype or kb.dtype, dtype or vb.dtype],
            )
            return ko, vo
        in_base = (rows < bl)[:, None, :, None]
        rb = mx.minimum(rows, max(bl - 1, 0))[:, None, :, None]
        rt = mx.clip(rows - bl, 0, kt.shape[2] - 1)[:, None, :, None]
        out = []
        for base, tail in ((kb, kt), (vb, vt)):
            ib = mx.broadcast_to(rb, (B, H, n, 1))
            it = mx.broadcast_to(rt, (B, H, n, 1))
            out.append(mx.where(
                in_base, mx.take_along_axis(base, ib, axis=2),
                mx.take_along_axis(tail, it, axis=2).astype(base.dtype)))
        if dtype is not None:
            out = [o.astype(dtype) for o in out]
        return out[0], out[1]

    def gather_kv_sel(self, sel: mx.array, tail: mx.array, dtype=None):
        """``gather_kv`` of the rows ``_gathered_attention`` reads: the
        members of the blocks in ``sel`` [B, L, K], then each query's tail
        rows ``tail`` [L, r] int32. None where the kernel does not apply."""
        kb, vb, kt, vt = self._kb, self._vb, self._kt, self._vt
        kern = _kv_gather_sel()
        if (kern is None or kt is None or kb.shape[3] % 16
                or vb.shape != kb.shape or kt.dtype != kb.dtype
                or vt.dtype != vb.dtype or _kv_copy_fails(dtype, kb, vb)):
            return None
        B, H, _, D = kb.shape
        L, r = tail.shape
        n = L * (sel.shape[2] + 1) * r
        total = B * H * n * (D // 16)
        ko, vo = kern(
            inputs=[kb, kt, vb, vt, sel, tail,
                    mx.array([self.offset - self._tl], dtype=mx.int32)],
            grid=(total, 1, 1),
            threadgroup=(min(256, total), 1, 1),
            output_shapes=[(B, H, n, D), (B, H, n, D)],
            output_dtypes=[dtype or kb.dtype, dtype or vb.dtype],
        )
        return ko, vo

    def attend_sel(self, q, sel: mx.array, tail: mx.array, bias, scale):
        """The attention of the one-row queries ``q`` [n, H, 1, D] over
        the rows ``gather_kv_sel`` reads, under the key mask ``bias``, with
        K and V read where they sit: the bits of sdpa over the gathered
        copy. None where the kernels do not apply (qsa_core)."""
        from .qsa_core import qsa_core_attend

        return qsa_core_attend(
            q, self._kb, self._kt, self._vb, self._vt, sel, tail, bias,
            self.offset - self._tl, scale)

    def attend_all(self, q, scale):
        """The attention of the one-row queries ``q`` [B, H, 1, D] over
        every row of the cache, with K and V read where they sit: the bits
        of sdpa over ``kv_full``. None where the kernels do not apply
        (qsa_core)."""
        from .qsa_core import qsa_dense_attend

        tl = self._tl
        return qsa_dense_attend(
            q, self._kb, self._kt if tl else None, self._vb,
            self._vt if tl else None, self.offset - tl, self.offset, scale)

    def _ik_rows(self, a: int, b: int) -> mx.array:
        bl = self.offset - self._tl
        if b <= bl:
            return self._ib[:, a:b, :]
        if a >= bl:
            return self._it[:, a - bl:b - bl, :]
        return mx.concatenate(
            [self._ib[:, a:bl, :], self._it[:, :b - bl, :]], axis=1)

    def block_segments(self, n_blocks: int, finish):
        """Block keys as ``(base [B, nb, D], tail [B, n_blocks - nb, D] or
        None)``; ``finish(raw, start_block)`` turns ``[B, m * ratio, D]`` raw
        keys into ``[B, m, D]`` finished ones."""
        r = self.ratio
        if self.blocks is not None and self.blocks.shape[0] != self._ib.shape[0]:
            self.blocks, self._bt, self.n_blocks, self._nbb = None, None, 0, 0
        if n_blocks > self.n_blocks:
            raw = self._ik_rows(self.n_blocks * r, n_blocks * r)
            new = finish(raw, self.n_blocks)
            nb, nt = self._nbb, self.n_blocks - self._nbb
            m = new.shape[1]
            held = [self.blocks[:, :nb]] if nb else []
            if nt:
                held.append(self._bt[:, :nt])
            if held and new.dtype != held[0].dtype:
                new = new.astype(held[0].dtype)
            if nb and m <= 2 and nt + m <= self._tail_rows() // r:
                bt = self._bt
                if (self._bt_fixed and bt is not None
                        and bt.shape[1] >= nt + m and bt.dtype == new.dtype):
                    # The whole-layer record keeps the block tail at a
                    # fixed capacity: write the new keys in it.
                    bt[:, nt:nt + m] = new
                else:
                    self._bt = mx.concatenate(held[1:] + [new], axis=1)
            else:
                self.blocks = mx.concatenate(held + [new], axis=1)
                self._bt, self._nbb = None, n_blocks
            self.n_blocks = n_blocks
        nb = min(self._nbb, n_blocks)
        base = self.blocks[:, :nb]
        return base, (self._bt[:, :n_blocks - nb] if n_blocks > nb else None)

    def finished_blocks(self, n_blocks: int, finish):
        """``block_segments`` as one ``[B, n_blocks, D]`` array."""
        base, tail = self.block_segments(n_blocks, finish)
        return base if tail is None else mx.concatenate([base, tail], axis=1)

    def lazy_arrays(self) -> list:
        """The arrays a step may have left lazy, as they are. ``state``
        folds the tail into the base first, which waits for the GPU."""
        return [a for a in (self._kb, self._vb, self._ib, self._kt, self._vt,
                            self._it, self.blocks, self._bt, self.pos)
                if a is not None]

    @property
    def state(self):
        # An aligned prompt-cache skeleton holds no K/V rows (the block
        # chain holds them), only ik.
        k, v, ik = self.keys, self.values, self.ik
        n = self.offset
        if k is not None and n != k.shape[2]:
            k, v = k[..., :n, :], v[..., :n, :]
        base = (k, v, None if ik is None else ik[:, :n])
        return base if self.pos is None else base + (self.pos[:, :, :n],)

    @state.setter
    def state(self, v):
        if len(v) == 4:
            self.keys, self.values, self.ik, self.pos = v
        else:
            self.keys, self.values, self.ik = v
            self.pos = None
        rows = self._kb if self._kb is not None else self._ib
        self.offset = 0 if rows is None else int(rows.shape[-2])
        self.blocks, self._bt, self.n_blocks, self._nbb = None, None, 0, 0

    @classmethod
    def from_state(cls, state, meta_state):
        # mlx-vlm's APC clone prefers this over type(c).__new__, which would
        # skip __init__ and leave ik/pos/blocks attributes unset.
        c = cls()
        c.meta_state = meta_state
        c.state = state
        return c

    row_batch_merge = True

    @classmethod
    def merge(cls, entries, prefix_lens=None):
        # Two callers share this name. The decode batch's lift calls
        # merge(caches): the rows join a BatchQSAKVCache as they are, each
        # with its indexer stream, so every batched row runs the
        # single-row sparse attention. mlx-vlm's APC merge_cache_entries
        # calls merge(entries, prefix_lens) and dispatches on the class's
        # own __dict__, so the arm must live here, not on a parent.
        # Single-request batches only; multi-row joins decline to the cold
        # path rather than guess at row padding for the indexer stream.
        if prefix_lens is None:
            if any(getattr(e, "dense_lift", False) for e in entries):
                # The padded batch class: keys and values only, each row
                # dense over its whole context.
                return BatchKVCache.merge(entries)
            return BatchQSAKVCache.merge(entries)
        if len(entries) != 1:
            return None
        e, p = entries[0], int(prefix_lens[0])
        state = e.state
        if p < e.offset:
            head = (state[0][..., :p, :], state[1][..., :p, :],
                    state[2][:, :p])
            state = head if len(state) == 3 else head + (
                state[3][:, :, :p],)
        from gmlx.cache.paged_base import copy_template_flags

        return copy_template_flags(cls.from_state(state, e.meta_state), e)

    @property
    def meta_state(self):
        return str(self.ratio)

    @meta_state.setter
    def meta_state(self, v):
        if v:
            self.ratio = int(v)

    def trim(self, n):
        # Rows another holder of the tail arrays still reads (a copy of
        # this cache, a handout taken before a rollback) would now be
        # appended over: the whole-layer record takes its own tails again
        # before it writes in place. The rule of gmlx/cache/kv_append.py.
        self._w_mark = None
        self._tail_own = None
        n = min(self.offset, n)
        self.offset -= n
        self._tl = max(0, self._tl - n)
        self.n_blocks = min(self.n_blocks, self.offset // self.ratio)
        self._nbb = min(self._nbb, self.n_blocks)
        return n

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            "QSAKVCache cannot quantize: the QSA indexer key stream has no "
            "quantized form (drop --kv-bits for qwen4exp)")

    @property
    def nbytes(self):
        return sum(
            a.nbytes for a in (self._kb, self._vb, self._ib, self._kt,
                               self._vt, self._it, self.blocks, self._bt)
            if a is not None)


class BatchQSAKVCache(_BaseCache):
    """A decode batch's cache on a QSA layer: one single-row QSAKVCache per
    batch row, in batch order.

    Each row keeps its indexer key stream, so the layer can run the
    single-row sparse attention on each row. A join, a leave or a filter
    moves rows in the list and copies no array, and no row is padded.
    ``left_padding`` is all zeros: it marks the cache as batched for the
    admission lift, and no row has any. The list is ``rows``, not
    ``caches``: readers that walk a CacheList's members would take one
    row's offset for the layer's, and the admission lift would find a
    member without ``left_padding`` and merge the cache again.
    """

    kv_quant_unsupported = True
    holds_config_pools = True
    preserve_auxiliary_kv_state = True
    holds_row_caches = True

    def __init__(self, rows=(), *, prefill_left_pad=None):
        self.rows = list(rows)
        self._prefill_left_pad = (
            [int(p) for p in prefill_left_pad]
            if prefill_left_pad is not None and any(int(p) > 0 for p in prefill_left_pad)
            else None
        )

    @property
    def left_padding(self):
        return mx.zeros((len(self.rows),), mx.int32)

    @property
    def offset(self):
        return mx.array([r.offset for r in self.rows], mx.int32)

    @classmethod
    def merge(cls, caches):
        """Single rows and containers joined, in order, with no copy."""
        rows = []
        lpad = []
        has_lpad = False
        for c in caches:
            if isinstance(c, BatchQSAKVCache):
                rows.extend(c.rows)
                if c._prefill_left_pad is not None:
                    has_lpad = True
                    lpad.extend(c._prefill_left_pad)
                else:
                    lpad.extend([0] * len(c.rows))
            else:
                rows.append(c)
                lpad.append(0)
        return cls(rows, prefill_left_pad=lpad if has_lpad else None)

    def extend(self, other):
        other_rows = other.rows if isinstance(other, BatchQSAKVCache) else [other]
        n_self = len(self.rows)
        n_other = len(other_rows)
        other_lpad = (other._prefill_left_pad
                      if isinstance(other, BatchQSAKVCache) else None)
        if self._prefill_left_pad is not None or other_lpad is not None:
            lpad = (list(self._prefill_left_pad)
                    if self._prefill_left_pad is not None else [0] * n_self)
            lpad.extend(list(other_lpad) if other_lpad is not None else [0] * n_other)
            self._prefill_left_pad = lpad if any(p > 0 for p in lpad) else None
        self.rows.extend(other_rows)
        if isinstance(other, BatchQSAKVCache):
            other.rows.clear()
            other._prefill_left_pad = None

    def filter(self, batch_indices):
        keep_raw = (batch_indices.tolist() if isinstance(batch_indices, mx.array)
                    else list(batch_indices))
        n = len(self.rows)
        keep = [int(i) + n if int(i) < 0 else int(i) for i in keep_raw]
        keep_set = set(keep)
        dropped = [r for idx, r in enumerate(self.rows) if idx not in keep_set]
        self.rows = [self.rows[i] for i in keep]
        if self._prefill_left_pad is not None:
            lpad = [self._prefill_left_pad[i] for i in keep]
            self._prefill_left_pad = lpad if any(p > 0 for p in lpad) else None
        if dropped and any(getattr(r, "is_paged", False) for r in dropped):
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def row_cache(self, idx):
        return self.rows[int(idx)]

    def extract(self, idx):
        """Row ``idx`` as a single-row QSAKVCache on the row's buffers, so
        its record tags "qsa:R" as the lookups sign and a batched row's
        retirement stores.

        The row's tail folds in first, in place: a fold on the copy would
        rewrite the whole base while the live row still holds it. The copy
        takes new handles on the buffers, not the row's arrays: a slice
        assignment updates the array object it writes, so two caches
        holding one array object would each write into the other's rows.
        With a handle each, a write on either side lands in a copy. The
        block keys are rebuilt from the indexer stream when read."""
        row = self.rows[int(idx)]
        if getattr(row, "is_paged_qsa", False):
            return row._detached_dense_copy()
        row._fold()
        out = QSAKVCache(row.ratio)
        out._kb, out._vb, out._ib, out.pos = (
            None if a is None else mx.contiguous(a)
            for a in (row._kb, row._vb, row._ib, row.pos))
        out.offset = row.offset
        return out

    def is_trimmable(self):
        return True

    def trim(self, n):
        """Every row by the same ``n``."""
        n = min([n] + [r.offset for r in self.rows])
        for r in self.rows:
            r.trim(n)
        return n

    def trim_rows(self, counts):
        """Each row by its own count, as a batched MTP rollback trims rows
        that kept different numbers of drafts. Returns the counts
        trimmed."""
        if len(counts) != len(self.rows):
            raise ValueError(
                f"trim_rows: {len(counts)} counts for {len(self.rows)} rows")
        return [r.trim(int(n)) for r, n in zip(self.rows, counts)]

    def make_mask(self, N, return_array=False, window_size=None, **kwargs):
        # Each row's attention builds its own mask.
        return None if N == 1 else "causal"

    @property
    def state(self):
        """Every row's buffers as they are held, with no fold and no slice:
        what the batch evaluates before it changes."""
        return [
            tuple(r.pool_eval_arrays())
            if getattr(r, "is_paged", False)
            else tuple(a for a in (r._kb, r._vb, r._ib, r._kt, r._vt, r._it,
                                   r.blocks, r._bt, r.pos) if a is not None)
            for r in self.rows
        ]

    def size(self):
        return max((r.offset for r in self.rows), default=0)

    def empty(self):
        return all(r.offset == 0 for r in self.rows)

    @property
    def nbytes(self):
        return sum(r.nbytes for r in self.rows)

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            "BatchQSAKVCache cannot quantize: the QSA indexer key stream has "
            "no quantized form (drop --kv-bits for qwen4exp)")


class QSAIndexer(nn.Module):
    """Block selector for one attention layer."""

    def __init__(self, args: ModelArgs, ratio: int, rotary_dims: int):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.head_dim = args.indexer_head_dim
        self.ratio = ratio
        self.block_topk = args.indexer_budget // ratio
        self.rotary_dims = rotary_dims
        self.rope_theta = args.rope_theta
        self._rope_scaled = _rope_table(args, rotary_dims)
        self.q_proj = nn.Linear(args.hidden_size, self.n_heads * self.head_dim,
                                bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self._li = -1

    def _rope(self, x, offset, scale=1.0):
        if self._rope_scaled is not None:
            return self._rope_scaled(x, offset, scale)
        return mx.fast.rope(x, self.rotary_dims, traditional=False,
                            base=self.rope_theta, scale=scale, offset=offset)

    def _pooled(self, raw: mx.array):
        B, n, D = raw.shape
        m = n // self.ratio
        pooled = raw[:, :m * self.ratio].reshape(B, m, self.ratio, D)
        pooled = pooled.astype(mx.float32).mean(axis=2).astype(raw.dtype)
        return self.k_norm(pooled)

    def finish_blocks(self, raw: mx.array, start_block: int) -> mx.array:
        """Mean-pool ``[B, m * r, D]`` raw keys into ``[B, m, D]`` block keys,
        k_norm, then rope at the block start positions (``scale=r`` makes
        position ``i`` of the call land on token ``(start_block + i) * r``)."""
        fused = self._fused_finish(raw, start_block)
        if fused is not None:
            return fused
        return self._chain_finish(raw, start_block)

    def _chain_finish(self, raw: mx.array, start_block: int) -> mx.array:
        return self._rope(self._pooled(raw)[:, None], start_block,
                          scale=float(self.ratio))[:, 0]

    def _fused_finish(self, raw: mx.array, start_block: int):
        """``finish_blocks`` in one kernel, or None where the kernel does
        not apply: a scaled rope table, a dtype other than float32 and the
        16-bit floats, or an odd rope width. The kernel has no vjp; the
        uncached (training) forward takes the op chain."""
        B, n, D = raw.shape
        m = n // self.ratio
        w = self.k_norm.weight
        float_types = (mx.float32, mx.float16, mx.bfloat16)
        if (m == 0 or self._rope_scaled is not None
                or raw.dtype not in float_types or w.dtype not in float_types
                or D % 4 or self.rotary_dims % 2 or self.rotary_dims > D
                or (kern := _norm_rope()) is None):
            return None
        out_t = mx.float32 if mx.float32 in (raw.dtype, w.dtype) else raw.dtype
        fp = getattr(self, "_finish_fp", None)
        if fp is None:
            # eps, rope scale, log2 of the rope base and 1 / ratio, each
            # rounded to float32 as the stock kernels round them
            fp = mx.array(
                [self.k_norm.eps, float(self.ratio),
                 _log2f(self.rope_theta), 1.0 / self.ratio],
                dtype=mx.float32)
            self._finish_fp = fp
        tg = 32 * (((D + 3) // 4 + 31) // 32)
        return kern(
            inputs=[raw, w.astype(out_t),
                    mx.array([m, start_block], dtype=mx.int32), fp],
            template=[("T_IN", raw.dtype), ("T", out_t), ("T_OUT", out_t),
                      ("D", D), ("DIMS", self.rotary_dims),
                      ("R", self.ratio), ("NH", 0)],
            grid=(tg * B * m, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, m, D)],
            output_dtypes=[out_t],
        )[0]

    def _fused_queries(self, x: mx.array, offset: int, dtype, qp=None):
        """``_queries(x, offset).astype(dtype)`` with the norm, rope and
        cast in one kernel, or None where the kernel does not apply (as
        ``_fused_finish``)."""
        B, L, _ = x.shape
        D, H = self.head_dim, self.n_heads
        w = self.q_norm.weight
        float_types = (mx.float32, mx.float16, mx.bfloat16)
        if (self._rope_scaled is not None or x.dtype not in float_types
                or w.dtype not in float_types or dtype not in float_types
                or D % 4 or self.rotary_dims % 2 or self.rotary_dims > D
                or (kern := _norm_rope()) is None):
            return None
        q = _indexer_proj(self.q_proj, x) if qp is None else qp
        t = mx.float32 if mx.float32 in (q.dtype, w.dtype) else q.dtype
        wc = getattr(self, "_query_w", None)
        if wc is None or wc[0] is not w or wc[1] != t:
            # the cast once per weight, not once per row and layer
            wc = self._query_w = (w, t, w.astype(t))
        fp = getattr(self, "_query_fp", None)
        if fp is None:
            fp = mx.array([self.q_norm.eps, 1.0, _log2f(self.rope_theta), 1.0],
                          dtype=mx.float32)
            self._query_fp = fp
        tg = 32 * (((D + 3) // 4 + 31) // 32)
        return kern(
            inputs=[q, wc[2], mx.array([L, offset], dtype=mx.int32), fp],
            template=[("T_IN", q.dtype), ("T", t), ("T_OUT", dtype),
                      ("D", D), ("DIMS", self.rotary_dims), ("R", 1),
                      ("NH", H)],
            grid=(tg * B * L * H, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, H, L, D)],
            output_dtypes=[dtype],
        )[0]

    def finish_blocks_at(self, raw: mx.array, start_block: int,
                         pos_all: mx.array, selector: mx.array) -> mx.array:
        """``finish_blocks`` with explicit mrope positions: block ``i`` is
        roped at the cached position of its start token
        (``pos_all[:, :, (start_block + i) * r]``), matching the reference's
        ``full_cos.index_select(group_starts)``."""
        pooled = self._pooled(raw)
        m = pooled.shape[1]
        starts = (start_block + mx.arange(m, dtype=mx.int32)) * self.ratio
        pos = mx.take(pos_all, starts.astype(mx.uint32), axis=2)  # [3, B, m]
        cos, sin = _mrope_cos_sin(pos, self.rotary_dims, self.rope_theta,
                                  selector, self._rope_scaled)
        return _apply_rope_cos_sin(pooled[:, None], cos, sin,
                                   self.rotary_dims)[:, 0]

    def _queries(self, x: mx.array, offset: int, cos, sin,
                 qp=None) -> mx.array:
        """Normed, roped indexer queries ``[B, H, L, D]``. ``qp``: the
        query projection of ``x``, when computed already."""
        B, L, _ = x.shape
        q = _indexer_proj(self.q_proj, x) if qp is None else qp
        q = q.reshape(B, L, self.n_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        if cos is not None:
            return _apply_rope_cos_sin(q, cos, sin, self.rotary_dims)
        return self._rope(q, offset)

    def scores(self, x: mx.array, blocks: mx.array, offset: int,
               cos=None, sin=None, qp=None) -> mx.array:
        """``[B, L, n_blocks]`` f32 block scores for the queries in ``x``."""
        s = self._head_scores(x, blocks, offset, cos, sin, qp)
        s = mx.maximum(s, 0).sum(axis=1)
        return s * (1.0 / math.sqrt(self.head_dim))

    def _head_scores(self, x, blocks, offset, cos, sin, qp):
        """``[B, heads, L, n_blocks]`` f32: each head's query dot block."""
        q = self._queries(x, offset, cos, sin, qp)
        return q.astype(mx.float32) @ blocks.astype(mx.float32)[:, None].transpose(0, 1, 3, 2)

    def select(self, x: mx.array, ik_all: mx.array, cache, offset: int,
               cos=None, sin=None, pos_all=None, selector=None,
               key_len=None, qp=None):
        """Top-k complete blocks per query, or None when every query is
        still dense. Returns ``(blocks [B, L, topk], complete_counts [L])``.
        ``qp``: the query projection of ``x``, when computed already."""
        B, L, _ = x.shape
        if key_len is None:
            key_len = ik_all.shape[1]
        r = self.ratio
        n_blocks = key_len // r
        if n_blocks <= self.block_topk:
            return None
        if pos_all is not None:
            def finish(raw, start_block):
                return self.finish_blocks_at(raw, start_block, pos_all,
                                             selector)
        else:
            finish = self.finish_blocks
        complete = _complete_blocks(offset, L, r)
        k = self.block_topk
        topk = _kq_topk()
        half = (mx.float16, mx.bfloat16)
        kq_shape = topk is not None and k == 512 and n_blocks >= k
        if (cache is not None and getattr(cache, "is_paged_qsa", False)
                and cache.lease.admitted
                and not cache.lease.single_run
                and L <= 8 and B == 1 and kq_shape
                and _kq_score_fits(self.n_heads, self.head_dim)):
            cache.ensure_blocks_finished(n_blocks, finish)
            import mlx_kquant as _kq_m
            score_pool = getattr(_kq_m, "dsa_indexer_score_decode_pool", None)
            streams = cache.pool.layer_streams(cache.layer_idx)
            if (score_pool is not None and streams is not None
                    and len(streams) == 5 and streams[3].dtype in half):
                sdt_p = streams[3].dtype
                q_p = (self._fused_queries(x, offset, sdt_p, qp)
                       if cos is None else None)
                if q_p is None:
                    q_p = self._queries(x, offset, cos, sin, qp).astype(sdt_p)
                w_p = _kq_score_weights(B, L, self.n_heads, self.head_dim, sdt_p)
                pool_ref, max_kv = cache.pool.make_sdpa_pool_ref(
                    [cache.lease],
                    cache.layer_idx,
                    [n_blocks * r],
                    stream_indices=(3,),
                )
                s16 = score_pool(
                    q_p, pool_ref, w_p, offset, r, stream_idx=0,
                    max_kv_len=max_kv,
                )
                sel = mx.stop_gradient(topk(s16, k, True)[:, 0].view(mx.int32))
                return sel, complete
        btail = None
        if cache is not None:
            blocks, btail = cache.block_segments(n_blocks, finish)
        elif pos_all is not None:
            blocks = finish(ik_all[:, :n_blocks * r], 0)
        else:
            blocks = self._chain_finish(ik_all[:, :n_blocks * r], 0)
        prof = _subprof_on(L)
        if prof:
            import time
            t0 = _prof_mark("a.blocks", self._li,
                            [blocks] if btail is None else [blocks, btail],
                            time.perf_counter())
        kq_ok = kq_shape and x.dtype in half
        # The fused scorer reads 16-bit queries and block keys. Its dtype is
        # the block keys' when they are 16-bit (the cache's), else a 16-bit
        # layer input's. A float32 layer input (float attention
        # projections, GMLX_Q4_HC_MIX_NARROW=0) keeps its query projection,
        # norm and rope in float32, and only the finished queries narrow.
        sdt = blocks.dtype if blocks.dtype in half else (
            x.dtype if x.dtype in half else None)
        if (kq_shape and sdt is not None and L <= 8
                and _kq_score_fits(self.n_heads, self.head_dim)):
            # Fused decode/verify path: one kernel scores every pooled block
            # (relu dots summed over the 4 heads, per-row visibility baked as
            # finite_min) and the radix top-k consumes its 16-bit rows
            # directly. Replaces the astype/matmul/relu/sum/where chain. A kq
            # build that takes 8 queries and the block key tail scores the
            # whole block in one call; an older one takes 4 queries a call
            # and one key segment.
            q = (self._fused_queries(x, offset, sdt, qp) if cos is None
                 else None)
            if q is None:
                q = self._queries(x, offset, cos, sin, qp).astype(sdt)
            blocks = blocks.astype(sdt)
            if btail is not None:
                btail = btail.astype(sdt)
            parts = []
            if _kq_score_wide():
                w = _kq_score_weights(B, L, self.n_heads, self.head_dim, sdt)
                parts.append(_kq_score()(q, blocks, w, offset, r,
                                         keys_tail=btail))
            for a in range(0, L if not parts else 0, 4):
                qa = q if L <= 4 else q[:, :, a:a + 4]
                w = _kq_score_weights(B, qa.shape[2], self.n_heads,
                                      self.head_dim, sdt)
                sa = _kq_score()(qa, blocks, w, offset + a, self.ratio)
                if btail is not None:
                    # The scorer numbers blocks from 0, so the tail's call
                    # moves the query back by the base's tokens to keep
                    # visibility.
                    sa = mx.concatenate(
                        [sa, _kq_score()(qa, btail, w,
                                         offset + a - blocks.shape[1] * r, r)],
                        axis=-1)
                parts.append(sa)
            s16 = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
            if prof:
                t0 = _prof_mark("a.score", self._li, s16, t0)
            # Block ids sit below 2**31: the top-k's uint32 is read as int32
            # in place, the dtype every consumer indexes with.
            sel = mx.stop_gradient(topk(s16, k, True)[:, 0].view(mx.int32))
            if prof:
                _prof_mark("a.topk", self._li, sel, t0)
            return sel, complete
        if btail is not None:
            blocks = mx.concatenate([blocks, btail], axis=1)
        idx_topk = _kq_indexer_topk()
        if (idx_topk is not None and sdt is not None and L > 8
                and B >= 1 and r >= 1
                and k in (512, 2048) and n_blocks >= k
                and self.n_heads in (4, 16, 32, 64)
                and self.head_dim == 128
                and isinstance(offset, int) and offset >= 0
                and not (self.training and cache is None)):
            q = (self._fused_queries(x, offset, sdt, qp) if cos is None
                 else None)
            if q is None:
                q = self._queries(x, offset, cos, sin, qp).astype(sdt)
            w = _kq_score_weights(B, L, self.n_heads, self.head_dim, mx.float32)
            sel = idx_topk(
                q, blocks.astype(sdt)[:, None], w,
                topk=k, causal=True, causal_q_offset=offset, causal_ratio=r)
            if prof:
                _prof_mark("a.idx_topk", self._li, sel, t0)
            return mx.stop_gradient(sel[:, 0].view(mx.int32)), complete
        if kq_ok and not (self.training and cache is None):
            # The ops after the head matmul in one kernel, their bits.
            from .indexer_jit import score_tail
            s16 = score_tail(
                self._head_scores(x, blocks, offset, cos, sin, qp), complete,
                1.0 / math.sqrt(self.head_dim), x.dtype)
            if s16 is not None:
                sel = topk(s16[:, None], k, True)[:, 0]
                return mx.stop_gradient(sel.astype(mx.int64)), complete
        s = self.scores(x, blocks, offset, cos=cos, sin=sin, qp=qp)
        valid = mx.arange(n_blocks)[None, None, :] < complete[None, :, None]
        s = mx.where(valid, s, -mx.inf)
        if kq_ok:
            # kq radix top-k (one threadgroup per row) replaces the
            # sort-based argpartition. Selection is set-equivalent up to
            # ties at the threshold, and the mask/gather consumers are
            # order-insensitive. Scores narrow to the activation dtype for
            # the kernel's 16-bit wire.
            sel = topk(s.astype(x.dtype)[:, None], k, True)[:, 0]
            sel = mx.stop_gradient(sel.astype(mx.int64))
        else:
            sel = mx.argpartition(s, kth=-k, axis=-1)[..., -k:]
        return sel, complete


def _rows_cache_dtypes(rows, k, v, ik):
    """k, v and ik in the dtypes the row caches store them in, when every
    row holds the same ones: one cast for the batch in place of one a row
    at the append (a narrowing either way)."""
    k_dts, v_dts, i_dts = set(), set(), set()
    for r in rows:
        if getattr(r, "is_paged_qsa", False):
            streams = r.pool.layer_streams(r.layer_idx)
            if streams is not None and len(streams) >= 3:
                k_dts.add(streams[0].dtype)
                v_dts.add(streams[1].dtype)
                i_dts.add(streams[2].dtype)
            else:
                k_dts.add(None)
                v_dts.add(None)
                i_dts.add(None)
        else:
            k_dts.add(r._kb.dtype if getattr(r, "_kb", None) is not None else None)
            v_dts.add(r._vb.dtype if getattr(r, "_vb", None) is not None else None)
            i_dts.add(r._ib.dtype if getattr(r, "_ib", None) is not None else None)
    kd = k_dts.pop() if len(k_dts) == 1 else None
    vd = v_dts.pop() if len(v_dts) == 1 else None
    idt = i_dts.pop() if len(i_dts) == 1 else None
    if kd is not None and k.dtype != kd:
        k = k.astype(kd)
    if vd is not None and v.dtype != vd:
        v = v.astype(vd)
    if ik is not None and idt is not None and ik.dtype != idt:
        ik = ik.astype(idt)
    return k, v, ik


def _complete_blocks(offset, L: int, r: int) -> mx.array:
    """``(offset + arange(L) + 1) // r``, the complete blocks of each query:
    from the host when ``offset`` is an int (an integer floor division on
    the device is six launches)."""
    if isinstance(offset, int):
        return mx.array([(offset + i + 1) // r for i in range(L)],
                        dtype=mx.int32)
    return (offset + mx.arange(L) + 1) // r


_GATHER_BIAS: dict = {}


@mx.compile
def _gather_rows_cat(sel, tail, members):
    """Block members of ``sel`` (``members`` holds ``0..r-1``) then the tail
    rows, one index row a query."""
    B, L, k = sel.shape
    m = (sel[..., None] * members.shape[0] + members).reshape(B, L, -1)
    return mx.concatenate([m, tail.astype(m.dtype)], axis=-1)


def _gather_tail_host(offset: int, L: int, r: int) -> mx.array:
    """Each query's tail block rows ``[L, r]``, clamped to its last row."""
    return mx.array([[min((offset + i + 1) // r * r + j, offset + i)
                      for j in range(r)] for i in range(L)], dtype=mx.int32)


def _gather_rows_host(sel, offset: int, L: int, r: int, topk: int,
                      tail=None):
    """``_gathered_attention``'s row index and key mask at a host offset:
    the selected blocks' members, then each query's tail block clamped to
    its last row, with the tail rows past the query masked. The same
    integers as the device chain. With ``tail`` given (from
    ``_gather_tail_host``) the index is not built: ``(None, mask)``."""
    B = sel.shape[0]
    key = (B, L, (offset + 1) % r, r, topk)
    hit = _GATHER_BIAS.get(key)
    if hit is None:
        ok = [[j < (offset + i + 1) % r for j in range(r)] for i in range(L)]
        tail_ok = mx.broadcast_to(mx.array(ok)[None], (B, L, r))
        bias = mx.concatenate(
            [mx.ones((B, L, topk * r), dtype=mx.bool_), tail_ok], axis=-1)
        mx.eval(bias)
        members = mx.arange(r, dtype=mx.int32)
        mx.eval(members)
        hit = (bias, members)
        if len(_GATHER_BIAS) > 64:
            _GATHER_BIAS.clear()
        _GATHER_BIAS[key] = hit
    bias, members = hit
    if tail is not None:
        return None, bias
    tail = _gather_tail_host(offset, L, r)
    idx = _gather_rows_cat(sel, mx.broadcast_to(tail[None], (B, L, r)),
                           members)
    return idx, bias


# mlx's vector attention kernel takes a causal block while its rows times
# the query heads of a key head stay within 32; past that it builds the
# unfused graph, whose float32 sums round differently.
_VEC_ROWS = 32


def _vec_chunk(H: int, Hkv: int, L: int) -> int:
    """Rows a call of an ``L``-row causal block of at most 8 rows runs in
    for the vector kernel, or 0 when one call takes it or no chunk would."""
    if not Hkv or H % Hkv or L > 8:
        return 0
    c = _VEC_ROWS // (H // Hkv)
    return c if 1 <= c < L else 0


def _causal_rows_sdpa(q, k, v, cache, scale, mask):
    """``scaled_dot_product_attention``. A causal block too wide for the
    vector kernel runs as calls of the rows it takes, each over the keys
    its rows see, so every row keeps the bits it has in a narrower block."""
    L = q.shape[2]
    # A quantized cache's keys are packed tuples: one call takes them.
    c = (_vec_chunk(q.shape[1], k.shape[1], L)
         if isinstance(mask, str) and mask == "causal"
         and isinstance(k, mx.array) else 0)
    if not c:
        return scaled_dot_product_attention(q, k, v, cache=cache,
                                            scale=scale, mask=mask)
    N = k.shape[2]
    outs = []
    for i in range(0, L, c):
        n = N - L + min(i + c, L)
        outs.append(scaled_dot_product_attention(
            q[:, :, i:i + c], k[:, :, :n], v[:, :, :n], cache=cache,
            scale=scale, mask="causal"))
    return mx.concatenate(outs, axis=2)


def _qsa_token_mask(sel, complete, offset, L, key_len, ratio, topk):
    """Boolean ``[B, 1, L, key_len]`` attention mask from the block selection:
    selected block members plus the incomplete tail, or plain causal for
    queries with at most ``topk`` complete blocks."""
    B = sel.shape[0]
    n_blocks = key_len // ratio
    blk = mx.zeros((B, L, n_blocks + 1), dtype=mx.bool_)
    blk = mx.put_along_axis(blk, sel, mx.array(True), axis=-1)[..., :n_blocks]
    tok_sel = mx.repeat(blk, ratio, axis=-1)
    pad = key_len - n_blocks * ratio
    if pad:
        tok_sel = mx.concatenate(
            [tok_sel, mx.zeros((B, L, pad), dtype=mx.bool_)], axis=-1)
    tok = mx.arange(key_len)[None, :]
    query_ends = (offset + mx.arange(L) + 1)[:, None]
    tail_start = (complete * ratio)[:, None]
    causal = tok < query_ends
    tail = (tok >= tail_start) & causal
    use_sparse = (complete > topk)[:, None]
    m = mx.where(use_sparse[None], tok_sel | tail[None], causal[None])
    return m[:, None]


# Compact Metal kernel building the [B, 1, Ls, key_len] bool attention mask
# directly from QSA selected block ids for all-sparse prefill queries.
_QSA_SPARSE_BMASK_SRC = r"""
    uint row = threadgroup_position_in_grid.x;
    uint b   = threadgroup_position_in_grid.y;
    uint lid = thread_position_in_threadgroup.x;
    const int key_len  = meta[0];
    const int ls       = meta[1];
    const int topk     = meta[2];
    const int offset_s = meta[3];
    const int nb = key_len / RATIO;
    const int nb_tok = nb * RATIO;
    threadgroup uint8_t bflag[2048];
    for (int i = (int)lid; i < nb; i += 256) bflag[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t sbase = ((size_t)b * (size_t)ls + (size_t)row) * (size_t)topk;
    for (int i = (int)lid; i < topk; i += 256) {
        uint blk = sel[sbase + (size_t)i];
        if (blk < (uint)nb) bflag[blk] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int qpos = offset_s + (int)row;
    const int comp = (qpos + 1) / RATIO;
    const int tail_start = comp * RATIO;
    const int q_end = qpos + 1;
    const size_t obase = ((size_t)b * (size_t)ls + (size_t)row) * (size_t)key_len;
    for (int j = (int)lid; j < key_len; j += 256) {
        bool hit = (j < nb_tok && bflag[j / RATIO] != 0)
                   || (j >= tail_start && j < q_end);
        out[obase + (size_t)j] = hit;
    }
"""

_qsa_sparse_bmask_kern = None


def _qsa_sparse_bool_mask(sel: mx.array, offset_s: int, key_len: int,
                          ratio: int) -> mx.array:
    """Boolean ``[B, 1, Ls, key_len]`` mask for all-sparse QSA queries."""
    B, Ls, topk = sel.shape
    if (mx.default_device().type != mx.DeviceType.gpu
            or key_len // ratio > 2048):
        complete = _complete_blocks(offset_s, Ls, ratio)
        return _qsa_token_mask(sel, complete, offset_s, Ls, key_len, ratio, 0)
    global _qsa_sparse_bmask_kern
    if _qsa_sparse_bmask_kern is None:
        _qsa_sparse_bmask_kern = mx.fast.metal_kernel(
            name="gmlx_qsa_sparse_bmask_v2",
            input_names=["sel", "meta"],
            output_names=["out"],
            source=_QSA_SPARSE_BMASK_SRC,
            ensure_row_contiguous=True,
        )
    sel_u = sel if sel.dtype == mx.uint32 else sel.astype(mx.uint32)
    meta = mx.array([key_len, Ls, topk, offset_s], dtype=mx.int32)
    return _qsa_sparse_bmask_kern(
        inputs=[sel_u, meta],
        template=[("RATIO", ratio)],
        grid=(Ls * 256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, 1, Ls, key_len)],
        output_dtypes=[mx.bool_],
    )[0]


class Attention(nn.Module):
    reads_paged_kv = True

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.num_attention_heads = args.num_attention_heads
        self.num_key_value_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim ** -0.5
        self.rotary_dims = int(self.head_dim * args.partial_rotary_factor)
        self.rope_theta = args.rope_theta
        self._rope_scaled = _rope_table(args, self.rotary_dims)
        H, Hkv, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        self.q_proj = nn.Linear(args.hidden_size, H * D * 2, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, Hkv * D, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, Hkv * D, bias=False)
        self.o_proj = nn.Linear(H * D, args.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(D, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(D, eps=args.rms_norm_eps)
        self.ratio = int(args.compress_ratios[layer_idx])
        self._mrope_selector = _mrope_selector(
            list(args.mrope_section), self.rotary_dims // 2)
        if self.ratio > 0:
            self.indexer = QSAIndexer(args, self.ratio, self.rotary_dims)
            self.indexer._li = layer_idx
        self._li = layer_idx

    def _rope(self, x, offset):
        if self._rope_scaled is not None:
            return self._rope_scaled(x, offset)
        return mx.fast.rope(x, self.rotary_dims, traditional=False,
                            base=self.rope_theta, scale=1.0, offset=offset)

    def _gathered_attention(self, q, k, v, sel, complete, offset, L,
                            gather=None, gather_sel=None, attend_sel=None):
        """Decode / verify: gather the selected keys per query and run one
        ``B * L``-batched qL=1 sdpa over ``topk * r + r`` keys. ``gather``
        reads the rows from a segmented cache in place of ``k`` and ``v``;
        ``gather_sel`` reads them making the row index itself;
        ``attend_sel`` attends over them where they sit, with no copy."""
        B, H, _, D = q.shape
        Hkv = self.num_key_value_heads
        r, topk = self.ratio, self.indexer.block_topk
        got = None
        if (gather_sel is not None and isinstance(offset, int)
                and sel.shape[1:] == (L, topk)):
            tail = _gather_tail_host(offset, L, r)
            if attend_sel is not None:
                _, bias = _gather_rows_host(sel, offset, L, r, topk, tail)
                out = attend_sel(
                    q.transpose(0, 2, 1, 3).reshape(B * L, H, 1, D),
                    sel, tail, bias, self.scale)
                if out is not None:
                    return out.reshape(B, L, H, D).transpose(0, 2, 1, 3)
            got = gather_sel(sel, tail, q.dtype)
        if got is not None:
            _, bias = _gather_rows_host(sel, offset, L, r, topk, tail)
            idx = bias
        elif isinstance(offset, int):
            # The tail rows and the mask follow from the host offset.
            idx, bias = _gather_rows_host(sel, offset, L, r, topk)
        else:
            members = (sel[..., None] * r + mx.arange(r)).reshape(
                B, L, topk * r)
            tail_start = (complete * r)[None, :, None]
            tail = mx.broadcast_to(
                tail_start + mx.arange(r)[None, None, :], (B, L, r))
            query_ends = (offset + mx.arange(L) + 1)[None, :, None]
            tail_ok = tail < query_ends
            idx = mx.concatenate(
                [members, mx.minimum(tail, query_ends - 1)], axis=-1)
            bias = mx.concatenate(
                [mx.ones((B, L, topk * r), dtype=mx.bool_), tail_ok], axis=-1)
        W = idx.shape[-1]
        if got is not None:
            k_sel, v_sel = got
        elif gather is not None:
            # In the query's dtype: sdpa would widen a 16-bit copy.
            k_sel, v_sel = gather(idx.reshape(B, L * W).astype(mx.int32),
                                  q.dtype)
        else:
            flat = mx.broadcast_to(
                idx.reshape(B, 1, L * W, 1), (B, Hkv, L * W, 1))
            k_sel = mx.take_along_axis(k, flat, axis=2)
            v_sel = mx.take_along_axis(v, flat, axis=2)
        k_sel = k_sel.reshape(B, Hkv, L, W, D)
        v_sel = v_sel.reshape(B, Hkv, L, W, D)
        k_sel = k_sel.transpose(0, 2, 1, 3, 4).reshape(B * L, Hkv, W, D)
        v_sel = v_sel.transpose(0, 2, 1, 3, 4).reshape(B * L, Hkv, W, D)
        q_l = q.transpose(0, 2, 1, 3).reshape(B * L, H, 1, D)
        out = mx.fast.scaled_dot_product_attention(
            q_l, k_sel, v_sel, scale=self.scale,
            mask=bias.reshape(B * L, 1, 1, W))
        return out.reshape(B, L, H, D).transpose(0, 2, 1, 3)

    def _rows_kernel(self, q, k, v, cache, seg, L):
        """The kq paged-rows sdpa when it serves this block, else None: a
        verify-width block, one row (_qsa_rows_decode) or a prefill chunk
        (_kq_rows_prefill), a page size and head grouping the kernel is
        built for, and q, K and V in one 16-bit float dtype."""
        H, Hkv, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        lo = 1 if _qsa_rows_decode() else 2
        if not ((lo <= L <= 16 or (L > 16 and _kq_rows_prefill()))
                and self.ratio in _KQ_ROWS_PAGES.get(D, ())
                and H % Hkv == 0 and H // Hkv <= 16
                and q.dtype in (mx.bfloat16, mx.float16)):
            return None
        if seg:
            kv = (cache._kb, cache._vb, cache._kt, cache._vt)
        else:
            kv = (k, v)
        if any(a.dtype != q.dtype for a in kv):
            return None
        return _kq_paged_rows()

    def _rows_attention(self, q, k, v, cache, seg, sel, complete, offset, L,
                        rows):
        """Decode row or verify block: each query walks its own selected
        blocks and its own tail block as pages, in one dispatch, with K and
        V read in place (the cache base and its tail when ``seg``). No
        per-query K/V copy."""
        B = q.shape[0]
        # Each query's own tail block, ends // ratio, is the page the kernel
        # adds to its list.
        pages = sel.astype(mx.int32)
        ends = mx.broadcast_to(
            (offset + 1 + mx.arange(L, dtype=mx.int32))[None], (B, L))
        if seg:
            return rows(q, cache._kb, cache._vb, self.scale, pages, ends,
                        cache._kt, cache._vt, cache.offset - cache._tl,
                        page_rows=self.ratio, tail_page=True)
        return rows(q, k, v, self.scale, pages, ends, page_rows=self.ratio,
                    tail_page=True)

    def _block_sparse_prefill(self, q, k, v, sel, offset, key_len, bs):
        """Prefill chunk with every query sparse: fold queries into 4-wide
        windows and walk each window's own page list (union of its queries'
        selected blocks plus the window's tail span) through the kq
        block-sparse FA kernel. The page lists take the widest union a
        window can have (its queries' blocks and the tail span, at most
        every block), so no host read stops the forward;
        ``GMLX_Q4_QSA_BS_STATIC_PAGES=0`` reads the widest one instead."""
        L = q.shape[2]
        r = self.ratio
        n_qt = L // r
        nb_total = (key_len + r - 1) // r
        topk = self.indexer.block_topk
        g = sel[0].astype(mx.int32).reshape(n_qt, r * topk)
        w4 = offset + mx.arange(n_qt, dtype=mx.int32) * r
        span = mx.stack(
            [w4 // r, mx.minimum((w4 + r) // r, nb_total - 1)], axis=1)
        srt = mx.sort(mx.concatenate([g, span], axis=1), axis=1)
        newv = mx.concatenate(
            [mx.ones((n_qt, 1), dtype=mx.bool_), srt[:, 1:] != srt[:, :-1]],
            axis=1)
        counts = newv.sum(axis=1).astype(mx.int32)
        if _bs_static_pages():
            max_p = min(r * topk + 2, nb_total)
        else:
            max_p = int(counts.max())  # host sync
        slot = mx.cumsum(newv.astype(mx.int32), axis=1) - 1
        pages = mx.put_along_axis(
            mx.full((n_qt, max_p), -1, dtype=mx.int32), slot, srt, axis=1)
        lut = mx.put_along_axis(
            mx.zeros((n_qt, nb_total), dtype=mx.int32), srt, slot, axis=1)
        pm = mx.zeros((n_qt, max_p), dtype=mx.uint16)
        selq = sel[0].astype(mx.int32).reshape(n_qt, r, topk)
        for qi in range(r):
            slots_q = mx.take_along_axis(lut, selq[:, qi], axis=1)
            pm = pm | mx.put_along_axis(
                mx.zeros((n_qt, max_p), dtype=mx.uint16), slots_q,
                mx.array(1 << qi, dtype=mx.uint16), axis=1)
        return bs(q, k, v, self.scale, pages, pm, counts, offset)

    def _split_causal(self, offset, L) -> int:
        """The queries of a window at ``offset`` that are still causal:
        those with at most block_topk complete blocks."""
        return min(L, max(0, self.ratio * (self.indexer.block_topk + 1)
                          - 1 - offset))

    def _split_rows_ok(self, q, k, v, offset, L) -> bool:
        """Whether a window that spans the causal to sparse boundary
        splits there with the paged-rows kernel on its sparse queries
        (``_split_regime_prefill``). ``GMLX_Q4_QSA_SPLIT_ROWS=0`` keeps
        the dense token mask where the block-sparse kernel does not take
        the layer's head grouping."""
        n = L - self._split_causal(offset, L)
        return (n > 16 and _qsa_split_rows()
                and self._rows_kernel(q, k, v, None, False, n) is not None)

    def _bool_mask_sparse_ok(self, q, k, v, n_sparse: int,
                             key_len: int) -> bool:
        """True when MLX bool-masked FlashAttention beats sdpa_paged_rows on
        all-sparse prefill queries (older kq builds without the 1-pass NAX
        bmask/paged_rows prefill kernels). ``GMLX_Q4_QSA_BOOL_MASK_MAX_K``
        overrides the ceiling (0 disables)."""
        from gmlx.envflags import env_int
        default_max = 0 if _kq_rows_has_bmask() else 6144
        max_k = env_int("GMLX_Q4_QSA_BOOL_MASK_MAX_K", default_max)
        if (max_k <= 0 or n_sparse < 256 or key_len > max_k
                or not _kq_rows_prefill()
                or mx.default_device().type != mx.DeviceType.gpu):
            return False
        r = self.ratio
        topk = self.indexer.block_topk
        if (r <= 0 or key_len // r > 2048 or key_len > 4 * topk * r
                or q.dtype not in (mx.bfloat16, mx.float16)
                or k.dtype != q.dtype or v.dtype != q.dtype):
            return False
        return True

    def _split_regime_prefill(self, q, k, v, sel, complete, offset, L,
                              key_len, bs, sel_offset: int = 0):
        """Mixed prefill window spanning the causal/sparse boundary
        (a query is sparse once its complete-block count exceeds
        block_topk): split the query axis exactly at the boundary and give
        each span its native path -- flash-causal SDPA for the causal
        prefix, the L<=8 gathered path for the (at most ratio-1) ragged
        queries up to the next 4-aligned window, and the block-sparse FA
        kernel for the aligned sparse tail. Where the paged-rows kernel
        serves the sparse queries it takes them all, at any alignment.
        Replaces the dense-masked SDPA fallback that materialized an
        [L, key_len] token mask for the whole window."""
        r = self.ratio
        c = self._split_causal(offset, L)
        s = min(L, -(-c // r) * r)
        sc = c - sel_offset
        ss = s - sel_offset
        outs = []
        if c > 0:
            outs.append(mx.fast.scaled_dot_product_attention(
                q[..., :c, :], k[..., :offset + c, :],
                v[..., :offset + c, :], scale=self.scale, mask="causal"))
        if self._bool_mask_sparse_ok(q, k, v, L - c, key_len):
            bm = _qsa_sparse_bool_mask(sel[:, sc:], offset + c, key_len, r)
            outs.append(mx.fast.scaled_dot_product_attention(
                q[..., c:, :], k, v, scale=self.scale, mask=bm))
            return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]
        rows = (self._rows_kernel(q, k, v, None, False, L - c)
                if L - c > 16 else None)
        if rows is not None:
            outs.append(self._rows_attention(
                q[..., c:, :], k, v, None, False, sel[:, sc:], complete[sc:],
                offset + c, L - c, rows))
            return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]
        if s > c:
            outs.append(self._gathered_attention(
                q[..., c:s, :], k, v, sel[:, sc:ss], complete[sc:ss],
                offset + c, s - c))
        if L > s:
            outs.append(self._block_sparse_prefill(
                q[..., s:, :], k, v, sel[:, ss:], offset + s, key_len, bs))
        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def _segmented_attention(self, q, cache, sel, complete, offset, L,
                             key_len, paged):
        """Decode / verify over a cache with rows in its tail, where the
        paged-rows kernel does not serve it (_rows_kernel): gather the
        selected rows from both segments in one dispatch, then attend over
        the compact copy. At L=1 the paged kernel walks it as consecutive
        pages, the same rows in the same order as ``_paged_attention``."""
        if paged is None or L != 1:
            return self._gathered_attention(
                q, None, None, sel, complete, offset, L,
                gather=cache.gather_kv, gather_sel=cache.gather_kv_sel,
                attend_sel=cache.attend_sel)
        B = q.shape[0]
        r = self.ratio
        rows = (sel[:, 0, :, None] * r + mx.arange(r)).reshape(B, -1)
        rows = rows.astype(mx.int32)
        rem = key_len % r
        if rem:
            tail = mx.arange(key_len - rem, key_len, dtype=mx.int32)
            rows = mx.concatenate(
                [rows, mx.broadcast_to(tail[None], (B, rem))], axis=-1)
        k_sel, v_sel = cache.gather_kv(rows)
        n_pages = -(-rows.shape[1] // r)
        pages = mx.broadcast_to(
            mx.arange(n_pages, dtype=mx.int32)[None, None],
            (B, self.num_key_value_heads, n_pages))
        return paged(q, k_sel, v_sel, self.scale, pages, tile_c=4)

    def _paged_attention(self, q, k, v, sel, key_len, paged):
        """Decode (L=1): kq page-gather sdpa straight over the KV cache
        with the selected 4-row blocks as pages -- no per-token K/V copy.
        The partial tail block is appended when present; a full tail
        contributes nothing in the gathered path and is omitted here."""
        B = q.shape[0]
        Hkv = k.shape[1]
        pages = sel[:, 0, :].astype(mx.int32)
        if key_len % self.ratio:
            tail = mx.full((B, 1), key_len // self.ratio, dtype=mx.int32)
            pages = mx.concatenate([pages, tail], axis=-1)
        pages = mx.broadcast_to(pages[:, None, :], (B, Hkv, pages.shape[-1]))
        return paged(q, k, v, self.scale, pages, tile_c=4)

    def _project(self, x: mx.array):
        """The layer's projections of ``x``: q (normed, not roped), the
        output gate, k (normed, not roped), v, and the raw indexer keys
        (None on a layer without an indexer)."""
        q, gate, k, v, ik = self._project_view(x)
        return q, gate.reshape(*x.shape[:2], -1), k, v, ik

    def _project_view(self, x: mx.array):
        """``_project`` with the gate where it sits in q_proj's rows,
        ``[B, L, H, D]``: an elementwise reader takes it in place, with no
        copy of it."""
        B, L, _ = x.shape
        H, Hkv, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        from gmlx.upstream.gdn_patches import kquant_multi_or

        lins = (self.q_proj, self.k_proj, self.v_proj)
        qkv = kquant_multi_or(lins, x, lambda left: [lin(x) for lin in left],
                              prefill=True, small_rows=(1, 16))
        qg, k, v = qkv if qkv is not None else (lin(x) for lin in lins)
        qg = qg.reshape(B, L, H, 2 * D)
        q, gate = mx.split(qg, 2, axis=-1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k.reshape(B, L, Hkv, D)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, Hkv, D).transpose(0, 2, 1, 3)
        ik = (_indexer_proj(self.indexer.k_proj, x) if "indexer" in self
              else None)
        return q, gate, k, v, ik

    def __call__(self, x: mx.array, mask=None, cache=None,
                 positions=None) -> mx.array:
        """``positions`` is the ``[3, B, L]`` mrope position block for this
        window (VLM loads); ``None`` takes the scalar-offset text path."""
        B, L, _ = x.shape
        q, gate, k, v, ik = self._project_view(x)
        # The sigmoid reads the gate in place in q_proj's rows: the values
        # of the reshaped gate's, without its copy.
        gate = mx.sigmoid(gate).reshape(B, L, -1)
        if isinstance(cache, BatchQSAKVCache):
            out = self._attend_rows(x, q, k, v, ik, cache, positions)
        else:
            out = self._attend(x, q, k, v, ik, mask, cache, positions)
        prof = _subprof_on(L)
        if prof:
            import time
            t0 = time.perf_counter()
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = self.o_proj(out * gate)
        if prof:
            _prof_mark("a.out", self._li, out, t0)
        return out

    def _attend_rows_batch_dense(self, x, q, k, v, ik, rows):
        """Batched dense decode/verify over B independent QSAKVCache rows in
        one kv_append_batch per stream + one qsa_batch_dense_attend dispatch.
        Returns None when any row is sparse or ineligible."""
        B, L, _ = x.shape
        if (self.training or L > 8 or self._rope_scaled is not None
                or mx.default_device().type != mx.DeviceType.gpu):
            return None
        import mlx_kquant as _kq
        append_b = getattr(_kq, "kv_append_batch", None)
        attend_b = getattr(_kq, "qsa_batch_dense_attend", None)
        if append_b is None or attend_b is None:
            return None
        from gmlx.cache import kv_append as _kva
        if not _kva.INPLACE:
            return None
        has_idx = "indexer" in self
        if has_idx and ik is None:
            return None
        ratio = self.ratio
        if (self.head_dim <= 0 or self.head_dim > 256
                or self.head_dim % 32 != 0
                or self.num_attention_heads <= 0
                or self.num_key_value_heads <= 0
                or self.num_attention_heads % self.num_key_value_heads != 0):
            return None
        topk = self.indexer.block_topk if has_idx else 0
        if has_idx and ratio <= 0:
            return None
        for r in rows:
            if (type(r) is not QSAKVCache or not isinstance(r.offset, int)
                    or r._kb is None or r._vb is None
                    or r._kb.shape[0] != 1 or r._vb.shape[0] != 1
                    or r.pos is not None or r._fence is not None):
                return None
            if has_idx and (r.offset + L) // ratio > topk:
                return None
        kdt = rows[0]._kb.dtype
        if kdt not in (mx.bfloat16, mx.float16):
            return None
        if q.dtype not in (mx.float32, kdt):
            return None
        for r in rows:
            if r._kb.dtype != kdt or r._vb.dtype != kdt:
                return None
        # Prepare each row's tail buffer (allocate or fold if needed).
        kts, vts, its, tls = [], [], [], []
        for r in rows:
            cap = r._tail_rows()
            if L > cap:
                return None
            if (r._kt is None or r._kt.shape[0] != 1 or r._kt.dtype != kdt):
                r._fold()
                idt = (ik.dtype if (ik is not None and r._ib is None)
                       else (r._ib.dtype if r._ib is not None else kdt))
                r._kt = mx.zeros((1, k.shape[1], cap, k.shape[3]), kdt)
                r._vt = mx.zeros((1, v.shape[1], cap, v.shape[3]), kdt)
                r._it = (mx.zeros((1, cap, ik.shape[2]), idt)
                         if has_idx else None)
                r._tail_own = (id(r), r._kt, r._vt, r._it)
                r._tail_hw = 0
            if r._tl + L > cap:
                r._fold()
            own = getattr(r, "_tail_own", None)
            if (own is None or own[0] != id(r) or own[1] is not r._kt
                    or own[2] is not r._vt or own[3] is not r._it
                    or getattr(r, "_tail_hw", None) != r._tl):
                return None
            kts.append(r._kt)
            vts.append(r._vt)
            if has_idx:
                if r._it is None or r._it.dtype != rows[0]._it.dtype:
                    return None
                its.append(r._it)
            tls.append(r._tl)
        if L <= 16 and q.dtype == mx.float32 and _attn_q16():
            q = q.astype(kdt)
        k_in = k if k.dtype == kdt else k.astype(kdt)
        v_in = v if v.dtype == kdt else v.astype(kdt)
        new_kts = append_b(kts, k_in, tls)
        new_vts = append_b(vts, v_in, tls)
        new_its = None
        if has_idx:
            idt = its[0].dtype
            i_in = ik if ik.dtype == idt else ik.astype(idt)
            its4 = [it.reshape(1, 1, it.shape[1], it.shape[2]) for it in its]
            new_its4 = append_b(its4, i_in.reshape(B, 1, L, -1), tls)
            new_its = [it4.reshape(it.shape) for it4, it in zip(new_its4, its)]
        kbs, vbs, bls, lens = [], [], [], []
        for idx_r, r in enumerate(rows):
            tl = tls[idx_r] + L
            r._kt = new_kts[idx_r]
            r._vt = new_vts[idx_r]
            if new_its is not None:
                r._it = new_its[idx_r]
            r._tail_own = (id(r), r._kt, r._vt, r._it)
            r._tail_hw = tl
            r._tl = tl
            r.offset += L
            kbs.append(r._kb)
            vbs.append(r._vb)
            bls.append(r.offset - tl)
            lens.append(r.offset)
        return attend_b(
            q, kbs, new_kts, vbs, new_vts, bls, lens, self.scale,
            causal=(L > 1))

    def _attend_rows_batch_sparse(self, x, q, k, v, ik, rows, offs):
        """Batched sparse decode/verify over B independent QSAKVCache rows in
        three kv_append_batch calls, one concurrent qsa_batch_sparse_select and
        one concurrent qsa_batch_sparse_attend. Returns None when any row is
        still dense or ineligible."""
        B, L, _ = x.shape
        fns = _kq_batch_sparse()
        if (fns is None or self.training or B <= 0 or L <= 0 or L > 8
                or len(rows) != B or len({id(r) for r in rows}) != B
                or self._rope_scaled is not None
                or "indexer" not in self or ik is None):
            return None
        from gmlx.cache import kv_append as _kva
        if not _kva.INPLACE:
            return None
        append_b, select_b, attend_b = fns
        idx = self.indexer
        ratio = self.ratio
        topk = idx.block_topk
        if (self.head_dim <= 0 or self.head_dim > 256
                or self.head_dim % 32 != 0
                or self.num_attention_heads <= 0
                or self.num_key_value_heads <= 0
                or self.num_attention_heads % self.num_key_value_heads != 0
                or ratio <= 0 or topk not in (511, 512, 2048)
                or idx.n_heads not in (4, 16, 32, 64)
                or idx.head_dim != 128 or idx._rope_scaled is not None):
            return None
        if (k.ndim != 4 or v.ndim != 4 or ik.ndim != 3
                or k.shape != (B, self.num_key_value_heads, L, self.head_dim)
                or v.shape != k.shape
                or ik.shape != (B, L, idx.head_dim)):
            return None
        half = (mx.bfloat16, mx.float16)
        r0 = rows[0]
        if (type(r0) is not QSAKVCache or r0._kb is None or r0._vb is None
                or r0._ib is None):
            return None
        kdt = r0._kb.dtype
        idt0 = r0._ib.dtype
        if kdt not in half or q.dtype not in (mx.float32, kdt):
            return None
        sdt = (idt0 if idt0 in half
               else (x.dtype if x.dtype in half else None))
        if sdt is None:
            return None
        # Phase 1: read-only validation over every row so a later guard never
        # leaves earlier rows mutated.
        need_fresh: list[bool] = []
        caps: list[int] = []
        for r in rows:
            if (type(r) is not QSAKVCache or not isinstance(r.offset, int)
                    or r.ratio != ratio
                    or r._kb is None or r._vb is None or r._ib is None
                    or r._kb.ndim != 4 or r._vb.ndim != 4 or r._ib.ndim != 3
                    or r._kb.shape != r._vb.shape
                    or r._kb.shape[0] != 1
                    or r._kb.shape[1] != self.num_key_value_heads
                    or r._kb.shape[3] != self.head_dim
                    or r._ib.shape[0] != 1
                    or r._ib.shape[2] != idx.head_dim
                    or r._kb.dtype != kdt or r._vb.dtype != kdt
                    or r._ib.dtype != idt0
                    or r._tl < 0 or r._tl > r.offset
                    or (r.offset - r._tl) > r._kb.shape[2]
                    or (r.offset - r._tl) > r._ib.shape[1]
                    or r.pos is not None or r._fence is not None):
                return None
            # Every query in the window must already be past the sparse cut.
            if (r.offset + 1) // ratio <= topk:
                return None
            cap = r._tail_rows()
            if L > cap:
                return None
            tail_valid = (
                r._kt is not None and r._vt is not None and r._it is not None
                and r._kt.ndim == 4 and r._vt.ndim == 4 and r._it.ndim == 3
                and r._kt.shape == (1, k.shape[1], r._kt.shape[2], k.shape[3])
                and r._vt.shape == r._kt.shape
                and r._it.shape == (1, r._kt.shape[2], idx.head_dim)
                and r._kt.dtype == kdt and r._vt.dtype == kdt
                and r._it.dtype == idt0)
            if r._tl > 0 and not tail_valid:
                return None
            if tail_valid and r._tl + L <= r._kt.shape[2]:
                own = getattr(r, "_tail_own", None)
                if (own is None or own[0] != id(r) or own[1] is not r._kt
                        or own[2] is not r._vt or own[3] is not r._it
                        or getattr(r, "_tail_hw", None) != r._tl):
                    return None
                need_fresh.append(False)
            else:
                # Either no tail yet or r._tl + L exceeds current tail capacity.
                # Phase 2 folds any live tail into base and allocates fresh
                # tail buffers so _fold()'s lazy reads never alias append_b.
                need_fresh.append(True)
            caps.append(cap)
        # Phase 2: mutate only after every row passed validation.
        kts, vts, its, tls = [], [], [], []
        for r, fresh, cap in zip(rows, need_fresh, caps):
            if fresh:
                if r._tl:
                    r._fold()
                r._kt = mx.zeros((1, k.shape[1], cap, k.shape[3]), kdt)
                r._vt = mx.zeros((1, v.shape[1], cap, v.shape[3]), kdt)
                r._it = mx.zeros((1, cap, idx.head_dim), idt0)
                r._tail_own = (id(r), r._kt, r._vt, r._it)
                r._tail_hw = 0
            kts.append(r._kt)
            vts.append(r._vt)
            its.append(r._it)
            tls.append(r._tl)
        if L <= 16 and q.dtype == mx.float32 and _attn_q16():
            q = q.astype(kdt)
        q_offs = [r.offset for r in rows]
        k_in = k if k.dtype == kdt else k.astype(kdt)
        v_in = v if v.dtype == kdt else v.astype(kdt)
        idt = its[0].dtype
        i_in = ik if ik.dtype == idt else ik.astype(idt)
        new_kts = append_b(kts, k_in, tls)
        new_vts = append_b(vts, v_in, tls)
        its4 = [it.reshape(1, 1, it.shape[1], it.shape[2]) for it in its]
        new_its4 = append_b(its4, i_in.reshape(B, 1, L, -1), tls)
        new_its = [it4.reshape(it.shape) for it4, it in zip(new_its4, its)]
        kbs, vbs, bls, lens = [], [], [], []
        bbs, bts = [], []
        empty_bt = mx.zeros((1, 0, idx.head_dim), dtype=sdt)
        for idx_r, r in enumerate(rows):
            tl = tls[idx_r] + L
            r._kt = new_kts[idx_r]
            r._vt = new_vts[idx_r]
            r._it = new_its[idx_r]
            r._tail_own = (id(r), r._kt, r._vt, r._it)
            r._tail_hw = tl
            r._tl = tl
            r.offset += L
            kbs.append(r._kb)
            vbs.append(r._vb)
            bls.append(r.offset - tl)
            lens.append(r.offset)
            bb, bt = r.block_segments(r.offset // ratio, idx.finish_blocks)
            bbs.append(bb if bb.dtype == sdt else bb.astype(sdt))
            if bt is None:
                bts.append(empty_bt)
            else:
                bts.append(bt if bt.dtype == sdt else bt.astype(sdt))
        iq = _indexer_proj_rows(idx.q_proj, x) if L == 1 else None
        if iq is None:
            iq = _indexer_proj(idx.q_proj, x)
        q_idx = idx.q_norm(
            iq.reshape(B, L, idx.n_heads, idx.head_dim)).transpose(0, 2, 1, 3)
        q_idx = idx._rope(q_idx, offs).astype(sdt)
        w = _kq_score_weights(B, L, idx.n_heads, idx.head_dim, sdt)
        pages = mx.stop_gradient(
            select_b(q_idx, bbs, bts, w, q_offs, ratio, topk))
        return attend_b(
            q, kbs, new_kts, vbs, new_vts, bls, lens, pages, self.scale,
            page_rows=ratio, tail_page=True, causal=(L > 1))

    def _attend_rows_paged_batch_dense(self, x, q, k, v, ik, cache):
        """Batched dense decode/verify over a PagedBatchQSAKVCache using one
        kv_pool_append and one qsa_batch_dense_attend_pool dispatch."""
        B, L, _ = x.shape
        rows = cache.rows
        if (self.training or B <= 0 or L <= 0 or L > 8
                or len(rows) != B or len({id(r) for r in rows}) != B
                or self._rope_scaled is not None
                or "indexer" not in self or ik is None):
            return None
        import mlx_kquant as _kq
        attend_p = getattr(_kq, "qsa_batch_dense_attend_pool", None)
        if attend_p is None:
            return None
        ratio = self.ratio
        topk = self.indexer.block_topk
        if (self.head_dim <= 0 or self.head_dim > 256
                or self.head_dim % 32 != 0
                or self.num_attention_heads <= 0
                or self.num_key_value_heads <= 0
                or self.num_attention_heads % self.num_key_value_heads != 0
                or ratio <= 0):
            return None
        half = (mx.bfloat16, mx.float16)
        streams = cache.pool.layer_streams(cache.layer_idx)
        if streams is not None:
            if len(streams) != 5:
                return None
            kdt = streams[0].dtype
            if kdt not in half or streams[1].dtype != kdt:
                return None
        else:
            kdt = k.dtype
            if kdt not in half or v.dtype != kdt:
                return None
        if q.dtype not in (mx.float32, kdt):
            return None
        for r in rows:
            if (not getattr(r, "is_paged_qsa", False)
                    or getattr(r, "_has_pos", False)
                    or getattr(getattr(r, "lease", None), "_pending_qsa_has_pos", False)
                    or r.pool is not cache.pool
                    or r.layer_idx != cache.layer_idx
                    or r.ratio != ratio
                    or not isinstance(r.offset, int)):
                return None
            eff_off = r.offset
            if (
                eff_off == 0
                and not r.lease.admitted
                and r.layer_idx not in r.lease._pending_attached_layers
            ):
                eff_off = max(eff_off, int(r.lease.pending_len))
            if (eff_off + L) // ratio > topk:
                return None
        if len({id(r.lease) for r in rows}) != B:
            return None
        if not cache.append_batch_qsa(k, v, ik):
            return None
        if L <= 16 and q.dtype == mx.float32 and _attn_q16():
            q = q.astype(kdt)
        pool_ref, max_kv = cache.make_pool_ref(stream_indices=(0, 1))
        return attend_p(
            q, pool_ref, self.scale, causal=(L > 1),
            k_stream_idx=0, v_stream_idx=1, max_kv_len=max_kv)

    def _attend_rows_paged_batch_sparse(self, x, q, k, v, ik, cache, offs):
        """Batched sparse decode/verify over a PagedBatchQSAKVCache using one
        kv_pool_append, one qsa_batch_sparse_select_pool, and one
        qsa_batch_sparse_attend_pool dispatch."""
        B, L, _ = x.shape
        rows = cache.rows
        if (self.training or B <= 0 or L <= 0 or L > 8
                or len(rows) != B or len({id(r) for r in rows}) != B
                or self._rope_scaled is not None
                or "indexer" not in self or ik is None):
            return None
        import mlx_kquant as _kq
        select_p = getattr(_kq, "qsa_batch_sparse_select_pool", None)
        attend_p = getattr(_kq, "qsa_batch_sparse_attend_pool", None)
        if select_p is None or attend_p is None:
            return None
        idx = self.indexer
        ratio = self.ratio
        topk = idx.block_topk
        if (self.head_dim <= 0 or self.head_dim > 256
                or self.head_dim % 32 != 0
                or self.num_attention_heads <= 0
                or self.num_key_value_heads <= 0
                or self.num_attention_heads % self.num_key_value_heads != 0
                or ratio <= 0 or topk not in (511, 512, 2048)
                or idx.n_heads not in (4, 8, 16, 32, 64)
                or idx.head_dim != 128 or idx._rope_scaled is not None):
            return None
        if (k.ndim != 4 or v.ndim != 4 or ik.ndim != 3
                or k.shape != (B, self.num_key_value_heads, L, self.head_dim)
                or v.shape != k.shape
                or ik.shape != (B, L, idx.head_dim)):
            return None
        half = (mx.bfloat16, mx.float16)
        streams = cache.pool.layer_streams(cache.layer_idx)
        if streams is None or len(streams) != 5:
            return None
        kdt = streams[0].dtype
        blk_dt = streams[3].dtype
        if (kdt not in half or streams[1].dtype != kdt
                or blk_dt not in half or q.dtype not in (mx.float32, kdt)):
            return None
        q_offs = []
        for r in rows:
            if (not getattr(r, "is_paged_qsa", False)
                    or getattr(r, "_has_pos", False)
                    or getattr(getattr(r, "lease", None), "_pending_qsa_has_pos", False)
                    or r.pool is not cache.pool
                    or r.layer_idx != cache.layer_idx
                    or r.ratio != ratio
                    or not isinstance(r.offset, int)
                    or (r.offset + 1) // ratio <= topk):
                return None
            q_offs.append(int(r.offset))
        if len({id(r.lease) for r in rows}) != B:
            return None
        if not cache.append_batch_qsa(k, v, ik, check_blocks=True):
            return None
        q_offs = [int(r.offset) - L for r in rows]
        offs = mx.array(q_offs, dtype=mx.int32)
        if L <= 16 and q.dtype == mx.float32 and _attn_q16():
            q = q.astype(kdt)
        if not cache.finish_batch_blocks(idx.finish_blocks):
            # Rows are already appended; compute attention per row without
            # re-appending.
            outs = []
            for bi, r in enumerate(rows):
                s = slice(bi, bi + 1)
                off_b = q_offs[bi]
                sel_b, comp_b = idx.select(
                    x[s], None, r, off_b, pos_all=None,
                    selector=self._mrope_selector, key_len=r.offset)
                kr, vr = r.kv_full()
                outs.append(self._gathered_attention(
                    q[s], kr, vr, sel_b, comp_b, off_b, L))
            return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        iq = _indexer_proj_rows(idx.q_proj, x) if L == 1 else None
        if iq is None:
            iq = _indexer_proj(idx.q_proj, x)
        q_idx = idx.q_norm(
            iq.reshape(B, L, idx.n_heads, idx.head_dim)).transpose(0, 2, 1, 3)
        q_idx = idx._rope(q_idx, offs).astype(blk_dt)
        w = _kq_score_weights(B, L, idx.n_heads, idx.head_dim, blk_dt)
        blk_lens = [(int(r.offset) // ratio) * ratio for r in rows]
        blk_pool_ref, blk_max_kv = cache.make_pool_ref(
            stream_indices=(3,), lengths=blk_lens
        )
        pages = mx.stop_gradient(
            select_p(
                q_idx, blk_pool_ref, w, q_offs, ratio, topk,
                stream_idx=0, max_kv_len=blk_max_kv,
            )
        )
        kv_pool_ref, kv_max_kv = cache.make_pool_ref(stream_indices=(0, 1))
        return attend_p(
            q, kv_pool_ref, pages, self.scale,
            page_rows=ratio, tail_page=True, causal=(L > 1),
            k_stream_idx=0, v_stream_idx=1, max_kv_len=kv_max_kv)

    def _attend_rows(self, x, q, k, v, ik, cache, positions) -> mx.array:
        """A decode batch on a BatchQSAKVCache: each row's attention is the
        single-row path on that row's slice of the projections, over the
        row's own cache with the row's own mask, so it computes what the
        row alone computes. The model's batch mask is not read."""
        rows = cache.rows
        if len(rows) != x.shape[0]:
            raise ValueError(
                f"BatchQSAKVCache holds {len(rows)} rows for a batch of "
                f"{x.shape[0]}")
        for r in rows:
            if hasattr(r, "sync_pending_offset"):
                r.sync_pending_offset()
        L = x.shape[1]
        lpad = getattr(cache, "_prefill_left_pad", None)
        if lpad is not None and any(p > 0 for p in lpad):
            # Left-padded batched prefill: each row attends only its own real
            # tokens starting at RoPE offset 0 so zero padding enters QSAKVCache.
            is_pqsa = bool(getattr(cache, "is_paged_qsa", False))
            writing_rows = [
                (i, row, min(lpad[i], L))
                for i, row in enumerate(rows)
                if min(lpad[i], L) < L
            ]
            if is_pqsa and writing_rows and ik is not None:
                cur_stream = mx.default_stream(mx.default_device())
                for i, row, drop in writing_rows:
                    if getattr(row, "is_paged_qsa", False):
                        s_i = slice(i, i + 1)
                        t_s = slice(drop, L)
                        row._prepare_row_for_append(
                            k[s_i, :, t_s],
                            v[s_i, :, t_s],
                            ik[s_i, t_s],
                            cur_stream,
                            need_pos=(positions is not None),
                            check_blocks=("indexer" in self),
                        )
            n_ed = 0
            n_bd = 0
            prev_deps = []
            k_in = k
            v_in = v
            ik_in = ik
            pos_in = positions
            if is_pqsa and writing_rows and ik is not None:
                ed_list = getattr(cache, "_extra_deps", None) or []
                bd_list = getattr(cache, "_batch_deps", None) or []
                n_ed = len(ed_list)
                n_bd = len(bd_list)
                prev_deps = [*ed_list, *bd_list]
                if prev_deps:
                    k_in = mx.depends(k, prev_deps)
                    v_in = mx.depends(v, prev_deps)
                    ik_in = mx.depends(ik, prev_deps)
                    if positions is not None:
                        pos_in = mx.depends(positions, prev_deps)
                    else:
                        for i, row in enumerate(rows):
                            if (
                                min(lpad[i], L) < L
                                and getattr(row, "is_paged_qsa", False)
                                and (
                                    getattr(row, "_has_pos", False)
                                    or getattr(
                                        getattr(row, "lease", None),
                                        "_pending_qsa_has_pos",
                                        False,
                                    )
                                )
                            ):
                                row_ed = object.__getattribute__(row, "_extra_deps")
                                seen_r = {id(a) for a in row_ed}
                                for dep in prev_deps:
                                    if id(dep) not in seen_r:
                                        row_ed.append(dep)
                                        seen_r.add(id(dep))
            H, D = self.num_attention_heads, self.head_dim
            new_lpad = [p - min(p, L) for p in lpad]
            outs = []
            skipped_rows = []
            for i, row in enumerate(rows):
                drop = min(lpad[i], L)
                if drop >= L:
                    skipped_rows.append(row)
                    outs.append(mx.zeros((1, H, L, D), dtype=q.dtype))
                    continue
                s_i = slice(i, i + 1)
                t_s = slice(drop, L)
                xi = x[s_i, t_s]
                out_i = self._attend(
                    xi, q[s_i, :, t_s], k_in[s_i, :, t_s], v_in[s_i, :, t_s],
                    None if ik_in is None else ik_in[s_i, t_s],
                    create_attention_mask(xi, row), row,
                    None if pos_in is None else pos_in[:, s_i, t_s],
                    roped=False, iq=None)
                if drop > 0:
                    pad_z = mx.zeros((1, H, drop, D), dtype=out_i.dtype)
                    out_i = mx.concatenate([pad_z, out_i], axis=2)
                outs.append(out_i)
            lpad[:] = new_lpad
            if is_pqsa and writing_rows and ik is not None:
                if prev_deps:
                    for row in skipped_rows:
                        if callable(getattr(row, "note_extra_deps", None)):
                            row.note_extra_deps(prev_deps)
                if n_ed:
                    del cache._extra_deps[:n_ed]
                if n_bd:
                    del cache._batch_deps[:n_bd]
            if not any(p > 0 for p in lpad):
                cache._prefill_left_pad = None
            return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        roped = False
        if (positions is None and self._rope_scaled is None
                and all(isinstance(r.offset, int) for r in rows)):
            # One rope and one cast for every row: the same values the
            # row loop computes (a per-row offset rope is bit for bit the
            # single-row one).
            offs = mx.array([r.offset for r in rows], dtype=mx.int32)
            q, k = self._rope(q, offs), self._rope(k, offs)
            roped = True
            k, v, ik = _rows_cache_dtypes(rows, k, v, ik)
            if not _subprof_on(x.shape[1]):
                if getattr(cache, "is_paged_qsa", False):
                    fast = self._attend_rows_paged_batch_dense(
                        x, q, k, v, ik, cache)
                    if fast is not None:
                        return fast
                    fast = self._attend_rows_paged_batch_sparse(
                        x, q, k, v, ik, cache, offs)
                    if fast is not None:
                        return fast
                else:
                    fast = self._attend_rows_batch_dense(x, q, k, v, ik, rows)
                    if fast is not None:
                        return fast
                    fast = self._attend_rows_batch_sparse(
                        x, q, k, v, ik, rows, offs)
                    if fast is not None:
                        return fast
        # One indexer query projection for every row, bit for bit the
        # row's own (skipped when every row is below the sparse boundary).
        L = x.shape[1]
        need_iq = ("indexer" in self and (
            self.ratio <= 0 or any(
                not isinstance(r.offset, int)
                or (r.offset + L) // self.ratio > self.indexer.block_topk
                for r in rows)))
        iq = _indexer_proj_rows(self.indexer.q_proj, x) if need_iq else None
        is_pqsa_tail = bool(getattr(cache, "is_paged_qsa", False)) and L > 0
        if is_pqsa_tail and ik is not None:
            cur_stream = mx.default_stream(mx.default_device())
            for i, row in enumerate(rows):
                if getattr(row, "is_paged_qsa", False):
                    s = slice(i, i + 1)
                    row._prepare_row_for_append(
                        k[s],
                        v[s],
                        ik[s],
                        cur_stream,
                        need_pos=(positions is not None),
                        check_blocks=("indexer" in self),
                    )
        n_ed_tail = 0
        n_bd_tail = 0
        k_tail = k
        v_tail = v
        ik_tail = ik
        pos_tail = positions
        if is_pqsa_tail and ik is not None:
            ed_list = getattr(cache, "_extra_deps", None) or []
            bd_list = getattr(cache, "_batch_deps", None) or []
            n_ed_tail = len(ed_list)
            n_bd_tail = len(bd_list)
            prev_deps = [*ed_list, *bd_list]
            if prev_deps:
                k_tail = mx.depends(k, prev_deps)
                v_tail = mx.depends(v, prev_deps)
                ik_tail = mx.depends(ik, prev_deps)
                if positions is not None:
                    pos_tail = mx.depends(positions, prev_deps)
                else:
                    for row in rows:
                        if getattr(row, "is_paged_qsa", False) and (
                            getattr(row, "_has_pos", False)
                            or getattr(
                                getattr(row, "lease", None),
                                "_pending_qsa_has_pos",
                                False,
                            )
                        ):
                            row_ed = object.__getattribute__(row, "_extra_deps")
                            seen_r = {id(a) for a in row_ed}
                            for dep in prev_deps:
                                if id(dep) not in seen_r:
                                    row_ed.append(dep)
                                    seen_r.add(id(dep))
        outs = []
        for i, row in enumerate(rows):
            s = slice(i, i + 1)
            xi = x[s]
            outs.append(self._attend(
                xi, q[s], k_tail[s], v_tail[s],
                None if ik_tail is None else ik_tail[s],
                create_attention_mask(xi, row), row,
                None if pos_tail is None else pos_tail[:, s],
                roped=roped, iq=None if iq is None else iq[s]))
        if is_pqsa_tail and ik is not None:
            if n_ed_tail:
                del cache._extra_deps[:n_ed_tail]
            if n_bd_tail:
                del cache._batch_deps[:n_bd_tail]
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)

    def _attend(self, x, q, k, v, ik, mask, cache, positions,
                roped=False, iq=None) -> mx.array:
        """Rope, the cache append, the block selection and the attention
        core over one cache: ``[B, H, L, D]``. ``x`` is the layer input the
        indexer queries project from. ``roped``: q and k come roped.
        ``iq``: the indexer query projection of ``x``, when computed."""
        B, L, _ = x.shape
        H, Hkv, D = self.num_attention_heads, self.num_key_value_heads, self.head_dim
        if cache is not None and hasattr(cache, "sync_pending_offset"):
            cache.sync_pending_offset()
        offset = cache.offset if cache is not None else 0
        cos = sin = None
        if positions is not None:
            cos, sin = _mrope_cos_sin(positions, self.rotary_dims,
                                      self.rope_theta, self._mrope_selector,
                                      self._rope_scaled)
            q = _apply_rope_cos_sin(q, cos, sin, self.rotary_dims)
            k = _apply_rope_cos_sin(k, cos, sin, self.rotary_dims)
        elif not roped:
            q = self._rope(q, offset)
            k = self._rope(k, offset)
        if L <= 16 and q.dtype == mx.float32 and _attn_q16():
            kb_dt = None
            if cache is not None and getattr(cache, "is_paged_qsa", False):
                streams = cache.pool.layer_streams(cache.layer_idx)
                if streams is not None and len(streams) >= 1:
                    kb_dt = streams[0].dtype
            elif (kb := getattr(cache, "_kb", None)) is not None:
                kb_dt = kb.dtype
            if kb_dt in (mx.bfloat16, mx.float16):
                # The cache holds K and V in 16 bits; a 16-bit query takes the
                # paged kernels.
                q = q.astype(kb_dt)

        prof = _subprof_on(L)
        if prof:
            import time
            t0 = _prof_mark("a.proj", self._li, (q, k, v),
                            time.perf_counter())
        selection = None
        sel_offset = 0
        seg = False
        split_paged = False
        if "indexer" in self:
            if cache is not None and hasattr(cache, "update_and_fetch_qsa"):
                seg = cache.append_qsa(k, v, ik, pos=positions)
                split_paged = (
                    not seg
                    and getattr(cache, "is_paged_qsa", False)
                    and not cache.lease.single_run
                    and B == 1
                    and L <= 8
                    and not isinstance(mask, mx.array)
                )
                if prof:
                    t0 = _prof_mark(
                        "a.cache", self._li,
                        cache.pool_eval_arrays()
                        if getattr(cache, "is_paged_qsa", False)
                        else ((cache._kt, cache._vt, cache._it) if seg
                              else (cache._kb, cache._vb, cache._ib)), t0)
                if not seg and not split_paged:
                    k, v = cache.kv_full()
                # Mixed causal/sparse prefill: slice off the causal prefix
                # ahead of indexer query projection and top-k when the
                # attention core will split at `c`.
                if (not seg and not split_paged and not self.training
                        and B == 1 and L > 8
                        and isinstance(offset, int)
                        and not isinstance(mask, mx.array)
                        and (c_cut := self._split_causal(offset, L)) > 0
                        and c_cut < L):
                    can_bs = (
                        offset % 4 == 0 and self.ratio == 4 and D == 256
                        and H == 12 * Hkv
                        and q.dtype in (mx.bfloat16, mx.float16)
                        and (L % 4 == 0
                             or (offset + (L - L % 4) + 1) // self.ratio
                             > self.indexer.block_topk)
                        and _kq_bs_prefill() is not None)
                    if can_bs or self._split_rows_ok(q, k, v, offset, L):
                        sel_offset = c_cut
                if sel_offset > 0:
                    selection = self.indexer.select(
                        x[:, sel_offset:], None, cache, offset + sel_offset,
                        cos=None if cos is None else cos[:, sel_offset:],
                        sin=None if sin is None else sin[:, sel_offset:],
                        pos_all=cache.pos, selector=self._mrope_selector,
                        key_len=cache.offset,
                        qp=None if iq is None else iq[:, sel_offset:])
                else:
                    selection = self.indexer.select(
                        x, None, cache, offset, cos=cos, sin=sin,
                        pos_all=cache.pos, selector=self._mrope_selector,
                        key_len=cache.offset, qp=iq)
            elif cache is not None:
                k, v = cache.update_and_fetch(k, v)
            else:
                if (not self.training and B == 1 and L > 8
                        and not isinstance(mask, mx.array)
                        and (c_cut := self._split_causal(0, L)) > 0
                        and c_cut < L):
                    can_bs = (
                        self.ratio == 4 and D == 256 and H == 12 * Hkv
                        and q.dtype in (mx.bfloat16, mx.float16)
                        and (L % 4 == 0
                             or ((L - L % 4) + 1) // self.ratio
                             > self.indexer.block_topk)
                        and _kq_bs_prefill() is not None)
                    if can_bs or self._split_rows_ok(q, k, v, 0, L):
                        sel_offset = c_cut
                if sel_offset > 0:
                    selection = self.indexer.select(
                        x[:, sel_offset:], ik, None, sel_offset,
                        cos=None if cos is None else cos[:, sel_offset:],
                        sin=None if sin is None else sin[:, sel_offset:],
                        pos_all=(positions.astype(mx.int32)
                                 if positions is not None else None),
                        selector=self._mrope_selector, key_len=L)
                else:
                    selection = self.indexer.select(
                        x, ik, None, 0, cos=cos, sin=sin,
                        pos_all=(positions.astype(mx.int32)
                                 if positions is not None else None),
                        selector=self._mrope_selector)
        elif cache is not None:
            k, v = cache.update_and_fetch(k, v)

        if selection is None:
            out = None
            if (mask is None
                    and q.dtype in (mx.float32, mx.bfloat16, mx.float16)
                    and (attend := getattr(cache, "attend_all",
                                           None)) is not None):
                # A decode row below the sparse boundary: every cache row,
                # read in place. A wider block has a mask.
                out = attend(q, self.scale)
            if (out is None and split_paged and not self.training
                    and cache is not None
                    and D <= 256 and D % 32 == 0 and H % Hkv == 0):
                import mlx_kquant as _kq_m
                attend_dp = getattr(_kq_m, "qsa_batch_dense_attend_pool", None)
                streams_p = cache.pool.layer_streams(cache.layer_idx)
                if (attend_dp is not None and streams_p is not None
                        and len(streams_p) == 5
                        and streams_p[0].dtype in (mx.bfloat16, mx.float16)
                        and streams_p[1].dtype == streams_p[0].dtype
                        and q.dtype in (mx.float32, streams_p[0].dtype)):
                    pool_ref, max_kv = cache.pool.make_sdpa_pool_ref(
                        [cache.lease], cache.layer_idx, [cache.offset],
                        stream_indices=(0, 1))
                    out = attend_dp(
                        q, pool_ref, self.scale, causal=(L > 1),
                        k_stream_idx=0, v_stream_idx=1, max_kv_len=max_kv)
            if out is None:
                if seg or split_paged:
                    k, v = cache.kv_full()
                out = _causal_rows_sdpa(q, k, v, cache, self.scale, mask)
        else:
            sel, complete = selection
            key_len = cache.offset if (seg or split_paged) else k.shape[2]
            all_sparse = (offset + 1) // self.ratio > self.indexer.block_topk
            # the kq sparse kernels have no backward: a training forward
            # takes the token-mask branch
            kern = not (self.training and cache is None)
            out_sp = None
            if (split_paged and kern and all_sparse and cache is not None
                    and D <= 256 and D % 32 == 0 and H % Hkv == 0):
                import mlx_kquant as _kq_m
                attend_sp = getattr(_kq_m, "qsa_batch_sparse_attend_pool", None)
                streams_p = cache.pool.layer_streams(cache.layer_idx)
                if (attend_sp is not None and streams_p is not None
                        and len(streams_p) == 5
                        and streams_p[0].dtype in (mx.bfloat16, mx.float16)
                        and streams_p[1].dtype == streams_p[0].dtype
                        and q.dtype in (mx.float32, streams_p[0].dtype)):
                    pool_ref, max_kv = cache.pool.make_sdpa_pool_ref(
                        [cache.lease], cache.layer_idx, [cache.offset],
                        stream_indices=(0, 1))
                    out_sp = attend_sp(
                        q, pool_ref, sel.astype(mx.int32), self.scale,
                        page_rows=self.ratio, tail_page=True,
                        causal=(L > 1), k_stream_idx=0, v_stream_idx=1,
                        max_kv_len=max_kv)
            if out_sp is not None:
                out = out_sp
            else:
                if split_paged:
                    k, v = cache.kv_full()
                paged = _kq_paged() if (
                    kern and L == 1 and self.ratio == 4 and D == 256
                    and q.dtype in (mx.bfloat16, mx.float16)) else None
                seg_ok = (seg and kern and L <= 8 and all_sparse
                          and not isinstance(mask, mx.array))
                rows = self._rows_kernel(q, k, v, cache, seg, L) if (
                    kern and cache is not None and all_sparse
                    and not isinstance(mask, mx.array)) else None
                bm_sparse = (kern and all_sparse and isinstance(offset, int)
                             and not isinstance(mask, mx.array)
                             and not seg and self._bool_mask_sparse_ok(
                                 q, k, v, L, key_len))
                if seg and not seg_ok and rows is None:
                    k, v = cache.kv_full()
                    bm_sparse = (kern and all_sparse and isinstance(offset, int)
                                 and not isinstance(mask, mx.array)
                                 and self._bool_mask_sparse_ok(
                                     q, k, v, L, key_len))
                if bm_sparse:
                    bm = _qsa_sparse_bool_mask(sel, offset, key_len, self.ratio)
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=self.scale, mask=bm)
                elif rows is not None:
                    out = self._rows_attention(q, k, v, cache, seg, sel,
                                               complete, offset, L, rows)
                elif seg_ok:
                    out = self._segmented_attention(
                        q, cache, sel, complete, offset, L, key_len, paged)
                elif paged is not None and all_sparse and not isinstance(mask, mx.array):
                    out = self._paged_attention(q, k, v, sel, key_len, paged)
                elif kern and L <= 8 and all_sparse and not isinstance(mask, mx.array):
                    out = self._gathered_attention(q, k, v, sel, complete, offset, L)
                elif (kern and B == 1 and all_sparse and not isinstance(mask, mx.array)
                      and L % 4 == 0 and self.ratio == 4 and D == 256
                      and H == 12 * Hkv and q.dtype in (mx.bfloat16, mx.float16)
                      and (bs := _kq_bs_prefill()) is not None):
                    out = self._block_sparse_prefill(q, k, v, sel, offset,
                                                     key_len, bs)
                elif (kern and B == 1 and not all_sparse and L > 8
                      and not isinstance(mask, mx.array)
                      and offset % 4 == 0 and L % 4 == 0
                      and self.ratio == 4 and D == 256 and H == 12 * Hkv
                      and q.dtype in (mx.bfloat16, mx.float16)
                      and (bs := _kq_bs_prefill()) is not None):
                    out = self._split_regime_prefill(
                        q, k, v, sel, complete, offset, L, key_len, bs,
                        sel_offset=sel_offset)
                elif (kern and B == 1 and L > 8 and L % 4 != 0
                      and not isinstance(mask, mx.array)
                      and (all_sparse or offset % 4 == 0)
                      and self.ratio == 4 and D == 256 and H == 12 * Hkv
                      and q.dtype in (mx.bfloat16, mx.float16)
                      and (offset + (L - L % 4) + 1) // self.ratio
                      > self.indexer.block_topk
                      and (bs := _kq_bs_prefill()) is not None):
                    # Ragged window (serve one-shots whole prompts, so L rarely
                    # lands on a multiple of 4): 4-aligned head through the
                    # kernel paths, the <=3 tail queries through the gathered
                    # path. Without this the whole chunk pays the dense token
                    # mask.
                    Lh = L - L % 4
                    sh = Lh - sel_offset
                    if all_sparse:
                        head = self._block_sparse_prefill(
                            q[..., :Lh, :], k, v, sel[:, :Lh], offset,
                            key_len, bs)
                    else:
                        head = self._split_regime_prefill(
                            q[..., :Lh, :], k, v, sel[:, :sh], complete[:sh],
                            offset, Lh, key_len, bs, sel_offset=sel_offset)
                    tail = self._gathered_attention(
                        q[..., Lh:, :], k, v, sel[:, sh:], complete[sh:],
                        offset + Lh, L - Lh)
                    out = mx.concatenate([head, tail], axis=2)
                elif (kern and B == 1 and not all_sparse and L > 8
                      and not isinstance(mask, mx.array)
                      and self._split_rows_ok(q, k, v, offset, L)):
                    # A head grouping the block-sparse kernel does not take, on
                    # the paged-rows kernel.
                    out = self._split_regime_prefill(
                        q, k, v, sel, complete, offset, L, key_len, None,
                        sel_offset=sel_offset)
                else:
                    qsa = _qsa_token_mask(sel, complete, offset, L, key_len,
                                          self.ratio, self.indexer.block_topk)
                    if isinstance(mask, mx.array):
                        if mask.dtype == mx.bool_:
                            qsa = qsa & mask
                        else:
                            qsa = mask + mx.where(qsa, 0.0, -mx.inf).astype(mask.dtype)
                    if (self.training and cache is None
                            and env_bool("GMLX_TRAIN_BLOCKED_ATTN", True)):
                        # MLX's unfused backward keeps every layer's
                        # [B, H, L, L] softmax on the tape
                        out = blocked_attention(q, k, v, scale=self.scale,
                                                mask=qsa)
                    else:
                        out = mx.fast.scaled_dot_product_attention(
                            q, k, v, scale=self.scale, mask=qsa)
        if prof:
            _prof_mark("a.core", self._li, out, time.perf_counter())
        return out


# MoE (qwen3-next shape: router + SwitchGLU + sigmoid-gated shared expert)


# A step of 1 to 4 rows is faster with the shared expert's activation and
# product as one compiled op; 8 rows read the same and a prefill slower.
_SILU_MUL_ROWS = 4


@functools.partial(mx.compile, shapeless=True)
def _silu_mul(g, u):
    """``nn.silu(g) * u`` as one compiled op."""
    return (g * mx.sigmoid(g)) * u


@functools.lru_cache(maxsize=None)
def _silu_mul_lever() -> bool:
    from gmlx.envflags import env_bool
    return env_bool("GMLX_Q4_SILU_MUL", True)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x) -> mx.array:
        from gmlx.upstream.gdn_patches import kquant_multi_or

        gu = kquant_multi_or((self.gate_proj, self.up_proj), x,
                             lambda left: [lin(x) for lin in left], prefill=True,
                             small_rows=(1, 16))
        g, u = gu if gu is not None else (self.gate_proj(x), self.up_proj(x))
        if (g.size // g.shape[-1] <= _SILU_MUL_ROWS and not self.training
                and _silu_mul_lever()):
            return self.down_proj(_silu_mul(g, u))
        return self.down_proj(nn.silu(g) * u)


# A plain block on half-float expert stacks at up to _PLAIN_MOE_KERN_ROWS
# rows, as two dispatches behind the kq router: the gate and up matvecs of
# every routed slot and of the shared expert with the SiLU product, then
# the down matvecs with the score mix. Float32 sums, one round at each
# write. The stock ops run the block as five gathers and matmuls and a
# dozen small ops a layer.
_PLAIN_MOE_GLU_SRC = r"""
    const int K = int(x_shape[1]);
    const int N = int(gw_shape[1]);
    const int k = int(inds_shape[1]);
    const int lane = int(thread_index_in_simdgroup);
    const int n = int(threadgroup_position_in_grid.x);
    const int s = int(threadgroup_position_in_grid.y);
    const int t = int(threadgroup_position_in_grid.z);
    const device WT* gp;
    const device WT* up;
    if (s < k) {
        const size_t e = (size_t)inds[t * k + s];
        gp = gw + (e * N + n) * K;
        up = uw + (e * N + n) * K;
    } else {
        gp = sgw + (size_t)n * K;
        up = suw + (size_t)n * K;
    }
    gp += 4 * lane;
    up += 4 * lane;
    const device XT* xb = x + (size_t)t * K + 4 * lane;
    float g = 0.0f, u = 0.0f;
    const int iters = K / 128;
    for (int i = 0; i < iters; ++i) {
        const float4 xv = float4(*(const device vec<XT, 4>*)(xb + 128 * i));
        const float4 a = float4(*(const device vec<WT, 4>*)(gp + 128 * i));
        const float4 b = float4(*(const device vec<WT, 4>*)(up + 128 * i));
        g += dot(a, xv);
        u += dot(b, xv);
    }
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
        g += simd_shuffle_down(g, sn);
        u += simd_shuffle_down(u, sn);
    }
    if (lane == 0)
        h[((size_t)t * (k + 1) + s) * N + n] =
            HT((g / (1.0f + exp(-g))) * u);
"""
_PLAIN_MOE_DOWN_SRC = r"""
    const int N = int(h_shape[2]);
    const int S = int(h_shape[1]);
    const int k = S - 1;
    const int D = int(dw_shape[1]);
    const int lane = int(thread_index_in_simdgroup);
    const int d = int(threadgroup_position_in_grid.x);
    const int t = int(threadgroup_position_in_grid.y);
    const int iters = N / 128;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        const device WT* wp = (s < k)
            ? dw + ((size_t)inds[t * k + s] * D + d) * N
            : sdw + (size_t)d * N;
        wp += 4 * lane;
        const device HT* hp = h + ((size_t)t * S + s) * N + 4 * lane;
        float r = 0.0f;
        for (int i = 0; i < iters; ++i) {
            const float4 hv = float4(*(const device vec<HT, 4>*)(hp + 128 * i));
            const float4 wv = float4(*(const device vec<WT, 4>*)(wp + 128 * i));
            r += dot(wv, hv);
        }
        acc += scores[t * S + s] * r;
    }
    for (ushort sn = 16; sn >= 1; sn >>= 1)
        acc += simd_shuffle_down(acc, sn);
    if (lane == 0) y[(size_t)t * D + d] = HT(acc);
"""
# Rows the kernels take (0 keeps the stock ops).
_PLAIN_MOE_KERN_ROWS = max(0, env_int("GMLX_Q4_PLAIN_MOE_KERN_ROWS", 32))
_HALF = (mx.bfloat16, mx.float16)


@functools.lru_cache(maxsize=None)
def _plain_moe_kernels():
    return (
        mx.fast.metal_kernel(
            name="gmlx_q4_plain_moe_glu",
            input_names=["x", "gw", "uw", "sgw", "suw", "inds"],
            output_names=["h"], source=_PLAIN_MOE_GLU_SRC),
        mx.fast.metal_kernel(
            name="gmlx_q4_plain_moe_down",
            input_names=["h", "dw", "sdw", "inds", "scores"],
            output_names=["y"], source=_PLAIN_MOE_DOWN_SRC))


# At 1 to 32 rows a call, a row's router logits sum in oMLX's order on
# bfloat16 rows (router_one's lane form), where the file's rows are
# bfloat16 values. GMLX_Q4_ROUTER_F32=1, read once, keeps the float32
# router's sums.
_ROUTER_F32 = env_bool("GMLX_Q4_ROUTER_F32", False)


def _plain_moe_plan(block, mods):
    """(expert weights, router rows, their lane copy or None) when the
    kernels read the block:
    plain half-float stacks and a shared expert of one dtype and width, no
    biases, whole 128-input steps, a float32 router. Else False."""
    stacks, shared = mods[:3], mods[3:6]
    # A container whose forward is not the stock one (an expert LoRA)
    # owns what its stacks read. Expert streaming's wraps the stock one
    # and says per call whether it hands the call on (_plain_moe_kern).
    cls = type(block.switch_mlp)
    if (vars(cls).get("_kq_offload_base") or cls).__call__ \
            is not SwitchGLU.__call__:
        return False
    if not all(type(p) is SwitchLinear and "bias" not in p for p in stacks):
        return False
    if not all(type(p) in (nn.Linear, _F32RowLinear) and "bias" not in p
               for p in shared):
        return False
    if type(block.switch_mlp.activation).__name__ != "SwiGLU":
        return False
    ws = [p.weight for p in mods[:6]]
    dt = ws[0].dtype
    if dt not in _HALF or any(w.dtype != dt for w in ws):
        return False
    if ws[0].ndim != 3:
        return False
    E, N, K = ws[0].shape
    if (ws[1].shape != (E, N, K) or ws[2].shape != (E, K, N)
            or ws[3].shape != (N, K) or ws[4].shape != (N, K)
            or ws[5].shape != (K, N) or K % 128 or N % 128):
        return False
    from gmlx.load import modules as _lm
    rc = _lm._build_router_cat(block)
    if rc is False or rc.dtype != mx.float32 or rc.shape[1] != K:
        return False
    rc16 = None if _ROUTER_F32 else _lm.router_lane_rows(rc)
    return ws, rc, rc16


def _plain_moe_kern(block, x: mx.array):
    """The block's output for ``x`` through the kernels, or None where the
    stock ops run."""
    K = x.shape[-1]
    T = x.size // K
    if (block.training or not 1 <= T <= _PLAIN_MOE_KERN_ROWS
            or x.dtype not in _HALF
            or mx.default_device().type != mx.DeviceType.gpu):
        return None
    sw, se = block.switch_mlp, block.shared_expert
    mods = (sw.gate_proj, sw.up_proj, sw.down_proj, se.gate_proj,
            se.up_proj, se.down_proj, block.gate, block.shared_expert_gate)
    if (not all("weight" in m for m in mods)
            or any("_gmlx_site_name" in m.__dict__ for m in mods)):  # a LoRA wrapper or site hook
        return None
    if (vars(type(sw)).get("_kq_offload_base") is not None
            and not sw._kq_plain_call(T)):
        return None  # streamed experts: the container stages the call
    from gmlx.load import modules as _lm
    # Keyed by what the plan reads: a load, a wrapper, a class swap or a
    # bias plans again.
    key = (tuple(m.weight for m in mods) + tuple(type(m) for m in mods)
           + tuple("bias" in m for m in mods[:6])
           + (type(sw.activation), type(sw)))
    got = _lm._kq_cached(block, "_plain_kern", key,
                         lambda: _plain_moe_plan(block, mods))
    if got is False or got[1].shape[1] != K:
        return None
    (gw, uw, dw, sgw, suw, sdw), rc, rc16 = got
    import mlx_kquant as _kq
    xf = x.reshape(T, K)
    inds, scores = _lm._router_topk(
        _kq, xf, rc, block.top_k, block.norm_topk_prob, mm=True, rc16=rc16)
    N = gw.shape[1]
    S = block.top_k + 1
    glu, down = _plain_moe_kernels()
    tpl = [("XT", x.dtype), ("WT", gw.dtype), ("HT", x.dtype)]
    h = glu(inputs=[xf, gw, uw, sgw, suw, inds], template=tpl,
            grid=(32 * N, S, T), threadgroup=(32, 1, 1),
            output_shapes=[(T, S, N)], output_dtypes=[x.dtype])[0]
    y = down(inputs=[h, dw, sdw, inds, scores], template=tpl,
             grid=(32 * K, T, 1), threadgroup=(32, 1, 1),
             output_shapes=[(T, K)], output_dtypes=[x.dtype])[0]
    return y.reshape(*x.shape[:-1], K)


_KQ_ROUTER_UNSET = object()
_kq_router_mod = _KQ_ROUTER_UNSET


def _kq_router_topk():
    if not env_bool("GMLX_Q4_ROUTER_TOPK", True):
        return None
    global _kq_router_mod
    if _kq_router_mod is _KQ_ROUTER_UNSET:
        try:
            import mlx_kquant as kq
            _kq_router_mod = kq
        except ImportError:
            _kq_router_mod = None
    if _kq_router_mod is None:
        return None
    return getattr(_kq_router_mod, "moe_router_topk", None)


class SparseMoeBlock(nn.Module):
    # The fused k-quant block runs up to this many rows. Its default bound
    # (64 gathered rows) stops at 6 with top_k 10; decode batches and verify
    # steps up to 32 rows stay faster fused than as prefill gathers.
    kq_block_rows = max(0, env_int("GMLX_Q4_MOE_BLOCK_ROWS", 32))
    # The fused block's router is one kq op at every width it runs
    # (modules._router_topk).
    kq_router_mm = True
    # A call of up to 32 rows takes its router logits in the lane order
    # on bfloat16 rows, each row as it routes alone.
    kq_router_lane = not _ROUTER_F32

    def __init__(self, args: ModelArgs):
        super().__init__()
        dim = args.hidden_size
        self.norm_topk_prob = args.norm_topk_prob
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.gate = nn.Linear(dim, self.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(dim, args.moe_intermediate_size, self.num_experts)
        # Every row count the fused block runs stays on the fused gathers:
        # at the default 64 pairs, 8 decode rows of top 8 sort by expert.
        self.switch_mlp._kq_fused_pairs = env_int(
            "GMLX_Q4_FUSED_PAIRS", self.kq_block_rows * self.top_k + 1)
        self.shared_expert = MLP(dim, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)

    def _plain_f32_act(self):
        """bfloat16 on plain bfloat16 expert stacks on the GPU, else None:
        their gathers run a float32 row many times slower than a bfloat16
        one. The CPU gathers take float32 only: a CPU default device
        reads the row as it is, and expert streaming casts in its own
        calls on the CPU stream."""
        if mx.default_device().type != mx.DeviceType.gpu:
            return None
        sw = self.switch_mlp
        if all(type(p) is SwitchLinear and p.weight.dtype == mx.bfloat16
               for p in (sw.gate_proj, sw.up_proj, sw.down_proj)):
            return mx.bfloat16
        return None

    @property
    def kq_f32_act(self):
        """The dtype the block computes a float32 input in, or None where
        it reads the row as it is. A mixer may hand the block that row
        (_mixed_row_readers_cast)."""
        return self._plain_f32_act()

    def __call__(self, x: mx.array) -> mx.array:
        if x.dtype == mx.float32:  # the hyper-connection streams' dtype
            act = self._plain_f32_act()
            if act is not None:
                x = x.astype(act)
        if _PLAIN_MOE_KERN_ROWS:
            y = _plain_moe_kern(self, x)
            if y is not None:
                return y
        gates = self.gate(x)
        k = self.top_k
        e = gates.shape[-1]
        rows = gates.size // e if e > 0 else 0
        if (not self.training and mx.default_device() == mx.gpu
                and gates.ndim >= 2 and rows > 64
                and 1 <= k <= min(e, 16) and e <= 1024
                and gates.dtype in (mx.float32, mx.float16, mx.bfloat16)
                and (rtopk := _kq_router_topk()) is not None):
            inds, scores = rtopk(
                gates.reshape(-1, e), k,
                norm_topk_prob=self.norm_topk_prob, shared_gate=False)
            inds = inds.reshape(*gates.shape[:-1], k)
            scores = scores.astype(x.dtype).reshape(*gates.shape[:-1], k)
        else:
            gates = mx.softmax(gates, axis=-1, precise=True)
            inds = mx.stop_gradient(
                mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            # Routing math runs fp32 (kept router weights); the weighted sum
            # returns to the activation dtype so the fp32 scores do not
            # promote the residual stream for every downstream layer.
            scores = scores.astype(x.dtype)
        y = None
        if self.switch_mlp.__dict__.get("_kq_wide_store") is not None:
            # A full expert store's wide form mixes in its last kernel.
            from gmlx.load import expert_store
            y = expert_store.wide_glu_mixed(self.switch_mlp, x, inds, scores)
        if y is None:
            # A sorted prefill mixes in the kernel that unsorts it.
            mixed = getattr(self.switch_mlp, "kq_prefill_mixed", None)
            if mixed is not None:
                y = mixed(x, inds, scores)
        if y is None:
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2)
        shared_y = self.shared_expert(x)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        return y + shared_y


# PLE n-gram hash embeddings


def _make_ple_hash_kernel():
    """One-dispatch n-gram row hash: thread (b, t, head) recomputes the
    eager chain (shift-with-EOS-cut, 64-bit mix, mod + offset) for its
    head. Integer ALU only. hist is [B, T + CTX] int64; out [B, T, NH]
    int32 (table rows stay below 2^31)."""
    source = """
        const uint gid = thread_position_in_grid.x;
        const int T = hist_shape[1] - CTX;
        const int nh = gid % NH;
        const int t = (gid / NH) % T;
        const int b = gid / (uint)(NH * T);
        const size_t hbase = (size_t)b * (T + CTX);
        const int p = CTX + t;
        const int n = 2 + nh / HPN;
        ulong mixed = (ulong)hist[hbase + p] * mults[0];
        bool eos_seen = false;
        for (int sh = 1; sh < n; sh++) {
            const long tok = hist[hbase + p - sh];
            eos_seen = eos_seen || (tok == EOS);
            mixed ^= (eos_seen ? (ulong)EOS : (ulong)tok) * mults[sh];
        }
        out[gid] = (int)(mixed % sizes[nh] + offsets[nh]);
    """
    return mx.fast.metal_kernel(
        name="ple_hash_rows",
        input_names=["hist", "mults", "sizes", "offsets"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


_ple_hash_kernel = None


def _ple_hash():
    """The fused PLE row-hash kernel, or None (eager op chain).
    ``GMLX_Q4_PLE_FUSED_HASH=0`` disables."""
    global _ple_hash_kernel
    if _ple_hash_kernel is None:
        if not _on_gpu():
            return None
        from gmlx.envflags import env_bool
        if (env_bool("GMLX_Q4_PLE_FUSED_HASH", True)
                and mx.default_device().type == mx.DeviceType.gpu):
            _ple_hash_kernel = _make_ple_hash_kernel()
        else:
            _ple_hash_kernel = False
    return _ple_hash_kernel or None


@dataclass(frozen=True)
class PLEHostHash:
    """``PLEEmbedding.row_ids`` in numpy, for a reader that needs a
    prompt's table rows before its prefill runs (the table read-ahead).
    Called with ``[B, context_len + T]`` token ids, the first
    ``context_len`` of them the history before the T tokens, it returns
    their ``[B, T, n_heads]`` rows as int64. Plain values only, so it
    holds nothing of the model."""

    context_len: int
    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    mults: tuple
    sizes: tuple
    offsets: tuple

    def __call__(self, hist):
        import numpy as np

        hist = np.asarray(hist, dtype=np.int64)
        if hist.ndim == 1:
            hist = hist[None]
        B, L = hist.shape
        eos = self.eos_token_id
        pos = np.arange(L)
        eos_pos = np.where(hist == eos, pos[None], -1)
        prev_eos = np.concatenate(
            [np.full((B, 1), -1, np.int64),
             np.maximum.accumulate(eos_pos, axis=1)[:, :-1]], axis=1)
        shifted = []
        for s in range(self.ngram_size):
            src = pos - s
            g = hist[:, np.maximum(src, 0)]
            valid = (src[None] > prev_eos) & (src[None] >= 0)
            shifted.append(np.where(valid, g, eos).astype(np.uint64))
        mults = [np.uint64(m) for m in self.mults]
        sizes = np.asarray(self.sizes, dtype=np.uint64)
        offs = np.asarray(self.offsets, dtype=np.uint64)
        blocks = []
        with np.errstate(over="ignore"):
            for n in range(2, self.ngram_size + 1):
                lo = (n - 2) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                mixed = shifted[0] * mults[0]
                for p in range(1, n):
                    mixed = mixed ^ (shifted[p] * mults[p])
                blocks.append(mixed[..., None] % sizes[lo:hi] + offs[lo:hi])
        rows = np.concatenate(blocks, axis=-1)[:, self.context_len:]
        return rows.astype(np.int64)


class PLEEmbedding(nn.Module):
    """Hash the token history into per-head row ids and gather the rows.

    Head ``h`` of n-gram order ``n`` (2 <= n <= ngram_size) hashes
    ``ctx[0] * m[0] ^ ... ^ ctx[n-1] * m[n-1]`` (uint64 wraparound) into
    ``mixed % vocab[h] + offset[h]``. ``ctx[s]`` is the token ``s`` positions
    back, or EOS when an EOS sits anywhere in between (the token's own EOS
    does not cut its context). The multipliers are 45-bit and token ids
    18-bit, so the products never reach the sign bit and signed (HF) and
    unsigned (llama.cpp) arithmetic agree.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.ngram_size = args.ple_ngram_size
        self.heads_per_ngram = args.ple_heads_per_ngram
        self.context_len = self.ngram_size - 1
        self.n_heads = self.context_len * self.heads_per_ngram
        self.eos_token_id = args.ple_eos_token_id
        self.embed_dim = args.ple_embed_dim
        self._mults = [int(m) for m in args.ple_layer_multipliers]
        self._mults_u64 = mx.array(self._mults, dtype=mx.uint64)
        self._sizes = mx.array([int(s) for s in args.ple_head_vocab_sizes],
                               dtype=mx.uint64)
        self._offsets = mx.array([int(o) for o in args.ple_head_offsets],
                                 dtype=mx.uint64)

    def host_hash(self) -> PLEHostHash:
        """This hash on the host (``PLEHostHash``)."""
        return PLEHostHash(
            self.context_len, self.ngram_size, self.heads_per_ngram,
            int(self.eos_token_id), tuple(int(m) for m in self._mults),
            tuple(int(v) for v in self._sizes.tolist()),
            tuple(int(v) for v in self._offsets.tolist()))

    def _shift_right_ignore_eos(self, tokens: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return tokens
        B, T = tokens.shape
        positions = mx.arange(T, dtype=mx.int64)
        eos_pos = mx.where(tokens == self.eos_token_id, positions[None], -1)
        prev_eos_incl = mx.cummax(eos_pos, axis=1)
        prev_eos = mx.concatenate(
            [mx.full((B, 1), -1, dtype=mx.int64), prev_eos_incl[:, :-1]], axis=1)
        src = positions - shift
        gathered = mx.take_along_axis(
            tokens, mx.broadcast_to(mx.maximum(src, 0)[None], (B, T)), axis=1)
        valid = (src[None] > prev_eos) & (src[None] >= 0)
        return mx.where(valid, gathered, self.eos_token_id)

    def prev_history(self, cache, B: int) -> mx.array:
        """The ``[B, context_len]`` token history before this call (EOS
        filled when the cache is fresh or was built for another batch)."""
        if cache is not None and cache[3] is not None and cache[3].shape[0] == B:
            return cache[3]
        return mx.full((B, self.context_len), self.eos_token_id, dtype=mx.int64)

    def note_history(self, input_ids: mx.array, cache, prev) -> None:
        """Advance the cache's token history as row_ids does, for a call
        that takes its rows from elsewhere."""
        if cache is not None:
            hist = mx.concatenate([prev, input_ids.astype(mx.int64)], axis=1)
            cache[3] = mx.contiguous(hist[:, -self.context_len:])

    def row_ids(self, input_ids: mx.array, cache, prev=None) -> mx.array:
        """``[B, T, n_heads]`` table rows for the tokens in ``input_ids``."""
        ids = input_ids.astype(mx.int64)
        B, T = ids.shape
        if prev is None:
            prev = self.prev_history(cache, B)
        hist = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = mx.contiguous(hist[:, -self.context_len:])
        kern = _ple_hash() if self.ngram_size <= 3 else None
        if kern is not None:
            nh = self.n_heads
            return kern(
                inputs=[hist, self._mults_u64, self._sizes, self._offsets],
                template=[("CTX", self.context_len),
                          ("HPN", self.heads_per_ngram),
                          ("NH", nh),
                          ("EOS", self.eos_token_id)],
                grid=(B * T * nh, 1, 1),
                threadgroup=(min(256, B * T * nh), 1, 1),
                output_shapes=[(B, T, nh)],
                output_dtypes=[mx.int32],
            )[0]
        shifted = [
            self._shift_right_ignore_eos(hist, s).astype(mx.uint64)
            for s in range(self.ngram_size)
        ]
        mults = [mx.array(m, dtype=mx.uint64) for m in self._mults]
        blocks = []
        for n in range(2, self.ngram_size + 1):
            start = (n - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * mults[0]
            for p in range(1, n):
                mixed = mx.bitwise_xor(mixed, shifted[p] * mults[p])
            rows = mixed[..., None] % self._sizes[start:end] + self._offsets[start:end]
            blocks.append(rows)
        rows = mx.concatenate(blocks, axis=-1)[:, -T:]
        return rows.astype(mx.int32)

    def __call__(self, input_ids: mx.array, cache, table, prev=None,
                 ahead: bool = False) -> mx.array:
        """``table`` is the model-level row table (``model.ple_embed``); it is
        passed in rather than owned so the 320M-row weight has one parameter
        path independent of which layer hosts the PLE block. ``ahead``
        submits the row read of a streamed table (``reads_ahead``)."""
        rows = self.row_ids(input_ids, cache, prev=prev)
        if ahead and self.reads_ahead(table):
            # The read waits for the tokens and the GPU for the read.
            # Submitted here, alone, it starts when the tokens exist and
            # runs beside the layers below this block. Evaluated with the
            # rows' first reader, the wait can sit ahead of those layers.
            got = table.kq_gather_rows(rows)
            mx.async_eval(got)
            emb = table.kq_decode_rows(got)
        else:
            # A table held in memory: until the worker's next step
            # boundary, the graph built here reads it.
            _table_read()
            emb = table(rows)
        return emb.reshape(*emb.shape[:-2], -1)

    @staticmethod
    def reads_ahead(table) -> bool:
        """Whether the table reads its rows on a stream of its own, apart
        from what it does with them (a streamed table)."""
        return hasattr(table, "kq_gather_rows")


_PLE_EARLY = None


def _bs_static_pages() -> bool:
    return os.environ.get("GMLX_Q4_QSA_BS_STATIC_PAGES", "1") != "0"


# Rows from which a forward submits each layer as it is built.
_PIPELINE_MIN_ROWS = 32


def _prefill_pipeline() -> bool:
    """Whether a forward of prefill width submits each layer as it is
    built, so the GPU runs it while the host builds the next one.
    ``GMLX_Q4_PREFILL_PIPELINE=0`` builds the whole forward first."""
    return os.environ.get("GMLX_Q4_PREFILL_PIPELINE", "1") != "0"


def _verify_pipeline() -> int:
    """Layers a batched verify (B > 1) builds before it submits them, so
    the GPU runs them while the host builds the next ones; 0 builds the
    whole forward first. A one-row verify runs its records instead.
    ``GMLX_Q4_VERIFY_PIPELINE``, 4 by default (4 x 4 rows: 19 ms a verify
    in place of 25)."""
    return max(0, env_int("GMLX_Q4_VERIFY_PIPELINE", 4))


def _last_lazy() -> bool:
    """Whether a forward of prefill width leaves its last layer to the
    caller's eval. A prefill chunk that reads only the cache states then
    never runs what that layer's output alone needs: its attention read,
    its FFN and the head mix. ``GMLX_Q4_LAST_LAZY=0`` submits it with the
    others."""
    return os.environ.get("GMLX_Q4_LAST_LAZY", "1") != "0"


def _ple_f16_cast() -> bool:
    """Whether a float16 PLE layer narrows a promoted value projection back
    to float16 so BF16 PLE weights do not promote the rest of prefill to
    float32. ``GMLX_Q4_PLE_F16_CAST=0`` keeps the promoted float32."""
    return env_bool("GMLX_Q4_PLE_F16_CAST", True)


def _ple_early() -> bool:
    """Whether a verify submits its table rows as its PLE layer is built,
    a prefill forward before its first layer, and a decode step the row
    read of a streamed table as its PLE layer is built.
    ``GMLX_Q4_PLE_EARLY=0`` leaves them to the submission of the layer
    that reads them."""
    global _PLE_EARLY
    if _PLE_EARLY is None:
        from gmlx.envflags import env_bool

        _PLE_EARLY = env_bool("GMLX_Q4_PLE_EARLY", True)
    return _PLE_EARLY


# Bumped by invalidate_verify_compile: a layer's recorded verify graphs of
# an older epoch are dropped on their next use.
_VERIFY_EPOCH = 0
# Set for the process once a weight swap runs around a layer call (streamed
# experts): the swap happens inside the body a trace would freeze.
_VERIFY_BLOCKED = False


def invalidate_verify_compile(block: bool = False) -> None:
    """Drop every recorded verify graph: a module of the model was replaced
    or wrapped (a LoRA install). ``block`` also turns the recorded path
    off for the process (weights swapped around each layer call)."""
    global _VERIFY_EPOCH, _VERIFY_BLOCKED
    _VERIFY_EPOCH += 1
    if block:
        _VERIFY_BLOCKED = True


def _layer_leaves(node, out: list) -> list:
    """``(container, key, value)`` for every array and module under
    ``node``: what a trace of the layer froze."""
    items = (node.items() if isinstance(node, dict)
             else enumerate(node) if isinstance(node, (list, tuple)) else ())
    for k, v in items:
        if isinstance(v, mx.array):
            out.append((node, k, v))
        elif isinstance(v, (dict, list, tuple)):
            if isinstance(v, nn.Module):
                out.append((node, k, v))
            _layer_leaves(v, out)
    return out


def _layer_has_lora(layer) -> bool:
    """Whether a module under ``layer`` carries a LoRA: a wrapped linear,
    or an expert stack with a stamped adapter. Their deltas read a row
    vector published per forward, which a trace would freeze."""
    from gmlx._vendor.mlx_lm.tuner.lora import (
        LoRAEmbedding,
        LoRALinear,
        LoRASwitchLinear,
    )
    from gmlx.load.modules import LoRAKQuantEmbedding, LoRAKQuantLinear

    lora_names = (
        "KQuantLoRASwitchLinear",
        "StackedLoRALinear",
        "StackedLoRASwitchLinear",
        "VeRALinear",
        "TinyLoRALinear",
    )
    for m in layer.modules():
        if isinstance(
            m,
            (
                LoRAKQuantLinear,
                LoRAKQuantEmbedding,
                LoRALinear,
                LoRASwitchLinear,
                LoRAEmbedding,
            ),
        ):
            return True
        if type(m).__name__ in lora_names:
            return True
        if (getattr(m, "_kq_lora", None) is not None
                or "_gmlx_site_name" in m.__dict__
                or "_gmlx_expert_site_name" in m.__dict__):
            return True
    return False


# Slot for the speculative round loop (gmlx.spec.verify_submit): called as
# hook(layer index, stream) ahead of each layer of a verify forward and
# returns the stream, which it may pass through a kq commit mark or submit.
_VERIFY_LAYER_HOOK = None

_VERIFY_FUSED = None


def _verify_fused() -> bool:
    """Whether a verify runs its gated-delta layers as recorded kq graphs
    (``GMLX_Q4_VERIFY_FUSED``): the layer's graph is recorded once per
    input layout and replayed as one primitive, which on a GPU stream
    replays the layer's Metal calls. On by default (0 turns it off). Needs
    a kq build with fuse_graph; the kq lever cache goes on with it, so a
    KQ_* lever is read once (gmlx.models.kq_levers)."""
    global _VERIFY_FUSED
    if _VERIFY_FUSED is None:
        on = env_bool("GMLX_Q4_VERIFY_FUSED", True)
        if on:
            import mlx_kquant as kq

            on = hasattr(kq, "fuse_graph") and hasattr(kq, "env_cache")
            if on:
                lever_cache_on()
        _VERIFY_FUSED = on
    return _VERIFY_FUSED and not _VERIFY_BLOCKED


_DECODE_FUSED = None


def _decode_fused(B: int = 1) -> bool:
    """Whether a decode step of one token (1 <= B <= 32) runs its gated-delta
    and attention layers as recorded kq graphs, under the rules of
    _verify_fused. ``GMLX_Q4_DECODE_FUSED=1`` forces it on from B=1, ``0``
    turns it off, and unset enables it from B>=12 when bound decode sessions are
    available (where GIL-released replay wins on wide concurrent serving)."""
    global _DECODE_FUSED
    if _VERIFY_BLOCKED:
        return False
    val = _DECODE_FUSED
    if val is False:
        return False
    if val is True:
        return True
    if val is None:
        import mlx_kquant as kq

        has_kq = hasattr(kq, "fuse_graph") and hasattr(kq, "env_cache")
        raw = os.environ.get("GMLX_Q4_DECODE_FUSED")
        if raw is not None:
            on = has_kq and env_bool("GMLX_Q4_DECODE_FUSED", False)
            val = 1 if on else False
        elif has_kq and _vb.decode_on():
            from gmlx.envflags import env_int

            val = max(1, env_int("GMLX_Q4_DECODE_FUSED_MIN_B", 12))
        else:
            val = False
        _DECODE_FUSED = val
    if val is False or B < int(val):
        return False
    lever_cache_on()
    return True


_VERIFY_FUSED_QSA = None


def _verify_fused_qsa() -> bool:
    """Whether the fused verify also covers the attention layers
    (``GMLX_Q4_VERIFY_FUSED_QSA=0`` keeps them on the plain call)."""
    global _VERIFY_FUSED_QSA
    if _VERIFY_FUSED_QSA is None:
        _VERIFY_FUSED_QSA = env_bool("GMLX_Q4_VERIFY_FUSED_QSA", True)
    return _VERIFY_FUSED_QSA and _verify_fused()


# Layers that hold records, for the bound on the records of the process.
_FUSED_LAYERS: list = []


def _fused_release(table: dict) -> None:
    import mlx_kquant as kq

    for rec in table.values():
        if isinstance(rec, tuple):
            for handle in rec[:2]:
                if isinstance(handle, int) and not isinstance(handle, bool):
                    kq.fuse_release(handle)
                    _FUSED_HELD[0] -= 1
    table.clear()


def drop_verify_records(layers) -> None:
    """Release the recorded verify graphs of ``layers`` now, for arrays
    they hold as constants that were let go (an expert store released);
    each layer records again from its next use."""
    for layer in layers:
        recs = vars(layer).get("_verify_fused")
        if recs is not None:
            _fused_release(recs[1])
            # An epoch no use matches: the next one starts a table.
            object.__setattr__(layer, "_verify_fused", (-1, {}, []))


_VERIFY_FUSED_CAP = None


def _verify_fused_cap() -> bool:
    """Whether the gated-delta layers of a fused verify write their
    records and conv rows at a fixed row capacity, so a record's layout
    depends on its own round's width and not on the round before it
    (``GMLX_Q4_VERIFY_FUSED_CAP=0`` keeps the per-width arrays)."""
    global _VERIFY_FUSED_CAP
    if _VERIFY_FUSED_CAP is None:
        _VERIFY_FUSED_CAP = env_bool("GMLX_Q4_VERIFY_FUSED_CAP", True)
    return _VERIFY_FUSED_CAP


def _fused_kw() -> dict:
    """Keywords of a record that replays its Metal calls, its kernels in
    barrier groups (fewer barriers than the walk's order, same bits). With
    the whole layer forms (_fused_whole) a record runs its primitives by
    depth from its inputs (kq fuse_graph level 1): the same kernels on the
    same operands. With the bound verify on, a record is one a kq session
    replays (verify_bound.record_kw)."""
    kw = {"direct": True, "level": 1 if _fused_whole() else 2}
    kw.update(_vb.record_kw())
    return kw


# Record handles held by the process, handles made since the last bound
# check, records evicted; and the use counter the records are aged by.
_FUSED_HELD = [0, 0, 0]
_FUSED_TICK = [0]
_FUSED_LIMITS = None
# Handles made between two checks of the byte bound.
_FUSED_CHECK_EVERY = 64


def _fused_limits() -> tuple:
    """The bound on the records of the process: handles
    (``GMLX_Q4_VERIFY_FUSED_MAX_RECORDS``) and the bytes their programs
    keep (``GMLX_Q4_VERIFY_FUSED_MAX_MB``)."""
    global _FUSED_LIMITS
    if _FUSED_LIMITS is None:
        from gmlx.envflags import env_int

        _FUSED_LIMITS = (
            max(2, env_int("GMLX_Q4_VERIFY_FUSED_MAX_RECORDS", 4096)),
            max(1, env_int("GMLX_Q4_VERIFY_FUSED_MAX_MB", 256)) << 20)
    return _FUSED_LIMITS


def _fused_use() -> list:
    """The age stamp of a new record: [last use, bytes once known]."""
    _FUSED_TICK[0] += 1
    return [_FUSED_TICK[0], None]


def _fused_note_new(handles: int) -> None:
    """Count ``handles`` new record handles and keep the process inside
    its bound: over it, the least recently used records are released and
    their layouts go back to the state before a record (the next use runs
    plain and records again)."""
    _FUSED_HELD[0] += handles
    _FUSED_HELD[1] += handles
    if (_FUSED_HELD[0] > _fused_limits()[0]
            or _FUSED_HELD[1] >= _FUSED_CHECK_EVERY):
        _fused_bound()


def _fused_bytes(rec) -> int:
    """Bytes the programs of one table entry keep; cached on the entry
    once its programs exist (they are made at the first replay)."""
    import mlx_kquant as kq

    use = rec[-1]
    if use[1] is None:
        total, known = 0, True
        for handle in (rec[:2] if isinstance(rec[2], bool) else rec[:1]):
            info = kq.fused_direct_info(handle)
            total += info["program_bytes"] + info["kept_bytes"]
            known = known and info["program_bytes"] > 0
        if not known:
            return total
        use[1] = total
    return use[1]


def _fused_bound() -> None:
    import mlx_kquant as kq

    max_handles, max_bytes = _fused_limits()
    _FUSED_HELD[1] = 0
    held = []
    for ref in _FUSED_LAYERS:
        layer = ref()
        recs = vars(layer).get("_verify_fused") if layer is not None else None
        if recs is None:
            continue
        for key, rec in recs[1].items():
            if isinstance(rec, tuple):
                # A pair (gated-delta verify, split attention) holds two
                # handles; the PLE, whole and decode records one.
                n = sum(isinstance(handle, int) and not isinstance(handle, bool)
                        for handle in rec[:2])
                held.append((rec[-1][0], _fused_bytes(rec), recs[1], key, rec,
                             n))
    handles = sum(h[5] for h in held)
    total = sum(h[1] for h in held)
    _FUSED_HELD[0] = handles
    if handles <= max_handles and total <= max_bytes:
        return
    held.sort(key=lambda h: h[0])
    for _, nbytes, table, key, rec, n in held:
        if handles <= max_handles * 3 // 4 and total <= max_bytes * 3 // 4:
            break
        for handle in rec[:2]:
            if isinstance(handle, int) and not isinstance(handle, bool):
                kq.fuse_release(handle)
        table[key] = False
        handles -= n
        total -= nbytes
        _FUSED_HELD[2] += 1
    _FUSED_HELD[0] = handles


_FUSED_STEPS: dict = {}


def _fused_steps(S: int, B: int) -> tuple:
    """The evaluated step counts of a full accept at ``S`` rows, one pair
    per shape for the process: evaluating one per record stopped the build
    of a verify for a GPU round trip at every layer. Two arrays, the
    pending conv window's and the replay's: the next round's record takes
    both as inputs, and one array cannot be two inputs. They are the
    arrays a rollback to ``S`` rows leaves (gdn_patches.replay_steps)."""
    steps = _FUSED_STEPS.get((S, B))
    if steps is None:
        import gmlx.upstream.gdn_patches as _gp

        steps = (_gp.replay_steps(S, B, 1), _gp.replay_steps(S, B, 0))
        mx.eval(steps)
        _FUSED_STEPS[(S, B)] = steps
    return steps


def _fused_gdn_verify(layer, h, c, gdn_sink, *, pend: bool = False,
                      kq_fold: bool = False):
    """One gated-delta layer of a verify through its recorded graph, or
    None where the plain call must run: the first use of a layout, a layer
    with a LoRA, a cache that holds a non-array, or a layer whose verify
    is not the one-kernel records form. The second use of a layout runs
    plain and records the graph it built; later uses replay it. The record
    holds the layer's arrays as constants and is dropped once one of the
    layer's arrays or modules was replaced. Every array of the request the layer may read
    (the stream, the cache slots, a pending replay and a pending conv
    window) is an input of the record, never a constant."""
    import mlx_kquant as kq

    import gmlx.upstream.gdn_patches as _gp

    is_pend_in = isinstance(h, _Pending)
    h_arr = h.h if is_pend_in else h
    # A PLE layer's cache holds the PLE state behind the two slots read
    # here; its PLE block has run by now (see the caller).
    slots = list(c.cache)[:2]
    if (len(slots) != 2 or not all(isinstance(a, mx.array) for a in slots)
            or getattr(c, "lengths", None) is not None
            or _prof_on(h_arr.shape[1])):
        return None
    recs = vars(layer).get("_verify_fused")
    if (recs is None or recs[0] != _VERIFY_EPOCH
            or not all(d[k] is v for d, k, v in recs[2])):
        if recs is not None:
            _fused_release(recs[1])
        else:
            import weakref

            _FUSED_LAYERS.append(weakref.ref(layer))
        recs = (_VERIFY_EPOCH, RecordTable(_fused_release),
                _layer_leaves(layer, []))
        object.__setattr__(layer, "_verify_fused", recs)
        if _verify_fused_cap():
            # From here on the layer's one-kernel verify leaves records
            # and conv rows of one shape for every width.
            layer.linear_attn._verify_row_cap = True
    table = recs[1]
    # The pending records as the layer's take_ calls would see them.
    rp = getattr(c, "_gdn_replay", None)
    if rp is not None and rp[0] is not slots[1]:
        rp = None
    cv = getattr(c, "_gdn_conv", None)
    if cv is not None and cv[0] is not slots[0]:
        cv = None
    cand = ([h.h, h.out, h.inject] if is_pend_in else [h]) + [slots[0], slots[1]]
    if rp is not None:
        cand += [rp[1], *rp[2], rp[3]]
    if cv is not None:
        cand += [cv[1], cv[2], cv[3]]
    key = (is_pend_in, pend, bool(kq_fold), rp is not None, cv is not None,
           tuple((a.shape, a.dtype) for a in cand))
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        return None
    S = int(h_arr.shape[1])
    if rec is False:
        if not _on_gpu():
            return None
        table[key] = "plain"
        sink: list = []
        # The layer call from behind its PLE block on.
        kern = not layer.training
        if is_pend_in:
            hp, mixed, inject = _mix_after(
                layer.hc_attn, h.h, h.out, h.inject, kern=kern,
                kq_fold=kq_fold)
        else:
            hp = h
            mixed, inject = layer.hc_attn(h)
        gout = layer.linear_attn(
            mixed, mask=None, cache=c, gdn_sink=sink,
            stream_dtype=_gdn_stream(layer, hp, mixed))
        out, mixed, inject = _mix_after(layer.hc_ffn, hp, gout, inject,
                                        kern=kern, kq_fold=kq_fold)
        out = _mlp_combine(layer, out, mixed, inject, kern=kern, pend=pend)
        gdn_sink.extend(sink)
        e = sink[-1] if len(sink) == 1 else {}
        r, conv, left = e.get("records"), e.get("conv"), getattr(
            c, "_gdn_replay", None)
        # The fixed row capacity form leaves the conv window pending.
        left_cv = getattr(c, "_gdn_conv", None)
        if (r is None or conv is None or left is None or left[0] is not c[1]
                or left[1] is not r.base or len(r.records) != 3
                or any(a is not b for a, b in zip(left[2], r.records))
                or (left_cv is not None and (
                    left_cv[0] is not c[0] or left_cv[1] is not conv.base
                    or left_cv[2] is not conv.rows))):
            return out
        # What the call leaves behind: the output, the conv state, and the
        # records and conv rows of the rollback.
        is_pend_out = isinstance(out, _Pending)
        want = (([out.h, out.out, out.inject] if is_pend_out else [out])
                + [c[0], r.base, *r.records, conv.base, conv.rows])
        ins = {id(a): i for i, a in enumerate(cand)}
        if len(ins) != len(cand):
            return out
        outs: list = []
        refs = []
        for a in want:
            if id(a) in ins:
                refs.append((0, ins[id(a)]))
                continue
            j = next((j for j, o in enumerate(outs) if o is a), len(outs))
            if j == len(outs):
                outs.append(a)
            refs.append((1, j))
        try:
            probe = kq.fuse_graph(cand, outs)
            used = kq.fused_info(probe)[2]
            kq.fuse_release(probe)
            pick = [i for i, u in enumerate(used) if u or i == 0]
            handle = kq.fuse_graph([cand[i] for i in pick], outs,
                                   **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            return out
        # The state after a full accept, which set_gdn_replay left lazy
        # in the cache: its own record, so a replay builds one node for it
        # and a reader that evaluates it runs the replay kernel as before.
        try:
            lazy = kq.fuse_graph([left[1], *left[2]], [left[0]])
        except (ValueError, RuntimeError):
            kq.fuse_release(handle)
            return out
        table[key] = (handle, lazy, pick, refs, e["K"],
                      _fused_steps(S, int(h_arr.shape[0])), left_cv is not None,
                      is_pend_out, _fused_use())
        _fused_note_new(2)
        return out
    handle, lazy, pick, refs, K, steps, pend_cv, is_pend_out, use = rec
    _FUSED_TICK[0] += 1
    use[0] = _FUSED_TICK[0]
    res = _vb.call(handle, [cand[i] for i in pick])
    vals = [(cand if kind == 0 else res)[i] for kind, i in refs]
    if is_pend_out:
        out = _Pending(vals[0], vals[1], vals[2])
        conv_out, rbase, rd, rk, rg, cbase, crows = vals[3:]
    else:
        out, conv_out, rbase, rd, rk, rg, cbase, crows = vals
    if pend_cv:
        c._gdn_conv = (conv_out, cbase, crows, steps[0])
    elif hasattr(c, "_gdn_conv"):
        c._gdn_conv = None
    c[0] = conv_out
    # As set_gdn_replay(c, rbase, (rd, rk, rg), S) leaves the cache.
    state = kq.fused_call(lazy, [rbase, rd, rk, rg])[0]
    c[1] = state
    c._gdn_replay = (state, rbase, (rd, rk, rg), steps[1])
    if hasattr(c, "advance"):
        # As the one-kernel verify leaves the cache (_gdn_verify_v2).
        from gmlx.models.qwen35.owned import (
            _qwen3_5_advance_left_padding_info,
            _qwen3_5_advance_lengths_info,
        )

        c.advance(S)
        _qwen3_5_advance_left_padding_info(c, S)
        _qwen3_5_advance_lengths_info(c, S)
    gdn_sink.append({
        "kind": "gdn", "layer": layer.linear_attn, "cache": c,
        "pre": (slots[0], slots[1]), "inputs": None, "mask": None,
        "conv_input": None, "inter": None, "K": K,
        "conv": _gp.GdnConvRows(cbase, crows),
        "records": _gp.GdnRecords(rbase, (rd, rk, rg))})
    return out


_FUSED_WHOLE = None


def _fused_whole() -> bool:
    """Whether a verify runs its layers whole as records: an attention
    layer as one record whose offsets and lengths are slots of a parameter
    block (qsa_whole), the PLE block from its table rows on as one record,
    and every record in level order (_fused_kw). Same bits as the split
    form. ``GMLX_Q4_VERIFY_FUSED_WHOLE``, on by default where the bound
    verify runs (``GMLX_SPEC_VERIFY_BOUND`` and a kq with bound sessions),
    off otherwise."""
    global _FUSED_WHOLE
    if _FUSED_WHOLE is None:
        on = env_bool("GMLX_Q4_VERIFY_FUSED_WHOLE", _vb.on())
        if on:
            import mlx_kquant as kq

            on = hasattr(kq, "kv_append") and hasattr(kq, "fused_bind")
        _FUSED_WHOLE = on
    return _FUSED_WHOLE


def _fused_ple_verify(layer, ple, h, emb, cache):
    """The PLE block of a verify from its table rows on as one record:
    (output, conv input) with the conv state left in the cache, or None
    where the plain code must run (no record table on the layer yet, a
    layout at its first use, a LoRA, no conv state of this batch). The
    record lives in the layer's table under the rules of
    _fused_gdn_verify; the stream, the rows and the conv state are its
    inputs."""
    import mlx_kquant as kq

    recs = vars(layer).get("_verify_fused")
    if (recs is None or recs[0] != _VERIFY_EPOCH
            or not all(d[k] is v for d, k, v in recs[2])):
        return None
    state = cache[2] if cache is not None else None
    if (not isinstance(state, mx.array) or h.shape[0] != 1
            or state.shape[0] != 1 or ple.training):
        return None
    table = recs[1]
    key = ("ple", h.shape, h.dtype, emb.shape, emb.dtype, state.shape,
           state.dtype, h.dtype == mx.float16 and _ple_f16_cast())
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        return None
    ins = [h, emb, state]
    if rec is False:
        if not _on_gpu():
            return None
        table[key] = "plain"
        out, conv_input, new_state = ple._math(h, emb, state)
        try:
            handle = kq.fuse_graph(ins, [out, conv_input, new_state],
                                   **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            handle = None
        if handle is not None:
            table[key] = (handle, None, "ple", _fused_use())
            _fused_note_new(1)
        cache[2] = new_state
        return out, conv_input
    _FUSED_TICK[0] += 1
    rec[-1][0] = _FUSED_TICK[0]
    out, conv_input, new_state = _vb.call(rec[0], ins)
    cache[2] = new_state
    return out, conv_input


def _whole_key(h_shape, h_dtype, c, L: int, fold_tag=0) -> tuple:
    # one row: its core follows the decode lever, and where it gathers,
    # its tail rows are a shape of the gather
    base = ("whole", h_shape, h_dtype, c._kb.shape, c._kb.dtype,
            c._vb.shape, c._ib.shape, c._nbb,
            ((c.offset + 1) % c.ratio, _qsa_rows_decode()) if L == 1 else 0)
    return base if fold_tag == 0 else base + (fold_tag,)


def _whole_d_key(h_shape, h_dtype, c, cap: int, fold_tag=0) -> tuple:
    base = ("whole-d", h_shape, h_dtype, c._kb.shape, c._kb.dtype,
            c._vb.shape, c._kt.shape, c._it.shape, cap)
    return base if fold_tag == 0 else base + (fold_tag,)


def _bound_prepare(model, cache, h, vb) -> None:
    """Ahead of a bound verify (verify_bound): what each attention layer's
    whole record would make lazily in front of its replay (the block tail
    at capacity, the copies of qsa_whole.own) is made now for every layer
    whose record is recorded. The copies go onto the session's buffer as
    blit copies; where kq cannot make them they are the mlx copies of
    own(), handed to the session so one submission carries them."""
    if not _fused_whole():
        return
    from . import qsa_whole as W

    L = h.shape[1]
    todo = []
    for layer, c in zip(model.layers, cache):
        if (layer.is_linear or type(c) is not QSAKVCache or "ple" in layer
                or "indexer" not in layer.self_attn):
            continue
        recs = vars(layer).get("_verify_fused")
        if recs is None or recs[0] != _VERIFY_EPOCH:
            continue
        # The layer's input is not this h (its dtype and streams are those
        # the layers below leave): the layer keeps what its record last saw.
        hin = vars(layer).get("_whole_hin")
        if hin is None:
            continue
        h_shape = (h.shape[0], L) + hin[0]
        ftag = hin[2]
        W.cut_base(c)
        st = W.state(layer.self_attn, c, L)
        if st is not None:
            if type(recs[1].get(_whole_key(h_shape, hin[1], c, L, ftag))) is not tuple:
                continue
            W.ensure_block_tail(c, st[0][3])
        else:
            st = W.dense_state(layer.self_attn, c, L)
            if st is None or type(recs[1].get(
                    _whole_d_key(h_shape, hin[1], c, st[1], ftag))) is not tuple:
                continue
        if not W.owned(c):
            todo.append(c)
    if not todo:
        return
    names = ("_kt", "_vt", "_it", "_bt")
    src = [getattr(c, n) for c in todo for n in names
           if getattr(c, n) is not None]
    got = vb.copy(src)
    if got is None:
        for c in todo:
            W.own(c)
            vb.pending.extend(
                a for a in (c._kt, c._vt, c._it, c._bt) if a is not None)
        return
    it = iter(got)
    for c in todo:
        for n in names:
            if getattr(c, n) is not None:
                setattr(c, n, next(it))
        W._mark(c)


def _fused_qsa_whole_dense(layer, h, c, table, *, pend: bool = False,
                            kq_fold: bool = False):
    """_fused_qsa_whole below the sparse depth: the attention over every
    key at a fixed key count, or None (qsa_whole.dense_state)."""
    import mlx_kquant as kq

    from . import qsa_whole as W

    is_pend_in = isinstance(h, _Pending)
    h_arr = h.h if is_pend_in else h
    L = h_arr.shape[1]
    st = W.dense_state(layer.self_attn, c, L)
    if st is None:
        _vb.note(layer, "no dense form")
        return None
    vals, cap, span = st
    ftag = (is_pend_in, bool(pend), bool(kq_fold),
            (h.out.dtype, h.inject.dtype) if is_pend_in else None) if (
        is_pend_in or pend or kq_fold) else 0
    key = _whole_d_key(h_arr.shape, h_arr.dtype, c, cap, ftag)
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        _vb.note(layer, "dense new layout")
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        _vb.note(layer, "dense plain")
        return None
    if rec is False and not _on_gpu():
        return None
    _vb.note(layer, "dense whole" if rec is not False else "dense recorded")
    W.own(c)
    p = W.params(vals)
    ins = ([h.h, h.out, h.inject] if is_pend_in else [h]) + [
        c._kt, c._vt, c._it, c._kb, c._vb, p]
    if rec is False:
        table[key] = "plain"
        try:
            outs = W.dense_graph(layer, h, c, p, vals, cap,
                                 kq_fold=kq_fold, pend=pend)
        except (ValueError, RuntimeError, TypeError):
            outs = None
        if outs is None:
            return None
        is_pend_out = isinstance(outs[0], _Pending)
        outs_flat = (
            [outs[0].h, outs[0].out, outs[0].inject, *outs[1:]]
            if is_pend_out else list(outs))
        try:
            handle = kq.fuse_graph(
                ins, outs_flat, params=len(ins) - 1,
                param_ranges=W.dense_ranges(c, L, span), **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            handle = None
        if handle is not None:
            table[key] = (handle, is_pend_out, "whole", _fused_use())
            _fused_note_new(1)
        return W.dense_commit(c, outs_flat, L, pend=is_pend_out)
    _FUSED_TICK[0] += 1
    rec[-1][0] = _FUSED_TICK[0]
    object.__setattr__(layer, "_whole_hin", (h_arr.shape[2:], h_arr.dtype, ftag))
    try:
        outs = _vb.call(rec[0], ins)
    except ValueError:
        return None
    return W.dense_commit(c, outs, L, pend=bool(rec[1]))


def _paged_whole_key(h_shape, h_dtype, c, L: int, fold_tag=0) -> tuple:
    lease = c.lease
    ext = c.pool._extents[lease.extent_id]
    ext_pages = int(ext.num_pages) if ext is not None else 0
    rk, rv, rik, rblk, _ = c._ensure_run_views()
    base = (
        "whole-paged",
        h_shape,
        h_dtype,
        getattr(c.pool, "_pool_uid", id(c.pool)),
        ext_pages,
        rk.shape,
        rk.dtype,
        rv.shape,
        rv.dtype,
        rik.shape,
        rik.dtype,
        rblk.shape,
        rblk.dtype,
        L,
    )
    return base if fold_tag == 0 else base + (fold_tag,)


def _fused_qsa_whole_paged(layer, h, c, table, *,
                           pend: bool = False, kq_fold: bool = False):
    """Single-run PagedQSAKVCache attention layer as one direct-replay record,
    or None where the split form or plain path must run."""
    import mlx_kquant as kq

    from . import qsa_whole as W

    is_pend_in = isinstance(h, _Pending)
    h_arr = h.h if is_pend_in else h
    L = h_arr.shape[1]
    st = W.paged_state(layer.self_attn, c, L)
    if st is None:
        return None
    vals, nb_new = st
    ftag = (is_pend_in, bool(pend), bool(kq_fold),
            (h.out.dtype, h.inject.dtype) if is_pend_in else None) if (
        is_pend_in or pend or kq_fold) else 0
    key = _paged_whole_key(h_arr.shape, h_arr.dtype, c, L, ftag)
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        _vb.note(layer, "paged new layout")
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        _vb.note(layer, "paged plain")
        return None
    if rec is False and not _on_gpu():
        return None
    _vb.note(layer, "paged whole" if rec is not False else "paged recorded")
    rk, rv, rik, rblk, _ = c._ensure_run_views()
    p = W.params(vals)
    ins = ([h.h, h.out, h.inject] if is_pend_in else [h]) + [
        rk, rv, rik, rblk, p]
    if rec is False:
        table[key] = "plain"
        try:
            outs = W.paged_graph(layer, h, c, p, vals,
                                 kq_fold=kq_fold, pend=pend)
        except (ValueError, RuntimeError, TypeError):
            outs = None
        if outs is None:
            return None
        is_pend_out = isinstance(outs[0], _Pending)
        outs_flat = (
            [outs[0].h, outs[0].out, outs[0].inject, *outs[1:]]
            if is_pend_out else list(outs))
        try:
            handle = kq.fuse_graph(
                ins, outs_flat, params=len(ins) - 1,
                param_ranges=W.paged_ranges(layer.self_attn, c, L),
                **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            handle = None
        if handle is not None:
            table[key] = (handle, is_pend_out, "whole", _fused_use())
            _fused_note_new(1)
        return W.paged_commit(c, outs_flat, L, nb_new, pend=is_pend_out)
    _FUSED_TICK[0] += 1
    rec[-1][0] = _FUSED_TICK[0]
    object.__setattr__(layer, "_whole_hin", (h_arr.shape[2:], h_arr.dtype, ftag))
    s_vb = _vb.current()
    b_prev = s_vb.bound if s_vb is not None else 0
    try:
        outs = _vb.call(rec[0], ins)
    except ValueError:
        return None
    if s_vb is not None and s_vb.bound > b_prev:
        c.pool.note_bound_session(s_vb.sid)
    return W.paged_commit(c, outs, L, nb_new, pend=bool(rec[1]))


def _fused_qsa_whole(layer, h, c, mask, positions, table, *,
                     pend: bool = False, kq_fold: bool = False):
    """One attention layer of a verify as one record, or None where the
    split form or the plain call must run: a layout at its first use, a
    depth the record does not cover, a cache about to fold its tail or
    rebuild its block base, mrope positions, a mask array."""
    import mlx_kquant as kq

    from . import qsa_whole as W

    is_pend_in = isinstance(h, _Pending)
    h_arr = h.h if is_pend_in else h
    if (positions is not None or isinstance(mask, mx.array)
            or h_arr.shape[0] != 1):
        _vb.note(layer, "positions" if positions is not None else "mask")
        return None
    if getattr(c, "is_paged_qsa", False):
        return _fused_qsa_whole_paged(
            layer, h, c, table, pend=pend, kq_fold=kq_fold)
    L = h_arr.shape[1]
    W.cut_base(c)
    st = W.state(layer.self_attn, c, L)
    if st is None:
        if _vb.noting():
            a = layer.self_attn
            r, topk = a.ratio, a.indexer.block_topk
            _vb.note(layer, f"topk {topk}" if topk != 512 else
                     "dense depth" if (c.offset + 1) // r <= topk else
                     "state: " + W._state(a, c, L))
        return _fused_qsa_whole_dense(layer, h, c, table,
                                      pend=pend, kq_fold=kq_fold)
    vals, nb_new = st
    ftag = (is_pend_in, bool(pend), bool(kq_fold),
            (h.out.dtype, h.inject.dtype) if is_pend_in else None) if (
        is_pend_in or pend or kq_fold) else 0
    key = _whole_key(h_arr.shape, h_arr.dtype, c, L, ftag)
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        _vb.note(layer, "new layout")
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        _vb.note(layer, "plain")
        return None
    if rec is False and not _on_gpu():
        return None
    _vb.note(layer, "whole" if rec is not False else "recorded")
    W.ensure_block_tail(c, vals[3])
    W.own(c)
    p = W.params(vals)
    ins = ([h.h, h.out, h.inject] if is_pend_in else [h]) + [
        c._kt, c._vt, c._it, c._bt, c._kb, c._vb, c._ib, c.blocks, p]
    if rec is False:
        table[key] = "plain"
        try:
            outs = W.graph(layer, h, c, p, vals,
                           kq_fold=kq_fold, pend=pend)
        except (ValueError, RuntimeError, TypeError):
            outs = None
        if outs is None:
            return None
        is_pend_out = isinstance(outs[0], _Pending)
        outs_flat = (
            [outs[0].h, outs[0].out, outs[0].inject, *outs[1:]]
            if is_pend_out else list(outs))
        try:
            handle = kq.fuse_graph(
                ins, outs_flat, params=len(ins) - 1,
                param_ranges=W.ranges(layer.self_attn, c, L), **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            handle = None
        if handle is not None:
            table[key] = (handle, is_pend_out, "whole", _fused_use())
            _fused_note_new(1)
        return W.commit(c, outs_flat, L, nb_new, pend=is_pend_out)
    _FUSED_TICK[0] += 1
    rec[-1][0] = _FUSED_TICK[0]
    object.__setattr__(layer, "_whole_hin", (h_arr.shape[2:], h_arr.dtype, ftag))
    try:
        outs = _vb.call(rec[0], ins)
    except ValueError:
        return None
    return W.commit(c, outs, L, nb_new, pend=bool(rec[1]))


def _fused_gdn_decode(layer, h, c, *, pend: bool = False, fold=None,
                      kq_fold: bool = False):
    """One gated-delta layer of a one-token decode step through its
    recorded graph, or None where the plain call must run (the cases of
    _fused_gdn_verify, and a step the one-kernel decode does not take).
    The layer call from behind its PLE block on."""
    import mlx_kquant as kq

    is_pend_in = isinstance(h, _Pending)
    h_arr = h.h if is_pend_in else h
    B = int(h_arr.shape[0])
    gdn = layer.linear_attn
    slotted = c.slotted_gdn() if hasattr(c, "slotted_gdn") else None
    if slotted is None:
        slots = list(c.cache)[:2]
        if (len(slots) != 2 or not all(isinstance(a, mx.array) for a in slots)
                or layer.training or _prof_on(1)
                or getattr(c, "lengths", None) is not None
                or not gdn._fused_decode_ok(B, 1, None, c)):
            return None
    else:
        if (layer.training or _prof_on(1)
                or getattr(c, "lengths", None) is not None
                or not gdn._fused_decode_ok(B, 1, None, c)):
            return None
    recs = vars(layer).get("_verify_fused")
    if (recs is None or recs[0] != _VERIFY_EPOCH
            or not all(d[k] is v for d, k, v in recs[2])):
        if recs is not None:
            _fused_release(recs[1])
        else:
            import weakref

            _FUSED_LAYERS.append(weakref.ref(layer))
        recs = (_VERIFY_EPOCH, RecordTable(_fused_release),
                _layer_leaves(layer, []))
        object.__setattr__(layer, "_verify_fused", recs)
    table = recs[1]
    # The pending replay as the decode kernel's take would see it. A
    # pending conv window is read through cache[0], the lazy window.
    rp = getattr(c, "_gdn_replay", None)
    if slotted is not None:
        if rp is not None and rp[0] is not slotted[2]:
            rp = None
        if rp is not None:
            return None
        cand = ([h.h, h.out, h.inject] if is_pend_in else [h]) + list(slotted)
    else:
        if rp is not None and rp[0] is not slots[1]:
            rp = None
        cand = ([h.h, h.out, h.inject] if is_pend_in else [h]) + [slots[0], slots[1]]
        if rp is not None:
            cand += [rp[1], *rp[2], rp[3]]
    key = ("decode", is_pend_in, pend, fold is not None, bool(kq_fold),
           rp is not None, slotted is not None,
           tuple((a.shape, a.dtype) for a in cand))
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        return None
    if rec is False:
        if not _on_gpu():
            return None
        table[key] = "plain"
        x16 = ([] if B == 1 and _mixed16() else None)
        if is_pend_in:
            hp, mixed, inject = _mix_after(
                layer.hc_attn, h.h, h.out, h.inject, x16=x16, kern=True,
                form=fold, kq_fold=kq_fold)
        else:
            hp = h
            mixed, inject = layer.hc_attn(h, x16=x16)
        gout = gdn(mixed, mask=None, cache=c,
                   x16=x16[0] if x16 else None)
        h2, mixed, inject = _mix_after(layer.hc_ffn, hp, gout, inject,
                                       kern=True, form=fold, kq_fold=kq_fold)
        out = _mlp_combine(layer, h2, mixed, inject, kern=True, pend=pend)
        if getattr(c, "_gdn_replay", None) is not None:
            return out
        if slotted is not None:
            used_slotted = (
                c.is_pooled
                and c._conv_alt is slotted[0]
                and c._state_alt is slotted[2]
            )
            if not used_slotted:
                return out
        is_pend_out = isinstance(out, _Pending)
        cache_outs = [c._pool[0], c._pool[1]] if slotted is not None else [c[0], c[1]]
        want = (([out.h, out.out, out.inject] if is_pend_out else [out])
                + cache_outs)
        ins = {id(a): i for i, a in enumerate(cand)}
        if len(ins) != len(cand) or any(id(a) in ins for a in want):
            return out
        try:
            probe = kq.fuse_graph(cand, want)
            used = kq.fused_info(probe)[2]
            kq.fuse_release(probe)
            pick = [i for i, u in enumerate(used) if u or i == 0]
            # Record with bound=True when the session is available so bound
            # decode sessions can replay directly too.
            handle = kq.fuse_graph([cand[i] for i in pick], want,
                                   direct=True, level=2, **_vb.record_kw())
        except (ValueError, RuntimeError, TypeError):
            return out
        carry_n = 3 if is_pend_out else 1
        out_carry_meta = tuple((a.shape, a.dtype) for a in want[:carry_n])
        table[key] = (
            handle, None, pick, is_pend_out, out_carry_meta, _fused_use()
        )
        _fused_note_new(1)
        return out
    handle, _, pick, is_pend_out, _, use = rec
    _FUSED_TICK[0] += 1
    use[0] = _FUSED_TICK[0]
    res = _vb.call(handle, [cand[i] for i in pick])
    if is_pend_out:
        out = _Pending(res[0], res[1], res[2])
        conv, state = res[3], res[4]
    else:
        out, conv, state = res[0], res[1], res[2]
    # As _gdn_fused_decode_body leaves the cache.
    if rp is not None:
        c._gdn_replay = None
    if slotted is not None:
        c.commit_slotted_gdn(conv, state)
    else:
        c[0] = conv
        c[1] = state
    c.advance(1)
    return out


def _try_bound_gdn_chain(
    model, start_li: int, h, cache, ssm_mask, fold, nxt, kq_fold, kq_nxt,
    cap_ids, db, gdn_noop,
):
    """Execute 2+ consecutive warmed GDN decode layers in one GIL-released
    ``bound_call_chain`` call. Returns ``(consumed, new_h)``; ``consumed == 0``
    falls back to the per-layer path."""
    layers = model.layers
    n_layers = len(layers)
    handles: list = []
    step_extras: list = []
    out_carry_counts: list = []
    commit_before: list = []
    meta_steps: list = []  # (cache, slotted, use, is_pend_out)

    cur_pend = isinstance(h, _Pending)
    cur_carry_meta = (
        ((h.h.shape, h.h.dtype), (h.out.shape, h.out.dtype),
         (h.inject.shape, h.inject.dtype))
        if cur_pend
        else ((h.shape, h.dtype),)
    )
    B = int((h.h if cur_pend else h).shape[0])
    j = start_li
    while j < n_layers:
        layer = layers[j]
        c = cache[j]
        if (not layer.is_linear or "ple" in layer or c is None
                or j in cap_ids or layer.training
                or getattr(c, "lengths", None) is not None
                or getattr(c, "_gdn_replay", None) is not None):
            break
        if ssm_mask is not None and not (
            isinstance(ssm_mask, mx.array) and gdn_noop(ssm_mask, c)
        ):
            break
        recs = vars(layer).get("_verify_fused")
        if (recs is None or recs[0] != _VERIFY_EPOCH
                or not all(d[k] is v for d, k, v in recs[2])):
            break
        slotted = c.slotted_gdn() if hasattr(c, "slotted_gdn") else None
        if slotted is not None:
            if c.batch_size != B:
                break
            c_arrs = list(slotted)
        else:
            slots = list(c.cache)[:2]
            if len(slots) != 2 or not all(isinstance(a, mx.array) for a in slots):
                break
            if slots[1].shape[0] != B:
                break
            c_arrs = slots
        next_qsa_fold = (
            kq_fold and kq_nxt[j]
            and j + 1 < n_layers
            and j not in cap_ids
            and not layers[j + 1].is_linear
            and "ple" not in layers[j + 1]
            and isinstance(cache[j + 1], BatchQSAKVCache)
            and "indexer" in layers[j + 1].self_attn
        )
        next_gdn_fold = (
            next_qsa_fold
            or (((fold is not None and nxt[j]) or (kq_fold and kq_nxt[j]))
                and j + 1 < n_layers
                and j not in cap_ids
                and layers[j + 1].is_linear
                and "ple" not in layers[j + 1])
        )
        cand_meta = cur_carry_meta + tuple((a.shape, a.dtype) for a in c_arrs)
        key = ("decode", cur_pend, next_gdn_fold, fold is not None,
               bool(kq_fold), False, slotted is not None, cand_meta)
        rec = recs[1].get(key)
        if not isinstance(rec, tuple) or len(rec) < 6:
            break
        handle, _, pick, is_pend_out, out_carry_meta, use = rec
        carry_in_n = 3 if cur_pend else 1
        # Chain requires the carry inputs to occupy leading pick positions 0..carry_in_n-1.
        if (len(pick) < carry_in_n
                or any(pick[k] != k for k in range(carry_in_n))):
            break
        extras = [c_arrs[idx - carry_in_n] for idx in pick[carry_in_n:]]
        handles.append(handle)
        step_extras.append(extras)
        out_carry_counts.append(3 if is_pend_out else 1)
        commit_before.append(False if db.pipelined else (j in _vb._MARKS))
        meta_steps.append((c, slotted is not None, use, is_pend_out))
        cur_pend = is_pend_out
        cur_carry_meta = out_carry_meta
        j += 1

    if len(handles) < 2:
        return 0, h

    init_carry = [h.h, h.out, h.inject] if isinstance(h, _Pending) else [h]
    done, _, carry, all_extras = db.call_chain(
        handles, init_carry, step_extras, out_carry_counts, commit_before
    )
    if done == 0:
        return 0, h
    db.li = start_li + done - 1
    for k in range(done):
        c_k, is_slot_k, use_k, _ = meta_steps[k]
        _FUSED_TICK[0] += 1
        use_k[0] = _FUSED_TICK[0]
        conv, state = all_extras[k][0], all_extras[k][1]
        if is_slot_k:
            c_k.commit_slotted_gdn(conv, state)
        else:
            c_k[0] = conv
            c_k[1] = state
        c_k.advance(1)
    last_pend = meta_steps[done - 1][3]
    out_h = _Pending(carry[0], carry[1], carry[2]) if last_pend else carry[0]
    return done, out_h


def _fused_qsa_verify(layer, h, c, mask, positions, *, pend: bool = False,
                      kq_fold: bool = False):
    """One attention layer of a verify, or of a decode step (_decode_fused),
    with its two ends as recorded graphs, or None where the plain call must
    run. The first record is the stream mix and the projections but the
    indexer keys, the second the output projection, the combines and the MoE;
    both depend on the row count alone. Between them the rope, the cache
    append, the block selection and the attention core are built as the plain
    call builds them: they depend on the cache offset and length. Records
    follow the rules of _fused_gdn_verify. A decode step takes the verify's
    forms: the whole layer record with the whole forms on, and _fused_kw's
    level and keywords."""
    import mlx_kquant as kq

    is_pend_in = isinstance(h, _Pending)
    h_arr = h.h if is_pend_in else h
    if layer.training or _prof_on(h_arr.shape[1]):
        return None
    recs = vars(layer).get("_verify_fused")
    if (recs is None or recs[0] != _VERIFY_EPOCH
            or not all(d[k] is v for d, k, v in recs[2])):
        if recs is not None:
            _fused_release(recs[1])
        else:
            import weakref

            _FUSED_LAYERS.append(weakref.ref(layer))
        recs = (_VERIFY_EPOCH, RecordTable(_fused_release),
                _layer_leaves(layer, []))
        object.__setattr__(layer, "_verify_fused", recs)
    table = recs[1]
    if _fused_whole() and not isinstance(c, BatchQSAKVCache) and (
            not is_pend_in or kq_fold):
        out = _fused_qsa_whole(layer, h, c, mask, positions, table,
                               pend=pend, kq_fold=kq_fold)
        if out is not None:
            return out
    key = ((h_arr.shape, h_arr.dtype)
           if (not is_pend_in and not pend and not kq_fold)
           else (is_pend_in, bool(pend), bool(kq_fold), h_arr.shape,
                 h_arr.dtype,
                 (h.out.dtype, h.inject.dtype) if is_pend_in else None))
    rec = table.get(key)
    if rec is None:
        if not _on_gpu():
            return None
        table[key] = "plain" if _layer_has_lora(layer) else False
        return None
    if rec == "plain":
        return None
    attn = layer.self_attn
    B, L = h_arr.shape[0], h_arr.shape[1]

    def tail(hp_in, core, gate, inject):
        out = core.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = attn.o_proj(out * mx.sigmoid(gate))
        hp, mixed, inj = _mix_after(layer.hc_ffn, hp_in, out, inject,
                                    kern=True, kq_fold=kq_fold)
        return _mlp_combine(layer, hp, mixed, inj, kern=True, pend=pend)

    is_batch_qsa = isinstance(c, BatchQSAKVCache)
    if rec is False:
        if not _on_gpu():
            return None
        table[key] = "plain"
        if is_pend_in:
            hp_in, mixed, inject = _mix_after(
                layer.hc_attn, h.h, h.out, h.inject, kern=True,
                kq_fold=kq_fold)
        else:
            hp_in = h
            mixed, inject = layer.hc_attn(h)
        q, gate, k, v, ik = attn._project(mixed)
        # The indexer keys stay a lazy node outside the record, as the plain
        # call leaves them: below the sparse depth only a cache evaluation
        # reads them.
        try:
            if is_pend_in:
                ha = kq.fuse_graph(
                    [h.h, h.out, h.inject],
                    [hp_in, mixed, inject, q, gate, k, v], **_fused_kw())
            else:
                ha = kq.fuse_graph(
                    [h], [mixed, inject, q, gate, k, v], **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            ha = None
        core = (attn._attend_rows(mixed, q, k, v, ik, c, positions)
                if is_batch_qsa
                else attn._attend(mixed, q, k, v, ik, mask, c, positions))
        out = tail(hp_in, core, gate, inject)
        if ha is None:
            return out
        is_pend_out = isinstance(out, _Pending)
        want_b = [out.h, out.out, out.inject] if is_pend_out else [out]
        try:
            hb = kq.fuse_graph([hp_in, core, gate, inject], want_b,
                               **_fused_kw())
        except (ValueError, RuntimeError, TypeError):
            kq.fuse_release(ha)
            return out
        table[key] = (ha, hb, ik is None, (core.shape, core.dtype),
                      is_pend_out, _fused_use())
        _fused_note_new(2)
        return out
    ha, hb, no_ik, core_key, is_pend_out, use = rec
    _FUSED_TICK[0] += 1
    use[0] = _FUSED_TICK[0]
    if is_pend_in:
        hp_in, mixed, inject, q, gate, k, v = _vb.call(
            ha, [h.h, h.out, h.inject])
    else:
        hp_in = h
        mixed, inject, q, gate, k, v = _vb.call(ha, [h])
    ik = None if no_ik else _indexer_proj(attn.indexer.k_proj, mixed)
    core = (attn._attend_rows(mixed, q, k, v, ik, c, positions)
            if is_batch_qsa
            else attn._attend(mixed, q, k, v, ik, mask, c, positions))
    if (core.shape, core.dtype) != core_key:
        return tail(hp_in, core, gate, inject)
    res_b = _vb.call(hb, [hp_in, core, gate, inject])
    return _Pending(res_b[0], res_b[1], res_b[2]) if is_pend_out else res_b[0]


def verify_fused_stats(model) -> dict:
    """Counts and bytes of the recorded verify graphs under ``model``:
    records, how many replay Metal calls directly, and the bytes their
    programs keep (scratch pool counted once per record that uses it)."""
    import mlx_kquant as kq

    out = {"records": 0, "direct": 0, "replays": 0, "plain_runs": 0,
           "kept_bytes": 0, "program_bytes": 0, "scratch_bytes": 0,
           "pool_bytes": 0, "layouts": 0, "never_replayed": 0,
           "evicted": _FUSED_HELD[2], "refused": {}}
    for m in model.modules():
        recs = vars(m).get("_verify_fused")
        if recs is None:
            continue
        out["layouts"] += len(recs[1])
        for rec in recs[1].values():
            if not isinstance(rec, tuple):
                continue
            # The lazy state record of a gated-delta layer is not direct.
            direct = (rec[:2] if isinstance(rec[2], bool) else rec[:1])
            for handle in direct:
                out["records"] += 1
                info = kq.fused_direct_info(handle)
                out["direct"] += int(info["replays"] > 0)
                out["never_replayed"] += int(info["replays"] == 0)
                out["replays"] += info["replays"]
                out["plain_runs"] += info["plain_runs"]
                for k in ("kept_bytes", "program_bytes", "scratch_bytes"):
                    out[k] += info[k]
                out["pool_bytes"] = max(out["pool_bytes"], info["pool_bytes"])
                if info["reason"]:
                    why = info["reason"] + " " + ",".join(info["primitives"])
                    out["refused"][why] = out["refused"].get(why, 0) + 1
    return out


class PLELayer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.hc = args.hc_count
        hc_dim = self.hidden_size * self.hc
        eps = args.rms_norm_eps
        self.embedding = PLEEmbedding(args)
        emb_dim = self.embedding.n_heads * args.ple_embed_dim
        self.key_proj = nn.Linear(emb_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(emb_dim, self.hidden_size, bias=False)
        self.norm_key = GroupedRMSNorm(hc_dim, eps)
        self.norm_query = GroupedRMSNorm(hc_dim, eps)
        self.norm_conv = GroupedRMSNorm(hc_dim, eps)
        self.conv_dilation = args.ple_ngram_size
        self.conv_kernel = args.ple_conv_kernel
        self.conv_state_len = (self.conv_kernel - 1) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_dim, hc_dim, kernel_size=self.conv_kernel,
            dilation=self.conv_dilation, groups=hc_dim, bias=False)

    def _conv(self, x: mx.array, cache, fused: bool = False):
        """silu(conv) of the state and ``x``, and the conv input, which a
        ``fused`` call (one kernel, no conv input built) returns as None."""
        B = x.shape[0]
        state = None
        if cache is not None and cache[2] is not None:
            state = cache[2]
            if state.shape[0] != B:
                state = None
        if state is None:
            state = mx.zeros((B, self.conv_state_len, x.shape[-1]), dtype=x.dtype)
        state = _conv_state_in(state, x.dtype)
        if fused:
            from gmlx.models.qwen4_exp import ple_prep
            if ple_prep.enabled() and ple_prep.conv_supported(
                    state, x, self.conv1d.weight, self.conv_dilation):
                L, T = self.conv_state_len, x.shape[1]
                if cache is not None:
                    cache[2] = (mx.contiguous(x[:, -L:]) if T >= L
                                else mx.concatenate([state[:, T:], x], axis=1))
                return ple_prep.conv_silu(state, x, self.conv1d.weight,
                                          self.conv_dilation), None
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[2] = mx.contiguous(conv_input[:, -self.conv_state_len:])
        return nn.silu(self.conv1d(conv_input)), conv_input

    def rows_ahead(self, input_ids: mx.array, cache, table, mask=None) -> None:
        """Read the table rows of the call that follows with these ids and
        this cache, ahead of it. A prefill forward calls this before it
        builds its first layer: a streamed table reads the rows on the
        table stream, beside the layers ahead of this one, and what the
        block does with them is left to its own submission."""
        eff_ids = input_ids
        if (isinstance(mask, mx.array) and mask.ndim == 2
                and mask.shape == input_ids.shape):
            eff_ids = mx.where(mask, input_ids, self.embedding.eos_token_id)
        prev = self.embedding.prev_history(cache, eff_ids.shape[0])
        emb = self.embedding(eff_ids, cache, table, prev=prev, ahead=True)
        object.__setattr__(self, "_rows_ahead", (input_ids, emb))
        if not self.embedding.reads_ahead(table):
            mx.async_eval(emb)

    def _values(self, emb: mx.array, h_dtype) -> mx.array:
        values = self.value_proj(emb)
        if (h_dtype == mx.float16 and values.dtype != mx.float16
                and _ple_f16_cast()):
            values = values.astype(mx.float16)
        return values

    def _math(self, h: mx.array, emb: mx.array, state: mx.array):
        """The block from its table rows on, as a function of the stream,
        the rows and the conv state alone (no mask): the output, the conv
        input and the next conv state. What __call__ computes for a
        verify; the form a verify records (_fused_ple_verify)."""
        B, T, hc, D = h.shape
        keys = self.norm_key(self.key_proj(emb).reshape(B, T, hc, D))
        values = self._values(emb, h.dtype)
        queries = self.norm_query(h)
        gate = (keys.astype(mx.float32) * queries.astype(mx.float32)).sum(
            axis=-1, keepdims=True) * (1.0 / math.sqrt(D))
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gate = mx.sigmoid(gate).astype(h.dtype)
        gated = gate * values[:, :, None, :]
        normed = self.norm_conv(gated).reshape(B, T, hc * D)
        gated = gated.reshape(B, T, hc * D)
        conv_input = mx.concatenate(
            [_conv_state_in(state, normed.dtype), normed], axis=1)
        new_state = mx.contiguous(conv_input[:, -self.conv_state_len:])
        conv = nn.silu(self.conv1d(conv_input))
        return h + (gated + conv).reshape(B, T, hc, D), conv_input, new_state

    def __call__(self, h: mx.array, input_ids: mx.array, cache, table,
                 mask=None, gdn_sink=None, record=None) -> mx.array:
        B, T, hc, D = h.shape
        ahead = vars(self).pop("_rows_ahead", None)
        prev = self.embedding.prev_history(cache, B)
        # The rows of the last verify, kept on the layer (a cache snapshot
        # restore would drop them from the cache): (history, rows).
        kept = vars(self).get("_kept_rows") if gdn_sink is not None else None
        if ahead is not None and ahead[0] is input_ids and gdn_sink is None:
            # rows_ahead read them and moved the cache's token history on.
            emb = ahead[1]
        elif (kept is not None and vars(self).get("_take_rows") == id(cache)
                and kept[0] is prev and T <= kept[1].shape[1]):
            # The caller said this block is a leading part of the one the
            # last verify ran from this state (reuse_verify_rows): row t
            # depends on the tokens up to t, so its rows are those rows.
            self.embedding.note_history(input_ids, cache, prev)
            emb = kept[1][:, :T]
        else:
            # A decode step or a narrow prefill of a streamed table: the
            # row read goes out as the block is built. Mask left-padding to
            # EOS so batched cold prefill matches single-row n-gram hashes.
            eff_ids = input_ids
            if (isinstance(mask, mx.array) and mask.ndim == 2
                    and mask.shape == input_ids.shape):
                eff_ids = mx.where(mask, input_ids, self.embedding.eos_token_id)
            emb = self.embedding(
                eff_ids, cache, table, prev=prev,
                ahead=(gdn_sink is None and cache is not None
                       and not self.training and _ple_early()))
            if gdn_sink is not None:
                object.__setattr__(self, "_kept_rows", (prev, emb))
        if gdn_sink is not None:
            object.__setattr__(self, "_take_rows", None)
            if vars(self).get("_keep_built"):
                # keep_built_verify_rows: the rows of each verify built
                # ahead, beside the last one's.
                object.__setattr__(self, "_built_rows",
                                   vars(self).get("_built_rows", ()) + (emb,))
        if (gdn_sink is not None and _ple_early()
                and not vars(self).get("_hold_rows")):
            # A verify: the rows depend on the tokens alone, and a
            # streamed table reads them on the table stream. Submitted
            # here, the read runs while the host builds and encodes the
            # rest of the forward, which otherwise stops the GPU for it.
            # Not while the caller holds the rows (hold_verify_rows): a
            # verify built ahead that may be dropped reads them with its
            # own submission.
            mx.async_eval(emb)
        if record is not None and gdn_sink is not None and mask is None:
            # A verify: the block from here on through its record.
            got = record(self, h, emb, cache)
            if got is not None:
                gdn_sink.append({
                    "kind": "ple", "cache": cache, "prev": prev,
                    "ids": input_ids, "ctx": self.embedding.context_len,
                    "conv_input": got[1], "L": self.conv_state_len,
                })
                return got[0]
        keys = self.norm_key(self.key_proj(emb).reshape(B, T, hc, D))
        values = self._values(emb, h.dtype)
        queries = self.norm_query(h)
        gate = (keys.astype(mx.float32) * queries.astype(mx.float32)).sum(
            axis=-1, keepdims=True) * (1.0 / math.sqrt(D))
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gate = mx.sigmoid(gate).astype(h.dtype)
        gated = gate * values[:, :, None, :]
        normed = self.norm_conv(gated).reshape(B, T, hc * D)
        gated = gated.reshape(B, T, hc * D)
        if isinstance(mask, mx.array) and mask.ndim == 2 and mask.shape[0] == B:
            gated = mx.where(mask[..., None], gated, 0)
            normed = mx.where(mask[..., None], normed, 0)
        conv, conv_input = self._conv(
            normed, cache, fused=gdn_sink is None and not self.training)
        if gdn_sink is not None:
            gdn_sink.append({
                "kind": "ple", "cache": cache, "prev": prev, "ids": input_ids,
                "ctx": self.embedding.context_len, "conv_input": conv_input,
                "L": self.conv_state_len,
            })
        return h + (gated + conv).reshape(B, T, hc, D)


class _F32RowLinear(nn.Linear):
    """A half-weight projection that reads float32 or half rows up to 16
    without casting its weight. Float32 takes kq.skinny_matmul at 1 or 9 to 16
    rows and the M-stationary gemv at 2 to 8 rows; half inputs take
    kq.skinny_matmul at 1, 8 to 16, or wide 2 to 7 row shapes."""

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight
        K = x.shape[-1]
        rows = x.size // K if x.ndim >= 2 else 0
        if not self.training and 1 <= rows <= 16 and K % 4 == 0:
            if x.dtype == mx.float32:
                if rows == 1 and not _row1_gemv():
                    if _row1_mlx_on() and _row1_mlx_fits(w):
                        return _row1_mlx(x.reshape(1, K), w).reshape(
                            *x.shape[:-1], w.shape[0])
                    fn = _kq_skinny(x.dtype, w.dtype)
                    if fn is not None:
                        return fn(x.reshape(1, K), w).reshape(
                            *x.shape[:-1], w.shape[0])
                elif rows >= 9 and K % 8 == 0 and (fn := _kq_skinny(x.dtype, w.dtype)) is not None:
                    return fn(x.reshape(rows, K), w).reshape(
                        *x.shape[:-1], w.shape[0])
                elif (gemv := _gp_head_gemv()) is not None:
                    y = gemv(x.reshape(1, rows, K), w)
                    return y.reshape(*x.shape[:-1], w.shape[0])
            elif (x.dtype in (mx.bfloat16, mx.float16) and K % 8 == 0
                  and (rows == 1 or rows >= 8
                       or (w.shape[0] >= 2048 and K >= 2048
                           and 2 <= rows <= 7))
                  and (fn := _kq_skinny(x.dtype, w.dtype)) is not None):
                return fn(x.reshape(rows, K), w).reshape(
                    *x.shape[:-1], w.shape[0])
        return super().__call__(x)


# One float32 row on a half weight with the sums of MLX's float32 gemv
# (gemv_float32 at bn 1, sm 1, sn 32, tm 4, tn 4: lane l takes inputs
# 128 i + 4 l to + 3 in order, then a shuffle-down tree), so the result has
# the bits of x @ w.astype(float32).T while it reads the half weight. A
# row's sums do not depend on how rows are spread, so R rows a simdgroup,
# B simdgroups a threadgroup and U steps of loads issued ahead are free.
# One row a simdgroup is the fastest in a decode step, where sibling
# projections share the GPU; U and B move it little.
_ROW1_MLX_SRC = r"""
    const int K = int(w_shape[1]);
    const int N = int(w_shape[0]);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int row0 = (int(threadgroup_position_in_grid.x) * B + sg) * R;
    if (row0 >= N) return;
    float res[R];
    for (int r = 0; r < R; ++r) res[r] = 0.0f;
    const int iters = K / 128;
    const device WT* wb = w + (size_t)row0 * K + 4 * lane;
    const device float* xb = x + 4 * lane;
    for (int i0 = 0; i0 < iters; i0 += U) {
        float4 xv[U];
        float4 wv[U][R];
        for (int u = 0; u < U; ++u) {
            if (i0 + u < iters) {
                xv[u] = *(const device float4*)(xb + 128 * (i0 + u));
                for (int r = 0; r < R; ++r)
                    wv[u][r] = float4(*(const device vec<WT, 4>*)(
                        wb + (size_t)r * K + 128 * (i0 + u)));
            }
        }
        for (int u = 0; u < U; ++u) {
            if (i0 + u < iters) {
                for (int r = 0; r < R; ++r) {
                    res[r] += wv[u][r][0] * xv[u][0];
                    res[r] += wv[u][r][1] * xv[u][1];
                    res[r] += wv[u][r][2] * xv[u][2];
                    res[r] += wv[u][r][3] * xv[u][3];
                }
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (ushort sn = 16; sn >= 1; sn >>= 1)
            res[r] += simd_shuffle_down(res[r], sn);
    if (lane == 0)
        for (int r = 0; r < R; ++r) y[row0 + r] = res[r];
"""
_ROW1_MLX_R, _ROW1_MLX_U, _ROW1_MLX_B = 1, 2, 4


@functools.lru_cache(maxsize=None)
def _row1_mlx_kernel():
    return mx.fast.metal_kernel(
        name="gmlx_q4_row1_mlx_order", input_names=["x", "w"],
        output_names=["y"], source=_ROW1_MLX_SRC)


def _row1_mlx_fits(w) -> bool:
    """The weights this route takes: whole 128-input steps, N in fours and
    K under 16 N (from there MLX splits K across simdgroups). The kernel
    reads any N; a weight off the fours keeps kq.skinny_matmul and its
    sums."""
    return (w.ndim == 2 and w.shape[1] % 128 == 0
            and w.shape[0] % 4 == 0
            and w.shape[1] < 16 * w.shape[0]
            and w.dtype in (mx.bfloat16, mx.float16))


def _row1_mlx(x, w):
    """x [1, K] float32, w [N, K] half -> [1, N] float32 with the bits of
    ``x @ w.astype(mx.float32).T``."""
    N = w.shape[0]
    rb = _ROW1_MLX_R * _ROW1_MLX_B
    return _row1_mlx_kernel()(
        inputs=[x, w],
        template=[("WT", w.dtype), ("R", _ROW1_MLX_R), ("U", _ROW1_MLX_U),
                  ("B", _ROW1_MLX_B)],
        grid=(32 * ((N + rb - 1) // rb), _ROW1_MLX_B, 1),
        threadgroup=(32, _ROW1_MLX_B, 1),
        output_shapes=[(1, N)], output_dtypes=[mx.float32])[0]


def _row1_mlx_on() -> bool:
    """One float32 row takes the MLX-order kernel on the GPU
    (``GMLX_Q4_ROW1_MLX=0`` keeps kq.skinny_matmul)."""
    return _row1_mlx_lever() and mx.default_device().type == mx.DeviceType.gpu


@functools.lru_cache(maxsize=None)
def _row1_mlx_lever() -> bool:
    return env_bool("GMLX_Q4_ROW1_MLX", True)


@functools.lru_cache(maxsize=None)
def _row1_gemv() -> bool:
    """``GMLX_Q4_ROW1_GEMV=1``: one float32 row takes the head gemv too
    (other sums than kq.skinny_matmul's)."""
    return env_bool("GMLX_Q4_ROW1_GEMV", False) and _gp_head_gemv() is not None


def _gp_head_gemv():
    """gdn_patches._f16_head_gemv when its kernel exists, else None."""
    from gmlx.upstream import gdn_patches as _gp
    return _gp._f16_head_gemv if _gp._F16_HEAD_GEMV is not None else None


# A gated-delta weight cut from these projections keeps them plain:
# gdn_patches._live_cat reads the cut only while they are nn.Linear.
_CAT_MEMBERS = (("_gdn_zba_weight", ("in_proj_z", "in_proj_b", "in_proj_a")),
                ("_gdn_ba_weight", ("in_proj_b", "in_proj_a")))


def _f32_row_linears(model, owners=(None,)) -> int:
    """Swap the bias-free half-weight nn.Linear projections of the decoder
    layers (the indexer's keep their own route) to _F32RowLinear.
    ``owners`` adds module types whose projections swap too. Children held
    under a ``_`` name (a drafter's reference to the target head) and the
    members of a gated-delta weight cut stay as they are. The half-weight
    vocabulary head of the backbone's owner swaps too
    (``GMLX_Q4_F32_HEAD=0`` keeps it). ``GMLX_Q4_F32_SKINNY=0`` keeps
    nn.Linear."""
    from gmlx.envflags import env_bool
    if not env_bool("GMLX_Q4_F32_SKINNY", True):
        return 0
    kinds = (DecoderLayer, HyperConnection) + tuple(
        o for o in owners if o is not None)
    keep = set()
    for m in model.modules():
        for slot, names in _CAT_MEMBERS:
            if getattr(m, slot, None) is not None:
                keep.update(id(getattr(m, k, None)) for k in names)
    n = 0
    for layer in model.modules():
        if not isinstance(layer, kinds):
            continue
        for path, m in layer.named_modules():
            parts = path.split(".")
            if (type(m) is nn.Linear and "bias" not in m
                    and "indexer" not in parts
                    and not any(p.startswith("_") for p in parts)
                    and id(m) not in keep
                    and m.weight.dtype in (mx.bfloat16, mx.float16)):
                m.__class__ = _F32RowLinear
                n += 1
    # The vocabulary head beside the backbone (the text model and the
    # vision wrapper's language model) reads the float32 hidden row the
    # same way on an all-float file.
    head = (model.get("lm_head")
            if isinstance(model.get("model"), Qwen4ExpModel) else None)
    if (type(head) is nn.Linear and "bias" not in head
            and head.weight.dtype in (mx.bfloat16, mx.float16)
            and env_bool("GMLX_Q4_F32_HEAD", True)):
        head.__class__ = _F32RowLinear
        n += 1
    return n


# The codecs of attn_qkv_gate whose joined call is checked for the bits of
# the two calls (test_qwen4exp_qkvz_rows); others keep the two calls.
_QKVZ_CODECS = frozenset({"q8_0", "q6_k", "q5_k", "q4_k"})


def _join_qkvz_rows(gdn) -> bool:
    """Arm a GDN layer's in_proj_qkv and in_proj_z as one call on the
    file's merged attn_qkv_gate rows, which the two members view
    (gguf_layout.take_joined_rows): no copy, no added memory, the bits of
    the two calls. Supports k-quant and flat half-float linears.
    ``GMLX_Q4_QKVZ_ROWS=0`` keeps the two calls."""
    from gmlx.envflags import env_bool
    from gmlx.load.gguf_layout import take_joined_rows
    from gmlx.load.planar_int8 import KQuantInt8Linear, view_int8_rows
    from gmlx.load.row_fusion import view_float_rows, view_kquant_rows

    if "_qkvz_rows" in gdn.__dict__:
        return True
    qm, zm = gdn.get("in_proj_qkv"), gdn.get("in_proj_z")
    if not isinstance(qm, nn.Module) or not isinstance(zm, nn.Module):
        return False
    wq, wz = qm.get("weight"), zm.get("weight")
    if wq is None or wz is None:
        return False
    merged = take_joined_rows(wq, wz)
    if merged is None or not env_bool("GMLX_Q4_QKVZ_ROWS", True):
        return False
    fused = view_kquant_rows((qm, zm), merged, gdn.hidden_size)
    if fused is not None:
        if fused.kquant_type not in _QKVZ_CODECS:
            return False
    elif type(qm) is KQuantInt8Linear and type(zm) is KQuantInt8Linear:
        merged_qs = take_joined_rows(qm.qscale, zm.qscale)
        fused = view_int8_rows((qm, zm), merged, merged_qs)
        if fused is None:
            return False
    else:
        fused = view_float_rows((qm, zm), merged, (nn.Linear, _F32RowLinear))
        if fused is None:
            return False
    fused.eval()
    gdn.__dict__["_qkvz_rows"] = (fused, wq.shape[0], qm, zm, wq, wz)
    return True


def prepare_runtime(model) -> dict:
    """Arm the owned kernel routes after the weights are loaded: the fused
    S=1 GDN decode kernel (``GMLX_FUSED_GDN=0`` disables), the
    concatenated b/a decay matvec it consumes, and the one-kernel verify
    (``GMLX_GDN_VERIFY_V2=0`` keeps the two-kernel states form). Returns
    counts for the load log."""
    import gmlx.upstream.gdn_patches as _gp
    from gmlx.envflags import env_bool

    global _VERIFY_BLOCKED
    # Each load starts with the recorded verify on: a model that swaps its
    # weights around its layer calls turns it off again at its next call.
    _VERIFY_BLOCKED = False
    counts = {"gdn_fused": 0, "gdn_ba_cat": 0, "gdn_fused_verify": 0}
    want = env_bool("GMLX_FUSED_GDN", True)
    fused = want and _gp._gdn_fused_decode_kernel is not None
    fused_verify = want and _gp._gdn_fused_verify_kernel is not None
    cat_ba = env_bool("GMLX_GDN_BA_CAT", True)
    for m in model.modules():
        if isinstance(m, DecoderLayer):
            # The mixers ask their layer which modules read their rows.
            m.hc_attn.__dict__["_hcmix_owner"] = (weakref.ref(m), "attn")
            m.hc_ffn.__dict__["_hcmix_owner"] = (weakref.ref(m), "ffn")
        if isinstance(m, GatedDeltaNet):
            m._fused_decode = fused
            m._fused_verify = fused_verify
            m._verify_v2 = fused_verify and _gp.gdn_verify_v2_default()
            counts["gdn_fused"] += int(fused)
            counts["gdn_fused_verify"] += int(fused_verify)
            if fused and cat_ba and _gp._gdn_try_cat_ba(m):
                counts["gdn_ba_cat"] += 1
    counts["f32_row_linear"] = _f32_row_linears(model)
    for m in model.modules():
        if isinstance(m, GatedDeltaNet) and fused and _join_qkvz_rows(m):
            counts["gdn_qkvz_rows"] = counts.get("gdn_qkvz_rows", 0) + 1
    from gmlx.load.gguf_layout import clear_joined_rows

    clear_joined_rows()
    # On qwen4exp blocks with q8_0 routed experts and a half-float shared
    # expert, _moe_tail_kern (1 row) and _moe_down_tail_kern (2..8 rows when
    # inter is a non-zero multiple of 256) fuse the HC combine; from 9 rows
    # up, expert grouping in the folded bf16/f16 MoE kernels wins instead.
    has_tail = _moe_tail_kernel() is not None
    has_down_tail = _moe_down_tail_kernel() is not None
    if has_tail or has_down_tail:
        for m in model.modules():
            if (type(m).__name__ == "_FusedKQuantMoeBlock"
                    and getattr(m, "_kq_shexp_fold", True)
                    and not getattr(m, "_kq_fold_skip_t", ())
                    and getattr(m.switch_mlp.down_proj, "kquant_type", None) == "q8_0"
                    and isinstance(m.shared_expert.down_proj, nn.Linear)):
                inter = m.switch_mlp.gate_proj.weight.shape[1]
                skip_t = ((1,) if has_tail else ()) + (
                    (2, 3, 4, 5, 6, 7, 8)
                    if has_down_tail and inter >= 256 and inter % 256 == 0
                    else ()
                )
                if skip_t:
                    object.__setattr__(m, "_kq_fold_skip_t", skip_t)
    counts["hc_fold"] = arm_fold(model)
    return counts


_UNSET = object()


class _FoldLater:
    """The fold's form of a load off the GPU (hc_fold.lever_form, read at
    load), which the model and each mixer take up at their first use on
    the GPU."""

    __slots__ = ("form",)

    def __init__(self, form):
        self.form = form


def arm_fold(model, form=_UNSET) -> int:
    """Read the fold's form once (hc_fold.fold_form: ``GMLX_Q4_HC_FOLD``
    and kq's ``KQ_HC_*`` levers as they stand at load) and arm every
    one-row mixer of the model with it; ``form`` sets it instead (None
    turns the fold off). A load off the GPU reads the levers the same way
    and holds the form in a ``_FoldLater`` until the first use on the GPU.
    Returns the mixers armed on the GPU."""
    if form is _UNSET:
        if _on_gpu():
            form = _hc_fold_form()
        else:
            form = _hc_lever_form()
            form = _FoldLater(form) if form is not None else None
    n = 0
    for m in model.modules():
        if isinstance(m, Qwen4ExpModel):
            m.__dict__["_hc_fold"] = form
            m.__dict__.pop("_hc_fold_next", None)
        elif isinstance(m, DecoderLayer):
            m.hc_attn.arm_fold(form)
            m.hc_ffn.arm_fold(form)
            n += 2 if form is not None and type(form) is not _FoldLater else 0
    return n


def _row_window(x: mx.array, starts, width: int) -> mx.array:
    """``x[r, starts[r]:starts[r] + width]`` for each row ``r`` of a
    ``[B, S, ...]`` array."""
    B = x.shape[0]
    pos = (mx.array(starts, dtype=mx.int32)[:, None]
           + mx.arange(width, dtype=mx.int32)[None])
    pos = mx.broadcast_to(pos.reshape(B, width, *([1] * (x.ndim - 2))),
                          (B, width, *x.shape[2:]))
    return mx.contiguous(mx.take_along_axis(x, pos, axis=1))


def _rerun_gdn_rows(e, n) -> None:
    """The unfused GDN rollback of a batch whose rows kept different
    prefixes: each row re-runs its own prefix from its pre-verify state."""
    cache, layer, x, mask = e["cache"], e["layer"], e["inputs"], e["mask"]
    pre_conv, pre_state = e["pre"]
    convs, states = [], []
    for r, nr in enumerate(n):
        c = ArraysCache(size=2)
        c[0] = None if pre_conv is None else pre_conv[r:r + 1]
        c[1] = None if pre_state is None else pre_state[r:r + 1]
        m = mask[r:r + 1, :nr] if isinstance(mask, mx.array) else mask
        layer(x[r:r + 1, :nr], mask=m, cache=c,
              stream_dtype=e.get("stream_dtype"))
        convs.append(c[0])
        states.append(c[1])
    cache[0] = mx.concatenate(convs, axis=0)
    cache[1] = mx.concatenate(states, axis=0)


def rollback_verify_sink(sink, n) -> None:
    """Rewind the recurrent caches after an MTP verify forward over ``S``
    positions to the state after its first ``n`` (the accepted prefix).
    ``n`` is an int for every row or one count per row.

    GDN: after the one-kernel verify the cache is left as the block's start
    plus a replay of its first ``n`` records and conv rows, which the next
    fused kernel runs in its prologue. After the two-kernel verify the conv
    state is a window of the recorded conv input and the scan state is the
    kernel's per-position intermediate; without either (unfused path) the
    layer is re-run over the prefix from its pre-verify state. PLE: both the token history and the conv state are
    windows of recorded arrays. KV caches are trimmed by the caller.
    """
    if not isinstance(n, int):
        n = [int(x) for x in n]
        if len(set(n)) == 1:
            n = n[0]
    rows = not isinstance(n, int)
    for e in sink:
        cache = e["cache"]
        if cache is None:
            continue
        if e["kind"] == "gdn":
            K = e["K"]
            if e.get("records") is not None:
                import gmlx.upstream.gdn_patches as _gp

                rec, conv = e["records"], e["conv"]
                _gp.set_gdn_replay(cache, rec.base, rec.records, n)
                _gp.set_gdn_conv(cache, conv.base, conv.rows, n)
                continue
            if e["inter"] is not None:
                if rows:
                    # The intermediates cover positions 0 .. S-2; a row that
                    # kept all S keeps the state the verify left.
                    S = e["inter"].shape[1] + 1
                    cache[0] = _row_window(e["conv_input"], n, K - 1)
                    inter = _row_window(
                        e["inter"], [min(x, S - 1) - 1 for x in n], 1)[:, 0]
                    whole = mx.array([x >= S for x in n]).reshape(
                        -1, *([1] * (inter.ndim - 1)))
                    cache[1] = mx.where(whole, cache[1].astype(inter.dtype),
                                        inter)
                    continue
                cache[0] = mx.contiguous(e["conv_input"][:, n:n + K - 1, :])
                cache[1] = mx.contiguous(e["inter"][:, n - 1])
                continue
            if rows:
                _rerun_gdn_rows(e, n)
                continue
            cache[0], cache[1] = e["pre"]
            mask = e["mask"]
            if isinstance(mask, mx.array):
                mask = mask[:, :n]
            e["layer"](e["inputs"][:, :n], mask=mask, cache=cache,
                       stream_dtype=e.get("stream_dtype"))
        elif e["kind"] == "ple":
            if rows:
                hist = mx.concatenate(
                    [e["prev"], e["ids"].astype(mx.int64)], axis=1)
                cache[3] = _row_window(hist, n, e["ctx"])
                cache[2] = _row_window(e["conv_input"], n, e["L"])
                continue
            hist = mx.concatenate([e["prev"], e["ids"][:, :n].astype(mx.int64)],
                                  axis=1)
            cache[3] = mx.contiguous(hist[:, -e["ctx"]:])
            cache[2] = mx.contiguous(e["conv_input"][:, n:n + e["L"], :])


# Layers and model


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = args.layer_types[layer_idx] == "linear_attention"
        eps = args.rms_norm_eps
        self.hc_attn = HyperConnection(args.hidden_size, args.hc_count,
                                       args.hc_lowrank, eps)
        self.hc_ffn = HyperConnection(args.hidden_size, args.hc_count,
                                      args.hc_lowrank, eps)
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(args)
        else:
            self.self_attn = Attention(args, layer_idx)
        if args.num_experts > 0:
            self.mlp = SparseMoeBlock(args)
        else:
            self.mlp = MLP(args.hidden_size, args.ffn_width(layer_idx))
        if layer_idx in args.ple_layer_ids:
            self.ple = PLELayer(args)

    def __call__(self, h, input_ids: mx.array, mask=None, cache=None,
                 ple_table=None, gdn_sink=None, positions=None,
                 fold=None, pend: bool = False, kq_fold: bool = False):
        """``h``: the streams, or the layer before's last combine as a
        _Pending, which the first mixer folds in. ``fold``: the form of
        hc_fold the model read for this forward of one row, or None for
        no fold. ``kq_fold``: fold combines into kq.hc_lowrank_mix for
        up to 32 rows. With ``pend`` this layer's last combine may come
        back as a _Pending."""
        comb = None
        hc_max = _kq_hc_mix_max_rows()
        if isinstance(h, _Pending):
            rows_p = h.h.shape[0] * h.h.shape[1]
            kq_pend = (
                kq_fold and not self.training and not _prof_on(h.h.shape[1])
                and 1 <= rows_p <= hc_max
                and (h.h.dtype == mx.float32
                     or (rows_p > 8 and _kq_hc_mix_can_combine_half()
                         and h.h.dtype == self.hc_attn.norm.weight.dtype))
                and self.hc_attn.kq_foldable())
            prefill_pend = (
                not kq_pend and not self.training and not _prof_on(h.h.shape[1])
                and rows_p > 16
                and self.hc_attn.fold_prefill_ok(
                    h.h.dtype, h.h.shape[2], h.h.shape[3]))
            if ("ple" in self or self.training or _prof_on(h.h.shape[1])
                    or (fold is None and not kq_pend and not prefill_pend)):
                h = h.resolve(kern=not self.training)
            else:
                comb, h = h, h.h
        prof = _prof_on(h.shape[1])
        li = self.layer_idx
        if prof:
            import time
            if li == 0:
                _PROF_CALLS[0] += 1
            mx.eval(h)
            t0 = time.perf_counter()
        if "ple" in self:
            h = self.ple(h, input_ids, cache, ple_table, mask, gdn_sink=gdn_sink)
            if prof:
                t0 = _prof_mark("ple", li, h, t0)
        # A decode mixer also writes its float32 row in 16 bits, which the
        # GDN's k-quant b and a rows would cast it to.
        x16 = ([] if self.is_linear and h.shape[1] == 1 and not prof
               and not self.training and _mixed16() else None)
        if comb is not None:
            h, mixed, inject = _mix_after(self.hc_attn, *comb, x16=x16,
                                          form=fold, kq_fold=kq_fold)
        else:
            mixed, inject = self.hc_attn(h, x16=x16)
        if prof:
            t0 = _prof_mark("hc", li, (mixed, inject), t0)
        if self.is_linear:
            out = self.linear_attn(
                mixed, mask=mask, cache=cache, gdn_sink=gdn_sink,
                stream_dtype=_gdn_stream(self, h, mixed),
                x16=x16[0] if x16 else None)
        else:
            out = self.self_attn(mixed, mask=mask, cache=cache,
                                 positions=positions)
        if prof:
            t0 = _prof_mark("gdn" if self.is_linear else "attn", li, out, t0)
        if not prof:
            h, mixed, inject = _mix_after(self.hc_ffn, h, out, inject,
                                          kern=not self.training, form=fold,
                                          kq_fold=kq_fold)
            return _mlp_combine(
                self, h, mixed, inject, kern=not self.training,
                pend=pend and (fold is not None
                               or (kq_fold and 1 <= h.shape[0] * h.shape[1] <= hc_max
                                   and (h.dtype == mx.float32
                                        or (h.shape[0] * h.shape[1] > 8
                                            and _kq_hc_mix_can_combine_half()
                                            and h.dtype == self.hc_ffn.norm.weight.dtype)))
                               or (h.shape[0] * h.shape[1] > 16
                                   and h.dtype in (mx.float16, mx.bfloat16)
                                   and _hc_kerns() is not None)))
        h = _hc_combine(h, out, inject, kern=not self.training)
        mixed, inject = self.hc_ffn(h)
        t0 = _prof_mark("hc", li, (h, mixed, inject), t0)
        out = self.mlp(mixed)
        t0 = _prof_mark("ffn", li, out, t0)
        h = _hc_combine(h, out, inject, kern=not self.training)
        _prof_mark("hc", li, h, t0)
        return h


class Qwen4ExpModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.hc = args.hc_count
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.hc_head = HyperConnection(args.hidden_size, args.hc_count,
                                       args.hc_lowrank, args.rms_norm_eps,
                                       inject=False)
        if args.ple_layer_ids:
            # The PLE row table (wire bytes at load; KQuantEmbedding gathers
            # and dequantizes only the touched rows).
            self.ple_embed = nn.Embedding(max(int(args.ple_table_rows), 1),
                                          args.ple_embed_dim)
        self.ssm_idx = next(
            (i for i, t in enumerate(args.layer_types) if t == "linear_attention"), 0)
        self.fa_idx = next(
            (i for i, t in enumerate(args.layer_types) if t == "full_attention"), 0)
        attn = [layer.self_attn for layer in self.layers if not layer.is_linear]
        self._all_qsa = all(a.ratio > 0 for a in attn)
        # The batch mask comes from the first attention layer's cache. Where
        # that layer is QSA and another is plain, a cache of one cache per
        # row on it would build no mask for the plain layer's padding, so
        # the QSA rows join the padded batch class (QSAKVCache.dense_lift).
        self._qsa_dense_batch = (bool(attn) and attn[0].ratio > 0
                                 and not self._all_qsa)

    def _cap_tap(self, h: mx.array, li: int) -> mx.array:
        # Qwen4 DFlash2 captures the next layer's attention mix (or hc_head on
        # the last layer). Qwen3.8-Flash-Next keeps h.mean(axis=2) unless
        # GMLX_Q4_CAP_ATTN_MIX overrides.
        if not env_bool("GMLX_Q4_CAP_ATTN_MIX", is_qwen4(self.args)):
            return h.mean(axis=2)
        if li + 1 < len(self.layers):
            return self.layers[li + 1].hc_attn(h)[0]
        return self.hc_head(h)

    def _fold_form_later(self, later):
        """The fold's form of a model loaded off the GPU: kept from the
        first call on the GPU, None before it."""
        if not _on_gpu():
            return None
        form = later.form
        self.__dict__["_hc_fold"] = form
        self.__dict__.pop("_hc_fold_next", None)
        return form

    def _fold_next(self) -> tuple:
        """Per layer, whether its last combine may go to the next layer's
        mixer: that layer has no PLE block and its hc_attn a fold plan.
        Kept for the verify epoch; a mixer that then declines runs the
        combine itself (``_mix_after``)."""
        c = self.__dict__.get("_hc_fold_next")
        if c is None or c[0] != _VERIFY_EPOCH:
            ls = self.layers
            c = (_VERIFY_EPOCH, tuple(
                i + 1 < len(ls) and "ple" not in ls[i + 1]
                and ls[i + 1].hc_attn.foldable() for i in range(len(ls))))
            if not _on_gpu():
                return c[1]
            self.__dict__["_hc_fold_next"] = c
        return c[1]

    def _kq_fold_next(self) -> tuple:
        """Per layer, whether its last combine may fold into the next layer's
        hc_attn via kq.hc_lowrank_mix(combine_out=..., combine_inj=...)."""
        c = self.__dict__.get("_hc_kq_fold_next")
        if c is None or c[0] != _VERIFY_EPOCH:
            ls = self.layers
            c = (_VERIFY_EPOCH, tuple(
                i + 1 < len(ls) and "ple" not in ls[i + 1]
                and ls[i + 1].hc_attn.kq_foldable() for i in range(len(ls))))
            if not _on_gpu():
                return c[1]
            self.__dict__["_hc_kq_fold_next"] = c
        return c[1]

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None,
                 return_streams: bool = False, gdn_sink=None, position_ids=None,
                 capture=None, keep_last: int | None = None):
        """``capture`` is ``(layer_ids, sink)``: each listed layer's capture
        tap (next layer's ``hc_attn`` mix, or ``hc_head`` on the last layer,
        on Qwen4; ``hc_stream_mean`` elsewhere) is appended to
        ``sink`` for the DFlash drafter."""
        cap_ids, cap_sink = capture if capture is not None else ((), None)
        # One device read a forward: a forward off the GPU after calls on
        # it drops the kernel choices they kept.
        if not _on_gpu() and _gpu_choices_kept():
            _forget_gpu_choices()
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        B, T, D = h.shape
        h = mx.broadcast_to(h[:, :, None, :], (B, T, self.hc, D))
        # A verify whose records go to command buffers of ours as they are
        # reached (verify_bound), or None. Its input goes to the GPU first:
        # after a row cut the GPU idles until this submission.
        vb = _vb.current() if gdn_sink is not None else None
        if vb is not None:
            vb.submit([h])
        if cache is None:
            cache = [None] * len(self.layers)
        if self._qsa_dense_batch:
            # A restored row's QSA caches are rebuilt from its record, not
            # by make_cache, and every row runs at least its last prompt
            # token here before it joins a batch.
            for c in cache:
                if isinstance(c, QSAKVCache):
                    c.dense_lift = True
        if isinstance(cache[self.fa_idx], BatchQSAKVCache) and not self._all_qsa:
            # The batch mask comes from that layer's cache, which builds
            # none: a plain attention layer would attend its padding.
            raise NotImplementedError(
                "batched decode needs every attention layer on the QSA cache")
        probe = h[:, :, 0, :]
        fa_mask = create_attention_mask(probe, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(probe, cache[self.ssm_idx])
        table = self.ple_embed if "ple_embed" in self else None
        pipeline = (gdn_sink is None and T >= _PIPELINE_MIN_ROWS
                    and not self.training and _prefill_pipeline())
        # The layer a pipelined forward does not submit, or -1.
        lazy = len(self.layers) - 1 if pipeline and _last_lazy() else -1
        # A batched verify submits every ``vpipe`` layers (_verify_pipeline).
        vpipe = (_verify_pipeline() if gdn_sink is not None and B > 1
                 and vb is None and not self.training else 0)
        if pipeline and _ple_early():
            for layer, c in zip(self.layers, cache):
                if "ple" in layer:
                    layer.ple.rows_ahead(inputs, c, table, mask=ssm_mask)
        # Read once a forward, so the records off cost a layer one test; a
        # weight swap inside a layer call still turns them off at once.
        decode = (_DECODE_FUSED is not False and gdn_sink is None and T == 1
                  and 1 <= B <= 32 and _decode_fused(B)
                  and not any("_gmlx_capture_idx" in ly.__dict__
                              for ly in self.layers))
        db = None
        if (vb is None and decode and not self.training
                and not _prof_on(1) and not _VERIFY_BLOCKED):
            db = _vb.begin_decode(B)
            if db is not None:
                vb = db
                vb.submit([h])
        # One plain row: a layer's last combine goes to the next layer's
        # mixer as a _Pending (HyperConnection.fold), where that layer
        # takes the plain call below, has no PLE block and no tap reads
        # the streams between them.
        fold = (self.__dict__.get("_hc_fold") if gdn_sink is None
                and T == 1 and B == 1 and not pipeline
                and not vpipe and not self.training else None)
        if type(fold) is _FoldLater:
            fold = self._fold_form_later(fold)
        nxt = self._fold_next() if fold is not None else None
        hc_max = _kq_hc_mix_max_rows()
        kq_fold = ((gdn_sink is None or B > 1 or env_bool("GMLX_Q4_KQ_FOLD_B1", True)) and 1 <= B * T <= hc_max
                   and not pipeline and not self.training
                   and _kq_hc_mix_has_combine())
        kq_nxt = self._kq_fold_next() if kq_fold else None
        qsa_kf_b1 = env_bool("GMLX_Q4_QSA_KF_B1", True)
        from gmlx.upstream.gdn_patches import _mask_excludes_nothing as _gdn_noop
        n_layers = len(self.layers)
        try:
            li = 0
            while li < n_layers:
                if (db is not None and db.live and decode
                        and not _VERIFY_BLOCKED):
                    consumed, h = _try_bound_gdn_chain(
                        self, li, h, cache, ssm_mask, fold, nxt, kq_fold,
                        kq_nxt, cap_ids, db, _gdn_noop,
                    )
                    if consumed > 0:
                        li += consumed
                        continue
                layer = self.layers[li]
                c = cache[li]
                mask = ssm_mask if layer.is_linear else fa_mask
                ssm_ok = (mask is None or (isinstance(mask, mx.array)
                                           and _gdn_noop(mask, c)))
                if vb is not None:
                    vb.layer(li)
                    if li == self.fa_idx and type(c) is QSAKVCache:
                        # Here, not ahead of the first layer: the GPU runs the
                        # layers below while the host prepares.
                        _vb.prepare(_bound_prepare, self, cache,
                                    h.h if isinstance(h, _Pending) else h, vb)
                if (_VERIFY_LAYER_HOOK is not None and gdn_sink is not None
                        and not (vb is not None and vb.live)):
                    # Not under a bound verify: a mark is a lazy node, the
                    # session sets its own boundaries, and a streamed mark's
                    # submit would read the session's open buffer.
                    if isinstance(h, _Pending):
                        h = h.resolve()
                    h = _VERIFY_LAYER_HOOK(li, h)
                next_qsa_fold = (
                    kq_fold and kq_nxt[li]
                    and li + 1 < n_layers
                    and li not in cap_ids
                    and not self.layers[li + 1].is_linear
                    and "ple" not in self.layers[li + 1]
                    and isinstance(cache[li + 1], BatchQSAKVCache)
                    and "indexer" in self.layers[li + 1].self_attn)
                next_gdn_fold = (
                    next_qsa_fold
                    or (((fold is not None and nxt[li]) or (kq_fold and kq_nxt[li]))
                        and li + 1 < n_layers
                        and li not in cap_ids
                        and self.layers[li + 1].is_linear
                        and "ple" not in self.layers[li + 1]))
                vpipe_cut = bool(
                    vpipe and (li + 1) % vpipe == 0 and li + 1 < n_layers)
                hook_on = (_VERIFY_LAYER_HOOK is not None and gdn_sink is not None
                           and not (vb is not None and vb.live))
                verify_pend = (
                    kq_fold and bool(kq_nxt) and kq_nxt[li]
                    and not vpipe_cut and not hook_on and li not in cap_ids
                    and li + 1 < n_layers
                    and "ple" not in self.layers[li + 1]
                    and (self.layers[li + 1].is_linear
                         or ((isinstance(cache[li + 1], BatchQSAKVCache)
                              or (qsa_kf_b1
                                  and isinstance(cache[li + 1], QSAKVCache)
                                  and _verify_fused_qsa()))
                             and "indexer" in self.layers[li + 1].self_attn)))
                if (gdn_sink is not None and layer.is_linear and ssm_ok
                        and B * T <= hc_max and "ple" in layer and _verify_fused()
                        and not _prof_on(T)):
                    if isinstance(h, _Pending):
                        h = h.resolve()
                    # The PLE block as the plain call runs it (or as its
                    # record), then the rest of the layer through its record.
                    if vb is not None:
                        # The block submits its table rows through mlx.
                        vb.flush()
                    hp = layer.ple(
                        h, inputs, c, table, mask, gdn_sink=gdn_sink,
                        record=(functools.partial(_fused_ple_verify, layer)
                                if _fused_whole() and B == 1 else None))
                    out = _fused_gdn_verify(
                        layer, hp, c, gdn_sink, pend=verify_pend,
                        kq_fold=kq_fold)
                    if out is None:
                        kern = not layer.training
                        mixed, inject = layer.hc_attn(hp)
                        gout = layer.linear_attn(
                            mixed, mask=None, cache=c, gdn_sink=gdn_sink,
                            stream_dtype=_gdn_stream(layer, hp, mixed))
                        out, mixed, inject = _mix_after(
                            layer.hc_ffn, hp, gout, inject, kern=kern,
                            kq_fold=kq_fold)
                        out = _mlp_combine(layer, out, mixed, inject,
                                           kern=kern, pend=verify_pend)
                    h = out
                    if li in cap_ids:
                        if isinstance(h, _Pending):
                            h = h.resolve()
                        cap_sink.append(self._cap_tap(h, li))
                    if vpipe_cut:
                        if isinstance(h, _Pending):
                            h = h.resolve()
                        mx.async_eval(h, *(cap_sink or ()))
                    li += 1
                    continue
                if (gdn_sink is not None and layer.is_linear and ssm_ok
                        and B * T <= hc_max and "ple" not in layer
                        and _verify_fused()):
                    if isinstance(h, _Pending) and not kq_fold:
                        h = h.resolve()
                    out = _fused_gdn_verify(
                        layer, h, c, gdn_sink, pend=verify_pend,
                        kq_fold=kq_fold)
                    if out is not None:
                        h = out
                        if li in cap_ids:
                            if isinstance(h, _Pending):
                                h = h.resolve()
                            cap_sink.append(self._cap_tap(h, li))
                        if vpipe_cut:
                            if isinstance(h, _Pending):
                                h = h.resolve()
                            mx.async_eval(h, *(cap_sink or ()))
                        li += 1
                        continue
                elif (gdn_sink is not None and not layer.is_linear
                        and B * T <= hc_max
                        and "ple" not in layer
                        and isinstance(c, (QSAKVCache, BatchQSAKVCache))
                        and "indexer" in layer.self_attn and _verify_fused_qsa()):
                    qsa_kf = kq_fold and (
                        isinstance(c, BatchQSAKVCache) or qsa_kf_b1)
                    if isinstance(h, _Pending) and not qsa_kf:
                        h = h.resolve()
                    out = _fused_qsa_verify(
                        layer, h, c, mask, position_ids,
                        pend=verify_pend if qsa_kf else False,
                        kq_fold=qsa_kf)
                    if out is not None:
                        h = out
                        if li in cap_ids:
                            if isinstance(h, _Pending):
                                h = h.resolve()
                            cap_sink.append(self._cap_tap(h, li))
                        if vpipe_cut:
                            if isinstance(h, _Pending):
                                h = h.resolve()
                            mx.async_eval(h, *(cap_sink or ()))
                        li += 1
                        continue
                elif decode and c is not None and not _VERIFY_BLOCKED:
                    out = None
                    if layer.is_linear and ssm_ok:
                        if "ple" in layer:
                            if isinstance(h, _Pending):
                                h = h.resolve()
                            if vb is not None:
                                vb.flush()
                            hp = layer.ple(h, inputs, c, table, mask)
                        else:
                            hp = h
                        out = _fused_gdn_decode(layer, hp, c, pend=next_gdn_fold,
                                                fold=fold, kq_fold=kq_fold)
                        if out is None and "ple" in layer:
                            # The PLE block has run: the rest of the layer.
                            x16 = ([] if B == 1 and _mixed16() else None)
                            mixed, inject = layer.hc_attn(hp, x16=x16)
                            gout = layer.linear_attn(
                                mixed, mask=None, cache=c,
                                stream_dtype=_gdn_stream(layer, hp, mixed),
                                x16=x16[0] if x16 else None)
                            out, mixed, inject = _mix_after(
                                layer.hc_ffn, hp, gout, inject,
                                kern=not layer.training, form=fold,
                                kq_fold=kq_fold)
                            out = _mlp_combine(layer, out, mixed, inject,
                                               kern=not layer.training,
                                               pend=next_gdn_fold)
                    elif (not layer.is_linear and "ple" not in layer
                            and isinstance(c, (QSAKVCache, BatchQSAKVCache))
                            and "indexer" in layer.self_attn):
                        if isinstance(h, _Pending) and not (
                                kq_fold and isinstance(c, BatchQSAKVCache)):
                            h = h.resolve()
                        out = _fused_qsa_verify(
                            layer, h, c, mask, position_ids,
                            pend=next_gdn_fold if isinstance(c, BatchQSAKVCache) else False,
                            kq_fold=kq_fold and isinstance(c, BatchQSAKVCache))
                    if out is not None:
                        h = out
                        if li in cap_ids:
                            if isinstance(h, _Pending):
                                h = h.resolve()
                            cap_sink.append(self._cap_tap(h, li))
                        li += 1
                        continue
                h_cur = h.h if isinstance(h, _Pending) else h
                prefill_pend = (
                    B * T > (hc_max if kq_fold else 16)
                    and not vpipe_cut and not hook_on
                    and not self.training and not _prof_on(T)
                    and li + 1 < n_layers
                    and "ple" not in self.layers[li + 1]
                    and li not in cap_ids
                    and self.layers[li + 1].hc_attn.fold_prefill_ok(
                        h_cur.dtype, h_cur.shape[2], h_cur.shape[3]))
                pend = ((fold is not None and nxt[li] and li not in cap_ids)
                        or (verify_pend if gdn_sink is not None
                            else (kq_fold and bool(kq_nxt) and kq_nxt[li]
                                  and li not in cap_ids))
                        or prefill_pend)
                h = layer(h, inputs, mask=mask, cache=c, ple_table=table,
                          gdn_sink=gdn_sink, positions=position_ids, fold=fold,
                          pend=pend, kq_fold=kq_fold)
                if isinstance(h, _Pending) and not pend:
                    h = h.resolve()
                tap = self._cap_tap(h, li) if li in cap_ids else None
                if tap is not None:
                    cap_sink.append(tap)
                if pipeline and (li != lazy or tap is not None):
                    # A tap goes with its layer: left lazy, it would hold the
                    # layer's streams to the forward's end.
                    if isinstance(h, _Pending):
                        mx.async_eval(h.h, h.out, h.inject)
                    else:
                        mx.async_eval(*((h,) if tap is None else (h, tap)))
                    # Wait until enough rows are queued on the GPU before
                    # freeing a prior chunk's scratch, so a short tail chunk
                    # does not stall the GPU behind mx.clear_cache().
                    clear_after = min(
                        max(0, n_layers - 2), (2048 - 1) // max(1, B * T)
                    )
                    if li >= clear_after:
                        deferred_clear.run()
                elif vpipe and (li + 1) % vpipe == 0 and li + 1 < len(self.layers):
                    mx.async_eval(h, *(cap_sink or ()))
                li += 1
        finally:
            if db is not None:
                _vb.end(db)
        if isinstance(h, _Pending):
            h = h.resolve()
        if (keep_last is not None and keep_last > 0 and not return_streams
                and h.shape[1] > keep_last):
            h = h[:, -int(keep_last):, :, :]
        out = self.hc_head(h)
        if return_streams:
            return out, h
        return out


class Model(nn.Module):
    supports_logits_to_keep = True

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings=None,
                 logits_to_keep: Optional[int] = None):
        if logits_to_keep and int(logits_to_keep) > 0:
            out = self.model(inputs, cache, input_embeddings=input_embeddings,
                             keep_last=int(logits_to_keep))
        else:
            out = self.model(inputs, cache, input_embeddings=input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights):
        return weights

    @property
    def layers(self):
        return self.model.layers

    def table_row_hashes(self) -> dict:
        """The host hash of each lookup table's rows, by the table's path:
        a reader computes what a prompt's prefill reads from it."""
        ple = next((layer.ple for layer in self.layers if "ple" in layer),
                   None)
        if ple is None or "ple_embed" not in self.model:
            return {}
        return {"model.ple_embed": ple.embedding.host_hash()}

    def make_cache(self):
        caches: List[Any] = []
        for layer in self.layers:
            if layer.is_linear:
                caches.append(
                    ArraysCache(size=4 if "ple" in layer else 2, pooled=True)
                )
            elif layer.self_attn.ratio > 0:
                c = QSAKVCache(layer.self_attn.ratio)
                c.dense_lift = self.model._qsa_dense_batch
                caches.append(c)
            else:
                caches.append(KVCache())
        return caches


# Arch-default prefill chunk once the split-regime QSA path is armed (8192
# measured 913 vs 758 tps at d8192 over the stock 2048 chunk: MoE gather
# segments grow ~19 -> ~35 TF and the split path keeps QSA out of the dense
# token-mask quadratic). Without the kq block-sparse prefill kernel the big
# window falls back to that dense mask and loses, so the profile only arms
# with the kernel present. Score transient: the indexer's [B, heads, L,
# depth/ratio] fp32 block scores. GMLX_Q4_PREFILL_STEP overrides in either
# direction; an explicit PREFILL_STEP_SIZE (flag/config/env) wins over both,
# and the decode-pressure tick term shrinks live chunks regardless of base.
_Q4_BASE_STEP: Optional[int] = 8192


def _q4_base_step() -> Optional[int]:
    env = os.environ.get("GMLX_Q4_PREFILL_STEP")
    if env:
        try:
            n = int(env)
            return n if n > 0 else None
        except ValueError:
            return None
    return _Q4_BASE_STEP


_prefill_decay = importlib.import_module("gmlx.gen.prefill_decay")

_Q4_INDEXER_TOPK_BUDGET = 128 * 1024 * 1024


def _q4_score_profile():
    base = _q4_base_step()
    if _kq_indexer_topk() is not None:
        if _kq_rows_prefill():
            return _prefill_decay.ScoreTransientProfile(
                heads=1, bytes_per_elem=2, depth_divisor=4,
                base_step=base, fixed_bytes=_Q4_INDEXER_TOPK_BUDGET)
        # Non-NAX GPUs run _block_sparse_prefill, whose int32 lut scales
        # linearly with depth (~2 * L * (depth + L) / 4 bytes during build).
        return _prefill_decay.ScoreTransientProfile(
            heads=1, bytes_per_elem=2, depth_divisor=4, base_step=base)
    return _prefill_decay.ScoreTransientProfile(
        heads=4, bytes_per_elem=4, depth_divisor=4, base_step=base)


_prefill_score_profile = _prefill_decay.build_score_profile(
    profile=_q4_score_profile,
    kernels_armed=lambda: _kq_bs_prefill() is not None,
    require_cache=QSAKVCache,
)


def _transient_declaration(config):
    if _kq_bs_prefill() is None:
        return None
    return _prefill_decay.TransientDeclaration(profile=_q4_score_profile())


_prefill_decay.register_score_profile("qwen4_exp", _prefill_score_profile)
_prefill_decay.register_transient_declaration(
    "qwen4_exp", _transient_declaration)
