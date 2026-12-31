# Copyright (c) 2026 Apple Inc.
#
# DeepSeek V4 (Flash) model class, VENDORED from unmerged mlx-lm PR #1192
# (Blaizzy/mlx-lm branch pc/add-deepseekv4flash-model, head 5c10538) by way
# of omlx's patches/deepseek_v4/deepseek_v4_model.py port, pending upstream
# merge. The vendored mlx-lm resolves the deepseek_v4 model type to this
# module through gmlx.models.owned.
#
# Deviations from PR 1192:
#  - omlx custom-kernel dispatch (glm_moe_dsa sparse-attention/indexer
#    natives) stripped; the inline pure-MLX paths are the only paths.
#  - SwitchGLU comes from installed mlx-lm (no `scores=` fusion kwarg).
#  - QAT simulation round-trips ADDED to match the official graph (and the
#    dwarfstar C reference, ds4.c): the model was trained with simulated
#    quantization, so these are semantic:
#      * KV latent rows after RoPE: non-RoPE 448 dims through a per-64-block
#        FP8-E4M3 round-trip, then the whole 512-dim row through an FP16
#        round-trip (ds4.c dsv4_fp8_kv_quantize_row / f16_round).
#      * Compressed pool rows after norm+RoPE: same FP8 round-trip
#        (attention compressor) or Hadamard-128 + per-32-block FP4-E2M1
#        round-trip (indexer compressor).
#      * Indexer queries after RoPE: Hadamard-128 + FP4 round-trip.
#    Without these the lightning indexer's top-k selection diverges from
#    the model's training-time graph.

import math
import os
import sys
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace, shard_linear, sum_gradients
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models.base import BaseModelArgs
from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.pipeline import PipelineMixin
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

import gmlx.gen.prefill_decay as _prefill_decay
from gmlx.cache.attention import (
    create_attention_mask,
    scaled_dot_product_attention,
)
from gmlx.models.deepseek_v4 import rope_kernels as _rope_kernels
from gmlx.models.deepseek_v4.cache import (
    DS4BatchPoolingCache,
    PackedPool,
    DS4PoolingCache,
    dense_pool_keys,
)
from gmlx.models.deepseek_v4.hyper_connection import (
    HyperConnection,
    HyperHead,
    hc_expand,
    hc_expand_collapse,
    hc_expand_m1,
)


# Native DSA kernels (mlx-kquant builds that ship dsa_sparse_attention /
# dsa_indexer_scores / dsa_topk_indices). Probed lazily; env-gated
# (GMLX_DSA_SPARSE / GMLX_DSA_INDEXER, default on when the symbols
# exist); any runtime failure permanently disables the failing path for the
# process and the inline pure-MLX code takes over (omlx dispatch pattern).
_dsa_state: Dict[str, Optional[bool]] = {
    "sparse": None,
    "indexer": None,
    "indexer_q": None,
    "window": None,
    "qat": None,
    "kv_qat": None,
}
_DSA_ENV = {
    "sparse": "GMLX_DSA_SPARSE",
    "indexer": "GMLX_DSA_INDEXER",
    "indexer_q": "GMLX_DSA_INDEXER_Q",
    "window": "GMLX_DSA_WINDOW",
    "qat": "GMLX_DSA_QAT",
    "kv_qat": "GMLX_DSA_KV_QAT",
}
_DSA_SYMS = {
    "sparse": ("dsa_sparse_attention",),
    "indexer": ("dsa_indexer_scores", "dsa_topk_indices"),
    "indexer_q": (
        "dsa_indexer_qat_quant",
        "dsa_indexer_qat_pack",
        "dsa_indexer_scores_q",
        "dsa_topk_indices",
    ),
    "window": ("dsa_sparse_attention",),
    "qat": ("dsa_indexer_qat",),
    "kv_qat": ("dsa_kv_qat",),
}

# Only arm on NAX capable hardware, otherwise gets bf16 indexer
_DSA_NAX_PATHS = frozenset({"indexer_q"})


def _dsa_probe(path: str) -> bool:
    on = _dsa_state[path]
    if on is None:
        try:
            import mlx_kquant as kq

            has = all(hasattr(kq, sym) for sym in _DSA_SYMS[path])
            if has and path in _DSA_NAX_PATHS:
                has = bool(getattr(kq, "nax_available", lambda: False)())
        except Exception:
            has = False
        on = has and os.environ.get(_DSA_ENV[path], "1") != "0"
        _dsa_state[path] = on
    return on


def _dsa_disable(path: str, exc: Exception) -> None:
    _dsa_state[path] = False
    print(
        f"[dsa] native {path} kernel disabled for this process after error "
        f"(inline fallback active): {exc!r}",
        file=sys.stderr,
    )


# Arch-default prefill chunk once the flash profile is armed (4096 measured
# +8% prefill over 2048 at 200k depth on V4-Flash, decode unchanged; the
# armed transient stays ~0.8 GB there). A streamed V4 reads its whole routed
# expert set once per chunk, so it takes the loader's streaming step, as
# V4.1 does. GMLX_V4_PREFILL_STEP overrides in either direction; an explicit
# PREFILL_STEP_SIZE (flag/config/env) always wins over both.
_V4_BASE_STEP: Optional[int] = 4096
_V4_STREAM_BASE_STEP: Optional[int] = 8192


def _v4_base_step(model=None) -> Optional[int]:
    env = os.environ.get("GMLX_V4_PREFILL_STEP")
    if env:
        try:
            n = int(env)
            return n if n > 0 else None
        except ValueError:
            return None
    from gmlx.stream.expert_streaming import experts_streamed

    try:
        streamed = experts_streamed(model)
    except Exception:
        streamed = False
    return _V4_STREAM_BASE_STEP if streamed else _V4_BASE_STEP


# Score-transient profile for prefill_decay. With every native DSA kernel
# armed, single-sequence prefill never materializes the dense [heads, step, S]
# scores; the transient peaks at the indexer's [1, step, S/ratio] fp32 block
# (heads collapse in-kernel). Quantized pools keep the profile: at prefill
# (L > 4) the pooled property dequantizes on read and the kernels run
# unchanged, and the per-layer fp16 pool copy is step-independent, so the fit
# test correctly ignores it (dense-modeled decay would floor the chunk to 256
# and multiply that same dequant across ~16x more chunks). Disarms (dense
# decay stays authoritative) on kernels off, batched caches, or a quantized
# local KV.
_score_profile_composed = _prefill_decay.build_score_profile(
    profile=lambda: _prefill_decay.ScoreTransientProfile(
        heads=1, bytes_per_elem=4, depth_divisor=4),
    kernels_armed=lambda: all(
        _dsa_probe(p) for p in ("window", "sparse", "indexer")),
    require_cache=DS4PoolingCache,
    disarm_cache=DS4BatchPoolingCache,
    allow_quantized_pools=True,
)


def _prefill_score_profile(model, prompt_cache):
    prof = _score_profile_composed(model, prompt_cache)
    if prof is None:
        return None
    return prof._replace(base_step=_v4_base_step(model))


def _transient_declaration(config):
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    if not all(_dsa_probe(p) for p in ("window", "sparse", "indexer")):
        return None
    return _prefill_decay.TransientDeclaration(
        profile=_prefill_decay.ScoreTransientProfile(
            heads=1, bytes_per_elem=4, depth_divisor=4,
            base_step=_v4_base_step(None)))


_prefill_decay.register_score_profile("deepseek_v4", _prefill_score_profile)
_prefill_decay.register_transient_declaration(
    "deepseek_v4", _transient_declaration)


def _cacheless_pool_mask(n_pooled: int, L: int, offset, ratio: int):
    """Causal pooled-visibility mask for the cache-less (training/eval)
    forward, mirroring DS4PoolingCache.make_mask: query at absolute position
    offset + j sees pooled row i iff i < (offset + j) // ratio."""
    if n_pooled == 0 or L == 1 or not isinstance(offset, int):
        return None
    pool_idx = mx.arange(n_pooled)
    query_idx = mx.arange(offset + 1, offset + L + 1)
    return pool_idx < query_idx[:, None] // ratio


def _pair_split(fused_call, n_a: int, x: mx.array):
    y = fused_call(x)
    return y[..., :n_a], y[..., n_a:]


def _fuse_kquant_pair(a, b, in_dims: int):
    """One KQuantLinear serving a's rows then b's; None when ineligible."""
    from gmlx.load.row_fusion import fuse_kquant_rows

    return fuse_kquant_rows((a, b), in_dims)


def _fuse_float_pair(a, b):
    """One nn.Linear serving a's rows then b's; None when ineligible."""
    from gmlx.load.row_fusion import fuse_float_rows

    return fuse_float_rows((a, b))


def install_gemv_row_fusion(model, max_float_rows: int = 1024) -> int:
    """Fuse same-input projection pairs into single GEMV dispatches.

    Each pair's weight rows are concatenated into one buffer post-load and
    the originals rebound as slice views, so one matmul serves both outputs.
    Decode rows are exact (independent dot products per output row); at
    other row counts the GPU kernel choice follows the fused row count, so
    a codec can differ by one rounding step (q6_k at 4 rows). Pairs:
    attention wq_a+wkv on every layer, and compressor wkv+wgate when the
    concat stays within ``max_float_rows`` (wider float concats lose to two
    dispatches under MLX's gemv kernel selection, so the ratio-4 attention
    compressor stays split). The shared expert pair is skipped: fusing it
    materializes its wire bytes for negligible return. Serves deepseek_v4
    and deepseek_v41, whose ratio-1 compressor has no gate. The superseded
    members' weight paths are recorded on ``model`` (FUSED_MEMBERS_ATTR), so
    the streaming pin leaves their wire bytes unwired. Returns the number of
    pairs fused. GMLX_GEMV_FUSE=0 disables."""
    if os.environ.get("GMLX_GEMV_FUSE", "1") == "0":
        return 0
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return 0
    root = "model." if inner is not model else ""
    members: set[str] = set()
    n = 0
    for li, layer in enumerate(layers):
        attn = getattr(layer, "attn", None)
        if attn is None:
            continue
        path = f"{root}layers.{li}.attn"
        wq_a = getattr(attn, "wq_a", None)
        wkv = getattr(attn, "wkv", None)
        if wq_a is not None and wkv is not None:
            fused = _fuse_kquant_pair(wq_a, wkv, attn.hidden_size)
            if fused is None and (
                getattr(wq_a.weight, "ndim", 0) == 2
                and getattr(wkv.weight, "ndim", 0) == 2
                and wq_a.weight.shape[0] + wkv.weight.shape[0]
                <= max_float_rows
            ):
                # Float-weight targets (tiny test models): same fusion via
                # nn.Linear, under the float row cap.
                fused = _fuse_float_pair(wq_a, wkv)
            if fused is not None:
                attn._qa_kv_fused = fused
                attn._qa_rows = wq_a.weight.shape[0]
                members |= {f"{path}.wq_a.weight", f"{path}.wkv.weight"}
                n += 1
        for comp, cpath in (
            (getattr(attn, "compressor", None), f"{path}.compressor"),
            (getattr(getattr(attn, "indexer", None), "compressor", None),
             f"{path}.indexer.compressor"),
        ):
            if comp is None or getattr(comp, "wgate", None) is None:
                continue
            if (comp.wkv.weight.shape[0] + comp.wgate.weight.shape[0]
                    > max_float_rows):
                continue
            fused = _fuse_float_pair(comp.wkv, comp.wgate)
            if fused is not None:
                comp._kv_gate_fused = fused
                members |= {f"{cpath}.wkv.weight", f"{cpath}.wgate.weight"}
                n += 1
    if members:
        from gmlx.stream.pin_weights import FUSED_MEMBERS_ATTR

        prev = getattr(model, FUSED_MEMBERS_ATTR, None) or frozenset()
        object.__setattr__(model, FUSED_MEMBERS_ATTR, prev | members)
    return n


def ensure_registered() -> None:
    """Register the pooling caches (gmlx.cache.bind.register), which
    ``CacheList.from_state`` and prompt-cache load resolve by name.
    gmlx.cache.apc_pooling registers these classes with APC directly."""
    from gmlx.cache import bind

    bind.register(DS4PoolingCache, DS4BatchPoolingCache)


_CACHE_EVAL_EVERY = int(os.environ.get("GMLX_CACHE_EVAL_EVERY", "1"))
_cache_eval_step = 0


def _materialize_cache_arrays(cache: Optional[Any]) -> None:
    """Detach DeepSeek-V4 cache update graphs from prior decode steps."""
    if cache is None:
        return

    global _cache_eval_step
    _cache_eval_step += 1
    if _CACHE_EVAL_EVERY == 0 or _cache_eval_step % _CACHE_EVAL_EVERY:
        return

    cache_arrays = []
    for layer_cache in cache:
        if layer_cache is None:
            continue
        leaves = getattr(layer_cache, "caches", None) or (layer_cache,)
        for leaf in leaves:
            if leaf is None:
                continue
            pool_fn = getattr(leaf, "pool_eval_arrays", None)
            if callable(pool_fn):
                cache_arrays.extend(pool_fn())
                continue
            for value in vars(leaf).values():
                if isinstance(value, mx.array):
                    cache_arrays.append(value)

    if cache_arrays:
        mx.async_eval(*cache_arrays)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "deepseek_v4"
    vocab_size: int = 129280
    hidden_size: int = 4096
    intermediate_size: int = 18432
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 43
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    routed_scaling_factor: float = 1.5
    q_lora_rank: int = 1024
    qk_rope_head_dim: int = 64
    num_experts_per_tok: int = 6
    norm_topk_prob: bool = True
    hidden_act: str = "silu"
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict] = None
    # Resolved rope scaling (gmlx.load.rope_scaling), present only when it
    # changes the rope.
    gmlx_rope_scaling: Optional[Dict] = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    head_dim: int = 512
    scoring_func: str = "sqrtsoftplus"
    compress_ratios: List[int] = field(default_factory=list)
    compress_rope_theta: float = 160000.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    num_hash_layers: int = 3
    swiglu_limit: float = 10.0
    sliding_window: int = 128
    o_groups: int = 8
    o_lora_rank: int = 1024
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    num_nextn_predict_layers: int = 1
    tie_word_embeddings: bool = False
    # Vision-Exp checkpoints: a second router correction bias applied to
    # image-block tokens (exp_probs_b_vl). Off = no extra params, no path.
    vision_router_bias: bool = False
    # Image-block ids (vocab_size + block type) for the APC media guard.
    # The VLM container fills it; the serve engine reads the config off the
    # language model, so it has to live here. Text-only loads leave it empty.
    media_token_ids: List[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.compress_ratios:
            n = self.num_hidden_layers
            self.compress_ratios = (
                [0]
                + [4 if i % 2 else 128 for i in range(max(n - 2, 0))]
                + ([0] if n >= 2 else [])
            )
        self.compress_ratios = list(self.compress_ratios[: self.num_hidden_layers])
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError(
                "`compress_ratios` must have one entry per hidden layer, "
                f"got {len(self.compress_ratios)} for {self.num_hidden_layers} layers."
            )
        bad = [r for r in self.compress_ratios if r not in (0, 4, 128)]
        if bad:
            raise ValueError(f"Unsupported DeepSeek-V4 compress ratios: {bad}")


def make_quantization_config(model):
    mxfp4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    mxfp8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}

    flat_modules = tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
    experts = {
        k: mxfp4
        for k, _ in flat_modules
        if ".ffn.switch_mlp." in k and k.endswith("_proj")
    }
    shared_experts = {k: mxfp8 for k, _ in flat_modules if ".ffn.shared_experts." in k}
    attn = {
        k: mxfp8 for k, _ in flat_modules if ".attn.w" in k or ".attn.indexer.wq" in k
    }
    # MTP fusion projections (oMLX MTP patch attaches them as mtp.<i>.e_proj /
    # mtp.<i>.h_proj). The fp8 checkpoint ships them as e4m3 weight + e8m0
    # block scale, i.e. mxfp8 after sanitize. Without an explicit entry they
    # fall through to the affine default, whose QuantizedLinear expects a
    # .biases tensor the checkpoint doesn't have, and strict load fails.
    mtp_projs = {
        k: mxfp8
        for k, _ in flat_modules
        if k.startswith("mtp.") and (k.endswith(".e_proj") or k.endswith(".h_proj"))
    }

    return {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
        **experts,
        **shared_experts,
        **attn,
        **mtp_projs,
    }


# QAT simulation round-trips (deviation from PR 1192; ds4.c:2440-2620).
#
# All helpers work on |values| and reapply the sign, mirroring the C
# reference. Rounding is round-half-to-even in VALUE-INDEX space, which
# mx.round provides directly because representable values within an octave
# are uniformly spaced and even index parity == even quotient parity.
# Scales are exact powers of two looked up from a table (every entry is an
# exactly-representable float32, so this matches the original ldexpf
# exponent-bit construction bit-for-bit -- pinned by the bit-identity tests
# in test_deepseek_v4_qat.py -- while staying mx.compile-traceable; the
# .view() form it replaces was untraceable and kept the whole per-step
# fp8/fp4 chain out of mx.compile).

_EXP2_TABLE = mx.array([2.0**i for i in range(-126, 128)], dtype=mx.float32)


def _exp2i(e: mx.array) -> mx.array:
    """2**e for integer-valued float e in [-126, 127], exactly. The
    exponent is a rounded value and carries no gradient."""
    return mx.take(_EXP2_TABLE, mx.stop_gradient(e.astype(mx.int32) + 126))


def _e4m3_round(v: mx.array) -> mx.array:
    """Round v (|v| <= 448) to the nearest FP8-E4M3FN value, ties to even
    mantissa. Subnormal step 2**-9 below 2**-6; normal step 2**(e-3)."""
    s = mx.sign(v)
    a = mx.abs(v)
    e = mx.floor(mx.log2(mx.maximum(a, 2.0**-9)))
    e = mx.clip(e, -6.0, 8.0)
    q = _exp2i(e - 3.0)
    return s * mx.round(a / q) * q


@partial(mx.compile, shapeless=True)
def _e2m1_round(v: mx.array) -> mx.array:
    """Round v (|v| <= 6) to the nearest FP4-E2M1 value
    {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even value index
    (ds4.c dsv4_e2m1fn_dequant tie-break)."""
    s = mx.sign(v)
    a = mx.abs(v)
    q = mx.where(
        a <= 0.25, 0.0,
        mx.where(a < 0.75, 0.5,
        mx.where(a <= 1.25, 1.0,
        mx.where(a < 1.75, 1.5,
        mx.where(a <= 2.5, 2.0,
        mx.where(a < 3.5, 3.0,
        mx.where(a <= 5.0, 4.0, 6.0)))))))
    return s * q


@partial(mx.compile, shapeless=True)
def _fp8_block_core(v: mx.array) -> mx.array:
    """Compiled body of the fp8 round-trip on the [..., block] view (axis=-1
    reduction + elementwise chain: shape-polymorphic, fuses per step)."""
    amax = mx.maximum(mx.max(mx.abs(v), axis=-1, keepdims=True), 1e-4)
    scale = _exp2i(mx.ceil(mx.log2(amax / 448.0)))
    return _e4m3_round(mx.clip(v / scale, -448.0, 448.0)) * scale


@partial(mx.compile, shapeless=True)
def _fp4_block_core(v: mx.array) -> mx.array:
    """Compiled body of the fp4 round-trip on the [..., block] view."""
    amax = mx.maximum(
        mx.max(mx.abs(v), axis=-1, keepdims=True), 7.052966104933725e-38
    )
    scale = _exp2i(mx.ceil(mx.log2(amax / 6.0)))
    return _e2m1_round(mx.clip(v / scale, -6.0, 6.0)) * scale


def _fp8_e4m3_roundtrip(x: mx.array, block: int = 64) -> mx.array:
    """Per-block E4M3 round-trip: scale = 2**ceil(log2(amax/448)) with an
    amax floor of 1e-4, clamp to +-448, nearest-even quantize, rescale.
    (ds4.c dsv4_fp8_kv_quantize_row_inplace_cpu)"""
    orig_dtype = x.dtype
    if x.shape[-1] % block:
        block = x.shape[-1]  # tiny test configs; real rows are 64-aligned
    v = mx.unflatten(x.astype(mx.float32), -1, (-1, block))
    return mx.flatten(_fp8_block_core(v), -2).astype(orig_dtype)


def _fp4_e2m1_roundtrip(x: mx.array, block: int = 32) -> mx.array:
    """Per-block E2M1 round-trip: scale = 2**ceil(log2(amax/6)) with an
    amax floor of FLT_MIN*6 (2**-126 scale floor), clamp to +-6.
    (ds4.c dsv4_fp4_act_quantize_row_inplace_cpu)"""
    orig_dtype = x.dtype
    if x.shape[-1] % block:
        block = x.shape[-1]  # tiny test configs; real rows are 32-aligned
    v = mx.unflatten(x.astype(mx.float32), -1, (-1, block))
    return mx.flatten(_fp4_block_core(v), -2).astype(orig_dtype)


def _ste(x: mx.array, q: mx.array) -> mx.array:
    """``q`` in the forward, the identity's gradient in the backward. The
    rounding ladders have a zero derivative and the fused kernels have no
    backward, so a training step passes the gradient straight through.
    ``x - x`` is zero for finite x, so the forward value is ``q``."""
    return mx.stop_gradient(q) + (x - mx.stop_gradient(x))


def _kv_qat_roundtrip(kv: mx.array, n_rot: int, training: bool = False) -> mx.array:
    """Main-attention KV row round-trip, applied after RoPE and before the
    cache update: FP8 on the leading non-RoPE dims, FP16 on the whole row.
    ``training`` passes the gradient straight through.
    (ds4.c forward site: dsv4_fp8_kv_quantize_row + f16_round)"""
    if training:
        return _ste(kv, _kv_qat_roundtrip(kv, n_rot))
    if (kv.shape[-1] - n_rot) % 64 == 0 and kv.shape[-1] > n_rot and _dsa_probe(
        "kv_qat"
    ):
        # Fused kernel, bit-identical to the chain below (pinned by
        # mlx-kquant's test_dsa_kv_qat bit-identity suite).
        try:
            import mlx_kquant as kq

            return kq.dsa_kv_qat(kv, n_rot)
        except Exception as exc:  # noqa: BLE001 - permanent fallback
            _dsa_disable("kv_qat", exc)
    orig_dtype = kv.dtype
    nope, rot = mx.split(kv, [kv.shape[-1] - n_rot], axis=-1)
    kv = mx.concatenate([_fp8_e4m3_roundtrip(nope), rot], axis=-1)
    return kv.astype(mx.float16).astype(orig_dtype)


# Fused compressor emit-path QAT. GMLX_EMIT_QAT_FUSED is the one rollback
# gate; the latch below is a permanent fallback after a kernel error, not a
# second switch.
_EMIT_QAT_NATIVE = {"on": True}


def _emit_qat_fused() -> bool:
    """Live-read rollback gate for the fused compressor emit QAT.

    Read inside the call path on every call and never cached: the decode
    A/B harness refuses an arm whose gate is baked at import time or
    memoized behind a module-level cache."""
    return os.environ.get("GMLX_EMIT_QAT_FUSED", "1") != "0"


def _emit_qat_disarm(exc: Exception) -> None:
    _EMIT_QAT_NATIVE["on"] = False
    print(
        "[dsa] native compressor emit QAT kernel disabled for this process "
        f"after error (inline fallback active): {exc!r}",
        file=sys.stderr,
    )


def _compressor_fp8_qat(x: mx.array, n_rot: int, training: bool = False) -> mx.array:
    """Compressor emit-path row round-trip: FP8 on the leading non-RoPE
    dims, RoPE tail untouched, and no f16 round -- pooled rows feed the
    indexer pool and the compressed keys, never the f16 KV cache.
    ``training`` passes the gradient straight through.
    (ds4.c compressor site: dsv4_fp8_kv_quantize_row, no f16_round)"""
    if training:
        return _ste(x, _compressor_fp8_qat(x, n_rot))
    d = x.shape[-1]
    if (
        _EMIT_QAT_NATIVE["on"]
        and d > n_rot
        and (d - n_rot) % 64 == 0
        and _emit_qat_fused()
    ):
        # Fused kernel, bit-identical to the chain below (pinned by
        # mlx-kquant's test_dsa_kv_qat nof16 bit-identity suite).
        try:
            import mlx_kquant as kq

            return kq.dsa_kv_qat(x, n_rot, f16_round=False)
        except Exception as exc:  # noqa: BLE001 - permanent fallback
            _emit_qat_disarm(exc)
    return mx.concatenate(
        [_fp8_e4m3_roundtrip(x[..., : d - n_rot]), x[..., d - n_rot :]],
        axis=-1,
    )


def _indexer_qat_roundtrip(x: mx.array, training: bool = False) -> mx.array:
    """Indexer activation round-trip: 128-wide Hadamard (scale 1/sqrt(128),
    mx.hadamard_transform's default) then the FP4 round-trip. Applies to
    indexer queries and indexer compressed-pool rows; the top-k selection
    is not the model's graph without it. ``training`` passes the gradient
    straight through. (ds4.c dsv4_indexer_qat_row)"""
    if training:
        return _ste(x, _indexer_qat_roundtrip(x))
    if x.shape[-1] == 128 and _dsa_probe("qat"):
        # Fused kernel, bit-identical to the chain below (pinned by
        # mlx-kquant's test_dsa_qat bit-identity suite).
        try:
            import mlx_kquant as kq

            return kq.dsa_indexer_qat(x)
        except Exception as exc:  # noqa: BLE001 - permanent fallback
            _dsa_disable("qat", exc)
    orig_dtype = x.dtype
    v = mx.hadamard_transform(x.astype(mx.float32))
    return _fp4_e2m1_roundtrip(v).astype(orig_dtype)


_pool_grid_certified = False


def _pool_rows_on_grid(pooled: mx.array) -> bool:
    """One-time (per process) certificate that cached indexer pool rows are
    a fixed point of the FP4 round-trip, i.e. exactly expressible as
    codes+scales. The quantized-operand score path is lossless ONLY under
    this precondition; it holds by construction for deepseek4's trained
    indexer QAT, and this check guards a future family member whose QAT
    differs -- on failure the path disarms permanently and the fp16 kernel
    takes over. Value-level compare (signed zeros compare equal)."""
    global _pool_grid_certified
    if _pool_grid_certified:
        return True
    ok = bool(mx.array_equal(_fp4_e2m1_roundtrip(pooled), pooled))
    _pool_grid_certified = ok
    return ok


def warm_kernel_pipelines() -> int:
    """Dispatch each armed indexer kernel once at load, off the request path.

    Moves every one-time first-dispatch cost (Metal pipeline builds,
    ~15 ms measured per process) out of the first request's TTFT, and
    gives cold-start A/Bs a control: GMLX_DSA_WARM=0 restores
    first-dispatch-on-request on an identical build. Pipeline identity is
    dtype+flag-keyed, not shape-keyed, so tiny dummy operands compile
    exactly the runtime variants (fp16 operands, causal=False, bucketed
    top-k). Failures are swallowed: the warm is an optimization and the
    per-call probes stay the arming authority. Returns the number of
    warmed dispatch groups."""
    if os.environ.get("GMLX_DSA_WARM", "1") == "0":
        return 0
    if not _dsa_probe("indexer"):
        return 0
    import mlx_kquant as kq

    n = 0

    def fire(fn):
        nonlocal n
        try:
            out = fn()
            # Scratch survivors (warm-path probe tensors); the guard
            # drains so the next fire() is not the poisoning commit.
            from gmlx.eval_guard import guard
            guard.eval(*(out if isinstance(out, (tuple, list)) else (out,)),
                       site="dsa-warm-probe", owner="scratch")
            n += 1
        except Exception:  # noqa: BLE001, S110 - warm only, probes stay live
            pass

    B, H, L, D, P = 1, 64, 64, 128, 1024
    q = mx.zeros((B, H, L, D), dtype=mx.float16)
    keys = mx.zeros((B, 1, P, D), dtype=mx.float16)
    w = mx.zeros((B, L, H), dtype=mx.float16)
    if _dsa_probe("qat"):
        fire(lambda: kq.dsa_indexer_qat(q))
    fire(lambda: kq.dsa_topk_indices(
        kq.dsa_indexer_scores(q, keys, w, causal=False), 512, bucketed=True))
    if hasattr(kq, "dsa_indexer_score_decode"):
        fire(lambda: kq.dsa_indexer_score_decode(
            mx.zeros((B, H, 1, D), dtype=mx.float16),
            mx.zeros((B, P, D), dtype=mx.float16),
            mx.zeros((B, 1, H), dtype=mx.float16),
            P * 4,
            4,
        ))
    if _dsa_probe("indexer_q"):
        def quant_chain():
            qc, qs = kq.dsa_indexer_qat_quant(q)
            kc, ks = kq.dsa_indexer_qat_pack(keys)
            return kq.dsa_indexer_scores_q(qc, qs, kc, ks, w, causal=False)

        fire(quant_chain)
    return n


def _score_func(scores: mx.array, func: str) -> mx.array:
    if func == "softmax":
        return mx.softmax(scores, axis=-1, precise=True)
    if func == "sigmoid":
        return mx.sigmoid(scores)
    if func == "sqrtsoftplus":
        return mx.sqrt(nn.softplus(scores))
    raise ValueError(f"Unsupported DeepSeek-V4 scoring function: {func}")


@mx.compile
def _expert_select(
    logits: mx.array,
    e_score_correction_bias: mx.array,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    scoring_func: str,
) -> Tuple[mx.array, mx.array]:
    logits = logits.astype(mx.float32)
    scores = _score_func(logits, scoring_func)
    biased = scores + e_score_correction_bias
    inds = mx.stop_gradient(mx.argpartition(-biased, kth=top_k - 1, axis=-1)[..., :top_k])
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if scoring_func != "softmax" and norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return inds, weights


@mx.compile
def _hash_expert_select(
    input_ids: mx.array,
    logits: mx.array,
    tid2eid: mx.array,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    scoring_func: str,
) -> Tuple[mx.array, mx.array]:
    logits = logits.astype(mx.float32)
    scores = _score_func(logits, scoring_func)
    inds = tid2eid[input_ids]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if scoring_func != "softmax" and norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return inds, weights


@mx.compile
def _expert_select_vl(
    logits: mx.array,
    e_score_correction_bias: mx.array,
    e_score_correction_bias_vl: mx.array,
    image_mask: mx.array,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    scoring_func: str,
) -> Tuple[mx.array, mx.array]:
    """``_expert_select`` on a chunk holding image-block tokens: those rows
    select with the image bias, text rows with the text bias; the gathered
    weights are the unbiased scores either way."""
    logits = logits.astype(mx.float32)
    scores = _score_func(logits, scoring_func)
    bias = mx.where(
        image_mask[..., None], e_score_correction_bias_vl, e_score_correction_bias
    )
    biased = scores + bias
    inds = mx.stop_gradient(mx.argpartition(-biased, kth=top_k - 1, axis=-1)[..., :top_k])
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if scoring_func != "softmax" and norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return inds, weights


@mx.compile
def _hash_expert_select_vl(
    input_ids: mx.array,
    logits: mx.array,
    tid2eid: mx.array,
    e_score_correction_bias_vl: mx.array,
    image_mask: mx.array,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    scoring_func: str,
) -> Tuple[mx.array, mx.array]:
    """Hash-routed layer on a chunk holding image-block tokens: text rows
    keep the token-hash experts, image rows take a score top-k under the
    image bias (``input_ids`` arrive with image slots clamped to 0, so the
    hash gather never reads past the table)."""
    logits = logits.astype(mx.float32)
    scores = _score_func(logits, scoring_func)
    text_inds = tid2eid[input_ids]
    image_inds = mx.stop_gradient(mx.argpartition(
        -(scores + e_score_correction_bias_vl), kth=top_k - 1, axis=-1
    )[..., :top_k].astype(text_inds.dtype))
    inds = mx.where(image_mask[..., None], image_inds, text_inds)
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if scoring_func != "softmax" and norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    weights = weights * routed_scaling_factor
    return inds, weights


@mx.compile
def _limited_swiglu(gate: mx.array, up: mx.array, limit: float) -> mx.array:
    if limit and limit > 0:
        gate = mx.minimum(gate, limit)
        up = mx.clip(up, -limit, limit)
    return nn.silu(gate) * up


class LimitedSwiGLU(nn.Module):
    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def __call__(self, x, gate):
        return _limited_swiglu(gate, x, self.limit)


def _resolved_rope(config):
    raw = getattr(config, "gmlx_rope_scaling", None)
    if not raw:
        return None
    from gmlx.load import rope_scaling as rs

    return rs.RopeScaling(**raw)


def rope_scaling_for(config):
    """The scaling of a compressed layer: the resolved one (llama.cpp's
    rules) when the run options set it, else the config's own block, so a
    run without options keeps the class table."""
    s = _resolved_rope(config)
    return s if s is not None and s.from_options else config.rope_scaling


def plain_rope_base(config) -> float:
    """The base of an uncompressed layer, which rotates with the run's base
    and no scaling (llama.cpp deepseek4 graph, freq_base_l)."""
    s = _resolved_rope(config)
    if s is not None and s.freq_base_override and s.freq_base is not None:
        return float(s.freq_base)
    return config.rope_theta


class DeepseekV4RoPE(nn.Module):
    def __init__(
        self,
        dims: int,
        base: float,
        scaling_config: Any = None,
        max_position_embeddings: int = 1048576,
        freq_scale: int = 1,
    ):
        super().__init__()
        self.dims = dims
        self.freq_scale = freq_scale

        inv_freq = 1.0 / (base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
        rope_type = None
        if scaling_config is not None and not isinstance(scaling_config, dict):
            # A resolved RopeScaling: llama.cpp's table. The magnitude stays
            # 1, as dsv4_rope_attn_factor cancels it in llama.cpp.
            from gmlx.load import rope_scaling as rs

            inv_freq = mx.array(rs.inv_freq(dims, base, scaling_config))
        elif scaling_config is not None:
            rope_type = scaling_config.get("type") or scaling_config.get("rope_type")

        if rope_type in ("yarn", "deepseek_yarn"):
            factor = scaling_config.get("factor", 1.0)
            original_max_position_embeddings = scaling_config.get(
                "original_max_position_embeddings", max_position_embeddings)
            beta_fast = scaling_config.get("beta_fast", 32)
            beta_slow = scaling_config.get("beta_slow", 1)

            def correction_dim(num_rotations):
                return (
                    dims
                    * math.log(
                        original_max_position_embeddings / (num_rotations * 2 * math.pi)
                    )
                    / (2 * math.log(base))
                )

            low = max(math.floor(correction_dim(beta_fast)), 0)
            high = min(math.ceil(correction_dim(beta_slow)), dims - 1)
            if low == high:
                high += 0.001

            ramp = (mx.arange(dims // 2, dtype=mx.float32) - low) / (high - low)
            smooth = 1 - mx.clip(ramp, 0, 1)
            inv_freq = inv_freq / factor * (1 - smooth) + inv_freq * smooth

        elif rope_type not in (None, "default"):
            raise ValueError(f"Unsupported DeepSeek-V4 RoPE type: {rope_type}")

        self._freqs = 1.0 / inv_freq
        self._freqs_cache = {}
        self._tail_freqs_cache = {}

    def tail_freqs(self, inverse: bool = False) -> mx.array:
        if inverse not in self._tail_freqs_cache:
            f = self._freqs
            if self.freq_scale != 1:
                f = f / self.freq_scale
            if inverse:
                f = -f
            self._tail_freqs_cache[inverse] = f
        return self._tail_freqs_cache[inverse]

    def _get_freqs(self, head_dim: int, inverse: bool):
        key = (head_dim, inverse)
        if key not in self._freqs_cache:
            f = self._freqs
            if self.freq_scale != 1:
                f = f / self.freq_scale
            if inverse:
                f = -f
            nope_pairs = (head_dim - self.dims) // 2
            if nope_pairs > 0:
                f = mx.concatenate([mx.full((nope_pairs,), mx.inf), f])
            self._freqs_cache[key] = f
        return self._freqs_cache[key]

    def __call__(
        self,
        x: mx.array,
        offset: Any = 0,
        inverse: bool = False,
    ) -> mx.array:
        head_dim = x.shape[-1]
        freqs = self._get_freqs(head_dim, inverse)
        offset = offset // self.freq_scale if self.freq_scale != 1 else offset
        return mx.fast.rope(
            x,
            head_dim,
            traditional=True,
            base=None,
            scale=1.0,
            offset=offset,
            freqs=freqs,
        )


def _apply_score_mask(scores: mx.array, mask: Optional[mx.array]) -> mx.array:
    if mask is None:
        return scores
    if mask.dtype == mx.bool_:
        return mx.where(mask, scores, mx.finfo(scores.dtype).min)
    return scores + mask.astype(scores.dtype)


def _extend_mask(mask: Optional[mx.array], pool_mask: Optional[mx.array], N: int):
    if mask is None:
        if pool_mask is None:
            return None
        # gmlx: a decode batch of unpadded rows gets no window mask, but
        # rows with fewer pooled entries than the widest still need their
        # zero-filled pooled columns masked out.
        if pool_mask.ndim == 3:
            pool_mask = pool_mask[:, None]
        local = mx.ones((*pool_mask.shape[:-1], N - pool_mask.shape[-1]), dtype=mx.bool_)
        return mx.concatenate([local, pool_mask.astype(mx.bool_)], axis=-1)

    if mask.ndim == 2:
        mask = mask[None, None]
    B, H, L, S = mask.shape

    if pool_mask is None:
        pool_mask = mx.ones((B, H, L, N - S), dtype=mx.bool_)
    elif pool_mask.ndim == 2:
        pool_mask = mx.broadcast_to(pool_mask, (B, H, L, N - S))
    elif pool_mask.ndim == 3:
        pool_mask = mx.broadcast_to(pool_mask[:, None], (B, H, L, N - S))

    full_mask = mx.concatenate([mask, pool_mask], axis=-1)

    return full_mask


@partial(mx.compile, shapeless=True)
def _simple_compress_kv(kv, gate, ape, head_dim):
    weights = mx.softmax(gate.astype(mx.float32) + ape, axis=-2)
    weights = weights.astype(kv.dtype)
    return (kv * weights).sum(axis=-2)


@mx.compile
def _overlap_compress_kv(kv, gate, ape, head_dim):
    B, L, R, D = kv.shape

    gate = gate + ape.astype(gate.dtype)

    kv_0 = mx.zeros((B, 1, R, D // 2), dtype=kv.dtype)
    kv_a, kv_b = mx.split(kv, 2, axis=-1)
    kv_a = mx.concatenate([kv_0, kv_a[:, :-1]], axis=1)
    kv = mx.concatenate([kv_a, kv_b], axis=2)

    gate_0 = mx.full((B, 1, R, D // 2), -mx.inf, dtype=kv.dtype)
    gate_a, gate_b = mx.split(gate, 2, axis=-1)
    gate_a = mx.concatenate([gate_0, gate_a[:, :-1]], axis=1)
    gate = mx.concatenate([gate_a, gate_b], axis=2)

    weights = mx.softmax(gate, axis=-2, precise=True)
    return (kv * weights).sum(axis=-2)


@partial(mx.compile, shapeless=True)
def _exp_sub(logits, log_normalizer):
    return mx.exp(logits - log_normalizer)


def _split_softmax(log_normalizer, logits_a, logits_b, sinks=None):
    # Guard against mlx 0.33.0's shapeless multi-output compile broadcast
    # defect (docs/upstream-defects.md): compiling two outputs together under
    # shapeless=True fails when a later call passes unequal shapes.
    if sinks is not None:
        log_normalizer = mx.logaddexp(log_normalizer, sinks)
    return _exp_sub(logits_a, log_normalizer), _exp_sub(logits_b, log_normalizer)


def _sparse_topk_gather(pooled: mx.array, topk: mx.array, L: int, D: int):
    B = pooled.shape[0]
    idx = topk[:, None, :, :, None]
    return mx.take_along_axis(
        mx.broadcast_to(pooled[:, None, None], (B, 1, L, pooled.shape[1], D)),
        mx.broadcast_to(idx, idx.shape[:-1] + (D,)),
        axis=3,
    )


def _sparse_pooled_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk: mx.array,
    local_mask: Optional[mx.array],
    pooled_mask: Optional[mx.array],
    scale: float,
    sinks: Optional[mx.array],
) -> mx.array:
    L, D = q.shape[2], q.shape[3]
    pooled = _sparse_topk_gather(pooled, topk, L, D)
    return _sparse_gathered_attention(
        q, local_kv, pooled, local_mask, pooled_mask, scale, sinks
    )


def _sparse_gathered_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    local_mask: Optional[mx.array],
    pooled_mask: Optional[mx.array],
    scale: float,
    sinks: Optional[mx.array],
) -> mx.array:
    q_scaled = q * scale
    local_scores = q_scaled @ local_kv.swapaxes(-1, -2)
    local_scores = _apply_score_mask(local_scores, local_mask)
    normalizer = mx.logsumexp(local_scores, -1, keepdims=True)
    if pooled.shape[-2] == 0:
        if sinks is not None:
            normalizer = mx.logaddexp(normalizer, sinks[None, :, None, None])
        local_weights = mx.exp(local_scores - normalizer)
        return (local_weights @ local_kv).astype(q.dtype)

    pooled_sq = pooled.squeeze(1)
    q_bl = q_scaled.transpose(0, 2, 1, 3)
    pooled_scores = q_bl @ pooled_sq.swapaxes(-1, -2)
    pooled_scores = pooled_scores.transpose(0, 2, 1, 3)
    pooled_scores = _apply_score_mask(pooled_scores, pooled_mask)
    normalizer = mx.logaddexp(
        normalizer, mx.logsumexp(pooled_scores, -1, keepdims=True)
    )

    local_weights, pooled_weights = _split_softmax(
        normalizer,
        local_scores,
        pooled_scores,
        sinks[None, :, None, None] if sinks is not None else None,
    )

    out = local_weights @ local_kv
    pw_bl = pooled_weights.transpose(0, 2, 1, 3)
    out = out + (pw_bl @ pooled_sq).transpose(0, 2, 1, 3)
    return out.astype(q.dtype)


# Compiled decode variant: collapses the ~40-node matmul/logsumexp chain
# into one walk node per layer (the C++ graph walk+encode is the decode
# pacer). Decode-only: the ring-full local window and the fixed index_topk
# keep shapes steady. The top-k gather stays eager - it is the only op
# that sees the raw pooled length, which steps every compress_ratio tokens
# and would force a ~5 ms retrace every 4th token at ratio 4.
_sparse_gathered_attention_c = mx.compile(_sparse_gathered_attention)
_COMPILE_SPARSE = os.environ.get("GMLX_COMPILE_SPARSE", "1") != "0"

# Prefill query-block width. A full-length pass scores every query against
# every key of the chunk, so its work and its score tensors grow with the
# square of the prompt; each block scores only the keys its window reaches
# and its own top-k rows. 0 keeps the full-length pass.
_PREFILL_BLOCK = int(os.environ.get("GMLX_DS4_PREFILL_BLOCK", "512") or 0)


def _prefill_block() -> int:
    return max(0, _PREFILL_BLOCK)


def _query_bands(L: int, S: int, window: int, block: int):
    """(qs, qe, ks, ke) per query block over a key array of S rows whose
    last L rows are this call's queries."""
    koff = S - L
    for qs in range(0, L, block):
        qe = min(L, qs + block)
        yield qs, qe, max(0, qs + koff - (window - 1)), qe + koff


def _banded_window_attention(q, kv, mask, scale, sinks, window: int, block: int):
    outs = []
    for qs, qe, ks, ke in _query_bands(q.shape[2], kv.shape[2], window, block):
        band = kv[:, :, ks:ke]
        m = None if mask is None else mask[..., qs:qe, ks:ke]
        outs.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, qs:qe], band, band, scale=scale, mask=m, sinks=sinks
            )
        )
    return mx.concatenate(outs, axis=2)


def _sparse_pooled_attention_banded(
    q, local_kv, pooled, topk, local_mask, pooled_mask, scale, sinks,
    window: int, block: int,
):
    outs = []
    for qs, qe, ks, ke in _query_bands(q.shape[2], local_kv.shape[2], window, block):
        lm = None if local_mask is None else local_mask[..., qs:qe, ks:ke]
        pm = None if pooled_mask is None else pooled_mask[..., qs:qe, :]
        outs.append(
            _sparse_pooled_attention(
                q[:, :, qs:qe], local_kv[:, :, ks:ke], pooled, topk[:, qs:qe],
                lm, pm, scale, sinks,
            )
        )
    return mx.concatenate(outs, axis=2)


# Sparse decode attention kernel (mlx-kquant sdpa_sparse_decode): the window
# and the index-listed pool rows in two dispatches in place of the gather
# and the compiled chain above. It reads the same inputs but keeps the
# softmax in fp32, so it is not bit-identical to the chain; the first use
# checks it against an fp32 reference and keeps it only when it lands at
# least as close as the chain does. GMLX_DS41_SPARSE_KERNEL=0 keeps the
# chain.
_SPARSE_KERNEL_DIMS = (128, 256, 512)
_SPARSE_KERNEL_DTYPES = (mx.float16, mx.bfloat16)
_SPARSE_KERNEL_MAX_L = 4096
# Queries per kernel call at prefill: each block reads the window rows
# its own queries reach, so a narrow block wastes fewer masked rows and a
# wide one makes fewer calls.
_SPARSE_KERNEL_BLOCK = int(os.environ.get("GMLX_DS41_SPARSE_KERNEL_BLOCK", "64") or 0)
_SPARSE_KERNEL: Dict[str, Optional[bool]] = {
    "on": None, "wide": None, "prefill": None, "fp4": None,
}


def _sparse_kernel_wide() -> bool:
    """Whether the kernel takes more than 16 queries per call (earlier
    mlx-kquant builds stop there); probed once, on first need."""
    wide = _SPARSE_KERNEL["wide"]
    if wide is None:
        import mlx_kquant as kq

        D = 128
        try:
            out = kq.sdpa_sparse_decode(
                mx.zeros((1, 1, 17, D), mx.bfloat16),
                mx.zeros((1, 1, 1, D), mx.bfloat16),
                mx.zeros((1, 1, D), mx.bfloat16),
                mx.zeros((1, 17, 1), mx.uint32),
                1.0,
            )
            mx.eval(out)
            wide = True
        except Exception:  # noqa: BLE001 - any refusal means the old cap
            wide = False
        _SPARSE_KERNEL["wide"] = wide
    return wide


def _sparse_kernel_max_l() -> int:
    return _SPARSE_KERNEL_MAX_L if _sparse_kernel_wide() else 16


def _sparse_kernel_block() -> int:
    return max(0, min(_SPARSE_KERNEL_BLOCK, _sparse_kernel_max_l()))


def _sparse_kernel_probe() -> bool:
    import mlx_kquant as kq

    if not hasattr(kq, "sdpa_sparse_decode"):
        return False
    keys = mx.random.split(mx.random.key(7), 4)
    L, D = 2, 128
    q = mx.random.normal((1, 4, L, D), key=keys[0]).astype(mx.bfloat16)
    kv = mx.random.normal((1, 1, 8, D), key=keys[1]).astype(mx.bfloat16)
    pooled = mx.random.normal((1, 12, D), key=keys[2]).astype(mx.bfloat16)
    sinks = mx.random.normal((4,), key=keys[3]).astype(mx.bfloat16)
    topk = mx.array([[[0, 3, 5, 9, 11, 2], [1, 4, 6, 7, 10, 8]]], mx.uint32)
    mask = mx.tril(mx.ones((L, 8), dtype=mx.bool_), k=6)
    sparse_mask = mx.array([[[True] * 5 + [False]] * L])[:, None]
    scale = D ** -0.5
    got = _sparse_kernel_attention(
        q, kv, pooled, topk, mask, sparse_mask, scale, sinks
    )
    if got is None:
        return False

    def run(cast):
        g = _sparse_topk_gather(cast(pooled), topk, L, D)
        return _sparse_gathered_attention(
            cast(q), cast(kv), g, mask, sparse_mask, scale, cast(sinks)
        )

    ref = run(lambda a: a.astype(mx.float32))
    err_k = mx.abs(got.astype(mx.float32) - ref).max().item()
    err_c = mx.abs(run(lambda a: a).astype(mx.float32) - ref).max().item()
    return err_k <= max(err_c, 1e-2)


def _sparse_kernel_ok() -> bool:
    on = _SPARSE_KERNEL["on"]
    if on is None:
        on = False
        if (
            os.environ.get("GMLX_DS41_SPARSE_KERNEL", "1") != "0"
            and mx.metal.is_available()
            and mx.default_device() == mx.Device(mx.gpu)
        ):
            try:
                on = _sparse_kernel_probe()
            except Exception:  # noqa: BLE001 - any failure means the chain
                on = False
        _SPARSE_KERNEL["on"] = on
    return on


def _pool_fp4_probe() -> bool:
    """Whether the sparse kernels take a latent_fp4_pack pool and answer
    exactly as they do on the same rows unpacked."""
    import mlx_kquant as kq

    if not hasattr(kq, "latent_fp4_pack"):
        return False
    keys = mx.random.split(mx.random.key(5), 4)
    L, S, D, W = 3, 8, 128, 4
    q = mx.random.normal((1, 4, L, D), key=keys[0]).astype(mx.bfloat16)
    kv = mx.random.normal((1, 1, S, D), key=keys[1]).astype(mx.bfloat16)
    raw = mx.random.normal((1, 12, D), key=keys[2]).astype(mx.bfloat16)
    sinks = mx.random.normal((4,), key=keys[3]).astype(mx.bfloat16)
    codes, scales = kq.latent_fp4_pack(raw)
    pooled = kq.latent_fp4_unpack(codes, scales, mx.bfloat16)
    topk = mx.array(
        [[[0, 3, 5, 9, 11, 2], [1, 4, 6, 7, 10, 8], [2, 5, 8, 11, 0, 3]]],
        mx.uint32,
    )
    scale = D ** -0.5
    # Packed call first: a kernel without the keyword refuses here.
    got = kq.sdpa_sparse_decode(
        q, kv, codes, topk, scale, sinks=sinks, pool_scales=scales
    )
    want = kq.sdpa_sparse_decode(q, kv, pooled, topk, scale, sinks=sinks)
    if not mx.array_equal(got, want).item():
        return False
    if hasattr(kq, "sdpa_sparse_prefill"):
        got = kq.sdpa_sparse_prefill(
            q, kv, codes, topk, scale, W, sinks=sinks, pool_scales=scales
        )
        want = kq.sdpa_sparse_prefill(q, kv, pooled, topk, scale, W, sinks=sinks)
        if not mx.array_equal(got, want).item():
            return False
    return True


def _pool_fp4_ok() -> bool:
    """Whether the latent pool can rest in the FP4 packed form the sparse
    kernels read directly (GMLX_DS41_POOL_FP4=0 keeps fp16 rows)."""
    on = _SPARSE_KERNEL["fp4"]
    if on is None:
        on = False
        if os.environ.get("GMLX_DS41_POOL_FP4", "1") != "0" and _sparse_kernel_ok():
            try:
                on = _pool_fp4_probe()
            except Exception:  # noqa: BLE001 - any refusal keeps fp16 rows
                on = False
        _SPARSE_KERNEL["fp4"] = on
    return on


def _pool_kernel_args(pooled):
    """The kernel's pool operand and keyword for ``pooled``, packed or not."""
    if isinstance(pooled, PackedPool):
        return pooled.codes, {"pool_scales": pooled.scales}
    return pooled, {}


def _sparse_kernel_mask(mask, L: int, X: int) -> Optional[mx.array]:
    """A bool mask in the kernel's [L, X] / [B, L, X] form, or False when
    the mask is one the kernel cannot take."""
    if mask is None:
        return None
    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_:
        return False
    if mask.size % (L * X) != 0:
        return False
    return mask.reshape(-1, L, X)


def _sparse_kernel_attention(
    q: mx.array,
    local_kv: mx.array,
    pooled: mx.array,
    topk: mx.array,
    local_mask: Optional[mx.array],
    pooled_mask: Optional[mx.array],
    scale: float,
    sinks: Optional[mx.array],
    *,
    rope_kw: Optional[dict] = None,
) -> Optional[mx.array]:
    """The kernel's answer, or None when the shapes or masks fall outside
    what it takes; the caller then runs the chain."""
    B, _, L, D = q.shape
    if (
        D not in _SPARSE_KERNEL_DIMS
        or (L > 16 and L > _sparse_kernel_max_l())
        or q.dtype not in _SPARSE_KERNEL_DTYPES
        or topk.dtype not in (mx.int32, mx.uint32)
        or topk.shape != (B, L, topk.shape[-1])
    ):
        return None
    win_mask = _sparse_kernel_mask(local_mask, L, local_kv.shape[2])
    sel_mask = _sparse_kernel_mask(pooled_mask, L, topk.shape[-1])
    if win_mask is False or sel_mask is False:
        return None
    import mlx_kquant as kq

    pooled, pool_kw = _pool_kernel_args(pooled)
    if rope_kw:
        pool_kw = {**pool_kw, **rope_kw}
    return kq.sdpa_sparse_decode(
        q, local_kv, pooled, topk, scale,
        sinks=sinks, win_mask=win_mask, sel_mask=sel_mask, **pool_kw,
    )


def _sparse_prefill_probe() -> bool:
    """Whether mlx-kquant's prefill kernel (sdpa_sparse_prefill) lands at
    least as close to an fp32 reference as the chain on a small case."""
    import mlx_kquant as kq

    if not hasattr(kq, "sdpa_sparse_prefill"):
        return False
    keys = mx.random.split(mx.random.key(11), 4)
    L, S, D, W = 5, 8, 128, 3
    q = mx.random.normal((1, 4, L, D), key=keys[0]).astype(mx.bfloat16)
    kv = mx.random.normal((1, 1, S, D), key=keys[1]).astype(mx.bfloat16)
    pooled = mx.random.normal((1, 12, D), key=keys[2]).astype(mx.bfloat16)
    sinks = mx.random.normal((4,), key=keys[3]).astype(mx.bfloat16)
    topk = mx.array(
        [[[0, 3, 5, 9, 11, 2], [1, 4, 6, 7, 10, 8], [2, 5, 8, 11, 0, 3],
          [3, 6, 9, 1, 4, 7], [4, 7, 10, 2, 5, 8]]],
        mx.uint32,
    )
    koff = S - L
    rows = mx.arange(koff, S)[:, None]
    cols = mx.arange(S)[None]
    mask = (cols <= rows) & (cols > rows - W)
    sparse_mask = mx.array([[[True] * 5 + [False]] * L])[:, None]
    scale = D ** -0.5
    got = _sparse_kernel_prefill(
        q, kv, pooled, topk, mask, sparse_mask, scale, sinks, W
    )
    if got is None:
        return False

    def run(cast):
        g = _sparse_topk_gather(cast(pooled), topk, L, D)
        return _sparse_gathered_attention(
            cast(q), cast(kv), g, mask, sparse_mask, scale, cast(sinks)
        )

    ref = run(lambda a: a.astype(mx.float32))
    err_k = mx.abs(got.astype(mx.float32) - ref).max().item()
    err_c = mx.abs(run(lambda a: a).astype(mx.float32) - ref).max().item()
    return err_k <= max(err_c, 1e-2)


def _sparse_prefill_ok() -> bool:
    on = _SPARSE_KERNEL["prefill"]
    if on is None:
        on = False
        if (
            os.environ.get("GMLX_DS41_SPARSE_PREFILL", "1") != "0"
            and mx.metal.is_available()
            and mx.default_device() == mx.Device(mx.gpu)
        ):
            try:
                on = _sparse_prefill_probe()
            except Exception:  # noqa: BLE001 - any failure means the bands
                on = False
        _SPARSE_KERNEL["prefill"] = on
    return on


_SPARSE_PREFILL_LP: list[Optional[bool]] = [None]


def _sparse_prefill_takes_left_padding() -> bool:
    """Whether installed mlx_kquant.sdpa_sparse_prefill accepts left_padding."""
    on = _SPARSE_PREFILL_LP[0]
    if on is None:
        on = False
        try:
            import mlx_kquant as kq

            fn = getattr(kq, "sdpa_sparse_prefill", None)
            if fn is not None:
                on = "left_padding" in (getattr(fn, "__doc__", "") or "")
        except Exception:  # noqa: BLE001
            on = False
        _SPARSE_PREFILL_LP[0] = on
    return on


def _sparse_kernel_prefill(
    q, local_kv, pooled, topk, local_mask, pooled_mask, scale, sinks,
    window: int, left_padding: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """Prefill attention through ``sdpa_sparse_prefill``, which derives each
    query's window rows from its position: query l of the L sits at row
    S - L + l of ``local_kv`` and reads the ``window`` rows up to it. Queries
    wider than ``_SPARSE_KERNEL_MAX_L`` slice into ``<= _SPARSE_KERNEL_MAX_L``
    bands so every call stays on the NAX kernel. The caller's ``local_mask``
    must be that band (create_causal_mask with the sliding window, or
    BatchRotatingKVCache's 4D left-padded band when ``left_padding`` is
    supplied). Only its shape is checked. None when the shapes or masks fall
    outside what the kernel takes."""
    B, _, L, D = q.shape
    S = local_kv.shape[2]
    if (
        D not in _SPARSE_KERNEL_DIMS
        or S < L
        or q.dtype not in _SPARSE_KERNEL_DTYPES
        or topk.dtype not in (mx.int32, mx.uint32)
        or topk.shape != (B, L, topk.shape[-1])
    ):
        return None
    if left_padding is not None:
        if (
            not _sparse_prefill_takes_left_padding()
            or not isinstance(left_padding, mx.array)
            or left_padding.dtype != mx.int32
            or left_padding.shape != (B,)
        ):
            return None
        if local_mask is not None and (
            not isinstance(local_mask, mx.array)
            or local_mask.dtype != mx.bool_
            or local_mask.shape not in ((L, S), (B, 1, L, S))
        ):
            return None
    elif local_mask is not None and (
        not isinstance(local_mask, mx.array)
        or local_mask.dtype != mx.bool_
        or local_mask.ndim != 2
        or local_mask.shape[-2:] != (L, S)
    ):
        return None
    sel_mask = _sparse_kernel_mask(pooled_mask, L, topk.shape[-1])
    if sel_mask is False:
        return None
    import mlx_kquant as kq

    pooled, pool_kw = _pool_kernel_args(pooled)
    if L > _SPARSE_KERNEL_MAX_L:
        # mlx-kquant's NAX sdpa_sparse_prefill kernel caps at kMaxQueries
        # (4096); slicing wider chunks keeps every query on the NAX path.
        outs = []
        zero_lp = (
            mx.array(0, dtype=mx.int32) if left_padding is not None else None
        )
        for qs, qe, ks, ke in _query_bands(L, S, window, _SPARSE_KERNEL_MAX_L):
            kw = dict(pool_kw)
            if left_padding is not None:
                kw["left_padding"] = (
                    mx.maximum(left_padding - ks, zero_lp)
                    if ks > 0
                    else left_padding
                )
            sm = None if sel_mask is None else sel_mask[:, qs:qe]
            outs.append(kq.sdpa_sparse_prefill(
                q[:, :, qs:qe], local_kv[:, :, ks:ke], pooled, topk[:, qs:qe],
                scale, window, sinks=sinks, sel_mask=sm, **kw,
            ))
        return mx.concatenate(outs, axis=2)
    if left_padding is not None:
        pool_kw["left_padding"] = left_padding
    return kq.sdpa_sparse_prefill(
        q, local_kv, pooled, topk, scale, window,
        sinks=sinks, sel_mask=sel_mask, **pool_kw,
    )


def _sparse_kernel_attention_banded(
    q, local_kv, pooled, topk, local_mask, pooled_mask, scale, sinks,
    window: int, block: int, left_padding: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """Prefill through the kernel: one call of the prefill kernel when
    mlx-kquant carries it, else one decode-kernel call per query block
    over the window rows that block reaches; None when the kernel
    declines the first block (the caller then runs the chain)."""
    if _sparse_prefill_ok():
        out = _sparse_kernel_prefill(
            q, local_kv, pooled, topk, local_mask, pooled_mask, scale, sinks,
            window, left_padding=left_padding,
        )
        if out is not None:
            return out
    outs = []
    for qs, qe, ks, ke in _query_bands(q.shape[2], local_kv.shape[2], window, block):
        lm = None if local_mask is None else local_mask[..., qs:qe, ks:ke]
        pm = None if pooled_mask is None else pooled_mask[..., qs:qe, :]
        out = _sparse_kernel_attention(
            q[:, :, qs:qe], local_kv[:, :, ks:ke], pooled, topk[:, qs:qe],
            lm, pm, scale, sinks,
        )
        if out is None:
            return None
        outs.append(out)
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


def _dense_sinks_attention(q, kv, sinks, scale):
    return mx.fast.scaled_dot_product_attention(
        q, kv, kv, scale=scale, mask=None, sinks=sinks
    )


def _dense_sinks_attention_pooled(q, kv, pooled, sinks, scale):
    full_kv = mx.concatenate([kv, pooled[:, None]], axis=2)
    return mx.fast.scaled_dot_product_attention(
        q, full_kv, full_kv, scale=scale, mask=None, sinks=sinks
    )


def _dense_sinks_attention_masked(q, kv, mask, sinks, scale):
    return mx.fast.scaled_dot_product_attention(
        q, kv, kv, scale=scale, mask=mask, sinks=sinks
    )


def _dense_sinks_attention_pooled_masked(q, kv, pooled, mask, sinks, scale):
    full_kv = mx.concatenate([kv, pooled[:, None]], axis=2)
    return mx.fast.scaled_dot_product_attention(
        q, full_kv, full_kv, scale=scale, mask=mask, sinks=sinks
    )


# Compiled decode variants for the window (+ pooled) layers: hd512 + sinks
# routes to mlx's fallback graph (matmul / concat sinks / softmax / slice),
# whose movement glue folds into the compiled segments. Tracing the stock
# call keeps the op recipe identical. Gated on a full ring (constant S);
# the pooled length steps every compress_ratio tokens, so those retraces
# are shared across layers via these module-level fns. The masked variants
# cover the MTP verify widths (qL 2-4): the mask is an array argument, not
# a trace key, so each L adds one trace at the ring-full S.
_dense_sinks_attention_c = mx.compile(_dense_sinks_attention)
_dense_sinks_attention_pooled_c = mx.compile(_dense_sinks_attention_pooled)
_dense_sinks_attention_masked_c = mx.compile(_dense_sinks_attention_masked)
_dense_sinks_attention_pooled_masked_c = mx.compile(
    _dense_sinks_attention_pooled_masked
)
_COMPILE_DENSE = os.environ.get("GMLX_COMPILE_DENSE", "1") != "0"
_MOE_MIX_SCORES = os.environ.get("GMLX_V4_MOE_MIX", "1") != "0"


# Vision-Exp image chunks. The processor expands each image into a block of
# sentinel ids (lead PADs, START, rows of IMAGE/NEWLINE, PADs, END) and
# hands the model their absolute [start, end) offsets (``image_spans``, a
# host-side list). Per chunk the model derives, without touching the
# device: which blocks it holds (``image_chunk_blocks``), the image-token
# mask for the router, and the query rows whose sliding-window attention
# widens. Reference (ds4 ``get_window_topk_idxs_visible``): a query inside
# [START..END] sees its causal window PLUS every later key up to END; lead
# PADs and text keep the plain window. That extension only ADDS visibility,
# so the window kernels' result stays correct for every other row and the
# widened rows are recomputed through the masked fallback and spliced in
# (``_patch_span_rows``), keeping the dense transient at
# [heads, span rows, S] rather than [heads, L, S].
_SPAN_FULL_FALLBACK = os.environ.get("GMLX_DSV4_SPAN_FULL_FALLBACK", "0") == "1"


def _lead_pads(start: int) -> int:
    """Lead PAD count of a block that begins at absolute position ``start``
    (reference ``build_image_block``: aligns START to a multiple of 4)."""
    return 3 - start % 4


def image_chunk_blocks(image_spans, offset: int, L: int):
    """Blocks of ``image_spans`` (absolute [start, end) pairs, lead pads
    included) that touch the chunk [offset, offset + L), as chunk-relative
    ``(a, b, lead)`` triples. A block that straddles the chunk edge is a
    caller bug (the chunkers keep blocks whole): raise rather than route
    half a block."""
    if not image_spans:
        return []
    out = []
    lo, hi = int(offset), int(offset) + int(L)
    for span in image_spans:
        s, e = int(span[0]), int(span[1])
        if e <= lo or s >= hi:
            continue
        if s < lo or e > hi:
            raise ValueError(
                f"DeepSeek-V4 image block [{s}, {e}) is cut by the prefill "
                f"chunk [{lo}, {hi}); image blocks must be prefilled whole")
        out.append((s - lo, e - lo, _lead_pads(s)))
    return out


def _image_chunk_masks(mask, blocks, B: int, L: int):
    """(attention mask with the same-span visibility OR'd in, image-token
    mask [B, L], widened query rows [(a, b), ...]) for one image chunk.

    Reference ``get_window_topk_idxs_visible``: a query inside [START, END]
    sees keys [min(i - (window - 1), START), END], its causal window
    united with the whole span (``left_add`` walks the window start back
    to START once the query sits deeper than the window into the block;
    ``right`` reaches END). Lead pads sit before START and keep the plain
    window. The union only adds visibility, so rows outside the spans are
    untouched and a kernel's plain-window result stays correct for them."""
    import numpy as np

    if mask is None or getattr(mask, "ndim", 0) != 2 or mask.shape[0] != L:
        raise ValueError(
            "DeepSeek-V4 image chunk needs the 2-D [L, S] window mask "
            f"(got {None if mask is None else getattr(mask, 'shape', mask)})")
    S = mask.shape[1]
    if S < L:
        raise ValueError(f"window mask width {S} shorter than the chunk {L}")
    idx = np.arange(L)
    ext = np.zeros((L, L), dtype=bool)
    img = np.zeros((L,), dtype=bool)
    rows = []
    for a, b, lead in blocks:
        img[a:b] = True
        p = a + lead  # START
        inside = (idx >= p) & (idx < b)
        ext |= inside[:, None] & inside[None, :]
        rows.append((p, b))  # START..END: every in-span query row
    full = np.zeros((L, S), dtype=bool)
    full[:, S - L:] = ext  # the chunk's own keys are the last L columns
    merged = mask | mx.array(full)
    image_mask = mx.broadcast_to(mx.array(img)[None], (B, L))
    return merged, image_mask, rows


def _mask_rows(m, a: int, b: int):
    """Query rows [a, b) of a mask of any rank (rows on axis -2)."""
    if m is None:
        return None
    if m.ndim == 2:
        return m[a:b]
    if m.ndim == 3:
        return m[:, a:b]
    return m[..., a:b, :]


def _patch_span_rows(out, image_rows, recompute):
    """Splice recomputed query rows into a kernel's [B, H, L, D] output.
    ``recompute(a, b)`` returns rows [a, b) under the widened mask."""
    for a, b in image_rows:
        patch = recompute(a, b)
        parts = []
        if a > 0:
            parts.append(out[:, :, :a])
        parts.append(patch)
        if b < out.shape[2]:
            parts.append(out[:, :, b:])
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
    return out


def _kernels_allowed(image_rows) -> bool:
    """Debug switch: GMLX_DSV4_SPAN_FULL_FALLBACK=1 routes image chunks
    through the masked fallback for the whole chunk (the reference side of
    the row-patch equivalence test)."""
    return not (image_rows and _SPAN_FULL_FALLBACK)


def _kernel_window_attention(module, q, kv, pooled, sinks, offset, ratio):
    """Sliding-window (+ causally visible pooled) attention via the DSA
    sparse kernel (mlx-kquant), replacing masked-dense SDPA that pays full
    L x S quadratic work for a sliding_window-wide live band.

    With an identity top-k over the pooled rows, the kernel's causal clamp
    (offset + pos + 1) // ratio reproduces DS4PoolingCache.make_mask exactly,
    so no mask is materialized. pooled=None serves window-only layers: one
    dummy pooled row that a 2**30 ratio keeps invisible at any reachable
    offset. The kernel has no backward, so a training step falls back.
    Returns [B, 64, qL, 512], or None to fall back."""
    if module.training:
        return None
    B, H, L, D = q.shape
    if H != 64 or D != 512 or kv.shape[1] != 1 or kv.shape[2] < L:
        return None
    # One threadgroup per query position underfills the GPU at decode
    # widths, same as the sparse-branch kernel: prefill only.
    min_l = int(os.environ.get("GMLX_DSA_WINDOW_MIN_L", "64"))
    if L < min_l:
        return None
    try:
        import mlx_kquant as kq

        if pooled is None:
            pooled = mx.zeros((B, 1, D), dtype=q.dtype)
            topk = mx.zeros((B, 1, L, 1), dtype=mx.uint32)
            ratio = 1 << 30
        else:
            P = pooled.shape[1]
            topk = mx.broadcast_to(
                mx.arange(P, dtype=mx.uint32)[None, None, None],
                (B, 1, L, P),
            )
        return kq.dsa_sparse_attention(
            q,
            kv,
            pooled,
            topk,
            sinks,
            module.scale,
            offset,
            ratio,
            module.config.sliding_window,
        ).astype(q.dtype)
    except Exception as exc:  # noqa: BLE001 - permanent fallback
        _dsa_disable("window", exc)
        return None


_KQ_ROUTER_STATE = {"ok": None}
_KQ_ROUTER_MATMUL_STATE = {"ok": None}


def _kq_router_available() -> bool:
    """One-time probe for the mlx-kquant router kernel's sqrtsoftplus arm
    (feature-sniffed from the docstring so older kquant builds fall back)."""
    ok = _KQ_ROUTER_STATE["ok"]
    if ok is None:
        ok = os.environ.get("GMLX_V4_KQ_ROUTER", "1") != "0"
        if ok:
            try:
                import mlx_kquant as kq

                ok = mx.metal.is_available() and "sqrtsoftplus" in (
                    getattr(kq.moe_router_topk, "__doc__", "") or ""
                )
            except Exception:  # noqa: BLE001 - optional dependency
                ok = False
        _KQ_ROUTER_STATE["ok"] = ok
    return ok


def _kq_router_matmul_available() -> bool:
    """One-time probe for mlx-kquant's fused router matmul + top-k kernel."""
    ok = _KQ_ROUTER_MATMUL_STATE["ok"]
    if ok is None:
        ok = _kq_router_available() and _kq_skinny_available()
        if ok:
            try:
                import mlx_kquant as kq

                ok = hasattr(kq, "moe_router_matmul_topk")
            except Exception:  # noqa: BLE001 - optional dependency
                ok = False
        _KQ_ROUTER_MATMUL_STATE["ok"] = ok
    return ok


_KQ_SKINNY_STATE = {"ok": None}


def _kq_skinny_available() -> bool:
    """One-time probe for mlx-kquant's skinny_matmul (older builds fall
    back to the stock matmul)."""
    ok = _KQ_SKINNY_STATE["ok"]
    if ok is None:
        ok = os.environ.get("GMLX_KQ_SKINNY", "1") != "0"
        if ok:
            try:
                import mlx_kquant as kq

                ok = mx.metal.is_available() and hasattr(kq, "skinny_matmul")
            except Exception:  # noqa: BLE001 - optional dependency
                ok = False
        _KQ_SKINNY_STATE["ok"] = ok
    return ok


def _skinny_or_matmul(x, w, kernel: bool = True):
    """x @ w.T; token widths 2..16 route around MLX's small-N GEMM cliff
    (the stock path leaves the GEMV specialization at M >= 2 and runs
    these shapes 4-8x below their bytes). ``kernel`` False keeps to the
    matmul, which has a backward: the kernel has none.

    The width counts every sequence's rows. A decode batch holds one token
    a row, which the stock path runs as one GEMM, at TF32 on an M5 when
    the weight is float32, where a row alone runs a float32 GEMV. The
    router's float32 weight feeds its top-k, so a row would pick other
    experts beside another request than it picks alone."""
    rows = x.size // x.shape[-1]
    if (
        kernel
        and (2 <= rows <= 16 or 2 <= x.shape[-2] <= 16)
        and x.shape[-1] % 4 == 0
        and x.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and (w.dtype == x.dtype or w.dtype == mx.float32)
        and mx.default_device() == mx.gpu
        and _kq_skinny_available()
    ):
        import mlx_kquant as kq

        if rows <= 16:
            y = kq.skinny_matmul(x.reshape(1, rows, x.shape[-1]), w)
            return y.reshape(*x.shape[:-1], w.shape[0])
        return kq.skinny_matmul(x, w)
    return x @ w.T


def _skinny_linear(lin, x, kernel: bool = True):
    """lin(x); dense no-bias Linears at token widths 2..16 take the
    skinny kernel, quantized or biased modules keep their own path."""
    if type(lin) is nn.Linear and "bias" not in lin:
        return _skinny_or_matmul(x, lin.weight, kernel)
    return lin(x)


class MoEGate(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.hash = layer_idx < config.num_hash_layers
        self.scoring_func = config.scoring_func
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = mx.zeros((self.num_experts, self.hidden_dim))
        if self.hash:
            self.tid2eid = mx.zeros((config.vocab_size, self.top_k), dtype=mx.int32)
        else:
            self.e_score_correction_bias = mx.zeros(
                (self.num_experts,), dtype=mx.float32
            )
        # Trunk layers only: the MTP head block never sees image tokens.
        self.vision_router_bias = bool(
            getattr(config, "vision_router_bias", False)
        ) and layer_idx < config.num_hidden_layers
        if self.vision_router_bias:
            self.e_score_correction_bias_vl = mx.zeros(
                (self.num_experts,), dtype=mx.float32
            )

    def __call__(
        self,
        x: mx.array,
        input_ids: Optional[mx.array] = None,
        image_mask: Optional[mx.array] = None,
    ):
        if image_mask is None and not self.hash and x.shape[-1] > 0:
            t = x.size // x.shape[-1]
            if (
                self.scoring_func == "sqrtsoftplus"
                and self.norm_topk_prob
                and 1 <= t <= 16
                and x.shape[-1] % 4 == 0
                and x.dtype in (mx.float16, mx.bfloat16, mx.float32)
                and self.weight.dtype == mx.float32
                and self.num_experts <= 1024
                and 1 <= self.top_k <= min(self.num_experts, 16)
                and not self.training
                and _kq_router_matmul_available()
                and mx.default_device().type == mx.gpu
            ):
                import mlx_kquant as kq

                inds, weights = kq.moe_router_matmul_topk(
                    x.reshape(t, x.shape[-1]),
                    self.weight,
                    self.top_k,
                    True,
                    shared_gate=False,
                    bias=self.e_score_correction_bias,
                    scoring="sqrtsoftplus",
                    scale=self.routed_scaling_factor,
                )
                shp = x.shape[:-1]
                return inds.reshape(*shp, self.top_k), weights.reshape(
                    *shp, self.top_k
                )

        logits = _skinny_or_matmul(x, self.weight, not self.training)

        if image_mask is not None:
            if not self.vision_router_bias:
                raise ValueError(
                    "DeepSeek-V4 image tokens need the vision router bias "
                    "(exp_probs_b_vl); this checkpoint carries none")
            if self.hash:
                if input_ids is None:
                    raise ValueError("DeepSeek-V4 hash routing requires input_ids.")
                return _hash_expert_select_vl(
                    input_ids,
                    logits,
                    self.tid2eid,
                    self.e_score_correction_bias_vl,
                    image_mask,
                    self.top_k,
                    self.routed_scaling_factor,
                    self.norm_topk_prob,
                    self.scoring_func,
                )
            return _expert_select_vl(
                logits,
                self.e_score_correction_bias,
                self.e_score_correction_bias_vl,
                image_mask,
                self.top_k,
                self.routed_scaling_factor,
                self.norm_topk_prob,
                self.scoring_func,
            )

        if self.hash:
            if input_ids is None:
                raise ValueError("DeepSeek-V4 hash routing requires input_ids.")
            inds, weights = _hash_expert_select(
                input_ids,
                logits,
                self.tid2eid,
                self.routed_scaling_factor,
                self.norm_topk_prob,
                self.scoring_func,
            )
        else:
            t = logits.size // self.num_experts if self.num_experts > 0 else 0
            if (
                self.scoring_func == "sqrtsoftplus"
                and self.norm_topk_prob
                and t > 0
                and t * self.top_k < 64
                and logits.dtype in (mx.float16, mx.bfloat16, mx.float32)
                and self.num_experts <= 1024
                and 1 <= self.top_k <= min(self.num_experts, 16)
                and not self.training
                and _kq_router_available()
                and mx.default_device().type == mx.gpu  # kernel has no CPU arm
            ):
                import mlx_kquant as kq

                inds, weights = kq.moe_router_topk(
                    logits.reshape(t, self.num_experts),
                    self.top_k,
                    True,
                    shared_gate=False,
                    bias=self.e_score_correction_bias,
                    scoring="sqrtsoftplus",
                    scale=self.routed_scaling_factor,
                )
                shp = logits.shape[:-1]
                inds = inds.reshape(*shp, self.top_k)
                weights = weights.reshape(*shp, self.top_k)
            else:
                inds, weights = _expert_select(
                    logits,
                    self.e_score_correction_bias,
                    self.top_k,
                    self.routed_scaling_factor,
                    self.norm_topk_prob,
                    self.scoring_func,
                )

        return inds, weights


class DeepseekV4MLP(nn.Module):
    def __init__(
        self,
        config: ModelArgs,
        intermediate_size: Optional[int] = None,
        swiglu_limit: float = 0.0,
    ):
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.swiglu_limit = swiglu_limit

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(
            _limited_swiglu(self.gate_proj(x), self.up_proj(x), self.swiglu_limit)
        )


class DeepseekV4MoE(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.config = config
        self.gate = MoEGate(config, layer_idx)
        self.switch_mlp = SwitchGLU(
            config.hidden_size,
            config.moe_intermediate_size,
            config.n_routed_experts,
            activation=LimitedSwiGLU(config.swiglu_limit),
        )
        self.shared_experts = DeepseekV4MLP(
            config,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            swiglu_limit=config.swiglu_limit,
        )
        self.sharding_group = None

    def __call__(
        self,
        x: mx.array,
        input_ids: mx.array,
        image_mask: Optional[mx.array] = None,
    ) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)

        inds, scores = self.gate(x, input_ids, image_mask)
        y = self._routed(x, inds, scores)
        y = self._with_shared(x, y, scores)

        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y

    def _routed(self, x, inds, scores):
        """The routed experts: the fused arm takes the scores and folds the
        weighted sum into the down gather (one dispatch, no [..., k, H]
        intermediate); it returns unmixed whenever that path is
        ineligible."""
        if _MOE_MIX_SCORES and getattr(self.switch_mlp, "_kq_mix_scores", False):
            return self.switch_mlp(x, inds, scores)
        return self.switch_mlp(x, inds)

    def _with_shared(self, x, y, scores):
        """Add the shared expert exactly once: an unmixed return is mixed
        here and gets it; a mixed return from a stamped shexp fold
        (``_kq_shexp_mod``) already carries it."""
        if y.ndim == scores.ndim + 1:
            y = (y * scores[..., None].astype(y.dtype)).sum(-2)
        elif getattr(self.switch_mlp, "_kq_shexp_mod", None) is not None:
            return y
        return y + self.shared_experts(x)


class Compressor(nn.Module):

    def __init__(self, config: ModelArgs, compress_ratio: int, head_dim: int):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.overlap = compress_ratio == 4
        self.out_dim = head_dim * (2 if self.overlap else 1)
        self.wkv = nn.Linear(config.hidden_size, self.out_dim, bias=False)
        self.wgate = nn.Linear(config.hidden_size, self.out_dim, bias=False)
        self._kv_gate_fused = None
        self.ape = mx.zeros((compress_ratio, self.out_dim), dtype=mx.float32)
        self.norm = nn.RMSNorm(head_dim, eps=config.rms_norm_eps)
        self.rope = DeepseekV4RoPE(
            config.qk_rope_head_dim,
            config.compress_rope_theta,
            rope_scaling_for(config),
            config.max_position_embeddings,
            freq_scale=compress_ratio,
        )
        # QAT round-trip for freshly pooled rows (ds4.c compressor site):
        # attention compressor rows get the FP8 treatment on the non-RoPE
        # dims; indexer compressor rows get Hadamard-128 + FP4 on the whole
        # row. Dispatch on head_dim, mirroring the C reference.
        if head_dim == config.head_dim:
            self._qat = "fp8"
        elif head_dim == config.index_head_dim:
            self._qat = "fp4"
        else:
            self._qat = None

    def __call__(
        self,
        x: mx.array,
        pool_cache: Optional[DS4PoolingCache],
        offset: Union[int, mx.array],
        fetch: bool = True,
    ) -> mx.array:
        B, _, _ = x.shape
        if self._kv_gate_fused is not None:
            kv, gate = _pair_split(self._kv_gate_fused, self.out_dim, x)
        else:
            kv = self.wkv(x)
            gate = self.wgate(x)
        if pool_cache is None:
            usable = (kv.shape[1] // self.compress_ratio) * self.compress_ratio
            ready_kv, ready_gate = kv[:, :usable], gate[:, :usable]
            pool_base = offset
        else:
            ready_kv, ready_gate, pool_base = pool_cache.accumulate_windows(
                kv, gate, offset
            )

        if ready_kv.size == 0:
            new_pooled = mx.zeros((B, 0, self.head_dim), dtype=x.dtype)
        else:
            compress_func = (
                _overlap_compress_kv if self.overlap else _simple_compress_kv
            )
            kv = mx.unflatten(ready_kv, 1, (-1, self.compress_ratio))
            gate = mx.unflatten(ready_gate, 1, (-1, self.compress_ratio))
            new_pooled = compress_func(kv, gate, self.ape, self.head_dim)
            new_pooled = self.norm(new_pooled)
            new_pooled = self.rope(
                new_pooled[:, None],
                offset=pool_base,
            ).squeeze(1)
            if self._qat == "fp8":
                new_pooled = _compressor_fp8_qat(
                    new_pooled, self.rope_head_dim, training=self.training
                )
            elif self._qat == "fp4":
                new_pooled = _indexer_qat_roundtrip(
                    new_pooled, training=self.training
                )
            if self.overlap and pool_cache is not None:
                # accumulate_windows prepended the previous completed window
                # so the kernel's cross-window shift links this call's first
                # window to its true predecessor; the prepended window's own
                # pooled row is a recompute of one already in the pool.
                new_pooled = new_pooled[:, 1:]

        if pool_cache is not None:
            if fetch:
                new_pooled = pool_cache.update_and_fetch(new_pooled)
            else:
                # Sparse decode under quantized storage: append only; the
                # caller reads back its top-k rows via gather_pooled instead
                # of a full-pool dequantize.
                if new_pooled.shape[1] > 0:
                    pool_cache.append_pooled(new_pooled)
                new_pooled = mx.zeros((B, 0, self.head_dim), dtype=x.dtype)

        return new_pooled


class Indexer(nn.Module):
    def __init__(self, config: ModelArgs, compress_ratio: int):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.compressor = Compressor(config, compress_ratio, self.head_dim)
        self.scale = self.head_dim**-0.5

    def __call__(
        self,
        x: mx.array,
        q_residual: mx.array,
        position_rope: DeepseekV4RoPE,
        pool_cache: Optional[DS4PoolingCache],
        offset: Union[int, mx.array],
    ):
        B, L, _ = x.shape
        pooled = self.compressor(x, pool_cache, offset)
        if pooled.shape[1] == 0:
            return None

        q_raw = self.wq_b(q_residual).reshape(B, L, self.n_heads, self.head_dim)
        q = _rope_kernels.transpose_rope_q(q_raw, position_rope, offset, self.training)
        if q is None:
            q = position_rope(q_raw.transpose(0, 2, 1, 3), offset)
        # Quantized-operand prefill arm: emit codes+scales from the same QAT
        # core before the fp16 round-trip (bit-consistent by kernel contract:
        # qat_quant(x) == qat_pack(qat(x))). Prefill widths only; decode and
        # every fallback path keep consuming the round-tripped fp16 q. A
        # training step skips the arm. Its pool grid check evaluates the
        # pool, which a compiled step refuses, and the fp16 kernel gives
        # the same scores.
        q_quant = None
        if (
            L > 4
            and not self.training
            and _dsa_probe("indexer")
            and _dsa_probe("indexer_q")
        ):
            try:
                import mlx_kquant as kq

                q_quant = kq.dsa_indexer_qat_quant(q)
            except Exception as exc:  # noqa: BLE001 - permanent fallback
                _dsa_disable("indexer_q", exc)
        q = _indexer_qat_roundtrip(q, training=self.training)

        pmask = (
            pool_cache.make_mask(L, offset)
            if pool_cache is not None
            else _cacheless_pool_mask(
                pooled.shape[1], L, offset, self.compressor.compress_ratio
            )
        )
        k = min(self.index_topk, pooled.shape[1])

        if k == self.index_topk and _dsa_probe("indexer"):
            topk = self._kernel_topk(
                x, q, pooled, pmask, k,
                offset if pool_cache is not None else None,
                q_quant=q_quant,
                dense=dense_pool_keys(pool_cache, pooled),
            )
            if topk is not None:
                return topk

        scores = q.astype(mx.float32) @ pooled[:, None].swapaxes(-1, -2).astype(
            mx.float32
        )
        scores = mx.maximum(scores, 0) * self.scale
        weights = _skinny_linear(
            self.weights_proj, x, not self.training
        ).astype(mx.float32) * (self.n_heads**-0.5)
        scores = (scores * weights.swapaxes(-1, -2)[..., None]).sum(axis=1)
        if pmask is not None:
            scores = mx.where(
                pmask if pmask.ndim == 3 else pmask[None],
                scores,
                mx.finfo(scores.dtype).min,
            )
        return mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]

    def _kernel_topk(
        self,
        x: mx.array,
        q: mx.array,
        pooled: mx.array,
        pmask: Optional[mx.array],
        k: int,
        offset: Optional[int] = None,
        q_quant: Optional[tuple] = None,
        dense: Optional[mx.array] = None,
    ) -> Optional[mx.array]:
        """Native indexer scores + radix top-k (mlx-kquant).

        Selection-equivalent to the inline path: self.scale is dropped
        (top-k is invariant under a positive factor) and n_heads**-0.5
        folds into the per-head weights. Decode widths (L <= 4) take the
        fused direct-score kernel, which reproduces make_mask(L, offset)
        from (offset, ratio) instead of applying pmask; offset is None
        when there is no pool cache, keeping that arm off. Prefill widths
        pad pooled keys -- and, for unaligned chunk tails, the queries and
        per-token weights -- to a 64 multiple for the GEMM and slice the
        scores back to [L, P] before selection. When ``q_quant`` carries the
        QAT codes+scales and the indexer_q path is armed, scoring runs the
        int8 tensor-op kernel on quantized operands (bit-equal scores,
        certified by the pool grid check); any failure falls back to the
        fp16 kernel, then inline. ``dense`` is the dense buffer whose first
        columns are ``pooled`` (see dense_pool_keys): prefill widths score
        its columns and slice back, where a narrowed slice would be copied
        whole by the kernel. Returns [B, L, k] uint32, or None to fall
        back."""
        B, H, L, D = q.shape
        P = pooled.shape[1]
        if H not in (32, 64) or D != 128 or k not in (512, 2048) or P < k:
            return None
        if (
            L <= 4
            and H == 64
            and isinstance(offset, int)
            # qL >= 3 is occupancy-starved on small pools and measured
            # slower than the inline path below 2048 rows.
            and (L <= 2 or P >= 2048)
            and os.environ.get("GMLX_DSA_INDEXER_DECODE", "1") != "0"
        ):
            try:
                import mlx_kquant as kq

                if hasattr(kq, "dsa_indexer_score_decode"):
                    weights = _skinny_linear(
                        self.weights_proj, x, not self.training
                    ) * (self.n_heads**-0.5)
                    scores = kq.dsa_indexer_score_decode(
                        q,
                        pooled,
                        weights,
                        offset,
                        self.compressor.compress_ratio,
                    )
                    return mx.stop_gradient(
                        kq.dsa_topk_indices(scores, k, bucketed=True)[:, 0])
            except Exception as exc:  # noqa: BLE001 - permanent fallback
                _dsa_disable("indexer", exc)
                return None
        # Prefill widths only below this point; the decode arm above covers
        # L <= 4 and pad-to-64 measured slower than inline at those widths.
        # Unaligned widths pad the queries to the kernel's 64 multiple and
        # slice back: on a deep pool the inline fallback materializes a
        # [heads, L, P] fp32 score block, so at P >= 2048 the kernel arms
        # for any width above the decode arm; below that the inline path is
        # cheap and keeps its measured edge under min_l.
        min_l = int(os.environ.get("GMLX_DSA_INDEXER_MIN_L", "64"))
        if L <= 4 or (L < min_l and P < 2048):
            return None
        try:
            import mlx_kquant as kq

            weights = self.weights_proj(x) * (self.n_heads**-0.5)
            keys = (pooled if dense is None else dense)[:, None]
            pad_n = keys.shape[2] - P + (-keys.shape[2]) % 64
            if keys.shape[2] < P + pad_n:
                keys = mx.concatenate(
                    [keys, mx.zeros((B, 1, P + pad_n - keys.shape[2], D),
                                    dtype=keys.dtype)],
                    axis=2,
                )
            pad_l = (-L) % 64
            q_in = q
            if pad_l:
                q_in = mx.concatenate(
                    [q, mx.zeros((B, H, pad_l, D), dtype=q.dtype)], axis=2
                )
                weights = mx.concatenate(
                    [weights,
                     mx.zeros((B, pad_l, H), dtype=weights.dtype)],
                    axis=1,
                )
            scores = None
            if q_quant is not None and _dsa_probe("indexer_q"):
                # Quantized-operand arm: exact int8 tensor-op MMA over the
                # codes the model's own QAT already produced. Lossless only
                # while pool rows sit on the FP4 grid -- certified once per
                # process, disarmed permanently otherwise. Zero-padding is
                # exact (zero codes score zero).
                try:
                    if not _pool_rows_on_grid(pooled):
                        raise ValueError(
                            "indexer pool rows are not FP4-grid fixed points"
                        )
                    qc, qs = q_quant
                    if pad_l:
                        qc = mx.concatenate(
                            [qc, mx.zeros((B, H, pad_l, D), dtype=qc.dtype)],
                            axis=2,
                        )
                        qs = mx.concatenate(
                            [qs,
                             mx.zeros((B, H, pad_l, qs.shape[-1]),
                                      dtype=qs.dtype)],
                            axis=2,
                        )
                    kc, ks = kq.dsa_indexer_qat_pack(keys)
                    scores = kq.dsa_indexer_scores_q(
                        qc, qs, kc, ks, weights, causal=False
                    )
                except Exception as exc:  # noqa: BLE001 - permanent fallback
                    _dsa_disable("indexer_q", exc)
                    scores = None
            if scores is None:
                scores = kq.dsa_indexer_scores(q_in, keys, weights,
                                               causal=False)
            if pad_n or pad_l:
                scores = scores[..., :L, :P]
            if pmask is not None:
                pm = pmask if pmask.ndim == 3 else pmask[None]
                scores = mx.where(
                    pm[:, None], scores, mx.finfo(scores.dtype).min
                )
            return mx.stop_gradient(
                kq.dsa_topk_indices(scores, k, bucketed=True)[:, 0])
        except Exception as exc:  # noqa: BLE001 - permanent fallback
            _dsa_disable("indexer", exc)
            return None


class LocalAttention(nn.Module):
    """DeepSeek V4 attention with no KV compression."""

    reads_paged_kv = True

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.compress_ratio = 0
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.scale = self.head_dim**-0.5

        self.wq_a = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._qa_kv_fused = None
        self._qa_rows = 0
        self.wo_a = MultiLinear(
            self.n_heads * self.head_dim // config.o_groups,
            config.o_lora_rank,
            config.o_groups,
        )
        self.wo_b = nn.Linear(
            config.o_groups * config.o_lora_rank,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)

        self.rope = DeepseekV4RoPE(
            config.qk_rope_head_dim,
            plain_rope_base(config),
            None,
            config.max_position_embeddings,
        )

        self.sharding_group = None

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        image_rows=None,
    ) -> mx.array:
        B, L, _ = x.shape
        offset = cache.offset if cache is not None else 0
        offset = mx.array(offset) if isinstance(offset, mx.array) else offset

        if self._qa_kv_fused is not None:
            qa_out, kv_out = _pair_split(self._qa_kv_fused, self._qa_rows, x)
        else:
            qa_out, kv_out = self.wq_a(x), self.wkv(x)
        q = self.wq_b(self.q_norm(qa_out))
        q = q.reshape(B, L, self.n_heads, self.head_dim)
        q = mx.fast.rms_norm(q, None, self.config.rms_norm_eps)
        qf = _rope_kernels.transpose_rope_q(q, self.rope, offset, self.training)
        q = self.rope(q.transpose(0, 2, 1, 3), offset) if qf is None else qf

        kv = self.kv_norm(kv_out).reshape(B, 1, L, self.head_dim)
        kv = self.rope(kv, offset)
        kv = _kv_qat_roundtrip(
            kv, self.config.qk_rope_head_dim, training=self.training
        )
        if cache is not None:
            kv, _ = cache.update_and_fetch(kv, mx.zeros((B, 1, L, 0)))

        sinks = self.attn_sink.astype(q.dtype)
        out = None
        from_kernel = False
        if (
            _dsa_probe("window")
            and isinstance(offset, int)
            and isinstance(kv, mx.array)
            and _kernels_allowed(image_rows)
        ):
            out = _kernel_window_attention(self, q, kv, None, sinks, offset, 0)
            from_kernel = out is not None
        if out is None and _COMPILE_DENSE and L <= 4 and isinstance(kv, mx.array):
            if mask is None and kv.shape[2] == self.config.sliding_window:
                out = _dense_sinks_attention_c(q, kv, sinks, self.scale)
            elif (
                mask is not None
                and kv.shape[2] == self.config.sliding_window + L - 1
            ):
                # Verify widths: ring-full concat fetch (constant S per L).
                out = _dense_sinks_attention_masked_c(
                    q, kv, mask, sinks, self.scale
                )
        if out is None:
            out = scaled_dot_product_attention(
                q,
                kv,
                kv,
                cache=cache,
                scale=self.scale,
                mask=mask,
                sinks=sinks,
            )
        if from_kernel and image_rows:
            # The kernel saw the plain window; widen the in-block rows.
            out = _patch_span_rows(
                out,
                image_rows,
                lambda a, b: scaled_dot_product_attention(
                    q[:, :, a:b],
                    kv,
                    kv,
                    cache=cache,
                    scale=self.scale,
                    mask=_mask_rows(mask, a, b),
                    sinks=sinks,
                ),
            )
        grouped = _rope_kernels.inv_rope_group_transpose(
            out, self.rope, offset, self.o_groups, self.training
        )
        if grouped is None:
            out = self.rope(out, offset, inverse=True)
            out = out.reshape(B, self.o_groups, -1, L, self.head_dim)
            grouped = out.transpose(0, 1, 3, 2, 4).flatten(-2)
        out = self.wo_a(grouped)
        out = out.transpose(0, 2, 1, 3).flatten(-2)
        out = self.wo_b(out)

        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)

        return out


class CompressedAttention(nn.Module):
    """DeepSeek V4 attention with pooled KV compression."""

    reads_paged_kv = True

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.scale = self.head_dim**-0.5

        self.wq_a = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._qa_kv_fused = None
        self._qa_rows = 0
        self.wo_a = MultiLinear(
            self.n_heads * self.head_dim // config.o_groups,
            config.o_lora_rank,
            config.o_groups,
        )
        self.wo_b = nn.Linear(
            config.o_groups * config.o_lora_rank,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)

        # Compressed layers use Yarn-scaled RoPE
        self.rope = DeepseekV4RoPE(
            config.qk_rope_head_dim,
            config.compress_rope_theta,
            rope_scaling_for(config),
            config.max_position_embeddings,
        )
        self.compressor = Compressor(config, self.compress_ratio, self.head_dim)

        self.sharding_group = None

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        image_rows=None,
    ) -> mx.array:
        B, L, _ = x.shape
        local_cache = cache[0] if cache is not None else None
        pool_cache = cache[1] if cache is not None else None
        offset = local_cache.offset if local_cache is not None else 0
        offset = mx.array(offset) if isinstance(offset, mx.array) else offset

        if self._qa_kv_fused is not None:
            qa_out, kv_out = _pair_split(self._qa_kv_fused, self._qa_rows, x)
        else:
            qa_out, kv_out = self.wq_a(x), self.wkv(x)
        q = self.wq_b(self.q_norm(qa_out))
        q = q.reshape(B, L, self.n_heads, self.head_dim)
        q = mx.fast.rms_norm(q, None, self.config.rms_norm_eps)
        qf = _rope_kernels.transpose_rope_q(q, self.rope, offset, self.training)
        q = self.rope(q.transpose(0, 2, 1, 3), offset) if qf is None else qf

        kv = self.kv_norm(kv_out).reshape(B, 1, L, self.head_dim)
        kv = self.rope(kv, offset)
        kv = _kv_qat_roundtrip(
            kv, self.config.qk_rope_head_dim, training=self.training
        )
        if local_cache is not None:
            kv, _ = local_cache.update_and_fetch(kv, mx.zeros((B, 1, L, 0)))

        # Pool tokens into compressed KV and concatenate with local KV
        pooled = self.compressor(x, pool_cache, offset)
        sinks = self.attn_sink.astype(q.dtype)

        out = None
        from_kernel = False
        if (
            _dsa_probe("window")
            and isinstance(offset, int)
            and isinstance(kv, mx.array)
            and _kernels_allowed(image_rows)
        ):
            out = _kernel_window_attention(
                self,
                q,
                kv,
                pooled if pooled.shape[1] > 0 else None,
                sinks,
                offset,
                self.compress_ratio,
            )
            from_kernel = out is not None
        if out is None and _COMPILE_DENSE and L <= 4 and isinstance(kv, mx.array):
            if mask is None and kv.shape[2] == self.config.sliding_window:
                # mask None leaves only the pooled validity mask, which a
                # batch makes when its rows hold different pooled lengths.
                pooled_mask = (
                    pool_cache.make_mask(L, offset)
                    if pool_cache is not None and pooled.shape[1] > 0
                    else None
                )
                if pooled_mask is not None:
                    mask_ext = _extend_mask(
                        None, pooled_mask, kv.shape[2] + pooled.shape[1]
                    )
                    out = _dense_sinks_attention_pooled_masked_c(
                        q, kv, pooled, mask_ext, sinks, self.scale
                    )
                elif pooled.shape[1] > 0:
                    out = _dense_sinks_attention_pooled_c(
                        q, kv, pooled, sinks, self.scale
                    )
                else:
                    out = _dense_sinks_attention_c(q, kv, sinks, self.scale)
            elif (
                mask is not None
                and kv.shape[2] == self.config.sliding_window + L - 1
            ):
                # Verify widths: masks stay eager (the pooled visibility
                # mask sees the raw pooled length); the sdpa glue compiles.
                if pooled.shape[1] > 0:
                    pooled_mask = (
                        pool_cache.make_mask(L, offset)
                        if pool_cache is not None
                        else None
                    )
                    mask_ext = _extend_mask(
                        mask, pooled_mask, kv.shape[2] + pooled.shape[1]
                    )
                    out = _dense_sinks_attention_pooled_masked_c(
                        q, kv, pooled, mask_ext, sinks, self.scale
                    )
                else:
                    out = _dense_sinks_attention_masked_c(
                        q, kv, mask, sinks, self.scale
                    )
        if out is None:
            pooled_mask = None
            if pooled.shape[1] > 0:
                if hasattr(kv, "materialize"):
                    kv = kv.materialize()
                pooled_mask = (
                    pool_cache.make_mask(L, offset)
                    if pool_cache is not None
                    else None
                )
                kv = mx.concatenate([kv, pooled[:, None]], axis=2)

            mask = _extend_mask(mask, pooled_mask, kv.shape[2])

            out = scaled_dot_product_attention(
                q,
                kv,
                kv,
                cache=local_cache,
                scale=self.scale,
                mask=mask,
                sinks=sinks,
            )
        if from_kernel and image_rows:
            pooled_mask = None
            full_kv = kv
            if pooled.shape[1] > 0:
                pooled_mask = (
                    pool_cache.make_mask(L, offset)
                    if pool_cache is not None
                    else None
                )
                full_kv = mx.concatenate([kv, pooled[:, None]], axis=2)

            def _widened(a, b):
                m = _extend_mask(
                    _mask_rows(mask, a, b),
                    _mask_rows(pooled_mask, a, b),
                    full_kv.shape[2],
                )
                return scaled_dot_product_attention(
                    q[:, :, a:b],
                    full_kv,
                    full_kv,
                    cache=local_cache,
                    scale=self.scale,
                    mask=m,
                    sinks=sinks,
                )

            out = _patch_span_rows(out, image_rows, _widened)
        grouped = _rope_kernels.inv_rope_group_transpose(
            out, self.rope, offset, self.o_groups, self.training
        )
        if grouped is None:
            out = self.rope(out, offset, inverse=True)
            out = out.reshape(B, self.o_groups, -1, L, self.head_dim)
            grouped = out.transpose(0, 1, 3, 2, 4).flatten(-2)
        out = self.wo_a(grouped)
        out = out.transpose(0, 2, 1, 3).flatten(-2)
        out = self.wo_b(out)

        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)

        return out


class SparseCompressedAttention(nn.Module):
    """DeepSeek V4 attention with sparse indexed pooled KV compression."""

    reads_paged_kv = True

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.compress_ratio = config.compress_ratios[layer_idx]
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.o_groups = config.o_groups
        self.o_lora_rank = config.o_lora_rank
        self.scale = self.head_dim**-0.5

        self.wq_a = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(
            config.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._qa_kv_fused = None
        self._qa_rows = 0
        self.wo_a = MultiLinear(
            self.n_heads * self.head_dim // config.o_groups,
            config.o_lora_rank,
            config.o_groups,
        )
        self.wo_b = nn.Linear(
            config.o_groups * config.o_lora_rank,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.attn_sink = mx.zeros((self.n_heads,), dtype=mx.float32)

        self.rope = DeepseekV4RoPE(
            config.qk_rope_head_dim,
            config.compress_rope_theta,
            rope_scaling_for(config),
            config.max_position_embeddings,
        )
        self.compressor = Compressor(config, self.compress_ratio, self.head_dim)
        self.indexer = Indexer(config, self.compress_ratio)

        self.sharding_group = None

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        image_rows=None,
    ) -> mx.array:
        B, L, _ = x.shape
        local_cache = cache[0] if cache is not None else None
        comp_cache = cache[1] if cache is not None else None
        idx_cache = cache[2] if cache is not None else None
        offset = local_cache.offset if local_cache is not None else 0
        offset = mx.array(offset) if isinstance(offset, mx.array) else offset

        if self._qa_kv_fused is not None:
            qa_out, kv_out = _pair_split(self._qa_kv_fused, self._qa_rows, x)
        else:
            qa_out, kv_out = self.wq_a(x), self.wkv(x)
        q_residual = self.q_norm(qa_out)
        q = self.wq_b(q_residual).reshape(B, L, self.n_heads, self.head_dim)
        q = mx.fast.rms_norm(q, None, self.config.rms_norm_eps)
        qf = _rope_kernels.transpose_rope_q(q, self.rope, offset, self.training)
        q = self.rope(q.transpose(0, 2, 1, 3), offset) if qf is None else qf

        kv = self.kv_norm(kv_out).reshape(B, 1, L, self.head_dim)
        kv = self.rope(kv, offset)
        kv = _kv_qat_roundtrip(
            kv, self.config.qk_rope_head_dim, training=self.training
        )
        if local_cache is not None:
            kv, _ = local_cache.update_and_fetch(kv, mx.zeros((B, 1, L, 0)))

        # Quantized pooled storage (--kv-bits): decode-width steps append
        # without a dense fetch and gather-dequantize only their top-k rows;
        # prefill widths still fetch the full pool (kernel path input).
        fetch = not (
            comp_cache is not None and comp_cache.is_quantized and L <= 4
        )
        pooled = self.compressor(x, comp_cache, offset, fetch=fetch)
        plen = pooled.shape[1] if fetch else comp_cache.size()
        pmask = (
            comp_cache.make_mask(L, offset)
            if comp_cache is not None
            else _cacheless_pool_mask(plen, L, offset, self.compress_ratio)
        )
        topk = self.indexer(x, q_residual, self.rope, idx_cache, offset)
        sinks = self.attn_sink.astype(q.dtype)

        kernels_ok = _kernels_allowed(image_rows)
        from_kernel = False
        # Local attention
        if plen == 0:
            out = None
            if (
                _dsa_probe("window")
                and isinstance(offset, int)
                and isinstance(kv, mx.array)
                and kernels_ok
            ):
                out = _kernel_window_attention(
                    self, q, kv, None, sinks, offset, 0
                )
                from_kernel = out is not None
            if out is None:
                out = scaled_dot_product_attention(
                    q,
                    kv,
                    kv,
                    cache=local_cache,
                    scale=self.scale,
                    mask=mask,
                    sinks=sinks,
                )
            if from_kernel and image_rows:
                out = _patch_span_rows(
                    out,
                    image_rows,
                    lambda a, b: scaled_dot_product_attention(
                        q[:, :, a:b],
                        kv,
                        kv,
                        cache=local_cache,
                        scale=self.scale,
                        mask=_mask_rows(mask, a, b),
                        sinks=sinks,
                    ),
                )

        # Compressed attention
        elif plen <= self.indexer.index_topk:
            if not fetch:
                pooled = comp_cache.pooled
            if hasattr(kv, "materialize"):
                kv = kv.materialize()
            out = None
            if _dsa_probe("window") and isinstance(offset, int) and kernels_ok:
                out = _kernel_window_attention(
                    self, q, kv, pooled, sinks, offset, self.compress_ratio
                )
                from_kernel = out is not None
            if out is None:
                full_kv = mx.concatenate([kv, pooled[:, None]], axis=2)
                mask = _extend_mask(mask, pmask, full_kv.shape[2])
                out = scaled_dot_product_attention(
                    q,
                    full_kv,
                    full_kv,
                    cache=local_cache,
                    scale=self.scale,
                    mask=mask,
                    sinks=sinks,
                )
            if from_kernel and image_rows:
                full_kv = mx.concatenate([kv, pooled[:, None]], axis=2)

                def _widened(a, b):
                    m = _extend_mask(
                        _mask_rows(mask, a, b),
                        _mask_rows(pmask, a, b),
                        full_kv.shape[2],
                    )
                    return scaled_dot_product_attention(
                        q[:, :, a:b],
                        full_kv,
                        full_kv,
                        cache=local_cache,
                        scale=self.scale,
                        mask=m,
                        sinks=sinks,
                    )

                out = _patch_span_rows(out, image_rows, _widened)

        # Sparse compressed attention
        else:
            if hasattr(kv, "materialize"):
                kv = kv.materialize()
            out = None
            if (
                fetch
                and _dsa_probe("sparse")
                and isinstance(offset, int)
                and kernels_ok
            ):
                out = self._kernel_sparse_attention(
                    q, kv, pooled, topk, sinks, offset
                )
                from_kernel = out is not None
            if from_kernel and image_rows:
                sparse_mask = None
                if pmask is not None:
                    sparse_mask = mx.take_along_axis(
                        pmask[None] if pmask.ndim == 2 else pmask,
                        topk,
                        axis=2,
                    )[:, None]

                def _widened_sparse(a, b):
                    return _sparse_pooled_attention(
                        q[:, :, a:b],
                        kv,
                        pooled,
                        topk[:, a:b],
                        _mask_rows(mask, a, b),
                        _mask_rows(sparse_mask, a, b),
                        self.scale,
                        sinks,
                    )

                out = _patch_span_rows(out, image_rows, _widened_sparse)
            if out is None:
                sparse_mask = None
                if pmask is not None:
                    sparse_mask = mx.take_along_axis(
                        pmask[None] if pmask.ndim == 2 else pmask,
                        topk,
                        axis=2,
                    )[:, None]
                if L <= 4 and (_COMPILE_SPARSE or not fetch):
                    # Offset stays out of the compiled call (a python-int
                    # arg would retrace every step); the gather runs eager
                    # so the core's trace never sees the growing pooled
                    # length. The window mask (verify widths) is an array
                    # argument -- one extra trace per L, not per step.
                    gathered = (
                        comp_cache.gather_pooled(topk)
                        if not fetch
                        else _sparse_topk_gather(pooled, topk, L, self.head_dim)
                    )
                    attn_fn = (
                        _sparse_gathered_attention_c
                        if _COMPILE_SPARSE
                        else _sparse_gathered_attention
                    )
                    out = attn_fn(
                        q, kv, gathered, mask, sparse_mask, self.scale, sinks
                    )
                else:
                    out = _sparse_pooled_attention(
                        q,
                        kv,
                        pooled,
                        topk,
                        mask,
                        sparse_mask,
                        self.scale,
                        sinks,
                    )

        grouped = _rope_kernels.inv_rope_group_transpose(
            out, self.rope, offset, self.o_groups, self.training
        )
        if grouped is None:
            out = self.rope(out, offset, inverse=True)
            out = out.reshape(B, self.o_groups, -1, L, self.head_dim)
            grouped = out.transpose(0, 1, 3, 2, 4).flatten(-2)
        out = self.wo_a(grouped)
        out = out.transpose(0, 2, 1, 3).flatten(-2)
        out = self.wo_b(out)

        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)

        return out

    def _kernel_sparse_attention(
        self,
        q: mx.array,
        kv: mx.array,
        pooled: mx.array,
        topk: mx.array,
        sinks: mx.array,
        offset: int,
    ) -> Optional[mx.array]:
        """Native window + gathered-pooled + sinks attention (mlx-kquant).

        One dispatch replaces _sparse_pooled_attention plus both masks: the
        kernel derives the local window from (localL, qL, local_window) and
        its causal pooled clamp matches the pool cache's visibility mask.
        The kernel has no backward, so a training step falls back.
        Returns [B, 64, qL, 512], or None to fall back."""
        if self.training:
            return None
        B, H, L, D = q.shape
        if H != 64 or D != 512 or kv.shape[1] != 1 or kv.shape[2] < L:
            return None
        # The kernel launches one threadgroup per (query position, batch),
        # so narrow qL underfills the GPU; decode measured slower than the
        # inline path. Prefill widths only until a KV-split decode variant.
        min_l = int(os.environ.get("GMLX_DSA_SPARSE_MIN_L", "64"))
        if L < min_l:
            return None
        try:
            import mlx_kquant as kq

            return kq.dsa_sparse_attention(
                q,
                kv,
                pooled,
                topk[:, None].astype(mx.uint32),
                sinks,
                self.scale,
                offset,
                self.compress_ratio,
                self.config.sliding_window,
            ).astype(q.dtype)
        except Exception as exc:  # noqa: BLE001 - permanent fallback
            _dsa_disable("sparse", exc)
            return None


def v4_attention_factory(config: ModelArgs, layer_idx: int) -> nn.Module:
    """Instantiate the appropriate attention module for a given layer."""
    ratio = config.compress_ratios[layer_idx]
    if ratio == 0:
        return LocalAttention(config, layer_idx)
    if ratio == 128:
        return CompressedAttention(config, layer_idx)
    return SparseCompressedAttention(config, layer_idx)


class DeepseekV4Block(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn = v4_attention_factory(config, layer_idx)
        self.ffn = DeepseekV4MoE(config, layer_idx)
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn_hc = HyperConnection(config)
        self.ffn_hc = HyperConnection(config)

    def __call__(
        self,
        h: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        input_ids: mx.array,
        carry: Optional[tuple] = None,
        carry_mode: bool = False,
        image_mask: Optional[mx.array] = None,
        image_rows=None,
    ):
        # span rows travel only on image chunks: attention classes swapped
        # in for text-only drafters (DSpark) keep the plain signature
        span = {"image_rows": image_rows} if image_rows else {}
        if self.attn_hc.m1_fused_ok(h):
            # attn front; a pending expand from the caller folds into it
            if carry is not None:
                h, front = self.attn_hc.fused_m1_expand(
                    carry, self.attn_norm.weight
                )
            else:
                front = self.attn_hc.fused_m1(h, self.attn_norm.weight)
            x, post, comb = front
            x = self.attn(x, mask=mask, cache=cache, **span)

            # ffn front always consumes the attn expand inline
            h, front = self.ffn_hc.fused_m1_expand(
                (x, h, post, comb), self.ffn_norm.weight
            )
            x, post, comb = front
            x = self.ffn(x, input_ids, image_mask)
            if carry_mode:
                return h, (x, h, post, comb)
            return hc_expand_m1(x, h, post, comb)

        if carry is not None:
            h = hc_expand_m1(*carry)
        residual = h
        x, post, comb = self.attn_hc(h)
        x = self.attn(self.attn_norm(x), mask=mask, cache=cache, **span)
        residual, x, post, comb = hc_expand_collapse(
            self.ffn_hc, x, residual, post, comb
        )
        x = self.ffn(self.ffn_norm(x), input_ids, image_mask)
        out = hc_expand(x, residual, post, comb)
        if carry_mode:
            return out, None
        return out


class DeepseekV4Model(PipelineMixin, nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DeepseekV4Block(config, idx) for idx in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hc_head = HyperHead(config)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        return_raw_hidden: bool = False,
        capture_layers: Optional[tuple] = None,
        input_embeddings: Optional[mx.array] = None,
        image_spans=None,
    ) -> mx.array:
        # ``input_embeddings`` (the VLM container's spliced image features)
        # replaces the token embedding only; ``inputs`` (the ids) are still
        # needed for hash routing. ``image_spans`` is the host-side list of
        # image-block offsets (see image_chunk_blocks); text chunks and
        # decode pass None and run the unchanged paths.
        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size

        if cache is None:
            cache = [None] * len(self.pipeline_layers)

        from gmlx.cache.kv_cache import CacheList

        first_cache = cache[0]
        mask_cache = (
            first_cache[0] if isinstance(first_cache, CacheList)
            else first_cache
        )

        image_mask = image_rows = blocks = None
        if image_spans:
            offset = mask_cache.offset if mask_cache is not None else 0
            if isinstance(offset, mx.array):
                if offset.size != 1:
                    raise ValueError(
                        "DeepSeek-V4 image chunks run single-row (B=1)")
                offset = int(offset.item())
            blocks = image_chunk_blocks(image_spans, offset, inputs.shape[1])
            if blocks:
                import numpy as np

                img = np.zeros((inputs.shape[1],), dtype=bool)
                for a, b, _lead in blocks:
                    img[a:b] = True
                image_mask = mx.broadcast_to(
                    mx.array(img)[None], (inputs.shape[0], inputs.shape[1]))
                # Image ids sit past the vocab: clamp before ANY gather
                # (embedding, hash routing); the image rows take the biased
                # top-k, not the hash, and the container supplies their
                # embeddings. An out-of-range gather reads garbage.
                inputs = mx.where(image_mask, mx.zeros_like(inputs), inputs)

        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        h = mx.broadcast_to(
            h[:, :, None, :],
            (h.shape[0], h.shape[1], self.args.hc_mult, h.shape[2]),
        )
        h = mx.contiguous(h)

        # gmlx: a decode step takes the mask its cache makes, as a solo
        # cache's step does: a batch of unpadded rows then gets none and
        # runs the unmasked window variant a request alone runs.
        mask = create_attention_mask(
            h[:, :, 0, :],
            mask_cache,
            window_size=self.args.sliding_window,
            return_array=h.shape[1] > 1 or bool(blocks),
        )
        if blocks:
            mask, _image_mask, image_rows = _image_chunk_masks(
                mask, blocks, inputs.shape[0], inputs.shape[1])

        if pipeline_rank < pipeline_size - 1:
            h = mx.distributed.recv_like(h, (pipeline_rank + 1))

        captures = []
        cap_set = capture_layers or ()
        carry = None
        for idx, (layer, layer_cache) in enumerate(
            zip(self.pipeline_layers, cache)
        ):
            h, carry = layer(
                h, mask, layer_cache, inputs, carry=carry, carry_mode=True,
                image_mask=image_mask, image_rows=image_rows,
            )
            if idx in cap_set:
                # DSpark capture: uniform mean over the hc streams of the
                # layer output (ds4's dspark_hc_mean_weights = 1/n_hc).
                if carry is not None:
                    h = hc_expand_m1(*carry)
                    carry = None
                captures.append(
                    h.astype(mx.float32).mean(axis=2).astype(h.dtype)
                )
        if carry is not None:
            h = hc_expand_m1(*carry)

        _materialize_cache_arrays(cache)

        if pipeline_rank != 0:
            h = mx.distributed.send(h, (pipeline_rank - 1) % pipeline_size)
            cache_item = cache[-1]
            if isinstance(cache_item, CacheList):
                cache_item = cache_item[0]
            if cache_item is not None:
                from gmlx.cache.kv_append import depends_keys

                depends_keys(cache_item, [h])

        if pipeline_size > 1:
            h = mx.distributed.all_gather(h)[: h.shape[0]]

        # MTP seam (omlx mlx_lm_mtp parity): the drafter head fuses on the raw
        # pre-hc_head 4D hidden (B, L, hc_mult, hidden), so the verify path
        # needs it alongside the collapsed+normed output.
        if return_raw_hidden and capture_layers is not None:
            return self.norm(self.hc_head(h)), h, captures
        if return_raw_hidden:
            return self.norm(self.hc_head(h)), h
        return self.norm(self.hc_head(h))


class Model(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.model_type = config.model_type
        self.model = DeepseekV4Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
        image_spans=None,
    ):
        return self.lm_head(
            self.model(
                inputs, cache, input_embeddings=input_embeddings,
                image_spans=image_spans,
            )
        )

    @property
    def layers(self):
        return self.model.pipeline_layers

    @property
    def cast_predicate(self):
        def predicate(k):
            return not (
                "attn_sink" in k
                or "e_score_correction_bias" in k
                or ".attn_hc." in k
                or ".ffn_hc." in k
                or ".hc_head." in k
            )

        return predicate

    def make_cache(self):
        from gmlx.cache.kv_cache import CacheList, RotatingKVCache

        caches = []
        for layer in self.layers:
            ratio = layer.attn.compress_ratio
            if ratio == 0:
                caches.append(
                    RotatingKVCache(max_size=self.args.sliding_window))
            elif isinstance(layer.attn, SparseCompressedAttention):
                # local + compressor pool + indexer pool. The indexer pool
                # opts out of --kv-bits packing: the score kernel reads it
                # in full every step (see DS4PoolingCache.quantizable).
                idx_pool = DS4PoolingCache(ratio)
                idx_pool.quantizable = False
                caches.append(
                    CacheList(
                        RotatingKVCache(max_size=self.args.sliding_window),
                        DS4PoolingCache(ratio),
                        idx_pool,
                    )
                )
            else:
                # local + compressor pool
                caches.append(
                    CacheList(
                        RotatingKVCache(max_size=self.args.sliding_window),
                        DS4PoolingCache(ratio),
                    )
                )
        return caches

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        n_layers = self.args.num_hidden_layers

        new_weights = {}
        for k, v in weights.items():
            if k.startswith("mtp."):
                continue
            parts = k.split(".")
            if len(parts) >= 2 and parts[0] == "layers":
                try:
                    if int(parts[1]) >= n_layers:
                        continue
                except ValueError:
                    pass
            new_weights[k] = v
        weights = new_weights

        new_weights = {}
        for k, v in weights.items():
            if "tid2eid" in k:
                new_weights[k] = v.astype(mx.int32)

            if not k.endswith(".scale"):
                if k not in new_weights:
                    new_weights[k] = v
                continue

            wk = k[: -len(".scale")] + ".weight"
            weight = weights.get(wk)
            if weight is None:
                new_weights[k] = v
                continue
            if (
                ".ffn.experts." in wk
                and ".shared_experts." not in wk
                and weight.dtype in (mx.int8, mx.uint8)
                and v.shape[-1] * 16 == weight.shape[-1]
            ):
                new_weights[k + "s"] = v
                new_weights[wk] = weight.view(mx.uint32)
            elif weight.dtype == mx.uint8:
                new_weights[k + "s"] = mx.repeat(mx.repeat(v, 4, -1), 128, 0)
                new_weights[wk] = weight.view(mx.uint32)
            else:
                new_weights[k] = v
        weights = new_weights

        top_remap = {
            "embed.weight": "model.embed_tokens.weight",
            "norm.weight": "model.norm.weight",
            "head.weight": "lm_head.weight",
            "hc_head_fn": "model.hc_head.fn",
            "hc_head_base": "model.hc_head.base",
            "hc_head_scale": "model.hc_head.scale",
        }
        for old, new in top_remap.items():
            if old in weights:
                weights[new] = weights.pop(old)

        remapped = {}
        w_remap = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
        for k, v in weights.items():
            nk = "model." + k if k.startswith("layers.") else k
            nk = nk.replace(".ffn.gate.bias", ".ffn.gate.e_score_correction_bias")
            for sub in ("attn", "ffn"):
                for param in ("fn", "base", "scale"):
                    nk = nk.replace(f".hc_{sub}_{param}", f".{sub}_hc.{param}")
            for old, new in w_remap.items():
                nk = nk.replace(f".shared_experts.{old}.", f".shared_experts.{new}.")
            remapped[nk] = v
        weights = remapped

        for layer_idx in range(n_layers):
            prefix = f"model.layers.{layer_idx}.ffn.experts"
            for src, dst in (
                ("w1", "gate_proj"),
                ("w2", "down_proj"),
                ("w3", "up_proj"),
            ):
                for suffix in ("weight", "scales"):
                    key0 = f"{prefix}.0.{src}.{suffix}"
                    if key0 in weights:
                        stacked = [
                            weights.pop(f"{prefix}.{e}.{src}.{suffix}")
                            for e in range(self.args.n_routed_experts)
                        ]
                        weights[
                            f"model.layers.{layer_idx}.ffn.switch_mlp.{dst}.{suffix}"
                        ] = mx.stack(stacked)

        for key, value in list(weights.items()):
            if (
                ".ffn.switch_mlp." not in key
                or not key.endswith((".scales", ".biases"))
                or value.dtype != mx.bfloat16
            ):
                continue
            stem = key.rsplit(".", 1)[0]
            if (
                stem + ".weight" in weights
                and stem + ".scales" in weights
                and stem + ".biases" in weights
                and weights[stem + ".weight"].dtype == mx.uint32
            ):
                weights[key] = value.astype(mx.float16)

        # Reshape wo_a from nn.Linear (2D) to MultiLinear (3D) for all layers
        for layer_idx in range(n_layers):
            prefix = f"model.layers.{layer_idx}.attn.wo_a"
            for key in (f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"):
                if key in weights and weights[key].ndim == 2:
                    weights[key] = weights[key].reshape(
                        self.args.o_groups, self.args.o_lora_rank, -1
                    )

        return weights

    def shard(self, group: Optional[mx.distributed.Group] = None):
        group = group or mx.distributed.init()
        N = group.size()
        rank = group.rank()
        for layer in self.model.layers:
            layer.attn.sharding_group = group
            layer.attn.wq_b = shard_linear(
                layer.attn.wq_b,
                "all-to-sharded",
                segments=self.args.o_groups,
                group=group,
            )
            shard_inplace(layer.attn.wo_a, "sharded-to-all", group=group)
            layer.attn.attn_sink = mx.split(layer.attn.attn_sink, N)[rank]
            layer.attn.n_heads //= N

            layer.ffn.sharding_group = group
            shard_inplace(
                layer.ffn.shared_experts.gate_proj, "all-to-sharded", group=group
            )
            shard_inplace(
                layer.ffn.shared_experts.down_proj, "sharded-to-all", group=group
            )
            shard_inplace(
                layer.ffn.shared_experts.up_proj, "all-to-sharded", group=group
            )
            shard_inplace(layer.ffn.switch_mlp.gate_proj, "all-to-sharded", group=group)
            shard_inplace(layer.ffn.switch_mlp.down_proj, "sharded-to-all", group=group)
            shard_inplace(layer.ffn.switch_mlp.up_proj, "all-to-sharded", group=group)
