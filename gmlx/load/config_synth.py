"""Synthesize an HF-equivalent config dict from GGUF metadata.

`synthesize_config(meta, tensor_shapes)` returns a dict ready to feed into
mlx_lm's `_get_classes(config)` + `ModelArgs.from_dict(config)` - i.e. the same
shape that `load_config()` produces from a real `config.json`. Caller's only job
is to map the GGUF arch string ("gemma4", "qwen35", ...) to mlx_lm's
`model_type` ("gemma4_text", "qwen3_5", ...); that mapping lives here.

Inputs come from `mlx_kquant.load_gguf` (the C++ GGUF loader):
  - `meta`: decoded GGUF KV metadata, `key -> int | float | bool | str | list`.
  - `tensor_shapes`: `tensor name -> logical shape list` in GGUF native
    (innermost-first) order - the same order gguf-py's ReaderTensor.shape uses.

Supported arches (have per-arch field synthesis):
  - gemma4  -> gemma4_text
  - qwen3   -> qwen3
  - qwen35  -> qwen3_5
  - qwen35moe -> qwen3_5_moe   (paired with `_UNWRAP_TO_TEXT` in the caller)
  - mistral3 -> ministral3
  - nemotron_h_moe -> nemotron_h
  - llama   -> llama           (Llama-2/3, Mistral-7B-as-llama, Vicuna, ...)

Other archs raise NotImplementedError; the universal fields alone are
generally not enough.

This module is intentionally numpy/mlx-free: it operates on plain Python
dicts. Mirror of the design constraints in `remap.py`.
"""

from __future__ import annotations

import functools
import math
from typing import Any

from . import loadlog

# The dual-mode GGUF KV readers (decoded KV dict or gguf-py GGUFReader) live
# in gguf_meta; aliased to keep the per-arch synthesizers' call sites short.
from .gguf_meta import (
    array_len as _array_len,
    as_kv_dict,
    is_reader as _is_reader,
    read_bool as _read_bool,
    read_bool_array as _read_bool_array,
    read_float as _read_float,
    read_float_array as _read_float_array,
    read_int as _read_int,
    read_int_array as _read_int_array,
    read_string as _read_string,
    read_str_array as _read_str_array,
    scalar as _scalar,
)


GGUF_ARCH_TO_MODEL_TYPE = {
    "gemma4": "gemma4_text",
    # gemma-3n (E2B/E4B) text tower; the loader builds gemma3n.LanguageModel
    # directly from a nested `text_config`, so model_type is the bare arch.
    "gemma3n": "gemma3n",
    "gemma3": "gemma3_text",
    # EmbeddingGemma: gemma3 backbone run as a bidirectional encoder; built into
    # gmlx's own encoder (gmlx.models.embedders) by build_model's
    # gemma_embedding branch.
    "gemma-embedding": "gemma_embedding",
    # EmbeddingGemma 2: a Gemma 4-style bidirectional encoder with per-layer
    # inputs; gmlx's own encoder (gmlx.models.embedders.gemma_embedding2).
    "gemma-embedding2": "gemma_embedding2",
    "qwen35": "qwen3_5",
    "qwen35moe": "qwen3_5_moe",
    # Qwen3.8-Flash-Next: the qwen35 hybrid + hyper-connections + QSA sparse
    # attention + PLE n-gram embeddings; vendored gmlx.models.qwen4_exp.model.
    "qwen4exp": "qwen4_exp",
    # SenseNova Loop: the qwen35 hybrid with a layer loop and two-stream
    # mHC. Model class owned by gmlx.
    "sensenova_loop": "sensenova_loop",
    "qwen3": "qwen3",
    # Qwen3-VL dense text tower (run on Qwen3-VL-8B). The tensor layout is
    # Qwen3 dense, and the rotary position has three axes. A text-only prompt
    # puts the same position on every axis, which is the one-axis rope of the
    # qwen3 class at the file's base, so it loads as qwen3. The vision tower
    # (a separate mmproj) rides the VLM path as qwen3_vl.
    "qwen3vl": "qwen3",
    "qwen3moe": "qwen3_moe",
    # Qwen3-VL / Qwen3-Omni text tower. Structurally a Qwen3-MoE (identical
    # tensor layout: qk-norm + stacked routed experts, no shared expert) plus
    # M-RoPE position sections. Text-only generation degenerates M-RoPE to plain
    # 1-D RoPE, so it loads as qwen3_moe; the vision/audio towers (a separate
    # mmproj) ride the VLM path.
    "qwen3vlmoe": "qwen3_moe",
    "qwen2": "qwen2",
    "qwen2moe": "qwen2_moe",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "phi3": "phi3",
    "glm4": "glm4",
    "llama": "llama",
    # SmolLM3 (HF): Llama backbone with NoPE on every 4th layer.
    "smollm3": "smollm3",
    # IBM Granite 3.x/4.x dense: Llama backbone + runtime scalar multipliers.
    "granite": "granite",
    # IBM Granite Switch 4.1: Granite dense with fused QKV and stacked
    # activated-LoRA adapters that control tokens switch on per token.
    # Model class owned by gmlx (no mlx-lm class).
    "graniteswitch": "granite_switch",
    # llama.cpp 'mistral3' arch covers both Mistral-Small-3.1 and Ministral-3.
    # In mlx_lm both deserialize as model_type='ministral3' (LlamaModel with
    # yarn rope + llama-4-style attention temperature scaling).
    "mistral3": "ministral3",
    "nemotron_h_moe": "nemotron_h",
    # llama.cpp's 'deepseek2' arch covers DeepSeek-V2/V3/R1 and the GLM-4.x MLA
    # conversions (e.g. GLM-4.7-Flash). We target the V3-style variant.
    "deepseek2": "deepseek_v3",
    # GLM-5.2 (llama.cpp 'glm-dsa'): DeepSeek-V3.2 - MLA + fine-grained MoE + a DSA
    # "lightning indexer" + an MTP/nextn layer. mlx-lm's glm_moe_dsa subclasses
    # deepseek_v32 (which adds the Indexer to the deepseek_v3 backbone).
    "glm-dsa": "glm_moe_dsa",
    # GLM-5.3-Flash (llama.cpp 'glm5-next'): hybrid 3:1 KDA linear
    # attention / NoPE MLA with a pooled (kpool-4) lightning indexer,
    # sigmoid MoE with clamped SwiGLU, 4-stream sinkhorn hyper-connections,
    # and an in-GGUF MTP/nextn layer. Vendored gmlx.models.glm5_next.
    # 'glm5next' is the name from llama.cpp PR 27754, closed unmerged, which
    # the first GGUF uploads carry; the two differ only in the name.
    "glm5-next": "glm5_next",
    "glm5next": "glm5_next",
    # HY4-preview (llama.cpp arch 'hyv4'): absorbed MLA with per-head sinks
    # and a sigmoid output gate, a per-token DSA lightning indexer on 21 of
    # 78 layers, sigmoid MoE with clamped routed experts, and 4-stream
    # independent hyper-connections. Vendored gmlx.models.hy_v4.
    "hyv4": "hy_v4",
    # Hy4 (llama.cpp 'hy_v4', the name the HY4 PR merged under).
    "hy_v4": "hy_v4",
    # Hy4-flash (llama.cpp arch 'hy_v4_flash'): the HY4 skeleton as a hybrid
    # sparse / sliding-window stack with a pooled indexer, latent-width
    # routed experts and engram. Owned gmlx.models.hy_v4_flash.
    "hy_v4_flash": "hy_v4_flash",
    # DeepSeek V4 Flash (dwarfstar/antirez GGUF; not a llama.cpp arch): single
    # shared KV latent + grouped low-rank output proj, per-layer local/
    # compressed/sparse-indexed attention (compress_ratios), hyper-connections,
    # sqrt-softplus MoE with leading hash-routed layers, QAT simulation
    # round-trips. Model class vendored from mlx-lm PR #1192; the MTP layer
    # ships in a separate companion GGUF (arch deepseek4_mtp_support).
    "deepseek4": "deepseek_v4",
    # DeepSeek-V4.1-Flash (the llama.cpp convert patch in arch_table): the V4
    # skeleton plus engram n-gram memory layers, a hyper-connection collapse
    # lagged by one sublayer, and compressed-KV / index streams shared from a
    # few source layers. Model class vendored in gmlx.models.deepseek_v41.
    "deepseek41": "deepseek_v41",
    # GLM-4.5 / 4.6 (incl. GLM-4.5-Air): MHA + deepseek-V3-style fine-grained MoE.
    "glm4moe": "glm4_moe",
    # OpenAI gpt-oss (20B / 120B): MoE with attention sinks, sliding/full
    # alternating attention, YaRN rope, and MXFP4 experts.
    "gpt-oss": "gpt_oss",
    # ByteDance Seed-OSS 36B: plain Llama-shaped dense, explicit head_dim.
    "seed_oss": "seed_oss",
    # Baidu ERNIE-4.5-MoE (21B-A3B): fine-grained MoE + shared expert behind
    # leading dense layers; softmax or sigmoid (aux-free) gating.
    "ernie4_5-moe": "ernie4_5_moe",
    # MiniMax-M2 (230B-A10B): every-layer fine-grained sigmoid-gated MoE (no
    # dense layers, no shared expert), full attention + full-width qk-norm,
    # partial rotary.
    "minimax-m2": "minimax",
    # MiniMax-M3 (428B-A23B): M2's GQA base plus gemma +1 norms (unbaked on
    # load), per-head qk-norm, DeepSeek-V3-style MoE (leading dense layers,
    # shared expert, sigmoid + correction bias, routed scaling) and SwiGLU-OAI.
    # MSA sparse attention runs as dense (GGUFs ship no indexer tensors; same
    # fallback as llama.cpp). Model class vendored from mlx-lm PR #1401.
    "minimax-m3": "minimax_m3",
    # Tencent Hunyuan-A13B: softmax-gated fine-grained MoE + per-layer shared
    # expert, per-head qk-norm, NTK-alpha rope.
    "hunyuan-moe": "hunyuan",
    # Tencent Hy3 (299B-A21B): sigmoid-gated fine-grained MoE + selection-only
    # expert bias + ungated shared expert behind one leading dense layer,
    # per-head qk-norm, plain rope. Native MTP/NextN block past the trunk.
    # Model class vendored from mlx-lm PR #1485.
    "hy_v3": "hy_v3",
    # Meta Muse Glimmer 30B: dense sandwich-norm decoder with an attention output
    # gate, per-head qk-norm absorbing qk_scale_factor, and RoPE on the
    # sliding-window layers only (full-attention layers are NoPE). Logit scale +
    # tanh softcap on the head. Model class vendored (no mlx-lm class; afmoe is
    # the nearest relative). Pairs with the Muse Glimmer mmproj (--mmproj) and
    # the DFlash drafter (--draft-gguf).
    "muse-glimmer": "muse_glimmer",
    # Meta Muse Spark Open 816B-A42B: Muse Glimmer's attention (output gate,
    # per-head qk-norm, RoPE on the sliding layers only) with norm-preserving
    # residuals and a latent sigmoid MoE on every layer. Model class owned by
    # gmlx (no mlx-lm class).
    "muse-spark": "muse_spark",
    # IFM K2 Horizon: GQA with NeoX rope and group RMSNorm, an optional
    # softplus output gate, and on MoVA models a sigmoid MoE with a shared
    # expert plus routed value experts in the attention. Model class owned
    # by gmlx (the mlx-vlm class has none of the group norm, gate or MoVA).
    "k2-horizon": "k2_horizon",
    # Reflection Beam-1.0 (501B-A23B): GQA with per-head QK-norm, a per-head
    # biased sigmoid output gate, NeoX RoPE on the sliding-window layers and
    # NoPE with a power-law query scale on the full ones, sandwich norms,
    # depth-scaled residuals, and a sigmoid MoE with grouped selection after
    # three dense layers. Model class owned by gmlx (no mlx-lm class).
    "beam": "beam",
    # RecursiveSI Flint: GQA with per-head QK-norm and attention sinks on
    # every layer, NeoX RoPE on the sliding-window layers and NoPE on the
    # full ones, and a sigmoid MoE with an ungated shared expert after two
    # dense layers. Model class owned by gmlx (no mlx-lm class).
    "flint": "flint",
    # Liquid AI LFM3: gated short convolutions with sliding-window and full
    # attention layers, per-head QK-norm, a per-head sigmoid output gate,
    # sandwich norms and a tied head. Model class owned by gmlx.
    "lfm3": "lfm3",
    # Ricursive Ripple: dense GQA with per-head QK-norm, sandwich norms, a
    # sigmoid output gate, a value residual from the scaled embeddings,
    # NeoX RoPE on the sliding-window layers and NoPE on the full ones, and
    # a clamped SwiGLU. Model class owned by gmlx (no mlx-lm class).
    "ricursive": "ricursive",
    # Thinking Machines Inkling 2: a looped MoE (a core of layers runs
    # several passes with shared weights) with relative-position bias
    # attention and sinks, short convolutions on K, V and both residual
    # branches, block attention residuals, and situ experts. Two GGUF
    # layouts: unsloth's looped one ('inkling2') and llama.cpp mainline
    # ('inkling2_loop'). Model class owned by gmlx.
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2",
    # Moonshot Kimi-K3 (2.8T-A50B): hybrid KDA (linear, per-channel decay) +
    # nope-only MLA layers from the per-layer head_count_kv schedule, latent
    # 896-expert sigmoid MoE behind down/up projections, situ activation,
    # cross-layer attention residuals, MLA output gate. No rope anywhere, no
    # MTP. Model class vendored (llama.cpp PR 26185; no mlx-lm class).
    "kimi-k3": "kimi_k3",
    # IBM Granite 4.x hybrid (H-Micro/H-Tiny/H-Small): alternating Mamba2 +
    # attention layers, softmax MoE + fused-input shared MLP, granite multipliers.
    "granitehybrid": "granitemoehybrid",
    # TII Falcon-H1: parallel attention + Mamba2 in every layer, dense MLP,
    # muP multipliers folded into the weights at convert (synth pins neutral).
    "falcon-h1": "falcon_h1",
    # Qwen3-Next 80B-A3B: gated-DeltaNet linear attention (3 of 4 layers) +
    # gated full attention, every-layer 512-expert MoE + shared expert.
    # Legacy fused-ssm_in GGUFs only (split attn_qkv layout rejected loudly).
    "qwen3next": "qwen3_next",
    # DiffusionGemma (26B-A4B): an encoder-decoder block-diffusion model on the
    # Gemma-4 MoE stack. Non-autoregressive - the decoder denoises a fixed-length
    # canvas over reverse-diffusion steps. The model class lives in mlx-vlm
    # (diffusion_gemma); the text config nests under `text_config`.
    "diffusion-gemma": "diffusion_gemma",
    # Mistral NemoChonk (95B-A7B): hybrid Gated DeltaProduct (3 Householder
    # steps) + NoPE MQA with DSA Lightning indexer, 3-stream hyper-connections,
    # shortcut latent MoE with clamped relu^2, and an in-file NextN/MTP layer.
    "nemochonk": "nemochonk",
}

# Arches that synthesize_config() actually produces complete configs for.
# Derived from the `_SYNTH` dispatch table at the bottom of this module, so an
# arch can never be "supported" without a synthesizer (or vice versa). Other
# archs in the table above are accepted as model_type targets but the
# synthesizer raises NotImplementedError - they need a per-arch extension.
def _supported() -> frozenset:
    return frozenset(_SYNTH)


# Arches with a complete synthesizer + mlx-lm model + remap that the load gate
# deliberately refuses, because no correctly-converted GGUF is known to exist.
# They stay fully wired (in the `_SYNTH` dispatch and remap) so they re-enable
# the instant a fixed file appears; the value is the reason the gate reports.
# `supported_arches()` subtracts them, so coverage and the no-override load
# path never count them as usable.
DISABLED_ARCHES: dict[str, str] = {}


def supported_arches() -> frozenset:
    """GGUF arch strings the loader builds a model for with no ``hf_source``
    override - those with a synthesizer that aren't gate-disabled.

    Single source of truth for "loadable today"; coverage and the gate derive
    from this rather than hand-keeping a parallel flag. ``DISABLED_ARCHES`` are
    subtracted: they have a synthesizer but no known-good GGUF, so they aren't
    loadable even though the code is present.
    """
    return _supported() - DISABLED_ARCHES.keys()


# Tensor-inventory probes (for fields not in KV metadata)

def _tensor_shapes(reader) -> dict[str, list[int]]:
    """Map tensor name -> integer shape list (GGUF native order). Used only for
    the legacy gguf-py-reader path; the dict path passes tensor_shapes in."""
    return {t.name: [int(x) for x in t.shape] for t in reader.tensors}


def _has_tensor(shapes: dict[str, list[int]], name: str) -> bool:
    return name in shapes


# Public entry point

def _zero_count_guard(fn):
    """A corrupt GGUF declaring a zero head/expert/layer count reaches a
    division somewhere in per-arch synthesis; surface a named refusal
    instead of a ZeroDivisionError traceback."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ZeroDivisionError as e:
            raise ValueError(
                "GGUF metadata declares a zero head/expert/dim count - "
                "corrupt or hand-edited file?") from e
    return wrapped


@_zero_count_guard
def synthesize_config(meta, tensor_shapes=None, *,
                      rope_override=None, report: bool = True) -> dict[str, Any]:
    """Build a config dict from GGUF metadata.

    Args:
        meta: either a decoded GGUF KV metadata dict (from
            mlx_kquant.load_gguf) or a gguf-py GGUFReader (legacy callers).
        tensor_shapes: tensor name -> logical shape list (GGUF native order).
            Optional when `meta` is a reader - derived from `meta.tensors`.

    Returns a dict shaped like a HuggingFace `config.json` for the relevant
    text-model class, ready to feed into mlx_lm's `_get_classes(config)` +
    `ModelArgs.from_dict(config)`.

    ``rope_override`` (a ``RopeOverride``) defaults to the options of the
    load in progress. The resolved rope scaling rides in the config
    (``rope_scaling.from_config``) when it changes the rope.

    ``report`` prints the ``[config] synthesized`` line: a load's own
    synthesis, not the header-only pricing before it.
    """
    if tensor_shapes is None:
        if not _is_reader(meta):
            raise ValueError(
                "tensor_shapes is required when meta is a decoded dict")
        tensor_shapes = _tensor_shapes(meta)

    arch = _read_string(meta, "general.architecture")
    if arch is None:
        raise ValueError("GGUF missing 'general.architecture' KV field")

    model_type = GGUF_ARCH_TO_MODEL_TYPE.get(arch)
    if model_type is None:
        raise ValueError(
            f"unsupported GGUF arch {arch!r}; extend GGUF_ARCH_TO_MODEL_TYPE")

    synth = _SYNTH.get(arch)
    if synth is None:
        raise NotImplementedError(
            f"config synthesis for arch {arch!r} not implemented "
            f"(GGUF_ARCH_TO_MODEL_TYPE has it, but no per-arch extension exists)")

    shapes = tensor_shapes
    config: dict[str, Any] = {"model_type": model_type}

    dialect = _DIALECTS.get(arch)
    if dialect is not None:
        meta = dialect(meta, shapes)

    _add_universal_fields(meta, shapes, config, arch)
    synth(meta, shapes, config)
    _add_rope_scaling(meta, config, arch, rope_override)

    if report:
        _print_summary(config, arch)
    return config


def _add_rope_scaling(meta, config: dict, arch: str, override) -> None:
    from . import rope_scaling as rs

    ov = override if override is not None else rs.active_override()
    rs.require_wired(arch, ov)
    trained = config.get("max_position_embeddings")
    if trained is None and isinstance(config.get("text_config"), dict):
        trained = config["text_config"].get("max_position_embeddings")
    scaling = rs.resolve(meta, arch, ov, n_ctx_train=trained)
    target = config.get("text_config") if (
        "max_position_embeddings" not in config
        and isinstance(config.get("text_config"), dict)) else config
    rs.to_config(target, scaling)
    if target is not config and scaling.active:
        config[rs.CONFIG_KEY] = target[rs.CONFIG_KEY]


# Universal field extraction

def _require(value, *, arch: str, gguf_field: str):
    if value is None:
        raise ValueError(
            f"config synth: missing GGUF field {gguf_field!r} for arch {arch!r}")
    return value


def _read_swiglu_clamp(meta, arch: str, *, block_count: int | None = None,
                       extra_keys: tuple[str, ...] = ()) -> float | None:
    """One global SwiGLU clamp limit from the per-layer GGUF arrays.

    ``swiglu_clamp_exp`` is written per layer (sized for every block, MTP
    and dense layers included), but every known conversion is uniform and
    the model classes take one scalar. ``extra_keys`` names the sibling
    arrays an arch also clamps, e.g. ``swiglu_clamp_shexp`` for the shared
    expert. ``block_count`` limits the read to the trunk. Returns None when
    no array is present; raises when the values disagree, because a
    non-uniform array would silently mis-clamp every layer but the first.
    """
    keys = ("swiglu_clamp_exp", *extra_keys)
    clamps: list[float] = []
    for key in keys:
        arr = _read_float_array(meta, f"{arch}.{key}")
        if arr:
            clamps.extend(arr[:block_count] if block_count else arr)
    if not clamps:
        return None
    uniq = set(clamps)
    if len(uniq) != 1:
        raise ValueError(
            f"{arch} synth: non-uniform {'/'.join(keys)} {sorted(uniq)} - "
            f"the {arch} model class supports one global limit.")
    return float(clamps[0])


def _first_or_scalar(meta, key: str) -> int | None:
    """Read a field that may be a scalar or a per-layer array; return the
    first element (which should be uniform across layers for the targets
    we support - verified for gemma-4 dense `feed_forward_length` and
    `head_count_kv`)."""
    s = _scalar(meta, key)
    return None if s is None else int(s)


def _add_universal_fields(meta, shapes, config: dict, arch: str) -> None:
    config["hidden_size"] = _require(
        _read_int(meta, f"{arch}.embedding_length"),
        arch=arch, gguf_field=f"{arch}.embedding_length")
    block_count = _require(
        _read_int(meta, f"{arch}.block_count"),
        arch=arch, gguf_field=f"{arch}.block_count")
    nextn_layers = _read_int(meta, f"{arch}.nextn_predict_layers") or 0
    config["num_hidden_layers"] = block_count - nextn_layers
    # Expose the native MTP (multi-token-prediction) head depth for the
    # speculative-decoding drafter build. Only set when present so the text
    # config stays unchanged for non-MTP GGUFs; the text model class ignores it.
    if nextn_layers > 0:
        config["mtp_num_hidden_layers"] = nextn_layers
    config["num_attention_heads"] = _require(
        _read_int(meta, f"{arch}.attention.head_count"),
        arch=arch, gguf_field=f"{arch}.attention.head_count")
    # head_count_kv is per-layer on some MoE configs; first element is uniform.
    config["num_key_value_heads"] = _require(
        _first_or_scalar(meta, f"{arch}.attention.head_count_kv"),
        arch=arch, gguf_field=f"{arch}.attention.head_count_kv")

    # feed_forward_length: scalar on most arches, per-layer array on gemma-4.
    intermediate = _first_or_scalar(meta, f"{arch}.feed_forward_length")
    if intermediate is not None:
        config["intermediate_size"] = intermediate

    ctx = _read_int(meta, f"{arch}.context_length")
    if ctx is not None:
        config["max_position_embeddings"] = ctx

    eps = _read_float(meta, f"{arch}.attention.layer_norm_rms_epsilon")
    if eps is not None:
        config["rms_norm_eps"] = eps

    # Default head_dim from key_length; arch-specific code may override
    # (gemma-4 uses different full-attn vs sliding head_dims).
    key_length = _read_int(meta, f"{arch}.attention.key_length")
    if key_length is not None:
        config["head_dim"] = key_length

    # Default rope_theta; arch-specific code may build a richer
    # `rope_parameters` dict on top.
    freq_base = _read_float(meta, f"{arch}.rope.freq_base")
    if freq_base is not None:
        config["rope_theta"] = freq_base

    # tied embeddings: present when the GGUF has no separate output.weight.
    config["tie_word_embeddings"] = not _has_tensor(shapes, "output.weight")

    # vocab size: the token count. A header scan seeks past the token
    # array, so the header-only synth takes the token_embd rows, which
    # equal the token count.
    vocab_size = _array_len(meta, "tokenizer.ggml.tokens")
    if vocab_size is None:
        embd = shapes.get("token_embd.weight")
        if embd is not None and len(embd) == 2:
            vocab_size = int(embd[1])
    if vocab_size is not None:
        config["vocab_size"] = vocab_size


# gemma4

# The text synth sets no use_bidirectional_attention. A Gemma-4 VLM load sets
# it from the mmproj's projector type and the text width (gmlx.load.vlm).
# DiffusionGemma shares this synth and loads a TextConfig whose default is
# "vision".


def _synth_gemma4(meta, shapes, config: dict, arch: str = "gemma4") -> None:
    # `arch` is the GGUF metadata-key prefix. It is "gemma4" for a plain Gemma-4
    # checkpoint, but DiffusionGemma reuses this same Gemma-4 MoE backbone synth
    # under its own "diffusion-gemma" metadata prefix.

    # Asymmetric K/V head dims (full vs SWA).
    full_kdim = _require(
        _read_int(meta, f"{arch}.attention.key_length"),
        arch=arch, gguf_field=f"{arch}.attention.key_length")
    swa_kdim = _read_int(meta, f"{arch}.attention.key_length_swa")
    config["global_head_dim"] = full_kdim
    if swa_kdim is not None:
        # mlx_lm gemma4_text uses `head_dim` as the sliding-attention dim
        # and `global_head_dim` for full-attention layers.
        config["head_dim"] = swa_kdim

    config["num_kv_shared_layers"] = _require(
        _read_int(meta, f"{arch}.attention.shared_kv_layers"),
        arch=arch, gguf_field=f"{arch}.attention.shared_kv_layers")

    sliding = _read_int(meta, f"{arch}.attention.sliding_window")
    if sliding is not None:
        config["sliding_window"] = sliding

    softcap = _read_float(meta, f"{arch}.final_logit_softcapping")
    if softcap is not None:
        config["final_logit_softcapping"] = softcap

    hspl = _read_int(meta, f"{arch}.embedding_length_per_layer_input")
    if hspl is not None:
        config["hidden_size_per_layer_input"] = hspl

    # layer_types from the per-layer bool array.
    pattern = _read_bool_array(meta, f"{arch}.attention.sliding_window_pattern")
    if pattern is not None:
        config["layer_types"] = [
            "sliding_attention" if v else "full_attention" for v in pattern]

    # K-eq-V detection: 26B/31B-class models drop the V projection on
    # full-attention layers and reuse K as V (mlx_lm gemma4_text.Attention
    # gates this on `attention_k_eq_v`). Detect by tensor inventory: if any
    # full-attention layer lacks `attn_v.weight`, the model is K-eq-V and
    # the surviving `attn_k.weight` carries n_global_kv_heads x head_dim.
    if pattern is not None:
        full_indices = [i for i, v in enumerate(pattern) if not v]
        if full_indices:
            i = full_indices[0]
            has_v = _has_tensor(shapes, f"blk.{i}.attn_v.weight")
            if not has_v:
                config["attention_k_eq_v"] = True
                k_shape = shapes.get(f"blk.{i}.attn_k.weight")
                if k_shape is None:
                    raise ValueError(
                        f"gemma4 synth: full-attn layer {i} missing both "
                        f"attn_v and attn_k tensors")
                if k_shape[1] % full_kdim != 0:
                    raise ValueError(
                        f"gemma4 synth: full-attn k_proj cols {k_shape[1]} "
                        f"not divisible by global_head_dim {full_kdim}")
                config["num_global_key_value_heads"] = k_shape[1] // full_kdim

    # rope_parameters: full-attn + sliding-attn sub-dicts.
    full_freq = _read_float(meta, f"{arch}.rope.freq_base")
    swa_freq = _read_float(meta, f"{arch}.rope.freq_base_swa")
    if full_freq is not None or swa_freq is not None:
        rp: dict[str, Any] = {}
        if full_freq is not None:
            rp["full_attention"] = {
                "partial_rotary_factor": 0.25,
                "rope_theta": full_freq,
                "rope_type": "proportional",
            }
        if swa_freq is not None:
            rp["sliding_attention"] = {
                "partial_rotary_factor": 1.0,
                "rope_theta": swa_freq,
                "rope_type": "default",
            }
        config["rope_parameters"] = rp

    # use_double_wide_mlp: True when kv-shared layers' MLP is 2x the base
    # intermediate size. With num_kv_shared_layers=0, no kv-shared layers
    # exist and the flag is functionally inert - match HF's convention of
    # `False` in that case.
    n_layers = config["num_hidden_layers"]
    n_shared = config["num_kv_shared_layers"]
    if n_shared > 0:
        first_shared = n_layers - n_shared
        base_shape = shapes.get("blk.0.ffn_gate.weight")
        shared_shape = shapes.get(f"blk.{first_shared}.ffn_gate.weight")
        if base_shape is None or shared_shape is None:
            raise ValueError(
                f"gemma4 synth: missing ffn_gate tensors needed to detect "
                f"use_double_wide_mlp (base={base_shape}, "
                f"shared={shared_shape})")
        config["use_double_wide_mlp"] = shared_shape[1] == 2 * base_shape[1]
    else:
        config["use_double_wide_mlp"] = False

    # MoE: enable iff expert_count is present.
    expert_count = _read_int(meta, f"{arch}.expert_count")
    if expert_count is not None:
        config["enable_moe_block"] = True
        config["num_experts"] = expert_count
        config["top_k_experts"] = _require(
            _read_int(meta, f"{arch}.expert_used_count"),
            arch=arch, gguf_field=f"{arch}.expert_used_count")
        config["moe_intermediate_size"] = _require(
            _read_int(meta, f"{arch}.expert_feed_forward_length"),
            arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")


# DiffusionGemma (block-diffusion on the Gemma-4 MoE backbone)

def _synth_diffusion_gemma(meta, shapes, config: dict) -> None:
    """Synthesize a DiffusionGemma config and nest the backbone under
    ``text_config`` for the mlx-vlm ``diffusion_gemma`` Model.

    The decoder backbone is a Gemma-4 MoE (each layer runs a dense MLP *and*
    routed experts in parallel), so the Gemma-4 synth produces the text fields
    verbatim - only the GGUF metadata-key prefix differs (``diffusion-gemma.*``).
    On top of the text config this adds the diffusion knobs the mlx-vlm denoising
    engine reads off ``model.config``: the canvas length and an entropy-bound
    sampler ``generation_config`` (steps / temperature schedule / acceptance and
    stop thresholds), each defaulted from GGUF metadata when present.
    """
    arch = "diffusion-gemma"

    # The universal pass + Gemma-4 MoE synth have already populated `config`
    # flat, reading every key under the `diffusion-gemma.*` prefix.
    _synth_gemma4(meta, shapes, config, arch=arch)

    text_config = dict(config)
    text_config["model_type"] = "diffusion_gemma_text"
    # mlx-lm-only knobs the mlx-vlm TextConfig doesn't declare; harmless if left
    # (unknown keys are dropped at from_dict) but cleaner to omit.
    text_config.pop("enable_moe_block", None)
    text_config.pop("mtp_num_hidden_layers", None)

    # Entropy-bound denoiser sampler config. The upstream model ships these in
    # `generation_config.json`, but the llama.cpp GGUF conversion drops them
    # (it carries only `diffusion.canvas_length` + the scalar eos), so each is
    # read from `diffusion.eb_*` when present and otherwise filled from the
    # canonical DiffusionGemma default below. Baking the defaults is required
    # for both reported behaviours: without `diffusion_stopping_config` the
    # denoiser never early-stops and runs the full `max_denoising_steps` schedule
    # every canvas (~3-4x slower decode), and without the turn-end token in the
    # eos set the canvas never stops on `<end_of_turn>` and runs to max_tokens.
    gen_cfg: dict[str, Any] = {}

    # DiffusionGemma stops a turn on <eos> (1), <end_of_turn> (106) and
    # <end_of_tool_response> (50) - fixed ids in the Gemma-4 tokenizer it ships
    # with. The GGUF gives only the scalar eos, so the turn-end ids are added
    # here; the mlx-vlm engine's `add_eos_token_ids` folds this list into the
    # stop set on every path (run/chat and the server diffusion lane).
    eos = _read_int(meta, "tokenizer.ggml.eos_token_id")
    eos_ids = [1, 106, 50]
    if eos is not None and eos not in eos_ids:
        eos_ids.insert(0, eos)
    gen_cfg["eos_token_id"] = eos_ids

    max_steps = _read_int(meta, "diffusion.eb_max_steps")
    gen_cfg["max_denoising_steps"] = max_steps if max_steps is not None else 48

    t_min = _read_float(meta, "diffusion.eb_t_min")
    t_max = _read_float(meta, "diffusion.eb_t_max")
    gen_cfg["linear_temperature_schedule_config"] = {
        "t_min": t_min if t_min is not None else 0.4,
        "t_max": t_max if t_max is not None else 0.8,
    }

    entropy_bound = _read_float(meta, "diffusion.eb_entropy_bound")
    gen_cfg["sampler_config"] = {
        "_cls_name": "EntropyBoundSamplerConfig",
        "entropy_bound": entropy_bound if entropy_bound is not None else 0.1,
    }

    conf = _read_float(meta, "diffusion.eb_confidence_threshold")
    stab = _read_int(meta, "diffusion.eb_stability_threshold")
    gen_cfg["diffusion_stopping_config"] = {
        "confidence_threshold": conf if conf is not None else 0.005,
        "stability_threshold": stab if stab is not None else 1,
    }

    config.clear()
    config["model_type"] = "diffusion_gemma"
    config["text_config"] = text_config
    # Top-level eos as well as in generation_config: mlx-vlm's diffusion server
    # lane resets the stop criteria off ``model.config.eos_token_id`` directly.
    config["eos_token_id"] = eos_ids
    canvas_length = _read_int(meta, "diffusion.canvas_length")
    if canvas_length is not None:
        config["canvas_length"] = canvas_length
    config["generation_config"] = gen_cfg


# gemma4 assistant drafter (two-GGUF MTP companion)

# The assistant drafter is its own small GGUF (arch ``gemma4_mtp`` for a MoE
# target, ``gemma4-assistant`` for a dense target). Both carry a tiny dense
# gemma4 stack (block_count layers, own ``embedding_length`` hidden) plus two
# projections bridging the drafter hidden to the target's backbone hidden, and a
# shared output norm. The drafter reuses the target's K/V (no attn_k/attn_v in
# the GGUF) and the target's input embedding; its own token_embd is the tied
# output head. mlx-vlm builds it from a single ``gemma4_assistant`` class for
# both target kinds - the dense/MoE difference is just ``backbone_hidden_size``.

@_zero_count_guard
def synthesize_gemma4_assistant_config(meta, tensor_shapes=None) -> dict[str, Any]:
    """Build the ``Gemma4AssistantConfig`` dict for the mlx-vlm gemma4 drafter
    from a drafter GGUF's own metadata. Data-driven, so the same path serves the
    E2B / E4B / 12B (dense) and 26B-A4B (MoE) assistants - only the dims differ.
    """
    if tensor_shapes is None:
        if not _is_reader(meta):
            raise ValueError("tensor_shapes is required when meta is a dict")
        tensor_shapes = _tensor_shapes(meta)

    arch = _read_string(meta, "general.architecture")
    if arch is None:
        raise ValueError("drafter GGUF missing 'general.architecture'")

    def gi(suffix):
        return _read_int(meta, f"{arch}.{suffix}")

    def gf(suffix):
        return _read_float(meta, f"{arch}.{suffix}")

    hidden = _require(gi("embedding_length"), arch=arch,
                      gguf_field=f"{arch}.embedding_length")
    n_layers = _require(gi("block_count"), arch=arch,
                        gguf_field=f"{arch}.block_count")
    ffn = _require(gi("feed_forward_length"), arch=arch,
                   gguf_field=f"{arch}.feed_forward_length")
    n_head = _require(gi("attention.head_count"), arch=arch,
                      gguf_field=f"{arch}.attention.head_count")
    # Target backbone hidden - three names across the assistant variants:
    # gemma4_mtp=backbone_embedding_length, gemma4-assistant=embedding_length_out,
    # gemma4_assistant (E2B/E4B)=n_embd_backbone.
    backbone = (gi("backbone_embedding_length")
                or gi("embedding_length_out")
                or gi("n_embd_backbone"))
    if backbone is None:
        raise ValueError(
            f"{arch}: missing target hidden size (backbone_embedding_length / "
            f"embedding_length_out / n_embd_backbone)")

    pattern = _read_bool_array(meta, f"{arch}.attention.sliding_window_pattern")
    kv = _read_int_array(meta, f"{arch}.attention.head_count_kv") or [n_head]
    if pattern is not None:
        # layer_types is per-layer and must be derived from the pattern whether or
        # not head_count_kv is per-layer: the last drafter layer is global
        # (full_attention) and needs global_head_dim, which the attention selects
        # via layer_types[idx]. head_count_kv is sometimes a single scalar while
        # the pattern is a full per-layer bool list, so gating layer_types on
        # len(kv)==len(pattern) would drop it and force the global layer onto the
        # sliding head_dim - a crash when key_length != key_length_swa.
        lt = ["sliding_attention" if v else "full_attention" for v in pattern]
        layer_types = (lt * (n_layers // len(lt) + 1))[:n_layers]
        if len(kv) == len(pattern):
            sliding_kv = next((kv[i] for i, v in enumerate(pattern) if v), kv[0])
            global_kv = next((kv[i] for i, v in enumerate(pattern) if not v),
                             kv[-1])
        else:
            sliding_kv = global_kv = kv[0]
    else:
        sliding_kv = global_kv = kv[0]
        layer_types = None

    te = tensor_shapes.get("token_embd.weight")
    vocab = int(te[1]) if te else None

    text_config: dict[str, Any] = {
        "model_type": "gemma4_text",
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "intermediate_size": ffn,
        "num_attention_heads": n_head,
        "num_key_value_heads": sliding_kv,
        "num_global_key_value_heads": global_kv,
        "head_dim": gi("attention.key_length_swa") or 256,
        "global_head_dim": gi("attention.key_length") or 512,
        # The drafter reuses the target's K/V for every layer.
        "num_kv_shared_layers": gi("attention.shared_kv_layers") or n_layers,
        "sliding_window": gi("attention.sliding_window"),
        "rms_norm_eps": gf("attention.layer_norm_rms_epsilon") or 1e-6,
        # The assistant has no per-layer-input embeddings (PLE off) - leaving the
        # default on would build per_layer_* params the GGUF doesn't carry.
        "hidden_size_per_layer_input": 0,
        "use_double_wide_mlp": False,
        "tie_word_embeddings": True,
    }
    if vocab is not None:
        text_config["vocab_size"] = vocab
    if layer_types is not None:
        text_config["layer_types"] = layer_types
    softcap = gf("final_logit_softcapping")
    if softcap is not None:
        text_config["final_logit_softcapping"] = softcap

    full_freq = gf("rope.freq_base")
    swa_freq = gf("rope.freq_base_swa")
    if full_freq is not None or swa_freq is not None:
        rp: dict[str, Any] = {}
        if full_freq is not None:
            rp["full_attention"] = {"partial_rotary_factor": 0.25,
                                    "rope_theta": full_freq,
                                    "rope_type": "proportional"}
        if swa_freq is not None:
            rp["sliding_attention"] = {"partial_rotary_factor": 1.0,
                                       "rope_theta": swa_freq,
                                       "rope_type": "default"}
        text_config["rope_parameters"] = rp

    block_size = gi("nextn_predict_layers") or n_layers
    cfg = {
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": backbone,
        "block_size": block_size,
        "tie_word_embeddings": True,
        "text_config": text_config,
    }
    # Ordered-embeddings (centroid-routed sparse head) variant - E2B/E4B. The
    # drafter then builds a MaskedEmbedder (mtp.centroids / mtp.token_ordering)
    # instead of a tied head; num_centroids comes from the centroids tensor.
    if _read_bool(meta, f"{arch}.use_ordered_embeddings"):
        cfg["use_ordered_embeddings"] = True
        cen = tensor_shapes.get("mtp.centroids.weight")
        if cen is not None:
            cfg["num_centroids"] = int(cen[1])
    return cfg


# qwen3

def _synth_qwen3(meta, shapes, config: dict, arch: str = "qwen3") -> None:
    """Synthesize a qwen3 config. Universal fields cover everything; this
    function handles rope_scaling passthrough so mlx_lm's initialize_rope
    doesn't see unexpected keys.

    ``arch`` selects the GGUF metadata key prefix: ``qwen3`` for Qwen3 dense,
    or ``qwen3vl`` for the Qwen3-VL dense text tower. The text config carries
    no ``rope.dimension_sections``: with one position on all three axes the
    sections select the same angle for every frequency, so the qwen3 class's
    one-axis rope is exact. The VLM config synth reads the sections."""
    rope_scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if rope_scaling_type is not None and rope_scaling_type != "none":
        rp: dict[str, Any] = {"type": rope_scaling_type, "rope_type": rope_scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp


# qwen3moe (Qwen3-MoE: Qwen3-30B-A3B, Qwen3-235B-A22B)

def _synth_qwen3moe(meta, shapes, config: dict, arch: str = "qwen3moe") -> None:
    """Synthesize a qwen3_moe config. Backbone (hidden/layers/heads/kv/eps/vocab/
    head_dim-from-key_length/rope_theta/ctx/tie) comes from the universal fields;
    this adds the rope-scaling passthrough (same as qwen3) and the MoE block.

    GGUF doesn't carry ``decoder_sparse_step`` / ``mlp_only_layers``; Qwen3-MoE is
    all-MoE (step 1, no dense-only layers), which is the default emitted here. The
    routed experts are stored already-stacked (``ffn_*_exps``) and remap straight
    onto mlx-lm's ``mlp.switch_mlp.*`` (no shared expert, unlike qwen35moe).

    ``arch`` selects the GGUF metadata key prefix: ``qwen3moe`` for Qwen3-MoE, or
    ``qwen3vlmoe`` for the Qwen3-VL / Qwen3-Omni text tower (same MoE layout, read
    as text-only - its M-RoPE sections collapse to 1-D RoPE without an image)."""
    rope_scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if rope_scaling_type is not None and rope_scaling_type != "none":
        rp: dict[str, Any] = {"type": rope_scaling_type,
                              "rope_type": rope_scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp

    config["num_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    config["moe_intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
    # All layers MoE on the shipped Qwen3-MoE checkpoints.
    config["decoder_sparse_step"] = 1
    config["mlp_only_layers"] = []
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm


# qwen2moe (Qwen1.5-MoE-A2.7B)

def _synth_qwen2moe(meta, shapes, config: dict) -> None:
    """Synthesize a qwen2_moe config (Qwen1.5-MoE). Universal fields cover the
    backbone (hidden/layers/heads/kv/intermediate/eps/vocab/rope_theta/ctx/tie);
    head_dim is derived inside mlx-lm as hidden//heads (no config key), and q/k/v
    are always built with bias=True (the GGUF's QKV bias tensors remap onto them).

    All layers are MoE (no dense-only layers, no decoder_sparse_step concept in
    mlx-lm's qwen2_moe) with both routed experts (switch_mlp) and a single shared
    expert. Two sizes need care because the public Qwen1.5-MoE GGUFs don't write
    the expert-width KV keys:

      - moe_intermediate_size: prefer ``expert_feed_forward_length`` if present,
        else derive from the stacked ``ffn_gate_exps`` tensor - gguf-py shape is
        ``[hidden, moe_intermediate, n_experts]``, so the middle dim is it.
      - shared_expert_intermediate_size: prefer
        ``expert_shared_feed_forward_length``, else fall back to the dense
        ``feed_forward_length`` (the shared expert's MLP width, e.g. 5632)."""
    arch = "qwen2moe"

    config["num_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")

    moe_inter = _read_int(meta, f"{arch}.expert_feed_forward_length")
    if moe_inter is None:
        gate_exps = shapes.get("blk.0.ffn_gate_exps.weight")
        if gate_exps is None or len(gate_exps) != 3:
            raise ValueError(
                f"qwen2moe synth: missing {arch}.expert_feed_forward_length and "
                f"can't derive moe_intermediate_size - need a stacked 3-D "
                f"blk.0.ffn_gate_exps.weight (got {gate_exps}). Pass hf_source.")
        # gguf-py shape order: [hidden, moe_intermediate, n_experts].
        moe_inter = gate_exps[1]
    config["moe_intermediate_size"] = moe_inter

    shared = _read_int(meta, f"{arch}.expert_shared_feed_forward_length")
    if shared is None:
        shared = _read_int(meta, f"{arch}.feed_forward_length")
    config["shared_expert_intermediate_size"] = _require(
        shared, arch=arch,
        gguf_field=f"{arch}.expert_shared_feed_forward_length / feed_forward_length")


# qwen2

def _synth_qwen2(meta, shapes, config: dict) -> None:
    """Synthesize a qwen2 config. The universal fields cover the backbone
    (hidden/layers/heads/kv_heads/intermediate/eps/vocab/rope_theta/ctx/tie).
    mlx_lm's qwen2 derives head_dim as hidden_size // num_attention_heads and
    always builds q/k/v projections with bias=True, so neither needs a config
    key - the GGUF's QKV bias tensors are remapped straight onto them. This
    adds only the optional yarn/linear rope-scaling passthrough (present on the
    long-context 7B/72B variants; absent on 0.5B/1.5B)."""
    arch = "qwen2"
    rope_scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if rope_scaling_type is not None and rope_scaling_type != "none":
        rp: dict[str, Any] = {"type": rope_scaling_type,
                              "rope_type": rope_scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        orig_ctx = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig_ctx is not None:
            rp["original_max_position_embeddings"] = orig_ctx
        config["rope_scaling"] = rp


# gemma3 (gemma-3 text models: 1B / 4B / 12B / 27B text tower)

_GEMMA3_SLIDING_WINDOW_PATTERN = 6


def _synth_gemma3(meta, shapes, config: dict, arch: str = "gemma3") -> None:
    """Synthesize a gemma3_text config from a 'gemma3' GGUF.

    Universal fields cover hidden/layers/heads/kv/intermediate/eps/vocab, plus
    head_dim from `attention.key_length` and the global rope_theta from
    `rope.freq_base`. This adds the gemma3-specific attention scaling, the
    sliding-window interleave, and the local (sliding-layer) rope base.

    ``arch`` is the GGUF metadata-key prefix: "gemma3" for a plain Gemma-3 GGUF,
    "gemma-embedding" when reused for the EmbeddingGemma encoder backbone (same
    gemma3 tensor/KV layout under a different prefix).
    """
    # query_pre_attn_scalar is not written to GGUF KV (attention scale =
    # query_pre_attn_scalar**-0.5). gemma_pytorch / llama.cpp gemma3.cpp rule:
    # 27B (62 layers) uses hidden//heads (5376/32 = 168, head_dim 128); every
    # other size (1B/4B/12B) uses head_dim (256).
    if config.get("head_dim") is not None:
        config["query_pre_attn_scalar"] = (
            config["hidden_size"] // config["num_attention_heads"]
            if config["num_hidden_layers"] == 62 else config["head_dim"])

    sw = _read_int(meta, f"{arch}.attention.sliding_window")
    if sw is not None:
        config["sliding_window"] = sw
    # 1 global layer every `sliding_window_pattern` layers. Some conversions
    # omit the key; the model then builds mlx_lm gemma3_text's default, 6.
    # The config always carries the pattern the model builds, so the memory
    # pricing that reads it charges the full layers to the full depth.
    swp = _read_int(meta, f"{arch}.attention.sliding_window_pattern")
    config["sliding_window_pattern"] = (
        swp if swp is not None else _GEMMA3_SLIDING_WINDOW_PATTERN)

    # Sliding layers use a separate (smaller) rope base. llama.cpp writes it as
    # `rope.freq_base_swa` when non-default; mlx_lm defaults rope_local_base_freq
    # to 10000 (gemma-3's actual local base), so only override when present.
    local_freq = _read_float(meta, f"{arch}.rope.freq_base_swa")
    if local_freq is not None:
        config["rope_local_base_freq"] = local_freq


# EmbeddingGemma (gemma-embedding: gemma3 backbone as a bidirectional encoder)

def _synth_gemma_embedding(meta, shapes, config: dict) -> None:
    """Synthesize a config for an EmbeddingGemma GGUF (general.architecture
    'gemma-embedding').

    The backbone is a gemma3 text model, so reuse ``_synth_gemma3`` against the
    'gemma-embedding' key prefix (same query scaling / sliding-window interleave /
    local rope). ``model_type`` stays 'gemma_embedding' (set by synthesize_config
    from GGUF_ARCH_TO_MODEL_TYPE) so build_model routes the encoder branch; the
    backbone ModelArgs is mlx-lm gemma3_text's. ``dense_dims`` lists the output
    widths of the dense head (``dense_2`` then ``dense_3``), from the tensor
    shapes or the ``dense_*_feat_out`` keys; absent, the encoder defaults to the
    EmbeddingGemma head (4 * hidden, hidden). ``pooling_type`` /
    ``attention.causal`` are surfaced for the record (the encoder ignores them);
    it always mean-pools under the bidirectional masks.
    """
    arch = "gemma-embedding"
    _synth_gemma3(meta, shapes, config, arch=arch)
    dense_dims = []
    for n in (2, 3):
        shape = shapes.get(f"dense_{n}.weight")
        out = (shape[1] if shape and len(shape) == 2
               else _read_int(meta, f"{arch}.dense_{n}_feat_out"))
        if out is None:
            break
        dense_dims.append(int(out))
    if dense_dims:
        config["dense_dims"] = dense_dims
    pooling = _read_int(meta, f"{arch}.pooling_type")
    if pooling is not None:
        config["pooling_type"] = pooling
    causal = _read_bool(meta, f"{arch}.attention.causal")
    if causal is not None:
        config["attention_causal"] = causal


# EmbeddingGemma 2 (gemma-embedding2)

def _synth_gemma_embedding2(meta, shapes, config: dict) -> None:
    """Synthesize an EmbeddingGemma 2 config, nested like the transformers
    ``EmbeddingGemma2Config``: ``{model_type, text_config}``.

    Two GGUF fields differ from the transformers config:
      - ``attention.sliding_window`` is the full window (llama.cpp's
        converter writes ``2 * sliding_window``); transformers' value is the
        keys on each side, so it is halved here.
      - ``context_length`` is the rope's reach (262144); the model card's
        context is 8192, which the encoder caps (``ModelArgs.max_tokens``).

    Per-layer head_dim and KV heads come from ``key_length`` /
    ``key_length_swa`` and the per-layer ``head_count_kv`` array.
    """
    arch = "gemma-embedding2"
    pattern = _require(
        _read_bool_array(meta, f"{arch}.attention.sliding_window_pattern"),
        arch=arch, gguf_field=f"{arch}.attention.sliding_window_pattern")
    n_layers = config["num_hidden_layers"]
    if len(pattern) != n_layers:
        raise ValueError(
            f"{arch}: sliding_window_pattern has {len(pattern)} entries for "
            f"{n_layers} layers")
    full_hd = _require(_read_int(meta, f"{arch}.attention.key_length"),
                       arch=arch, gguf_field=f"{arch}.attention.key_length")
    swa_hd = _read_int(meta, f"{arch}.attention.key_length_swa") or full_hd
    for k_key, v_key in (("key_length", "value_length"),
                         ("key_length_swa", "value_length_swa")):
        k = _read_int(meta, f"{arch}.attention.{k_key}")
        v = _read_int(meta, f"{arch}.attention.{v_key}")
        if k is not None and v is not None and k != v:
            raise ValueError(f"{arch}: {k_key} {k} != {v_key} {v}")
    for rope_key, hd in (("dimension_count", full_hd),
                         ("dimension_count_swa", swa_hd)):
        dims = _read_int(meta, f"{arch}.rope.{rope_key}")
        if dims is not None and dims != hd:
            raise ValueError(
                f"{arch}: rope.{rope_key} {dims} != head_dim {hd}; only "
                "full-width rope is supported")
    if _read_int(meta, f"{arch}.attention.shared_kv_layers"):
        raise ValueError(f"{arch}: shared KV layers are not supported")
    kv = _read_int_array(meta, f"{arch}.attention.head_count_kv")
    if kv is None:
        kv = [config["num_key_value_heads"]] * n_layers
    if len(kv) != n_layers:
        raise ValueError(
            f"{arch}: head_count_kv has {len(kv)} entries for {n_layers} layers")
    layer_types = ["sliding_attention" if s else "full_attention"
                   for s in pattern]
    sliding_kv = next((kv[i] for i, s in enumerate(pattern) if s), kv[0])
    per_layer: dict[str, dict] = {}
    for i, s in enumerate(pattern):
        hd = swa_hd if s else full_hd
        if hd != swa_hd or kv[i] != sliding_kv:
            per_layer[f"{i:02d}"] = {"head_dim": hd, "num_key_value_heads": kv[i]}
    window = _require(_read_int(meta, f"{arch}.attention.sliding_window"),
                      arch=arch, gguf_field=f"{arch}.attention.sliding_window")
    full_freq = _read_float(meta, f"{arch}.rope.freq_base") or 1_000_000.0
    swa_freq = _read_float(meta, f"{arch}.rope.freq_base_swa") or 10_000.0
    out_dim = _read_int(meta, f"{arch}.embedding_length_out")
    if out_dim is None:
        out_shape = shapes.get("output.weight")
        if not out_shape or len(out_shape) != 2:
            raise ValueError(f"{arch}: no embedding_length_out and no output.weight")
        out_dim = int(out_shape[1])
    causal = _read_bool(meta, f"{arch}.attention.causal")
    if causal:
        raise ValueError(f"{arch}: attention.causal is true; the encoder is bidirectional")
    text_config: dict[str, Any] = {
        "model_type": "embedding_gemma2_text",
        "vocab_size": config["vocab_size"],
        "hidden_size": config["hidden_size"],
        "intermediate_size": config["intermediate_size"],
        "num_hidden_layers": n_layers,
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": sliding_kv,
        "head_dim": swa_hd,
        "rms_norm_eps": config.get("rms_norm_eps", 1e-6),
        "max_position_embeddings": config.get("max_position_embeddings", 8192),
        "sliding_window": window // 2,
        "layer_types": layer_types,
        "per_layer_config": per_layer,
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": full_freq},
            "sliding_attention": {"rope_type": "default", "rope_theta": swa_freq},
        },
        "hidden_size_per_layer_input": _require(
            _read_int(meta, f"{arch}.embedding_length_per_layer_input"),
            arch=arch, gguf_field=f"{arch}.embedding_length_per_layer_input"),
        "embedding_dim": out_dim,
    }
    pad = _read_int(meta, "tokenizer.ggml.padding_token_id")
    if pad is not None:
        text_config["pad_token_id"] = pad
    pooling = _read_int(meta, f"{arch}.pooling_type")
    config.clear()
    config["model_type"] = "gemma_embedding2"
    config["text_config"] = text_config
    if pooling is not None:
        config["pooling_type"] = pooling


# gemma3n (gemma-3n E2B / E4B text tower: MatFormer + AltUp + LAuReL)

def _synth_gemma3n(meta, shapes, config: dict) -> None:
    """Synthesize a gemma-3n config and nest it under ``text_config``.

    mlx_lm's gemma3n.LanguageModel takes a flat ``TextConfig`` (~25 fields); the
    loader builds it directly, so this collects the universal backbone fields
    (already on ``config``) plus the gemma-3n-specific knobs into a
    ``text_config`` dict and replaces ``config`` with ``{model_type, text_config}``.

    Two GGUF<->HF conversions must be exact:
      - ``sliding_window_pattern`` (1=sliding, 0=full) -> ``layer_types``.
      - ``activation_sparsity_scale`` stores the *precomputed* gelu-topk std
        multiplier m = sqrt(2)*erfinv(2p-1); mlx_lm wants the raw sparsity fraction
        p, so invert it: p = (1 + erf(m/sqrt(2))) / 2 (non-finite/<=0 -> 0.0).

    Fields the GGUF doesn't carry use the architecture defaults:
      - ``rope_local_base_freq`` = 10000.0 (sliding-layer rope base; llama.cpp's
        ``rope_freq_base_train_swa`` default, applied to the 24 sliding layers).
      - ``altup_coef_clip`` = 120.0 (coef clamp; O(1) coefs never reach it).
      - ``final_logit_softcapping`` = 30.0 (the gemma3n constant - llama.cpp's
        hparams default, applied unconditionally in the gemma3n graph, and the
        HF config value; the GGUF omits the key, so default it rather than
        leaving the cap off. Monotonic, so greedy tokens are unchanged, but it
        keeps logits/logprobs faithful to the reference model).
    """
    arch = "gemma3n"

    n_layers = config["num_hidden_layers"]

    # vocab sizes: derive from the embedding tensors so the tied output head and
    # the per-layer-input embedding exactly match the loaded weights (GGUF
    # native shape is [n_embd, n_vocab], so the vocab dim is index 1).
    tok = shapes.get("token_embd.weight")
    vocab_size = tok[1] if tok and len(tok) == 2 else config.get("vocab_size")
    ple = shapes.get("per_layer_token_embd.weight")
    if ple is None or len(ple) != 2:
        raise ValueError(
            "gemma3n synth: missing per_layer_token_embd.weight - needed for "
            "vocab_size_per_layer_input")
    vocab_per_layer = ple[1]

    laurel_l = shapes.get("blk.0.laurel_l.weight")
    if laurel_l is None or len(laurel_l) != 2:
        raise ValueError("gemma3n synth: missing blk.0.laurel_l.weight "
                         "(needed for laurel_rank)")
    laurel_rank = laurel_l[1]

    # layer_types from the sliding-window pattern (1 -> sliding, 0 -> full).
    pattern = _read_int_array(meta, f"{arch}.attention.sliding_window_pattern")
    if pattern is None or len(pattern) != n_layers:
        raise ValueError(
            f"gemma3n synth: {arch}.attention.sliding_window_pattern length "
            f"{None if pattern is None else len(pattern)} != num_hidden_layers "
            f"{n_layers}")
    layer_types = ["sliding_attention" if v else "full_attention"
                   for v in pattern]

    # activation_sparsity_pattern: invert the precomputed std multiplier.
    scales = _read_float_array(meta, f"{arch}.activation_sparsity_scale")
    if scales is not None:
        sparsity = [
            (1.0 + math.erf(m / math.sqrt(2.0))) / 2.0
            if math.isfinite(m) and m > 0 else 0.0
            for m in scales
        ]
    else:
        sparsity = [0.0] * n_layers

    shared_kv = _require(
        _read_int(meta, f"{arch}.attention.shared_kv_layers"),
        arch=arch, gguf_field=f"{arch}.attention.shared_kv_layers")

    # feed_forward_length is per-layer (MatFormer): keep the full list when it
    # varies (e.g. E4B), else the scalar the universal pass already derived
    # (E2B is uniform 8192). mlx_lm's MLP indexes a list or uses a scalar
    # transparently, so both shapes are valid.
    ff = _read_int_array(meta, f"{arch}.feed_forward_length")
    intermediate_size = (ff if ff and len(set(ff)) > 1
                         else config["intermediate_size"])

    text_config: dict[str, Any] = {
        "model_type": "gemma3n_text",
        "hidden_size": config["hidden_size"],
        "num_hidden_layers": n_layers,
        "intermediate_size": intermediate_size,
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "head_dim": config["head_dim"],            # key_length == value_length
        "rms_norm_eps": config["rms_norm_eps"],
        "vocab_size": vocab_size,
        "vocab_size_per_layer_input": vocab_per_layer,
        "num_kv_shared_layers": shared_kv,
        "sliding_window": _require(
            _read_int(meta, f"{arch}.attention.sliding_window"),
            arch=arch, gguf_field=f"{arch}.attention.sliding_window"),
        "max_position_embeddings": config.get("max_position_embeddings", 32768),
        "rope_theta": config.get("rope_theta", 1000000.0),
        "rope_local_base_freq": _read_float(meta, f"{arch}.rope.freq_base_swa")
                                or 10000.0,
        "final_logit_softcapping": _read_float(
            meta, f"{arch}.final_logit_softcapping") or 30.0,
        "layer_types": layer_types,
        "activation_sparsity_pattern": sparsity,
        "hidden_size_per_layer_input": _require(
            _read_int(meta, f"{arch}.embedding_length_per_layer_input"),
            arch=arch, gguf_field=f"{arch}.embedding_length_per_layer_input"),
        "altup_num_inputs": _require(
            _read_int(meta, f"{arch}.altup.num_inputs"),
            arch=arch, gguf_field=f"{arch}.altup.num_inputs"),
        "altup_active_idx": _read_int(meta, f"{arch}.altup.active_idx") or 0,
        "altup_coef_clip": 120.0,
        # correct_output_scale tensors are present per layer -> scale is applied.
        "altup_correct_scale": _has_tensor(
            shapes, "blk.0.altup_correct_scale.weight"),
        "laurel_rank": laurel_rank,
        "rope_scaling": None,
    }

    config.clear()
    config["model_type"] = "gemma3n"
    config["text_config"] = text_config


# gemma2 (gemma-2 2B / 9B / 27B)

def _synth_gemma2(meta, shapes, config: dict) -> None:
    """Synthesize a gemma2 config. Universal fields cover hidden/layers/heads/kv/
    intermediate/eps/vocab, plus head_dim from `attention.key_length` (256).
    gemma-2 is always tied (mlx_lm uses embed_tokens.as_linear). This adds the
    attention/final logit softcaps and query_pre_attn_scalar (= head_dim for
    2B/9B; hidden//heads for the 27B)."""
    arch = "gemma2"

    # Not in GGUF KV. gemma_pytorch / llama.cpp gemma2.cpp rule: 27B (46 layers)
    # uses hidden//heads (4608/32 = 144, head_dim 128); 2B/9B use head_dim (256).
    if config.get("head_dim") is not None:
        config["query_pre_attn_scalar"] = (
            config["hidden_size"] // config["num_attention_heads"]
            if config["num_hidden_layers"] == 46 else config["head_dim"])

    asc = _read_float(meta, f"{arch}.attn_logit_softcapping")
    if asc is not None:
        config["attn_logit_softcapping"] = asc
    fsc = _read_float(meta, f"{arch}.final_logit_softcapping")
    if fsc is not None:
        config["final_logit_softcapping"] = fsc

    # No sliding_window: mlx_lm's gemma2 attends in full on every layer and
    # keeps every layer's KV, and the memory pricing would cap every layer
    # at the header's window. The rope swap lays out llama.cpp's sliding
    # layers by the arch's period, not from the config.


# gemma (Gemma-1 2B / 7B)

def _synth_gemma(meta, shapes, config: dict) -> None:
    """Synthesize a gemma (Gemma-1) config. The universal fields cover the whole
    backbone - mlx_lm's gemma ModelArgs needs only hidden/layers/heads/kv/
    intermediate/eps/vocab/rope_theta plus head_dim, all of which the universal
    extractor produces. Gemma is always tied (no output.weight tensor) and its
    RMSNorm bakes +1 (undone at remap via gemma_norm_minus_one).

    The one detail that must come from the header is head_dim: Gemma-1 7B has head_dim=256 while
    hidden_size // num_attention_heads = 192, so head_dim must come from
    `attention.key_length` (which the universal extractor reads) - never the
    hidden//heads fallback. Guard it explicitly."""
    arch = "gemma"
    if config.get("head_dim") is None:
        raise ValueError(
            f"gemma synth: missing {arch}.attention.key_length (head_dim); "
            f"hidden//heads is wrong for Gemma-1 7B (256 vs 192). "
            f"Pass hf_source for a config with an explicit head_dim.")


# phi3 (Phi-3 mini / small / medium; fused qkv + fused gate_up)

def _synth_phi3(meta, shapes, config: dict) -> None:
    """Synthesize a phi3 config. Universal fields cover the backbone; mlx_lm's
    phi3 derives head_dim as hidden_size // num_attention_heads (== this GGUF's
    rope.dimension_count) and the fused `attn_qkv` / `ffn_up` tensors are remapped
    onto qkv_proj / gate_up_proj. The 4K variants need nothing further. The 128K
    long-context variants use su/longrope factor arrays that are not reconstructed
    here - pass hf_source for those."""
    arch = "phi3"
    orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
    if orig is not None:
        config["original_max_position_embeddings"] = orig


# glm4 (GLM-4 9B / 32B 0414 dense)

def _synth_glm4(meta, shapes, config: dict) -> None:
    """Synthesize a glm4 (GLM-4 dense) config. Universal fields cover hidden/
    layers/heads/kv/intermediate/eps/vocab/head_dim (from key_length 128)/
    rope_theta/max_pos. mlx_lm glm4 has no tie_word_embeddings field - it always
    builds a separate lm_head (this GGUF is untied: output.weight present). Two
    arch-specific fields remain:

      - attention_bias: GLM-4 has q/k/v bias (o_proj has none); inferred from the
        presence of the bias tensor so it's right whether or not a variant ships it.
      - partial_rotary_factor: GLM-4 rotates only the first rope.dimension_count
        (64) of head_dim (128), i.e. 0.5; mlx_lm requires it (no default)."""
    arch = "glm4"
    config["attention_bias"] = _has_tensor(shapes, "blk.0.attn_q.bias")
    rope_dim = _read_int(meta, f"{arch}.rope.dimension_count")
    head_dim = config.get("head_dim")
    if rope_dim is None or not head_dim:
        raise ValueError(
            f"glm4 synth: need {arch}.rope.dimension_count and "
            f"{arch}.attention.key_length to derive partial_rotary_factor "
            f"(rope_dim/head_dim). Pass hf_source for a config that supplies them.")
    config["partial_rotary_factor"] = rope_dim / head_dim


# llama (Llama-2/3, Mistral-7B-as-llama, Vicuna, LLaVA text tower, ...)

def _synth_llama(meta, shapes, config: dict) -> None:
    """Synthesize a llama config from a 'llama'-arch GGUF.

    The universal fields already cover a plain Llama/Mistral-as-llama backbone
    (hidden/layers/heads/kv_heads/intermediate/eps/vocab/rope_theta). This adds
    the two llama-specific details: head_dim source and rope-scaling passthrough.
    """
    arch = "llama"

    # llama-family GGUFs carry head_dim as `rope.dimension_count`, not
    # `attention.key_length` (which the universal extractor reads, so it left
    # head_dim unset). mlx_lm's llama.Attention falls back to hidden//heads when
    # head_dim is None, but setting it explicitly is correct for models whose
    # head_dim != hidden_size // num_attention_heads.
    rope_dim = _read_int(meta, f"{arch}.rope.dimension_count")
    if rope_dim is not None:
        config["head_dim"] = rope_dim

    # rope-scaling passthrough (linear / yarn), keyed for mlx_lm's
    # initialize_rope. Note: Llama-3's "llama3" rope is baked by llama.cpp into
    # a `rope_freqs.weight` tensor with no scaling KV - nothing to synthesize
    # here; the loader consumes that tensor directly (_patch_rope_factors).
    # Llama-2 / Mistral-7B carry no scaling KV and need nothing.
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"type": scaling_type, "rope_type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        orig_ctx = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig_ctx is not None:
            rp["original_max_position_embeddings"] = orig_ctx
        if scaling_type == "yarn":
            beta_fast = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_fast")
            if beta_fast is not None:
                rp["beta_fast"] = beta_fast
            beta_slow = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_slow")
            if beta_slow is not None:
                rp["beta_slow"] = beta_slow
            log_mul = _read_float(meta, f"{arch}.rope.scaling.yarn_log_multiplier")
            if log_mul is not None:
                rp["mscale_all_dim"] = log_mul
        config["rope_scaling"] = rp

    # Optional sliding-window attention (some Mistral-as-llama conversions).
    # mlx_lm.llama slides only the layers ``layer_types`` names, and with
    # none it attends in full on every layer. The synth writes that default,
    # so the memory pricing does not cap every layer at the window.
    sliding = _read_int(meta, f"{arch}.attention.sliding_window")
    if sliding is not None and sliding > 0:
        config["sliding_window"] = sliding
        config.setdefault(
            "layer_types", ["full_attention"] * config["num_hidden_layers"])

    # Mixtral (and other llama-arch sparse MoE): llama.cpp ships Mixtral under
    # general.architecture='llama' + an expert count. mlx-lm models it as a
    # distinct `mixtral` model_type (block_sparse_moe + SwitchGLU), so retarget
    # and add the two MoE fields. The remaining backbone (attention, norms, rope)
    # is the shared llama layout, so the universal + above fields already cover
    # it. The per-expert split weights are coalesced + routed in the loader/remap.
    n_experts = _read_int(meta, f"{arch}.expert_count") or 0
    if n_experts > 0:
        config["model_type"] = "mixtral"
        config["num_local_experts"] = n_experts
        config["num_experts_per_tok"] = _require(
            _read_int(meta, f"{arch}.expert_used_count"),
            arch=arch, gguf_field=f"{arch}.expert_used_count")


# seed_oss (ByteDance Seed-OSS 36B)

def _synth_seed_oss(meta, shapes, config: dict) -> None:
    """Synthesize a seed_oss config from a 'seed_oss'-arch GGUF.

    Plain Llama-shaped dense; the universal fields cover the backbone. mlx-lm's
    ``seed_oss.ModelArgs`` requires ``head_dim`` (no default), and Seed-OSS-36B's
    head_dim (128) is *not* hidden//heads - it rides in GGUF as
    ``attention.key_length`` (read by the universal extractor). Keep a
    hidden//heads fallback for any conversion that omits it. Seed-OSS-36B
    carries q/k/v attention biases (no output bias) - GGUF has no KV flag for
    them, so both bias flags are derived from tensor presence.
    tie_word_embeddings is derived universally from the presence of
    ``output.weight``. rope-scaling is passed through for long-context
    variants.
    """
    arch = "seed_oss"
    config.setdefault(
        "head_dim", config["hidden_size"] // config["num_attention_heads"])
    config["attention_bias"] = "blk.0.attn_q.bias" in shapes
    config["attention_out_bias"] = "blk.0.attn_output.bias" in shapes

    rope_scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if rope_scaling_type is not None and rope_scaling_type != "none":
        rp: dict[str, Any] = {"type": rope_scaling_type,
                              "rope_type": rope_scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp


# smollm3 (HF SmolLM3 - Llama backbone with NoPE)

def _synth_smollm3(meta, shapes, config: dict) -> None:
    """Synthesize a smollm3 config from a 'smollm3'-arch GGUF.

    SmolLM3 is a Llama subclass; the universal fields + the llama head_dim source
    (``rope.dimension_count``) cover the backbone. The only SmolLM3-specific knob
    is NoPE - rotary embeddings are disabled on every Nth layer. llama.cpp
    hardcodes ``n_no_rope_layer_step = 4`` (no GGUF KV; ``use_rope = (il+1) % 4 !=
    0``), which is exactly mlx-lm's ``no_rope_layer_interval = 4`` default and
    formula - so the default is correct and nothing needs emitting. Kept explicit
    here so a future variant that does carry the step can override it.
    """
    arch = "smollm3"
    rope_dim = _read_int(meta, f"{arch}.rope.dimension_count")
    if rope_dim is not None:
        config["head_dim"] = rope_dim

    # NoPE interval: llama.cpp ships no KV for it (hardcoded 4); read one only if
    # a future conversion adds it, else mlx-lm's default-4 matches llama.cpp.
    step = _read_int(meta, f"{arch}.attention.n_no_rope_layer_step")
    if step is not None:
        config["no_rope_layer_interval"] = step

    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"type": scaling_type, "rope_type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp


# granite (IBM Granite 3.x/4.x dense)

def _synth_granite(meta, shapes, config: dict) -> None:
    """Synthesize a granite config from a 'granite'-arch GGUF.

    Granite is a Llama backbone (reuses the LLAMA remap alias: NORM rope =>
    qk_permute, ffn_norm pin) plus four scalar multipliers that mlx-lm's
    granite.ModelArgs requires (no defaults) and applies at *runtime* - they are
    not folded into the weights, so they must reach the config exactly. Attention
    uses head_dim = hidden//heads (no head_dim arg). Biases are inferred from
    tensor presence (Granite dense ships none). max_position_embeddings /
    rope_theta come from the universal fields.
    """
    arch = "granite"
    config["embedding_multiplier"] = _require(
        _read_float(meta, f"{arch}.embedding_scale"),
        arch=arch, gguf_field=f"{arch}.embedding_scale")
    config["residual_multiplier"] = _require(
        _read_float(meta, f"{arch}.residual_scale"),
        arch=arch, gguf_field=f"{arch}.residual_scale")
    config["attention_multiplier"] = _require(
        _read_float(meta, f"{arch}.attention.scale"),
        arch=arch, gguf_field=f"{arch}.attention.scale")
    config["logits_scaling"] = _require(
        _read_float(meta, f"{arch}.logit_scale"),
        arch=arch, gguf_field=f"{arch}.logit_scale")
    config["attention_bias"] = _has_tensor(shapes, "blk.0.attn_q.bias")
    config["mlp_bias"] = _has_tensor(shapes, "blk.0.ffn_gate.bias")

    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"type": scaling_type, "rope_type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp


# graniteswitch (IBM Granite Switch 4.1)

def _synth_graniteswitch(meta, shapes, config: dict) -> None:
    """Synthesize a granite_switch config from a 'graniteswitch'-arch GGUF.

    The base is Granite dense: the four runtime multipliers are required
    as in ``_synth_granite``. The adapter keys give the stacked LoRA slot
    count (adapters + the zero slot 0), the padded rank, the control token
    of each adapter, the token whose embedding it takes, and the router
    gain (llama.cpp's default 15 when absent). The vocab is the
    ``token_embd`` row count, which the substitute ids index.
    """
    arch = "graniteswitch"

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    config["embedding_multiplier"] = req(_read_float, "embedding_scale")
    config["residual_multiplier"] = req(_read_float, "residual_scale")
    config["attention_multiplier"] = req(_read_float, "attention.scale")
    config["logits_scaling"] = req(_read_float, "logit_scale")
    if _has_tensor(shapes, "blk.0.attn_qkv.bias") or _has_tensor(
            shapes, "blk.0.ffn_gate.bias"):
        raise NotImplementedError(
            "graniteswitch synth: biased projections are not supported; "
            "llama.cpp's graph has none.")

    n_adapters = req(_read_int, "adapters.count")
    rank = req(_read_int, "adapters.lora_rank")
    activate = req(_read_int_array, "adapters.token_ids_activate")
    substitute = req(_read_int_array, "adapters.token_ids_substitute")
    if len(activate) != n_adapters or len(substitute) != n_adapters:
        raise ValueError(
            f"graniteswitch synth: {len(activate)} activate and "
            f"{len(substitute)} substitute ids for {n_adapters} adapters")
    embd = shapes.get("token_embd.weight")
    if embd is None or len(embd) != 2:
        raise ValueError("graniteswitch synth: token_embd.weight is missing")
    vocab = int(embd[1])
    for tid in (*activate, *substitute):
        if not 0 <= int(tid) < vocab:
            raise ValueError(
                f"graniteswitch synth: adapter token id {tid} is outside the "
                f"{vocab}-row embedding")
    config["vocab_size"] = vocab
    config["num_adapters"] = n_adapters
    config["max_lora_rank"] = rank
    config["adapter_token_ids"] = [int(t) for t in activate]
    config["adapter_substitute_ids"] = [int(t) for t in substitute]
    gain = _read_float(meta, f"{arch}.adapters.router_gain")
    config["router_gain"] = 15.0 if gain is None else gain

    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"type": scaling_type, "rope_type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp


# ernie4_5-moe (Baidu ERNIE-4.5-MoE, e.g. 21B-A3B)

def _synth_ernie4_5_moe(meta, shapes, config: dict) -> None:
    """Synthesize an ernie4_5_moe config from an 'ernie4_5-moe'-arch GGUF.

    Fine-grained MoE (stacked routed experts -> SwitchGLU) with a shared expert,
    behind ``moe_layer_start_index`` leading dense layers; MoE fires on layers
    where ``(layer+1) % moe_layer_interval == 0`` at/after that index. The
    universal fields cover the backbone (hidden/layers/heads/kv/intermediate/eps/
    vocab/rope_theta/ctx/tie + head_dim from key_length); mlx-lm's ernie4_5_moe
    derives head_dim = hidden//heads when absent (correct for the 21B: 2560/20 =
    128). This adds the MoE block + the bias flag.

    mlx-lm's ernie4_5_moe builds *every* Linear/SwitchGLU with ``bias=use_bias``
    and computes the shared-expert width as moe_intermediate_size *
    moe_num_shared_experts - so only the count is emitted, not the width. The
    aux-free routing correction bias (``exp_probs_b`` in GGUF ->
    e_score_correction_bias) is *dropped* by the model's sanitize (and skipped in
    remap), so sigmoid-gated variants route without it.
    """
    arch = "ernie4_5-moe"

    config["use_bias"] = _has_tensor(shapes, "blk.0.attn_q.bias")

    config["moe_num_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["moe_k"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")

    # moe_intermediate_size: prefer the KV, else derive from the stacked expert
    # tensor (gguf-py order [hidden, moe_intermediate, n_experts] -> middle dim).
    moe_inter = _read_int(meta, f"{arch}.expert_feed_forward_length")
    if moe_inter is None:
        gate_exps = shapes.get("blk.0.ffn_gate_exps.weight")
        if gate_exps is None or len(gate_exps) != 3:
            raise ValueError(
                f"ernie4_5-moe synth: missing {arch}.expert_feed_forward_length "
                f"and can't derive moe_intermediate_size - need a stacked 3-D "
                f"blk.0.ffn_gate_exps.weight (got {gate_exps}). Pass hf_source.")
        moe_inter = gate_exps[1]
    config["moe_intermediate_size"] = moe_inter

    config["moe_num_shared_experts"] = (
        _read_int(meta, f"{arch}.expert_shared_count") or 0)
    config["moe_layer_start_index"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    config["moe_layer_interval"] = (
        _read_int(meta, f"{arch}.interleave_moe_layer_step") or 1)

    # expert_gating_func: 1 = softmax, 2 = sigmoid (aux-free). mlx-lm selects the
    # gate activation by name; default to softmax when the KV is absent.
    gating = _read_int(meta, f"{arch}.expert_gating_func")
    config["moe_gate_act"] = "sigmoid" if gating == 2 else "softmax"
    config["moe_use_aux_free"] = gating == 2


# Shared V3 fine-grained-MoE metadata read (MiniMax-M2, Hunyuan, ...)

def _read_v3_moe(meta, shapes, arch: str) -> dict[str, Any]:
    """Read the GGUF metadata common to the new sigmoid-gated fine-grained MoE
    archs: expert count, top-k, the expert FFN width (KV or, failing that,
    derived from the stacked ``ffn_gate_exps`` tensor's middle dim), the shared-
    expert count, and whether the gate is sigmoid (vs softmax).

    Returns a plain dict; each ``_synth_X`` maps these onto its own ModelArgs
    field names - the V3-MoE config *schemas* (num_local_experts vs
    n_routed_experts, block_sparse_moe vs mlp, shared-expert handling) diverge too
    much to share the field-*writing*, but the GGUF read is identical.
    """
    n_experts = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    n_used = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")

    moe_ffn = _read_int(meta, f"{arch}.expert_feed_forward_length")
    if moe_ffn is None:
        gate_exps = shapes.get("blk.0.ffn_gate_exps.weight")
        if gate_exps is None or len(gate_exps) != 3:
            raise ValueError(
                f"{arch} synth: missing {arch}.expert_feed_forward_length and "
                f"can't derive the expert FFN width - need a stacked 3-D "
                f"blk.0.ffn_gate_exps.weight (got {gate_exps}). Pass hf_source.")
        # gguf-py order: [hidden, expert_intermediate, n_experts].
        moe_ffn = gate_exps[1]

    gating = _read_int(meta, f"{arch}.expert_gating_func")
    return {
        "n_experts": n_experts,
        "n_used": n_used,
        "moe_ffn": moe_ffn,
        "n_shared": _read_int(meta, f"{arch}.expert_shared_count") or 0,
        "sigmoid": gating == 2,
    }


# minimax-m2 (MiniMax-M2 230B-A10B)

def _synth_minimax(meta, shapes, config: dict) -> None:
    """Synthesize a minimax config from a 'minimax-m2'-arch GGUF.

    MiniMax-M2 is an every-layer fine-grained sigmoid-gated MoE (no dense layers,
    no shared expert) with standard full attention, full-width qk-norm, and
    partial rotary. The universal fields cover hidden/layers/heads/kv/eps/
    rope_theta/ctx/vocab/tie + head_dim (from key_length - critical: head_dim
    (128) != hidden//heads (64), and the full-width qk-norm shape depends on it).
    This adds the MoE block + rotary_dim + the qk-norm flag.

    mlx-lm's minimax SwitchGLU uses ``intermediate_size`` for the experts (there
    are no dense layers), so intermediate_size is the expert FFN width - override
    the universal feed_forward_length with it. ``shared_intermediate_size`` is a
    required ModelArgs field but is unused in the forward (no shared expert), so
    it's supplied as 0 just to satisfy from_dict. The sigmoid correction bias
    (exp_probs_b -> block_sparse_moe.e_score_correction_bias) is kept (not dropped
    like ERNIE).
    """
    arch = "minimax-m2"
    moe = _read_v3_moe(meta, shapes, arch)
    config["num_local_experts"] = moe["n_experts"]
    config["num_experts_per_tok"] = moe["n_used"]
    config["intermediate_size"] = moe["moe_ffn"]   # expert FFN width
    config["shared_intermediate_size"] = 0          # required-but-unused
    config["scoring_func"] = "sigmoid"              # minimax always sigmoid-gates

    # Full-width qk-norm (RMSNorm over head_dim*n_heads): present on every layer.
    config["use_qk_norm"] = _has_tensor(shapes, "blk.0.attn_q_norm.weight")

    # Partial rotary: rotary_dim = rope.dimension_count (64 < head_dim 128).
    config["rotary_dim"] = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")

    # head_dim (128) != hidden//heads (64), so it must have come from key_length;
    # the full-width qk-norm shape (head_dim*n_heads) is wrong without it.
    if "head_dim" not in config:
        raise ValueError(
            "minimax synth: need attention.key_length (head_dim != hidden//heads "
            "for MiniMax-M2). Pass hf_source.")


# minimax-m3 (MiniMax-M3 428B-A23B)

def _synth_minimax_m3(meta, shapes, config: dict) -> None:
    """Synthesize a minimax_m3 config from a 'minimax-m3'-arch GGUF.

    M3 keeps M2's GQA base (partial rotary, head_dim from key_length) but moves
    to a DeepSeek-V3-shaped MoE: ``leading_dense_block_count`` dense layers
    (dense FFN width = the arch feed_forward_length), then sigmoid-gated routed
    experts + a shared expert per layer, with routed weights renormalized and
    scaled by ``expert_weights_scale``. qk-norm is per-head ([head_dim], vs
    M2's full-width) but the flag reads identically from tensor presence. The
    norms arrive gemma-+1-baked (remap unbakes); activation is SwiGLU-OAI
    (ModelArgs defaults alpha=1.702, limit=7.0 - no GGUF KV carries them).

    Field mapping vs the universal read: the universal ``intermediate_size``
    (from feed_forward_length) is the dense width on this arch - it moves to
    ``dense_intermediate_size`` and ``intermediate_size`` becomes the expert
    FFN width, matching mlx-lm minimax_m3.ModelArgs. The shared-expert width
    has no KV; it's read off the first ``ffn_gate_shexp`` tensor.
    """
    arch = "minimax-m3"
    moe = _read_v3_moe(meta, shapes, arch)
    config["num_local_experts"] = moe["n_experts"]
    config["num_experts_per_tok"] = moe["n_used"]
    config["dense_intermediate_size"] = _require(
        config.get("intermediate_size"),
        arch=arch, gguf_field=f"{arch}.feed_forward_length")
    config["intermediate_size"] = moe["moe_ffn"]   # expert FFN width
    config["scoring_func"] = "sigmoid"             # minimax always sigmoid-gates

    # Shared expert width: no KV exists for it - read the first shexp tensor
    # (gguf-py dims order [hidden, shared_intermediate]).
    shexp = next((s for n, s in shapes.items()
                  if n.startswith("blk.") and n.endswith(".ffn_gate_shexp.weight")),
                 None)
    if moe["n_shared"] > 0:
        if shexp is None or len(shexp) != 2:
            raise ValueError(
                f"{arch} synth: expert_shared_count={moe['n_shared']} but no 2-D "
                f"ffn_gate_shexp tensor to size the shared expert (got {shexp}). "
                "Pass hf_source.")
        config["shared_intermediate_size"] = shexp[1]
    else:
        config["shared_intermediate_size"] = 0     # required-but-unused

    # Routed weights are renormalized over the top-k then scaled; the model
    # class hardcodes the renorm (expert_weights_norm=true on every known M3).
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    if scale is not None:
        config["routed_scaling_factor"] = scale

    # Leading dense layers -> the per-layer MLP dispatch list.
    n_dense = _read_int(meta, f"{arch}.leading_dense_block_count") or 0
    n_layers = config["num_hidden_layers"]
    config["mlp_layer_types"] = (
        ["dense"] * n_dense + ["sparse"] * (n_layers - n_dense))

    # Per-head qk-norm: present on every layer.
    config["use_qk_norm"] = _has_tensor(shapes, "blk.0.attn_q_norm.weight")

    # Partial rotary: rotary_dim = rope.dimension_count (64 < head_dim 128).
    config["rotary_dim"] = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")

    # head_dim (128) != hidden//heads (96), so it must have come from key_length.
    if "head_dim" not in config:
        raise ValueError(
            "minimax_m3 synth: need attention.key_length (head_dim != "
            "hidden//heads for MiniMax-M3). Pass hf_source.")

    # MiniMax Sparse Attention: armed by indexer-tensor presence (a native
    # MSA GGUF per llama.cpp PR #24908, or the loader's sidecar merge - both
    # spellings accepted). The `attention.indexer.*` KVs are the PR metadata;
    # a GGUF with inline indexer tensors but no KVs falls back to the
    # released model's constants (4 heads, dim 128, top-16 of 128-blocks,
    # 1 local block).
    idx_layers = sorted({
        int(n.split(".")[1]) for n in shapes
        if n.startswith("blk.")
        and (".indexer.q_proj." in n or ".index_q_proj." in n)})
    has_indexer = bool(idx_layers)
    config["use_sparse_attention"] = has_indexer
    if has_indexer:
        # A layer runs MSA iff it carries the indexer (llama.cpp PR #31192):
        # the MoE layers on M3, every layer on M3.1.
        config["msa_layers"] = idx_layers
        idx = f"{arch}.attention.indexer"
        config["sparse_num_index_heads"] = (
            _read_int(meta, f"{idx}.head_count") or 4)
        config["sparse_index_dim"] = _read_int(meta, f"{idx}.key_length") or 128
        config["sparse_topk_blocks"] = _read_int(meta, f"{idx}.top_k") or 16
        config["sparse_block_size"] = _read_int(meta, f"{idx}.block_size") or 128
        config["sparse_local_block"] = (
            _read_int(meta, f"{idx}.local_blocks") or 1)


# hunyuan-moe (Tencent Hunyuan-A13B)

def _synth_hunyuan(meta, shapes, config: dict) -> None:
    """Synthesize a hunyuan config from a 'hunyuan-moe'-arch GGUF.

    Softmax-gated fine-grained MoE (stacked routed experts -> SwitchGLU) plus a
    per-layer shared expert, with per-head qk-norm and NTK-alpha rope. The
    universal fields cover hidden/layers/heads/kv/eps/rope_theta/ctx/vocab/tie;
    mlx-lm's hunyuan derives head_dim = hidden//heads (no config field). This adds
    the MoE block, the shared expert, the qk-norm/cla/bias flags, and rope_scaling.

    Width bookkeeping (mlx-lm hunyuan): the routed experts use
    ``moe_intermediate_size`` and the shared MLP uses
    ``intermediate_size * num_shared_expert`` - but only the *product* matters for
    the shared MLP, so the whole shared width is folded into intermediate_size
    with num_shared_expert = 1 (the GGUF stores the width, not a count).

    CLA: the llama.cpp hunyuan-moe GGUF materializes k/v on every layer (no
    cross-layer KV sharing in the wire format), so use_cla=False makes mlx-lm
    build k_proj/v_proj on every layer to match. cla_share_factor is a required
    ModelArgs field but is dead when use_cla=False.
    """
    arch = "hunyuan-moe"
    moe = _read_v3_moe(meta, shapes, arch)
    config["num_experts"] = moe["n_experts"]
    config["moe_topk"] = moe["n_used"]
    config["moe_intermediate_size"] = moe["moe_ffn"]   # routed-expert FFN width

    # Shared-expert width -> folded into intermediate_size (num_shared_expert = 1).
    shared_w = _read_int(meta, f"{arch}.expert_shared_feed_forward_length")
    if shared_w is None:
        shexp = shapes.get("blk.0.ffn_gate_shexp.weight")
        shared_w = (shexp[1] if shexp and len(shexp) == 2 else moe["moe_ffn"])
    config["intermediate_size"] = shared_w
    config["num_shared_expert"] = 1
    config["use_mixed_mlp_moe"] = _has_tensor(shapes, "blk.0.ffn_gate_shexp.weight")

    # Per-head qk-norm (RMSNorm over head_dim) + attention bias: tensor-derived.
    config["use_qk_norm"] = _has_tensor(shapes, "blk.0.attn_q_norm.weight")
    config["attention_bias"] = _has_tensor(shapes, "blk.0.attn_q.bias")

    # No cross-layer attention in the GGUF (k/v on every layer) - see docstring.
    config["use_cla"] = False
    config["cla_share_factor"] = 2

    # DynamicNTKAlphaRoPE needs rope_scaling["alpha"]; mlx-lm's effective base is
    # rope_theta * alpha**(d/(d-2)). llama.cpp folds any NTK scaling into freq_base
    # (-> rope_theta) and applies no alpha, so alpha defaults to 1.0 (a no-op that
    # matches the reference); a GGUF carrying an explicit alpha overrides it.
    # __post_init__ also requires factor + type keys. (alpha is the #1 16k-parity
    # check for hunyuan.)
    alpha = _read_float(meta, f"{arch}.rope.scaling.alpha")
    config["rope_scaling"] = {
        "alpha": alpha if alpha is not None else 1.0,
        "factor": 1.0,
        "type": "dynamic",
    }


# hy_v3 (Tencent Hy3 299B-A21B)

def _synth_hy_v3(meta, shapes, config: dict) -> None:
    """Synthesize a hy_v3 config from a 'hy_v3'-arch GGUF (llama.cpp PR #25395).

    Sigmoid-gated fine-grained MoE (192 experts top-8) with a selection-only
    expert bias, top-k renorm x router_scaling_factor, one ungated shared
    expert, and a single leading dense layer. The universal fields cover
    hidden/layers/heads/kv/eps/ctx/vocab/tie (num_hidden_layers already
    excludes the NextN/MTP block via nextn_predict_layers), and the universal
    ``intermediate_size`` (feed_forward_length) is the dense-layer width -
    matching hy_v3.ModelArgs, where the routed/shared expert width is the
    separate ``expert_hidden_dim``.

    first_k_dense_replace has no GGUF KV: derived from tensor presence (the
    leading blocks with no ffn_gate_inp router). num_shared_experts likewise
    has no count KV: expert_shared_feed_forward_length / expert width (the
    converter writes width x count; every known Hy3 config uses 1).

    enable_lm_head_fp32 (true in the HF config) is pinned off: the kquant
    matmul kernels take bf16/f16 activations, and llama.cpp - the 16k-parity
    oracle for this family - also runs its LM head in the compute dtype.
    """
    arch = "hy_v3"
    moe = _read_v3_moe(meta, shapes, arch)
    config["num_experts"] = moe["n_experts"]
    config["num_experts_per_tok"] = moe["n_used"]
    config["expert_hidden_dim"] = moe["moe_ffn"]

    _require(config.get("intermediate_size"),
             arch=arch, gguf_field=f"{arch}.feed_forward_length")

    # head_dim (128) != hidden//heads (64): key_length must have been present.
    if "head_dim" not in config:
        raise ValueError(
            "hy_v3 synth: need attention.key_length (head_dim != "
            "hidden//heads for Hy3). Pass hf_source.")

    # Shared experts: width KV / expert width -> count (no count KV).
    shared_w = _read_int(meta, f"{arch}.expert_shared_feed_forward_length")
    if shared_w is None:
        shexp = next((s for n, s in shapes.items()
                      if n.endswith(".ffn_gate_shexp.weight")), None)
        shared_w = shexp[1] if shexp is not None and len(shexp) == 2 else 0
    config["num_shared_experts"] = (
        shared_w // moe["moe_ffn"] if shared_w else 0)

    # Leading dense layers: no KV - the first block with a router ends the run.
    n_layers = config["num_hidden_layers"]
    n_dense = 0
    while (n_dense < n_layers
           and not _has_tensor(shapes, f"blk.{n_dense}.ffn_gate_inp.weight")):
        n_dense += 1
    config["first_k_dense_replace"] = n_dense

    config["router_scaling_factor"] = (
        _read_float(meta, f"{arch}.expert_weights_scale") or 1.0)
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["route_norm"] = True if norm is None else norm
    # expert_gating_func: 1 = softmax, 2 = sigmoid; absent means sigmoid for
    # this arch (llama.cpp defaults it; the converter writes SIGMOID).
    gating = _read_int(meta, f"{arch}.expert_gating_func")
    config["moe_router_use_sigmoid"] = gating != 1
    config["qk_norm"] = _has_tensor(shapes, "blk.0.attn_q_norm.weight")
    # The selection bias is stored suffix-less on Hy3 GGUFs (see remap block).
    config["moe_router_enable_expert_bias"] = (
        _has_tensor(shapes, f"blk.{n_dense}.exp_probs_b")
        or _has_tensor(shapes, f"blk.{n_dense}.exp_probs_b.bias"))

    # NextN depth (universal fields put it in mtp_num_hidden_layers); the
    # vendored sanitize strips model.layers.{trunk+i} using this count.
    config["num_nextn_predict_layers"] = config.get("mtp_num_hidden_layers", 0)
    config["enable_lm_head_fp32"] = False

    # Plain rope (theta 11.16M on Hy3). A yarn/linear rope.scaling.type in the
    # KV is translated for initialize_rope - long-context (1M) conversions may
    # carry one.
    rope_parameters = {
        "rope_theta": _require(config.get("rope_theta"),
                               arch=arch, gguf_field=f"{arch}.rope.freq_base"),
        "rope_type": "default",
    }
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type in ("yarn", "linear"):
        rope_parameters["rope_type"] = scaling_type
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor:
            rope_parameters["factor"] = factor
        orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig:
            rope_parameters["original_max_position_embeddings"] = orig
    config["rope_parameters"] = rope_parameters


# muse-glimmer (Meta Muse Glimmer 30B)

def _synth_muse_glimmer(meta, shapes, config: dict) -> None:
    """Synthesize a muse_glimmer config from a 'muse-glimmer'-arch GGUF.

    The universal fields cover hidden/layers/heads/kv/ffn/ctx/eps/head_dim/
    rope_theta/tie/vocab. This adds the per-layer sliding/full schedule, the
    logit scale + softcap, and the second norm epsilon.

    ``post_norm_eps`` (post-attention and post-FFN norms only) is not in the
    GGUF: llama.cpp hardcodes 1e-8 (muse-glimmer.cpp:68) and the HF
    text_config carries the same value. Pinned here, in both those terms, so a
    future variant that changes it is caught by the parity gate rather than
    silently mis-normed.
    """
    arch = "muse-glimmer"
    n_layers = config["num_hidden_layers"]

    config["sliding_window"] = _require(
        _read_int(meta, f"{arch}.attention.sliding_window"),
        arch=arch, gguf_field=f"{arch}.attention.sliding_window")

    # Per-layer schedule: 1 = sliding (and rope'd), 0 = full (and NoPE). The KV
    # is a per-layer bool array on every known conversion; llama.cpp also
    # accepts a scalar period (set_swa_pattern: layer is full when
    # (i + 1) % period == 0), so honour that form too.
    key = f"{arch}.attention.sliding_window_pattern"
    if _array_len(meta, key) == 1:
        period = _require(_read_int(meta, key), arch=arch, gguf_field=key)
        pattern = [(i + 1) % period != 0 for i in range(n_layers)]
    else:
        pattern = _read_bool_array(meta, key)
        if pattern is None:
            # llama.cpp's default period when the key is absent entirely.
            pattern = [(i + 1) % 4 != 0 for i in range(n_layers)]
        elif len(pattern) != n_layers:
            raise ValueError(
                f"muse-glimmer synth: {key} has {len(pattern)} entries for "
                f"{n_layers} layers")
    config["layer_types"] = [
        "sliding_attention" if v else "full_attention" for v in pattern]

    config["output_multiplier"] = _require(
        _read_float(meta, f"{arch}.logit_scale"),
        arch=arch, gguf_field=f"{arch}.logit_scale")
    # llama.cpp reads the softcap as optional and leaves it 0 (disabled) when
    # absent; the converter always writes 20.0.
    config["final_logit_softcapping"] = (
        _read_float(meta, f"{arch}.final_logit_softcapping") or 0.0)
    config["post_norm_eps"] = 1e-8

    config["rope_parameters"] = {
        "rope_theta": _require(config.get("rope_theta"),
                               arch=arch, gguf_field=f"{arch}.rope.freq_base"),
        "rope_type": "default",
    }


# muse-spark (Meta Muse Spark Open 816B-A42B)

def _synth_muse_spark(meta, shapes, config: dict) -> None:
    """Synthesize a muse_spark config from a 'muse-spark'-arch GGUF.

    The universal fields cover hidden/layers/heads/kv/ctx/eps/head_dim/tie/
    vocab. This adds the per-layer sliding/full schedule, the sliding rope
    base, the post-norm epsilon, the logit scale and softcap, and the latent
    MoE. llama.cpp reads every one of these keys as required, so a missing
    key fails here too. ``feed_forward_length`` is unused: every layer
    routes.
    """
    arch = "muse-spark"
    n_layers = config["num_hidden_layers"]

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    _require(config.get("rms_norm_eps"), arch=arch,
             gguf_field=f"{arch}.attention.layer_norm_rms_epsilon")
    config["post_norm_eps"] = req(_read_float, "post_norm_epsilon")
    config["sliding_window"] = req(_read_int, "attention.sliding_window")

    key = "attention.sliding_window_pattern"
    pattern = req(_read_bool_array, key)
    if len(pattern) != n_layers:
        raise ValueError(
            f"muse-spark synth: {arch}.{key} has {len(pattern)} entries for "
            f"{n_layers} layers")
    config["layer_types"] = [
        "sliding_attention" if v else "full_attention" for v in pattern]

    # Only the sliding layers rotate, at the sliding base.
    theta = req(_read_float, "rope.freq_base_swa")
    config["rope_theta"] = theta
    config["rope_parameters"] = {"rope_theta": theta, "rope_type": "default"}

    config["output_multiplier"] = req(_read_float, "logit_scale")
    config["final_logit_softcapping"] = req(
        _read_float, "final_logit_softcapping")

    v3 = _read_v3_moe(meta, shapes, arch)
    if not v3["sigmoid"]:
        raise NotImplementedError(
            f"muse-spark synth: {arch}.expert_gating_func is not 2 (sigmoid). "
            "The Muse Spark converter always writes sigmoid.")
    if v3["n_shared"]:
        raise NotImplementedError(
            "muse-spark synth: the GGUF declares shared experts, which "
            "Muse Spark does not have.")
    config["num_experts"] = v3["n_experts"]
    config["num_experts_per_tok"] = v3["n_used"]
    config["moe_intermediate_size"] = v3["moe_ffn"]
    config["moe_latent_size"] = req(_read_int, "moe_latent_size")
    config["routed_scaling_factor"] = req(_read_float, "expert_weights_scale")
    config["norm_topk_prob"] = req(_read_bool, "expert_weights_norm")


# k2-horizon (IFM K2 Horizon, dense and MoVA)

# llama.cpp's expert_gating_func values that K2 Horizon accepts.
_K2_HORIZON_SCORING = {1: "softmax", 2: "sigmoid"}


def _synth_k2_horizon(meta, shapes, config: dict) -> None:
    """Synthesize a k2_horizon config from a 'k2-horizon'-arch GGUF.

    The universal fields cover hidden/layers/heads/kv/ffn/ctx/eps/head_dim/
    tie/vocab. This adds the norm groups, the rope dims, the optional output
    gate and Q/K norm (from tensor presence), and the MoE and MoVA routing.
    The defaults follow llama.cpp's loader: 0 norm groups means 1, a shared
    width of 0 means ``n_ff_exp * n_shared``, an unset gating function means
    sigmoid, and the routing norm and scale are read only when the model
    has FFN experts. A layer routes when it is at or after
    ``leading_dense_block_count``; llama.cpp ignores ``moe_every_n_layers``.
    """
    arch = "k2-horizon"

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    _require(config.get("rms_norm_eps"), arch=arch,
             gguf_field=f"{arch}.attention.layer_norm_rms_epsilon")
    head_dim = req(_read_int, "attention.key_length")
    value_length = _read_int(meta, f"{arch}.attention.value_length")
    if value_length is not None and value_length != head_dim:
        raise NotImplementedError(
            f"k2-horizon synth: value_length {value_length} differs from "
            f"key_length {head_dim}; llama.cpp asserts they match.")
    config["head_dim"] = head_dim
    config["norm_groups"] = _read_int(
        meta, f"{arch}.attention.group_norm_groups") or 1
    rope_dim = _read_int(meta, f"{arch}.rope.dimension_count")
    if rope_dim is not None and rope_dim != head_dim:
        config["rope_dim"] = rope_dim
    config.setdefault("intermediate_size", 0)

    config["attn_output_gate"] = _has_tensor(shapes, "blk.0.attn_gate.weight")
    config["qk_norm"] = _has_tensor(shapes, "blk.0.attn_q_norm.weight")

    n_experts = _read_int(meta, f"{arch}.expert_count") or 0
    gating = _read_int(meta, f"{arch}.expert_gating_func") or 0
    if n_experts > 0:
        n_ff_exp = req(_first_or_scalar, "expert_feed_forward_length")
        n_shared = _read_int(meta, f"{arch}.expert_shared_count") or 0
        n_ff_shexp = _read_int(
            meta, f"{arch}.expert_shared_feed_forward_length") or 0
        if n_shared and not n_ff_shexp:
            n_ff_shexp = n_ff_exp * n_shared
        config["num_experts"] = n_experts
        config["num_experts_per_tok"] = req(_read_int, "expert_used_count")
        config["moe_intermediate_size"] = n_ff_exp
        config["shared_expert_intermediate_size"] = (
            n_ff_shexp if n_shared else 0)
        config["first_k_dense_replace"] = _read_int(
            meta, f"{arch}.leading_dense_block_count") or 0
        config["routed_scaling_factor"] = _read_float(
            meta, f"{arch}.expert_weights_scale") or 0.0
        config["norm_topk_prob"] = bool(
            _read_bool(meta, f"{arch}.expert_weights_norm"))
        gating = gating or 2

    n_values = _read_int(meta, f"{arch}.attention.value_expert_count") or 0
    n_values_used = _read_int(
        meta, f"{arch}.attention.value_expert_used_count") or 0
    if n_values > 0:
        if not 0 < n_values_used <= n_values:
            raise ValueError(
                f"k2-horizon synth: {n_values_used} value experts used of "
                f"{n_values}; llama.cpp needs 0 < used <= count.")
        config["num_value_experts"] = n_values
        config["num_value_experts_per_tok"] = n_values_used
    elif n_values_used:
        raise ValueError(
            "k2-horizon synth: value_expert_used_count is set without "
            "value_expert_count.")

    if n_experts > 0 or n_values > 0:
        scoring = _K2_HORIZON_SCORING.get(gating)
        if scoring is None:
            raise NotImplementedError(
                f"k2-horizon synth: {arch}.expert_gating_func {gating} is not "
                "softmax (1) or sigmoid (2).")
        config["scoring_func"] = scoring


# beam (Reflection Beam-1.0 501B-A23B)

def _synth_beam(meta, shapes, config: dict) -> None:
    """Synthesize a beam config from a 'beam'-arch GGUF.

    The universal fields cover hidden/layers/heads/kv/ffn/ctx/eps/head_dim/
    rope_theta/tie/vocab. This adds the per-layer sliding/full schedule, the
    NoPE query scale, the leading dense layers, the grouped sigmoid MoE and
    the softcap. Defaults and refusals follow llama.cpp's beam loader: an
    absent temperature scale/length means 0.1/2048, an absent softcap means
    none, and an absent group count means one group.
    """
    arch = "beam"
    n_layers = config["num_hidden_layers"]

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    _require(config.get("rms_norm_eps"), arch=arch,
             gguf_field=f"{arch}.attention.layer_norm_rms_epsilon")

    window = req(_read_int, "attention.sliding_window")
    if window <= 0:
        raise ValueError("beam synth: attention.sliding_window must be positive")
    config["sliding_window"] = window
    key = "attention.sliding_window_pattern"
    pattern = req(_read_bool_array, key)
    if len(pattern) != n_layers:
        raise ValueError(
            f"beam synth: {arch}.{key} has {len(pattern)} entries for "
            f"{n_layers} layers")
    if not any(pattern):
        raise ValueError(f"beam synth: {arch}.{key} has no sliding layer")
    config["layer_types"] = [
        "sliding_attention" if v else "full_attention" for v in pattern]

    # Only the sliding layers rotate. Their base falls back to the main one.
    theta = _read_float(meta, f"{arch}.rope.freq_base_swa")
    if theta is None:
        theta = req(_read_float, "rope.freq_base")
    config["rope_theta"] = theta
    config["rope_parameters"] = {"rope_theta": theta, "rope_type": "default"}

    temp_scale = _read_float(meta, f"{arch}.attention.temperature_scale")
    temp_length = _read_int(meta, f"{arch}.attention.temperature_length")
    temp_scale = 0.1 if temp_scale is None else temp_scale
    temp_length = 2048 if temp_length is None else temp_length
    if temp_scale == 0.0:
        raise ValueError(
            "beam synth: attention.temperature_scale must be nonzero")
    if temp_length <= 0:
        raise ValueError(
            "beam synth: attention.temperature_length must be positive")
    config["attn_temperature_scale"] = temp_scale
    config["attn_temperature_length"] = temp_length

    n_dense = req(_read_int, "leading_dense_block_count")
    if n_dense > n_layers:
        raise ValueError(
            f"beam synth: leading_dense_block_count {n_dense} exceeds the "
            f"{n_layers} layers")
    config["first_k_dense_replace"] = n_dense

    gating = _read_int(meta, f"{arch}.expert_gating_func")
    if gating not in (None, 0, 2):
        raise NotImplementedError(
            f"beam synth: {arch}.expert_gating_func {gating} is not 2 "
            "(sigmoid). The Beam converter always writes sigmoid.")
    if _read_int(meta, f"{arch}.expert_shared_count"):
        raise NotImplementedError(
            "beam synth: the GGUF declares shared experts, which Beam does "
            "not have.")

    # A scalar or a per-layer array (llama.cpp's get_key_or_arr). The dense
    # layers may carry 0; the routed layers must agree.
    widths = req(_read_int_array, "expert_feed_forward_length")
    if len(widths) == 1:
        moe_ffn = widths[0]
    elif len(widths) == n_layers:
        routed = set(widths[n_dense:])
        if len(routed) != 1:
            raise ValueError(
                f"beam synth: non-uniform expert_feed_forward_length "
                f"{sorted(routed)} across the MoE layers")
        moe_ffn = routed.pop()
    else:
        raise ValueError(
            f"beam synth: expert_feed_forward_length has {len(widths)} "
            f"entries for {n_layers} layers")

    n_experts = req(_read_int, "expert_count")
    n_group = _read_int(meta, f"{arch}.expert_group_count") or 1
    topk_group = _read_int(meta, f"{arch}.expert_group_used_count") or 1
    if n_group > 1:
        if n_experts % n_group:
            raise ValueError(
                f"beam synth: {n_experts} experts do not split into "
                f"{n_group} groups")
        if not 0 < topk_group < n_group:
            raise ValueError(
                f"beam synth: expert_group_used_count {topk_group} must be "
                f"in 1..{n_group - 1}")
    else:
        n_group = topk_group = 1
    config["num_experts"] = n_experts
    config["num_experts_per_tok"] = req(_read_int, "expert_used_count")
    config["moe_intermediate_size"] = moe_ffn
    config["n_group"] = n_group
    config["topk_group"] = topk_group
    config["routed_scaling_factor"] = req(_read_float, "expert_weights_scale")
    config["norm_topk_prob"] = req(_read_bool, "expert_weights_norm")
    config["final_logit_softcapping"] = (
        _read_float(meta, f"{arch}.final_logit_softcapping") or 0.0)


# flint (RecursiveSI Flint)

def _synth_flint(meta, shapes, config: dict) -> None:
    """Synthesize a flint config from a 'flint'-arch GGUF.

    The universal fields cover hidden/layers/heads/kv/ffn/ctx/eps/rope_theta/
    tie/vocab. This adds the per-layer sliding/full schedule, the leading
    dense layers and the sigmoid MoE with its shared expert. llama.cpp's
    flint graph rotates the layers that ``rope_pattern`` marks with the main
    ``rope.freq_base``. The model class rotates the sliding layers, so the
    two patterns must agree. A shared width of 0 means
    ``n_ff_exp * n_shared``, and an absent weight scale means none.
    """
    arch = "flint"
    n_layers = config["num_hidden_layers"]

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    _require(config.get("rms_norm_eps"), arch=arch,
             gguf_field=f"{arch}.attention.layer_norm_rms_epsilon")
    head_dim = req(_read_int, "attention.key_length")
    value_length = _read_int(meta, f"{arch}.attention.value_length")
    if value_length is not None and value_length != head_dim:
        raise NotImplementedError(
            f"flint synth: value_length {value_length} differs from "
            f"key_length {head_dim}; llama.cpp asserts they match.")
    config["head_dim"] = head_dim

    window = req(_read_int, "attention.sliding_window")
    if window <= 0:
        raise ValueError("flint synth: attention.sliding_window must be positive")
    config["sliding_window"] = window
    swa = req(_read_bool_array, "attention.sliding_window_pattern")
    rope = req(_read_bool_array, "attention.rope_pattern")
    for key, pattern in (("attention.sliding_window_pattern", swa),
                         ("attention.rope_pattern", rope)):
        if len(pattern) != n_layers:
            raise ValueError(
                f"flint synth: {arch}.{key} has {len(pattern)} entries for "
                f"{n_layers} layers")
    if list(swa) != list(rope):
        raise NotImplementedError(
            "flint synth: attention.rope_pattern differs from "
            "attention.sliding_window_pattern; the model class rotates "
            "exactly the sliding layers.")
    config["layer_types"] = [
        "sliding_attention" if v else "full_attention" for v in swa]
    theta = req(_read_float, "rope.freq_base")
    config["rope_theta"] = theta
    config["rope_parameters"] = {"rope_theta": theta, "rope_type": "default"}

    n_dense = req(_read_int, "leading_dense_block_count")
    if n_dense > n_layers:
        raise ValueError(
            f"flint synth: leading_dense_block_count {n_dense} exceeds the "
            f"{n_layers} layers")
    config["first_k_dense_replace"] = n_dense

    gating = _read_int(meta, f"{arch}.expert_gating_func")
    if gating != 2:
        raise NotImplementedError(
            f"flint synth: {arch}.expert_gating_func {gating} is not 2 "
            "(sigmoid).")
    n_ff_exp = req(_first_or_scalar, "expert_feed_forward_length")
    n_shared = req(_read_int, "expert_shared_count")
    n_ff_shexp = _read_int(
        meta, f"{arch}.expert_shared_feed_forward_length") or 0
    if n_shared and not n_ff_shexp:
        n_ff_shexp = n_ff_exp * n_shared
    config["num_experts"] = req(_read_int, "expert_count")
    config["num_experts_per_tok"] = req(_read_int, "expert_used_count")
    config["moe_intermediate_size"] = n_ff_exp
    config["shared_expert_intermediate_size"] = n_ff_shexp if n_shared else 0
    config["routed_scaling_factor"] = _read_float(
        meta, f"{arch}.expert_weights_scale") or 0.0
    config["norm_topk_prob"] = req(_read_bool, "expert_weights_norm")
    config["router_bias"] = _has_tensor(
        shapes, f"blk.{n_dense}.exp_probs_b.bias")


# inkling2 (Thinking Machines Inkling 2, both GGUF layouts)

def inkling2_loop_layer(visit: int, start: int, end: int, passes: int) -> int:
    """The physical layer that loop visit ``visit`` runs, in execution
    order: the prelude, ``passes`` runs of the core, then the coda."""
    core = end - start
    if visit < start:
        return visit
    if visit < start + passes * core:
        return start + (visit - start) % core
    return visit - (passes - 1) * core


def _synth_inkling2(meta, shapes, config: dict) -> None:
    """Synthesize an inkling2 config from an 'inkling2' or 'inkling2_loop'
    GGUF.

    The two layouts hold the same model. Unsloth's looped layout
    ('inkling2') writes one block per layer visit in execution order
    (``block_count`` and the per-layer arrays cover every visit) with keys
    ``num_loops``, ``loop.core_start`` and ``loop.core_end``. llama.cpp
    mainline ('inkling2_loop') writes the physical layers with
    ``loop.count``, ``loop.start``, ``loop.end`` and ``loop.varying``. A
    plain 'inkling2' file with no loop keys runs one pass. Refusals follow
    llama.cpp's inkling2 and inkling2_loop loaders.
    """
    arch = _read_string(meta, "general.architecture")

    def key(name):
        return f"{arch}.{name}"

    def req(read, name):
        return _require(read(meta, key(name)), arch=arch, gguf_field=key(name))

    blocks = req(_read_int, "block_count")
    if arch == "inkling2_loop":
        start = req(_read_int, "loop.start")
        end = req(_read_int, "loop.end")
        passes = req(_read_int, "loop.count")
        varying = bool(_read_bool(meta, key("loop.varying")))
        phys = blocks
    else:
        passes = _read_int(meta, key("num_loops")) or 1
        varying = False
        start = _read_int(meta, key("loop.core_start")) or 0
        end = _read_int(meta, key("loop.core_end")) or 0
        phys = blocks - (passes - 1) * (end - start) if passes > 1 else blocks
    if varying:
        raise NotImplementedError(
            "inkling2: this GGUF has a variable loop count (loop.varying); "
            "gmlx runs fixed-pass loops only.")
    block_size = req(_read_int, "attn_res.block_size")
    if passes > 1:
        gate_rank = req(_read_int, "loop.gate_rank")
        if (not gate_rank or not start or start >= end or end > phys
                or start % block_size or end % block_size):
            raise ValueError(
                f"inkling2 synth: invalid loop core [{start}, {end}) with "
                f"block size {block_size}, {passes} passes or gate rank "
                f"{gate_rank} for {phys} layers")
        config["loop"] = {"start": start, "end": end, "passes": passes,
                          "gate_rank": gate_rank}
        n_visits = phys + (passes - 1) * (end - start)
        visits = [inkling2_loop_layer(v, start, end, passes)
                  for v in range(n_visits)]
    else:
        config["loop"] = None
        visits = list(range(phys))
    config["num_hidden_layers"] = phys
    config["layer_visits"] = visits
    looped_layout = arch == "inkling2" and passes > 1

    def per_layer(read, name):
        """A per-layer array cut to the physical layers. The looped layout
        stores it per visit; each visit must agree with its layer."""
        values = req(read, name)
        if looped_layout:
            if len(values) != len(visits):
                raise ValueError(
                    f"inkling2 synth: {key(name)} has {len(values)} entries "
                    f"for {len(visits)} layer visits")
            out = [None] * phys
            for v, p in enumerate(visits):
                if out[p] is None:
                    out[p] = values[v]
                elif out[p] != values[v]:
                    raise ValueError(
                        f"inkling2 synth: {key(name)} differs between "
                        f"visits of layer {p}")
            return out
        if len(values) != phys:
            raise ValueError(
                f"inkling2 synth: {key(name)} has {len(values)} entries for "
                f"{phys} layers")
        return list(values)

    def uniform(values, name):
        if len(set(values)) != 1:
            raise NotImplementedError(
                f"inkling2 synth: {key(name)} varies by layer "
                f"({sorted(set(values))}); gmlx supports one value")
        return values[0]

    def scalar_or_layers(name):
        values = req(_read_int_array, name)
        if len(values) == 1:
            return values[0]
        return uniform(per_layer(_read_int_array, name), name)

    n_heads = scalar_or_layers("attention.head_count")
    n_kv = scalar_or_layers("attention.head_count_kv")
    if not n_kv or n_heads % n_kv:
        raise ValueError(
            "inkling2: invalid attention or expert dimensions")
    config["num_attention_heads"] = n_heads
    config["num_key_value_heads"] = n_kv
    head_dim = req(_read_int, "attention.key_length")
    if _read_int(meta, key("attention.value_length")) not in (None, head_dim):
        raise ValueError("inkling2: invalid attention or expert dimensions")
    for name in ("attention.key_length_swa", "attention.value_length_swa"):
        v = _read_int(meta, key(name))
        if v is not None and v != head_dim:
            raise NotImplementedError(
                f"inkling2 synth: {key(name)} {v} differs from the full "
                f"layers' {head_dim}")
    config["head_dim"] = head_dim

    swa = per_layer(_read_bool_array, "attention.sliding_window_pattern")
    config["layer_types"] = ["sliding_attention" if s else "full_attention"
                             for s in swa]
    window = req(_read_int, "attention.sliding_window")
    rel_len = req(_read_int, "attention.relative_length")
    extent = req(_read_int, "attention.relative_extent")
    l_cache = req(_read_int, "shortconv.l_cache")
    floor = req(_read_int, "attention.log_scale_floor")
    if (not rel_len or not extent or not window or not block_size
            or not floor or l_cache < 2 or l_cache > 64):
        raise ValueError(
            "inkling2: invalid dimensions, vocabulary, or layer pattern")
    config["sliding_window"] = window
    config["rel_length"] = rel_len
    config["rel_extent"] = extent
    config["attn_res_block_size"] = block_size
    config["conv_L_cache"] = l_cache
    config["log_scale_floor"] = floor

    def positive(value):
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(
                "inkling2: normalization, clipping and scaling parameters "
                "must be finite and positive")
        return float(value)

    def read_float(name):
        return _read_float(meta, key(name))

    config["rms_norm_eps"] = positive(
        read_float("attention.layer_norm_rms_epsilon"))
    config["qk_clip"] = positive(read_float("attention.qk_clip"))
    config["rel_clip"] = positive(read_float("attention.relative_clip"))
    config["situ_beta"] = positive(read_float("activation.situ_beta"))
    config["situ_linear_beta"] = positive(
        read_float("activation.situ_linear_beta"))
    alpha = req(_read_float, "attention.log_scale_alpha")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("inkling2: invalid logarithmic scale")
    config["log_scale_alpha"] = float(alpha)

    padded = req(_read_int, "vocab_size")
    unpadded = req(_read_int, "vocab_size_unpadded")
    if not unpadded or unpadded > padded:
        raise ValueError(
            "inkling2: invalid dimensions, vocabulary, or layer pattern")
    n_tokens = _array_len(meta, "tokenizer.ggml.tokens")
    if n_tokens is not None and n_tokens != unpadded:
        raise ValueError(
            f"inkling2: tokenizer size {n_tokens} must equal the unpadded "
            f"vocabulary size {unpadded}")
    config["vocab_size"] = padded
    config["unpadded_vocab_size"] = unpadded

    n_experts = req(_read_int, "expert_count")
    n_used = scalar_or_layers("expert_used_count")
    ff_exp = scalar_or_layers("expert_feed_forward_length")
    if not n_used or n_used > n_experts or not ff_exp:
        raise ValueError(
            "inkling2: invalid attention or expert dimensions")
    config["num_experts"] = n_experts
    config["num_experts_per_tok"] = n_used
    config["moe_intermediate_size"] = ff_exp
    config["expert_weights_scale"] = float(
        read_float("expert_weights_scale") or 1.0)
    config["use_gate_bias"] = _has_tensor(shapes, "blk.0.exp_probs_b.bias")
    config["final_logit_softcapping"] = float(
        read_float("final_logit_softcapping") or 0.0)
    config["tie_word_embeddings"] = False
    config.pop("rope_theta", None)


# ricursive (Ricursive Ripple)

def _synth_ricursive(meta, shapes, config: dict) -> None:
    """Synthesize a ricursive config from a 'ricursive'-arch GGUF.

    The universal fields cover hidden/layers/heads/kv/ffn/ctx/eps/tie/vocab.
    This adds what llama.cpp's ``load_arch_hparams`` reads: the sliding/full
    schedule (an array per layer, a scalar period, or period 5 when absent),
    the optional rope pattern that must equal it, the sliding layers' rope
    base, the embedding scale, the per-layer SwiGLU clamp, and the gate and
    value residual switches, which follow tensor presence in every layer or
    none.
    """
    arch = "ricursive"
    n_layers = config["num_hidden_layers"]

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    _require(config.get("rms_norm_eps"), arch=arch,
             gguf_field=f"{arch}.attention.layer_norm_rms_epsilon")
    head_dim = req(_read_int, "attention.key_length")
    value_length = _read_int(meta, f"{arch}.attention.value_length")
    if value_length is not None and value_length != head_dim:
        raise NotImplementedError(
            f"ricursive synth: value_length {value_length} differs from "
            f"key_length {head_dim}; llama.cpp refuses that.")
    config["head_dim"] = head_dim

    window = req(_read_int, "attention.sliding_window")
    if window <= 0:
        raise ValueError(
            "ricursive synth: attention.sliding_window must be positive")
    config["sliding_window"] = window

    key = f"{arch}.attention.sliding_window_pattern"
    n_pattern = _array_len(meta, key)
    if n_pattern is None:
        period = 5
    elif n_pattern == 1 and n_layers != 1:
        period = int(_read_int(meta, key))
    else:
        period = None
    if period is None:
        swa = _read_bool_array(meta, key)
        if len(swa) != n_layers:
            raise ValueError(
                f"ricursive synth: {key} has {len(swa)} entries for "
                f"{n_layers} layers")
    else:
        swa = [period == 0 or i % period < period - 1
               for i in range(n_layers)]
    if not any(swa):
        raise NotImplementedError(
            "ricursive synth: no sliding-window layer, so no layer would "
            "carry a position; llama.cpp refuses that.")

    rope = _read_bool_array(meta, f"{arch}.attention.rope_pattern")
    if rope is not None:
        if len(rope) == 1:
            rope = rope * n_layers
        if list(rope) != list(swa):
            raise NotImplementedError(
                "ricursive synth: attention.rope_pattern differs from "
                "attention.sliding_window_pattern; llama.cpp rotates exactly "
                "the sliding layers.")
    config["layer_types"] = [
        "sliding_attention" if v else "full_attention" for v in swa]

    # Only the sliding layers rotate, with the sliding base when present.
    theta = _read_float(meta, f"{arch}.rope.freq_base_swa")
    if theta is None:
        theta = req(_read_float, "rope.freq_base")
    config["rope_theta"] = theta
    config["rope_parameters"] = {"rope_theta": theta, "rope_type": "default"}

    scale = _read_float(meta, f"{arch}.embedding_scale")
    config["embedding_scale"] = 1.0 if scale is None else scale

    clamps = _read_float_array(meta, f"{arch}.swiglu_clamp") or [0.0]
    if len(clamps) == 1:
        clamps = clamps * n_layers
    if len(clamps) < n_layers:
        raise ValueError(
            f"ricursive synth: {arch}.swiglu_clamp has {len(clamps)} entries "
            f"for {n_layers} layers")
    clamps = [float(c) for c in clamps[:n_layers]]
    if any(not math.isfinite(c) or c < 0 for c in clamps):
        raise ValueError(
            f"ricursive synth: {arch}.swiglu_clamp must be finite and "
            f"non-negative, got {clamps}")
    config["swiglu_limits"] = clamps

    for flag, tensor in (("use_gated_attention", "attn_gate.weight"),
                         ("use_valres", "attn_vres_lambda.weight")):
        present = [_has_tensor(shapes, f"blk.{i}.{tensor}")
                   for i in range(n_layers)]
        if any(present) and not all(present):
            raise ValueError(
                f"ricursive synth: {tensor} must be present in all layers "
                f"or in none (layers 0 and "
                f"{present.index(not present[0])} differ)")
        config[flag] = all(present)


# lfm3 (Liquid AI LFM3)

# The speaking checkpoints (Omni, Audio) are trained to this context. Their
# GGUFs carry the text backbone's larger context_length and a named `tts`
# chat template.
LFM3_SPEECH_CONTEXT = 32768


def lfm3_context_cap(kv) -> int | None:
    """The context cap of an LFM3 GGUF, from its header KV, or None when it
    has none. A decision model is capped at its state cap. A file with a
    named ``tts`` chat template is a speaking checkpoint, which is capped
    at ``LFM3_SPEECH_CONTEXT``."""
    from .decision import DECISION_STATE_CAP, decision_header

    if decision_header(kv):
        return DECISION_STATE_CAP
    names = _read_str_array(kv, "tokenizer.chat_templates") or ()
    return LFM3_SPEECH_CONTEXT if "tts" in names else None


def trained_context_cap(kv) -> int | None:
    """The cap gmlx sets under a GGUF's trained context, from its header
    KV, or None when the file has none. Every reader of the trained
    context applies it: the synthesized config, the serve capacity and
    the pull catalog."""
    if _read_string(kv, "general.architecture") == "lfm3":
        return lfm3_context_cap(kv)
    return None


def _synth_lfm3(meta, shapes, config: dict) -> None:
    """Synthesize an lfm3 config from an 'lfm3'-arch GGUF.

    The universal fields cover hidden/layers/heads/ffn/ctx/eps/head_dim/
    rope_theta/tie/vocab. This adds the per-layer operator schedule, the
    sliding window and its rope base, and the short-convolution width.
    Refusals follow llama.cpp's lfm3 loader. A layer with no KV heads is a
    short convolution; of the rest, ``sliding_window_pattern`` marks the
    sliding ones. The full layers' partial rotation is in the
    ``rope_freqs`` tensor, which the loader applies after the build.
    """
    arch = "lfm3"
    n_layers = config["num_hidden_layers"]

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    if _read_bool(meta, f"{arch}.attention.causal") is False:
        # A d1 decision model. Only the decision forward runs it.
        config["decision"] = True

    _require(config.get("rms_norm_eps"), arch=arch,
             gguf_field=f"{arch}.attention.layer_norm_rms_epsilon")
    head_dim = req(_read_int, "attention.key_length")
    value_length = _read_int(meta, f"{arch}.attention.value_length")
    if value_length is not None and value_length != head_dim:
        raise NotImplementedError(
            f"lfm3 synth: value_length {value_length} differs from "
            f"key_length {head_dim}; llama.cpp requires them equal.")
    config["head_dim"] = head_dim

    key = "attention.head_count_kv"
    kv_heads = req(_read_int_array, key)
    if len(kv_heads) != n_layers:
        raise ValueError(
            f"lfm3 synth: {arch}.{key} has {len(kv_heads)} entries for "
            f"{n_layers} layers")
    attn_kv = {int(v) for v in kv_heads if v}
    if len(attn_kv) != 1:
        raise ValueError(
            f"lfm3 synth: {arch}.{key} must give one KV head count for "
            f"every attention layer, got {sorted(attn_kv)}")
    config["num_key_value_heads"] = attn_kv.pop()

    key = "attention.sliding_window_pattern"
    swa = req(_read_bool_array, key)
    if len(swa) != n_layers:
        raise ValueError(
            f"lfm3 synth: {arch}.{key} has {len(swa)} entries for "
            f"{n_layers} layers")
    if not any(swa):
        raise ValueError("lfm3 synth: LFM3 requires sliding window "
                         "attention layers")
    types = []
    for i, (heads, sliding) in enumerate(zip(kv_heads, swa)):
        if not heads:
            if sliding:
                raise ValueError(
                    f"lfm3 synth: layer {i} is a short convolution and "
                    f"{arch}.{key} marks it sliding")
            types.append("conv")
        else:
            types.append("sliding_attention" if sliding else "full_attention")
    config["layer_types"] = types

    window = req(_read_int, "attention.sliding_window")
    if window <= 0:
        raise ValueError("lfm3 synth: attention.sliding_window must be positive")
    config["sliding_window"] = window
    config["rope_theta"] = req(_read_float, "rope.freq_base")
    config["rope_theta_swa"] = req(_read_float, "rope.freq_base_swa")

    width = req(_read_int, "shortconv.l_cache")
    if width < 2:
        raise ValueError("lfm3 synth: shortconv.l_cache must be at least 2")
    config["conv_L_cache"] = width

    # Both post norms or neither, as llama.cpp requires.
    post = [_has_tensor(shapes, f"blk.0.{n}.weight")
            for n in ("post_attention_norm", "post_ffw_norm")]
    if post[0] != post[1]:
        raise ValueError("lfm3 synth: LFM3 requires both post norms or neither")
    config["use_sandwich_norm"] = post[0]

    cap = lfm3_context_cap(meta)
    ctx = config.get("max_position_embeddings")
    if cap is not None and (ctx is None or ctx > cap):
        config["max_position_embeddings"] = cap


# granitehybrid (IBM Granite 4.x hybrid: H-Micro / H-Tiny / H-Small)

def _synth_granite_hybrid(meta, shapes, config: dict) -> None:
    """Synthesize a granitemoehybrid config from a 'granitehybrid'-arch GGUF.

    Alternating Mamba2 + attention layers - a layer is recurrent iff its entry
    in the per-layer ``attention.head_count_kv`` array is 0 (the same rule
    llama.cpp uses) - each followed by softmax MoE + a fused-input shared MLP,
    or by a plain dense MLP on non-MoE variants. The universal fields cover the
    backbone; this adds ``layer_types``, the four granite multipliers, the
    Mamba2 geometry, the MoE block, and NoPE.

    Multipliers: optional in the GGUF - llama.cpp treats absent/0.0 as "off"
    (x1), so default each to neutral. ``attention_multiplier`` is mlx-lm's SDPA
    scale outright, so its fallback is 1/sqrt(head_dim) (head_dim is always
    hidden//heads in mlx-lm's granitemoehybrid).

    NoPE: Granite 4.x hybrids use no positional embeddings; llama.cpp keys this
    off ``rope.scaling.finetuned`` (default true => rope).
    """
    arch = "granitehybrid"

    # granite multipliers (neutral when absent/0.0, see docstring)
    config["embedding_multiplier"] = (
        _read_float(meta, f"{arch}.embedding_scale") or 1.0)
    config["residual_multiplier"] = (
        _read_float(meta, f"{arch}.residual_scale") or 1.0)
    config["logits_scaling"] = _read_float(meta, f"{arch}.logit_scale") or 1.0
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    config["attention_multiplier"] = (
        _read_float(meta, f"{arch}.attention.scale") or head_dim ** -0.5)

    # layer_types from the per-layer head_count_kv (0 => recurrent)
    n_layers = config["num_hidden_layers"]
    kv_arr = _read_int_array(meta, f"{arch}.attention.head_count_kv")
    if kv_arr is None:
        config["layer_types"] = ["attention"] * n_layers
    else:
        config["layer_types"] = [
            "mamba" if v == 0 else "attention" for v in kv_arr[:n_layers]]
        # The universal extractor took element 0 of the array, which is 0
        # whenever layer 0 is recurrent - fix to the first attention layer's.
        nonzero = [v for v in kv_arr if v]
        if nonzero:
            config["num_key_value_heads"] = nonzero[0]

    config["attention_bias"] = any(
        n.endswith(".attn_q.bias") for n in shapes)

    # Mamba2 geometry (all from KV; d_head derives from inner//heads)
    d_inner = _require(
        _read_int(meta, f"{arch}.ssm.inner_size"),
        arch=arch, gguf_field=f"{arch}.ssm.inner_size")
    config["mamba_n_heads"] = _require(
        _read_int(meta, f"{arch}.ssm.time_step_rank"),
        arch=arch, gguf_field=f"{arch}.ssm.time_step_rank")
    config["mamba_d_head"] = d_inner // config["mamba_n_heads"]
    config["mamba_d_state"] = _require(
        _read_int(meta, f"{arch}.ssm.state_size"),
        arch=arch, gguf_field=f"{arch}.ssm.state_size")
    config["mamba_d_conv"] = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")
    config["mamba_n_groups"] = _read_int(meta, f"{arch}.ssm.group_count") or 1
    config["mamba_conv_bias"] = any(
        n.endswith(".ssm_conv1d.bias") for n in shapes)
    config["mamba_proj_bias"] = False

    # MoE (absent expert_count => dense-MLP variant; fields stay unset)
    n_experts = _read_int(meta, f"{arch}.expert_count") or 0
    if n_experts:
        config["num_local_experts"] = n_experts
        config["num_experts_per_tok"] = _require(
            _read_int(meta, f"{arch}.expert_used_count"),
            arch=arch, gguf_field=f"{arch}.expert_used_count")
        # mlx-lm builds the fused shared MLP unconditionally in MoE mode, so
        # the shared width is required (granite hybrids always ship it).
        config["shared_intermediate_size"] = _require(
            _read_int(meta, f"{arch}.expert_shared_feed_forward_length"),
            arch=arch,
            gguf_field=f"{arch}.expert_shared_feed_forward_length")

    # NoPE switch
    finetuned = _read_bool(meta, f"{arch}.rope.scaling.finetuned")
    config["position_embedding_type"] = "nope" if finetuned is False else "rope"
    # rope_theta is a required ModelArgs field but NoPE GGUFs may omit freq_base.
    config.setdefault("rope_theta", 10000.0)


# falcon-h1 (TII Falcon-H1: 0.5B / 1.5B / 1.5B-Deep / 3B / 7B / 34B)

def _synth_falcon_h1(meta, shapes, config: dict) -> None:
    """Synthesize a falcon_h1 config from a 'falcon-h1'-arch GGUF.

    Every layer runs attention and a Mamba2 mixer in parallel (input_layernorm
    feeds both, outputs summed), then a dense gated MLP. The universal fields
    cover the backbone - including head_dim from attention.key_length, which is
    required here (128 != hidden//heads on every released size).

    Multipliers: Falcon-H1's muP zoo (embedding / attention in+out / key /
    lm_head / mlp / ssm in+out + the 5-segment ssm vector) is folded into the
    wire weights by llama.cpp's converter, and the GGUF carries no multiplier
    KVs at all. So every ModelArgs multiplier is pinned neutral here: mlx-lm's
    own fold (sanitize) is layout-gated on the raw-HF conv1d shape and
    early-exits on our already-MLX-layout conv1d, but the class defaults are
    non-neutral (they encode one HF checkpoint), and the tied-embed lm_head
    path applies lm_head_multiplier/embedding_multiplier at RUNTIME - neutral
    values make both a no-op.

    Mamba2 geometry mirrors granitehybrid (same llama.cpp builder):
    n_heads = ssm.time_step_rank, d_head = inner//heads. norm_before_gate is
    pinned False - llama.cpp's shared mamba2 builder applies swiglu(z, y)
    before the grouped RMS norm (mamba-base.cpp), and no GGUF KV exists for it.
    """
    arch = "falcon-h1"

    # neutral muP multipliers (folded at convert; see docstring)
    config["embedding_multiplier"] = 1.0
    config["attention_in_multiplier"] = 1.0
    config["attention_out_multiplier"] = 1.0
    config["key_multiplier"] = 1.0
    config["lm_head_multiplier"] = 1.0
    config["mlp_multipliers"] = [1.0, 1.0]
    config["ssm_in_multiplier"] = 1.0
    config["ssm_out_multiplier"] = 1.0
    config["ssm_multipliers"] = [1.0] * 5

    # Mamba2 geometry (all from KV; d_head derives from inner//heads)
    d_inner = _require(
        _read_int(meta, f"{arch}.ssm.inner_size"),
        arch=arch, gguf_field=f"{arch}.ssm.inner_size")
    config["mamba_d_ssm"] = d_inner
    config["mamba_n_heads"] = _require(
        _read_int(meta, f"{arch}.ssm.time_step_rank"),
        arch=arch, gguf_field=f"{arch}.ssm.time_step_rank")
    config["mamba_d_head"] = d_inner // config["mamba_n_heads"]
    config["mamba_d_state"] = _require(
        _read_int(meta, f"{arch}.ssm.state_size"),
        arch=arch, gguf_field=f"{arch}.ssm.state_size")
    config["mamba_d_conv"] = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")
    config["mamba_n_groups"] = _read_int(meta, f"{arch}.ssm.group_count") or 1
    config["mamba_norm_before_gate"] = False
    config["mamba_rms_norm"] = any(
        n.endswith(".ssm_norm.weight") for n in shapes)
    config["mamba_conv_bias"] = any(
        n.endswith(".ssm_conv1d.bias") for n in shapes)
    config["mamba_proj_bias"] = any(
        n.endswith(".ssm_in.bias") for n in shapes)
    config["projectors_bias"] = any(
        n.endswith(".ssm_out.bias") for n in shapes)

    # optional biases on the attention / MLP linears
    config["attention_bias"] = any(
        n.endswith(".attn_q.bias") for n in shapes)
    config["mlp_bias"] = any(
        n.endswith(".ffn_gate.bias") for n in shapes)


# qwen3next (Qwen3-Next-80B-A3B)

def _synth_qwen3next(meta, shapes, config: dict) -> None:
    """Synthesize a qwen3_next config from a 'qwen3next'-arch GGUF.

    Gated-DeltaNet linear attention on every layer whose (idx+1) is not a
    multiple of ``full_attention_interval`` (the rest are gated full attention
    - the output gate rides fused inside attn_q on both sides), and an
    every-layer fine-grained MoE + shared expert. The universal fields cover
    the backbone; head_dim (attention.key_length) is required - 256 on the
    80B, not hidden//heads.

    GDN geometry inverts the converter's KV mapping: linear_num_value_heads =
    ssm.time_step_rank, linear_num_key_heads = ssm.group_count,
    linear_key_head_dim = ssm.state_size, value head dim = inner // v_heads.

    Both GDN input layouts load. The legacy layout stores the raw HF
    per-k-head-interleaved fused tensor as ssm_in - exactly what mlx-lm's
    in_proj_qkvz consumes. The current llama.cpp converter instead splits it
    into de-interleaved attn_qkv (q|k|v, flat head-major) + attn_gate (z);
    re-fusing those is a row re-interleave on quantized blocks, so instead
    the loader restructures the model: ``gdn_split_layout=True`` here makes
    ``gdn_patches._patch_qwen3next_split_gdn`` swap each GDN's in_proj_qkvz for
    split in_proj_qkv/in_proj_z Linears and skip the runtime reorder (the
    split tensor is the mixed_qkv the stock forward rebuilds).

    V heads stay HF-grouped on the wire (see ``gguf_v_heads_tiled``); the
    config carries ``kv_head_layout="grouped"``.
    """
    arch = "qwen3next"

    if any(n.endswith(".attn_qkv.weight") for n in shapes):
        # Split GDN layout (current llama.cpp converts): the loader patches
        # the model modules to match; remap already routes attn_qkv/attn_gate
        # to linear_attn.in_proj_qkv / in_proj_z via the canonical map.
        config["gdn_split_layout"] = True

    _require(config.get("head_dim"),
             arch=arch, gguf_field=f"{arch}.attention.key_length")

    # rope-scaling passthrough (same shape as qwen3/qwen3moe).
    rope_scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if rope_scaling_type is not None and rope_scaling_type != "none":
        rp: dict[str, Any] = {"type": rope_scaling_type,
                              "rope_type": rope_scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        config["rope_scaling"] = rp

    # Partial rotary: the converter writes rope.dimension_count =
    # head_dim * partial_rotary_factor (0.25 on every released checkpoint).
    rot = _read_int(meta, f"{arch}.rope.dimension_count")
    config["partial_rotary_factor"] = (
        rot / config["head_dim"] if rot is not None else 0.25)

    # gated-DeltaNet geometry (converter KV mapping inverted)
    inner = _require(
        _read_int(meta, f"{arch}.ssm.inner_size"),
        arch=arch, gguf_field=f"{arch}.ssm.inner_size")
    num_v = _require(
        _read_int(meta, f"{arch}.ssm.time_step_rank"),
        arch=arch, gguf_field=f"{arch}.ssm.time_step_rank")
    num_k = _require(
        _read_int(meta, f"{arch}.ssm.group_count"),
        arch=arch, gguf_field=f"{arch}.ssm.group_count")
    if inner % num_v != 0:
        raise ValueError(
            f"qwen3next synth: ssm.inner_size={inner} not divisible by "
            f"time_step_rank={num_v}")
    config["linear_num_value_heads"] = num_v
    config["linear_num_key_heads"] = num_k
    config["linear_key_head_dim"] = _require(
        _read_int(meta, f"{arch}.ssm.state_size"),
        arch=arch, gguf_field=f"{arch}.ssm.state_size")
    config["linear_value_head_dim"] = inner // num_v
    config["linear_conv_kernel_dim"] = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")
    config["kv_head_layout"] = "grouped"

    # layer schedule: mlx-lm only models the interval pattern
    interval = _read_int(meta, f"{arch}.full_attention_interval") or 4
    config["full_attention_interval"] = interval
    recr = (_read_bool_array(meta, f"{arch}.attention.recurrent_layers")
            or _read_int_array(meta, f"{arch}.attention.recurrent_layers"))
    if recr is not None:
        expected = [(i + 1) % interval != 0
                    for i in range(config["num_hidden_layers"])]
        if [bool(v) for v in recr[:len(expected)]] != expected:
            raise ValueError(
                "qwen3next synth: attention.recurrent_layers does not match "
                f"the full_attention_interval={interval} pattern; mlx-lm's "
                "qwen3_next only supports the interval schedule")

    # MoE (every layer; llama.cpp also hard-errors on zero experts)
    config["num_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    config["moe_intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
    config["shared_expert_intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_shared_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_shared_feed_forward_length")
    config["decoder_sparse_step"] = 1
    config["mlp_only_layers"] = []
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm


# qwen35 / qwen35moe

def _synth_qwen35(meta, shapes, config: dict, arch: str, *,
                  layer_list: bool = False) -> None:
    """``layer_list``: the arch reads ``attention.recurrent_layers`` first,
    so a file with that list needs no interval."""
    interval = _read_int(meta, f"{arch}.full_attention_interval")
    if interval is None and layer_list and _read_bool_array(
            meta, f"{arch}.attention.recurrent_layers"):
        interval = 4
    config["full_attention_interval"] = _require(
        interval, arch=arch, gguf_field=f"{arch}.full_attention_interval")

    inner = _require(
        _read_int(meta, f"{arch}.ssm.inner_size"),
        arch=arch, gguf_field=f"{arch}.ssm.inner_size")
    num_v = _require(
        _read_int(meta, f"{arch}.ssm.time_step_rank"),
        arch=arch, gguf_field=f"{arch}.ssm.time_step_rank")
    num_k = _require(
        _read_int(meta, f"{arch}.ssm.group_count"),
        arch=arch, gguf_field=f"{arch}.ssm.group_count")
    conv_kernel = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")

    if inner % num_v != 0:
        raise ValueError(
            f"qwen35 synth: ssm.inner_size={inner} not divisible by "
            f"time_step_rank={num_v}")
    head_v_dim = inner // num_v

    # Cross-check: ssm_norm.shape == [head_v_dim], ssm_a.shape == [num_v]
    ssm_norm_shape = shapes.get("blk.0.ssm_norm.weight")
    if ssm_norm_shape is not None and ssm_norm_shape[0] != head_v_dim:
        raise ValueError(
            f"qwen35 synth: derived head_v_dim={head_v_dim} but "
            f"blk.0.ssm_norm.weight shape={ssm_norm_shape}")
    ssm_a_shape = shapes.get("blk.0.ssm_a")
    if ssm_a_shape is not None and ssm_a_shape[0] != num_v:
        raise ValueError(
            f"qwen35 synth: derived num_v_heads={num_v} but "
            f"blk.0.ssm_a shape={ssm_a_shape}")
    # ssm_alpha is Linear(hidden, num_v_heads) - same num_v, not num_k.
    # No tensor directly exposes num_k_heads; the conv1d shape derivation
    # below + the metadata field `<arch>.ssm.group_count` are the sources.

    # head_k_dim is genuinely absent from KV metadata. Derive from
    # ssm_conv1d shape: it's [kernel, inner + 2 * num_k * head_k_dim].
    conv_shape = shapes.get("blk.0.ssm_conv1d.weight")
    if conv_shape is None:
        raise ValueError(
            "qwen35 synth: missing tensor blk.0.ssm_conv1d.weight - "
            "needed to derive linear_key_head_dim")
    conv_in = conv_shape[1]
    if (conv_in - inner) % (2 * num_k) != 0:
        raise ValueError(
            f"qwen35 synth: ssm_conv1d shape={conv_shape} doesn't match "
            f"inner_size={inner} + 2 * num_k_heads={num_k} * head_k_dim")
    head_k_dim = (conv_in - inner) // (2 * num_k)

    config["linear_num_value_heads"] = num_v
    config["linear_num_key_heads"] = num_k
    config["linear_value_head_dim"] = head_v_dim
    config["linear_key_head_dim"] = head_k_dim
    config["linear_conv_kernel_dim"] = conv_kernel

    # GGUF V-indexed tensors are in tiled order (convert_hf_to_gguf reorders).
    config["kv_head_layout"] = "tiled"

    # Build rope_parameters so __post_init__ doesn't override rope_theta
    # with the default (100000). mrope_section comes from the GGUF dimension
    # sections array (last element is padding/zero and gets dropped).
    freq_base = config.get("rope_theta", 10000000.0)
    dim_sections = _read_int_array(meta, f"{arch}.rope.dimension_sections")
    mrope_section = [s for s in (dim_sections or [11, 11, 10, 0]) if s > 0]
    config["rope_parameters"] = {
        "type": "default",
        "rope_theta": freq_base,
        "mrope_section": mrope_section,
        "partial_rotary_factor": 0.25,
    }

    # MoE fields (only on qwen35moe).
    if arch == "qwen35moe":
        config["num_experts"] = _require(
            _read_int(meta, f"{arch}.expert_count"),
            arch=arch, gguf_field=f"{arch}.expert_count")
        config["num_experts_per_tok"] = _require(
            _read_int(meta, f"{arch}.expert_used_count"),
            arch=arch, gguf_field=f"{arch}.expert_used_count")
        config["moe_intermediate_size"] = _require(
            _read_int(meta, f"{arch}.expert_feed_forward_length"),
            arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
        shared_ffn = _read_int(meta, f"{arch}.expert_shared_feed_forward_length")
        if shared_ffn is not None:
            config["shared_expert_intermediate_size"] = shared_ffn


# sensenova_loop (SenseNova Loop)

def _synth_sensenova_loop(meta, shapes, config: dict) -> None:
    """The qwen35 fields, then the loop and mHC settings. ``block_count``
    counts layer visits; the model holds the physical layers and the reader
    folds the visit-indexed blocks onto them (``gguf_layout``)."""
    from .gguf_layout import sensenova_loop_physical, sensenova_loop_plan

    arch = "sensenova_loop"
    _synth_qwen35(meta, shapes, config, arch)
    visits, physical, start, end, count = sensenova_loop_plan(meta)
    config["num_hidden_layers"] = physical
    config["loop"] = {"start": start, "end": end, "count": count}

    def req(read, key):
        return _require(read(meta, f"{arch}.{key}"), arch=arch,
                        gguf_field=f"{arch}.{key}")

    mhc = {
        "start": req(_read_int, "mhc.start"),
        "end": req(_read_int, "mhc.end"),
        "streams": req(_read_int, "mhc.streams"),
        "iterations": req(_read_int, "mhc.iterations"),
        "fixed_identity": bool(_read_bool(meta, f"{arch}.mhc.fixed_identity")),
        "pre_scale": _read_float(meta, f"{arch}.mhc.pre_scale") or 1.0,
    }
    # llama.cpp's limits (load_arch_hparams).
    if (mhc["streams"] != 2 or not 0 < mhc["iterations"] <= 20
            or not 0 <= mhc["start"] < mhc["end"] <= physical
            or not mhc["pre_scale"] > 0):
        raise ValueError(f"sensenova_loop synth: unsupported mHC settings {mhc}")
    config["mhc"] = mhc
    # Every visit keeps the attention type of its slot (full attention on
    # every full_attention_interval-th visit), as llama.cpp checks.
    recurrent = _read_bool_array(meta, f"{arch}.attention.recurrent_layers")
    interval = config["full_attention_interval"]
    if recurrent:
        for v in range(visits):
            p = sensenova_loop_physical(v, start, end, count)
            if (recurrent[v] != ((v + 1) % interval != 0)
                    or recurrent[v] != ((p + 1) % interval != 0)):
                raise ValueError(
                    f"sensenova_loop synth: visit {v} (layer {p}) does not "
                    f"follow the every-{interval} full-attention pattern")


# mistral3 (Ministral-3 / Mistral-Small-3.1)

def _synth_mistral3(meta, shapes, config: dict) -> None:
    """Synthesize a ministral3 config from a 'mistral3' GGUF.

    The model is a LlamaModel variant with yarn RoPE scaling and a
    llama-4-style attention temperature scale. mlx_lm's ministral3 packs
    all of that into `rope_parameters` (it serves as both the rope scaling
    config and the bag of llama4 attention-scale knobs).
    """
    arch = "mistral3"

    # head_dim already set from key_length in universal fields.

    # rope_parameters bag. Reads the yarn scaling fields llama.cpp writes
    # for ministral3, plus the llama-4 attention temperature scale fields.
    # Emitting type=yarn without `factor` KeyErrors in mlx-lm's yarn init;
    # without the scaling KV the model is plain RoPE. The bag itself is
    # mandatory (ministral3 indexes rope_theta / llama_4_scaling_beta /
    # original_max_position_embeddings unconditionally).
    # The type comes from the header key as llama.cpp reads it: a factor
    # under a missing or linear type is linear scaling, not yarn.
    factor = _read_float(meta, f"{arch}.rope.scaling.factor")
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type") or "linear"
    if factor is not None and scaling_type in ("yarn", "linear"):
        rp: dict[str, Any] = {"rope_type": scaling_type,
                              "type": scaling_type, "factor": factor}
    else:
        rp = {"rope_type": "default", "type": "default"}

    freq_base = _read_float(meta, f"{arch}.rope.freq_base")
    if freq_base is not None:
        rp["rope_theta"] = freq_base
    rp.setdefault("rope_theta", config.get("rope_theta", 10000.0))

    orig_ctx = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
    if orig_ctx is not None:
        rp["original_max_position_embeddings"] = orig_ctx

    beta_fast = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_fast")
    if beta_fast is not None:
        rp["beta_fast"] = beta_fast
    beta_slow = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_slow")
    if beta_slow is not None:
        rp["beta_slow"] = beta_slow

    # llama.cpp's `add_rope_scaling_yarn_log_mul` is the HF
    # `rope_parameters.mscale_all_dim` value.
    log_mul = _read_float(meta, f"{arch}.rope.scaling.yarn_log_multiplier")
    if log_mul is not None:
        rp["mscale_all_dim"] = log_mul

    # llama.cpp's `add_attn_temperature_scale` is HF
    # `rope_parameters.llama_4_scaling_beta`. ministral3.LanguageModel
    # reads this off rope_parameters when computing the per-position
    # attention scale.
    temp_scale = _read_float(meta, f"{arch}.attention.temperature_scale")
    if temp_scale is not None:
        rp["llama_4_scaling_beta"] = temp_scale
    else:
        # Field is mandatory for ministral3 forward; default to 0.0 (no
        # scaling) so non-ministral3 mistral3 variants still load.
        rp["llama_4_scaling_beta"] = 0.0

    config["rope_parameters"] = rp

    # ministral3.LanguageModel reads
    # rope_parameters["original_max_position_embeddings"] for the attn-scale
    # divisor; if we didn't find it, fall back to max_position_embeddings.
    if "original_max_position_embeddings" not in rp:
        rp["original_max_position_embeddings"] = config.get(
            "max_position_embeddings", 4096)

    # ministral3 is dense, single layer type. (Mistral-Small-3.1 has SWA
    # but the public GGUF conversions don't expose a sliding pattern KV,
    # so default to all full_attention until we see a counter-example.)
    config.setdefault(
        "layer_types", ["full_attention"] * config["num_hidden_layers"])


# nemotron_h_moe (Nemotron-3-Super, hybrid Mamba2+Attention+MoE)

def _synth_nemotron_h_moe(meta, shapes, config: dict) -> None:
    arch = "nemotron_h_moe"

    # nemotron_h model uses layer_norm_epsilon (not rms_norm_eps). As in
    # llama.cpp, a file with no rms eps (Super VL) takes attention's
    # layer_norm_epsilon.
    eps = _read_float(meta, f"{arch}.attention.layer_norm_rms_epsilon")
    if eps is None:
        eps = _read_float(meta, f"{arch}.attention.layer_norm_epsilon")
    if eps is not None:
        config["layer_norm_epsilon"] = eps
        config.pop("rms_norm_eps", None)
    # A speech decoder (Nemotron 3.5 Transcribe) names its encoder checkpoint.
    speech = _read_string(meta, "nemo_speech.checkpoint_id")
    if speech:
        config["speech_checkpoint_id"] = speech

    # Mamba2 SSM parameters
    ssm_inner = _require(
        _read_int(meta, f"{arch}.ssm.inner_size"),
        arch=arch, gguf_field=f"{arch}.ssm.inner_size")
    ssm_time_step_rank = _require(
        _read_int(meta, f"{arch}.ssm.time_step_rank"),
        arch=arch, gguf_field=f"{arch}.ssm.time_step_rank")
    ssm_state_size = _require(
        _read_int(meta, f"{arch}.ssm.state_size"),
        arch=arch, gguf_field=f"{arch}.ssm.state_size")
    conv_kernel = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")
    n_groups = _require(
        _read_int(meta, f"{arch}.ssm.group_count"),
        arch=arch, gguf_field=f"{arch}.ssm.group_count")

    config["mamba_num_heads"] = ssm_time_step_rank
    config["mamba_head_dim"] = ssm_inner // ssm_time_step_rank
    config["ssm_state_size"] = ssm_state_size
    config["conv_kernel"] = conv_kernel
    config["n_groups"] = n_groups

    # Bias flags. use_conv_bias=True is architectural for NemotronH
    # (Mamba2 always has conv bias). Shape-based detection fails on
    # split GGUFs where shard 1 has no tensors.
    config["use_conv_bias"] = True
    config["mamba_proj_bias"] = False
    config["attention_bias"] = False
    config["mlp_bias"] = False
    config["use_bias"] = False
    # NemotronH always has a separate lm_head (never tied).
    config["tie_word_embeddings"] = False

    # head_count_kv is per-layer: extract the non-zero value for attention
    # layers (all attention layers share the same GQA group count).
    kv_array = _read_int_array(meta, f"{arch}.attention.head_count_kv")
    if kv_array is not None:
        non_zero = [v for v in kv_array if v > 0]
        if non_zero:
            config["num_key_value_heads"] = non_zero[0]

    ff_array = _read_int_array(meta, f"{arch}.feed_forward_length")

    # MoE parameters
    n_experts = _read_int(meta, f"{arch}.expert_count")
    if n_experts is not None:
        _synth_nemotron_h_experts(meta, shapes, config, arch, n_experts,
                                  kv_array, ff_array)

        shared_ffn = _read_int(meta, f"{arch}.expert_shared_feed_forward_length")
        if shared_ffn is not None:
            config["moe_shared_expert_intermediate_size"] = shared_ffn

        shared_count = _read_int(meta, f"{arch}.expert_shared_count")
        if shared_count is not None:
            config["n_shared_experts"] = shared_count

        latent_size = _read_int(meta, f"{arch}.moe_latent_size")
        if latent_size is not None:
            config["moe_latent_size"] = latent_size

        config["n_group"] = _read_int(meta, f"{arch}.expert_group_count") or 1
        config["topk_group"] = _read_int(meta, f"{arch}.expert_group_used_count") or 1

        # llama.cpp leaves expert_weights_norm false when the key is absent.
        config["norm_topk_prob"] = bool(
            _read_int(meta, f"{arch}.expert_weights_norm") or 0)

        scale = _read_float(meta, f"{arch}.expert_weights_scale")
        if scale is None:
            scale_int = _read_int(meta, f"{arch}.expert_weights_scale")
            scale = float(scale_int) if scale_int is not None else 1.0
        config["routed_scaling_factor"] = scale

    # intermediate_size for dense MLP layers (type "-"). Use
    # feed_forward_length if uniform, else default to moe_intermediate_size.
    if ff_array is not None:
        non_zero_ff = [v for v in ff_array if v > 0]
        if non_zero_ff:
            config["intermediate_size"] = non_zero_ff[0]
    if "intermediate_size" not in config:
        moe_ff = config.get("moe_intermediate_size", 0)
        config["intermediate_size"] = (
            max(moe_ff) if isinstance(moe_ff, list) else moe_ff)

    # Derive hybrid_override_pattern from per-layer metadata arrays.
    # head_count_kv > 0 -> attention (*); feed_forward_length > 0 and kv==0
    # -> MoE (E) when experts exist, else dense MLP (-); otherwise -> Mamba (M).
    # The per-layer arrays span block_count INCLUDING any trailing NextN/MTP
    # block(s) (Nemotron-3.5-Lightning: 53 entries, blk.52 is the MTP layer);
    # the trunk excludes them (llama.cpp runs n_layer_all - nextn layers), so
    # truncate to the universal num_hidden_layers = block_count - nextn.
    if kv_array is not None and ff_array is not None:
        n_layers = min(len(kv_array), int(config["num_hidden_layers"]))
        pattern = []
        for i in range(n_layers):
            if kv_array[i] > 0:
                pattern.append("*")
            elif ff_array[i] > 0:
                pattern.append("E" if n_experts else "-")
            else:
                pattern.append("M")
        config["hybrid_override_pattern"] = pattern
        config["num_hidden_layers"] = n_layers


def _synth_nemotron_h_experts(meta, shapes, config: dict, arch: str,
                              n_experts: int, kv_array, ff_array) -> None:
    """The routed-expert sizes, per layer as llama.cpp's nemotron_h loader
    reads them. Puzzle models (Nemotron-3.5-Bolt) vary all three by layer:
    the expert count is the ``ffn_gate_inp`` row count (``expert_count`` is
    only the largest), the width is ``expert_feed_forward_length`` (else
    ``feed_forward_length / expert_used_count``), and the top-k is
    ``expert_used_count``. Each is a scalar when every MoE layer agrees, else
    a list over all blocks (MTP included) with 0 on the other layers."""
    used = _require(
        _read_int_array(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    ff_exp = _read_int_array(meta, f"{arch}.expert_feed_forward_length") or [0]
    n_all = len(kv_array) if kv_array is not None else int(
        config["num_hidden_layers"])

    def at(arr, i):
        if arr is None:
            return 0
        return arr[i] if len(arr) > 1 else arr[0]

    counts, widths, topks = [0] * n_all, [0] * n_all, [0] * n_all
    for i in range(n_all):
        if at(kv_array, i) > 0 or at(ff_array, i) == 0:
            continue
        k = at(used, i)
        router = shapes.get(f"blk.{i}.ffn_gate_inp.weight")
        n = int(router[1]) if router is not None and len(router) == 2 \
            else n_experts
        if not k <= n <= n_experts:
            raise ValueError(
                f"{arch}: blk.{i}.ffn_gate_inp has {n} experts, outside "
                f"[{k}, {n_experts}] (expert_used_count, expert_count)")
        width = at(ff_exp, i) or (at(ff_array, i) // k if k else 0)
        counts[i], widths[i], topks[i] = n, width, k

    def collapse(vals, fallback):
        moe = {v for v in vals if v}
        if not moe:
            return fallback
        return moe.pop() if len(moe) == 1 else vals

    config["n_routed_experts"] = collapse(counts, n_experts)
    config["moe_intermediate_size"] = collapse(widths, at(ff_exp, 0))
    config["num_experts_per_tok"] = collapse(topks, at(used, 0))


# DeepseekV2Model and its subclasses (deepseek2, glm-dsa) write the yarn log
# multiplier as `0.1 * mscale_all_dim`, not the value itself
# ([TAG_DEEPSEEK2_YARN_LOG_MUL_FIX] in upstream conversion/deepseek.py). Other
# converters write the value without change, thus only those arches undo the
# 0.1 factor.
_DEEPSEEK_YARN_LOG_MUL_SCALE = 0.1


def _deepseek_mscale_all_dim(meta, arch: str) -> float | None:
    """HF ``rope_scaling.mscale_all_dim`` recovered from a deepseek-family
    GGUF's ``rope.scaling.yarn_log_multiplier``. ``None`` when absent."""
    log_mul = _read_float(meta, f"{arch}.rope.scaling.yarn_log_multiplier")
    if log_mul is None:
        return None
    return log_mul / _DEEPSEEK_YARN_LOG_MUL_SCALE


# deepseek2 (DeepSeek-V2/V3 + GLM-4.x MLA conversions; MLA + fine-grained MoE)

def _synth_deepseek2(meta, shapes, config: dict) -> None:
    """Synthesize a deepseek_v3 config from a 'deepseek2'-arch GGUF.

    llama.cpp emits DeepSeek-V2/V3/R1 *and* the GLM-4.x MLA conversions under
    the single 'deepseek2' arch. We target the V3-style variant - sigmoid
    expert gating with a correction bias + group routing - which mlx_lm's
    deepseek_v3 implements and which the shipped GLM-4.7-Flash / DeepSeek-V3 /
    R1 GGUFs are. A softmax-gated V2 GGUF is rejected with an actionable error
    (mlx_lm's deepseek_v2 + a non-absorbed kv_b remap would be needed).

    Universal fields cover hidden/layers/heads(20)/kv_heads(1, MLA)/eps/
    rope_theta/ctx; intermediate_size = feed_forward_length is the leading
    dense block's MLP width. This adds the MLA head-dim decomposition and the
    V3 MoE block. The MLA up-projections (attn_k_b/attn_v_b) load straight onto
    deepseek_v3's MultiLinear embed_q/unembed_out via KQuantMultiLinear.
    """
    arch = "deepseek2"

    # V2 vs V3: expert_gating_func 1=softmax (V2), 2=sigmoid (V3); the V3
    # correction-bias tensor (exp_probs_b) is the other tell.
    gating = _read_int(meta, f"{arch}.expert_gating_func")
    has_corr = any(_has_tensor(shapes, f"blk.{i}.exp_probs_b.bias")
                   for i in (1, 2, 3))
    if not (gating == 2 or has_corr):
        raise NotImplementedError(
            "deepseek2 synth: this looks like a softmax-gated DeepSeek-V2 "
            "(expert_gating_func != 2, no exp_probs_b correction bias). Only "
            "the V3-style sigmoid-gated variant (deepseek_v3) is supported; "
            "pass hf_source for a V2 config.")
    config["model_type"] = "deepseek_v3"

    # mlx_lm deepseek_v3 has no `head_dim` field; the universal default set it
    # to key_length (= kv_lora + qk_rope), which is not a head dim. Drop it.
    config.pop("head_dim", None)

    num_heads = config["num_attention_heads"]

    # MLA head-dim decomposition
    config["q_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.q_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.q_lora_rank")
    config["kv_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.kv_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.kv_lora_rank")
    qk_rope = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")
    config["qk_rope_head_dim"] = qk_rope

    # qk_nope_head_dim and v_head_dim from the per-head MLA tensor shapes
    # (robust across llama.cpp metadata-key variations). GGUF-native order:
    #   attn_q_b: [q_lora, num_heads * q_head_dim]   (q_head_dim = nope + rope)
    #   attn_v_b: [kv_lora, v_head_dim, num_heads]   (per-head stacked)
    q_b = shapes.get("blk.0.attn_q_b.weight")
    v_b = shapes.get("blk.0.attn_v_b.weight")
    if q_b is None or v_b is None:
        raise ValueError(
            "deepseek2 synth: need blk.0.attn_q_b.weight + blk.0.attn_v_b.weight "
            "to derive the MLA head dims. Pass hf_source.")
    q_head_dim = q_b[1] // num_heads
    config["qk_nope_head_dim"] = q_head_dim - qk_rope
    config["v_head_dim"] = v_b[1]
    config["attention_bias"] = _has_tensor(shapes, "blk.0.attn_q_a.bias")

    # V3 MoE block
    config["n_routed_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    config["moe_intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
    config["n_shared_experts"] = (
        _read_int(meta, f"{arch}.expert_shared_count") or 1)
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    config["n_group"] = _read_int(meta, f"{arch}.expert_group_count") or 1
    config["topk_group"] = (
        _read_int(meta, f"{arch}.expert_group_used_count") or 1)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm
    config["scoring_func"] = "sigmoid"
    config["topk_method"] = "noaux_tc"
    config["moe_layer_freq"] = 1

    # vocab_size: prefer the explicit GGUF field (the tokenizer token list can
    # be padded relative to the embedding rows).
    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab

    # rope scaling (yarn) passthrough when the GGUF carries it. mlx_lm
    # deepseek_v3 reads `factor` / `mscale_all_dim` off rope_scaling for the
    # attention-scale correction, and `beta_fast` / `beta_slow` for the ramp.
    # Absent on non-yarn conversions.
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"type": scaling_type, "rope_type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig is not None:
            rp["original_max_position_embeddings"] = orig
        beta_fast = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_fast")
        if beta_fast is not None:
            rp["beta_fast"] = beta_fast
        beta_slow = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_slow")
        if beta_slow is not None:
            rp["beta_slow"] = beta_slow
        mscale_all_dim = _deepseek_mscale_all_dim(meta, arch)
        if mscale_all_dim is not None:
            rp["mscale_all_dim"] = mscale_all_dim
        config["rope_scaling"] = rp


# glm-dsa (GLM-5.2; DeepSeek-V3.2 - MLA + fine-grained MoE + DSA indexer + MTP)

def _synth_glm_moe_dsa(meta, shapes, config: dict) -> None:
    """Synthesize a glm_moe_dsa config from a 'glm-dsa'-arch GGUF (GLM-5.2).

    GLM-5.2 is the DeepSeek-V3.2 architecture: the deepseek2 MLA + fine-grained
    sigmoid-gated MoE block, plus a per-layer DSA "lightning indexer" (a cheap
    Q/K scorer that picks the top-k keys for sparse attention) and an MTP/nextn
    layer. mlx-lm's glm_moe_dsa.Model subclasses deepseek_v32.Model (deepseek_v3
    backbone + the Indexer), so this mirrors _synth_deepseek2 and adds the three
    indexer dims + the `rope_parameters` dict glm_moe_dsa.ModelArgs requires. The
    MTP layer is dropped by the universal `block_count - nextn_predict_layers`.
    """
    arch = "glm-dsa"

    # Sigmoid (V3-style) gating tell: expert_gating_func 2 and/or the exp_probs_b
    # correction bias. mlx_lm deepseek_v32 assert-gates topk_method == noaux_tc.
    gating = _read_int(meta, f"{arch}.expert_gating_func")
    has_corr = any(_has_tensor(shapes, f"blk.{i}.exp_probs_b.bias")
                   for i in (1, 2, 3))
    if not (gating == 2 or has_corr):
        raise NotImplementedError(
            "glm-dsa synth: expected a sigmoid-gated (V3-style) MoE "
            "(expert_gating_func == 2 or an exp_probs_b correction bias). "
            "Pass hf_source for an alternate gating variant.")
    config["model_type"] = "glm_moe_dsa"

    # mlx_lm glm_moe_dsa has no `head_dim` field; the universal default set it to
    # key_length (= kv_lora + qk_rope), which is not a head dim. Drop it.
    config.pop("head_dim", None)

    num_heads = config["num_attention_heads"]

    # MLA head-dim decomposition (identical to deepseek2)
    config["q_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.q_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.q_lora_rank")
    config["kv_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.kv_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.kv_lora_rank")
    qk_rope = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")
    config["qk_rope_head_dim"] = qk_rope

    q_b = shapes.get("blk.0.attn_q_b.weight")
    v_b = shapes.get("blk.0.attn_v_b.weight")
    if q_b is None or v_b is None:
        raise ValueError(
            "glm-dsa synth: need blk.0.attn_q_b.weight + blk.0.attn_v_b.weight "
            "to derive the MLA head dims. Pass hf_source.")
    q_head_dim = q_b[1] // num_heads
    config["qk_nope_head_dim"] = q_head_dim - qk_rope
    config["v_head_dim"] = v_b[1]
    config["attention_bias"] = _has_tensor(shapes, "blk.0.attn_q_a.bias")

    # V3 MoE block (identical to deepseek2)
    config["n_routed_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    config["moe_intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
    config["n_shared_experts"] = (
        _read_int(meta, f"{arch}.expert_shared_count") or 1)
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    config["n_group"] = _read_int(meta, f"{arch}.expert_group_count") or 1
    config["topk_group"] = (
        _read_int(meta, f"{arch}.expert_group_used_count") or 1)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm
    config["scoring_func"] = "sigmoid"
    config["topk_method"] = "noaux_tc"
    config["moe_layer_freq"] = 1

    # DSA "lightning indexer" dims (glm-dsa only). mlx_lm's Indexer reads
    # index_n_heads / index_head_dim / index_topk; q_lora_rank + qk_rope are shared.
    config["index_n_heads"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.head_count"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.head_count")
    config["index_head_dim"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.key_length"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.key_length")
    config["index_topk"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.top_k"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.top_k")

    # vocab_size: prefer the explicit GGUF field.
    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab

    # glm_moe_dsa.ModelArgs.__post_init__ requires a `rope_parameters` dict and
    # reads rope_theta off it (then mirrors it into rope_scaling). Build it from
    # the universal rope_theta and fold in yarn scaling if the GGUF carries it.
    rope_params: dict[str, Any] = {}
    rope_theta = config.get("rope_theta")
    if rope_theta is not None:
        rope_params["rope_theta"] = rope_theta
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rope_params["type"] = scaling_type
        rope_params["rope_type"] = scaling_type
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rope_params["factor"] = factor
        orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig is not None:
            rope_params["original_max_position_embeddings"] = orig
        mscale_all_dim = _deepseek_mscale_all_dim(meta, arch)
        if mscale_all_dim is not None:
            rope_params["mscale_all_dim"] = mscale_all_dim
    config["rope_parameters"] = rope_params


# kimi-k3 (Moonshot Kimi-K3 2.8T-A50B; hybrid KDA + nope-only MLA, latent MoE)

def _synth_kimi_k3(meta, shapes, config: dict) -> None:
    """Synthesize a kimi_k3 config from a 'kimi-k3'-arch GGUF (llama.cpp PR
    26185 + unsloth PR 48 conversion).

    Hybrid layer schedule from the per-layer head_count_kv array (0 marks a
    KDA/recurrent layer). MLA is nope-only (no rope fields at all). Routed
    experts run at routed_expert_hidden_size behind down/up latent projections;
    the router reads the full-width input. The situ activation replaces SwiGLU
    everywhere, and cross-layer attention residuals mix banked checkpoints
    every attn_res_block_size layers.

    The K3-specific keys are REQUIRED (unsloth PR 48 semantics): a silent
    default on any of them loads cleanly and produces garbage.
    """
    arch = "kimi-k3"
    config["model_type"] = "kimi_k3"

    # kimi_k3 has no single head_dim; the universal default set it to
    # key_length (= kv_lora + qk_rope), which is not a head dim. Drop it.
    config.pop("head_dim", None)

    # Layer schedule. A scalar head_count_kv means a mis-converted file - the
    # KDA/MLA split would be unrecoverable - so fail loud rather than guess.
    n_layers = config["num_hidden_layers"]
    kv_arr = _read_int_array(meta, f"{arch}.attention.head_count_kv")
    if kv_arr is None or len(kv_arr) < n_layers:
        raise ValueError(
            f"kimi-k3 synth: {arch}.attention.head_count_kv must be a "
            f"per-layer array ({n_layers} entries; 0 marks a KDA layer); "
            f"got {kv_arr!r}. Re-convert with the PR-26185 converter.")
    config["layer_types"] = [
        "linear_attention" if v == 0 else "full_attention"
        for v in kv_arr[:n_layers]]
    # The universal extractor took element 0 of the array, which is 0
    # whenever layer 0 is KDA - fix to the first MLA layer's value (1, MQA).
    nonzero = [v for v in kv_arr if v]
    if not nonzero:
        raise ValueError("kimi-k3 synth: no full-attention layers in "
                         f"{arch}.attention.head_count_kv")
    config["num_key_value_heads"] = nonzero[0]

    # KDA
    config["kda_head_dim"] = _require(
        _read_int(meta, f"{arch}.kda.head_dim"),
        arch=arch, gguf_field=f"{arch}.kda.head_dim")
    config["ssm_conv_kernel"] = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")
    # Optional: absent means the kimi-linear softplus decay form.
    lb = _read_float(meta, f"{arch}.kda.gate_lower_bound")
    if lb is not None:
        config["kda_gate_lower_bound"] = lb

    # MLA (nope-only; qk_rope_head_dim still sizes the un-roped k_pe slice).
    q_lora = _read_int(meta, f"{arch}.attention.q_lora_rank")
    if q_lora is not None:
        config["q_lora_rank"] = q_lora
    config["kv_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.kv_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.kv_lora_rank")
    qk_rope = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")
    config["qk_rope_head_dim"] = qk_rope

    # qk_nope_head_dim / v_head_dim from the per-head MLA tensor shapes, like
    # deepseek2 - but blk.0 is a KDA layer, so probe the first MLA layer.
    num_heads = config["num_attention_heads"]
    mla_layers = [i for i, t in enumerate(config["layer_types"])
                  if t == "full_attention"]
    q_b = v_b = None
    for i in mla_layers:
        q_b = shapes.get(f"blk.{i}.attn_q_b.weight")
        v_b = shapes.get(f"blk.{i}.attn_v_b.weight")
        if q_b is not None and v_b is not None:
            break
    if q_b is None or v_b is None:
        raise ValueError(
            "kimi-k3 synth: need attn_q_b.weight + attn_v_b.weight on an MLA "
            f"layer (probed {mla_layers[:4]}...) to derive the MLA head dims.")
    q_head_dim = q_b[1] // num_heads
    config["qk_nope_head_dim"] = q_head_dim - qk_rope
    config["v_head_dim"] = v_b[1]

    # MoE (sigmoid-gated fine-grained; latent routed experts)
    v3 = _read_v3_moe(meta, shapes, arch)
    if not v3["sigmoid"]:
        raise NotImplementedError(
            "kimi-k3 synth: expert_gating_func != 2 (sigmoid); no such K3 "
            "conversion exists - re-convert with the PR-26185 converter.")
    config["num_experts"] = v3["n_experts"]
    config["num_experts_per_tok"] = v3["n_used"]
    config["moe_intermediate_size"] = v3["moe_ffn"]
    config["num_shared_experts"] = v3["n_shared"]
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["moe_renormalize"] = True if norm is None else norm
    config["routed_expert_hidden_size"] = _require(
        _read_int(meta, f"{arch}.expert_latent_length"),
        arch=arch, gguf_field=f"{arch}.expert_latent_length")
    first_moe = config["first_k_dense_replace"]
    config["has_routed_norm"] = _has_tensor(
        shapes, f"blk.{first_moe}.ffn_routed_norm.weight")

    # situ activation + cross-layer attention residuals
    config["situ_beta"] = _require(
        _read_float(meta, f"{arch}.activation.situ_beta"),
        arch=arch, gguf_field=f"{arch}.activation.situ_beta")
    config["situ_linear_beta"] = _require(
        _read_float(meta, f"{arch}.activation.situ_linear_beta"),
        arch=arch, gguf_field=f"{arch}.activation.situ_linear_beta")
    config["attn_res_block_size"] = _require(
        _read_int(meta, f"{arch}.attn_res.block_size"),
        arch=arch, gguf_field=f"{arch}.attn_res.block_size")

    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab


# deepseek4 (DeepSeek V4 Flash 256x8.4B)

def _synth_deepseek4(meta, shapes, config: dict) -> None:
    """Synthesize a deepseek_v4 config from a 'deepseek4'-arch GGUF.

    DeepSeek V4 Flash (dwarfstar/antirez conversion; llama.cpp has no support
    for this arch - the GGUF layout is defined by the ds4 reference
    engine's loader). The
    model class is vendored from mlx-lm PR #1192 (gmlx/models/deepseek_v4/model.py).

    Shape: single shared 512-dim KV latent (head_count_kv=1, K=V), low-rank q
    and grouped low-rank output projections, per-layer compress_ratios
    selecting local (0) / compressed (128) / sparse-indexed (4) attention,
    hyper-connections (4 streams), every-layer MoE with sqrt-softplus gating
    (expert_gating_func=4), hash routing on the leading ``hash_layer_count``
    layers, and one shared expert.

    Layer-count gotcha: ``nextn_predict_layers=1`` is set in the metadata but
    the MTP layer ships in a separate GGUF (arch deepseek4_mtp_support), so
    ``block_count`` (43) already excludes it. The universal
    ``num_hidden_layers = block_count - nextn`` subtraction is wrong here and
    is reset below. ``compress_ratios`` has ``block_count + nextn`` entries
    (the tail entry is the MTP layer's ratio) and is truncated.
    """
    _synth_deepseek_v4_core(meta, shapes, config, "deepseek4")


def _synth_deepseek_v4_core(meta, shapes, config: dict, arch: str) -> None:
    """The V4 skeleton both deepseek4 and deepseek41 share: MLA-lite
    low-rank attention, the lightning indexer, per-layer compress ratios,
    hyper-connections, and the sqrt-softplus MoE."""
    block_count = _require(
        _read_int(meta, f"{arch}.block_count"),
        arch=arch, gguf_field=f"{arch}.block_count")
    config["num_hidden_layers"] = block_count  # undo the universal nextn cut

    gating = _read_int(meta, f"{arch}.expert_gating_func")
    if gating != 4:
        raise ValueError(
            f"{arch} synth: expert_gating_func={gating!r}, but the "
            "deepseek_v4 model class implements the V4-Flash sqrt-softplus "
            "gate (func 4) only.")
    config["scoring_func"] = "sqrtsoftplus"

    moe = _read_v3_moe(meta, shapes, arch)
    config["n_routed_experts"] = moe["n_experts"]
    config["num_experts_per_tok"] = moe["n_used"]
    config["moe_intermediate_size"] = moe["moe_ffn"]
    config["n_shared_experts"] = moe["n_shared"] or 1
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm
    config["num_hash_layers"] = _read_int(meta, f"{arch}.hash_layer_count") or 0

    # Low-rank attention decomposition. head_dim (512) came from the
    # universal attention.key_length read; kv is a single shared latent.
    config["q_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.q_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.q_lora_rank")
    config["o_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.output_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.output_lora_rank")
    config["o_groups"] = _require(
        _read_int(meta, f"{arch}.attention.output_group_count"),
        arch=arch, gguf_field=f"{arch}.attention.output_group_count")
    config["qk_rope_head_dim"] = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")
    config["sliding_window"] = _require(
        _read_int(meta, f"{arch}.attention.sliding_window"),
        arch=arch, gguf_field=f"{arch}.attention.sliding_window")

    # Lightning-indexer dims (ratio-4 layers).
    config["index_n_heads"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.head_count"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.head_count")
    config["index_head_dim"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.key_length"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.key_length")
    config["index_topk"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.top_k"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.top_k")

    # Per-layer attention-variant selection; entries beyond block_count
    # describe MTP layers living in the companion GGUF.
    ratios = _require(
        _read_int_array(meta, f"{arch}.attention.compress_ratios"),
        arch=arch, gguf_field=f"{arch}.attention.compress_ratios")
    if len(ratios) < block_count:
        raise ValueError(
            f"{arch} synth: compress_ratios has {len(ratios)} entries for "
            f"{block_count} layers.")
    config["compress_ratios"] = [int(r) for r in ratios[:block_count]]
    compress_theta = _read_float(meta, f"{arch}.attention.compress_rope_freq_base")
    if compress_theta is not None:
        config["compress_rope_theta"] = compress_theta

    # Yarn rope scaling applies to the compressed/sparse layers only (the
    # model class wires it there); local layers use the plain rope_theta.
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rope_scaling: dict[str, Any] = {"type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rope_scaling["factor"] = factor
        orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig is not None:
            rope_scaling["original_max_position_embeddings"] = orig
        beta_fast = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_fast")
        if beta_fast is not None:
            rope_scaling["beta_fast"] = beta_fast
        beta_slow = _read_float(meta, f"{arch}.rope.scaling.yarn_beta_slow")
        if beta_slow is not None:
            rope_scaling["beta_slow"] = beta_slow
        config["rope_scaling"] = rope_scaling

    # Hyper-connections (4 parallel residual streams, sinkhorn mixing).
    config["hc_mult"] = _require(
        _read_int(meta, f"{arch}.hyper_connection.count"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.count")
    hc_iters = _read_int(meta, f"{arch}.hyper_connection.sinkhorn_iterations")
    if hc_iters is not None:
        config["hc_sinkhorn_iters"] = hc_iters
    hc_eps = _read_float(meta, f"{arch}.hyper_connection.epsilon")
    if hc_eps is not None:
        config["hc_eps"] = hc_eps

    # Clipped SwiGLU: per-layer array in the GGUF, uniform on every known
    # V4 conversion; the model class takes one scalar.
    clamp = _read_swiglu_clamp(meta, arch, block_count=block_count)
    if clamp is not None:
        config["swiglu_limit"] = clamp

    nextn = _read_int(meta, f"{arch}.nextn_predict_layers")
    if nextn is not None:
        config["num_nextn_predict_layers"] = nextn

    # vocab_size: prefer the explicit GGUF field (the universal read derives
    # it from the token array, which header-only scans truncate).
    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab

    # Vision-Exp conversions ship a per-layer image-token router bias
    # (blk.N.exp_probs_b_vl.bias); its presence is the flag. Text-only
    # conversions never carry it and load with the flag off.
    config["vision_router_bias"] = any(
        k.startswith("blk.") and k.endswith(".exp_probs_b_vl.bias")
        for k in (shapes or {}))


# deepseek41 (DeepSeek-V4.1-Flash)


# The ds4 converter writes the reference config's own field names, and the
# llama.cpp convert patch writes the GGUF spellings. Same model, same tensors bar three
# engram names, so the dialect is translated here and one synth reads both.
_DEEPSEEK41_DS4_KEYS = {
    "hidden_size": "embedding_length",
    "num_hidden_layers": "block_count",
    "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv",
    "head_dim": "attention.key_length",
    "max_position_embeddings": "context_length",
    "rms_norm_eps": "attention.layer_norm_rms_epsilon",
    "rope_theta": "rope.freq_base",
    "qk_rope_head_dim": "rope.dimension_count",
    "q_lora_rank": "attention.q_lora_rank",
    "o_lora_rank": "attention.output_lora_rank",
    "o_groups": "attention.output_group_count",
    "sliding_window": "attention.sliding_window",
    "index_n_heads": "attention.indexer.head_count",
    "index_head_dim": "attention.indexer.key_length",
    "index_topk": "attention.indexer.top_k",
    "compress_ratios": "attention.compress_ratios",
    "compress_rope_theta": "attention.compress_rope_freq_base",
    "hc_mult": "hyper_connection.count",
    "hc_sinkhorn_iters": "hyper_connection.sinkhorn_iterations",
    "hc_eps": "hyper_connection.epsilon",
    "n_routed_experts": "expert_count",
    "num_experts_per_tok": "expert_used_count",
    "moe_intermediate_size": "expert_feed_forward_length",
    "n_shared_experts": "expert_shared_count",
    "routed_scaling_factor": "expert_weights_scale",
    "norm_topk_prob": "expert_weights_norm",
    "swiglu_limit": "swiglu_clamp_exp",
    "rope_scaling.factor": "rope.scaling.factor",
    "rope_scaling.beta_fast": "rope.scaling.yarn_beta_fast",
    "rope_scaling.beta_slow": "rope.scaling.yarn_beta_slow",
    "rope_scaling.original_max_position_embeddings":
        "rope.scaling.original_context_length",
}

_DEEPSEEK41_GATING = {"sqrtsoftplus": 4}


# llama.cpp PR #30817 writes the engram constants under qwen4exp's PLE keys,
# for one table that holds every engram layer's rows in layer order, so
# ple.head_offsets index that one table.
_DEEPSEEK41_PLE_KEYS = {
    "ple.layers": "engram.layer_ids",
    "ple.ngram_size": "engram.max_ngram_size",
    "ple.heads_per_ngram": "engram.head_count",
    "embedding_length_per_layer_input": "engram.key_length",
    "ple.layer_multipliers": "engram.multipliers",
    "ple.head_vocab_sizes": "engram.primes",
    "ple.head_offsets": "engram.offsets",
    "engram.pad_token_id": "engram.pad_id",
}


def _deepseek41_dialect(meta, shapes):
    """Translate a ds4-converted or PLE-keyed deepseek41 header into the
    engram spelling the synth reads. Each is identified by its own keys
    rather than by another key being absent, so a rename elsewhere cannot
    misfire it; a header with neither passes through untouched."""
    arch = "deepseek41"
    meta = as_kv_dict(meta)  # the shim rewrites keys: dict mode only
    if f"{arch}.ple.layers" in meta:
        meta = dict(meta)
        for src, dst in _DEEPSEEK41_PLE_KEYS.items():
            key, tgt = f"{arch}.{src}", f"{arch}.{dst}"
            if key in meta and tgt not in meta:
                # Moved, not copied: the universal fields read some PLE
                # keys as qwen4exp's.
                meta[tgt] = meta.pop(key)
    if not any(f"{arch}.{k}" in meta for k in ("engram.encoding", "config")):
        return meta

    out = dict(meta)
    for src, dst in _DEEPSEEK41_DS4_KEYS.items():
        key, tgt = f"{arch}.{src}", f"{arch}.{dst}"
        if key in out and tgt not in out:
            out[tgt] = out[key]
    # key_length doubles as value_length on the shared KV latent.
    out.setdefault(f"{arch}.attention.value_length",
                   out.get(f"{arch}.attention.key_length"))
    scoring = _read_string(meta, f"{arch}.scoring_func")
    if scoring is not None:
        gate = _DEEPSEEK41_GATING.get(scoring)
        if gate is None:
            raise ValueError(
                f"deepseek41 synth: scoring_func {scoring!r} is not the "
                "V4.1 sqrt-softplus gate")
        out.setdefault(f"{arch}.expert_gating_func", gate)
    if f"{arch}.rope.scaling.factor" in out:
        out.setdefault(f"{arch}.rope.scaling.type", "yarn")

    # The engram dims are not written out; they follow from the array
    # lengths and the projection shape, the same way the tables' bucket
    # ranges follow from the primes.
    tables = len(_read_int_array(meta, f"{arch}.engram.layer_ids") or ())
    primes = _read_int_array(meta, f"{arch}.engram.primes") or ()
    mults = _read_int_array(meta, f"{arch}.engram.multipliers") or ()
    if tables and primes and mults:
        cols = len(primes) // tables
        ngram = len(mults) // tables
        out.setdefault(f"{arch}.engram.max_ngram_size", ngram)
        out.setdefault(f"{arch}.engram.head_count", cols // (ngram - 1))
        wkv = (shapes or {}).get(f"blk.{_read_int_array(meta, f'{arch}.engram.layer_ids')[0]}"
                                 ".engram_kv.weight")
        if wkv is not None:
            out.setdefault(f"{arch}.engram.key_length", int(wkv[0]) // cols)
    return out


_DIALECTS = {"deepseek41": _deepseek41_dialect}


def _engram_row_width(config: dict) -> int:
    """Bytes per stored engram row: the key length for a native quant, or
    the byte-blob width the row encoding names."""
    from gmlx.models.deepseek_v41.engram_codec import row_width

    return row_width(config["engram_head_dim"], config["engram_row_encoding"])


# The llama.cpp conversion's one table for every engram layer.
_DEEPSEEK41_SHARED_TABLE = "per_layer_token_embd.weight"


def _synth_deepseek41(meta, shapes, config: dict) -> None:
    """Synthesize a deepseek_v41 config from a 'deepseek41'-arch GGUF.

    DeepSeek-V4.1-Flash: the V4 skeleton plus engram n-gram memory layers,
    a hyper-connection collapse that lags one sublayer, and compressed-KV
    and index streams that a few source layers own and the layers after
    them read.

    Roles come from tensor presence, the same derivation the llama.cpp
    runtime does: a layer compresses KV if it ships ``attn_compressor_kv``,
    owns index keys if it ships ``indexer.attn_k``, and computes the top-k
    if it ships ``indexer.attn_q_b``. ``compress_ratios`` carries one entry
    per DSpark stage past the trunk, so the core truncates it.

    The engram hash constants are UINT64 arrays; ``int()`` keeps them
    exact. Table row counts come from the tensors, which differ per layer:
    the reference draws bucket primes from one pool shared across layers,
    so the second table is a few thousand rows longer than the first.
    """
    arch = "deepseek41"
    _synth_deepseek_v4_core(meta, shapes, config, arch)
    n_layer = config["num_hidden_layers"]
    shapes = shapes or {}

    def _layers_with(suffix: str) -> list[int]:
        tail = "." + suffix
        out = []
        for name in shapes:
            if not (name.startswith("blk.") and name.endswith(tail)):
                continue
            bid = name[4:len(name) - len(tail)]
            if bid.isdigit() and int(bid) < n_layer:
                out.append(int(bid))
        return sorted(out)

    config["kv_source_layers"] = _layers_with("attn_compressor_kv.weight")
    config["index_key_layers"] = _layers_with("indexer.attn_k.weight")
    config["index_source_layers"] = _layers_with("indexer.attn_q_b.weight")
    if not config["kv_source_layers"]:
        raise ValueError(
            "deepseek41 synth: no attn_compressor_kv tensors, so no layer "
            "owns a compressed-KV stream")

    # Two-level candidate selection, which only engages past 16K compressed
    # positions. The llama.cpp conversion writes it under the indexer keys
    # and leaves them out when the model has none (-1). Older files have
    # the config's names or nothing, and the reference config's values are
    # the fallback.
    spelled = f"{arch}.attention.kv_source_layers" in meta
    for cfg, key, old, default in (
        ("candidate_source_layer", "candidate_source_layer",
         "candidate_source_layer_id", -1 if spelled else 20),
        ("candidate_topk_blocks", "candidate_top_k_blocks",
         "candidate_topk_blocks", 2048),
        ("candidate_block_size", "candidate_block_size",
         "candidate_block_size", 8),
    ):
        got = _read_int(meta, f"{arch}.attention.indexer.{key}")
        if got is None:
            got = _read_int(meta, f"{arch}.{old}")
        config[cfg] = default if got is None else int(got)

    layer_ids = _read_int_array(meta, f"{arch}.engram.layer_ids")
    if not layer_ids:
        # Engram tensors with no constants to hash them by: the loader would
        # drop the engram layers without a word.
        stray = [n for n in shapes if "engram" in n
                 or n == _DEEPSEEK41_SHARED_TABLE]
        if stray:
            raise ValueError(
                f"deepseek41 synth: the file has engram tensors ({stray[0]}, "
                f"{len(stray)} in all) but no {arch}.engram.layer_ids or "
                f"{arch}.ple.layers key")
        config["engram_layer_ids"] = []
        return
    config["engram_layer_ids"] = [int(i) for i in layer_ids]
    for cfg, key in (("engram_n_heads", "head_count"),
                     ("engram_head_dim", "key_length"),
                     ("engram_max_ngram_size", "max_ngram_size"),
                     ("engram_pad_id", "pad_id")):
        config[cfg] = _require(
            _read_int(meta, f"{arch}.engram.{key}"),
            arch=arch, gguf_field=f"{arch}.engram.{key}")
    for cfg, key in (("engram_multipliers", "multipliers"),
                     ("engram_primes", "primes")):
        vals = _read_int_array(meta, f"{arch}.engram.{key}")
        if not vals:
            raise ValueError(
                f"deepseek41 synth: missing {arch}.engram.{key} (needed to "
                f"hash n-grams into the engram tables)")
        config[cfg] = [int(v) for v in vals]
    # Bucket ranges tile each table in column order, so the offsets are a
    # running sum of the primes. The ds4 conversion leaves them out and its
    # runtime accumulates them the same way.
    offsets = _read_int_array(meta, f"{arch}.engram.offsets")
    if offsets:
        config["engram_offsets"] = [int(v) for v in offsets]
    else:
        per = len(config["engram_primes"]) // len(layer_ids)
        config["engram_offsets"] = [
            sum(config["engram_primes"][t * per: t * per + c])
            for t in range(len(layer_ids)) for c in range(per)]

    # The engram row codec. The ds4 conversion stores the table as raw bytes
    # under GGML's I8 type and names the layout here instead.
    config["engram_row_encoding"] = _read_string(
        meta, f"{arch}.engram.encoding") or None
    # The token map has one entry per vocab id, over the header scan's array
    # limit, so a planning-only scan does not see it. The load path reads the
    # full metadata; the model class refuses to build without it.
    token_map = _read_int_array(meta, f"{arch}.engram.token_map")
    config["engram_token_map"] = (
        [int(v) for v in token_map] if token_map else None)

    n_tables = len(config["engram_layer_ids"])
    n_ngram = config["engram_max_ngram_size"] - 1
    per_table = n_ngram * config["engram_n_heads"]
    if len(config["engram_multipliers"]) != n_tables * config["engram_max_ngram_size"]:
        raise ValueError(
            f"deepseek41 synth: {len(config['engram_multipliers'])} engram "
            f"multipliers for {n_tables} tables x "
            f"{config['engram_max_ngram_size']} lookbacks")
    for key in ("engram_primes", "engram_offsets"):
        if len(config[key]) != n_tables * per_table:
            raise ValueError(
                f"deepseek41 synth: {len(config[key])} {key} for {n_tables} "
                f"tables x {per_table} buckets")

    config["engram_folded_gate"] = all(
        f"blk.{lid}.engram_gate.weight" in shapes
        for lid in config["engram_layer_ids"])
    shared = shapes.get(_DEEPSEEK41_SHARED_TABLE)
    config["engram_shared_table"] = shared is not None
    if shared is not None:
        width = _engram_row_width(config)
        if int(shared[0]) != width:
            raise ValueError(
                f"deepseek41 synth: engram table row is {int(shared[0])} wide "
                f"but the key length is {width}")
        n_rows = int(shared[1])
        top = max(o + p for o, p in zip(config["engram_offsets"],
                                        config["engram_primes"]))
        if top != n_rows:
            raise ValueError(
                f"deepseek41 synth: engram buckets reach row {top} but the "
                f"shared table has {n_rows} rows")
        config["engram_table_rows"] = [n_rows]
        return

    rows = []
    for i, lid in enumerate(config["engram_layer_ids"]):
        shape = shapes.get(f"blk.{lid}.engram_embd.weight")
        if shape is None:
            raise ValueError(
                f"deepseek41 synth: engram layer {lid} has no "
                f"blk.{lid}.engram_embd.weight tensor")
        width = _engram_row_width(config)
        if int(shape[0]) != width:
            raise ValueError(
                f"deepseek41 synth: engram table row is {int(shape[0])} wide "
                f"but {config['engram_row_encoding'] or 'the key length'} "
                f"needs {width}")
        rows.append(int(shape[1]))
        # The bucket ranges tile the table exactly; a mismatch means the
        # constants and the tensor disagree and every gather would be wrong.
        lo = i * per_table
        top = max(config["engram_offsets"][lo + j] + config["engram_primes"][lo + j]
                  for j in range(per_table))
        if top != rows[-1]:
            raise ValueError(
                f"deepseek41 synth: engram layer {lid} buckets reach row "
                f"{top} but the table has {rows[-1]} rows")
    config["engram_table_rows"] = rows



# glm5-next (GLM-5.3-Flash 320B-A18B)

def _synth_glm5next(meta, shapes, config: dict, arch: str) -> None:
    """Synthesize a glm5_next config from a 'glm5-next'-arch GGUF (llama.cpp)
    or a 'glm5next'-arch one (the earlier PR 27754 conversion). ``arch`` is
    the file's own name, which prefixes every metadata key.

    Hybrid layer schedule from the per-layer head_count_kv array (0 marks a
    KDA/recurrent layer, 1 an MLA layer). MLA is NoPE-only: rope.dimension_count
    is written explicitly as 0 and there is no rope anywhere in the text tower.
    MLA layers carry a pooled lightning indexer (kpool-4 compressor with an
    additive positional table and a gate projection); its k_norm is a LayerNorm
    at attention.layer_norm_epsilon (1e-6), distinct from the 1e-5 rms eps.
    Sigmoid MoE with a selection-only correction bias and clamped SwiGLU;
    4-stream sinkhorn hyper-connections. block_count (46) includes the
    MTP/nextn layer; the universal nextn subtraction already yields 45 trunk
    layers + mtp_num_hidden_layers=1.

    The PR converter hard-refuses conversions that deviate from this shape
    (nope-only, kpool compression on, tail-select on, uniform layer plan), so
    the glm5next-specific keys are REQUIRED: a silent default loads cleanly
    and produces garbage. The llama.cpp converter writes tail-select and the
    indexer layer plan as keys instead, so a file that sets either away from
    that shape is refused here.
    """
    config["model_type"] = "glm5_next"

    # The universal default set head_dim to key_length (= kv_lora_rank, 512),
    # which is not a head dim. Drop it.
    config.pop("head_dim", None)

    # Layer schedule. A scalar head_count_kv means a mis-converted file - the
    # KDA/MLA split would be unrecoverable - so fail loud rather than guess.
    # The array has block_count entries; the tail entry describes the MTP
    # layer (an MLA layer) and is truncated here.
    n_layers = config["num_hidden_layers"]
    kv_arr = _read_int_array(meta, f"{arch}.attention.head_count_kv")
    if kv_arr is None or len(kv_arr) < n_layers:
        raise ValueError(
            f"glm5next synth: {arch}.attention.head_count_kv must be a "
            f"per-layer array (>= {n_layers} entries; 0 marks a KDA layer); "
            f"got {kv_arr!r}. Re-convert with the PR-27754 converter.")
    config["layer_types"] = [
        "linear_attention" if v == 0 else "full_attention"
        for v in kv_arr[:n_layers]]
    # The universal extractor took element 0 of the array, which is 0
    # whenever layer 0 is KDA - fix to the first MLA layer's value (1, MQA).
    nonzero = [v for v in kv_arr if v]
    if not nonzero:
        raise ValueError("glm5next synth: no full-attention layers in "
                         f"{arch}.attention.head_count_kv")
    config["num_key_value_heads"] = nonzero[0]

    # KDA
    config["kda_head_dim"] = _require(
        _read_int(meta, f"{arch}.kda.head_dim"),
        arch=arch, gguf_field=f"{arch}.kda.head_dim")
    config["ssm_conv_kernel"] = _require(
        _read_int(meta, f"{arch}.ssm.conv_kernel"),
        arch=arch, gguf_field=f"{arch}.ssm.conv_kernel")
    # Required: absent would silently select a different decay form (the
    # kimi-linear softplus branch), which loads cleanly and degenerates.
    config["kda_gate_lower_bound"] = _require(
        _read_float(meta, f"{arch}.kda.gate_lower_bound"),
        arch=arch, gguf_field=f"{arch}.kda.gate_lower_bound")

    # MLA (NoPE: qk_rope_head_dim must be 0; kept as a read so a future
    # roped conversion fails the model's own nope assertion loudly).
    config["q_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.q_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.q_lora_rank")
    config["kv_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.kv_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.kv_lora_rank")
    qk_rope = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")
    config["qk_rope_head_dim"] = qk_rope

    # qk_nope_head_dim / v_head_dim from the per-head MLA tensor shapes -
    # blk.0 is a KDA layer, so probe the first MLA layer.
    num_heads = config["num_attention_heads"]
    mla_layers = [i for i, t in enumerate(config["layer_types"])
                  if t == "full_attention"]
    q_b = v_b = None
    for i in mla_layers:
        q_b = shapes.get(f"blk.{i}.attn_q_b.weight")
        v_b = shapes.get(f"blk.{i}.attn_v_b.weight")
        if q_b is not None and v_b is not None:
            break
    if q_b is None or v_b is None:
        raise ValueError(
            "glm5next synth: need attn_q_b.weight + attn_v_b.weight on an MLA "
            f"layer (probed {mla_layers[:4]}...) to derive the MLA head dims.")
    config["qk_nope_head_dim"] = q_b[1] // num_heads - qk_rope
    config["v_head_dim"] = v_b[1]

    # Lightning indexer (pooled). k_norm is a LayerNorm with bias at
    # attention.layer_norm_epsilon - NOT the rms eps.
    config["index_n_heads"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.head_count"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.head_count")
    config["index_head_dim"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.key_length"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.key_length")
    config["index_topk"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.top_k"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.top_k")
    config["index_kpool"] = _require(
        _read_int(meta, f"{arch}.attention.indexer.kpool"),
        arch=arch, gguf_field=f"{arch}.attention.indexer.kpool")
    # The model always selects the partial tail pool and gives every MLA
    # layer its own indexer. llama.cpp defaults both keys to that shape when
    # they are absent, and gmlx has neither variant.
    if _read_bool(meta, f"{arch}.attention.indexer.kpool_select_tail") is False:
        raise NotImplementedError(
            f"{arch} synth: {arch}.attention.indexer.kpool_select_tail is "
            "false; gmlx always selects the tail pool.")
    idx_types = _read_bool_array(meta, f"{arch}.attention.indexer.types")
    if idx_types is not None and not all(idx_types):
        raise NotImplementedError(
            f"{arch} synth: {arch}.attention.indexer.types marks shared "
            "indexer layers; gmlx runs a full indexer on every MLA layer.")
    # index_share_mtp (newer uploads, true on GLM-5.3-Flash) is read and
    # kept but changes nothing: llama.cpp does not read it, and its NextN
    # block runs its own indexer from the blk.<n>.indexer.* tensors the file
    # ships, as gmlx.models.glm5_next.mtp does.
    share_mtp = _read_bool(meta, f"{arch}.attention.indexer.index_share_mtp")
    if share_mtp is not None:
        config["index_share_mtp"] = share_mtp
    knorm_eps = _read_float(meta, f"{arch}.attention.layer_norm_epsilon")
    config["index_knorm_eps"] = knorm_eps if knorm_eps is not None else 1e-6

    # MoE (sigmoid-gated fine-grained + selection-only correction bias)
    v3 = _read_v3_moe(meta, shapes, arch)
    if not v3["sigmoid"]:
        raise NotImplementedError(
            "glm5next synth: expert_gating_func != 2 (sigmoid); no such "
            "conversion exists - re-convert with the PR-27754 converter.")
    config["scoring_func"] = "sigmoid"
    config["n_routed_experts"] = v3["n_experts"]
    config["num_experts_per_tok"] = v3["n_used"]
    config["moe_intermediate_size"] = v3["moe_ffn"]
    config["n_shared_experts"] = v3["n_shared"]
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm

    # Clamped SwiGLU: per-layer arrays (routed + shared, sized for all
    # block_count layers incl. dense and MTP), uniform on every known
    # conversion; the model class takes one scalar.
    clamp = _read_swiglu_clamp(
        meta, arch, extra_keys=("swiglu_clamp_shexp",))
    if clamp is not None:
        config["swiglu_limit"] = clamp

    # Hyper-connections (4 parallel residual streams, sinkhorn mixing).
    config["hc_mult"] = _require(
        _read_int(meta, f"{arch}.hyper_connection.count"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.count")
    hc_iters = _read_int(meta, f"{arch}.hyper_connection.sinkhorn_iterations")
    if hc_iters is not None:
        config["hc_sinkhorn_iters"] = hc_iters
    hc_eps = _read_float(meta, f"{arch}.hyper_connection.epsilon")
    if hc_eps is not None:
        config["hc_eps"] = hc_eps

    # vocab_size: prefer the explicit GGUF field (the universal read derives
    # it from the token array, which header-only scans truncate).
    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab


# hy_v4_flash (Hy4-flash 512x71B)

def _synth_hy_v4_flash(meta, shapes, config: dict) -> None:
    """Synthesize a hy_v4_flash config from a 'hy_v4_flash'-arch GGUF.

    The HY4 skeleton (absorbed MLA, sigmoid MoE behind a leading dense
    block, 4-stream independent hyper-connections) with per-layer head
    counts over a hybrid sparse / sliding-window stack, a pooled indexer on
    the sparse layers, routed experts at a latent width and engram layers
    that share one n-gram table. Universal fields cover hidden, the trunk
    layer count (block_count less the MTP block), eps, the sparse layers'
    rope_theta, ctx and vocab.
    """
    arch = "hy_v4_flash"
    n_layer = config["num_hidden_layers"]
    config.pop("head_dim", None)

    def need_int(key):
        return _require(_read_int(meta, f"{arch}.{key}"),
                        arch=arch, gguf_field=f"{arch}.{key}")

    def need_float(key):
        return _require(_read_float(meta, f"{arch}.{key}"),
                        arch=arch, gguf_field=f"{arch}.{key}")

    def per_layer(key):
        vals = _read_int_array(meta, f"{arch}.{key}")
        if not vals or len(vals) < n_layer:
            raise ValueError(
                f"hy_v4_flash synth: {arch}.{key} has {len(vals or [])} "
                f"entries, need {n_layer}.")
        return vals[:n_layer]

    heads = [int(v) for v in per_layer("attention.head_count")]
    config["num_attention_heads"] = heads
    # The draft block's entry follows the trunk's.
    all_heads = _read_int_array(meta, f"{arch}.attention.head_count")
    if config.get("mtp_num_hidden_layers") and len(all_heads) > n_layer:
        config["mtp_num_attention_heads"] = int(all_heads[n_layer])
    config["q_lora_rank"] = need_int("attention.q_lora_rank")
    config["kv_lora_rank"] = need_int("attention.kv_lora_rank")
    qk_rope = need_int("rope.dimension_count")
    config["qk_rope_head_dim"] = qk_rope

    # nope / value widths from the per-head tensor shapes. GGUF order:
    #   attn_q_b: [q_lora, num_heads * (nope + rope)]
    #   attn_v_b: [kv_lora, v_head_dim, num_heads]
    q_b = shapes.get("blk.0.attn_q_b.weight")
    v_b = shapes.get("blk.0.attn_v_b.weight")
    if q_b is None or v_b is None:
        raise ValueError(
            "hy_v4_flash synth: need blk.0.attn_q_b.weight + "
            "blk.0.attn_v_b.weight to derive the MLA head dims.")
    config["qk_nope_head_dim"] = q_b[1] // heads[0] - qk_rope
    config["v_head_dim"] = v_b[1]

    config["sliding_window"] = need_int("attention.sliding_window")
    config["sliding_window_pattern"] = [
        bool(v) for v in per_layer("attention.sliding_window_pattern")]
    config["rope_theta_swa"] = need_float("rope.freq_base_swa")

    top_k = _read_int(meta, f"{arch}.attention.indexer.top_k")
    if top_k:
        config["index_topk"] = top_k
        config["index_n_heads"] = need_int("attention.indexer.head_count")
        config["index_head_dim"] = need_int("attention.indexer.key_length")
        config["index_kpool"] = need_int("attention.indexer.kpool")
        tail = _read_bool(meta, f"{arch}.attention.indexer.kpool_select_tail")
        config["index_select_tail"] = bool(tail)
        config["index_types"] = [
            bool(v) for v in per_layer("attention.indexer.types")]

    moe = _read_v3_moe(meta, shapes, arch)
    if not moe["sigmoid"]:
        raise NotImplementedError(
            "hy_v4_flash synth: expert_gating_func != 2 (sigmoid).")
    config["scoring_func"] = "sigmoid"
    config["n_routed_experts"] = moe["n_experts"]
    config["num_experts_per_tok"] = moe["n_used"]
    config["moe_intermediate_size"] = moe["moe_ffn"]
    config["n_shared_experts"] = moe["n_shared"]
    config["moe_latent_size"] = (
        _read_int(meta, f"{arch}.expert_latent_length") or 0)
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm
    clamp = _read_swiglu_clamp(meta, arch, block_count=n_layer)
    if clamp is not None:
        config["swiglu_limit"] = clamp

    config["hc_mult"] = need_int("hyper_connection.count")
    config["hc_eps"] = need_float("hyper_connection.epsilon")
    config["hc_magnitude"] = need_float("hyper_connection.magnitude")

    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab
    config["num_nextn_predict_layers"] = config.get("mtp_num_hidden_layers", 0)

    # Engram: the layers, the hash constants and the token map. Offsets
    # are already rebased into the one table every layer shares.
    layer_ids = _read_int_array(meta, f"{arch}.ple.layers")
    if not layer_ids:
        return
    layer_ids = [int(v) for v in layer_ids]
    ngram = need_int("ple.ngram_size")
    n_heads = need_int("ple.heads_per_ngram")
    head_dim = need_int("embedding_length_per_layer_input")
    cols = (ngram - 1) * n_heads
    mult = _read_int_array(meta, f"{arch}.ple.layer_multipliers") or []
    offsets = _read_int_array(meta, f"{arch}.ple.head_offsets") or []
    primes = _read_int_array(meta, f"{arch}.ple.head_vocab_sizes") or []
    n_e = len(layer_ids)
    if (cols <= 0 or len(mult) != n_e * ngram or len(primes) != n_e * cols
            or len(offsets) != n_e * cols):
        raise ValueError(
            f"hy_v4_flash synth: engram metadata is inconsistent "
            f"({n_e} layers, ngram {ngram}, {n_heads} heads per ngram, "
            f"{len(mult)} multipliers, {len(primes)} bucket sizes, "
            f"{len(offsets)} offsets)")
    if any(i >= n_layer for i in layer_ids) or sorted(set(layer_ids)) != layer_ids:
        raise ValueError(
            f"hy_v4_flash synth: engram layers {layer_ids} are out of range "
            f"or out of order for {n_layer} layers")
    n_rows = max(int(o) + int(p) for o, p in zip(offsets, primes))
    table = shapes.get("per_layer_token_embd.weight")
    if table is not None and (int(table[0]) != head_dim
                              or int(table[1]) != n_rows):
        raise ValueError(
            f"hy_v4_flash synth: the engram table is {int(table[0])} x "
            f"{int(table[1])} but the metadata describes {head_dim} x "
            f"{n_rows}")
    token_map = _read_int_array(meta, f"{arch}.engram.token_map")
    config["engram_layer_ids"] = layer_ids
    config["engram_max_ngram_size"] = ngram
    config["engram_n_heads"] = n_heads
    config["engram_head_dim"] = head_dim
    config["engram_multipliers"] = [int(v) for v in mult]
    config["engram_primes"] = [int(v) for v in primes]
    config["engram_offsets"] = [int(v) for v in offsets]
    config["engram_pad_id"] = need_int("engram.pad_token_id")
    config["engram_token_map"] = (
        [int(v) for v in token_map] if token_map else None)
    config["engram_table_rows"] = n_rows


# hyv4 (HY4-preview 256x29B) and hy_v4 (Hy4, the name llama.cpp merged)

def _synth_hyv4(meta, shapes, config: dict, arch: str = "hyv4") -> None:
    """Synthesize a hy_v4 config from a 'hyv4' or 'hy_v4' GGUF.

    Absorbed MLA in the DeepSeek-V3.2 shape (q_a/q_b, a kv_lora latent plus
    a rope half, per-head k_b/v_b) with a per-token DSA lightning indexer,
    sigmoid MoE behind a leading dense block, and 4-stream independent
    hyper-connections. Universal fields cover hidden/layers/heads/eps/
    rope_theta/ctx/vocab and intermediate_size (the dense block's MLP
    width); this adds the MLA decomposition, the indexer, the MoE block and
    the iHC parameters.

    The 'hy_v4' files list indexer ownership as the bool array
    ``indexer.types`` where the preview wrote ``indexer.is_full``. The VL
    conversion writes ``rope.dimension_sections`` and stores each head's
    rope rows in NeoX order, so the rope runs non-traditional there: q and
    k share the order, so the scores match the consecutive-pair rope.
    """

    # The universal default set head_dim from key_length (= kv_lora +
    # qk_rope), which is the latent width, not a head dim.
    config.pop("head_dim", None)

    num_heads = config["num_attention_heads"]

    # MLA head-dim decomposition
    config["q_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.q_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.q_lora_rank")
    config["kv_lora_rank"] = _require(
        _read_int(meta, f"{arch}.attention.kv_lora_rank"),
        arch=arch, gguf_field=f"{arch}.attention.kv_lora_rank")
    qk_rope = _require(
        _read_int(meta, f"{arch}.rope.dimension_count"),
        arch=arch, gguf_field=f"{arch}.rope.dimension_count")
    config["qk_rope_head_dim"] = qk_rope

    # nope / value widths from the per-head tensor shapes, which hold across
    # llama.cpp metadata-key variations. GGUF-native order:
    #   attn_q_b: [q_lora, num_heads * q_head_dim]  (q_head_dim = nope + rope)
    #   attn_v_b: [kv_lora, v_head_dim, num_heads]
    q_b = shapes.get("blk.0.attn_q_b.weight")
    v_b = shapes.get("blk.0.attn_v_b.weight")
    if q_b is None or v_b is None:
        raise ValueError(
            "hyv4 synth: need blk.0.attn_q_b.weight + blk.0.attn_v_b.weight "
            "to derive the MLA head dims. Pass hf_source.")
    config["qk_nope_head_dim"] = q_b[1] // num_heads - qk_rope
    config["v_head_dim"] = v_b[1]

    sections = _read_int_array(meta, f"{arch}.rope.dimension_sections")
    if sections and any(sections):
        sections = [int(v) for v in sections]
        while sections and sections[-1] == 0:
            sections.pop()
        if 2 * sum(sections) != qk_rope:
            raise ValueError(
                f"hyv4 synth: {arch}.rope.dimension_sections {sections} must "
                f"sum to half the rope width {qk_rope}.")
        config["rope_traditional"] = False
        config["rope_sections"] = sections

    # DSA lightning indexer. is_full is written explicitly by the converter -
    # never inferred from tensor presence - and layer 0 must own one because
    # nothing precedes it to share a selection from.
    top_k = _read_int(meta, f"{arch}.attention.indexer.top_k")
    if top_k:
        config["index_topk"] = top_k
        config["index_n_heads"] = _require(
            _read_int(meta, f"{arch}.attention.indexer.head_count"),
            arch=arch, gguf_field=f"{arch}.attention.indexer.head_count")
        config["index_head_dim"] = _require(
            _read_int(meta, f"{arch}.attention.indexer.key_length"),
            arch=arch, gguf_field=f"{arch}.attention.indexer.key_length")
        is_full = _read_int_array(meta, f"{arch}.attention.indexer.is_full")
        if is_full is None:
            is_full = _read_bool_array(
                meta, f"{arch}.attention.indexer.types")
        n_layer = config["num_hidden_layers"]
        if not is_full or len(is_full) < n_layer:
            raise ValueError(
                f"hyv4 synth: {arch}.attention.indexer.is_full (or "
                f".types) has {len(is_full or [])} entries, need "
                f"{n_layer}.")
        is_full = [int(v) for v in is_full[:n_layer]]
        if not is_full[0]:
            raise ValueError(
                "hyv4 synth: layer 0 must own an indexer; nothing precedes "
                "it to share a selection from.")
        config["index_is_full"] = is_full

    # MoE (sigmoid-gated fine-grained + selection-only correction bias)
    moe = _read_v3_moe(meta, shapes, arch)
    if not moe["sigmoid"]:
        raise NotImplementedError(
            "hyv4 synth: expert_gating_func != 2 (sigmoid). HY4 routes "
            "sigmoid-only; re-convert with the hyv4 converter.")
    config["scoring_func"] = "sigmoid"
    config["n_routed_experts"] = moe["n_experts"]
    config["num_experts_per_tok"] = moe["n_used"]
    config["moe_intermediate_size"] = moe["moe_ffn"]
    config["n_shared_experts"] = moe["n_shared"]
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm

    # Clamped SwiGLU on the routed experts only: the converter leaves
    # swiglu_clamp_shexp unwritten, so the shared and dense MLPs are plain.
    clamp = _read_swiglu_clamp(
        meta, arch, block_count=config["num_hidden_layers"])
    if clamp is not None:
        config["swiglu_limit"] = clamp

    # iHC: 4 parallel residual streams, no sinkhorn term.
    config["hc_mult"] = _require(
        _read_int(meta, f"{arch}.hyper_connection.count"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.count")
    config["hc_eps"] = _require(
        _read_float(meta, f"{arch}.hyper_connection.epsilon"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.epsilon")
    config["hc_magnitude"] = _require(
        _read_float(meta, f"{arch}.hyper_connection.magnitude"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.magnitude")

    # vocab_size: prefer the explicit GGUF field (the universal read derives
    # it from the token array, which header-only scans truncate).
    vocab = _read_int(meta, f"{arch}.vocab_size")
    if vocab is not None:
        config["vocab_size"] = vocab


# glm4moe (GLM-4.5 / 4.6; MHA + DeepSeek-V3-style fine-grained MoE)

def _synth_glm4moe(meta, shapes, config: dict) -> None:
    """Synthesize a glm4_moe config from a 'glm4moe'-arch GGUF.

    Same fine-grained V3 MoE block as deepseek2 (sigmoid gating + correction
    bias + group routing + a shared expert behind a leading dense block), but
    with a *standard* MHA attention (q/k/v/o, optional qk-norm, partial rotary)
    instead of MLA - so the universal fields already cover the backbone
    (hidden/layers/heads/kv_heads/intermediate/eps/head_dim/rope_theta/ctx/vocab)
    and this only adds the attention details + the MoE block. The MTP/NextN layer
    is excluded from num_hidden_layers via the universal nextn_predict_layers
    subtraction; its tensors are skipped/dropped on load.
    """
    arch = "glm4moe"

    # Partial rotary: only rope.dimension_count of head_dim is rotated. mlx_lm
    # glm4_moe requires both head_dim (set by the universal extractor from
    # key_length) and partial_rotary_factor.
    head_dim = config.get("head_dim")
    if not head_dim:
        nh = config["num_attention_heads"]
        head_dim = config["hidden_size"] // nh
        config["head_dim"] = head_dim
    rope_dim = _read_int(meta, f"{arch}.rope.dimension_count")
    config["partial_rotary_factor"] = (rope_dim / head_dim) if rope_dim else 1.0

    # qk-norm and attention bias from the tensor inventory (GLM-4.5 uses qk-norm;
    # the bias presence varies by checkpoint).
    config["use_qk_norm"] = _has_tensor(shapes, "blk.0.attn_q_norm.weight")
    config["attention_bias"] = _has_tensor(shapes, "blk.0.attn_q.bias")

    # V3-style MoE block
    config["n_routed_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    config["moe_intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
    config["n_shared_experts"] = (
        _read_int(meta, f"{arch}.expert_shared_count") or 1)
    config["first_k_dense_replace"] = (
        _read_int(meta, f"{arch}.leading_dense_block_count") or 0)
    config["n_group"] = _read_int(meta, f"{arch}.expert_group_count") or 1
    config["topk_group"] = (
        _read_int(meta, f"{arch}.expert_group_used_count") or 1)
    scale = _read_float(meta, f"{arch}.expert_weights_scale")
    config["routed_scaling_factor"] = scale if scale is not None else 1.0
    norm = _read_bool(meta, f"{arch}.expert_weights_norm")
    config["norm_topk_prob"] = True if norm is None else norm
    config["scoring_func"] = "sigmoid"
    config["topk_method"] = "noaux_tc"

    # rope scaling (yarn) passthrough when present. glm4_moe's ModelArgs requires
    # the field, so default it to None for the (common) non-yarn case.
    config["rope_scaling"] = None
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"type": scaling_type, "rope_type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig is not None:
            rp["original_max_position_embeddings"] = orig
        config["rope_scaling"] = rp


# gpt-oss (OpenAI gpt-oss 20B / 120B; MoE + attention sinks + sliding/full + MXFP4)

def _synth_gpt_oss(meta, shapes, config: dict) -> None:
    """Synthesize a gpt_oss config from a 'gpt-oss'-arch GGUF.

    Universal fields cover hidden/layers/heads(64)/kv_heads(8)/eps/head_dim
    (key_length 64)/rope_theta(freq_base)/ctx/vocab and tie (untied: output.weight
    present). This adds the MoE block, the sliding window, the YaRN rope scaling,
    and the per-layer sliding/full attention pattern.

    The attention has per-head learned sinks and alternates sliding-window and
    full attention (mlx_lm builds `self.sinks` and reads `layer_types`); the
    experts are MXFP4 SwitchGLU (handled by the loader's native-fp repack +
    module, not here). No `query_pre_attn_scalar` / softcap - gpt-oss uses a
    plain 1/sqrt(head_dim) attention scale.
    """
    arch = "gpt-oss"

    config["num_local_experts"] = _require(
        _read_int(meta, f"{arch}.expert_count"),
        arch=arch, gguf_field=f"{arch}.expert_count")
    config["num_experts_per_tok"] = _require(
        _read_int(meta, f"{arch}.expert_used_count"),
        arch=arch, gguf_field=f"{arch}.expert_used_count")
    # Expert MLP width - gpt-oss has no dense MLP; the SwitchGLU hidden dim is
    # `intermediate_size`, which is the expert (not the absent dense) width.
    config["intermediate_size"] = _require(
        _read_int(meta, f"{arch}.expert_feed_forward_length"),
        arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")

    sliding = _read_int(meta, f"{arch}.attention.sliding_window")
    if sliding is not None:
        config["sliding_window"] = sliding

    # YaRN rope: GGUF carries type/factor/original_context_length; the betas are
    # gpt-oss's standard yarn defaults (mlx_lm's initialize_rope supplies them).
    scaling_type = _read_string(meta, f"{arch}.rope.scaling.type")
    if scaling_type and scaling_type != "none":
        rp: dict[str, Any] = {"rope_type": scaling_type, "type": scaling_type}
        factor = _read_float(meta, f"{arch}.rope.scaling.factor")
        if factor is not None:
            rp["factor"] = factor
        orig = _read_int(meta, f"{arch}.rope.scaling.original_context_length")
        if orig is not None:
            rp["original_max_position_embeddings"] = orig
        config["rope_scaling"] = rp

    # Per-layer attention pattern: gpt-oss alternates sliding/full starting with
    # sliding (layer 0). GGUF carries no explicit pattern array, so synthesize the
    # canonical alternation; mlx_lm's gpt_oss default is identical, but set it
    # explicitly so make_cache / mask selection is unambiguous.
    n_layers = config["num_hidden_layers"]
    config["layer_types"] = [
        "sliding_attention" if i % 2 == 0 else "full_attention"
        for i in range(n_layers)]

    # vocab_size from the lm_head rows (output.weight), authoritative vs a
    # possibly-padded tokenizer token list.
    out_shape = shapes.get("output.weight")
    if out_shape is not None and len(out_shape) == 2:
        config["vocab_size"] = out_shape[1]   # GGUF native [hidden, vocab]


# Reporting

def _print_summary(config: dict, arch: str) -> None:
    # Wrapper configs (e.g. gemma3n) nest the backbone under `text_config`.
    inner = config.get("text_config", config)
    bits = [
        f"model_type={config.get('model_type')}",
        f"hidden={inner.get('hidden_size')}",
        f"layers={inner.get('num_hidden_layers')}",
        f"heads={inner.get('num_attention_heads')}",
        f"kv_heads={inner.get('num_key_value_heads')}",
        f"vocab={inner.get('vocab_size')}",
    ]
    if "num_kv_shared_layers" in inner:
        bits.append(f"kv_shared={inner['num_kv_shared_layers']}")
    if inner.get("enable_moe_block") or inner.get("num_experts"):
        bits.append(f"experts={inner.get('num_experts')}")
    loadlog.verbose_print("[config] synthesized: " + " ".join(bits))


# The per-arch dispatch: GGUF arch string -> synthesizer. Single source of
# truth for which arches synthesize_config() completes (`_supported()` is its
# key set). Multi-arch synthesizers bind their arch via lambda so every entry
# is callable as fn(meta, shapes, config).
# qwen4exp (Qwen3.8-Flash-Next)

def _synth_qwen4exp(meta, shapes, config: dict) -> None:
    """The qwen35 hybrid fields, plus hyper-connections, the QSA indexer and
    the PLE n-gram table. Field names match ``gmlx.models.qwen4_exp.model.ModelArgs``.
    The three PLE hash constant arrays are UINT64 in the GGUF; the reader
    hands them back as numpy uint64, ``int()`` keeps them exact."""
    arch = "qwen4exp"
    _synth_qwen35(meta, shapes, config, arch, layer_list=True)
    config["tokenizer_pre"] = _read_string(meta, "tokenizer.ggml.pre") or ""

    n_layer = config["num_hidden_layers"]
    head_dim = config.get("head_dim") or (
        config["hidden_size"] // config["num_attention_heads"])
    n_rot = _read_int(meta, f"{arch}.rope.dimension_count")
    if n_rot:
        config["partial_rotary_factor"] = n_rot / head_dim
    config["mrope_section"] = config["rope_parameters"]["mrope_section"]

    # Linear attention where recurrent_layers says so; the interval
    # pattern only when the file has no list (llama.cpp's order). One
    # value covers every layer, as llama.cpp's get_key_or_arr reads it.
    recurrent = _read_bool_array(meta, f"{arch}.attention.recurrent_layers")
    if recurrent:
        if len(recurrent) == 1:
            recurrent = recurrent * n_layer
        if len(recurrent) < n_layer:
            raise ValueError(
                f"qwen4exp synth: attention.recurrent_layers has "
                f"{len(recurrent)} entries for {n_layer} layers")
        config["layer_types"] = [
            "linear_attention" if recurrent[i] else "full_attention"
            for i in range(n_layer)]

    # Qwen4 dense models have no experts: one SiLU GLU per layer, its width
    # per layer when feed_forward_length is an array.
    n_expert = _read_int(meta, f"{arch}.expert_count") or 0
    if n_expert == 0:
        ff = _read_int_array(meta, f"{arch}.feed_forward_length")
        if ff is None:
            ff = [_require(
                _read_int(meta, f"{arch}.feed_forward_length"),
                arch=arch, gguf_field=f"{arch}.feed_forward_length")]
        ff = [int(v) for v in ff]
        if len(ff) == 1:
            ff = ff * n_layer
        if len(ff) < n_layer or min(ff[:n_layer]) <= 0:
            raise ValueError(
                f"qwen4exp synth: feed_forward_length {ff} does not give "
                f"each of the {n_layer} dense layers a width")
        config["num_experts"] = 0
        config["num_experts_per_tok"] = 0
        config["intermediate_size"] = ff[:n_layer]
        # The MTP block past the trunk has its own entry.
        config["mtp_intermediate_size"] = ff[n_layer] if len(ff) > n_layer \
            else ff[n_layer - 1]
    else:
        config["num_experts"] = n_expert
        config["num_experts_per_tok"] = _require(
            _read_int(meta, f"{arch}.expert_used_count"),
            arch=arch, gguf_field=f"{arch}.expert_used_count")
        config["moe_intermediate_size"] = _require(
            _read_int(meta, f"{arch}.expert_feed_forward_length"),
            arch=arch, gguf_field=f"{arch}.expert_feed_forward_length")
        config["shared_expert_intermediate_size"] = (
            _read_int(meta, f"{arch}.expert_shared_feed_forward_length")
            or config["moe_intermediate_size"])
    config["norm_topk_prob"] = True

    config["hc_count"] = _require(
        _read_int(meta, f"{arch}.hyper_connection.count"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.count")
    config["hc_lowrank"] = _require(
        _read_int(meta, f"{arch}.hyper_connection.low_rank"),
        arch=arch, gguf_field=f"{arch}.hyper_connection.low_rank")

    # QSA indexer: per-layer compress ratios (0 = dense layer / GDN layer).
    # A file without the indexer keys loads dense, as llama.cpp does.
    ratios = _read_int_array(meta, f"{arch}.attention.compress_ratios")
    if ratios:
        if len(ratios) < n_layer:
            raise ValueError(
                f"qwen4exp synth: attention.compress_ratios has {len(ratios)} "
                f"entries for {n_layer} layers")
        config["compress_ratios"] = [int(r) for r in ratios[:n_layer]]
        config["indexer_n_heads"] = _require(
            _read_int(meta, f"{arch}.attention.indexer.head_count"),
            arch=arch, gguf_field=f"{arch}.attention.indexer.head_count")
        config["indexer_head_dim"] = _require(
            _read_int(meta, f"{arch}.attention.indexer.key_length"),
            arch=arch, gguf_field=f"{arch}.attention.indexer.key_length")
        config["indexer_budget"] = _require(
            _read_int(meta, f"{arch}.attention.indexer.top_k"),
            arch=arch, gguf_field=f"{arch}.attention.indexer.top_k")
    else:
        config["compress_ratios"] = [0] * n_layer

    # PLE n-gram hash embeddings (layer ids are 0-based in the GGUF).
    ple_layers = _read_int_array(meta, f"{arch}.ple.layers")
    if ple_layers:
        config["ple_layer_ids"] = [int(i) for i in ple_layers]
        for cfg, key in (("ple_ngram_size", "ngram_size"),
                         ("ple_heads_per_ngram", "heads_per_ngram"),
                         ("ple_conv_kernel", "conv_kernel"),
                         ("ple_eos_token_id", "eos_token_id")):
            config[cfg] = _require(
                _read_int(meta, f"{arch}.ple.{key}"),
                arch=arch, gguf_field=f"{arch}.ple.{key}")
        config["ple_image_token_id"] = _read_int(meta, f"{arch}.ple.image_token_id")
        for cfg, key in (("ple_layer_multipliers", "layer_multipliers"),
                         ("ple_head_offsets", "head_offsets"),
                         ("ple_head_vocab_sizes", "head_vocab_sizes")):
            vals = _read_int_array(meta, f"{arch}.ple.{key}")
            if not vals:
                raise ValueError(
                    f"qwen4exp synth: missing {arch}.ple.{key} (needed to "
                    f"hash n-grams into the PLE table)")
            config[cfg] = [int(v) for v in vals]
        n_heads = (config["ple_ngram_size"] - 1) * config["ple_heads_per_ngram"]
        if (len(config["ple_head_offsets"]) != n_heads
                or len(config["ple_head_vocab_sizes"]) != n_heads):
            raise ValueError(
                f"qwen4exp synth: {n_heads} PLE heads but "
                f"{len(config['ple_head_offsets'])} offsets / "
                f"{len(config['ple_head_vocab_sizes'])} vocab sizes")
        table = shapes.get("per_layer_token_embd.weight")
        if table is None:
            raise ValueError(
                "qwen4exp synth: ple.layers set but per_layer_token_embd.weight "
                "is missing")
        config["ple_embed_dim"] = int(table[0])
        config["ple_table_rows"] = int(table[1])
        dim_meta = _read_int(meta, f"{arch}.embedding_length_per_layer_input")
        if dim_meta and dim_meta != config["ple_embed_dim"]:
            raise ValueError(
                f"qwen4exp synth: embedding_length_per_layer_input={dim_meta} "
                f"but the PLE table row is {config['ple_embed_dim']} wide")
    else:
        config["ple_layer_ids"] = []


# nemochonk (Mistral NemoChonk-Nano-95B-A7B)

def _synth_nemochonk(meta, shapes, config: dict) -> None:
    """Synthesize a nemochonk config from GGUF metadata and tensor shapes."""
    arch = "nemochonk"

    def key(name: str) -> str:
        return f"{arch}.{name}"

    def req(read_fn, name: str):
        return _require(read_fn(meta, key(name)), arch=arch, gguf_field=key(name))

    n_layers = int(config["num_hidden_layers"])
    nextn = int(config.get("mtp_num_hidden_layers", 0) or 0)
    if n_layers <= 0:
        raise ValueError(
            f"nemochonk synth: invalid trunk layer count {n_layers} "
            f"(nextn_predict_layers={nextn})")

    head_dim = int(config.get("head_dim") or req(_read_int, "attention.key_length"))
    config["head_dim"] = head_dim
    v_dim = _read_int(meta, key("attention.value_length"))
    config["v_head_dim"] = int(v_dim) if v_dim is not None else head_dim

    ln_eps = _read_float(meta, key("attention.layer_norm_epsilon"))
    if ln_eps is not None:
        config["layer_norm_eps"] = float(ln_eps)

    def per_block_ints(name: str, *, required: bool = True) -> list[int]:
        arr = _read_int_array(meta, key(name))
        if arr is not None:
            vals = [int(v) for v in arr]
        else:
            s = _read_int(meta, key(name))
            if s is None:
                if required:
                    req(_read_int, name)
                vals = [0] * (n_layers + nextn)
            else:
                vals = [int(s)] * (n_layers + nextn)
        if len(vals) == 1:
            vals = vals * (n_layers + nextn)
        if len(vals) < n_layers:
            raise ValueError(
                f"nemochonk synth: {key(name)} has {len(vals)} entries for "
                f"{n_layers} trunk layers")
        return vals

    kv_heads = per_block_ints("attention.head_count_kv", required=True)
    ff_dense = per_block_ints("feed_forward_length", required=False)
    ff_exp = per_block_ints("expert_feed_forward_length", required=False)

    config["num_key_value_heads"] = kv_heads[:n_layers]
    config["intermediate_size"] = ff_dense[:n_layers]
    config["moe_intermediate_size"] = ff_exp[:n_layers]
    config["layer_types"] = [
        "mamba" if kv == 0 else "full_attention"
        for kv in kv_heads[:n_layers]
    ]

    if nextn > 0:
        if len(kv_heads) > n_layers:
            config["mtp_num_key_value_heads"] = kv_heads[n_layers]
        else:
            config["mtp_num_key_value_heads"] = next(
                (kv for kv in reversed(kv_heads[:n_layers]) if kv > 0), 1)
        config["mtp_intermediate_size"] = (
            ff_dense[n_layers] if len(ff_dense) > n_layers else 0)
        config["mtp_moe_intermediate_size"] = (
            ff_exp[n_layers] if len(ff_exp) > n_layers else ff_exp[n_layers - 1])
        config["mtp_has_pre_exp_norm"] = (
            _has_tensor(shapes, f"blk.{n_layers}.ffn_pre_exp_norm.weight")
            if shapes else True)

    n_experts = _read_int(meta, key("expert_count")) or 0
    config["num_experts"] = int(n_experts)
    if n_experts > 0 or any(v > 0 for v in ff_exp):
        if n_experts <= 0:
            raise ValueError(
                "nemochonk synth: expert_feed_forward_length > 0 but "
                "nemochonk.expert_count is missing or zero")
        config["num_experts_per_tok"] = int(req(_read_int, "expert_used_count"))
        n_shared = _read_int(meta, key("expert_shared_count"))
        config["num_shared_experts"] = 1 if n_shared is None else int(n_shared)
        config["moe_latent_size"] = int(req(_read_int, "moe_latent_size"))
        scale = _read_float(meta, key("expert_weights_scale"))
        config["routed_scaling_factor"] = 1.0 if scale is None else float(scale)
        norm_prob = _read_bool(meta, key("expert_weights_norm"))
        config["norm_topk_prob"] = True if norm_prob is None else bool(norm_prob)
        gating = _read_int(meta, key("expert_gating_func"))
        if gating not in (None, 2):
            raise NotImplementedError(
                f"nemochonk synth: expert_gating_func={gating} is not "
                "supported; expected 2 (sigmoid)")
        bias_space = _read_string(meta, key("router_bias_space")) or "score"
        if bias_space not in ("score", "logit"):
            raise ValueError(
                f"nemochonk synth: unknown router_bias_space {bias_space!r} "
                "(expected 'score' or 'logit')")
        config["router_bias_space"] = bias_space
    else:
        config["num_experts_per_tok"] = 0
        config["num_shared_experts"] = 0
        config["moe_latent_size"] = 0

    if any(kv > 0 for kv in kv_heads):
        config["indexer_n_heads"] = int(req(_read_int, "attention.indexer.head_count"))
        config["indexer_head_dim"] = int(req(_read_int, "attention.indexer.key_length"))
        config["indexer_top_k"] = int(req(_read_int, "attention.indexer.top_k"))

    ssm_layers = [i for i, kv in enumerate(kv_heads[:n_layers]) if kv == 0]
    if ssm_layers:
        config["ssm_conv_kernel"] = int(req(_read_int, "ssm.conv_kernel"))
        n_group = int(req(_read_int, "ssm.group_count"))
        d_state = int(req(_read_int, "ssm.state_size"))
        config["ssm_n_group"] = n_group
        config["ssm_state_size"] = d_state
        config["ssm_time_step_rank"] = int(req(_read_int, "ssm.time_step_rank"))
        config["ssm_inner_size"] = int(req(_read_int, "ssm.inner_size"))
        decay_min = _read_float(meta, key("ssm.decay_min"))
        config["ssm_decay_min"] = 0.0 if decay_min is None else float(decay_min)
        r_hh = 3
        k_shape = shapes.get(f"blk.{ssm_layers[0]}.attn_k.weight")
        if k_shape is not None:
            k_eff = list(k_shape)
            while len(k_eff) > 1 and k_eff[-1] == 1:
                k_eff.pop()
            if len(k_eff) == 2:
                out_dim = int(k_eff[1])
                denom = n_group * d_state
                if denom <= 0 or out_dim % denom != 0:
                    raise ValueError(
                        f"nemochonk synth: blk.{ssm_layers[0]}.attn_k.weight "
                        f"output dim {out_dim} is not divisible by "
                        f"ssm_n_group * ssm_state_size ({denom})")
                r_hh = out_dim // denom
        config["ssm_householder_count"] = r_hh

    hc_count = int(req(_read_int, "hyper_connection.count"))
    if hc_count != 3:
        raise ValueError(
            f"nemochonk synth: hyper_connection.count={hc_count} is not supported "
            "(expected 3)")
    config["hyper_connection_count"] = hc_count

    if not shapes:
        # Header-only scans omit tensor shapes; NemoChonk ships untied output.weight.
        config["tie_word_embeddings"] = False
    if "vocab_size" not in config:
        out_shape = shapes.get("output.weight")
        out_eff = list(out_shape) if out_shape is not None else []
        while len(out_eff) > 1 and out_eff[-1] == 1:
            out_eff.pop()
        if len(out_eff) == 2:
            config["vocab_size"] = int(out_eff[1])
        else:
            v_kv = _read_int(meta, key("vocab_size"))
            if v_kv is not None:
                config["vocab_size"] = int(v_kv)


_SYNTH = {
    "gemma4": _synth_gemma4,
    "qwen3": _synth_qwen3,
    "qwen3vl": lambda m, s, c: _synth_qwen3(m, s, c, "qwen3vl"),
    "qwen3moe": lambda m, s, c: _synth_qwen3moe(m, s, c, "qwen3moe"),
    "qwen3vlmoe": lambda m, s, c: _synth_qwen3moe(m, s, c, "qwen3vlmoe"),
    "qwen2": _synth_qwen2,
    "qwen2moe": _synth_qwen2moe,
    "gemma2": _synth_gemma2,
    "gemma": _synth_gemma,
    "phi3": _synth_phi3,
    "glm4": _synth_glm4,
    "qwen35": lambda m, s, c: _synth_qwen35(m, s, c, "qwen35"),
    "qwen35moe": lambda m, s, c: _synth_qwen35(m, s, c, "qwen35moe"),
    "qwen4exp": _synth_qwen4exp,
    "sensenova_loop": _synth_sensenova_loop,
    "mistral3": _synth_mistral3,
    "nemotron_h_moe": _synth_nemotron_h_moe,
    "deepseek2": _synth_deepseek2,
    "glm-dsa": _synth_glm_moe_dsa,
    "glm5-next": lambda m, s, c: _synth_glm5next(m, s, c, "glm5-next"),
    "glm5next": lambda m, s, c: _synth_glm5next(m, s, c, "glm5next"),
    "hyv4": _synth_hyv4,
    "hy_v4": functools.partial(_synth_hyv4, arch="hy_v4"),
    "hy_v4_flash": _synth_hy_v4_flash,
    "kimi-k3": _synth_kimi_k3,
    "deepseek4": _synth_deepseek4,
    "deepseek41": _synth_deepseek41,
    "glm4moe": _synth_glm4moe,
    "gpt-oss": _synth_gpt_oss,
    "llama": _synth_llama,
    "seed_oss": _synth_seed_oss,
    "smollm3": _synth_smollm3,
    "granite": _synth_granite,
    "ernie4_5-moe": _synth_ernie4_5_moe,
    "minimax-m2": _synth_minimax,
    "minimax-m3": _synth_minimax_m3,
    "hunyuan-moe": _synth_hunyuan,
    "hy_v3": _synth_hy_v3,
    "muse-glimmer": _synth_muse_glimmer,
    "muse-spark": _synth_muse_spark,
    "k2-horizon": _synth_k2_horizon,
    "beam": _synth_beam,
    "flint": _synth_flint,
    "lfm3": _synth_lfm3,
    "ricursive": _synth_ricursive,
    "inkling2": _synth_inkling2,
    "inkling2_loop": _synth_inkling2,
    "graniteswitch": _synth_graniteswitch,
    "granitehybrid": _synth_granite_hybrid,
    "falcon-h1": _synth_falcon_h1,
    "qwen3next": _synth_qwen3next,
    "gemma3": _synth_gemma3,
    "gemma-embedding": _synth_gemma_embedding,
    "gemma-embedding2": _synth_gemma_embedding2,
    "gemma3n": _synth_gemma3n,
    "diffusion-gemma": _synth_diffusion_gemma,
    "nemochonk": _synth_nemochonk,
}
