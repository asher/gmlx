"""GGUF K-quant -> in-memory mlx-lm model load pipeline.

``load_model`` is the public entry point: it loads any text-only GGUF (the
K-quant, legacy, and IQ codec families) directly into a stock mlx-lm ``class
Model`` with the
quantized leaves swapped for ``KQuant*`` modules, gated only on the GGUF arch
having an ``mlx_lm/models/<arch>.py``. No safetensors round-trip, no conversion.

The 8-step flow (preflight+load -> remap -> build -> patch -> sanitize ->
swap -> load_weights -> tokenizer) keeps per-arch behaviour entirely in the
``remap``/``config_synth``/``tokenizer`` modules, so this file stays
arch-generic.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Any, TypedDict, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

import mlx_kquant as kq

from . import loadlog, rope_scaling, rope_swap
from .dtypes import (
    NORM_ENV_VAR,
    NORM_WEIGHT_KEY,
    activation_dtype,
    activation_dtype_name,
    dtype_name,
    fp32_norms,
    wider_float,
)
from gmlx.device import cpu_default_device, metal_value
from gmlx.envflags import env_bool, env_choice, env_float, env_int
from gmlx.upstream.attn_hd512 import install_hd512_sdpa
from gmlx.gen.prefill_decay import install_prefill_decay, note_untracked_weights
from gmlx.gen.prefill_tail import install_prefill_tail
import gmlx.upstream.gpt_oss_prefill as gpt_oss_prefill  # noqa: F401  (registers gpt_oss score profile)
from .invariant_linear import install_batch_invariant_linears
from .modules import (
    install_fused_moe_glu,
    install_hyv3_shexp_fold,
    install_switch_glu_block_routing,
)
from gmlx.upstream.occupancy_fuse import install_occupancy_fuse
from gmlx.upstream.qkv_fuse import install_fused_qkv
from gmlx.models.gemma4 import dispatch as gemma4_dispatch
from gmlx.upstream.cascade_sdpa import install_cascade_sdpa, install_cascade_stamp
from gmlx.upstream.sparse_sdpa import install_sparse_sdpa
from gmlx.upstream.rope_batch_fix import install_rope_batch_fix
from .modules import (
    KQuantEmbedding,
    dequantize_unattachable_leaves,
    install_kquant_modules,
)
from .out_scale import install_out_scales
from .populate import (
    maybe_populate_for_load,
    start_populate,
    wait_for as wait_for_populate,
)
from .preflight import preflight, widen_eval_tape
from gmlx.upstream.dsv32_patches import (
    _patch_dsv32_dense_default,
    _patch_dsv32_indexer_fp32,
    _patch_dsv32_indexer_rope,
    _patch_dsv32_mask_decode,
    _patch_dsv32_moe_gate_fp32,
    _patch_dsv32_moe_scores,
)
from gmlx.upstream.gdn_patches import (
    _patch_gated_delta_fused_decode,
    _patch_qwen3next_split_gdn,
    gguf_v_heads_tiled,
    require_tiled_gdn,
)
from .gguf_layout import clear_joined_after
from .gguf_meta import first_nonzero_int, read_int
from .mtp_target import _build_mtp_target
from .transforms import coalesce_split_experts, fuse_shexp_gate_up
from .wire import load_gguf_wire_bytes, remap_arrays, strip_nextn_trunk_overflow




# Model construction (bypassing nn.quantize)


def build_model(config_dict: dict, *, mtp: bool = False):
    """Instantiate the text model class without running ``nn.quantize()``.

    The caller supplies a flat HF-shaped config dict with ``model_type`` set to
    the canonical text-model class. The copy's ``_get_classes`` resolves the
    classes: the owned Gemma 4 text model for gemma4_text, whose path in the
    copy is an alias of it, and mlx-lm's class otherwise. The
    ``_UNWRAP_TO_TEXT`` shortcut builds the
    inner ``TextModel`` directly for wrapper models (e.g. qwen3_5_moe), avoiding
    a ``language_model.`` prefix mismatch.

    When ``mtp=True`` the target is built on the language model class that
    carries the ``speculative_*`` hooks, wrapped in ``MTPTextTarget``.
    """
    if mtp:
        return _build_mtp_target(config_dict)

    from gmlx._vendor.mlx_lm.utils import _get_classes

    config = dict(config_dict)
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    _UNWRAP_TO_TEXT = {"qwen3_5_moe", "qwen3_5_moe_text"}
    mt = config.get("model_type", "")
    if mt in _UNWRAP_TO_TEXT:
        import importlib

        mod = importlib.import_module("gmlx._vendor.mlx_lm.models.qwen3_5")
        TextModel = mod.TextModel
        TextModelArgs = mod.TextModelArgs
        model_args = TextModelArgs.from_dict(config)
        model = TextModel(model_args)
        loadlog.verbose_print(
            f"[build] unwrap {mt} -> qwen3_5.TextModel (avoid language_model. prefix)"
        )
        return model, config
    if mt == "gemma3n":
        # gemma-3n's mlx_lm text tower is a standalone `LanguageModel` taking a
        # `TextConfig`. Build it directly (the synthesized config nests the text
        # fields under `text_config`) so the weight keys are the unprefixed
        # `LanguageModel` attribute paths the remap targets - no `model.` /
        # `language_model.` wrapper prefix. LanguageModel.__call__ already
        # produces logits (tied embed_tokens.as_linear + softcap) and carries
        # make_cache, so no outer Model wrapper is needed.
        import importlib

        mod = importlib.import_module("gmlx._vendor.mlx_lm.models.gemma3n")
        text_config = mod.TextConfig.from_dict(config["text_config"])
        model = mod.LanguageModel(text_config)
        loadlog.verbose_print(f"[build] {mt} -> gemma3n.LanguageModel (text tower, no prefix)")
        return model, config
    if mt == "diffusion_gemma":
        # DiffusionGemma's model class lives in mlx-vlm, not mlx-lm: it's a
        # non-autoregressive encoder-decoder block-diffusion model. The synthesized
        # config nests the Gemma-4 MoE backbone under `text_config`; the full
        # `Model` (encoder + decoder + self-conditioning) builds from the nested
        # ModelConfig and exposes `config.canvas_length`, which is what mlx-vlm's
        # generate dispatch keys on to route into the diffusion denoiser. The remap
        # already targets the `model.decoder.*` / `model.encoder.*` tree this class
        # expects, so no target prefix is applied.
        import importlib

        dg = importlib.import_module("gmlx._vendor.mlx_vlm.models.diffusion_gemma")
        model = dg.Model(dg.ModelConfig.from_dict(config))
        loadlog.verbose_print(
            f"[build] {mt} -> mlx-vlm diffusion_gemma.Model "
            "(block-diffusion encoder-decoder)"
        )
        return model, config
    if mt == "gemma_embedding":
        # EmbeddingGemma: a gemma3 text backbone run as a bidirectional sentence
        # encoder, gmlx's own class (mlx-lm gemma3_text blocks). The remap
        # already targets its tree (model.* backbone + dense.0/dense.1), so no
        # prefix. Imported by name like the mlx-vlm classes above, so the
        # encoder's type stays out of the callers' model type.
        import importlib

        ge = importlib.import_module("gmlx.models.embedders.gemma_embedding")
        model = ge.Model(ge.ModelArgs.from_dict(config))
        loadlog.verbose_print(
            f"[build] {mt} -> gmlx embedders gemma_embedding.Model "
            "(bidirectional encoder)"
        )
        return model, config
    if mt == "gemma_embedding2":
        # EmbeddingGemma 2: gmlx's own encoder. The remap targets its
        # transformers-named tree (language_model.*), so no prefix. The
        # towers attach later, from the mmproj, on the first media request.
        import importlib

        ge2 = importlib.import_module("gmlx.models.embedders.gemma_embedding2")
        model = ge2.Model(ge2.ModelArgs.from_dict(config))
        loadlog.verbose_print(
            f"[build] {mt} -> gmlx embedders gemma_embedding2.Model "
            "(bidirectional encoder)"
        )
        return model, config
    # The vendored mlx-lm resolves the model types gmlx owns through
    # gmlx.models.owned. Before the build, a model registers the cache
    # classes that prompt-cache load and CacheList.from_state resolve by
    # name, and its tool parser, so a later serve template inference finds
    # it.
    if mt == "minimax_m3":
        import gmlx.models.minimax_m3 as minimax_m3_model

        minimax_m3_model.ensure_registered()
    if mt == "deepseek_v4":
        import gmlx.models.deepseek_v4.model as deepseek_v4_model

        deepseek_v4_model.ensure_registered()
    if mt == "deepseek_v41":
        # The V4 skeleton plus engram memory layers; registers deepseek_v4's
        # companions too.
        import gmlx.models.deepseek_v41.model as deepseek_v41_model
        import gmlx.models.deepseek_v41.tools as deepseek_v41_tools

        deepseek_v41_model.ensure_registered()
        deepseek_v41_tools.ensure_registered()
    if mt == "hy_v3":
        import gmlx.models.hy_v3.tools as hy_v3_tools

        hy_v3_tools.ensure_registered()
    if mt == "k2_horizon":
        import gmlx.models.k2_horizon.tools as k2_horizon_tools

        k2_horizon_tools.ensure_registered()
    if mt == "beam":
        import gmlx.models.beam.tools as beam_tools

        beam_tools.ensure_registered()
    if mt == "glm5_next":
        # Its hybrid cache depends on the deepseek_v4 DS4PoolingCache.
        import gmlx.models.glm5_next.model as glm5_next_model

        glm5_next_model.ensure_registered()
    if mt == "qwen4_exp":
        import gmlx.models.qwen4_exp.model as qwen4_exp_model

        qwen4_exp_model.ensure_registered()
    if mt == "inkling2":
        import gmlx.models.inkling2.tools as inkling2_tools

        inkling2_tools.ensure_registered()
    if mt in ("muse_glimmer", "muse_spark"):
        # Muse Spark calls tools in the same ATEM format.
        import gmlx.models.muse_glimmer.tools as muse_glimmer_tools

        muse_glimmer_tools.ensure_registered()
    if mt == "hy_v4":
        import gmlx.models.hy_v4.model as hy_v4_model
        import gmlx.models.hy_v4.tools as hy_v4_tools

        hy_v4_model.ensure_registered()
        hy_v4_tools.ensure_registered()
    if mt == "hy_v4_flash":
        # The same tool-call format as HY4-preview.
        import gmlx.models.hy_v4.tools as hy_v4_tools
        import gmlx.models.hy_v4_flash.model as hy_v4_flash_model

        hy_v4_flash_model.ensure_registered()
        hy_v4_tools.ensure_registered()
    if mt == "gemma3_text":
        # FunctionGemma is a gemma3 text model, and mlx-vlm 0.7.3 no longer
        # ships its tool parser. The vendored one registers with the model
        # so a later serve template-inference resolves it.
        import gmlx.models.function_gemma as function_gemma_tools

        function_gemma_tools.ensure_registered()
    if mt == "nemochonk":
        import gmlx.models.nemochonk.model as nemochonk_model

        nemochonk_model.ensure_registered()
    Model, ModelArgs = _get_classes(config)
    model_args = ModelArgs.from_dict(config)
    model = Model(model_args)
    return model, config


def _patch_hunyuan_norm_topk(model) -> None:
    """Renormalize Hunyuan's top-k router scores (``norm_topk_prob``).

    The HF Hunyuan reference and llama.cpp's hunyuan-moe graph
    (``build_moe_ffn(..., norm_topk_prob=true, ...)``) both rescale the
    selected top-k softmax probabilities to sum to 1 before weighting the
    expert outputs. mlx-lm's ``hunyuan.MoeBlock`` skips that rescale -
    upstream gap - which under-weights the routed branch on every MoE layer
    and degenerates the model outright (single-token spam from the first
    step on Hunyuan-A13B, 64 experts top-8).

    Per-instance ``__class__`` swap (no mlx-lm globals touched), forward
    byte-identical to stock apart from the one-line renormalization.
    """
    from gmlx._vendor.mlx_lm.models.hunyuan import MoeBlock

    class _NormTopKMoE(MoeBlock):
        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            k = self.top_k

            def weights_at(inds):
                scores = mx.take_along_axis(gates, inds, axis=-1)
                return scores / scores.sum(axis=-1, keepdims=True)

            inds = mx.stop_gradient(
                mx.argpartition(-gates, kth=k - 1, axis=-1)[..., :k]
            )
            scores = weights_at(inds)
            from gmlx.stream.moe_experts import expert_controls_active

            if expert_controls_active(self):
                from gmlx.stream.moe_experts import _apply_expert_controls

                inds, scores = _apply_expert_controls(
                    self, inds, scores, weights_at)
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None].astype(mx.float32)).sum(axis=-2).astype(y.dtype)
            if self.use_shared_mlp:
                y = y + self.shared_mlp(x)
            return y

    n = 0
    for m in model.modules():
        if type(m) is MoeBlock:
            m.__class__ = _NormTopKMoE
            n += 1
    if n:
        loadlog.verbose_print(f"[patch] hunyuan: norm_topk_prob router rescale on {n} MoE layers")



# Tokens-per-call at or above which an offloaded expert forward runs on the
# GPU stream (prefill regime). Decode calls (1-few tokens) stay on CPU.
_STREAM_GPU_TOKENS_DEFAULT = 32
# Streaming-mode expert calls at or above this many tokens are treated as
# prefill by the sequential-prefetch hook (see gmlx.stream.prefetch).
_STREAM_PREFETCH_MIN_TOKENS = 32


def _stream_gpu_tokens(default: int = _STREAM_GPU_TOKENS_DEFAULT) -> int:
    return env_int("GMLX_STREAM_GPU_TOKENS", default)


def _arena_stage_max_tokens() -> int:
    """Largest expert call served router-aware (decode-feeder arena, or
    partial ring staging). Above this, a chunk routes to nearly every expert
    and whole-layer staging wins back its pipelining; below it, reading only
    the routed slices is the smaller IO."""
    return env_int("GMLX_ARENA_STAGE_MAX_TOKENS", 64)


def _arena_split_max_tokens() -> int:
    """Largest expert call the arena serves by token-splitting when its
    routed union exceeds the arena's slots (a turn-transition prefill or a
    wide verify batch). Halves recurse until each piece's union fits, so
    every read stays on the wired arena's read pool instead of the CPU
    page-cache gather. 0 disables. Above the cap, the whole-layer prefill
    paths win back their sequential pipelining."""
    return env_int("GMLX_ARENA_SPLIT_MAX_TOKENS", 256)


def _arena_split_max_share() -> float:
    """Largest share of a layer's experts that a call may route to and
    still take the arena token split when the prefill ring can serve it.
    The split reads at least the routed union, one expert at a time, in
    step with the compute. Later pieces read again what earlier pieces
    evicted. The ring reads the whole layer once, in sequence, ahead of the
    compute. Past about half the layer the split reads as many bytes as the
    ring at a lower rate. 1 or more always splits."""
    return env_float("GMLX_ARENA_SPLIT_MAX_SHARE", 0.5)


def _split_beats_ring(union: int, n_experts: int) -> bool:
    """The split rule for a call whose routing reaches ``union`` of the
    layer's ``n_experts`` experts."""
    share = _arena_split_max_share()
    return share >= 1.0 or n_experts <= 0 or union <= share * n_experts


def _arena_row_kernels() -> bool:
    """Multi-token arena calls run the per-row expert kernels, so that the
    result does not depend on the arena's slot count."""
    return env_bool("GMLX_ARENA_ROW_KERNELS", True)










def _resolve_feeder_defaults(
    feeder_prefill: bool | None, feeder_decode: bool | None
) -> tuple[bool, bool]:
    """Feeder policy for streaming models. Explicit caller intent (a CLI
    flag) wins; then the ``GMLX_FEEDER_*`` env vars (A/B levers); then the
    defaults: prefill feeder on everywhere it can exist, decode feeder on
    only when the every-token layers are on the GPU (``--stream-experts``) -
    under ``--stream-cpu`` there is no GPU work for the arena gathers to
    join, so it is not even attempted. config.ResolvedModel.load_signature
    mirrors this resolution to canonicalize the residency cache key; keep
    the two in step."""
    gpu_resident = "gpu" in str(mx.default_device()).lower()
    if feeder_prefill is None:
        feeder_prefill = env_bool("GMLX_FEEDER_PREFILL", True)
    if feeder_decode is None:
        feeder_decode = env_bool("GMLX_FEEDER_DECODE", gpu_resident)
    return feeder_prefill, feeder_decode




def _kq_expert_gpu_ok(module) -> bool:
    """False when any expert projection's codec lacks Metal matmul kernels
    (``kq.codec_has_matmul``): its gathers must stay off the GPU stream, so
    the module is excluded from feeder/arena coverage and GPU prefill
    routing. Older mlx-kquant builds without the capability query only ship
    GPU-capable codecs - default True."""
    has = getattr(kq, "codec_has_matmul", None)
    if has is None:
        return True
    # fc1/fc2: a SwitchMLP before the offload wrapper aliases them.
    for name in ("gate_proj", "up_proj", "down_proj", "fc1", "fc2"):
        codec = getattr(getattr(module, name, None), "kquant_type", None)
        if codec is not None and not has(codec):
            return False
    return True


# Decode phase stats (GMLX_DECODE_PHASE_STATS=1): wall seconds per wrapper
# phase, per decode token, dumped at exit. Buckets: ev = the router eval
# (GPU segment for the previous layer's gather plus this layer's every-token
# work, plus the host sync); la = lookahead router replica; stage_wait =
# demand-read join inside stage(); stage_settle = the prestage join at
# the top of stage(); stage_book = the rest from the router eval to the
# return of stage();
# prestage = speculative-read submission; build = gather graph build + slot
# upload. resid = per-token wall (first-MoE-layer to first-MoE-layer) minus
# the buckets: head matmul eval, sampling, detokenize, serve-loop glue.
# First token after any non-decode call is skipped (prefill contamination);
# its buckets still land in the sums, a <=1/N skew.
_PHASE_KEYS = (
    "ev", "la", "stage_wait", "stage_settle", "stage_book", "prestage",
    "build")
_PHASE: dict[str, Any] | None = (
    {k: 0.0 for k in _PHASE_KEYS}
    | {"tokens": 0, "wall": 0.0, "last": None, "first_li": None, "dirty": True}
    if env_bool("GMLX_DECODE_PHASE_STATS", False)
    else None
)


def _phase_token(ph, li, n_tokens):
    """Token-boundary bookkeeping: a decode call on the first covered MoE
    layer opens a new token; the previous boundary-to-boundary wall lands in
    the per-token average unless a non-decode call dirtied the window."""
    now = time.perf_counter()
    if n_tokens != 1:
        ph["dirty"] = True
        return
    if li is None:
        return
    if ph["first_li"] is None:
        ph["first_li"] = li
    if li != ph["first_li"]:
        return
    last = ph["last"]
    ph["last"] = now
    if last is not None and not ph["dirty"]:
        ph["tokens"] += 1
        ph["wall"] += now - last
    ph["dirty"] = False


def _phase_dump():
    ph = _PHASE
    if not ph or not ph["tokens"]:
        return
    n = ph["tokens"]
    ms = {k: 1e3 * ph[k] / n for k in _PHASE_KEYS}
    tot = 1e3 * ph["wall"] / n
    print(
        f"[phase] decode per-token ms over {n} tokens: total {tot:.1f} | "
        + " ".join(f"{k} {v:.1f}" for k, v in ms.items())
        + f" | resid {tot - sum(ms.values()):.1f}",
        flush=True,
    )
    try:
        from gmlx.stream.lookahead import _LA_PHASE as lap
    except Exception:
        lap = None
    if lap is not None:
        b, s = 1e3 * lap["build"] / n, 1e3 * lap["sync"] / n
        print(
            f"[phase] la split: build {b:.1f} | sync {s:.1f} | "
            f"post {ms['la'] - b - s:.1f} | ev wire "
            f"{1e3 * ph.get('ev_wire', 0.0) / n:.2f}",
            flush=True,
        )
    hist = ph.get("miss_hist")
    if hist and env_bool("GMLX_DECODE_PHASE_LAYERS", False):
        first = hist[0][0]
        marks = [m for li, m in hist if li == first]
        per_tok = [b - a for a, b in zip(marks[:-1], marks[1:])]
        print(
            "[phase] arena misses per token: "
            + " ".join(str(m) for m in per_tok[:24])
            + (" ..." if len(per_tok) > 24 else "")
            + f" | last 8: {per_tok[-8:]}",
            flush=True,
        )
    by_li = ph.get("by_li")
    if by_li and env_bool("GMLX_DECODE_PHASE_LAYERS", False):
        print("[phase] per layer ms/token: li ev la stage_wait "
              "stage_settle stage_book")
        for li in sorted(by_li):
            d = by_li[li]
            print(
                f"[phase]   {li:3d} "
                + " ".join(
                    f"{1e3 * d.get(k, 0.0) / n:6.2f}"
                    for k in ("ev", "la", "stage_wait", "stage_settle",
                              "stage_book")
                ),
                flush=True,
            )


if _PHASE is not None:
    import atexit

    atexit.register(_phase_dump)


# Families where lookahead prestage defaults OFF: the replica router's
# per-layer sync tax measured above its stall savings there (see the
# la_default comment in install_expert_streaming).
_LA_DEFAULT_OFF_FAMILIES = frozenset({"glm_moe_dsa", "deepseek_v32"})


def _lookahead_default(model) -> bool:
    """Family default for GMLX_DECODE_LOOKAHEAD when the env is unset."""
    return getattr(
        model, "model_type", None) not in _LA_DEFAULT_OFF_FAMILIES






# Default prefill chunk width on streaming-mode (over-wired-budget) models.
# Every prefill chunk re-streams ~the whole expert lane from disk (no
# page-cache retention between chunks at realistic sizes), so prefill wall
# time ~= compute + n_chunks x lane-stream and bigger chunks win almost
# linearly until the compute floor: 8192 measured ~2.2x over the stock 2048
# at 8k/16k prompts on a 162 GB MoE (M5 Max 128 GB), at ~+1.6 GB transient
# memory. 16384 adds ~8% at 16k+ prompts for another ~+2 GB of transients -
# worth passing explicitly on big-RAM boxes, too tight to default on small
# ones. In-RAM models keep mlx-lm's own 2048 default, which is fastest there
# (see the _PREFILL_CHUNK note: the two prefill engines tune differently).
_STREAMING_PREFILL_STEP = 8192

# Streaming models whose per-chunk activation footprint argues for a
# narrower default than _STREAMING_PREFILL_STEP.
#   hy_v4 - iHC carries hc_mult (4) parallel residual streams and the
#   reference computes the collapse in fp32, so one [1, step, 4, 6144]
#   fp32 transient is 805 MB at 8192 and the front builds several per
#   layer across 78 layers. Half the step halves every one of them. Raise
#   it back with --prefill-step-size on a large-RAM box.
_STREAMING_PREFILL_STEP_BY_MODEL_TYPE: dict[str, int] = {
    "hy_v4": 4096,
    "hy_v4_flash": 4096,
    "hy_v4_vl": 4096,
    "hy_v4_flash_vl": 4096,
}


def moe_streaming_active(model) -> bool:
    """True when ``install_expert_streaming`` put this model in streaming mode
    (weights exceed the GPU wired budget; expert bytes stream from disk)."""
    layers = getattr(model, "layers", None)
    if layers is None:
        layers = getattr(getattr(model, "model", None), "layers", None) or ()
    return any(
        getattr(m, "_kq_cpu_only", False) for layer in layers for m in layer.modules()
    )




def _switch_num_experts(glu) -> int:
    for name in ("gate_proj", "up_proj", "down_proj", "fc1", "fc2"):
        proj = getattr(glu, name, None)
        if proj is None:
            continue
        n = getattr(proj, "num_experts", None)
        if n is not None:
            return int(n)
        w = getattr(proj, "weight", None)
        if w is not None:
            return int(w.shape[0])
    return 0


def _decoder_layers(model):
    """Transformer layers of a text model or a VLM wrapper, or ()."""
    for owner in (model, getattr(model, "language_model", None)):
        if owner is None:
            continue
        layers = getattr(owner, "layers", None)
        if layers is None:
            layers = getattr(getattr(owner, "model", None), "layers", None)
        if layers:
            return layers
    return ()


def model_is_moe(model) -> bool:
    """True when the model routes tokens through stacked expert MLPs.

    Structural on purpose. The synthesized config spells the expert count four
    ways across arches (``num_experts``, ``num_local_experts``,
    ``moe_num_experts``, ``n_routed_experts``), all from one GGUF field, so a
    key lookup fails OPEN on the next arch that picks a fifth: it would report
    an MoE target as dense. Every routed block instead reaches its forward
    through a switch GLU whose projections carry a stacked ``[experts, out, in]``
    weight, or a ``num_experts`` attribute on the quantized/K-quant variants.

    ``_switch_num_experts`` is NOT a usable test here: on a dense MLP it returns
    ``weight.shape[0]``, the output width, not 0.
    """
    for layer in _decoder_layers(model):
        for m in layer.modules():
            # fc1/fc2: mlx-lm's plain SwitchMLP naming (nemotron_h_moe).
            for name in ("gate_proj", "up_proj", "down_proj", "fc1", "fc2"):
                proj = getattr(m, name, None)
                if proj is None:
                    continue
                if getattr(proj, "num_experts", None) is not None:
                    return True
                w = getattr(proj, "weight", None)
                if w is not None and getattr(w, "ndim", 0) == 3:
                    return True
    return False




class _FactoredRoPE(nn.Module):
    """RoPE with per-dimension frequency factors from a GGUF ``rope_freqs``
    tensor. llama.cpp rotates at angle ``pos / (base^(2i/d) * factor_i)``,
    which is ``mx.fast.rope`` with ``freqs = base^(2i/d) * factors``."""

    def __init__(self, dims: int, base: float, traditional: bool,
                 scale: float, factors: mx.array):
        super().__init__()
        self.dims = dims
        self.traditional = traditional
        self.scale = scale
        self.base = base
        self._factors = factors
        freqs = base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        self._freqs = freqs * factors.astype(mx.float32)

    def __call__(self, x, offset=0):
        return mx.fast.rope(
            x,
            self.dims,
            traditional=self.traditional,
            base=None,
            scale=self.scale,
            offset=offset,
            freqs=self._freqs,
        )


# llama.cpp converts Llama-3.1/3.2's "llama3" rope scaling into a per-dim
# factors tensor (rope_freqs.weight) instead of scaling KV, so the synthesized
# config carries no rope_scaling and the stock rope is unscaled - coherent
# below the ~8k original context, degenerate beyond it. Rebuild each attention
# rope from the factors; exact by construction for any factors tensor.
# Kill with GMLX_ROPE_FACTORS=0.
def _patch_rope_factors(model, factors: mx.array) -> None:
    """Swap every plain ``nn.RoPE`` whose width matches ``factors`` for a
    ``_FactoredRoPE`` built from the same dims/base/scale plus the factors."""
    if not env_bool("GMLX_ROPE_FACTORS", True):
        return
    if bool(mx.all(factors == 1.0)):
        return
    n = 0
    for m in model.modules():
        r = getattr(m, "rope", None)
        if type(r) is nn.RoPE and r.dims == 2 * factors.size:
            m.rope = _FactoredRoPE(
                r.dims, r.base, r.traditional, r.scale, factors)
            n += 1
    if n:
        loadlog.verbose_print(
            f"[patch] rope_freqs factors applied on {n} layers")


# Reporting


def print_inventory(
    arch: str,
    kquant_meta: dict[str, str],
    hf_kquant_meta: dict[str, str],
    stats: dict[str, int],
) -> None:
    from collections import Counter

    print(f"[gmlx] load plan: arch={arch!r}")
    print(f"  quantized tensors (GGUF names)  : {len(kquant_meta)}")
    print(f"  quantized tensors (model names) : {len(hf_kquant_meta)}")
    remapped = ", ".join(f"{k}={v}" for k, v in stats.items() if v)
    print(f"  name remap: {remapped or 'none'}")
    hist = Counter(hf_kquant_meta.values())
    print("  codec histogram (after remap):")
    for codec, n in sorted(hist.items()):
        print(f"    {codec:5s} {n}")


# Shared swap+load back-half (steps 5-7), reused by the two-GGUF VLM loader


def _verify_zero_copy_views(model, no_alias, log) -> None:
    """Post-load donation tripwire over the zero-copy GGUF mapping.

    Any param whose buffer sits inside a live mapping must keep its wire dtype
    (integer reinterprets allowed), and arithmetic-transform results
    (``no_alias``) must own their buffers. A violation is the signature of MLX
    buffer donation into the file mapping: the donated write is dropped on
    read-only shared maps, leaving stale wire bytes typed as the new dtype
    (garbage weights from token 0). Metadata-only and O(#params), so it runs
    on every load; GMLX_VERIFY_VIEWS=0 disables.
    """
    if os.environ.get("GMLX_VERIFY_VIEWS", "1") == "0":
        return
    verify = getattr(kq, "verify_zero_copy_views", None)
    if verify is None or kq.zero_copy_view_count() == 0:
        return
    named = tree_flatten(model.parameters())
    mx.eval([a for _, a in named])
    problems = verify(named, sorted(no_alias or ()))
    if problems:
        shown = "\n  ".join(problems[:12])
        more = f"\n  ... and {len(problems) - 12} more" if len(problems) > 12 else ""
        raise RuntimeError(
            f"[verify] zero-copy view integrity check failed for "
            f"{len(problems)} params (buffer donation through the mapping?):"
            f"\n  {shown}{more}"
        )
    log(f"[verify] zero-copy views OK ({len(named)} params)")


# Text towers whose same-input projection pairs fuse post-load, and the
# VL containers that hold one as language_model.
_ROW_FUSION_TYPES = ("deepseek_v4", "deepseek_v41",
                     "deepseek_v4_vl", "deepseek_v41_vl")
_INKLING2_TYPES = ("inkling2", "inkling2_vl")
_NEMOCHONK_TYPES = ("nemochonk", "nemochonk_vl")


def install_row_fusion(model, model_type: str | None) -> int:
    """The same-input projection fusion of deepseek_v4
    (install_gemv_row_fusion), inkling2 (install_row_fusion), or nemochonk
    (install_row_fusion) on the text tower of a loaded model, a VL
    container's language_model included. Returns the groups fused, or 0 for
    any other model type."""
    text = getattr(model, "language_model", model)
    if model_type in _INKLING2_TYPES:
        from gmlx.models.inkling2.model import install_row_fusion as ink

        return ink(text)
    if model_type in _NEMOCHONK_TYPES:
        from gmlx.models.nemochonk.model import install_row_fusion as nc

        return nc(text)
    if model_type not in _ROW_FUSION_TYPES:
        return 0
    from gmlx.models.deepseek_v4.model import install_gemv_row_fusion

    return install_gemv_row_fusion(text)


def install_view_rebinds(model, model_type: str | None) -> tuple[dict | None, int]:
    """The installs that rebind module members as lazy views on the
    loading thread's stream: the qwen4_exp runtime prepare (its b/a
    matvec cat) and the gemv row fusion. Both loaders call this before
    their last materialize_module_arrays. Returns the qwen4_exp counts
    (None for any other model type) and the row-fused pairs."""
    counts = None
    try:
        if model_type == "qwen4_exp":
            from gmlx.models.qwen4_exp.model import prepare_runtime

            counts = prepare_runtime(getattr(model, "language_model", model))
        elif model_type == "sensenova_loop":
            # Owned qwen3.5 tree on every path: arm its fused GDN routes.
            from gmlx.models.qwen35.gdn import prepare_gdn

            prepare_gdn(model)
    finally:
        from .gguf_layout import clear_joined_rows

        clear_joined_rows()
    return counts, install_row_fusion(model, model_type)


def materialize_module_arrays(*modules) -> None:
    """Evaluate every array in the module trees, including the non-parameter
    attributes ``parameters()`` skips (precomputed RoPE ``_freqs`` and the
    like). MLX default streams are per-thread: an array a load thread leaves
    lazy is bound to a stream no other thread can evaluate, and the first
    forward elsewhere dies with "There is no Stream(gpu, N) in current
    thread". Loader entry points call this last so a model may load on one
    thread and generate on another (chat background load, server
    preload/keep-warm). Cheap: weights are already evaluated, only small
    stragglers remain, and zero-copy mmap views evaluate without paging."""
    mx.eval(list(modules))


def collect_after_load() -> None:
    """Run a full garbage collection. A load puts the whole module tree in
    the collector's oldest generation, and CPython then runs a full pass
    soon, one that visits every module and array handle: tens of ms on a
    large model, inside whichever decode step starts it. The loader entry
    points call this last so the pass runs during the load."""
    gc.collect()


def _warm_touch_threshold_bytes() -> int:
    """Size above which the first forward risks the Metal watchdog and the
    eager GPU touch pass runs. The watchdog is a time limit - how many mmap
    bytes wire before it fires depends on SSD/memory bandwidth and RAM, all
    hardware-dependent. Observed on a 128 GB M3 Max: death at 61 GB, survival
    at ~30 GB. Scale with the machine (a third of the recommended working
    set), capped at the 32 GB validated here - touching too eagerly costs
    seconds of load, not touching when needed hangs the GPU, so bias low.
    GMLX_WARM_TOUCH_GB overrides.
    """
    gb = os.environ.get("GMLX_WARM_TOUCH_GB", "")
    if gb:
        try:
            return int(float(gb) * (1 << 30))
        except ValueError:
            pass
    cap = 32 << 30
    try:
        wss = int(metal_value("max_recommended_working_set_size"))
        return min(cap, wss // 3)
    except Exception:
        return cap


def _active_now() -> float | None:
    """MLX-tracked active bytes, None off-device (baseline for the
    untracked-weights split in _warm_mmap_residency)."""
    try:
        return float(mx.get_active_memory())
    except Exception:
        return None


def weights_source_key(*paths: str) -> tuple | None:
    """Identity of a load's weight bytes (absolute file paths) for the
    untracked-headroom registry: reloads of the same file count once (the
    first registration per key wins; see note_untracked_weights)."""
    return tuple(os.path.abspath(p) for p in paths) or None


def segment_source_key(paths, segment) -> tuple:
    """The registry key of a segment's weights: the shards and the range,
    so a whole load of the file and a segment of another range each
    register their own bytes (see weights_source_key)."""
    return (*(weights_source_key(*paths) or ()), ("layers", segment.start, segment.end))


def source_key_paths(source_key: tuple | None) -> list[str]:
    """The file paths of a weights source key, without a segment's range."""
    return [p for p in source_key or () if isinstance(p, str)]


def _warm_mmap_residency(
    model, *, log=print, paths: list[str] | None = None,
    batch_bytes: int = 4 << 30, threshold_bytes: int | None = None,
    active_before: float | None = None, source_key: tuple | None = None,
    keep=None, on_read=None,
) -> None:
    """Pre-wire GPU residency of mmap-backed weights in small batches.

    Zero-copy loads leave every weight a view over the GGUF mmap; the first
    forward then faults + wires the whole file inside a single command
    buffer, which blows the Metal watchdog once the file outgrows ~50 GB
    (gpt-oss-120b at 61 GB dies; 35B-class at ~30 GB survives). Touch each
    weight with a throwaway reduction and eval every few GB so the wiring
    spreads across many short command buffers.

    Scope: models over the wired budget stream (their expert bytes are never
    GPU-referenced), so touching them here read the whole file only for the
    head to be evicted by the tail - a 162 GB model spent ~50 s of load on
    it, trashing every other model's cache on the way. Skipped. Below
    ``threshold_bytes`` the watchdog is not at risk and lazy wiring during
    the first forward is near-free (measured: an eager touch costs seconds,
    the lazy path nothing), so the GPU touch is skipped there too and only
    the page-cache populate runs. On the CPU default device nothing is
    wired, so only the populate runs there as well. GMLX_RESIDENCY_WARM=0
    disables everything, =1 forces the GPU touch regardless of size.
    ``keep`` and ``on_read`` go to the populate (``start_populate``).
    """
    pairs = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
    total = sum(a.nbytes for _, a in pairs)
    # Streamable-table exclusion: a table the selection ladder will stream
    # must not be GPU-touched here - the touch would wire the whole buffer
    # before install_expert_streaming ever runs. Only the touch skips it;
    # ``total`` keeps the full sum so the untracked-weights registration
    # below stays whole-model.
    try:
        _tbudget = int(
            0.9 * cast(int, metal_value("max_recommended_working_set_size")))
    except Exception:
        _tbudget = None
    from gmlx.stream.table_stream import (mark_untracked_tables,
                                          untracked_table_array_ids,
                                          warm_touch_exclusions)

    _paths = list(paths or source_key_paths(source_key))
    # A table the load mapped outside MLX's tracker is never wired and in
    # no MLX count: neither touched here nor registered below.
    untracked_tables = mark_untracked_tables(model, _paths)
    _tskip = warm_touch_exclusions(model, total, _tbudget, paths=_paths)
    _tskip |= untracked_table_array_ids(model)
    arrays = [v for _, v in pairs if id(v) not in _tskip]
    try:
        _warm_touch_pass(arrays, total, log=log, paths=paths,
                         batch_bytes=batch_bytes,
                         threshold_bytes=threshold_bytes, keep=keep,
                         on_read=on_read)
    finally:
        # Register on every exit path: the headroom estimate needs weight
        # bytes counted whether or not the touch pass ran. Only bytes
        # invisible to mx.get_active_memory may be registered: weights a
        # load materializes (owned copies, repacked buffers) are tracked
        # already, and noting the full total for such a load counts them
        # twice, driving the headroom estimate negative. The tracked
        # portion is the active-memory delta across the load; the touch
        # pass evaluates any still-lazy materialized weights first, so
        # the delta is settled by this point.
        tracked = 0.0
        if active_before is not None:
            try:
                tracked = max(0.0, mx.get_active_memory() - active_before)
            except Exception:
                tracked = 0.0
        # Keyed by shard paths so a drafter reloading the target's GGUF
        # cannot register the same pages twice (first registration wins).
        key = source_key or (weights_source_key(*paths) if paths else None)
        if key is not None:
            # install_expert_streaming reads this to deduct streamed-out
            # expert bytes from the same registration.
            object.__setattr__(model, "_kq_weights_key", key)
        mapped = max(0.0, total - untracked_tables)
        note_untracked_weights(max(0.0, mapped - min(tracked, mapped)),
                               key=key)


def _warm_touch_pass(
    arrays, total, *, log, paths, batch_bytes, threshold_bytes, keep=None,
    on_read=None,
) -> None:
    mode = os.environ.get("GMLX_RESIDENCY_WARM", "")
    if mode == "0":
        return
    if threshold_bytes is None:
        threshold_bytes = _warm_touch_threshold_bytes()
    try:
        budget = int(
            0.9 * cast(int, metal_value("max_recommended_working_set_size")))
    except Exception:
        budget = None
    if mode != "1" and budget is not None and total > budget:
        return  # streaming-bound: bytes are page cache, never wired
    if paths:
        # A segment's populate reads its own tensors (``keep``), not the
        # file: ``total`` is the segment's, and the file may be past RAM.
        start_populate(paths, log=log, keep=keep, on_read=on_read)
    if mode != "1" and total < threshold_bytes:
        return
    if cpu_default_device() or not arrays:
        return  # nothing is wired on the CPU device, or nothing to touch
    t0 = time.perf_counter()
    pending, acc = [], 0
    for a in arrays:
        pending.append(a.sum())
        acc += a.nbytes
        if acc >= batch_bytes:
            mx.eval(pending)
            pending, acc = [], 0
    if pending:
        mx.eval(pending)
    log(f"[load_weights] residency warm: {total / 1e9:.1f} GB wired "
        f"in {time.perf_counter() - t0:.1f}s")


# Per-model_type target-name substrings whose params must stay float32
# through the blanket bf16 cast in the load path. deepseek_v4: the vendored
# hyper-connection Metal kernel casts its mixes/base inputs to
# `device float*`/`float4*` (bf16 bits reinterpreted as f32 = garbage), and
# the QAT-parity params (per-head sinks, compressor ape tables, router +
# selection bias) are semantically fp32 - ds4, the parity reference, computes
# all of them in fp32, and casting them measurably breaks logit parity.
# Norms and matrix weights still cast normally.
_FP32_KEEP_BY_MODEL_TYPE: dict[str, tuple[str, ...]] = {
    "deepseek_v4": ("_hc.", "hc_head.", ".attn_sink", ".ape",
                    ".e_score_correction_bias", ".gate.weight"),
    # deepseek_v4_vl: the Vision-Exp container; the text tower's set applies
    # under language_model.*, the ViT and aligner cast normally (the tower
    # keeps its norms and rope tables fp32 internally).
    "deepseek_v4_vl": ("_hc.", "hc_head.", ".attn_sink", ".ape",
                       ".e_score_correction_bias", ".gate.weight"),
    # deepseek_v41: the same hyper-connection kernel and QAT-parity params
    # as deepseek_v4, minus the compressor ape table (V4.1 has none), plus
    # the engram gate weights, which the reference multiplies in fp32.
    "deepseek_v41": ("_hc.", ".attn_sink", ".e_score_correction_bias",
                     ".gate.weight", ".engram.q_weight", ".engram.k_weight",
                     ".engram.gate_weight"),
    # deepseek_v41_vl: the same set under language_model.*; the ViT and
    # aligner cast normally.
    "deepseek_v41_vl": ("_hc.", ".attn_sink", ".e_score_correction_bias",
                        ".gate.weight", ".engram.q_weight",
                        ".engram.k_weight", ".engram.gate_weight"),
    # hy_v3 routing is semantically fp32 (F32 wire; llama.cpp routes in fp32,
    # and the vendored class's cast_predicate exempts expert_bias): sigmoid
    # gate + selection bias decide top-8 of 192, where bf16 rounding flips
    # near-tie selections.
    "hy_v3": (".mlp.router.gate.weight", ".mlp.router.expert_bias"),
    # kimi_k3: routing is fp32 (sigmoid top-16-of-896 + correction bias is
    # near-tie-heavy); the KDA decay/state path and the res-mix scores are
    # computed fp32 (the vendored cast_predicate pins the same set).
    "kimi_k3": (".mlp.gate.weight", ".e_score_correction_bias",
                ".a_folded", ".dt_bias", "_res_score"),
    # sensenova_loop: the mHC routers are F32 on the wire and route in
    # float32 in llama.cpp.
    "sensenova_loop": (".mhc_",),
    # qwen4_exp: softmax top-10-of-512 routing is fp32 in llama.cpp (F32
    # wire); the GDN decay params feed the fp32 scan; the per-stream inject
    # scalars scale the residual streams directly.
    "qwen4_exp": (".mlp.gate.weight", ".A_log", ".dt_bias", ".inject.weight"),
    # glm5_next: hyper-connection mixers are fp32 like deepseek_v4; sigmoid
    # top-8-of-288 routing + correction bias is near-tie-heavy; the KDA
    # decay params feed the fp32 recurrence; the indexer head-weights GEMM
    # and ape table are fp32 per llama.cpp PR 27754.
    "glm5_next": ("_hc.", ".mlp.gate.weight", ".e_score_correction_bias",
                  ".a_folded", ".dt_bias", ".ape", ".weights_proj."),
    # hy_v4: the iHC mixers and the collapse head are fp32 in the reference
    # and accumulate over 78 layers x 2 sublayers; the per-head sinks join
    # the softmax normalizer; sigmoid top-8-of-256 routing with a correction
    # bias is near-tie-heavy; the indexer head weights decide near-tied key
    # rankings. Kept in step with the model class's cast_predicate, which
    # tests/models/test_hy_v4_model.py cross-checks against this row.
    "hy_v4": ("_hc.", "hc_head.", ".sinks", ".e_score_correction_bias",
              ".mlp.gate.weight", ".weights_proj."),
    # hy_v4_flash: the hy_v4 set, plus the pooled indexer's positional
    # table and the engram's raw arrays (projection bias, gate, row norm,
    # value scale, stream offset), which the reference applies in fp32.
    "hy_v4_flash": ("_hc.", "hc_head.", ".sinks", ".e_score_correction_bias",
                    ".mlp.gate.weight", ".weights_proj.", ".indexer.ape",
                    ".engram.kv_bias", ".engram.gate_weight",
                    ".engram.lookup_norm", ".engram.pre_gamma",
                    ".engram.hc_scale"),
    # hy_v4_flash_vl: the same set under language_model.*; the vision
    # tower casts normally.
    "hy_v4_flash_vl": ("_hc.", "hc_head.", ".sinks",
                       ".e_score_correction_bias", ".mlp.gate.weight",
                       ".weights_proj.", ".indexer.ape", ".engram.kv_bias",
                       ".engram.gate_weight", ".engram.lookup_norm",
                       ".engram.pre_gamma", ".engram.hc_scale"),
    # hy_v4_vl: the hy_v4 set under language_model.*.
    "hy_v4_vl": ("_hc.", "hc_head.", ".sinks", ".e_score_correction_bias",
                 ".mlp.gate.weight", ".weights_proj."),
    # muse_spark: sigmoid top-8-of-256 routing with a selection bias is
    # near-tie-heavy, and the residual alpha/beta scale every layer's stream.
    # Kept in step with the model class's cast_predicate.
    "muse_spark": (".mlp.gate.weight", ".e_score_correction_bias",
                   "_resid_alpha", "_resid_beta"),
    # k2_horizon: sigmoid top-8-of-100 FFN routing and the MoVA value
    # routing pick on scores plus a selection bias, near-tie-heavy, and
    # llama.cpp routes fp32. The value router weight is quantized on the
    # wire, so only its F32 bias qualifies. Kept in step with the model
    # class's cast_predicate.
    "k2_horizon": (".mlp.gate.weight", ".e_score_correction_bias",
                   ".selection_bias"),
    # beam: grouped sigmoid top-8-of-256 routing with a selection bias is
    # near-tie-heavy, and llama.cpp routes fp32. The gate bias is F32 on the
    # wire. Kept in step with the model class's cast_predicate.
    "beam": (".mlp.gate.weight", ".e_score_correction_bias", ".gate_bias"),
    # flint: sigmoid top-6-of-256 routing, near-tie-heavy, and llama.cpp
    # routes fp32. The sinks cast with the weights: mx.fast SDPA takes them
    # in the output dtype. Kept in step with the model class's
    # cast_predicate.
    "flint": (".mlp.gate.weight", ".e_score_correction_bias"),
    # lfm3: the depthwise taps are F32 on the wire and the convolution sums
    # in float32. Kept in step with the model class's cast_predicate.
    "lfm3": (".conv.kernel",),
    # The VLM types carry the same text tower. The vision tower's depthwise
    # taps are F32 on the wire too, and its convolution sums in float32.
    # The speech encoder's short convolutions use the text model's class,
    # and its downsampler's convolutions are F32 on the wire and run in
    # float32.
    # The speech generator's code table holds the FSQ levels, F32 on the
    # wire, and the depth decoder's head norm scales in float32.
    "lfm3_omni": (".conv.kernel", ".spatial_conv.weight",
                  ".downsample.conv_", ".downsample.lin_mid.",
                  ".downsample.lin_end.", "codec_decoder.codebook",
                  "depth_decoder.head_norm"),
    "lfm3_vl": (".conv.kernel", ".spatial_conv.weight"),
    "lfm3_audio": (".conv.kernel", ".downsample.conv_",
                   ".downsample.lin_mid.", ".downsample.lin_end.",
                   "codec_decoder.codebook", "depth_decoder.head_norm"),
    # ricursive: the value-residual logit is F32 on the wire, one per layer.
    # Kept in step with the model class's cast_predicate.
    "ricursive": (".vres_lambda",),
    # inkling2: sigmoid top-8-of-128 routing with a selection bias, the
    # depth-mix and message queries, the clip scales, the relative-bias
    # tables, the convolution taps and the norms are F32 on the wire and
    # used in float32. Kept in step with the model class's FP32_KEEP.
    "inkling2": (".mlp.gate.weight", ".e_score_correction_bias",
                 "_res_query", ".msg_query", ".q_clip", ".rel_clip",
                 ".rel_bias", "_conv", ".loop.", "norm.weight"),
    # inkling2_vl: the same set under language_model.*. The vision norms
    # also match norm.weight; the tower runs in fp32, so that is harmless.
    "inkling2_vl": (".mlp.gate.weight", ".e_score_correction_bias",
                    "_res_query", ".msg_query", ".q_clip", ".rel_clip",
                    ".rel_bias", "_conv", ".loop.", "norm.weight"),
    # nemotron_h: llama.cpp routes in fp32 (F32 wire router and selection
    # bias; Bolt picks top-9 of up to 496), and A_log feeds the fp32 scan.
    # Kept in step with the model class's cast_predicate.
    "nemotron_h": (".mixer.gate.weight", ".e_score_correction_bias",
                   ".A_log"),
    # nemotron_h_omni: the same set under language_model.*. The vision tower
    # keeps its file dtypes (_F16_KEEP_BY_MODEL_TYPE).
    "nemotron_h_omni": (".mixer.gate.weight", ".e_score_correction_bias",
                        ".A_log"),
    "nemotron_h_transcribe": (".mixer.gate.weight",
                              ".e_score_correction_bias", ".A_log"),
    # nemochonk: 3-stream hyper-connection scalars/matrices, fp32 sigmoid
    # top-10-of-512 router and bias, GDP decay parameters, and the 4-row
    # indexer head mixer stay float32, matching Model.cast_predicate.
    "nemochonk": (".hc.", "hc_head_read", ".mlp.gate.weight",
                  ".e_score_correction_bias", ".ssm_a", ".dt_bias",
                  ".weights_proj."),
    "nemochonk_vl": (".hc.", "hc_head_read", ".mlp.gate.weight",
                     ".e_score_correction_bias", ".ssm_a", ".dt_bias",
                     ".weights_proj."),
}

def fp32_keep_for(model_type: str) -> tuple[str, ...]:
    """The float32 pins of ``model_type``: its ``_FP32_KEEP_BY_MODEL_TYPE``
    row, plus its norm weights when ``dtypes.fp32_norms`` says so."""
    keep = _FP32_KEEP_BY_MODEL_TYPE.get(model_type, ())
    if fp32_norms(model_type):
        keep = keep + (NORM_WEIGHT_KEY,)
    return keep


_NORM_OUT_CLASSES: dict[tuple[type, Any], type] = {}


def cast_fp32_norm_outputs(model, act_dtype) -> int:
    """Make each norm module that holds a float32 weight return the wider of
    its input dtype and ``act_dtype``, as a weight in ``act_dtype`` gives, so
    a float32 norm weight never widens the residual stream. Returns the
    number of modules changed. A model class that already does this sets
    ``OUTPUT_IN_INPUT_DTYPE``."""
    if act_dtype == mx.float32:
        return 0
    n = 0
    for _, m in model.named_modules():
        cls = type(m)
        w = m.get("weight") if isinstance(m, dict) else None
        if (not isinstance(w, mx.array) or w.dtype != mx.float32 or w.ndim != 1
                or "norm" not in cls.__name__.lower()
                or getattr(cls, "OUTPUT_IN_INPUT_DTYPE", False)):
            continue
        sub = _NORM_OUT_CLASSES.get((cls, act_dtype))
        if sub is None:
            def __call__(self, x, *a, _base=cls, _act=act_dtype, **k):
                out = wider_float(x.dtype, _act)
                return _base.__call__(self, x, *a, **k).astype(out)

            sub = type(cls.__name__, (cls,), {"__call__": __call__,
                                              "OUTPUT_IN_INPUT_DTYPE": True,
                                              "_act_dtype": act_dtype})
            _NORM_OUT_CLASSES[(cls, act_dtype)] = sub
        m.__class__ = sub  # pyright: ignore[reportAttributeAccessIssue]
        n += 1
    return n


# Params kept at their native f16 through the bf16 cast (no upcast). MLX
# promotes an f16-weight matmul against f32 activations to f32, so these read
# half the bytes of an fp32 pin while computing the same values.
_F16_KEEP_BY_MODEL_TYPE: dict[str, tuple[str, ...]] = {
    # muse_glimmer's mmproj is native F16 and llama.cpp runs the tower with f32
    # activations. 50 residual layers with large outliers (features span +-76)
    # compound bf16 rounding into ~10% relative RMS on the projected embeddings
    # against an f32 run. The tower entry casts its input to f32, so activations
    # ride fp32 promotion while the weights stay F16 - the oracle's own layout.
    # Vision only - the text tower's bf16 holds 16k parity.
    "muse_glimmer": ("vision_tower.", "vision_adapter.", "vision_projection."),
    # muse_spark carries the same tower. Its audio weights are exact in bf16,
    # so the audio encoder takes the plain cast and gives the same output.
    "muse_spark": ("vision_tower.", "vision_adapter.", "vision_projection."),
    "kimi_k25": ("vision_tower.", "mm_projector."),
    # nemotron_h_omni's tower runs in float32 as llama.cpp's does: its F32
    # norms and tables stay F32, Bolt's BF16 weights stay BF16, and Super
    # VL's Q8_0 weights, dequantized to F16 at remap, stay F16.
    "nemotron_h_omni": ("vision_tower.",),
    # nemotron_h_transcribe's speech encoder runs float32 activations over
    # its F16 matrices and F32 norms, as the transformers reference does.
    "nemotron_h_transcribe": ("audio_tower.",),
}

# Params cast to float32 at load, whatever float dtype the file stores them
# in. The rows above act on F32 and F16 tensors only; this one also takes
# BF16 tensors, which the activation cast never visits.
_FP32_CAST_BY_MODEL_TYPE: dict[str, tuple[str, ...]] = {
    # qwen3_vl: the tower's residual stream reaches the thousands in its last
    # blocks, and a 16-bit float drops the small values beside them. Against
    # llama.cpp the main image features of a bfloat16 tower are 9 to 15
    # percent off in relative L2 (worst image token cosine 0.69), and those
    # of a float32 tower 0.3 to 3.7 percent. Float32 activations over the
    # stored 16-bit weights give the same bits, but each matmul then pays a
    # promotion (14 percent of the tower's time at 256 image tokens), so the
    # weights are cast once here. A BF16 mmproj's tower is 1.06 GiB mapped
    # from the file as stored and 2.13 GiB owned after this cast.
    "qwen3_vl": ("vision_tower.",),
    # minimax_m3_vision: the same residual growth (absmax about 170 in the
    # last ten blocks). Against llama.cpp's float32 tower, the worst image
    # token cosine is 0.40 for bfloat16 and 0.98 for float32.
    "minimax_m3_vision": ("vision_tower.",),
    # inkling2: the loop controllers are float32 in the reference. The
    # looped GGUF layout stores them BF16 and llama.cpp mainline F32; the
    # cast makes both load the same values.
    "inkling2": (".loop.",),
    "inkling2_vl": (".loop.",),
}

# The same cast behind an environment switch that is off by default: model
# type -> (variable, substrings).
_FP32_CAST_BY_SWITCH: dict[str, tuple[str, tuple[str, ...]]] = {
    # qwen3_5, qwen3_5_moe (Qwen3.5 and Qwen3.6) carry the qwen3_vl tower.
    # On Qwen3.6-35B-A3B the main image features of the bfloat16 tower are
    # 5 to 6 percent from the float32 tower's in relative L2, and the worst
    # image token has cosine 0.86. The float32 tower costs 19 percent of the
    # tower's time and 12 percent of the time to the first token of a 1200
    # token image request, so these shipped families keep bfloat16 unless
    # the switch is set.
    "qwen3_5": ("GMLX_QWEN35_VISION_FP32", ("vision_tower.",)),
    "qwen3_5_moe": ("GMLX_QWEN35_VISION_FP32", ("vision_tower.",)),
}


class FloatDtypeRules(TypedDict):
    fp32_keep: tuple[str, ...]
    f16_keep: tuple[str, ...]
    fp32_cast: tuple[str, ...]


def float_dtype_rules(model_type: str) -> FloatDtypeRules:
    """The float dtype rows of ``model_type`` as ``_install_and_load``
    keywords. Reads the switch of a ``_FP32_CAST_BY_SWITCH`` row."""
    fp32_cast = _FP32_CAST_BY_MODEL_TYPE.get(model_type, ())
    switch = _FP32_CAST_BY_SWITCH.get(model_type)
    if switch is not None and env_bool(switch[0], False):
        fp32_cast = fp32_cast + switch[1]
    return {
        "fp32_keep": fp32_keep_for(model_type),
        "f16_keep": _F16_KEEP_BY_MODEL_TYPE.get(model_type, ()),
        "fp32_cast": fp32_cast,
    }


def _resolve_native_fp_wire(hf_kquant_meta, log) -> bool:
    """Decide wire vs packed handling for native-fp (mxfp4/nvfp4) tensors.

    Wire mode keeps them as zero-copy GGUF wire bytes dispatched through the
    kq kernels like every k-quant codec (streamable, instant load); packed
    mode eagerly de-interleaves into MLX's packed layout for the stock
    ``mx.gather_qmm(mode=...)`` kernels (materializes every native-fp tensor).

    ``GMLX_NATIVE_FP`` = ``wire`` | ``packed`` | ``auto`` (default). Auto
    picks wire when the kq build carries the codecs, else packed.
    """
    from .native_fp import NATIVE_FP_CODECS

    codecs = {c for c in hf_kquant_meta.values() if c in NATIVE_FP_CODECS}
    if not codecs:
        return False
    mode = env_choice("GMLX_NATIVE_FP", "auto", ("wire", "packed", "auto"))
    supported = codecs <= set(kq.codecs())
    if mode == "wire":
        if not supported:
            missing = sorted(codecs - set(kq.codecs()))
            raise RuntimeError(
                f"GMLX_NATIVE_FP=wire but this mlx-kquant build lacks "
                f"codec(s) {missing}; upgrade mlx-kquant or use packed")
        log("[native-fp] wire mode (env): mxfp4/nvfp4 stay zero-copy wire bytes")
        return True
    if mode == "auto" and supported:
        log("[native-fp] wire mode (auto): mxfp4/nvfp4 stay zero-copy wire bytes")
        return True
    return False


def _native_fp_wire_only_keys(model, hf_kquant_meta) -> set[str]:
    """Weight names of native-fp tensors destined for a dense Linear or a
    MultiLinear leaf.

    These stay ggml wire bytes even in packed mode (kq.quantized_matmul and
    kq.gather_qmm dispatch; no packed module exists for either) - the repack
    must skip them.
    """
    from .modules import MultiLinear
    from .native_fp import NATIVE_FP_CODECS

    wire_only = (nn.Linear,) if MultiLinear is None else (nn.Linear, MultiLinear)
    keys = set()
    for path, mod in tree_flatten(model.leaf_modules(),
                                  is_leaf=nn.Module.is_module):
        wk = f"{path}.weight"
        if (isinstance(mod, wire_only)
                and hf_kquant_meta.get(wk) in NATIVE_FP_CODECS):
            keys.add(wk)
    return keys


def _install_hadamard(model, targets: dict | None, log) -> None:
    """Swap the Hadamard-folded leaves after the kquant swap and record the
    count. No-op for a file with no fold."""
    if not targets:
        return
    from gmlx.upstream.hadamard_share import install_hadamard_sharing
    from .hadamard_modules import install_hadamard_modules

    n = install_hadamard_modules(model, targets)
    loadlog.fact("hadamard", f"{n} folded modules, block {next(iter(targets.values())).block}")
    log(f"[install] Hadamard rotation on {n} folded modules")
    n_shared = install_hadamard_sharing(model)
    if n_shared:
        log(f"[install] Hadamard rotation shared on {n_shared} attention/MLP blocks")


class UnfilledParametersError(RuntimeError):
    """The GGUF weights leave model parameters without a tensor."""


class ParameterShapeError(UnfilledParametersError):
    """A GGUF tensor has another shape than the parameter of its name."""


def _names(names: list[str], n: int = 5) -> str:
    more = f" (+{len(names) - n} more)" if len(names) > n else ""
    return ", ".join(names[:n]) + more


def _require_filled(model_params: dict, loadable: dict, hf_weights,
                    hint: str = "") -> None:
    """Refuse a load that leaves any model parameter without a tensor, or
    gives one a tensor of another shape.

    ``model_params`` maps each parameter name to its shape. GGUF tensors
    with no parameter are dropped (they are logged as redundant). A
    parameter with no tensor keeps its random initialization, and the model
    would run on it. ``load_weights(strict=False)`` checks no shapes, so a
    tensor of another shape would replace its parameter while the config
    still describes the old one. No shape mismatch is allowed."""
    missing = sorted(model_params.keys() - loadable.keys())
    if missing:
        unmatched = sorted(set(hf_weights) - loadable.keys())
        msg = (
            f"the GGUF weights fill {len(model_params) - len(missing)} of "
            f"{len(model_params)} model parameters. Parameters without a "
            f"tensor ({len(missing)}): {_names(missing)}. Tensors without a "
            f"parameter ({len(unmatched)})"
            + (f": {_names(unmatched)}" if unmatched else "")
            + ". The model would run on random weights, so the load stops.")
        raise UnfilledParametersError(msg + (f" {hint}" if hint else ""))
    wrong = sorted(k for k, v in loadable.items()
                   if tuple(v.shape) != tuple(model_params[k]))
    if wrong:
        pairs = [f"{k} (parameter {tuple(model_params[k])}, tensor "
                 f"{tuple(loadable[k].shape)})" for k in wrong]
        msg = (
            f"{len(wrong)} of {len(model_params)} model parameters get a GGUF "
            f"tensor of another shape: {_names(pairs)}. The config does not "
            f"describe these weights, so the load stops.")
        raise ParameterShapeError(msg + (f" {hint}" if hint else ""))


def _install_text_patches(model, log) -> None:
    """The text-model installs of a load: process-wide patches of
    mlx-lm and mlx-vlm, and module swaps that walk the model tree."""
    if install_hd512_sdpa():
        log("[install] head_dim-512 fused SDPA active")
    if install_rope_batch_fix():
        log("[install] rope int-offset batch fix active")
    # Inside the decay wrap (installed first): media blocks stay whole.
    from gmlx.gen.media_spans import (
        install_block_aware_generate_step,
        install_span_aware_prompt_step,
    )
    install_span_aware_prompt_step()
    install_block_aware_generate_step()
    install_prefill_tail()
    if install_prefill_decay():
        log("[install] depth-decay prefill chunking active")
    if install_cascade_sdpa() and install_cascade_stamp():
        log("[install] shared-prefix cascade decode route active")
    if install_sparse_sdpa():
        log("[install] sparse top-k page decode route active (lossy, opt-in)")
    # After the installs whose state it reads.
    gemma4_dispatch.configure(model, log)
    n_fused_moe = install_fused_moe_glu(model)
    if n_fused_moe:
        log(f"[install] fused MoE GLU decode on {n_fused_moe} layers")
    n_routed = install_switch_glu_block_routing(model)
    if n_routed:
        log(f"[install] SwitchGLU block routing (one gather per verify block) on {n_routed} layers")
    n_inv = install_batch_invariant_linears(model)
    if n_inv:
        log(f"[install] batch-invariant kernel on {n_inv} small float projections")
    n_shexp = install_hyv3_shexp_fold(model)
    if n_shexp:
        log(f"[install] shared-expert fold on {n_shexp} MoE layers")
    n_fused_qkv = install_fused_qkv(model)
    if n_fused_qkv:
        log(f"[install] fused QKV decode projection on {n_fused_qkv} layers")
    n_occ = install_occupancy_fuse(model)
    if n_occ:
        log(f"[install] occupancy fusion (qkv + gate/up decode) on "
            f"{n_occ} modules")


def _install_and_load(
    model,
    hf_weights,
    hf_kquant_meta,
    *,
    log,
    sanitize: bool = True,
    no_alias: set[str] | None = None,
    fp32_keep: tuple[str, ...] = (),
    f16_keep: tuple[str, ...] = (),
    fp32_cast: tuple[str, ...] = (),
    source_key: tuple | None = None,
    active_before: float | None = None,
    deferred_tables: dict | None = None,
    hadamard: dict | None = None,
    act_dtype: mx.Dtype | None = None,
    text_patches: bool = True,
    before_load=None,
) -> None:
    """Sanitize -> de-interleave native-fp -> swap kquant leaves -> cast -> load.

    The back half of ``load_model`` (steps 5-7), factored so the two-GGUF VLM
    loader (``gguf/vlm.py``) drives the exact same swap+load behaviour. ``model``
    is mutated in place; ``hf_weights`` keys with no matching model parameter are
    dropped (``strict=False``). ``log`` is a ``print``-like callable.

    ``sanitize=False`` skips ``model.sanitize`` for callers that already produce
    final parameter names: an mlx-vlm Model's sanitize remaps ``language_model.X``
    -> ``language_model.model.X``, which would double-prefix VLM text keys the
    remap has already placed there.

    ``no_alias``: post-remap names of transform results that must own their
    buffers (donation tripwire); tracked through ``model.sanitize`` renames by
    the same suffix match used for the kquant meta.

    ``fp32_keep``: target-name substrings pinned to float32 through the bf16
    cast (see ``_FP32_KEEP_BY_MODEL_TYPE``). ``f16_keep``: substrings kept at
    their native f16 instead (see ``_F16_KEEP_BY_MODEL_TYPE``).
    ``fp32_cast``: substrings cast to float32 from F16, BF16 or F32 (see
    ``_FP32_CAST_BY_MODEL_TYPE``).

    ``deferred_tables``: wire name -> file source for tables the wire load
    skipped (``table_pread.load_table_sources``: read from the file, or
    held in memory as their bytes); attached after the kquant swap.

    ``active_before``: active-memory baseline for the untracked-weights split.
    Callers that read wire bytes before installing must pass the pre-read
    value; wire reads can grow active memory, and a post-read baseline makes
    those tracked bytes register as untracked on top of it.

    ``hadamard``: module path -> ``FoldTarget`` for a Hadamard-folded GGUF
    (``hadamard.hadamard_targets_for``); the named kquant leaves take their
    rotating subclass right after the kquant swap.

    ``act_dtype``: the dtype the float cast targets, default
    ``activation_dtype()``. ``text_patches=False`` skips the text-model
    installs of ``_install_text_patches`` for a model that is not a text
    model. The kquant swap still runs. ``before_load``, when given, runs
    after the installs and before the weights load: a segment of a split
    model prunes the modules it does not hold there.
    """
    loadlog.stage("loading weights")
    if active_before is None:
        active_before = _active_now()
    # 5. sanitize first - model.sanitize may rename keys; rebuild meta.
    # Codec'd tensors can land on non-``.weight`` raw leaves (hc ``fn``),
    # so only the vestigial wire siblings are excluded from the rematch.
    if sanitize and hasattr(model, "sanitize"):
        hf_weights = model.sanitize(hf_weights)
        new_meta: dict[str, str] = {}
        unmatched_meta = set(hf_kquant_meta)
        for new_k in hf_weights:
            if new_k.endswith((".scales", ".biases", ".qscale")):
                continue
            for old_k in list(unmatched_meta):
                if new_k == old_k or new_k.endswith("." + old_k):
                    new_meta[new_k] = hf_kquant_meta[old_k]
                    unmatched_meta.discard(old_k)
                    break
        hf_kquant_meta = new_meta
        if no_alias:
            no_alias = {
                new_k
                for new_k in hf_weights
                for old_k in no_alias
                if new_k == old_k or new_k.endswith("." + old_k)
            }

    # 5b. native-fp codecs (mxfp4/nvfp4): keep as zero-copy wire bytes (wire
    # mode) or de-interleave into MLX's packed layout (packed mode).
    native_fp_wire = _resolve_native_fp_wire(hf_kquant_meta, log)
    if not native_fp_wire:
        from .native_fp import repack_native_fp_weights

        n_fp = repack_native_fp_weights(
            hf_weights, hf_kquant_meta,
            skip=_native_fp_wire_only_keys(model, hf_kquant_meta))
        if n_fp:
            log(
                f"[native-fp] de-interleaved {n_fp} mxfp4/nvfp4 tensors -> MLX packed layout"
            )

    # 6. swap leaves with kquant equivalents.
    dequant = dequantize_unattachable_leaves(model, hf_weights, hf_kquant_meta)
    if dequant:
        log(f"[install] dequantized {len(dequant)} raw-array leaves to f32: "
            + ", ".join(dequant[:3])
            + (f" (+{len(dequant) - 3} more)" if len(dequant) > 3 else ""))
    n_replaced = install_kquant_modules(
        model, hf_kquant_meta, native_fp_wire=native_fp_wire,
        hf_weights=hf_weights)
    log(f"[install] replaced {n_replaced} leaves with kquant modules")
    _install_hadamard(model, hadamard, log)
    install_out_scales(model, hf_weights, hf_kquant_meta)

    from gmlx.stream.table_pread import (held_table_params,
                                         install_deferred_tables,
                                         install_lines)
    attached = install_deferred_tables(model, deferred_tables or {})
    # These bytes are in no [stream] line: a file-backed table is in no
    # budget total either, and a held one is a weight.
    for line in install_lines(deferred_tables or {}, attached):
        log(line)

    if text_patches:
        _install_text_patches(model, log)
    if before_load is not None:
        before_load()

    # 7. partition by what the constructed model actually defines + load.
    model.eval()
    # A table held in memory read its bytes from the file at its install.
    held = held_table_params(model)
    model_params = {p: v.shape for p, v in tree_flatten(model.parameters())
                    if isinstance(v, mx.array) and p not in held}
    loadable = {k: v for k, v in hf_weights.items() if k in model_params}
    redundant = sorted(set(hf_weights.keys()) - set(loadable.keys()))
    if redundant:
        log(
            f"[load_weights] dropping {len(redundant)} redundant tensors "
            f"(no model slot): {redundant[:3]}..."
        )
    _require_filled(model_params, loadable, hf_weights)

    if act_dtype is None:
        act_dtype = activation_dtype()
    act_name = dtype_name(act_dtype)
    n_cast = n_fp32 = 0
    for k in list(loadable):
        if k.endswith(".qscale"):
            continue
        v = loadable[k]
        if (fp32_cast and k not in hf_kquant_meta
                and v.dtype in (mx.float32, mx.float16, mx.bfloat16)
                and any(s in k for s in fp32_cast)):
            if v.dtype != mx.float32:
                # 2 bytes to 4: the result owns its buffer.
                loadable[k] = v.astype(mx.float32)
                n_fp32 += 1
            continue
        if v.dtype in (mx.float32, mx.float16) and k not in hf_kquant_meta:
            if k.endswith((".out_scale", ".post_scale")) or (
                    fp32_keep and any(s in k for s in fp32_keep)):
                if v.dtype != mx.float32:      # e.g. F16 ape tables
                    loadable[k] = v.astype(mx.float32)
                continue
            if f16_keep and any(s in k for s in f16_keep):
                continue
            if v.dtype == act_dtype:
                continue                       # already the activation dtype
            if v.dtype == mx.float16:
                # Same-itemsize f16->bf16 gets buffer-donated into the source
                # view -- a write through the zero-copy file mapping (dropped
                # on read-only maps, leaving f16 bits typed as bf16). The f32
                # hop makes both steps size-changing, so neither can donate.
                v = v.astype(mx.float32)
            loadable[k] = v.astype(act_dtype)
            n_cast += 1
    if n_cast:
        log(f"[dtype] cast {n_cast} float params (norms etc.) to {act_name}")
    if n_fp32:
        log(f"[dtype] cast {n_fp32} 16-bit float params to float32")

    model.load_weights(list(loadable.items()), strict=False)
    log(f"[load_weights] loaded {len(loadable)} / {len(model_params)} model parameters")
    from . import expert_store

    expert_store.build_at_load(model, drop=(loadable, hf_weights),
                                paths=source_key_paths(source_key) or None)
    _warm_mmap_residency(model, log=log, active_before=active_before,
                         source_key=source_key)

    _verify_zero_copy_views(model, no_alias, log)


def _dequantize_diffusion_embedding(model, log) -> None:
    """Replace a DiffusionGemma kquant ``embed_tokens`` with a bf16 embedding.

    The denoiser mixes embedding rows weighted by token probabilities
    (``probs @ embed_tokens.weight``) - in both the model's self-conditioning
    path and the engine's soft-embedding step. That needs a dense float table;
    kquant wire bytes feed neither, and the stock fast path only special-cases
    ``nn.QuantizedEmbedding``. So dequantize the table to a plain
    ``nn.Embedding`` at the activation dtype (a layout the model handles
    natively), in row chunks to stay under the single-dispatch grid limit. The
    tied ``as_linear`` logits then run at that dtype too. Other quantized
    leaves are untouched.
    """
    emb = model.model.decoder.embed_tokens
    if not isinstance(emb, KQuantEmbedding):
        return
    n, dims, codec = emb.num_embeddings, emb.dims, emb.kquant_type
    packed, scales = emb["weight"], emb["scales"]
    chunk = 16384
    act_dtype = activation_dtype()
    rows = [
        kq.dequantize(
            packed[i : i + chunk].reshape(-1, packed.shape[-1]), scales, codec
        )
        .reshape(min(chunk, n - i), dims)
        .astype(act_dtype)
        for i in range(0, n, chunk)
    ]
    table = mx.concatenate(rows, axis=0) if len(rows) > 1 else rows[0]
    mx.eval(table)
    new_emb = nn.Embedding(n, dims)
    new_emb.weight = table
    new_emb.freeze()
    model.model.decoder.embed_tokens = new_emb
    log(
        f"[diffusion] dequantized embed_tokens {codec}->"
        f"{activation_dtype_name()} ({n}x{dims})"
    )


# Archs whose sparse-attention indexer tensors may arrive via a companion
# sidecar GGUF when the model file itself was converted without them.
_INDEXER_SIDECAR_ARCHS = frozenset({"minimax-m3"})


def _resolve_indexer_sidecar(
    gguf_path: str, arch: str | None, tensor_shapes: dict, env=None
) -> str | None:
    """Path of the MSA indexer sidecar GGUF to merge, or None
    (:func:`indexer_sidecar`), with a warning when there is none or more
    than one."""
    return indexer_sidecar(gguf_path, arch, tensor_shapes, warn=loadlog.warn, env=env)


def indexer_sidecar(gguf_path: str, arch: str | None, tensor_names, *,
                    warn=None, env=None) -> str | None:
    """Path of the MSA indexer sidecar GGUF a load of ``gguf_path`` merges,
    or None.

    Only fires for ``_INDEXER_SIDECAR_ARCHS`` models whose GGUF lacks the
    indexer tensors (either spelling) among ``tensor_names``.
    ``GMLX_INDEXER_SIDECAR`` overrides discovery - a path, or
    ``0``/``off``/``none`` to disable; otherwise the model's directory is
    scanned for ``*indexer*.gguf`` (:func:`discovery.indexer_sidecars`) and
    the first taken. A sidecar-less indexless model loads dense with a
    one-time quality warning through ``warn``, which also hears of more
    than one sidecar. ``GMLX_MSA_DISABLE=1`` skips the sidecar (and the
    warning) entirely. Each is read from ``env``, a model's env window,
    before ``os.environ``.
    """
    from gmlx.envflags import env_value

    if arch not in _INDEXER_SIDECAR_ARCHS:
        return None
    if (env_value("GMLX_MSA_DISABLE", env) or "") == "1":
        return None  # MSA off: sanitize would drop the merged tensors anyway
    if any(".indexer." in n or ".index_q_proj." in n for n in tensor_names):
        return None  # native MSA GGUF - nothing to merge
    named = env_value("GMLX_INDEXER_SIDECAR", env)
    if named is not None:
        if named.strip().lower() in ("", "0", "off", "none"):
            return None
        p = os.path.abspath(os.path.expanduser(named))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"GMLX_INDEXER_SIDECAR not found: {p}")
        return p
    from gmlx.load.discovery import indexer_sidecars

    model_dir = os.path.dirname(os.path.abspath(gguf_path))
    cand = indexer_sidecars(model_dir)
    if not cand:
        if warn is not None:
            warn(
                f"{arch}: no MSA indexer tensors in the GGUF and no "
                "*indexer*.gguf sidecar next to it - running DENSE attention. "
                "The model is trained with sparse attention; dense output "
                "degrades at long context (reasoning loops). Use an MSA-converted "
                "GGUF or place an indexer sidecar beside the model "
                "(GMLX_INDEXER_SIDECAR overrides discovery)."
            )
        return None
    if len(cand) > 1 and warn is not None:
        warn(
            f"multiple indexer sidecars in {model_dir}; using {cand[0]} "
            "(set GMLX_INDEXER_SIDECAR to pick)"
        )
    return cand[0]


def merge_indexer_sidecar(gguf_path, arch, arrays, kquant_meta, meta,
                          tensor_shapes, *, zero_copy=True, log=None,
                          keep=None) -> None:
    """Merge the indexer sidecar that ``_resolve_indexer_sidecar`` finds
    into the wire set in place, ahead of remap and config synthesis, so its
    tensors flow like a native MSA GGUF's. The text and VLM loads share it.
    ``keep``, when given, says which sidecar tensors a segment load reads."""
    sidecar = _resolve_indexer_sidecar(gguf_path, arch, tensor_shapes)
    if not sidecar:
        return
    extra_skip: tuple[str, ...] = ()
    if keep is not None:
        from gmlx.load.headerscan import scan_gguf
        from gmlx.load.preflight import find_split_shards

        try:
            extra_skip = tuple(
                t.name
                for shard in find_split_shards(sidecar)
                for t in scan_gguf(shard, array_limit=0).tensors
                if not keep(t.name)
            )
        except OSError:
            extra_skip = ()
    s_arrays, s_kmeta, _s_arch, s_meta, s_shapes = load_gguf_wire_bytes(
        sidecar, zero_copy=zero_copy, expect_quant=False, extra_skip=extra_skip
    )
    if keep is not None:
        s_arrays = {k: v for k, v in s_arrays.items() if keep(k)}
        s_kmeta = {k: v for k, v in s_kmeta.items() if keep(k)}
    arrays.update(s_arrays)
    kquant_meta.update(s_kmeta)
    tensor_shapes.update(s_shapes)
    meta.update({k: v for k, v in s_meta.items() if ".attention.indexer." in k})
    loadlog.fact("indexer-sidecar", os.path.basename(sidecar))
    if log is not None:
        log(f"[sidecar] merged {len(s_arrays)} indexer tensors from "
            f"{os.path.basename(sidecar)}")


# The load-time kernel warms by model type, text and vision: each builds
# kernels of its family that would otherwise build on the first request.
# V4.1 runs other variants of the dsa kernels (causal prefill, the
# candidate-set decode), so the DeepSeek-V4 warm set would not cover it.
_DSA_WARM_TYPES = ("deepseek_v4", "deepseek_v4_vl")
# Each width of a verify block is its own router kernel.
_ROUTER_WARM_TYPES = ("hy_v4", "hy_v4_flash", "hy_v4_vl", "hy_v4_flash_vl")


def warm_family_kernels(model, model_type, act_dtype, log) -> int:
    """Build the kernels of ``model_type``'s family that load warms, after
    the install: every loader (text, vision, MTP target) calls this once.
    Returns the count built; 0 for a type with no warm."""
    t_warm = time.perf_counter()
    if model_type in _DSA_WARM_TYPES:
        from gmlx.models.deepseek_v4.model import warm_kernel_pipelines

        n_warm, what = warm_kernel_pipelines(), "dsa indexer kernel pipelines"
    elif model_type in _ROUTER_WARM_TYPES:
        from gmlx.models.hy_v4_flash.row_kernels import (
            warm_router_rows, warm_row_kernels)

        n_warm = (warm_router_rows(model, act_dtype)
                  + warm_row_kernels(model, act_dtype))
        what = "router rows and row kernels"
    else:
        return 0
    if n_warm:
        log(f"[warm] {n_warm} {what} compiled "
            f"({time.perf_counter() - t_warm:.2f}s)")
    return n_warm


# Public load entry point


@loadlog.seeds
@rope_scaling.scoped
@clear_joined_after
def load_model(
    gguf_path: str,
    *,
    arch: str | None = None,
    hf_source: str | None = None,
    chat_template: str | None = None,
    target_prefix: str = "",
    no_remap: bool = False,
    fail_on_unknown: bool = False,
    zero_copy: bool = True,
    verbose: bool = False,
    rope_override: rope_scaling.RopeOverride | None = None,
    decision: bool = False,
    segment=None,
    on_read=None,
):
    """Load a text-only GGUF K-quant file into an mlx-lm model.

    Returns ``(model, config, tokenizer)``. The model is a stock mlx-lm
    ``class Model`` with quantized leaves swapped for ``KQuant*`` modules; it
    drives normally under ``mlx_lm.generate`` / ``stream_generate``.

    Args:
        gguf_path: path to a (possibly sharded) GGUF file.
        arch: override ``general.architecture`` detection.
        hf_source: load the model config from this local dir's ``config.json``
            or HF repo id instead of synthesizing it from GGUF metadata. Also
            unlocks arches that have an mlx-lm model class but no config
            synthesizer yet, and fixes variants whose synthesized constants
            are wrong (e.g. gemma-2/3 27B ``query_pre_attn_scalar``).
        chat_template: inline Jinja string or path to a ``.jinja``/``.txt`` file
            that replaces the GGUF's chat template (threaded into the
            tokenizer synthesizer).
        target_prefix: prepend to all remapped tensor names.
        no_remap: skip GGUF->HF name remap (raw GGUF names).
        fail_on_unknown: hard-fail on any tensor with no remap entry.
        zero_copy: load tensors as no-copy mmap views (default) vs memcpy.
        verbose: print load diagnostics (default quiet; the CLI drives
            its own spinner/summary session instead).
        rope_override: rope scaling options (``--rope-scaling`` and the
            other llama.cpp rope flags) over the GGUF header keys.
        decision: the caller runs the decision forward, so a decision
            model loads (``gmlx.load.decision``). Every other caller
            gets ``DecisionModelOnly`` for one.
        segment: a ``gmlx.cluster.segment.Segment``: read and keep only
            that segment's layers of a split model. The tensors it does
            not hold get no mmap view, and the built model is pruned to
            the segment before its weights load. The model type must have
            a cluster adapter. Its page-cache populate reads only the
            tensors it holds.
        on_read: called with the bytes of each run the page-cache populate
            reads, from its reader threads: the load's progress through
            its weights.
    """

    _log = loadlog.verbose_print
    active_before = _active_now()
    if hf_source is not None and not rope_scaling.active_override().is_empty():
        # The supplied config skips the synthesizer, which applies them.
        raise ValueError(
            "the rope scaling options do not apply to a config from "
            "hf_source (--hf-source); drop one of them")

    # 0. preflight - discover shards, classify codecs (IQ / unsupported types
    #    refuse here, naming the codec, before kq.load_gguf's cryptic
    #    "unsupported type N"), and gate on the architecture. Reads only the
    #    GGUF header via gguf-py, so it stays cheap on multi-GB files.
    loadlog.stage("reading gguf metadata")
    pf = preflight(gguf_path, arch=arch, hf_source=hf_source)
    pf.refuse_decision(decision)
    arch = pf.arch
    widen_eval_tape(arch)
    loadlog.fact("arch", arch)
    loadlog.fact_file_size(pf.shards)
    _log(f"[arch] {arch}")

    # Kick off the page-cache populate as early as the shard list exists so
    # the disk stream overlaps the whole CPU-bound remainder of load (the
    # phase-7 residency warm dedupes via the populate registry).
    keep = None if segment is None else segment.holds
    maybe_populate_for_load(pf.shards, log=_log, keep=keep, on_read=on_read)

    # Larger-than-RAM shards leave a stale cache remnant that taxes the next
    # process's fault path; sweep it back to the free list at exit.
    from gmlx.stream.pagecache import register_streaming_release
    register_streaming_release(pf.shards)

    # 1. load wire bytes via kq.load_gguf (now known IQ-free; shards reused).
    loadlog.stage("reading tensors")
    t0 = time.perf_counter()
    extra_skip: list[str] = []
    if segment is not None:
        from gmlx.cluster.segment import wire_skip

        extra_skip = wire_skip(pf.shards, segment)
        _log(f"[segment] layers {segment.start}-{segment.end - 1} of "
             f"{segment.n_layers}: skipping {len(extra_skip)} tensors")
    arrays, kquant_meta, _arch_meta, meta, tensor_shapes = load_gguf_wire_bytes(
        gguf_path, zero_copy=zero_copy, shards=pf.shards, arch=arch,
        extra_skip=extra_skip,
    )
    _log(
        f"[gguf] {len(arrays)} arrays, {len(kquant_meta)} kquant "
        f"({time.perf_counter() - t0:.2f}s)"
    )

    # 1a. MSA indexer sidecar (minimax-m3): community GGUFs converted by the
    #     dense-only port ship without the blk.N.indexer.* tensors the sparse
    #     attention path needs. A small companion GGUF holding just those
    #     tensors (+ the attention.indexer.* KVs) can sit next to the model;
    #     its contents merge into the wire set ahead of remap/synth so they
    #     flow exactly like a native MSA GGUF's.
    merge_indexer_sidecar(gguf_path, arch, arrays, kquant_meta, meta,
                          tensor_shapes, zero_copy=zero_copy, log=_log,
                          keep=None if segment is None else segment.holds)

    # 1b. coalesce legacy per-expert MoE weights (old Mixtral split format) into
    #     the stacked `_exps` form the remap + SwitchGLU expect. No-op otherwise.
    arrays, kquant_meta, n_coalesced = coalesce_split_experts(arrays, kquant_meta)
    if n_coalesced:
        _log(f"[gguf] coalesced {n_coalesced} split-expert groups -> stacked _exps")

    # 1c. granitemoehybrid: fuse each layer's shared-expert gate/up pair into
    #     the single fused tensor mlx-lm's shared_mlp.input_linear expects.
    #     Arch-gated - every other shexp arch keeps the halves separate.
    if arch == "granitehybrid":
        arrays, kquant_meta, n_fused = fuse_shexp_gate_up(arrays, kquant_meta)
        if n_fused:
            _log(
                f"[gguf] fused {n_fused} shared-expert gate/up pairs "
                f"-> ffn_gate_up_shexp"
            )

    # 2. remap names + layout. Head counts (for the llama.cpp Q/K permute) come
    # from the decoded GGUF KV; head_count_kv may be a per-layer array.
    loadlog.stage("remapping tensors")
    n_head = read_int(meta, f"{arch}.attention.head_count")
    n_head_kv = first_nonzero_int(meta, f"{arch}.attention.head_count_kv")

    # llama.cpp bakes Llama-3.x "llama3" rope scaling into a per-dim factors
    # tensor (no scaling KV survives conversion); copy it out before remap
    # drops it so the rope patch below can restore long-context fidelity.
    rope_factors = arrays.get("rope_freqs.weight")
    if rope_factors is not None:
        rope_factors = mx.array(np.asarray(rope_factors, dtype=np.float32))

    owned_names: set[str] = set()
    hf_weights, hf_kquant_meta, stats = remap_arrays(
        arrays,
        kquant_meta,
        arch,
        no_remap=no_remap,
        target_prefix=target_prefix,
        fail_on_unknown=fail_on_unknown,
        n_head=n_head,
        n_head_kv=n_head_kv,
        owned_names=owned_names,
    )
    n_nextn_dropped = strip_nextn_trunk_overflow(hf_weights, hf_kquant_meta, meta, arch)
    if n_nextn_dropped:
        _log(f"[gguf] dropped {n_nextn_dropped} NextN/MTP-block trunk entries")
    # hf_weights now holds the only ref to each wire view; drop arrays so the
    # native-fp repack below can free each view as it packs it (caps 120B peak).
    del arrays

    from collections import Counter

    loadlog.fact("codecs", Counter(hf_kquant_meta.values()))
    if loadlog.is_verbose():
        print_inventory(arch, kquant_meta, hf_kquant_meta, stats)
    from .hadamard import hadamard_targets_for

    hadamard_targets = hadamard_targets_for(
        meta, arch, tensor_shapes, target_prefix=target_prefix)

    # 3. build unquantized model from synthesized (or supplied) config.
    loadlog.stage("building model")
    if hf_source is not None:
        config_dict = _vocab_from_token_embd(
            _load_config_from_source(hf_source), tensor_shapes)
    else:
        from .config_synth import synthesize_config

        config_dict = synthesize_config(meta, tensor_shapes)
    model, config = build_model(config_dict)
    loadlog.fact("model_type", config.get("model_type"))
    seg_adapter = None
    if segment is not None:
        from gmlx.cluster.segment import segment_adapter

        seg_adapter = segment_adapter(model, config.get("model_type"), segment)
    if config.get("use_sparse_attention"):
        loadlog.fact(
            "attn",
            "dense (GMLX_MSA_DISABLE)"
            if os.environ.get("GMLX_MSA_DISABLE", "") == "1"
            else "msa",
        )

    # 4. runtime patches.
    # 4a. qwen3next split-GDN wire layout (current llama.cpp converts split
    #     in_proj_qkvz -> attn_qkv + attn_gate): restructure the GDN modules so
    #     the remapped split weights land directly. Must precede sanitize and
    #     the kquant leaf swap.
    if config.get("model_type") == "qwen3_next" and config.get("gdn_split_layout"):
        _patch_qwen3next_split_gdn(model)

    # 4a'. hunyuan MoE router: mlx-lm omits the norm_topk_prob rescale that
    #      the HF reference and llama.cpp both apply - without it A13B
    #      degenerates from the first token.
    if config.get("model_type") == "hunyuan":
        _patch_hunyuan_norm_topk(model)

    # 4a''. llama-3.x long-context rope: restore the "llama3" scaling that
    #       llama.cpp baked into rope_freqs.weight (see _patch_rope_factors).
    if rope_factors is not None and config.get("model_type") == "llama":
        _patch_rope_factors(model, rope_factors)
    # lfm3: the factors hold the full-attention layers' partial rotation.
    # llama.cpp requires the tensor.
    if config.get("model_type") == "lfm3":
        if rope_factors is None:
            raise ValueError(
                "lfm3: the GGUF has no rope_freqs tensor, which holds the "
                "full-attention layers' rotation")
        rotated = model.set_full_rope_factors(rope_factors)
        loadlog.verbose_print(
            f"[patch] lfm3 full-attention rope rotates {rotated} of "
            f"{config.get('head_dim')} dims")

    # 4a'''. rope scaling: the resolved table replaces the class's rope on
    #        the architectures the swap covers (gmlx.load.rope_swap).
    rope_swap.apply(model, config)

    # 4b. GGUF V-head order for asymmetric K/V heads: each gated-delta
    #     layer took it from kv_head_layout in the config. Refuse a tree
    #     that would pair its heads in the grouped order.
    require_tiled_gdn(model, config)

    # 4c. DeepSeek-V3.2 / glm-dsa decode correctness. Fixes only visible past
    #     index_topk (~2048), so generation "starts strong then degrades at depth":
    #       (rope) the indexer must rope its q/k with DeepSeek's INTERLEAVED
    #         convention (mlx traditional=True) - the same as the main attention and
    #         stock mlx-lm. HF's apply_rotary_pos_emb deinterleaves then rotate_half,
    #         which equals interleaved for the score q*k. Also k_norm eps=1e-6 + fp32
    #         selection. Kill with GMLX_DSV32_INDEXER_ROPE=0 /
    #         GMLX_DSV32_INDEXER_FP32=0.
    #       (routing) the MoE router runs in bf16 vs HF's fp32, flipping borderline
    #         expert picks. Kill with GMLX_DSV32_GATE_FP32=0.
    #       (sink/local) even with the above, the indexer scores the BOS attention-
    #         sink + most-recent keys very negative in ~17/78 layers and drops them,
    #         though the main attention parks 0.5-0.99 of its weight there
    #         (StreamingLLM) - the residual degradation. The fp32 indexer force-keeps
    #         sink+local (GMLX_DSV32_SINK/_LOCAL). Why our score diverges from
    #         llama (which keeps them via score alone) is unresolved; sparse stays
    #         experimental and dense is the default.
    #       (secondary, retired default) the L==1 gather decode was suspected of
    #         corrupting the sampling tail on an early stack; re-tested clean, so
    #         stock gather is the default. GMLX_DSV32_MASK_DECODE=1 re-arms the
    #         mask-path mitigation.
    if config.get("model_type") in ("glm_moe_dsa", "deepseek_v32"):
        _patch_dsv32_indexer_rope(model)
        _patch_dsv32_indexer_fp32(model)
        _patch_dsv32_moe_gate_fp32(model)
        _patch_dsv32_moe_scores(model)
        _patch_dsv32_mask_decode(model)
        _patch_dsv32_dense_default(model)  # exact default; GMLX_DSV32_SPARSE=1 -> sparse (experimental)

    # 5. sanitize first - model.sanitize may rename keys; rebuild meta.
    # Codec'd tensors can land on non-``.weight`` raw leaves (hc ``fn``),
    # so only the vestigial wire siblings are excluded from the rematch.
    if hasattr(model, "sanitize"):
        hf_weights = model.sanitize(hf_weights)
        new_meta: dict[str, str] = {}
        unmatched_meta = set(hf_kquant_meta)
        for new_k in hf_weights:
            if new_k.endswith((".scales", ".biases", ".qscale")):
                continue
            for old_k in list(unmatched_meta):
                if new_k == old_k or new_k.endswith("." + old_k):
                    new_meta[new_k] = hf_kquant_meta[old_k]
                    unmatched_meta.discard(old_k)
                    break
        hf_kquant_meta = new_meta
        if owned_names:
            owned_names = {
                new_k
                for new_k in hf_weights
                for old_k in owned_names
                if new_k == old_k or new_k.endswith("." + old_k)
            }

    # 5b. native-fp codecs (mxfp4/nvfp4): wire mode keeps them as zero-copy
    #     ggml wire bytes on the kq kernels (like every k-quant codec, so they
    #     stream); packed mode de-interleaves into MLX's packed (uint32 weight
    #     + uint8 scales) layout, in place - a pure byte/nibble shuffle (no
    #     dequant) that drives mx.gather_qmm(mode=<codec>) but materializes
    #     every native-fp tensor.
    native_fp_wire = _resolve_native_fp_wire(hf_kquant_meta, _log)
    if not native_fp_wire:
        from .native_fp import repack_native_fp_weights

        n_fp = repack_native_fp_weights(
            hf_weights, hf_kquant_meta,
            skip=_native_fp_wire_only_keys(model, hf_kquant_meta))
        if n_fp:
            _log(
                f"[native-fp] de-interleaved {n_fp} mxfp4/nvfp4 tensors -> MLX packed layout"
            )

    # 6. swap leaves with kquant equivalents.
    loadlog.stage("installing quantized weights")
    from gmlx.stream.table_pread import load_table_sources
    deferred = load_table_sources(
        pf.shards, arch, holds=None if segment is None else segment.holds)
    dequant = dequantize_unattachable_leaves(model, hf_weights, hf_kquant_meta)
    if dequant:
        _log(f"[install] dequantized {len(dequant)} raw-array leaves to f32: "
             + ", ".join(dequant[:3])
             + (f" (+{len(dequant) - 3} more)" if len(dequant) > 3 else ""))
    n_replaced = install_kquant_modules(
        model, hf_kquant_meta, native_fp_wire=native_fp_wire,
        act_dtype=activation_dtype(config.get("model_type")),
        hf_weights=hf_weights)
    _log(f"[install] replaced {n_replaced} leaves with kquant modules")
    _install_hadamard(model, hadamard_targets, _log)
    install_out_scales(model, hf_weights, hf_kquant_meta)

    from gmlx.stream.table_pread import (held_table_params,
                                         install_deferred_tables,
                                         install_lines)
    attached = install_deferred_tables(model, deferred)
    # These bytes are in no [stream] line: a file-backed table is in no
    # budget total either, and a held one is a weight.
    for line in install_lines(deferred, attached):
        _log(line)

    if install_hd512_sdpa():
        _log("[install] head_dim-512 fused SDPA active")
    if install_rope_batch_fix():
        _log("[install] rope int-offset batch fix active")
    # Inside the decay wrap (installed first): media blocks stay whole.
    from gmlx.gen.media_spans import (
        install_block_aware_generate_step,
        install_span_aware_prompt_step,
    )
    install_span_aware_prompt_step()
    install_block_aware_generate_step()
    install_prefill_tail()
    if install_prefill_decay():
        _log("[install] depth-decay prefill chunking active")
    if install_cascade_sdpa() and install_cascade_stamp():
        _log("[install] shared-prefix cascade decode route active")
    if install_sparse_sdpa():
        _log("[install] sparse top-k page decode route active (lossy, opt-in)")
    # After the installs whose state it reads.
    gemma4_dispatch.configure(model, _log)
    n_fused_moe = install_fused_moe_glu(model)
    if n_fused_moe:
        _log(f"[install] fused MoE GLU decode on {n_fused_moe} layers")
    n_routed = install_switch_glu_block_routing(model)
    if n_routed:
        _log(f"[install] SwitchGLU block routing (one gather per verify block) on {n_routed} layers")
    n_inv = install_batch_invariant_linears(model)
    if n_inv:
        _log(f"[install] batch-invariant kernel on {n_inv} small float projections")
    n_shexp = install_hyv3_shexp_fold(model)
    if n_shexp:
        _log(f"[install] shared-expert fold on {n_shexp} MoE layers")
    n_fused_qkv = install_fused_qkv(model)
    if n_fused_qkv:
        _log(f"[install] fused QKV decode projection on {n_fused_qkv} layers")
    n_occ = install_occupancy_fuse(model)
    if n_occ:
        _log(f"[install] occupancy fusion (qkv + gate/up decode) on "
             f"{n_occ} modules")

    # 6b. a segment of a split model: the layers other nodes hold, and off
    #     the coordinator the embedding, norm and head, leave the tree now,
    #     after sanitize and the installs saw the whole skeleton.
    if seg_adapter is not None:
        seg_adapter.prune(model, segment)

    # 7. partition by what the constructed model actually defines + load.
    loadlog.stage("loading weights")
    model.eval()
    # A table held in memory read its bytes from the file at its install.
    held = held_table_params(model)
    model_params = {p: v.shape for p, v in tree_flatten(model.parameters())
                    if isinstance(v, mx.array) and p not in held}
    loadable = {k: v for k, v in hf_weights.items() if k in model_params}
    redundant = sorted(set(hf_weights.keys()) - set(loadable.keys()))
    if redundant:
        _log(
            f"[load_weights] dropping {len(redundant)} redundant tensors "
            f"(no model slot): {redundant[:3]}..."
        )
    _require_filled(
        model_params, loadable, hf_weights,
        hint=(f"hf_source {hf_source!r} builds model_type "
              f"{config.get('model_type')!r}, whose parameters do not match "
              f"this GGUF." if hf_source is not None else ""))

    # Cast non-quantized float params (norms, SSM weights, and the F16 matrix
    # weights some conversions ship - e.g. gemma-3n's AltUp/LAuReL/per-layer
    # projections) to the activation dtype so activations flow at one width,
    # avoiding float32 kernel promotion (and mixed-width dtype mismatches) in
    # quantized/regular matmul.
    # Model-types in _FP32_KEEP_BY_MODEL_TYPE pin listed params to float32,
    # and those in dtypes.NO_FLOAT16_MODEL_TYPES run float32 over float16.
    fp32_keep = fp32_keep_for(config.get("model_type") or "")
    fp32_cast = float_dtype_rules(config.get("model_type") or "")["fp32_cast"]
    act_dtype = activation_dtype(config.get("model_type"))
    act_name = activation_dtype_name(config.get("model_type"))
    n_cast = 0
    for k in list(loadable):
        if k.endswith(".qscale"):
            continue
        v = loadable[k]
        if (fp32_cast and k not in hf_kquant_meta
                and v.dtype in (mx.float16, mx.bfloat16)
                and any(s in k for s in fp32_cast)):
            loadable[k] = v.astype(mx.float32)
            continue
        if v.dtype in (mx.float32, mx.float16) and k not in hf_kquant_meta:
            if k.endswith((".out_scale", ".post_scale")) or (
                    fp32_keep and any(s in k for s in fp32_keep)):
                if v.dtype != mx.float32:      # e.g. F16 ape tables
                    loadable[k] = v.astype(mx.float32)
                continue
            if v.dtype == act_dtype:
                continue                       # already the activation dtype
            if v.dtype == mx.float16:
                # Same-itemsize f16->bf16 gets buffer-donated into the source
                # view -- a write through the zero-copy file mapping (dropped
                # on read-only maps, leaving f16 bits typed as bf16). The f32
                # hop makes both steps size-changing, so neither can donate.
                v = v.astype(mx.float32)
            loadable[k] = v.astype(act_dtype)
            n_cast += 1
    if n_cast:
        _log(f"[dtype] cast {n_cast} float params (norms etc.) to {act_name}")

    model.load_weights(list(loadable.items()), strict=False)
    _log(
        f"[load_weights] loaded {len(loadable)} / {len(model_params)} model parameters"
    )
    from . import expert_store

    expert_store.build_at_load(model, drop=(loadable, hf_weights),
                                paths=pf.shards)
    if fp32_norms(config.get("model_type")):
        n_norms = cast_fp32_norm_outputs(model, act_dtype)
        if n_norms:
            _log(f"[dtype] {n_norms} norms keep float32 weights and return "
                 f"{act_name} ({NORM_ENV_VAR}=activation casts them)")
    _warm_mmap_residency(model, log=_log, paths=pf.shards,
                         active_before=active_before, keep=keep,
                         on_read=on_read,
                         source_key=(None if segment is None
                                     else segment_source_key(pf.shards, segment)))

    # DiffusionGemma's denoiser needs a dense float embedding table for its
    # probability-weighted soft-embedding step; dequantize it post-load.
    if config.get("model_type") == "diffusion_gemma":
        _dequantize_diffusion_embedding(model, _log)

    _verify_zero_copy_views(model, owned_names, _log)

    # Fused gated-delta decode kernel - opt-in on MoE, where the sparse
    # per-layer matmuls leave the chain's launch latency exposed. Dense
    # hybrids win too (+1.5% sync decode on qwen3.6-27b; the old dense
    # "wash" was measured under the served async pipeline, which hides
    # launch-valley wins). Fused output is closer to f32 truth than the
    # stock bf16 chain (per-layer max-err ~2x lower), so greedy token
    # drift vs stock is benign tie-flips. Must run after load_weights and
    # the kquant leaf swap: the z/b/a merge snapshots the loaded weights,
    # and its quantized-z guard must see the swapped leaves.
    if config.get("model_type") in (
        "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"
    ):
        _patch_gated_delta_fused_decode(model)

    counts, n_fused_gemv = install_view_rebinds(model, config.get("model_type"))
    if counts is not None:
        loadlog.verbose_print(
            f"[patch] qwen4_exp: fused GDN decode on {counts['gdn_fused']} "
            f"layers, b/a matvecs concatenated on {counts['gdn_ba_cat']}")
    if n_fused_gemv:
        _log(f"[install] gemv row fusion on {n_fused_gemv} projection pairs")
    warm_family_kernels(model, config.get("model_type"), act_dtype, _log)

    # 8. tokenizer (synthesized from GGUF metadata), wrapped with the full EOS
    #    set so generation stops on turn-end tokens (e.g. gemma-4 <turn|>).
    loadlog.stage("building tokenizer")
    from gmlx._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

    from .tokenizer import bundled_chat_template, finish_gguf_tokenizer, load_tokenizer_from_gguf

    template_override = _resolve_chat_template(chat_template)
    if template_override is None:
        template_override = bundled_chat_template(config.get("model_type"))
    # The override is threaded *into* the synthesizer so it's set on the fast
    # tokenizer before turn-end-EOS inference (multi-EOS detection must see the
    # override, not the GGUF template).
    raw_tokenizer = load_tokenizer_from_gguf(
        meta, arch, chat_template_override=template_override
    )
    finish_gguf_tokenizer(raw_tokenizer, config.get("model_type"))
    eos_ids = getattr(raw_tokenizer, "_gguf_eos_token_ids", None)
    tokenizer = TokenizerWrapper(raw_tokenizer, eos_token_ids=eos_ids)
    _detect_xtml_thinking(tokenizer, raw_tokenizer, _log)
    if config.get("model_type") == "lfm3":
        # The head masks the speech markers and the media placeholders,
        # so no text path can sample them.
        from gmlx.models.lfm3.model import suppressed_token_ids

        model.set_suppressed_tokens(
            suppressed_token_ids(raw_tokenizer.get_vocab()))

    materialize_module_arrays(model)
    wait_for_populate(pf.shards, log=_log)
    collect_after_load()

    # Resident generation re-enters mlx-lm's wired_limit() every turn, and
    # its near-budget warning prints on every entry; cap it at one.
    from gmlx.stream.wired_limit import _install_wired_limit_warn_once

    _install_wired_limit_warn_once()
    from gmlx.gen.prefill_decay import note_resident_model

    note_resident_model(model)
    return model, config, tokenizer


def _detect_xtml_thinking(tokenizer, raw_tokenizer, log) -> None:
    """Complete mlx-lm's thinking detection for XTML-channel templates.

    TokenizerWrapper infers thinking support from vocab token pairs like
    <think>/</think>. Kimi-K3 gates thinking on an XTML channel
    (<|open|>think<|sep|> ... <|close|>think<|sep|>) where "think" is
    plain text between structural tokens, so the inference misses it and
    the wrapper reports no think markers. Detect the gate in the template
    text and set the wrapper's think markers, so has_thinking is True and
    the reasoning split and thinking budget find the channel.

    Detection renders the template's own default generation prompt and
    checks it ends with the XTML think-open. Matching on rendered output rather than template source
    covers both spellings in the wild (otag('think') in GGUF-embedded
    templates, open_tag('think') in the llama.cpp jinja)."""
    if tokenizer.has_thinking:
        return
    if not getattr(raw_tokenizer, "chat_template", None):
        return
    start, end = "<|open|>think<|sep|>", "<|close|>think<|sep|>"
    try:
        rendered = raw_tokenizer.apply_chat_template(
            [{"role": "user", "content": "probe"}],
            add_generation_prompt=True, tokenize=False,
        )
    except Exception:
        return
    if not (isinstance(rendered, str) and rendered.endswith(start)):
        return
    try:
        start_ids = raw_tokenizer.encode(start, add_special_tokens=False)
        end_ids = raw_tokenizer.encode(end, add_special_tokens=False)
    except Exception:
        return
    tokenizer._think_start = start
    tokenizer._think_end = end
    tokenizer._think_start_tokens = tuple(start_ids)
    tokenizer._think_end_tokens = tuple(end_ids)
    log("[tokenizer] XTML think channel detected")


def _resolve_chat_template(chat_template: str | None) -> str | None:
    """Accept an inline Jinja string or a path to a ``.jinja``/``.txt`` file.

    Fails loudly on the two silent-garbage paths: a mistyped file path would
    otherwise be rendered as the literal "template", and a malformed template
    would surface only at generation time as a raw Jinja traceback."""
    if chat_template is None:
        return None
    if os.path.isfile(chat_template):
        with open(chat_template, "r") as f:
            chat_template = f.read()
    elif chat_template.endswith((".jinja", ".txt")) and "{" not in chat_template:
        raise ValueError(f"chat template file not found: {chat_template!r}")
    try:
        import jinja2
    except ImportError:  # validated later by apply_chat_template instead
        return chat_template
    from .template_parse import parse_chat_template

    try:
        parse_chat_template(chat_template)
    except jinja2.TemplateSyntaxError as e:
        raise ValueError(
            f"chat template is not valid Jinja (line {e.lineno}: {e.message})"
        ) from e
    return chat_template


# A multimodal HF config nests its text model under text_config. Its
# container class builds a language_model tree that the remapped GGUF names
# do not reach, and the load reads model_type and the text fields from the
# top level. Each row maps a container model_type to the model_type the
# GGUF synth gives, the defaults the mlx_lm container gives its text
# config, and the keys a text-only load leaves out. No row gives a
# vocab_size: the load takes it from the GGUF (_vocab_from_token_embd).
_TEXT_OF_CONTAINER: dict[str, tuple[str, dict, tuple[str, ...]]] = {
    # use_bidirectional_attention only changes attention over image tokens,
    # and the GGUF synth sets no key. A VLM load sets it from the projector
    # type and the text width.
    "gemma4": ("gemma4_text", {"num_attention_heads": 8,
                               "num_key_value_heads": 1},
               ("use_bidirectional_attention",)),
    "gemma4_unified": ("gemma4_text", {"num_attention_heads": 8,
                                       "num_key_value_heads": 1},
                       ("use_bidirectional_attention",)),
    "gemma3": ("gemma3_text", {"num_attention_heads": 8,
                               "num_key_value_heads": 4}, ()),
    # A mistral text config (Mistral-Small-3.1) builds llama, as in mlx_lm.
    "mistral3": ("ministral3", {"tie_word_embeddings": False}, ()),
    "qwen3_5": ("qwen3_5", {}, ()),
    "qwen3_5_moe": ("qwen3_5_moe", {}, ()),
    "qwen3_vl_moe": ("qwen3_moe", {}, ()),
    "nemochonk": ("nemochonk", {}, ()),
}


def _text_config_from_container(cfg: dict) -> dict:
    """The flat text config of an HF container config, or ``cfg`` itself.

    The text config keys come first, then the container's own
    ``vocab_size`` and ``tie_word_embeddings``, then the container
    defaults."""
    row = _TEXT_OF_CONTAINER.get(cfg.get("model_type") or "")
    text = cfg.get("text_config")
    if row is None or not isinstance(text, dict):
        return cfg
    model_type, defaults, drop = row
    if cfg["model_type"] == "mistral3" and text.get("model_type") != "ministral3":
        model_type = "llama"
    top = {k: cfg[k] for k in ("vocab_size", "tie_word_embeddings") if k in cfg}
    flat = {**defaults, **top, **text}
    for key in drop:
        flat.pop(key, None)
    flat["model_type"] = model_type
    loadlog.verbose_print(
        f"[config] hf_source {cfg['model_type']} container -> {model_type} "
        "text config")
    return flat


def _vocab_from_token_embd(config: dict, tensor_shapes: dict) -> dict:
    """``config`` with the vocab_size of the GGUF's token_embd rows, the
    value the GGUF synth gives.

    An HF config can count rows the GGUF does not have: the Gemma-3 4B to
    27B text config names none, the HF default is 262208, and llama.cpp
    writes the 262144 token rows only. A config that nests its text model
    under text_config gets the value there, and at the top level when it
    names one there."""
    embd = tensor_shapes.get("token_embd.weight")
    if embd is None or len(embd) != 2:
        return config
    rows = int(embd[1])
    text = config.get("text_config")
    targets = [config]
    if isinstance(text, dict):
        targets = [text] + ([config] if "vocab_size" in config else [])
    for target in targets:
        if target.get("vocab_size") != rows:
            loadlog.verbose_print(
                f"[config] hf_source vocab_size {target.get('vocab_size')} "
                f"-> {rows}, the token_embd rows")
            target["vocab_size"] = rows
    return config


def _load_config_from_source(hf_source: str) -> dict:
    """Load a ``config.json`` from a local dir or HF id (override path).

    A container config comes back as its flat text config, so the model
    class resolves to the same text model as a load without hf_source. An
    HF config names no gated-delta V-head order, and the GGUF it is paired
    with stores asymmetric V heads tiled, so the config says so here."""
    import json

    cfg_path = os.path.join(hf_source, "config.json")
    if not os.path.isfile(cfg_path):
        from huggingface_hub import hf_hub_download

        from gmlx.serve.hf_cache import network_fetch_allowed
        with network_fetch_allowed():
            cfg_path = hf_hub_download(hf_source, "config.json")
    with open(cfg_path, "r") as f:
        cfg = _text_config_from_container(json.load(f))
    if gguf_v_heads_tiled(cfg):
        cfg["kv_head_layout"] = "tiled"
    return cfg
