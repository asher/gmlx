"""Two-GGUF vision-language loading.

A vision-language model ships as two GGUFs: a K-quant **LLM** GGUF (a normal
text architecture) and a separate ``mmproj`` GGUF
(``general.architecture = "clip"``) holding the vision encoder + cross-modal
projector. They carry no cross-reference; the pair is associated by an explicit
``mmproj`` path, the same contract as llama.cpp ``mtmd``.

This module loads both into a single ``mlx-vlm`` ``Model`` (``vision_tower`` /
``language_model`` / projector): the LLM tensors are remapped under the
``language_model.`` prefix and K-quant-swapped as usual, while the vision
tensors are remapped onto the vision tower. Float ones stay native, and
quantized matmul weights are K-quant-swapped too. mlx-kquant owns the
GGUF side (parse / remap / config synth / build); ``mlx-vlm`` is an optional
dependency supplying the model classes + image processor.

The text-only :func:`..loader.load_model` path is untouched: VLM mode is entered
only through :func:`load_vlm_model` (CLI ``--mmproj``).
"""

from __future__ import annotations

import copy
import importlib
import math
import re
from typing import Any, ClassVar

import mlx.core as mx
from transformers import BaseVideoProcessor as _BaseVideoProcessor
from transformers.image_processing_utils import ImageProcessingMixin

from . import loadlog, rope_scaling, rope_swap
from .config_synth import synthesize_config
from .dtypes import activation_dtype
from gmlx.upstream.gdn_patches import require_tiled_gdn
from .gguf_layout import clear_joined_after
from .gguf_meta import first_nonzero_int, read_int
from .loader import (
    _active_now,
    _install_and_load,
    collect_after_load,
    float_dtype_rules,
    install_view_rebinds,
    materialize_module_arrays,
    warm_family_kernels,
    weights_source_key,
)
from .mtp_target import _vlm_spec_language_model
from gmlx.stream.table_pread import load_table_sources
from .wire import load_gguf_wire_bytes, remap_arrays
from .hadamard import hadamard_targets_for
from .preflight import preflight, widen_eval_tape
from .transforms import coalesce_split_experts


class UnsupportedVLMError(Exception):
    """A (LLM arch, mmproj projector) pair with no VLM model mapping yet."""


# Model-type resolution: (LLM arch, mmproj metadata) -> mlx-vlm model_type

def resolve_vlm_model_type(llm_arch: str, mm_meta: dict) -> str:
    """Pick the mlx-vlm model_type for an LLM GGUF + its mmproj.

    The mmproj's ``clip.*`` metadata names the projector; the LLM arch
    disambiguates families that share one (e.g. gemma vision towers)."""
    if mm_meta.get("clip.has_llava_projector"):
        return "llava"
    # Older mmproj GGUFs carry a top-level ``clip.projector_type``; newer ones
    # (Qwen3-VL / Qwen3-Omni) put it under ``clip.vision.projector_type``.
    # DeepSeek-V4.1-Flash-Vision ships its own arch rather than clip.* keys:
    # raw HF tensor names, fused wqkv and w1, and no image_pad.
    if mm_meta.get("general.architecture") == NEMOTRON_SPEECH_ARCH:
        # NVIDIA Nemotron 3.5 Transcribe: the speech encoder NeMo-Speech.cpp
        # writes beside the nemotron_h decoder
        # (gmlx.models.nemotron_h.transcribe_model).
        if llm_arch != "nemotron_h_moe":
            raise UnsupportedVLMError(
                f"speech encoder arch 'pee' on LLM arch {llm_arch!r} is not "
                "supported (only Nemotron-H text GGUFs, arch 'nemotron_h_moe')")
        return "nemotron_h_transcribe"
    if mm_meta.get("general.architecture") == "deepseek4-vision":
        if llm_arch != "deepseek41":
            raise UnsupportedVLMError(
                f"mmproj arch 'deepseek4-vision' on LLM arch {llm_arch!r} is "
                "not supported (only DeepSeek-V4.1 text GGUFs, arch "
                "'deepseek41')")
        return "deepseek_v41_vl"
    proj = (mm_meta.get("clip.projector_type")
            or _mm(mm_meta, "clip.vision.projector_type"))
    if proj == "nemotron_omni":
        # NVIDIA Nemotron-3.5-Bolt: a C-RADIO ViT and a relu^2 projector onto
        # the nemotron_h text tower (gmlx.models.nemotron_h.vlm_model).
        if llm_arch != "nemotron_h_moe":
            raise UnsupportedVLMError(
                f"mmproj projector 'nemotron_omni' on LLM arch {llm_arch!r} "
                "is not supported (only Nemotron-H text GGUFs, arch "
                "'nemotron_h_moe')")
        return "nemotron_h_omni"
    if proj == "lfm3vl":
        # Liquid AI LFM3-VL and LFM3-Omni: a tower of gated 2-D convolutions
        # and per-frame attention, and a 2x2 merge MLP onto the lfm3 text
        # tower (gmlx.models.lfm3.vlm_model). The Omni mmproj also holds
        # the audio encoder and the speech generator.
        if llm_arch != "lfm3":
            raise UnsupportedVLMError(
                f"mmproj projector 'lfm3vl' on LLM arch {llm_arch!r} is not "
                "supported (only LFM3 text GGUFs, arch 'lfm3')")
        return ("lfm3_omni" if mm_meta.get("clip.has_audio_encoder")
                else "lfm3_vl")
    if proj is None and _mm(mm_meta, "clip.audio.projector_type") == "lfm3a":
        # Liquid AI LFM3-Audio: the speech encoder and the speech
        # generator of LFM3-Omni, with no vision tower.
        if llm_arch != "lfm3":
            raise UnsupportedVLMError(
                f"mmproj projector 'lfm3a' on LLM arch {llm_arch!r} is not "
                "supported (only LFM3 text GGUFs, arch 'lfm3')")
        return "lfm3_audio"
    if proj == "minimax_m3":
        # MiniMax-M3.1-Flash: a 2-D rope CLIP ViT, a per-patch GELU MLP and
        # a 2x2 merge MLP onto the minimax-m3 text tower
        # (gmlx.models.minimax_m3_vl).
        if llm_arch != "minimax-m3":
            raise UnsupportedVLMError(
                f"mmproj projector 'minimax_m3' on LLM arch {llm_arch!r} is "
                "not supported (only MiniMax-M3 text GGUFs, arch "
                "'minimax-m3')")
        return MINIMAX_M3_VISION
    if proj == "pixtral":
        if llm_arch == "nemochonk":
            return NEMOCHONK_VISION
        # Mistral Pixtral: a plain-float Pixtral ViT (2-D RoPE, RMSNorm, SiLU MLP)
        # + a 2-layer GELU projector onto a Mistral-Nemo (llama-arch) text tower.
        return "pixtral"
    if llm_arch == "muse-spark":
        # Meta Muse Spark: the Muse Glimmer vision tower and the
        # muse-spark-audio waveform encoder, both in one mmproj, onto the
        # muse-spark text tower (gmlx.models.muse_spark.vlm_model).
        audio = _mm(mm_meta, "clip.audio.projector_type")
        if proj == "muse-glimmer" or audio == "muse-spark-audio":
            return "muse_spark"
        raise UnsupportedVLMError(
            f"mmproj projectors {proj!r} / {audio!r} on LLM arch 'muse-spark' "
            "are not supported (only 'muse-glimmer' vision and "
            "'muse-spark-audio' audio)")
    if proj in ("muse-glimmer", "muse-glimmer-1.5"):
        # Meta Muse Glimmer (1.0 and 1.5): a 50-layer window-attention ViT +
        # a 2-layer GELU adapter onto the muse-glimmer text tower. Both halves
        # are vendored (gmlx.models.muse_glimmer.vlm_model), which loads ahead
        # of the muse_glimmer package mlx-vlm ships from 0.6.15.
        return "muse_glimmer"
    if proj in ("glm5v", "glm5next"):
        # GLM-5.3-Flash ("glm5v" upstream; "glm5next", the name of the closed
        # PR 27754, in the first mmproj uploads): the GLM-OCR ViT
        # (qwen2vl-style dynamic patches, 2-D rope, per-head qk-norm,
        # clamped-swiglu FFN) + a conv-downsample projector onto the
        # glm5-next hybrid text tower. Both halves are
        # vendored (gmlx.models.glm5_next.vlm_model), which loads ahead of the
        # glm5_next package mlx-vlm ships from 0.7.3.
        return "glm5_next"
    if proj == "deepseek4v":
        # DeepSeek-V4-Flash-Vision-Exp: a native-resolution DeepSeek ViT
        # (2-D rope, RMSNorm, SwiGLU, bidirectional per image) + a 3x3
        # unfold aligner onto the deepseek4 text tower, which carries the
        # image-token router bias and the in-block attention. Both halves
        # are vendored (gmlx.models.deepseek_v4.vlm_model); mlx-vlm's
        # deepseek_v4 module is text-only, so the container registers under
        # its own model_type.
        if llm_arch != "deepseek4":
            raise UnsupportedVLMError(
                f"mmproj projector 'deepseek4v' on LLM arch {llm_arch!r} is "
                "not supported (only DeepSeek-V4 text GGUFs, arch 'deepseek4')")
        return "deepseek_v4_vl"
    if proj == "deepseek41v":
        # The llama.cpp conversion of the DeepSeek-V4.1-Flash encoder
        # (unsloth's 1017 mmproj): clip names and keys, fused attn_qkv.
        if llm_arch != "deepseek41":
            raise UnsupportedVLMError(
                f"mmproj projector 'deepseek41v' on LLM arch {llm_arch!r} is "
                "not supported (only DeepSeek-V4.1 text GGUFs, arch "
                "'deepseek41')")
        return "deepseek_v41_vl"
    if proj == "hy_v4_flash":
        # Tencent Hy4-flash: a 16 px patch ViT with a learned position grid
        # and a 2x2 merge projector onto the hy_v4_flash text tower
        # (gmlx.models.hy_v4_flash.vlm_model).
        if llm_arch != "hy_v4_flash":
            raise UnsupportedVLMError(
                f"mmproj projector 'hy_v4_flash' on LLM arch {llm_arch!r} is "
                "not supported (only Hy4-flash text GGUFs, arch "
                "'hy_v4_flash')")
        return HY4FLASH_VISION
    if proj == "hy_v4_vl":
        # Tencent Hy4: the Hy4-flash vision tower and projector onto the
        # hy_v4 text tower (gmlx.models.hy_v4.vlm_model).
        if llm_arch != "hy_v4":
            raise UnsupportedVLMError(
                f"mmproj projector 'hy_v4_vl' on LLM arch {llm_arch!r} is "
                "not supported (only Hy4 text GGUFs, arch 'hy_v4')")
        return HY4_VISION
    if proj == "inkling2v":
        # Inkling 2: a 20 px patch ViT with a class token and 2D rope, a 2x2
        # merge and a GELU MLP onto the inkling2 text model
        # (gmlx.models.inkling2.vlm_model). Both GGUF layouts take it.
        if llm_arch not in ("inkling2", "inkling2_loop"):
            raise UnsupportedVLMError(
                f"mmproj projector 'inkling2v' on LLM arch {llm_arch!r} is "
                "not supported (only Inkling 2 text GGUFs, arch 'inkling2' "
                "or 'inkling2_loop')")
        return INKLING2_VISION
    if proj in ("minicpmv4_6", "minicpmv4_7"):
        # OpenBMB MiniCPM-V 4.6 / 4.7: a SigLIP ViT with a window-attention
        # merger and a 2x2 downsample MLP onto the qwen3.5 dense or MoE text
        # tower (gmlx.models.minicpmv.vlm_model). 4.7 adds canvas positions.
        if llm_arch not in ("qwen35", "qwen35moe"):
            raise UnsupportedVLMError(
                f"mmproj projector {proj!r} on LLM arch {llm_arch!r} is not "
                "supported (only qwen3.5 text GGUFs, arch 'qwen35' or "
                "'qwen35moe')")
        return proj
    if proj == "kimik25":
        # Moonshot Kimi-K2.5/K2.7: a MoonViT tower (SigLIP-so400m shape, 2-D
        # RoPE + a learned position grid that interpolates to the image) and
        # a patch-merge GELU projector onto the deepseek2-arch text tower.
        # GLM-5.2-V has the same encoder and projector on a different text
        # arch. mlx-vlm has no class for it, so name it rather than load it
        # incorrectly as Kimi.
        if llm_arch != "deepseek2":
            raise UnsupportedVLMError(
                f"mmproj projector 'kimik25' on LLM arch {llm_arch!r} is not "
                "supported (only Moonshot Kimi-K2.5/K2.7, which converts to "
                "'deepseek2'; GLM-5.2-V shares this vision encoder but needs "
                "its own model class)")
        return "kimi_k25"
    if proj == "qwen2vl_merger":
        # Resolvable in principle (mlx-vlm has qwen2_vl), but none of the
        # vision remap / config synth / processor synth paths exist for the
        # Qwen2-VL ViT yet. Fail here, naming the family, rather than three
        # stages later with a remap error that reads like a loader bug.
        raise UnsupportedVLMError(
            "Qwen2-VL / Qwen2.5-VL mmprojs (projector 'qwen2vl_merger') are "
            "not supported yet")
    if proj == "qwen3vl_merger":
        # Qwen3-Omni (llama.cpp arch tag qwen3vlmoe) - a qwen3_moe thinker text
        # tower with both a Qwen3-VL vision encoder and a qwen3a Conformer audio
        # encoder (the mmproj sets clip.has_audio_encoder). The text/vision/audio
        # all nest under thinker.* in mlx-vlm's qwen3_omni_moe Model.
        if llm_arch == "qwen3vlmoe":
            return "qwen3_omni_moe"
        # Qwen3.6 (llama.cpp arch tags qwen35 / qwen35moe) - hybrid delta-net +
        # attention text model with a Qwen3-VL vision tower. The LLM arch picks
        # dense vs MoE; both share one vision encoder (deepstack disabled).
        if llm_arch == "qwen35moe":
            return "qwen3_5_moe"
        # Qwen3.8-Flash-Next (llama.cpp arch tag qwen4exp) - the qwen4exp
        # hybrid text model with the same Qwen3-VL vision tower; both text
        # and wrapper classes are vendored (gmlx.models.qwen4_exp.vlm_model).
        if llm_arch == "qwen4exp":
            return "qwen4_exp"
        # Qwen3-VL (llama.cpp arch tag qwen3vl): the Qwen3 dense text tower
        # with the Qwen3-VL vision tower and its deepstack mergers, whose
        # features join the first decoder layers.
        if llm_arch == "qwen3vl":
            return "qwen3_vl"
        # SenseNova Loop: the looped qwen3.5 text model with the Qwen3.5
        # vision tower (gmlx.models.sensenova_loop.vlm_model).
        if llm_arch == "sensenova_loop":
            return "sensenova_loop"
        return "qwen3_5"
    if llm_arch == "gemma4":
        # gemma-4 ships two omni families: the E-series (E2B/E4B) with CLIP +
        # Conformer encoders (projector ``gemma4v``/``gemma4a``), and the 12B
        # "unified" model that drops both encoders for a lightweight embedder
        # (projector ``gemma4uv``/``gemma4ua``, ``block_count`` 0). The vision
        # projector type disambiguates.
        if _mm(mm_meta, "clip.vision.projector_type") == "gemma4uv":
            return "gemma4_unified"
        return "gemma4"
    raise UnsupportedVLMError(
        f"no VLM model mapping for LLM arch {llm_arch!r} + mmproj projector "
        f"{proj!r} (has_llava_projector={mm_meta.get('clip.has_llava_projector')})")


def check_mmproj_width(llm_meta: dict, llm_arch: str, mm_meta: dict) -> None:
    """Refuse an mmproj whose projection width is not the text model's
    hidden size: it belongs to another model, and its image features
    could never replace the placeholder embeddings.

    Only llama.cpp's mmproj converter (``general.type == "mmproj"``)
    writes the text width as ``projection_dim``; the older LLaVA
    converter writes CLIP's own width there. A file without the key
    (``deepseek4-vision``) is not checked.

    A Nemotron speech encoder (``pee``) checks its projection width, and
    the NeMo checkpoint id when both files carry one."""
    if mm_meta.get("general.architecture") == NEMOTRON_SPEECH_ARCH:
        want = llm_meta.get("nemo_speech.checkpoint_id")
        have = mm_meta.get("nemo_speech.checkpoint_id")
        if want and have and want != have:
            raise UnsupportedVLMError(
                f"the speech encoder is from NeMo checkpoint {have}, but the "
                f"text model is from {want}: this encoder belongs to a "
                "different model")
        width = llm_meta.get(f"{llm_arch}.embedding_length")
        proj = mm_meta.get("pee.fusion.proj_dim")
        if width is not None and proj is not None and int(proj) != int(width):
            raise UnsupportedVLMError(
                f"the speech encoder outputs width {int(proj)}, but the text "
                f"model is {int(width)} wide: this encoder belongs to a "
                "different model")
        return
    if mm_meta.get("general.type") != "mmproj":
        return
    width = llm_meta.get(f"{llm_arch}.embedding_length")
    if width is None:
        return
    for tower in ("vision", "audio"):
        proj = _mm(mm_meta, f"clip.{tower}.projection_dim")
        if proj is not None and int(proj) != int(width):
            raise UnsupportedVLMError(
                f"the mmproj {tower} projector outputs width {int(proj)}, but "
                f"the text model is {int(width)} wide: this mmproj belongs to "
                "a different model")


# Vision / projector remap  (mmproj clip names -> mlx-vlm module paths)

# LLaVA-1.5: a plain-float CLIP ViT-L/14-336 vision tower + a 2-layer MLP
# projector, mapped onto mlx_vlm.models.llava (VisionModel = ClipVisionModel,
# multi_modal_projector = LlavaMultiModalProjector).
# All vision towers share the same block-name shape; one compiled regex.
_VISION_BLK_RE = re.compile(r"^v\.blk\.(\d+)\.(.+)$")
_LLAVA_BLK_SUBMAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "ln1": "layer_norm1",
    "ln2": "layer_norm2",
    # The clip export stores the FFN projections under inverted names: the
    # tensor named ``ffn_down`` is CLIP's ``fc1`` (hidden->intermediate up
    # projection) and ``ffn_up`` is ``fc2`` (intermediate->hidden). llama.cpp's
    # own loader swaps them back when ``ff_down_w->ne[0] == n_embd`` (clip.cpp).
    "ffn_down": "mlp.fc1",
    "ffn_up": "mlp.fc2",
}
_VM = "vision_tower.vision_model"
_LLAVA_TOP_MAP = {
    "v.patch_embd.weight": f"{_VM}.embeddings.patch_embedding.weight",
    "v.class_embd": f"{_VM}.embeddings.class_embedding",
    "v.position_embd.weight": f"{_VM}.embeddings.position_embedding.weight",
    "v.pre_ln.weight": f"{_VM}.pre_layrnorm.weight",   # mlx-vlm's spelling
    "v.pre_ln.bias": f"{_VM}.pre_layrnorm.bias",
    "v.post_ln.weight": f"{_VM}.post_layernorm.weight",
    "v.post_ln.bias": f"{_VM}.post_layernorm.bias",
    "mm.0.weight": "multi_modal_projector.linear_1.weight",
    "mm.0.bias": "multi_modal_projector.linear_1.bias",
    "mm.2.weight": "multi_modal_projector.linear_2.weight",
    "mm.2.bias": "multi_modal_projector.linear_2.bias",
}


def _llava_vision_name(name: str) -> str | None:
    """Map one mmproj clip tensor name to its mlx-vlm llava path, or None to
    skip (e.g. audio or unrecognized aux tensors)."""
    hit = _LLAVA_TOP_MAP.get(name)
    if hit is not None:
        return hit
    m = _VISION_BLK_RE.match(name)
    if m is None:
        return None
    bid, rest = m.group(1), m.group(2)
    tail = ""
    for suf in (".weight", ".bias"):
        if rest.endswith(suf):
            rest, tail = rest[: -len(suf)], suf
            break
    tgt = _LLAVA_BLK_SUBMAP.get(rest)
    if tgt is None:
        return None
    return f"{_VM}.encoder.layers.{bid}.{tgt}{tail}"


# Pixtral vision tower onto mlx_vlm.models.pixtral (VisionModel wraps a
# PixtralVisionModel under .vision_model). A plain ViT: a patch conv, one
# pre-encoder RMSNorm, N blocks (full-attn with 2-D RoPE, two RMSNorms, a
# SiLU-gated MLP), then a 2-layer GELU projector (multi_modal_projector). All
# leaf weights sit directly on their module (no ClippableLinear nesting). The
# text LLM rides under language_model.* via the usual llama remap.
# Note (upstream defect): community Pixtral mmproj GGUFs ship mangled vision
# attn_q/attn_k weights - a RoPE-permutation mismatch in llama.cpp's mmproj
# conversion (Pixtral ViT is 2-D RoPE). Only q/k are affected (attn_v/out, FFN,
# norms, patch conv, projector are faithful); it has no clean loader-side inverse
# and llama.cpp's own mtmd shows the same degradation. The remap below is correct
# - GGUF *vision* quality is just capped until a re-converted mmproj appears.
# See docs/vlm.md, the known GGUF defects section.
_PIXTRAL_BLK_SUBMAP = {
    "attn_q": "attention.q_proj",
    "attn_k": "attention.k_proj",
    "attn_v": "attention.v_proj",
    "attn_out": "attention.o_proj",
    "ln1": "attention_norm",      # pre-attention RMSNorm
    "ffn_gate": "feed_forward.gate_proj",
    "ffn_up": "feed_forward.up_proj",
    "ffn_down": "feed_forward.down_proj",
    "ln2": "ffn_norm",            # pre-FFN RMSNorm
}
_PVM = "vision_tower.vision_model"
_PIXTRAL_TOP_MAP = {
    "v.pre_ln.weight": f"{_PVM}.ln_pre.weight",
    "mm.1.weight": "multi_modal_projector.linear_1.weight",
    "mm.1.bias": "multi_modal_projector.linear_1.bias",
    "mm.2.weight": "multi_modal_projector.linear_2.weight",
    "mm.2.bias": "multi_modal_projector.linear_2.bias",
}


def _pixtral_vision_name(name: str):
    """Map an mmproj clip tensor to its mlx-vlm pixtral path.

    Returns ``(target_name, is_patch_conv)`` or ``None`` to skip. The only skipped
    tensor is ``v.token_embd.img_break`` - Pixtral's learned ``[IMG_BREAK]`` row
    separator, which mlx-vlm folds into the text embedding (the processor inserts
    the literal token), so it carries no vision-tower weight.
    """
    hit = _PIXTRAL_TOP_MAP.get(name)
    if hit is not None:
        return hit, False
    if name == "v.patch_embd.weight":
        return f"{_PVM}.patch_conv.weight", True
    m = _VISION_BLK_RE.match(name)
    if m is None:
        return None
    bid, rest = m.group(1), m.group(2)
    sub, _, leaf = rest.rpartition(".")  # leaf = weight (pixtral vision is bias-free)
    tgt = _PIXTRAL_BLK_SUBMAP.get(sub)
    if tgt is None:
        return None
    return f"{_PVM}.transformer.layers.{bid}.{tgt}.{leaf}", False


NEMOCHONK_VISION = "nemochonk_vl"
_NEMOCHONK_VISION_TOP_MAP = {
    "v.pre_ln.weight": f"{_PVM}.ln_pre.weight",
    "mm.input_norm.weight": "multi_modal_projector.norm.weight",
    "mm.patch_merger.weight": "multi_modal_projector.patch_merger.merging_layer.weight",
    "mm.1.weight": "multi_modal_projector.linear_1.weight",
    "mm.1.bias": "multi_modal_projector.linear_1.bias",
    "mm.2.weight": "multi_modal_projector.linear_2.weight",
    "mm.2.bias": "multi_modal_projector.linear_2.bias",
    "v.token_embd.img_break": "img_break",
}


def _remap_nemochonk_vision(arrays: dict[str, mx.array], out: dict[str, mx.array]) -> None:
    """Remap a NemoChonk Pixtral mmproj onto gmlx.models.nemochonk.vlm_model."""
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if name == "v.patch_embd.weight":
            out[f"{_PVM}.patch_conv.weight"] = mx.transpose(arr, (0, 2, 3, 1))
            continue
        hit = _NEMOCHONK_VISION_TOP_MAP.get(name)
        if hit is not None:
            out[hit] = arr
            continue
        m = _VISION_BLK_RE.match(name)
        if m is not None:
            bid, rest = m.group(1), m.group(2)
            sub, _, leaf = rest.rpartition(".")
            tgt = _PIXTRAL_BLK_SUBMAP.get(sub)
            if tgt is not None:
                out[f"{_PVM}.transformer.layers.{bid}.{tgt}.{leaf}"] = arr
                continue
        raise UnsupportedVLMError(
            f"nemochonk_vl mmproj: tensor {name!r} has no place in the "
            "vision tower or projector")


# Muse Glimmer: a LayerNorm/GELU ViT with 2-D RoPE and window attention, onto
# the vendored gmlx.models.muse_glimmer.vlm_model tower. Every block tensor carries a
# bias. Q/K stay un-permuted - the converter already emits the interleaved
# layout llama.cpp's rope mode 0 (and this port's rope) consumes, the same
# decision the text tower records in remap.ARCH_ALIAS.
_MUSE_GLIMMER_BLK_SUBMAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "ln1": "layer_norm1",
    "ln2": "layer_norm2",
    "ffn_up": "mlp.fc1",       # hidden -> intermediate
    "ffn_down": "mlp.fc2",     # intermediate -> hidden
}
_MUSE_GLIMMER_TOP_MAP = {
    "v.position_embd.weight": "vision_tower.position_embedding",
    "v.pre_ln.weight": "vision_tower.pre_layernorm.weight",
    "v.pre_ln.bias": "vision_tower.pre_layernorm.bias",
    "v.post_ln.weight": "vision_tower.post_layernorm.weight",
    "v.post_ln.bias": "vision_tower.post_layernorm.bias",
    "mm.0.weight": "vision_adapter.fc1.weight",
    "mm.1.weight": "vision_adapter.fc2.weight",
    # mm.2 is the LLM-side projection into the text residual width; the HF
    # checkpoint keeps it outside the adapter, and so does this tree.
    "mm.2.weight": "vision_projection.weight",
}


def _muse_glimmer_vision_name(name: str):
    """Map an mmproj clip tensor to its vendored muse_glimmer path.

    Returns ``(target_name, is_patch_conv)`` or ``None`` to skip."""
    hit = _MUSE_GLIMMER_TOP_MAP.get(name)
    if hit is not None:
        return hit, False
    if name == "v.patch_embd.weight":
        return "vision_tower.patch_embed.weight", True
    if name == "v.patch_embd.weight.1":
        return "vision_tower.patch_embed_1.weight", True
    m = _VISION_BLK_RE.match(name)
    if m is None:
        return None
    bid, rest = m.group(1), m.group(2)
    sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
    tgt = _MUSE_GLIMMER_BLK_SUBMAP.get(sub)
    if tgt is None:
        return None
    return f"vision_tower.layers.{bid}.{tgt}.{leaf}", False


# Muse Spark audio: the waveform encoder onto
# gmlx.models.muse_spark.audio.AudioModel, by clip.cpp's loader for
# PROJECTOR_TYPE_MUSE_SPARK_AUDIO. The stage patch embedders are
# a.patch.<stage>. The conv blocks count across stages as a.conv1d.<block>
# and a.blk.<block>.
_MUSE_SPARK_AUDIO_SUB = {
    ("patch", ""): "patches.{i}.proj",
    ("patch", "norm"): "patches.{i}.norm",
    ("conv1d", ""): "blocks.{i}.conv",
    ("conv1d", "norm"): "blocks.{i}.conv_norm",
    ("blk", "ffn_up"): "blocks.{i}.mlp.fc1",
    ("blk", "ffn_down"): "blocks.{i}.mlp.fc2",
}
_MUSE_SPARK_AUDIO_TOP = {
    "a.pre_ln.weight": "audio_tower.norm.weight",
    "mm.a.fc.weight": "audio_tower.proj.weight",
    "mm.a.fc.bias": "audio_tower.proj.bias",
    "a.post_ln.weight": "audio_tower.post_norm.weight",
}


def _muse_spark_audio_name(name: str) -> str | None:
    """Map an mmproj ``a.*`` / ``mm.a.*`` tensor to its muse_spark audio
    path, or None to skip."""
    hit = _MUSE_SPARK_AUDIO_TOP.get(name)
    if hit is not None:
        return hit
    parts = name.split(".")
    if parts[0] != "a" or len(parts) not in (4, 5) or not parts[2].isdigit():
        return None
    sub = parts[3] if len(parts) == 5 else ""
    tgt = _MUSE_SPARK_AUDIO_SUB.get((parts[1], sub))
    if tgt is None:
        return None
    return f"audio_tower.{tgt.format(i=parts[2])}.{parts[-1]}"


# Kimi-K2.5/K2.7 MoonViT tower onto mlx_vlm.models.kimi_k25. A SigLIP-so400m
# shaped ViT (fused qkv, LayerNorms, GELU MLP) with 2-D RoPE over a learned
# position grid, then a patch-merge projector: pre_norm + Linear/GELU/Linear.
_KIMI_K25_BLK_SUBMAP = {
    "attn_qkv": "attn.wqkv",
    "attn_out": "attn.wo",
    "ln1": "norm0",            # pre-attention
    "ln2": "norm1",            # pre-MLP
    "ffn_up": "mlp.fc0",       # hidden -> intermediate
    "ffn_down": "mlp.fc1",     # intermediate -> hidden
}
_KIMI_K25_TOP_MAP = {
    "v.patch_embd.bias": "vision_tower.patch_embed.proj.bias",
    # The learned grid arrives as [H, W, dim], the Learnable2DInterpPosEmb
    # layout.
    "v.position_embd.weight": "vision_tower.patch_embed.pos_emb.weight",
    "v.post_ln.weight": "vision_tower.final_layernorm.weight",
    "v.post_ln.bias": "vision_tower.final_layernorm.bias",
    "mm.input_norm.weight": "mm_projector.pre_norm.weight",
    "mm.input_norm.bias": "mm_projector.pre_norm.bias",
    "mm.1.weight": "mm_projector.proj.0.weight",
    "mm.1.bias": "mm_projector.proj.0.bias",
    "mm.2.weight": "mm_projector.proj.2.weight",   # proj.1 is the GELU
    "mm.2.bias": "mm_projector.proj.2.bias",
}


def _kimi_k25_vision_name(name: str):
    """Map an mmproj clip tensor to its mlx-vlm kimi_k25 path.

    Returns ``(target_name, transform)`` or ``None`` to skip. ``transform`` is
    ``"patchconv"``, ``"qkv"`` (see :func:`_kimi_k25_qkv_split_to_interleaved`)
    or ``None``."""
    hit = _KIMI_K25_TOP_MAP.get(name)
    if hit is not None:
        return hit, None
    if name == "v.patch_embd.weight":
        return "vision_tower.patch_embed.proj.weight", "patchconv"
    m = _VISION_BLK_RE.match(name)
    if m is None:
        return None
    bid, rest = m.group(1), m.group(2)
    sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
    tgt = _KIMI_K25_BLK_SUBMAP.get(sub)
    if tgt is None:
        return None
    xf = "qkv" if sub == "attn_qkv" else None
    return f"vision_tower.blocks.{bid}.{tgt}.{leaf}", xf


def _kimi_k25_qkv_split_to_interleaved(arr: mx.array, n_head: int) -> mx.array:
    """Undo the converter's interleaved -> split 2-D RoPE permutation on Q/K.

    MoonViT rotates each head's dims in interleaved pairs, which alternate the
    x and y axes: ``(freq i, axis, pair)``. llama.cpp's ``build_rope_2d``
    instead needs all x dims in the first half and all y dims in the second
    half, thus ``conversion/kimivl.py`` permutes Q/K to ``(axis, freq i,
    pair)`` at conversion time. mlx-vlm implements the native interleaved
    form, thus this function removes the permutation again. If it stays, each
    patch gets the position of a different patch, and the tower gives
    plausible but wrong features. This function does not change V, and the
    converter does not change V.
    """
    qkv = arr.shape[0] // 3
    tail = arr.shape[1:]

    def _swap(w):
        head_dim = qkv // n_head
        w = w.reshape(n_head, 2, head_dim // 4, 2, *tail)
        return mx.swapaxes(w, 1, 2).reshape(qkv, *tail)

    return mx.concatenate(
        [_swap(arr[:qkv]), _swap(arr[qkv:2 * qkv]), arr[2 * qkv:]], axis=0)


# gemma-4 (E2B/E4B-it) omni vision tower onto mlx_vlm.models.gemma4. The vision
# attn/MLP linears nest under a ClippableLinear (``...q_proj.linear.weight``);
# use_clipped_linears is False, so the GGUF's per-tensor input/output min/max
# clip scalars (and the whole audio tower) are dropped. The text LLM rides under
# language_model.* via the usual remap; only the vision side lives here.
_GEMMA4V_PROJ_SUBMAP = {        # linears - real weight nests under .linear
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_GEMMA4V_NORM_SUBMAP = {        # norms - weight sits directly on the module
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ln1": "input_layernorm",
    "attn_post_norm": "post_attention_layernorm",
    "ln2": "pre_feedforward_layernorm",
    "ffn_post_norm": "post_feedforward_layernorm",
}
_GEMMA4V_ENC = "vision_tower.encoder.layers"
_GEMMA4V_TOP_MAP = {
    "mm.input_projection.weight": "embed_vision.embedding_projection.weight",
    "v.position_embd.weight": "vision_tower.patch_embedder.position_embedding_table",
    # Post-pooler standardization (gemma-4-31B's larger SigLIP encoder ships it;
    # E4B does not - llama.cpp gates it on the tensors' presence, as does mlx-vlm
    # via VisionConfig.standardize). Applied as (hidden - std_bias) * std_scale
    # after the pooler, before the multimodal embedder's pre-projection RMS norm.
    "v.std_scale": "vision_tower.std_scale",
    "v.std_bias": "vision_tower.std_bias",
}
_GEMMA4V_CLIP_SCALARS = ("input_max", "input_min", "output_max", "output_min")


def _is_audio_tensor(name: str) -> bool:
    return (name.startswith("a.") or name.startswith("mm.a.")
            or name.startswith("af.") or ".audio" in name)


def _gemma4_vision_name(name: str):
    """Map an mmproj clip tensor to its mlx-vlm gemma4 path.

    Returns ``(target_name, is_patch_conv)`` or ``None`` to skip (clip scalars,
    audio, unrecognized aux). ``is_patch_conv`` flags the conv->linear reshape.
    """
    hit = _GEMMA4V_TOP_MAP.get(name)
    if hit is not None:
        return hit, False
    if name == "v.patch_embd.weight":
        return "vision_tower.patch_embedder.input_proj.weight", True
    m = _VISION_BLK_RE.match(name)
    if m is None:
        return None
    bid, rest = m.group(1), m.group(2)
    sub, _, leaf = rest.rpartition(".")
    if leaf in _GEMMA4V_CLIP_SCALARS:
        return None  # activation-range aux; use_clipped_linears=False drops it
    if leaf != "weight":
        return None
    if sub in _GEMMA4V_PROJ_SUBMAP:
        return f"{_GEMMA4V_ENC}.{bid}.{_GEMMA4V_PROJ_SUBMAP[sub]}.linear.weight", False
    if sub in _GEMMA4V_NORM_SUBMAP:
        return f"{_GEMMA4V_ENC}.{bid}.{_GEMMA4V_NORM_SUBMAP[sub]}.weight", False
    return None


def _patch_conv_to_linear(arr: mx.array) -> mx.array:
    """GGUF patch conv ``[out, C, kH, kW]`` -> Linear ``[out, kH*kW*C]``.

    mlx-vlm gemma4 ``_patchify`` flattens each patch as ``[kH, kW, C]`` (C
    innermost), so transpose ``(0, 2, 3, 1)`` then flatten matches its
    ``input_proj`` column order, making the Linear equal to llama.cpp's conv2d.
    """
    arr = mx.transpose(arr, (0, 2, 3, 1))  # [out, kH, kW, C]
    return arr.reshape(arr.shape[0], -1)


def _patchdim_chw_to_hwc(arr: mx.array, channels: int = 3) -> mx.array:
    """Reorder a flattened patch-vector axis from ``[C, h, w]`` to ``[h, w, C]``.

    The encoder-free patch embedder is a plain Linear over a flattened patch
    vector, but the GGUF stores ``patch_embd`` (and the pre-dense norm) with the
    channel axis outermost - PyTorch conv-kernel order ``[C, h, w]`` (w innermost),
    the same slot every other clip model's conv ``v.patch_embd`` uses - already
    flattened to a single trailing axis. mlx-vlm's image processor emits patches
    as ``[h, w, C]`` (C innermost). The Linear matmul and the pre-dense LayerNorm's
    per-element affine both require column order to match the pixel order, so
    reorder the trailing patch axis here. Works on 1-D (norm) and 2-D (dense
    ``[out, patch_dim]``) arrays alike.
    """
    patch_dim = arr.shape[-1]
    side = round((patch_dim // channels) ** 0.5)
    if channels * side * side != patch_dim:
        raise ValueError(
            f"patch_dim {patch_dim} is not channels*side^2 "
            f"(channels={channels}, side={side})")
    lead = arr.shape[:-1]
    arr = arr.reshape(*lead, channels, side, side)  # [..., C, h, w]
    arr = mx.moveaxis(arr, -3, -1)                   # [..., h, w, C]
    return arr.reshape(*lead, patch_dim)


# gemma-4 omni audio tower (Conformer / Universal Speech Model) onto
# mlx_vlm.models.gemma4. It mirrors the vision side: the attention / FFN /
# light-conv projections are ClippableLinear (real weight nests under ``.linear``,
# with per-tensor input/output min/max clip scalars sitting on the module), while
# norms, the relative-position projection, the depthwise conv, and per_dim_scale
# carry their array directly. Tensor names + the conv-module norm swap are an arch
# convention ported from llama.cpp (``tools/mtmd/clip.cpp`` +
# ``tools/mtmd/models/gemma4a.cpp``), not GGUF metadata. Audio uses
# use_clipped_linears=True (the clip scalars are real bounds the real model
# applies), vs vision's False.
# Both audio towers share this block-name shape; one compiled regex.
_AUDIO_BLK_RE = re.compile(r"^a\.blk\.(\d+)\.(.+)$")
_GEMMA4A_CONV_RE = re.compile(r"^a\.conv1d\.(\d+)\.(.+)$")
_GEMMA4A_ENC = "audio_tower.layers"

# ClippableLinear modules: weight nests under ``.linear``; the four clip scalars
# sit on the module itself.
_GEMMA4A_CLIP_LINEAR = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.post",
    "conv_pw1": "lconv1d.linear_start",
    "conv_pw2": "lconv1d.linear_end",
    "ffn_up": "feed_forward1.ffw_layer_1",
    "ffn_down": "feed_forward1.ffw_layer_2",
    "ffn_up_1": "feed_forward2.ffw_layer_1",
    "ffn_down_1": "feed_forward2.ffw_layer_2",
}
# Norm modules (weight sits directly on the module). conv_norm / norm_conv are
# SWAPPED in the GGUF relative to their graph role (upstream tensor_mapping.py):
# the tensor literally named ``conv_norm`` is the light-conv PRE norm, and
# ``norm_conv`` is the post-depthwise mid norm. clip.cpp loads them reversed and
# the graph (models/gemma4a.cpp: build_norm(residual, norm_conv_w) before the
# pointwise conv, conv_norm_w after the depthwise) confirms the positions.
_GEMMA4A_NORM = {
    "ffn_norm": "feed_forward1.pre_layer_norm",
    "ffn_post_norm": "feed_forward1.post_layer_norm",
    "ffn_norm_1": "feed_forward2.pre_layer_norm",
    "ffn_post_norm_1": "feed_forward2.post_layer_norm",
    "attn_pre_norm": "norm_pre_attn",
    "attn_post_norm": "norm_post_attn",
    "conv_norm": "lconv1d.pre_layer_norm",
    "norm_conv": "lconv1d.conv_norm",
    "ln2": "norm_out",
}
_GEMMA4A_TOP_MAP = {
    "a.input_projection.weight":
        "audio_tower.subsample_conv_projection.input_proj_linear.weight",
    "a.pre_encode.out.weight": "audio_tower.output_proj.weight",
    "a.pre_encode.out.bias": "audio_tower.output_proj.bias",
    "mm.a.input_projection.weight": "embed_audio.embedding_projection.weight",
}


def _gemma4_audio_name(name: str):
    """Map an mmproj ``a.*`` / ``mm.a.*`` tensor to its mlx-vlm gemma4 audio path.

    Returns ``(target_name, transform)`` or ``None`` to skip. ``transform`` is one
    of ``None`` / ``"conv2d"`` (SSCP conv [out,in,kH,kW]->[out,kH,kW,in]) /
    ``"conv_dw"`` (depthwise conv [C,K]->[C,K,1]) / ``"scalar"`` (0-d clip bound) /
    ``"softplus_inv"`` (the raw value under a stored softplus).
    """
    hit = _GEMMA4A_TOP_MAP.get(name)
    if hit is not None:
        return hit, None

    m = _GEMMA4A_CONV_RE.match(name)
    if m is not None:
        cid, rest = m.group(1), m.group(2)
        base = f"audio_tower.subsample_conv_projection.layer{cid}"
        if rest == "weight":
            return f"{base}.conv.weight", "conv2d"
        if rest == "norm.weight":
            return f"{base}.norm.weight", None
        return None  # SSCP conv bias: mlx-vlm Conv2d is bias-free

    m = _AUDIO_BLK_RE.match(name)
    if m is None:
        return None
    bid, rest = m.group(1), m.group(2)
    sub, _, leaf = rest.rpartition(".")
    pre = f"{_GEMMA4A_ENC}.{bid}"

    if sub in _GEMMA4A_CLIP_LINEAR:
        base = f"{pre}.{_GEMMA4A_CLIP_LINEAR[sub]}"
        if leaf == "weight":
            return f"{base}.linear.weight", None
        if leaf in _GEMMA4V_CLIP_SCALARS:
            return f"{base}.{leaf}", "scalar"
        return None
    if sub in _GEMMA4A_NORM:
        if leaf == "weight":
            return f"{pre}.{_GEMMA4A_NORM[sub]}.weight", None
        return None
    if leaf != "weight":
        return None
    if sub == "per_dim_scale":
        # A bare array attr (no .weight). The converter stores softplus of it.
        return f"{pre}.self_attn.per_dim_scale", "softplus_inv"
    if sub == "attn_k_rel":
        return f"{pre}.self_attn.relative_k_proj.weight", None  # plain nn.Linear
    if sub == "conv_dw":
        return f"{pre}.lconv1d.depthwise_conv1d.weight", "conv_dw"
    return None


def _apply_audio_transform(arr: mx.array, transform) -> mx.array:
    if transform is None:
        return arr
    if transform == "conv2d":  # [out, in, kH, kW] -> [out, kH, kW, in]
        return mx.transpose(arr, (0, 2, 3, 1))
    if transform == "conv_dw":  # [C, K] -> [C, K, 1]  (mlx Conv1d depthwise weight)
        return arr.reshape(arr.shape[0], arr.shape[1], 1)
    if transform == "scalar":  # (1,) clip bound -> 0-d, matching mx.array(+/-inf)
        return arr.reshape(())
    if transform == "softplus_inv":  # the tower applies softplus itself
        y = arr.astype(mx.float32)
        return y + mx.log(-mx.expm1(-y))
    raise ValueError(f"unknown audio transform {transform!r}")


# gemma-4 unified (12B) - encoder-FREE omni, onto mlx_vlm.models.gemma4_unified.
# Vision replaces the CLIP tower with a lightweight embedder (patchify -> LayerNorm
# -> a single Linear -> LayerNorm -> add a 2-D position table -> LayerNorm); there are
# no transformer blocks (``clip.vision.block_count`` 0). Audio drops the Conformer
# tower entirely: the raw waveform is chunked and a single Linear projects it into
# text space. So the whole mmproj is 11 tensors with no per-block structure and no
# clip scalars. The three patch norms map by forward order: ``patch_norm.1`` is the
# pre-dense norm (its dim is 3*model_patch^2, the patch vector), ``patch_norm.2`` the
# post-dense norm, ``patch_norm.3`` the post-position-add norm.
_GEMMA4U_TOP_MAP = {
    "v.patch_norm.1.weight": "vision_embedder.patch_ln1.weight",
    "v.patch_norm.1.bias": "vision_embedder.patch_ln1.bias",
    "v.patch_embd.weight": "vision_embedder.patch_dense.weight",
    "v.patch_embd.bias": "vision_embedder.patch_dense.bias",
    "v.patch_norm.2.weight": "vision_embedder.patch_ln2.weight",
    "v.patch_norm.2.bias": "vision_embedder.patch_ln2.bias",
    "v.patch_norm.3.weight": "vision_embedder.pos_norm.weight",
    "v.patch_norm.3.bias": "vision_embedder.pos_norm.bias",
    "v.position_embd.weight": "vision_embedder.pos_embedding",  # transform "posemb"
    "mm.input_projection.weight": "embed_vision.embedding_projection.weight",
    "mm.a.input_projection.weight": "embed_audio.embedding_projection.weight",
}


# Patch-vector tensors the GGUF stores in conv ``[C, h, w]`` order (channel
# outermost) but mlx-vlm consumes in image-processor ``[h, w, C]`` order: the
# Linear weight's columns and the pre-dense norm's per-element affine both index
# the patch vector, so both need the same reorder. patch_norm.2/3 and patch_embd
# .bias live in the output (mm_embed) space, so they pass through untouched.
_GEMMA4U_PATCHDIM = {
    "v.patch_embd.weight",
    "v.patch_norm.1.weight",
    "v.patch_norm.1.bias",
}


def _gemma4_unified_name(name: str):
    """Map a gemma-4 unified mmproj tensor to its mlx-vlm path.

    Returns ``(target, transform)`` or ``None`` to skip. ``transform`` is
    ``"posemb"`` for the 2-D position table - GGUF stores it ``[2, P, D]`` and
    mlx-vlm's ``pos_embedding`` is ``[P, 2, D]`` (indexed ``[positions, axis]``),
    so swap the first two axes - ``"patchchw"`` for the patch-vector tensors that
    need a ``[C, h, w] -> [h, w, C]`` reorder, or ``None`` (passthrough).
    """
    hit = _GEMMA4U_TOP_MAP.get(name)
    if hit is None:
        return None
    if name == "v.position_embd.weight":
        return hit, "posemb"
    if name in _GEMMA4U_PATCHDIM:
        return hit, "patchchw"
    return hit, None


# Qwen3.6 (qwen3_5 / qwen3_5_moe) vision tower onto mlx_vlm.models.qwen3_vl's
# Qwen3VLVisionModel (shared by dense + MoE; deepstack disabled per qwen3.5). A
# plain ViT: a dual temporal patch conv, learned interpolated position
# embeddings, N blocks (fused QKV, two LayerNorms, GELU MLP), then a PatchMerger
# (pre-norm + 2-layer MLP) that also carries the multimodal projection - so
# unlike gemma-4 there is no separate embed_vision; every param lives under
# vision_tower.*. The merger's pre-norm is the GGUF's v.post_ln; mm.0/mm.2 are
# its two Linear layers (mm.1 is the GELU, no weight).
_QWEN35V_BLK_SUBMAP = {
    "attn_qkv": "attn.qkv",
    "attn_out": "attn.proj",
    "ffn_up": "mlp.linear_fc1",
    "ffn_down": "mlp.linear_fc2",
    "ln1": "norm1",
    "ln2": "norm2",
}
_QWEN35V_TOP_MAP = {
    "v.patch_embd.bias": "vision_tower.patch_embed.proj.bias",
    "v.position_embd.weight": "vision_tower.pos_embed.weight",
    "v.post_ln.weight": "vision_tower.merger.norm.weight",
    "v.post_ln.bias": "vision_tower.merger.norm.bias",
    "mm.0.weight": "vision_tower.merger.linear_fc1.weight",
    "mm.0.bias": "vision_tower.merger.linear_fc1.bias",
    "mm.2.weight": "vision_tower.merger.linear_fc2.weight",
    "mm.2.bias": "vision_tower.merger.linear_fc2.bias",
}

# Qwen3-VL (qwen3_vl) adds the deepstack mergers to that tower. A merger takes
# the hidden state after one vision block, moves the 2x2 merge unit onto the
# feature axis, normalizes it there, and projects it to the text width. The
# GGUF names each merger by its block (v.deepstack.<block>.*) and flags the
# blocks in clip.vision.is_deepstack_layers; the tower holds the mergers as a
# list in block order.
_QWEN3VL_DEEPSTACK_RE = re.compile(
    r"^v\.deepstack\.(\d+)\.(norm|fc1|fc2)\.(weight|bias)$")
_QWEN3VL_DEEPSTACK_SUBMAP = {
    "norm": "norm",
    "fc1": "linear_fc1",
    "fc2": "linear_fc2",
}


def _qwen3vl_deepstack_blocks(mm_meta: dict) -> list[int]:
    """The vision blocks whose output feeds a deepstack merger, in order."""
    flags = mm_meta.get("clip.vision.is_deepstack_layers")
    if flags is None:
        return []
    if not isinstance(flags, (list, tuple)):
        flags = [flags]
    return [i for i, flag in enumerate(flags) if flag]


# GLM-5.3-Flash (glm5next): the GLM-OCR ViT + conv-downsample projector,
# mapped onto the vendored gmlx.models.glm5_next.vision tower. The patch
# embed reuses the qwen35 dual-conv -> Conv3d fuse; the projector's
# patch_merger is a stride-2 Conv2d stored [out, in, kH, kW].
_GLM5NEXTV_BLK_SUBMAP = {
    "attn_qkv": "attn.qkv",
    "attn_out": "attn.proj",
    "attn_q_norm": "attn.q_norm",
    "attn_k_norm": "attn.k_norm",
    "ln1": "norm1",
    "ln2": "norm2",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_GLM5NEXTV_TOP_MAP = {
    "v.patch_embd.bias": "vision_tower.patch_embed.proj.bias",
    "v.post_ln.weight": "vision_tower.post_layernorm.weight",
    "mm.patch_merger.bias": "vision_tower.merger.patch_merger.bias",
    "mm.model.fc.weight": "vision_tower.merger.fc.weight",
    "mm.post_norm.weight": "vision_tower.merger.post_norm.weight",
    "mm.post_norm.bias": "vision_tower.merger.post_norm.bias",
    "mm.gate.weight": "vision_tower.merger.mlp.gate_proj.weight",
    "mm.up.weight": "vision_tower.merger.mlp.up_proj.weight",
    "mm.down.weight": "vision_tower.merger.mlp.down_proj.weight",
}


# Nemotron-3.5 Bolt and Super VL (nemotron_omni): the C-RADIO ViT and
# projector, mapped onto gmlx.models.nemotron_h.vision. The patch embed is a
# 16x16 conv stored [out, C, ph, pw] that the tower applies as a Linear over
# the (C, ph, pw)-flattened patch. The 6-channel patch embed (frame pairs)
# serves video only, which this tower does not take. Super VL fuses q/k/v,
# adds post_ln and ships Q8_0 matmul weights. Those dequantize to float16 at
# load: the kq kernels round the tower's float32 activations to bfloat16,
# which puts the features 8e-3 off llama.cpp's, where float16 weights under
# float32 activations land 6e-4 off.
# LFM3-VL / LFM3-Omni (lfm3_vl / lfm3_omni): the transformers names of
# Lfm3VlVisionModel and Lfm3VlMultiModalProjector, as llama.cpp's converter
# maps them (gguf-py tensor_mapping, "lfm3vl").
LFM3_VLM_TYPES = ("lfm3_omni", "lfm3_vl", "lfm3_audio")
# LFM3-Audio has the speech encoder alone.
LFM3_AUDIO_ONLY = "lfm3_audio"
_LFM3_VL_BLK_SUBMAP = {
    "ln1": "operator_norm",
    "ln2": "ffn_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "attn_q_norm": "self_attn.q_layernorm",
    "attn_k_norm": "self_attn.k_layernorm",
    "conv2d_in_proj": "conv.in_proj",
    "conv2d_out_proj": "conv.out_proj",
    "ffn_gate": "feed_forward.w1",
    "ffn_up": "feed_forward.w3",
    "ffn_down": "feed_forward.w2",
}
_LFM3_VL_TOP_MAP = {
    "v.embedding_norm.weight": "vision_tower.embedding_norm.weight",
    "mm.input_norm.weight": "multi_modal_projector.layer_norm.weight",
    "mm.input_norm.bias": "multi_modal_projector.layer_norm.bias",
    "mm.0.weight": "multi_modal_projector.linear_1.weight",
    "mm.0.bias": "multi_modal_projector.linear_1.bias",
    "mm.2.weight": "multi_modal_projector.linear_2.weight",
    "mm.2.bias": "multi_modal_projector.linear_2.bias",
}
_LFM3_VL_PATCH = ("v.patch_embd.weight", "v.patch_embd.weight.1")
# The speech encoder and its projector (projector ``lfm3a``): the
# downsampler's five convolutions, the LFM2 stack and the GELU MLP
# (gmlx.models.lfm3.audio). The speech generator's tensors (``a.gen.*``)
# are not loaded here.
_LFM3_A_BLK_SUBMAP = {
    "ln1": "operator_norm",
    "ln2": "ffn_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "attn_q_norm": "self_attn.q_layernorm",
    "attn_k_norm": "self_attn.k_layernorm",
    "conv_pw1": "conv.in_proj",
    "conv_pw2": "conv.out_proj",
    "ffn_gate": "feed_forward.gate_proj",
    "ffn_up": "feed_forward.up_proj",
    "ffn_down": "feed_forward.down_proj",
}
_LFM3_A_TOP_MAP = {
    "a.post_ln.weight": "audio_encoder.embedding_norm.weight",
    "a.pre_encode.out.weight": "audio_encoder.downsample.lin_out.weight",
    "a.pre_encode.out.bias": "audio_encoder.downsample.lin_out.bias",
    "mm.a.mlp.0.weight": "audio_projector.layer_norm.weight",
    "mm.a.mlp.0.bias": "audio_projector.layer_norm.bias",
    "mm.a.mlp.1.weight": "audio_projector.linear_1.weight",
    "mm.a.mlp.1.bias": "audio_projector.linear_1.bias",
    "mm.a.mlp.3.weight": "audio_projector.linear_2.weight",
    "mm.a.mlp.3.bias": "audio_projector.linear_2.bias",
}
_LFM3_A_CONVS = {"0": "conv_in", "2": "conv_mid", "3": "lin_mid",
                 "5": "conv_end", "6": "lin_end"}
_LFM3_A_CONV_RE = re.compile(r"^a\.conv1d\.(\d+)\.(weight|bias)$")


def _lfm3_audio_target(name: str, arr):
    """``(parameter name, array)`` of an ``lfm3a`` encoder or projector
    tensor, or None for any other tensor."""
    hit = _LFM3_A_TOP_MAP.get(name)
    if hit is not None:
        return hit, arr
    m = _LFM3_A_CONV_RE.match(name)
    if m is not None and m.group(1) in _LFM3_A_CONVS:
        base = f"audio_encoder.downsample.{_LFM3_A_CONVS[m.group(1)]}"
        if m.group(2) == "bias":
            return f"{base}.bias", arr.reshape(-1)
        # [out, in / groups, kH, kW] -> the MLX layout [out, kH, kW, in].
        return f"{base}.weight", mx.transpose(arr, (0, 2, 3, 1))
    m = _AUDIO_BLK_RE.match(name)
    if m is None:
        return None
    sub, _, leaf = m.group(2).rpartition(".")
    pre = f"audio_encoder.layers.{m.group(1)}"
    if sub == "conv_dw":
        # The depthwise taps, [channels, width], as the text model's.
        return f"{pre}.conv.kernel", arr
    tgt = _LFM3_A_BLK_SUBMAP.get(sub)
    return None if tgt is None else (f"{pre}.{tgt}.{leaf}", arr)

# The speech generator (projector ``lfm3a_gen``): the depth decoder
# (``a.gen.code.*``) and the codec decoder (``a.gen.wav.*``), on the text
# model's layer class (gmlx.models.lfm3.speech).
_LFM3_GEN_BLK_SUBMAP = {
    "ln1": "input_layernorm",
    "ln2": "post_attention_layernorm",
    "attn_post_norm": "post_attn_norm",
    "ffn_post_norm": "post_ffw_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "attn_gate": "self_attn.gate_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "conv_pw1": "conv.in_proj",
    "conv_pw2": "conv.out_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_LFM3_GEN_TOP_MAP = {
    "a.gen.code.proj_in.weight": "depth_decoder.proj_in.weight",
    "a.gen.code.proj_in.bias": "depth_decoder.proj_in.bias",
    "a.gen.code.output_norm.weight": "depth_decoder.norm.weight",
    "a.gen.wav.quant.first.out_proj.weight": "codec_decoder.quant_out.weight",
    "a.gen.wav.quant.first.out_proj.bias": "codec_decoder.quant_out.bias",
    "a.gen.wav.tfm.in_proj.weight": "codec_decoder.in_proj.weight",
    "a.gen.wav.tfm.in_proj.bias": "codec_decoder.in_proj.bias",
    "a.gen.wav.tfm.out_proj.weight": "codec_decoder.out_proj.weight",
    "a.gen.wav.tfm.out_proj.bias": "codec_decoder.out_proj.bias",
    "a.gen.wav.tfm.output_norm.weight": "codec_decoder.norm.weight",
}
# Tables the model reads as arrays, not through a Linear.
_LFM3_GEN_TABLES = {
    "a.gen.code.embd.weight": "depth_decoder.embeddings",
    "a.gen.code.head_norm.weight": "depth_decoder.head_norm",
    "a.gen.code.mask_embd": "depth_decoder.mask_embedding",
    "a.gen.code.out_embd.weight": "depth_decoder.feedback",
    "a.gen.wav.quant.first.codebook.weight": "codec_decoder.codebook",
}
_LFM3_GEN_BLK_RE = re.compile(r"^a\.gen\.(code|wav\.tfm)\.blk\.(\d+)\.(.+)$")


def _lfm3_speech_target(name: str, arr):
    """``(parameter name, array)`` of an ``lfm3a_gen`` tensor, or None
    for any other tensor."""
    hit = _LFM3_GEN_TOP_MAP.get(name)
    if hit is not None:
        return hit, arr
    hit = _LFM3_GEN_TABLES.get(name)
    if hit is not None:
        # A new array, so a quantized table is dequantized: no module
        # stands behind it.
        return hit, mx.reshape(arr, arr.shape)
    m = _LFM3_GEN_BLK_RE.match(name)
    if m is None:
        return None
    module = "depth_decoder" if m.group(1) == "code" else "codec_decoder"
    sub, _, leaf = m.group(3).rpartition(".")
    pre = f"{module}.layers.{m.group(2)}"
    if sub == "conv_dw":
        # The depthwise taps, [channels, width], as the text model's.
        return f"{pre}.conv.kernel", arr
    tgt = _LFM3_GEN_BLK_SUBMAP.get(sub)
    return None if tgt is None else (f"{pre}.{tgt}.{leaf}", arr)


_NEMOTRON_OMNI_BLK_SUBMAP = {
    "attn_qkv": "attn.qkv_proj",
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_out": "attn.out_proj",
    "ln1": "norm1",
    "ln2": "norm2",
    "ffn_up": "mlp.fc1",
    "ffn_down": "mlp.fc2",
}
_NEMOTRON_OMNI_TOP_MAP = {
    "v.position_embd.weight": "vision_tower.position_embedding",
    "v.class_embd": "vision_tower.registers",
    "mm.model.mlp.0.weight": "vision_tower.projector.norm.weight",
    "mm.model.mlp.1.weight": "vision_tower.projector.fc1.weight",
    "mm.model.mlp.3.weight": "vision_tower.projector.fc2.weight",
    "v.post_ln.weight": "vision_tower.post_norm.weight",
    "v.post_ln.bias": "vision_tower.post_norm.bias",
}
_NEMOTRON_OMNI_VIDEO_ONLY = frozenset({"v.patch_embd.weight.1"})


# MiniMax-M3.1-Flash (projector minimax_m3), onto the vendored mlx-vlm
# minimax_m3_vl ViT and projectors under gmlx.models.minimax_m3_vl. The
# Conv3d patch embed is stored as its two temporal slices
# (v.patch_embd.weight, .weight.1), each [out, C, kH, kW], and stacks back
# on axis 2. The converter reorders each head's q/k rows for llama.cpp's
# rope (_minimax_m3_vit_qk_perm); the HF-layout tower needs them undone.
MINIMAX_M3_VISION = "minimax_m3_vision"
_MINIMAX_M3_VM = "vision_tower.vision_model"
_MINIMAX_M3_BLK_SUBMAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "ln1": "layer_norm1",
    "ln2": "layer_norm2",
    "ffn_up": "mlp.fc1",
    "ffn_down": "mlp.fc2",
}
_MINIMAX_M3_TOP_MAP = {
    "v.pre_ln.weight": f"{_MINIMAX_M3_VM}.pre_layrnorm.weight",
    "v.pre_ln.bias": f"{_MINIMAX_M3_VM}.pre_layrnorm.bias",
    "mm.1.weight": "multi_modal_projector.linear_1.weight",
    "mm.1.bias": "multi_modal_projector.linear_1.bias",
    "mm.2.weight": "multi_modal_projector.linear_2.weight",
    "mm.2.bias": "multi_modal_projector.linear_2.bias",
    "mm.merger.fc1.weight": "patch_merge_mlp.linear_1.weight",
    "mm.merger.fc1.bias": "patch_merge_mlp.linear_1.bias",
    "mm.merger.fc2.weight": "patch_merge_mlp.linear_2.weight",
    "mm.merger.fc2.bias": "patch_merge_mlp.linear_2.bias",
}


def _minimax_m3_vit_qk_perm(d_head: int) -> list[int]:
    """The converter's per-head q/k row order (llama.cpp
    ``conversion/minimax.py`` ``_permute_vit_qk``): row ``i`` of a converted
    head is row ``perm[i]`` of the HF head. HF rotates each axis in halves
    over the first 3 * axis_dim dims, ``[Ta Ha Wa | Tb Hb Wb | pad]``;
    llama.cpp's NEOX rope wants ``[Ta Tb | Ha Hb | Wa Wb | pad]``."""
    axis_dim = 2 * ((2 * (d_head // 2) // 3) // 2)
    ah = axis_dim // 2
    half = 3 * ah
    perm: list[int] = []
    for a in range(3):
        perm += list(range(a * ah, (a + 1) * ah))
        perm += list(range(half + a * ah, half + (a + 1) * ah))
    perm += list(range(2 * half, d_head))
    return perm


def _minimax_m3_unpermute_qk(arr: mx.array, n_head: int) -> mx.array:
    """Undo ``_minimax_m3_vit_qk_perm`` on a q/k weight ``[n_head*d, in]``
    or bias ``[n_head*d]``, giving the HF row order. Without it the tower
    rotates the wrong dims of each head by each position."""
    d_head = arr.shape[0] // n_head
    perm = _minimax_m3_vit_qk_perm(d_head)
    inv = mx.array(sorted(range(d_head), key=perm.__getitem__))
    w = arr.reshape(n_head, d_head, *arr.shape[1:])
    return mx.take(w, inv, axis=1).reshape(arr.shape)


# MiniCPM-V 4.6 / 4.7 (minicpmv4_6 / minicpmv4_7): the SigLIP ViT, the
# window-attention vit_merger and the 2x2 downsample MLP, mapped onto
# gmlx.models.minicpmv.vision. The patch conv is stored [out, C, kH, kW] and
# becomes nn.Conv2d's [out, kH, kW, C]. A 4x mmproj has no vit_merger.
# ``v.tok_embd_sep`` holds the F32 text embeddings of the four separators.
_MINICPMV_BLK_SUBMAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "ln1": "layer_norm1",
    "ln2": "layer_norm2",
    "ffn_up": "mlp.fc1",
    "ffn_down": "mlp.fc2",
}
_MINICPMV_VIT_MERGER_SUBMAP = {
    "ln1": "layer_norm1",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "ds_ln": "pre_norm",
    "ds_ffn_up": "linear_1",
    "ds_ffn_down": "linear_2",
}
_MINICPMV_TOP_MAP = {
    "v.patch_embd.bias": "vision_tower.embeddings.patch_embedding.bias",
    "v.position_embd.weight": "vision_tower.embeddings.position_embedding.weight",
    "v.post_ln.weight": "vision_tower.post_layernorm.weight",
    "v.post_ln.bias": "vision_tower.post_layernorm.bias",
    "mm.input_norm.weight": "vision_tower.merger.mlp.0.pre_norm.weight",
    "mm.input_norm.bias": "vision_tower.merger.mlp.0.pre_norm.bias",
    "mm.up.weight": "vision_tower.merger.mlp.0.linear_1.weight",
    "mm.up.bias": "vision_tower.merger.mlp.0.linear_1.bias",
    "mm.down.weight": "vision_tower.merger.mlp.0.linear_2.weight",
    "mm.down.bias": "vision_tower.merger.mlp.0.linear_2.bias",
    "v.tok_embd_sep": "sep_embeds",
}
_MINICPMV_VIT_MERGER_RE = re.compile(r"^v\.vit_merger\.(.+)$")


def _minicpmv_vision_name(name: str) -> str | None:
    hit = _MINICPMV_TOP_MAP.get(name)
    if hit is not None:
        return hit
    for regex, submap, prefix in (
            (_VISION_BLK_RE, _MINICPMV_BLK_SUBMAP, None),
            (_MINICPMV_VIT_MERGER_RE, _MINICPMV_VIT_MERGER_SUBMAP,
             "vision_tower.vit_merger")):
        m = regex.match(name)
        if m is None:
            continue
        rest = m.group(m.lastindex or 1)
        sub, _, leaf = rest.rpartition(".")
        tgt = submap.get(sub)
        if tgt is None:
            return None
        if prefix is None:
            prefix = f"vision_tower.encoder.layers.{m.group(1)}"
        return f"{prefix}.{tgt}.{leaf}"
    return None


# DeepSeek-V4-Flash-Vision-Exp (deepseek4v): the DeepSeek ViT + 3x3 unfold
# aligner, mapped onto the vendored gmlx.models.deepseek_v4.vision tower. The
# converter split the fused wqkv and w1 (llama.cpp PR 28133), so q/k/v and
# gate/up arrive as separate tensors; the patch embed is a 14x14 conv stored
# [out, C, ph, pw] that the tower applies as a Linear over the
# (C, ph, pw)-flattened patch.
_DEEPSEEK4V_BLK_SUBMAP = {
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_out": "attn.out_proj",
    "ln1": "norm1",
    "ln2": "norm2",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_DEEPSEEK4V_TOP_MAP = {
    "v.patch_embd.bias": "vision_tower.patch_embed.proj.bias",
    "v.post_ln.weight": "vision_tower.norm.weight",
    "mm.1.weight": "vision_tower.aligner.w1.weight",
    "mm.1.bias": "vision_tower.aligner.w1.bias",
    "mm.2.weight": "vision_tower.aligner.w2.weight",
    "mm.2.bias": "vision_tower.aligner.w2.bias",
    # Learned sentinel embeddings for the START / PAD / NEWLINE / END slots.
    "v.token_embd.img_start": "image_start",
    "v.token_embd.img_pad": "image_pad",
    "v.image_newline": "image_newline",
    "v.token_embd.img_end": "image_end",
}


# DeepSeek-V4.1-Flash-Vision (arch 'deepseek4-vision'): the same ViT + 3x3
# unfold aligner as V4, published with raw HF names and the reference's fused
# wqkv / w1, which split onto the tower's separate projections. No image_pad:
# the V4.1 block is plain reading order.
_DEEPSEEK41V_BLK_RE = re.compile(r"^vision\.blocks\.(\d+)\.(.+)$")
_DEEPSEEK41V_BLK_SUBMAP = {
    "attn.wo": "attn.out_proj",
    "norm1": "norm1",
    "norm2": "norm2",
    "mlp.w2": "mlp.down_proj",
}
_DEEPSEEK41V_TOP_MAP = {
    "vision.patch_embed.proj.weight": "vision_tower.patch_embed.proj.weight",
    "vision.patch_embed.proj.bias": "vision_tower.patch_embed.proj.bias",
    "vision.norm.weight": "vision_tower.norm.weight",
    "aligner.w1.weight": "vision_tower.aligner.w1.weight",
    "aligner.w1.bias": "vision_tower.aligner.w1.bias",
    "aligner.w2.weight": "vision_tower.aligner.w2.weight",
    "aligner.w2.bias": "vision_tower.aligner.w2.bias",
    "image_start": "image_start",
    "image_newline": "image_newline",
    "image_end": "image_end",
}


HY4FLASH_VISION = "hy_v4_flash_vl"
HY4_VISION = "hy_v4_vl"
_HY4FLASH_V_BLK_SUBMAP = {
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_out": "attn.out_proj",
    "ln1": "norm1",
    "ln2": "norm2",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_HY4FLASH_V_TOP_MAP = {
    "v.patch_embd.bias": "vision_tower.patch_embed.proj.bias",
    "v.position_embd.weight": "vision_tower.patch_embed.position_embedding",
    "mm.pre_norm.weight": "vision_tower.projector.pre_norm.weight",
    "mm.0.bias": "vision_tower.projector.merge.bias",
    "mm.2.bias": "vision_tower.projector.out.bias",
    "v.image_newline": "vision_tower.image_newline",
}
# Convolutions the model runs as Linears over the flattened kernel.
_HY4FLASH_V_CONV_MAP = {
    "v.patch_embd.weight": "vision_tower.patch_embed.proj.weight",
    "mm.0.weight": "vision_tower.projector.merge.weight",
    "mm.2.weight": "vision_tower.projector.out.weight",
}


def _remap_hy4flash_vision(arrays, out, skipped) -> None:
    """The Hy4-flash mmproj (projector hy_v4_flash): clip names onto
    gmlx.models.hy_v4_flash.vision."""
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        conv = _HY4FLASH_V_CONV_MAP.get(name)
        if conv is not None:
            # Conv [out, c, kh, kw] -> Linear [out, c*kh*kw].
            out[conv] = arr.reshape(arr.shape[0], -1)
            continue
        hit = _HY4FLASH_V_TOP_MAP.get(name)
        if hit is not None:
            out[hit] = arr
            continue
        m = _VISION_BLK_RE.match(name)
        if m is None:
            skipped.append(name)
            continue
        sub, _, leaf = m.group(2).rpartition(".")  # leaf = weight | bias
        tgt = _HY4FLASH_V_BLK_SUBMAP.get(sub)
        if tgt is None:
            skipped.append(name)
            continue
        out[f"vision_tower.blocks.{m.group(1)}.{tgt}.{leaf}"] = arr


INKLING2_VISION = "inkling2_vl"
# The template's image placeholder (the processor_config image_token).
INKLING2_IMAGE_TOKEN = "<|unused_200054|>"
_INKLING2_V_BLK_SUBMAP = {
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_out": "attn.out_proj",
    "ln1": "norm1",
    "ln2": "norm2",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_INKLING2_V_TOP_MAP = {
    "v.class_embd": "vision_tower.class_embedding",
    "v.class_position_embd.weight": "vision_tower.class_position_embedding",
    "v.position_embd.weight": "vision_tower.position_embedding",
    "v.pre_ln.weight": "vision_tower.pre_norm.weight",
    "v.pre_ln.bias": "vision_tower.pre_norm.bias",
    "mm.1.weight": "vision_tower.projector.fc1.weight",
    "mm.2.weight": "vision_tower.projector.fc2.weight",
}


def _remap_inkling2_vision(arrays, out, skipped) -> None:
    """The Inkling 2 mmproj (projector inkling2v): clip names onto
    gmlx.models.inkling2.vision."""
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if name == "v.patch_embd.weight":
            # Conv [out, c, kh, kw] -> Linear [out, c*kh*kw].
            out["vision_tower.patch_embed.weight"] = arr.reshape(
                arr.shape[0], -1)
            continue
        hit = _INKLING2_V_TOP_MAP.get(name)
        if hit is not None:
            out[hit] = arr
            continue
        m = _VISION_BLK_RE.match(name)
        if m is not None:
            sub, _, leaf = m.group(2).rpartition(".")  # leaf = weight | bias
            base = f"vision_tower.blocks.{m.group(1)}"
            if sub in ("ls1", "ls2") and leaf == "weight":
                out[f"{base}.{sub}"] = arr
                continue
            tgt = _INKLING2_V_BLK_SUBMAP.get(sub)
            if tgt is not None:
                out[f"{base}.{tgt}.{leaf}"] = arr
                continue
        # A tensor the tower has no place for (a projector bias, a final
        # norm) changes the output, so refuse the file.
        raise UnsupportedVLMError(
            f"inkling2v mmproj: tensor {name!r} has no place in the vision "
            "tower")


def _remap_deepseek41v_clip(arrays, out, skipped) -> None:
    """The llama.cpp conversion of the V4.1 encoder (projector deepseek41v):
    the V4 clip names, with wqkv kept fused as attn_qkv and no image_pad."""
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if name == "v.patch_embd.weight":
            # Conv [out, C, ph, pw] -> the reference Linear [out, C*ph*pw].
            out["vision_tower.patch_embed.proj.weight"] = arr.reshape(
                arr.shape[0], -1)
            continue
        hit = (None if name == "v.token_embd.img_pad"
               else _DEEPSEEK4V_TOP_MAP.get(name))
        if hit is not None:
            out[hit] = arr
            continue
        m = _VISION_BLK_RE.match(name)
        if m is None:
            skipped.append(name)
            continue
        bid, rest = m.group(1), m.group(2)
        sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
        base = f"vision_tower.blocks.{bid}"
        if sub == "attn_qkv":
            n = arr.shape[0] // 3
            for i, proj in enumerate(("q_proj", "k_proj", "v_proj")):
                out[f"{base}.attn.{proj}.{leaf}"] = arr[i * n:(i + 1) * n]
            continue
        tgt = _DEEPSEEK4V_BLK_SUBMAP.get(sub)
        if tgt is None:
            skipped.append(name)
            continue
        out[f"{base}.{tgt}.{leaf}"] = arr


def _qwen35_patch_embed_conv3d(w0: mx.array, w1: mx.array) -> mx.array:
    """Two temporal patch-conv slices -> one MLX Conv3d weight.

    Qwen3-VL's patch embed is a Conv3d with temporal kernel 2; the GGUF stores
    the two temporal slices as ``v.patch_embd.weight`` (t=0) and
    ``...weight.1`` (t=1), each ``[out, in, kH, kW]``. Stack to PyTorch
    ``[out, in, t, kH, kW]``, then transpose to MLX's ``[out, t, kH, kW, in]``
    (the same layout mlx-vlm's qwen3_vl sanitize produces for a 5-D conv).
    """
    proj = mx.stack([w0, w1], axis=2)            # [out, in, t, kH, kW]
    return mx.transpose(proj, (0, 2, 3, 4, 1))   # [out, t, kH, kW, in]


# Qwen3-Omni: the vision tower is qwen3.6's (qwen3vl_merger), so the block +
# top maps are reused verbatim under a ``thinker.`` prefix. The audio tower is a
# qwen3a Conformer mapped onto mlx-vlm's qwen3_omni_moe AudioModel.
_QWEN3OMNI_A_CONV_RE = re.compile(r"^a\.conv2d\.(\d+)\.(weight|bias)$")
_QWEN3OMNI_A_BLK_SUBMAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "ln1": "self_attn_layer_norm",
    "ln2": "final_layer_norm",
    "ffn_up": "fc1",
    "ffn_down": "fc2",
}
_QWEN3OMNI_A_TOP_MAP = {
    "a.conv_out.weight": "audio_tower.conv_out.weight",
    "a.post_ln.weight": "audio_tower.ln_post.weight",
    "a.post_ln.bias": "audio_tower.ln_post.bias",
    "mm.a.mlp.1.weight": "audio_tower.proj1.weight",
    "mm.a.mlp.1.bias": "audio_tower.proj1.bias",
    "mm.a.mlp.2.weight": "audio_tower.proj2.weight",
    "mm.a.mlp.2.bias": "audio_tower.proj2.bias",
}


def remap_vision_arrays(
    arrays: dict[str, mx.array], model_type: str, *, with_audio: bool = False,
    mm_codecs: dict[str, str] | None = None, mm_meta: dict | None = None,
    dequant_dtype: mx.Dtype = mx.float16,
) -> tuple[dict[str, mx.array], list[str], dict[str, str]]:
    """Remap an mmproj's tensors onto the mlx-vlm vision tower + projector.

    With ``with_audio`` (an omni mmproj carrying an audio encoder), the ``a.*`` /
    ``mm.a.*`` audio tensors are also remapped onto the audio tower + audio
    embedder; otherwise they are skipped.

    ``mm_meta`` (the mmproj's metadata) is required by families whose weight
    layout depends on a hyperparameter rather than on shape alone - Kimi-K2.5's
    Q/K RoPE de-permutation needs the vision head count.

    ``mm_codecs`` is the mmproj's GGUF tensor->codec map. A quantized tensor
    that its family maps to a target unchanged keeps its wire bytes and
    ``.scales`` placeholder, and the returned ``vis_kqmeta`` (target weight
    name -> codec) joins the LLM ``hf_kquant_meta`` so ``install_kquant_modules``
    swaps its module. A tensor the family transforms (a conv reshape, a QKV
    split), and every weight of a tower pinned to float by
    ``float_dtype_rules``, is dequantized to ``dequant_dtype`` instead.

    Returns ``(hf_vision_weights, skipped_names, vis_kqmeta)``.
    """
    codecs = mm_codecs or {}
    if not codecs:
        out, skipped = _remap_float_arrays(arrays, model_type,
                                           with_audio=with_audio, mm_meta=mm_meta)
        return out, skipped, {}
    # The families map float arrays. Each quantized tensor goes in as a lazy
    # dequant; one that comes out as the same object was not transformed, so
    # its wire bytes can stand in for it. Dequants left unused never run.
    floats = {k: v for k, v in arrays.items() if not k.endswith(".scales")}
    src_of: dict[int, str] = {}
    for name, codec in codecs.items():
        deq = dequantize_wire(arrays[name], arrays[_scales_key(name)], codec,
                              dequant_dtype)
        floats[name] = deq
        src_of[id(deq)] = name
    out, skipped = _remap_float_arrays(floats, model_type,
                                       with_audio=with_audio, mm_meta=mm_meta)
    rules = float_dtype_rules(model_type)
    pinned = rules["fp32_keep"] + rules["f16_keep"] + rules["fp32_cast"]
    vis_kqmeta: dict[str, str] = {}
    for tgt, arr in list(out.items()):
        src = src_of.get(id(arr))
        if (src is None or floats[src] is not arr
                or not tgt.endswith(".weight")
                or any(s in tgt for s in pinned)):
            continue
        out[tgt] = arrays[src]
        out[_scales_key(tgt)] = arrays[_scales_key(src)]
        vis_kqmeta[tgt] = codecs[src]
    return out, skipped, vis_kqmeta


def _scales_key(weight_name: str) -> str:
    return weight_name[: -len(".weight")] + ".scales"


def dequantize_wire(wire: mx.array, scales: mx.array, codec: str,
                    dtype: mx.Dtype = mx.float16) -> mx.array:
    """GGUF wire bytes as ``dtype`` of the tensor's logical shape (blocks run
    along the last axis)."""
    import mlx_kquant as kq

    return kq.dequantize(wire, scales, codec, dtype).reshape(
        *wire.shape[:-1], -1)


def unpack_unswappable_tower_weights(model, weights: dict[str, mx.array],
                                     vis_kqmeta: dict[str, str],
                                     dtype: mx.Dtype = mx.float16) -> int:
    """Dequantize, in ``weights``, each packed tower weight whose module is
    not an ``nn.Linear``, and drop it from ``vis_kqmeta``. A tower Embedding,
    conv or custom module reads its weight as a float array. Returns the
    count."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    leaves = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    n = 0
    for tgt in list(vis_kqmeta):
        if isinstance(leaves.get(tgt[: -len(".weight")]), nn.Linear):
            continue
        codec = vis_kqmeta.pop(tgt)
        weights[tgt] = dequantize_wire(
            weights[tgt], weights.pop(_scales_key(tgt)), codec, dtype)
        n += 1
    return n


def _remap_float_arrays(
    arrays: dict[str, mx.array], model_type: str, *, with_audio: bool,
    mm_meta: dict | None,
) -> tuple[dict[str, mx.array], list[str]]:
    """The family remap of :func:`remap_vision_arrays`, on float arrays."""
    out: dict[str, mx.array] = {}
    skipped: list[str] = []

    if model_type == "llava":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            hf = _llava_vision_name(name)
            if hf is None:
                skipped.append(name)
                continue
            # patch conv: GGUF [out, in, kH, kW] (NCHW) -> nn.Conv2d [out, kH, kW, in].
            if name == "v.patch_embd.weight":
                arr = mx.transpose(arr, (0, 2, 3, 1))
            out[hf] = arr
        return out, skipped

    if model_type == "pixtral":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            res = _pixtral_vision_name(name)
            if res is None:
                skipped.append(name)
                continue
            hf, is_patch = res
            # patch conv: GGUF [out, in, kH, kW] (NCHW) -> nn.Conv2d [out, kH, kW, in].
            out[hf] = mx.transpose(arr, (0, 2, 3, 1)) if is_patch else arr
        return out, skipped

    if model_type == NEMOCHONK_VISION:
        _remap_nemochonk_vision(arrays, out)
        return out, skipped

    if model_type in ("muse_glimmer", "muse_spark"):
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if model_type == "muse_spark" and _is_audio_tensor(name):
                ahf = _muse_spark_audio_name(name) if with_audio else None
                if ahf is None:
                    skipped.append(name)
                elif ahf.endswith(".conv.weight"):
                    # GGUF [C, 1, K] depthwise kernel -> [C, K].
                    out[ahf] = arr.reshape(arr.shape[0], arr.shape[-1])
                else:
                    out[ahf] = arr
                continue
            res = _muse_glimmer_vision_name(name)
            if res is None:
                skipped.append(name)
                continue
            hf, is_patch = res
            # patch conv: GGUF [out, in, kH, kW] (NCHW) -> nn.Conv2d [out, kH, kW, in].
            out[hf] = mx.transpose(arr, (0, 2, 3, 1)) if is_patch else arr
        return out, skipped

    if model_type == "kimi_k25":
        n_head = _mm_int(mm_meta or {}, "clip.vision.attention.head_count")
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            res = _kimi_k25_vision_name(name)
            if res is None:
                skipped.append(name)
                continue
            hf, transform = res
            if transform == "patchconv":
                # GGUF [out, in, kH, kW] (NCHW) -> nn.Conv2d [out, kH, kW, in].
                arr = mx.transpose(arr, (0, 2, 3, 1))
            elif transform == "qkv":
                arr = _kimi_k25_qkv_split_to_interleaved(arr, n_head)
            out[hf] = arr
        return out, skipped

    if model_type == "gemma4":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if _is_audio_tensor(name):
                if not with_audio:
                    skipped.append(name)
                    continue
                ares = _gemma4_audio_name(name)
                if ares is None:
                    skipped.append(name)
                    continue
                ahf, transform = ares
                out[ahf] = _apply_audio_transform(arr, transform)
                continue
            res = _gemma4_vision_name(name)
            if res is None:
                skipped.append(name)
                continue
            hf, is_patch = res
            out[hf] = _patch_conv_to_linear(arr) if is_patch else arr
        return out, skipped

    if model_type == "gemma4_unified":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            res = _gemma4_unified_name(name)
            if res is None:
                skipped.append(name)
                continue
            tgt, transform = res
            if transform == "posemb":  # [2, P, D] -> [P, 2, D]
                arr = mx.transpose(arr, (1, 0, 2))
            elif transform == "patchchw":  # [C, h, w] -> [h, w, C]
                arr = _patchdim_chw_to_hwc(arr)
            out[tgt] = arr
        return out, skipped

    if model_type == "glm5_next":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name == "v.patch_embd.weight.1":
                continue  # consumed with v.patch_embd.weight below
            if name == "v.patch_embd.weight":
                out["vision_tower.patch_embed.proj.weight"] = (
                    _qwen35_patch_embed_conv3d(
                        arr, arrays["v.patch_embd.weight.1"]))
                continue
            if name == "mm.patch_merger.weight":
                # Stride-2 Conv2d [out, in, kH, kW] -> MLX [out, kH, kW, in].
                out["vision_tower.merger.patch_merger.weight"] = (
                    mx.transpose(arr, (0, 2, 3, 1)))
                continue
            hit = _GLM5NEXTV_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _VISION_BLK_RE.match(name)
            if m is None:
                skipped.append(name)
                continue
            bid, rest = m.group(1), m.group(2)
            sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
            tgt = _GLM5NEXTV_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            out[f"vision_tower.blocks.{bid}.{tgt}.{leaf}"] = arr
        return out, skipped

    if model_type in ("minicpmv4_6", "minicpmv4_7"):
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name == "v.patch_embd.weight":
                out["vision_tower.embeddings.patch_embedding.weight"] = (
                    mx.transpose(arr, (0, 2, 3, 1)))
                continue
            hf = _minicpmv_vision_name(name)
            if hf is None:
                skipped.append(name)
                continue
            out[hf] = arr
        return out, skipped

    if model_type == "nemotron_h_transcribe":
        from gmlx.models.nemotron_h.speech import remap_tensor

        for name, arr in arrays.items():
            path, arr = remap_tensor(name, arr)
            out[f"audio_tower.{path}"] = arr
        return out, skipped

    if model_type == "nemotron_h_omni":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name in _NEMOTRON_OMNI_VIDEO_ONLY:
                skipped.append(name)
                continue
            if name == "v.patch_embd.weight":
                out["vision_tower.patch_embed.weight"] = arr.reshape(
                    arr.shape[0], -1)
                continue
            if name == "v.position_embd.weight":
                # Super VL stores it [1, rows, C].
                out["vision_tower.position_embedding"] = arr.reshape(
                    -1, arr.shape[-1])
                continue
            hit = _NEMOTRON_OMNI_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _VISION_BLK_RE.match(name)
            if m is None:
                skipped.append(name)
                continue
            sub, _, leaf = m.group(2).rpartition(".")
            tgt = _NEMOTRON_OMNI_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            out[f"vision_tower.blocks.{m.group(1)}.{tgt}.{leaf}"] = arr
        return out, skipped

    if model_type in LFM3_VLM_TYPES:
        with_speech = bool((mm_meta or {}).get("clip.has_gen_audio_encoder"))
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name in _LFM3_VL_PATCH:
                continue
            hit = _LFM3_VL_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _VISION_BLK_RE.match(name)
            sub, _, leaf = m.group(2).rpartition(".") if m else ("", "", "")
            if m is not None and sub == "conv2d_spatial":
                # Depthwise [C, 1, kH, kW] -> the MLX layout [C, kH, kW, 1].
                out[f"vision_tower.layers.{m.group(1)}.conv.spatial_conv."
                    f"{leaf}"] = mx.transpose(arr, (0, 2, 3, 1))
                continue
            tgt = _LFM3_VL_BLK_SUBMAP.get(sub)
            if m is None or tgt is None:
                audio = _lfm3_audio_target(name, arr) if with_audio else None
                if audio is None and with_speech:
                    audio = _lfm3_speech_target(name, arr)
                if audio is None:
                    skipped.append(name)
                else:
                    out[audio[0]] = audio[1]
                continue
            out[f"vision_tower.layers.{m.group(1)}.{tgt}.{leaf}"] = arr
        if model_type == LFM3_AUDIO_ONLY:
            return out, skipped
        missing = [p for p in _LFM3_VL_PATCH if p not in arrays]
        if missing:
            raise ValueError(
                f"the lfm3vl mmproj has no {missing[0]}: the tower needs one "
                "patch kernel per temporal slice")
        # Two [out, C, kH, kW] kernels -> Linear [out, C * 2 * kH * kW], the
        # (C, t, kH, kW) order the processor flattens each patch in.
        kernels = mx.stack([arrays[p] for p in _LFM3_VL_PATCH], axis=2)
        out["vision_tower.patchifier.weight"] = kernels.reshape(
            kernels.shape[0], -1)
        return out, skipped

    if model_type == MINIMAX_M3_VISION:
        n_head = _mm_int(mm_meta or {}, "clip.vision.attention.head_count")
        patch = ("v.patch_embd.weight", "v.patch_embd.weight.1")
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name in patch:
                continue
            hit = _MINIMAX_M3_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _VISION_BLK_RE.match(name)
            sub, _, leaf = m.group(2).rpartition(".") if m else ("", "", "")
            tgt = _MINIMAX_M3_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            if sub in ("attn_q", "attn_k"):
                arr = _minimax_m3_unpermute_qk(arr, n_head)
            out[f"{_MINIMAX_M3_VM}.encoder.layers.{m.group(1)}.{tgt}.{leaf}"] = arr
        if all(p in arrays for p in patch):
            # Two [out, C, kH, kW] slices -> Conv3d [out, C, t, kH, kW], the
            # (C, t, kH, kW) order the processor flattens each patch in.
            out[f"{_MINIMAX_M3_VM}.embeddings.patch_embedding.weight"] = \
                mx.stack([arrays[p] for p in patch], axis=2)
        else:
            skipped.extend(p for p in patch if p in arrays)
        return out, skipped

    if model_type == "deepseek_v4_vl":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name == "v.patch_embd.weight":
                # Conv [out, C, ph, pw] -> Linear [out, C*ph*pw]; the
                # processor flattens patches in the same (C, ph, pw) order.
                out["vision_tower.patch_embed.proj.weight"] = arr.reshape(
                    arr.shape[0], -1)
                continue
            hit = _DEEPSEEK4V_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _VISION_BLK_RE.match(name)
            if m is None:
                skipped.append(name)
                continue
            bid, rest = m.group(1), m.group(2)
            sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
            tgt = _DEEPSEEK4V_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            out[f"vision_tower.blocks.{bid}.{tgt}.{leaf}"] = arr
        return out, skipped

    if model_type in (HY4FLASH_VISION, HY4_VISION):
        _remap_hy4flash_vision(arrays, out, skipped)
        return out, skipped

    if model_type == INKLING2_VISION:
        _remap_inkling2_vision(arrays, out, skipped)
        return out, skipped

    if model_type == "deepseek_v41_vl" and any(
            name.startswith("v.") for name in arrays):
        _remap_deepseek41v_clip(arrays, out, skipped)
        return out, skipped

    if model_type == "deepseek_v41_vl":
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            hit = _DEEPSEEK41V_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _DEEPSEEK41V_BLK_RE.match(name)
            if m is None:
                skipped.append(name)
                continue
            bid, rest = m.group(1), m.group(2)
            sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
            base = f"vision_tower.blocks.{bid}"
            # The reference chunks both fused rows along the output dim, so
            # equal contiguous slices are q, k, v and gate, up.
            if sub == "attn.wqkv":
                n = arr.shape[0] // 3
                for i, proj in enumerate(("q_proj", "k_proj", "v_proj")):
                    out[f"{base}.attn.{proj}.{leaf}"] = arr[i * n:(i + 1) * n]
                continue
            if sub == "mlp.w1":
                n = arr.shape[0] // 2
                out[f"{base}.mlp.gate_proj.{leaf}"] = arr[:n]
                out[f"{base}.mlp.up_proj.{leaf}"] = arr[n:]
                continue
            tgt = _DEEPSEEK41V_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            out[f"{base}.{tgt}.{leaf}"] = arr
        return out, skipped

    if model_type in ("qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen3_vl",
                      "sensenova_loop"):
        # Only the qwen3_vl container reads the deepstack features, so only
        # it maps the mergers; the other containers leave them unused.
        deepstack = (_qwen3vl_deepstack_blocks(mm_meta or {})
                     if model_type == "qwen3_vl" else [])
        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue
            if name == "v.patch_embd.weight.1":
                continue  # consumed with v.patch_embd.weight below
            if name == "v.patch_embd.weight":
                out["vision_tower.patch_embed.proj.weight"] = (
                    _qwen35_patch_embed_conv3d(arr, arrays["v.patch_embd.weight.1"]))
                continue
            hit = _QWEN35V_TOP_MAP.get(name)
            if hit is not None:
                out[hit] = arr
                continue
            m = _QWEN3VL_DEEPSTACK_RE.match(name) if deepstack else None
            if m is not None:
                block = int(m.group(1))
                if block not in deepstack:
                    raise ValueError(
                        f"mmproj tensor {name!r} is a deepstack merger of "
                        f"vision block {block}, which "
                        "clip.vision.is_deepstack_layers does not flag "
                        f"(flagged: {deepstack})")
                out["vision_tower.deepstack_merger_list."
                    f"{deepstack.index(block)}."
                    f"{_QWEN3VL_DEEPSTACK_SUBMAP[m.group(2)]}."
                    f"{m.group(3)}"] = arr
                continue
            m = _VISION_BLK_RE.match(name)
            if m is None:
                skipped.append(name)
                continue
            bid, rest = m.group(1), m.group(2)
            sub, _, leaf = rest.rpartition(".")  # leaf = weight | bias
            tgt = _QWEN35V_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            out[f"vision_tower.blocks.{bid}.{tgt}.{leaf}"] = arr
        return out, skipped

    if model_type == "qwen3_omni_moe":
        def _emit(tgt: str, arr: mx.array) -> None:
            out["thinker." + tgt] = arr

        for name, arr in arrays.items():
            if name.endswith(".scales") or name.endswith(".biases"):
                continue

            # - audio tower (a.* / mm.a.*)
            if name.startswith("a.") or name.startswith("mm.a."):
                if not with_audio:
                    skipped.append(name)
                    continue
                if name == "a.position_embd.weight":
                    skipped.append(name)  # recomputed sinusoids, not a parameter
                    continue
                cm = _QWEN3OMNI_A_CONV_RE.match(name)
                if cm is not None:
                    idx, leaf = cm.group(1), cm.group(2)
                    if leaf == "weight":   # [out,in,kH,kW] -> mlx Conv2d [out,kH,kW,in]
                        arr = mx.transpose(arr, (0, 2, 3, 1))
                    else:                  # bias [out,1,1] -> [out]
                        arr = arr.reshape(-1)
                    _emit(f"audio_tower.conv2d{idx}.{leaf}", arr)
                    continue
                hit = _QWEN3OMNI_A_TOP_MAP.get(name)
                if hit is not None:
                    _emit(hit, arr)
                    continue
                m = _AUDIO_BLK_RE.match(name)
                if m is None:
                    skipped.append(name)
                    continue
                bid, rest = m.group(1), m.group(2)
                sub, _, leaf = rest.rpartition(".")
                tgt = _QWEN3OMNI_A_BLK_SUBMAP.get(sub)
                if tgt is None:
                    skipped.append(name)
                    continue
                _emit(f"audio_tower.layers.{bid}.{tgt}.{leaf}", arr)
                continue

            # - vision tower (v.* / mm.*) - qwen3.6's tower under thinker.
            if name == "v.patch_embd.weight.1":
                continue  # consumed with v.patch_embd.weight below
            if name == "v.patch_embd.weight":
                _emit("vision_tower.patch_embed.proj.weight",
                      _qwen35_patch_embed_conv3d(
                          arr, arrays["v.patch_embd.weight.1"]))
                continue
            hit = _QWEN35V_TOP_MAP.get(name)
            if hit is not None:
                _emit(hit, arr)
                continue
            m = _VISION_BLK_RE.match(name)
            if m is None:
                skipped.append(name)
                continue
            bid, rest = m.group(1), m.group(2)
            sub, _, leaf = rest.rpartition(".")
            tgt = _QWEN35V_BLK_SUBMAP.get(sub)
            if tgt is None:
                skipped.append(name)
                continue
            _emit(f"vision_tower.blocks.{bid}.{tgt}.{leaf}", arr)
        return out, skipped

    raise UnsupportedVLMError(
        f"vision remap not implemented for model_type {model_type!r}")


# VLM config synthesis

def _mm(mm_meta: dict, key: str):
    """Read a clip.* metadata value (first element if it's a per-layer list)."""
    v = mm_meta.get(key)
    return v[0] if isinstance(v, list) else v


def _mm_int(mm_meta: dict, key: str) -> int:
    """Required integer clip.* field; a missing key fails naming itself
    instead of int(None)'s anonymous TypeError."""
    v = _mm(mm_meta, key)
    if v is None:
        raise ValueError(f"mmproj GGUF is missing required metadata {key!r}")
    return int(v)


def _mm_floats(mm_meta: dict, key: str) -> list[float] | None:
    """Read a clip.* metadata value as a float list (e.g. image_mean/std)."""
    v = mm_meta.get(key)
    if v is None:
        return None
    return [float(x) for x in v] if isinstance(v, (list, tuple)) else [float(v)]


def _synthesize_qwen35_vision_config(mm_meta: dict, model_type: str) -> dict:
    """Qwen3.6 vision_config from the mmproj's ``clip.vision.*`` metadata.

    Targets mlx-vlm's qwen3_vl ``VisionConfig`` (shared by qwen3_5/qwen3_5_moe).
    ``num_position_embeddings`` is the learned position grid (one embedding per
    patch over a square ``image_size/patch_size`` side), and ``out_hidden_size``
    is the merger's projection width = the text hidden size. deepstack is forced
    empty (qwen3.5 disables it; the GGUF's is_deepstack_layers are all zero),
    except for ``qwen3_vl``, whose container reads the deepstack features:
    there the list is the blocks the mmproj flags."""
    patch = _mm_int(mm_meta, "clip.vision.patch_size")
    image_size = _mm_int(mm_meta, "clip.vision.image_size")
    grid = image_size // patch
    deepstack = (_qwen3vl_deepstack_blocks(mm_meta)
                 if model_type == "qwen3_vl" else [])
    return {
        "model_type": model_type,
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": patch,
        "spatial_merge_size": _mm_int(mm_meta, "clip.vision.spatial_merge_size"),
        "temporal_patch_size": 2,
        "num_position_embeddings": grid * grid,
        "in_channels": 3,
        "image_size": image_size,
        "deepstack_visual_indexes": deepstack,
    }


def _gguf_token_id(llm_meta: dict, token: str) -> int | None:
    """Look up a token string's id in the GGUF vocab, or None if absent."""
    toks = llm_meta.get("tokenizer.ggml.tokens")
    if toks is not None:
        try:
            return toks.index(token)
        except ValueError:
            return None
    return None


def _synthesize_qwen35_vlm_config(
    text_config: dict, mm_meta: dict, model_type: str, llm_meta: dict
) -> dict:
    """Qwen3.6 VLM config: existing qwen35/qwen35moe text synth + Qwen3-VL vision.

    The text synth already emits every field mlx-vlm's qwen3_5 / qwen3_5_moe
    ``TextConfig`` needs (the ``linear_*`` delta-net params, the mrope
    ``rope_parameters``, ``full_attention_interval``, and for MoE the expert
    widths) because it reuses the mlx-lm qwen3_5 structures - so the text half is
    a passthrough. The marker token ids are resolved from the GGUF vocab, not
    mlx-vlm's ``ModelConfig`` defaults: those default vision_start/end ids
    (248045/6) are actually ``<|im_start|>``/``<|im_end|>`` for this tokenizer,
    while the real ``<|vision_start|>``/``<|vision_end|>`` are 248053/4 - and the
    text model's get_rope_index keys M-RoPE off vision_start, so a wrong id
    miscomputes image position ids."""
    text_config = dict(text_config)
    text_config["model_type"] = model_type
    # The qwen4exp and SenseNova pairs reuse the qwen3_5 tower class, whose
    # VisionConfig whitelists its own model_type names.
    vision_mt = ("qwen3_5" if model_type in ("qwen4_exp", "sensenova_loop")
                 else model_type)
    config = {
        "model_type": model_type,
        "text_config": text_config,
        "vision_config": _synthesize_qwen35_vision_config(mm_meta, vision_mt),
        "vocab_size": int(text_config.get("vocab_size", 248320)),
    }
    for key, tok in (("image_token_id", "<|image_pad|>"),
                     ("video_token_id", "<|video_pad|>"),
                     ("vision_start_token_id", "<|vision_start|>"),
                     ("vision_end_token_id", "<|vision_end|>")):
        tid = _gguf_token_id(llm_meta, tok)
        if tid is not None:
            config[key] = tid
    return config


def _synthesize_qwen3vl_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict
) -> dict:
    """Qwen3-VL VLM config: the qwen3 text synth + the Qwen3-VL vision tower
    with its deepstack mergers.

    The text synth (read as ``qwen3vl`` -> qwen3) emits every field the
    qwen3_vl ``TextConfig`` requires. The text rotary has three axes; the
    per-axis widths are the first three entries of the LLM GGUF's
    ``qwen3vl.rope.dimension_sections`` (``[24, 20, 20, 0]``, the fourth axis
    unused) and must sum to half the head width. The LLM GGUF also counts the
    deepstack features its first layers take (``qwen3vl.n_deepstack_layers``);
    a pair whose mmproj flags another number of blocks is refused here, by
    name, since the container would add features to the wrong layers. The
    marker token ids come from the GGUF vocab."""
    text_config = dict(text_config)
    text_config["model_type"] = "qwen3_vl"

    sections = llm_meta.get("qwen3vl.rope.dimension_sections")
    if sections is None or len(sections) < 3:
        raise ValueError(
            "Qwen3-VL text GGUF is missing 'qwen3vl.rope.dimension_sections' "
            "(the three rotary axis widths), which image positions need")
    mrope = [int(s) for s in list(sections)[:3]]
    head_dim = text_config.get("head_dim")
    if head_dim is not None and sum(mrope) != int(head_dim) // 2:
        raise ValueError(
            f"Qwen3-VL text GGUF rotary axis widths {mrope} sum to "
            f"{sum(mrope)}, not half the head width ({int(head_dim) // 2})")
    text_config["rope_scaling"] = {"type": "default", "mrope_section": mrope}

    vision_config = _synthesize_qwen35_vision_config(mm_meta, "qwen3_vl")
    n_text = llm_meta.get("qwen3vl.n_deepstack_layers")
    if n_text is None and mm_meta.get("clip.vision.is_deepstack_layers") is None:
        raise UnsupportedVLMError(
            "Qwen3-VL pair names no deepstack blocks: the text GGUF has no "
            "'qwen3vl.n_deepstack_layers' and the mmproj has no "
            "'clip.vision.is_deepstack_layers', so the load would drop the "
            "deepstack features the model was trained with")
    n_vision = len(vision_config["deepstack_visual_indexes"])
    if n_text is not None and int(n_text) != n_vision:
        raise UnsupportedVLMError(
            f"Qwen3-VL text GGUF takes {int(n_text)} deepstack features, and "
            f"the mmproj flags {n_vision} vision blocks in "
            "clip.vision.is_deepstack_layers: the two files are not a pair")

    config = {
        "model_type": "qwen3_vl",
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config.get("vocab_size", 151936)),
    }
    for key, tok in (("image_token_id", "<|image_pad|>"),
                     ("video_token_id", "<|video_pad|>"),
                     ("vision_start_token_id", "<|vision_start|>"),
                     ("vision_end_token_id", "<|vision_end|>")):
        tid = _gguf_token_id(llm_meta, tok)
        if tid is not None:
            config[key] = tid
    return config


def _synthesize_qwen3_omni_config(
    text_config: dict, mm_meta: dict, llm_meta: dict
) -> dict:
    """Qwen3-Omni VLM config: the qwen3_moe text synth + a Qwen3-VL vision tower
    + a qwen3a Conformer audio tower, nested under ``thinker_config``.

    The text synth (read as ``qwen3vlmoe`` -> qwen3_moe) emits every field the
    omni ``TextConfig`` requires. The text rotary is M-RoPE; the per-axis section
    widths live in the LLM GGUF as ``qwen3vlmoe.rope.dimension_sections`` (here
    ``[24, 20, 20, 0]``, summing to ``head_dim/2``) - thread them onto
    ``rope_scaling.mrope_section`` so image position ids rotate correctly (text-
    only collapses to 1-D regardless, but an image makes the 3 axes diverge).

    ``ModelConfig.from_dict`` always builds ``talker_config`` / ``code2wav_config``
    even with ``enable_audio_output=False`` (Thinker-only), and ``TalkerConfig``'s
    nested ``TextConfig`` has 15 no-default fields - so feed the thinker text
    config as a satisfying dummy (the talker is never instantiated)."""
    text_config = dict(text_config)
    text_config["model_type"] = "qwen3_omni_moe_text_encoder"

    sections = llm_meta.get("qwen3vlmoe.rope.dimension_sections")
    if sections:
        mrope = [int(s) for s in sections if int(s) > 0]  # drop the trailing 0
        rope_scaling = dict(text_config.get("rope_scaling") or {})
        rope_scaling.setdefault("type", "default")
        rope_scaling.setdefault("rope_type", "default")
        rope_scaling["mrope_section"] = mrope
        text_config["rope_scaling"] = rope_scaling

    patch = _mm_int(mm_meta, "clip.vision.patch_size")
    grid = _mm_int(mm_meta, "clip.vision.image_size") // patch
    vision_config = {
        "model_type": "qwen3_omni_moe_vision_encoder",
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": patch,
        "spatial_merge_size": _mm_int(mm_meta, "clip.vision.spatial_merge_size"),
        "temporal_patch_size": 2,
        "num_position_embeddings": grid * grid,
        "in_channels": 3,
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        # qwen3.6/omni disable deepstack; the GGUF's is_deepstack_layers are zero.
        "deepstack_visual_indexes": [],
    }

    audio_config = {
        "model_type": "qwen3_omni_moe_audio_encoder",
        "d_model": _mm_int(mm_meta, "clip.audio.embedding_length"),
        "encoder_layers": _mm_int(mm_meta, "clip.audio.block_count"),
        "num_hidden_layers": _mm_int(mm_meta, "clip.audio.block_count"),
        "encoder_attention_heads": _mm_int(mm_meta, "clip.audio.attention.head_count"),
        "encoder_ffn_dim": _mm_int(mm_meta, "clip.audio.feed_forward_length"),
        "num_mel_bins": _mm_int(mm_meta, "clip.audio.num_mel_bins"),
        "output_dim": _mm_int(mm_meta, "clip.audio.projection_dim"),
        # downsample_hidden_size (the a.conv2d width, 480) is a qwen3a arch
        # constant the GGUF doesn't carry; AudioConfig's default (480) is correct.
    }

    thinker_config: dict = {
        "text_config": text_config,
        "vision_config": vision_config,
        "audio_config": audio_config,
    }
    for key, tok in (("image_token_id", "<|image_pad|>"),
                     ("video_token_id", "<|video_pad|>"),
                     ("audio_token_id", "<|audio_pad|>"),
                     ("vision_start_token_id", "<|vision_start|>"),
                     ("vision_end_token_id", "<|vision_end|>"),
                     ("audio_start_token_id", "<|audio_start|>"),
                     ("audio_end_token_id", "<|audio_end|>")):
        tid = _gguf_token_id(llm_meta, tok)
        if tid is not None:
            thinker_config[key] = tid

    return {
        "model_type": "qwen3_omni_moe",
        "enable_audio_output": False,   # Thinker only - no TTS talker / code2wav
        "thinker_config": thinker_config,
        "talker_config": {"text_config": text_config},  # dummy; never built
        "code2wav_config": {},
        "vocab_size": int(text_config.get("vocab_size", 151936)),
    }


def _synthesize_pixtral_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict
) -> dict:
    """Pixtral VLM config: the llama text synth + a Pixtral ViT vision_config.

    The text synth already emits every field mlx-vlm's pixtral ``TextConfig``
    needs (it reuses the llama backbone - Mistral-Nemo's head_dim 128 !=
    hidden/heads comes through from ``llama.rope.dimension_count``). The vision
    side reads the mmproj's ``clip.vision.*`` metadata; ``rope_theta`` (10000) is
    a Pixtral arch constant (the GGUF carries no vision rope base). The image
    placeholder is ``[IMG]`` (id 10 in the Tekken vocab) - resolved from the GGUF
    vocab so ``merge_input_ids_with_image_features`` keys off the right id."""
    head_count = _mm_int(mm_meta, "clip.vision.attention.head_count")
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    vision_config: dict = {
        "model_type": "pixtral",
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": hidden,
        "head_dim": hidden // head_count,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_attention_heads": head_count,
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "num_channels": 3,
        "rope_theta": 10000.0,
    }
    proj_dim = _mm(mm_meta, "clip.vision.projection_dim")
    if proj_dim is not None:
        vision_config["projection_dim"] = int(proj_dim)
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)

    config: dict = {
        "model_type": "pixtral",
        "text_config": text_config,
        "vision_config": vision_config,
        # Pixtral keeps every patch feature (no CLS token to drop).
        "vision_feature_select_strategy": "full",
        "vision_feature_layer": -1,
        "vocab_size": int(text_config.get("vocab_size", 131072)),
    }
    img_id = _gguf_token_id(llm_meta, "[IMG]")
    if img_id is not None:
        config["image_token_index"] = img_id
        config["image_token_id"] = img_id
    return config


def _synthesize_nemochonk_vlm_config(
    text_config: dict,
    mm_meta: dict,
    llm_meta: dict,
    mm_tensor_names: set[str] | None = None,
) -> dict:
    """NemoChonk VLM config: the nemochonk text synth + Pixtral ViT + 2x2 merger."""
    names = mm_tensor_names or set()
    head_count = _mm_int(mm_meta, "clip.vision.attention.head_count")
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    image_size = int(
        _mm(mm_meta, "clip.vision.preproc_image_size")
        or _mm_int(mm_meta, "clip.vision.image_size")
    )
    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    rope_theta = float(
        _mm(mm_meta, "clip.vision.rope.freq_base")
        or _mm(mm_meta, "clip.rope.freq_base")
        or 10000.0
    )
    merge = int(_mm(mm_meta, "clip.vision.spatial_merge_size") or 1)
    vision_config: dict = {
        "model_type": "pixtral",
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": hidden,
        "head_dim": hidden // head_count,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_attention_heads": head_count,
        "image_size": image_size,
        "patch_size": patch_size,
        "spatial_merge_size": merge,
        "num_channels": 3,
        "rope_theta": rope_theta,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)

    img_id = _gguf_token_id(llm_meta, "[IMG]")
    if img_id is None:
        img_id = 10
    img_break_id = _gguf_token_id(llm_meta, "[IMG_BREAK]")
    if img_break_id is None:
        img_break_id = 12
    img_end_id = _gguf_token_id(llm_meta, "[IMG_END]")
    if img_end_id is None:
        img_end_id = 13

    return {
        "model_type": NEMOCHONK_VISION,
        "text_config": text_config,
        "vision_config": vision_config,
        "image_token_index": img_id,
        "image_token_id": img_id,
        "image_break_token_id": img_break_id,
        "image_end_token_id": img_end_id,
        "spatial_merge_size": merge,
        "multimodal_projector_bias": (
            "mm.1.bias" in names or "mm.2.bias" in names
        ),
        "has_img_break_embed": "v.token_embd.img_break" in names,
        "vision_feature_layer": -1,
        "vocab_size": int(text_config.get("vocab_size", 131072)),
    }


def _synthesize_kimi_k25_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict
) -> dict:
    """Kimi-K2.5/K2.7 VLM config: the deepseek2 text synth + a MoonViT tower.

    The tower reads from the mmproj's ``clip.vision.*`` metadata, except the
    learned position grid, which the converter writes as top-level
    ``vision.pos_emb_{height,width}``. The image placeholder is
    ``<|media_pad|>``. gmlx resolves its id from the GGUF vocab, because
    mlx-vlm's default id belongs to a different Kimi release.
    """
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    patch = _mm_int(mm_meta, "clip.vision.patch_size")
    merge = int(_mm(mm_meta, "clip.vision.projector.scale_factor") or 2)
    pos_h = int(_mm(mm_meta, "vision.pos_emb_height") or 64)
    pos_w = int(_mm(mm_meta, "vision.pos_emb_width") or pos_h)
    vision_config: dict = {
        "model_type": "moonvit",
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "embed_dim": hidden,
        "hidden_size": hidden,
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "patch_size": patch,
        "spatial_patch_size": patch,
        "num_channels": 3,
        "init_pos_emb_height": pos_h,
        "init_pos_emb_width": pos_w,
        "spatial_merge_size": merge,
        "merge_kernel_size": [merge, merge],
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)

    config: dict = {
        "model_type": "kimi_k25",
        "text_config": text_config,
        "vision_config": vision_config,
        "scale_factor": merge,
        "vocab_size": int(text_config.get("vocab_size", 163840)),
    }
    pad_id = _gguf_token_id(llm_meta, "<|media_pad|>")
    if pad_id is not None:
        config["media_placeholder_token_id"] = pad_id
        config["image_token_index"] = pad_id
    return config


def _other_dim(shape, known: int) -> int:
    """The size of a 2-D tensor's other axis, given one axis' length. Reading it
    this way rather than by position keeps the caller independent of whether the
    shape arrived in GGUF ne order or numpy order."""
    total = 1
    for d in shape:
        total *= int(d)
    if known <= 0 or total % known:
        raise ValueError(f"shape {tuple(shape)} has no axis of size {known}")
    return total // known


def _synthesize_muse_glimmer_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict, mm_shapes: dict | None = None,
) -> dict:
    """Muse Glimmer VLM config: the muse-glimmer text synth plus a vision tower
    read from ``clip.vision.*``.

    Two values llama.cpp keeps as arch constants rather than GGUF fields are
    pinned here with their source (clip.cpp ``PROJECTOR_TYPE_MUSE_GLIMMER``):
    the vision rope base 10000 and the 3-sparse-then-1-global layer period. Two
    more are read off the mmproj's own tensor shapes, because no metadata key
    carries them: the learned position grid's length (llama.cpp likewise takes
    ``sqrt(position_embeddings->ne[1])``) and the adapter's hidden width.
    """
    proj = _mm(mm_meta, "clip.vision.projector_type")
    is_1_5 = proj == "muse-glimmer-1.5"
    vision_config: dict = {
        "model_type": "muse_glimmer",
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_attention_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "num_channels": 3,
        "projection_dim": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "rope_theta": 10000.0,
        "sparse_factor": 4,
        "has_temporal_patch": "v.patch_embd.weight.1" in (mm_shapes or {}),
        "video_pool_factor": 2 if is_1_5 else 1,
    }
    merge = _mm(mm_meta, "clip.vision.spatial_merge_size")
    vision_config["spatial_merge_size"] = int(merge) if merge is not None else 2
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)
    # Both dims are read as "the other side" of a known axis rather than by
    # shape order, since the mmproj's shapes arrive in GGUF ne order.
    hidden = vision_config["hidden_size"]
    merged = hidden * vision_config["spatial_merge_size"] ** 2
    pos = (mm_shapes or {}).get("v.position_embd.weight")
    if pos:
        vision_config["num_position_embeddings"] = _other_dim(pos, hidden)
    adapter = (mm_shapes or {}).get("mm.0.weight")
    if adapter:
        vision_config["adapter_hidden_size"] = _other_dim(adapter, merged)

    config: dict = {
        "model_type": "muse_glimmer",
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config.get("vocab_size", 202048)),
    }
    img_id = _gguf_token_id(llm_meta, "<|patch|>")
    if img_id is not None:
        config["image_token_index"] = img_id
        config["image_token_id"] = img_id
    vid_id = _gguf_token_id(llm_meta, "<|video|>")
    if vid_id is not None:
        config["video_token_index"] = vid_id
        config["video_token_id"] = vid_id
    return config


# Samples per second the muse-spark-audio encoder reads: a clip.cpp arch
# constant (hparams.audio_sample_rate), not GGUF metadata.
MUSE_SPARK_AUDIO_RATE = 24000

# Nemotron 3.5 Transcribe's speech encoder GGUF arch.
NEMOTRON_SPEECH_ARCH = "pee"


def _synthesize_muse_spark_audio_config(mm_meta: dict,
                                        mm_shapes: dict | None) -> dict:
    """The muse-spark-audio encoder from ``clip.audio.*``. The per-stage MLP
    widths have no metadata key, so they are read off each stage's first
    ``a.blk.<block>.ffn_up.weight``."""
    def ints(key):
        v = mm_meta.get(key)
        if not isinstance(v, (list, tuple)) or not v:
            raise ValueError(f"mmproj GGUF is missing required metadata {key!r}")
        return [int(x) for x in v]

    widths = ints("clip.audio.hidden_sizes")
    patches = ints("clip.audio.patch_sizes")
    depths = ints("clip.audio.depths")
    if not len(widths) == len(patches) == len(depths):
        raise ValueError(
            "muse-spark-audio mmproj: hidden_sizes, patch_sizes and depths "
            "differ in length")
    if sum(depths) != _mm_int(mm_meta, "clip.audio.block_count"):
        raise ValueError(
            "muse-spark-audio mmproj: the depths do not add up to "
            "clip.audio.block_count")
    ffn, block = [], 0
    for width, depth in zip(widths, depths):
        shape = (mm_shapes or {}).get(f"a.blk.{block}.ffn_up.weight")
        ffn.append(_other_dim(shape, width) if shape else 4 * width)
        block += depth
    audio: dict = {
        "model_type": "muse_spark_audio",
        "hidden_sizes": widths,
        "patch_sizes": patches,
        "depths": depths,
        "intermediate_sizes": ffn,
        "conv_kernel_size": _mm_int(mm_meta, "clip.audio.conv_kernel_size"),
        "projection_dim": _mm_int(mm_meta, "clip.audio.projection_dim"),
        "sample_rate": MUSE_SPARK_AUDIO_RATE,
    }
    eps = _mm(mm_meta, "clip.audio.attention.layer_norm_epsilon")
    if eps is not None:
        audio["rms_norm_eps"] = float(eps)
    return audio


def _synthesize_muse_spark_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict, mm_shapes: dict | None = None,
) -> dict:
    """Muse Spark VLM config: the muse-spark text synth, the Muse Glimmer
    vision tower when the mmproj has one, and the muse-spark-audio encoder
    when it has one."""
    config: dict = {
        "model_type": "muse_spark",
        "text_config": text_config,
        "vision_config": None,
        "audio_config": None,
        "vocab_size": int(text_config.get("vocab_size", 202048)),
    }
    hidden = int(text_config["hidden_size"])
    if mm_meta.get("clip.has_vision_encoder", True):
        glimmer = _synthesize_muse_glimmer_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)
        config["vision_config"] = glimmer["vision_config"]
        for key in ("image_token_id", "image_token_index"):
            if key in glimmer:
                config[key] = glimmer[key]
    if mm_meta.get("clip.has_audio_encoder"):
        config["audio_config"] = _synthesize_muse_spark_audio_config(
            mm_meta, mm_shapes)
        audio_id = _gguf_token_id(llm_meta, "<|audio|>")
        if audio_id is not None:
            config["audio_token_id"] = audio_id
    for name in ("vision_config", "audio_config"):
        tower = config[name]
        if tower is not None and tower["projection_dim"] != hidden:
            raise ValueError(
                f"mmproj {name.split('_')[0]} projection width "
                f"{tower['projection_dim']} does not match the muse-spark "
                f"hidden size {hidden}")
    return config


def _synthesize_glm5next_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
    mm_shapes: dict | None = None,
) -> dict:
    """GLM-5.3-Flash VLM config: the glm5next text synth plus the GLM-OCR
    vision tower read from ``clip.vision.*``.

    Constants pinned with their source (llama.cpp PR 27754 clip.cpp,
    ``PROJECTOR_TYPE_GLM5NEXT``): rope theta 10000 and the dual-conv temporal
    patch (2). The projector MLP width has no metadata key, so it is read off
    ``mm.up.weight``'s non-4096 axis."""
    vision_config: dict = {
        "model_type": "glm5_next",
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "temporal_patch_size": 2,
        "in_channels": 3,
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "rope_theta": 10000.0,
    }
    merge = _mm(mm_meta, "clip.vision.spatial_merge_size")
    vision_config["spatial_merge_size"] = int(merge) if merge is not None else 2
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)
    # glm5v writes the clamp as swiglu_clamp, PR 27754 as swiglu_limit.
    limit = _mm(mm_meta, "clip.vision.swiglu_clamp")
    if limit is None:
        limit = _mm(mm_meta, "clip.vision.swiglu_limit")
    if limit is not None:
        vision_config["swiglu_limit"] = float(limit)
    up = (mm_shapes or {}).get("mm.up.weight")
    if up:
        vision_config["proj_intermediate_size"] = _other_dim(
            up, vision_config["out_hidden_size"])

    config: dict = {
        "model_type": "glm5_next",
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config.get("vocab_size", 154880)),
    }
    # <|image|>, the per-soft-token placeholder (llama.cpp mtmd's media
    # marker for this family).
    img_id = _gguf_token_id(llm_meta, "<|image|>")
    config["image_token_id"] = 154854 if img_id is None else img_id
    config["image_token_index"] = config["image_token_id"]
    return config


# The markers a MiniCPM-V image block is built from. The vocab stores the
# newline as its byte-level form "\u010a".
_MINICPMV_TOKENS = (
    ("image_token_id", "<|image_pad|>"),
    ("image_start_id", "<image>"),
    ("image_end_id", "</image>"),
    ("slice_start_id", "<slice>"),
    ("slice_end_id", "</slice>"),
    ("image_id_start_id", "<image_id>"),
    ("image_id_end_id", "</image_id>"),
    ("newline_id", "\u010a"),
)


def minicpmv_downsample_mode(mm_meta: dict) -> str:
    """``"16x"`` (window merger plus 2x2 merger) or ``"4x"`` (2x2 merger
    only), from ``clip.vision.projector.scale_factor``."""
    scale = _mm(mm_meta, "clip.vision.projector.scale_factor")
    if scale is None or int(scale) == 4:
        return "16x"
    if int(scale) == 2:
        return "4x"
    raise UnsupportedVLMError(
        f"MiniCPM-V mmproj scale_factor {scale!r} is not supported (4 or 2)")


def _synthesize_minicpmv_vlm_config(
    text_config: dict, mm_meta: dict, model_type: str, llm_meta: dict,
    mm_shapes: dict | None = None, mm_tensor_names: set[str] | None = None,
) -> dict:
    """MiniCPM-V 4.6 / 4.7 config: the qwen3.5 text synth plus the SigLIP
    tower read from ``clip.vision.*`` and the tensor shapes.

    A 4x mmproj (scale_factor 2) has no vit_merger, whatever
    ``wa_layer_indexes`` says. 4.7 lays image tokens on a 2-D canvas, and
    every marker id must resolve, or the image block would not be found
    and the text after it would take wrong positions."""
    shapes = mm_shapes or {}
    llm_arch = llm_meta.get("general.architecture")
    order = llm_meta.get(f"{llm_arch}.rope.section_order")
    if order is not None and order != "zyxt":
        raise UnsupportedVLMError(
            f"MiniCPM-V text GGUF has rope.section_order {order!r}; only "
            "'zyxt' is supported")
    mode = minicpmv_downsample_mode(mm_meta)
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    vision_config: dict = {
        "model_type": f"{model_type}_vision",
        "hidden_size": hidden,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "num_attention_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "downsample_mode": mode,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)
    pos = shapes.get("v.position_embd.weight")
    if pos:
        side = math.isqrt(_other_dim(pos, hidden))
        vision_config["position_grid"] = side
    if mode == "16x":
        wa = mm_meta.get("clip.vision.wa_layer_indexes")
        if wa:
            vision_config["insert_layer_id"] = int(
                wa[0] if isinstance(wa, list) else wa)
        up = shapes.get("v.vit_merger.ds_ffn_up.weight")
        if up:
            vision_config["window_intermediate_size"] = _other_dim(
                up, 4 * hidden)

    config: dict = {
        "model_type": model_type,
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config.get("vocab_size", 248320)),
        "sep_embeds": "v.tok_embd_sep" in (mm_tensor_names or set()),
    }
    if model_type == "minicpmv4_7":
        config["mrope_mode"] = "canvas"
    missing = []
    for key, tok in _MINICPMV_TOKENS:
        tid = _gguf_token_id(llm_meta, tok)
        if tid is None:
            missing.append(tok)
        else:
            config[key] = tid
    if missing:
        raise UnsupportedVLMError(
            "MiniCPM-V text GGUF vocab is missing the image marker token(s) "
            f"{', '.join(repr(t) for t in missing)}")
    config["image_token_index"] = config["image_token_id"]
    video = _gguf_token_id(llm_meta, "<|video_pad|>")
    if video is not None:
        config["video_token_id"] = video
    return config


def _synthesize_nemotron_transcribe_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
) -> dict:
    """Nemotron 3.5 Transcribe config: the nemotron_h text synth plus the
    speech encoder's ``pee.*`` and ``ctc.*`` header fields, which build
    :class:`gmlx.models.nemotron_h.speech.SpeechConfig`."""
    from gmlx.models.nemotron_h.transcribe_model import (
        AUDIO_PLACEHOLDER,
        CTC_TOKENIZER,
    )

    fields = {k: v for k, v in mm_meta.items()
              if k.startswith(("pee.", "ctc."))
              and (isinstance(v, (bool, int, float)) or k == CTC_TOKENIZER)}
    audio_id = _gguf_token_id(llm_meta, AUDIO_PLACEHOLDER)
    if audio_id is None:
        raise UnsupportedVLMError(
            f"the text model's vocab has no {AUDIO_PLACEHOLDER} token")
    return {
        "model_type": "nemotron_h_transcribe",
        "text_config": text_config,
        "audio_config": {"fields": fields},
        "vocab_size": int(text_config.get("vocab_size", 131072)),
        "audio_token_id": audio_id,
    }


def _synthesize_nemotron_omni_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
    mm_shapes: dict | None = None,
) -> dict:
    """Nemotron-3.5 Bolt and Super VL config: the nemotron_h text synth plus
    the C-RADIO tower read from ``clip.vision.*``. The register count, the
    position grid and the projector width have no metadata key, so they are
    read off ``v.class_embd``, ``v.position_embd.weight`` and
    ``mm.model.mlp.1.weight``; the fused q/k/v and the post-norm follow
    their tensors."""
    import math

    shapes = mm_shapes or {}
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    vision_config: dict = {
        "model_type": "nemotron_h_omni",
        "hidden_size": hidden,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "num_attention_heads": _mm_int(
            mm_meta, "clip.vision.attention.head_count"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "merge": _mm_int(mm_meta, "clip.vision.projector.scale_factor"),
        "projection_dim": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "fused_qkv": "v.blk.0.attn_qkv.weight" in shapes,
        "post_norm": "v.post_ln.weight" in shapes,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)
    regs = shapes.get("v.class_embd")
    if regs:
        vision_config["num_registers"] = _other_dim(regs, hidden)
    pos = shapes.get("v.position_embd.weight")
    if pos:
        n = _other_dim(pos, hidden)
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError(
                f"nemotron_omni position table has {n} rows, not a square grid")
        vision_config["position_grid"] = side
    up = shapes.get("mm.model.mlp.1.weight")
    if up:
        vision_config["projector_hidden_size"] = _other_dim(
            up, hidden * vision_config["merge"] ** 2)
    if vision_config["projection_dim"] != int(text_config["hidden_size"]):
        raise ValueError(
            f"mmproj projection width {vision_config['projection_dim']} does "
            f"not match the nemotron_h hidden size {text_config['hidden_size']}")

    config: dict = {
        "model_type": "nemotron_h_omni",
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config.get("vocab_size", 131072)),
    }
    img_id = _gguf_token_id(llm_meta, NEMOTRON_OMNI_IMAGE_TOKEN)
    if img_id is None:
        raise ValueError(
            f"the text GGUF has no {NEMOTRON_OMNI_IMAGE_TOKEN} token")
    config["image_token_id"] = img_id
    config["image_token_index"] = img_id
    return config


def _synthesize_lfm3_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
    mm_shapes: dict | None, model_type: str,
) -> dict:
    """LFM3-VL and LFM3-Omni config: the lfm3 text synth plus the tower
    read from ``clip.vision.*``. The layer kinds, the kernel size and the
    projector width have no metadata key, so they follow the tensors. The
    refusals are llama.cpp's (clip.cpp, lfm3vl)."""
    from gmlx.models.lfm3.processing import IMAGE_TOKEN, VIDEO_TOKEN
    from gmlx.models.lfm3.vision import CONV, FULL

    shapes = mm_shapes or {}
    if model_type == LFM3_AUDIO_ONLY:
        return _synthesize_lfm3_audio_only_config(
            text_config, mm_meta, llm_meta, shapes)
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    n_layers = _mm_int(mm_meta, "clip.vision.block_count")
    merge = _mm_int(mm_meta, "clip.vision.spatial_merge_size")
    if merge != 2:
        raise ValueError(
            f"lfm3vl: unsupported spatial_merge_size {merge}, only 2 is "
            "supported")
    layer_types = []
    for i in range(n_layers):
        pre = f"v.blk.{i}."
        is_conv = all(pre + f"conv2d_{part}.weight" in shapes
                      for part in ("in_proj", "spatial", "out_proj"))
        is_attn = all(pre + f"attn_{part}.weight" in shapes
                      for part in ("q", "k", "v", "out"))
        if is_conv == is_attn:
            raise ValueError(
                f"lfm3vl layer {i} is neither a complete conv nor a "
                "complete attention block")
        layer_types.append(CONV if is_conv else FULL)
    vision_config: dict = {
        "model_type": "lfm3_vl_vision",
        "hidden_size": hidden,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_hidden_layers": n_layers,
        "num_attention_heads": _mm_int(
            mm_meta, "clip.vision.attention.head_count"),
        "num_key_value_heads": _mm_int(
            mm_meta, "clip.vision.attention.head_count_kv"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "spatial_merge_size": merge,
        "layer_types": layer_types,
        "projection_dim": _mm_int(mm_meta, "clip.vision.projection_dim"),
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["norm_eps"] = float(eps)
    first_conv = next((i for i, kind in enumerate(layer_types)
                       if kind == CONV), None)
    if first_conv is not None:
        # [C, 1, k, k] in either order.
        kernel = shapes[f"v.blk.{first_conv}.conv2d_spatial.weight"]
        vision_config["conv_kernel_size"] = sorted(int(d) for d in kernel)[1]
    width = shapes.get("mm.0.bias")
    if width:
        vision_config["projector_hidden_size"] = int(width[0])
    if vision_config["projection_dim"] != int(text_config["hidden_size"]):
        raise ValueError(
            f"mmproj projection width {vision_config['projection_dim']} does "
            f"not match the lfm3 hidden size {text_config['hidden_size']}")

    config: dict = {
        "model_type": model_type,
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config.get("vocab_size", 128000)),
    }
    for key, token in (("image_token_id", IMAGE_TOKEN),
                       ("video_token_id", VIDEO_TOKEN)):
        token_id = _gguf_token_id(llm_meta, token)
        if token_id is None:
            raise ValueError(f"the text GGUF has no {token} token")
        config[key] = token_id
    config["image_token_index"] = config["image_token_id"]
    if mm_meta.get("clip.has_audio_encoder"):
        from gmlx.models.lfm3.processing import AUDIO_TOKEN

        config["audio_config"] = _synthesize_lfm3_audio_config(
            text_config, mm_meta, shapes)
        token_id = _gguf_token_id(llm_meta, AUDIO_TOKEN)
        if token_id is None:
            raise ValueError(f"the text GGUF has no {AUDIO_TOKEN} token")
        config["audio_token_id"] = token_id
    if mm_meta.get("clip.has_gen_audio_encoder"):
        config["speech_config"] = _synthesize_lfm3_speech_config(
            text_config, mm_meta, shapes, llm_meta)
    return config


def _synthesize_lfm3_audio_only_config(text_config: dict, mm_meta: dict,
                                       llm_meta: dict, shapes: dict) -> dict:
    """LFM3-Audio config: the lfm3 text synth plus the speech encoder.
    The image and video ids are the tokenizer's, when it has them, so
    the head and the prefix cache know them. No prompt holds them."""
    from gmlx.models.lfm3.processing import (AUDIO_TOKEN, IMAGE_TOKEN,
                                             VIDEO_TOKEN)

    if not mm_meta.get("clip.has_audio_encoder"):
        raise ValueError("lfm3a: the mmproj has no audio encoder")
    audio_id = _gguf_token_id(llm_meta, AUDIO_TOKEN)
    if audio_id is None:
        raise ValueError(f"the text GGUF has no {AUDIO_TOKEN} token")
    image_id = _gguf_token_id(llm_meta, IMAGE_TOKEN)
    return {
        "model_type": LFM3_AUDIO_ONLY,
        "text_config": text_config,
        "vision_config": None,
        "audio_config": _synthesize_lfm3_audio_config(
            text_config, mm_meta, shapes),
        "vocab_size": int(text_config.get("vocab_size", 128000)),
        "image_token_id": image_id,
        "image_token_index": image_id,
        "video_token_id": _gguf_token_id(llm_meta, VIDEO_TOKEN),
        "audio_token_id": audio_id,
        **({"speech_config": _synthesize_lfm3_speech_config(
            text_config, mm_meta, shapes, llm_meta)}
           if mm_meta.get("clip.has_gen_audio_encoder") else {}),
    }


_LFM3_SPEECH_TOKENS = (
    ("audio_start_token_id", "<|audio_start|>"),
    ("mixed_start_token_id", "<|mixed_start|>"),
    ("text_end_token_id", "<|text_end|>"),
    ("audio_out_token_id", "<|audio_out|>"),
)


def _synthesize_lfm3_speech_config(text_config: dict, mm_meta: dict,
                                   shapes: dict,
                                   llm_meta: dict | None = None) -> dict:
    """The LFM3 speech generator read from ``clip.gen.audio.*``. The
    codebook count and size, the codec's layer kinds and its head counts
    have no metadata key, so they follow the tensors. The codec's other
    sizes are the reference codec's (llama.cpp clip.cpp, lfm3a_gen).
    ``llm_meta`` gives the ids of the tokens that steer a reply."""
    from gmlx.models.lfm3.model import CONV, SLIDING

    proj = _mm(mm_meta, "clip.gen.audio.projector_type")
    if proj != "lfm3a_gen":
        raise UnsupportedVLMError(
            f"speech generator {proj!r} is not supported (only 'lfm3a_gen')")
    key = "clip.gen.audio."
    for name in ("a.gen.code.embd.weight", "a.gen.code.out_embd.weight",
                 "a.gen.wav.quant.first.codebook.weight",
                 "a.gen.wav.tfm.out_proj.bias"):
        if name not in shapes:
            raise ValueError(f"lfm3a_gen: missing tensor {name}")
    tokens = {}
    if llm_meta is not None:
        for field, token in _LFM3_SPEECH_TOKENS:
            token_id = _gguf_token_id(llm_meta, token)
            if token_id is None:
                raise ValueError(
                    f"the projector has a speech generator but the text "
                    f"GGUF has no {token} token")
            tokens[field] = token_id
    # [hidden, codes, codebooks] in GGUF order.
    hidden, codes, books = (int(d) for d in shapes["a.gen.code.embd.weight"])
    config: dict = {
        "model_type": "lfm3_speech",
        "hidden_size": _mm_int(mm_meta, key + "embedding_length"),
        "intermediate_size": _mm_int(mm_meta, key + "feed_forward_length"),
        "num_hidden_layers": _mm_int(mm_meta, key + "block_count"),
        "num_attention_heads": _mm_int(mm_meta, key + "attention.head_count"),
        "num_key_value_heads": _mm_int(
            mm_meta, key + "attention.head_count_kv"),
        "projection_dim": _mm_int(mm_meta, key + "projection_dim"),
        "num_codebooks": books,
        "codebook_size": codes,
        **tokens,
    }
    if config["hidden_size"] != hidden:
        raise ValueError(
            f"lfm3a_gen: the code embeddings are {hidden} wide but the "
            f"depth decoder is {config['hidden_size']}")
    if config["projection_dim"] != int(text_config["hidden_size"]):
        raise ValueError(
            f"mmproj speech projection width {config['projection_dim']} "
            f"does not match the lfm3 hidden size {text_config['hidden_size']}")
    eps = _mm(mm_meta, key + "attention.layer_norm_epsilon")
    if eps is not None:
        config["norm_eps"] = float(eps)
    for field, name, cast in (
            ("temperature", "temp", float), ("top_k", "top_k", int),
            ("repetition_penalty", "penalty_repeat", float),
            ("repetition_window", "penalty_last_n", int)):
        value = _mm(mm_meta, key + "sampling." + name)
        if value is not None:
            config[field] = cast(value)
    # The codec decoder.
    levels, fsq_codes = sorted(
        int(d) for d in shapes["a.gen.wav.quant.first.codebook.weight"])
    if fsq_codes != codes - 1:
        raise ValueError(
            f"lfm3a_gen: the codec has {fsq_codes} codes but the depth "
            f"decoder has {codes - 1} and the end code")
    layer_types = []
    index = 0
    while f"a.gen.wav.tfm.blk.{index}.ln1.weight" in shapes:
        pre = f"a.gen.wav.tfm.blk.{index}."
        is_conv = pre + "conv_dw.weight" in shapes
        is_attn = pre + "attn_q.weight" in shapes
        if is_conv == is_attn:
            raise ValueError(
                f"lfm3a_gen codec layer {index} is neither a conv nor an "
                "attention block")
        layer_types.append(CONV if is_conv else SLIDING)
        index += 1
    if not layer_types:
        raise ValueError("lfm3a_gen: the codec decoder has no layers")
    config.update({
        "codec_layer_types": layer_types,
        "fsq_dim": levels,
        "codec_hidden_size": int(
            shapes["a.gen.wav.tfm.blk.0.ln1.weight"][0]),
        "n_fft": int(shapes["a.gen.wav.tfm.out_proj.bias"][0]) - 2,
    })
    attn = next((i for i, kind in enumerate(layer_types)
                 if kind == SLIDING), None)
    if attn is not None:
        pre = f"a.gen.wav.tfm.blk.{attn}."
        head_dim = int(shapes[pre + "attn_q_norm.weight"][0])
        config["codec_num_attention_heads"] = (
            config["codec_hidden_size"] // head_dim)
        config["codec_num_key_value_heads"] = min(
            int(d) for d in shapes[pre + "attn_k.weight"]) // head_dim
    conv = next((i for i, kind in enumerate(layer_types) if kind == CONV),
                None)
    if conv is not None:
        config["codec_conv_L_cache"] = min(
            int(d) for d in shapes[f"a.gen.wav.tfm.blk.{conv}.conv_dw.weight"])
    ffn = shapes.get("a.gen.wav.tfm.blk.0.ffn_down.weight")
    if ffn:
        config["codec_intermediate_size"] = max(int(d) for d in ffn)
    quant = shapes.get("a.gen.wav.quant.first.out_proj.bias")
    if quant:
        config["quantizer_dim"] = int(quant[0])
    return config


def _synthesize_lfm3_audio_config(text_config: dict, mm_meta: dict,
                                  shapes: dict) -> dict:
    """The LFM3 speech encoder read from ``clip.audio.*``. The layer
    kinds, the tap count and the downsampler's channels have no metadata
    key, so they follow the tensors. The refusals are llama.cpp's
    (clip.cpp, lfm3a)."""
    from gmlx.models.lfm3.audio import CONV, FULL

    proj = _mm(mm_meta, "clip.audio.projector_type")
    if proj != "lfm3a":
        raise UnsupportedVLMError(
            f"audio projector {proj!r} beside an lfm3vl tower is not "
            "supported (only 'lfm3a')")
    window = _mm_int(mm_meta, "clip.audio.window_size")
    if window <= 0:
        raise ValueError(f"lfm3a: invalid audio attention window {window}")
    n_layers = _mm_int(mm_meta, "clip.audio.block_count")
    if "a.post_ln.weight" not in shapes:
        raise ValueError("lfm3a: missing tensor a.post_ln.weight")
    layer_types = []
    for i in range(n_layers):
        pre = f"a.blk.{i}."
        is_conv = all(pre + f"conv_{part}.weight" in shapes
                      for part in ("pw1", "dw", "pw2"))
        is_attn = all(pre + f"attn_{part}.weight" in shapes
                      for part in ("q", "k", "v", "out", "q_norm", "k_norm"))
        if is_conv == is_attn:
            raise ValueError(
                f"lfm3a layer {i} is neither a complete conv nor a "
                "complete attention block")
        layer_types.append(CONV if is_conv else FULL)
    audio_config: dict = {
        "model_type": "lfm3_audio_encoder",
        "hidden_size": _mm_int(mm_meta, "clip.audio.embedding_length"),
        "intermediate_size": _mm_int(
            mm_meta, "clip.audio.feed_forward_length"),
        "num_hidden_layers": n_layers,
        "num_attention_heads": _mm_int(
            mm_meta, "clip.audio.attention.head_count"),
        "num_key_value_heads": _mm_int(
            mm_meta, "clip.audio.attention.head_count_kv"),
        "num_mel_bins": _mm_int(mm_meta, "clip.audio.num_mel_bins"),
        "sliding_window": window,
        "layer_types": layer_types,
        "projection_dim": _mm_int(mm_meta, "clip.audio.projection_dim"),
    }
    eps = _mm(mm_meta, "clip.audio.attention.layer_norm_epsilon")
    if eps is not None:
        audio_config["norm_eps"] = float(eps)
    first_conv = next((i for i, kind in enumerate(layer_types)
                       if kind == CONV), None)
    if first_conv is not None:
        # [channels, width] in either order.
        taps = shapes[f"a.blk.{first_conv}.conv_dw.weight"]
        audio_config["conv_L_cache"] = min(int(d) for d in taps)
    channels = shapes.get("a.conv1d.0.bias")
    if channels:
        audio_config["conv_channels"] = max(int(d) for d in channels)
    if audio_config["projection_dim"] != int(text_config["hidden_size"]):
        raise ValueError(
            f"mmproj audio projection width {audio_config['projection_dim']} "
            f"does not match the lfm3 hidden size {text_config['hidden_size']}")
    return audio_config


# MiniMax-M3.1-Flash: the chat template writes ]<]image[>[ per image; mtmd
# brackets the embeddings with the start and end markers.
MINIMAX_M3_IMAGE_TOKEN = "]<]image[>["
MINIMAX_M3_VIDEO_TOKEN = "]<]video[>["
MINIMAX_M3_IMAGE_START = "]<]start of image[>["
MINIMAX_M3_IMAGE_END = "]<]end of image[>["
# llama.cpp clip.cpp PROJECTOR_TYPE_MINIMAX_M3: set_limit_image_tokens(8,
# 576), i.e. HF max_pixels 451584 (672^2); the mmproj has no pixel keys.
MINIMAX_M3_MIN_IMAGE_TOKENS = 8
MINIMAX_M3_MAX_IMAGE_TOKENS = 576


def _synthesize_minimax_m3_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
    mm_shapes: dict | None = None,
) -> dict:
    """MiniMax-M3.1-Flash config: the minimax-m3 text synth plus the ViT
    read from ``clip.vision.*``. The mmproj carries no vision rope theta
    (llama.cpp pins 10000, the HF vision_config value) and no temporal
    patch size (two slices of ``v.patch_embd``); the projector width comes
    off ``mm.1.weight`` and the marker ids from the text vocab."""
    shapes = mm_shapes or {}
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    merge = _mm(mm_meta, "clip.vision.spatial_merge_size")
    vision_config: dict = {
        "model_type": "clip_vision_model",
        "hidden_size": hidden,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "num_attention_heads": _mm_int(
            mm_meta, "clip.vision.attention.head_count"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "projection_dim": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "rope_theta": 10000.0,
        "img_token_compression_config": {
            "spatial_merge_size": 2 if merge is None else int(merge),
            "temporal_patch_size": 2,
        },
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)
    text_hidden = int(text_config["hidden_size"])
    if vision_config["projection_dim"] != text_hidden:
        raise ValueError(
            f"mmproj projection width {vision_config['projection_dim']} does "
            f"not match the minimax-m3 hidden size {text_hidden}")
    up = shapes.get("mm.1.weight")
    config: dict = {
        "model_type": MINIMAX_M3_VISION,
        "text_config": text_config,
        "vision_config": vision_config,
        "projector_hidden_size": (_other_dim(up, hidden) if up
                                  else text_hidden),
        "vocab_size": int(text_config.get("vocab_size", 200064)),
    }
    for key, token in (("image_token_id", MINIMAX_M3_IMAGE_TOKEN),
                       ("video_token_id", MINIMAX_M3_VIDEO_TOKEN),
                       ("vision_start_token_id", MINIMAX_M3_IMAGE_START),
                       ("vision_end_token_id", MINIMAX_M3_IMAGE_END)):
        tid = _gguf_token_id(llm_meta, token)
        if tid is None:
            raise ValueError(f"the text GGUF has no {token} token")
        config[key] = tid
    config["image_token_index"] = config["image_token_id"]
    return config


# Nemotron-3.5-Bolt: the chat template writes <image> per image; mtmd
# brackets the embeddings with <img> and </img>.
NEMOTRON_OMNI_IMAGE_TOKEN = "<image>"
NEMOTRON_OMNI_IMAGE_START = "<img>"
NEMOTRON_OMNI_IMAGE_END = "</img>"


# DeepSeek-V4-Flash-Vision-Exp image placeholder (fullwidth bars, as the
# chat template emits it once per image).
DEEPSEEK4V_IMAGE_TOKEN = "<\uff5cdeepseek_image\uff5c>"
DEEPSEEK4V_IMAGE_TOKEN_ID = 129264


def _synthesize_deepseek4v_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
) -> dict:
    """DeepSeek-V4-Flash-Vision-Exp VLM config: the deepseek4 text synth plus
    the DeepSeek ViT read from ``clip.vision.*``.

    Constants pinned with their source (llama.cpp PR 28133 clip.cpp,
    ``PROJECTOR_TYPE_DEEPSEEK4V``, and the checkpoint's inference args):
    rope theta 10000, the 384-token image budget and the 8:1 width cap. The
    aligner's downsample ratio and the minimum pixel count are GGUF fields."""
    from gmlx.models.deepseek_v4.image_block import N_BLOCK_TYPES

    vision_config: dict = {
        "model_type": "deepseek_v4_vl",
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "in_channels": 3,
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "rope_theta": 10000.0,
        "max_n_token": 384,
        "max_wh_ratio": 8,
    }
    ratio = _mm(mm_meta, "clip.vision.projector.scale_factor")
    vision_config["downsample_ratio"] = int(ratio) if ratio is not None else 3
    min_pixels = _mm(mm_meta, "clip.vision.image_min_pixels")
    vision_config["min_pixels"] = (
        int(min_pixels) if min_pixels is not None else 147456)
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)

    vocab = int(text_config.get("vocab_size", 129280))
    media_ids = [vocab + t for t in range(N_BLOCK_TYPES)]
    # The serve engine reads the config off the language model: mirror the
    # expanded-stream media ids onto the text config (a ModelArgs field).
    text_config["media_token_ids"] = list(media_ids)
    config: dict = {
        "model_type": "deepseek_v4_vl",
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": vocab,
        "media_token_ids": media_ids,
    }
    img_id = _gguf_token_id(llm_meta, DEEPSEEK4V_IMAGE_TOKEN)
    config["image_token_id"] = (
        DEEPSEEK4V_IMAGE_TOKEN_ID if img_id is None else img_id)
    config["image_token_index"] = config["image_token_id"]
    return config


DEEPSEEK41V_IMAGE_TOKEN = "<\uff5cdeepseek_image\uff5c>"
DEEPSEEK41V_IMAGE_TOKEN_ID = 129264


def _deepseek41v_vision_config(mm_meta: dict) -> dict:
    """V4.1 vision_config from the ds4 encoder GGUF, where every field is
    a first-class ``deepseek4-vision.*`` key. ``max_width_height_ratio`` 0
    is the converter's spelling of the reference's ``None``, which every
    use site guards for, so it means no cap rather than a cap of zero."""
    arch = "deepseek4-vision"
    ratio = mm_meta.get(f"{arch}.image.max_width_height_ratio")
    vision_config: dict = {
        "model_type": "deepseek_v41_vl",
        "depth": _mm_int(mm_meta, f"{arch}.block_count"),
        "hidden_size": _mm_int(mm_meta, f"{arch}.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, f"{arch}.feed_forward_length"),
        "num_heads": _mm_int(mm_meta, f"{arch}.attention.head_count"),
        "patch_size": _mm_int(mm_meta, f"{arch}.patch_size"),
        "in_channels": 3,
        "out_hidden_size": _mm_int(mm_meta, f"{arch}.projection_length"),
        "downsample_ratio": _mm_int(mm_meta, f"{arch}.downsample_ratio"),
        "max_n_token": _mm_int(mm_meta, f"{arch}.image.max_tokens"),
        "min_pixels": _mm_int(mm_meta, f"{arch}.image.min_pixels"),
        "max_wh_ratio": int(ratio) if ratio else None,
    }
    theta = _mm(mm_meta, f"{arch}.rope.freq_base")
    vision_config["rope_theta"] = 10000.0 if theta is None else float(theta)
    eps = _mm(mm_meta, f"{arch}.attention.layer_norm_rms_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)
    return vision_config


def _deepseek41v_clip_vision_config(mm_meta: dict) -> dict:
    """V4.1 vision_config from a llama.cpp clip mmproj (projector
    ``deepseek41v``). clip.cpp hardcodes the 1024-token block budget, no
    width cap and rope theta 10000 for this projector, and the converter
    asserts them against the checkpoint, so they are pinned here too."""
    vision_config: dict = {
        "model_type": "deepseek_v41_vl",
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "in_channels": 3,
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "downsample_ratio": _mm_int(mm_meta, "clip.vision.projector.scale_factor"),
        "max_n_token": 1024,
        "min_pixels": _mm_int(mm_meta, "clip.vision.image_min_pixels"),
        "max_wh_ratio": None,
        "rope_theta": 10000.0,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)
    return vision_config


def _synthesize_deepseek41v_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
) -> dict:
    """DeepSeek-V4.1-Flash-Vision VLM config: the deepseek41 text synth plus
    the DeepSeek ViT, read from ``deepseek4-vision.*`` (the ds4 encoder
    GGUF) or from ``clip.vision.*`` (the llama.cpp conversion, projector
    ``deepseek41v``). Both give the same vision_config for one model.
    """
    from gmlx.models.deepseek_v41.image_block import N_BLOCK_TYPES

    arch = "deepseek4-vision"
    if mm_meta.get("general.architecture") == arch:
        vision_config = _deepseek41v_vision_config(mm_meta)
    else:
        vision_config = _deepseek41v_clip_vision_config(mm_meta)

    vocab = int(text_config.get("vocab_size", 129280))
    media_ids = [vocab + t for t in range(N_BLOCK_TYPES)]
    text_config["media_token_ids"] = list(media_ids)
    config: dict = {
        "model_type": "deepseek_v41_vl",
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": vocab,
        "media_token_ids": media_ids,
    }
    img_id = mm_meta.get(f"{arch}.image.token_id")
    if img_id is None:
        img_id = _gguf_token_id(llm_meta, DEEPSEEK41V_IMAGE_TOKEN)
    config["image_token_id"] = (
        DEEPSEEK41V_IMAGE_TOKEN_ID if img_id is None else int(img_id))
    config["image_token_index"] = config["image_token_id"]
    return config


# The image pad token's text up to its tokenizer revision tag, which
# differs between conversions. The id is found by this prefix.
HY4FLASH_IMAGE_PAD_PREFIX = "<\uff5chy_image\u2581pad:"
HY4FLASH_IMAGE_PAD_TOKEN_ID = 120120


def _hy4flash_image_pad_id(llm_meta: dict) -> int:
    toks = llm_meta.get("tokenizer.ggml.tokens")
    if toks is not None:
        for i, tok in enumerate(toks):
            if isinstance(tok, str) and tok.startswith(
                    HY4FLASH_IMAGE_PAD_PREFIX):
                return i
    return HY4FLASH_IMAGE_PAD_TOKEN_ID


def _synthesize_hy4flash_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict,
    mm_shapes: dict | None, model_type: str = HY4FLASH_VISION,
) -> dict:
    """Hy4-flash VLM config: the hy_v4_flash text synth plus the vision
    tower, read from ``clip.vision.*``. The merge width is the one size the
    metadata does not carry; it comes from the merge bias."""
    from gmlx.models.hy_v4_flash.positions import N_SLOT_KINDS

    patch = _mm_int(mm_meta, "clip.vision.patch_size")
    merge = (mm_shapes or {}).get("mm.0.bias")
    if not merge:
        raise ValueError(
            "hy_v4_flash mmproj: mm.0.bias is missing, so the merge width "
            "is unknown")
    vision_config: dict = {
        "model_type": model_type,
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(
            mm_meta, "clip.vision.feed_forward_length"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": patch,
        "in_channels": 3,
        "spatial_merge_size": _mm_int(
            mm_meta, "clip.vision.spatial_merge_size"),
        "merge_hidden_size": int(merge[0]),
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "position_grid": _mm_int(mm_meta, "clip.vision.image_size") // patch,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)

    vocab = int(text_config["vocab_size"])
    pad_id = _hy4flash_image_pad_id(llm_meta)
    return {
        "model_type": model_type,
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": vocab,
        "media_token_ids": [vocab + k for k in range(N_SLOT_KINDS)],
        "image_token_id": pad_id,
        "image_token_index": pad_id,
    }


def _synthesize_inkling2_vlm_config(
    text_config: dict, mm_meta: dict, llm_meta: dict, mm_shapes: dict | None,
) -> dict:
    """Inkling 2 VLM config: the inkling2 text synth plus the vision tower,
    read from ``clip.vision.*``. The merge width and the position grid
    come from the tensors."""
    from gmlx.models.inkling2.vlm_model import IMAGE_TOKEN, IMAGE_TOKEN_ID

    image_id = _gguf_token_id(llm_meta, IMAGE_TOKEN)
    if image_id is None:
        image_id = IMAGE_TOKEN_ID
    shapes = mm_shapes or {}
    merge = shapes.get("mm.1.weight")
    grid = shapes.get("v.position_embd.weight")
    if not merge or not grid:
        raise ValueError(
            "inkling2v mmproj: mm.1.weight or v.position_embd.weight is "
            "missing")
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    merge_size = _mm_int(mm_meta, "clip.vision.spatial_merge_size")
    n_pos = _other_dim(grid, hidden)
    edge = math.isqrt(n_pos)
    if edge * edge != n_pos:
        raise ValueError(
            f"inkling2v mmproj: {n_pos} position embeddings do not make a "
            "square grid")
    vision_config: dict = {
        "model_type": INKLING2_VISION,
        "depth": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": hidden,
        "intermediate_size": _mm_int(
            mm_meta, "clip.vision.feed_forward_length"),
        "num_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "in_channels": 3,
        "spatial_merge_size": merge_size,
        "merge_hidden_size": _other_dim(merge, hidden * merge_size ** 2),
        "out_hidden_size": _mm_int(mm_meta, "clip.vision.projection_dim"),
        "position_grid": edge,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)
    return {
        "model_type": INKLING2_VISION,
        "text_config": text_config,
        "vision_config": vision_config,
        "vocab_size": int(text_config["vocab_size"]),
        "image_token_id": image_id,
        "image_token_index": image_id,
    }


def scale_text_rope(model, config: dict) -> int:
    """Give the text tower of a built VLM the rope scaling its text config
    carries (gmlx.load.rope_swap). Qwen3-Omni nests the tower and its config
    under the thinker. Returns the number of rope modules changed."""
    owner, cfg = model, config
    thinker = config.get("thinker_config")
    if isinstance(thinker, dict) and hasattr(model, "thinker"):
        owner, cfg = model.thinker, thinker
    return rope_swap.apply(getattr(owner, "language_model", owner),
                           cfg.get("text_config", {}))


def synthesize_vlm_config(
    model_type: str, llm_meta: dict, llm_shapes: dict, mm_meta: dict,
    *, mm_tensor_names: set[str] | None = None,
    mm_shapes: dict | None = None,
) -> dict:
    """Assemble an mlx-vlm config dict from the two GGUFs.

    ``text_config`` reuses the text-arch synthesizer on the LLM GGUF;
    ``vision_config`` is read from the mmproj's ``clip.vision.*`` metadata.
    ``mm_tensor_names`` (the mmproj's tensor key set) lets the config reflect
    optional tensors that carry no metadata flag - e.g. gemma-4 vision
    standardization, present only on the larger (31B) SigLIP encoder.
    ``mm_shapes`` (the mmproj's tensor->shape map) supplies the dims some
    families record only in their tensors - e.g. Muse Glimmer's position grid.
    """
    text_config = synthesize_config(llm_meta, llm_shapes)
    names = mm_tensor_names or set()

    if model_type == "muse_glimmer":
        return _synthesize_muse_glimmer_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)

    if model_type == "muse_spark":
        return _synthesize_muse_spark_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)

    if model_type == "glm5_next":
        return _synthesize_glm5next_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)

    if model_type in ("minicpmv4_6", "minicpmv4_7"):
        return _synthesize_minicpmv_vlm_config(
            text_config, mm_meta, model_type, llm_meta, mm_shapes, names)

    if model_type in LFM3_VLM_TYPES:
        return _synthesize_lfm3_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes, model_type)

    if model_type == "nemotron_h_omni":
        return _synthesize_nemotron_omni_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)

    if model_type == "nemotron_h_transcribe":
        return _synthesize_nemotron_transcribe_vlm_config(
            text_config, mm_meta, llm_meta)

    if model_type == MINIMAX_M3_VISION:
        return _synthesize_minimax_m3_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)

    if model_type == "deepseek_v4_vl":
        return _synthesize_deepseek4v_vlm_config(text_config, mm_meta, llm_meta)

    if model_type == "deepseek_v41_vl":
        return _synthesize_deepseek41v_vlm_config(
            text_config, mm_meta, llm_meta)

    if model_type in (HY4FLASH_VISION, HY4_VISION):
        if model_type == HY4_VISION and not text_config.get("rope_sections"):
            raise ValueError(
                "hy_v4_vl: the text GGUF carries no rope.dimension_sections, "
                "so image positions are unknown; use the VL text GGUF")
        return _synthesize_hy4flash_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes, model_type)

    if model_type == INKLING2_VISION:
        return _synthesize_inkling2_vlm_config(
            text_config, mm_meta, llm_meta, mm_shapes)

    if model_type == "gemma4":
        standardize = "v.std_scale" in names and "v.std_bias" in names
        return _synthesize_gemma4_vlm_config(
            text_config, mm_meta, standardize=standardize)
    if model_type == "gemma4_unified":
        return _synthesize_gemma4_unified_vlm_config(text_config, mm_meta)
    if model_type in ("qwen3_5", "qwen3_5_moe", "qwen4_exp", "sensenova_loop"):
        return _synthesize_qwen35_vlm_config(
            text_config, mm_meta, model_type, llm_meta)
    if model_type == "qwen3_vl":
        return _synthesize_qwen3vl_vlm_config(text_config, mm_meta, llm_meta)
    if model_type == "qwen3_omni_moe":
        return _synthesize_qwen3_omni_config(text_config, mm_meta, llm_meta)
    if model_type == "pixtral":
        return _synthesize_pixtral_vlm_config(text_config, mm_meta, llm_meta)
    if model_type == NEMOCHONK_VISION:
        return _synthesize_nemochonk_vlm_config(
            text_config, mm_meta, llm_meta, names)
    if model_type == "kimi_k25":
        return _synthesize_kimi_k25_vlm_config(text_config, mm_meta, llm_meta)
    if model_type != "llava":
        raise UnsupportedVLMError(
            f"config synth not implemented for model_type {model_type!r}")

    vision_config: dict = {
        "model_type": "clip_vision_model",
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "hidden_size": _mm_int(mm_meta, "clip.vision.embedding_length"),
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_attention_heads": _mm_int(mm_meta, "clip.vision.attention.head_count"),
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "num_channels": 3,
    }
    proj_dim = _mm(mm_meta, "clip.vision.projection_dim")
    if proj_dim is not None:
        vision_config["projection_dim"] = int(proj_dim)
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["layer_norm_eps"] = float(eps)

    return {
        "model_type": "llava",
        "text_config": text_config,
        "vision_config": vision_config,
        "image_token_index": 32000,
        "vision_feature_select_strategy": "default",
        # llama.cpp's CLIP conversion drops CLIP-L's unused 24th block, so the
        # mmproj carries block_count (=23) blocks; clip.cpp runs *all* of them
        # (`il < n_layer`) and feeds the projector the final block's output,
        # with no post-layernorm (the file ships none). mlx-vlm collects
        # hidden states as (embeddings, after-block-0, ..., after-block-22), so
        # that same final feature is hidden_states[-1] when block_count blocks
        # are built. (HF's stock -2 assumes the full 24-block tower; we build 23.)
        "vision_feature_layer": -1,
        "vocab_size": int(text_config.get("vocab_size", 32000)),
    }


# Whether Gemma-4 image tokens attend to the whole image, keyed as
# llama.cpp's mtmd keys it: always under the gemma4uv projector (the 12B),
# and under gemma4v unless the text width is 1536 (E2B) or 2560 (E4B). The
# GGUFs carry no key for the setting, and the rule agrees with the HF
# config of every published checkpoint. A text-only load has no image
# tokens and gets no key.
_GEMMA4_CAUSAL_IMAGE_WIDTHS = frozenset({1536, 2560})


def _gemma4_image_attention(text_config: dict, mm_meta: dict) -> None:
    """Set ``use_bidirectional_attention`` on a Gemma-4 text config from the
    vision projector type and the text width."""
    proj = (_mm(mm_meta, "clip.vision.projector_type")
            or mm_meta.get("clip.projector_type"))
    if proj == "gemma4uv":
        text_config["use_bidirectional_attention"] = "vision"
    elif proj == "gemma4v":
        causal = text_config["hidden_size"] in _GEMMA4_CAUSAL_IMAGE_WIDTHS
        text_config["use_bidirectional_attention"] = (
            None if causal else "vision")


def gemma4_vision_config(mm_meta: dict, *, standardize: bool = False) -> dict:
    """The Gemma 4 vision tower config from an mmproj's ``clip.vision.*``
    metadata. ``use_clipped_linears`` is False (the vision clip scalars are
    dropped). ``standardize`` enables the post-pooler ``(h - std_bias) *
    std_scale`` step, for an mmproj that ships ``v.std_scale``/``v.std_bias``
    (the 31B SigLIP encoder; E4B omits both)."""
    head_count = _mm_int(mm_meta, "clip.vision.attention.head_count")
    hidden = _mm_int(mm_meta, "clip.vision.embedding_length")
    # SigLIP vision is MHA, so kv-heads == q-heads unless the GGUF says otherwise.
    # mlx-vlm's VisionConfig.num_key_value_heads default (12) only happens to fit
    # E4B's 12-head encoder; the 31B's 16-head encoder needs it set explicitly or
    # k/v_proj come out GQA-sized (12*head_dim) and the load shape-mismatches.
    kv_heads = _mm(mm_meta, "clip.vision.attention.head_count_kv")
    vision_config: dict = {
        "model_type": "gemma4_vision",
        "hidden_size": hidden,
        "intermediate_size": _mm_int(mm_meta, "clip.vision.feed_forward_length"),
        "num_hidden_layers": _mm_int(mm_meta, "clip.vision.block_count"),
        "num_attention_heads": head_count,
        "num_key_value_heads": int(kv_heads) if kv_heads is not None else head_count,
        "head_dim": hidden // head_count,
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
        "image_size": _mm_int(mm_meta, "clip.vision.image_size"),
        "use_clipped_linears": False,
        "standardize": standardize,
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)
    return vision_config


def gemma4_audio_config(mm_meta: dict) -> dict | None:
    """The Gemma 4 audio tower config from an mmproj's ``clip.audio.*``
    metadata, or None when the mmproj has no audio encoder. Audio uses
    ``use_clipped_linears`` True (its clip scalars are real bounds the real
    model applies)."""
    if not mm_meta.get("clip.has_audio_encoder"):
        return None
    return {
        "hidden_size": _mm_int(mm_meta, "clip.audio.embedding_length"),
        "num_hidden_layers": _mm_int(mm_meta, "clip.audio.block_count"),
        "num_attention_heads": _mm_int(mm_meta, "clip.audio.attention.head_count"),
        # llama.cpp hardcodes 1e-6 for every gemma4a model (clip.cpp), ignoring
        # the GGUF's clip.audio.attention.layer_norm_epsilon (1e-5 here); match.
        "rms_norm_eps": 1e-6,
        # The per-block projections that ship clip scalars are ClippableLinear
        # in the real model; clamp them (faithful to HF / llama.cpp build_mm).
        "use_clipped_linears": True,
        # Conformer output-projection width: a gemma4a arch constant, not GGUF
        # metadata (``a.pre_encode.out`` is [1536, hidden]).
        "output_proj_dims": 1536,
    }


def _synthesize_gemma4_vlm_config(
    text_config: dict, mm_meta: dict, *, standardize: bool = False
) -> dict:
    """gemma-4 omni config: existing gemma4 text synth + a vision tower from the
    mmproj's ``clip.vision.*`` metadata, plus an audio tower from ``clip.audio.*``
    when the mmproj carries one (``clip.has_audio_encoder``). Token ids fall to
    the gemma-4 defaults; the processor drives soft-token expansion."""
    vision_config = gemma4_vision_config(mm_meta, standardize=standardize)
    audio_config = gemma4_audio_config(mm_meta)
    _gemma4_image_attention(text_config, mm_meta)
    return {
        "model_type": "gemma4",
        "text_config": text_config,
        "vision_config": vision_config,
        "audio_config": audio_config,
        "vocab_size": int(text_config.get("vocab_size", 262144)),
    }


def _synthesize_gemma4_unified_vlm_config(text_config: dict, mm_meta: dict) -> dict:
    """gemma-4 unified (12B) config: the gemma4 text synth + an encoder-free
    vision embedder + a bare audio projection.

    The towers carry no encoder (``block_count`` 0), so the config only needs the
    projection widths the GGUF exposes - ``mm_embed_dim`` (the patch-dense output)
    and ``output_proj_dims`` (the soft-token feature width fed to the projector).
    The remaining geometry (``model_patch_size`` 48, ``pooling_kernel_size`` 3,
    ``mm_posemb_size`` 1120, ``num_soft_tokens`` 280) and the whole audio shape
    (raw-waveform ``audio_samples_per_token`` 640 -> ``output_proj_dims`` 640) are
    gemma-4-unified arch constants, not GGUF metadata; mlx-vlm's VisionConfig /
    AudioConfig defaults supply them. The text tower reuses the gemma4 synth (the
    12B's hparams - 48 layers, kv-shared 0, k==v full-attn - come straight from
    its GGUF and match the unified TextConfig defaults)."""
    text_config = dict(text_config)
    text_config["model_type"] = "gemma4_unified_text"
    _gemma4_image_attention(text_config, mm_meta)

    mm_embed = _mm_int(mm_meta, "clip.vision.embedding_length")
    proj_dim = _mm(mm_meta, "clip.vision.projection_dim")
    vision_config: dict = {
        "model_type": "gemma4_unified_vision",
        "mm_embed_dim": mm_embed,
        "output_proj_dims": int(proj_dim) if proj_dim is not None else mm_embed,
        "patch_size": _mm_int(mm_meta, "clip.vision.patch_size"),
    }
    eps = _mm(mm_meta, "clip.vision.attention.layer_norm_epsilon")
    if eps is not None:
        vision_config["rms_norm_eps"] = float(eps)

    # Audio is a single raw-waveform projection (no Conformer). Its input width
    # (640 samples/token) is an arch constant carried only by the AudioConfig
    # default - the GGUF's clip.audio.embedding_length is the *output* (text)
    # dim, not the projection input - so emit a minimal config and let the
    # default output_proj_dims=640 stand.
    audio_config: dict[str, Any] | None = None
    if mm_meta.get("clip.has_audio_encoder"):
        audio_config = {"model_type": "gemma4_unified_audio"}
        a_eps = _mm(mm_meta, "clip.audio.attention.layer_norm_epsilon")
        if a_eps is not None:
            audio_config["rms_norm_eps"] = float(a_eps)

    return {
        "model_type": "gemma4_unified",
        "text_config": text_config,
        "vision_config": vision_config,
        "audio_config": audio_config,
        "vocab_size": int(text_config.get("vocab_size", 262144)),
    }


# Build the mlx-vlm Model (bypassing mlx-vlm's nn.quantize)

# VLM model types gmlx owns (gmlx.models.owned), with the modules whose
# ensure_registered registers the cache classes and the tool parser the
# model needs.
_OWNED_VLM_REGISTRARS = {
    "muse_glimmer": ("gmlx.models.muse_glimmer.tools",),
    # Muse Spark calls tools in the same ATEM format.
    "muse_spark": ("gmlx.models.muse_glimmer.tools",),
    "qwen4_exp": ("gmlx.models.qwen4_exp.vlm_model",),
    "glm5_next": ("gmlx.models.glm5_next.vlm_model",),
    "deepseek_v4_vl": ("gmlx.models.deepseek_v4.vlm_model",),
    "deepseek_v41_vl": ("gmlx.models.deepseek_v41.vlm_model",),
    HY4FLASH_VISION: ("gmlx.models.hy_v4_flash.vlm_model",),
    HY4_VISION: ("gmlx.models.hy_v4.vlm_model",),
    INKLING2_VISION: ("gmlx.models.inkling2.vlm_model",),
    MINIMAX_M3_VISION: ("gmlx.models.minimax_m3",),
    NEMOCHONK_VISION: ("gmlx.models.nemochonk.model",),
}


def register_owned_vlm_model(model_type: str) -> None:
    """Register the cache classes and the tool parser of a VLM model type
    gmlx owns, before its build. ``get_model_and_args`` resolves the type
    to the gmlx module itself."""
    for name in _OWNED_VLM_REGISTRARS.get(model_type, ()):
        importlib.import_module(name).ensure_registered()


# Gemma-4 VLMs name their image and video ids on the container config
# only. The server builds the batch engine on the language model, so
# mlx-vlm's APC media guard reads the text config, finds no media ids, and
# can restore a cached prefix that ends inside an image. When the text
# config sets use_bidirectional_attention to "vision", the rest of that
# image then prefills against a causal mask, and the logits differ from a
# cold prefill. With causal attention they match, so the guard stays blind
# and such prefixes stay reusable, as on other causal VLMs.
_GEMMA4_VLM_TYPES = frozenset({"gemma4", "gemma4_unified"})


def _mirror_media_token_ids(model, model_type: str) -> None:
    """Copy the container's media ids onto the text config as
    ``media_token_ids``, which ``gmlx.cache.apc_media`` folds into the
    guard, when the text config turns on bidirectional image attention.
    The gemma-4 attention masks read that setting from the same config,
    and the spec target swapped in later is built from it too."""
    if model_type not in _GEMMA4_VLM_TYPES:
        return
    text = model.config.text_config
    if getattr(text, "use_bidirectional_attention", None) != "vision":
        return
    from gmlx._vendor.mlx_vlm.apc import multimodal_token_ids_from_config

    ids = sorted(multimodal_token_ids_from_config(model.config))
    configs = {id(c): c for c in (text, model.language_model.config)}
    for config in configs.values():
        config.media_token_ids = list(ids)


def build_vlm_model(config_dict: dict):
    """Instantiate the mlx-vlm ``Model`` for ``config_dict['model_type']``.

    Mirrors mlx-vlm's own ``utils.load_model`` (``get_model_and_args`` +
    ``ModelConfig.from_dict`` + ``update_module_configs``) but stops before its
    ``nn.quantize`` - exactly as the text path bypasses mlx-lm's. A model
    type gmlx owns builds the gmlx class. The copied gemma4 and
    gemma4_unified packages hold the owned language model and unified
    container, which their language and container paths are aliases of.
    """
    from gmlx._vendor.mlx_vlm.utils import get_model_and_args, update_module_configs

    register_owned_vlm_model(config_dict["model_type"])
    module, _model_type = get_model_and_args(config_dict)
    cfg = module.ModelConfig.from_dict(config_dict)
    cfg = update_module_configs(
        cfg, module, config_dict, ["text", "vision", "projector", "audio"])
    model = module.Model(cfg)
    _mirror_media_token_ids(model, config_dict["model_type"])
    return model, config_dict


# GGUF-only processor synthesis (image processor + tokenizer + chat template)

def _synthesize_vlm_processor(model_type: str, tokenizer, mm_meta: dict,
                              config: dict | None = None):
    """Build an mlx-vlm processor from the GGUFs alone - no HF download.

    Pixel-preprocessing params come straight from the mmproj's ``clip.vision.*``
    metadata; the few values llama.cpp keeps as arch constants rather than GGUF
    fields (the pooling factor + soft-token cap, ported from mtmd's gemma4v case)
    are supplied here. The marker tokens + chat template ride on ``tokenizer``,
    which was itself synthesized from the LLM GGUF. The result drives the same
    ``mlx_vlm.generate`` path an HF-built processor would.
    """
    if model_type == "gemma4_unified":
        return _attach_streaming_helpers(
            _synthesize_gemma4_unified_processor(tokenizer, mm_meta), tokenizer)
    if model_type in ("qwen3_5", "qwen3_5_moe", "sensenova_loop"):
        return _synthesize_qwen35_processor(tokenizer, mm_meta)
    if model_type == "qwen3_vl":
        return _synthesize_qwen35_processor(
            tokenizer, mm_meta, min_image_tokens=_QWEN3VL_MIN_IMAGE_TOKENS)
    if model_type == "qwen4_exp":
        return _synthesize_qwen35_processor(tokenizer, mm_meta)
    if model_type == "qwen3_omni_moe":
        return _synthesize_qwen3_omni_processor(tokenizer, mm_meta)
    if model_type in ("pixtral", NEMOCHONK_VISION):
        return _synthesize_pixtral_processor(tokenizer, mm_meta)
    if model_type == "muse_glimmer":
        return _synthesize_muse_glimmer_processor(tokenizer, mm_meta)
    if model_type == "muse_spark":
        return _synthesize_muse_glimmer_processor(
            tokenizer, mm_meta,
            audio=bool(mm_meta.get("clip.has_audio_encoder")),
            video=False)
    if model_type == "glm5_next":
        return _synthesize_glm5next_processor(tokenizer, mm_meta)
    if model_type in ("minicpmv4_6", "minicpmv4_7"):
        return _synthesize_minicpmv_processor(tokenizer, mm_meta)
    if model_type in LFM3_VLM_TYPES:
        return _synthesize_lfm3_processor(tokenizer, mm_meta, model_type)
    if model_type == "nemotron_h_omni":
        return _synthesize_nemotron_omni_processor(tokenizer, mm_meta)
    if model_type == "nemotron_h_transcribe":
        return _synthesize_nemotron_transcribe_processor(tokenizer)
    if model_type == MINIMAX_M3_VISION:
        return _synthesize_minimax_m3_processor(tokenizer, mm_meta)
    if model_type == "deepseek_v4_vl":
        return _synthesize_deepseek4v_processor(tokenizer, mm_meta, config or {})
    if model_type == "deepseek_v41_vl":
        return _synthesize_deepseek41v_processor(
            tokenizer, mm_meta, config or {})
    if model_type in (HY4FLASH_VISION, HY4_VISION):
        return _synthesize_hy4flash_processor(
            tokenizer, mm_meta, config or {})
    if model_type == INKLING2_VISION:
        return _synthesize_inkling2_processor(tokenizer, mm_meta)
    if model_type == "kimi_k25":
        return _synthesize_kimi_k25_processor(tokenizer, mm_meta)
    if model_type != "gemma4":
        raise UnsupportedVLMError(
            f"processor synth not implemented for model_type {model_type!r}")

    from gmlx._vendor.mlx_vlm.models.gemma4.processing_gemma4 import (
        Gemma4ImageProcessor, Gemma4Processor,
    )

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    image_size = _mm_int(mm_meta, "clip.vision.image_size")
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.0, 0.0, 0.0]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [1.0, 1.0, 1.0]
    # gemma-4 normalizes with mean 0 / std 1 (i.e. plain /255 rescale) - when the
    # GGUF carries exactly that, normalize is a no-op, matching llama.cpp's
    # img_u8_to_f32(mean=[0,0,0], std=[1,1,1]).
    do_normalize = (any(m != 0.0 for m in image_mean)
                    or any(s != 1.0 for s in image_std))

    # Arch constants ported from llama.cpp mtmd (clip.cpp gemma4v hparams):
    # n_merge=3 pooling, set_limit_image_tokens(., 280). Not GGUF metadata.
    # Note parity footgun: mlx-vlm's Gemma4ImageProcessor resize is hardcoded
    # BICUBIC, whereas llama.cpp gemma4v uses BILINEAR - a pixel-level
    # divergence to watch if greedy caption tokens drift.
    pooling_kernel_size = 3
    max_soft_tokens = 280

    image_processor = Gemma4ImageProcessor(
        size={"height": image_size, "width": image_size},
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=do_normalize,
        image_mean=image_mean,
        image_std=image_std,
        patch_size=patch_size,
        max_soft_tokens=max_soft_tokens,
        pooling_kernel_size=pooling_kernel_size,
    )

    # Audio: a gemma-4 omni mmproj carries a Conformer audio tower. The mel
    # frontend params are gemma4a arch constants (only the mel-bin count is in the
    # GGUF, as clip.audio.num_mel_bins); audio_seq_length (750) / audio_ms_per_token
    # (40) are likewise arch constants the Gemma4Processor uses to expand the audio
    # placeholder by waveform duration.
    feature_extractor = None
    audio_seq_length = 750
    if mm_meta.get("clip.has_audio_encoder"):
        from gmlx._vendor.mlx_vlm.models.gemma4.audio_feature_extractor import (
            Gemma4AudioFeatureExtractor,
        )
        feature_extractor = Gemma4AudioFeatureExtractor(
            feature_size=_mm_int(mm_meta, "clip.audio.num_mel_bins"))

    processor = Gemma4Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None),
        image_seq_length=max_soft_tokens,
        audio_seq_length=audio_seq_length,
        feature_extractor=feature_extractor,
    )

    return _attach_streaming_helpers(processor, tokenizer)


def _attach_streaming_helpers(processor, tokenizer):
    """Attach the streaming detokenizer + stopping criteria mlx_vlm.generate
    needs (mlx-vlm's ``load_processor`` adds these on the HF path). EOS ids -
    incl. the inferred turn-end - ride on the GGUF tokenizer;
    ``NaiveStreamingDetokenizer`` is mlx-vlm's universal default."""
    from gmlx._vendor.mlx_vlm.tokenizer_utils import NaiveStreamingDetokenizer
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    eos_ids = getattr(tokenizer, "_gguf_eos_token_ids", None)
    if not eos_ids:
        eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    # transformers' SpecialTokensMixin intercepts attribute names ending in
    # `_token(_id|_ids)` and rejects non-string values, so set the list via the
    # base setter (StoppingCriteria.reset reads tokenizer.eos_token_ids).
    object.__setattr__(tokenizer, "eos_token_ids", eos_ids)
    processor.detokenizer = NaiveStreamingDetokenizer(tokenizer)
    tokenizer.stopping_criteria = StoppingCriteria(eos_ids, tokenizer)
    return processor


def _synthesize_gemma4_unified_processor(tokenizer, mm_meta: dict):
    """Build the gemma-4 unified (12B) processor from the GGUFs alone.

    The image processor patchifies into ``model_patch_size^2 * 3`` vectors fed
    straight to the patch-dense Linear (no CLIP tower grid); audio is a
    raw-waveform feature extractor (no mel frontend), 640 samples/token. Only
    ``patch_size`` comes from the GGUF; the pooling factor (3), soft-token count
    (280), SigLIP pixel normalization, and audio timing (640 samples = 40
    ms/token, 750-token cap) are gemma-4-unified arch constants.
    ``model_patch_size`` is derived inside the processor as
    ``patch_size * pooling_kernel_size`` (= 48).

    Pixel normalization is effectively a free choice here, unlike the E-series.
    The embedder's *first* op is ``patch_ln1``, a LayerNorm over the patch vector,
    and a LayerNorm is invariant to any global affine ``(x - m)/s`` on its input:
    the offset ``m`` cancels in ``z - mean(z)`` and the scale ``s`` cancels in the
    variance, surviving only through a negligible ``eps*s^2`` term (~1e-7 at eps
    1e-6). So mean = std = 0.5 (the SigLIP [-1, 1] convention gemma-4 vision uses)
    and the GGUF's ``clip.vision.image_mean/std`` = [0]/[1] placeholders produce
    the same embedder output to ~1e-6. We keep mean = std = 0.5 to stay faithful
    to the documented gemma-4 preprocessing; parity does not depend on it.
    """
    from gmlx._vendor.mlx_vlm.models.gemma4_unified.processing_gemma4_unified import (
        Gemma4UnifiedAudioFeatureExtractor, Gemma4UnifiedImageProcessor,
        Gemma4UnifiedProcessor,
    )

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    image_size = _mm_int(mm_meta, "clip.vision.image_size")
    pooling_kernel_size = 3
    num_soft_tokens = 280

    image_processor = Gemma4UnifiedImageProcessor(
        size={"height": image_size, "width": image_size},
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        patch_size=patch_size,
        pooling_kernel_size=pooling_kernel_size,
        num_soft_tokens=num_soft_tokens,
    )

    feature_extractor = None
    if mm_meta.get("clip.has_audio_encoder"):
        feature_extractor = Gemma4UnifiedAudioFeatureExtractor()

    return Gemma4UnifiedProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None),
        image_seq_length=num_soft_tokens,
        audio_seq_length=750,
        audio_ms_per_token=40,
        feature_extractor=feature_extractor,
    )


# The smallest image Qwen3-VL's own preprocessor_config.json allows, in image
# tokens: shortest_edge 65536 pixels at 1024 pixels per token.
_QWEN3VL_MIN_IMAGE_TOKENS = 64


def _synthesize_qwen35_processor(tokenizer, mm_meta: dict, *,
                                 min_image_tokens: int = 8):
    """Build the Qwen3.6 (qwen3_5 / qwen3_5_moe) processor from the GGUFs alone.

    Qwen3-VL preprocessing is dynamic-resolution: ``smart_resize`` rescales each
    image so its patch count lands in ``[min_pixels, max_pixels]`` with both sides
    a multiple of ``patch_size * spatial_merge_size``, then patchifies into
    ``C * temporal_patch_size * patch_size^2`` vectors plus an ``image_grid_thw``
    the merger + text M-RoPE consume. ``patch_size``, ``spatial_merge_size`` and
    the SigLIP-style ``image_mean``/``image_std`` come from the mmproj metadata;
    ``temporal_patch_size`` (2, the dual-conv stack) is an arch constant. The
    pixel bounds are not in the GGUF - they are llama.cpp's qwen3vl
    ``set_limit_image_tokens(8, 4096)`` (clip.cpp): ``min/max_pixels`` = that
    token count times the per-token patch area ``(patch * merge)^2``, giving 8192
    / 4194304 here. The marker token ids (``<|image_pad|>``/``<|vision_start|>``/
    ``<|vision_end|>``) are resolved by ``Qwen3VLProcessor`` itself via the
    tokenizer's ``convert_tokens_to_ids`` (they live in the GGUF vocab as control
    tokens), so nothing extra rides on the tokenizer.

    ``min_image_tokens`` is the lower bound. Qwen3-VL passes the 64 tokens of
    its own preprocessor_config.json, where llama.cpp resizes down to 8, so a
    small image is resized as the model was trained to see it. That file also
    allows 16384 tokens. The upper bound stays at 4096 for every model here:
    the tower attends over four patches per image token, so 16384 tokens is
    one attention over 65536 patches."""
    from gmlx._vendor.mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
        Qwen3VLImageProcessor, Qwen3VLProcessor,
    )

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    merge_size = _mm_int(mm_meta, "clip.vision.spatial_merge_size")
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.5, 0.5, 0.5]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [0.5, 0.5, 0.5]
    # llama.cpp clip.cpp PROJECTOR_TYPE_QWEN3VL: set_limit_image_tokens(8, 4096),
    # patch_area = (patch_size * spatial_merge_size)^2. Temporal patch is the
    # dual-conv stack (constant 2), not GGUF metadata.
    temporal_patch_size = 2
    patch_area = (patch_size * merge_size) ** 2
    min_pixels = min_image_tokens * patch_area
    max_pixels = 4096 * patch_area

    image_processor = Qwen3VLImageProcessor(
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=image_mean,
        image_std=image_std,
    )

    processor = Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=None,
        chat_template=getattr(tokenizer, "chat_template", None),
    )

    return _attach_streaming_helpers(processor, tokenizer)


class _OmniStubVideoProcessor(_BaseVideoProcessor):
    """Minimal ``BaseVideoProcessor`` carrying only the geometry the Qwen3-Omni
    processor reads (``merge_size`` always; ``temporal_patch_size`` only in the
    video branch). The real Qwen3VLVideoProcessor needs torch/torchvision; this
    stand-in lets the GGUF-only image path build without them. We subclass the
    *top-level* ``transformers.BaseVideoProcessor`` (the torchvision dummy when
    those backends are absent, the real class otherwise) so the processor's
    ``isinstance`` type-check passes either way; its ``__init__`` is bypassed
    (the dummy's would raise ``requires_backends``; the real one pulls in
    torch-backed transforms we never run)."""

    def __init__(self, merge_size: int, temporal_patch_size: int):
        self.merge_size = merge_size
        self.temporal_patch_size = temporal_patch_size


def _synthesize_qwen3_omni_processor(tokenizer, mm_meta: dict):
    """Build the Qwen3-Omni processor from the GGUFs alone - no HF download.

    The image side is Qwen3-VL's dynamic-resolution pipeline (``smart_resize`` +
    ``image_grid_thw``), identical to qwen3_5. The omni processor reads
    ``video_processor.merge_size`` unconditionally (even with no video) and
    type-checks it as a ``BaseVideoProcessor``, so a tiny stub carrying just the
    merge / temporal-patch sizes stands in (the real Qwen3VLVideoProcessor needs
    torch). The seven multimodal marker token *strings* the processor pulls off
    the tokenizer (``image_token``/``audio_token``/``video_token`` + the
    vision/audio BOS/EOS) are set here from the GGUF vocab.

    Audio is a qwen3a Conformer fed Whisper-style log-mel features. Only the
    mel-bin count (128) is GGUF metadata; the rest of the frontend (16 kHz,
    25 ms / 10 ms window/hop = n_fft 400 / hop 160) are Qwen3-Omni arch
    constants. Audio-preprocessing parity is pending GPU validation; the image
    path is the validated deliverable."""
    from gmlx._vendor.mlx_vlm.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
        Qwen3OmniMoeProcessor,
    )
    from gmlx._vendor.mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    merge_size = _mm_int(mm_meta, "clip.vision.spatial_merge_size")
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.5, 0.5, 0.5]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [0.5, 0.5, 0.5]
    temporal_patch_size = 2
    patch_area = (patch_size * merge_size) ** 2
    min_pixels = 8 * patch_area
    max_pixels = 4096 * patch_area

    image_processor = Qwen3VLImageProcessor(
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=image_mean,
        image_std=image_std,
    )

    # The marker token strings ride on the tokenizer (the processor reads them
    # directly). object.__setattr__ bypasses SpecialTokensMixin's `_token`-suffix
    # interception (these are plain placeholder strings, not registered specials).
    for attr, tok in (("image_token", "<|image_pad|>"),
                      ("audio_token", "<|audio_pad|>"),
                      ("video_token", "<|video_pad|>"),
                      ("vision_bos_token", "<|vision_start|>"),
                      ("vision_eos_token", "<|vision_end|>"),
                      ("audio_bos_token", "<|audio_start|>"),
                      ("audio_eos_token", "<|audio_end|>")):
        object.__setattr__(tokenizer, attr, tok)

    feature_extractor = None
    if mm_meta.get("clip.has_audio_encoder"):
        from transformers import WhisperFeatureExtractor
        feature_extractor = WhisperFeatureExtractor(
            feature_size=_mm_int(mm_meta, "clip.audio.num_mel_bins"),
            sampling_rate=16000, hop_length=160, n_fft=400, padding_value=0.0)

    processor = Qwen3OmniMoeProcessor(
        image_processor=image_processor,
        video_processor=_OmniStubVideoProcessor(merge_size, temporal_patch_size),
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None),
    )

    return _attach_streaming_helpers(processor, tokenizer)


class _PixtralGgufImageProcessor(ImageProcessingMixin):
    """Torch-free Pixtral image preprocessing (numpy + PIL only).

    mlx-vlm's ``PixtralProcessor`` delegates pixel work to ``transformers``'
    ``PixtralImageProcessor``, which imports ``torch`` - absent here. This
    reimplements its preprocessing faithfully: resize so the longest edge <=
    ``longest_edge`` (aspect preserved, floor on the down-scale), align each side
    up to a ``patch_size`` multiple, BICUBIC resample, rescale by 1/255, then
    normalize by ``image_mean``/``image_std``. Output matches the transformers
    processor's contract - ``{"pixel_values": [N, C, H, W], "image_sizes":
    [(H, W), ...]}`` - so mlx-vlm's existing generate plumbing consumes it
    unchanged. (PIL BICUBIC != torchvision BICUBIC exactly; a sub-pixel resample
    difference that can perturb greedy tokens but not constrained-answer parity.)

    Subclasses ``transformers.ImageProcessingMixin`` (not ``BaseImageProcessor``)
    so ``ProcessorMixin``'s argument type-check accepts it, while staying *out* of
    mlx-vlm ``prepare_inputs``' simple single-soft-token branch (that gate keys off
    mlx-vlm's own unrelated ``BaseImageProcessor``) - Pixtral needs the ``[IMG]``
    grid-expansion path instead.
    """

    model_input_names = ["pixel_values", "image_sizes"]

    def __init__(
        self,
        image_mean,
        image_std,
        longest_edge=1024,
        patch_size=16,
        spatial_merge_size=1,
        resize_algo="pil_bicubic",
    ):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.longest_edge = int(longest_edge)
        self.patch_size = int(patch_size)
        self.spatial_merge_size = max(1, int(spatial_merge_size))
        self.align_size = self.patch_size * self.spatial_merge_size
        self.resize_algo = str(resize_algo)
        self.size = {"longest_edge": self.longest_edge}

    def _target_hw(self, h: int, w: int) -> tuple[int, int]:
        import math
        import numpy as np

        if self.resize_algo == "bicubic_opencv":
            # Matches mtmd_image_preprocessor_longest_edge::get_target_size
            # with image_round_half_even=true (llama.cpp mtmd-image.cpp).
            ratio = float(max(w, h)) / float(self.longest_edge)
            if ratio > 1.0:
                w = max(1, int(round(w / ratio)))
                h = max(1, int(round(h / ratio)))
            eff = min(self.longest_edge, max(w, h))
            scale = min(
                np.float32(eff) / np.float32(w),
                np.float32(eff) / np.float32(h),
            )
            f = self.align_size
            f32 = np.float32(f)
            w_out = int(math.ceil(float(np.float32(w) * scale / f32))) * f
            h_out = int(math.ceil(float(np.float32(h) * scale / f32))) * f
            return h_out, w_out

        ratio = max(h / self.longest_edge, w / self.longest_edge)
        if ratio > 1:
            h = int(math.floor(h / ratio))
            w = int(math.floor(w / ratio))
        p = self.align_size
        nh = (h - 1) // p + 1
        nw = (w - 1) // p + 1
        return nh * p, nw * p

    @staticmethod
    def _resize_bicubic_opencv_u8(arr_u8, h_out: int, w_out: int):
        """Vectorized cv2.INTER_CUBIC on uint8 RGB pixels -> float32 in /255 scale.

        Matches mtmd_image_f32::resize_bicubic_opencv (llama.cpp mtmd-image.cpp):
        Keys cubic filter with a = -0.75, no antialiasing, no [0, 1] clipping.
        """
        import numpy as np

        h_in, w_in, _ = arr_u8.shape
        if h_in == h_out and w_in == w_out:
            return arr_u8.astype(np.float32) / np.float32(255.0)

        def _filters(n_in: int, n_out: int):
            scale = float(n_in) / float(n_out)
            i = np.arange(n_out, dtype=np.float64)
            pos = ((i + 0.5) * scale - 0.5).astype(np.float32)
            base = np.floor(pos).astype(np.int32)
            x = (pos - base.astype(np.float32)).astype(np.float32)
            y = (np.float32(1.0) - x).astype(np.float32)
            a = np.float32(-0.75)
            w0 = (a * x * y * y).astype(np.float32)
            w1 = (((a + np.float32(2.0)) * x - (a + np.float32(3.0))) * x * x + np.float32(1.0)).astype(np.float32)
            w2 = (((a + np.float32(2.0)) * y - (a + np.float32(3.0))) * y * y + np.float32(1.0)).astype(np.float32)
            w3 = (np.float32(1.0) - w0 - w1 - w2).astype(np.float32)
            offsets = np.array([-1, 0, 1, 2], dtype=np.int32)
            idx = np.clip(base[:, None] + offsets[None, :], 0, n_in - 1)
            w = np.stack([w0, w1, w2, w3], axis=-1)
            return idx, w

        col_idx, col_w = _filters(w_in, w_out)
        row_idx, row_w = _filters(h_in, h_out)
        src = arr_u8.astype(np.float32)
        horiz = src[:, col_idx[:, 0], :] * col_w[None, :, 0:1]
        for t in range(1, 4):
            horiz += src[:, col_idx[:, t], :] * col_w[None, :, t : t + 1]
        del src
        out = horiz[row_idx[:, 0], :, :] * row_w[:, 0, None, None]
        for t in range(1, 4):
            out += horiz[row_idx[:, t], :, :] * row_w[:, t, None, None]
        out /= np.float32(255.0)
        return out

    def _one(self, img):
        import numpy as np
        from PIL import Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        h_out, w_out = self._target_hw(img.height, img.width)
        if self.resize_algo == "bicubic_opencv":
            arr_u8 = np.asarray(img, dtype=np.uint8)
            arr = self._resize_bicubic_opencv_u8(arr_u8, h_out, w_out)
        else:
            img = img.resize((w_out, h_out), Image.Resampling.BICUBIC)  # PIL: (W, H)
            arr = np.asarray(img, dtype=np.float32) / 255.0             # [H, W, C]
        mean = np.array(self.image_mean, dtype=np.float32)
        std = np.array(self.image_std, dtype=np.float32)
        arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1)), (h_out, w_out)          # [C, H, W]

    @staticmethod
    def _flatten(images):
        flat = []
        stack = list(images) if isinstance(images, (list, tuple)) else [images]
        for it in stack:
            if isinstance(it, (list, tuple)):
                flat.extend(_PixtralGgufImageProcessor._flatten(it))
            else:
                flat.append(it)
        return flat

    def __call__(self, images, **kwargs):
        import numpy as np
        flat = self._flatten(images)
        processed, sizes = [], []
        for img in flat:
            chw, hw = self._one(img)
            processed.append(chw)
            sizes.append(hw)
        max_h = max(s[0] for s in sizes)
        max_w = max(s[1] for s in sizes)
        padded = np.zeros((len(processed), 3, max_h, max_w), dtype=np.float32)
        for i, (chw, (h, w)) in enumerate(zip(processed, sizes)):
            padded[i, :, :h, :w] = chw
        return {"pixel_values": padded, "image_sizes": sizes}


def _synthesize_pixtral_processor(tokenizer, mm_meta: dict):
    """Build the Pixtral processor from the GGUFs alone - no HF download.

    Wraps mlx-vlm's ``PixtralProcessor`` (it owns the ``[IMG]`` grid expansion +
    ``[IMG_BREAK]``/``[IMG_END]`` insertion, keyed off the tokenizer's own token
    ids) around a torch-free image processor. Pixel normalization
    (``image_mean``/``image_std``), ``patch_size`` and ``spatial_merge_size``
    come from the mmproj's ``clip.vision.*`` metadata; ``spatial_merge_size``
    defaults to 1 when omitted. The marker token ids ride on the
    GGUF-synthesized tokenizer."""
    from gmlx._vendor.mlx_vlm.models.pixtral.processing_pixtral import PixtralProcessor

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    longest_edge = int(
        _mm(mm_meta, "clip.vision.preproc_image_size")
        or _mm_int(mm_meta, "clip.vision.image_size")
    )
    merge = max(1, int(_mm(mm_meta, "clip.vision.spatial_merge_size") or 1))
    resize_algo = str(_mm(mm_meta, "clip.vision.image_resize_algo") or "pil_bicubic")
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [
        0.48145466, 0.4578275, 0.40821073]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [
        0.26862954, 0.26130258, 0.27577711]

    image_processor = _PixtralGgufImageProcessor(
        image_mean=image_mean,
        image_std=image_std,
        longest_edge=longest_edge,
        patch_size=patch_size,
        spatial_merge_size=merge,
        resize_algo=resize_algo,
    )

    processor = PixtralProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        patch_size=patch_size,
        spatial_merge_size=merge,
        chat_template=getattr(tokenizer, "chat_template", None),
    )

    return _attach_streaming_helpers(processor, tokenizer)


def _kimi_k25_image_processor(**params):
    """A ``KimiK25ImageProcessor`` whose outputs are evaluated, not lazy.

    The stock processor resizes and patchifies in MLX, thus its outputs are
    lazy graphs on the default stream of the thread that runs it. MLX default
    streams are per-thread, and a thread cannot evaluate a lazy array from a
    different thread. The server preprocesses a request on a caller thread
    and evaluates on the engine thread, so the stock outputs fail there with
    "There is no Stream(gpu, N) in current thread". This subclass evaluates
    the outputs on the thread that builds them. The other supported families
    preprocess in numpy, so they do not need this today, but mlx-vlm has many
    MLX-native processors: give a family like this the same wrapper.
    """
    from gmlx._vendor.mlx_vlm.models.kimi_k25.processing_kimi_k25 import (
        KimiK25ImageProcessor,
    )

    class _Eager(KimiK25ImageProcessor):
        def preprocess(self, images, return_tensors=None, **kwargs):
            out = super().preprocess(
                images, return_tensors=return_tensors, **kwargs)
            mx.eval([v for v in out.values() if isinstance(v, mx.array)])
            return out

    return _Eager(**params)


def _synthesize_kimi_k25_processor(tokenizer, mm_meta: dict):
    """Build the Kimi-K2.5/K2.7 processor from the GGUFs alone - no HF download.

    mlx-vlm's own ``KimiK25Processor`` already does the navit resize/pad/
    patchify in MLX (no torch), thus this function supplies only its
    parameters. ``in_token_limit`` comes from ``image_max_pixels``, which the
    converter writes as ``in_patch_limit * patch_size**2``.
    ``patch_limit_on_one_side`` is an arch constant, and the GGUF has no field
    for it. Its value is 512, the bound of MoonViT's 2-D RoPE table.
    """
    from gmlx._vendor.mlx_vlm.models.kimi_k25.processing_kimi_k25 import (
        KimiK25Processor,
    )

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    merge = int(_mm(mm_meta, "clip.vision.projector.scale_factor") or 2)
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.5, 0.5, 0.5]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [0.5, 0.5, 0.5]
    max_pixels = _mm(mm_meta, "clip.vision.image_max_pixels")
    in_token_limit = (int(max_pixels) // (patch_size ** 2)
                      if max_pixels else 16384)

    image_processor = _kimi_k25_image_processor(
        patch_size=patch_size,
        image_mean=tuple(image_mean),
        image_std=tuple(image_std),
        in_token_limit=in_token_limit,
        merge_kernel_size=[merge, merge],
        patch_limit_on_one_side=512,
    )
    processor = KimiK25Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None),
    )
    return _attach_streaming_helpers(processor, tokenizer)


def _muse_glimmer_target_hw(h: int, w: int, cell: int, cap: int) -> tuple[int, int]:
    import math

    i_nph = h / cell
    i_npw = w / cell
    ratio = (i_npw / i_nph) if i_nph > 0 else 1.0
    if i_nph * i_npw > cap:
        i_nph = math.sqrt(cap / ratio)
        i_npw = i_nph * ratio
    target_ar = h / w
    best = None
    for nph in (math.floor(i_nph), math.ceil(i_nph)):
        for npw in (math.floor(i_npw), math.ceil(i_npw)):
            if nph < 1 or npw < 1 or nph * npw > cap:
                continue
            d = abs(nph / npw - target_ar)
            if best is None or d < best[0] or (
                    d == best[0] and nph * npw > best[1] * best[2]):
                best = (d, nph, npw)
    if best is None:  # nothing fit under the cap: round and clamp
        nph = max(1, math.floor(i_nph + 0.5))
        npw = max(1, math.floor(i_npw + 0.5))
    else:
        _, nph, npw = best
    return nph * cell, npw * cell


class _MuseGlimmerGgufImageProcessor(ImageProcessingMixin):
    """Torch-free Muse Glimmer image preprocessing (numpy + PIL only).

    Ports ``mtmd_image_preprocessor_muse_glimmer`` / ``muse_glimmer_grid_size``
    (llama.cpp ``tools/mtmd/mtmd-image.cpp``), itself a replica of transformers'
    ``get_aspect_ratio_preserving_size``: pick the soft-token grid whose aspect
    ratio is closest to the image's (ties going to the larger grid) under a
    ``max_image_tokens`` cap, then resize straight to ``grid * cell`` pixels.

    The resize is a plain stretch with no padding, and Lanczos-3 - which PIL's
    ``Image.LANCZOS`` matches exactly (llama.cpp says so at mtmd-image.cpp:353),
    unlike the BICUBIC-vs-BILINEAR mismatch that bites the gemma-4 path above.

    Subclasses ``ImageProcessingMixin`` for the same reason the Pixtral one does:
    ``ProcessorMixin``'s type-check accepts it while mlx-vlm ``prepare_inputs``
    keeps it out of the single-soft-token branch.
    """

    model_input_names = ["pixel_values", "image_sizes"]

    def __init__(self, image_mean, image_std, patch_size=14,
                 spatial_merge_size=2, max_image_tokens=4096):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.max_image_tokens = int(max_image_tokens)
        self.cell = self.patch_size * self.spatial_merge_size
        self.size = {"height": self.cell, "width": self.cell}

    def soft_tokens(self, height: int, width: int) -> int:
        """Soft tokens a preprocessed ``height`` x ``width`` image occupies."""
        return (height // self.cell) * (width // self.cell)

    def _target_hw(self, h: int, w: int) -> tuple[int, int]:
        return _muse_glimmer_target_hw(h, w, self.cell, self.max_image_tokens)

    def _one(self, img):
        import numpy as np
        from PIL import Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        h_out, w_out = self._target_hw(img.height, img.width)
        img = img.resize((w_out, h_out), Image.Resampling.LANCZOS)  # PIL: (W, H)
        arr = np.asarray(img, dtype=np.float32) / 255.0             # [H, W, C]
        mean = np.array(self.image_mean, dtype=np.float32)
        std = np.array(self.image_std, dtype=np.float32)
        arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1)), (h_out, w_out)          # [C, H, W]

    def __call__(self, images, **kwargs):
        import numpy as np
        flat = _PixtralGgufImageProcessor._flatten(images)
        processed, sizes = [], []
        for img in flat:
            chw, hw = self._one(img)
            processed.append(chw)
            sizes.append(hw)
        max_h = max(s[0] for s in sizes)
        max_w = max(s[1] for s in sizes)
        padded = np.zeros((len(processed), 3, max_h, max_w), dtype=np.float32)
        for i, (chw, (h, w)) in enumerate(zip(processed, sizes)):
            padded[i, :, :h, :w] = chw
        return {"pixel_values": padded, "image_sizes": sizes}


def muse_glimmer_video_frame_indices(
    total_frames: int,
    source_fps: float,
    fps: float = 2.0,
    max_frames: int = 600,
):
    """Frame indices sampled from a video clip, matching llama.cpp
    ``MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER`` and ``torch.linspace(...).long()``."""
    import math
    import numpy as np

    if total_frames <= 0:
        return np.zeros((0,), dtype=np.int64)
    if not (math.isfinite(source_fps) and source_fps > 0):
        raise ValueError(
            f"the video's fps must be a positive number, got {source_fps}")
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be a positive number, got {fps}")
    cap = min(int(max_frames), int(total_frames))
    if cap <= 0:
        return np.zeros((0,), dtype=np.int64)
    if cap == 1:
        return np.zeros((1,), dtype=np.int64)
    n = int(float(total_frames) * float(fps) / float(source_fps))
    n = min(n, cap)
    n = max(2, (n // 2) * 2)
    n = min(n, cap)
    if n <= 1:
        return np.zeros((1,), dtype=np.int64)
    last = total_frames - 1
    step = np.float32(last) / np.float32(n - 1)
    out = np.empty(n, dtype=np.int64)
    half = n // 2
    for i in range(n - 1):
        if i < half:
            out[i] = int(np.float32(i) * step)
        else:
            # Float64 multiply-add of float32 operands equals float32 fma.
            val = np.float32(float(last) - float(step) * float(np.float32(n - 1 - i)))
            out[i] = int(val)
    out[n - 1] = last
    return out


class _MuseGlimmerGgufVideoProcessor:
    """Muse Glimmer video preprocessing (numpy + PIL only).

    Ports ``mtmd_image_preprocessor_muse_glimmer::preprocess_video_frame``:
    each frame resizes with Lanczos-3 under ``max_video_frame_tokens`` on a
    cell of ``patch_size * spatial_merge_size * video_pool_factor`` pixels,
    and consecutive frames pair temporally (``pt=2``), repeating the last
    frame when a clip has an odd frame count.
    """

    model_input_names = ["pixel_values_videos", "video_grid_thw"]
    sample_frames_in_loader = True

    def __init__(self, image_mean, image_std, patch_size=14,
                 spatial_merge_size=2, video_pool_factor=2,
                 max_video_frame_tokens=256, fps=2.0, max_frames=600):
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.max_image_tokens = int(max_video_frame_tokens)
        self.video_pool_factor = int(video_pool_factor)
        self.temporal_patch_size = 2
        self.fps = float(fps)
        self.min_frames = 2
        self.max_frames = int(max_frames)
        self.cell = (self.patch_size * self.spatial_merge_size
                     * self.video_pool_factor)
        self.size = {"height": self.cell, "width": self.cell}

    def _target_hw(self, h: int, w: int) -> tuple[int, int]:
        return _muse_glimmer_target_hw(h, w, self.cell, self.max_image_tokens)

    def sample_frames(self, metadata, fps=None, max_frames=None, **kwargs):
        return muse_glimmer_video_frame_indices(
            int(metadata.total_num_frames), float(metadata.fps),
            self.fps if fps is None else float(fps),
            self.max_frames if max_frames is None else int(max_frames))

    def soft_tokens_grid(self, grid) -> int:
        eff = self.spatial_merge_size * self.video_pool_factor
        return (int(grid[1]) // eff) * (int(grid[2]) // eff)

    def preprocess(self, videos, **kwargs) -> dict:
        import numpy as np
        from PIL import Image

        clips, grids = [], []
        for clip in videos:
            arr = np.asarray(clip)
            if arr.ndim != 4:
                raise ValueError(
                    "a video is an array of frames, [T, C, H, W], got shape "
                    f"{arr.shape}")
            count, _, height, width = arr.shape
            if count <= 0:
                raise ValueError("video clip has no frames")
            h_out, w_out = self._target_hw(height, width)
            mean = np.array(self.image_mean, dtype=np.float32)
            std = np.array(self.image_std, dtype=np.float32)
            frames = []
            for frame in arr:
                img = Image.fromarray(
                    np.ascontiguousarray(frame.transpose(1, 2, 0)))
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img = img.resize((w_out, h_out), Image.Resampling.LANCZOS)
                f = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
                frames.append(np.transpose(f, (2, 0, 1)))
            if len(frames) % 2 == 1:
                frames.append(frames[-1])
            paired = np.stack(frames, axis=0).reshape(
                len(frames) // 2, 2, 3, h_out, w_out)
            clips.append(paired)
            grids.append((
                paired.shape[0], h_out // self.patch_size,
                w_out // self.patch_size,
            ))
        max_h = max(c.shape[3] for c in clips)
        max_w = max(c.shape[4] for c in clips)
        total_pairs = sum(c.shape[0] for c in clips)
        padded = np.zeros((total_pairs, 2, 3, max_h, max_w), dtype=np.float32)
        pos = 0
        for c in clips:
            n, _, _, h, w = c.shape
            padded[pos:pos + n, :, :, :h, :w] = c
            pos += n
        return {
            "pixel_values_videos": padded,
            "video_grid_thw": np.asarray(grids, dtype=np.int64),
        }

    __call__ = preprocess


class _MuseSparkAudioFeatureExtractor:
    """Muse Spark audio preprocessing: the raw mono waveform, zero padded to
    a whole number of embeddings (mtmd-audio.cpp,
    ``mtmd_audio_preprocessor_muse_spark_audio``). mlx-vlm's
    ``prepare_inputs`` resamples every clip to ``sampling_rate`` first."""

    model_input_names = ["input_features", "input_features_mask"]

    def __init__(self, sampling_rate: int, samples_per_token: int):
        self.sampling_rate = int(sampling_rate)
        self.samples_per_token = int(samples_per_token)

    def tokens(self, n_samples: int) -> int:
        """Embeddings a clip of ``n_samples`` samples occupies."""
        return -(-int(n_samples) // self.samples_per_token)

    def __call__(self, clips) -> dict:
        import numpy as np

        waves = [np.asarray(c, dtype=np.float32).reshape(-1) for c in clips]
        counts = [self.tokens(len(w)) for w in waves]
        width = max(counts, default=0)
        features = np.zeros((len(waves), width * self.samples_per_token),
                            dtype=np.float32)
        mask = np.zeros((len(waves), width), dtype=bool)
        for i, (w, n) in enumerate(zip(waves, counts)):
            features[i, : len(w)] = w
            mask[i, :n] = True
        return {"input_features": features, "input_features_mask": mask}


def _synthesize_muse_glimmer_processor(tokenizer, mm_meta: dict, *,
                                       audio: bool = False,
                                       video: bool = True):
    """Build the Muse Glimmer processor from the GGUFs alone - no HF download.

    mlx-vlm has no processor for this family either, so the marker expansion
    lives here: the chat template emits one ``<|patch|>`` per image, and the
    model wants that placeholder repeated once per soft token and wrapped in
    ``<|image_start|>`` / ``<|image_end|>`` - the same bracketing llama.cpp's
    mtmd adds around the image embeddings (mtmd.cpp, MUSE_GLIMMER case).

    The 4096-soft-token cap is a clip.cpp arch constant
    (``set_limit_image_tokens(1, 4096)``), not GGUF metadata.

    With ``audio`` (Muse Spark), the processor also takes audio clips. The
    template emits one ``<|audio|>`` per clip, and each becomes
    ``<|soft_audio_start|>``, one ``<|audio|>`` per embedding and
    ``<|soft_audio_end|>``, as mtmd brackets the muse-spark-audio
    embeddings.
    """
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.upstream.single_bos_fix import (
        KWARGS_REACH_TOKENIZER,
        drops_duplicate_bos,
    )

    # An audio-only Spark mmproj still gets an image processor, and the
    # model refuses the images.
    has_vision = bool(mm_meta.get("clip.has_vision_encoder", True))
    patch_size = (_mm_int(mm_meta, "clip.vision.patch_size")
                  if has_vision else 14)
    merge = _mm(mm_meta, "clip.vision.spatial_merge_size")
    merge_int = int(merge) if merge is not None else 2
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.5, 0.5, 0.5]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [0.5, 0.5, 0.5]
    is_1_5 = _mm(mm_meta, "clip.vision.projector_type") == "muse-glimmer-1.5"

    image_processor = _MuseGlimmerGgufImageProcessor(
        image_mean=image_mean, image_std=image_std, patch_size=patch_size,
        spatial_merge_size=merge_int, max_image_tokens=4096)
    video_processor = (
        _MuseGlimmerGgufVideoProcessor(
            image_mean=image_mean, image_std=image_std, patch_size=patch_size,
            spatial_merge_size=merge_int,
            video_pool_factor=2 if is_1_5 else 1,
            max_video_frame_tokens=256 if is_1_5 else 144,
            fps=2.0,
            max_frames=600 if is_1_5 else 96,
        )
        if has_vision and video and not audio
        else None
    )

    class MuseGlimmerProcessor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token = "<|patch|>"
        image_start_token = "<|image_start|>"
        image_end_token = "<|image_end|>"
        video_token = "<|video|>"
        video_start_token = "<|vid_start|>"
        video_end_token = "<|vid_end|>"
        video_frame_separator = "<|vid_frame_separator|>"

        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, videos=None, fps=None,
                video_metadata=None, **kwargs):
            if text is None and images is None and videos is None:
                raise ValueError("You must provide text, images, or videos.")
            if isinstance(text, str):
                text = [text]

            media_inputs: dict = {}
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                media_inputs.update(image_inputs)
                if text is not None:
                    text = self._expand(text, image_inputs["image_sizes"])

            if videos is not None:
                if self.video_processor is None:
                    raise ValueError("this model has no vision tower for video")
                if not isinstance(videos, (list, tuple)):
                    videos = [videos]
                video_inputs = self.video_processor.preprocess(videos)
                media_inputs.update(video_inputs)
                if text is not None:
                    text = self._expand_video(
                        text, video_inputs["video_grid_thw"],
                        video_metadata=video_metadata, fps=fps)

            kwargs.pop("return_tensors", None)
            data = dict(media_inputs)
            if text is not None:
                if drops_duplicate_bos(self, text):
                    # The template already emits BOS; never add a second.
                    kwargs.setdefault("add_special_tokens", False)
                data = {**self.tokenizer(text, **kwargs), **data}
            return BatchFeature(data=to_mlx(data))

        def _expand(self, texts, sizes):
            """Replace each ``<|patch|>`` with its image's full token block. Sizes
            are consumed in order across the batch, matching how the images were
            flattened for preprocessing."""
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.image_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    if index < len(sizes):
                        h, w = sizes[index]
                        n = self.image_processor.soft_tokens(h, w)
                        rebuilt += (self.image_start_token + self.image_token * n
                                    + self.image_end_token)
                        index += 1
                    else:
                        rebuilt += self.image_token
                    rebuilt += part
                out.append(rebuilt)
            return out

        def _video_timestamps(self, n_pairs: int, meta, fps) -> list[float]:
            import math

            src_fps = getattr(meta, "fps", None) if meta is not None else None
            indices = (getattr(meta, "frames_indices", None)
                       if meta is not None else None)
            if (indices is not None and len(indices) > 0
                    and src_fps is not None
                    and math.isfinite(float(src_fps)) and float(src_fps) > 0):
                rate = float(src_fps)
                out = []
                for g in range(n_pairs):
                    fi = int(indices[min(2 * g, len(indices) - 1)])
                    out.append(fi / rate)
                return out
            rate = (
                float(fps)
                if (fps is not None and math.isfinite(float(fps))
                    and float(fps) > 0)
                else self.video_processor.fps
            )
            return [(2 * g) / rate for g in range(n_pairs)]

        def _expand_video(self, texts, grids, *, video_metadata=None, fps=None):
            """Replace each ``<|video|>`` with its timestamped frame-pair
            blocks, matching llama.cpp ``MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER``."""
            metas = list(video_metadata) if video_metadata is not None else []
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.video_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    if index < len(grids):
                        grid = grids[index]
                        n_pairs = int(grid[0])
                        n_soft = self.video_processor.soft_tokens_grid(grid)
                        meta = metas[index] if index < len(metas) else None
                        fps_i = (fps[index] if isinstance(fps, (list, tuple))
                                 and index < len(fps) else fps)
                        stamps = self._video_timestamps(n_pairs, meta, fps_i)
                        groups = []
                        for ts in stamps:
                            groups.append(
                                f"Time: {ts:.1f}s" + self.video_token * n_soft)
                        rebuilt += (
                            self.video_start_token
                            + self.video_frame_separator.join(groups)
                            + self.video_end_token
                        )
                        index += 1
                    else:
                        rebuilt += self.video_token
                    rebuilt += part
                out.append(rebuilt)
            return out

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            names = (list(self.tokenizer.model_input_names)
                     + list(self.image_processor.model_input_names))
            if getattr(self, "video_processor", None) is not None:
                names += list(self.video_processor.model_input_names)
            return list(dict.fromkeys(names))

    class MuseSparkProcessor(MuseGlimmerProcessor):
        # transformers reads the *_class hints off the class itself.
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        audio_token = "<|audio|>"
        audio_start_token = "<|soft_audio_start|>"
        audio_end_token = "<|soft_audio_end|>"
        supports_multiple_audio = True

        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, audio=None, videos=None,
                fps=None, video_metadata=None, **kwargs):
            if audio is None or len(audio) == 0:
                return super().__call__(
                    images=images, text=text, videos=videos, fps=fps,
                    video_metadata=video_metadata, **kwargs)
            if not isinstance(audio, (list, tuple)):
                audio = [audio]
            if isinstance(text, str):
                text = [text]
            fe = self.feature_extractor
            if text is not None:
                text = self._expand_audio(
                    text, [fe.tokens(len(a)) for a in audio])
            out = super().__call__(
                images=images, text=text, videos=videos, fps=fps,
                video_metadata=video_metadata, **kwargs)
            out.update(to_mlx(fe(audio)))
            return out

        def _expand_audio(self, texts, counts):
            """Replace each ``<|audio|>`` with its clip's token block, clips
            consumed in order across the batch."""
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.audio_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    if index < len(counts):
                        rebuilt += (self.audio_start_token
                                    + self.audio_token * counts[index]
                                    + self.audio_end_token)
                        index += 1
                    else:
                        rebuilt += self.audio_token
                    rebuilt += part
                out.append(rebuilt)
            return out

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                super().model_input_names
                + self.feature_extractor.model_input_names))

    # __call__ hands **kwargs to self.tokenizer (single_bos_fix).
    cls = MuseSparkProcessor if audio else MuseGlimmerProcessor
    setattr(cls, KWARGS_REACH_TOKENIZER, True)
    processor = cls(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))
    processor.video_processor = video_processor
    if audio:
        import math

        per = math.prod(int(x) for x in mm_meta["clip.audio.patch_sizes"])
        processor.feature_extractor = _MuseSparkAudioFeatureExtractor(
            MUSE_SPARK_AUDIO_RATE, per)


    return _attach_streaming_helpers(processor, tokenizer)


class _Glm5NextGgufImageProcessor(ImageProcessingMixin):
    """Torch-free GLM-5.3-Flash image preprocessing (numpy + PIL only).

    Ports ``mtmd_image_preprocessor_glm5v`` (llama.cpp
    ``tools/mtmd/mtmd-image.cpp``; ``glm5next`` in PR 27754): align both
    edges UP to ``factor`` (28), upscale a below-minimum image by the sqrt
    area ratio, binary-search the tallest content height whose aligned
    canvas fits the pixel budget (the width in int64 division, which equals
    the PR's float64 floor for every real image size), then resize the content
    BICUBIC, composite it top-left on a black canvas, and never upscale an
    image already spending the minimum budget to fill the canvas. A glm5v
    mmproj carries the budget as ``clip.vision.image_min_pixels`` and
    ``image_max_pixels``; a glm5next one has no keys and takes PR 27754's
    clip.cpp constants, 16 and 8000 tokens.

    The canvas patchifies with the qwen2vl conventions: the still frame
    duplicates along the temporal axis and the h//2,2,w//2,2 shuffle makes
    every consecutive 4 patch vectors a spatial 2x2 block - the order the
    tower's rope ids and the merger's stride-2 conv assume.
    """

    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(self, image_mean, image_std, patch_size=14,
                 spatial_merge_size=2, temporal_patch_size=2,
                 min_image_tokens=16, max_image_tokens=8000,
                 min_pixels=None, max_pixels=None):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.factor = self.patch_size * self.spatial_merge_size
        f2 = self.factor * self.factor
        self.min_pixels = int(min_pixels or int(min_image_tokens) * f2)
        self.max_pixels = int(max_pixels or int(max_image_tokens) * f2)

    def soft_tokens(self, grid) -> int:
        t, gh, gw = (int(v) for v in grid)
        m = self.spatial_merge_size
        return t * (gh // m) * (gw // m)

    def _smart_resize(self, height: int, width: int) -> tuple[int, int]:
        import math
        f = self.factor

        def align(v):
            return ((v + f - 1) // f) * f

        ah, aw = align(height), align(width)
        if ah * aw < self.min_pixels:
            scale = math.sqrt(self.min_pixels / (height * width))
            ah = align(max(1, math.ceil(height * scale)))
            aw = align(max(1, math.ceil(width * scale)))
        if ah * aw > self.max_pixels:
            low, high = 1, height
            ah = aw = f
            while low <= high:
                ch = (low + high) // 2
                cw = max(1, width * ch // height)
                cand_h, cand_w = align(ch), align(cw)
                if cand_h * cand_w <= self.max_pixels:
                    ah, aw = cand_h, cand_w
                    low = ch + 1
                else:
                    high = ch - 1
        return ah, aw

    def _geometry(self, height: int, width: int):
        import math
        ch, cw = self._smart_resize(height, width)
        scale = min(ch / height, cw / width)
        if height * width >= self.min_pixels:
            scale = min(1.0, scale)
        content_w = max(1, min(cw, math.floor(width * scale)))
        content_h = max(1, min(ch, math.floor(height * scale)))
        return (ch, cw), (content_h, content_w)

    def _one(self, img):
        import numpy as np
        from PIL import Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        (ch, cw), (content_h, content_w) = self._geometry(
            img.height, img.width)
        content = img.resize((content_w, content_h), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (cw, ch), (0, 0, 0))
        canvas.paste(content, (0, 0))

        arr = np.asarray(canvas, dtype=np.float32) / 255.0     # [H, W, C]
        mean = np.array(self.image_mean, dtype=np.float32)
        std = np.array(self.image_std, dtype=np.float32)
        arr = np.transpose((arr - mean) / std, (2, 0, 1))       # [C, H, W]

        ps, tps, ms = self.patch_size, self.temporal_patch_size, \
            self.spatial_merge_size
        c = arr.shape[0]
        grid_h, grid_w = ch // ps, cw // ps
        patches = np.repeat(arr[None, None, ...], tps, axis=1)
        patches = patches.reshape(
            1, 1, tps, c, grid_h // ms, ms, ps, grid_w // ms, ms, ps)
        patches = patches.transpose(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        flatten = patches.reshape(grid_h * grid_w, c * tps * ps * ps)
        return flatten, (1, grid_h, grid_w)

    def __call__(self, images, **kwargs):
        import numpy as np
        flat = _PixtralGgufImageProcessor._flatten(images)
        vecs, grids = [], []
        for img in flat:
            v, g = self._one(img)
            vecs.append(v)
            grids.append(g)
        return {
            "pixel_values": np.concatenate(vecs, axis=0),
            "image_grid_thw": np.array(grids, dtype=np.int64),
        }


def _glm5next_image_processor(mm_meta: dict) -> _Glm5NextGgufImageProcessor:
    """The GLM-5.3-Flash image processor from the mmproj's ``clip.vision.*``
    keys, with the pixel budget from the glm5v keys when present."""
    merge = _mm(mm_meta, "clip.vision.spatial_merge_size")
    return _Glm5NextGgufImageProcessor(
        image_mean=(_mm_floats(mm_meta, "clip.vision.image_mean")
                    or [0.5, 0.5, 0.5]),
        image_std=(_mm_floats(mm_meta, "clip.vision.image_std")
                   or [0.5, 0.5, 0.5]),
        patch_size=_mm_int(mm_meta, "clip.vision.patch_size"),
        spatial_merge_size=int(merge) if merge is not None else 2,
        min_pixels=_mm(mm_meta, "clip.vision.image_min_pixels"),
        max_pixels=_mm(mm_meta, "clip.vision.image_max_pixels"))


def _synthesize_glm5next_processor(tokenizer, mm_meta: dict):
    """Build the GLM-5.3-Flash processor from the GGUFs alone.

    The chat template's ``emit_image()`` macro already writes
    ``<|begin_of_image|><|image|><|end_of_image|>`` per image item, so the
    processor only repeats the ``<|image|>`` placeholder once per soft token
    (grid_h * grid_w / 4 for that image) - the same stream llama.cpp's mtmd
    builds around the embeddings."""
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.upstream.single_bos_fix import KWARGS_REACH_TOKENIZER

    image_processor = _glm5next_image_processor(mm_meta)

    class Glm5NextProcessor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token = "<|image|>"

        # Images and text only; the base signature also names videos and
        # audio, which reach the tokenizer through kwargs here.
        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, **kwargs):
            if text is None and images is None:
                raise ValueError("You must provide either text or images.")
            if isinstance(text, str):
                text = [text]

            image_inputs = {}
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                if text is not None:
                    text = self._expand(text, image_inputs["image_grid_thw"])

            kwargs.pop("return_tensors", None)
            data = dict(image_inputs)
            if text is not None:
                data = {**self.tokenizer(text, **kwargs), **data}
            return BatchFeature(data=to_mlx(data))

        def _expand(self, texts, grids):
            """Repeat each ``<|image|>`` once per soft token of its image.
            Grids are consumed in order across the batch, matching how the
            images were flattened for preprocessing."""
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.image_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    if index < len(grids):
                        n = self.image_processor.soft_tokens(grids[index])
                        rebuilt += self.image_token * n
                        index += 1
                    else:
                        rebuilt += self.image_token
                    rebuilt += part
                out.append(rebuilt)
            return out

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + list(self.image_processor.model_input_names)))

    # __call__ hands **kwargs to self.tokenizer (single_bos_fix).
    setattr(Glm5NextProcessor, KWARGS_REACH_TOKENIZER, True)
    processor = Glm5NextProcessor(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))


    return _attach_streaming_helpers(processor, tokenizer)


class _DynSizeGgufImageProcessor(ImageProcessingMixin):
    """Torch-free llama.cpp ``mtmd_image_preprocessor_dyn_size`` (numpy +
    PIL only), with ``img_tool::calc_size_preserved_ratio``
    (``tools/mtmd/mtmd-image.cpp``): round each edge to a multiple of
    ``patch_size * merge``, then, past the pixel budget, scale both edges by
    the sqrt area ratio and floor them to the multiple, or below it, scale
    up and ceil them. The image is stretched to that size BICUBIC with no
    padding (an image already that size is not resampled), scaled to [0, 1]
    and normalized with the mmproj's mean and std. Subclasses flatten the
    patches in the order their tower reads them.
    """

    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(self, image_mean, image_std, patch_size=16, merge=2,
                 min_pixels=262144, max_pixels=3407872):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.merge = int(merge)
        self.factor = self.patch_size * self.merge
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    def soft_tokens(self, grid) -> int:
        _t, gh, gw = (int(v) for v in grid)
        return (gh // self.merge) * (gw // self.merge)

    def target_size(self, height: int, width: int) -> tuple[int, int]:
        """(height, width) after the resize. float32 like the C++."""
        import math

        import numpy as np
        f = self.factor
        f32 = np.float32

        def round_by(x):
            return int(math.floor(float(f32(x) / f32(f)) + 0.5)) * f

        def ceil_by(x):
            return int(math.ceil(float(f32(x) / f32(f)))) * f

        def floor_by(x):
            return int(math.floor(float(f32(x) / f32(f)))) * f

        w_bar = max(f, round_by(width))
        h_bar = max(f, round_by(height))
        if self.max_pixels > 0 and h_bar * w_bar > self.max_pixels:
            beta = np.sqrt(f32(height) * f32(width) / f32(self.max_pixels))
            h_bar = max(f, floor_by(f32(height) / beta))
            w_bar = max(f, floor_by(f32(width) / beta))
        elif self.min_pixels > 0 and h_bar * w_bar < self.min_pixels:
            beta = np.sqrt(f32(self.min_pixels) / (f32(height) * f32(width)))
            h_bar = ceil_by(f32(height) * beta)
            w_bar = ceil_by(f32(width) * beta)
        return h_bar, w_bar

    def _pixels(self, img):
        """The resized, normalized image as float32 [C, H, W]."""
        import numpy as np
        from PIL import Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        h, w = self.target_size(img.height, img.width)
        if (h, w) != (img.height, img.width):
            img = img.resize((w, h), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / np.float32(255.0)
        mean = np.array(self.image_mean, dtype=np.float32)
        std = np.array(self.image_std, dtype=np.float32)
        return np.transpose((arr - mean) / std, (2, 0, 1))

    def _one(self, img):
        raise NotImplementedError

    def __call__(self, images, **kwargs):
        import numpy as np
        flat = _PixtralGgufImageProcessor._flatten(images)
        vecs, grids = [], []
        for img in flat:
            v, g = self._one(img)
            vecs.append(v)
            grids.append(g)
        return {
            "pixel_values": np.concatenate(vecs, axis=0),
            "image_grid_thw": np.array(grids, dtype=np.int64),
        }


class _NemotronOmniGgufImageProcessor(_DynSizeGgufImageProcessor):
    """Nemotron-3.5-Bolt image preprocessing. Patches flatten
    channel-major in row-major patch order, as the tower's patch embed
    reads them."""

    def _one(self, img):
        arr = self._pixels(img)                                 # [C, H, W]
        _, h, w = arr.shape
        ps = self.patch_size
        c = arr.shape[0]
        gh, gw = h // ps, w // ps
        patches = arr.reshape(c, gh, ps, gw, ps).transpose(1, 3, 0, 2, 4)
        return patches.reshape(gh * gw, c * ps * ps), (1, gh, gw)


class _MiniMaxM3GgufImageProcessor(_DynSizeGgufImageProcessor):
    """MiniMax-M3.1-Flash image preprocessing. llama.cpp resizes M3 images
    with its port of Pillow's bicubic and no padding (clip.cpp
    PROJECTOR_TYPE_MINIMAX_M3), which PIL's BICUBIC matches. Patches flatten
    as the vendored processor's ``_patchify`` writes them: the image
    repeated over the two temporal slices, each patch ``(C, t, kH, kW)``,
    the four patches of each 2x2 window next to each other."""

    temporal_patch_size = 2

    @property
    def merge_size(self) -> int:
        return self.merge

    def _one(self, img):
        import numpy as np

        from gmlx._vendor.mlx_vlm.models.minimax_m3_vl.processing_minimax_m3_vl import (
            _patchify,
        )
        arr = self._pixels(img)
        frames = np.repeat(arr[None], self.temporal_patch_size, axis=0)
        flat, grid = _patchify(frames, self.patch_size,
                               self.temporal_patch_size, self.merge)
        return flat, tuple(grid)

    def get_number_of_image_patches(self, height: int, width: int,
                                    images_kwargs=None) -> int:
        h, w = self.target_size(height, width)
        return (h // self.patch_size) * (w // self.patch_size)


def _minimax_m3_image_processor(mm_meta: dict) -> _MiniMaxM3GgufImageProcessor:
    """The MiniMax-M3.1 image processor from the mmproj's ``clip.vision.*``
    keys, with llama.cpp's 8 to 576 merged-token budget."""
    patch = _mm_int(mm_meta, "clip.vision.patch_size")
    merge = _mm(mm_meta, "clip.vision.spatial_merge_size")
    merge = 2 if merge is None else int(merge)
    area = (patch * merge) ** 2
    return _MiniMaxM3GgufImageProcessor(
        image_mean=_mm_floats(mm_meta, "clip.vision.image_mean"),
        image_std=_mm_floats(mm_meta, "clip.vision.image_std"),
        patch_size=patch, merge=merge,
        min_pixels=MINIMAX_M3_MIN_IMAGE_TOKENS * area,
        max_pixels=MINIMAX_M3_MAX_IMAGE_TOKENS * area)


def _synthesize_minimax_m3_processor(tokenizer, mm_meta: dict):
    """Build the MiniMax-M3.1 processor from the GGUFs alone: the vendored
    processor, which expands each ``]<]image[>[`` into the start marker, one
    ``]<]image[>[`` per merged token and the end marker, over the
    llama.cpp-parity image processor. Video input is refused."""
    from gmlx._vendor.mlx_vlm.models.minimax_m3_vl.processing_minimax_m3_vl import (
        MiniMaxM3VLProcessor,
    )

    class MiniMaxM3Processor(MiniMaxM3VLProcessor):
        def __call__(self, images=None, text=None, videos=None,  # pyright: ignore[reportIncompatibleMethodOverride]
                     padding=True, padding_side=None,
                     add_special_tokens=False, return_tensors="mlx",
                     **kwargs):
            if videos is not None:
                raise ValueError(
                    "MiniMax-M3.1 video input is not supported yet; pass "
                    "still images")
            if kwargs.get("audio") is not None:
                raise ValueError("MiniMax-M3.1 takes no audio input")
            kwargs.pop("audio", None)
            if images is not None and not isinstance(images, (list, tuple)):
                images = [images]
            return super().__call__(
                images=images, text=text, padding=padding,
                padding_side=padding_side,
                add_special_tokens=add_special_tokens,
                return_tensors=return_tensors, **kwargs)

    processor = MiniMaxM3Processor(
        image_processor=_minimax_m3_image_processor(mm_meta),
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))
    return _attach_streaming_helpers(processor, tokenizer)


def _synthesize_minicpmv_processor(tokenizer, mm_meta: dict):
    """MiniCPM-V 4.6 / 4.7 processor (gmlx.models.minicpmv.processing).
    The 4.6 mmproj carries no ``max_slice_nums``; the reference default
    is 9."""
    from gmlx.models.minicpmv.processing import (
        MiniCPMVImageProcessor, build_processor,
    )

    slices = _mm(mm_meta, "clip.vision.max_slice_nums")
    image_processor = MiniCPMVImageProcessor(
        image_mean=_mm_floats(mm_meta, "clip.vision.image_mean") or [0.5] * 3,
        image_std=_mm_floats(mm_meta, "clip.vision.image_std") or [0.5] * 3,
        patch_size=_mm_int(mm_meta, "clip.vision.patch_size"),
        scale_resolution=_mm_int(mm_meta, "clip.vision.image_size"),
        max_slice_nums=9 if slices is None else int(slices),
        downsample_mode=minicpmv_downsample_mode(mm_meta),
    )
    return _attach_streaming_helpers(
        build_processor(tokenizer, image_processor), tokenizer)


def _synthesize_lfm3_processor(tokenizer, mm_meta: dict, model_type: str):
    """LFM3-VL and LFM3-Omni processor (gmlx.models.lfm3.processing). The
    image pixel bounds come from the mmproj, and an image is capped at
    4,096 tokens as llama.cpp caps it. The video bounds and frame limits
    have no key: they are the reference video processor's."""
    from gmlx.models.lfm3.processing import (
        IMAGE_TOKEN_CAP, MAX_FRAMES, VIDEO_MAX_PIXELS, VIDEO_MIN_PIXELS,
        Lfm3ImageProcessor, Lfm3VideoProcessor, build_processor,
    )

    if model_type == LFM3_AUDIO_ONLY:
        from gmlx.models.lfm3.audio import AudioFeatureExtractor

        return _attach_streaming_helpers(
            build_processor(tokenizer, feature_extractor=AudioFeatureExtractor(
                _mm_int(mm_meta, "clip.audio.num_mel_bins"))),
            tokenizer)
    patch = _mm_int(mm_meta, "clip.vision.patch_size")
    merge = _mm_int(mm_meta, "clip.vision.spatial_merge_size")
    min_pixels = _mm_int(mm_meta, "clip.vision.image_min_pixels")
    max_pixels = _mm_int(mm_meta, "clip.vision.image_max_pixels")
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError(
            f"lfm3vl: invalid image min/max pixels {min_pixels}/{max_pixels}")
    mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.5] * 3
    std = _mm_floats(mm_meta, "clip.vision.image_std") or [0.5] * 3
    image_processor = Lfm3ImageProcessor(
        min_pixels=min_pixels,
        max_pixels=min(max_pixels, IMAGE_TOKEN_CAP * (patch * merge) ** 2),
        patch_size=patch, merge_size=merge, temporal_patch_size=2,
        image_mean=mean, image_std=std)
    video_processor = Lfm3VideoProcessor(
        min_pixels=VIDEO_MIN_PIXELS, max_pixels=VIDEO_MAX_PIXELS,
        max_frames=MAX_FRAMES[model_type],
        patch_size=patch, merge_size=merge, temporal_patch_size=2,
        image_mean=mean, image_std=std)
    feature_extractor = None
    if mm_meta.get("clip.has_audio_encoder"):
        from gmlx.models.lfm3.audio import AudioFeatureExtractor

        feature_extractor = AudioFeatureExtractor(
            _mm_int(mm_meta, "clip.audio.num_mel_bins"))
    return _attach_streaming_helpers(
        build_processor(tokenizer, image_processor, video_processor,
                        feature_extractor),
        tokenizer)


def _nemotron_omni_image_processor(
        mm_meta: dict) -> _NemotronOmniGgufImageProcessor:
    """The Nemotron-3.5-Bolt image processor from the mmproj's
    ``clip.vision.*`` keys, which llama.cpp requires for this projector."""
    return _NemotronOmniGgufImageProcessor(
        image_mean=_mm_floats(mm_meta, "clip.vision.image_mean"),
        image_std=_mm_floats(mm_meta, "clip.vision.image_std"),
        patch_size=_mm_int(mm_meta, "clip.vision.patch_size"),
        merge=_mm_int(mm_meta, "clip.vision.projector.scale_factor"),
        min_pixels=_mm_int(mm_meta, "clip.vision.image_min_pixels"),
        max_pixels=_mm_int(mm_meta, "clip.vision.image_max_pixels"))


def _synthesize_nemotron_omni_processor(tokenizer, mm_meta: dict):
    """Build the Nemotron-3.5-Bolt processor from the GGUFs alone.

    The chat template writes one ``<image>`` per image item. The processor
    turns each into ``<img>``, one ``<image>`` per soft token and
    ``</img>``, the stream llama.cpp's mtmd builds around the embeddings.
    Video input is refused: the 6-channel frame-pair path is not wired."""
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.upstream.single_bos_fix import KWARGS_REACH_TOKENIZER

    image_processor = _nemotron_omni_image_processor(mm_meta)

    class NemotronOmniProcessor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token = NEMOTRON_OMNI_IMAGE_TOKEN

        # Images and text only; the base signature also names videos and
        # audio, which reach the tokenizer through kwargs here.
        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, **kwargs):
            if kwargs.get("videos") is not None:
                raise ValueError(
                    "Nemotron-3.5-Bolt video input is not supported yet; "
                    "pass still images")
            kwargs.pop("videos", None)
            if kwargs.get("audio") is not None:
                raise ValueError(
                    "Nemotron-3.5-Bolt takes no audio input")
            kwargs.pop("audio", None)
            if text is None and images is None:
                raise ValueError("You must provide either text or images.")
            if isinstance(text, str):
                text = [text]

            image_inputs = {}
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                if text is not None:
                    text = self._expand(text, image_inputs["image_grid_thw"])

            kwargs.pop("return_tensors", None)
            data = dict(image_inputs)
            if text is not None:
                data = {**self.tokenizer(text, **kwargs), **data}
            return BatchFeature(data=to_mlx(data))

        def _expand(self, texts, grids):
            """Wrap each ``<image>`` in ``<img>`` ... ``</img>`` and repeat
            it once per soft token of its image. Grids are consumed in
            order across the batch, matching how the images were flattened
            for preprocessing."""
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.image_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    if index >= len(grids):
                        raise ValueError(
                            f"the prompt has more {self.image_token} "
                            f"placeholders than the {len(grids)} images given")
                    n = self.image_processor.soft_tokens(grids[index])
                    rebuilt += (NEMOTRON_OMNI_IMAGE_START
                                + self.image_token * n
                                + NEMOTRON_OMNI_IMAGE_END + part)
                    index += 1
                out.append(rebuilt)
            return out

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + list(self.image_processor.model_input_names)))

    # __call__ hands **kwargs to self.tokenizer (single_bos_fix).
    setattr(NemotronOmniProcessor, KWARGS_REACH_TOKENIZER, True)
    processor = NemotronOmniProcessor(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))
    return _attach_streaming_helpers(processor, tokenizer)


class _NemotronTranscribeFeatureExtractor:
    """Nemotron 3.5 Transcribe audio preprocessing: each 16 kHz clip's raw
    log-mel spectrogram (:func:`gmlx.models.nemotron_h.speech.features`),
    padded to the longest, and a mask of its valid frames. The filterbank
    comes from the loaded encoder (``bind_model``)."""

    model_input_names = ["input_features", "input_features_mask"]
    sampling_rate = 16000

    def __init__(self):
        self.mel_filters = None

    @staticmethod
    def tokens(n_samples: int) -> int:
        from gmlx.models.nemotron_h.speech import num_audio_tokens

        return num_audio_tokens(int(n_samples))

    def check(self, clips) -> None:
        """Refuse more clips, or more audio, than the model is trained on."""
        from gmlx.models.nemotron_h.transcription import check_clips

        check_clips([len(c) for c in clips], self.sampling_rate)

    def __call__(self, clips) -> dict:
        import numpy as np

        from gmlx.models.nemotron_h.speech import features, num_frames

        if self.mel_filters is None:
            raise RuntimeError("the audio processor has no mel filterbank: "
                               "bind it to the loaded model first")
        waves = [np.asarray(c, dtype=np.float32).reshape(-1) for c in clips]
        self.check(waves)
        feats = [features(w, self.mel_filters) for w in waves]
        width = max((f.shape[0] for f in feats), default=0)
        n_mels = self.mel_filters.shape[0]
        out = np.zeros((len(feats), width, n_mels), np.float32)
        mask = np.zeros((len(feats), width), bool)
        for i, (w, f) in enumerate(zip(waves, feats)):
            out[i, : f.shape[0]] = f
            mask[i, : num_frames(w.size)] = True
        return {"input_features": out, "input_features_mask": mask}


def _synthesize_nemotron_transcribe_processor(tokenizer):
    """Build the Nemotron 3.5 Transcribe processor from the GGUFs alone.

    The prompt writes one ``<|audio|>`` per clip. The processor turns each
    into one ``<SPECIAL_19>`` per audio token of its clip (80 ms), the
    rows the encoder output replaces. The model takes no images."""
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx
    from gmlx.models.nemotron_h.transcribe_model import (
        AUDIO_PLACEHOLDER,
        EncodedClip,
    )

    from gmlx.upstream.single_bos_fix import KWARGS_REACH_TOKENIZER

    class NemotronTranscribeProcessor(ProcessorMixin):
        attributes = ["tokenizer"]
        tokenizer_class = "AutoTokenizer"

        audio_token = "<|audio|>"
        supports_multiple_audio = True

        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, audio=None, **kwargs):
            if images is not None and len(images) > 0:
                raise ValueError("Nemotron 3.5 Transcribe takes no image input")
            for key in ("videos", "images"):
                kwargs.pop(key, None)
            if text is None:
                raise ValueError("You must provide text.")
            if isinstance(text, str):
                text = [text]
            clips = [] if audio is None else (
                list(audio) if isinstance(audio, (list, tuple)) else [audio])
            # The server hands over clips the encoder has read already.
            encoded = [c for c in clips if isinstance(c, EncodedClip)]
            if encoded and len(encoded) != len(clips):
                raise ValueError("a prompt's clips are all encoded or none")
            fe = self.feature_extractor
            text = self._expand(text, [fe.tokens(len(c)) for c in clips])
            kwargs.pop("return_tensors", None)
            data = dict(self.tokenizer(text, **kwargs))
            if encoded:
                fe.check(encoded)
            elif clips:
                data.update(fe(clips))
            out = BatchFeature(data=to_mlx(data))
            if encoded:
                # Lists, after the conversion: prepare_inputs passes a list
                # through and makes an array of anything else.
                out["audio_clips"] = list(encoded)
                out["audio_digests"] = [c.digest for c in encoded]
            return out

        def _expand(self, texts, counts):
            """Replace each ``<|audio|>`` with its clip's placeholder run,
            clips consumed in order across the batch."""
            markers = sum(t.count(self.audio_token) for t in texts)
            if markers != len(counts):
                raise ValueError(
                    f"the prompt has {markers} {self.audio_token} markers for "
                    f"{len(counts)} audio clips")
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.audio_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    rebuilt += AUDIO_PLACEHOLDER * counts[index] + part
                    index += 1
                out.append(rebuilt)
            return out

        def bind_model(self, model) -> None:
            """Take the mel filterbank of the loaded encoder."""
            import numpy as np

            self.feature_extractor.mel_filters = np.array(
                model.audio_tower.mel_filters.astype(mx.float32))

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + self.feature_extractor.model_input_names))

    # __call__ hands **kwargs to self.tokenizer (single_bos_fix).
    setattr(NemotronTranscribeProcessor, KWARGS_REACH_TOKENIZER, True)
    processor = NemotronTranscribeProcessor(
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))
    processor.feature_extractor = _NemotronTranscribeFeatureExtractor()
    return _attach_streaming_helpers(processor, tokenizer)


class _DeepseekV4VGgufImageProcessor(ImageProcessingMixin):
    """Torch-free DeepSeek-V4-Flash-Vision-Exp image preprocessing (numpy +
    PIL only), a port of the checkpoint's ``inference/image_processor.py``
    ``load_image``: cap the width at ``max_wh_ratio`` heights, upscale a
    below-minimum image by the sqrt area ratio, align both edges up to the
    patch size, ``safe_resize`` the grid into the 384-token block budget
    (``resize_geometry``), then either stretch (a source at or past the
    ratio cap) or aspect-pad on a (127, 127, 127) canvas, both BICUBIC, and
    normalize with the mmproj mean / std. Patches flatten in (C, ph, pw)
    order, the order the tower's patch embed expects.

    Returns ``pixel_values`` [N_patches, C*ph*pw] for all images stacked in
    order and ``image_meta`` [n_img, 4] = (n_vit_h, n_vit_w, n_llm_h,
    n_llm_w), which the model and the processor's block expansion read."""

    model_input_names = ["pixel_values", "image_meta"]

    def __init__(self, image_mean, image_std, patch_size=14,
                 downsample_ratio=3, max_n_token=384, max_wh_ratio=8,
                 min_pixels=147456):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.downsample_ratio = int(downsample_ratio)
        self.max_n_token = int(max_n_token)
        self.max_wh_ratio = int(max_wh_ratio)
        self.min_pixels = int(min_pixels)

    def geometry(self, width: int, height: int):
        from gmlx.models.deepseek_v4.image_block import resize_geometry
        return resize_geometry(
            width, height, patch_size=self.patch_size,
            downsample_ratio=self.downsample_ratio,
            max_n_token=self.max_n_token, max_wh_ratio=self.max_wh_ratio,
            min_pixels=self.min_pixels)

    def _one(self, img):
        import numpy as np
        from PIL import Image, ImageOps
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        best_w, best_h, n_vit_h, n_vit_w, n_llm_h, n_llm_w, stretch = (
            self.geometry(img.width, img.height))
        if stretch:
            image = img.resize((best_w, best_h), Image.Resampling.BICUBIC)
        else:
            image = ImageOps.pad(img, (best_w, best_h),
                                 method=Image.Resampling.BICUBIC,
                                 color=(127, 127, 127))
        x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        mean = np.array(self.image_mean, dtype=np.float32)[:, None, None]
        std = np.array(self.image_std, dtype=np.float32)[:, None, None]
        x = (x - mean) / std                                   # [C, H, W]
        p = self.patch_size
        c = x.shape[0]
        patches = x.reshape(c, n_vit_h, p, n_vit_w, p)
        patches = patches.transpose(1, 3, 0, 2, 4)             # (h, w, c, ph, pw)
        patches = patches.reshape(n_vit_h * n_vit_w, c * p * p)
        return patches, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)

    def __call__(self, images, **kwargs):
        import numpy as np
        flat = _PixtralGgufImageProcessor._flatten(images)
        vecs, metas = [], []
        for img in flat:
            v, meta = self._one(img)
            vecs.append(v)
            metas.append(meta)
        return {
            "pixel_values": np.concatenate(vecs, axis=0),
            "image_meta": np.array(metas, dtype=np.int64).reshape(-1, 4),
        }


def _synthesize_deepseek4v_processor(tokenizer, mm_meta: dict, config: dict):
    """Build the DeepSeek-V4-Flash-Vision-Exp processor from the GGUFs alone.

    The chat template writes one ``<|deepseek_image|>`` placeholder per
    image. The reference (``prepare_vl_inputs``) replaces it with the
    image's token block, ids past the vocab (vocab_size + block type): lead
    PADs to align START, the aligner grid as IMAGE / NEWLINE rows in the
    interleaved layout, PADs, END (``build_image_block``, start position =
    the prompt length so far). The block offsets ride along as
    ``image_spans``, a Python list of absolute [start, end) pairs the text
    tower reads host-side; it is set on the feature after ``to_mlx`` so it
    never becomes an array (the batch engine shape-sniffs arrays)."""
    import numpy as np
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.models.deepseek_v4.chat import string_content
    from gmlx.models.deepseek_v4.image_block import build_image_block

    patch_size = _mm_int(mm_meta, "clip.vision.patch_size")
    ratio = _mm(mm_meta, "clip.vision.projector.scale_factor")
    min_pixels = _mm(mm_meta, "clip.vision.image_min_pixels")
    image_mean = _mm_floats(mm_meta, "clip.vision.image_mean") or [0.5, 0.5, 0.5]
    image_std = _mm_floats(mm_meta, "clip.vision.image_std") or [0.5, 0.5, 0.5]
    if len(image_mean) == 1:
        image_mean = image_mean * 3
    if len(image_std) == 1:
        image_std = image_std * 3
    vocab_size = int(config.get("vocab_size") or 129280)
    image_token_id = int(config.get("image_token_id") or DEEPSEEK4V_IMAGE_TOKEN_ID)

    image_processor = _DeepseekV4VGgufImageProcessor(
        image_mean=image_mean, image_std=image_std, patch_size=patch_size,
        downsample_ratio=int(ratio) if ratio is not None else 3,
        min_pixels=int(min_pixels) if min_pixels is not None else 147456)

    class DeepseekV4VProcessor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token = DEEPSEEK4V_IMAGE_TOKEN
        image_token_id: ClassVar[int]       # set below
        vocab_size: ClassVar[int]

        # The template reads list content only on user turns (see
        # gmlx.models.deepseek_v4.chat).
        def apply_chat_template(self, conversation, *args, **kwargs):
            return super().apply_chat_template(
                string_content(conversation), *args, **kwargs)

        # Images and text only; the base signature also names videos and
        # audio, which reach the tokenizer through kwargs here.
        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, **kwargs):
            if text is None and images is None:
                raise ValueError("You must provide either text or images.")
            if isinstance(text, str):
                text = [text]

            image_inputs = {}
            metas = []
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                metas = [tuple(int(v) for v in row)
                         for row in image_inputs["image_meta"]]

            kwargs.pop("return_tensors", None)
            data = dict(image_inputs)
            spans = []
            if text is not None:
                bos = getattr(self.tokenizer, "bos_token", None)
                if bos and all(t.startswith(bos) for t in text):
                    # The template already emits BOS; never add a second.
                    kwargs.setdefault("add_special_tokens", False)
                enc = self.tokenizer(text, **kwargs)
                rows = [[int(t) for t in row] for row in enc["input_ids"]]
                if metas and len(rows) != 1:
                    raise ValueError(
                        "deepseek_v4_vl image prompts run single-row")
                if metas:
                    rows[0], spans = self._expand(rows[0], metas)
                if len({len(r) for r in rows}) == 1:
                    data["input_ids"] = np.array(rows, dtype=np.int64)
                    data["attention_mask"] = np.ones_like(data["input_ids"])
                else:
                    data.update(enc)
            feature = BatchFeature(data=to_mlx(data))
            if spans:
                feature["image_spans"] = spans
            return feature

        def _expand(self, ids, metas):
            out, spans, index = [], [], 0
            for tok in ids:
                if tok != self.image_token_id:
                    out.append(tok)
                    continue
                if index >= len(metas):
                    raise ValueError(
                        f"{index + 1} image placeholders but {len(metas)} "
                        "images")
                _n_vit_h, _n_vit_w, n_llm_h, n_llm_w = metas[index]
                index += 1
                types, _perm = build_image_block(n_llm_h, n_llm_w, len(out))
                spans.append([len(out), len(out) + len(types)])
                out.extend(self.vocab_size + int(t) for t in types)
            if index != len(metas):
                raise ValueError(
                    f"{index} image placeholders but {len(metas)} images")
            return out, spans

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + list(self.image_processor.model_input_names)))

    DeepseekV4VProcessor.image_token_id = image_token_id
    DeepseekV4VProcessor.vocab_size = vocab_size
    processor = DeepseekV4VProcessor(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))


    return _attach_streaming_helpers(processor, tokenizer)


class _DeepseekV41VGgufImageProcessor(ImageProcessingMixin):
    """Torch-free DeepSeek-V4.1-Flash-Vision image preprocessing (numpy +
    PIL only), a port of the checkpoint's ``inference/image_processor.py``
    ``load_image``. Same pixel path as V4 with two differences: the token
    budget covers the whole block (there are no lead pads to reserve), and
    the reference normalizes with a fixed 0.5 mean / 0.5 std rather than
    mmproj values, which this mmproj does not carry.

    Returns ``pixel_values`` [N_patches, C*ph*pw] for all images stacked in
    order and ``image_meta`` [n_img, 4] = (n_vit_h, n_vit_w, n_llm_h,
    n_llm_w)."""

    model_input_names = ["pixel_values", "image_meta"]

    def __init__(self, patch_size=14, downsample_ratio=3, max_n_token=1024,
                 min_pixels=295936, max_wh_ratio=None,
                 image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5)):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.downsample_ratio = int(downsample_ratio)
        self.max_n_token = int(max_n_token)
        self.min_pixels = int(min_pixels)
        self.max_wh_ratio = int(max_wh_ratio) if max_wh_ratio else None

    def geometry(self, width: int, height: int):
        from gmlx.models.deepseek_v41.image_block import plan_image_grid
        return plan_image_grid(
            width, height, patch_size=self.patch_size,
            downsample_ratio=self.downsample_ratio,
            max_n_token=self.max_n_token, min_pixels=self.min_pixels,
            max_wh_ratio=self.max_wh_ratio)

    def _one(self, img):
        import numpy as np
        from PIL import Image, ImageOps
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        n_llm_h, n_llm_w, best_h, best_w = self.geometry(img.width, img.height)
        p = self.patch_size
        n_vit_h, n_vit_w = best_h // p, best_w // p
        if self.max_wh_ratio is not None and \
                img.width >= self.max_wh_ratio * img.height:
            image = img.resize((best_w, best_h), Image.Resampling.BICUBIC)
        else:
            image = ImageOps.pad(img, (best_w, best_h),
                                 method=Image.Resampling.BICUBIC,
                                 color=(127, 127, 127))
        x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        mean = np.array(self.image_mean, dtype=np.float32)[:, None, None]
        std = np.array(self.image_std, dtype=np.float32)[:, None, None]
        x = (x - mean) / std                                   # [C, H, W]
        c = x.shape[0]
        patches = x.reshape(c, n_vit_h, p, n_vit_w, p)
        patches = patches.transpose(1, 3, 0, 2, 4)             # (h, w, c, ph, pw)
        patches = patches.reshape(n_vit_h * n_vit_w, c * p * p)
        return patches, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)

    def __call__(self, images, **kwargs):
        import numpy as np
        flat = _PixtralGgufImageProcessor._flatten(images)
        vecs, metas = [], []
        for img in flat:
            v, meta = self._one(img)
            vecs.append(v)
            metas.append(meta)
        return {
            "pixel_values": np.concatenate(vecs, axis=0),
            "image_meta": np.array(metas, dtype=np.int64).reshape(-1, 4),
        }


def _synthesize_deepseek41v_processor(tokenizer, mm_meta: dict, config: dict):
    """Build the DeepSeek-V4.1-Flash-Vision processor from the GGUFs alone.

    The chat template writes one ``<|deepseek_image|>`` placeholder per
    image. The reference (``prepare_vl_inputs``) replaces it with the
    image's token block; gmlx spells the block types as ids past the vocab
    (vocab_size + type) so one id stream carries the layout. V4.1 attends
    causally and pools nothing, so the block needs no start position and no
    ``image_spans``: the container tells image slots apart by id alone."""
    import numpy as np
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.models.deepseek_v4.chat import string_content
    from gmlx.models.deepseek_v41.image_block import build_image_block

    arch = "deepseek4-vision"
    patch_key = (f"{arch}.patch_size"
                 if mm_meta.get("general.architecture") == arch
                 else "clip.vision.patch_size")
    vision = (config.get("vision_config") or {})
    image_processor = _DeepseekV41VGgufImageProcessor(
        patch_size=vision.get("patch_size") or _mm_int(mm_meta, patch_key),
        downsample_ratio=vision.get("downsample_ratio") or 3,
        max_n_token=vision.get("max_n_token") or 1024,
        min_pixels=vision.get("min_pixels") or 295936,
        max_wh_ratio=vision.get("max_wh_ratio"))
    vocab_size = int(config.get("vocab_size") or 129280)
    image_token_id = int(
        config.get("image_token_id") or DEEPSEEK41V_IMAGE_TOKEN_ID)

    class DeepseekV41VProcessor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token = DEEPSEEK41V_IMAGE_TOKEN
        image_token_id: ClassVar[int]       # set below
        vocab_size: ClassVar[int]

        # The template reads list content only on user turns (see
        # gmlx.models.deepseek_v4.chat).
        def apply_chat_template(self, conversation, *args, **kwargs):
            return super().apply_chat_template(
                string_content(conversation), *args, **kwargs)

        # Images and text only; the base signature also names videos and
        # audio, which reach the tokenizer through kwargs here.
        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, **kwargs):
            if text is None and images is None:
                raise ValueError("You must provide either text or images.")
            if isinstance(text, str):
                text = [text]

            image_inputs = {}
            metas = []
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                metas = [tuple(int(v) for v in row)
                         for row in image_inputs["image_meta"]]

            kwargs.pop("return_tensors", None)
            data = dict(image_inputs)
            if text is not None:
                bos = getattr(self.tokenizer, "bos_token", None)
                if bos and all(t.startswith(bos) for t in text):
                    # The template already emits BOS; never add a second.
                    kwargs.setdefault("add_special_tokens", False)
                enc = self.tokenizer(text, **kwargs)
                rows = [[int(t) for t in row] for row in enc["input_ids"]]
                if metas and len(rows) != 1:
                    raise ValueError(
                        "deepseek_v41_vl image prompts run single-row")
                if metas:
                    rows[0] = self._expand(rows[0], metas)
                if len({len(r) for r in rows}) == 1:
                    data["input_ids"] = np.array(rows, dtype=np.int64)
                    data["attention_mask"] = np.ones_like(data["input_ids"])
                else:
                    data.update(enc)
            return BatchFeature(data=to_mlx(data))

        def _expand(self, ids, metas):
            out, index = [], 0
            for tok in ids:
                if tok != self.image_token_id:
                    out.append(tok)
                    continue
                if index >= len(metas):
                    raise ValueError(
                        f"{index + 1} image placeholders but {len(metas)} "
                        "images")
                _n_vit_h, _n_vit_w, n_llm_h, n_llm_w = metas[index]
                index += 1
                types, _perm = build_image_block(n_llm_h, n_llm_w)
                out.extend(self.vocab_size + int(t) for t in types)
            if index != len(metas):
                raise ValueError(
                    f"{index} image placeholders but {len(metas)} images")
            return out

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + list(self.image_processor.model_input_names)))

    DeepseekV41VProcessor.image_token_id = image_token_id
    DeepseekV41VProcessor.vocab_size = vocab_size
    processor = DeepseekV41VProcessor(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))


    return _attach_streaming_helpers(processor, tokenizer)


class _HyV4FlashGgufImageProcessor(ImageProcessingMixin):
    """Torch-free Hy4-flash image preprocessing (numpy and PIL), after the
    reference image processor. One image is one grid at its own aspect
    ratio: both edges go to a multiple of patch_size * merge_size inside
    the pixel budget, with no tiles and no padding.

    Returns ``pixel_values`` [N_patches, C*ph*pw] for all images stacked in
    order and ``image_patch_grid`` [n_img, 2] = (n_h, n_w) patches."""

    model_input_names = ["pixel_values", "image_patch_grid"]

    def __init__(self, patch_size=16, merge_size=2, min_pixels=4096,
                 max_pixels=4194304, image_mean=(0.5, 0.5, 0.5),
                 image_std=(0.5, 0.5, 0.5)):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    def resized(self, width: int, height: int) -> tuple[int, int]:
        """The (height, width) an image is resized to."""
        factor = self.patch_size * self.merge_size
        if max(height, width) / min(height, width) > 200:
            raise ValueError(
                f"image {width}x{height}: the aspect ratio must be at most "
                "200")
        # Python's round, half to even, as the reference.
        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        if h_bar * w_bar > self.max_pixels:
            beta = math.sqrt(height * width / self.max_pixels)
            h_bar = max(factor, math.floor(height / beta / factor) * factor)
            w_bar = max(factor, math.floor(width / beta / factor) * factor)
        elif h_bar * w_bar < self.min_pixels:
            beta = math.sqrt(self.min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    def _one(self, img):
        import numpy as np
        from PIL import Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        h_bar, w_bar = self.resized(img.width, img.height)
        p = self.patch_size
        n_h, n_w = h_bar // p, w_bar // p
        image = img.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
        x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        mean = np.array(self.image_mean, dtype=np.float32)[:, None, None]
        std = np.array(self.image_std, dtype=np.float32)[:, None, None]
        x = (x - mean) / std                                   # [C, H, W]
        c = x.shape[0]
        patches = x.reshape(c, n_h, p, n_w, p)
        patches = patches.transpose(1, 3, 0, 2, 4)             # (h, w, c, ph, pw)
        return patches.reshape(n_h * n_w, c * p * p), (n_h, n_w)

    def __call__(self, images, **kwargs):
        import numpy as np
        vecs, grids = [], []
        for img in _PixtralGgufImageProcessor._flatten(images):
            v, grid = self._one(img)
            vecs.append(v)
            grids.append(grid)
        return {
            "pixel_values": np.concatenate(vecs, axis=0),
            "image_patch_grid": np.array(grids, dtype=np.int64).reshape(-1, 2),
        }


def _synthesize_hy4flash_processor(tokenizer, mm_meta: dict, config: dict):
    """Build the Hy4-flash processor from the GGUFs alone.

    The chat template writes one image pad token per image, between the
    image start and end tokens. The reference repeats the pad once per
    image slot; gmlx writes each slot's kind as an id past the vocab
    (vocab_size + kind, gmlx.models.hy_v4_flash.positions), so the text
    tower can tell an image's rows and columns from the ids of any prefill
    chunk."""
    import numpy as np
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.models.hy_v4_flash.positions import image_slot_kinds

    def _floats(key):
        v = mm_meta.get(key)
        return [float(x) for x in v] if v else [0.5, 0.5, 0.5]

    vision = (config.get("vision_config") or {})
    image_processor = _HyV4FlashGgufImageProcessor(
        patch_size=vision.get("patch_size")
        or _mm_int(mm_meta, "clip.vision.patch_size"),
        merge_size=vision.get("spatial_merge_size")
        or _mm_int(mm_meta, "clip.vision.spatial_merge_size"),
        min_pixels=_mm_int(mm_meta, "clip.vision.image_min_pixels"),
        max_pixels=_mm_int(mm_meta, "clip.vision.image_max_pixels"),
        image_mean=_floats("clip.vision.image_mean"),
        image_std=_floats("clip.vision.image_std"))
    vocab_size = int(config["vocab_size"])
    image_token_id = int(
        config.get("image_token_id") or HY4FLASH_IMAGE_PAD_TOKEN_ID)

    class HyV4FlashProcessor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token_id: ClassVar[int]       # set below
        vocab_size: ClassVar[int]

        # Images and text only; the base signature also names videos and
        # audio, which reach the tokenizer through kwargs here.
        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, **kwargs):
            if text is None and images is None:
                raise ValueError("You must provide either text or images.")
            if isinstance(text, str):
                text = [text]

            image_inputs = {}
            grids = []
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                grids = [tuple(int(v) for v in row)
                         for row in image_inputs["image_patch_grid"]]

            kwargs.pop("return_tensors", None)
            data = dict(image_inputs)
            if text is not None:
                bos = getattr(self.tokenizer, "bos_token", None)
                if bos and all(t.startswith(bos) for t in text):
                    # The template already emits BOS; never add a second.
                    kwargs.setdefault("add_special_tokens", False)
                enc = self.tokenizer(text, **kwargs)
                rows = [[int(t) for t in row] for row in enc["input_ids"]]
                if grids and len(rows) != 1:
                    raise ValueError(
                        "hy_v4_flash_vl image prompts run single-row")
                if grids:
                    rows[0] = self._expand(rows[0], grids)
                if len({len(r) for r in rows}) == 1:
                    data["input_ids"] = np.array(rows, dtype=np.int64)
                    data["attention_mask"] = np.ones_like(data["input_ids"])
                else:
                    data.update(enc)
            return BatchFeature(data=to_mlx(data))

        def _expand(self, ids, grids):
            merge = self.image_processor.merge_size
            out, index = [], 0
            for tok in ids:
                if tok != self.image_token_id:
                    out.append(tok)
                    continue
                if index >= len(grids):
                    raise ValueError(
                        f"{index + 1} image placeholders but {len(grids)} "
                        "images")
                n_h, n_w = grids[index]
                index += 1
                out.extend(
                    self.vocab_size + kind
                    for kind in image_slot_kinds(n_h // merge, n_w // merge))
            if index != len(grids):
                raise ValueError(
                    f"{index} image placeholders but {len(grids)} images")
            return out

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + list(self.image_processor.model_input_names)))

    HyV4FlashProcessor.image_token_id = image_token_id
    HyV4FlashProcessor.vocab_size = vocab_size
    processor = HyV4FlashProcessor(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))

    return _attach_streaming_helpers(processor, tokenizer)


class _Inkling2GgufImageProcessor(ImageProcessingMixin):
    """Torch-free Inkling 2 image preprocessing (numpy and PIL), after
    ``mtmd_image_preprocessor_inkling2v`` (llama.cpp ``mtmd-image.cpp``).

    An image keeps its size unless its edges, rounded up to whole cells of
    patch_size * merge_size pixels, pass the token cap. Then it is resized
    (bicubic, aspect kept) to fit. The bottom and right edges are padded to
    whole cells with the raw value -1, and every pixel is normalized after
    the padding, so the padding is not zero.

    Returns ``pixel_values`` [n_img, C, H, W], each image at the top left
    of the batch's largest size, and ``image_sizes`` (h, w) per image."""

    model_input_names = ["pixel_values", "image_sizes"]

    def __init__(self, image_mean, image_std, patch_size=20,
                 spatial_merge_size=2, max_image_tokens=4096):
        super().__init__()
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.max_image_tokens = int(max_image_tokens)
        self.cell = self.patch_size * self.spatial_merge_size
        self.max_pixels = self.max_image_tokens * self.cell * self.cell
        self.size = {"height": self.cell, "width": self.cell}

    def soft_tokens(self, height: int, width: int) -> int:
        """Image rows a preprocessed ``height`` x ``width`` image takes."""
        return (height // self.cell) * (width // self.cell)

    def _aligned(self, n: int) -> int:
        return -(-n // self.cell) * self.cell

    def resized(self, width: int, height: int) -> tuple[int, int] | None:
        """The (width, height) an image is resized to, or None to keep it.
        ``calc_size_preserved_ratio`` with the cap and no floor. Unlike
        llama.cpp, a very thin image also keeps the cap."""
        if self._aligned(width) * self._aligned(height) <= self.max_pixels:
            return None
        cell = self.cell

        def rounded(x: float) -> int:
            return max(cell, int(math.floor(x / cell + 0.5)) * cell)

        w_bar, h_bar = rounded(width), rounded(height)
        if w_bar * h_bar > self.max_pixels:
            beta = math.sqrt(height * width / self.max_pixels)
            h_bar = max(cell, math.floor(height / beta / cell) * cell)
            w_bar = max(cell, math.floor(width / beta / cell) * cell)
        # A very thin image keeps a one-cell short edge, so its long edge
        # alone can pass the cap. Cut the long edge to keep the cap.
        if w_bar * h_bar > self.max_pixels:
            if w_bar >= h_bar:
                w_bar = self.max_pixels // h_bar // cell * cell
            else:
                h_bar = self.max_pixels // w_bar // cell * cell
        return w_bar, h_bar

    def _one(self, img):
        import numpy as np
        from PIL import Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        size = self.resized(img.width, img.height)
        if size is not None:
            img = img.resize(size, Image.Resampling.BICUBIC)
        w, h = img.width, img.height
        hp, wp = self._aligned(h), self._aligned(w)
        raw = np.full((hp, wp, 3), -1.0, dtype=np.float32)
        raw[:h, :w] = np.asarray(img, dtype=np.float32)
        mean = np.array(self.image_mean, dtype=np.float32) * 255.0
        std = np.array(self.image_std, dtype=np.float32) * 255.0
        return np.transpose((raw - mean) / std, (2, 0, 1)), (hp, wp)

    def __call__(self, images, **kwargs):
        import numpy as np
        processed, sizes = [], []
        for img in _PixtralGgufImageProcessor._flatten(images):
            chw, hw = self._one(img)
            processed.append(chw)
            sizes.append(hw)
        max_h = max(s[0] for s in sizes)
        max_w = max(s[1] for s in sizes)
        batch = np.zeros((len(processed), 3, max_h, max_w), dtype=np.float32)
        for i, (chw, (h, w)) in enumerate(zip(processed, sizes)):
            batch[i, :, :h, :w] = chw
        return {"pixel_values": batch, "image_sizes": sizes}


def _synthesize_inkling2_processor(tokenizer, mm_meta: dict):
    """Build the Inkling 2 processor from the GGUFs alone.

    The chat template writes ``<|content_image|><|unused_200054|>`` per
    image. The processor repeats the placeholder once per image row, and
    the container puts the tower's rows there. The 4096-token cap is a
    clip.cpp arch constant (``set_limit_image_tokens(1, 4096)``)."""
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.processing_utils import ProcessorMixin

    from gmlx._vendor.mlx_vlm.models.base import to_mlx

    from gmlx.upstream.single_bos_fix import (
        KWARGS_REACH_TOKENIZER,
        drops_duplicate_bos,
    )

    image_processor = _Inkling2GgufImageProcessor(
        image_mean=_mm_floats(mm_meta, "clip.vision.image_mean")
        or [0.5, 0.5, 0.5],
        image_std=_mm_floats(mm_meta, "clip.vision.image_std")
        or [0.5, 0.5, 0.5],
        patch_size=_mm_int(mm_meta, "clip.vision.patch_size"),
        spatial_merge_size=_mm_int(mm_meta, "clip.vision.spatial_merge_size"),
        max_image_tokens=4096)

    class Inkling2Processor(ProcessorMixin):
        attributes = ["image_processor", "tokenizer"]
        image_processor_class = "AutoImageProcessor"
        tokenizer_class = "AutoTokenizer"

        image_token = INKLING2_IMAGE_TOKEN

        # Images and text only; the base signature also names videos and
        # audio, which reach the tokenizer through kwargs here.
        def __call__(  # pyright: ignore[reportIncompatibleMethodOverride]
                self, images=None, text=None, **kwargs):
            if text is None and images is None:
                raise ValueError("You must provide either text or images.")
            if isinstance(text, str):
                text = [text]
            image_inputs = {}
            if images is not None:
                if not isinstance(images, (list, tuple)):
                    images = [images]
                image_inputs = self.image_processor(images)
                if text is not None:
                    text = self._expand(text, image_inputs["image_sizes"])
            kwargs.pop("return_tensors", None)
            data = dict(image_inputs)
            if text is not None:
                if drops_duplicate_bos(self, text):
                    kwargs.setdefault("add_special_tokens", False)
                data = {**self.tokenizer(text, **kwargs), **data}
            return BatchFeature(data=to_mlx(data))

        def _expand(self, texts, sizes):
            """Repeat each placeholder once per row of its image. Sizes are
            taken in order across the batch, as the images were."""
            out, index = [], 0
            for sample in texts:
                parts = sample.split(self.image_token)
                rebuilt = parts[0]
                for part in parts[1:]:
                    if index >= len(sizes):
                        raise ValueError(
                            f"{index + 1} image placeholders but "
                            f"{len(sizes)} images")
                    h, w = sizes[index]
                    index += 1
                    rebuilt += (self.image_token
                                * self.image_processor.soft_tokens(h, w))
                    rebuilt += part
                out.append(rebuilt)
            if index != len(sizes):
                raise ValueError(
                    f"{index} image placeholders but {len(sizes)} images")
            return out

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self.tokenizer.decode(*args, **kwargs)

        @property
        def model_input_names(self):
            return list(dict.fromkeys(
                list(self.tokenizer.model_input_names)
                + list(self.image_processor.model_input_names)))

    setattr(Inkling2Processor, KWARGS_REACH_TOKENIZER, True)
    processor = Inkling2Processor(
        image_processor=image_processor, tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None))
    return _attach_streaming_helpers(processor, tokenizer)


def _swap_spec_language_model(model, model_type: str, *, log) -> None:
    """Replace ``model.language_model`` with the spec-capable class the text
    MTP path builds (``_vlm_spec_language_model``), constructed from the
    VLM's REAL ModelConfig (real vision_config -> get_rope_index mrope stays
    correct on image turns). Must run before weight install: owned trees are
    parameter-identical to stock, so the fresh tree loads the same remapped
    names. Vendored and owned archs (muse_glimmer / glm5_next / qwen4_exp /
    gemma4) carry their hooks natively and have no row."""
    row = _vlm_spec_language_model(model_type)
    if row is None:
        return
    cls, build_lm = row
    if isinstance(model.language_model, cls):
        return
    model.language_model = build_lm(model.config)
    log(f"[vlm] spec target: language_model -> {cls.__name__}")


# The containers whose own sanitize runs at load: it applies the text
# tower's transforms under language_model.*, which the text path gets
# from sanitize=True (see load_vlm_model).
_SANITIZED_VLM_TYPES = ("deepseek_v4_vl", "deepseek_v41_vl", HY4FLASH_VISION, HY4_VISION,
                        INKLING2_VISION, MINIMAX_M3_VISION, NEMOCHONK_VISION)


# Public entry point


@loadlog.seeds
@rope_scaling.scoped
@clear_joined_after
def load_vlm_model(
    gguf_path: str,
    mmproj_path: str,
    *,
    hf_source: str | None = None,
    arch: str | None = None,
    zero_copy: bool = True,
    verbose: bool = False,
    return_tokenizer: bool = False,
    spec_target: bool = False,
    rope_override: rope_scaling.RopeOverride | None = None,
    decision: bool = False,
    segment=None,
    vlm_config: dict | None = None,
):
    """Load a K-quant LLM GGUF + an mmproj GGUF into an mlx-vlm ``Model``.

    Returns ``(model, config, processor)``. The processor (image preprocessing +
    tokenizer + chat template) is synthesized from the two GGUFs by default - no
    HF download. ``hf_source`` is an optional override (HF repo id or local dir)
    for the rare case a GGUF lacks a usable chat template or processor params.
    The model drives under ``mlx_vlm.generate(model, processor, prompt,
    image=...)``.

    ``return_tokenizer=True`` also returns the raw GGUF text tokenizer (the one
    the processor wraps, carrying ``_gguf_eos_token_ids``) as a 4th element, so
    the VLMxMTP path can wrap it in a ``TokenizerWrapper`` for the text-only
    speculative walk exactly like the text loader does.

    ``spec_target=True`` (the VLMxMTP loader) replaces ``.language_model``
    before weights install with the spec-capable class the text MTP path
    builds (``_vlm_spec_language_model``), constructed from the VLM's real
    config so mrope on image turns stays correct. Plain loads are
    byte-identical to before the seam existed.

    ``decision=True``: the caller runs the decision forward, so a decision
    model loads (``gmlx.load.decision``); every other caller gets
    ``DecisionModelOnly`` for one.

    ``segment`` (``gmlx.cluster.segment.Segment``, starting at layer 0)
    loads the coordinator's share of a split model: the towers, the
    embedding, the head and the language model's layers of the segment.
    The text tensors of the other layers are not read, and those layers
    are pruned before the weights load. ``vlm_config`` is the container's
    config every Mac of the split builds (``gmlx.cluster.vision``), used
    in place of the one synthesized here.
    """
    _log = loadlog.verbose_print

    # A prompt that opens with BOS is encoded without another.
    from gmlx.upstream.single_bos_fix import install_single_bos_fix
    install_single_bos_fix()

    # 1. LLM GGUF - preflight gates the text arch (llama/gemma4/...) as usual.
    loadlog.stage("reading gguf metadata")
    pf = preflight(gguf_path, arch=arch)
    pf.refuse_decision(decision)
    llm_arch = pf.arch
    widen_eval_tape(llm_arch)
    loadlog.fact("arch", llm_arch)
    loadlog.fact_file_size(pf.shards)
    _log(f"[vlm] llm arch={llm_arch}")
    # The pair must fit before the LLM weights load: a family with no
    # mapping, or an mmproj made for a text model of another width.
    from .headerscan import scan_gguf
    mm_head = scan_gguf(mmproj_path, include_tensors=False).kv
    model_type = resolve_vlm_model_type(llm_arch, mm_head)
    check_mmproj_width(
        scan_gguf(pf.shards[0], include_tensors=False).kv, llm_arch, mm_head)
    loadlog.stage("reading tensors")
    active_before = _active_now()
    extra_skip: list[str] = []
    if segment is not None:
        from gmlx.cluster.segment import wire_skip

        extra_skip = wire_skip(pf.shards, segment)
        _log(f"[segment] layers {segment.start}-{segment.end - 1} of "
             f"{segment.n_layers}: skipping {len(extra_skip)} tensors")
    arrays, kquant_meta, _arch, llm_meta, llm_shapes = load_gguf_wire_bytes(
        gguf_path, zero_copy=zero_copy, shards=pf.shards, arch=llm_arch,
        extra_skip=extra_skip)
    from .loader import merge_indexer_sidecar

    merge_indexer_sidecar(gguf_path, llm_arch, arrays, kquant_meta, llm_meta,
                          llm_shapes, zero_copy=zero_copy, log=_log,
                          keep=None if segment is None else segment.holds)
    arrays, kquant_meta, n_coalesced = coalesce_split_experts(arrays, kquant_meta)
    if n_coalesced:
        _log(f"[vlm] coalesced {n_coalesced} split-expert groups -> stacked _exps")
    # lfm3: the factors hold the full-attention layers' partial rotation.
    # The remap drops the tensor, so copy it out first.
    lfm3_rope = arrays.get("rope_freqs.weight") if llm_arch == "lfm3" else None
    if lfm3_rope is not None:
        import numpy as np

        lfm3_rope = mx.array(np.asarray(lfm3_rope, dtype=np.float32))

    n_head = read_int(llm_meta, f"{llm_arch}.attention.head_count")
    n_head_kv = first_nonzero_int(
        llm_meta, f"{llm_arch}.attention.head_count_kv")

    # 2. mmproj GGUF - plain float metadata, no arch gate (general.architecture=
    #    "clip" is not a buildable text arch).
    loadlog.stage("reading mmproj")
    loadlog.fact("mmproj", True)
    mm_arrays, mm_codecs, _mm_arch, mm_meta, mm_shapes = load_gguf_wire_bytes(
        mmproj_path, zero_copy=zero_copy, expect_quant=False)
    with_audio = bool(mm_meta.get("clip.has_audio_encoder"))
    _log(f"[vlm] model_type={model_type} audio={with_audio}")
    if model_type in ("qwen3_5", "qwen3_5_moe", "minicpmv4_6", "minicpmv4_7",
                      "sensenova_loop"):
        # Pre-M3 launch-ceiling guard for the vendored base ragged decode
        # (ungated 1024-thread kernels) on batched mixed-depth streams.
        # Unconditional: plain VLM builds and the spec_target base fallback
        # both run the base kernels, the owned tree dispatches in-tree, and
        # the installer is idempotent (identity check) - the call costs
        # nothing where the MTP patch set later covers it.
        from gmlx.spec.ragged_decode import install_pre_m3_ragged_guard
        install_pre_m3_ragged_guard()

    # The text tower nests under `language_model.` for most VLMs, but under
    # `thinker.language_model.` for the omni family (vision+audio+text Thinker).
    lm_prefix = ("thinker.language_model" if model_type == "qwen3_omni_moe"
                 else "language_model")
    loadlog.stage("remapping tensors")
    owned_names: set[str] = set()
    hf_weights, hf_kquant_meta, _stats = remap_arrays(
        arrays, kquant_meta, llm_arch,
        target_prefix=lm_prefix, n_head=n_head, n_head_kv=n_head_kv,
        owned_names=owned_names)
    from .wire import strip_nextn_trunk_overflow

    n_nextn = strip_nextn_trunk_overflow(
        hf_weights, hf_kquant_meta, llm_meta, llm_arch)
    if n_nextn:
        _log(f"[vlm] dropped {n_nextn} NextN/MTP block tensors from trunk")

    # 3. vision/audio remap. Float mmproj weights map straight through. A
    #    quantized mmproj keeps the wire bytes of each weight its family maps
    #    unchanged, and its codecs join hf_kquant_meta below, so
    #    install_kquant_modules swaps those tower leaves like LLM leaves.
    vis_weights, skipped, vis_kqmeta = remap_vision_arrays(
        mm_arrays, model_type, with_audio=with_audio, mm_codecs=mm_codecs,
        mm_meta=mm_meta)
    hf_weights.update(vis_weights)

    # 4. synth config + build the mlx-vlm Model (no nn.quantize).
    loadlog.stage("building model")
    if vlm_config is not None:
        if vlm_config.get("model_type") != model_type:
            raise ValueError(f"the split's config is for {vlm_config.get('model_type')!r}, "
                             f"and these files make {model_type!r}")
        config = copy.deepcopy(vlm_config)
    else:
        config = synthesize_vlm_config(
            model_type, llm_meta, llm_shapes, mm_meta,
            mm_tensor_names=set(mm_arrays), mm_shapes=mm_shapes)
    text_config = config.get("text_config", {})
    model, config = build_vlm_model(config)
    loadlog.fact("model_type", config.get("model_type"))
    n_unpacked = unpack_unswappable_tower_weights(model, hf_weights, vis_kqmeta)
    hf_kquant_meta.update(vis_kqmeta)
    n_mapped = sum(1 for k in vis_weights if not k.endswith(".scales"))
    _log(f"[vlm] mmproj: {n_mapped} mapped, {len(skipped)} skipped, "
         f"{len(vis_kqmeta)} kquant"
         + (f", {n_unpacked} dequantized for their modules"
            if n_unpacked else ""))

    from collections import Counter

    loadlog.fact("codecs", Counter(hf_kquant_meta.values()))

    # 4a. spec-target seam: give the VLM the same hook-bearing language model
    #     the text MTP path builds. Runs before weight install, so the swap
    #     needs no weight transfer - and the discarded tower's random init
    #     arrays are never evaluated. The qwen3.5/3.6 container already
    #     holds gmlx.models.qwen35.language's text model, which the spec
    #     swap replaces with the owned classes.
    if spec_target:
        _swap_spec_language_model(model, model_type, log=_log)

    # Bind segment_owner after any language-model swap so pruning targets the
    # active language model rather than the discarded one.
    before_load = None
    if segment is not None:
        from gmlx.cluster.vision import segment_owner

        owner, seg_adapter = segment_owner(model, model_type, vlm_config or config, segment)

        def prune() -> None:
            seg_adapter.prune(owner, segment)
        before_load = prune

    # 3a. GGUF V-head order for asymmetric linear-attention K/V heads
    #     (hybrid SSM+attn text towers, e.g. Qwen3.5/3.6). convert_hf_to_gguf
    #     stores gated-delta V heads tiled, and each layer takes that order
    #     from kv_head_layout in the text config and passes it to its scan.
    #     With the grouped order the recurrent state is built against the
    #     wrong K heads and decode degrades to repetitive garbage even
    #     though the no-cache forward (and dense towers) look fine, so a
    #     tree that would run it is refused.
    require_tiled_gdn(model, text_config)

    # 4b. rope scaling on the text tower (gmlx.load.rope_swap).
    scale_text_rope(model, config)
    if model_type in LFM3_VLM_TYPES:
        if lfm3_rope is None:
            raise ValueError(
                "lfm3: the GGUF has no rope_freqs tensor, which holds the "
                "full-attention layers' rotation")
        rotated = model.language_model.set_full_rope_factors(lfm3_rope)
        _log(f"[vlm] lfm3 full-attention rope rotates {rotated} of "
             f"{text_config.get('head_dim')} dims")

    # 5. swap kquant leaves + load all weights. install_kquant swaps every leaf
    #    whose <path>.weight carries a codec - the LLM text tower always, plus a
    #    quantized mmproj's packed vision/audio matmuls; float mmproj weights have
    #    no codec and stay native. The remap already produced final mlx-vlm names
    #    (text under [thinker.]language_model.model.*, vision/audio under their
    #    towers), so model.sanitize must not run - it would re-prefix text keys.
    # deepseek_v4_vl / deepseek_v41_vl: the container's sanitize applies the
    # text tower's transforms (kquant scale placeholders, wo_a 2D->3D) under
    # language_model.*, which the text path gets from sanitize=True.
    # minimax_m3_vision: the same, for the indexer gating and narrowing.
    # hy_v4_flash_vl, hy_v4_vl: the same, to drop the blocks past the trunk.
    # inkling2_vl: the same, to split the packed loop message queries.
    if segment is None:
        source_key = weights_source_key(*pf.shards, mmproj_path)
    else:
        from .loader import segment_source_key

        source_key = segment_source_key((*pf.shards, mmproj_path), segment)
    _install_and_load(model, hf_weights, hf_kquant_meta, log=_log,
                      sanitize=model_type in _SANITIZED_VLM_TYPES,
                      no_alias=owned_names,
                      **float_dtype_rules(model_type),
                      source_key=source_key,
                      active_before=active_before,
                      deferred_tables=load_table_sources(
                          pf.shards, llm_arch,
                          holds=None if segment is None else segment.holds),
                      hadamard=hadamard_targets_for(
                          llm_meta, llm_arch, llm_shapes),
                      before_load=before_load)
    counts, n_fused_gemv = install_view_rebinds(model, model_type)
    if counts is not None:
        _log(f"[vlm] qwen4_exp: fused GDN decode on {counts['gdn_fused']} "
             f"layers, verify on {counts['gdn_fused_verify']}, b/a cat on "
             f"{counts['gdn_ba_cat']}")
    if n_fused_gemv:
        _log(f"[vlm] gemv row fusion on {n_fused_gemv} projection pairs")
    # After the rebinds, as in load_model: they leave their members as lazy
    # views on this thread's stream, and the server loads on one thread
    # and generates on another.
    materialize_module_arrays(model)
    warm_family_kernels(model, model_type, activation_dtype(model_type), _log)

    # 5. processor (image preprocessing + tokenizer + chat template). Synthesized
    #    from the two GGUFs by default (the LLM GGUF carries the tokenizer + chat
    #    template + marker tokens; the mmproj carries the vision preprocessing
    #    params). hf_source is an optional override only.
    loadlog.stage("building processor")
    if hf_source:
        _log(f"[vlm] processor: hf_source override {hf_source!r}")
        from pathlib import Path

        from gmlx._vendor.mlx_vlm.utils import load_processor
        # Resolve to a local dir of *config* files only - never the safetensors
        # weights (the GGUF supplies those), unlike mlx-vlm's get_model_path.
        src = Path(hf_source)
        if not src.exists():
            from gmlx.serve.hf_cache import cached_snapshot, network_fetch_allowed
            with network_fetch_allowed():
                src = Path(cached_snapshot(
                    hf_source,
                    allow_patterns=["*.json", "*.txt", "*.model", "*.tiktoken",
                                    "*.jinja", "*.py"]))
        processor = load_processor(src)
        mtp_tokenizer = getattr(processor, "tokenizer", None)
    else:
        from .tokenizer import (
            bundled_chat_template_for_arch,
            load_tokenizer_from_gguf,
        )
        tokenizer = load_tokenizer_from_gguf(
            llm_meta, llm_arch,
            chat_template_override=bundled_chat_template_for_arch(llm_arch))
        processor = _synthesize_vlm_processor(
            model_type, tokenizer, mm_meta, config=config)
        mtp_tokenizer = tokenizer
        # A processor that reads arrays of the loaded model takes them here.
        bind = getattr(processor, "bind_model", None)
        if callable(bind):
            bind(model)
        _log("[vlm] processor: synthesized from GGUF (no download)")
    if model_type in LFM3_VLM_TYPES:
        # The head masks the speech markers and the media placeholders,
        # so no text path can sample them.
        from gmlx.models.lfm3.model import suppressed_token_ids

        model.language_model.set_suppressed_tokens(
            suppressed_token_ids(processor.tokenizer.get_vocab()))
    collect_after_load()
    from gmlx.gen.prefill_decay import note_resident_model

    note_resident_model(model)
    if return_tokenizer:
        return model, config, processor, mtp_tokenizer
    return model, config, processor


@loadlog.seeds
@clear_joined_after
def load_vlm_segment(gguf_path: str, config: dict, segment, *, zero_copy: bool = True,
                     verbose: bool = False, on_read=None):
    """Layers ``segment`` of the language model of a split VLM, on a Mac
    that runs no tower and may hold no mmproj. ``config`` is the
    container's config as the coordinator builds it (its LOAD carries
    it), so every Mac of the split runs the same language model class.
    The container is built from it, its towers and the other Macs' layers
    are pruned before the weights load, and only the segment's tensors of
    the text GGUF are read.

    Returns ``(owner, adapter)``: the language model and its cluster
    adapter. Raises ClusterRefusal for a container type no split covers,
    or a layer count other than the one the segment was planned for."""
    from gmlx.cluster import vision
    from gmlx.cluster.segment import wire_skip

    from .loader import merge_indexer_sidecar, segment_source_key
    from .populate import maybe_populate_for_load, wait_for

    _log = loadlog.verbose_print
    model_type = str(config["model_type"])
    loadlog.stage("reading gguf metadata")
    pf = preflight(gguf_path)
    llm_arch = pf.arch
    maybe_populate_for_load(pf.shards, log=_log, keep=segment.holds, on_read=on_read)
    loadlog.stage("reading tensors")
    active_before = _active_now()
    extra_skip = wire_skip(pf.shards, segment)
    _log(f"[segment] layers {segment.start}-{segment.end - 1} of {segment.n_layers} "
         f"of a {model_type} language model: skipping {len(extra_skip)} tensors")
    arrays, kquant_meta, _arch, llm_meta, llm_shapes = load_gguf_wire_bytes(
        gguf_path, zero_copy=zero_copy, shards=pf.shards, arch=llm_arch,
        extra_skip=extra_skip)
    merge_indexer_sidecar(gguf_path, llm_arch, arrays, kquant_meta, llm_meta,
                          llm_shapes, zero_copy=zero_copy, log=_log, keep=segment.holds)
    arrays, kquant_meta, _n = coalesce_split_experts(arrays, kquant_meta)
    owned_names: set[str] = set()
    hf_weights, hf_kquant_meta, _stats = remap_arrays(
        arrays, kquant_meta, llm_arch, target_prefix=vision.lm_path(model_type),
        n_head=read_int(llm_meta, f"{llm_arch}.attention.head_count"),
        n_head_kv=first_nonzero_int(llm_meta, f"{llm_arch}.attention.head_count_kv"),
        owned_names=owned_names)

    loadlog.stage("building model")
    model, built = build_vlm_model(copy.deepcopy(config))
    loadlog.fact("model_type", model_type)
    owner, adapter = vision.segment_owner(model, model_type, config, segment)
    require_tiled_gdn(model, built.get("text_config", {}))
    scale_text_rope(model, built)

    def prune():
        vision.prune_towers(model, model_type)
        adapter.prune(owner, segment)

    _install_and_load(model, hf_weights, hf_kquant_meta, log=_log,
                      sanitize=model_type in _SANITIZED_VLM_TYPES,
                      no_alias=owned_names,
                      **float_dtype_rules(model_type),
                      source_key=segment_source_key(pf.shards, segment),
                      active_before=active_before,
                      deferred_tables=load_table_sources(pf.shards, llm_arch,
                                                         holds=segment.holds),
                      hadamard=hadamard_targets_for(llm_meta, llm_arch, llm_shapes),
                      before_load=prune)
    install_view_rebinds(model, model_type)
    materialize_module_arrays(model)
    wait_for(pf.shards, log=_log)
    collect_after_load()
    if owner is not model:
        import weakref

        # Transfer container-level load metadata onto the returned language-model
        # owner so dropping the VLM wrapper keeps weights keys and expert-store
        # back-references alive.
        for attr in ("_kq_weights_key", "_kq_resident_arrays"):
            if attr in model.__dict__:
                object.__setattr__(owner, attr, model.__dict__[attr])
        for _, mod in owner.named_modules():
            src = mod.__dict__.get("_kq_store_src")
            if (isinstance(src, tuple) and len(src) == 3 and src[2] is not None
                    and src[2]() is model):
                object.__setattr__(mod, "_kq_store_src",
                                   (src[0], src[1], weakref.ref(owner)))
    from gmlx.gen.prefill_decay import note_resident_model

    note_resident_model(owner)
    return owner, adapter
