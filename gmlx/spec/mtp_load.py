"""MTP (multi-token-prediction) speculative-decode load path.

``load_mtp_model`` / ``load_vlm_mtp_model`` load a target model plus its MTP
drafter (native next-N head, gemma4 assistant GGUF, or the deepseek4 MTP
block) and install the verify-path runtime patches the speculative round
needs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import re
import sys
from typing import Any, Callable, cast

import mlx.core as mx
import mlx.nn as nn

import mlx_kquant as kq

import gmlx.load.loadlog as loadlog
from gmlx.load import expert_store
import gmlx.load.rope_scaling as rope_mod
import gmlx.load.rope_swap as rope_swap
from gmlx.load.dtypes import activation_dtype, activation_dtype_name
from gmlx.device import cpu_default_device
from gmlx.envflags import env_float, env_int
from gmlx.upstream.gdn_patches import (
    _patch_dense_head_verify,
    require_tiled_gdn,
)
from gmlx.load.gguf_layout import clear_joined_after, clear_joined_rows
from gmlx.load.gguf_meta import first_nonzero_int, read_int, read_string
from gmlx.load.loader import (
    _FP32_CAST_BY_MODEL_TYPE,
    _FP32_KEEP_BY_MODEL_TYPE,
    _active_now,
    _install_and_load,
    _resolve_chat_template,
    build_model,
    collect_after_load,
    materialize_module_arrays,
    model_is_moe,
    print_inventory,
    warm_family_kernels,
    weights_source_key,
)
from gmlx.load.mtp_target import (
    _MTP_TARGET_HOOKS,
    _MTP_TARGET_HOOKS_BY_TYPE,
    _spec_hook_key,
)
from gmlx.load.wire import (
    load_gguf_wire_bytes,
    remap_arrays,
    remap_gemma4_assistant_arrays,
    remap_mtp_arrays,
)
from gmlx.load.native_fp import _strip_weight
import gmlx.load.arch_table as _arch_table
from gmlx.load.populate import maybe_populate_for_load
from gmlx.load.populate import wait_for as wait_for_populate
from gmlx.load.preflight import preflight, widen_eval_tape
from gmlx.models.qwen35.gdn import prepare_gdn
from gmlx.models.qwen35.owned import is_owned_language_model
from gmlx.load.transforms import coalesce_split_experts


# The widest batch the native head of a dense Qwen target drafts for; a
# wider batch decodes plain, the faster of the two from 3 rows.
_NATIVE_HEAD_WIDTH_CAP = 2

# Per-family MTP batch-width caps, keyed on model_type (NEVER isinstance:
# HyV3MTPDrafter subclasses QwenMTPDrafter, so a class check would hand hy_v3
# the dense-qwen default). Cap = speculate only while the live decode batch
# is this wide; 0 = uncapped. Measured knees: the gemma assistant wins c1/c2
# on the dense 31B (1.83/1.80) and knees at B>=3. Limit = hard ceiling a
# config/env value can never cross, for drafters that raise above it.
#
# These are the DENSE-target defaults. Routed-expert targets are capped to 1 by
# `model_is_moe` regardless of family (see `_stamp_mtp_width_cap`): qwen MoE
# loses at B=2 (0.78x aggregate, d14k max_tokens 1024), and the structural
# check generalizes that to every MoE arch instead of needing a row here per
# checkpoint. The MoE rows below are kept explicit so a target that never
# reaches the structural check still lands on the measured value rather than
# the fallback.
_MTP_WIDTH_CAP_BY_MODEL_TYPE = {
    "qwen3_5": _NATIVE_HEAD_WIDTH_CAP,
    "qwen3_5_text": _NATIVE_HEAD_WIDTH_CAP,
    "sensenova_loop": _NATIVE_HEAD_WIDTH_CAP,
    "qwen3_5_moe": 1,
    "qwen3_5_moe_text": 1,
    "gemma4_assistant": 2,
    "qwen4_exp": 1,
    "deepseek_v41": 1,
}
# B=1-only drafters: DeepseekV4MTPDrafter.reset and HyV3MTPDrafter.make_cache
# both raise on batched left_padding (hy_v3's inject_rows raises outright).
_MTP_WIDTH_LIMIT_BY_MODEL_TYPE = {
    "hy_v3": 1,
    "deepseek_v4": 1,
    "deepseek4": 1,
    "muse_glimmer": 1,
    # Glm5NextMTPDrafter.make_cache raises on batched left_padding.
    "glm5_next": 1,
    # HyV4FlashMTPDrafter.make_cache raises on batched left_padding.
    "hy_v4_flash": 1,
    # The DFlash2 loader stamps hard_limit=1 for every target outside
    # _DFLASH2_BATCH_LIMIT.
    "ricursive": 1,
    # NemochonkMTPDrafter.make_cache raises on batched left_padding.
    "nemochonk": 1,
}
# The Qwen4 native head batches up to 8 rows: its verify goes out in layer
# groups as it is built and keeps B x block within 16 rows. Q4_K_S, summed
# tok/s over plain: code 1.35x at 2 streams, 1.23x at 4, 1.15x at 8; prose
# 1.01x to 1.09x. Qwen3.8-Flash-Next, the same model_type, is not measured
# there and keeps 1 (_qwen4exp_width_family).
_QWEN4_MTP_BATCH_CAP = 8
# Unknown arch: cap conservatively rather than opting a new family into the
# losing regime. Uncapped is earned by measurement, not inherited by default.
_MTP_WIDTH_CAP_FALLBACK = 2
# Families that copy from the prompt unless the model's context_copy key
# says otherwise. Inkling 2 gains on verbatim text and holds even elsewhere.
_CONTEXT_COPY_BY_MODEL_TYPE = frozenset({"inkling2"})

# Drafted depth per DFlash round: the GGUF's trained block, capped at 16.
# Verify cost on the 30B target is flat from 8 to 16 rows (the kquant split-K
# tile holds 16 rows in one MMA row-tile). Row 17 starts a second row-tile and
# costs ~55% more.
_MUSE_GLIMMER_DFLASH_BLOCK_DEFAULT = 16
# Drafted depth per round by dflash container. None drafts the GGUF's trained
# block (DFlash2: Qwen3.8 8, Muse 16); --draft-block-size moves it below that.
_DFLASH_BLOCK_DEFAULT = {
    "dflash": _MUSE_GLIMMER_DFLASH_BLOCK_DEFAULT,
    "dflash2": None,
    "dflash_dspark": None,
    "lilicorr": None,
    # Inkling 2 DSpark: 3 drafts a round; its block of 8 is the ceiling.
    "dflash_dspark_inkling2": 4,
}


# Block total per round of a measured drafter, by declared base id; the
# block it was trained with is still the ceiling for --draft-block-size.
_DRAFTER_BLOCK_BY_ID = {
    # MiniCPM-V 4.7 35B-A3B DSpark drafts 3 tokens a round. M3 Max, IQ3_M,
    # greedy: 90 tok/s plain, 43 at its block of 16, 100 at 4 (57% accepted).
    "minicpm-v-4.7-a3b": 4,
}


def _drafter_block_depths(native_total, preferred_total=None) -> tuple[int, int]:
    """Return (deepest block the drafter can produce, depth drafted per round).

    The runtime depth is the family's preferred depth, bounded by the ceiling.
    --draft-block-size moves it at run time.
    """
    native_total = int(native_total)
    preferred = min(int(preferred_total or native_total), native_total)
    return native_total, max(2, min(preferred, native_total))


def _stamp_mtp_width_cap(drafter, model_type: str, *, target=None,
                         hard_limit: int | None = None,
                         measured_cap: int | None = None,
                         log=loadlog.verbose_print):
    """Stamp mtp_width_cap / mtp_width_limit for the runtime gate.

    Call on the raw drafter BEFORE any DrafterAdapter wrap: the adapter
    forwards attribute reads but a setattr would land on the wrapper.
    A routed-expert ``target`` caps at 1 whatever its family default says.
    ``hard_limit`` is a drafter-imposed ceiling (the B=1-only DFlash
    drafters) that replaces the family's table row. ``measured_cap`` is a
    cap a served A/B earned for this drafter on this target; it replaces the
    family row and the routed-expert cap.
    MLX_VLM_GGUF_SPEC_WIDTH_CAP (per-model config, load-window env) overrides
    both and is itself clamped by the hard limit. MLX_VLM_GGUF_CONTEXT_COPY
    (same window) stamps the model's context_copy key: ``1`` on, ``0`` off,
    empty for the family default.
    """
    if hard_limit is not None:
        limit = int(hard_limit)
    else:
        limit = _MTP_WIDTH_LIMIT_BY_MODEL_TYPE.get(model_type, 0)
    cap = _MTP_WIDTH_CAP_BY_MODEL_TYPE.get(model_type)
    if cap is None:
        cap = limit if limit >= 1 else _MTP_WIDTH_CAP_FALLBACK
        if hard_limit is None and model_type not in _MTP_WIDTH_LIMIT_BY_MODEL_TYPE:
            log(f"[mtp] width cap: model_type {model_type!r} unmapped, "
                f"defaulting to {cap} (uncapped is measurement-earned)")
    # MoE verify multiplies the expert union each drafted position touches, and
    # both measured MoE families lose the trade above B=1. Structural, so a new
    # MoE arch inherits it without a table row; dense stays family-defaulted.
    target_moe = target is not None and model_is_moe(target)
    if measured_cap is not None:
        cap = int(measured_cap)
    elif cap != 1 and target_moe:
        log(f"[mtp] width cap: routed-expert target -> 1 "
            f"(family default was {cap or 'uncapped'})")
        cap = 1
    raw = os.environ.get("MLX_VLM_GGUF_SPEC_WIDTH_CAP", "")
    if raw:
        try:
            cap = max(0, int(raw))
        except ValueError:
            log(f"[mtp] width cap: MLX_VLM_GGUF_SPEC_WIDTH_CAP={raw!r} is not "
                f"an int; keeping {cap}")
    if limit >= 1 and (cap == 0 or cap > limit):
        log(f"[mtp] width cap: clamped {cap} -> {limit} ({model_type} drafter "
            f"is batch-width {limit} only)")
        cap = limit
    try:
        drafter.mtp_width_cap = cap
        drafter.mtp_width_limit = limit
        # A measured batch width also parks a batch that stops paying
        # (speculative._BatchPark).
        drafter.batch_park = measured_cap is not None and cap != 1
        # Read by the mixed-batch policy (speculative._mixed_policy).
        drafter.mtp_target_moe = bool(target_moe)
        # The model's context_copy config key (load-window env), read by
        # context_copy.context_copy_enabled.
        copy = os.environ.get("MLX_VLM_GGUF_CONTEXT_COPY", "")
        drafter.context_copy = (copy == "1" if copy in ("0", "1")
                                else model_type in _CONTEXT_COPY_BY_MODEL_TYPE)
        # Per-model typical_accept threshold (load-window env), read by
        # speculative.typical_accept_threshold. Empty defers to server / env.
        raw_typ = os.environ.get("MLX_VLM_GGUF_TYPICAL_ACCEPT", "").strip()
        typ_val = None
        if raw_typ:
            try:
                v = float(raw_typ)
                if math.isfinite(v) and 0.0 <= v <= 1.0:
                    typ_val = v
                else:
                    log(f"[mtp] typical_accept: MLX_VLM_GGUF_TYPICAL_ACCEPT={raw_typ!r} "
                        f"out of [0, 1]; ignoring")
            except ValueError:
                log(f"[mtp] typical_accept: MLX_VLM_GGUF_TYPICAL_ACCEPT={raw_typ!r} "
                    f"is not a float; ignoring")
        drafter.typical_accept = typ_val
    except AttributeError:
        pass  # slotted/frozen drafter forbids ad-hoc attrs
    log(f"[mtp] width cap: {cap or 'uncapped'}"
        + (f" (hard limit {limit})" if limit else ""))
    return drafter


def require_native_head_tensors(arrays: dict, config_dict: dict) -> None:
    """The header key can outlive the tensors: a hand-stripped quant keeps
    ``nextn_predict_layers`` while the nextn block is gone, and a
    header/tensor block-index mismatch yields an empty remap the same way.
    Both native-head families (qwen3.5, hy_v3) carry the head as
    ``blk.{num_hidden_layers}.nextn.*``. On the text path this runs before
    the target load does any heavy work; the VLM loader constructs the
    target first by design, so there the check only beats the drafter
    remap, not the target build."""
    num_mtp = int(config_dict.get("mtp_num_hidden_layers", 1))
    layers = config_dict.get("num_hidden_layers")
    if layers is None:
        raise ValueError(
            "config carries no num_hidden_layers; cannot locate the native "
            "MTP head block"
        )
    marker = f"blk.{int(layers)}.nextn."
    if not any(marker in n for n in arrays):
        raise ValueError(
            f"header declares a native MTP head ({num_mtp} layer(s)) but the "
            f"file carries no {marker}* tensors - likely a quant with the "
            f"head stripped; use --no-mtp, a head-carrying quant, or "
            f"--draft-gguf with a companion drafter"
        )


def _stamp_draft_source(drafter, path: str | None) -> None:
    """Best-effort: serve's drafter-source log line falls back to the
    explicit --draft-gguf path when the stamp cannot be set."""
    try:
        drafter._gmlx_draft_source = path
    except AttributeError:
        pass


def _nemotron_verify_route(env=os.environ) -> None:
    """kquant's mv_ext route (dense matmuls at M 2-12) is not bit-exact vs
    the M=1 qmv path and fails the greedy A/B gate. KQ_VERIFY_EXT=0 falls
    back to verify_qmv / per-row qmv, bit-exact for every codec at M <= 3,
    at ~-20% decode. Stochastic acceptance asked for explicitly is already
    distribution-level, so it keeps the fast route; that also leaves greedy
    requests on such a server near-lossless rather than bitwise. The
    default keeps greedy bitwise. kq reads it once per process, so this
    must precede the first M>1 dense dispatch."""
    from .speculative import stoch_accept_explicit

    if not stoch_accept_explicit():
        env.setdefault("KQ_VERIFY_EXT", "0")


def _stamp_store_block(drafter, first_block: int) -> None:
    # An in-file head's layer 0 is the file's block num_hidden_layers: its
    # expert store reads, and a release maps back, that block.
    object.__setattr__(drafter, "_kq_store_blk_base", int(first_block))


# A drafter's expert store needs its block in the file (expert_store).
@expert_store.drafter_load()
def _load_mtp_drafter(
    arrays: dict,
    kquant_meta: dict,
    arch: str,
    config_dict: dict,
    target,
    *,
    n_head: int | None = None,
    n_head_kv: int | None = None,
    log=loadlog.verbose_print,
    source_key: tuple | None = None,
):
    """Build + load + bind the native-head MTP drafter (seam 4).

    The drafter weights live in the GGUF's own MTP block (block index
    ``num_hidden_layers``, the ``nextn.*`` extras + a full decoder layer). Build
    via ``Qwen3_5MTPConfig.from_dict`` (the only path that sets
    ``mtp_num_hidden_layers``), remap that block onto the drafter param tree,
    swap its quantized leaves, load with ``sanitize=False`` (the drafter's own
    ``sanitize`` adds +1 to GGUF norms unconditionally - seam 2), then ``bind``
    the target embeddings + LM head.
    """
    import importlib

    num_mtp = int(config_dict.get("mtp_num_hidden_layers", 1))
    first_mtp_block = int(config_dict["num_hidden_layers"])
    model_type = config_dict.get("model_type", "")

    if model_type == "qwen4_exp":
        return _build_qwen4exp_mtp_drafter(
            arrays, kquant_meta, arch, {}, target, config_dict,
            source="the model file", source_key=source_key, n_head=n_head,
            n_head_kv=n_head_kv, log=log)
    if model_type == "hy_v3":
        from gmlx.models.hy_v3.model import ModelArgs
        from gmlx.models.hy_v3.mtp import HyV3MTPConfig, HyV3MTPDrafter

        drafter = HyV3MTPDrafter(
            HyV3MTPConfig(
                text_config=ModelArgs.from_dict(config_dict),
                # < 2 would make the owned decode loop exit after one token
                # (round size min(budget, native) <= 1 ends generation).
                block_size=max(2, env_int("GMLX_HY3_MTP_BLOCK", 2)),
            )
        )
        log(
            f"[mtp] drafter: HyV3MTPDrafter layer_idx={first_mtp_block} "
            f"block_size={drafter.config.block_size}"
        )
    elif model_type == "glm5_next":
        from gmlx.models.glm5_next.model import ModelArgs
        from gmlx.models.glm5_next.mtp import (
            Glm5NextMTPConfig,
            Glm5NextMTPDrafter,
        )

        drafter = Glm5NextMTPDrafter(
            Glm5NextMTPConfig(
                text_config=ModelArgs.from_dict(config_dict),
                # Pinned at 2: < 2 exits the owned decode loop after one
                # token, and > 2 needs a multi-update DS4PoolingCache undo log
                # the drafter-side accept trim does not have yet.
                block_size=2,
            )
        )
        log(
            f"[mtp] drafter: Glm5NextMTPDrafter layer_idx={first_mtp_block} "
            f"block_size={drafter.config.block_size}"
        )
    elif model_type == "hy_v4_flash":
        from gmlx.models.hy_v4_flash.model import ModelArgs
        from gmlx.models.hy_v4_flash.mtp import (
            HyV4FlashMTPConfig,
            HyV4FlashMTPDrafter,
        )

        drafter = HyV4FlashMTPDrafter(
            HyV4FlashMTPConfig(
                text_config=ModelArgs.from_dict(config_dict),
            )
        )
        log(
            f"[mtp] drafter: HyV4FlashMTPDrafter layer_idx={first_mtp_block} "
            f"block_size={drafter.config.block_size} "
            f"ladder={','.join(f'{c:g}:{d}' for c, d in drafter._ladder) or 'off'} "
            f"streak_cap={drafter._streak_cap}"
        )
    elif model_type == "nemotron_h":
        from gmlx.models.nemotron_h.model import ModelArgs
        from gmlx.models.nemotron_h.mtp import (
            NemotronHMTPConfig,
            NemotronHMTPDrafter,
            remap_nemotron_mtp_arrays,
        )

        _nemotron_verify_route()

        drafter = NemotronHMTPDrafter(
            NemotronHMTPConfig(
                text_config=ModelArgs.from_dict(config_dict),
                # Block TOTAL (drafts + bonus); < 2 would exit the owned
                # decode loop after one token. llama.cpp's draft-mtp runs
                # this head at n_max 2 drafts; the rollouts self-condition,
                # so depth beyond the default is measurement-gated. The
                # speech decoder drafts 7: its verify fits the fused
                # kernel's 8 rows, and 8 drafts are no faster on speech.
                block_size=max(2, env_int(
                    "GMLX_NEM_MTP_BLOCK",
                    8 if config_dict.get("speech_checkpoint_id") else 3)),
            )
        )
        log(
            f"[mtp] drafter: NemotronHMTPDrafter layer_idx={first_mtp_block} "
            f"block_size={drafter.config.block_size}"
        )
        if n_head is None or n_head_kv is None:
            raise ValueError(
                "nemotron_h MTP remap needs the target's attention head counts")
        d_weights, d_meta, d_stats = remap_nemotron_mtp_arrays(
            arrays, kquant_meta,
            first_mtp_block=first_mtp_block,
            n_head=n_head, n_head_kv=n_head_kv,
        )
        log(f"[mtp] drafter remap (block {first_mtp_block}): {d_stats}")
        _stamp_store_block(drafter, first_mtp_block)
        _install_and_load(
            drafter,
            d_weights,
            d_meta,
            log=log,
            sanitize=False,
            # Sigmoid top-6-of-128 routing: the correction bias is
            # near-tie-heavy (the stock trunk's cast_predicate pins it too).
            fp32_keep=(".e_score_correction_bias",),
            source_key=source_key,
        )
        drafter.bind(target)
        from .drafter_protocol import validate_drafter
        validate_drafter(drafter)
        log("[mtp] drafter bound to target embeddings + LM head")
        _patch_draft_head_quantized(drafter)
        _stamp_mtp_width_cap(drafter, model_type, target=target, log=log)
        return drafter
    elif model_type == "nemochonk":
        from gmlx.models.nemochonk.model import ModelArgs, install_row_fusion as nc_fuse
        from gmlx.models.nemochonk.mtp import (
            NemochonkMTPConfig,
            NemochonkMTPDrafter,
            default_block_size as nc_block_size,
            remap_nemochonk_mtp_arrays,
        )

        drafter = NemochonkMTPDrafter(
            NemochonkMTPConfig(
                text_config=ModelArgs.from_dict(config_dict),
                block_size=nc_block_size(),
            )
        )
        log(
            f"[mtp] drafter: NemochonkMTPDrafter layer_idx={first_mtp_block} "
            f"block_size={drafter.config.block_size}"
        )
        d_weights, d_meta, d_stats = remap_nemochonk_mtp_arrays(
            arrays,
            kquant_meta,
            first_mtp_block=first_mtp_block,
        )
        log(f"[mtp] drafter remap (block {first_mtp_block}): {d_stats}")
        _stamp_store_block(drafter, first_mtp_block)
        _install_and_load(
            drafter,
            d_weights,
            d_meta,
            log=log,
            sanitize=False,
            fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["nemochonk"],
            source_key=source_key,
        )
        n_fused = nc_fuse(drafter)
        if n_fused:
            log(f"[mtp] drafter row fusion on {n_fused} projection groups")
        drafter.bind(target)
        from .drafter_protocol import validate_drafter

        validate_drafter(drafter)
        log("[mtp] drafter bound to target embeddings + LM head")
        _patch_draft_head_quantized(drafter, default="q4")
        _stamp_mtp_width_cap(drafter, model_type, target=target, log=log)
        return drafter
    else:
        cfg_mod = importlib.import_module(
            "gmlx._vendor.mlx_vlm.speculative.drafters.qwen3_5_mtp.config"
        )
        drafter_mod = importlib.import_module(
            "gmlx._vendor.mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp"
        )

        mtp_config = cfg_mod.Qwen3_5MTPConfig.from_dict(
            {
                "model_type": "qwen3_5_mtp",
                "text_config": dict(config_dict),
            }
        )
        # Owned native-head drafter (decode-time-only KV) vs mlx-vlm's. Same
        # weight tree, so the remap/install below is identical either way.
        # Default owned; GMLX_OWNED_MTP_DRAFTER=0 falls back for A/B.
        if os.environ.get("GMLX_OWNED_MTP_DRAFTER", "1") != "0":
            from gmlx.spec.mtp_drafter import QwenMTPDrafter

            drafter = QwenMTPDrafter(mtp_config)
            log("[mtp] drafter: owned QwenMTPDrafter (decode-time-only KV)")
        else:
            drafter = drafter_mod.Qwen3_5MTPDraftModel(mtp_config)
            log("[mtp] drafter: mlx-vlm Qwen3_5MTPDraftModel")

    # The head attends at the trunk's positions, so it rotates as the trunk
    # does: the target's resolved rope scaling goes onto its ropes.
    rope_swap.apply(drafter, config_dict)

    d_weights, d_meta, d_stats = remap_mtp_arrays(
        arrays,
        kquant_meta,
        arch,
        first_mtp_block=first_mtp_block,
        num_mtp_layers=num_mtp,
        n_head=n_head,
        n_head_kv=n_head_kv,
    )
    log(f"[mtp] drafter remap (block {first_mtp_block}+): {d_stats}")

    _stamp_store_block(drafter, first_mtp_block)
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=_FP32_KEEP_BY_MODEL_TYPE.get(model_type, ()),
        source_key=source_key,
    )
    drafter.bind(target)
    from .drafter_protocol import validate_drafter
    validate_drafter(drafter)
    log("[mtp] drafter bound to target embeddings + LM head")
    _patch_draft_head_quantized(drafter)
    _stamp_mtp_width_cap(drafter, model_type, target=target, log=log)
    return drafter


def _mtp_dbg(msg: str) -> None:
    """Bind/decode-time MTP notices; opt in with GMLX_MTP_DEBUG=1 so they
    never land on stdout mid-reply (they otherwise corrupt streamed output)."""
    if os.environ.get("GMLX_MTP_DEBUG", "0") not in ("", "0"):
        print(msg, file=sys.stderr, flush=True)


# The draft-head copy of the Hy4 DFly2 drafter: q4_0 drafts level with
# q8_0 on Hy4 and holds 0.37 GB less beside the experts.
_DFLY2_DRAFT_HEAD = "q4"


def draft_head_codec(default: str = "q8") -> str | None:
    """The kq codec of a drafter's draft-side head copy: GMLX_DRAFT_HEAD,
    else ``default``; None keeps the stock head (``f16``)."""
    return {
        "q8": "q8_0",
        "q8_0": "q8_0",
        "q4": "q4_0",
        "q4_0": "q4_0",
        "q4_k": "q4_k",
    }.get(os.environ.get("GMLX_DRAFT_HEAD", default))


def _patch_draft_head_quantized(drafter, head_attr: str = "_lm_head_fn",
                                default: str = "q8") -> None:
    """Swap the drafter's lm_head for a quantized draft-side copy, q8_0
    unless ``default`` or GMLX_DRAFT_HEAD names another
    (``draft_head_codec``).

    The draft proposal only needs argmax/sample fidelity; verify keeps the
    target's own head, so emitted tokens are unchanged (lossless). On targets
    whose output.weight is float (F16/BF16), the draft-head GEMV is
    bandwidth-bound, so halving its bytes roughly halves the draft phase.
    Targets with an already-quantized head are left alone, except Planar
    INT8 heads (``KQuantInt8Linear``), which are patched when the codec is
    ``q4_0``/``q4_k`` or when ``GMLX_DRAFT_HEAD`` names a codec explicitly.
    GMLX_DRAFT_HEAD=f16 restores the stock head; =q4 or =q4_k trades further
    bytes for acceptance risk (measurement-gated).
    ``head_attr`` names the drafter attribute its bind sets to the head.
    """
    codec = draft_head_codec(default)
    if codec is None:
        return
    explicit = "GMLX_DRAFT_HEAD" in os.environ
    orig_bind = drafter.bind
    quantized = {}

    def _bind_with_quant_head(target_model):
        out = orig_bind(target_model)
        head = getattr(drafter, head_attr, None)
        w = getattr(head, "weight", None)
        is_pi8 = (
            (explicit or codec in ("q4_0", "q4_k"))
            and type(head).__name__ == "KQuantInt8Linear"
            and w is not None
            and w.dtype == mx.int8
            and hasattr(head, "qscale")
            and hasattr(kq, "planar_int8_dequantize")
        )
        if w is None or (not is_pi8 and not mx.issubdtype(w.dtype, mx.floating)):
            _mtp_dbg(f"[mtp] drafter head: skip (head={type(head).__name__}, "
                     f"w={'none' if w is None else w.dtype})")
            return out
        if int(w.shape[-1]) % 32 != 0 or getattr(head, "bias", None) is not None:
            _mtp_dbg(f"[mtp] drafter head: skip (K={int(w.shape[-1])}, "
                     f"bias={getattr(head, 'bias', None) is not None})")
            return out
        key = id(w)
        if key not in quantized:
            if is_pi8:
                w_src = kq.planar_int8_dequantize(
                    w, head.qscale, dtype=mx.bfloat16
                )
                mx.eval(w_src)
                wq, sc = kq.quantize(w_src, codec)
                del w_src
            else:
                wq, sc = kq.quantize(w, codec)
            mx.eval(wq, sc)

            def _quant_head(h, _wq=wq, _sc=sc, _codec=codec):
                return kq.quantized_matmul(h, _wq, _sc, _codec, transpose=True)

            setattr(_quant_head, "_kq_head", (wq, sc, codec))

            # Keep w itself in the entry: the id() key is only stable while
            # the weight is alive, so pin it against id reuse.
            quantized[key] = (w, wq, sc, _quant_head)
            _mtp_dbg(f"[mtp] drafter head: {codec} draft-side copy "
                     f"({w.nbytes / 1e9:.2f} -> {wq.nbytes / 1e9:.2f} GB)")
        _, _, _, fn = quantized[key]
        setattr(drafter, head_attr, fn)
        return out

    drafter.bind = _bind_with_quant_head


def _rotate_as_target(drafter, drafter_text_config: dict,
                      target_config: dict | None) -> int:
    """A drafter that attends the target's KV rotates as the target does:
    the target's resolved rope scaling goes onto the drafter's ropes."""
    target_rope = (target_config or {}).get(rope_mod.CONFIG_KEY)
    if target_rope is None:
        return 0
    return rope_swap.apply(
        drafter, {**drafter_text_config, rope_mod.CONFIG_KEY: target_rope})


def _load_gemma4_assistant_drafter(
    draft_gguf_path: str, target, *, zero_copy: bool = True, log=loadlog.verbose_print,
    target_config: dict | None = None,
):
    """Build + load + bind the gemma4 assistant drafter from a companion GGUF.

    The drafter is a separate small dense gemma4 model (the ``--draft-gguf``
    companion, structurally like ``--mmproj``): load its wire bytes, synth a
    ``Gemma4AssistantConfig`` from its own metadata, build the mlx-vlm
    ``Gemma4AssistantDraftModel``, remap + kquant-swap its leaves, then ``bind``
    the target's input embedding + LM head. One class serves dense and MoE
    targets; the bridge is ``backbone_hidden_size`` (the target hidden), which
    mlx-vlm's ``validate_drafter_compatibility`` checks against the target.
    gemma4's drafter ``sanitize`` adds no norm offset, but we load with
    ``sanitize=False`` anyway (GGUF norms are already raw - seam 2).
    """
    import importlib

    active_before = _active_now()
    arrays, kquant_meta, d_arch, meta, tensor_shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    log(
        f"[mtp] drafter gguf ({d_arch}): {len(arrays)} arrays, "
        f"{len(kquant_meta)} kquant"
    )
    if meta.get("prism.hadamard.version") is not None:
        # The ordered-embeddings rebuild below reads the raw table, which a
        # fold would leave rotated.
        raise NotImplementedError(
            f"{draft_gguf_path}: Hadamard-folded drafter GGUFs are not supported")

    from gmlx.load.config_synth import synthesize_gemma4_assistant_config

    drafter_cfg = synthesize_gemma4_assistant_config(meta, tensor_shapes)
    tc = drafter_cfg["text_config"]
    log(
        f"[mtp] drafter: gemma4_assistant backbone_hidden="
        f"{drafter_cfg['backbone_hidden_size']} layers={tc['num_hidden_layers']} "
        f"block_size={drafter_cfg['block_size']}"
    )

    cfg_mod = importlib.import_module(
        "gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.config"
    )
    drafter_mod = importlib.import_module(
        "gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant"
    )
    dcfg = cfg_mod.Gemma4AssistantConfig.from_dict(drafter_cfg)
    drafter = drafter_mod.Gemma4AssistantDraftModel(dcfg)
    _rotate_as_target(drafter, tc, target_config)

    d_weights, d_meta, d_stats = remap_gemma4_assistant_arrays(arrays, kquant_meta)
    log(f"[mtp] drafter remap: {d_stats}")

    _install_and_load(drafter, d_weights, d_meta, log=log, sanitize=False,
                      source_key=weights_source_key(draft_gguf_path),
                      active_before=active_before)
    # Ordered-embeddings drafters (E2B/E4B) route the LM head through a
    # MaskedEmbedder that reads embed_tokens.weight as a [vocab, hidden] float
    # matrix (gathers candidate rows then a dense matmul). A kquant wire-byte
    # embed table has row width = bytes-per-row (e.g. 272 for a 256-dim Q8_0 row),
    # not hidden, so dequantize it to the activation dtype before bind() - bind
    # closes over embed_tokens.weight for the head. The centroids Linear stays
    # kquant (it's a plain matmul). The table is small (vocab x hidden_size), so
    # a dense 16-bit copy is cheap.
    if drafter_cfg.get("use_ordered_embeddings"):
        from gmlx.load.modules import KQuantEmbedding

        emb = drafter.model.embed_tokens
        if isinstance(emb, KQuantEmbedding):
            w = kq.dequantize(emb["weight"], emb["scales"], emb.kquant_type).astype(
                activation_dtype()
            )
            new_emb = nn.Embedding(emb.num_embeddings, emb.dims)
            new_emb.weight = w
            drafter.model.embed_tokens = new_emb
            mx.eval(new_emb.weight)
            log(
                f"[mtp] drafter embed_tokens -> {activation_dtype_name()} for "
                f"ordered-embeddings head ({w.shape[0]}x{w.shape[1]})"
            )
    drafter.bind(target)

    from .drafter_protocol import DrafterAdapter, validate_drafter
    # Stamp before the wrap: DrafterAdapter forwards attribute reads, but a
    # setattr on the adapter would never reach the inner drafter.
    _stamp_mtp_width_cap(drafter, "gemma4_assistant", target=target, log=log)
    drafter = DrafterAdapter(drafter)
    validate_drafter(drafter)

    log("[mtp] drafter bound to target embeddings + LM head")
    return drafter


# The closed mtp.0.* tensor set of a deepseek4_mtp_support GGUF (verified
# against the real dump, 32 tensors). Weight-bearing entries (".weight" on
# both sides; kquant .scales siblings follow automatically):
_DEEPSEEK4_MTP_MAP = {
    "attn_q_a": "block.attn.wq_a.weight",
    "attn_q_a_norm": "block.attn.q_norm.weight",
    "attn_q_b": "block.attn.wq_b.weight",
    "attn_kv": "block.attn.wkv.weight",
    "attn_kv_a_norm": "block.attn.kv_norm.weight",
    "attn_output_a": "block.attn.wo_a.weight",  # 2D->3D MultiLinear reshape
    "attn_output_b": "block.attn.wo_b.weight",
    "attn_norm": "block.attn_norm.weight",
    "ffn_norm": "block.ffn_norm.weight",
    "ffn_gate_inp": "block.ffn.gate.weight",
    "ffn_gate_exps": "block.ffn.switch_mlp.gate_proj.weight",
    "ffn_up_exps": "block.ffn.switch_mlp.up_proj.weight",
    "ffn_down_exps": "block.ffn.switch_mlp.down_proj.weight",
    "ffn_gate_shexp": "block.ffn.shared_experts.gate_proj.weight",
    "ffn_up_shexp": "block.ffn.shared_experts.up_proj.weight",
    "ffn_down_shexp": "block.ffn.shared_experts.down_proj.weight",
    "e_proj": "e_proj.weight",
    "h_proj": "h_proj.weight",
    "enorm": "enorm.weight",
    "hnorm": "hnorm.weight",
    "norm": "norm.weight",
}
# Raw fp32 params (no ".weight" on the drafter side; fp32-pinned through the
# bf16 cast by _FP32_KEEP_BY_MODEL_TYPE["deepseek_v4"]):
_DEEPSEEK4_MTP_RAW = {
    "attn_sinks": "block.attn.attn_sink",
    "exp_probs_b.bias": "block.ffn.gate.e_score_correction_bias",
    "hc_attn_fn": "block.attn_hc.fn",
    "hc_attn_base": "block.attn_hc.base",
    "hc_attn_scale": "block.attn_hc.scale",
    "hc_ffn_fn": "block.ffn_hc.fn",
    "hc_ffn_base": "block.ffn_hc.base",
    "hc_ffn_scale": "block.ffn_hc.scale",
    "hc_head_fn": "hc_head.fn",
    "hc_head_base": "hc_head.base",
    "hc_head_scale": "hc_head.scale",
}


def _kq_scales(arrays: dict, name: str) -> mx.array:
    """The ``.scales`` entry of K-quant tensor ``name``. The loader emits one
    for every codec (a size-1 placeholder for inline-scale codecs), so a
    missing one is converter drift and fails at load."""
    key = _strip_weight(name) + ".scales"
    if key not in arrays:
        raise RuntimeError(f"K-quant tensor {name!r} has no .scales entry")
    return arrays[key]


def remap_deepseek4_mtp_arrays(
    arrays: dict, kquant_meta: dict, *, o_groups: int, o_lora_rank: int
):
    """Remap a ``deepseek4_mtp_support`` GGUF onto the DeepseekV4MTPDrafter
    param tree. Self-contained (like ``remap_gemma4_assistant_arrays``): the
    tensor set is closed, so any unknown ``mtp.0.*`` name is a hard error
    (converter drift must surface at load, not as an unfilled param).

    ``attn_output_a`` arrives 2D ``[o_groups*o_lora_rank, in]`` and is
    reshaped to the 3D MultiLinear layout on the wire bytes and scales alike
    (row-major kquant rows are untouched; pure leading-dim split) -- the same
    transform the vendored ``Model.sanitize`` applies on the target, which
    the drafter (sanitize=False, its names are final) doesn't run.
    """
    hf_weights: dict[str, mx.array] = {}
    hf_kquant_meta: dict[str, str] = {}
    stats = {"mapped": 0}
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        if not name.startswith("mtp.0."):
            raise RuntimeError(
                f"deepseek4 MTP remap: unexpected non-mtp.0 tensor {name!r} "
                f"(the drafter tensor set is closed)"
            )
        rest = name[len("mtp.0.") :]
        base = rest[: -len(".weight")] if rest.endswith(".weight") else rest
        raw_target = _DEEPSEEK4_MTP_RAW.get(base)
        if raw_target is not None:
            hf_weights[raw_target] = arr
            stats["mapped"] += 1
            continue
        target = _DEEPSEEK4_MTP_MAP.get(base)
        if target is None:
            raise RuntimeError(
                f"deepseek4 MTP remap: unknown tensor {name!r} (converter drift?)"
            )
        codec = kquant_meta.get(name)
        if base == "attn_output_a":
            arr = arr.reshape(o_groups, o_lora_rank, -1)
        hf_weights[target] = arr
        if codec is not None:
            scales = _kq_scales(arrays, name)
            # Same ndim guard as the vendored Model.sanitize: codecs with
            # inline scales (q8_0) carry a size-1 .scales placeholder.
            if base == "attn_output_a" and scales.ndim == 2:
                scales = scales.reshape(o_groups, o_lora_rank, -1)
            hf_weights[_strip_weight(target) + ".scales"] = scales
            hf_kquant_meta[target] = codec
        stats["mapped"] += 1
    return hf_weights, hf_kquant_meta, stats


_DRAFTER_NAME_NOISE = ("dspark", "dflash", "mtp", "drafter", "nextn",
                       "sidecar", "support", "assistant")


def _checkpoint_slug(name: str, *, drafter: bool = False) -> str:
    """Lowercase alnum slug of a GGUF general.name; a drafter's name drops
    the words that describe the drafter rather than its checkpoint."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    if drafter:
        words = [w for w in words if w not in _DRAFTER_NAME_NOISE]
    return "".join(words)


def note_cross_checkpoint_drafter(draft_gguf_path: str, d_meta: dict,
                                  target_gguf_path: str | None, *,
                                  log=loadlog.verbose_print) -> bool:
    """Warn when a drafter's declared checkpoint is not the target's.

    Pairing is decided by arch and geometry (the loader validates
    target_layers / block_size / embedding_length), and a same-arch drafter
    trained against another checkpoint drafts correctly: verify guarantees
    the output. What it does not carry over is the acceptance rate, so
    say so once, at the point the pairing is decided (covers --draft-gguf
    and the autodetected companion alike). Returns True when noted."""
    d_name = read_string(d_meta, "general.name") or ""
    if not d_name or not target_gguf_path:
        return False
    try:
        from gmlx.load.discovery import header_meta
        t_name = (header_meta(target_gguf_path) or {}).get("name") or ""
    except Exception:
        return False
    if not t_name:
        return False
    d_slug = _checkpoint_slug(d_name, drafter=True)
    t_slug = _checkpoint_slug(t_name)
    if not d_slug or not t_slug or d_slug in t_slug or t_slug in d_slug:
        return False
    loadlog.warn(
        f"[mtp] drafter {os.path.basename(draft_gguf_path)} declares "
        f"general.name {d_name!r}; the target is {t_name!r}. A drafter "
        "trained against another checkpoint of this arch drafts correctly "
        "(verify guarantees the output) but its acceptance rate does not "
        "carry over: measure it on this target.")
    return True


def _load_deepseek4_mtp_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
    target_gguf_path: str | None = None,
):
    """Build + load + bind the DeepSeek-V4-Flash MTP drafter from its
    companion GGUF (arch ``deepseek4_mtp_support``, one full V4 block +
    fusion projections under ``mtp.0.*``). Mirrors the gemma4 assistant
    loader shape; the block config is the target's config with
    ``compress_ratios`` post-init extended by the MTP layer's ratio 0
    (``ModelArgs.__post_init__`` truncates to num_hidden_layers)."""
    active_before = _active_now()
    arrays, kquant_meta, d_arch, _meta, _shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    note_cross_checkpoint_drafter(draft_gguf_path, _meta, target_gguf_path, log=log)
    if d_arch == "dflash":
        container = dflash_container(arrays)
        if container != "dspark":
            raise ValueError(
                f"{draft_gguf_path}: this dflash GGUF holds the {container} "
                f"drafter, which a deepseek_v4 target cannot drive"
            )
        arrays, kquant_meta, _meta = normalize_dflash_arrays(
            arrays, kquant_meta, _meta
        )
        d_arch = "deepseek4-dspark"
    if d_arch == "deepseek4-dspark":
        _note_codec_ignored("dspark")
        return _load_deepseek4_dspark_drafter(
            draft_gguf_path,
            target,
            target_config_dict,
            arrays=arrays,
            kquant_meta=kquant_meta,
            meta=_meta,
            active_before=active_before,
            log=log,
        )
    if d_arch != "deepseek4_mtp_support":
        raise ValueError(
            f"{draft_gguf_path}: expected a deepseek4-dspark, dflash, or "
            f"deepseek4_mtp_support drafter GGUF for a deepseek_v4 target, "
            f"got arch {d_arch!r}"
        )
    log(
        f"[mtp] drafter gguf ({d_arch}): {len(arrays)} arrays, "
        f"{len(kquant_meta)} kquant"
    )

    from gmlx.models.deepseek_v4.model import ModelArgs, ensure_registered
    from gmlx.models.deepseek_v4.mtp import DeepseekV4MTPConfig, DeepseekV4MTPDrafter

    ensure_registered()
    args = ModelArgs.from_dict(target_config_dict)
    args.compress_ratios = list(args.compress_ratios) + [0]
    drafter = DeepseekV4MTPDrafter(
        DeepseekV4MTPConfig(
            text=args, block_size=env_int("GMLX_DSV4_MTP_BLOCK", 4)
        )
    )
    log(
        f"[mtp] drafter: deepseek4 MTP block layer_idx={args.num_hidden_layers} "
        f"window={args.sliding_window} block_size={drafter.config.block_size}"
    )

    d_weights, d_meta, d_stats = remap_deepseek4_mtp_arrays(
        arrays, kquant_meta, o_groups=args.o_groups, o_lora_rank=args.o_lora_rank
    )
    log(f"[mtp] drafter remap: {d_stats}")

    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["deepseek_v4"],
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    drafter.bind(target)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] drafter bound to target embeddings + LM head")
    _patch_draft_head_quantized(drafter)
    _stamp_mtp_width_cap(drafter, "deepseek_v4", target=target, log=log)
    return drafter


@clear_joined_after
def _load_qwen4exp_mtp_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
):
    """Build + load + bind the Qwen3.8-Flash-Next MTP drafter from its
    companion GGUF: arch ``qwen4exp-mtp`` (the HF ``mtp.*`` tree, tensor
    names already in the drafter's layout under ``mtp.``) or the llama.cpp
    NextN sidecar (arch ``qwen4exp``, block ``num_hidden_layers``). A
    shared sidecar carries no ``token_embd`` or ``output``, and the other
    kind's copies go unread: the drafter binds the target's either way."""
    active_before = _active_now()
    arrays, kquant_meta, d_arch, meta, _shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    return _build_qwen4exp_mtp_drafter(
        arrays, kquant_meta, d_arch, meta, target, target_config_dict,
        source=draft_gguf_path, source_key=weights_source_key(draft_gguf_path),
        active_before=active_before, log=log)


def _qwen4exp_width_family(config) -> str:
    """The batch width family of a qwen4_exp target: "qwen4" for a Qwen4
    file, whose widths are measured, else "qwen4_exp" (Qwen3.8-Flash-Next),
    which speculates for one request."""
    from gmlx.models.qwen4_exp.model import is_qwen4

    return "qwen4" if is_qwen4(config) else "qwen4_exp"


def _stamp_qwen4exp_mtp_width_cap(drafter, config, *, target=None,
                                  log=loadlog.verbose_print):
    """The qwen4exp MTP head's width cap on the target of ``config``:
    _QWEN4_MTP_BATCH_CAP on Qwen4, 1 that no setting raises on
    Qwen3.8-Flash-Next."""
    if _qwen4exp_width_family(config) == "qwen4":
        return _stamp_mtp_width_cap(drafter, "qwen4_exp", target=target,
                                    measured_cap=_QWEN4_MTP_BATCH_CAP, log=log)
    return _stamp_mtp_width_cap(drafter, "qwen4_exp", target=target,
                                hard_limit=1, log=log)


def _build_qwen4exp_mtp_drafter(arrays, kquant_meta, d_arch: str | None, meta,
                                target, target_config_dict: dict, *, source,
                                source_key, active_before=None, n_head=None,
                                n_head_kv=None, log=loadlog.verbose_print):
    """The qwen4exp drafter from read arrays: a companion's, or a target
    GGUF's own head, which has the sidecar's layout (Qwen4 files keep it in
    the model file)."""
    draft_gguf_path = source
    from gmlx.models.qwen4_exp.model import ModelArgs, ensure_registered
    from gmlx.models.qwen4_exp.mtp import (
        MTP_ARCH,
        QWEN4EXP_NEXTN_MAP,
        Qwen4ExpMTPConfig,
        Qwen4ExpMTPDrafter,
        default_block_size,
        remap_qwen4exp_mtp_arrays,
    )

    sidecar = d_arch == "qwen4exp"
    if not sidecar and d_arch != MTP_ARCH:
        raise ValueError(
            f"{draft_gguf_path}: expected a {MTP_ARCH} drafter GGUF or a "
            f"qwen4exp NextN sidecar for a qwen4_exp target, got arch "
            f"{d_arch!r}"
        )
    first_block = int(target_config_dict["num_hidden_layers"])
    if sidecar and not any(
            n.startswith(f"blk.{first_block}.nextn.") for n in arrays):
        raise ValueError(
            f"{draft_gguf_path}: no blk.{first_block}.nextn.* tensors - not "
            f"an MTP sidecar for this target (trunk depth mismatch?)"
        )
    kind = ("MTP head in the model file" if source == "the model file"
            else f"{d_arch}{' sidecar' if sidecar else ''}")
    log(f"[mtp] drafter gguf ({kind}): "
        f"{len(arrays)} arrays, {len(kquant_meta)} kquant")

    ensure_registered()
    args = ModelArgs.from_dict(target_config_dict)
    if sidecar:
        # The sidecar writes ratio 0 for the head because llama.cpp drafts
        # dense, yet it ships the head's indexer. The head keeps the
        # trunk's QSA ratio, as the qwen4exp-mtp companion does.
        ratio = max(args.compress_ratios or [0]) or 4
    else:
        ratio = int(meta.get(f"{MTP_ARCH}.attention.compress_ratio", 4) or 0)
    drafter = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(
        text=args, block_size=env_int(
            "GMLX_Q4_MTP_BLOCK",
            default_block_size(getattr(args, "tokenizer_pre", "") or "")),
        compress_ratio=ratio, fused_eh_proj=sidecar))
    log(f"[mtp] drafter: qwen4exp MTP layer, QSA ratio={ratio} "
        f"block_size={drafter.config.block_size} "
        f"ladder={','.join(f'{c:g}:{d}' for c, d in drafter._ladder) or 'off'} "
        f"streak_cap={drafter._streak_cap}")

    if sidecar:
        d_weights, d_meta, d_stats = remap_mtp_arrays(
            arrays, kquant_meta, d_arch, first_mtp_block=first_block,
            n_head=n_head or read_int(meta, f"{d_arch}.attention.head_count"),
            n_head_kv=n_head_kv or first_nonzero_int(
                meta, f"{d_arch}.attention.head_count_kv"),
            nextn_map=QWEN4EXP_NEXTN_MAP)
    else:
        d_weights, d_meta, d_stats = remap_qwen4exp_mtp_arrays(
            arrays, kquant_meta)
    log(f"[mtp] drafter remap: {d_stats}")
    # The file's block of the drafter's layer 0, for an expert store's
    # reads and remaps (gmlx.load.expert_store): the sidecar's block
    # num_hidden_layers; the companion names no blocks.
    object.__setattr__(drafter, "_kq_store_blk_base",
                       first_block if sidecar else None)
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["qwen4_exp"],
        source_key=source_key,
        active_before=active_before,
    )
    drafter.bind(target)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] drafter bound to target embeddings + LM head")
    _patch_draft_head_quantized(drafter)
    _stamp_qwen4exp_mtp_width_cap(drafter, target_config_dict, target=target,
                                  log=log)
    log(f"[mtp] drafter: {drafter.prepare_runtime()} float32-row projections")
    return drafter


def _load_nemotron_mtp_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
):
    """Build + load + bind the Nemotron MTP drafter from a companion GGUF.

    llama.cpp ships the head as a same-arch sidecar (``mtp-*.gguf``, arch
    ``nemotron_h_moe``) holding only ``blk.{num_hidden_layers}.*`` plus the
    shared globals. The tensor set and block index match the in-file head
    exactly, so this delegates to the native-head loader with the sidecar's
    arrays; the shared ``token_embd``/``output``/``output_norm`` are skipped
    by the remap (the drafter binds the target's at reset)."""
    arrays, kquant_meta, d_arch, d_meta, _shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    if d_arch != "nemotron_h_moe":
        raise ValueError(
            f"{draft_gguf_path}: expected a nemotron_h_moe MTP sidecar GGUF "
            f"for a nemotron_h target, got arch {d_arch!r}"
        )
    marker = f"blk.{int(target_config_dict['num_hidden_layers'])}.nextn."
    if not any(n.startswith(marker) for n in arrays):
        raise ValueError(
            f"{draft_gguf_path}: no {marker}* tensors - not an MTP sidecar "
            f"for this target (trunk depth mismatch?)"
        )
    log(f"[mtp] drafter gguf ({d_arch} sidecar): {len(arrays)} arrays, "
        f"{len(kquant_meta)} kquant")
    return _load_mtp_drafter(
        arrays,
        kquant_meta,
        d_arch,
        target_config_dict,
        target,
        n_head=read_int(d_meta, f"{d_arch}.attention.head_count"),
        n_head_kv=first_nonzero_int(d_meta, f"{d_arch}.attention.head_count_kv"),
        log=log,
        source_key=weights_source_key(draft_gguf_path),
    )


def _load_nemochonk_mtp_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
    target_gguf_path: str | None = None,
):
    """Build + load + bind the NemoChonk MTP drafter from a companion GGUF.

    Converters that split the NextN head out of the trunk shards write a
    same-arch sidecar (``mtp-*.gguf``, arch ``nemochonk``) holding
    ``blk.{num_hidden_layers}.*`` plus the shared globals while the trunk
    omits ``nextn_predict_layers``. Synthesize the head's dimensions from
    the sidecar's own metadata and tensor shapes so the Shortcut MoE head
    keeps its expert FFN width and pre-expert norm even when the trunk config
    has no MTP keys, then delegate to the native-head loader."""
    from gmlx.load.config_synth import synthesize_config

    arrays, kquant_meta, d_arch, d_meta, d_shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    note_cross_checkpoint_drafter(
        draft_gguf_path, d_meta, target_gguf_path, log=log
    )
    if d_arch != "nemochonk":
        raise ValueError(
            f"{draft_gguf_path}: expected a nemochonk MTP sidecar GGUF for a "
            f"nemochonk target, got arch {d_arch!r}; pass a matching "
            "nemochonk mtp-*.gguf sidecar or --no-mtp"
        )
    arrays, kquant_meta, _n = coalesce_split_experts(arrays, kquant_meta)
    n_trunk = int(target_config_dict["num_hidden_layers"])
    marker = f"blk.{n_trunk}.nextn."
    if not any(n.startswith(marker) for n in arrays):
        raise ValueError(
            f"{draft_gguf_path}: expected {marker}* tensors for a {n_trunk}-layer "
            "nemochonk target, found none; pass a matching MTP sidecar or --no-mtp"
        )
    sidecar_cfg = synthesize_config(d_meta, d_shapes)
    if int(sidecar_cfg["num_hidden_layers"]) != n_trunk:
        raise ValueError(
            f"{draft_gguf_path}: expected trunk depth {n_trunk} in sidecar "
            f"header, found {sidecar_cfg['num_hidden_layers']}; pass a "
            "matching MTP sidecar or --no-mtp"
        )
    if int(sidecar_cfg["hidden_size"]) != int(target_config_dict["hidden_size"]):
        raise ValueError(
            f"{draft_gguf_path}: expected hidden_size "
            f"{target_config_dict['hidden_size']} in sidecar header, found "
            f"{sidecar_cfg['hidden_size']}; pass a matching MTP sidecar or --no-mtp"
        )
    log(f"[mtp] drafter gguf ({d_arch} sidecar): {len(arrays)} arrays, "
        f"{len(kquant_meta)} kquant")
    return _load_mtp_drafter(
        arrays,
        kquant_meta,
        d_arch,
        sidecar_cfg,
        target,
        n_head=read_int(d_meta, f"{d_arch}.attention.head_count"),
        n_head_kv=first_nonzero_int(d_meta, f"{d_arch}.attention.head_count_kv"),
        log=log,
        source_key=weights_source_key(draft_gguf_path),
    )


# The closed per-stage tensor set of a deepseek4-dspark GGUF (81 tensors for
# 3 stages, verified against both the antirez DSpark-support sidecar and the
# scripts/convert_dspark_sidecar.py output). Stage entries land under
# ``stages.{k}.``; the stage-0 fusion and final-stage head entries are
# drafter-level.
_DSPARK_STAGE_MAP = {
    "attn_q_a": "block.attn.wq_a.weight",
    "attn_q_a_norm": "block.attn.q_norm.weight",
    "attn_q_b": "block.attn.wq_b.weight",
    "attn_kv": "block.attn.wkv.weight",
    "attn_kv_a_norm": "block.attn.kv_norm.weight",
    "attn_output_a": "block.attn.wo_a.weight",  # 2D->3D MultiLinear reshape
    "attn_output_b": "block.attn.wo_b.weight",
    "attn_norm": "block.attn_norm.weight",
    "ffn_norm": "block.ffn_norm.weight",
    "ffn_gate_inp": "block.ffn.gate.weight",
    "ffn_gate_exps": "block.ffn.switch_mlp.gate_proj.weight",
    "ffn_up_exps": "block.ffn.switch_mlp.up_proj.weight",
    "ffn_down_exps": "block.ffn.switch_mlp.down_proj.weight",
    "ffn_gate_shexp": "block.ffn.shared_experts.gate_proj.weight",
    "ffn_up_shexp": "block.ffn.shared_experts.up_proj.weight",
    "ffn_down_shexp": "block.ffn.shared_experts.down_proj.weight",
}
_DSPARK_STAGE_RAW = {
    "attn_sinks": "block.attn.attn_sink",
    "exp_probs_b.bias": "block.ffn.gate.e_score_correction_bias",
    "hc_attn_fn": "block.attn_hc.fn",
    "hc_attn_base": "block.attn_hc.base",
    "hc_attn_scale": "block.attn_hc.scale",
    "hc_ffn_fn": "block.ffn_hc.fn",
    "hc_ffn_base": "block.ffn_hc.base",
    "hc_ffn_scale": "block.ffn_hc.scale",
}
_DSPARK_TOP_MAP = {
    "main_proj": "main_proj.weight",
    "main_norm": "main_norm.weight",
    "norm": "norm.weight",
    "markov_head.markov_w1": "markov_w1.weight",
    "markov_head.markov_w2": "markov_w2.weight",
    "confidence_head.proj": "confidence_proj.weight",
}
_DSPARK_TOP_RAW = {
    "hc_head_fn": "hc_head.fn",
    "hc_head_base": "hc_head.base",
    "hc_head_scale": "hc_head.scale",
}


# llama.cpp packages the same DSpark drafter under arch "dflash" (its
# convert_hf_to_gguf --dspark output, e.g. the unsloth release): per-stage
# tensors under blk.{k}.* with the same leaf names, and drafter-level tensors
# renamed through its root map. normalize_dflash_arrays translates that
# container back to the deepseek4-dspark namespace so one remap serves both.
# Drafter-level base name -> dspark base name; {L} is the last stage index
# (stage placement only matters for the remap's per-stage bookkeeping:
# main_proj/main_norm are stage-0 entries, the head tensors final-stage).
_DFLASH_ROOT_MAP = {
    "fc": "mtp.0.main_proj",
    "enc.output_norm": "mtp.0.main_norm",
    "output_norm": "mtp.{L}.norm",
    "markov_w1": "mtp.{L}.markov_head.markov_w1",
    "markov_w2": "mtp.{L}.markov_head.markov_w2",
    "conf_proj": "mtp.{L}.confidence_head.proj",
    "output_hc_fn": "mtp.{L}.hc_head_fn",
    "output_hc_base": "mtp.{L}.hc_head_base",
    "output_hc_scale": "mtp.{L}.hc_head_scale",
}
_DFLASH_SUFFIXES = (".weight", ".scales", ".biases", ".bias")


def _dflash_rename(name: str, last_stage: int) -> str:
    """The deepseek4-dspark name for one dflash tensor entry."""
    if name.startswith("blk."):
        return "mtp." + name[len("blk."):]
    base, suffix = name, ""
    for s in _DFLASH_SUFFIXES:
        if name.endswith(s):
            base, suffix = name[: -len(s)], s
            break
    mapped = _DFLASH_ROOT_MAP.get(base)
    if mapped is None:
        raise RuntimeError(
            f"dflash normalize: unknown tensor {name!r} "
            f"(the drafter tensor set is closed)"
        )
    return mapped.replace("{L}", str(last_stage)) + suffix


def dflash_container(arrays: dict) -> str:
    """Which drafter a llama.cpp ``dflash`` GGUF actually holds
    (:func:`gmlx.load.arch_table.dflash_container`)."""
    container = _arch_table.dflash_container(arrays)
    if container is None:
        raise RuntimeError(
            "dflash GGUF matches no known drafter container (expected DSpark's "
            "markov/confidence heads, DFlash 2's selector, or plain DFlash's "
            "attn_q_norm)"
        )
    return container


# The closed tensor set of a DFlash drafter, onto gmlx's DFlashDrafter tree.
# Per-block leaves (blk.{i}.<key> -> layers.{i}.<value>):
_DFLASH_BLK = {
    "attn_norm": "input_layernorm.weight",
    "attn_q": "self_attn.q_proj.weight",
    "attn_k": "self_attn.k_proj.weight",
    "attn_v": "self_attn.v_proj.weight",
    "attn_output": "self_attn.o_proj.weight",
    "attn_q_norm": "self_attn.q_norm.weight",
    "attn_k_norm": "self_attn.k_norm.weight",
    "ffn_norm": "post_attention_layernorm.weight",
    "ffn_gate": "mlp.gate_proj.weight",
    "ffn_up": "mlp.up_proj.weight",
    "ffn_down": "mlp.down_proj.weight",
}
# DFlash 2 adds the grouped dynamic convolutions around both sublayers. The
# F32 base kernel has no ``.weight`` suffix on either side.
_DFLASH2_BLK = {
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj": "attention_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj": "mlp_conv.kernel_projection.weight",
}
# Drafter-level leaves. ``enc.output_norm`` closes the encoder that fuses the
# target captures (llama.cpp's dflash graph<true>); ``output_norm`` is the
# decoder's final norm before the borrowed LM head.
_DFLASH_ROOT = {
    "fc": "fc.weight",
    "enc.output_norm": "hidden_norm.weight",
    "output_norm": "norm.weight",
}
_DFLASH2_ROOT = {
    "selector_hidden": "candidate_selector.hidden_projection.weight",
    "selector_predecessor": "candidate_selector.predecessor_codebook.weight",
    "selector_successor": "candidate_selector.successor_codebook.weight",
    "token_embd_norm": "token_norm.weight",
}
# DSpark on the DFlash backbone: the bigram and confidence heads, and the
# noise-level embedding of a log-SNR-conditioned drafter. ``conf_proj`` is
# stored as one flat row.
_DFLASH_DSPARK_ROOT = {
    "markov_w1": "markov_w1.weight",
    "markov_w2": "markov_w2.weight",
    "conf_proj": "conf_proj.weight",
    "log_snr_fc1": "log_snr_fc1.weight",
    "log_snr_fc2": "log_snr_fc2.weight",
}
# LiLiCorr (llama.cpp dflash.cpp): DFlash 2 conv layers with attention sinks
# and no selector, plus the lattice head. The head's own layers sit at
# blk.{n_layers + i} and its feature MLP at blk.{n_layers + head_layers};
# the rest of the head is under lilicorr.* (the drafter's ``lilicorr``).
_LILICORR_BLK = {**_DFLASH_BLK, **_DFLASH2_BLK,
                 "attn_sinks": "self_attn.sinks"}
_LILICORR_HEAD_BLK = {
    "attn_norm": "attn_norm",
    "attn_output": "out_proj.weight",
    "ffn_norm": "mlp_norm",
    "ffn_up": "mlp_up.weight",
    "ffn_down": "mlp_down.weight",
}
_LILICORR_FEATURE_BLK = {
    "ffn_norm": "feature_norm.weight",
    "ffn_up": "feature_up.weight",
    "ffn_down": "feature_down.weight",
}
_LILICORR_ROOT = {
    **_DFLASH_ROOT,
    **{f"lilicorr.{n}": f"lilicorr.{n}.weight" for n in (
        "token_proj", "pass_hidden_proj", "context_proj", "factor_input_proj",
        "out_head", "in_head", "anchor_out_head")},
    "lilicorr.slot_embedding": "lilicorr.slot_embedding",
    "lilicorr.rank_embedding": "lilicorr.rank_embedding",
    "lilicorr.attention_bias": "lilicorr.attention_bias",
    "lilicorr.output_norm": "lilicorr.output_norm",
    "lilicorr.anchor_norm": "lilicorr.anchor_norm",
}
_LILICORR_HEAD_LAYER_RE = re.compile(r"^lilicorr\.layers\.(\d+)\.attn\.in_proj$")
# The Inkling 2 DSpark (gmlx.models.inkling2.dspark): per-layer context
# projections and tap norms, and the recurrent head. ``dspark_fuse`` and
# ``mask_embd`` are raw arrays.
_INKLING2_DSPARK_BLK = {
    **_DFLASH_BLK,
    "attn_k_ctx": "self_attn.k_ctx_proj.weight",
    "attn_v_ctx": "self_attn.v_ctx_proj.weight",
    "attn_k_ctx_norm": "self_attn.k_ctx_norm.weight",
    "dflare_norm": "dflare_norm.weight",
}
_INKLING2_DSPARK_ROOT = {
    "output_norm": "norm.weight",
    "dspark_fuse": "dspark_fuse",
    "dspark_norm": "dspark_norm.weight",
    "mask_embd": "mask_embd",
    "markov_w1": "markov_w1.weight",
    "joint_proj": "joint_proj.weight",
    "dspark_hidden_out": "hidden_out.weight",
    "markov_w2": "markov_w2.weight",
}


def inkling2_mainline_arrays(draft_gguf_path: str, arrays: dict,
                             n_layers: int) -> dict:
    """An Inkling 2 DSpark in llama.cpp's mainline layout under the Unsloth
    layout's names. The per-layer ``ctx_mix`` rows and the head's
    ``markov_ctx_mix`` stack into ``dspark_fuse`` (as weights, see
    ``DFlashConfig.inkling2_mainline``), ``ctx_norm`` and
    ``markov_ctx_norm`` are ``dflare_norm`` and ``dspark_norm``. The mask
    rows, one per draft slot, must be one trained mask. ``token_embd_norm``
    is the target's embed norm, which the drafter borrows."""
    out = dict(arrays)
    mix = [out.pop(f"blk.{i}.ctx_mix.weight") for i in range(n_layers)]
    mix.append(out.pop("markov_ctx_mix.weight"))
    out["dspark_fuse.weight"] = mx.stack([m.astype(mx.float32) for m in mix])
    for i in range(n_layers):
        out[f"blk.{i}.dflare_norm.weight"] = out.pop(f"blk.{i}.ctx_norm.weight")
    out["dspark_norm.weight"] = out.pop("markov_ctx_norm.weight")
    mask = out["mask_embd.weight"]
    if mask.ndim == 2:
        if not bool(mx.all(mask == mask[:1]).item()):
            raise ValueError(
                f"{draft_gguf_path}: mask_embd has a different row per draft "
                "slot; the Inkling 2 DSpark drafter takes one trained mask")
        out["mask_embd.weight"] = mask[0]
    out.pop("token_embd_norm.weight", None)
    return out
_DFLASH_CONTAINER_MAPS = {
    "dflash": (_DFLASH_BLK, _DFLASH_ROOT),
    "dflash2": ({**_DFLASH_BLK, **_DFLASH2_BLK}, {**_DFLASH_ROOT, **_DFLASH2_ROOT}),
    "dflash_dspark": (_DFLASH_BLK, {**_DFLASH_ROOT, **_DFLASH_DSPARK_ROOT}),
    "lilicorr": (_LILICORR_BLK, _LILICORR_ROOT),
    "dflash_dspark_inkling2": (_INKLING2_DSPARK_BLK, _INKLING2_DSPARK_ROOT),
}


def _lilicorr_blk_target(idx: int, leaf: str, n_layers: int,
                         head_layers: int) -> str | None:
    """The head-side target of LiLiCorr's ``blk.{idx}.{leaf}``, past the
    backbone's ``n_layers`` blocks."""
    i = idx - n_layers
    if i == head_layers:
        target = _LILICORR_FEATURE_BLK.get(leaf)
        return None if target is None else f"lilicorr.{target}"
    target = _LILICORR_HEAD_BLK.get(leaf)
    if target is None or i > head_layers:
        return None
    return f"lilicorr.layers.{i}.{target}"


def _dflash_target(container: str, base: str, n_layers: int | None,
                   head_layers: int) -> str | None:
    blk_map, root_map = _DFLASH_CONTAINER_MAPS[container]
    if base.startswith("blk."):
        _, idx, leaf = base.split(".", 2)
        if container == "lilicorr" and n_layers is not None \
                and int(idx) >= n_layers:
            return _lilicorr_blk_target(int(idx), leaf, n_layers, head_layers)
        target = blk_map.get(leaf)
        return None if target is None else f"layers.{idx}.{target}"
    if container == "lilicorr":
        m = _LILICORR_HEAD_LAYER_RE.match(base)
        if m:
            return f"lilicorr.layers.{m.group(1)}.in_proj.weight"
    return root_map.get(base)


def remap_dflash_arrays(arrays: dict, kquant_meta: dict, container: str,
                        *, n_layers: int | None = None, head_layers: int = 0):
    """Remap a ``dflash`` GGUF of ``container`` onto the drafter param tree.
    Closed tensor set: unknown names are hard errors (converter drift must
    surface at load, not as an unfilled param). A weight's ``.scale`` (NVFP4
    exports) lands on its module's ``out_scale``. ``n_layers`` and
    ``head_layers`` place LiLiCorr's head blocks after the backbone's."""
    from gmlx.load.planar_int8 import PLANAR_INT8_CODEC

    hf_weights: dict[str, mx.array] = {}
    hf_kquant_meta: dict[str, str] = {}
    stats = {"mapped": 0}
    for name, arr in arrays.items():
        if name.endswith((".scales", ".biases", ".qscale")):
            continue
        base, suffix = name, ""
        for s in (".weight", ".bias", ".scale"):
            if name.endswith(s):
                base, suffix = name[: -len(s)], s
                break
        target = _dflash_target(container, base, n_layers, head_layers)
        if target is None or (suffix == ".scale"
                              and not target.endswith(".weight")):
            raise RuntimeError(
                f"{container} dflash remap: unknown tensor {name!r} "
                f"(the drafter tensor set is closed)"
            )
        if suffix == ".bias":
            target = (_strip_weight(target) + ".bias"
                      if target.endswith(".weight") else target)
        elif suffix == ".scale":
            target = _strip_weight(target) + ".out_scale"
            arr = arr.reshape(-1)
        if base == "conf_proj" and suffix == ".weight" \
                and getattr(arr, "ndim", 2) == 1:
            arr = arr.reshape(1, -1)
        hf_weights[target] = arr
        codec = kquant_meta.get(name)
        if codec is not None:
            if codec == PLANAR_INT8_CODEC:
                qscale_key = _strip_weight(name) + ".qscale"
                if qscale_key not in arrays:
                    raise RuntimeError(
                        f"{container} dflash remap expected {qscale_key!r} "
                        f"alongside planar int8 tensor {name!r}, found missing "
                        "qscale entry"
                    )
                hf_weights[_strip_weight(target) + ".qscale"] = arrays[
                    qscale_key
                ]
            else:
                hf_weights[_strip_weight(target) + ".scales"] = _kq_scales(
                    arrays, name
                )
            hf_kquant_meta[target] = codec
        stats["mapped"] += 1
    return hf_weights, hf_kquant_meta, stats


def _dflash_config_from_meta(
    draft_gguf_path: str,
    meta: dict,
    target_config_dict: dict,
    container: str,
    *,
    arrays: dict,
    shapes: dict | None = None,
):
    """DFlashConfig for a ``dflash`` GGUF against its target, plus the
    capture layer ids. Drafter header keys win over the target's for the
    logit tail; ``dflash.attention.causal`` absent reads as non-causal
    (llama.cpp's reading of the same header)."""
    from .dflash_drafter import DFlashConfig

    family = target_config_dict.get("model_type")
    allowed = _arch_table.DFLASH_CONTAINER_TARGETS[container]
    if family is not None and family not in allowed:
        raise ValueError(
            f"{draft_gguf_path}: the {container} drafter serves "
            f"{'/'.join(allowed)} targets, not {family}"
        )
    layers = meta.get("dflash.target_layers")
    block_size = meta.get("dflash.block_size")
    mask_token_id = meta.get("tokenizer.ggml.mask_token_id")
    if not layers or block_size is None or mask_token_id is None:
        raise ValueError(
            f"{draft_gguf_path}: dflash.target_layers / dflash.block_size / "
            f"tokenizer.ggml.mask_token_id missing - re-run the converter"
        )
    inkling2 = container == "dflash_dspark_inkling2"
    # Any drafter on an Inkling 2 target taps layer-visit inputs and drafts
    # over the unpadded vocabulary; the DSpark head checks stay DSpark's.
    inkling_target = inkling2 or family == "inkling2"
    if inkling_target:
        # Layer-visit inputs, as the Inkling 2 capture seam takes them;
        # index len(layer_visits) is the normed final hidden state. The
        # Inkling 2 DSpark and DFlash 2 GGUFs both write [5, 23, 41, 48].
        layer_ids = tuple(int(i) for i in layers)
        n_target_layers = len(target_config_dict.get("layer_visits") or ())
        top = n_target_layers
    else:
        # llama.cpp indexes the residual ENTERING a layer, so the converter
        # writes the HF ids (layer outputs) one higher. Undo that: the
        # capture seam takes layer-output indices.
        layer_ids = tuple(int(i) - 1 for i in layers)
        n_target_layers = int(target_config_dict["num_hidden_layers"])
        top = n_target_layers - 1
    if list(layer_ids) != sorted(set(layer_ids)) or not (
        0 <= layer_ids[0] and layer_ids[-1] <= top
    ):
        raise ValueError(
            f"{draft_gguf_path}: dflash.target_layers {layers} must be "
            f"strictly increasing and within [{0 if inkling_target else 1}, "
            f"{n_target_layers}]"
        )
    hidden = int(target_config_dict["hidden_size"])
    declared = meta.get("dflash.embedding_length")
    if declared is not None and int(declared) != hidden:
        raise ValueError(
            f"{draft_gguf_path}: dflash.embedding_length {declared} != "
            f"target hidden_size {hidden}"
        )
    vocab = int(target_config_dict["vocab_size"])
    padded_vocab = None
    mainline = inkling2 and "markov_w2.weight" in arrays
    if inkling_target:
        # Drafts are drawn over the unpadded vocabulary; the head keeps the
        # padded rows, and so does the Unsloth layout's markov table.
        padded_vocab = vocab
        vocab = int(target_config_dict.get("unpadded_vocab_size") or vocab)
        rows = vocab if mainline else padded_vocab
        for name in ("markov_w1", "markov_w2"):
            ne = (shapes or {}).get(name + ".weight")
            if ne is not None and int(ne[-1]) != rows:
                raise ValueError(
                    f"{draft_gguf_path}: {name} has {ne[-1]} rows, the "
                    f"drafter needs {rows}")
        if mainline:
            padded_vocab = None
    if container == "dflash2" and shapes:
        for name in ("selector_predecessor.weight", "selector_successor.weight"):
            ne = shapes.get(name)
            if ne is not None and int(ne[-1]) != vocab:
                raise ValueError(
                    f"{draft_gguf_path}: {name} has {ne[-1]} rows, the "
                    f"target vocab is {vocab}"
                )
    # block_count is the backbone; LiLiCorr's head blocks follow it.
    n_layers = int(meta.get("dflash.block_count") or 0) or 1 + max(
        int(n.split(".")[1]) for n in arrays if n.startswith("blk."))
    pattern = meta.get("dflash.attention.sliding_window_pattern") or ()
    layer_types = [
        "sliding_attention" if bool(t) else "full_attention" for t in pattern
    ] or ["full_attention"] * n_layers
    window = int(meta.get("dflash.attention.sliding_window") or 0) or None
    # NoPE layers and a context window for full layers: keys gmlx's own
    # converter writes (llama.cpp reads rope_pattern for targets only).
    rope_layers = [bool(v) for v in
                   (meta.get("dflash.attention.rope_pattern") or ())]
    if rope_layers and len(rope_layers) != n_layers:
        raise ValueError(
            f"{draft_gguf_path}: dflash.attention.rope_pattern has "
            f"{len(rope_layers)} entries for {n_layers} layers")
    context_window = meta.get("dflash.attention.context_window")
    context_window = int(context_window) if context_window else None
    native_total, block_total = _drafter_block_depths(
        block_size, _DFLASH_BLOCK_DEFAULT[container])
    rope_scaling = None
    rs_type = meta.get("dflash.rope.scaling.type")
    if rs_type and rs_type != "none":
        rope_scaling = {"type": rs_type, "rope_type": rs_type}
        factor = meta.get("dflash.rope.scaling.factor")
        if factor is not None:
            rope_scaling["factor"] = float(factor)
    # The drafter's own header and the run options decide its rope, as
    # llama.cpp copies the rope flags into the draft context; its trained
    # context is its own (or the target's trained one, never the target's
    # extended one). The class reads type and factor only.
    n_ctx_train = int(
        meta.get("dflash.context_length")
        or target_config_dict.get(rope_mod.TRAINED_CONTEXT_KEY)
        or target_config_dict["max_position_embeddings"])
    scaling = rope_mod.resolve(meta, "dflash", rope_mod.active_override(),
                               n_ctx_train=n_ctx_train)
    causal = meta.get("dflash.attention.causal")
    if container == "dflash2":
        # DFlash 2 feeds logits to its candidate selector, so only transforms
        # declared in the drafter's own header apply (matching llama.cpp
        # dflash.cpp and SGLang DFlash2DraftModel; inheriting the target's
        # logit scale shrinks unary logits relative to the selector codebook).
        softcap = meta.get("dflash.final_logit_softcapping")
        logit_scale = float(meta.get("dflash.logit_scale", 1.0))
    else:
        softcap = meta.get("dflash.final_logit_softcapping",
                           target_config_dict.get("final_logit_softcapping"))
        logit_scale = float(meta.get(
            "dflash.logit_scale",
            target_config_dict.get("output_multiplier", 1.0)))
    markov_rank, confidence, snr_range, anchor = 0, False, None, True
    runtime_block = (_measured_block(meta, block_total)
                     if container == "dflash2" else None)
    if container == "dflash_dspark":
        markov_rank, confidence, snr_range, anchor = _dspark_head_keys(
            draft_gguf_path, meta, arrays, shapes)
        # The anchor row proposes a token too, so the engine's block total
        # (verify rows) is one more than the drafter's row count.
        native_total, block_total = _drafter_block_depths(
            int(block_size) + int(anchor), None)
        runtime_block = _measured_block(meta, block_total)
    if inkling2:
        markov_rank, confidence, snr_range, anchor = _dspark_head_keys(
            draft_gguf_path, meta, arrays, shapes)
        if (anchor or confidence or snr_range or causal or not window
                or int(block_size) != 8 or not softcap or softcap <= 0
                or layer_ids[-1] != n_target_layers):
            raise ValueError(
                f"{draft_gguf_path}: the Inkling 2 DSpark drafter needs a "
                "non-causal block of 8 with a non-drafting anchor, a sliding "
                "window, a logit softcap, the final hidden state as its last "
                "tap and no confidence or log-SNR head")
        # The anchor row sees the window before it as well; the mainline
        # converter writes the window with that row counted.
        if not mainline:
            window += 1
    config = DFlashConfig(
        hidden_size=hidden,
        intermediate_size=int(meta["dflash.feed_forward_length"]),
        num_hidden_layers=n_layers,
        num_attention_heads=int(meta["dflash.attention.head_count"]),
        num_key_value_heads=int(meta["dflash.attention.head_count_kv"]),
        head_dim=int(meta["dflash.attention.key_length"]),
        rms_norm_eps=float(meta["dflash.attention.layer_norm_rms_epsilon"]),
        vocab_size=vocab,
        max_position_embeddings=n_ctx_train,
        rope_theta=float(meta["dflash.rope.freq_base"]),
        rope_scaling=rope_scaling,
        gmlx_rope_scaling=(dataclasses.asdict(scaling) if scaling.active
                           else None),
        tie_word_embeddings=False,
        block_size=block_total,
        native_block_size=native_total,
        runtime_block_size=runtime_block,
        mask_token_id=int(mask_token_id),
        target_layer_ids=list(layer_ids),
        num_target_layers=n_target_layers,
        layer_types=layer_types,
        sliding_window=window,
        rope_layers=rope_layers,
        context_window=context_window,
        is_causal=None if causal is None else bool(causal),
        final_logit_softcapping=softcap or None,
        output_multiplier=logit_scale,
        input_embedding_scale=float(meta.get("dflash.embedding_scale", 1.0)),
        conv_kernel_size=int(meta.get("dflash.conv_kernel_size") or 0),
        conv_group_size=int(meta.get("dflash.conv_group_size") or 0),
        selector_rank=int(meta.get("dflash.selector_rank") or 0),
        selector_top_k=int(meta.get("dflash.selector_top_k") or 0),
        selector_softcap_post=bool(
            meta.get("dflash.selector_softcap_after_correction") or False),
        markov_rank=markov_rank,
        confidence_head=confidence,
        log_snr_range=snr_range,
        sample_from_anchor=anchor,
        padded_vocab_size=padded_vocab,
        inkling2_mainline=mainline,
        attention_sinks=any(n.endswith(".attn_sinks.weight") for n in arrays),
        # DSpark's mask-block embedding takes no token norm (llama.cpp).
        token_norm=(container == "dflash2"
                    and "token_embd_norm.weight" in arrays),
        **(_lilicorr_head_keys(draft_gguf_path, meta)
           if container == "lilicorr" else {}),
    )
    return config, layer_ids


def _lilicorr_head_keys(draft_gguf_path: str, meta: dict) -> dict:
    """The LiLiCorr head sizes, every key required as llama.cpp's dflash
    loader requires them once ``lilicorr.hidden_size`` is present."""
    keys = {
        "lilicorr_hidden_size": "lilicorr.hidden_size",
        "lilicorr_top_k": "lilicorr.candidate_topk",
        "lilicorr_heads": "lilicorr.num_heads",
        "lilicorr_layers": "lilicorr.num_layers",
        "lilicorr_factor_dim": "lilicorr.factor_dim",
        "lilicorr_mlp_size": "lilicorr.mlp_hidden_size",
        "lilicorr_vector_eps": "lilicorr.vector_eps",
        "lilicorr_logit_scale": "lilicorr.logit_scale",
    }
    missing = [k for k in keys.values() if meta.get(k) is None]
    if missing:
        raise ValueError(f"{draft_gguf_path}: LiLiCorr keys missing: {missing}")
    out = {f: meta[k] for f, k in keys.items()}
    for f in ("lilicorr_vector_eps", "lilicorr_logit_scale"):
        out[f] = float(out[f])
    for f in set(out) - {"lilicorr_vector_eps", "lilicorr_logit_scale"}:
        out[f] = int(out[f])
    hidden, heads = out["lilicorr_hidden_size"], out["lilicorr_heads"]
    if not hidden or not heads or hidden % heads or not out["lilicorr_top_k"]:
        raise ValueError(f"{draft_gguf_path}: invalid LiLiCorr head sizes {out}")
    return out


def _measured_block(meta: dict, block_total: int) -> int | None:
    """The measured block total of a drafter in :data:`_DRAFTER_BLOCK_BY_ID`,
    by its declared base id, or None."""
    from gmlx.load.discovery import declared_base_ids

    for base_id in declared_base_ids(meta):
        if base_id in _DRAFTER_BLOCK_BY_ID:
            return min(_DRAFTER_BLOCK_BY_ID[base_id], block_total)
    return None


def _dspark_head_keys(draft_gguf_path: str, meta: dict, arrays: dict,
                      shapes: dict | None = None):
    """The DSpark head facts of a DFlash-backbone drafter, read the way
    llama.cpp's dflash loader reads them: the rank from the markov table's
    logical row width, the confidence head from its tensor, log-SNR
    conditioning from its key with both bounds required, the anchor
    convention from its key."""
    w1 = arrays.get("markov_w1.weight")
    rank = int(meta.get("dflash.markov_rank") or 0)
    ne = (shapes or {}).get("markov_w1.weight")
    if rank <= 0 and ne:
        rank = int(ne[0])
    elif rank <= 0 and w1 is not None:
        # Float tables only: a quantized table's last axis counts bytes.
        rank = int(w1.shape[-1])
    if rank <= 0:
        raise ValueError(f"{draft_gguf_path}: dflash.markov_rank missing")
    # llama.cpp builds the head when the tensor is present. Converters
    # write the key as has_confidence_head (llama.cpp) or confidence_head.
    confidence = "conf_proj.weight" in arrays
    for key in ("dflash.has_confidence_head", "dflash.confidence_head"):
        if meta.get(key) and not confidence:
            raise ValueError(
                f"{draft_gguf_path}: {key} is set but conf_proj.weight is "
                "missing")
    snr_range = None
    if bool(meta.get("dflash.log_snr_conditioning", False)):
        lo, hi = meta.get("dflash.min_log_snr"), meta.get("dflash.max_log_snr")
        if lo is None or hi is None or not float(hi) > float(lo):
            raise ValueError(
                f"{draft_gguf_path}: dflash.log_snr_conditioning needs "
                "min_log_snr < max_log_snr")
        for name in ("log_snr_fc1.weight", "log_snr_fc2.weight"):
            if name not in arrays:
                raise ValueError(f"{draft_gguf_path}: {name} missing")
        snr_range = (float(lo), float(hi))
    anchor = meta.get("dflash.sample_from_anchor")
    anchor = True if anchor is None else bool(anchor)
    return rank, confidence, snr_range, anchor


def _wire_dflash_capture(target, layer_ids, meta: dict | None = None) -> None:
    """Arm the target's packed-hidden capture for ``layer_ids``."""
    lm = getattr(target, "language_model", target)
    if not callable(getattr(lm, "set_dflash_capture", None)):
        raise RuntimeError(
            "DFlash drafters need a target carrying the _dflash_capture seam "
            "(muse_glimmer, gemma4, owned qwen3_5, ricursive, inkling2, "
            f"qwen4_exp); got {type(lm).__name__}"
        )
    tap_mode = None
    if meta is not None and meta.get("dflash.tap_mode") is not None:
        from gmlx.load.gguf_meta import read_string

        tap_mode = read_string(meta, "dflash.tap_mode")
    if tap_mode is not None:
        import inspect

        if "tap_mode" in inspect.signature(lm.set_dflash_capture).parameters:
            lm.set_dflash_capture(layer_ids, tap_mode=tap_mode)
        elif tap_mode != "block_readout":
            raise ValueError(
                f"{type(lm).__name__}.set_dflash_capture does not support "
                f"dflash.tap_mode={tap_mode!r}"
            )
        else:
            lm.set_dflash_capture(layer_ids)
    else:
        lm.set_dflash_capture(layer_ids)


def _load_plain_dflash_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    shapes: dict | None = None,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build + load + bind a plain DFlash drafter (Muse Glimmer, Gemma 4),
    and wire the target's ``_dflash_capture`` so every engine-facing hidden
    carries the captured residuals."""
    from gmlx.models.muse_glimmer.dflash import MuseGlimmerDFlashDrafter

    from .dflash_drafter import DFlashDrafter

    family = str(target_config_dict.get("model_type") or "dflash")
    config, layer_ids = _dflash_config_from_meta(
        draft_gguf_path, meta, target_config_dict, "dflash",
        arrays=arrays, shapes=shapes)
    cls = MuseGlimmerDFlashDrafter if family == "muse_glimmer" else DFlashDrafter
    drafter = cls(config)
    log(
        f"[mtp] drafter: {family} dflash layers={config.num_hidden_layers} "
        f"targets={layer_ids} block_total={config.block_size} "
        f"window={config.sliding_window} causal={bool(config.is_causal)}"
    )

    d_weights, d_meta, d_stats = remap_dflash_arrays(
        arrays, kquant_meta, "dflash")
    log(f"[mtp] drafter remap: {d_stats}")
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    drafter.bind(target)
    _wire_dflash_capture(target, layer_ids, meta=meta)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    # No draft-side head quantization: the drafter borrows the target's head.
    log("[mtp] dflash drafter bound; target capture layers wired")
    _stamp_mtp_width_cap(drafter, family, target=target,
                         hard_limit=1, log=log)
    return drafter


# DFlash 2 and DFly2 row cut by target family (``row_floor`` of
# DFlash2Drafter and HyV4DFly2Drafter): the chance under which a draft is
# not worth its verify row. A row costs most where the target is a mixture
# of experts, since each row routes its own.
_DFLASH2_ROW_FLOOR = {
    "qwen4_exp": 0.3,
    "hy_v4": 0.3,
    "hy_v4_flash": 0.3,
}


# DFlash 2 batch width by target family (_dflash2_width_family): the
# drafter keeps one ring a row and drafts every row in one forward, B x
# block within _BATCH_ROWS, up to the limit. Other families, Qwen3.8-Flash-
# Next included, stay one row (hard limit 1).
_DFLASH2_BATCH_LIMIT = {
    "qwen4": 8,
    "muse_glimmer": 8,
}
# The widest batch that speculates by default. Qwen4 Q4_K_S, summed tok/s
# over plain: 2 streams code 1.37x, prose 1.00x; 4 streams code 1.19x,
# prose 0.97x; 8 streams 0.97x to 1.00x. Muse Glimmer 1.5 30B (NVFP4 and
# Q8_0, recommended sampling): 1 stream 1.97x to 2.13x; 2 streams 1.57x to
# 1.72x; 4 streams 1.48x to 1.75x at 180 and 4096 prompt tokens; 8 streams
# 0.75x to 0.98x on NVFP4 and 1.02x to 1.14x on Q8_0. speculative_width_cap
# widens it to the limit.
_DFLASH2_BATCH_CAP = {
    "qwen4": 4,
    "muse_glimmer": 4,
}


def _dflash2_width_family(target_config_dict: dict) -> str:
    """The key of a DFlash 2 target in the batch width tables: its
    model_type, or _qwen4exp_width_family's for a qwen4_exp target."""
    family = str(target_config_dict.get("model_type") or "dflash2")
    if family == "qwen4_exp":
        return _qwen4exp_width_family(target_config_dict)
    return family


def _stamp_dflash2_width_cap(drafter, family: str, *, target=None,
                             log=loadlog.verbose_print):
    """The DFlash 2 drafter's width cap and limit on a ``family`` target."""
    if family == "muse_glimmer":
        lm = getattr(target, "language_model", target)
        if target is None or bool(getattr(lm, "row_ends_rollback", False)):
            object.__setattr__(drafter, "row_ends_rollback", True)
    limit = _DFLASH2_BATCH_LIMIT.get(family)
    return _stamp_mtp_width_cap(
        drafter, family, target=target, hard_limit=limit or 1,
        measured_cap=_DFLASH2_BATCH_CAP.get(family) if limit else None,
        log=log)


def _dflash2_row_floor(model_type) -> float:
    """GMLX_DFLASH_ROW_FLOOR, else the family's row, else 0 (no cut)."""
    floor = env_float("GMLX_DFLASH_ROW_FLOOR", -1.0)
    if floor < 0:
        floor = _DFLASH2_ROW_FLOOR.get(str(model_type), 0.0)
    return min(max(float(floor), 0.0), 1.0)


# DFly2 row cut on the drafter's confidence head (``conf_floor`` of
# HyV4DFly2Drafter): rows stay while the product of the head's chances
# holds at or above it. It takes the cut over the row floor, which stays
# the cut of a drafter with no head.
_DFLY2_CONF_FLOOR = {
    "hy_v4": 0.5,
}


def _dfly2_conf_floor(model_type) -> float:
    """GMLX_DFLY2_CONF_FLOOR, else the family's row, else 0 (no cut on the
    head)."""
    floor = env_float("GMLX_DFLY2_CONF_FLOOR", -1.0)
    if floor < 0:
        floor = _DFLY2_CONF_FLOOR.get(str(model_type), 0.0)
    return min(max(float(floor), 0.0), 1.0)


def _load_dflash2_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    shapes: dict | None = None,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build + load + bind a DFlash 2 drafter (conv-wrapped draft layers plus
    the candidate selector) and wire the target's ``_dflash_capture``."""
    from .dflash_drafter import DFlash2Drafter

    config, layer_ids = _dflash_config_from_meta(
        draft_gguf_path, meta, target_config_dict, "dflash2",
        arrays=arrays, shapes=shapes)
    drafter = DFlash2Drafter(config)
    log(
        f"[mtp] drafter: dflash2 layers={config.num_hidden_layers} "
        f"targets={layer_ids} block_total={config.block_size} "
        f"(native {config.native_block_size}) window={config.sliding_window} "
        f"causal={bool(config.is_causal)} selector top_k={config.selector_top_k} "
        f"rank={config.selector_rank} conv={config.conv_kernel_size}x"
        f"{config.conv_group_size} logit_scale={config.output_multiplier} "
        f"softcap={config.final_logit_softcapping}"
    )

    d_weights, d_meta, d_stats = remap_dflash_arrays(arrays, kquant_meta, "dflash2")
    log(f"[mtp] drafter remap: {d_stats}")
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    from . import dflash_drafter as _dd

    if _dd._LAYER_CODEC:
        nbytes = drafter.layer_codec(_dd._LAYER_CODEC)
        log(f"[mtp] drafter layers re-encoded in {_dd._LAYER_CODEC}: "
            f"{nbytes / 2**20:.1f} MiB")
    drafter.bind(target)
    _wire_dflash_capture(target, layer_ids, meta=meta)
    drafter.row_floor = _dflash2_row_floor(target_config_dict.get("model_type"))

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] dflash2 drafter bound; target capture layers wired"
        + (f"; row floor {drafter.row_floor:g}" if drafter.row_floor else ""))
    _patch_draft_head_quantized(drafter, "lm_head")
    _stamp_dflash2_width_cap(drafter, _dflash2_width_family(target_config_dict),
                             target=target, log=log)
    return drafter


def _load_dflash_dspark_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    shapes: dict | None = None,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build + load + bind a DSpark drafter on the DFlash backbone and wire
    the target's ``_dflash_capture``."""
    from .dflash_drafter import DSparkDFlashDrafter

    config, layer_ids = _dflash_config_from_meta(
        draft_gguf_path, meta, target_config_dict, "dflash_dspark",
        arrays=arrays, shapes=shapes)
    drafter = DSparkDFlashDrafter(config)
    log(
        f"[mtp] drafter: dflash_dspark layers={config.num_hidden_layers} "
        f"targets={layer_ids} block_total={config.block_size} "
        f"(native {config.native_block_size}) window={config.sliding_window} "
        f"causal={bool(config.is_causal)} markov_rank={config.markov_rank} "
        f"confidence={config.confidence_head} log_snr={config.log_snr_range} "
        f"anchor_drafts={config.sample_from_anchor}"
    )

    d_weights, d_meta, d_stats = remap_dflash_arrays(
        arrays, kquant_meta, "dflash_dspark")
    log(f"[mtp] drafter remap: {d_stats}")
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    drafter.bind(target)
    _wire_dflash_capture(target, layer_ids, meta=meta)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] dflash_dspark drafter bound; target capture layers wired")
    _stamp_mtp_width_cap(
        drafter, str(target_config_dict.get("model_type") or "dflash_dspark"),
        target=target, hard_limit=1, log=log)
    return drafter


def _load_inkling2_dspark_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    shapes: dict | None = None,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build + load + bind the Inkling 2 DSpark drafter and wire the
    target's ``_dflash_capture`` with its layer-visit taps."""
    from gmlx.models.inkling2.dspark import Inkling2DSparkDrafter

    config, layer_ids = _dflash_config_from_meta(
        draft_gguf_path, meta, target_config_dict, "dflash_dspark_inkling2",
        arrays=arrays, shapes=shapes)
    drafter = Inkling2DSparkDrafter(config)
    log(
        f"[mtp] drafter: inkling2 dspark layers={config.num_hidden_layers} "
        f"taps={layer_ids} block_total={config.block_size} "
        f"(native {config.native_block_size}) window={config.sliding_window} "
        f"markov_rank={config.markov_rank}"
        + (" layout=mainline" if config.inkling2_mainline else "")
    )
    if config.inkling2_mainline:
        arrays = inkling2_mainline_arrays(draft_gguf_path, arrays,
                                          config.num_hidden_layers)
    d_weights, d_meta, d_stats = remap_dflash_arrays(
        arrays, kquant_meta, "dflash_dspark_inkling2")
    log(f"[mtp] drafter remap: {d_stats}")
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
        # The tap mix and the recurrent head run in fp32, as the
        # reference's F32 tensors do.
        fp32_keep=("dspark_fuse", "mask_embd", "norm.weight",
                   "markov_w2.bias"),
    )
    drafter.bind(target)
    _wire_dflash_capture(target, layer_ids, meta=meta)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] inkling2 dspark drafter bound; target capture taps wired")
    _stamp_mtp_width_cap(drafter, "inkling2", target=target, hard_limit=1,
                         log=log)
    return drafter


def _load_lilicorr_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    shapes: dict | None = None,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build + load + bind a LiLiCorr drafter and wire the target's
    ``_dflash_capture``."""
    from .lilicorr_drafter import LiLiCorrDrafter

    config, layer_ids = _dflash_config_from_meta(
        draft_gguf_path, meta, target_config_dict, "lilicorr",
        arrays=arrays, shapes=shapes)
    drafter = LiLiCorrDrafter(config)
    log(
        f"[mtp] drafter: lilicorr layers={config.num_hidden_layers} "
        f"targets={layer_ids} block_total={config.block_size} "
        f"(native {config.native_block_size}) window={config.sliding_window} "
        f"sinks={config.attention_sinks} head top_k={config.lilicorr_top_k} "
        f"layers={config.lilicorr_layers}"
    )
    d_weights, d_meta, d_stats = remap_dflash_arrays(
        arrays, kquant_meta, "lilicorr", n_layers=config.num_hidden_layers,
        head_layers=config.lilicorr_layers)
    log(f"[mtp] drafter remap: {d_stats}")
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
        # The head runs in fp32, as llama.cpp's F32 head tensors do.
        fp32_keep=("lilicorr.",),
    )
    drafter.bind(target)
    _wire_dflash_capture(target, layer_ids, meta=meta)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] lilicorr drafter bound; target capture layers wired")
    _stamp_mtp_width_cap(
        drafter, str(target_config_dict.get("model_type") or "lilicorr"),
        target=target, hard_limit=1, log=log)
    return drafter


_CODEC_NOTED: list = []


def _note_codec_ignored(kind: str) -> None:
    """Warn once that GMLX_DFLASH_DRAFT_CODEC leaves a drafter that is not
    DFlash 2 as its file has it."""
    from .dflash_drafter import _LAYER_CODEC

    if _LAYER_CODEC and not _CODEC_NOTED:
        _CODEC_NOTED.append(kind)
        loadlog.warn(f"[mtp] GMLX_DFLASH_DRAFT_CODEC reaches DFlash 2 drafters "
                     f"only; this {kind} drafter keeps its file's weights")


def _load_dflash_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
):
    """Load a ``dflash`` companion drafter: a plain DFlash drafter, a DFlash
    2 drafter or a DSpark drafter on the DFlash backbone, by container. The
    DeepSeek DSpark ``dflash`` GGUFs load through the deepseek_v4 path."""
    active_before = _active_now()
    arrays, kquant_meta, d_arch, meta, shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    if d_arch != "dflash":
        raise ValueError(
            f"{draft_gguf_path}: expected a dflash drafter GGUF, got arch "
            f"{d_arch!r}"
        )
    container = dflash_container(arrays)
    log(f"[mtp] drafter gguf ({d_arch}/{container}): {len(arrays)} arrays, "
        f"{len(kquant_meta)} kquant")
    loaders = {
        "dflash2": _load_dflash2_drafter,
        "dflash_dspark": _load_dflash_dspark_drafter,
        "dflash": _load_plain_dflash_drafter,
        "lilicorr": _load_lilicorr_drafter,
        "dflash_dspark_inkling2": _load_inkling2_dspark_drafter,
        "dfly2": _load_hy_v4_flash_dfly2_drafter,
    }
    loader = loaders.get(container)
    if loader is None:
        raise ValueError(
            f"{draft_gguf_path}: this dflash GGUF holds the {container} "
            f"drafter, which loads only against a deepseek_v4 target"
        )
    if container != "dflash2":
        _note_codec_ignored(container)
    return loader(
        draft_gguf_path,
        target,
        target_config_dict,
        arrays=arrays,
        kquant_meta=kquant_meta,
        meta=meta,
        shapes=shapes,
        active_before=active_before,
        log=log,
    )


def _drafter_header_arch(draft_gguf_path: str) -> str | None:
    """The companion GGUF's ``general.architecture`` from a header-only read."""
    from gmlx.load.discovery import header_meta

    meta = header_meta(draft_gguf_path)
    return meta.get("arch") if meta else None


def _assistant_kind(model_type: str | None, draft_gguf_path: str) -> str:
    """Which companion loader a ``--draft-gguf`` takes: ``deepseek4`` for a
    deepseek_v4 target (its drafters share the ``dflash`` tag with DSpark),
    ``nemotron`` for a nemotron_h MTP sidecar, ``hy_v4_dfly2`` for a Hy4
    target or a DFly2 header, ``dflash`` for a muse_glimmer
    target or any ``dflash`` header, else ``gemma4``. Each loader validates
    the pairing it is handed."""
    if model_type == "deepseek_v4":
        return "deepseek4"
    if model_type == "deepseek_v41":
        return "deepseek41"
    header_arch = _drafter_header_arch(draft_gguf_path)
    if model_type == "hy_v4" or header_arch == "hy_v4_dfly2":
        return "hy_v4_dfly2"
    if model_type == "qwen4_exp" and header_arch != "dflash":
        return "qwen4exp"
    if model_type == "nemotron_h" and header_arch != "dflash":
        return "nemotron"
    if model_type == "nemochonk" and header_arch != "dflash":
        return "nemochonk"
    if model_type == "muse_glimmer" or header_arch == "dflash":
        return "dflash"
    return "gemma4"


def normalize_dflash_arrays(arrays: dict, kquant_meta: dict, meta: dict):
    """Translate a llama.cpp ``dflash`` GGUF (tensor names and metadata) to
    the ``deepseek4-dspark`` namespace. Returns ``(arrays, kquant_meta,
    meta)`` ready for :func:`_load_deepseek4_dspark_drafter`."""
    stages = {
        int(n.split(".")[1]) for n in arrays if n.startswith("blk.")
    }
    if not stages:
        raise RuntimeError("dflash normalize: no blk.* stage tensors found")
    last_stage = max(stages)
    n_arrays = {
        _dflash_rename(name, last_stage): arr for name, arr in arrays.items()
    }
    n_kquant = {
        _dflash_rename(name, last_stage): codec
        for name, codec in kquant_meta.items()
    }
    n_meta = dict(meta)
    block_size = meta.get("dflash.block_size")
    if block_size is not None:
        n_meta["dspark.block_size"] = block_size
    # llama.cpp's V4 converter writes capture layers shifted +1 (layer 0 is
    # the embedding); V4.1 single-pass DSpark writes 0-indexed layer ids as-is.
    layers = meta.get("dflash.target_layers")
    single_pass = bool(meta.get("dflash.hyper_connection.single_pass", False))
    if layers is not None:
        shift = 0 if single_pass else 1
        n_meta["dspark.target_layer_ids"] = [int(i) - shift for i in layers]
    mask = meta.get("tokenizer.ggml.mask_token_id")
    if mask is not None:
        n_meta["dspark.noise_token_id"] = int(mask)
    w1 = n_arrays.get(f"mtp.{last_stage}.markov_head.markov_w1.weight")
    if w1 is not None and "dspark.markov_rank" not in n_meta:
        n_meta["dspark.markov_rank"] = int(min(w1.shape))
    return n_arrays, n_kquant, n_meta


def remap_deepseek4_dspark_arrays(
    arrays: dict,
    kquant_meta: dict,
    *,
    n_stages: int,
    o_groups: int,
    o_lora_rank: int,
):
    """Remap a ``deepseek4-dspark`` GGUF onto the DeepseekV4DSparkDrafter
    param tree. Closed tensor set: unknown ``mtp.*`` names are hard errors
    (converter drift must surface at load, not as an unfilled param)."""
    hf_weights: dict[str, mx.array] = {}
    hf_kquant_meta: dict[str, str] = {}
    stats = {"mapped": 0}
    for name, arr in arrays.items():
        if name.endswith(".scales") or name.endswith(".biases"):
            continue
        parts = name.split(".", 2)
        if len(parts) != 3 or parts[0] != "mtp" or not parts[1].isdigit():
            raise RuntimeError(
                f"deepseek4 DSpark remap: unexpected tensor {name!r} "
                f"(the drafter tensor set is closed)"
            )
        stage = int(parts[1])
        if stage >= n_stages:
            raise RuntimeError(
                f"deepseek4 DSpark remap: {name!r} exceeds stage count "
                f"{n_stages}"
            )
        rest = parts[2]
        base = rest[: -len(".weight")] if rest.endswith(".weight") else rest
        top_raw = _DSPARK_TOP_RAW.get(base)
        if top_raw is not None:
            hf_weights[top_raw] = arr
            stats["mapped"] += 1
            continue
        stage_raw = _DSPARK_STAGE_RAW.get(base)
        if stage_raw is not None:
            hf_weights[f"stages.{stage}.{stage_raw}"] = arr
            stats["mapped"] += 1
            continue
        top = _DSPARK_TOP_MAP.get(base)
        if top is not None:
            target = top
        else:
            mapped = _DSPARK_STAGE_MAP.get(base)
            if mapped is None:
                raise RuntimeError(
                    f"deepseek4 DSpark remap: unknown tensor {name!r} "
                    f"(converter drift?)"
                )
            target = f"stages.{stage}.{mapped}"
        codec = kquant_meta.get(name)
        if base == "attn_output_a":
            arr = arr.reshape(o_groups, o_lora_rank, -1)
        hf_weights[target] = arr
        if codec is not None:
            scales = _kq_scales(arrays, name)
            if base == "attn_output_a" and scales.ndim == 2:
                scales = scales.reshape(o_groups, o_lora_rank, -1)
            hf_weights[_strip_weight(target) + ".scales"] = scales
            hf_kquant_meta[target] = codec
        stats["mapped"] += 1
    return hf_weights, hf_kquant_meta, stats


def _dspark_meta(meta: dict, key: str, default=None):
    """dspark kv with the ds4 alias order (deepseek4.dspark.X first)."""
    for k in (
        f"deepseek4.dspark.{key}",
        f"deepseek4.dspark_{key}",
        f"dspark.{key}",
    ):
        if k in meta:
            return meta[k]
    return default


def _load_deepseek4_dspark_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build + load + bind the DSpark drafter from its companion GGUF (arch
    ``deepseek4-dspark``: 3 chained V4 blocks under ``mtp.{k}.*`` reading
    target hiddens from ``dspark.target_layer_ids``, plus markov/confidence
    heads). Also wires the target's ``_dspark_capture`` so every
    engine-facing hidden carries the capture pack."""
    from gmlx.models.deepseek_v4.dspark import (
        DeepseekV4DSparkConfig,
        DeepseekV4DSparkDrafter,
    )
    from gmlx.models.deepseek_v4.model import ModelArgs, ensure_registered

    ensure_registered()
    stage_indices = [
        int(n.split(".")[1]) for n in arrays if n.startswith("mtp.")
    ]
    if not stage_indices:
        raise ValueError(
            f"{draft_gguf_path}: no mtp.* stage tensors found in dspark drafter"
        )
    n_stages = 1 + max(stage_indices)
    draft_len = int(_dspark_meta(meta, "block_size", 5))
    layer_ids = tuple(
        int(i) for i in (_dspark_meta(meta, "target_layer_ids") or ())
    )
    noise_token_id = _dspark_meta(meta, "noise_token_id")
    if not layer_ids or noise_token_id is None:
        raise ValueError(
            f"{draft_gguf_path}: dspark.target_layer_ids / "
            f"dspark.noise_token_id metadata missing - re-run the converter"
        )
    args = ModelArgs.from_dict(target_config_dict)
    n = int(args.num_hidden_layers)
    if (
        list(layer_ids) != sorted(set(layer_ids))
        or layer_ids[0] < 0
        or layer_ids[-1] >= n
    ):
        raise ValueError(
            f"{draft_gguf_path}: dspark.target_layer_ids {layer_ids} must be "
            f"strictly increasing and < {n}"
        )
    args.compress_ratios = list(args.compress_ratios) + [0] * n_stages
    native_total, block_total = _drafter_block_depths(draft_len + 1)
    drafter = DeepseekV4DSparkDrafter(
        DeepseekV4DSparkConfig(
            text=args,
            n_stages=n_stages,
            draft_len=draft_len,
            noise_token_id=int(noise_token_id),
            target_layer_ids=layer_ids,
            markov_rank=int(_dspark_meta(meta, "markov_rank", 256)),
            block_size=block_total,
            native_block_size=native_total,
        )
    )
    log(
        f"[mtp] drafter: dspark stages={n_stages} draft_len={draft_len} "
        f"targets={layer_ids} block_total={block_total} "
        f"window={args.sliding_window}"
    )

    d_weights, d_meta, d_stats = remap_deepseek4_dspark_arrays(
        arrays,
        kquant_meta,
        n_stages=n_stages,
        o_groups=args.o_groups,
        o_lora_rank=args.o_lora_rank,
    )
    log(f"[mtp] drafter remap: {d_stats}")

    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["deepseek_v4"]
        + ("confidence_proj.",),
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    drafter.bind(target)

    lm = getattr(target, "language_model", target)
    if not hasattr(lm, "_dspark_capture"):
        raise RuntimeError(
            "DSpark drafter needs a DeepseekV4SpecLM target (with the "
            f"_dspark_capture seam); got {type(lm).__name__}"
        )
    lm._dspark_capture = layer_ids

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] dspark drafter bound; target capture layers wired")
    _patch_draft_head_quantized(drafter)
    _stamp_mtp_width_cap(drafter, "deepseek_v4", target=target, log=log)
    return drafter


def _load_deepseek41_dspark_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
    target_gguf_path: str | None = None,
):
    """Build, load, and bind the DeepSeek-V4.1 DSpark drafter."""
    from dataclasses import replace as _replace

    from gmlx.models.deepseek_v4.model import install_gemv_row_fusion
    from gmlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkConfig,
        DeepseekV41DSparkDrafter,
    )
    from gmlx.models.deepseek_v41.model import ModelArgs, ensure_registered

    ensure_registered()
    active_before = _active_now()
    arrays, kquant_meta, d_arch, meta, _shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy
    )
    note_cross_checkpoint_drafter(
        draft_gguf_path, meta, target_gguf_path, log=log
    )
    if d_arch == "dflash":
        container = dflash_container(arrays)
        if container != "dspark":
            raise ValueError(
                f"{draft_gguf_path}: expected a dspark container for a "
                f"deepseek_v41 target, got {container!r}; pass a "
                "DeepSeek-V4.1 DSpark drafter GGUF with --draft-gguf or "
                "run with --no-mtp"
            )
        arrays, kquant_meta, meta = normalize_dflash_arrays(
            arrays, kquant_meta, meta
        )
        d_arch = "deepseek4-dspark"
    if d_arch != "deepseek4-dspark":
        raise ValueError(
            f"{draft_gguf_path}: expected a dflash or deepseek4-dspark "
            f"drafter GGUF for a deepseek_v41 target, got arch {d_arch!r}; "
            "pass a DeepSeek-V4.1 DSpark drafter GGUF with --draft-gguf or "
            "run with --no-mtp"
        )
    _note_codec_ignored("dspark")

    stage_indices = [
        int(n.split(".")[1]) for n in arrays if n.startswith("mtp.")
    ]
    if not stage_indices:
        raise ValueError(
            f"{draft_gguf_path}: expected mtp.* stage tensors in dspark "
            "drafter, found none; pass a DeepSeek-V4.1 DSpark drafter GGUF "
            "or re-run the converter"
        )
    n_stages = 1 + max(stage_indices)
    draft_len = int(_dspark_meta(meta, "block_size", 5))
    from gmlx.cache.kv_cache import MTP_UNDO_WIDTH

    max_draft_len = MTP_UNDO_WIDTH - 1
    if not 1 <= draft_len <= max_draft_len:
        raise ValueError(
            f"{draft_gguf_path}: expected block_size (dflash.block_size or "
            f"dspark.block_size) in 1..{max_draft_len} (verify depth "
            f"2..{MTP_UNDO_WIDTH}), got {draft_len}; pass a DeepSeek-V4.1 "
            f"DSpark drafter with block_size in 1..{max_draft_len} or run "
            "with --no-mtp"
        )
    layer_ids = tuple(
        int(i) for i in (_dspark_meta(meta, "target_layer_ids") or ())
    )
    noise_token_id = _dspark_meta(meta, "noise_token_id")
    if not layer_ids or noise_token_id is None:
        raise ValueError(
            f"{draft_gguf_path}: expected dspark.target_layer_ids and "
            "dspark.noise_token_id metadata (or dflash.target_layers and "
            "tokenizer.ggml.mask_token_id), found missing keys; re-run the "
            "converter, pass a DeepSeek-V4.1 DSpark drafter GGUF, or run "
            "with --no-mtp"
        )
    target_args = ModelArgs.from_dict(target_config_dict)
    n_target = int(target_args.num_hidden_layers)
    if (
        list(layer_ids) != sorted(set(layer_ids))
        or layer_ids[0] < 0
        or layer_ids[-1] >= n_target
    ):
        raise ValueError(
            f"{draft_gguf_path}: expected dspark.target_layer_ids (or "
            f"dflash.target_layers) strictly increasing in [0, {n_target}), "
            f"got {layer_ids}; check that the drafter matches this "
            "DeepSeek-V4.1 target or run with --no-mtp"
        )

    n_exp = read_int(meta, "dflash.expert_count") or target_args.n_routed_experts
    n_used = (
        read_int(meta, "dflash.expert_used_count")
        or target_args.num_experts_per_tok
    )
    moe_inter = (
        read_int(meta, "dflash.expert_feed_forward_length")
        or read_int(meta, "dflash.feed_forward_length")
        or target_args.moe_intermediate_size
    )
    n_shared = read_int(meta, "dflash.expert_shared_count")
    if n_shared is None:
        n_shared = target_args.n_shared_experts
    scale = meta.get("dflash.expert_weights_scale")
    norm_topk = meta.get("dflash.expert_weights_norm")
    clamp = meta.get("dflash.swiglu_clamp_exp")
    if isinstance(clamp, (list, tuple)):
        clamp = float(clamp[0]) if clamp else None
    elif clamp is not None and hasattr(clamp, "reshape"):
        vals = list(clamp.reshape(-1))
        clamp = float(vals[0]) if vals else None
    stage_args = _replace(
        target_args,
        num_hidden_layers=n_stages,
        n_routed_experts=int(n_exp),
        num_experts_per_tok=int(n_used),
        moe_intermediate_size=int(moe_inter),
        n_shared_experts=int(n_shared),
        routed_scaling_factor=(
            float(scale) if scale is not None else target_args.routed_scaling_factor
        ),
        norm_topk_prob=(
            bool(norm_topk) if norm_topk is not None else target_args.norm_topk_prob
        ),
        swiglu_limit=(
            float(clamp) if clamp is not None else target_args.swiglu_limit
        ),
        compress_ratios=[0] * n_stages,
        kv_source_layers=[],
        index_key_layers=[],
        index_source_layers=[],
        candidate_source_layer=-1,
        candidate_topk_blocks=0,
        candidate_block_size=0,
        engram_layer_ids=[],
        engram_table_rows=[],
        engram_primes=[],
        engram_offsets=[],
        engram_multipliers=[],
        engram_token_map=None,
        vision_router_bias=False,
    )

    sample_from_anchor = bool(meta.get("dflash.sample_from_anchor", True))
    has_conf = bool(
        meta.get("dflash.has_confidence_head", True)
        and any("confidence_head.proj" in k for k in arrays)
    )
    native_total, block_total = _drafter_block_depths(draft_len + 1)
    drafter = DeepseekV41DSparkDrafter(
        DeepseekV41DSparkConfig(
            text=stage_args,
            n_stages=n_stages,
            draft_len=draft_len,
            noise_token_id=int(noise_token_id),
            target_layer_ids=layer_ids,
            markov_rank=int(_dspark_meta(meta, "markov_rank", 256)),
            block_size=block_total,
            native_block_size=native_total,
            sample_from_anchor=sample_from_anchor,
            has_confidence_head=has_conf,
        )
    )
    log(
        f"[mtp] drafter: deepseek41 dspark stages={n_stages} "
        f"draft_len={draft_len} experts={n_exp} topk={n_used} "
        f"targets={layer_ids} block_total={block_total} "
        f"window={stage_args.sliding_window}"
    )

    d_weights, d_meta, d_stats = remap_deepseek4_dspark_arrays(
        arrays,
        kquant_meta,
        n_stages=n_stages,
        o_groups=stage_args.o_groups,
        o_lora_rank=stage_args.o_lora_rank,
    )
    log(f"[mtp] drafter remap: {d_stats}")

    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["deepseek_v41"]
        + ("confidence_proj.",),
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )

    class _StageView:
        layers = [s.block for s in drafter.stages]

    n_rf = install_gemv_row_fusion(_StageView())
    if n_rf:
        log(f"[mtp] drafter gemv row fusion on {n_rf} projection groups")

    drafter.bind(target)

    lm = getattr(target, "language_model", target)
    if not hasattr(lm, "_dspark_capture"):
        raise RuntimeError(
            "DSpark drafter needs a DeepseekV41SpecLM target (with the "
            f"_dspark_capture seam); got {type(lm).__name__}"
        )
    lm._dspark_capture = layer_ids

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    log("[mtp] deepseek41 dspark drafter bound; target capture layers wired")
    _patch_draft_head_quantized(drafter)
    _stamp_mtp_width_cap(
        drafter, "deepseek_v41", target=target, measured_cap=3, log=log
    )
    return drafter


def _check_mla_lengths(path: str, meta: dict, pre: str, args) -> None:
    """A DFly2 drafter attends over the target's cached keys, so its MLA
    shape is the target's: refuse a file whose lengths, where it records
    them, differ."""
    for key, want in (
            ("attention.kv_lora_rank", args.kv_lora_rank),
            ("attention.q_lora_rank", args.q_lora_rank),
            ("rope.dimension_count", args.qk_rope_head_dim),
            ("attention.key_length_mla",
             int(args.qk_nope_head_dim) + int(args.qk_rope_head_dim)),
            ("attention.value_length_mla", args.v_head_dim)):
        got = read_int(meta, pre + key)
        if got is not None and got != int(want):
            raise ValueError(f"{path}: {pre}{key} {got} != target {want}")


def _load_hy_v4_dfly2_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    zero_copy: bool = True,
    log=loadlog.verbose_print,
):
    """Build, load and bind the Hy4 DFly2 drafter (arch ``hy_v4_dfly2``):
    five dense MLA layers over the target's own cached keys at the layers
    the file names, an MTP fusion on the anchor slot and a hidden-state
    correction before the target's head. The rope rows go to the target's
    order (``remap_dfly2_arrays``)."""
    from gmlx.models.hy_v4.dfly2 import (
        HyV4DFly2Config,
        HyV4DFly2Drafter,
        check_weights,
        remap_dfly2_arrays,
    )
    from gmlx.models.hy_v4.model import ModelArgs

    if target_config_dict.get("model_type") not in ("hy_v4", "hy_v4_vl"):
        raise ValueError(
            f"{draft_gguf_path}: a hy_v4_dfly2 drafter drives a Hy4 target, "
            f"not {target_config_dict.get('model_type')!r}")
    active_before = _active_now()
    arrays, kquant_meta, d_arch, meta, shapes = load_gguf_wire_bytes(
        draft_gguf_path, zero_copy=zero_copy)
    if d_arch != "hy_v4_dfly2":
        raise ValueError(
            f"{draft_gguf_path}: expected a hy_v4_dfly2 drafter GGUF for a "
            f"Hy4 target, got arch {d_arch!r}")
    args = ModelArgs.from_dict(target_config_dict)
    pre = "hy_v4_dfly2."
    hidden = read_int(meta, pre + "embedding_length")
    if hidden != int(args.hidden_size):
        raise ValueError(
            f"{draft_gguf_path}: drafter width {hidden} != target "
            f"{args.hidden_size}")
    _check_mla_lengths(draft_gguf_path, meta, pre, args)
    kv_layers = tuple(int(i) for i in meta.get(pre + "target_kv_layers") or ())
    index_layers = tuple(
        int(i) for i in meta.get(pre + "target_index_layers") or kv_layers)
    n_layers = read_int(meta, pre + "block_count") or 0
    mask_id = read_int(meta, pre + "mask_token_id")
    if (not kv_layers or len(kv_layers) != n_layers or mask_id is None
            or len(index_layers) != n_layers):
        raise ValueError(
            f"{draft_gguf_path}: hy_v4_dfly2 metadata is incomplete "
            f"(target_kv_layers={kv_layers}, block_count={n_layers}, "
            f"mask_token_id={mask_id})")
    native_total, block_total = _drafter_block_depths(
        read_int(meta, pre + "block_size") or 7)
    mlp = "model.dfly_layers.0.mlp.gate_proj.weight"
    corr = "model.dfly_layers.hidden_correction.down_proj.weight"
    drafter = HyV4DFly2Drafter(HyV4DFly2Config(
        text=args,
        kv_layers=kv_layers,
        index_layers=index_layers,
        mask_token_id=int(mask_id),
        top_k=int(read_int(meta, pre + "target_index_top_k")
                  or args.index_topk),
        intermediate_size=int(shapes[mlp][-1]),
        correction_size=int(shapes[corr][0]),
        native_block_size=native_total,
        block_size=block_total,
        confidence_head=(
            "model.dfly_layers.confidence_head.proj.weight" in arrays),
    ))
    split_rope = not bool(args.rope_traditional)
    drafter.row_floor = _dflash2_row_floor("hy_v4")
    if drafter.config.confidence_head:
        drafter.conf_floor = _dfly2_conf_floor("hy_v4")
    if drafter.conf_floor:
        cut = f"; confidence floor {drafter.conf_floor:g}"
    elif drafter.row_floor:
        cut = f"; row floor {drafter.row_floor:g}"
    else:
        cut = ""
    log(f"[mtp] drafter: hy_v4 dfly2 layers={n_layers} reads={kv_layers} "
        f"block_total={block_total} "
        f"rope={'neox' if split_rope else 'interleaved'}" + cut)
    sources: dict = {}
    d_weights, d_meta = remap_dfly2_arrays(
        arrays, kquant_meta, args=args, n_layers=n_layers,
        split_rope=split_rope, sources=sources)
    check_weights(drafter, d_weights, d_meta, path=draft_gguf_path,
                  shapes=shapes, sources=sources)
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=("self_attn.sinks", "confidence."),
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    drafter.bind(target)

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    _patch_draft_head_quantized(drafter, default=_DFLY2_DRAFT_HEAD)
    _stamp_mtp_width_cap(drafter, "hy_v4", target=target, hard_limit=1,
                         log=log)
    return drafter


def _load_hy_v4_flash_dfly2_drafter(
    draft_gguf_path: str,
    target,
    target_config_dict: dict,
    *,
    arrays: dict,
    kquant_meta: dict,
    meta: dict,
    shapes: dict | None = None,
    active_before: float | None = None,
    log=loadlog.verbose_print,
):
    """Build, load and bind the Hy4-flash DFly2 drafter (``dflash`` with
    ``dflash.kind`` dfly2): MoE MLA layers over the target's own cached
    keys at the layers the file names, an MTP fusion on the anchor slot
    and a hidden correction with an attentive read before the target's
    head. The block trains causal (AngelSpec's Hy4 DFly2 recipes), which
    the file's ``dflash.attention.causal`` does not record."""
    from gmlx.models.hy_v4.dfly2 import check_weights
    from gmlx.models.hy_v4_flash.dfly2 import (
        FP32_KEEP,
        HyV4FlashDFly2Config,
        HyV4FlashDFly2Drafter,
        file_names,
        remap_flash_dfly2_arrays,
    )
    from gmlx.models.hy_v4_flash.model import ModelArgs

    family = target_config_dict.get("model_type")
    if (not isinstance(family, str)
            or family not in _arch_table.DFLASH_CONTAINER_TARGETS["dfly2"]):
        raise ValueError(
            f"{draft_gguf_path}: a dfly2 drafter drives a Hy4-flash target, "
            f"not {family!r}")
    kind = meta.get("dflash.kind")
    if kind not in (None, "dfly2"):
        raise ValueError(f"{draft_gguf_path}: dflash.kind {kind!r} is not "
                         "dfly2")
    args = ModelArgs.from_dict(target_config_dict)
    if not args.rope_traditional:
        raise ValueError(
            f"{draft_gguf_path}: the target rotates NeoX halves; the dfly2 "
            "drafter's rope rows are interleaved")
    pre = "dflash."
    hidden = read_int(meta, pre + "embedding_length")
    if hidden != int(args.hidden_size):
        raise ValueError(
            f"{draft_gguf_path}: drafter width {hidden} != target "
            f"{args.hidden_size}")
    _check_mla_lengths(draft_gguf_path, meta, pre, args)
    kv_layers = tuple(int(i) for i in meta.get(pre + "target_kv_layers") or ())
    index_layers = tuple(
        int(i) for i in meta.get(pre + "target_index_layers") or kv_layers)
    n_layers = read_int(meta, pre + "block_count") or 0
    mask_id = read_int(meta, "tokenizer.ggml.mask_token_id")
    if (not kv_layers or len(kv_layers) != n_layers or mask_id is None
            or len(index_layers) != n_layers):
        raise ValueError(
            f"{draft_gguf_path}: dfly2 metadata is incomplete "
            f"(target_kv_layers={kv_layers}, block_count={n_layers}, "
            f"mask_token_id={mask_id})")
    if meta.get(pre + "sample_from_anchor"):
        raise ValueError(f"{draft_gguf_path}: a dfly2 drafter that samples "
                         "from the anchor is not supported")
    native_total, block_total = _drafter_block_depths(
        read_int(meta, pre + "block_size") or 6)
    heads = read_int(meta, pre + "attention.head_count") or 32
    # GGUF order: the SwiGLU's gate is [2 * hidden, intermediate].
    corr = shapes.get("corr.ffn_gate.weight") if shapes else None
    config = HyV4FlashDFly2Config(
        text=args,
        kv_layers=kv_layers,
        index_layers=index_layers,
        mask_token_id=int(mask_id),
        num_heads=int(heads),
        top_k=int(read_int(meta, pre + "attention.indexer.top_k")
                  or args.index_topk),
        n_routed_experts=int(read_int(meta, pre + "expert_count") or 128),
        num_experts_per_tok=int(read_int(meta, pre + "expert_used_count")
                                or 3),
        moe_intermediate_size=int(
            read_int(meta, pre + "expert_feed_forward_length") or 1536),
        moe_latent_size=int(read_int(meta, pre + "expert_latent_length")
                            or 0),
        n_shared_experts=int(read_int(meta, pre + "expert_shared_count")
                             or 1),
        routed_scaling_factor=float(
            meta.get(pre + "expert_weights_scale") or 1.0),
        swiglu_limit=float((meta.get(pre + "swiglu_clamp_exp") or [0.0])[0]),
        correction_size=int(corr[-1]) if corr else int(args.hidden_size),
        native_block_size=native_total,
        block_size=block_total,
        confidence_head=bool(meta.get(pre + "has_confidence_head")),
    )
    if config.confidence_head:
        raise ValueError(f"{draft_gguf_path}: a dfly2 confidence head is not "
                         "supported on Hy4-flash")
    drafter = HyV4FlashDFly2Drafter(config)
    drafter.row_floor = _dflash2_row_floor(family)
    log(f"[mtp] drafter: hy_v4_flash dfly2 layers={n_layers} reads={kv_layers} "
        f"experts={config.n_routed_experts}x{config.num_experts_per_tok} "
        f"block_total={block_total}"
        + (f"; row floor {drafter.row_floor:g}" if drafter.row_floor else ""))
    sources: dict = {}
    d_weights, d_meta = remap_flash_dfly2_arrays(
        arrays, kquant_meta, args=args, n_layers=n_layers,
        num_heads=config.num_heads, sources=sources)
    check_weights(drafter, d_weights, d_meta, path=draft_gguf_path,
                  shapes=shapes, sources=sources,
                  file_names=file_names(n_layers))
    _install_and_load(
        drafter,
        d_weights,
        d_meta,
        log=log,
        sanitize=False,
        fp32_keep=FP32_KEEP,
        source_key=weights_source_key(draft_gguf_path),
        active_before=active_before,
    )
    drafter.bind(target)
    from gmlx.models.hy_v4_flash.row_kernels import warm_router_rows

    warm_router_rows(drafter, activation_dtype(family))

    from .drafter_protocol import validate_drafter

    validate_drafter(drafter)
    _patch_draft_head_quantized(drafter, default=_DFLY2_DRAFT_HEAD)
    _stamp_mtp_width_cap(drafter, family, target=target, hard_limit=1,
                         log=log)
    return drafter


# Companion-container hints for the required-and-missing error, one per
# family in arch_table.MTP_COMPANION_AUTO_MODEL_TYPES. deepseek_v4 never
# carries an in-GGUF nextn block even though its metadata advertises
# mtp_num_hidden_layers; qwen4_exp's head lives in the HF safetensors only;
# muse_glimmer's drafter is always a DFlash companion.
_COMPANION_REQUIRED_HINTS = {
    "deepseek_v4": "arch deepseek4-dspark or deepseek4_mtp_support",
    "deepseek_v41": "arch dflash (DSpark)",
    "qwen4_exp": "arch qwen4exp-mtp, or a llama.cpp mtp-*.gguf sidecar",
    "muse_glimmer": "arch dflash",
    "hy_v4": "arch hy_v4_dfly2",
}


def _resolve_companion_drafter(model_type: str | None, gguf_path: str, *, log,
                               native_head: bool = False):
    """Autodetect the companion drafter GGUF for a companion-only family.

    For model_types in ``arch_table.MTP_COMPANION_AUTO_MODEL_TYPES`` a
    target whose file carries its own head (``native_head``, read off the
    tensors; Qwen4 files do) drafts with it, as native-head families do.
    Otherwise a missing companion raises the family error rather than a
    misleading no-native-head message.
    In every other family, a target with no native head takes its NextN
    sidecar or the drafter of a marked sibling repo; else None (drafts come
    from the in-GGUF head, or ``--draft-gguf``). Shared by the text and VLM
    loaders."""
    import gmlx.load.arch_table as arch_table
    from gmlx.load.discovery import companion_drafter

    if native_head and model_type in arch_table.IN_FILE_HEAD_MODEL_TYPES:
        return None
    path = companion_drafter(model_type, gguf_path)
    if model_type not in arch_table.MTP_COMPANION_AUTO_MODEL_TYPES:
        if path is not None:
            loadlog.fact("mtp_companion", os.path.basename(path))
            log(f"[mtp] companion drafter autodetected: {path}")
        return path
    if path is None:
        raise ValueError(
            f"{model_type} MTP needs its companion drafter GGUF "
            f"({_COMPANION_REQUIRED_HINTS[model_type]}); none found beside "
            f"{gguf_path} or in an MTP folder. Pass --draft-gguf <path> "
            "(config: draft_gguf), or --no-mtp (config: speculative: false) "
            "to load it without speculative decoding."
        )
    loadlog.fact("mtp_companion", os.path.basename(path))
    log(f"[mtp] companion drafter autodetected: {path}")
    return path


def _load_family(gguf_path: str, arch: str | None) -> str | None:
    """The model type a load of ``gguf_path`` builds, judged before it
    reads the tensors: from ``arch`` when the caller sets one (``--arch``
    overrides the header), else from the header's arch."""
    if arch:
        from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE

        return GGUF_ARCH_TO_MODEL_TYPE.get(arch)
    from gmlx.load.discovery import header_model_type

    return header_model_type(gguf_path)


def _named_drafter_note(model_type: str | None, head_layers: int,
                        draft_gguf_path: str,
                        target: str | None = None) -> str | None:
    """The line a load that drafts with ``draft_gguf_path`` prints when its
    target declares a head it could draft with instead (``--native-mtp``),
    or None. A companion-only family never drafts with the head its header
    declares, so it gets none, unless the ``target`` file carries a head
    its load drafts with (``discovery.companion_only``)."""
    if head_layers < 1:
        return None
    if model_type in _arch_table.MTP_COMPANION_AUTO_MODEL_TYPES:
        from gmlx.load.discovery import companion_only

        if target is None or companion_only(model_type, target):
            return None
    return (f"[mtp] native MTP head present; using external drafter "
            f"{os.path.basename(draft_gguf_path)} (pass --native-mtp to use "
            f"the head)")


@expert_store.drafter_load()
def _load_assistant_drafter(draft_gguf_path: str, model, text_config_dict: dict,
                            *, zero_copy: bool, log, target_gguf_path=None):
    """Kind-dispatched companion (``--draft-gguf``) loader, shared by the
    text and VLM paths so every drafter shape routes identically on both."""
    kind = _assistant_kind(text_config_dict.get("model_type"), draft_gguf_path)
    if kind == "deepseek4":
        return _load_deepseek4_mtp_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy, log=log,
            target_gguf_path=target_gguf_path,
        )
    if kind == "deepseek41":
        return _load_deepseek41_dspark_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy, log=log,
            target_gguf_path=target_gguf_path,
        )
    if kind == "qwen4exp":
        return _load_qwen4exp_mtp_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy, log=log
        )
    if kind == "nemotron":
        return _load_nemotron_mtp_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy, log=log
        )
    if kind == "nemochonk":
        return _load_nemochonk_mtp_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy, log=log,
            target_gguf_path=target_gguf_path,
        )
    if kind == "dflash":
        return _load_dflash_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy, log=log
        )
    if kind == "hy_v4_dfly2":
        return _load_hy_v4_dfly2_drafter(
            draft_gguf_path, model, text_config_dict, zero_copy=zero_copy,
            log=log,
        )
    return _load_gemma4_assistant_drafter(
        draft_gguf_path, model, zero_copy=zero_copy, log=log,
        target_config=text_config_dict,
    )


@loadlog.seeds
@rope_mod.scoped
@clear_joined_after
def load_mtp_model(
    gguf_path: str,
    *,
    arch: str | None = None,
    draft_gguf_path: str | None = None,
    chat_template: str | None = None,
    zero_copy: bool = True,
    verbose: bool = False,
    wire: bool = True,
    rope_override: rope_mod.RopeOverride | None = None,
    before_wire: Callable[[nn.Module, dict], None] | None = None,
):
    """Load an MTP target+drafter pair: the text target on mlx-vlm classes plus
    a drafter. Two drafter-acquisition shapes:

    - **Native-head** (``draft_gguf_path=None``): qwen3.5/3.6, drafter extracted
      from the target GGUF's own MTP block (``nextn.*``).
    - **Assistant** (``draft_gguf_path`` given): gemma4, drafter is a separate
      companion GGUF (``Gemma4AssistantDraftModel``), structurally like mmproj.

    Returns ``(model, drafter, config, tokenizer)`` where ``model`` is an
    ``MTPTextTarget`` exposing the mlx-vlm ``LanguageModel`` as ``.language_model``.
    Drives mlx-vlm's MTP engine (``run_speculative_rounds`` /
    ``run_speculative_server_rounds``). The plain-text ``load_model`` path is
    untouched; this is a separate entry so the proven text load stays
    byte-identical.

    ``wire=False`` skips the sticky wired limit for callers that will install
    expert streaming: ``mx.set_wired_limit`` actively wires the resident
    buffer set, and on an over-RAM zero-copy target that wires the whole
    model's mmap views - a fast march straight through the free-page floor.
    The streaming installers manage their own (arena) wiring.

    ``before_wire(language_model, config)`` runs once the weights are in,
    before the table install and the wire. An adapter installs there, so
    it sees the plain SwitchGLU owners.
    """

    _log = loadlog.verbose_print

    loadlog.stage("reading gguf metadata")
    pf = preflight(gguf_path, arch=arch)
    pf.refuse_decision()
    arch = pf.arch
    widen_eval_tape(arch)
    loadlog.fact("arch", arch)
    loadlog.fact_file_size(pf.shards)
    _log(f"[arch] {arch}")

    # A companion-only family drafts only with its companion: resolve it
    # before the tensors are read, so a missing one refuses first. The arch
    # (the header's, or --arch) names the family the synthesized config does.
    if draft_gguf_path is None:
        from gmlx.load.discovery import companion_only

        family = _load_family(gguf_path, arch)
        if companion_only(family, gguf_path):
            draft_gguf_path = _resolve_companion_drafter(
                family, gguf_path, log=_log)

    maybe_populate_for_load(pf.shards, log=_log)

    loadlog.stage("reading tensors")
    active_before = _active_now()
    arrays, kquant_meta, _arch_meta, meta, tensor_shapes = load_gguf_wire_bytes(
        gguf_path, zero_copy=zero_copy, shards=pf.shards
    )
    arrays, kquant_meta, _n = coalesce_split_experts(arrays, kquant_meta)
    _log(f"[gguf] {len(arrays)} arrays, {len(kquant_meta)} kquant")

    from gmlx.load.config_synth import synthesize_config

    config_dict = synthesize_config(meta, tensor_shapes)
    assistant = draft_gguf_path is not None
    if not assistant:
        draft_gguf_path = _resolve_companion_drafter(
            config_dict.get("model_type"), gguf_path, log=_log,
            native_head=(int(config_dict.get("mtp_num_hidden_layers", 0)) >= 1
                         and any(".nextn." in n for n in arrays)))
        assistant = draft_gguf_path is not None
    if not assistant and int(config_dict.get("mtp_num_hidden_layers", 0)) < 1:
        raise ValueError(
            f"{gguf_path}: no native MTP head "
            f"({arch}.nextn_predict_layers absent / 0) - pass draft_gguf_path "
            f"for assistant-shape MTP (gemma4), or use a native-head GGUF"
        )
    if not assistant:
        require_native_head_tensors(arrays, config_dict)

    n_head = read_int(meta, f"{arch}.attention.head_count")
    n_head_kv = first_nonzero_int(meta, f"{arch}.attention.head_count_kv")

    # 1. target text weights -> mlx-vlm LanguageModel (sanitize=False, seam 2).
    loadlog.stage("remapping tensors")
    owned_names: set[str] = set()
    hf_weights, hf_kquant_meta, stats = remap_arrays(
        arrays,
        kquant_meta,
        arch,
        n_head=n_head,
        n_head_kv=n_head_kv,
        owned_names=owned_names,
    )
    from gmlx.load.wire import strip_nextn_trunk_overflow

    n_nextn_dropped = strip_nextn_trunk_overflow(hf_weights, hf_kquant_meta, meta, arch)
    if n_nextn_dropped:
        _log(f"[gguf] dropped {n_nextn_dropped} NextN/MTP-block trunk entries")
    from collections import Counter

    loadlog.fact("codecs", Counter(hf_kquant_meta.values()))
    if loadlog.is_verbose():
        print_inventory(arch, kquant_meta, hf_kquant_meta, stats)

    loadlog.stage("building model")
    model, config = build_model(config_dict, mtp=True)
    loadlog.fact("model_type", config.get("model_type"))
    rope_swap.apply(model, config)

    # deepseek_v4 needs sanitize=True (the vendored Model.sanitize does the
    # wo_a 2D->3D MultiLinear reshape, same as the plain-text load path) and
    # the fp32 pins (HC tables / sinks / router -- see _FP32_KEEP_BY_MODEL_TYPE).
    # hy_v3's sanitize strips the in-GGUF MTP block (model.layers.80.*) from
    # the trunk weights, same as its plain-text load path. inkling2's splits
    # the looped layout's packed message queries. mlx-vlm targets
    # keep sanitize=False (seam 2: GGUF norms already raw).
    _mt = config_dict.get("model_type") or ""
    from gmlx.load.hadamard import hadamard_targets_for
    from gmlx.stream.table_pread import load_table_sources

    with _touch_left_to_install(gguf_path, wire):
        _install_and_load(
            model.language_model,
            hf_weights,
            hf_kquant_meta,
            log=_log,
            sanitize=(_mt in ("deepseek_v4", "deepseek_v4_vl", "deepseek_v41",
                              "deepseek_v41_vl", "hy_v3", "glm5_next",
                              "hy_v4_flash", "inkling2")),
            no_alias=owned_names,
            fp32_keep=_FP32_KEEP_BY_MODEL_TYPE.get(_mt, ()),
            fp32_cast=_FP32_CAST_BY_MODEL_TYPE.get(_mt, ()),
            source_key=weights_source_key(*pf.shards),
            active_before=active_before,
            # The tables the wire load skipped: past the buffer ceiling,
            # read from the file to bring the load under the budget, or
            # held as their bytes.
            deferred_tables=load_table_sources(pf.shards, arch),
            hadamard=hadamard_targets_for(meta, arch, tensor_shapes),
        )
    from gmlx.load import expert_store

    # The stacks a full expert store replaced: this dict still names them.
    expert_store.drop_mapped(arrays, last=True)

    # 2b. post-install arming: the tiled-V check + the fused gated-delta verify kernel
    #     (the MTP round's roofline; measured ~7% at M=5, ~15% at M=8 on the
    #     27B hybrid, token-lossless) + dense-head verify / prepare_runtime,
    #     per arch. Shared with load_vlm_mtp_model; all pieces are
    #     forward-time rebinds, so running after _install_and_load is safe.
    #     GMLX_FUSED_GDN=0 kills the fused verify.
    _arm_spec_target(model, config_dict, log=_log)

    # 3. drafter - native-head (extracted from this GGUF's MTP block) or
    #    assistant (a separate companion GGUF). Seam 4.
    loadlog.stage("loading drafter")
    loadlog.fact("drafter", "assistant" if assistant else "native-head")
    if draft_gguf_path is not None:
        note = _named_drafter_note(
            _mt, int(config_dict.get("mtp_num_hidden_layers", 0)),
            draft_gguf_path, gguf_path)
        if note:
            _log(note)
        drafter = _load_assistant_drafter(
            draft_gguf_path, model, config_dict, zero_copy=zero_copy, log=_log,
            target_gguf_path=gguf_path,
        )
    else:
        drafter = _load_mtp_drafter(
            arrays,
            kquant_meta,
            arch,
            config_dict,
            model,
            n_head=n_head,
            n_head_kv=n_head_kv,
            source_key=weights_source_key(*pf.shards),
            log=_log,
        )
    # Companion GGUF path (explicit or autodetected) vs the in-file head;
    # serve's drafter-source log line reads this stamp.
    _stamp_draft_source(drafter, draft_gguf_path if assistant else None)

    # 4. tokenizer (synthesized; multi-EOS wrapped) - same as the text path.
    loadlog.stage("building tokenizer")
    from gmlx._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

    from gmlx.load.tokenizer import (
        bundled_chat_template_for_arch,
        load_tokenizer_from_gguf,
    )

    template_override = (_resolve_chat_template(chat_template)
                         or bundled_chat_template_for_arch(arch))
    raw_tokenizer = load_tokenizer_from_gguf(
        meta, arch, chat_template_override=template_override
    )
    eos_ids = getattr(raw_tokenizer, "_gguf_eos_token_ids", None)
    tokenizer = TokenizerWrapper(raw_tokenizer, eos_token_ids=eos_ids)

    materialize_module_arrays(model, drafter)
    # The text target's kernel warms, as load_model's (load_vlm_mtp_model
    # gets them from load_vlm_model).
    warm_family_kernels(model, _mt, activation_dtype(_mt), _log)
    if before_wire is not None:
        loadlog.stage("applying adapter")
        before_wire(model.language_model, config)
    if wire:
        _wire_target(model, gguf_path)
    wait_for_populate(pf.shards, log=_log)
    collect_after_load()
    from gmlx.gen.prefill_decay import note_drafter_held, note_resident_model

    note_resident_model(model)
    note_resident_model(drafter)
    note_drafter_held(model, drafter)
    return model, drafter, config, tokenizer


def _arm_spec_target(model, text_config_dict: dict, *, log) -> None:
    """Post-install arming for an MTP target, shared by the text and VLM
    loaders (the VLM loader calls it once, covering both drafter shapes).

    All pieces are forward-time rebinds or per-module flag sets, safe after
    weight install and safe to re-run:

    - tiled-V for asymmetric gated-delta K/V heads: every layer read
      kv_head_layout from its config at construction; a tree that would
      pair its heads in the grouped order is refused here.
    - qwen3.5/3.6 verify levers: owned trees, which every loader builds,
      arm their in-tree fused routes (prepare_gdn). Dense-head verify
      applies to a base-built tree too.
    - qwen4_exp: prepare_runtime (idempotent; load_vlm_model may have run
      it already on the VLM path).
    - inkling2: the same-input projection fusion.
    - gemma4 family: nothing to arm. Dense-head verify is categorically
      inapplicable (head tied to the quantized embedding, no lm_head; the
      q6_k head already runs kq's fast verify path) and the qwen verify
      levers live in qwen3_5 modules gemma4 never routes through.
    """
    mt = text_config_dict.get("model_type")
    require_tiled_gdn(model, text_config_dict)
    if mt in ("qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5", "qwen3_5_text",
              "sensenova_loop"):
        if is_owned_language_model(model):
            prepare_gdn(model)
        _patch_dense_head_verify(model)
    elif mt == "qwen4_exp":
        from gmlx.models.qwen4_exp.model import prepare_runtime

        try:
            counts = prepare_runtime(getattr(model, "language_model", model))
        finally:
            clear_joined_rows()
        log(f"[patch] qwen4_exp: fused GDN decode on {counts['gdn_fused']} "
            f"layers, verify on {counts['gdn_fused_verify']}, b/a cat on "
            f"{counts['gdn_ba_cat']}")
    elif mt in ("inkling2", "deepseek_v4", "deepseek_v41", "nemochonk"):
        # The text MTP load skips install_view_rebinds; idempotent after
        # the VLM load ran it.
        from gmlx.load.loader import install_row_fusion

        n = install_row_fusion(model, mt)
        if n:
            log(f"[install] gemv row fusion on {n} projection groups")


@loadlog.seeds
@rope_mod.scoped
@clear_joined_after
def load_vlm_mtp_model(
    gguf_path: str,
    mmproj_path: str,
    *,
    arch: str | None = None,
    draft_gguf_path: str | None = None,
    chat_template: str | None = None,
    hf_source: str | None = None,
    zero_copy: bool = True,
    verbose: bool = False,
    rope_override: rope_mod.RopeOverride | None = None,
    wire: bool = True,
):
    """Load a VLM target + MTP drafter for TEXT-ONLY speculative decoding.

    Same MTP engine as ``load_mtp_model``, but the target is a full mlx-vlm VLM
    (K-quant LLM GGUF + float mmproj) loaded with ``spec_target=True``, so its
    ``.language_model`` is the same hook-bearing class the text MTP path
    builds (owned qwen3.5 classes via ``_vlm_spec_language_model``; the
    owned gemma4 containers and the vendored archs build theirs natively). Text-only requests run
    through the MTP rounds (which only touch ``.language_model`` + caches);
    image requests stay on the plain VLM path. Returns
    ``(model, drafter, config, tokenizer, processor)``.

    Drafter shapes, same dispatch as ``load_mtp_model``
    (``_load_assistant_drafter`` / ``_resolve_companion_drafter``): an
    explicit or autodetected companion GGUF (gemma4 assistant, DFlash/DFlash2,
    qwen4exp-mtp, dspark), or a native head (nextn block re-read from the LLM
    GGUF; ``load_vlm_model`` discards the raw arrays). Post-install arming is
    the shared ``_arm_spec_target``.
    """

    _log = loadlog.verbose_print

    from gmlx._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

    from gmlx.load.vlm import load_vlm_model

    # 0. A companion-only family drafts only with its companion: resolve it
    #    before any build, so a missing one refuses first. The arch (--arch,
    #    else the header's) names the family its text config does.
    if not draft_gguf_path:
        from gmlx.load.discovery import companion_only

        family = _load_family(gguf_path, arch)
        if companion_only(family, gguf_path):
            draft_gguf_path = _resolve_companion_drafter(
                family, gguf_path, log=_log)

    # 1. target VLM - .language_model is the hook-bearing text class.
    # return_tokenizer=True returns the raw tokenizer as a 4th element.
    with _touch_left_to_install(gguf_path, wire):
        model, config, processor, raw_tokenizer = cast(
            "tuple[Any, dict, Any, Any]",
            load_vlm_model(
                gguf_path,
                mmproj_path,
                arch=arch,
                hf_source=hf_source,
                zero_copy=zero_copy,
                verbose=verbose,
                return_tokenizer=True,
                spec_target=True,
            ),
        )
    text_config = config.get("text_config") or {}
    text_model_type = text_config.get("model_type") or config.get("model_type")

    # Template override, same contract as load_mtp_model. The processor
    # snapshotted the tokenizer's template at construction, so set both.
    template_override = _resolve_chat_template(chat_template)
    if template_override is not None:
        raw_tokenizer.chat_template = template_override
        if hasattr(processor, "chat_template"):
            processor.chat_template = template_override

    # 2. the MTP engine drives model.language_model; fail loud if a mlx-vlm bump
    #    drops a hook rather than corrupting decode. Same per-arch hook row as
    #    _build_mtp_target, probed on the instance.
    lm = getattr(model, "language_model", model)
    hooks = _MTP_TARGET_HOOKS_BY_TYPE.get(
        _spec_hook_key(config.get("model_type", "")), _MTP_TARGET_HOOKS)
    missing = [h for h in hooks if not hasattr(lm, h)]
    if missing:
        raise RuntimeError(
            f"VLM language_model {type(lm).__name__} lacks MTP hooks {missing}; "
            "this VLM arch can't run text-only MTP"
        )

    # 2b. post-install arming, both drafter shapes (shared with load_mtp_model).
    _arm_spec_target(model, text_config, log=_log)

    # 3. drafter - companion GGUF (explicit --draft-gguf, or autodetected for
    #    companion-only families) or native head (nextn inside the LLM GGUF).
    loadlog.stage("loading drafter")
    if not draft_gguf_path:
        from gmlx.load.discovery import carries_nextn_block

        draft_gguf_path = _resolve_companion_drafter(
            text_model_type, gguf_path, log=_log,
            native_head=(int(text_config.get("mtp_num_hidden_layers", 0)) >= 1
                         and carries_nextn_block(gguf_path)))
    loadlog.fact("drafter", "assistant" if draft_gguf_path else "native-head")
    if draft_gguf_path:
        note = _named_drafter_note(
            text_model_type, int(text_config.get("mtp_num_hidden_layers", 0)),
            draft_gguf_path, gguf_path)
        if note:
            _log(note)
        tc = dict(text_config)
        tc.setdefault("model_type", text_model_type)
        drafter = _load_assistant_drafter(
            draft_gguf_path, model, tc, zero_copy=zero_copy, log=_log,
            target_gguf_path=gguf_path,
        )
    else:
        # Native head: load_vlm_model already loaded the target but discards
        # the raw GGUF arrays the drafter's nextn block needs. Re-read the
        # LLM wire bytes (mmap, cheap) for the block.
        from gmlx.load.config_synth import synthesize_config

        pf = preflight(gguf_path, arch=arch)
        pf.refuse_decision()
        arch_r = pf.arch
        arrays, kquant_meta, _arch_meta, meta, tensor_shapes = load_gguf_wire_bytes(
            gguf_path, zero_copy=zero_copy, shards=pf.shards
        )
        arrays, kquant_meta, _n = coalesce_split_experts(arrays, kquant_meta)
        config_dict = synthesize_config(meta, tensor_shapes)
        if int(config_dict.get("mtp_num_hidden_layers", 0)) < 1:
            raise ValueError(
                f"{gguf_path}: no native MTP head (nextn) and no --draft-gguf - "
                "this VLM can't run text-only MTP (pass --draft-gguf for a "
                "companion drafter, or use a native-head LLM GGUF)"
            )
        require_native_head_tensors(arrays, config_dict)
        n_head = read_int(meta, f"{arch_r}.attention.head_count")
        n_head_kv = first_nonzero_int(meta, f"{arch_r}.attention.head_count_kv")
        drafter = _load_mtp_drafter(
            arrays,
            kquant_meta,
            arch_r,
            config_dict,
            model,
            n_head=n_head,
            n_head_kv=n_head_kv,
            source_key=weights_source_key(*pf.shards),
            log=_log,
        )
    _stamp_draft_source(drafter, draft_gguf_path)

    # 5. wrap the raw GGUF tokenizer (multi-EOS) for generate_speculative.
    loadlog.stage("building tokenizer")
    eos_ids = getattr(raw_tokenizer, "_gguf_eos_token_ids", None)
    tokenizer = TokenizerWrapper(raw_tokenizer, eos_token_ids=eos_ids)

    materialize_module_arrays(model, drafter)
    # wire=False: as for load_mtp_model, a caller that installs streaming.
    if wire:
        _wire_target(model, gguf_path)
    from gmlx.gen.prefill_decay import note_drafter_held, note_resident_model

    note_resident_model(drafter)
    note_drafter_held(model, drafter)
    return model, drafter, config, tokenizer, processor


@contextlib.contextmanager
def _touch_left_to_install(gguf_path: str, wire: bool):
    """Across the target's weight load, when ``_wire_target`` will judge
    the resident set against live memory and wire it in chunks (an arch
    that gathers its tables, ``capacity.gathered_table_bytes``): latch
    that chunked wire (``table_stream.guard_resident_wire``), so the
    load's GPU warm touch leaves the weights alone. The touch wires them
    in one burst, and the install's check then counts them as wired
    memory the set cannot take, and streams the experts. Serve latches
    it before the load of a plain build
    (``residency_build._latch_guarded_wire``), and the CLI, the TUI chat
    and capture latch it in ``cli.preload_wire_check``; this covers a
    direct call. A latch already set is left as it is. It also fires on
    serve's MTP build streamed for memory, whose latch serve clears on
    purpose. There it only skips the trunk's warm touch, which is
    near-free: ``force_table_stream(True)`` already keeps the touch off
    the tables and the expert stacks, and the trunk wires lazily at its
    first forward."""
    from gmlx.serve.capacity import gathered_table_bytes
    from gmlx.stream.table_stream import (guard_resident_wire,
                                          resident_wire_guarded)

    latch = (wire and not resident_wire_guarded(gguf_path)
             and bool(gathered_table_bytes(gguf_path)))
    if latch:
        guard_resident_wire(gguf_path)
    try:
        yield
    finally:
        if latch:
            guard_resident_wire(gguf_path, False)


def _wire_target(model, gguf_path: str) -> None:
    """The sticky wire of an MTP target (``_wire_big_model``), after the
    install of tables that alone bring its trunk under the budget
    (``install_unflagged_tables``): they serve from the file, so the wire
    never takes them."""
    from gmlx.stream.expert_streaming import install_unflagged_tables

    install_unflagged_tables(getattr(model, "language_model", model),
                             gguf_path)
    _wire_big_model(model)


def _wire_big_model(model) -> None:
    """Sticky wired limit for MTP processes (mlx-lm's ``wired_limit`` policy,
    applied once at load): when the weight bytes crowd the recommended GPU
    working set, wire it so per-token decode doesn't re-page the weight
    buffers. mlx-lm's ``stream_generate`` self-wires around generation, but
    the MTP engines (mlx-vlm ``generate_step``, the owned speculative round)
    run outside that context -- unwired, an 87 GB target decodes at ~0.5
    tok/s vs ~20 wired."""
    try:
        # A model on the CPU device has nothing to wire.
        if not mx.metal.is_available() or cpu_default_device():
            return
        from gmlx.memory import ceiling as _ceiling
        from gmlx.memory import limits as _limits

        ws = _ceiling.working_set_bytes()
        if ws is None:
            return
        max_rec_size = int(ws)
        # Unconditional, like mlx-lm's wired_limit (its 0.9x threshold only
        # gates a warning): the limit is a cap, not an allocation.
        _limits.hold_wired_limit("mtp", max_rec_size, holder="mtp")
        loadlog.verbose_print(
            f"[wire] wired limit set to {max_rec_size / 2**30:.1f} GiB "
            "(sticky; MTP engines run outside mlx-lm's wired_limit context)"
        )
    except Exception as exc:  # pragma: no cover - platform-dependent
        loadlog.verbose_print(f"[wire] wired-limit skipped: {exc}")
