"""MTP target wrapper and capability resolver.

The hook tables the mlx-vlm MTP engine probes on a target's
``language_model``, the per-arch target classes
(``_mtp_target_classes`` / ``_vlm_spec_language_model``), and
``MTPTextTarget``, the wrapper that exposes an mlx-vlm text
``LanguageModel`` to the MTP engine and the drafter bind walk.
"""
from __future__ import annotations

from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn

from . import loadlog


_MTP_TARGET_HOOKS = (
    "rollback_speculative_cache",
    "speculative_logits_from_hidden",
    "speculative_argmax_from_hidden",
    "speculative_verify_logits",
    "speculative_verify_hidden",
)
_MTP_TARGET_HOOKS_BY_TYPE = {
    "gemma4_text": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_draft_hidden",
    ),
    # DeepseekV4SpecLM (vendored mlx-lm class, not mlx-vlm): no
    # speculative_verify_logits -- verify goes through verify_hidden and the
    # walk computes logits/argmax from the raw 4D hidden.
    "deepseek_v4": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    "deepseek_v41": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # HyV3SpecLM (vendored mlx-lm class): same lean set as deepseek_v4.
    "hy_v3": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # MuseGlimmerSpecLM (vendored mlx-lm class): same lean set as deepseek_v4.
    "muse_glimmer": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # Qwen4ExpSpecLM (vendored mlx-lm class): same lean set as deepseek_v4.
    "qwen4_exp": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # Glm5NextSpecLM (vendored mlx-lm class): same lean set as deepseek_v4.
    "glm5_next": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # HyV4SpecLM (owned class): same lean set as deepseek_v4.
    "hy_v4": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # HyV4FlashSpecLM (owned class): same lean set as deepseek_v4.
    "hy_v4_flash": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # RicursiveSpecLM (owned class): same lean set as deepseek_v4.
    "ricursive": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # Inkling2SpecLM (owned class): same lean set as deepseek_v4.
    "inkling2": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # NemotronHSpecLM (stock mlx-lm class + hooks): same lean set.
    "nemotron_h": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
    # NemochonkSpecLM (owned class): same lean set.
    "nemochonk": (
        "rollback_speculative_cache",
        "speculative_logits_from_hidden",
        "speculative_argmax_from_hidden",
        "speculative_verify_hidden",
    ),
}


class MTPTextTarget(nn.Module):
    """Expose an mlx-vlm text ``LanguageModel`` as ``.language_model``.

    The MTP engine reaches the target through ``model.language_model`` (for the
    ``speculative_*`` hooks + ``hidden_states``), and the drafter's ``bind``
    walks ``.language_model.model.embed_tokens``. This is deliberately not the
    serving ``TextOnlyModel`` wrapper, whose ``.language_model`` is a logits-only
    adapter with none of those hooks.
    """

    def __init__(self, language_model, config: dict):
        super().__init__()
        self.language_model = language_model
        self.config = config

    def make_cache(self):
        return self.language_model.make_cache()

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        """Text-only embedding lookup the MTP engine calls on the top-level
        model (``mlx_vlm.generate.ar.generate_step``). Mirrors the qwen3.5 VLM
        ``Model``'s text-only branch - a GGUF text target has no vision tower -
        returning an ``InputEmbeddingsFeatures`` whose ``inputs_embeds`` is the
        token embedding. Clears ``_position_ids`` so mrope falls back to the
        plain text positions."""
        from gmlx._vendor.mlx_vlm.models.base import InputEmbeddingsFeatures

        self.language_model._position_ids = None
        embeds = self.language_model.model.embed_tokens(input_ids)
        # gemma4 scales token embeddings by sqrt(hidden) in its input_ids path
        # (Gemma4Model.__call__), but the inputs_embeds path does not - so a
        # target fed embeds must get them pre-scaled. qwen has no such scale.
        if self.config.get("model_type") == "gemma4_text":
            embeds = embeds * self.language_model.model.embed_scale
        return InputEmbeddingsFeatures(inputs_embeds=embeds)

    def __call__(self, *args, **kwargs):
        out = self.language_model(*args, **kwargs)
        if isinstance(out, mx.array):
            # mlx-lm-style SpecLMs (deepseek_v4) return raw logits on the
            # plain path; mlx-vlm's AR engine expects ``outputs.logits``.
            from gmlx._vendor.mlx_vlm.models.base import LanguageModelOutput

            return LanguageModelOutput(logits=out)
        return out


def _mtp_target_classes(
    model_type: str,
) -> tuple[Any, Callable[[dict], nn.Module]]:
    """Capability-resolver row ``(arch, speculative) -> (LanguageModel, build)``.

    ``build(config_dict) -> language_model`` encapsulates the per-arch
    constructor signature: qwen3.5/3.6 take ``(TextConfig, ModelConfig)`` (the
    mrope ``get_rope_index`` reads ``vision_config`` even for text, so we pass a
    default one - the text forward never touches the tower); gemma4 takes a bare
    ``TextConfig``. The stock mlx-lm classes gmlx builds for the plain text
    capability ship none of the ``speculative_*`` hooks, which is why MTP
    escalates to mlx-vlm here. Extend with new rows (deepseek_v4, ...) as drafters
    land, together with ``_vlm_spec_language_model`` when the arch also has a
    VLM shape (mmproj) so the two paths stay in lockstep.
    """
    import importlib

    if model_type in ("qwen3_5", "qwen3_5_moe"):
        sub = model_type
        # The model-level control flow (masks, left-padding walk,
        # batched-padded prefill, capture) and the layers run from gmlx
        # subclasses of gmlx.models.qwen35.language. The configs are the
        # copy's.
        import gmlx.models.qwen35.owned as qwen35_owned

        cfg = importlib.import_module(f"gmlx._vendor.mlx_vlm.models.{sub}.config")
        language_model_cls = qwen35_owned.language_model_class(sub)

        def build(config: dict) -> nn.Module:
            text_config = cfg.TextConfig.from_dict(config)
            model_config = cfg.ModelConfig.from_dict(
                {
                    "model_type": sub,
                    "text_config": dict(config),
                    "vision_config": {},
                    "vocab_size": config.get("vocab_size"),
                }
            )
            return language_model_cls(text_config, model_config)

        return language_model_cls, build
    if model_type == "sensenova_loop":
        # The owned qwen3.5 language model over the loop's visit list.
        lang = importlib.import_module("gmlx.models.sensenova_loop.language")

        def build(config: dict) -> nn.Module:
            text_config = lang.TextConfig.from_dict(config)
            return lang.SenseNovaLoopLanguageModel(
                text_config, lang.model_config(text_config))

        return lang.SenseNovaLoopLanguageModel, build
    if model_type == "gemma4_text":
        # gmlx's own Gemma 4 language model, on the copied mlx-vlm config.
        lang = importlib.import_module("gmlx.models.gemma4.language")
        cfg = importlib.import_module("gmlx._vendor.mlx_vlm.models.gemma4.config")

        def build(config: dict) -> nn.Module:
            return lang.LanguageModel(cfg.TextConfig.from_dict(config))

        return lang.LanguageModel, build
    if model_type == "deepseek_v4":
        # Vendored mlx-lm-class target (no mlx-vlm counterpart): the SpecLM
        # subclass carries the speculative_* hooks + rotating-undo arming.
        import gmlx.models.deepseek_v4.mtp as deepseek_v4_mtp
        from gmlx.models.deepseek_v4.model import ModelArgs, ensure_registered

        ensure_registered()

        def build(config: dict) -> nn.Module:
            return deepseek_v4_mtp.DeepseekV4SpecLM(ModelArgs.from_dict(config))

        return deepseek_v4_mtp.DeepseekV4SpecLM, build
    if model_type == "deepseek_v41":
        import gmlx.models.deepseek_v41.mtp as deepseek_v41_mtp
        import gmlx.models.deepseek_v41.tools as deepseek_v41_tools
        from gmlx.models.deepseek_v41.model import ModelArgs, ensure_registered

        ensure_registered()
        deepseek_v41_tools.ensure_registered()

        def build(config: dict) -> nn.Module:
            return deepseek_v41_mtp.DeepseekV41SpecLM(ModelArgs.from_dict(config))

        return deepseek_v41_mtp.DeepseekV41SpecLM, build
    if model_type == "hy_v3":
        import gmlx.models.hy_v3.mtp as hy_v3_mtp
        import gmlx.models.hy_v3.tools as hy_v3_tools
        from gmlx.models.hy_v3.model import ModelArgs

        hy_v3_tools.ensure_registered()

        def build(config: dict) -> nn.Module:
            return hy_v3_mtp.HyV3SpecLM(ModelArgs.from_dict(config))

        return hy_v3_mtp.HyV3SpecLM, build
    if model_type == "qwen4_exp":
        import gmlx.models.qwen4_exp.mtp as qwen4_exp_mtp
        from gmlx.models.qwen4_exp.model import ModelArgs, ensure_registered

        ensure_registered()

        def build(config: dict) -> nn.Module:
            return qwen4_exp_mtp.Qwen4ExpSpecLM(ModelArgs.from_dict(config))

        return qwen4_exp_mtp.Qwen4ExpSpecLM, build
    if model_type == "muse_glimmer":
        import gmlx.models.muse_glimmer.mtp as muse_glimmer_mtp
        import gmlx.models.muse_glimmer.tools as muse_glimmer_tools
        from gmlx.models.muse_glimmer.model import ModelArgs

        muse_glimmer_tools.ensure_registered()

        def build(config: dict) -> nn.Module:
            return muse_glimmer_mtp.MuseGlimmerSpecLM(ModelArgs.from_dict(config))

        return muse_glimmer_mtp.MuseGlimmerSpecLM, build
    if model_type == "glm5_next":
        import gmlx.models.glm5_next.mtp as glm5_next_mtp
        from gmlx.models.glm5_next.model import ModelArgs, ensure_registered

        ensure_registered()

        def build(config: dict) -> nn.Module:
            return glm5_next_mtp.Glm5NextSpecLM(ModelArgs.from_dict(config))

        return glm5_next_mtp.Glm5NextSpecLM, build
    if model_type == "hy_v4":
        import gmlx.models.hy_v4.mtp as hy_v4_mtp
        from gmlx.models.hy_v4.model import ModelArgs, ensure_registered

        ensure_registered()

        def build(config: dict) -> nn.Module:
            return hy_v4_mtp.HyV4SpecLM(ModelArgs.from_dict(config))

        return hy_v4_mtp.HyV4SpecLM, build
    if model_type == "hy_v4_flash":
        import gmlx.models.hy_v4_flash.mtp as hy_v4_flash_mtp
        from gmlx.models.hy_v4_flash.model import ModelArgs, ensure_registered

        ensure_registered()

        def build(config: dict) -> nn.Module:
            return hy_v4_flash_mtp.HyV4FlashSpecLM(ModelArgs.from_dict(config))

        return hy_v4_flash_mtp.HyV4FlashSpecLM, build
    if model_type == "ricursive":
        import gmlx.models.ricursive.mtp as ricursive_mtp
        from gmlx.models.ricursive.model import ModelArgs

        def build(config: dict) -> nn.Module:
            return ricursive_mtp.RicursiveSpecLM(ModelArgs.from_dict(config))

        return ricursive_mtp.RicursiveSpecLM, build
    if model_type == "inkling2":
        import gmlx.models.inkling2.mtp as inkling2_mtp
        import gmlx.models.inkling2.tools as inkling2_tools
        from gmlx.models.inkling2.model import ModelArgs

        inkling2_tools.ensure_registered()

        def build(config: dict) -> nn.Module:
            return inkling2_mtp.Inkling2SpecLM(ModelArgs.from_dict(config))

        return inkling2_mtp.Inkling2SpecLM, build
    if model_type == "nemotron_h":
        import gmlx.models.nemotron_h.mtp as nemotron_h_mtp
        from gmlx.models.nemotron_h.model import ModelArgs

        def build(config: dict) -> nn.Module:
            return nemotron_h_mtp.NemotronHSpecLM(ModelArgs.from_dict(config))

        return nemotron_h_mtp.NemotronHSpecLM, build
    if model_type == "nemochonk":
        import gmlx.models.nemochonk.mtp as nemochonk_mtp
        from gmlx.models.nemochonk.model import ModelArgs, ensure_registered

        ensure_registered()

        def build(config: dict) -> nn.Module:
            return nemochonk_mtp.NemochonkSpecLM(ModelArgs.from_dict(config))

        return nemochonk_mtp.NemochonkSpecLM, build
    from .arch_table import MTP_WIRED_MODEL_TYPES

    raise NotImplementedError(
        f"MTP target class for model_type {model_type!r} not wired "
        f"(supported: {' / '.join(sorted(MTP_WIRED_MODEL_TYPES))})"
    )


# VLM model_types whose spec-capability row lives under a different text
# model_type in the tables above (hook sets + target classes).
_VLM_SPEC_MODEL_TYPE_ALIASES = {
    "gemma4": "gemma4_text",
    "gemma4_unified": "gemma4_text",
    # The Vision-Exp container's language model carries the deepseek_v4
    # text hooks (DeepseekV4SpecHooks).
    "deepseek_v4_vl": "deepseek_v4",
    "deepseek_v41_vl": "deepseek_v41",
    # The Bolt image container's language model is NemotronHSpecLM.
    "nemotron_h_omni": "nemotron_h",
    "nemotron_h_transcribe": "nemotron_h",
    # The vision container's language model carries HyV4FlashSpecHooks.
    "hy_v4_flash_vl": "hy_v4_flash",
    # The vision container's language model carries HyV4SpecHooks.
    "hy_v4_vl": "hy_v4",
    # The vision container's language model is Inkling2SpecLM.
    "inkling2_vl": "inkling2",
    # The vision container's language model carries NemochonkSpecHooks.
    "nemochonk_vl": "nemochonk",
}


def _spec_hook_key(model_type: str) -> str:
    """The `_MTP_TARGET_HOOKS_BY_TYPE` / target-class key for a VLM
    model_type."""
    return _VLM_SPEC_MODEL_TYPE_ALIASES.get(model_type, model_type)


def _vlm_spec_language_model(model_type: str):
    """Spec-capable ``language_model`` row for a VLM model_type, or None.

    ``build(model_config) -> language_model`` constructs from the VLM's REAL
    mlx-vlm ModelConfig (real vision_config, so mrope ``get_rope_index`` on
    image turns stays correct - unlike ``_mtp_target_classes``'s text build,
    which passes an empty one). None means the built ``.language_model``
    already carries the hooks (muse_glimmer / glm5_next / qwen4_exp wire
    their mixins in their own vlm_model, nemotron_h_omni holds
    NemotronHSpecLM, and the owned gemma4 containers
    hold the owned language model), or the arch has no spec support
    (the per-arch hook check downstream fails loud)."""
    if model_type in ("qwen3_5", "qwen3_5_moe", "sensenova_loop"):
        cls, _ = _mtp_target_classes(model_type)

        def build(model_config):
            return cls(model_config.text_config, model_config)

        return cls, build
    return None


def _build_mtp_target(config_dict: dict):
    """Build the MTP target as an mlx-vlm text ``LanguageModel`` (seam 1)."""
    config = dict(config_dict)
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    model_type = config.get("model_type", "")
    LanguageModel, build = _mtp_target_classes(model_type)
    hooks = _MTP_TARGET_HOOKS_BY_TYPE.get(model_type, _MTP_TARGET_HOOKS)
    missing = [h for h in hooks if not hasattr(LanguageModel, h)]
    if missing:
        raise RuntimeError(
            f"mlx-vlm {model_type} LanguageModel missing MTP hooks {missing} "
            f"- version drift; pin mlx-vlm or update the hook set"
        )
    language_model = build(config)
    wrapper = MTPTextTarget(language_model, config)
    loadlog.verbose_print(
        f"[build] {model_type} -> {type(language_model).__name__} (MTP target wrapper)"
    )
    return wrapper, config
