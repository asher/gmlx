# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""NemoChonk multimodal container pairing the Pixtral ViT + 2x2 patch merger with NemoChonk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_vlm.models.base import (
    BaseModelConfig,
    InputEmbeddingsFeatures,
    LanguageModelOutput,
)

from .model import Model as _TextModel
from .model import ModelArgs, NemochonkModel
from .model import ensure_registered as _text_ensure_registered
from .mtp import NemochonkSpecHooks, _SpecOutput
from .vision import VisionConfig, VisionModel

TextConfig = ModelArgs

MODEL_TYPE = "nemochonk_vl"
DEFAULT_IMAGE_TOKEN_ID = 10
DEFAULT_IMAGE_BREAK_TOKEN_ID = 12
DEFAULT_IMAGE_END_TOKEN_ID = 13

__all__ = [
    "LanguageModel",
    "MODEL_TYPE",
    "Model",
    "ModelConfig",
    "NemochonkMultiModalProjector",
    "NemochonkPatchMerger",
    "TextConfig",
    "VisionConfig",
    "ensure_registered",
]


def ensure_registered() -> None:
    _text_ensure_registered()


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    model_type: str = MODEL_TYPE
    spatial_merge_size: int = 2
    vision_feature_layer: int = -1
    multimodal_projector_bias: bool = False
    has_img_break_embed: bool = False
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID
    image_token_index: Optional[int] = None
    image_break_token_id: int = DEFAULT_IMAGE_BREAK_TOKEN_ID
    image_end_token_id: int = DEFAULT_IMAGE_END_TOKEN_ID
    vocab_size: int = 262144
    eos_token_id: Optional[List[int]] = None

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig.from_dict(self.vision_config)
        if self.image_token_index is None:
            self.image_token_index = int(self.image_token_id)


class NemochonkPatchMerger(nn.Module):
    """Vectorized 2x2 spatial patch merger matching PyTorch ``F.unfold`` / ``ggml_im2col``."""

    def __init__(self, vision_hidden_size: int, patch_size: int, spatial_merge_size: int):
        super().__init__()
        self.patch_size = int(patch_size)
        self.spatial_merge_size = int(spatial_merge_size)
        self.merging_layer = nn.Linear(
            vision_hidden_size * (self.spatial_merge_size**2),
            vision_hidden_size,
            bias=False,
        )

    def __call__(
        self, image_features: mx.array, image_sizes: Sequence
    ) -> mx.array:
        if image_features.ndim == 3 and image_features.shape[0] == 1:
            image_features = image_features.squeeze(0)
        if image_features.ndim != 2:
            raise ValueError(
                f"NemochonkPatchMerger expected 2-D [tokens, dim] features, "
                f"found shape {image_features.shape}"
            )

        m = self.spatial_merge_size
        d = int(image_features.shape[-1])
        grid_sizes = []
        for sz in image_sizes:
            raw = sz.tolist() if hasattr(sz, "tolist") else sz
            nh = int(raw[0]) // self.patch_size
            nw = int(raw[1]) // self.patch_size
            if nh % m != 0 or nw % m != 0:
                raise ValueError(
                    f"NemochonkPatchMerger expected patch grid ({nh}, {nw}) "
                    f"divisible by spatial_merge_size={m}"
                )
            grid_sizes.append((nh, nw))

        merged_chunks = []
        offset = 0
        for nh, nw in grid_sizes:
            count = nh * nw
            chunk = image_features[offset : offset + count]
            offset += count
            # Order inside each (m x m) cell is (c, dy, dx), matching F.unfold / ggml_im2col.
            blocks = (
                chunk.reshape(nh // m, m, nw // m, m, d)
                .transpose(0, 2, 4, 1, 3)
                .reshape((nh // m) * (nw // m), d * m * m)
            )
            merged_chunks.append(blocks)

        if offset != int(image_features.shape[0]):
            raise ValueError(
                f"NemochonkPatchMerger expected {offset} patch tokens from "
                f"image_sizes, found {image_features.shape[0]}"
            )

        joined = (
            merged_chunks[0]
            if len(merged_chunks) == 1
            else mx.concatenate(merged_chunks, axis=0)
        )
        return self.merging_layer(joined)


class NemochonkMultiModalProjector(nn.Module):
    """RMSNorm -> 2x2 PatchMerger -> 2-layer GELU adapter."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        v_dim = config.vision_config.hidden_size
        t_dim = config.text_config.hidden_size
        bias = bool(config.multimodal_projector_bias)

        self.norm = nn.RMSNorm(v_dim, eps=config.vision_config.rms_norm_eps)
        self.patch_merger = NemochonkPatchMerger(
            v_dim,
            config.vision_config.patch_size,
            config.spatial_merge_size,
        )
        self.linear_1 = nn.Linear(v_dim, t_dim, bias=bias)
        self.gelu = nn.GELU()
        self.linear_2 = nn.Linear(t_dim, t_dim, bias=bias)

    def __call__(self, x: mx.array, image_sizes: Sequence) -> mx.array:
        x = self.norm(x)
        x = self.patch_merger(x, image_sizes)
        x = self.linear_1(x)
        x = self.gelu(x)
        return self.linear_2(x)


class LanguageModel(NemochonkSpecHooks, nn.Module):
    """NemoChonk text tower adhering to the mlx-vlm language-model contract."""

    def __init__(self, config: TextConfig):
        super().__init__()
        ensure_registered()
        self.config = config
        self.args = config
        self.model_type = config.model_type
        self.model = NemochonkModel(config)
        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(
                config.hidden_size, config.vocab_size, bias=False
            )

    def __call__(
        self,
        inputs: Optional[mx.array],
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
        mask=None,
        n_to_process=None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        **kwargs,
    ):
        skip_logits = kwargs.pop("skip_logits", False)
        del mask, n_to_process, kwargs
        want_hidden = return_hidden or return_shared_kv
        if want_hidden and self._dflash_capture is not None:
            out, caps = self.model(
                inputs,
                cache=cache,
                input_embeddings=inputs_embeds,
                capture_layers=self._dflash_capture,
                capture_tap_mode=self._dflash_tap_mode,
            )
            logits = None if skip_logits else self._head(out)
            return _SpecOutput(
                logits=logits,
                hidden_states=[self._dflash_pack(out, caps)],
            )
        out = self.model(
            inputs, cache=cache, input_embeddings=inputs_embeds
        )
        logits = None if skip_logits else self._head(out)
        if want_hidden:
            return _SpecOutput(logits=logits, hidden_states=[out])
        return LanguageModelOutput(logits=logits)

    @property
    def layers(self):
        return self.model.layers

    @property
    def cast_predicate(self):
        return _TextModel.cast_predicate.fget(self)

    def make_cache(self):
        return _TextModel.make_cache(self)

    def sanitize(self, weights):
        return weights


class Model(nn.Module):
    """Top-level ``nemochonk_vl`` vision-language model."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        ensure_registered()
        self.config = config
        self.model_type = config.model_type
        self.vision_tower = VisionModel(config.vision_config)
        self.multi_modal_projector = NemochonkMultiModalProjector(config)
        self.language_model = LanguageModel(config.text_config)
        self.vision_feature_layer = int(config.vision_feature_layer)
        if config.has_img_break_embed:
            self.img_break = mx.zeros(
                (config.text_config.hidden_size,), dtype=mx.float32
            )

    def _to_nhwc_single(self, arr: mx.array) -> mx.array:
        arr = mx.array(arr) if not isinstance(arr, mx.array) else arr
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr.squeeze(0)
        if arr.ndim != 3:
            raise ValueError(
                f"nemochonk_vl expected 3-D image tensor, found shape {arr.shape}"
            )
        ch = self.config.vision_config.num_channels
        if arr.shape[0] == ch and arr.shape[-1] != ch:
            arr = arr.transpose(1, 2, 0)
        return arr

    def _encode_images(
        self, pixel_values: mx.array, image_sizes: Optional[Sequence]
    ) -> mx.array:
        if isinstance(pixel_values, (list, tuple)):
            imgs = [self._to_nhwc_single(pv) for pv in pixel_values]
            if not imgs:
                return mx.zeros(
                    (0, self.config.text_config.hidden_size),
                    dtype=self.multi_modal_projector.linear_2.weight.dtype,
                )
            if len({tuple(im.shape) for im in imgs}) > 1:
                feats = []
                for idx, im in enumerate(imgs):
                    sz = (
                        [image_sizes[idx]]
                        if image_sizes is not None and idx < len(image_sizes)
                        else [(int(im.shape[0]), int(im.shape[1]))]
                    )
                    feats.append(self._encode_images(im[None, ...], sz))
                return mx.concatenate(feats, axis=0)
            pixel_values = mx.stack(imgs, axis=0)
        if pixel_values.ndim == 3:
            pixel_values = pixel_values[None, ...]
        # Preprocessor emits NCHW [N, 3, H, W]; Conv2d expects NHWC [N, H, W, 3].
        if pixel_values.shape[1] == self.config.vision_config.num_channels and (
            pixel_values.shape[-1] != self.config.vision_config.num_channels
        ):
            pixel_values = pixel_values.transpose(0, 2, 3, 1)
        if image_sizes is None:
            image_sizes = [
                (int(pixel_values.shape[1]), int(pixel_values.shape[2]))
            ] * int(pixel_values.shape[0])

        tokens, hidden_states = self.vision_tower(
            pixel_values,
            output_hidden_states=(self.vision_feature_layer != -1),
            image_sizes=image_sizes,
        )
        selected = (
            tokens
            if hidden_states is None
            else hidden_states[self.vision_feature_layer]
        )
        if selected.ndim == 3 and selected.shape[0] == 1:
            selected = selected.squeeze(0)
        return self.multi_modal_projector(selected, image_sizes)

    @staticmethod
    def _scatter_positions(
        features: mx.array, inputs_embeds: mx.array, mask: mx.array
    ) -> mx.array:
        if features.ndim == 3 and features.shape[0] == 1:
            features = features.squeeze(0)
        n_slots = int(mx.sum(mask).item())
        if n_slots != int(features.shape[0]):
            raise ValueError(
                f"nemochonk_vl expected {features.shape[0]} [IMG] placeholder "
                f"tokens in input_ids, found {n_slots}"
            )
        if n_slots == 0:
            return inputs_embeds
        rank = mx.cumsum(mask.astype(mx.int32).reshape(-1)) - 1
        rows = mx.take(
            features.astype(inputs_embeds.dtype), mx.maximum(rank, 0), axis=0
        )
        return mx.where(
            mask[..., None], rows.reshape(inputs_embeds.shape), inputs_embeds
        )

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ) -> InputEmbeddingsFeatures:
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        image_features = kwargs.get("cached_image_features")
        if pixel_values is None and image_features is None:
            return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

        image_sizes = kwargs.get("image_sizes")
        if image_features is None:
            image_features = self._encode_images(pixel_values, image_sizes)

        is_img = input_ids == int(self.config.image_token_index)
        merged = self._scatter_positions(image_features, inputs_embeds, is_img)

        if "img_break" in self:
            is_brk = input_ids == int(self.config.image_break_token_id)
            brk_row = self.img_break.astype(merged.dtype)
            merged = mx.where(is_brk[..., None], brk_row, merged)

        return InputEmbeddingsFeatures(inputs_embeds=merged)

    @property
    def layers(self):
        return self.language_model.model.layers

    def make_cache(self):
        return self.language_model.make_cache()

    def sanitize(self, weights):
        return weights

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ):
        features = self.get_input_embeddings(
            input_ids, pixel_values, **kwargs
        )
        lm_kwargs = {
            k: kwargs[k]
            for k in ("return_hidden", "return_shared_kv", "skip_logits")
            if k in kwargs
        }
        return self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=features.inputs_embeds,
            **lm_kwargs,
        )
