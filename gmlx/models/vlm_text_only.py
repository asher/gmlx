"""Text-only Model adapter vendored from mlx-vlm 0.6.4 models/text_only.py.

mlx-vlm 0.6.15 removed the wrapper; gmlx keeps it as the stable seam for
wrapping GGUF-synthesized text models in the vlm interface.

A forward called with ``logits_to_keep`` on one of the copy's mlx-lm models,
or on the owned Gemma 4 text model, runs the head on the last columns only:
the model's trunk (``model``, on the model itself or on a model down its
``language_model`` links, as in Qwen3.5) hands the head just those columns. A prefill
forward of many columns then costs one column of the vocabulary projection,
and the batch engine runs the last prompt chunk and the first token in that
one forward. A trunk whose ``__call__`` takes ``keep_last`` gets the count,
and skips work for the other columns where it can: in the Gemma 4 text
trunks, every layer after the last cache write runs on the kept columns
only.
"""

import contextlib
import functools
import inspect
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Dict, Optional

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_vlm import tokenizer_utils as _mlxvlm_tok
from gmlx._vendor.mlx_vlm.models.base import InputEmbeddingsFeatures, LanguageModelOutput
from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

_is_text_model_arch = True

# The copy's mlx-lm model code: each Model runs its trunk at ``model`` and
# then only per-column steps (the head, a logit softcap) on its output.
_COPY_MODELS = "gmlx._vendor.mlx_lm.models."
# The owned text models that run the same way. The copy's gemma4_text path
# is an alias of the first, whose classes keep the owned module name.
_OWNED_MODELS = frozenset({
    "gmlx.models.gemma4.text",
})


class _KeptColumns:
    """Stands in for a wrapped model's trunk during one forward on the
    thread that armed it, and returns the last ``keep`` columns of the
    trunk's output. Attribute reads reach the trunk, so the head still finds
    a tied embedding through it. Other threads get the whole output."""

    def __init__(self, trunk, keep: int):
        self.__dict__.update(
            _trunk=trunk, _keep=keep, _thread=threading.get_ident())

    def __getattr__(self, name):
        return getattr(self.__dict__["_trunk"], name)

    def __call__(self, *args, **kwargs):
        mine = threading.get_ident() == self._thread
        if mine and _takes_keep_last(self._trunk):
            kwargs["keep_last"] = self._keep
        out = self._trunk(*args, **kwargs)
        if (mine and isinstance(out, mx.array) and out.ndim == 3
                and out.shape[1] > self._keep):
            out = out[:, -self._keep:, :]
        return out


def trunk_owner(module, *, layers: bool = False):
    """The module whose ``model`` attribute is the trunk: ``module`` itself
    or one found down its ``language_model`` links (qwen3.5 nests its text
    model so). None when there is none, or when a forward already shadows
    it. With ``layers``, the trunk must also hold ``layers``."""
    owner = module
    for _ in range(4):
        if "model" in vars(owner):
            return None
        trunk = getattr(owner, "model", None)
        if isinstance(trunk, nn.Module) and (
                not layers or getattr(trunk, "layers", None) is not None):
            return owner
        owner = getattr(owner, "language_model", None)
        if not isinstance(owner, nn.Module):
            return None
    return None


def _keeps_columns(module) -> bool:
    """True when ``module`` runs only per-column steps around its trunk:
    one of the copy's mlx-lm models, an owned text model, or a model that
    declares ``supports_logits_to_keep``."""
    name = type(module).__module__
    return (name.startswith(_COPY_MODELS) or name in _OWNED_MODELS
            or bool(getattr(module, "supports_logits_to_keep", False)))


@functools.lru_cache(maxsize=None)
def _class_takes_keep_last(cls) -> bool:
    try:
        return "keep_last" in inspect.signature(cls.__call__).parameters
    except (TypeError, ValueError):
        return False


def _takes_keep_last(trunk) -> bool:
    """True when the trunk can skip work for columns the caller drops, as
    the Gemma 4 text trunk does after its last cache write."""
    return _class_takes_keep_last(type(trunk))


@dataclass
class AttributeConfig:
    """Attribute-style config wrapper."""

    values: Dict[str, Any]

    def __post_init__(self):
        for key, value in self.values.items():
            setattr(self, key, value)

    def to_dict(self):
        return dict(self.values)


class TextConfig(AttributeConfig):
    @classmethod
    def from_dict(cls, params):
        return cls(dict(params or {}))


class ModelConfig(AttributeConfig):
    @classmethod
    def from_dict(cls, params):
        params = dict(params or {})
        from gmlx._vendor.mlx_lm.utils import _get_classes

        model_class, model_args_class = _get_classes(params)
        return cls(params, model_class, model_args_class)

    def __init__(self, values, model_class, model_args_class):
        self.model_class = model_class
        self.model_args_class = model_args_class
        super().__init__(values)
        self.text_config = TextConfig.from_dict(values.get("text_config", {}))

    def __post_init__(self):
        for key, value in self.values.items():
            if key in {
                "text_config",
                "vision_config",
                "audio_config",
                "projector_config",
                "perceiver_config",
            }:
                continue
            setattr(self, key, value)


class LanguageModel(nn.Module):
    """Adapter that makes an mlx-lm model return mlx-vlm language outputs."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self._model = model
        self.model_type = getattr(model, "model_type", None)

    @property
    def model(self):
        return getattr(self._model, "model", self._model)

    def _kept_owner(self):
        """The module that owns the trunk a kept forward shadows, or None.
        The wrapped model and that owner are both models in
        ``_keeps_columns``."""
        owner = trunk_owner(self._model)
        if owner is None or not (_keeps_columns(self._model)
                                 and _keeps_columns(owner)):
            return None
        return owner

    @property
    def supports_logits_to_keep(self) -> bool:
        """True when a forward can hand the head only the kept columns: the
        wrapped model is one of the copy's mlx-lm models or an owned text
        model in ``_OWNED_MODELS``, with its trunk at ``model`` on it or on
        a model down its ``language_model`` links."""
        return self._kept_owner() is not None

    @contextlib.contextmanager
    def _keeping(self, keep):
        # The instance dict, not setattr: an mlx Module's setattr of a
        # non-array value drops the child module from its tree. The trunk
        # stays a child, and the entry shadows it for this forward only.
        owner = self._kept_owner() if keep else None
        if owner is None:
            yield False
            return
        attrs = vars(owner)
        attrs["model"] = _KeptColumns(owner.model, int(keep))
        try:
            yield True
        finally:
            attrs.pop("model", None)

    @property
    def layers(self):
        if hasattr(self._model, "layers"):
            return self._model.layers
        return []

    def make_cache(self):
        if hasattr(self._model, "make_cache"):
            return self._model.make_cache()

        from gmlx.cache.kv_cache import KVCache

        return [KVCache() for _ in self.layers]

    def shard(self, group: Optional[mx.distributed.Group] = None):
        if not hasattr(self._model, "shard"):
            raise ValueError("The underlying mlx-lm model does not support sharding")
        return self._model.shard(group)

    @staticmethod
    def _accepted_params(callable_obj) -> set[str]:
        try:
            return set(inspect.signature(callable_obj).parameters)
        except (TypeError, ValueError):
            return set()

    def _token_embedding(self):
        candidates = (
            (self.model, "embed_tokens"),
            (self.model, "wte"),
            (self.model, "embeddings"),
            (self.model, "tok_embeddings"),
            (self.model, "word_embeddings"),
            (self._model, "embed_tokens"),
            (self._model, "wte"),
            (self._model, "embeddings"),
        )
        for module, attr in candidates:
            if hasattr(module, attr):
                return getattr(module, attr)
        return None

    def input_embeds(self, input_ids: mx.array) -> mx.array:
        embedding = self._token_embedding()
        if embedding is None:
            raise ValueError(
                "The wrapped mlx-lm model does not expose token embeddings."
            )
        return embedding(input_ids)

    def _project_hidden_states(self, hidden_states):
        if hasattr(self._model, "lm_head"):
            return self._model.lm_head(hidden_states)

        embedding = self._token_embedding()
        if embedding is not None and hasattr(embedding, "as_linear"):
            return embedding.as_linear(hidden_states)

        return None

    def _call_inner_with_embeddings(self, inputs, cache=None, input_embeddings=None):
        inner = self.model
        if inner is self._model:
            return None

        trunk = inner._trunk if isinstance(inner, _KeptColumns) else inner
        params = self._accepted_params(trunk.__call__)
        if "input_embeddings" not in params:
            return None

        call_kwargs = {"input_embeddings": input_embeddings}
        if "cache" in params:
            call_kwargs["cache"] = cache

        hidden_states = inner(inputs, **call_kwargs)
        return self._project_hidden_states(hidden_states)

    def _call_model(self, inputs, cache=None, **kwargs):
        params = self._accepted_params(self._model.__call__)
        input_embeddings = kwargs.get("inputs_embeds", kwargs.get("input_embeddings"))

        call_kwargs = {}
        if "cache" in params:
            call_kwargs["cache"] = cache

        for source, target in (
            ("mask", "mask"),
            ("inputs_embeds", "input_embeddings"),
            ("input_embeddings", "input_embeddings"),
            ("per_layer_inputs", "per_layer_inputs"),
        ):
            if target in params and source in kwargs and kwargs[source] is not None:
                call_kwargs[target] = kwargs[source]

        if "input_embeddings" not in params and input_embeddings is not None:
            logits = self._call_inner_with_embeddings(
                inputs, cache=cache, input_embeddings=input_embeddings
            )
            if logits is not None:
                return logits

        return self._model(inputs, **call_kwargs)

    def __call__(self, inputs: mx.array, cache=None, **kwargs):
        keep = kwargs.pop("logits_to_keep", None)
        with self._keeping(keep) as kept:
            logits = self._call_model(inputs, cache=cache, **kwargs)
        # A model whose forward never ran its trunk keeps the contract too.
        if kept and logits.ndim == 3 and logits.shape[1] > int(keep):
            logits = logits[:, -int(keep):, :]
        return LanguageModelOutput(logits=logits)


class Model(nn.Module):
    """VLM-shaped wrapper around a text-only model."""

    _is_text_model = True

    def __init__(self, model_or_config, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        if isinstance(model_or_config, ModelConfig):
            self.config = model_or_config
            model_args = self.config.model_args_class.from_dict(self.config.values)
            model = self.config.model_class(model_args)
        else:
            model = model_or_config
            self.config = AttributeConfig(dict(config or {}))
        self.language_model = LanguageModel(model)

    def sanitize(self, weights):
        model = self.language_model._model
        if hasattr(model, "sanitize"):
            return model.sanitize(weights)
        return weights

    def load_weights(self, weights, *args, **kwargs):
        return self.language_model._model.load_weights(weights, *args, **kwargs)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        if pixel_values is not None:
            raise ValueError("Text-only models do not accept image inputs.")
        if (
            kwargs.get("input_features") is not None
            or kwargs.get("audio_values") is not None
        ):
            raise ValueError("Text-only models do not accept audio inputs.")
        if input_ids is None:
            raise ValueError("input_ids are required for text-only models.")
        return InputEmbeddingsFeatures(
            inputs_embeds=self.language_model.input_embeds(input_ids)
        )

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        **kwargs,
    ):
        if pixel_values is not None:
            raise ValueError("Text-only models do not accept image inputs.")
        if attention_mask is not None:
            kwargs.setdefault("mask", attention_mask)
        return self.language_model(input_ids, **kwargs)

    def make_cache(self):
        return self.language_model.make_cache()

    def shard(self, group: Optional[mx.distributed.Group] = None):
        return self.language_model.shard(group)

    @property
    def layers(self):
        return self.language_model.layers


TextOnlyModel = Model


def _build_detokenizer(backend):
    """Pick the mlx-vlm streaming detokenizer matching the tokenizer's decoder.

    Mirrors mlx-vlm's ``load_tokenizer`` inference (SPM / SPM-no-space / BPE /
    Naive) but reads the decoder description from the in-memory tokenizer: a
    synthesized GGUF tokenizer has no ``tokenizer.json`` on disk. mlx-vlm's
    detokenizers define ``__copy__`` so the caller can copy one per request;
    mlx-lm's Naive detokenizer (what the loader attaches) is not copy-safe, so
    we never reuse it. Any inference failure falls back to mlx-vlm's Naive
    detokenizer, which is correct for every tokenizer.
    """
    naive = _mlxvlm_tok.NaiveStreamingDetokenizer
    try:
        raw = getattr(backend, "backend_tokenizer", None)
        decoder = json.loads(raw.to_str()).get("decoder") if raw is not None else None
        if decoder is not None:
            if _mlxvlm_tok._is_spm_decoder(decoder):
                return _mlxvlm_tok.SPMStreamingDetokenizer(backend)
            if _mlxvlm_tok._is_spm_decoder_no_space(decoder):
                return _mlxvlm_tok.SPMStreamingDetokenizer(backend, trim_space=False)
            if _mlxvlm_tok._is_bpe_decoder(decoder):
                return _mlxvlm_tok.BPEStreamingDetokenizer(backend)
    except Exception:  # noqa: S110 - unprobeable tokenizer json -> naive detokenizer
        pass
    return naive(backend)


class _GgufServerProcessor:
    """Present a synthesized GGUF tokenizer in the processor shape mlx-vlm wants.

    mlx-vlm's server and batching engine treat the processor as an HF-style
    object: both derive the working tokenizer as ``processor.tokenizer if
    hasattr(processor, "tokenizer") else processor``, call it like an HF
    tokenizer (``tokenizer(prompts, return_tensors="mlx")`` inside
    ``prepare_inputs``), read the stop criteria off it, copy
    ``processor.detokenizer`` once per request, and read ``chat_template`` off
    the processor. mlx-lm's ``TokenizerWrapper`` is not itself callable, exposes
    the callable backend as ``._tokenizer``, and rebuilds a non-copy-safe
    detokenizer through a class property. This adapter surfaces the callable
    backend as ``.tokenizer``, holds a copy-safe mlx-vlm ``.detokenizer``,
    and delegates everything else (``apply_chat_template``, ``chat_template``,
    ``encode``/``decode`` ...) to the original tokenizer wrapper.
    """

    def __init__(self, wrapper, backend, detokenizer):
        self._wrapper = wrapper
        self.tokenizer = backend
        self.detokenizer = detokenizer

    def __getattr__(self, name):
        # Only reached for attributes not set on the instance; guard the backing
        # field so a premature lookup can't recurse forever.
        if name == "_wrapper":
            raise AttributeError(name)
        return getattr(self._wrapper, name)


def _as_dict(config: Any) -> dict:
    if isinstance(config, dict):
        return config
    for attr in ("to_dict", "__dict__"):
        value: Callable[..., Any] | dict | None = getattr(config, attr, None)
        if callable(value):
            return dict(value())
        if isinstance(value, dict):
            return dict(value)
    return {}


class _AttrDict(dict):
    """A dict whose keys are also reachable as attributes.

    The batched engine reads a model's config both ways: dict-style inside the
    MTP target's ``get_input_embeddings`` (``config.get(...)``) and
    attribute-style in the request preprocessor (``model.config.model_type``). A
    plain dict supports only the former; mlx-vlm's ``AttributeConfig`` only the
    latter. This bridges both, so one object can back the model's ``.config`` and
    the loader's returned config alike.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _ensure_inner_config(model, cfg) -> None:
    """Mirror a model's config onto its inner ``.language_model``.

    The batched engine binds its ``BatchGenerator`` to ``model.language_model``
    (the inner ``text_only.LanguageModel``), which carries ``model_type`` but no
    ``.config``, yet the engine's APC prefix picker reads
    ``self.model.config.image_token_id`` for every sequence. Attach the config to
    the inner LM (as a plain instance attribute, not through the Module parameter
    tree) so APC and any ``model.config`` reader resolves. No-op when the inner
    LM already carries a config (real VLM language models do).
    """
    lm = getattr(model, "language_model", None)
    if lm is not None and getattr(lm, "config", None) is None:
        try:
            object.__setattr__(lm, "config", cfg)
        except (AttributeError, TypeError):
            pass                               # slotted/exotic inner model - skip


# Token-embedding attribute names mlx-vlm's text_only.LanguageModel probes for.
_EMBED_ATTR_NAMES = (
    "embed_tokens", "wte", "embeddings", "tok_embeddings", "word_embeddings",
)


def _find_token_embedding(raw_model):
    """Locate the token-embedding module on a stock mlx-lm model.

    mlx-vlm's ``text_only.LanguageModel._token_embedding`` probes only the top
    level and one ``.model`` hop (the canonical dense layout
    ``Model.model.embed_tokens``). The hybrid qwen3_5/3.6 dense family keeps a
    VLM-shaped ``Model.language_model.model.embed_tokens`` nesting even for its
    text checkpoint, and Mamba-hybrid families (nemotron_h) nest under
    ``Model.backbone.embeddings``. Walk the known nestings here and return the
    embedding module, or ``None`` if none is reachable.
    """
    lang = getattr(raw_model, "language_model", None)
    hops = (
        raw_model,
        getattr(raw_model, "model", None),
        getattr(raw_model, "backbone", None),
        lang,
        getattr(lang, "model", None),
    )
    for hop in hops:
        if hop is None:
            continue
        for name in _EMBED_ATTR_NAMES:
            emb = getattr(hop, name, None)
            if emb is not None:
                return emb
    return None


def _ensure_text_embedding_probe(model, raw_model) -> None:
    """Make ``model.language_model`` expose its token embedding to the batched
    engine's GPU-embed probe.

    No-op when mlx-vlm's own shallow ``_token_embedding`` already resolves
    (top-level or single ``.model`` hop); only deeper-nested families get a
    one-instance override returning the embedding :func:`_find_token_embedding`
    located. The override is a plain instance attribute (via
    ``object.__setattr__``), so it shadows the class method without registering
    a duplicate leaf in the Module parameter tree. Fail fast if no embedding is
    reachable.
    """
    lm = getattr(model, "language_model", None)
    if lm is None:
        return
    try:
        if lm._token_embedding() is not None:
            return                             # stock probe already reaches it
    except Exception:                          # noqa: BLE001, S110 - exotic wrapper
        pass
    emb = _find_token_embedding(raw_model)
    if emb is None:
        raise RuntimeError(
            f"served text model {type(raw_model).__name__!r} exposes no token "
            f"embedding the batched engine can reach (probed {_EMBED_ATTR_NAMES} "
            f"on self / .model / .backbone / .language_model / "
            f".language_model.model) - wire "
            f"its layout into gmlx.models.vlm_text_only._find_token_embedding")
    object.__setattr__(lm, "_token_embedding", lambda: emb)


def make_text_processor(tokenizer) -> "_GgufServerProcessor":
    """Present a synthesized GGUF ``TokenizerWrapper`` in the processor shape the
    batched engine reads: attaches EOS stop criteria to the callable backend and
    a copy-safe streaming detokenizer."""
    backend = getattr(tokenizer, "_tokenizer", tokenizer)
    eos: Any = getattr(tokenizer, "eos_token_ids", None) or getattr(
        tokenizer, "eos_token_id", None
    )
    # StoppingCriteria.add_eos_token_ids() mutates this list in place, so it must
    # be a list; the synthesized tokenizer exposes eos_token_ids as a set.
    if isinstance(eos, (set, tuple)):
        eos = list(eos)
    backend.stopping_criteria = StoppingCriteria(eos, backend)
    return _GgufServerProcessor(tokenizer, backend, _build_detokenizer(backend))
