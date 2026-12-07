# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Members that keep a KVCache subclass out of batching and KV quantization.

A gmlx KVCache subclass whose rows carry state a plain KVCache row lacks
(an indexer key stream, or a layer held at fp16) passes mlx-vlm's
isinstance checks against KVCache. These members keep it out of the paths
that would drop that state:

- ``to_batch``: the mlx-vlm batch constructor calls it before its
  isinstance chain. It raises the ValueError that chain raises for a class
  it does not know.
- ``preserve_auxiliary_kv_state``: the hybrid and TurboQuant arms of the
  mlx-vlm KV quantizer pass the layer through.
- ``extract``: hidden, so the prefix cache probes for a per-row
  ``extract`` find none.

``to_quantized`` stays as each class defines it, so the uniform arm and
gmlx's safe quantizer keep calling it.

A class that refuses ``to_batch`` still joins a decode batch through its
``merge``, but a prompt batch of several requests builds its cache through
``to_batch``. The serve's batch generator therefore prefills a model with
such a layer one request at a time (``prefills_one_row``).
"""

from __future__ import annotations


def refuse_batch(self, left_padding):
    raise ValueError(f"{type(self)} does not yet support batching")


def _no_extract(self):
    raise AttributeError(
        f"{type(self).__name__!r} object has no attribute 'extract'")


no_extract = property(_no_extract)

# For classes built with type(), such as the fp16 holds in kv_policy.
MEMBERS = {
    "to_batch": refuse_batch,
    "preserve_auxiliary_kv_state": True,
    "extract": no_extract,
}


_ONE_ROW_ATTR = "_gmlx_prefills_one_row"


def _layer_cache_classes(model):
    """The classes of the layer caches of ``model`` (the language model the
    batch generator is given, or a wrapper of one), lists opened."""
    lm = getattr(model, "language_model", None) or model
    make = getattr(lm, "make_cache", None)
    if not callable(make):
        return
    todo = list(make())
    while todo:
        c = todo.pop()
        inner = getattr(c, "caches", None)
        if isinstance(c, (list, tuple)) or isinstance(inner, (list, tuple)):
            todo.extend(c if inner is None else inner)
        else:
            yield type(c)


def prefills_one_row(model) -> bool:
    """Whether a layer cache of ``model`` refuses ``to_batch``, so each
    request prefills alone. The answer is kept on ``model``: a batch
    generator asks it at every init, and it builds the model's caches."""
    known = vars(model).get(_ONE_ROW_ATTR) if hasattr(model, "__dict__") else None
    if known is not None:
        return known
    answer = any(getattr(cls, "to_batch", None) is refuse_batch
                 for cls in _layer_cache_classes(model))
    try:
        object.__setattr__(model, _ONE_ROW_ATTR, answer)
    except (AttributeError, TypeError):
        pass
    return answer
