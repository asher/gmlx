# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Members that keep a KVCache subclass out of batching and KV quantization.

A gmlx KVCache subclass whose rows carry state a plain KVCache row lacks
(an indexer key stream, or a layer held at fp16) passes mlx-vlm's
isinstance checks against KVCache. These members keep it out of the paths
that would drop that state:

- ``to_batch``: the mlx-vlm batch constructor calls it before its
  isinstance chain (``refuse_batch``). One row comes back as the cache
  itself; more than one raises the ValueError that chain raises for a
  class it does not know.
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
    """The batch constructor's build of this layer (``to_batch``).

    One row with no padding is the cache itself, as the single-row path
    builds it: the constructor builds one row when --kv-bits or the kvarn
    scheme skips that path for a single request. The plain layers beside
    it take their batch forms, and a decode join merges this layer by its
    class's own merge (gmlx.cache.row_batch). More than one row raises, so
    a prompt batch of such a model holds one row
    (gmlx.cache.apc_pooling.refuses_prompt_batch)."""
    if len(left_padding) == 1 and not int(left_padding[0]):
        return self
    raise ValueError(f"{type(self)} does not yet support batching")


def keeps_own_rows(c) -> bool:
    """Whether ``c``, a class or an instance, takes ``refuse_batch`` as its
    ``to_batch``. One bound on the instance counts, and so does a QSA cache
    whose rows join the padded batch class (``dense_lift``) or a
    DS4PoolingCache without ``batch_prefill=True``: their ``to_batch`` refuses
    as ``refuse_batch`` does."""
    to_batch = getattr(c, "to_batch", None)
    return (getattr(to_batch, "__func__", to_batch) is refuse_batch
            or bool(getattr(c, "dense_lift", False))
            or getattr(c, "_batch_prefill", True) is False)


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


def prefills_one_row(model) -> bool:
    """Whether a layer cache of ``model`` refuses ``to_batch``, so each
    request prefills alone. The answer is kept on ``model``: a batch
    generator asks it at every init, and it builds the model's caches."""
    known = vars(model).get(_ONE_ROW_ATTR) if hasattr(model, "__dict__") else None
    if known is not None:
        return known
    lm = getattr(model, "language_model", None) or model
    make = getattr(lm, "make_cache", None)
    answer = False
    if callable(make):
        todo = list(make())
        while todo:
            c = todo.pop()
            inner = getattr(c, "caches", None)
            if isinstance(c, (list, tuple)) or isinstance(inner, (list, tuple)):
                todo.extend(c if inner is None else inner)
            elif (getattr(type(c), "to_batch", None) is refuse_batch
                  or getattr(c, "dense_lift", False)):
                answer = True
                break
    try:
        object.__setattr__(model, _ONE_ROW_ATTR, answer)
    except (AttributeError, TypeError):
        pass
    return answer
