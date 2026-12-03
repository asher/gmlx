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
    ``to_batch``. One bound on the instance counts."""
    to_batch = getattr(c, "to_batch", None)
    return getattr(to_batch, "__func__", to_batch) is refuse_batch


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
