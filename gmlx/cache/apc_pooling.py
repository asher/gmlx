"""APC participation + safe KV quantization for DS4PoolingCache stacks.

Stock mlx-vlm's APC exact store supports the cache kinds it knows
(KVCache/RotatingKVCache/ChunkedKVCache/ArraysCache/CacheList/tuple) and
rejects anything else, so a deepseek4 row snapshot -- whose CacheLists carry
PoolingCaches -- always came back None and was never stored (no serve
warm-starts, memory or disk). The installers below add DS4PoolingCache arms to
the in-memory clone and the disk shard writer/reader; packed (quantized)
pools are stored packed, and DS4BatchPoolingCache.merge already reads through
the dequantizing ``pooled`` property, so restored entries splice into
batches unchanged.

``install_safe_kv_quantization`` replaces mlx-lm's per-step
``maybe_quantize_kv_cache``: the stock version calls ``to_quantized`` on any
cache exposing it, which raises NotImplementedError on (Batch)RotatingKVCache
mid-generation -- the serve-side KV_BITS crash on sliding-window arches.
The replacement packs quantizable PoolingCaches in place (conversion-at-start,
including pools that already hold rows), skips rotating caches, and keeps the
stock KVCache -> QuantizedKVCache conversion for standard models.
"""

from __future__ import annotations

import importlib
import json
import logging
from typing import Any

from gmlx.upstream.patching import link, wrapped_with

_log = logging.getLogger(__name__)


def install_pooling_apc_support() -> None:
    """Add DS4PoolingCache arms to the APC exact-store clone and disk paths.

    Idempotent. A missing name of the copy raises: silently skipping would
    leave serve APC dead for every pooling-cache model (deepseek-v4). The
    claims table (gmlx.upstream.claims) lists the names it claims.
    """
    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    if getattr(apc, "_kq_pooling_apc", False):
        return
    try:
        adapters = importlib.import_module("gmlx._vendor.mlx_vlm.apc_adapters")
        _copy = apc._copy_mlx_array
        stock_clone = adapters.clone_cache_entry
        stock_merge = adapters.merge_cache_entries
        register_capability = adapters.register_capability
        checkpoint = adapters.Capability.CHECKPOINT
        disk_cls = apc.DiskBlockStore
        stock_snap = disk_cls._snapshot_exact_cache_entry
        stock_load = disk_cls._load_exact_cache_entry
        _read = apc._read_safetensors_tensor
    except (AttributeError, ModuleNotFoundError) as e:
        raise RuntimeError(
            "APC pooling support cannot install: the copied mlx-vlm apc "
            f"surface lacks a name it claims ({e}); see "
            "gmlx.upstream.claims") from e

    import mlx.core as mx

    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    # The prefix-cache plan (APCCoordinator) marks a stack restorable only
    # when every entry has a capability. Without these rows a pooling stack
    # resolves no strategy and APC never engages, making the clone and disk
    # arms below moot.
    register_capability(DS4PoolingCache, checkpoint)
    register_capability(DS4BatchPoolingCache, checkpoint)

    def merge_exact_entries(entries, prefix_lens):
        # Warm-batch adoption: a restored exact hit is merged per entry into
        # batch caches; without this arm the merge returns None and the
        # engine silently falls back to a cold prefill after the hit.
        if entries and all(isinstance(c, DS4PoolingCache) for c in entries):
            return DS4BatchPoolingCache.merge(entries)
        return stock_merge(entries, prefix_lens)

    def clone_entry(c, *, min_capacity_tokens, eval_targets):
        if not isinstance(c, DS4PoolingCache):
            return stock_clone(
                c,
                min_capacity_tokens=min_capacity_tokens,
                eval_targets=eval_targets,
            )
        out = DS4PoolingCache(
            c.ratio, lookback=c.lookback,
            batch_prefill=getattr(c, "_batch_prefill", False),
        )
        out.quantizable = c.quantizable
        out.fixed_quant = c.fixed_quant
        out._qbits = c._qbits
        out._qgroup = c._qgroup
        out._fp4 = c._fp4
        out._fp4_dtype = c._fp4_dtype
        if c.buf_kv is not None and c.remainder > 0:
            # Full staging buffers (capacity == ratio rows) so the clone
            # satisfies accumulate_windows' invariants as-is.
            out.buf_kv = _copy(c.buf_kv)
            out.buf_gate = _copy(c.buf_gate)
            remainder = c.remainder
            if (isinstance(remainder, mx.array) and not remainder.ndim
                    and mx.issubdtype(remainder.dtype, mx.integer)):
                # Read here, on the enqueueing thread: the disk writer
                # cannot evaluate an array made on another thread.
                remainder = int(remainder)
            out.remainder = remainder
            eval_targets.extend([out.buf_kv, out.buf_gate])
        if c._plen > 0:
            if isinstance(c._pbuf, tuple):
                bufs = tuple(_copy(b[:, : c._plen]) for b in c._pbuf)
                out._pbuf = bufs
                eval_targets.extend(bufs)
            else:
                out._pbuf = _copy(c._pbuf[:, : c._plen])
                eval_targets.append(out._pbuf)
            out._plen = c._plen
        if c._prev_kv is not None:
            out._prev_kv = _copy(c._prev_kv)
            out._prev_gate = _copy(c._prev_gate)
            eval_targets.extend([out._prev_kv, out._prev_gate])
        return out

    def snap_entry(self, c, prefix, arrays, metadata):
        # Runs on the disk writer thread: enqueue paths must hand over
        # cloned, evaluated entries only.
        if not isinstance(c, DS4PoolingCache):
            before = set(arrays)
            ok = stock_snap(self, c, prefix, arrays, metadata)
            if ok:
                # mx.save_safetensors rejects zero-size arrays (deepseek4's
                # DSA local caches carry zero-width values); spill them to
                # metadata and synthesize zeros on load.
                for name in set(arrays) - before:
                    a = arrays[name]
                    if a.size == 0:
                        del arrays[name]
                        metadata[f"{name}__kq_empty"] = json.dumps({
                            "dtype": str(a.dtype).split(".")[-1],
                            "shape": list(a.shape),
                        })
            return ok
        remainder = c.remainder
        if remainder is None or (isinstance(remainder, mx.array) and (
                remainder.ndim
                or not mx.issubdtype(remainder.dtype, mx.integer))):
            # The open group's row count, a host or 0-d integer; a cache
            # without one holds no state a shard can restore.
            return False
        remainder = int(remainder)
        metadata[f"{prefix}_kind"] = "kq_pooling"
        metadata[f"{prefix}_ratio"] = str(int(c.ratio))
        metadata[f"{prefix}_lookback"] = "1" if c.lookback else "0"
        metadata[f"{prefix}_remainder"] = str(remainder)
        metadata[f"{prefix}_plen"] = str(int(c._plen))
        metadata[f"{prefix}_qbits"] = str(int(c._qbits or 0))
        metadata[f"{prefix}_qgroup"] = str(int(c._qgroup))
        metadata[f"{prefix}_quantizable"] = "1" if c.quantizable else "0"
        if c.fixed_quant is not None:
            metadata[f"{prefix}_fixed_quant"] = (
                f"{int(c.fixed_quant[0])},{int(c.fixed_quant[1])}"
            )
        metadata[f"{prefix}_fp4"] = (
            str(c._fp4_dtype).split(".")[-1] if c._fp4 else ""
        )
        if c.buf_kv is not None and remainder > 0:
            arrays[f"{prefix}_rk"] = c.buf_kv[:, :remainder]
            arrays[f"{prefix}_rg"] = c.buf_gate[:, :remainder]
        if c._plen > 0:
            if isinstance(c._pbuf, tuple):
                for name, b in zip(("pq", "ps", "pb"), c._pbuf):
                    arrays[f"{prefix}_{name}"] = b[:, : c._plen]
            else:
                arrays[f"{prefix}_p"] = c._pbuf[:, : c._plen]
        if c._prev_kv is not None:
            arrays[f"{prefix}_lk"] = c._prev_kv
            arrays[f"{prefix}_lg"] = c._prev_gate
        return True

    def load_entry(
        self,
        path,
        tensor_entries,
        metadata,
        data_start,
        prefix,
        *,
        min_capacity_tokens,
        eval_targets,
        prefix_len=None,
    ):
        # prefix_len is a trim request; the shard loader only issues one
        # when every entry is a plain "kv" record, never for kq_pooling.
        if metadata.get(f"{prefix}_kind") != "kq_pooling":
            for k, v in metadata.items():
                if k.endswith("__kq_empty"):
                    name = k[: -len("__kq_empty")]
                    if name not in tensor_entries:
                        try:
                            tensor_entries[name] = {
                                "__kq_empty__": True, **json.loads(v)
                            }
                        except (TypeError, ValueError):
                            pass
            return stock_load(
                self,
                path,
                tensor_entries,
                metadata,
                data_start,
                prefix,
                min_capacity_tokens=min_capacity_tokens,
                eval_targets=eval_targets,
                prefix_len=prefix_len,
            )
        try:
            ratio = int(metadata[f"{prefix}_ratio"])
            remainder = int(metadata.get(f"{prefix}_remainder", "0"))
            plen = int(metadata.get(f"{prefix}_plen", "0"))
            qbits = int(metadata.get(f"{prefix}_qbits", "0"))
            qgroup = int(metadata.get(f"{prefix}_qgroup", "64"))
        except (KeyError, TypeError, ValueError):
            return None
        # Lookback holds only at ratio 4. A ratio-4 shard written before
        # the flag does not say which form its pool took (the disjoint
        # pools of hy_v4_flash and glm5_next take none), so it is a miss.
        lookback = metadata.get(f"{prefix}_lookback")
        if lookback is None and ratio == 4:
            return None
        out = DS4PoolingCache(ratio, lookback=lookback == "1")
        out.quantizable = metadata.get(f"{prefix}_quantizable", "1") != "0"
        raw_fq = metadata.get(f"{prefix}_fixed_quant", "")
        if raw_fq:
            try:
                fg, fb = raw_fq.split(",", 1)
                out.fixed_quant = (int(fg), int(fb))
            except ValueError:
                pass
        fp4 = metadata.get(f"{prefix}_fp4", "")
        if qbits:
            out._qbits = qbits
            out._qgroup = qgroup
        elif fp4:
            try:
                out.pack_fp4(getattr(apc.mx, fp4))
            except AttributeError:
                return None
        if remainder > 0:
            rk = tensor_entries.get(f"{prefix}_rk")
            rg = tensor_entries.get(f"{prefix}_rg")
            if rk is None or rg is None:
                return None
            rk = _read(path, data_start, rk)
            rg = _read(path, data_start, rg)
            if rk is None or rg is None:
                return None
            # Rebuild the staging buffers through the normal append path
            # (allocates ratio-row capacity); remainder < ratio, so no
            # window completes and no pooled row is emitted.
            out.accumulate_windows(rk, rg, 0)
            out._undo = None
            eval_targets.extend([out.buf_kv, out.buf_gate])
        if plen > 0:
            if qbits or fp4:
                bufs = []
                for name in ("pq", "ps", "pb") if qbits else ("pq", "ps"):
                    ent = tensor_entries.get(f"{prefix}_{name}")
                    if ent is None:
                        return None
                    arr = _read(path, data_start, ent)
                    if arr is None:
                        return None
                    bufs.append(arr)
                out._pbuf = tuple(bufs)
                eval_targets.extend(bufs)
            else:
                ent = tensor_entries.get(f"{prefix}_p")
                if ent is None:
                    return None
                arr = _read(path, data_start, ent)
                if arr is None:
                    return None
                out._pbuf = arr
                eval_targets.append(arr)
            out._plen = plen
        lk = tensor_entries.get(f"{prefix}_lk")
        lg = tensor_entries.get(f"{prefix}_lg")
        if lk is not None and lg is not None:
            lk = _read(path, data_start, lk)
            lg = _read(path, data_start, lg)
            if lk is None or lg is None:
                return None
            out._prev_kv = lk
            out._prev_gate = lg
            eval_targets.extend([lk, lg])
        return out

    def read_tensor(path, data_start, entry):
        if isinstance(entry, dict) and entry.get("__kq_empty__"):
            try:
                return apc.mx.zeros(
                    entry["shape"], getattr(apc.mx, entry["dtype"])
                )
            except (AttributeError, KeyError, TypeError):
                return None
        return _read(path, data_start, entry)

    # The apc module's _clone_cache_entry_for_apc and
    # _merge_exact_cache_entries import these adapter functions per call,
    # and both recurse through the module globals, so rebinding the adapter
    # module covers top-level entries and CacheList members alike. The
    # shard reader decodes the packed U32/U8 planes natively.
    setattr(adapters, "clone_cache_entry", link(clone_entry, stock_clone))
    setattr(adapters, "merge_cache_entries", link(merge_exact_entries, stock_merge))
    setattr(apc, "_read_safetensors_tensor", link(read_tensor, _read))
    disk_cls._snapshot_exact_cache_entry = link(snap_entry, stock_snap)
    disk_cls._load_exact_cache_entry = link(load_entry, stock_load)

    setattr(apc, "_kq_pooling_apc", True)


def install_safe_kv_quantization() -> None:
    """Rotating-safe, pool-aware replacement for maybe_quantize_kv_cache.

    Patches the mlx-lm module attribute and mlx-vlm's imported binding so
    both the lm and vlm generate loops resolve the replacement.
    """
    # Not `from mlx_lm import generate`: the package exports a `generate`
    # function under that name, and setting attributes on it is a silent
    # no-op against the module.
    lm_gen = importlib.import_module("gmlx._vendor.mlx_lm.generate")

    if getattr(lm_gen, "_kq_safe_kv_quant", False):
        return
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    from .kv_cache import BatchRotatingKVCache, RotatingKVCache

    rotating = (RotatingKVCache, BatchRotatingKVCache)

    def _pack_pools(c, group_size, bits):
        subs = getattr(c, "caches", None)
        if subs is not None:
            for sub in subs:
                _pack_pools(sub, group_size, bits)
        elif isinstance(c, DS4PoolingCache) and c.quantizable:
            c.quantize_storage(group_size=group_size, bits=bits)

    def safe_maybe_quantize(prompt_cache, quantized_kv_start, kv_group_size, kv_bits):
        if kv_bits is None:
            return
        bits, group = int(kv_bits), int(kv_group_size)
        for e, c in enumerate(prompt_cache):
            _pack_pools(c, group, bits)
            if isinstance(c, rotating) or getattr(c, "caches", None) is not None:
                continue
            # Caches whose K/V rows carry auxiliary state (mlx-vlm's
            # qwen4_exp) opt out of conversion, as in the stock arms. A
            # class that declares kv_quant_unsupported sets the same flag
            # but still meets its own to_quantized, so a refusal there
            # stays loud.
            if (getattr(c, "preserve_auxiliary_kv_state", False)
                    and not getattr(c, "kv_quant_unsupported", False)):
                continue
            if hasattr(c, "to_quantized") and c.offset >= quantized_kv_start:
                prompt_cache[e] = c.to_quantized(group_size=group, bits=bits)

    setattr(lm_gen, "maybe_quantize_kv_cache", safe_maybe_quantize)
    setattr(lm_gen, "_kq_safe_kv_quant", True)
    # No fallback: without the rebind, stock KV quantization corrupts
    # rotating/pooling caches on the VLM serve path.
    # importlib, not `import mlx_vlm.generate as ...`: the mlx_vlm package
    # exports a `generate` function that shadows the submodule attribute.
    vlm_generate = importlib.import_module("gmlx._vendor.mlx_vlm.generate")
    vlm_common = importlib.import_module("gmlx._vendor.mlx_vlm.generate.common")

    # The stock wrapper inlines its affine tail, without the rotating
    # exclusion. The AR engine resolves "maybe_quantize_kv_cache" from the
    # mlx_vlm.generate package at call time (_generate_module_override), so
    # publish a wrapper there that keeps the stock turboquant arm and routes
    # the affine tail through the safe path.
    stock = getattr(vlm_common, "maybe_quantize_kv_cache", None)
    turbo_on = getattr(vlm_common, "turboquant_enabled", None)
    if stock is None:
        raise RuntimeError(
            "the copied mlx_vlm.generate.common has no "
            "maybe_quantize_kv_cache; see gmlx.upstream.claims")

    def safe_vlm_maybe_quantize(prompt_cache, quantized_kv_start,
                                kv_group_size, kv_bits, **kwargs):
        if kv_bits is None:
            return
        scheme = kwargs.get(
            "kv_quant_scheme",
            getattr(vlm_common, "DEFAULT_KV_QUANT_SCHEME", None))
        if scheme == "kvarn":
            # kvarn converts at cache construction (kvarn_serve); the
            # mid-stream affine pass must never touch a kvarn-scheme
            # stack, converted or (declined) fp16.
            return
        if turbo_on is not None and turbo_on(kv_bits, scheme):
            return stock(prompt_cache, quantized_kv_start, kv_group_size,
                         kv_bits, **kwargs)
        return safe_maybe_quantize(
            prompt_cache, quantized_kv_start, kv_group_size, kv_bits)

    setattr(vlm_generate, "maybe_quantize_kv_cache", safe_vlm_maybe_quantize)
    setattr(vlm_common, "maybe_quantize_kv_cache", safe_vlm_maybe_quantize)


def model_has_pools(model) -> bool:
    """True if the model's cache stack contains a DS4PoolingCache.

    Walks ``make_cache()`` once and memoizes on the model, so the pooled
    seams can gate without paying a cache build per call.
    """
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    cached = getattr(model, "_kq_has_pools", None)
    if cached is not None:
        return cached
    make = getattr(model, "make_cache", None)
    found = False
    if callable(make):
        try:
            stack = list(model.make_cache() or [])
        except Exception:
            stack = []
        while stack:
            c = stack.pop()
            subs = getattr(c, "caches", None)
            if subs is not None:
                stack.extend(subs)
            elif isinstance(c, DS4PoolingCache):
                found = True
                break
    try:
        model._kq_has_pools = found
    except Exception:  # noqa: S110 - memo stamp; recomputed when the model forbids ad-hoc attrs
        pass
    return found


def _members(caches):
    """Every cache of ``caches``, through CacheList and tuple members."""
    stack = list(caches or [])
    while stack:
        c = stack.pop()
        subs = c if isinstance(c, (list, tuple)) else getattr(c, "caches", None)
        if subs is not None:
            stack.extend(subs)
        else:
            yield c


def _member_refuses(c) -> bool:
    """True if mlx-vlm's batch constructor has no batch form for ``c``.

    Mirrors ``to_batch_cache`` in ``ar._make_cache``: a member with a
    ``to_batch``, on its class or on the instance, batches unless that is
    ``refusals.refuse_batch``; a RotatingKVCache batches unless it keeps
    tokens; any other member batches only on one of the constructor's arms.
    """
    from gmlx.cache import kv_cache as kc
    from gmlx.cache.refusals import keeps_own_rows

    if getattr(c, "to_batch", None) is not None:
        return keeps_own_rows(c)
    if isinstance(c, kc.CacheList):
        return refuses_prompt_batch(c.caches)
    if isinstance(c, tuple):
        return refuses_prompt_batch(c)
    if isinstance(c, kc.RotatingKVCache):
        return (getattr(c, "keep", 0) or 0) > 0
    return not isinstance(c, (kc.KVCache, kc.ChunkedKVCache, kc.SimpleKVCache,
                              kc.ArraysCache, kc.PoolingCache))


def refuses_prompt_batch(caches) -> bool:
    """True if a prompt batch of more than one row cannot hold ``caches``.

    ``caches`` is a cache stack (a model's ``make_cache()``) or any list of
    cache entries; a CacheList or tuple entry is read through its members.
    A stack refuses when any member has no batch form in mlx-vlm's batch
    constructor: the classes that take ``to_batch`` from
    ``gmlx.cache.refusals`` (MSAKVCache, HyV4KVCache and their subclasses,
    DS4PoolingCache unless constructed with ``batch_prefill=True``,
    a QSAKVCache with ``dense_lift``, the fp16 holds of the KV policy),
    and a RotatingKVCache that keeps tokens. Such a stack prefills one row
    at a time; each class's ``merge`` still joins the rows into the decode
    batch. Nothing is built or changed, so live caches are safe to pass.
    """
    return any(_member_refuses(c) for c in caches)


def prefills_one_row(caches) -> bool:
    """True if a prompt batch over ``caches``, one model's cache list,
    must hold one row. A remote segment's stand-in answers for its
    follower's caches, as the follower found them at the segment's LOAD
    with this same function (``one_row_prefill``); the caches here answer
    by :func:`refuses_prompt_batch`. A stand-in's own ``to_batch`` builds
    its batch form, so that walk passes it."""
    caches = list(caches or [])
    if any(getattr(c, "one_row_prefill", False) is True
           for c in _members(caches) if getattr(c, "cluster_remote", False)):
        return True
    return refuses_prompt_batch(caches)


def model_prefills_one_row(model) -> bool:
    """:func:`prefills_one_row` on the model's ``make_cache()``, memoized
    on the model. A model without ``make_cache`` gets BatchKVCache layers
    from the constructor, and a stack that cannot be built gates nothing
    and is built again when the next batch engine is made."""
    cached = getattr(model, "_kq_one_row_prompts", None)
    if cached is not None:
        return cached
    make = getattr(model, "make_cache", None)
    found = False
    if callable(make):
        try:
            found = prefills_one_row(make() or [])
        except Exception:
            _log.warning("prompt batch gate: make_cache failed; prompt "
                         "batches keep their width", exc_info=True)
            return False
    try:
        model._kq_one_row_prompts = found
    except Exception:  # noqa: S110 - memo stamp; recomputed when the model forbids ad-hoc attrs
        pass
    return found


def install_pooled_prefill_batch_gate() -> None:
    """Form prompt batches one row at a time on a model whose cache stack
    refuses them (``refuses_prompt_batch``).

    The batch constructor raises for such a stack, so a multi-row prompt batch,
    which requests admitted together form, fails every request in flight.
    Upstream's single-row fast path sidesteps the conversion entirely (it
    builds the model's own scalar caches), and the decode side joins those
    through each class's ``merge``: ``_extend_cache`` promotes a cache that has
    ``merge`` and no ``left_padding`` (DS4PoolingCache into
    DS4BatchPoolingCache, QSAKVCache into BatchQSAKVCache, the KVCache
    subclasses into BatchKVCache). So capping prompt batches at one row yields
    serial prefill with batched decode, which is where batching pays anyway:
    B>1 prefill is not a throughput win at depth (gemma-31b 2x27k measured 130s
    batched vs 120s serialized). Groups of short-lived rows go to one row too.

    Same lever the ckpt tier already pulls in spec_engine, applied for a
    different reason. The question is :func:`model_prefills_one_row`, so a
    split model counts the layers on its followers as well.
    Idempotent. Kill switch: GMLX_POOLED_PREFILL_B1=0.
    """
    import os

    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    if wrapped_with(BatchGenerator.__init__, "_kq_pooled_prefill_b1"):
        return
    if os.environ.get("GMLX_POOLED_PREFILL_B1", "1") == "0":
        return

    _orig_init = BatchGenerator.__init__

    def _gated_init(self, model, processor, **kwargs):
        _orig_init(self, model, processor, **kwargs)
        try:
            if model_prefills_one_row(model):
                self._kq_short_group_width = 1
                if self.prefill_batch_size != 1:
                    self.prefill_batch_size = 1
        except Exception:
            _log.warning("prompt batch gate failed; continuing",
                         exc_info=True)

    _gated_init.__dict__["_kq_pooled_prefill_b1"] = True
    BatchGenerator.__init__ = link(_gated_init, _orig_init)


def _is_batched_cache(c) -> bool:
    """True if ``c`` already holds batch rows.

    Batch caches carry ``left_padding``; their scalar counterparts do not.
    A CacheList carries nothing of its own, so ask its members. An
    ArraysCache carries ``left_padding`` in either form, so it answers only
    for a list of nothing else. Another Mac's layers join on that Mac,
    whose extend takes a single row as well, so they pass unmerged, as
    stock's test passes them.
    """
    subs = getattr(c, "caches", None)
    if subs is not None:
        from .kv_cache import ArraysCache

        keyed = [s for s in subs if not isinstance(s, ArraysCache)]
        return any(_is_batched_cache(s) for s in keyed or subs)
    if getattr(c, "cluster_remote", False):
        return True
    return hasattr(c, "left_padding")


def _kvarn_batch_merge(c):
    """The batch merge for a single-stream kvarn cache, or None.

    Kvarn keeps merge on the batch class alone, so a scalar
    KVarNKVCache -- which the ckpt tier installs into a B=1 batch --
    answers no to the ``type(c).merge`` probe and reaches ``extend``
    unlifted. A second concurrent request then kills every row in
    flight with AttributeError. The rotating subclass is excluded by
    exact type, as the merge itself is.
    """
    try:
        from .kvarn_cache import BatchKVarNKVCache, KVarNKVCache
    except Exception:
        return None
    return BatchKVarNKVCache.merge if type(c) is KVarNKVCache else None


def install_batched_cachelist_admission() -> None:
    """Stop re-merging an already-batched CacheList on admission.

    ``_extend_cache`` lifts a scalar cache into a batch one when it has a
    ``merge`` and no ``left_padding``. A CacheList defines neither, so a
    decode batch whose entries are CacheLists (deepseek-v4: rotating window
    plus two pools per layer) looks scalar on every admission and gets
    merged a second time. The second merge reaches
    ``BatchRotatingKVCache.merge``, which calls ``c._temporal_order(c.keys)``
    -- the scalar signature -- against rows that are already batch caches,
    and every request in flight dies with a TypeError.

    Replace the promotion test with one that looks through CacheLists.
    Faithful to the original otherwise: same merge, same in-place extend,
    same short-circuits. Idempotent. Kill switch:
    GMLX_BATCHED_CACHELIST_ADMISSION=0.
    """
    import os

    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    if wrapped_with(_ar._extend_cache, "_kq_batched_cachelist"):
        return
    if os.environ.get("GMLX_BATCHED_CACHELIST_ADMISSION", "1") == "0":
        return

    def _promote(c):
        if _is_batched_cache(c):
            return c
        merge = getattr(type(c), "merge", None) or _kvarn_batch_merge(c)
        if merge is not None:
            return merge([c])
        from .kv_cache import BatchQuantizedKVCache, QuantizedKVCache

        if type(c) is QuantizedKVCache:
            import mlx.core as mx

            b = BatchQuantizedKVCache(
                [0], group_size=int(c.group_size), bits=int(c.bits)
            )
            if c.keys is not None and int(c.offset) > 0:
                b.keys = c.keys
                b.values = c.values
                b._idx = int(c.offset)
                b.offset = mx.array([int(c.offset)])
            return b
        return c

    def _extend_cache(cache_a, cache_b):
        if not cache_a:
            return cache_b
        if not cache_b:
            return cache_a
        # Imported here: a function this one closes over counts as a
        # wrapper of the name it replaces (gmlx.upstream.claims).
        from gmlx._vendor.mlx_vlm.generate.ar import _collect_no_copy_eval

        from .kv_append import eval_cache
        from .kv_cache import release_prompt_cache

        extended = []
        # Pooled ArraysCache and row-list caches do not allocate temporary
        # whole-layer copies; evaluate them in one batch instead of syncing
        # once per layer.
        batched_eval = []
        replaced = []
        ingested_b = None
        if any(
            (
                (
                    getattr(ca, "is_paged_batch", False)
                    or getattr(ca, "is_paged", False)
                )
                and not getattr(ca, "_dense_fallback", False)
            )
            and not (
                (
                    getattr(cb, "is_paged_batch", False)
                    or getattr(cb, "is_paged", False)
                )
                and not getattr(cb, "_dense_fallback", False)
            )
            for ca, cb in zip(cache_a, cache_b)
        ):
            from .paged_kv import ingest_dense_stack_for_paged_batch

            ingested_b = ingest_dense_stack_for_paged_batch(
                list(cache_a), list(cache_b)
            )
        src_b = ingested_b if ingested_b is not None else cache_b
        from gmlx.cache.kv_cache import _collect_cache_ids

        orig_a_ids: set[int] = set()
        _collect_cache_ids(cache_a, orig_a_ids)
        mutated_a: list[tuple[Any, int | None, bool, Any]] = []

        def _is_unallocated_arrays_cache(c_obj: Any) -> bool:
            arrs = getattr(c_obj, "cache", None)
            return (
                isinstance(arrs, list)
                and getattr(c_obj, "_slots", None) is None
                and all(x is None for x in arrs)
                and getattr(c_obj, "_left_padding", None) is None
                and getattr(c_obj, "_lengths", None) is None
            )

        def _leaf_batch_width(c_obj: Any) -> int | None:
            rows_c = getattr(c_obj, "rows", None)
            if isinstance(rows_c, (list, tuple)):
                return len(rows_c)
            if not getattr(c_obj, "_dense_fallback", False):
                leases_c = getattr(c_obj, "leases", None)
                if isinstance(leases_c, (list, tuple)):
                    return len(leases_c)
            ends_c = getattr(c_obj, "ends", None)
            if isinstance(ends_c, (list, tuple)):
                return len(ends_c)
            if _is_unallocated_arrays_cache(c_obj):
                return None
            bs_c = getattr(c_obj, "batch_size", None)
            if isinstance(bs_c, int):
                return bs_c
            return None

        def _record_mutated_targets(c_obj: Any, sync_owner: Any = None) -> None:
            caches_c = getattr(c_obj, "caches", None)
            if isinstance(caches_c, (list, tuple)):
                for sub in caches_c:
                    _record_mutated_targets(sub)
                return
            mutated_a.append(
                (
                    c_obj,
                    _leaf_batch_width(c_obj),
                    _is_unallocated_arrays_cache(c_obj),
                    sync_owner,
                )
            )

        def _collect_added_objs(c_obj: Any, prev_b: int, out: list[Any]) -> None:
            rows_m = getattr(c_obj, "rows", None)
            if isinstance(rows_m, (list, tuple)):
                out.extend(rows_m[prev_b:])
            if not getattr(c_obj, "_dense_fallback", False):
                leases_m = getattr(c_obj, "leases", None)
                if isinstance(leases_m, (list, tuple)):
                    out.extend(leases_m[prev_b:])

        try:
            for ca_in, cb_in, cb_orig in zip(cache_a, src_b, cache_b):
                ca_orig = ca_in
                ca: Any = _promote(ca_in)
                cb: Any = _promote(cb_in)
                ca_paged = getattr(ca, "is_paged_batch", False) and not getattr(
                    ca, "_dense_fallback", False
                )
                cb_paged = getattr(cb, "is_paged_batch", False) and not getattr(
                    cb, "_dense_fallback", False
                )
                if ca_paged != cb_paged:
                    if ca_paged:
                        to_dense = getattr(ca, "to_dense_batch", None)
                        if callable(to_dense):
                            ca = to_dense()
                    if cb_paged:
                        to_dense = getattr(cb, "to_dense_batch", None)
                        if callable(to_dense):
                            cb = to_dense()
                if not (ca_paged and cb_paged):
                    if getattr(ca, "is_paged_batch", False) and getattr(
                        ca, "_dense_fallback", False
                    ):
                        to_dense = getattr(ca, "to_dense_batch", None)
                        if callable(to_dense):
                            ca = to_dense()
                    if getattr(cb, "is_paged_batch", False) and getattr(
                        cb, "_dense_fallback", False
                    ):
                        to_dense = getattr(cb, "to_dense_batch", None)
                        if callable(to_dense):
                            cb = to_dense()
                extended.append(ca)
                if ca is ca_orig:
                    _record_mutated_targets(ca)
                elif ca is getattr(ca_orig, "_dense", None):
                    _record_mutated_targets(ca, sync_owner=ca_orig)
                ca.extend(cb)
                if not _collect_no_copy_eval(ca, batched_eval):
                    eval_cache(ca)
                if ca_orig is not ca:
                    replaced.append(ca_orig)
                if cb_orig is not ca:
                    replaced.append(cb_orig)
                if cb_in is not cb_orig and cb_in is not cb and cb_in is not ca:
                    replaced.append(cb_in)
                if cb is not cb_orig and cb is not ca:
                    replaced.append(cb)
            if batched_eval:
                from gmlx.eval_guard import guard

                guard.eval(
                    batched_eval, site="extend-cache-batched", owner="owned"
                )
        except BaseException:
            for ca_m, prev_b, was_unalloc_arr, sync_owner in mutated_a:
                if was_unalloc_arr:
                    if not _is_unallocated_arrays_cache(ca_m):
                        ca_m.state = [None] * len(ca_m.cache)
                        ca_m.left_padding = None
                        ca_m.lengths = None
                    continue
                cur_b = _leaf_batch_width(ca_m)
                if prev_b is not None and cur_b is not None and cur_b > prev_b:
                    added_objs: list[Any] = []
                    _collect_added_objs(ca_m, prev_b, added_objs)
                    filt = getattr(ca_m, "filter", None)
                    if callable(filt):
                        import mlx.core as mx

                        try:
                            filt(mx.array(list(range(prev_b)), dtype=mx.int32))
                        except Exception:  # noqa: S110 - best-effort rollback on extend unwind
                            pass
                    if sync_owner is not None and hasattr(
                        sync_owner, "_sync_batch_from_dense"
                    ):
                        sync_owner._sync_batch_from_dense()
                    if added_objs:
                        release_prompt_cache(added_objs, _seen=set(orig_a_ids))
            if extended:
                release_prompt_cache(extended, _seen=set(orig_a_ids))
            if ingested_b is not None:
                release_prompt_cache(ingested_b, _seen=set(orig_a_ids))
            raise
        if replaced:
            release_prompt_cache(replaced, exclude=extended)
        return extended

    _extend_cache.__dict__["_kq_batched_cachelist"] = True
    _ar._extend_cache = _extend_cache


def install_pooled_prompt_kv_quant() -> None:
    """Honor serve kv_bits on pooling-cache models at prompt-batch build.

    With kv_bits set, ``PromptProcessingBatch.__init__`` routes every cache
    through ``_make_cache``/``to_batch_cache``, which has no pooled arm: one
    request on a pooling-cache model (deepseek-v4) raises before prefill.
    Mirror the CLI ``generate()`` intercept instead: drop kv_bits from the
    stock init (a single cold row then builds the model's own
    single-sequence caches) and arm packed at-rest pooled storage on the
    result. Batched rows and MTP spec caches keep stock behavior (fp16
    pools) with a one-shot note; non-pooling models are untouched.
    Idempotent. Kill switch: GMLX_POOLED_KV_QUANT=0.
    """
    import os

    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    ppb = _ar.PromptProcessingBatch
    if getattr(ppb, "_kq_pooled_prompt_kv", False):
        return
    if os.environ.get("GMLX_POOLED_KV_QUANT", "1") == "0":
        return

    _has_pools = model_has_pools

    _orig_init = ppb.__init__
    _noted = [False]
    _skipped = [False]

    def _skip_note(msg, *fmt):
        if not _skipped[0]:
            _skipped[0] = True
            _log.warning(msg, *fmt)

    def _pooled_init(self, *args, **kwargs):
        bits = kwargs.get("kv_bits")
        model = kwargs.get("model") or (args[0] if args else None)
        if bits is None or model is None or not _has_pools(model):
            return _orig_init(self, *args, **kwargs)
        _orig_init(self, *args, **dict(kwargs, kv_bits=None))
        rows = kwargs.get("input_ids") or (args[2] if len(args) > 2 else ())
        if len(rows) != 1 or kwargs.get("draft_kind") is not None:
            _skip_note(
                "kv_bits on a pooling-cache model: packed pools are B=1 "
                "baseline only; this batch keeps fp16 pools")
            return
        from gmlx.cache.kv_policy import (arm_stack, kv_line,
                                          resolve_kv_quant_policy)

        group = int(kwargs.get("kv_group_size") or 64)
        scheme = kwargs.get("kv_quant_scheme")
        shape = {}
        if scheme == "kvarn":
            # The load-time verdict declines by model shape (MLA, head
            # dim); the pooled path must not pack what it declined.
            from gmlx.cache.kvarn_cache import kvarn_unsupported

            shape["scheme_reason"] = kvarn_unsupported(model)
        # The batch was built with kv_bits stripped, so only pooled
        # packing engages. Failures degrade to fp16 pools, never a
        # failed request. The scheme rides along so a kvarn boot reports
        # its own width and never prints an affine engagement line.
        try:
            policy = resolve_kv_quant_policy(
                self.prompt_cache, kv_bits=bits, kv_group_size=group,
                quantized_kv_start=0, can_quantize_kv=False, scheme=scheme,
                no_kv_reason="pooled path packs pools only; KV stays fp16",
                **shape)
            if policy.verdict not in ("full", "partial"):
                _skip_note("kv_bits=%s: %s; pools stay fp16", bits,
                           policy.reason)
                return
            arm_stack(self.prompt_cache, policy, hold=False)
        except Exception:
            _log.warning("kv_bits=%s: pooled arming failed; pools stay "
                         "fp16", bits, exc_info=True)
            return
        if not _noted[0]:
            _noted[0] = True
            print(kv_line(None, policy), flush=True)

    ppb.__init__ = link(_pooled_init, _orig_init)
    setattr(ppb, "_kq_pooled_prompt_kv", True)
