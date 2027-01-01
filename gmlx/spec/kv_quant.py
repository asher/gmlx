"""Speculative KV quantization: lift helpers and the install block.

Split out of ``gmlx.spec.engine``.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import mlx.core as mx

from gmlx.spec.engine import _debug_note, install_owned_b1_spec_cache
from gmlx.upstream.patching import wrapped_with

_log = logging.getLogger(__name__)


def dequantize_lift_cache(c):
    """Dequantize a B=1 QuantizedKVCache into a one-row BatchKVCache.

    QuantizedKVCache has no merge, and the B>1 MTP arm runs fp16 KV
    anyway, so the lift performs the same conversion the batch-build
    swap does, at preemption or injection time, as a one-off O(depth)
    copy. Without this every kv-bits MTP preemption declined into a
    drain-wait and queued rows stalled behind the live generation."""
    from gmlx.cache.kv_cache import BatchKVCache
    from gmlx.cache.paged_base import copy_template_flags

    lifted = copy_template_flags(BatchKVCache([0]), c)
    if c.offset:
        lifted.update_and_fetch(*_dequantized_kv(c))
    if getattr(c, "is_paged", False):
        attach = getattr(c, "_attach_pending_deps_to_dense", None)
        if callable(attach):
            attach(lifted, eval_now=False)
        if lifted.keys is not None and lifted.values is not None:
            mx.async_eval(lifted.keys, lifted.values)
    stamp = getattr(c, "_gmlx_cascade", None)
    if stamp is not None:
        setattr(lifted, "_gmlx_cascade", stamp)
    if getattr(c, "_kq_force_dense", False):
        setattr(lifted, "_kq_force_dense", True)
    return lifted


def _dequantized_kv(c, length=None):
    """Float keys and values of a non-empty affine cache: a B=1
    QuantizedKVCache up to its offset, or a batch one up to ``length``."""
    L = c.offset if length is None else length
    keys = mx.dequantize(
        *(mx.contiguous(t[..., :L, :]) for t in c.keys),
        group_size=c.group_size, bits=c.bits)
    values = mx.dequantize(
        *(mx.contiguous(t[..., :L, :]) for t in c.values),
        group_size=c.group_size, bits=c.bits)
    return keys, values


def _dequantized_batch(c):
    """A BatchQuantizedKVCache as a BatchKVCache with the same rows,
    padding and write index."""
    from gmlx.cache.kv_cache import BatchKVCache
    from gmlx.cache.paged_base import copy_template_flags

    out = copy_template_flags(
        BatchKVCache([0] * int(c.left_padding.shape[0])), c
    )
    out.left_padding = c.left_padding
    out.offset = c.offset
    out._right_padding = getattr(c, "_right_padding", None)
    if c.keys is not None and c._idx:
        out.keys, out.values = _dequantized_kv(c, c._idx)
        out._idx = c._idx
    stamp = getattr(c, "_gmlx_cascade", None)
    if stamp is not None:
        setattr(out, "_gmlx_cascade", stamp)
    return out


def dequantize_exact_row(row):
    """A warm cache stack with its affine layers as float caches.

    A single-row exact entry recovers QuantizedKVCache to KVCache, and a
    merged warm batch recovers BatchQuantizedKVCache to BatchKVCache.
    CacheList members recover too, and other layers, kvarn ones
    included, pass through. The stock warm merge keeps a packed row
    packed, and stock admission packs to the generator's kv_bits, so
    both MTP warm paths run this when live batches keep float KV (MTP
    under uniform KV_BITS), whose B=1 round stores packed rows."""
    from gmlx.cache.kv_cache import (
        BatchQuantizedKVCache,
        CacheList,
        KVCache,
        QuantizedKVCache,
    )

    quant_lease_ids: set[int] = set()

    def _collect_quant_leases(entry):
        if isinstance(entry, CacheList):
            for m in entry.caches:
                _collect_quant_leases(m)
            return
        if getattr(entry, "is_paged_quant", False):
            if getattr(entry, "is_paged_batch", False):
                for r in getattr(entry, "rows", ()):
                    ls = getattr(r, "_lease", None)
                    if ls is not None:
                        quant_lease_ids.add(id(ls))
            else:
                ls = getattr(entry, "_lease", None)
                if ls is not None:
                    quant_lease_ids.add(id(ls))

    for c in row:
        _collect_quant_leases(c)

    def recover(c):
        from gmlx.cache.paged_base import copy_template_flags

        if isinstance(c, QuantizedKVCache):
            out = copy_template_flags(KVCache(), c)
            if c.offset:
                out.update_and_fetch(*_dequantized_kv(c))
            if getattr(c, "is_paged", False):
                attach = getattr(c, "_attach_pending_deps_to_dense", None)
                if callable(attach):
                    attach(out, eval_now=False)
                if out.keys is not None and out.values is not None:
                    mx.async_eval(out.keys, out.values)
            stamp = getattr(c, "_gmlx_cascade", None)
            if stamp is not None:
                setattr(out, "_gmlx_cascade", stamp)
            return out
        if (
            quant_lease_ids
            and getattr(c, "is_paged", False)
            and not getattr(c, "is_paged_batch", False)
            and id(getattr(c, "_lease", None)) in quant_lease_ids
            and hasattr(c, "_detached_dense_copy")
        ):
            return c._detached_dense_copy()
        if getattr(c, "is_paged_quant", False) and getattr(
            c, "is_paged_batch", False
        ):
            out = _dequantized_batch(c.to_dense_batch())
            attach = getattr(c, "_attach_pending_deps_to_dense", None)
            if callable(attach):
                attach(out, eval_now=False)
            if out.keys is not None and out.values is not None:
                mx.async_eval(out.keys, out.values)
            return out
        if (
            quant_lease_ids
            and getattr(c, "is_paged_batch", False)
            and hasattr(c, "to_dense_batch")
            and any(
                id(getattr(r, "_lease", None)) in quant_lease_ids
                for r in getattr(c, "rows", ())
            )
        ):
            return c.to_dense_batch()
        if isinstance(c, BatchQuantizedKVCache):
            return _dequantized_batch(c)
        if isinstance(c, CacheList):
            members = tuple(recover(m) for m in c.caches)
            if any(m is not o for m, o in zip(members, c.caches)):
                rebuilt = copy_template_flags(type(c)(*members), c)
                stamp = getattr(c, "_gmlx_cascade", None)
                if stamp is not None:
                    setattr(rebuilt, "_gmlx_cascade", stamp)
                return rebuilt
        return c

    return [recover(c) for c in row]


def kvarn_lift_cache(c):
    """Recover a B=1 KVarNKVCache into a one-row fp16 BatchKVCache, the
    lift for an mlx-kquant without per-row ends (the batched arm then
    runs fp16 KV).

    The kvarn twin of dequantize_lift_cache: materialize() returns
    rotated-domain K/V, which stock SDPA would attend with an un-rotated
    query -- no crash, just wrong logits on every preempted row.
    _raw_single is the original-domain accessor."""
    from gmlx.cache.kv_cache import BatchKVCache
    from gmlx.cache.paged_base import copy_template_flags

    lifted = copy_template_flags(BatchKVCache([0]), c)
    if c.offset:
        keys, values = c._raw_single()
        lifted.update_and_fetch(keys, values)
    if getattr(c, "is_paged", False):
        attach = getattr(c, "_attach_pending_deps_to_dense", None)
        if callable(attach):
            attach(lifted, eval_now=False)
        if lifted.keys is not None and lifted.values is not None:
            mx.async_eval(lifted.keys, lifted.values)
    stamp = getattr(c, "_gmlx_cascade", None)
    if stamp is not None:
        setattr(lifted, "_gmlx_cascade", stamp)
    if getattr(c, "_kq_force_dense", False):
        setattr(lifted, "_kq_force_dense", True)
    return lifted


def mtp_kv_decline(lm, *, owned_round: bool = True) -> str | None:
    """Why this MTP verify walk cannot run on packed KV, or None.

    The owned rounds roll back with trim, and affine packing is
    per-token along head_dim, so a trim is an offset move: they take the
    same layers serve takes. The two stock walks slice keys as raw
    arrays and cannot read a packed tuple back. An attention that cannot
    read a packed cache (MLA, sinks) declines on every path. Shared by
    serve, run and chat so the three cannot drift.
    """
    from gmlx.cache.kv_policy import attention_kv_decline

    reason = attention_kv_decline(lm)
    if reason is not None:
        return reason
    if not owned_round:
        return "GMLX_OWNED_ROUND=0 stock rounds have no KV quantization hook"
    return None


def lift_single_cache(c):
    """Promote a single-sequence cache to its batch class. An affine B=1
    cache recovers to a one-row fp16 BatchKVCache (the batched MTP arm
    runs fp16 KV under uniform). A kvarn B=1 cache becomes a one-row
    BatchKVarNKVCache, buffers and horizon adopted bit-exactly, when the
    installed mlx-kquant takes per-row ends, and recovers to fp16 rows
    otherwise. Everything else lifts through its class's merge. The
    cascade stamp rides along. One lift for the preempted host row and
    the injected rows, so the two cannot drift."""
    from gmlx.cache.kv_cache import QuantizedKVCache

    if isinstance(c, QuantizedKVCache):
        return dequantize_lift_cache(c)
    if getattr(c, "kv_quant_scheme", None) == "kvarn" and batch_liftable(c):
        from gmlx.cache.kvarn_sdpa import kvarn_row_ends_ok

        if not kvarn_row_ends_ok():
            return kvarn_lift_cache(c)
        if getattr(c, "is_paged_kvarn", False):
            from gmlx.cache.paged_kvarn import PagedBatchKVarNKVCache

            lifted = PagedBatchKVarNKVCache.merge([c])
        else:
            from gmlx.cache.kvarn_cache import BatchKVarNKVCache

            lifted = BatchKVarNKVCache.merge([c])
        stamp = getattr(c, "_gmlx_cascade", None)
        if stamp is not None:
            setattr(lifted, "_gmlx_cascade", stamp)
        if getattr(c, "_kq_force_dense", False):
            setattr(lifted, "_kq_force_dense", True)
        return lifted
    lifted = type(c).merge([c])
    stamp = getattr(c, "_gmlx_cascade", None)
    if stamp is not None:
        setattr(lifted, "_gmlx_cascade", stamp)
    if getattr(c, "_kq_force_dense", False):
        setattr(lifted, "_kq_force_dense", True)
    return lifted


def lift_host_cache_stack(caches) -> list:
    """Lift a host prompt_cache stack to batch caches while detaching any
    held-fp16 PagedKVCache sibling sharing a RowLease with a lifted
    PagedQuantizedKVCache so the uniform-pool lease releases immediately."""
    from gmlx.cache.kv_cache import BatchKVCache, CacheList
    from gmlx.upstream.cascade_sdpa import carry_stamp

    quant_lease_ids: set[int] = set()

    def _collect(entry):
        if isinstance(entry, CacheList):
            for m in entry.caches:
                _collect(m)
            return
        if (
            getattr(entry, "is_paged_quant", False)
            and not getattr(entry, "is_paged_batch", False)
            and getattr(entry, "_lease", None) is not None
        ):
            quant_lease_ids.add(id(entry._lease))

    for c in caches:
        _collect(c)

    def _lift_one(c):
        if isinstance(c, CacheList):
            if (
                c.caches
                and getattr(type(c.caches[0]), "merge_entries", None) is not None
            ):
                lifted = type(c).merge([c])
                carry_stamp(c, lifted)
                if getattr(c, "_kq_force_dense", False):
                    setattr(lifted, "_kq_force_dense", True)
                return lifted
            members = tuple(_lift_one(m) for m in c.caches)
            if any(m is not o for m, o in zip(members, c.caches)):
                from gmlx.cache.paged_base import copy_template_flags

                lifted = copy_template_flags(type(c)(*members), c)
                carry_stamp(c, lifted)
                if getattr(c, "_kq_force_dense", False):
                    setattr(lifted, "_kq_force_dense", True)
                return lifted
            return c
        if (
            quant_lease_ids
            and getattr(c, "is_paged", False)
            and not getattr(c, "is_paged_batch", False)
            and not getattr(c, "is_paged_quant", False)
            and id(getattr(c, "_lease", None)) in quant_lease_ids
            and hasattr(c, "_detached_dense_copy")
        ):
            from gmlx.cache.paged_base import copy_template_flags

            dc = c._detached_dense_copy()
            lifted = copy_template_flags(BatchKVCache.merge([dc]), c)
            carry_stamp(c, lifted)
            if getattr(c, "_kq_force_dense", False):
                setattr(lifted, "_kq_force_dense", True)
            return lifted
        if hasattr(c, "filter") and hasattr(c, "extend"):
            return c
        return lift_single_cache(c)

    return [_lift_one(c) for c in caches]


def batch_liftable(c) -> bool:
    """Whether lift_host_cache_stack can promote this cache to a batch class.

    The preemption and pre-start-compaction gates must agree with it: a
    scheme it can lift but they refuse declines into the drain-wait, and
    one they admit but it cannot lift raises mid-rebuild.
    """
    if hasattr(c, "filter") and hasattr(c, "extend"):
        return True
    if getattr(c, "kv_quant_scheme", None) == "kvarn":
        from gmlx.cache.kvarn_cache import KVarNRotatingKVCache

        # The rotating subclass counts evicted tokens in offset that its
        # buffers no longer hold: kvarn_lift_cache would misplace rows.
        return not isinstance(c, KVarNRotatingKVCache)
    from gmlx.cache.kv_cache import QuantizedKVCache

    return isinstance(c, QuantizedKVCache) or hasattr(type(c), "merge")

_SPEC_KV_QUANT_FLAG = "_kq_gguf_spec_kv_quant"
_SPEC_KV_QUANT_WIDTHS = (2, 3, 4, 6, 8)  # mx.quantize affine widths


def _spec_kv_quant_params() -> dict[str, Any] | None:
    """resolve_kv_quant_policy kwargs for the KV quantization serve's env
    asks the trimmable B=1 single-stream cache to honor, else None.
    Fractional widths and unknown schemes have no such cache; kvarn
    engages on the scheme alone (widths default like the CLI's)."""
    if os.environ.get("GMLX_SPEC_KV_QUANT", "1") == "0":
        return None
    scheme = os.environ.get("KV_QUANT_SCHEME", "uniform")
    raw = os.environ.get("KV_BITS", "")
    if scheme == "auto":
        # The pick is per model, so only the load's stamp can tell.
        return None
    if scheme == "kvarn":
        from gmlx.cache.kvarn_cache import kvarn_widths, parse_tail_tokens

        try:
            bits = int(raw) if raw else None
            tail = parse_tail_tokens(os.environ.get("KV_TAIL_TOKENS"))
        except ValueError:
            _log.warning(
                "KV_BITS/KV_TAIL_TOKENS malformed under scheme kvarn; "
                "B=1 MTP target KV stays fp16"
            )
            return None
        k_bits, v_bits = kvarn_widths(bits)
        return dict(scheme="kvarn", kv_bits=k_bits, value_bits=v_bits,
                    tail_tokens=tail)
    if not raw:
        return None
    try:
        bits = float(raw)
    except ValueError:
        return None
    if bits <= 0:
        return None
    if (
        scheme != "uniform"
        or bits != int(bits)
        or int(bits) not in _SPEC_KV_QUANT_WIDTHS
    ):
        _log.warning(
            "KV_BITS=%s scheme=%s: no trimmable single-stream cache; "
            "B=1 MTP target KV stays fp16",
            raw,
            scheme,
        )
        return None
    return dict(scheme="uniform", kv_bits=int(bits),
                kv_group_size=int(os.environ.get("KV_GROUP_SIZE", "64")))


def _stamped_spec_params(lm) -> dict[str, Any] | None:
    """resolve_kv_quant_policy kwargs from the KV policy residency stamped
    on this model at load, None when nothing is stamped. Per-model env
    windows are closed by request time, so the stamp rules the boot env;
    a stamp that quantizes nothing (off, dropped, error) yields {} (stay
    fp16)."""
    from gmlx.cache.kvarn_serve import stamped_single_policy

    single = stamped_single_policy(lm)
    if single is None:
        return None
    bits = getattr(single, "bits", None)
    if not bits or getattr(single, "verdict", None) not in ("full", "partial"):
        return {}
    if getattr(single, "scheme", None) == "kvarn":
        from gmlx.cache.kvarn_cache import KVARN_DEFAULT_TAIL

        tail = single.tail_tokens
        return dict(scheme="kvarn", kv_bits=int(bits),
                    value_bits=int(single.value_bits or bits),
                    tail_tokens=(KVARN_DEFAULT_TAIL if tail is None
                                 else int(tail)))
    if int(bits) != bits or int(bits) not in _SPEC_KV_QUANT_WIDTHS:
        return {}
    return dict(scheme="uniform", kv_bits=int(bits),
                kv_group_size=int(single.group_size))


def _spec_target_holders(lm) -> tuple:
    """The spec target and the language model it may wrap: serve hands
    the cache builder an MTPTextTarget, the CLI the bare model. Every
    probe on the target reads both."""
    inner = getattr(lm, "language_model", None)
    return (lm,) if inner is None or inner is lm else (lm, inner)


def _mtp_reads_kv_back(lm) -> bool:
    """True when the target's verify route re-reads K/V from the prompt
    cache (spec_helpers._mtp_shared_kv_from_prompt_cache): it computes
    logits from hidden but owns no verify hook, so the walk rebuilds the
    drafter's shared K/V from cache state -- raw arrays kvarn records
    cannot supply."""
    return any(
        callable(getattr(h, "speculative_logits_from_hidden", None))
        and not callable(getattr(h, "speculative_verify_hidden", None))
        and not callable(getattr(h, "speculative_verify_logits", None))
        for h in _spec_target_holders(lm)
    )


def _harden_spec_target(lm) -> None:
    """harden_mtp_rollback on every holder of the target's rollback."""
    from gmlx.gen.generation import harden_mtp_rollback

    for h in _spec_target_holders(lm):
        harden_mtp_rollback(h)


def _kvarn_spec_reason(lm):
    """The kvarn declines the shared policy cannot see: the target's own
    verify contract. Both MTP arms (B=1 and batched) check it."""
    from gmlx.cache.kvarn_cache import kvarn_unsupported

    reason = kvarn_unsupported(lm)
    if reason is None and _mtp_reads_kv_back(lm):
        reason = (
            "the target's verify path reads shared K/V back "
            "from the cache (kvarn records are not raw K/V)"
        )
    return reason


def _kvarn_batch_spec_cache(lm, caches, left_padding, params, *, kv_pool=None):
    """Convert a B>1 MTP target stack to kvarn batch rows when the batched
    arm is engaged, in place; None when it declines (the caller keeps the
    fp16 batch stack). The B=1 declines apply: an ineligible model, a
    target that reads K/V back, a sliding-window stack, and the policy's
    own drop when mlx-kquant lacks per-row ends. The verify block is not
    knowable here; batch formation clamps it to the kernels' width."""
    from gmlx.cache.kv_policy import kv_line, note_once
    from gmlx.cache.kvarn_cache import (KVARN_DEFAULT_TAIL,
                                        kvarn_mtp_window_decline)
    from gmlx.cache.kvarn_serve import (kvarn_batch_policy,
                                        kvarn_convert_batch_stack)

    def decline(reason):
        if note_once(lm, "spec-kv-kvarn-batched"):
            _log.warning(
                "kvarn dropped on the batched MTP path: %s; the batch KV "
                "stays unquantized", reason)
        return None

    reason = kvarn_mtp_window_decline(caches) or _kvarn_spec_reason(lm)
    if reason is not None:
        return decline(reason)
    k_bits = int(params["kv_bits"])
    v_bits = int(params.get("value_bits") or k_bits)
    tail = params.get("tail_tokens")
    tail = KVARN_DEFAULT_TAIL if tail is None else int(tail)
    policy = kvarn_batch_policy(lm, caches, k_bits, v_bits, tail,
                                mode="batched", mtp=True)
    if policy.verdict not in ("full", "partial"):
        return decline(policy.reason)
    n = kvarn_convert_batch_stack(
        caches,
        policy,
        left_padding,
        k_bits,
        v_bits,
        tail,
        kv_pool=kv_pool,
        model=lm,
    )
    if not n:
        return decline("no plain KV-cache layers in this arch's stack")
    _harden_spec_target(lm)
    if note_once(lm, "spec-kv-batched"):
        _log.info("%s", kv_line("MTP spec path (batched)", policy))
    return caches


def install_spec_kv_quant() -> None:
    """Honor KV_BITS on the B=1 MTP serve path.

    The owned B=1 MTP prompt cache (``install_owned_b1_spec_cache``) is
    plain fp16 single-stream caches for ``draft_kind == "mtp",
    batch_size == 1``, with no kv_bits: ``BatchQuantizedKVCache`` cannot
    trim, and MTP rollback must trim the target. The single-stream ``QuantizedKVCache`` can trim --
    packing is per-token along head_dim, so trim is an offset move -- and
    the model rollback already goes through ``is_trimmable()``/``trim()``.
    The shared KV policy picks the layers: growing KV converts at
    construction (empty, so conversion is free), quantizable pools pack
    at rest, and windows, recurrent state, and opt-outs stay fp16 at any
    nesting depth. Scheme kvarn converts the same B=1 caches to
    ``KVarNKVCache`` instead (rollback rides the stage/horizon regions),
    declining targets whose verify path reads shared K/V back from cache
    state. B>1 MTP under kvarn converts the batch stack to
    ``BatchKVarNKVCache`` rows when the installed mlx-kquant takes
    per-row ends (each row rolls back by its own rejected count); under
    uniform, or on an older mlx-kquant, B>1 keeps fp16 batch KV with a
    one-shot warning (the packed batch cache cannot trim). Scheme and
    widths come from the policy stamped on the model at load; the boot
    env is the fallback for unstamped models. Kill switch:
    GMLX_SPEC_KV_QUANT=0."""
    from gmlx._vendor.mlx_vlm.generate import ar as _ar
    from gmlx._vendor.mlx_vlm.speculative import utils as _su

    if wrapped_with(_su.make_speculative_prompt_cache, _SPEC_KV_QUANT_FLAG):
        return
    if os.environ.get("GMLX_SPEC_KV_QUANT", "1") == "0":
        return
    # The conversion wraps the owned single-stream build, whatever the
    # caller installed first.
    install_owned_b1_spec_cache()
    boot_params = _spec_kv_quant_params()

    from gmlx.cache.kv_policy import note_once

    _orig = _su.make_speculative_prompt_cache

    def _decline_kvarn(lm, reason: str | None):
        if note_once(lm, "spec-kv-kvarn"):
            _log.warning(
                "kvarn dropped on the B=1 MTP path: %s; the KV stays "
                "unquantized", reason
            )

    def _quantizing_spec_cache(lm, *, draft_kind, batch_size, left_padding,
                               make_cache, kv_pool=None):
        from gmlx.cache.kvarn_serve import spec_cache_build
        from gmlx.cache.page_pool import pool_for_kind

        params = _stamped_spec_params(lm)
        if params is None:
            params = boot_params
        # Hold kv_pool when KV quantization params apply so _orig builds fresh
        # unpaged caches before quantize_stack / kvarn_convert_batch_stack runs,
        # and so B > 1 uniform MTP never binds fp16 BatchKVCache onto a
        # 6-stream quantized dense_pool.
        eff_pool = None if params else kv_pool
        # The stock make_cache closure passes the boot scheme through;
        # suspend the serve wrap so spec targets never get a batch kvarn
        # cache (the verify walk needs trim, which it does not support).
        with spec_cache_build():
            caches = _orig(
                lm,
                draft_kind=draft_kind,
                batch_size=batch_size,
                left_padding=left_padding,
                make_cache=make_cache,
                kv_pool=eff_pool,
            )
        if draft_kind != "mtp":
            return caches
        if batch_size != 1:
            if params and params.get("scheme") == "kvarn":
                out = _kvarn_batch_spec_cache(
                    lm, caches, left_padding, params, kv_pool=kv_pool
                )
                if out is not None:
                    return out
            # Force fp16 batch KV: the stock rollback misfiles
            # BatchQuantizedKVCache as an SSM cache and never trims
            # rejected drafts.
            # to_batch_cache also quantizes nested subcaches. Walk
            # into CacheList entries.
            from gmlx.cache.kv_cache import BatchKVCache, BatchQuantizedKVCache

            def _swap(c):
                if isinstance(c, BatchQuantizedKVCache):
                    return BatchKVCache(left_padding), 1
                inner = getattr(c, "caches", None)
                if inner is None:
                    return c, 0
                subs = [_swap(s) for s in inner]
                n = sum(k for _, k in subs)
                if n:
                    c.caches = tuple(s for s, _ in subs)
                return c, n

            swapped = 0
            for e, c in enumerate(caches):
                caches[e], n_sw = _swap(c)
                swapped += n_sw
            if swapped and note_once(lm, "spec-kv-batch"):
                _log.warning(
                    "KV quantization with MTP at batch size %d: packed "
                    "batch rollback is unsupported; %d layers run fp16 KV",
                    batch_size, swapped)
            # Keep sliding-window layers paged if a window_pool is active,
            # leaving fp16 BatchKVCache layers unpaged (dense_pool is 6-stream).
            win_pool = pool_for_kind(kv_pool, "window")
            if params and win_pool is not None:
                wrap_w = getattr(win_pool, "wrap_batch_prompt_cache", None)
                if callable(wrap_w):
                    wrapped_w = wrap_w(caches, left_padding, model=lm)
                    if isinstance(wrapped_w, list):
                        caches = wrapped_w
            return caches
        if not params:
            return caches
        kind = params["scheme"]
        decline = mtp_kv_decline(lm)
        if decline is not None:
            if note_once(lm, "spec-kv-stock"):
                _log.warning(
                    "KV quantization dropped on the MTP path: %s", decline)
            return caches
        scheme_reason = None
        if kind == "kvarn":
            from gmlx.cache.kvarn_cache import kvarn_mtp_window_decline

            scheme_reason = (kvarn_mtp_window_decline(caches)
                             or _kvarn_spec_reason(lm))
            if scheme_reason is not None:
                _decline_kvarn(lm, scheme_reason)
                return caches
        # The shared policy owns layer selection: nested KV members,
        # pools, windows, and opt-outs at any depth.
        from gmlx.cache.kv_policy import (kv_line, quantize_stack,
                                          resolve_kv_quant_policy)

        policy = resolve_kv_quant_policy(
            caches, mode="single", scheme_reason=scheme_reason, **params)
        if policy.verdict not in ("full", "partial"):
            if kind == "kvarn":
                _decline_kvarn(lm, policy.reason)
            elif note_once(lm, "spec-kv-dropped"):
                _log.warning("%s", kv_line("MTP spec path", policy))
            return caches

        armed, n = quantize_stack(caches, policy)
        if kind == "kvarn":
            if not n:
                _decline_kvarn(lm, "no plain KV-cache layers in this arch's stack")
                return caches
            _harden_spec_target(lm)
        if kv_pool is not None and n:
            if kind == "kvarn":
                wrap_pool = (
                    kv_pool
                    if pool_for_kind(kv_pool, "kvarn") is not None
                    else pool_for_kind(kv_pool, "window")
                )
            else:
                dp = pool_for_kind(kv_pool, "dense")
                pq = getattr(dp, "kv_quant_config", None) if dp is not None else None
                u_ok = (
                    isinstance(pq, dict)
                    and pq.get("scheme") == "uniform"
                    and int(pq.get("bits", 0)) == int(params["kv_bits"])
                    and int(pq.get("group_size", 64))
                    == int(params.get("kv_group_size", 64))
                )
                wrap_pool = kv_pool if u_ok else pool_for_kind(kv_pool, "window")
            wrap = getattr(wrap_pool, "wrap_prompt_cache", None) if wrap_pool is not None else None
            if callable(wrap):
                try:
                    wrapped = wrap(caches, model=lm)
                except TypeError:
                    wrapped = wrap(caches)
                if isinstance(wrapped, list):
                    caches = wrapped
        if (n or armed) and note_once(lm, "spec-kv"):
            _log.info("%s", kv_line("MTP spec path", policy))
        return caches

    _quantizing_spec_cache.__dict__[_SPEC_KV_QUANT_FLAG] = True
    _quantizing_spec_cache.__dict__["_gmlx_orig"] = _orig
    _su.make_speculative_prompt_cache = _quantizing_spec_cache
    _ar.make_speculative_prompt_cache = _quantizing_spec_cache
    _debug_note(f"[mtp] spec cache wrap armed (B=1); boot env {boot_params}")
