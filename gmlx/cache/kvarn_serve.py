"""kvarn KV on the serve batch path.

install_kvarn_serve() arms three seams that engage on a model loaded
with ``kv_quant_scheme: kvarn``:

- ``_make_cache`` (mlx_vlm.generate.ar + the server.generation from-import)
  builds BatchKVarNKVCache for the plain-KV layers the shared policy
  takes, so serve admission prices exactly what gets built. Layer
  selection is the policy's, upstream's carve-out included: the last
  layer of a deep stack stays fp16. Ineligible models keep fp16 batch
  caches with a one-shot reason (never a silent affine fallback).
- ``BatchGenerator.__init__`` routes kvarn-eligible models onto the APC
  exact tier: stamps the model so model_apc_mode resolves "exact" (the
  block tier cannot split 128-token records) and drops the kv_bits kwarg
  so upstream's kv-quant opt-out keeps the manager. When the kvarn APC
  arms are not installed the manager is nulled instead -- a half-armed
  APC would fail on record-group geometry mid-request.
- ``PromptProcessingBatch.__init__`` re-routes the single-row fast path:
  stock init skips ``_make_cache`` entirely when B=1 and kv_bits is None
  (``cache.make_prompt_cache``), which under kvarn is every lone request.
  The wrap rebuilds the empty prompt cache through the wrapped
  ``_make_cache`` so B=1 batches quantize like the rest. Checkpoint-tier
  hybrids never reach this rebuild: the spec engine's init wrap calls
  ``ensure_ppb_kvarn`` first, converting the stock single-stream caches
  in place (batch classes would blind the ckpt tier), after which the
  shared decline predicate stops the batch rebuild. Both sites gate on
  ``_ppb_rebuild_declined`` -- one predicate, no drift.

Speculative targets are the spec engine's: ``spec_cache_build()`` marks
the stock speculative-cache construction so the ``_make_cache`` wrap
declines inside it, and the engine converts the stack itself (B=1 rows,
and batch rows through ``kvarn_convert_batch_stack`` when the installed
mlx-kquant takes per-row ends) beside the rollback it owns.

All three wraps install unconditionally at server boot and engage per
call on the ``kv_quant_scheme`` kwarg, which the ResponseGenerator
captured from its per-model load window. Widths and tail come from the
policy stamped on the model at load; the ambient env is read only by
paths that run inside the load window (residency probes).

Kill switch: GMLX_KVARN=0 (same as the CLI paths).
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from gmlx.upstream.patching import link, wrapped_with

_log = logging.getLogger("gmlx.cache.kvarn_serve")

_MAKE_CACHE_FLAG = "_gmlx_kvarn_make_cache"
_APC_GATE_FLAG = "_gmlx_kvarn_apc_gate"
_PPB_FLAG = "_gmlx_kvarn_ppb_fastpath"

_spec_build = [False]


@contextmanager
def spec_cache_build():
    """Marks a stock speculative-cache build in progress; the _make_cache
    wrap stays stock inside so spec targets keep their own KV handling."""
    _spec_build[0] = True
    try:
        yield
    finally:
        _spec_build[0] = False


def stamped_single_policy(model):
    """The single-stream KvQuantPolicy stamped on the model at load, or
    None. Check-down: call sites disagree on whether they hand over the
    top-level model or its language model."""
    for obj in (model, getattr(model, "language_model", None)):
        stamped = getattr(obj, "_gmlx_kv_policy", None) if obj else None
        single = getattr(stamped, "single", None)
        if single is not None:
            return single
    return None


def _serve_widths_and_tail(model=None):
    """kvarn K/V widths and precision tail for this model.

    The policy stamped at load rules when the model carries one: per-model
    env windows are closed by request time, so an ambient env read would
    serve model B's requests at model A's width. The env is the fallback
    for paths that run inside the load window (residency probes) and for
    the CLI-shaped tests.
    """
    from gmlx.cache.kvarn_cache import kvarn_widths, parse_tail_tokens

    single = stamped_single_policy(model)
    if (single is not None and getattr(single, "scheme", None) == "kvarn"
            and single.bits):
        v = single.value_bits or single.bits
        return int(single.bits), int(v), int(single.tail_tokens or 0)
    raw = os.environ.get("KV_BITS", "")
    try:
        bits = int(raw) if raw else None
    except ValueError:
        bits = None
    k_bits, v_bits = kvarn_widths(bits)
    return k_bits, v_bits, parse_tail_tokens(os.environ.get("KV_TAIL_TOKENS"))


def kvarn_batch_policy(model, caches, k_bits, v_bits, tail, mode="batched",
                       mtp=False):
    """The kvarn policy for one serve cache stack. Serve never builds a
    rotating stack (max_kv_size is not a serve key), so rotating_window
    stays None; a model's own sliding-window layers keep fp16."""
    from gmlx.cache.kv_policy import resolve_kv_quant_policy

    from .kvarn_cache import kvarn_resolve_kwargs

    return resolve_kv_quant_policy(
        caches, mode=mode, mtp=mtp,
        **kvarn_resolve_kwargs(model, k_bits, v_bits, tail),
    )


def kvarn_convert_batch_stack(caches, policy, left_padding, k_bits, v_bits,
                              tail, *, kv_pool=None, model=None) -> int:
    """Replace the plain batch KV layers the policy quantizes with
    BatchKVarNKVCache rows (or PagedBatchKVarNKVCache when ``kv_pool`` carries
    a ``kvarn`` PagePool), in place, and arm the SDPA route. The plain serve
    build and the batched speculative build share this walk, so admission
    prices exactly what either builds (the last layer of a deep stack stays
    fp16). Returns the number of layers converted."""
    from .kv_cache import BatchKVCache
    from .kvarn_cache import BatchKVarNKVCache, ensure_registered
    from .paged_base import copy_template_flags

    ensure_registered()
    n = 0
    for i, plan in enumerate(policy.per_layer):
        if plan.quantize and type(caches[i]) is BatchKVCache:
            old_c = caches[i]
            caches[i] = copy_template_flags(
                BatchKVarNKVCache(
                    left_padding,
                    k_bits=k_bits,
                    v_bits=v_bits,
                    tail_tokens=tail,
                ),
                old_c,
            )
            n += 1
    if n and kv_pool is not None:
        wrap_batch = getattr(kv_pool, "wrap_batch_prompt_cache", None)
        if callable(wrap_batch):
            try:
                wrapped = wrap_batch(caches, left_padding, model=model)
            except TypeError:
                wrapped = wrap_batch(caches, left_padding)
            if isinstance(wrapped, list) and len(wrapped) == len(caches):
                caches[:] = wrapped
    return n


_PPB_DECLINE_NOTED: set = set()


def _ppb_rebuild_declined(batch, kwargs):
    """Reason a kvarn cache rebuild must not touch this batch, or None."""
    return _ppb_kvarn_policy(batch, kwargs)[0]


def _ppb_kvarn_policy(batch, kwargs):
    """(decline reason or None, the resolved policy or None) for a kvarn
    cache rebuild of this batch.

    The single decline predicate for both rebuild sites -- the ckpt-tier
    in-place conversion (ensure_ppb_kvarn, runs first inside the init
    chain) and the outer batch rebuild (_kvarn_ppb_init) -- so they can
    never disagree about a batch: drift between two copies is what would
    let the outer wrap clobber the inner conversion. The scheme comes
    from the per-request kwarg, never the ambient env (per-model load
    windows are closed by request time). Config problems (ineligible
    model, bad widths/tail) decline here, leaving the stock single-stream
    caches -- so a misconfigured kvarn boot degrades to the fp16 paths
    the ckpt/exact tiers already serve, not to fp16 batch classes.
    """
    if kwargs.get("kv_quant_scheme") != "kvarn":
        return "scheme", None
    if kwargs.get("kv_bits") is not None:
        return "kv_bits", None
    if kwargs.get("warm_cache") is not None:
        return "warm_cache", None
    if kwargs.get("draft_model") is not None:
        # Rows prefilled under a drafter join a speculative batch; they
        # convert only when that batch keeps kvarn rows (per-row ends).
        from .kvarn_sdpa import kvarn_row_ends_ok

        if not kvarn_row_ends_ok():
            return "draft", None
    if kwargs.get("right_pad_per_row") is not None:
        return "right_pad", None
    if len(batch.uids) != 1:
        return "batch", None
    if any(
        getattr(c, "kv_quant_scheme", None) == "kvarn"
        for c in batch.prompt_cache
    ):
        return "converted", None
    # A populated or trimmed batch means a warm cache was adopted after
    # construction; replacing it would discard the restored prefix while
    # the input trim stands -- silent prefix loss. Unreadable offsets
    # decline conservatively for the same reason.
    try:
        if any(
            int(getattr(c, "offset", 0) or 0) for c in batch.prompt_cache
        ):
            return "populated", None
    except Exception:
        return "populated", None
    if int(getattr(batch, "_processed_prompt_columns", 0) or 0):
        return "trimmed", None
    k_bits, v_bits, tail = _serve_widths_and_tail(batch.model)
    policy = kvarn_batch_policy(batch.model, batch.prompt_cache,
                                k_bits, v_bits, tail, mode="single")
    if policy.verdict not in ("full", "partial"):
        key = type(batch.model).__name__
        if key not in _PPB_DECLINE_NOTED:
            _PPB_DECLINE_NOTED.add(key)
            _log.warning(
                "kvarn dropped for %s: %s; the KV stays unquantized",
                key,
                policy.reason,
            )
        return "unsupported", policy
    return None, policy


_CKPT_NOTED = [False]


def _kvarn_kv_pool_eligible(batch, kwargs) -> bool:
    draft_model = kwargs.get("draft_model", getattr(batch, "draft_model", None))
    draft_kind = kwargs.get("draft_kind", getattr(batch, "draft_kind", None))
    if draft_model is not None and draft_kind is not None and draft_kind != "mtp":
        return False
    if kwargs.get("kv_key_bits") is not None or kwargs.get("kv_value_bits") is not None:
        return False
    return True


def ensure_ppb_kvarn(batch, kwargs, *, ckpt_active: bool) -> bool:
    """Convert a ckpt-active hybrid's B=1 prompt cache to kvarn in place.

    Called from the spec engine's PromptProcessingBatch init wrap, before
    checkpoint-tier lookup/arming: stock init's single-row fast path
    built single-stream classes -- the world the ckpt tier's layout tags,
    rot geometry, and clone paths all understand -- and the outer batch
    rebuild would replace them with batch classes the tier is blind to.
    Converts plain KV layers only (rot/arr layers stay stock, matching
    the CLI's make_prompt_cache + policy conversion path); zero
    conversions (recurrent_gemma-shaped stacks, or a batch-class list the
    fast path never built) leave the caches untouched. Returns True when
    at least one layer converted.
    """
    if not ckpt_active:
        return False
    reason, policy = _ppb_kvarn_policy(batch, kwargs)
    if reason is not None:
        return False
    from gmlx.cache.kv_policy import kv_line, quantize_stack

    from .kvarn_cache import ensure_registered

    ensure_registered()
    _, n = quantize_stack(batch.prompt_cache, policy)
    if not n:
        return False
    force_dense = bool(getattr(batch, "_kq_force_dense", False))
    if force_dense:
        from gmlx._vendor.mlx_vlm.generate.ar import _mark_force_dense

        _mark_force_dense(batch.prompt_cache)
    kv_pool = None
    if not force_dense and _kvarn_kv_pool_eligible(batch, kwargs):
        if hasattr(batch, "_kv_pool"):
            kv_pool = getattr(batch, "_kv_pool", None)
        else:
            kv_pool = kwargs.get("kv_pool")
    if kv_pool is not None:
        wrap = getattr(kv_pool, "wrap_prompt_cache", None)
        if callable(wrap):
            try:
                wrapped = wrap(batch.prompt_cache, model=batch.model)
            except TypeError:
                wrapped = wrap(batch.prompt_cache)
            if isinstance(wrapped, list):
                setter = getattr(batch, "set_prompt_cache", None)
                if callable(setter):
                    setter(wrapped)
                else:
                    batch.prompt_cache = wrapped
                stamp_fn = getattr(batch, "_stamp_paged_hint", None)
                if callable(stamp_fn):
                    stamp_fn(batch.prompt_cache)
    if not _CKPT_NOTED[0]:
        _CKPT_NOTED[0] = True
        _log.info(kv_line("serve ckpt", policy))
    return True


def install_kvarn_serve() -> None:
    """Arm the serve batch path for kvarn (engagement is per call/model)."""
    from gmlx._vendor.mlx_vlm.generate import ar as _ar
    from gmlx._vendor.mlx_vlm.server import generation as _gen

    _install_make_cache(_ar, _gen)
    _install_ppb_fastpath(_ar)
    _install_apc_gate(_ar)


def _install_make_cache(_ar, _gen):
    if wrapped_with(_ar._make_cache, _MAKE_CACHE_FLAG):
        return
    _orig = _ar._make_cache

    def _kvarn_make_cache(
        model,
        left_padding,
        kv_bits=None,
        kv_group_size=64,
        kv_quant_scheme=None,
        **kwargs,
    ):
        kv_pool = kwargs.pop("kv_pool", None)
        if kv_quant_scheme != "kvarn" or _spec_build[0]:
            if kv_pool is not None:
                kwargs["kv_pool"] = kv_pool
            return _orig(
                model,
                left_padding,
                kv_bits=kv_bits,
                kv_group_size=kv_group_size,
                **(
                    {}
                    if kv_quant_scheme is None or _spec_build[0]
                    else {"kv_quant_scheme": kv_quant_scheme}
                ),
                **kwargs,
            )
        from gmlx.cache.kv_policy import note_once

        k_bits, v_bits, tail = _serve_widths_and_tail(model)
        # The scheme owns the width request either way: a declined model
        # serves fp16, never the affine quantized batch cache. Hold kv_pool
        # until after kvarn conversion so dense_pool only wraps held-fp16
        # layers and kvarn_pool wraps converted BatchKVarNKVCache layers.
        asym = (
            kwargs.get("kv_key_bits") is not None
            or kwargs.get("kv_value_bits") is not None
        )
        eff_pool = None if asym else kv_pool
        caches = _orig(model, left_padding, kv_bits=None, kv_pool=None, **kwargs)
        policy = kvarn_batch_policy(model, caches, k_bits, v_bits, tail)
        if policy.verdict not in ("full", "partial"):
            if note_once(model, "serve-batch-declined"):
                _log.warning(
                    "kvarn dropped for %s: %s; the KV stays unquantized",
                    type(model).__name__,
                    policy.reason,
                )
            if eff_pool is not None:
                wrap_batch = getattr(eff_pool, "wrap_batch_prompt_cache", None)
                if callable(wrap_batch):
                    try:
                        wrapped = wrap_batch(caches, left_padding, model=model)
                    except TypeError:
                        wrapped = wrap_batch(caches, left_padding)
                    if isinstance(wrapped, list):
                        return wrapped
            return caches
        n = kvarn_convert_batch_stack(
            caches,
            policy,
            left_padding,
            k_bits,
            v_bits,
            tail,
            kv_pool=eff_pool,
            model=model,
        )
        if n:
            from gmlx.cache.kv_policy import kv_line

            if note_once(model, "serve-batch"):
                _log.info(kv_line("serve batch", policy))
        return caches

    _kvarn_make_cache.__dict__[_MAKE_CACHE_FLAG] = True
    _ar._make_cache = link(_kvarn_make_cache, _orig)
    _gen._make_cache = _kvarn_make_cache


def _install_ppb_fastpath(_ar):
    ppb = _ar.PromptProcessingBatch
    if wrapped_with(ppb.__init__, _PPB_FLAG):
        return
    _orig_init = ppb.__init__

    def _kvarn_ppb_init(self, *args, **kwargs):
        _orig_init(self, *args, **kwargs)
        # Stock init's single-row fast path (B=1, kv_bits None, no right
        # padding) builds via cache.make_prompt_cache and never consults
        # the scheme. Rebuild through the wrapped _make_cache; the cache
        # is still empty here, so the swap is free. Ckpt-active hybrids
        # were converted in place further down the init chain
        # (ensure_ppb_kvarn) and decline as already converted; a
        # warm-adopted cache declines as populated/trimmed.
        reason, policy = _ppb_kvarn_policy(self, kwargs)
        if reason is not None:
            return
        force_dense = bool(getattr(self, "_kq_force_dense", False))
        kv_pool = None
        if not force_dense and _kvarn_kv_pool_eligible(self, kwargs):
            if hasattr(self, "_kv_pool"):
                kv_pool = getattr(self, "_kv_pool", None)
            else:
                kv_pool = kwargs.get("kv_pool")
        if kv_pool is not None and policy is not None:
            from gmlx.cache.page_pool import pool_for_kind

            if pool_for_kind(kv_pool, "kvarn") is not None:
                from gmlx.cache.kv_policy import quantize_stack
                from .kvarn_cache import ensure_registered

                ensure_registered()
                _, n = quantize_stack(self.prompt_cache, policy)
                if n:
                    wrap = getattr(kv_pool, "wrap_prompt_cache", None)
                    if callable(wrap):
                        try:
                            wrapped = wrap(self.prompt_cache, model=self.model)
                        except TypeError:
                            wrapped = wrap(self.prompt_cache)
                        if isinstance(wrapped, list):
                            setter = getattr(self, "set_prompt_cache", None)
                            if callable(setter):
                                setter(wrapped)
                            else:
                                self.prompt_cache = wrapped
                            stamp_fn = getattr(self, "_stamp_paged_hint", None)
                            if callable(stamp_fn):
                                stamp_fn(self.prompt_cache)
                return
        new_caches = _ar._make_cache(
            self.model,
            list(self._left_padding_per_row),
            kv_bits=None,
            kv_group_size=kwargs.get("kv_group_size", 64),
            kv_quant_scheme="kvarn",
            kv_pool=kv_pool,
        )
        setter = getattr(self, "set_prompt_cache", None)
        if callable(setter):
            setter(new_caches)
        else:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(
                getattr(self, "prompt_cache", None), exclude=new_caches
            )
            self.prompt_cache = new_caches
            if force_dense:
                _ar._mark_force_dense(self.prompt_cache)
        stamp_fn = getattr(self, "_stamp_paged_hint", None)
        if callable(stamp_fn):
            stamp_fn(self.prompt_cache)

    _kvarn_ppb_init.__dict__[_PPB_FLAG] = True
    ppb.__init__ = link(_kvarn_ppb_init, _orig_init)


def _install_apc_gate(_ar):
    if wrapped_with(_ar.BatchGenerator.__init__, _APC_GATE_FLAG):
        return
    _orig_init = _ar.BatchGenerator.__init__

    def _gated_init(self, model, *args, **kwargs):
        # Scheme comes from the kwarg (the ResponseGenerator's env-window
        # capture), not the ambient env: per-model load windows are closed
        # by the time the first request constructs a BatchGenerator.
        if (
            kwargs.get("apc_manager") is not None
            and kwargs.get("kv_quant_scheme") == "kvarn"
        ):
            from gmlx.cache.kv_policy import note_once

            from .kvarn_apc import (
                kvarn_apc_installed,
                kvarn_model_converts,
                stamp_model,
            )

            # Gate on actual conversion, not mere eligibility: a
            # zero-conversion stack (recurrent_gemma, deepseek4) runs
            # pure fp16 caches and must keep its stock tier and
            # unsalted keys.
            if kvarn_model_converts(model):
                if kvarn_apc_installed():
                    # Exact tier only: stamp the model so model_apc_mode
                    # resolves "exact", and drop kv_bits (the stamped
                    # policy owns the width) so upstream's kv-quant
                    # opt-out does not null the manager.
                    stamp_model(model)
                    kwargs["kv_bits"] = None
                    if note_once(model, "apc-gate"):
                        _log.info("[serve] APC exact tier active under kvarn KV")
                else:
                    kwargs["apc_manager"] = None
                    if note_once(model, "apc-gate"):
                        _log.info(
                            "[serve] APC inactive under kvarn KV "
                            "(kvarn APC arms not installed)"
                        )
        return _orig_init(self, model, *args, **kwargs)

    _gated_init.__dict__[_APC_GATE_FLAG] = True
    _ar.BatchGenerator.__init__ = link(_gated_init, _orig_init)
