"""Shared-prefix (cascade) decode attention for concurrent serving.

When B concurrent requests share a rendered prefix (same system prompt or
context restored from the APC), the batch cache holds B byte-identical
copies of that prefix's K/V and a plain batched decode step reads all B of
them every layer. The fused mlx_kquant.sdpa_decode_gqa_cascade kernel reads
the prefix ONCE for the whole batch (one matrix-unit row-tile walk serves
every row) and each row's private suffix per row, dropping attention traffic
per step from B*(P+S) to P + B*S. Measured per call vs the per-row path:
1.6-4.2x at P 14k-32k, B 4-16 (lab results/cascade/design-probe.md).

Two pieces, both in this module:

* A stamp at batch formation. PromptProcessingBatch is where every row's
  prompt tokens and the freshly built per-layer caches coexist in matching
  order -- for cold, warm, and mixed batches alike -- so the stamp derives
  the shared prefix from TOKEN IDS (packed bytes, memcmp compare): rows
  whose token prefixes match hold interchangeable KV for that span. The
  common token length P is stamped on each layer cache as
  ``_gmlx_cascade`` with the per-row token bytes. The invariant is
  "keys[b, :, L_b : L_b + P] is interchangeable across rows", with L_b
  read live from cache.left_padding -- filter()'s uniform left-shift
  preserves it. The owned BatchKVCache and BatchQuantizedKVCache carry
  the stamp: filter() keeps the surviving rows' entries, so retirement
  keeps the stamp, and extend() (admission into a live batch) re-derives
  it from both sides' tokens: same-prefix admission keeps cascading, a
  diverging row clears it. The _extend_cache merge lift carries stamps
  across B=1-to-batch conversion. No APC mode is required, so hybrid
  models (exact-snapshot APC) and APC-off serving cascade too. B=1
  batches are stamped -- inert until rows join.

* A decode route. Module-global scaled_dot_product_attention seams, and
  the owned Gemma 4 attention dispatch, claim stamped B>1 calls at decode
  width (qL 1) and speculative-verify width (qL 2..8, end-aligned causal on
  the private slab) and issue the fused op on zero-copy views of the live
  cache buffer: k_shared is row 0's prefix copy, the private slab starts
  at C0 = min_b(L_b + P), and starts[b] = L_b + P - C0 masks each row's
  own prefix bytes inside the slab. Anything else falls through to the
  wrapped original, and any kernel rejection lands on stock via
  try/except -- the route can only decline, never break a step.

Install is idempotent; GMLX_CASCADE_SDPA=0 disables both pieces, except
that a split model's follower layers claim on the caches the coordinator
stamped, as the whole model's would;
GMLX_CASCADE_MIN_P (default 1024) sets the smallest shared prefix worth
routing. Quantized-KV caches (kv_bits) are never claimed -- the fused op is
fp16/bf16 only today.
"""
from __future__ import annotations

import logging
from typing import cast

import mlx.core as mx

from gmlx.cache.kv_cache import _cascade_lcp, _cascade_merge
from gmlx.device import cpu_default_device
from gmlx.envflags import env_bool, env_int
from gmlx.upstream.patching import wrapped_with

_installed_route = False
# Installed for a split model's follower caches only (GMLX_CASCADE_SDPA=0
# on this Mac): the seams claim only a cache a coordinator stamped.
_follower_only = False
_installed_stamp = False
_log = logging.getLogger(__name__)

_CLAIMS = [0]
_STAMPS = [0]
_SEEN_B = set()

_MODULES = (
    ("gmlx._vendor.mlx_lm.models", "llama"),
    # text qwen3.5/3.6 (dense + MoE): the attention call site lives in
    # qwen3_next; qwen3_5/qwen3_5_moe import its Attention class
    ("gmlx._vendor.mlx_lm.models", "qwen3_next"),
)

_HD_OK = (64, 128, 256, 512)


def claims() -> int:
    """Decode calls claimed by the cascade route since import."""
    return _CLAIMS[0]


def stamps() -> int:
    """Warm batches stamped with a shared prefix since import."""
    return _STAMPS[0]


def _pads(cache):
    """Host-side left padding, memoized on the array object (one sync per
    rebinding: injection/retirement/filter replace the array wholesale)."""
    lp = getattr(cache, "left_padding", None)
    if lp is None:
        return None
    cached = getattr(cache, "_gmlx_casc_pads", None)
    if cached is not None and cached[0] is lp:
        return cached[1]
    pads = ([int(x) for x in cast(list, lp.tolist())]
            if isinstance(lp, mx.array) else [int(x) for x in lp])
    cache._gmlx_casc_pads = (lp, pads)
    return pads


def _starts_for(cache, pads, P):
    """int32 starts row vector for the private slab, memoized alongside the
    pads (both are functions of the left_padding array identity)."""
    cached = getattr(cache, "_gmlx_casc_starts", None)
    lp = cache.left_padding
    if cached is not None and cached[0] is lp and cached[1] == P:
        return cached[2], cached[3]
    c0 = min(pads) + P
    starts = mx.array([p + P - c0 for p in pads], dtype=mx.int32)
    cache._gmlx_casc_starts = (lp, P, starts, c0)
    return starts, c0


def _mask_claimable(mask, qL):
    # Decode width (qL 1): None, mx.fast's "causal" string, or a boolean
    # visibility mask of decode width. Verify width (qL 2..8): "causal"
    # or an array mask of matching width -- its content is left-pad
    # visibility plus the end-aligned in-block causal, which the fused
    # op reproduces (full shared region + per-row starts + causal clamp
    # on the private slab). None at qL > 1 would mean an unmasked block:
    # never claim it.
    if isinstance(mask, str) and mask == "causal":
        return True
    if mask is None:
        return qL == 1
    return isinstance(mask, mx.array) and mask.ndim >= 2 and mask.shape[-2] == qL


_DEBUGGED = [0]


def _debug_decline(reason, **kw):
    import os
    import sys

    if os.environ.get("GMLX_CASCADE_DEBUG") == "1" and _DEBUGGED[0] < env_int(
            "GMLX_CASCADE_DEBUG_N", 8):
        _DEBUGGED[0] += 1
        print(f"[cascade] decline: {reason} {kw}", file=sys.stderr, flush=True)


def _claim(queries, keys, values, cache, scale, mask, sinks):
    """Cascade output for a claimable stamped decode call, else None."""
    if cpu_default_device():
        # The fused op has no CPU kernel and refuses a CPU stream only at
        # eval, past the try below.
        _debug_decline("cpu device")
        return None
    if getattr(cache, "kv_quant_scheme", None) == "kvarn":
        # kvarn record groups have no per-token wire the cascade split can
        # address; the kvarn SDPA route owns these calls.
        _debug_decline("kvarn", cache=type(cache).__name__)
        return None
    if hasattr(cache, "max_size"):
        # Sliding-window caches trim and rotate the prefix out of the buffer,
        # which the slab geometry cannot follow.
        _debug_decline("rotating", cache=type(cache).__name__)
        return None
    info = getattr(cache, "_gmlx_cascade", None)
    if info is None:
        _debug_decline("no-stamp", B=queries.shape[0],
                       cache=type(cache).__name__)
        return None
    B, Hq = queries.shape[0], queries.shape[1]
    hd = queries.shape[-1]
    qL = queries.shape[2] if queries.ndim == 4 else 0
    # Quantized batch caches (BatchQuantizedKVCache, mlx affine bits 8 /
    # group 64) present k/v as (wire, scales, biases) tuples; the fused op
    # takes the wire directly and dequants at tile stage. Other quant
    # configs decline.
    quant = (
        isinstance(keys, (tuple, list))
        and len(keys) == 3
        and isinstance(values, (tuple, list))
        and len(values) == 3
        and getattr(cache, "bits", None) == 8
        and getattr(cache, "group_size", None) == 64
        and hd != 512
    )
    if not quant and isinstance(keys, (tuple, list)):
        _debug_decline("quant-config", bits=getattr(cache, "bits", None),
                       gs=getattr(cache, "group_size", None), hd=hd)
        return None
    ka = cast(mx.array, keys[0] if quant else keys)
    va = cast(mx.array, values[0] if quant else values)
    kv_last = hd // 4 if quant else hd
    dt_ok = (
        (ka.dtype == mx.uint32 and keys[1].dtype == queries.dtype)
        if quant
        else (ka.dtype == queries.dtype and not hasattr(cache, "bits"))
    )
    if not (
        sinks is None
        and isinstance(ka, mx.array)
        and queries.ndim == 4
        and B > 1
        and 1 <= qL <= 8
        and hd in _HD_OK
        and ka.shape[-1] == kv_last
        and va.shape[-1] == kv_last
        and ka.shape[0] == B
        and ka.shape[1] >= 1
        and Hq % ka.shape[1] == 0
        and queries.dtype in (mx.float16, mx.bfloat16)
        and dt_ok
        and getattr(cache, "_right_padding", None) is None
        and _mask_claimable(mask, qL)
    ):
        _debug_decline(
            "shape/dtype/mask", B=B, qL=queries.shape[2], hd=hd,
            kshape=tuple(ka.shape) if isinstance(ka, mx.array) else None,
            qdt=str(queries.dtype),
            kdt=str(ka.dtype) if isinstance(ka, mx.array) else None,
            bits=getattr(cache, "bits", None), quant=quant,
            rp=getattr(cache, "_right_padding", None) is not None,
            mask=type(mask).__name__ if not isinstance(mask, str) else mask,
            mshape=tuple(mask.shape) if isinstance(mask, mx.array) else None,
            sinks=sinks is not None)
        return None
    gqa = Hq // ka.shape[1]
    if gqa > 16 or B * gqa * qL > (32 if hd == 512 else 64):
        return None
    if qL > 1 and gqa * ((qL + 1) // 2) > 32:
        return None
    P = info["P"]
    # A split model's follower caches carry the threshold the coordinator
    # applied ("min_p"), so both Macs route as one would.
    min_p = info.get("min_p")
    if P < (env_int("GMLX_CASCADE_MIN_P", 1024) if min_p is None else min_p):
        return None
    pads = _pads(cache)
    if pads is None or len(pads) < B:
        return None
    kL = ka.shape[2]
    starts, c0 = _starts_for(cache, pads[:B], P)
    if kL - c0 < qL or max(pads[:B]) + P > kL - qL + 1:
        _debug_decline("geometry", kL=kL, c0=c0, P=P, pads=pads[:B])
        return None
    l0 = pads[0]
    try:
        from mlx_kquant import sdpa_decode_gqa_cascade

        if quant:
            kw, ks, kb = keys
            vw, vs, vb = values
            out = sdpa_decode_gqa_cascade(
                queries,
                kw[0:1, :, l0:l0 + P],
                vw[0:1, :, l0:l0 + P],
                kw[:, :, c0:],
                vw[:, :, c0:],
                scale,
                starts=starts,
                k_shared_scales=ks[0:1, :, l0:l0 + P],
                k_shared_biases=kb[0:1, :, l0:l0 + P],
                v_shared_scales=vs[0:1, :, l0:l0 + P],
                v_shared_biases=vb[0:1, :, l0:l0 + P],
                k_priv_scales=ks[:, :, c0:],
                k_priv_biases=kb[:, :, c0:],
                v_priv_scales=vs[:, :, c0:],
                v_priv_biases=vb[:, :, c0:],
            )
        else:
            out = sdpa_decode_gqa_cascade(
                queries,
                ka[0:1, :, l0:l0 + P],
                va[0:1, :, l0:l0 + P],
                ka[:, :, c0:],
                va[:, :, c0:],
                scale,
                starts=starts,
            )
    except Exception as e:
        _debug_decline("kernel", err=str(e)[:120])
        return None
    if (B, qL, quant) not in _SEEN_B:  # one line per (batch, query) width
        _SEEN_B.add((B, qL, quant))
        import sys

        print(f"[cascade] claimed: B={B} qL={qL} P={P} hd={hd} gqa={gqa}"
              + (" kv=q8" if quant else ""),
              file=sys.stderr, flush=True)
    _CLAIMS[0] += 1
    return out


def follower_stamped(cache) -> bool:
    """Whether a split model's coordinator stamped this follower cache.
    Only the cluster host writes a stamp with "min_p", and a coordinator
    stamps only when its own GMLX_CASCADE_SDPA is on, so the follower's
    layers route as the whole model's would whatever this Mac's env says."""
    info = getattr(cache, "_gmlx_cascade", None)
    return isinstance(info, dict) and "min_p" in info


def route_on(cache) -> bool:
    """The route gate of owned attention that calls _claim directly."""
    return env_bool("GMLX_CASCADE_SDPA", True) or follower_stamped(cache)


def _make_route(orig):
    def _cascade_sdpa(queries, keys, values, cache=None, scale=1.0,
                      mask=None, sinks=None):
        if not _follower_only or follower_stamped(cache):
            out = _claim(queries, keys, values, cache, scale, mask, sinks)
            if out is not None:
                return out
        return orig(queries, keys, values, cache=cache, scale=scale,
                    mask=mask, sinks=sinks)

    setattr(_cascade_sdpa, "_gmlx_orig", orig)
    setattr(_cascade_sdpa, "_gmlx_cascade_route", True)
    return _cascade_sdpa


def install_cascade_sdpa(follower: bool = False) -> bool:
    """Claim stamped shared-prefix batched decode at the module-global SDPA
    seams. Idempotent; no-op when GMLX_CASCADE_SDPA=0 or no seam module is
    importable. Returns True if the route is active. ``follower`` installs
    it with the env off too, claiming only follower_stamped caches; it
    leaves _installed_route, which local loads read, as the env set it."""
    global _installed_route, _follower_only
    on = env_bool("GMLX_CASCADE_SDPA", True)
    if not on and not follower:
        return False
    if _installed_route or (_follower_only and not on):
        return True
    import importlib

    patched = 0
    for pkg, name in _MODULES:
        try:
            mod = importlib.import_module(f"{pkg}.{name}")
        except ImportError:
            continue
        cur = getattr(mod, "scaled_dot_product_attention", None)
        if cur is None:
            continue
        if wrapped_with(cur, "_gmlx_cascade_route"):
            patched += 1
            continue
        setattr(mod, "scaled_dot_product_attention", _make_route(cur))
        patched += 1
    if not patched:
        return False
    if on:
        _installed_route = True
        _follower_only = False
    else:
        _follower_only = True
    return True


# ---------------------------------------------------------------------------
# Stamp v3: token-prefix currency (cold + warm rows alike)
# ---------------------------------------------------------------------------


# The stamp's currency is the row's PROMPT TOKEN IDS, packed to bytes.
# Rows whose token prefixes match hold interchangeable KV for that span
# (same tokens, same positions under left padding => same prefill math;
# byte-identical when chunking matches, and within GEMM reduction-order
# noise when the prefill tick resized chunks -- far below kv8 noise).
# One stamp point covers every formation path: PromptProcessingBatch
# builds caches and rows in matching order for cold, warm, and mixed
# batches. Merges compare token bytes, so cold rows cascade with warm
# ones and no APC mode is required at all.


def _row_bytes(ids):
    import array

    return array.array("i", [int(t) for t in ids]).tobytes()


def carry_stamp(src, dst):
    """Copy a live cascade stamp from one cache object to another.

    Owned prefill paths that rebuild per-layer caches through class
    merge (fresh objects) call this so the formation stamp survives;
    row order is unchanged there, so the stamp stays valid as-is."""
    st = src.__dict__.get("_gmlx_cascade") if src is not None else None
    if st is None or dst is None:
        return
    dst._gmlx_cascade = st


def stamp_restored(old, new, ids) -> bool:
    """Stamp the caches a prefix restore put in place of a row's formation
    caches, as the formation stamp would: from the row's full prompt
    tokens, which the restored prefix and the suffix prefill hold together.
    Only when the formation caches were stamped with this same row; any
    other stamp leaves the new caches unstamped, so the route declines."""
    st = old[0].__dict__.get("_gmlx_cascade") if old else None
    if st is None or not new:
        return False
    row = _row_bytes(ids)
    if tuple(st.get("tok") or ()) != (row,):
        return False
    return _stamp_caches(new, [row])


_KVARN_STAMP_NOTED = [False]


def _stamp_caches(caches, rows):
    """Stamp every layer cache with the batch's shared token prefix.
    rows: per-row packed token bytes, cache row order. No-op when the
    common prefix is empty."""
    if any(getattr(c, "kv_quant_scheme", None) == "kvarn" for c in caches):
        if not _KVARN_STAMP_NOTED[0]:
            _KVARN_STAMP_NOTED[0] = True
            _log.info("cascade decode inactive under kvarn KV")
        return False
    P = _cascade_lcp(rows)
    if P <= 0:
        return False
    tok = tuple(rows)
    for c in caches:
        c._gmlx_cascade = {"P": P, "tok": tok}
    if _STAMPS[0] == 0:
        import sys

        print(f"[cascade] stamped batch: shared P={P} rows={len(rows)}",
              file=sys.stderr, flush=True)
    _STAMPS[0] += 1
    return True


def _rows_from_prompt_batch(pb):
    """Per-row full prompt tokens (packed) for a just-built prompt batch.

    APC on: _apc_meta carries full_input_ids for every row (warm rows'
    _input_ids hold only the suffix, so meta is the ONLY safe source --
    bail if any row lacks it rather than mix currencies). APC off: every
    row is cold, so the untouched _input_ids ARE the full prompts; strip
    each row's pads. Must run before prompt_step consumes _input_ids.
    """
    # PPB normalizes absent meta to [] (kv-quantized serving disables APC
    # entirely) -- an empty list means every row is cold, NOT "meta without
    # ids"; fall through to the _input_ids currency.
    meta = getattr(pb, "_apc_meta", None)
    if meta:
        rows = []
        for m in meta:
            ids = (m or {}).get("full_input_ids")
            if not ids:
                return None
            rows.append(_row_bytes(ids))
        return rows
    ii = getattr(pb, "_input_ids", None)
    lps = getattr(pb, "_left_padding_per_row", None)
    if ii is None or lps is None or getattr(ii, "ndim", 0) != 2:
        return None
    rps = getattr(pb, "_right_pad_per_row", None) or [0] * len(lps)
    L = ii.shape[1]
    rows = []
    for i, lp in enumerate(lps):
        rp = rps[i] if i < len(rps) else 0
        rows.append(_row_bytes(ii[i, lp:L - rp].tolist()))
    return rows


def _make_stamped_ppb_init(orig):
    def _init(self, *a, **kw):
        orig(self, *a, **kw)
        try:
            caches = getattr(self, "prompt_cache", None)
            if caches:
                rows = _rows_from_prompt_batch(self)
                if rows:
                    _stamp_caches(caches, rows)
                else:
                    _debug_decline(
                        "stamp-no-rows",
                        meta=getattr(self, "_apc_meta", None) is not None,
                        cache=type(caches[0]).__name__)
            else:
                _debug_decline("stamp-no-caches")
        except Exception:
            if env_bool("GMLX_CASCADE_DEBUG", False):
                import traceback

                traceback.print_exc()

    setattr(_init, "_gmlx_orig", orig)
    setattr(_init, "_gmlx_cascade_stamp", True)
    return _init


def _make_stamped_extend_cache(orig):
    """_extend_cache lifts B=1 caches via merge([ca]), which drops
    instance attrs; carry the stamps across the whole merge."""

    def _extend_cache(a, b):
        stamps = [
            (getattr(ca, "_gmlx_cascade", None),
             getattr(cb, "_gmlx_cascade", None))
            for ca, cb in zip(a, b)
        ]
        out = orig(a, b)
        # All layers of one batch normally share the same token-byte stamps;
        # compute the merged prefix once per distinct stamp pair.
        memo: dict = {}
        for oc, (sa, sb) in zip(out, stamps):
            if sa is None or sb is None:
                merged = None
            else:
                ta = sa.get("tok")
                tb = sb.get("tok")
                key = (
                    sa.get("P"),
                    tuple(id(r) for r in ta) if ta else (),
                    sb.get("P"),
                    tuple(id(r) for r in tb) if tb else (),
                )
                if key in memo:
                    cached = memo[key]
                    merged = None if cached is None else dict(cached)
                else:
                    merged = _cascade_merge(sa, sb)
                    memo[key] = merged
            if merged is None:
                oc.__dict__.pop("_gmlx_cascade", None)
            else:
                oc._gmlx_cascade = merged
        return out

    setattr(_extend_cache, "_gmlx_orig", orig)
    setattr(_extend_cache, "_gmlx_cascade_stamp", True)
    return _extend_cache


def install_cascade_stamp() -> bool:
    """Stamp shared-prefix batches at formation (PromptProcessingBatch)
    and keep stamps alive across admission merges (_extend_cache lift).
    Token-currency: works for cold, warm, and mixed batches on every
    cache mode, including hybrid models whose APC is exact-snapshot
    only. Idempotent; no-op when GMLX_CASCADE_SDPA=0."""
    global _installed_stamp
    if not env_bool("GMLX_CASCADE_SDPA", True):
        return False
    if _installed_stamp:
        return True
    try:
        from gmlx._vendor.mlx_vlm.generate import ar
    except ImportError:
        return False
    ppb = getattr(ar, "PromptProcessingBatch", None)
    ext = getattr(ar, "_extend_cache", None)
    if ppb is None or ext is None:
        return False
    if not wrapped_with(ppb.__init__, "_gmlx_cascade_stamp"):
        ppb.__init__ = _make_stamped_ppb_init(ppb.__init__)
    if not wrapped_with(ext, "_gmlx_cascade_stamp"):
        ar._extend_cache = _make_stamped_extend_cache(ext)
    _installed_stamp = True
    return True
