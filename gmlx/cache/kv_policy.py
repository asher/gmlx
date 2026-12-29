"""KV quantization policy resolver.

One verdict per (constructed cache stack, kv params, batch mode). Every
entry point that owns a stack (serve residency, CLI run, chat REPL, MTP
spec-cache build) resolves here and acts on the verdict, so engagement,
logging, and memory pricing all read the same object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gmlx.cache import refusals

VALID_BITS = (2, 3, 4, 6, 8)
VALID_GROUPS = (32, 64, 128)
FP16_BPE = 2.0

# Schemes: uniform = affine per-group scale/bias, kvarn =
# variance-normalized plus Hadamard rotation (gmlx/cache/kvarn_cache.py).
SCHEMES = ("uniform", "kvarn")
# The values a user may set. auto picks one of SCHEMES per model
# (auto_kv_scheme); everywhere past that choice, an unset scheme is auto.
SCHEME_CHOICES = ("auto",) + SCHEMES

# kvarn record geometry. Mirrors the cache module's constants, which stay
# authoritative; kv_policy keeps them local so the resolver imports no
# kernel-backed module until a kvarn boot actually needs one.
KVARN_GROUP = 128
KVARN_SINK = 128
KVARN_WIDTHS = (2, 3, 4, 5, 6, 8)
KVARN_TAIL = 1024

# Layer kinds: kv = growing attention KV (quantizable), window =
# size-capped sliding window, state = recurrent state, pool = packs at
# rest via quantize_storage, optout = declares kv_quant_unsupported,
# other = unrecognized (held fp16).
_KINDS = ("kv", "window", "state", "pool", "optout", "other")


def packed_bytes_per_element(bits: int, group_size: int) -> float:
    """Affine-packed KV cost: payload plus one fp16 scale and bias per
    group. 8-bit g64 = 1.0625, 4-bit g32 = 0.625."""
    return bits / 8.0 + 4.0 / group_size


def note_once(model, key: str) -> bool:
    """True the first time ``key`` is noted on this model object. One-shot
    log lines key on the model, not the process: a second resident model
    gets its own line."""
    seen = getattr(model, "_gmlx_kv_noted", None)
    if not isinstance(seen, set):
        seen = set()
        try:
            model._gmlx_kv_noted = seen
        except Exception:
            return True
    if key in seen:
        return False
    seen.add(key)
    return True


def kvarn_bytes_per_element(bits: int, value_bits=None) -> float:
    """kvarn record cost: codes at the mean K/V width plus one fp16
    Sinkhorn axes triplet per 128-token group. 6-bit = 0.796875.

    The fp16 sink, horizon and tail are fixed-size regions, not a
    per-token cost; kvarn_fixed_tokens prices them separately.
    """
    v = bits if value_bits is None else value_bits
    return (bits + v) / 16.0 + 3.0 * FP16_BPE / KVARN_GROUP


def kvarn_fixed_tokens(tail_tokens) -> int:
    """fp16 rows a kvarn layer holds whatever the context length: the sink
    stage with its spare group, the horizon group, and the tail buffer with
    its slack. All allocated at the first token, so admission charges
    them in full."""
    from gmlx.cache.kvarn_cache import GROUP, KVarNKVCache

    tail = int(tail_tokens or 0)
    rows = KVARN_SINK + GROUP + GROUP
    return rows + (tail + KVarNKVCache.tail_slack if tail else 1)


def kvarn_step_tokens() -> int:
    """Tokens of record storage one kvarn code slab holds: slabs are
    allocated at the first token and grow by whole steps."""
    from gmlx.cache.kvarn_cache import GROUP, KVarNKVCache

    return KVarNKVCache.gcap_step * GROUP


@dataclass(frozen=True)
class KvLayerPlan:
    kind: str
    quantize: bool
    bytes_per_element: float
    pools: int = 0              # quantizable pools under the layer, any kind
    # Buffers allocated in full at the first token, as (rows, bpe) pairs.
    # kvarn's fp16 sink, horizon and tail.
    regions: tuple = ()
    # Per-token storage grows in slabs of this many tokens (0 = per token).
    step_tokens: int = 0


@dataclass(frozen=True)
class KvQuantPolicy:
    verdict: str                # full | partial | dropped | error | off
    reason: str | None
    bits: int | None
    group_size: int | None
    mode: str                   # single | batched
    per_layer: tuple = ()
    quantized_kv_start: int = 0
    start_honored: bool = True
    scheme: str = "uniform"
    value_bits: int | None = None   # kvarn value width; None = same as bits
    tail_tokens: int | None = None  # kvarn fp16 precision tail
    rotating_window: int | None = None
    pool_bits: int | None = None    # affine width pools pack at, None = none

    @property
    def n_quant(self):
        return sum(1 for p in self.per_layer if p.quantize)

    @property
    def n_held(self):
        return sum(1 for p in self.per_layer
                   if p.kind == "kv" and not p.quantize)

    @property
    def n_window(self):
        return sum(1 for p in self.per_layer if p.kind == "window")

    @property
    def n_state(self):
        return sum(1 for p in self.per_layer if p.kind == "state")

    @property
    def n_pool(self):
        return sum(p.pools for p in self.per_layer)

    def bytes_per_element_vector(self) -> list:
        return [p.bytes_per_element for p in self.per_layer]

    def regions_vector(self) -> list:
        return [p.regions for p in self.per_layer]

    def steps_vector(self) -> list:
        return [p.step_tokens for p in self.per_layer]

    @property
    def width_label(self) -> str:
        """The width clause of the [kv] line. Affine wording is pinned by
        tests and the e2e checks; kvarn renders its own."""
        if self.scheme != "uniform":
            v = self.bits if self.value_bits is None else self.value_bits
            width = (f"{self.scheme}{self.bits}" if v == self.bits
                     else f"{self.scheme} k{self.bits} v{v}")
            if self.tail_tokens is not None:
                width += f" tail={self.tail_tokens}"
            if self.rotating_window:
                width += f" window={self.rotating_window}"
            return width
        head = f"kv_bits={self.bits}"
        if self.group_size:
            head += f" group={self.group_size}"
        return head

    def summary(self) -> str:
        """The clause after the arrow in the canonical [kv] line."""
        if self.verdict == "error":
            return f"error: {self.reason}"
        if self.verdict == "dropped":
            return f"dropped: {self.reason}"
        if self.verdict == "off":
            return "off"
        n = len(self.per_layer)
        parts = [f"quantized {self.n_quant}/{n} attn layers"]
        held = []
        if self.n_held:
            held.append(f"{self.n_held} held fp16")
        if self.n_window:
            held.append(f"{self.n_window} sliding-window fp16")
        if self.n_state:
            held.append(f"{self.n_state} recurrent-state fp16")
        if held:
            parts.append(f"({', '.join(held)})")
        out = " ".join(parts)
        if self.n_pool:
            # pools lead: quantized 0/N alone reads as a no-op
            out = f"{self.n_pool} pooled at rest; " + out
        if self.quantized_kv_start and not self.start_honored:
            who = ("kvarn records" if self.scheme == "kvarn"
                   else "batch caches")
            out += (f"; quantized_kv_start={self.quantized_kv_start} "
                    f"not honored ({who} quantize from token 0)")
        return out


def _error(reason, bits, group, mode, stack, **kw):
    per = tuple(KvLayerPlan("other", False, FP16_BPE) for _ in stack)
    return KvQuantPolicy("error", reason, bits, group, mode, per, **kw)


def dropped_policy(reason, bits, group, mode, **kw) -> KvQuantPolicy:
    """A dropped verdict for paths where no stack was constructed."""
    return KvQuantPolicy("dropped", reason, bits, group, mode, (), **kw)


def off_policy(mode) -> KvQuantPolicy:
    """The verdict stamped on a model loaded without KV quantization, so
    request-time readers can tell "off" from "never resolved"."""
    return KvQuantPolicy("off", "not requested", None, None, mode, ())


def _dropped(reason, bits, group, mode, stack, kinds=None, **kw):
    per = tuple(
        KvLayerPlan(kinds[i] if kinds else "other", False, FP16_BPE)
        for i in range(len(stack)))
    return KvQuantPolicy("dropped", reason, bits, group, mode, per, **kw)


def _classify(c, types):
    if hasattr(c, "quantize_storage"):
        # An opted-out pool classifies as state, so a list of only
        # opted-out pools gets no pool verdict.
        return "pool" if getattr(c, "quantizable", True) else "state"
    if getattr(c, "kv_quant_unsupported", False):
        return "optout"
    if getattr(c, "kv_quant_scheme", None) == "kvarn":
        # An already-converted kvarn layer, rotating subclass included.
        # No live path re-resolves over one today (every call site
        # resolves a freshly built stack); without this arm a future one
        # would report "no quantizable layers", since the kvarn classes
        # derive from the base cache, not KVCache.
        return "kv"
    if getattr(c, "is_paged_window", False):
        return "window"
    if getattr(c, "is_paged", False):
        return "kv"
    if isinstance(c, types["window"]):
        return "window"
    if isinstance(c, types["kv"]):
        return "kv"
    if isinstance(c, types["state"]):
        return "state"
    inner = getattr(c, "caches", None)
    if inner is not None:
        subs = {_classify(s, types) for s in inner}
        # A kv member rules a mixed list. A pool member marks the layer
        # poolable. Side caches stay fp16 and are not priced.
        if "optout" in subs:
            return "optout"
        if "kv" in subs:
            return "kv"
        if "pool" in subs:
            return "pool"
        if subs <= {"window"}:
            return "window"
        return "state"
    return "other"


def _cache_kind_types():
    from gmlx.cache import kv_cache as kvc

    return {
        "kv": (kvc.KVCache, kvc.ChunkedKVCache, kvc.SimpleKVCache,
               kvc.BatchKVCache, kvc.QuantizedKVCache,
               kvc.BatchQuantizedKVCache),
        "window": (kvc.RotatingKVCache, kvc.BatchRotatingKVCache,
                   kvc.BufferedRotatingKVCache),
        "state": (kvc.ArraysCache, kvc.ConcatenateKVCache),
    }


def resolve_kv_quant_policy(stack, *, kv_bits, kv_group_size=64,
                            quantized_kv_start=0, scheme=None,
                            key_bits=None, value_bits=None,
                            mode="single", mtp=False, max_kv_size=None,
                            head_dim=None, can_quantize_kv=True,
                            no_kv_reason=None, tail_tokens=None,
                            rotating_window=None,
                            scheme_reason=None,
                            row_ends_ok=False) -> KvQuantPolicy:
    """Resolve the KV quantization policy for one constructed cache stack.

    stack must be the stack the engine will run, built with the same
    args. A bare make_cache() probe misses what max_kv_size builds.
    mode is the batch axis. Under uniform, MTP quantizes at B=1 and runs
    fp16 KV when batched (the packed batch cache cannot trim). Under
    kvarn, batched MTP keeps its records when the installed mlx-kquant
    takes per-row ends (row_ends_ok, 0.4.9 or later) and drops to fp16
    while batched otherwise. Layer rule: quantize growing KV layers
    except the last layer of a deep stack. Recurrent state and opt-outs
    stay fp16, and so do windows unless the scheme owns them. Pools pack
    at rest. can_quantize_kv=False limits engagement to pooled packing
    and no_kv_reason names why.

    scheme picks the packing: "uniform" is affine (bits/group_size),
    "kvarn" is variance-normalized plus rotation (bits/value_bits split
    widths, tail_tokens, and rotating_window for the windows it owns).
    scheme_reason carries a model-shaped decline the caller resolved.
    """
    stack = list(stack or [])
    if kv_bits is None:
        raise ValueError("resolve_kv_quant_policy needs kv_bits set")
    group = kv_group_size
    scheme = (scheme or "uniform").lower()
    if scheme not in SCHEMES:
        return _error(
            f"kv_quant_scheme {scheme!r} unsupported (choose from "
            f"{', '.join(SCHEMES)})",
            kv_bits, group, mode, stack)
    if key_bits is not None:
        return _error("split key/value KV bits are unsupported",
                      None, group, mode, stack)
    if scheme == "kvarn":
        return _resolve_kvarn(
            stack, kv_bits=kv_bits, value_bits=value_bits, mode=mode,
            mtp=mtp, head_dim=head_dim, tail_tokens=tail_tokens,
            rotating_window=rotating_window, group=group,
            quantized_kv_start=quantized_kv_start,
            can_quantize_kv=can_quantize_kv, no_kv_reason=no_kv_reason,
            scheme_reason=scheme_reason,
            row_ends_ok=row_ends_ok)

    fb = float(kv_bits)
    if fb != int(fb) or int(fb) not in VALID_BITS:
        return _error(
            f"kv_bits {kv_bits} unsupported (affine widths: "
            f"{', '.join(map(str, VALID_BITS))})",
            None, group, mode, stack)
    bits = int(fb)
    if group not in VALID_GROUPS:
        return _error(
            f"kv_group_size {group} unsupported (choose from "
            f"{', '.join(map(str, VALID_GROUPS))})",
            bits, None, mode, stack)
    if head_dim is not None and head_dim % group:
        return _error(
            f"head_dim {head_dim} not divisible by kv_group_size {group}",
            bits, group, mode, stack)
    if value_bits is not None:
        return _error(
            "split key/value KV bits are unsupported",
            bits, group, mode, stack)
    if not stack:
        return _error("empty cache stack", bits, group, mode, stack)

    types = _cache_kind_types()
    kinds = [_classify(c, types) for c in stack]

    if mtp and mode == "batched":
        return _dropped(
            "MTP batch rollback cannot trim packed KV; fp16 when batched",
            bits, group, mode, stack, kinds)

    quantizable = [k for k in kinds
                   if (k == "kv" and can_quantize_kv) or k == "pool"]
    if not quantizable:
        if max_kv_size is not None and "window" in kinds:
            return _error(
                "max_kv_size builds sliding-window caches that cannot "
                "quantize; drop kv_bits or max_kv_size",
                bits, group, mode, stack)
        return _dropped(
            no_kv_reason if (not can_quantize_kv and no_kv_reason)
            else "cache stack has no quantizable layers",
            bits, group, mode, stack, kinds)

    from gmlx.cache.kv_cache import kv_policy_flags

    flags = kv_policy_flags(stack)
    packed = packed_bytes_per_element(bits, group)
    per = []
    for i, kind in enumerate(kinds):
        pools = sum(1 for _ in _quantizable_pools(stack[i]))
        if kind == "kv" and can_quantize_kv and flags[i]:
            per.append(KvLayerPlan("kv", True, packed, pools))
        elif kind == "pool":
            per.append(KvLayerPlan("pool", False, packed, pools))
        else:
            per.append(KvLayerPlan(kind, False, FP16_BPE, pools))

    hetero = any(k in ("window", "state", "optout", "other") for k in kinds)
    verdict = "partial" if hetero else "full"
    # Batch caches quantize at construction. Only the single-stream
    # converter honors a nonzero start.
    honored = mode == "single" or not quantized_kv_start
    return KvQuantPolicy(verdict, None, bits, group, mode, tuple(per),
                         quantized_kv_start=int(quantized_kv_start or 0),
                         start_honored=honored, pool_bits=bits)


def _kvarn_owns(c, kind, rotating_window, batched=False):
    """True when kvarn takes this layer. Rotating layers convert only for
    the window the caller built them at: a model's own SWA stack keeps its
    windows fp16, while a --max-kv-size stack on a make_cache-less model
    converts throughout. In batched mode any growing KV layer counts --
    serve's batch seam constructs BatchKVarNKVCache itself, so the class
    on the probe stack says nothing about what it will build."""
    from gmlx.cache.kv_cache import RotatingKVCache
    from gmlx.cache.kvarn_cache import convertible_kv_types

    if kind == "kv":
        # A CacheList layer classifies "kv" through its members, but the
        # batch seam has no kvarn container for it.
        leaf = getattr(c, "caches", None) is None
        return ((batched and leaf)
                or type(c) in convertible_kv_types()
                or getattr(c, "kv_quant_scheme", None) == "kvarn")
    if kind != "window" or not rotating_window:
        return False
    return (type(c) is RotatingKVCache
            and int(getattr(c, "max_size", 0) or 0) == int(rotating_window))


def _resolve_kvarn(stack, *, kv_bits, value_bits, mode, mtp, head_dim,
                   tail_tokens, rotating_window, group,
                   quantized_kv_start, can_quantize_kv, no_kv_reason,
                   scheme_reason, row_ends_ok=False) -> KvQuantPolicy:
    """The kvarn arm of resolve_kv_quant_policy."""
    from gmlx.cache.kvarn_cache import HEAD_DIMS, ensure_registered

    k_bits = int(kv_bits)
    v_bits = k_bits if value_bits is None else int(value_bits)
    tail = KVARN_TAIL if tail_tokens is None else int(tail_tokens)
    extra: dict[str, Any] = dict(scheme="kvarn", value_bits=v_bits,
                                 tail_tokens=tail,
                                 rotating_window=rotating_window)

    def err(reason):
        return _error(reason, k_bits, None, mode, stack, **extra)

    if k_bits not in KVARN_WIDTHS or v_bits not in KVARN_WIDTHS:
        return err("kvarn bits must be one of "
                   f"{', '.join(map(str, KVARN_WIDTHS))}")
    if tail < 0 or tail % KVARN_GROUP:
        return err(f"kv_tail_tokens must be a multiple of {KVARN_GROUP} "
                   "(0 disables)")
    if rotating_window is not None:
        floor = KVARN_GROUP + max(tail, KVARN_GROUP) + KVARN_GROUP
        if int(rotating_window) < floor:
            return err(
                f"max_kv_size {rotating_window} is below the kvarn window "
                f"floor ({floor} = sink {KVARN_GROUP} + tail "
                f"{max(tail, KVARN_GROUP)} + {KVARN_GROUP}); raise it or "
                "lower kv_tail_tokens")
    if not stack:
        return err("empty cache stack")

    def drop(reason, kinds=None):
        return _dropped(reason, k_bits, None, mode, stack, kinds, **extra)

    if scheme_reason:
        return drop(scheme_reason)
    if head_dim is not None and int(head_dim) not in HEAD_DIMS:
        return drop(f"head_dim {head_dim} (kvarn supports "
                    f"{'/'.join(map(str, HEAD_DIMS))})")

    ensure_registered()
    types = _cache_kind_types()
    kinds = [_classify(c, types) for c in stack]

    if mtp and mode == "batched" and not row_ends_ok:
        return drop(
            "kvarn batched MTP needs mlx-kquant 0.4.9 or later (per-row "
            "ends); fp16 when batched",
            kinds)

    n = len(kinds)
    owns = [can_quantize_kv and _kvarn_owns(stack[i], kinds[i],
                                            rotating_window,
                                            mode == "batched")
            for i in range(n)]
    # kvarn packs records, not pool storage; a pool arms only when the
    # requested width is also a valid affine width.
    pool_bits = k_bits if k_bits in VALID_BITS else None
    if not any(owns) and not (pool_bits and "pool" in kinds):
        return drop(
            no_kv_reason if (not can_quantize_kv and no_kv_reason)
            else "cache stack has no kvarn-convertible layers", kinds)

    from gmlx.cache.kv_cache import kv_policy_flags

    flags = kv_policy_flags(stack)
    record = kvarn_bytes_per_element(k_bits, v_bits)
    regions = ((kvarn_fixed_tokens(tail), FP16_BPE),)
    step = kvarn_step_tokens()
    per = []
    for i, kind in enumerate(kinds):
        pools = (sum(1 for _ in _quantizable_pools(stack[i]))
                 if pool_bits else 0)
        if owns[i] and flags[i]:
            # A converted window is a kvarn record like any other; the
            # summary counts it as quantized, not as held fp16.
            per.append(KvLayerPlan("kv", True, record, pools, regions, step))
        elif kind == "pool":
            per.append(KvLayerPlan("pool", False,
                                   packed_bytes_per_element(k_bits, group)
                                   if pool_bits else FP16_BPE, pools))
        else:
            per.append(KvLayerPlan(kind, False, FP16_BPE, pools))

    # Same reading as the affine arm: the carve-out alone is still a full
    # application. Only a layer the scheme cannot take makes it partial.
    hetero = any(not owns[i] and kinds[i] != "pool" for i in range(n))
    honored = not quantized_kv_start
    # Pools pack affine, so the group rides along only when they arm.
    return KvQuantPolicy("partial" if hetero else "full", None, k_bits,
                         group if pool_bits else None, mode, tuple(per),
                         quantized_kv_start=int(quantized_kv_start or 0),
                         start_honored=honored, pool_bits=pool_bits,
                         **extra)


def kv_line(model_id, policy: KvQuantPolicy) -> str:
    """The canonical engagement line, identical across serve, run, chat.
    ``model_id`` may be None on single-model CLI paths."""
    head = f"[kv] {model_id}: " if model_id else "[kv] "
    return f"{head}{policy.width_label} -> {policy.summary()}"


def attention_sinks(model) -> bool:
    """Whether any attention layer of ``model`` adds per-head sink logits
    (gpt-oss). Neither quantized attention has a sink term: mlx-lm's and
    mlx-vlm's affine SDPA raise on one, and so does the kvarn route."""
    lm = getattr(model, "language_model", model)
    return any(getattr(attn, "sinks", None) is not None
               for attn in _layer_attentions(lm))


def attention_softcap(model) -> bool:
    """Whether any attention layer of ``model`` caps its scores with a
    logit softcap (gemma 2). That attention builds its scores by hand from
    what the cache returns, and the kvarn route has no softcap term."""
    lm = getattr(model, "language_model", model)
    return any(getattr(attn, "attn_logit_softcapping", None)
               for attn in _layer_attentions(lm))


def attention_kv_decline(model) -> str | None:
    """Why this model's attention cannot read an affine-quantized cache, or
    None. The mlx-lm MLA attention (DeepSeek-V3, Kimi-K2) and the ones
    ported from it score the latent cache by matmul, straight off what
    update_and_fetch returns, and an attention with sinks reaches a
    quantized SDPA that raises on them. Every layer is checked, because a
    hybrid such as Kimi-K3 opens on linear-attention layers, and every
    attention of a layer that holds a list of them (LongCat-Flash). An
    attention that reads a quantized cache itself sets reads_quantized_kv."""
    lm = getattr(model, "language_model", model)
    for attn in _layer_attentions(lm):
        if getattr(attn, "reads_quantized_kv", False):
            continue
        if hasattr(attn, "kv_a_proj_with_mqa"):
            return (f"{_model_type(lm) or 'MLA'} attention reads the latent "
                    "cache directly; KV stays fp16")
        if getattr(attn, "sinks", None) is not None:
            return (f"{_model_type(lm) or 'this'} attention has sinks, which "
                    "quantized attention cannot read; KV stays fp16")
    return None


def _layer_attentions(lm):
    """Each attention module of ``lm``'s layers, the members of a layer's
    list of attentions included."""
    for layer in getattr(lm, "layers", None) or []:
        attn = getattr(layer, "self_attn", None)
        for a in attn if isinstance(attn, (list, tuple)) else (attn,):
            if a is not None:
                yield a


def _model_type(lm) -> str | None:
    for src in (lm, getattr(lm, "args", None), getattr(lm, "config", None)):
        mt = (src.get("model_type") if isinstance(src, dict)
              else getattr(src, "model_type", None))
        if mt:
            return mt
    return None


def resolve_and_report(stack, *, model_id=None, **kwargs) -> KvQuantPolicy:
    """Resolve, print the canonical [kv] line to stderr, exit 2 on error.
    The caller handles a dropped verdict."""
    import sys

    policy = resolve_kv_quant_policy(stack, **kwargs)
    print(kv_line(model_id, policy), file=sys.stderr)
    if policy.verdict == "error":
        raise SystemExit(2)
    return policy


class KvAutoError(ValueError):
    """auto cannot honor the width: only kvarn has it, and kvarn cannot
    take this model."""


def auto_kv_scheme(model, *, kv_bits, stack=None, kinds=None, mtp=False,
                   drafter=None, decline=None, kv_group_size=None,
                   quantized_kv_start=None, kv_tail_tokens=None,
                   rotating_window=None, kvarn_reason=None,
                   spec_reason=None) -> tuple[str, str]:
    """The scheme ``auto`` picks for ``model`` at ``kv_bits``, and why.

    kvarn on a stack that mixes growing attention KV with recurrent state
    or sliding windows, where it decodes as fast as affine and the
    checkpoint prompt cache can store it, and on the rolling window that
    ``rotating_window`` (run and chat --max-kv-size) builds, which affine
    cannot quantize. Affine on full-attention stacks, where it decodes
    faster and the block prompt cache can reuse part of a prompt, and
    wherever kvarn would decline, so that a width the user asked for is
    never dropped to fp16 by the default. A flag that only one scheme
    reads picks that scheme, unless kvarn cannot take the model; a width
    only kvarn has then raises KvAutoError, except under float32
    activations, where auto picks kvarn and its decline keeps the KV fp16.

    ``decline`` names a path of the caller that has no kvarn cache.
    ``kinds`` (the _classify kinds of each cache) stands in for
    ``stack`` when only a header geometry is known; ``kvarn_reason``
    then stands in for the model-shape check. ``mtp`` adds the declines
    of the speculative target, which ``spec_reason`` supplies when the
    caller has no model.
    """
    import os

    if decline:
        return "uniform", decline
    if kv_bits is not None and float(kv_bits) != int(float(kv_bits)):
        return "uniform", "a fractional width"
    width = None if kv_bits is None else int(float(kv_bits))
    kvarn_flag = None
    if os.environ.get("GMLX_KVARN_BITS", "").strip():
        kvarn_flag = "GMLX_KVARN_BITS is set"
    elif kv_tail_tokens is not None and int(kv_tail_tokens) != KVARN_TAIL:
        kvarn_flag = "--kv-tail-tokens is set"
    elif width is not None and width not in VALID_BITS:
        kvarn_flag = f"affine has no {width}-bit width"
    affine_flag = None
    if quantized_kv_start:
        affine_flag = "--quantized-kv-start is set"
    elif kv_group_size is not None and int(kv_group_size) != 64:
        affine_flag = "--kv-group-size is set"

    lm = getattr(model, "language_model", None) or model
    rolling = None
    if rotating_window is not None and model is not None:
        from gmlx.cache.kvarn_cache import kvarn_rotating_window

        # Only a model without its own make_cache gets the window.
        rolling = kvarn_rotating_window(model, rotating_window)
    if kinds is None:
        make = getattr(lm, "make_cache", None)
        if stack is None and make is not None:
            stack = make()
        if stack is None:
            # mlx-lm builds plain KV for a model without make_cache.
            kinds = ["kv"]
        else:
            types = _cache_kind_types()
            kinds = [_classify(c, types) for c in stack]
    kinds = set(kinds)

    def kvarn_decline():
        nonlocal kvarn_reason, spec_reason
        if kvarn_reason is None and model is not None:
            from gmlx.cache.kvarn_cache import kvarn_unsupported

            kvarn_reason = kvarn_unsupported(model)
        if kvarn_reason:
            return kvarn_reason
        if rolling is not None:
            tail = (KVARN_TAIL if kv_tail_tokens is None
                    else int(kv_tail_tokens))
            floor = KVARN_GROUP + max(tail, KVARN_GROUP) + KVARN_GROUP
            if rolling < floor:
                return (f"--max-kv-size {rolling} is below the kvarn "
                        f"window floor {floor}")
        if not mtp:
            return None
        if "window" in kinds:
            return ("a sliding-window stack under speculative decoding")
        if drafter is not None and getattr(drafter, "uses_shared_kv", True):
            return ("the drafter reads the target KV back, which kvarn "
                    "records cannot supply")
        if spec_reason is None and model is not None:
            from gmlx.spec.kv_quant import _kvarn_spec_reason

            # Both holders: the verify hooks sit on either one.
            spec_reason = _kvarn_spec_reason(model)
        return spec_reason or None

    if kvarn_flag:
        no = kvarn_decline()
        if no is None:
            return "kvarn", kvarn_flag
        if width is not None and width not in VALID_BITS:
            from gmlx.cache.kvarn_cache import FLOAT32_REASON

            if no == FLOAT32_REASON:
                # These loads ran before kvarn declined float32. kvarn's
                # own decline keeps their KV fp16 with one line.
                return "kvarn", kvarn_flag
            raise KvAutoError(
                f"--kv-bits {width} needs kvarn, which cannot take this "
                f"model: {no}")
        return "uniform", f"kvarn cannot take it: {no}"
    if affine_flag:
        return "uniform", affine_flag
    if "kv" not in kinds:
        return "uniform", "no growing attention layers"
    if rolling is None and not kinds & {"state", "window"}:
        return "uniform", "full attention, where affine decodes faster"
    no = kvarn_decline()
    if no:
        return "uniform", f"kvarn cannot take it: {no}"
    if rolling is not None:
        return "kvarn", ("--max-kv-size keeps a rolling window, which only "
                         "kvarn quantizes")
    return "kvarn", ("recurrent or sliding-window layers, where kvarn is as "
                     "fast and keeps the prompt cache")


def auto_line(model_id, scheme: str, reason: str) -> str:
    """The one line that names what auto picked, beside the [kv] line."""
    head = f"[kv] {model_id}: " if model_id else "[kv] "
    label = "affine" if scheme == "uniform" else scheme
    return f"{head}auto picked {label}: {reason}"


def pick_scheme(scheme, model, *, kv_bits, model_id=None, **kwargs):
    """``scheme`` when the user set one, else what auto picks, with the
    auto line printed to stderr. Off (kv_bits None) stays unset. A width
    auto cannot honor exits 2, as an error verdict does."""
    import sys

    if scheme not in (None, "auto"):
        return scheme
    if kv_bits is None:
        return None
    try:
        picked, reason = auto_kv_scheme(model, kv_bits=kv_bits, **kwargs)
    except KvAutoError as e:
        head = f"[kv] {model_id}: " if model_id else "[kv] "
        print(f"{head}error: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    print(auto_line(model_id, picked, reason), file=sys.stderr)
    return picked


_HELD_CLASSES: dict = {}


def _held_to_quantized(self):
    raise AttributeError("held fp16 by kv policy")


def hold_fp16(c):
    """Rebind a fresh cache to a subclass that hides to_quantized, so
    hasattr-gated converters leave the layer fp16. The subclass also
    carries the refusals in gmlx.cache.refusals, so the isinstance-gated
    arms of mlx-vlm's KV quantizer and batch constructor leave it alone.
    A kv_policy_exempt side cache already refuses conversion and keeps its
    own batch and extract members, so it is returned as is."""
    if (not hasattr(c, "to_quantized")
            or getattr(c, "kv_policy_exempt", False)):
        return c
    cls = type(c)
    held = _HELD_CLASSES.get(cls)
    if held is None:
        held = type("Fp16Held" + cls.__name__, (cls,),
                    {"to_quantized": property(_held_to_quantized),
                     # The base class's append, so its route with it.
                     "_kv_routed": getattr(cls, "_kv_routed", False),
                     "_kv_grid": getattr(cls, "_kv_grid", False),
                     **refusals.MEMBERS})
        _HELD_CLASSES[cls] = held
    out = held.__new__(held)
    out.__dict__.update(c.__dict__)
    return out


def _quantizable_pools(c):
    """Yield the quantizable pools under c, recursing into cache lists.
    Opted-out pools are skipped."""
    inner = getattr(c, "caches", None)
    if inner is not None:
        for s in inner:
            yield from _quantizable_pools(s)
    elif hasattr(c, "quantize_storage") and getattr(c, "quantizable", True):
        yield c


def _arm_pools(c, bits, group) -> int:
    n = 0
    for p in _quantizable_pools(c):
        p.quantize_storage(group_size=group, bits=bits)
        n += 1
    return n


def _convert_leaf(c, kind, policy: KvQuantPolicy):
    if policy.scheme != "kvarn":
        return c.to_quantized(group_size=policy.group_size,
                              bits=policy.bits)
    from gmlx.cache.kvarn_cache import KVarNKVCache, KVarNRotatingKVCache

    # A kvarn policy that converts a leaf always carries its key width.
    k = int(policy.bits or 0)
    v = k if policy.value_bits is None else policy.value_bits
    cls = KVarNRotatingKVCache if kind == "window" else KVarNKVCache
    out = cls.from_cache(c, k_bits=k, v_bits=v,
                         tail_tokens=policy.tail_tokens or 0)
    return out


def quantize_kv_members(c, policy: KvQuantPolicy):
    """Convert the growing KV caches under c per the policy's scheme,
    descending into cache lists. Returns (cache, n). State and opt-out
    members stay fp16, and so do windows the scheme does not own."""
    types = _cache_kind_types()
    kind = _classify(c, types)
    if kind not in ("kv", "window"):
        return c, 0
    inner = getattr(c, "caches", None)
    if inner is None:
        if getattr(c, "kv_quant_scheme", None) is not None:
            return c, 0        # already converted
        if policy.scheme == "kvarn":
            if not _kvarn_owns(c, kind, policy.rotating_window):
                return c, 0
        elif kind != "kv":
            return c, 0
        return _convert_leaf(c, kind, policy), 1
    subs, n = [], 0
    replaced_subs = []
    for s in inner:
        sub, k = quantize_kv_members(s, policy)
        subs.append(sub)
        if sub is not s:
            replaced_subs.append((s, sub))
        n += k
    c.caches = tuple(subs)
    if replaced_subs:
        from gmlx.cache.kv_cache import release_prompt_cache

        for old_sub, new_sub in replaced_subs:
            release_prompt_cache(old_sub, exclude=new_sub)
    return c, n


def arm_stack(stack, policy: KvQuantPolicy, hold=True) -> int:
    """Conform a freshly built stack to the policy in place. Returns the
    number of pools armed. Held fp16 layers lose to_quantized so
    converters skip them. Quantizable pools arm at-rest packing on every
    layer, not only pool-kind ones: a kv member rules a mixed list, so
    its pools would otherwise stay fp16. hold=False arms pools only.
    Holds stay top-level: converters iterate only the top of the
    stack. Under a non-affine scheme nothing duck-types to_quantized, so
    holds are skipped: rebinding the class there would only hide the
    layer from the scheme's own converter."""
    if policy.verdict not in ("full", "partial"):
        return 0
    armed = 0
    for i, plan in enumerate(policy.per_layer):
        if policy.pool_bits:
            armed += _arm_pools(stack[i], policy.pool_bits,
                                policy.group_size or 64)
        if hold and policy.scheme == "uniform" and not plan.quantize:
            stack[i] = hold_fp16(stack[i])
    return armed


def quantize_stack(stack, policy: KvQuantPolicy) -> tuple:
    """Arm pools and convert the planned layers now, in place. Returns
    (pools armed, caches converted). Paths with a later kv-kwargs
    converter use arm_stack with holds instead."""
    if policy.verdict not in ("full", "partial"):
        return 0, 0
    from gmlx.cache.kv_cache import release_prompt_cache

    armed = arm_stack(stack, policy, hold=False)
    n = 0
    for i, plan in enumerate(policy.per_layer):
        if plan.quantize:
            old = stack[i]
            new_c, k = quantize_kv_members(old, policy)
            stack[i] = new_c
            if new_c is not old:
                release_prompt_cache(old, exclude=stack)
            n += k
    return armed, n
