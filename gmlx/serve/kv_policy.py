"""Serve-side KV quantization policy: resolved once per model at load.

The residency build calls resolve_for_load inside the per-model env
window. The result rides on the entry and the ResponseGenerator, so
the memory preflight, /v1/models, and the engagement log read the same
object. An error verdict fails residency with the reason.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any

from gmlx.serve.mem_preflight import _get, _lm_config
from gmlx.cache.kv_policy import (KvAutoError, KvQuantPolicy, auto_kv_scheme,
                                  auto_line, dropped_policy, kv_line,
                                  attention_kv_decline, off_policy,
                                  resolve_kv_quant_policy)

_log = logging.getLogger(__name__)

RG_ATTR = "_gmlx_kv_policy"


class KvPolicyError(RuntimeError):
    """kv quantization config cannot run. The model fails residency."""


@dataclass(frozen=True)
class ServeKvPolicy:
    single: KvQuantPolicy
    batched: KvQuantPolicy
    # Why auto picked the scheme; None when the scheme was set.
    auto: str | None = None

    def pricing_vector(self):
        """Per-layer bytes-per-element for admission (batched mode)."""
        return self.batched.bytes_per_element_vector()

    def region_vector(self):
        """Per-layer fixed resident regions for admission: batched mode,
        or, when batching dropped the scheme (MTP), the single-stream
        policy's rows plus one record slab per converted layer. A B=1
        kvarn stack holds those from the first token, beside the fp16
        growth the batched price already charges."""
        vec = self.batched.regions_vector()
        s = self.single
        if (any(vec) or self.batched.verdict in ("full", "partial")
                or s.verdict not in ("full", "partial")
                or s.scheme == "uniform"):
            return vec
        return [p.regions + ((p.step_tokens, p.bytes_per_element),)
                if p.quantize and p.step_tokens else p.regions
                for p in s.per_layer]

    def step_vector(self):
        """Per-layer record slab sizes for admission (batched mode)."""
        return self.batched.steps_vector()

    def to_json(self) -> dict:
        """The /v1/models kv_quant field. verdict_batched is separate:
        MTP models quantize at B=1 and run fp16 when batched."""
        s, b = self.single, self.batched
        out = {
            "scheme": s.scheme,
            "bits": s.bits,
            "group_size": s.group_size,
            "layers_quantized": s.n_quant,
            "layers_fp16": len(s.per_layer) - s.n_quant,
            "verdict": s.verdict,
            "verdict_batched": b.verdict,
        }
        if s.scheme != "uniform":
            # bits is the key width under a split-width scheme, so the
            # value width is always reported beside it.
            out["value_bits"] = (s.bits if s.value_bits is None
                                 else s.value_bits)
            out["tail_tokens"] = s.tail_tokens
        if s.reason:
            out["reason"] = s.reason
        if b.verdict != s.verdict and b.reason:
            out["batched_reason"] = b.reason
        if self.auto:
            out["auto"] = self.auto
        return out


def _probe_stack(model):
    lm = getattr(model, "language_model", None) or model
    make = getattr(lm, "make_cache", None)
    if callable(make):
        return make()
    from gmlx.cache.kv_cache import KVCache

    return [KVCache() for _ in lm.layers]


def _config_head_dim(model):
    c = _lm_config(model)
    head_dim = _get(c, "head_dim")
    if not head_dim:
        # MLA: the cache holds keys at nope + rope and values at v_head_dim;
        # a group must divide both. hidden // heads is neither.
        nope, rope, v = (_get(c, k) for k in
                         ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
        if nope and rope and v:
            head_dim = math.gcd(int(nope) + int(rope), int(v))
    if not head_dim:
        heads = _get(c, "num_attention_heads")
        hidden = _get(c, "hidden_size")
        if heads and hidden:
            head_dim = hidden // heads
    return head_dim if isinstance(head_dim, int) and head_dim > 0 else None


def _serve_tail_tokens(model_id: str = "") -> int:
    """The kvarn precision tail from the per-model load window
    (KV_TAIL_TOKENS); upstream carries no attribute for it. Malformed
    text fails the boot like a malformed KV_BITS."""
    from gmlx.cache.kvarn_cache import parse_tail_tokens

    try:
        return parse_tail_tokens(os.environ.get("KV_TAIL_TOKENS"))
    except ValueError as e:
        raise KvPolicyError(f"[kv] {model_id}: {e}") from None


def _load_window_scheme(rg, model_id: str = "", kv_bits=None,
                        mtp: bool = False) -> tuple[str, str | None]:
    """The scheme this model loads under and, when auto picked it, why.
    rg agrees with the scheme on return.

    Upstream freezes runtime.config.kv_quant_scheme from the process env
    at server start, and app.py's ``cfg.kv_quant_scheme or
    get_kv_quant_scheme()`` cannot fall through it -- the default is the
    non-empty string "uniform". So a per-model ``load:`` key never
    reaches the generator on its own. The env window is the per-model
    truth, exactly as it is for KV_BITS; rg is corrected here because
    upstream's batch construction gates ``_make_cache`` on the attribute,
    not on the policy. An unset or ``auto`` KV_QUANT_SCHEME picks per
    model when ``kv_bits`` (upstream's parse, None when off) asks for
    quantization, and stays affine otherwise.
    """
    scheme = (os.environ.get("KV_QUANT_SCHEME") or "").strip().lower()
    reason = None
    if scheme in ("", "auto"):
        scheme = "uniform"
        if kv_bits is not None:
            scheme, reason = _auto_scheme(rg, model_id, kv_bits, mtp)
            _log.info(auto_line(model_id, scheme, reason))
    if getattr(rg, "kv_quant_scheme", None) != scheme:
        try:
            rg.kv_quant_scheme = scheme
        except Exception:
            _log.warning("[kv] cannot set kv_quant_scheme on the generator; "
                         "batch caches will build %r",
                         getattr(rg, "kv_quant_scheme", None), exc_info=True)
    return scheme, reason


def _auto_scheme(rg, model_id, kv_bits, mtp):
    """auto_kv_scheme for a served model, with the window's flags."""

    def _int_env(name):
        raw = (os.environ.get(name) or "").strip()
        try:
            return int(raw) if raw else None
        except ValueError:
            # The resolve that follows names the malformed value.
            return None

    tail = (_serve_tail_tokens(model_id)
            if (os.environ.get("KV_TAIL_TOKENS") or "").strip() else None)
    try:
        return auto_kv_scheme(
            rg.model, kv_bits=kv_bits, stack=_probe_stack(rg.model),
            mtp=mtp, kv_group_size=_int_env("KV_GROUP_SIZE"),
            quantized_kv_start=_int_env("QUANTIZED_KV_START"),
            kv_tail_tokens=tail)
    except KvAutoError as e:
        raise KvPolicyError(f"[kv] {model_id}: {e}") from None


def resolve_for_load(rg, model_id: str):
    """Resolve both batch modes for a freshly built ResponseGenerator.

    Returns the ServeKvPolicy (also stamped on rg), or None when kv
    quantization is not requested. Raises KvPolicyError on an error
    verdict. Must run inside the model's env window: KV_BITS in
    os.environ distinguishes off from a generator built without the
    width it asks for.
    """
    requested = os.environ.get("KV_BITS")
    try:
        req_val = float(requested) if requested else 0.0
    except ValueError:
        # Upstream parses the same var, so a live rg.kv_bits never
        # coexists with an unparseable KV_BITS.
        raise KvPolicyError(
            f"[kv] {model_id}: KV_BITS={requested!r} is not a number")
    bits = getattr(rg, "kv_bits", None)
    mtp = bool(getattr(rg, "draft_model_path", None)
               or os.environ.get("MLX_VLM_GGUF_SPECULATIVE") == "1")
    scheme, auto = _load_window_scheme(rg, model_id, bits, mtp)
    if bits is None and scheme != "kvarn":
        if req_val:
            # The generator was built without the width the window asks
            # for, so its caches run fp16 and the policy must say so.
            reason = "the generator was built without kv_bits"
            b = int(req_val)
            pol = ServeKvPolicy(
                dropped_policy(reason, b, rg.kv_group_size, "single"),
                dropped_policy(reason, b, rg.kv_group_size, "batched"))
            setattr(rg, RG_ATTR, pol)
            # Warm merges read the model stamp and must stay float
            # here: live caches run fp16.
            _stamp_model(rg, pol, model_id)
            _log.warning(kv_line(model_id, pol.single))
            return pol
        # Off is stamped too: request-time readers (the B=1 MTP spec
        # cache) must not fall back to another model's boot env.
        _stamp_model(rg, ServeKvPolicy(off_policy("single"),
                                       off_policy("batched")), model_id)
        return None

    # Per-model load key: upstream froze rg.quantized_kv_start from the
    # process env at server start, with its own 5000 default, so the window
    # is the truth. Unset means 0, as on run and chat.
    start_env = os.environ.get("QUANTIZED_KV_START")
    start = 0
    if start_env not in (None, ""):
        try:
            start = int(start_env)
        except ValueError:
            raise KvPolicyError(
                f"[kv] {model_id}: QUANTIZED_KV_START={start_env!r} is not "
                "an integer")
    try:
        rg.quantized_kv_start = start
    except Exception:
        _log.warning("[kv] cannot set quantized_kv_start on the "
                     "generator", exc_info=True)
    stack = _probe_stack(rg.model)
    kw: dict[str, Any] = dict(
        kv_bits=bits,
        kv_group_size=getattr(rg, "kv_group_size", 64),
        quantized_kv_start=getattr(rg, "quantized_kv_start", 0),
        scheme=scheme,
        key_bits=getattr(rg, "kv_key_bits", None),
        value_bits=getattr(rg, "kv_value_bits", None),
        mtp=mtp,
        head_dim=_config_head_dim(rg.model),
    )
    if scheme == "kvarn":
        # kvarn owns its widths: KV_KEY_BITS/KV_VALUE_BITS when set, else
        # the GMLX_KVARN_BITS split, else KV_BITS from the window (default
        # 6), independent of upstream's kv_bits parse.
        # rotating_window stays None: serve's MAX_KV_SIZE only caps the
        # request context budget, it never builds a rotating stack.
        from gmlx.cache.kvarn_cache import kvarn_resolve_kwargs

        kw["key_bits"] = None
        kw.update(kvarn_resolve_kwargs(
            rg.model, int(req_val) if req_val else None,
            key_bits=getattr(rg, "kv_key_bits", None),
            value_bits=getattr(rg, "kv_value_bits", None),
            tail_tokens=_serve_tail_tokens(model_id)))
    decline = attention_kv_decline(rg.model)
    if decline is not None:
        kw.update(can_quantize_kv=False, no_kv_reason=decline)
    pol = ServeKvPolicy(
        resolve_kv_quant_policy(stack, mode="single", **kw),
        resolve_kv_quant_policy(_probe_stack(rg.model), mode="batched",
                                **kw),
        auto,
    )
    if pol.single.verdict == "error" or pol.batched.verdict == "error":
        bad = pol.single if pol.single.verdict == "error" else pol.batched
        raise KvPolicyError(kv_line(model_id, bad))
    if (scheme != "kvarn" and pol.single.verdict == "dropped"
            and pol.batched.verdict == "dropped"):
        # Upstream builds its affine batch caches from rg.kv_bits, not
        # from the policy, so a drop must clear it to keep the cache fp16.
        try:
            rg.kv_bits = None
        except Exception:
            _log.warning("[kv] cannot clear kv_bits on the generator; "
                         "batch caches will quantize", exc_info=True)
    setattr(rg, RG_ATTR, pol)
    _stamp_model(rg, pol, model_id)
    _log.info(kv_line(model_id, pol.single))
    if pol.batched.verdict != pol.single.verdict:
        _log.info(kv_line(model_id, pol.batched)
                  + " (when batched)")
    return pol


def _stamp_model(rg, pol, model_id):
    """The batch worker reads the policy off batch.model. The residency
    proxy does not cross threads. Model and language model both carry
    it: the cache builders disagree on which one they are handed."""
    try:
        setattr(rg.model, RG_ATTR, pol)
        lm = getattr(rg.model, "language_model", None)
        if lm is not None:
            setattr(lm, RG_ATTR, pol)
    except Exception:
        _log.warning("[kv] %s: model stamp failed; warm merges see no "
                     "policy (stay fp16)", model_id, exc_info=True)


def pricing_vector(rg, num_layers: int):
    """The admission bytes-per-element vector for rg, or None for
    uniform pricing. Length-checked against the config layer count."""
    pol = getattr(rg, RG_ATTR, None)
    if pol is None:
        return None
    vec = pol.pricing_vector()
    return vec if len(vec) == num_layers else None


def region_vector(rg, num_layers: int):
    """The admission fixed-region vector for rg, or None when the scheme
    holds no fixed buffers. Length-checked like pricing_vector."""
    pol = getattr(rg, RG_ATTR, None)
    if pol is None:
        return None
    vec = pol.region_vector()
    if len(vec) != num_layers or not any(vec):
        return None
    return vec


def step_vector(rg, num_layers: int):
    """The admission slab-step vector for rg, or None when the scheme
    grows per token. Length-checked like pricing_vector. Paged KVarN
    allocates per pool page instead of 4096-token slabs, so it drops
    StepTokens while keeping FixedRows side-buffer pricing."""
    pol = getattr(rg, RG_ATTR, None)
    if pol is None:
        return None
    from gmlx.cache.page_pool import pool_for_kind

    if pool_for_kind(getattr(rg, "kv_pool", None), "kvarn") is not None:
        return None
    vec = pol.step_vector()
    if len(vec) != num_layers or not any(vec):
        return None
    return vec
