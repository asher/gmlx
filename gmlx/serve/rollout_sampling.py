"""Shared multi-sample rollout (`n > 1`) and exact `return_sampled_logprobs`
helpers for ``/v1/chat/completions`` and ``/v1/completions``."""

from __future__ import annotations

import copy
import hashlib
import secrets
from typing import Any

from fastapi import HTTPException

from gmlx.gen.diffusion import is_diffusion_model

_UNSET = object()


def clone_gen_args(gen_args: Any, *, seed: Any = _UNSET) -> Any:
    """Shallow-copy ``gen_args`` for an independent choice or prompt row,
    cloning any stateful ``logits_processors`` that implement ``.clone()``."""
    out = copy.copy(gen_args)
    if seed is not _UNSET:
        out.seed = seed
    procs = getattr(out, "logits_processors", None)
    if procs:
        out.logits_processors = [
            p.clone() if callable(getattr(p, "clone", None)) else p
            for p in procs
        ]
    return out


def _bad(detail: str) -> HTTPException:
    return HTTPException(status_code=400, detail=detail)


def validate_n(raw_n: Any) -> int:
    """Validate OpenAI ``n``: None -> 1, else an int >= 1 (never bool)."""
    if raw_n is None:
        return 1
    if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
        raise _bad("'n' must be an integer of 1 or more")
    return raw_n


def validate_chat_n(request: Any) -> int:
    """Validate ``n`` on ``/v1/chat/completions`` before model load."""
    from gmlx.serve.patches.completions import max_prompts

    n = validate_n(getattr(request, "n", None))
    if getattr(request, "stream", False) and n > 1:
        raise _bad(
            "'n' greater than 1 does not stream; send without 'stream' "
            "or with 'n': 1"
        )
    limit = max_prompts()
    if n > limit:
        raise _bad(
            f"'n' is {n}, above the limit {limit}; lower 'n' or split "
            "the request"
        )
    return n


def refuse_unsupported_n(
    model_id: str,
    model: Any,
    n: int,
    *,
    speech: Any = None,
) -> None:
    """Refuse ``n > 1`` on speech/audio output and diffusion models."""
    if n <= 1:
        return
    if speech is not None:
        raise _bad(
            "'n' greater than 1 is not supported with speech or audio output"
        )
    if model is not None and is_diffusion_model(model):
        raise _bad(
            f"'n' greater than 1 is not supported on diffusion model "
            f"'{model_id}'"
        )


def _has_xtc_processor(gen_args: Any, request: Any = None) -> bool:
    if getattr(gen_args, "_kq_has_xtc", False):
        return True
    for proc in getattr(gen_args, "logits_processors", None) or ():
        if getattr(proc, "_kq_is_xtc", False) or getattr(proc, "__name__", "") == "xtc_processor":
            return True
    if request is not None:
        raw_prob = getattr(request, "xtc_probability", None)
        if raw_prob is not None:
            try:
                if float(raw_prob) > 0.0:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def refuse_unsupported_sampled_logprobs(
    model_id: str,
    model: Any,
    gen_args: Any,
    rg: Any,
    *,
    request: Any = None,
    speech: Any = None,
) -> None:
    """Refuse ``return_sampled_logprobs`` on unsupported combinations,
    checked against the final resolved ``gen_args``."""
    if not getattr(gen_args, "return_sampled_logprobs", False):
        return
    if speech is not None:
        raise _bad(
            "return_sampled_logprobs is not supported with speech or audio "
            "output"
        )
    engine = getattr(rg, "_rg", rg) if rg is not None else None
    model_obj = model if model is not None else getattr(engine, "model", None)
    if model_obj is not None and is_diffusion_model(model_obj):
        raise _bad(
            f"return_sampled_logprobs is not supported on diffusion model "
            f"'{model_id}'"
        )
    if engine is not None and getattr(engine, "draft_model", None) is not None:
        raise _bad(
            f"return_sampled_logprobs is not supported while model "
            f"'{model_id}' runs with a speculative drafter; disable "
            f"speculative decoding on the entry"
        )
    if float(getattr(gen_args, "top_n_sigma", 0.0) or 0.0) > 0.0:
        raise _bad(
            "return_sampled_logprobs is not supported with top_n_sigma; "
            "set top_n_sigma to 0"
        )
    if bool(getattr(gen_args, "p_less", False)):
        raise _bad(
            "return_sampled_logprobs is not supported with p_less; "
            "set p_less to false"
        )
    typical_p = getattr(gen_args, "typical_p", 1.0)
    if typical_p is not None and float(typical_p) < 1.0:
        raise _bad(
            "return_sampled_logprobs is not supported with typical_p; "
            "set typical_p to 1.0"
        )
    if _has_xtc_processor(gen_args, request):
        raise _bad(
            "return_sampled_logprobs is not supported with XTC sampling; "
            "set xtc_probability to 0"
        )
    if getattr(gen_args, "thinking_budget", None) is not None:
        raise _bad(
            "return_sampled_logprobs is not supported with thinking_budget; "
            "unset thinking_budget"
        )


def resolve_base_seed(request: Any, *, spec: Any = None) -> int | None:
    """Resolve the request's base seed with precedence:
    1. Explicit non-null request seed (``"seed" in model_fields_set`` and
       ``seed is not None``; explicit ``"seed": null`` counts as unset).
    2. Active profile or ``gmlx serve --seed`` default in ``spec.sampling``.
    3. ``None`` (unset).
    """
    fields_set = getattr(request, "model_fields_set", None) or set()
    if "seed" in fields_set:
        val = getattr(request, "seed", None)
        if val is not None:
            return int(val)
    if spec is None:
        import gmlx.serve.bridge_vlm as serving

        spec = serving.get_active_spec()
    sampling = getattr(spec, "sampling", None) if spec is not None else None
    if isinstance(sampling, dict) and sampling.get("seed") is not None:
        return int(sampling["seed"])
    return None


def derive_choice_seed(base_seed: int, choice_index: int) -> int:
    """Deterministic collision-free 31-bit seed for ``choice_index >= 1``.
    Choice 0 keeps ``base_seed`` verbatim (the same RNG seed as ``n == 1``;
    batched decode rounding can still produce different text)."""
    if choice_index == 0:
        return int(base_seed)
    digest = hashlib.sha256(
        f"gmlx.choice:{int(base_seed)}:{int(choice_index)}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def choice_seeds(
    request: Any,
    n: int,
    *,
    spec: Any = None,
) -> list[int] | None:
    """Per-choice seeds for ``n > 1``, or ``None`` for ``n <= 1`` (preserving
    exact existing behavior for single-choice requests)."""
    if n <= 1:
        return None
    base = resolve_base_seed(request, spec=spec)
    if base is not None:
        return [derive_choice_seed(base, c) for c in range(n)]
    return [secrets.randbits(31) for _ in range(n)]


def apc_stage_enabled(rg: Any) -> bool:
    """True when ``rg`` has an active APC manager that supports prefix reuse."""
    engine = getattr(rg, "_rg", rg)
    if engine is None:
        return False
    if getattr(engine, "apc_manager", None) is None:
        return False
    if hasattr(engine, "apc_mode"):
        return engine.apc_mode is not None
    return True


class _PrefetchedIter:
    """Iterator wrapper that replays one staged first token before draining
    the underlying token iterator and delegates ``close()`` cleanly."""

    def __init__(self, inner: Any, has_first: bool, first: Any):
        self._inner = inner
        self._has_first = has_first
        self._first = first

    def __iter__(self):
        return self

    def __next__(self):
        if self._has_first:
            self._has_first = False
            tok = self._first
            self._first = None
            return tok
        return next(self._inner)

    def close(self) -> None:
        self._inner.close()


def prefetch_first(token_iter: Any) -> _PrefetchedIter:
    """Pull choice 0's first token so its prefill commits APC blocks before
    sibling choices queue."""
    try:
        first = next(token_iter)
    except StopIteration:
        return _PrefetchedIter(token_iter, False, None)
    return _PrefetchedIter(token_iter, True, first)


def has_sampled_logprob_entry(token: Any) -> bool:
    """Whether ``token`` carries a sampled logprob entry; raises if a live
    token on a ``return_sampled_logprobs`` request is missing one."""
    if getattr(token, "token_count", 1) == 0:
        return False
    if getattr(token, "sampled_logprob", None) is None:
        raise RuntimeError(
            "return_sampled_logprobs requested, but the engine emitted a "
            "token without a sampled_logprob value"
        )
    return True
