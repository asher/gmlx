"""Startup fit check for the one-shot tools (run, chat, bench).

Weights plus projected KV plus the prefill score transient against the
device working set, computed from the GGUF header alone, before the
multi-GB load starts. A configuration that cannot fit refuses with the
numbers (what it needs, what the box has, and the largest context that
would fit) instead of dying mid-load or mid-run on a raw allocator
message. The run-loop guard extends the same numbers to a catchable
allocator error mid-run.

One formula, not two: KV pricing comes from mem_preflight (the serve
preflight's own admit-side model), the config comes from the loader's
config synthesis, and weights are the on-disk shard bytes the
zero-copy load will map, less the lookup tables it reads from the file.
The transient term is the stock prefill score peak (heads x chunk x
(context + chunk) x 2 bytes), the measured serve-peak class.

Estimates err on the permit side: unknown geometry, an unsupported
arch, or any estimator failure skips the check silently. Expert
streaming skips too (resident bytes are policy there, not file size).

Knobs:
    GMLX_TOOL_PREFLIGHT=0   kill switch
    GMLX_OVERCOMMIT=1       judges against physical RAM in place of the
                            working set
"""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

from gmlx.serve.tick_guard import is_gpu_fault, is_memory_error
_log = logging.getLogger(__name__)

GB = 1e9
# Stock prefill step. The decay only shrinks it, and the MoE wide step runs
# only with 20 GiB of working set to spare.
_SCORE_CHUNK = 2048


def _enabled() -> bool:
    return os.environ.get("GMLX_TOOL_PREFLIGHT", "1") != "0"


def _shards(gguf_path: str) -> list[str]:
    from gmlx.load.preflight import shard_names

    d, base = os.path.split(gguf_path)
    try:
        names = shard_names(base)
    except ValueError:
        return [gguf_path]
    paths = [os.path.join(d, n) for n in names]
    return paths if all(os.path.exists(p) for p in paths) else [gguf_path]


def _synth_config(gguf_path: str) -> dict | None:
    """The config synthesized from the header: metadata from the first
    shard, tensor shapes from every shard (a synth that derives MLA head
    dims from a projection tensor must see the shard that holds it)."""
    from gmlx.load.headerscan import scan_gguf

    return synth_config_from_scans(
        [scan_gguf(p, include_tensors=True) for p in _shards(gguf_path)])


def synth_config_from_scans(scans) -> dict | None:
    """``_synth_config`` over header scans already in hand (one per
    shard, the metadata shard first). Header-only pricing, not a load,
    so the synthesis prints no summary line."""
    from gmlx.load.config_synth import synthesize_config

    kv = None
    shapes = {}
    for scan in scans:
        if kv is None:
            kv = scan.kv
        shapes.update({t.name: list(t.shape) for t in scan.tensors})
    return synthesize_config(kv, shapes, report=False)


def working_set_bytes() -> float | None:
    from gmlx.device import metal_value

    try:
        ws = float(metal_value("max_recommended_working_set_size"))
    except Exception:
        return None
    return ws if ws > 0 else None


def _kv_costs(cfg: dict):
    from gmlx.serve.mem_preflight import kv_layer_costs

    return kv_layer_costs(SimpleNamespace(config=cfg))


def _need_at(weights: float, costs, heads: int | None, ctx: int, *,
             decl=None, kv_fp16: bool = False, rows: int = 0) -> float:
    """Bytes a prompt of ``ctx`` tokens needs. ``decl`` and ``kv_fp16``
    price a declared model type's fused transient on the cache the tool
    builds: ``rows`` 0 for one prompt on a plain cache, else the rows of
    a batch. Uses ``prefill_decay._transient_price`` held at the cap so
    context binary searches stay monotonic."""
    from gmlx.gen.prefill_decay import (_transient_price,
                                        declared_transient_bytes)
    from gmlx.serve.mem_preflight import prompt_kv_bytes

    kv = prompt_kv_bytes(costs, ctx)
    transient = 0.0
    if heads and ctx > 0:
        transient = declared_transient_bytes(
            decl, heads, kv_fp16, ctx, rows, None, _SCORE_CHUNK,
            hold_at_cap=True)
        if transient is None:
            transient = _transient_price(
                None, int(ctx), int(heads), _SCORE_CHUNK, hold_at_cap=True)
    return weights + kv + transient


def args_kv_fp16(args) -> bool:
    """Whether a tool's flags leave the KV cache plain 16-bit: no
    --kv-bits, and a scheme other than kvarn, which packs at its own
    default width with no --kv-bits."""
    if getattr(args, "kv_bits", None) is not None:
        return False
    scheme = getattr(args, "kv_quant_scheme", None) or ""
    return str(scheme).lower() != "kvarn"


def estimate(gguf_path: str, ctx_tokens: int | None = None, *,
             limit: float | None = None, kv_fp16: bool = False,
             rows: int = 0) -> dict | None:
    """Fit estimate for serving ``ctx_tokens`` of context (default: the
    model's trained context) on this box, or None when any input cannot
    be read (the caller must treat None as permit). ``limit`` is the
    bytes judged against in place of the GPU working set: physical RAM.
    A process under the wired cap (``capacity.cap_applies``: decided
    before its load, which is predicted to map a table outside MLX's
    tracker) is judged against the cap, where its MLX memory limit
    sits."""
    try:
        from gmlx.serve.capacity import (cap_applies, deferred_table_bytes,
                                         gathered_hold_bytes, wired_cap_bytes)

        shards = _shards(gguf_path)
        # The load maps the wire bytes, less the lookup tables it reads
        # from the file, and less those it holds only when they fit.
        weights = float(sum(os.path.getsize(p) for p in shards)
                        - deferred_table_bytes(shards[0])
                        - gathered_hold_bytes(shards[0]))
        cfg = _synth_config(shards[0])
        costs = _kv_costs(cfg)
        against = "GPU working set" if limit is None else "RAM"
        if limit is not None:
            ws = float(limit)
        elif cap_applies():
            ws = wired_cap_bytes()
            against = "wired cap"
        else:
            ws = working_set_bytes()
        if not (cfg and costs and ws):
            return None
        from gmlx.serve.mem_preflight import _get, _lm_config

        heads = _get(_lm_config(SimpleNamespace(config=cfg)),
                     "num_attention_heads")
        heads = heads if isinstance(heads, int) and heads > 0 else None
        if ctx_tokens:
            ctx = int(ctx_tokens)
        else:
            # No pinned context: price a floor working session, not the
            # trained maximum (refuse the definitely-unfittable only).
            trained = cfg.get("max_position_embeddings")
            ctx = min(4096, trained) if isinstance(trained, int) \
                and trained > 0 else 4096
        from gmlx.gen.prefill_decay import transient_declaration

        price = dict(decl=transient_declaration(cfg), kv_fp16=kv_fp16,
                     rows=rows)
        need = _need_at(weights, costs, heads, ctx, **price)
        lo, hi = 0, 1 << 22
        while lo < hi:  # largest context that fits, admit-side
            mid = (lo + hi + 1) // 2
            if _need_at(weights, costs, heads, mid, **price) <= ws:
                lo = mid
            else:
                hi = mid - 1
        return {
            "path": gguf_path,
            "weights": weights,
            "ctx": ctx,
            "need": need,
            "working_set": ws,
            "against": against,
            "fits": need <= ws,
            "largest_fit_ctx": lo,
        }
    except Exception:
        _log.debug("tool preflight estimate skipped", exc_info=True)
        return None


def refusal_text(est: dict) -> str:
    largest = est["largest_fit_ctx"]
    against = est.get("against", "GPU working set")
    over = {"RAM": "RAM", "wired cap": "the wired cap"}.get(
        against, "the working set")
    fit = (f"largest fitting context is ~{largest}"
           if largest > 0 else
           f"the weights alone exceed {over}")
    return (f"cannot fit: {est['ctx']}-token context needs "
            f"~{est['need'] / GB:.1f} GB "
            f"(weights {est['weights'] / GB:.1f} GB), this box's "
            f"{against} is {est['working_set'] / GB:.1f} GB; {fit}. "
            "For MoE models --stream-experts serves the experts from "
            "disk; GMLX_TOOL_PREFLIGHT=0 overrides.")


def refuse_decision_or_exit(gguf_path: str) -> None:
    """Exit 2 with the decision-model message when ``gguf_path`` is a
    decision model, which no one-shot tool runs. Header only."""
    from gmlx.load.decision import DecisionModelOnly
    from gmlx.load.discovery import header_meta

    if (header_meta(gguf_path) or {}).get("decision"):
        print(f"error: {DecisionModelOnly('this GGUF')}", file=sys.stderr)
        raise SystemExit(2)


def check_or_exit(gguf_path: str, ctx_tokens: int | None = None,
                  streaming: bool = False, *, kv_fp16: bool = False,
                  rows: int = 0):
    """Refuse (SystemExit 2, numbers on stderr) when the configuration
    definitively cannot fit; otherwise return the estimate (or None
    when skipped). Under GMLX_OVERCOMMIT=1 it is judged against physical
    RAM: a load past the working set goes through, one past RAM does
    not."""
    from gmlx.stream.budget import overcommit, ram_bytes

    refuse_decision_or_exit(gguf_path)
    if not _enabled() or streaming:
        return None
    limit = None
    if overcommit():
        limit = ram_bytes()
        if not limit:
            return None
    est = estimate(gguf_path, ctx_tokens, limit=limit, kv_fp16=kv_fp16,
                   rows=rows)
    if est is not None and not est["fits"]:
        print(f"error: {refusal_text(est)}", file=sys.stderr)
        raise SystemExit(2)
    return est


def guard_run(fn, est: dict | None = None):
    """Run ``fn()``; an allocator refusal prints the same
    needs-versus-has numbers instead of a raw C++ message and exits 2,
    and a command buffer that failed for another reason prints what
    Metal reported. Everything else propagates."""
    try:
        return fn()
    except RuntimeError as e:
        if is_gpu_fault(e):
            # Memory arithmetic would be the wrong story here: the work
            # itself faulted, so print what Metal said and nothing more.
            print(f"error: the GPU failed a command buffer mid-run.\n  "
                  f"{str(e).splitlines()[0][:200]}", file=sys.stderr)
            raise SystemExit(2) from e
        if not is_memory_error(e):
            raise
        import mlx.core as mx

        try:
            active = mx.get_active_memory() / GB
            cache = mx.get_cache_memory() / GB
            state = f"active {active:.1f} GB, cache {cache:.1f} GB"
        except Exception:
            state = "counters unavailable"
        ws = working_set_bytes()
        have = f"{ws / GB:.1f}" if ws else "?"
        need = (f"~{est['need'] / GB:.1f} GB projected for "
                f"{est['ctx']}-token context, " if est else "")
        print(f"error: out of GPU memory mid-run: {need}working set "
              f"{have} GB, {state}.\n  {str(e).splitlines()[0][:200]}",
              file=sys.stderr)
        raise SystemExit(2) from e
