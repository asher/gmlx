"""Owned speculative-decoding engine seams for the serve path.

Routes all MTP batch sizes through the owned engine: B=1 through the scalar
single-stream round (``owned_server_rounds``) on single-stream prompt caches
(``install_owned_b1_spec_cache``), B>1 through the vectorized batched round
(``owned_server_rounds_batch``). Non-MTP draft kinds delegate to stock
``run_speculative_server_rounds`` unchanged.

Installation is a late-bound monkeypatch (same no-fork pattern as
`server_patches` / `server_bridge_vlm`): `mlx_vlm.generate.ar` binds
`run_speculative_server_rounds` by name at import time and calls it as a module
global, so reassigning `ar.run_speculative_server_rounds` at server-boot time --
after `ar` is imported -- redirects the live serve path.
"""

from __future__ import annotations

import logging
import os
import sys

import mlx.core as mx

from gmlx.envflags import env_int
from gmlx.upstream.patching import link, wrapped_with

_log = logging.getLogger(__name__)

_OWNED_MTP_ROUND_FLAG = "_kq_gguf_owned_mtp_round"
_FULL_PREFILL_FLAG = "_kq_gguf_full_prompt_mtp_prefill"

_SPEC_APC_DISABLED = os.environ.get("GMLX_SPEC_APC", "1") == "0"
# Seed streaming: teacher-force the native MTP head chunk-by-chunk during
# target prefill. 0 defers seeding to one whole-prompt pass after the
# first token, which stalls the stream for seconds at depth.
_SEED_STREAM_DISABLED = os.environ.get("GMLX_MTP_SEED_STREAM", "1") == "0"
# Retirement store (prompt + generated -> shared APC at request finish) is a
# beyond-stock multi-turn win; killable on its own or via the global switch.
_SPEC_APC_RETIRE_DISABLED = (
    _SPEC_APC_DISABLED or os.environ.get("GMLX_SPEC_APC_RETIRE", "1") == "0"
)
_SPEC_APC_SIDECAR_DISABLED = (
    _SPEC_APC_DISABLED or os.environ.get("GMLX_SPEC_APC_SIDECAR", "1") == "0"
)
_SPEC_APC_CKPT_DISABLED = (
    _SPEC_APC_DISABLED or os.environ.get("GMLX_SPEC_APC_CKPT", "1") == "0"
)
_MTP_DEBUG = os.environ.get("GMLX_MTP_DEBUG", "0") not in ("", "0")


def _debug_note(msg: str) -> None:
    """Engine-internals one-shot notices; opt in with GMLX_MTP_DEBUG=1
    (they would otherwise open every server log)."""
    if _MTP_DEBUG:
        print(msg, file=sys.stderr, flush=True)


def position_seed(seed: int, row_id: int, position: int) -> int:
    """The served seed of row ``row_id``'s draw at ``position``, as plain
    decode keys it (the copied server's ``_position_seed``)."""
    from gmlx._vendor.mlx_vlm.server.generation import _position_seed

    return _position_seed(seed, row_id, position)


def _get_spec_prefix_cache(model):
    """Lazy-create a SpecPrefixCache on the model, or return None if disabled.
    A new cache registers with the memory governor, which evicts it under
    pressure; the model's teardown unregisters it."""
    if _SPEC_APC_DISABLED:
        return None
    cache = getattr(model, "_spec_prefix_cache", None)
    if cache is None:
        from gmlx.cache.prefix_cache import SpecPrefixCache
        from gmlx.memory.reclaim import register_spec_prefix
        max_entries = env_int("GMLX_SPEC_APC_ENTRIES", 4)
        budget_mb = env_int("GMLX_SPEC_APC_BUDGET_MB", 8192)
        cache = SpecPrefixCache(max_entries=max_entries, max_bytes=budget_mb << 20)
        model._spec_prefix_cache = cache
        register_spec_prefix(cache)
        kv_pool = getattr(model, "_kq_kv_pool", None)
        if kv_pool is None and getattr(model, "language_model", None) is not None:
            kv_pool = getattr(model.language_model, "_kq_kv_pool", None)
        if kv_pool is not None:
            from typing import Any

            from gmlx.cache.page_pool import iter_pools
            from gmlx.memory.reclaim import _accepts_kwarg

            def _evict_pool_spec(sc: Any, want: int, pid: int) -> int:
                fn: Any = getattr(sc, "evict_bytes", None)
                if not callable(fn) or not _accepts_kwarg(fn, "evictable_pools"):
                    return 0
                raw: Any = fn(
                    want,
                    evictable_pools={pid},
                    include_non_paged=False,
                )
                return int(raw or 0)

            for p in iter_pools(kv_pool):
                reg_evict = getattr(p, "register_evict_callback", None)
                if callable(reg_evict):
                    reg_evict(
                        lambda want, sc=cache, pid=id(p): _evict_pool_spec(
                            sc, want, pid
                        )
                    )
    return cache


# L1: the shared APCManager (same block pool / exact LRU / disk namespace the
# stock non-speculative path uses)


class _L1View:
    """Minimal duck-typed receiver for BatchGenerator's APC lookup helpers.

    Upstream's lookup ladder (``_apc_pick_for``: blocks -> exact -> disk,
    longest match wins, media-token guards, release-on-reject) and its hash
    salting (``_apc_extra_hash``) are reused verbatim by binding the unbound
    methods onto this attribute surface, so the owned MTP path can never
    drift from the stock path's matching semantics.
    """

    def __init__(self, model, apc_manager, apc_mode):
        self.model = model
        self.apc_manager = apc_manager
        self.apc_mode = apc_mode


_L1_VIEW_METHODS = (
    "_apc_extra_hash",
    "_apc_media_token_ids",
    "_apc_safe_prefix_lookup_min",
    "_apc_suffix_is_text_only",
    "_apc_prefix_has_media_tokens",
    "_apc_exact_checkpoint_len",
    "_apc_pick_for",
)
_L1_BOUND = [False]
_L1_MODE_UNSET = object()


def _bind_l1_view() -> None:
    """Graft BatchGenerator's APC helpers onto _L1View (idempotent)."""
    if _L1_BOUND[0]:
        return
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    try:
        for name in _L1_VIEW_METHODS:
            setattr(_L1View, name, getattr(BatchGenerator, name))
    except AttributeError as e:
        _log.warning("APC L1 disabled: upstream helper missing: %s", e)
        return
    _L1_BOUND[0] = True


def _trim_prompt_columns(batch, n: int) -> None:
    """Drop a prompt batch's first ``n`` columns from its ids, embeddings
    and sequence-aligned prompt kwargs. mrope position ids are (3, B, L),
    so the stock helper slices each kwarg on its own sequence axis."""
    from gmlx._vendor.mlx_vlm.generate.ar import (
        _drop_compact_deepstack_columns,
        _slice_sequence_aligned_prompt_kwarg,
    )

    batch._input_ids = batch._input_ids[:, n:]
    batch._inputs_embeds = batch._inputs_embeds[:, n:]
    # Qwen3-VL's compact deepstack features leave with their columns.
    if "visual_pos_masks" in batch._prompt_length_aware_keys:
        _drop_compact_deepstack_columns(batch._prompt_kwargs, n)
    for k in batch._prompt_length_aware_keys:
        batch._prompt_kwargs[k] = _slice_sequence_aligned_prompt_kwarg(
            k, batch._prompt_kwargs[k], start=n)


_APC_STASH_FLAG = "_kq_gguf_apc_manager_stash"


def _install_apc_manager_stash() -> None:
    """Stash the serve-time APCManager on the model object for the owned path.

    The owned MTP engine reads the manager from the model. The construction
    call is where the manager and the model are both in scope on the
    generation worker thread: residency's build-scratch ContextVar does not
    cross into that thread, so ``runtime.apc_manager`` cannot be read
    reliably from here. Assigns on every construction, None included, so a
    BatchGenerator built without APC clears a stale stash instead of
    inheriting one. Idempotent.
    """
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    if wrapped_with(BatchGenerator.__init__, _APC_STASH_FLAG):
        return
    _orig_init = BatchGenerator.__init__

    def _init_with_stash(self, model, processor, **kwargs):
        # upstream server never passes completion_batch_size; inject ours
        if "completion_batch_size" not in kwargs:
            from gmlx.serve.decode_batch import decode_batch
            kwargs["completion_batch_size"] = decode_batch()
        # Kill switch (re-read per call): with spec APC off, stock ar.py
        # must not see the manager on the speculative path either -- since
        # mlx-vlm 0.6.4 its own post-prefill exact store handles B=1 MTP
        # caches (older versions silently declined them), so a
        # stashed-but-disabled manager would still collect stores.
        if kwargs.get("draft_model") is not None and _SPEC_APC_DISABLED:
            kwargs["apc_manager"] = None
        try:
            model._kq_apc_manager = kwargs.get("apc_manager")
        except Exception:
            if kwargs.get("apc_manager") is not None:
                _log.warning(
                    "APC OFF for this model: manager stash failed -- "
                    "every request prefills cold", exc_info=True)
        _orig_init(self, model, processor, **kwargs)
        # A model whose cache refuses to_batch prefills one request at a
        # time; its rows still decode in one batch (gmlx.cache.refusals).
        from gmlx.cache.refusals import prefills_one_row

        try:
            if prefills_one_row(model):
                self.prefill_batch_size = 1
        except Exception:
            _log.warning("one-row cache probe failed; continuing",
                         exc_info=True)
        # Drafters that keep each row on its own cache refuse left-padded
        # multi-row prompt captures; prefill one request at a time.
        draft = getattr(self, "draft_model", kwargs.get("draft_model"))
        if getattr(draft, "keeps_rows_apart", False):
            self.prefill_batch_size = 1
        pbs = getattr(self, "prefill_batch_size", None)
        cbs = getattr(self, "completion_batch_size", None)
        if pbs is not None and cbs is not None:
            # The width of a group of short-lived rows on the ckpt tier
            # (gmlx.serve.short_rows), where prefill_batch_size stays 1.
            self._kq_short_group_width = min(pbs, cbs)
        # Stock admission forms a prompt batch only when free slots >=
        # prefill_batch_size. Stock pairs 32/8 (24 slots stay open); the
        # injected width cap pairs 8/8, where a full prefill group equals
        # the whole batch and no request can join while any row decodes:
        # serving degrades to FIFO. Groups of 1 keep insertion live at
        # every width; B>1 prompt batching is no throughput win (see the
        # ckpt formation gate below).
        if pbs is not None and cbs is not None and pbs >= cbs:
            self.prefill_batch_size = 1
            self._kq_pbs_clamped = True
        # Ckpt-tier models form prompt batches one request at a time: the
        # owned APC declines B>1 prefill, so a coalesced burst would go
        # all-cold, and B>1 prompt batching is not a throughput win anyway
        # (gemma-31b 2x27k: 130s batched vs 120s serialized). Applies to
        # the stock path too: its ckpt arming is B=1-gated the same way.
        # Short-lived rows, which arm nothing, group by the saved width.
        if not _SPEC_APC_DISABLED:
            try:
                manager, mode = _resolve_l1(model)
                if manager is not None and _ckpt_active(
                    model, mode, int(manager.block_size)
                ):
                    self.prefill_batch_size = 1
                    self._kq_ckpt_tier = True
                    if "arr" not in (_ckpt_layout_for(
                            model, int(manager.block_size)) or ()):
                        # Only layouts with recurrent state group short
                        # rows: gemma 4's sliding-window layers change a
                        # row's tokens with the prefill width.
                        self._kq_short_group_width = 1
            except Exception:
                _log.warning(
                    "APC ckpt formation gate failed; continuing", exc_info=True
                )

    _init_with_stash.__dict__[_APC_STASH_FLAG] = True
    BatchGenerator.__init__ = link(_init_with_stash, _orig_init)


def _resolve_l1(model):
    """Return (manager, apc_mode) for the shared APC tier, or (None, None)."""
    if _SPEC_APC_DISABLED or not _L1_BOUND[0]:
        return None, None
    manager = getattr(model, "_kq_apc_manager", None)
    if manager is None:
        return None, None
    mode = getattr(model, "_kq_apc_mode", _L1_MODE_UNSET)
    if mode is _L1_MODE_UNSET:
        from gmlx._vendor.mlx_vlm import apc as _apc

        # Probe the bare language model: model_apc_mode falls back to
        # "block" when make_cache is missing, which would misclassify a
        # hybrid reached through a wrapper without make_cache.
        lm = getattr(model, "language_model", None) or model
        try:
            mode = _apc.model_apc_mode(lm)
        except Exception:
            _log.warning("APC L1: model_apc_mode probe failed", exc_info=True)
            mode = None
        if mode is None:
            # A manager was built and wired, then silently dropped here --
            # without this line a dead cache is indistinguishable from an
            # idle one (minimax-m3 with the MSA indexer armed).
            kinds = []
            try:
                kinds = sorted({type(c).__name__ for c in lm.make_cache()})
            except Exception:  # noqa: S110 - unprobeable stack; the warning below says so
                pass
            _log.warning(
                "APC OFF for this model: no tier serves its cache stack "
                "(%s) -- every request prefills cold",
                ", ".join(kinds) or "unprobeable")
        try:
            model._kq_apc_mode = mode
        except Exception:  # noqa: S110 - memo stamp; recomputed when the model forbids ad-hoc attrs
            pass
        else:
            _log_apc_tier(model, manager, mode)
    if mode is None:
        return None, None
    return manager, mode


def _log_apc_tier(model, manager, mode) -> None:
    """Log the tier a model routes to, once, at its first probe, so a
    mis-route into block or exact is as visible as the ckpt line. The ckpt
    check logs its own line with the layer counts."""
    if mode == "exact" and _ckpt_active(model, mode, int(manager.block_size)):
        return
    if mode is not None:
        _log.info("APC tier: %s", mode)


def _ckpt_active(model, mode, block_size: int = 16) -> bool:
    """True when the checkpoint tier (chain-backed attn/rotating KV +
    recurrent-state sidecar) replaces the exact tier for this model: a
    supported hybrid cache shape (gated-delta or sliding-window),
    exact mode, kill switch open. Shape probed once per model;
    the module flag is re-read every call so benches can toggle in-process.
    """
    if _SPEC_APC_CKPT_DISABLED or mode != "exact":
        return False
    flag = getattr(model, "_kq_apc_ckpt", None)
    if flag is None:
        from gmlx.cache.snapshot import ckpt_layout
        lm = getattr(model, "language_model", None) or model
        try:
            tags = ckpt_layout(lm.make_cache(), block_size)
        except Exception:
            tags = None
        flag = tags is not None
        if flag:
            _log.info(
                "APC tier: ckpt (layers: %d kv / %d qsa / %d rot / "
                "%d arr / %d kvarn)",
                tags.count("kv"),
                sum(1 for t in tags if t.startswith("qsa")),
                sum(1 for t in tags if t.startswith("rot")),
                tags.count("arr"),
                sum(1 for t in tags if t.startswith("kvarn")))
        try:
            model._kq_apc_ckpt = flag
        except Exception:  # noqa: S110 - memo stamp; recomputed when the model forbids ad-hoc attrs
            pass
    return bool(flag)


def _ckpt_layout_for(model, block_size: int = 16):
    """The model's stock per-layer tags (make_cache probe), cached on the
    model object. Fallback signature source only -- live batches sign via
    _ckpt_layout_live, which sees per-request cache conversion."""
    tags = getattr(model, "_kq_apc_ckpt_layout", None)
    if tags is None:
        from gmlx.cache.snapshot import ckpt_layout
        lm = getattr(model, "language_model", None) or model
        try:
            tags = tuple(ckpt_layout(lm.make_cache(), block_size) or ())
        except Exception:
            # An empty stash reads as "no ckpt signature" below, never as
            # a valid all-empty layout that could sign entries.
            tags = ()
            _log.warning(
                "APC ckpt layout probe failed; ckpt tier off for this "
                "model", exc_info=True)
        try:
            model._kq_apc_ckpt_layout = tags
        except Exception:  # noqa: S110 - memo stamp; recomputed when the model forbids ad-hoc attrs
            pass
    return tags or None


def _ckpt_layout_expected(model, block_size: int = 16):
    """The signature a live request on ``model`` signs with, for probes
    that hold no cache stack (the estimate dry-run). The stock probe,
    with the layers the stamped single-stream kvarn policy converts
    retagged at its wire config; a stock or affine boot is the stock
    probe unchanged (affine caches tag ``kv`` either way)."""
    tags = _ckpt_layout_for(model, block_size)
    if not tags:
        return tags
    try:
        from gmlx.cache.kvarn_serve import (
            _serve_widths_and_tail,
            stamped_single_policy,
        )
        from gmlx.cache.snapshot import kvarn_layout_tag

        single = stamped_single_policy(model)
        if (single is None or getattr(single, "scheme", None) != "kvarn"
                or single.verdict not in ("full", "partial")
                or len(single.per_layer) != len(tags)):
            return tags
        k_bits, v_bits, tail = _serve_widths_and_tail(model)
        tag = kvarn_layout_tag(k_bits, v_bits, tail)
        return tuple(
            tag if t == "kv" and plan.quantize else t
            for t, plan in zip(tags, single.per_layer)
        )
    except Exception:
        return tags


# Signature for a live stack the layout probe rejects: refuses every
# record instead of skipping the check (None) or borrowing the stock
# probe's answer, either of which could adopt a record the live caches
# cannot carry.
_LAYOUT_UNSUPPORTED = ("unsupported",)


def _ckpt_layout_live(batch, block_size: int = 16):
    """Per-batch layout signature from the LIVE prompt cache.

    Cache conversion is per-request (kvarn declines on the MTP path for
    reasons a model-level probe cannot see, and the stock path converts
    between batch construction and arming), so a model-cached signature
    from one request would key every later one wrongly. One pass over the
    cache list, no memoization; the stock make_cache probe serves only
    batches that carry no caches yet."""
    caches = getattr(batch, "prompt_cache", None)
    if caches:
        from gmlx.cache.snapshot import ckpt_layout

        try:
            tags = tuple(ckpt_layout(caches, block_size) or ())
        except Exception:
            tags = ()
        return tags or _LAYOUT_UNSUPPORTED
    return _ckpt_layout_for(getattr(batch, "model", None), block_size)


def _live_kv_quant_config(model=None):
    """The serve KV quant policy as a warm-merge config, or None.

    The batched verdict stamped on the model rules the warm merge:
    a warm hit joins a batch, and under uniform MTP batches run fp16 KV.
    No stamp means None. The callers are the two MTP warm paths, the
    owned L1 merge and stock warm admission, which recover affine rows
    to fp16 on None. Key/value split overrides stay None."""
    stamped = getattr(model, "_gmlx_kv_policy", None)
    if stamped is None:
        return None
    batched = getattr(stamped, "batched", None)
    if batched is None or batched.verdict not in ("full", "partial"):
        return None
    if getattr(batched, "scheme", "uniform") != "uniform":
        # Only affine has a merge config upstream understands. A kvarn
        # exact entry stays a kvarn record, and with no config the kvarn
        # merge arm makes it a kvarn batch row, the class the batched
        # kvarn arm runs.
        _log.debug("warm merge takes no config: %s KV has no affine config",
                   batched.scheme)
        return None
    bits = float(batched.bits)
    group = int(batched.group_size or 64)
    try:
        from gmlx._vendor.mlx_vlm.kv_quant import from_legacy
        pol = from_legacy(bits, None, group)
        return pol.to_config() if pol is not None else None
    except Exception:
        _log.warning("KV quant policy resolve failed; warm merge stays "
                     "float", exc_info=True)
        return None

def spec_kind_unsupported(rg) -> str | None:
    """The draft kind a ``ResponseGenerator`` speculates with when the owned
    engine does not run it, else None. Every serve drafter registers as
    "mtp"; another kind runs the stock rounds, which carry no logprobs and
    no per-row settings. Callers that also need a loaded drafter test
    ``rg.draft_model`` themselves."""
    kind = getattr(rg, "draft_kind", None)
    if kind is None or kind == "mtp":
        return None
    return str(kind)


def install_owned_spec_engine() -> None:
    """Route serve-path MTP through owned engine: B=1 scalar, B>1 batch.

    Idempotent. Non-mtp draft kinds delegate to the stock
    ``run_speculative_server_rounds`` unchanged. B=1 stays on the exact scalar
    path (``owned_server_rounds``); B>1 routes through
    ``owned_server_rounds_batch``.
    """
    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    _orig = _ar.run_speculative_server_rounds
    if wrapped_with(_orig, _OWNED_MTP_ROUND_FLAG):
        return

    from gmlx.spec.speculative import (
        owned_server_rounds,
        owned_server_rounds_batch,
    )

    _first_use_b1 = [False]
    _first_use_batch = [False]

    def _owned_server_rounds(
        model,
        draft_model,
        prompt_cache,
        hidden,
        *,
        draft_kind,
        first_bonus,
        max_tokens,
        sampler,
        draft_block_size=None,
        token_dtype=mx.int32,
        stop_check=None,
        greedy_sampling=False,
        shared_kv_states=None,
        eos_token_ids=None,
        prompt_tokens=None,
        row_ids=None,
        rope_deltas=None,
        row_settings=None,
        default_row=None,
        logprobs_cap=0,
        row_uids=None,
        **_extra,
    ):
        batch_size = int(first_bonus.shape[0]) if first_bonus.ndim > 0 else 1
        if draft_kind == "mtp":
            # hidden=None marks a preempted scalar generation rebuilt for
            # continuous batching: it must run the batch loop (arm-from-
            # capture entry), never the scalar fast path.
            if batch_size == 1 and hidden is not None:
                if not _first_use_b1[0]:
                    _debug_note("[mtp] owned round: B=1 scalar path")
                    _first_use_b1[0] = True
                rounds = owned_server_rounds(
                    model,
                    draft_model,
                    prompt_cache,
                    hidden,
                    first_bonus=first_bonus,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    shared_kv_states=shared_kv_states,
                    prompt_tokens=prompt_tokens,
                    draft_block_size=draft_block_size,
                    greedy_sampling=greedy_sampling,
                    stop_check=stop_check,
                    eos_token_ids=eos_token_ids,
                    rope_deltas=rope_deltas,
                    # Per-row sampler and logprob settings (gmlx.serve.row_sampling).
                    row_settings=row_settings, default_row=default_row,
                    logprobs_cap=int(logprobs_cap or 0), row_uids=row_uids,
                )
                # This delegation frame outlives the request (the server
                # abandons finished generators suspended at their last
                # yield), and its args would re-pin the request KV + hidden
                # the inner loop nulls on the terminal token. Keep only the
                # inner generator.
                del prompt_cache, hidden, shared_kv_states, prompt_tokens
                del first_bonus, _extra
                yield from rounds
                return

            if not _first_use_batch[0]:
                _debug_note(f"[mtp] owned round: B={batch_size} batch path")
                _first_use_batch[0] = True
            rounds = owned_server_rounds_batch(
                model,
                draft_model,
                prompt_cache,
                hidden,
                first_bonus=first_bonus,
                max_tokens=max_tokens,
                sampler=sampler,
                shared_kv_states=shared_kv_states,
                prompt_tokens=prompt_tokens,
                draft_block_size=draft_block_size,
                greedy_sampling=greedy_sampling,
                stop_check=stop_check,
                eos_token_ids=eos_token_ids,
                row_ids=row_ids,
                rope_deltas=rope_deltas,
                # Per-row sampler and logprob settings (gmlx.serve.row_sampling).
                row_settings=row_settings, default_row=default_row,
                logprobs_cap=int(logprobs_cap or 0), row_uids=row_uids,
            )
            del prompt_cache, hidden, shared_kv_states, prompt_tokens
            del first_bonus, _extra
            yield from rounds
            return

        # Non-mtp draft kind: stock path. It never serves a logprob row: the
        # chat route refuses one up front (spec_kind_unsupported).
        yield from _orig(
            model,
            draft_model,
            prompt_cache,
            hidden,
            draft_kind=draft_kind,
            first_bonus=first_bonus,
            max_tokens=max_tokens,
            sampler=sampler,
            draft_block_size=draft_block_size,
            token_dtype=token_dtype,
            stop_check=stop_check,
            greedy_sampling=greedy_sampling,
            shared_kv_states=shared_kv_states,
            eos_token_ids=eos_token_ids,
            prompt_tokens=prompt_tokens,
            row_ids=row_ids,
            rope_deltas=rope_deltas,
            **_extra,
        )

    _owned_server_rounds.__dict__[_OWNED_MTP_ROUND_FLAG] = True
    # generate.ar is the only caller; the server module no longer binds it.
    _ar.run_speculative_server_rounds = link(_owned_server_rounds, _orig)
    _debug_note("[mtp] serve round: owned engine installed (B=1 + B>1)")
    install_owned_b1_spec_cache()


_OWNED_B1_CACHE_FLAG = "_kq_gguf_owned_b1_spec_cache"


def install_owned_b1_spec_cache() -> None:
    """Build the B=1 MTP prompt cache as single-stream caches.

    The owned B=1 round runs on ``make_prompt_cache`` caches (trim is an
    offset move, and the KV quant arm converts them to ``QuantizedKVCache``
    or ``KVarNKVCache``). Stock ``make_speculative_prompt_cache`` builds
    batch caches through ``make_cache`` at every batch size, so this
    restores the single-stream build for ``draft_kind == "mtp"`` at B=1.
    Other draft kinds and B>1 take the stock builder. Idempotent.
    """
    from gmlx._vendor.mlx_vlm.generate import ar as _ar
    from gmlx._vendor.mlx_vlm.speculative import utils as _su

    from gmlx.cache import kv_cache

    _orig = _su.make_speculative_prompt_cache
    if wrapped_with(_orig, _OWNED_B1_CACHE_FLAG):
        return

    def _owned_spec_cache(lm, *, draft_kind, batch_size, left_padding,
                          make_cache, kv_pool=None):
        if draft_kind == "mtp" and batch_size == 1:
            return kv_cache.make_prompt_cache(lm, kv_pool=kv_pool)
        # Non-MTP draft kinds run stock speculative loops that do not manage
        # paged explicit-commit leases; pass kv_pool=None so they stay dense.
        pool_for_orig = kv_pool if draft_kind == "mtp" else None
        return _orig(lm, draft_kind=draft_kind, batch_size=batch_size,
                     left_padding=left_padding, make_cache=make_cache,
                     kv_pool=pool_for_orig)

    _owned_spec_cache.__dict__[_OWNED_B1_CACHE_FLAG] = True
    _owned_spec_cache.__dict__["_gmlx_orig"] = _orig
    _su.make_speculative_prompt_cache = _owned_spec_cache
    _ar.make_speculative_prompt_cache = _owned_spec_cache
