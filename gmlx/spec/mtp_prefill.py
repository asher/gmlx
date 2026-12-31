"""Full-prompt MTP prefill and the seed stream.

Split out of ``gmlx.spec.engine``; the install flags
(``_FULL_PREFILL_FLAG``, ``_SEED_STREAM_DISABLED``) stay on the engine,
which the stays band also reads.
"""

from __future__ import annotations

import contextvars
import logging
import os
from types import SimpleNamespace

import mlx.core as mx

import gmlx.lora_rows as lora_rows
import gmlx.gen.prefill_decay as prefill_decay
from gmlx.cache.media_salt import as_salt
from gmlx.envflags import env_auto_bool, env_bool, env_int
from gmlx.gen import deferred_clear
from gmlx.serve.short_rows import all_short_lived
from gmlx.spec.ckpt import (
    _install_ckpt_checkpoint_store,
    _install_exact_anchor_pick,
    _install_plain_ckpt_decode,
    _install_restored_prompt_progress,
    _l1_lookup_and_arm_store,
    _media_safe,
    _plain_anchor_init,
    _plain_ckpt_init,
    _snap_fields,
)
from gmlx.spec.engine import (
    _FULL_PREFILL_FLAG,
    _L1_BOUND,
    _SEED_STREAM_DISABLED,
    _SPEC_APC_DISABLED,
    _SPEC_APC_RETIRE_DISABLED,
    _bind_l1_view,
    _ckpt_active,
    _debug_note,
    _get_spec_prefix_cache,
    _install_apc_manager_stash,
    _live_kv_quant_config,
    _resolve_l1,
    _trim_prompt_columns,
)
from gmlx.stream.table_hold import pass_submitted
from gmlx.stream.table_readahead import read_ahead
from gmlx.upstream.patching import link, wrapped_with

_log = logging.getLogger(__name__)

# Prompt kwargs that carry media payloads or their layout (the stock APC
# salt hashes the first three). The server strips pixel_values, so on
# archs whose language model config names no image id, the layout marks
# an image turn: image_position_ids (gemma4 unified), image_sizes
# (muse_glimmer).
_MEDIA_PROMPT_KWARGS = ("pixel_values", "pixel_values_videos", "input_features",
                        "audio_clips", "image_grid_thw", "video_grid_thw",
                        "image_position_ids", "image_sizes")


def media_token_ids(model) -> set[int]:
    """The ids of the media placeholders in ``model``'s prompts."""
    config = getattr(model, "config", None)
    if config is None:
        return set()
    from gmlx._vendor.mlx_vlm import apc as _apc

    # The stock reader names image and video placeholders only. Audio ids
    # and a config's media_token_ids (expanded image blocks) are read here,
    # so the check does not depend on the serve fold.
    return _apc.multimodal_token_ids_from_config(config) | {
        int(getattr(config, a)) for a in ("audio_token_id", "audio_token_index")
        if getattr(config, a, None) is not None} | {
        int(t) for t in getattr(config, "media_token_ids", None) or ()}


def row_carries_media(kwargs, ids, media_ids) -> bool:
    """Whether one prompt's kwargs or token ids carry media."""
    kwargs = kwargs or {}
    if any(kwargs.get(k) is not None for k in _MEDIA_PROMPT_KWARGS):
        return True
    # gemma4 token types: 0 text, 1 image, 2 video, 3 audio.
    types = kwargs.get("mm_token_type_ids")
    if types is not None and bool(mx.any(mx.array(types) != 0).item()):
        return True
    return bool(media_ids) and any(int(t) in media_ids for t in ids)


def _carries_media(batch) -> bool:
    return row_carries_media(batch._prompt_kwargs,
                             batch._input_ids[0].tolist(),
                             media_token_ids(batch.model))


# GMLX_SPEC_APC_LONGER=1: a prompt both cache levels hold a prefix of
# restores from the shared cache when its record is the longer one. Off:
# the first level wins whenever it hits. The shared record carries no
# prompt hiddens, so the drafter starts from the suffix alone.
_APC_LONGER = env_bool("GMLX_SPEC_APC_LONGER", False)

# GMLX_SPEC_LAST_IN_CHUNK=1: the last prefill chunk runs the prompt's last
# token too and its row gives the first token's logits, so no one-row
# forward follows the chunks. 0: the last token runs alone. Unset or
# empty: on for a target that sets prefill_last_in_chunk, off for the rest.
_LAST_IN_CHUNK = env_auto_bool("GMLX_SPEC_LAST_IN_CHUNK")

# GMLX_SPEC_L0_AFTER_FIRST: where the last chunk ran the last token, the
# prompt's first-level cache entry is stored once the serve step has
# queued the first token. 0: it is stored before the first token.
_L0_AFTER_FIRST = env_bool("GMLX_SPEC_L0_AFTER_FIRST", True)

# GMLX_SPEC_CKPT_ASYNC=1: a mid-prefill checkpoint store runs before the
# chunk's end of forward wait and submits its copies without waiting for
# them. Off: it runs after that wait and waits for its copies.
_CKPT_ASYNC = env_bool("GMLX_SPEC_CKPT_ASYNC", False)

# GMLX_SPEC_QUIET_CHUNKS=0: a chunk with no checkpoint, row end, last
# column or drafter seed waits for its forward too, as before quiet chunks
# were submitted without a wait. No effect with GMLX_SPEC_CKPT_ASYNC=1.
_QUIET_CHUNKS = env_bool("GMLX_SPEC_QUIET_CHUNKS", True)

# GMLX_SPEC_SKIP_UNREAD_HIDDEN=0: a drafter that keeps only the newest
# chunk's hidden has it computed for every chunk, as before, though the
# next chunk replaces it unread.
_SKIP_UNREAD_HIDDEN = env_bool("GMLX_SPEC_SKIP_UNREAD_HIDDEN", True)


def _last_in_chunk_ok(batch) -> bool:
    """Whether this prompt batch's last chunk may run the last token: one
    row with no padding and no media, a drafter that keeps its own KV, and
    a target that projects logits from the hidden it returns."""
    lm = getattr(batch.model, "language_model", batch.model)
    on = (_LAST_IN_CHUNK if _LAST_IN_CHUNK is not None
          else bool(getattr(lm, "prefill_last_in_chunk", False)))
    if not on or batch._inputs_embeds is None:
        return False
    if (int(batch._input_ids.shape[0]) != 1
            or batch._right_pad_per_row is not None
            or any(getattr(batch, "_left_padding_per_row", None) or ())):
        return False
    if getattr(batch.draft_model, "uses_shared_kv", True):
        return False
    if not callable(getattr(lm, "speculative_logits_from_hidden", None)):
        return False
    return not _carries_media(batch)


def _last_out(logits, hidden):
    """What generate() reads of the last column's forward."""
    return SimpleNamespace(logits=logits, hidden_states=[hidden],
                           shared_kv_states={})


def _l1_tail_seed(batch, manager, prefix: int) -> None:
    """After a shared cache hit of ``prefix`` tokens: hand the drafter the
    target hidden a finished request left for exactly that prefix, so its
    context starts as after a first level hit, not from the suffix."""
    from gmlx.spec.ckpt import tail_seed_lookup

    ids = batch._mtp_full_input_ids[0, :prefix].tolist()
    meta = (getattr(batch, "_apc_meta", None) or [{}])[0] or {}
    hidden = tail_seed_lookup(manager, ids, meta.get("extra_hash", 0))
    if hidden is None:
        return
    batch._mtp_chunk_hiddens = [hidden]
    batch._mtp_l1_seeded = True
    _log.info("APC drafter seed: %d rows ahead of the suffix",
              int(hidden.shape[1]))


def _l1_deeper(batch, floor: int) -> int:
    """Length of a shared cache checkpoint record longer than ``floor``
    that the L1 lookup would restore for this batch, or 0. Never raises."""
    try:
        manager, mode = _resolve_l1(batch.model)
        if manager is None:
            return 0
        from gmlx.spec.ckpt import l1_peek

        return l1_peek(batch, manager, mode, int(floor))
    except Exception:  # noqa: BLE001
        _log.debug("APC shared cache peek failed", exc_info=True)
        return 0


def _l0_salt(batch):
    """The L0 key salt for a B=1 MTP batch, or None when L0 must skip it.

    Token ids do not identify a prompt's KV. The stock cold meta carries
    the row's APC salt (`_apc_extra_hash`: the server's image hash, the
    tenant and the gmlx LoRA salt). Without a cold meta the server hashed
    no image, so a prompt that carries media skips L0. The row's adapter
    salt and tenant join the key either way, since the row channel salts and
    the server hashes the tenant only when an APC manager is set. A row
    its generator's tenant rows no longer hold skips L0.
    """
    meta = (getattr(batch, "_apc_meta", None) or [None])[0]
    if isinstance(meta, dict) and "extra_hash" in meta:
        stock = as_salt(meta["extra_hash"])
    elif _carries_media(batch):
        return None
    else:
        stock = 0
    uids = getattr(batch, "uids", None) or ()
    salt = lora_rows.salt_for(uids[0]) if uids else None
    rows = _step_tenants.get()
    tenant = None
    if rows is not None and uids:
        if uids[0] not in rows:
            return None
        tenant = rows[uids[0]]
    return (stock, salt or None, tenant)


# Each row's tenant, for the L0 key. Without an APC manager the server
# passes the tenant as the `_apc_tenant` prompt kwarg, and the batch merge
# drops it before the prompt batch exists, so insert records every row's
# tenant, None included, on its generator by uid. Uids count from 0 in each
# generator. The prompt batch holds no reference to its generator, and
# the generator builds it and runs its first prompt step inside `_next`,
# so `_next` publishes the generator's rows for the length of the step.
_TENANT_ROWS_FLAG = "_gmlx_l0_tenant_rows"
_TENANT_STEP_FLAG = "_gmlx_l0_tenant_step"
_TENANT_ROWS_ATTR = "_gmlx_row_tenants"
_MAX_TENANT_ROWS = 4096
_step_tenants: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "gmlx_step_tenants", default=None)


def _install_l0_tenant_rows() -> None:
    """Record each inserted row's `_apc_tenant` on its generator, and
    publish the generator's rows while it steps. Idempotent."""
    from gmlx._vendor.mlx_vlm.generate import ar as _ar

    from gmlx.upstream.patching import wrapped_with

    if not wrapped_with(_ar.BatchGenerator.insert, _TENANT_ROWS_FLAG):
        _orig = _ar.BatchGenerator.insert

        def insert(self, prompts, *args, **kwargs):
            uids = _orig(self, prompts, *args, **kwargs)
            # Positional order: prompts, max_tokens, prompt_kwargs.
            rows = kwargs.get("prompt_kwargs")
            if rows is None and len(args) >= 2:
                rows = args[1]
            tenants = getattr(self, _TENANT_ROWS_ATTR, None)
            if tenants is None:
                tenants = {}
                setattr(self, _TENANT_ROWS_ATTR, tenants)
            for uid, kw in zip(uids, rows or [None] * len(uids)):
                tenants[uid] = (kw or {}).get("_apc_tenant")
            while len(tenants) > _MAX_TENANT_ROWS:
                tenants.pop(next(iter(tenants)))
            return uids

        # Carry the wrapped method's flags, so an earlier installer's guard
        # still sees its own flag through this wrap.
        insert.__dict__.update(getattr(_orig, "__dict__", {}))
        insert.__dict__[_TENANT_ROWS_FLAG] = True
        insert.__dict__["_gmlx_orig"] = _orig
        _ar.BatchGenerator.insert = insert

    if not wrapped_with(_ar.BatchGenerator._next, _TENANT_STEP_FLAG):
        _orig_next = _ar.BatchGenerator._next

        def _next(self, **kwargs):
            token = _step_tenants.set(getattr(self, _TENANT_ROWS_ATTR, None))
            try:
                return _orig_next(self, **kwargs)
            finally:
                _step_tenants.reset(token)

        _next.__dict__.update(getattr(_orig_next, "__dict__", {}))
        _next.__dict__[_TENANT_STEP_FLAG] = True
        _next.__dict__["_gmlx_orig"] = _orig_next
        _ar.BatchGenerator._next = _next


def _mtp_prefill_init(batch) -> None:
    """One-time APC lookup + prefix trim for an MTP prompt batch.

    Runs on the first ``prompt_step`` call. ``generate()`` also calls it for
    a one-column prompt, which never enters prompt_step (stock prefill runs
    prompt_step while more than one column remains). Lookup ladder: L0 (SpecPrefixCache: whole-prompt KV + full-prompt
    hidden, the only tier the drafter can teacher-force from without a cold
    start) then L1 (shared APCManager: exact / block / disk KV, no hidden).
    Also arms the stock post-prefill store whenever a manager is reachable,
    regardless of which tier (if any) hit.
    """
    if hasattr(batch, "_mtp_full_input_ids"):
        return
    batch._mtp_full_input_ids = batch._input_ids
    batch._mtp_chunk_hiddens = []
    batch._mtp_l1_prefix_len = 0
    # Before the L1 arm rewrites the cold meta.
    batch._mtp_l0_salt = _l0_salt(batch)

    if batch._inputs_embeds is None:
        _log.debug("mtp_prefill_init: no inputs_embeds, owned lookup skipped")
        return

    # The owned lookup (L0, then L1) restores into a single-row prompt
    # batch, whose cache later merges into the live decode batch. mlx-vlm
    # coalesces prompts into multi-row batches too; those skip the owned
    # lookup and keep whatever prefix the stock cache restored at
    # admission, and each row retires at the batch decode's finish seam.
    b = int(batch._input_ids.shape[0])
    if b > 1:
        if not _SPEC_APC_DISABLED:
            _log.warning(
                "owned MTP prefix lookup skipped: prompt batch B=%d > 1 "
                "(its rows keep any prefix the stock cache restored)",
                b,
            )
        return

    # Upstream admission already restored a prefix and built this batch
    # suffix-only: the owned ladder's keys (L0 and L1 both) are full-prompt
    # token ids, so every lookup and store here would run in the wrong
    # space -- a suffix-keyed L0 entry cross-hits a later turn's suffix and
    # its restore clobbers the upstream warm cache. Leave these batches to
    # the stock machinery, which owns their meta and store schedule.
    up_meta = getattr(batch, "_apc_meta", None) or []
    if up_meta and isinstance(up_meta[0], dict) \
            and int(up_meta[0].get("prefix_len") or 0) > 0:
        batch._mtp_upstream_warm = True
        return

    restored = 0
    total = int(batch._input_ids.shape[1])
    # Read by the checkpoint schedule below: with the last token in the
    # chunk no boundary sits one token short of the prompt.
    batch._kq_last_in = _last_in_chunk_ok(batch)
    spec_cache = _get_spec_prefix_cache(batch.model)
    if spec_cache is not None and batch._mtp_l0_salt is not None:
        # The media guard the L1 tiers apply: a turn that adds an image
        # finds the last turn's entry under its per-prefix salt. Pin any
        # PageSpans from lookup through restore so eviction in between cannot
        # release them before restore_l0_span claims them.
        hit = spec_cache.lookup(
            batch._input_ids, salt=batch._mtp_l0_salt,
            accept=_media_safe(batch, batch._input_ids[0].tolist()),
            whole=batch._kq_last_in,
            pin=True)
        pinned_entry = hit[1] if hit is not None else None
        try:
            if hit is not None and _APC_LONGER and hit[0] < total:
                # A next turn that resends the reply as it was written finds
                # prompt plus reply in the shared cache; this level holds the
                # last prompt less one token.
                deeper = _l1_deeper(batch, hit[0])
                if deeper:
                    _log.info(
                        "APC first level passed over: prefix=%d, the shared "
                        "cache holds %d", hit[0], deeper)
                    hit = None
            if hit is not None:
                restored, entry = hit
                spec_cache.restore(entry, batch.prompt_cache)
                if restored == total:
                    # The entry holds this prompt whole, with its first token's
                    # logits: nothing is forwarded. The last column stays in
                    # the batch for generate(), which reads the logits here,
                    # so the rest of the request sees a hit one token short.
                    rows = int(entry.hidden.shape[1])
                    batch._mtp_chunk_hiddens = (
                        [entry.hidden[:, :-1]] if rows > 1 else [])
                    batch._kq_last_out = _last_out(
                        entry.first_logits, entry.hidden[:, -1:])
                    batch._kq_l0_whole = True
                    restored = total - 1
                    _log.info("APC hit: the whole prompt, %d tokens", total)
                else:
                    batch._mtp_chunk_hiddens = [entry.hidden]
                    _log.info("APC hit: prefix=%d suffix=%d", restored,
                              total - restored)
        finally:
            if pinned_entry is not None:
                pinned_entry.unpin()

    manager, mode = _resolve_l1(batch.model)
    if manager is not None:
        try:
            l1_prefix = _l1_lookup_and_arm_store(batch, manager, mode, restored)
            restored = max(restored, l1_prefix)
            if _APC_LONGER and l1_prefix > 0:
                _l1_tail_seed(batch, manager, l1_prefix)
        except Exception:
            _log.warning("APC L1 failed; continuing cold", exc_info=True)

    # Stash the retirement context so the owned B=1 round can store this
    # request's full context (prompt + generated) into the shared APC when it
    # finishes. Keyed on the original full ids (pre-trim) -- the serve-layer
    # prompt_tokens is suffix-only on a warm turn, so it can't be the key.
    # The stash lives on the request's first cache entry, not on the model:
    # the server closes a finished rounds generator lazily (sometimes after
    # the next request's prefill), so a model-level stash races and retires
    # under the wrong key. Must run after the L1 block above -- an exact-tier
    # hit replaces batch.prompt_cache wholesale. B=1 only (this init is gated
    # to B=1); B>1 retirement is handled per-row at the batch decode's
    # finish seam.
    if manager is not None and not _SPEC_APC_RETIRE_DISABLED and batch.prompt_cache:
        meta = (batch._apc_meta or [{}])[0] or {}
        full_ids = [int(t) for t in batch._mtp_full_input_ids[0].tolist()]
        from gmlx.cache.retire_key import lookup_render_ctx
        batch.prompt_cache[0]._kq_apc_retire = {
            "full_ids": full_ids,
            "extra_hash": as_salt(meta.get("extra_hash", 0)),
            "mode": (
                "ckpt"
                if _ckpt_active(batch.model, mode, int(manager.block_size))
                else mode
            ),
            "checkpoint_len": int(meta.get("checkpoint_len", 0) or 0),
            # Live reference: the sidecar keys on ckpt_last_stored, not
            # the cursor value frozen above.
            "apc_meta": meta,
            # Render context for the next-turn LCP key (None off the server
            # path or on a media prompt; retirement then keys as before).
            "render_ctx": lookup_render_ctx(full_ids),
            **_snap_fields(batch, manager),
        }

    if restored > 0:
        _trim_prompt_columns(batch, restored)
        batch._processed_prompt_columns = restored
        batch._mtp_apc_prefix_len = restored


class _PinnedL0Span:
    """Holds a pre-captured LayerPageSpan until deferred L0 store consumes it."""

    __slots__ = ("_span",)

    def __init__(self, span) -> None:
        self._span = span

    def capture_l0_span(self):
        span = self._span
        self._span = None
        return span

    def release(self) -> None:
        span = self._span
        self._span = None
        if span is not None:
            rel = getattr(span, "release", None)
            if callable(rel):
                rel()


def _release_pinned_l0_spans(pinned: list[_PinnedL0Span]) -> None:
    for wrap in pinned:
        wrap.release()


def _pin_l0_entry(entry, pinned: list[_PinnedL0Span]):
    from gmlx.cache.kv_cache import CacheList

    capture_span = getattr(entry, "capture_l0_span", None)
    if callable(capture_span):
        span = capture_span()
        if span is not None:
            wrap = _PinnedL0Span(span)
            pinned.append(wrap)
            return wrap
    if isinstance(entry, CacheList):
        subs = [_pin_l0_entry(sub, pinned) for sub in entry.caches]
        if any(a is not b for a, b in zip(subs, entry.caches)):
            return CacheList(*subs)
    return entry


def _pin_l0_paged_cache(prompt_cache) -> tuple[list, list[_PinnedL0Span]]:
    """Pin paged layer spans before returning from generate().

    A one-token request (max_tokens=1 or immediate EOS) can finish and release
    prompt_cache inside BatchGenerator.next() before run_step_end() runs the
    deferred L0 store. Pinning PageSpan references here is zero-copy and keeps
    the spans alive until the store commits or drops.
    """
    pinned: list[_PinnedL0Span] = []
    try:
        out = [_pin_l0_entry(c, pinned) for c in (prompt_cache or ())]
    except BaseException:
        _release_pinned_l0_spans(pinned)
        raise
    return out, pinned


def _store_after_clear(job) -> None:
    """Run a store that copies the prompt's KV, after the clear the last
    prefill chunk left waiting (gmlx.gen.deferred_clear): the copy then
    takes memory the chunk's freed buffers gave back, not memory beside
    them."""
    deferred_clear.run()
    job()


def _l0_store_job(batch):
    """The store of the prompt's target KV and hidden in L0, one token
    short, as a call; None when no store is due. The call reads the cache
    entries and hidden taken here, so it may run after generate() as long
    as nothing has forwarded the target since.

    Runs as generate() starts: prefill has forwarded every column but the
    last, so the snapshot ends one token before the prompt does. A lookup
    needs a column left to forward for the first token's logits, and a
    recurrent layer's state cannot be rolled back a token, so an entry
    that held the whole prompt could never serve the same prompt sent
    again. A next turn reuses one token less than the prompt.

    Where the last chunk ran the last token (GMLX_SPEC_LAST_IN_CHUNK), the
    snapshot holds the whole prompt and the entry keeps the first token's
    logits beside it: the same prompt sent again forwards nothing, and a
    next turn reuses all of it.

    B=1 only, the same gate as the lookup. The stored single-row snapshot
    is valid for injection into a B>1 batch: SpecPrefixCache.restore
    writes into a fresh single-row prompt_cache, and BatchKVCache.extend
    merges it at the correct per-row offset.

    Skipped on an L1 hit: the captured hidden covers only the suffix, and
    L0 entries pair prompt keys with hidden from the prompt's start.
    """
    full_ids = getattr(batch, "_mtp_full_input_ids", None)
    chunk_hiddens = getattr(batch, "_mtp_chunk_hiddens", None)
    l1_prefix = int(getattr(batch, "_mtp_l1_prefix_len", 0) or 0)
    upstream_warm = getattr(batch, "_mtp_upstream_warm", False)
    b = int(full_ids.shape[0]) if full_ids is not None else 0
    # With streaming, the captured hidden reaches back to column 0 only
    # when retention ran from there: after a mid-request streaming stop the
    # retained span starts past column 0, and with no retention at all
    # nothing is captured. Neither is ever stored as a prompt entry.
    seed_ctx = getattr(batch, "_mtp_seed_ctx", None)
    seed_len = int(seed_ctx["len"]) if seed_ctx else 0
    covers_prompt = seed_len == 0 or (
        int(seed_ctx.get("retained_from") or 0) == 0)
    l0_salt = getattr(batch, "_mtp_l0_salt", None)
    spec_cache = (
        _get_spec_prefix_cache(batch.model)
        if b == 1 and l1_prefix == 0 and covers_prompt and chunk_hiddens
        and l0_salt is not None and not upstream_warm else None
    )
    if spec_cache is None or full_ids is None or not chunk_hiddens:
        _log.debug(
            "APC store skipped: b=%d l1_prefix=%d upstream_warm=%s "
            "full_ids=%s hidden=%s",
            b, l1_prefix, upstream_warm,
            "set" if full_ids is not None else "None",
            "set" if chunk_hiddens else "None",
        )
        return None
    if getattr(batch, "_kq_l0_whole", False):
        # Restored whole from the entry that is this state already.
        return None
    # The last column's output when the last chunk ran it: generate()
    # forwards nothing and the cache holds the whole prompt.
    last = getattr(batch, "_kq_last_out", None)
    # The columns the cache holds: all but the ones generate() forwards.
    held = int(full_ids.shape[1]) - int(batch._input_ids.shape[1]) + (
        0 if last is None else 1)
    if held <= 0 or held == int(getattr(batch, "_mtp_apc_prefix_len", 0) or 0):
        # Nothing forwarded past an L0 hit: the entry it restored from is
        # this state already.
        return None
    parts = list(chunk_hiddens) if last is None else (
        list(chunk_hiddens) + [last.hidden_states[-1]])
    # Window-limited heads only use the trailing capture window (an
    # uncapped entry pins the whole prompt's hidden for nothing). A whole
    # entry keeps the window ahead of its last row, as the chunks do.
    limit = getattr(batch.draft_model, "hidden_capture_limit", None)
    cache = list(batch.prompt_cache)
    ids = full_ids[:, :held]
    first_logits = None if last is None else last.logits

    def store(cache_override=None):
        hidden = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        if limit:
            hidden = hidden[:, -(int(limit) + (0 if last is None else 1)):]
        target_cache = cache if cache_override is None else cache_override
        spec_cache.store(ids, target_cache, hidden, salt=l0_salt,
                         first_logits=first_logits)
        _log.info("APC store: tokens=%d layers=%d", held, len(target_cache))

    return store


def _mtp_seed_stream_init(batch) -> None:
    """Arm per-chunk drafter seeding for this request, if eligible.

    Cold full prefill only (v1): any restored prefix (L0/L1/upstream) or warm
    drafter sidecar keeps the deferred one-shot seed -- correctness identical,
    seeding then still runs after the first token. Eligibility here plus the
    per-chunk B re-check in prompt_step; a mid-request stop keeps the partial
    seed KV (adopted at its true offset) and defers only the remainder.

    The seed KV is request-scoped (built via drafter.make_cache, ridden on
    batch state and handed over via a prompt_cache[0] stash exactly like the
    drafter warm sidecar), never the drafter's own _cache: another request's
    live decode round owns that object.
    """
    if hasattr(batch, "_mtp_seed_ctx"):
        return
    batch._mtp_seed_ctx = None
    drafter = getattr(batch, "draft_model", None)
    if (
        _SEED_STREAM_DISABLED
        or drafter is None
        or not callable(getattr(drafter, "seed_chunk", None))
        or getattr(drafter, "hidden_capture_limit", None) is not None
        or int(batch._input_ids.shape[0]) != 1
        or getattr(batch, "_mtp_upstream_warm", False)
        or getattr(batch, "_mtp_chunk_hiddens", None)
        or int(getattr(batch, "_mtp_l1_prefix_len", 0) or 0) != 0
        or int(getattr(batch, "_processed_prompt_columns", 0) or 0) != 0
        or not batch.prompt_cache
        or getattr(batch.prompt_cache[0], "_kq_apc_drafter_warm", None)
            is not None
    ):
        return
    lp = getattr(batch.prompt_cache[0], "left_padding", None)
    if isinstance(lp, mx.array) and lp.size and int(lp.max()) > 0:
        return
    try:
        drafter.bind(batch.model)
        seed_kv = drafter.make_cache()
    except Exception:
        _log.warning("seed streaming unavailable for this drafter; "
                     "deferred seed", exc_info=True)
        return
    ctx = {
        "kv": seed_kv,
        "len": 0,
        "active": True,
        # Retain chunk hiddens alongside streaming whenever an L0 store can
        # arm: the store needs full-prompt hidden. APC off, or a prompt L0
        # skips => no retention while streaming (the capture-memory win
        # lands there).
        "retain": (_get_spec_prefix_cache(batch.model) is not None
                   and getattr(batch, "_mtp_l0_salt", None) is not None),
        "retained_from": 0,
    }
    batch._mtp_seed_ctx = ctx
    batch.prompt_cache[0]._kq_seed_stream = ctx


def _zero_pad_rows(arr, rows: int):
    pad = mx.zeros((rows - arr.shape[0],) + tuple(arr.shape[1:]), dtype=arr.dtype)
    return mx.concatenate([arr, pad], axis=0)


def _widen_prompt_rope_state(batch, prompt_kwargs: dict) -> dict:
    """Continuous-batch admission can grow the spec prompt batch (and decode
    forwards run at other widths) between chunks; the target caches text
    mrope deltas at the old width and only slices down, never widens, so the
    next chunk forward dies on offsets(B) + rope_deltas(B_old) broadcast.
    Text rows have delta 0, so zero-pad both delta sources to the live width
    (decode-loop twin of this guard: speculative.py injection path)."""
    b = batch._input_ids.shape[0]
    rd = prompt_kwargs.get("rope_deltas")
    if rd is not None and rd.shape[0] < b:
        prompt_kwargs = dict(prompt_kwargs)
        prompt_kwargs["rope_deltas"] = _zero_pad_rows(rd, b)
    lm = getattr(batch.model, "language_model", batch.model)
    rd = getattr(lm, "_rope_deltas", None)
    if rd is not None and rd.shape[0] < b:
        lm._rope_deltas = _zero_pad_rows(rd, b)
    return prompt_kwargs


def _ckpt_plain_post_prefill(result) -> None:
    """Full-prompt checkpoint store for a stock-path ckpt batch. Never
    raises."""
    try:
        cache = getattr(result, "prompt_cache", None) or []
        stash = getattr(cache[0], "_kq_apc_retire", None) if cache else None
        if stash is None or stash.get("mode") != "ckpt":
            return
        from gmlx.cache.snapshot import (
            ckpt_full_store_redundant,
            ckpt_replay_stands_in,
            ckpt_store,
        )

        m = stash.get("apc_meta")
        extra_hash = as_salt(stash.get("extra_hash", 0))
        if ckpt_replay_stands_in(stash["manager"], stash["full_ids"], cache,
                                 extra_hash=extra_hash,
                                 keep=(m or {}).get("ckpt_p_stable"),
                                 beside_turn=ckpt_full_store_redundant(m)):
            pass
        elif ckpt_full_store_redundant(m):
            _log.info("APC ckpt post-prefill store skipped: render-stable "
                      "boundary landed")
        else:
            # Free deferred prompt scratch before copying the full-prompt KV,
            # matching speculative._ckpt_post_prefill.
            deferred_clear.run()
            if ckpt_store(
                    stash["manager"], stash["full_ids"], cache,
                    extra_hash=extra_hash, keep=(m or {}).get("ckpt_p_stable")):
                if m is not None:
                    m.setdefault("ckpt_stored_boundaries", []).append(
                        len(stash["full_ids"]))
    except Exception:
        _log.warning("APC plain post-prefill store failed; continuing",
                     exc_info=True)


def install_full_prompt_mtp_prefill() -> None:
    """Retain full-prompt hidden through the BatchGenerator MTP prefill so the
    native head teacher-forces the whole prompt into its KV (llama parity).

    mlx-vlm's ``PromptProcessingBatch`` chunks prefill: intermediate chunks
    (``prompt_step``) discard the model output (only KV-cache side-effects
    survive), then ``generate()`` runs the final chunk with
    ``return_hidden=True``.  The MTP drafter thus only sees hidden for that
    last chunk -- often 1 token -- and acceptance erodes at depth.

    This patch makes ``prompt_step`` also request ``return_hidden=True`` on
    MTP batches, accumulating per-chunk hidden in ``_mtp_chunk_hiddens``.
    ``generate()`` then concatenates them with the final chunk's hidden so
    ``speculative_hidden_state`` returns full-prompt hidden to the drafter.

    Also installs the owned-path APC surface: the L0 SpecPrefixCache
    (whole-prompt KV + hidden, in-memory) plus the L1 shared APCManager
    (exact / block / disk tiers -- the same manager the stock
    non-speculative path uses, reached via ``model._kq_apc_manager``, which
    ``_install_apc_manager_stash`` captures at BatchGenerator construction).
    Kill switch for both tiers: ``GMLX_SPEC_APC=0``.

    Idempotent.  Only MTP batches (``self.draft_kind == "mtp"``) are affected;
    eagle3 / dflash keep the stock path.
    """
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    # L1 plumbing is idempotent on its own flags, so it installs (or
    # repairs) even when the prefill override is already in place.
    _bind_l1_view()
    # The L1 disk tier serializes through mlx-vlm's DiskBlockStore, which
    # has no arm for QSAKVCache and refuses the whole exact snapshot.
    # Installed here as well as in serve patches so embedded/test users of
    # the spec engine get disk APC.
    from gmlx.cache.apc_qsa import install_qsa_apc_support
    install_qsa_apc_support()
    _install_apc_manager_stash()
    _install_ckpt_checkpoint_store()
    _install_plain_ckpt_decode()
    _install_exact_anchor_pick()
    _install_restored_prompt_progress()
    _install_l0_tenant_rows()

    if getattr(PromptProcessingBatch, _FULL_PREFILL_FLAG, False):
        return

    _orig_prompt_step = PromptProcessingBatch.prompt_step
    _orig_generate = PromptProcessingBatch.generate
    _orig_init = PromptProcessingBatch.__init__

    def _resolve_mtp_prefill_step(model=None) -> int:
        # Honor the serve path's PREFILL_STEP_SIZE env override
        # (mlx_vlm.server.generation.get_prefill_step_size) so MTP prefill
        # can be chunked smaller to cap peak memory. Else a streamed model
        # takes the step serve adopted for it.
        from gmlx._vendor.mlx_vlm.generate.ar import DEFAULT_PREFILL_STEP_SIZE
        from gmlx.stream.installs import wrapper_chain

        if "PREFILL_STEP_SIZE" in os.environ:
            return int(os.environ["PREFILL_STEP_SIZE"])
        for m in wrapper_chain(model):
            step = getattr(m, "_gmlx_adopted_prefill_step", None)
            if step:
                return int(step)
        return DEFAULT_PREFILL_STEP_SIZE

    def _mtp_init(self, *args, **kwargs) -> None:
        warm = kwargs.get("warm_cache")
        if warm is not None and kwargs.get("draft_kind") == "mtp":
            # Stock admission merges a warm hit to the generator's kv_bits
            # layer types and keeps a packed exact entry packed. MTP
            # batches run fp16 KV under uniform KV bits, so a packed row
            # cannot join them. Recover it to float before the stock init
            # prepares its padding, as the owned L1 merge does.
            model = kwargs.get("model", args[0] if args else None)
            if _live_kv_quant_config(model) is None:
                from gmlx.cache.kv_cache import release_prompt_cache
                from gmlx.spec.kv_quant import dequantize_exact_row

                warm_deq = dequantize_exact_row(warm)
                kwargs["warm_cache"] = warm_deq
                if any(a is not b for a, b in zip(warm, warm_deq)):
                    release_prompt_cache(warm, exclude=warm_deq)
        _orig_init(self, *args, **kwargs)
        # Re-enable chunked prefill.  Stock mlx-vlm nulls prefill_step_size
        # for speculative models because intermediate chunks discard hidden;
        # our prompt_step captures it, so the gate no longer applies.
        # Restoring at construction (not first prompt_step) matters: the
        # scheduler consults needs_processing() first, and with a None step
        # an APC-less deep prompt would one-shot the whole prefill.
        if (getattr(self, "draft_kind", None) == "mtp"
                and self.prefill_step_size is None):
            self.prefill_step_size = _resolve_mtp_prefill_step(
                getattr(self, "model", None))
        # Stock (non-speculative) batches get the checkpoint tier here:
        # lookup, prefix trim, cursor arming, retirement stash.
        if getattr(self, "draft_kind", None) is None and not _SPEC_APC_DISABLED:
            ckpt_on = False
            try:
                # Ckpt-active hybrids under kvarn convert their stock B=1
                # single-stream caches in place before arming, so the
                # layout signature, lookup, and every store see the same
                # kvarn classes. Must run here: the outer batch rebuild
                # (kvarn_serve) would install batch classes the tier is
                # blind to; after conversion its shared decline predicate
                # trips instead. kwargs is load-bearing -- stock init
                # consumes and drops the scheme/bits constructor params.
                manager, mode = _resolve_l1(self.model)
                if manager is not None:
                    from gmlx.cache.kvarn_serve import ensure_ppb_kvarn

                    ckpt_on = _ckpt_active(
                        self.model, mode, int(manager.block_size))
                    ensure_ppb_kvarn(self, kwargs, ckpt_active=ckpt_on)
            except Exception:
                _log.warning(
                    "kvarn ckpt cache conversion failed; continuing stock",
                    exc_info=True,
                )
            try:
                if ckpt_on and all_short_lived(self._apc_meta):
                    # A short-lived batch makes no lookup and no store.
                    for meta in self._apc_meta:
                        meta["checkpoint_len"] = 0
                        meta["checkpoint_lengths"] = []
                    self._apc_harvest_enabled = False
                else:
                    _plain_ckpt_init(self)
                _plain_anchor_init(self)
            except Exception:
                _log.warning(
                    "APC plain ckpt init failed; continuing stock", exc_info=True
                )

    # The decay's layer swaps each chunk's width in around this body, and
    # the chunk sizing and checkpoint schedule here read it. A decay that
    # installed first sits under this body, which never calls it for an MTP
    # batch, so the body swaps the width in itself.
    decay_under = wrapped_with(_orig_prompt_step, prefill_decay.STEP_LAYER)

    def _mtp_prompt_step(self) -> int:
        if self.draft_kind != "mtp":
            return _orig_prompt_step(self)
        if decay_under:
            return prefill_decay.with_decayed_step(self, _mtp_chunk)
        return _mtp_chunk(self)

    def _mtp_chunk(self) -> int:
        # cb_phase flips the prefill caps by wrapping the stock
        # prompt_step, but this body replaces it for MTP batches, so the
        # flip must happen here too: the decode caps set no buffer size
        # limit, and a multi-thousand-token chunk under them keeps its
        # transients live in large command buffers and OOMs the GPU on
        # deep prompts.
        from gmlx.serve.cb_phase import flip
        flip("prefill", getattr(self, "model", None))

        if not hasattr(self, "_mtp_full_input_ids"):
            if self.prefill_step_size is None:
                self.prefill_step_size = _resolve_mtp_prefill_step(
                    getattr(self, "model", None))
            # APC lookup (L0 then L1) + prefix trim + store arming.
            _mtp_prefill_init(self)
            _mtp_seed_stream_init(self)

        if not self.needs_processing():
            return 0

        # Depth-decayed step: shrink only when this chunk's score transient
        # would exceed the cap (see prefill_decay; keeps MoE weight
        # amortization at shallow depth instead of a global small step).
        step = prefill_decay.decayed_for_batch(self) or self._inputs_embeds.shape[1]
        n = min(step, self._inputs_embeds.shape[1] - 1)

        if not hasattr(self, "_mtp_padding_widened"):
            self._mtp_padding_widened = True
            for c in self.prompt_cache:
                lp = getattr(c, "left_padding", None)
                if isinstance(lp, mx.array) and lp.ndim > 0 and lp.size > 1:
                    max_lp = int(lp.max())
                    if max_lp >= n:
                        n = min(max_lp + 1, self._inputs_embeds.shape[1] - 1)
                    break

        checkpoint_col = self._next_apc_checkpoint_column()
        if checkpoint_col is not None:
            n = min(n, checkpoint_col - self._processed_prompt_columns)
        # A final chunk under ~3 simdgroup tiles routes the projections
        # through the skinny-M kernels, whose accumulation order seeds fp
        # noise that stacked recurrent (GDN) layers amplify into
        # first-token divergence. Absorb such a tail into this chunk so
        # every chunk stays in the wide-GEMM regime. Checkpoint columns
        # stay exact.
        min_tail = env_int("GMLX_PREFILL_MIN_TAIL", 48)
        if checkpoint_col is None and min_tail > 0:
            rem1 = self._inputs_embeds.shape[1] - 1
            tail = rem1 - n
            if 0 < tail < min_tail:
                n = rem1        # absorb: overshoot bounded by min_tail-1
        # A right-padded batch (APC warm and cold rows together) ends a
        # chunk at each shorter row's last real column and keeps that row's
        # logits, since later chunks feed it only pad (stock prompt_step).
        start = self._processed_prompt_columns
        if self._right_pad_per_row is not None:
            ends = [e for e in self._suffix_lens if e > start]
            if ends:
                n = min(n, min(ends) - start)
        # Media requests ride this body too: keep image blocks whole (a
        # boundary inside a block moves to its edge, see media_spans). A
        # block that extends the chunk past a row end keeps that row's
        # logits at its own column.
        from gmlx.gen.media_spans import span_aware_prompt_n
        n_span = span_aware_prompt_n(self, n)
        n = prefill_decay.fit_cut(self, n_span) if n_span < n else n_span
        if n <= 0:
            return 0
        # The chunk that ends one column short of the prompt runs that
        # column too. A checkpoint due there keeps the split.
        last_in = (getattr(self, "_kq_last_in", False)
                   and checkpoint_col is None
                   and n == int(self._inputs_embeds.shape[1]) - 1)
        if last_in:
            n += 1
        # The columns this chunk takes off the prompt: the last one stays
        # for generate(), which reads its output from _kq_last_out.
        nb = n - 1 if last_in else n
        # The table rows the chunk reads go to the page cache beside its
        # forward, after the restore above trimmed what the cache holds.
        read_ahead(self, n)
        from gmlx.gen import prefill_tail
        if prefill_tail.tail_model(self.model):
            prefill_tail.arm_batch(self)
        prompt_kwargs = self._prompt_kwargs_for_step(n)
        prompt_kwargs = _widen_prompt_rope_state(self, prompt_kwargs)
        with lora_rows.published(getattr(self, "uids", [])):
            out = self.model(
                self._input_ids[:, :n],
                cache=self.prompt_cache,
                inputs_embeds=self._inputs_embeds[:, :n],
                n_to_process=n,
                return_hidden=True,
                **prompt_kwargs,
            )
        chunk_hidden = out.hidden_states[-1]
        last_arrays = []
        if last_in:
            last_hidden = chunk_hidden[:, -1:]
            chunk_hidden = chunk_hidden[:, :-1]
            lm = getattr(self.model, "language_model", self.model)
            self._kq_last_out = _last_out(
                lm.speculative_logits_from_hidden(last_hidden), last_hidden)
            last_arrays = [self._kq_last_out.logits, last_hidden]
        finished = []
        if self._right_pad_per_row is not None:
            finished = [i for i, e in enumerate(self._suffix_lens)
                        if start < e <= start + n]
            logits = out.logits if hasattr(out, "logits") else out
            for i in finished:
                self._finished_prompt_logits[i] = mx.contiguous(
                    mx.array(logits[i, self._suffix_lens[i] - start - 1]))
        # Seed streaming: teacher-force this chunk into the request-scoped
        # head KV at the head's running offset. The shifted span for
        # columns [c0, c0+nb) is prompt[c0+1 : c0+nb+1], always in range
        # because generate() keeps at least one residual column (the n-1
        # cap above, or the last column a chunk that ran it leaves to
        # generate()). A failure or a widened batch stops streaming but
        # keeps the partial KV: the owned round adopts it at its true
        # offset and seeds only the remainder.
        seed_ctx = getattr(self, "_mtp_seed_ctx", None)
        streamed = False
        if seed_ctx is not None and seed_ctx["active"]:
            if int(self._input_ids.shape[0]) != 1:
                seed_ctx["active"] = False
            else:
                c0 = int(self._processed_prompt_columns)
                try:
                    self.draft_model.seed_chunk(
                        self._mtp_full_input_ids[:, c0 + 1:c0 + nb + 1],
                        chunk_hidden, seed_ctx["kv"])
                    seed_ctx["len"] += nb
                    streamed = True
                except Exception:
                    _log.warning("seed streaming failed at column %d; "
                                 "deferred seed for the remainder", c0,
                                 exc_info=True)
                    seed_ctx["active"] = False
        # Teacher-forcing drafters (native MTP heads) seed their KV from the
        # whole prompt hidden, so every chunk is retained except when the
        # chunk just streamed and no L0 store is armed (nothing downstream
        # reads it). Shared-KV drafters (gemma-4 assistant) read only the
        # last position: keeping just the newest chunk caps capture memory
        # at O(chunk) instead of O(prompt), GBs at deep context.
        if callable(getattr(self.draft_model, "prefill_from_target_hidden", None)):
            if streamed and not seed_ctx["retain"]:
                pass
            elif int(chunk_hidden.shape[1]) == 0:
                # A prefill-tail chunk skipped every final-layer row: drop
                # the empty placeholder so async_eval still tracks the cache.
                chunk_hidden = None
            else:
                if (seed_ctx is not None and not seed_ctx["retain"]
                        and not self._mtp_chunk_hiddens):
                    # Streaming stopped mid-request with no retention so
                    # far: the retained span starts here, not at column 0.
                    seed_ctx["retained_from"] = int(
                        self._processed_prompt_columns)
                self._mtp_chunk_hiddens.append(chunk_hidden)
                # Window-limited heads can't use context beyond the trailing
                # hidden_capture_limit positions; an uncapped capture pins the
                # whole prompt's hidden (GBs at deep context). The drafter's
                # teacher-force self-aligns to the trailing h_len positions.
                limit = getattr(self.draft_model, "hidden_capture_limit", None)
                if limit:
                    total = sum(int(h.shape[1]) for h in self._mtp_chunk_hiddens)
                    if total > limit:
                        merged = (self._mtp_chunk_hiddens[0]
                                  if len(self._mtp_chunk_hiddens) == 1
                                  else mx.concatenate(self._mtp_chunk_hiddens, axis=1))
                        self._mtp_chunk_hiddens = [merged[:, -limit:]]
        elif (streamed or not _SKIP_UNREAD_HIDDEN
              or int(self._inputs_embeds.shape[1]) - nb <= 1):
            self._mtp_chunk_hiddens = [chunk_hidden]
        else:
            # The next chunk replaces this one's hidden before anything
            # reads it. Left out of the evaluation, the forward's last
            # layer runs only what the cache keeps (its key and pool
            # writes), as in a plain prefill chunk, not its attention
            # output, MoE and the final norm over every row.
            self._mtp_chunk_hiddens = []
            chunk_hidden = None
        hidden = [] if chunk_hidden is None else [chunk_hidden]
        # A forward that submitted nothing as it was built clears here,
        # ahead of its evaluation.
        deferred_clear.run()
        # With _CKPT_ASYNC the checkpoint store runs before the wait below:
        # its copies queue behind this chunk's forward, and the host builds
        # them while the GPU runs the forward's tail. The hidden the drafter
        # reads is submitted first, so its build is not left to that wait.
        # A chunk that ends at no checkpoint, runs neither the prompt's last
        # column nor a row's end and streams no seed has nothing read back
        # before the next chunk: it is submitted as the stock prompt step
        # submits, so the host builds the next chunk while the GPU runs it.
        quiet = not (last_in or finished or streamed
                     or (checkpoint_col is not None
                         and start + nb >= checkpoint_col))
        # Whether the chunk waited for its forward: its clear then runs with
        # the GPU idle unless it is held for the next submit.
        waited = False
        def _eval_cache_items(caches_seq) -> list:
            out_items = []
            for c in caches_seq:
                if callable(getattr(c, "lazy_arrays", None)):
                    out_items.append(c.lazy_arrays())
                elif getattr(c, "is_pooled", False) and callable(
                    getattr(c, "pool_eval_arrays", None)
                ):
                    out_items.append(c.pool_eval_arrays())
                else:
                    out_items.append(c.state)
            return out_items

        if _CKPT_ASYNC:
            from gmlx.serve.cb_phase import one_buffer
            with one_buffer():
                mx.async_eval((hidden or _eval_cache_items(self.prompt_cache))
                              + last_arrays
                              + [self._finished_prompt_logits[i]
                                 for i in finished])
        elif quiet and _QUIET_CHUNKS:
            mx.async_eval(_eval_cache_items(self.prompt_cache) + hidden)
        else:
            mx.eval(_eval_cache_items(self.prompt_cache) + hidden
                    + last_arrays
                    + [self._finished_prompt_logits[i] for i in finished]
                    + (_eval_cache_items(seed_ctx["kv"]) if streamed else []))
            waited = True
        # Each branch submits the chunk's reads of a held table, with the
        # cache states or the hidden that reads them (the draft heads read
        # none): the checkpoint store's room making may drop it.
        pass_submitted()
        self._processed_prompt_columns += nb
        # Stock prompt_step reports the cache after each chunk to the APC
        # memory plan, which evicts idle entries ahead of the growth.
        coordinator = getattr(self, "_apc_coordinator", None)
        if coordinator is not None:
            coordinator.observe_cache(
                self.prompt_cache,
                max(self._cached_tokens_per_row)
                + self._processed_prompt_columns,
                batch_size=len(self.uids))
        # The ckpt cursor rides the wrapped stock store (see
        # _install_ckpt_checkpoint_store). A chunk that ran the last
        # column has no checkpoint due (checked above), and the cache is
        # one column past the count the store keys on.
        if not last_in:
            self._kq_ckpt_async = _CKPT_ASYNC
            try:
                self._store_apc_exact_checkpoints()
            finally:
                self._kq_ckpt_async = False
        # Nor does a chunk that ran neither the prompt's last column nor a
        # row's end wait at all: the next chunk queues behind its work.
        if _CKPT_ASYNC and (last_in or finished or streamed):
            mx.eval(_eval_cache_items(self.prompt_cache) + hidden
                    + last_arrays
                    + [self._finished_prompt_logits[i] for i in finished]
                    + (_eval_cache_items(seed_ctx["kv"]) if streamed else []))
            waited = True
        _trim_prompt_columns(self, nb)
        # What the process held before the clear prices the next count of
        # memory wired outside it.
        from .speculative import _KEEP_BUFFERS

        if not _KEEP_BUFFERS:
            if waited:
                deferred_clear.at_chunk_end()
            else:
                # The GPU still runs this chunk, so the clear's host time
                # passes under it, as at the end of a stock prompt step.
                # Held, it would run ahead of the next chunk's first submit
                # where a forward submits nothing as it is built (Hy4-flash),
                # with the GPU idle. Scratch freed after this clear waits in
                # the cache for the next chunk's end.
                deferred_clear.clear_now()
                if not self.needs_processing():
                    # The last chunk: the whole-prompt store and the first
                    # decode round still take the clear held for them.
                    deferred_clear.at_chunk_end()
        return n

    def _mtp_generate(
        self, sampler, stop_criteria, compute_logprobs=True, top_logprobs_k=0,
        rows=None,
    ):
        l0_queue = l0_job = None
        if self.draft_kind == "mtp":
            # A one-column prompt never enters prompt_step, so the APC
            # lookup/store arming runs here instead. Idempotent otherwise.
            _mtp_prefill_init(self)
            # Taken before the last column runs, so the entry serves a
            # resend of this prompt (see _l0_store_job). Where generate()
            # forwards nothing, the serve step may store it after the
            # first token is queued.
            try:
                l0_job = _l0_store_job(self)
                if (l0_job is not None and _L0_AFTER_FIRST
                        and getattr(self, "_kq_last_out", None) is not None):
                    from .speculative import step_end_queue

                    l0_queue = step_end_queue()
                if l0_job is not None and l0_queue is None:
                    # One clear before the first token: the first round's
                    # end clears what the copy leaves, as it would have.
                    waiting = deferred_clear.pending()
                    _store_after_clear(l0_job)
                    if waiting:
                        deferred_clear.at_chunk_end()
            except Exception:
                _log.warning("APC store failed; continuing", exc_info=True)
        result = _orig_generate(
            self,
            sampler,
            stop_criteria,
            compute_logprobs=compute_logprobs,
            top_logprobs_k=top_logprobs_k,
            rows=rows,
        )
        if l0_queue is not None and l0_job is not None:
            stream = mx.default_stream(mx.default_device())
            src_cache = getattr(result, "prompt_cache", None) or self.prompt_cache
            try:
                pinned_cache, pinned_spans = _pin_l0_paged_cache(src_cache)
            except Exception:
                _log.warning("APC store failed; continuing", exc_info=True)
            else:
                job = l0_job

                def l0_after_first():
                    try:
                        with mx.stream(stream):
                            _store_after_clear(
                                (lambda: job(pinned_cache))
                                if pinned_spans
                                else job
                            )
                    finally:
                        _release_pinned_l0_spans(pinned_spans)

                l0_queue.append(l0_after_first)
        from gmlx._vendor.mlx_vlm.generate.ar import (
            GenerationBatch,
            SpeculativeGenerationBatch,
        )

        if self.draft_kind != "mtp" or not isinstance(
            result, SpeculativeGenerationBatch
        ):
            # Plain GenerationBatch runs the deferred clear in _prefill_arm or
            # after step 1's submit; flush here only for unknown batch types.
            if not isinstance(result, (GenerationBatch, SpeculativeGenerationBatch)):
                deferred_clear.run()
            # Stock-path ckpt batches store the full prompt here, the
            # moment the MTP path stores it at rounds entry: prefill just
            # finished, the first token is out, its KV not yet appended.
            if (
                getattr(self, "_kq_ckpt_armed", False)
                and getattr(self, "draft_kind", None) is None
            ):
                _ckpt_plain_post_prefill(result)
            return result
        chunk_hiddens = getattr(self, "_mtp_chunk_hiddens", None)
        full_ids = getattr(self, "_mtp_full_input_ids", None)
        l1_prefix = int(getattr(self, "_mtp_l1_prefix_len", 0) or 0)
        if not chunk_hiddens:
            # No captured chunks: either prompt_step never ran (a one-column
            # prompt, or a one-column suffix after an L1 hit) and stock
            # prompt_tokens/hidden are already an aligned pair (suffix-only
            # on an L1 hit), or seed streaming ran without retention and
            # result.hidden is already the residual unstreamed tail
            # (retention accompanies an armed L0 store, so none can fire
            # then). result.hidden needs no rebuild.
            full_hidden = result.hidden
        else:
            parts = chunk_hiddens + [result.hidden]
            full_hidden = mx.concatenate(parts, axis=1)
        seed_ctx = getattr(self, "_mtp_seed_ctx", None)
        seed_len = int(seed_ctx["len"]) if seed_ctx else 0
        if chunk_hiddens:
            if seed_len > 0:
                # Columns [0, seed_len) are already teacher-forced into
                # the streamed head KV; hand the owned round only the
                # residual hidden so its seed call covers exactly the
                # unstreamed tail at the adopted offset.
                rfrom = int(seed_ctx.get("retained_from") or 0)
                result.hidden = full_hidden[:, seed_len - rfrom:]
            else:
                result.hidden = full_hidden
        if chunk_hiddens and full_ids is not None:
            # On an L1 hit the captured hidden covers only the forwarded
            # suffix, so hand the drafter the matching suffix tokens: the
            # teacher-forcing (token, hidden) pair must stay positionally
            # aligned. The missing prefix can only affect draft acceptance,
            # never correctness -- verify catches every draft.
            # A drafter seed (_l1_tail_seed) puts the hidden of the rows
            # ahead of the suffix back, as a trimmed capture has them.
            result.prompt_tokens = (
                full_ids[:, l1_prefix:]
                if l1_prefix > 0 and not getattr(self, "_mtp_l1_seeded", False)
                else full_ids
            )

        return result

    PromptProcessingBatch.__init__ = link(_mtp_init, _orig_init)
    PromptProcessingBatch.prompt_step = link(_mtp_prompt_step, _orig_prompt_step)
    PromptProcessingBatch.generate = link(_mtp_generate, _orig_generate)
    setattr(PromptProcessingBatch, _FULL_PREFILL_FLAG, True)
    if _SPEC_APC_DISABLED:
        apc_status = "off"
    elif _L1_BOUND[0]:
        apc_status = "on: L0+L1"
    else:
        apc_status = "on: L0 only"
    _debug_note(
        f"[mtp] serve prefill: full-prompt hidden capture installed (APC {apc_status})"
    )
