"""MTP speculative decoding: single-stream (B=1) and batched (B>1).

Owns the decode loop, the prefill, and the rejection walk; rides the model's
verify forward, the drafter, and the stock KV cache. Generic across drafter
kinds: a native MTP-head drafter and an assistant-model drafter differ only in
which optional hooks they expose, never in this loop's control flow.

The walk samples every verify position into one deferred graph and takes the
accepted-prefix length from an on-device reduction, so a round costs a single
host sync rather than one per position. Draft and target sampling share a
per-round RNG start state, so a position's draft and target draws agree whenever
their distributions do, which keeps acceptance high.

A native MTP head carries its own KV cache, seeded and extended through the
drafter's prefill_from_target_hidden and accept_verified_tokens hooks; an
assistant-model drafter exposes neither and skips them. rollback_speculative_cache
restores a target's hybrid (e.g. gated-delta) cache state where it needs it and is
a no-op on a dense cache.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import logging
import math
import os
import resource
import statistics
import sys
import threading
import time
import weakref
from typing import Any, ParamSpec
from collections.abc import Callable, Iterator

import mlx.core as mx
import gmlx.lora_rows as lora_rows
from gmlx.spec import verify_submit as _verify_submit
from gmlx import mlx_guards
from gmlx.cache.kv_append import eval_cache as _eval_cache
from gmlx.cache.kv_append import release as _release_kv
from gmlx.cache import row_ends as _row_ends
from gmlx.cache.media_salt import as_salt
from gmlx.envflags import env_bool, env_float, env_int, env_value
from gmlx.gen import deferred_clear
from gmlx.gen.logprobs import RoundLogprobs
from gmlx.gen.thinking_budget import drop_mtp_hook
from gmlx.serve.row_sampling import RowSampler

# Speculative round helpers + the draft/target RNG coupler, owned here (see
# spec_helpers) instead of mlx-vlm's private speculative API. The drafter model
# classes and mlx_vlm.models.cache are still consumed from mlx-vlm by design.
from .helpers import (
    _MTPVerifyResult,
    _SpeculativeSamplerRNG,
    _append_arrays,
    _copy_rng_state,
    _restore_rng_state,
    _rng_state_is,
    _buffer_mtp_target_cache,
    _can_reread_shared_kv,
    _resolve_block_total,
    _mtp_cache_offset_max,
    _mtp_draft_hidden,
    _mtp_draft_position,
    _mtp_next_block_size,
    _mtp_shared_kv_from_prompt_cache,
    _mtp_verify_target,
    _record_speculative_round,
    _align_shared_kv_states as _materialize_shared_kv,
    _slice_shared_kv_after_reject,
    _slice_shared_kv_batch,
    generation_stream,
)
from . import topk
from .context_copy import (PromptCopy, PromptIndex, RollingSuffixCopy,
                           context_copy_enabled, copy_limit, copy_off_reason)
from .park_ring import ParkRing
from .row_procs import SpecRowProcessors, batch_processors

_log = logging.getLogger(__name__)

_PREFILL_CHUNK = 2048

_round_log_state = {"fh": None, "path": None, "idx": 0}


def _round_log_open():
    # Env-gated per-round timing for the serve-vs-in-process depth study.
    # Reopens when GMLX_ROUND_LOG changes so one process can write several
    # files (e.g. one per depth in-process).
    path = os.environ.get("GMLX_ROUND_LOG")
    if not path:
        return None
    st = _round_log_state
    if st["path"] != path:
        if st["fh"] is not None:
            st["fh"].close()
        st["fh"] = open(path, "a")
        if _ROUND_PROFILE:
            st["fh"].write("# idx\tdraft_ms\tverify_ms\twalk_ms\temit_ms\tbook_ms\ttotal_ms\taccepted\tbs\tgap_ms\tcopied\trows\n")
        else:
            st["fh"].write("# idx\tcompute_ms\temit_ms\tbook_ms\ttotal_ms\taccepted\tbs\tgap_ms\tcopied\trows\n")
        st["path"] = path
    return st


@atexit.register
def _round_log_close():
    fh = _round_log_state["fh"]
    if fh is not None:
        try:
            fh.close()
        except Exception:  # noqa: S110 - atexit; the handle may be gone
            pass


# Wrapper entry time of the request in flight, for the round log's pre note.
_pre_stamp: list = [None]
# Host stamps between that entry and the first round, for the same note:
# the checkpoint store, the target cache buffering, the drafter's context
# seed, its sidecar store.
_pre_parts: list = []


def _pre_part(name):
    if _pre_stamp[0] is not None and _round_log_state["path"]:
        _pre_parts.append((name, time.perf_counter()))


def _round_log_session(kv_offset, max_tokens):
    # Delimit one generation's rounds; kv_offset ~= prompt depth.
    st = _round_log_open()
    if st is None:
        return
    st["fh"].write(f"# session kv={int(kv_offset)} maxtok={int(max_tokens)}"
                   f" t={time.perf_counter():.6f}\n")
    st["fh"].flush()
    st["idx"] = 0


# Host stamps inside a round, written with the round's stage stamps when
# the round log is on: the end of each submission (walk, commit, next
# draft, each verify built ahead, the sync), so a command buffer can be
# put to the submission that committed it.
_spans: list = []


def _span(name):
    if _round_log_state["path"]:
        _spans.append(f"{name}={time.perf_counter():.6f}")


def _round_log_note(text):
    # Mid-session comment row; parsers skip '#' lines.
    st = _round_log_open()
    if st is None:
        return
    st["fh"].write(f"# {text}\n")
    st["fh"].flush()


def _round_log(compute_ms, emit_ms, book_ms, accepted, bs,
               draft_ms=None, verify_ms=None, walk_ms=None,
               gap_ms=None, copied=0, rows=1):
    # copied: drafts a context copy round took from the prompt, 0 for a
    # drafter round. rows: the rows whose drafts the round verified;
    # accepted is their mean accept. A forced or plain round has none.
    st = _round_log_open()
    if st is None:
        return
    gap_col = f"\t{gap_ms or 0.0:.3f}\t{int(copied)}\t{int(rows)}"
    if _ROUND_PROFILE and draft_ms is not None:
        total = draft_ms + verify_ms + walk_ms + emit_ms + book_ms
        st["fh"].write(
            f"{st['idx']}\t{draft_ms:.3f}\t{verify_ms:.3f}\t{walk_ms:.3f}\t"
            f"{emit_ms:.3f}\t{book_ms:.3f}\t{total:.3f}\t{accepted}\t{bs}"
            f"{gap_col}\n")
    else:
        total = compute_ms + emit_ms + book_ms
        st["fh"].write(
            f"{st['idx']}\t{compute_ms:.3f}\t{emit_ms:.3f}\t{book_ms:.3f}\t"
            f"{total:.3f}\t{accepted}\t{bs}{gap_col}\n")
    st["fh"].flush()
    st["idx"] += 1


def _argmax_sampler(logits: mx.array) -> mx.array:
    # Greedy-draft fallback for drafters without a built-in argmax path; keeps
    # the caller's leading shape (e.g. [B, 1] for [B, 1, V]).
    return mx.argmax(logits, axis=-1)


# Draft strategy under a sampling target (temp>0). Two lossless schemes (output is
# always the target's sampled token, so both preserve the target distribution):
#   greedy (default): draft the head's argmax, sample the target independently,
#     accept iff equal. Matches llama.cpp's draft-mtp scheme. Deterministic draft
#     consumes no RNG, so coupling overhead is zero.
#   coupled (GMLX_MTP_COUPLED_DRAFT=1): sample the draft + couple the
#     draft/target RNG. Sub-maximal with sorted-CDF samplers (sort-order mismatch
#     between draft/target distributions makes common random numbers disagree even
#     when the modes match). Measured 61% vs 67% greedy on Qwen3.6-27B ultrachat.
_FORCE_GREEDY_DRAFT = not env_bool("GMLX_MTP_COUPLED_DRAFT", False)
_ROUND_PROFILE = env_bool("GMLX_ROUND_PROFILE", False)
# One-shot cache-shape dump for the batched decode rounds: which cache class
# the target forward sees, its offset, and the left-padding spread that picks
# the padded-decode attention path over the plain batched one.
_SHAPE_DEBUG = env_bool("GMLX_SPEC_SHAPE_DEBUG", False)
_shape_logged: set[str] = set()


def _log_cache_shape_once(tag, prompt_cache, n_active):
    if tag in _shape_logged:
        return
    _shape_logged.add(tag)
    kinds: dict[str, int] = {}
    for e in prompt_cache:
        k = type(e).__name__
        kinds[k] = kinds.get(k, 0) + 1
    # First attention-ish entry: the left-padding spread on it is what picks
    # the padded-decode attention path over the plain batched one.
    attn = next((e for e in prompt_cache
                 if getattr(e, "keys", None) is not None), None)
    lp = getattr(attn, "left_padding", None)
    lp_list = lp.tolist() if isinstance(lp, mx.array) else lp
    keys = getattr(attn, "keys", None)
    # First recurrent (gated-delta) entry: its left_padding / lengths are what
    # _create_qwen3_5_ssm_mask reads, and an array mask there disqualifies the
    # fused GDN decode kernel for every linear layer.
    rec = next((e for e in prompt_cache
                if getattr(e, "keys", None) is None), None)
    rlp = getattr(rec, "left_padding", None)
    rlp_list = rlp.tolist() if isinstance(rlp, mx.array) else rlp
    rlen = getattr(rec, "lengths", None)
    rlen_list = rlen.tolist() if isinstance(rlen, mx.array) else rlen
    print(f"[spec] shape-debug {tag}: rows={n_active} entries={len(prompt_cache)} "
          f"kinds={kinds} attn={type(attn).__name__ if attn is not None else None} "
          f"offset={getattr(attn, 'offset', None)} left_padding={lp_list} "
          f"keys={None if keys is None else tuple(keys.shape)} | "
          f"recurrent={type(rec).__name__ if rec is not None else None} "
          f"rec_left_padding={rlp_list} rec_lengths={rlen_list} "
          f"rec_make_mask={hasattr(rec, 'make_mask')}",
          file=sys.stderr, flush=True)
# Walk diagnostics (B=1 loop only). GMLX_WALK_PROFILE=1 splits the walk
# into graph-build / eval / host tail and prints medians at session end.
# =2 additionally stages the eval to split lm_head projection from the
# sampler/accept tail (adds one sync; use =1 for representative totals).
# GMLX_MTP_TOP2_LOG=1 additionally logs how often the draft head's second
# choice equals the target token at the first rejected position (the
# tree-verify branch rescue rate); it disables the drafter's internal-argmax
# fast path so the draft sampler sees logits.
_WALK_PROFILE = env_int("GMLX_WALK_PROFILE", 0)
_TOP2_LOG = env_bool("GMLX_MTP_TOP2_LOG", False)
# GMLX_MTP_PQ_LOG=1 measures, per draft position, the exact-match
# acceptance ceiling (max target prob) and the counterfactual p/q rejection-
# sampling acceptance sum(min(p, q_sharp)) for a sweep of draft-proposal
# sharpness settings, without changing emitted tokens. It forces the drafter's
# logits path (same protocol as the top2 log) and folds the reductions into
# the walk's one sync. Sampling-target (B=1) rounds only; greedy rounds are
# counted as skipped. GMLX_MTP_PQ_TARGET describes the run's target
# sampler as temp:top_k:top_p[:min_p] and must match the run's actual sampling
# flags; the transform mirrors mlx_lm make_sampler (top-p, min-p, then top-k
# masks on untempered logprobs, temperature at the categorical), so profile
# sampling like 1.0:20:0.95 replicates exactly. xtc is not modeled.
_PQ_LOG = env_bool("GMLX_MTP_PQ_LOG", False)
# Stochastic MTP acceptance replaces exact-match acceptance with Leviathan
# rejection sampling under a sampling target (B=1 owned rounds): drafts are
# sampled from a sharpened proposal q (GMLX_MTP_DRAFT_SHARP, temp:top_k:
# top_p), accepted with prob min(1, p/q) against the target's effective
# sampling distribution p, and the first rejection emits a residual
# max(p-q, 0) sample. Output distribution equals plain target sampling;
# tokens are not bit-identical to a non-speculative run. Greedy rounds and
# B>1 keep exact-match. Requires a sampler whose effective distribution the
# walk can reconstruct (the serve _FastPositionedSampler, or a make_sampler
# closure annotated with gmlx_sampling_params); opaque samplers fall
# back to exact-match.
# On by default for sampled rounds; greedy rounds stay token-identical to
# non-speculative decoding. Opt out per process with run/chat
# --no-stochastic-mtp or the server config `stochastic_mtp: false`
# (set_stoch_accept); GMLX_MTP_STOCH_ACCEPT presets it for A/B runs. A
# fallback to exact-match warns only when stochastic acceptance was asked
# for (_STOCH_EXPLICIT). Acceptance gains are measured in docs/benchmarks.md.
def _stoch_env() -> tuple[bool, bool]:
    """(on, explicit) from GMLX_MTP_STOCH_ACCEPT: on unless it says off,
    explicit when it says on."""
    on = env_bool("GMLX_MTP_STOCH_ACCEPT", True)
    return on, on and env_value("GMLX_MTP_STOCH_ACCEPT") is not None


_STOCH_ACCEPT, _STOCH_EXPLICIT = _stoch_env()
# Process-wide override for Medusa typical speculative acceptance
# (--typical-accept / server.typical_accept). None defers to
# GMLX_SPEC_TYPICAL_ACCEPT (default 0.0, strictly lossless).
_TYPICAL_ACCEPT: float | None = None
# Block size of a mixed round (plain rows present): 0 picks it from the
# width (_mixed_block), N >= 2 fixes it.
_MIXED_BLOCK = env_int("GMLX_MTP_MIXED_BLOCK", 0)


def _mixed_block(block_total: int, width: int) -> int:
    """Block size of a round with plain rows. Every row verifies the full
    block, so a plain row's padding costs as much as a draft. Keeping the
    batch near one block of verify positions in all, with at least two
    drafts for the speculating rows, holds the round close to the cost of
    a lone speculating round."""
    if _MIXED_BLOCK > 1:
        return _MIXED_BLOCK
    return max(3, -(-int(block_total) // max(1, int(width))))
# Round gate (B=1 owned rounds): a drafter that publishes round_estimate
# after its draft, the tokens the round is expected to emit, has a round
# under the threshold run as one plain target step instead of a verify.
# "auto" sets the threshold to the measured cost of a verified round over
# that of a gated one, a number fixes it, and 0 turns the gate off. Output
# is unchanged either way: a gated round emits the target's own next token.
_ROUND_GATE_AUTO = os.environ.get("GMLX_SPEC_GATE", "0").strip().lower() == "auto"
_ROUND_GATE = 0.0 if _ROUND_GATE_AUTO else env_float("GMLX_SPEC_GATE", 0.0)
# Deferred row cut (B=1 owned rounds): a drafter that cuts its block to the
# rows worth verifying hands the engine the whole block and the cut as a lazy
# count. After a round that kept every row the engine builds the full-width
# verify while the GPU runs the draft: a cut that again keeps every row
# submits that verify at once, a shorter one restores the cache and builds
# the verify it asks for. 0 has the drafter cut before it returns. Output is
# the same either way.
_DEFER_CUT = env_bool("GMLX_SPEC_DEFER_CUT", True)
# One stream for a round (B=1 owned rounds): the drafter's draft and commit
# and the hidden the next draft seeds from are built on the verify's stream.
# On the thread's default stream every hand-over between drafter and verify
# is an event wait inside a command buffer, and each side commits a buffer
# of its own for it. 0 leaves the drafter on the default stream. Output is
# the same either way.
_ONE_STREAM = env_bool("GMLX_SPEC_ONE_STREAM", True)
# Keep the allocator's free buffers through the end of a speculative
# prefill and through the rounds (1), so a round does not allocate again
# what the clear just freed. The default (0) clears as before.
_KEEP_BUFFERS = env_bool("GMLX_SPEC_KEEP_BUFFERS", False)
# The rounds clear the allocator's cache once every this many tokens.
_CLEAR_TOKENS = 256
# Run that clear in the next round while the GPU works (the default), in
# place of the round's end, where the GPU has only the next block left to
# run: before the next block drafted behind the verify when that block goes
# in the stock buffers (the host then waits in MLX's hold for the verify),
# else before the round's one sync. The first round's, which settles the
# clear the last prefill chunk left for the GPU's next work, runs in the
# second round the same way. The count is the same: a clear booked at a
# round's end runs in the next round, or at the end of the request. A clear
# frees only cached buffers: MLX holds each buffer the work in flight uses
# in its command buffer until that completes. GMLX_SPEC_CLEAR_IN_FLIGHT=0
# clears at the round's end. The serve's release of a finished speculative
# batch reads it too (gmlx.spec.admission). Read at first use.
_CLEAR_IN_FLIGHT = None


def _clear_in_flight() -> bool:
    global _CLEAR_IN_FLIGHT
    if _CLEAR_IN_FLIGHT is None:
        _CLEAR_IN_FLIGHT = env_bool("GMLX_SPEC_CLEAR_IN_FLIGHT", True)
    return _CLEAR_IN_FLIGHT


def _book_clear(held: int | None, due: bool) -> int | None:
    """The token-count clear at a round's end. A clear the last round held
    for this round's work in flight runs here when this round had none. A
    due clear is held for the next round (GMLX_SPEC_CLEAR_IN_FLIGHT).
    Returns the held clear's mark (_run_held_clear), or None."""
    if held is not None and _run_held_clear(held):
        return None
    if due and not _clear_in_flight():
        deferred_clear.clear_now()
        return None
    return deferred_clear.clears() if due else None


def _run_held_clear(mark: int) -> bool:
    """Run a clear held from the round that booked it, ``mark`` the clear
    count then. A clear since, such as another request's prefill chunk
    settling the deferred clear, released what it would: it is dropped.
    Returns whether it ran."""
    if deferred_clear.clears() != mark:
        return False
    deferred_clear.clear_now()
    return True
# A B=1 round commits itself and submits the next draft before it yields its
# tokens, so the GPU drafts while the consumer runs. A consumer that stops
# inside the round has the commit taken back (accept_mark, accept_undo).
_DRAFT_EARLY = env_bool("GMLX_SPEC_DRAFT_EARLY", False)
# Commit a B=1 round and submit the next draft behind the verify, before the
# walk is read, as if every draft were accepted. A round that is not takes
# both back (accept_undo, discard_block, the RNG key) and runs as usual.
_ASSUME_ACCEPT = env_bool("GMLX_SPEC_ASSUME_ACCEPT", False)
# A B=1 round hands a drafter that offers accept_ahead the tokens it emits
# at each verify row before the walk reads them. The drafter runs its accept
# behind the verify; accept_verified_tokens keeps what the walk accepted.
_ACCEPT_AHEAD = env_bool("GMLX_SPEC_ACCEPT_AHEAD", True)
# A verify rebuilt after a missed deferred cut reuses the table rows the
# whole block read, on a model that offers it (reuse_verify_rows).
_REUSE_ROWS = env_bool("GMLX_SPEC_REUSE_ROWS", False)
# Rounds the assumed accept ran on: hits, misses, and hits whose block was
# redrafted because the bonus fell in the id range its head skipped. The
# cut_* counts are verifies built at the last cut's width during the draft
# (GMLX_SPEC_CUT_PREDICT) that the cut then kept or rebuilt.
_assume_stats = {"hit": 0, "miss": 0, "skip": 0, "counted": 0,
                 "ahead": 0, "ahead_cut": 0, "prebuilt": 0, "prebuilt_miss": 0,
                 "nomark": 0, "nofit": 0, "cut_hit": 0, "cut_miss": 0}
# The same submission with no assumption: the commit writes every row, and
# the next draft reads the accepted count on the GPU (drafter counted_ok).
# Same math as the plain order, the drafter's keys in another order.
# GMLX_SPEC_ACCEPT_COUNTED=0 reads the accepted count on the host.
_ACCEPT_COUNTED = env_bool("GMLX_SPEC_ACCEPT_COUNTED", True)
# The verify of a B=1 round is submitted whole before the draft's row cut is
# read, so the host does not wait for the draft: 1 after a round whose cut
# kept every row, 2 every round. A cut that then keeps fewer rows is not
# applied to that round, which verifies the whole block. Unset (-1): the
# drafter's verify_ahead where the verify goes as one submission and the
# drafter gives one, else 2 where the drafter asks for ahead_draft (drafter
# round_levers), else 1 where the verify goes as one submission
# (verify_submit), 0 elsewhere.
_VERIFY_AHEAD = env_int("GMLX_SPEC_VERIFY_AHEAD", -1)
# With VERIFY_AHEAD=2: the verify that goes ahead of its row cut runs the
# rows the cut is expected to keep in place of the whole block. N >= 1: the
# last known cut plus N - 1 rows. A cut that then keeps more rows loses
# them for that round; one that keeps fewer is not applied, as without
# the lever. 0 (off) verifies the whole block. Unset (-1): 1 where the
# drafter asks for ahead_draft, else 0.
_AHEAD_PREDICT = env_int("GMLX_SPEC_AHEAD_PREDICT", -1)
# With AHEAD_PREDICT on and a drafter whose draft costs a step a row
# (draft_rows_cost): the drafter drafts only the rows that verify runs,
# and scores one row past them so the next prediction can grow. Unset
# (-1): on where the drafter asks for it, else off.
_AHEAD_DRAFT = env_int("GMLX_SPEC_AHEAD_DRAFT", -1)
# Deferred row cut: after a round whose cut kept fewer than every row, the
# verify is built while the GPU runs the draft at the width of that cut, as
# it is at the whole width after a round that kept every row. A cut that
# then keeps another count takes the cache back and builds its own. Output
# is the same either way. Unset (-1): on where the drafter asks for it
# (drafter round_levers), else off.
_CUT_PREDICT = env_int("GMLX_SPEC_CUT_PREDICT", -1)
# A B=1 round's draft goes to the GPU as one command buffer a submission,
# so its submit returns once encoded, not when the GPU is most of the way
# through it, and the host builds the verify while the GPU drafts. Unset
# (-1): on where the drafter asks for it, else off.
_DRAFT_ONE_BUFFER = env_int("GMLX_SPEC_DRAFT_ONE_BUFFER", -1)
# The same for the next block drafted behind a verify still in flight
# (counted or assumed accept). Behind a verify in one submission the host
# reaches that block with the verify still running, so its one buffer is
# encoded before the GPU needs it, its submit does not wait in MLX's hold
# for the verify to drain, and the host builds the next verify while the
# GPU drafts. Behind a verify cut into the stock buffers the host reaches
# the block late, and one buffer would leave the GPU waiting for its whole
# encode. Unset (-1): on where the draft goes as one buffer and the verify
# as one submission (verify_submit); 1: wherever the draft goes as one
# buffer; 0: off.
_BEHIND_ONE_BUFFER = env_int("GMLX_SPEC_BEHIND_ONE_BUFFER", -1)
# A B=1 verify in one submission that the round submits at once (built
# with the GPU idle after a missed row cut, or with no cut pending) goes to
# the GPU at each of its marks as it is built, one buffer a mark, so the GPU
# starts on its first layers while the host builds the rest. Same bits.
# Unset (-1): on where the drafter asks for it (verify_stream in its round
# levers: the Hy4 and Hy4-flash DFly2 drafters), else off.
_VERIFY_STREAM = env_int("GMLX_SPEC_VERIFY_STREAM", -1)


def _verify_submit_settings(lm, drafter) -> tuple[bool, frozenset, int]:
    """For ``lm`` with ``drafter``: whether the verify goes as one
    submission (verify_submit), its marks, and how far it goes ahead of the
    row cut (GMLX_SPEC_VERIFY_AHEAD). Where a switch is unset the drafter
    decides: ``verify_one_submit`` in its round levers asks for the one
    submission on a model that takes it only on request, ``verify_marks``
    gives the marks and ``verify_ahead`` the distance with the one
    submission."""
    levers = getattr(drafter, "round_levers", frozenset())
    one = (_verify_submit.enabled(lm, "verify_one_submit" in levers)
           and _ROUND_GATE <= 0)
    marks = _verify_submit.marks_for(getattr(drafter, "verify_marks", None))
    asked = getattr(drafter, "verify_ahead", None)
    if _VERIFY_AHEAD >= 0:
        ahead = _VERIFY_AHEAD
    elif one and asked is not None:
        ahead = asked
    else:
        ahead = 2 if "ahead_draft" in levers else int(one)
    return one, marks, ahead


def _draft_submits(levers: frozenset, one_submit: bool) -> tuple[bool, bool]:
    """Whether the draft goes as one buffer (GMLX_SPEC_DRAFT_ONE_BUFFER),
    and whether the block drafted behind a verify in flight does too
    (GMLX_SPEC_BEHIND_ONE_BUFFER), for the drafter's round ``levers`` and a
    verify in one submission or not."""
    draft = (_DRAFT_ONE_BUFFER > 0 if _DRAFT_ONE_BUFFER >= 0
             else "draft_one_buffer" in levers)
    behind = draft and (_BEHIND_ONE_BUFFER > 0
                        or (_BEHIND_ONE_BUFFER < 0 and one_submit))
    return draft, behind


def _verify_stream(levers: frozenset, one_submit: bool) -> bool:
    """Whether a verify the round submits at once goes to the GPU at its
    marks as it is built (GMLX_SPEC_VERIFY_STREAM), for the drafter's round
    ``levers`` and a verify in one submission or not."""
    return one_submit and (_VERIFY_STREAM > 0 if _VERIFY_STREAM >= 0
                           else "verify_stream" in levers)
# With the commit and next draft submitted behind a verify (assumed or
# counted accept) and the next round's verify going ahead of its row cut,
# that verify is built while the GPU runs this one and submitted as soon as
# the walk is read: once for a full accept (1), or for the N accepted counts
# seen most at this width (N; a count on the GPU is needed for the others).
# A round whose count was not built puts the cache objects back and builds
# its verify as usual.
_VERIFY_PREBUILT = env_int("GMLX_SPEC_VERIFY_PREBUILT", 0)
# A verify built ahead leaves its table rows to its own submission, on a
# model that offers it (hold_verify_rows): a build that is dropped then
# reads none. 1: the builds for counts other than the full accept. 2: every
# build ahead.
_PREBUILT_LATE_ROWS = env_int("GMLX_SPEC_PREBUILT_LATE_ROWS", 0)


def _head_widths(raw: str | None) -> frozenset | None:
    """GMLX_SPEC_VERIFY_HEAD_START's verify widths: "all" (the default,
    unset or empty) for every width, a comma list for those, 0 or none for
    none (None)."""
    raw = (raw or "all").strip().lower() or "all"
    if raw in ("0", "none", "off"):
        return None
    if raw == "all":
        return frozenset(range(1, 65))
    got = frozenset(int(v) for v in raw.replace(" ", "").split(",")
                    if v.isdigit() and int(v) > 0)
    return got or None


# A verify built after its row cut (the round waited for the draft to read
# the cut): while the host waits, the verify's input, top and first layer's
# front are built at each of these widths on a target that offers it
# (speculative_head_start), and the cut's own is taken up. Same bits. On
# Hy4-flash served with its DFly2 drafter this took about 0.09 ms off a
# round at every width (the first buffer goes out that much sooner).
_HEAD_START = _head_widths(env_value("GMLX_SPEC_VERIFY_HEAD_START"))
# Rounds by width and accepted count, for the counts to build ahead.
_prebuilt_seen: dict = {}


def _prebuilt_counts(bs: int, n: int) -> list:
    """The full accept, then the counts seen most at width ``bs``."""
    seen = _prebuilt_seen.get(bs) or {}
    rest = sorted((c for c in seen if c != bs - 1), key=lambda c: -seen[c])
    return [bs - 1] + rest[:max(n - 1, 0)]
# Seed of the process RNG stream at the start of every B=1 speculative
# session (the drafter's draws and the accept uniforms read that stream;
# the request seed only keys the target's own draws). Two servers then
# write the same sampled text for a request. Unset: the stream as it is.
_SESSION_SEED = env_int("GMLX_SPEC_SESSION_SEED", -1)
# Round log note per round: the drafts, the tokens out, and the target's
# top two ids and logits at each emitted position (one more head pass a
# round; for tracing where two arms' texts part, not for timing).
_TOKEN_TRACE = env_bool("GMLX_SPEC_TOKEN_TRACE", False)


def _token_trace(lm, verify, draft_tokens, new_tokens, accepted, bs, emitted):
    n = len(new_tokens)
    with mx.stream(generation_stream):
        rows = _verify_logits(lm, verify)
        if rows.ndim == 3:
            rows = rows[0]
        rows = rows[:n].astype(mx.float32)
        order = mx.argsort(-rows, axis=-1)[:, :2]
        vals = mx.take_along_axis(rows, order, axis=-1)
    ids, top = order.tolist(), vals.tolist()
    cells = " ".join(
        f"{t}:{i[0]}:{i[1]}:{v[0]:.4f}:{v[1]:.4f}"
        for t, i, v in zip(new_tokens, ids, top))
    drafts = ",".join(str(t) for t in draft_tokens.reshape(-1).tolist())
    _round_log_note(f"tk at={emitted} bs={bs} acc={accepted} "
                    f"drafts={drafts} out={cells}")
# The auto threshold before the first gated round has been timed, and the
# weight of each new round in the cost averages.
_GATE_PRIOR = 2.0
_GATE_EMA = 0.2


def set_stoch_accept(enabled: bool, *, explicit: bool = True) -> None:
    """Process-wide switch for stochastic MTP acceptance (--stochastic-mtp /
    --no-stochastic-mtp / server config `stochastic_mtp`). Overrides the
    env preset. ``explicit`` marks a switch the user asked for."""
    global _STOCH_ACCEPT, _STOCH_EXPLICIT
    _STOCH_ACCEPT = bool(enabled)
    _STOCH_EXPLICIT = bool(enabled) and bool(explicit)


def stoch_accept_enabled() -> bool:
    return _STOCH_ACCEPT


def stoch_accept_explicit() -> bool:
    """Whether stochastic acceptance is on because the user asked for it."""
    return _STOCH_EXPLICIT


def set_typical_accept(eps: float | None) -> None:
    """Process-wide typical speculative acceptance threshold (--typical-accept /
    server.typical_accept). ``None`` clears the override so GMLX_SPEC_TYPICAL_ACCEPT
    decides; ``0.0`` disables typical acceptance; values in ``(0, 1]`` enable it."""
    global _TYPICAL_ACCEPT
    if eps is None:
        _TYPICAL_ACCEPT = None
        return
    if isinstance(eps, bool):
        raise ValueError(f"typical_accept: expected a float in [0, 1], got {eps!r}")
    v = float(eps)
    if not (math.isfinite(v) and 0.0 <= v <= 1.0):
        raise ValueError(f"typical_accept: expected a float in [0, 1], got {eps!r}")
    _TYPICAL_ACCEPT = 0.0 if v == 0.0 else v


def typical_accept_threshold(drafter=None) -> float:
    """Effective typical acceptance threshold in [0.0, 1.0].

    Precedence: per-model ``drafter.typical_accept`` (from ``models.<id>.typical_accept``
    when not None) > process override (``set_typical_accept`` from ``--typical-accept``
    or ``server.typical_accept``) > ``GMLX_SPEC_TYPICAL_ACCEPT`` env var > 0.0 (off).
    """
    if drafter is not None:
        per_model = getattr(drafter, "typical_accept", None)
        if per_model is not None and not isinstance(per_model, bool):
            v = float(per_model)
            return v if math.isfinite(v) and 0.0 < v <= 1.0 else 0.0
    if _TYPICAL_ACCEPT is not None:
        return _TYPICAL_ACCEPT
    return _typical_accept_eps()


def _drafter_typical_kw(drafter) -> dict:
    """Pass typical_eps only when the drafter carries a per-model override;
    without one, _stoch_walk_graph reads typical_accept_threshold() directly."""
    return (
        {"typical_eps": typical_accept_threshold(drafter)}
        if getattr(drafter, "typical_accept", None) is not None
        else {}
    )


def use_owned_engine(drafter, temp: float) -> bool:
    """Whether a stock MTP entry point must route to the owned engine: the
    drafter's contract demands it, or stochastic acceptance is on for a
    sampled run (the stochastic walk lives only in the owned rounds)."""
    return bool(getattr(drafter, "requires_owned_engine", False)
                or (temp > 0.0 and _STOCH_ACCEPT))


_walk_stats = {"rows": [], "reject": 0, "rescue": 0, "rounds": 0,
               "misaligned": 0}
_pq_stats = {"count": [], "match": [], "ceil": [], "cf": [],
             "rounds": 0, "skipped": 0, "misaligned": 0}


def _pq_parse(spec: str, *, single: bool = False):
    settings = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        temp = float(fields[0])
        top_k = int(fields[1]) if len(fields) > 1 else 0
        top_p = float(fields[2]) if len(fields) > 2 else 1.0
        min_p = float(fields[3]) if len(fields) > 3 else 0.0
        if temp <= 0.0:
            raise ValueError(f"pq-log setting needs temp > 0: {part!r}")
        if not 0.0 <= min_p < 1.0:
            raise ValueError(f"pq-log setting needs 0 <= min_p < 1: {part!r}")
        settings.append((temp, top_k, top_p, min_p))
    if not settings:
        raise ValueError(f"empty pq-log setting spec: {spec!r}")
    return settings[0] if single else settings


def _pq_parse_env(name: str, default: str, *, single: bool = False):
    """Parse a pq-spec env var, degrading to the default on a malformed value
    (the envflags contract: a bad env string must not crash an import)."""
    try:
        return _pq_parse(os.environ.get(name, default), single=single)
    except ValueError as e:
        _log.warning("%s: %s; using default %r", name, e, default)
        return _pq_parse(default, single=single)


_PQ_TARGET = _pq_parse_env("GMLX_MTP_PQ_TARGET", "1.0:0:1.0", single=True)
_PQ_SWEEP = _pq_parse_env(
    "GMLX_MTP_PQ_SWEEP", "0.6:20:0.95,0.8:20:0.95,1.0:20:0.95,1.0:0:1.0")
# Proposal sharpness for stochastic acceptance. 0.6:20:0.95 measured best
# or tied across coding, chat, and creative workloads.
_STOCH_DRAFT_DEFAULT = _pq_parse("0.6:20:0.95", single=True)
_STOCH_DRAFT_CACHE: dict[str, tuple[float, int, float, float]] = {}


def _parse_stoch_draft_raw(raw: str) -> tuple[float, int, float, float]:
    """Memoize GMLX_MTP_DRAFT_SHARP parsing keyed by raw string so a bad
    value warns once rather than on every round or drafted token."""
    cached = _STOCH_DRAFT_CACHE.get(raw)
    if cached is not None:
        return cached
    try:
        parsed = _pq_parse(raw, single=True)
    except ValueError as e:
        _log.warning("GMLX_MTP_DRAFT_SHARP: %s; using default %r", e, "0.6:20:0.95")
        parsed = _STOCH_DRAFT_DEFAULT
    _STOCH_DRAFT_CACHE[raw] = parsed
    return parsed


_STOCH_DRAFT = (
    _parse_stoch_draft_raw(_init_raw)
    if (_init_raw := os.environ.get("GMLX_MTP_DRAFT_SHARP", "").strip())
    else _STOCH_DRAFT_DEFAULT
)


def _stoch_draft_cfg(target_sampler=None) -> tuple[float, int, float, float]:
    """Proposal sharpness (temp, top_k, top_p, min_p) for stochastic acceptance.

    When GMLX_MTP_DRAFT_SHARP is explicitly set, honors it unchanged. Otherwise
    scales draft temperature with the target sampler's temperature so high-T
    sampling (T >= 0.8) avoids over-sharpening while low-T sampling stays
    focused, benefiting MTP, DFlash2, DFly2, and DSpark uniformly.
    """
    raw = (env_value("GMLX_MTP_DRAFT_SHARP") or "").strip()
    if raw:
        return _parse_stoch_draft_raw(raw)
    if target_sampler is None:
        return _STOCH_DRAFT
    t_tgt = getattr(target_sampler, "temperature", None)
    t_k = getattr(target_sampler, "top_k", 0)
    params = getattr(target_sampler, "gmlx_sampling_params", None)
    if t_tgt is None and isinstance(params, dict):
        t_tgt = params.get("temp")
        t_k = params.get("top_k", 0)
    if (
        isinstance(t_tgt, (int, float))
        and not isinstance(t_tgt, bool)
        and math.isfinite(t_tgt)
        and t_tgt > 0.0
    ):
        tf = float(t_tgt)
        d_temp = max(0.1, min(tf, max(0.85 * tf, 0.35)))
        valid_tk = isinstance(t_k, int) and not isinstance(t_k, bool) and t_k > 0
        if tf >= 0.8:
            d_k = min(int(t_k), _SHARP_CAND_MAX_K) if valid_tk else _SHARP_CAND_MAX_K
        else:
            d_k = min(int(t_k), _STOCH_DRAFT[1]) if valid_tk else _STOCH_DRAFT[1]
        return (d_temp, d_k, _STOCH_DRAFT[2], _STOCH_DRAFT[3])
    return _STOCH_DRAFT


def _pq_probs(logits: mx.array, temp: float, top_k: int, top_p: float,
              min_p: float = 0.0) -> mx.array:
    """The effective sampling distribution of mlx_lm make_sampler(temp, top_p,
    min_p, top_k), rows [n, V]: top-p, min-p, then top-k masks on untempered
    logprobs (make_sampler's chain order), temperature at the categorical."""
    x = logits.astype(mx.float32)
    lp = x - mx.logsumexp(x, axis=-1, keepdims=True)
    v = lp.shape[-1]
    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(lp, axis=-1)
        sorted_probs = mx.take_along_axis(mx.exp(lp), sorted_idx, axis=-1)
        cum = mx.cumsum(sorted_probs, axis=-1)
        inverse_idx = mx.put_along_axis(
            mx.zeros_like(sorted_idx), sorted_idx,
            mx.arange(v, dtype=sorted_idx.dtype), axis=-1)
        cum = mx.take_along_axis(cum, inverse_idx, axis=-1)
        lp = mx.where(cum > 1 - top_p, lp, -float("inf"))
    if min_p > 0.0:
        # apply_min_p with min_tokens_to_keep=1: the max survives its own
        # threshold, so no explicit keep-floor is needed.
        scaled = mx.max(lp, axis=-1, keepdims=True) + math.log(min_p)
        lp = mx.where(lp < scaled, -float("inf"), lp)
    if 0 < top_k < v:
        mask_idx = mx.argpartition(-lp, kth=top_k - 1, axis=-1)[..., top_k:]
        lp = mx.put_along_axis(
            lp, mask_idx, mx.array(-float("inf"), lp.dtype), axis=-1)
    return mx.softmax(lp / temp, axis=-1)


def _pq_graph(target_logits: mx.array, q_rows: list[mx.array]) -> mx.array:
    """[1 + len(sweep), n_draft] stats: row 0 = max target prob (exact-match
    ceiling), rows 1.. = sum(min(p, q_sharp)) per sweep setting."""
    q = mx.stack([r.astype(mx.float32) for r in q_rows])
    p = _pq_probs(target_logits, *_PQ_TARGET)
    rows = [p.max(axis=-1)]
    for setting in _PQ_SWEEP:
        rows.append(mx.minimum(p, _pq_probs(q, *setting)).sum(axis=-1))
    return mx.stack(rows)


def _pq_accumulate(stats_rows: list[list[float]], tgt: list[int],
                   drf: list[int], n_draft: int) -> None:
    st = _pq_stats
    st["rounds"] += 1
    while len(st["count"]) < n_draft:
        st["count"].append(0)
        st["match"].append(0.0)
        st["ceil"].append(0.0)
        st["cf"].append([0.0] * len(_PQ_SWEEP))
    for j in range(n_draft):
        st["count"][j] += 1
        st["match"][j] += 1.0 if tgt[j] == drf[j] else 0.0
        st["ceil"][j] += stats_rows[0][j]
        for s in range(len(_PQ_SWEEP)):
            st["cf"][j][s] += stats_rows[1 + s][j]


def _pq_expected_tokens(rates: list[float]) -> float:
    expected, run = 1.0, 1.0
    for a in rates:
        run *= a
        expected += run
    return expected


def _pq_report():
    st = _pq_stats
    if not _PQ_LOG:
        return
    if not st["count"]:
        if st["rounds"] or st["skipped"] or st["misaligned"]:
            print(f"[pq-log] no data (rounds={st['rounds']} "
                  f"skipped={st['skipped']} misaligned={st['misaligned']})",
                  file=sys.stderr)
            st["rounds"], st["skipped"], st["misaligned"] = 0, 0, 0
        return
    def _name(s):
        return f"{s[0]}:{s[1]}:{s[2]}" + (f":{s[3]}" if s[3] else "")

    names = [_name(s) for s in _PQ_SWEEP]
    lines = [f"[pq-log] rounds={st['rounds']} skipped={st['skipped']} "
             f"misaligned={st['misaligned']} target={_name(_PQ_TARGET)}",
             "  pos      n  match   ceil  " + "  ".join(f"{n:>14s}" for n in names)]
    match_rates, ceil_rates = [], []
    cf_rates = [[] for _ in _PQ_SWEEP]
    for j, n in enumerate(st["count"]):
        match_rates.append(st["match"][j] / n)
        ceil_rates.append(st["ceil"][j] / n)
        row = f"  {j:>3d} {n:>6d}  {match_rates[j]:.3f}  {ceil_rates[j]:.3f}  "
        cells = []
        for s in range(len(_PQ_SWEEP)):
            cf_rates[s].append(st["cf"][j][s] / n)
            cells.append(f"{cf_rates[s][j]:>14.3f}")
        lines.append(row + "  ".join(cells))
    e_match = _pq_expected_tokens(match_rates)
    parts = [f"match={e_match:.2f}", f"ceil={_pq_expected_tokens(ceil_rates):.2f}"]
    for s, name in enumerate(names):
        e = _pq_expected_tokens(cf_rates[s])
        parts.append(f"{name}={e:.2f}({(e / e_match - 1) * 100:+.1f}%)")
    lines.append("  E[tok/round]: " + "  ".join(parts))
    print("\n".join(lines), file=sys.stderr)
    st["count"], st["match"], st["ceil"], st["cf"] = [], [], [], []
    st["rounds"], st["skipped"], st["misaligned"] = 0, 0, 0


if _PQ_LOG:
    # The CLI can exit without ever closing the decode generator, so the
    # walk-report finally is not a reliable flush; the report is
    # reset-on-print, so a double fire prints nothing new.
    import atexit

    atexit.register(_pq_report)


def _walk_report():
    ws = _walk_stats
    if _WALK_PROFILE and ws["rows"]:
        med = [sorted(c)[len(c) // 2] for c in zip(*ws["rows"])]
        split = f"head={med[3]:.3f} rest={med[1] - med[3]:.3f} " if med[3] else ""
        print(
            f"[walk-profile] rounds={len(ws['rows'])} median ms: "
            f"build={med[0]:.3f} eval={med[1]:.3f} {split}host={med[2]:.3f}",
            file=sys.stderr,
        )
    if _TOP2_LOG and ws["rounds"]:
        r = ws["rescue"] / ws["reject"] if ws["reject"] else float("nan")
        skew = f" MISALIGNED={ws['misaligned']}" if ws["misaligned"] else ""
        print(
            f"[top2-log] rounds={ws['rounds']} rejects={ws['reject']} "
            f"top2-rescues={ws['rescue']} r={r:.3f}{skew}",
            file=sys.stderr,
        )
    ws["rows"], ws["reject"], ws["rescue"], ws["rounds"] = [], 0, 0, 0
    ws["misaligned"] = 0
    _pq_report()


# stochastic (p/q) acceptance

def annotate_sampling_params(sampler, *, temp, top_p, top_k, min_p) -> None:
    """Expose a make_sampler closure's params so the stochastic walk can
    reconstruct its effective distribution. No-op for greedy (None)."""
    if sampler is not None:
        sampler.gmlx_sampling_params = {
            "temp": float(temp), "top_p": float(top_p),
            "top_k": int(top_k), "min_p": float(min_p)}


def _stoch_supported_sampler(sampler) -> bool:
    if sampler is None:
        return False
    if hasattr(sampler, "_filtered") and hasattr(sampler, "temperature"):
        return True
    return getattr(sampler, "gmlx_sampling_params", None) is not None


def _stoch_target_probs(sampler, logits: mx.array) -> mx.array:
    """The sampler's effective distribution over raw logits rows [n, V].

    A serve _FastPositionedSampler reconstructs p through its own _filtered
    pipeline (llama.cpp filter order, min_p included), so p is exact by
    construction; a make_sampler closure is replicated from its
    gmlx_sampling_params annotation (mlx_lm filter order, min_p == 0)."""
    if hasattr(sampler, "_filtered") and hasattr(sampler, "temperature"):
        lp = logits.astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        if not getattr(sampler, "_has_filter", True):
            return mx.softmax(lp * (1.0 / sampler.temperature), axis=-1)
        masked, part, order = sampler._filtered(lp)
        # masked is in rank space (sorted desc by prob); part is already sorted
        # when the fused Metal kernel runs (order is None), else order maps
        # rank -> candidate slot. Accumulate via scatter-add so trailing
        # padding id 0 slots on < K finite logits never overwrite token 0.
        ids = part if order is None else mx.take_along_axis(part, order, axis=-1)
        row_idx = mx.arange(lp.shape[0])[:, None]
        return mx.zeros_like(lp).at[row_idx, ids].add(
            mx.softmax(masked, axis=-1))
    params = sampler.gmlx_sampling_params
    return _pq_probs(logits, params["temp"], params["top_k"], params["top_p"],
                     min_p=params.get("min_p", 0.0))


# Widest top_k the candidate draw takes; wider proposals use _pq_probs.
_SHARP_CAND_MAX_K = 64


def _pq_cand(rows: mx.array, temp: float, top_k: int, top_p: float,
             min_p: float = 0.0) -> tuple[mx.array, mx.array]:
    """Candidate-space _pq_probs(rows, ...) over the top_k ids of each row.

    Returns ``(ids [n, k], probs [n, k])`` in descending logprob order,
    matching _pq_probs exactly whenever 0 < top_k <= _SHARP_CAND_MAX_K."""
    ids = topk.topk_ids(rows, top_k)                          # [n, k]
    cand = mx.take_along_axis(rows, ids, axis=-1).astype(mx.float32)
    if 0.0 < top_p < 1.0:
        x = rows.astype(mx.float32)
        lse = mx.logsumexp(x, axis=-1, keepdims=True)
        lp = cand - lse
    else:
        lp = cand
    order = mx.argsort(-lp, axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)
    lp = mx.take_along_axis(lp, order, axis=-1)               # descending
    keep = mx.ones(lp.shape, dtype=mx.bool_)
    if 0.0 < top_p < 1.0:
        pr = mx.exp(lp)
        keep = (mx.cumsum(pr, axis=-1) - pr) < top_p
    if min_p > 0.0:
        keep = keep & (lp >= lp[:, :1] + math.log(min_p))
    # Guard against numerical underflow dropping rank 0 (same as _pq_probs).
    keep = keep | (mx.arange(lp.shape[-1])[None, :] == 0)
    pc = mx.softmax(mx.where(keep, lp, -float("inf")) / temp, axis=-1)
    return ids, pc


def _sharp_draw_cand(rows: mx.array, temp: float, top_k: int, top_p: float,
                     min_p: float = 0.0):
    """Draw one token per row of ``rows`` [n, W] without scattering q.

    Returns ``(idx [n], q_probs [n, S], q_ids [n, S] or None)``. When
    q_ids is not None, q is sparse on those ids (caller wraps in SparseQRow)
    instead of allocating a dense [n, W] buffer."""
    w = int(rows.shape[-1])
    if not 0 < top_k <= _SHARP_CAND_MAX_K or w < topk.HIER_MIN_V:
        q = _pq_probs(rows, temp, top_k, top_p, min_p)
        return mx.random.categorical(mx.log(q), axis=-1), q, None
    ids, qc = _pq_cand(rows, temp, top_k, top_p, min_p)
    at = mx.random.categorical(mx.log(qc), axis=-1)
    idx = mx.take_along_axis(ids, at[:, None], axis=-1)[:, 0]
    return idx, qc, ids


def _sharp_draw(rows: mx.array, temp: float, top_k: int, top_p: float,
                min_p: float = 0.0):
    """Draw one token per row of ``rows`` [n, W] from _pq_probs(rows, ...).
    Returns (column index [n], q [n, W]): q is the array the draw used."""
    idx, qc, ids = _sharp_draw_cand(rows, temp, top_k, top_p, min_p)
    if ids is None:
        return idx, qc
    q = mx.put_along_axis(
        mx.zeros(rows.shape, dtype=mx.float32), ids, qc, axis=-1)
    return idx, q


def _stoch_draft_sampler(stash: list, target_sampler=None):
    """Sharpened-proposal draft sampler: sample from q = sharpened head
    logits and stash the q row, aligned [seed, rollouts...] like the pq/top2
    stashes."""
    cfg = _stoch_draft_cfg(target_sampler)

    def sampler(logits):
        row = logits.reshape(-1, logits.shape[-1])[-1:]
        tok, q = _sharp_draw(row, *cfg)
        stash.append(q[0])
        return tok.reshape(logits.shape[:-1])
    return sampler


def _accepted_prefix(flags: list, n: int) -> int:
    """Length of the leading all-true run, host-side on purpose. The
    on-device ``cumprod().sum()`` scalar this replaces was observed reaching
    ``.item()`` unmaterialized on the CPU stream (garbage count, then a wild
    index into the walk rows: the py3.14 CI segfault); the walks pull the
    per-position rows in the same sync anyway, so the count is free here."""
    i = 0
    while i < n and flags[i]:
        i += 1
    return i


def _verify_logits(lm, verify) -> mx.array:
    logits = getattr(verify, "logits", None)
    return (logits if logits is not None
            else lm.speculative_logits_from_hidden(verify.hidden))


def _take_cut(draft_kwargs: dict):
    """The first draft a row cut dropped this round and its proposal row
    (DraftStash.cut), taken from the stash, or None."""
    stash = draft_kwargs.get("stash")
    cut = getattr(stash, "cut", None)
    if cut is not None:
        stash.cut = None
    return cut


def _stochastic_walk(lm, verify, draft_tokens: mx.array, sampler, budget: int,
                     q_rows: list[mx.array] | None, process=None, cut=None,
                     ahead=None, typical_eps: float | None = None):
    """Leviathan rejection walk with a single host sync.

    Accept draft j with prob min(1, p_j(d_j) / q_j(d_j)); the first rejection
    emits a residual max(p - q, 0) sample, full acceptance emits a bonus
    sample from p. Same (accepted, new_tokens) contract as _coupled_walk.
    q_rows None proposes each draft with probability 1 (a copied token).
    process (the request's logits processors, one row per position) shapes
    p, so a draft the processors rule out has p = 0 and is rejected.
    ``cut`` is ``(token, q row)`` of the first draft a row cut dropped: on
    full acceptance that draft is tested against the last target row in
    place of the plain draw, and the round emits it or the residual draw.
    ``ahead`` is called before the sync with the token the round emits at
    each row if the walk ends there (accept ahead)."""
    emit = ()
    with mx.stream(generation_stream):
        logits = _verify_logits(lm, verify)
        if logits.ndim == 3:
            logits = logits[0]
        if process is not None:
            logits = process(logits.astype(mx.float32))
        draft_row = draft_tokens.reshape(-1)
        graph = _stoch_walk_graph(
            sampler, logits, draft_row, q_rows, cut, typical_eps=typical_eps)
        if ahead is not None:
            acc, res, bonus = graph
            emit = (mx.concatenate([
                mx.where(acc, draft_row.astype(mx.int32),
                         res.astype(mx.int32)),
                bonus.astype(mx.int32).reshape(-1)]),)
    if emit:
        # The walk's arrays go out first, then what the drafter builds on
        # the tokens: the sync waits for the walk alone.
        mx.async_eval(*graph, draft_row, *emit)
        ahead(emit[0])
    mx.eval(*graph, draft_row, *emit)                             # the one sync
    return _stoch_walk_finish(graph, draft_row.tolist(), budget)


_TYPICAL_ACCEPT_WARNED: set[str] = set()


def _parse_typical_accept_env(
    *, mark_warned: bool = False
) -> tuple[float, str | None]:
    """Parse GMLX_SPEC_TYPICAL_ACCEPT into ``(threshold, warning_or_None)``.

    When ``mark_warned`` is true and the value is invalid, marks that raw
    string as already warned so ``_typical_accept_eps`` does not emit a
    duplicate log warning."""
    raw = os.environ.get("GMLX_SPEC_TYPICAL_ACCEPT", "").strip()
    if not raw:
        return 0.0, None
    try:
        v = float(raw)
    except ValueError:
        if mark_warned:
            _TYPICAL_ACCEPT_WARNED.add(raw)
        return (
            0.0,
            f"GMLX_SPEC_TYPICAL_ACCEPT={raw!r} is not a float in [0, 1]; "
            "using 0 (off)",
        )
    if not (math.isfinite(v) and 0.0 <= v <= 1.0):
        if mark_warned:
            _TYPICAL_ACCEPT_WARNED.add(raw)
        return (
            0.0,
            f"GMLX_SPEC_TYPICAL_ACCEPT={raw!r} is outside [0, 1]; "
            "using 0 (off)",
        )
    return (0.0 if v == 0.0 else v), None


def _typical_accept_eps() -> float:
    """Opt-in relaxed typical speculative acceptance threshold from
    GMLX_SPEC_TYPICAL_ACCEPT. Default 0.0 (off, strictly lossless)."""
    val, warn = _parse_typical_accept_env()
    if warn is not None:
        raw = os.environ.get("GMLX_SPEC_TYPICAL_ACCEPT", "").strip()
        if raw not in _TYPICAL_ACCEPT_WARNED:
            _TYPICAL_ACCEPT_WARNED.add(raw)
            _log.warning("%s", warn)
    return val


def _typical_accept_mask(
    p_rows: mx.array, p_at: mx.array, eps: float
) -> mx.array:
    """Medusa typical acceptance criterion on target probabilities ``p_rows``
    [n, V] and draft token probabilities ``p_at`` [n]:
    accept when p(d) > 0 and p(d) >= min(eps, sqrt(eps) * exp(-H(p)))."""
    pf = mx.maximum(p_rows.astype(mx.float32), 0.0)
    log_p = mx.where(pf > 0.0, mx.log(mx.maximum(pf, 1e-30)), 0.0)
    entropy = -mx.sum(pf * log_p, axis=-1)
    delta = float(eps) ** 0.5
    tau = mx.minimum(
        mx.array(float(eps), dtype=mx.float32), delta * mx.exp(-entropy)
    )
    p_at_f = p_at.astype(mx.float32)
    return (p_at_f > 0.0) & (p_at_f >= tau)


def _stoch_walk_graph(sampler, logits: mx.array, draft_row: mx.array,
                      q_rows: list[mx.array] | None, cut=None,
                      typical_eps: float | None = None):
    """One row's rejection walk as a deferred graph: ``logits`` [n_draft+1, V]
    (processors applied), ``draft_row`` [n_draft]. Returns (accept flags,
    residual draws, bonus draw) for _stoch_walk_finish."""
    n_draft = int(draft_row.shape[0])
    if (hasattr(sampler, "_filtered") and hasattr(sampler, "temperature")
            and getattr(sampler, "_has_filter", True)):
        return _stoch_walk_graph_cand(sampler, logits, draft_row, q_rows,
                                      cut, typical_eps=typical_eps)
    params = getattr(sampler, "gmlx_sampling_params", None)
    if (params is not None and 0 < int(params.get("top_k", 0)) <= _SHARP_CAND_MAX_K
            and int(logits.shape[-1]) >= topk.HIER_MIN_V):
        return _stoch_walk_graph_cand(sampler, logits, draft_row, q_rows,
                                      cut, typical_eps=typical_eps)
    p = _stoch_target_probs(sampler, logits)                  # [n_draft+1, V]
    p_n = p[:n_draft]
    if q_rows is None:
        # Point mass on each draft: accept with p(d), and the residual
        # (p - q)+ is p with d removed.
        q = (mx.arange(p.shape[-1])[None, :]
             == draft_row[:, None]).astype(p.dtype)
    else:
        q = mx.stack([r.to_dense(p.dtype) if hasattr(r, "to_dense") else r
                      for r in q_rows])                       # [n_draft, V]
    p_at = mx.take_along_axis(p_n, draft_row[:, None], axis=-1)[:, 0]
    q_at = mx.take_along_axis(q, draft_row[:, None], axis=-1)[:, 0]
    u = mx.random.uniform(shape=(n_draft,))
    acc = u * q_at < p_at
    typ_eps = (typical_accept_threshold() if typical_eps is None
               else float(typical_eps))
    if typ_eps > 0.0:
        acc = acc | _typical_accept_mask(p_n, p_at, typ_eps)
    res = mx.maximum(p_n - q, 0.0)
    z = res.sum(axis=-1, keepdims=True)
    res = mx.where(z > 0, res / z, p_n)
    res_tokens = mx.random.categorical(mx.log(res), axis=-1)  # [n_draft]
    if cut is not None and q_rows is not None:
        # The dropped draft against the row the plain draw would read.
        qc_raw = cut[1].to_dense(p.dtype) if hasattr(cut[1], "to_dense") else cut[1].astype(p.dtype)
        tok, q_cut = mx.array([int(cut[0])]), qc_raw[None]
        p_l = p[n_draft:]
        ok = (mx.random.uniform(shape=(1,))
              * mx.take_along_axis(q_cut, tok[:, None], axis=-1)[:, 0]
              < mx.take_along_axis(p_l, tok[:, None], axis=-1)[:, 0])
        r = mx.maximum(p_l - q_cut, 0.0)
        z = r.sum(axis=-1, keepdims=True)
        r = mx.where(z > 0, r / z, p_l)
        r_tok = mx.random.categorical(mx.log(r), axis=-1)
        return acc, res_tokens, mx.where(ok, tok.astype(r_tok.dtype), r_tok)
    bonus = mx.random.categorical(mx.log(p[n_draft:]), axis=-1)  # [1]
    return acc, res_tokens, bonus


def _stoch_walk_graph_cand(sampler, logits: mx.array, draft_row: mx.array,
                           q_rows: list[mx.array] | None, cut=None,
                           typical_eps: float | None = None):
    """_stoch_walk_graph in candidate space, for filtering serve samplers and
    annotated make_sampler closures (0 < top_k <= _SHARP_CAND_MAX_K).

    p is zero outside the sampler's k survivors per row, so p(d), the
    residual max(p - q, 0) and the bonus draw all live on those k ids: the
    walk reads q at them and samples over k, with no full-vocab pass after
    the top-k selection. Same law as the dense walk."""
    n_draft = int(draft_row.shape[0])
    if hasattr(sampler, "_filtered") and hasattr(sampler, "temperature"):
        masked, part, order = sampler._filtered(logits)
        ids = part if order is None else mx.take_along_axis(part, order, axis=-1)  # [n_draft+1, k]
        pc = mx.softmax(masked, axis=-1)                          # p on the ids
    else:
        params = sampler.gmlx_sampling_params
        ids, pc = _pq_cand(logits, params["temp"], int(params["top_k"]),
                           params["top_p"], min_p=params.get("min_p", 0.0))
    ids_n, p_n = ids[:n_draft], pc[:n_draft]
    hit = ids_n == draft_row[:, None]
    p_at = mx.where(hit, p_n, 0.0).sum(axis=-1)
    if q_rows is None:
        q_c = hit.astype(p_n.dtype)
        q_at = mx.ones_like(p_at)
    elif q_rows and hasattr(q_rows[0], "probs") and hasattr(q_rows[0], "ids"):
        qp = mx.stack([r.probs for r in q_rows]).astype(p_n.dtype)  # [n_draft, S]
        qi = mx.stack([r.ids for r in q_rows])                      # [n_draft, S]
        q_c = mx.where(ids_n[:, :, None] == qi[:, None, :],
                       qp[:, None, :], 0.0).sum(axis=-1)
        q_at = mx.where(draft_row[:, None] == qi, qp, 0.0).sum(axis=-1)
    else:
        q = mx.stack(q_rows)                                  # [n_draft, V]
        q_c = mx.take_along_axis(q, ids_n, axis=-1).astype(p_n.dtype)
        q_at = mx.take_along_axis(q, draft_row[:, None], axis=-1)[:, 0]
    u = mx.random.uniform(shape=(n_draft,))
    acc = u * q_at < p_at
    typ_eps = (typical_accept_threshold() if typical_eps is None
               else float(typical_eps))
    if typ_eps > 0.0:
        acc = acc | _typical_accept_mask(p_n, p_at, typ_eps)
    res = mx.maximum(p_n - q_c, 0.0)
    z = res.sum(axis=-1, keepdims=True)
    res = mx.where(z > 0, res / z, p_n)
    res_at = mx.random.categorical(mx.log(res), axis=-1)      # [n_draft]
    res_tokens = mx.take_along_axis(ids_n, res_at[:, None], axis=-1)[:, 0]
    if cut is not None and q_rows is not None:
        # The dropped draft against the row the plain draw would read.
        tok = mx.array([int(cut[0])])
        ids_l, p_l = ids[n_draft:], pc[n_draft:]
        p_tok = mx.where(ids_l == tok[:, None], p_l, 0.0).sum(axis=-1)
        if hasattr(cut[1], "probs") and hasattr(cut[1], "ids"):
            qp_c = cut[1].probs.astype(p_l.dtype)[None]             # [1, S]
            qi_c = cut[1].ids[None]                                 # [1, S]
            q_tok = mx.where(tok[:, None] == qi_c, qp_c, 0.0).sum(axis=-1)
            q_l = mx.where(ids_l[:, :, None] == qi_c[:, None, :],
                           qp_c[:, None, :], 0.0).sum(axis=-1)
        else:
            q_cut = cut[1][None]
            q_tok = mx.take_along_axis(q_cut, tok[:, None], axis=-1)[:, 0]
            q_l = mx.take_along_axis(q_cut, ids_l, axis=-1).astype(p_l.dtype)
        ok = mx.random.uniform(shape=(1,)) * q_tok < p_tok
        r = mx.maximum(p_l - q_l, 0.0)
        z = r.sum(axis=-1, keepdims=True)
        r = mx.where(z > 0, r / z, p_l)
        r_at = mx.random.categorical(mx.log(r), axis=-1)
        r_tok = mx.take_along_axis(ids_l, r_at[:, None], axis=-1)[:, 0]
        return acc, res_tokens, mx.where(ok, tok.astype(r_tok.dtype), r_tok)
    bonus_at = mx.random.categorical(mx.log(pc[n_draft:]), axis=-1)
    bonus = mx.take_along_axis(ids[n_draft:], bonus_at[:, None], axis=-1)[:, 0]
    return acc, res_tokens, bonus


def _stoch_walk_finish(graph, drf: list[int], budget: int):
    """Host half of the rejection walk over an evaluated _stoch_walk_graph."""
    acc, res_tokens, bonus = graph
    n_draft = len(drf)
    acc_i = _accepted_prefix(acc.tolist(), n_draft)
    if acc_i == n_draft:
        new = drf + bonus.tolist()
    else:
        new = drf[:acc_i] + [int(res_tokens.tolist()[acc_i])]
    return acc_i, new[:budget]


# The master switch (GMLX_SPEC_APC=0) folds in so every sidecar site in
# this module honors it directly, not only via spec_engine's gated arming.
_SIDECAR_DISABLED = (
    not env_bool("GMLX_SPEC_APC", True)
    or not env_bool("GMLX_SPEC_APC_SIDECAR", True)
)


def _seeded_target_draw(sampler, logprobs, base_pos):
    """Target draws for a seeded lone row: per-position keys from the
    request's own seed, through the sampler's keyed path. Falls back to
    the process stream (stock behavior) whenever the row is not seeded
    or the sampler has no keyed path."""
    rows = getattr(sampler, "_kq_rows", None)
    seeds = getattr(sampler, "_kq_row_seeds", None)
    target = getattr(sampler, "sample_target", None)
    if (base_pos is None or not seeds or not rows or target is None
            or len(set(rows)) != 1 or seeds.get(rows[0]) is None):
        return sampler(logprobs)
    n = int(logprobs.shape[0])
    saved = sampler._kq_rows
    sampler._kq_rows = [rows[0]] * n
    try:
        return target(logprobs, row_ids=[0] * n,
                      positions=[base_pos + 1 + j for j in range(n)])
    finally:
        sampler._kq_rows = saved


# Salt of a round key, so no round key is a key of the row's target draws
# (_seeded_target_draw hashes the bare seed).
_ROUND_KEY_SALT = 0x5EC0DE5


class _RoundKeys:
    """The draws of a seeded lone row's stochastic rounds. From one delivery
    to the next, every draw the drafter and the walk make comes from the
    process key ``take`` set from the row's seed and position; ``give`` puts
    the process key back before the tokens go out, so the stream an unseeded
    request draws from never holds the row's keys."""

    def __init__(self, seed: int):
        from gmlx.spec.engine import position_seed

        self._key = functools.partial(
            position_seed, int(seed) ^ _ROUND_KEY_SALT, 0)
        self._held: list[mx.array] | None = None
        self._paused: list[mx.array] | None = None

    @classmethod
    def of(cls, sampler) -> "_RoundKeys | None":
        """The row's keys when ``sampler`` draws for one seeded row."""
        rows = getattr(sampler, "_kq_rows", None)
        seeds = getattr(sampler, "_kq_row_seeds", None)
        if not rows or not seeds or len(set(rows)) != 1:
            return None
        seed = seeds.get(rows[0])
        return None if seed is None else cls(seed)

    def take(self, position: int) -> None:
        if self._held is None:
            self._held = _copy_rng_state()
        mx.random.seed(self._key(int(position)))

    def give(self) -> None:
        if self._held is not None:
            _restore_rng_state(self._held)
            self._held = None

    def pause(self) -> None:
        """``give``, keeping the row's stream where its draws left it for
        ``resume``."""
        if self._held is not None:
            self._paused = _copy_rng_state()
            self.give()

    def resume(self) -> None:
        """Hold the process key again and go on with the paused stream."""
        if self._paused is not None:
            self._held = _copy_rng_state()
            _restore_rng_state(self._paused)
            self._paused = None


def _seeded_batch_draw(sampler, logprobs, base_pos, n_pos: int):
    """Target draws for a batch, ``[R * n_pos]`` rows in row order. With a
    seeded row bound, row r's position j draws with its own key at
    ``base_pos[r] + 1 + j``, as _seeded_target_draw does for a lone row, so
    a seeded row's draws do not depend on the rows beside it. Its tokens
    equal the lone row's only under exact-match rounds: a batch's rounds
    are exact match, while a lone row's take the stochastic walk unless
    GMLX_MTP_STOCH_ACCEPT=0. Otherwise the process stream, as before."""
    rows = getattr(sampler, "rows", None)
    target = getattr(sampler, "sample_target", None)
    if (base_pos is None or not callable(target) or not callable(rows)
            or not any(r.seed is not None for r in rows())):
        return sampler(logprobs)
    return target(logprobs, row_ids=[0] * int(logprobs.shape[0]),
                  positions=[int(p) + 1 + j for p in base_pos
                             for j in range(n_pos)])


def _coupled_walk(lm, verify, draft_tokens: mx.array, sampler, budget: int,
                  top2=None, pq=None, base_pos=None, process=None,
                  ahead=None):
    """Rejection walk with a single host sync.

    Sample every verify position into one deferred graph (sequentially, so the
    per-position RNG draws stay coupled to the drafter's), then take the
    accepted-prefix length from the leading run of matches host-side. All
    positions share one lm_head projection. Returns (accepted, new_tokens),
    where new_tokens is the accepted drafts plus the bonus token at the first
    rejection (or the natural next token if every draft is accepted), clamped to
    budget. top2 optionally carries the draft head's per-position second
    choices for the rescue-rate log, pq the head's per-position logits rows for
    the p/q counterfactual log; each must align 1:1 with draft positions
    ([seed, rollouts...]), so a length mismatch is counted, never scored.
    process (the request's logits processors, one row per position) shapes
    every target sample, so the emitted tokens follow plain decode's
    distribution. ``ahead`` is called before the sync with the targets, the
    token the round emits at each row if the walk ends there (accept ahead).
    """
    n_draft = int(draft_tokens.shape[1])
    _tb0 = time.perf_counter() if _WALK_PROFILE else 0.0
    head_out = None
    pq_arr = None
    with mx.stream(generation_stream):
        if verify.target_tokens is not None and process is None:
            target = verify.target_tokens.reshape(-1)                 # [n_pos]
            if pq is not None:
                _pq_stats["skipped"] += 1
        else:
            logits = _verify_logits(lm, verify)
            if logits.ndim == 3:
                logits = logits[0]
            if _WALK_PROFILE == 2:
                head_out = logits
            if pq is not None and n_draft > 0:
                if len(pq) == n_draft:
                    pq_arr = _pq_graph(logits[:n_draft], pq)
                else:
                    _pq_stats["misaligned"] += 1
            if process is not None:
                logits = process(logits.astype(mx.float32))
            if sampler is None:
                target = mx.argmax(logits, axis=-1)                   # [n_pos]
            elif getattr(sampler, "accepts_raw_logits", False):
                target = _seeded_target_draw(
                    sampler, logits, base_pos).reshape(-1)            # [n_pos]
            else:
                logits = logits.astype(mx.float32)  # 16-bit logprob math skews sampled verify
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                target = _seeded_target_draw(
                    sampler, logprobs, base_pos).reshape(-1)          # [n_pos]
        draft_row = draft_tokens.reshape(-1)
    _tb1 = time.perf_counter() if _WALK_PROFILE else 0.0
    head_ms = 0.0
    if head_out is not None:
        mx.eval(head_out)                          # profile=2: stage the head
        head_ms = (time.perf_counter() - _tb1) * 1e3
    extras = list(top2) if top2 else []
    if pq_arr is not None:
        extras.append(pq_arr)
    if ahead is not None:
        # The targets go out first, then what the drafter builds on them:
        # the sync waits for the targets alone.
        mx.async_eval(target, draft_row, *extras)
        ahead(target)
    if extras:
        mx.eval(target, draft_row, *extras)                           # the one sync
    else:
        mx.eval(target, draft_row)                                    # the one sync
    _tb2 = time.perf_counter() if _WALK_PROFILE else 0.0
    tgt = target.tolist()
    drf = draft_row.tolist()
    acc = _accepted_prefix([t == d for t, d in zip(tgt, drf)], n_draft)
    if pq_arr is not None:
        _pq_accumulate(pq_arr.tolist(), tgt, drf, n_draft)
    new = drf[:acc] + [tgt[acc]]
    ws = _walk_stats
    ws["rounds"] += 1
    if top2:
        if len(top2) != n_draft:
            ws["misaligned"] += 1
        elif acc < n_draft:
            ws["reject"] += 1
            if int(top2[acc].item()) == tgt[acc]:
                ws["rescue"] += 1
    if _WALK_PROFILE:
        ws["rows"].append(((_tb1 - _tb0) * 1e3, (_tb2 - _tb1) * 1e3,
                           (time.perf_counter() - _tb2) * 1e3, head_ms))
    return acc, new[:budget]


def _coupled_walk_batch(
    lm,
    verify,
    draft_tokens: mx.array,
    sampler,
    budgets: list[int],
    uniform: bool = False,
    process=None,
    base_pos: list | None = None,
) -> tuple[list[int], list[list[int]]]:
    """Batched rejection walk with a single host sync.

    Per-row leading-match counts are taken host-side after one deferred
    graph evaluated with a single mx.eval. Returns
    (accepted_list, new_tokens_list) where each row's new_tokens is the
    accepted drafts plus the bonus at the first rejection, clamped to that
    row's budget. ``uniform`` clamps every row to the smallest count, with
    the target's own token as each row's bonus (see _uniform_batch_accept).
    process (one round processor or None per row) shapes the target
    samples. ``base_pos`` (each row's emitted count) keys a seeded row's
    draws by position (_seeded_batch_draw).
    """
    B = int(draft_tokens.shape[0])
    n_draft = int(draft_tokens.shape[1])
    n_pos = n_draft + 1
    with mx.stream(generation_stream):
        if verify.target_tokens is not None and process is None:
            target = verify.target_tokens                                # [B, n_pos]
        else:
            logits = _verify_logits(lm, verify)                          # [B, n_pos, V]
            if process is not None:
                logits = _process_rows(logits.astype(mx.float32), process)
            if sampler is None:
                target = mx.argmax(logits, axis=-1)                      # [B, n_pos]
            elif getattr(sampler, "accepts_raw_logits", False):
                flat = logits.reshape(-1, logits.shape[-1])              # [B*n_pos, V]
                target = _seeded_batch_draw(
                    sampler, flat, base_pos, n_pos).reshape(B, n_pos)    # [B, n_pos]
            else:
                logits = logits.astype(mx.float32)  # 16-bit logprob math skews sampled verify
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                flat = logprobs.reshape(-1, logprobs.shape[-1])          # [B*n_pos, V]
                target = _seeded_batch_draw(
                    sampler, flat, base_pos, n_pos).reshape(B, n_pos)    # [B, n_pos]
    mx.eval(target, draft_tokens)                                        # the one sync
    tgt = target.tolist()
    drf = draft_tokens.tolist()
    acc_list: list[int] = []
    new_tokens_list: list[list[int]] = []
    for i in range(B):
        a = _accepted_prefix([t == d for t, d in zip(tgt[i], drf[i])], n_draft)
        acc_list.append(a)
        new = drf[i][:a] + [tgt[i][a]]
        new_tokens_list.append(new[:budgets[i]])
    if uniform and len(set(acc_list)) > 1:
        a = min(acc_list)
        acc_list = [a] * B
        new_tokens_list = [(drf[i][:a] + [tgt[i][a]])[:budgets[i]]
                           for i in range(B)]
    return acc_list, new_tokens_list


def _stoch_walk_batch(
    lm,
    verify,
    draft_tokens: mx.array,
    sampler,
    budgets: list[int],
    q_rows_by_step: list,
    *,
    process=None,
    typical_eps: float | None = None,
) -> tuple[list[int], list[list[int]]]:
    """Batched Leviathan p/q rejection walk with a single host sync.

    ``q_rows_by_step`` has length ``n_draft`` and each entry holds ``B``
    per-row proposal distributions (``SparseQRow`` or dense 1D float32
    arrays). Preserves the exact target sampling distribution on every row.
    """
    B = int(draft_tokens.shape[0])
    n_draft = int(draft_tokens.shape[1])
    if (
        sampler is None
        or not q_rows_by_step
        or len(q_rows_by_step) != n_draft
        or any(len(step_q) != B for step_q in q_rows_by_step)
    ):
        return _coupled_walk_batch(
            lm, verify, draft_tokens, sampler, budgets, process=process
        )
    graphs = []
    with mx.stream(generation_stream):
        logits = _verify_logits(lm, verify).astype(mx.float32)  # [B, n_pos, V]
        if process is not None:
            logits = _process_rows(logits, process)
        for i in range(B):
            row_q = [q_rows_by_step[s][i] for s in range(n_draft)]
            graphs.append(
                _stoch_walk_graph(
                    sampler, logits[i], draft_tokens[i], row_q, None,
                    typical_eps=typical_eps,
                )
            )
    flat_eval = [arr for g in graphs for arr in g]
    mx.eval(*flat_eval, draft_tokens)
    drf = draft_tokens.tolist()
    acc_list: list[int] = []
    new_tokens_list: list[list[int]] = []
    for i in range(B):
        a, toks = _stoch_walk_finish(graphs[i], drf[i], budgets[i])
        acc_list.append(a)
        new_tokens_list.append(toks)
    return acc_list, new_tokens_list


def _mixed_walk(
    lm,
    verify,
    draft_tokens: mx.array,
    sampler,
    budgets: list[int],
    *,
    stoch_row: int | None = None,
    q_rows: list | None = None,
    cut=None,
    process=None,
    typical_eps: float | None = None,
) -> tuple[list[int], list[list[int]]]:
    """A mixed round's walk, with a single host sync.

    Every row takes the exact-match walk of _coupled_walk_batch, which keeps
    a plain row's padding drafts lossless: a pad is accepted only where it
    equals the target's own token. ``stoch_row`` names the one speculating
    row whose drafts were drawn from the q rows in ``q_rows``; that row takes
    the min(1, p/q) walk instead. A stash that does not align with the
    drafts falls back to exact match for the round."""
    n_draft = int(draft_tokens.shape[1])
    if (stoch_row is None or sampler is None or not q_rows
            or len(q_rows) != n_draft):
        return _coupled_walk_batch(lm, verify, draft_tokens, sampler, budgets,
                                   process=process)
    B = int(draft_tokens.shape[0])
    n_pos = n_draft + 1
    others = [i for i in range(B) if i != stoch_row]
    with mx.stream(generation_stream):
        logits = _verify_logits(lm, verify).astype(mx.float32)   # [B, n_pos, V]
        if process is not None:
            logits = _process_rows(logits, process)
        graph = _stoch_walk_graph(sampler, logits[stoch_row],
                                  draft_tokens[stoch_row], q_rows, cut,
                                  typical_eps=typical_eps)
        target = None
        if others:
            rest = logits[mx.array(others, dtype=mx.int32)]
            logprobs = rest - mx.logsumexp(rest, axis=-1, keepdims=True)
            flat = logprobs.reshape(-1, logprobs.shape[-1])
            target = sampler(flat).reshape(len(others), n_pos)
    mx.eval(*graph, draft_tokens, *([target] if target is not None else []))
    drf = draft_tokens.tolist()
    tgt = target.tolist() if target is not None else []
    acc_list = [0] * B
    new_tokens_list: list[list[int]] = [[] for _ in range(B)]
    acc_list[stoch_row], new_tokens_list[stoch_row] = _stoch_walk_finish(
        graph, drf[stoch_row], budgets[stoch_row])
    for k, i in enumerate(others):
        a = _accepted_prefix([t == d for t, d in zip(tgt[k], drf[i])], n_draft)
        acc_list[i] = a
        new_tokens_list[i] = (drf[i][:a] + [tgt[k][a]])[:budgets[i]]
    return acc_list, new_tokens_list


def _process_rows(logits: mx.array, process: list) -> mx.array:
    """Run each row's round processor on its [n_pos, V] slice."""
    return mx.stack([p(logits[i]) if p is not None else logits[i]
                     for i, p in enumerate(process)])


def _uniform_batch_accept(drafter, lm) -> bool:
    """Whether batched rounds clamp every row to the smallest accept count.
    The gemma4 rollback zeroes a shorter row's rejected KV tail instead of
    trimming it, so the zeroed keys stay attended and the row's positions
    run ahead of its tokens. Such a target or drafter sets
    requires_uniform_batch_acceptance, as the owned Gemma 4 language model
    does, and batched rounds clamp the same way mlx-vlm 0.7 does. The
    reported acceptance and the adaptive block depth see the clamped
    counts."""
    return any(getattr(o, "requires_uniform_batch_acceptance", False)
               for o in (drafter, lm))


def _ragged_rollback(lm) -> bool:
    """Whether the target's rollback_speculative_cache takes the per-row
    accept list of a batched round, which the target declares with
    ragged_spec_rollback. A hook without the flag takes one int, so such a
    target speculates on one row at a time (_mtp_width_cap) and runs no
    mixed batch (_mixed_policy)."""
    return (callable(getattr(lm, "rollback_speculative_cache", None))
            and bool(getattr(lm, "ragged_spec_rollback", False)))


def _next_forced_chunk(hook, queue: list, block_total: int):
    """The next chunk of forced close ids to commit as a fully-accepted
    round, or None. Chunks are capped at the drafter's block width so every
    verify/accept shape matches a normal round, and a multi-id close never
    strands a single trailing id. A 1-id total close (no standalone newline
    id and a single-token end marker, or budget 0) still runs as a width-1
    round with an empty draft row."""
    if not queue:
        forced = hook.take_forced()
        if not forced:
            return None
        queue.extend(int(t) for t in forced)
    take = min(block_total, len(queue))
    if len(queue) - take == 1 and take > 1:
        take -= 1
    chunk = queue[:take]
    del queue[:take]
    return chunk


# Values a cache snapshot copies. A cache whose state holds anything else,
# such as a nested storage object a forward could mutate in place, is never
# snapshotted.
_SNAP_SCALARS = (int, float, bool, str, bytes, type(None), mx.Dtype)


def _snap_value(v, memo: dict):
    if isinstance(v, mx.array):
        # A second handle on the same node, without a copy: a slice write
        # (x[i] = y) rebinds the handle it writes through and leaves this
        # one on the value before the write. One handle per original, so
        # fields that alias one array still alias it after a restore.
        out = memo.get(id(v))
        if out is None:
            out = memo[id(v)] = v.astype(v.dtype)
        return out
    if isinstance(v, _SNAP_SCALARS):
        return v
    if type(v) in (list, tuple):
        return type(v)(_snap_value(x, memo) for x in v)
    if type(v) is dict:
        return {k: _snap_value(x, memo) for k, x in v.items()}
    raise TypeError(type(v).__name__)


def _cache_objects(prompt_cache) -> list:
    """Every cache object of a stack, CacheList containers and members."""
    out = []
    for c in prompt_cache or ():
        out.append(c)
        members = getattr(c, "caches", None)
        if isinstance(members, (tuple, list)):
            out.extend(_cache_objects(members))
    return out


def _cache_snapshot(prompt_cache) -> list | None:
    """The state of every cache in the stack, for _cache_restore to put back
    after a forward that was built but never evaluated. None when a cache
    holds state the snapshot cannot copy."""
    snap = []
    memo: dict = {}
    try:
        for c in _cache_objects(prompt_cache):
            snap_cursor = getattr(c, "snapshot_cursor", None)
            if callable(snap_cursor):
                snap.append((c, ("_cursor", snap_cursor())))
                continue
            # A container's member tuple is not forward state; its members
            # are snapshotted on their own.
            snap.append((c, {k: (v if k == "caches" else _snap_value(v, memo))
                             for k, v in vars(c).items()}))
    except TypeError:
        return None
    return snap


def _cache_restore(snap: list) -> None:
    for c, state in snap:
        if isinstance(state, tuple) and len(state) == 2 and state[0] == "_cursor":
            c.restore_cursor(state[1])
            continue
        d = vars(c)
        d.clear()
        d.update(state)


# The GDN layer whose conv input ends the first command buffer a verified
# round commits after the round gate's decision.
_HEAD_GDN = 3


def _leading_gdn_layers(lm) -> int:
    """GDN layers ahead of the first attention layer."""
    n = 0
    for layer in getattr(lm, "layers", ()):
        if not getattr(layer, "is_linear", False):
            break
        n += 1
    return n


def _cut_drafts(draft_tokens: mx.array, n: int) -> mx.array:
    """The first ``n`` drafts of a block, submitted. Left lazy, the slice
    is a pending op of the draft's stream inside the verify's graph, and the
    verify stalls on it."""
    if n >= draft_tokens.shape[1]:
        return draft_tokens
    if _ONE_STREAM:
        with mx.stream(generation_stream):
            out = draft_tokens[:, :n]
    else:
        out = draft_tokens[:, :n]
    mx.async_eval(out)
    return out


def _on_round_stream(fn):
    """``fn`` with its graph built on the round's stream."""
    def run(*args, **kwargs):
        with mx.stream(generation_stream):
            return fn(*args, **kwargs)
    return run


def _commit_verify_head(verify, index: int) -> None:
    """Commit the verify up to the conv input of GDN layer ``index``, so the
    GPU starts on it while the host encodes the rest."""
    states = verify.gdn_states
    if states and index >= 0:
        mx.async_eval(states[min(index, len(states) - 1)][9])


class _GateCost:
    """Average wall time of a verified round and of a gated one. A round
    that emits fewer tokens than their ratio yields fewer tokens per second
    than the plain step that replaces it, so the ratio is the auto gate
    threshold."""

    __slots__ = ("verify", "gated")

    def __init__(self):
        self.verify: float | None = None
        self.gated: float | None = None

    def add(self, gated: bool, seconds: float) -> None:
        prev = self.gated if gated else self.verify
        cur = seconds if prev is None else prev + _GATE_EMA * (seconds - prev)
        if gated:
            self.gated = cur
        else:
            self.verify = cur

    def threshold(self) -> float:
        if self.verify is None:
            return 0.0
        if self.gated is None:
            return _GATE_PRIOR
        return self.verify / self.gated


def _rope_kw(rope_deltas) -> dict:
    """The target-forward kwarg for the rows' mrope deltas, or nothing for a
    target that has none."""
    return {} if rope_deltas is None else {"rope_deltas": rope_deltas}


def _row_deltas(rope_deltas, n: int):
    """``rope_deltas`` as ``[n, 1]``, or None."""
    if rope_deltas is None:
        return None
    rd = rope_deltas.reshape(-1, 1)
    if rd.shape[0] == 1 and n > 1:
        rd = mx.broadcast_to(rd, (n, 1))
    return rd


def _plain_step(lm, token: int, prompt_cache: list, *, greedy: bool,
                token_dtype, shared_kv: bool, rope_deltas=None):
    """A gated round's target forward: one decode step on the bonus token,
    shaped as the verify of an empty draft. A plain forward rather than
    _mtp_verify_target, whose verify route records per-position rollback
    states that one token never needs."""
    out = lm(mx.array([[token]], dtype=token_dtype), cache=prompt_cache,
             return_hidden=True, return_shared_kv=shared_kv,
             **_rope_kw(rope_deltas))
    return _MTPVerifyResult(
        hidden=out.hidden_states[-1],
        shared_kv_states=out.shared_kv_states or {},
        target_tokens=mx.argmax(out.logits, axis=-1) if greedy else None,
        logits=out.logits)


_P = ParamSpec("_P")


def _round_checked(fn: Callable[_P, Iterator[int]]) -> Callable[_P, Iterator[int]]:
    """The round loop of a target with a round check (qwen4_exp's
    verify_bound) runs it before a RuntimeError leaves the loop: a read
    that failed behind a verify (an mlx buffer that waited on it) then
    raises the verify's own failure, which came first, once, as mlx keeps
    its earliest. Other targets get the loop itself."""

    @functools.wraps(fn)
    def rounds(*args: _P.args, **kwargs: _P.kwargs) -> Iterator[int]:
        it = fn(*args, **kwargs)
        lm = args[2] if len(args) > 2 else kwargs.get("lm")
        check = getattr(lm, "speculative_round_check", None)
        return _checked_rounds(it, check) if callable(check) else it

    return rounds


def _checked_rounds(it: Iterator[int], check) -> Iterator[int]:
    try:
        yield from it
    except RuntimeError:
        check()
        raise


@_round_checked
def _owned_decode_rounds(
    model,
    drafter,
    lm,
    prompt_cache: list,
    **kwargs,
) -> Iterator[int]:
    """Owned MTP decode loop, shared by the CLI prefill+decode path and the
    serve decode-only path."""
    from gmlx.cache.paged_kv import mark_explicit_commit

    mark_explicit_commit(prompt_cache, True)
    try:
        yield from _owned_decode_rounds_body(
            model, drafter, lm, prompt_cache, **kwargs
        )
    finally:
        mark_explicit_commit(prompt_cache, False)
        _release_drafter_shared_kv(drafter)


def _owned_decode_rounds_body(
    model,
    drafter,
    lm,
    prompt_cache: list,
    *,
    hidden: mx.array,
    b: int,
    shared_kv,
    seed_tokens: mx.array | None,
    emitted: int,
    max_tokens: int,
    sampler: Callable[[mx.array], mx.array] | None,
    draft_block_size: int | None,
    drafter_warm: list | None = None,
    sidecar_ctx: dict | None = None,
    seed_stream: dict | None = None,
    thinking_hook=None,
    round_pos: list | None = None,
    row_procs=None,
    copy_prompt: list[int] | PromptIndex | None = None,
    rope_deltas: mx.array | None = None,
    round_lp: list | None = None,
    lp_k: int = 0,
) -> Iterator[int]:
    """Owned MTP decode loop, shared by the CLI prefill+decode path and the
    serve decode-only path.

    Consumes the captured target hidden (full captured length; reduced to the
    last slot here), the first sampled token b, the prefill shared_kv, and
    seed_tokens -- the token ids whose hidden seeds a native MTP head (the
    captured prompt slice on the CLI path, the prompt tokens on the serve path).
    emitted counts tokens the caller already yielded (the first bonus), so the
    loop yields only the tokens it produces. Greedy iff sampler is None.

    thinking_hook (an MTPFinishThinking) arms the ^T finish-thinking key: the
    loop reports every emitted token through hook.observe and, when a close is
    requested, commits the hook's forced close sequence as fully-accepted
    verify rounds instead of drafting (see _next_forced_chunk).

    round_pos, when given, holds [index, count] of the token being yielded
    within its round, so the serve engine can take a whole round per tick.

    row_procs (a SpecRowProcessors) runs the request's logits processors
    (penalties, a response_format grammar, XTC) at every verify position.

    copy_prompt, the request's full prompt ids or their PromptIndex, turns
    on context copy (gmlx.spec.context_copy) when the model or
    GMLX_CONTEXT_COPY enables it and the target can roll a copy back.

    round_lp, when given, holds the round's LogprobEntry per yielded token,
    indexed like round_pos: raw f32 logprobs and the top ``lp_k`` of the
    target's verify logits at each emitted position. The verify then skips
    the fused argmax, so the walk and the logprobs share one head pass.
    """
    token_dtype = mx.int32
    row_uid = (getattr(model, "_kq_row_uids", None) or [None])[0]
    greedy = sampler is None
    want_lp = round_lp is not None
    # greedy_draft: draft the head's argmax even under a sampling target (llama
    # parity). The target is still sampled (sampler passed to the walk) unless the
    # whole round is greedy. A deterministic draft consumes no RNG, so coupling is
    # moot -- disable it to skip the per-round save/restore.
    greedy_draft = greedy or _FORCE_GREEDY_DRAFT

    block_total = _resolve_block_total(drafter, draft_block_size)
    configured_block_total = int(getattr(drafter.config, "block_size", block_total))
    drafter.reset(model)

    stoch = _STOCH_ACCEPT and not greedy and _stoch_supported_sampler(sampler)
    say = _log.warning if _STOCH_EXPLICIT else _log.debug
    if stoch and not getattr(drafter, "stochastic_draft", True):
        say("stochastic MTP: %s drafts independent rows per block; "
            "using exact-match", getattr(drafter, "kind_label", "drafter"))
        stoch = False
    elif _STOCH_ACCEPT and not greedy and not stoch:
        say("stochastic MTP: sampler's effective distribution is not "
            "reconstructable (opaque sampler); using exact-match")

    # A seeded row draws its stochastic rounds from keys of its seed and
    # position (_RoundKeys); an unseeded row from the process stream.
    round_keys = _RoundKeys.of(sampler) if stoch else None

    # Draft and target share a per-round RNG start state. (Gating on a
    # positioned-target sampler would decouple them and lower acceptance.)
    # The stochastic path needs no coupling: min(1, p/q) acceptance only
    # requires the accept uniforms to be independent of the draft draws.
    sampler_rng = _SpeculativeSamplerRNG(
        drafter, enabled=not greedy_draft and not stoch)

    # Block drafters (DFlash) draw every draft row themselves and record the
    # round's q / pq / top2 rows through a DraftStash, one entry per draft in
    # draft order; the head-shaped sampler wrappers below would see one row
    # per block and misalign the walk.
    block_stash = getattr(drafter, "supports_q_stash", False)

    stoch_stash: list[mx.array] = []
    if stoch and not block_stash:
        draft_sampler = _stoch_draft_sampler(stoch_stash, sampler)
        draft_kwargs = {}
    elif stoch:
        # A block drafter draws its own q rows; the greedy kwarg would draft
        # the argmax path and leave the stash empty.
        draft_sampler = sampler
        draft_kwargs = {}
    else:
        draft_sampler = _argmax_sampler if greedy_draft else sampler
        draft_kwargs = ({"greedy": True}
                        if greedy_draft and getattr(drafter, "supports_greedy_draft_argmax", False)
                        else {})

    top2_stash: list | None = None
    if _TOP2_LOG and block_stash:
        top2_stash = []
    elif _TOP2_LOG:
        # Stash each draft-head sampling's second choice for the rescue-rate
        # log. Forces the logits path (no internal-argmax fast path) so the
        # wrapper sees every pick; the drafted tokens themselves are
        # unchanged. Alignment protocol: draft position 0 is the seed, whose
        # pick happens inside the previous round's accept (or the prefill)
        # hook, so the stash is cleared only after the walk consumes it --
        # the accept hook then deposits the next round's seed entry and
        # draft_block appends the rollout entries behind it.
        top2_stash = []
        _inner_sampler = draft_sampler

        def draft_sampler(logits, _inner=_inner_sampler, _stash=top2_stash):
            with mx.stream(generation_stream):
                kth = logits.shape[-1] - 2
                k2 = mx.argpartition(logits, kth=kth, axis=-1)[..., -2:]
                v2 = mx.take_along_axis(logits, k2, axis=-1)
                second = mx.take_along_axis(
                    k2, mx.argmin(v2, axis=-1, keepdims=True), axis=-1)
            _stash.append(second.reshape(-1)[0])
            return _inner(logits)

        draft_kwargs = {}

    pq_stash: list | None = None
    if _PQ_LOG and stoch:
        # The counterfactual log measures the gain over exact-match from the
        # head's raw logits; under stochastic acceptance both premises are
        # gone, so the two modes are mutually exclusive.
        _log.warning("GMLX_MTP_PQ_LOG disabled: stochastic acceptance on")
    elif _PQ_LOG and block_stash:
        pq_stash = []
    elif _PQ_LOG:
        # Same alignment protocol as the top2 stash: entry 0 is the seed pick
        # deposited by the previous round's accept hook (or the prefill),
        # rollout picks append behind it, the walk consumes+clears per round.
        pq_stash = []
        _pq_inner_sampler = draft_sampler

        def draft_sampler(logits, _inner=_pq_inner_sampler, _stash=pq_stash):
            _stash.append(logits.reshape(-1, logits.shape[-1])[-1])
            return _inner(logits)

        draft_kwargs = {}

    if block_stash and (stoch or top2_stash is not None or pq_stash is not None):
        from .drafter_protocol import DraftStash

        draft_kwargs = {**draft_kwargs, "stash": DraftStash(
            q=stoch_stash if stoch else None, pq=pq_stash, top2=top2_stash)}

    # Sidecar warm start: adopt the restored head KV (prefix rows) so the
    # suffix-only hidden below teacher-forces at its true positions instead
    # of position 0 (the acceptance-at-depth erosion an L1-only hit causes).
    if (drafter_warm and not _SIDECAR_DISABLED
            and getattr(drafter, "supports_kv_sidecar", False)):
        drafter.restore_kv(drafter_warm)

    # Streamed-seed adoption: prefill already teacher-forced columns
    # [0, seed len) into a request-scoped head KV (engine seed streaming).
    # Adopt it directly, never through the sidecar branch above: its
    # supports_kv_sidecar gate is False on qwen4exp/glm5-next/nemotron-h
    # and must not gate adoption. The seed call below then covers exactly
    # the residual hidden at the adopted offset. Streaming eligibility
    # excludes warm sidecars, so the two restores never coexist.
    _seed_len = int(seed_stream.get("len", 0) or 0) if seed_stream else 0
    if _seed_len > 0:
        from .mtp_drafter import _cache_offset
        _seed_kv = seed_stream.get("kv") or []
        _off = _cache_offset(_seed_kv) if _seed_kv else -1
        if _off == _seed_len:
            drafter.restore_kv(_seed_kv)
        else:
            _log.warning(
                "streamed seed KV offset %d != streamed len %d; dropped "
                "(cold reseed of the captured residual only)", _off, _seed_len)

    # Native MTP head: seed the head's KV from the captured target hidden.
    prefill_draft = getattr(drafter, "prefill_from_target_hidden", None)
    if round_keys is not None:
        round_keys.take(emitted)
    try:
        if callable(prefill_draft) and seed_tokens is not None:
            sampler_rng.draft_call(prefill_draft, seed_tokens, hidden, b,
                                   draft_sampler, token_dtype, **draft_kwargs)
    finally:
        if round_keys is not None:
            # The setup below draws nothing and can raise before the round
            # loop's try: the process key goes back until the loop resumes
            # the row's stream.
            round_keys.pause()
    _pre_part("seed")
    if sidecar_ctx is not None:
        # This request's own log of the hidden its drafter was fed; a later
        # request's reset gives the drafter a new one.
        sidecar_ctx["tail"] = getattr(drafter, "_tail", None)

    _sidecar_post_prefill(drafter, sidecar_ctx)
    _pre_part("sidecar")

    if hidden.shape[1] > 1:
        hidden = hidden[:, -1:, :]
    hidden = _mtp_draft_hidden(lm, hidden)
    kv_offset = _mtp_cache_offset_max(prompt_cache)
    if shared_kv and _shared_kv_has_paged_view(shared_kv):
        reread0 = _mtp_shared_kv_from_prompt_cache(lm, prompt_cache)
        shared_kv = reread0 if reread0 else _materialize_shared_kv(shared_kv)
    drafter.set_shared_kv(shared_kv, kv_offset,
                          position=_mtp_draft_position(kv_offset), kv_valid_len=kv_offset)

    from .tree_dflash2 import tree_dflash2_enabled, tree_dflash2_round

    if (
        tree_dflash2_enabled(lm, drafter)
        and row_procs is None
        and not want_lp
        and thinking_hook is None
        and rope_deltas is None
        and (draft_block_size is None or int(draft_block_size) >= 4)
        and sidecar_ctx is None
    ):
        _t_zs = os.environ.get("GMLX_DFLASH2_TREE_ZEROSYNC", "1") != "0"
        _t_def_max = 5 if _t_zs else 15
        _t_max = max(
            1,
            min(
                env_int("GMLX_DFLASH2_TREE_MAX_NODES", _t_def_max),
                int(drafter.config.block_size) - 1,
                (int(draft_block_size) - 1) if draft_block_size is not None else 15,
            ),
        )
        _t_rb = env_int("GMLX_DFLASH2_TREE_ROOT", 8)
        _t_db = env_int("GMLX_DFLASH2_TREE_DEEP", 4)
        _t_mp = env_float("GMLX_DFLASH2_TREE_MIN_PROB", 0.01)
        if not math.isfinite(_t_mp):
            _t_mp = 0.01
        _t_cal = env_float("GMLX_DFLASH2_TREE_CAL", 1.0)
        if not math.isfinite(_t_cal):
            _t_cal = 1.0
        _t_cfg = _stoch_draft_cfg(sampler) if not greedy else None
        _t_temp = 0.0 if greedy else float(_t_cfg[0] if _t_cfg else 1.0)
        _t_anchor = int(b)

        _t_copier = None
        _t_copy_cap = 0
        _t_min = max(1, env_int("GMLX_CONTEXT_COPY_MIN", 6))
        _t_rollback = getattr(lm, "rollback_speculative_cache", None)
        _t_use_copy = (
            os.environ.get("GMLX_DFLASH2_COPY", "0") == "1"
            and callable(_t_rollback)
            and copy_prompt is not None
            and len(copy_prompt)
        )
        if _t_use_copy:
            _t_copy_cap = copy_limit(lm) or 0
            if _t_copy_cap:
                _t_roll = os.environ.get("GMLX_CONTEXT_COPY_ROLLING", "0") == "1"
                _t_k = max(2, env_int("GMLX_CONTEXT_COPY_KEY", 8))
                if _t_roll:
                    _t_copier = RollingSuffixCopy(
                        copy_prompt,
                        longest=_t_copy_cap,
                        sampled=not greedy,
                        key_len=_t_k,
                        shortest_min=_t_min,
                        fixed_min=os.environ.get("GMLX_CONTEXT_COPY_FIXED_MIN", "1") == "1",
                    )
                else:
                    _t_copier = PromptCopy(
                        copy_prompt, longest=_t_copy_cap, sampled=not greedy
                    )
                _t_copier.extend([_t_anchor])
        while emitted < max_tokens:
            _t_r0 = time.perf_counter()
            if round_keys is not None:
                round_keys.take(emitted)
            _t_copied = (
                _t_copier.propose(
                    _t_min,
                    min(max_tokens - emitted, _t_copy_cap),
                )
                if _t_copier is not None
                else []
            )
            try:
                with mx.stream(generation_stream), lora_rows.published([row_uid]):
                    if _t_copied:
                        if hasattr(drafter, "note_bonus"):
                            drafter.note_bonus(int(_t_anchor))
                        _v_in = mx.array([[_t_anchor] + _t_copied], dtype=token_dtype)
                        _vh, _, _sink = lm.speculative_verify_hidden(_v_in, prompt_cache)
                        if greedy or sampler is None:
                            _t_ids = lm.speculative_argmax_from_hidden(_vh)[0]
                        else:
                            _t_lg = lm.speculative_logits_from_hidden(_vh)[0].astype(mx.float32)
                            _raw_ok = bool(getattr(sampler, "accepts_raw_logits", False))
                            _sc = (
                                _t_lg
                                if _raw_ok
                                else (_t_lg - mx.logsumexp(_t_lg, axis=-1, keepdims=True))
                            )
                            _t_ids = sampler(_sc).reshape(-1)
                        mx.eval(_t_ids)
                        _ids_l = _t_ids.tolist()
                        _acc = 0
                        _t_toks = []
                        while _acc < len(_t_copied):
                            _want = int(_ids_l[_acc])
                            _t_toks.append(_want)
                            if _want != _t_copied[_acc]:
                                break
                            _acc += 1
                        else:
                            _t_toks.append(int(_ids_l[_acc]))
                        _t_anchor = int(_t_toks[-1])
                        _width = len(_t_copied) + 1

                        def _t_commit(n_keep: int, _vh=_vh, _sink=_sink, _acc=_acc, _width=_width, _t_toks=_t_toks) -> None:
                            from gmlx.cache.paged_kv import commit_prompt_cache

                            _nk = max(0, min(int(n_keep), len(_t_toks)))
                            if _nk <= 0:
                                if callable(_t_rollback) and _width > 0:
                                    _t_rollback(prompt_cache, _sink, -1, _width)
                                    commit_prompt_cache(prompt_cache, stream=generation_stream)
                                return
                            _k = min(_nk, _acc)
                            _bonus_del = _nk > _acc
                            _keep = _k if _bonus_del else max(_k - 1, 0)
                            if callable(_t_rollback) and _keep < _width - 1:
                                _t_rollback(prompt_cache, _sink, _keep, _width)
                            commit_prompt_cache(prompt_cache, stream=generation_stream)
                            drafter.append_context(drafter._captures(_vh[:, :_nk]))
                            if hasattr(drafter, "note_bonus"):
                                drafter.note_bonus(_t_toks[:_nk])
                    else:
                        _t_toks, _t_anchor, _t_commit = tree_dflash2_round(
                            lm,
                            drafter,
                            prompt_cache,
                            _t_anchor,
                            sampler=None if greedy else sampler,
                            temperature=_t_temp,
                            max_nodes=_t_max,
                            root_branch=_t_rb,
                            deep_branch=_t_db,
                            min_prob=_t_mp,
                            cal=_t_cal,
                            defer_commit=True,
                        )
            finally:
                if round_keys is not None:
                    round_keys.give()
            _t_dt = time.perf_counter() - _t_r0
            if _t_copier is not None:
                if _t_copied:
                    _t_copier.record(len(_t_copied), len(_t_toks) - 1, _t_dt)
                else:
                    _t_copier.drafted(len(_t_toks), _t_dt)
            _t_chunk = _t_toks[: max_tokens - emitted]
            _t_n = len(_t_chunk)
            _t_yielded = 0
            try:
                for _t_j, _t_tok in enumerate(_t_chunk):
                    if round_pos is not None:
                        round_pos[:] = [_t_j, _t_n]
                    emitted += 1
                    _t_yielded += 1
                    yield _t_tok
            finally:
                with mx.stream(generation_stream), lora_rows.published([row_uid]):
                    _t_commit(_t_yielded)
                if _t_copier is not None and _t_yielded:
                    _t_copier.extend(_t_chunk[:_t_yielded])
        if _t_copier is not None and _t_copier.rounds:
            _round_log_note(
                f"tree context copy rounds={_t_copier.rounds} "
                f"copied={_t_copier.copied} accepted={_t_copier.accepted}"
            )
        return

    _accept_fn = getattr(drafter, "accept_verified_tokens", None)
    _has_accept = callable(_accept_fn)
    _rollback_fn = getattr(lm, "rollback_speculative_cache", None)
    _has_rollback = callable(_rollback_fn)
    # A target whose verify can run outside mlx's evals (qwen4_exp's
    # verify_bound) raises a failed command buffer of it after the round's
    # host read, as mlx raises its own at the read.
    _round_check = getattr(lm, "speculative_round_check", None)
    if not callable(_round_check):
        _round_check = None
    _draft_hidden_fn = getattr(lm, "speculative_draft_hidden", None)
    _has_draft_hidden = callable(_draft_hidden_fn)
    _walk_sampler = None if greedy else sampler
    _needs_shared_kv = getattr(drafter, "uses_shared_kv", True)
    _draft_block = drafter.draft_block
    if _ONE_STREAM:
        _draft_block = _on_round_stream(_draft_block)
        if _has_accept:
            _accept_fn = _on_round_stream(_accept_fn)
    _prefer_fixed_bs = getattr(drafter, "prefer_requested_block_size", False)
    # The verify layers a gated round may run and discard: every GDN layer
    # ahead of the first attention layer, whose cache write would copy the
    # buffer the snapshot holds.
    _gate_head = _leading_gdn_layers(lm) - 1
    gate_cost = _GateCost() if _ROUND_GATE_AUTO else None
    # The profile reads the draft before the verify is built, and a gated
    # round decides on the cut block, so both take the cut inside the draft.
    _defer_cut = (_DEFER_CUT and not _ROUND_PROFILE and gate_cost is None
                  and _ROUND_GATE <= 0
                  and getattr(drafter, "supports_deferred_row_cut", False))
    _cut_kwargs = {"defer_cut": True} if _defer_cut else {}
    # Whether the last cut kept every row: the next one mostly follows it.
    _cut_whole = True
    # The drafts the last deferred cut kept (GMLX_SPEC_CUT_PREDICT).
    _last_cut = None

    # Round levers the drafter turns on where their switch is unset.
    _levers = getattr(drafter, "round_levers", frozenset())
    _ahead_lever = "ahead_draft" in _levers
    _one_submit, _marks_set, _ahead = _verify_submit_settings(lm, drafter)
    _ahead_predict = (
        _AHEAD_PREDICT
        if _AHEAD_PREDICT >= 0
        else int(getattr(drafter, "ahead_predict", int(_ahead_lever)))
    )
    _verify_marks = ((lambda: _verify_submit.marks(lm, _marks_set))
                     if _one_submit else contextlib.nullcontext)
    _stream = _verify_stream(_levers, _one_submit)

    _reuse_rows = (getattr(lm, "reuse_verify_rows", None)
                   if _REUSE_ROWS else None)
    if not callable(_reuse_rows):
        _reuse_rows = None
    _hold_rows = (getattr(lm, "hold_verify_rows", None)
                  if _PREBUILT_LATE_ROWS else None)
    if not callable(_hold_rows):
        _hold_rows = None
    _keep_built = getattr(lm, "keep_built_verify_rows", None)
    if not callable(_keep_built):
        _keep_built = None

    def _verify_input(drafts: mx.array, first: mx.array | None = None):
        return mx.concatenate(
            [mx.array([[b]], dtype=token_dtype) if first is None
             else first, drafts], axis=1)

    def _build_verify(drafts: mx.array, first: mx.array | None = None,
                      now: bool = False,
                      verify_input: mx.array | None = None):
        """``first`` is the round's bonus as a [1, 1] array not yet read.
        ``now``: the caller submits this verify at once and never drops it
        unevaluated, so its marks may submit it as it is built
        (GMLX_SPEC_VERIFY_STREAM). ``verify_input``: the input built with
        its head start (``_head_starts``)."""
        with mx.stream(generation_stream), lora_rows.published([row_uid]), \
                _verify_marks(), \
                (_verify_submit.now(stream=_stream) if now
                 else contextlib.nullcontext()):
            if verify_input is None:
                verify_input = _verify_input(drafts, first)
            _has_kvarn_target = any(
                getattr(c, "kv_quant_scheme", None) == "kvarn"
                for c in prompt_cache
            )
            need_skv = bool(
                _needs_shared_kv
                and not (
                    (_is_paged_target or _has_kvarn_target)
                    and _can_reread_shared_kv(lm, prompt_cache)
                )
            )
            return _mtp_verify_target(
                lm, verify_input, prompt_cache, sampler,
                sample_target_tokens=(greedy and row_procs is None
                                      and not want_lp),
                rope_deltas=rope_deltas,
                need_shared_kv=need_skv)

    _head_start = (getattr(lm, "speculative_head_start", None)
                   if _HEAD_START is not None and _ONE_STREAM else None)
    if not callable(_head_start):
        _head_start = None

    _drop_heads = (getattr(lm, "speculative_drop_head_starts", None)
                   if _head_start is not None else None)
    if not callable(_drop_heads):
        _drop_heads = None

    def _head_starts(drafts: mx.array) -> dict:
        """By the drafts a cut may keep: those drafts and the verify input
        with its head start built (GMLX_SPEC_VERIFY_HEAD_START), at each
        listed width, while the host waits for the cut. The verify takes
        up the cut's own; the target drops the rest at its next call, and
        at the request's end (speculative_drop_head_starts)."""
        out = {}
        n_max = int(drafts.shape[1])
        with mx.stream(generation_stream), lora_rows.published([row_uid]):
            for n in range(n_max + 1):
                if n + 1 not in _HEAD_START:
                    continue
                kept = drafts if n >= n_max else drafts[:, :n]
                verify_input = _verify_input(kept)
                if _head_start(verify_input, prompt_cache):
                    out[n] = (kept, verify_input)
        return out

    def _finish_round(delivered: int, width: int | None = None) -> None:
        """Close the final round at ``delivered`` tokens so the target KV and
        the drafter head retire at one length. ``width`` is the block width
        the target cache holds when an early commit already rolled it back.

        The head holds row p as (token p+1, hidden p), so it pairs with the
        target only through the last committed position whose successor is
        known. When the bonus token was delivered every committed position
        qualifies: the target keeps the delivered accepts and the head
        ingests them plus the bonus. When the round closed on an accepted
        draft (EOS or the budget inside the block), the successor of the
        last delivered token is the undelivered tail, which the next turn
        never replays, so the target drops that last token's KV and the
        head ingests the delivered drafts without a bonus: both sit one
        token short of the delivered text, the same warm token a round
        boundary costs, and the retirement sidecar pairs with the entry.
        """
        k = min(delivered, accepted)
        bonus_delivered = delivered > accepted
        keep = k if bonus_delivered else max(k - 1, 0)
        width = bs if width is None else width
        if _has_rollback and keep < width - 1:
            with mx.stream(generation_stream):
                _rollback_fn(prompt_cache, verify.gdn_states, keep, width)
        from gmlx.cache.paged_kv import commit_prompt_cache

        commit_prompt_cache(prompt_cache, stream=generation_stream)
        if _has_accept and delivered > 0:
            _accept_fn(verify.hidden, draft_tokens, k,
                       new_tokens[:delivered] if bonus_delivered else [],
                       draft_sampler, token_dtype, **draft_kwargs)

    copier = None
    copy_cap = 0
    if (copy_prompt is not None and len(copy_prompt)
            and context_copy_enabled(drafter)):
        # A copy stays within the target's rollback reach.
        copy_cap = copy_limit(lm) or 0
        if copy_cap:
            if os.environ.get("GMLX_CONTEXT_COPY_ROLLING", "0") == "1":
                def _copy_env_int(name: str, default: int) -> int:
                    try:
                        return int(os.environ.get(name, str(default)))
                    except ValueError:
                        return default

                copier = RollingSuffixCopy(
                    copy_prompt,
                    longest=copy_cap,
                    sampled=not greedy,
                    key_len=max(2, _copy_env_int("GMLX_CONTEXT_COPY_KEY", 8)),
                    shortest_min=max(1, _copy_env_int("GMLX_CONTEXT_COPY_MIN", 6)),
                    fixed_min=os.environ.get("GMLX_CONTEXT_COPY_FIXED_MIN", "1") == "1",
                )
                _log_spec_once("context copy: rolling suffix lookup")
            else:
                copier = PromptCopy(copy_prompt, longest=copy_cap,
                                    sampled=not greedy)
                _log_spec_once("context copy: drafting from the prompt")
            copier.extend([b])
        else:
            _log_spec_once(f"context copy: off, {copy_off_reason(lm)}")

    # Early draft: needs a commit the drafter can take back and a target
    # whose rollback can run a second time on one verify.
    _early_ok = (_DRAFT_EARLY and _ONE_STREAM and _defer_cut
                 and _has_accept and _has_rollback
                 and not _needs_shared_kv and not sampler_rng.enabled
                 and callable(getattr(drafter, "accept_mark", None))
                 and getattr(lm, "speculative_rollback_repeatable", False))
    # Assumed accept: the same needs, and a drafter whose block takes the
    # bonus as an array not yet read.
    _assume_ok = ((_ASSUME_ACCEPT or _ACCEPT_COUNTED)
                  and _ONE_STREAM and _defer_cut
                  and _has_accept and _has_rollback
                  and not _needs_shared_kv and not sampler_rng.enabled
                  and (greedy or stoch)
                  and top2_stash is None and pq_stash is None
                  and row_procs is None and not want_lp
                  and thinking_hook is None
                  and gate_cost is None and _ROUND_GATE <= 0
                  and callable(getattr(drafter, "accept_mark", None))
                  and getattr(drafter, "supports_lazy_bonus", False)
                  and getattr(lm, "speculative_rollback_repeatable", False))
    # Verify ahead of the cut: no gate, no processors, nothing that reads
    # the drafts before the walk.
    _ahead_ok = (_ahead > 0 and _defer_cut and _ONE_STREAM
                 and (greedy or stoch) and row_procs is None
                 and gate_cost is None and _ROUND_GATE <= 0
                 and not _ROUND_PROFILE
                 and callable(getattr(drafter, "pending_row_cut_array", None)))
    _cut_predict = (_CUT_PREDICT > 0 if _CUT_PREDICT >= 0
                    else "cut_predict" in _levers)
    _draft_one, _behind_one = _draft_submits(_levers, _one_submit)
    if _draft_one:
        from gmlx.serve.cb_phase import one_buffer as _draft_submit
    else:
        _draft_submit = contextlib.nullcontext
    _behind_submit = _draft_submit if _behind_one else contextlib.nullcontext
    _behind_capped = not _behind_one
    _ahead_draft = ((_AHEAD_DRAFT > 0 if _AHEAD_DRAFT >= 0 else _ahead_lever)
                    and _ahead_ok and _ahead >= 2 and _ahead_predict > 0
                    and getattr(drafter, "draft_rows_cost", False))
    _counted_ok = (_assume_ok and _ACCEPT_COUNTED
                   and callable(getattr(drafter, "counted_ok", None)))
    # Accept ahead: the drafter's accept_ahead takes each round's emitted
    # tokens before the walk reads them, accept_verified_tokens then keeps
    # the rows the walk accepted, and accept_ahead_drop takes back one that
    # no accept followed (a stop before the first token of a round).
    _accept_ahead = getattr(drafter, "accept_ahead", None)
    _ahead_drop = getattr(drafter, "accept_ahead_drop", None)
    if not (_ACCEPT_AHEAD and _has_accept and callable(_accept_ahead)
            and callable(_ahead_drop)):
        _accept_ahead = None
    elif _ONE_STREAM:
        _accept_ahead = _on_round_stream(_accept_ahead)
    # GPU row cut: a drafter that leaves its block's keep count as an array
    # (take_row_keep) and a target that takes it into the verify
    # (verify_row_keep). The verify runs the whole block, the rows past the
    # keep reading the kept rows' experts, and the round emits only what
    # the kept rows decide: no host read before the verify.
    _row_keep_cm = getattr(lm, "verify_row_keep", None)
    _gpu_cut = (callable(_row_keep_cm)
                and callable(getattr(drafter, "take_row_keep", None))
                and not (_early_ok or _assume_ok or _ahead_ok or stoch)
                and row_procs is None and not want_lp)
    def _ahead_of(verify, drafts):
        """The walk's accept-ahead call for this round, or None."""
        if _accept_ahead is None:
            return None
        return lambda emit: _accept_ahead(
            emit, verify.hidden, drafts, draft_sampler, token_dtype,
            **draft_kwargs)

    # The next round's block, drafted before this round's tokens went out.
    pre_draft = None
    # The commit mark and RNG state of a round that committed ahead, and the
    # RNG state it left when its tokens went out.
    early = None
    left_rng = None
    # The next round's verify, built ahead and taken up after the walk:
    # the cache snapshot that takes the build back, the verify, the block
    # it reads, and the rollback the build ran on top of the snapshot.
    pre_verify: list = [None]
    # The last row cut read (GMLX_SPEC_AHEAD_PREDICT), None before the first.
    pred_cut: list = [None]

    def _ahead_rows(most: int) -> int:
        """Drafts the next verify ahead of its cut runs, of ``most``."""
        if _ahead_predict <= 0 or _ahead < 2 or pred_cut[0] is None:
            return most
        return max(1, min(most, pred_cut[0] + _ahead_predict - 1))

    def _drop_prebuilt(*, commit: bool = True) -> None:
        held = pre_verify[0]
        if held is not None:
            from gmlx.cache.paged_kv import commit_prompt_cache

            pre_verify[0] = None
            _cache_restore(held[0])
            if held[3] is not None:
                with mx.stream(generation_stream):
                    _rollback_fn(prompt_cache, *held[3])
            if commit:
                commit_prompt_cache(prompt_cache, stream=generation_stream)
            _assume_stats["prebuilt_miss"] += 1

    if _SESSION_SEED >= 0 and round_keys is None:
        mx.random.seed(_SESSION_SEED)
    _round_log_session(kv_offset, max_tokens)
    if _pre_stamp[0] is not None:
        # Host time from the wrapper's entry (the first token is out) to
        # the first round.
        _now, _at, _cells = time.perf_counter(), _pre_stamp[0], []
        for _name, _t in _pre_parts + [("setup", _now)]:
            _cells.append("%s %.3f" % (_name, (_t - _at) * 1e3))
            _at = _t
        _round_log_note("pre %.3f ms from rounds entry: %s"
                        % ((_now - _pre_stamp[0]) * 1e3, " ".join(_cells)))
        _pre_stamp[0] = None
        _pre_parts.clear()
    _prev_end = time.perf_counter()
    # The last prefill chunk's clear, when it was left for the GPU's next
    # work, runs at the first round's end (in the second round with
    # GMLX_SPEC_CLEAR_IN_FLIGHT).
    _last_clear = (emitted - _CLEAR_TOKENS if deferred_clear.pending()
                   else emitted)
    _clear_held = None
    _mem_seen = [0, 0]
    forced_queue: list[int] = []
    try:
        if round_keys is not None:
            round_keys.resume()
        from gmlx.cache.paged_kv import (
            _walk_paged_leases as _walk_leases,
            commit_prompt_cache as _commit_paged,
            has_paged_layers as _has_paged_layers,
            paged_no_grow as _paged_no_grow,
            prepare_paged_capacity as _prepare_paged_capacity,
        )
        _is_paged_target = _has_paged_layers(prompt_cache)
        while emitted < max_tokens:
            if _is_paged_target and pre_verify[0] is None:
                _leases_before = (
                    [
                        (id(lease), lease.layout_version, lease.released)
                        for lease in _walk_leases(prompt_cache)
                    ]
                    if _needs_shared_kv
                    else None
                )
                _prep_mult = 2 if _VERIFY_PREBUILT else 1
                _prepare_paged_capacity(
                    prompt_cache,
                    _prep_mult * max(block_total, 2),
                    stream=generation_stream,
                )
                if _needs_shared_kv and emitted > 0:
                    _leases_after = [
                        (id(lease), lease.layout_version, lease.released)
                        for lease in _walk_leases(prompt_cache)
                    ]
                    if _leases_after != _leases_before:
                        _reread_prep = _mtp_shared_kv_from_prompt_cache(
                            lm, prompt_cache
                        )
                        if _reread_prep:
                            drafter.set_shared_kv(
                                _reread_prep,
                                kv_offset,
                                position=_mtp_draft_position(kv_offset),
                                kv_valid_len=kv_offset,
                            )
            _t0 = time.perf_counter()
            _spans.clear()
            _gap = (_t0 - _prev_end) * 1e3 if _prev_end else 0.0
            gated = False
            copied: list[int] = []
            round_rl = None
            forced = (_next_forced_chunk(thinking_hook, forced_queue, block_total)
                      if thinking_hook is not None else None)
            pre_rng = early[1] if early is not None else None
            pre_left, left_rng = left_rng, None
            early = None
            assumed = None
            # The whole block as drafted, once a cut read has waited for it
            # or the verify went ahead of the cut.
            draft_src = None
            # The lazy row cut of a round whose verify went ahead of it.
            keep_late = None
            # The keep count of a GPU row cut (_gpu_cut).
            row_keep = None
            # The cut's verify input built with its head start.
            head_input = None
            if forced is not None:
                # ^T forced close: commit the known close ids as a fully
                # accepted round (the drafts ARE the forced ids, the bonus is
                # the last of them). The verify forward puts their KV in the
                # cache exactly like an all-accepted draft block, so every
                # seam below (delivery, rollback, accept, shared-kv slide)
                # runs unchanged.
                draft_tokens = mx.array([forced[:-1]], dtype=token_dtype)
                bs = len(forced)
                _td = time.perf_counter()
                # A forced round is a target forward like any verify: the
                # per-row LoRA vector must be published for it (rows mode
                # raises on an unpublished forward).
                with mx.stream(generation_stream), \
                        lora_rows.published([row_uid]):
                    verify_input = mx.concatenate(
                        [mx.array([[b]], dtype=token_dtype), draft_tokens],
                        axis=1)
                    _has_kvarn_forced = any(
                        getattr(c, "kv_quant_scheme", None) == "kvarn"
                        for c in prompt_cache
                    )
                    need_skv = bool(
                        _needs_shared_kv
                        and not (
                            (_is_paged_target or _has_kvarn_forced)
                            and _can_reread_shared_kv(lm, prompt_cache)
                        )
                    )
                    verify = _mtp_verify_target(lm, verify_input, prompt_cache,
                                                sampler,
                                                sample_target_tokens=greedy and not want_lp,
                                                rope_deltas=rope_deltas,
                                                need_shared_kv=need_skv)
                    if want_lp:
                        verify.logits = _verify_logits(lm, verify)
                        round_rl = RoundLogprobs(verify.logits, lp_k,
                                                 drafts=draft_tokens)
                _tv = time.perf_counter()
                accepted, new_tokens = bs - 1, list(forced)
            else:
                if _prefer_fixed_bs:
                    bs = min(block_total, max_tokens - emitted + 1)
                else:
                    bs = _mtp_next_block_size(drafter, block_total, configured_block_total,
                                              max_tokens - emitted + 1)
                if bs <= 1:
                    break
                copied = (copier.propose(
                    bs - 1, min(max_tokens - emitted, copy_cap))
                    if copier is not None else [])
                if copied and pre_draft is not None:
                    # The copy stands in for the block drafted ahead. The
                    # last round's commit stays; a verify built ahead on
                    # the block goes below.
                    pre_draft = None
                    stoch_stash.clear()
                    drafter.discard_block()
                    if pre_rng is not None and _rng_state_is(pre_left):
                        # The block's draws go back unless something drew
                        # while the tokens went out: a rewind would hand
                        # its keys out again.
                        _restore_rng_state(pre_rng)
                if pre_draft is not None:
                    draft_tokens, pre_draft = pre_draft, None
                elif copied:
                    # Context copy: the prompt's continuation stands in for
                    # the drafter's block this round, at its own length.
                    draft_tokens = mx.array([copied], dtype=token_dtype)
                else:
                    probe = {}
                    if _ahead_draft and pred_cut[0] is not None:
                        # The verify runs the predicted rows only, so the
                        # drafter drafts those.
                        bs = _ahead_rows(bs - 1) + 1
                        probe = {"probe_next": True}
                    with _draft_submit():
                        draft_tokens = sampler_rng.draft_tokens(
                            _draft_block, b, hidden, None, bs, draft_sampler,
                            token_dtype, **draft_kwargs, **_cut_kwargs,
                            **probe)
                    if _gpu_cut:
                        row_keep = drafter.take_row_keep()
                # The drafter may return fewer drafts than requested (e.g. the
                # deepseek-v4 confidence-gated rollout); every downstream bs
                # consumer (rollback width, accept bookkeeping, finish seams)
                # must see the actual width or rejection math trims valid
                # tokens from the cache.
                bs = int(draft_tokens.shape[1]) + 1
                # A drafter that returns no draft has gated the round itself.
                gated = bs == 1
                # Round gate. The verify graph is built while the GPU runs the
                # draft, over a snapshot of the cache state, so a gated round
                # drops the graph unevaluated and restores the cache. A stack
                # the snapshot cannot copy decides before the build.
                snap = None
                threshold = (gate_cost.threshold() if gate_cost is not None
                             else _ROUND_GATE)
                estimate = (getattr(drafter, "round_estimate", None)
                            if threshold > 0 and not copied and not gated
                            else None)
                if estimate is not None:
                    mx.async_eval(estimate)
                    snap = _cache_snapshot(prompt_cache)
                    if snap is None:
                        gated = estimate.item() < threshold

                # Deferred row cut: the block is whole and still running.
                # The next cut mostly keeps what the last one did, so the
                # verify is built now at that width (the whole block after
                # a round that kept every row; the last cut's with
                # CUT_PREDICT), over a snapshot of the cache, while the GPU
                # runs the draft. A cut that keeps another count rebuilds.
                # Without a prediction, or on a stack the snapshot cannot
                # copy, the build waits for the cut.
                cut_snap = None
                go_ahead = (_ahead_ok and not gated and not copied
                            and drafter.row_cut_pending
                            and (_cut_whole or _ahead >= 2))
                held = pre_verify[0]
                if held is not None and not (go_ahead
                                             and held[2] is draft_tokens):
                    _drop_prebuilt()
                    held = None
                    if _is_paged_target:
                        _leases_before_d = (
                            [
                                (id(ls), ls.layout_version, ls.released)
                                for ls in _walk_leases(prompt_cache)
                            ]
                            if _needs_shared_kv
                            else None
                        )
                        _prepare_paged_capacity(
                            prompt_cache,
                            max(bs, block_total, 2),
                            stream=generation_stream,
                        )
                        if _needs_shared_kv:
                            _leases_after_d = [
                                (id(ls), ls.layout_version, ls.released)
                                for ls in _walk_leases(prompt_cache)
                            ]
                            if _leases_after_d != _leases_before_d:
                                _reread_d = _mtp_shared_kv_from_prompt_cache(
                                    lm, prompt_cache
                                )
                                if _reread_d:
                                    drafter.set_shared_kv(
                                        _reread_d,
                                        kv_offset,
                                        position=_mtp_draft_position(kv_offset),
                                        kv_valid_len=kv_offset,
                                    )
                if go_ahead:
                    keep_late = drafter.pending_row_cut_array()
                    draft_src = draft_tokens
                    # A verify built ahead fixed its width when built.
                    n_cut = (held[4] if held is not None
                             else _ahead_rows(bs - 1))
                    drafter.apply_row_cut(n_cut)
                    if n_cut < bs - 1:
                        draft_tokens = _cut_drafts(draft_tokens, n_cut)
                        bs = n_cut + 1
                elif _defer_cut and not copied and not gated \
                        and drafter.row_cut_pending:
                    pred_w = (bs - 1 if _cut_whole
                              else _last_cut if _cut_predict
                              and _last_cut is not None
                              and _last_cut < bs - 1 else None)
                    cut_pred = pred_w is not None and not _cut_whole
                    if pred_w is not None:
                        cut_snap = _cache_snapshot(prompt_cache)
                    if cut_snap is None:
                        draft_src = draft_tokens
                        heads = (_head_starts(draft_tokens)
                                 if _head_start is not None
                                 and row_keep is None else None)
                        n_cut = drafter.pending_row_cut()
                        _cut_whole = n_cut >= bs - 1
                        _last_cut = n_cut
                        drafter.apply_row_cut(n_cut)
                        held_head = heads.get(min(n_cut, bs - 1)) \
                            if heads else None
                        if held_head is not None:
                            draft_tokens, head_input = held_head
                            if draft_tokens is not draft_src:
                                mx.async_eval(draft_tokens)
                        else:
                            draft_tokens = _cut_drafts(draft_tokens, n_cut)
                        heads = held_head = None
                        bs = n_cut + 1
                    else:
                        # The verify is built at the predicted width below.
                        draft_src = draft_tokens
                        draft_tokens = _cut_drafts(draft_tokens, pred_w)
                elif _defer_cut and not copied and not gated:
                    # No cut pending (a row floor of 0): the block is whole
                    # as drafted, and the round commits ahead as one whose
                    # cut kept every row.
                    draft_src = draft_tokens

                if _ROUND_PROFILE:
                    mx.eval(draft_tokens)
                _td = time.perf_counter()

                if not gated:
                    if held is not None:
                        # Built during the last verify. The snapshot goes
                        # before the verify runs.
                        pre_verify[0] = None
                        verify, held[0], held = held[1], None, None
                        _assume_stats["prebuilt"] += 1
                    elif row_keep is not None:
                        with _row_keep_cm(row_keep):
                            verify = _build_verify(draft_tokens)
                    else:
                        with (
                            _paged_no_grow(prompt_cache)
                            if (_is_paged_target and (cut_snap is not None or snap is not None))
                            else contextlib.nullcontext()
                        ):
                            verify = _build_verify(
                                draft_tokens,
                                now=cut_snap is None and snap is None,
                                verify_input=head_input)
                        head_input = None
                    if cut_snap is not None:
                        n_cut = drafter.pending_row_cut()     # waits for the draft
                        _cut_whole = n_cut >= bs - 1
                        _last_cut = n_cut
                        drafter.apply_row_cut(n_cut)
                        hit = n_cut == int(draft_tokens.shape[1])
                        if cut_pred:
                            _assume_stats["cut_hit" if hit else "cut_miss"] += 1
                        if not hit:
                            verify = None
                            _cache_restore(cut_snap)
                            cut_snap = None
                            if _reuse_rows is not None:
                                # The cut block takes the table rows the
                                # whole block read.
                                _reuse_rows(prompt_cache)
                            draft_tokens = _cut_drafts(draft_src, n_cut)
                            verify = _build_verify(draft_tokens,
                                                   now=snap is None)
                        bs = n_cut + 1
                        # Dropped before the verify runs: a live handle on a
                        # cache buffer keeps a layer's write from reusing it.
                        cut_snap = None
                        if row_procs is None and not _one_submit:
                            # The GPU starts on the verify while the host
                            # builds the walk.
                            mx.async_eval(verify.hidden)
                    if _one_submit and snap is None:
                        _verify_submit.submit(verify.hidden)
                    elif keep_late is not None:
                        mx.async_eval(verify.hidden)
                    if snap is not None:
                        # The first layers run while the host waits for the
                        # estimate, so the GPU does not idle through the wait.
                        _commit_verify_head(verify, _gate_head)
                        gated = estimate.item() < threshold
                        if gated:
                            verify = None
                            _cache_restore(snap)
                        # Dropped before the attention layers run: a live handle
                        # on a cache buffer keeps their writes from reusing it.
                        snap = None
                        if not gated:
                            _commit_verify_head(verify, _HEAD_GDN)
                if gated:
                    draft_tokens = draft_tokens[:, :0]
                    bs = 1
                    with mx.stream(generation_stream), \
                            lora_rows.published([row_uid]):
                        verify = _plain_step(lm, b, prompt_cache, greedy=greedy,
                                             token_dtype=token_dtype,
                                             shared_kv=_needs_shared_kv,
                                             rope_deltas=rope_deltas)
                if want_lp:
                    # Built once the gate has resolved, so a gated round
                    # never evaluates the verify graph it dropped.
                    with mx.stream(generation_stream):
                        verify.logits = _verify_logits(lm, verify)
                        round_rl = RoundLogprobs(
                            verify.logits, lp_k,
                            drafts=draft_tokens if not gated else None)

                if _ROUND_PROFILE:
                    mx.eval(verify.hidden)
                _tv = time.perf_counter()

                process = None
                if row_procs is not None:
                    # Dispatch the verify, then plan the round on the host
                    # while it runs. Only the drafts must be ready.
                    mx.async_eval(verify.hidden)
                    process = row_procs.processor(
                        draft_tokens.reshape(-1).tolist())

                if (_assume_ok and not gated and bs > 1
                        and draft_src is not None
                        and emitted + bs < max_tokens
                        and (len(stoch_stash) == bs - 1 if stoch
                             else verify.target_tokens is not None)):
                    # The walk graph first, so its draws come ahead of the
                    # next draft's as in the plain order.
                    with mx.stream(generation_stream):
                        draft_row = draft_tokens.reshape(-1)
                        if stoch:
                            w_logits = _verify_logits(lm, verify)
                            if w_logits.ndim == 3:
                                w_logits = w_logits[0]
                            w_graph = _stoch_walk_graph(
                                sampler, w_logits, draft_row,
                                list(stoch_stash), _take_cut(draft_kwargs),
                                **_drafter_typical_kw(drafter))
                            w_bonus = w_graph[2]
                        else:
                            w_graph = (verify.target_tokens.reshape(-1),)
                            w_bonus = w_graph[0][bs - 1:bs]
                    mx.async_eval(*w_graph)
                    _span("wk")
                    stoch_stash.clear()
                    mark = drafter.accept_mark(bs)
                    pre = None
                    counted = False
                    left = max_tokens - (emitted + bs) + 1
                    nbs = (min(block_total, left) if _prefer_fixed_bs
                           else _mtp_next_block_size(
                               drafter, block_total,
                               configured_block_total, left))
                    if mark is not None:
                        # Counted: the block is the same size after any
                        # accept, and the tokens are noted once known.
                        counted = (_counted_ok and nbs > 1
                                   and left >= block_total
                                   and drafter.counted_ok(nbs, bs - 1, bs))
                        if _counted_ok and not counted:
                            _assume_stats["nofit"] += 1
                        if not (counted or _ASSUME_ACCEPT):
                            mark = None
                    elif _counted_ok:
                        # The ring compacts or grows for this commit.
                        _assume_stats["nomark"] += 1
                    if mark is not None:
                        rng_mark = None if greedy else _copy_rng_state()
                        # The round's tokens are noted once they are known.
                        _accept_fn(verify.hidden, draft_tokens, bs - 1, [],
                                   draft_sampler, token_dtype, **draft_kwargs)
                        _span("cm")
                        with mx.stream(generation_stream):
                            nxt_hidden = verify.hidden[:, bs - 1:bs, :]
                            if counted:
                                if stoch:
                                    ok = w_graph[0]
                                    nxt = mx.concatenate(
                                        [w_graph[1].astype(mx.int32),
                                         w_graph[2].astype(mx.int32)])
                                else:
                                    ok = w_graph[0][:bs - 1] == draft_row
                                    nxt = w_graph[0]
                                n_ok = mx.cumprod(ok.astype(mx.int32)).sum()
                                w_bonus = mx.take(nxt, n_ok)
                                counted = ((bs - 1) - n_ok, bs - 1)
                                # The row the bonus was drawn from, for a
                                # drafter that reads the target's hidden.
                                nxt_hidden = mx.take(verify.hidden,
                                                     n_ok.reshape(1), axis=1)
                            if _has_draft_hidden:
                                nxt_hidden = _draft_hidden_fn(nxt_hidden)
                        if nbs > 1 and (counted or _ASSUME_ACCEPT):
                            probe = {}
                            if counted and _ahead_draft:
                                if keep_late is not None:
                                    # This round's cut, which the plain
                                    # order reads before its next draft.
                                    # Its block ran ahead of the verify:
                                    # no wait on the verify.
                                    pred_cut[0] = max(1, int(keep_late.item()))
                                if pred_cut[0] is not None:
                                    # As the plain order drafts: the rows
                                    # the verify ahead of the cut is
                                    # expected to run, scored one past.
                                    nbs = _ahead_rows(nbs - 1) + 1
                                    probe = {"probe_next": True}
                            if _clear_held is not None and _behind_capped:
                                # The clear the last round booked, while the
                                # GPU runs the verify: the block's submit
                                # below waits for it in MLX's hold.
                                _run_held_clear(_clear_held)
                                _clear_held = None
                                _span("cl")
                            with _behind_submit():
                                pre = _draft_block(
                                    w_bonus, nxt_hidden, None, nbs,
                                    draft_sampler, token_dtype,
                                    **draft_kwargs, **_cut_kwargs,
                                    lazy_bonus=True, **probe,
                                    **({"counted": counted} if counted
                                       else {}))
                            _span("dr")
                    built = None
                    if (_VERIFY_PREBUILT and pre is not None and _ahead_ok
                            and drafter.row_cut_pending):
                        # This round's own cut, when its verify went ahead
                        # of it: read once the block has run, no later
                        # than the walk below.
                        if keep_late is not None:
                            pred_cut[0] = max(1, int(keep_late.item()))
                        whole = (_cut_whole if keep_late is None else
                                 pred_cut[0] >= bs - 1)
                        n_pre = _ahead_rows(int(pre.shape[1]))
                        pre_cut = (pre if n_pre >= int(pre.shape[1])
                                   else _cut_drafts(pre, n_pre))
                        if _is_paged_target:
                            _commit_paged(
                                prompt_cache,
                                stream=generation_stream,
                                committed_offset=kv_offset,
                            )
                            _prepare_paged_capacity(
                                prompt_cache,
                                max(int(pre_cut.shape[1]) + 1, 2),
                                stream=generation_stream,
                            )
                        base = (_cache_snapshot(prompt_cache)
                                if whole or _ahead >= 2 else None)
                        if base is not None:
                            with mx.stream(generation_stream):
                                first = w_bonus.reshape(1, 1).astype(
                                    token_dtype)
                            built = {}
                            if _keep_built is not None:
                                # The walk below takes one of the builds up
                                # in the next round: the model keeps the
                                # rows of each until then, for a drop of a
                                # held table at the step boundary between.
                                _keep_built(True)
                            try:
                                _pb_counts = (
                                    [bs - 1]
                                    if _is_paged_target and _VERIFY_PREBUILT >= 2
                                    else (
                                        _prebuilt_counts(bs, _VERIFY_PREBUILT)
                                        if counted
                                        else [bs - 1]
                                    )
                                )
                                with (
                                    _paged_no_grow(prompt_cache)
                                    if _is_paged_target
                                    else contextlib.nullcontext()
                                ):
                                    for c in _pb_counts:
                                        if c < bs - 1:
                                            with mx.stream(generation_stream):
                                                _rollback_fn(prompt_cache,
                                                             verify.gdn_states, c, bs)
                                            _span(f"rb{c}")
                                        if _hold_rows is not None and (
                                                c < bs - 1 or _PREBUILT_LATE_ROWS >= 2):
                                            _hold_rows(True)
                                            try:
                                                v_next = _build_verify(pre_cut, first)
                                            finally:
                                                _hold_rows(False)
                                        else:
                                            v_next = _build_verify(pre_cut, first)
                                        _span(f"pv{c}")
                                        built[c] = (_cache_snapshot(prompt_cache),
                                                    v_next)
                                        # A restore hands the snapshot's own
                                        # containers to the caches: taken again
                                        # for the next one.
                                        _cache_restore(base)
                                        base = _cache_snapshot(prompt_cache)
                            finally:
                                if _keep_built is not None:
                                    _keep_built(False)
                    if _clear_held is not None:
                        # The clear the last round booked, while the GPU runs
                        # what this round submitted.
                        _run_held_clear(_clear_held)
                        _clear_held = None
                        _span("cl")
                    mx.eval(*w_graph)                         # the one sync
                    _span("sy")
                    if _round_check is not None:
                        _round_check()
                    # Read from the evaluated block: a read of the cut view
                    # would be one more wait.
                    drf = draft_src.tolist()[0][:bs - 1]
                    if stoch:
                        accepted, new_tokens = _stoch_walk_finish(
                            w_graph, drf, max_tokens - emitted)
                    else:
                        tgt = w_graph[0].tolist()
                        accepted = _accepted_prefix(
                            [t == d for t, d in zip(tgt, drf)], bs - 1)
                        new_tokens = (drf[:accepted]
                                      + [tgt[accepted]])[:max_tokens - emitted]
                        _walk_stats["rounds"] += 1
                    assumed = False
                    if built is not None:
                        seen = _prebuilt_seen.setdefault(bs, {})
                        seen[accepted] = seen.get(accepted, 0) + 1
                        got = (built.get(accepted)
                               if len(new_tokens) == accepted + 1 else None)
                        if got is not None:
                            # The caches as that build left them, its
                            # rollback included.
                            _cache_restore(got[0])
                            pre_verify[0] = [
                                base, got[1], pre,
                                (verify.gdn_states, accepted, bs)
                                if accepted < bs - 1 else None, n_pre]
                        else:
                            _assume_stats["prebuilt_miss"] += 1
                        built = base = None
                    if mark is not None:
                        full = accepted == bs - 1 and len(new_tokens) == bs
                        hit = pre is not None and (full or bool(counted))
                        if hit and counted:
                            # The rows past the accepted ones leave the
                            # ring, and the target its rejected drafts.
                            mark = drafter.accept_trim(mark, bs - 1 - accepted)
                            if not full:
                                with mx.stream(generation_stream):
                                    nxt_hidden = verify.hidden[
                                        :, accepted:accepted + 1, :]
                                    if _has_draft_hidden:
                                        nxt_hidden = _draft_hidden_fn(nxt_hidden)
                                    if pre_verify[0] is None:
                                        # A verify built ahead for this
                                        # count rolled the caches back.
                                        _rollback_fn(prompt_cache,
                                                     verify.gdn_states,
                                                     accepted, bs)
                        if hit and not drafter.note_bonus(new_tokens):
                            # The commit stands; the block is drafted again
                            # from the known bonus.
                            _assume_stats["skip"] += 1
                            _drop_prebuilt(commit=False)
                            stoch_stash.clear()
                            drafter.discard_block()
                            if rng_mark is not None:
                                _restore_rng_state(rng_mark)
                            pre = _draft_block(
                                new_tokens[-1], nxt_hidden, None, nbs,
                                draft_sampler, token_dtype, **draft_kwargs,
                                **_cut_kwargs)
                        if hit:
                            _assume_stats["counted" if counted else "hit"] += 1
                            assumed = (mark, rng_mark, pre, nxt_hidden)
                        else:
                            _assume_stats["miss"] += 1
                            _drop_prebuilt(commit=False)
                            stoch_stash.clear()
                            drafter.discard_block()
                            if rng_mark is not None:
                                _restore_rng_state(rng_mark)
                            drafter.accept_undo(mark)
                elif stoch and copied:
                    # A copied token is a proposal with all its mass on
                    # that token (q = 1 there).
                    accepted, new_tokens = _stochastic_walk(
                        lm, verify, draft_tokens, sampler,
                        max_tokens - emitted, None, process=process,
                        **_drafter_typical_kw(drafter))
                elif stoch and len(stoch_stash) == draft_tokens.shape[1]:
                    accepted, new_tokens = _stochastic_walk(
                        lm, verify, draft_tokens, sampler,
                        max_tokens - emitted, list(stoch_stash),
                        process=process, cut=_take_cut(draft_kwargs),
                        ahead=_ahead_of(verify, draft_tokens),
                        **_drafter_typical_kw(drafter))
                elif assumed is None:
                    # Exact-match walk; also the per-round fallback when a drafter
                    # returns fewer drafts than it sampled (stash misaligned) --
                    # accepting a sampled draft iff it equals the target's own
                    # sample stays lossless, just lower-acceptance.
                    accepted, new_tokens = _coupled_walk(
                        lm, verify, draft_tokens, _walk_sampler,
                        max_tokens - emitted,
                        top2=(list(top2_stash) if top2_stash and not copied
                              else None),
                        pq=list(pq_stash) if pq_stash and not copied else None,
                        base_pos=emitted, process=process,
                        ahead=_ahead_of(verify, draft_tokens))
            if _round_check is not None:
                _round_check()
            if row_keep is not None and not gated:
                # Evaluated with the verify: no wait. The rows past the keep
                # read other experts, so nothing they decide is emitted.
                kept = int(row_keep.item())
                if accepted > kept:
                    accepted = kept
                    new_tokens = new_tokens[:kept + 1]
            if forced is not None or not assumed:
                # After an assumed accept that held, the stash is the next
                # block's.
                stoch_stash.clear()
            if keep_late is not None:
                # Evaluated with the block: no wait.
                pred_cut[0] = max(1, int(keep_late.item()))
                _cut_whole = pred_cut[0] >= bs - 1
                _last_cut = pred_cut[0]
                _assume_stats["ahead"] += 1
                _assume_stats["ahead_cut"] += not _cut_whole
            if top2_stash is not None:
                # Consumed; the accept hook below re-seeds entry 0 for the
                # next round. (A forced round drops the stale seed the same
                # way: no walk consumed it, and the accept re-deposits.)
                top2_stash.clear()
            if pq_stash is not None:
                pq_stash.clear()
            sampler_rng.target_sampled(sync_draft=True)
            if gated:
                # Counted apart: no draft was verified, and a zero-length
                # round would skew accept stats and adaptive block sizing.
                drafter.gated_rounds = getattr(drafter, "gated_rounds", 0) + 1
            elif copied:
                # The drafter's stats and block sizing stay its own.
                copier.record(bs - 1, accepted, time.perf_counter() - _t0)
            elif forced is None:
                # Forced rounds drafted nothing; recording them would skew
                # accept stats and the adaptive block sizing.
                _record_speculative_round(drafter, accepted, bs - 1)
                if copier is not None:
                    copier.drafted(accepted + 1, time.perf_counter() - _t0)
            if _TOKEN_TRACE and _round_log_state["path"]:
                _token_trace(lm, verify, draft_tokens, new_tokens, accepted,
                             bs, emitted)
            _t1 = time.perf_counter()
            if gate_cost is not None and forced is None and not copied:
                gate_cost.add(gated, _t1 - _t0)

            n_new = len(new_tokens)
            budget_left = max_tokens - emitted
            if n_new > budget_left:
                new_tokens = new_tokens[:budget_left]
                n_new = budget_left
            if row_procs is not None:
                # The whole round, before delivery: a preempt hands the
                # undelivered tail to the rebuilt loop as output.
                row_procs.commit(new_tokens)
            if round_lp is not None:
                round_lp[:] = (round_rl.entries([new_tokens])[0]
                               if round_rl is not None else [None] * n_new)
            if forced is None and assumed:
                # The commit and the next draft are already submitted.
                early = assumed[:2]
                pre_draft, hidden = assumed[2], assumed[3]
                b = new_tokens[-1]
                kv_offset += accepted + 1
                due = (emitted + n_new - _last_clear >= _CLEAR_TOKENS
                       and not _KEEP_BUFFERS)
                _clear_held = _book_clear(_clear_held, due)
                if due:
                    _last_clear = emitted + n_new
            elif (_early_ok and forced is None and not gated and not copied
                    and thinking_hook is None
                    and n_new == accepted + 1 and emitted + n_new < max_tokens):
                mark = drafter.accept_mark(accepted + 1)
                if mark is not None:
                    # The round's commit, as below the delivery, then the
                    # next draft. The target cache is not read again before
                    # the delivery ends.
                    rng_mark = None if greedy else _copy_rng_state()
                    sampler_rng.draft_call(
                        _accept_fn, verify.hidden, draft_tokens, accepted,
                        new_tokens, draft_sampler, token_dtype, **draft_kwargs)
                    with mx.stream(generation_stream):
                        hidden = verify.hidden[:, accepted:accepted + 1, :]
                        if _has_draft_hidden:
                            hidden = _draft_hidden_fn(hidden)
                        if accepted < bs - 1:
                            _rollback_fn(prompt_cache, verify.gdn_states,
                                         accepted, bs)
                    b = new_tokens[-1]
                    kv_offset += accepted + 1
                    due = (emitted + n_new - _last_clear >= _CLEAR_TOKENS
                           and not _KEEP_BUFFERS)
                    _clear_held = _book_clear(_clear_held, due)
                    if due:
                        _last_clear = emitted + n_new
                    left = max_tokens - (emitted + n_new) + 1
                    nbs = (min(block_total, left) if _prefer_fixed_bs
                           else _mtp_next_block_size(
                               drafter, block_total, configured_block_total, left))
                    if nbs > 1:
                        pre_draft = sampler_rng.draft_tokens(
                            _draft_block, b, hidden, None, nbs, draft_sampler,
                            token_dtype, **draft_kwargs, **_cut_kwargs)
                    early = (mark, rng_mark)
            if early is not None and early[1] is not None:
                left_rng = _copy_rng_state()
            if round_keys is not None:
                round_keys.give()
            delivered = 0
            try:
                for tok in new_tokens:
                    if round_pos is not None:
                        round_pos[:] = [delivered, n_new]
                    delivered += 1
                    if thinking_hook is not None:
                        thinking_hook.observe(tok)
                    yield tok
            except GeneratorExit:
                _drop_prebuilt(commit=False)
                if early is not None:
                    # The draft made ahead is dropped. Its draws are not
                    # given back: another request may have drawn since, and
                    # a rewind would hand it the same keys again.
                    pre_draft = None
                    stoch_stash.clear()
                    drop = getattr(drafter, "discard_block", None)
                    if callable(drop):
                        drop()
                capture = getattr(model, "_kq_preempt_capture", None)
                if capture is not None:
                    # Preempt close, not a stop: the round completed and
                    # verified, so the undelivered tail is real output.
                    # Hand it to the rebuilder instead of trimming it --
                    # a trim here loses one token per preempt, because the
                    # rebuild re-forwards the last DELIVERED token whose
                    # KV the trim left in the cache (duplicate position)
                    # and the first undelivered token never reaches the
                    # wire. Keep the accepts (normal round-end state);
                    # the bonus stays out of the cache as the rebuild's
                    # first input.
                    capture.extend(int(t) for t in new_tokens[delivered:])
                    capture_lp = getattr(model, "_kq_preempt_capture_lp", None)
                    if capture_lp is not None:
                        tail = (round_lp[delivered:] if round_lp is not None
                                else [])
                        capture_lp.extend(tail + [None] * (
                            n_new - delivered - len(tail)))
                    if early is None and _has_rollback and accepted < bs - 1:
                        with mx.stream(generation_stream):
                            _rollback_fn(prompt_cache, verify.gdn_states,
                                         accepted, bs)
                    _commit_paged(prompt_cache, stream=generation_stream)
                    slot = getattr(model, "_kq_preempt_handoff", None)
                    keeps_row = ((_mtp_width_cap(drafter, lm) == 1
                                  and _mixed_policy(drafter, lm, 1))
                                 or _row_handoff(drafter, lm))
                    handoff = (isinstance(slot, dict) and _has_accept
                               and n_new == accepted + 1
                               and not _needs_shared_kv and keeps_row)
                    if early is not None and not handoff:
                        drafter.accept_undo(early[0])
                    if (handoff and early is not None):
                        nxt = verify.hidden[:, accepted:accepted + 1, :]
                        slot["hidden"] = (_draft_hidden_fn(nxt)
                                          if _has_draft_hidden else nxt)
                        slot["drafter"] = drafter
                    elif (isinstance(slot, dict) and _has_accept
                            and n_new == accepted + 1
                            and not _needs_shared_kv and keeps_row):
                        # The rebuilt batch keeps this row speculating on
                        # the same drafter: commit the round into it as the
                        # loop would after delivery, and hand over the
                        # next round's draft hidden.
                        sampler_rng.draft_call(
                            _accept_fn, verify.hidden, draft_tokens,
                            accepted, new_tokens, draft_sampler,
                            token_dtype, **draft_kwargs)
                        nxt = verify.hidden[:, accepted:accepted + 1, :]
                        slot["hidden"] = (_draft_hidden_fn(nxt)
                                          if _has_draft_hidden else nxt)
                        slot["drafter"] = drafter
                    raise
                # Consumer stopped mid-round (EOS / stop string). Roll the target
                # cache back to the delivered tokens so the finish seam sees
                # KV consistent with what was consumed (APC retirement depends
                # on this; without it the final round leaves rejected drafts
                # and unconsumed accepts in the cache), and mirror it into the
                # drafter head so the two retire at one length.
                if early is None:
                    _finish_round(delivered)
                elif delivered < n_new:
                    # Stopped inside the block: the early commit took every
                    # row, the close takes the delivered ones.
                    drafter.accept_undo(early[0])
                    _finish_round(delivered, accepted + 1)
                else:
                    _commit_paged(prompt_cache, stream=generation_stream)
                if _round_log_state["path"]:
                    # The round a stop closed is a round of the log too.
                    _round_log_note(
                        f"st {_t0:.6f} {_td:.6f} {_tv:.6f} {_t1:.6f} "
                        f"{resource.getrusage(resource.RUSAGE_SELF).ru_majflt}")
                    if _spans:
                        _round_log_note("sp " + " ".join(_spans))
                        _spans.clear()
                    _round_log((_t1 - _t0) * 1e3,
                               (time.perf_counter() - _t1) * 1e3, 0.0,
                               accepted, bs, gap_ms=_gap, copied=0, rows=1)
                raise
            emitted += n_new
            if copier is not None:
                copier.extend(new_tokens)
            if emitted >= max_tokens:
                # Budget exhausted: the same finish-seam contract as the
                # mid-round close above.
                _drop_prebuilt(commit=False)
                _finish_round(delivered)
                if _round_log_state["path"]:
                    _round_log_note(
                        f"st {_t0:.6f} {_td:.6f} {_tv:.6f} {_t1:.6f} "
                        f"{resource.getrusage(resource.RUSAGE_SELF).ru_majflt}")
                    if _spans:
                        _round_log_note("sp " + " ".join(_spans))
                        _spans.clear()
                    _round_log((_t1 - _t0) * 1e3,
                               (time.perf_counter() - _t1) * 1e3, 0.0,
                               accepted, bs, gap_ms=_gap, copied=0, rows=1)
                return
            if round_keys is not None:
                round_keys.take(emitted)
            _t2 = time.perf_counter()

            # Stage stamps of the round the next row logs: start, verify
            # build start, verify submitted, walk read.
            if _round_log_state["path"]:
                # With the process's major faults so far: a page-in of the
                # mapped weights stalls a command buffer.
                _round_log_note(
                    f"st {_t0:.6f} {_td:.6f} {_tv:.6f} {_t1:.6f} "
                    f"{resource.getrusage(resource.RUSAGE_SELF).ru_majflt}")
                if _spans:
                    _round_log_note("sp " + " ".join(_spans))
                    _spans.clear()
                _mem_seen[0] = max(_mem_seen[0], mx.get_active_memory())
                _mem_seen[1] = max(_mem_seen[1], mx.get_cache_memory())
            if early is not None:
                if pre_verify[0] is None:
                    _commit_paged(prompt_cache, stream=generation_stream)
                _round_log((_t1 - _t0) * 1e3, (_t2 - _t1) * 1e3, 0.0,
                           accepted, bs, gap_ms=_gap, copied=0, rows=1)
                _prev_end = time.perf_counter()
                continue

            if _has_accept:
                sampler_rng.draft_call(_accept_fn, verify.hidden, draft_tokens,
                                       accepted, new_tokens, draft_sampler, token_dtype,
                                       **draft_kwargs)

            if _ONE_STREAM:
                with mx.stream(generation_stream):
                    hidden = verify.hidden[:, accepted:accepted + 1, :]
                    if _has_draft_hidden:
                        hidden = _draft_hidden_fn(hidden)
            else:
                hidden = (_draft_hidden_fn(verify.hidden[:, accepted:accepted + 1, :])
                          if _has_draft_hidden
                          else verify.hidden[:, accepted:accepted + 1, :])
            b = new_tokens[-1] if new_tokens else b
            if accepted < bs - 1 and _has_rollback:
                with mx.stream(generation_stream):
                    _rollback_fn(prompt_cache, verify.gdn_states, accepted, bs)
                if not _needs_shared_kv:
                    _commit_paged(prompt_cache, stream=generation_stream)
            if _needs_shared_kv:
                rejected = bs - (accepted + 1)
                kv_offset += accepted + 1
                if _is_paged_target or not verify.shared_kv_states:
                    if _is_paged_target:
                        # Commit first so expired front pages pop (and audit-fill)
                        # before re-reading the canonical trailing window K/V.
                        _commit_paged(prompt_cache, stream=generation_stream)
                    reread = _mtp_shared_kv_from_prompt_cache(lm, prompt_cache)
                    if reread:
                        next_shared_kv = reread
                    else:
                        next_shared_kv = _slice_shared_kv_after_reject(
                            verify.shared_kv_states,
                            rejected,
                            already_rolled_back=accepted < bs - 1 and _has_rollback,
                        )
                    verify.shared_kv_states = {}
                elif rejected > 0:
                    reread = _mtp_shared_kv_from_prompt_cache(lm, prompt_cache)
                    if reread:
                        next_shared_kv = reread
                    else:
                        next_shared_kv = _slice_shared_kv_after_reject(
                            verify.shared_kv_states, rejected)
                    verify.shared_kv_states = {}
                else:
                    next_shared_kv = verify.shared_kv_states
                drafter.set_shared_kv(next_shared_kv, kv_offset,
                                      position=_mtp_draft_position(kv_offset),
                                      kv_valid_len=kv_offset)
            else:
                kv_offset += accepted + 1
                if not (accepted < bs - 1 and _has_rollback):
                    _commit_paged(prompt_cache, stream=generation_stream)
            due = emitted - _last_clear >= _CLEAR_TOKENS and not _KEEP_BUFFERS
            _clear_held = _book_clear(_clear_held, due)
            if due:
                _last_clear = emitted
            _round_log((_t1 - _t0) * 1e3, (_t2 - _t1) * 1e3,
                       (time.perf_counter() - _t2) * 1e3, accepted, bs,
                       draft_ms=(_td - _t0) * 1e3 if _ROUND_PROFILE else None,
                       verify_ms=(_tv - _td) * 1e3 if _ROUND_PROFILE else None,
                       walk_ms=(_t1 - _tv) * 1e3 if _ROUND_PROFILE else None,
                       gap_ms=_gap, copied=len(copied),
                       rows=0 if forced is not None else 1)
            _prev_end = time.perf_counter()

    finally:
        _release_drafter_shared_kv(drafter)
        if round_keys is not None:
            round_keys.give()
        if _clear_held is not None:
            # Booked in the last round: no round came to run it.
            _run_held_clear(_clear_held)
        _drop_prebuilt()
        if _drop_heads is not None:
            _drop_heads()
        if _accept_ahead is not None:
            _ahead_drop()
        _walk_report()
        if _assume_ok or _ahead_ok:
            _round_log_note("assume " + " ".join(
                f"{k}={v}" for k, v in _assume_stats.items()))
        if _round_log_state["path"]:
            import mlx_kquant as _kq

            # Largest active and allocator cache bytes read at a round's
            # end in this session (what the round order's levers hold shows
            # here, not in the request's peak, which the prefill sets).
            _round_log_note("mem active_max=%d cache_max=%d" % tuple(_mem_seen))

            _rows_stats = getattr(_kq, "file_rows_cache_stats", None)
            if _rows_stats is not None:
                # Table row cache of kq (KQ_FILE_ROWS_CACHE), process totals.
                _round_log_note("rows cache hits=%d misses=%d bytes=%d"
                                % tuple(_rows_stats()))
        if copier is not None and copier.rounds:
            _round_log_note(
                f"context copy rounds={copier.rounds} "
                f"copied={copier.copied} accepted={copier.accepted}")


def _release_drafter_shared_kv(drafter) -> None:
    rel = getattr(drafter, "release_shared_kv", None)
    if callable(rel):
        rel()


def _set_deferred_retire(prompt_cache, flag: bool) -> None:
    if prompt_cache:
        try:
            setattr(prompt_cache[0], "_kq_deferred_retire", flag)
        except Exception:  # noqa: S110 - non-extensible test stub
            pass


def _reserve_prompt_kv(caches, more: int) -> None:
    """Give each cache room for ``more`` further tokens in one allocation.
    Without it a KVCache regrows on every prefill chunk: the whole KV is
    copied and the old buffer freed each time, and at depth the freed
    buffers stay in the footprint until the driver reclaims them. Only the
    plain classes: subclasses keep side arrays that grow on their own."""
    from gmlx.cache.kv_cache import QuantizedKVCache, is_plain_kv_cache

    for c in caches or ():
        if ((is_plain_kv_cache(c) or type(c) is QuantizedKVCache)
                and isinstance(c.offset, int)):
            c.prefix_cache_reserve(c.offset + more)


def stream_speculative(
    model,
    drafter,
    prompt: mx.array,
    *,
    prompt_cache: list,
    max_tokens: int = 256,
    sampler: Callable[[mx.array], mx.array] | None = None,
    draft_block_size: int | None = None,
    prefill_chunk: int = _PREFILL_CHUNK,
    thinking_hook=None,
    logits_processors=None,
    prompt_rows=None,
) -> Iterator[int]:
    """Yield generated token ids one at a time.

    sampler is None for greedy (argmax throughout, no RNG coupling) or a callable
    logprobs[B, V] -> token[B] for temperature sampling. thinking_hook arms the
    ^T finish-thinking key (see _owned_decode_rounds). logits_processors are
    mlx-lm (tokens, logits) processors; as in mlx-lm's generate_step, their
    context is the last prompt token plus the generated tokens.
    prompt_rows are the target's input rows for ``prompt`` when they are
    not its token embeddings (audio): an array, or rows read as one
    (``[:, :n]`` builds the next n, ``[:, n:]`` moves past them). The
    drafter still seeds from the token ids.
    """
    lm = model.language_model if hasattr(model, "language_model") else model
    if not hasattr(lm, "rollback_speculative_cache"):
        raise RuntimeError(
            "MTP speculative decoding requires the target to expose "
            "rollback_speculative_cache")
    greedy = sampler is None

    if prompt.ndim == 1:
        prompt = prompt[None]
    n = int(prompt.shape[1])

    # Chunk through all prompt tokens, retaining each chunk's pre-norm hidden, so
    # the native MTP head can teacher-force the whole prompt into its own KV. This
    # matches llama.cpp's draft-mtp, whose process() hook fires on every prefill
    # ubatch and teacher-forces the full shifted prompt into the MTP draft KV
    # (common/speculative.cpp). Truncating the capture to the last token starved
    # the head of prompt context at depth (d4096/d16384) and eroded acceptance;
    # full prompt context recovers it (measured +0.2-0.4 mean-accepted on
    # Qwen3.6-27B). The full prompt seeds the head; the retained hidden is the
    # target signal it teacher-forces against.
    hiddens = []
    # Shared-KV drafters read only the last position; retaining every chunk's
    # hidden is required only when the drafter teacher-forces its own KV from
    # the full prompt (see the note above).
    keep_all_hiddens = callable(
        getattr(drafter, "prefill_from_target_hidden", None))
    # Window-limited heads (deepseek_v4: sliding_window=128, relative RoPE)
    # can't use context beyond hidden_capture_limit trailing positions, so
    # cap the retained capture -- V4's raw 4D hidden is 32 KB/token, and an
    # uncapped 32k-prompt capture would pin ~1 GB for a 128-token window.
    capture_limit = (getattr(drafter, "hidden_capture_limit", None)
                     if keep_all_hiddens else None)
    # Recurrent-state targets (nemotron_h) opt into the mlx-lm prefill
    # split - chunk n-1 tokens, step the last at T=1 - so the state matches
    # plain decode bit-for-bit (lossless gate).
    split_last = bool(getattr(lm, "prefill_split_last", False)) and n > 1
    body = n - 1 if split_last else n
    # Seed streaming (CLI twin of the engine's serve-side streaming):
    # eligible full-context heads teacher-force each prefill chunk into a
    # local seed KV as it retires; the shifted tokens for a body chunk are
    # all known prompt tokens. The final chunk's hidden is always retained
    # as the residual for the decode-entry seed.
    seed_kv = None
    seed_len = 0
    if (os.environ.get("GMLX_MTP_SEED_STREAM", "1") != "0"
            and callable(getattr(drafter, "seed_chunk", None))
            and getattr(drafter, "hidden_capture_limit", None) is None
            and int(prompt.shape[0]) == 1):
        try:
            drafter.bind(model)
            seed_kv = drafter.make_cache()
        except Exception:
            _log.warning("seed streaming unavailable; deferred seed",
                         exc_info=True)
            seed_kv = None
    seed_active = seed_kv is not None
    i = 0
    from gmlx.gen import prefill_tail as _prefill_tail
    from gmlx.stream.table_readahead import plan_rows_ahead

    if (
        _prefill_tail.tail_model(model)
        and isinstance(capture_limit, int)
        and capture_limit > 0
        and int(prompt.shape[0]) == 1
        and prompt_cache
    ):
        _prefill_tail.arm_prefill_tail(
            prompt_cache, n, keep=int(capture_limit) + 1
        )

    with mx.stream(generation_stream):
        while i < body:
            take = min(prefill_chunk, body - i)
            last = (i + take >= n)
            plan_rows_ahead(lm, prompt[:, i:], take, prefill_chunk,
                            keep=n - body)
            rows = {}
            if prompt_rows is not None:
                rows = {"inputs_embeds": prompt_rows[:, :take]}
                prompt_rows = prompt_rows[:, take:]
            out = lm(prompt[:, i:i + take], cache=prompt_cache,
                     return_hidden=True, return_shared_kv=last, **rows)
            ch = out.hidden_states[-1]
            streamed = False
            if seed_active and i + take < n:
                try:
                    drafter.seed_chunk(prompt[:, i + 1:i + take + 1],
                                       ch, seed_kv)
                    seed_len += take
                    streamed = True
                except Exception:
                    _log.warning("seed streaming failed at column %d; "
                                 "deferred seed for the remainder", i,
                                 exc_info=True)
                    seed_active = False
            if keep_all_hiddens:
                if not streamed:
                    hiddens.append(ch)
                    if capture_limit:
                        total = sum(int(h.shape[1]) for h in hiddens)
                        if total > capture_limit:
                            merged = (hiddens[0] if len(hiddens) == 1
                                      else mx.concatenate(hiddens, axis=1))
                            hiddens = [merged[:, -capture_limit:]]
            else:
                hiddens = [ch]
            i += take
            if not last:
                if i == take:
                    _reserve_prompt_kv(prompt_cache, n - i)
                    _reserve_prompt_kv(seed_kv, n - i)
                _eval_targets = [
                    c.lazy_arrays()
                    if callable(getattr(c, "lazy_arrays", None))
                    else (
                        c.pool_eval_arrays()
                        if getattr(c, "is_pooled", False)
                        else c.state
                    )
                    for c in prompt_cache
                ] + [ch]
                if streamed:
                    _eval_targets.extend(
                        c.lazy_arrays()
                        if callable(getattr(c, "lazy_arrays", None))
                        else (
                            c.pool_eval_arrays()
                            if getattr(c, "is_pooled", False)
                            else c.state
                        )
                        for c in seed_kv
                    )
                mx.eval(_eval_targets)
                del _eval_targets
                mx.clear_cache()
        if split_last:
            rows = ({} if prompt_rows is None
                    else {"inputs_embeds": prompt_rows[:, :1]})
            out = lm(prompt[:, n - 1:], cache=prompt_cache,
                     return_hidden=True, return_shared_kv=True, **rows)
            if keep_all_hiddens:
                hiddens.append(out.hidden_states[-1])
                if capture_limit:
                    total = sum(int(h.shape[1]) for h in hiddens)
                    if total > capture_limit:
                        merged = (hiddens[0] if len(hiddens) == 1
                                  else mx.concatenate(hiddens, axis=1))
                        hiddens = [merged[:, -capture_limit:]]
            else:
                hiddens = [out.hidden_states[-1]]
        first_logits = out.logits[:, -1, :]
        row_procs = None
        if logits_processors:
            row_procs = SpecRowProcessors.from_processors(
                logits_processors, prompt[0, -1:].tolist())
        if row_procs is not None:
            plan = row_procs.plan([])
            if plan is not None:
                first_logits = row_procs.apply(first_logits, plan)
        first = (mx.argmax(first_logits, axis=-1) if greedy
                 else sampler(first_logits - mx.logsumexp(
                     first_logits, axis=-1, keepdims=True)))
    hidden = hiddens[0] if len(hiddens) == 1 else mx.concatenate(hiddens, axis=1)
    shared_kv = out.shared_kv_states
    # Hashed on the host while the GPU finishes the prefill.
    copy_index = (PromptIndex(prompt[0]) if context_copy_enabled(drafter)
                  else None)
    b = int(first.item())
    # out holds the last chunk's full logits and first_logits is a view of
    # them. The decode rounds read neither, so release them here.
    del out, first_logits
    if thinking_hook is not None:
        # A budget the prompt already spent starts the close here.
        forced = thinking_hook.take_first()
        if forced is not None:
            b = int(forced)
    if row_procs is not None:
        row_procs.start(b)

    _buffer_mtp_target_cache(prompt_cache, drafter, draft_block_size)
    if thinking_hook is not None:
        thinking_hook.observe(b)
    yield b
    if max_tokens <= 1:
        return

    yield from _owned_decode_rounds(
        model, drafter, lm, prompt_cache,
        hidden=hidden, b=b, shared_kv=shared_kv, seed_tokens=prompt,
        emitted=1, max_tokens=max_tokens, sampler=sampler,
        draft_block_size=draft_block_size,
        seed_stream=({"kv": seed_kv, "len": seed_len} if seed_len else None),
        thinking_hook=thinking_hook, row_procs=row_procs,
        copy_prompt=copy_index)


def owned_server_rounds(
    model,
    drafter,
    prompt_cache: list,
    hidden: mx.array,
    *,
    first_bonus,
    max_tokens: int,
    sampler: Callable[[mx.array], mx.array] | None,
    shared_kv_states,
    prompt_tokens,
    draft_block_size: int | None = None,
    greedy_sampling: bool = False,
    stop_check: Callable[[int, int], bool] | None = None,
    eos_token_ids: set | None = None,
    rope_deltas: mx.array | None = None,
    row_settings=None,
    default_row=None,
    logprobs_cap: int = 0,
    row_uids: list | None = None,
    **_extra,
) -> Iterator[tuple]:
    """Decode-only owned MTP round for the serve path (batch size 1).

    Matches mlx-vlm's run_speculative_server_rounds contract: the server has
    already prefilled prompt_cache and emitted first_bonus, and passes the
    captured full-prompt hidden, the prefill shared_kv_states, and the prompt
    tokens (the head seed). Yields (per-row [tok], round metadata), and the
    bonus is never re-yielded. The metadata's round_pos and round_len let
    the engine take a round's tokens in one tick, as the batched rounds do,
    instead of running a full engine tick per token. Routes through the
    OWNED decode loop, not mlx-vlm's _mtp_rounds, so the serve path is the
    same engine the CLI uses and is batching-ready.

    ``row_settings`` (uid -> RowSettings) gives the row its own sampler,
    seed and logprob settings; the metadata then carries ``logprobs``, one
    LogprobEntry or None per row. Without it the loop uses ``sampler`` and
    ``greedy_sampling`` (the CLI path).
    """
    lm = model.language_model if hasattr(model, "language_model") else model
    b = (int(first_bonus.reshape(-1).item())
         if isinstance(first_bonus, mx.array) else int(first_bonus))
    # Pop the retirement context before buffering: _buffer_mtp_target_cache
    # replaces rotating entries with BufferedRotatingKVCache objects, and the
    # stash attr dies with the swapped-out entry (gemma-4's first layer is
    # rotating). A generator local is immune to cache-entry swaps.
    _pre_stamp[0] = time.perf_counter()
    _pre_parts.clear()
    retire_ctx = _pop_retire_ctx(prompt_cache)
    drafter_warm = _pop_drafter_warm(prompt_cache)
    seed_stream = _pop_seed_stream(prompt_cache)
    thinking_hook = _pop_thinking_hook(prompt_cache)
    row_procs = (_pop_row_procs(prompt_cache) or [None])[0]
    copy_prompt = _pop_copy_prompt(prompt_cache)
    sidecar_ctx = None
    if retire_ctx is not None:
        sidecar_ctx = {
            "full_ids": retire_ctx["full_ids"],
            "extra_hash": as_salt(retire_ctx.get("extra_hash", 0)),
            "checkpoint_len": _sidecar_boundary(retire_ctx),
            "manager": getattr(model, "_kq_apc_manager", None),
            # Live reference: the ckpt sidecar key set is derived at
            # consumption time from the target's landed stores -- the
            # p=N store below runs after this ctx is built, so a frozen
            # copy would miss it and orphan the full-prompt key.
            "mode": retire_ctx.get("mode"),
            "apc_meta": retire_ctx.get("apc_meta"),
        }
        if retire_ctx.get("mode") == "ckpt":
            _ckpt_post_prefill(model, prompt_cache, retire_ctx)
    _pre_part("ckpt")
    if thinking_hook is not None:
        # The server emitted the first bonus before these rounds; the hook
        # still has to see it (it may be a thinking marker).
        thinking_hook.observe(b)
    if row_procs is not None:
        row_procs.start(b)
    _buffer_mtp_target_cache(prompt_cache, drafter, draft_block_size)
    _pre_part("buffer")
    eff_sampler = None if greedy_sampling else sampler
    round_lp = None
    lp_k = 0
    seeded = None
    if row_settings is not None:
        # The row's own settings, never the generator's first request.
        uid = (getattr(model, "_kq_row_uids", None) or row_uids or [None])[0]
        rs = (row_settings.get(uid) if uid is not None else None) or default_row
        if rs is not None:
            eff_sampler = rs.sampler
            if rs.logprobs:
                round_lp = []
                lp_k = int(logprobs_cap or 0) if rs.top_k > 0 else 0
            if eff_sampler is not None and rs.seed is not None and isinstance(
                    getattr(eff_sampler, "_kq_row_seeds", None), dict):
                # The instance is this row's own: its keyed draws read the
                # row's seed through _seeded_target_draw.
                seeded = (eff_sampler, getattr(eff_sampler, "_kq_rows", None))
                eff_sampler._kq_rows = [uid]
    generated = [b]
    pos = [0, 1]
    rounds = _owned_decode_rounds(
        model, drafter, lm, prompt_cache,
        hidden=hidden, b=b, shared_kv=shared_kv_states,
        seed_tokens=prompt_tokens, emitted=1, max_tokens=max_tokens,
        sampler=eff_sampler, draft_block_size=draft_block_size,
        drafter_warm=drafter_warm, sidecar_ctx=sidecar_ctx,
        seed_stream=seed_stream, thinking_hook=thinking_hook, round_pos=pos,
        row_procs=row_procs, copy_prompt=copy_prompt,
        rope_deltas=_row_deltas(rope_deltas, 1),
        round_lp=round_lp, lp_k=lp_k)
    from gmlx.serve import cb_phase
    # The rounds' caps hold only while this generator runs, on the thread
    # running it, and drop at each yield: an abandoned generator is
    # finalized on whatever thread collects it, and the engine thread's
    # plain decode must not keep them.
    cb_phase.spec_rounds(True, model)
    spec_on = True
    last = False
    try:
        for tok in rounds:
            generated.append(tok)
            if retire_ctx is not None and retire_ctx.get("mode") == "ckpt":
                from gmlx.cache.snapshot import decode_ckpt_tick
                # generated[-1] is the just-emitted token not yet forwarded into
                # prompt_cache; passing generated[:-1] prevents capturing an
                # unrolled-back rejected draft slot before rounds closes/rolls back.
                decode_ckpt_tick(retire_ctx, prompt_cache, generated[:-1])
            # Finish eagerly on the token that ends the request: the server
            # abandons finished generators (close fires only at GC, often
            # after the next request has prefilled), so (a) a deferred
            # retirement would store after the follow-up turn's cache lookup
            # and miss it, and (b) this frame stays suspended at the final
            # yield -- at 32k depth the request KV + captured hidden held in
            # its locals is ~1.6 GB pinned until process exit. Close the
            # round loop first (its mid-round rollback trims the target
            # cache to the delivered tokens), retire, then drop every heavy
            # local so the abandoned frame pins nothing.
            if ((eos_token_ids is not None and tok in eos_token_ids)
                    or (stop_check is not None and stop_check(0, tok))
                    or len(generated) >= max_tokens):
                queue = step_end_queue() if _RETIRE_AFTER_FINAL else None
                if (queue is not None
                        and not getattr(drafter, "_kq_head_covered", False)):
                    # The token goes out first; the serve step runs the
                    # close and the store once its responses are queued,
                    # on the same worker turn. Outside a serve step nothing
                    # would run them, and a drafter that stores its own KV
                    # beside the prompt cache is reset by the step's
                    # release first: they run here.
                    _set_deferred_retire(prompt_cache, True)
                    queue.append(functools.partial(
                        _close_and_retire, rounds, model, prompt_cache,
                        list(generated), retire_ctx, drafter, sidecar_ctx))
                    last = True
                else:
                    _close_and_retire(rounds, model, prompt_cache, generated,
                                      retire_ctx, drafter, sidecar_ctx)
                retire_ctx = None
                rounds = None
                prompt_cache = hidden = shared_kv_states = None
                drafter_warm = first_bonus = prompt_tokens = copy_prompt = None
                sidecar_ctx = None
            # A deferred close leaves the round open: the tick ends here.
            meta = {"round_pos": pos[0],
                    "round_len": pos[0] + 1 if last else pos[1]}
            if round_lp is not None:
                meta["logprobs"] = [round_lp[pos[0]] if pos[0] < len(round_lp)
                                    else None]
            cb_phase.spec_rounds(False, model)
            spec_on = False
            yield [tok], meta
            if last:
                return
            cb_phase.spec_rounds(True, model)
            spec_on = True
    finally:
        if seeded is not None:
            seeded[0]._kq_rows = seeded[1]
        # Non-terminal finishes (client disconnect mid-stream): close the
        # round loop first -- its mid-round-close rollback must trim the
        # target cache before the retirement snapshot reads it (implicit
        # close would only fire at frame teardown, after this finally).
        # The terminal-token path above already closed, retired, and nulled
        # the locals, so this can't double-store. See _retire_b1.
        if spec_on:
            cb_phase.spec_rounds(False, model)
        if rounds is not None:
            rounds.close()
        preempting = getattr(model, "_kq_preempt_capture", None) is not None
        if retire_ctx is not None and preempting:
            # Preempt close: the cache keeps the captured round tail past
            # `generated`, so a snapshot here would disagree with the
            # delivered stream. The rebuilt row drops retirement by design.
            snaps = retire_ctx.get("snaps") if isinstance(retire_ctx, dict) else None
            if snaps:
                from gmlx.cache.snapshot import release_decode_snaps

                release_decode_snaps(snaps)
            retire_ctx = None
        if retire_ctx is not None:
            _retire_b1(model, prompt_cache, generated, retire_ctx,
                       drafter=drafter, sidecar_ctx=sidecar_ctx)
            retire_ctx = None
        if not preempting and prompt_cache is not None:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(prompt_cache)
        # Always-on per-request acceptance summary: the aggregate record a
        # serve run keeps by default (GMLX_ROUND_LOG for per-round detail).
        al = list(getattr(drafter, "accept_lens", None) or ())
        if al:
            dl = list(getattr(drafter, "draft_lens", None) or ())
            drafted = sum(dl) if len(dl) == len(al) else 0
            rate = f" rate={sum(al) / drafted:.3f}" if drafted else ""
            print(f"[spec] rounds={len(al)} drafted={drafted} "
                  f"accepted={sum(al):g}{rate}", file=sys.stderr, flush=True)


def _sidecar_boundary(retire_ctx: dict) -> int:
    """Sidecar boundary key: the last ckpt boundary that actually stored
    (never the advancing cursor); exact mode keeps the frozen value."""
    if retire_ctx.get("mode") == "ckpt":
        return int((retire_ctx.get("apc_meta") or {})
                   .get("ckpt_last_stored", 0) or 0)
    return int(retire_ctx.get("checkpoint_len", 0) or 0)


def _ckpt_post_prefill(model, prompt_cache: list, retire_ctx: dict) -> None:
    """Full-prompt checkpoint-tier store, replacing the stock post-prefill
    exact store that ckpt arming suppresses.

    Runs once at rounds entry, before the target cache is buffered: the
    first token is already out, so the store cost (only-new blocks plus the
    recurrent-state sidecar) lands on the gap before the second token, the
    same place the drafter prefill already sits. This is the key a
    continuation turn hits when no retirement happened. A rotating layer
    below its window stores the block-grid prefix (grid_truncate), or
    with recurrent state the whole prompt with a rot tail, since the
    retirement store cannot snapshot the buffered rotating caches the
    rounds leave behind. Best-effort; never raises.
    """
    try:
        manager = getattr(model, "_kq_apc_manager", None)
        if manager is None:
            return
        from gmlx.cache.snapshot import (
            ckpt_full_store_redundant,
            ckpt_replay_stands_in,
            ckpt_store,
        )
        meta = retire_ctx.get("apc_meta")
        extra_hash = as_salt(retire_ctx.get("extra_hash", 0))
        if ckpt_replay_stands_in(manager, retire_ctx["full_ids"], prompt_cache,
                                 extra_hash=extra_hash,
                                 keep=(meta or {}).get("ckpt_p_stable"),
                                 beside_turn=ckpt_full_store_redundant(meta)):
            return
        if ckpt_full_store_redundant(meta):
            _log.info("APC ckpt post-prefill store skipped: render-stable "
                      "boundary landed")
            return
        # The first token is out: the last chunk's clear runs before the
        # store copies the prompt's KV, not at the first round's end.
        deferred_clear.run()
        stored = ckpt_store(manager, retire_ctx["full_ids"], prompt_cache,
                            extra_hash=extra_hash,
                            grid_truncate=True,
                            keep=(meta or {}).get("ckpt_p_stable"))
        if stored and meta is not None:
            meta.setdefault("ckpt_stored_boundaries", []).append(stored)
    except Exception:
        _log.warning("APC ckpt post-prefill failed; continuing",
                     exc_info=True)


def _sidecar_post_prefill(drafter, sidecar_ctx: dict | None) -> None:
    """Store the freshly seeded head KV under the target's post-prefill keys.

    Runs right after the drafter prefill. Only a faithful head may be stored:
    its KV must cover every prompt position (cold full-hidden prefill, or a
    sidecar warm start plus the suffix) -- a head seeded from suffix-only
    hidden has its rows at the wrong positions and would poison future turns
    if stored under a full-prefix key. The coverage verdict is also recorded
    on the drafter for the retirement-time sidecar store. The key set mirrors
    the target's landed stores (ckpt: landed turn boundaries, the deepest
    landed prefill boundary, and the full prompt iff its store landed;
    exact: the guard-trimmed checkpoint length plus the full prompt) so
    every key pairs with a target record a future lookup can adopt.
    Best-effort; never raises.
    """
    # Reset the coverage verdict and request nonce unconditionally: a stale
    # nonce from an earlier request would let that request's lazy retirement
    # export this request's head KV under the old key (silent poison).
    if drafter is not None:
        try:
            drafter._kq_head_covered = False
            drafter._kq_head_request = None
        except Exception:  # noqa: S110 - slotted/frozen drafter forbids ad-hoc attrs
            pass
    if sidecar_ctx is None or _SIDECAR_DISABLED:
        return
    if not getattr(drafter, "supports_kv_sidecar", False):
        return
    try:
        full_ids = sidecar_ctx["full_ids"]
        n = len(full_ids)
        caches = drafter.export_kv()
        if not caches:
            return
        offset = min(int(getattr(c, "offset", 0) or 0) for c in caches)
        if offset != n:
            _log.debug(
                "sidecar post-prefill skipped: head offset %d != prompt %d",
                offset, n)
            return
        drafter._kq_head_covered = True
        # Identity nonce: retirement only stores the sidecar if the drafter
        # still belongs to this request (the server drops finished
        # generators lazily, so a deferred retire can observe a drafter
        # reseeded by a later request).
        drafter._kq_head_request = sidecar_ctx
        manager = sidecar_ctx.get("manager")
        if manager is None:
            return
        from gmlx.cache.snapshot import drafter_sidecar_store
        extra_hash = as_salt(sidecar_ctx.get("extra_hash", 0))
        if sidecar_ctx.get("mode") == "ckpt":
            # One sidecar key per adoptable target record, derived from
            # the live meta (never recomputing a store decision): every
            # landed turn boundary, the deepest landed prefill boundary,
            # plus the full prompt iff the p=N store landed. Turn 2
            # adopts the target at p_stable and the sidecar lookup
            # demands an exact-length entry there -- keying only the
            # deepest boundary (N-1) would hand turn 2 a warm target
            # and a cold drafter head.
            meta = sidecar_ctx.get("apc_meta") or {}
            stored = meta.get("ckpt_stored_boundaries") or ()
            keys = []
            for b in meta.get("ckpt_p_stable_bounds") or ():
                if b in stored and 0 < b <= n and b not in keys:
                    keys.append(b)
            # The record a next turn restores: the deepest landed at or
            # below p_stable, turn record or not.
            ps = meta.get("ckpt_p_stable")
            below = [b for b in stored if ps is not None and b <= ps]
            if below and 0 < max(below) <= n and max(below) not in keys:
                keys.append(max(below))
            boundary = int(meta.get("ckpt_last_stored", 0) or 0)
            if 0 < boundary <= n and boundary not in keys:
                keys.append(boundary)
            if n not in keys and n in stored:
                keys.append(n)
        else:
            checkpoint_len = int(sidecar_ctx.get("checkpoint_len", 0) or 0)
            keys = [checkpoint_len] if 0 < checkpoint_len <= n else []
            if n not in keys:
                keys.append(n)
        stored = []
        for k in keys:
            if drafter_sidecar_store(manager, drafter, full_ids, k,
                                     extra_hash):
                stored.append(k)
        if stored:
            _log.info("APC sidecar store: tokens=%s", stored)
    except Exception:
        _log.warning("APC sidecar post-prefill failed; continuing",
                     exc_info=True)


def _pop_drafter_warm(prompt_cache: list) -> list | None:
    """Detach the restored drafter-KV sidecar from the prompt cache.

    Stashed by the prefill's L1 lookup on the request's first cache entry
    (same request-scoped discipline as the retirement context; a model-level
    stash races with the next request's prefill). Popped before buffering
    can swap the entry out from under the attr.
    """
    if not prompt_cache:
        return None
    warm = getattr(prompt_cache[0], "_kq_apc_drafter_warm", None)
    if warm is not None:
        try:
            prompt_cache[0]._kq_apc_drafter_warm = None
        except AttributeError:
            pass  # slotted/frozen cache forbids ad-hoc attrs
    return warm


def _pop_seed_stream(prompt_cache: list) -> dict | None:
    """Detach the streamed-seed context ({"kv", "len", ...}) stashed by the
    prefill's seed streaming (mtp_prefill._mtp_seed_stream_init) on the request's
    first cache entry. Same request-scoped discipline and pop-before-buffer
    timing as the drafter warm sidecar above."""
    if not prompt_cache:
        return None
    ctx = getattr(prompt_cache[0], "_kq_seed_stream", None)
    if ctx is not None:
        try:
            prompt_cache[0]._kq_seed_stream = None
        except AttributeError:
            pass  # slotted/frozen cache forbids ad-hoc attrs
    return ctx


def _pop_thinking_hook(prompt_cache: list):
    """Detach the request-scoped thinking-budget hook (MTPFinishThinking)
    from the prompt cache.

    The serve transport stashes it on the request's first cache entry (same
    request-scoped discipline as the retirement context; a model-level stash
    races across request threads). Popped once, before buffering can swap
    cache entries out from under the attr.
    """
    if not prompt_cache:
        return None
    hook = getattr(prompt_cache[0], "_kq_mtp_thinking_hook", None)
    if hook is not None:
        try:
            delattr(prompt_cache[0], "_kq_mtp_thinking_hook")
        except AttributeError:
            pass
    return hook


def _pop_copy_prompt(prompt_cache: list):
    """Detach the PromptIndex of the request's full prompt that the serve
    transport stashes on the first cache entry for context copy
    (patches.context_copy)."""
    if not prompt_cache:
        return None
    ids = getattr(prompt_cache[0], "_kq_copy_prompt", None)
    if ids is not None:
        try:
            delattr(prompt_cache[0], "_kq_copy_prompt")
        except AttributeError:
            pass
    return ids


def _pop_row_procs(prompt_cache: list) -> list | None:
    """Detach the per-row SpecRowProcessors list the serve transport
    stashes on the first cache entry (see patches.spec_processors). Popped
    before buffering, like the thinking hook."""
    if not prompt_cache:
        return None
    rows = getattr(prompt_cache[0], "_kq_spec_row_procs", None)
    if rows is not None:
        try:
            delattr(prompt_cache[0], "_kq_spec_row_procs")
        except AttributeError:
            pass
    return rows


def _pop_retire_ctx(prompt_cache: list) -> dict | None:
    """Detach the request-scoped retirement context from the prompt cache.

    The prefill stashes it on the request's first cache entry (request-scoped;
    a model-level stash races with the next request's prefill because the
    server closes finished generators lazily). Popped once, before any code
    can swap cache entries out from under the attr.
    """
    if not prompt_cache:
        return None
    retire = getattr(prompt_cache[0], "_kq_apc_retire", None)
    if retire is not None:
        try:
            prompt_cache[0]._kq_apc_retire = None
        except AttributeError:
            pass  # slotted/frozen cache forbids ad-hoc attrs
    return retire


# GMLX_SPEC_RETIRE_AFTER_FINAL (on; 0 off): a B=1 request's last token is
# yielded before the round loop is closed and its KV retired into the prompt
# cache; both then run at the end of the serve step (run_step_end), once the
# token's response is queued. Off: they run before the last token is yielded.
_RETIRE_AFTER_FINAL = env_bool("GMLX_SPEC_RETIRE_AFTER_FINAL", True)

# Work the running serve step leaves for after its responses are queued,
# per thread (begin_step, step_end_queue, run_step_end).
_step_end = threading.local()


def begin_step() -> None:
    _step_end.jobs = []


def step_end_queue() -> list | None:
    """The calling thread's queue for the end of the serve step it runs,
    or None outside one. A queued job runs before the worker forwards
    anything else."""
    return getattr(_step_end, "jobs", None)


def run_step_end(yielded: bool = False) -> None:
    """Run the jobs the current serve step queued. ``yielded``: the step
    already slept for a first token it queued (GMLX_SERVE_FIRST_YIELD_US),
    so a job need not yield again (step_end_yielded). Never raises."""
    jobs, _step_end.jobs = getattr(_step_end, "jobs", None), None
    _step_end.yielded = yielded
    try:
        for job in jobs or ():
            try:
                job()
            except Exception:  # noqa: BLE001
                _log.exception("step end job failed")
    finally:
        _step_end.yielded = False


def step_end_yielded() -> bool:
    """True inside run_step_end when the step already yielded the GIL to
    the thread that sends its responses."""
    return getattr(_step_end, "yielded", False)

# GMLX_SPEC_STORE_WHEN_IDLE (on; 0 off), with GMLX_SPEC_RETIRE_AFTER_FINAL on:
# the store of a request's retire is held, so a request that arrives
# meanwhile starts without waiting for it. The serve worker that held it
# runs it once idle for the grace with nothing arriving, one step after
# every active row's first token, before admitting a request that
# continues the stored sequence, and at shutdown. A store whose cache
# would hold more than _HOLD_SHARE of free RAM runs at once, and the
# governor drops held ones.
_STORE_WHEN_IDLE = env_bool("GMLX_SPEC_STORE_WHEN_IDLE", True)
_HOLD_SHARE = 0.05
_held_stores: list = []
_held_lock = threading.Lock()


def held_store_grace_s() -> float:
    """How long an idle worker waits for a request before it runs held
    stores."""
    return max(0.0, env_float("GMLX_SPEC_STORE_IDLE_MS", 5.0)) / 1e3


def _owner():
    """The worker a store held now belongs to: the calling thread, the
    engine worker that runs the request and owns its model's prompt cache."""
    return threading.get_ident()


class _HeldStore:
    __slots__ = ("job", "key", "nbytes", "t0", "owner", "prompt_cache")

    def __init__(self, job, key, nbytes, owner=None, prompt_cache=None):
        self.job, self.key, self.nbytes = job, key, nbytes
        self.owner = _owner() if owner is None else owner
        self.t0 = time.perf_counter()
        self.prompt_cache = prompt_cache


def has_held_stores() -> bool:
    """Whether the calling worker holds a store."""
    if not _held_stores:
        return False
    me = _owner()
    with _held_lock:
        return any(h.owner == me for h in _held_stores)


def _held_bytes() -> int:
    with _held_lock:
        return sum(h.nbytes for h in _held_stores)


def _drop_held_stores(fraction: float) -> int:
    """The governor's release: drop held stores, oldest first, until
    ``fraction`` of their bytes is freed. A dropped store stores nothing."""
    from gmlx.cache.kv_cache import release_prompt_cache
    from gmlx.cache.paged_kv import (
        has_paged_layers,
        queue_release_prompt_cache,
    )

    freed = 0
    dropped = []
    with _held_lock:
        want = sum(h.nbytes for h in _held_stores) * min(1.0, float(fraction))
        while _held_stores and freed < want:
            h = _held_stores.pop(0)
            freed += h.nbytes
            dropped.append(h)
    for h in dropped:
        _set_deferred_retire(h.prompt_cache, False)
        job_args = getattr(h.job, "args", ())
        retire_arg = job_args[3] if len(job_args) > 3 else None
        if isinstance(retire_arg, dict) and retire_arg.get("snaps"):
            from gmlx.cache.snapshot import release_decode_snaps

            release_decode_snaps(retire_arg.get("snaps"))
        if has_paged_layers(h.prompt_cache):
            queue_release_prompt_cache(h.prompt_cache)
        else:
            release_prompt_cache(h.prompt_cache)
    if freed:
        _log.info("held prompt cache stores dropped for memory: %.1f MB",
                  freed / 1e6)
    return freed


def _hold_store(model, prompt_cache, generated, retire, drafter,
                sidecar_ctx) -> bool:
    """Hold a closed request's store for later. False, holding nothing,
    when it has to run now."""
    manager = getattr(model, "_kq_apc_manager", None)
    if manager is None or retire.get("mode") != "ckpt":
        return False
    # The drafter's own sidecar store reads the shared drafter, which the
    # next request reseeds.
    if drafter is not None and getattr(drafter, "_kq_head_covered", False):
        return False
    from gmlx.cache.snapshot import _RING_LOCK

    raw_snaps = retire.get("snaps") or ()
    with _RING_LOCK:
        live_snaps = [s for s in raw_snaps if not getattr(s, "_released", False)]
    try:
        from gmlx.cache.kv_cache import cache_nbytes
        from gmlx.memory.kernel import available_bytes

        tail = (sidecar_ctx or {}).get("tail")
        if tail is not None:
            # The drafter resets its tail in place for the next request.
            tail = tail.copy()
            sidecar_ctx = dict(sidecar_ctx, tail=tail)
        nbytes = (cache_nbytes(prompt_cache)
                  + sum(getattr(s, "size", 0) for s in live_snaps)
                  + (cache_nbytes([h for h, _ in tail.parts]) if tail else 0))
        avail = available_bytes()
        if avail is None or nbytes + _held_bytes() > _HOLD_SHARE * avail:
            return False
        from gmlx.memory.reclaim import register_cache

        register_cache("spec_held_store", _held_bytes, _drop_held_stores)
    except Exception:  # noqa: BLE001
        _log.debug("prompt cache store not held", exc_info=True)
        return False
    # The store writes its record at the sequence end, its block-grid floor,
    # a decode snapshot or where the next turn's render diverges, so only a
    # request that shares the sequence up to the first of those can use it.
    seq = retire["full_ids"] + [int(t) for t in generated]
    bs = int(getattr(manager, "block_size", 0) or 1)
    end = len(seq) - 1
    lcp = _retire_lcp(retire, seq, generated)
    first = min([end // bs * bs, end]
                + [int(s[0]) for s in live_snaps]
                + ([] if lcp is None else [lcp]))
    key = seq[:max(1, first)]
    job = functools.partial(_retire_b1, model, prompt_cache, generated,
                            retire, drafter=drafter, sidecar_ctx=sidecar_ctx,
                            lcp=lcp)
    with _held_lock:
        _held_stores.append(
            _HeldStore(job, key, nbytes, prompt_cache=prompt_cache))
    return True


def run_held_stores(reason: str) -> None:
    """Run the calling worker's held stores, oldest first. A store held by
    another engine's worker is left to it: it writes that engine's prompt
    cache. Never raises."""
    from gmlx.cache.kv_cache import release_prompt_cache

    me = _owner()
    while True:
        with _held_lock:
            h = next((h for h in _held_stores if h.owner == me), None)
            if h is None:
                return
            _held_stores.remove(h)
        t0 = time.perf_counter()
        try:
            h.job()
        except Exception:  # noqa: BLE001
            _log.exception("held prompt cache store failed")
        finally:
            _set_deferred_retire(h.prompt_cache, False)
            release_prompt_cache(h.prompt_cache)
        _round_log_note("held store %s: waited %.3f ms ran %.3f ms" % (
            reason, (t0 - h.t0) * 1e3, (time.perf_counter() - t0) * 1e3))


def run_held_stores_for(prompt_ids) -> None:
    """Before a request is admitted: run the calling worker's held stores
    when it shares enough of one's sequence to use what that store
    writes."""
    me = _owner()
    with _held_lock:
        hit = any(h.owner == me and len(prompt_ids) >= len(h.key)
                  and prompt_ids[:len(h.key)] == h.key for h in _held_stores)
    if hit:
        run_held_stores("continuation")


def _close_and_retire(rounds, model, prompt_cache, generated, retire_ctx,
                      drafter, sidecar_ctx) -> None:
    """Close a finished request's round loop (its mid-round rollback trims
    the target cache to the delivered tokens), then retire its KV."""
    from gmlx.cache.kv_cache import release_prompt_cache

    held = False
    try:
        t0 = time.perf_counter()
        rounds.close()
        t1 = time.perf_counter()
        if retire_ctx is not None:
            # GMLX_SPEC_RETIRE_AFTER_FINAL=0 stores before the last token.
            held = _STORE_WHEN_IDLE and _RETIRE_AFTER_FINAL and _hold_store(
                model, prompt_cache, generated, retire_ctx, drafter, sidecar_ctx)
            if not held:
                _retire_b1(model, prompt_cache, generated, retire_ctx,
                           drafter=drafter, sidecar_ctx=sidecar_ctx)
        _round_log_note("end close %.3f ms retire %.3f ms%s" % (
            (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3,
            " held" if held else ""))
    finally:
        if not held:
            _set_deferred_retire(prompt_cache, False)
            release_prompt_cache(prompt_cache)
        else:
            _set_deferred_retire(prompt_cache, True)


def _retire_lcp(retire: dict, seq: list[int], generated) -> int | None:
    """Where the next turn's render diverges from ``seq``: the retire key
    ends there. None (no server render ctx, media, the kill switch
    GMLX_APC_RETIRE_LCP=0, or a prediction failure) keys on ``seq``."""
    if os.environ.get("GMLX_APC_RETIRE_LCP") == "0":
        return None
    from gmlx.cache.retire_key import next_turn_lcp
    return next_turn_lcp(retire.get("render_ctx"), seq,
                         [int(t) for t in generated])


_UNSET = object()


def _retire_b1(model, prompt_cache: list, generated: list[int],
               retire: dict | None, drafter=None,
               sidecar_ctx: dict | None = None, lcp=_UNSET) -> None:
    """Store a finished B=1 request's full KV into the shared APC.

    Guarded on an exact offset match: only stores when the target cache holds
    exactly ``len(full_ids) + len(generated)`` tokens (or one fewer -- the
    pending-token round-boundary state), so a cache carrying stale
    rejected-draft KV (or trimmed by rotation) is skipped, never stored under
    a key it does not faithfully cover. A drafter whose head KV faithfully
    covers the prompt (see _sidecar_post_prefill) gets its KV stored alongside
    under the same key, so the follow-up turn's warm start keeps full drafter
    context (acceptance parity) instead of a suffix-only seed. When
    ``sidecar_ctx`` is given, the sidecar store additionally requires the
    drafter's request nonce to be this very context object: the target
    prompt_cache is closure-owned and safe under a lazy (GC-time) retire, but
    the drafter is model-shared and may have been reseeded by a later
    request. Best-effort; never raises into the generator's finally.
    ``lcp``: ``_retire_lcp`` of the whole sequence, taken when the store
    was held.
    """
    if not retire:
        return
    try:
        manager = getattr(model, "_kq_apc_manager", None)
        if manager is None:
            return
        from gmlx.cache.snapshot import retirement_is_blocked
        if retirement_is_blocked():
            # It would store nothing. A store run in place also skips its
            # render of the whole sequence; a held one rendered when held.
            return
        full_ids = retire["full_ids"]
        seq = full_ids + [int(t) for t in generated]
        offset = _mtp_cache_offset_max(prompt_cache)
        # Two clean finish states. offset == len(seq)-1: the newest sampled
        # token's KV pends the next verify (round-boundary invariant) -- store
        # everything but it (usually the EOS; costs one warm token). offset ==
        # len(seq): a mid-round close where the last delivered token was a
        # verify input, so its KV is already committed.
        if offset == len(seq) - 1:
            seq = seq[:-1]
        elif offset != len(seq):
            # Anything else is a rejected-draft KV tail, rotation, or a hidden
            # trim. Skip rather than store a mismatched entry; the count tells
            # us which arches need a fix.
            _log.info(
                "APC retire skipped: cache offset %d != tokens %d",
                offset, len(seq))
            return
        # Key on what the next turn will actually replay, not on what we
        # forwarded: templates strip/re-emit thinking and re-serialize tool
        # calls, so a diverged tail makes the whole entry unmatchable. An
        # lcp of the whole sequence caps at this one, its prefix.
        if lcp is _UNSET:
            lcp = _retire_lcp(retire, seq, generated)
        elif lcp is not None:
            lcp = min(int(lcp), len(seq))
        max_len = None
        if lcp is not None and lcp < len(seq):
            max_len = lcp
            _log.info(
                "APC retire key: next-turn render diverges at %d/%d",
                lcp, len(seq))
        from gmlx.cache.snapshot import retirement_store
        ok = retirement_store(
            manager, retire.get("mode"), seq, prompt_cache,
            row=0, extra_hash=as_salt(retire.get("extra_hash", 0)),
            max_len=max_len, decode_snaps=retire.get("snaps"),
            layout=retire.get("layout"))
        if ok:
            _log.info("APC retire store: tokens=%d", ok)
            tail = (sidecar_ctx or {}).get("tail")
            if tail is not None:
                rows = tail.take(len(full_ids), ok)
                if rows is not None:
                    from gmlx.eval_guard import guard
                    from gmlx.spec.ckpt import tail_seed_store

                    guard.eval(rows, site="drafter-seed-store",
                               owner="scratch")
                    tail_seed_store(manager, seq[:ok],
                                    retire.get("extra_hash", 0), rows)
                    _log.info("APC drafter seed kept: %d rows, %.1f MB",
                              int(rows.shape[1]), rows.nbytes / 1e6)
        if max_len is not None:
            # The drafter sidecar pairs with a same-key main entry; its KV
            # covers the full sequence and cannot be rewound to the LCP.
            return
        # A ckpt retirement can land a grid prefix or an older decode
        # snapshot; a sidecar keyed past it would have no target record.
        if (ok == len(seq) and drafter is not None and not _SIDECAR_DISABLED
                and getattr(drafter, "_kq_head_covered", False)
                and (sidecar_ctx is None
                     or getattr(drafter, "_kq_head_request", None)
                     is sidecar_ctx)):
            from gmlx.cache.snapshot import drafter_sidecar_store
            if drafter_sidecar_store(
                    manager, drafter, seq, len(seq),
                    as_salt(retire.get("extra_hash", 0))):
                _log.info("APC sidecar store (retire): tokens=%d", len(seq))
    except Exception:
        _log.warning("APC retire failed; continuing", exc_info=True)
    finally:
        snaps = retire.get("snaps") if isinstance(retire, dict) else None
        if snaps:
            from gmlx.cache.snapshot import release_decode_snaps

            release_decode_snaps(snaps)


def _filter_batch_rows(prompt_cache: list, keep: mx.array) -> None:
    """Keep the rows ``keep`` of each layer cache, one layer at a time: the
    layer's pending rollback copy and its kept rows are evaluated before
    the next layer's are built, so a finish holds one layer's old and new
    arrays together and not every layer's."""
    for c in prompt_cache:
        c.filter(keep)
        _eval_cache(c)


def _filter_batch_rows_empty(prompt_cache: list) -> None:
    """Drop every row from each batch cache entry.

    Each entry goes back to its empty state (no buffers, watermark 0, no
    row ends), which the all-rows-finished injection adoption needs. An
    emptied batch has nothing left to align against: with the finished
    batch's watermark kept, extend() left-padded the adopted row by that
    watermark, and the qwen3_5 language model resolves a one-row batch's
    decode position from the watermark rather than the row's own offset,
    so the adopted row decoded at the wrong position. Caches without the
    keys/left_padding batch layout keep their own filter (the kvarn batch
    cache resets its shadow the same way).
    """
    empty = mx.array([], dtype=mx.int32)
    for c in prompt_cache:
        for sub in getattr(c, "caches", None) or ():
            _filter_batch_rows_empty([sub])
        if getattr(c, "caches", None) is not None:
            continue
        lp = getattr(c, "left_padding", None)
        if getattr(c, "is_paged", False) or lp is None or getattr(c, "keys", "no") == "no":
            c.filter(empty)
            continue
        c.keys = None
        c.values = None
        _release_kv(c)
        c.offset = c.offset[empty]
        c.left_padding = lp[empty]
        c._idx = 0
        if hasattr(c, "_right_padding"):
            c._right_padding = None
        if hasattr(c, "_clear_row_ends"):
            c._clear_row_ends()  # no rows, no row ends
        if hasattr(c, "rotated"):
            # BatchRotatingKVCache: the constructor's empty ring state.
            c.rotated = False
            c._offset = 0
            c._lengths = None


def _retire_batch_row(model, prompt_cache: list, slot: int,
                      retire: dict, gen_row: list[int],
                      position: int) -> None:
    """Store a finished batch row's KV into the shared APC (block + exact).

    Block mode harvests only not-yet-cached 16-token blocks, which is
    cheap enough to run between rounds. Exact mode (DeepSeek-V4-class
    pooling stacks) extracts the row (``row_snapshot``: padding-trimmed
    clones with row-true offsets) and stores it whole, the same store the
    stock batch path takes at filter; a drafted V4 server otherwise never
    fed the exact tier under load (2026-08-25 soak: zero retirements).
    ckpt mode stays unwired at B>1 (v1). ``position`` is the row's
    absolute token offset in the batch cache; content is aligned with the
    token sequence up to ``len(seq) - 1`` (the newest token's KV pends the
    next verify), so anything the guard passes is faithfully covered.
    Best-effort; never raises into the decode loop.
    """
    try:
        manager = getattr(model, "_kq_apc_manager", None)
        if manager is None:
            return
        from gmlx.cache.snapshot import retirement_is_blocked
        if retirement_is_blocked():
            # It would store nothing, after a render of the whole sequence.
            return
        mode = retire.get("mode")
        if mode == "exact":
            _retire_batch_row_exact(manager, prompt_cache, slot, retire,
                                    gen_row, position)
            return
        if mode != "block":
            # ckpt = affordable but unwired at B>1 in v1 -- the eligible
            # fleet is thinking-template models whose retirement keys
            # structurally miss on chat turns, so the stall buys nothing yet.
            _log.debug(
                "APC retire skipped at B>1: %s-mode store not taken in a "
                "live batch", mode)
            return
        seq = retire["full_ids"] + [int(t) for t in gen_row]
        store_len = len(seq) - 1
        if position < store_len:
            _log.info(
                "APC retire skipped: row position %d < tokens %d",
                position, store_len)
            return
        # Blocks are prefix-causal, so the next-turn LCP key is a plain
        # harvest truncation here (see _retire_b1 for the rationale).
        if os.environ.get("GMLX_APC_RETIRE_LCP") != "0":
            from gmlx.cache.retire_key import next_turn_lcp
            lcp = next_turn_lcp(retire.get("render_ctx"), seq,
                                [int(t) for t in gen_row])
            if lcp is not None and lcp < store_len:
                _log.info(
                    "APC retire key (row): next-turn render diverges at "
                    "%d/%d", lcp, store_len)
                store_len = lcp
        from gmlx.cache.snapshot import retirement_store
        ok = retirement_store(
            manager, "block", seq[:store_len], prompt_cache,
            row=slot, extra_hash=as_salt(retire.get("extra_hash", 0)))
        if ok:
            _log.info("APC retire store (row): tokens=%d", ok)
    except Exception:
        _log.warning("APC retire failed; continuing", exc_info=True)
    finally:
        snaps = retire.get("snaps") if isinstance(retire, dict) else None
        if snaps:
            from gmlx.cache.snapshot import release_decode_snaps

            release_decode_snaps(snaps)


def _retire_batch_row_exact(manager, prompt_cache: list, slot: int,
                            retire: dict, gen_row: list[int],
                            position: int) -> None:
    """Exact-tier retirement of one batch row. The key is chosen from the
    KV the row actually holds (``row_kv_len``), mirroring ``_retire_b1``'s
    two clean states: ``len(seq) - 1`` (the newest token's KV pends the
    next verify; store everything but it) or ``len(seq)`` (committed).
    ``position`` is the loop's accepted-token count and can lag the
    cache by the verify input (2026-08-25 soak: rows covered len(seq)
    while position read len(seq) - 1); anything else is a stale tail and
    is skipped rather than stored under a key it does not cover."""
    from gmlx.cache.snapshot import retirement_store, row_kv_len
    seq = retire["full_ids"] + [int(t) for t in gen_row]
    covered = row_kv_len(prompt_cache, slot)
    if covered is None:
        covered = position
    if covered == len(seq) - 1:
        seq = seq[:-1]
    elif covered != len(seq):
        _log.info("APC retire skipped (row): KV covers %d, tokens %d "
                  "(position %d)", covered, len(seq), position)
        return
    lcp = None
    if os.environ.get("GMLX_APC_RETIRE_LCP") != "0":
        from gmlx.cache.retire_key import next_turn_lcp
        lcp = next_turn_lcp(retire.get("render_ctx"), seq,
                            [int(t) for t in gen_row])
    max_len = lcp if lcp is not None and lcp < len(seq) else None
    _log.info("APC retire (row): seq=%d ctx=%s lcp=%s cap=%s", len(seq),
              retire.get("render_ctx") is not None, lcp, max_len)
    ok = retirement_store(
        manager, "exact", seq, prompt_cache, row=slot,
        extra_hash=as_salt(retire.get("extra_hash", 0)), max_len=max_len)
    if ok:
        _log.info("APC retire store (row): tokens=%d", ok)


# Batched B>1 owned MTP round

def _lift_injected_cache(cache, other):
    """Admission prefill builds single-sequence caches; the live batch holds
    batch-class caches, and extend() requires the batch shape. The old
    detector keyed on a missing `_idx`, but single-sequence RotatingKVCache
    (and its Buffered spec subclass) HAS `_idx` and lacks `rotated`, so SWA
    layers slipped through unconverted and extend died on other.rotated
    (gemma drafter-MTP c>1, 2026-07-23 bench). Lift via the class's own
    merge when either batch-only attr is absent; merge temporal-orders
    rotated content, so mid-rotation injected streams stay correct."""
    members = getattr(cache, "caches", None)
    others = getattr(other, "caches", None)
    if isinstance(members, (tuple, list)) and isinstance(others, (tuple, list)):
        # CacheList (DeepSeek V4: MLA + sliding-window per layer): the
        # list's extend zips members, so each member lifts on its own.
        other.caches = tuple(_lift_injected_cache(c, o)
                             for c, o in zip(members, others))
        return other
    if getattr(cache, "ragged_trim", False):
        # A kvarn batch host: rows join as kvarn rows. A B=1 kvarn row
        # adopts its buffers bit-exactly; an fp16 row (a warm hit from
        # the exact tier) ingests into a fresh kvarn row.
        if getattr(other, "ragged_trim", False):
            return other
        from gmlx.cache.kvarn_cache import kvarn_batch_row

        return kvarn_batch_row(cache, other)
    if _packed_single(other):
        from gmlx.spec.kv_quant import kvarn_lift_cache, lift_single_cache

        if getattr(other, "kv_quant_scheme", None) == "kvarn":
            # An fp16 batch host (the batched arm dropped): the kvarn row
            # recovers its fp16 history.
            return kvarn_lift_cache(other)
        return lift_single_cache(other)
    if ((hasattr(cache, "_idx") and not hasattr(other, "_idx"))
            or (hasattr(cache, "rotated") and not hasattr(other, "rotated"))
            # classes without the batch API at all (DeepSeek V4's
            # DS4PoolingCache: no _idx, no rotated; its batch class
            # extend() read len() of a scalar remainder)
            or (_batch_capable(cache) and not _batch_capable(other)
                and callable(getattr(type(other), "merge", None)))):
        lifted = type(other).merge([other])
        stamp = getattr(other, "_gmlx_cascade", None)
        if stamp is not None:
            lifted._gmlx_cascade = stamp
        return lifted
    return other


def _leaf_caches(prompt_cache):
    """Every leaf cache of a stack, CacheList members walked through."""
    out = []
    for c in prompt_cache or ():
        members = getattr(c, "caches", None)
        if isinstance(members, (tuple, list)):
            out.extend(_leaf_caches(members))
        else:
            out.append(c)
    return out


def _is_kvarn_batch(cache) -> bool:
    return bool(getattr(cache, "ragged_trim", False))


def _kvarn_block_clamp(block_total: int, n_rows: int) -> int:
    """The verify block over a kvarn batch KV stack. Kvarn batch rows
    verify on the decode kernels, which take at most KVARN_BATCH_QL
    queries; a wider block would materialize every round. A one-row
    batch cache (a batch drained to one row, a row adopted onto an
    emptied batch, a B=1 row lifted by an injection) takes the same
    route, so the clamp does not depend on the width. Logged once per
    clamp and once per width."""
    from gmlx.cache.kvarn_sdpa import KVARN_BATCH_QL

    if block_total > KVARN_BATCH_QL:
        _log_width_cap_once(
            f"clamp: kvarn batch KV verifies at {KVARN_BATCH_QL} queries; "
            f"block {block_total} -> {KVARN_BATCH_QL} while this batch "
            "lives")
        block_total = KVARN_BATCH_QL
    # The batched arm has three entry routes (a batched spec-cache build,
    # a lifted B=1 row, an admission prefill); every kvarn batch passes
    # here, so the serve log states the fact once per width.
    _log_spec_once(
        f"kvarn batch KV: B={n_rows} rows on kvarn records "
        f"(verify block {block_total})")
    return block_total


def _packed_batch_cache(cache) -> bool:
    """A batch cache holding packed (quantized) rows that cannot roll back
    per row: a batch class (left_padding and _idx) carrying a quantized
    scheme or affine widths without the ragged_trim contract."""
    if not (hasattr(cache, "left_padding") and hasattr(cache, "_idx")):
        return False
    if getattr(cache, "ragged_trim", False):
        return False
    return (getattr(cache, "kv_quant_scheme", None) is not None
            or hasattr(cache, "bits"))


def _packed_single(cache) -> bool:
    """A B=1 affine or kvarn KV cache: no merge of its own. Affine lifts
    by recovering fp16 rows (the batched MTP arm runs fp16 under
    uniform); kvarn lifts to a kvarn batch row when the host batch keeps
    kvarn rows, else recovers fp16 rows too."""
    if _batch_capable(cache):
        return False
    if getattr(cache, "kv_quant_scheme", None) == "kvarn":
        return True
    from gmlx.cache.kv_cache import QuantizedKVCache

    return isinstance(cache, QuantizedKVCache)


def _batch_capable(cache) -> bool:
    return (callable(getattr(cache, "extend", None))
            and callable(getattr(cache, "filter", None)))


def _lift_live_cache(cache):
    """The live batch's own layer caches must be batch classes before an
    injection extends them. A batch formed from a single row keeps the
    prefill's single-sequence classes, and the spec swap-in
    BufferedRotatingKVCache (SWA layers) has no extend at all: DeepSeek V4
    with a drafter or MTP crashed every batched stream on the first
    mid-decode admission ('BufferedRotatingKVCache' object has no
    attribute 'extend', 2026-08-25 soak). Lift through the class's own
    merge, as _lift_injected_cache does for the incoming side; CacheList
    members lift individually so the list object survives. A list whose
    lead member sets ``merge_entries`` (hy_v4's latent with its indexer
    cache) lifts whole instead, as ``CacheList.merge`` takes it: the entry
    becomes the one row of the batch, where a member lifted alone left the
    row form inside a list the attention does not read."""
    members = getattr(cache, "caches", None)
    if isinstance(members, (tuple, list)):
        if all(_batch_capable(m) for m in members):
            return cache
        if getattr(type(members[0]), "merge_entries", None) is not None:
            return type(cache).merge([cache])
        cache.caches = tuple(_lift_live_cache(m) for m in members)
        return cache
    if _packed_single(cache):
        from gmlx.spec.kv_quant import lift_single_cache

        return lift_single_cache(cache)
    if _batch_capable(cache) or not callable(getattr(type(cache), "merge", None)):
        return cache
    lifted = type(cache).merge([cache])
    from gmlx.upstream.cascade_sdpa import carry_stamp
    carry_stamp(cache, lifted)
    return lifted


def _join_injected_caches(prompt_cache: list, inj_cache: list) -> None:
    """Extend each live layer cache with the injected rows' cache for that
    layer, one layer at a time: the layer's pending rollback copy and then
    its joined copy are evaluated before the next layer's are built, so a
    join holds one layer's old and new arrays together and not every
    layer's."""
    from gmlx.cache.kv_cache import release_prompt_cache

    replaced: list[Any] = []
    done_idx = 0
    ok = False
    ingested_inj: list[Any] | None = None
    quant_lift_leases = {
        id(ca._lease)
        for ca in prompt_cache
        if getattr(ca, "is_paged_quant", False)
        and not getattr(ca, "is_paged_batch", False)
        and not getattr(ca, "_dense_fallback", False)
        and getattr(ca, "_lease", None) is not None
    }
    ingest_targets = [
        None if id(getattr(ca, "_lease", None)) in quant_lift_leases else ca
        for ca in prompt_cache
    ]
    if any(
        ca is not None
        and (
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
        for ca, cb in zip(ingest_targets, inj_cache)
    ):
        from gmlx.cache.paged_kv import ingest_dense_stack_for_paged_batch

        ingested_inj = ingest_dense_stack_for_paged_batch(
            ingest_targets, inj_cache
        )
    src_inj = ingested_inj if ingested_inj is not None else inj_cache
    from gmlx.cache.paged_kv import mark_explicit_commit

    mark_explicit_commit(src_inj, True)
    try:
        for i, cache in enumerate(prompt_cache):
            done_idx = i
            orig_live = cache
            orig_live_members = getattr(cache, "caches", None)
            if (
                quant_lift_leases
                and getattr(cache, "is_paged", False)
                and not getattr(cache, "is_paged_batch", False)
                and not getattr(cache, "_dense_fallback", False)
                and not getattr(cache, "is_paged_quant", False)
                and id(getattr(cache, "_lease", None)) in quant_lift_leases
                and hasattr(cache, "_detached_dense_copy")
            ):
                from gmlx.cache.kv_cache import BatchKVCache
                from gmlx.upstream.cascade_sdpa import carry_stamp

                dc_live = cache._detached_dense_copy()
                lifted = BatchKVCache.merge([dc_live])
                carry_stamp(cache, lifted)
            else:
                lifted = _lift_live_cache(cache)
            if lifted is not orig_live:
                prompt_cache[i] = cache = lifted
                replaced.append(orig_live)
            elif isinstance(orig_live_members, (tuple, list)):
                cur_members = getattr(cache, "caches", None)
                if isinstance(cur_members, (tuple, list)):
                    for om, nm in zip(orig_live_members, cur_members):
                        if nm is not om:
                            replaced.append(om)
            _eval_cache(cache)
            extend_fn = getattr(cache, "extend", None)
            if callable(extend_fn):
                orig_inj = inj_cache[i]
                cur_inj_entry = src_inj[i]
                orig_inj_members = getattr(cur_inj_entry, "caches", None)
                other = _lift_injected_cache(cache, cur_inj_entry)
                cache_is_paged = getattr(cache, "is_paged_batch", False) and not getattr(
                    cache, "_dense_fallback", False
                )
                other_is_paged = getattr(other, "is_paged_batch", False) and not getattr(
                    other, "_dense_fallback", False
                )
                if cache_is_paged != other_is_paged:
                    if cache_is_paged:
                        replaced.append(cache)
                        prompt_cache[i] = cache = cache.to_dense_batch()
                        extend_fn = cache.extend
                    if other_is_paged:
                        replaced.append(other)
                        other = other.to_dense_batch()
                if not (cache_is_paged and other_is_paged):
                    if getattr(cache, "is_paged_batch", False) and getattr(
                        cache, "_dense_fallback", False
                    ):
                        replaced.append(cache)
                        prompt_cache[i] = cache = cache.to_dense_batch()
                        extend_fn = cache.extend
                    if getattr(other, "is_paged_batch", False) and getattr(
                        other, "_dense_fallback", False
                    ):
                        replaced.append(other)
                        other = other.to_dense_batch()
                extend_fn(other)
                _eval_cache(cache)
                if orig_inj is not cache:
                    replaced.append(orig_inj)
                if cur_inj_entry is not orig_inj and cur_inj_entry is not cache:
                    replaced.append(cur_inj_entry)
                if isinstance(orig_inj_members, (tuple, list)):
                    cur_inj = getattr(other, "caches", None)
                    if isinstance(cur_inj, (tuple, list)):
                        for om, nm in zip(orig_inj_members, cur_inj):
                            if nm is not om:
                                replaced.append(om)
                if other is not orig_inj and other is not cur_inj_entry and other is not cache:
                    replaced.append(other)
                del other
            done_idx = i + 1
        ok = True
    finally:
        if not ok:
            replaced.extend(inj_cache[done_idx:])
            if ingested_inj is not None:
                replaced.extend(ingested_inj[done_idx:])
        # Restore explicit_commit=False on any src_inj lease that was not
        # transferred into live prompt_cache (for example standalone or
        # un-extended layers).
        from gmlx.cache.paged_kv import _walk_paged_leases

        live_lease_ids = {id(ls) for ls in _walk_paged_leases(prompt_cache)}
        for ls in _walk_paged_leases(src_inj):
            if id(ls) not in live_lease_ids:
                ls.explicit_commit = False
        if replaced:
            release_prompt_cache(replaced, exclude=prompt_cache)


_width_cap_memo: tuple[str, int | None] = ("", None)

# A gated batch back under the cap only re-arms when every surviving row
# still has at least this much budget left; re-arming for a nearly-done row
# costs more than it saves.
_RESUME_MIN_REMAINING = 32

# Batch park policy (_BatchPark): a batch of two or more rows speculates
# while its rounds beat the plain step of its width.
_PARK_ON = env_bool("GMLX_SPEC_BATCH_PARK", True)
_PARK_WINDOW = max(2, env_int("GMLX_SPEC_PARK_WINDOW", 12))
_PARK_PROBE = max(4, env_int("GMLX_SPEC_PARK_PROBE", 12))
_PARK_COOLDOWN = max(1, env_int("GMLX_SPEC_PARK_COOLDOWN", 256))
# The longest cooldown, in cooldowns: a park doubles its cooldown up to it.
_PARK_COOL_MAX = 64
# The most host work, over a round's own time, of a round that times its
# own work (_park_quiet). Served Qwen4 rounds (FX, 94k at 2 to 8 streams)
# hold at most 15% of the consumer's work at their yields, and none from
# 15% to 25%; a round holding a joining prompt's prefill runs past 25%.
_PARK_QUIET = 0.2
_PARK_MARGIN = env_float("GMLX_SPEC_PARK_MARGIN", 0.02)
# Speculative rounds after an arm that no window counts: a drafter's first
# rounds after its seed draft below the rounds that follow.
_PARK_WARMUP = max(0, env_int("GMLX_SPEC_PARK_WARMUP", 4))
# Plain steps after a switch whose time is the switch's, not a step's.
_PARK_SKIP = 2
# Positions a row a parked batch keeps to re-arm its drafter from (ParkRing,
# on a target with plain_step_capture); 0 re-arms from the capture round's
# one position.
_PARK_RING = max(0, env_int("GMLX_SPEC_PARK_RING", 128))
# Plain step ms by (target id, width) for the process: a width's plain step
# does not depend on the text, so one batch's measure serves the next. The
# median of the last _PLAIN_KEEP steps: the step a batch ends on holds its
# rows' retirement. A target's steps go with it (_plain_key), so a model
# loaded later at the same id starts with none.
_PLAIN_STEP_MS: dict = {}
_PLAIN_KEEP = 15
_PLAIN_OWNERS: dict = {}
# Widths no acceptance wins, by (target id, width): a window whose median
# round took longer than the block of plain steps its rows can emit at
# most, by _PARK_MARGIN, as 8 rows of 2 tokens do on UD-Q8_K_XL (31.6 ms
# against 2 x 15.6 ms). Such a width decodes plain for the process, as a
# width over the cap does, for one cooldown of plain steps at that width;
# then it is judged again. The verdict goes with its target, as its plain
# steps do. Values: [steps left, round ms, block, plain step ms].
_PARK_NEVER: dict = {}
# Plain steps the next verdict of a (target id, width) lasts: a verdict
# doubles it, up to the park's longest cooldown, as a width judged again
# after another worker's load stretched its rounds must not stay plain for
# long. A window that wins, or a bound judged otherwise, drops it.
_PARK_NEVER_LEN: dict = {}


def _plain_key(lm) -> int:
    """``id(lm)``, the key of its steps in _PLAIN_STEP_MS, which are
    dropped when ``lm`` is collected."""
    key = id(lm)
    if key not in _PLAIN_OWNERS:
        try:
            _PLAIN_OWNERS[key] = weakref.ref(
                lm, functools.partial(_plain_target_gone, key))
        except TypeError:
            pass  # not weakly referenced: a stand-in object
    return key


def _plain_target_gone(key, _ref=None) -> None:
    """Drop a collected target's plain steps and verdicts. A weakref
    callback runs on whichever thread lets the target go, while another
    model's worker may book its own: it walks a copy of each table's keys,
    taken whole under the GIL."""
    _PLAIN_OWNERS.pop(key, None)
    for table in (_PLAIN_STEP_MS, _PARK_NEVER, _PARK_NEVER_LEN):
        for k in tuple(table):
            if k[0] == key:
                table.pop(k, None)


def _park_never(lm, width: int) -> bool:
    """Whether no acceptance wins ``width`` rows on ``lm`` (_PARK_NEVER)."""
    return (_plain_key(lm), width) in _PARK_NEVER


def _batch_block_ceiling(drafter, block_total: int, rows: int) -> int:
    """The most tokens a row a batched round of ``rows`` rows emits on
    ``drafter`` with blocks of ``block_total`` (its batch_block_ceiling,
    which a drafter that drafts short blocks declares); 0 when it does not
    say, which bounds no width."""
    fn = getattr(drafter, "batch_block_ceiling", None)
    return int(fn(block_total, rows)) if callable(fn) else 0


def _park_quiet(ms: float, host: float) -> bool:
    """Whether a round of ``ms`` wall time, ``host`` of it the host's work
    (before the round began, and while its consumer held it at a yield),
    is timed by its own work: the host did no more than its work at each
    yield (_PARK_QUIET), and no prompt's prefill. A plain step's
    dispatched next step runs on through the host's work, so its own time
    after more than that is not the step's."""
    return host <= _PARK_QUIET * (ms - host)


def _window_rate(rounds) -> float:
    """Tokens a row over the rounds at their median wall time."""
    ms = statistics.median(m for m, _ in rounds)
    return sum(t for _, t in rounds) / max(1e-9, len(rounds) * ms)


def _plain_step_ms(key) -> float | None:
    steps = _PLAIN_STEP_MS.get(key)
    return float(statistics.median(steps)) if steps else None


class _BatchPark:
    """Whether a batch of two or more rows speculates or decodes plain.

    A window of _PARK_WINDOW speculative rounds at one width gives the
    batch's rate: tokens a row over the rounds at their median wall time,
    so a round that holds a joining prompt's prefill does not decide the
    window, as the plain step's median keeps it out of that. The first
    _PARK_WARMUP rounds after the batch arms or re-arms count in no
    window. The plain step
    of that width (_PLAIN_STEP_MS, from parked rounds) gives the plain rate.
    With no plain step known, the batch parks _PARK_PROBE steps to measure
    one, then speculates again unless the window lost. A window that loses
    by _PARK_MARGIN parks the batch for a cooldown that doubles each time
    it loses again; a winning window resets the cooldown. A new width
    starts a new window. Wall time runs from one round's end to the next,
    so it holds the host's whole round.

    A window that parks the batch also bounds its width: the median of
    its quiet rounds (_park_quiet) without the host's work, and ``block``,
    the most tokens a row a round of that width emits. The batch's next
    _PARK_PROBE parked steps, timed the same way, give the plain step to
    judge it by, measured beside the window rather than at another depth
    or load. A round longer than ``block`` of those steps, by _PARK_MARGIN,
    loses at any acceptance: the width decodes plain for the process
    (_PARK_NEVER), this batch's and every later one's, for one cooldown
    of plain steps at that width, parked or gated by the cap. Judged the
    same again once that runs out, it decodes plain for twice as long, up
    to _PARK_COOL_MAX cooldowns (_PARK_NEVER_LEN); a window that wins, or
    a bound its steps beat, starts it over. A parked step after one the
    host held is not one of the batch's own: its forward ran under the
    hold."""

    def __init__(self, lm):
        self.key = _plain_key(lm)
        self.width = 0
        self.rounds: list = []
        self.left = 0
        self.skip = 0
        self.cool = _PARK_COOLDOWN
        self.pending = None
        self.quiet: list = []
        self.block = 0
        # (width, round ms, block) of the window that parked the batch, the
        # quiet parked steps since it and the steps left to judge it.
        self.bound = None
        self.own: list = []
        self.bound_left = 0
        # Whether the last parked step was quiet (_park_quiet).
        self.prev_quiet = True
        self.warm = _PARK_WARMUP

    def ready(self, width: int = 0) -> bool:
        """Whether a parked batch of ``width`` rows may speculate again."""
        return self.left <= 0 and not self.never(width)

    def never(self, width: int) -> bool:
        """Whether no acceptance wins ``width`` rows (_PARK_NEVER)."""
        return (self.key, width) in _PARK_NEVER

    def spec_round(self, width: int, ms: float, tokens: float,
                   block: int = 0, host: float = 0.0):
        """Book a speculative round of ``ms`` wall time, ``host`` of it the
        host's work (_park_quiet), at a width whose rows emit at most
        ``block`` tokens a round (0: unknown); the window's rate when it
        parks the batch, else None."""
        if width < 2:
            return None
        # A probe runs only while parked: a speculative round ends any.
        self.pending = None
        if self.warm > 0:
            self.warm -= 1
            return None
        if width != self.width:
            self.width, self.rounds, self.quiet, self.block = width, [], [], 0
        self.rounds.append((ms, tokens))
        if _park_quiet(ms, host):
            self.quiet.append(ms - host)
        self.block = max(self.block, int(block))
        if len(self.rounds) < _PARK_WINDOW:
            return None
        rounds, quiet, block = self.rounds, self.quiet, self.block
        self.rounds, self.quiet, self.block = [], [], 0
        rate = _window_rate(rounds)
        plain = _plain_step_ms((self.key, width))
        self.skip = _PARK_SKIP
        _round_log_note(f"park window B={width} rate={rate:.4f} tok/ms "
                        f"plain step {plain} ms")
        if plain is not None and rate * plain >= 1.0 + _PARK_MARGIN:
            self.cool = _PARK_COOLDOWN
            _PARK_NEVER_LEN.pop((self.key, width), None)
            return None
        # The window parks the batch; its quiet rounds bound the width.
        self.bound, self.own, self.bound_left = None, [], 0
        self.prev_quiet = True
        if block >= 2 and 2 * len(quiet) >= _PARK_WINDOW:
            self.bound = (width, statistics.median(quiet), block)
            self.bound_left = _PARK_PROBE
        if plain is None:
            self.pending, self.left = rate, _PARK_PROBE
            return rate
        self._lose(rate)
        # The batch stays parked until its own steps judge the bound.
        self.left = max(self.left, self.bound_left)
        return rate

    def _judge(self, width: int) -> None:
        """The bound's parked steps are in: where its round takes longer
        than ``block`` of the batch's own quiet steps, by _PARK_MARGIN, no
        acceptance wins the width."""
        (bw, ms, block), own = self.bound, self.own
        self.bound, self.own = None, []
        if bw != width or 2 * len(own) < _PARK_PROBE:
            return
        plain = statistics.median(own)
        if block * plain >= ms * (1.0 + _PARK_MARGIN):
            _PARK_NEVER_LEN.pop((self.key, width), None)
            return
        # A first verdict lasts one cooldown; each one after it doubles.
        steps = _PARK_NEVER_LEN.get((self.key, width), _PARK_COOLDOWN)
        _PARK_NEVER_LEN[(self.key, width)] = min(
            steps * 2, _PARK_COOL_MAX * _PARK_COOLDOWN)
        _PARK_NEVER[(self.key, width)] = [steps, ms, block, plain]
        _round_log_note(f"park never B={width} round {ms:.2f} ms against "
                        f"{block} plain steps of {plain:.2f} ms")

    def never_step(self, width: int) -> None:
        """A plain step at a width no acceptance wins, of a parked batch
        or one the cap gates, counts down its verdict; the width is judged
        again once it runs out."""
        entry = _PARK_NEVER.get((self.key, width))
        if entry is None:
            return
        entry[0] -= 1
        if entry[0] <= 0:
            _PARK_NEVER.pop((self.key, width), None)
            _round_log_note(f"park never B={width} expired")

    def _lose(self, rate: float) -> float:
        self.left, self.cool = self.cool, min(self.cool * 2,
                                              _PARK_COOL_MAX * _PARK_COOLDOWN)
        return rate

    def rearm(self) -> None:
        """The batch speculates again, or is down to one row: a window,
        probe or bound in flight no longer stands."""
        self.rounds, self.pending, self.left, self.skip = [], None, 0, 0
        self.quiet, self.bound, self.own = [], None, []
        self.prev_quiet = True
        self.warm = _PARK_WARMUP

    def plain_round(self, width: int, ms: float, host: float = 0.0) -> None:
        """Book a plain step of a parked batch, ``host`` of its ``ms`` the
        host's work (_park_quiet)."""
        if width != self.width:
            # A probe or bound judges the window of its own width.
            self.pending, self.bound = None, None
        skipped = self.skip > 0
        # A step after one the host held finished its forward under the
        # hold: its wall time is not a step's.
        quiet = _park_quiet(ms, host)
        prev_quiet, self.prev_quiet = self.prev_quiet, quiet
        if skipped:
            self.skip -= 1
        elif width >= 2 and quiet and prev_quiet:
            steps = _PLAIN_STEP_MS.setdefault((self.key, width), [])
            steps.append(float(ms))
            del steps[:-_PLAIN_KEEP]
        self.left -= 1
        if width >= 2:
            self.never_step(width)
        if self.bound is not None:
            if not skipped and quiet and prev_quiet:
                self.own.append(ms - host)
            self.bound_left -= 1
            if self.bound_left <= 0:
                self._judge(width)
        if self.left <= 0 and self.pending is not None:
            # The probe's end: the window before it decides.
            plain = _plain_step_ms((self.key, width))
            if plain is not None and (
                    self.never(width)
                    or self.pending * plain < 1.0 + _PARK_MARGIN):
                self._lose(self.pending)
            self.pending = None


def _mtp_width_cap(drafter, lm=None) -> int:
    """Effective MTP batch-width cap: speculate only while the live decode
    batch is this wide, 0 = uncapped.

    env GMLX_MTP_WIDTH_CAP wins over the drafter's load-time stamp, then a
    drafter hard limit clamps both (B=1-only drafters raise above theirs, so
    crossing it is a guaranteed exception rather than a perf trade). A
    target ``lm`` whose rollback takes one int clamps to 1 the same way
    (_ragged_rollback). The memo covers the raw-string parse ONLY -- unlike
    batch_sched._ratio this resolver is per-drafter, so memoizing the
    clamped result would leak one model's limit onto the next model in a
    multi-model server.
    """
    global _width_cap_memo
    cap = None
    raw = os.environ.get("GMLX_MTP_WIDTH_CAP")
    if raw is not None:
        if raw != _width_cap_memo[0]:
            try:
                parsed = int(raw)
            except ValueError:
                _log.warning(
                    "GMLX_MTP_WIDTH_CAP=%r is not an int; using the drafter "
                    "cap", raw)
                parsed = None
            _width_cap_memo = (raw, parsed)
        cap = _width_cap_memo[1]
    if cap is None:
        try:
            cap = int(getattr(drafter, "mtp_width_cap", 0) or 0)
        except (TypeError, ValueError):
            cap = 0
    cap = max(0, cap)
    try:
        limit = int(getattr(drafter, "mtp_width_limit", 0) or 0)
    except (TypeError, ValueError):
        limit = 0
    # limit >= 1 guard: without it a 0 limit (no hard limit) would read as
    # "cap exceeds 0, clamp to 0" and silently uncap a capped model.
    if limit >= 1 and (cap == 0 or cap > limit):
        _log_width_cap_once(
            f"clamp: requested {cap or 'uncapped'} -> {limit} (drafter limit)")
        cap = limit
    if (lm is not None and cap != 1
            and callable(getattr(lm, "rollback_speculative_cache", None))
            and not _ragged_rollback(lm)):
        _log_width_cap_once(
            f"clamp: requested {cap or 'uncapped'} -> 1 (target rolls back "
            f"one row)")
        cap = 1
    if _gov_width_clamp >= 1 and (cap == 0 or cap > _gov_width_clamp):
        _log_width_cap_once(
            f"clamp: governor caps width at {_gov_width_clamp}")
        cap = _gov_width_clamp
    return cap


def _row_handoff(drafter, lm) -> bool:
    """Whether a batch rebuilt from a preempted scalar generation keeps that
    row's live drafter outside a mixed batch: the drafter keeps each row on
    a cache of its own (keeps_rows_apart) and speculates on several rows."""
    cap = _mtp_width_cap(drafter, lm)
    return (bool(getattr(drafter, "keeps_rows_apart", False))
            and cap != 1 and not _mixed_policy(drafter, lm, cap))


def _streamed_seed_kv(prompt_cache: list) -> list | None:
    """The head KV a one-row prefill streamed (_pop_seed_stream), when it
    holds every streamed column; None otherwise."""
    stream = _pop_seed_stream(prompt_cache)
    if not stream or int(stream.get("len", 0) or 0) <= 0:
        return None
    from .mtp_drafter import _cache_offset
    kv = stream.get("kv") or []
    off = _cache_offset(kv) if kv else -1
    if off == int(stream["len"]):
        return kv
    _log.warning("streamed seed KV offset %d != streamed len %d; dropped "
                 "(cold reseed of the captured residual only)", off,
                 int(stream["len"]))
    return None


def _mixed_policy(drafter, lm, cap: int) -> bool:
    """Whether a batch wider than the width cap keeps speculating on up to
    ``cap`` rows and decodes the rest plain in the same verify forward
    (a mixed batch), instead of converting to plain decode until it drains.

    GMLX_MTP_MIXED: ``0`` (default) is the plain-decode trip, ``1`` turns
    the mixed batch on where the mechanism applies, ``auto`` does the same
    except on routed-expert targets. The mechanism needs a drafter that
    owns its per-row state (no shared target KV), a target that rolls back
    each row by its own accept count (_ragged_rollback), and a cap. Off is
    the default because a mixed batch decodes slower than the same rows
    plain. ``auto`` leaves routed-expert targets on the trip: a plain row
    verifies a full block of padding drafts, and on an MoE target those
    positions widen the expert union the same as speculating on every
    row, the cost the MoE cap exists to avoid."""
    mode = os.environ.get("GMLX_MTP_MIXED", "0").strip().lower()
    if mode in ("0", "off", "false", "no") or cap < 1:
        return False
    if getattr(drafter, "uses_shared_kv", True):
        return False
    if _uniform_batch_accept(drafter, lm):
        return False
    if not _ragged_rollback(lm):
        return False
    if mode in ("1", "on", "true", "yes"):
        return True
    return not getattr(drafter, "mtp_target_moe", False)


_gov_width_clamp = 0


def set_governor_width_clamp(n: int) -> None:
    """Runtime speculative-width clamp for the memory governor's yellow
    demand rung: clamps the resolved cap (env and stamp included), 0
    clears. The verify transient is width x block x vocab, so this caps
    the next tick's declared peak at spec-throughput cost only."""
    global _gov_width_clamp
    _gov_width_clamp = max(0, int(n))


_width_cap_logged: set[str] = set()


def _log_width_cap_once(msg: str) -> None:
    """One line per distinct width-cap event per process; a clamp or trip that
    repeats every round would drown the serve log."""
    _log_spec_once(f"width-cap {msg}")


def _log_spec_once(msg: str) -> None:
    """One ``[spec]`` line per distinct message per process."""
    if msg in _width_cap_logged:
        return
    _width_cap_logged.add(msg)
    print(f"[spec] {msg}", file=sys.stderr, flush=True)


def _pad_shared_kv_seq(arr, seq_len: int):
    """Tail-pad a (B, H, S, D) shared-KV tensor to seq_len with zeros.
    Past 2^31 elements the stock concatenate misplaces rows on the GPU, so
    it goes through the guard."""
    if arr.shape[2] == seq_len:
        return arr
    pad = mx.zeros(
        tuple(arr.shape[:2]) + (seq_len - arr.shape[2],) + tuple(arr.shape[3:]),
        dtype=arr.dtype)
    return mlx_guards.concatenate([arr, pad], axis=2)


def _widen_shared_kv_rows(arr, seq_len: int, positions):
    """Widen a front-aligned (B, H, S, D) shared-KV tensor to seq_len.
    The drafter takes a row's valid length as min(position, seq_len). A
    windowed row past its own width S holds only its newest S positions, so
    its zeros go in front; every other row is tail-padded."""
    width = int(arr.shape[2])
    if width == seq_len:
        return arr
    fronts = [max(0, min(int(p), seq_len) - width) for p in positions or ()]
    if not any(fronts):
        return _pad_shared_kv_seq(arr, seq_len)
    rows = []
    for i, front in enumerate(fronts):
        row = arr[i:i + 1]
        if front:
            zeros = mx.zeros(
                (1, arr.shape[1], front, arr.shape[3]), dtype=arr.dtype)
            row = mlx_guards.concatenate([zeros, row], axis=2)
        rows.append(_pad_shared_kv_seq(row, seq_len))
    return mlx_guards.concatenate(rows, axis=0)


def _join_deltas(old, n_old: int, new, n_new: int):
    """Row deltas of a batch after ``n_new`` rows join ``n_old``. A side
    without deltas is text rows, delta 0."""
    if old is None and new is None:
        return None
    dtype = (old if old is not None else new).dtype
    old = mx.zeros((n_old, 1), dtype=dtype) if old is None else old
    new = mx.zeros((n_new, 1), dtype=dtype) if new is None else new
    return mx.concatenate([old, new.astype(dtype)], axis=0)


def _shared_kv_has_paged_view(shared_kv: dict | None) -> bool:
    if not isinstance(shared_kv, dict):
        return False
    for pair in shared_kv.values():
        if isinstance(pair, (tuple, list)) and len(pair) >= 2:
            if (
                hasattr(pair[0], "materialize")
                or hasattr(pair[1], "materialize")
                or (hasattr(pair[0], "cache") and hasattr(pair[0], "side"))
                or (hasattr(pair[1], "cache") and hasattr(pair[1], "side"))
            ):
                return True
    return False


def _merge_injected_shared_kv(drafter, shared_kv, inj_states, n_old, n_new,
                              positions=None):
    """Widen the shared-KV dict by n_new injected rows, in place.

    Shared-KV drafters (gemma4 assistant) replace their stored view on
    every set_shared_kv, so injected rows must be merged and re-set before
    the next draft_block or the drafter runs old-width KV against new-width
    queries. Base rows prefer the drafter's live view when its width
    matches n_old: it is current (verify-refreshed) and already in the
    normalized layout (rows front-aligned, tail zeroed, kv_valid_len
    masks the rest). The engine dict is the fallback: a stale prefill
    snapshot, or the 0-row dict of the all-finished adoption path.
    Injected rows come from a solo prefill (left padding 0), already
    front-aligned. Seq lengths are ragged across sources (windowed shared
    layers cap S per prefill), so rows are widened to the max, by
    ``positions`` (every row's, the injected ones last) where given; a
    missing capture is zero-filled to keep widths consistent, costing
    draft quality on those rows for one round, never correctness."""
    if _shared_kv_has_paged_view(inj_states):
        inj_states = _materialize_shared_kv(inj_states, left_align=True)
    if _shared_kv_has_paged_view(shared_kv):
        shared_kv.update(_materialize_shared_kv(shared_kv, left_align=True))
    live = getattr(drafter, "_shared_kv", None)
    if _shared_kv_has_paged_view(live):
        live = _materialize_shared_kv(live, left_align=True)
    base = None
    for cand in (live, shared_kv):
        if (isinstance(cand, dict) and cand
                and next(iter(cand.values()))[0].shape[0] == n_old):
            base = cand
            break
    keys = list(base.keys()) if base is not None else list(
        (inj_states or {}).keys())
    pos_old = pos_new = None
    if positions is not None:
        pos_old, pos_new = positions[:n_old], positions[n_old:]
    for k in keys:
        pair_new = (inj_states or {}).get(k)
        if base is not None:
            K_old, V_old = base[k]
            if pair_new is None:
                K_new = mx.zeros(
                    (n_new,) + tuple(K_old.shape[1:]), dtype=K_old.dtype)
                V_new = mx.zeros(
                    (n_new,) + tuple(V_old.shape[1:]), dtype=V_old.dtype)
            else:
                K_new, V_new = pair_new
        else:
            K_new, V_new = pair_new
            K_old = mx.zeros(
                (n_old,) + tuple(K_new.shape[1:]), dtype=K_new.dtype)
            V_old = mx.zeros(
                (n_old,) + tuple(V_new.shape[1:]), dtype=V_new.dtype)
        seq_len = max(K_old.shape[2], K_new.shape[2])
        shared_kv[k] = (
            mx.concatenate(
                [_widen_shared_kv_rows(K_old, seq_len, pos_old),
                 _widen_shared_kv_rows(K_new, seq_len, pos_new)], axis=0),
            mx.concatenate(
                [_widen_shared_kv_rows(V_old, seq_len, pos_old),
                 _widen_shared_kv_rows(V_new, seq_len, pos_new)], axis=0))


def _owned_decode_rounds_batch(
    model,
    drafter,
    lm,
    prompt_cache: list,
    **kwargs,
) -> Iterator[tuple[list[int | None], Any]]:
    """Owned batched MTP decode loop (B >= 1 under continuous batching)."""
    from gmlx.cache.paged_kv import mark_explicit_commit

    mark_explicit_commit(prompt_cache, True)
    gen = None
    try:
        gen = _owned_decode_rounds_batch_body(
            model, drafter, lm, prompt_cache, **kwargs
        )
        kwargs.clear()
        yield from gen
    finally:
        gen = None
        mark_explicit_commit(prompt_cache, False)
        _release_drafter_shared_kv(drafter)


def _owned_decode_rounds_batch_body(
    model,
    drafter,
    lm,
    prompt_cache: list,
    *,
    retire_ctx0: dict | None = None,
    hidden: mx.array | None,
    b: list[int],
    shared_kv: dict | None,
    seed_tokens: mx.array | None,
    emitted: list[int],
    max_tokens: int,
    sampler: Callable[[mx.array], mx.array] | None,
    draft_block_size: int | None,
    stop_check: Callable[[int, int], bool] | None = None,
    eos_token_ids: set | None = None,
    row_ids: list[int] | None = None,
    thinking_hook=None,
    row_procs: list | None = None,
    handoff: dict | None = None,
    rope_deltas: mx.array | None = None,
    row_settings=None,
    default_row=None,
    lp_k: int = 0,
    uids: list | None = None,
) -> Iterator[tuple[list[int | None], Any]]:
    """Owned batched MTP decode loop (B >= 1 under continuous batching).

    Structurally parallel to the B=1 _owned_decode_rounds but tracks per-row
    state (bonus token, KV offset, emitted count, finished flag). Uses
    _coupled_walk_batch for the single-sync walk, accept_verified_tokens_batch
    for ragged drafter KV management, and the existing batch-aware
    rollback_speculative_cache.

    Coupled-draft RNG is forced off at B>1 (greedy-draft only).

    Continuous-batch injection: between rounds, checks
    ``model._generator_injections`` for new rows queued by the scheduler.
    New rows' target KV caches are extended into ``prompt_cache``, the
    drafter is prefilled in isolation then merged, and the per-row loop
    state grows to include the newcomers.

    ``hidden=None`` means arm-from-capture: no prefill hidden/shared-KV is
    available (a preempted scalar generation rebuilt into this loop). The
    first speculative round is then a capture round: an S=1 verify with
    hidden/shared-KV capture on, whose state cold-starts the drafter. The
    same capture round re-arms a width-gated batch that has drained back
    under the cap (resume; GMLX_MTP_RESUME=0 disables).

    ``thinking_hook`` (an MTPFinishThinking) is honored only while the batch
    is a single armed row: forced close chunks run as fully-accepted verify
    rounds like the scalar loop's. The hook is dropped (with a note when it
    carries a budget) the moment rows are admitted; an in-flight forced
    close defers admission until its chunks have all been emitted.

    ``row_procs`` holds one SpecRowProcessors or None per row; injected rows
    bring theirs. Such a row gets its processors in every round kind, and
    while one is active the gated rounds give up their lookahead step,
    because the next step's processing depends on the token it produces.

    Mixed batches (_mixed_policy, off by default): past the width cap the
    batch keeps speculating on the ``cap`` oldest rows and verifies every
    other row in the same forward behind padding drafts, which the
    exact-match walk accepts only where they equal the target's token. The
    drafter runs on the speculating rows alone. A plain row keeps a parked
    drafter context
    (row_context_* on the drafter) warm from each round's capture, so it
    takes over the drafter at full context when a speculating row
    finishes; a drafter without parked contexts is cold-started from the
    round's capture instead. ``handoff`` carries a preempted scalar
    generation's live drafter (speculative.py preempt close), so the
    incumbent keeps drafting without a re-seed.

    ``rope_deltas`` holds each row's mrope delta from its own prefill. The
    loop keeps it in cache row order (injected rows concatenate, finished
    rows filter out with the cache) and passes it on every target forward,
    so a prefill that writes the model's attribute never reaches the batch.

    ``row_settings`` (uid -> RowSettings) gives each row its own sampler,
    seed and logprob settings, read every round, so an injected row of
    another kind joins as itself. A row that wants logprobs gets the raw f32
    logprobs and top ``lp_k`` of the target's verify logits at every emitted
    position, in the metadata's ``logprobs`` list. Without row settings the
    loop samples every row with ``sampler`` (the CLI path).
    """
    token_dtype = mx.int32
    B_orig = len(b)
    row_deltas = _row_deltas(rope_deltas, B_orig)
    row_ids = list(range(B_orig)) if row_ids is None else list(row_ids)
    # Physical-row uids (lora_rows publish); the serve batch stamps them on
    # the model before the generator starts, injected rows append theirs.
    row_uids = list(getattr(model, "_kq_row_uids", None) or [])
    if len(row_uids) != B_orig:
        row_uids = list(uids) if uids is not None and len(uids) == B_orig \
            else [None] * B_orig
    row_sampler = (RowSampler(row_settings, default_row)
                   if row_settings is not None else None)
    lp_cap = int(lp_k or 0)
    if row_sampler is not None:
        row_sampler.rebind(row_uids)
        sampler = row_sampler.effective()
    greedy = sampler is None
    # Verify forwards never sample with a row sampler: a sampled round
    # draws in the walk, from the f32 logits.
    verify_sampler = None if row_sampler is not None else sampler

    # Per-row budgets: ar.py freezes max_tokens = max() over the rows at
    # generator start; rows injected mid-flight carry their own in the
    # injection entry.
    max_tok = [max_tokens] * B_orig

    # Per-row APC retirement state. Rows born in a batched prefill carry no
    # retire context (APC is gated to single-request prefill); rows injected
    # from a B=1 prefill carry theirs on the injected cache's first entry.
    retire_ctxs: list[dict | None] = [None] * B_orig
    if retire_ctx0 is not None and B_orig == 1:
        retire_ctxs[0] = retire_ctx0
    gen_rows: list[list[int]] = [[int(t)] for t in b]
    retired = [False] * B_orig
    row_procs = list(row_procs or ())[:B_orig]
    row_procs += [None] * (B_orig - len(row_procs))
    for i, rp in enumerate(row_procs):
        if rp is not None:
            rp.start(b[i])

    def _has_row_procs() -> bool:
        return any(row_procs[i] is not None for i in active_idx)

    def _round_procs(drafts_rows):
        return batch_processors(row_procs, active_idx, drafts_rows)

    block_total = _resolve_block_total(drafter, draft_block_size)
    configured_block_total = int(
        getattr(drafter.config, "block_size", block_total))
    if any(_is_kvarn_batch(c) for c in _leaf_caches(prompt_cache)):
        # The clamp holds for the generator's life (block_total is
        # computed once), through any width-gate trip and resume; an
        # injection that lifts a single-stream row onto the batch route
        # applies it in _drain_injections. A B=1 formation on a
        # single-stream kvarn cache keeps the drafter's full block.
        block_total = _kvarn_block_clamp(block_total, len(b))

    # Width gate: speculation only pays off up to a per-family batch width
    # (measured knees; some drafters are B=1-only outright). Past the cap the
    # batch decodes plain. Once it drains back under the cap, _resume_ready
    # lets it re-arm through a capture round, which re-seeds every row's
    # hidden/shared-KV from fresh state rather than reusing stale per-row
    # state (see the resume block in the loop).
    cap = _mtp_width_cap(drafter, lm)
    # A packed batch cache without ragged rollback (a stale stack) can
    # neither trim per row nor roll: the batch decodes plain for its whole
    # life, never re-arming.
    packed = [type(c).__name__ for c in _leaf_caches(prompt_cache)
              if _packed_batch_cache(c)]
    packed_gate = bool(packed) and len(b) > 1
    mixed = not packed_gate and _mixed_policy(drafter, lm, cap)
    # The native head batch keeps each row's end through an uneven rollback
    # instead of rolling the rows right (gmlx/cache/row_ends.py).
    row_ends_on = _row_ends.row_ends_active(drafter, lm, mixed)
    gated = bool(cap) and len(b) > cap and not mixed
    if gated:
        _log_width_cap_once(
            f"gate: batch B={len(b)} > cap={cap} at formation; plain decode "
            f"until the batch drains")
    # Batches of two or more rows park while plain decode outpaces them, on
    # a drafter whose batch width was measured (batch_park, mtp_load). A
    # width no acceptance wins forms parked, as one over the cap forms
    # gated.
    park_on = (_PARK_ON and not mixed
               and getattr(drafter, "batch_park", False))
    formed_parked = (not gated and park_on and len(b) >= 2
                     and _park_never(lm, len(b)))
    if formed_parked:
        gated = True
        _log_width_cap_once(
            f"park: B={len(b)} at formation; no acceptance beats plain "
            f"decode at this width")
    if packed_gate and not gated:
        gated = True
        _log_width_cap_once(
            f"gate: packed batch KV without ragged rollback ({packed[0]}); "
            "plain decode until the batch drains")

    # Batched rounds reseed the shared drafter without the B=1 sidecar seam;
    # clear the request nonce so no earlier request's lazy retirement can
    # export this batch's head KV under its key.
    try:
        drafter._kq_head_covered = False
        drafter._kq_head_request = None
    except Exception:  # noqa: S110 - slotted/frozen drafter forbids ad-hoc attrs
        pass
    def _reset_armed(n: int) -> None:
        # B=1-only drafters raise on a left_padding list; fall back bare.
        try:
            drafter.reset(model, left_padding=[0] * n)
        except (TypeError, ValueError):
            drafter.reset(model)
        except NotImplementedError:
            # B=1-only drafters refuse any padding list, even the trivial
            # [0] a width-1 batch passes (a preempted scalar rebuilds into
            # this loop at B=1; formation gates wider batches and
            # injections trip the gate before crossing the cap). One row
            # has no left padding, so the bare scalar arm is identical.
            if n != 1:
                raise
            drafter.reset(model)

    # hidden=None with the gate open means no prefill capture exists (a
    # preempted scalar generation rebuilt into this loop): the first round
    # must be a capture round that arms the drafter.
    need_arm = (not gated) and hidden is None

    # Mixed batches: the speculating rows (oldest first, in drafter row
    # order) and the parked drafter contexts of the plain rows, by row.
    spec: list[int] = []
    parked: dict = {}
    _ctx_open = getattr(drafter, "row_context_open", None) if mixed else None
    took_handoff = (hidden is None and len(b) == 1 and handoff is not None
                    and handoff.get("drafter") is drafter
                    and ((mixed and cap == 1)
                         or (not mixed and not gated
                             and _row_handoff(drafter, lm))))

    # reset() is bind + empty caches, no compute, so it runs gated too (that
    # keeps "the previous batch already released the drafter" off the critical
    # path). Without left_padding when gated: B=1-only drafters raise on a
    # batched one, and gated mode never touches the drafter's KV anyway.
    if took_handoff:
        # The preempted scalar round accepted into this drafter before it
        # closed, so it already holds row 0's context and next seed.
        need_arm = False
        if mixed:
            spec = [0]
        hidden = handoff["hidden"]
        _log_spec_once("preempted row keeps its drafter")
    elif gated or (mixed and need_arm):
        drafter.reset(model)
    else:
        _reset_armed(min(cap, len(b)) if mixed else len(b))
    sampler_rng = _SpeculativeSamplerRNG(drafter, enabled=False)

    draft_kwargs = {}
    if getattr(drafter, "supports_greedy_draft_argmax", False):
        draft_kwargs["greedy"] = True
    draft_sampler = _argmax_sampler
    # The one speculating row of a mixed batch at cap 1 takes the scalar
    # loop's stochastic walk: drafts drawn from a stashed proposal q.
    stoch_stash: list[mx.array] = []
    mixed_stoch = (mixed and cap == 1 and _STOCH_ACCEPT and not greedy
                   and not isinstance(sampler, RowSampler)
                   and _stoch_supported_sampler(sampler)
                   and getattr(drafter, "stochastic_draft", True))
    if mixed_stoch:
        if getattr(drafter, "supports_q_stash", False):
            from .drafter_protocol import DraftStash

            draft_sampler = sampler
            draft_kwargs = {"stash": DraftStash(q=stoch_stash)}
        else:
            draft_sampler = _stoch_draft_sampler(stoch_stash, sampler)
            draft_kwargs = {}
    _adopt_greedy = bool(draft_kwargs.get("greedy", False))

    prefill_draft = getattr(drafter, "prefill_from_target_hidden", None)
    if mixed and not need_arm and not took_handoff:
        # Formation past the cap: the drafter seeds the oldest rows, the
        # others park a context from their own prompt capture.
        k = min(cap, len(b))
        spec = list(range(k))
        lp_arr = _batch_left_padding(prompt_cache)
        if callable(prefill_draft) and seed_tokens is not None:
            if k == 1:
                toks, hid = _strip_row(seed_tokens, hidden, lp_arr, 0)
            else:
                rows_k = mx.arange(k)
                toks, hid = seed_tokens[rows_k], hidden[rows_k]
            sampler_rng.draft_call(
                prefill_draft, toks, hid, mx.array(b[:k], dtype=token_dtype),
                draft_sampler, token_dtype, **draft_kwargs)
        if callable(_ctx_open) and seed_tokens is not None:
            for r in range(k, len(b)):
                toks, hid = _strip_row(seed_tokens, hidden, lp_arr, r)
                parked[r] = _ctx_open(toks, hid,
                                      mx.array([b[r]], dtype=token_dtype))
            _eval_parked(drafter, parked.values())
        hidden = _mtp_draft_hidden(lm, hidden[mx.arange(k), -1:, :])
    elif not gated and not need_arm and not mixed and not took_handoff:
        if (len(b) > 1 and hidden is not None
                and getattr(drafter, "keeps_rows_apart", False)):
            # Each row seeds a cache of its own from its row of the capture,
            # so no row may carry padding columns: none in the cache, and
            # no row whose cache holds fewer positions than the capture is
            # wide. Serve never forms one (qwen4_exp prefills a row at a
            # time; its batch caches are ragged by offset, never padded).
            lp_arr = _batch_left_padding(prompt_cache)
            offs = _batch_row_offsets(prompt_cache)
            if ((lp_arr is not None and int(mx.max(lp_arr).item()) > 0)
                    or (offs is not None
                        and min(offs) < int(hidden.shape[1]))):
                raise NotImplementedError(
                    f"{type(drafter).__name__} rows take no padded batch")
        if callable(prefill_draft) and seed_tokens is not None:
            sampler_rng.draft_call(
                prefill_draft, seed_tokens, hidden,
                mx.array(b, dtype=token_dtype),
                draft_sampler, token_dtype, **draft_kwargs)

    # Drop startup-only inputs so prefill tensors do not stay pinned for the
    # batch lifetime.
    seed_tokens = None
    handoff = None
    retire_ctx0 = None
    rope_deltas = None

    if gated:
        # Only draft_block reads hidden and only the drafter reads shared_kv;
        # dropping both frees the full prefill [B, L, D] and (on shared-KV
        # drafters at depth) the prefill K/V capture instead of pinning them
        # for the generator's life, and turns any missed consumer into a loud
        # TypeError. Every remaining use of either is behind `not gated`.
        hidden = None
        shared_kv = None
    elif mixed or took_handoff:
        shared_kv = None
    elif not need_arm:
        if hidden.shape[1] > 1:
            hidden = hidden[:, -1:, :]
        hidden = _mtp_draft_hidden(lm, hidden)

    L_prefill = _mtp_cache_offset_max(prompt_cache)
    positions = [L_prefill] * len(b)
    from gmlx.cache.paged_kv import has_paged_layers

    _init_has_paged = has_paged_layers(prompt_cache)
    offs_init = _batch_row_offsets(prompt_cache)
    if (
        offs_init is not None
        and len(offs_init) == len(b)
        and any(o > 0 for o in offs_init)
    ):
        positions = [max(0, int(o)) for o in offs_init]
    if not gated and not need_arm and not mixed:
        entry_lp = _batch_left_padding(prompt_cache)
        entry_valid = positions
        if shared_kv and (
            _init_has_paged or _shared_kv_has_paged_view(shared_kv)
        ):
            reread_init = _mtp_shared_kv_from_prompt_cache(
                lm, prompt_cache, prefix_align_paged_batch=True
            )
            if reread_init:
                shared_kv = reread_init
                entry_lp = None
            else:
                shared_kv = _materialize_shared_kv(
                    shared_kv,
                    left_align=True,
                    left_padding=entry_lp,
                    kv_valid_len=mx.array(entry_valid),
                )
                entry_lp = None
            reread_init = None
        elif (
            shared_kv
            and (
                entry_lp is not None
                or any(
                    getattr(c, "kv_quant_scheme", None) == "kvarn"
                    for c in _leaf_caches(prompt_cache)
                )
            )
            and any(
                hasattr(c, "rotated")
                or getattr(c, "is_paged_batch", False)
                or getattr(c, "kv_quant_scheme", None) == "kvarn"
                for c in _leaf_caches(prompt_cache)
            )
        ):
            # Dense hybrid batch: re-read through per-layer normalization so
            # rotating and full layers each use their own left_padding and
            # offset even when positions match or after a drain.
            reread_dense = _mtp_shared_kv_from_prompt_cache(
                lm, prompt_cache, prefix_align_paged_batch=True
            )
            if reread_dense:
                shared_kv = reread_dense
                entry_lp = None
            else:
                shared_kv = _materialize_shared_kv(
                    shared_kv,
                    left_align=True,
                    left_padding=entry_lp,
                    kv_valid_len=mx.array(entry_valid),
                )
                entry_lp = None
            reread_dense = None
        drafter.set_shared_kv(
            shared_kv, kv_offset=L_prefill,
            position=_mtp_draft_position(mx.array(positions)),
            kv_valid_len=mx.array(entry_valid),
            left_padding=entry_lp)

    finished = [False] * B_orig
    active_idx = list(range(B_orig))
    next_shared_kv: Any = None
    verify: Any = None
    K_next: Any = None
    V_next: Any = None

    _accept_batch_fn = getattr(drafter, "accept_verified_tokens_batch", None)
    _has_accept_batch = callable(_accept_batch_fn)
    _rollback_fn = getattr(lm, "rollback_speculative_cache", None)
    _has_rollback = callable(_rollback_fn)
    _uniform_accept = _uniform_batch_accept(drafter, lm)
    _draft_hidden_fn = getattr(lm, "speculative_draft_hidden", None)
    _has_draft_hidden = callable(_draft_hidden_fn)
    _walk_sampler = None if greedy else sampler
    _needs_shared_kv = getattr(drafter, "uses_shared_kv", True)
    _draft_block = drafter.draft_block
    _accept_one_fn = getattr(drafter, "accept_verified_tokens", None)

    def _spec_accept(verify_hidden, drafts, acc: list, new: list) -> None:
        """Commit a round into the drafter's live rows. A B=1-only drafter
        that owns its context has no batched accept; it takes the scalar
        accept at width 1, or a re-armed row's context never grows."""
        if _has_accept_batch:
            sampler_rng.draft_call(
                _accept_batch_fn, verify_hidden, drafts, acc, new,
                draft_sampler, token_dtype, **draft_kwargs)
        elif (len(acc) == 1 and not _needs_shared_kv
              and callable(_accept_one_fn)):
            sampler_rng.draft_call(
                _accept_one_fn, verify_hidden, drafts, int(acc[0]), new[0],
                draft_sampler, token_dtype, **draft_kwargs)

    def _mixed_admit(orig: int, toks, hid, first, seed_kv) -> None:
        """Admit a row into a mixed batch: it speculates while the drafter
        has a free row, else it parks a context from its prompt capture."""
        nonlocal hidden
        if hid is None or toks is None:
            return              # no capture: promotion cold-starts it
        apart = bool(getattr(drafter, "keeps_rows_apart", False))
        if len(spec) < cap:
            stoch_stash.clear()
            if not spec:
                _reset_armed(1)
                # A streamed seed is a B=1 cache: the live head may adopt it
                # only while no second row can join (cap 1), unless the
                # drafter keeps each row on a cache of its own.
                if (cap == 1 or apart) and seed_kv is not None and callable(
                        getattr(drafter, "restore_kv", None)):
                    drafter.restore_kv(seed_kv)
                if callable(prefill_draft):
                    sampler_rng.draft_call(
                        prefill_draft, toks, hid, first, draft_sampler,
                        token_dtype, **draft_kwargs)
                hidden = _mtp_draft_hidden(lm, hid[:, -1:, :])
            else:
                inject_fn = getattr(drafter, "inject_rows", None)
                if not callable(inject_fn):
                    return
                inject_fn(toks, hid, first, draft_sampler, token_dtype,
                          greedy=True,
                          **({"seed_kv": seed_kv} if apart and seed_kv
                             else {}))
                hidden = mx.concatenate(
                    [hidden, _mtp_draft_hidden(lm, hid[:, -1:, :])], axis=0)
            spec.append(orig)
        elif callable(_ctx_open):
            parked[orig] = _ctx_open(
                toks, hid, first, kv=seed_kv if cap == 1 else None)
            _eval_parked(drafter, [parked[orig]])

    def _mixed_filter() -> None:
        """Drop finished rows from the speculating set and the parked
        contexts (the cache filter drops them from the batch)."""
        nonlocal hidden, spec
        for o in [o for o in parked if finished[o]]:
            del parked[o]
        keep = [i for i, o in enumerate(spec) if not finished[o]]
        if len(keep) == len(spec):
            return
        if keep:
            keep_mx = mx.array(keep, dtype=mx.int32)
            filter_fn = getattr(drafter, "filter_batch", None)
            if callable(filter_fn):
                filter_fn(keep_mx)
            hidden = hidden[keep_mx]
        else:
            hidden = None
        spec = [spec[i] for i in keep]

    def _mixed_promote(rnd) -> None:
        """Fill free drafter rows with the oldest plain rows. A parked
        context takes over at full context; without one the row cold-starts
        from this round's capture, as a resumed batch does."""
        nonlocal hidden
        verify, verify_input, acc_l, new_l, row_order = rnd
        pos_of = {o: j for j, o in enumerate(row_order)}
        for o in active_idx:
            if len(spec) >= cap:
                break
            j = pos_of.get(o)
            if o in spec or finished[o] or j is None:
                continue
            a = acc_l[j]
            vh = verify.hidden[j:j + 1, :a + 1]
            nxt = _mtp_draft_hidden(lm, verify.hidden[j:j + 1, a:a + 1])
            bonus = mx.array([b[o]], dtype=token_dtype)
            ctx = parked.pop(o, None)
            stoch_stash.clear()
            if not spec:
                if ctx is not None:
                    sampler_rng.draft_call(
                        drafter.row_context_adopt, ctx, draft_sampler,
                        token_dtype, greedy=_adopt_greedy)
                else:
                    _reset_armed(1)
                    if callable(prefill_draft):
                        sampler_rng.draft_call(
                            prefill_draft, verify_input[j:j + 1, :a + 1], vh,
                            bonus, draft_sampler, token_dtype, **draft_kwargs)
                hidden = nxt
            else:
                extend_fn = getattr(drafter, "row_context_extend", None)
                inject_fn = getattr(drafter, "inject_rows", None)
                if ctx is not None and callable(extend_fn):
                    sampler_rng.draft_call(
                        extend_fn, ctx, draft_sampler, token_dtype,
                        greedy=_adopt_greedy)
                elif callable(inject_fn):
                    inject_fn(verify_input[j:j + 1, :a + 1], vh, bonus,
                              draft_sampler, token_dtype, greedy=True)
                else:
                    if ctx is not None:
                        parked[o] = ctx
                    break
                hidden = mx.concatenate([hidden, nxt], axis=0)
            spec.append(o)
            _log_spec_once(
                "mixed: plain row promoted to speculating "
                + ("from its parked context" if ctx is not None
                   else "cold from the round's capture"))

    # Double buffer for gated (plain-decode) rounds: the tokens the GPU is
    # already computing. None means "re-prime", set whenever the batch shape
    # changes under us (row retirement, adoption). An injection instead
    # holds admission one round so the buffer is consumed, never discarded.
    _gated_pending = None
    _inject_hold = False

    def _gated_step(inputs, process=None, *, step_greedy, step_sampler,
                    step_lp, step_k, base_pos=None, capture=False):
        """One plain target decode step: [n_active] tokens in, [n_active] out,
        with the step's RoundLogprobs over every row when ``step_lp``.

        Deliberately NOT _mtp_verify_target -- its plain branch hardcodes
        return_hidden/return_shared_kv with no off switch, so shared-KV archs
        would materialize every shared layer per emitted token. The round's
        own greedy flag and sampler come in as arguments: a batch that
        started greedy can take a sampled row. ``base_pos`` holds each row's
        emitted count before the step's token, for seeded draws. With
        ``capture`` the step also returns the target's capture, which the
        park ring keeps with the step's tokens.
        """
        # Same per-row publish as the verify rounds: the gated round is the
        # only target forward of a width-capped batch, so a missing publish
        # here fails every concurrent adapter stream (rows mode raises).
        with mx.stream(generation_stream), \
                lora_rows.published([row_uids[i] for i in active_idx]):
            if capture:
                out = lm(inputs[:, None], cache=prompt_cache,
                         return_hidden=True, **_rope_kw(row_deltas))
                ring.write(inputs, out.hidden_states[0])
            else:
                out = lm(inputs[:, None], cache=prompt_cache,
                         **_rope_kw(row_deltas))
            logits = getattr(out, "logits", out)[:, -1, :]
            rl = (RoundLogprobs(logits[:, None, :], step_k) if step_lp
                  else None)
            if process is not None:
                logits = _process_rows(
                    logits.astype(mx.float32)[:, None, :], process)[:, 0, :]
            if step_greedy:
                return mx.argmax(logits, axis=-1).astype(token_dtype), rl
            if getattr(step_sampler, "accepts_raw_logits", False):
                lp_in = logits
            else:
                logits = logits.astype(mx.float32)  # 16-bit logprob math skews sampled verify
                lp_in = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            return _seeded_batch_draw(
                step_sampler, lp_in, base_pos, 1).reshape(-1).astype(
                    token_dtype), rl

    def _pending_arrays(pending) -> list:
        toks, rl = pending
        return ([toks] + (rl.arrays() if rl is not None else [])
                + (ring.arrays() if ring is not None else []))

    def _round_logprobs(verify, want, k, drafts):
        """The round's RoundLogprobs over the rows in ``want``, sharing the
        walk's head projection, or None."""
        if not want:
            return None
        with mx.stream(generation_stream):
            logits = _verify_logits(lm, verify)
            verify.logits = logits
            if len(want) != int(logits.shape[0]):
                idx = mx.array(want, dtype=mx.int32)
                logits = logits[idx]
                drafts = None if drafts is None else drafts[idx]
            return RoundLogprobs(logits, k, drafts=drafts)

    def _round_rows():
        """The active rows' (sampler, greedy, logprob rows, top-k width)."""
        if row_sampler is None:
            return sampler, sampler is None, [], 0
        row_sampler.rebind([row_uids[i] for i in active_idx])
        eff = row_sampler.effective()
        rows = row_sampler.rows()
        want = [j for j, r in enumerate(rows) if r.logprobs]
        k = lp_cap if any(rows[j].top_k > 0 for j in want) else 0
        return eff, eff is None, want, k

    def _trip_width_gate(width: int, why: str = "") -> None:
        """Latch the batch into plain decode until it drains under the cap,
        or (``why``) for a park."""
        nonlocal gated, shared_kv, next_shared_kv, verify, K_next, V_next
        gated = True
        shared_kv = None
        next_shared_kv = None
        verify = None
        K_next = None
        V_next = None
        rel_skv = getattr(drafter, "release_shared_kv", None)
        if callable(rel_skv):
            rel_skv()
        if why:
            if row_ends_on:
                _row_ends.disarm(prompt_cache)
                _row_ends.disarm(getattr(drafter, "_cache", None))
            _log_width_cap_once(f"park: B={width} {why}")
            return
        if row_ends_on:
            # Plain decode reads right-justified rows.
            _row_ends.disarm(prompt_cache)
            _row_ends.disarm(getattr(drafter, "_cache", None))
        _log_width_cap_once(
            f"trip: B={width} > cap={cap}; batch converts to plain decode "
            f"until drained")

    forced_queue: list[int] = []

    def _drop_thinking_hook(reason: str) -> None:
        """Stand the ^T/budget hook down (its single-row contract ended)."""
        nonlocal thinking_hook
        if thinking_hook is None:
            return
        if getattr(thinking_hook, "budget", None) is not None:
            print(f"[thinking-budget] dropped: {reason}",
                  file=sys.stderr, flush=True)
        drop_mtp_hook(thinking_hook)
        thinking_hook = None
        forced_queue.clear()

    _one_row_fn = getattr(lm, "one_row_cache", None)

    def _one_row_relayout() -> None:
        """A target whose batch step takes one token a row (Hy4, Hy4-flash)
        re-lays a batch drained to one row as the caches of one sequence
        before it arms: the verify reads several tokens, and DFly2 reads
        the keys by position. The window layers then take the spec path's
        buffered ring, as after a prefill."""
        if not callable(_one_row_fn) or len(active_idx) != 1:
            return
        _one_row_fn(prompt_cache)
        _buffer_mtp_target_cache(prompt_cache, drafter, draft_block_size)
        for c in prompt_cache:
            _eval_cache(c)

    def _resume_ready() -> bool:
        """A gated batch back under the cap may re-arm and speculate again,
        once a park (_BatchPark) has run its steps. A park holds a batch of
        two or more rows: a row left alone re-arms at once. No batch
        re-arms at a width no acceptance wins, whatever gated it."""
        if (park is not None and len(active_idx) >= 2
                and park.never(len(active_idx))):
            return False
        parked = park is not None and parked_batch
        if parked:
            if len(active_idx) >= 2 and not park.ready(len(active_idx)):
                return False
        elif not cap:
            return False
        if cap and len(active_idx) > cap:
            return False
        # GMLX_MTP_RESUME gates the resume past the cap; a park re-arms
        # after its cooldown whatever it says.
        if not parked and not env_bool("GMLX_MTP_RESUME", True):
            return False
        if getattr(model, "_generator_injections", None):
            return False
        # Re-arming costs a capture forward + a drafter seed; skip it for
        # rows about to finish anyway.
        return all(max_tok[i] - emitted[i] >= _RESUME_MIN_REMAINING
                   for i in active_idx)

    def _batch_need_shared_kv() -> bool:
        if not _needs_shared_kv or gated:
            return False
        will_reread = has_paged_layers(prompt_cache) or any(
            hasattr(c, "rotated")
            or getattr(c, "is_paged_batch", False)
            or getattr(c, "kv_quant_scheme", None) == "kvarn"
            for c in _leaf_caches(prompt_cache)
        )
        return not (will_reread and _can_reread_shared_kv(lm, prompt_cache))

    def _arm_capture(want, k):
        """Capture round: an S=1 verify of the pending bonus tokens with
        hidden/shared-KV capture on, then the drafter cold start from that
        fresh state (the generator-entry sequence, never stale per-row
        state). Emits one token per row through the shared round tail. A
        mixed batch seeds the oldest ``cap`` rows and parks the others."""
        nonlocal hidden, spec
        b_arr = mx.array([b[i] for i in active_idx], dtype=token_dtype)
        has_procs = _has_row_procs()
        with mx.stream(generation_stream), \
                lora_rows.published([row_uids[i] for i in active_idx]):
            verify = _mtp_verify_target(
                lm, b_arr[:, None], prompt_cache, verify_sampler,
                sample_target_tokens=greedy and not has_procs and not want,
                rope_deltas=row_deltas,
                need_shared_kv=_batch_need_shared_kv())
        if not greedy and row_sampler is not None:
            verify.target_tokens = None
        rl = _round_logprobs(verify, want, k, None)
        budgets = [max(1, max_tok[i] - emitted[i]) for i in active_idx]
        process = (_round_procs([[]] * len(active_idx)) if has_procs
                   else None)
        accepted_list, new_tokens_list = _coupled_walk_batch(
            lm, verify, mx.zeros((len(active_idx), 0), dtype=token_dtype),
            _walk_sampler, budgets, process=process,
            base_pos=[emitted[i] for i in active_idx])
        n = len(active_idx)
        k = min(cap, n) if mixed else n
        _reset_armed(k)
        next_b = mx.array([nt[-1] for nt in new_tokens_list],
                          dtype=token_dtype)
        seed_t, seed_h = b_arr[:k, None], verify.hidden[:k]
        if ring is not None:
            # A parked batch's last positions lead the capture round's own:
            # the drafter re-arms on the context it had, not on one position.
            held = ring.held() if len(ring.fill) == n else 0
            limit = getattr(drafter, "hidden_capture_limit", None)
            if limit:
                held = min(held, int(limit) - 1)
            if held > 0:
                ring_t, ring_h = ring.window(held)
                seed_t = mx.concatenate([ring_t[:k], seed_t], axis=1)
                seed_h = mx.concatenate(
                    [ring_h[:k].astype(seed_h.dtype), seed_h], axis=1)
            _round_log_note(f"rearm rows={n} seed={held + 1}")
            ring.clear()
        if callable(prefill_draft):
            # One (bonus, hidden) pair per row, after the parked positions
            # a park ring kept; the seed contract accepts a 1-token capture
            # (draft quality ramps back up over rounds).
            sampler_rng.draft_call(
                prefill_draft, seed_t, seed_h, next_b[:k],
                draft_sampler, token_dtype, **draft_kwargs)
        if mixed:
            spec = list(active_idx[:k])
            if callable(_ctx_open):
                for j in range(k, n):
                    parked[active_idx[j]] = _ctx_open(
                        b_arr[j:j + 1, None], verify.hidden[j:j + 1],
                        next_b[j:j + 1])
                _eval_parked(drafter, parked.values())
        hidden = _mtp_draft_hidden(lm, verify.hidden[:k, -1:, :])
        return accepted_list, new_tokens_list, verify, rl

    def _drain_injections():
        # continuous-batch injection
        nonlocal hidden, B_orig, _gated_pending, _inject_hold, block_total
        nonlocal row_deltas, parked_batch
        gen_inj = getattr(model, "_generator_injections", None)
        if gen_inj:
            if forced_queue:
                # An in-flight forced close must land whole (a half-emitted
                # wrap phrase with no close marker corrupts the stream).
                # Defer admission; the queue drains within a few rounds.
                return
            if _gated_pending is not None:
                # The buffer holds a dispatched step whose input KV is
                # already in the target cache; it must be consumed, never
                # discarded. Discarding skips one delivered token per row,
                # and the re-prime re-forwards its inputs, duplicating
                # their KV. Hold admission one round: the caller consumes
                # the step without re-dispatching, and the next boundary
                # admits with the buffer empty.
                _inject_hold = True
                return
            _drop_thinking_hook("MTP rounds batched")
            n_before = B_orig
            # Trip BEFORE processing: a tripping drain must not pay
            # inject_rows, which teacher-forces the whole injected prompt
            # through a drafter this batch will never use again. The queue can
            # hold several entries, so admissions sum.
            incoming = sum(len(inj["uids"]) for inj in gen_inj)
            if not gated and cap and not mixed:
                if len(active_idx) + incoming > cap:
                    _trip_width_gate(len(active_idx) + incoming)
            if (not gated and park is not None
                    and park.never(len(active_idx) + incoming)):
                parked_batch = True
                _trip_width_gate(len(active_idx) + incoming,
                                 "no acceptance beats plain decode at this "
                                 "width; plain decode")
            for inj in gen_inj:
                B_new = len(inj["uids"])
                inj_cache = inj["prompt_cache"]
                inj_offset = _mtp_cache_offset_max(inj_cache)
                # Read left padding and pop sidecar stashes before joining
                # releases inj_cache.
                inj_lp = _batch_left_padding(inj_cache) if B_new > 1 else None
                want_seed_kv = (
                    (mixed and not need_arm and B_new == 1)
                    or (
                        not gated
                        and hidden is not None
                        and not mixed
                        and B_new == 1
                        and callable(getattr(drafter, "inject_rows", None))
                        and getattr(drafter, "keeps_rows_apart", False)
                    )
                )
                seed_kv = _streamed_seed_kv(inj_cache) if want_seed_kv else None
                inj_ctx = _pop_retire_ctx(inj_cache) if B_new == 1 else None
                _pop_drafter_warm(inj_cache)
                inj_hook = _pop_thinking_hook(inj_cache)
                _buffer_mtp_target_cache(
                    inj_cache, drafter, draft_block_size, paged_fallback_only=True
                )
                inj_skv = inj.get("shared_kv_states")
                inj_has_paged = has_paged_layers(inj_cache)
                inj_offs = (
                    _batch_row_offsets(inj_cache) if B_new > 1 else None
                )
                if inj_offs is not None and not any(o > 0 for o in inj_offs):
                    inj_offs = None
                inj_has_dense_hybrid = any(
                    hasattr(c, "rotated")
                    or hasattr(c, "_temporal_order")
                    or getattr(c, "is_paged_batch", False)
                    or getattr(c, "kv_quant_scheme", None) == "kvarn"
                    for c in _leaf_caches(inj_cache)
                )
                if _needs_shared_kv and not gated and inj_skv is not None:
                    if (
                        inj_has_paged
                        or inj_has_dense_hybrid
                        or _shared_kv_has_paged_view(inj_skv)
                    ):
                        inj_reread = _mtp_shared_kv_from_prompt_cache(
                            lm, inj_cache, prefix_align_paged_batch=True
                        )
                        if inj_reread:
                            # Detach any zero-copy B=1 slab views before
                            # _join_injected_caches may release inj_cache.
                            inj_skv = (
                                _materialize_shared_kv(inj_reread, detach=True)
                                if inj_has_paged
                                else inj_reread
                            )
                        else:
                            inj_valid = (
                                mx.array(
                                    [max(0, int(o)) for o in inj_offs]
                                )
                                if inj_offs is not None and len(inj_offs) == B_new
                                else inj_offset
                            )
                            inj_skv = _materialize_shared_kv(
                                inj_skv,
                                left_align=True,
                                left_padding=inj_lp,
                                kv_valid_len=inj_valid,
                                detach=inj_has_paged,
                            )
                if _needs_shared_kv and not gated and has_paged_layers(prompt_cache):
                    # Detach live shared_kv and drafter._shared_kv before
                    # _join_injected_caches lifts/converts prompt_cache and
                    # releases surviving rows' slab pages.
                    cur_d_skv = getattr(drafter, "_shared_kv", None)
                    if isinstance(cur_d_skv, dict) and cur_d_skv:
                        detached_live = _materialize_shared_kv(
                            cur_d_skv, detach=True
                        )
                        if isinstance(shared_kv, dict):
                            shared_kv.clear()
                            shared_kv.update(detached_live)
                        drafter._shared_kv = detached_live
                    elif isinstance(shared_kv, dict) and shared_kv:
                        detached_live = _materialize_shared_kv(
                            shared_kv, detach=True
                        )
                        shared_kv.clear()
                        shared_kv.update(detached_live)
                row_deltas = _join_deltas(
                    row_deltas, len(active_idx),
                    _row_deltas(inj.get("rope_deltas"), B_new), B_new)
                _join_injected_caches(prompt_cache, inj_cache)
                _buffer_mtp_target_cache(
                    prompt_cache, drafter, draft_block_size, paged_fallback_only=True
                )
                if ring is not None and ring.cap is not None:
                    # A row joining a parked batch: its prompt's trailing
                    # positions start its ring.
                    for row in range(B_new):
                        toks = hid = None
                        if (inj.get("hidden") is not None
                                and inj.get("prompt_tokens") is not None):
                            toks, hid = _strip_row(
                                inj["prompt_tokens"], inj["hidden"], inj_lp,
                                row)
                        ring.add_row(None if toks is None else toks[0],
                                     None if hid is None else hid[0])

                # hidden is None while un-armed (arm-from-capture entry):
                # the drafter holds no state to inject into, and the capture
                # round will build hidden/shared-KV for every row at once.
                if mixed and not need_arm:
                    for row in range(B_new):
                        toks, hid = None, None
                        if inj.get("hidden") is not None:
                            toks, hid = _strip_row(
                                inj.get("prompt_tokens"), inj["hidden"],
                                inj_lp, row)
                        _mixed_admit(
                            B_orig + row, toks, hid,
                            mx.array([int(inj["first_tokens_list"][row])],
                                     dtype=token_dtype),
                            seed_kv)
                elif not gated and hidden is not None and not mixed:
                    inject_fn = getattr(drafter, "inject_rows", None)
                    if callable(inject_fn):
                        # A drafter that keeps rows apart starts the row
                        # from the head KV its prefill streamed; the
                        # capture then holds only the unstreamed tail.
                        inject_fn(
                            inj["prompt_tokens"], inj["hidden"],
                            inj["first_tokens"], draft_sampler,
                            token_dtype, greedy=True,
                            **({"seed_kv": seed_kv} if seed_kv else {}))

                    inj_hidden = inj["hidden"]
                    if inj_hidden.shape[1] > 1:
                        inj_hidden = inj_hidden[:, -1:, :]
                    inj_hidden = _mtp_draft_hidden(lm, inj_hidden)
                    hidden = mx.concatenate([hidden, inj_hidden], axis=0)

                # A solo-prefilled injected cache may carry a thinking-budget
                # stash; batched rows cannot honor it, so warn and drop.
                if inj_hook is not None and getattr(
                        inj_hook, "budget", None) is not None:
                    print("[thinking-budget] dropped: request joined a "
                          "batched MTP generation", file=sys.stderr,
                          flush=True)
                drop_mtp_hook(inj_hook, warn=True)

                # Entries without per-row budgets (older producers, test
                # fakes) inherit the host scalar, the pre-existing behavior.
                inj_max = inj.get("max_tokens") or [max_tokens] * B_new
                inj_uids = inj.get("uids") or [None] * B_new
                inj_rows = list(inj.get("row_procs") or ())
                inj_rows += [None] * (B_new - len(inj_rows))
                for row in range(B_new):
                    rp = inj_rows[row]
                    if rp is not None:
                        rp.start(int(inj["first_tokens_list"][row]))
                    row_procs.append(rp)
                    row_uids.append(inj_uids[row])
                    b.append(int(inj["first_tokens_list"][row]))
                    row_off = (
                        max(0, int(inj_offs[row]))
                        if (inj_offs is not None and len(inj_offs) == B_new)
                        else inj_offset
                    )
                    positions.append(row_off)
                    emitted.append(1)
                    finished.append(False)
                    active_idx.append(B_orig)
                    retire_ctxs.append(inj_ctx if row == 0 else None)
                    gen_rows.append([int(inj["first_tokens_list"][row])])
                    retired.append(False)
                    max_tok.append(int(inj_max[row]))
                    B_orig += 1

                if _needs_shared_kv and not gated and shared_kv is not None:
                    # The old raw batch-axis concat crashed on ragged seq
                    # and, when set_shared_kv had normalized into a copy,
                    # never reached the drafter anyway -- whose stored
                    # view, position, and kv_valid_len all stay at the
                    # old width until re-set.
                    positions_active = [positions[i] for i in active_idx]
                    _merge_injected_shared_kv(
                        drafter, shared_kv, inj_skv,
                        len(active_idx) - B_new, B_new, positions_active)
                    drafter.set_shared_kv(
                        shared_kv, kv_offset=max(positions_active),
                        position=_mtp_draft_position(
                            mx.array(positions_active)),
                        kv_valid_len=mx.array(positions_active),
                        left_padding=None)
            if any(_is_kvarn_batch(c) for c in _leaf_caches(prompt_cache)):
                # The live cache may have been a single-stream kvarn row
                # lifted onto the batch route by this admission.
                block_total = _kvarn_block_clamp(block_total, len(active_idx))
            # The session header logged the budget at generator start;
            # adopted rows carry their own, so note the new effective max.
            _round_log_note(
                f"inject rows={B_orig - n_before} maxtok={max(max_tok)}")
            gen_inj.clear()
        # end injection

    _round_log_session(max(positions) if positions else 0, max_tokens)
    _prev_end = time.perf_counter()
    park = _BatchPark(lm) if park_on else None
    parked_batch = formed_parked
    # A parked batch's steps keep their capture to re-arm warm.
    ring = (ParkRing(_PARK_RING) if park is not None and _PARK_RING
            and getattr(lm, "plain_step_capture", False)
            and callable(prefill_draft) else None)
    # As in the B=1 loop: a deferred prefill clear runs at the first
    # round's end.
    _last_clear = (sum(emitted) - 256 if deferred_clear.pending()
                   else sum(emitted))
    while len(active_idx) > 0:
        _drain_injections()
        # Env can be lowered on a live server (per-round read, like the pacing
        # ratio), so re-check even without an admission.
        if not gated and cap and not mixed and len(active_idx) > cap:
            _trip_width_gate(len(active_idx))
        elif (not gated and park is not None and len(active_idx) >= 2
                and park.never(len(active_idx))):
            # A row left the batch at a width no acceptance wins.
            parked_batch = True
            _trip_width_gate(len(active_idx), "no acceptance beats plain "
                             "decode at this width; plain decode")
        # Resume: a gated batch drained back under the cap re-enters
        # speculation via a capture round. The gated double buffer holds a
        # dispatched next step whose input KV is already in the cache, so it
        # must be consumed, never discarded: one more plain round runs
        # without re-dispatching, and the round after that arms.
        dispatch_next = not _inject_hold
        _inject_hold = False
        if gated and not packed_gate and _resume_ready():
            if _gated_pending is None:
                gated = False
                parked_batch = False
                if park is not None:
                    park.rearm()
                need_arm = True
                _one_row_relayout()
                _log_width_cap_once(
                    f"resume: B={len(active_idx)} <= cap={cap}; "
                    f"re-arming drafter")
            else:
                dispatch_next = False
        n_active = len(active_idx)
        mixed_round = None
        if row_ends_on and not gated:
            _row_ends.arm(prompt_cache)
            _row_ends.arm(getattr(drafter, "_cache", None))
        # Every round reads the active rows' own settings.
        eff, greedy, want, round_k = _round_rows()
        _walk_sampler = eff
        round_rl = None
        rl_rows: list[int] = []

        # ^T/budget forced close: only for a single armed row (see the
        # docstring). take_forced consumes a pending ^T request, so it must
        # not be consulted in an ineligible state; a budget trip re-fires at
        # the next boundary on its own, so deferring through a gated or
        # arm-capture round is safe. B_orig == 1 is a tripwire: admission is
        # the only widening path and it drops the hook first, but a violation
        # would be a verify shape crash, not a soft degrade.
        forced = None
        if (thinking_hook is not None and n_active == 1 and B_orig == 1
                and not gated and not need_arm and hidden is not None
                and (not mixed or spec == active_idx)):
            forced = _next_forced_chunk(
                thinking_hook, forced_queue, block_total)
            if forced is not None:
                budget_left = (max_tok[active_idx[0]]
                               - emitted[active_idx[0]])
                if budget_left < len(forced):
                    forced = forced[:max(1, budget_left)]
                    forced_queue.clear()

        kind = ("plain" if gated else "arm" if need_arm
                else "forced" if forced is not None
                else "mixed" if mixed else "spec")
        if gated:
            # Plain decode round, double-buffered the way stock
            # GenerationBatch._step is: dispatch the NEXT round's forward from
            # this round's still-lazy tokens, then block on this round's. The
            # CPU graph build for round N+1 overlaps the GPU running round N
            # instead of serializing behind it.
            _t0 = time.perf_counter()
            _gap = (_t0 - _prev_end) * 1e3 if _prev_end else 0.0
            if _SHAPE_DEBUG:
                _log_cache_shape_once("gated", prompt_cache, n_active)
            has_procs = _has_row_procs()
            # A parked batch under the cap keeps each step's capture; any
            # other plain step breaks the ring's run of positions.
            keep = (ring is not None and parked_batch
                    and (not cap or n_active <= cap)
                    and not park.never(n_active))
            if ring is not None and not keep:
                ring.clear()
            step_kw = dict(step_greedy=greedy, step_sampler=eff,
                           step_lp=bool(want), step_k=round_k, capture=keep)
            if _gated_pending is None:
                # Prime: first gated round, or the batch shape just changed.
                # Costs one un-overlapped forward, amortized over every round
                # until the next structural change.
                _gated_pending = _gated_step(
                    mx.array([b[active_idx[j]] for j in range(n_active)],
                             dtype=token_dtype),
                    _round_procs([[]] * n_active) if has_procs else None,
                    base_pos=[emitted[o] for o in active_idx], **step_kw)
                mx.async_eval(*_pending_arrays(_gated_pending))
            toks, round_rl = _gated_pending
            if round_rl is not None:
                rl_rows = list(range(n_active))
            # Rows are independent within a decode step, so a row that turns
            # out to finish this round only wastes its own lookahead; the
            # keep_mx filter below slices it back out. The extra KV position
            # this leaves in the cache is past every retirement's store_len
            # (retirement is driven by `positions`, not the cache offset) and
            # nothing reads the cache offset while gated.
            if dispatch_next and not has_procs:
                # This round's token is not booked yet: the next one's
                # position is one past it.
                _gated_pending = _gated_step(
                    toks, base_pos=[emitted[o] + 1 for o in active_idx],
                    **step_kw)
                mx.async_eval(*_pending_arrays(_gated_pending))
            else:
                _gated_pending = None
            # Under GMLX_ROUND_PROFILE the columns read as dispatch (CPU build
            # of round N+1) / wait (GPU finishing round N) / emit-prep instead
            # of draft / verify / walk.
            _td = time.perf_counter() if _ROUND_PROFILE else _t0
            mx.eval(toks)
            _tv = time.perf_counter() if _ROUND_PROFILE else _t0
            bs = 1
            accepted_list = [0] * n_active
            log_rows = []
            new_tokens_list = [[int(t)] for t in toks.tolist()]
            _t1 = time.perf_counter()
        elif need_arm:
            need_arm = False
            _t0 = time.perf_counter()
            _gap = (_t0 - _prev_end) * 1e3 if _prev_end else 0.0
            bs = 1
            max_a = 0
            accepted_list, new_tokens_list, verify, round_rl = _arm_capture(
                want, round_k)
            rl_rows = list(want)
            log_rows = []
            _td = _tv = time.perf_counter() if _ROUND_PROFILE else _t0
            _t1 = time.perf_counter()
        elif forced is not None:
            # Forced close chunk: commit the known ids as one fully accepted
            # verify round (no draft; see the scalar loop's forced round).
            # Every seam below (delivery, retire, shared-kv slide) runs
            # unchanged; rollback is skipped because nothing was rejected.
            stoch_stash.clear()
            _t0 = time.perf_counter()
            _gap = (_t0 - _prev_end) * 1e3 if _prev_end else 0.0
            bs = len(forced)
            b_arr = mx.array([b[active_idx[0]]], dtype=token_dtype)
            draft_tokens = mx.array([forced[:-1]], dtype=token_dtype)
            _td = time.perf_counter() if _ROUND_PROFILE else _t0
            # A forced round is a target forward like any verify: the per-row
            # LoRA vector must be published for it (rows mode raises on an
            # unpublished forward).
            with mx.stream(generation_stream), \
                    lora_rows.published([row_uids[i] for i in active_idx]):
                verify_input = mx.concatenate(
                    [b_arr[:, None], draft_tokens], axis=1)
                verify = _mtp_verify_target(
                    lm, verify_input, prompt_cache, verify_sampler,
                    sample_target_tokens=greedy and not want,
                    rope_deltas=row_deltas,
                    need_shared_kv=_batch_need_shared_kv())
            round_rl = _round_logprobs(verify, want, round_k, draft_tokens)
            rl_rows = list(want)
            if _ROUND_PROFILE:
                mx.eval(verify.hidden)
            _tv = time.perf_counter() if _ROUND_PROFILE else _t0
            accepted_list = [bs - 1]
            log_rows = []
            new_tokens_list = [list(forced)]
            max_a = bs - 1
            _t1 = time.perf_counter()
            sampler_rng.target_sampled(sync_draft=True)
            # Forced rounds drafted nothing; recording them would skew
            # accept stats and the adaptive block sizing.
            _spec_accept(verify.hidden, draft_tokens, accepted_list,
                         new_tokens_list)
            hidden = _mtp_draft_hidden(lm, verify.hidden[:, -1:, :])
        elif mixed:
            # Mixed round: the speculating rows draft, every other row
            # pads its block with its bonus token, and one verify forward
            # covers the whole batch. See the docstring.
            _t0 = time.perf_counter()
            _gap = (_t0 - _prev_end) * 1e3 if _prev_end else 0.0
            pos_of = {o: j for j, o in enumerate(active_idx)}
            spec_j = [pos_of[o] for o in spec]
            b_arr = mx.array([b[o] for o in active_idx], dtype=token_dtype)
            bs = 1
            draft_spec = None
            if spec:
                remaining = [max(1, max_tok[o] - emitted[o] + 1) for o in spec]
                bs = _mtp_next_block_size(
                    drafter, block_total, configured_block_total,
                    min(remaining))
                if n_active > len(spec):
                    bs = min(bs, _mixed_block(block_total, n_active))
            if bs > 1:
                draft_spec = sampler_rng.draft_tokens(
                    _draft_block, b_arr[mx.array(spec_j, dtype=mx.int32)],
                    hidden, None, bs, draft_sampler, token_dtype,
                    **draft_kwargs)
                bs = int(draft_spec.shape[1]) + 1
            n_draft = bs - 1
            draft_tokens = mx.broadcast_to(b_arr[:, None], (n_active, n_draft))
            if draft_spec is not None and n_draft > 0:
                if spec_j == list(range(n_active)):
                    draft_tokens = draft_spec
                else:
                    row_of = [0] * n_active
                    for i, j in enumerate(spec_j):
                        row_of[j] = i
                    spec_set = set(spec_j)
                    is_spec = mx.array([j in spec_set for j in range(n_active)])
                    draft_tokens = mx.where(
                        is_spec[:, None],
                        draft_spec[mx.array(row_of, dtype=mx.int32)],
                        draft_tokens)
            draft_tokens = draft_tokens.astype(token_dtype)
            if _ROUND_PROFILE:
                mx.eval(draft_tokens)
            _td = time.perf_counter()

            has_procs = _has_row_procs()
            with mx.stream(generation_stream), \
                    lora_rows.published([row_uids[i] for i in active_idx]):
                verify_input = mx.concatenate(
                    [b_arr[:, None], draft_tokens], axis=1)
                verify = _mtp_verify_target(
                    lm, verify_input, prompt_cache, verify_sampler,
                    sample_target_tokens=greedy and not has_procs and not want,
                    rope_deltas=row_deltas,
                    need_shared_kv=_batch_need_shared_kv())
            if not greedy and row_sampler is not None:
                verify.target_tokens = None
            round_rl = _round_logprobs(verify, want, round_k, draft_tokens)
            rl_rows = list(want)
            if _ROUND_PROFILE:
                mx.eval(verify.hidden)
            _tv = time.perf_counter()

            process = None
            if has_procs:
                mx.async_eval(verify.hidden)
                process = _round_procs(draft_tokens.tolist())
            budgets = [max_tok[o] - emitted[o] for o in active_idx]
            stoch_j = (spec_j[0] if mixed_stoch and len(spec) == 1
                       and n_draft > 0 and eff is not None
                       and not isinstance(eff, RowSampler)
                       and _stoch_supported_sampler(eff) else None)
            accepted_list, new_tokens_list = _mixed_walk(
                lm, verify, draft_tokens, _walk_sampler, budgets,
                stoch_row=stoch_j, q_rows=list(stoch_stash), process=process,
                cut=_take_cut(draft_kwargs),
                **_drafter_typical_kw(drafter))
            stoch_stash.clear()
            _t1 = time.perf_counter()
            sampler_rng.target_sampled(sync_draft=True)
            max_a = max(accepted_list)
            # Plain rows' pads are not drafts: the round log counts the
            # speculating rows only.
            log_rows = list(spec_j) if n_draft > 0 else []
            if spec:
                acc_s = [accepted_list[j] for j in spec_j]
                new_s = [new_tokens_list[j] for j in spec_j]
                if n_draft > 0:
                    # Plain rows stay out of the accept stats: a pad that
                    # matched is not the drafter's acceptance.
                    _record_speculative_round(
                        drafter, sum(acc_s) / len(acc_s), n_draft)
                if spec_j == list(range(n_active)):
                    vh = verify.hidden
                else:
                    vh = verify.hidden[mx.array(spec_j, dtype=mx.int32)]
                _spec_accept(
                    vh, draft_spec if draft_spec is not None
                    else mx.zeros((len(spec), 0), dtype=token_dtype),
                    acc_s, new_s)
                hidden = _mtp_draft_hidden(
                    lm, vh[mx.arange(len(spec)),
                           mx.array(acc_s, dtype=mx.int32)][:, None])
            if parked:
                for j, o in enumerate(active_idx):
                    ctx = parked.get(o)
                    if ctx is not None:
                        drafter.row_context_ingest(
                            ctx, verify.hidden[j:j + 1],
                            new_tokens_list[j], accepted_list[j])
                _eval_parked(drafter, parked.values())
            mixed_round = (verify, verify_input, accepted_list,
                           new_tokens_list, list(active_idx))
        else:
            remaining = [
                max(1, max_tok[active_idx[j]] - emitted[active_idx[j]] + 1)
                for j in range(n_active)]
            bs = _mtp_next_block_size(
                drafter, block_total, configured_block_total, min(remaining))
            if bs <= 1:
                break

            _t0 = time.perf_counter()
            _gap = (_t0 - _prev_end) * 1e3 if _prev_end else 0.0
            b_active = [b[active_idx[j]] for j in range(n_active)]
            b_arr = mx.array(b_active, dtype=token_dtype)

            batch_stoch = (
                _STOCH_ACCEPT
                and not greedy
                and not _uniform_accept
                and n_active >= 2
                and eff is not None
                and not isinstance(eff, RowSampler)
                and not getattr(eff, "_kq_row_seeds", None)
                and _stoch_supported_sampler(eff)
                and bool(getattr(drafter, "stochastic_draft", True))
                and bool(getattr(drafter, "supports_batch_stoch", False))
            )
            batch_q: list = []
            b_draft_kwargs = dict(draft_kwargs)
            b_draft_sampler = draft_sampler
            if batch_stoch:
                from .drafter_protocol import DraftStash

                b_draft_kwargs["greedy"] = False
                b_draft_kwargs["stash"] = DraftStash(q=batch_q)
                b_draft_sampler = eff

            if has_paged_layers(prompt_cache):
                from gmlx.cache.paged_kv import (
                    _walk_paged_leases as _walk_leases_b,
                    prepare_paged_capacity as _prepare_paged_capacity_b,
                )

                _leases_before_b = (
                    [
                        (id(ls), ls.layout_version, ls.released)
                        for ls in _walk_leases_b(prompt_cache)
                    ]
                    if _needs_shared_kv
                    else None
                )
                _prepare_paged_capacity_b(
                    prompt_cache, max(bs, 2), stream=generation_stream
                )
                if _needs_shared_kv:
                    _leases_after_b = [
                        (id(ls), ls.layout_version, ls.released)
                        for ls in _walk_leases_b(prompt_cache)
                    ]
                    if _leases_after_b != _leases_before_b:
                        _reread_pb = _mtp_shared_kv_from_prompt_cache(
                            lm,
                            prompt_cache,
                            prefix_align_paged_batch=True,
                        )
                        if _reread_pb:
                            if isinstance(shared_kv, dict):
                                shared_kv.clear()
                                shared_kv.update(_reread_pb)
                            positions_active_b = [
                                positions[i] for i in active_idx
                            ]
                            if len(active_idx) > 1:
                                pos_b: Any = _mtp_draft_position(
                                    mx.array(positions_active_b)
                                )
                                vlen_b: Any = mx.array(positions_active_b)
                            else:
                                pos_b = _mtp_draft_position(
                                    positions_active_b[0]
                                )
                                vlen_b = positions_active_b[0]
                            drafter.set_shared_kv(
                                _reread_pb,
                                kv_offset=max(positions_active_b),
                                position=pos_b,
                                kv_valid_len=vlen_b,
                                left_padding=None,
                            )
                        _reread_pb = None

            draft_tokens = sampler_rng.draft_tokens(
                _draft_block, b_arr, hidden, None, bs, b_draft_sampler,
                token_dtype, **b_draft_kwargs)
            # Actual draft width (drafters may return fewer than requested);
            # see the scalar round.
            bs = int(draft_tokens.shape[1]) + 1
            if _ROUND_PROFILE:
                mx.eval(draft_tokens)
            elif (
                _needs_shared_kv
                and len(active_idx) == 1
                and has_paged_layers(prompt_cache)
            ):
                # Submit lazy draft graph before verify mutates B=1 slabs so
                # any emergency fallback drain synchronizes past draft reads.
                mx.async_eval(draft_tokens)
            _td = time.perf_counter()

            has_procs = _has_row_procs()
            with mx.stream(generation_stream), \
                    lora_rows.published([row_uids[i] for i in active_idx]):
                verify_input = mx.concatenate(
                    [b_arr[:, None], draft_tokens], axis=1)
                verify = _mtp_verify_target(
                    lm, verify_input, prompt_cache, verify_sampler,
                    sample_target_tokens=greedy and not has_procs and not want,
                    rope_deltas=row_deltas,
                    need_shared_kv=_batch_need_shared_kv())
            if not greedy and row_sampler is not None:
                verify.target_tokens = None
            round_rl = _round_logprobs(verify, want, round_k, draft_tokens)
            rl_rows = list(want)
            if _ROUND_PROFILE:
                mx.eval(verify.hidden)
            _tv = time.perf_counter()

            process = None
            if has_procs:
                # Dispatch the verify, then plan the round on the host
                # while it runs. Only the drafts must be ready.
                mx.async_eval(verify.hidden)
                process = _round_procs(draft_tokens.tolist())

            budgets = [
                max_tok[active_idx[j]] - emitted[active_idx[j]]
                for j in range(n_active)]
            if batch_stoch and len(batch_q) == bs - 1:
                accepted_list, new_tokens_list = _stoch_walk_batch(
                    lm, verify, draft_tokens, eff, budgets, batch_q,
                    process=process,
                    **_drafter_typical_kw(drafter))
            else:
                accepted_list, new_tokens_list = _coupled_walk_batch(
                    lm, verify, draft_tokens, _walk_sampler, budgets,
                    uniform=_uniform_accept, process=process,
                    base_pos=[emitted[o] for o in active_idx])
            log_rows = list(range(n_active))
            _t1 = time.perf_counter()
            sampler_rng.target_sampled(sync_draft=True)
            # Gated rounds stay out of the accept stats: 0-accept plain rounds
            # would dilute the acceptance rate the server reports.
            _record_speculative_round(
                drafter,
                sum(accepted_list) / len(accepted_list),
                bs - 1)

            max_a = max(accepted_list)

            _spec_accept(verify.hidden, draft_tokens, accepted_list,
                         new_tokens_list)

            if max_a < bs - 1 or any(a < max_a for a in accepted_list):
                row_idx = mx.arange(n_active)
                col_idx = mx.array(accepted_list)
                hidden = verify.hidden[row_idx, col_idx, :][:, None, :]
            else:
                hidden = verify.hidden[:, -1:, :]
            hidden = _mtp_draft_hidden(lm, hidden)

        for j in range(n_active):
            rp = row_procs[active_idx[j]]
            if rp is not None and not finished[active_idx[j]]:
                rp.commit(new_tokens_list[j])

        max_new = max(len(nt) for nt in new_tokens_list) if new_tokens_list else 0
        row_lp: list = [None] * n_active
        if round_rl is not None:
            ents = round_rl.entries([new_tokens_list[j] for j in rl_rows])
            for w, j in enumerate(rl_rows):
                row_lp[j] = ents[w]
        _held = 0.0
        for pos in range(max_new):
            tokens_out: list[int | None] = [None] * B_orig
            lp_out: list | None = [None] * B_orig if round_rl is not None else None
            for j in range(n_active):
                orig = active_idx[j]
                if pos < len(new_tokens_list[j]) and not finished[orig]:
                    tok = new_tokens_list[j][pos]
                    if thinking_hook is not None and n_active == 1:
                        thinking_hook.observe(tok)
                    tokens_out[orig] = tok
                    if lp_out is not None and row_lp[j] is not None:
                        lp_out[orig] = row_lp[j][pos]
                    gen_rows[orig].append(tok)
                    emitted[orig] += 1
                    if emitted[orig] >= max_tok[orig]:
                        finished[orig] = True
                    if eos_token_ids is not None and tok in eos_token_ids:
                        finished[orig] = True
                    if stop_check is not None and stop_check(orig, tok):
                        finished[orig] = True
            meta = {"round_pos": pos, "round_len": max_new}
            if lp_out is not None:
                meta["logprobs"] = lp_out
            _ty = time.perf_counter()
            yield tokens_out, meta
            # The consumer's work while it holds the round is the host's.
            _held += time.perf_counter() - _ty
        _t2 = time.perf_counter()

        for j in range(n_active):
            orig = active_idx[j]
            if new_tokens_list[j]:
                b[orig] = new_tokens_list[j][-1]
            positions[orig] = positions[orig] + accepted_list[j] + 1

        did_rollback = False
        if any(a < bs - 1 for a in accepted_list) and _has_rollback:
            with mx.stream(generation_stream):
                # A lone row passes its int, a batch the per-row list.
                # Targets whose hook cannot trim ragged rows arrive with
                # uniform accepts (_uniform_batch_accept).
                acc = accepted_list[0] if n_active == 1 else accepted_list
                _rollback_fn(prompt_cache, verify.gdn_states, acc, bs)
            did_rollback = True

        from gmlx.cache.paged_kv import commit_prompt_cache, has_paged_layers

        _has_paged_batch = has_paged_layers(prompt_cache)
        _has_dense_hybrid_batch = any(
            hasattr(c, "rotated")
            or getattr(c, "is_paged_batch", False)
            or getattr(c, "kv_quant_scheme", None) == "kvarn"
            for c in _leaf_caches(prompt_cache)
        )
        _shared_kv_pre_aligned = False
        if _needs_shared_kv and not gated:
            rejected_global = bs - (max_a + 1)
            pre_filter_positions = [
                positions[active_idx[j]] for j in range(n_active)
            ]
            if (
                _has_paged_batch
                or _has_dense_hybrid_batch
                or not verify.shared_kv_states
            ):
                if _has_paged_batch:
                    # Commit first so expired front pages pop (and audit-fill)
                    # before re-reading per-layer prefix-aligned K/V from cache.
                    commit_prompt_cache(prompt_cache, stream=generation_stream)
                reread = _mtp_shared_kv_from_prompt_cache(
                    lm, prompt_cache, prefix_align_paged_batch=True
                )
                if reread:
                    next_shared_kv = reread
                    _shared_kv_pre_aligned = True
                else:
                    next_shared_kv = _slice_shared_kv_batch(
                        verify.shared_kv_states, rejected_global,
                        accepted_list, max_a,
                        already_rolled_back=did_rollback,
                        pre_filter_positions=pre_filter_positions,
                        prefix_align=True)
                    _shared_kv_pre_aligned = True
                reread = None
                verify.shared_kv_states = {}
            elif rejected_global > 0 and n_active == 1:
                reread = _mtp_shared_kv_from_prompt_cache(lm, prompt_cache)
                if reread:
                    next_shared_kv = reread
                else:
                    next_shared_kv = _slice_shared_kv_batch(
                        verify.shared_kv_states, rejected_global,
                        accepted_list, max_a,
                        already_rolled_back=did_rollback,
                        pre_filter_positions=pre_filter_positions,
                        prefix_align=_shared_kv_has_paged_view(
                            verify.shared_kv_states
                        ))
                    if _shared_kv_has_paged_view(verify.shared_kv_states):
                        _shared_kv_pre_aligned = True
                reread = None
                verify.shared_kv_states = {}
            else:
                need_align = _shared_kv_has_paged_view(
                    verify.shared_kv_states
                ) or (
                    n_active > 1
                    and any(finished[active_idx[j]] for j in range(n_active))
                )
                next_shared_kv = _slice_shared_kv_batch(
                    verify.shared_kv_states, rejected_global,
                    accepted_list, max_a,
                    already_rolled_back=did_rollback,
                    pre_filter_positions=pre_filter_positions,
                    prefix_align=need_align)
                if need_align:
                    _shared_kv_pre_aligned = True
                verify.shared_kv_states = {}
            # Track the freshest slice so an injection merge has a live
            # fallback dict (an armed-from-capture generator starts with
            # shared_kv=None; the prefill-armed one would go stale).
            shared_kv = next_shared_kv
        else:
            next_shared_kv = shared_kv

        if not (_needs_shared_kv and not gated and _has_paged_batch):
            commit_prompt_cache(prompt_cache, stream=generation_stream)

        # Retire finished rows into the shared APC while their KV is still in
        # the batch cache (the filter below drops it). Runs after this
        # round's rollback, so per-row content is clean up to positions[orig].
        for j in range(n_active):
            orig = active_idx[j]
            if finished[orig] and not retired[orig]:
                retired[orig] = True
                if retire_ctxs[orig] is not None:
                    _retire_batch_row(
                        model, prompt_cache, j, retire_ctxs[orig],
                        gen_rows[orig], positions[orig])
                    retire_ctxs[orig] = None

        if all(finished[active_idx[j]] for j in range(n_active)):
            # The yield above is the generator's only suspension point, so an
            # injection queued during this round would otherwise be stranded:
            # its request stalls after its first token and the stale entry is
            # adopted by an unrelated later batch's first-round drain. Drop
            # the finished rows and adopt the injections as the new batch.
            if not getattr(model, "_generator_injections", None) or not all(
                    hasattr(c, "filter") for c in prompt_cache):
                break
            empty = mx.array([], dtype=mx.int32)
            empty_skv = None
            if (
                _needs_shared_kv
                and not mixed
                and not gated
                and isinstance(next_shared_kv, dict)
            ):
                empty_skv = {
                    k: (
                        mx.zeros(
                            (0, K_next.shape[1], 0, K_next.shape[3]),
                            dtype=K_next.dtype,
                        ),
                        mx.zeros(
                            (0, V_next.shape[1], 0, V_next.shape[3]),
                            dtype=V_next.dtype,
                        ),
                    )
                    for k, (K_next, V_next) in next_shared_kv.items()
                }
                K_next = None
                V_next = None
            empty_hidden = (
                mx.zeros((0,) + tuple(hidden.shape[1:]), dtype=hidden.dtype)
                if (not mixed and not gated and hidden is not None)
                else None
            )
            _release_drafter_shared_kv(drafter)
            shared_kv = None
            next_shared_kv = None
            verify = None
            mixed_round = None
            hidden = None
            _filter_batch_rows_empty(prompt_cache)
            if row_deltas is not None:
                row_deltas = row_deltas[:0]
            _gated_pending = None  # adopted batch re-primes at its own width
            if ring is not None:
                ring.clear()
            if mixed:
                # The drafter's live rows are dead; the next admission seeds
                # it afresh.
                spec = []
                parked.clear()
                stoch_stash.clear()
                hidden = None
                shared_kv = None
            elif not gated:
                _filter_drafter = getattr(drafter, "filter_batch", None)
                if callable(_filter_drafter):
                    _filter_drafter(empty)
                hidden = empty_hidden
                shared_kv = empty_skv
            else:
                shared_kv = None
            empty_hidden = None
            empty_skv = None
            # The hook's row is finished: its budget contract is over. Clear
            # silently (no drop note) so the hook cannot leak onto the
            # adopted request and a leftover forced queue cannot stall the
            # admission deferral in _drain_injections.
            thinking_hook = None
            forced_queue.clear()
            active_idx = []
            _drain_injections()
            if not active_idx:
                break
            continue
        cache_filterable = all(hasattr(c, "filter") for c in prompt_cache)
        if cache_filterable:
            keep_slots = [
                j for j in range(n_active) if not finished[active_idx[j]]]
            if len(keep_slots) < n_active:
                keep_mx = mx.array(keep_slots, dtype=mx.int32)
                _filter_batch_rows(prompt_cache, keep_mx)
                if row_deltas is not None:
                    row_deltas = row_deltas[keep_mx]
                if ring is not None:
                    ring.keep_rows(keep_slots)
                if _gated_pending is not None:
                    # Same row order as the cache filter, so the dispatched
                    # lookahead stays aligned with the surviving rows.
                    p_toks, p_rl = _gated_pending
                    _gated_pending = (
                        p_toks[keep_mx],
                        p_rl.select(keep_slots) if p_rl is not None else None)
                if mixed:
                    _mixed_filter()
                elif not gated:
                    filter_drafter = getattr(drafter, "filter_batch", None)
                    if callable(filter_drafter):
                        filter_drafter(keep_mx)
                    hidden = hidden[keep_mx]
                    if _needs_shared_kv and isinstance(next_shared_kv, dict):
                        for k in next_shared_kv:
                            K_next, V_next = next_shared_kv[k]
                            next_shared_kv[k] = (
                                K_next[keep_mx], V_next[keep_mx])
                        K_next = None
                        V_next = None
                active_idx = [active_idx[j] for j in keep_slots]

        if mixed and mixed_round is not None:
            _mixed_promote(mixed_round)
        mixed_round = None
        verify = None

        if _needs_shared_kv and not gated and not mixed:
            positions_active = [positions[i] for i in active_idx]
            new_kv_offset = max(positions_active) if positions_active else 0
            drafter.set_shared_kv(
                next_shared_kv, kv_offset=new_kv_offset,
                position=_mtp_draft_position(mx.array(positions_active)),
                kv_valid_len=mx.array(positions_active),
                left_padding=(
                    None
                    if _shared_kv_pre_aligned
                    else _batch_left_padding(prompt_cache)
                ))
        next_shared_kv = None

        if sum(emitted) - _last_clear >= 256:
            deferred_clear.clear_now()
            _last_clear = sum(emitted)

        acc_log = ([accepted_list[j] for j in log_rows] if log_rows
                   else accepted_list)
        _round_log((_t1 - _t0) * 1e3, (_t2 - _t1) * 1e3,
                   (time.perf_counter() - _t2) * 1e3,
                   round(sum(acc_log) / len(acc_log), 2), bs,
                   draft_ms=(_td - _t0) * 1e3 if _ROUND_PROFILE else None,
                   verify_ms=(_tv - _td) * 1e3 if _ROUND_PROFILE else None,
                   walk_ms=(_t1 - _tv) * 1e3 if _ROUND_PROFILE else None,
                   gap_ms=_gap, rows=len(log_rows))
        _now = time.perf_counter()
        if park is not None and n_active >= 2 and len(active_idx) < 2:
            # The batch is down to one row this round: no verdict on it.
            park.rearm()
        elif park is not None and n_active >= 2:
            ms = (_now - _prev_end) * 1e3
            # Include book time (clear_cache / retire) so a GC or retirement
            # spike does not poison plain or speculative step medians.
            host = _gap + (_held + (_now - _t2)) * 1e3
            if kind == "plain" and parked_batch:
                park.plain_round(n_active, ms, host)
            elif kind == "plain":
                # A batch the cap gates, kept plain at a width no
                # acceptance wins, runs its verdict down too.
                park.never_step(n_active)
            elif kind == "spec" and not gated:
                # A width is bounded by the most its rows can emit, not by
                # the blocks this window happened to draft.
                ceiling = _batch_block_ceiling(drafter, block_total, n_active)
                lost = park.spec_round(
                    n_active, ms,
                    sum(len(t) for t in new_tokens_list) / n_active,
                    max(bs, ceiling) if ceiling else 0, host)
                if lost is not None:
                    parked_batch = True
                    # One line a width; the window's rate is in the round log.
                    _trip_width_gate(
                        n_active, "speculates slower than plain decode; "
                        "plain decode while parked")
        _prev_end = _now


def _strip_row(tokens, hidden: mx.array, left_padding, r: int):
    """Row ``r`` of a left-padded prefill capture without its padding:
    (tokens [1, L - pad] or None, hidden [1, n, ...]). The hidden covers the
    row's trailing positions, so only the padding inside it is dropped."""
    lp = 0
    if left_padding is not None and int(left_padding.size) > r:
        lp = int(left_padding[r].item())
    L = int(tokens.shape[1]) if tokens is not None else int(hidden.shape[1])
    h0 = max(0, lp - (L - int(hidden.shape[1])))
    return (tokens[r:r + 1, lp:] if tokens is not None else None,
            hidden[r:r + 1, h0:])


def _eval_parked(drafter, contexts) -> None:
    """Dispatch the parked contexts' pending writes, so no graph grows
    across rounds."""
    state_fn = getattr(drafter, "row_context_state", None)
    if not callable(state_fn):
        return
    arrays: list[mx.array] = []
    for ctx in contexts:
        _append_arrays(state_fn(ctx), arrays)
    if arrays:
        mx.async_eval(*arrays)


def _batch_left_padding(prompt_cache: list) -> mx.array | None:
    """Extract left-padding from the first non-windowed KV batch cache,
    recursing into CacheList containers, skipping recurrent array and
    list-typed pooling caches, and falling back to windowed KV or minimal
    array-padded caches when none exists."""
    fallback_win = None
    fallback_other = None
    for c in _leaf_caches(prompt_cache):
        lp = getattr(c, "left_padding", None)
        if not isinstance(lp, mx.array):
            continue
        if hasattr(c, "advance") or (
            hasattr(c, "cache") and not hasattr(c, "keys")
        ):
            continue
        if not (hasattr(c, "keys") or getattr(c, "is_paged_batch", False)):
            if fallback_other is None:
                fallback_other = lp
            continue
        is_win = (
            getattr(c, "max_size", None) is not None
            or getattr(c, "is_paged_window", False)
            or hasattr(c, "rotated")
        )
        if not is_win:
            return lp
        if fallback_win is None:
            fallback_win = lp
    return fallback_win if fallback_win is not None else fallback_other


def _batch_row_offsets(prompt_cache: list) -> list | None:
    """Each row's cache offset from the first cache that keeps one a row."""
    for c in prompt_cache:
        off = getattr(c, "offset", None)
        if isinstance(off, mx.array) and off.ndim == 1:
            return [int(o) for o in off.tolist()]
    return None


def owned_server_rounds_batch(
    model,
    drafter,
    prompt_cache: list,
    hidden: mx.array | None,
    *,
    first_bonus: mx.array,
    max_tokens: int,
    sampler: Callable[[mx.array], mx.array] | None,
    shared_kv_states: dict | None,
    prompt_tokens: mx.array | None,
    draft_block_size: int | None = None,
    greedy_sampling: bool = False,
    stop_check: Callable[[int, int], bool] | None = None,
    eos_token_ids: set | None = None,
    row_ids: list[int] | None = None,
    rope_deltas: mx.array | None = None,
    row_settings=None,
    default_row=None,
    logprobs_cap: int = 0,
    row_uids: list | None = None,
    **_extra,
) -> Iterator[tuple[list[int | None], Any]]:
    """Decode-only owned MTP round for the serve path (batch size >= 2).

    Matches the run_speculative_server_rounds contract. B=1 serve uses
    owned_server_rounds (scalar fast-path); this is the batched counterpart.
    """
    lm = model.language_model if hasattr(model, "language_model") else model
    B = int(first_bonus.shape[0])
    b = first_bonus.reshape(-1).tolist()
    # Pop the retirement context before buffering (the swap-in kills the
    # stash attr; see owned_server_rounds). A single-request prefill that
    # enters the batch loop directly (the residency pool routes every
    # serve row here) retires its row like the scalar path does.
    retire_ctx0 = _pop_retire_ctx(prompt_cache) if B == 1 else None
    # Pop unconditionally (a stash must never survive into a later request);
    # honored only for a single-row batch.
    thinking_hook = _pop_thinking_hook(prompt_cache)
    row_procs = _pop_row_procs(prompt_cache)
    # Context copy runs in the scalar loop only; never let a stash outlive
    # its request.
    _pop_copy_prompt(prompt_cache)
    if thinking_hook is not None and B != 1:
        drop_mtp_hook(thinking_hook)
        thinking_hook = None
    elif thinking_hook is not None:
        thinking_hook.observe(b[0])  # the already-emitted first bonus
    _buffer_mtp_target_cache(prompt_cache, drafter, draft_block_size)
    eff_sampler = None if greedy_sampling else sampler
    # A preempted scalar generation rebuilt into this loop carries its real
    # emitted counts (the SpecBatch stop_check owns the hard budget; this
    # only keeps block sizing honest near the end).
    emitted = getattr(model, "_kq_rebuild_emitted", None)
    if emitted is not None:
        try:
            del model._kq_rebuild_emitted
        except AttributeError:
            pass
    if not emitted or len(emitted) != B:
        emitted = [1] * B
    # A preempted scalar generation's drafter, live for row 0 (admission
    # _preempt_scalar); popped so it can never reach a later batch.
    handoff = getattr(model, "_kq_preempt_handoff", None)
    if handoff is not None:
        try:
            del model._kq_preempt_handoff
        except AttributeError:
            pass
        if handoff.get("drafter") is None or hidden is not None or B != 1:
            handoff = None
    gen = None
    try:
        gen = _owned_decode_rounds_batch(
            model, drafter, lm, prompt_cache,
            hidden=hidden, b=b, shared_kv=shared_kv_states,
            seed_tokens=prompt_tokens,
            emitted=list(emitted), max_tokens=max_tokens,
            sampler=eff_sampler, draft_block_size=draft_block_size,
            stop_check=stop_check, eos_token_ids=eos_token_ids,
            row_ids=row_ids, retire_ctx0=retire_ctx0,
            thinking_hook=thinking_hook, row_procs=row_procs, handoff=handoff,
            rope_deltas=rope_deltas, row_settings=row_settings,
            default_row=default_row, lp_k=logprobs_cap, uids=row_uids)
        del (
            first_bonus,
            hidden,
            shared_kv_states,
            prompt_tokens,
            handoff,
            retire_ctx0,
            thinking_hook,
            row_procs,
            rope_deltas,
        )
        _extra.clear()
        yield from gen
    finally:
        gen = None
        from gmlx.cache.kv_cache import release_prompt_cache

        release_prompt_cache(prompt_cache)
