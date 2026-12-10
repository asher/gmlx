#!/usr/bin/env python3
"""MTP serve-path integration tests: prefill, APC, batching, injection.

Exercises the owned MTP engine through the same ``BatchGenerator`` ->
``PromptProcessingBatch`` -> ``SpeculativeGenerationBatch`` pipeline the
server uses.

``integration`` + ``slow``; skips unless ``KQUANT_TEST_MTP_GGUF`` points at a
GGUF with MTP support. For assistant-model drafters (gemma-4), also set
``KQUANT_TEST_MTP_DRAFT_GGUF`` to the companion drafter GGUF.
The target loads as an MTP ``gmlx run`` loads it: in memory when its
resident set fits, else with its experts streamed.
``KQUANT_TEST_MTP_STREAM=experts`` loads it as ``--stream-experts`` does:
the routed experts and any declared lookup table stream from the file, on
a model that fits too.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import warnings

import host_box
import process_state
import pytest

import mlx.core as mx


# The real-model tier: each test loads a model that only a large Mac holds,
# so it runs on this Mac (tests/host_box.py).
pytestmark = pytest.mark.integration

GREEDY = lambda x: mx.argmax(x, axis=-1)

N_DECODE = 16

_SEED = (
    "The history of science is a long and winding story, full of false "
    "starts, lucky accidents, and the slow accumulation of careful "
    "measurement. From the earliest observations of the night sky to the "
    "development of quantum mechanics, each generation has built upon the "
    "work of its predecessors, often in unexpected ways. "
)

_SEED_B = (
    "Mathematics provides the language in which the laws of physics are "
    "expressed, from the differential equations of classical mechanics to "
    "the abstract algebras of particle physics. Each new mathematical "
    "framework has opened doors that were previously invisible. "
)

_SEED_C = (
    "The ocean covers more than seventy percent of the Earth's surface and "
    "contains an estimated ninety-seven percent of all water. Its currents "
    "drive weather patterns, regulate temperature, and sustain ecosystems "
    "that remain largely unexplored by modern science. "
)

_SEED_D = (
    "The development of writing systems transformed human civilization by "
    "enabling the transmission of knowledge across generations without "
    "relying on oral tradition alone. From cuneiform tablets to digital "
    "text, each medium has shaped how ideas spread and evolve. "
)

_SEED_E = (
    "Volcanic eruptions have shaped the Earth's landscape for billions of "
    "years, building mountain ranges, creating fertile soils, and sometimes "
    "triggering mass extinctions that redirected the course of evolution "
    "in ways that geologists are still working to understand. "
)


@pytest.fixture(scope="session")
@host_box.gate
def mtp_gguf():
    path = os.environ.get("KQUANT_TEST_MTP_GGUF")
    if not path:
        pytest.skip("set KQUANT_TEST_MTP_GGUF to a GGUF with MTP support")
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        pytest.skip(f"KQUANT_TEST_MTP_GGUF={path!r} not found")
    return path


@pytest.fixture(scope="session")
@host_box.gate
def mtp_draft_gguf():
    path = os.environ.get("KQUANT_TEST_MTP_DRAFT_GGUF")
    if not path:
        return None
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        pytest.skip(f"KQUANT_TEST_MTP_DRAFT_GGUF={path!r} not found")
    return path


@pytest.fixture(scope="module")
def mtp_model(mtp_gguf, mtp_draft_gguf):
    from types import SimpleNamespace

    from gmlx.commands import cli
    from gmlx.spec.mtp_load import load_mtp_model
    from gmlx.stream.expert_streaming import _unwire
    from gmlx.stream.installs import release
    from gmlx.stream.table_stream import (force_table_stream,
                                          guard_resident_wire,
                                          stream_tables_for_memory,
                                          table_install_follows)

    # The load of an MTP `gmlx run`, through the CLI's own helpers in its
    # order: the wired cap decision and the table install declaration, the
    # check before the load (a resident set that does not fit streams its
    # experts), the stream latch and the buffer caps, the load, and the
    # placement. It leaves out the phase steps of the CLI's generate loops,
    # since the tests drive BatchGenerator. The latch, the declaration and
    # the check's latches for the path are read only at a load, so they end
    # once this one is done. The cap decision with its clamp, the wired
    # limit or the streaming pin and the allocator limits stay set while
    # the module runs, as for the CLI's whole run. The teardown closes the
    # streaming install (the prefetcher, the feeders with their read pools
    # and arena, the weights pin), takes the weights out of the GPU
    # residency set, and then puts the process state back.
    args = SimpleNamespace(
        gguf=mtp_gguf, draft_gguf=mtp_draft_gguf, speculative=True,
        stream_experts=os.environ.get("KQUANT_TEST_MTP_STREAM") == "experts")
    state = process_state.capture()
    loaded = None
    try:
        try:
            cli._decide_table_cap(args)
            cli.preload_wire_check(
                args, depth=cli.run_room_depth(args),
                depth_without_mtp=cli.run_room_depth(args, mtp=False))
            cli._ensure_stream_cb_caps(args)
            loaded = load_mtp_model(mtp_gguf, draft_gguf_path=args.draft_gguf,
                                    verbose=False,
                                    wire=not args.stream_experts)
            cli._apply_placement(args, getattr(loaded[0], "language_model",
                                               loaded[0]))
        finally:
            force_table_stream(False)
            table_install_follows(mtp_gguf, False)
            stream_tables_for_memory(mtp_gguf, False)
            guard_resident_wire(mtp_gguf, False)
        process_state.hold(state)
        yield loaded
    finally:
        try:
            if loaded is not None:
                # The object the installs recorded their bytes and their
                # residency set under.
                lm = getattr(loaded[0], "language_model", loaded[0])
                release(lm)
                _unwire(lm)
        finally:
            process_state.restore(state)


def _build_prompt(tokenizer, n_tokens, seed=_SEED):
    """Build a prompt of at least ``n_tokens`` tokens from repeated seed text."""
    parts = []
    i = 1
    while len(tokenizer.encode("".join(parts))) < n_tokens + 64:
        parts.append(f"Section {i}. {seed}")
        i += 1
    text = "".join(parts)
    ids = tokenizer.encode(text)[:n_tokens]
    return ids


_SEED_F = (
    "Cities grew up along rivers and coasts because water carried goods "
    "more cheaply than any road. Ports collected merchants, artisans, and "
    "the officials who taxed them, and the streets that formed around the "
    "docks still shape the plans of many old towns. "
)

_SEED_G = (
    "Weather forecasting depends on measurements taken at thousands of "
    "stations, balloons, and satellites, fed into models that divide the "
    "atmosphere into cells. Small errors in the starting values grow with "
    "each step, which is why a forecast beyond ten days says little about "
    "any particular afternoon. "
)

_SEED_H = (
    "The printing press lowered the cost of a book by an order of magnitude "
    "within a generation, and literacy followed wherever printed pages "
    "became cheap. Pamphlets, almanacs, and newspapers reached readers who "
    "had never owned a manuscript, and the pace of public argument changed "
    "with them. "
)

_SEEDS = (_SEED, _SEED_B, _SEED_C, _SEED_D, _SEED_E, _SEED_F, _SEED_G, _SEED_H)


def _build_text_prompt(tokenizer, n_tokens, start=0):
    """Build a prompt of ``n_tokens`` tokens, or a few fewer, from the eight
    seed paragraphs in rotation from ``start``, each used once. A repeated
    paragraph (see _build_prompt) turns the continuation into a copy task
    whose logits swing by several nats between two fp16 forward shapes, so
    a token-level comparison of two engine paths on such a prompt reads
    numerical chaos as a fork. This prompt keeps every position at ordinary
    entropy; it is the one for tests that compare two paths token for
    token. The cut leaves at least four tokens of a sentence to finish,
    because a chat model handed a completed sentence or text can end the
    sequence at once, and a row that ends in prefill never joins the decode
    batch."""
    parts = [f"Section {i + 1}. {_SEEDS[(start + i) % len(_SEEDS)]}"
             for i in range(len(_SEEDS))]
    ids = tokenizer.encode("".join(parts))
    assert len(ids) >= n_tokens + 4, (
        f"seed pool is {len(ids)} tokens, the prompt needs {n_tokens + 4}")
    cut = n_tokens
    while cut > 8 and any(ch in tokenizer.decode(ids[cut - 1:cut + 4])
                          for ch in ".!?:;"):
        cut -= 1
    return ids[:cut]


def _head_last(lm, input_ids, cache):
    """Last-row logits of one forward. A model that skips its head on
    request and returns its final hidden states gets the head on the last
    row only: logits for every position of a 16k prompt take 7.6 GiB. Any
    other model keeps the full head."""
    if hasattr(lm, "speculative_logits_from_hidden"):
        out = lm(input_ids, cache=cache, return_hidden=True, skip_logits=True)
        hidden = getattr(out, "hidden_states", None)
        if getattr(out, "logits", None) is None and hidden:
            last = lm.speculative_logits_from_hidden(hidden[-1][:, -1:])
            return last[0, -1]
    else:
        out = lm(input_ids, cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    return logits[0, -1]


def _last_logits(model, ids, chunks=None, tail=1, block=False):
    """Float32 logits of the last position from the bare language model:
    one un-chunked forward, or with ``chunks`` the engine's order, which
    runs ``ids`` up to its last ``tail`` tokens in prefill chunks of those
    lengths and then each of those tokens alone, as decode does. With
    ``block``, the tail tokens after the first run as one forward, as the
    first verify round of a speculative engine does."""
    from gmlx._vendor.mlx_lm.models.cache import make_prompt_cache
    mx.clear_cache()
    lm = model.language_model
    cache = make_prompt_cache(lm)
    if chunks is None:
        parts = [list(ids)]
    else:
        body, parts, pos = list(ids[:-tail]), [], 0
        assert sum(chunks) == len(body), (chunks, len(body))
        for n in chunks:
            parts.append(body[pos:pos + n])
            pos += n
        rest = list(ids[-tail:])
        if block and len(rest) > 1:
            parts += [rest[:1], rest[1:]]
        else:
            parts += [[t] for t in rest]
    for part in parts:
        row = _head_last(lm, mx.array([part], dtype=mx.int32), cache)
        mx.eval(row)
    return row.astype(mx.float32)


# The last few one-forward rows, so a divergence check does not run a 16k
# reference twice.
_ONE_FORWARD: dict = {}


def _ref_first_token(model, ids):
    """Un-chunked greedy first token from the bare language model."""
    row = _last_logits(model, ids)
    if len(_ONE_FORWARD) >= 4:
        _ONE_FORWARD.pop(next(iter(_ONE_FORWARD)))
    _ONE_FORWARD[tuple(ids)] = row
    return int(mx.argmax(row).item())


# _run_mtp's prefill step.
_ENGINE_STEP = 2048

# Prefill chunk lengths of the engine's B=1 runs, by prompt. The engine
# folds short tails, decays the step with depth and takes an arch's own
# base step, so its chunks are recorded rather than rebuilt.
_ENGINE_CHUNKS: dict = {}


def _engine_chunks(ids):
    """Prefill chunk lengths of the engine's B=1 run on ``ids``. A prompt
    with no such run (a batch row, an APC hit) gets chunks of _ENGINE_STEP
    with a short tail folded in, which approximates the engine's order."""
    rec = _ENGINE_CHUNKS.get(tuple(ids))
    if rec is not None:
        return rec
    n = len(ids) - 1
    chunks = [min(_ENGINE_STEP, n - i) for i in range(0, n, _ENGINE_STEP)]
    if len(chunks) > 1 and chunks[-1] < int(
            os.environ.get("GMLX_PREFILL_MIN_TAIL", "48")):
        chunks[-2] += chunks.pop()
    return chunks


# Two engine paths compared under greedy agree token for token until the
# model is nearly indifferent between two candidates: a quantized KV
# cache, or the same cache read through a different kernel route, rounds
# such a position either way. The bare fp16 model's logit gap at the
# divergence classifies it; a real defect puts the losing candidate far
# below, a rounding fork lands within this band.
_NEAR_TIE_LOGITS = 1.0


def _near_top(row, t):
    return float(mx.max(row) - row[t]) <= _NEAR_TIE_LOGITS


def _assert_greedy_match(model, ids, ref, got, label):
    """``got`` reproduces ``ref`` token for token, except that the first
    divergence is accepted as a fork the bare model makes too: a near tie
    (see _NEAR_TIE_LOGITS), or a position where each stream's token is the
    bare model's greedy pick, within the band, in one of the orders the
    engines run: one forward, the engine's order with each decoded token
    alone, or the engine's order with the decoded tokens in one verify
    block. A model can move its logits by more than the band with the order
    alone: gemma-4-26B-A4B does on a repeated paragraph, and stock llama.cpp
    changes its own greedy token with its batch size there. Nothing after
    the fork is compared, and an accepted order fork is reported as a
    warning."""
    n = min(len(ref), len(got))
    for i in range(n):
        if ref[i] == got[i]:
            continue
        a, b = ref[i], got[i]
        prefix = list(ids) + list(ref[:i])
        one = _ONE_FORWARD.get(tuple(prefix))
        if one is None:
            one = _last_logits(model, prefix)
        margin = float(one[a] - one[b])
        if abs(margin) <= _NEAR_TIE_LOGITS:
            return
        chunks = _engine_chunks(ids)
        orders = [("one forward", one), ("the engine's order", _last_logits(
            model, prefix, chunks, tail=i + 1))]
        if i > 1:
            orders.append(("a verify block", _last_logits(
                model, prefix, chunks, tail=i + 1, block=True)))
        forked = (any(_near_top(r, a) for _, r in orders)
                  and any(_near_top(r, b) for _, r in orders))
        margins = ", ".join(
            f"{float(r[a] - r[b]):+.3f} in {name} "
            f"(top {int(mx.argmax(r).item())})" for name, r in orders)
        detail = (
            f"diverged at token {i}: {list(got[:i + 2])} vs "
            f"{list(ref[:i + 2])}; bare-model margin in logits {margins}")
        assert forked, f"{label}: {detail}"
        warnings.warn(f"{label}: accepted an evaluation-order fork: {detail}")
        return


def _assert_first_token(model, ids, ref, got, label):
    """``got``, the engine's first token, is the reference first token
    ``ref`` (the bare model's greedy pick, or a cold engine run's), or a
    fork from it (see _assert_greedy_match)."""
    _assert_greedy_match(model, ids, [ref], [got], label)


def _make_processor(tokenizer):
    from gmlx.serve.bridge_vlm import _make_text_processor
    return _make_text_processor(tokenizer)


def _embed_prompts(model, ids_list):
    prompt_kwargs_list = []
    for ids in ids_list:
        input_ids = mx.array([ids], dtype=mx.int32)
        emb_out = model.get_input_embeddings(input_ids=input_ids)
        prompt_kwargs_list.append({"inputs_embeds": emb_out.inputs_embeds})
    return prompt_kwargs_list


def _install_patches():
    from gmlx.spec.admission import install_continuous_batch_admission
    from gmlx.spec.engine import install_owned_spec_engine
    from gmlx.spec.kv_quant import install_spec_kv_quant
    from gmlx.spec.mtp_prefill import install_full_prompt_mtp_prefill
    from gmlx.cache.apc_pooling import install_pooling_apc_support
    from gmlx.cache.kvarn_apc import install_kvarn_apc

    install_full_prompt_mtp_prefill()
    install_owned_spec_engine()
    install_continuous_batch_admission()
    # Serve installs the spec KV wrap and the kvarn APC arms; without
    # them KV_QUANT_SCHEME and KV_BITS in the env never reach the MTP
    # target caches (a kvarn run of this file would be an fp16 run) and
    # kvarn records cannot enter the exact store. Unset, both are inert.
    install_spec_kv_quant()
    install_kvarn_apc()
    # Serve installs the DS4PoolingCache arms of the APC exact store; without
    # them the L1 tests on a pooling-stack model (GLM-5.3-Flash,
    # DeepSeek-V4) fall back cold at every lookup.
    install_pooling_apc_support()


# The real MTP load patches process-wide seams in mlx_vlm's qwen3_5 module
# (verify fold, batched-verify SDPA, bf16 verify linear). Later files in the
# same process (test_qwen35_verify_fold) install against the pristine
# functions, so snapshot them and restore at module teardown. The snapshot
# runs at import (collection) time, before the mtp_model fixture loads a
# model.
def _snapshot_q35_seams():
    # AttributeError guard: a renamed upstream seam must not break collection
    # of this file (the tests themselves skip without the env var).
    try:
        from gmlx.models.qwen35 import language as q35
        import gmlx.upstream.gdn_patches as gdn_patches
        import gmlx.models.qwen35.verify_fold as qwen35_verify_fold
        return (
            q35._target_verify_left_padded_attention,
            q35.scaled_dot_product_attention,
            q35._target_verify_linear,
            gdn_patches._BATCHED_VERIFY_SDPA_PATCHED,
            gdn_patches._BF16_VERIFY_LINEAR_PATCHED,
            qwen35_verify_fold._installed,
        )
    except (ImportError, AttributeError):
        return None


_q35_seams = _snapshot_q35_seams()


def teardown_module(module):
    if _q35_seams is None:
        return
    from gmlx.models.qwen35 import language as q35
    import gmlx.upstream.gdn_patches as gdn_patches
    import gmlx.models.qwen35.verify_fold as qwen35_verify_fold
    (q35._target_verify_left_padded_attention,
     q35.scaled_dot_product_attention,
     q35._target_verify_linear) = _q35_seams[:3]
    gdn_patches._BATCHED_VERIFY_SDPA_PATCHED = _q35_seams[3]
    gdn_patches._BF16_VERIFY_LINEAR_PATCHED = _q35_seams[4]
    qwen35_verify_fold._installed = _q35_seams[5]


def _server_apc_salt(model, processor):
    """The APC salt the server computes for a text prompt on the request
    thread and hands the engine as ``_apc_semantic_hash``. A row without
    it salts on its own full-prompt ``inputs_embeds``, which no other
    prompt shares, so every lookup misses."""
    from gmlx._vendor.mlx_vlm import apc as _apc
    return _apc.semantic_extra_hash(
        tenant=None, image_hash=0, media={"audio": None, "video": None},
        model=getattr(model, "language_model", model), processor=processor)


def _run_mtp(model, drafter, tokenizer, ids_list, n, apc_manager=None):
    """Run MTP decode through BatchGenerator. Single insert, drain to completion.

    ``apc_manager`` goes through the real construction seam: the stash
    wrapper captures it onto the model (or clears a stale stash when None),
    exactly as the server's generation worker does, and each row carries
    the salt the server computes for it.
    """
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator, PromptProcessingBatch

    _install_patches()

    processor = _make_processor(tokenizer)
    prompt_kwargs_list = _embed_prompts(model, ids_list)
    if apc_manager is not None:
        salt = _server_apc_salt(model, processor)
        for kw in prompt_kwargs_list:
            kw["_apc_semantic_hash"] = salt
    gen = BatchGenerator(
        model,
        processor,
        sampler=GREEDY,
        draft_model=drafter,
        draft_kind="mtp",
        greedy_sampling=True,
        max_tokens=n,
        prefill_step_size=_ENGINE_STEP,
        apc_manager=apc_manager,
    )
    orig_step = PromptProcessingBatch.prompt_step
    chunks = []

    def record(self):
        done = orig_step(self)
        if done:
            chunks.append(int(done))
        return done

    PromptProcessingBatch.prompt_step = record
    try:
        uids = gen.insert(
            ids_list, [n] * len(ids_list),
            prompt_kwargs=prompt_kwargs_list,
        )
        results = {u: [] for u in uids}
        while gen.has_work:
            _prompt_responses, gen_responses = gen.next()
            for r in gen_responses:
                if r.finish_reason is None:
                    results[r.uid].append(int(r.token))
        gen.close()
    finally:
        PromptProcessingBatch.prompt_step = orig_step
    if len(ids_list) == 1 and sum(chunks) == len(ids_list[0]) - 1:
        _ENGINE_CHUNKS[tuple(ids_list[0])] = chunks
    return [results[u] for u in uids]


# ---------------------------------------------------------------------------
# B=1 prefill correctness
# ---------------------------------------------------------------------------

def test_long_prompt_first_token_parity(mtp_model):
    """A >2048-token prompt (chunked prefill) produces the same first token
    as an un-chunked forward pass through the bare language model."""
    model, drafter, config, tokenizer = mtp_model
    ids = _build_prompt(tokenizer, 3000)
    assert len(ids) >= 2048, f"prompt too short: {len(ids)} tokens"

    ref = _ref_first_token(model, ids)
    toks = _run_mtp(model, drafter, tokenizer, [ids], N_DECODE)[0]
    assert len(toks) > 0, "no tokens generated"
    _assert_first_token(model, ids, ref, toks[0],
                        "first token (hidden corruption in chunked prefill)")


def test_short_prompt_first_token_parity(mtp_model):
    """A short prompt (<2048, no chunking) produces the same first token
    as the bare language model."""
    model, drafter, config, tokenizer = mtp_model
    ids = _build_prompt(tokenizer, 100)

    ref = _ref_first_token(model, ids)
    toks = _run_mtp(model, drafter, tokenizer, [ids], N_DECODE)[0]
    assert len(toks) > 0, "no tokens generated"
    _assert_first_token(model, ids, ref, toks[0], "first token")


def test_multi_length_first_token_parity(mtp_model):
    """Prompts at chunk boundaries all produce the correct first token.
    Uses distinct seed texts to prevent APC cross-contamination."""
    model, drafter, config, tokenizer = mtp_model

    cases = [
        (200, _SEED),
        (2048, _SEED_B),
        (3000, _SEED_C),
    ]

    # Compute all refs before any _run_mtp calls so earlier MTP runs
    # cannot contaminate later ref computations via model state.
    refs = {}
    for length, seed in cases:
        ids = _build_prompt(tokenizer, length, seed=seed)
        refs[length] = (ids, _ref_first_token(model, ids))

    for length, seed in cases:
        # Clear APC before each case so entries from the previous
        # iteration cannot produce a false hit.
        if hasattr(model, "_spec_prefix_cache"):
            del model._spec_prefix_cache
        ids, ref = refs[length]
        toks = _run_mtp(model, drafter, tokenizer, [ids], N_DECODE)[0]
        assert len(toks) > 0, f"length={length}: no tokens generated"
        _assert_first_token(model, ids, ref, toks[0],
                            f"length={length}: first token")


def test_prefill_step_env_override_e2e(mtp_model, monkeypatch):
    """Serve-shaped construction (prefill_step_size=None, no APC): the init
    re-enable restores chunking at the env-provided step, and first-token
    parity holds across the chunked prefill."""
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator, PromptProcessingBatch

    model, drafter, config, tokenizer = mtp_model
    _install_patches()
    monkeypatch.setenv("PREFILL_STEP_SIZE", "97")
    if hasattr(model, "_spec_prefix_cache"):
        del model._spec_prefix_cache

    orig_step = PromptProcessingBatch.prompt_step
    steps = set()
    chunks = []

    def spy(self):
        n = orig_step(self)
        steps.add(self.prefill_step_size)
        if n:
            chunks.append(int(n))
        return n

    monkeypatch.setattr(PromptProcessingBatch, "prompt_step", spy)

    ids = _build_text_prompt(tokenizer, 300)
    ref = _ref_first_token(model, ids)
    processor = _make_processor(tokenizer)
    prompt_kwargs_list = _embed_prompts(model, [ids])
    gen = BatchGenerator(
        model,
        processor,
        sampler=GREEDY,
        draft_model=drafter,
        draft_kind="mtp",
        greedy_sampling=True,
        max_tokens=N_DECODE,
        prefill_step_size=None,
    )
    uids = gen.insert([ids], [N_DECODE], prompt_kwargs=prompt_kwargs_list)
    toks = []
    while gen.has_work:
        _prompt_responses, gen_responses = gen.next()
        for r in gen_responses:
            if r.finish_reason is None and r.uid == uids[0]:
                toks.append(int(r.token))
    gen.close()
    assert steps == {97}, f"env step not used in chunked prefill: {steps}"
    assert len(toks) > 0, "no tokens generated"
    # The step-97 chunks hold for this test only; a later test with the same
    # prompt runs at _ENGINE_STEP.
    if sum(chunks) == len(ids) - 1:
        monkeypatch.setitem(_ENGINE_CHUNKS, tuple(ids), chunks)
    _assert_first_token(model, ids, ref, toks[0], "first token")


def test_long_context_token_parity(mtp_model):
    """8192 and 16384 token prompts: chunked prefill produces the same greedy
    first token as the unchunked reference. At these lengths, batch-GEMM
    numerics cause a bounded logit diff (~1-1.5) between the unchunked
    reference and the chunked prefill (2048 per matmul), but the argmax must
    be stable."""
    model, drafter, config, tokenizer = mtp_model

    cases = [
        (8192, _SEED_D),
        (16384, _SEED_E),
    ]

    # Each length runs its reference and its engine pass before the next
    # length starts, with the buffer cache cleared between them, so the
    # transients of two lengths never stack.
    for length, seed in cases:
        mx.clear_cache()
        ids = _build_prompt(tokenizer, length, seed=seed)
        ref = _ref_first_token(model, ids)
        mx.clear_cache()
        if hasattr(model, "_spec_prefix_cache"):
            del model._spec_prefix_cache
        toks = _run_mtp(model, drafter, tokenizer, [ids], N_DECODE)[0]
        assert len(toks) > 0, f"length={length}: no tokens generated"
        _assert_first_token(model, ids, ref, toks[0],
                            f"length={length}: first token")


# ---------------------------------------------------------------------------
# APC (automatic prefix caching)
# ---------------------------------------------------------------------------

def test_apc_warm_start(mtp_model):
    """Two sequential requests sharing a long prefix: the second gets a
    SpecPrefixCache hit and decodes normally.

    First-token equality against an un-chunked reference is NOT asserted:
    with windowed sliding-KV trim, chunked and un-chunked prefill take
    different fp accumulation paths, and near-tied top logits can flip.
    Numerical correctness of the roundtrip itself is pinned by
    test_apc_restore_transparency below.
    """
    model, drafter, config, tokenizer = mtp_model
    vocab = int(config.get("vocab_size", 0)) or 256000

    if hasattr(model, "_spec_prefix_cache"):
        del model._spec_prefix_cache

    prefix_ids = _build_prompt(tokenizer, 3000)
    toks_cold = _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE)[0]
    assert len(toks_cold) > 0, "cold start: no tokens"
    assert all(0 <= t < vocab for t in toks_cold), "cold start: token out of range"

    spec_cache = getattr(model, "_spec_prefix_cache", None)
    assert spec_cache is not None, "SpecPrefixCache not created"
    assert len(spec_cache) == 1, f"expected 1 entry, got {len(spec_cache)}"

    # Turn-2 suffixes end mid-phrase on a strong collocation: a prompt that
    # ends a full sentence puts EOS in a near-tie with the continuation, and
    # chunked-vs-restored fp differences flip it (the row then finishes with
    # zero collected tokens).
    suffix_text = (
        " Now consider the implications of general relativity on quantum "
        "field theory in curved spacetime, framing the Unruh effect and "
        "Hawking radiation in the language of the second law of"
    )
    suffix_ids = tokenizer.encode(suffix_text)
    turn2_ids = prefix_ids + suffix_ids

    # The L0 salt of a text row with no APC manager, adapter or tenant
    # (gmlx.spec.mtp_prefill._l0_salt).
    hit = spec_cache.lookup(mx.array([turn2_ids], dtype=mx.int32),
                            salt=(0, None, None))
    assert hit is not None, "turn-2 prompt did not hit the prefix cache"
    # The entry ends one token before the prompt, so the prompt sent
    # again finds it too. Where the last prefill chunk runs the last token
    # (GMLX_SPEC_LAST_IN_CHUNK), it holds the whole prompt and the first
    # token's logits, and the prompt sent again forwards nothing.
    from gmlx.spec import mtp_prefill

    lm = getattr(model, "language_model", model)
    whole = (mtp_prefill._LAST_IN_CHUNK if mtp_prefill._LAST_IN_CHUNK is not None
             else bool(getattr(lm, "prefill_last_in_chunk", False)))
    whole = whole and not getattr(drafter, "uses_shared_kv", True)
    stored = len(prefix_ids) - (0 if whole else 1)
    assert (hit[1].first_logits is not None) == whole
    assert hit[0] == stored, (
        f"hit prefix_len {hit[0]} != stored prefix {stored}"
    )
    resend = spec_cache.lookup(mx.array([prefix_ids], dtype=mx.int32),
                               salt=(0, None, None), whole=whole)
    assert resend is not None and resend[0] == stored, (
        "the same prompt sent again did not hit the prefix cache")
    with _capture_spec_log() as messages:
        toks_again = _run_mtp(model, drafter, tokenizer, [prefix_ids],
                              N_DECODE)[0]
    want = (f"APC hit: the whole prompt, {len(prefix_ids)} tokens" if whole
            else None)
    assert any(m == want if whole
               else m.startswith("APC hit:") and "suffix=1" in m
               for m in messages), messages
    assert toks_again[0] == toks_cold[0], (
        f"resend first token {toks_again[0]} != cold {toks_cold[0]}")
    assert len(spec_cache) == 1

    toks_warm = _run_mtp(model, drafter, tokenizer, [turn2_ids], N_DECODE)[0]
    assert len(toks_warm) > 0, "warm start: no tokens"
    assert all(0 <= t < vocab for t in toks_warm), "warm start: token out of range"


def test_apc_restore_transparency(mtp_model):
    """store -> restore is numerically transparent: suffix logits after a
    restore are bitwise-equal to running the suffix on the live cache the
    snapshot was taken from (identical chunk boundaries, so any difference
    is introduced by the snapshot/restore path itself)."""
    from gmlx._vendor.mlx_lm.models.cache import make_prompt_cache

    from gmlx.cache.prefix_cache import SpecPrefixCache

    model, drafter, config, tokenizer = mtp_model
    lm = model.language_model

    prefix_ids = _build_prompt(tokenizer, 3000)
    suffix_ids = tokenizer.encode(
        " Now consider the implications of general relativity on quantum "
        "field theory in curved spacetime, particularly the Unruh effect "
        "and Hawking radiation as thermodynamic phenomena. "
    )
    turn2_ids = prefix_ids + suffix_ids

    def _chunked(ids, cache, step=2048):
        logits = None
        for i in range(0, len(ids), step):
            chunk = mx.array([ids[i:i + step]], dtype=mx.int32)
            out = lm(chunk, cache=cache)
            logits = out.logits if hasattr(out, "logits") else out
            mx.eval([c.state for c in cache] + [logits])
        return logits

    # One chunked prefill; snapshot it, then keep using the live cache.
    cache_live = make_prompt_cache(lm)
    _chunked(prefix_ids, cache_live)
    spec = SpecPrefixCache()
    hidden = mx.zeros((1, 1, 8))
    spec.store(mx.array([prefix_ids], dtype=mx.int32), cache_live, hidden)

    # Live path: suffix on the original cache (also checks store() did not
    # mutate the source cache).
    live = _chunked(suffix_ids, cache_live)[0, -1, :].astype(mx.float32)
    del cache_live
    mx.clear_cache()

    # Restored path: same suffix, same chunking, snapshot-restored cache.
    hit = spec.lookup(mx.array([turn2_ids], dtype=mx.int32))
    assert hit is not None, "lookup missed the stored prefix"
    prefix_len, entry = hit
    assert prefix_len == len(prefix_ids)
    cache_restored = make_prompt_cache(lm)
    spec.restore(entry, cache_restored)
    restored = _chunked(
        turn2_ids[prefix_len:], cache_restored)[0, -1, :].astype(mx.float32)

    diff = float(mx.abs(live - restored).max())
    live_tok = int(mx.argmax(live).item())
    restored_tok = int(mx.argmax(restored).item())
    assert restored_tok == live_tok, (
        f"restored argmax {restored_tok} != live argmax {live_tok} "
        f"(max |logit diff| {diff:.6f})"
    )
    assert diff < 1e-3, f"restore not transparent: max |logit diff| {diff}"


# ---------------------------------------------------------------------------
# L1 APC: the shared APCManager (exact / block / disk) below L0
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _capture_spec_log():
    """Collect gmlx INFO log messages (spec_engine + engine.speculative)."""
    log = logging.getLogger("gmlx")
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    log.addHandler(handler)
    old_level = log.level
    log.setLevel(logging.INFO)
    try:
        yield messages
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)


def _clear_l0(model):
    if hasattr(model, "_spec_prefix_cache"):
        del model._spec_prefix_cache


def _l1_turn2_ids(tokenizer, prefix_ids):
    # Ends mid-phrase on a strong collocation (see test_apc_warm_start): a
    # sentence-final suffix near-ties EOS as the first token and fp noise
    # between the cold and warm paths flips it.
    suffix_text = (
        " Now consider how error-correcting codes protect deep-space "
        "telemetry against burst noise, with the effective throughput "
        "expressed in bits per"
    )
    return prefix_ids + tokenizer.encode(suffix_text)


def _cold_mtp_first_token(model, drafter, tokenizer, ids):
    """Cold first token through the same speculative pipeline.

    An un-chunked bare-LM forward is not a safe reference for the warm-cache
    asserts: chunked-vs-unchunked prefill numerics can flip near-tied logits
    (e.g. newline variants) and false-fail the parity check. A cold run
    through the same path is the closest reference. A warm turn still runs
    the suffix as its own chunk, so the warm asserts compare through
    _assert_first_token, which accepts a near tie of the bare model;
    test_l1_restore_matches_a_live_cache holds the restore to the logits.
    """
    _clear_l0(model)
    try:
        return _run_mtp(model, drafter, tokenizer, [ids], N_DECODE)[0][0]
    finally:
        _clear_l0(model)


def test_l1_exact_warm_start(mtp_model):
    """With L0 emptied between turns, the second request must be served by
    the shared APCManager (L1) with first-token parity against a cold
    reference. Exercises the stash seam, the lookup ladder, and the
    suffix-only drafter seeding (correctness only; acceptance is a
    separate measurement)."""
    from gmlx._vendor.mlx_vlm.apc import APCManager

    model, drafter, config, tokenizer = mtp_model
    _install_patches()
    _clear_l0(model)
    manager = APCManager(num_blocks=2048, block_size=16)

    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_C)
    turn2_ids = _l1_turn2_ids(tokenizer, prefix_ids)
    ref = _cold_mtp_first_token(model, drafter, tokenizer, turn2_ids)

    try:
        toks_cold = _run_mtp(
            model, drafter, tokenizer, [prefix_ids], N_DECODE,
            apc_manager=manager)[0]
        assert len(toks_cold) > 0, "turn 1: no tokens"
        stats = manager.stats_snapshot()
        assert stats["exact_stores"] >= 1 or stats["stores"] >= 1, (
            f"turn 1 stored nothing in L1: {stats}"
        )

        _clear_l0(model)  # force turn 2 onto L1
        with _capture_spec_log() as messages:
            toks_warm = _run_mtp(
                model, drafter, tokenizer, [turn2_ids], N_DECODE,
                apc_manager=manager)[0]
        assert any("APC L1 hit" in m for m in messages), (
            "L1 lookup did not fire; log: " + "; ".join(messages[-5:])
        )
        assert not any(
            m.startswith("APC hit:") for m in messages
        ), "L0 unexpectedly served the warm turn"
        assert len(toks_warm) > 0, "turn 2: no tokens"
        _assert_first_token(model, turn2_ids, ref, toks_warm[0],
                            "L1 warm first token")
        stats = manager.stats_snapshot()
        assert stats["matched_tokens"] > 0, f"no matched tokens: {stats}"
    finally:
        model._kq_apc_manager = None
        manager.close()


def test_l1_short_prompt_store_and_hit(mtp_model):
    """A short prompt (no chunked prefill, so prompt_step never runs) must
    still store to L1 via the generate-path init, and a follow-up prompt
    sharing it as a prefix must hit."""
    from gmlx._vendor.mlx_vlm.apc import APCManager

    model, drafter, config, tokenizer = mtp_model
    _install_patches()
    _clear_l0(model)
    manager = APCManager(num_blocks=2048, block_size=16)

    prefix_ids = _build_prompt(tokenizer, 200, seed=_SEED_D)
    turn2_ids = _l1_turn2_ids(tokenizer, prefix_ids)
    ref = _cold_mtp_first_token(model, drafter, tokenizer, turn2_ids)

    try:
        _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE,
                 apc_manager=manager)
        stats = manager.stats_snapshot()
        assert stats["exact_stores"] >= 1 or stats["stores"] >= 1, (
            f"short-prompt prefill stored nothing in L1: {stats}"
        )

        _clear_l0(model)
        with _capture_spec_log() as messages:
            toks_warm = _run_mtp(
                model, drafter, tokenizer, [turn2_ids], N_DECODE,
                apc_manager=manager)[0]
        assert any("APC L1 hit" in m for m in messages), (
            "L1 lookup did not fire on the short-prefix turn; log: "
            + "; ".join(messages[-5:])
        )
        _assert_first_token(model, turn2_ids, ref, toks_warm[0],
                            "L1 warm first token")
    finally:
        model._kq_apc_manager = None
        manager.close()


def test_l1_sidecar_warm_start(mtp_model):
    """A warm L1 turn must restore the drafter-KV sidecar stored by the cold
    turn: turn 1 logs the sidecar store, turn 2 logs the sidecar hit and
    keeps first-token parity. Third run disables the sidecar via the kill
    switch and must fall back to a plain L1 hit (acceptance-parity numbers
    are the D-run's job; this certifies plumbing + correctness)."""
    import gmlx.spec.speculative as _spec
    import gmlx.spec.ckpt as _ckpt
    from gmlx._vendor.mlx_vlm.apc import APCManager

    model, drafter, config, tokenizer = mtp_model
    if not getattr(drafter, "supports_kv_sidecar", False):
        pytest.skip("drafter has no KV sidecar support (assistant drafter)")
    _install_patches()
    _clear_l0(model)
    manager = APCManager(num_blocks=2048, block_size=16)
    # Each turn stores checkpoint + post-prefill + retirement entries; the
    # default 2-slot LRU would evict the prefix entry the third run needs.
    manager._exact_cache_max = 8

    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_C)
    turn2_ids = _l1_turn2_ids(tokenizer, prefix_ids)
    ref = _cold_mtp_first_token(model, drafter, tokenizer, turn2_ids)

    try:
        with _capture_spec_log() as messages:
            _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE,
                     apc_manager=manager)
        assert any("APC sidecar store" in m for m in messages), (
            "cold turn stored no drafter sidecar; log: "
            + "; ".join(messages[-5:])
        )

        _clear_l0(model)
        with _capture_spec_log() as messages:
            toks_warm = _run_mtp(
                model, drafter, tokenizer, [turn2_ids], N_DECODE,
                apc_manager=manager)[0]
        assert any("APC L1 hit" in m for m in messages)
        assert any("APC sidecar hit" in m for m in messages), (
            "sidecar lookup did not fire on the warm turn; log: "
            + "; ".join(messages[-5:])
        )
        _assert_first_token(model, turn2_ids, ref, toks_warm[0],
                            "sidecar warm first token")

        _clear_l0(model)
        old_spec, old_eng = _spec._SIDECAR_DISABLED, \
            _ckpt._SPEC_APC_SIDECAR_DISABLED
        _spec._SIDECAR_DISABLED = True
        _ckpt._SPEC_APC_SIDECAR_DISABLED = True
        try:
            with _capture_spec_log() as messages:
                toks_off = _run_mtp(
                    model, drafter, tokenizer, [turn2_ids], N_DECODE,
                    apc_manager=manager)[0]
        finally:
            _spec._SIDECAR_DISABLED = old_spec
            _ckpt._SPEC_APC_SIDECAR_DISABLED = old_eng
        assert any("APC L1 hit" in m for m in messages)
        assert not any("APC sidecar hit" in m for m in messages), (
            "kill switch did not disable the sidecar lookup"
        )
        assert toks_off[0] == ref
    finally:
        model._kq_apc_manager = None
        manager.close()


def _is_hybrid(model):
    # mlx-vlm language models build mlx-vlm's ArraysCache, a different
    # class from mlx-lm's; either marks a recurrent layer.
    from gmlx._vendor.mlx_lm.models.cache import ArraysCache as _LmArrays
    from gmlx._vendor.mlx_vlm.models.cache import ArraysCache as _VlmArrays
    lm = getattr(model, "language_model", None) or model
    try:
        return any(isinstance(c, (_LmArrays, _VlmArrays)) for c in lm.make_cache())
    except Exception:
        return False


def test_ckpt_warm_start_and_fallback(mtp_model):
    """On a gated-delta hybrid the warm L1 turn must be served by the
    checkpoint tier (attn-KV blocks + recurrent-state sidecar, tier=ckpt in
    the hit log) with first-token parity. With the kill switch thrown the
    tier is invisible both ways: a re-run of the cold turn stores stock
    exact entries again, and the following warm turn restores one with the
    same parity. The stock admission pick finds that entry under the
    server's salt and builds a warm suffix batch, which the owned prefill
    leaves to the stock machinery, so the hit shows in the manager's
    exact_hits and not in an owned tier=exact line."""
    import gmlx.spec.engine as _eng
    from gmlx._vendor.mlx_vlm.apc import APCManager

    model, drafter, config, tokenizer = mtp_model
    if not _is_hybrid(model):
        pytest.skip("not a hybrid model; checkpoint tier not applicable")
    _install_patches()
    _clear_l0(model)
    manager = APCManager(num_blocks=2048, block_size=16)
    manager._exact_cache_max = 8

    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_D)
    turn2_ids = _l1_turn2_ids(tokenizer, prefix_ids)
    ref = _cold_mtp_first_token(model, drafter, tokenizer, turn2_ids)

    try:
        with _capture_spec_log() as messages:
            _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE,
                     apc_manager=manager)
        assert any("APC ckpt store" in m for m in messages), (
            "cold turn stored no checkpoint; log: "
            + "; ".join(messages[-8:])
        )

        _clear_l0(model)
        with _capture_spec_log() as messages:
            toks_warm = _run_mtp(
                model, drafter, tokenizer, [turn2_ids], N_DECODE,
                apc_manager=manager)[0]
        assert any("tier=ckpt" in m for m in messages), (
            "warm turn not served by the checkpoint tier; log: "
            + "; ".join(messages[-8:])
        )
        _assert_first_token(model, turn2_ids, ref, toks_warm[0],
                            "ckpt warm first token")

        old = _eng._SPEC_APC_CKPT_DISABLED
        _eng._SPEC_APC_CKPT_DISABLED = True
        try:
            _clear_l0(model)
            with _capture_spec_log() as messages:
                _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE,
                         apc_manager=manager)
            assert not any("tier=ckpt" in m for m in messages), (
                "kill switch did not stop ckpt lookups"
            )
            _clear_l0(model)
            exact_hits = manager.stats_snapshot()["exact_hits"]
            with _capture_spec_log() as messages:
                toks_exact = _run_mtp(
                    model, drafter, tokenizer, [turn2_ids], N_DECODE,
                    apc_manager=manager)[0]
            assert not any("tier=ckpt" in m for m in messages), (
                "kill switch did not stop ckpt lookups"
            )
            assert manager.stats_snapshot()["exact_hits"] > exact_hits, (
                "exact-tier fallback did not serve; log: "
                + "; ".join(messages[-8:])
            )
            _assert_first_token(model, turn2_ids, ref, toks_exact[0],
                                "exact fallback first token")
        finally:
            _eng._SPEC_APC_CKPT_DISABLED = old
    finally:
        model._kq_apc_manager = None
        manager.close()


def test_l1_sidecar_retirement_multiturn(mtp_model):
    """Chat-shaped turn 2 (turn-1 prompt + reply + new text) must hit the
    RETIREMENT entry and find the drafter sidecar stored at retirement.
    The other sidecar test extends the prompt only, so it lands on the
    post-prefill keys and never exercises the retirement store point."""
    from gmlx._vendor.mlx_vlm.apc import APCManager

    model, drafter, config, tokenizer = mtp_model
    if not getattr(drafter, "supports_kv_sidecar", False):
        pytest.skip("drafter has no KV sidecar support (assistant drafter)")
    _install_patches()
    _clear_l0(model)
    manager = APCManager(num_blocks=2048, block_size=16)
    manager._exact_cache_max = 8

    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_B)
    try:
        with _capture_spec_log() as messages:
            reply = _run_mtp(model, drafter, tokenizer, [prefix_ids],
                             N_DECODE, apc_manager=manager)[0]
        retire_msgs = [m for m in messages if "APC retire store:" in m]
        assert retire_msgs, (
            "turn 1 did not retire; log: " + "; ".join(messages[-8:])
        )
        stored_len = int(
            re.search(r"tokens=(\d+)", retire_msgs[-1]).group(1))
        if _is_hybrid(model):
            assert any("APC ckpt store" in m for m in messages), (
                "hybrid retirement did not go through the checkpoint tier; "
                "log: " + "; ".join(messages[-8:])
            )
        assert any("APC sidecar store (retire)" in m for m in messages), (
            "retirement stored no drafter sidecar; log: "
            + "; ".join(messages[-8:])
        )

        seq = list(prefix_ids) + [int(t) for t in reply]
        assert stored_len <= len(seq)
        turn2_ids = seq[:stored_len] + tokenizer.encode(
            " Now relate this history to the total cost of")
        ref = _cold_mtp_first_token(model, drafter, tokenizer, turn2_ids)

        _clear_l0(model)
        with _capture_spec_log() as messages:
            toks_warm = _run_mtp(
                model, drafter, tokenizer, [turn2_ids], N_DECODE,
                apc_manager=manager)[0]
        hits = [m for m in messages if "APC L1 hit" in m]
        assert hits, "turn 2 missed L1"
        hit_prefix = int(re.search(r"prefix=(\d+)", hits[-1]).group(1))
        assert hit_prefix == stored_len, (
            f"turn 2 hit prefix {hit_prefix}, expected the retirement "
            f"entry at {stored_len}"
        )
        assert any("APC sidecar hit" in m for m in messages), (
            "no sidecar at the retirement prefix; log: "
            + "; ".join(messages[-8:])
        )
        _assert_first_token(model, turn2_ids, ref, toks_warm[0],
                            "retirement-warm first token")
    finally:
        model._kq_apc_manager = None
        manager.close()


def test_l1_disk_restart(mtp_model, tmp_path):
    """L1 entries persist on the SSD tier across a manager 'restart': a
    fresh manager over the same disk directory (empty memory tiers) must
    serve the shared prefix with first-token parity."""
    from gmlx._vendor.mlx_vlm.apc import APCManager, DiskBlockStore

    model, drafter, config, tokenizer = mtp_model
    _install_patches()
    _clear_l0(model)

    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_E)
    turn2_ids = _l1_turn2_ids(tokenizer, prefix_ids)
    ref = _cold_mtp_first_token(model, drafter, tokenizer, turn2_ids)

    manager1 = APCManager(
        num_blocks=2048, block_size=16,
        disk=DiskBlockStore(tmp_path / "apc", namespace="test"))
    try:
        _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE,
                 apc_manager=manager1)
        stats = manager1.stats_snapshot()
        assert stats["disk_writes"] >= 1, f"nothing written to disk: {stats}"
    finally:
        model._kq_apc_manager = None
        manager1.close()  # joins the disk writer; flushes pending shards

    manager2 = APCManager(
        num_blocks=2048, block_size=16,
        disk=DiskBlockStore(tmp_path / "apc", namespace="test"))
    try:
        _clear_l0(model)
        with _capture_spec_log() as messages:
            toks_warm = _run_mtp(
                model, drafter, tokenizer, [turn2_ids], N_DECODE,
                apc_manager=manager2)[0]
        assert any("APC L1 hit" in m for m in messages), (
            "L1 disk tier did not serve after restart; log: "
            + "; ".join(messages[-5:])
        )
        if _is_hybrid(model):
            assert any("tier=ckpt" in m for m in messages), (
                "hybrid restart hit did not come from the checkpoint tier; "
                "log: " + "; ".join(messages[-5:])
            )
        _assert_first_token(model, turn2_ids, ref, toks_warm[0],
                            "disk-warm first token")
        stats = manager2.stats_snapshot()
        assert stats["disk_hits"] >= 1 or stats["exact_hits"] >= 1, (
            f"restart lookup did not read the disk tier: {stats}"
        )
    finally:
        model._kq_apc_manager = None
        manager2.close()


def test_l1_kill_switch(mtp_model, monkeypatch):
    """GMLX_SPEC_APC=0 must disable the L1 lookup even with a manager
    stashed. (The flag is read at import; patch the module constant.)"""
    from gmlx._vendor.mlx_vlm.apc import APCManager
    import gmlx.spec.ckpt as ckpt
    import gmlx.spec.engine as engine
    import gmlx.spec.mtp_prefill as mtp_prefill

    model, drafter, config, tokenizer = mtp_model
    _install_patches()
    _clear_l0(model)
    manager = APCManager(num_blocks=2048, block_size=16)

    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_B)
    for mod in (engine, ckpt, mtp_prefill):
        monkeypatch.setattr(mod, "_SPEC_APC_DISABLED", True)
    try:
        with _capture_spec_log() as messages:
            _run_mtp(model, drafter, tokenizer, [prefix_ids], N_DECODE,
                     apc_manager=manager)
        assert not any("APC" in m for m in messages), (
            "APC activity despite kill switch: " + "; ".join(messages[-5:])
        )
        stats = manager.stats_snapshot()
        assert stats["exact_stores"] == 0 and stats["stores"] == 0, (
            f"kill switch did not stop L1 stores: {stats}"
        )
    finally:
        model._kq_apc_manager = None
        manager.close()


# ---------------------------------------------------------------------------
# B>1 batched decode (owned_server_rounds_batch)
# ---------------------------------------------------------------------------

def _drafter_supports_batch(drafter):
    """The owned batch round needs drafter.reset(model, left_padding=...)."""
    import inspect
    reset = getattr(drafter, "reset", None)
    if reset is None:
        return False
    sig = inspect.signature(reset)
    return "left_padding" in sig.parameters


def test_batch_b2_first_token_parity(mtp_model):
    """Each prompt in a B=2 batch produces the same first token as the same
    prompt run alone at B=1."""
    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    ids_a = _build_prompt(tokenizer, 500, seed=_SEED)
    ids_b = _build_prompt(tokenizer, 1200, seed=_SEED_B)

    ref_a = _ref_first_token(model, ids_a)
    ref_b = _ref_first_token(model, ids_b)

    batch_results = _run_mtp(model, drafter, tokenizer, [ids_a, ids_b], N_DECODE)
    assert len(batch_results[0]) > 0, "prompt A: no tokens"
    assert len(batch_results[1]) > 0, "prompt B: no tokens"
    _assert_first_token(model, ids_a, ref_a, batch_results[0][0], "prompt A")
    _assert_first_token(model, ids_b, ref_b, batch_results[1][0], "prompt B")


def test_batch_b3_mixed_lengths(mtp_model):
    """Three prompts at extreme length ratios (100, 2048, 3000). Each must
    produce the correct first token. Exercises left-padding alignment."""
    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    ids_a = _build_prompt(tokenizer, 100, seed=_SEED)
    ids_b = _build_prompt(tokenizer, 2048, seed=_SEED_B)
    ids_c = _build_prompt(tokenizer, 3000, seed=_SEED_C)

    ref_a = _ref_first_token(model, ids_a)
    ref_b = _ref_first_token(model, ids_b)
    ref_c = _ref_first_token(model, ids_c)

    results = _run_mtp(model, drafter, tokenizer, [ids_a, ids_b, ids_c], N_DECODE)
    for i, (ids, toks, ref) in enumerate(
            zip([ids_a, ids_b, ids_c], results, [ref_a, ref_b, ref_c])):
        assert len(toks) > 0, f"prompt {i}: no tokens"
        _assert_first_token(model, ids, ref, toks[0], f"prompt {i}")


# ---------------------------------------------------------------------------
# Continuous-batch injection (insert mid-decode)
# ---------------------------------------------------------------------------

def test_continuous_batch_injection(mtp_model):
    """A second request injected mid-decode of the first. The injected
    request's first token must match its solo B=1 reference. The first
    request's first token (emitted before injection) must also match."""
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    _install_patches()

    ids_first = _build_prompt(tokenizer, 500, seed=_SEED)
    ids_second = _build_prompt(tokenizer, 300, seed=_SEED_B)

    ref_first = _ref_first_token(model, ids_first)
    ref_second = _ref_first_token(model, ids_second)

    processor = _make_processor(tokenizer)
    gen = BatchGenerator(
        model,
        processor,
        sampler=GREEDY,
        draft_model=drafter,
        draft_kind="mtp",
        greedy_sampling=True,
        max_tokens=N_DECODE,
        prefill_step_size=_ENGINE_STEP,
    )

    kwargs_first = _embed_prompts(model, [ids_first])
    uids_first = gen.insert([ids_first], [N_DECODE], prompt_kwargs=kwargs_first)

    results = {uids_first[0]: []}
    injected = False
    uids_second = None

    while gen.has_work:
        _prompt_responses, gen_responses = gen.next()
        for r in gen_responses:
            if r.uid not in results:
                results[r.uid] = []
            if r.finish_reason is None:
                results[r.uid].append(int(r.token))

        if not injected and len(results[uids_first[0]]) >= 3:
            kwargs_second = _embed_prompts(model, [ids_second])
            uids_second = gen.insert(
                [ids_second], [N_DECODE], prompt_kwargs=kwargs_second
            )
            results[uids_second[0]] = []
            injected = True

    gen.close()

    assert injected, "injection never fired (first request finished too fast)"
    toks_first = results[uids_first[0]]
    toks_second = results[uids_second[0]]
    assert len(toks_first) > 0, "first request: no tokens"
    assert len(toks_second) > 0, "injected request: no tokens"
    _assert_first_token(model, ids_first, ref_first, toks_first[0],
                        "first request (corrupted before injection)")
    _assert_first_token(model, ids_second, ref_second, toks_second[0],
                        "injected request (injection corrupted output)")


def test_width_cap_gated_batch_matches_ungated_greedy(mtp_model, monkeypatch,
                                                      capfd):
    """With mixed batches off, a batch wider than the cap decodes plain, and
    under greedy that has to be token-identical to the same batch decoded
    speculatively: MTP is a speed optimization, so gating it may not move a
    single token.

    Unit coverage for the gate's mechanics is tests/spec/test_mtp_width_cap.py;
    this is the end-to-end arm through the real engine and a real model.
    """
    import gmlx.spec.speculative as spec

    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    ids = [_build_text_prompt(tokenizer, 300, start=i) for i in range(3)]

    monkeypatch.setenv("GMLX_MTP_WIDTH_CAP", "0")      # uncapped reference
    spec._width_cap_memo = ("", None)
    ref = _run_mtp(model, drafter, tokenizer, ids, N_DECODE)

    # Cap 1: a model whose prompts prefill one at a time batches its rows
    # as they arrive, and a short reply can end before the third joins, so
    # only two live rows are certain.
    monkeypatch.setenv("GMLX_MTP_WIDTH_CAP", "1")
    monkeypatch.setenv("GMLX_MTP_MIXED", "0")
    spec._width_cap_memo = ("", None)
    spec._width_cap_logged.clear()
    capfd.readouterr()
    got = _run_mtp(model, drafter, tokenizer, ids, N_DECODE)
    err = capfd.readouterr().err

    assert "[spec] width-cap" in err, (
        f"gate never fired with cap=1; stderr: {err[-400:]}")
    for i, (a, b) in enumerate(zip(ref, got)):
        assert a and b, f"row {i}: empty output (ref {len(a)}, gated {len(b)})"
        _assert_greedy_match(
            model, ids[i], a, b,
            f"row {i}: gated decode vs speculative decode")


def test_width_cap_mixed_batch_matches_ungated_greedy(mtp_model, monkeypatch,
                                                      capfd):
    """A batch wider than the cap keeps speculating on its oldest rows and
    decodes the rest plain in the same verify forward. Under greedy that has
    to be token-identical to the same batch decoded without a mixed batch:
    speculatively, or plain past a drafter's width limit.

    Unit coverage for the mixed batch is tests/spec/test_mtp_mixed_batch.py;
    this is the end-to-end arm through the real engine and a real model.
    """
    import gmlx.spec.speculative as spec

    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")
    monkeypatch.setenv("GMLX_MTP_MIXED", "1")
    if not spec._mixed_policy(drafter, getattr(model, "language_model", model), 2):
        pytest.skip("this drafter and target cannot run a mixed batch")

    ids = [_build_text_prompt(tokenizer, 300, start=i) for i in range(3)]

    monkeypatch.setenv("GMLX_MTP_MIXED", "0")          # the reference never mixes
    monkeypatch.setenv("GMLX_MTP_WIDTH_CAP", "0")      # uncapped reference
    spec._width_cap_memo = ("", None)
    ref = _run_mtp(model, drafter, tokenizer, ids, N_DECODE)

    monkeypatch.setenv("GMLX_MTP_MIXED", "1")
    monkeypatch.setenv("GMLX_MTP_WIDTH_CAP", "2")      # B=3 > 2 -> mixed
    spec._width_cap_memo = ("", None)
    spec._width_cap_logged.clear()
    capfd.readouterr()
    got = _run_mtp(model, drafter, tokenizer, ids, N_DECODE)
    err = capfd.readouterr().err

    assert "[spec] mixed" in err, (
        f"no mixed batch at B=3 with cap=2; stderr: {err[-400:]}")
    assert "[spec] width-cap gate" not in err, (
        f"the mixed batch decoded plain; stderr: {err[-400:]}")
    for i, (a, b) in enumerate(zip(ref, got)):
        assert a and b, f"row {i}: empty output (ref {len(a)}, mixed {len(b)})"
        _assert_greedy_match(
            model, ids[i], a, b,
            f"row {i}: mixed decode vs unmixed decode")


def test_width_cap_leaves_single_stream_speculating(mtp_model, monkeypatch,
                                                    capfd):
    """A cap only gates batches wider than it: a lone request still drafts,
    which is where the whole speedup lives."""
    import gmlx.spec.speculative as spec

    model, drafter, config, tokenizer = mtp_model
    ids = [_build_prompt(tokenizer, 300, seed=_SEED)]

    monkeypatch.setenv("GMLX_MTP_WIDTH_CAP", "1")
    spec._width_cap_memo = ("", None)
    spec._width_cap_logged.clear()
    capfd.readouterr()
    out = _run_mtp(model, drafter, tokenizer, ids, N_DECODE)
    err = capfd.readouterr().err

    assert out and out[0], "no tokens from the single-stream run"
    assert "[spec] width-cap gate" not in err, (
        f"B=1 must never gate at cap=1; stderr: {err[-400:]}")


def _drain_generator(gen, results, inject_at):
    """Run gen to completion; fire each (trigger_fn, insert_fn) in inject_at
    once its trigger first returns True. Returns injected uid lists."""
    injected_uids = [None] * len(inject_at)
    fired = [False] * len(inject_at)
    while gen.has_work:
        _prompt_responses, gen_responses = gen.next()
        for r in gen_responses:
            if r.uid not in results:
                results[r.uid] = []
            if r.finish_reason is None:
                results[r.uid].append(int(r.token))
        for i, (trigger, insert) in enumerate(inject_at):
            if not fired[i] and trigger(results):
                injected_uids[i] = insert()
                results[injected_uids[i][0]] = []
                fired[i] = True
    gen.close()
    assert all(fired), "injection trigger never fired"
    return injected_uids


def test_scalar_injection_defers_and_completes(mtp_model):
    """A request injected while a B=1 (scalar rounds) request is decoding
    must produce its full, correct output. Previously the injection was
    merged into the scalar batch: the scalar generator never drains
    model._generator_injections, so the injected stream was truncated after
    one token, its continuation re-dispatched from the finished row's cache,
    and the stale entry poisoned the next batch's first-round drain."""
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    _install_patches()

    ids_a = _build_prompt(tokenizer, 500, seed=_SEED)
    ids_c = _build_prompt(tokenizer, 300, seed=_SEED_B)
    ref_c = _run_mtp(model, drafter, tokenizer, [ids_c], 6)[0]

    processor = _make_processor(tokenizer)
    gen = BatchGenerator(
        model, processor, sampler=GREEDY, draft_model=drafter,
        draft_kind="mtp", greedy_sampling=True, max_tokens=N_DECODE,
        prefill_step_size=_ENGINE_STEP)
    uids_a = gen.insert([ids_a], [N_DECODE],
                        prompt_kwargs=_embed_prompts(model, [ids_a]))
    results = {uids_a[0]: []}
    (uids_c,) = _drain_generator(gen, results, [(
        lambda res: len(res[uids_a[0]]) >= 3,
        lambda: gen.insert([ids_c], [N_DECODE],
                           prompt_kwargs=_embed_prompts(model, [ids_c])),
    )])

    assert not getattr(model, "_generator_injections", None), (
        "stale injection entry left on the model"
    )
    got = results[uids_c[0]]
    assert min(len(got), len(ref_c)) >= 5, (
        f"injected request truncated: {got[:6]} vs solo {ref_c}")
    _assert_greedy_match(model, ids_c, ref_c, got, "injected request vs solo")


def test_injection_when_all_rows_finish_same_round(mtp_model):
    """An injection queued while the BATCH generator's active rows all
    finish must still be adopted. Previously the all(finished) break exited
    without draining model._generator_injections: the injected request
    stalled and the stale entry was adopted by an unrelated later batch."""
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    _install_patches()

    ids_a = _build_prompt(tokenizer, 500, seed=_SEED)
    ids_b = _build_prompt(tokenizer, 1200, seed=_SEED_C)
    ids_c = _build_prompt(tokenizer, 300, seed=_SEED_B)
    ref_c = _run_mtp(model, drafter, tokenizer, [ids_c], 6)[0]

    processor = _make_processor(tokenizer)
    gen = BatchGenerator(
        model, processor, sampler=GREEDY, draft_model=drafter,
        draft_kind="mtp", greedy_sampling=True, max_tokens=N_DECODE,
        prefill_step_size=_ENGINE_STEP)
    # Tight budgets so the batch's final round comes fast; C lands either
    # mid-final-round (exit-path drain) or at a round top (loop drain) --
    # both must adopt it with correct content.
    kwargs = _embed_prompts(model, [ids_a, ids_b])
    uids_ab = gen.insert([ids_a, ids_b], [2, 3], prompt_kwargs=kwargs)
    results = {uid: [] for uid in uids_ab}
    (uids_c,) = _drain_generator(gen, results, [(
        lambda res: len(res[uids_ab[0]]) >= 1,
        lambda: gen.insert([ids_c], [N_DECODE],
                           prompt_kwargs=_embed_prompts(model, [ids_c])),
    )])

    assert not getattr(model, "_generator_injections", None), (
        "stale injection entry left on the model"
    )
    got = results[uids_c[0]]
    assert min(len(got), len(ref_c)) >= 5, (
        f"injected request truncated: {got[:6]} vs solo {ref_c}")
    _assert_greedy_match(model, ids_c, ref_c, got, "injected request vs solo")


# ---------------------------------------------------------------------------
# APC + continuous-batch injection (the production-valuable interaction)
# ---------------------------------------------------------------------------

def test_apc_hit_on_injected_request(mtp_model):
    """Request A is mid-decode; request B shares A's long cached prefix,
    gets injected, hits APC (skips prefix re-prefill), and joins the B>1
    batch with the correct first token.

    This is the production-valuable APC interaction: multi-turn chat where
    successive requests share system_prompt + conversation_history, and a
    new request arrives while a prior request is still decoding.

    Validates the only real correctness surface: an APC-restored single-row
    KVCache (with its restored offset) lands at the correct per-row
    offset/left-padding when BatchKVCache.extend injects it into the live
    batch. First-token parity on the injected, APC-hit row proves that
    alignment is correct.

    Also asserts that PromptProcessingBatch prefills single-request (B=1)
    -- if mlx-vlm ever coalesces prefills into B>1, the b==1 guard in
    mtp_prefill silently disables APC and this test fails loudly via the
    APC-hit assertion rather than producing a silent degradation.
    """
    import logging
    from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

    model, drafter, config, tokenizer = mtp_model
    if not _drafter_supports_batch(drafter):
        pytest.skip("drafter does not support batched reset (assistant-model)")

    _install_patches()

    # Clear any prior APC state so we control the cache lifecycle.
    if hasattr(model, "_spec_prefix_cache"):
        del model._spec_prefix_cache

    # Build a long shared prefix (request A's full prompt).
    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED)

    # Request B = same prefix + a distinct suffix.
    # Mid-phrase ending (see test_apc_warm_start): sentence-final suffixes
    # near-tie EOS at the first token.
    suffix_text = (
        " Now consider the thermodynamic implications of Landauer's "
        "principle on reversible computation, with the minimum erasure "
        "cost at room temperature expressed in joules per"
    )
    suffix_ids = tokenizer.encode(suffix_text)
    ids_second = prefix_ids + suffix_ids

    # Solo B=1 references for both requests.
    ref_first = _ref_first_token(model, prefix_ids)
    ref_second = _ref_first_token(model, ids_second)

    processor = _make_processor(tokenizer)
    gen = BatchGenerator(
        model,
        processor,
        sampler=GREEDY,
        draft_model=drafter,
        draft_kind="mtp",
        greedy_sampling=True,
        max_tokens=N_DECODE,
        prefill_step_size=_ENGINE_STEP,
    )

    # Insert request A -- its prefill stores the APC entry.
    kwargs_first = _embed_prompts(model, [prefix_ids])
    uids_first = gen.insert(
        [prefix_ids], [N_DECODE], prompt_kwargs=kwargs_first
    )

    results = {uids_first[0]: []}
    injected = False
    uids_second = None
    apc_hit_seen = False

    # Capture APC log to verify the hit actually fired.
    apc_log = logging.getLogger("gmlx.spec.mtp_prefill")
    log_messages = []
    handler = logging.Handler()
    handler.emit = lambda record: log_messages.append(record.getMessage())
    apc_log.addHandler(handler)
    old_level = apc_log.level
    apc_log.setLevel(logging.INFO)

    try:
        while gen.has_work:
            _prompt_responses, gen_responses = gen.next()
            for r in gen_responses:
                if r.uid not in results:
                    results[r.uid] = []
                if r.finish_reason is None:
                    results[r.uid].append(int(r.token))

            # After request A has emitted a few tokens (proving it is
            # mid-decode), inject request B which shares A's prefix.
            if not injected and len(results[uids_first[0]]) >= 3:
                kwargs_second = _embed_prompts(model, [ids_second])
                uids_second = gen.insert(
                    [ids_second], [N_DECODE], prompt_kwargs=kwargs_second
                )
                results[uids_second[0]] = []
                injected = True
    finally:
        apc_log.removeHandler(handler)
        apc_log.setLevel(old_level)

    gen.close()

    assert injected, "injection never fired (first request finished too fast)"

    # Verify APC actually fired on request B's prefill.
    apc_hit_seen = any("APC hit" in m for m in log_messages)
    assert apc_hit_seen, (
        "APC hit did not fire on the injected request -- either "
        "PromptProcessingBatch is no longer single-request (B=1), or the "
        "prefix was not cached after request A's prefill. "
        "Log messages: " + "; ".join(log_messages[-5:])
    )

    toks_first = results[uids_first[0]]
    toks_second = results[uids_second[0]]
    assert len(toks_first) > 0, "first request: no tokens"
    assert len(toks_second) > 0, "injected request: no tokens"

    _assert_first_token(model, prefix_ids, ref_first, toks_first[0],
                        "request A (corrupted before injection)")
    _assert_first_token(
        model, ids_second, ref_second, toks_second[0],
        "injected APC-hit request B (APC-restored cache offset misaligned "
        "after BatchKVCache.extend injection)")


# ---------------------------------------------------------------------------
# Logprobs from the verify logits
# ---------------------------------------------------------------------------

_LP_K = 20
# The floor of the bound on a value MTP and plain decode both report. A
# verify block and a one-token decode step differ in GEMM width, and the
# logits are bf16, whose step is 0.125 between 16 and 32: 0.25 nats, or
# 0.02 probability deep in the tail, where a bf16 step is a large move in
# nats. On a MoE the same rounding flips routing near ties (at one measured
# position, the top-10 of Qwen3.8-Flash-Next's 512 experts sit 1e-5 to
# 5e-3 apart in router probability), and an alternative moves by up to 2
# nats. Plain decode moves it as far against itself when only its prefill
# chunk changes. A plain run with a _LP_ALT_STEP prefill chunk is the
# reference: before the first step where it picks another token than plain
# (the cut), a row's bound on the chosen token's own value is twice plain's
# largest move of it against that run, never under the floor, where a dense
# model stays, and a shared alternative's ceiling is twice plain's largest
# move of one, never under _LP_FLIP_CEIL, 1 nat or 0.08 probability: route
# flips at verified positions build up over a verify history as a chunk
# change's do in plain, and a verify that carries a wrong state moves one
# further. The reference leaves out step 0, the prefill's token, which MTP
# shares with plain. At the cut the other chunk's routes have parted from
# plain's, and MTP's may part the same way, so that step is left out; past
# it there is no reference and the floors hold. _LP_ALT_CEIL bounds the
# last-in-chunk lever's move, which is a chunk change too.
_LP_TOL = 0.25
_LP_PROB_TOL = 0.02
_LP_ALT_STEP = 64
_LP_ALT_CEIL = 8.0
_LP_FLIP_CEIL = 4.0
# The widest fork window past a cut: a wide drafter's block would put a long
# span under the flip ceiling and waive the row-0 floor.
_LP_FORK_WINDOW = 8


def _run_lp(model, drafter, tokenizer, ids_list, n, step=_ENGINE_STEP,
            apc_manager=None, chunks=None):
    """Greedy rows that want logprobs: (tokens, entries) per row, every
    response included. ``drafter`` None runs plain decode; ``step`` is the
    prefill chunk. ``apc_manager`` serves the rows through that manager,
    as _run_mtp does, and ``chunks`` collects the prefill chunk lengths."""
    from gmlx._vendor.mlx_vlm.generate.ar import (BatchGenerator,
                                                  PromptProcessingBatch)
    from gmlx.serve.row_sampling import RowSettings

    _install_patches()
    processor = _make_processor(tokenizer)
    prompt_kwargs = _embed_prompts(model, ids_list)
    extra = {}
    if apc_manager is not None:
        salt = _server_apc_salt(model, processor)
        for kw in prompt_kwargs:
            kw["_apc_semantic_hash"] = salt
        extra["apc_manager"] = apc_manager
    gen = BatchGenerator(
        model, processor, sampler=GREEDY,
        draft_model=drafter, draft_kind="mtp" if drafter is not None else None,
        greedy_sampling=True, max_tokens=n, prefill_step_size=step,
        logprobs_cap=_LP_K, **extra)
    rs = RowSettings(logprobs=True, top_k=_LP_K)
    orig_step = PromptProcessingBatch.prompt_step

    def record(self):
        done = orig_step(self)
        if done and chunks is not None:
            chunks.append(int(done))
        return done

    PromptProcessingBatch.prompt_step = record
    try:
        uids = gen.insert(ids_list, [n] * len(ids_list),
                          prompt_kwargs=prompt_kwargs,
                          row_settings=[rs] * len(ids_list))
        out = {u: ([], []) for u in uids}
        while gen.has_work:
            _p, resps = gen.next()
            for r in resps:
                if r.token is None:
                    continue
                out[r.uid][0].append(int(r.token))
                out[r.uid][1].append((r.token_logprob, r.top_logprobs))
        gen.close()
    finally:
        PromptProcessingBatch.prompt_step = orig_step
    return [out[u] for u in uids]


def _lp_gaps(a, b, n, fork=True):
    """The largest gaps between two runs of one row over its first ``n``
    steps, or up to where the two runs part when that comes first, and
    the step after, in units of the floor, as (chosen, alternatives): the
    chosen token's value over _LP_TOL while both runs emit it, and each
    shared alternative's nats over _LP_TOL or its probability over
    _LP_PROB_TOL, whichever is smaller. At a step where both runs emit one
    token, that token counts as chosen and is left out of the
    alternatives. At the first divergence the emitted tokens differ, but
    the alternatives still describe the same position, and both emitted
    tokens count among them. ``fork`` False leaves the step where the runs
    part out."""
    (a_toks, a_lps), (b_toks, b_lps) = a, b
    k = _first_divergence(a_toks, b_toks)
    m = n if k is None else min(n, k)
    last = m + 1 if fork or k is None else m
    chosen = alts = 0.0
    for i, ((a_lp, a_top), (b_lp, b_top)) in enumerate(
            zip(a_lps[:last], b_lps[:last])):
        if i < m:
            chosen = max(chosen, abs(a_lp - b_lp) / _LP_TOL)
        a_d, b_d = dict(a_top), dict(b_top)
        for t in a_d.keys() & b_d.keys():
            if i < m and t == a_toks[i]:
                continue
            alts = max(alts, min(
                abs(a_d[t] - b_d[t]) / _LP_TOL,
                abs(math.exp(a_d[t]) - math.exp(b_d[t])) / _LP_PROB_TOL))
    return chosen, alts


def _lp_span(a, b, lo, hi):
    """_lp_gaps of runs ``a`` and ``b`` over steps ``lo`` to ``hi`` - 1,
    where the two emit the same tokens."""
    (a_toks, a_lps), (b_toks, b_lps) = a, b
    return _lp_gaps((a_toks[lo:hi], a_lps[lo:hi]),
                    (b_toks[lo:hi], b_lps[lo:hi]), max(0, hi - lo),
                    fork=False)


def _verify_widths(monkeypatch):
    """A list that collects the block width, drafted tokens and the root,
    of every verify round the run records."""
    import importlib
    widths = []
    for name in ("gmlx.spec.helpers", "gmlx.spec.speculative",
                 "gmlx._vendor.mlx_vlm.speculative.common",
                 "gmlx._vendor.mlx_vlm.speculative.mtp",
                 "gmlx._vendor.mlx_vlm.speculative.dflash",
                 "gmlx._vendor.mlx_vlm.speculative.eagle3"):
        mod = importlib.import_module(name)

        def record(draft_model, accepted, draft_count,
                   _fn=mod._record_speculative_round):
            widths.append(int(draft_count) + 1)
            return _fn(draft_model, accepted, draft_count)
        monkeypatch.setattr(mod, "_record_speculative_round", record)
    return widths


def _lp_gap(a, b, n, fork=True):
    """The larger of the two gaps of _lp_gaps."""
    return max(_lp_gaps(a, b, n, fork))


def _fork_margin(s, p, k):
    """At the step ``k`` where runs ``s`` and ``p`` part, ``p``'s value of
    its own token over its value of the token ``s`` emitted, in units of
    _LP_TOL: within the bound, the two tokens are a near tie in ``p``. A
    token ``p`` ranks outside its top entries is no tie."""
    lp, top = p[1][k]
    return (lp - dict(top).get(s[0][k], -math.inf)) / _LP_TOL


def test_a_fork_to_a_token_plain_ranks_third_is_no_near_tie():
    # Plain's top two at the fork sit 0.2 nats apart. MTP emitting plain's
    # second token is the near tie a verify block's rounding may break the
    # other way; MTP emitting plain's third, or a token past plain's top
    # entries, is not.
    x, a, b, c, d = 9, 1, 2, 3, 4
    calm = (-0.001, [(x, -0.001), (a, -8.0), (b, -9.0), (c, -9.5)])

    def run(pick, entry):
        return [x] * 5 + [pick, x], [calm] * 5 + [entry, calm]

    plain = run(a, (-0.6, [(a, -0.6), (b, -0.8), (c, -3.0), (x, -5.0)]))
    second = run(b, (-0.5, [(b, -0.5), (a, -0.9), (c, -3.0), (x, -5.0)]))
    third = run(c, (-0.5, [(c, -0.5), (a, -1.5), (b, -2.0), (x, -5.0)]))
    outside = run(d, (-0.5, [(d, -0.5), (a, -1.5), (b, -2.0), (x, -5.0)]))
    k = _first_divergence(third[0], plain[0])
    assert k == 5
    assert _fork_margin(second, plain, k) <= 1.0
    assert _fork_margin(third, plain, k) > 1.0
    assert _fork_margin(outside, plain, k) == math.inf


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_l1_restore_matches_a_live_cache(mtp_model, tmp_path, tier):
    """A turn served from the checkpoint tier gives the first-token
    logprobs of the bare model on a live cache that ran the same forwards:
    turn 1's prefill chunks, then the warm turn's. The L1 first-token
    asserts accept a near tie, so this holds the restore to the logits."""
    from gmlx._vendor.mlx_lm.models.cache import make_prompt_cache
    from gmlx._vendor.mlx_vlm.apc import APCManager, DiskBlockStore

    model, drafter, _config, tokenizer = mtp_model
    if not _is_hybrid(model):
        pytest.skip("not a hybrid model; checkpoint tier not applicable")
    _install_patches()
    _clear_l0(model)
    prefix_ids = _build_prompt(tokenizer, 3000, seed=_SEED_E)
    turn2_ids = _l1_turn2_ids(tokenizer, prefix_ids)

    def manager():
        if tier == "memory":
            return APCManager(num_blocks=2048, block_size=16)
        return APCManager(
            num_blocks=2048, block_size=16,
            disk=DiskBlockStore(tmp_path / "apc", namespace="test"))

    head, tail = [], []
    m = manager()
    try:
        _run_lp(model, drafter, tokenizer, [prefix_ids], 4,
                apc_manager=m, chunks=head)
        if tier == "disk":
            model._kq_apc_manager = None
            m.close()  # joins the disk writer
            m = manager()
        _clear_l0(model)
        with _capture_spec_log() as messages:
            toks, lps = _run_lp(model, drafter, tokenizer, [turn2_ids], 4,
                                apc_manager=m, chunks=tail)[0]
        assert any("tier=ckpt" in x for x in messages), (
            "warm turn not served by the checkpoint tier; log: "
            + "; ".join(messages[-5:]))
    finally:
        model._kq_apc_manager = None
        m.close()
        _clear_l0(model)

    # The live cache replays the two turns' prefill forwards. Where a
    # turn's chunks stop one token short of its prompt, the engine ran
    # that token outside prefill and the replay has no forward for it.
    short = (len(prefix_ids) - sum(head),
             len(turn2_ids) - len(prefix_ids) - sum(tail))
    if 1 in short and all(n in (0, 1) for n in short):
        pytest.skip("the prefill chunks stop one token short of the prompt")
    assert short == (0, 0), (head, tail)
    parts = head + tail

    mx.clear_cache()
    lm = model.language_model
    cache = make_prompt_cache(lm)
    pos = 0
    for n in parts:
        row = _head_last(
            lm, mx.array([turn2_ids[pos:pos + n]], dtype=mx.int32), cache)
        mx.eval(row)
        pos += n
    row = row.astype(mx.float32)
    live = row - mx.logsumexp(row)

    gap = max(abs(float(lp) - float(live[int(t)])) for t, lp in lps[0][1])
    assert gap < 1e-3, (
        f"restore moved the first-token logprobs by {gap:.4f} "
        f"(forwards {parts})")
    assert toks[0] == int(mx.argmax(row).item()), (
        f"warm first token {toks[0]} is not the live cache's pick "
        f"{int(mx.argmax(row).item())} (forwards {parts})")


# Texts (indices into _SEEDS) the targets decode past 24 tokens: the test
# holds on every one, so no single text is the one that passes.
_LP_SEEDS = (1, 2, 4, 5)


@pytest.mark.parametrize("seed", _LP_SEEDS)
@pytest.mark.parametrize("rows", [1, 2])
def test_mtp_logprobs_match_a_plain_run(mtp_model, rows, seed, monkeypatch):
    """Every MTP token carries its entry, its top entry is the greedy token
    at the token's own value, and on the shared greedy tokens the values
    match a run without speculation (see _LP_TOL). The MTP run prefills as
    plain does, its last prompt token alone (GMLX_SPEC_LAST_IN_CHUNK off)
    and with the prefix cache off: rows share a prefix and items repeat a
    prompt, and a hit would split the prefill where plain's does not. So
    the two differ by the verify alone. The step where plain's run with
    the other prefill chunk first picks another token (the cut) is left
    out: that run's routes part from plain's there, and MTP's may part the
    same way. Before it the chosen
    token's own value is held within the row's bound and a shared
    alternative within its ceiling, past it within the floors: on a MoE
    the verify's rounding flips router near ties at verified positions,
    and the flips build up over the verify history as a chunk change's do
    in plain. Where the two greedy runs first pick different tokens, both
    read the same position, so plain's values of the two tokens there must
    sit within the row's bound (``_fork_margin``): a near tie a verify
    block's rounding may break the other way. At the cut MTP may pick the
    other chunk's token instead, which ends the row however short. Within
    one verify block past the cut the margin is held within _LP_FLIP_CEIL,
    since the route flips there came before; further on, within the
    row's bound. Past the fork the runs
    decode different texts and are not compared, and a run that emits an
    end token there stops. On a target whose MTP prefill runs the
    last token in the last chunk by default, that run changes the chunk
    shape as the other prefill chunk changes plain's, and is held against
    the MTP run without it as plain is against the other chunk: the step
    where they part included, and their values of the two tokens there
    read from both runs, within _LP_ALT_CEIL."""
    from gmlx.spec import engine, mtp_prefill

    model, drafter, _config, tokenizer = mtp_model
    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", True)
    # The default seed is not among them: Flash-Next ends a 120-token
    # prompt on it at its fifth token, inside its first verify round.
    ids_list = [_build_prompt(tokenizer, 120 + 40 * i, seed=_SEEDS[seed])
                for i in range(rows)]
    lm = getattr(model, "language_model", model)
    lever = (mtp_prefill._LAST_IN_CHUNK
             if mtp_prefill._LAST_IN_CHUNK is not None
             else bool(getattr(lm, "prefill_last_in_chunk", False)))
    lever = lever and not getattr(drafter, "uses_shared_kv", True)
    spec_in = (_run_lp(model, drafter, tokenizer, ids_list, 24)
               if lever else [None] * rows)
    monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", False)
    widths = _verify_widths(monkeypatch)
    spec = _run_lp(model, drafter, tokenizer, ids_list, 24)
    # The widest verify block of the run, capped; none verified gives none.
    width = min(max(widths, default=0), _LP_FORK_WINDOW)
    plain = _run_lp(model, None, tokenizer, ids_list, 24)
    alt = _run_lp(model, None, tokenizer, ids_list, 24, step=_LP_ALT_STEP)
    eos = set(getattr(tokenizer, "eos_token_ids", None) or ())
    compared, waived = [], []
    for r, (s, p, q, si) in enumerate(zip(spec, plain, alt, spec_in)):
        (s_toks, s_lps), (p_toks, _) = s, p
        # A run ends early only where it emits an end token.
        for toks in (s_toks,) + ((si[0],) if si else ()):
            assert len(toks) == 24 or (toks and toks[-1] in eos), toks
        assert all(lp is not None and len(top) == _LP_K for lp, top in s_lps)
        for toks, lps in (s, p, q) + ((si,) if si else ()):
            for t, (lp, top) in zip(toks, lps):
                assert top[0][1] == lp and dict(top).get(t) == lp, t
        k = _first_divergence(s_toks, p_toks)
        n = len(s_toks) if k is None else k
        cut = _first_divergence(p_toks, q[0])
        m = n if cut is None else min(cut, n)
        # Step 0 is the prefill's token, which MTP shares with plain.
        pc, pa = _lp_span(p, q, 1, m)
        bound = max(1.0, 2 * pc)
        ceil = max(_LP_FLIP_CEIL, 2 * pa)
        gap, alt_move = _lp_span(s, p, 0, m)
        gap2, alt2 = (0.0, 0.0) if m == n else _lp_span(s, p, m + 1, n)
        margin = None if k is None else _fork_margin(s, p, k)
        q_tok = None if k is None or k >= len(q[0]) else q[0][k]
        # A fork at the cut, or within one verify block past it, may follow
        # the routes that parted there.
        near = k is not None and cut is not None and cut <= k <= cut + width
        at_cut = near and k == cut and (s_toks[k] == q_tok or margin <= bound)
        # A third token at the cut fails here, before the floor.
        assert at_cut or not (near and k == cut), (
            f"at the cut {k}, MTP picks neither plain's token nor the "
            f"other chunk's, and plain reads its token {margin:.3f} floor "
            f"units over MTP's: no near tie (bound {bound:.3f})")
        if at_cut and n < 4:
            print(f"[lp] seed {seed} rows={rows} row {r}: short, {n} steps, "
                  f"a fork at the cut")
        elif len(s_toks) >= 4 or not s_toks or s_toks[-1] not in eos:
            # A row that did not end on an end token before step 4.
            assert n >= 4, (f"{n} steps, cut {cut}", s_toks, p_toks)
        compared.append(n)
        waived.append(near)
        # A divergence: the step, the tokens of MTP, plain and the other
        # chunk there, and plain's margin of its token over MTP's.
        fork = None if k is None else (
            k, s_toks[k], p_toks[k], q_tok, round(margin * _LP_TOL, 4))
        print(f"[lp] seed {seed} rows={rows} row {r}: {n} steps, cut "
              f"{cut}; before it chosen gap {gap:.3f}, bound {bound:.3f}, "
              f"alternatives gap {alt_move:.3f}, ceiling {ceil:.3f}; past "
              f"it chosen gap {gap2:.3f}, alternatives gap {alt2:.3f} (x "
              f"{_LP_TOL} nats or {_LP_PROB_TOL} prob); fork {fork}, verify "
              f"width {width}; plain against the {_LP_ALT_STEP} chunk on "
              f"{f'steps 1 to {m - 1}' if m > 1 else 'no steps'}: chosen "
              f"{pc:.3f}, alternatives {pa:.3f}")
        lever_gap = lever_margin = None
        if si is not None:
            # The last token in the last chunk against it alone, both MTP,
            # measured as the other prefill chunk moves plain: the step
            # where the runs part included, the margin read from both.
            ki = _first_divergence(si[0], s_toks)
            ni = len(s_toks) if ki is None else ki
            lever_gap = _lp_gap(si, s, ni)
            lever_margin = None if ki is None else max(
                _fork_margin(si, s, ki), _fork_margin(s, si, ki))
            print(f"[lp] seed {seed} rows={rows} row {r}: last token in "
                  f"the last chunk against alone: {ni} steps, gap "
                  f"{lever_gap:.3f}, fork "
                  f"margin {lever_margin}, ceiling {_LP_ALT_CEIL}")
        assert gap <= bound, (
            f"the chosen token's value moves {gap:.3f} floor units between "
            f"MTP and plain before the cut, past the row's bound {bound:.3f}")
        assert alt_move <= ceil, (
            f"a shared alternative moves {alt_move:.3f} floor units between "
            f"MTP and plain before the cut, past both twice plain's move "
            f"against the other chunk and the floor ({ceil:.3f})")
        assert gap2 <= 1.0 and alt2 <= _LP_FLIP_CEIL, (
            f"past the cut at {cut}, MTP moves the chosen value {gap2:.3f} "
            f"and a shared alternative {alt2:.3f} floor units against plain, "
            f"past the floors (1.0, {_LP_FLIP_CEIL})")
        if near and k != cut:
            assert margin <= _LP_FLIP_CEIL, (
                f"MTP and plain pick different tokens at step {k}, within "
                f"one verify block ({width}) past the cut at {cut}, where "
                f"plain reads its token {margin:.3f} floor units over MTP's: "
                f"past {_LP_FLIP_CEIL}")
        elif k is not None:
            assert margin <= bound, (
                f"MTP and plain pick different tokens at step {k}, where "
                f"plain reads its token {margin:.3f} floor units over MTP's: "
                f"no near tie (bound {bound:.3f})")
        if si is not None:
            assert lever_gap <= _LP_ALT_CEIL, (
                f"the last token in the last chunk moves MTP {lever_gap:.3f} "
                f"floor units against it alone, past the largest chunk move "
                f"measured ({_LP_ALT_CEIL})")
            assert lever_margin is None or lever_margin <= _LP_ALT_CEIL, (
                lever_margin, _LP_ALT_CEIL)
    # Tokens past the first verify round on the first row, or what a
    # verify carries into the next round goes unchecked. Only that row is
    # sure to verify: a batch wider than the verify width cap decodes
    # plain. A row that forks at the cut or within one verify block past
    # it ends where the other chunk's routes parted from plain's.
    assert compared[0] >= 8 or waived[0], (compared, waived)


def _first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


# ---------------------------------------------------------------------------
# Thinking-budget message on the MTP rounds
# ---------------------------------------------------------------------------

_BUDGET_MESSAGE = "\n\nI am out of time, so I will answer now."


@pytest.mark.parametrize("budget", [8, 0])
def test_mtp_budget_message_then_end_marker(mtp_model, budget):
    """A lone greedy MTP row with a budget and a message: the message's ids
    and the end marker land whole, within one draft block of the budget, and
    the reasoning ends with the message. A budget of 0 on a prompt that
    opens the block lets no thinking token through."""
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.generate.ar import (
        BatchGenerator,
        PromptProcessingBatch,
    )
    from gmlx._vendor.mlx_vlm.server.generation import GenerationArguments
    from gmlx.gen.thinking_budget import (
        _forced_close_ids,
        answer_steer_ids,
        budget_message_ids,
    )
    from gmlx.serve.patches import mtp_thinking
    from gmlx.spec.helpers import _resolve_block_total

    model, drafter, _config, tokenizer = mtp_model
    _install_patches()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain why the sky is blue."}],
        add_generation_prompt=True, tokenize=False, enable_thinking=True)
    think = prompt.rfind("<think>")
    if think != -1 and "</think>" in prompt[think:]:
        # A template that closes the block at once: open it, so the model
        # thinks.
        prompt = prompt[:think] + "<think>\n"
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    args = GenerationArguments(max_tokens=64, thinking_budget=budget,
                               thinking_budget_message=_BUDGET_MESSAGE)
    hook = mtp_thinking._build_hook(SimpleNamespace(tokenizer=tokenizer), args,
                                    mx.array([ids]))
    if hook is None:
        pytest.skip("no thinking markers resolve for this model")
    forced = list(hook.forced_ids)
    message = list(budget_message_ids(tokenizer, _BUDGET_MESSAGE))
    assert forced[:len(message)] == message
    # The close leads into the answer with the format's header where it has
    # one (Inkling's), as the engine builds it.
    end = list(hook.end_seq)
    want = _forced_close_ids(tokenizer, budget, end,
                             answer_steer_ids(tokenizer, hook.start_seq),
                             message_ids=message)[1]
    assert forced == want
    steer = want[len(message) + len(end):]
    seed, prompt_open = hook.count, hook.in_thinking
    carrier = mtp_thinking._HookCarrier()
    carrier._kq_mtp_hook = hook

    saved = PromptProcessingBatch.generate
    try:
        mtp_thinking._install_transport(PromptProcessingBatch)
        gen = BatchGenerator(
            model, _make_processor(tokenizer), sampler=GREEDY,
            draft_model=drafter, draft_kind="mtp", greedy_sampling=True,
            max_tokens=64, prefill_step_size=_ENGINE_STEP)
        (uid,) = gen.insert([ids], [64],
                            prompt_kwargs=_embed_prompts(model, [ids]),
                            thinking_budget_criteria=[carrier])
        out = []
        while gen.has_work:
            _p, resps = gen.next()
            out += [int(r.token) for r in resps
                    if r.uid == uid and r.token is not None]
        gen.close()
    finally:
        PromptProcessingBatch.generate = saved

    at = next((i for i in range(len(out))
               if out[i:i + len(forced)] == forced), None)
    if not prompt_open and hook.start_seq:
        start = len(hook.start_seq)
        opened = next((i + start for i in range(len(out))
                       if tuple(out[i:i + start]) == hook.start_seq), None)
        if opened is None:
            assert at is None, tokenizer.decode(out)
            pytest.skip("the model opened no thinking block")
    else:
        opened = 0
    block = _resolve_block_total(drafter, None)
    if at is None:
        end = list(hook.end_seq)
        close = next((i for i in range(opened, len(out))
                      if out[i:i + len(end)] == end), None)
        if close is not None and close - opened + seed <= budget + block:
            pytest.skip("the model closed its thinking inside the budget")
    assert at is not None, tokenizer.decode(out)
    if budget == 0 and prompt_open:
        assert at == 0, tokenizer.decode(out)
    thought = at - opened + seed
    assert budget <= thought <= budget + block, (thought, block)
    reasoning = tokenizer.decode(out[:at + len(forced)])
    assert reasoning.endswith(_BUDGET_MESSAGE + tokenizer.decode(end + steer))
