#!/usr/bin/env python3
"""Multi-sample rollouts (n > 1), exact return_sampled_logprobs, and
return_token_ids on /v1/completions and /v1/chat/completions."""
from __future__ import annotations

import importlib
import json
import math
import threading
import types

import mlx.core as mx
import numpy as np
import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

from f32_exact import f32_exact  # noqa: E402
from gmlx._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper  # noqa: E402
from gmlx._vendor.mlx_vlm.generate import ar as _AR  # noqa: E402
from gmlx._vendor.mlx_vlm.server import generation as _GEN  # noqa: E402
from gmlx.gen.sampling import PositionedSampler  # noqa: E402
from gmlx.serve import bridge_vlm as _serving  # noqa: E402
from gmlx.serve import patches as sp  # noqa: E402
from gmlx.serve import rollout_sampling as rs_mod  # noqa: E402
from gmlx.serve import row_sampling as rsm  # noqa: E402
from gmlx.serve.bridge_vlm import _make_text_processor  # noqa: E402
from gmlx.serve.row_sampling import RowSampler, RowSettings  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_OPENAI = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
_RUNTIME = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime
_SCHEMAS = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")


def _ref_filtered_logprobs_f64(
    logits_np: np.ndarray,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Float64 analytical log-probability table under PositionedSampler's
    llama.cpp filter order (top_k -> top_p -> min_p -> temperature)."""
    b, v = logits_np.shape
    out = np.full((b, v), -np.inf, dtype=np.float64)
    has_filter = top_k > 0 or top_p < 1.0 or min_p > 0.0
    for row in range(b):
        x = logits_np[row].astype(np.float64)
        if not has_filter:
            scaled = x * (1.0 / temperature)
            lse = np.log(np.sum(np.exp(scaled - np.max(scaled)))) + np.max(scaled)
            out[row] = scaled - lse
            continue
        k = top_k if 0 < top_k < v else min(1024, v)
        order = np.argsort(-x, kind="stable")[:k]
        cand = x[order]
        probs = np.exp(cand - np.max(cand))
        probs /= np.sum(probs)
        cum = np.cumsum(probs) - probs
        keep = np.zeros(k, dtype=bool)
        keep[0] = True
        for i in range(1, k):
            ok_p = (top_p >= 1.0) or (cum[i] < top_p)
            ok_m = (min_p <= 0.0) or (probs[i] >= probs[0] * min_p)
            keep[i] = ok_p and ok_m
        kept_ids = order[keep]
        scaled = cand[keep] * (1.0 / temperature)
        lse = np.log(np.sum(np.exp(scaled - np.max(scaled)))) + np.max(scaled)
        out[row, kept_ids] = scaled - lse
    return out


# ---------------------------------------------------------------------------
# 1. Analytical parity for PositionedSampler & RowSampler (GPU + CPU)
# ---------------------------------------------------------------------------


@f32_exact
@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.7])
def test_positioned_sampler_unfiltered_logprobs_parity(temperature):
    rng = np.random.default_rng(1234 + int(temperature * 100))
    logits_np = rng.normal(0.0, 2.0, size=(4, 128)).astype(np.float32)
    ref = _ref_filtered_logprobs_f64(logits_np, temperature=temperature)

    sampler = PositionedSampler(temperature=temperature, seed=7)
    toks, lps = sampler.sample_target(
        mx.array(logits_np),
        row_ids=[0, 0, 0, 0],
        positions=[0, 1, 2, 3],
        return_logprobs=True,
    )
    mx.eval(toks, lps)
    for b in range(4):
        tid = int(toks[b].item())
        got = float(lps[b].item())
        want = float(ref[b, tid])
        assert math.isfinite(got)
        assert abs(got - want) < 1e-5, f"row {b}: got {got}, want {want}"

    # Token IDs must be identical with return_logprobs=False.
    toks_only = sampler.sample_target(
        mx.array(logits_np),
        row_ids=[0, 0, 0, 0],
        positions=[0, 1, 2, 3],
    )
    mx.eval(toks_only)
    assert toks.tolist() == toks_only.tolist()


@f32_exact
@pytest.mark.parametrize(
    "cfg",
    [
        dict(temperature=0.8, top_k=5),
        dict(temperature=1.3, top_p=0.75),
        dict(temperature=0.9, min_p=0.15),
        dict(temperature=0.7, top_k=12, top_p=0.85, min_p=0.05),
        dict(temperature=1.0, top_k=1),
    ],
)
def test_positioned_sampler_filtered_logprobs_parity(cfg):
    rng = np.random.default_rng(42)
    logits_np = rng.normal(0.0, 1.8, size=(3, 96)).astype(np.float32)
    ref = _ref_filtered_logprobs_f64(logits_np, **cfg)

    sampler = PositionedSampler(seed=19, **cfg)
    toks, lps = sampler.sample_target(
        mx.array(logits_np),
        row_ids=[0, 0, 0],
        positions=[2, 5, 9],
        return_logprobs=True,
    )
    mx.eval(toks, lps)
    for b in range(3):
        tid = int(toks[b].item())
        got = float(lps[b].item())
        want = float(ref[b, tid])
        assert math.isfinite(want), f"sampled token {tid} outside filtered support"
        assert abs(got - want) < 1e-5, f"cfg={cfg} row={b}: got {got}, want {want}"
        if cfg.get("top_k") == 1:
            assert got == pytest.approx(0.0, abs=1e-6)


@f32_exact
def test_positioned_sampler_large_vocab_topk_kernel_logprobs_parity():
    """Large vocab (V >= HIER_MIN_V, k <= 32) exercises the fused Metal
    _topk_filter_kernel on GPU (where order=None) and hierarchical topk on CPU."""
    rng = np.random.default_rng(99)
    vocab = 32768
    logits_np = rng.normal(0.0, 1.5, size=(2, vocab)).astype(np.float32)
    # Give distinct peaks so ranking has no ties.
    for b in range(2):
        for r in range(16):
            logits_np[b, 100 + r * 37 + b] = 12.0 - r * 0.4
    cfg = dict(temperature=0.85, top_k=16, top_p=0.9, min_p=0.02)
    ref = _ref_filtered_logprobs_f64(logits_np, **cfg)

    sampler = PositionedSampler(seed=31, **cfg)
    toks, lps = sampler.sample_target(
        mx.array(logits_np),
        row_ids=[0, 0],
        positions=[1, 4],
        return_logprobs=True,
    )
    mx.eval(toks, lps)
    for b in range(2):
        tid = int(toks[b].item())
        got = float(lps[b].item())
        want = float(ref[b, tid])
        assert math.isfinite(want)
        assert abs(got - want) < 1e-4, f"row {b}: got {got}, want {want}"


@f32_exact
def test_row_sampler_mixed_batch_greedy_and_sampled_logprobs():
    rng = np.random.default_rng(77)
    logits_np = rng.normal(0.0, 1.6, size=(4, 64)).astype(np.float32)
    lp = mx.array(logits_np)

    s_unfilt = PositionedSampler(temperature=0.8)
    s_filt = PositionedSampler(temperature=1.2, top_k=6, top_p=0.9)
    rows = {
        1: RowSettings(
            sampler=None,
            sampled_logprobs=True,
            key=rsm.GREEDY_KEY + (("sampled_logprobs", True),),
        ),
        2: RowSettings(
            sampler=s_unfilt,
            seed=11,
            sampled_logprobs=True,
            key=(0.8, 1.0, 0, 0.0, 0.0, False, 1.0, ("sampled_logprobs", True)),
        ),
        3: RowSettings(
            sampler=PositionedSampler(temperature=0.8),
            seed=22,
            sampled_logprobs=False,
            key=(0.8, 1.0, 0, 0.0, 0.0, False, 1.0),
        ),
        4: RowSettings(
            sampler=s_filt,
            seed=33,
            sampled_logprobs=True,
            key=(1.2, 0.9, 6, 0.0, 0.0, False, 1.0, ("sampled_logprobs", True)),
        ),
    }
    rs = RowSampler(rows, RowSettings())
    with rs.bind([1, 2, 3, 4]):
        assert rs.effective() is rs
        toks, slps = rs.sample_target(
            lp, row_ids=[0, 0, 0, 0], positions=[0, 1, 2, 3], return_logprobs=True
        )
    mx.eval(toks, slps)

    assert int(toks[0].item()) == int(np.argmax(logits_np[0]))
    assert float(slps[0].item()) == 0.0

    ref1 = _ref_filtered_logprobs_f64(logits_np[1:2], temperature=0.8)[0]
    assert abs(float(slps[1].item()) - float(ref1[int(toks[1].item())])) < 1e-5

    # Row 3 did not request sampled_logprobs (placeholder 0.0, dropped in next()).
    assert float(slps[2].item()) == 0.0

    ref3 = _ref_filtered_logprobs_f64(
        logits_np[3:4], temperature=1.2, top_k=6, top_p=0.9
    )[0]
    assert abs(float(slps[3].item()) - float(ref3[int(toks[3].item())])) < 1e-5


# ---------------------------------------------------------------------------
# 2. Engine plumbing: PromptProcessingBatch.generate & GenerationBatch.next
# ---------------------------------------------------------------------------


class _DummyCache:
    def __init__(self, n: int):
        self.n = n
        self.state = []

    def to_batch(self, left_padding):
        return _DummyCache(len(left_padding))

    def filter(self, keep_arr):
        self.n = int(keep_arr.shape[0])

    def extend(self, other):
        self.n += other.n


class _TableLM:
    """Deterministic toy LM returning per-step distinct logits and tracking
    whether fused_greedy_decode was invoked."""

    def __init__(self, vocab: int = 32):
        self.vocab = vocab
        self.config = types.SimpleNamespace(model_type="llama")
        self.fused_calls = 0
        self.step_no = 0
        self.captured_logits: list[np.ndarray] = []
        rng = np.random.default_rng(2026)
        self._table = rng.normal(0.0, 2.0, size=(32, vocab)).astype(np.float32)

    def make_cache(self):
        return [_DummyCache(1)]

    def fused_greedy_decode(self, inputs, cache=None, **kw):
        self.fused_calls += 1
        return mx.zeros((inputs.shape[0],), dtype=mx.int32)

    def __call__(self, inputs, cache=None, inputs_embeds=None, **kw):
        b, t = inputs.shape
        rows = []
        for i in range(b):
            tok = int(inputs[i, -1].item())
            idx = (tok + self.step_no + i * 3) % self._table.shape[0]
            rows.append(self._table[idx])
        self.step_no += 1
        stacked = np.stack(rows, axis=0)
        self.captured_logits.append(stacked.copy())
        out = mx.array(stacked)[:, None, :]
        if t > 1:
            out = mx.broadcast_to(out, (b, t, self.vocab))
        return types.SimpleNamespace(logits=out)


@f32_exact
def test_prompt_processing_and_generation_batch_sampled_logprobs():
    """Verify exact sampled_logprob on prefill's first token
    (PromptProcessingBatch.generate), subsequent decode steps
    (GenerationBatch.next), mixed rows, filter(), and _fused_greedy_step bypass."""
    lm = _TableLM(vocab=32)

    # 1. Greedy with sampled_logprobs=True bypasses _fused_greedy_step and emits 0.0.
    greedy_rs = RowSettings(
        sampler=None,
        sampled_logprobs=True,
        key=rsm.GREEDY_KEY + (("sampled_logprobs", True),),
    )
    ppb = _AR.PromptProcessingBatch(
        model=lm,
        uids=[10],
        input_ids=[[1, 2, 3]],
        max_tokens=[3],
        inputs_embeds=None,
        prompt_kwargs={},
    )
    gb = ppb.generate(
        sampler=None,
        stop_criteria=lambda _t: False,
        compute_logprobs=False,
        top_logprobs_k=0,
        rows=({10: greedy_rs}, RowSettings(), 0),
    )
    got_greedy = []
    while len(gb.uids) > 0:
        for r in gb.next():
            got_greedy.append((r.token, r.sampled_logprob, r.token_logprob))
    assert len(got_greedy) == 3
    assert all(slp == 0.0 and raw_lp is None for _t, slp, raw_lp in got_greedy)
    assert lm.fused_calls == 0

    # 2. Mixed batch: uid 20 wants sampled_logprobs (top_k=6, T=0.75, max_tokens=3);
    #    uid 21 does not (max_tokens=1, finishes on token 1 -> exercises filter()).
    lm2 = _TableLM(vocab=32)
    s20 = PositionedSampler(temperature=0.75, top_k=6)
    s21 = PositionedSampler(temperature=0.75, top_k=6)
    row_store = {
        20: RowSettings(
            sampler=s20,
            seed=55,
            sampled_logprobs=True,
            key=(0.75, 1.0, 6, 0.0, 0.0, False, 1.0, ("sampled_logprobs", True)),
        ),
        21: RowSettings(
            sampler=s21,
            seed=66,
            sampled_logprobs=False,
            key=(0.75, 1.0, 6, 0.0, 0.0, False, 1.0),
        ),
    }
    ppb2 = _AR.PromptProcessingBatch(
        model=lm2,
        uids=[20, 21],
        input_ids=[[4, 5], [7, 8]],
        max_tokens=[3, 1],
        inputs_embeds=None,
        prompt_kwargs={},
    )
    gb2 = ppb2.generate(
        sampler=s20,
        stop_criteria=lambda _t: False,
        compute_logprobs=False,
        top_logprobs_k=0,
        rows=(row_store, RowSettings(), 0),
    )
    # Exercise early token-1 emit (_kq_emit_only -> _prime_pending) on tick 1.
    gb2._kq_emit_only = True
    per_uid = {20: [], 21: []}
    while len(gb2.uids) > 0:
        for r in gb2.next():
            per_uid[r.uid].append((r.token, r.sampled_logprob))
        gb2._kq_emit_only = False

    assert len(per_uid[21]) == 1
    assert per_uid[21][0][1] is None
    assert len(per_uid[20]) == 3
    assert len(lm2.captured_logits) == 3
    for step_idx, (tok, slp) in enumerate(per_uid[20]):
        assert slp is not None and math.isfinite(slp)
        logits_row = lm2.captured_logits[step_idx][0:1]
        ref = _ref_filtered_logprobs_f64(logits_row, temperature=0.75, top_k=6)[0]
        assert abs(slp - float(ref[tok])) < 1e-5, (
            f"step {step_idx} tok {tok}: got {slp}, want {ref[tok]}"
        )


# ---------------------------------------------------------------------------
# 3. Seeding precedence & deterministic collision-free hashing
# ---------------------------------------------------------------------------


def test_seeding_precedence_and_hashing():
    profile = types.SimpleNamespace(sampling={"seed": 77})
    empty_profile = types.SimpleNamespace(sampling={})

    # n == 1: returns None (preserves stock single-choice behavior).
    req1 = _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )
    assert rs_mod.choice_seeds(req1, 1, spec=empty_profile) is None

    # Explicit request seed wins over profile; choice 0 keeps base_seed.
    req_explicit = _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], seed=1, n=4
    )
    s1 = rs_mod.choice_seeds(req_explicit, 4, spec=profile)
    assert s1[0] == 1 and len(set(s1)) == 4
    req_adj = _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], seed=2, n=4
    )
    s2 = rs_mod.choice_seeds(req_adj, 4, spec=profile)
    assert s2[0] == 2
    assert set(s1).isdisjoint(set(s2))

    # Explicit seed=0 is honored (not treated as unset).
    req_zero = _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], seed=0, n=3
    )
    s0 = rs_mod.choice_seeds(req_zero, 3, spec=profile)
    assert s0[0] == 0 and s0 == rs_mod.choice_seeds(req_zero, 3, spec=profile)

    # Omitted seed on ChatRequest (default 0 in schema, not in model_fields_set):
    # uses profile seed if set, else random per-choice seeds.
    req_unset = _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], n=4
    )
    assert req_unset.seed == 0 and "seed" not in req_unset.model_fields_set
    assert rs_mod.choice_seeds(req_unset, 4, spec=profile)[0] == 77
    rand_a = rs_mod.choice_seeds(req_unset, 4, spec=empty_profile)
    rand_b = rs_mod.choice_seeds(req_unset, 4, spec=empty_profile)
    assert len(set(rand_a)) == 4 and rand_a != rand_b

    # Explicit "seed": null is accepted by ChatRequest and treated as unset.
    req_null = _SCHEMAS.ChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], seed=None, n=3
    )
    assert "seed" in req_null.model_fields_set and req_null.seed is None
    assert rs_mod.choice_seeds(req_null, 3, spec=profile)[0] == 77
    rand_null = rs_mod.choice_seeds(req_null, 3, spec=empty_profile)
    assert len(set(rand_null)) == 3


# ---------------------------------------------------------------------------
# 4. Route-level /v1/completions & /v1/chat/completions integration tests
# ---------------------------------------------------------------------------


def _gguf_tokenizer():
    from tests.upstream.test_single_bos_fix import _tokenizer

    return _tokenizer()


class _Tok:
    def __init__(
        self,
        text,
        finish=None,
        token=0,
        logprobs=None,
        top=None,
        sampled_logprob=None,
    ):
        self.text = text
        self.finish_reason = finish
        self.token_count = 1
        self.token = token
        self.logprobs = logprobs
        self.top_logprobs = top
        self.sampled_logprob = sampled_logprob


class _TrackedIter:
    def __init__(self, toks, events, tag):
        self._it = iter(toks)
        self._events = events
        self._tag = tag
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        tok = next(self._it)
        self._events.append(("next", self._tag, tok.text))
        return tok

    def close(self):
        self.closed = True


class _StubRG:
    _cpu_preprocess = _GEN.ResponseGenerator._cpu_preprocess
    _preprocess_request = _GEN.ResponseGenerator._preprocess_request

    def __init__(
        self,
        *,
        tok_factory=None,
        model_type="llama",
        draft_model=None,
        draft_kind=None,
        apc_manager=None,
        apc_mode=None,
    ):
        self.calls = []
        self.events = []
        self.tok_factory = tok_factory
        self.processor = _make_text_processor(TokenizerWrapper(_gguf_tokenizer()))
        self.tokenizer = self.processor.tokenizer
        self.model = types.SimpleNamespace(
            config=types.SimpleNamespace(
                model_type=model_type,
                image_token_index=None,
                image_token_id=200,
            )
        )
        self._tokenizer_lock = threading.Lock()
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.apc_manager = apc_manager
        self.apc_mode = apc_mode

    def validate_context_budget(self, *a, **k):
        return None

    def generate(self, prompt, images=None, audio=None, args=None, videos=None):
        idx = len(self.calls)
        self.calls.append((prompt, args))
        self.events.append(("generate", idx, getattr(args, "seed", None)))
        pt = len(prompt) if isinstance(prompt, list) else 5
        ctx = types.SimpleNamespace(
            prompt_tokens=pt,
            uid=idx + 1,
            prompt_ids=list(prompt) if isinstance(prompt, list) else [1, 2, 3, 4, 5],
        )
        if self.tok_factory is not None:
            toks = self.tok_factory(idx, prompt, args)
        else:
            seed = getattr(args, "seed", None)
            toks = [
                _Tok(
                    f"s{seed}-a",
                    token=40 + idx,
                    logprobs=-0.4,
                    top=[(40 + idx, -0.4)],
                    sampled_logprob=-0.25,
                ),
                _Tok(
                    f"s{seed}-b",
                    finish="stop",
                    token=1,
                    logprobs=-0.1,
                    top=[(1, -0.1)],
                    sampled_logprob=-0.05,
                ),
            ]
        return ctx, _TrackedIter(toks, self.events, idx)


@pytest.fixture
def serve_env(monkeypatch):
    from fastapi.testclient import TestClient
    from gmlx.serve.patches import _common as sp_common

    diffusion_mod = importlib.import_module("gmlx._vendor.mlx_vlm.generate.diffusion")
    pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
    anthropic_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.anthropic")
    saved_routes = sp_common._snapshot_routes(_APP.app)
    deps = getattr(_APP, "_protocol_deps", None)
    monkeypatch.setattr(_APP, "_build_gen_args", _APP._build_gen_args)
    monkeypatch.setattr(pkg, "_build_gen_args", pkg._build_gen_args)
    monkeypatch.setattr(_OPENAI, "_build_gen_args", _OPENAI._build_gen_args)
    monkeypatch.setattr(anthropic_mod, "_build_gen_args", anthropic_mod._build_gen_args)
    if deps is not None:
        monkeypatch.setattr(deps, "build_gen_args", deps.build_gen_args)
    saved_spec = _serving.get_active_spec()
    monkeypatch.setenv("GMLX_QUEUE_DEPTH_CAP", "0")
    monkeypatch.delenv("MLX_VLM_THINKING_BUDGET", raising=False)
    monkeypatch.delenv("TOP_LOGPROBS_K", raising=False)

    def setup(rg=None, *, spec=None, is_diffusion=False):
        rg = rg or _StubRG()
        monkeypatch.setattr(
            diffusion_mod,
            "is_diffusion_model",
            (lambda model, kwargs=None: True) if is_diffusion else (lambda model, kwargs=None: False),
        )
        gcm = lambda mid, *a, **k: (
            rg.model,
            rg.processor,
            rg.model.config,
        )
        monkeypatch.setattr(_APP, "get_cached_model", gcm)
        monkeypatch.setattr(pkg, "get_cached_model", gcm)
        monkeypatch.setattr(_OPENAI, "get_cached_model", gcm)
        monkeypatch.setattr(_OPENAI, "apply_chat_template", lambda *a, **k: "PROMPT")
        monkeypatch.setattr(_RUNTIME, "response_generator", rg, raising=False)
        _serving.set_active_spec(spec)
        sp.install_completions_route()
        sp.install_gen_args_profile_injection()
        sp.install_thinking_budget_fields()
        sp.install_xtc_sampling()
        return TestClient(_APP.app), rg

    yield setup

    sp_common._restore_routes(_APP.app, saved_routes)
    _serving.set_active_spec(saved_spec)


def test_completions_multi_n_usage_seeding_token_ids_and_sampled_logprobs(serve_env):
    client, rg = serve_env()
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": [[5, 6], [7, 8, 9]],
            "n": 3,
            "seed": 100,
            "return_token_ids": True,
            "return_sampled_logprobs": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["choices"]) == 6
    assert [c["index"] for c in body["choices"]] == list(range(6))
    # Unique prompts counted ONCE (2 + 3 = 5), completions summed (6 * 2 = 12).
    assert body["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 12,
        "total_tokens": 17,
    }
    # Choice 0 of each prompt keeps seed=100; choices 1 and 2 get deterministic hashes.
    want_seeds = [
        100,
        rs_mod.derive_choice_seed(100, 1),
        rs_mod.derive_choice_seed(100, 2),
    ]
    # Queue order: choice 0 of all prompts, then choices 1..n-1.
    for p_idx in range(2):
        for c_idx in range(3):
            ch = body["choices"][p_idx * 3 + c_idx]
            assert ch["text"].startswith(f"s{want_seeds[c_idx]}-")
            assert len(ch["token_ids"]) == 2
            assert ch["token_ids"][-1] == 1  # stop token included
            assert ch["sampled_logprobs"] == [-0.25, -0.05]
            assert ch["logprobs"] is None  # untouched

    # Without return_token_ids / return_sampled_logprobs, fields are omitted.
    r2 = client.post("/v1/completions", json={"model": "m", "prompt": [5, 6]})
    assert r2.status_code == 200, r2.text
    ch0 = r2.json()["choices"][0]
    assert "token_ids" not in ch0
    assert "sampled_logprobs" not in ch0


def test_completions_echo_logprobs_n_deep_copies_scored_entries(serve_env, monkeypatch):
    """echo + logprobs + n > 1 scores each prompt once and isolates each
    choice's generated logprobs from its siblings."""
    from gmlx.gen import score_reader
    from gmlx.serve import engine_jobs

    score_calls = []

    def fake_run_on_engine(_rg, _job, **_kw):
        score_calls.append(1)
        return [[(-0.3, None, None)]]

    monkeypatch.setattr(score_reader, "reader_for", lambda _rg: None)
    monkeypatch.setattr(engine_jobs, "run_on_engine", fake_run_on_engine)

    def make_toks(idx, _prompt, _args):
        return [
            _Tok(f"C{idx}", finish="stop", token=50 + idx, logprobs=-0.1 * (idx + 1)),
        ]

    client, _rg = serve_env(_StubRG(tok_factory=make_toks))
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": [5, 6],
            "echo": True,
            "logprobs": 0,
            "n": 3,
            "max_tokens": 2,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(score_calls) == 1
    assert len(body["choices"]) == 3
    assert body["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }
    for i, ch in enumerate(body["choices"]):
        # Prompt tokens (2) + this choice's 1 generated token = 3 entries, never leaked.
        assert ch["logprobs"]["token_logprobs"] == [
            None,
            pytest.approx(-0.3),
            pytest.approx(-0.1 * (i + 1)),
        ]


def test_completions_apc_staging_pulls_choice_zero_first(serve_env):
    rg_apc = _StubRG(apc_manager=object(), apc_mode="blocks")
    client, _ = serve_env(rg_apc)
    r = client.post("/v1/completions", json={"model": "m", "prompt": [5, 6], "n": 3})
    assert r.status_code == 200, r.text
    # With APC enabled: generate(0) -> next(0) -> generate(1) -> generate(2).
    assert rg_apc.events[0][0:2] == ("generate", 0)
    assert rg_apc.events[1][0:2] == ("next", 0)
    assert rg_apc.events[2][0:2] == ("generate", 1)
    assert rg_apc.events[3][0:2] == ("generate", 2)

    # Without APC: all 3 choices queue before any next().
    rg_no_apc = _StubRG(apc_manager=None, apc_mode=None)
    client2, _ = serve_env(rg_no_apc)
    r2 = client2.post("/v1/completions", json={"model": "m", "prompt": [5, 6], "n": 3})
    assert r2.status_code == 200, r2.text
    assert [e[0:2] for e in rg_no_apc.events[:3]] == [
        ("generate", 0),
        ("generate", 1),
        ("generate", 2),
    ]


def test_completions_prompt_x_n_cap(serve_env, monkeypatch):
    monkeypatch.setenv("GMLX_QUEUE_DEPTH_CAP", "4")
    client, rg = serve_env()
    r = client.post(
        "/v1/completions", json={"model": "m", "prompt": [[1], [2]], "n": 3}
    )
    assert r.status_code == 400
    assert "6 completions" in r.json()["detail"] and not rg.calls


def test_chat_multi_n_unseeded_distinct_seeded_and_apc_staged(serve_env):
    # 1. Unseeded n=4 on /v1/chat/completions must NOT reuse ChatRequest.seed=0.
    client, rg = serve_env()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 4,
            "return_sampled_logprobs": True,
            "return_token_ids": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["choices"]) == 4
    assert [c["index"] for c in body["choices"]] == [0, 1, 2, 3]
    seeds = [call[1].seed for call in rg.calls]
    assert len(set(seeds)) == 4
    # Distinct outputs reflecting distinct seeds.
    contents = [c["message"]["content"] for c in body["choices"]]
    assert len(set(contents)) == 4
    # Prompt tokens counted ONCE, completion tokens summed across all 4 choices.
    assert body["usage"]["prompt_tokens"] == 5
    assert body["usage"]["completion_tokens"] == 8
    assert body["usage"]["total_tokens"] == 13
    for ch in body["choices"]:
        assert ch["sampled_logprobs"] == [-0.25, -0.05]
        assert ch["logprobs"] is None
        assert len(ch["token_ids"]) == 2

    # 2. Explicit "seed": null falls back to profile seed; explicit seed wins.
    profile = types.SimpleNamespace(sampling={"seed": 321})
    client2, rg2 = serve_env(spec=profile)
    r_null = client2.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 3,
            "seed": None,
        },
    )
    assert r_null.status_code == 200, r_null.text
    assert [c[1].seed for c in rg2.calls] == [
        321,
        rs_mod.derive_choice_seed(321, 1),
        rs_mod.derive_choice_seed(321, 2),
    ]

    # 3. Chat APC staging: choice 0 prefills ahead of choices 1..n-1.
    rg_apc = _StubRG(apc_manager=object(), apc_mode="blocks")
    client3, _ = serve_env(rg_apc)
    r_apc = client3.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 3,
        },
    )
    assert r_apc.status_code == 200, r_apc.text
    assert rg_apc.events[0][0:2] == ("generate", 0)
    assert rg_apc.events[1][0:2] == ("next", 0)
    assert rg_apc.events[2][0:2] == ("generate", 1)


def test_chat_n_validation_and_stream_refusal(serve_env, monkeypatch):
    client, rg = serve_env()
    for bad in (0, -2, True, 1.5, "3"):
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "n": bad,
            },
        )
        assert r.status_code == 400, f"n={bad!r}: {r.status_code} {r.text}"
    r_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "stream": True,
        },
    )
    assert r_stream.status_code == 400
    assert not rg.calls

    # Diffusion model refuses n > 1 on both endpoints.
    client_diff, _ = serve_env(is_diffusion=True)
    for path, body in (
        (
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "n": 2},
        ),
        ("/v1/completions", {"model": "m", "prompt": "hi", "n": 2}),
    ):
        r = client_diff.post(path, json=body)
        assert r.status_code == 400 and "diffusion" in r.text

    # Speech output refuses n > 1 on chat.
    monkeypatch.setattr(_OPENAI._speech_chat, "plan", lambda *a, **k: object())
    client_sp, _ = serve_env()
    r_sp = client_sp.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
        },
    )
    assert r_sp.status_code == 400 and "speech" in r_sp.text


def test_sampled_logprobs_refusals_on_both_endpoints(serve_env, monkeypatch):
    """Refuse return_sampled_logprobs (400) for diffusion, any drafter
    (including mtp), top_n_sigma, p_less, typical_p, XTC (request or profile),
    and thinking_budget (request, profile, or server env)."""
    endpoints = (
        (
            "/v1/chat/completions",
            lambda **extra: {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "return_sampled_logprobs": True,
                **extra,
            },
        ),
        (
            "/v1/completions",
            lambda **extra: {
                "model": "m",
                "prompt": "hi",
                "return_sampled_logprobs": True,
                **extra,
            },
        ),
    )

    # 1. Diffusion model
    client, _ = serve_env(is_diffusion=True)
    for path, mk in endpoints:
        r = client.post(path, json=mk())
        assert r.status_code == 400 and "diffusion" in r.text

    # 2. Speculative drafter (including mtp!)
    client, _ = serve_env(_StubRG(draft_model=object(), draft_kind="mtp"))
    for path, mk in endpoints:
        r = client.post(path, json=mk())
        assert r.status_code == 400 and "drafter" in r.text

    # 3. Non-PositionedSampler / distribution-mutating samplers & thinking_budget
    client, _ = serve_env()
    bad_params = [
        ({"top_n_sigma": 1.0}, "top_n_sigma"),
        ({"p_less": True}, "p_less"),
        ({"typical_p": 0.9}, "typical_p"),
        ({"xtc_probability": 0.5, "xtc_threshold": 0.1}, "XTC"),
        ({"thinking_budget": 16}, "thinking_budget"),
        ({"reasoning_budget_tokens": 16}, "thinking_budget"),
    ]
    for extra, frag in bad_params:
        for path, mk in endpoints:
            r = client.post(path, json=mk(**extra))
            assert r.status_code == 400, f"{path} {extra}: {r.status_code} {r.text}"
            assert frag in r.text

    # 4. Profile-injected XTC and thinking_budget (not in request!)
    for prof_sampling, frag in (
        ({"xtc_probability": 0.25, "xtc_threshold": 0.1}, "XTC"),
        ({"thinking_budget": 64}, "thinking_budget"),
    ):
        client, _ = serve_env(spec=types.SimpleNamespace(sampling=prof_sampling))
        for path, mk in endpoints:
            r = client.post(path, json=mk())
            assert r.status_code == 400, f"{path} {prof_sampling}: {r.text}"
            assert frag in r.text

    # 5. Server CLI/env --thinking-budget (MLX_VLM_THINKING_BUDGET)
    monkeypatch.setenv("MLX_VLM_THINKING_BUDGET", "32")
    client, _ = serve_env()
    for path, mk in endpoints:
        r = client.post(path, json=mk())
        assert r.status_code == 400 and "thinking_budget" in r.text


def test_chat_streaming_sampled_logprobs_n_one(serve_env):
    client, _ = serve_env()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "return_sampled_logprobs": True,
        },
    )
    assert r.status_code == 200, r.text
    chunks = [
        json.loads(line[len("data: ") :])
        for line in r.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    slps = [
        v
        for c in chunks
        for ch in c.get("choices", [])
        for v in (ch.get("sampled_logprobs") or [])
    ]
    assert slps == [-0.25, -0.05]


def test_stateful_logits_processors_are_cloned_per_choice(serve_env, monkeypatch):
    """P0 regression: n > 1 choices (and multi-prompt completions) must each
    receive an independent cloned stateful logits_processor (e.g. grammar)."""

    class _StatefulProc:
        def __init__(self, tag=0):
            self.tag = tag
            self.clones = 0

        def clone(self):
            self.clones += 1
            return _StatefulProc(self.tag * 10 + self.clones)

        def __call__(self, tokens, logits):
            return logits

    proc_chat = _StatefulProc(1)
    monkeypatch.setattr(
        _APP,
        "_build_structured_logits_processors",
        lambda req, processor: [proc_chat],
    )
    client, rg = serve_env()
    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 3,
        },
    )
    assert r_chat.status_code == 200, r_chat.text
    chat_procs = [call[1].logits_processors[0] for call in rg.calls]
    assert len({id(p) for p in chat_procs}) == 3
    assert all(p is not proc_chat for p in chat_procs)

    proc_cmpl = _StatefulProc(2)
    monkeypatch.setattr(
        _APP,
        "_build_structured_logits_processors",
        lambda req, processor: [proc_cmpl],
    )
    client2, rg2 = serve_env()
    r_cmpl = client2.post(
        "/v1/completions",
        json={"model": "m", "prompt": [[5, 6], [7, 8]], "n": 2},
    )
    assert r_cmpl.status_code == 200, r_cmpl.text
    cmpl_procs = [call[1].logits_processors[0] for call in rg2.calls]
    assert len({id(p) for p in cmpl_procs}) == 4
    assert all(p is not proc_cmpl for p in cmpl_procs)


def test_speech_output_refuses_sampled_logprobs_at_n_one(serve_env, monkeypatch):
    monkeypatch.setattr(
        _OPENAI._speech_chat,
        "plan",
        lambda *a, **k: types.SimpleNamespace(messages=lambda m: m),
    )
    client, rg = serve_env()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 1,
            "return_sampled_logprobs": True,
        },
    )
    assert r.status_code == 400 and "speech" in r.text
    assert not rg.calls


def test_completions_scoring_echo_n_preserves_profile_seed(serve_env, monkeypatch):
    """P1 regression: echo + logprobs + n > 1 preserves profile / --seed
    across the asyncio.to_thread boundary between _prepare and _generate."""
    from gmlx.gen import score_reader
    from gmlx.serve import engine_jobs

    monkeypatch.setattr(score_reader, "reader_for", lambda _rg: None)
    monkeypatch.setattr(
        engine_jobs,
        "run_on_engine",
        lambda _rg, _job, **_kw: [[(-0.3, None, None)]],
    )
    profile = types.SimpleNamespace(sampling={"seed": 999})
    client, rg = serve_env(spec=profile)
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": [5, 6],
            "echo": True,
            "logprobs": 0,
            "n": 3,
            "max_tokens": 2,
        },
    )
    assert r.status_code == 200, r.text
    assert [c[1].seed for c in rg.calls] == [
        999,
        rs_mod.derive_choice_seed(999, 1),
        rs_mod.derive_choice_seed(999, 2),
    ]


@f32_exact
@pytest.mark.parametrize("slp_first", [False, True])
def test_generation_batch_extend_mixed_sampled_logprobs(slp_first):
    """GenerationBatch.extend() aligns _next_sampled_lps cleanly when mixing
    a batch without sampled_logprobs and one carrying first_slps, in both orders."""
    lm = _TableLM(vocab=32)
    s_on = PositionedSampler(temperature=0.8, top_k=5)
    s_off = PositionedSampler(temperature=0.8, top_k=5)
    rs_on = RowSettings(
        sampler=s_on,
        seed=13,
        sampled_logprobs=True,
        key=(0.8, 1.0, 5, 0.0, 0.0, False, 1.0, ("sampled_logprobs", True)),
    )
    rs_off = RowSettings(
        sampler=s_off,
        seed=29,
        sampled_logprobs=False,
        key=(0.8, 1.0, 5, 0.0, 0.0, False, 1.0),
    )
    row_store = {101: rs_on, 102: rs_off}

    def _prefill(uid, prompt_ids):
        ppb = _AR.PromptProcessingBatch(
            model=lm,
            uids=[uid],
            input_ids=[prompt_ids],
            max_tokens=[2],
            inputs_embeds=None,
            prompt_kwargs={},
        )
        return ppb.generate(
            sampler=s_on,
            stop_criteria=lambda _t: False,
            compute_logprobs=False,
            top_logprobs_k=0,
            rows=(row_store, RowSettings(), 0),
        )

    if slp_first:
        gb_a = _prefill(101, [1, 2])
        gb_b = _prefill(102, [3, 4])
        assert gb_a._next_sampled_lps is not None and gb_b._next_sampled_lps is None
        first_logits_on = lm.captured_logits[0][0:1]
    else:
        gb_a = _prefill(102, [3, 4])
        gb_b = _prefill(101, [1, 2])
        assert gb_a._next_sampled_lps is None and gb_b._next_sampled_lps is not None
        first_logits_on = lm.captured_logits[1][0:1]

    gb_a.extend(gb_b)
    per_uid = {101: [], 102: []}
    while len(gb_a.uids) > 0:
        for r in gb_a.next():
            per_uid[r.uid].append((r.token, r.sampled_logprob))

    assert len(per_uid[102]) == 2
    assert all(slp is None for _t, slp in per_uid[102])
    assert len(per_uid[101]) == 2
    # Token 1 sampled_logprob survived extend() intact and matches float64 reference.
    tok0, slp0 = per_uid[101][0]
    ref0 = _ref_filtered_logprobs_f64(first_logits_on, temperature=0.8, top_k=5)[0]
    assert slp0 is not None and abs(slp0 - float(ref0[tok0])) < 1e-5
    # Token 2 decode step also produced a finite exact sampled_logprob.
    tok1, slp1 = per_uid[101][1]
    on_idx = 0 if slp_first else 1
    decode_logits_on = lm.captured_logits[2][on_idx : on_idx + 1]
    ref1 = _ref_filtered_logprobs_f64(decode_logits_on, temperature=0.8, top_k=5)[0]
    assert slp1 is not None and abs(slp1 - float(ref1[tok1])) < 1e-5


def test_completions_streaming_sampled_logprobs_token_ids_and_stop(serve_env):
    def make_toks(_idx, _prompt, _args):
        return [
            _Tok("Hello", token=10, sampled_logprob=-0.2),
            _Tok(" world STOP tail", finish="stop", token=11, sampled_logprob=-0.6),
        ]

    client, _ = serve_env(_StubRG(tok_factory=make_toks))
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": "hi",
            "stream": True,
            "n": 1,
            "stop": "STOP",
            "return_token_ids": True,
            "return_sampled_logprobs": True,
        },
    )
    assert r.status_code == 200, r.text
    chunks = [
        json.loads(line[len("data: ") :])
        for line in r.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text = "".join(
        ch.get("text", "") for c in chunks for ch in c.get("choices", [])
    )
    ids = [
        tid
        for c in chunks
        for ch in c.get("choices", [])
        for tid in (ch.get("token_ids") or [])
    ]
    slps = [
        lp
        for c in chunks
        for ch in c.get("choices", [])
        for lp in (ch.get("sampled_logprobs") or [])
    ]
    assert text == "Hello world "
    assert ids == [10, 11]
    assert slps == [-0.2, -0.6]


def test_n_one_explicit_null_seed_falls_back_to_profile_seed(serve_env):
    profile = types.SimpleNamespace(sampling={"seed": 456})
    client, rg = serve_env(spec=profile)
    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 1,
            "seed": None,
        },
    )
    assert r_chat.status_code == 200, r_chat.text
    assert rg.calls[0][1].seed == 456

    r_cmpl = client.post(
        "/v1/completions",
        json={"model": "m", "prompt": "hi", "n": 1, "seed": None},
    )
    assert r_cmpl.status_code == 200, r_cmpl.text
    assert rg.calls[1][1].seed == 456


def test_chat_stream_stop_preserves_token_ids_logprobs_and_sampled_logprobs(
    serve_env,
):
    """Regression: _stop_filter_sse must carry held-back token_ids,
    sampled_logprobs, logprobs.content, and prompt_token_ids across suppressed
    SSE events for both non-matching partial prefixes and matching stops."""
    from gmlx.serve.patches.chat_behavior import install_openai_stop_sequences

    def _collect_sse(raw_text: str):
        chunks = [
            json.loads(line[len("data: ") :])
            for line in raw_text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        text = "".join(
            (ch.get("delta") or {}).get("content") or ""
            for c in chunks
            for ch in c.get("choices", [])
        )
        tids = [
            t
            for c in chunks
            for ch in c.get("choices", [])
            for t in (ch.get("token_ids") or [])
        ]
        slps = [
            v
            for c in chunks
            for ch in c.get("choices", [])
            for v in (ch.get("sampled_logprobs") or [])
        ]
        lps = [
            entry
            for c in chunks
            for ch in c.get("choices", [])
            for entry in ((ch.get("logprobs") or {}).get("content") or [])
        ]
        pids = [
            c["prompt_token_ids"]
            for c in chunks
            if c.get("prompt_token_ids") is not None
        ]
        return text, tids, slps, lps, pids

    # Case 1: Non-matching partial prefix on token 0 ("E", "N" held back before "X"),
    # PLUS partial prefix at end ("E", "N" held back through empty-text EOS token).
    toks_nonmatch = [
        _Tok("E", token=10, logprobs=-0.1, sampled_logprob=-0.11),
        _Tok("N", token=11, logprobs=-0.2, sampled_logprob=-0.22),
        _Tok("X", token=12, logprobs=-0.3, sampled_logprob=-0.33),
        _Tok("E", token=13, logprobs=-0.4, sampled_logprob=-0.44),
        _Tok("N", token=14, logprobs=-0.5, sampled_logprob=-0.55),
        _Tok("", finish="stop", token=1, logprobs=-0.6, sampled_logprob=-0.66),
    ]
    client, _ = serve_env(_StubRG(tok_factory=lambda *a: toks_nonmatch))
    install_openai_stop_sequences()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stop": "END",
            "logprobs": True,
            "return_token_ids": True,
            "return_sampled_logprobs": True,
        },
    )
    assert r.status_code == 200, r.text
    text, tids, slps, lps, pids = _collect_sse(r.text)
    assert text == "ENXEN"
    assert tids == [10, 11, 12, 13, 14, 1]
    assert slps == [-0.11, -0.22, -0.33, -0.44, -0.55, -0.66]
    assert [e["logprob"] for e in lps] == [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]
    assert pids == [[1, 2, 3, 4, 5]]

    # Case 2: Non-matching partial prefix held back through max_tokens finish
    # (no empty EOS token before _final_chat_chunk).
    toks_maxlen = [
        _Tok("ok", token=20, logprobs=-0.1, sampled_logprob=-0.15),
        _Tok("E", token=21, logprobs=-0.2, sampled_logprob=-0.25),
        _Tok("N", finish="length", token=22, logprobs=-0.3, sampled_logprob=-0.35),
    ]
    client2, _ = serve_env(_StubRG(tok_factory=lambda *a: toks_maxlen))
    install_openai_stop_sequences()
    r2 = client2.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stop": "END",
            "logprobs": True,
            "return_token_ids": True,
            "return_sampled_logprobs": True,
        },
    )
    assert r2.status_code == 200, r2.text
    text2, tids2, slps2, lps2, pids2 = _collect_sse(r2.text)
    assert text2 == "okEN"
    assert tids2 == [20, 21, 22]
    assert slps2 == [-0.15, -0.25, -0.35]
    assert [e["logprob"] for e in lps2] == [-0.1, -0.2, -0.3]
    assert pids2 == [[1, 2, 3, 4, 5]]

    # Case 3: Matching stop across held-back chunks ("E" held, then "ND" hits with
    # empty pre-stop text, followed by trailing tokens that must not emit).
    toks_hit = [
        _Tok("hi", token=30, logprobs=-0.1, sampled_logprob=-0.12),
        _Tok("E", token=31, logprobs=-0.2, sampled_logprob=-0.22),
        _Tok("ND", token=32, logprobs=-0.3, sampled_logprob=-0.32),
        _Tok("ignored", finish="stop", token=33, logprobs=-0.4, sampled_logprob=-0.42),
    ]
    client3, _ = serve_env(_StubRG(tok_factory=lambda *a: toks_hit))
    install_openai_stop_sequences()
    r3 = client3.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stop": "END",
            "logprobs": True,
            "return_token_ids": True,
            "return_sampled_logprobs": True,
        },
    )
    assert r3.status_code == 200, r3.text
    text3, tids3, slps3, lps3, pids3 = _collect_sse(r3.text)
    assert text3 == "hi"
    assert tids3 == [30, 31, 32]
    assert slps3 == [-0.12, -0.22, -0.32]
    assert [e["logprob"] for e in lps3] == [-0.1, -0.2, -0.3]
    assert pids3 == [[1, 2, 3, 4, 5]]
