"""Tests for gmlx.gen.rollout (in-process BatchGenerator rollouts)."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from f32_exact import f32_exact

from gmlx._vendor.mlx_lm.models import llama
from gmlx._vendor.mlx_vlm.generate import ar
from gmlx.gen import rollout
from gmlx.tune import lora as lora_mod
from gmlx.tune.head import chunked_token_logprobs, gather_positions, head_spec_from_model, trunk_hidden
from gmlx.tune.session import TrainingSession


class _FakeBackend:
    def __init__(self, eos_id=2):
        self.eos_token_id = eos_id
        self.eos_token_ids = [eos_id]
        self.all_special_ids = [0, 1, eos_id]

    def encode(self, text, add_special_tokens=True):
        ids = [3 + (ord(c) % 20) for c in text]
        if add_special_tokens:
            return [1, *ids]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if skip_special_tokens and i in self.all_special_ids:
                continue
            out.append(chr(ord("a") + (int(i) % 26)))
        return "".join(out)


class _FakeTokenizer:
    def __init__(self, eos_id=2, open_think=False):
        self._tokenizer = _FakeBackend(eos_id=eos_id)
        self.eos_token_id = eos_id
        self.eos_token_ids = {eos_id}
        self.chat_template = ""
        self._open_think = open_think

    def encode(self, text, add_special_tokens=True):
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids, skip_special_tokens=False):
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        body = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        if self._open_think:
            return f"<bos>{body}<think>"
        return f"<bos>{body}"


def _tiny_llama(vocab=32, hidden=32, layers=2):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden,
        num_hidden_layers=layers,
        intermediate_size=hidden * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
    )
    mx.random.seed(0)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m, args


def test_rollout_import_isolation_in_child_process():
    script = """
import os, sys
os.environ["KQUANT_FORCE_CPU"] = "1"
import gmlx
import mlx.core as mx
mx.set_default_device(mx.cpu)
from gmlx._vendor.mlx_lm.models import llama
from gmlx.gen.rollout import rollout_batch

class _B:
    eos_token_id = 2
    eos_token_ids = [2]
    all_special_ids = [0, 1, 2]
    def encode(self, text, add_special_tokens=True):
        ids = [3 + (ord(c) % 10) for c in text]
        return [1, *ids] if add_special_tokens else ids
    def decode(self, ids, skip_special_tokens=False):
        return "x" * len(ids)

class _T:
    _tokenizer = _B()
    eos_token_id = 2
    eos_token_ids = {2}
    chat_template = ""
    def encode(self, text, add_special_tokens=True):
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
    def decode(self, ids, skip_special_tokens=False):
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        return "hi"

args = llama.ModelArgs(
    model_type="llama", hidden_size=16, num_hidden_layers=1,
    intermediate_size=32, num_attention_heads=2, num_key_value_heads=2,
    rms_norm_eps=1e-5, vocab_size=24,
)
m = llama.Model(args)
mx.eval(m.parameters())
trajs, _ = rollout_batch(
    m, _T(), args, [{"prompt": "hi"}],
    group_size=2, max_completion_tokens=4, rollout_batch_size=2, seed=3,
)
assert len(trajs) == 2
forbidden = [
    "fastapi",
    "gmlx.serve.patches",
    "gmlx.serve.bridge_vlm",
    "gmlx.serve.server",
    "gmlx._vendor.mlx_vlm.server",
]
present = [k for k in forbidden if k in sys.modules]
assert not present, f"forbidden modules loaded: {present}"
"""
    env = dict(os.environ)
    env["KQUANT_FORCE_CPU"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.0},
        {"temperature": -1.0},
        {"top_p": 0.9},
        {"top_k": 40},
        {"min_p": 0.05},
        {"top_n_sigma": 1.0},
        {"p_less": True},
        {"typical_p": 0.9},
        {"logits_processors": [lambda _t, lp: lp]},
        {"thinking_budget": 16},
    ],
)
def test_disallowed_sampler_knobs_refused(kwargs):
    with pytest.raises(ValueError):
        rollout.validate_rollout_sampling(greedy=False, **kwargs)


def test_no_chat_template_conflicts_refused():
    tok = _FakeTokenizer()
    with pytest.raises(ValueError):
        rollout.render_prompt({"messages": [{"role": "user", "content": "hi"}]}, tok, apply_chat_template=False)
    with pytest.raises(ValueError):
        rollout.render_prompt({"prompt": "hi"}, tok, system_prompt="sys", apply_chat_template=False)
    with pytest.raises(ValueError):
        rollout.render_prompt({"prompt": "hi"}, tok, thinking="off", apply_chat_template=False)
    with pytest.raises(ValueError):
        rollout.render_prompt({"prompt": "hi"}, tok, reasoning_effort="low", apply_chat_template=False)


def test_render_prompt_maps_reasoning_effort_for_muse_glimmer_template():
    class _MuseTok(_FakeTokenizer):
        def __init__(self):
            super().__init__()
            self.chat_template = (
                "{%- set _effort = reasoning_strength | default('xhigh') -%}"
                "{%- set _map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
                "Reasoning strength: {{ _map[_effort] }}. "
                "{%- for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"
            )
            self.seen_kwargs = []

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            self.seen_kwargs.append(dict(kw))
            effort = kw.get("reasoning_strength", "xhigh")
            strength = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}[effort]
            body = "|".join(f"{m['role']}:{m['content']}" for m in messages)
            return f"Reasoning strength: {strength}. {body}"

    tok = _MuseTok()
    r_def, _ = rollout.render_prompt({"prompt": "hi"}, tok)
    r_low, _ = rollout.render_prompt({"prompt": "hi"}, tok, reasoning_effort="low")
    r_med, _ = rollout.render_prompt({"prompt": "hi"}, tok, reasoning_effort="medium")
    assert "Reasoning strength: 512." in r_def
    assert "Reasoning strength: 8." in r_low
    assert "Reasoning strength: 32." in r_med
    assert tok.seen_kwargs == [{}, {"reasoning_strength": "low"}, {"reasoning_strength": "medium"}]

    # Templates reading reasoning_effort directly receive reasoning_effort.
    tok2 = _FakeTokenizer()
    tok2.chat_template = "{{ reasoning_effort | default('xhigh') }}"
    seen = []
    tok2.apply_chat_template = lambda msgs, **kw: (seen.append(dict(kw)) or f"effort={kw.get('reasoning_effort', 'xhigh')}")
    r2, _ = rollout.render_prompt({"prompt": "hi"}, tok2, reasoning_effort="low")
    assert r2 == "effort=low" and seen == [{"tokenize": False, "add_generation_prompt": True, "reasoning_effort": "low"}]


def test_seeded_reasoning_filter_handles_preopened_think():
    tok = _FakeTokenizer(open_think=True)
    thinking, answer = rollout._parse_reasoning("<bos>hi<think>", "step1</think>final", tok)
    assert thinking == "step1"
    assert answer == "final"


def test_prefill_batch_size_is_one(monkeypatch):
    model, args = _tiny_llama()
    tok = _FakeTokenizer()
    seen_rows = []
    orig_init = ar.PromptProcessingBatch.__init__

    def spy_init(self, *a, **kw):
        uids = a[1] if len(a) > 1 else kw.get("uids")
        seen_rows.append(len(uids))
        return orig_init(self, *a, **kw)

    monkeypatch.setattr(ar.PromptProcessingBatch, "__init__", spy_init)
    trajs, _ = rollout.rollout_batch(
        model,
        tok,
        args,
        [{"prompt": f"p{i}"} for i in range(8)],
        group_size=1,
        max_completion_tokens=2,
        rollout_batch_size=8,
        seed=0,
    )
    assert len(trajs) == 8
    assert seen_rows and all(n == 1 for n in seen_rows), seen_rows


def test_group_diversity_and_determinism_and_length_reason():
    model, args = _tiny_llama()
    tok = _FakeTokenizer(eos_id=99)  # never hit EOS -> finish_reason="length"
    t1, _ = rollout.rollout_batch(
        model, tok, args, [{"prompt": "hello"}],
        group_size=6, max_completion_tokens=8, rollout_batch_size=6, seed=42, step=1,
    )
    t2, _ = rollout.rollout_batch(
        model, tok, args, [{"prompt": "hello"}],
        group_size=6, max_completion_tokens=8, rollout_batch_size=6, seed=42, step=1,
    )
    assert all(t.finish_reason == "length" for t in t1)
    assert len({tuple(t.completion_ids) for t in t1}) > 1
    assert [t.completion_ids for t in t1] == [t.completion_ids for t in t2]


def test_stop_token_kept_in_completion_ids_and_excluded_from_text(monkeypatch):
    model, args = _tiny_llama()
    tok = _FakeTokenizer(eos_id=2)

    class _StopGen:
        def __init__(self, *a, **kw):
            self._step = 0
            self._generation_batch = []
            self._prompt_batch = None
            self._unprocessed_sequences = []

        def insert(self, prompts, **_kw):
            return list(range(len(prompts)))

        def next(self):
            self._step += 1
            if self._step == 1:
                return [], [ar.GenerationBatch.Response(uid=0, token=5, token_logprob=-0.5, finish_reason=None)]
            if self._step == 2:
                return [], [ar.GenerationBatch.Response(uid=0, token=2, token_logprob=-0.2, finish_reason="stop")]
            return [], []

        def close(self):
            pass

    monkeypatch.setattr(rollout, "BatchGenerator", _StopGen)
    trajs, _ = rollout.rollout_batch(
        model, tok, args, [{"prompt": "hi"}],
        group_size=1, max_completion_tokens=8, rollout_batch_size=1, seed=0,
    )
    assert len(trajs) == 1
    tr = trajs[0]
    assert tr.completion_ids == [5, 2]
    assert tr.loss_mask == [1, 1]
    assert tr.rollout_logprobs == [-0.5, -0.2]
    assert tr.finish_reason == "stop"
    assert tr.text == tok.decode([5])


@f32_exact
def test_rollout_vs_train_forward_logprob_gap():
    model, args = _tiny_llama()
    tok = _FakeTokenizer(eos_id=99)
    with TrainingSession(model, grad_checkpoint=False) as sess:
        with sess.rollout():
            trajs, _ = rollout.rollout_batch(
                model, tok, args, [{"prompt": "test"}],
                group_size=2, max_completion_tokens=6, rollout_batch_size=2, seed=1,
            )
        head = head_spec_from_model(model)
        with sess.train_step():
            for tr in trajs:
                ids = mx.array([tr.prompt_ids + tr.completion_ids], dtype=mx.int32)
                p_len = len(tr.prompt_ids)
                pos = mx.array([p_len - 1 + k for k in range(len(tr.completion_ids))], dtype=mx.int32)
                nxt = mx.array(tr.completion_ids, dtype=mx.int32)
                h = trunk_hidden(model, ids)
                hg = gather_positions(h, pos)
                lp, _ = chunked_token_logprobs(hg, head, nxt)
                diff = np.abs(np.array(lp) - np.array(tr.rollout_logprobs, dtype=np.float32))
                assert float(diff.max()) < 5e-2
                assert float(diff.mean()) < 5e-3


def test_weight_update_propagates_to_rollout():
    model, args = _tiny_llama()
    tok = _FakeTokenizer(eos_id=99)
    lora_mod.prepare_lora_student(model, rank=2, scale=2.0, keys=lora_mod.LORA_KEYS)
    with TrainingSession(model, grad_checkpoint=False) as sess:
        with sess.rollout():
            t0, _ = rollout.rollout_batch(
                model, tok, args, [{"prompt": "hi"}],
                group_size=1, max_completion_tokens=4, rollout_batch_size=1, seed=0,
            )
        for m in model.modules():
            if hasattr(m, "lora_b"):
                m.lora_b = mx.ones_like(m.lora_b) * 0.5
        with sess.rollout():
            t1, _ = rollout.rollout_batch(
                model, tok, args, [{"prompt": "hi"}],
                group_size=1, max_completion_tokens=4, rollout_batch_size=1, seed=0,
            )
    assert not np.allclose(t0[0].rollout_logprobs, t1[0].rollout_logprobs)


def test_rollout_handles_nested_and_backbone_models():
    class _Backbone(nn.Module):
        def __init__(self, vocab, dims):
            super().__init__()
            self.embeddings = nn.Embedding(vocab, dims)

        def __call__(self, inputs, cache=None):
            return self.embeddings(inputs)

    class _BackboneLM(nn.Module):
        def __init__(self, vocab=24, dims=16):
            super().__init__()
            self.args = SimpleNamespace(model_type="mamba2", hidden_size=dims, vocab_size=vocab, tie_word_embeddings=True)
            self.backbone = _Backbone(vocab, dims)

        def __call__(self, inputs, cache=None):
            return self.backbone.embeddings.as_linear(self.backbone(inputs))

        def make_cache(self):
            return [SimpleNamespace(state=None, offset=0)]

    tok = _FakeTokenizer(eos_id=99)
    mdl = _BackboneLM()
    trajs, _ = rollout.rollout_batch(
        mdl, tok, mdl.args, [{"prompt": "hi"}],
        group_size=1, max_completion_tokens=2, rollout_batch_size=1, seed=0,
    )
    assert len(trajs) == 1 and len(trajs[0].completion_ids) == 2


def test_encode_prompt_single_bos():
    class _BosTok:
        def encode(self, text, add_special_tokens=True):
            if text == "a":
                return [1, 10] if add_special_tokens else [10]
            body = [1, 10, 11] if text.startswith("<bos>") else [10, 11]
            if add_special_tokens:
                return [1, *body]
            return body

    tok = _BosTok()
    _, ids = rollout.render_prompt({"prompt": "<bos>hi"}, tok, apply_chat_template=False)
    assert ids[0] == 1 and ids[1] != 1


def test_rollout_releases_active_memory_on_exit():
    model, args = _tiny_llama(vocab=64, hidden=64, layers=2)
    tok = _FakeTokenizer(eos_id=99)
    mx.synchronize()
    mx.clear_cache()
    before = mx.get_active_memory()
    with TrainingSession(model, grad_checkpoint=False) as sess:
        with sess.rollout():
            trajs, _ = rollout.rollout_batch(
                model, tok, args, [{"prompt": "hello world"}],
                group_size=4, max_completion_tokens=16, rollout_batch_size=4, seed=5,
            )
            assert len(trajs) == 4
    mx.synchronize()
    after = mx.get_active_memory()
    assert after <= before + 64 * 1024


def test_rollout_qwen35_text_model():
    from gmlx.load.loader import build_model
    from tiny_train_archs import _conv_weights_at_full_fan_in

    mx.random.seed(0)
    cfg = dict(
        model_type="qwen3_5",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=48,
        max_position_embeddings=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
        full_attention_interval=2,
        rope_parameters={
            "type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 1e4,
            "partial_rotary_factor": 0.25,
        },
    )
    model, _ = build_model(cfg)
    _conv_weights_at_full_fan_in(model, seed=0)
    mx.eval(model.parameters())
    tok = _FakeTokenizer(eos_id=99)
    trajs, _ = rollout.rollout_batch(
        model, tok, cfg, [{"prompt": "hi"}],
        group_size=2, max_completion_tokens=4, rollout_batch_size=2, seed=2,
    )
    assert len(trajs) == 2 and all(len(t.completion_ids) == 4 for t in trajs)


@f32_exact
def test_rollout_vs_train_quantized_kv_gap():
    model, args = _tiny_llama(vocab=32, hidden=256, layers=2)  # head_dim = 64
    tok = _FakeTokenizer(eos_id=99)
    with TrainingSession(model, grad_checkpoint=False, kv_bits=8) as sess:
        assert sess.effective_kv_bits == 8
        with sess.rollout():
            trajs, _ = rollout.rollout_batch(
                model, tok, args, [{"prompt": "quant"}],
                group_size=2, max_completion_tokens=6, rollout_batch_size=2,
                kv_bits=sess.effective_kv_bits, seed=3,
            )
        head = head_spec_from_model(model)
        with sess.train_step():
            for tr in trajs:
                ids = mx.array([tr.prompt_ids + tr.completion_ids], dtype=mx.int32)
                p_len = len(tr.prompt_ids)
                pos = mx.array([p_len - 1 + k for k in range(len(tr.completion_ids))], dtype=mx.int32)
                nxt = mx.array(tr.completion_ids, dtype=mx.int32)
                h = trunk_hidden(model, ids)
                hg = gather_positions(h, pos)
                lp, _ = chunked_token_logprobs(hg, head, nxt)
                diff = np.abs(np.array(lp) - np.array(tr.rollout_logprobs, dtype=np.float32))
                assert np.isfinite(diff).all()
                assert float(diff.max()) < 0.25


@pytest.mark.parametrize("family", ["dense", "gemma2", "moe", "gdn"])
def test_weight_update_propagates_across_all_four_families(family):
    from gmlx._vendor.mlx_lm.models import gemma2, qwen3_moe
    from gmlx.load.loader import build_model
    from tiny_train_archs import _conv_weights_at_full_fan_in

    mx.random.seed(0)
    if family == "dense":
        model, cfg = _tiny_llama()
    elif family == "gemma2":
        cfg = gemma2.ModelArgs(
            model_type="gemma2", hidden_size=32, num_hidden_layers=2,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, vocab_size=32,
            final_logit_softcapping=30.0, attn_logit_softcapping=50.0,
        )
        model = gemma2.Model(cfg)
    elif family == "moe":
        cfg = qwen3_moe.ModelArgs(
            model_type="qwen3_moe", hidden_size=32, num_hidden_layers=2,
            intermediate_size=64, moe_intermediate_size=32,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
            mlp_only_layers=[], rms_norm_eps=1e-6, vocab_size=32,
            rope_theta=1e6, tie_word_embeddings=False,
            max_position_embeddings=256, norm_topk_prob=True,
        )
        model = qwen3_moe.Model(cfg)
    else:
        cfg = dict(
            model_type="qwen3_5", hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, rms_norm_eps=1e-6, vocab_size=32,
            max_position_embeddings=256, linear_num_value_heads=4,
            linear_num_key_heads=2, linear_key_head_dim=16,
            linear_value_head_dim=16, linear_conv_kernel_dim=4,
            tie_word_embeddings=False, full_attention_interval=2,
            rope_parameters={
                "type": "default", "mrope_section": [2, 1, 1],
                "rope_theta": 1e4, "partial_rotary_factor": 0.25,
            },
        )
        model, _ = build_model(cfg)
        _conv_weights_at_full_fan_in(model, seed=0)
    mx.eval(model.parameters())
    tok = _FakeTokenizer(eos_id=99)
    lora_mod.prepare_lora_student(model, rank=2, scale=2.0, keys=None)
    with TrainingSession(model, grad_checkpoint=False) as sess:
        with sess.rollout():
            t0, _ = rollout.rollout_batch(
                model, tok, cfg, [{"prompt": "hi"}],
                group_size=1, max_completion_tokens=4, rollout_batch_size=1, seed=0,
            )
        for m in model.modules():
            if hasattr(m, "lora_b"):
                m.lora_b = mx.ones_like(m.lora_b) * 0.5
        with sess.rollout():
            t1, _ = rollout.rollout_batch(
                model, tok, cfg, [{"prompt": "hi"}],
                group_size=1, max_completion_tokens=4, rollout_batch_size=1, seed=0,
            )
    assert not np.allclose(t0[0].rollout_logprobs, t1[0].rollout_logprobs)
