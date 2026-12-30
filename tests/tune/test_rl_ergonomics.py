"""CPU-safe unit tests for RL and training ergonomics features:
1. Prompt ordering, stratification, and --epochs in gmlx rl.
2. Best-eval and periodic adapter export with resume high-water mark.
3. Standalone gmlx rl --eval-only, --top-p, --temperature 0, --rollouts-out, --rft-out.
4. Architecture-aware --keys all across gmlx train and gmlx rl.
5. --metrics-out JSONL streaming (fresh truncate, resume append, eval-only summary).
"""

from __future__ import annotations

import json
import random

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models import llama, qwen3_moe
from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
from gmlx.commands import rl as rl_cli
from gmlx.commands import train as train_cli
from gmlx.gen.rollout import RolloutStats, RolloutTrajectory, rollout_batch, validate_rollout_sampling
from gmlx.load.adapter import load_lora_adapter
from gmlx.load.loader import build_model
from gmlx.tune import lora as lora_mod
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt, sft as sft_mod
from gmlx.tune.kquant_lora import StackedLoRALinear
from gmlx.tune.rl_env import EnvStepOutput


class _SimpleTok:
    def __init__(self, eos_id: int = 2, chat_template: str = ""):
        self._tokenizer = self
        self.eos_token_id = eos_id
        self.eos_token_ids = [eos_id]
        self.all_special_ids = [0, 1, eos_id]
        self.chat_template = chat_template
        self.bos_token = ""
        self.eos_token = ""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (ord(c) % 20) for c in text]
        return [1, *ids] if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(ord("a") + (int(i) % 26)) for i in ids)

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **_kw
    ) -> str:
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)


class _WordTok:
    """Append-only chat tokenizer suitable for multi-turn formatter and SFT prompt masking."""

    def __init__(self, eos_id: int = 2):
        self._tokenizer = self
        self.eos_token_id = eos_id
        self.eos_token_ids = [eos_id]
        self.all_special_ids = [0, 1, eos_id]
        self.bos_token = ""
        self.eos_token = "<|end|>"
        self.chat_template = (
            "{% for m in messages %}"
            "<|{{ m.role }}|>{{ m.content }}<|end|>"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}"
        )
        self._tokens = [
            "<|pad|>",
            "<|bos|>",
            "<|end|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|tool|>",
        ] + [chr(ord(" ") + i) for i in range(95)]
        self._tok2id = {t: i for i, t in enumerate(self._tokens)}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [1] if add_special_tokens else []
        i = 0
        specials = ("<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|end|>")
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._tok2id[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                ids.append(self._tok2id.get(ch, 7 + (ord(ch) % 20)))
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for idx in ids:
            if skip_special_tokens and idx in self.all_special_ids:
                continue
            if 0 <= int(idx) < len(self._tokens):
                out.append(self._tokens[int(idx)])
            else:
                out.append("x")
        return "".join(out)

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **_kw
    ) -> str:
        parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)


def _tiny_dense(seed: int = 0, vocab: int = 48, layers: int = 2):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=layers,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
    )
    mx.random.seed(seed)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m, args


def _cfg_dict(args) -> dict:
    return args if isinstance(args, dict) else dict(vars(args))


def _tiny_muse_glimmer(seed: int = 0, layers: int = 2):
    cfg = dict(
        model_type="muse_glimmer",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=48,
        max_position_embeddings=256,
        layer_types=["full_attention"] * layers,
    )
    mx.random.seed(seed)
    m, _ = build_model(cfg)
    mx.eval(m.parameters())
    return m, cfg


# ---------------------------------------------------------------------------
# Feature 1: Prompt ordering, stratification, and --epochs
# ---------------------------------------------------------------------------


def test_prompt_order_schedule_sequential_shuffle_and_stratified():
    # Sequential matches exact modulo order.
    seq = rl_mod.PromptOrderSchedule(4, order="sequential", seed=0)
    assert seq.batch_indices(0, 3) == [0, 1, 2]
    assert seq.batch_indices(1, 3) == [3, 0, 1]

    # Shuffle is deterministic per (seed, epoch), isolated from global random, and resume-identical.
    random.seed(999)
    state_before = random.getstate()
    shuf_a = rl_mod.PromptOrderSchedule(8, order="shuffle", seed=42)
    ep0_a = shuf_a.batch_indices(0, 8)
    ep1_a = shuf_a.batch_indices(1, 8)
    assert random.getstate() == state_before
    assert sorted(ep0_a) == list(range(8))
    assert sorted(ep1_a) == list(range(8))
    assert ep0_a != ep1_a
    # Fresh schedule simulating --resume at step 2 produces bit-identical batch.
    shuf_b = rl_mod.PromptOrderSchedule(8, order="shuffle", seed=42)
    assert shuf_b.batch_indices(2, 4) == shuf_a.batch_indices(2, 4)
    # Different seed produces different permutation.
    shuf_c = rl_mod.PromptOrderSchedule(8, order="shuffle", seed=43)
    assert shuf_c.batch_indices(0, 8) != ep0_a

    # Stratified: 6 A items + 2 B items -> every batch of 4 gets 3 A and 1 B.
    strata = ["a", "a", "a", "a", "a", "a", "b", "b"]
    strat = rl_mod.PromptOrderSchedule(
        len(strata), order="stratified", seed=7, strata=strata
    )
    ep0 = strat.batch_indices(0, 8)
    assert [strata[i] for i in ep0[:4]].count("a") == 3
    assert [strata[i] for i in ep0[:4]].count("b") == 1
    assert [strata[i] for i in ep0[4:]].count("a") == 3
    assert [strata[i] for i in ep0[4:]].count("b") == 1
    # Epoch 0 preserves file order within each stratum.
    assert [i for i in ep0 if strata[i] == "a"] == [0, 1, 2, 3, 4, 5]
    assert [i for i in ep0 if strata[i] == "b"] == [6, 7]

    # Epoch >= 1 preserves proportional spacing while deterministically permuting within strata.
    ep1 = strat.batch_indices(1, 8)
    assert [strata[i] for i in ep1] == [strata[i] for i in ep0]
    assert [i for i in ep1 if strata[i] == "a"] != [0, 1, 2, 3, 4, 5]
    strat_resume = rl_mod.PromptOrderSchedule(
        len(strata), order="stratified", seed=7, strata=strata
    )
    assert strat_resume.batch_indices(1, 8) == ep1


def test_prompt_order_stratify_and_epochs_validation_guards():
    with pytest.raises(ValueError, match="prompt-order"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(prompt_order="random"))
    with pytest.raises(ValueError, match="stratify-key"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(prompt_order="stratified"))
    with pytest.raises(ValueError, match="stratify-key"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(prompt_order="stratified", stratify_key="meta..family")
        )
    with pytest.raises(ValueError, match="requires --prompt-order stratified"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(prompt_order="sequential", stratify_key="meta.family")
        )
    with pytest.raises(ValueError, match="requires --prompt-order stratified"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(prompt_order="shuffle", stratify_key="meta.family")
        )
    for bad_ep in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="--epochs"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(epochs=bad_ep))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be combined with --steps"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(steps=10, epochs=1.0))

    # Up-front stratify_key validation reports 0-based row index on missing/empty/non-scalar.
    bad_rows = [
        [{"prompt": "ok", "meta": {"family": "math"}}, {"prompt": "miss", "meta": {}}],
        [{"prompt": "ok", "meta": {"family": "   "}}],
        [{"prompt": "ok", "meta": {"family": ["a"]}}],
        [{"prompt": "ok", "meta": {"family": None}}],
        [{"prompt": "ok", "meta": {"family": float("nan")}}],
    ]
    for rows in bad_rows:
        cfg = rl_mod.RLConfig(prompt_order="stratified", stratify_key="meta.family")
        with pytest.raises(ValueError, match="prompt row"):
            rl_mod.validate_rl_inputs(cfg, prompts=rows, has_reward=True)

    # Effective steps calculation for online and offline --epochs.
    cfg_ep = rl_mod.RLConfig(epochs=2.5, prompts_per_step=4)
    assert rl_ckpt.effective_steps(cfg_ep, offline_pref=False, n_prompts=6) == 4
    assert rl_ckpt.effective_steps(cfg_ep, offline_pref=True, n_pairs=6) == 4
    cfg_tiny = rl_mod.RLConfig(epochs=0.01, prompts_per_step=8)
    assert rl_ckpt.effective_steps(cfg_tiny, offline_pref=False, n_prompts=2) == 1


def test_prompt_order_stratified_and_epochs_online_offline_and_resume(
    tmp_path, monkeypatch
):
    tok = _SimpleTok(eos_id=99)
    prompts = [
        {"id": f"a{i}", "prompt": f"a{i}", "meta": {"family": "alpha"}} for i in range(6)
    ] + [
        {"id": f"b{i}", "prompt": f"b{i}", "meta": {"family": "beta"}} for i in range(2)
    ]

    seen_batches: list[list[str]] = []
    orig_rb = rl_mod.rollout_batch

    def spy_rb(*a, **kw):
        batch = a[3]
        seen_batches.append([row["id"] for row in batch])
        return orig_rb(*a, **kw)

    monkeypatch.setattr(rl_mod, "rollout_batch", spy_rb)

    # Stratified online with --epochs 1.0 over 8 prompts, prompts_per_step=4 -> 2 steps.
    m, args = _tiny_dense()
    logs: list[str] = []
    res = rl_mod.train_rl_model(
        m,
        tok,
        args,
        prompts=prompts,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            epochs=1.0,
            prompts_per_step=4,
            prompt_order="stratified",
            stratify_key="meta.family",
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            seed=11,
        ),
        log_fn=logs.append,
    )
    assert res["steps_completed"] == 2
    assert len(seen_batches) == 2
    for b in seen_batches:
        assert sum(x.startswith("a") for x in b) == 3
        assert sum(x.startswith("b") for x in b) == 1
    assert any("2 steps (1 epochs)" in ln for ln in logs)

    # Offline DPO with --epochs 1.5 and --prompt-order stratified.
    pairs = [
        {"prompt": f"p{i}", "chosen": "good", "rejected": "bad", "category": "c1" if i < 3 else "c2"}
        for i in range(4)
    ]
    m_dpo, a_dpo = _tiny_dense()
    res_dpo = rl_mod.train_rl_model(
        m_dpo,
        tok,
        a_dpo,
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            epochs=1.5,
            prompts_per_step=2,
            prompt_order="stratified",
            stratify_key="category",
            grad_checkpoint=False,
            rank=2,
            seed=3,
        ),
    )
    assert res_dpo["steps_completed"] == 3  # ceil(1.5 * 4 / 2)

    # Fingerprint records prompt_order, stratify_key, and resolved steps; mismatch fails resume.
    fp_seq = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(steps=2, prompts_per_step=4, prompt_order="sequential"),
        lora_mult=2.0,
        model_ident={"arch": "llama"},
        prompts_hash="h",
        n_prompts=8,
    )
    fp_shuf = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(epochs=1.0, prompts_per_step=4, prompt_order="shuffle"),
        lora_mult=2.0,
        model_ident={"arch": "llama"},
        prompts_hash="h",
        n_prompts=8,
    )
    fp_strat = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(
            epochs=1.0,
            prompts_per_step=4,
            prompt_order="stratified",
            stratify_key="meta.family",
        ),
        lora_mult=2.0,
        model_ident={"arch": "llama"},
        prompts_hash="h",
        n_prompts=8,
    )
    assert fp_shuf["steps"] == 2
    assert fp_seq["prompt_order"] == "sequential"
    assert fp_shuf["prompt_order"] == "shuffle"
    assert fp_strat["prompt_order"] == "stratified"
    assert fp_strat["stratify_key"] == "meta.family"
    assert fp_seq != fp_shuf != fp_strat

    # Resume with shuffle replays identical prompt order and refuses order mismatch.
    seen_batches.clear()
    ckpt_dir = tmp_path / "shuf_ckpt"
    hits = [0]

    def stop_after_one():
        hits[0] += 1
        return hits[0] >= 2

    m1, a1 = _tiny_dense()
    r1 = rl_mod.train_rl_model(
        m1,
        tok,
        a1,
        prompts=prompts,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            epochs=1.0,
            prompts_per_step=4,
            prompt_order="shuffle",
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            seed=19,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        should_stop=stop_after_one,
    )
    assert r1["steps_completed"] == 1

    # Changing prompt_order on --resume is refused.
    m_bad, a_bad = _tiny_dense()
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        rl_mod.train_rl_model(
            m_bad,
            tok,
            a_bad,
            prompts=prompts,
            reward_fn=lambda _m, t: float(t.sample_idx),
            config=rl_mod.RLConfig(
                epochs=1.0,
                prompts_per_step=4,
                prompt_order="sequential",
                group_size=2,
                rollout_batch_size=2,
                max_completion_tokens=2,
                overlong_handling="keep",
                grad_checkpoint=False,
                rank=2,
                seed=19,
                ckpt_dir=str(ckpt_dir),
                resume=True,
            ),
        )

    m2, a2 = _tiny_dense()
    r2 = rl_mod.train_rl_model(
        m2,
        tok,
        a2,
        prompts=prompts,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            epochs=1.0,
            prompts_per_step=4,
            prompt_order="shuffle",
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            seed=19,
            ckpt_dir=str(ckpt_dir),
            resume=True,
        ),
    )
    assert r2["steps_completed"] == 2
    assert len(seen_batches) == 2
    sched = rl_mod.PromptOrderSchedule(len(prompts), order="shuffle", seed=19)
    assert seen_batches[0] == [prompts[i]["id"] for i in sched.batch_indices(0, 4)]
    assert seen_batches[1] == [prompts[i]["id"] for i in sched.batch_indices(1, 4)]


# ---------------------------------------------------------------------------
# Feature 2: Best-eval and periodic adapter export + resume high-water mark
# ---------------------------------------------------------------------------


def test_best_adapter_and_save_adapter_every_guards(tmp_path):
    # --best-adapter-out requires eval data.
    with pytest.raises(ValueError, match="held-out eval"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(best_adapter_out=str(tmp_path / "best.gguf")),
            prompts=[{"prompt": "hi"}],
            has_reward=True,
        )
    with pytest.raises(ValueError, match="held-out eval"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(
                algo="dpo", best_adapter_out=str(tmp_path / "best.gguf")
            ),
            dpo_pairs=[{"prompt": "hi", "chosen": "a", "rejected": "b"}],
        )

    # Path collisions refused.
    base_f = tmp_path / "base.gguf"
    base_f.write_bytes(b"x")
    init_f = tmp_path / "init.gguf"
    init_f.write_bytes(b"x")
    out_f = tmp_path / "out.gguf"
    with pytest.raises(ValueError, match="collide"):
        rl_mod._check_adapter_out_paths(str(out_f), best_adapter_out=str(out_f))
    with pytest.raises(ValueError, match="overwrite --init-adapter"):
        rl_mod._check_adapter_out_paths(
            str(out_f), init_adapter=str(init_f), best_adapter_out=str(init_f)
        )
    with pytest.raises(ValueError, match="overwrite base model"):
        rl_mod._check_adapter_out_paths(
            str(out_f), base_path=str(base_f), best_adapter_out=str(base_f)
        )

    # --save-adapter-every requires positive int and out_path.
    for bad in (0, -2, True):
        with pytest.raises(ValueError, match="--save-adapter-every"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(save_adapter_every=bad))  # type: ignore[arg-type]
    m, args = _tiny_dense()
    with pytest.raises(ValueError, match="requires out_path"):
        rl_mod.train_rl_model(
            m,
            _SimpleTok(eos_id=99),
            args,
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _m, _t: 1.0,
            out_path=None,
            config=rl_mod.RLConfig(
                steps=2,
                prompts_per_step=1,
                group_size=2,
                max_completion_tokens=2,
                grad_checkpoint=False,
                save_adapter_every=1,
            ),
        )


def test_best_adapter_export_resume_high_water_mark_and_periodic_snapshots(
    tmp_path, monkeypatch
):
    tok = _SimpleTok(eos_id=99)
    tr = [{"prompt": "train"}]
    ev = [{"prompt": "eval", "meta": {"is_eval": True}}]

    # Scripted eval reward sequence: step 0 -> 0.25, step 1 -> 0.90, step 2 -> 0.40, step 3 -> 1.00.
    eval_scores = iter([0.25, 0.90, 0.40, 1.00])

    def reward_fn(meta, traj):
        if meta.get("is_eval"):
            return next(eval_scores)
        return float(traj.sample_idx)

    best_path = tmp_path / "best.gguf"
    final_path = tmp_path / "final.gguf"
    ckpt_dir = tmp_path / "ckpt"

    exports: list[tuple[str, float]] = []
    orig_save = rl_mod.save_trained_adapter

    def spy_save(model, cfg, *, base_arch, out_path, **kw):
        n = orig_save(model, cfg, base_arch=base_arch, out_path=out_path, **kw)
        b_norm = float(
            sum(
                float(mx.sum(v * v).item())
                for k, v in tree_flatten(model.trainable_parameters())
                if k.endswith(".lora_b")
            )
        )
        exports.append((out_path, b_norm))
        return n

    monkeypatch.setattr(rl_mod, "save_trained_adapter", spy_save)

    # Part 1: stop right after step 1 + eval step 1 + checkpoint commit complete.
    stop_flag = [False]
    orig_save_ckpt = rl_mod.save_rl_checkpoint

    def spy_save_ckpt(ckpt_d, mdl, opt_s, state_s, **kw):
        orig_save_ckpt(ckpt_d, mdl, opt_s, state_s, **kw)
        if int(state_s.get("next_step", 0)) >= 1:
            stop_flag[0] = True

    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", spy_save_ckpt)

    m1, a1 = _tiny_dense()
    r1 = rl_mod.train_rl_model(
        m1,
        tok,
        _cfg_dict(a1),
        prompts=tr,
        reward_fn=reward_fn,
        out_path=str(final_path),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=3,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=3,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            learning_rate=1e-2,
            eval_prompts=ev,
            eval_every=1,
            best_adapter_out=str(best_path),
            save_adapter_every=2,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
            seed=5,
        ),
        should_stop=lambda: stop_flag[0],
    )
    assert r1["steps_completed"] == 1
    assert r1["best_eval_score"] == pytest.approx(0.90)
    assert r1["best_eval_step"] == 1
    assert best_path.is_file()
    state = json.loads((ckpt_dir / "last" / "state.json").read_text())
    assert state["best_eval_score"] == pytest.approx(0.90)
    assert state["best_eval_step"] == 1

    best_bytes_step1 = best_path.read_bytes()
    best_exports_part1 = [p for p, _ in exports if p == str(best_path)]
    assert len(best_exports_part1) == 2  # step 0 (0.25) and step 1 (0.90)

    # Part 2: resume for steps 1..3.
    # Step 2 eval = 0.40 (< 0.90): MUST NOT overwrite best.gguf!
    # Step 2 triggers periodic snapshot final.step0002.gguf (< eff_steps=3).
    # Step 3 (final) eval = 1.00 (> 0.90): updates best.gguf!
    # Step 3 does NOT emit final.step0003.gguf (not duplicating final.gguf).
    exports.clear()
    m2, a2 = _tiny_dense()
    r2 = rl_mod.train_rl_model(
        m2,
        tok,
        _cfg_dict(a2),
        prompts=tr,
        reward_fn=reward_fn,
        out_path=str(final_path),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=3,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=3,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            learning_rate=1e-2,
            eval_prompts=ev,
            eval_every=1,
            best_adapter_out=str(best_path),
            save_adapter_every=2,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
            resume=True,
            seed=5,
        ),
    )
    assert r2["steps_completed"] == 3
    assert r2["best_eval_score"] == pytest.approx(1.00)
    assert r2["best_eval_step"] == 3

    # Only step 3 wrote best_path during resumed run (step 2's 0.40 did not overwrite).
    best_exports_part2 = [p for p, _ in exports if p == str(best_path)]
    assert len(best_exports_part2) == 1
    assert best_path.read_bytes() != best_bytes_step1

    snap2 = tmp_path / "final.step0002.gguf"
    snap3 = tmp_path / "final.step0003.gguf"
    assert snap2.is_file()
    assert not snap3.exists()
    assert final_path.is_file()
    # Both periodic snapshot and best adapter load cleanly as valid GGUF LoRA adapters.
    assert len(load_lora_adapter(str(snap2), base_arch="llama").modules) == 2 * len(lora_mod.LORA_KEYS)
    assert len(load_lora_adapter(str(best_path), base_arch="llama").modules) == 2 * len(lora_mod.LORA_KEYS)


def test_offline_dpo_best_eval_tuple_comparison():
    # Higher pref_acc wins; tie on pref_acc broken by lower eval_loss (-eval_loss higher).
    s0 = rl_mod._eval_score_key({"eval_pref_acc": 0.5, "eval_loss": 0.7}, offline_pref=True)
    s1 = rl_mod._eval_score_key({"eval_pref_acc": 0.5, "eval_loss": 0.4}, offline_pref=True)
    s2 = rl_mod._eval_score_key({"eval_pref_acc": 0.75, "eval_loss": 0.9}, offline_pref=True)
    assert rl_mod._is_better_eval_score(s0, None)
    assert rl_mod._is_better_eval_score(s1, s0)
    assert not rl_mod._is_better_eval_score(s0, s1)
    assert rl_mod._is_better_eval_score(s2, s1)


# ---------------------------------------------------------------------------
# Feature 3: Standalone --eval-only, --top-p, --temperature 0, rollouts/RFT
# ---------------------------------------------------------------------------


def test_eval_only_and_sampling_guards(tmp_path, capsys):
    # RL training strictly refuses --top-p != 1.0 and --temperature 0.
    with pytest.raises(ValueError, match="--top-p"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(top_p=0.9))
    with pytest.raises(ValueError, match="temperature"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(temperature=0.0))
    with pytest.raises(ValueError, match="top_p"):
        validate_rollout_sampling(temperature=0.8, top_p=0.9)

    # --eval-only allows temperature=0 and top_p in (0, 1], defaults group_size=1.
    cfg_ok = rl_mod.RLConfig(eval_only=True, temperature=0.0, top_p=0.9)
    assert cfg_ok.group_size == 1
    rl_mod.validate_rl_config(cfg_ok)
    validate_rollout_sampling(temperature=0.0, top_p=0.9, allow_eval_sampling=True)
    validate_rollout_sampling(temperature=0.7, top_p=0.9, allow_eval_sampling=True)

    # Invalid top_p and negative temperature still refused in --eval-only.
    for bad_p in (0.0, -0.1, 1.01, float("nan"), True):
        with pytest.raises(ValueError, match="--top-p"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(eval_only=True, top_p=bad_p))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperature"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(eval_only=True, temperature=-0.1))

    # Training-only and adapter-shaping flags refused in --eval-only.
    for kwargs in (
        {"resume": True, "ckpt_dir": str(tmp_path)},
        {"best_adapter_out": str(tmp_path / "b.gguf")},
        {"save_adapter_every": 5},
        {"stack_init_adapter": True},
        {"steps": 5},
        {"epochs": 1.0},
        {"prompt_order": "shuffle"},
        {"algo": "dpo"},
        {"algo": "simpo"},
        {"adapter_type": "cvec"},
        {"adapter_type": "vera"},
        {"adapter_type": "tinylora"},
        {"scale": 2.0},
        {"lora_alpha": 16.0},
        {"rslora": True},
        {"rank": 4},
        {"num_layers": 2},
        {"keys": ("lm_head",)},
        {"keys": ("all",)},
        {"learning_rate": 1e-4},
        {"grad_clip": 0.5},
        {"kl_beta": 0.05},
        {"entropy_coef": 0.01},
        {"mu_steps": 2},
        {"micro_batch": 2},
        {"prompts_per_step": 8},
        {"norm_adv": True},
        {"lora_plus_ratio": 2.0},
        {"weight_decay": 0.01},
        {"overlong_handling": "soft_penalty"},
        {"es_pop": 4},
        {"es_sigma": 1e-2},
        {"rft_out": str(tmp_path / "rft.jsonl"), "apply_chat_template": False},
    ):
        with pytest.raises(ValueError, match="--eval-only|--rft-out"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(eval_only=True, **kwargs))

    # Shared rollout guards (such as chunk >= 1) still run in --eval-only.
    with pytest.raises(ValueError, match="chunk"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(eval_only=True, chunk=0))

    # --eval-only with --stream-experts is valid cleanly.
    rl_mod.validate_rl_config(rl_mod.RLConfig(eval_only=True, stream_experts=True))

    # Eval-only output flags refused during training.
    with pytest.raises(ValueError, match="requires --eval-only"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(rollouts_out=str(tmp_path / "r.jsonl"))
        )
    with pytest.raises(ValueError, match="requires --eval-only"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(rft_out=str(tmp_path / "rft.jsonl")))
    with pytest.raises(ValueError, match="requires --eval-only"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(rft_min_reward=0.5))

    # CLI refuses --adapter-out, --dpo-data, --resume with --eval-only, and requires --adapter-out otherwise.
    pfile = tmp_path / "p.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi", "split": "eval"}) + "\n")
    rfile = tmp_path / "r.py"
    rfile.write_text("def score(m, t):\n    return 1.0\n")

    for bad_argv, needle in [
        (
            [
                "dummy.gguf",
                "--prompts",
                str(pfile),
                "--reward",
                f"{rfile}:score",
                "--no-ckpt",
            ],
            "--adapter-out is required",
        ),
        (
            [
                "dummy.gguf",
                "--eval-only",
                "--prompts",
                str(pfile),
                "--reward",
                f"{rfile}:score",
                "--adapter-out",
                str(tmp_path / "out.gguf"),
            ],
            "--adapter-out cannot be combined with --eval-only",
        ),
        (
            [
                "dummy.gguf",
                "--eval-only",
                "--dpo-data",
                str(pfile),
                "--reward",
                f"{rfile}:score",
            ],
            "--dpo-data cannot be combined with --eval-only",
        ),
        (
            [
                "dummy.gguf",
                "--eval-only",
                "--prompts",
                str(pfile),
                "--reward",
                f"{rfile}:score",
                "--resume",
            ],
            "--resume cannot be combined with --eval-only",
        ),
    ]:
        capsys.readouterr()
        rc = rl_cli.cmd_rl(bad_argv)
        assert rc == 2
        assert needle in capsys.readouterr().err


def test_eval_only_greedy_top_p_init_adapter_rollouts_and_rft(tmp_path):
    tok = _WordTok(eos_id=2)

    class _StopAfterOneModel(nn.Module):
        def __init__(self, vocab_size: int, *, body_id: int = 40, eos_id: int = 2):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, 8)
            self.vocab_size = vocab_size
            self.body_id = body_id
            self.eos_id = eos_id
            self.layers = []

        def __call__(self, x, cache=None):
            b, seq = x.shape
            body_v = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            body_v[self.body_id] = 10.0
            eos_v = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            eos_v[self.eos_id] = 10.0
            is_body = mx.equal(x[:, -1], self.body_id)[:, None, None]
            out = mx.where(is_body, mx.array(eos_v), mx.array(body_v))
            return mx.broadcast_to(out, (b, seq, self.vocab_size))

    m_stop = _StopAfterOneModel(len(tok._tokens))
    stop_cfg = {
        "model_type": "llama",
        "hidden_size": 8,
        "num_hidden_layers": 0,
        "vocab_size": len(tok._tokens),
    }
    base_snapshot = {
        k: np.array(v, copy=True) for k, v in tree_flatten(m_stop.parameters())
    }

    prompts = [
        {"id": "q1", "prompt": "alpha", "meta": {"tag": "t1"}},
        {"id": "q2", "prompt": "beta", "meta": {"tag": "t2"}},
    ]
    rollouts_path = tmp_path / "rollouts.jsonl"
    rft_path = tmp_path / "rft.jsonl"
    metrics_path = tmp_path / "eval_metrics.jsonl"

    # Greedy eval (temperature=0) on bare base model emitting clean EOS.
    res = rl_mod.eval_rl_model(
        m_stop,
        tok,
        stop_cfg,
        prompts=prompts,
        reward_fn=lambda meta, _t: 1.0 if meta["tag"] == "t1" else 0.0,
        config=rl_mod.RLConfig(
            eval_only=True,
            temperature=0.0,
            max_completion_tokens=4,
            rollout_batch_size=2,
            system_prompt="You are concise.",
            rollouts_out=str(rollouts_path),
            rft_out=str(rft_path),
            rft_min_reward=1.0,
            metrics_out=str(metrics_path),
            seed=0,
        ),
    )
    assert res["summary"]["n_prompts"] == 2
    assert res["summary"]["group_size"] == 1
    assert res["summary"]["eval_reward_mean"] == pytest.approx(0.5)
    assert res["n_rft_written"] == 1

    # Base weights untouched.
    for k, v in tree_flatten(m_stop.parameters()):
        np.testing.assert_array_equal(np.array(v), base_snapshot[k])

    # Check --rollouts-out schema.
    r_rows = [json.loads(ln) for ln in rollouts_path.read_text().splitlines()]
    assert len(r_rows) == 2
    for row in r_rows:
        for req_k in (
            "prompt_id",
            "sample_idx",
            "prompt",
            "completion",
            "turns",
            "reward",
            "valid",
            "truncated",
            "num_turns",
            "completion_tokens",
            "meta",
        ):
            assert req_k in row
    assert [r["prompt_id"] for r in r_rows] == ["q1", "q2"]

    # Check --rft-out is ready for gmlx train --mask-prompt (system + user + assistant).
    rft_rows = [json.loads(ln) for ln in rft_path.read_text().splitlines()]
    assert len(rft_rows) == 1
    msgs = rft_rows[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[0]["content"] == "You are concise."
    assert msgs[1]["content"] == "alpha"
    ds = sft_mod.TemplatedChatDataset(rft_rows, tok, mask_prompt=True)
    toks, offset = ds.process(rft_rows[0])
    assert 0 < offset < len(toks)

    # Check --metrics-out eval-only summary.
    m_rows = [json.loads(ln) for ln in metrics_path.read_text().splitlines()]
    assert len(m_rows) == 1
    assert m_rows[0]["event"] == "eval"
    assert m_rows[0]["eval_only"] is True
    assert m_rows[0]["eval_reward_mean"] == pytest.approx(0.5)

    # Verify --top-p is actually wired into PositionedSampler on sampled eval rollouts.
    # Build a tiny model whose logits put 0.9 mass on token 10 and 0.1 across the rest.
    class _PeakedModel(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, 8)
            self.vocab_size = vocab_size
            self.layers = []

        def __call__(self, x, cache=None):
            b, seq = x.shape
            # Token 10 gets ~0.88 prob, token 11 gets ~0.12 prob.
            hot_np = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            hot_np[10] = 2.0
            hot_np[11] = 0.0
            return mx.broadcast_to(mx.array(hot_np)[None, None, :], (b, seq, self.vocab_size))

    peaked = _PeakedModel(len(tok._tokens))
    peaked_cfg = {"model_type": "llama", "hidden_size": 8, "num_hidden_layers": 0, "vocab_size": len(tok._tokens)}
    trajs_tp, _ = rollout_batch(
        peaked,
        tok,
        peaked_cfg,
        [{"prompt": "x"}],
        group_size=16,
        max_completion_tokens=4,
        rollout_batch_size=8,
        seed=123,
        temperature=1.0,
        top_p=0.5,
        allow_eval_sampling=True,
    )
    # With top_p=0.5 and P(10) ~ 0.88 > 0.5, only token 10 survives nucleus filtering!
    drawn_tp = {tid for t in trajs_tp for tid in t.completion_ids}
    assert drawn_tp == {10}

    # With top_p=1.0, token 11 is also drawn across 16x4=64 draws.
    trajs_full, _ = rollout_batch(
        peaked,
        tok,
        peaked_cfg,
        [{"prompt": "x"}],
        group_size=16,
        max_completion_tokens=4,
        rollout_batch_size=8,
        seed=123,
        temperature=1.0,
        top_p=1.0,
        allow_eval_sampling=True,
    )
    drawn_full = {tid for t in trajs_full for tid in t.completion_ids}
    assert 11 in drawn_full

    # Verify read-only --init-adapter in --eval-only alters outputs without changing base weights.
    m_sft, a_sft = _tiny_dense(seed=0, vocab=len(tok._tokens))
    lora_mod.prepare_lora_student(m_sft, rank=2, scale=4.0, keys=lora_mod.LORA_KEYS)
    rng = np.random.default_rng(7)
    for _k, mod in m_sft.named_modules():
        if hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
            mod.lora_a = mx.array(rng.normal(0.0, 1.5, mod.lora_a.shape).astype(np.float32))
            mod.lora_b = mx.array(rng.normal(0.0, 1.5, mod.lora_b.shape).astype(np.float32))
    mx.eval(m_sft.trainable_parameters())
    ad_path = tmp_path / "ro_adapter.gguf"
    lora_mod.save_trained_adapter(
        m_sft, _cfg_dict(a_sft), base_arch="llama", out_path=str(ad_path), scale=4.0, rank=2
    )

    m_eval_ad, a_eval_ad = _tiny_dense(seed=0, vocab=len(tok._tokens))
    res_bare = rl_mod.eval_rl_model(
        m_eval_ad,
        tok,
        _cfg_dict(a_eval_ad),
        prompts=prompts[:1],
        reward_fn=lambda _m, _t: 1.0,
        base_arch="llama",
        config=rl_mod.RLConfig(
            eval_only=True,
            temperature=0.0,
            max_completion_tokens=4,
            rollout_batch_size=2,
            seed=0,
        ),
    )
    res_ad = rl_mod.eval_rl_model(
        m_eval_ad,
        tok,
        _cfg_dict(a_eval_ad),
        prompts=prompts[:1],
        reward_fn=lambda _m, _t: 1.0,
        base_arch="llama",
        config=rl_mod.RLConfig(
            eval_only=True,
            init_adapter=str(ad_path),
            temperature=0.0,
            max_completion_tokens=4,
            rollout_batch_size=2,
            seed=0,
        ),
    )
    assert res_ad["trajectories"][0].completion_ids != res_bare["trajectories"][0].completion_ids
    # Subsequent bare eval on the same model must match the original bare eval (adapter detached).
    res_bare_after = rl_mod.eval_rl_model(
        m_eval_ad,
        tok,
        _cfg_dict(a_eval_ad),
        prompts=prompts[:1],
        reward_fn=lambda _m, _t: 1.0,
        base_arch="llama",
        config=rl_mod.RLConfig(
            eval_only=True,
            temperature=0.0,
            max_completion_tokens=4,
            rollout_batch_size=2,
            seed=0,
        ),
    )
    assert res_bare_after["trajectories"][0].completion_ids == res_bare["trajectories"][0].completion_ids


def test_eval_only_multiturn_rollouts_and_rft(tmp_path):
    tok = _WordTok(eos_id=2)
    m, args = _tiny_dense(seed=0, vocab=len(tok._tokens))

    # Force a quick EOS after 1 token on each turn by setting eos_id to whatever the model emits.
    first_out = m(mx.array([tok.encode("<|user|>go<|end|><|assistant|>")], dtype=mx.int32))
    mx.eval(first_out)
    top_tok = int(mx.argmax(first_out[0, -1]).item())
    # Ensure top_tok is not a special prompt token.
    if top_tok in (0, 1, 2, 3, 4, 5, 6):
        top_tok = 2

    def fake_mt_rollout(*a, **kw):
        t = RolloutTrajectory(
            prompt_idx=0,
            sample_idx=0,
            prompt_ids=[1, 4, 10, 2, 5],
            completion_ids=[11, 2, 4, 12, 2, 5, 13, 2],
            loss_mask=[1, 1, 0, 0, 0, 0, 1, 1],
            rollout_logprobs=[0.0] * 8,
            finish_reason="env_done",
            text="second reply",
            thinking_text="",
            answer_text="second reply",
            prompt_text="<|user|>start<|end|><|assistant|>",
            meta={"k": 1},
            prompt_id="mt1",
            num_turns=2,
            turns=[
                {
                    "turn": 0,
                    "text": "first guess",
                    "thinking_text": "",
                    "answer_text": "first guess",
                    "finish_reason": "stop",
                    "completion_tokens": 2,
                    "reward": 0.0,
                    "done": False,
                    "observation": "try higher",
                    "observation_role": "user",
                },
                {
                    "turn": 1,
                    "text": "second reply",
                    "thinking_text": "",
                    "answer_text": "second reply",
                    "finish_reason": "stop",
                    "completion_tokens": 2,
                    "reward": 1.0,
                    "done": True,
                    "observation": None,
                    "observation_role": None,
                },
            ],
        )
        return [t], [1.0], [True], 0, RolloutStats(), 0.0

    rollouts_path = tmp_path / "mt_rollouts.jsonl"
    rft_path = tmp_path / "mt_rft.jsonl"

    orig_mt = rl_mod.rollout_multiturn_batch
    rl_mod.rollout_multiturn_batch = fake_mt_rollout  # type: ignore[assignment]
    try:
        res = rl_mod.eval_rl_model(
            m,
            tok,
            _cfg_dict(args),
            prompts=[{"id": "mt1", "prompt": "start", "meta": {"k": 1}}],
            env_step_fn=lambda items: [EnvStepOutput("", True, 1.0) for _ in items],
            config=rl_mod.RLConfig(
                eval_only=True,
                temperature=0.0,
                max_turns=3,
                max_completion_tokens=4,
                rollout_batch_size=1,
                system_prompt="Be helpful.",
                rollouts_out=str(rollouts_path),
                rft_out=str(rft_path),
                rft_min_reward=1.0,
            ),
        )
    finally:
        rl_mod.rollout_multiturn_batch = orig_mt

    assert res["summary"]["eval_mean_turns"] == pytest.approx(2.0)
    assert res["n_rft_written"] == 1
    rft_rows = [json.loads(ln) for ln in rft_path.read_text().splitlines()]
    assert rft_rows == [
        {
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "first guess"},
                {"role": "user", "content": "try higher"},
                {"role": "assistant", "content": "second reply"},
            ]
        }
    ]
    # Directly accepted by gmlx train --mask-prompt dataset.
    ds = sft_mod.TemplatedChatDataset(rft_rows, tok, mask_prompt=True)
    toks, offset = ds.process(rft_rows[0])
    assert 0 < offset < len(toks)


# ---------------------------------------------------------------------------
# Feature 4: Architecture-aware --keys all across gmlx train and gmlx rl
# ---------------------------------------------------------------------------


def test_discover_adaptable_dense_keys_across_architectures():
    # Standard Llama resolves to exact 7 canonical LORA_KEYS.
    m_llama, _ = _tiny_dense()
    assert lora_mod.discover_adaptable_dense_keys(m_llama) == lora_mod.LORA_KEYS

    # Muse Glimmer resolves to all 8 dense projections including self_attn.gate_proj.
    m_muse, _ = _tiny_muse_glimmer()
    muse_keys = lora_mod.discover_adaptable_dense_keys(m_muse)
    assert len(muse_keys) == 8
    assert muse_keys[:7] == lora_mod.LORA_KEYS
    assert muse_keys[7] == "self_attn.gate_proj"

    # MoE excludes SwitchLinear / SwitchGLU expert stacks, norms, embeddings, and fused private slots.
    m_moe = qwen3_moe.Model(
        qwen3_moe.ModelArgs(
            model_type="qwen3_moe",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            rms_norm_eps=1e-6,
            vocab_size=48,
            rope_theta=1e6,
            tie_word_embeddings=False,
            max_position_embeddings=256,
            norm_topk_prob=True,
        )
    )
    # Attach a synthetic private fused child slot to verify exclusion.
    m_moe.layers[0].self_attn["_qkv_fused"] = nn.Linear(32, 64, bias=False)
    moe_keys = lora_mod.discover_adaptable_dense_keys(m_moe)
    assert all("switch_mlp" not in k for k in moe_keys)
    assert all(not any(seg.startswith("_") for seg in k.split(".")) for k in moe_keys)
    assert "self_attn.q_proj" in moe_keys
    assert "lm_head" not in moe_keys

    # Hybrid Qwen3.5 GDN includes linear_attn dense projections.
    cfg_gdn = dict(
        model_type="qwen3_5",
        hidden_size=64,
        intermediate_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_hidden_layers=2,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=48,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        head_dim=16,
        rope_parameters={
            "type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 1e4,
            "partial_rotary_factor": 0.25,
        },
        full_attention_interval=2,
    )
    m_gdn, _ = build_model(cfg_gdn)
    gdn_keys = lora_mod.discover_adaptable_dense_keys(m_gdn)
    assert "linear_attn.out_proj" in gdn_keys
    assert "linear_attn.in_proj_qkv" in gdn_keys
    assert "self_attn.q_proj" in gdn_keys


def test_keys_all_refusals_in_train_and_rl(tmp_path, capsys):
    # SFT refuses mixing 'all' with other keys.
    assert sft_mod.normalize_sft_keys(("all",)) == ("all",)
    with pytest.raises(sft_mod.SFTConfigError, match="cannot be combined"):
        sft_mod.normalize_sft_keys(("all", "self_attn.q_proj"))

    # CLI gmlx train refuses mixed 'all'.
    capsys.readouterr()
    rc = train_cli.cmd_train(
        [
            "dummy.gguf",
            "--data",
            str(tmp_path),
            "--adapter-out",
            str(tmp_path / "a.gguf"),
            "--keys",
            "all,self_attn.q_proj",
        ]
    )
    assert rc == 2
    assert "cannot be combined" in capsys.readouterr().err

    # RL refuses mixing 'all' with other keys, and refuses --keys all with --adapter-type cvec.
    with pytest.raises(ValueError, match="cannot be combined"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(keys=("all", "self_attn.q_proj")))
    with pytest.raises(ValueError, match="--keys is not supported with --adapter-type cvec"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="cvec", keys=("all",)))


def test_keys_all_train_to_rl_stacked_roundtrip_and_fingerprint(tmp_path):
    # Simulate gmlx train --keys all -> gmlx rl --keys all --init-adapter ... --stack-init-adapter
    # on a Llama model with an extra Muse-style self_attn.gate_proj projection.
    def _muse_like_llama(seed: int = 0):
        m, args = _tiny_dense(seed=seed)
        for layer in m.layers:
            layer.self_attn.gate_proj = nn.Linear(32, 32, bias=False)
        mx.eval(m.parameters())
        return m, args

    m_sft, a_sft = _muse_like_llama(seed=0)
    discovered = lora_mod.discover_adaptable_dense_keys(m_sft)
    assert len(discovered) == 8
    assert "self_attn.gate_proj" in discovered

    # Adapt via keys=("all",) and export SFT GGUF adapter using base_names including attn_gate.
    n_sft = lora_mod.prepare_lora_student(
        m_sft, rank=2, scale=2.0, keys=("all",)
    )
    assert n_sft == 16  # 2 layers x 8 projections
    assert isinstance(m_sft.layers[0].self_attn.gate_proj, LoRALinear)

    # Round-trip on standard Llama with --keys all -> --init-adapter -> --stack-init-adapter.
    m_sft_l, a_sft_l = _tiny_dense(seed=0)
    n_sft_l = lora_mod.prepare_lora_student(
        m_sft_l, rank=2, scale=2.0, keys=("all",)
    )
    assert n_sft_l == 14
    sft_path = tmp_path / "sft_all.gguf"
    lora_mod.save_trained_adapter(
        m_sft_l, _cfg_dict(a_sft_l), base_arch="llama", out_path=str(sft_path), scale=2.0, rank=2
    )

    m_rl, a_rl = _tiny_dense(seed=0)
    logs: list[str] = []
    ckpt_dir = tmp_path / "all_ckpt"
    res = rl_mod.train_rl_model(
        m_rl,
        _SimpleTok(eos_id=99),
        _cfg_dict(a_rl),
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, t: float(t.sample_idx),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=1,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            keys=("all",),
            init_adapter=str(sft_path),
            stack_init_adapter=True,
            rank=2,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        log_fn=logs.append,
    )
    assert res["resolved_keys"] == lora_mod.LORA_KEYS
    assert any("--keys all resolved to 7 keys:" in ln for ln in logs)
    stacked_mods = [
        p for p, mod in m_rl.named_modules() if isinstance(mod, StackedLoRALinear)
    ]
    assert len(stacked_mods) == 14

    # Checkpoint fingerprint recorded exact resolved keys (not ["all"]), and resume with ignore_keys passes.
    state = json.loads((ckpt_dir / "last" / "state.json").read_text())
    assert state["fingerprint"]["keys"] == list(lora_mod.LORA_KEYS)
    pre_fp = dict(state["fingerprint"])
    pre_fp["keys"] = ["all"]
    rl_ckpt.check_ckpt_fingerprint(ckpt_dir, pre_fp, ignore_keys=("keys",))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        rl_ckpt.check_ckpt_fingerprint(ckpt_dir, pre_fp)


# ---------------------------------------------------------------------------
# Feature 5b: --metrics-out JSONL streaming
# ---------------------------------------------------------------------------


def test_metrics_out_truncate_resume_append_and_mismatch_protection(
    tmp_path, monkeypatch
):
    tok = _SimpleTok(eos_id=99)
    tr = [{"prompt": "a"}, {"prompt": "b"}]
    ev = [{"prompt": "e"}]
    metrics_file = tmp_path / "metrics.jsonl"
    ckpt_dir = tmp_path / "m_ckpt"

    # Pre-populate metrics_file with stale content; fresh run must truncate it.
    metrics_file.write_text('{"event": "stale"}\n')

    stop_flag = [False]
    orig_save_ckpt = rl_mod.save_rl_checkpoint

    def spy_save_ckpt(ckpt_d, mdl, opt_s, state_s, **kw):
        orig_save_ckpt(ckpt_d, mdl, opt_s, state_s, **kw)
        if int(state_s.get("next_step", 0)) >= 1:
            stop_flag[0] = True

    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", spy_save_ckpt)

    m1, a1 = _tiny_dense()
    rl_mod.train_rl_model(
        m1,
        tok,
        a1,
        prompts=tr,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            metrics_out=str(metrics_file),
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        should_stop=lambda: stop_flag[0],
    )
    rows1 = [json.loads(ln) for ln in metrics_file.read_text().splitlines()]
    assert all(r["event"] != "stale" for r in rows1)
    assert [r["event"] for r in rows1] == ["eval", "step", "eval"]
    assert [r["step"] for r in rows1] == [0, 0, 1]

    # Failed resume (fingerprint mismatch) must NOT truncate or alter metrics_file.
    raw_before_bad = metrics_file.read_text()
    m_bad, a_bad = _tiny_dense()
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        rl_mod.train_rl_model(
            m_bad,
            tok,
            a_bad,
            prompts=tr,
            reward_fn=lambda _m, t: float(t.sample_idx),
            config=rl_mod.RLConfig(
                steps=2,
                prompts_per_step=1,
                group_size=2,
                rollout_batch_size=2,
                max_completion_tokens=2,
                overlong_handling="keep",
                grad_checkpoint=False,
                rank=2,
                learning_rate=9e-2,
                eval_prompts=ev,
                eval_every=1,
                metrics_out=str(metrics_file),
                ckpt_dir=str(ckpt_dir),
                resume=True,
            ),
        )
    assert metrics_file.read_text() == raw_before_bad

    # Valid --resume appends step 1 and final eval step 2 without truncating earlier lines.
    m2, a2 = _tiny_dense()
    rl_mod.train_rl_model(
        m2,
        tok,
        a2,
        prompts=tr,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            metrics_out=str(metrics_file),
            ckpt_dir=str(ckpt_dir),
            resume=True,
        ),
    )
    rows2 = [json.loads(ln) for ln in metrics_file.read_text().splitlines()]
    assert len(rows2) == 5
    assert [(r["event"], r["step"]) for r in rows2] == [
        ("eval", 0),
        ("step", 0),
        ("eval", 1),
        ("step", 1),
        ("eval", 2),
    ]


def test_best_and_periodic_export_preserve_stacked_and_delta_only(tmp_path):
    tok = _SimpleTok(eos_id=99)
    tr = [{"prompt": "train"}]
    ev = [{"prompt": "eval", "meta": {"is_eval": True}}]

    # Build a rank-3 SFT init adapter.
    m_sft, a_sft = _tiny_dense(seed=10)
    lora_mod.prepare_lora_student(m_sft, rank=3, scale=1.0)
    for _k, v in tree_flatten(m_sft.trainable_parameters()):
        v[...] = mx.ones_like(v) * 0.05
    mx.eval(m_sft.parameters())
    init_path = tmp_path / "sft_init.gguf"
    lora_mod.save_trained_adapter(
        m_sft,
        _cfg_dict(a_sft),
        base_arch="llama",
        out_path=str(init_path),
    )

    # Case A: stacked merged export (default export_delta_only=False) -> rank = 3 + 2 = 5.
    best_merged = tmp_path / "best_merged.gguf"
    final_merged = tmp_path / "final_merged.gguf"
    scores_a = iter([0.1, 0.5, 0.9])
    m_a, a_a = _tiny_dense(seed=10)
    rl_mod.train_rl_model(
        m_a,
        tok,
        _cfg_dict(a_a),
        prompts=tr,
        reward_fn=lambda meta, traj: next(scores_a) if meta.get("is_eval") else float(traj.sample_idx),
        out_path=str(final_merged),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            init_adapter=str(init_path),
            stack_init_adapter=True,
            export_delta_only=False,
            eval_prompts=ev,
            eval_every=1,
            best_adapter_out=str(best_merged),
            save_adapter_every=1,
        ),
    )
    snap_merged = tmp_path / "final_merged.step0001.gguf"
    assert best_merged.is_file() and snap_merged.is_file()
    ad_bm = load_lora_adapter(str(best_merged), base_arch="llama")
    ad_sm = load_lora_adapter(str(snap_merged), base_arch="llama")
    assert all(p.a.shape[0] == 5 for p in ad_bm.modules.values())
    assert all(p.a.shape[0] == 5 for p in ad_sm.modules.values())

    # Case B: stacked export_delta_only=True -> rank = 2 (RL delta only).
    best_delta = tmp_path / "best_delta.gguf"
    final_delta = tmp_path / "final_delta.gguf"
    scores_b = iter([0.1, 0.5, 0.9])
    m_b, a_b = _tiny_dense(seed=10)
    rl_mod.train_rl_model(
        m_b,
        tok,
        _cfg_dict(a_b),
        prompts=tr,
        reward_fn=lambda meta, traj: next(scores_b) if meta.get("is_eval") else float(traj.sample_idx),
        out_path=str(final_delta),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            init_adapter=str(init_path),
            stack_init_adapter=True,
            export_delta_only=True,
            eval_prompts=ev,
            eval_every=1,
            best_adapter_out=str(best_delta),
            save_adapter_every=1,
        ),
    )
    snap_delta = tmp_path / "final_delta.step0001.gguf"
    assert best_delta.is_file() and snap_delta.is_file()
    ad_bd = load_lora_adapter(str(best_delta), base_arch="llama")
    ad_sd = load_lora_adapter(str(snap_delta), base_arch="llama")
    assert all(p.a.shape[0] == 2 for p in ad_bd.modules.values())
    assert all(p.a.shape[0] == 2 for p in ad_sd.modules.values())


def test_offline_dpo_best_adapter_out_end_to_end(tmp_path):
    tok = _SimpleTok(eos_id=99)
    pairs = [
        {"prompt": "p0", "chosen": "good answer", "rejected": "bad answer"},
        {"prompt": "p1", "chosen": "right path", "rejected": "wrong path"},
    ]
    eval_pairs = [
        {"prompt": "e0", "chosen": "good answer", "rejected": "bad answer"},
    ]
    best_path = tmp_path / "dpo_best.gguf"
    final_path = tmp_path / "dpo_final.gguf"
    metrics_path = tmp_path / "dpo_metrics.jsonl"

    m, a = _tiny_dense(seed=4)
    res = rl_mod.train_rl_model(
        m,
        tok,
        _cfg_dict(a),
        dpo_pairs=pairs,
        out_path=str(final_path),
        base_arch="llama",
        config=rl_mod.RLConfig(
            algo="dpo",
            steps=2,
            prompts_per_step=1,
            micro_batch=1,
            grad_checkpoint=False,
            rank=2,
            learning_rate=1e-2,
            eval_dpo_pairs=eval_pairs,
            eval_every=1,
            best_adapter_out=str(best_path),
            metrics_out=str(metrics_path),
            seed=4,
        ),
    )
    assert res["steps_completed"] == 2
    assert isinstance(res["best_eval_score"], list)
    assert len(res["best_eval_score"]) == 2
    assert res["best_eval_step"] in (0, 1, 2)
    assert best_path.is_file()
    assert final_path.is_file()
    assert len(load_lora_adapter(str(best_path), base_arch="llama").modules) == 2 * len(lora_mod.LORA_KEYS)
    m_rows = [json.loads(ln) for ln in metrics_path.read_text().splitlines()]
    assert [r["event"] for r in m_rows] == ["eval", "step", "eval", "step", "eval"]


def test_eval_only_cli_end_to_end_and_top_p_refusal(tmp_path, monkeypatch, capsys):
    tok = _WordTok(eos_id=2)

    class _CliStopModel(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, 8)
            self.vocab_size = vocab_size
            self.layers = []

        def __call__(self, x, cache=None):
            b, seq = x.shape
            body_v = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            body_v[40] = 10.0
            eos_v = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            eos_v[2] = 10.0
            is_body = mx.equal(x[:, -1], 40)[:, None, None]
            out = mx.where(is_body, mx.array(eos_v), mx.array(body_v))
            return mx.broadcast_to(out, (b, seq, self.vocab_size))

    m = _CliStopModel(len(tok._tokens))
    args = {
        "model_type": "llama",
        "hidden_size": 8,
        "num_hidden_layers": 0,
        "vocab_size": len(tok._tokens),
    }
    # Prompts file containing both train and eval split rows; --eval-only evaluates all rows.
    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text(
        "\n".join(
            [
                json.dumps({"id": "tr0", "prompt": "train only", "split": "train"}),
                json.dumps({"id": "ev0", "prompt": "eval one", "split": "eval"}),
                json.dumps({"id": "ev1", "prompt": "eval two", "split": "eval"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rfile = tmp_path / "reward_mod.py"
    rfile.write_text("def score(meta, traj):\n    return 1.0\n", encoding="utf-8")
    rollouts_path = tmp_path / "cli_rollouts.jsonl"
    rft_path = tmp_path / "cli_rft.jsonl"
    metrics_path = tmp_path / "cli_metrics.jsonl"

    # CLI must refuse --top-p != 1.0 in training mode before model load.
    rc_bad = rl_cli.cmd_rl(
        [
            "dummy.gguf",
            "--prompts",
            str(pfile),
            "--reward",
            f"{rfile}:score",
            "--adapter-out",
            str(tmp_path / "out.gguf"),
            "--no-ckpt",
            "--top-p",
            "0.9",
        ]
    )
    assert rc_bad == 2
    assert "--top-p" in capsys.readouterr().err

    # CLI --eval-only runs cleanly with --top-p 0.9 and no --adapter-out.
    from types import SimpleNamespace

    from gmlx.load import preflight as preflight_mod

    monkeypatch.setattr(rl_mod, "resolve_model_arg", lambda p: (str(p), None, None))
    monkeypatch.setattr(
        preflight_mod,
        "preflight",
        lambda _p, **_kw: SimpleNamespace(arch="llama", shards=[]),
    )
    monkeypatch.setattr(
        rl_mod,
        "_load_model_for_rl",
        lambda _resolved, _cfg, _stack: (
            m,
            _cfg_dict(args),
            tok,
            None,
            None,
            0.0,
            None,
        ),
    )
    rc = rl_cli.cmd_rl(
        [
            "dummy.gguf",
            "--eval-only",
            "--prompts",
            str(pfile),
            "--reward",
            f"{rfile}:score",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--max-completion-tokens",
            "3",
            "--rollouts-out",
            str(rollouts_path),
            "--rft-out",
            str(rft_path),
            "--metrics-out",
            str(metrics_path),
        ]
    )
    assert rc == 0
    r_rows = [json.loads(ln) for ln in rollouts_path.read_text().splitlines()]
    assert [r["prompt_id"] for r in r_rows] == ["tr0", "ev0", "ev1"]
    rft_rows = [json.loads(ln) for ln in rft_path.read_text().splitlines()]
    assert len(rft_rows) == 3
    m_rows = [json.loads(ln) for ln in metrics_path.read_text().splitlines()]
    assert len(m_rows) == 1 and m_rows[0]["event"] == "eval"

    # Also verify a prompts file containing ONLY split='eval' rows works (would fail in training).
    eval_only_file = tmp_path / "eval_only.jsonl"
    eval_only_file.write_text(
        json.dumps({"id": "only_ev", "prompt": "held out", "split": "eval"}) + "\n",
        encoding="utf-8",
    )
    rollouts2 = tmp_path / "cli_rollouts2.jsonl"
    rc2 = rl_cli.cmd_rl(
        [
            "dummy.gguf",
            "--eval-only",
            "--prompts",
            str(eval_only_file),
            "--reward",
            f"{rfile}:score",
            "--temperature",
            "0",
            "--max-completion-tokens",
            "3",
            "--rollouts-out",
            str(rollouts2),
        ]
    )
    assert rc2 == 0
    r2_rows = [json.loads(ln) for ln in rollouts2.read_text().splitlines()]
    assert [r["prompt_id"] for r in r2_rows] == ["only_ev"]


def test_train_lora_keys_all_on_muse_glimmer_and_idempotence(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from gmlx._vendor.mlx_lm.tuner import trainer as trainer_mod
    from gmlx.load import adapter as adapter_mod
    from gmlx.load import loader as loader_mod
    from gmlx.load import preflight as preflight_mod

    m, cfg = _tiny_muse_glimmer(seed=0, layers=2)
    tok = _WordTok(eos_id=2)
    data_dir = tmp_path / "sft_data"
    data_dir.mkdir()
    row = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        }
    )
    (data_dir / "train.jsonl").write_text(row + "\n" + row + "\n", encoding="utf-8")

    base_names = [
        f"blk.{i}.{s}.weight"
        for i in range(2)
        for s in (
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_gate",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        )
    ]

    monkeypatch.setattr(
        preflight_mod,
        "preflight",
        lambda _p, **_kw: SimpleNamespace(arch="muse-glimmer", shards=[]),
    )
    monkeypatch.setattr(loader_mod, "load_model", lambda _p, hf_source=None: (m, cfg, tok))
    monkeypatch.setattr(adapter_mod, "base_tensor_names", lambda _p: base_names)
    monkeypatch.setattr(trainer_mod, "train", lambda *_a, **_kw: None)

    out_path = tmp_path / "muse_sft.gguf"
    train_cli.train_lora(
        "dummy.gguf",
        str(data_dir),
        str(out_path),
        rank=2,
        scale=1.0,
        num_layers=2,
        keys=("all",),
        batch_size=1,
        iters=1,
        val_batches=0,
        grad_checkpoint=False,
    )
    out_log = capsys.readouterr().out
    assert "--keys all resolved to 8 keys" in out_log
    assert "self_attn.gate_proj" in out_log
    assert out_path.is_file()

    # Discovery must stay idempotent on an already-adapted model (never returns *.linear).
    assert lora_mod.discover_adaptable_dense_keys(m) == (
        *lora_mod.LORA_KEYS,
        "self_attn.gate_proj",
    )
    loaded = load_lora_adapter(str(out_path), base_arch="muse-glimmer")
    assert len(loaded.modules) == 16  # 8 projections x 2 layers


def test_shell_completion_includes_new_rl_flags():
    from gmlx.commands import completion as comp_mod

    rl_opts = {opt[0] for opt in comp_mod._verb_options("rl")}
    for flag in (
        "--prompt-order",
        "--stratify-key",
        "--epochs",
        "--best-adapter-out",
        "--save-adapter-every",
        "--eval-only",
        "--top-p",
        "--rollouts-out",
        "--rft-out",
        "--rft-min-reward",
        "--metrics-out",
    ):
        assert flag in rl_opts, f"shell completion missing {flag}"


# ---------------------------------------------------------------------------
# Carbon review regression & edge-case tests (Items 1, 3, 4, 5, 6, 7, 8, 9, 12)
# ---------------------------------------------------------------------------


def test_legacy_checkpoint_without_prompt_order_resumes_cleanly(tmp_path, monkeypatch):
    tok = _SimpleTok(eos_id=99)
    tr = [{"prompt": "a"}, {"prompt": "b"}]
    ev = [{"prompt": "e"}]
    ckpt_dir = tmp_path / "legacy_ckpt"

    stop_flag = [False]
    orig_save = rl_mod.save_rl_checkpoint

    def spy_save(ckpt_d, mdl, opt_s, state_s, **kw):
        orig_save(ckpt_d, mdl, opt_s, state_s, **kw)
        if int(state_s.get("next_step", 0)) >= 1:
            stop_flag[0] = True

    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", spy_save)

    m1, a1 = _tiny_dense()
    rl_mod.train_rl_model(
        m1,
        tok,
        a1,
        prompts=tr,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        should_stop=lambda: stop_flag[0],
    )
    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", orig_save)

    # Simulate a pre-branch checkpoint: remove prompt_order, stratify_key, best_eval_*.
    state_path = ckpt_dir / "last" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["fingerprint"].pop("prompt_order", None)
    state["fingerprint"].pop("stratify_key", None)
    state.pop("best_eval_score", None)
    state.pop("best_eval_step", None)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Resuming with default prompt_order='sequential' must succeed and recover best_eval_score.
    m2, a2 = _tiny_dense()
    res = rl_mod.train_rl_model(
        m2,
        tok,
        a2,
        prompts=tr,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            ckpt_dir=str(ckpt_dir),
            resume=True,
        ),
    )
    assert res["steps_completed"] == 2
    assert res["best_eval_score"] is not None

    # Resuming a legacy checkpoint with non-sequential prompt_order must still refuse.
    m3, a3 = _tiny_dense()
    with pytest.raises(ValueError, match="prompt_order"):
        rl_mod.train_rl_model(
            m3,
            tok,
            a3,
            prompts=tr,
            reward_fn=lambda _m, t: float(t.sample_idx),
            config=rl_mod.RLConfig(
                steps=2,
                prompts_per_step=1,
                prompt_order="shuffle",
                group_size=2,
                rollout_batch_size=2,
                max_completion_tokens=2,
                overlong_handling="keep",
                grad_checkpoint=False,
                rank=2,
                eval_prompts=ev,
                eval_every=1,
                ckpt_dir=str(ckpt_dir),
                resume=True,
            ),
        )


def test_rft_out_filtering_and_real_template_roundtrips():
    from pathlib import Path

    from transformers.utils.chat_template_utils import render_jinja_template

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"

    def _traj(**kw):
        defaults = dict(
            prompt_idx=0,
            sample_idx=0,
            prompt_id="p0",
            prompt_text="hi",
            prompt_ids=[1, 3],
            completion_ids=[4, 2],
            rollout_logprobs=[-0.5, -0.5],
            loss_mask=[True, True],
            text="final answer",
            thinking_text="",
            answer_text="final answer",
            finish_reason="stop",
            meta={},
            num_turns=1,
            turns=None,
        )
        defaults.update(kw)
        return RolloutTrajectory(**defaults)

    # Disallowed finish reasons, empty answers, thinking-only cutoffs, and unfinished multi-turn are filtered out.
    item = {"prompt": "solve 2+2"}
    for bad_reason in ("length", "episode_length", "env_error", "max_turns"):
        assert rl_mod._build_rft_messages(item, _traj(finish_reason=bad_reason)) is None
    assert rl_mod._build_rft_messages(item, _traj(text="   ", answer_text="   ")) is None
    assert (
        rl_mod._build_rft_messages(
            item, _traj(text="<think>still thinking", thinking_text="still thinking", answer_text="")
        )
        is None
    )
    bad_mt = _traj(
        num_turns=2,
        turns=[
            {
                "turn": 0,
                "text": "t0",
                "thinking_text": "",
                "answer_text": "t0",
                "finish_reason": "stop",
                "completion_tokens": 1,
                "reward": 0.0,
                "done": False,
                "observation": "obs",
                "observation_role": "tool",
            },
            {
                "turn": 1,
                "text": "t1",
                "thinking_text": "",
                "answer_text": "t1",
                "finish_reason": "stop",
                "completion_tokens": 1,
                "reward": 1.0,
                "done": False,
                "observation": None,
                "observation_role": None,
            },
        ],
    )
    assert rl_mod._build_rft_messages(item, bad_mt) is None

    # Clean multi-turn coerces observation_role='tool' -> 'user'.
    good_mt = _traj(
        num_turns=2,
        turns=[
            {
                "turn": 0,
                "text": "step 1",
                "thinking_text": "",
                "answer_text": "step 1",
                "finish_reason": "stop",
                "completion_tokens": 2,
                "reward": 0.0,
                "done": False,
                "observation": "tool output",
                "observation_role": "tool",
            },
            {
                "turn": 1,
                "text": "4",
                "thinking_text": "",
                "answer_text": "4",
                "finish_reason": "stop",
                "completion_tokens": 1,
                "reward": 1.0,
                "done": True,
                "observation": None,
                "observation_role": None,
            },
        ],
    )
    mt_row = rl_mod._build_rft_messages(item, good_mt)
    assert mt_row is not None
    assert [m["role"] for m in mt_row["messages"]] == ["user", "assistant", "user", "assistant"]

    # Round-trip through TemplatedChatDataset(..., mask_prompt=True) on k2_horizon, gptoss, gemma4.
    class _RealJinjaTok:
        def __init__(self, tmpl: str):
            self._tokenizer = self
            self.chat_template = tmpl
            self.bos_token = ""
            self.eos_token = ""
            self.eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids = [3 + (ord(c) % 80) for c in text]
            return ([1] + ids) if add_special_tokens else ids

        def apply_chat_template(
            self, messages, tokenize: bool = False, add_generation_prompt: bool = False, **kw
        ):
            txt = render_jinja_template(
                [messages],
                chat_template=self.chat_template,
                add_generation_prompt=add_generation_prompt,
                bos_token="",
                eos_token="",
                **kw,
            )[0][0]
            return self.encode(txt) if tokenize else txt

    # 1. K2 Horizon: requires thinking field on assistant even when thinking_text == "".
    k2_tmpl = (fixtures / "k2_horizon_template.jinja").read_text(encoding="utf-8")
    k2_row = rl_mod._build_rft_messages(item, _traj(), chat_template=k2_tmpl)
    assert k2_row is not None
    assert k2_row["messages"][-1]["reasoning_content"] == ""
    ds_k2 = sft_mod.TemplatedChatDataset([k2_row], _RealJinjaTok(k2_tmpl), mask_prompt=True)
    toks_k2, off_k2 = ds_k2.process(k2_row)
    assert 0 < off_k2 < len(toks_k2)

    # 2. GPT-OSS: populates 'thinking' (not 'reasoning_content') so CoT survives rendering.
    gpt_tmpl = (fixtures / "gptoss_template.jinja").read_text(encoding="utf-8")
    gpt_traj = _traj(
        text="raw", thinking_text="check 2+2=4", answer_text="4"
    )
    gpt_row = rl_mod._build_rft_messages(item, gpt_traj, chat_template=gpt_tmpl)
    assert gpt_row is not None
    assert gpt_row["messages"][-1]["thinking"] == "check 2+2=4"
    assert "reasoning_content" not in gpt_row["messages"][-1]
    gpt_tok = _RealJinjaTok(gpt_tmpl)
    rendered_gpt = gpt_tok.apply_chat_template(gpt_row["messages"], tokenize=False)
    assert "check 2+2=4" in rendered_gpt
    ds_gpt = sft_mod.TemplatedChatDataset([gpt_row], gpt_tok, mask_prompt=True)
    toks_gpt, off_gpt = ds_gpt.process(gpt_row)
    assert 0 < off_gpt < len(toks_gpt)

    # 2b. GPT-OSS with empty thinking_text and raw channel tags in text must use clean answer_text.
    gpt_plain = _traj(
        text="<|channel|>final<|message|>4",
        thinking_text="",
        answer_text="4",
    )
    gpt_plain_row = rl_mod._build_rft_messages(item, gpt_plain, chat_template=gpt_tmpl)
    assert gpt_plain_row is not None
    assert gpt_plain_row["messages"][-1] == {"role": "assistant", "content": "4"}
    assert "<|channel|>" not in gpt_plain_row["messages"][-1]["content"]
    ds_gpt_plain = sft_mod.TemplatedChatDataset([gpt_plain_row], gpt_tok, mask_prompt=True)
    toks_gp, off_gp = ds_gpt_plain.process(gpt_plain_row)
    assert 0 < off_gp < len(toks_gp)

    # 2c. Answerless tag-only completions (text="</think>", answer_text="") are excluded.
    assert (
        rl_mod._build_rft_messages(
            item, _traj(text="</think>", thinking_text="", answer_text="")
        )
        is None
    )

    # 3. Gemma 4: renders cleanly through TemplatedChatDataset(..., mask_prompt=True).
    g4_tmpl = (fixtures / "gemma4_template.jinja").read_text(encoding="utf-8")
    g4_row = rl_mod._build_rft_messages(item, gpt_traj, chat_template=g4_tmpl)
    assert g4_row is not None
    ds_g4 = sft_mod.TemplatedChatDataset([g4_row], _RealJinjaTok(g4_tmpl), mask_prompt=True)
    toks_g4, off_g4 = ds_g4.process(g4_row)
    assert 0 < off_g4 < len(toks_g4)


def test_keys_all_vera_tinylora_indexer_planar_int8_and_loader_fused():
    from gmlx.load.modules import LoRAKQuantLinear
    from gmlx.load.planar_int8 import KQuantInt8Linear
    from gmlx.tune.tiny_lora import prepare_tinylora_student, prepare_vera_student

    # 1. Idempotence across VeRALinear, TinyLoRALinear, and LoRAKQuantLinear.
    m_v, _ = _tiny_dense(seed=0)
    prepare_vera_student(m_v, rank=2, keys=("all",))
    assert lora_mod.discover_adaptable_dense_keys(m_v) == lora_mod.LORA_KEYS

    m_t, _ = _tiny_dense(seed=0)
    prepare_tinylora_student(m_t, rank=2, keys=("all",))
    assert lora_mod.discover_adaptable_dense_keys(m_t) == lora_mod.LORA_KEYS

    m_lk, _ = _tiny_dense(seed=0)
    layer0 = m_lk.model.layers[0]
    q_orig = layer0.self_attn.q_proj
    layer0.self_attn.q_proj = LoRAKQuantLinear(
        q_orig,
        mx.zeros((2, q_orig.weight.shape[1]), dtype=mx.float32),
        mx.zeros((q_orig.weight.shape[0], 2), dtype=mx.float32),
        1.0,
    )
    assert lora_mod.discover_adaptable_dense_keys(m_lk) == lora_mod.LORA_KEYS

    # 2. Sparse-attention indexer.* projections are excluded.
    class _IndexerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_b = nn.Linear(16, 16, bias=False)
            self.wk = nn.Linear(16, 16, bias=False)
            self.weights_proj = nn.Linear(16, 4, bias=False)

    class _IdxAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.o_proj = nn.Linear(16, 16, bias=False)
            self.indexer = _IndexerBlock()

    class _IdxLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _IdxAttn()

    class _IdxModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_IdxLayer()]

    assert lora_mod.discover_adaptable_dense_keys(_IdxModel()) == (
        "self_attn.q_proj",
        "self_attn.o_proj",
    )

    # 3. Planar INT8 (KQuantInt8Linear) + float MoE router refuses rather than adapting only mlp.gate.
    class _FakeInt8(KQuantInt8Linear):
        def __init__(self):
            nn.Module.__init__(self)

    class _Int8Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(16, 4, bias=False)

    class _Int8Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _FakeInt8()

    class _Int8Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Int8Attn()
            self.mlp = _Int8Mlp()

    class _Int8Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_Int8Layer()]

    with pytest.raises(ValueError, match="Planar INT8"):
        lora_mod.discover_adaptable_dense_keys(_Int8Model())

    # 3b. Planar INT8 with non-mlp.gate float router (router.proj) or GDN float gate is also refused.
    class _HybridInt8Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Int8Attn()
            self.router = nn.Sequential()
            self.router.proj = nn.Linear(16, 4, bias=False)
            self.linear_attn = nn.Sequential()
            self.linear_attn.in_proj_a = nn.Linear(16, 4, bias=False)

    class _HybridInt8Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_HybridInt8Layer()]

    with pytest.raises(ValueError, match="Planar INT8"):
        lora_mod.discover_adaptable_dense_keys(_HybridInt8Model())

    # 4. Unexportable loader-fused dense paths are filtered out when base_arch + base_names are given.
    m_f, _ = _tiny_dense(seed=0, layers=1)
    m_f.model.layers[0].mlp.input_linear = nn.Linear(32, 128, bias=False)
    assert "mlp.input_linear" in lora_mod.discover_adaptable_dense_keys(m_f)
    llama_base_names = [
        f"blk.0.{s}.weight"
        for s in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    ]
    filtered = lora_mod.discover_adaptable_dense_keys(
        m_f, base_arch="llama", base_names=llama_base_names
    )
    assert filtered == lora_mod.LORA_KEYS
    assert "mlp.input_linear" not in filtered


def test_prepare_student_clears_fused_wire_and_router_caches():
    from gmlx.tune.tiny_lora import prepare_tinylora_student, prepare_vera_student

    for prep_fn in (
        lambda m: lora_mod.prepare_lora_student(m, rank=2, keys=("all",)),
        lambda m: prepare_vera_student(m, rank=2, keys=("all",)),
        lambda m: prepare_tinylora_student(m, rank=2, keys=("all",)),
    ):
        m, _ = _tiny_dense(seed=0, layers=1)
        attn = m.model.layers[0].self_attn
        mlp = m.model.layers[0].mlp
        object.__setattr__(attn, "_kq_wqkv", mx.zeros((4, 4)))
        object.__setattr__(mlp, "_kq_router_cat", mx.zeros((4, 4)))
        object.__setattr__(mlp, "_kq_router_cat16", mx.zeros((4, 4)))
        object.__setattr__(mlp, "_gdn_zba_weight", mx.zeros((4, 4)))
        prep_fn(m)
        assert vars(attn).get("_kq_wqkv") is None
        assert vars(mlp).get("_kq_router_cat") is None
        assert vars(mlp).get("_kq_router_cat16") is None
        assert vars(mlp).get("_gdn_zba_weight") is None


def test_path_collisions_periodic_case_insensitive_and_base_arch_none(tmp_path):
    # 1. --save-adapter-every snapshot colliding with --init-adapter or --best-adapter-out.
    out = str(tmp_path / "run.gguf")
    snap2 = str(tmp_path / "run.step0002.gguf")
    with pytest.raises(ValueError, match="step 2.*--init-adapter"):
        rl_mod._check_adapter_out_paths(
            out,
            init_adapter=snap2,
            save_adapter_every=2,
            eff_steps=5,
        )
    with pytest.raises(ValueError, match="step 2.*--best-adapter-out"):
        rl_mod._check_adapter_out_paths(
            out,
            best_adapter_out=snap2,
            save_adapter_every=2,
            eff_steps=5,
        )
    # Step 4 is NOT < eff_steps=4, so run.step0004.gguf is never written and must not false-collide.
    rl_mod._check_adapter_out_paths(
        out,
        best_adapter_out=str(tmp_path / "run.step0004.gguf"),
        save_adapter_every=2,
        eff_steps=4,
    )
    # 1b. Symlink --init-adapter latest.gguf -> run.step0025.gguf must collide when save_adapter_every=25.
    snap25 = tmp_path / "run.step0025.gguf"
    snap25.write_bytes(b"placeholder")
    sym_init = tmp_path / "latest.gguf"
    sym_init.symlink_to(snap25)
    with pytest.raises(ValueError, match="step 25.*--init-adapter"):
        rl_mod._check_adapter_out_paths(
            out,
            init_adapter=str(sym_init),
            save_adapter_every=25,
            eff_steps=50,
        )

    # 2. Case-only collision on non-existent files on case-insensitive filesystems (APFS).
    if rl_mod._dir_is_case_insensitive(str(tmp_path)):
        with pytest.raises(ValueError, match="collide"):
            rl_mod._check_adapter_out_paths(
                str(tmp_path / "Best.gguf"),
                best_adapter_out=str(tmp_path / "best.gguf"),
            )

    # 3. base_arch=None refuses export paths instead of silently doing a no-op.
    tok = _SimpleTok(eos_id=99)
    m, a = _tiny_dense()
    with pytest.raises(ValueError, match="base_arch is required"):
        rl_mod.train_rl_model(
            m,
            tok,
            a,
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _m, _t: 1.0,
            out_path=str(tmp_path / "out.gguf"),
            base_arch=None,
            config=rl_mod.RLConfig(
                steps=1, prompts_per_step=1, group_size=2, grad_checkpoint=False
            ),
        )
    with pytest.raises(ValueError, match="base_arch is required"):
        rl_mod.train_rl_model(
            m,
            tok,
            a,
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _m, _t: 1.0,
            out_path=None,
            base_arch=None,
            config=rl_mod.RLConfig(
                steps=1,
                prompts_per_step=1,
                group_size=2,
                grad_checkpoint=False,
                eval_prompts=[{"prompt": "e"}],
                best_adapter_out=str(tmp_path / "best.gguf"),
            ),
        )


def test_step0_stop_eval_only_stop_and_missing_best_resume_warning(tmp_path, monkeypatch):
    tok = _SimpleTok(eos_id=99)
    tr = [{"prompt": "train"}]
    ev = [{"prompt": "eval", "meta": {"is_eval": True}}]

    # 1. Ctrl-C during step-0 eval must NOT write untrained --best-adapter-out or eval metric.
    stop0 = [False]
    best_step0 = tmp_path / "step0_best.gguf"
    metrics_step0 = tmp_path / "step0_metrics.jsonl"

    def reward_stop_at_step0(meta, _traj):
        if meta.get("is_eval"):
            stop0[0] = True
        return 1.0

    m0, a0 = _tiny_dense()
    r0 = rl_mod.train_rl_model(
        m0,
        tok,
        _cfg_dict(a0),
        prompts=tr,
        reward_fn=reward_stop_at_step0,
        out_path=str(tmp_path / "final0.gguf"),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            best_adapter_out=str(best_step0),
            metrics_out=str(metrics_step0),
        ),
        should_stop=lambda: stop0[0],
    )
    assert r0["stopped_early"] is True
    assert r0["steps_completed"] == 0
    assert not best_step0.exists()
    assert metrics_step0.read_text(encoding="utf-8") == ""

    # 2. eval_rl_model checks should_stop after scoring and writes no output files.
    stop_ev = [False]
    ro_stop = tmp_path / "stop_rollouts.jsonl"
    rft_stop = tmp_path / "stop_rft.jsonl"
    met_stop = tmp_path / "stop_metrics.jsonl"

    def reward_interrupt(_meta, _traj):
        stop_ev[0] = True
        return 1.0

    m_ev, a_ev = _tiny_dense()
    res_stop = rl_mod.eval_rl_model(
        m_ev,
        tok,
        _cfg_dict(a_ev),
        prompts=[{"prompt": "hi"}],
        reward_fn=reward_interrupt,
        config=rl_mod.RLConfig(
            eval_only=True,
            temperature=0.0,
            max_completion_tokens=2,
            rollouts_out=str(ro_stop),
            rft_out=str(rft_stop),
            metrics_out=str(met_stop),
        ),
        should_stop=lambda: stop_ev[0],
    )
    assert res_stop["stopped_early"] is True
    assert not ro_stop.exists()
    assert not rft_stop.exists()
    assert not met_stop.exists()

    # 3. Resuming with newly added --best-adapter-out whose file does not exist yet logs a warning.
    ckpt_dir = tmp_path / "warn_ckpt"
    stop_w = [False]
    orig_save = rl_mod.save_rl_checkpoint

    def spy_save(ckpt_d, mdl, opt_s, state_s, **kw):
        orig_save(ckpt_d, mdl, opt_s, state_s, **kw)
        if int(state_s.get("next_step", 0)) >= 1:
            stop_w[0] = True

    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", spy_save)
    m_w1, a_w1 = _tiny_dense()
    rl_mod.train_rl_model(
        m_w1,
        tok,
        _cfg_dict(a_w1),
        prompts=tr,
        reward_fn=lambda meta, t: 0.9 if meta.get("is_eval") else float(t.sample_idx),
        out_path=str(tmp_path / "w_final.gguf"),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        should_stop=lambda: stop_w[0],
    )
    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", orig_save)

    warn_logs: list[str] = []
    missing_best = tmp_path / "newly_added_best.gguf"
    m_w2, a_w2 = _tiny_dense()
    rl_mod.train_rl_model(
        m_w2,
        tok,
        _cfg_dict(a_w2),
        prompts=tr,
        reward_fn=lambda meta, t: 0.5 if meta.get("is_eval") else float(t.sample_idx),
        out_path=str(tmp_path / "w_final.gguf"),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            best_adapter_out=str(missing_best),
            ckpt_dir=str(ckpt_dir),
            resume=True,
        ),
        log_fn=warn_logs.append,
    )
    assert any("does not exist yet" in line and "best eval score" in line for line in warn_logs)
    assert not missing_best.exists()


def test_stratify_value_normalization():
    from gmlx.tune.rl_reward import resolve_stratify_value

    assert resolve_stratify_value({"k": "math"}, "k", row_idx=0) == resolve_stratify_value(
        {"k": "  math  "}, "k", row_idx=1
    )
    assert resolve_stratify_value({"k": -0.0}, "k", row_idx=0) == resolve_stratify_value(
        {"k": 0.0}, "k", row_idx=1
    )
    assert resolve_stratify_value({"k": 0}, "k", row_idx=0) == resolve_stratify_value(
        {"k": -0.0}, "k", row_idx=1
    )
    assert resolve_stratify_value({"k": 1}, "k", row_idx=0) == resolve_stratify_value(
        {"k": 1.0}, "k", row_idx=1
    )
    assert resolve_stratify_value({"k": True}, "k", row_idx=0) != resolve_stratify_value(
        {"k": "true"}, "k", row_idx=1
    )
    assert resolve_stratify_value({"k": 1}, "k", row_idx=0) != resolve_stratify_value(
        {"k": "1"}, "k", row_idx=1
    )


def test_metrics_out_resume_prunes_crash_tail_and_truncated_line(tmp_path, monkeypatch):
    tok = _SimpleTok(eos_id=99)
    tr = [{"prompt": "a"}, {"prompt": "b"}]
    ev = [{"prompt": "e"}]
    metrics_file = tmp_path / "crash_metrics.jsonl"
    ckpt_dir = tmp_path / "crash_ckpt"

    stop_flag = [False]
    orig_save = rl_mod.save_rl_checkpoint

    def spy_save(ckpt_d, mdl, opt_s, state_s, **kw):
        orig_save(ckpt_d, mdl, opt_s, state_s, **kw)
        if int(state_s.get("next_step", 0)) >= 1:
            stop_flag[0] = True

    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", spy_save)

    m1, a1 = _tiny_dense()
    rl_mod.train_rl_model(
        m1,
        tok,
        a1,
        prompts=tr,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            metrics_out=str(metrics_file),
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        should_stop=lambda: stop_flag[0],
    )
    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", orig_save)

    # Simulate an uncheckpointed crash tail + truncated final JSON line after checkpoint step 1.
    with open(metrics_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "step", "step": 1, "stale_tail": True}) + "\n")
        fh.write(json.dumps({"event": "eval", "step": 2, "stale_tail": True}) + "\n")
        fh.write('{"event": "step", "step": 2, "truncated')

    m2, a2 = _tiny_dense()
    rl_mod.train_rl_model(
        m2,
        tok,
        a2,
        prompts=tr,
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=ev,
            eval_every=1,
            metrics_out=str(metrics_file),
            ckpt_dir=str(ckpt_dir),
            resume=True,
        ),
    )
    rows = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert all("stale_tail" not in r for r in rows)
    assert [(r["event"], r["step"]) for r in rows] == [
        ("eval", 0),
        ("step", 0),
        ("eval", 1),
        ("step", 1),
        ("eval", 2),
    ]


def test_eval_rl_auto_promotes_defaulted_config_but_refuses_explicit_training_fields():
    tok = _WordTok(eos_id=2)
    m, args = _tiny_dense(seed=0, vocab=len(tok._tokens))
    prompts = [{"id": "q1", "prompt": "hi"}]

    # Auto-promotion of RLConfig(temperature=0.0) without eval_only=True must succeed
    # (defaulted grad_clip=1.0, group_size=8, adapter_type='lora' reset cleanly).
    res = rl_mod.eval_rl_model(
        m,
        tok,
        _cfg_dict(args),
        prompts=prompts,
        reward_fn=lambda _meta, _t: 1.0,
        config=rl_mod.RLConfig(temperature=0.0, max_completion_tokens=2),
    )
    assert res["summary"]["group_size"] == 1
    assert res["summary"]["n_trajectories"] == 1

    # Auto-promotion of RLConfig(algo='es', stream_experts=True) resets defaulted adapter_type='tinylora'.
    promoted_es = rl_mod._promote_eval_only_config(
        rl_mod.RLConfig(algo="es", stream_experts=True, temperature=0.0)
    )
    assert promoted_es.eval_only is True
    assert promoted_es.adapter_type == "lora"
    assert promoted_es.grad_clip is None
    assert promoted_es.stream_experts is True
    rl_mod.validate_rl_config(promoted_es)

    # Explicitly passed training-only fields (grad_clip=0.5, adapter_type='cvec') must still be refused.
    with pytest.raises(ValueError, match="--grad-clip"):
        rl_mod.eval_rl_model(
            m,
            tok,
            _cfg_dict(args),
            prompts=prompts,
            reward_fn=lambda _meta, _t: 1.0,
            config=rl_mod.RLConfig(grad_clip=0.5, temperature=0.0),
        )
    with pytest.raises(ValueError, match="--adapter-type"):
        rl_mod.eval_rl_model(
            m,
            tok,
            _cfg_dict(args),
            prompts=prompts,
            reward_fn=lambda _meta, _t: 1.0,
            config=rl_mod.RLConfig(adapter_type="cvec", temperature=0.0),
        )


def test_base_names_none_keys_all_filters_and_adapter_refusals_pre_step0(tmp_path):
    tok = _SimpleTok(eos_id=99)

    # 1. Under --keys all with base_names=None and base_arch='llama', an unexportable
    # loader-fused projection (mlp.input_linear) is filtered out via gguf-py fallback
    # so training and adapter export succeed cleanly.
    m_all, a_all = _tiny_dense(seed=0, layers=1)
    m_all.model.layers[0].mlp.input_linear = nn.Linear(32, 128, bias=False)
    out_ok = tmp_path / "filtered_ok.gguf"
    res = rl_mod.train_rl_model(
        m_all,
        tok,
        _cfg_dict(a_all),
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, t: float(t.sample_idx),
        out_path=str(out_ok),
        base_arch="llama",
        base_names=None,
        config=rl_mod.RLConfig(
            steps=1,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            keys=("all",),
        ),
    )
    assert res["resolved_keys"] == lora_mod.LORA_KEYS
    assert out_ok.is_file()

    # 2. Explicit unexportable key with base_names=None must be refused pre-step-0
    # before any reward_fn rollout runs.
    m_bad, a_bad = _tiny_dense(seed=0, layers=1)
    m_bad.model.layers[0].mlp.input_linear = nn.Linear(32, 128, bias=False)
    reward_called = [0]

    def fail_if_called(_m, _t):
        reward_called[0] += 1
        return 1.0

    with pytest.raises(ValueError, match="a GGUF adapter cannot hold"):
        rl_mod.train_rl_model(
            m_bad,
            tok,
            _cfg_dict(a_bad),
            prompts=[{"prompt": "hi"}],
            reward_fn=fail_if_called,
            out_path=str(tmp_path / "should_not_exist.gguf"),
            base_arch="llama",
            base_names=None,
            config=rl_mod.RLConfig(
                steps=1,
                prompts_per_step=1,
                group_size=2,
                rollout_batch_size=2,
                max_completion_tokens=2,
                overlong_handling="keep",
                grad_checkpoint=False,
                rank=2,
                keys=("self_attn.q_proj", "mlp.input_linear"),
            ),
        )
    assert reward_called[0] == 0


def test_eval_only_refuses_remaining_training_flags_and_ckpt_cli(tmp_path, capsys):
    for kwargs in (
        {"ckpt_dir": str(tmp_path / "ck")},
        {"warmup": 0.1},
        {"eval_every": 10},
        {"save_every": 10},
        {"grad_checkpoint": False},
        {"strict_gap_guard": True},
    ):
        with pytest.raises(ValueError, match="--eval-only"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(eval_only=True, **kwargs))

    pfile = tmp_path / "p.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    rfile = tmp_path / "r.py"
    rfile.write_text("def score(m, t):\n    return 1.0\n", encoding="utf-8")

    for bad_flag, extra in (
        ("--ckpt-dir", ["--ckpt-dir", str(tmp_path / "ck")]),
        ("--no-ckpt", ["--no-ckpt"]),
        ("--warmup", ["--warmup", "0.1"]),
        ("--eval-every", ["--eval-every", "5"]),
        ("--save-every", ["--save-every", "5"]),
        ("--no-grad-checkpoint", ["--no-grad-checkpoint"]),
        ("--strict-gap-guard", ["--strict-gap-guard"]),
    ):
        capsys.readouterr()
        rc = rl_cli.cmd_rl(
            [
                "dummy.gguf",
                "--eval-only",
                "--prompts",
                str(pfile),
                "--reward",
                f"{rfile}:score",
                *extra,
            ]
        )
        assert rc == 2, f"expected rc=2 for {bad_flag}"
        assert bad_flag in capsys.readouterr().err


def test_eval_rl_model_preserves_preinstalled_slot0_and_cleans_partial_failure(
    tmp_path, monkeypatch
):
    from gmlx.load import adapter as adapter_mod
    from gmlx.load import modules as load_modules

    tok = _WordTok(eos_id=2)
    prompts = [{"id": "q1", "prompt": "alpha"}]

    def _make_adapter(path, val: float) -> str:
        m_a, a_a = _tiny_dense(seed=0, vocab=len(tok._tokens))
        lora_mod.prepare_lora_student(m_a, rank=2, scale=4.0, keys=lora_mod.LORA_KEYS)
        rng = np.random.default_rng(int(val * 100))
        for _k, mod in m_a.named_modules():
            if hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
                mod.lora_a = mx.array(
                    rng.normal(0.0, val, mod.lora_a.shape).astype(np.float32)
                )
                mod.lora_b = mx.array(
                    rng.normal(0.0, val, mod.lora_b.shape).astype(np.float32)
                )
        mx.eval(m_a.trainable_parameters())
        lora_mod.save_trained_adapter(
            m_a, _cfg_dict(a_a), base_arch="llama", out_path=str(path), scale=4.0, rank=2
        )
        return str(path)

    ad0 = _make_adapter(tmp_path / "slot0.gguf", 1.2)
    ad1 = _make_adapter(tmp_path / "eval_slot.gguf", 2.5)

    # Install caller's slot-0 adapter onto model beforehand.
    m, args = _tiny_dense(seed=0, vocab=len(tok._tokens))
    adapter_mod.apply_gguf_adapter(m, _cfg_dict(args), ad0, base_arch="llama", slot=0)
    assert adapter_mod.next_free_lora_slot(m) == 1

    probe_ids = mx.array([[1, 5, 9, 11]], dtype=mx.int32)
    logits_slot0_before = np.array(m(probe_ids), copy=True)

    # 1. Successful eval_rl_model with init_adapter installs into slot 1 and detaches only slot 1.
    rl_mod.eval_rl_model(
        m,
        tok,
        _cfg_dict(args),
        prompts=prompts,
        reward_fn=lambda _meta, _t: 1.0,
        base_arch="llama",
        config=rl_mod.RLConfig(
            eval_only=True,
            init_adapter=ad1,
            temperature=0.0,
            max_completion_tokens=2,
            rollout_batch_size=1,
            seed=0,
        ),
    )
    assert adapter_mod.next_free_lora_slot(m) == 1
    logits_slot0_after = np.array(m(probe_ids), copy=True)
    np.testing.assert_allclose(logits_slot0_after, logits_slot0_before, atol=1e-6)

    # 2. If apply_gguf_adapter stamps slot 1 partway and raises, finally cleans up slot 1
    #    while leaving slot 0 intact.
    orig_apply = adapter_mod.apply_gguf_adapter

    def flaky_apply(raw_model, config, adapter_gguf, *, base_arch=None, slot=0, strength=1.0):
        orig_apply(raw_model, config, adapter_gguf, base_arch=base_arch, slot=slot, strength=strength)
        raise RuntimeError("simulated partial install failure")

    monkeypatch.setattr(adapter_mod, "apply_gguf_adapter", flaky_apply)
    with pytest.raises(RuntimeError, match="simulated partial install failure"):
        rl_mod.eval_rl_model(
            m,
            tok,
            _cfg_dict(args),
            prompts=prompts,
            reward_fn=lambda _meta, _t: 1.0,
            base_arch="llama",
            config=rl_mod.RLConfig(
                eval_only=True,
                init_adapter=ad1,
                temperature=0.0,
                max_completion_tokens=2,
                rollout_batch_size=1,
                seed=0,
            ),
        )
    assert adapter_mod.next_free_lora_slot(m) == 1
    for _p, mod in m.named_modules():
        if isinstance(mod, load_modules.LoRAKQuantLinear):
            assert mod.slots == (0,)
    np.testing.assert_allclose(np.array(m(probe_ids)), logits_slot0_before, atol=1e-6)


def test_review2_polish_edge_cases(tmp_path):
    # 1. _dir_is_case_insensitive skips dangling symlinks instead of short-circuiting.
    d = tmp_path / "sym_dir"
    d.mkdir()
    (d / "BrokenLink").symlink_to(tmp_path / "nonexistent_target")
    (d / "RealFile.txt").write_text("ok", encoding="utf-8")
    assert rl_mod._dir_is_case_insensitive(str(d)) == rl_mod._dir_is_case_insensitive(
        str(tmp_path)
    )

    # 2. _prune_metrics_jsonl_tail does not mistake bool step values (True/False) for ints 1/0.
    m_path = tmp_path / "bool_step.jsonl"
    m_path.write_text(
        "\n".join(
            [
                json.dumps({"event": "eval", "step": 0}),
                json.dumps({"event": "step", "step": True}),
                json.dumps({"event": "eval", "step": False}),
                json.dumps({"event": "step", "step": 0}),
                json.dumps({"event": "step", "step": 1}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rl_mod._prune_metrics_jsonl_tail(m_path, start_step=1, saved_eval_steps={0})
    kept = [json.loads(ln) for ln in m_path.read_text(encoding="utf-8").splitlines()]
    # Only the genuine int step=1 tail row was dropped; bool-step rows are not treated as ints.
    assert any(r["step"] is True for r in kept)
    assert any(r["step"] is False for r in kept)
    assert not any(r["event"] == "step" and type(r["step"]) is int and r["step"] == 1 for r in kept)

    # 3. _dispatch_eval checks should_stop() and pops interrupted eval even without
    #    best_adapter_out or metrics_out.
    tok = _SimpleTok(eos_id=99)
    stop_flag = [False]

    def stop_during_step0_eval(meta, _traj):
        if meta.get("is_eval"):
            stop_flag[0] = True
        return 1.0

    m0, a0 = _tiny_dense()
    res0 = rl_mod.train_rl_model(
        m0,
        tok,
        _cfg_dict(a0),
        prompts=[{"prompt": "tr"}],
        reward_fn=stop_during_step0_eval,
        config=rl_mod.RLConfig(
            steps=2,
            prompts_per_step=1,
            group_size=2,
            rollout_batch_size=2,
            max_completion_tokens=2,
            overlong_handling="keep",
            grad_checkpoint=False,
            rank=2,
            eval_prompts=[{"prompt": "ev", "meta": {"is_eval": True}}],
            eval_every=1,
        ),
        should_stop=lambda: stop_flag[0],
    )
    assert res0["stopped_early"] is True
    assert res0["steps_completed"] == 0
    assert res0["eval_metrics"] == []

    # 4. Multi-turn env_error sets turns[-1]["done"] = False in --rollouts-out.
    mt_tok = _WordTok(eos_id=2)

    class _TwoTokStop(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, 8)
            self.vocab_size = vocab_size
            self.layers = []

        def __call__(self, x, cache=None):
            b, seq = x.shape
            body = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            body[40] = 10.0
            eos = np.full((self.vocab_size,), -10.0, dtype=np.float32)
            eos[2] = 10.0
            is_b = mx.equal(x[:, -1], 40)[:, None, None]
            return mx.broadcast_to(
                mx.where(is_b, mx.array(eos), mx.array(body)),
                (b, seq, self.vocab_size),
            )

    def failing_env(_items):
        raise RuntimeError("env exploded")

    ro_err = tmp_path / "env_err_rollouts.jsonl"
    m_mt = _TwoTokStop(len(mt_tok._tokens))
    mt_cfg = {
        "model_type": "llama",
        "hidden_size": 8,
        "num_hidden_layers": 0,
        "vocab_size": len(mt_tok._tokens),
    }
    rl_mod.eval_rl_model(
        m_mt,
        mt_tok,
        mt_cfg,
        prompts=[{"id": "e0", "prompt": "go"}],
        env_step_fn=failing_env,
        config=rl_mod.RLConfig(
            eval_only=True,
            temperature=0.0,
            max_turns=2,
            max_completion_tokens=4,
            on_env_error="mask",
            rollouts_out=str(ro_err),
        ),
    )
    err_rows = [json.loads(ln) for ln in ro_err.read_text(encoding="utf-8").splitlines()]
    assert len(err_rows) == 1
    assert err_rows[0]["finish_reason"] == "env_error"
    assert err_rows[0]["turns"][-1]["done"] is False

    # 5. _rft_template_policy generalizes across loop variables (msg.thinking, m['thinking']).
    msg_tmpl = (
        "{% for msg in messages %}"
        "{% if msg.thinking %}<T>{{ msg.thinking }}</T>{% endif %}"
        "{{ msg.content }}{% endfor %}"
    )
    m_tmpl = (
        "{% for m in messages %}"
        "{% if m['thinking'] %}<T>{{ m['thinking'] }}</T>{% endif %}"
        "{{ m['content'] }}{% endfor %}"
    )
    assert rl_mod._rft_template_policy(msg_tmpl) == ("thinking", False)
    assert rl_mod._rft_template_policy(m_tmpl) == ("thinking", False)
    sample_traj = RolloutTrajectory(
        prompt_idx=0,
        sample_idx=0,
        prompt_id="p0",
        prompt_text="hi",
        prompt_ids=[1, 3],
        completion_ids=[4, 2],
        rollout_logprobs=[-0.5, -0.5],
        loss_mask=[True, True],
        text="<T>reason</T>4",
        thinking_text="reason",
        answer_text="4",
        finish_reason="stop",
        meta={},
    )
    built = rl_mod._build_rft_messages(
        {"prompt": "2+2"}, sample_traj, chat_template=msg_tmpl
    )
    assert built is not None
    assert built["messages"][-1] == {
        "role": "assistant",
        "content": "4",
        "thinking": "reason",
    }
