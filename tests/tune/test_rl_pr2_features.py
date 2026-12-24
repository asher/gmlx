"""Tests for PR 2 RLVR features: checkpoints/resume, reward worker, eval, preflight, and CLI."""

from __future__ import annotations

import json
import signal
import sys
import textwrap

import mlx.core as mx
import numpy as np
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models import llama
from gmlx.commands import cli
from gmlx.commands import rl as rl_cli
from gmlx.gen.rollout import RolloutStats, RolloutTrajectory
from gmlx.tune import lora as lora_mod
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt, rl_preflight, rl_reward, session as sess_mod


class _SimpleTok:
    def __init__(self, eos_id=2):
        self._tokenizer = self
        self.eos_token_id = eos_id
        self.eos_token_ids = [eos_id]
        self.all_special_ids = [0, 1, eos_id]
        self.chat_template = ""

    def encode(self, text, add_special_tokens=True):
        ids = [3 + (ord(c) % 20) for c in text]
        return [1, *ids] if add_special_tokens else ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(ord("a") + (int(i) % 26)) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        return "|".join(m["content"] for m in messages)


def _tiny_dense(seed=0):
    args = llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=48,
    )
    mx.random.seed(seed)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m, args


@f32_exact
@pytest.mark.parametrize("lora_plus_ratio", [1.0, 4.0])
def test_checkpoint_resume_equivalence(tmp_path, lora_plus_ratio, monkeypatch):
    tok = _SimpleTok(eos_id=99)
    prompts = [{"prompt": "alpha"}, {"prompt": "beta"}]
    reward_fn = lambda _m, t: float(t.sample_idx)
    base_kw = dict(
        algo="dr_grpo",
        steps=2,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        micro_batch=1,
        max_completion_tokens=4,
        overlong_handling="keep",
        grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS,
        rank=2,
        learning_rate=1e-2,
        lora_plus_ratio=lora_plus_ratio,
        seed=7,
    )
    orig_rb = rl_mod.rollout_batch
    seen_ids: dict[str, list[list[int]]] = {"full": [], "part": [], "res": []}
    active_tag = ["full"]

    def spy_rb(*a, **kw):
        trajs, stats = orig_rb(*a, **kw)
        seen_ids[active_tag[0]].append([list(t.completion_ids) for t in trajs])
        return trajs, stats

    monkeypatch.setattr(rl_mod, "rollout_batch", spy_rb)

    m_full, a_full = _tiny_dense(seed=0)
    res_full = rl_mod.train_rl_model(
        m_full, tok, a_full, prompts=prompts, reward_fn=reward_fn,
        config=rl_mod.RLConfig(**base_kw, ckpt_dir=None),
    )
    assert any(m["grad_norm"] > 0.0 for m in res_full["metrics"])
    assert any(
        float(np.abs(np.array(v, dtype=np.float32)).max()) > 1e-5
        for k, v in tree_flatten(m_full.trainable_parameters())
        if k.endswith(".lora_b")
    )

    ckpt_dir = tmp_path / f"ckpt_{lora_plus_ratio}"
    hits = [0]

    def stop_after_one():
        hits[0] += 1
        return hits[0] >= 2

    active_tag[0] = "part"
    m_part, a_part = _tiny_dense(seed=0)
    res_part = rl_mod.train_rl_model(
        m_part, tok, a_part, prompts=prompts, reward_fn=reward_fn,
        config=rl_mod.RLConfig(**base_kw, ckpt_dir=str(ckpt_dir), save_every=1),
        should_stop=stop_after_one,
    )
    assert res_part["stopped_early"] is True
    assert res_part["steps_completed"] == 1
    assert (ckpt_dir / "last" / "state.json").is_file()

    # Refusing existing checkpoint dir without resume.
    with pytest.raises(ValueError, match="already contains"):
        rl_ckpt.check_ckpt_dir_ready(ckpt_dir, resume=False)

    # Mismatched fingerprint is refused.
    m_bad, a_bad = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        rl_mod.train_rl_model(
            m_bad, tok, a_bad, prompts=prompts, reward_fn=reward_fn,
            config=rl_mod.RLConfig(**{**base_kw, "learning_rate": 2e-2}, ckpt_dir=str(ckpt_dir), resume=True),
        )

    active_tag[0] = "res"
    m_res, a_res = _tiny_dense(seed=0)
    res_res = rl_mod.train_rl_model(
        m_res, tok, a_res, prompts=prompts, reward_fn=reward_fn,
        config=rl_mod.RLConfig(**base_kw, ckpt_dir=str(ckpt_dir), resume=True),
    )
    assert res_res["steps_completed"] == 2
    assert seen_ids["part"][0] == seen_ids["full"][0]
    assert seen_ids["res"][0] == seen_ids["full"][1]
    assert abs(res_res["metrics"][1]["pg_loss"] - res_full["metrics"][1]["pg_loss"]) < 1e-4

    full_params = dict(tree_flatten(m_full.trainable_parameters()))
    for k, v in tree_flatten(m_res.trainable_parameters()):
        np.testing.assert_allclose(np.array(v), np.array(full_params[k]), atol=1e-5, rtol=0.0)


def test_checkpoint_old_recovery_and_graceful_stop_exports_without_ckpt(tmp_path, monkeypatch):
    d = tmp_path / "ckpt"
    (d / "last.old").mkdir(parents=True)
    (d / "last.old" / "state.json").write_text("{}")
    recovered = rl_ckpt.check_ckpt_dir_ready(d, resume=True)
    assert recovered == d / "last"
    assert (d / "last" / "state.json").is_file()

    saved_paths = []
    monkeypatch.setattr(
        rl_mod, "save_trained_adapter",
        lambda *_a, out_path, **_kw: (saved_paths.append(out_path) or 1),
    )
    model, args = _tiny_dense()
    out_file = str(tmp_path / "stopped.gguf")
    hits = [0]

    def stop():
        hits[0] += 1
        return hits[0] >= 2

    res = rl_mod.train_rl_model(
        model, _SimpleTok(eos_id=99), args,
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, _t: 0.0,
        out_path=out_file,
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=3, prompts_per_step=1, group_size=2, rollout_batch_size=2,
            max_completion_tokens=2, grad_checkpoint=False,
            keys=lora_mod.LORA_KEYS, rank=2, ckpt_dir=None,
        ),
        should_stop=stop,
    )
    assert res["stopped_early"] is True
    assert saved_paths == [out_file]


def _sample_traj(idx=0, pid="p0", meta=None):
    return RolloutTrajectory(
        idx, 0, [1, 3], [4, 5], [1, 1], [-1.0, -1.0], "stop",
        "ans", "think", "ans", "prompt", meta or {"k": idx}, prompt_id=pid,
    )


def test_reward_worker_protocol_persistence_and_large_stderr(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent("""
        import json, os, sys
        pid = os.getpid()
        for line in sys.stdin:
            req = json.loads(line)
            sys.stderr.write("x" * 200000)
            sys.stderr.flush()
            rewards = [float(req["step"] + it["meta"]["k"]) for it in req["items"]]
            sys.stdout.write(json.dumps({"rewards": rewards, "errors": [None] * len(rewards), "pid": pid}) + "\\n")
            sys.stdout.flush()
    """))
    with rl_reward.RewardWorker([sys.executable, str(script)], timeout=10.0) as w:
        r0, v0, e0 = w.score_batch(0, [_sample_traj(1), _sample_traj(2)], on_reward_error="abort")
        assert (r0, v0, e0) == ([1.0, 2.0], [True, True], 0)
        pid0 = w._proc.pid
        r1, v1, e1 = w.score_batch(5, [_sample_traj(1)], on_reward_error="abort")
        assert (r1, v1, e1) == ([6.0], [True], 0)
        assert w._proc.pid == pid0


def test_reward_worker_timeout_malformed_and_item_errors(tmp_path):
    sleep_py = tmp_path / "sleep.py"
    sleep_py.write_text("import time, sys\nsys.stdin.readline()\ntime.sleep(5)\n")
    with rl_reward.RewardWorker([sys.executable, str(sleep_py)], timeout=0.25) as w:
        with pytest.raises(rl_reward.RewardWorkerError, match="timed out"):
            w.score_batch(0, [_sample_traj()], on_reward_error="mask")

    bad_py = tmp_path / "bad.py"
    bad_py.write_text("import sys\nsys.stdin.readline()\nprint('not json', flush=True)\n")
    with rl_reward.RewardWorker([sys.executable, str(bad_py)], timeout=5.0) as w:
        with pytest.raises(rl_reward.RewardWorkerError, match="malformed JSON"):
            w.score_batch(0, [_sample_traj()], on_reward_error="mask")

    len_py = tmp_path / "len.py"
    len_py.write_text("import sys, json\nsys.stdin.readline()\nprint(json.dumps({'rewards': [1.0]}), flush=True)\n")
    with rl_reward.RewardWorker([sys.executable, str(len_py)], timeout=5.0) as w:
        with pytest.raises(rl_reward.RewardWorkerError, match="length 2"):
            w.score_batch(0, [_sample_traj(0), _sample_traj(1)], on_reward_error="mask")

    item_py = tmp_path / "item.py"
    item_py.write_text(textwrap.dedent("""
        import json, sys
        for line in sys.stdin:
            json.loads(line)
            sys.stdout.write('{"rewards": [1.0, null, true, "1.0"], "errors": [null, "boom", null, null]}\\n')
            sys.stdout.flush()
    """))
    with rl_reward.RewardWorker([sys.executable, str(item_py)], timeout=5.0) as w:
        batch = [_sample_traj(i) for i in range(4)]
        with pytest.raises(rl_reward.RewardItemError, match="boom"):
            w.score_batch(0, batch, on_reward_error="abort")
        r_m, v_m, e_m = w.score_batch(0, batch, on_reward_error="mask")
        assert (r_m, v_m, e_m) == ([1.0, 0.0, 0.0, 0.0], [True, False, False, False], 3)
        r_z, v_z, e_z = w.score_batch(0, batch, on_reward_error="zero")
        assert (r_z, v_z, e_z) == ([1.0, 0.0, 0.0, 0.0], [True, True, True, True], 3)

    # Non-null errors[i] triggers on_reward_error even when rewards[i] is finite.
    err_py = tmp_path / "item_err.py"
    err_py.write_text(textwrap.dedent("""
        import json, sys
        for line in sys.stdin:
            json.loads(line)
            sys.stdout.write(json.dumps({"rewards": [1.0, 0.0], "errors": [None, "timeout"]}) + "\\n")
            sys.stdout.flush()
    """))
    with rl_reward.RewardWorker([sys.executable, str(err_py)], timeout=5.0) as w:
        pair = [_sample_traj(0), _sample_traj(1)]
        with pytest.raises(rl_reward.RewardItemError, match="timeout"):
            w.score_batch(0, pair, on_reward_error="abort")
        assert w.score_batch(0, pair, on_reward_error="mask") == ([1.0, 0.0], [True, False], 1)
        assert w.score_batch(0, pair, on_reward_error="zero") == ([1.0, 0.0], [True, True], 1)

    # Large (>64 KiB) stdin write to a worker that never reads stdin must time out and close cleanly.
    hang_py = tmp_path / "hang.py"
    hang_py.write_text("import time\ntime.sleep(10)\n")
    big_traj = RolloutTrajectory(
        0, 0, [1], [2], [1], [-1.0], "stop",
        "a" * 200000, "", "a" * 200000, "p", {},
    )
    w_hang = rl_reward.RewardWorker([sys.executable, str(hang_py)], timeout=0.25)
    with pytest.raises(rl_reward.RewardWorkerError, match="timed out"):
        w_hang.score_batch(0, [big_traj], on_reward_error="abort")
    assert w_hang._proc is None

    # Multi-line buffered stdout read preserves subsequent lines across calls.
    burst_py = tmp_path / "burst.py"
    burst_py.write_text(textwrap.dedent("""
        import json, sys
        sys.stdin.readline()
        sys.stdout.write(json.dumps({"rewards": [1.0]}) + "\\n" + json.dumps({"rewards": [2.0]}) + "\\n")
        sys.stdout.flush()
        sys.stdin.readline()
    """))
    with rl_reward.RewardWorker([sys.executable, str(burst_py)], timeout=5.0) as w:
        assert w.score_batch(0, [_sample_traj(0)], on_reward_error="abort")[0] == [1.0]
        assert w.score_batch(1, [_sample_traj(0)], on_reward_error="abort")[0] == [2.0]


def test_reward_worker_crash_saves_checkpoint_before_abort(tmp_path):
    crash_py = tmp_path / "crash.py"
    crash_py.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "sys.stdout.write(json.dumps({'rewards': [1.0] * len(req['items'])}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
        "sys.exit(1)\n"
    )
    ckpt_dir = tmp_path / "ckpt"
    model, args = _tiny_dense()
    with pytest.raises(rl_reward.RewardWorkerError):
        rl_mod.train_rl_model(
            model, _SimpleTok(eos_id=99), args,
            prompts=[{"prompt": "hi"}],
            config=rl_mod.RLConfig(
                steps=2, prompts_per_step=1, group_size=2, rollout_batch_size=2,
                max_completion_tokens=2, grad_checkpoint=False,
                keys=lora_mod.LORA_KEYS, rank=2,
                reward_cmd=[sys.executable, str(crash_py)],
                reward_timeout=5.0,
                on_reward_error="mask",
                ckpt_dir=str(ckpt_dir),
            ),
        )
    assert (ckpt_dir / "last" / "state.json").is_file()
    saved = json.loads((ckpt_dir / "last" / "state.json").read_text())
    assert saved["next_step"] == 1


def test_load_prompts_jsonl_splits_and_eval_loop(tmp_path, monkeypatch):
    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text(
        json.dumps({"prompt": "train1", "meta": {"a": 1}}) + "\n"
        + json.dumps({"prompt": "eval1", "split": "eval", "meta": {"a": 2}}) + "\n"
    )
    efile = tmp_path / "eval.jsonl"
    efile.write_text(json.dumps({"prompt": "eval2", "meta": {"a": 3}}) + "\n")
    tr, ev = rl_reward.load_prompts_jsonl(str(pfile), str(efile))
    assert len(tr) == 1 and len(ev) == 2

    greedy_calls = []
    orig_rb = rl_mod.rollout_batch

    def spy_rb(*a, greedy=False, step=0, **kw):
        if greedy:
            greedy_calls.append((step, len(a[3])))
            return [
                RolloutTrajectory(i, 0, [1, 3], [4, 5], [1, 1], [0.0, 0.0], "stop", "ok", "", "ok", "p", {})
                for i in range(len(a[3]))
            ], RolloutStats()
        return orig_rb(*a, greedy=greedy, step=step, **kw)

    monkeypatch.setattr(rl_mod, "rollout_batch", spy_rb)
    model, args = _tiny_dense()
    res = rl_mod.train_rl_model(
        model, _SimpleTok(eos_id=99), args,
        prompts=tr,
        reward_fn=lambda _m, _t: 1.0,
        config=rl_mod.RLConfig(
            steps=3, prompts_per_step=1, group_size=2, rollout_batch_size=2,
            max_completion_tokens=2, grad_checkpoint=False,
            keys=lora_mod.LORA_KEYS, rank=2,
            eval_prompts=ev, eval_every=2,
        ),
    )
    assert greedy_calls == [(0, 2), (2, 2), (3, 2)]
    assert [e["step"] for e in res["eval_metrics"]] == [0, 2, 3]

    # Step-0 verifier failure leaves no checkpoint so rerunning without --resume works.
    ckpt_dir = tmp_path / "eval_ckpt"
    eval_hits = [0]

    def fail_on_first_train(_m, _t):
        eval_hits[0] += 1
        if eval_hits[0] <= len(ev):
            return 1.0
        raise RuntimeError("stop after eval 0")

    m_ev, a_ev = _tiny_dense()
    with pytest.raises(rl_reward.RewardItemError, match="stop after eval 0"):
        rl_mod.train_rl_model(
            m_ev, _SimpleTok(eos_id=99), a_ev,
            prompts=tr, reward_fn=fail_on_first_train,
            config=rl_mod.RLConfig(
                steps=1, prompts_per_step=1, group_size=2, rollout_batch_size=2,
                max_completion_tokens=2, grad_checkpoint=False,
                keys=lora_mod.LORA_KEYS, rank=2,
                eval_prompts=ev, eval_every=1, ckpt_dir=str(ckpt_dir),
            ),
        )
    assert not (ckpt_dir / "last" / "state.json").exists()

    # Resuming from a saved next_step=0 checkpoint with step-0 eval does not repeat step-0 eval.
    res_ckpt = tmp_path / "eval_ckpt_resume"
    cfg_ev = rl_mod.RLConfig(
        steps=1, prompts_per_step=1, group_size=2, rollout_batch_size=2,
        max_completion_tokens=2, grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS, rank=2,
        eval_prompts=ev, eval_every=1, ckpt_dir=str(res_ckpt),
    )
    m_seed, _a_seed = _tiny_dense()
    lora_mod.prepare_lora_student(
        m_seed, rank=2, scale=rl_mod._resolved_lora_multiplier(cfg_ev)[0],
        dropout=0.0, num_layers=None, keys=lora_mod.LORA_KEYS, expert_lora=False,
    )
    opt_seed = rl_mod._build_optimizer(cfg_ev, 1)
    fp_ev = rl_ckpt.rl_fingerprint(
        cfg_ev,
        lora_mult=rl_mod._fingerprint_lora_mult(cfg_ev),
        model_ident={"arch": None},
        prompts_hash=rl_ckpt.prompts_digest(tr),
        rollout_batch_size=2,
    )
    rl_ckpt.save_rl_checkpoint(
        res_ckpt, m_seed, opt_seed,
        {
            "version": 1, "next_step": 0, "seed": 0, "prompt_cursor": 0,
            "step0_gap": None, "metrics": [],
            "eval_metrics": [{
                "step": 0, "eval_reward_mean": 1.0, "eval_mean_len": 2.0,
                "eval_truncated_frac": 0.0, "eval_error_frac": 0.0, "eval_s": 0.1,
            }],
            "fingerprint": fp_ev,
        },
    )
    greedy_calls.clear()
    m_ev2, a_ev2 = _tiny_dense()
    res_ev2 = rl_mod.train_rl_model(
        m_ev2, _SimpleTok(eos_id=99), a_ev2,
        prompts=tr, reward_fn=lambda _m, _t: 1.0,
        config=rl_mod.RLConfig(
            steps=1, prompts_per_step=1, group_size=2, rollout_batch_size=2,
            max_completion_tokens=2, grad_checkpoint=False,
            keys=lora_mod.LORA_KEYS, rank=2,
            eval_prompts=ev, eval_every=1, ckpt_dir=str(res_ckpt), resume=True,
        ),
    )
    assert [e["step"] for e in res_ev2["eval_metrics"]] == [0, 1]
    assert greedy_calls == [(1, 2)]


def test_preflight_families_extrapolation_and_remedies(monkeypatch):
    # Family formulas + extrapolation warnings.
    est_d, w_d = rl_preflight.estimate_train_peak_bytes(
        family="dense", calibrated=True, n_layers=36, hidden_size=2560,
        vocab_size=151936, max_total_tokens=2048, micro_batch=1, grad_checkpoint=True,
    )
    assert est_d > 0 and w_d == []

    est_nockpt_36, w_nc = rl_preflight.estimate_train_peak_bytes(
        family="dense", calibrated=True, n_layers=36, hidden_size=2560,
        vocab_size=151936, max_total_tokens=1024, micro_batch=1, grad_checkpoint=False,
    )
    est_nockpt_72, _ = rl_preflight.estimate_train_peak_bytes(
        family="dense", calibrated=True, n_layers=72, hidden_size=2560,
        vocab_size=151936, max_total_tokens=1024, micro_batch=1, grad_checkpoint=False,
    )
    assert est_nockpt_72 > est_nockpt_36
    assert any("uncheckpointed" in w for w in w_nc)

    _, w_ext = rl_preflight.estimate_train_peak_bytes(
        family="unknown", calibrated=False, n_layers=32, hidden_size=2048,
        vocab_size=32000, max_total_tokens=8192, micro_batch=4, grad_checkpoint=True,
    )
    assert any("extrapolated" in w for w in w_ext)
    assert any("uncalibrated" in w for w in w_ext)

    # Structural fallback without known arch stays uncalibrated.
    model_small, _args_small = _tiny_dense()
    assert rl_preflight.classify_rl_family(model_small, base_arch="mystery_arch") == ("unknown", False)
    assert rl_preflight.classify_rl_family(model_small, base_arch="llama") == ("dense", True)

    # head_dim=64 fixture so uniform --kv-bits 8 is genuinely supported by policy.
    args_hd64 = llama.ModelArgs(
        model_type="llama", hidden_size=256, num_hidden_layers=2,
        intermediate_size=256, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=48,
    )
    model = llama.Model(args_hd64)
    mx.eval(model.parameters())

    # Mock Metal GPU counters to test TrainingSession refusal, --kv-bits remedy omission, --force, and None-skip.
    wired_calls: list[int] = []
    monkeypatch.setattr(sess_mod, "cpu_default_device", lambda: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "set_wired_limit", lambda v: (wired_calls.append(int(v)) or 12345))
    monkeypatch.setattr(mx, "set_cache_limit", lambda _v: 0)
    from gmlx.memory import ceiling as mem_ceiling
    from gmlx.memory import kernel as mem_kernel

    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: int(2e9))
    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(mem_ceiling, "ceiling_bytes", lambda ws, m=None, outside=0.0: float(ws))
    monkeypatch.setattr(mem_ceiling, "reserve_bytes", lambda _mem: 0.0)
    monkeypatch.setattr(mem_kernel, "wired_bytes", lambda: 0)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: int(2e9))
    monkeypatch.setattr(sess_mod, "attention_kv_decline", lambda _m: None)
    monkeypatch.setattr(sess_mod.mem_preflight, "prompt_kv_bytes", lambda _c, t: float(t) * 1e6)

    with pytest.raises(rl_preflight.RLMemoryRefused) as exc_info:
        with sess_mod.TrainingSession(
            model, max_total_tokens=2048, rollout_batch_size=8, base_bytes=3e9
        ):
            pass
    msg = str(exc_info.value)
    assert "smaller model or lower quant" in msg
    assert "--kv-bits 8" in msg
    assert wired_calls[-1] == 12345

    # Omit --kv-bits 8 when head_dim % 64 != 0 (unsupported by uniform policy).
    with pytest.raises(rl_preflight.RLMemoryRefused) as exc_hd8:
        with sess_mod.TrainingSession(
            model_small, max_total_tokens=2048, rollout_batch_size=8, base_bytes=3e9
        ):
            pass
    assert "--kv-bits 8" not in str(exc_hd8.value)

    # Omit --kv-bits 8 when resolve_rollout_kv_policy(model, 8) drops to fp16.
    orig_resolve = sess_mod.resolve_rollout_kv_policy
    from gmlx.cache.kv_policy import dropped_policy
    monkeypatch.setattr(
        sess_mod, "resolve_rollout_kv_policy",
        lambda m, bits, **kw: (None, dropped_policy("no", 8, 64, "batched"), None) if bits == 8 else orig_resolve(m, bits, **kw),
    )
    with pytest.raises(rl_preflight.RLMemoryRefused) as exc_drop:
        with sess_mod.TrainingSession(
            model, max_total_tokens=2048, rollout_batch_size=8, base_bytes=3e9
        ):
            pass
    assert "--kv-bits 8" not in str(exc_drop.value)
    monkeypatch.setattr(sess_mod, "resolve_rollout_kv_policy", orig_resolve)

    # Omit --kv-bits 8 when kv is non-binding (train peak dominates rollout KV).
    monkeypatch.setattr(sess_mod.mem_preflight, "prompt_kv_bytes", lambda _c, _t: 1.0)
    with pytest.raises(rl_preflight.RLMemoryRefused) as exc_nonbind:
        with sess_mod.TrainingSession(
            model, max_total_tokens=2048, rollout_batch_size=8, base_bytes=3e9
        ):
            pass
    assert "--kv-bits 8" not in str(exc_nonbind.value)
    assert "--rollout-batch-size" not in str(exc_nonbind.value)

    # Omit --kv-bits 8 when attention_kv_decline is set.
    monkeypatch.setattr(sess_mod.mem_preflight, "prompt_kv_bytes", lambda _c, t: float(t) * 1e6)
    monkeypatch.setattr(sess_mod, "attention_kv_decline", lambda _m: "no kv quant")
    with pytest.raises(rl_preflight.RLMemoryRefused) as exc_decline:
        with sess_mod.TrainingSession(
            model, max_total_tokens=2048, rollout_batch_size=8, base_bytes=3e9
        ):
            pass
    assert "--kv-bits 8" not in str(exc_decline.value)

    # force=True proceeds with warning.
    warns = []
    with sess_mod.TrainingSession(
        model, max_total_tokens=2048, rollout_batch_size=8, base_bytes=3e9,
        force=True, log_fn=warns.append,
    ) as sess:
        assert sess.memory_plan is not None and sess.memory_plan.exceeds_budget is True
    assert any("preflight refused" in w for w in warns)

    # None counter skips preflight cleanly.
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: None)
    with sess_mod.TrainingSession(
        model, max_total_tokens=2048, rollout_batch_size=8, base_bytes=99e9
    ) as sess:
        assert sess.memory_plan is None


def test_cli_help_validation_and_double_sigint(tmp_path, monkeypatch, capsys):
    assert cli.umbrella_main(["rl", "--help"]) == 0
    assert "--prompts" in capsys.readouterr().out

    pfile = tmp_path / "p.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi"}) + "\n")
    out_gguf = str(tmp_path / "out.gguf")
    loaded_reward = []
    monkeypatch.setattr(
        rl_cli, "load_reward_callable",
        lambda _s: (loaded_reward.append(True) or (lambda _m, _t: 1.0)),
    )
    rc = rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "m:f",
        "--adapter-out", out_gguf, "--rank", "0", "--no-ckpt",
    ])
    assert rc == 2
    assert loaded_reward == []

    rc = rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "m:f",
        "--adapter-out", out_gguf, "--resume", "--no-ckpt",
    ])
    assert rc == 2
    assert loaded_reward == []

    # Double-Ctrl-C SIGINT handler wiring, including closed stderr (OSError on os.write).
    captured_stop = []
    handlers: dict[str, object] = {}
    orig_sig = signal.getsignal(signal.SIGINT)
    written = []

    def fake_signal(_sig, fn):
        prev = handlers.get("cur", orig_sig)
        handlers["cur"] = fn
        return prev

    monkeypatch.setattr(signal, "signal", fake_signal)
    monkeypatch.setattr(rl_cli.os, "write", lambda fd, data: written.append((fd, data)) or len(data))

    killed = []
    reraised = []
    monkeypatch.setattr(rl_cli, "has_active_workers", lambda: False)
    monkeypatch.setattr(rl_cli, "kill_active_workers_now", lambda: killed.append(True))
    monkeypatch.setattr(rl_cli.os, "kill", lambda pid, sig: reraised.append((pid, sig)))

    def fake_train_no_worker(_m, *, should_stop, out_path, **_kw):
        assert should_stop() is False
        first_handler = handlers["cur"]
        assert callable(first_handler)
        first_handler(signal.SIGINT, None)
        assert should_stop() is True
        # Without a worker, restore SIG_DFL immediately on the first Ctrl-C.
        assert handlers["cur"] == signal.SIG_DFL
        assert killed == []
        captured_stop.append(should_stop())
        return out_path, 4

    monkeypatch.setattr(rl_cli, "train_rl", fake_train_no_worker)
    rc2 = rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "x:y",
        "--adapter-out", out_gguf, "--no-ckpt",
    ])
    assert rc2 == 130
    assert captured_stop == [True]
    assert any(fd == 2 and b"press Ctrl-C again" in msg for fd, msg in written)
    assert handlers["cur"] == orig_sig

    # With an active worker, the first Ctrl-C keeps the handler so the second kills it.
    monkeypatch.setattr(rl_cli, "has_active_workers", lambda: True)

    def fake_train_with_worker(_m, *, should_stop, out_path, **_kw):
        assert should_stop() is False
        first_handler = handlers["cur"]
        assert callable(first_handler)
        first_handler(signal.SIGINT, None)
        assert should_stop() is True
        assert handlers["cur"] is first_handler
        first_handler(signal.SIGINT, None)
        assert killed == [True]
        assert handlers["cur"] == signal.SIG_DFL
        assert reraised and reraised[-1][1] == signal.SIGINT
        return out_path, 4

    monkeypatch.setattr(rl_cli, "train_rl", fake_train_with_worker)
    assert rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "x:y",
        "--adapter-out", out_gguf, "--no-ckpt",
    ]) == 130
    assert handlers["cur"] == orig_sig

    def _boom_write(_fd, _data):
        raise OSError("closed stderr")

    killed.clear()
    reraised.clear()
    monkeypatch.setattr(rl_cli, "has_active_workers", lambda: False)
    monkeypatch.setattr(rl_cli, "train_rl", fake_train_no_worker)
    monkeypatch.setattr(rl_cli.os, "write", _boom_write)
    rc3 = rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "x:y",
        "--adapter-out", out_gguf, "--no-ckpt",
    ])
    assert rc3 == 130
    assert handlers["cur"] == orig_sig

    def _refuse(_m, **_kw):
        raise rl_preflight.RLMemoryRefused("over budget")

    monkeypatch.setattr(rl_cli, "train_rl", _refuse)
    rc4 = rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "x:y",
        "--adapter-out", out_gguf, "--no-ckpt",
    ])
    assert rc4 == 2

    # Missing --reward module (ImportError) returns exit code 2.
    monkeypatch.setattr(rl_cli, "load_reward_callable", rl_reward.load_reward_callable)
    rc5 = rl_cli.cmd_rl([
        "dummy.gguf", "--prompts", str(pfile), "--reward", "no_such_gmlx_rl_mod:fn",
        "--adapter-out", out_gguf, "--no-ckpt",
    ])
    assert rc5 == 2

    # Runtime/verifier failures return exit code 1.
    monkeypatch.setattr(rl_cli, "load_reward_callable", lambda _s: (lambda _m, _t: 1.0))
    for exc in (
        rl_reward.RewardWorkerError("worker died"),
        rl_reward.RewardItemError("bad item"),
        RuntimeError("gap spiked"),
    ):
        def _fail(_m, _exc=exc, **_kw):
            raise _exc

        monkeypatch.setattr(rl_cli, "train_rl", _fail)
        assert rl_cli.cmd_rl([
            "dummy.gguf", "--prompts", str(pfile), "--reward", "x:y",
            "--adapter-out", out_gguf, "--no-ckpt",
        ]) == 1

    # Non-RuntimeError from reward_fn under abort is wrapped as RewardItemError.
    def _key_err(_m, _t):
        raise KeyError("missing answer")

    with pytest.raises(rl_reward.RewardItemError, match="KeyError"):
        rl_mod._score_trajectories([_sample_traj()], _key_err, "abort")


def test_reward_worker_isolated_pgrp_and_immediate_crash(tmp_path):
    import os

    live_py = tmp_path / "live.py"
    live_py.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    sys.stdout.write(json.dumps({'rewards': [1.0] * len(req['items'])}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    with rl_reward.RewardWorker([sys.executable, str(live_py)], timeout=5.0) as w:
        assert w._proc is not None
        assert os.getpgid(w._proc.pid) == w._proc.pid
        assert os.getpgid(w._proc.pid) != os.getpgrp()

    dead_py = tmp_path / "dead.py"
    dead_py.write_text("import sys\nsys.exit(2)\n")
    with pytest.raises(rl_reward.RewardWorkerError, match="exited immediately"):
        rl_reward.RewardWorker([sys.executable, str(dead_py)], timeout=5.0).start()

    with pytest.raises(rl_reward.RewardWorkerError, match="exited immediately"):
        rl_reward.RewardWorker(
            [sys.executable, str(tmp_path / "missing_worker.py")], timeout=5.0
        ).start()

    with pytest.raises(rl_reward.RewardWorkerError, match="executable not found"):
        rl_reward.RewardWorker(["no_such_gmlx_worker_bin_12345"], timeout=5.0).start()


def test_adapter_out_path_safety_and_stop_before_step0(tmp_path, monkeypatch, capsys):
    import os

    base_file = tmp_path / "base.gguf"
    base_file.write_bytes(b"BASE")
    init_file = tmp_path / "init.gguf"
    init_file.write_bytes(b"INIT")
    pfile = tmp_path / "p.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi"}) + "\n")

    with pytest.raises(ValueError, match="must not overwrite --init-adapter"):
        rl_mod._check_adapter_out_paths(str(init_file), init_adapter=str(init_file))
    with pytest.raises(ValueError, match="must not overwrite base model"):
        rl_mod._check_adapter_out_paths(str(base_file), base_path=str(base_file))

    monkeypatch.setattr(rl_cli, "load_reward_callable", lambda _s: (lambda _m, _t: 1.0))
    assert rl_cli.cmd_rl([
        str(base_file), "--prompts", str(pfile), "--reward", "x:y",
        "--init-adapter", str(init_file), "--adapter-out", str(init_file), "--no-ckpt",
    ]) == 2
    assert rl_cli.cmd_rl([
        str(base_file), "--prompts", str(pfile), "--reward", "x:y",
        "--adapter-out", str(base_file), "--no-ckpt",
    ]) == 2
    assert base_file.read_bytes() == b"BASE"
    assert init_file.read_bytes() == b"INIT"

    # Ctrl-C before step 0 does not overwrite an existing --adapter-out file.
    out_file = tmp_path / "existing.gguf"
    out_file.write_bytes(b"KEEP")
    model, args = _tiny_dense()
    res = rl_mod.train_rl_model(
        model, _SimpleTok(eos_id=99), args,
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, _t: 1.0,
        out_path=str(out_file),
        base_arch="llama",
        config=rl_mod.RLConfig(
            steps=2, prompts_per_step=1, group_size=2, rollout_batch_size=2,
            max_completion_tokens=2, grad_checkpoint=False,
            keys=lora_mod.LORA_KEYS, rank=2, ckpt_dir=None,
        ),
        should_stop=lambda: True,
    )
    assert res["steps_completed"] == 0
    assert res["n_modules"] == 0
    assert out_file.read_bytes() == b"KEEP"

    # Case-insensitive alias / symlink / hardlink protection via samefile.
    cap_base = tmp_path / "Scratch-Base.gguf"
    cap_base.write_bytes(b"CAPBASE")
    sym_base = tmp_path / "base-link.gguf"
    sym_base.symlink_to(cap_base)
    with pytest.raises(ValueError, match="must not overwrite base model"):
        rl_mod._check_adapter_out_paths(str(sym_base), base_path=str(cap_base))
    lower_base = tmp_path / "scratch-base.gguf"
    if lower_base.exists() and os.path.samefile(cap_base, lower_base):
        with pytest.raises(ValueError, match="must not overwrite base model"):
            rl_mod._check_adapter_out_paths(str(lower_base), base_path=str(cap_base))

    handlers: dict[str, object] = {}
    orig_sig = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(signal, "signal", lambda _s, fn: handlers.setdefault("prev", orig_sig) and (handlers.__setitem__("cur", fn) or orig_sig))
    def _stop_during_load(_m, *, should_stop, out_path, **_kw):
        handlers["cur"](signal.SIGINT, None)
        assert should_stop() is True
        return out_path, 0

    monkeypatch.setattr(rl_cli, "train_rl", _stop_during_load)
    capsys.readouterr()
    rc = rl_cli.cmd_rl([
        str(base_file), "--prompts", str(pfile), "--reward", "x:y",
        "--adapter-out", str(out_file), "--no-ckpt",
    ])
    assert rc == 130
    assert "stopped before step 0; no adapter written" in capsys.readouterr().out


def test_worker_kill_helper_and_slow_startup_crash_check(tmp_path):
    # kill_active_workers_now terminates a hanging isolated worker and close clears tracking.
    hang_py = tmp_path / "hang_kill.py"
    hang_py.write_text("import time\nwhile True:\n    time.sleep(0.1)\n")
    w = rl_reward.RewardWorker([sys.executable, str(hang_py)], timeout=5.0)
    w.start()
    assert w._proc is not None
    pid = w._proc.pid
    assert pid in rl_reward._ACTIVE_WORKER_PIDS
    rl_reward.kill_active_workers_now()
    assert w._proc.wait(timeout=3.0) != 0
    w.close()
    assert pid not in rl_reward._ACTIVE_WORKER_PIDS

    # Unstarted worker passes check_alive() quietly and starts lazily in score_batch.
    unstarted = rl_reward.RewardWorker([sys.executable, str(hang_py)], timeout=5.0)
    unstarted.check_alive()
    assert unstarted._proc is None

    # Worker that dies after surviving the startup check is caught by check_alive() (no sleep).
    late_die = tmp_path / "late_die.py"
    late_die.write_text("import sys\nsys.stdin.readline()\nsys.exit(3)\n")
    w_slow = rl_reward.RewardWorker([sys.executable, str(late_die)], timeout=5.0)
    w_slow.start()
    assert w_slow._proc is not None and w_slow._proc.stdin is not None
    w_slow._proc.stdin.write(b"\n")
    w_slow._proc.stdin.flush()
    w_slow._proc.wait(timeout=3.0)
    with pytest.raises(rl_reward.RewardWorkerError, match="exited unexpectedly with code 3"):
        w_slow.check_alive()
    assert w_slow._proc is None


def test_user_error_location_skips_stdlib_frames(tmp_path):
    ver_py = tmp_path / "bad_json_verif.py"
    ver_py.write_text(
        "import json\n"
        "def score(meta, traj):\n"
        "    json.loads('{bad')\n"
        "    return 1.0\n"
    )
    fn = rl_reward.load_reward_callable(f"{ver_py}:score")
    warns: list[str] = []
    rl_mod._score_trajectories([_sample_traj()], fn, "zero", log_fn=warns.append)
    assert len(warns) == 1
    assert "bad_json_verif.py:3" in warns[0]
    assert "decoder.py" not in warns[0]


def test_validate_prompt_items_strict_and_reward_cwd_sibling_and_traceback(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="'meta' must be a dict"):
        rl_reward.validate_prompt_items([{"prompt": "hi", "meta": "42"}])
    with pytest.raises(ValueError, match="'messages' must be a non-empty list"):
        rl_reward.validate_prompt_items([{"messages": "hi"}])
    with pytest.raises(ValueError, match="messages\\[0\\]"):
        rl_reward.validate_prompt_items([{"messages": [{"role": "user"}]}])
    with pytest.raises(ValueError, match="'id' must be a string or int"):
        rl_reward.validate_prompt_items([{"prompt": "hi", "id": True}])
    with pytest.raises(ValueError, match="already starts with a 'system' message"):
        rl_reward.validate_prompt_items(
            [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}],
            system_prompt="extra",
        )

    # Sibling import for file.py:fn and cwd import for module:fn.
    sib_dir = tmp_path / "verif_pkg"
    sib_dir.mkdir()
    (sib_dir / "gmlx_sib_helper_xyz.py").write_text("VAL = 0.75\n")
    ver_py = sib_dir / "gmlx_cwd_verif_xyz.py"
    ver_py.write_text("import gmlx_sib_helper_xyz\ndef score(m, t):\n    return gmlx_sib_helper_xyz.VAL\n")
    fn_file = rl_reward.load_reward_callable(f"{ver_py}:score")
    assert fn_file({}, _sample_traj()) == 0.75

    monkeypatch.chdir(sib_dir)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", str(sib_dir))])
    fn_mod = rl_reward.load_reward_callable("gmlx_cwd_verif_xyz:score")
    assert fn_mod({}, _sample_traj()) == 0.75

    # Traceback on abort and warning with file:line on zero/mask.
    def _boom(_m, _t):
        raise KeyError("oops")

    with pytest.raises(rl_reward.RewardItemError, match="(?s)Traceback.*_boom"):
        rl_mod._score_trajectories([_sample_traj()], _boom, "abort")

    warns = []
    r_z, v_z, e_z = rl_mod._score_trajectories(
        [_sample_traj(), _sample_traj()], _boom, "zero", log_fn=warns.append
    )
    assert (r_z, v_z, e_z) == ([0.0, 0.0], [True, True], 2)
    assert len(warns) == 1 and "KeyError" in warns[0] and "test_rl_pr2_features.py:" in warns[0]


def test_train_and_distill_help_list_all_six_checkpoint_refusals(capsys):
    names = ("Kimi K3", "DeepSeek-V4.1", "Inkling 2", "Hy4", "Hy4-flash", "NemoChonk")
    assert cli.umbrella_main(["train", "--help"]) == 0
    out_t = capsys.readouterr().out
    for n in names:
        assert n in out_t

    assert cli.umbrella_main(["distill", "train", "--help"]) == 0
    out_d = capsys.readouterr().out
    for n in names:
        assert n in out_d
