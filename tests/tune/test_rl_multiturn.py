"""Tests for multi-turn RLVR environments, append-only turn formatting, and EnvWorker."""

from __future__ import annotations

import json
import math
import sys
import textwrap

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models import llama
from gmlx.commands import rl as rl_cli
from gmlx.gen.rollout import (
    RolloutTrajectory,
    build_multiturn_formatter,
    rollout_multiturn_batch,
    row_seed,
    turn_row_seed,
)
from gmlx.tune import head as head_mod
from gmlx.tune import lora as lora_mod
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_env, rl_losses, rl_reward


class _ChatTok:
    """Deterministic character-level tokenizer with a realistic chat template."""

    EOS_STR = "<E>"
    USR_STR = "<U>"
    AST_STR = "<A>"
    TOOL_STR = "<T>"
    THINK_EMPTY = "<K>"

    def __init__(
        self,
        *,
        eos_id: int = 2,
        strip_user: bool = False,
        drop_early_think_when_off: bool = False,
        broken_template: bool = False,
    ):
        self._tokenizer = self
        self.eos_token_id = eos_id
        self.eos_token_ids = [eos_id]
        self.all_special_ids = [0, 1, eos_id]
        self.strip_user = strip_user
        self.drop_early_think_when_off = drop_early_think_when_off
        self.broken_template = broken_template
        self.chat_template = "enable_thinking"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        i = 0
        specials = {
            self.EOS_STR: self.eos_token_id,
            self.USR_STR: 3,
            self.AST_STR: 4,
            self.TOOL_STR: 5,
            self.THINK_EMPTY: 6,
        }
        while i < len(text):
            matched = False
            for tok_str, tok_id in specials.items():
                if text.startswith(tok_str, i):
                    ids.append(tok_id)
                    i += len(tok_str)
                    matched = True
                    break
            if not matched:
                ids.append(7 + (ord(text[i]) % 32))
                i += 1
        return [1, *ids] if add_special_tokens else ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        rev = {
            self.eos_token_id: self.EOS_STR,
            3: self.USR_STR,
            4: self.AST_STR,
            5: self.TOOL_STR,
            6: self.THINK_EMPTY,
        }
        out = []
        for raw in ids:
            tid = int(raw)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            if tid in rev:
                out.append(rev[tid])
            else:
                out.append(chr(ord("a") + (tid % 26)))
        return "".join(out)

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kw,
    ) -> str:
        if self.broken_template:
            # Mutate content non-linearly so no fixed prefix/suffix matches.
            return "|".join(f"{len(m['content'])}:{m['content']}" for m in messages)
        thinking_off = kw.get("enable_thinking") is False
        parts: list[str] = []
        for idx, m in enumerate(messages):
            role = m["role"]
            content = m["content"]
            if self.strip_user and role in ("user", "tool"):
                content = content.strip()
            tag = (
                self.USR_STR
                if role == "user"
                else (self.TOOL_STR if role == "tool" else self.AST_STR)
            )
            if role == "assistant":
                # Simulate Qwen3 thinking-off: initial prompt ends with empty
                # <think>, which is dropped from historical assistant turns.
                if (
                    self.drop_early_think_when_off
                    and thinking_off
                    and idx == len(messages) - 1
                ):
                    parts.append(f"{tag}{self.THINK_EMPTY}{content}{self.EOS_STR}")
                else:
                    parts.append(f"{tag}{content}{self.EOS_STR}")
            else:
                parts.append(f"{tag}{content}{self.EOS_STR}")
        if add_generation_prompt:
            tail = f"{self.AST_STR}{self.THINK_EMPTY}" if (
                self.drop_early_think_when_off and thinking_off
            ) else self.AST_STR
            parts.append(tail)
        return "".join(parts)


def _tiny_dense(seed: int = 0, vocab_size: int = 48, *, tie: bool = False):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
        tie_word_embeddings=tie,
    )
    mx.random.seed(seed)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m, args


def test_multiturn_formatter_probe_raw_stripped_thinking_off_and_refusals():
    # 1. Standard template with Qwen3-style thinking-off history drop passes all 3 probes.
    tok_q = _ChatTok(eos_id=2, drop_early_think_when_off=True)
    fmt = build_multiturn_formatter(
        tok_q, thinking="off", apply_chat_template=True, max_obs_tokens=16
    )
    assert fmt.default_template.strip_observations is False
    assert fmt.default_template.wrapper_prefix == "<E><U>"
    assert fmt.default_template.wrapper_suffix == "<E><A><K>"

    # Stop token deduplication when assistant already emitted EOS (2).
    obs_ids, tail = fmt.format_observation(
        "hi", role="user", last_asst_token=2, stop_token_ids=frozenset({2})
    )
    assert obs_ids[0] == 3  # <U>, not a duplicate <E> (2)
    assert obs_ids[-3:] == [2, 4, 6]  # <E><A><K> intact
    assert tail == "<E><A><K>"

    # Tool role lazily probed and cached.
    tool_ids, _ = fmt.format_observation(
        "42", role="tool", last_asst_token=2, stop_token_ids=frozenset({2})
    )
    assert tool_ids[0] == 5  # <T>

    # 2. MiniCPM-style template that strips user text auto-enables strip_observations.
    tok_strip = _ChatTok(eos_id=2, strip_user=True)
    fmt_s = build_multiturn_formatter(
        tok_strip, apply_chat_template=True, max_obs_tokens=16
    )
    assert fmt_s.default_template.strip_observations is True
    obs_s, _ = fmt_s.format_observation(
        "  padded \n", last_asst_token=2, stop_token_ids=frozenset({2})
    )
    obs_clean, _ = fmt_s.format_observation(
        "padded", last_asst_token=2, stop_token_ids=frozenset({2})
    )
    assert obs_s == obs_clean

    # 3. Text-level truncation keeps end-of-turn and assistant header intact.
    fmt_cap = build_multiturn_formatter(
        tok_q, thinking="off", apply_chat_template=True, max_obs_tokens=8
    )
    long_ids, _ = fmt_cap.format_observation(
        "abcdefghijklmnopqrstuvwxyz",
        last_asst_token=2,
        stop_token_ids=frozenset({2}),
    )
    assert len(long_ids) <= 8
    assert long_ids[0] == 3  # <U>
    assert long_ids[-3:] == [2, 4, 6]  # <E><A><K> never truncated away

    # 4. Refuse at startup when empty wrapper exceeds max_obs_tokens.
    with pytest.raises(ValueError, match="--max-obs-tokens"):
        build_multiturn_formatter(
            tok_q, thinking="off", apply_chat_template=True, max_obs_tokens=3
        )

    # 5. Refuse incompatible chat templates at startup.
    tok_bad = _ChatTok(eos_id=2, broken_template=True)
    with pytest.raises(ValueError, match="--no-chat-template"):
        build_multiturn_formatter(tok_bad, apply_chat_template=True, max_obs_tokens=32)

    # 6. --no-chat-template bypasses template probe and truncates raw observation tokens.
    fmt_raw = build_multiturn_formatter(
        tok_bad, apply_chat_template=False, max_obs_tokens=5
    )
    raw_ids, raw_tail = fmt_raw.format_observation("abcdefghij")
    assert len(raw_ids) == 5
    assert raw_tail == "abcde"

    # Under --no-chat-template, an observation ending in an open <think> tag
    # lets _parse_reasoning split the next reply's thinking from its answer.
    from gmlx.gen.rollout import _parse_reasoning

    fmt_raw_think = build_multiturn_formatter(
        tok_bad, apply_chat_template=False, max_obs_tokens=128
    )
    _obs_t, tail_t = fmt_raw_think.format_observation(
        "<|im_start|>assistant\n<think>\n"
    )
    th_txt, ans_txt = _parse_reasoning(tail_t, "let me see\n</think>\n\n42", tok_bad)
    assert th_txt.strip() == "let me see"
    assert ans_txt.strip() == "42"


def test_overlong_handling_multiturn_max_turns_and_soft_penalty():
    def _traj(finish: str, total_len: int, max_reply: int) -> RolloutTrajectory:
        return RolloutTrajectory(
            prompt_idx=0,
            sample_idx=0,
            prompt_ids=[1, 7],
            completion_ids=[8] * total_len,
            loss_mask=[1] * total_len,
            rollout_logprobs=[-0.5] * total_len,
            finish_reason=finish,
            text="x",
            thinking_text="",
            answer_text="x",
            prompt_text="p",
            meta={},
            num_turns=3,
            max_turn_completion_tokens=max_reply,
        )

    # Under mask: max_turns stays kept; length and episode_length are masked.
    trajs = [
        _traj("env_done", 900, 300),
        _traj("max_turns", 1200, 400),
        _traj("length", 600, 600),
        _traj("episode_length", 1500, 400),
    ]
    adj, kept, trunc = rl_losses.apply_overlong_handling(
        trajs,
        [1.0, 0.5, 0.2, 0.3],
        [True, True, True, True],
        handling="mask",
        max_completion_tokens=1024,
    )
    assert kept == [True, True, False, False]
    assert trunc == 2
    assert sum(trajs[1].loss_mask) == 1200
    assert sum(trajs[2].loss_mask) == 0
    assert sum(trajs[3].loss_mask) == 0
    assert adj == [1.0, 0.5, 0.2, 0.3]

    # Under soft_penalty: three 400-token turns (total 1200) ramp on max_reply=400
    # -> zero penalty at max_completion_tokens=1024, buffer=256; while length and
    # episode_length get full max_penalty=1.0.
    trajs2 = [
        _traj("max_turns", 1200, 400),
        _traj("env_done", 1100, 896),  # halfway through [768, 1024] -> 0.5 penalty
        _traj("length", 600, 600),
        _traj("episode_length", 1500, 400),
    ]
    adj2, kept2, trunc2 = rl_losses.apply_overlong_handling(
        trajs2,
        [1.0, 1.0, 1.0, 1.0],
        [True, True, True, True],
        handling="soft_penalty",
        max_completion_tokens=1024,
        overlong_buffer=256,
        overlong_max_penalty=1.0,
    )
    assert kept2 == [True, True, True, True]
    assert trunc2 == 2
    assert adj2[0] == pytest.approx(1.0)
    assert adj2[1] == pytest.approx(0.5)
    assert adj2[2] == pytest.approx(0.0)
    assert adj2[3] == pytest.approx(0.0)


def test_turn_row_seed_preserves_turn_zero_and_varies_across_turns():
    assert turn_row_seed(42, 3, 1, 2, 0) == row_seed(42, 3, 1, 2)
    s0 = turn_row_seed(42, 3, 1, 2, 0)
    s1 = turn_row_seed(42, 3, 1, 2, 1)
    s2 = turn_row_seed(42, 3, 1, 2, 2)
    assert len({s0, s1, s2}) == 3


def test_env_worker_protocol_errors_and_close_episodes(tmp_path):
    log_file = tmp_path / "env_log.jsonl"
    worker_py = tmp_path / "env_worker.py"
    worker_py.write_text(
        textwrap.dedent(
            f"""
            import json, sys
            log_path = {str(log_file)!r}
            for line in sys.stdin:
                req = json.loads(line)
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(req) + "\\n")
                if req.get("type") == "close_episodes":
                    continue
                obs, dones, rewards, roles, errors = [], [], [], [], []
                for it in req["items"]:
                    mode = it["meta"].get("mode", "ok")
                    if mode == "err_with_num":
                        obs.append("")
                        dones.append(True)
                        rewards.append(0.5)
                        roles.append("user")
                        errors.append("sandbox failed")
                    elif mode == "bad_reward":
                        obs.append("")
                        dones.append(True)
                        rewards.append(True)
                        roles.append("user")
                        errors.append(None)
                    else:
                        done = it["turn"] >= 1
                        obs.append("" if done else f"obs-{{it['turn']}}")
                        dones.append(done)
                        rewards.append(1.0 if done else 0.25)
                        roles.append("tool" if not done else "user")
                        errors.append(None)
                sys.stdout.write(json.dumps({{
                    "observations": obs,
                    "dones": dones,
                    "rewards": rewards,
                    "roles": roles,
                    "errors": errors,
                }}) + "\\n")
                sys.stdout.flush()
            """
        ),
        encoding="utf-8",
    )

    def _item(eid: str, turn: int, meta: dict) -> rl_env.EnvStepInput:
        return rl_env.EnvStepInput(
            episode_id=eid,
            prompt_id="p0",
            prompt_idx=0,
            sample_idx=0,
            turn=turn,
            prompt_text="prompt",
            text="reply",
            thinking_text="",
            answer_text="reply",
            finish_reason="stop",
            meta=meta,
        )

    with rl_env.EnvWorker([sys.executable, str(worker_py)], timeout=10.0) as w:
        assert rl_reward.has_active_workers()
        outs, valid, errs = w.step_batch(
            0, 0, [_item("0:0:0", 0, {"mode": "ok"})], on_env_error="abort"
        )
        assert errs == 0 and valid == [True]
        assert outs[0].observation == "obs-0"
        assert outs[0].done is False
        assert outs[0].reward == pytest.approx(0.25)
        assert outs[0].role == "tool"

        # Non-null error beside finite reward triggers abort / mask / zero.
        with pytest.raises(rl_env.EnvItemError, match="sandbox failed"):
            w.step_batch(
                0, 1, [_item("0:0:0", 1, {"mode": "err_with_num"})], on_env_error="abort"
            )
        outs_m, valid_m, errs_m = w.step_batch(
            0, 1, [_item("0:0:0", 1, {"mode": "err_with_num"})], on_env_error="mask"
        )
        assert errs_m == 1 and valid_m == [False] and outs_m[0].done is True
        outs_z, valid_z, errs_z = w.step_batch(
            0, 1, [_item("0:0:0", 1, {"mode": "bad_reward"})], on_env_error="zero"
        )
        assert errs_z == 1 and valid_z == [True] and outs_z[0].reward == 0.0

        w.close_episodes(["0:0:0", "0:0:1"])
    assert not rl_reward.has_active_workers()

    events = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines()]
    assert events[-1] == {"type": "close_episodes", "episode_ids": ["0:0:0", "0:0:1"]}

    # Immediate crash on startup raises EnvWorkerError.
    crash_py = tmp_path / "crash.py"
    crash_py.write_text("import sys; sys.exit(7)\n", encoding="utf-8")
    with pytest.raises(rl_env.EnvWorkerError, match="exited immediately"):
        rl_env.EnvWorker([sys.executable, str(crash_py)], timeout=5.0).start()

    # Load Python callable from file.py:fn and reject bad specs.
    fn_py = tmp_path / "my_env.py"
    fn_py.write_text(
        "def step(items): return [{'observation': 'ok', 'done': True, 'reward': 1.0} for _ in items]\n",
        encoding="utf-8",
    )
    fn = rl_env.load_env_callable(f"{fn_py}:step")
    coerced, c_valid, c_errs = rl_env.coerce_env_outputs(
        fn([_item("0:0:0", 0, {})]), 1, on_env_error="abort"
    )
    assert c_errs == 0 and c_valid == [True] and coerced[0].done is True


@f32_exact
def test_multiturn_interleaved_mask_gradient_parity():
    """Interleaved env observation tokens (loss_mask=0) condition causal attention
    without contributing to policy loss or gradients."""
    m, _args = _tiny_dense(seed=11)
    lora_mod.prepare_lora_student(m, rank=2, scale=2.0, dropout=0.0, keys=lora_mod.LORA_KEYS)
    head = head_mod.head_spec_from_model(m)

    # Two multi-turn trajectories with interleaved assistant (mask=1) and env (mask=0) tokens.
    t0 = RolloutTrajectory(
        prompt_idx=0,
        sample_idx=0,
        prompt_ids=[1, 8, 9],
        completion_ids=[10, 11, 2, 3, 12, 13, 2, 4, 14, 15, 2],
        loss_mask=[1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1],
        rollout_logprobs=[-1.0] * 11,
        finish_reason="env_done",
        text="a",
        thinking_text="",
        answer_text="a",
        prompt_text="p",
        meta={},
        num_turns=2,
        max_turn_completion_tokens=3,
    )
    t1 = RolloutTrajectory(
        prompt_idx=0,
        sample_idx=1,
        prompt_ids=[1, 8, 9],
        completion_ids=[16, 17, 2, 3, 18, 2, 4, 19, 2],
        loss_mask=[1, 1, 1, 0, 0, 0, 0, 1, 1],
        rollout_logprobs=[-1.0] * 9,
        finish_reason="max_turns",
        text="b",
        thinking_text="",
        answer_text="b",
        prompt_text="p",
        meta={},
        num_turns=2,
        max_turn_completion_tokens=3,
    )
    trajs = [t0, t1]
    advs = [0.5, -0.5]
    kept = [True, True]

    mbs = rl_losses.build_microbatches(trajs, advs, kept, micro_batch=2)
    assert len(mbs) == 1
    mb = mbs[0]
    assert int(mb.positions.shape[0]) == 6 + 5  # only mask==1 tokens

    # Two-stage chunked gradient.
    h_stage1 = head_mod.trunk_hidden(m, mb.input_ids)
    hg = head_mod.gather_positions(h_stage1, mb.positions)
    lp, _ = head_mod.chunked_token_logprobs(hg, head, mb.next_ids, C=4, temperature=1.0)
    old_lp = mx.stop_gradient(lp)

    def _loss_fn(lp_in):
        return rl_losses.rlvr_loss(
            lp_in,
            mb.token_advantages,
            old_logp=old_lp,
            rollout_logp=old_lp,
            algo="dr_grpo",
            n_kept=2,
            max_completion_tokens=8,
            total_kept_tokens=11,
            token_inv_lengths=mb.token_inv_lengths,
            tis_cap=None,
        )

    loss_val, d_lp = mx.value_and_grad(_loss_fn)(lp)
    dh = head_mod.chunked_token_logprobs_vjp(hg, head, mb.next_ids, d_logp=d_lp, C=4)

    def _surrogate(mdl):
        h = head_mod.trunk_hidden(mdl, mb.input_ids)
        return head_mod.trunk_surrogate(h, mb.positions, head, loss_val, dh)

    _, g_chunked = nn.value_and_grad(m, _surrogate)(m)
    mx.eval(g_chunked)

    # Naive full-logits PPO/RLVR surrogate summing only over mask==1 positions.
    def _naive(mdl):
        total = mx.array(0.0, dtype=mx.float32)
        for tr, a in zip(trajs, advs):
            full = mx.array(tr.prompt_ids + tr.completion_ids, dtype=mx.int32)[None]
            logits = mdl(full)[0].astype(mx.float32)
            lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            p_len = len(tr.prompt_ids)
            for j, (tok, mask) in enumerate(zip(tr.completion_ids, tr.loss_mask)):
                if mask:
                    lp_t = lsm[p_len + j - 1, tok]
                    ratio = mx.exp(lp_t - mx.stop_gradient(lp_t))
                    total = total - ratio * float(a)
        return total / float(2 * 8)

    loss_naive, g_naive = nn.value_and_grad(m, _naive)(m)
    mx.eval(loss_naive, g_naive)
    assert abs(float(loss_val.item()) - float(loss_naive.item())) < 1e-5

    flat_c = dict(tree_flatten(g_chunked))
    flat_n = dict(tree_flatten(g_naive))
    max_diff = max(
        float(mx.abs(flat_c[k] - flat_n[k]).max().item()) for k in flat_n
    )
    assert max_diff < 1e-4


@f32_exact
def test_multiturn_rollout_endings_and_zero_budget_guard():
    """Verify env_done, max_turns, mid-episode length (still scored), and
    episode_length zero-budget guard without inserting 0-budget rows."""
    m, args = _tiny_dense(seed=3)
    tok = _ChatTok(eos_id=2)
    fmt = build_multiturn_formatter(tok, apply_chat_template=True, max_obs_tokens=16)

    # Force short EOS on prompt 0, long generation (hitting max_completion_tokens)
    # on prompt 1 by using a small per-turn cap and checking finish_reason.
    seen_calls: list[tuple[int, str, str]] = []

    def _env_step(step: int, turn: int, items):
        outs = []
        for it in items:
            seen_calls.append((turn, it.episode_id, it.finish_reason))
            if it.prompt_idx == 0 and turn == 0:
                outs.append(rl_env.EnvStepOutput(observation="", done=True, reward=1.0))
            else:
                outs.append(
                    rl_env.EnvStepOutput(observation="next", done=False, reward=0.25)
                )
        return outs, [True] * len(items), 0

    # Case 1: tight episode budget lets turn 0 run on both prompts (including
    # length-capped turn 0 calling env_step) and triggers episode_length guard
    # cleanly without inserting a 0-budget row on turn 1.
    prompts = [{"prompt": "hi"}, {"prompt": "hello world"}]
    trajs, rewards, valid, errs, _stats, _vs = rollout_multiturn_batch(
        m,
        tok,
        args,
        prompts,
        _env_step,
        fmt,
        group_size=1,
        max_turns=3,
        max_completion_tokens=2,
        max_episode_tokens=18,
        rollout_batch_size=2,
        seed=5,
        step=0,
        greedy=True,
    )
    assert errs == 0 and valid == [True, True]
    assert len(trajs) == 2
    assert trajs[0].finish_reason in ("env_done", "length", "episode_length")
    # Every episode called env_step on turn 0, even if turn 0 hit length.
    turn0_eids = {eid for t, eid, _fr in seen_calls if t == 0}
    assert turn0_eids == {"0:0:0", "0:1:0"}
    for tr in trajs:
        assert len(tr.prompt_ids) + len(tr.completion_ids) <= 18

    # Case 2: appending an observation that exhausts max_episode_tokens terminates
    # with finish_reason == "episode_length" without entering turn 1.
    m_eos, args_eos = _tiny_dense(seed=4)
    # Run one forward to get the exact last hidden direction so row 2 (EOS)
    # strictly wins greedy argmax on turn 0.
    p0_ids = mx.array(tok.encode("<U>hi<E><A>"), dtype=mx.int32)[None]
    h_last = np.array(head_mod.trunk_hidden(m_eos, p0_ids)[0, -1], dtype=np.float32)
    w_head = np.zeros_like(np.array(m_eos.lm_head.weight, dtype=np.float32))
    w_head[2, :] = h_last * 4.0
    m_eos.lm_head.weight = mx.array(w_head)
    mx.eval(m_eos.parameters())
    seen_case2: list[int] = []

    def _env_long_obs(step: int, turn: int, items):
        seen_case2.append(turn)
        return (
            [
                rl_env.EnvStepOutput(
                    observation="abcdefghij", done=False, reward=0.5
                )
                for _ in items
            ],
            [True] * len(items),
            0,
        )

    # Prompt "<U>hi<E><A>" + BOS = 6 tokens; turn 0 emits 1 EOS token -> 7 tokens;
    # observation "<U>abcdefghij<E><A>" = 13 tokens -> 7 + 13 = 20 >= budget 15.
    trajs2, rewards2, valid2, errs2, _s2, _v2 = rollout_multiturn_batch(
        m_eos,
        tok,
        args_eos,
        [{"prompt": "hi"}],
        _env_long_obs,
        fmt,
        group_size=1,
        max_turns=3,
        max_completion_tokens=4,
        max_episode_tokens=15,
        rollout_batch_size=1,
        seed=5,
        step=0,
        greedy=True,
    )
    assert errs2 == 0 and valid2 == [True]
    assert seen_case2 == [0]
    assert trajs2[0].finish_reason == "episode_length"
    assert trajs2[0].num_turns == 1
    assert rewards2 == [0.5]


@f32_exact
def test_train_rl_model_multiturn_env_eval_and_checkpoint_resume(tmp_path):
    """End-to-end multi-turn RLVR training with Python env_step_fn, greedy
    multi-turn eval, and checkpoint/resume equivalence."""
    tok = _ChatTok(eos_id=2)
    prompts = [{"prompt": "go", "id": "p0"}, {"prompt": "run", "id": "p1"}]
    eval_prompts = [{"prompt": "eval", "id": "e0"}]

    # Make EOS token 2 frequent by biasing output projection? Even simpler:
    # allow both stop and max_turns/length via overlong_handling="keep" while
    # verifying multi-turn episodes run multiple turns when eos happens OR via
    # a controlled tiny model whose tied embedding puts EOS on top after turn 0.
    def _make_eos_model(seed: int = 0):
        mdl, cfg_args = _tiny_dense(seed=seed)
        # Align lm_head row 2 (EOS) with the mean hidden direction so turns
        # finish with stop reliably within 1-3 tokens while keeping non-EOS
        # tokens active for non-zero LoRA gradients.
        p0 = mx.array(tok.encode("<U>go<E><A>"), dtype=mx.int32)[None]
        h_dir = np.array(head_mod.trunk_hidden(mdl, p0)[0, -1], dtype=np.float32)
        h_dir = h_dir / max(float(np.linalg.norm(h_dir)), 1e-6)
        w_h = np.array(mdl.lm_head.weight, dtype=np.float32) * 0.25
        w_h[2, :] = h_dir * 3.5
        mdl.lm_head.weight = mx.array(w_h)
        mx.eval(mdl.parameters())
        return mdl, cfg_args

    eval_eids_seen: list[str] = []
    train_turns_seen: list[int] = []

    def _env_fn(items):
        outs = []
        for it in items:
            if it.episode_id.startswith("eval:"):
                eval_eids_seen.append(it.episode_id)
            else:
                train_turns_seen.append(it.turn)
            # Run 2 turns (turn 0 -> obs -> turn 1 -> done), giving distinct
            # rewards by sample_idx so advantages are non-zero.
            if it.turn == 0:
                outs.append(
                    rl_env.EnvStepOutput(
                        observation="step1", done=False, reward=0.1
                    )
                )
            else:
                outs.append(
                    rl_env.EnvStepOutput(
                        observation="",
                        done=True,
                        reward=float(it.sample_idx + 1),
                    )
                )
        return outs

    base_kw = dict(
        algo="dr_grpo",
        steps=2,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        micro_batch=1,
        max_completion_tokens=4,
        max_turns=3,
        max_obs_tokens=16,
        overlong_handling="mask",
        grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS,
        rank=2,
        learning_rate=1e-2,
        eval_prompts=eval_prompts,
        eval_every=1,
        seed=9,
    )

    m_full, a_full = _make_eos_model(seed=0)
    res_full = rl_mod.train_rl_model(
        m_full,
        tok,
        a_full,
        prompts=prompts,
        env_step_fn=_env_fn,
        config=rl_mod.RLConfig(**base_kw, ckpt_dir=None),
    )
    assert res_full["steps_completed"] == 2
    assert any(t >= 1 for t in train_turns_seen), "expected multi-turn rollouts (>= 2 turns)"
    assert any(eid.startswith("eval:") for eid in eval_eids_seen)
    assert all(m["mean_turns"] > 1.0 for m in res_full["metrics"])
    assert any(m["grad_norm"] > 0.0 for m in res_full["metrics"])
    assert len(res_full["eval_metrics"]) >= 2
    assert all("eval_mean_turns" in e for e in res_full["eval_metrics"])

    # Checkpoint at step 1 + resume to step 2 matches full run.
    ckpt_dir = tmp_path / "mt-ckpt"
    stop_flag = [False]

    def _should_stop():
        return stop_flag[0]

    def _stop_after_step0(msg: str):
        if "[rl] step 0:" in msg:
            stop_flag[0] = True

    m_part, a_part = _make_eos_model(seed=0)
    res_part = rl_mod.train_rl_model(
        m_part,
        tok,
        a_part,
        prompts=prompts,
        env_step_fn=_env_fn,
        config=rl_mod.RLConfig(**base_kw, ckpt_dir=str(ckpt_dir), save_every=1),
        should_stop=_should_stop,
        log_fn=_stop_after_step0,
    )
    assert res_part["stopped_early"] is True
    assert res_part["steps_completed"] == 1

    # Fingerprint rejects changed max_turns on resume.
    m_bad, a_bad = _make_eos_model(seed=0)
    with pytest.raises(ValueError, match="max_turns"):
        rl_mod.train_rl_model(
            m_bad,
            tok,
            a_bad,
            prompts=prompts,
            env_step_fn=_env_fn,
            config=rl_mod.RLConfig(
                **{**base_kw, "max_turns": 4},
                ckpt_dir=str(ckpt_dir),
                resume=True,
            ),
        )

    m_res, a_res = _make_eos_model(seed=0)
    res_res = rl_mod.train_rl_model(
        m_res,
        tok,
        a_res,
        prompts=prompts,
        env_step_fn=_env_fn,
        config=rl_mod.RLConfig(**base_kw, ckpt_dir=str(ckpt_dir), resume=True),
    )
    assert res_res["steps_completed"] == 2
    assert res_res["metrics"][1]["pg_loss"] == pytest.approx(
        res_full["metrics"][1]["pg_loss"], abs=1e-4
    )
    w_full = dict(tree_flatten(m_full.trainable_parameters()))
    w_res = dict(tree_flatten(m_res.trainable_parameters()))
    max_w_diff = max(
        float(mx.abs(w_full[k] - w_res[k]).max().item()) for k in w_full
    )
    assert max_w_diff < 1e-5


def test_train_rl_model_multiturn_env_worker_closes_episodes(tmp_path):
    """Subprocess EnvWorker integrates with train_rl_model and receives
    close_episodes notifications for both train and eval episodes."""
    tok = _ChatTok(eos_id=2)
    mdl, cfg_args = _tiny_dense(seed=1)
    p0 = mx.array(tok.encode("<U>go<E><A>"), dtype=mx.int32)[None]
    h_dir = np.array(head_mod.trunk_hidden(mdl, p0)[0, -1], dtype=np.float32)
    h_dir = h_dir / max(float(np.linalg.norm(h_dir)), 1e-6)
    w_h = np.array(mdl.lm_head.weight, dtype=np.float32) * 0.25
    w_h[2, :] = h_dir * 3.5
    mdl.lm_head.weight = mx.array(w_h)
    mx.eval(mdl.parameters())

    log_file = tmp_path / "worker_events.jsonl"
    worker_py = tmp_path / "env_train_worker.py"
    worker_py.write_text(
        "import json, sys\n"
        f"log_path = {str(log_file)!r}\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    with open(log_path, 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps(req) + '\\n')\n"
        "    if req.get('type') == 'close_episodes':\n"
        "        continue\n"
        "    obs, dones, rewards = [], [], []\n"
        "    for it in req['items']:\n"
        "        if it['turn'] == 0:\n"
        "            obs.append('next')\n"
        "            dones.append(False)\n"
        "            rewards.append(0.0)\n"
        "        else:\n"
        "            obs.append('')\n"
        "            dones.append(True)\n"
        "            sample_idx = int(it['episode_id'].split(':')[-1])\n"
        "            rewards.append(float(sample_idx + 1))\n"
        "    resp = {'observations': obs, 'dones': dones, 'rewards': rewards}\n"
        "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    cfg = rl_mod.RLConfig(
        algo="dr_grpo",
        steps=1,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        micro_batch=1,
        max_completion_tokens=4,
        max_turns=3,
        max_obs_tokens=16,
        overlong_handling="mask",
        grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS,
        rank=2,
        learning_rate=1e-2,
        eval_prompts=[{"prompt": "eval", "id": "e0"}],
        eval_every=1,
        ckpt_dir=None,
        seed=4,
    )
    with rl_env.EnvWorker(
        f"{sys.executable} {worker_py}", timeout=10.0
    ) as worker:
        res = rl_mod.train_rl_model(
            mdl,
            tok,
            cfg_args,
            prompts=[{"prompt": "go", "id": "p0"}],
            env_worker=worker,
            config=cfg,
        )
    assert res["steps_completed"] == 1
    assert res["metrics"][0]["mean_turns"] > 1.0
    events = [
        json.loads(ln)
        for ln in log_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    closes = [e for e in events if e.get("type") == "close_episodes"]
    closed_ids = [eid for c in closes for eid in c.get("episode_ids", [])]
    assert any(eid.startswith("eval:") for eid in closed_ids)
    assert any(not eid.startswith("eval:") for eid in closed_ids)


def test_multiturn_config_validation_and_cli_exit_codes(tmp_path, monkeypatch, capsys):
    prompts = [{"prompt": "hello"}]
    # Default max_turns is 4 with env, 1 without.
    assert rl_mod.effective_max_turns(rl_mod.RLConfig(), has_env=True) == 4
    assert rl_mod.effective_max_turns(rl_mod.RLConfig(), has_env=False) == 1

    # Refusal: reward + env together.
    with pytest.raises(ValueError, match="at most one"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(), prompts=prompts, has_reward=True, has_env=True
        )
    # Refusal: env on dpo / simpo.
    for algo in ("dpo", "simpo"):
        with pytest.raises(ValueError, match="not supported"):
            rl_mod.validate_rl_inputs(
                rl_mod.RLConfig(algo=algo),
                prompts=prompts,
                has_reward=False,
                has_env=True,
            )
    # Refusal: max_turns < 2 with env.
    with pytest.raises(ValueError, match="--max-turns must be >= 2"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(max_turns=1),
            prompts=prompts,
            has_reward=False,
            has_env=True,
        )
    # Refusal: max_turns > 1 without env.
    with pytest.raises(ValueError, match="--max-turns > 1 requires"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(max_turns=3),
            prompts=prompts,
            has_reward=True,
            has_env=False,
        )
    # Refusal: max_episode_tokens without env.
    with pytest.raises(ValueError, match="--max-episode-tokens requires"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(max_episode_tokens=512),
            prompts=prompts,
            has_reward=True,
            has_env=False,
        )

    # CLI exit codes: missing --env module -> exit 2; EnvWorkerError -> exit 1.
    p_file = tmp_path / "p.jsonl"
    p_file.write_text('{"prompt": "hi"}\n', encoding="utf-8")
    out_gguf = tmp_path / "out.gguf"

    rc_imp = rl_cli.cmd_rl([
        "dummy.gguf",
        "--prompts", str(p_file),
        "--env", "no_such_module_xyz_12345:step",
        "--no-ckpt",
        "--adapter-out", str(out_gguf),
    ])
    assert rc_imp == 2
    assert "error:" in capsys.readouterr().err

    env_py = tmp_path / "ok_env.py"
    env_py.write_text("def step(items): return []\n", encoding="utf-8")
    dummy_model = tmp_path / "dummy.gguf"
    dummy_model.write_bytes(b"")

    def _boom(*_a, **_kw):
        raise rl_env.EnvWorkerError("env worker crashed")

    monkeypatch.setattr(rl_cli, "train_rl", _boom)
    rc_err = rl_cli.cmd_rl([
        str(dummy_model),
        "--prompts", str(p_file),
        "--env", f"{env_py}:step",
        "--no-ckpt",
        "--adapter-out", str(out_gguf),
    ])
    assert rc_err == 1
    assert "env worker crashed" in capsys.readouterr().err


@f32_exact
def test_multiturn_dr_grpo_logged_pg_loss_uses_dr_grpo_cap():
    """Logged Dr.GRPO pg_loss must normalize by dr_grpo_cap (not single-turn
    max_completion_tokens) so logs match the minimized loss."""
    tok = _ChatTok(eos_id=2)
    mdl, cfg_args = _tiny_dense(seed=3)
    p0 = mx.array(tok.encode("<U>go<E><A>"), dtype=mx.int32)[None]
    h_dir = np.array(head_mod.trunk_hidden(mdl, p0)[0, -1], dtype=np.float32)
    h_dir = h_dir / max(float(np.linalg.norm(h_dir)), 1e-6)
    w_h = np.array(mdl.lm_head.weight, dtype=np.float32) * 0.25
    w_h[2, :] = h_dir * 4.0
    mdl.lm_head.weight = mx.array(w_h)
    mx.eval(mdl.parameters())

    def _asym_env(items):
        # sample 0 finishes in 1 turn (reward 0.0); sample 1 runs 2 turns
        # (reward 1.0) so advantages are [-0.5, +0.5] over unequal assistant
        # token counts and exact Dr.GRPO pg_loss is strictly non-zero.
        outs = []
        for it in items:
            if it.sample_idx == 0:
                outs.append(
                    rl_env.EnvStepOutput(observation="", done=True, reward=0.0)
                )
            elif it.turn == 0:
                outs.append(
                    rl_env.EnvStepOutput(observation="go2", done=False, reward=0.0)
                )
            else:
                outs.append(
                    rl_env.EnvStepOutput(observation="", done=True, reward=1.0)
                )
        return outs

    # max_turns=3, max_completion_tokens=4 -> dr_grpo_cap = 12 (3x single-turn).
    cfg = rl_mod.RLConfig(
        algo="dr_grpo",
        steps=1,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        micro_batch=2,
        max_completion_tokens=4,
        max_turns=3,
        max_obs_tokens=16,
        overlong_handling="keep",
        tis_cap=None,
        kl_beta=0.0,
        entropy_coef=0.0,
        grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS,
        rank=2,
        learning_rate=1e-3,
        ckpt_dir=None,
        seed=1,
    )
    res = rl_mod.train_rl_model(
        mdl,
        tok,
        cfg_args,
        prompts=[{"prompt": "go", "id": "p0"}],
        env_step_fn=_asym_env,
        config=cfg,
    )
    rec = res["metrics"][0]
    # Sample 0 has 1 EOS token (adv -0.5); sample 1 has 2 EOS tokens (adv +0.5).
    # Exact pg_loss = -(-0.5 * 1 + 0.5 * 2) / (2 * dr_grpo_cap) = -0.5 / 24.
    expected = -0.5 / (2 * 12)
    assert rec["pg_loss"] == pytest.approx(expected, abs=1e-4)


def test_multiturn_temperature_rollout_and_env_errors():
    """Verify multi-turn rollout with temperature != 1.0 (RecordingPositionedSampler)
    and mid-episode on_env_error='mask' / 'zero' (preserving turn_hit_length)."""
    tok = _ChatTok(eos_id=2)
    fmt = build_multiturn_formatter(tok, max_obs_tokens=16)

    # 1. Multi-turn sampling with temperature=0.7 and mid-episode on_env_error="mask":
    # sample 0 errors on turn 0 (masked out), sample 1 continues to turn 1.
    mdl, cfg_args = _tiny_dense(seed=6)
    p0 = mx.array(tok.encode("<U>hi<E><A>"), dtype=mx.int32)[None]
    h_dir = np.array(head_mod.trunk_hidden(mdl, p0)[0, -1], dtype=np.float32)
    h_dir = h_dir / max(float(np.linalg.norm(h_dir)), 1e-6)
    w_h = np.array(mdl.lm_head.weight, dtype=np.float32) * 0.2
    w_h[2, :] = h_dir * 6.0
    mdl.lm_head.weight = mx.array(w_h)
    mx.eval(mdl.parameters())

    seen_turns: dict[int, list[int]] = {0: [], 1: []}

    def _mask_env(step: int, turn: int, items):
        outs, valid = [], []
        n_err = 0
        for it in items:
            seen_turns[it.sample_idx].append(turn)
            if it.sample_idx == 0 and turn == 0:
                outs.append(
                    rl_env.EnvStepOutput(
                        observation="", done=True, reward=0.0, error="boom"
                    )
                )
                valid.append(False)
                n_err += 1
            elif turn == 0:
                outs.append(
                    rl_env.EnvStepOutput(observation="ok", done=False, reward=0.2)
                )
                valid.append(True)
            else:
                outs.append(
                    rl_env.EnvStepOutput(observation="", done=True, reward=0.8)
                )
                valid.append(True)
        return outs, valid, n_err

    trajs, rewards, valid, errs, _st, _vs = rollout_multiturn_batch(
        mdl,
        tok,
        cfg_args,
        [{"prompt": "hi"}],
        _mask_env,
        fmt,
        group_size=2,
        max_turns=3,
        max_completion_tokens=4,
        rollout_batch_size=2,
        seed=11,
        step=0,
        greedy=False,
        temperature=0.7,
    )
    assert errs == 1
    assert valid == [False, True]
    assert seen_turns[0] == [0]
    assert seen_turns[1] == [0, 1]
    assert trajs[0].finish_reason == "env_error"
    assert trajs[1].finish_reason == "env_done"
    assert trajs[1].num_turns == 2
    assert rewards[1] == pytest.approx(1.0)
    assert len(trajs[1].rollout_logprobs) == len(trajs[1].completion_ids)
    assert all(
        math.isfinite(lp) and lp <= 0.0
        for lp, m in zip(trajs[1].rollout_logprobs, trajs[1].loss_mask)
        if m == 1
    )

    # 2. on_env_error="zero" combined with turn_hit_length preserves "length".
    mdl2, cfg_args2 = _tiny_dense(seed=7)
    # Use an EOS token outside the 64-token model vocab so turn 0 always hits
    # max_completion_tokens=2 ("length").
    tok_no_eos = _ChatTok(eos_id=99)
    fmt_no_eos = build_multiturn_formatter(tok_no_eos, max_obs_tokens=16)

    def _zero_err_env(step: int, turn: int, items):
        return (
            [
                rl_env.EnvStepOutput(
                    observation="", done=True, reward=0.0, error="bad_item"
                )
                for _ in items
            ],
            [True] * len(items),
            len(items),
        )

    trajs_z, rewards_z, valid_z, errs_z, _sz, _vz = rollout_multiturn_batch(
        mdl2,
        tok_no_eos,
        cfg_args2,
        [{"prompt": "hi"}],
        _zero_err_env,
        fmt_no_eos,
        group_size=1,
        max_turns=3,
        max_completion_tokens=2,
        rollout_batch_size=1,
        seed=3,
        step=0,
        greedy=True,
    )
    assert errs_z == 1 and valid_z == [True]
    assert rewards_z == [0.0]
    assert trajs_z[0].finish_reason == "length"


def test_env_worker_timeout_malformed_and_no_silent_respawn(tmp_path):
    """EnvWorker aborts on timeout/malformed JSON/wrong length, cleans up PID
    tracking, raises on close_episodes after exit, and refuses silent respawn."""
    item = rl_env.EnvStepInput(
        episode_id="0:0:0",
        prompt_id="p0",
        prompt_idx=0,
        sample_idx=0,
        turn=0,
        prompt_text="hi",
        text="ans",
        thinking_text="",
        answer_text="ans",
        finish_reason="stop",
        meta={},
    )

    # 1. Timeout: reads request line, then blocks on stdin EOF without replying.
    hang_py = tmp_path / "hang_env.py"
    hang_py.write_text(
        "import sys\nsys.stdin.readline()\nsys.stdin.read()\n",
        encoding="utf-8",
    )
    w_hang = rl_env.EnvWorker(f"{sys.executable} {hang_py}", timeout=0.1)
    w_hang.start()
    assert w_hang._proc is not None
    pid = w_hang._proc.pid
    assert pid in rl_env._ACTIVE_WORKER_PIDS
    with pytest.raises(rl_env.EnvWorkerError, match="timed out"):
        w_hang.step_batch(0, 0, [item], on_env_error="abort")
    assert pid not in rl_env._ACTIVE_WORKER_PIDS
    # Failed worker must not silently respawn on a subsequent step_batch.
    with pytest.raises(rl_env.EnvWorkerError, match="previously failed"):
        w_hang.step_batch(0, 1, [item], on_env_error="abort")

    # 2. Malformed JSON.
    bad_json_py = tmp_path / "bad_json.py"
    bad_json_py.write_text(
        "import sys\nfor _ in sys.stdin:\n    sys.stdout.write('{not json\\n')\n    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    with rl_env.EnvWorker(f"{sys.executable} {bad_json_py}", timeout=5.0) as w_bj:
        with pytest.raises(rl_env.EnvWorkerError, match="malformed JSON"):
            w_bj.step_batch(0, 0, [item], on_env_error="abort")
        with pytest.raises(rl_env.EnvWorkerError, match="previously failed"):
            w_bj.step_batch(0, 1, [item], on_env_error="abort")

    # 3. Wrong-length observations list.
    bad_len_py = tmp_path / "bad_len.py"
    bad_len_py.write_text(
        "import json, sys\n"
        "for _ in sys.stdin:\n"
        "    sys.stdout.write(json.dumps({'observations': [], 'dones': [], 'rewards': []}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    with rl_env.EnvWorker(f"{sys.executable} {bad_len_py}", timeout=5.0) as w_bl:
        with pytest.raises(rl_env.EnvWorkerError, match="length 1"):
            w_bl.step_batch(0, 0, [item], on_env_error="abort")

    # 4. Worker exits after first reply; close_episodes detects it and raises.
    exit_after_one = tmp_path / "exit_after_one.py"
    exit_after_one.write_text(
        "import json, sys\n"
        "sys.stdin.readline()\n"
        "sys.stdout.write(json.dumps({'observations': ['x'], 'dones': [True], 'rewards': [1.0]}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    w_ex = rl_env.EnvWorker(f"{sys.executable} {exit_after_one}", timeout=5.0)
    w_ex.start()
    outs, ok, errs = w_ex.step_batch(0, 0, [item], on_env_error="abort")
    assert outs[0].done is True and ok == [True] and errs == 0
    assert w_ex._proc is not None
    w_ex._proc.wait(timeout=2.0)
    with pytest.raises(rl_env.EnvWorkerError, match="exited unexpectedly"):
        w_ex.close_episodes(["0:0:0"])
    with pytest.raises(rl_env.EnvWorkerError, match="previously failed"):
        w_ex.step_batch(1, 0, [item], on_env_error="abort")


def test_multiturn_formatter_boundary_tokenization_and_stop_ids():
    """Startup probe catches boundary token merges across the assistant/wrapper
    seam, and _stop_token_ids reads stopping_criteria.eos_token_ids + frozenset."""

    class _BoundaryMergeTok(_ChatTok):
        # Merges the last character of _MT_ASST_SENTINEL ('A') with '<E>'
        # when encoded together, so string concat matches but token concat fails.
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids = super().encode(text, add_special_tokens=add_special_tokens)
            # Replace adjacent [7 + (ord('A') % 32), eos_id] with a merged token 999.
            out: list[int] = []
            i = 0
            u_tok = 7 + (ord("A") % 32)
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == u_tok and ids[i + 1] == self.eos_token_id:
                    out.append(999)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            return out

    with pytest.raises(ValueError, match="append-only multi-turn wrapper"):
        build_multiturn_formatter(_BoundaryMergeTok(eos_id=2), max_obs_tokens=16)

    # _stop_token_ids handles frozenset, stopping_criteria.eos_token_ids, and ignores bool.
    from types import SimpleNamespace

    from gmlx.gen.rollout import _stop_token_ids

    tok_obj = SimpleNamespace(
        eos_token_id=True,  # bool must be ignored
        eos_token_ids=frozenset({7, 8}),
    )
    proc_obj = SimpleNamespace(
        tokenizer=SimpleNamespace(
            eos_token_id=None,
            stopping_criteria=SimpleNamespace(eos_token_ids=[9, False]),
        )
    )
    assert _stop_token_ids(tok_obj, proc_obj) == frozenset({7, 8, 9})


def test_multiturn_fingerprint_compat_and_max_total_tokens_guard():
    """Single-turn fingerprint omits env keys (backward compat), cross-mode
    differs, and _max_total_tokens refuses max_episode_tokens <= max_prompt."""
    tok = _ChatTok(eos_id=2)
    prompts = [{"prompt": "hello world"}]
    common_kw = dict(
        lora_mult=2.0,
        model_ident={"path": "m.gguf", "size": 1, "mtime_ns": 1},
        prompts_hash="abc123",
    )
    fp_single = rl_mod.rl_fingerprint(
        rl_mod.RLConfig(algo="dr_grpo", max_completion_tokens=8),
        **common_kw,
        has_env=False,
    )
    for k in (
        "max_turns",
        "max_obs_tokens",
        "max_episode_tokens",
        "env_cmd",
        "on_env_error",
    ):
        assert k not in fp_single

    fp_multi = rl_mod.rl_fingerprint(
        rl_mod.RLConfig(algo="dr_grpo", max_completion_tokens=8, max_turns=4),
        **common_kw,
        has_env=True,
    )
    assert fp_multi["max_turns"] == 4
    assert fp_multi != fp_single

    # _max_total_tokens refuses max_episode_tokens <= max_prompt_len.
    with pytest.raises(ValueError, match="--max-episode-tokens"):
        rl_mod._max_total_tokens(
            prompts,
            tok,
            rl_mod.RLConfig(
                algo="dr_grpo",
                max_completion_tokens=4,
                max_turns=3,
                max_episode_tokens=5,
            ),
            has_env=True,
        )


def test_multiturn_two_token_overlap_numpy_scalars_and_large_obs():
    """Verify multi-token stop overlap (Inkling 2 style), NumPy scalar coercion
    plus observation=None on done=True, and fast truncation of large observations."""

    class _TwoTokenEosTok(_ChatTok):
        END_MSG = "<M>"

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            # Map '<M>' to token 19 before delegating.
            ids: list[int] = []
            i = 0
            specials = {
                self.END_MSG: 19,
                self.EOS_STR: self.eos_token_id,
                self.USR_STR: 3,
                self.AST_STR: 4,
                self.TOOL_STR: 5,
                self.THINK_EMPTY: 6,
            }
            while i < len(text):
                matched = False
                for tok_str, tok_id in specials.items():
                    if text.startswith(tok_str, i):
                        ids.append(tok_id)
                        i += len(tok_str)
                        matched = True
                        break
                if not matched:
                    ids.append(7 + (ord(text[i]) % 32))
                    i += 1
            return [1, *ids] if add_special_tokens else ids

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, **kw
        ) -> str:
            parts: list[str] = []
            for m in messages:
                role = m["role"]
                content = m["content"]
                if role == "assistant":
                    parts.append(f"<A>{content}<M><E>")
                else:
                    parts.append(f"<U>{content}<E>")
            if add_generation_prompt:
                parts.append("<A>")
            return "".join(parts)

    tok2 = _TwoTokenEosTok(eos_id=2)
    fmt2 = build_multiturn_formatter(tok2, max_obs_tokens=20)
    assert fmt2.default_template.wrapper_prefix == "<M><E><U>"
    # Assistant ended with both [19, 2] (<M><E>): both must be dropped.
    obs_ids, _ = fmt2.format_observation(
        "ok",
        asst_ids=[10, 11, 19, 2],
        stop_token_ids=frozenset({2}),
    )
    assert obs_ids[0] == 3  # starts directly at <U>, no duplicate <M><E>

    # Large observation truncation produces exact <= max_obs_tokens with suffix intact.
    big_obs = "x" * 200_000
    big_ids, _ = fmt2.format_observation(
        big_obs,
        asst_ids=[10, 19, 2],
        stop_token_ids=frozenset({2}),
    )
    assert len(big_ids) == 20
    assert big_ids[0] == 3
    assert big_ids[-2:] == [2, 4]  # <E><A>

    # NumPy scalars + observation=None when done=True.
    raw = [
        {
            "observation": None,
            "done": np.bool_(True),
            "reward": np.float32(0.75),
        },
        rl_env.EnvStepOutput(
            observation="next",
            done=np.bool_(False),  # type: ignore[arg-type]
            reward=np.int64(2),  # type: ignore[arg-type]
        ),
    ]
    outs, valid, errs = rl_env.coerce_env_outputs(raw, 2, on_env_error="abort")
    assert errs == 0 and valid == [True, True]
    assert outs[0].observation == "" and outs[0].done is True
    assert outs[0].reward == pytest.approx(0.75)
    assert outs[1].done is False and outs[1].reward == pytest.approx(2.0)

    # observation=None when done=False is still refused.
    with pytest.raises(rl_env.EnvItemError, match="observation"):
        rl_env.coerce_env_outputs(
            [{"observation": None, "done": False, "reward": 0.0}],
            1,
            on_env_error="abort",
        )


def test_multiturn_unsupported_role_and_close_episodes_save_checkpoint(tmp_path):
    """Unsupported mid-run role follows on_env_error (and saves checkpoint on
    abort after step 0), and worker death before close_episodes saves checkpoint
    and preserves the root error."""

    class _NoToolTok(_ChatTok):
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, **kw
        ) -> str:
            for m in messages:
                if m["role"] == "tool":
                    raise ValueError("tool role unsupported")
            return super().apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                **kw,
            )

    tok = _NoToolTok(eos_id=2)

    def _eos_model(seed: int = 0):
        mdl, cfg_args = _tiny_dense(seed=seed)
        p0 = mx.array(tok.encode("<U>go<E><A>"), dtype=mx.int32)[None]
        h_dir = np.array(head_mod.trunk_hidden(mdl, p0)[0, -1], dtype=np.float32)
        h_dir = h_dir / max(float(np.linalg.norm(h_dir)), 1e-6)
        w_h = np.array(mdl.lm_head.weight, dtype=np.float32) * 0.25
        w_h[2, :] = h_dir * 4.0
        mdl.lm_head.weight = mx.array(w_h)
        mx.eval(mdl.parameters())
        return mdl, cfg_args

    # 1. Unsupported role at step 1 with on_env_error="abort": raises EnvItemError
    # advising role='user' AND writes a checkpoint for completed step 0.
    step_seen = [0]

    def _role_abort_env(items):
        cur_step = int(items[0].episode_id.split(":")[0])
        step_seen[0] = cur_step
        if cur_step == 0:
            return [
                rl_env.EnvStepOutput(
                    observation="", done=True, reward=float(it.sample_idx)
                )
                for it in items
            ]
        return [
            rl_env.EnvStepOutput(
                observation="bad", done=False, reward=0.5, role="tool"
            )
            for _ in items
        ]

    ckpt_role = tmp_path / "ckpt-role"
    m1, a1 = _eos_model(seed=1)
    with pytest.raises(rl_env.EnvItemError, match="Return role='user'"):
        rl_mod.train_rl_model(
            m1,
            tok,
            a1,
            prompts=[{"prompt": "go", "id": "p0"}],
            env_step_fn=_role_abort_env,
            config=rl_mod.RLConfig(
                algo="dr_grpo",
                steps=2,
                prompts_per_step=1,
                group_size=2,
                rollout_batch_size=2,
                micro_batch=1,
                max_completion_tokens=4,
                max_turns=3,
                max_obs_tokens=16,
                overlong_handling="keep",
                on_env_error="abort",
                grad_checkpoint=False,
                keys=lora_mod.LORA_KEYS,
                rank=2,
                learning_rate=1e-2,
                ckpt_dir=str(ckpt_role),
                save_every=25,
                seed=2,
            ),
        )
    assert (ckpt_role / "last" / "state.json").exists()

    # 2. Unsupported role with on_env_error="mask" and "zero" does not abort.
    fmt = build_multiturn_formatter(tok, max_obs_tokens=16)
    m2, a2 = _eos_model(seed=2)

    def _role_once(step: int, turn: int, items):
        return (
            [
                rl_env.EnvStepOutput(
                    observation="x",
                    done=False,
                    reward=0.5,
                    role="tool" if it.sample_idx == 0 else "user",
                )
                if turn == 0
                else rl_env.EnvStepOutput(observation="", done=True, reward=1.0)
                for it in items
            ],
            [True] * len(items),
            0,
        )

    role_logs: list[str] = []
    trajs_m, rew_m, val_m, errs_m, _, _ = rollout_multiturn_batch(
        m2,
        tok,
        a2,
        [{"prompt": "go"}],
        _role_once,
        fmt,
        group_size=2,
        max_turns=3,
        max_completion_tokens=4,
        rollout_batch_size=2,
        seed=1,
        step=0,
        greedy=True,
        on_env_error="mask",
        log_fn=role_logs.append,
    )
    assert errs_m == 1 and val_m == [False, True]
    assert trajs_m[0].finish_reason == "env_error"
    assert trajs_m[1].finish_reason == "env_done"
    assert len(role_logs) == 1 and "unsupported observation role 'tool'" in role_logs[0]

    trajs_z, rew_z, val_z, errs_z, _, _ = rollout_multiturn_batch(
        m2,
        tok,
        a2,
        [{"prompt": "go"}],
        _role_once,
        fmt,
        group_size=2,
        max_turns=3,
        max_completion_tokens=4,
        rollout_batch_size=2,
        seed=1,
        step=0,
        greedy=True,
        on_env_error="zero",
    )
    assert errs_z == 1 and val_z == [True, True]
    assert rew_z[0] == pytest.approx(0.0)  # failed turn reward zeroed
    assert trajs_z[0].finish_reason == "env_error"

    # 3. Worker dies right before close_episodes on step 1 -> raises EnvWorkerError
    # AND saves checkpoint for completed step 0, and preserves root error message.
    die_worker_py = tmp_path / "die_before_close.py"
    die_worker_py.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('type') == 'close_episodes':\n"
        "        continue\n"
        "    step = req['step']\n"
        "    n = len(req['items'])\n"
        "    resp = {'observations': [''] * n, 'dones': [True] * n, 'rewards': [float(i) for i in range(n)]}\n"
        "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "    if step >= 1:\n"
        "        sys.stdin.close()\n"
        "        sys.exit(17)\n",
        encoding="utf-8",
    )
    ckpt_close = tmp_path / "ckpt-close"
    m3, a3 = _eos_model(seed=3)
    with rl_env.EnvWorker(
        f"{sys.executable} {die_worker_py}", timeout=5.0
    ) as w_die:
        with pytest.raises(rl_env.EnvWorkerError):
            rl_mod.train_rl_model(
                m3,
                tok,
                a3,
                prompts=[{"prompt": "go", "id": "p0"}],
                env_worker=w_die,
                config=rl_mod.RLConfig(
                    algo="dr_grpo",
                    steps=3,
                    prompts_per_step=1,
                    group_size=2,
                    rollout_batch_size=2,
                    micro_batch=1,
                    max_completion_tokens=4,
                    max_turns=3,
                    max_obs_tokens=16,
                    overlong_handling="keep",
                    grad_checkpoint=False,
                    keys=lora_mod.LORA_KEYS,
                    rank=2,
                    learning_rate=1e-2,
                    ckpt_dir=str(ckpt_close),
                    save_every=25,
                    seed=3,
                ),
            )
        # First error message must be preserved if caller retries.
        with pytest.raises(rl_env.EnvWorkerError, match="previously failed \\("):
            w_die.start()
    assert (ckpt_close / "last" / "state.json").exists()
