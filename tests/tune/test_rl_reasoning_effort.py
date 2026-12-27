"""Tests for --reasoning-effort support in gmlx rl."""

from __future__ import annotations

import json

import gguf
import mlx.core as mx
import pytest

from gmlx._vendor.mlx_lm.models import llama
from gmlx.commands import rl as rl_cli
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt
from gmlx.tune.rl_env import EnvStepOutput
from gmlx.tune.rl_reward import validate_dpo_pair_items, validate_prompt_items


class _EffortBackend:
    eos_token_id = 2
    eos_token_ids = [2]
    all_special_ids = [0, 1, 2]

    def encode(self, text, add_special_tokens=True):
        ids = [3 + (ord(c) % 20) for c in text]
        return [1, *ids] if add_special_tokens else ids

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if skip_special_tokens and i in self.all_special_ids:
                continue
            out.append(chr(ord("a") + (int(i) % 26)))
        return "".join(out)


class _MuseGlimmerTokenizer:
    """Minimal tokenizer with a Muse Glimmer-style reasoning_strength template."""

    def __init__(self, eos_id: int = 99, chat_template: str | None = None):
        self._tokenizer = _EffortBackend()
        self.eos_token_id = eos_id
        self.eos_token_ids = {eos_id}
        self.chat_template = (
            "{%- set s = reasoning_strength | default('xhigh') -%}"
            "Reasoning strength: {{ s }}\n"
            "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}"
            "{%- if add_generation_prompt %}<|assistant|>{% endif %}"
            if chat_template is None
            else chat_template
        )
        self.seen_kwargs: list[dict] = []

    def encode(self, text, add_special_tokens=True):
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids, skip_special_tokens=False):
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kw
    ):
        self.seen_kwargs.append(dict(kw))
        strength = kw.get("reasoning_strength", "xhigh")
        strength_num = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}[strength]
        parts = [f"Reasoning strength: {strength_num}."]
        for m in messages:
            parts.append(f"<|{m['role']}|>{m['content']}<|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "".join(parts)


def _tiny_llama(vocab: int = 32, hidden: int = 32, layers: int = 2):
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


def _write_minimal_gguf(path, chat_template: str, arch: str = "llama") -> None:
    w = gguf.GGUFWriter(str(path), arch)
    w.add_name("tiny-effort-test")
    w.add_block_count(2)
    w.add_embedding_length(32)
    w.add_feed_forward_length(64)
    w.add_head_count(4)
    w.add_head_count_kv(2)
    w.add_context_length(128)
    w.add_chat_template(chat_template)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()


def test_reasoning_effort_refused_without_chat_template(tmp_path, capsys):
    cfg = rl_mod.RLConfig(reasoning_effort="low", apply_chat_template=False)
    with pytest.raises(ValueError, match="reasoning_effort"):
        rl_mod.validate_rl_config(cfg)
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_prompt_items(
            [{"prompt": "hi"}],
            reasoning_effort="low",
            apply_chat_template=False,
        )
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_dpo_pair_items(
            [{"prompt": "hi", "chosen": "a", "rejected": "b"}],
            reasoning_effort="low",
            apply_chat_template=False,
        )
    for bad in ("   ", False, 0, 123):
        with pytest.raises(ValueError, match="non-empty string"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(reasoning_effort=bad))  # type: ignore[arg-type]

    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    rfile = tmp_path / "rew.py"
    rfile.write_text("def score(meta, traj):\n    return 1.0\n", encoding="utf-8")
    capsys.readouterr()
    rc = rl_cli.cmd_rl(
        [
            "dummy.gguf",
            "--prompts",
            str(pfile),
            "--reward",
            f"{rfile}:score",
            "--adapter-out",
            str(tmp_path / "out.gguf"),
            "--no-chat-template",
            "--reasoning-effort",
            "low",
            "--no-ckpt",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "reasoning_effort" in err
    assert "--no-chat-template" in err


def test_reasoning_effort_refused_on_unsupported_templates(tmp_path, capsys):
    # 1. Template with no effort variable (Qwen3 style) - refusal reads as refusal, not warning
    qwen3_tmpl = (
        "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
        "{%- if enable_thinking %}<think>{% endif %}"
    )
    with pytest.raises(ValueError, match="no reasoning_effort variable") as ei_q3:
        rl_mod.validate_reasoning_effort_for_template("low", qwen3_tmpl)
    assert "no-op" not in str(ei_q3.value)

    # 2. Template reading unmapped thinking_effort (Kimi K3 style)
    kimi_tmpl = (
        "{%- set e = thinking_effort | default('high') -%}"
        "{%- for m in messages %}{{ m.content }}{% endfor %}"
    )
    with pytest.raises(ValueError, match="no reasoning_effort variable"):
        rl_mod.validate_reasoning_effort_for_template("low", kimi_tmpl)

    # 3. Dialect-rejected level (Qwen4 style: supports low/high, not medium)
    qwen4_tmpl = (
        "{%- set eff = reasoning_effort | default('high') -%}"
        "{%- if eff not in ['low', 'high'] %}{{ raise_exception('bad level') }}{% endif %}"
        "Reasoning effort is set to {{ eff }}."
        "{%- for m in messages %}{{ m.content }}{% endfor %}"
        "{%- if add_generation_prompt %}<think>{% endif %}"
    )
    with pytest.raises(ValueError) as ei_q4:
        rl_mod.validate_reasoning_effort_for_template("medium", qwen4_tmpl)
    assert "ignored" not in str(ei_q4.value)
    rl_mod.validate_reasoning_effort_for_template("low", qwen4_tmpl)

    # 4. Template raising TemplateError on unknown level (Hy4 / Beam / K2 Horizon style)
    strict_tmpl = (
        "{%- set eff = reasoning_effort | default('high') -%}"
        "{%- if eff not in ['low', 'high'] %}"
        "{{ raise_exception('unsupported effort: ' ~ eff) }}"
        "{%- endif %}"
        "{%- for m in messages %}{{ m.content }}{% endfor %}"
    )
    with pytest.raises(ValueError, match="unsupported effort: medium"):
        rl_mod.validate_reasoning_effort_for_template("medium", strict_tmpl)
    rl_mod.validate_reasoning_effort_for_template("low", strict_tmpl)

    # 5. Missing chat template
    with pytest.raises(ValueError, match="no chat template"):
        rl_mod.validate_reasoning_effort_for_template("low", "")

    # 6. End-to-end train_rl_model rejects unsupported level before wrapping/training
    model, args = _tiny_llama()
    tok_bad = _MuseGlimmerTokenizer(chat_template=strict_tmpl)
    with pytest.raises(ValueError, match="unsupported effort: medium"):
        rl_mod.train_rl_model(
            model,
            tok_bad,
            args,
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _m, _t: 1.0,
            config=rl_mod.RLConfig(
                steps=1,
                prompts_per_step=1,
                group_size=1,
                max_completion_tokens=4,
                rank=2,
                grad_checkpoint=False,
                reasoning_effort="medium",
            ),
        )

    # 7. CLI pre-load check on a real GGUF header returns rc=2 with clean error (no traceback)
    gpath = tmp_path / "strict.gguf"
    _write_minimal_gguf(gpath, strict_tmpl)
    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    rfile = tmp_path / "rew.py"
    rfile.write_text("def score(meta, traj):\n    return 1.0\n", encoding="utf-8")
    capsys.readouterr()
    rc = rl_cli.cmd_rl(
        [
            str(gpath),
            "--prompts",
            str(pfile),
            "--reward",
            f"{rfile}:score",
            "--adapter-out",
            str(tmp_path / "out.gguf"),
            "--reasoning-effort",
            "medium",
            "--no-ckpt",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "error:" in err
    assert "unsupported effort: medium" in err
    assert "Traceback" not in err


def test_reasoning_effort_preload_uses_bundled_template_for_deepseek41(
    tmp_path, monkeypatch, capsys
):
    from types import SimpleNamespace

    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    rfile = tmp_path / "rew.py"
    rfile.write_text("def score(meta, traj):\n    return 1.0\n", encoding="utf-8")

    # Case A (late-refusal regression): GGUF embeds a permissive template that accepts
    # "medium", while gmlx's bundled deepseek41 template rejects "medium" before load.
    g_perm = tmp_path / "ds41_permissive.gguf"
    _write_minimal_gguf(
        g_perm,
        "{%- set e = reasoning_effort | default('high') -%}"
        "{%- for m in messages %}{{ e }}:{{ m.content }}{% endfor %}",
        arch="deepseek41",
    )
    monkeypatch.setattr(
        "gmlx.load.preflight.preflight",
        lambda path, **_kw: SimpleNamespace(arch="deepseek41", shards=[str(path)]),
    )
    load_called = []
    monkeypatch.setattr(
        "gmlx.load.loader.load_model",
        lambda *_a, **_kw: (load_called.append(True), (_ for _ in ()).throw(RuntimeError("load_reached")))[1],
    )

    capsys.readouterr()
    rc = rl_cli.cmd_rl(
        [
            str(g_perm),
            "--prompts",
            str(pfile),
            "--reward",
            f"{rfile}:score",
            "--adapter-out",
            str(tmp_path / "out_a.gguf"),
            "--reasoning-effort",
            "medium",
            "--no-ckpt",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert not load_called, "medium must be refused before load_model via bundled deepseek41 template"
    assert "error:" in err
    assert "Traceback" not in err

    # Case B (wrong-refusal regression): GGUF embeds a template with NO effort variable,
    # while gmlx's bundled deepseek41 template accepts "high" -> must NOT refuse pre-load.
    g_noeff = tmp_path / "ds41_no_effort.gguf"
    _write_minimal_gguf(
        g_noeff,
        "{%- for m in messages %}{{ m.content }}{% endfor %}",
        arch="deepseek41",
    )
    load_called.clear()
    capsys.readouterr()
    rc_b = rl_cli.cmd_rl(
        [
            str(g_noeff),
            "--prompts",
            str(pfile),
            "--reward",
            f"{rfile}:score",
            "--adapter-out",
            str(tmp_path / "out_b.gguf"),
            "--reasoning-effort",
            "high",
            "--no-ckpt",
        ]
    )
    err_b = capsys.readouterr().err
    assert load_called, f"high should pass pre-load bundled deepseek41 check; got rc={rc_b} err={err_b!r}"


def test_reasoning_effort_fingerprint_mismatch_and_backcompat(tmp_path):
    def _fp(effort):
        cfg = rl_mod.RLConfig(reasoning_effort=effort)
        return rl_ckpt.rl_fingerprint(
            cfg,
            lora_mult=rl_mod._fingerprint_lora_mult(cfg),
            model_ident={"arch": "muse-glimmer"},
            prompts_hash="abc",
        )

    fp_none = _fp(None)
    fp_low = _fp("low")
    fp_med = _fp("medium")
    assert fp_none["reasoning_effort"] is None
    assert fp_low["reasoning_effort"] == "low"
    assert fp_none != fp_low != fp_med

    ckpt_dir = tmp_path / "ckpt"
    last = ckpt_dir / "last"
    last.mkdir(parents=True)
    (last / "state.json").write_text(
        json.dumps({"version": 1, "next_step": 1, "fingerprint": fp_low}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fingerprint mismatch.*reasoning_effort"):
        rl_ckpt.check_ckpt_fingerprint(ckpt_dir, fp_med)
    with pytest.raises(ValueError, match="fingerprint mismatch.*reasoning_effort"):
        rl_ckpt.check_ckpt_fingerprint(ckpt_dir, fp_none)

    # Older checkpoint without reasoning_effort matches default None.
    legacy_fp = dict(fp_none)
    legacy_fp.pop("reasoning_effort")
    (last / "state.json").write_text(
        json.dumps({"version": 1, "next_step": 1, "fingerprint": legacy_fp}),
        encoding="utf-8",
    )
    loaded = rl_ckpt.check_ckpt_fingerprint(ckpt_dir, fp_none)
    assert loaded["next_step"] == 1


def test_reasoning_effort_threads_through_rlvr_eval_multiturn_es_and_dpo():
    # 1. RLVR + eval
    model, args = _tiny_llama()
    tok = _MuseGlimmerTokenizer()
    seen_prompts: list[str] = []

    def _reward(_meta, traj):
        seen_prompts.append(traj.prompt_text)
        return 1.0

    rl_mod.train_rl_model(
        model,
        tok,
        args,
        prompts=[{"prompt": "train q"}],
        reward_fn=_reward,
        config=rl_mod.RLConfig(
            algo="dr_grpo",
            steps=1,
            prompts_per_step=1,
            group_size=2,
            max_completion_tokens=4,
            rank=2,
            grad_checkpoint=False,
            reasoning_effort="low",
            eval_prompts=[{"prompt": "eval q"}],
        ),
    )
    assert seen_prompts and all("Reasoning strength: 8." in p for p in seen_prompts)
    assert tok.seen_kwargs and all(
        kw == {"reasoning_strength": "low"} for kw in tok.seen_kwargs
    )

    # 2. Multi-turn RLVR + eval via train_rl_model (covers formatter, eval, and train env rollouts)
    model_mt, args_mt = _tiny_llama()
    tok_mt = _MuseGlimmerTokenizer()
    mt_prompts: list[str] = []

    def _env_step(items):
        out = []
        for it in items:
            mt_prompts.append(it.prompt_text)
            if it.turn == 0:
                out.append(EnvStepOutput(observation="try again", done=False, reward=0.0))
            else:
                out.append(EnvStepOutput(observation="", done=True, reward=1.0))
        return out

    rl_mod.train_rl_model(
        model_mt,
        tok_mt,
        args_mt,
        prompts=[{"prompt": "mt train q"}],
        env_step_fn=_env_step,
        config=rl_mod.RLConfig(
            algo="dr_grpo",
            steps=1,
            prompts_per_step=1,
            group_size=2,
            max_turns=2,
            max_obs_tokens=64,
            max_completion_tokens=3,
            rank=2,
            grad_checkpoint=False,
            reasoning_effort="low",
            eval_prompts=[{"prompt": "mt eval q"}],
            eval_every=1,
        ),
    )
    assert any("mt train q" in p for p in mt_prompts)
    assert any("mt eval q" in p for p in mt_prompts)
    assert all("Reasoning strength: 8." in p for p in mt_prompts)
    assert tok_mt.seen_kwargs and all(
        kw == {"reasoning_strength": "low"} for kw in tok_mt.seen_kwargs
    )

    # 3. ES single-turn + multi-turn via train_rl_model (covers ES env rollout + formatter + eval)
    model_es, args_es = _tiny_llama()
    tok_es = _MuseGlimmerTokenizer()
    es_prompts: list[str] = []
    rl_mod.train_rl_model(
        model_es,
        tok_es,
        args_es,
        prompts=[{"prompt": "es q"}],
        reward_fn=lambda _m, tr: (es_prompts.append(tr.prompt_text) or 1.0),
        config=rl_mod.RLConfig(
            algo="es",
            steps=1,
            prompts_per_step=1,
            group_size=1,
            es_pop=2,
            max_completion_tokens=3,
            reasoning_effort="low",
        ),
    )
    assert es_prompts and all("Reasoning strength: 8." in p for p in es_prompts)

    model_es_mt, args_es_mt = _tiny_llama()
    tok_es_mt = _MuseGlimmerTokenizer()
    es_mt_prompts: list[str] = []

    def _es_env(items):
        for it in items:
            es_mt_prompts.append(it.prompt_text)
        return [EnvStepOutput(observation="", done=True, reward=1.0) for _ in items]

    rl_mod.train_rl_model(
        model_es_mt,
        tok_es_mt,
        args_es_mt,
        prompts=[{"prompt": "es mt train"}],
        env_step_fn=_es_env,
        config=rl_mod.RLConfig(
            algo="es",
            steps=1,
            prompts_per_step=1,
            group_size=1,
            es_pop=2,
            max_turns=2,
            max_obs_tokens=64,
            max_completion_tokens=3,
            reasoning_effort="medium",
            eval_prompts=[{"prompt": "es mt eval"}],
            eval_every=1,
        ),
    )
    assert any("es mt train" in p for p in es_mt_prompts)
    assert any("es mt eval" in p for p in es_mt_prompts)
    assert all("Reasoning strength: 32." in p for p in es_mt_prompts)
    assert tok_es_mt.seen_kwargs and all(
        kw == {"reasoning_strength": "medium"} for kw in tok_es_mt.seen_kwargs
    )

    # 4. Offline DPO
    model_dpo, args_dpo = _tiny_llama()
    tok_dpo = _MuseGlimmerTokenizer()
    rl_mod.train_rl_model(
        model_dpo,
        tok_dpo,
        args_dpo,
        dpo_pairs=[{"prompt": "dpo q", "chosen": "yes", "rejected": "no"}],
        config=rl_mod.RLConfig(
            algo="dpo",
            steps=1,
            prompts_per_step=1,
            rank=2,
            grad_checkpoint=False,
            reasoning_effort="medium",
        ),
    )
    assert tok_dpo.seen_kwargs and all(
        kw == {"reasoning_strength": "medium"} for kw in tok_dpo.seen_kwargs
    )


def test_rl_cli_parses_reasoning_effort():
    parser = rl_cli._build_parser("gmlx rl")
    ns = parser.parse_args(
        ["m.gguf", "--adapter-out", "a.gguf", "--reasoning-effort", "low"]
    )
    assert ns.reasoning_effort == "low"
