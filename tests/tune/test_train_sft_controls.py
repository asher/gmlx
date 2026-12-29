"""Tests for gmlx train SFT controls (--mask-prompt, --thinking,
--reasoning-effort, --keys, --lr-schedule, --warmup-steps, --min-lr-ratio,
and --grad-clip)."""

from __future__ import annotations

import contextlib
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import gguf
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import pytest
from f32_exact import f32_exact

from gmlx._vendor.mlx_lm.models import llama
from gmlx._vendor.mlx_lm.tuner.datasets import (
    ChatDataset,
    CompletionsDataset,
    ConcatenatedDataset,
    TextDataset,
)
from gmlx.commands import train as train_cli
from gmlx.load import adapter
from gmlx.tune import sft

_REPO = Path(__file__).resolve().parents[2]
_FIXTURES = _REPO / "tests" / "fixtures"
_DS41_TMPL = _REPO / "gmlx" / "models" / "deepseek_v41" / "chat_template.jinja"


class _ByteBackend:
    bos_token_id = 1
    eos_token_id = 2
    eos_token_ids = [2]
    all_special_ids = [0, 1, 2, 3, 4]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|eot|>", i):
                ids.append(4)
                i += 7
            elif text.startswith("<|start|>", i):
                ids.append(3)
                i += 9
            else:
                ids.append(5 + (ord(text[i]) % 25))
                i += 1
        return [1, *ids] if add_special_tokens else ids


class _JinjaTokenizer:
    """Minimal byte-level tokenizer backed by a real Jinja chat template."""

    def __init__(self, chat_template: str):
        self._tokenizer = _ByteBackend()
        self.bos_token = ""
        self.eos_token = ""
        self.eos_token_id = 2
        self.chat_template = chat_template
        self.seen_kwargs: list[dict] = []
        self.seen_rendered: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = False, **kw
    ):
        from transformers.utils.chat_template_utils import render_jinja_template

        self.seen_kwargs.append(dict(kw))
        txt = render_jinja_template(
            [messages],
            chat_template=self.chat_template,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **kw,
        )[0][0]
        self.seen_rendered.append(txt)
        if tokenize:
            return self.encode(txt, add_special_tokens=True)
        return txt


class _MuseTokenizer(_JinjaTokenizer):
    """Minimal tokenizer with a Muse-style reasoning_effort template and <|eot|>."""

    TEMPLATE = (
        "{%- set eff = reasoning_effort | default('xhigh') -%}"
        "{%- set m = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        "{%- if eff not in m %}{{ raise_exception('bad effort: ' ~ eff) }}{% endif -%}"
        "Reasoning strength: {{ m[eff] }}.\n"
        "{% if tools is defined and tools %}TOOLS:{{ tools | length }}\n{% endif %}"
        "{% for msg in messages %}"
        "<|start|>{{ msg.role }}:"
        "{% if msg.get('reasoning_content') %}[R:{{ msg.reasoning_content }}]{% endif %}"
        "{{ msg.content }}<|eot|>"
        "{% endfor %}"
        "{%- if add_generation_prompt %}<|start|>assistant:{% endif %}"
    )

    def __init__(self, chat_template: str | None = None):
        super().__init__(self.TEMPLATE if chat_template is None else chat_template)


class _Qwen3Tokenizer(_JinjaTokenizer):
    """Minimal tokenizer matching Qwen3's enable_thinking generation-prompt behavior."""

    TEMPLATE = (
        "{%- for m in messages %}"
        "<|start|>{{ m.role }}:"
        "{% if m.role == 'assistant' %}<think></think>{% endif %}"
        "{{ m.content }}<|eot|>"
        "{% endfor %}"
        "{%- if add_generation_prompt %}<|start|>assistant:"
        "{% if enable_thinking is defined and not enable_thinking %}<think></think>{% endif %}"
        "{% endif %}"
    )

    def __init__(self):
        super().__init__(self.TEMPLATE)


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
    model = llama.Model(args)
    mx.eval(model.parameters())
    cfg = {
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": layers,
    }
    base_names = []
    for i in range(layers):
        base_names.extend(
            [
                f"blk.{i}.attn_q.weight",
                f"blk.{i}.attn_k.weight",
                f"blk.{i}.attn_v.weight",
                f"blk.{i}.attn_output.weight",
                f"blk.{i}.ffn_gate.weight",
                f"blk.{i}.ffn_up.weight",
                f"blk.{i}.ffn_down.weight",
            ]
        )
    return model, cfg, base_names


def _write_minimal_gguf(path, chat_template: str | None, arch: str = "llama") -> None:
    w = gguf.GGUFWriter(str(path), arch)
    w.add_name("tiny-sft-test")
    w.add_block_count(2)
    w.add_embedding_length(32)
    w.add_feed_forward_length(64)
    w.add_head_count(4)
    w.add_head_count_kv(2)
    w.add_context_length(128)
    if chat_template is not None:
        w.add_chat_template(chat_template)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.close()


def _chat_row(q: str = "hi", a: str = "ok") -> str:
    return (
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        )
        + "\n"
    )


def test_sft_config_keys_and_cli_refusals(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base.gguf"
    base.write_bytes(b"")
    data_chat = tmp_path / "chat"
    data_chat.mkdir()
    (data_chat / "train.jsonl").write_text(_chat_row(), encoding="utf-8")

    data_text = tmp_path / "text"
    data_text.mkdir()
    (data_text / "train.jsonl").write_text(
        json.dumps({"text": "plain text line"}) + "\n", encoding="utf-8"
    )

    data_text_val = tmp_path / "text_val"
    data_text_val.mkdir()
    (data_text_val / "train.jsonl").write_text(_chat_row(), encoding="utf-8")
    (data_text_val / "valid.jsonl").write_text(
        json.dumps({"text": "plain val line"}) + "\n", encoding="utf-8"
    )

    out = tmp_path / "out.gguf"

    def _never(*_a, **_k):
        raise AssertionError("train_lora must not run on invalid config")

    monkeypatch.setattr(train_cli, "train_lora", _never)

    bad_cli_cases = [
        (["--iters", "0"], "--iters"),
        (["--batch-size", "0"], "--batch-size"),
        (["--max-seq-length", "1"], "--max-seq-length"),
        (["--iters", "10", "--warmup-steps", "10"], "--warmup-steps"),
        (["--iters", "10", "--warmup-steps", "-1"], "--warmup-steps"),
        (["--lr-schedule", "constant", "--min-lr-ratio", "0.05"], "--min-lr-ratio"),
        (["--lr-schedule", "cosine", "--min-lr-ratio", "1.5"], "--min-lr-ratio"),
        (["--lr-schedule", "cosine", "--min-lr-ratio", "-0.1"], "--min-lr-ratio"),
        (["--lr-schedule", "cosine", "--min-lr-ratio", "nan"], "--min-lr-ratio"),
        (["--grad-clip", "-0.1"], "--grad-clip"),
        (["--grad-clip", "nan"], "--grad-clip"),
        (["--learning-rate", "0"], "--learning-rate"),
        (["--learning-rate", "nan"], "--learning-rate"),
        (["--learning-rate", "inf"], "--learning-rate"),
        (["--keys", "self_attn.q_proj,lm_head"], "output head or embedding"),
        (["--keys", "self_attn.q_proj,model.embed_tokens"], "output head or embedding"),
        (["--keys", "model.output"], "output head or embedding"),
        (["--keys", "token_embd.weight"], "output head or embedding"),
        (["--reasoning-effort", "   "], "non-empty string"),
    ]
    for extra_flags, expected_err in bad_cli_cases:
        capsys.readouterr()
        rc = train_cli.cmd_train(
            [str(base), "--data", str(data_chat), "--adapter-out", str(out), *extra_flags]
        )
        err = capsys.readouterr().err
        assert rc == 2, f"expected rc=2 for {extra_flags}, got {rc}"
        assert expected_err in err, f"missing {expected_err!r} in stderr: {err!r}"

    # Empty --keys is refused at parse time.
    capsys.readouterr()
    with pytest.raises(SystemExit) as se:
        train_cli.cmd_train(
            [str(base), "--data", str(data_chat), "--adapter-out", str(out), "--keys", " , "]
        )
    assert se.value.code == 2 and "empty" in capsys.readouterr().err

    # Plain-text local dataset (both train.jsonl and valid.jsonl) refused before load.
    for dpath in (data_text, data_text_val):
        for extra_flags, match in [
            (["--mask-prompt"], "--mask-prompt"),
            (["--thinking", "off"], "--thinking"),
            (["--reasoning-effort", "low"], "--reasoning-effort"),
        ]:
            capsys.readouterr()
            rc = train_cli.cmd_train(
                [str(base), "--data", str(dpath), "--adapter-out", str(out), *extra_flags]
            )
            err = capsys.readouterr().err
            assert rc == 2
            assert match in err and "text" in err

    # Direct Python API train_lora also enforces local plain-text compat before preflight.
    monkeypatch.undo()
    monkeypatch.setattr(
        "gmlx.load.preflight.preflight",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("preflight ran")),
    )
    with pytest.raises(train_cli.TrainRefused, match="plain 'text'"):
        train_cli.train_lora(
            str(base), str(data_text), str(out), iters=1, mask_prompt=True
        )
    with pytest.raises(train_cli.TrainRefused, match="plain 'text'"):
        train_cli.train_lora(
            str(base), str(data_text_val), str(out), iters=1, reasoning_effort="low"
        )

    # Strict Python API validation on normalize_sft_keys and validate_sft_config.
    assert sft.normalize_sft_keys("self_attn.q_proj, mlp.down_proj") == (
        "self_attn.q_proj",
        "mlp.down_proj",
    )
    with pytest.raises(sft.SFTConfigError, match="strings"):
        sft.normalize_sft_keys([123])  # type: ignore[list-item]
    with pytest.raises(sft.SFTConfigError, match="empty"):
        sft.normalize_sft_keys([])
    for bad_key in ("output", "output.weight", "m.lm_head", "m.output.weight", "embed_tokens"):
        with pytest.raises(sft.SFTConfigError, match="output head or embedding"):
            sft.normalize_sft_keys([bad_key])

    base_kw = dict(
        iters=10,
        batch_size=2,
        max_seq_length=64,
        learning_rate=1e-4,
        dropout=0.0,
        grad_checkpoint=False,
    )
    for overrides, match in [
        ({"iters": 1.5}, "integer"),
        ({"iters": True}, "integer"),
        ({"batch_size": 0}, "at least 1"),
        ({"max_seq_length": 1}, "at least 2"),
        ({"dropout": 1.0}, "--dropout"),
        ({"dropout": -0.1}, "--dropout"),
        ({"learning_rate": True}, "finite number"),
        ({"lr_schedule": "linear"}, "--lr-schedule"),
        ({"thinking": "maybe"}, "--thinking"),
        ({"reasoning_effort": False}, "non-empty string"),
        ({"reasoning_effort": 0}, "non-empty string"),
        ({"reasoning_effort": 123}, "non-empty string"),
    ]:
        with pytest.raises(sft.SFTConfigError, match=match):
            sft.validate_sft_config(**{**base_kw, **overrides})  # type: ignore[arg-type]


def test_sft_template_controls_real_fixtures_and_preload(tmp_path, monkeypatch, capsys):
    # Real fixture matrix covering no-ops, fallbacks, conflicts, and valid combinations.
    matrix = [
        ("qwen3_template.jinja", "off", None, False, False, "without --mask-prompt"),
        ("qwen3_template.jinja", "off", None, True, True, ""),
        ("qwen35_template.jinja", "off", None, False, False, "without --mask-prompt"),
        ("qwen35_template.jinja", "off", None, True, True, ""),
        ("nemotron_bolt_template.jinja", "off", None, False, False, "without --mask-prompt"),
        ("nemotron_bolt_template.jinja", "off", None, True, True, ""),
        ("k2_horizon_template.jinja", None, "low", False, False, "no effect"),
        ("k2_horizon_template.jinja", None, "low", True, False, "no effect"),
        ("glm5_template.jinja", None, "low", False, True, ""),
        ("glm5_template.jinja", None, "max", False, True, ""),
        ("glm5_template.jinja", None, "medium", False, False, "falls back"),
        ("glm5_template.jinja", None, "bogus", False, False, "falls back"),
        ("deepseek_v4_template.jinja", None, "high", False, False, "no effect"),
        ("deepseek_v4_template.jinja", "on", "high", False, True, ""),
        ("deepseek_v4_template.jinja", "on", "max", False, True, ""),
        ("deepseek_v4_template.jinja", "on", "low", False, False, "falls back"),
        ("qwen4_template.jinja", "off", "high", False, False, "conflicting"),
        ("qwen4_template.jinja", "on", "off", False, False, "conflicting"),
        ("qwen4_template.jinja", "on", "low", False, True, ""),
        ("qwen4_template.jinja", "off", None, False, True, ""),
        ("inkling2_template.jinja", "off", "high", False, False, "conflicting"),
        ("inkling2_template.jinja", "off", None, False, True, ""),
        ("inkling2_template.jinja", None, "low", False, True, ""),
        ("muse_spark_template.jinja", None, "low", False, True, ""),
        ("muse_spark_template.jinja", None, "bogus", False, False, "Unsupported"),
        ("gemma4_12b_template.jinja", "off", None, False, True, ""),
        ("gptoss_template.jinja", "off", None, False, False, "no switch variable"),
        ("gptoss_template.jinja", None, "low", False, True, ""),
        ("hy4_flash_template.jinja", "on", "low", False, True, ""),
        ("hy4_flash_template.jinja", "on", "no_think", False, False, "conflicting"),
        ("hy4_flash_template.jinja", "off", "low", False, False, "conflicting"),
        ("minimax_m31_thinking.jinja", "on", None, False, False, "adaptive"),
    ]
    for fn, th, ef, mp, expect_ok, match in matrix:
        tmpl = (_FIXTURES / fn).read_text(encoding="utf-8")
        if expect_ok:
            extra = sft.validate_sft_template_controls(
                tmpl, thinking=th, reasoning_effort=ef, mask_prompt=mp
            )
            assert extra, f"expected non-empty kwargs for {fn} ({th}, {ef}, mp={mp})"
        else:
            with pytest.raises(sft.SFTConfigError, match=match) as ei:
                sft.validate_sft_template_controls(
                    tmpl, thinking=th, reasoning_effort=ef, mask_prompt=mp
                )
            msg = str(ei.value)
            assert "ignored" not in msg and "gmlx chat" not in msg

    # Bundled deepseek_v41 template: --thinking off + --reasoning-effort low is refused.
    ds41_tmpl = _DS41_TMPL.read_text(encoding="utf-8")
    with pytest.raises(sft.SFTConfigError, match="no effect"):
        sft.validate_sft_template_controls(
            ds41_tmpl, thinking="off", reasoning_effort="low"
        )
    assert sft.validate_sft_template_controls(
        ds41_tmpl, thinking="on", reasoning_effort="low"
    ) == {"enable_thinking": True, "reasoning_effort": "low"}

    # Template raising TemplateError on --thinking without --reasoning-effort is caught.
    strict_th_tmpl = (
        "{%- if enable_thinking is defined and not enable_thinking %}"
        "{{ raise_exception('no disable') }}{% endif %}"
        "{%- for m in messages %}{{ m.content }}{% endfor %}"
    )
    with pytest.raises(sft.SFTConfigError, match="no disable"):
        sft.validate_sft_template_controls(strict_th_tmpl, thinking="off")

    # Missing chat template refused for both controls.
    with pytest.raises(sft.SFTConfigError, match="no chat template"):
        sft.validate_sft_template_controls("", reasoning_effort="low")
    with pytest.raises(sft.SFTConfigError, match="no chat template"):
        sft.validate_sft_template_controls("", thinking="off")

    # Pre-load checks on real minimal GGUF headers (no load_model reached on bad config).
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text(_chat_row(), encoding="utf-8")

    load_called: list[bool] = []

    def _fail_load(*_a, **_kw):
        load_called.append(True)
        raise RuntimeError("load_reached")

    monkeypatch.setattr("gmlx.load.loader.load_model", _fail_load)

    # Strict template GGUF refuses bogus effort before load (rc=2, no traceback).
    g_strict = tmp_path / "strict.gguf"
    _write_minimal_gguf(g_strict, _MuseTokenizer.TEMPLATE)
    capsys.readouterr()
    rc = train_cli.cmd_train(
        [
            str(g_strict),
            "--data",
            str(data_dir),
            "--adapter-out",
            str(tmp_path / "a.gguf"),
            "--reasoning-effort",
            "bogus",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2 and not load_called
    assert "error:" in err and "bad effort: bogus" in err and "Traceback" not in err

    # Template-less GGUF on disk refuses BEFORE load for --thinking AND for --mask-prompt alone.
    g_notmpl = tmp_path / "notmpl.gguf"
    _write_minimal_gguf(g_notmpl, None)
    for flag in (["--thinking", "off"], ["--mask-prompt"]):
        capsys.readouterr()
        rc_nt = train_cli.cmd_train(
            [str(g_notmpl), "--data", str(data_dir), "--adapter-out", str(tmp_path / "b.gguf"), *flag]
        )
        err_nt = capsys.readouterr().err
        assert rc_nt == 2 and not load_called and "no chat template" in err_nt

    # deepseek41 bundled-template-first pre-load check (both directions).
    g_ds_perm = tmp_path / "ds41_perm.gguf"
    _write_minimal_gguf(
        g_ds_perm,
        "{%- set e = reasoning_effort | default('high') -%}"
        "{%- for m in messages %}{{ e }}:{{ m.content }}{% endfor %}",
        arch="deepseek41",
    )
    monkeypatch.setattr(
        "gmlx.load.preflight.preflight",
        lambda path, **_kw: SimpleNamespace(arch="deepseek41", shards=[str(path)]),
    )
    capsys.readouterr()
    rc_ds_bad = train_cli.cmd_train(
        [
            str(g_ds_perm),
            "--data",
            str(data_dir),
            "--adapter-out",
            str(tmp_path / "c.gguf"),
            "--reasoning-effort",
            "medium",
        ]
    )
    err_ds_bad = capsys.readouterr().err
    assert rc_ds_bad == 2 and not load_called and "error:" in err_ds_bad

    g_ds_noeff = tmp_path / "ds41_noeff.gguf"
    _write_minimal_gguf(
        g_ds_noeff,
        "{%- for m in messages %}{{ m.content }}{% endfor %}",
        arch="deepseek41",
    )
    with pytest.raises(RuntimeError, match="load_reached"):
        train_cli.train_lora(
            str(g_ds_noeff),
            str(data_dir),
            str(tmp_path / "d.gguf"),
            iters=1,
            reasoning_effort="high",
        )
    assert load_called, "bundled deepseek41 template must accept high before load"


def test_templated_datasets_mask_prompt_tools_and_history_guards():
    tok = _MuseTokenizer()
    extra = sft.validate_sft_template_controls(tok.chat_template, reasoning_effort="low")
    row_mt = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "write kernel"},
            {"role": "assistant", "reasoning_content": "try 0", "content": "buggy"},
            {"role": "user", "content": "failed on case 1"},
            {"role": "assistant", "reasoning_content": "fix 1", "content": "fixed"},
        ],
        "tools": [{"type": "function", "function": {"name": "run"}}],
    }
    raw_chat = ChatDataset([row_mt], tok, mask_prompt=True)
    wrapped = sft.wrap_sft_dataset(
        raw_chat, tok, mask_prompt=True, template_kwargs=extra, max_seq_length=256
    )
    tokens, offset = wrapped.process(wrapped[0])
    # Single BOS, ends on <|eot|> (id 4), NOT eos_token_id (id 2), and tools passed through.
    assert tokens[0] == 1 and tokens[1] != 1
    assert tokens[-1] == 4
    assert tok.seen_rendered[0].startswith("Reasoning strength: 8.\nTOOLS:1\n")
    # Prefix ends right after final <|start|>assistant: (masking system + turn 0 + feedback).
    prefix_ids = tok.encode(tok.seen_rendered[2], add_special_tokens=True)
    assert offset == len(prefix_ids)
    assert tokens[:offset] == prefix_ids
    assert "buggy" in tok.seen_rendered[2]
    assert "failed on case 1" in tok.seen_rendered[2]
    assert "fixed" not in tok.seen_rendered[2]

    # mask_prompt=False returns offset == 0 for both ChatDataset and CompletionsDataset.
    wrapped_unmasked = sft.wrap_sft_dataset(
        ChatDataset([row_mt], tok, mask_prompt=False),
        tok,
        mask_prompt=False,
        template_kwargs=extra,
    )
    _t_u, off_u = wrapped_unmasked.process(wrapped_unmasked[0])
    assert off_u == 0
    wrapped_comp_unmasked = sft.wrap_sft_dataset(
        CompletionsDataset([{"prompt": "q", "completion": "a"}], tok, "prompt", "completion", False),
        tok,
        mask_prompt=False,
        template_kwargs=extra,
    )
    _ct_u, coff_u = wrapped_comp_unmasked.process(wrapped_comp_unmasked[0])
    assert coff_u == 0

    # Prompt/completion dataset with --thinking off on Qwen3-style template:
    # enable_thinking=False extends the masked prefix across <think></think>.
    q3 = _Qwen3Tokenizer()
    q3_extra = sft.validate_sft_template_controls(
        q3.chat_template, thinking="off", mask_prompt=True
    )
    raw_comp = CompletionsDataset(
        [{"prompt": "q", "completion": "a"}], q3, "prompt", "completion", True
    )
    wrapped_comp = sft.wrap_sft_dataset(
        raw_comp, q3, mask_prompt=True, template_kwargs=q3_extra, max_seq_length=128
    )
    ctoks, coff = wrapped_comp.process(wrapped_comp[0])
    expected_prefix = q3.encode(
        "<|start|>user:q<|eot|><|start|>assistant:<think></think>", add_special_tokens=True
    )
    assert coff == len(expected_prefix)
    assert ctoks[:coff] == expected_prefix
    assert ctoks[coff:] == q3.encode("a<|eot|>", add_special_tokens=False)
    assert all(kw == {"enable_thinking": False} for kw in q3.seen_kwargs)

    # Divergent generation-prompt template (like Gemma 4 12B, where add_generation_prompt
    # emits an extra thought tag omitted by plain assistant replies): longest-common-prefix
    # masking must not overshoot into completion tokens.
    div_tok = _JinjaTokenizer(
        "{%- for m in messages %}<|start|>{{ m.role }}:{{ m.content }}<|eot|>{% endfor %}"
        "{%- if add_generation_prompt %}<|start|>assistant:<thought></thought>{% endif %}"
    )
    div_comp = sft.wrap_sft_dataset(
        CompletionsDataset([{"prompt": "q", "completion": "a"}], div_tok, "prompt", "completion", True),
        div_tok,
        mask_prompt=True,
        max_seq_length=128,
    )
    dtoks, doff = div_comp.process(div_comp[0])
    div_expected = div_tok.encode(
        "<|start|>user:q<|eot|><|start|>assistant:", add_special_tokens=True
    )
    assert doff == len(div_expected)
    assert dtoks[:doff] == div_expected
    assert dtoks[doff:] == div_tok.encode("a<|eot|>", add_special_tokens=False)

    # Guard: prompt exceeding max_seq_length refused on both ChatDataset and CompletionsDataset.
    tight_chat = sft.wrap_sft_dataset(
        raw_chat, tok, mask_prompt=True, template_kwargs=extra, max_seq_length=offset
    )
    with pytest.raises(sft.SFTConfigError, match="leaves no completion tokens"):
        tight_chat.process(tight_chat[0])
    tight_comp = sft.wrap_sft_dataset(
        raw_comp, q3, mask_prompt=True, template_kwargs=q3_extra, max_seq_length=coff
    )
    with pytest.raises(sft.SFTConfigError, match="leaves no completion tokens"):
        tight_comp.process(tight_comp[0])

    # Guard: empty messages, 1-message [assistant], non-assistant final role, zero completion tokens.
    for bad_msgs, match in [
        ([], "empty or non-list 'messages'"),
        ([{"role": "assistant", "content": "solo"}], "at least one prompt message"),
        ([{"role": "user", "content": "only user"}], "end with an 'assistant' turn"),
    ]:
        w_bad = sft.wrap_sft_dataset(
            ChatDataset([{"messages": bad_msgs}], tok, mask_prompt=True),
            tok,
            mask_prompt=True,
            template_kwargs=extra,
        )
        with pytest.raises(sft.SFTConfigError, match=match):
            w_bad.process(w_bad[0])

    zero_comp_tok = _JinjaTokenizer(
        "{%- for m in messages %}<|start|>{{ m.role }}:{{ m.content }}{% endfor %}"
        "{%- if add_generation_prompt %}<|start|>assistant:{% endif %}"
    )
    w_zero = sft.wrap_sft_dataset(
        ChatDataset(
            [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}]}],
            zero_comp_tok,
            mask_prompt=True,
        ),
        zero_comp_tok,
        mask_prompt=True,
    )
    with pytest.raises(sft.SFTConfigError, match="zero completion tokens"):
        w_zero.process(w_zero[0])

    # Guard: history-rewriting templates (gptoss and kimi_k25 tool trajectories) are refused
    # instead of silently unmasking prior assistant and tool turns.
    tc_row = {
        "messages": [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "thinking": "t1",
                "reasoning_content": "t1",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": {"x": 1}},
                    }
                ],
            },
            {"role": "tool", "name": "f", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "thinking": "t2", "reasoning_content": "t2", "content": "done"},
        ]
    }
    for fn in ("gptoss_template.jinja", "kimi_k25_template.jinja"):
        htok = _JinjaTokenizer((_FIXTURES / fn).read_text(encoding="utf-8"))
        w_hist = sft.wrap_sft_dataset(
            ChatDataset([tc_row], htok, mask_prompt=True), htok, mask_prompt=True
        )
        with pytest.raises(sft.SFTConfigError, match="rewrote earlier conversation turns"):
            w_hist.process(w_hist[0])

    # Guard: TextDataset refused for both mask_prompt=True and template_kwargs (also inside ConcatenatedDataset).
    txt_ds = TextDataset([{"text": "hi"}], tok)
    with pytest.raises(sft.SFTConfigError, match="--mask-prompt"):
        sft.wrap_sft_dataset(txt_ds, tok, mask_prompt=True)
    concat = ConcatenatedDataset([raw_chat, txt_ds])
    with pytest.raises(sft.SFTConfigError, match="plain 'text'"):
        sft.wrap_sft_dataset(concat, tok, mask_prompt=False, template_kwargs=extra)

    # Guard: tokenizer without chat_template refused in wrap_sft_dataset.
    no_tmpl_tok = SimpleNamespace(chat_template=None)
    with pytest.raises(sft.SFTConfigError, match="no chat template"):
        sft.wrap_sft_dataset(raw_chat, no_tmpl_tok, mask_prompt=True)


@f32_exact
def test_lr_schedule_and_clipped_adam():
    assert sft.build_sft_lr_schedule(1e-4, iters=10, lr_schedule="constant", warmup_steps=0) == 1e-4

    sched_cw = sft.build_sft_lr_schedule(3e-3, iters=6, lr_schedule="constant", warmup_steps=3)
    assert callable(sched_cw)
    vals_cw = [float(sched_cw(i)) for i in range(6)]
    assert vals_cw == pytest.approx([1e-3, 2e-3, 3e-3, 3e-3, 3e-3, 3e-3], rel=1e-5)

    sched_c = sft.build_sft_lr_schedule(
        1e-2, iters=5, lr_schedule="cosine", warmup_steps=0, min_lr_ratio=0.1
    )
    assert callable(sched_c)
    vals_c = [float(sched_c(i)) for i in range(5)]
    assert vals_c[0] == pytest.approx(1e-2, rel=1e-5)
    assert vals_c[-1] == pytest.approx(1e-3, rel=1e-5)
    assert vals_c == sorted(vals_c, reverse=True)

    sched_cwu = sft.build_sft_lr_schedule(
        1e-2, iters=10, lr_schedule="cosine", warmup_steps=3, min_lr_ratio=0.1
    )
    assert callable(sched_cwu)
    vals_cwu = [float(sched_cwu(i)) for i in range(10)]
    assert vals_cwu[0] == pytest.approx(1e-2 / 3.0, rel=1e-5)
    assert vals_cwu[2] == pytest.approx(1e-2, rel=1e-5)
    assert vals_cwu[3] < vals_cwu[2]
    assert vals_cwu[-1] == pytest.approx(1e-3, rel=1e-5)

    sched_1 = sft.build_sft_lr_schedule(1e-3, iters=1, lr_schedule="cosine", warmup_steps=0)
    assert callable(sched_1) and float(sched_1(0)) == pytest.approx(1e-3, rel=1e-5)

    # ClippedAdam matches manual optim.clip_grad_norm inside mx.compile.
    mx.random.seed(7)
    m_auto = nn.Linear(4, 4)
    m_ref = nn.Linear(4, 4)
    m_ref.update(m_auto.parameters())
    mx.eval(m_auto.parameters(), m_ref.parameters())

    opt_auto = sft.build_sft_optimizer(
        learning_rate=1e-2,
        iters=4,
        lr_schedule="cosine",
        warmup_steps=1,
        min_lr_ratio=0.2,
        grad_clip=0.25,
    )
    opt_ref = optim.Adam(
        learning_rate=sft.build_sft_lr_schedule(
            1e-2, iters=4, lr_schedule="cosine", warmup_steps=1, min_lr_ratio=0.2
        )
    )
    x = mx.ones((2, 4)) * 5.0
    loss_fn = lambda model: mx.sum((model(x) - 20.0) ** 2)
    vg_auto = nn.value_and_grad(m_auto, loss_fn)
    vg_ref = nn.value_and_grad(m_ref, loss_fn)
    state = [m_auto.state, opt_auto.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step_auto():
        lv, g = vg_auto(m_auto)
        opt_auto.update(m_auto, g)
        return lv

    for _ in range(4):
        step_auto()
        mx.eval(state)
        _, g_ref = vg_ref(m_ref)
        g_clip, norm = optim.clip_grad_norm(g_ref, max_norm=0.25)
        assert float(norm) > 0.25
        opt_ref.update(m_ref, g_clip)
        mx.eval(m_ref.state, opt_ref.state)

    assert mx.allclose(m_auto.weight, m_ref.weight, atol=1e-5)
    assert mx.allclose(m_auto.bias, m_ref.bias, atol=1e-5)
    assert opt_auto.learning_rate.item() == pytest.approx(2e-3, rel=1e-4)


def test_train_lora_end_to_end_masked_keys_schedule_clip_and_guards(tmp_path, monkeypatch, capsys):
    import gmlx._vendor.mlx_lm.tuner.trainer as trainer
    import gmlx.load.loader as loader
    import gmlx.load.loadlog as loadlog
    import gmlx.load.preflight as preflight
    import gmlx.tune.attention as attention
    import gmlx.tune.gdn as gdn

    data_dir = tmp_path / "sft_data"
    data_dir.mkdir()
    rows = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"task {i}"},
                {"role": "assistant", "reasoning_content": "draft", "content": "err"},
                {"role": "user", "content": "fix err"},
                {"role": "assistant", "reasoning_content": "ok", "content": f"ans {i}"},
            ]
        }
        for i in range(4)
    ]
    (data_dir / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (data_dir / "valid.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows[:2]), encoding="utf-8"
    )

    model, cfg, base_names = _tiny_llama()
    tok = _MuseTokenizer()
    monkeypatch.setattr(
        preflight, "preflight", lambda p, hf_source=None: SimpleNamespace(arch="llama")
    )
    monkeypatch.setattr(adapter, "base_tensor_names", lambda p: list(base_names))
    monkeypatch.setattr(loadlog, "load_ui", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (model, cfg, tok))
    monkeypatch.setattr(attention, "install_training_attention", lambda m: (lambda: None))
    monkeypatch.setattr(gdn, "install_training_gdn", lambda m: None)

    seen_run: dict = {}
    real_train = trainer.train

    def _spy_train(m, opt, tr_ds, va_ds, args, loss=None):
        seen_run["opt"] = opt
        seen_run["loss"] = loss
        seen_run["train_item0"] = tr_ds[0]
        seen_run["val_item0"] = va_ds[0]
        real_train(m, opt, tr_ds, va_ds, args=args, loss=loss)
        seen_run["final_lr"] = opt.learning_rate.item()

    monkeypatch.setattr(trainer, "train", _spy_train)

    # Also test ~ expansion on --data via HOME=tmp_path.
    monkeypatch.setenv("HOME", str(tmp_path))
    out_path = str(tmp_path / "trained.gguf")
    written, n_mod = train_cli.train_lora(
        "base.gguf",
        "~/sft_data",
        out_path,
        iters=4,
        batch_size=2,
        num_layers=2,
        rank=2,
        scale=4.0,
        learning_rate=5e-3,
        max_seq_length=160,
        val_batches=1,
        steps_per_report=2,
        steps_per_eval=4,
        keys=("self_attn.q_proj", "mlp.down_proj"),
        mask_prompt=True,
        reasoning_effort="low",
        lr_schedule="cosine",
        warmup_steps=1,
        min_lr_ratio=0.2,
        grad_clip=0.5,
    )
    assert written == out_path and n_mod == 4
    # Verify custom padding-free loss, schedule, and clipping reached trainer.train.
    assert seen_run["loss"] is sft.sft_loss
    assert seen_run["opt"]._max_norm == pytest.approx(0.5)
    assert seen_run["final_lr"] == pytest.approx(5e-3 * 0.2, rel=1e-4)
    # Verify mask_prompt produced non-zero offsets on BOTH train and val datasets.
    assert 0 < seen_run["train_item0"][1] < len(seen_run["train_item0"][0])
    assert 0 < seen_run["val_item0"][1] < len(seen_run["val_item0"][0])
    assert tok.seen_kwargs and all(
        kw == {"reasoning_effort": "low"} for kw in tok.seen_kwargs
    )
    assert tok.seen_rendered and all(
        r.startswith("Reasoning strength: 8.\n") for r in tok.seen_rendered
    )

    plan = adapter.load_lora_adapter(out_path)
    assert set(plan.modules) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.mlp.down_proj",
    }

    # Post-load guards: prevent trainer.train from ever running on invalid configs/rows.
    monkeypatch.setattr(
        trainer, "train", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("train ran"))
    )

    # 1. Partial typo or bare suffix in --keys refuses cleanly before training.
    m2, cfg2, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m2, cfg2, tok))
    with pytest.raises(train_cli.TrainRefused, match="mlp.down_porj"):
        train_cli.train_lora(
            "base.gguf",
            str(data_dir),
            str(tmp_path / "bad_typo.gguf"),
            iters=1,
            batch_size=2,
            keys=("self_attn.q_proj", "mlp.down_porj"),
        )
    m2b, cfg2b, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m2b, cfg2b, tok))
    with pytest.raises(train_cli.TrainRefused, match="q_proj"):
        train_cli.train_lora(
            "base.gguf",
            str(data_dir),
            str(tmp_path / "bad_suffix.gguf"),
            iters=1,
            batch_size=2,
            keys=("self_attn.q_proj", "q_proj"),
        )

    # 2. Non-linear container key (self_attn) refuses cleanly as TrainRefused (no raw traceback).
    m3, cfg3, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m3, cfg3, tok))
    with pytest.raises(train_cli.TrainRefused, match="Can't convert layer"):
        train_cli.train_lora(
            "base.gguf",
            str(data_dir),
            str(tmp_path / "bad_container.gguf"),
            iters=1,
            batch_size=2,
            keys=("self_attn",),
        )

    # 3. Tight max_seq_length with mask_prompt refuses eagerly BEFORE trainer.train.
    m4, cfg4, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m4, cfg4, tok))
    with pytest.raises(train_cli.TrainRefused, match="leaves no completion tokens"):
        train_cli.train_lora(
            "base.gguf",
            str(data_dir),
            str(tmp_path / "bad_len.gguf"),
            iters=1,
            batch_size=2,
            max_seq_length=8,
            mask_prompt=True,
            reasoning_effort="low",
        )

    # 4. Post-load --thinking without --mask-prompt on Qwen3 refuses cleanly.
    m5, cfg5, _ = _tiny_llama()
    q3_tok = _Qwen3Tokenizer()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m5, cfg5, q3_tok))
    with pytest.raises(train_cli.TrainRefused, match="without --mask-prompt"):
        train_cli.train_lora(
            "base.gguf",
            str(data_dir),
            str(tmp_path / "bad_th.gguf"),
            iters=1,
            batch_size=2,
            mask_prompt=False,
            thinking="off",
        )

    # 5. Dataset smaller than --batch-size refuses cleanly as TrainRefused.
    m6, cfg6, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m6, cfg6, tok))
    with pytest.raises(train_cli.TrainRefused, match="fewer than --batch-size"):
        train_cli.train_lora(
            "base.gguf",
            str(data_dir),
            str(tmp_path / "bad_bs.gguf"),
            iters=1,
            batch_size=8,
            mask_prompt=True,
            reasoning_effort="low",
        )

    # 6. Malformed rows (missing 'messages' on row 2, null content on row 2, and bad
    # valid.jsonl row 2) fail eagerly BEFORE trainer.train with split + 1-based row number.
    bad_missing = tmp_path / "bad_missing"
    bad_missing.mkdir()
    (bad_missing / "train.jsonl").write_text(
        _chat_row("ok1", "a1") + json.dumps({"wrong_key": "oops"}) + "\n",
        encoding="utf-8",
    )
    m7, cfg7, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m7, cfg7, tok))
    with pytest.raises(train_cli.TrainRefused, match=r"train row 2:.*missing required key"):
        train_cli.train_lora(
            "base.gguf",
            str(bad_missing),
            str(tmp_path / "out_missing.gguf"),
            iters=1,
            batch_size=2,
            mask_prompt=True,
        )
    # Also fails cleanly on row 2 when no SFT flags are set (plain ChatDataset path).
    m7b, cfg7b, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m7b, cfg7b, tok))
    with pytest.raises(train_cli.TrainRefused, match=r"train row 2:.*missing required key"):
        train_cli.train_lora(
            "base.gguf",
            str(bad_missing),
            str(tmp_path / "out_missing_plain.gguf"),
            iters=1,
            batch_size=2,
        )

    bad_null = tmp_path / "bad_null"
    bad_null.mkdir()
    (bad_null / "train.jsonl").write_text(
        _chat_row("ok1", "a1")
        + json.dumps(
            {
                "messages": [
                    {"role": "user", "content": None},
                    {"role": "assistant", "content": "a2"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    m8, cfg8, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m8, cfg8, tok))
    with pytest.raises(train_cli.TrainRefused, match=r"train row 2:.*null"):
        train_cli.train_lora(
            "base.gguf",
            str(bad_null),
            str(tmp_path / "out_null.gguf"),
            iters=1,
            batch_size=2,
            mask_prompt=True,
        )

    bad_val = tmp_path / "bad_val"
    bad_val.mkdir()
    (bad_val / "train.jsonl").write_text(
        _chat_row("ok1", "a1") + _chat_row("ok2", "a2"), encoding="utf-8"
    )
    (bad_val / "valid.jsonl").write_text(
        _chat_row("v1", "a1")
        + json.dumps({"messages": [{"role": "user", "content": "no assistant"}]})
        + "\n",
        encoding="utf-8",
    )
    m9, cfg9, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m9, cfg9, tok))
    with pytest.raises(train_cli.TrainRefused, match=r"valid row 2:.*assistant"):
        train_cli.train_lora(
            "base.gguf",
            str(bad_val),
            str(tmp_path / "out_val.gguf"),
            iters=1,
            batch_size=2,
            mask_prompt=True,
        )


@f32_exact
def test_sft_loss_excludes_padding_tokens():
    from mlx.utils import tree_flatten

    model, _cfg, _names = _tiny_llama(vocab=32, hidden=16, layers=1)
    seq = [1, 5, 6, 7, 8, 4]
    seq_len = len(seq)

    batch_unpadded = mx.array([seq], dtype=mx.int32)
    batch_zero_pad = mx.array([seq + [0] * (33 - seq_len)], dtype=mx.int32)
    batch_noise_pad = mx.array(
        [seq + [19, 23, 17, 11] + [0] * (33 - seq_len - 4)], dtype=mx.int32
    )

    vg = nn.value_and_grad(model, sft.sft_loss)
    for offset, expected_ntoks in ((0, seq_len - 1), (3, seq_len - 3)):
        lengths = mx.array([[offset, seq_len]], dtype=mx.int32)
        (loss_u, n_u), g_u = vg(model, batch_unpadded, lengths)
        (loss_z, n_z), g_z = vg(model, batch_zero_pad, lengths)
        (loss_n, n_n), g_n = vg(model, batch_noise_pad, lengths)
        mx.eval(loss_u, n_u, loss_z, n_z, loss_n, n_n, g_u, g_z, g_n)

        assert int(n_u.item()) == expected_ntoks
        assert int(n_z.item()) == expected_ntoks
        assert int(n_n.item()) == expected_ntoks
        assert float(loss_z.item()) == pytest.approx(float(loss_u.item()), abs=1e-5)
        assert float(loss_n.item()) == pytest.approx(float(loss_u.item()), abs=1e-5)

        flat_u = dict(tree_flatten(g_u))
        flat_z = dict(tree_flatten(g_z))
        flat_n = dict(tree_flatten(g_n))
        for k in flat_u:
            assert mx.allclose(flat_z[k], flat_u[k], atol=1e-5), k
            assert mx.allclose(flat_n[k], flat_u[k], atol=1e-5), k


def test_templated_datasets_prevent_double_bos_and_validate_concatenated():
    class _BosBackend:
        bos_token_id = 1
        eos_token_id = 2
        eos_token_ids = [2]
        all_special_ids = [0, 1, 2, 3, 4]

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids: list[int] = []
            i = 0
            while i < len(text):
                if text.startswith("<|bos|>", i):
                    ids.append(1)
                    i += 7
                elif text.startswith("<|eot|>", i):
                    ids.append(4)
                    i += 7
                else:
                    ids.append(5 + (ord(text[i]) % 25))
                    i += 1
            return [1, *ids] if add_special_tokens else ids

    bos_tmpl = (
        "<|bos|>"
        "{%- for m in messages %}{{ m.role }}:{{ m.content }}<|eot|>{% endfor %}"
        "{%- if add_generation_prompt %}assistant:{% endif %}"
    )
    tok = _JinjaTokenizer(bos_tmpl)
    tok._tokenizer = _BosBackend()  # type: ignore[assignment]
    tok.bos_token = "<|bos|>"

    row = {
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ]
    }
    raw = ChatDataset([row], tok, mask_prompt=True)
    wrapped = sft.wrap_sft_dataset(raw, tok, mask_prompt=True, max_seq_length=64)
    tokens, offset = wrapped.process(wrapped[0])
    # Template already emits <|bos|> (id 1); encode_prompt must NOT prepend a second BOS.
    assert tokens[0] == 1 and tokens[1] != 1
    assert 0 < offset < len(tokens)
    # Raw tokenizer.encode(rendered, add_special_tokens=True) would have doubled BOS.
    raw_enc = tok.encode(tok.seen_rendered[0], add_special_tokens=True)
    assert raw_enc[:2] == [1, 1] and tokens == raw_enc[1:]

    # ConcatenatedDataset wrapping TemplatedChatDataset is eagerly validated with row numbers.
    bad_chat = ChatDataset([{"messages": [{"role": "user", "content": "no asst"}]}], tok, mask_prompt=True)
    concat = ConcatenatedDataset([raw, bad_chat])
    wrapped_concat = sft.wrap_sft_dataset(concat, tok, mask_prompt=True, max_seq_length=64)
    with pytest.raises(sft.SFTConfigError, match=r"train row 2:.*assistant"):
        sft.validate_and_cache_sft_dataset(wrapped_concat, split_name="train")


def test_bounded_eager_validation_short_rows_empty_text_and_broken_json(tmp_path, monkeypatch):
    import gmlx._vendor.mlx_lm.tuner.trainer as trainer
    import gmlx.load.loader as loader
    import gmlx.load.loadlog as loadlog
    import gmlx.load.preflight as preflight
    import gmlx.tune.attention as attention
    import gmlx.tune.gdn as gdn

    tok = _MuseTokenizer()
    extra = sft.validate_sft_template_controls(tok.chat_template, reasoning_effort="low")

    # 1. Bounded eager tokenization: checks structure on ALL rows, tokenizes only up to
    # eager_limit before step 1, and preserves 1-based row numbers on lazy tokenization errors.
    five_rows = [
        {
            "messages": [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": f"a{i}"},
            ]
        }
        for i in range(5)
    ]
    five_rows[3]["messages"][0]["content"] = "x" * 200  # exceeds max_seq_length=80 lazily
    ds5 = sft.wrap_sft_dataset(
        ChatDataset(five_rows, tok, mask_prompt=True),
        tok,
        mask_prompt=True,
        template_kwargs=extra,
        max_seq_length=80,
    )
    cached5 = sft.validate_and_cache_sft_dataset(ds5, split_name="train", eager_limit=2)
    assert cached5._proc_data[0] is not None and cached5._proc_data[1] is not None
    assert cached5._proc_data[2] is None and cached5._proc_data[3] is None
    with pytest.raises(sft.SFTConfigError, match=r"train row 4:.*leaves no completion tokens"):
        _ = cached5[3]

    # Structural error past eager_limit (row 5) is still caught up front before step 1.
    bad_struct_rows = [
        {
            "messages": [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": f"a{i}"},
            ]
        }
        for i in range(5)
    ]
    bad_struct_rows[4] = {"messages": [{"role": "user", "content": None}, {"role": "assistant", "content": "a"}]}
    ds_struct = sft.wrap_sft_dataset(
        ChatDataset(bad_struct_rows, tok, mask_prompt=False),
        tok,
        mask_prompt=False,
        template_kwargs=extra,
    )
    with pytest.raises(sft.SFTConfigError, match=r"train row 5:.*null"):
        sft.validate_and_cache_sft_dataset(ds_struct, split_name="train", eager_limit=2)

    # 2. Fewer than 2 tokens check is enforced on both Templated and plain TextDataset rows.
    class _OneTokTokenizer:
        eos_token_id = 1
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [1]

        def apply_chat_template(self, messages, tokenize: bool = False, **kw):
            return "" if not tokenize else [1]

    one_tok = _OneTokTokenizer()
    plain_short = TextDataset([{"text": "x"}], one_tok)  # type: ignore[arg-type]
    with pytest.raises(sft.SFTConfigError, match=r"train row 1:.*fewer than 2 tokens"):
        sft.validate_and_cache_sft_dataset(plain_short, split_name="train")
    chat_short = sft.TemplatedChatDataset(
        [{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}],
        one_tok,
        mask_prompt=False,
    )
    with pytest.raises(sft.SFTConfigError, match=r"train row 1:.*fewer than 2 tokens"):
        sft.validate_and_cache_sft_dataset(chat_short, split_name="train")

    # 3. Empty text row on row 7 gives clear row-numbered error (not IndexError).
    empty_txt_dir = tmp_path / "empty_txt"
    empty_txt_dir.mkdir()
    lines = [json.dumps({"text": f"hello {i}"}) for i in range(6)] + [json.dumps({"text": ""})]
    (empty_txt_dir / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Empty file, blank line 1, non-object line 1, and broken JSON on line 1/3.
    empty_file_dir = tmp_path / "empty_file"
    empty_file_dir.mkdir()
    (empty_file_dir / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(sft.SFTConfigError, match=r"train\.jsonl is empty"):
        sft.check_local_sft_dataset_compat(
            str(empty_file_dir), mask_prompt=False, thinking=None, reasoning_effort=None
        )

    blank_line1_dir = tmp_path / "blank_line1"
    blank_line1_dir.mkdir()
    (blank_line1_dir / "train.jsonl").write_text("\n" + _chat_row("a", "b"), encoding="utf-8")
    with pytest.raises(sft.SFTConfigError, match=r"train\.jsonl line 1: invalid JSON"):
        sft.check_local_sft_dataset_compat(
            str(blank_line1_dir), mask_prompt=False, thinking=None, reasoning_effort=None
        )

    scalar_dir = tmp_path / "scalar_line1"
    scalar_dir.mkdir()
    (scalar_dir / "train.jsonl").write_text("123\n", encoding="utf-8")
    with pytest.raises(sft.SFTConfigError, match=r"train\.jsonl line 1: expected a JSON object"):
        sft.check_local_sft_dataset_compat(
            str(scalar_dir), mask_prompt=False, thinking=None, reasoning_effort=None
        )

    broken1 = tmp_path / "broken1"
    broken1.mkdir()
    (broken1 / "train.jsonl").write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(sft.SFTConfigError, match=r"train\.jsonl line 1: invalid JSON"):
        sft.check_local_sft_dataset_compat(
            str(broken1), mask_prompt=False, thinking=None, reasoning_effort=None
        )

    broken3 = tmp_path / "broken3"
    broken3.mkdir()
    (broken3 / "train.jsonl").write_text(
        _chat_row("a", "b") + _chat_row("c", "d") + '{"messages": [bad}\n',
        encoding="utf-8",
    )

    model, cfg, base_names = _tiny_llama()
    monkeypatch.setattr(
        preflight, "preflight", lambda p, hf_source=None: SimpleNamespace(arch="llama")
    )
    monkeypatch.setattr(adapter, "base_tensor_names", lambda p: list(base_names))
    monkeypatch.setattr(loadlog, "load_ui", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (model, cfg, tok))
    monkeypatch.setattr(attention, "install_training_attention", lambda m: (lambda: None))
    monkeypatch.setattr(gdn, "install_training_gdn", lambda m: None)
    monkeypatch.setattr(
        trainer, "train", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("train ran"))
    )

    with pytest.raises(train_cli.TrainRefused, match=r"train row 7:.*non-empty string"):
        train_cli.train_lora(
            "base.gguf", str(empty_txt_dir), str(tmp_path / "o1.gguf"), iters=1, batch_size=2
        )

    m2, cfg2, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m2, cfg2, tok))
    with pytest.raises(train_cli.TrainRefused, match=r"train\.jsonl line 3: invalid JSON"):
        train_cli.train_lora(
            "base.gguf", str(broken3), str(tmp_path / "o2.gguf"), iters=1, batch_size=2
        )

    # 5. Lazy tokenization failure past eager_limit inside trainer.train converts to
    # TrainRefused (keeping row number) and restores training hooks.
    lazy_dir = tmp_path / "lazy_dir"
    lazy_dir.mkdir()
    (lazy_dir / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in five_rows), encoding="utf-8"
    )
    (lazy_dir / "valid.jsonl").write_text(_chat_row("v1", "a1"), encoding="utf-8")
    orig_validate = train_cli.validate_and_cache_sft_dataset
    monkeypatch.setattr(
        train_cli,
        "validate_and_cache_sft_dataset",
        lambda ds, *, split_name: orig_validate(ds, split_name=split_name, eager_limit=2),
    )
    restored: list[str] = []
    monkeypatch.setattr(
        attention,
        "install_training_attention",
        lambda m: (lambda: restored.append("attn")),
    )
    seen_val_len: list[int] = []

    def _touch_lazy_row(m, opt, tr_ds, va_ds, args, **kw):
        seen_val_len.append(len(va_ds))
        _ = tr_ds[3]

    monkeypatch.setattr(trainer, "train", _touch_lazy_row)
    m3, cfg3, _ = _tiny_llama()
    monkeypatch.setattr(loader, "load_model", lambda p, hf_source=None: (m3, cfg3, tok))
    with pytest.raises(train_cli.TrainRefused, match=r"train row 4:.*leaves no completion tokens"):
        train_cli.train_lora(
            "base.gguf",
            str(lazy_dir),
            str(tmp_path / "o3.gguf"),
            iters=1,
            batch_size=2,
            max_seq_length=80,
            mask_prompt=True,
            reasoning_effort="low",
            val_batches=0,
        )
    # --val-batches 0 also skips validation dataset wrapping/eval even when valid.jsonl exists.
    assert seen_val_len == [0]
    assert restored == ["attn"]


def test_cmd_train_forwards_all_sft_control_flags(tmp_path, monkeypatch):
    base = tmp_path / "base.gguf"
    base.write_bytes(b"")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text(_chat_row(), encoding="utf-8")
    seen: dict = {}

    def _fake_train(gguf_path, data, out_path, **kw):
        seen.update(kw)
        return out_path, 2

    monkeypatch.setattr(train_cli, "train_lora", _fake_train)
    rc = train_cli.cmd_train(
        [
            str(base),
            "--data",
            str(data_dir),
            "--adapter-out",
            str(tmp_path / "o.gguf"),
            "--iters",
            "20",
            "--keys",
            "self_attn.q_proj, mlp.down_proj",
            "--mask-prompt",
            "--thinking",
            "off",
            "--reasoning-effort",
            "low",
            "--lr-schedule",
            "cosine",
            "--warmup-steps",
            "3",
            "--min-lr-ratio",
            "0.05",
            "--grad-clip",
            "1.0",
        ]
    )
    assert rc == 0
    assert seen["keys"] == ("self_attn.q_proj", "mlp.down_proj")
    assert seen["mask_prompt"] is True
    assert seen["thinking"] == "off"
    assert seen["reasoning_effort"] == "low"
    assert seen["lr_schedule"] == "cosine"
    assert seen["warmup_steps"] == 3
    assert seen["min_lr_ratio"] == pytest.approx(0.05)
    assert seen["grad_clip"] == pytest.approx(1.0)
