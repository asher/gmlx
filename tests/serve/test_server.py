#!/usr/bin/env python3
"""Start-mode plumbing for the server CLI: single-model / discovery in-memory
config synthesis, the preload pick, mode mutual-exclusion, and `init` scaffold
write semantics (--force refusal, next-command hint). CPU-only - discovery is
faked so no GGUF is read and no server starts."""
from __future__ import annotations

import argparse
import importlib
import logging
import os
import stat
import sys
import types

import pytest

import gmlx.serve.server as srv  # noqa: E402
from gmlx.serve.lifecycle import reload_over_http as _RELOAD_OVER_HTTP  # noqa: E402
import gmlx.serve.patches as sp  # noqa: E402
from gmlx.serve.patches import observability as sp_obs  # noqa: E402
from gmlx.config import ConfigError, ModelCfg, ServerCfg, ServerDefaults  # noqa: E402


def _ns(**kw):
    """An argparse-namespace stand-in with the serve defaults filled in."""
    base = dict(model=None, config=None, models_dir=None, recursive=False,
                hf_cache=False, mmproj=None, hf_source=None, speculative=False,
                draft_gguf=None, adapter=None, chat_template=None, host=None,
                port=None, budget_gb=None, max_models=None, pin=[], max_tokens=None,
                api_key=None, no_auth=False, stt=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


# single-model mode
def test_single_model_cfg_derives_id_and_pins(tmp_path):
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g)))
    assert isinstance(cfg, ServerCfg)
    (mid, m), = cfg.models.items()
    assert mid == "qwen3.6-0.6b" or mid.startswith("qwen3")   # derived, slugified
    assert m.path == str(g.resolve()) or m.path == str(g)      # absolutised
    assert m.pin is True                                       # single model pinned
    assert cfg.defaults.model == mid                           # it is the default


def test_single_model_cfg_speculative_from_draft(tmp_path):
    g = tmp_path / "gemma-4-31B-it-Q6_K.gguf"
    d = tmp_path / "gemma-4-31B-it-assistant-Q8_0.gguf"
    g.write_text("x")
    d.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), draft_gguf=str(d)))
    (_, m), = cfg.models.items()
    assert m.speculative is True
    assert m.draft_gguf == str(d.resolve()) or m.draft_gguf == str(d)


def test_single_model_cfg_vlm_mmproj(tmp_path):
    g = tmp_path / "gemma-4-E4B-it-Q6_K.gguf"
    mm = tmp_path / "mmproj-gemma-4-E4B-it-bf16.gguf"
    g.write_text("x")
    mm.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), mmproj=str(mm)))
    (_, m), = cfg.models.items()
    assert m.mmproj and m.mmproj.endswith("mmproj-gemma-4-E4B-it-bf16.gguf")


def test_single_model_cfg_asr_flags(tmp_path):
    g = tmp_path / "granite-switch-4.1-8b-Q4_K_M.gguf"
    c = tmp_path / "speech" / "granite-speech-5.0-470m-turboctc.gguf"
    g.write_text("x")
    c.parent.mkdir()
    c.write_text("x")
    (_, m), = srv._single_model_cfg(_ns(model=str(g), asr=str(c))).models.items()
    assert m.asr == str(c)
    (_, m), = srv._single_model_cfg(_ns(model=str(g), no_asr=True)).models.items()
    assert m.asr is False
    (_, m), = srv._single_model_cfg(_ns(model=str(g))).models.items()
    assert m.asr is None
    flags = srv._bg_serve_args(_ns(model=str(g), asr=str(c)), None)
    assert flags[flags.index("--asr") + 1] == str(c)


def test_single_model_cfg_chat_template_rides_overrides(tmp_path):
    """--chat-template lands in the model's overrides and survives resolution onto
    the ResolvedModel (the same slot a config `overrides: {chat_template}` uses)."""
    from gmlx.config import resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), chat_template="/tmpl/x.jinja"))
    (mid, m), = cfg.models.items()
    assert m.overrides == {"chat_template": "/tmpl/x.jinja"}
    assert resolve_model(mid, cfg).chat_template == "/tmpl/x.jinja"


def test_single_model_cfg_thinking_flags_ride_overrides(tmp_path):
    """--thinking / --thinking-budget land on the same override slots a config
    sets (`thinking:` and sampling `thinking_budget:`) and resolve onto the
    ResolvedModel; 0 is a real budget, not "unset"."""
    from gmlx.config import resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), thinking="off", thinking_budget=0))
    (mid, m), = cfg.models.items()
    assert m.overrides == {"thinking": "off", "sampling": {"thinking_budget": 0}}
    rm = resolve_model(mid, cfg)
    assert rm.thinking == "off"
    assert rm.sampling["thinking_budget"] == 0
    cfg = srv._single_model_cfg(_ns(model=str(g), thinking_budget=512))
    (mid, m), = cfg.models.items()
    assert m.overrides == {"sampling": {"thinking_budget": 512}}
    assert resolve_model(mid, cfg).thinking is None


def _serve_args(*argv):
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    return ap.parse_args(list(argv))


def test_a_positional_model_runs_the_in_memory_prompt_cache(tmp_path, monkeypatch):
    """`gmlx serve model.gguf` resolves as a config whose only cache key is
    `server.cache.enabled: true`: the in-memory tiers, no SSD tier."""
    from gmlx.config import build_config, env_for, resolve_model
    monkeypatch.delenv("APC_ENABLED", raising=False)
    g = tmp_path / "Qwen3-0.6B-Q8_0.gguf"
    g.write_bytes(b"x")
    cfg = srv._single_model_cfg(_serve_args(str(g)))
    assert cfg.cache == {"enabled": True}
    (mid, _m), = cfg.models.items()
    env = env_for(resolve_model(mid, cfg))
    assert env["APC_ENABLED"] == "1" and "APC_DISK_PATH" not in env
    file_cfg = build_config({"server": {"cache": {"enabled": True}},
                             "models": {mid: {"path": str(g)}}})
    file_env = env_for(resolve_model(mid, file_cfg))
    apc = {k: v for k, v in env.items() if k.startswith("APC_")}
    assert apc == {k: v for k, v in file_env.items() if k.startswith("APC_")}


def test_no_prompt_cache_turns_a_positional_models_cache_off(tmp_path, monkeypatch):
    """--no-prompt-cache wins over an APC_ENABLED in the environment and
    survives the background re-exec."""
    from gmlx.config import env_for, resolve_model
    monkeypatch.setenv("APC_ENABLED", "1")
    g = tmp_path / "Qwen3-0.6B-Q8_0.gguf"
    g.write_bytes(b"x")
    a = _serve_args(str(g), "--no-prompt-cache")
    cfg = srv._single_model_cfg(a)
    assert cfg.cache == {"enabled": False}
    (mid, _m), = cfg.models.items()
    assert env_for(resolve_model(mid, cfg))["APC_ENABLED"] == "0"
    assert "--no-prompt-cache" in srv._bg_serve_args(a, None)
    assert "--no-prompt-cache" not in srv._bg_serve_args(_serve_args(str(g)), None)


@pytest.mark.parametrize("mode", [["--config", "c.yaml"], ["--models-dir", "d"], []])
def test_no_prompt_cache_needs_a_positional_model(mode, capsys):
    with pytest.raises(SystemExit) as e:
        srv._cmd_serve([*mode, "--no-prompt-cache"])
    assert e.value.code == 2
    assert "--no-prompt-cache applies to a positional GGUF" in capsys.readouterr().err


def test_serve_no_cluster_survives_the_background_re_exec():
    assert "--no-cluster" in srv._bg_serve_args(_serve_args("--no-cluster"), None)
    assert "--no-cluster" not in srv._bg_serve_args(_serve_args(), None)


def test_bg_serve_args_forwards_thinking_flags():
    """--thinking / --thinking-budget must survive the background re-exec."""
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    a = ap.parse_args(["m.gguf", "--thinking", "off", "--thinking-budget", "0"])
    out = srv._bg_serve_args(a, None)
    assert out[out.index("--thinking") + 1] == "off"
    assert out[out.index("--thinking-budget") + 1] == "0"
    bare = srv._bg_serve_args(ap.parse_args(["m.gguf"]), None)
    assert "--thinking" not in bare and "--thinking-budget" not in bare


def test_thinking_budget_flag_takes_minus_one_and_up():
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    assert ap.parse_args(["m.gguf", "--thinking-budget", "-1"]).thinking_budget == -1
    for bad in ("-2", "x"):
        with pytest.raises(SystemExit):
            ap.parse_args(["m.gguf", "--thinking-budget", bad])


def test_bg_serve_args_forwards_the_stochastic_mtp_choice():
    """--no-stochastic-mtp (exact decode) and --stochastic-mtp survive the
    background re-exec; the default forwards nothing, so the config's
    server.stochastic_mtp still decides."""
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    off = srv._bg_serve_args(ap.parse_args(["m.gguf", "--no-stochastic-mtp"]), None)
    assert "--no-stochastic-mtp" in off and "--stochastic-mtp" not in off
    on = srv._bg_serve_args(ap.parse_args(["m.gguf", "--stochastic-mtp"]), None)
    assert "--stochastic-mtp" in on and "--no-stochastic-mtp" not in on
    bare = srv._bg_serve_args(ap.parse_args(["m.gguf"]), None)
    assert not any(f.endswith("stochastic-mtp") for f in bare)


def test_bg_serve_args_forwards_typical_accept_and_print_config_roundtrips(
    tmp_path, capsys
):
    """--typical-accept survives background re-exec, default omits it,
    --print-config reflects the CLI override and model keys, and invalid
    values fail fast at parse time."""
    import argparse
    import yaml
    from gmlx.config import build_config

    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    on = srv._bg_serve_args(ap.parse_args(["m.gguf", "--typical-accept", "0.15"]), None)
    assert "--typical-accept" in on and "0.15" in on
    bare = srv._bg_serve_args(ap.parse_args(["m.gguf"]), None)
    assert "--typical-accept" not in bare

    g = tmp_path / "m.gguf"
    g.write_text("x")
    doc = {
        "server": {"typical_accept": 0.15},
        "models": {"m": {"path": str(g), "typical_accept": 0.0}},
    }
    printed = yaml.safe_load(srv._dump_cfg_yaml(build_config(doc)))
    assert printed["server"]["typical_accept"] == 0.15
    assert printed["models"]["m"]["typical_accept"] == 0.0
    rebuilt = build_config(printed)
    assert rebuilt.typical_accept == 0.15
    assert rebuilt.models["m"].typical_accept == 0.0

    # CLI --typical-accept overlays into --print-config output.
    rc = srv._cmd_serve([str(g), "--typical-accept", "0.15", "--print-config"])
    assert rc == 0
    cli_printed = yaml.safe_load(capsys.readouterr().out)
    assert cli_printed["server"]["typical_accept"] == 0.15

    # Out-of-range / non-finite values fail fast in parse_args (exit code 2).
    for bad in ("1.5", "-0.1", "nan", "inf", "bogus"):
        with pytest.raises(SystemExit) as exc:
            srv._cmd_serve([str(g), "--typical-accept", bad, "--print-config"])
        assert exc.value.code == 2


def test_single_model_cfg_kv_flags_ride_overrides_load(tmp_path):
    """The KV flags land under overrides.load keyed like a config file, so a
    positional model resolves, prices and prints like a config model."""
    from gmlx.config import env_for, resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), kv_quant_scheme="kvarn",
                                    kv_bits=4, kv_tail_tokens=2048))
    (mid, m), = cfg.models.items()
    assert m.overrides["load"] == {"kv_bits": 4, "kv_quant_scheme": "kvarn",
                                   "kv_tail_tokens": 2048}
    env = env_for(resolve_model(mid, cfg))
    assert (env["KV_QUANT_SCHEME"], env["KV_BITS"], env["KV_TAIL_TOKENS"]) \
        == ("kvarn", "4", "2048")
    assert "KV_GROUP_SIZE" not in env                  # unset flags stay unset
    assert "kv_quant_scheme: kvarn" in srv._dump_cfg_yaml(cfg)


def test_print_config_shows_the_tables_key():
    import yaml

    from gmlx.config import build_config

    cfg = build_config({"models": {"d": {"path": "/a.gguf", "tables": "disk"},
                                   "n": {"path": "/a.gguf"}}})
    models = yaml.safe_load(srv._dump_cfg_yaml(cfg))["models"]
    assert models["d"]["tables"] == "disk" and models["n"]["tables"] is None
    assert build_config({"models": models}).models["d"].tables == "disk"


def test_print_config_keeps_speculative_auto():
    import yaml

    from gmlx.config import build_config

    cfg = build_config({"models": {
        "a": {"path": "/a.gguf", "speculative": "auto"},
        "t": {"path": "/a.gguf", "speculative": True}}})
    models = yaml.safe_load(srv._dump_cfg_yaml(cfg))["models"]
    assert models["a"]["speculative"] == "auto"
    assert models["t"]["speculative"] is True
    assert build_config({"models": models}).models["a"].speculative_auto


def test_single_model_cfg_auto_scheme_reaches_the_window(tmp_path):
    # The window carries auto, so the load picks per model even when the
    # process env names a scheme.
    from gmlx.config import env_for, resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    args = ap.parse_args([str(g), "--kv-quant-scheme", "auto", "--kv-bits", "8"])
    cfg = srv._single_model_cfg(args)
    (mid, _), = cfg.models.items()
    env = env_for(resolve_model(mid, cfg))
    assert env["KV_BITS"] == "8" and env["KV_QUANT_SCHEME"] == "auto"


def test_single_model_cfg_without_kv_flags_sets_no_load(tmp_path):
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g)))
    (_, m), = cfg.models.items()
    assert "load" not in m.overrides


def test_single_model_cfg_system_and_template_kwargs(tmp_path):
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), system_prompt="Be terse.",
                                    chat_template_config={"enable_thinking": False}))
    (_, m), = cfg.models.items()
    assert m.overrides["system"] == "Be terse."
    assert m.overrides["chat_template_kwargs"] == {"enable_thinking": False}


def test_single_model_cfg_stream_fast_disk(tmp_path):
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), stream_experts=True,
                                    stream_fast_disk="on"))
    (_, m), = cfg.models.items()
    assert m.stream == "experts" and m.stream_fast_disk == "on"


def test_chat_template_config_drops_a_template_call_parameter(capsys):
    """As in a config file, so a login item that passes one still starts."""
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    args = ap.parse_args(["m.gguf", "--chat-template-config",
                          '{"chat_template": "{{ x }}", "enable_thinking": false}'])
    assert args.chat_template_config == {"enable_thinking": False}
    err = capsys.readouterr().err
    assert "--chat-template-config names 'chat_template', which is a parameter" in err
    assert err.rstrip().endswith("The server ignores it.")


def test_serve_parser_model_flags_survive_bg_relaunch():
    """Every positional-model flag added beside the config keys must parse,
    forward through _bg_serve_args, and rebuild the same config."""
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    argv = ["m.gguf", "--kv-quant-scheme", "kvarn", "--kv-bits", "4",
            "--kv-group-size", "32", "--kv-tail-tokens", "2048",
            "--max-kv-size", "65536", "--quantized-kv-start", "128",
            "--system-prompt", "Be terse.",
            "--chat-template-config", '{"enable_thinking": false}',
            "--stream-experts", "--stream-fast-disk", "off"]
    a = ap.parse_args(argv)
    assert a.chat_template_config == {"enable_thinking": False}
    out = srv._bg_serve_args(a, None)
    for flag, val in (("--kv-quant-scheme", "kvarn"), ("--kv-bits", "4"),
                      ("--kv-group-size", "32"), ("--kv-tail-tokens", "2048"),
                      ("--max-kv-size", "65536"), ("--quantized-kv-start", "128"),
                      ("--system-prompt", "Be terse."),
                      ("--stream-fast-disk", "off")):
        assert out[out.index(flag) + 1] == val, flag
    b = ap.parse_args(out)
    assert srv._single_model_cfg(a).models == srv._single_model_cfg(b).models
    bare = srv._bg_serve_args(ap.parse_args(["m.gguf"]), None)
    assert not any(f.startswith(("--kv-", "--max-kv", "--quantized-kv",
                                 "--system-prompt", "--chat-template-config",
                                 "--stream-fast-disk")) for f in bare)


def test_single_model_cfg_sampling_flags_ride_overrides_sampling(tmp_path):
    """Sampling flags land under overrides.sampling keyed like a config file,
    merged with --thinking-budget, and resolve into the model's defaults."""
    from gmlx.config import resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), temp=0.6, top_p=0.9,
                                    stop=["###", "END"], thinking_budget=0,
                                    reasoning_effort="high"))
    (mid, m), = cfg.models.items()
    assert m.overrides["sampling"] == {"temperature": 0.6, "top_p": 0.9,
                                       "stop": ["###", "END"],
                                       "thinking_budget": 0}
    assert m.overrides["reasoning_effort"] == "high"
    r = resolve_model(mid, cfg)
    assert r.sampling["temperature"] == 0.6
    assert r.sampling["stop"] == ["###", "END"]


def test_single_model_cfg_profile_and_family_defaults(tmp_path):
    """--profile names the model's profile and is checked at start; the
    family-defaults switch is server-wide."""
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg, _ = srv._resolve_cfg(_ns(model=str(g), profile="coding"))
    (mid, m), = cfg.models.items()
    assert m.profile == "coding" and cfg.family_defaults is True
    cfg, _ = srv._resolve_cfg(_ns(model=str(g), no_family_defaults=True))
    assert cfg.family_defaults is False
    with pytest.raises(ConfigError):
        srv._resolve_cfg(_ns(model=str(g), profile="no-such-profile"))


def test_serve_parser_sampling_flags_survive_bg_relaunch():
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    argv = ["m.gguf", "--profile", "coding", "--temp", "0.6", "--top-p", "0.9",
            "--top-k", "20", "--min-p", "0", "--seed", "7",
            "--repetition-penalty", "1.1", "--repetition-context-size", "64",
            "--presence-penalty", "0.5", "--frequency-penalty", "0.25",
            "--stop", "###", "--stop", "END", "--xtc-probability", "0.1",
            "--xtc-threshold", "0.2", "--thinking-start-token", "<t>",
            "--thinking-end-token", "</t>", "--reasoning-effort", "high",
            "--no-family-defaults"]
    a = ap.parse_args(argv)
    out = srv._bg_serve_args(a, None)
    assert out.count("--stop") == 2 and "--no-family-defaults" in out
    b = ap.parse_args(out)
    assert srv._single_model_cfg(a).models == srv._single_model_cfg(b).models
    assert srv._single_model_cfg(b).family_defaults is False
    bare = srv._bg_serve_args(ap.parse_args(["m.gguf"]), None)
    assert not any(f in bare for f in ("--temp", "--stop", "--profile",
                                       "--reasoning-effort",
                                       "--no-family-defaults"))


def test_serve_parser_refuses_bad_scheme_and_template_json(capsys):
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    with pytest.raises(SystemExit):
        ap.parse_args(["m.gguf", "--kv-quant-scheme", "turbo"])
    with pytest.raises(SystemExit):
        ap.parse_args(["m.gguf", "--chat-template-config", "{not json"])
    with pytest.raises(SystemExit):
        ap.parse_args(["m.gguf", "--chat-template-config", "[1, 2]"])
    assert "JSON object" in capsys.readouterr().err


def test_single_model_cfg_no_chat_template_has_empty_overrides(tmp_path):
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g)))
    (_, m), = cfg.models.items()
    assert m.overrides == {}


def test_single_model_cfg_moe_expert_mass_passthrough(tmp_path):
    """--moe-expert-mass lands on the ModelCfg beside the placement and
    resolves onto the ResolvedModel - the single-model analog of a config
    `moe_expert_mass:`."""
    from gmlx.config import resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    g.write_text("x")
    cfg = srv._single_model_cfg(
        _ns(model=str(g), stream_experts=True, moe_expert_mass=0.9))
    (mid, m), = cfg.models.items()
    assert m.stream == "experts" and m.moe_expert_mass == 0.9
    assert resolve_model(mid, cfg).moe_expert_mass == 0.9


def test_single_model_cfg_adapter_passthrough(tmp_path):
    """--adapter lands on the ModelCfg and resolves onto the ResolvedModel (and so
    into its load_signature) - the single-model analog of a config `adapters:` list of one."""
    from gmlx.config import resolve_model
    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    ad = tmp_path / "pirate.lora.gguf"
    g.write_text("x")
    ad.write_text("x")
    cfg = srv._single_model_cfg(_ns(model=str(g), adapter=[(str(ad), 1.0)]))
    # The adapter id plus its `<id>-base` sibling share one resident entry.
    ids = sorted(cfg.models)
    assert len(ids) == 2 and ids[1] == ids[0] + "-base"
    mid, m = ids[0], cfg.models[ids[0]]
    assert cfg.models[ids[1]].adapters == ()
    assert m.adapter_paths() in ((str(ad.resolve()),), (str(ad),))
    assert tuple(r.path for r in resolve_model(mid, cfg).adapter_list) \
        == m.adapter_paths()


def test_single_model_adapter_strength_is_the_entry_default(tmp_path):
    """--adapter PATH:0.5 serves the adapter at 0.5 to a request that sets
    no strength, and a request's strength replaces it. The forward takes
    these scales through the row channel: tests/test_lora_rows.py checks
    the uid publish, and tests/load/test_lora_strength.py that a published
    strength s gives s times the delta."""
    from gmlx.config import resolve_model
    from gmlx.serve.lora_request import request_lora

    g = tmp_path / "Qwen3-0.6B-Q4_K_M.gguf"
    a, b = tmp_path / "a.gguf", tmp_path / "b:2.gguf"
    for f in (g, a, b):
        f.write_text("x")
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    args = ap.parse_args([str(g), "--adapter", f"{a}:0.5", "--adapter", str(b)])
    cfg = srv._single_model_cfg(args)
    mid = sorted(cfg.models)[0]
    assert cfg.models[mid].adapters == ((str(a), 0.5), (str(b), 1.0))
    rm = resolve_model(mid, cfg)
    rm.adapters = rm.effective_adapters()
    assert request_lora(rm, {}).scales == (0.5, 1.0)
    got = request_lora(rm, {"lora": [{"id": 0, "scale": 2.0}]})
    assert got.scales == (2.0, 0.0)


def test_bg_serve_args_keep_each_adapter_strength(tmp_path):
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    args = ap.parse_args(["m.gguf", "--adapter", "x:y.gguf", "--adapter",
                          "z.gguf:0.25"])
    out = srv._bg_serve_args(args, None)
    vals = [out[i + 1] for i, w in enumerate(out) if w == "--adapter"]
    again = ap.parse_args(["m.gguf", *(f for v in vals for f in ("--adapter", v))])
    assert again.adapter == [(os.path.abspath("x:y.gguf"), 1.0),
                             (os.path.abspath("z.gguf"), 0.25)]


def test_serve_refuses_an_adapter_named_twice(tmp_path, capsys):
    g = tmp_path / "m.gguf"
    a = tmp_path / "a.gguf"
    g.write_text("x")
    a.write_text("x")
    with pytest.raises(SystemExit) as exc:
        srv._cmd_serve([str(g), "--adapter", str(a), "--adapter", f"{a}:0.5"])
    assert exc.value.code == 2
    assert "is given twice" in capsys.readouterr().err


# discovery mode (faked scan)
def test_discovery_cfg_wraps_scan(monkeypatch):
    fake = [ModelCfg(id="qwen", path="/m/qwen.gguf"),
            ModelCfg(id="gemma", path="/m/gemma.gguf")]
    from gmlx.config import ImageModelCfg

    def scan(specs, dirs, *, images):
        # The image models the scan pairs are served too.
        images.append(ImageModelCfg(id="z", path="/m/z.gguf",
                                    encoder="qwen", vae="/m/v.gguf"))
        return fake

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    cfg = srv._discovery_cfg(["/m"], _ns(port=9000))
    assert set(cfg.models) == {"qwen", "gemma"}
    assert set(cfg.image_models) == {"z"}
    assert cfg.model_dirs == ["/m"]
    assert cfg.port == 9000


def test_config_mode_serves_discover_scan(monkeypatch, tmp_path):
    # A config's discover block adds its models at start and again on each
    # reload; a configured entry keeps its id.
    conf = tmp_path / "gmlx.yaml"
    conf.write_text("models:\n  mine: {path: /m/mine.gguf}\n"
                    "discover:\n  - {dir: /m}\n")
    scans = []

    def fake_scan(specs, dirs, *, known_ids=(), known_paths=(), **kw):
        scans.append(set(known_ids))
        return [ModelCfg(id="loose", path="/m/loose.gguf")]

    monkeypatch.setattr(srv.discovery, "scan_dirs", fake_scan)
    registered = []
    monkeypatch.setattr("gmlx.serve.bridge_vlm.register_resolved_models",
                        lambda cfg: registered.append(set(cfg.models)))
    cfg, reload_fn = srv._resolve_mode_cfg(_ns(config=str(conf)))
    assert set(cfg.models) == {"mine", "loose"}
    assert scans == [{"mine"}]
    assert reload_fn() == {"models": 2}
    assert registered == [{"mine", "loose"}]


def test_a_reload_keeps_no_family_defaults(monkeypatch, tmp_path):
    conf = tmp_path / "gmlx.yaml"
    conf.write_text("models:\n  mine: {path: /m/mine.gguf}\n")
    registered = []
    monkeypatch.setattr("gmlx.serve.bridge_vlm.register_resolved_models",
                        lambda cfg: registered.append(cfg.family_defaults))
    cfg, reload_fn = srv._resolve_cfg(_ns(config=str(conf),
                                          no_family_defaults=True))
    assert cfg.family_defaults is False
    reload_fn()
    assert registered == [False]


# preload pick: pinned > defaults.model > sole > none
def test_preload_prefers_pinned():
    cfg = ServerCfg(models={
        "a": ModelCfg(id="a", path="/a"),
        "b": ModelCfg(id="b", path="/b", pin=True),
    })
    assert srv._preload_id(cfg) == "b"


def test_preload_uses_default_model():
    cfg = ServerCfg(
        defaults=ServerDefaults(model="a"),
        models={"a": ModelCfg(id="a", path="/a"), "b": ModelCfg(id="b", path="/b")},
    )
    assert srv._preload_id(cfg) == "a"


def test_preload_sole_model():
    cfg = ServerCfg(models={"only": ModelCfg(id="only", path="/o")})
    assert srv._preload_id(cfg) == "only"


def test_preload_none_when_many_and_no_default():
    cfg = ServerCfg(models={
        "a": ModelCfg(id="a", path="/a"), "b": ModelCfg(id="b", path="/b")})
    assert srv._preload_id(cfg) is None


# _resolve_cfg dispatch
def test_resolve_cfg_config_mode(monkeypatch, tmp_path):
    cfg = ServerCfg(models={"x": ModelCfg(id="x", path="/x")})
    monkeypatch.setattr(srv, "load_config", lambda p: cfg)
    got, reload_fn = srv._resolve_cfg(_ns(config="/some/cfg.yaml"))
    assert got is cfg
    assert callable(reload_fn)                       # config mode wires a reloader


def test_resolve_cfg_single_model_no_reload(tmp_path):
    g = tmp_path / "m-Q4_K_M.gguf"
    g.write_text("x")
    got, reload_fn = srv._resolve_cfg(_ns(model=str(g)))
    assert len(got.models) == 1
    assert reload_fn is None


# bare start without a config
def _no_default_config(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["gmlx", "serve"])

    def boom(*a, **kw):
        raise AssertionError("a bare start without a config must not start a server")
    monkeypatch.setattr(srv, "_import_serving", boom)
    monkeypatch.setattr("gmlx.serve.lifecycle.start_background", boom)
    monkeypatch.setattr("gmlx.serve.lifecycle.service_install_menubar", boom)
    monkeypatch.setattr("gmlx.serve.lifecycle.service_install", boom)


_NO_CONFIG = ("No gmlx config yet. Run gmlx init to create ~/.config/gmlx/gmlx.yaml, "
              "or serve one model with gmlx serve <file.gguf>.\n")


@pytest.mark.parametrize("argv", [[], ["--foreground"], ["--print-config"]])
def test_a_bare_serve_without_a_config_refuses(monkeypatch, tmp_path, capsys, argv):
    _no_default_config(monkeypatch, tmp_path)
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"x")
    assert srv._cmd_serve(argv) == 2
    assert capsys.readouterr().err == _NO_CONFIG


def test_a_bare_serve_names_the_local_config_first(monkeypatch, tmp_path, capsys):
    _no_default_config(monkeypatch, tmp_path)
    (tmp_path / "gmlx.yaml").write_text("models: {}\n")
    assert srv._cmd_serve([]) == 2
    assert capsys.readouterr().err == (
        "gmlx no longer reads ./gmlx.yaml. Move it to ~/.config/gmlx/gmlx.yaml to use "
        "it.\n" + _NO_CONFIG)


def test_a_bare_headless_agent_start_ends_with_success(monkeypatch, tmp_path, capsys):
    """launchd starts a headless agent again after a failed exit, so a start
    that cannot work until a config exists exits 0."""
    import gmlx.serve.procname as procname
    _no_default_config(monkeypatch, tmp_path)
    monkeypatch.setattr(procname, "launchd_reexec", lambda *a, **kw: True)
    assert srv._cmd_serve(["--foreground", "--launchd"]) == 0
    assert capsys.readouterr().err == _NO_CONFIG


@pytest.mark.parametrize("config, launchd, rc", [
    ("gmlx.yaml", True, 0),          # an older headless agent's relative config
    ("gmlx.yaml", False, 2),
    ("/gone/gmlx.yaml", True, 2),    # the file can come back
])
def test_a_headless_agent_with_a_relative_config_that_is_gone_ends_with_success(
        monkeypatch, tmp_path, capsys, config, launchd, rc):
    """launchd runs a headless agent in /, where a relative --config names no
    file, and starts it again after a failed exit, every 10 seconds."""
    import gmlx.serve.procname as procname
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(procname, "launchd_reexec", lambda *a, **kw: True)
    argv = ["--config", config, "--foreground"] + (["--launchd"] if launchd else [])
    assert srv._cmd_serve(argv) == rc
    err = capsys.readouterr().err
    assert err.startswith(f"error: --config: no such file: {config}\n")
    assert ("Run gmlx doctor for the steps." in err) == (rc == 0)


@pytest.mark.parametrize("argv", [["install"], ["install", "--headless"]])
def test_a_bare_service_install_without_a_config_refuses(monkeypatch, tmp_path, capsys,
                                                         argv):
    _no_default_config(monkeypatch, tmp_path)
    assert srv._cmd_service(argv) == 2
    assert capsys.readouterr().err == _NO_CONFIG


def test_a_bare_start_mode_without_a_config_raises(monkeypatch, tmp_path):
    _no_default_config(monkeypatch, tmp_path)
    with pytest.raises(ConfigError, match="^No gmlx config yet"):
        srv._resolve_mode_cfg(_ns())


# mode mutual-exclusion
def test_serve_rejects_two_modes():
    with pytest.raises(SystemExit) as ei:           # ap.error -> sys.exit(2)
        srv._cmd_serve(["model.gguf", "--config", "c.yaml"])
    assert ei.value.code == 2


def test_serve_allows_vlm_and_speculative(tmp_path, capsys):
    # VLM (--mmproj) + MTP (--speculative) now coexist: text-only requests speculate,
    # media requests take the VLM forward. --print-config resolves without rejecting.
    g = tmp_path / "m.gguf"
    g.write_text("x")
    mm = tmp_path / "mm.gguf"
    mm.write_text("x")
    rc = srv._cmd_serve(
        [str(g), "--mmproj", str(mm), "--speculative", "--print-config"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "mmproj" in out and "speculative" in out


def test_print_config_reflects_cli_flags(tmp_path, capsys):
    # --print-config promises the EFFECTIVE config: flags beat the file, the
    # same precedence _serve applies at startup.
    g = tmp_path / "m.gguf"
    g.write_text("x")
    rc = srv._cmd_serve([str(g), "--print-config", "--port", "9317",
                         "--budget-gb", "12.5", "--embeddings",
                         "hf:org/repo/e.gguf"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "port: 9317" in out
    assert "budget_gb: 12.5" in out
    assert "hf:org/repo/e.gguf" in out


# default start mode: detach the server + raise the menu bar; never run _serve here
def test_serve_backgrounds_by_default(monkeypatch, tmp_path):
    g = tmp_path / "m.gguf"
    g.write_text("x")
    import gmlx.serve.lifecycle as lc
    seen = {}

    def fake_bg(serve_args, **kw):
        seen["bg"] = kw
        return 0

    def fake_mb(**kw):
        seen["mb"] = True
        return 0

    def fake_serve(*a, **k):
        seen["fg"] = True
        return 99

    monkeypatch.setattr(lc, "start_background", fake_bg)
    monkeypatch.setattr(lc, "gui_session_available", lambda: True)
    monkeypatch.setattr(lc, "start_menubar", fake_mb)
    monkeypatch.setattr(srv, "_serve", fake_serve)
    rc = srv._cmd_serve([str(g)])
    assert rc == 0
    assert "bg" in seen and "fg" not in seen               # detached, not in-process
    assert seen["mb"] is True                               # the one machine-wide bar raised


def test_serve_foreground_flag_runs_in_place(monkeypatch, tmp_path):
    g = tmp_path / "m.gguf"
    g.write_text("x")
    import gmlx.serve.lifecycle as lc
    seen = {}

    def fake_bg(*a, **k):
        seen["bg"] = True
        return 0

    def fake_serve(cfg, a, reload_fn):
        seen["fg"] = True
        return 0

    monkeypatch.setattr(lc, "start_background", fake_bg)
    monkeypatch.setattr(srv, "_import_serving", lambda: None)
    monkeypatch.setattr(srv, "_resolve_cfg", lambda a: (_one_model_cfg(), None))
    monkeypatch.setattr(srv, "_serve", fake_serve)
    rc = srv._cmd_serve([str(g), "-f"])
    assert rc == 0
    assert "fg" in seen and "bg" not in seen               # -f stays in the foreground


def test_serve_no_menubar_flag_skips_menu(monkeypatch, tmp_path):
    g = tmp_path / "m.gguf"
    g.write_text("x")
    import gmlx.serve.lifecycle as lc
    seen = {}
    def fake_mb(*a, **k):
        seen["mb"] = True
        return 0

    monkeypatch.setattr(lc, "start_background", lambda *a, **k: 0)
    monkeypatch.setattr(lc, "gui_session_available", lambda: True)
    monkeypatch.setattr(lc, "start_menubar", fake_mb)
    rc = srv._cmd_serve([str(g), "--no-menubar"])
    assert rc == 0
    assert "mb" not in seen                                 # opted out of the menu bar


# init scaffold write semantics
def test_init_writes_and_refuses_overwrite(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    out = tmp_path / "cfg.yaml"
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path)])
    assert rc == 0
    assert out.exists()
    text = out.read_text()
    assert "qwen" in text and "models:" in text
    hint = capsys.readouterr().out
    assert "next:" in hint and str(out) in hint     # prints the next command

    rc2 = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path)])
    assert rc2 == 1                                  # refuses to overwrite
    rc3 = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path), "--force"])
    assert rc3 == 0                                  # --force overwrites


def test_init_force_writes_through_a_config_link_and_keeps_its_mode(monkeypatch, tmp_path):
    """gmlx init --force over a config that links into a dotfiles folder
    keeps the link and the 0600 mode of the file that it leads to. A new
    config gets mode 0600 under a 022 umask, since it can hold a key."""
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    monkeypatch.setattr(srv, "_reload_running", lambda path, *, skip: None)
    dot = tmp_path / "dot"
    dot.mkdir()
    real = dot / "gmlx.yaml"
    real.write_text("server:\n  api_key: secret\n")
    real.chmod(0o600)
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(real)
    fresh = tmp_path / "new" / "cfg.yaml"
    old = os.umask(0o022)
    try:
        rc = srv._cmd_init(["--out", str(link), "--models-dir", str(tmp_path), "--force"])
        rc_new = srv._cmd_init(["--out", str(fresh), "--models-dir", str(tmp_path)])
    finally:
        os.umask(old)
    assert rc == 0 and rc_new == 0
    assert link.is_symlink() and "qwen" in real.read_text()
    assert stat.S_IMODE(real.stat().st_mode) == 0o600
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o600
    assert sorted(p.name for p in dot.iterdir()) == ["gmlx.yaml"]


def _record_share(folder) -> None:
    """Record ``folder`` as a folder that a container session shared
    read-write, as launch does before the session starts."""
    import json

    from gmlx.container import settings
    from gmlx.safe_path import canonical
    history = settings.shared_history_path()
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text(json.dumps({"shared": [canonical(folder)]}))


def test_init_never_writes_through_a_link_that_a_container_client_planted(
        monkeypatch, tmp_path, capsys):
    """A client in a read-write share can make the --out path a link to a
    file of yours, which may not exist yet. gmlx init then writes nothing,
    also with --force, and says why."""
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    monkeypatch.setattr(srv, "_reload_running", lambda path, *, skip: None)
    share = tmp_path / "proj"
    share.mkdir()
    _record_share(share)
    planted = share / "gmlx.yaml"
    missing = tmp_path / ".zshenv"
    planted.symlink_to(missing)
    rc = srv._cmd_init(["--out", str(planted), "--models-dir", str(tmp_path), "--force"])
    assert rc == 1 and not missing.exists()
    err = capsys.readouterr().err
    assert "A container client can change where it leads" in err
    assert "pass --out with a path that does not go through the link" in err
    keys = tmp_path / "authorized_keys"
    keys.write_text("ssh-ed25519 AAAA me\n")
    planted.unlink()
    planted.symlink_to(keys)
    rc = srv._cmd_init(["--out", str(planted), "--models-dir", str(tmp_path), "--force"])
    assert rc == 1 and keys.read_text() == "ssh-ed25519 AAAA me\n"


def test_init_needs_force_to_write_through_a_link_to_no_file(monkeypatch, tmp_path, capsys):
    """A link at --out that leads to no file still names a file, which the
    write would make, so gmlx init asks for --force as for a config that
    exists."""
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    monkeypatch.setattr(srv, "_reload_running", lambda path, *, skip: None)
    target = tmp_path / "dot" / "gmlx.yaml"
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(target)
    rc = srv._cmd_init(["--out", str(link), "--models-dir", str(tmp_path)])
    assert rc == 1 and not target.exists()
    assert "refusing to write through" in capsys.readouterr().err
    rc = srv._cmd_init(["--out", str(link), "--models-dir", str(tmp_path), "--force"])
    assert rc == 0 and "qwen" in target.read_text() and link.is_symlink()


def test_init_names_a_folder_that_it_cannot_make(monkeypatch, tmp_path, capsys):
    """The message shows the folder and the config with ~ and gives a step."""
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    monkeypatch.setenv("HOME", str(tmp_path))
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        rc = srv._cmd_init(["--out", str(locked / "sub" / "gmlx.yaml"),
                            "--models-dir", str(tmp_path)])
    finally:
        locked.chmod(0o755)
    assert rc == 1
    assert capsys.readouterr().err == (
        "error: could not make the folder ~/locked/sub for the config "
        "~/locked/sub/gmlx.yaml (Permission denied). Check that you can make that "
        "folder, then try again.\n")


def test_init_force_names_a_config_path_that_is_a_folder(monkeypatch, tmp_path, capsys):
    """A folder at --out gets the step to pass the path of a file, as the
    read of such a config does, not a step about the rights of its folder.
    Nothing is left in the folder that holds it."""
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    monkeypatch.setenv("HOME", str(tmp_path))
    out = tmp_path / "cfg.yaml"
    out.mkdir()
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path), "--force"])
    assert rc == 1
    assert capsys.readouterr().err == ("error: the config ~/cfg.yaml is not a file. Pass "
                                       "--out with the path of a config file.\n")
    assert out.is_dir() and list(out.iterdir()) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.yaml"]


def test_init_names_a_config_path_that_is_a_folder_before_it_asks_for_force(
        monkeypatch, tmp_path, capsys):
    """Without --force, a folder at --out gets the step to pass the path of
    a file at once, not the step to add --force, which leads only to that
    step. Init stops before the scan. A link that a container client
    planted in a share and that leads to a folder of yours is named as
    such, with or without --force, as the write names it."""
    def scan(specs, dirs, **kw):
        raise AssertionError("init stops before the scan")

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setenv("HOME", str(tmp_path))
    out = tmp_path / "cfg.yaml"
    out.mkdir()
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path)])
    assert rc == 1
    assert capsys.readouterr().err == ("error: the config ~/cfg.yaml is not a file. Pass "
                                       "--out with the path of a config file.\n")
    assert out.is_dir() and list(out.iterdir()) == []
    share = tmp_path / "proj"
    share.mkdir()
    _record_share(share)
    keys = tmp_path / ".ssh"
    keys.mkdir()
    planted = share / "gmlx.yaml"
    planted.symlink_to(keys)
    for force in ([], ["--force"]):
        rc = srv._cmd_init(["--out", str(planted), "--models-dir", str(tmp_path), *force])
        assert rc == 1
        assert capsys.readouterr().err == (
            "error: the config ~/proj/gmlx.yaml lies in ~/proj, a folder that a container "
            "session shared read-write, and it leads to ~/.ssh. A container client "
            "can change where it leads, so gmlx does not write through it. Remove the link "
            "if you did not make it, or pass --out with a path that does not go through "
            "the link. When you trust the files in ~/proj again, remove it from the share "
            "history with gmlx launch --forget-share ~/proj.\n")
    assert list(keys.iterdir()) == []


def test_init_names_a_folder_that_it_cannot_write_before_it_asks_for_force(
        monkeypatch, tmp_path, capsys):
    """A config link into a read-only folder, such as one that home-manager
    manages: init names that folder at once, not the step to add --force,
    which leads only to that error. Init stops before the scan. For a new
    config in a read-only folder, no config exists to change where it is
    managed, so the step is only to pass another file."""
    def scan(specs, dirs, **kw):
        raise AssertionError("init stops before the scan")

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setenv("HOME", str(tmp_path))
    store = tmp_path / "store"
    store.mkdir()
    real = store / "gmlx.yaml"
    real.write_text("models: {}\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(real)
    new = store / "new.yaml"
    store.chmod(0o555)
    try:
        rc = srv._cmd_init(["--out", str(link), "--models-dir", str(tmp_path)])
        new_rc = srv._cmd_init(["--out", str(new), "--models-dir", str(tmp_path)])
    finally:
        store.chmod(0o755)
    assert rc == 1 and new_rc == 1
    assert capsys.readouterr().err == (
        "error: gmlx cannot write ~/store, the folder of the config ~/store/gmlx.yaml, "
        "which ~/gmlx.yaml leads to. Change the config where it is managed, or pass --out "
        "with a file in a folder that you can write.\n"
        "error: gmlx cannot write ~/store, the folder of the config ~/store/new.yaml. "
        "Pass --out with a file in a folder that you can write.\n")
    assert real.read_text() == "models: {}\n" and link.is_symlink()
    assert not os.path.lexists(new)


def test_init_validates_default_model(monkeypatch, tmp_path, capsys):
    # Discovery GENERATES the ids, so a hand-typed --default-model that matches
    # nothing must fail here (naming the real ids) - not exit 0 and write a
    # config every consumer rejects.
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen-q4",
                                                            path="/m/q.gguf")])
    out = tmp_path / "cfg.yaml"
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path),
                        "--default-model", "qwen"])
    assert rc == 2 and not out.exists()
    assert "qwen-q4" in capsys.readouterr().err
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path),
                        "--default-model", "qwen-q4"])
    assert rc == 0 and out.exists()


def test_init_port_flag_lands_in_config(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    out = tmp_path / "cfg.yaml"
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path), "--port", "9090"])
    assert rc == 0
    assert "port: 9090" in out.read_text()
    from gmlx.config import load_config
    assert load_config(str(out)).port == 9090


def test_init_port_flag_rejects_out_of_range(monkeypatch, tmp_path, capsys):
    out = tmp_path / "cfg.yaml"
    with pytest.raises(SystemExit):
        srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path), "--port", "0"])
    assert "--port" in capsys.readouterr().err
    assert not out.exists()


def test_init_reloads_running_server(monkeypatch, tmp_path):
    """After init rewrites the config, it SIGHUPs a server already running from it."""
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    out = tmp_path / "cfg.yaml"
    reloaded = {}
    monkeypatch.setattr(srv, "_reload_running",
                        lambda path, *, skip: reloaded.update(path=str(path), skip=skip))
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path)])
    assert rc == 0
    assert reloaded["path"] == str(out) and reloaded["skip"] is False


def test_init_no_reload_flag_skips_reload(monkeypatch, tmp_path):
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [ModelCfg(id="qwen",
                                                            path="/m/qwen.gguf")])
    out = tmp_path / "cfg.yaml"
    reloaded = {}
    monkeypatch.setattr(srv, "_reload_running",
                        lambda path, *, skip: reloaded.update(skip=skip))
    rc = srv._cmd_init(["--out", str(out), "--models-dir", str(tmp_path), "--no-reload"])
    assert rc == 0
    assert reloaded["skip"] is True                    # --no-reload threads through


def test_init_no_args_shows_help(capsys):
    rc = srv._cmd_init([])                            # no args -> help, not an error
    assert rc == 0
    out = capsys.readouterr().out
    assert "--models-dir" in out and "usage" in out.lower()


def test_init_requires_models_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **k: [])
    with pytest.raises(SystemExit) as ei:            # other args but no --models-dir
        srv._cmd_init(["--out", str(tmp_path / "c.yaml")])
    assert ei.value.code == 2


def test_init_defaults_to_write_path(monkeypatch, tmp_path):
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **k: [])
    default = tmp_path / "config.yaml"
    monkeypatch.setattr(srv, "default_config_write_path", lambda: default)
    rc = srv._cmd_init(["--models-dir", str(tmp_path)])       # no --out -> default location
    assert rc == 0 and default.exists()


def test_init_from_hf_cache_writes_portable_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(
        srv.discovery, "scan_hf_cache",
        lambda **kw: [ModelCfg(id="m", path="hf:org/repo/m-Q4_K_M.gguf")])
    out = tmp_path / "c.yaml"
    rc = srv._cmd_init(["--from-hf-cache", "--out", str(out)])    # no --models-dir
    assert rc == 0
    from gmlx.config import load_config
    cfg = load_config(out)
    assert cfg.hf_cache is True
    assert cfg.models["m"].path == "hf:org/repo/m-Q4_K_M.gguf"


def test_init_requires_dir_or_cache(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as ei:           # neither --models-dir nor cache
        srv._cmd_init(["--out", str(tmp_path / "c.yaml")])
    assert ei.value.code == 2


def test_init_next_hint_omits_config_for_default_location(monkeypatch, tmp_path,
                                                          capsys):
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **k: [])
    out = tmp_path / "cfg.yaml"
    monkeypatch.setattr(srv, "default_config_paths", lambda **kw: [out])
    rc = srv._cmd_init(["--models-dir", str(tmp_path), "--out", str(out)])
    assert rc == 0
    hint = capsys.readouterr().out
    assert "next: gmlx pull  ->  gmlx serve\n" in hint and "--config" not in hint
    if sys.platform == "darwin":   # the launchd start-at-login hint, bare here too
        assert "gmlx service install" in hint


def test_init_takes_a_models_folder_that_does_not_exist_yet(tmp_path, capsys):
    out, folder = tmp_path / "cfg.yaml", tmp_path / "models"
    assert srv._cmd_init(["--models-dir", str(folder), "--out", str(out)]) == 0
    got = capsys.readouterr()
    assert f"{folder} does not exist yet - `gmlx pull` creates it\n" in got.out
    assert "not a directory" not in got.err
    from gmlx.config import load_config
    assert load_config(out).model_dirs == [str(folder)]


@pytest.mark.parametrize("note", [
    "# No models found. Add GGUF files to a folder in model_dirs, then run "
    "`gmlx sync-models`.",
    None])
@pytest.mark.parametrize("tail", ["", "aliases: {}\n", "# talk:\n#   stt: whisper-large\n"])
def test_the_first_registered_model_drops_the_no_models_comment(tmp_path, note, tail):
    from gmlx.load import discovery
    text = discovery.scaffold_yaml([], model_dirs=[str(tmp_path)])
    if note:
        text = text.replace(text[text.index("  # No models"):text.index("\n",
                            text.index("  # No models"))], f"  {note}")
    assert "# No models" in text
    conf = tmp_path / "c.yaml"
    conf.write_text(text + tail)
    srv._apply_sync(conf, [], [ModelCfg(id="m1", path=str(tmp_path / "m1-Q4_K_M.gguf"))],
                    [str(tmp_path)])
    got = conf.read_text()
    assert "# No models" not in got
    assert got.endswith("models:\n  m1:\n    path: m1-Q4_K_M.gguf\n" + tail)
    assert got.startswith("# gmlx configuration, written by `gmlx init`.\n")


def test_init_next_hint_skips_pull_when_models_were_found(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda *a, **k: [ModelCfg(id="m", path="/m/m-Q4_K_M.gguf")])
    out = tmp_path / "cfg.yaml"
    monkeypatch.setattr(srv, "default_config_paths", lambda **kw: [out])
    assert srv._cmd_init(["--models-dir", str(tmp_path), "--out", str(out)]) == 0
    assert "\nnext: gmlx serve\n" in capsys.readouterr().out


def test_init_next_hint_keeps_config_for_nondefault_location(monkeypatch, tmp_path,
                                                             capsys):
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **k: [])
    monkeypatch.setattr(srv, "default_config_paths",
                        lambda **kw: [tmp_path / "elsewhere.yaml"])
    out = tmp_path / "cfg.yaml"
    rc = srv._cmd_init(["--models-dir", str(tmp_path), "--out", str(out)])
    assert rc == 0
    hint = capsys.readouterr().out
    assert f"next: gmlx pull --config {out}  ->  gmlx serve --config {out}" in hint
    if sys.platform == "darwin":   # the service-install hint carries --config too
        assert f"gmlx service install --config {out}" in hint


def test_main_dispatches_init(monkeypatch, tmp_path):
    called = {}
    monkeypatch.setattr(srv, "_cmd_init", lambda argv, prog=None: called.setdefault("init", argv) or 0)
    monkeypatch.setattr(srv, "_cmd_serve", lambda argv, prog=None: called.setdefault("serve", argv) or 0)
    srv.main(["init", "--models-dir", "/m"])
    assert called["init"] == ["--models-dir", "/m"]
    srv.main(["model.gguf"])
    assert called["serve"] == ["model.gguf"]


# sync - reconcile a config's models with what's on disk
def _sync_config(tmp_path, body):
    """Write a config whose model_dirs is <tmp_path>/lib (created), return its path."""
    lib = tmp_path / "lib"
    lib.mkdir(exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"server:\n  model_dirs:\n    - {lib}\n" + body)
    return cfg_path, lib


def test_sync_adds_new_and_removes_gone(monkeypatch, tmp_path):
    cfg_path, lib = _sync_config(
        tmp_path,
        "models:\n  keep:\n    path: keep.gguf\n  gone:\n    path: gone.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")             # keep's file still exists
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])
    rc = srv._cmd_sync(["--config", str(cfg_path)])
    assert rc == 0
    from gmlx.config import load_config
    cfg = load_config(cfg_path)
    assert set(cfg.models) == {"keep", "newbie"}      # gone dropped, newbie added
    assert cfg.models["newbie"].path == "newbie.gguf"  # relative to model_dirs


def _scan_finds_a_new_model(monkeypatch, lib):
    """Make the scan of sync-models find one new model, so the config needs a change."""
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])


def test_sync_refuses_a_config_link_that_a_container_client_can_change(monkeypatch,
                                                                       tmp_path, capsys):
    """sync-models writes nothing through a link in a read-write share
    that leads out of the share."""
    cfg_path, lib = _sync_config(tmp_path, "models: {}\n")
    share = tmp_path / "proj"
    share.mkdir()
    _record_share(share)
    planted = share / "gmlx.yaml"
    planted.symlink_to(cfg_path)
    before = cfg_path.read_text()
    _scan_finds_a_new_model(monkeypatch, lib)
    assert srv._cmd_sync(["--config", str(planted)]) == 2
    assert cfg_path.read_text() == before and planted.is_symlink()
    assert "pass --config with a path that does not go through" in capsys.readouterr().err


def _read_only_store(tmp_path, cfg_path):
    """Move the config into a store folder and leave a link at its old path."""
    store = tmp_path / "store"
    store.mkdir()
    real = store / "gmlx.yaml"
    cfg_path.rename(real)
    cfg_path.symlink_to(real)
    return store, real


def test_sync_writes_nothing_when_it_cannot_write_the_config(monkeypatch, tmp_path,
                                                             capsys):
    """A config link into a read-only folder that needs a change: sync-models
    says why it cannot write the config, and writes nothing."""
    cfg_path, lib = _sync_config(tmp_path, "models: {}\n")
    store, real = _read_only_store(tmp_path, cfg_path)
    before = real.read_text()
    _scan_finds_a_new_model(monkeypatch, lib)
    store.chmod(0o555)
    try:
        rc = srv._cmd_sync(["--config", str(cfg_path)])
    finally:
        store.chmod(0o755)
    assert rc == 2
    assert "Change the config where it is managed" in capsys.readouterr().err
    assert real.read_text() == before and cfg_path.is_symlink()
    assert sorted(os.listdir(store)) == ["gmlx.yaml"]


def test_sync_of_a_config_in_sync_in_a_read_only_folder_exits_0(monkeypatch, tmp_path,
                                                                capsys):
    """sync-models writes nothing for a config that is already in sync, so
    a read-only folder, as home-manager makes, is no error."""
    cfg_path, lib = _sync_config(tmp_path, "models: {}\n")
    store, real = _read_only_store(tmp_path, cfg_path)
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    store.chmod(0o555)
    try:
        rc = srv._cmd_sync(["--config", str(cfg_path)])
    finally:
        store.chmod(0o755)
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "already in sync" in captured.out and captured.err == ""


def _drafter_beside(monkeypatch, lib, pairs):
    """A scan that pairs each configured id in ``pairs`` with a drafter
    beside its model."""
    for mid in pairs:
        (lib / f"{mid}.gguf").write_bytes(b"x")

    def fake_scan(specs, dirs, **kw):
        kw["stats"]["draft_pairs"] = {mid: str(lib / f"dflash-{mid}.gguf")
                                      for mid in pairs}
        return []

    monkeypatch.setattr(srv.discovery, "scan_dirs", fake_scan)


def test_sync_add_companions_adds_a_drafter_to_an_entry(monkeypatch, tmp_path,
                                                        capsys):
    """A drafter dropped next to a model the config already carries joins
    its entry after `path`, or after its `mmproj`, above the next entry's
    comment, and only with --add-companions."""
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(
        tmp_path,
        "models:\n  muse:\n    path: muse.gguf\n    pin: true\n"
        "\n  # sampling (qwen3.6): t=1\n  qwen:\n    path: qwen.gguf\n"
        "    mmproj: mmproj-qwen.gguf\n")
    _drafter_beside(monkeypatch, lib, ["muse", "qwen"])
    (lib / "mmproj-qwen.gguf").write_bytes(b"x")
    before = cfg_path.read_text()
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    out = capsys.readouterr().out
    assert "already in sync" in out
    for mid in ("muse", "qwen"):
        assert out.count(f"  hint:    {mid}  (drafter dflash-{mid}.gguf pairs "
                         "with it; --add-companions adds it)") == 1
    assert cfg_path.read_text() == before
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    out = capsys.readouterr().out
    assert "update:  muse  (draft_gguf: dflash-muse.gguf)" in out
    assert "hint:" not in out
    cfg = load_config(cfg_path)
    assert cfg.models["muse"].draft_gguf == "dflash-muse.gguf"
    assert cfg.models["muse"].pin is True         # the hand-edit survives
    # The drafter is auto, as a scan pairs it: a load that cannot hold it
    # beside the experts leaves it out.
    assert cfg.models["muse"].speculative_auto is True
    note = srv.discovery.COMPANION_MARK_NOTE
    assert cfg_path.read_text().endswith(
        "  muse:\n    path: muse.gguf\n"
        f"    draft_gguf: dflash-muse.gguf  # {note}\n"
        "    speculative: auto\n    pin: true\n"
        "\n  # sampling (qwen3.6): t=1\n  qwen:\n    path: qwen.gguf\n"
        "    mmproj: mmproj-qwen.gguf\n"
        f"    draft_gguf: dflash-qwen.gguf  # {note}\n"
        "    speculative: auto\n")


@pytest.mark.parametrize("held", [
    "    draft_gguf: dflash-v1-muse.gguf\n",
    "    #draft_gguf: dflash-muse.gguf\n",
    "    speculative: false\n",
    "    speculative: off\n",
    '    speculative: "false"\n',
])
def test_sync_add_companions_leaves_a_drafter_out_of_a_held_entry(
        monkeypatch, tmp_path, capsys, held):
    """A drafter key the entry has, one commented out, or speculative
    decoding turned off: the plan and the write both leave the entry be."""
    cfg_path, lib = _sync_config(
        tmp_path, f"models:\n  muse:\n    path: muse.gguf\n{held}")
    _drafter_beside(monkeypatch, lib, ["muse"])
    before = cfg_path.read_text()
    for extra in (["--add-companions", "--dry-run"],
                  ["--add-companions", "--no-reload"], ["--no-reload"]):
        assert srv._cmd_sync(["--config", str(cfg_path), *extra]) == 0
        out = capsys.readouterr().out
        assert "already in sync" in out and "hint:" not in out
    assert cfg_path.read_text() == before


def test_sync_judges_a_discovery_stream_mark_again(monkeypatch, tmp_path, capsys):
    """A model marked over the memory budget by an earlier scan loses the
    mark once it fits, as after raising iogpu.wired_limit_mb; a stream key
    the user wrote stays. The scan reads the entry's own tables key."""
    from gmlx.config import load_config
    from gmlx.config import ModelCfg as MC

    note = srv.discovery.STREAM_MARK_NOTE
    cfg_path, lib = _sync_config(
        tmp_path,
        "models:\n"
        "  big:\n    path: big.gguf\n    tables: disk\n"
        f"    pin: true\n    stream: experts  # {note}\n"
        "\n  # mine: hand-tuned\n"
        "  mine:\n    path: mine.gguf\n    stream: experts\n"
        f"  cpu:\n    path: cpu.gguf\n    stream: cpu  # {note}\n")
    for name in ("big", "mine", "cpu"):
        (lib / f"{name}.gguf").write_bytes(b"x")
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    seen, envs = [], []
    fresh = {"stream": "experts", "speculative": False}

    def rescan(p, env=None):
        seen.append(os.path.basename(p))
        envs.append(env)
        return dict(fresh)

    monkeypatch.setattr(srv.discovery, "rescan_entry", rescan)
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    assert seen == ["big.gguf"]                   # only the marked entry
    assert envs == [{"GMLX_STREAM_PLE": "disk"}]
    assert "already in sync" in capsys.readouterr().out
    fresh.update(stream=None, speculative=True)
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    cfg = load_config(cfg_path)
    assert cfg.models["big"].stream is None
    assert cfg.models["big"].speculative is True  # as a fresh scan gives it
    assert cfg.models["big"].pin is True
    assert cfg.models["mine"].stream == "experts"
    assert cfg.models["cpu"].stream == "cpu"      # only an experts mark drops
    text = cfg_path.read_text()
    assert "    pin: true\n    speculative: auto\n\n  # mine: hand-tuned\n  mine:" in text
    assert text.count(note) == 1
    # A model the scan adds over the budget carries the mark.
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [
        MC(id="huge", path=str(lib / "huge.gguf"), stream="experts")])
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    assert srv._marked_stream_ids(cfg_path) == ["huge"]


def test_the_scaffold_marks_the_stream_key_it_writes():
    from gmlx.config import ModelCfg as MC

    text = srv.discovery.scaffold_yaml(
        [MC(id="hy3", path="/m/Hy3.gguf", stream="experts")], model_dirs=["/m"])
    assert f"stream: experts  # {srv.discovery.STREAM_MARK_NOTE}" in text


def test_init_keeps_a_moe_resident_that_its_table_brings_under(
        monkeypatch, tmp_path, capsys):
    """Flash-Next over the budget by its per-layer embedding table alone:
    the table streams from the file and the experts stay in memory, so
    init writes no stream key and pairs the NextN sidecar beside it, and
    the entry speculates."""
    from gmlx.config import load_config, resolve_model
    from helpers import FLASH_NEXT_MTP, flash_next_under_its_table

    lib = tmp_path / "lib"
    lib.mkdir()
    flash_next_under_its_table(monkeypatch, lib)
    out = tmp_path / "cfg.yaml"
    assert srv._cmd_init(["--out", str(out), "--models-dir", str(lib)]) == 0
    assert "larger than memory" not in capsys.readouterr().err
    text = out.read_text()
    assert "stream:" not in text
    assert f"    draft_gguf: {FLASH_NEXT_MTP}\n" in text
    cfg = load_config(str(out))
    ((mid, m),) = cfg.models.items()
    assert m.stream is None and m.draft_gguf == FLASH_NEXT_MTP
    assert resolve_model(mid, cfg).speculative is True


def test_sync_drops_the_mark_of_a_moe_that_its_table_brings_under(
        monkeypatch, tmp_path, capsys):
    """An entry an earlier scan marked because its table counted against
    the budget: sync drops the key, and --add-companions pairs the NextN
    sidecar into it in the same pass."""
    from gmlx.config import load_config
    from helpers import (FLASH_NEXT, FLASH_NEXT_MTP,
                         flash_next_under_its_table)

    note = srv.discovery.STREAM_MARK_NOTE
    cfg_path, lib = _sync_config(
        tmp_path, f"models:\n  flash-next:\n    path: {FLASH_NEXT}\n"
        f"    stream: experts  # {note}\n")
    flash_next_under_its_table(monkeypatch, lib)
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    out = capsys.readouterr().out
    assert ("update:  flash-next  (stream: experts dropped, the model fits "
            "the memory budget now)") in out
    assert f"update:  flash-next  (draft_gguf: {FLASH_NEXT_MTP})" in out
    m = load_config(str(cfg_path)).models["flash-next"]
    assert m.stream is None and m.draft_gguf == FLASH_NEXT_MTP
    assert cfg_path.read_text().endswith(
        f"  flash-next:\n    path: {FLASH_NEXT}\n    draft_gguf: "
        f"{FLASH_NEXT_MTP}  # {srv.discovery.COMPANION_MARK_NOTE}\n"
        "    speculative: auto\n")


@pytest.mark.parametrize("held", [
    "", "    draft_gguf: {mine}\n", "    speculative: false\n"])
def test_sync_add_companions_gives_a_quant_the_drafter_its_load_finds(
        monkeypatch, tmp_path, capsys, held):
    """A Flash-Next quant in its own folder, configured before a scan of
    that folder paired the NextN sidecar in the repo's MTP/: sync-models
    --add-companions over the folder adds the drafter `gmlx run` on the
    quant drafts with. Without the flag the plan names it in a hint and
    writes nothing. A drafter key, or speculative: false, keeps the entry
    as it is."""
    import numpy as np
    from gguf import GGUFWriter

    from gmlx.config import env_for, load_config, resolve_model

    def gguf(path, kv, tensors):
        path.parent.mkdir(parents=True, exist_ok=True)
        w = GGUFWriter(str(path), "qwen4exp")
        for key, value in kv.items():
            w.add_uint32(f"qwen4exp.{key}", value)
        for name in tensors:
            w.add_tensor(name, np.zeros(64, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return str(path)

    def sidecar(path):
        return gguf(path, {"block_count": 3, "embedding_length": 4096,
                           "nextn_predict_layers": 1}, ("blk.2.nextn.eh_proj.weight",))

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    repo = tmp_path / "unsloth__Qwen3.8-Flash-Next-GGUF"
    quant = repo / "UD-IQ4_XS"
    gguf(quant / "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf",
         {"block_count": 2, "embedding_length": 4096},
         ("token_embd.weight", "blk.0.attn_q.weight"))
    mtp = sidecar(repo / "MTP" / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf")
    mine = sidecar(tmp_path / "mine" / "my-drafter.gguf")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"server:\n  model_dirs:\n    - {quant}\nmodels:\n  fn:\n"
                        f"    path: Qwen3.8-Flash-Next-UD-IQ4_XS.gguf\n"
                        + held.format(mine=mine))
    before = cfg_path.read_text()
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    out = capsys.readouterr().out
    assert "already in sync" in out
    assert out.count(f"  hint:    fn  (drafter {mtp} pairs with it; "
                     "--add-companions adds it)") == (0 if held else 1)
    assert cfg_path.read_text() == before
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    out = capsys.readouterr().out
    if held:
        assert "already in sync" in out and "hint:" not in out
        assert cfg_path.read_text() == before
        return
    assert f"  update:  fn  (draft_gguf: {mtp})" in out
    cfg = load_config(str(cfg_path))
    assert (cfg.models["fn"].draft_gguf, cfg.models["fn"].speculative_auto) == (
        mtp, True)
    env = env_for(resolve_model("fn", cfg))
    assert (env["MLX_VLM_GGUF_SPECULATIVE"], env["MLX_VLM_GGUF_DRAFT"]) == ("1", mtp)


@pytest.mark.parametrize("marked,whole,keep_table,own", [
    (True, False, False, None), (False, False, False, None),
    (True, True, False, None), (True, True, True, None),
    (True, True, True, "auto"), (True, False, True, None),
    (True, False, True, "auto")])
def test_the_start_warns_of_a_mark_the_model_fits_without(monkeypatch,
                                                          tmp_path, capsys,
                                                          marked, whole,
                                                          keep_table, own):
    """An old discovery mark streams Flash-Next's experts on every start
    until sync-models drops it: the start says so once, in the server log.
    ``whole``: the config moved to a Mac the whole model fits, where a
    load the check clears holds the table. ``keep_table``: a shell
    GMLX_STREAM_PLE=0 keeps the table there, and the line says the model
    fits in memory, unless the model's own ``tables`` key (``own``)
    reads it from the file. Where the model fits only with its table read
    from the file, the shell's 0 keeps the mark, and the model's own key
    decides over it. A key the user wrote is theirs, and the start says
    nothing of it."""
    import ast
    import inspect
    import re
    import textwrap
    from pathlib import Path

    import gmlx.config as config_mod
    import gmlx.device as device
    from gmlx.config import load_config
    from helpers import FLASH_NEXT, flash_next_under_its_table

    note = f"  # {srv.discovery.STREAM_MARK_NOTE}" if marked else ""
    cfg_path, lib = _sync_config(
        tmp_path, f"models:\n  flash-next:\n    path: {FLASH_NEXT}\n"
        f"    stream: experts{note}\n"
        + (f"    tables: {own}\n" if own else ""))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    table = flash_next_under_its_table(monkeypatch, lib)
    if whole:
        big = device.stream_budget_bytes() + table
        monkeypatch.setattr(srv.discovery, "_stream_budget_bytes", lambda: big)
        monkeypatch.setattr(device, "stream_budget_bytes", lambda: big)
    if keep_table:
        # The shell's value as gmlx started.
        monkeypatch.setenv("GMLX_STREAM_PLE", "0")
        monkeypatch.setattr(config_mod, "SHELL_STREAM_PLE", "0")
    srv._warn_stale_stream_marks(load_config(str(cfg_path)), str(cfg_path))
    fits = ("fits in memory" if whole or (keep_table and not own)
            else "fits with its table read from the file")
    line = ("[server] warning: flash-next: a folder scan set stream: "
            f"experts, and the model now {fits}, so its experts stream. Run "
            "gmlx sync-models to keep them in memory.\n")
    warns = marked and (whole or not keep_table or own is not None)
    # A mark the model still needs keeps the rescan's own [discover] line.
    err = capsys.readouterr().err.splitlines(keepends=True)
    assert "".join(e for e in err if e.startswith("[server]")) == (
        line if warns else "")
    # A search for the line's fixed opening finds its troubleshooting entry.
    page = Path(__file__).parents[2] / "docs" / "troubleshooting.md"
    spans = [s for h in page.read_text().splitlines() if h.startswith("### ")
             for s in re.findall(r"`([^`]+)`", h)]
    assert any(line.split(": ", 2)[2].startswith(s) for s in spans)
    # The start makes the call once; a reload does not.
    tree = ast.parse(textwrap.dedent(inspect.getsource(srv._serve)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "_warn_stale_stream_marks"]
    assert len(calls) == 1


def test_sync_dry_run_keeps_a_drafter_pairing_unwritten(monkeypatch, tmp_path,
                                                        capsys):
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(
        tmp_path, "models:\n  muse:\n    path: muse.gguf\n")
    _drafter_beside(monkeypatch, lib, ["muse"])
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--dry-run"]) == 0
    assert "update:  muse  (draft_gguf: dflash-muse.gguf)" in \
        capsys.readouterr().out
    assert load_config(cfg_path).models["muse"].draft_gguf is None


def _vlm_library(monkeypatch, lib):
    """A model library as pull lays it out, read by a header classifier
    that goes by file name: unsloth's quant folders under a root mmproj,
    Bonsai beside its named mmproj, and a quant beside two mmprojs."""
    ds41 = lib / "unsloth__DeepSeek-V4.1-Flash-1017-GGUF"
    (ds41 / "UD-IQ2_XXS").mkdir(parents=True)
    bonsai = lib / "prism-ml__Ternary-Bonsai-2-27B-gguf"
    qwen = lib / "unsloth__Qwen3.8-27B-GGUF"
    for d in (bonsai, qwen):
        d.mkdir()
    for f in (ds41 / "mmproj-BF16.gguf", lib / _DS41_PATH,
              bonsai / "Ternary-Bonsai-2-27B-PQ2_0.gguf",
              bonsai / "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
              lib / _QWEN_PATH, qwen / "mmproj-BF16.gguf",
              qwen / "mmproj-F16.gguf"):
        f.write_bytes(b"GGUF")

    def classify(path):
        name = os.path.basename(path)
        arch = ("clip" if "mmproj" in name
                else "deepseek41" if "DeepSeek" in name else "qwen35")
        return srv.discovery._classify_meta(
            {"general.architecture": arch}, basename=name, path=path)

    monkeypatch.setattr(srv.discovery, "classify_gguf", classify)
    # The 1017 quant stays over the memory budget.
    monkeypatch.setattr(srv.discovery, "rescan_entry", lambda p, env=None: {
        "stream": "experts", "speculative": False})


_DS41_PATH = ("unsloth__DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ2_XXS/"
              "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf")
_QWEN_PATH = "unsloth__Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"


def _vlm_entries(qwen_extra="", bonsai_extra=""):
    """Every model of the library, so the scan adds none."""
    return (
        "models:\n"
        "  deepseek-v4.1-flash-1017-ud-iq2:\n"
        f"    path: {_DS41_PATH}\n"
        f"    stream: experts  # {srv.discovery.STREAM_MARK_NOTE}\n"
        f"  qwen3.8-27b-ud-q8:\n    path: {_QWEN_PATH}\n{qwen_extra}"
        "  # sampling: t=1 top_p=0.95\n"
        "  ternary-bonsai-2-27b-pq2:\n"
        "    path: prism-ml__Ternary-Bonsai-2-27B-gguf/"
        f"Ternary-Bonsai-2-27B-PQ2_0.gguf\n{bonsai_extra}")


@pytest.mark.parametrize("peer", [True, False], ids=["peer", "no-peer"])
def test_sync_add_companions_adds_an_mmproj_to_an_entry(monkeypatch,
                                                        tmp_path, peer):
    """An mmproj that arrived after its model's entry joins it, from the
    repository root over the quant folders and from beside the model. The
    scan's mark is written beside a paired peer only."""
    from gmlx.config import load_config
    monkeypatch.setattr(srv.discovery, "paired_mark_matters", lambda: peer)
    cfg_path, lib = _sync_config(tmp_path, _vlm_entries())
    _vlm_library(monkeypatch, lib)
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    cfg = load_config(cfg_path)
    ds41 = cfg.models["deepseek-v4.1-flash-1017-ud-iq2"]
    assert ds41.mmproj == "unsloth__DeepSeek-V4.1-Flash-1017-GGUF/mmproj-BF16.gguf"
    assert ds41.stream == "experts"
    assert cfg.models["qwen3.8-27b-ud-q8"].mmproj == \
        "unsloth__Qwen3.8-27B-GGUF/mmproj-BF16.gguf"   # first by name
    note = srv.discovery.COMPANION_MARK_NOTE
    # The scan paired it: a split under cluster: always drops it.
    assert (f"    mmproj: unsloth__Qwen3.8-27B-GGUF/mmproj-BF16.gguf  # {note}\n"
            + ("    mmproj_paired: true\n" if peer else "")
            + "  # sampling: t=1 top_p=0.95\n  ternary-bonsai-2-27b-pq2:"
            ) in cfg_path.read_text()
    assert cfg.models["qwen3.8-27b-ud-q8"].mmproj_paired is peer


def test_sync_without_add_companions_leaves_entries_alone(monkeypatch,
                                                          tmp_path, capsys):
    """The plan names each mmproj it leaves out, once, and how to add it."""
    cfg_path, lib = _sync_config(tmp_path, _vlm_entries())
    _vlm_library(monkeypatch, lib)
    before = cfg_path.read_text()
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    out = capsys.readouterr().out
    assert "already in sync" in out
    for mid, mm in (
            ("deepseek-v4.1-flash-1017-ud-iq2",
             "unsloth__DeepSeek-V4.1-Flash-1017-GGUF/mmproj-BF16.gguf"),
            ("qwen3.8-27b-ud-q8", "unsloth__Qwen3.8-27B-GGUF/mmproj-BF16.gguf"),
            ("ternary-bonsai-2-27b-pq2", "prism-ml__Ternary-Bonsai-2-27B-gguf/"
             "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf")):
        assert out.count(f"  hint:    {mid}  (mmproj {mm} pairs with it; "
                         "--add-companions adds it)") == 1
    assert out.count("hint:") == 3
    assert cfg_path.read_text() == before


def test_sync_add_companions_keeps_an_mmproj_key_the_entry_has(monkeypatch,
                                                               tmp_path):
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(tmp_path, _vlm_entries(
        qwen_extra="    mmproj: unsloth__Qwen3.8-27B-GGUF/mmproj-F16.gguf\n"))
    _vlm_library(monkeypatch, lib)
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    cfg = load_config(cfg_path)
    assert cfg.models["qwen3.8-27b-ud-q8"].mmproj == \
        "unsloth__Qwen3.8-27B-GGUF/mmproj-F16.gguf"
    text = cfg_path.read_text()
    assert "    mmproj: unsloth__Qwen3.8-27B-GGUF/mmproj-F16.gguf\n" in text
    assert "Qwen3.8-27B-GGUF/mmproj-BF16" not in text


def test_sync_add_companions_respects_a_commented_out_mmproj(monkeypatch,
                                                             tmp_path, capsys):
    """A `#mmproj:` line keeps the model text-only on purpose."""
    bonsai = ("    #mmproj: prism-ml__Ternary-Bonsai-2-27B-gguf/"
              "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf\n")
    cfg_path, lib = _sync_config(tmp_path, _vlm_entries(bonsai_extra=bonsai))
    _vlm_library(monkeypatch, lib)
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "update:  deepseek-v4.1-flash-1017-ud-iq2" in out
    assert "ternary-bonsai" not in out
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    text = cfg_path.read_text()
    assert text.endswith("Ternary-Bonsai-2-27B-PQ2_0.gguf\n" + bonsai)


@pytest.mark.parametrize("quants", [
    # One GLM model, converted under two arch spellings.
    {"UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf": "glm5-next",
     "old-glm5next/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf": "glm5next"},
    {"UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf": "glm5-next",
     "UD-IQ4_XS/GLM-5.3-UD-IQ4_XS-00001-of-00005.gguf": "glm5-next"},
])
def test_sync_add_companions_leaves_a_root_mmproj_over_unlike_entries(
        monkeypatch, tmp_path, capsys, quants):
    """A root mmproj over quant folders whose configured models differ in
    name or arch joins none of them."""
    repo = "unsloth__GLM-5.3-Flash-GGUF"
    entries = "".join(f"  glm{i}:\n    path: {repo}/{rel}\n"
                      for i, rel in enumerate(quants))
    cfg_path, lib = _sync_config(tmp_path, "models:\n" + entries)
    for rel in ["mmproj-F16.gguf", *quants]:
        (lib / repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (lib / repo / rel).write_bytes(b"GGUF")

    def classify(path):
        name = os.path.basename(path)
        arch = ("clip" if name.startswith("mmproj")
                else quants[os.path.relpath(path, lib / repo)])
        return srv.discovery._classify_meta(
            {"general.architecture": arch, f"{arch}.expert_count": 256},
            basename=name, path=path)

    monkeypatch.setattr(srv.discovery, "classify_gguf", classify)
    before = cfg_path.read_text()
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    captured = capsys.readouterr()
    assert "already in sync" in captured.out
    assert "differ in name or arch" in captured.err
    assert cfg_path.read_text() == before


def _mmproj_beside(monkeypatch, lib, pairs):
    """A scan that pairs each configured id in ``pairs`` with an mmproj
    beside its model."""
    for mid in pairs:
        (lib / f"{mid}.gguf").write_bytes(b"x")

    def fake_scan(specs, dirs, **kw):
        kw["stats"]["mmproj_pairs"] = {mid: str(lib / f"mmproj-{mid}.gguf")
                                       for mid in pairs}
        return []

    monkeypatch.setattr(srv.discovery, "scan_dirs", fake_scan)


@pytest.mark.parametrize("tail, held", [
    ("#    mmproj: mmproj-old.gguf\n", True),
    ("#  old:\n#    path: old.gguf\n#    mmproj: mmproj-old.gguf\n", False),
])
def test_sync_add_companions_reads_a_key_commented_out_at_column_0(
        monkeypatch, tmp_path, capsys, tail, held):
    """A comment toggle puts the `#` at column 0. A key commented out that
    way keeps the entry text-only, and a plain sync names no mmproj for
    it; a whole entry commented out below one speaks only for itself."""
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(
        tmp_path, f"models:\n  muse:\n    path: muse.gguf\n{tail}")
    _mmproj_beside(monkeypatch, lib, ["muse"])
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    assert ("hint:" in capsys.readouterr().out) is not held
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    mmproj = load_config(cfg_path).models["muse"].mmproj
    assert mmproj == (None if held else "mmproj-muse.gguf")
    assert cfg_path.read_text().endswith(tail)


def test_sync_add_companions_writes_into_a_flow_style_entry(monkeypatch,
                                                            tmp_path):
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(
        tmp_path, "models:\n  muse: {path: muse.gguf, pin: true}\n")
    _mmproj_beside(monkeypatch, lib, ["muse"])
    assert srv._cmd_sync(["--config", str(cfg_path), "--add-companions",
                          "--no-reload"]) == 0
    # No peer is paired: the scan's mark is left out.
    assert cfg_path.read_text().endswith(
        "  muse: {path: muse.gguf, mmproj: mmproj-muse.gguf, pin: true}\n")
    assert load_config(cfg_path).models["muse"].mmproj == "mmproj-muse.gguf"


_HEAD = ("models:\n"
         "  # Optional per-model keys:\n"
         "  #   pin: true\n")
_QWEN3 = "  # sampling (qwen3): t=0.6 top_p=0.95 top_k=20\n  qwen3:\n    path: qwen3.gguf\n"
_GLM = "  # sampling (glm + gguf): t=1 top_p=0.95\n  glm:\n    path: glm.gguf\n    pin: true\n"
_GEMMA = "  # sampling (gemma): t=1 top_p=0.95 top_k=64\n  gemma:\n    path: gemma.gguf\n"
_ALIASES = "\n# Friendly request names:\naliases: {}\n"


def _sync_sampling(monkeypatch, tmp_path, body, keep, new=()):
    """Run sync-models on ``body`` with the files of the ``keep`` ids on
    disk, and a scan that finds the ``new`` ids with their sampling
    comment."""
    from gmlx.config import ModelCfg as MC
    cfg_path, lib = _sync_config(tmp_path, body)
    for mid in keep:
        (lib / f"{mid}.gguf").write_bytes(b"x")
    notes = dict(new)
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [
        MC(id=mid, path=str(lib / f"{mid}.gguf")) for mid in notes])
    monkeypatch.setattr(srv.discovery, "family_comment",
                        lambda mc: notes.get(mc.id, ""))
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    text = cfg_path.read_text()
    srv.load_config(cfg_path)                     # the file still parses
    return text.split("models:\n", 1)[1]


@pytest.mark.parametrize("sep", ["", "\n"])
@pytest.mark.parametrize("gone", ["qwen3", "glm", "gemma"])
def test_sync_removes_the_sampling_comment_of_a_removed_entry(
        monkeypatch, tmp_path, gone, sep):
    """The comment discovery wrote above an entry goes with it, and the
    next entry keeps its own, blank line and all."""
    entries = {"qwen3": _QWEN3, "glm": _GLM, "gemma": _GEMMA}
    body = sep.join(entries.values()) + _ALIASES
    got = _sync_sampling(monkeypatch, tmp_path, _HEAD + body,
                         [m for m in entries if m != gone])
    # The blank line after a first entry stays below the block's head.
    lead = sep if gone == "qwen3" else ""
    del entries[gone]
    assert got == (_HEAD.split("models:\n", 1)[1] + lead
                   + sep.join(entries.values()) + _ALIASES)


def test_sync_keeps_the_comments_the_user_wrote_above_a_removed_entry(
        monkeypatch, tmp_path):
    mine = "\n  # glm: my test quant\n  # sampling: t=0.3, as I serve it\n"
    got = _sync_sampling(monkeypatch, tmp_path,
                         _HEAD + _QWEN3 + mine + _GLM + _GEMMA,
                         ["qwen3", "gemma"])
    assert got == _HEAD.split("models:\n", 1)[1] + _QWEN3 + mine + _GEMMA


def test_sync_writes_a_new_entry_directly_under_its_sampling_comment(
        monkeypatch, tmp_path):
    """New entries go at the top of the block, below its head comment, and
    the entry that was first keeps its comment."""
    got = _sync_sampling(
        monkeypatch, tmp_path, _HEAD + _QWEN3 + _GLM, ["qwen3", "glm"],
        new=[("ds41", "sampling (deepseek41): t=1 top_p=0.95"),
             ("q36", "sampling (qwen3.6 + gguf): t=1")])
    assert got == (_HEAD.split("models:\n", 1)[1]
                   + "  # sampling (deepseek41): t=1 top_p=0.95\n"
                   "  ds41:\n    path: ds41.gguf\n"
                   "  # sampling (qwen3.6 + gguf): t=1\n"
                   "  q36:\n    path: q36.gguf\n" + _QWEN3 + _GLM)


def test_sync_that_removes_every_entry_leaves_a_file_that_parses(
        monkeypatch, tmp_path):
    got = _sync_sampling(monkeypatch, tmp_path,
                         _HEAD + _QWEN3 + _GLM + _ALIASES, [])
    assert got == _HEAD.split("models:\n", 1)[1] + _ALIASES


_DS41 = "  # sampling (deepseek41): t=1 top_p=0.95\n  ds41:\n    path: ds41.gguf\n"


@pytest.mark.parametrize("gap, above", [
    ("\n", "  # my note on qwen3\n"),
    ("\n", "  # sampling (qwen3): t=0.6 top_p=0.95 top_k=20\n" * 3),
    ("\n", "  # sampling (qwen3): t=0.7\n  # my note on qwen3\n"),
    ("\n  # More on the block.\n\n", "  # my note on qwen3\n"),
    ("", ""),
    ("", "  # sampling (qwen3): t=0.7\n  # my note on qwen3\n"),
])
def test_a_new_first_entry_takes_no_comment_of_the_entry_below(
        monkeypatch, tmp_path, gap, above):
    """The comment lines after the head's last blank line run into the
    first entry and stay with it, below a new entry. With no blank line,
    as gmlx init wrote the head up to 0.4.17, the lines from its first
    sampling comment on do, and the rest of the head stays on top."""
    head = _HEAD.split("models:\n", 1)[1]
    got = _sync_sampling(
        monkeypatch, tmp_path, _HEAD + gap + above + _QWEN3 + _GLM,
        ["qwen3", "glm"], new=[("ds41", "sampling (deepseek41): t=1 top_p=0.95")])
    assert got == head + gap + _DS41 + above + _QWEN3 + _GLM


def _resync(monkeypatch, cfg_path, lib, new=(), image=None):
    """Run sync-models again on ``cfg_path``. The scan finds the ``new``
    ids with their sampling comment, and the image model ``image`` paired
    with a text encoder file."""
    from gmlx.config import ImageModelCfg, ModelCfg as MC
    notes = dict(new)
    for mid in notes:
        (lib / f"{mid}.gguf").write_bytes(b"x")

    def scan(specs, dirs, *, images, **kw):
        if image:
            images.append(ImageModelCfg(
                id=image, path=str(lib / f"{image}.gguf"),
                encoder=str(lib / "enc.gguf"), vae=str(lib / "vae.gguf")))
        return [MC(id=mid, path=str(lib / f"{mid}.gguf")) for mid in notes]

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setattr(srv.discovery, "family_comment",
                        lambda mc: notes.get(mc.id, ""))
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    text = cfg_path.read_text()
    srv.load_config(cfg_path)                     # the file still parses
    return text.split("models:", 1)[1]


def test_a_sync_after_one_that_removed_every_entry_keeps_the_block_head(
        monkeypatch, tmp_path):
    """Removing every entry leaves ``models:`` null with the block's head
    under it. A later write that adds no model leaves it null, and the
    next add goes below the head, blank line and all."""
    head = _HEAD.split("models:", 1)[1]
    image = "image_models:\n  z:\n    path: z.gguf\n    encoder: enc.gguf\n    vae: vae.gguf\n"
    cfg_path, lib = _sync_config(tmp_path, _HEAD + "\n" + _QWEN3 + _ALIASES)
    assert _resync(monkeypatch, cfg_path, lib) == head + _ALIASES
    assert _resync(monkeypatch, cfg_path, lib, image="z") == (
        head + _ALIASES + image)
    assert _resync(monkeypatch, cfg_path, lib, new=[
        ("ds41", "sampling (deepseek41): t=1 top_p=0.95")]) == (
        head + "\n" + _DS41 + _ALIASES + image)
    assert _resync(monkeypatch, cfg_path, lib, new=[
        ("q36", "sampling (qwen3.6 + gguf): t=1")]) == (
        head + "\n" + "  # sampling (qwen3.6 + gguf): t=1\n"
        "  q36:\n    path: q36.gguf\n" + _DS41 + _ALIASES + image)


@pytest.mark.parametrize("head, after", [
    ("  # my models\n  # none yet\n", _ALIASES),
    ("\n  # none yet\n", "\n# The end.\n"),
    ("\n", "# Friendly request names:\naliases: {}\n"),
    ("\n  # none yet\n  # more\n", ""),
    ("\n  # Optional per-model keys:\n", "aliases: {}\n"),
])
def test_an_add_to_a_null_models_block_goes_below_its_comment(
        monkeypatch, tmp_path, head, after):
    """The lines indented under a null ``models:`` are the block's head;
    the lines from the first one at column 0 on stay after the block. The
    next add goes below the head too, with or without a blank line."""
    cfg_path, lib = _sync_config(tmp_path, "models:" + head + after)
    gap = "\n" if after.startswith("\n") else ""
    assert _resync(monkeypatch, cfg_path, lib, new=[
        ("ds41", "sampling (deepseek41): t=1 top_p=0.95")]) == (
        head + gap + _DS41 + after)
    assert _resync(monkeypatch, cfg_path, lib, new=[
        ("q36", "sampling (qwen3.6 + gguf): t=1")]) == (
        head + gap + "  # sampling (qwen3.6 + gguf): t=1\n"
        "  q36:\n    path: q36.gguf\n" + _DS41 + after)


def test_sync_never_drops_hf_entries_on_unreadable_cache(monkeypatch, tmp_path,
                                                          capsys):
    # An unreadable hf cache means hf: entries CANNOT BE VERIFIED - removing
    # them turns a transient env problem (HF_HOME set in another shell) into a
    # destructive config write.
    from gmlx.config import MissingModelFile, load_config
    cfg_path, lib = _sync_config(
        tmp_path, "models:\n  hfm:\n    path: hf:org/repo/f.gguf\n")
    real = srv.resolve_path

    def fake_resolve(p, dirs):
        if str(p).startswith("hf:"):
            raise MissingModelFile("hf model is not in the local cache")
        return real(p, dirs)

    monkeypatch.setattr(srv, "resolve_path", fake_resolve)
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    monkeypatch.setattr(srv, "_hf_cache_readable", lambda: False)
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    assert "hfm" in load_config(cfg_path).models          # kept, not dropped
    err = capsys.readouterr().err
    assert "unreadable" in err
    # With a readable cache the same miss is a real removal.
    monkeypatch.setattr(srv, "_hf_cache_readable", lambda: True)
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    assert "hfm" not in load_config(cfg_path).models


def test_sync_keeps_relative_entries_when_root_missing(monkeypatch, tmp_path,
                                                       capsys):
    # A missing model_dirs root (unmounted disk) must not mass-drop the entries
    # under it - they are unverifiable, not gone.
    from gmlx.config import load_config
    gone_root = tmp_path / "unmounted"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"server:\n  model_dirs:\n    - {gone_root}\n"
                        "models:\n  m1:\n    path: m1.gguf\n")
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    assert "m1" in load_config(cfg_path).models
    assert "model_dirs root" in capsys.readouterr().err


def test_sync_drops_dangling_absolute_paths(monkeypatch, tmp_path):
    # Absolute-path entries get the same the-file-is-gone reconciliation the
    # relative ones always had.
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(
        tmp_path,
        f"models:\n  abs-gone:\n    path: {tmp_path}/gone-abs.gguf\n"
        "  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    cfg = load_config(cfg_path)
    assert "abs-gone" not in cfg.models and "keep" in cfg.models


def test_sync_dry_run_leaves_file_untouched(monkeypatch, tmp_path, capsys):
    cfg_path, lib = _sync_config(tmp_path, "models:\n  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    original = cfg_path.read_text()
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])
    rc = srv._cmd_sync(["--config", str(cfg_path), "--dry-run"])
    assert rc == 0
    assert cfg_path.read_text() == original           # nothing written
    out = capsys.readouterr().out
    assert "add:" in out and "newbie" in out and "dry run" in out


def test_sync_preserves_comments(monkeypatch, tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "keep.gguf").write_bytes(b"x")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "# my hand-written header\n"
        f"server:\n  model_dirs:\n    - {lib}\n"
        "models:\n  keep:\n    path: keep.gguf   # do not touch\n")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])
    rc = srv._cmd_sync(["--config", str(cfg_path)])
    assert rc == 0
    text = cfg_path.read_text()
    assert "# my hand-written header" in text and "# do not touch" in text
    assert "newbie" in text


def test_sync_long_path_stays_on_one_line(monkeypatch, tmp_path):
    """ruamel's default 80-col wrap used to fold long spliced values (hf: cache
    refs) onto a continuation line; the writer now never wraps."""
    cfg_path, lib = _sync_config(tmp_path, "models:\n  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    long_ref = ("hf:unsloth/Qwen3.6-27B-Instruct-GGUF-with-a-very-long-repo-name/"
                "Qwen3.6-27B-Instruct-UD-Q6_K_XL-part-00001-of-00002.gguf")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="longish", path=long_ref)])
    rc = srv._cmd_sync(["--config", str(cfg_path)])
    assert rc == 0
    assert f"path: {long_ref}\n" in cfg_path.read_text()


def test_sync_splices_family_comment(monkeypatch, tmp_path):
    """A spliced entry with a detected family carries the same above-the-entry
    model-card comment the scaffold writes."""
    cfg_path, lib = _sync_config(tmp_path, "models:\n  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="qw", path=str(lib / "qw.gguf"),
                                      family="qwen3.6")])
    rc = srv._cmd_sync(["--config", str(cfg_path)])
    assert rc == 0
    text = cfg_path.read_text()
    assert "qw:" in text
    assert "# sampling (qwen3.6): t=1 top_p=0.95 top_k=20" in text
    # Above the key, not trailing it.
    assert text.index("# sampling (qwen3.6)") < text.index("qw:")


def test_sync_inserts_new_entry_before_trailing_comment_block(monkeypatch, tmp_path):
    """The scaffold ends the models block with a commented talk:/assistant: hint
    block that ruamel anchors to the LAST entry; appending would land new
    entries after those hints. Splices go at the top of the block instead."""
    cfg_path, lib = _sync_config(
        tmp_path,
        "models:\n  keep:\n    path: keep.gguf\n"
        "# talk:\n#   stt: whisper-large\n#   tts: kokoro\n")
    (lib / "keep.gguf").write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    text = cfg_path.read_text()
    assert text.index("newbie:") < text.index("# talk:")
    from gmlx.config import load_config
    assert set(load_config(cfg_path).models) == {"keep", "newbie"}


def test_sync_no_config_errors(monkeypatch, capsys):
    monkeypatch.setattr(srv, "default_config_paths", lambda **kw: [])
    rc = srv._cmd_sync([])
    assert rc == 2
    assert "no config found" in capsys.readouterr().err


def test_sync_already_in_sync_no_write(monkeypatch, tmp_path, capsys):
    cfg_path, lib = _sync_config(tmp_path, "models:\n  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    original = cfg_path.read_text()
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    rc = srv._cmd_sync(["--config", str(cfg_path)])
    assert rc == 0
    assert cfg_path.read_text() == original
    assert "already in sync" in capsys.readouterr().out


def test_main_dispatches_sync(monkeypatch):
    called = {}
    monkeypatch.setattr(srv, "_cmd_sync",
                        lambda argv, prog=None: called.setdefault("sync", argv) or 0)
    srv.main(["sync-models", "--config", "x.yaml"])
    assert called["sync"] == ["--config", "x.yaml"]


# _reload_running: after init/sync rewrites a config, SIGHUP a server running from it
def test_reload_running_signals_and_reports(monkeypatch, capsys):
    import gmlx.serve.lifecycle as lc
    seen = {}

    def _fake_reload(p):
        seen["path"] = p
        return [("127.0.0.1", 8080, 42)]

    monkeypatch.setattr(lc, "reload_config", _fake_reload)
    srv._reload_running("/some/cfg.yaml", skip=False)
    assert seen["path"].endswith("cfg.yaml")           # expanded to an abspath
    out = capsys.readouterr().out
    assert "reloaded the running server at 127.0.0.1:8080 (pid 42)" in out


def test_a_sighup_reload_names_the_services_a_missing_extra_left_off(monkeypatch, capsys,
                                                                     tmp_path):
    import gmlx.serve.lifecycle as lc
    log = tmp_path / "server.log"
    log.write_text("[server] server.stt is off: its optional stt extra is not installed. "
                   "To add it: old\n")
    monkeypatch.setattr(lc, "log_offsets",
                        lambda: {("127.0.0.1", 8080): (str(log), log.stat().st_size)})

    def reload(p):
        with open(log, "a") as f:
            f.write("[server] server.tts is off: its optional tts extra is not installed. "
                    "To add it: pip install 'gmlx[tts]'\n"
                    "[server] SIGHUP config reload: {'models': 1}\n")
        return [("127.0.0.1", 8080, 42)]

    monkeypatch.setattr(lc, "reload_config", reload)
    srv._reload_running("/some/cfg.yaml", skip=False)
    err = capsys.readouterr().err
    assert ("note: server.tts is off: its optional tts extra is not installed. "
            "To add it: pip install 'gmlx[tts]'\n") in err
    assert "To add it: old" not in err


def test_the_services_off_wait_ends_at_its_timeout(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import gmlx.serve.lifecycle as lc
    log = tmp_path / "server.log"
    log.write_text("[server] server.stt is off: its optional stt extra is not installed.\n")
    clock = SimpleNamespace(now=0.0, naps=[])

    def sleep(s):
        clock.naps.append(s)
        clock.now += s

    monkeypatch.setattr(lc, "time", SimpleNamespace(monotonic=lambda: clock.now,
                                                    sleep=sleep))
    assert lc.services_off_after(str(log), 0, timeout=0.3) == [
        "[server] server.stt is off: its optional stt extra is not installed."]
    # The log never says the reload is done: it polls until the timeout.
    assert clock.naps == [0.1, 0.1, 0.1] and clock.now >= 0.3
    assert lc.services_off_after(str(tmp_path / "gone.log"), 0) == []


def test_reload_running_skip_is_noop(monkeypatch):
    import gmlx.serve.lifecycle as lc
    called = {"reload": False}
    monkeypatch.setattr(lc, "reload_config",
                        lambda p: called.__setitem__("reload", True) or [])
    srv._reload_running("/some/cfg.yaml", skip=True)   # --no-reload
    assert called["reload"] is False                   # never consulted lifecycle


def test_reload_running_never_raises(monkeypatch, capsys):
    import gmlx.serve.lifecycle as lc

    def _boom(p):
        raise RuntimeError("signalling blew up")

    monkeypatch.setattr(lc, "reload_config", _boom)
    srv._reload_running("/some/cfg.yaml", skip=False)  # a reload hiccup must not fail
    assert capsys.readouterr().out == ""               # swallowed, nothing printed


def test_reload_running_no_servers_is_quiet(monkeypatch, capsys):
    import gmlx.serve.lifecycle as lc
    monkeypatch.setattr(lc, "reload_config", lambda p: [])
    srv._reload_running("/some/cfg.yaml", skip=False)
    assert capsys.readouterr().out == ""               # nothing running -> no note


def _foreground(monkeypatch, tmp_path, *, answer, off=None):
    """A config at port 18431, a server that answers /health there with no
    runfile, and a /v1/reload that answers ``answer``, naming the services
    ``off`` it left off for a missing extra."""
    import io
    import json
    import urllib.error

    import gmlx.serve.lifecycle as lc
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("server:\n  port: 18431\n  api_key: k\n  model_dirs: []\n")
    monkeypatch.setattr(lc, "reload_over_http", _RELOAD_OVER_HTTP)
    monkeypatch.setattr(lc, "reload_config", lambda p: [])
    monkeypatch.setattr(lc, "list_runs", lambda: [])
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: True)
    posted = []

    def post(url, payload=None, *, api_key=None, timeout=5.0):
        posted.append((url, api_key))
        if answer != 200:
            body = io.BytesIO(json.dumps({
                "message": "reload requires a --config launch"}).encode())
            raise urllib.error.HTTPError(url, answer, "", {}, body)
        return {"status": "success"} | ({"services_off": off} if off else {})

    monkeypatch.setattr(lc, "post_json", post)
    return str(cfg), posted


def test_a_server_with_no_runfile_reloads_over_http(monkeypatch, tmp_path,
                                                    capsys):
    cfg, posted = _foreground(monkeypatch, tmp_path, answer=200)
    srv._reload_running(cfg, skip=False)
    assert posted == [("http://127.0.0.1:18431/v1/reload", "k")]
    assert ("reloaded the running server at 127.0.0.1:18431 to pick up the "
            "config change") in capsys.readouterr().out


def test_a_reload_names_the_services_a_missing_extra_left_off(monkeypatch, tmp_path,
                                                             capsys):
    hint = "pip install 'gmlx[stt]'"
    cfg, _posted = _foreground(monkeypatch, tmp_path, answer=200, off={"stt": hint})
    srv._reload_running(cfg, skip=False)
    got = capsys.readouterr()
    assert "reloaded the running server at 127.0.0.1:18431" in got.out
    assert ("server.stt is off, because its optional stt extra is not installed. "
            f"To add it: {hint}") in got.err


def test_a_server_that_cannot_reload_is_named_with_why(monkeypatch, tmp_path,
                                                       capsys):
    cfg, posted = _foreground(monkeypatch, tmp_path, answer=501)
    srv._reload_running(cfg, skip=False)
    assert posted
    assert ("the server at 127.0.0.1:18431 did not reload (reload requires a "
            "--config launch); restart it") in capsys.readouterr().err


def test_no_http_reload_reaches_a_server_with_a_runfile_or_none(
        monkeypatch, tmp_path, capsys):
    import gmlx.serve.lifecycle as lc
    cfg, posted = _foreground(monkeypatch, tmp_path, answer=200)
    # A managed server of another config holds the port.
    monkeypatch.setattr(lc, "list_runs", lambda: [{"port": 18431}])
    monkeypatch.setattr(lc, "identity_ok", lambda r: True)
    srv._reload_running(cfg, skip=False)
    monkeypatch.setattr(lc, "list_runs", lambda: [])
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: False)
    srv._reload_running(cfg, skip=False)
    assert posted == [] and capsys.readouterr() == ("", "")


def test_sync_reloads_running_server(monkeypatch, tmp_path):
    """The end-to-end wiring: a real `sync-models` that writes the config calls
    `_reload_running` with the config path so a live server picks up the change."""
    cfg_path, lib = _sync_config(tmp_path, "models:\n  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])
    reloaded = {}
    monkeypatch.setattr(srv, "_reload_running",
                        lambda path, *, skip: reloaded.update(path=str(path), skip=skip))
    rc = srv._cmd_sync(["--config", str(cfg_path)])
    assert rc == 0
    assert reloaded["path"] == str(cfg_path) and reloaded["skip"] is False


def test_sync_dry_run_does_not_reload(monkeypatch, tmp_path):
    """A dry run writes nothing, so there is nothing for a server to reload."""
    cfg_path, lib = _sync_config(tmp_path, "models:\n  keep:\n    path: keep.gguf\n")
    (lib / "keep.gguf").write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie", path=str(lib / "newbie.gguf"))])
    called = {"reload": False}
    monkeypatch.setattr(srv, "_reload_running",
                        lambda *a, **k: called.__setitem__("reload", True))
    rc = srv._cmd_sync(["--config", str(cfg_path), "--dry-run"])
    assert rc == 0
    assert called["reload"] is False                   # no write => no reload


# per-request timing log (server_patches)
def _access_record(path):
    """A uvicorn access LogRecord: args = (client, method, full_path, ver, status)."""
    return logging.LogRecord(
        "uvicorn.access", logging.INFO, "", 0,
        '%s - "%s %s HTTP/%s" %s', ("127.0.0.1:1", "GET", path, "1.1", 200), None)


def test_access_noise_filter_drops_polls_and_timed_paths():
    f = sp_obs._AccessNoiseFilter()
    assert f.filter(_access_record("/health")) is False        # menu-bar poll noise
    assert f.filter(_access_record("/v1/metrics?x=1")) is False  # query stripped first
    assert f.filter(_access_record("/v1/chat/completions")) is False  # we log it richly
    assert f.filter(_access_record("/v1/models")) is False     # menu-bar/web-UI poll
    assert f.filter(_access_record("/v1/models?x=1")) is False
    assert f.filter(_access_record("/v1/reload")) is True


def test_access_noise_filter_keeps_malformed_record():
    # A record without the expected 5-tuple is passed through, never dropped/crashed.
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, "plain", None, None)
    assert sp_obs._AccessNoiseFilter().filter(rec) is True


def test_uvicorn_log_config_timestamps_and_filters():
    cfg = sp.uvicorn_log_config()
    assert "%(asctime)s" in cfg["formatters"]["access"]["fmt"]
    assert "%(asctime)s" in cfg["formatters"]["default"]["fmt"]
    assert "kq_access_noise" in cfg["filters"]
    assert "kq_access_noise" in cfg["loggers"]["uvicorn.access"]["filters"]
    # The filter's dotted "()" factory path must resolve, or serve dies at
    # startup with "Unable to configure filter 'kq_access_noise'" (dictConfig
    # imports it; a module move breaks the string without any import error).
    import importlib

    factory = cfg["filters"]["kq_access_noise"]["()"]
    mod, _, cls = factory.rpartition(".")
    assert callable(getattr(importlib.import_module(mod), cls))


def test_uvicorn_log_config_level_reaches_app_loggers():
    """--log-level must govern the whole server, not just uvicorn's own
    loggers: the level lands on the gmlx dictConfig entry, which also covers
    the copied mlx-vlm and mlx-lm loggers under gmlx._vendor (trace maps to
    DEBUG, since stdlib logging has no TRACE level)."""
    cfg = sp.uvicorn_log_config()
    assert cfg["loggers"]["gmlx"]["level"] == "INFO"
    assert not [n for n in cfg["loggers"] if n.startswith("gmlx.")]
    cfg = sp.uvicorn_log_config("debug")
    assert cfg["loggers"]["gmlx"]["level"] == "DEBUG"
    cfg = sp.uvicorn_log_config("error")
    assert cfg["loggers"]["gmlx"]["level"] == "ERROR"
    cfg = sp.uvicorn_log_config("trace")
    assert cfg["loggers"]["gmlx"]["level"] == "DEBUG"



def test_format_timing_line_has_fields_and_handles_missing():
    line = sp_obs._format_timing_line({
        "timestamp_unix": 0, "endpoint": "/chat/completions", "model": "qwen3.6-27b",
        "prompt_tokens": 812, "generated_tokens": 240, "ttft_s": 0.34,
        "prefill_tok_s": 910.2, "decode_tok_s": 22.4, "request_elapsed_s": 11.0,
    })
    assert line.startswith("[req] ")
    for tok in ("/chat/completions", "qwen3.6-27b", "prompt=812", "gen=240",
                "ttft=0.34s", "prefill=910t/s", "decode=22.4t/s", "total=11.00s"):
        assert tok in line
    # Missing timing fields render as '-', not a crash.
    sparse = sp_obs._format_timing_line({"endpoint": "/v1/messages", "model": "m"})
    assert "ttft=-s" in sparse and "prompt=0" in sparse


def test_format_timing_line_appends_nondefault_finish():
    line = sp_obs._format_timing_line({"endpoint": "/x", "model": "m",
                                   "finish_reason": "length"})
    assert "finish=length" in line
    stopped = sp_obs._format_timing_line({"endpoint": "/x", "model": "m",
                                      "finish_reason": "stop"})
    assert "finish=" not in stopped                    # the common case stays terse


def _install_timing_on_fake(monkeypatch):
    """Swap mlx_vlm's metrics store for a fresh fake class (new each call so the
    in-place wrap never leaks across tests), then install the timing wrap on it."""
    class FakeStore:
        def __init__(self):
            self.ok = []
            self.fail = []

        def record_success(self, envelope):
            self.ok.append(envelope)

        def record_failure(self, *, endpoint, model, stream, error):
            self.fail.append((endpoint, model, error))

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    monkeypatch.setattr(gen, "ServerMetricsStore", FakeStore)
    sp.install_request_timing_log()
    return FakeStore


def test_request_timing_log_prints_on_success(monkeypatch, capsys):
    store_cls = _install_timing_on_fake(monkeypatch)
    s = store_cls()
    s.record_success({"endpoint": "/chat/completions", "model": "m",
                      "generated_tokens": 5, "request_elapsed_s": 1.0})
    assert len(s.ok) == 1                              # original still ran
    out = capsys.readouterr().out
    assert "[req]" in out and "/chat/completions" in out and "gen=5" in out


def test_request_timing_log_prints_on_failure(monkeypatch, capsys):
    store_cls = _install_timing_on_fake(monkeypatch)
    s = store_cls()
    s.record_failure(endpoint="/v1/messages", model="m", stream=False, error="boom")
    assert s.fail == [("/v1/messages", "m", "boom")]   # original still ran
    out = capsys.readouterr().out
    assert "failed boom" in out and "/v1/messages" in out


def test_request_timing_log_is_idempotent(monkeypatch):
    store_cls = _install_timing_on_fake(monkeypatch)
    wrapped = store_cls.record_success
    sp.install_request_timing_log()                    # second call is a no-op
    assert store_cls.record_success is wrapped         # not double-wrapped


def test_request_timing_log_survives_bad_envelope(monkeypatch, capsys):
    # _format_timing_line raising must not propagate out of record_success.
    store_cls = _install_timing_on_fake(monkeypatch)
    monkeypatch.setattr(sp_obs, "_format_timing_line",
                        lambda e: (_ for _ in ()).throw(RuntimeError("nope")))
    s = store_cls()
    s.record_success({"endpoint": "/x"})               # must not raise
    assert len(s.ok) == 1                              # original still recorded


def test_sync_from_hf_cache_adds_and_sets_flag(monkeypatch, tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"server:\n  model_dirs:\n    - {lib}\nmodels: {{}}\n")
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **k: [])
    monkeypatch.setattr(
        srv.discovery, "scan_hf_cache",
        lambda **kw: [ModelCfg(id="cached", path="hf:org/repo/c-Q4_K_M.gguf")])
    rc = srv._cmd_sync(["--config", str(cfg_path), "--from-hf-cache"])
    assert rc == 0
    from gmlx.config import load_config
    cfg = load_config(cfg_path)
    assert cfg.hf_cache is True                       # flipped on for cache entries
    assert cfg.models["cached"].path == "hf:org/repo/c-Q4_K_M.gguf"


def test_sync_from_hf_cache_implied_by_config_flag(monkeypatch, tmp_path):
    """A config already carrying hf_cache: true syncs the cache without the flag."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("server:\n  hf_cache: true\nmodels: {}\n")
    seen = {}

    def _scan(**kw):
        seen["called"] = True
        return [ModelCfg(id="c", path="hf:o/r/c-Q4_K_M.gguf")]

    monkeypatch.setattr(srv.discovery, "scan_hf_cache", _scan)
    rc = srv._cmd_sync(["--config", str(cfg_path)])    # no --from-hf-cache flag
    assert rc == 0
    assert seen.get("called") is True                  # cache scanned anyway


# _serve bind policy (api-key / --no-auth) + SIGHUP reload wiring
def _stub_serving_stack(monkeypatch):
    """Stub every install/registration _serve performs, plus uvicorn.run, so the
    policy logic runs without touching mlx-vlm state or binding a port.
    Returns the call-recorder dict; ``calls["order"]`` lists the patch
    install, the heap freeze, the SIGHUP handler, the preload and the
    SIGTERM handler in the order they ran. The freeze is stubbed so no test
    freezes its heap."""
    import signal

    import uvicorn

    import gmlx.serve.residency as residency_mod
    import gmlx.serve.patches as sp_mod
    import gmlx.serve.patches.cluster as sp_cluster_mod
    import gmlx.serve.bridge_vlm as serving_mod

    calls = {"order": []}
    order = calls["order"]
    monkeypatch.setattr(serving_mod, "register_resolved_models", lambda cfg: None)
    monkeypatch.setattr(serving_mod, "resolved_models", lambda: {})
    monkeypatch.setattr(serving_mod, "install_gguf_server_bridge",
                        lambda: calls.__setitem__("bridge", True))
    monkeypatch.setattr(residency_mod, "install_gguf_residency_pool",
                        lambda **kw: calls.__setitem__("pool", kw))
    monkeypatch.setattr(sp_mod, "install_server_patches",
                        lambda cfg, reload_fn=None:
                        (order.append("patches"),
                         calls.__setitem__("patches_cfg", cfg)))
    monkeypatch.setattr(sp_cluster_mod, "prepare_cluster",
                        lambda cfg, off=False: calls.__setitem__("cluster", (cfg, off)))
    monkeypatch.setattr(srv, "_freeze_startup_heap",
                        lambda: order.append("freeze"))
    monkeypatch.setattr(sp_mod, "spawn_preload_warm",
                        lambda mid, extras=(), retain=True:
                        (order.append("preload_warm"),
                         calls.__setitem__("preload_warm", mid),
                         calls.__setitem__("preload_extras", list(extras)),
                         calls.__setitem__("preload_retain", retain)))
    monkeypatch.setattr(uvicorn, "run",
                        lambda *a, **kw: calls.__setitem__("uvicorn", kw))
    sigterm = signal.SIGTERM

    def on_signal(num, fn):
        if num == sigterm:
            order.append("sigterm")
            calls["sigterm"] = fn
        else:
            order.append("signal")
            calls["signal"] = (num, fn)

    monkeypatch.setattr(signal, "signal", on_signal)
    # The boot stamp writes the runfile of the port, which can be the
    # runfile of a real server on 127.0.0.1:8080.
    import gmlx.cluster as cluster_mod
    import gmlx.serve.lifecycle as lifecycle_mod
    monkeypatch.setattr(cluster_mod, "_server_env", cluster_mod._server_env)
    monkeypatch.setattr(lifecycle_mod, "stamp_run",
                        lambda host, port, **kw: calls.__setitem__("stamp", (host, port, kw)))
    return calls


def _one_model_cfg(**server_kw):
    return ServerCfg(models={"m": ModelCfg(id="m", path="/m.gguf")}, **server_kw)


def test_serve_freezes_the_startup_heap_before_any_load(monkeypatch):
    # The freeze runs once, after the patches import their modules and
    # before a service or chat model starts to load. The service warm runs
    # before the SIGHUP handler exists, so a reload cannot warm first.
    calls = _stub_serving_stack(monkeypatch)
    order = calls["order"]
    monkeypatch.setattr(srv, "_warm_service_models",
                        lambda cfg: order.append("warm"))
    assert srv._serve(_one_model_cfg(), _ns(), lambda: {}) == 0
    assert order == ["patches", "freeze", "warm", "signal", "preload_warm",
                     "sigterm"]


def test_serve_warms_the_services_after_the_freeze_with_no_preload(
        monkeypatch, tmp_path):
    import json

    import gmlx.serve.embeddings as emb

    calls = _stub_serving_stack(monkeypatch)
    order = calls["order"]
    warm = srv._warm_service_models
    monkeypatch.setattr(srv, "_warm_service_models",
                        lambda cfg: (order.append("warm"), warm(cfg)))
    monkeypatch.setattr(emb, "prewarm",
                        lambda path: order.append(("prewarm", path)))
    folder = tmp_path / "bge-m3"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "xlm-roberta"}))
    cfg = ServerCfg(models={}, embeddings=str(folder))
    assert srv._serve(cfg, _ns(), None) == 0
    assert "preload_warm" not in calls
    assert order == ["patches", "freeze", "warm", ("prewarm", str(folder)),
                     "signal", "sigterm"]


def test_a_cycle_made_after_the_startup_freeze_is_collected(frozen_startup_heap):
    import gc
    import weakref

    class _Node:
        pass

    assert gc.get_freeze_count() > 0
    node = _Node()
    node.self = node
    assert any(o is node for o in gc.get_objects())
    ref = weakref.ref(node)
    del node
    gc.collect()
    assert ref() is None


def test_serve_refuses_nonloopback_without_key(monkeypatch, capsys):
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("GMLX_API_KEY", raising=False)
    rc = srv._serve(_one_model_cfg(host="0.0.0.0"), _ns(), None)
    assert rc == 2
    assert "uvicorn" not in calls                     # never reached the bind
    err = capsys.readouterr().err
    # config is the sole key source now: the refusal points at `server.api_key`.
    assert "server.api_key" in err and "--no-auth" in err


def test_serve_nonloopback_no_auth_starts_with_warning(monkeypatch, capsys):
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("GMLX_API_KEY", raising=False)
    rc = srv._serve(_one_model_cfg(host="0.0.0.0"), _ns(no_auth=True), None)
    assert rc == 0
    assert "uvicorn" in calls
    assert "warning: binding" in capsys.readouterr().out


def test_serve_tags_an_entry_mtp_at_start_when_its_build_drafts(
        monkeypatch, tmp_path, capsys):
    # The table resolves the entry's path against model_dirs, as the build
    # does. An auto DeepSeek-V4 entry with no companion builds plain, so it
    # carries no [mtp] tag until a companion lands in its MTP/ folder.
    import numpy as np
    from gguf import GGUFWriter

    def gguf(path, arch, kv):
        path.parent.mkdir(parents=True, exist_ok=True)
        w = GGUFWriter(str(path), arch)
        for key, value in kv.items():
            w.add_uint32(key, value)
        w.add_tensor("token_embd.weight", np.zeros(64, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    folder = tmp_path / "DeepSeek-V4-Flash-GGUF"
    gguf(folder / "DeepSeek-V4-Flash-Q4_K_M.gguf", "deepseek4",
         {"deepseek4.embedding_length": 4096, "deepseek4.nextn_predict_layers": 1})
    cfg = ServerCfg(model_dirs=[str(tmp_path)], models={"dsv4": ModelCfg(
        id="dsv4", path="DeepSeek-V4-Flash-GGUF/DeepSeek-V4-Flash-Q4_K_M.gguf",
        speculative=True, speculative_auto=True)})

    def row():
        _stub_serving_stack(monkeypatch)
        assert srv._serve(cfg, _ns(), None) == 0
        (line,) = [ln for ln in capsys.readouterr().out.splitlines()
                   if ln.split()[:1] == ["dsv4"]]
        return line

    assert "[mtp]" not in row()
    gguf(folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf", "deepseek4-dspark",
         {"deepseek4-dspark.embedding_length": 4096})
    assert "[mtp]" in row()


def test_serve_loopback_without_key_ok(monkeypatch, capsys):
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("GMLX_API_KEY", raising=False)
    rc = srv._serve(_one_model_cfg(), _ns(), None)
    assert rc == 0
    assert "uvicorn" in calls
    assert "WARNING" not in capsys.readouterr().out


def test_serve_sets_the_until_eos_marker_unless_capped(monkeypatch):
    # With no --max-tokens, serve hands mlx-vlm the until-EOS marker, so a
    # request with no output cap runs until EOS or the context fills.
    import os
    sampling = pytest.importorskip("gmlx.serve.patches.sampling")
    monkeypatch.delenv("MLX_VLM_MAX_TOKENS", raising=False)
    _stub_serving_stack(monkeypatch)
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0
    assert os.environ["MLX_VLM_MAX_TOKENS"] == str(sampling.UNTIL_EOS)
    _stub_serving_stack(monkeypatch)
    assert srv._serve(_one_model_cfg(), _ns(max_tokens=300), None) == 0
    assert os.environ["MLX_VLM_MAX_TOKENS"] == "300"


def test_serve_api_key_config_only(monkeypatch, capsys):
    # `server.api_key` in the config is the sole server-side key source. A config key
    # satisfies the non-loopback policy ...
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("GMLX_API_KEY", raising=False)
    cfg = _one_model_cfg(host="0.0.0.0", api_key="from-config")
    assert srv._serve(cfg, _ns(), None) == 0
    assert cfg.api_key == "from-config"
    assert "uvicorn" in calls


def test_serve_env_api_key_is_not_a_server_source(monkeypatch):
    # The GMLX_API_KEY env var is a client-side convenience only - it no longer
    # satisfies the server's non-loopback bind policy (breaking change: config-only).
    _stub_serving_stack(monkeypatch)
    monkeypatch.setenv("GMLX_API_KEY", "from-env")
    cfg = _one_model_cfg(host="0.0.0.0")
    assert srv._serve(cfg, _ns(), None) == 2
    assert cfg.api_key is None


def test_serve_passes_resolved_bind_to_patches(monkeypatch):
    calls = _stub_serving_stack(monkeypatch)
    cfg = _one_model_cfg(host="0.0.0.0", api_key="k")
    rc = srv._serve(cfg, _ns(host="127.0.0.1", port=9999), None)
    assert rc == 0
    patched = calls["patches_cfg"]
    assert (patched.host, patched.port) == ("127.0.0.1", 9999)
    assert calls["uvicorn"]["host"] == "127.0.0.1"
    assert calls["uvicorn"]["port"] == 9999


def test_serve_preload_is_backgrounded_not_blocking(monkeypatch):
    # A sole/default/pinned model is preloaded OFF the startup path: the env that
    # makes mlx-vlm's lifespan block the bind is popped before uvicorn.run, and the
    # model is warmed in the background instead (so /health answers immediately).
    import os
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("MLX_VLM_PRELOAD_MODEL", raising=False)
    rc = srv._serve(_one_model_cfg(), _ns(), None)
    assert rc == 0
    assert "uvicorn" in calls
    assert calls.get("preload_warm") == "m"          # background warm fired
    assert "MLX_VLM_PRELOAD_MODEL" not in os.environ  # blocking-lifespan env popped


def test_serve_preload_extras_from_config(monkeypatch):
    # defaults.preload warms the named models after the primary; the primary
    # (default-model precedence) is excluded from the extras.
    calls = _stub_serving_stack(monkeypatch)
    cfg = ServerCfg(
        models={"m": ModelCfg(id="m", path="/m.gguf"),
                "e1": ModelCfg(id="e1", path="/e1.gguf"),
                "e2": ModelCfg(id="e2", path="/e2.gguf")},
        defaults=ServerDefaults(model="m", preload="all"),
    )
    assert srv._serve(cfg, _ns(), None) == 0
    assert calls.get("preload_warm") == "m"
    assert calls.get("preload_extras") == ["e1", "e2"]


def test_serve_unpinned_preload_is_not_retained(monkeypatch):
    # A sole or default model preloads, but only an explicit pin holds it for
    # the process lifetime; otherwise it stays TTL- and budget-evictable.
    import types
    import gmlx.serve.bridge_vlm as serving_mod
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.setattr(serving_mod, "resolved_models", lambda: {
        "m": types.SimpleNamespace(path="/m.gguf", pin=False, stream=None,
                                    tables=None)})
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0
    assert calls.get("preload_warm") == "m"
    assert calls.get("preload_retain") is False
    assert "/m.gguf" not in (calls["pool"].get("pinned") or ())


def test_serve_pinned_preload_is_retained(monkeypatch):
    import types
    import gmlx.serve.bridge_vlm as serving_mod
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.setattr(serving_mod, "resolved_models", lambda: {
        "m": types.SimpleNamespace(path="/m.gguf", pin=True, stream=None,
                                    tables=None)})
    cfg = ServerCfg(models={"m": ModelCfg(id="m", path="/m.gguf", pin=True)})
    assert srv._serve(cfg, _ns(), None) == 0
    assert calls.get("preload_warm") == "m"
    assert calls.get("preload_retain") is True
    assert "/m.gguf" in calls["pool"]["pinned"]


def test_serve_warms_every_pinned_model_in_file_order(monkeypatch):
    # The first pinned model is the retained primary; the other pinned ids
    # warm next in file order, then defaults.preload, without repeats.
    import types
    import gmlx.serve.bridge_vlm as serving_mod
    calls = _stub_serving_stack(monkeypatch)
    def ns(**kw):
        return types.SimpleNamespace(stream=None, tables=None, **kw)
    monkeypatch.setattr(serving_mod, "resolved_models", lambda: {
        "a": ns(path="/a.gguf", pin=False), "p1": ns(path="/p1.gguf", pin=True),
        "b": ns(path="/b.gguf", pin=False), "p2": ns(path="/p2.gguf", pin=True),
        "p2-alias": ns(path="/p2.gguf", pin=True)})
    cfg = ServerCfg(
        models={"a": ModelCfg(id="a", path="/a.gguf"),
                "p1": ModelCfg(id="p1", path="/p1.gguf", pin=True),
                "b": ModelCfg(id="b", path="/b.gguf"),
                "p2": ModelCfg(id="p2", path="/p2.gguf", pin=True),
                "p2-alias": ModelCfg(id="p2-alias", path="/p2.gguf", pin=True)},
        defaults=ServerDefaults(preload=["b", "p2"]))
    assert srv._serve(cfg, _ns(), None) == 0
    assert calls.get("preload_warm") == "p1"
    assert calls.get("preload_retain") is True
    assert calls.get("preload_extras") == ["p2", "b"]


def test_serve_gpu_keepwarm_is_an_on_off_switch(monkeypatch):
    # Unset leaves the feeder default alone; the config key and the flag
    # both turn it on or off, and the flag wins.
    import os
    for cfg_v, flag_v, want in ((None, None, None), (False, None, "0"),
                                (True, None, "1"), (True, False, "0"),
                                (None, True, "1")):
        _stub_serving_stack(monkeypatch)
        monkeypatch.delenv("GMLX_GPU_KEEPWARM", raising=False)
        assert srv._serve(_one_model_cfg(gpu_keepwarm=cfg_v),
                          _ns(gpu_keepwarm=flag_v), None) == 0
        assert os.environ.get("GMLX_GPU_KEEPWARM") == want


def test_serve_sighup_triggers_reload_fn(monkeypatch, capsys):
    import asyncio
    import signal as signal_mod

    calls = _stub_serving_stack(monkeypatch)
    reloads = []
    box: dict = {}

    def on_reload():
        reloads.append(1)
        box["loop"].call_soon_threadsafe(box["done"].set)
        return {"models": 1}

    rc = srv._serve(_one_model_cfg(), _ns(), on_reload)
    assert rc == 0
    num, handler = calls["signal"]
    assert num == signal_mod.SIGHUP

    async def drive():
        box["loop"] = asyncio.get_running_loop()
        box["done"] = asyncio.Event()
        handler(num, None)
        await asyncio.wait_for(box["done"].wait(), timeout=5)
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=5)

    asyncio.run(drive())
    assert reloads == [1]
    out = capsys.readouterr().out
    assert "SIGHUP config reload" in out and "kill -HUP" in out


def test_serve_sighup_pre_loop_post_loop_and_reload_serialization(monkeypatch):
    """Pre-loop SIGHUP never runs reload_fn synchronously in signal context and
    drains once lifespan starts; _stop_sighup cancels any queued sighup_again
    and ignores post-loop SIGHUP; and both SIGHUP and POST /v1/reload hold
    _RELOAD_LOCK across reload_fn."""
    import asyncio
    import signal as signal_mod
    import threading

    calls = _stub_serving_stack(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    ran: list[int] = []
    patches_reload: list = []

    import gmlx.serve.patches as sp_mod

    orig_install = sp_mod.install_server_patches

    def capture_patches(cfg, reload_fn=None):
        patches_reload.append(reload_fn)
        return orig_install(cfg, reload_fn=reload_fn)

    monkeypatch.setattr(sp_mod, "install_server_patches", capture_patches)

    def slow_reload():
        entered.set()
        assert release.wait(5)
        ran.append(1)
        return {"models": len(ran)}

    assert srv._serve(_one_model_cfg(), _ns(), slow_reload) == 0
    num, handler = calls["signal"]
    assert num == signal_mod.SIGHUP
    assert patches_reload and callable(patches_reload[0])

    # Pre-loop SIGHUP must not execute reload_fn synchronously.
    handler(num, None)
    assert ran == [] and not entered.is_set()

    async def drive():
        loop = asyncio.get_running_loop()
        # Lifespan start drains the pending pre-loop SIGHUP onto a worker thread.
        srv._SIGHUP_DRAIN()
        await asyncio.to_thread(entered.wait, 5)
        # Deterministically verify SIGHUP holds _RELOAD_LOCK on its worker thread.
        assert srv._RELOAD_LOCK.acquire(blocking=False) is False
        # Queue a follow-up SIGHUP while the first is in flight, then stop
        # lifespan before releasing: shutdown must cancel sighup_again so no
        # post-shutdown reload runs.
        handler(num, None)
        queued = asyncio.Event()
        loop.call_soon(queued.set)
        await asyncio.wait_for(queued.wait(), timeout=5)
        srv._SIGHUP_STOP()
        release.set()
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=5)
        assert len(ran) == 1
        # Post-loop SIGHUP is ignored.
        handler(num, None)
        # Deterministically verify POST /v1/reload holds the same _RELOAD_LOCK.
        entered.clear()
        release.clear()
        t_http = threading.Thread(target=patches_reload[0])
        t_http.start()
        try:
            await asyncio.to_thread(entered.wait, 5)
            assert srv._RELOAD_LOCK.acquire(blocking=False) is False
        finally:
            release.set()
            await asyncio.to_thread(t_http.join, 5)

    asyncio.run(drive())
    assert len(ran) == 2


def test_serve_sighup_defers_off_running_loop_without_deadlock(monkeypatch):
    """When an asyncio loop is running, SIGHUP must schedule reload_fn onto a
    worker thread instead of running inline in signal context, so holding a
    non-reentrant lock on the main thread cannot deadlock, and repeated SIGHUPs
    coalesce into one follow-up pass."""
    import asyncio
    import signal as signal_mod
    import threading

    calls = _stub_serving_stack(monkeypatch)
    main_tid = threading.get_ident()
    release_first = threading.Event()
    threads: list[int] = []
    loop_box: dict = {}

    def reload_fn():
        threads.append(threading.get_ident())
        if len(threads) == 1:
            loop_box["loop"].call_soon_threadsafe(loop_box["first"].set)
            assert release_first.wait(5)
        elif len(threads) == 2:
            loop_box["loop"].call_soon_threadsafe(loop_box["second"].set)
        return {"models": len(threads)}

    assert srv._serve(_one_model_cfg(), _ns(), reload_fn) == 0
    num, handler = calls["signal"]
    assert num == signal_mod.SIGHUP

    async def drive():
        loop = asyncio.get_running_loop()
        first = asyncio.Event()
        second = asyncio.Event()
        loop_box.update(loop=loop, first=first, second=second)
        lock = threading.Lock()
        with lock:
            handler(num, None)
            # Must not execute synchronously inside signal handler context.
            assert threads == []
        await asyncio.wait_for(first.wait(), timeout=5)
        # Two signals arriving while reload is in flight coalesce into one rerun.
        handler(num, None)
        handler(num, None)
        release_first.set()
        await asyncio.wait_for(second.wait(), timeout=5)
        # Drain any remaining pending task on the loop.
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=5)

    asyncio.run(drive())
    assert len(threads) == 2
    assert all(tid != main_tid for tid in threads)


def test_stop_cluster_releases_ready_event(monkeypatch):
    """stop_cluster must set _READY even when lifespan never ran."""
    from gmlx.serve.patches import cluster as sc_patch

    sc_patch._READY.clear()
    try:
        sc_patch.stop_cluster()
        assert sc_patch._READY.is_set()
    finally:
        sc_patch._READY.set()


def test_serve_records_the_config_file_it_read_at_its_start(monkeypatch, tmp_path):
    """launchd starts a headless agent again with no gmlx command around it,
    so the server itself tells the runfile which file its --config led to."""
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.setattr(srv, "_import_serving", lambda: None)
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("models: {}\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    assert srv._cmd_serve(["--config", str(link), "--foreground"]) == 0
    assert calls["stamp"][2] == {"config_given": str(link),
                                 "config_real": str((dots / "a.yaml").resolve()),
                                 "bare": False, "launchd": False}
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0
    assert calls["stamp"][2] == {"config_given": None, "config_real": None, "bare": False,
                                 "launchd": False}
    # A login agent owns a runfile that records no pid.
    assert srv._serve(_one_model_cfg(), _ns(launchd=True), None) == 0
    assert calls["stamp"][2]["launchd"] is True


def _drive_sighup(num, handler):
    """Deliver SIGHUP inside a running asyncio event loop (as uvicorn runs)
    and wait for the scheduled reload task to finish."""
    import asyncio

    async def _run():
        loop = asyncio.get_running_loop()
        handler(num, None)
        # Flush the call_soon_threadsafe callback queued by handler().
        queued = asyncio.Event()
        loop.call_soon(queued.set)
        await asyncio.wait_for(queued.wait(), timeout=5)
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            await asyncio.wait_for(asyncio.gather(*pending), timeout=5)

    asyncio.run(_run())


def test_a_bare_start_records_the_default_config_it_read(monkeypatch, tmp_path):
    """An older gmlx installed a headless agent with no --config when no
    config existed. After gmlx init, the agent reads the default config, so
    the server records that file at its start and at each reload."""
    import gmlx.serve.lifecycle as lifecycle
    calls = _stub_serving_stack(monkeypatch)
    monkeypatch.setattr(srv, "_import_serving", lambda: None)
    noted = []
    monkeypatch.setattr(lifecycle, "note_config_reload",
                        lambda host, port, **kw: noted.append(kw))
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("models: {}\n")
    conf = tmp_path / "gmlx.yaml"
    conf.symlink_to(dots / "a.yaml")
    monkeypatch.setattr(srv, "default_config_paths", lambda **kw: [conf])
    assert srv._cmd_serve(["--foreground"]) == 0
    real = str((dots / "a.yaml").resolve())
    assert calls["stamp"][2] == {"config_given": str(conf), "config_real": real,
                                 "bare": True, "launchd": False}
    num, handler = calls["signal"]
    _drive_sighup(num, handler)
    assert noted == [{"config_given": str(conf), "config_real": real, "launchd": False}]


def test_a_reload_records_the_config_file_it_read(monkeypatch, tmp_path):
    """A reload reads the file that the --config link leads to now, and the
    runfile gets that file, so launch and the menu bar read what the server
    runs."""
    import gmlx.serve.lifecycle as lifecycle
    calls = _stub_serving_stack(monkeypatch)
    noted = []
    monkeypatch.setattr(lifecycle, "note_config_reload",
                        lambda host, port, **kw: noted.append((host, port, kw)))
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("models: {}\n")
    (dots / "b.yaml").write_text("models: {}\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    assert srv._serve(_one_model_cfg(), _ns(config=str(link)), lambda: {"models": 1}) == 0
    link.unlink()
    link.symlink_to(dots / "b.yaml")
    num, handler = calls["signal"]
    _drive_sighup(num, handler)
    assert noted == [("127.0.0.1", 8080, {"config_given": str(link),
                                          "config_real": str((dots / "b.yaml").resolve()),
                                          "launchd": False})]
    # A login agent owns a runfile that records no pid.
    assert srv._serve(_one_model_cfg(), _ns(config=str(link), launchd=True),
                      lambda: {"models": 1}) == 0
    num, handler = calls["signal"]
    _drive_sighup(num, handler)
    assert noted[-1][2]["launchd"] is True


def test_a_second_server_on_a_busy_bind_leaves_the_record_of_the_first(
        monkeypatch, tmp_path):
    """A second foreground start on the bind of a running server writes its
    boot record before uvicorn fails to bind. The running server keeps the
    key of the file it read at its start, so its runfile stays as it is."""
    import os

    import uvicorn

    import gmlx.serve.lifecycle as lifecycle
    stamp_run = lifecycle.stamp_run
    _stub_serving_stack(monkeypatch)
    monkeypatch.setattr(lifecycle, "stamp_run", stamp_run)
    monkeypatch.setattr(srv, "_import_serving", lambda: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def busy(*a, **kw):
        # uvicorn logs a bind error and exits with status 1.
        raise SystemExit(1)
    monkeypatch.setattr(uvicorn, "run", busy)
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\nmodels: {}\n")
    (dots / "b.yaml").write_text("server:\n  api_key: key-B\nmodels: {}\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "b.yaml")
    a_real = os.path.realpath(dots / "a.yaml")
    run = {"pid": os.getppid(), "host": "127.0.0.1", "port": 8080,
           "managed_by": "detach", "config_given": str(link),
           "config_abspath": a_real, "config_reloaded": a_real, "api_key_set": True,
           "argv": ["/py", "-m", "gmlx", "serve", "--config", str(link), "--host",
                    "127.0.0.1", "--port", "8080", "--foreground"]}
    for record in (run, {**run, "pid": None, "managed_by": "launchd"}):
        lifecycle.write_run("127.0.0.1", 8080, record)
        with pytest.raises(SystemExit):
            srv._cmd_serve(["--config", str(link), "--foreground", "--host",
                            "127.0.0.1", "--port", "8080"])
        after = lifecycle.read_run("127.0.0.1", 8080)
        assert (after["config_abspath"], after["config_reloaded"]) == (a_real, a_real)
    # The server that the runfile records writes the file it read.
    lifecycle.write_run("127.0.0.1", 8080, {**run, "pid": os.getpid()})
    with pytest.raises(SystemExit):
        srv._cmd_serve(["--config", str(link), "--foreground", "--host",
                        "127.0.0.1", "--port", "8080"])
    after = lifecycle.read_run("127.0.0.1", 8080)
    assert after["config_abspath"] == os.path.realpath(link)
    assert "config_reloaded" not in after


def test_serve_ignores_sighup_without_reload_fn(monkeypatch, capsys):
    # A server with no config file has nothing to reload, and SIGHUP must not
    # stop it.
    import signal as signal_mod

    calls = _stub_serving_stack(monkeypatch)
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0
    num, handler = calls["signal"]
    assert num == signal_mod.SIGHUP
    handler(num, None)
    assert "SIGHUP ignored" in capsys.readouterr().out


# token-queue timeout: config value drives mlx-vlm's per-request env knob
def test_serve_sets_token_queue_timeout_env(monkeypatch, capsys):
    _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("MLX_VLM_TOKEN_QUEUE_TIMEOUT", raising=False)  # undone on teardown
    cfg = _one_model_cfg(token_queue_timeout_s=1800.0)
    assert srv._serve(cfg, _ns(), None) == 0
    import os
    assert os.environ["MLX_VLM_TOKEN_QUEUE_TIMEOUT"] == "1800.0"
    assert "token-queue timeout: 1800s" in capsys.readouterr().out


def test_serve_token_queue_timeout_zero_disables(monkeypatch, capsys):
    _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("MLX_VLM_TOKEN_QUEUE_TIMEOUT", raising=False)
    assert srv._serve(_one_model_cfg(token_queue_timeout_s=0.0), _ns(), None) == 0
    import os
    assert os.environ["MLX_VLM_TOKEN_QUEUE_TIMEOUT"] == "0.0"      # <=0 => wait forever
    assert "waits forever" in capsys.readouterr().out


# prefill step size: flag > config > exported env; sets the per-request env knob
def test_serve_sets_prefill_step_env_from_config(monkeypatch, capsys):
    _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    assert srv._serve(_one_model_cfg(prefill_step_size=512), _ns(), None) == 0
    import os
    assert os.environ["PREFILL_STEP_SIZE"] == "512"
    assert "prefill step size: 512 tokens" in capsys.readouterr().out


def test_serve_prefill_step_flag_wins_over_config(monkeypatch, capsys):
    _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    cfg = _one_model_cfg(prefill_step_size=1024)
    assert srv._serve(cfg, _ns(prefill_step_size=512), None) == 0
    import os
    assert os.environ["PREFILL_STEP_SIZE"] == "512"


def test_serve_prefill_step_absent_leaves_env(monkeypatch):
    _stub_serving_stack(monkeypatch)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "256")   # exported env wins when unset
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0
    import os
    assert os.environ["PREFILL_STEP_SIZE"] == "256"


def test_serve_prefill_step_nonpositive_ignored(monkeypatch, capsys):
    _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    assert srv._serve(_one_model_cfg(prefill_step_size=0), _ns(), None) == 0
    import os
    assert "PREFILL_STEP_SIZE" not in os.environ
    assert "ignoring non-positive prefill step size" in capsys.readouterr().out


def test_serve_no_token_queue_timeout_defaults_1800(monkeypatch, capsys):
    # mlx-vlm's own 600s default is shorter than a deep-context dense prefill;
    # with no config value and no exported env we raise it to 1800s.
    _stub_serving_stack(monkeypatch)
    monkeypatch.delenv("MLX_VLM_TOKEN_QUEUE_TIMEOUT", raising=False)
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0          # field defaults None
    import os
    assert os.environ["MLX_VLM_TOKEN_QUEUE_TIMEOUT"] == "1800"
    assert "token-queue timeout: 1800s (default)" in capsys.readouterr().out


def test_serve_no_token_queue_timeout_respects_exported_env(monkeypatch):
    _stub_serving_stack(monkeypatch)
    monkeypatch.setenv("MLX_VLM_TOKEN_QUEUE_TIMEOUT", "45")
    assert srv._serve(_one_model_cfg(), _ns(), None) == 0
    import os
    assert os.environ["MLX_VLM_TOKEN_QUEUE_TIMEOUT"] == "45"       # user env wins


# _resolve_service: missing file degrades, malformed value fails fast
def test_resolve_service_missing_file_degrades(capsys):
    from gmlx.config import MissingModelFile

    def missing(_v, _dirs):
        raise MissingModelFile("model path 'x.gguf' not found under "
                               "model_dirs: ['/m']")

    assert srv._resolve_service("server.embeddings", missing,
                                "x.gguf", ["/m"]) is None
    err = capsys.readouterr().err
    assert "server.embeddings disabled" in err and "x.gguf" in err
    # Its routes then say the model is missing, not that the key is unset.
    from gmlx.serve.patches import routes as sp_routes
    assert "embeddings" in sp_routes._MISSING_SERVICES


def _no_extra(monkeypatch, key):
    """Make the speech extra of ``key`` missing, as on an install without it:
    importing its package raises ModuleNotFoundError."""
    monkeypatch.setitem(sys.modules, "mlx_whisper" if key == "stt" else "mlx_audio", None)


def _import_fails(monkeypatch, key, cause):
    """Make the import of the speech extra of ``key`` fail with ``cause``,
    the way its import helper wraps it."""
    from gmlx.serve import stt, tts
    mod, fn = (stt, "import_mlx_whisper") if key == "stt" else (tts, "import_mlx_audio")

    def fails():
        raise ImportError(f"{key} needs its extra") from cause
    monkeypatch.setattr(mod, fn, fails)


@pytest.mark.parametrize("key, path", [("stt", "/v1/audio/transcriptions"),
                                       ("tts", "/v1/audio/speech")])
def test_a_configured_speech_service_without_its_extra_starts_off(monkeypatch, capsys,
                                                                  key, path):
    from gmlx.commands.extras import install_hint
    from gmlx.serve.patches import routes as sp_routes
    _no_extra(monkeypatch, key)
    cfg = _one_model_cfg(**{key: "default"})
    srv._resolve_service_models(cfg, _ns(tts=None))
    assert getattr(cfg, key) is None
    err = capsys.readouterr().err
    assert (f"server.{key} is off: its optional {key} extra is not installed. "
            f"To add it: {install_hint(key)}\n") in err
    message = sp_routes.unconfigured_answers(cfg)[path]
    assert f"optional {key} extra is not installed" in message
    assert install_hint(key) in message and "gmlx restart" in message
    assert ".." not in message


def test_a_missing_dependency_of_the_tts_extra_turns_it_off(monkeypatch):
    """mlx-audio is there but a package it imports, from the same extra, is
    not."""
    _import_fails(monkeypatch, "tts", ModuleNotFoundError("no spacy", name="spacy"))
    cfg = _one_model_cfg(tts="default")
    srv._resolve_service_models(cfg, _ns(tts=None))
    assert cfg.tts is None


@pytest.mark.parametrize("key, cause", [
    ("stt", ModuleNotFoundError("no numpy", name="numpy")),
    ("tts", ImportError("cannot import name 'x' from 'mlx_audio'", name="mlx_audio")),
])
def test_a_speech_import_error_other_than_its_missing_extra_stops_the_start(
        monkeypatch, key, cause):
    _import_fails(monkeypatch, key, cause)
    with pytest.raises(ImportError, match=f"{key} needs its extra") as got:
        srv._resolve_service_models(_one_model_cfg(**{key: "default"}), _ns(tts=None))
    assert got.value.__cause__ is cause


@pytest.mark.parametrize("key", ["stt", "tts"])
def test_a_speech_flag_without_its_extra_stops_the_start(monkeypatch, key):
    _no_extra(monkeypatch, key)
    with pytest.raises(ImportError, match=f"optional {key} extra"):
        srv._resolve_service_models(_one_model_cfg(),
                                    _ns(**(dict(stt=None, tts=None) | {key: "default"})))


def test_resolve_service_malformed_value_fails_fast_naming_key():
    from gmlx.config import ConfigError

    def bad(_v, _dirs):
        raise ConfigError("must be a Qwen3-Reranker GGUF")

    with pytest.raises(ConfigError, match=r"server\.rerank: must be"):
        srv._resolve_service("server.rerank", bad, 5, [])
    ok = srv._resolve_service("k", lambda v, d: "/abs/x.gguf", "x", [])
    assert ok == "/abs/x.gguf"


def test_resolve_service_uses_model_dirs(tmp_path):
    """Regression shape (f2244c7): the shipped bug was a resolver that dropped
    model_dirs, so a model_dirs-relative service entry never resolved. Drive
    _resolve_service with the REAL resolvers and a relative path."""
    import os

    from gmlx.serve.embeddings import resolve_embeddings_model
    from gmlx.serve.rerank import resolve_rerank_model

    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "e.gguf").write_bytes(b"GGUF")
    expected = str((sub / "e.gguf").resolve())

    got = srv._resolve_service("server.embeddings", resolve_embeddings_model,
                               "sub/e.gguf", [str(tmp_path)])
    assert got == expected and os.path.isabs(got)

    got_r = srv._resolve_service("server.rerank", resolve_rerank_model,
                                 "sub/e.gguf", [str(tmp_path)])
    assert got_r == expected


@pytest.mark.parametrize("bad", ["config", "modules", "unreadable"])
def test_serve_starts_when_the_embeddings_folder_cannot_be_read(
        monkeypatch, tmp_path, capsys, bad):
    # A malformed or unreadable config.json or modules.json in the
    # embeddings folder must not stop the server: serve starts, the log says
    # why, and a request gets the 501.
    import json
    import os

    import gmlx.serve.embeddings as emb

    monkeypatch.setattr(emb, "_UNLOADABLE", {})
    monkeypatch.setattr(emb._EmbeddingsModelHolder, "model", None)
    folder = tmp_path / "bge-m3"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "xlm-roberta"}))
    if bad == "config":
        (folder / "config.json").write_text("{")
    elif bad == "modules":
        (folder / "modules.json").write_text("[{")
    else:
        (folder / "config.json").chmod(0)
        if os.access(folder / "config.json", os.R_OK):
            pytest.skip("the file stays readable to this user")
    import uvicorn

    calls = _stub_serving_stack(monkeypatch)
    stub_run = uvicorn.run
    statuses = []

    def serve_and_request(*a, **kw):
        stub_run(*a, **kw)
        with pytest.raises(emb.EmbeddingsModelError) as ei:
            emb.run_embeddings("hi", configured_model=cfg.embeddings)
        statuses.append(ei.value.status_code)

    monkeypatch.setattr(uvicorn, "run", serve_and_request)
    cfg = _one_model_cfg(embeddings=str(folder))
    assert srv._serve(cfg, _ns(), None) == 0
    assert "uvicorn" in calls
    assert cfg.embeddings == str(folder)
    assert "[server] embeddings: the configured `server.embeddings` model " \
           "cannot load: " in capsys.readouterr().err
    assert statuses == [501]


# register_downloads: `gmlx pull` auto-register (a mini sync-models scoped
# to the downloaded paths)
def _reg_config(tmp_path, body="models:\n  old:\n    path: old.gguf\n"):
    lib = tmp_path / "lib"
    lib.mkdir(exist_ok=True)
    (lib / "old.gguf").write_bytes(b"x")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"server:\n  model_dirs:\n    - {lib}\n" + body)
    return cfg_path, lib


def test_sync_writes_the_image_models_the_scan_pairs(monkeypatch, tmp_path,
                                                     capsys):
    cfg_path, lib = _sync_config(
        tmp_path, "models:\n  enc:\n    path: enc.gguf\n")
    (lib / "enc.gguf").write_bytes(b"x")
    from gmlx.config import ImageModelCfg, load_config
    seen = {}

    def scan(specs, dirs, *, images, encoder_ids, **kw):
        seen["encoder_ids"] = dict(encoder_ids)
        images.append(ImageModelCfg(
            id="z-image-turbo-q4", path=str(lib / "d" / "z.gguf"),
            encoder="enc", vae=str(lib / "v" / "vae.gguf")))
        return []

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    assert srv._cmd_sync(["--config", str(cfg_path)]) == 0
    # A configured chat model is offered as a shared encoder by its id.
    assert list(seen["encoder_ids"].values()) == ["enc"]
    m = load_config(cfg_path).image_models["z-image-turbo-q4"]
    assert (m.path, m.encoder, m.vae) == ("d/z.gguf", "enc", "v/vae.gguf")
    assert "add:     z-image-turbo-q4  (image, d/z.gguf)" in \
        capsys.readouterr().out


def test_register_downloads_adds_a_downloaded_image_dit(monkeypatch, tmp_path,
                                                        capsys):
    cfg_path, lib = _reg_config(tmp_path)
    dit = lib / "z.gguf"
    dit.write_bytes(b"x")
    from gmlx.config import ImageModelCfg, load_config

    def scan(specs, dirs, *, images, **kw):
        images.append(ImageModelCfg(id="z", path=str(dit), encoder="old",
                                    vae=str(lib / "v.gguf")))
        images.append(ImageModelCfg(id="other", path=str(lib / "o.gguf"),
                                    encoder="old", vae=str(lib / "v.gguf")))
        return []

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    srv.register_downloads([str(dit)], str(cfg_path))
    # Only the downloaded DiT registers; a neighbour stays unregistered.
    assert set(load_config(cfg_path).image_models) == {"z"}
    assert "registered z in" in capsys.readouterr().out


def test_register_downloads_passes_over_the_configured_video_dit_quietly(
        monkeypatch, tmp_path, capsys):
    """A pull into the folder of a configured video model scans its DiT
    as a configured file: no skip line for its arch."""
    import numpy as np
    from gguf import GGUFWriter

    from gmlx.load import discovery

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(discovery, "_HEADER_MEMO", {})
    monkeypatch.setattr(discovery, "_HEADER_DISK", None)
    cfg_path, lib = _reg_config(tmp_path, (
        "video_models:\n  h3:\n    path: h3.gguf\n    encoder: e.gguf\n"
        "    vae: v.safetensors\n    audio_vae: a.safetensors\n"))
    w = GGUFWriter(str(lib / "h3.gguf"), "minimax_h3")
    w.add_tensor("x.weight", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    new = lib / "new.gguf"
    new.write_bytes(b"x")
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    srv.register_downloads([str(new)], str(cfg_path))
    assert "h3.gguf" not in capsys.readouterr().err


def test_register_downloads_adds_entry_and_reloads(monkeypatch, tmp_path, capsys):
    cfg_path, lib = _reg_config(tmp_path)
    sub = lib / "org__repo-GGUF"
    sub.mkdir()
    new = sub / "new.gguf"
    new.write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda specs, dirs, **kw: [MC(id="new-q4", path=str(new))])
    reloaded = []
    monkeypatch.setattr(srv, "_reload_running",
                        lambda path, skip: reloaded.append(path))
    srv.register_downloads([str(new)], str(cfg_path))
    from gmlx.config import load_config
    cfg = load_config(cfg_path)
    assert set(cfg.models) == {"old", "new-q4"}
    assert cfg.models["new-q4"].path == "org__repo-GGUF/new.gguf"  # relative
    assert reloaded == [cfg_path]
    assert "registered new-q4" in capsys.readouterr().out


def test_register_downloads_keeps_speculation_off_when_the_plan_says_so(monkeypatch, tmp_path):
    cfg_path, lib = _reg_config(tmp_path)
    new = lib / "head.gguf"
    new.write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    from gmlx.config import load_config
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [
        MC(id="head-q4", path=str(new), speculative=True, speculative_auto=True)])
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    srv.register_downloads([str(new)], str(cfg_path),
                           pairs={str(new): {"alias": "head", "speculative": False}})
    m = load_config(cfg_path).models["head-q4"]
    assert not m.speculative and not m.speculative_auto


def test_register_downloads_leaves_a_pulled_speech_companion_out_of_the_scan(
        monkeypatch, tmp_path):
    cfg_path, lib = _reg_config(tmp_path)
    model = lib / "ibm__chat-GGUF" / "chat.gguf"
    speech = lib / "me__speech-GGUF" / "speech.gguf"
    for f in (model, speech):
        f.parent.mkdir()
        f.write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    seen = {}

    def scan(specs, dirs, *, known_paths, **kw):
        seen["known"] = set(known_paths)
        return [MC(id="chat-q4", path=str(model))]

    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    srv.register_downloads([str(model), str(speech)], str(cfg_path),
                           pairs={str(model): {"asr": str(speech), "alias": "chat"}})
    from gmlx.config import load_config
    cfg = load_config(cfg_path)
    assert str(speech) in seen["known"]
    assert cfg.models["chat-q4"].asr is None


def test_register_downloads_never_edits_the_file_that_a_swapped_link_leads_to(
        monkeypatch, tmp_path, capsys):
    """The config is a link in a read-write share. The client points it at
    another file of yours while the scan runs. The edit checks the link
    again, writes nothing, and the warning does not send the user to
    sync-models, which meets the same refusal."""
    cfg_path, lib = _reg_config(tmp_path)
    share = tmp_path / "proj"
    share.mkdir()
    _record_share(share)
    inside = share / "real.yaml"
    inside.write_text(cfg_path.read_text())
    planted = share / "gmlx.yaml"
    planted.symlink_to(inside)
    claude = tmp_path / "claude.json"
    claude.write_text('{"projects": {}}\n')
    new = lib / "new.gguf"
    new.write_bytes(b"x")
    from gmlx.config import ModelCfg as MC

    def scan(specs, dirs, **kw):
        planted.unlink()
        planted.symlink_to(claude)
        return [MC(id="new", path=str(new))]
    monkeypatch.setattr(srv.discovery, "scan_dirs", scan)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    srv.register_downloads([str(new)], str(planted))
    assert claude.read_text() == '{"projects": {}}\n' and planted.is_symlink()
    err = capsys.readouterr().err
    assert "A container client can change where it leads" in err
    assert "sync-models" not in err


_QWEN_REPO = "unsloth__Qwen3.8-27B-GGUF"
_QWEN_HEADERS = {
    "Qwen3.8-27B-UD-Q6_K_XL.gguf": {
        "general.architecture": "qwen35", "general.basename": "Qwen3.8-27B",
        "qwen35.nextn_predict_layers": 1, "qwen35.embedding_length": 5120},
    "Qwen3.8-27B-DFlash2-Q8_0.gguf": {
        "general.architecture": "dflash", "general.basename": "Qwen3.8-27B",
        "general.base_model.0.name": "Qwen3.8 27B",
        "dflash.selector_top_k": 16, "dflash.embedding_length": 5120},
    "Qwen3.8-27B-DFlash-Q8_0.gguf": {
        "general.architecture": "dflash", "dflash.embedding_length": 5120},
}


def _qwen_drafters(monkeypatch, lib):
    """Qwen3.8-27B with a DFlash 2 drafter and a v1 one beside it, read by
    a classifier that goes by file name."""
    repo = lib / _QWEN_REPO
    repo.mkdir()
    for name in _QWEN_HEADERS:
        (repo / name).write_bytes(b"GGUF")

    def classify(path):
        name = os.path.basename(path)
        return srv.discovery._classify_meta(dict(_QWEN_HEADERS[name]),
                                            basename=name, path=path)

    monkeypatch.setattr(srv.discovery, "classify_gguf", classify)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    return repo / "Qwen3.8-27B-DFlash2-Q8_0.gguf"


def test_register_downloads_adds_a_pulled_drafter_after_the_path(
        monkeypatch, tmp_path, capsys):
    cfg_path, lib = _reg_config(
        tmp_path,
        f"models:\n  qwen:\n    path: {_QWEN_REPO}/Qwen3.8-27B-UD-Q6_K_XL.gguf\n"
        "\n  # sampling (gguf): t=0.6\n  old:\n    path: old.gguf\n")
    drafter = _qwen_drafters(monkeypatch, lib)
    srv.register_downloads([str(drafter)], str(cfg_path))
    # A pulled drafter is auto too: the model loads without it when it
    # does not fit beside the experts.
    assert (f"    path: {_QWEN_REPO}/Qwen3.8-27B-UD-Q6_K_XL.gguf\n"
            f"    draft_gguf: {_QWEN_REPO}/Qwen3.8-27B-DFlash2-Q8_0.gguf\n"
            "    speculative: auto\n"
            "\n  # sampling (gguf): t=0.6\n  old:\n") in cfg_path.read_text()
    out = capsys.readouterr().out
    assert "registered Qwen3.8-27B-DFlash2-Q8_0.gguf for faster replies on qwen" in out
    assert "--add-companions" not in out


@pytest.mark.parametrize("drafter, out", [
    ("Qwen3.8-27B-DFlash2-Q8_0.gguf", ""),        # a re-pull
    ("Qwen3.8-27B-DFlash-Q8_0.gguf",
     "Qwen3.8-27B-DFlash2-Q8_0.gguf is not set for faster replies on qwen"),
])
def test_register_downloads_keeps_the_drafter_an_entry_names(
        monkeypatch, tmp_path, capsys, drafter, out):
    cfg_path, lib = _reg_config(
        tmp_path,
        f"models:\n  qwen:\n    path: {_QWEN_REPO}/Qwen3.8-27B-UD-Q6_K_XL.gguf\n"
        f"    draft_gguf: {_QWEN_REPO}/{drafter}\n")
    pulled = _qwen_drafters(monkeypatch, lib)
    before = cfg_path.read_text()
    srv.register_downloads([str(pulled)], str(cfg_path))
    assert cfg_path.read_text() == before
    got = capsys.readouterr().out
    assert (out in got) if out else got == ""


def test_a_drafter_pairing_prints_once_and_only_for_a_scanned_model(
        monkeypatch, tmp_path, capsys):
    """The scan names a drafter it pairs with a model it adds once, though
    the DFlash 2 pass pairs it again. A configured model gets no such line:
    the sync writes its drafter only with --add-companions, and says so."""
    cfg_path, lib = _sync_config(tmp_path, "models: {}\n")
    drafter = _qwen_drafters(monkeypatch, lib)
    assert srv._cmd_sync(["--config", str(cfg_path), "--dry-run"]) == 0
    err = capsys.readouterr().err
    assert err.count("faster replies paired") == 1
    assert (f"faster replies paired (speculative on for qwen3.8-27b-ud-q6): "
            f"{drafter}") in err
    cfg_path.write_text(
        f"server:\n  model_dirs:\n    - {lib}\n"
        f"models:\n  qwen:\n    path: {_QWEN_REPO}/Qwen3.8-27B-UD-Q6_K_XL.gguf\n")
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    got = capsys.readouterr()
    assert "faster replies paired" not in got.err
    assert got.out.count("hint:") == 1
    assert (f"  hint:    qwen  (drafter {_QWEN_REPO}/Qwen3.8-27B-DFlash2-Q8_0.gguf "
            "pairs with it; --add-companions adds it)") in got.out


def test_a_drafter_an_entry_names_gets_no_line_to_configure_it(
        monkeypatch, tmp_path, capsys):
    """An entry names the v1 drafter, and the DFlash 2 one beside it
    outranks it in the scan. The sync leaves the entry as it is, with no
    line that tells the user to configure the drafter it names."""
    v1 = f"{_QWEN_REPO}/Qwen3.8-27B-DFlash-Q8_0.gguf"
    cfg_path, lib = _sync_config(
        tmp_path,
        f"models:\n  qwen:\n    path: {_QWEN_REPO}/Qwen3.8-27B-UD-Q6_K_XL.gguf\n"
        f"    draft_gguf: {v1}\n")
    _qwen_drafters(monkeypatch, lib)
    before = cfg_path.read_text()
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    assert cfg_path.read_text() == before
    assert "configure via draft_gguf" not in capsys.readouterr().err


@pytest.mark.parametrize("held", [False, True])
def test_register_downloads_names_an_mmproj_it_leaves_out(monkeypatch, tmp_path,
                                                          capsys, held):
    """A pulled mmproj for a model already in the config stays out of its
    entry, and the pull says how to add it, unless the entry has the key
    commented out."""
    bonsai = ("    #mmproj: prism-ml__Ternary-Bonsai-2-27B-gguf/"
              "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf\n") if held else ""
    cfg_path, lib = _reg_config(tmp_path, _vlm_entries(bonsai_extra=bonsai))
    _vlm_library(monkeypatch, lib)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    before = cfg_path.read_text()
    srv.register_downloads(
        [str(lib / "prism-ml__Ternary-Bonsai-2-27B-gguf"
             / "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf")], str(cfg_path))
    assert cfg_path.read_text() == before
    out = capsys.readouterr().out
    assert out == ("" if held else
                   "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf can give "
                   "ternary-bonsai-2-27b-pq2 image input: gmlx sync-models "
                   "--add-companions adds it\n")


def test_register_downloads_skips_outside_model_dirs(monkeypatch, tmp_path):
    cfg_path, _lib = _reg_config(tmp_path)
    elsewhere = tmp_path / "elsewhere" / "x.gguf"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"x")
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda *args, **kw: (_ for _ in ()).throw(
                            AssertionError("must not scan")))
    before = cfg_path.read_text()
    srv.register_downloads([str(elsewhere)], str(cfg_path))
    assert cfg_path.read_text() == before          # untouched, no scan


def test_register_downloads_quiet_on_repull_and_no_config(monkeypatch, tmp_path,
                                                          capsys):
    # already-configured file (a re-pull) -> no write, no output
    cfg_path, lib = _reg_config(tmp_path)
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **kw: [])
    before = cfg_path.read_text()
    srv.register_downloads([str(lib / "old.gguf")], str(cfg_path))
    assert cfg_path.read_text() == before
    # no config at all -> silent no-op
    srv.register_downloads([str(lib / "old.gguf")], str(tmp_path / "nope.yaml"))
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""


def test_register_downloads_never_fails_pull(monkeypatch, tmp_path, capsys):
    cfg_path, lib = _reg_config(tmp_path)
    monkeypatch.setattr(srv.discovery, "scan_dirs",
                        lambda *a, **kw: (_ for _ in ()).throw(
                            RuntimeError("scanner exploded")))
    srv.register_downloads([str(lib / "old.gguf")], str(cfg_path))  # no raise
    err = capsys.readouterr().err
    assert "could not register" in err and "sync-models" in err


_BONSAI_REPO = "prism-ml__Ternary-Bonsai-2-27B-gguf"
_INCO_REPO = "incoai__Qwen3.8-27B-DFlash2-GGUF"
_BONSAI_MODEL = f"{_BONSAI_REPO}/Ternary-Bonsai-2-27B-PQ2_0.gguf"
_BONSAI_MMPROJ = f"{_BONSAI_REPO}/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"
_BONSAI_DRAFTER = f"{_INCO_REPO}/Qwen3.8-27B-DFlash2-Q8_0.gguf"
_BONSAI_HEADERS = {
    "Ternary-Bonsai-2-27B-PQ2_0.gguf": {
        "general.architecture": "qwen35", "general.basename": "Ternary-Bonsai-2-27B"},
    "Ternary-Bonsai-2-27B-PTQ1_0.gguf": {
        "general.architecture": "qwen35", "general.basename": "Ternary-Bonsai-2-27B"},
    "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf": {"general.architecture": "clip"},
    "mmproj-F16.gguf": {"general.architecture": "clip"},
    "mmproj-BF16.gguf": {"general.architecture": "clip"},
    "Qwen3.8-27B-DFlash2-Q8_0.gguf": {
        "general.architecture": "dflash", "general.basename": "Qwen3.8-27B",
        "general.base_model.0.name": "Qwen3.8 27B", "dflash.selector_top_k": 16},
    "Flashy-MoE-UD-IQ4_XS.gguf": {
        "general.architecture": "qwen35moe", "general.basename": "Flashy-MoE",
        "qwen35moe.expert_count": 64},
}


def _bonsai_library(monkeypatch, lib, *extra):
    """A catalog pull's files as pull lays them out: Ternary-Bonsai-2-27B
    with its named tower, and the Qwen3.8-27B DFlash 2 drafter in the
    other publisher's folder, which declares a base the scan never pairs
    it with (the `cross_base` row). ``extra`` names more files under the
    Bonsai folder. Returns ``(model, mmproj, drafter)`` paths."""
    for name in (_BONSAI_MODEL, _BONSAI_MMPROJ, _BONSAI_DRAFTER,
                 *(f"{_BONSAI_REPO}/{e}" for e in extra)):
        (lib / name).parent.mkdir(exist_ok=True)
        (lib / name).write_bytes(b"GGUF")

    def classify(path):
        name = os.path.basename(path)
        return srv.discovery._classify_meta(dict(_BONSAI_HEADERS[name]),
                                            basename=name, path=path)

    monkeypatch.setattr(srv.discovery, "classify_gguf", classify)
    monkeypatch.setattr(srv, "_reload_running", lambda path, skip: None)
    return lib / _BONSAI_MODEL, lib / _BONSAI_MMPROJ, lib / _BONSAI_DRAFTER


def _bonsai_pairs(model, mmproj, drafter, alias="ternary-bonsai-2-27b"):
    return {str(model): {"mmproj": str(mmproj), "draft_gguf": str(drafter),
                         "alias": alias}}


def test_register_downloads_writes_the_pairs_onto_a_new_entry(
        monkeypatch, tmp_path, capsys):
    """A catalog pull states its companions: the drafter from the other
    folder, which no scan rule pairs, lands on the new entry with the
    tower, and the catalog name becomes a marked alias in a new block
    after `models:`. Every line says faster replies and image input."""
    monkeypatch.setattr(srv.discovery, "paired_mark_matters", lambda: True)
    from gmlx.config import load_config
    from helpers import banned_words
    cfg_path, lib = _reg_config(tmp_path)
    model, mmproj, drafter = _bonsai_library(monkeypatch, lib)
    got = srv.register_downloads([str(model), str(mmproj), str(drafter)],
                                 str(cfg_path),
                                 pairs=_bonsai_pairs(model, mmproj, drafter))
    assert got == srv.Registered({str(model): "ternary-bonsai-2-27b-pq2"},
                                 "ternary-bonsai-2-27b", None)
    text = cfg_path.read_text()
    # The pull paired the tower: a split under cluster: always drops it.
    assert (f"    path: {_BONSAI_MODEL}\n    mmproj: {_BONSAI_MMPROJ}\n"
            f"    mmproj_paired: true\n    draft_gguf: {_BONSAI_DRAFTER}\n") in text
    assert ("\n\naliases:\n  ternary-bonsai-2-27b: ternary-bonsai-2-27b-pq2"
            f"  # {srv.discovery.PULL_ALIAS_NOTE}\n") in text
    assert "speculative:" not in text          # draft_gguf turns it on
    cfg = load_config(cfg_path)
    assert cfg.aliases == {"ternary-bonsai-2-27b": "ternary-bonsai-2-27b-pq2"}
    assert cfg.models["ternary-bonsai-2-27b-pq2"].mmproj_paired
    out = capsys.readouterr()
    assert ("registered ternary-bonsai-2-27b-pq2 in "
            f"{cfg_path}  (images, faster replies)\n") in out.out
    assert "configure via draft_gguf" not in out.err      # named_drafters
    assert banned_words(out.out + out.err) == []


def test_register_downloads_names_what_the_projector_gives(
        monkeypatch, tmp_path, capsys):
    """The note names what the projector's header says it gives, as an
    LFM3 projector gives images, audio and speech."""
    from lfm3_header import write_projector_header
    cfg_path, lib = _reg_config(tmp_path)
    model, mmproj, drafter = _bonsai_library(monkeypatch, lib)
    write_projector_header(mmproj, vision=True, audio=True, speech=True)
    srv.register_downloads([str(model), str(mmproj), str(drafter)],
                           str(cfg_path),
                           pairs=_bonsai_pairs(model, mmproj, drafter))
    assert ("registered ternary-bonsai-2-27b-pq2 in "
            f"{cfg_path}  (images, audio, speech, faster replies)\n"
            ) in capsys.readouterr().out
    assert srv._and(srv._projector_gives(mmproj)) == (
        "image input, audio input and speech output")


def test_register_downloads_takes_the_catalogs_tower_over_the_scans(
        monkeypatch, tmp_path):
    """Two generic towers beside the model: the scan takes the first by
    name, the catalog names the other, and the entry gets the catalog's."""
    from gmlx.config import load_config
    cfg_path, lib = _reg_config(tmp_path)
    model, _mm, drafter = _bonsai_library(monkeypatch, lib, "mmproj-F16.gguf",
                                          "mmproj-BF16.gguf")
    f16 = lib / _BONSAI_REPO / "mmproj-F16.gguf"
    srv.register_downloads([str(model), str(f16)], str(cfg_path),
                           pairs={str(model): {"mmproj": str(f16)}})
    cfg = load_config(cfg_path)
    assert cfg.models["ternary-bonsai-2-27b-pq2"].mmproj == f"{_BONSAI_REPO}/mmproj-F16.gguf"


def test_register_downloads_writes_the_pairs_onto_an_open_entry(
        monkeypatch, tmp_path, capsys):
    """A re-pull of a configured model adds the companions its entry
    has no key for, leaves the user's other keys alone, and reports the
    configured id with the alias."""
    monkeypatch.setattr(srv.discovery, "paired_mark_matters", lambda: True)
    from gmlx.config import load_config
    cfg_path, lib = _reg_config(
        tmp_path,
        f"models:\n  bonsai:\n    path: {_BONSAI_MODEL}\n"
        "    overrides:\n      load:\n        kv_bits: 4\n")
    model, mmproj, drafter = _bonsai_library(monkeypatch, lib)
    got = srv.register_downloads([str(model), str(mmproj), str(drafter)],
                                 str(cfg_path),
                                 pairs=_bonsai_pairs(model, mmproj, drafter))
    assert got == srv.Registered({str(model): "bonsai"}, "ternary-bonsai-2-27b", None)
    text = cfg_path.read_text()
    # A paired drafter turns speculation on as `auto`, the value main writes.
    assert (f"  bonsai:\n    path: {_BONSAI_MODEL}\n    mmproj: {_BONSAI_MMPROJ}\n"
            f"    mmproj_paired: true\n"
            f"    draft_gguf: {_BONSAI_DRAFTER}\n    speculative: auto\n"
            "    overrides:\n      load:\n        kv_bits: 4\n") in text
    cfg = load_config(cfg_path)
    assert cfg.models["bonsai"].overrides == {"load": {"kv_bits": 4}}
    assert cfg.models["bonsai"].mmproj_paired
    assert cfg.aliases == {"ternary-bonsai-2-27b": "bonsai"}
    out = capsys.readouterr().out
    assert ("registered Qwen3.8-27B-DFlash2-Q8_0.gguf for faster replies on "
            f"bonsai in {cfg_path}\n") in out
    assert ("registered Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf for image input "
            f"on bonsai in {cfg_path}\n") in out
    # The same pull again changes nothing and says nothing.
    before = cfg_path.read_text()
    got = srv.register_downloads([str(model), str(mmproj), str(drafter)],
                                 str(cfg_path),
                                 pairs=_bonsai_pairs(model, mmproj, drafter))
    assert got == srv.Registered({str(model): "bonsai"}, "ternary-bonsai-2-27b", None)
    assert cfg_path.read_text() == before and capsys.readouterr().out == ""


@pytest.mark.parametrize("extra, note", [
    (f"    draft_gguf: {_BONSAI_REPO}/other.gguf\n",
     "Qwen3.8-27B-DFlash2-Q8_0.gguf is not set for faster replies on bonsai: "
     "its entry in {cfg} has a draft_gguf key or speculative: false"),
    ("    speculative: false\n",
     "Qwen3.8-27B-DFlash2-Q8_0.gguf is not set for faster replies on bonsai: "
     "its entry in {cfg} has a draft_gguf key or speculative: false"),
    (f"    mmproj: {_BONSAI_REPO}/other-mmproj.gguf\n",
     "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf is not set for image input on "
     "bonsai: its entry in {cfg} has an mmproj key"),
    (f"    #mmproj: {_BONSAI_MMPROJ}\n",
     "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf is not set for image input on "
     "bonsai: its entry in {cfg} has an mmproj key"),
])
def test_register_downloads_holds_a_pair_the_entry_settled(
        monkeypatch, tmp_path, capsys, extra, note):
    """A key the user set, commented out, or turned off stays as it is,
    and the pull says so in plain words."""
    cfg_path, lib = _reg_config(
        tmp_path, f"models:\n  bonsai:\n    path: {_BONSAI_MODEL}\n{extra}")
    model, mmproj, drafter = _bonsai_library(monkeypatch, lib)
    srv.register_downloads([str(model), str(mmproj), str(drafter)], str(cfg_path),
                           pairs=_bonsai_pairs(model, mmproj, drafter))
    text = cfg_path.read_text()
    assert extra in text
    held = _BONSAI_DRAFTER if "faster replies" in note else _BONSAI_MMPROJ
    assert text.count(held) == (1 if held in extra else 0)
    assert note.format(cfg=cfg_path) in capsys.readouterr().out


def test_register_downloads_keeps_a_drafter_off_an_entry_that_streams(
        monkeypatch, tmp_path, capsys):
    """A MoE over the memory budget registers as `stream: experts`, which
    cannot speculate: the drafter stays off a new entry and off a
    configured one, with the reason."""
    from gmlx.config import load_config
    cfg_path, lib = _reg_config(
        tmp_path,
        f"models:\n  old-moe:\n    path: {_BONSAI_REPO}/Flashy-MoE-UD-IQ4_XS.gguf\n"
        "    stream: experts\n")
    _model, _mm, drafter = _bonsai_library(monkeypatch, lib,
                                           "Flashy-MoE-UD-IQ4_XS.gguf")
    monkeypatch.setattr(srv.discovery, "_over_budget",
                        lambda c, env=None: (200 * 10**9, 100 * 10**9) if c.moe else None)
    moe = lib / _BONSAI_REPO / "Flashy-MoE-UD-IQ4_XS.gguf"
    # Configured and streaming: held back.
    got = srv.register_downloads([str(moe), str(drafter)], str(cfg_path),
                                 pairs={str(moe): {"draft_gguf": str(drafter)}})
    assert got.ids == {str(moe): "old-moe"}
    assert "draft_gguf" not in cfg_path.read_text()
    assert ("Qwen3.8-27B-DFlash2-Q8_0.gguf is not set for faster replies on "
            "old-moe: it runs from the SSD (stream: experts)\n") in capsys.readouterr().out
    # New and streaming: the scan marks it, the drafter stays off.
    cfg_path.write_text(f"server:\n  model_dirs:\n    - {lib}\nmodels: {{}}\n")
    got = srv.register_downloads([str(moe), str(drafter)], str(cfg_path),
                                 pairs={str(moe): {"draft_gguf": str(drafter)}})
    cfg = load_config(cfg_path)
    (mid,) = cfg.models
    assert got.ids == {str(moe): mid}
    assert cfg.models[mid].stream == "experts" and not cfg.models[mid].draft_gguf
    assert (f"Qwen3.8-27B-DFlash2-Q8_0.gguf is not set for faster replies on "
            f"{mid}: it runs from the SSD (stream: experts)\n") in capsys.readouterr().out


def test_register_downloads_repoints_its_own_alias_only(monkeypatch, tmp_path,
                                                        capsys):
    """A pull at another tier moves the alias it wrote and names the
    model it left; an alias the user wrote stays, with the id to run."""
    from gmlx.config import load_config
    note = srv.discovery.PULL_ALIAS_NOTE
    cfg_path, lib = _reg_config(
        tmp_path,
        f"models:\n  bonsai:\n    path: {_BONSAI_MODEL}\n"
        f"aliases:\n  ternary-bonsai-2-27b: bonsai  # {note}\n  mine: bonsai\n")
    model, mmproj, drafter = _bonsai_library(monkeypatch, lib,
                                             "Ternary-Bonsai-2-27B-PTQ1_0.gguf")
    other = lib / _BONSAI_REPO / "Ternary-Bonsai-2-27B-PTQ1_0.gguf"
    got = srv.register_downloads([str(other)], str(cfg_path),
                                 pairs={str(other): {"alias": "ternary-bonsai-2-27b"}})
    assert got == srv.Registered({str(other): "ternary-bonsai-2-27b-ptq1"},
                                 "ternary-bonsai-2-27b", ("bonsai", str(model)))
    text = cfg_path.read_text()
    assert (f"aliases:\n  ternary-bonsai-2-27b: ternary-bonsai-2-27b-ptq1  # {note}\n"
            "  mine: bonsai\n") in text
    assert text.count(note) == 1
    # The user's alias of the catalog name is theirs.
    got = srv.register_downloads([str(other)], str(cfg_path),
                                 pairs={str(other): {"alias": "mine"}})
    assert got == srv.Registered({str(other): "ternary-bonsai-2-27b-ptq1"}, None, None)
    assert (f"mine is already an alias in {cfg_path}; run it as gmlx chat "
            "ternary-bonsai-2-27b-ptq1\n") in capsys.readouterr().out
    assert load_config(cfg_path).aliases["mine"] == "bonsai"
    # An alias of theirs that names this very model is the name to run.
    got = srv.register_downloads([str(model)], str(cfg_path),
                                 pairs={str(model): {"alias": "mine"}})
    assert got == srv.Registered({str(model): "bonsai"}, "mine", None)
    assert "already" not in capsys.readouterr().out


@pytest.mark.parametrize("body, what", [
    ("models:\n  ternary-bonsai-2-27b:\n    path: old.gguf\n", "a model"),
    ("models:\n  old:\n    path: old.gguf\nimage_models:\n  ternary-bonsai-2-27b:\n"
     "    path: z.gguf\n    encoder: old\n    vae: v.gguf\n", "an image model"),
    ("models:\n  old:\n    path: old.gguf\nvideo_models:\n"
     "  ternary-bonsai-2-27b:\n    path: h3.gguf\n    encoder: e.gguf\n"
     "    vae: v.safetensors\n    audio_vae: a.safetensors\n",
     "a video model"),
    ("server:\n  assistants:\n    ternary-bonsai-2-27b:\n      model: old\n"
     "models:\n  old:\n    path: old.gguf\n", "a served assistant"),
])
def test_register_downloads_holds_an_alias_that_is_an_id(
        monkeypatch, tmp_path, capsys, body, what):
    """A catalog name that is already an id in the config would make the
    config refuse to load as an alias too, so the pull leaves it and
    says which id runs the model."""
    from gmlx.config import load_config
    cfg_path, lib = _reg_config(tmp_path, body)
    if "assistants" in body:
        cfg_path.write_text(cfg_path.read_text().replace(
            f"server:\n  model_dirs:\n    - {lib}\nserver:\n",
            f"server:\n  model_dirs:\n    - {lib}\n"))
    model, mmproj, drafter = _bonsai_library(monkeypatch, lib)
    got = srv.register_downloads([str(model)], str(cfg_path),
                                 pairs={str(model): {"alias": "ternary-bonsai-2-27b"}})
    assert got == srv.Registered({str(model): "ternary-bonsai-2-27b-pq2"}, None, None)
    assert "aliases" not in cfg_path.read_text()
    assert (f"ternary-bonsai-2-27b is already {what} in {cfg_path}; run it as "
            "gmlx chat ternary-bonsai-2-27b-pq2\n") in capsys.readouterr().out
    assert "ternary-bonsai-2-27b-pq2" in load_config(cfg_path).models


def test_register_downloads_returns_the_id_of_a_configured_file(monkeypatch,
                                                                tmp_path, capsys):
    cfg_path, lib = _reg_config(tmp_path)
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda *a, **kw: [])
    before = cfg_path.read_text()
    got = srv.register_downloads([str(lib / "old.gguf")], str(cfg_path))
    assert got == srv.Registered({str(lib / "old.gguf"): "old"}, None, None)
    assert cfg_path.read_text() == before and capsys.readouterr().out == ""


def test_sync_drops_the_aliases_of_a_model_whose_file_is_gone(
        monkeypatch, tmp_path, capsys):
    """An alias of a dropped id would fail the next load, so the sync
    drops it with the entry and keeps the others."""
    from gmlx.config import load_config
    cfg_path, lib = _sync_config(
        tmp_path,
        "models:\n  keep:\n    path: keep.gguf\n  gone:\n    path: gone.gguf\n"
        f"aliases:\n  name: gone  # {srv.discovery.PULL_ALIAS_NOTE}\n"
        "  prof: gone@coding\n  other: keep\n")
    (lib / "keep.gguf").write_bytes(b"x")
    monkeypatch.setattr(srv.discovery, "scan_dirs", lambda specs, dirs, **kw: [])
    assert srv._cmd_sync(["--config", str(cfg_path), "--no-reload"]) == 0
    out = capsys.readouterr().out
    assert "  remove:  alias name -> gone\n" in out
    assert "  remove:  alias prof -> gone@coding\n" in out
    cfg = load_config(cfg_path)
    assert set(cfg.models) == {"keep"} and cfg.aliases == {"other": "keep"}


def test_sync_models_dir_override_lands_in_model_dirs(monkeypatch, tmp_path):
    """--models-dir entries are written relative to the override dir; the dir
    must join server.model_dirs or the new entries never resolve."""
    cfg_path, lib = _sync_config(tmp_path, "models: {}\n")
    other = tmp_path / "other"
    other.mkdir()
    (other / "newbie.gguf").write_bytes(b"x")
    from gmlx.config import ModelCfg as MC
    monkeypatch.setattr(
        srv.discovery, "scan_dirs",
        lambda specs, dirs, **kw: [MC(id="newbie",
                                      path=str(other / "newbie.gguf"))])
    rc = srv._cmd_sync(["--config", str(cfg_path),
                        "--models-dir", str(other), "--no-reload"])
    assert rc == 0
    from gmlx.config import load_config, resolve_path
    cfg = load_config(cfg_path)
    assert str(other) in cfg.model_dirs
    rp = resolve_path(cfg.models["newbie"].path, cfg.model_dirs)
    assert rp == str(other / "newbie.gguf")


def test_bg_serve_args_forwards_moe_expert_mass():
    """An explicit --moe-expert-mass must survive the background re-exec;
    dropping it would serve the child at the trained (lossless) fan-out."""
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    a = ap.parse_args(["--stream-experts", "--moe-expert-mass", "0.9"])
    out = srv._bg_serve_args(a, None)
    assert out[out.index("--moe-expert-mass") + 1] == "0.9"
    assert "--moe-expert-mass" not in srv._bg_serve_args(ap.parse_args([]), None)
    """An explicit --no-decode-feeder/--no-prefill-feeder must survive the
    background re-exec; dropping it re-enables the feeder in the child."""
    import argparse
    ap = argparse.ArgumentParser()
    srv._add_serve_args(ap)
    for flags, want in [
        (["--no-decode-feeder"], ["--no-decode-feeder"]),
        (["--prefill-feeder"], ["--prefill-feeder"]),
        ([], []),
    ]:
        a = ap.parse_args(flags)
        out = srv._bg_serve_args(a, None)
        for w in want:
            assert w in out
        if not flags:
            assert not any("feeder" in x for x in out)


def test_a_background_server_writes_each_line_to_its_log_at_once(tmp_path, monkeypatch):
    """Standard output redirected to a log file is block buffered, so the
    ``[server]`` lines would wait there until something flushed them."""
    import io

    log = tmp_path / "server.log"
    stream = io.TextIOWrapper(open(log, "wb"), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", stream)
    try:
        print("[server] before")
        assert log.read_text() == ""                    # held in the buffer
        srv._line_buffered_stdout()
        print("[server] after")
        assert log.read_text() == "[server] before\n[server] after\n"
    finally:
        monkeypatch.undo()
        stream.close()


def test_serve_makes_its_output_line_buffered_first(monkeypatch):
    calls = []
    monkeypatch.setattr(srv, "_line_buffered_stdout", lambda: calls.append(1))
    with pytest.raises(SystemExit):
        srv._cmd_serve(["--no-such-flag"])
    assert calls == [1]
