#!/usr/bin/env python3
"""Server config core: dataclasses, the YAML loader, the ``extends`` / ``rules`` /
precedence merge, path/env resolution, and fail-fast validation. Pure CPU - the
module imports only PyYAML + stdlib, so no GPU, no GGUF files, no model load."""
from __future__ import annotations

import os
import re
import stat
import sys

import pytest

pytest.importorskip("yaml")

from gmlx import config as cfgmod  # noqa: E402
from gmlx.config import ConfigError, _parse_launch, build_config, resolve_model  # noqa: E402


# A reusable config exercising every layer of the precedence ladder.
def _doc():
    """server.defaults.profile=base; a rule maps *coder* -> coder; named models pin
    a profile / overrides; absolute paths so resolve_path passes through unchecked."""
    return {
        "server": {
            "model_dirs": ["/models"],
            "defaults": {"profile": "base", "ttl_s": 900},
        },
        "profiles": {
            "base": {"sampling": {"temperature": 0.7, "top_p": 0.95,
                                  "max_tokens": 1024}},
            "coder": {"extends": "base",
                      "sampling": {"temperature": 0.2, "top_p": 0.9},
                      "load": {"kv_bits": 8, "kv_group_size": 64}},
            "creative": {"extends": "base",
                         "system": "Be imaginative.",
                         "sampling": {"temperature": 1.0, "min_p": 0.05}},
        },
        "rules": [{"match": "*coder*", "profile": "coder"}],
        "models": {
            "m-coder": {"path": "/abs/a.gguf"},                 # rule -> coder
            "m-named": {"path": "/abs/b.gguf", "profile": "creative"},
            "m-ov": {"path": "/abs/c.gguf", "profile": "creative",
                     "overrides": {"sampling": {"max_tokens": 2048}}},
            "m-bare": {"path": "/abs/d.gguf"},                  # no profile, no rule
        },
    }


@pytest.fixture
def cfg():
    return build_config(_doc())


# extends chains
def test_extends_inherits_then_overrides(cfg):
    """coder extends base: parent's top_p drops out where the child sets it, but the
    parent's untouched max_tokens carries through."""
    r = resolve_model("m-named", cfg, request_profile="coder")
    assert r.sampling["temperature"] == 0.2     # child wins
    assert r.sampling["top_p"] == 0.9           # child overrides parent's 0.95
    assert r.sampling["max_tokens"] == 1024     # inherited from base
    assert r.load == {"kv_bits": 8, "kv_group_size": 64}  # child-only load


def test_extends_system_propagates_from_leaf(cfg):
    r = resolve_model("m-named", cfg)            # creative carries a system prompt
    assert r.system == "Be imaginative."
    assert r.sampling["min_p"] == 0.05


# rule globbing
def test_rule_glob_selects_profile(cfg):
    """m-coder has no model.profile; the *coder* rule supplies it on top of base."""
    r = resolve_model("m-coder", cfg)
    assert r.sampling["temperature"] == 0.2     # coder via rule
    assert r.load["kv_bits"] == 8


def test_rule_first_match_wins():
    doc = _doc()
    doc["rules"] = [
        {"match": "m-*", "profile": "creative"},   # broad, comes first
        {"match": "*coder*", "profile": "coder"},
    ]
    cfg = build_config(doc)
    r = resolve_model("m-coder", cfg)
    assert r.sampling["temperature"] == 1.0     # creative (first rule), not coder


def test_unmatched_id_falls_to_server_default(cfg):
    r = resolve_model("m-bare", cfg)            # only server.defaults.profile=base
    assert r.sampling["temperature"] == 0.7
    assert r.load == {}                          # base has no load params
    assert r.profile_name is None               # no explicit/request profile


# full precedence ladder + @profile / request_profile
def test_model_profile_beats_rule_and_default(cfg):
    """m-named matches no rule; its creative profile sits above the base default."""
    r = resolve_model("m-named", cfg)
    assert r.sampling["temperature"] == 1.0
    assert r.profile_name == "creative"


def test_overrides_beat_profile(cfg):
    r = resolve_model("m-ov", cfg)
    assert r.sampling["temperature"] == 1.0     # creative
    assert r.sampling["max_tokens"] == 2048     # override wins over base's 1024


def test_request_profile_replaces_model_profile(cfg):
    """An inline @profile / request `profile` field overrides the configured one."""
    base = resolve_model("m-named", cfg)
    assert base.sampling["temperature"] == 1.0  # creative configured
    swapped = resolve_model("m-named", cfg, request_profile="coder")
    assert swapped.sampling["temperature"] == 0.2
    assert swapped.profile_name == "coder"


def test_request_profile_beats_a_matching_rule(cfg):
    """m-coder matches the *coder* rule, but a request creative profile is more
    specific and applied last."""
    r = resolve_model("m-coder", cfg, request_profile="creative")
    assert r.sampling["temperature"] == 1.0
    assert r.profile_name == "creative"


def test_unknown_request_profile_raises(cfg):
    with pytest.raises(ConfigError) as e:
        resolve_model("m-named", cfg, request_profile="does-not-exist")
    assert "unknown profile" in str(e.value)


def test_unknown_model_id_raises_keyerror(cfg):
    with pytest.raises(KeyError):
        resolve_model("no-such-model", cfg)


# scalar fields: speculative / pin / ttl / companions
def test_speculative_inferred_from_draft_gguf():
    doc = _doc()
    doc["models"]["m-draft"] = {"path": "/abs/t.gguf", "draft_gguf": "/abs/dr.gguf"}
    cfg = build_config(doc)
    r = resolve_model("m-draft", cfg)
    assert r.speculative is True                 # implied by draft_gguf
    assert r.draft_gguf == "/abs/dr.gguf"


def test_ttl_defaults_to_server_then_model_override():
    doc = _doc()
    doc["models"]["m-bare"]["ttl_s"] = 60        # per-model override
    cfg = build_config(doc)
    assert resolve_model("m-bare", cfg).ttl_s == 60       # model wins
    assert resolve_model("m-named", cfg).ttl_s == 900     # falls to server default


def test_model_ttl_null_means_never_not_inherit():
    doc = _doc()
    doc["models"]["m-bare"]["ttl_s"] = None      # explicit null
    cfg = build_config(doc)
    assert resolve_model("m-bare", cfg).ttl_s == 0        # never unload
    assert resolve_model("m-named", cfg).ttl_s == 900     # absent key inherits


def test_pin_flag_and_mmproj_passthrough():
    doc = _doc()
    doc["models"]["m-vlm"] = {"path": "/abs/llm.gguf",
                              "mmproj": "/abs/mmproj.gguf", "pin": True}
    cfg = build_config(doc)
    r = resolve_model("m-vlm", cfg)
    assert r.pin is True
    assert r.mmproj == "/abs/mmproj.gguf"


# adapter / adapters - companion GGUF LoRA paths, resolved + load-affecting
def test_adapter_shorthand_is_one_item_at_strength_one():
    doc = _doc()
    doc["models"]["m-lora"] = {"path": "/abs/base.gguf",
                               "adapter": "/abs/pirate.lora.gguf"}
    cfg = build_config(doc)
    assert cfg.models["m-lora"].adapters == (("/abs/pirate.lora.gguf", 1.0),)
    assert cfg.models["m-lora"].adapter_paths() == ("/abs/pirate.lora.gguf",)
    rm = resolve_model("m-lora", cfg)
    assert rm.adapter_list == (cfgmod.AdapterRef(
        "/abs/pirate.lora.gguf", "/abs/pirate.lora.gguf", 1.0),)
    assert resolve_model("m-named", cfg).adapter_list == ()     # absent


def test_adapters_take_paths_and_mappings_with_strengths(tmp_path):
    root = tmp_path / "ggufs"
    (root / "parts").mkdir(parents=True)
    for name in ("a.gguf", "b.gguf"):
        (root / "parts" / name).write_text("x")
    doc = _doc()
    doc["server"]["model_dirs"] = [str(root)]
    doc["models"]["m"] = {"path": "/abs/base.gguf", "adapters": [
        {"path": "parts/a.gguf", "strength": 0}, "parts/b.gguf"]}
    cfg = build_config(doc)
    assert cfg.models["m"].adapters == (("parts/a.gguf", 0.0), ("parts/b.gguf", 1.0))
    rm = resolve_model("m", cfg)
    assert [(r.written, r.path, r.strength) for r in rm.adapter_list] == [
        ("parts/a.gguf", str(root / "parts" / "a.gguf"), 0.0),
        ("parts/b.gguf", str(root / "parts" / "b.gguf"), 1.0)]
    assert rm.effective_adapters() == tuple(sorted(r.path for r in rm.adapter_list))


@pytest.mark.parametrize("entry,match", [
    ({"adapter": "/a.gguf", "adapters": ["/b.gguf"]},
     "model 'm': set adapter or adapters, not both"),
    ({"adapters": ["/a.gguf", "parts/s.gguf", "/b.gguf", "parts/./s.gguf"]},
     r"model 'm'.adapters\[3\]: path 'parts/./s.gguf' is listed twice"),
    ({"adapters": [{"path": "/a.gguf", "strength": "inf"}]},
     "expected a finite number"),
    ({"adapters": [{"path": "/a.gguf", "scale": 1}]}, "scale"),
])
def test_text_adapter_config_errors(entry, match):
    doc = _doc()
    doc["models"]["m"] = {"path": "/abs/base.gguf", **entry}
    with pytest.raises(ConfigError, match=match):
        build_config(doc)


def test_two_spellings_of_one_file_are_refused_at_resolve(tmp_path):
    (tmp_path / "a.gguf").write_text("x")
    (tmp_path / "link.gguf").symlink_to(tmp_path / "a.gguf")
    doc = _doc()
    doc["server"]["model_dirs"] = [str(tmp_path)]
    doc["models"]["m"] = {"path": "/abs/base.gguf", "adapters": [
        "a.gguf", "/x.gguf", "link.gguf"]}
    cfg = build_config(doc)
    with pytest.raises(ConfigError,
                       match="model 'm': adapters\\[0\\] and adapters\\[2\\] name the same file"):
        resolve_model("m", cfg)


def test_image_and_video_entries_still_take_a_path_twice():
    cfg = build_config(_video_doc(adapters=["/a.safetensors", "/a.safetensors"]))
    assert len(cfg.video_models["h3"].adapters) == 2


def test_adapter_resolves_through_model_dirs(tmp_path):
    root = tmp_path / "ggufs"
    root.mkdir()
    (root / "ad.lora.gguf").write_text("x")
    doc = _doc()
    doc["server"]["model_dirs"] = [str(root)]
    doc["models"]["m-lora"] = {"path": "/abs/base.gguf", "adapter": "ad.lora.gguf"}
    cfg = build_config(doc)
    assert resolve_model("m-lora", cfg).adapter_list[0].path == str(root / "ad.lora.gguf")


def _refs(*items):
    return tuple(cfgmod.AdapterRef(p, p, st) for p, st in items)


def test_adapters_fold_into_load_signature_and_strengths_do_not():
    """Two ids on one GGUF differing only in adapters are distinct resident
    entries (the adapters are wrapped over the model leaves at load); the
    same adapters collapse, whatever their default strengths."""
    common = dict(path="/p", load={}, cache={}, system=None, speculative=False,
                  mmproj=None, draft_gguf=None, pin=False, ttl_s=None)
    a = cfgmod.ResolvedModel(id="a", sampling={},
                             adapter_list=_refs(("/abs/A.lora.gguf", 1.0)), **common)
    b = cfgmod.ResolvedModel(id="b", sampling={},
                             adapter_list=_refs(("/abs/B.lora.gguf", 1.0)), **common)
    c = cfgmod.ResolvedModel(id="c", sampling={},
                             adapter_list=_refs(("/abs/A.lora.gguf", 0.0)), **common)
    bare = cfgmod.ResolvedModel(id="d", sampling={}, **common)
    assert a.load_signature() != b.load_signature()    # different adapter => split
    assert a.load_signature() == c.load_signature()    # strength => shared entry
    assert a.load_signature() != bare.load_signature()  # adapter vs bare base => split


def test_adapters_round_trip_through_print_config():
    import yaml

    from gmlx.serve import server as srv
    doc = _doc()
    doc["models"]["m"] = {"path": "/abs/base.gguf", "adapters": [
        {"path": "/abs/a.gguf", "strength": 0.0}, "/abs/b.gguf"]}
    cfg = build_config(doc)
    dumped = yaml.safe_load(srv._dump_cfg_yaml(cfg))
    assert dumped["models"]["m"]["adapters"] == [
        {"path": "/abs/a.gguf", "strength": 0.0},
        {"path": "/abs/b.gguf", "strength": 1.0}]
    assert build_config(dumped).models["m"].adapters == cfg.models["m"].adapters


def test_an_encoder_with_its_own_adapters_is_refused_at_any_strength():
    doc = {"models": {"chat": {"path": "/m/chat.gguf",
                               "adapters": [{"path": "/m/a.gguf", "strength": 0}]}},
           "image_models": {"zit": {"path": "/m/zit.gguf", "encoder": "chat",
                                    "vae": "/m/vae.safetensors"}}}
    with pytest.raises(ConfigError, match="loads adapters"):
        build_config(doc)


def test_adapter_typo_key_errors():
    doc = _doc()
    doc["models"]["m-lora"] = {"path": "/abs/base.gguf", "adaptor": "/abs/x.gguf"}
    with pytest.raises(ConfigError, match="adaptor"):
        build_config(doc)


# moe_expert_mass - adaptive lossy MoE fan-out on stream entries
def test_moe_expert_mass_parsed_and_resolved():
    doc = _doc()
    doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "stream": "experts",
                              "moe_expert_mass": 0.9}
    cfg = build_config(doc)
    assert cfg.models["m-moe"].moe_expert_mass == 0.9
    assert resolve_model("m-moe", cfg).moe_expert_mass == 0.9
    assert resolve_model("m-named", cfg).moe_expert_mass is None  # default
    # YAML may carry it quoted; coerced like other numeric keys
    doc["models"]["m-moe"]["moe_expert_mass"] = "0.85"
    assert build_config(doc).models["m-moe"].moe_expert_mass == 0.85


def test_moe_expert_mass_bad_value_fails_fast():
    """A lossy knob must never be silently reinterpreted: out-of-range or
    non-numeric values are config shape errors."""
    for bad in (1.5, 0, -0.2, "warm"):
        doc = _doc()
        doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "stream": "experts",
                                  "moe_expert_mass": bad}
        with pytest.raises(ConfigError, match="moe_expert_mass"):
            build_config(doc)


def test_moe_lossy_levers_parsed_and_resolved():
    """The other lossy levers ride the same per-model config path as
    moe_expert_mass: parsed, validated, resolved, and load-affecting."""
    doc = _doc()
    doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "stream": "experts",
                              "moe_experts": 6, "moe_miss_shed": 0.95,
                              "moe_layer_shed": "0.1",
                              "moe_prestage": "Keepers"}
    cfg = build_config(doc)
    rm = resolve_model("m-moe", cfg)
    assert rm.moe_experts == 6
    assert rm.moe_miss_shed == 0.95
    assert rm.moe_layer_shed == 0.1
    assert rm.moe_prestage == "keepers"   # case-normalized
    bare = resolve_model("m-named", cfg)
    assert (bare.moe_experts is None and bare.moe_miss_shed is None
            and bare.moe_layer_shed is None and bare.moe_prestage is None)
    # Each lever is load-affecting: same GGUF, different value => distinct
    # resident entries.
    common = dict(path="/p", sampling={}, load={}, cache={}, system=None,
                  speculative=False, mmproj=None, draft_gguf=None, pin=False,
                  ttl_s=None, stream="experts")
    base_sig = cfgmod.ResolvedModel(id="x", **common).load_signature()
    # (keepers needs a shed policy to take effect, so its arm carries one and
    # is compared against the shed-only signature, not the bare base.)
    for extra in ({"moe_experts": 2}, {"moe_expert_mass": 0.5},
                  {"moe_miss_shed": 0.5}, {"moe_layer_shed": 0.5},
                  {"moe_miss_shed": 0.5, "moe_prestage": "keepers"}):
        sig = cfgmod.ResolvedModel(id="x", **extra, **common).load_signature()
        assert sig != base_sig, extra
    shed_only = cfgmod.ResolvedModel(
        id="x", moe_miss_shed=0.5, **common).load_signature()
    with_keepers = cfgmod.ResolvedModel(
        id="x", moe_miss_shed=0.5, moe_prestage="keepers",
        **common).load_signature()
    assert with_keepers != shed_only

    for key, bad in (("moe_experts", 0), ("moe_experts", "many"),
                     ("moe_miss_shed", 1.5), ("moe_miss_shed", 0),
                     ("moe_layer_shed", 1.0), ("moe_layer_shed", 0),
                     ("moe_prestage", "eager")):
        doc = _doc()
        doc["models"]["m-moe"] = {"path": "/abs/big.gguf",
                                  "stream": "experts", key: bad}
        with pytest.raises(ConfigError, match=key):
            build_config(doc)


def test_tables_key_parsed_validated_and_resolved(monkeypatch):
    """``tables`` picks where a model's lookup tables live. It reaches the
    build's env window as GMLX_STREAM_PLE, which it wins over, and forks
    a resident entry only when it changes the placement."""
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", None)
    doc = _doc()
    doc["models"]["m-t"] = {"path": "/abs/hy.gguf", "tables": "Memory"}
    cfg = build_config(doc)
    assert cfg.models["m-t"].tables == "memory"
    rm = resolve_model("m-t", cfg)
    assert rm.tables == "memory"
    assert cfgmod.env_for(rm)["GMLX_STREAM_PLE"] == "memory"
    bare = resolve_model("m-named", cfg)
    assert bare.tables is None
    assert cfgmod.env_for(bare)["GMLX_STREAM_PLE"] == ""
    for bad in ("ram", "on", 1):
        doc["models"]["m-t"] = {"path": "/abs/hy.gguf", "tables": bad}
        with pytest.raises(ConfigError, match="tables"):
            build_config(doc)

    common = dict(path="/p", sampling={}, load={}, cache={}, system=None,
                  speculative=False, mmproj=None, draft_gguf=None, pin=False,
                  ttl_s=None)

    def sig(tables=None):
        return cfgmod.ResolvedModel(id="x", tables=tables,
                                    **common).load_signature()

    assert sig("auto") == sig()
    assert len({sig(), sig("memory"), sig("disk")}) == 3
    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", "1")
    assert sig() == sig("disk") != sig("auto")
    assert cfgmod.env_for(bare)["GMLX_STREAM_PLE"] == "1"


def test_a_model_without_the_tables_key_keeps_the_shells_value(monkeypatch):
    """A model with no ``tables`` key takes the shell's GMLX_STREAM_PLE as
    gmlx started, in its resident entry's signature and in the env its
    pricing reads. A request thread computes both outside the build lock,
    while another model's build window holds its own key in os.environ."""
    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", "1")
    doc = _doc()
    doc["models"]["m-t"] = {"path": "/abs/hy.gguf", "tables": "memory"}
    cfg = build_config(doc)
    bare = resolve_model("m-named", cfg)
    shell_sig = bare.load_signature()
    # A sibling set to ``tables: memory`` is mid build.
    monkeypatch.setenv("GMLX_STREAM_PLE",
                       cfgmod.env_for(resolve_model("m-t", cfg))
                       ["GMLX_STREAM_PLE"])
    assert bare.load_signature() == shell_sig
    assert cfgmod.env_for(bare)["GMLX_STREAM_PLE"] == "1"
    monkeypatch.delenv("GMLX_STREAM_PLE")
    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", None)
    assert cfgmod.env_for(bare)["GMLX_STREAM_PLE"] == ""


def test_tables_memory_shares_the_entry_where_the_arch_holds_them(
        tmp_path, monkeypatch):
    """``tables: memory`` on an arch that holds its tables whenever the
    load fits is that arch's auto: the two load the same, so they share a
    resident entry. Elsewhere it is a placement of its own."""
    from helpers import mint_type43_gguf

    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", None)
    common = dict(sampling={}, load={}, cache={}, system=None,
                  speculative=False, mmproj=None, draft_gguf=None, pin=False,
                  ttl_s=None)
    sigs = {}
    for arch in ("hy_v4_flash", "deepseek41"):
        path = str(tmp_path / f"{arch}.gguf")
        mint_type43_gguf(path, [("blk.0.attn_norm.weight", (64,), "MXFP8",
                                 None)], arch=arch)
        sigs[arch] = {t: cfgmod.ResolvedModel(id="x", path=path, tables=t,
                                              **common).load_signature()
                      for t in (None, "memory")}
    assert sigs["hy_v4_flash"][None] == sigs["hy_v4_flash"]["memory"]
    assert sigs["deepseek41"][None] != sigs["deepseek41"]["memory"]


def test_load_signature_canonicalizes_effective_defaults(monkeypatch):
    """The signature hashes effective values, not config spellings: writing
    a default explicitly must not fork a resident entry from an unset key."""
    monkeypatch.delenv("GMLX_FEEDER_PREFILL", raising=False)
    monkeypatch.delenv("GMLX_FEEDER_DECODE", raising=False)
    common = dict(path="/p", sampling={}, load={}, cache={}, system=None,
                  speculative=False, mmproj=None, draft_gguf=None, pin=False,
                  ttl_s=None)

    def sig(**kw):
        return cfgmod.ResolvedModel(id="x", **common, **kw).load_signature()

    base = sig(stream="experts")
    # Explicit spellings of the streaming defaults collapse to the unset form.
    assert sig(stream="experts", moe_prestage="ranked") == base
    assert sig(stream="experts", prefill_feeder=True) == base
    assert sig(stream="experts", decode_feeder=True) == base
    # keepers without a shed policy is announced-ignored: also the unset form.
    assert sig(stream="experts", moe_prestage="keepers") == base
    # Real differences still fork.
    assert sig(stream="experts", prefill_feeder=False) != base
    assert sig(stream="experts", decode_feeder=False) != base
    # Under stream: cpu the decode feeder defaults off, so True forks and
    # False collapses (mirrors loader._resolve_feeder_defaults).
    cpu = sig(stream="cpu")
    assert sig(stream="cpu", decode_feeder=True) != cpu
    assert sig(stream="cpu", decode_feeder=False) == cpu
    # Without a placement every stream-riding key is inert (announced as
    # ignored at load) and the signature treats them as unset.
    plain = sig()
    for kw in ({"moe_experts": 4}, {"moe_expert_mass": 0.9},
               {"moe_miss_shed": 0.7}, {"moe_layer_shed": 0.1},
               {"moe_miss_shed": 0.7, "moe_prestage": "keepers"},
               {"prefill_feeder": False}, {"decode_feeder": False}):
        assert sig(**kw) == plain, kw
    # The env A/B levers move the effective default; the signature follows.
    monkeypatch.setenv("GMLX_FEEDER_PREFILL", "0")
    assert sig(stream="experts", prefill_feeder=False) == sig(stream="experts")
    assert sig(stream="experts", prefill_feeder=True) != sig(stream="experts")


def test_stream_legacy_cpu_moe_alias_warns_and_maps():
    """`cpu_moe:` still works (old semantics: hybrid -> experts, true/full ->
    cpu) but warns about the rename; an explicit `stream:` wins silently."""
    doc = _doc()
    doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "cpu_moe": "hybrid"}
    with pytest.warns(UserWarning, match="renamed"):
        assert build_config(doc).models["m-moe"].stream == "experts"
    doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "cpu_moe": True}
    with pytest.warns(UserWarning, match="renamed"):
        assert build_config(doc).models["m-moe"].stream == "cpu"
    doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "cpu_moe": "full",
                              "stream": "experts"}
    assert build_config(doc).models["m-moe"].stream == "experts"


def test_stream_true_is_ambiguous_and_ignored():
    """`stream: true` would invert the old meaning of `cpu_moe: true`, so it
    warns and is ignored rather than guessing a placement."""
    doc = _doc()
    doc["models"]["m-moe"] = {"path": "/abs/big.gguf", "stream": True}
    with pytest.warns(UserWarning, match="ambiguous"):
        assert build_config(doc).models["m-moe"].stream is None


def test_moe_expert_mass_folds_into_load_signature():
    """Two ids on one GGUF differing only in moe_expert_mass are distinct
    resident entries (the filter is installed over the routers at load)."""
    common = dict(path="/p", load={}, cache={}, system=None, speculative=False,
                  mmproj=None, draft_gguf=None, stream="experts",
                  pin=False, ttl_s=None)
    a = cfgmod.ResolvedModel(id="a", sampling={}, moe_expert_mass=0.9, **common)
    b = cfgmod.ResolvedModel(id="b", sampling={}, moe_expert_mass=0.8, **common)
    c = cfgmod.ResolvedModel(id="c", sampling={}, moe_expert_mass=0.9, **common)
    bare = cfgmod.ResolvedModel(id="d", sampling={}, moe_expert_mass=None, **common)
    assert a.load_signature() != b.load_signature()     # different P => split
    assert a.load_signature() == c.load_signature()     # same P => shared entry
    assert a.load_signature() != bare.load_signature()  # P vs trained => split


# load_signature - what splits two resident entries for one GGUF
def test_load_signature_splits_on_load_params(cfg):
    a = resolve_model("m-named", cfg)                          # creative, no load
    b = resolve_model("m-named", cfg, request_profile="coder")  # kv_bits=8
    assert a.path == b.path                       # same GGUF
    assert a.load_signature() != b.load_signature()  # but distinct resident entries


def test_load_signature_ignores_sampling(cfg):
    """Sampling/system/ttl aren't load-affecting; two ids differing only in those
    share a resident entry."""
    a = resolve_model("m-named", cfg)
    b = resolve_model("m-ov", cfg)                # differs only in max_tokens override
    # Different paths here, so force the same path to isolate the sampling axis:
    a2 = cfgmod.ResolvedModel(
        id="x", path="/p", sampling={"temperature": 0.1}, load={}, cache={},
        system=None, speculative=False, mmproj=None, draft_gguf=None,
        pin=False, ttl_s=None)
    b2 = cfgmod.ResolvedModel(
        id="y", path="/p", sampling={"temperature": 0.9}, load={}, cache={},
        system="hi", speculative=False, mmproj=None, draft_gguf=None,
        pin=False, ttl_s=10.0)
    assert a2.load_signature() == b2.load_signature()
    assert a.path != b.path or True               # a/b kept for readability


# chat_template - resolves like `system`, but IS load-affecting (tokenizer-baked)
def _tmpl_doc():
    """A `themed` profile (extends base) sets a chat template; one model adopts it,
    one overrides it, one leaves it unset."""
    return {
        "server": {"model_dirs": ["/models"]},
        "profiles": {
            "base": {"sampling": {"temperature": 0.7}},
            "themed": {"extends": "base", "chat_template": "{{ pirate }}"},
        },
        "models": {
            "plain": {"path": "/abs/a.gguf"},
            "adopt": {"path": "/abs/b.gguf", "profile": "themed"},
            "override": {"path": "/abs/c.gguf", "profile": "themed",
                         "overrides": {"chat_template": "/tmpl/custom.jinja"}},
        },
    }


def test_chat_template_from_profile_extends_chain():
    cfg = build_config(_tmpl_doc())
    assert resolve_model("adopt", cfg).chat_template == "{{ pirate }}"
    assert resolve_model("plain", cfg).chat_template is None   # no profile sets it


def test_chat_template_override_beats_profile():
    cfg = build_config(_tmpl_doc())
    assert resolve_model("override", cfg).chat_template == "/tmpl/custom.jinja"


def test_chat_template_request_profile_applies():
    cfg = build_config(_tmpl_doc())
    r = resolve_model("plain", cfg, request_profile="themed")
    assert r.chat_template == "{{ pirate }}"


def test_chat_template_folds_into_load_signature():
    """Two ids on one GGUF differing only in chat template are distinct resident
    entries (it's baked into the tokenizer); identical templates collapse to one,
    even when system/sampling/ttl differ."""
    common = dict(path="/p", load={}, cache={}, speculative=False, mmproj=None,
                  draft_gguf=None, pin=False)
    a = cfgmod.ResolvedModel(id="a", sampling={}, system="x", ttl_s=None,
                             chat_template="{{ A }}", **common)
    b = cfgmod.ResolvedModel(id="b", sampling={"temperature": 0.9}, system="y",
                             ttl_s=5.0, chat_template="{{ B }}", **common)
    c = cfgmod.ResolvedModel(id="c", sampling={}, system=None, ttl_s=99.0,
                             chat_template="{{ A }}", **common)
    assert a.load_signature() != b.load_signature()   # different template => split
    assert a.load_signature() == c.load_signature()   # same template => shared entry


def test_chat_template_default_none_not_load_affecting():
    """No template configured anywhere => None, and two such ids share an entry."""
    cfg = build_config(_tmpl_doc())
    r = resolve_model("plain", cfg)
    assert r.chat_template is None


def test_chat_template_typo_key_errors():
    doc = {"profiles": {"p": {"chat_templat": "oops"}},
           "models": {"m": {"path": "/abs/a.gguf", "profile": "p"}}}
    with pytest.raises(ConfigError, match="chat_templat"):
        build_config(doc)


# chat_template_kwargs - merges like sampling (profile -> override), but is NOT
# load-affecting (applied per-request at apply_chat_template, not tokenizer-baked)
def _ctkw_doc():
    """A `think` profile (extends base) sets preserve_thinking; one model adopts it,
    one overrides a key on top, one leaves it unset."""
    return {
        "server": {"model_dirs": ["/models"]},
        "profiles": {
            "base": {"sampling": {"temperature": 0.7}},
            "think": {"extends": "base",
                      "chat_template_kwargs": {"preserve_thinking": True}},
        },
        "models": {
            "plain": {"path": "/abs/a.gguf"},
            "adopt": {"path": "/abs/b.gguf", "profile": "think"},
            "override": {"path": "/abs/c.gguf", "profile": "think",
                         "overrides": {"chat_template_kwargs":
                                       {"preserve_thinking": False, "extra": 1}}},
        },
    }


def test_chat_template_kwargs_from_profile_extends_chain():
    cfg = build_config(_ctkw_doc())
    assert resolve_model("adopt", cfg).chat_template_kwargs == {
        "preserve_thinking": True}
    assert resolve_model("plain", cfg).chat_template_kwargs == {}   # default empty


def test_chat_template_kwargs_override_merges_over_profile():
    cfg = build_config(_ctkw_doc())
    # override merges key-by-key (flips preserve_thinking, adds extra) - not replace
    assert resolve_model("override", cfg).chat_template_kwargs == {
        "preserve_thinking": False, "extra": 1}


@pytest.mark.parametrize("where, doc", [
    ("profile 'p' chat_template_kwargs",
     {"profiles": {"p": {"chat_template_kwargs": {"chat_template": "{{ x }}"}}}}),
    ("model 'm' overrides.chat_template_kwargs",
     {"models": {"m": {"path": "/abs/a.gguf", "overrides": {
         "chat_template_kwargs": {"chat_template": "{{ x }}"}}}}}),
    ("model 'm' profiles.'coding'.chat_template_kwargs",
     {"models": {"m": {"path": "/abs/a.gguf", "profiles": {"coding": {
         "chat_template_kwargs": {"chat_template": "{{ x }}"}}}}}}),
])
def test_chat_template_kwargs_drop_a_template_call_parameter(where, doc):
    """A config that 0.4.19 loaded still loads, so a server started at login
    does not stop. The key is dropped with one warning."""
    with pytest.warns(UserWarning) as got:
        cfg = build_config(doc)
    msg = str(got[0].message)
    assert msg.startswith(f"{where} names 'chat_template', which is a parameter")
    assert msg.endswith("chat_template key instead. The server ignores it.")
    assert "{{ x }}" not in str(cfg.profiles) + str(cfg.models)
    doc = {"profiles": {"p": {"chat_template_kwargs": {"tokenize": True, "tools": [],
                                                       "enable_thinking": False}}}}
    with pytest.warns(UserWarning, match="'tokenize', 'tools', which are parameters.*"
                                         "ignores them"):
        cfg = build_config(doc)
    assert cfg.profiles["p"].chat_template_kwargs == {"enable_thinking": False}


def test_thinking_controls_resolve_like_system():
    """Profile-level thinking/reasoning_effort are scalar layers: profile sets,
    override wins; unset stays None."""
    cfg = build_config({
        "server": {"model_dirs": ["/models"]},
        "profiles": {"nothink": {"thinking": "off", "reasoning_effort": "low"}},
        "models": {
            "plain": {"path": "/abs/a.gguf"},
            "adopt": {"path": "/abs/b.gguf", "profile": "nothink"},
            "override": {"path": "/abs/c.gguf", "profile": "nothink",
                         "overrides": {"thinking": "on",
                                       "reasoning_effort": "high"}},
        },
    })
    rm = resolve_model("adopt", cfg)
    assert (rm.thinking, rm.reasoning_effort) == ("off", "low")
    rm = resolve_model("override", cfg)
    assert (rm.thinking, rm.reasoning_effort) == ("on", "high")
    rm = resolve_model("plain", cfg)
    assert (rm.thinking, rm.reasoning_effort) == (None, None)


def test_chat_template_kwargs_not_load_affecting():
    """Two ids on one GGUF differing only in chat_template_kwargs share a resident
    entry - the kwargs are applied per request, never baked into the tokenizer."""
    common = dict(path="/p", load={}, cache={}, speculative=False, mmproj=None,
                  draft_gguf=None, pin=False, chat_template=None)
    a = cfgmod.ResolvedModel(id="a", sampling={}, system=None, ttl_s=None,
                             chat_template_kwargs={"preserve_thinking": True},
                             **common)
    b = cfgmod.ResolvedModel(id="b", sampling={}, system=None, ttl_s=None,
                             chat_template_kwargs={"preserve_thinking": False},
                             **common)
    assert a.load_signature() == b.load_signature()


def test_chat_template_kwargs_typo_key_errors():
    doc = {"profiles": {"p": {"chat_template_kwarg": {"x": 1}}},
           "models": {"m": {"path": "/abs/a.gguf", "profile": "p"}}}
    with pytest.raises(ConfigError, match="chat_template_kwarg"):
        build_config(doc)


# path resolution against model_dirs
def test_resolve_path_absolute_passthrough():
    assert cfgmod.resolve_path("/abs/x.gguf", ["/models"]) == "/abs/x.gguf"


def test_resolve_path_none_passthrough():
    assert cfgmod.resolve_path(None, ["/models"]) is None


def test_resolve_path_searches_model_dirs(tmp_path):
    root = tmp_path / "ggufs"
    root.mkdir()
    f = root / "model.gguf"
    f.write_text("x")
    got = cfgmod.resolve_path("model.gguf", [str(root)])
    assert got == str(f)


def test_resolve_path_miss_raises_missing_model_file(tmp_path):
    # The narrower type lets serve degrade (warn-and-skip) on disk state while
    # config-shape errors keep failing fast; it must stay a ConfigError too.
    with pytest.raises(cfgmod.MissingModelFile) as ei:
        cfgmod.resolve_path("gone.gguf", [str(tmp_path)])
    assert isinstance(ei.value, cfgmod.ConfigError)
    assert str(tmp_path) in str(ei.value)      # names the dirs it searched


def test_resolve_path_first_existing_root_wins(tmp_path):
    r1, r2 = tmp_path / "a", tmp_path / "b"
    r1.mkdir()
    r2.mkdir()
    (r2 / "m.gguf").write_text("x")              # only in the 2nd root
    got = cfgmod.resolve_path("m.gguf", [str(r1), str(r2)])
    assert got == str(r2 / "m.gguf")


def test_resolve_path_miss_raises_listing_roots(tmp_path):
    with pytest.raises(ConfigError) as e:
        cfgmod.resolve_path("ghost.gguf", [str(tmp_path)])
    assert str(tmp_path) in str(e.value)


def test_resolve_path_expands_user(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "m.gguf").write_text("x")
    assert cfgmod.resolve_path("~/m.gguf", []) == str(tmp_path / "m.gguf")


# hf: cache refs - resolved from the local HF cache, never the network
def test_resolve_path_hf_ref_from_cache(monkeypatch, tmp_path):
    import huggingface_hub
    f = tmp_path / "m.gguf"
    f.write_text("x")
    seen = {}

    def fake(repo, filename, revision=None):
        seen.update(repo=repo, filename=filename, revision=revision)
        return str(f)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake)
    assert cfgmod.resolve_path("hf:org/repo/sub/m.gguf", []) == str(f)
    assert seen == {"repo": "org/repo", "filename": "sub/m.gguf", "revision": "main"}


def test_resolve_path_hf_ref_revision(monkeypatch, tmp_path):
    import huggingface_hub
    f = tmp_path / "m.gguf"
    f.write_text("x")
    seen = {}
    monkeypatch.setattr(
        huggingface_hub, "try_to_load_from_cache",
        lambda r, fn, revision=None: seen.update(rev=revision) or str(f))
    cfgmod.resolve_path("hf:org/repo/m.gguf@v2", [])
    assert seen["rev"] == "v2"


def test_resolve_path_hf_ref_not_cached_raises(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda *a, **k: None)
    with pytest.raises(ConfigError) as e:
        cfgmod.resolve_path("hf:org/repo/m.gguf", [])
    assert "gmlx pull" in str(e.value)


def test_resolve_path_hf_ref_falls_back_to_pull_layout(monkeypatch, tmp_path):
    # The miss error says "gmlx pull ..." - and pull lands files under
    # <model_dir>/<org>__<repo>/<file>, so the resolver must find them there.
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda *a, **k: None)
    f = tmp_path / "org__repo" / "m.gguf"
    f.parent.mkdir()
    f.write_text("x")
    got = cfgmod.resolve_path("hf:org/repo/m.gguf", [str(tmp_path)])
    assert got == str(f)


def test_resolve_path_hf_ref_miss_names_both_locations(monkeypatch, tmp_path):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda *a, **k: None)
    with pytest.raises(ConfigError) as e:
        cfgmod.resolve_path("hf:org/repo/m.gguf", [str(tmp_path)])
    assert "model_dirs" in str(e.value) and "gmlx pull" in str(e.value)


def test_resolve_path_hf_ref_malformed_raises():
    with pytest.raises(ConfigError):
        cfgmod.resolve_path("hf:org/repo", [])     # no filename component


# env_for - load params + APC cache -> env vars
def test_env_for_load_params(monkeypatch):
    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", None)
    r = cfgmod.ResolvedModel(
        id="x", path="/p",
        sampling={}, load={"kv_bits": 8, "kv_group_size": 64, "max_kv_size": 4096},
        cache={}, system=None, speculative=False, mmproj=None, draft_gguf=None,
        pin=False, ttl_s=None)
    env = cfgmod.env_for(r)
    assert env == {"KV_BITS": "8", "KV_GROUP_SIZE": "64", "MAX_KV_SIZE": "4096",
                   "MLX_VLM_GGUF_SPECULATIVE": "0",
                   # always emitted; "" = the GGUF's own head
                   "MLX_VLM_GGUF_DRAFT": "",
                   # always emitted; "" = no per-model cap, use the family
                   # default (see test_env_for_always_emits_width_cap)
                   "MLX_VLM_GGUF_SPEC_WIDTH_CAP": "",
                   # always emitted; "" = context copy off
                   "MLX_VLM_GGUF_CONTEXT_COPY": "",
                   # always emitted; "" = inherit server/env typical_accept
                   "MLX_VLM_GGUF_TYPICAL_ACCEPT": "",
                   # always emitted; "" = the shell set none
                   "GMLX_STREAM_PLE": ""}


def test_env_for_emits_the_per_id_drafter():
    """Two ids on one GGUF may differ in drafter (companion vs native_mtp);
    the path registry keeps only the last one, so the window carries it."""
    def env_draft(draft):
        r = cfgmod.ResolvedModel(
            id="x", path="/p", sampling={}, load={}, cache={}, system=None,
            speculative=True, mmproj=None, draft_gguf=draft, pin=False,
            ttl_s=None)
        return cfgmod.env_for(r)["MLX_VLM_GGUF_DRAFT"]

    assert env_draft("/m/draft.gguf") == "/m/draft.gguf"
    assert env_draft(None) == ""


# server.dtype - the activation-dtype knob, server-wide by design
@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "bf16", "float16", "fp16"])
def test_server_dtype_accepts_every_offered_value(dtype):
    doc = _doc()
    doc["server"]["dtype"] = dtype
    assert build_config(doc).dtype == dtype


def test_server_dtype_defaults_to_none():
    """Unset leaves the env and the runtime default alone."""
    assert build_config(_doc()).dtype is None


def test_server_dtype_normalizes_case_and_space():
    doc = _doc()
    doc["server"]["dtype"] = "  FLOAT16 "
    assert build_config(doc).dtype == "float16"


def test_bad_server_dtype_raises_at_parse():
    """A typo must not resolve quietly to the default - the whole point of
    setting it is that the box needs the non-default width."""
    doc = _doc()
    doc["server"]["dtype"] = "fp8"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "server.dtype" in str(e.value) and "fp8" in str(e.value)


def test_float32_is_not_a_config_value():
    """float32 is a certification reference arm, reachable only via the env var."""
    doc = _doc()
    doc["server"]["dtype"] = "float32"
    with pytest.raises(ConfigError):
        build_config(doc)


def test_env_for_emits_speculative_flag():
    """The per-build speculative state rides the env window (the only signal that
    reaches the load bridge in the engine's worker thread). Always emitted - "0"
    is authoritative (forces a plain load over an MTP-registered sibling path)."""
    def env_spec(speculative):
        r = cfgmod.ResolvedModel(
            id="x", path="/p", sampling={}, load={}, cache={}, system=None,
            speculative=speculative, mmproj=None, draft_gguf=None, pin=False,
            ttl_s=None)
        return cfgmod.env_for(r)["MLX_VLM_GGUF_SPECULATIVE"]

    assert env_spec(True) == "1"
    assert env_spec(False) == "0"


def test_env_for_always_emits_width_cap():
    """Same reasoning as the speculative flag: always emitted, so one id's cap
    can never linger in the process env and be inherited by a sibling that
    declares none ("" = defer to the drafter family default)."""
    def env_cap(cap):
        r = cfgmod.ResolvedModel(
            id="x", path="/p", sampling={}, load={}, cache={}, system=None,
            speculative=True, mmproj=None, draft_gguf=None, pin=False,
            ttl_s=None, speculative_width_cap=cap)
        return cfgmod.env_for(r)["MLX_VLM_GGUF_SPEC_WIDTH_CAP"]

    assert env_cap(None) == ""
    assert env_cap(0) == "0"
    assert env_cap(3) == "3"


def test_speculative_auto_turns_it_on_with_a_drafter_a_load_may_drop():
    # `speculative: auto`, which gmlx init writes for a model with an MTP
    # head, turns speculative decoding on as `true` does, with a drafter a
    # load leaves out when the experts fit in memory only without it. A
    # switch between the two loads the model again.
    cfg = cfgmod.build_config({"models": {
        "a": {"path": "/a.gguf", "speculative": "auto"},
        "t": {"path": "/a.gguf", "speculative": True}}})
    a, t = (cfgmod.resolve_model(m, cfg) for m in ("a", "t"))
    assert a.speculative and a.speculative_auto
    assert t.speculative and not t.speculative_auto
    assert a.load_signature() != t.load_signature()


@pytest.mark.parametrize("value,want", [("Auto", (True, True)),
                                        ("false", (False, False)),
                                        ("maybe", None)])
def test_a_quoted_speculative_word_reads_as_the_word(value, want):
    # YAML hands a quoted value over as a string: "false" is off, case does
    # not matter, and a word the key does not take is an error.
    raw = {"models": {"a": {"path": "/a.gguf", "speculative": value}}}
    if want is None:
        with pytest.raises(cfgmod.ConfigError, match="speculative"):
            cfgmod.build_config(raw)
        return
    a = cfgmod.resolve_model("a", cfgmod.build_config(raw))
    assert (a.speculative, a.speculative_auto) == want


def test_context_copy_key_parses_and_reaches_the_load_env():
    def resolved(value):
        raw = {"path": "/p.gguf", "speculative": True}
        if value is not None:
            raw["context_copy"] = value
        cfg = cfgmod.build_config({"models": {"m": raw}})
        assert cfg.models["m"].context_copy is value
        r = cfgmod.resolve_model("m", cfg)
        assert r.context_copy is value
        return cfgmod.env_for(r)["MLX_VLM_GGUF_CONTEXT_COPY"]

    assert resolved(None) == ""
    assert resolved(False) == "0"
    assert resolved(True) == "1"


def test_width_cap_parse_and_validate():
    def cap(value):
        cfg = cfgmod.build_config({
            "models": {"m": {"path": "/p.gguf", "speculative_width_cap": value}}})
        return cfg.models["m"].speculative_width_cap

    assert cap(None) is None
    assert cap(0) == 0
    assert cap(4) == 4
    for bad in (-1, True, "wide"):
        with pytest.raises(cfgmod.ConfigError):
            cap(bad)


def test_width_cap_is_load_affecting():
    """Stamped onto the drafter at load, so two ids differing only in the cap
    must not share a resident entry."""
    common = dict(path="/p", load={}, cache={}, system=None, speculative=True,
                  mmproj=None, draft_gguf=None, pin=False, ttl_s=None)
    a = cfgmod.ResolvedModel(id="a", sampling={}, speculative_width_cap=2,
                             **common)
    b = cfgmod.ResolvedModel(id="b", sampling={}, speculative_width_cap=4,
                             **common)
    c = cfgmod.ResolvedModel(id="c", sampling={}, speculative_width_cap=2,
                             **common)
    assert a.load_signature() != b.load_signature()
    assert a.load_signature() == c.load_signature()


def test_env_for_apc_cache_and_disk(tmp_path):
    r = cfgmod.ResolvedModel(
        id="x", path="/p", sampling={}, load={},
        cache={"enabled": True,
               "disk": {"path": "~/apc", "max_gb": 200, "workers": 2}},
        system=None, speculative=False, mmproj=None, draft_gguf=None,
        pin=False, ttl_s=None)
    env = cfgmod.env_for(r)
    assert env["APC_ENABLED"] == "1"             # bool -> 1/0
    assert env["APC_DISK_PATH"] == os.path.expanduser("~/apc")  # ~ expanded
    assert env["APC_DISK_MAX_GB"] == "200"
    assert env["APC_DISK_WORKERS"] == "2"


def test_env_for_disk_needs_path():
    """A disk block without a path doesn't enable the SSD tier (no disk env emitted)."""
    r = cfgmod.ResolvedModel(
        id="x", path="/p", sampling={}, load={},
        cache={"enabled": False, "disk": {"max_gb": 50}},
        system=None, speculative=False, mmproj=None, draft_gguf=None,
        pin=False, ttl_s=None)
    env = cfgmod.env_for(r)
    assert env["APC_ENABLED"] == "0"
    assert not any(k.startswith("APC_DISK") for k in env)


def _resolved(cache):
    return cfgmod.ResolvedModel(
        id="x", path="/p", sampling={}, load={}, cache=cache,
        system=None, speculative=False, mmproj=None, draft_gguf=None,
        pin=False, ttl_s=None)


def test_env_for_exact_entries_bumps_default_when_apc_on():
    """APC on but no explicit exact_entries -> gmlx raises mlx-vlm's default of 2."""
    env = cfgmod.env_for(_resolved({"enabled": True}))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "16"
    # A disk block with no path is no disk tier.
    env = cfgmod.env_for(_resolved({"enabled": True, "disk": {"max_gb": 50}}))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "16"


def test_env_for_exact_entries_default_with_a_disk_path():
    """With the SSD tier on (disk.path, or `disk: true` at the default
    path), 8 whole-prompt copies stay in memory; an explicit exact_entries
    still wins, and a model that turns the disk tier off keeps 16."""
    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "disk": {"path": "/ssd/apc"}}
    env = cfgmod.env_for(resolve_model("m-bare", build_config(doc)))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "8"

    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "disk": True}
    env = cfgmod.env_for(resolve_model("m-bare", build_config(doc)))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "8"

    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "exact_entries": 3,
                              "disk": {"path": "/ssd/apc"}}
    env = cfgmod.env_for(resolve_model("m-bare", build_config(doc)))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "3"

    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "disk": {"path": "/ssd/apc"}}
    doc["models"]["m-bare"]["overrides"] = {"cache": {"disk": False}}
    env = cfgmod.env_for(resolve_model("m-bare", build_config(doc)))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "16"


def test_env_for_exact_entries_explicit_wins():
    env = cfgmod.env_for(_resolved({"enabled": True, "exact_entries": 12}))
    assert env["APC_EXACT_CACHE_ENTRIES"] == "12"


def test_env_for_exact_entries_absent_when_apc_off():
    """No bump (and no var at all) unless APC is actually enabled."""
    assert "APC_EXACT_CACHE_ENTRIES" not in cfgmod.env_for(_resolved({}))
    assert "APC_EXACT_CACHE_ENTRIES" not in cfgmod.env_for(_resolved({"enabled": False}))


def test_server_cache_is_base_under_profiles():
    """server.cache is the lowest cache layer; a profile cache merges on top, with
    one-level nesting so a profile disk.max_gb doesn't wipe the server disk.path."""
    doc = _doc()
    doc["server"]["cache"] = {"enabled": True,
                              "disk": {"path": "/ssd/apc", "max_gb": 500}}
    doc["profiles"]["creative"]["cache"] = {"disk": {"max_gb": 100}}
    cfg = build_config(doc)
    r = resolve_model("m-named", cfg)            # creative
    assert r.cache["enabled"] is True            # from server base
    assert r.cache["disk"]["path"] == "/ssd/apc"  # server path preserved
    assert r.cache["disk"]["max_gb"] == 100      # profile override merged in


def test_cache_disk_boolean_shorthand():
    """`disk: true` enables the SSD tier at the default path; a per-model
    `disk: false` turns an inherited server-level disk tier off."""
    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "disk": True}
    env = cfgmod.env_for(resolve_model("m-bare", build_config(doc)))
    assert env["APC_DISK_PATH"] == os.path.expanduser(
        cfgmod.default_apc_disk_path())

    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "disk": {"path": "/ssd/apc"}}
    doc["models"]["m-bare"]["overrides"] = {"cache": {"disk": False}}
    env = cfgmod.env_for(resolve_model("m-bare", build_config(doc)))
    assert env["APC_ENABLED"] == "1"
    assert not any(k.startswith("APC_DISK") for k in env)


def test_cache_disk_bad_type_fails_fast():
    doc = _doc()
    doc["server"]["cache"] = {"enabled": True, "disk": "yes"}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "cache.disk" in str(e.value)


# validation: fail-fast on the config footguns
def test_extends_cycle_fails_fast():
    doc = _doc()
    doc["profiles"]["coder"]["extends"] = "creative"
    doc["profiles"]["creative"]["extends"] = "coder"   # coder <-> creative
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "cycle" in str(e.value)


def test_extends_self_cycle_fails_fast():
    doc = _doc()
    doc["profiles"]["base"]["extends"] = "base"
    with pytest.raises(ConfigError):
        build_config(doc)


def test_extends_unknown_target_fails_fast():
    doc = _doc()
    doc["profiles"]["coder"]["extends"] = "ghost"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "unknown profile" in str(e.value)


def test_model_references_unknown_profile_fails_fast():
    doc = _doc()
    doc["models"]["m-bad"] = {"path": "/abs/x.gguf", "profile": "ghost"}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "ghost" in str(e.value)


def test_rule_references_unknown_profile_fails_fast():
    doc = _doc()
    doc["rules"].append({"match": "*", "profile": "ghost"})
    with pytest.raises(ConfigError):
        build_config(doc)


def test_default_profile_references_unknown_fails_fast():
    doc = _doc()
    doc["server"]["defaults"]["profile"] = "ghost"
    with pytest.raises(ConfigError):
        build_config(doc)


def test_illegal_at_in_model_id_fails_fast():
    doc = _doc()
    doc["models"]["bad@id"] = {"path": "/abs/x.gguf"}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "@" in str(e.value)


def test_model_without_path_fails_fast():
    doc = _doc()
    doc["models"]["m-nopath"] = {"profile": "base"}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "path" in str(e.value)


def test_temp_accepted_as_temperature_alias(recwarn):
    # Every CLI flag says --temp, so configs get the same spelling; no warning.
    doc = _doc()
    doc["profiles"]["base"]["sampling"] = {"temp": 0.5}
    cfg = build_config(doc)
    assert cfg.profiles["base"].sampling == {"temperature": 0.5}
    assert not [w for w in recwarn.list if "temp" in str(w.message)]
    # Canonical key wins when both are present.
    doc["profiles"]["base"]["sampling"] = {"temp": 0.5, "temperature": 0.9}
    cfg = build_config(doc)
    assert cfg.profiles["base"].sampling == {"temperature": 0.9}


def test_temp_alias_in_model_overrides_and_tweaks():
    doc = _doc()
    doc["models"]["m-coder"]["overrides"] = {"sampling": {"temp": 0.3}}
    doc["models"]["m-coder"]["profiles"] = {"base": {"sampling": {"temp": 0.2}}}
    cfg = build_config(doc)
    assert cfg.models["m-coder"].overrides["sampling"] == {"temperature": 0.3}
    assert cfg.models["m-coder"].profiles["base"]["sampling"] \
        == {"temperature": 0.2}


def test_unknown_sampling_key_warns_not_fails():
    doc = _doc()
    doc["profiles"]["base"]["sampling"]["temprature"] = 0.5   # typo for temperature
    with pytest.warns(UserWarning) as w:
        cfg = build_config(doc)
    msgs = [str(x.message) for x in w]
    assert any("temprature" in m for m in msgs)               # names the bad key
    assert any("temperature" in m for m in msgs)              # lists the valid ones
    # warned, did NOT fail: the config still built and the valid keys are intact.
    # (the typo key is preserved verbatim in the dict but is inert downstream -
    # gen-args injection only sets attrs that already exist on the request.)
    assert cfg.profiles["base"].sampling["temperature"] == 0.7


# build_config / parsing shapes
def test_model_dirs_accepts_scalar_or_list():
    s = build_config({"server": {"model_dirs": "/one"},
                      "models": {"m": {"path": "/abs/x.gguf"}}})
    assert s.model_dirs == ["/one"]
    li = build_config({"server": {"model_dirs": ["/a", "/b"]},
                       "models": {"m": {"path": "/abs/x.gguf"}}})
    assert li.model_dirs == ["/a", "/b"]


def test_defaults_ttl_and_model():
    s = build_config({"server": {"defaults": {"model": "m", "ttl_s": 0}},
                      "models": {"m": {"path": "/abs/x.gguf"}}})
    assert s.defaults.model == "m"
    assert s.defaults.ttl_s == 0                  # null/0 honored (never auto-unload)


def test_defaults_preload_list_and_all():
    doc = _doc()
    doc["server"]["defaults"]["preload"] = ["m-coder", "m-bare"]
    assert build_config(doc).defaults.preload == ["m-coder", "m-bare"]
    doc["server"]["defaults"]["preload"] = "all"
    assert build_config(doc).defaults.preload == "all"
    assert build_config(_doc()).defaults.preload is None


def test_defaults_preload_unknown_id_raises():
    doc = _doc()
    doc["server"]["defaults"]["preload"] = ["m-coder", "no-such"]
    with pytest.raises(ConfigError, match="no-such"):
        build_config(doc)


def test_defaults_preload_bad_shape_raises():
    doc = _doc()
    doc["server"]["defaults"]["preload"] = "m-coder"   # bare id: must be a list
    with pytest.raises(ConfigError, match="preload"):
        build_config(doc)


def test_empty_doc_yields_defaults():
    s = build_config({})
    assert s.host == "127.0.0.1" and s.port == 8080
    assert s.models == {} and s.profiles == {}
    assert s.defaults.ttl_s == 900.0


def test_discover_spec_defaults():
    s = build_config({"discover": [{"dir": "/d"}]})
    spec = s.discover[0]
    assert spec.dir == "/d"
    assert spec.recursive is False
    assert spec.pair_mmproj is True
    assert spec.speculative == "auto"


@pytest.mark.parametrize("value,want", [("Auto", "auto"), ("off", False),
                                        ("maybe", None)])
def test_a_discover_block_reads_speculative_as_a_model_entry_does(value,
                                                                  want):
    raw = {"discover": [{"dir": "/d", "speculative": value}]}
    if want is None:
        with pytest.raises(ConfigError, match="speculative"):
            build_config(raw)
        return
    assert build_config(raw).discover[0].speculative == want


# load_config - file IO + error surfaces
def test_load_config_roundtrip(tmp_path):
    import yaml
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(_doc()))
    cfg = cfgmod.load_config(p)
    assert set(cfg.models) == {"m-coder", "m-named", "m-ov", "m-bare"}
    assert cfg.defaults.profile == "base"


def test_token_queue_timeout_parsed_and_defaults_none():
    assert build_config({}).token_queue_timeout_s is None        # absent => None
    assert build_config({"server": {"token_queue_timeout_s": 1800}}
                        ).token_queue_timeout_s == 1800.0         # coerced to float
    assert build_config({"server": {"token_queue_timeout_s": 0}}
                        ).token_queue_timeout_s == 0.0            # 0 => waits forever


def test_prefill_step_size_parsed_and_defaults_none():
    assert build_config({}).prefill_step_size is None            # absent => None
    assert build_config({"server": {"prefill_step_size": "512"}}
                        ).prefill_step_size == 512               # coerced to int
    with pytest.raises(ConfigError):
        build_config({"server": {"prefill_step_size": "lots"}})


def test_decode_prefill_ratio_parsed_and_defaults_none():
    assert build_config({}).decode_prefill_ratio is None         # absent => None
    assert build_config({"server": {"decode_prefill_ratio": "1.5"}}
                        ).decode_prefill_ratio == 1.5            # coerced to float
    assert build_config({"server": {"decode_prefill_ratio": 0}}
                        ).decode_prefill_ratio == 0.0            # 0 => stock sched
    assert build_config({"server": {"decode_prefill_ratio": "auto"}}
                        ).decode_prefill_ratio == "auto"
    assert build_config({"server": {"decode_prefill_ratio": " AUTO "}}
                        ).decode_prefill_ratio == "auto"         # case/space
    with pytest.raises(ConfigError):
        build_config({"server": {"decode_prefill_ratio": "fast"}})


def test_load_config_missing_file_raises():
    with pytest.raises(ConfigError) as e:
        cfgmod.load_config("/no/such/config.yaml")
    assert "not found" in str(e.value)


def test_load_config_malformed_yaml_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("server: {host: 127.0.0.1\nmodels: [oops")   # unbalanced
    with pytest.raises(ConfigError) as e:
        cfgmod.load_config(p)
    assert "malformed YAML" in str(e.value)


def test_load_config_non_mapping_root_raises(tmp_path):
    p = tmp_path / "list.yaml"
    p.write_text("- a\n- b\n")
    with pytest.raises(ConfigError) as e:
        cfgmod.load_config(p)
    assert "mapping" in str(e.value)


def test_default_config_paths_order():
    paths = cfgmod.default_config_paths()
    assert paths[0].name == "gmlx.yaml"      # project-local searched first
    # init writes the XDG-style config, which is also in the search order.
    write = cfgmod.default_config_write_path()
    assert ".config/gmlx" in str(write) and write.name == "gmlx.yaml"
    assert write in paths


# typo surfacing: a misspelled key in a STRUCTURAL namespace we fully own (top
# level, server, defaults, models, profiles, rules, discover, overrides) RAISES
# ConfigError naming the bad key + listing the valid ones - never a silent drop
# (`pinned:` for `pin:` would quietly leave a model unpinned). Open-ended passthrough
# namespaces (sampling, load, cache) only warn; covered separately.
def _warn_msgs(doc):
    """build_config(doc), returning the list of warning messages emitted."""
    with pytest.warns(UserWarning) as w:
        build_config(doc)
    return [str(x.message) for x in w]


def _err_msg(doc):
    """build_config(doc) expecting a ConfigError; return its message text."""
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    return str(e.value)


def _assert_helpful(msgs, *, names, lists):
    """At least one message names the typo AND surfaces a valid key for the fix."""
    joined = "\n".join(msgs)
    for n in names:
        assert n in joined, f"{n!r} not surfaced in: {joined!r}"
    for v in lists:
        assert v in joined, f"valid key {v!r} not listed in: {joined!r}"


def test_typo_top_level_key_errors():
    # `model:` (singular) instead of `models:` would silently serve zero models.
    msg = _err_msg({"server": {}, "model": {"q": {"path": "/a.gguf"}}})
    _assert_helpful([msg], names=["model"], lists=["models"])


def test_typo_server_key_errors():
    msg = _err_msg({"server": {"prot": 9000},                    # typo for port
                    "models": {"q": {"path": "/a.gguf"}}})
    _assert_helpful([msg], names=["prot"], lists=["port"])


def test_typo_defaults_key_errors():
    msg = _err_msg({"server": {"defaults": {"modol": "q"}},      # typo for model
                    "models": {"q": {"path": "/a.gguf"}}})
    _assert_helpful([msg], names=["modol"], lists=["model"])


def test_typo_model_key_errors():
    # `pinned:`/`speculatve:` would quietly leave the model unpinned / non-spec -
    # now a hard error, not a silent drop.
    doc = _doc()
    doc["models"]["m-bare"]["pinned"] = True            # typo for pin
    msg = _err_msg(doc)
    _assert_helpful([msg], names=["pinned", "m-bare"], lists=["pin"])


def test_typo_profile_key_errors():
    doc = _doc()
    doc["profiles"]["base"]["samping"] = {"temperature": 0.1}    # typo for sampling
    msg = _err_msg(doc)
    _assert_helpful([msg], names=["samping", "base"], lists=["sampling"])


def test_typo_load_param_warns():
    doc = _doc()
    doc["profiles"]["coder"]["load"]["kv_bts"] = 8              # typo for kv_bits
    msgs = _warn_msgs(doc)
    _assert_helpful(msgs, names=["kv_bts"], lists=["kv_bits"])


def test_typo_cache_and_disk_keys_warn():
    doc = _doc()
    doc["server"]["cache"] = {"enabeld": True,                  # typo for enabled
                              "disk": {"maxgb": 50}}            # typo for max_gb
    msgs = _warn_msgs(doc)
    _assert_helpful(msgs, names=["enabeld", "maxgb"],
                    lists=["enabled", "max_gb"])


def test_typo_overrides_sampling_warns():
    doc = _doc()
    doc["models"]["m-ov"]["overrides"]["sampling"]["top_pp"] = 0.9   # typo for top_p
    msgs = _warn_msgs(doc)
    _assert_helpful(msgs, names=["top_pp", "m-ov"], lists=["top_p"])


def test_typo_rule_key_warns():
    doc = _doc()
    doc["rules"].append({"match": "x-*", "profle": "base"})     # typo + no `profile`
    # missing `profile` is structural -> raises, helpfully.
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "match" in str(e.value) and "profile" in str(e.value)


def test_typo_rule_extra_key_errors():
    doc = _doc()
    doc["rules"].append({"match": "x-*", "profile": "base", "weight": 2})
    msg = _err_msg(doc)
    _assert_helpful([msg], names=["weight"], lists=["match"])


def test_typo_discover_key_errors():
    doc = _doc()
    doc["discover"] = [{"dir": "/d", "recursiv": True}]         # typo for recursive
    msg = _err_msg(doc)
    _assert_helpful([msg], names=["recursiv"], lists=["recursive"])


def test_clean_config_emits_no_warnings(recwarn):
    """The canonical _doc() is fully valid -> not a single spurious typo warning
    (guards against the key sets drifting out of sync with the parsers)."""
    build_config(_doc())
    spurious = [w for w in recwarn.list if "unknown key" in str(w.message)]
    assert spurious == [], [str(w.message) for w in spurious]


# structural errors carry the valid options (the "helpful" half of fail-fast)
def test_unknown_profile_reference_lists_known():
    doc = _doc()
    doc["models"]["m-bad"] = {"path": "/abs/x.gguf", "profile": "ghost"}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    m = str(e.value)
    assert "ghost" in m and "base" in m and "coder" in m       # names + lists valid


def test_extends_unknown_target_lists_known():
    doc = _doc()
    doc["profiles"]["coder"]["extends"] = "ghost"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    m = str(e.value)
    assert "ghost" in m and "creative" in m                    # lists a valid profile


def test_missing_path_names_keys_present():
    doc = _doc()
    doc["models"]["m-nopath"] = {"profile": "base", "pin": True}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    m = str(e.value)
    assert "path" in m and "profile" in m                      # shows what WAS given


# aliases: name -> id | id@profile (a friendly name / profile preset)
def _alias_doc():
    doc = _doc()
    doc["aliases"] = {
        "big": "m-named",                  # bare rename
        "coder": "m-named@coder",          # profile preset
    }
    return doc


def test_aliases_parsed():
    cfg = build_config(_alias_doc())
    assert cfg.aliases == {"big": "m-named", "coder": "m-named@coder"}


def test_alias_name_with_at_fails():
    doc = _alias_doc()
    doc["aliases"]["bad@name"] = "m-named"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "@" in str(e.value)


def test_alias_colliding_with_model_id_fails():
    doc = _alias_doc()
    doc["aliases"]["m-bare"] = "m-named"   # m-bare is already a model id
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "collides" in str(e.value)


def test_alias_unknown_target_model_lists_known():
    doc = _alias_doc()
    doc["aliases"]["ghost"] = "no-such-model"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    m = str(e.value)
    assert "no-such-model" in m and "m-named" in m             # names + lists valid


def test_alias_unknown_target_profile_lists_known():
    doc = _alias_doc()
    doc["aliases"]["bad"] = "m-named@ghost"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    m = str(e.value)
    assert "ghost" in m and "coder" in m


def test_default_model_must_exist():
    doc = _doc()
    doc["server"]["defaults"]["model"] = "no-such-model"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "no-such-model" in str(e.value)


def test_systemone_defaults():
    so = build_config(_doc()).systemone
    assert (so.model, so.canvas, so.constrained, so.max_questions,
            so.max_samples) == (None, 64, True, 64, 32)
    assert so.request_defaults() == {"think": 0, "think_threshold": 0.8,
                                     "think_budget": 64}


def test_systemone_think_settings():
    doc = _alias_doc()
    doc["server"]["systemone"] = {"think": "auto", "think_threshold": "0.7",
                                  "think_budget": 96}
    so = build_config(doc).systemone
    assert so.request_defaults() == {"think": "auto", "think_threshold": 0.7,
                                     "think_budget": 96}
    doc["server"]["systemone"] = {"think": 32}
    assert build_config(doc).systemone.think == 32


@pytest.mark.parametrize("model", ["m-named", "big", "coder", "m-named@coder"])
def test_systemone_model_accepts_an_id_or_alias(model):
    doc = _alias_doc()
    doc["server"]["systemone"] = {"model": model, "canvas": 128,
                                  "constrained": False, "max_samples": 8}
    so = build_config(doc).systemone
    assert (so.model, so.canvas, so.constrained, so.max_samples) == \
        (model, 128, False, 8)


@pytest.mark.parametrize("section,needle", [
    ({"model": "m-nmaed"}, "m-nmaed"),
    ({"model": "m-named@ghost"}, "ghost"),
    ({"canvas": 50}, "canvas"),
    ({"canvas": 0}, "canvas"),
    ({"max_samples": 0}, "max_samples"),
    ({"max_questions": "many"}, "max_questions"),
    ({"model": 3}, "model"),
    ({"bogus": 1}, "bogus"),
    ({"think": "sometimes"}, "think"),
    ({"think": 5000}, "think"),
    ({"think_threshold": 0}, "think_threshold"),
    ({"think_threshold": 2}, "think_threshold"),
    ({"think_budget": 0}, "think_budget"),
])
def test_systemone_rejects_bad_settings(section, needle):
    doc = _alias_doc()
    doc["server"]["systemone"] = section
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert needle in str(e.value)


def test_split_address_helper():
    profiles = {"coder", "creative"}
    assert cfgmod.split_address("m-named", profiles) == ("m-named", None)
    assert cfgmod.split_address("m-named@coder", profiles) == ("m-named", "coder")
    # unknown tail -> not split (hf org/model@rev safety)
    assert cfgmod.split_address("org/model@rev", profiles) == ("org/model@rev", None)


def test_server_api_key_parses():
    cfg = build_config({"server": {"api_key": "sk-local-123"}})
    assert cfg.api_key == "sk-local-123"


def test_server_api_key_defaults_off():
    cfg = build_config({})
    assert cfg.api_key is None


def test_server_no_auth_parses():
    cfg = build_config({"server": {"no_auth": True}})
    assert cfg.no_auth is True
    assert build_config({}).no_auth is False


# YAML type robustness: numeric coercion + non-mapping entries
def test_numeric_server_keys_coerced_from_strings():
    # YAML often arrives with quoted numbers; `budget_gb: "12"` must become 12.0,
    # not a string that "12" * 1024**3 repeats downstream.
    cfg = build_config({"server": {"port": "8081", "budget_gb": "12",
                                   "max_models": "3",
                                   "defaults": {"ttl_s": "60"}}})
    assert cfg.port == 8081
    assert cfg.budget_gb == 12.0
    assert cfg.max_models == 3
    assert cfg.defaults.ttl_s == 60.0


@pytest.mark.parametrize("key,val", [
    ("port", "eighty"),
    ("budget_gb", "lots"),
    ("max_models", "many"),
    ("port", True),            # bool is an int subclass; still a typo
])
def test_bad_numeric_server_key_names_key_and_value(key, val):
    with pytest.raises(ConfigError) as e:
        build_config({"server": {key: val}})
    msg = str(e.value)
    assert f"server.{key}" in msg and repr(val) in msg


def test_bad_defaults_ttl_names_key_and_value():
    with pytest.raises(ConfigError) as e:
        build_config({"server": {"defaults": {"ttl_s": "soon"}}})
    msg = str(e.value)
    assert "defaults.ttl_s" in msg and "'soon'" in msg


def test_model_entry_must_be_mapping():
    # `models: {foo: /path.gguf}` makes raw a str; must raise, not TypeError.
    doc = _doc()
    doc["models"]["m-bad"] = "/abs/x.gguf"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    msg = str(e.value)
    assert "m-bad" in msg and "mapping" in msg and "path" in msg


def test_profile_entry_must_be_mapping():
    # `profiles: {fast: greedy}` makes raw a str; must raise, not AttributeError.
    doc = _doc()
    doc["profiles"]["fast"] = "greedy"
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    msg = str(e.value)
    assert "fast" in msg and "mapping" in msg


# Built-in family profiles (profiles.py): the family base layer, @intent
# addressing, shadowing, per-model tweaks, and the kill switch.
def _fam_doc():
    """Two models: one pinned to the gemma family, one family-less (-> generic
    default base). No defaults.profile, so the family base is the only layer."""
    return {
        "server": {"model_dirs": ["/models"]},
        "models": {
            "g": {"path": "/abs/g.gguf", "family": "gemma"},
            "u": {"path": "/abs/u.gguf"},
        },
    }


def test_family_base_is_lowest_layer():
    cfg = build_config(_fam_doc())
    rm = resolve_model("g", cfg)
    assert rm.sampling["temperature"] == 1.0
    assert rm.sampling["top_k"] == 64
    assert rm.family == "gemma"


def test_unknown_family_gets_generic_base():
    cfg = build_config(_fam_doc())
    rm = resolve_model("u", cfg)
    assert rm.sampling == {"temperature": 0.7, "top_p": 0.95}
    assert rm.family is None


def test_defaults_profile_beats_family_base():
    doc = _fam_doc()
    doc["server"]["defaults"] = {"profile": "mine"}
    doc["profiles"] = {"mine": {"sampling": {"temperature": 0.5}}}
    cfg = build_config(doc)
    rm = resolve_model("g", cfg)
    assert rm.sampling["temperature"] == 0.5     # user layer wins
    assert rm.sampling["top_k"] == 64            # base fills unset keys


def test_builtin_intent_addressable():
    cfg = build_config(_fam_doc())
    rm = resolve_model("g", cfg, request_profile="coding")
    # Gemma defines no coding delta on purpose -> base values.
    assert rm.sampling["temperature"] == 1.0
    doc = _fam_doc()
    doc["models"]["q"] = {"path": "/abs/q.gguf", "family": "qwen3.6"}
    rm = resolve_model("q", build_config(doc), request_profile="coding")
    assert rm.sampling["temperature"] == 0.6
    assert rm.sampling["top_p"] == 0.95


def test_builtin_intent_chat_template_kwargs():
    doc = _fam_doc()
    doc["models"]["o"] = {"path": "/abs/o.gguf", "family": "gpt-oss"}
    rm = resolve_model("o", build_config(doc), request_profile="reasoning-high")
    assert rm.chat_template_kwargs == {"reasoning_effort": "high"}
    assert rm.sampling["top_p"] == 1.0


def test_user_profile_shadows_builtin():
    doc = _fam_doc()
    doc["profiles"] = {"coding": {"sampling": {"temperature": 0.11}}}
    cfg = build_config(doc)
    rm = resolve_model("g", cfg, request_profile="coding")
    assert rm.sampling["temperature"] == 0.11


def test_user_profile_extends_builtin():
    doc = _fam_doc()
    doc["models"]["q"] = {"path": "/abs/q.gguf", "family": "qwen3.6"}
    doc["profiles"] = {"my-coding": {"extends": "coding",
                                     "sampling": {"min_p": 0.02}}}
    cfg = build_config(doc)
    rm = resolve_model("q", cfg, request_profile="my-coding")
    assert rm.sampling["temperature"] == 0.6     # inherited from builtin coding
    assert rm.sampling["min_p"] == 0.02          # leaf wins


def test_per_model_profiles_tweak():
    doc = _fam_doc()
    doc["models"]["q"] = {
        "path": "/abs/q.gguf", "family": "qwen3.6",
        "profiles": {"coding": {"sampling": {"temperature": 0.4}}},
    }
    cfg = build_config(doc)
    assert resolve_model("q", cfg, request_profile="coding").sampling["temperature"] == 0.4
    # The tweak applies only when that profile is selected.
    assert resolve_model("q", cfg).sampling["temperature"] == 1.0


def test_per_model_tweak_below_overrides():
    doc = _fam_doc()
    doc["models"]["q"] = {
        "path": "/abs/q.gguf", "family": "qwen3.6",
        "profiles": {"coding": {"sampling": {"temperature": 0.4}}},
        "overrides": {"sampling": {"temperature": 0.9}},
    }
    cfg = build_config(doc)
    assert resolve_model("q", cfg, request_profile="coding").sampling["temperature"] == 0.9


def test_per_model_tweak_unknown_name_raises():
    doc = _fam_doc()
    doc["models"]["g"]["profiles"] = {"no-such": {"sampling": {"temperature": 1}}}
    with pytest.raises(ConfigError) as e:
        build_config(doc)
    assert "no-such" in str(e.value)


def test_unknown_family_warns_not_raises():
    doc = _fam_doc()
    doc["models"]["g"]["family"] = "martian"
    with pytest.warns(UserWarning, match="martian"):
        cfg = build_config(doc)
    # Unknown family degrades to the generic base.
    assert resolve_model("g", cfg).sampling["temperature"] == 0.7


def test_family_defaults_kill_switch():
    doc = _fam_doc()
    doc["server"]["family_defaults"] = False
    cfg = build_config(doc)
    rm = resolve_model("g", cfg)
    assert rm.sampling == {}                     # no base layer
    with pytest.raises(ConfigError):
        resolve_model("g", cfg, request_profile="coding")   # intents gone


def test_stochastic_mtp_key():
    doc = _doc()
    assert build_config(doc).stochastic_mtp is None
    doc["server"]["stochastic_mtp"] = False
    assert build_config(doc).stochastic_mtp is False


def test_typical_accept_server_and_model_keys():
    doc = _doc()
    cfg = build_config(doc)
    assert cfg.typical_accept is None
    rm_none = resolve_model("m-bare", cfg)
    assert rm_none.typical_accept is None
    assert cfgmod.env_for(rm_none)["MLX_VLM_GGUF_TYPICAL_ACCEPT"] == ""

    doc["server"]["typical_accept"] = 0.15
    doc["models"]["m-bare"]["typical_accept"] = 0.08
    cfg2 = build_config(doc)
    assert cfg2.typical_accept == 0.15
    rm_on = resolve_model("m-bare", cfg2)
    assert rm_on.typical_accept == 0.08
    assert cfgmod.env_for(rm_on)["MLX_VLM_GGUF_TYPICAL_ACCEPT"] == "0.08"
    assert rm_on.load_signature() != rm_none.load_signature()

    # Explicit 0.0 opts a single model out of server.typical_accept.
    doc["models"]["m-bare"]["typical_accept"] = 0
    rm_off = resolve_model("m-bare", build_config(doc))
    assert rm_off.typical_accept == 0.0
    assert cfgmod.env_for(rm_off)["MLX_VLM_GGUF_TYPICAL_ACCEPT"] == "0.0"

    for bad in (True, False, -0.1, 1.5, float("nan"), float("inf"), "nope"):
        bad_srv = _doc()
        bad_srv["server"]["typical_accept"] = bad
        with pytest.raises(ConfigError):
            build_config(bad_srv)
        bad_mod = _doc()
        bad_mod["models"]["m-bare"]["typical_accept"] = bad
        with pytest.raises(ConfigError):
            build_config(bad_mod)


def test_gpu_keepwarm_key():
    doc = _doc()
    assert build_config(doc).gpu_keepwarm is None      # unset: the feeder default
    doc["server"]["gpu_keepwarm"] = True
    assert build_config(doc).gpu_keepwarm is True
    doc["server"]["gpu_keepwarm"] = False
    assert build_config(doc).gpu_keepwarm is False     # an off switch, not unset


def test_kill_switch_rejects_intent_refs():
    doc = _fam_doc()
    doc["server"]["family_defaults"] = False
    doc["models"]["g"]["profile"] = "coding"
    with pytest.raises(ConfigError):
        build_config(doc)


def test_model_profile_may_name_builtin():
    doc = _fam_doc()
    doc["models"]["q"] = {"path": "/abs/q.gguf", "family": "qwen3.6",
                          "profile": "instruct"}
    cfg = build_config(doc)
    rm = resolve_model("q", cfg)
    assert rm.sampling["presence_penalty"] == 1.5
    assert rm.chat_template_kwargs == {"enable_thinking": False}


def test_alias_may_bake_builtin_intent():
    doc = _fam_doc()
    doc["aliases"] = {"fastcode": "g@coding"}
    cfg = build_config(doc)                      # validates without raising
    rm = cfgmod.resolve_cli_model("fastcode", cfg)
    assert rm.id == "g" and rm.profile_name == "coding"


def test_cli_model_at_intent():
    cfg = build_config(_fam_doc())
    rm = cfgmod.resolve_cli_model("g@creative", cfg)
    assert rm.profile_name == "creative"
    with pytest.raises(ConfigError, match="no-such"):
        cfgmod.resolve_cli_model("g@no-such", cfg)


# talk: block (the gmlx talk client config)
def test_talk_defaults_when_absent():
    cfg = build_config(_doc())
    t = cfg.talk
    assert t.mode == "wake" and t.wake_word == "hey assistant"
    assert t.voice is None and t.model is None and t.brain == "chat"
    assert t.vad.silence_ms == 550.0 and t.vad.pre_roll_ms == 400.0
    assert t.chime is True and t.max_tokens is None   # unset = until EOS


def test_talk_vad_must_be_a_mapping():
    """A scalar `vad:` used to escape as AttributeError/TypeError, past every
    `except ConfigError` handler in serve/doctor/menubar."""
    doc = _doc()
    doc["talk"] = {"vad": 0.5}
    with pytest.raises(ConfigError, match="talk.vad"):
        build_config(doc)


def test_talk_system_and_wake_defaults():
    from gmlx.config import DEFAULT_TALK_SYSTEM

    t = build_config(_doc()).talk
    assert t.system == DEFAULT_TALK_SYSTEM          # absent -> speakable default
    assert t.wake_threshold == 0.3

    doc = _doc()
    doc["talk"] = {"system": ""}                    # explicit opt-out
    assert build_config(doc).talk.system is None

    doc = _doc()
    doc["talk"] = {"system": "You are terse."}
    assert build_config(doc).talk.system == "You are terse."


def test_talk_block_parses_all_fields():
    doc = _doc()
    doc["talk"] = {
        "model": "m-bare@creative", "voice": "am_adam", "speed": 1.2,
        "system": "You are terse.", "language": "en", "max_tokens": 256,
        "mode": "vad", "wake_word": "hey gadget", "wake_threshold": 0.7,
        "vad": {"threshold": 0.5, "silence_ms": 700, "min_speech_ms": 250,
                "pre_roll_ms": 300},
        "input_device": "MacBook Pro Microphone", "output_device": 3,
        "chime": False,
    }
    t = build_config(doc).talk
    assert t.model == "m-bare@creative" and t.voice == "am_adam"
    assert t.speed == 1.2 and t.max_tokens == 256 and t.mode == "vad"
    assert t.wake_word == "hey gadget" and t.wake_threshold == 0.7
    assert t.vad.threshold == 0.5 and t.vad.silence_ms == 700.0
    assert t.vad.min_speech_ms == 250.0 and t.vad.pre_roll_ms == 300.0
    assert t.input_device == "MacBook Pro Microphone"
    assert t.output_device == "3"            # normalized to str
    assert t.chime is False


def test_talk_unknown_key_is_hard_error():
    doc = _doc()
    doc["talk"] = {"voices": "af_heart"}     # typo for voice
    with pytest.raises(ConfigError, match="voices"):
        build_config(doc)


def test_talk_vad_unknown_key_is_hard_error():
    doc = _doc()
    doc["talk"] = {"vad": {"silence": 700}}  # typo for silence_ms
    with pytest.raises(ConfigError, match="silence"):
        build_config(doc)


def test_talk_bad_mode_and_brain_raise():
    doc = _doc()
    doc["talk"] = {"mode": "telepathy"}
    with pytest.raises(ConfigError, match="telepathy"):
        build_config(doc)
    doc["talk"] = {"brain": "psychic"}       # not chat | agent
    with pytest.raises(ConfigError, match="psychic"):
        build_config(doc)


def test_talk_push_to_talk_modifier():
    assert build_config(_doc()).talk.push_to_talk_modifier == "globe"
    doc = _doc()
    doc["talk"] = {"push_to_talk_modifier": "Right-Command"}   # normalized
    assert build_config(doc).talk.push_to_talk_modifier == "right-command"
    doc["talk"] = {"push_to_talk_modifier": "hyper"}
    with pytest.raises(ConfigError, match="hyper"):
        build_config(doc)


def test_talk_numeric_coercion_and_errors():
    doc = _doc()
    doc["talk"] = {"speed": "1.5", "max_tokens": "300",
                   "vad": {"silence_ms": "600"}}
    t = build_config(doc).talk
    assert t.speed == 1.5 and t.max_tokens == 300
    assert t.vad.silence_ms == 600.0
    doc["talk"] = {"speed": "fast"}
    with pytest.raises(ConfigError, match="talk.speed"):
        build_config(doc)
    doc["talk"] = {"speed": 0.1}
    with pytest.raises(ConfigError, match="talk.speed"):
        build_config(doc)


def test_talk_non_mapping_raises():
    doc = _doc()
    doc["talk"] = "wake"
    with pytest.raises(ConfigError, match="talk must be a mapping"):
        build_config(doc)


# assistant (built-in tool-loop assistant: tools + memory)
def test_assistant_defaults_when_absent():
    cfg = build_config(_doc())
    a = cfg.assistant
    assert cfg.talk.brain == "chat"
    assert a.max_tool_rounds == 8 and a.tool_timeout_s == 60.0
    assert a.mcp == []
    assert a.memory.enabled is True and a.memory.top_k == 4
    assert a.memory.extract is True
    assert a.memory.ttl_days is None
    assert a.memory.max_items == 20000
    assert cfg.talk.assistant is a          # one shared settings object
    assert cfg.assistants == {}
    assert cfg.assistant_allow_remote is False


def test_assistant_block_parses():
    doc = _doc()
    doc["talk"] = {"brain": "assistant"}
    doc["assistant"] = {
        "max_tool_rounds": 4, "tool_timeout_s": 30,
        "mcp": [
            {"name": "files",
             "command": ["npx", "@modelcontextprotocol/server-filesystem",
                         "~/notes"],
             "env": {"DEBUG": 1}},
            {"name": "web", "url": "http://127.0.0.1:8931/mcp"},
        ],
        "memory": {"enabled": True, "path": "~/talk-mem", "top_k": 6,
                   "extract": False, "ttl_days": 90, "max_items": 5000},
    }
    cfg = build_config(doc)
    a = cfg.assistant
    assert cfg.talk.brain == "assistant"
    assert a.max_tool_rounds == 4 and a.tool_timeout_s == 30.0
    assert [s.name for s in a.mcp] == ["files", "web"]
    assert a.mcp[0].command[0] == "npx" and a.mcp[0].url is None
    assert a.mcp[0].env == {"DEBUG": "1"}    # values normalized to str
    assert a.mcp[1].url == "http://127.0.0.1:8931/mcp" and a.mcp[1].command == []
    assert a.memory.path == "~/talk-mem" and a.memory.top_k == 6
    assert a.memory.extract is False and a.memory.ttl_days == 90.0
    assert a.memory.max_items == 5000


def test_talk_agent_key_moved_error():
    doc = _doc()
    doc["talk"] = {"agent": {"max_tool_rounds": 4}}
    with pytest.raises(ConfigError, match=r"talk\.agent has moved"):
        build_config(doc)


def test_talk_brain_agent_is_invalid():
    doc = _doc()
    doc["talk"] = {"brain": "agent"}
    with pytest.raises(ConfigError, match="chat/assistant"):
        build_config(doc)


def test_assistant_mcp_command_string_is_split():
    doc = _doc()
    doc["assistant"] = {"mcp": [
        {"name": "files", "command": "npx mcp-server-filesystem '/my notes'"},
    ]}
    s = build_config(doc).assistant.mcp[0]
    assert s.command == ["npx", "mcp-server-filesystem", "/my notes"]


@pytest.mark.parametrize("entry,match", [
    ({"command": ["x"]}, "name"),                          # missing name
    ({"name": "a"}, "exactly one"),                        # neither transport
    ({"name": "a", "command": ["x"], "url": "http://y"}, "exactly one"),
    ({"name": "a", "commandz": ["x"]}, "commandz"),        # typo'd key
])
def test_assistant_mcp_entry_errors(entry, match):
    doc = _doc()
    doc["assistant"] = {"mcp": [entry]}
    with pytest.raises(ConfigError, match=match):
        build_config(doc)


def test_assistant_duplicate_mcp_name_raises():
    doc = _doc()
    doc["assistant"] = {"mcp": [
        {"name": "a", "command": ["x"]}, {"name": "a", "url": "http://y"},
    ]}
    with pytest.raises(ConfigError, match="duplicate"):
        build_config(doc)


def test_assistant_bounds_and_unknown_keys():
    doc = _doc()
    doc["assistant"] = {"max_tool_rounds": 0}
    with pytest.raises(ConfigError, match="must be >= 1"):
        build_config(doc)
    doc["assistant"] = {"memory": {"topk": 2}}             # typo for top_k
    with pytest.raises(ConfigError, match="topk"):
        build_config(doc)
    doc["assistant"] = {"memory": {"ttl_days": 0}}
    with pytest.raises(ConfigError, match="ttl_days"):
        build_config(doc)
    doc["assistant"] = {"memory": {"max_items": 0}}
    with pytest.raises(ConfigError, match="max_items"):
        build_config(doc)


# server.assistants (served assistant aliases)
def test_assistants_parse_and_scoping():
    doc = _doc()
    doc["server"]["assistants"] = {
        "helper": {"model": "m-bare"},                         # inherits mcp
        "scoped": {"model": "m-named", "memory": True,
                   "mcp": [{"name": "w", "url": "http://127.0.0.1:1/mcp"}]},
        "locked": {"model": "m-bare", "mcp": []},              # zero tools
    }
    cfg = build_config(doc)
    assert set(cfg.assistants) == {"helper", "scoped", "locked"}
    h, s, lk = (cfg.assistants[k] for k in ("helper", "scoped", "locked"))
    assert h.model == "m-bare" and h.memory is False and h.mcp is None
    assert s.memory is True and [m.name for m in s.mcp] == ["w"]
    assert lk.mcp == []                      # scoped-to-nothing, not inherit


def test_assistant_alias_requires_model():
    doc = _doc()
    doc["server"]["assistants"] = {"helper": {"memory": True}}
    with pytest.raises(ConfigError, match="`model` is required"):
        build_config(doc)


def test_assistant_alias_unknown_model():
    doc = _doc()
    doc["server"]["assistants"] = {"helper": {"model": "nope"}}
    with pytest.raises(ConfigError, match="unknown model 'nope'"):
        build_config(doc)


def test_assistant_alias_collisions():
    doc = _doc()
    doc["server"]["assistants"] = {"m-bare": {"model": "m-named"}}
    with pytest.raises(ConfigError, match="collides with a model id"):
        build_config(doc)
    doc = _doc()
    doc["aliases"] = {"fast": "m-bare"}
    doc["server"]["assistants"] = {"fast": {"model": "m-named"}}
    with pytest.raises(ConfigError, match="collides with an alias name"):
        build_config(doc)
    doc = _doc()
    doc["server"]["assistants"] = {"help@er": {"model": "m-bare"}}
    with pytest.raises(ConfigError, match="must not contain '@'"):
        build_config(doc)


def test_assistants_refuse_non_loopback_bind():
    doc = _doc()
    doc["server"]["host"] = "0.0.0.0"
    doc["server"]["assistants"] = {"helper": {"model": "m-bare", "mcp": []}}
    with pytest.raises(ConfigError, match="beyond localhost"):
        build_config(doc)
    doc["server"]["assistant_allow_remote"] = True
    cfg = build_config(doc)                  # explicit opt-in starts
    assert cfg.assistant_allow_remote is True


def test_assistant_fail_closed_tool_scope():
    # allow_remote + an unscoped alias + real local tools = refuse: the alias
    # would hand the full local tool list to remote callers.
    doc = _doc()
    doc["server"]["host"] = "0.0.0.0"
    doc["server"]["assistant_allow_remote"] = True
    doc["assistant"] = {"mcp": [{"name": "fs", "command": ["srv"]}]}
    doc["server"]["assistants"] = {"helper": {"model": "m-bare"}}
    with pytest.raises(ConfigError, match="would inherit 1 local tool"):
        build_config(doc)
    # An explicit per-alias list (even []) is a deliberate scope: passes.
    doc["server"]["assistants"] = {"helper": {"model": "m-bare", "mcp": []}}
    build_config(doc)
    # No shared tools to leak: passes even unscoped.
    doc["assistant"] = {}
    doc["server"]["assistants"] = {"helper": {"model": "m-bare"}}
    build_config(doc)


def test_edit_config_yaml_preserves_comments(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "# top note\n"
        "server:\n"
        "  model_dirs:\n"
        "    - ~/models          # my library\n"
        "models:\n"
        "  keep-me:\n"
        "    path: keep.gguf     # hand-tuned\n"
        "  drop-me:\n"
        "    path: drop.gguf\n")
    cfgmod.edit_config_yaml(str(p), lambda doc: doc["models"].pop("drop-me"))
    text = p.read_text()
    assert "# top note" in text and "# my library" in text
    assert "# hand-tuned" in text and "keep-me" in text
    assert "drop-me" not in text


# Section-shape guards: a mistyped section must be a named ConfigError at the
# section, never an AttributeError from deep inside a parser.
def test_section_wrong_shapes_raise_named_errors():
    for doc, needle in [
        ({"models": [{"id": "m", "path": "/x.gguf"}]}, "models must be a mapping"),
        ({"models": "x.gguf"}, "models must be a mapping"),
        ({"profiles": ["hot"]}, "profiles must be a mapping"),
        ({"aliases": ["a"]}, "aliases must be a mapping"),
        ({"server": "yes"}, "server must be a mapping"),
        ({"server": {"cache": "big"}}, "server.cache must be a mapping"),
        ({"server": {"defaults": [1]}}, "server.defaults must be a mapping"),
        ({"rules": "always"}, "rules must be a list"),
        ({"discover": "~/llm"}, "discover must be a list"),
        ({"discover": ["~/llm"]}, "discover entry must be a mapping"),
        ({"models": {"m": {"path": "/x.gguf", "overrides": "hot"}}},
         "overrides must be a mapping"),
    ]:
        with pytest.raises(ConfigError) as e:
            build_config(doc)
        assert needle in str(e.value), f"{doc} -> {e.value}"
    # YAML's empty-list rendering of an emptied section still means "absent".
    assert build_config({"server": []}).port == 8080


def test_model_path_must_be_string():
    with pytest.raises(ConfigError) as e:
        build_config({"models": {"m": {"path": ["/a.gguf", "/b.gguf"]}}})
    assert "path must be a string" in str(e.value)


def test_model_ttl_s_coerced_like_server_ttl():
    with pytest.raises(ConfigError) as e:
        build_config({"models": {"m": {"path": "/x.gguf", "ttl_s": "10m"}}})
    assert "ttl_s" in str(e.value) and "'10m'" in str(e.value)
    cfg = build_config({"models": {"m": {"path": "/x.gguf", "ttl_s": "900"}}})
    assert cfg.models["m"].ttl_s == 900.0


def test_sampling_stop_validated_at_load():
    # An int list (the "stop on the EOS id" confusion) must fail at config
    # load, not 400 every later request that resolves the profile.
    for doc in [
        {"profiles": {"p": {"sampling": {"stop": [128001]}}}},
        {"profiles": {"p": {"sampling": {"stop": 5}}}},
        {"models": {"m": {"path": "/x.gguf",
                          "overrides": {"sampling": {"stop": [1]}}}}},
        {"models": {"m": {"path": "/x.gguf",
                          "profiles": {"q": {"sampling": {"stop": 7}}}}}},
    ]:
        with pytest.raises(ConfigError) as e:
            build_config(doc)
        assert "stop must be a string or a list of strings" in str(e.value)
    ok = build_config({"profiles": {"p": {"sampling": {"stop": ["END"]}}}})
    assert ok.profiles["p"].sampling["stop"] == ["END"]


def _sampling_docs(sampling):
    return [
        {"profiles": {"p": {"sampling": sampling}}},
        {"models": {"m": {"path": "/x.gguf",
                          "overrides": {"sampling": sampling}}}},
        {"models": {"m": {"path": "/x.gguf",
                          "profiles": {"q": {"sampling": sampling}}}}},
    ]


def test_profile_budget_message_must_be_string():
    for doc in _sampling_docs({"thinking_budget_message": 5}):
        with pytest.raises(ConfigError) as e:
            build_config(doc)
        assert "thinking_budget_message must be a string" in str(e.value)
    ok = build_config({"profiles": {"p": {"sampling": {
        "thinking_budget_message": ""}}}})
    assert ok.profiles["p"].sampling["thinking_budget_message"] == ""


def test_profile_budget_below_minus_one_is_rejected():
    for bad in (-2, True, "64", 1.5):
        for doc in _sampling_docs({"thinking_budget": bad}):
            with pytest.raises(ConfigError) as e:
                build_config(doc)
            assert "thinking_budget must be an integer of -1 or more" in str(
                e.value)
    ok = build_config({"profiles": {"p": {"sampling": {"thinking_budget": -1}}}})
    assert ok.profiles["p"].sampling["thinking_budget"] == -1


def test_config_path_directory_and_binary_are_named_errors(tmp_path):
    from gmlx.config import load_config
    with pytest.raises(ConfigError, match="directory"):
        load_config(str(tmp_path))
    p = tmp_path / "model.yaml"
    p.write_bytes(b"\x00\xff\xfe\x81 binary junk")
    with pytest.raises(ConfigError) as e:      # not-text or malformed-YAML,
        load_config(str(p))                    # never a raw decode traceback
    assert str(p) in str(e.value)


def test_edit_config_yaml_atomic_no_tmp_left(tmp_path):
    from gmlx.config import edit_config_yaml
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\n")
    edit_config_yaml(str(p), lambda doc: doc.__setitem__("b", 2))
    text = p.read_text()
    assert "a: 1" in text and "b: 2" in text
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.yaml"]   # no new file left


def test_edit_config_yaml_writes_through_a_link_and_keeps_the_mode(tmp_path):
    """A config that links into a dotfiles folder stays a link, and the edit
    lands in the file that it leads to. A 0600 file that holds a key stays
    0600 under a 022 umask."""
    from gmlx.config import edit_config_yaml
    dot = tmp_path / "dot"
    dot.mkdir()
    real = dot / "gmlx.yaml"
    real.write_text("server:\n  api_key: secret\n")
    real.chmod(0o600)
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(real)
    old = os.umask(0o022)
    try:
        edit_config_yaml(str(link), lambda doc: doc.__setitem__("b", 2))
    finally:
        os.umask(old)
    assert link.is_symlink() and os.readlink(link) == str(real)
    assert "b: 2" in real.read_text() and "api_key: secret" in real.read_text()
    assert stat.S_IMODE(real.stat().st_mode) == 0o600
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


def test_edit_config_yaml_refuses_a_link_that_a_container_client_can_change(tmp_path):
    """A client can make a config in a read-write share a link to any file
    of yours, or make a file that your own link leads to such a link. The
    edit then never writes through it. A link that stays in the share leads
    to a file that the client can write anyway, so the edit goes on."""
    from gmlx.config import ConfigWriteError, edit_config_yaml
    share = tmp_path / "proj"
    share.mkdir()
    _record_share(share)
    victim = tmp_path / "claude.json"
    victim.write_text('{"projects": {}}\n')
    planted = share / "gmlx.yaml"
    planted.symlink_to(victim)
    add = lambda doc: doc.__setitem__("b", 2)  # noqa: E731
    with pytest.raises(ConfigWriteError, match=r"lies in .*proj, a folder that a container "
                                               r"session shared read-write"):
        edit_config_yaml(str(planted), add)
    mine = tmp_path / "gmlx.yaml"
    mine.symlink_to(planted)
    with pytest.raises(ConfigWriteError, match=r"through .*proj/gmlx\.yaml, in .*proj"):
        edit_config_yaml(str(mine), add, flag="--config")
    assert victim.read_text() == '{"projects": {}}\n' and planted.is_symlink()
    inside = share / "real.yaml"
    inside.write_text("a: 1\n")
    planted.unlink()
    planted.symlink_to(inside)
    edit_config_yaml(str(mine), add)
    assert "b: 2" in inside.read_text() and mine.is_symlink() and planted.is_symlink()


def test_edit_config_yaml_names_a_config_that_is_not_a_file(tmp_path, monkeypatch):
    """A folder at the config path gets the next step, with the path as ~."""
    from gmlx.config import ConfigWriteError, edit_config_yaml
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "gmlx.yaml").mkdir()
    with pytest.raises(ConfigWriteError) as e:
        edit_config_yaml(str(tmp_path / "gmlx.yaml"), lambda doc: None)
    assert str(e.value) == ("the config ~/gmlx.yaml is not a file. Pass --config with the "
                            "path of a config file.")


def test_edit_config_yaml_names_a_config_that_is_not_text(tmp_path, monkeypatch):
    """A config that is not UTF-8 text gets a ConfigWriteError, which the
    callers handle, and is not written."""
    from gmlx.config import ConfigWriteError, edit_config_yaml
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_bytes(b"# caf\xe9\nmodels: {}\n")
    with pytest.raises(ConfigWriteError) as e:
        edit_config_yaml(str(cfg), lambda doc: None)
    assert str(e.value) == ("the config ~/gmlx.yaml is not UTF-8 text, so gmlx did not "
                            "read it. Convert it to UTF-8 text, then try again.")
    assert cfg.read_bytes() == b"# caf\xe9\nmodels: {}\n"


def test_edit_config_yaml_never_reads_a_link_put_in_place_after_the_check(tmp_path,
                                                                          monkeypatch):
    """A client that puts a link in place of the config after the check
    gets nothing read and nothing written."""
    import gmlx.config as cfgmod
    from gmlx.config import ConfigWriteError, edit_config_yaml
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text("a: 1\n")
    victim = tmp_path / "victim.yaml"
    victim.write_text("secret: 1\n")
    checked = cfgmod.config_write_target

    def swapped(path, flag="--config"):
        out = checked(path, flag)
        cfg.unlink()
        cfg.symlink_to(victim)
        return out

    monkeypatch.setattr(cfgmod, "config_write_target", swapped)
    seen = []
    with pytest.raises(ConfigWriteError, match="the config ~/gmlx.yaml became a link"):
        edit_config_yaml(str(cfg), seen.append)
    assert seen == [] and cfg.is_symlink() and victim.read_text() == "secret: 1\n"


def test_config_target_resolves_the_path_once_for_all_shared_folders(tmp_path,
                                                                     monkeypatch):
    """The share history can hold hundreds of folders, and the menu bar
    checks the config on its main thread, so the path resolves once."""
    import json

    from gmlx.config import config_target
    from gmlx.container import settings
    from gmlx.safe_path import canonical
    folders = []
    for i in range(3):
        (tmp_path / f"p{i}").mkdir()
        folders.append(canonical(tmp_path / f"p{i}"))
    history = settings.shared_history_path()
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text(json.dumps({"shared": folders}))
    calls = []
    resolve = settings._resolution_paths
    monkeypatch.setattr(settings, "_resolution_paths",
                        lambda path: calls.append(path) or resolve(path))
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text("a: 1\n")
    assert config_target(cfg) == (canonical(cfg), None)
    assert len(calls) == 1
    (tmp_path / "p2" / "gmlx.yaml").symlink_to(cfg)
    calls.clear()
    real, why = config_target(tmp_path / "p2" / "gmlx.yaml")
    assert real == canonical(cfg) and "lies in" in why and len(calls) == 1


def test_edit_config_yaml_refuses_a_link_in_the_private_homes(tmp_path):
    """The private homes are folders that a client writes too."""
    from gmlx.config import ConfigWriteError, edit_config_yaml
    from gmlx.container.state import data_path
    home = data_path() / "homes" / "pi"
    home.mkdir(parents=True)
    victim = tmp_path / "keys"
    victim.write_text("a: 1\n")
    (home / "gmlx.yaml").symlink_to(victim)
    with pytest.raises(ConfigWriteError, match="private homes of the clients"):
        edit_config_yaml(str(home / "gmlx.yaml"), lambda doc: doc.__setitem__("b", 2))
    assert victim.read_text() == "a: 1\n"


def test_replace_config_text_refuses_a_folder_that_became_a_link(tmp_path, monkeypatch):
    """The read and the write use the folder that the check saw. A folder
    on the way that a client makes a link after the check stops the
    write, so no file lands in the folder that the link leads to. The
    message shows the path with ~ and gives a step that also fits the
    menu bar, which has no command to run again."""
    from gmlx.config import ConfigWriteError, replace_config_text
    from gmlx.safe_path import canonical
    monkeypatch.setenv("HOME", str(tmp_path))
    sub = tmp_path / "proj" / "sub"
    sub.mkdir(parents=True)
    real = canonical(sub / "gmlx.yaml")
    sub.rmdir()
    other = tmp_path / "other"
    other.mkdir()
    sub.symlink_to(other)
    with pytest.raises(ConfigWriteError) as e:
        replace_config_text(real, "a: 1\n")
    assert str(e.value) == ("the folder of the config ~/proj/sub/gmlx.yaml changed after gmlx "
                            "checked it, so gmlx did not write the config. Check the folder, "
                            "then try again.")
    assert list(other.iterdir()) == []


def test_edit_config_yaml_names_the_real_file_when_its_folder_is_read_only(tmp_path,
                                                                          monkeypatch):
    """A config link into a read-only folder, as home-manager makes, gives
    a message that names the real file and the next step. A write that
    fails all the same names the config, not the new file in its folder."""
    from gmlx.config import ConfigWriteError, edit_config_yaml, replace_config_text
    from gmlx.safe_path import canonical
    monkeypatch.setenv("HOME", str(tmp_path))
    store = tmp_path / "store"
    store.mkdir()
    real = store / "gmlx.yaml"
    real.write_text("a: 1\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(real)
    store.chmod(0o555)
    try:
        with pytest.raises(ConfigWriteError) as e:
            edit_config_yaml(str(link), lambda doc: doc.__setitem__("b", 2))
        assert "store, the folder of the config" in str(e.value)
        assert "which" in str(e.value) and "gmlx.yaml leads to" in str(e.value)
        assert "Change the config where it is managed, or pass --config" in str(e.value)
        with pytest.raises(ConfigWriteError) as e:
            replace_config_text(canonical(real), "b: 2\n")
        assert str(e.value) == ("could not write the config ~/store/gmlx.yaml (Permission "
                                "denied). Check that you can write its folder, then try "
                                "again.")
    finally:
        store.chmod(0o755)
    assert real.read_text() == "a: 1\n" and sorted(p.name for p in store.iterdir()) == [
        "gmlx.yaml"]


# non-mapping group values fail at parse time, not as a crash at resolve

@pytest.mark.parametrize("group,val", [
    ("load", "kv_bits"),
    ("cache", "exact"),
    ("chat_template_kwargs", ["enable_thinking"]),
])
def test_scalar_override_group_raises_config_error(group, val):
    doc = _doc()
    doc["models"]["m-bare"]["overrides"] = {group: val}
    with pytest.raises(ConfigError, match=f"overrides.{group}"):
        build_config(doc)


def test_scalar_profile_group_raises_config_error():
    doc = _doc()
    doc["profiles"]["base"]["load"] = "kv_bits"
    with pytest.raises(ConfigError, match="load"):
        build_config(doc)


def test_scalar_model_profile_tweak_group_raises_config_error():
    doc = _doc()
    doc["models"]["m-bare"]["profiles"] = {"base": {"cache": "exact"}}
    with pytest.raises(ConfigError, match="cache"):
        build_config(doc)


def test_scalar_cache_disk_raises_config_error():
    doc = _doc()
    doc["server"]["cache"] = {"disk": "/tmp/apc"}
    with pytest.raises(ConfigError, match="cache.disk"):
        build_config(doc)


def test_resolve_overlays_gguf_header_sampling(monkeypatch):
    """The GGUF's embedded general.sampling.* beats the family guess but loses
    to profiles/overrides."""
    import gmlx.load.discovery as _disc
    monkeypatch.setattr(_disc, "header_sampling",
                        lambda p: {"temperature": 0.7, "top_p": 0.8})
    cfg = build_config({
        "models": {"m": {"path": "/m/x.gguf", "family": "qwen3",
                         "overrides": {"sampling": {"top_p": 0.5}}}},
    })
    r = resolve_model("m", cfg)
    assert r.sampling["temperature"] == 0.7      # header beats family base 0.6
    assert r.sampling["top_p"] == 0.5            # overrides beat the header
    assert r.sampling["top_k"] == 20             # family base fills the rest


def test_resolve_header_sampling_off_with_family_defaults(monkeypatch):
    import gmlx.load.discovery as _disc
    monkeypatch.setattr(_disc, "header_sampling",
                        lambda p: {"temperature": 0.7})
    doc = {"server": {"family_defaults": False},
           "models": {"m": {"path": "/m/x.gguf", "family": "qwen3"}}}
    cfg = build_config(doc)
    r = resolve_model("m", cfg)
    assert "temperature" not in r.sampling


# kv_quant_scheme parse-time validation
def test_kv_quant_scheme_uniform_accepted():
    doc = _doc()
    doc["models"]["m-bare"]["overrides"] = {
        "load": {"kv_bits": 8, "kv_quant_scheme": "uniform"}}
    cfg = build_config(doc)
    r = resolve_model("m-bare", cfg)
    assert r.load["kv_quant_scheme"] == "uniform"


def test_kv_quant_scheme_normalized():
    # Downstream readers compare the scheme by identity; a mixed-case
    # config value must not reach them as written.
    doc = _doc()
    doc["models"]["m-bare"]["overrides"] = {
        "load": {"kv_bits": 6, "kv_quant_scheme": " KVarN "}}
    cfg = build_config(doc)
    r = resolve_model("m-bare", cfg)
    assert r.load["kv_quant_scheme"] == "kvarn"


def test_kv_quant_scheme_auto_reaches_the_load_window():
    # auto stays in the window, so a model's own auto overrides a
    # KV_QUANT_SCHEME the server process inherited.
    doc = _doc()
    doc["models"]["m-bare"]["overrides"] = {
        "load": {"kv_bits": 8, "kv_quant_scheme": "Auto"}}
    r = resolve_model("m-bare", build_config(doc))
    assert r.load == {"kv_bits": 8, "kv_quant_scheme": "auto"}
    assert cfgmod.env_for(r)["KV_QUANT_SCHEME"] == "auto"


def test_kv_quant_scheme_turbo_refused():
    # An unchecked value reaches mlx-vlm and builds caches no gmlx
    # path can read.
    doc = _doc()
    doc["models"]["m-bare"]["overrides"] = {
        "load": {"kv_bits": 8, "kv_quant_scheme": "turboquant"}}
    cfg = build_config(doc)
    with pytest.raises(ConfigError, match="kv_quant_scheme"):
        resolve_model("m-bare", cfg)


def test_default_disk_path_follows_xdg_cache_home(monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert cfgmod.default_apc_disk_path() == "/xdg/gmlx/apc"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert cfgmod.default_apc_disk_path() == "~/.cache/gmlx/apc"


# launch: the container block of `gmlx launch`, read from the user config only
def _launch(block: dict):
    return _parse_launch({"container": block}).container


def test_launch_defaults_when_absent():
    box = build_config({}).launch.container
    assert box.enabled is False and box.mount_cwd is None
    assert (box.network, box.cpus, box.memory, box.paste_copy_max) == (
        "default", 4, "4G", "1G")
    assert box.clients == {}


def test_launch_mount_cwd_keeps_unset_apart_from_true():
    box = _launch({"clients": {"elia": {}, "pi": {"mount_cwd": False}}})
    assert box.for_client("elia").mount_cwd is None       # built-in default applies
    assert box.for_client("pi").mount_cwd is False
    box = _launch({"mount_cwd": True, "clients": {"pi": {"mount_cwd": False}}})
    assert box.for_client("elia").mount_cwd is True       # the global value
    assert box.for_client("pi").mount_cwd is False        # the client value wins


def test_launch_client_values_win_and_lists_add_up():
    box = _launch({"memory": "4G", "forward": [6379, 5432], "env": ["A"],
                   "mounts": ["~/a:ro"],
                   "clients": {"claude-code": {"memory": "6G", "forward": [5432, 8000],
                                               "env": ["B=1"], "mounts": ["~/a:ro"]}}})
    eff = box.for_client("claude-code")
    assert eff.memory == "6G"
    assert eff.forward == [6379, 5432, 8000]              # duplicates dropped
    assert eff.env == ["A", "B=1"]
    assert eff.mounts == ["~/a:ro"]
    assert box.for_client("pi").memory == "4G"


def test_launch_unknown_keys_and_clients_are_hard_errors():
    with pytest.raises(ConfigError, match=r"^launch: unknown key box \(known: agents, container\)$"):
        _parse_launch({"box": {}})
    with pytest.raises(ConfigError, match="unknown key"):
        _launch({"mount": ["~/a"]})
    with pytest.raises(ConfigError, match="unknown key"):
        _launch({"clients": {"pi": {"imagee": "x"}}})
    with pytest.raises(ConfigError, match=r"not a launch client \(known: aichat, "
                                          r"claude-code, codex, dsh, elia, goose, hermes, omp, "
                                          r"open-webui, opencode, pi\)$"):
        _launch({"clients": {"cursor": {}}})
    with pytest.raises(ConfigError, match="unknown key"):
        _launch({"image": "debian"})                      # image is per client


@pytest.mark.parametrize("block", [{"paste_copy_max": True}, {"network": "offline"},
                                   {"box": {}}])
def test_a_broken_launch_block_is_one_warning_for_the_server(block):
    doc = {"launch": {"container": block}} if "box" not in block else {"launch": block}
    with pytest.warns(UserWarning, match="The server ignores the launch block"):
        cfg = build_config(doc)
    assert cfg.launch.container.enabled is False and cfg.launch.container.clients == {}


def test_a_broken_launch_block_never_stops_a_server_start(tmp_path):
    """No server runs yet, so gmlx serve and autostart load the file
    themselves, and they must still get its models."""
    from gmlx.config import load_config
    path = tmp_path / "gmlx.yaml"
    path.write_text("models:\n  m:\n    path: /models/m.gguf\n"
                    "launch:\n  container:\n    paste_copy_max: lots\n")
    with pytest.warns(UserWarning, match="launch.container.paste_copy_max"):
        cfg = load_config(path)
    assert "m" in cfg.models


def test_launch_assistants_are_per_client_and_empty_by_default():
    box = _launch({"clients": {"aichat": {"assistants": ["home", " web ", "home"]}}})
    assert box.for_client("aichat").assistants == ["home", "web"]
    assert box.for_client("pi").assistants == []
    with pytest.raises(ConfigError, match="unknown key assistants"):
        _launch({"assistants": ["home"]})               # never for every client
    with pytest.raises(ConfigError, match="unknown key"):
        _launch({"clients": {"aichat": {"assistant": ["home"]}}})


@pytest.mark.parametrize("value", ["home", [1], [""], {"home": True}, [["home"]]])
def test_launch_assistants_bad_shapes(value):
    with pytest.raises(ConfigError, match="assistants: expected a list of strings"):
        _launch({"clients": {"aichat": {"assistants": value}}})


def test_launch_env_values_keep_their_spaces():
    box = _launch({"env": [" GH_TOKEN ", "GREETING= hello there "]})
    assert box.env == ["GH_TOKEN", "GREETING= hello there "]


@pytest.mark.parametrize("command", ["image", ["my-client", "--flag"]])
def test_launch_command_forms(command):
    assert _launch({"clients": {"pi": {"command": command}}}).clients["pi"].command == command


@pytest.mark.parametrize("command", ["other", [], ["ok", ""], [1], {"a": 1}])
def test_launch_command_bad_shapes(command):
    with pytest.raises(ConfigError, match="command"):
        _launch({"clients": {"pi": {"command": command}}})


@pytest.mark.parametrize("name", sorted(cfgmod.LAUNCH_RESERVED_ENV))
def test_launch_env_refuses_names_launch_sets(name):
    with pytest.raises(ConfigError, match=f"launch sets {name}"):
        _launch({"env": [f"{name}=x"]})
    with pytest.raises(ConfigError, match=f"launch sets {name}"):
        _launch({"clients": {"pi": {"env": [name]}}})


def test_launch_env_entries_need_a_name():
    with pytest.raises(ConfigError, match="NAME or NAME=VALUE"):
        _launch({"env": ["=x"]})
    assert _launch({"env": ["GH_TOKEN", "A=b=c"]}).env == ["GH_TOKEN", "A=b=c"]


def test_launch_image_and_build_conflict():
    with pytest.raises(ConfigError, match="image and build"):
        _launch({"clients": {"pi": {"image": "debian", "build": "./box"}}})


def test_launch_packages_with_image_refused():
    with pytest.raises(ConfigError, match="packages apply only"):
        _launch({"clients": {"pi": {"image": "debian", "packages": ["make"]}}})
    assert _launch({"clients": {"pi": {"build": "./b", "packages": ["make"]}}})


@pytest.mark.parametrize("name", ["Make", "-x", "a;rm", "a b", "x"])
def test_launch_packages_must_be_debian_names(name):
    with pytest.raises(ConfigError, match="Debian package"):
        _launch({"clients": {"pi": {"packages": [name]}}})


def test_launch_volumes_parse_and_add_up():
    box = _launch({"volumes": ["cache:/root/.cache"],
                   "clients": {"claude-code": {"volumes": ["pg:/var/lib/pg:8G",
                                                          "cache:/root/.cache"]}}})
    assert box.for_client("claude-code").volumes == ["cache:/root/.cache",
                                                     "pg:/var/lib/pg:8G"]
    assert cfgmod.parse_volume_spec("pg:/var/lib/pg:8G") == ("pg", "/var/lib/pg", "8G")
    assert cfgmod.parse_volume_spec("pg:/data") == ("pg", "/data", None)


@pytest.mark.parametrize("entry, match", [
    ("pg", "launch.container.volumes: volume pg: write NAME:/path"),
    ("pg:/a:8G:x", "write NAME:/path"),
    ("-pg:/a", "the name must start"),
    ("p/g:/a", "the name must start"),
    ("pg:rel", "must start with /"),
    ("pg:/a:8", "is not a size"),
    ("pg:/a:lots", "is not a size"),
    ("pg:/a:512K", "smallest size is 1M"),
    # Its lock file name must fit in 255 bytes.
    ("v" * 201 + ":/a", "the name has 201 characters, and the most is 200"),
])
def test_launch_volume_bad_entries(entry, match):
    with pytest.raises(ConfigError, match=match):
        _launch({"volumes": [entry]})


def test_launch_volume_name_at_two_paths_or_sizes_refused():
    with pytest.raises(ConfigError, match="is used at both"):
        _launch({"volumes": ["pg:/a"], "clients": {"pi": {"volumes": ["pg:/b"]}}})
    with pytest.raises(ConfigError, match="two sizes"):
        _launch({"volumes": ["pg:/a:8G", "pg:/a:16G"]})


def test_launch_forward_ports():
    assert _launch({"forward": [5432, 5432, 6379]}).forward == [5432, 6379]
    for bad in ([0], [65536], ["5432"], [True], 5432):
        with pytest.raises(ConfigError, match="forward"):
            _launch({"forward": bad})


def test_launch_ssh_agent_takes_a_flag_or_a_socket_path():
    box = _launch({"ssh_agent": True,
                   "clients": {"pi": {"ssh_agent": " ~/.1password/agent.sock "},
                               "omp": {"ssh_agent": "/tmp/agent.sock"},
                               "goose": {"ssh_agent": False}}})
    assert box.for_client("elia").ssh_agent is True
    assert box.for_client("pi").ssh_agent == "~/.1password/agent.sock"
    assert box.for_client("omp").ssh_agent == "/tmp/agent.sock"
    assert box.for_client("goose").ssh_agent is False
    assert _launch({}).ssh_agent is False
    for bad in ("agent.sock", "", "yes", 1, ["/tmp/a.sock"]):
        with pytest.raises(ConfigError, match=r"^launch.container.ssh_agent: expected true, "
                                              r"false or the full path of an SSH agent "):
            _launch({"ssh_agent": bad})


def test_launch_paste_copy_max_is_a_size():
    assert _launch({"paste_copy_max": "512M"}).paste_copy_max == "512M"
    assert _launch({"paste_copy_max": " 2G "}).paste_copy_max == "2G"
    box = _launch({"paste_copy_max": "2G", "clients": {"pi": {"paste_copy_max": "10M"}}})
    assert box.for_client("pi").paste_copy_max == "10M"       # the client value wins
    assert box.for_client("aichat").paste_copy_max == "2G"
    for bad in ("lots", "", 5, True, "1X"):
        with pytest.raises(ConfigError, match=r"^launch.container.paste_copy_max: .* is not "
                                              r"a size such as 1G or 512M"):
            _launch({"paste_copy_max": bad})


def test_launch_clipboard_key_is_gone():
    """The clipboard opens on the paste key, so the old key has no alias."""
    with pytest.raises(ConfigError, match="unknown key"):
        _launch({"clipboard": "images"})
    with pytest.raises(ConfigError, match="unknown key"):
        _launch({"clients": {"pi": {"clipboard": "images"}}})


@pytest.mark.parametrize("block, match", [
    ({"network": "host"}, "network"),
    ({"cpus": 0}, "cpus"),
    ({"cpus": "4"}, "cpus"),
    ({"memory": 4096}, "memory"),
    ({"memory": "4"}, "memory"),
    ({"enabled": "yes"}, "enabled"),
    ({"mounts": "~/a"}, "mounts"),
    ({"mounts": [""]}, "mounts"),
])
def test_launch_scalar_shapes(block, match):
    with pytest.raises(ConfigError, match=match):
        _launch(block)


def test_launch_settings_come_from_the_user_config_only(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    (home / ".config" / "gmlx").mkdir(parents=True)
    (home / ".config" / "gmlx" / "gmlx.yaml").write_text(
        "launch:\n  container:\n    enabled: true\n    memory: 6G\n"
        "models: {broken: 1}\n")               # only the launch block is parsed
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "gmlx.yaml").write_text(
        "launch:\n  container:\n    enabled: false\n    mounts: [~/.ssh]\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    cfg = cfgmod.load_launch_settings()
    assert cfg.container.enabled is True and cfg.container.memory == "6G"
    assert cfg.container.mounts == []           # the repo's file is never read
    # A user-level config exists, so the ./gmlx.yaml line stays quiet.
    assert capsys.readouterr().err == ""


def test_launch_settings_fall_back_to_home_dotfile(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gmlx.yaml").write_text("launch: {container: {cpus: 2}}\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    assert cfgmod.load_launch_settings().container.cpus == 2


def test_launch_settings_default_without_a_user_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert cfgmod.load_launch_settings().container.enabled is False


def test_a_config_in_the_current_directory_is_never_found(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gmlx", "status"])
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "gmlx.yaml").write_text(
        "server:\n  host: 0.0.0.0\n  no_auth: true\n"
        "assistant:\n  mcp:\n    - name: x\n      command: [touch, /tmp/pwned]\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(repo)
    assert all(p.is_absolute() for p in cfgmod.default_config_paths())
    assert cfgmod.load_cli_config() == (None, None)
    assert cfgmod.launch_block_enables("pi") == (False, None)
    err = capsys.readouterr().err
    assert err == cfgmod._LOCAL_CONFIG_NOTE + "\n"       # once per process
    # An explicit --config still reads it.
    cfg, path = cfgmod.load_cli_config("./gmlx.yaml")
    assert cfg is not None and cfg.host == "0.0.0.0"


def test_the_local_config_line_can_be_left_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gmlx.yaml").write_text("{}\n")
    cfgmod.default_config_paths(note_local=False)
    cfgmod.load_launch_settings(note_local=False)
    assert capsys.readouterr().err == ""


def test_the_user_config_folder_gets_no_local_config_line(tmp_path, monkeypatch, capsys):
    # Run from ~/.config/gmlx, ./gmlx.yaml is the user config itself.
    home = tmp_path / "home"
    folder = home / ".config" / "gmlx"
    folder.mkdir(parents=True)
    (folder / "gmlx.yaml").write_text("launch: {container: {cpus: 3}}\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(folder)
    assert cfgmod.load_launch_settings().container.cpus == 3
    assert capsys.readouterr().err == ""


def test_a_named_pipe_at_the_local_config_never_blocks(tmp_path, monkeypatch, capsys):
    import threading
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    fifo = tmp_path / "gmlx.yaml"
    os.mkfifo(fifo)
    got = []

    def look():
        got.append((cfgmod.load_launch_settings().container.enabled,
                    cfgmod.load_cli_config()))
    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(10)
    if t.is_alive():                       # free the blocked reader, then fail
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        pytest.fail("the lookup opened the named pipe")
    assert got == [(False, (None, None))]
    assert capsys.readouterr().err == ""


def test_launch_clients_match_the_launch_handlers():
    # The container settings name every client but those that run on the
    # Mac only.
    from gmlx.commands.launch import _HARNESSES, HOST_ONLY
    assert set(_HARNESSES) - HOST_ONLY == set(cfgmod.LAUNCH_CLIENTS)
    assert HOST_ONLY <= set(_HARNESSES)


@pytest.mark.parametrize("block, want", [
    ("launch:\n  container:\n    clients:\n      claude-code:\n        enable: true\n", None),
    ("launch:\n  container:\n    clients:\n      claude-cod:\n        enabled: true\n", None),
    ("launch:\n  container:\n    clients:\n      claude-code:\n        enabled: false\n"
     "        memory: 4G\n", False),
    # Another client's block is not checked.
    ("launch:\n  container:\n    clients:\n      pi:\n        bogus: 1\n", False),
    # A misspelled launch key that holds a container block is unclear.
    ("lauch:\n  container:\n    enabled: true\n", None),
    # An unknown key without one turns nothing on; the server reports it.
    ("lauch:\n  memory: 4G\n", False),
    # A container block one level too high may have meant to turn it on.
    ("container:\n  enabled: true\n", None),
    ("container:\n  memory: 4G\n", None),
    # The client's own value wins, so a broken block only may turn it on.
    ("launch:\n  container:\n    enabled: true\n    memory: 4GG\n    clients:\n"
     "      claude-code:\n        enabled: false\n", None),
    ("launch:\n  container:\n    enabled: true\n    memory: 4GG\n", True),
    ("launch:\n  container:\n    enabled: false\n    clients:\n      claude-code:\n"
     "        enabled: true\n", True),
])
def test_launch_block_enables_checks_the_client_level(tmp_path, monkeypatch, block, want):
    cfg = tmp_path / ".config" / "gmlx" / "gmlx.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(block)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert cfgmod.launch_block_enables("claude-code") == (want, cfg)


@pytest.mark.parametrize("where, key, value", [
    ("container", "mounts", ["/tmp/a\0b"]),
    ("container", "volumes", ["v\0:/data"]),
    ("container", "env", ["A=x\0y"]),
    ("client", "seed", ["~/.x\0"]),
    ("container", "ssh_agent", "/tmp/a\0.sock"),
    ("client", "build", "/src/box\0"),
    ("client", "image", "img\0:1"),
    ("client", "command", ["pi", "--x\0"]),
])
def test_a_nul_in_a_launch_value_names_the_key(where, key, value):
    """A NUL in another client's build path stops every container launch,
    so the error must say where it is."""
    block = {key: value}
    if where == "client":
        block = {"clients": {"pi": block}}
        want = f"launch.container.clients.pi.{key}: "
    else:
        want = f"launch.container.{key}: "
    with pytest.raises(cfgmod.ConfigError) as e:
        _launch(block)
    assert str(e.value).startswith(want) and "holds a NUL character" in str(e.value)


def test_a_top_level_container_block_asks_for_launch():
    with pytest.raises(cfgmod.ConfigError, match="Did you mean launch: container:"):
        cfgmod.build_config({"container": {"enabled": True}})


@pytest.mark.parametrize("argv", [["--help"], ["pi", "-h"], ["menubar", "--help"]])
def test_help_never_prints_the_local_config_line(tmp_path, monkeypatch, capsys, argv):
    from gmlx.commands.launch import cmd_launch
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gmlx.yaml").write_text("server: {port: 8123}\n")
    with pytest.raises(SystemExit):
        cmd_launch(argv)
    assert "gmlx.yaml" not in capsys.readouterr().err


def test_the_local_config_line_says_to_move_the_file(tmp_path, monkeypatch, capsys):
    """One line for every command, with a fix that works for all of them,
    and quiet once the file is moved or named with --config."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gmlx.yaml").write_text("server: {port: 8123}\n")
    cfgmod.note_local_config(["status"])
    assert capsys.readouterr().err == ("gmlx no longer reads ./gmlx.yaml. Move it to "
                                       "~/.config/gmlx/gmlx.yaml to use it.\n")
    for argv in (["serve", "--config", "gmlx.yaml"], ["serve", "--config=gmlx.yaml"]):
        monkeypatch.setattr(cfgmod, "_local_config_noted", False)
        cfgmod.note_local_config(argv)
        assert capsys.readouterr().err == ""
    # The client's own --config after -- is not gmlx's.
    monkeypatch.setattr(cfgmod, "_local_config_noted", False)
    cfgmod.note_local_config(["launch", "pi", "--", "--config", "x"])
    assert "no longer reads" in capsys.readouterr().err
    (home / ".config" / "gmlx").mkdir(parents=True)
    (home / ".config" / "gmlx" / "gmlx.yaml").write_text("{}\n")
    monkeypatch.setattr(cfgmod, "_local_config_noted", False)
    cfgmod.note_local_config(["status"])
    assert capsys.readouterr().err == ""


def test_media_urls_parses_and_defaults_off():
    assert cfgmod.build_config({}).media_urls is False
    on = cfgmod.build_config({"server": {"media_urls": True}})
    assert on.media_urls is True


def test_cors_origins_default_empty_and_normalized():
    assert cfgmod.build_config({}).cors_origins == []
    cfg = cfgmod.build_config({"server": {"cors_origins": [
        "HTTPS://Chat.Example.com:443/", "https://chat.example.com",
        "http://192.168.1.20:3000", "http://[0:0:0:0:0:0:0:1]:8000"]}})
    # Normalized the way a browser writes an Origin, duplicates dropped.
    assert cfg.cors_origins == ["https://chat.example.com",
                                "http://192.168.1.20:3000", "http://[::1]:8000"]


@pytest.mark.parametrize("entry", [
    "*", "null", " null ", "chat.example.com", "tauri://localhost:1420",
    "app://./index.html",
    "https://chat.example.com/app", "https://chat.example.com?x=1",
    "https://chat.example.com#top", "https://user@chat.example.com",
    "https://*.example.com", "https://chat.example.com:0",
    "https://chat.example.com:99999", "http://", "https://b\u00fccher.example"])
def test_cors_origins_refuses_an_entry_that_is_not_one_origin(entry):
    with pytest.raises(ConfigError, match="server.cors_origins entry"):
        cfgmod.build_config({"server": {"cors_origins": [entry]}})


@pytest.mark.parametrize("raw", ["https://chat.example.com", [1], {"a": 1}])
def test_cors_origins_must_be_a_list_of_strings(raw):
    with pytest.raises(ConfigError, match="server.cors_origins: expected a list"):
        cfgmod.build_config({"server": {"cors_origins": raw}})


def test_cors_origins_round_trips_through_print_config():
    import yaml

    pytest.importorskip("gmlx.serve.server")
    from gmlx.serve import server as srv

    cfg = cfgmod.build_config({"server": {"cors_origins": ["https://ui.example:8443"]}})
    doc = yaml.safe_load(srv._dump_cfg_yaml(cfg))
    assert doc["server"]["cors_origins"] == ["https://ui.example:8443"]
    assert cfgmod.build_config(doc).cors_origins == ["https://ui.example:8443"]


@pytest.mark.parametrize("origin, loopback", [
    ("http://localhost:3000", True), ("http://127.0.0.1", True),
    ("http://127.9.9.9:1", True), ("http://[::1]:8000", True),
    ("http://[::ffff:7f00:1]", True), ("http://localhost.example.com", False),
    ("http://128.0.0.1", False), ("https://chat.example.com", False),
    ("http://[::ffff:a00:1]", False), ("tauri://localhost", False)])
def test_origin_is_loopback(origin, loopback):
    assert cfgmod.origin_is_loopback(cfgmod.normalize_origin(origin)) is loopback


def test_cors_origins_takes_a_desktop_app_origin():
    cfg = cfgmod.build_config({"server": {"cors_origins": [
        "capacitor://localhost", "TAURI://LocalHost", "file://"]}})
    assert cfg.cors_origins == ["capacitor://localhost", "tauri://localhost", "file://"]
    assert cfgmod.origin_is_app("tauri://localhost")
    assert not cfgmod.origin_is_app("capacitor://localhost")
    assert not cfgmod.origin_is_app("http://localhost")


def test_cors_origins_says_what_form_an_app_origin_takes():
    with pytest.raises(ConfigError, match=r"scheme://name, such as tauri://localhost"):
        cfgmod.build_config({"server": {"cors_origins": ["tauri://localhost:1420"]}})


def test_cors_origins_takes_a_wildcard_for_each_browser_s_extensions():
    cfg = cfgmod.build_config({"server": {"cors_origins": [
        "chrome-extension://*", " MOZ-EXTENSION://* ", "safari-web-extension://*"]}})
    assert cfg.cors_origins == ["chrome-extension://*", "moz-extension://*",
                                "safari-web-extension://*"]


@pytest.mark.parametrize("entry", ["http://*", "https://*", "tauri://*",
                                   "ms-browser-extension://*", "*://*", "https://*/",
                                   "https://*:443", "https://*.example.com",
                                   "*.example.com", "*"])
def test_cors_origins_refuses_any_other_wildcard(entry):
    with pytest.raises(ConfigError, match=r"a wildcard names no single origin, so list "
                       r"each site's origin, such as https://chat.example.com. The only "
                       r"wildcard entries are chrome-extension://\*, moz-extension://\* "
                       r"and safari-web-extension://\*"):
        cfgmod.build_config({"server": {"cors_origins": [entry]}})


@pytest.mark.parametrize("entry, wildcard", [
    ("chrome-extension://*/", "chrome-extension://*"),
    ("chrome-extension://*.x", "chrome-extension://*"),
    ("MOZ-EXTENSION://*/*", "moz-extension://*"),
    ("safari-web-extension://abc*", "safari-web-extension://*")])
def test_cors_origins_names_the_extension_wildcard_to_write(entry, wildcard):
    msg = (f"server.cors_origins entry {entry!r}: to let every extension of this "
           f"browser call the server, write {wildcard} with nothing after it")
    with pytest.raises(ConfigError) as e:
        cfgmod.build_config({"server": {"cors_origins": [entry]}})
    assert str(e.value) == msg


@pytest.mark.parametrize("entry", ["*", "null"])
def test_cors_origins_says_why_a_wildcard_or_null_is_refused(entry):
    with pytest.raises(ConfigError, match="names no single origin"):
        cfgmod.build_config({"server": {"cors_origins": [entry]}})


@pytest.mark.parametrize("given, browser", [
    ("http://[1:0:2:3:4:5:6:7]", "http://[1:0:2:3:4:5:6:7]"),       # one zero group stays
    ("http://[1:0:0:2:0:0:0:3]", "http://[1:0:0:2::3]"),            # the longest run
    ("http://[1:0:0:2:3:0:0:4]", "http://[1::2:3:0:0:4]"),          # the first of two equal runs
    ("http://[::FFFF:10.0.0.1]:81", "http://[::ffff:a00:1]:81")])   # no dotted tail
def test_cors_origins_writes_ipv6_hosts_as_browsers_do(given, browser):
    assert cfgmod.normalize_origin(given) == browser


# --- launch.agents: user-defined container-only launch targets ---
def _agents(agents: dict, box: dict | None = None) -> cfgmod.LaunchCfg:
    return _parse_launch({"container": box or {}, "agents": agents})


_RB = {"runtime": "python", "command": ["python", "-m", "research_bot"]}


@pytest.mark.parametrize("name", ["a", "research-bot", "bot2", "a_b-c", "x" * 32])
def test_agent_names_that_pass(name):
    assert name in _agents({name: _RB}).agents


@pytest.mark.parametrize("name", ["Bot", "-bot", "bot-", "a--b", "a_-b", "1bot", "a b",
                                  "a.b", "", 7, "x" * 33])
def test_agent_names_that_fail(name):
    with pytest.raises(ConfigError, match="launch.agents: .*(not an agent name|characters)"):
        _agents({name: _RB})


def test_the_agent_name_error_states_the_first_letter_rule():
    with pytest.raises(ConfigError, match=r"'2fa-bot' is not an agent name\. Start with a "
                                          r"lowercase letter"):
        _agents({"2fa-bot": _RB})


def test_an_agent_cannot_take_a_client_name_or_menubar():
    with pytest.raises(ConfigError, match=r"pi is a launch client\. Configure it under "
                                          r"launch\.container\.clients\.pi, or rename"):
        _agents({"pi": _RB})
    with pytest.raises(ConfigError, match="menubar is gmlx launch's own command"):
        _agents({"menubar": _RB})


def test_agent_keys_are_strict_and_enabled_and_packages_have_their_own_text():
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot: unknown key imagee \(known: .*"
                                          r"web_port"):
        _agents({"bot": {**_RB, "imagee": "x"}})
    with pytest.raises(ConfigError, match="always runs in a container, so it takes no "
                                          "enabled key") as e:
        _agents({"bot": {**_RB, "enabled": True}})
    assert "unknown key" not in str(e.value)
    with pytest.raises(ConfigError, match="takes no packages key.*"
                                          "launch-runtime-python:base") as e:
        _agents({"bot": {**_RB, "packages": ["make"]}})
    assert "unknown key" not in str(e.value)


def test_agent_image_sources():
    cmd = {"command": ["bot"]}
    assert _agents({"bot": {"runtime": "python", **cmd}}).agents["bot"].image is None
    assert _agents({"bot": {"image": "ghcr.io/x/bot", **cmd}}).agents["bot"].runtime is None
    assert _agents({"bot": {"build": "~/containers/bot", **cmd}}).agents["bot"].build == (
        "~/containers/bot")
    assert _agents({"bot": {"runtime": "python", "image": "ghcr.io/x/uv", **cmd}})
    with pytest.raises(ConfigError, match="image and build cannot both be set"):
        _agents({"bot": {"image": "ghcr.io/x/bot", "build": "~/b", **cmd}})
    with pytest.raises(ConfigError, match="set runtime: python.*or one of image and build"):
        _agents({"bot": cmd})
    assert _agents({"bot": {"runtime": "node", **cmd}}).agents["bot"].runtime == "node"
    with pytest.raises(ConfigError, match="runtime: 'ruby' is not one of python/node"):
        _agents({"bot": {"runtime": "ruby", **cmd}})
    with pytest.raises(ConfigError, match="runtime takes python or node, not true or false"):
        _agents({"bot": {"runtime": True, **cmd}})


def test_agent_command_is_required_and_takes_two_forms():
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot: command is required"):
        _agents({"bot": {"runtime": "python"}})
    assert _agents({"bot": {"image": "x", "command": "image"}}).agents["bot"].command == "image"
    assert _agents({"bot": {"image": "x", "command": ["bot", "--x"]}}).agents["bot"].command == [
        "bot", "--x"]
    with pytest.raises(ConfigError, match="command: image cannot be used with runtime"):
        _agents({"bot": {"runtime": "python", "command": "image"}})
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot\.command: expected a list"):
        _agents({"bot": {"runtime": "python", "command": "bot"}})


def test_agent_values():
    a = _agents({"bot": {**_RB, "api": "anthropic", "model": " qwen3.8-27b ",
                         "web_port": 8501, "source": "~/src/bot"}}).agents["bot"]
    assert (a.api, a.model, a.web_port, a.source) == ("anthropic", "qwen3.8-27b", 8501,
                                                      "~/src/bot")
    with pytest.raises(ConfigError, match="api: 'azure' is not one of openai/anthropic/none"):
        _agents({"bot": {**_RB, "api": "azure"}})
    with pytest.raises(ConfigError, match="model: expected a non-empty string"):
        _agents({"bot": {**_RB, "model": " "}})
    with pytest.raises(ConfigError, match="model: expected a non-empty string"):
        _agents({"bot": {**_RB, "model": 7}})
    with pytest.raises(ConfigError, match="source: 'src/bot' is not a full path"):
        _agents({"bot": {**_RB, "source": "src/bot"}})
    with pytest.raises(ConfigError, match="because no user is named 'nouser-x7'"):
        _agents({"bot": {**_RB, "source": "~nouser-x7/src"}})
    with pytest.raises(ConfigError, match="source: '/src/a:b' holds a colon"):
        _agents({"bot": {**_RB, "source": "/src/a:b"}})
    with pytest.raises(ConfigError, match="source applies only with runtime"):
        _agents({"bot": {"image": "x", "command": ["bot"], "source": "/src/bot"}})
    for port in (0, 65536, True, "8501", 1.5):
        with pytest.raises(ConfigError, match="web_port: expected a port number"):
            _agents({"bot": {**_RB, "web_port": port}})


def test_agent_nul_names_the_key():
    with pytest.raises(ConfigError, match=r"^launch\.agents\.bot\.source: .*NUL"):
        _agents({"bot": {**_RB, "source": "/src/a\0b"}})
    with pytest.raises(ConfigError, match=r"^launch\.agents\.bot\.command: .*NUL"):
        _agents({"bot": {"runtime": "python", "command": ["a\0b"]}})


def test_agent_null_means_unset():
    a = _agents({"bot": {**_RB, "source": None, "image": None, "build": None, "api": None,
                         "model": None, "web_port": None, "mount_cwd": None,
                         "network": None, "mounts": None, "env": None}}).agents["bot"]
    assert a == cfgmod.LaunchAgentCfg(**_RB)


def test_agent_merges_with_the_container_block_like_a_client():
    cfg = _agents({"bot": {**_RB, "memory": "6G", "forward": [5432, 8000], "env": ["B=1"],
                           "mounts": ["~/a:ro"]}},
                  {"memory": "4G", "forward": [6379, 5432], "env": ["A"], "mounts": ["~/a:ro"],
                   "cpus": 2})
    view = cfg.for_target("agent-bot")
    assert (view.memory, view.cpus) == ("6G", 2)
    assert view.forward == [6379, 5432, 8000]
    assert view.env == ["A", "B=1"]
    assert view.mounts == ["~/a:ro"]
    assert view.enabled is True and view.packages == []


def test_agent_mount_cwd_follows_the_global_value_when_unset():
    from gmlx.container.settings import shares_cwd
    cfg = _agents({"bot": _RB, "nocwd": {**_RB, "mount_cwd": False}})
    assert cfg.for_target("agent-bot").mount_cwd is None
    assert shares_cwd("agent-bot", None, cfg.for_target("agent-bot")) is True
    assert shares_cwd("agent-nocwd", None, cfg.for_target("agent-nocwd")) is False
    cfg = _agents({"bot": _RB, "yes": {**_RB, "mount_cwd": True}}, {"mount_cwd": False})
    assert shares_cwd("agent-bot", None, cfg.for_target("agent-bot")) is False
    assert shares_cwd("agent-yes", None, cfg.for_target("agent-yes")) is True


def test_the_dependency_folder_is_kept_free():
    for spec in ["deps:/opt/agent", "deps:/opt/agent/venv", "deps://opt/agent/../agent"]:
        with pytest.raises(ConfigError, match=r"launch\.container\.volumes: .* is (at|inside) "
                                              r"/opt/agent, which holds"):
            _parse_launch({"container": {"volumes": [spec]}})
    for spec in ["~/a:/opt/agent", "~/a:/opt/agent/cache:ro"]:
        with pytest.raises(ConfigError, match=r"launch\.container\.mounts: .* is (at|inside) "
                                              r"/opt/agent, which holds"):
            _parse_launch({"container": {"mounts": [spec]}})
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot\.volumes: two volumes are at "
                                          r"/opt/agent"):
        _agents({"bot": {**_RB, "volumes": ["a:/opt/agent", "b:/opt/agent/"]}})
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot\.volumes: .* is inside"):
        _agents({"bot": {**_RB, "volumes": ["a:/opt/agent/venv"]}})
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot\.mounts: .* is at /opt/agent"):
        _agents({"bot": {**_RB, "mounts": ["~/a:/opt/agent"]}})
    # A share with no DST lands at its Mac path.
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot\.mounts: .* is inside"):
        _agents({"bot": {**_RB, "mounts": ["/opt/agent/x:ro"]}})
    # One configured volume at the folder takes the place of the implicit one.
    cfg = _agents({"bot": {**_RB, "volumes": ["deps:/opt/agent:64G"]}})
    assert cfg.for_target("agent-bot").volumes == ["deps:/opt/agent:64G"]


@pytest.mark.parametrize("name, prefix", [
    ("CONTAINER_APP_ROOT", "CONTAINER_"), ("GMLX_ENTRY_PASSWD", "GMLX_ENTRY_"),
    ("GMLX_CLIP_SOCK", "GMLX_CLIP_"), ("DYLD_INSERT_LIBRARIES", "DYLD_")])
def test_launch_env_refuses_the_reserved_prefixes(name, prefix):
    with pytest.raises(ConfigError, match=f"launch.container.env: {name} starts with "
                                          f"{prefix}, which .* reads"):
        _launch({"env": [f"{name}=x"]})
    with pytest.raises(ConfigError, match=f"clients.pi.env: {name} starts with"):
        _launch({"clients": {"pi": {"env": [name]}}})
    with pytest.raises(ConfigError, match=f"agents.bot.env: {name} starts with"):
        _agents({"bot": {**_RB, "env": [name]}})
    assert _launch({"env": ["GMLX_ENTRYPOINT", "CONTAINERS=1", "DYLDX"]})


def test_agent_merged_volumes_are_rechecked():
    with pytest.raises(ConfigError, match=r"launch\.agents\.bot\.volumes: volume data is used "
                                          r"at both /data and /other"):
        _agents({"bot": {**_RB, "volumes": ["data:/other"]}}, {"volumes": ["data:/data"]})


def test_for_target_views():
    cfg = _agents({"bot": _RB, "own": {**_RB, "volumes": ["deps:/opt/agent"]},
                   "img": {"image": "ghcr.io/x/bot", "command": ["bot"]},
                   "ent": {"build": "~/b", "command": "image"}},
                  {"clients": {"pi": {"memory": "6G"}}, "volumes": ["c:/c"]})
    assert cfg.for_target("pi") == cfg.container.for_client("pi")
    view = cfg.for_target("agent-bot")
    assert view.command == ["sh", "-c", cfgmod.AGENT_RUN_SCRIPT, "bot", "python", "-m",
                            "research_bot"]
    assert view.volumes == ["c:/c", "gmlx-agent-bot-uv:/opt/agent"]
    assert cfg.for_target("agent-own").volumes == ["c:/c", "deps:/opt/agent"]
    assert cfg.for_target("agent-img").command == ["bot"]
    assert cfg.for_target("agent-ent").command == "image"
    assert cfg.for_target("agent-img").volumes == ["c:/c"]
    for key in ("agent-none", "bot", "agent-", "runtime", "images"):
        with pytest.raises(KeyError):
            cfg.for_target(key)
    with pytest.raises(KeyError):
        cfg.container.for_client("agent-bot")
    with pytest.raises(KeyError):
        cfg.agent("pi")
    assert cfg.agent("agent-bot") is cfg.agents["bot"]
    assert cfg.targets() == [*cfgmod.LAUNCH_CLIENTS, "agent-bot", "agent-own", "agent-img",
                             "agent-ent"]
    assert cfgmod.agent_name("agent-bot") == "bot"
    assert cfgmod.agent_name("pi") is None and cfgmod.agent_name("agent-Bot") is None


@pytest.mark.parametrize("block, want", [
    # An agents key beside container does not decide a client's mode.
    ("launch:\n  agents:\n    bot: {runtime: python, command: [bot]}\n  container:\n"
     "    clients:\n      claude-code:\n        enabled: true\n", True),
    ("launch:\n  agents:\n    bot: {runtime: python, command: [bot]}\n", False),
    # A broken agent entry beside a client decides nothing for the client.
    ("launch:\n  agents:\n    bot: {bogus: 1}\n  container:\n    clients:\n"
     "      claude-code:\n        enabled: false\n", False),
    ("launch:\n  agents: 7\n", False),
    # An agents block one level too high may have meant launch.
    ("agents:\n  bot: {runtime: python, command: [bot]}\n", None),
    ("lauch:\n  agents:\n    bot: {runtime: python, command: [bot]}\n", None),
])
def test_launch_block_enables_with_an_agents_key(tmp_path, monkeypatch, block, want):
    cfg = tmp_path / ".config" / "gmlx" / "gmlx.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(block)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert cfgmod.launch_block_enables("claude-code") == (want, cfg)


def test_a_top_level_agents_block_asks_for_launch(tmp_path):
    with pytest.raises(ConfigError, match="unknown key agents. Did you mean launch: agents:"):
        build_config({"agents": {"bot": {}}})
    path = tmp_path / "gmlx.yaml"
    path.write_text("agents:\n  bot: {runtime: python, command: [bot]}\n")
    with pytest.raises(ConfigError, match="has an agents block at the top level. Did you mean "
                                          "launch: agents:"):
        cfgmod._launch_block(path)
    path.write_text("lauch:\n  agents:\n    bot: {runtime: python, command: [bot]}\n")
    with pytest.raises(ConfigError, match="unknown top-level key 'lauch' with an agents block "
                                          "under it. Did you mean launch"):
        cfgmod._launch_block(path)


def test_the_lenient_warning_names_agents():
    with pytest.warns(UserWarning, match="gmlx launch refuses every agent and any client that "
                                         "the block runs in a container, and runs the other "
                                         "clients on the Mac"):
        cfg = build_config({"launch": {"agents": {"bot": {"runtime": "python"}}}})
    assert cfg.launch.agents == {}


@pytest.mark.parametrize("spec", ["src/data", "./data", ".", "data:/data:ro", "../x:ro"])
def test_a_relative_share_in_the_config_is_refused(spec):
    """A relative path would name a folder under the current one, so the
    config would share another folder at each launch. A share in the config
    takes a full path or one that starts with ~, as an agent's source does."""
    for parse in (lambda: _parse_launch({"container": {"mounts": [spec]}}),
                  lambda: _parse_launch({"container": {"clients": {"pi": {"mounts": [spec]}}}}),
                  lambda: _agents({"bot": {**_RB, "mounts": [spec]}})):
        with pytest.raises(ConfigError, match=rf"mounts: {re.escape(repr(spec))} does not start "
                                              r"with a full path\. .*gmlx launch --mount\."):
            parse()
    with pytest.raises(ConfigError, match="because no user is named 'nouser-x7'"):
        _parse_launch({"container": {"mounts": ["~nouser-x7/src"]}})
    assert _launch({"mounts": ["~/a:ro", "/b:/c", "~:/h:ro"]}).mounts == [
        "~/a:ro", "/b:/c", "~:/h:ro"]


# --- image_models: a sibling block with its own keys and one id namespace ---

def _image_doc(**entry):
    base = {"path": "/m/z.gguf", "encoder": "/m/qwen3-4b.gguf",
            "vae": "/m/z-vae.gguf"}
    base.update(entry)
    return {"models": {"chat": {"path": "/m/chat.gguf"}},
            "image_models": {"zit": base}}


def test_image_models_parse_with_defaults():
    cfg = build_config(_image_doc())
    m = cfg.image_models["zit"]
    assert (m.path, m.encoder, m.vae) == ("/m/z.gguf", "/m/qwen3-4b.gguf",
                                          "/m/z-vae.gguf")
    assert m.family is None and m.encoder_mmproj is None
    assert m.variant is None
    assert m.adapters == () and m.defaults == {}
    assert m.encoder_release == "auto" and m.pin is False and m.ttl_s is None
    assert cfg.image == cfgmod.ImageServerCfg()
    assert cfg.image.url_ttl_s == 3600.0 and cfg.image.max_queue == 4
    assert cfg.defaults.image_model is None
    # An image entry never reaches the chat tables.
    assert "zit" not in cfg.models


def test_image_model_keys_are_strict():
    with pytest.raises(ConfigError, match="pinned"):
        build_config(_image_doc(pinned=True))
    with pytest.raises(ConfigError, match="needs `vae`"):
        build_config({"image_models": {"zit": {"path": "/m/z.gguf",
                                               "encoder": "/m/e.gguf"}}})
    with pytest.raises(ConfigError, match="encoder_release"):
        build_config(_image_doc(encoder_release="sometimes"))
    with pytest.raises(ConfigError, match="sampler"):
        build_config(_image_doc(defaults={"sampler": "dpmpp"}))
    with pytest.raises(ConfigError, match="scheduler"):
        build_config(_image_doc(defaults={"scheduler": "karras"}))
    with pytest.raises(ConfigError, match="size"):
        build_config(_image_doc(defaults={"size": "big"}))
    with pytest.raises(ConfigError, match="strength"):
        build_config(_image_doc(adapters=[{"path": "/a", "strength": "x"}]))
    with pytest.raises(ConfigError, match="variant: expected a string"):
        build_config(_image_doc(variant=1))


def test_image_model_defaults_and_adapters_normalize():
    cfg = build_config(_image_doc(
        defaults={"size": "768X1024", "steps": "8", "guidance": 1,
                  "sampler": "uni_pc_bh2", "negative_prompt": "blur"},
        adapters=["/a.safetensors", {"path": "/b.safetensors",
                                     "strength": 0.5}],
        ttl_s=None, pin=True))
    m = cfg.image_models["zit"]
    assert m.defaults == {"size": "768x1024", "steps": 8, "guidance": 1.0,
                          "sampler": "uni_pc_bh2", "negative_prompt": "blur"}
    assert m.adapters == (("/a.safetensors", 1.0), ("/b.safetensors", 0.5))
    assert m.ttl_s == 0.0 and m.pin is True


def test_an_image_adapter_entry_declares_its_schedule():
    """An adapter entry's sigmas, heads and size reach the resolved entry
    by its path, change no load, and a bad one is refused by place."""
    from gmlx.config import resolve_image_model

    doc = _image_doc(adapters=["/a.safetensors", {
        "path": "/b.safetensors", "sigmas": [1, 0.75, 0], "heads": "in_order",
        "size": "1024x1024"}])
    cfg = build_config(doc)
    m = cfg.image_models["zit"]
    assert m.adapters == (("/a.safetensors", 1.0), ("/b.safetensors", 1.0))
    assert m.adapter_schedules == (("/b.safetensors", {
        "sigmas": [1, 0.75, 0], "heads": "in_order", "size": "1024x1024"}),)
    rm = resolve_image_model("zit", cfg)
    assert rm.adapter_schedules == (("/b.safetensors", {
        "sigmas": [1, 0.75, 0], "heads": "in_order", "size": "1024x1024"}),)
    plain = resolve_image_model("zit", build_config(_image_doc(
        adapters=["/a.safetensors", "/b.safetensors"])))
    assert rm.load_signature() == plain.load_signature()
    with pytest.raises(ConfigError, match=r"image model 'zit'.adapters\[0\]: "
                       r"sigmas must not increase"):
        build_config(_image_doc(adapters=[{"path": "/a.safetensors",
                                           "sigmas": [0, 1]}]))
    with pytest.raises(ConfigError, match="heads"):
        build_config(_image_doc(adapters=[{"path": "/a.safetensors",
                                           "heads": "first"}]))


def test_image_model_int8_default_parses():
    """defaults.int8 takes the four settings, YAML's bare off among
    them."""
    m = build_config(_image_doc(defaults={"int8": "linears"})).image_models[
        "zit"]
    assert m.defaults == {"int8": "linears"}
    off = build_config(_image_doc(defaults={"int8": False})).image_models[
        "zit"]
    assert off.defaults == {"int8": "off"}
    with pytest.raises(ConfigError, match=r"defaults\.int8: expected one of "
                       r"off, attention, linears, all, got 'fast'"):
        build_config(_image_doc(defaults={"int8": "fast"}))


@pytest.mark.parametrize("where", ["models", "aliases", "assistants"])
def test_image_id_collision_is_a_config_error(where):
    doc = _image_doc()
    if where == "models":
        doc["models"]["zit"] = {"path": "/m/other.gguf"}
    elif where == "aliases":
        doc["aliases"] = {"zit": "chat"}
    else:
        doc["server"] = {"assistants": {"zit": {"model": "chat"}}}
    with pytest.raises(ConfigError, match="collides"):
        build_config(doc)


def test_image_id_with_at_is_refused():
    doc = _image_doc()
    doc["image_models"]["z@t"] = doc["image_models"].pop("zit")
    with pytest.raises(ConfigError, match="must not contain"):
        build_config(doc)


def test_shared_encoder_rules():
    doc = _image_doc(encoder="chat")
    cfg = build_config(doc)
    rm = cfgmod.resolve_image_model("zit", cfg)
    assert rm.encoder is None and rm.encoder_model == "chat"
    doc["models"]["chat"]["adapter"] = "/m/a.gguf"
    with pytest.raises(ConfigError, match="adapter"):
        build_config(doc)
    doc = _image_doc(encoder="chat", encoder_mmproj="/m/mm.gguf")
    with pytest.raises(ConfigError, match="encoder_mmproj"):
        build_config(doc)


def test_shared_encoder_brings_its_mmproj():
    doc = _image_doc(encoder="chat")
    doc["models"]["chat"]["mmproj"] = "/m/chat-mmproj.gguf"
    rm = cfgmod.resolve_image_model("zit", build_config(doc))
    assert rm.encoder_mmproj == "/m/chat-mmproj.gguf"


def test_resolve_image_model_and_signature(tmp_path):
    for name in ("z.gguf", "e.gguf", "v.gguf", "lora.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    doc = {"server": {"model_dirs": [str(tmp_path)],
                      "defaults": {"ttl_s": 120}},
           "image_models": {"zit": {"path": "z.gguf", "encoder": "e.gguf",
                                    "vae": "v.gguf",
                                    "adapters": ["lora.safetensors"]}}}
    cfg = build_config(doc)
    rm = cfgmod.resolve_image_model("zit", cfg)
    assert rm.path == str(tmp_path / "z.gguf")
    assert rm.encoder == str(tmp_path / "e.gguf")
    assert rm.adapters == ((str(tmp_path / "lora.safetensors"), 1.0),)
    assert rm.ttl_s == 120
    sig = rm.load_signature()
    assert rm.path in sig and rm.vae in sig and rm.adapters in sig
    doc["image_models"]["zit"]["defaults"] = {"steps": 4}
    assert cfgmod.resolve_image_model(
        "zit", build_config(doc)).load_signature() == sig
    # The int8 setting splits the load, off being the setting without it.
    doc["image_models"]["zit"]["defaults"] = {"int8": "off"}
    assert cfgmod.resolve_image_model(
        "zit", build_config(doc)).load_signature() == sig
    doc["image_models"]["zit"]["defaults"] = {"int8": "linears"}
    assert cfgmod.resolve_image_model(
        "zit", build_config(doc)).load_signature() != sig
    doc["image_models"]["zit"]["variant"] = "turbo"
    rv = cfgmod.resolve_image_model("zit", build_config(doc))
    assert rv.variant == "turbo" and rv.load_signature() != sig
    del doc["image_models"]["zit"]["variant"]
    doc["image_models"]["zit"]["adapters"] = []
    assert cfgmod.resolve_image_model(
        "zit", build_config(doc)).load_signature() != sig
    doc["image_models"]["zit"]["vae"] = "missing.gguf"
    with pytest.raises(cfgmod.MissingModelFile):
        cfgmod.resolve_image_model("zit", build_config(doc))


def test_server_image_block():
    cfg = build_config({"server": {"image": {
        "url_ttl_s": 60, "url_max_bytes": "2G", "max_queue": 0,
        "embed_metadata": True}}})
    assert cfg.image == cfgmod.ImageServerCfg(
        url_ttl_s=60.0, url_max_bytes=2 << 30, max_queue=0,
        embed_metadata=True)
    cfg = build_config({"server": {"image": {"steps_api": False,
                                             "steps_remote": True}}})
    assert (cfg.image.steps_api, cfg.image.steps_remote) == (False, True)
    base = build_config({}).image
    assert (base.steps_api, base.steps_remote) == (True, False)
    for bad in ({"steps_api": "yes"}, {"steps_remote": 1}):
        with pytest.raises(ConfigError, match=next(iter(bad))):
            build_config({"server": {"image": bad}})
    with pytest.raises(ConfigError, match="steps_api_x"):
        build_config({"server": {"image": {"steps_api_x": True}}})
    cfg = build_config({"server": {"image": {"tensor_cache_mb": 32,
                                             "adapter_cache_mb": 128}}})
    assert (cfg.image.tensor_cache_mb, cfg.image.adapter_cache_mb) == (32, 128)
    base = build_config({}).image
    assert (base.tensor_cache_mb, base.adapter_cache_mb) == (64, None)
    for bad in ({"tensor_cache_mb": 0}, {"adapter_cache_mb": -5},
                {"tensor_cache_mb": "lots"}):
        with pytest.raises(ConfigError, match=next(iter(bad))):
            build_config({"server": {"image": bad}})
    with pytest.raises(ConfigError, match="url_max_bytes"):
        build_config({"server": {"image": {"url_max_bytes": "lots"}}})
    with pytest.raises(ConfigError, match="max_queue"):
        build_config({"server": {"image": {"max_queue": -1}}})


def test_server_video_block():
    """server.video sets the job store of POST /v1/videos: two queued
    jobs, a day's life and 8 GiB by default; sizes read as bytes or as
    8G; a bad queue, life or size and an unknown key are refused naming
    the key."""
    assert build_config({}).video == cfgmod.VideoServerCfg(
        max_queue=2, job_ttl_s=86400.0, store_max_bytes=8 << 30)
    cfg = build_config({"server": {"video": {
        "max_queue": 0, "job_ttl_s": 600, "store_max_bytes": "8G"}}})
    assert cfg.video == cfgmod.VideoServerCfg(
        max_queue=0, job_ttl_s=600.0, store_max_bytes=8 << 30)
    cfg = build_config({"server": {"video": {"store_max_bytes": 1 << 20}}})
    assert cfg.video.store_max_bytes == 1 << 20
    for bad in ({"max_queue": -1}, {"max_queue": "two"}, {"job_ttl_s": 0},
                {"job_ttl_s": float("nan")}, {"job_ttl_s": float("inf")},
                {"store_max_bytes": "lots"},
                {"store_max_bytes": 0}, {"max_queue_x": 1}):
        with pytest.raises(ConfigError, match=next(iter(bad))):
            build_config({"server": {"video": bad}})


@pytest.mark.parametrize("block, key, value", [
    ("server:\n  max_models: {}\n", "server.max_models", "2.5"),
    ("server:\n  port: {}\n", "server.port", "8080.5"),
    ("server:\n  image:\n    max_queue: {}\n", "server.image.max_queue",
     "0.5"),
    ("server:\n  image:\n    tensor_cache_mb: {}\n",
     "server.image.tensor_cache_mb", "63.5"),
    ("server:\n  video:\n    max_queue: {}\n", "server.video.max_queue",
     "1.5"),
    ("talk:\n  max_tokens: {}\n", "talk.max_tokens", "200.5"),
    ("assistant:\n  memory:\n    top_k: {}\n", "assistant.memory.top_k",
     "4.5"),
    ("server:\n  max_models: {}\n", "server.max_models", ".inf"),
])
def test_a_whole_number_key_refuses_a_fraction(block, key, value):
    """A key that takes a whole number refuses a fraction, as YAML reads
    it, naming the key and the value, where it was cut to the whole
    number below it (server.image.max_queue 0.5 became no queue); a
    whole value written as 2.0 stays a whole number."""
    import yaml

    with pytest.raises(ConfigError) as e:
        build_config(yaml.safe_load(block.format(value)))
    assert str(e.value) == (f"{key}: expected a whole number, got "
                            f"{yaml.safe_load(value)!r}")
    whole = build_config(yaml.safe_load(block.format("2.0")))
    if key == "server.image.max_queue":
        assert whole.image.max_queue == 2


@pytest.mark.parametrize("key, value", [("max_queue", "0.5"),
                                        ("max_queue", "2.5"),
                                        ("store_max_bytes", "1073741824.5")])
def test_server_video_refuses_a_fraction_of_a_count(key, value):
    """A fraction for a count, as YAML reads it, is refused naming the
    key, where it was cut to the whole number below it: max_queue 0.5 was
    no queue at all. job_ttl_s takes fractions, and a size string such as
    1.5G is a size."""
    import yaml

    doc = yaml.safe_load(f"server:\n  video:\n    {key}: {value}\n")
    with pytest.raises(ConfigError, match=rf"server\.video\.{key}: "
                       "expected a whole number"):
        build_config(doc)
    cfg = build_config(yaml.safe_load(
        "server:\n  video:\n    job_ttl_s: 0.5\n    max_queue: 2.0\n"
        "    store_max_bytes: 1.5G\n"))
    assert cfg.video == cfgmod.VideoServerCfg(max_queue=2, job_ttl_s=0.5,
                                              store_max_bytes=3 << 29)


def test_server_video_round_trips_through_print_config():
    import yaml

    pytest.importorskip("gmlx.serve.server")
    from gmlx.serve import server as srv

    cfg = build_config({"server": {"video": {"max_queue": 5,
                                             "store_max_bytes": "1G"}}})
    doc = yaml.safe_load(srv._dump_cfg_yaml(cfg))
    assert doc["server"]["video"]["store_max_bytes"] == 1 << 30
    assert build_config(doc).video == cfg.video


def test_default_image_model_must_be_an_image_model():
    doc = _image_doc()
    doc["server"] = {"defaults": {"image_model": "zit"}}
    assert build_config(doc).defaults.image_model == "zit"
    doc["server"] = {"defaults": {"image_model": "chat"}}
    with pytest.raises(ConfigError, match="image_model"):
        build_config(doc)


def test_server_image_adapter_cache_mb_is_an_optional_cap():
    """server.image.adapter_cache_mb has no default: absent and null leave
    it unset, a positive number of MB sets the cap, and 0, -5 and a word
    are refused naming the key."""
    assert build_config({}).image.adapter_cache_mb is None
    cfg = build_config({"server": {"image": {"adapter_cache_mb": None}}})
    assert cfg.image.adapter_cache_mb is None
    cfg = build_config({"server": {"image": {"adapter_cache_mb": 256}}})
    assert cfg.image.adapter_cache_mb == 256
    for bad in (0, -5, "lots"):
        with pytest.raises(ConfigError, match="adapter_cache_mb"):
            build_config({"server": {"image": {"adapter_cache_mb": bad}}})


def test_print_config_writes_no_lora_cap_and_reads_back_none():
    """print-config writes the unset cap as null, which a --config read
    of the output leaves unset; a set cap writes its MB."""
    import yaml

    from gmlx.serve import server as srv

    cfg = build_config({})
    text = srv._dump_cfg_yaml(cfg)
    assert "    adapter_cache_mb: null\n" in text
    again = build_config(yaml.safe_load(text))
    assert again.image.adapter_cache_mb is None
    cfg = build_config({"server": {"image": {"adapter_cache_mb": 256}}})
    assert "    adapter_cache_mb: 256\n" in srv._dump_cfg_yaml(cfg)


def test_image_models_round_trip_through_print_config():
    import yaml

    from gmlx.serve import server as srv
    doc = _image_doc(adapters=[{"path": "/a.safetensors", "strength": 0.5},
                               {"path": "/b.safetensors",
                                "sigmas": [1.0, 0.5, 0.0], "size": "512x768"}],
                     defaults={"steps": 8})
    doc["server"] = {"image": {"max_queue": 2},
                     "defaults": {"image_model": "zit"}}
    cfg = build_config(doc)
    again = build_config(yaml.safe_load(srv._dump_cfg_yaml(cfg)))
    assert again.image_models == cfg.image_models
    assert again.image_models["zit"].adapter_schedules == (
        ("/b.safetensors", {"sigmas": [1.0, 0.5, 0.0], "size": "512x768"}),)
    assert again.image == cfg.image
    assert again.defaults.image_model == "zit"


def test_image_signature_carries_the_priced_defaults(tmp_path):
    """The entry books one image at its default size and guidance, so two
    ids that differ there are two entries with their own price."""
    for name in ("z.gguf", "e.gguf", "v.gguf"):
        (tmp_path / name).write_bytes(b"x")
    doc = {"server": {"model_dirs": [str(tmp_path)]},
           "image_models": {
               "small": {"path": "z.gguf", "encoder": "e.gguf", "vae": "v.gguf",
                         "defaults": {"size": "512x512"}},
               "big": {"path": "z.gguf", "encoder": "e.gguf", "vae": "v.gguf",
                       "defaults": {"size": "1024x1024"}},
               "guided": {"path": "z.gguf", "encoder": "e.gguf",
                          "vae": "v.gguf",
                          "defaults": {"size": "1024x1024", "guidance": 4}}}}
    cfg = build_config(doc)
    sigs = {i: cfgmod.resolve_image_model(i, cfg).load_signature()
            for i in ("small", "big", "guided")}
    assert len(set(sigs.values())) == 3


def test_defaults_preload_takes_an_image_id():
    doc = _image_doc()
    doc["server"] = {"defaults": {"preload": ["chat", "zit"]}}
    assert build_config(doc).defaults.preload == ["chat", "zit"]


def test_discovery_never_takes_an_image_id(monkeypatch):
    from gmlx.load import discovery

    seen = {}

    def scan(specs, dirs, *, known_ids, **kw):
        seen["ids"] = set(known_ids)
        return []

    monkeypatch.setattr(discovery, "scan_dirs", scan)
    doc = _image_doc()
    doc["discover"] = [{"dir": "/m"}]
    discovery.discovered_models(build_config(doc))
    assert {"chat", "zit"} <= seen["ids"]


# --- video_models: a sibling block with its own keys, in the same namespace ---

def _video_doc(**entry):
    base = {"path": "/m/h3.gguf", "encoder": "/m/qwen3vl-32b.gguf",
            "vae": "/m/video_vae.safetensors",
            "audio_vae": "/m/audio_vae.safetensors"}
    base.update(entry)
    return {"models": {"chat": {"path": "/m/chat.gguf"}},
            "video_models": {"h3": base}}


def test_video_models_parse_and_normalize():
    cfg = build_config(_video_doc(
        adapters=["/turbo.safetensors", {"path": "/b.safetensors",
                                         "strength": 0.5}],
        defaults={"steps": "8", "shift": 6, "size": "1344X768",
                  "seconds": 10, "int8": "all"}))
    m = cfg.video_models["h3"]
    assert (m.path, m.encoder, m.vae, m.audio_vae) == (
        "/m/h3.gguf", "/m/qwen3vl-32b.gguf", "/m/video_vae.safetensors",
        "/m/audio_vae.safetensors")
    assert (m.encoder_mmproj, m.tiny_vae, m.variant) == (None, None, None)
    assert m.adapters == (("/turbo.safetensors", 1.0), ("/b.safetensors", 0.5))
    assert m.defaults == {"steps": 8, "shift": 6.0, "size": "1344x768",
                          "seconds": 10.0, "int8": "all"}
    assert "h3" not in cfg.models and "h3" not in cfg.image_models


@pytest.mark.parametrize("entry,match", [
    ({"pin": True}, "pin"),
    ({"defaults": {"guidance": 4}}, "guidance"),
    ({"defaults": {"size": "1000x768"}}, "multiples of 32"),
    ({"defaults": {"steps": 0}}, "positive"),
    ({"defaults": {"steps": 4.9}}, "whole number"),
    ({"defaults": {"shift": float("nan")}}, "positive"),
    ({"defaults": {"int8": "int4"}},
     "defaults.int8: expected one of off, attention, linears, all, got "
     "'int4'"),
    ({"defaults": {"int8": True}},
     "defaults.int8: expected one of off, attention, linears, all, got "
     "True"),
    ({"variant": 1}, "variant: expected a string"),
    ({"adapters": [{"path": "/a", "strength": "x"}]}, "strength"),
    ({"upsampler": "nope"}, "`upsampler` 'nope' is not a model id"),
    ({"upsample": "yes"}, "upsample: expected true or false"),
    ({"upsample_prompt": 3}, "upsample_prompt: expected a string"),
])
def test_video_model_keys_and_defaults_are_strict(entry, match):
    with pytest.raises(ConfigError, match=match):
        build_config(_video_doc(**entry))


@pytest.mark.parametrize("seconds", [0.15, 15.1, 600])
def test_a_clip_length_past_the_frame_range_is_refused_at_load(seconds):
    with pytest.raises(ConfigError, match=r"defaults.seconds: expected "
                       r"0.208333 to 15.0833 seconds"):
        build_config(_video_doc(defaults={"seconds": seconds}))


@pytest.mark.parametrize("seconds", [0.2085, 5 / 24, 15.08, 362 / 24])
def test_a_clip_length_inside_the_frame_range_loads(seconds):
    cfg = build_config(_video_doc(defaults={"seconds": seconds}))
    assert cfg.video_models["h3"].defaults["seconds"] == seconds


def test_a_video_model_needs_its_four_files():
    doc = _video_doc()
    del doc["video_models"]["h3"]["audio_vae"]
    with pytest.raises(ConfigError, match="needs `audio_vae`"):
        build_config(doc)


@pytest.mark.parametrize("where", ["models", "image_models", "aliases"])
def test_video_id_collision_is_a_config_error(where):
    doc = _video_doc()
    if where == "aliases":
        doc["aliases"] = {"h3": "chat"}
    elif where == "models":
        doc["models"]["h3"] = {"path": "/m/other.gguf"}
    else:
        doc["image_models"] = {"h3": {
            "path": "/m/z.gguf", "encoder": "/m/e.gguf", "vae": "/m/v.gguf"}}
    with pytest.raises(ConfigError, match="collides"):
        build_config(doc)


def test_a_video_model_resolves_under_model_dirs(tmp_path):
    for name in ("h3.gguf", "enc.gguf", "v.safetensors", "a.safetensors",
                 "lora.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    doc = {"server": {"model_dirs": [str(tmp_path)]},
           "video_models": {"h3": {
               "path": "h3.gguf", "encoder": "enc.gguf",
               "vae": "v.safetensors", "audio_vae": "a.safetensors",
               "adapters": [{"path": "lora.safetensors", "strength": 0.8}],
               "variant": "fl2va"}}}
    rm = cfgmod.resolve_video_model("h3", build_config(doc))
    assert rm.path == str(tmp_path / "h3.gguf")
    assert rm.audio_vae == str(tmp_path / "a.safetensors")
    assert rm.adapters == ((str(tmp_path / "lora.safetensors"), 0.8),)
    assert (rm.tiny_vae, rm.variant) == (None, "fl2va")
    assert (rm.upsampler, rm.upsample, rm.upsample_prompt) == (None, True,
                                                               None)


def test_a_video_models_upsampler_and_its_prompt_resolve(tmp_path):
    """A video entry names its upsampler, a chat model id, and the guide
    it reads, found under model_dirs as the entry's files are."""
    (tmp_path / "guide.md").write_text("the guide")
    doc = _video_doc(upsampler="chat", upsample=False,
                     upsample_prompt="guide.md")
    doc["server"] = {"model_dirs": [str(tmp_path)]}
    rm = cfgmod.resolve_video_model("h3", build_config(doc))
    assert (rm.upsampler, rm.upsample, rm.upsample_prompt) == (
        "chat", False, str(tmp_path / "guide.md"))
    # An upsampler prices the entry's text rows, so naming one reloads it,
    # and another chat model does not.
    doc["models"]["chat2"] = {"path": "/m/chat2.gguf"}
    sig = {up: cfgmod.resolve_video_model("h3", build_config(
        {**doc, "video_models": {"h3": {**doc["video_models"]["h3"],
                                        "upsampler": up}}})).load_signature()
        for up in ("chat", "chat2", None)}
    assert sig["chat"] == sig["chat2"] != sig[None]


def test_the_int8_setting_of_a_video_entry_splits_its_load():
    """Two entries on the same files that differ only in defaults.int8
    load apart, each value its own load, and an entry without the key
    loads as one set to off."""
    sig = {a: cfgmod.resolve_video_model("h3", build_config(_video_doc(
        defaults={} if a is None else {"int8": a}))).load_signature()
        for a in (None, "off", "attention", "linears", "all")}
    assert sig[None] == sig["off"]
    assert len({sig[a] for a in ("off", "attention", "linears", "all")}) == 4
    assert sig["all"][-1] == "all"


@pytest.mark.parametrize("key", ["attention", "linears"])
def test_the_old_int8_keys_of_a_video_entry_are_refused_naming_int8(key):
    """defaults.attention, the unreleased key before the int8 setting,
    and a linears key are refused with the setting that replaces them."""
    with pytest.raises(ConfigError) as e:
        build_config(_video_doc(defaults={key: "int8"}))
    assert str(e.value).endswith(
        f"defaults.{key}: the int8 setting replaces it; set int8 to one of "
        "off, attention, linears, all")


def test_a_bare_yaml_off_is_the_int8_setting_off():
    """YAML reads a bare off as false: int8: off is the value off."""
    import yaml

    doc = _video_doc(**yaml.safe_load("defaults: {int8: off}"))
    assert build_config(doc).video_models["h3"].defaults["int8"] == "off"


def test_video_models_round_trip_through_print_config():
    import yaml

    from gmlx.serve import server as srv
    cfg = build_config(_video_doc(
        adapters=[{"path": "/a.safetensors", "strength": 0.5}],
        defaults={"steps": 8}, tiny_vae="/m/taeh3.safetensors",
        upsampler="chat", upsample_prompt="/m/guide.md"))
    again = build_config(yaml.safe_load(srv._dump_cfg_yaml(cfg)))
    assert again.video_models == cfg.video_models


def test_launch_client_version_and_sha256_validation():
    sha = "a" * 64
    cfg = _launch({"clients": {
        "pi": {"version": "1.9.2"},
        "omp": {"version": "19.5.0", "sha256": sha},
    }})
    assert cfg.for_client("pi").version == "1.9.2"
    assert cfg.for_client("omp").version == "19.5.0"
    assert cfg.for_client("omp").sha256 == sha

    with pytest.raises(ConfigError, match="not latest"):
        _launch({"clients": {"pi": {"version": "latest"}}})
    with pytest.raises(ConfigError, match="version applies only to the image gmlx builds"):
        _launch({"clients": {"pi": {"image": "debian:12", "version": "1.9.2"}}})
    with pytest.raises(ConfigError, match="sha256 requires version"):
        _launch({"clients": {"omp": {"sha256": sha}}})
    with pytest.raises(ConfigError, match="version also requires sha256"):
        _launch({"clients": {"omp": {"version": "19.5.0"}}})
    with pytest.raises(ConfigError, match="sha256 applies only to release-binary clients"):
        _launch({"clients": {"pi": {"version": "1.9.2", "sha256": sha}}})
    with pytest.raises(ConfigError, match="64-character lowercase hex sha256"):
        _launch({"clients": {"omp": {"version": "19.5.0", "sha256": "ABCD"}}})


def test_node_runtime_agent_uses_node_script_and_volume():
    cfg = _agents({"jsbot": {"runtime": "node", "command": ["index.ts"]}})
    view = cfg.for_target("agent-jsbot")
    assert view.command == ["sh", "-c", cfgmod.AGENT_NODE_RUN_SCRIPT, "jsbot", "index.ts"]
    assert "gmlx-agent-jsbot-node:/opt/agent" in view.volumes


def test_launch_env_normalizes_whitespace_around_key():
    cfg = _launch({"env": [" FOO =bar", " BAZ "]})
    assert cfg.env == ["FOO=bar", "BAZ"]
