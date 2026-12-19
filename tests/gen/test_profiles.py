#!/usr/bin/env python3
"""Built-in family profile table: shape invariants, arch mapping, intent
fallback, and the describe() surface the docs test keys off. Pure CPU."""
from __future__ import annotations

import pytest

import gmlx.gen.profiles as profiles
from gmlx.config import SAMPLING_KEYS
from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE


# Table shape
def test_every_arch_is_a_real_gguf_arch():
    """A typo'd arch string would silently never match - tripwire against the
    loader's own arch table."""
    known = set(GGUF_ARCH_TO_MODEL_TYPE)
    for key, fam in profiles.FAMILIES.items():
        unknown = set(fam["arches"]) - known
        assert not unknown, f"family {key!r} maps unknown arches {sorted(unknown)}"


def test_arches_disjoint_across_families():
    seen: dict = {}
    for key, fam in profiles.FAMILIES.items():
        for arch in fam["arches"]:
            assert arch not in seen, f"{arch} in both {seen[arch]} and {key}"
            seen[arch] = key


def test_group_sampling_keys_are_valid():
    """Every sampling key any family/intent sets must be a real profile
    sampling key, or resolve_model would inject a knob the server drops."""
    for row in profiles.describe():
        groups = [row["base"], *row["intents"].values()]
        for g in groups:
            bad = set(g.get("sampling", {})) - SAMPLING_KEYS
            assert not bad, f"family {row['family']!r} sets unknown {sorted(bad)}"


def test_group_shapes():
    for key, fam in profiles.FAMILIES.items():
        assert set(fam) == {"label", "arches", "base", "intents"}
        for g in (fam["base"], *fam["intents"].values()):
            assert set(g) <= {"sampling", "chat_template_kwargs"}, (key, g)


def test_default_family_defines_core_intents():
    assert {"coding", "creative", "instruct"} <= set(
        profiles.FAMILIES["default"]["intents"])
    assert {"coding", "creative", "instruct",
            "reasoning-low", "reasoning-medium",
            "reasoning-high"} <= profiles.BUILTIN_INTENTS


def test_families_never_set_max_tokens():
    for row in profiles.describe():
        for g in (row["base"], *row["intents"].values()):
            assert "max_tokens" not in g.get("sampling", {})


# detect_family
@pytest.mark.parametrize("arch,family", [
    ("qwen35", "qwen3.6"), ("qwen35moe", "qwen3.6"), ("qwen3next", "qwen3.6"),
    ("qwen3", "qwen3"), ("qwen3moe", "qwen3"),
    ("qwen2", "qwen2.5"),
    ("gemma4", "gemma"), ("gemma3", "gemma"), ("diffusion-gemma", "gemma"),
    ("gpt-oss", "gpt-oss"),
    ("glm4moe", "glm"), ("glm-dsa", "glm"),
    ("glm5-next", "glm"), ("glm5next", "glm"),
    ("deepseek2", "deepseek"), ("deepseek4", "deepseek"),
    ("minimax-m2", "minimax"),
    ("minimax-m3", "minimax-m3"),
    ("nemotron_h_moe", "nemotron"),
    ("hunyuan-moe", "hunyuan"),
    ("kimi-k3", "kimi"),
    ("flint", "flint"),
    ("ricursive", "default"),     # the card and repo give no sampling
    ("llama", "llama"), ("smollm3", "llama"),
    ("mistral3", "mistral"),
    ("phi3", "default"),          # no card entry -> generic
    ("no-such-arch", "default"),
    (None, "default"),
    ("", "default"),
])
def test_detect_family(arch, family):
    assert profiles.detect_family(arch) == family


def test_detect_family_ignores_name_without_refinements():
    assert profiles.detect_family("gemma4", name="whatever") == "gemma"


# Intent resolution / fallback
def test_every_family_resolves_every_intent():
    for key in profiles.FAMILIES:
        intents = profiles.family_intents(key)
        assert set(intents) == set(profiles.BUILTIN_INTENTS)


def test_intent_without_card_value_resolves_to_base():
    """Gemma defines no coding point on purpose (the card says low temperature
    is harmful) - @coding on a gemma model must equal its base."""
    assert profiles.groups_for("gemma", "coding") == profiles.groups_for("gemma")
    assert profiles.groups_for("gemma")["sampling"]["temperature"] == 1.0
    assert profiles.groups_for("gemma")["sampling"]["top_k"] == 64


def test_intent_delta_merges_over_base():
    g = profiles.groups_for("qwen3.6", "coding")
    assert g["sampling"]["temperature"] == 0.6
    assert g["sampling"]["top_p"] == 0.95      # inherited from base
    g = profiles.groups_for("qwen3.6", "instruct")
    assert g["sampling"]["presence_penalty"] == 1.5
    assert g["chat_template_kwargs"] == {"enable_thinking": False}


def test_gpt_oss_reasoning_intents():
    base = profiles.groups_for("gpt-oss")
    assert base["sampling"] == {
        "temperature": 1.0, "top_p": 1.0,
        "thinking_start_token": "<|start|>assistant<|channel|>analysis<|message|>",
        "thinking_end_token": "<|end|>"}
    assert "top_k" not in base["sampling"]     # card: disable top_k
    hi = profiles.groups_for("gpt-oss", "reasoning-high")
    assert hi["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert hi["sampling"] == base["sampling"]


def test_minimax_m3_thinking_tokens():
    s = profiles.groups_for("minimax-m3")["sampling"]
    assert (s["thinking_start_token"], s["thinking_end_token"]) == (
        "<mm:think>", "</mm:think>")
    assert "thinking_start_token" not in profiles.groups_for("minimax")["sampling"]


def test_nemotron_intents():
    base = profiles.groups_for("nemotron")
    off = profiles.groups_for("nemotron", "instruct")
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert off["sampling"] == base["sampling"]
    med = profiles.groups_for("nemotron", "reasoning-medium")
    assert med["chat_template_kwargs"] == {"medium_effort": True}
    assert profiles.groups_for("nemotron", "reasoning-high") == base


def test_hy4_flash_card_sampling_and_effort_levels():
    """The model card's temperature 0.9 and top_p 1.0, and the template's
    levels: it thinks at high unless told, takes max, and thinking off is
    its no_think."""
    from gmlx.tui.reasoning import map_thinking_controls

    assert profiles.detect_family("hy_v4_flash", "Hy4-flash") == "hy4-flash"
    assert profiles.detect_family("hyv4", "Hy4-preview") == "hy4"
    base = profiles.groups_for("hy4-flash")
    assert base["sampling"]["temperature"] == 0.9
    assert base["sampling"]["top_p"] == 1.0
    assert "chat_template_kwargs" not in base
    top = profiles.groups_for("hy4-flash", "reasoning-max")
    assert top["chat_template_kwargs"] == {"reasoning_effort": "max"}
    # Hy4-preview's template raises on max, so it has no such intent.
    assert profiles.groups_for("hy4", "reasoning-max") == \
        profiles.groups_for("hy4")
    # The released template's level check.
    template = ("{%- if not reasoning_effort is defined %}"
                "{%- set reasoning_effort = 'high' %}"
                "{%- elif reasoning_effort not in "
                "['max', 'high', 'low', 'no_think'] %}{%- endif %}")
    assert map_thinking_controls({}, thinking="off", template=template) == {
        "reasoning_effort": "no_think"}
    assert map_thinking_controls(
        {}, thinking="on", reasoning_effort="max", template=template) == {
            "reasoning_effort": "max"}


def test_kimi_reasoning_intents_and_thinking_tokens():
    base = profiles.groups_for("kimi")
    assert base["sampling"]["temperature"] == 1.0
    assert base["sampling"]["top_p"] == 0.95
    # XTML section markers reach the server's think-tag plumbing.
    assert base["sampling"]["thinking_start_token"] == "<|open|>think<|sep|>"
    assert base["sampling"]["thinking_end_token"] == "<|close|>think<|sep|>"
    # K3's template variable is thinking_effort (low/high/max; no medium).
    hi = profiles.groups_for("kimi", "reasoning-high")
    assert hi["chat_template_kwargs"] == {"thinking_effort": "high"}
    mx_ = profiles.groups_for("kimi", "reasoning-max")
    assert mx_["chat_template_kwargs"] == {"thinking_effort": "max"}
    # reasoning-medium has no kimi card value -> resolves to base.
    assert profiles.groups_for("kimi", "reasoning-medium") == base


def test_unknown_family_and_intent_fall_back():
    assert profiles.family_base(None) == profiles.FAMILIES["default"]["base"]
    assert profiles.family_base("martian") == profiles.FAMILIES["default"]["base"]
    assert (profiles.groups_for("qwen3.6", "no-such-intent")
            == profiles.groups_for("qwen3.6"))


def test_default_coding_and_creative_deltas():
    assert profiles.groups_for("default", "coding")["sampling"]["temperature"] == 0.3
    creative = profiles.groups_for("default", "creative")["sampling"]
    assert creative["temperature"] == 1.0 and creative["min_p"] == 0.05


# describe()
def test_describe_complete():
    rows = profiles.describe()
    assert {r["family"] for r in rows} == set(profiles.FAMILIES)
    for r in rows:
        assert set(r["intents"]) == set(profiles.BUILTIN_INTENTS)
        assert r["label"]


def test_muse_glimmer_family_carries_the_atem_think_markers_and_four_levels():
    """The model card's four reasoning levels map onto the template's own
    ``reasoning_strength`` spelling, and the base sampling seeds the open-think
    detector with the ATEM header rather than the '<think>' default."""
    from gmlx.gen.profiles import FAMILIES

    fam = FAMILIES["muse"]
    assert fam["arches"] == ("muse-glimmer",)
    s = fam["base"]["sampling"]
    assert s["thinking_start_token"] == "<|start|>assistant to=self<|message|>"
    assert s["thinking_end_token"] == "<|eom|>"
    levels = {
        name.split("-", 1)[1]: spec["chat_template_kwargs"]["reasoning_strength"]
        for name, spec in fam["intents"].items()
    }
    assert levels == {"low": "low", "medium": "medium",
                      "high": "high", "xhigh": "xhigh"}


def test_muse_spark_family_copies_the_header_and_spells_reasoning_effort():
    """Spark is its own family: the base copies the GGUF header's sampling
    (top_p 1.0, not Glimmer's 0.95), and the four levels use the template's
    reasoning_effort spelling."""
    fam = profiles.FAMILIES["muse-spark"]
    assert profiles.detect_family("muse-spark") == "muse-spark"
    assert profiles.detect_family("muse-glimmer") == "muse"
    assert fam["base"]["sampling"] == {
        "temperature": 1.0, "top_p": 1.0, "top_k": 64,
        "thinking_start_token": "<|start|>assistant to=self<|message|>",
        "thinking_end_token": "<|eom|>"}
    levels = {
        name.split("-", 1)[1]: spec["chat_template_kwargs"]["reasoning_effort"]
        for name, spec in fam["intents"].items()
    }
    assert levels == {"low": "low", "medium": "medium",
                      "high": "high", "xhigh": "xhigh"}


def test_muse_glimmer_1_5_refines_off_muse_and_spells_reasoning_effort():
    """Muse Glimmer 1.5 shares the muse-glimmer arch and sampling point, while
    its chat template takes reasoning_effort instead of reasoning_strength."""
    assert profiles.detect_family("muse-glimmer", "Muse-Glimmer-1.5-30B") == "muse-1.5"
    assert profiles.detect_family("muse-glimmer", "Muse-Glimmer-30B") == "muse"
    assert profiles.detect_family("muse-glimmer", None) == "muse"
    fam = profiles.FAMILIES["muse-1.5"]
    assert fam["base"]["sampling"] == profiles.FAMILIES["muse"]["base"]["sampling"]
    levels = {
        name.split("-", 1)[1]: spec["chat_template_kwargs"]["reasoning_effort"]
        for name, spec in fam["intents"].items()
    }
    assert levels == {"low": "low", "medium": "medium",
                      "high": "high", "xhigh": "xhigh"}


def test_kimi_k2_refines_off_the_deepseek_arch():
    """K2.5/K2.7 convert to 'deepseek2' but ship Moonshot's card (t=1.0), so the
    general.name refinement has to split them off DeepSeek's t=0.6 while
    leaving real DeepSeek conversions - and a nameless GGUF - alone."""
    assert profiles.detect_family("deepseek2", "Kimi-K2.7-Code") == "kimi-k2"
    assert profiles.detect_family("deepseek2", "Kimi-K2.5") == "kimi-k2"
    assert profiles.detect_family("deepseek2", "DeepSeek-V3") == "deepseek"
    assert profiles.detect_family("deepseek2", None) == "deepseek"
    # K3 is its own arch and keeps its own family.
    assert profiles.detect_family("kimi-k3", "Kimi-K3") == "kimi"
    s = profiles.family_base("kimi-k2")["sampling"]
    assert s["temperature"] == 1.0 and s["top_p"] == 0.95


def test_kimi_k2_has_no_reasoning_intents():
    """K2.7 forces thinking on - the template opens a bare '<think>' after the
    generation prompt - so there is no effort knob to address."""
    assert profiles.FAMILIES["kimi-k2"]["intents"] == {}
    assert profiles.FAMILIES["kimi-k2"]["arches"] == ()
