"""Qwen4 chat format: the compact think block, the reasoning effort the
template takes, the tool role and the Qwen3-Coder tool calls. The
template is llama.cpp's models/templates/Qwen4-35B-A3B.jinja. CPU-only."""
from __future__ import annotations

import importlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from gmlx.tui.reasoning import (
    effort_dialect,
    map_thinking_controls,
    off_by_budget,
    qwen4_effort,
    qwen4_levels,
    qwen4_template,
)

TEMPLATE = (Path(__file__).parents[1] / "fixtures"
            / "qwen4_template.jinja").read_text()
QWEN35 = (Path(__file__).parents[1] / "fixtures"
          / "qwen35_template.jinja").read_text()
# A custom template that adds a medium level, as people do for Qwen3.8.
MEDIUM = TEMPLATE.replace("('xhigh', 'high', 'low', 'off')",
                          "('xhigh', 'high', 'medium', 'low', 'off')")
TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"},
                                  "days": {"type": "integer"}}}}}


def _render(messages=None, template=TEMPLATE, **kwargs):
    out = render_jinja_template(
        [messages or [{"role": "user", "content": "Hi"}]],
        chat_template=template, add_generation_prompt=True, **kwargs)
    rendered = out[0] if isinstance(out, tuple) else out
    return rendered[0] if isinstance(rendered, list) else rendered


def test_the_template_is_recognized():
    assert qwen4_template(TEMPLATE)
    assert effort_dialect(TEMPLATE)[1] == "off"
    assert not qwen4_template(QWEN35)
    # Off is an effort level here, not a thinking budget of 0.
    assert not off_by_budget("off", TEMPLATE)


def test_generation_prompt_opens_a_compact_think_block():
    assert _render().endswith("<|im_start|>assistant\n<think>")
    assert _render(enable_thinking=False).endswith(
        "<|im_start|>assistant\n<think></think>")
    assert _render(reasoning_effort="off").endswith("<think></think>")
    assert "Reasoning effort is set to high." in _render()
    assert "Reasoning effort is set to low." in _render(reasoning_effort="low")


@pytest.mark.parametrize("value, want", [
    ("high", "high"), (" XHIGH ", "xhigh"), ("low", "low"), ("off", "off"),
    ("none", "off"), ("disabled", "off"), ("false", "off"), ("0", "off"),
])
def test_effort_values_the_template_takes(value, want):
    assert qwen4_effort(value, TEMPLATE) == want
    _render(reasoning_effort=want)


@pytest.mark.parametrize("value", ["medium", "minimal", "max", "", 0.5, True])
def test_effort_values_the_template_refuses(value):
    with pytest.raises(ValueError, match="supported levels: off, low, high, "
                                         "xhigh"):
        qwen4_effort(value, TEMPLATE)


def test_the_levels_come_from_the_template():
    """llama.cpp probes the template for its levels: a custom template that
    adds one gets it, and the stock levels still pass."""
    assert qwen4_levels(TEMPLATE) == ["off", "low", "high", "xhigh"]
    assert qwen4_levels(MEDIUM) == ["off", "low", "medium", "high", "xhigh"]
    assert qwen4_effort("medium", MEDIUM) == "medium"
    out = map_thinking_controls({}, None, "medium", MEDIUM)
    assert out == {"reasoning_effort": "medium", "enable_thinking": True}
    assert "set to medium." in _render(template=MEDIUM, **out)


def test_the_template_refuses_a_switch_that_disagrees_with_the_effort():
    with pytest.raises(jinja2.exceptions.TemplateError):
        _render(enable_thinking=True, reasoning_effort="off")
    with pytest.raises(jinja2.exceptions.TemplateError):
        _render(enable_thinking=False, reasoning_effort="high")


@pytest.mark.parametrize("thinking, effort, want", [
    ("off", None, {"enable_thinking": False, "reasoning_effort": "off"}),
    ("on", None, {"enable_thinking": True}),
    (None, "low", {"enable_thinking": True, "reasoning_effort": "low"}),
    (None, "none", {"enable_thinking": False, "reasoning_effort": "off"}),
    # An explicit effort wins over the switch, as on Inkling.
    ("off", "low", {"enable_thinking": True, "reasoning_effort": "low"}),
    ("on", "off", {"enable_thinking": False, "reasoning_effort": "off"}),
])
def test_controls_map_to_kwargs_the_template_takes(thinking, effort, want):
    out = map_thinking_controls({}, thinking, effort, TEMPLATE)
    assert out == want
    _render(**out)


def test_an_unknown_effort_is_dropped_with_a_warning():
    heard = []
    assert map_thinking_controls({}, None, "medium", TEMPLATE,
                                 warn=heard.append) == {}
    assert heard


@pytest.mark.parametrize("start", [
    {"enable_thinking": False, "reasoning_effort": "off"},
    {"reasoning_effort": "off"},
])
def test_slash_thinking_turns_an_off_effort_back_on(start):
    import gmlx.tui.chat as chat

    state = SimpleNamespace(
        assistant_brain=None, template_kwargs=dict(start),
        thinking_budget=None, thinking_off_budget=False,
        thinking_prefill="", template_text=TEMPLATE)
    chat._slash_thinking("/thinking", "on", state)
    assert _render(**state.template_kwargs).endswith("<think>")
    chat._slash_thinking("/thinking", "off", state)
    assert _render(**state.template_kwargs).endswith("<think></think>")
    chat._slash_thinking("/thinking", "default", state)
    assert _render(**state.template_kwargs).endswith("<think>")
    # A level the user picked stays through /thinking on.
    state.template_kwargs["reasoning_effort"] = "low"
    chat._slash_thinking("/thinking", "on", state)
    assert "set to low." in _render(**state.template_kwargs)


@pytest.fixture
def served(monkeypatch):
    """The serve path a request takes to the template: mlx-vlm's arg
    builder, the profile and request controls stashed over it, then the
    patched ``to_template_kwargs``. Returns ``run(profile, **body)``, the
    kwargs the render gets."""
    from gmlx.serve.patches import chat_behavior as cb

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    rn = importlib.import_module(
        "gmlx._vendor.mlx_vlm.server.request_normalization")
    schemas = importlib.import_module("gmlx._vendor.mlx_vlm.server.schemas")
    monkeypatch.delenv("MLX_VLM_ENABLE_THINKING", raising=False)
    monkeypatch.setattr(gen.GenerationArguments, "to_template_kwargs",
                        gen.GenerationArguments.to_template_kwargs)
    # Only the to_template_kwargs half: run() stashes the kwargs itself, and
    # the route transform would outlive this test.
    monkeypatch.setattr(cb, "_install_gen_args_transform",
                        lambda *a, **k: None)
    cb.install_chat_template_kwargs()

    def run(profile=None, template=TEMPLATE, **body):
        proc = SimpleNamespace(chat_template=template)
        spec = SimpleNamespace(sampling={}, **{
            "chat_template_kwargs": None, "thinking": None,
            "reasoning_effort": None, **(profile or {})})
        monkeypatch.setattr(cb.serving, "get_active_spec", lambda: spec)
        req = schemas.ChatRequest(
            model="m", messages=[{"role": "user", "content": "Hi"}], **body)
        args = cb._stash_template_kwargs(rn._build_gen_args(req, proc), req,
                                         proc)
        return {k: v for k, v in args.to_template_kwargs().items()
                if k in ("enable_thinking", "reasoning_effort")}

    return run


OFF = {"reasoning_effort": "off"}


@pytest.mark.parametrize("profile, body, effort, thinking", [
    (None, {}, None, None),
    (None, {"reasoning_effort": "off"}, "off", False),
    (None, {"reasoning_effort": "none"}, "off", False),
    (None, {"reasoning_effort": "xhigh"}, "xhigh", True),
    (None, {"enable_thinking": False}, "off", False),
    (None, {"thinking": {"type": "disabled"}}, "off", False),
    (None, {"chat_template_kwargs": {"enable_thinking": False}}, "off", False),
    # A request's switch beats the profile's effort or switch.
    (OFF, {"enable_thinking": True}, None, True),
    (OFF, {"thinking": "on"}, None, True),
    ({"thinking": "off"}, {"enable_thinking": True}, None, True),
    ({"thinking": "off"}, {"thinking": "on"}, None, True),
    ({"chat_template_kwargs": OFF}, {"enable_thinking": True}, None, True),
    ({"reasoning_effort": "low"}, {"thinking": "off"}, "off", False),
    # The request's effort beats any switch.
    ({"thinking": "off"}, {"reasoning_effort": "high"}, "high", True),
    (None, {"enable_thinking": False, "reasoning_effort": "high"}, "high",
     True),
])
def test_serve_resolves_one_consistent_pair(served, profile, body, effort,
                                            thinking):
    out = served(profile, **body)
    assert out.get("reasoning_effort") == effort
    assert out.get("enable_thinking") == thinking
    _render(**out)


_PROFILES = [None, OFF, {"reasoning_effort": "high"}, {"thinking": "off"},
             {"thinking": "on"}, {"chat_template_kwargs": OFF},
             {"chat_template_kwargs": {"enable_thinking": False}}]
_BODIES = [{}, *({"enable_thinking": v} for v in (True, False)),
           *({"thinking": v} for v in ("on", "off")),
           *({"reasoning_effort": v} for v in ("off", "none", "low", "xhigh")),
           {"chat_template_kwargs": {"enable_thinking": True}},
           {"chat_template_kwargs": OFF}]


@pytest.mark.parametrize("profile, body",
                         list(itertools.product(_PROFILES, _BODIES)))
def test_no_resolved_pair_makes_the_template_raise(served, profile, body):
    _render(**served(profile, **body))


def test_serve_refuses_an_effort_the_template_would_refuse(served):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        served(reasoning_effort="medium")
    assert err.value.status_code == 400
    assert "supported levels: off, low, high, xhigh" in err.value.detail


def test_serve_takes_a_level_a_custom_template_adds(served):
    out = served(template=MEDIUM, reasoning_effort="medium")
    assert out == {"reasoning_effort": "medium", "enable_thinking": True}
    _render(template=MEDIUM, **out)


# Custom templates that spell thinking off otherwise: with no off level,
# with "none" as off, and one the bare user-turn probe cannot render.
NO_OFF = TEMPLATE.replace("('xhigh', 'high', 'low', 'off')",
                          "('xhigh', 'high', 'medium', 'low')")
NONE_OFF = TEMPLATE.replace("'off'", "'none'")
NEEDS_SYSTEM = ("{%- if messages[0].role != 'system' -%}"
                "{{- raise_exception('a system message is required') -}}"
                "{%- endif -%}" + TEMPLATE)


@pytest.mark.parametrize("body", [
    {"enable_thinking": False}, {"thinking": "off"},
    {"reasoning_effort": "off"}, {"reasoning_effort": "none"},
])
def test_thinking_off_on_a_template_with_no_off_level(served, body):
    assert qwen4_levels(NO_OFF) == ["low", "medium", "high", "xhigh"]
    out = served(template=NO_OFF, **body)
    assert out == {"enable_thinking": False}
    assert _render(template=NO_OFF, **out).endswith("<think></think>")


@pytest.mark.parametrize("template", [NO_OFF, NEEDS_SYSTEM])
def test_an_off_effort_beats_the_switch_with_no_off_level(template):
    for effort in ("off", "none"):
        out = map_thinking_controls({}, "on", effort, template)
        assert out == {"enable_thinking": False}


def test_thinking_off_on_a_template_that_spells_off_none(served):
    assert effort_dialect(NONE_OFF)[1] == "none"
    assert qwen4_effort("off", NONE_OFF) == "none"
    for body in ({"reasoning_effort": "none"}, {"reasoning_effort": "off"},
                 {"enable_thinking": False}):
        out = served(template=NONE_OFF, **body)
        assert out == {"enable_thinking": False, "reasoning_effort": "none"}
        assert _render(template=NONE_OFF, **out).endswith("<think></think>")


def test_a_template_the_probe_cannot_render_takes_any_level():
    assert qwen4_levels(NEEDS_SYSTEM) == []
    assert qwen4_effort("medium", NEEDS_SYSTEM) == "medium"


def test_a_none_effort_keeps_an_explicit_switch_off(served):
    out = served(reasoning_effort="none", enable_thinking=False)
    assert out == {"enable_thinking": False, "reasoning_effort": "off"}


def test_tool_results_are_their_own_turn():
    out = _render([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "get_weather", "arguments": {"city": "Paris"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ], tools=[TOOL])
    assert ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
            "</parameter>\n</function>\n</tool_call><|im_end|>") in out
    assert "<|im_start|>tool\nsunny\n<|im_end|>\n" in out
    # A past turn's reasoning renders back inside a compact block.
    out = _render([{"role": "user", "content": "a"},
                   {"role": "assistant", "content": "b",
                    "reasoning_content": "think"},
                   {"role": "user", "content": "c"}])
    assert "<|im_start|>assistant\n<think>think</think>b<|im_end|>" in out


def _split(prompt: str, output: str):
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    state = rs.ThinkingStreamState(
        rs.prompt_has_open_thinking(prompt, True, "<think>", "</think>"),
        "<think>", "</think>")
    reasoning, content = [], []
    for i in range(0, len(output), 3):
        d = state.feed(output[i:i + 3], last=i + 3 >= len(output))
        reasoning.append(d.reasoning or "")
        content.append(d.content or "")
    return "".join(reasoning), "".join(content)


def test_the_stream_splits_reasoning_from_content():
    reasoning, content = _split(_render(), "I'm\nthinking</think>Hello!")
    assert (reasoning, content) == ("I'm\nthinking", "Hello!")
    reasoning, content = _split(_render(enable_thinking=False), "Hello!")
    assert (reasoning, content) == ("", "Hello!")


def test_a_call_after_reasoning_parses_as_qwen3_coder():
    from gmlx._vendor.mlx_vlm.tools import process_tool_calls, registry

    assert registry._infer_tool_parser(TEMPLATE) == "qwen3_coder"
    _, content = _split(_render(tools=[TOOL]), (
        "Check it.</think><tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n"
        "</parameter>\n</function>\n</tool_call>"))
    result = process_tool_calls(content, registry.load_tool_module(
        "qwen3_coder"), [TOOL])
    assert len(result.calls) == 1
    function = result.calls[0]["function"]
    assert function["name"] == "get_weather"
    assert json.loads(function["arguments"]) == {"city": "Paris", "days": 2}
