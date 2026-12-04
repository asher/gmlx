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
    qwen4_template,
)

TEMPLATE = (Path(__file__).parents[1] / "fixtures"
            / "qwen4_template.jinja").read_text()
QWEN35 = (Path(__file__).parents[1] / "fixtures"
          / "qwen35_template.jinja").read_text()
TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"},
                                  "days": {"type": "integer"}}}}}


def _render(messages=None, **kwargs):
    out = render_jinja_template(
        [messages or [{"role": "user", "content": "Hi"}]],
        chat_template=TEMPLATE, add_generation_prompt=True, **kwargs)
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
    assert qwen4_effort(value) == want
    _render(reasoning_effort=want)


@pytest.mark.parametrize("value", ["medium", "minimal", "max", "", 0.5, True])
def test_effort_values_the_template_refuses(value):
    with pytest.raises(ValueError):
        qwen4_effort(value)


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


def _stash(profile=None, req_kw=None, effort=None, switch=None,
           request_switch=False):
    """The serve resolution: ``_dialect_effort_kwargs`` then the switch
    following the effort. Returns the template kwargs as the render gets
    them (``args`` fields first, ``merged`` on top)."""
    from gmlx.serve.patches.chat_behavior import (
        _dialect_effort_kwargs,
        _switch_follows_effort,
    )

    request = SimpleNamespace(chat_template_kwargs=req_kw)
    args = SimpleNamespace(reasoning_effort=effort,
                           enable_thinking=True if switch is None else switch)
    merged = {**(profile or {}), **(req_kw or {})}
    _dialect_effort_kwargs(args, request, merged, TEMPLATE, switch=switch,
                           request_switch=request_switch)
    _switch_follows_effort(args, merged)
    kw = {}
    if switch is not None or "reasoning_effort" in merged:
        kw["enable_thinking"] = args.enable_thinking
    if args.reasoning_effort is not None:
        kw["reasoning_effort"] = args.reasoning_effort
    return {**kw, **merged}


HIGH = {"reasoning_effort": "high"}


@pytest.mark.parametrize("kw, effort, thinking", [
    ({}, None, None),
    ({"effort": "off"}, "off", False),
    ({"effort": "none"}, "off", False),
    ({"effort": "xhigh"}, "xhigh", True),
    ({"switch": False, "request_switch": True}, "off", False),
    ({"switch": False}, "off", False),
    # A request switch beats the profile's effort.
    ({"profile": HIGH, "switch": False, "request_switch": True}, "off", False),
    ({"profile": {"reasoning_effort": "off"}, "switch": True,
      "request_switch": True}, None, True),
    # The request's effort beats the profile's switch.
    ({"profile": {"enable_thinking": False}, "effort": "low"}, "low", True),
    ({"req_kw": {"enable_thinking": False}, "profile": HIGH}, "off", False),
    ({"req_kw": {"reasoning_effort": "low"}, "switch": False,
      "request_switch": True}, "low", True),
])
def test_serve_resolves_one_consistent_pair(kw, effort, thinking):
    out = _stash(**kw)
    assert out.get("reasoning_effort") == effort
    assert out.get("enable_thinking") == thinking
    _render(**out)


@pytest.mark.parametrize("switch, request_switch, effort, profile", list(
    itertools.product([None, True, False], [False, True],
                      [None, "off", "none", "low", "high", "xhigh"],
                      [None, HIGH, {"reasoning_effort": "off"},
                       {"enable_thinking": False}])))
def test_no_resolved_pair_makes_the_template_raise(switch, request_switch,
                                                   effort, profile):
    _render(**_stash(profile=profile, effort=effort, switch=switch,
                     request_switch=request_switch))


def test_serve_refuses_an_effort_the_template_would_refuse():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        _stash(effort="medium")
    assert err.value.status_code == 400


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
