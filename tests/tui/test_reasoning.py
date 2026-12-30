#!/usr/bin/env python3
"""Streaming reasoning/thinking segmentation + display (``gmlx.tui.reasoning``).

CPU-only and model-free: drives the filter/printer with the raw transcripts the
common reasoning formats actually stream, including marker splits across feed
boundaries.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import gmlx.tui.chat as chat
from gmlx.tui.reasoning import ReasoningFilter, ReasoningPrinter


def _segment(text: str, *, start: bool = False, chunk: int = 0):
    """Feed ``text`` through the filter (optionally a char at a time to exercise
    the partial-marker holdback) and return ``(reason, answer, spans)``."""
    f = ReasoningFilter(start_in_thinking=start)
    spans: list[tuple[str, str]] = []
    if chunk:
        for i in range(0, len(text), chunk):
            spans += f.feed(text[i : i + chunk])
    else:
        spans += f.feed(text)
    spans += f.flush()
    reason = "".join(t for t, m in spans if m == "reason")
    answer = "".join(t for t, m in spans if m == "answer")
    return reason, answer, spans


# Real-shape transcripts (markers as the detokenizer emits them).
_GPT_OSS = (
    '<|channel|>analysis<|message|>The user says "hi!" It is a greeting.'
    "<|end|><|start|>assistant<|channel|>final<|message|>Hello! How is it going?"
)
_GEMMA = "<|channel>thought\nThinking Process:\n1. analyze\n<channel|>Hi! How can I help?"
_QWEN = "Here's a thinking process:\n1. Analyze\n</think>\n\nHi! How can I help you today?"


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_gpt_oss_harmony(chunk):
    reason, answer, _ = _segment(_GPT_OSS, chunk=chunk)
    assert reason == 'The user says "hi!" It is a greeting.'
    assert answer == "Hello! How is it going?"
    # No control marker fragment survives in either stream.
    for frag in ("<|", "|>", "channel", "message", "analysis", "final"):
        assert frag not in reason + answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_gemma_channel(chunk):
    reason, answer, _ = _segment(_GEMMA, chunk=chunk)
    assert "Thinking Process:" in reason
    assert answer == "Hi! How can I help?"
    assert "channel" not in reason + answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_qwen_missing_open_tag(chunk):
    # Qwen pre-opens <think> in the prompt, so only the close is streamed -
    # the filter must be seeded with start_in_thinking=True.
    reason, answer, _ = _segment(_QWEN, start=True, chunk=chunk)
    assert reason.startswith("Here's a thinking process:")
    assert "</think>" not in reason + answer
    assert answer.strip() == "Hi! How can I help you today?"


_HY3 = "<think:opensource>Plan:\n1. greet\n</think:opensource>Hi there!"


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_hy3_suffixed_think_tags(chunk):
    reason, answer, _ = _segment(_HY3, chunk=chunk)
    assert reason == "Plan:\n1. greet\n"
    assert answer == "Hi there!"
    assert "opensource" not in reason + answer


@pytest.mark.parametrize("chunk", [0, 1, 5])
def test_hy3_preopened_close_only(chunk):
    # Hy3 pre-fills '<think:opensource>' in the prompt at reasoning_effort
    # low/high, so only the close tag streams - the filter is seeded.
    text = "Weighing options.\n</think:opensource>Done."
    reason, answer, _ = _segment(text, start=True, chunk=chunk)
    assert reason.startswith("Weighing options.")
    assert answer == "Done."
    assert "opensource" not in reason + answer


_KIMI_K3 = ("User greets; respond warmly.<|close|>think<|sep|>"
            "<|open|>response<|sep|>Hi! How can I help?"
            "<|close|>response<|sep|><|close|>message<|sep|>")


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_kimi_k3_xtml_sections(chunk):
    # K3's prompt pre-opens the think section, so generation streams the
    # close, the response section, and the message close (the <|end_of_msg|>
    # turn terminator is the EOS token and never reaches the filter).
    reason, answer, _ = _segment(_KIMI_K3, start=True, chunk=chunk)
    assert reason == "User greets; respond warmly."
    assert answer == "Hi! How can I help?"
    for frag in ("<|", "|>", "think", "response", "message"):
        assert frag not in reason + answer


@pytest.mark.parametrize("chunk", [0, 3])
def test_kimi_k3_self_opened_think(chunk):
    # Defensive: if the model re-emits the opener itself (unseeded filter),
    # the sections still segment correctly.
    text = ("<|open|>think<|sep|>Plan.<|close|>think<|sep|>"
            "<|open|>response<|sep|>Done.")
    reason, answer, _ = _segment(text, chunk=chunk)
    assert reason == "Plan."
    assert answer == "Done."


def test_qwen_unseeded_still_strips_close():
    # Without the seed the leading text is mistagged as answer, but the close
    # marker is still stripped (no </think> leaks) and the answer is recognised.
    reason, answer, _ = _segment(_QWEN, start=False)
    assert "</think>" not in reason + answer
    assert "Hi! How can I help you today?" in answer


def test_plain_answer_is_all_answer():
    reason, answer, spans = _segment("Just a normal answer, no thinking here.")
    assert reason == ""
    assert answer == "Just a normal answer, no thinking here."
    assert all(m == "answer" for _, m in spans)


def test_bare_channel_waits_for_disambiguation():
    # A lone "<|channel|>" must not be dropped early - it could still become
    # "<|channel|>analysis<|message|>". Held back until the next feed resolves it.
    f = ReasoningFilter()
    assert f.feed("<|channel|>") == []  # nothing emitted yet
    spans = f.feed("final<|message|>done")
    assert spans == [("done", "answer")]


def _render(spans, *, display="show", color=False):
    out: list[str] = []
    p = ReasoningPrinter(display=display, color=color, write=out.append)
    p.feed_spans(spans)
    p.close()
    return "".join(out)


class _Clock:
    """Deterministic monotonic clock: advances a fixed step per call."""

    def __init__(self, step: float = 0.1):
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def _stream(printer, text, *, start=False, chunk=6, toggle_at=None, toggle_to="hide"):
    """Drive the printer token-by-token (feed + tick), as the REPL does. With
    ``toggle_at`` set, call ``set_display(toggle_to)`` after that chunk index."""
    f = ReasoningFilter(start_in_thinking=start)
    for n, i in enumerate(range(0, len(text), chunk)):
        printer.feed_spans(f.feed(text[i : i + chunk]))
        printer.tick()
        if n == toggle_at:
            printer.set_display(toggle_to)
    printer.feed_spans(f.flush())
    printer.close()


def test_printer_show_frames_and_pays_off():
    out: list[str] = []
    p = ReasoningPrinter(display="show", color=False, write=out.append, clock=_Clock())
    _stream(p, _GPT_OSS)
    rendered = "".join(out)
    assert "┌ thinking" in rendered            # opens the block
    assert "│ The user says" in rendered        # gutter-framed body
    assert "└ thought for 0.1s · " in rendered  # payoff footer (elapsed + tokens)
    assert "tok" in rendered
    assert rendered.rstrip().endswith("Hello! How is it going?")
    assert "<|" not in rendered                 # markers gone


def test_printer_hide_collapses_to_payoff():
    out: list[str] = []
    p = ReasoningPrinter(display="hide", color=False, write=out.append, clock=_Clock())
    _stream(p, _GPT_OSS)
    rendered = "".join(out)
    assert "The user says" not in rendered       # body suppressed
    assert "thought for 0.1s · " in rendered      # payoff still shown
    assert rendered.rstrip().endswith("Hello! How is it going?")


def test_printer_hide_color_animates_spinner():
    out: list[str] = []
    p = ReasoningPrinter(display="hide", color=True, write=out.append, clock=_Clock())
    _stream(p, _GPT_OSS)
    rendered = "".join(out)
    assert "thinking…" in rendered               # live spinner label
    assert any(f in rendered for f in "⠋⠙⠹⠸")     # at least one spinner frame
    assert "✓ thought for" in rendered            # resolves on the answer
    assert "\r" in rendered                       # repainted in place


def test_printer_token_count_matches_reason_steps():
    out: list[str] = []
    p = ReasoningPrinter(display="show", color=False, write=out.append, clock=_Clock())
    # One reason token per tick; 4 chunks of pure reasoning then the close.
    _stream(p, "<think>aaa bbb ccc</think>answer", chunk=4)
    rendered = "".join(out)
    # tokens are counted only while reasoning - a positive, bounded count.
    import re

    m = re.search(r"· (\d+) tok", rendered)
    assert m and int(m.group(1)) >= 1


def test_printer_raw_is_verbatim():
    out: list[str] = []
    p = ReasoningPrinter(display="raw", color=True, write=out.append, clock=_Clock())
    p.feed_spans([(_GPT_OSS, "answer")])
    p.tick()
    p.close()
    assert "".join(out) == _GPT_OSS


def test_printer_set_display_collapses_live():
    out: list[str] = []
    p = ReasoningPrinter(display="show", color=True, write=out.append, clock=_Clock())
    _stream(p, _GPT_OSS, chunk=8, toggle_at=5)  # Ctrl-O once the body is streaming
    rendered = "".join(out)
    assert "┌ thinking" in rendered      # started expanded
    assert "thinking…" in rendered       # then a live spinner took over
    assert "✓ thought for" in rendered
    assert rendered.rstrip().endswith("Hello! How is it going?")


def test_printer_color_answer_not_dimmed():
    out: list[str] = []
    p = ReasoningPrinter(display="show", color=True, write=out.append, clock=_Clock())
    _stream(p, _GPT_OSS)
    rendered = "".join(out)
    assert "\x1b[2m" in rendered and "\x1b[0m" in rendered
    assert rendered.rstrip().endswith("Hello! How is it going?")  # answer after reset


def test_reasoning_slash_command():
    state = chat.ChatState(history_enabled=True)
    assert chat._handle_slash("/reasoning", state) is None
    assert chat._handle_slash("/reasoning hide", state) is None
    assert state.reasoning == "hide"
    # An invalid mode is rejected without changing state.
    chat._handle_slash("/reasoning bogus", state)
    assert state.reasoning == "hide"


def test_reasoning_in_command_completion():
    assert "/reasoning" in chat._ALL_COMMANDS
    assert set(chat._completion_options("/reasoning ", "")) == {"show", "hide", "raw"}


# answer_sink routing (the markdown renderer seam)
def test_answer_sink_receives_answer_spans_only():
    out, sunk = [], []
    p = ReasoningPrinter(
        display="show", color=False, write=out.append, answer_sink=sunk.append
    )
    p.feed_spans([("pondering", "reason"), ("the answer", "answer")])
    p.close()
    assert "".join(sunk) == "the answer"
    joined = "".join(out)
    assert "pondering" in joined          # reasoning stays on the writer
    assert "the answer" not in joined     # answer went to the sink


def test_answer_sink_sees_lstripped_answer():
    sunk = []
    p = ReasoningPrinter(
        display="show", color=False, write=lambda s: None, answer_sink=sunk.append
    )
    p.feed_spans([("think", "reason"), ("\n\nanswer", "answer")])
    assert "".join(sunk) == "answer"      # payoff lstrip runs before the sink


def test_raw_display_bypasses_answer_sink():
    out, sunk = [], []
    p = ReasoningPrinter(
        display="raw", color=False, write=out.append, answer_sink=sunk.append
    )
    p.feed_spans([("<think>x</think>ans", "answer")])
    p.close()
    assert sunk == []                     # raw = verbatim to the writer
    assert "".join(out) == "<think>x</think>ans"


def test_themed_printer_uses_theme_slot():
    from gmlx.tui.theme import resolve_theme

    out = []
    t = resolve_theme("nord", depth=1 << 24)
    p = ReasoningPrinter(display="show", color=True, write=out.append, theme=t)
    p.feed_spans([("mull", "reason")])
    p.close()
    joined = "".join(out)
    assert t.thinking in joined           # theme slot, not the bare \x1b[2m dim


# StreamRenderer: the run CLI's (write, close) glue over filter + printer.
def test_stream_renderer_show_styles_and_strips(capsys):
    from gmlx.tui.reasoning import StreamRenderer

    r = StreamRenderer("show", color=False)
    text = "<think>" + _QWEN
    for i in range(0, len(text), 7):
        r.write(text[i : i + 7])
    r.close()
    out = capsys.readouterr().out
    assert "┌ thinking" in out and "└ thought for" in out
    assert "</think>" not in out
    assert out.rstrip().endswith("Hi! How can I help you today?")


def test_stream_renderer_prefill_close_only(capsys):
    from gmlx.tui.reasoning import StreamRenderer

    # Pre-fill template: the prompt opened the block, the stream only closes it.
    r = StreamRenderer("hide", start_in_thinking=True, color=False)
    for chunk in ("mulling", "</think>", "Answer."):
        r.write(chunk)
    r.close()
    out = capsys.readouterr().out
    assert "mulling" not in out and "</think>" not in out
    assert "thought for" in out and "Answer." in out


# -- provider-doc thinking switch spellings ------------------------------------

def test_thinking_flag_zai_shapes():
    from gmlx.tui.reasoning import thinking_flag
    assert thinking_flag({"type": "disabled"}) is False
    assert thinking_flag({"type": "enabled"}) is True
    assert thinking_flag({"type": "auto"}) is None       # unknown -> untouched
    assert thinking_flag({"type": "disabled", "x": 1}) is None
    assert thinking_flag("disabled") is None
    assert thinking_flag(None) is None
    # pi-ai's z.ai format adds clear_thinking to the enabled form.
    assert thinking_flag({"type": "enabled", "clear_thinking": False}) is True
    assert thinking_flag({"type": "disabled", "clear_thinking": True}) is False
    assert thinking_flag({"type": "enabled", "clear_thinking": "no"}) is None


_READS_CLEAR = "{% if clear_thinking %}c{% endif %}{% if enable_thinking %}t{% endif %}"
_READS_PRESERVE = ("{% if preserve_thinking %}p{% endif %}"
                   "{% if enable_thinking %}t{% endif %}")
_READS_NEITHER = "{% if enable_thinking %}t{% endif %}"


@pytest.mark.parametrize("template,expected", [
    (_READS_CLEAR, {"clear_thinking": False}),
    (_READS_PRESERVE, {"preserve_thinking": True}),
    (_READS_NEITHER, {}),
])
def test_history_reasoning_kwargs_follows_the_template(template, expected):
    from gmlx.tui.reasoning import history_reasoning_kwargs
    zai = {"type": "enabled", "clear_thinking": False}
    assert history_reasoning_kwargs(zai, template) == expected


def test_history_reasoning_kwargs_needs_the_key():
    from gmlx.tui.reasoning import history_reasoning_kwargs
    assert history_reasoning_kwargs({"type": "enabled"}, _READS_PRESERVE) == {}
    assert history_reasoning_kwargs({"type": "on"}, _READS_PRESERVE) == {}


def test_map_thinking_controls_maps_clear_thinking():
    from gmlx.tui.reasoning import map_thinking_controls
    warned = []
    out = map_thinking_controls(
        {}, {"type": "enabled", "clear_thinking": False},
        template=_READS_PRESERVE, warn=warned.append)
    assert out == {"enable_thinking": True, "preserve_thinking": True}
    assert warned == []


def test_normalize_template_kwargs_maps_clear_thinking():
    from gmlx.tui.reasoning import normalize_template_kwargs
    zai = {"type": "enabled", "clear_thinking": True}
    assert normalize_template_kwargs({"thinking": zai}, _READS_PRESERVE) == \
        {"enable_thinking": True, "preserve_thinking": False}
    # An explicit key wins, and with no template the key is dropped.
    assert normalize_template_kwargs(
        {"thinking": zai, "preserve_thinking": True}, _READS_PRESERVE) == \
        {"enable_thinking": True, "preserve_thinking": True}
    assert normalize_template_kwargs({"thinking": zai}) == {"enable_thinking": True}


def test_normalize_template_kwargs_translates_thinking():
    from gmlx.tui.reasoning import normalize_template_kwargs
    assert normalize_template_kwargs({"thinking": {"type": "disabled"}}) == \
        {"enable_thinking": False}
    # An explicit enable_thinking wins over the translated spelling.
    assert normalize_template_kwargs(
        {"thinking": {"type": "disabled"}, "enable_thinking": True}) == \
        {"enable_thinking": True}
    # Non-API values stay as plain template variables.
    assert normalize_template_kwargs({"thinking": "deep"}) == {"thinking": "deep"}


def test_parse_template_config_translates_thinking():
    from gmlx.tui.chat import parse_template_config
    assert parse_template_config('{"thinking": {"type": "disabled"}}') == \
        {"enable_thinking": False}


def test_fold_thinking_flag(monkeypatch):
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    monkeypatch.setattr(chat, "_template_text",
                        lambda a: "{% if enable_thinking %}...{% endif %}")
    args = SimpleNamespace(thinking=None, reasoning_effort=None, gguf="/m/x.gguf")
    assert chat.fold_thinking_flag(args, {"a": 1}) == {"a": 1}
    args.thinking = "off"
    assert chat.fold_thinking_flag(args, {}) == {"enable_thinking": False}
    # The dedicated flag wins over a --chat-template-config value.
    assert chat.fold_thinking_flag(args, {"enable_thinking": True}) == \
        {"enable_thinking": False}
    args.thinking = "on"
    assert chat.fold_thinking_flag(args, {}) == {"enable_thinking": True}


def test_fold_thinking_flag_hy3_dialect(monkeypatch):
    """Hy3 has no enable_thinking; its template grades reasoning_effort with
    a no_think level - --thinking maps onto that spelling."""
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    monkeypatch.setattr(chat, "_template_text",
                        lambda a: "{% if reasoning_effort in ['low','high','no_think'] %}{% endif %}")
    args = SimpleNamespace(thinking="off", reasoning_effort=None, gguf="/m/x.gguf")
    assert chat.fold_thinking_flag(args, {}) == {"reasoning_effort": "no_think"}
    args.thinking = "on"
    assert chat.fold_thinking_flag(args, {}) == {"reasoning_effort": "high"}
    # An explicit level wins over the mapped one.
    args.reasoning_effort = "low"
    assert chat.fold_thinking_flag(args, {}) == {"reasoning_effort": "low"}


def test_fold_thinking_flag_without_a_switch_or_pair_warns(monkeypatch, capsys):
    """A template that grades reasoning_effort but names no think pair has
    no way to turn reasoning off."""
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    monkeypatch.setattr(chat, "_template_text",
                        lambda a: '{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{%- endif %}')
    args = SimpleNamespace(thinking="off", reasoning_effort=None, gguf="/m/x.gguf",
                           thinking_budget=None)
    assert chat.fold_thinking_flag(args, {}) == {}   # no kwarg forced
    assert "reasoning_effort" in capsys.readouterr().err
    assert args.thinking_budget is None


_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize("name", ["gptoss_template.jinja", "beam_template.jinja",
                                  "muse_template.jinja",
                                  "muse_spark_template.jinja",
                                  "k2_horizon_template.jinja"])
def test_thinking_off_without_a_switch_is_a_budget_of_zero(monkeypatch, capsys,
                                                           name):
    """These templates have no thinking switch but name a think pair, so
    --thinking off closes each thinking block as it opens."""
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    template = (_FIXTURES / name).read_text()
    monkeypatch.setattr(chat, "_template_text", lambda a: template)
    args = SimpleNamespace(thinking="off", reasoning_effort=None, gguf="/m/x.gguf",
                           thinking_budget=None)
    out = chat.fold_thinking_flag(args, {})
    assert not {"enable_thinking", "thinking", "thinking_mode"} & set(out)
    assert args.thinking_budget == 0 and args.thinking_off_budget
    assert capsys.readouterr().err == ""
    # An explicit budget wins.
    args = SimpleNamespace(thinking="off", reasoning_effort=None, gguf="/m/x.gguf",
                           thinking_budget=64)
    chat.fold_thinking_flag(args, {})
    assert args.thinking_budget == 64
    # On stays a no-op.
    args = SimpleNamespace(thinking="on", reasoning_effort=None, gguf="/m/x.gguf",
                           thinking_budget=None)
    chat.fold_thinking_flag(args, {})
    assert args.thinking_budget is None


_PHI3_TEMPLATE = (
    "{% for message in messages %}{% if message['role'] == 'user' %}"
    "{{ '<|user|>\n' + message['content'] + '<|end|>\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ '<|assistant|>\n' + message['content'] + '<|end|>\n' }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}")


def test_phi3_end_tag_is_not_a_harmony_pair():
    """Phi-3 ends turns with <|end|>, harmony's analysis close. The harmony
    pair matches by its start tag only, so Phi-3 resolves no pair and
    --thinking off still warns."""
    from gmlx.gen.thinking_budget import think_pairs_in
    from gmlx.tui.reasoning import map_thinking_controls, off_by_budget

    assert think_pairs_in(_PHI3_TEMPLATE) == []
    assert not off_by_budget("off", _PHI3_TEMPLATE)
    warns: list = []
    map_thinking_controls({}, "off", None, _PHI3_TEMPLATE, warn=warns.append)
    assert warns and "no thinking switch" in warns[0]


def test_slash_thinking_off_sets_and_clears_its_budget():
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    state = SimpleNamespace(
        assistant_brain=None, template_kwargs={}, thinking_budget=None,
        thinking_off_budget=False,
        template_text=(_FIXTURES / "beam_template.jinja").read_text())
    chat._slash_thinking("/thinking", "off", state)
    assert (state.thinking_budget, state.thinking_off_budget) == (0, True)
    chat._slash_thinking("/thinking", "on", state)
    assert (state.thinking_budget, state.thinking_off_budget) == (None, False)
    # A budget the user set is theirs: off leaves it alone.
    state.thinking_budget = 128
    chat._slash_thinking("/thinking", "off", state)
    chat._slash_thinking("/thinking", "default", state)
    assert state.thinking_budget == 128


def test_fold_reasoning_effort_passthrough_and_noop_warning(monkeypatch, capsys):
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    monkeypatch.setattr(chat, "_template_text",
                        lambda a: '{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{%- endif %}')
    args = SimpleNamespace(thinking=None, reasoning_effort="high", gguf="/m/x.gguf")
    assert chat.fold_thinking_flag(args, {}) == {"reasoning_effort": "high"}
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(chat, "_template_text", lambda a: "{% if enable_thinking %}{% endif %}")
    assert chat.fold_thinking_flag(args, {}) == {"reasoning_effort": "high"}
    assert "no-op" in capsys.readouterr().err


def test_fold_thinking_flag_minimax_thinking_mode(monkeypatch):
    """MiniMax-M3: three-state thinking_mode (enabled/disabled/adaptive)."""
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    monkeypatch.setattr(chat, "_template_text",
                        lambda a: '{% if thinking_mode == "adaptive" %}{% endif %}')
    args = SimpleNamespace(thinking="off", reasoning_effort=None, gguf="/m/x.gguf")
    assert chat.fold_thinking_flag(args, {}) == {"thinking_mode": "disabled"}
    args.thinking = "on"
    assert chat.fold_thinking_flag(args, {}) == {"thinking_mode": "enabled"}
    args.thinking = "adaptive"
    assert chat.fold_thinking_flag(args, {}) == {"thinking_mode": "adaptive"}


def test_fold_thinking_adaptive_elsewhere_warns(monkeypatch, capsys):
    from types import SimpleNamespace
    import gmlx.tui.chat as chat

    monkeypatch.setattr(chat, "_template_text",
                        lambda a: "{% if enable_thinking %}...{% endif %}")
    args = SimpleNamespace(thinking="adaptive", reasoning_effort=None,
                           gguf="/m/x.gguf")
    assert chat.fold_thinking_flag(args, {}) == {}
    assert "adaptive" in capsys.readouterr().err


def test_map_thinking_controls_base_is_verbatim():
    """An explicitly passed chat_template_kwargs dict is never reinterpreted:
    keys named like the controls pass through untouched; only the dedicated
    control arguments are mapped."""
    from gmlx.tui.reasoning import map_thinking_controls

    base = {"thinking": "deep", "reasoning_effort": "medium", "x": 1}
    assert map_thinking_controls(base, template="enable_thinking") == base
    out = map_thinking_controls(base, thinking="off",
                                template="{% if enable_thinking %}{% endif %}")
    assert out == {**base, "enable_thinking": False}


def test_map_thinking_controls_value_spellings(capsys):
    """Bools, enabled/disabled, and the z.ai dict shape all normalize; an
    unrecognized value warns and is dropped."""
    from gmlx.tui.reasoning import map_thinking_controls

    tmpl = "{% if enable_thinking %}{% endif %}"
    warns = []
    for v in (False, "disabled", {"type": "disabled"}):
        assert map_thinking_controls({}, thinking=v, template=tmpl) == \
            {"enable_thinking": False}
    assert map_thinking_controls({}, thinking="sideways", template=tmpl,
                                 warn=warns.append) == {}
    assert warns and "unrecognized" in warns[0]


_M31_THINKING = (_FIXTURES / "minimax_m31_thinking.jinja").read_text()


def test_adaptive_minimax_thinking_flags(monkeypatch, capsys):
    """MiniMax-M3.1 has no thinking switch, and its thinking is adaptive.
    adaptive is the template's own mode, on opens the thinking block at the
    end of the prompt, and off is a budget of 0. None of them warns, and no
    template variable is set."""
    from types import SimpleNamespace

    monkeypatch.setattr(chat, "_template_text", lambda a: _M31_THINKING)
    for mode, prefill, budget in (("adaptive", "", None),
                                  ("on", "<mm:think>", None),
                                  ("off", "", 0)):
        args = SimpleNamespace(thinking=mode, reasoning_effort=None,
                               gguf="/m/x.gguf", thinking_budget=None)
        assert chat.fold_thinking_flag(args, {}, prefill=True) == {}
        assert (args.thinking_prefill, args.thinking_budget) == (prefill, budget)
    assert capsys.readouterr().err == ""
    args = SimpleNamespace(thinking="on", reasoning_effort="high",
                           gguf="/m/x.gguf", thinking_budget=None)
    assert chat.fold_thinking_flag(args, {}, prefill=True) == \
        {"reasoning_effort": "high"}
    # A caller that appends no prefill (run, serve) hears that on is chat's.
    args = SimpleNamespace(thinking="on", reasoning_effort=None,
                           gguf="/m/x.gguf", thinking_budget=None)
    assert chat.fold_thinking_flag(args, {}) == {}
    assert "only gmlx chat" in capsys.readouterr().err


def test_slash_thinking_on_adaptive_minimax_sets_the_prefill():
    from types import SimpleNamespace

    state = SimpleNamespace(
        assistant_brain=None, template_kwargs={}, thinking_budget=None,
        thinking_off_budget=False, thinking_prefill="",
        template_text=_M31_THINKING)
    chat._slash_thinking("/thinking", "on", state)
    assert state.thinking_prefill == "<mm:think>"
    chat._slash_thinking("/thinking", "off", state)
    assert (state.thinking_prefill, state.thinking_budget) == ("", 0)
    chat._slash_thinking("/thinking", "on", state)
    chat._slash_thinking("/thinking", "default", state)
    assert (state.thinking_prefill, state.thinking_budget) == ("", None)
    assert state.template_kwargs == {}


def test_slash_thinking_off_names_a_budget_the_user_set(capsys):
    """With a budget the user set, off cannot take effect, and says so."""
    from types import SimpleNamespace

    state = SimpleNamespace(
        assistant_brain=None, template_kwargs={}, thinking_budget=256,
        thinking_off_budget=False, thinking_prefill="",
        template_text=_M31_THINKING)
    chat._slash_thinking("/thinking", "off", state)
    out = capsys.readouterr().out
    assert "thinking-budget = 256 still applies" in out
    assert "next reply" not in out
    assert state.thinking_budget == 256


_R1_TEMPLATE = (
    "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|Assistant|><think>\n{% endif %}")


_ALWAYS_RUNS = ("this model has no thinking switch (reasoning always runs); "
                "use reasoning_effort low|medium|high to size it")
_NO_SWITCH = ("this model's chat template has no thinking switch; the "
              "thinking control is likely a no-op")
_NO_ADAPTIVE = ("adaptive is a MiniMax-style thinking_mode level; this model's "
                "chat template has no such variable - ignored")


@pytest.mark.parametrize("template, on_out, on_warn", [
    ((_FIXTURES / "gptoss_template.jinja").read_text(), {}, _ALWAYS_RUNS),
    (_R1_TEMPLATE, {"enable_thinking": True}, _NO_SWITCH),
], ids=["gptoss", "r1"])
def test_thinking_flags_off_minimax_are_unchanged(template, on_out, on_warn):
    """gpt-oss reads only reasoning_effort, like M3.1, and an R1-style
    template opens <think> in the prompt. Neither gets a prefill, and both
    map as before."""
    from gmlx.tui.reasoning import (
        map_thinking_controls,
        off_by_budget,
        thinking_prefill,
    )

    got = {}
    for mode in ("on", "off", "adaptive"):
        warns: list = []
        out = map_thinking_controls({}, mode, None, template,
                                    warn=warns.append, prefill=True)
        got[mode] = (out, warns, off_by_budget(mode, template),
                     thinking_prefill(mode, template))
    assert got == {
        "on": (on_out, [on_warn], False, ""),
        "off": ({}, [], True, ""),
        "adaptive": ({}, [_NO_ADAPTIVE], False, ""),
    }


def test_thinking_prefill_skips_a_prompt_already_inside_the_block():
    from gmlx.tui.reasoning import with_thinking_prefill

    prompt = "]~b]user\nhi[e~[\n]~b]ai\n"
    assert with_thinking_prefill(prompt, "<mm:think>") == prompt + "<mm:think>"
    opened = prompt + "<mm:think>"
    assert with_thinking_prefill(opened, "<mm:think>") == opened
    assert with_thinking_prefill(opened + "x</mm:think>y", "<mm:think>") == \
        opened + "x</mm:think>y<mm:think>"


@pytest.mark.parametrize("chunk", [0, 1, 3, 7])
def test_harmony_annotated_commentary_tool_header(chunk):
    # Tool preludes annotate the header; everything up to <|message|> is
    # header, the payload routes to reasoning, nothing reaches the answer.
    text = ('<|channel|>commentary to=functions.get_weather '
            '<|constrain|>json<|message|>{"location": "SF"}<|call|>')
    reason, answer, _ = _segment(text, chunk=chunk)
    assert reason == '{"location": "SF"}'
    assert answer == ""
    assert "functions" not in reason + answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7])
def test_harmony_annotated_final_header(chunk):
    # Structured output constrains the final channel; the annotation is
    # header, the payload is the answer.
    text = '<|channel|>final <|constrain|>json<|message|>{"answer": 4}'
    reason, answer, _ = _segment(text, chunk=chunk)
    assert answer == '{"answer": 4}'
    assert reason == ""


def test_harmony_unknown_channel_routes_to_reasoning():
    reason, answer, _ = _segment(
        "<|channel|>critique<|message|>too wordy<|end|>")
    assert reason == "too wordy"
    assert answer == ""


def test_harmony_capped_mid_header_drops_header_remnant():
    reason, answer, _ = _segment("<|channel|>commentary to=functi")
    assert reason == ""
    assert answer == ""


def test_swallow_budget_bounds_literal_channel_mention():
    # A non-harmony reply quoting the literal marker must not lose the rest
    # of the message: the swallow gives up past its budget.
    tail = "x" * 300
    reason, answer, _ = _segment("see <|channel|>" + tail)
    assert answer.startswith("see ")
    assert tail[-40:] in reason + answer


def test_split_harmony_reply_shapes():
    from gmlx.tui.reasoning import split_harmony_reply
    full = ('<|channel|>analysis<|message|>Count the entries.'
            "<|end|><|start|>assistant<|channel|>final<|message|>Six.")
    assert split_harmony_reply(full) == ("Count the entries.", "Six.")
    capped = "<|channel|>analysis<|message|>Count the"
    assert split_harmony_reply(capped) == ("Count the", "")
    plain = "Six."
    assert split_harmony_reply(plain) == (None, "Six.")


def test_split_harmony_reply_keeps_first_line_code_indent():
    from gmlx.tui.reasoning import split_harmony_reply
    full = ('<|channel|>analysis<|message|>Recall the body.'
            "<|end|><|start|>assistant<|channel|>final<|message|>"
            '\n    """\n    Docstring.\n')
    r, c = split_harmony_reply(full)
    assert r == "Recall the body."
    assert c == '    """\n    Docstring.'
    # whitespace-only content collapses to empty
    ws = ('<|channel|>analysis<|message|>x'
          "<|end|><|start|>assistant<|channel|>final<|message|>\n  \n")
    assert split_harmony_reply(ws) == ("x", "")


# --- muse-glimmer ATEM channel ------------------------------------------------
#
# Routing is on the message HEADER, not on a "to=self" marker: any marker whose
# text can occur in prose would misclassify other models, and one starting with
# a space or letter would make _partial_tail_start hold that character back at
# every chunk boundary. The header is swallowed whole and only an explicit
# "to=self" recipient routes to reasoning.

_MUSE = (
    "<|start|>assistant to=self<|message|>Work out the capital.<|eom|>"
    "<|start|>assistant<|message|>The capital of France is Paris.<|eot|>"
)
# The generation prompt already ends with "<|start|>assistant", so the FIRST
# generated turn streams the header tail only - hence the start_in_header seed.
_MUSE_FIRST = (
    " to=self<|message|>Work out the capital.<|eom|>"
    "<|start|>assistant to=user<|message|>The capital of France is Paris.<|eot|>"
)
_MUSE_TOOL = (
    "<|start|>assistant to=self<|message|>Need the weather.<|eom|>"
    "<|start|>assistant to=weather.get<|message|>"
    '<atem:function_calls><atem:invoke name="get_weather">'
    '<atem:parameter name="city">Paris</atem:parameter>'
    "</atem:invoke></atem:function_calls><|eot|>"
)


def _segment_header(text: str, *, chunk: int = 0):
    f = ReasoningFilter(start_in_header=True)
    spans: list[tuple[str, str]] = []
    if chunk:
        for i in range(0, len(text), chunk):
            spans += f.feed(text[i : i + chunk])
    else:
        spans += f.feed(text)
    spans += f.flush()
    return ("".join(t for t, m in spans if m == "reason"),
            "".join(t for t, m in spans if m == "answer"))


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_glimmer_self_channel_then_answer(chunk):
    reason, answer, _ = _segment(_MUSE, chunk=chunk)
    assert reason == "Work out the capital."
    assert answer == "The capital of France is Paris."
    for frag in ("<|", "|>", "to=self", "message", "eom", "eot"):
        assert frag not in reason + answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_glimmer_first_turn_needs_the_header_seed(chunk):
    reason, answer = _segment_header(_MUSE_FIRST, chunk=chunk)
    assert reason == "Work out the capital."
    assert answer == "The capital of France is Paris."
    # " to=user" is header too - it must be swallowed, not leaked as answer text
    assert "to=user" not in reason + answer
    assert not answer.startswith(" to=")


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_glimmer_tool_recipient_is_swallowed_and_call_is_answer(chunk):
    reason, answer, _ = _segment(_MUSE_TOOL, chunk=chunk)
    assert reason == "Need the weather."
    assert "to=weather.get" not in reason + answer
    # the tool block itself is answer-side, so the tool parser still sees it
    assert answer.startswith("<atem:function_calls>")
    assert 'name="get_weather"' in answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_glimmer_eom_returns_to_answer_without_a_self_header(chunk):
    """A non-final message that is not addressed to self stays answer-side."""
    text = ("<|start|>assistant to=self<|message|>think<|eom|>"
            "<|start|>assistant<|message|>first<|eom|>"
            "<|start|>assistant<|message|>second<|eot|>")
    reason, answer, _ = _segment(text, chunk=chunk)
    assert reason == "think"
    assert answer == "firstsecond"


# --- muse-spark commentary ----------------------------------------------------
#
# Spark adds a "to=commentary" recipient: a user-visible aside that ends at
# <|eom|> like reasoning does. llama.cpp's muse-spark parser reads it as
# content and joins it to the final answer with no separator.

_SPARK = (
    " to=self<|message|>Thinking.<|eom|>"
    "<|start|>assistant to=commentary<|message|>Working on it.<|eom|>"
    "<|start|>assistant to=user<|message|>Hello!<|eot|>"
)
_SPARK_TOOL = (
    " to=self<|message|>Need the weather.<|eom|>"
    "<|start|>assistant to=commentary<|message|>Let me look that up.<|eom|>"
    "<|start|>assistant to=get_weather<|message|>"
    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls><|eot|>"
)


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_spark_commentary_is_answer_text(chunk):
    reason, answer = _segment_header(_SPARK, chunk=chunk)
    assert reason == "Thinking."
    assert answer == "Working on it.Hello!"
    for frag in ("<|", "|>", "to=", "commentary", "message"):
        assert frag not in reason + answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_spark_commentary_before_any_reasoning(chunk):
    text = (" to=commentary<|message|>Hello, world!\nWhat's up?<|eom|>"
            "<|start|>assistant to=self<|message|>Now think.<|eom|>"
            "<|start|>assistant to=user<|message|>Done!<|eot|>")
    reason, answer = _segment_header(text, chunk=chunk)
    assert reason == "Now think."
    assert answer == "Hello, world!\nWhat's up?Done!"


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_muse_spark_commentary_then_tool_call(chunk):
    reason, answer = _segment_header(_SPARK_TOOL, chunk=chunk)
    assert reason == "Need the weather."
    assert answer.startswith("Let me look that up.<atem:function_calls>")
    assert "to=get_weather" not in answer


@pytest.mark.parametrize("chunk", [0, 1, 3, 7, 13])
def test_atem_tool_named_like_self_is_not_reasoning(chunk):
    """Only the exact "self" recipient is reasoning. A tool whose name starts
    with "self" is a tool call."""
    text = (" to=self_check<|message|><atem:function_calls>"
            "<atem:invoke name=\"self_check\"></atem:invoke>"
            "</atem:function_calls><|eot|>")
    reason, answer = _segment_header(text, chunk=chunk)
    assert reason == ""
    assert answer.startswith("<atem:function_calls>")


def test_split_harmony_reply_reads_spark_commentary_as_content():
    from gmlx.tui.reasoning import split_harmony_reply

    assert split_harmony_reply(_SPARK, start_in_header=True) == (
        "Thinking.", "Working on it.Hello!")
    # Truncated inside the commentary aside: what arrived is content.
    capped = " to=self<|message|>x<|eom|><|start|>assistant to=commentary<|message|>Wor"
    assert split_harmony_reply(capped, start_in_header=True) == ("x", "Wor")


# Kimi K2.x generation-prompt tail: a bare `thinking` variable gates the
# pre-filled think-open; `thinking is false` renders the closed pair.
_KIMI_TAIL = (
    "{%- set preserve_thinking = preserve_thinking | default(true) -%}"
    "{%- if add_generation_prompt -%}<|im_assistant|>assistant<|im_middle|>"
    "{%- if thinking is defined and thinking is false -%}<think></think>"
    "{%- else -%}<think>{%- endif -%}{%- endif -%}")


def test_bare_thinking_spelling_maps_kimi_switch():
    from gmlx.tui.reasoning import map_thinking_controls
    assert map_thinking_controls({}, "off", None, _KIMI_TAIL) == \
        {"thinking": False}
    assert map_thinking_controls({}, "on", None, _KIMI_TAIL) == \
        {"thinking": True}
    # preserve_thinking / enable_thinking do not count as the bare spelling
    out = map_thinking_controls(
        {}, "off", None, "{% if preserve_thinking %}{% endif %}")
    assert "thinking" not in out
    out = map_thinking_controls({}, "off", None, "enable_thinking gate")
    assert out == {"enable_thinking": False}


def test_kimi_tail_renders_closed_pair_for_thinking_false():
    jinja2 = pytest.importorskip("jinja2")
    t = jinja2.Environment().from_string(_KIMI_TAIL)
    assert t.render(add_generation_prompt=True,
                    thinking=False).endswith("<think></think>")
    assert t.render(add_generation_prompt=True).endswith("<think>")
    assert t.render(add_generation_prompt=True,
                    thinking=True).endswith("<think>")


def test_thinking_switch_flag_coercions():
    from gmlx.tui.reasoning import thinking_switch_flag
    assert thinking_switch_flag({"type": "disabled"}) is False
    assert thinking_switch_flag({"type": "enabled"}) is True
    assert thinking_switch_flag("off") is False
    assert thinking_switch_flag("on") is True
    assert thinking_switch_flag(True) is True
    assert thinking_switch_flag(False) is False
    assert thinking_switch_flag("adaptive") is None
    assert thinking_switch_flag(["x"]) is None


def _assert_pair_routes(start, end):
    """The splitter must route both halves of a think pair.

    Either as literal markers, or - for the ATEM shape - through the message
    header, where the opener is a header prefix and the recipient decides the
    mode in _close_header. A harmony analysis block ends at a dropped
    <|end|>, and the next header's channel decides the mode.
    """
    from gmlx.tui.reasoning import (
        _ANSWER, _DROP, _HEADER_PREFIXES, _MARKERS, _REASON,
    )

    m = dict(_MARKERS)
    if not start.startswith(_HEADER_PREFIXES):
        assert m.get(start) == _REASON, f"{start!r} is not a reason marker"
    if "<|channel|>analysis" in start:
        assert m.get("<|channel|>analysis") == _REASON
        assert m.get("<|channel|>final") == _ANSWER
        assert m.get(end) == _DROP, f"{end!r} is not a dropped marker"
        return
    assert m.get(end) == _ANSWER, f"{end!r} is not an answer marker"


def test_marker_table_covers_every_scanned_think_pair():
    """One fact, three tables. The think pair a family declares must also be
    a marker the stream splitter matches, or the close tag prints as literal
    text and the whole reply renders as thinking - which is how HY4 shipped:
    the pair reached profiles.py and _THINK_PAIRS, never _MARKERS."""
    from gmlx.gen.thinking_budget import _THINK_PAIRS

    for start, end in _THINK_PAIRS:
        _assert_pair_routes(start, end)


def test_every_family_think_pair_is_a_known_marker():
    from gmlx.gen.profiles import FAMILIES

    for name, fam in FAMILIES.items():
        s = (fam.get("base") or {}).get("sampling") or {}
        start, end = (s.get("thinking_start_token"),
                      s.get("thinking_end_token"))
        if not start and not end:
            continue
        assert start and end, f"{name}: declared half a think pair"
        _assert_pair_routes(start, end)


def test_hy4_reply_splits_at_its_suffixed_close_tag():
    """The template pre-opens the tag, so generation streams only the close."""
    from gmlx.tui.sessions import split_thinking

    reason, answer = split_thinking(
        "weighing it up</think:6124c78e>Hello!", think_open=True)
    assert reason == "weighing it up"
    assert answer == "Hello!"


def test_thinking_spelling_ignores_prose_and_derived_variables():
    """The switch must be a variable the template reads from its caller.
    DeepSeek-V4.1 derives its own ``thinking_mode`` from ``enable_thinking``
    and names it in the rendered prose, so a substring probe picks the
    spelling the template discards."""
    from gmlx.load.tokenizer import bundled_chat_template_for_arch
    from gmlx.tui.reasoning import map_thinking_controls

    template = bundled_chat_template_for_arch("deepseek41")
    assert "thinking_mode" in template
    assert map_thinking_controls({}, "off", None, template) == {
        "enable_thinking": False}
    assert map_thinking_controls({}, "on", None, template) == {
        "enable_thinking": True}
    # and the mapped kwarg actually turns the reasoning block off
    import jinja2
    env = jinja2.Environment()
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    render = env.from_string(template).render
    msgs = [{"role": "user", "content": "hi"}]
    on = render(messages=msgs, add_generation_prompt=True, bos_token="")
    off = render(messages=msgs, add_generation_prompt=True, bos_token="",
                 enable_thinking=False)
    assert on.endswith("<think>") and off.endswith("</think>")
    assert "Reasoning Effort" in on and "Reasoning Effort" not in off


def test_bundled_template_wins_the_spelling_probe(monkeypatch, tmp_path):
    """gmlx replaces the embedded template for some arches, so the probe
    must read the one that will render."""
    import gmlx.tui.chat as chat
    from gmlx.load.tokenizer import bundled_chat_template_for_arch

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"")
    kv = {"general.architecture": "deepseek41",
          "tokenizer.chat_template": "{% if thinking_mode %}{% endif %}"}
    monkeypatch.setattr(
        "gmlx.load.headerscan.scan_gguf",
        lambda *a, **k: type("S", (), {"kv": kv})())
    from types import SimpleNamespace
    args = SimpleNamespace(thinking="off", reasoning_effort=None,
                           chat_template=None, gguf=str(gguf))
    assert chat._template_text(args) == bundled_chat_template_for_arch(
        "deepseek41")
    assert chat.fold_thinking_flag(args, {}) == {"enable_thinking": False}


_K2_TEMPLATE = (Path(__file__).resolve().parents[1] / "fixtures"
                / "k2_horizon_template.jinja")


def test_thinking_named_only_in_an_exception_message_is_no_switch():
    """K2 Horizon raises "...missing a thinking field..." inside a {{ }}
    tag. That string must not read as Kimi's bare ``thinking`` switch, so
    --thinking off becomes a budget of 0 instead of setting a no-op."""
    from gmlx.tui.reasoning import map_thinking_controls, off_by_budget

    template = _K2_TEMPLATE.read_text()
    warns: list = []
    assert map_thinking_controls({}, "off", None, template,
                                 warn=warns.append) == {}
    assert warns == []
    assert off_by_budget("off", template)


def test_unparsed_fallback_skips_string_literals():
    """With a template jinja cannot parse, the text probe still ignores a
    word inside a string literal and still finds the bare variable."""
    from gmlx.tui.reasoning import map_thinking_controls

    broken = "{% if %}"
    prose = broken + "{{ raise_exception('needs a thinking field') }}"
    assert "thinking" not in map_thinking_controls(
        {}, "off", None, prose, warn=lambda m: None)
    assert map_thinking_controls({}, "off", None, broken + _KIMI_TAIL) == \
        {"thinking": False}


@pytest.mark.parametrize("name", ["kimi_k25_template.jinja",
                                  "kimi_k3_template.jinja"])
def test_kimi_templates_keep_the_bare_thinking_switch(name):
    from gmlx.tui.reasoning import map_thinking_controls

    template = (_K2_TEMPLATE.parent / name).read_text()
    assert map_thinking_controls({}, "off", None, template) == \
        {"thinking": False}


@pytest.mark.parametrize("effort", ["high", "medium", "low"])
def test_k2_reply_splits_at_its_effort_close_tag(effort):
    """The template pre-opens the effort's pair, so generation streams only
    its close. A tag split across chunks still matches."""
    import k2_think_tokens as k2

    from gmlx.tui.sessions import split_thinking

    prompt = k2.generation_prompt(effort)
    assert chat._opens_thinking(prompt)
    close = k2.PAIRS[effort][1]
    reason, answer = split_thinking(f"weighing it{close}Hello!", think_open=True)
    assert (reason, answer) == ("weighing it", "Hello!")
    rf = ReasoningFilter(start_in_thinking=True)
    cut = len(close) // 2
    spans = (rf.feed("weighing it" + close[:cut]) + rf.feed(close[cut:] + "Hi")
             + rf.flush())
    assert "".join(t for t, m in spans if m == "reason") == "weighing it"
    assert "".join(t for t, m in spans if m == "answer") == "Hi"


def test_inputs_caches_template_parse_and_handles_unhashable(monkeypatch):
    import gmlx.load.template_parse as tp
    from gmlx.tui import reasoning

    reasoning._inputs_cached.cache_clear()
    calls = []
    real_parse = tp.parse_chat_template

    def spy(template):
        calls.append(template)
        return real_parse(template)

    monkeypatch.setattr(tp, "parse_chat_template", spy)
    t1 = "{% if enable_thinking %}<think>{% endif %}"
    t2 = "{% if thinking_mode %}<think>{% endif %}"

    first = reasoning._inputs(t1)
    second = reasoning._inputs(t1)
    assert first == frozenset({"enable_thinking"})
    assert isinstance(first, frozenset)
    assert second is first
    assert len(calls) == 1

    # Two distinct templates keep their own answers.
    other = reasoning._inputs(t2)
    assert other == frozenset({"thinking_mode"})
    assert reasoning._inputs(t1) == frozenset({"enable_thinking"})
    assert len(calls) == 2

    # Unhashable inputs return None instead of raising TypeError.
    assert reasoning._inputs(None) is None  # type: ignore[arg-type]
    assert reasoning._inputs({}) is None  # type: ignore[arg-type]
    assert reasoning._inputs([]) is None  # type: ignore[arg-type]


def test_qwen4_levels_caches_and_returns_fresh_list(monkeypatch):
    from gmlx.tui import reasoning

    reasoning._qwen4_levels_cached.cache_clear()
    calls = []
    monkeypatch.setattr(reasoning, "qwen4_off", lambda t: "off")
    monkeypatch.setattr(
        reasoning,
        "_qwen4_renders",
        lambda t, e, th: calls.append((t, e, th)) or (e in ("low", "high")),
    )
    tpl = "qwen4-test-tpl"
    a = reasoning.qwen4_levels(tpl)
    assert a == ["off", "low", "high"]
    n_after_first = len(calls)
    a.append("mutated")
    b = reasoning.qwen4_levels(tpl)
    assert b == ["off", "low", "high"]
    assert len(calls) == n_after_first
    assert reasoning.qwen4_levels({}) == []  # type: ignore[arg-type]


_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize(
    "fixture,expected",
    [
        (
            "qwen4_template.jinja",
            {
                "has_template": True,
                "thinking_var": "enable_thinking",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["off", "low", "high", "xhigh"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "qwen38_template.jinja",
            {
                "has_template": True,
                "thinking_var": "enable_thinking",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["off", "low", "medium", "high", "xhigh"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "inkling2_template.jinja",
            {
                "has_template": True,
                "thinking_var": "reasoning_effort",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": [
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": True,
            },
        ),
        (
            "deepseek_v4_template.jinja",
            {
                "has_template": True,
                "thinking_var": "enable_thinking",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["high", "max"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "beam_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": [
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": True,
            },
        ),
        (
            "hy4_flash_template.jinja",
            {
                "has_template": True,
                "thinking_var": "reasoning_effort",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["no_think", "low", "high", "max"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "k2_horizon_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["low", "medium", "high"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "muse_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_strength",
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
        (
            "muse_spark_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["low", "medium", "high", "xhigh"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "glm5_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": ["low", "high", "max"],
                "reasoning_effort_constrained": True,
                "supports_numeric_effort": False,
            },
        ),
        (
            "gptoss_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
        (
            "minimax_m31_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": ["adaptive"],
                "off_by_budget": True,
                "reasoning_effort_var": "reasoning_effort",
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
        (
            "qwen3_template.jinja",
            {
                "has_template": True,
                "thinking_var": "enable_thinking",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": None,
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
        (
            "kimi_k25_template.jinja",
            {
                "has_template": True,
                "thinking_var": "thinking",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": None,
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
        (
            "gemma4_template.jinja",
            {
                "has_template": True,
                "thinking_var": "enable_thinking",
                "thinking_modes": ["on", "off"],
                "off_by_budget": False,
                "reasoning_effort_var": None,
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
        (
            "smollm2_template.jinja",
            {
                "has_template": True,
                "thinking_var": None,
                "thinking_modes": [],
                "off_by_budget": False,
                "reasoning_effort_var": None,
                "reasoning_effort_levels": [],
                "reasoning_effort_constrained": False,
                "supports_numeric_effort": False,
            },
        ),
    ],
)
def test_describe_template_controls_fixture_dialects(fixture, expected):
    from gmlx.tui.reasoning import describe_template_controls

    got = describe_template_controls((_FIXTURES / fixture).read_text())
    assert got == expected
    # Mutating returned lists must not corrupt cached entries.
    got["thinking_modes"].append("mutated")  # type: ignore[union-attr]
    got["reasoning_effort_levels"].append("mutated")  # type: ignore[union-attr]
    assert describe_template_controls((_FIXTURES / fixture).read_text()) == expected


def test_describe_template_controls_deepseek41_and_missing():
    from gmlx.load.tokenizer import bundled_chat_template_for_arch
    from gmlx.tui.reasoning import describe_template_controls

    ds41 = describe_template_controls(bundled_chat_template_for_arch("deepseek41"))
    assert ds41 == {
        "has_template": True,
        "thinking_var": "enable_thinking",
        "thinking_modes": ["on", "off"],
        "off_by_budget": False,
        "reasoning_effort_var": "reasoning_effort",
        "reasoning_effort_levels": ["low", "high", "max"],
        "reasoning_effort_constrained": True,
        "supports_numeric_effort": True,
    }

    empty_expected = {
        "has_template": False,
        "thinking_var": None,
        "thinking_modes": [],
        "off_by_budget": False,
        "reasoning_effort_var": None,
        "reasoning_effort_levels": [],
        "reasoning_effort_constrained": False,
        "supports_numeric_effort": False,
    }
    assert describe_template_controls(None) == empty_expected
    assert describe_template_controls("   ") == empty_expected

    mm3 = "{%- if thinking_mode == 'enabled' %}<think>{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"
    got_mm3 = describe_template_controls(mm3)
    assert got_mm3["thinking_var"] == "thinking_mode"
    assert got_mm3["thinking_modes"] == ["on", "off", "adaptive"]

    # Fallback template with candidate names in Jinja comments or literal prose
    # must NOT report phantom effort levels.
    commented = (
        "{# Note: 'xhigh' and \"minimal\" and {% if reasoning_effort == 'max' %} are unused #}"
        "Use 'off' or \"medium\" in prose only.\n"
        "{%- if reasoning_effort == 'low' %}LOW{%- else %}HIGH{%- endif -%}"
        "{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    got_c = describe_template_controls(commented)
    assert got_c["reasoning_effort_var"] == "reasoning_effort"
    assert got_c["reasoning_effort_constrained"] is True
    assert got_c["reasoning_effort_levels"] == ["low"]

    # 1. Template concatenating bos_token + ... + eos_token must not raise UndefinedError.
    concat_tmpl = (
        "{{ bos_token + 'SYS:' }}"
        "{%- if reasoning_effort == 'low' %}LOW"
        "{%- elif reasoning_effort == 'high' %}HIGH"
        "{%- else %}{{ raise_exception('bad effort') }}{%- endif -%}"
        "{% for m in messages %}{{ m.content + eos_token }}{% endfor %}"
    )
    got_concat = describe_template_controls(concat_tmpl)
    assert got_concat["reasoning_effort_var"] == "reasoning_effort"
    assert got_concat["reasoning_effort_constrained"] is True
    assert got_concat["reasoning_effort_levels"] == ["low", "high"]

    # 2. 'no_think' inside a Jinja comment must NOT suppress off_by_budget or fake a switch.
    from gmlx.tui.reasoning import _has_thinking_switch, off_by_budget

    commented_no_think = (
        "{# do not treat no_think in a comment as a switch #}"
        "{%- if reasoning_effort == 'low' %}L{%- else %}H{%- endif -%}"
        "{% for m in messages %}<think></think>{{ m.content }}{% endfor %}"
    )
    assert _has_thinking_switch(commented_no_think) is False
    assert off_by_budget("off", commented_no_think) is True
    got_nt = describe_template_controls(commented_no_think)
    assert got_nt["thinking_var"] is None
    assert got_nt["off_by_budget"] is True

    # 3. Template failing on an unrelated missing variable must NOT claim constrained=True.
    broken_var = (
        "{{ mandatory_custom_ctx + ':' }}"
        "{%- if reasoning_effort == 'low' %}L{%- endif -%}"
        "{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    got_broken = describe_template_controls(broken_var)
    assert got_broken["reasoning_effort_var"] == "reasoning_effort"
    assert got_broken["reasoning_effort_constrained"] is False
    assert got_broken["reasoning_effort_levels"] == []
