#!/usr/bin/env python3
"""Chat-behavior patches: thinking budget, template kwargs, role
normalization, harmony split - carved from test_server_patches.py."""
from __future__ import annotations

import importlib
import types
from pathlib import Path

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

import gmlx.serve.patches as sp  # noqa: E402
from gmlx.serve.patches import _common as sp_common  # noqa: E402
from gmlx.serve.patches import chat_behavior as sp_chat  # noqa: E402
import gmlx.serve.bridge_vlm as serving  # noqa: E402
from gmlx.serve.patches import prefill  # noqa: E402
from gmlx.config import ResolvedModel  # noqa: E402

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_UTILS = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
_PKG = importlib.import_module("gmlx._vendor.mlx_vlm.server")

import atem_tokens as at  # noqa: E402
import mlx.core as mx  # noqa: E402
from test_server_patches import _FakeThinkTok  # noqa: E402


# 1b. thinking_budget enforcement fix (generate-<think> models)
def _drive(criteria, tokens):
    """Feed token ids; return the forced id (or None) the criteria emits each step."""
    return [criteria(t) for t in tokens]


def _armed(budget, prompt_open):
    cls = sp_chat._armed_thinking_budget_criteria_cls()
    return cls(tokenizer=_FakeThinkTok(), thinking_budget=budget,
               thinking_start_token="<think>", thinking_end_token="</think>",
               enable_thinking=True, prompt_open_thinking=prompt_open)


def test_armed_criteria_caps_generated_think():
    # prompt did NOT pre-fill <think> (Qwen3 case); the model generates it.
    c = _armed(3, prompt_open=False)
    assert c.in_thinking is False                       # not started in a block
    forced = _drive(c, [99, 1, 2, 3, 4, 5, 6])          # <think> then 6 words
    assert 10 in forced and 100 in forced              # forced \n then </think>
    assert forced.index(10) < forced.index(100)


def test_armed_criteria_caps_prefilled_think():
    # prompt pre-filled <think> (GLM-5.2 case): counting starts immediately.
    c = _armed(2, prompt_open=True)
    assert c.in_thinking is True
    forced = _drive(c, [1, 2, 3, 4, 5])
    assert 100 in forced                               # forced close


def test_armed_criteria_never_forces_non_thinking_answer():
    # thinking enabled + budget set, but the model never opens a <think> ->
    # no token is ever counted, so nothing is force-closed (no corruption).
    c = _armed(2, prompt_open=False)
    forced = _drive(c, [1, 2, 3, 4, 5, 6, 7, 8])
    assert all(f is None for f in forced)


def test_armed_criteria_reset_restores_prompt_seed():
    c = _armed(2, prompt_open=False)
    c.in_thinking = True
    c.reset_thinking_state()
    assert c.in_thinking is False                       # back to the prompt seed


def _built_criteria(args, prompt):
    """The criteria as the installed builder makes it."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        me = types.SimpleNamespace(tokenizer=_MsgThinkTok())
        return cls._make_thinking_budget_criteria(me, args, prompt)
    finally:
        cls._make_thinking_budget_criteria = original


class _MsgThinkTok(_FakeThinkTok):
    _MAP = dict(_FakeThinkTok._MAP, **{"Answer now.": [60, 61]})


def _builder_args(**kw):
    base = dict(thinking_budget=2, enable_thinking=False,
                thinking_start_token=None, thinking_end_token=None,
                thinking_budget_message="Answer now.")
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_budget_fix_builder_passes_message():
    crit = _built_criteria(_builder_args(), mx.array([[1, 99, 10]]))
    assert crit.in_thinking and crit.thinking_token_count == 1  # seeded
    assert _drive(crit, [5, 6, 60, 61, 100]) == [60, 61, 100, None, None]


def test_budget_fix_builder_takes_no_negative_budget():
    assert _built_criteria(_builder_args(thinking_budget=-1),
                           mx.array([[1, 99]])) is None


def test_mtp_build_hook_passes_message():
    from gmlx.serve.patches import mtp_thinking

    rg = types.SimpleNamespace(tokenizer=_MsgThinkTok())
    hook = mtp_thinking._build_hook(rg, _builder_args(thinking_budget=5),
                                    mx.array([[1, 99, 10]]))
    assert hook.forced_ids == [60, 61, 100]
    assert hook.in_thinking and hook.count == 1


def test_split_puts_message_in_reasoning():
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    text = "Plan the trip.Time is up, so I will answer now.</think>Day one."
    reasoning, content = sp_chat._split_thinking_keep_indent(
        rs, rs.ThinkingStreamState, "<think>" + text, "<think>", "</think>")
    assert reasoning == "Plan the trip.Time is up, so I will answer now."
    assert content == "Day one."


# ATEM (Muse Spark, Muse Glimmer) with the real token ids: the reasoning
# header is five tokens and ends on <|message|>, which opens every message.
# Counting must start only on the whole header, and a commentary <|eom|>
# must change nothing.
_ATEM_PROMPT = "<|start|>user<|message|>hi<|eot|><|start|>assistant"
_ATEM_REST = ("<|start|>assistant to=commentary<|message|>Working on it.<|eom|>"
              "<|start|>assistant to=user<|message|>Hello world foo bar<|eot|>")


def _atem_criteria(budget, tok):
    """The criteria as the installed builder makes it for an ATEM request."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        me = types.SimpleNamespace(tokenizer=tok)
        args = types.SimpleNamespace(
            thinking_budget=budget, enable_thinking=False,
            thinking_start_token=at.SELF_OPEN, thinking_end_token=at.EOM)
        prompt = mx.array([tok.encode(_ATEM_PROMPT)])
        return cls._make_thinking_budget_criteria(me, args, prompt)
    finally:
        cls._make_thinking_budget_criteria = original


def _atem_serve_run(crit, script, after, tok):
    """Drive the criteria as the batch loop does: a forced id replaces the
    model's next token. The model writes ``script`` until a close is forced,
    then ``after``."""
    src, rest, emitted, nxt = iter(tok.encode(script)), None, [], None
    while len(emitted) < 300:
        if nxt is not None:
            tid, src = nxt, None
            rest = rest or iter(tok.encode(after))
        else:
            tid = next(src if src is not None else rest, None)
            if tid is None:
                break
        emitted.append(tid)
        crit(tid)
        nxt = crit.pop_forced_token_id()
    return tok.decode(emitted)


@pytest.mark.parametrize("template", ["spark", "glimmer"])
def test_atem_serve_budget_caps_reasoning_only(template):
    tok = at.AtemTokenizer(template)
    crit = _atem_criteria(3, tok)
    assert crit.in_thinking is False
    text = _atem_serve_run(
        crit, " to=self<|message|>Thinking hard about it now.<|eom|>"
        + _ATEM_REST, _ATEM_REST, tok)
    assert text == (" to=self<|message|>Thinking hard\n<|eom|>"
                    + _ATEM_REST)


def test_atem_serve_budget_leaves_the_answer_alone():
    """The case that used to cut the answer after its first token: every
    <|message|> turned counting on. Three reasoning tokens fit a budget of
    4."""
    tok = at.AtemTokenizer()
    script = (" to=self<|message|>abc<|eom|>"
              "<|start|>assistant to=user<|message|>Hello world foo bar")
    crit = _atem_criteria(4, tok)
    assert _atem_serve_run(crit, script, "", tok) == script
    assert crit.thinking_token_count == 3


def test_atem_serve_commentary_first_then_capped_reasoning():
    tok = at.AtemTokenizer()
    head = " to=commentary<|message|>Hello world<|eom|><|start|>assistant"
    answer = "<|start|>assistant to=user<|message|>Hello world foo bar<|eot|>"
    crit = _atem_criteria(3, tok)
    text = _atem_serve_run(
        crit, head + " to=self<|message|>Thinking hard about it now.<|eom|>"
        + answer, answer, tok)
    assert text == (head + " to=self<|message|>Thinking hard\n<|eom|>"
                    + answer)


def test_atem_prompt_seed_reads_the_whole_header():
    tok = at.AtemTokenizer()
    me = types.SimpleNamespace(tokenizer=tok)
    args = types.SimpleNamespace(thinking_start_token=at.SELF_OPEN,
                                 thinking_end_token=at.EOM)
    opens = sp_chat._prompt_opens_thinking_tokens
    assert not opens(me, args, mx.array([tok.encode(_ATEM_PROMPT)]))
    assert opens(me, args, tok.encode(
        _ATEM_PROMPT + " to=self<|message|>Thinking"))
    assert not opens(me, args, tok.encode(
        _ATEM_PROMPT + " to=self<|message|>Thinking<|eom|>"))


def test_atem_serve_mtp_hook_completes_the_header_on_generated_tokens():
    from gmlx.serve.patches import mtp_thinking

    tok = at.AtemTokenizer()
    rg = types.SimpleNamespace(tokenizer=tok)
    args = types.SimpleNamespace(
        thinking_budget=3, thinking_start_token=at.SELF_OPEN,
        thinking_end_token=at.EOM)
    hook = mtp_thinking._build_hook(rg, args,
                                    mx.array([tok.encode(_ATEM_PROMPT)]))
    assert not hook.in_thinking
    for t in tok.encode(" to=self<|message|>Thinking hard about"):
        hook.observe(t)
    forced = hook.take_forced()
    assert forced is not None and forced[-1] == at.PIECES[at.EOM]


def test_prompt_tail_opens_thinking_cases():
    pairs = (("<think>", "</think>"),)
    f = sp_chat._prompt_tail_opens_thinking
    assert f("", pairs) is False
    assert f("plain prompt, no markers", pairs) is False
    assert f("<|im_start|>assistant\n<think>\n", pairs) is True   # Qwen3.6 pre-fill
    assert f("x<think>\n\n</think>\n\n", pairs) is False          # thinking off
    assert f("a<think>x</think>b<think>", pairs) is True          # last pair open
    assert f(None, pairs) is False


def test_stream_thinking_seed_reseeds_from_prompt():
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    cls = rs.ThinkingStreamState
    original_init = cls.__init__
    try:
        sp.install_stream_thinking_seed()
        assert getattr(cls.__init__, sp_chat._STREAM_SEED_FLAG, False)
        patched = cls.__init__
        sp.install_stream_thinking_seed()                    # idempotent
        assert cls.__init__ is patched
        tok = sp_chat._LAST_RENDERED_PROMPT.set("rendered, no thinking scaffold")
        try:
            st = cls(True)               # enable_thinking forced True (7b)
            assert st.in_thinking is False   # gemma-4 default-off: content mode
            sp_chat._LAST_RENDERED_PROMPT.set("<|im_start|>assistant\n<think>\n")
            st = cls(True)
            assert st.in_thinking is True    # Qwen3.6 pre-fill: reasoning first
            st = cls(False)
            assert st.in_thinking is True    # prompt truth beats the flag
            sp_chat._LAST_RENDERED_PROMPT.set(None)
            st = cls(True)
            assert st.in_thinking is True    # no render seen -> stock seed
        finally:
            sp_chat._LAST_RENDERED_PROMPT.reset(tok)
    finally:
        cls.__init__ = original_init


def test_stream_thinking_seed_wraps_render_binding():
    openai_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    original_fn = openai_mod.apply_chat_template
    original_init = rs.ThinkingStreamState.__init__
    try:
        openai_mod.apply_chat_template = lambda *a, **kw: "tail <think>\n"
        sp.install_stream_thinking_seed()
        wrapped = openai_mod.apply_chat_template
        assert getattr(wrapped, sp_chat._STREAM_SEED_FLAG, False)
        out = wrapped("processor", "config", [])
        assert out == "tail <think>\n"
        assert sp_chat._LAST_RENDERED_PROMPT.get() == out         # stashed
        sp_chat._LAST_RENDERED_PROMPT.set(None)
    finally:
        openai_mod.apply_chat_template = original_fn
        rs.ThinkingStreamState.__init__ = original_init


def test_nonstream_split_truncated_thinking_seeded_from_prompt():
    app_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    sp.install_stream_thinking_seed()
    split = app_mod._split_thinking_text
    assert getattr(split, sp_chat._STREAM_SEED_FLAG, False)
    tok = sp_chat._LAST_RENDERED_PROMPT.set(None)
    try:
        # No stashed render (off-request callers): stock classification.
        assert split("half a plan, cut off") == (None, "half a plan, cut off")
        sp_chat._LAST_RENDERED_PROMPT.set("<|im_start|>assistant\n<think>\n")
        # Prompt-opened block, no marker in the truncated text: reasoning.
        assert split("half a plan, cut off") == ("half a plan, cut off", "")
        # A close marker in the text keeps the stock split untouched.
        r, c = split("plan\n</think>\n\nanswer")
        assert r == "plan" and c == "answer"
        # Prompt did not open a block: stock classification.
        sp_chat._LAST_RENDERED_PROMPT.set("<|im_start|>assistant\n")
        assert split("just an answer") == (None, "just an answer")
    finally:
        sp_chat._LAST_RENDERED_PROMPT.reset(tok)


def test_nonstream_split_strips_xtml_section_markers():
    """Kimi-K3: the response/message closers and turn terminator must not
    leak into chat content; other think spellings stay untouched."""
    app_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    sp.install_stream_thinking_seed()
    split = app_mod._split_thinking_text
    tok = sp_chat._LAST_RENDERED_PROMPT.set(None)
    try:
        text = ("plan<|close|>think<|sep|><|open|>response<|sep|>"
                "2+2 equals 4.<|close|>response<|sep|>"
                "<|close|>message<|sep|><|end_of_msg|>")
        r, c = split(text, "<|open|>think<|sep|>", "<|close|>think<|sep|>")
        assert r == "plan"
        assert c == "2+2 equals 4."
        # Gate: a different think spelling passes content through unchanged.
        r, c = split("x</think>keep <|close|>message<|sep|> text",
                     "<think>", "</think>")
        assert c == "keep <|close|>message<|sep|> text"
    finally:
        sp_chat._LAST_RENDERED_PROMPT.reset(tok)


_XTML_PAIR = ("<|open|>think<|sep|>", "<|close|>think<|sep|>")


def _stream_split(monkeypatch, prompt, text, step, pair=_XTML_PAIR):
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    cls = rs.ThinkingStreamState
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(cls, "feed", cls.feed)
    sp.install_stream_thinking_seed()
    tok = sp_chat._LAST_RENDERED_PROMPT.set("<|open|>message<|sep|>" + prompt)
    try:
        st = cls(True, *pair)
        deltas = [st.feed(text[i:i + step]) for i in range(0, len(text), step)]
        deltas.append(st.feed("", last=True))
    finally:
        sp_chat._LAST_RENDERED_PROMPT.reset(tok)
    return ("".join(d.reasoning or "" for d in deltas),
            "".join(d.content or "" for d in deltas))


@pytest.mark.parametrize("prompt,text", [
    ("<|open|>think<|sep|>",
     "plan<|close|>think<|sep|><|open|>response<|sep|>2+2 equals 4."
     "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"),
    ("<|open|>response<|sep|>",
     "2+2 equals 4.<|close|>response<|sep|><|close|>message<|sep|>"),
])
@pytest.mark.parametrize("step", [1, 2, 5])
def test_stream_split_strips_xtml_section_markers(monkeypatch, prompt, text,
                                                  step):
    """Kimi-K3: the streamed content drops the section markers, also when
    a marker arrives split over chunks."""
    reasoning, content = _stream_split(monkeypatch, prompt, text, step)
    assert reasoning == ("plan" if "think" in prompt else "")
    assert content == "2+2 equals 4."


@pytest.mark.parametrize("prompt,text", [
    ("<|open|>think<|sep|>",
     "plan<|close|>think<|sep|><|open|>response<|sep|>\n\n  x = 1 \n"
     "<|close|>response<|sep|><|close|>message<|sep|>"),
    ("<|open|>response<|sep|>", " \n\tx < y\n\n  z <\n<|close|>response<|sep|>"),
    ("<|open|>response<|sep|>", "a <|close|>response<|sep|> \n"),
])
@pytest.mark.parametrize("step", [1, 3, 64])
def test_stream_xtml_content_trims_as_the_reply_split(monkeypatch, prompt,
                                                      text, step):
    """Kimi-K3: the streamed content keeps the whitespace the reply split
    keeps."""
    monkeypatch.setattr(_APP, "_split_thinking_text",
                        _APP._split_thinking_text)
    content = _stream_split(monkeypatch, prompt, text, step)[1]
    tok = sp_chat._LAST_RENDERED_PROMPT.set("<|open|>message<|sep|>" + prompt)
    try:
        want = _APP._split_thinking_text(text, *_XTML_PAIR)[1]
    finally:
        sp_chat._LAST_RENDERED_PROMPT.reset(tok)
    assert content == want


@pytest.mark.parametrize("step", [1, 4])
def test_stream_split_keeps_xtml_text_for_other_markers(monkeypatch, step):
    text = "x</think>keep <|close|>message<|sep|> text"
    _r, content = _stream_split(monkeypatch, "<think>", text, step,
                                ("<think>", "</think>"))
    assert content == "keep <|close|>message<|sep|> text"


def test_nonstream_split_keeps_first_line_code_indent():
    """The stock splitter .strip()s content, which deletes the first line's
    leading indent from verbatim-code replies. The seeded splitter trims
    newlines only, for every marker branch and the no-marker fallthrough."""
    app_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    sp.install_stream_thinking_seed()
    split = app_mod._split_thinking_text
    tok = sp_chat._LAST_RENDERED_PROMPT.set(None)
    try:
        # open+close pair
        r, c = split("<think>plan</think>\n\n    if x:\n        y()")
        assert r == "plan"
        assert c == "    if x:\n        y()"
        # close-only (prompt-opened block)
        r, c = split("plan\n</think>\n\n\tdoc = doc || document;")
        assert r == "plan"
        assert c == "\tdoc = doc || document;"
        # no marker at all
        assert split("    indented") == (None, "    indented")
        # whitespace-only content collapses to empty
        assert split("<think>plan</think>\n  \n") == ("plan", "")
        # XTML section strip keeps the indent too
        text = ("plan<|close|>think<|sep|><|open|>response<|sep|>"
                "    return 4;<|close|>response<|sep|><|end_of_msg|>")
        r, c = split(text, "<|open|>think<|sep|>", "<|close|>think<|sep|>")
        assert c == "    return 4;"
        # the /v1/responses module global got the same splitter
        assert rs._split_thinking is split
    finally:
        sp_chat._LAST_RENDERED_PROMPT.reset(tok)


def test_install_thinking_budget_fix_applies_and_idempotent():
    # Fail-loud guard: asserts the seam bound to the REAL mlx-vlm symbol, so a
    # rename of ResponseGenerator._make_thinking_budget_criteria turns into a CI
    # failure instead of a silent no-op.
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        patched = cls._make_thinking_budget_criteria
        assert patched is not original                       # actually bound
        assert getattr(patched, sp_chat._TBUDGET_FLAG, False)
        sp.install_thinking_budget_fix()                     # idempotent
        assert cls._make_thinking_budget_criteria is patched
    finally:
        cls._make_thinking_budget_criteria = original


def test_make_criteria_honors_budget_when_enable_thinking_false():
    # A configured thinking_budget must arm even when enable_thinking is False:
    # a group/profile config may disable thinking, but the model can still emit
    # <think>, and an explicit budget must cap it. None budget still opts out.
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        make = cls._make_thinking_budget_criteria
        me = types.SimpleNamespace(
            tokenizer=_FakeThinkTok(),
            _thinking_token_ids=lambda args: (99, 100),  # <think>=99, </think>=100
        )
        args = types.SimpleNamespace(
            thinking_budget=8, enable_thinking=False,
            thinking_start_token=None, thinking_end_token=None)
        # generate-style prompt (no open <think>): armed but not seeded in-block
        criteria = make(me, args, [1, 2, 3])
        assert criteria is not None                  # armed despite enable_thinking=False
        assert criteria.in_thinking is False
        # pre-fill prompt ending with an open <think> seeds in_thinking True, even
        # though enable_thinking is False - the cap must still fire (GLM-style).
        criteria2 = make(me, args, [1, 2, 99])
        assert criteria2 is not None and criteria2.in_thinking is True
        args.thinking_budget = None
        assert make(me, args, [1, 2, 3]) is None      # no budget -> still opts out
    finally:
        cls._make_thinking_budget_criteria = original


def test_the_budget_fix_owns_the_criteria_seam():
    # tbfix rebinds the criteria seam without delegating: one call runs its
    # construction, and a re-install sees its own flag and no-ops. The
    # request's seed rides its row settings, never this seam.
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    saved = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        crit = cls._make_thinking_budget_criteria
        assert getattr(crit, sp_chat._TBUDGET_FLAG, False)
        sp.install_thinking_budget_fix()
        assert cls._make_thinking_budget_criteria is crit    # re-install no-ops
        me = types.SimpleNamespace(
            tokenizer=_FakeThinkTok(),
            _thinking_token_ids=lambda args: (99, 100))
        args = types.SimpleNamespace(
            seed=7, temperature=1.0, thinking_budget=8, enable_thinking=False,
            thinking_start_token=None, thinking_end_token=None)
        out = crit(me, args, [1, 2, 3])
        assert out is not None and out.in_thinking is False  # tbfix ran
    finally:
        cls._make_thinking_budget_criteria = saved


# 7b. chat_template_kwargs passthrough
def _spec_ctkw(**ctkw):
    return ResolvedModel(id="m", path="/p", sampling={}, load={}, cache={},
                         system=None, speculative=False, mmproj=None,
                         draft_gguf=None, pin=False, ttl_s=None,
                         chat_template_kwargs=ctkw)


def test_merged_template_kwargs_request_wins_over_profile():
    spec = _spec_ctkw(preserve_thinking=True, foo="profile")
    request = types.SimpleNamespace(chat_template_kwargs={"foo": "request"})
    merged = sp_chat._merged_template_kwargs(request, spec)
    assert merged == {"preserve_thinking": True, "foo": "request"}


def test_merged_template_kwargs_each_side_alone_and_empty():
    # request only (single-model mode: no active spec)
    req = types.SimpleNamespace(chat_template_kwargs={"preserve_thinking": True})
    assert sp_chat._merged_template_kwargs(req, None) == {"preserve_thinking": True}
    # profile only (request carries nothing)
    spec = _spec_ctkw(preserve_thinking=False)
    assert sp_chat._merged_template_kwargs(types.SimpleNamespace(), spec) == {
        "preserve_thinking": False}
    # neither => {}
    assert sp_chat._merged_template_kwargs(types.SimpleNamespace(), None) == {}


def test_merged_template_kwargs_spec_thinking_controls_mapped():
    """Profile-level thinking/reasoning_effort are dedicated controls: mapped
    onto whatever switch the serving model's template reads."""
    spec = _spec_ctkw()
    spec.thinking = "off"
    req = types.SimpleNamespace()
    assert sp_chat._merged_template_kwargs(
        req, spec, "{% if enable_thinking %}...{% endif %}") == \
        {"enable_thinking": False}
    assert sp_chat._merged_template_kwargs(
        req, spec,
        "{% if reasoning_effort in ['low','high','no_think'] %}{% endif %}") == \
        {"reasoning_effort": "no_think"}
    spec.thinking = "adaptive"
    assert sp_chat._merged_template_kwargs(
        req, spec, '{% if thinking_mode == "adaptive" %}{% endif %}') == \
        {"thinking_mode": "adaptive"}
    spec.thinking = None
    spec.reasoning_effort = "high"
    assert sp_chat._merged_template_kwargs(
        req, spec, '{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{%- endif %}') == \
        {"reasoning_effort": "high"}


def test_merged_template_kwargs_request_kwargs_beat_spec_controls():
    """A request's explicit chat_template_kwargs pass through verbatim and win
    over the profile's mapped controls."""
    spec = _spec_ctkw()
    spec.thinking = "off"
    spec.reasoning_effort = "low"
    req = types.SimpleNamespace(
        chat_template_kwargs={"enable_thinking": True})
    merged = sp_chat._merged_template_kwargs(
        req, spec, "{% if enable_thinking %}{% endif %} reasoning_effort")
    assert merged["enable_thinking"] is True
    assert merged["reasoning_effort"] == "low"


@pytest.mark.parametrize("key", sorted(sp_chat._template_call_keys()))
def test_a_request_key_that_is_a_template_call_parameter_is_a_400(key):
    """chat_template would make the server render the client's Jinja; every
    other parameter of the template call changes what it returns or collides
    with an argument the handler passes itself."""
    from fastapi import HTTPException

    req = types.SimpleNamespace(chat_template_kwargs={key: "x", "foo": 1})
    with pytest.raises(HTTPException) as e:
        sp_chat._merged_template_kwargs(req, None)
    assert e.value.status_code == 400
    assert repr(key) in e.value.detail


def test_template_kwargs_that_are_not_an_object_are_a_400():
    from fastapi import HTTPException

    req = types.SimpleNamespace(chat_template_kwargs="enable_thinking=false")
    with pytest.raises(HTTPException) as e:
        sp_chat._merged_template_kwargs(req, None)
    assert e.value.status_code == 400
    assert e.value.detail.startswith("chat_template_kwargs must be an object")


def test_a_refusal_from_the_arg_builder_reads_as_its_message():
    """The routes answer an error from _build_gen_args with str(e), so a
    refusal's str() is its message, never "400: " and the message."""
    from fastapi import HTTPException

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")

    def stub(request, processor=None, tenant_id=None):
        return gen.GenerationArguments()

    _APP._build_gen_args = stub
    sp.install_gen_args_profile_injection()
    sp.install_chat_template_kwargs()
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs={"chat_template": "x"})
    with pytest.raises(HTTPException) as e:
        _APP._build_gen_args(req)
    assert e.value.status_code == 400
    assert str(e.value) == e.value.detail
    assert str(e.value).startswith("chat_template_kwargs names 'chat_template'")


def test_the_template_call_keys_cover_the_named_parameters_of_every_call():
    import inspect

    import transformers
    from gmlx._vendor.mlx_vlm import prompt_utils

    for fn in (transformers.PreTrainedTokenizerBase.apply_chat_template,
               transformers.ProcessorMixin.apply_chat_template,
               prompt_utils.apply_chat_template, prompt_utils.get_chat_template):
        named = {p.name for p in inspect.signature(fn).parameters.values()
                 if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
        assert named <= sp_chat._template_call_keys()
    # The config parser has no introspection, so its fixed list must hold
    # the same names.
    from gmlx.config import TEMPLATE_CALL_KEYS
    assert sp_chat._template_call_keys() == TEMPLATE_CALL_KEYS


def test_install_chat_template_kwargs_forwards_into_to_template_kwargs():
    """End-to-end seam: the gen-args wrapper stashes the merged dict and the
    patched to_template_kwargs folds it into what mlx-vlm hands the template."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")

    def stub(request, processor=None, tenant_id=None):
        return gen.GenerationArguments()

    _APP._build_gen_args = stub
    sp.install_gen_args_profile_injection()
    sp.install_chat_template_kwargs()
    fn = _APP._build_gen_args
    assert getattr(fn, sp_chat._CTKW_FLAG, False)        # stash carried on the chain

    spec = _spec_ctkw(preserve_thinking=True)
    tok = serving.set_active_spec(spec)
    try:
        req = types.SimpleNamespace(model_fields_set=set(),
                                    chat_template_kwargs={"foo": "bar"})
        args = _APP._build_gen_args(req)
    finally:
        serving.reset_active_spec(tok)
    kw = args.to_template_kwargs()
    assert kw["preserve_thinking"] is True          # from the profile
    assert kw["foo"] == "bar"                        # from the request
    # enable_thinking was not explicit (request/spec/env) -> dropped from the
    # template kwargs so the chat template's own default governs (b90aa60),
    # while the args flag stays True for the generation path.
    assert "enable_thinking" not in kw
    assert args.enable_thinking is True

    # explicitly set on the request -> preserved verbatim
    spec = _spec_ctkw()
    tok = serving.set_active_spec(spec)
    try:
        req = types.SimpleNamespace(model_fields_set={"enable_thinking"},
                                    chat_template_kwargs=None,
                                    enable_thinking=False)
        args = _APP._build_gen_args(req)
    finally:
        serving.reset_active_spec(tok)
    assert "enable_thinking" in args.to_template_kwargs()


def test_install_chat_template_kwargs_idempotent_and_noop_default():
    sp.install_chat_template_kwargs()
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    first = gen.GenerationArguments.to_template_kwargs
    sp.install_chat_template_kwargs()
    assert gen.GenerationArguments.to_template_kwargs is first
    # a request/spec with no kwargs leaves to_template_kwargs untouched (stock keys)
    assert gen.GenerationArguments().to_template_kwargs() == {
        "enable_thinking": gen.GenerationArguments().enable_thinking}


_KIMI_TAIL = (
    "{%- if thinking is defined and thinking is false -%}<think></think>"
    "{%- else -%}<think>{%- endif -%}")


def test_request_thinking_off_maps_onto_kimi_bare_switch():
    """A plain --thinking value forwarded by the chat client (or any client's
    `thinking: "off"`) must reach the template as the model's own switch
    spelling - Kimi K2.x reads a bare `thinking` variable."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    proc = types.SimpleNamespace(chat_template=_KIMI_TAIL)
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None, thinking="off")
    out = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert out._kq_template_kwargs == {"thinking": False}
    assert out.enable_thinking is False
    assert out._kq_thinking_explicit is True

    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None, thinking="on")
    out = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert out._kq_template_kwargs == {"thinking": True}
    assert out.enable_thinking is True


@pytest.mark.parametrize("name", ["gptoss_template.jinja", "beam_template.jinja",
                                  "muse_spark_template.jinja"])
def test_request_thinking_off_without_a_switch_sets_a_budget_of_zero(name):
    """These templates have no thinking switch, so a request's thinking off
    is a thinking budget of 0. A request's own budget wins."""
    from pathlib import Path

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    template = (Path(__file__).parents[1] / "fixtures" / name).read_text()
    proc = types.SimpleNamespace(chat_template=template)
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None, thinking="off")
    out = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert out.thinking_budget == 0
    assert out._kq_off_budget is True
    assert "enable_thinking" not in (getattr(out, "_kq_template_kwargs", None) or {})

    out = sp_chat._stash_template_kwargs(
        gen.GenerationArguments(thinking_budget=32), req, proc)
    assert out.thinking_budget == 32

    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None, thinking="on")
    out = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert out.thinking_budget is None


def test_thinking_off_on_a_preopened_block_closes_before_the_first_token():
    """Thinking off on a template with no switch that opens the block in the
    generation prompt: the reply's reasoning is the bare close alone."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    proc = types.SimpleNamespace(
        chat_template="{{ '<|im_start|>assistant\\n<think>\\n' }}")
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None, thinking="off")
    args = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert args.thinking_budget == 0
    crit = _built_criteria(args, mx.array([[1, 99, 10]]))
    assert crit.in_thinking
    assert crit.first_forced_token_id(False) == 10
    assert _drive(crit, [10, 100, 5]) == [100, None, None]


@pytest.mark.parametrize("tools, steered", [(None, True), ([], True),
                                             ([{"type": "function"}], False)])
def test_request_tools_decide_whether_a_forced_close_opens_the_answer(
        tools, steered):
    """With no tools declared, a harmony close also writes the final header,
    so the model cannot follow it with an undeclared tool call."""
    from pathlib import Path

    import beam_tokens as bt

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    template = (Path(__file__).parents[1] / "fixtures"
                / "beam_template.jinja").read_text()
    proc = types.SimpleNamespace(chat_template=template)
    req = types.SimpleNamespace(model_fields_set=set(), chat_template_kwargs=None,
                                thinking="off", tools=tools)
    args = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert args._kq_has_tools is not steered
    args.thinking_start_token, args.thinking_end_token = bt.START, bt.END
    tok = bt.BeamTokenizer()
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        crit = cls._make_thinking_budget_criteria(
            types.SimpleNamespace(tokenizer=tok), args,
            mx.array([tok.encode("<|start|>user<|message|>hi<|end|>"
                                 "<|start|>assistant")]))
    finally:
        cls._make_thinking_budget_criteria = original
    header = tok.encode("<|start|>assistant<|channel|>final<|message|>")
    assert crit._steer == (header if steered else [])


def test_request_reasoning_effort_field_maps_onto_template():
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    proc = types.SimpleNamespace(chat_template="reads reasoning_effort")
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None,
                                reasoning_effort="low")
    out = sp_chat._stash_template_kwargs(gen.GenerationArguments(), req, proc)
    assert out._kq_template_kwargs == {"reasoning_effort": "low"}
    assert out.enable_thinking is True             # effort alone: not a switch
    assert out._kq_thinking_explicit is False


_SWITCH_TEMPLATE = "{% if enable_thinking %}<think>{% endif %}"


def _build_with_server_thinking(monkeypatch, req, *, sampling=None,
                                env=None, template=_SWITCH_TEMPLATE):
    """Run the installed gen-args chain (profile injection, then the
    template-kwargs stash) with a server-side enable_thinking from the
    profile sampling block or MLX_VLM_ENABLE_THINKING."""
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    if env is None:
        monkeypatch.delenv("MLX_VLM_ENABLE_THINKING", raising=False)
    else:
        monkeypatch.setenv("MLX_VLM_ENABLE_THINKING", env)

    def stub(request, processor=None, tenant_id=None):
        # mlx-vlm: the request field, else the environment variable.
        flag = (request.enable_thinking
                if "enable_thinking" in request.model_fields_set
                else gen.get_server_enable_thinking())
        return gen.GenerationArguments(enable_thinking=flag)

    monkeypatch.setattr(_APP, "_build_gen_args", stub)
    sp.install_gen_args_profile_injection()
    sp.install_chat_template_kwargs()
    spec = ResolvedModel(id="m", path="/p", sampling=sampling or {}, load={},
                         cache={}, system=None, speculative=False,
                         mmproj=None, draft_gguf=None, pin=False, ttl_s=None)
    proc = types.SimpleNamespace(chat_template=template)
    tok = serving.set_active_spec(spec)
    try:
        return _APP._build_gen_args(req, proc)
    finally:
        serving.reset_active_spec(tok)


@pytest.mark.parametrize("control", ["off", {"type": "disabled"}])
@pytest.mark.parametrize("server", ["profile", "env"])
def test_request_thinking_control_beats_server_enable_thinking(
        monkeypatch, control, server):
    """A server-wide enable_thinking (profile sampling or the environment
    variable) is a default: a request's own thinking control still wins."""
    req = types.SimpleNamespace(model_fields_set={"thinking"},
                                chat_template_kwargs=None, thinking=control)
    kwargs = ({"sampling": {"enable_thinking": True}} if server == "profile"
              else {"env": "1"})
    args = _build_with_server_thinking(monkeypatch, req, **kwargs)
    assert args.enable_thinking is False
    assert args.to_template_kwargs()["enable_thinking"] is False


@pytest.mark.parametrize("server", ["profile", "env"])
def test_server_enable_thinking_kept_without_request_control(
        monkeypatch, server):
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None)
    kwargs = ({"sampling": {"enable_thinking": True}} if server == "profile"
              else {"env": "1"})
    args = _build_with_server_thinking(monkeypatch, req, **kwargs)
    assert args.enable_thinking is True
    assert args.to_template_kwargs()["enable_thinking"] is True


def test_request_enable_thinking_beats_request_thinking_control(monkeypatch):
    req = types.SimpleNamespace(model_fields_set={"enable_thinking", "thinking"},
                                chat_template_kwargs=None,
                                enable_thinking=True, thinking="off")
    args = _build_with_server_thinking(
        monkeypatch, req, sampling={"enable_thinking": False})
    assert args.enable_thinking is True
    assert args.to_template_kwargs()["enable_thinking"] is True


# Hy4's chat template, byte for byte the one Hy4-Flash and full Hy4 carry.
_HY4_TEMPLATE = Path(__file__).parents[1] / "fixtures" / "hy4_flash_template.jinja"


def _hy4_system_line(args) -> str:
    """The reasoning line Hy4's own template renders for ``args``."""
    from transformers.utils.chat_template_utils import render_jinja_template

    out = render_jinja_template(
        [[{"role": "user", "content": "hi"}]],
        chat_template=_HY4_TEMPLATE.read_text(),
        add_generation_prompt=True, **args.to_template_kwargs())
    rendered = out[0] if isinstance(out, tuple) else out
    text = rendered[0] if isinstance(rendered, list) else rendered
    return text.split("reasoning_effort:")[1][:8]


@pytest.mark.parametrize("fields, server, effort", [
    # The request's enable_thinking, over its own reasoning_effort.
    ({"enable_thinking": False}, {}, "no_think"),
    ({"enable_thinking": False, "reasoning_effort": "high"}, {}, "no_think"),
    ({"enable_thinking": True, "reasoning_effort": "no_think"}, {}, "high"),
    ({"enable_thinking": True, "reasoning_effort": "low"}, {}, "low"),
    # The server's, under the request's controls.
    ({}, {"sampling": {"enable_thinking": False}}, "no_think"),
    ({}, {"env": "0"}, "no_think"),
    ({"reasoning_effort": "low"}, {"env": "0"}, "low"),
    ({"thinking": "on"}, {"sampling": {"enable_thinking": False}}, "high"),
])
def test_enable_thinking_reaches_hy4_as_its_reasoning_effort(
        monkeypatch, fields, server, effort):
    """Hy4's template reads no enable_thinking: its off is reasoning_effort
    no_think. An enable_thinking from the request or the server lands
    there, as thinking on/off does."""
    req = types.SimpleNamespace(model_fields_set=set(fields),
                                chat_template_kwargs=None, **fields)
    args = _build_with_server_thinking(
        monkeypatch, req, template=_HY4_TEMPLATE.read_text(), **server)
    assert _hy4_system_line(args).startswith(effort)


@pytest.mark.parametrize("fields, kwargs, effort", [
    # The vLLM and OpenAI client spelling.
    ({}, {"enable_thinking": False}, "no_think"),
    ({}, {"enable_thinking": "false"}, "no_think"),
    ({}, {"thinking": {"type": "disabled"}}, "no_think"),
    # Over the request's top-level controls.
    ({"enable_thinking": True}, {"enable_thinking": False}, "no_think"),
    ({"reasoning_effort": "low"}, {"enable_thinking": False}, "no_think"),
    ({"enable_thinking": False}, {"enable_thinking": True}, "high"),
    # A switch the same kwargs name stays as they set it.
    ({}, {"enable_thinking": False, "reasoning_effort": "low"}, "low"),
])
def test_template_kwarg_enable_thinking_reaches_hy4_as_its_reasoning_effort(
        monkeypatch, fields, kwargs, effort):
    """chat_template_kwargs enable_thinking lands on Hy4's reasoning_effort
    as the top-level field does."""
    req = types.SimpleNamespace(model_fields_set=set(fields),
                                chat_template_kwargs=kwargs, **fields)
    args = _build_with_server_thinking(
        monkeypatch, req, template=_HY4_TEMPLATE.read_text())
    assert _hy4_system_line(args).startswith(effort)


@pytest.mark.parametrize("fields, kwargs, mode", [
    ({"enable_thinking": False}, None, "disabled"),
    ({"enable_thinking": True}, None, "enabled"),
    ({}, {"enable_thinking": False}, "disabled"),
    ({}, {"enable_thinking": False, "thinking_mode": "adaptive"}, "adaptive"),
])
def test_enable_thinking_reaches_a_thinking_mode_template(
        monkeypatch, fields, kwargs, mode):
    """A template that reads thinking_mode in place of enable_thinking."""
    req = types.SimpleNamespace(model_fields_set=set(fields),
                                chat_template_kwargs=kwargs, **fields)
    args = _build_with_server_thinking(
        monkeypatch, req,
        template='{% if thinking_mode == "adaptive" %}{% endif %}')
    assert args.to_template_kwargs()["thinking_mode"] == mode


class _RecordingTok:
    """A tokenizer stand-in that records the kwargs a render passes it."""
    chat_template = "{{ messages }}"

    def __init__(self):
        self.kwargs = {}

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "rendered"


def test_an_absent_enable_thinking_reaches_the_template_absent():
    """A render with no enable_thinking leaves the template's own default
    in charge. An explicit value passes through as sent."""
    sp.install_chat_template_kwargs()
    pu = importlib.import_module("gmlx._vendor.mlx_vlm.prompt_utils")
    tok = _RecordingTok()
    msgs = [{"role": "user", "content": "hi"}]
    assert pu.get_chat_template(tok, msgs, True) == "rendered"
    assert "enable_thinking" not in tok.kwargs
    for value in (False, True):
        pu.get_chat_template(tok, msgs, True, enable_thinking=value)
        assert tok.kwargs["enable_thinking"] is value


class _GateTok:
    """A tokenizer stand-in that renders through transformers, with the
    thinking gate of a Qwen3 template."""
    chat_template = ("{% if enable_thinking is defined and enable_thinking "
                     "is false %}NOTHINK{% else %}THINK{% endif %}")

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, **kwargs):
        from transformers.utils.chat_template_utils import (
            render_jinja_template)

        out = render_jinja_template(
            [messages], chat_template=self.chat_template,
            add_generation_prompt=add_generation_prompt, **kwargs)
        rendered = out[0] if isinstance(out, tuple) else out
        return rendered[0] if isinstance(rendered, list) else rendered


def test_a_served_render_keeps_the_templates_thinking_default():
    sp.install_chat_template_kwargs()
    pu = importlib.import_module("gmlx._vendor.mlx_vlm.prompt_utils")
    msgs = [{"role": "user", "content": "hi"}]
    assert pu.get_chat_template(_GateTok(), msgs, True) == "THINK"
    assert pu.get_chat_template(_GateTok(), msgs, True,
                                enable_thinking=False) == "NOTHINK"


def _served(raw):
    """The processor serve builds for a text GGUF, over a real mlx-lm
    TokenizerWrapper."""
    from gmlx._vendor.mlx_lm.tokenizer_utils import TokenizerWrapper

    wrapper = TokenizerWrapper(raw)
    return wrapper, serving._GgufServerProcessor(wrapper, raw, None)


class _PlainGateTok(_GateTok):
    """A template that thinks unless told not to, over a vocab with no
    think tokens."""
    eos_token_id = 0

    def get_vocab(self):
        return {"a": 0}


class _ThinkVocabOffTok(_GateTok):
    """A template that thinks only when asked, over a vocab with think
    tokens, as Qwen3.5-9B and Gemma 4 have."""
    eos_token_id = 0
    chat_template = ("{% if enable_thinking is defined and enable_thinking "
                     "%}THINK{% else %}NOTHINK{% endif %}")

    def get_vocab(self):
        return {"a": 0, "<think>": 1, "</think>": 2}


def test_a_served_text_render_keeps_a_template_default_on():
    pu = importlib.import_module("gmlx._vendor.mlx_vlm.prompt_utils")
    wrapper, proc = _served(_PlainGateTok())
    assert not wrapper.has_thinking
    msgs = [{"role": "user", "content": "hi"}]
    assert pu.get_chat_template(proc, msgs, True) == "THINK"
    assert pu.get_chat_template(proc, msgs, True,
                                enable_thinking=False) == "NOTHINK"


def test_a_served_text_render_keeps_a_template_default_off():
    pu = importlib.import_module("gmlx._vendor.mlx_vlm.prompt_utils")
    wrapper, proc = _served(_ThinkVocabOffTok())
    assert wrapper.has_thinking
    msgs = [{"role": "user", "content": "hi"}]
    assert pu.get_chat_template(proc, msgs, True) == "NOTHINK"
    assert pu.get_chat_template(proc, msgs, True,
                                enable_thinking=True) == "THINK"


def test_the_prefill_gate_takes_the_served_text_processor():
    _, proc = _served(_ThinkVocabOffTok())
    assert prefill._renders_template_text(proc)


# The old-style role dispatch from issue #66: no developer alias, else-raise.
_ROLE_RAISE_TMPL = ("{% if m.role == 'system' %}{% elif m.role == 'user' %}"
                    "{% else %}{{ raise_exception('Unexpected message role.') }}"
                    "{% endif %}")


def test_normalize_developer_roles():
    msgs = [{"role": "developer", "content": "terse"},
            {"role": "user", "content": "hi"}, "not-a-dict"]
    out = sp_chat._normalize_developer_roles(msgs, _ROLE_RAISE_TMPL)
    assert out[0] == {"role": "system", "content": "terse"}
    assert out[1]["role"] == "user" and out[2] == "not-a-dict"
    assert msgs[0]["role"] == "developer"          # input not mutated
    # a template that handles developer gets the messages verbatim
    assert sp_chat._normalize_developer_roles(
        msgs, "role == 'developer'") is msgs
    # nothing to rewrite -> same object
    plain = [{"role": "user", "content": "hi"}]
    assert sp_chat._normalize_developer_roles(plain, _ROLE_RAISE_TMPL) is plain
    assert sp_chat._normalize_developer_roles("prompt", _ROLE_RAISE_TMPL) == \
        "prompt"


def test_install_role_normalization_rewrites_before_render():
    """Issue #66: a developer-role request against a template without the
    alias must render as system instead of raising in the template."""
    class _Recorder:
        chat_template = _ROLE_RAISE_TMPL

        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return "rendered"

    from gmlx.upstream.patching import wrapped_with

    sp.install_role_normalization()
    openai = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    # An earlier install in this process can sit under later wrappers.
    assert wrapped_with(openai.apply_chat_template, sp_chat._ROLE_NORM_FLAG)

    tok = _Recorder()
    out = openai.apply_chat_template(
        tok, {"model_type": "gguf-llama"},
        [{"role": "developer", "content": "terse"},
         {"role": "user", "content": "hi"}])
    assert out == "rendered"
    assert [m["role"] for m in tok.messages
            if isinstance(m, dict) and "role" in m][:2] == ["system", "user"]

    # idempotent
    fn = openai.apply_chat_template
    sp.install_role_normalization()
    assert openai.apply_chat_template is fn


def test_instruction_merge_leaves_developer_messages_in_place():
    """mlx-vlm merges system and developer messages into one leading system
    message. Called with the messages alone (chat completions), the merge
    leaves developer messages where they were; called with instructions
    (Responses), it runs stock."""
    from gmlx.upstream.patching import wrapped_with

    sp.install_role_normalization()
    openai = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    merge = openai._normalize_instruction_messages
    assert wrapped_with(merge, sp_chat._ROLE_NORM_FLAG)

    dev = {"role": "developer", "content": "D"}
    msgs = [{"role": "system", "content": "S"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
            dev,
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "go"}]
    assert merge(msgs) == "S\n\nS2"
    assert msgs == [{"role": "system", "content": "S\n\nS2"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"},
                    {"role": "developer", "content": "D"},
                    {"role": "user", "content": "go"}]
    assert msgs[3] is dev
    only_dev = [dev, {"role": "user", "content": "hi"}]
    assert merge(only_dev) is None and only_dev[0] is dev

    resp = [{"role": "developer", "content": "D"},
            {"role": "user", "content": "hi"}]
    assert merge(resp, "I") == "I\n\nD"
    assert resp == [{"role": "system", "content": "I\n\nD"},
                    {"role": "user", "content": "hi"}]

    # idempotent
    sp.install_role_normalization()
    assert openai._normalize_instruction_messages is merge


def test_template_error_becomes_clean_400():
    """A raise_exception from the chat template answers 400 with the
    template's message; template bugs (subclasses) stay 500, clean body."""
    import jinja2
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    app = _APP.app
    if not any(getattr(r, "path", None) == "/test/raise-template"
               for r in app.router.routes):
        @app.get("/test/raise-template")
        async def _raise_template():
            raise jinja2.exceptions.TemplateError("Unexpected message role.")

        @app.get("/test/raise-template-bug")
        async def _raise_template_bug():
            raise jinja2.exceptions.TemplateSyntaxError("bad", 1)

        @app.get("/test/raise-template-wrapped")
        async def _raise_template_wrapped():
            # The catch-all of mlx-vlm's chat routes.
            try:
                raise jinja2.exceptions.TemplateError("Unexpected item type in content.")
            except Exception as e:
                raise HTTPException(status_code=500,
                                    detail=f"An unexpected error occurred: {e}")

        @app.get("/test/raise-other-wrapped")
        async def _raise_other_wrapped():
            try:
                raise RuntimeError("boom")
            except Exception as e:
                raise HTTPException(status_code=500,
                                    detail=f"An unexpected error occurred: {e}")

    sp.install_resolver_error_handlers()
    client = TestClient(app, raise_server_exceptions=False)
    r = client.get("/test/raise-template")
    assert r.status_code == 400
    assert r.json()["error"] == {
        "type": "invalid_request_error",
        "message": "chat template rejected the conversation: "
                   "Unexpected message role."}
    r2 = client.get("/test/raise-template-bug")
    assert r2.status_code == 500
    assert r2.json()["error"]["type"] == "server_error"
    assert "chat template failed to render" in r2.json()["error"]["message"]
    r3 = client.get("/test/raise-template-wrapped")
    assert r3.status_code == 400
    assert r3.json()["error"]["message"] == (
        "chat template rejected the conversation: Unexpected item type in content.")
    r4 = client.get("/test/raise-other-wrapped")
    assert r4.status_code == 500
    assert r4.json()["error"]["type"] == "server_error"


# harmony (gpt-oss) serve-side split
_HARMONY_PROMPT = ("<|start|>system<|message|>You are helpful.<|end|>"
                   "<|start|>user<|message|>hi<|end|><|start|>assistant")
_HARMONY_REPLY = ('<|channel|>analysis<|message|>User greets; keep it short.'
                  "<|end|><|start|>assistant<|channel|>final<|message|>"
                  "Hello! How can I help?")


def test_nonstream_split_harmony_reply():
    app_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    sp.install_stream_thinking_seed()
    split = app_mod._split_thinking_text
    tok = sp_chat._LAST_RENDERED_PROMPT.set(None)
    try:
        r, c = split(_HARMONY_REPLY)
        assert r == "User greets; keep it short."
        assert c == "Hello! How can I help?"
        assert "<|" not in c and "<|" not in r
        # Length-capped inside analysis: all reasoning, empty content
        # (the truncated-thinking convention).
        r, c = split("<|channel|>analysis<|message|>Entry 55 reads 4")
        assert r == "Entry 55 reads 4"
        assert c == ""
        # Gemma's lopsided spelling must not take the harmony branch.
        r, c = split("<|channel>thought\nplan\n<channel|>Hi there.")
        assert c and "<|channel|>" not in c
    finally:
        sp_chat._LAST_RENDERED_PROMPT.reset(tok)


def test_stream_harmony_filter_routes_channels():
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    cls = rs.ThinkingStreamState
    original_init = cls.__init__
    original_feed = cls.feed
    try:
        sp.install_stream_thinking_seed()
        tok = sp_chat._LAST_RENDERED_PROMPT.set(_HARMONY_PROMPT)
        try:
            st = cls(True)
            assert getattr(st, "_kq_harmony", None) is not None
            reasoning, content, closes = [], [], 0
            for i in range(0, len(_HARMONY_REPLY), 7):
                d = st.feed(_HARMONY_REPLY[i:i + 7])
                if d.reasoning:
                    reasoning.append(d.reasoning)
                if d.content:
                    content.append(d.content)
                closes += bool(d.thinking_closed)
            assert "".join(reasoning) == "User greets; keep it short."
            assert "".join(content) == "Hello! How can I help?"
            assert closes == 1
            # Non-harmony prompt: the stock state machine still drives.
            sp_chat._LAST_RENDERED_PROMPT.set("<|im_start|>assistant\n<think>\n")
            st = cls(True)
            assert getattr(st, "_kq_harmony", None) is None
            d = st.feed("plan</think>answer")
            assert d.reasoning == "plan" and d.content == "answer"
        finally:
            sp_chat._LAST_RENDERED_PROMPT.reset(tok)
    finally:
        cls.__init__ = original_init
        cls.feed = original_feed


def test_faithful_history_aliases_gpt_oss_thinking():
    from gmlx.serve.patches import render as sp_render

    def fake(processor, config, prompt, add_generation_prompt=True,
             return_messages=False, num_images=0, num_audios=0, **kwargs):
        return [dict(m) for m in prompt]

    # Exercise through the installer against a stub target module.
    target = types.SimpleNamespace(apply_chat_template=fake)
    orig_targets = sp_common._render_target_modules
    sp_common._render_target_modules = lambda: [target]
    try:
        sp_render.install_faithful_history()
    finally:
        sp_common._render_target_modules = orig_targets
    wrapped = target.apply_chat_template
    assert wrapped is not fake
    msgs = wrapped(
        "processor", {"model_type": "gpt_oss"},
        [{"role": "assistant", "content": "Hi.",
          "reasoning_content": "Short greeting."}],
        return_messages=True)
    assert msgs[0]["thinking"] == "Short greeting."
    # Explicit thinking key wins; non-gpt-oss untouched.
    msgs = wrapped(
        "processor", {"model_type": "gpt_oss"},
        [{"role": "assistant", "content": "Hi.", "thinking": "keep",
          "reasoning_content": "drop"}],
        return_messages=True)
    assert msgs[0]["thinking"] == "keep"
    msgs = wrapped(
        "processor", {"model_type": "qwen3"},
        [{"role": "assistant", "content": "Hi.",
          "reasoning_content": "r"}],
        return_messages=True)
    assert "thinking" not in msgs[0]


# K2 Horizon names one think pair per reasoning_effort. Each request takes
# the pair its rendered prompt opens, so every marker reader agrees.
def _k2_request_args(effort, *, proc, render_out, **args_kw):
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    openai_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.openai")
    original_fn = openai_mod.apply_chat_template
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    original_init = rs.ThinkingStreamState.__init__
    req = types.SimpleNamespace(model_fields_set=set(),
                                chat_template_kwargs=None,
                                reasoning_effort=effort)
    tok = sp_chat._LAST_GEN_ARGS.set(None)
    try:
        openai_mod.apply_chat_template = lambda *a, **kw: render_out
        sp.install_stream_thinking_seed()
        args = sp_chat._stash_template_kwargs(
            gen.GenerationArguments(**args_kw), req, proc)
        out = openai_mod.apply_chat_template(proc, "config", [])
        return args, out
    finally:
        openai_mod.apply_chat_template = original_fn
        rs.ThinkingStreamState.__init__ = original_init
        sp_chat._LAST_GEN_ARGS.reset(tok)
        sp_chat._LAST_RENDERED_PROMPT.set(None)


@pytest.mark.parametrize("effort", ["high", "medium", "low"])
def test_k2_request_effort_picks_the_server_markers(effort):
    import k2_think_tokens as k2

    tok = k2.K2Tokenizer()
    proc = types.SimpleNamespace(chat_template=k2.TEMPLATE, tokenizer=tok)
    prompt = k2.generation_prompt(effort)
    args, _ = _k2_request_args(effort, proc=proc, render_out=prompt)
    start, end = k2.PAIRS[effort]
    assert (args.thinking_start_token, args.thinking_end_token) == (start, end)

    rg = types.SimpleNamespace(tokenizer=tok)
    ids = tok.encode(prompt)
    assert sp_chat._prompt_opens_thinking_tokens(rg, args, mx.array([ids]))

    split = _APP._split_thinking_text
    assert split(f"why{end}Hi", start, end) == ("why", "Hi")

    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    st = rs.ThinkingStreamState(True, start, end)
    d1, d2 = st.feed("why"), st.feed(f"{end}Hi", last=True)
    assert (d1.reasoning, d2.content) == ("why", "Hi")

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        args.thinking_budget = 3
        crit = cls._make_thinking_budget_criteria(rg, args, mx.array([ids]))
    finally:
        cls._make_thinking_budget_criteria = original
    out = _atem_serve_run(crit, "weighing it all up", "Hi", tok)
    assert out.split(end)[1] == "Hi"
    for other in k2.PAIRS.values():
        if other[1] != end:
            assert other[1] not in out


def test_k2_configured_markers_are_left_alone():
    import k2_think_tokens as k2

    proc = types.SimpleNamespace(chat_template=k2.TEMPLATE,
                                 tokenizer=k2.K2Tokenizer())
    args, _ = _k2_request_args(
        "medium", proc=proc, render_out=k2.generation_prompt("medium"),
        thinking_start_token="<t>", thinking_end_token="</t>")
    assert (args.thinking_start_token, args.thinking_end_token) == ("<t>", "</t>")


def test_single_pair_template_markers_are_left_alone():
    proc = types.SimpleNamespace(chat_template="{{ '<think>' }}</think>")
    args, _ = _k2_request_args(
        None, proc=proc, render_out="<|im_start|>assistant\n<think>\n")
    assert args.thinking_start_token is None
    assert args.thinking_end_token is None


# The 7B closes medium and low blocks with </ifm|think>, not the pair's own
# close tag.
@pytest.mark.parametrize("effort", ["medium", "low"])
def test_k2_alias_close_splits_on_the_server(effort):
    import k2_think_tokens as k2

    tok = k2.K2Tokenizer()
    proc = types.SimpleNamespace(chat_template=k2.TEMPLATE, tokenizer=tok)
    prompt = k2.generation_prompt(effort)
    args, _ = _k2_request_args(effort, proc=proc, render_out=prompt)
    start, end = k2.PAIRS[effort]
    alias = "</ifm|think>"

    assert _APP._split_thinking_text(f"why{alias}Hi", start, end) == ("why", "Hi")
    rs = importlib.import_module("gmlx._vendor.mlx_vlm.server.responses_state")
    assert rs._split_thinking(f"why{alias}Hi", start, end) == ("why", "Hi")
    st = rs.ThinkingStreamState(True, start, end)
    d1, d2 = st.feed("why</ifm|"), st.feed("think>Hi", last=True)
    assert (d1.reasoning, d2.reasoning, d2.content) == ("why", None, "Hi")

    rg = types.SimpleNamespace(tokenizer=tok)
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    cls = gen.ResponseGenerator
    original = cls._make_thinking_budget_criteria
    try:
        sp.install_thinking_budget_fix()
        args.thinking_budget = 6
        crit = cls._make_thinking_budget_criteria(
            rg, args, mx.array([tok.encode(prompt)]))
    finally:
        cls._make_thinking_budget_criteria = original
    script = f"ok{alias}" + "the answer is long " * 4
    assert _atem_serve_run(crit, script, "", tok) == script
