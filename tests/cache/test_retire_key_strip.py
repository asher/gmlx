"""next_turn_lcp under strip-mode templates (qwen3.5-class).

The 122B edge cert failed on pool churn: retirement stored full-depth
chains because the no-trailing-message render keeps the thinking block
(strip only fires once a later user query arrives), so every chat next
turn diverged at the strip point and the stored suffix was dead weight.
Without tools the prediction must append a dummy user probe so the
template strips and the LCP lands at the replay boundary.
"""

from types import SimpleNamespace

import gmlx.cache.retire_key as retire_key


def _ords(s):
    return [ord(c) for c in s]


def _strip_render(processor, config, msgs, **kw):
    """Qwen-shaped toy template: assistant thinking survives only when
    no later user message follows."""
    out = []
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role == "user":
            out.append(f"U:{m['content']};")
        elif role == "assistant":
            later_user = any(
                x.get("role") == "user" for x in msgs[i + 1:])
            think = ""
            if not later_user and m.get("reasoning_content"):
                think = f"<think>{m['reasoning_content']}</think>"
            out.append(f"A:{think}{m.get('content') or ''};")
    if kw.get("add_generation_prompt"):
        out.append("A:")
    return "".join(out)


def _ctx(**kw_extra):
    gen_text = "<think>xy</think>ok"
    tok = SimpleNamespace(
        decode=lambda t, **k: gen_text, eos_token=None)
    return {
        "render": _strip_render,
        "preprocess": _ords,
        "processor": SimpleNamespace(tokenizer=tok),
        "config": None,
        "messages": [{"role": "user", "content": "hi"}],
        "kw": dict(kw_extra),
    }


def _seq_and_gen():
    prompt = "U:hi;A:"
    gen_text = "<think>xy</think>ok"
    return _ords(prompt) + _ords(gen_text), _ords(gen_text)


def test_no_tools_caps_at_strip_point():
    seq, gen = _seq_and_gen()
    lcp = retire_key.next_turn_lcp(_ctx(), seq, gen)
    # Next-turn render "U:hi;A:ok;U:0;" diverges from the stored
    # think-bearing chain right after the assistant header.
    assert lcp == len("U:hi;A:")


def test_tools_present_keeps_tool_continuation_render():
    seq, gen = _seq_and_gen()
    lcp = retire_key.next_turn_lcp(
        _ctx(tools=[{"type": "function"}]), seq, gen)
    # No trailing message: the toy template keeps the think block, so
    # the chain matches through the whole generation.
    assert lcp == len(seq)


def test_prompt_stable_demotes_last_assistant():
    # Boundary placement must see the future demotion: with a prior
    # assistant carrying reasoning in the messages, p_stable ends
    # before its think block, not at the prompt tail.
    ctx = _ctx()
    ctx["messages"] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok", "reasoning_content": "xy"},
        {"role": "user", "content": "more"},
    ]
    # Live prompt render: assistant is not last -> think stripped by
    # _strip_render, but simulate the normalizer keeping it for the
    # last assistant by rendering the prompt with think present.
    prompt = "U:hi;A:<think>xy</think>ok;U:more;A:"
    prompt_ids = _ords(prompt)
    lcp = retire_key.prompt_stable_lcp(ctx, prompt_ids)
    # Demoted render "U:hi;A:ok;U:more;U:0;" diverges at the think.
    assert lcp == len("U:hi;A:")


def test_keep_template_caps_at_think_via_client_echo():
    # Keep-mode template (dwarfstar deepseek4 chat-v2 class): renders
    # attached reasoning verbatim wherever it appears. Standard clients
    # never resend reasoning_content (the DeepSeek API contract), so the
    # probe echoes content only and the next turn diverges at the think
    # block, not at the user header. Predicting len(seq) here stored a
    # dead full-depth chain every turn on the live DSv4-Flash serve.
    def keep_render(processor, config, msgs, **kw):
        out = []
        for m in msgs:
            if m.get("role") == "user":
                out.append(f"U:{m['content']};")
            elif m.get("role") == "assistant":
                think = (f"<think>{m['reasoning_content']}</think>"
                         if m.get("reasoning_content") else "")
                out.append(f"A:{think}{m.get('content') or ''};")
        if kw.get("add_generation_prompt"):
            out.append("A:")
        return "".join(out)

    ctx = _ctx()
    ctx["render"] = keep_render
    seq, gen = _seq_and_gen()
    lcp = retire_key.next_turn_lcp(ctx, seq, gen)
    assert lcp == len("U:hi;A:")


def test_preserve_thinking_kwarg_keeps_reasoning_in_echo():
    # A truthy preserve_thinking template kwarg declares the
    # keep-reasoning protocol: the client resends reasoning_content and
    # the template renders it, so the probe echoes the fields and the
    # full generation replays.
    def keep_render(processor, config, msgs, **kw):
        out = []
        for m in msgs:
            if m.get("role") == "user":
                out.append(f"U:{m['content']};")
            elif m.get("role") == "assistant":
                think = (f"<think>{m['reasoning_content']}</think>"
                         if kw.get("preserve_thinking")
                         and m.get("reasoning_content") else "")
                out.append(f"A:{think}{m.get('content') or ''};")
        if kw.get("add_generation_prompt"):
            out.append("A:")
        return "".join(out)

    ctx = _ctx(preserve_thinking=True)
    ctx["render"] = keep_render
    seq, gen = _seq_and_gen()
    lcp = retire_key.next_turn_lcp(ctx, seq, gen)
    assert lcp == len(seq)

    # Flag present but false: standard echo, strip prediction holds.
    ctx = _ctx(preserve_thinking=False)
    ctx["render"] = keep_render
    lcp = retire_key.next_turn_lcp(ctx, seq, gen)
    assert lcp == len("U:hi;A:")


# -- reply_stable_lcp on the real templates --

def _fixture_ctx(name, msgs, **kw):
    """A render ctx over a real chat template and a stand-in tokenizer
    that keeps the template's markers whole."""
    import json
    import pathlib
    import re

    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(m):
        raise jinja2.TemplateError(m)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    path = pathlib.Path(__file__).parent.parent / "fixtures" / name
    tpl = env.from_string(path.read_text())
    voc = {}

    def tok(text):
        parts = re.findall(
            r"<\|[^>]+\|>|</?think>|\n+|[A-Za-z0-9]+|[^\sA-Za-z0-9]| +", text)
        return [voc.setdefault(p, len(voc)) for p in parts]

    def render(processor, config, m, **k):
        return tpl.render(messages=m, **k)

    ids = tok(render(None, None, msgs, add_generation_prompt=True, **kw))
    return {"render": render, "preprocess": tok, "processor": None,
            "config": None, "messages": msgs, "kw": dict(kw)}, ids


_USER = [{"role": "user", "content": "What is the capital of France?"}]


def _real_next_turn(ctx, ids):
    nxt = ctx["preprocess"](ctx["render"](
        None, None, ctx["messages"] + [
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And Spain?"}],
        add_generation_prompt=True, **ctx["kw"]))
    return retire_key._lcp_len(ids, nxt)


import pytest  # noqa: E402


@pytest.mark.parametrize("name,kw,short", [
    # Qwen3.5 and Qwen3.6 render a past reply without the think block the
    # generation prompt opened, so the next turn keeps less than N - 1.
    ("qwen35_template.jinja", {"enable_thinking": False}, 4),
    ("qwen35_template.jinja", {"enable_thinking": True}, 2),
    ("qwen36_template.jinja", {"enable_thinking": False}, 4),
    ("qwen36_template.jinja", {"enable_thinking": True}, 2),
    # Qwen3.8 keeps the whole prompt with thinking off.
    ("qwen38_template.jinja", {"enable_thinking": False}, 0),
    ("qwen38_template.jinja", {"enable_thinking": True}, 1),
])
def test_reply_stable_lcp_is_what_a_real_next_turn_keeps(name, kw, short):
    ctx, ids = _fixture_ctx(name, _USER, **kw)
    kept = retire_key.reply_stable_lcp(ctx, ids)
    assert kept == len(ids) - short
    assert kept == _real_next_turn(ctx, ids)
    assert ctx["_reply_stable"] == kept
    ctx["render"] = None   # the second call reads the memo
    assert retire_key.reply_stable_lcp(ctx, ids) == kept


def test_reply_stable_lcp_declines_tools_media_and_prefill_renders():
    ctx, ids = _fixture_ctx("qwen35_template.jinja", _USER)
    for extra in ({"media": True}, {"prefill": True}):
        assert retire_key.reply_stable_lcp({**ctx, **extra}, ids) is None
    tools = {**ctx, "kw": {"tools": [{"type": "function", "function": {
        "name": "f", "parameters": {}}}]}}
    assert retire_key.reply_stable_lcp(tools, ids) is None
    assert retire_key.reply_stable_lcp(None, ids) is None
