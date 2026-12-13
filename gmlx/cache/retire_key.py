"""Next-turn retirement keys: predict what the client will replay.

A finished request's APC entry is only useful if the next turn's rendered
prompt starts with the stored key. Chat templates do not replay generated
text verbatim: thinking blocks are stripped or re-emitted with normalized
whitespace, and tool calls are re-serialized from the structured
``tool_calls`` field. A key built as ``full_ids + generated`` therefore
diverges from the replayed prefix at or before the first tool call, and
the entry can never match.

The fix is provenance, not guessing: the server-side capture (installed by
``server_patches.apc.install_retire_render_capture``) records each chat
request's processed messages and template kwargs keyed by the exact token
ids the request forwarded. At retirement, ``next_turn_lcp`` re-renders the
hypothetical next turn (messages plus this completion, parsed into the
same assistant-message shape the API response carries) through the same
template and tokenizer, and returns the longest common prefix with the
sequence we actually forwarded. When the request declares tools the
render appends no trailing message (a tool result may come next, and
strip-mode templates keep the chain's thinking for tool continuations);
without tools the next client message can only be a user turn, so the
render appends a dummy user probe and strip-mode templates apply their
strip, landing the LCP at the true replay boundary. Non-strip templates
diverge at the user header either way, so the probe changes nothing for
them.

Prediction errors are safe by construction: lookup still requires an exact
token-prefix match, so a wrong LCP costs reuse, never correctness.
"""

from __future__ import annotations

import collections
import json
import logging
import re
import threading
from typing import Any
import weakref

_log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_TEXT_MEMO: collections.OrderedDict = collections.OrderedDict()
_IDS_MEMO: collections.OrderedDict = collections.OrderedDict()
# Sized for the soak/prod ceiling: 8 sessions + 4 spike + cancels can
# hold >16 requests between submit and retire; an evicted ctx silently
# degrades retirement to a full-depth store.
_TEXT_MEMO_CAP = 64
_IDS_MEMO_CAP = 64
# System-prefix probe heads, by what shapes the probe renders.
_SYS_MEMO: collections.OrderedDict = collections.OrderedDict()
_SYS_MEMO_CAP = 16

# Mirrors the endpoint's control-token scrub of post-tool-call text.
_CONTROL_TOKEN_RE = re.compile(r"<\|[^>]+\|>|<[^>]+>")


def register_render(text: str, ctx: dict) -> None:
    """Record a rendered chat prompt's context, keyed by the prompt text."""
    with _LOCK:
        _TEXT_MEMO[text] = ctx
        while len(_TEXT_MEMO) > _TEXT_MEMO_CAP:
            _TEXT_MEMO.popitem(last=False)


def register_ids(prompt_text: str, ids, preprocess) -> None:
    """Re-key a rendered prompt's context by its forwarded token ids.

    Called from the submit hop, where the prompt text and its tokenization
    coexist. ``preprocess`` is the generator's own text-to-ids callable so
    the retirement render tokenizes through the identical path (special
    tokens, model-type gates) as the live request did.
    """
    with _LOCK:
        ctx = _TEXT_MEMO.get(prompt_text)
        if ctx is None:
            return
        ids_tuple = tuple(int(t) for t in ids)
        ctx = dict(ctx)
        ctx["preprocess"] = preprocess
        ctx["prompt_text"] = prompt_text
        ctx["prompt_ids"] = ids_tuple
        _IDS_MEMO[ids_tuple] = ctx
        while len(_IDS_MEMO) > _IDS_MEMO_CAP:
            _IDS_MEMO.popitem(last=False)


def lookup_render_ctx(full_ids) -> dict | None:
    """Fetch (without consuming) the render context for a request's ids."""
    with _LOCK:
        return _IDS_MEMO.get(tuple(int(t) for t in full_ids))


def _decode_generated(ctx: dict, generated: list[int]) -> str:
    processor = ctx["processor"]
    tokenizer = getattr(processor, "tokenizer", processor)
    text = tokenizer.decode(list(generated), skip_special_tokens=False)
    eos = getattr(tokenizer, "eos_token", None)
    stop = ctx.get("stop_token_text") or eos
    for tok in {stop, eos} - {None}:
        if tok and text.endswith(tok):
            text = text[: -len(tok)]
    return text


def _split_pair(ctx: dict):
    """The (start, end) markers the reply split took: the request's, else
    the pair the render resolved (the render capture keeps it)."""
    kw = ctx.get("kw") or {}
    ts, te = kw.get("thinking_start_token"), kw.get("thinking_end_token")
    if not (ts or te) and ctx.get("think"):
        ts, te = ctx["think"]
    return ts, te


def _thinking_markers(ctx: dict):
    """The same (open, close) marker pairs the response splitter tries,
    including its built-in defaults -- the request kwargs rarely carry
    explicit thinking tokens."""
    from gmlx._vendor.mlx_vlm.server.responses_state import ThinkingStreamState
    return ThinkingStreamState._build_open_close_markers(*_split_pair(ctx))


def _gen_prompt_text(ctx: dict) -> str:
    """The request's generation-prompt render (memoized on the ctx):
    qwen-style templates open the thinking block inside the prompt, so
    the generated text alone never shows the start marker."""
    text = ctx.get("_gen_prompt")
    if text is None:
        text = ""
        try:
            render = ctx.get("render")
            if render is not None:
                kw = dict(ctx.get("kw") or {})
                kw["add_generation_prompt"] = True
                out = render(ctx["processor"], ctx["config"],
                             list(ctx["messages"]), **kw)
                if isinstance(out, str):
                    text = out
        except Exception:
            text = ""
        ctx["_gen_prompt"] = text
    return text


def _virtually_finish(ctx: dict, text: str) -> str:
    """Close an open thinking block in a mid-decode partial.

    A partial prediction asks what the next turn would replay if the
    reply finished here. With no end marker in the text the splitter
    reads the whole partial as content, so every mid-thinking render
    diverged at the (empty) think block and the snapshot ring froze on
    its first tick -- the virtual closer restores the honest question.
    """
    try:
        markers = _thinking_markers(ctx)
    except Exception:
        return text
    for sm, em in markers:
        if em in text:
            return text
        if sm in text:
            return text + em
    prompt = _gen_prompt_text(ctx)
    for sm, em in markers:
        if prompt.rfind(sm) > prompt.rfind(em):
            return text + em
    return text


def truncated_thinking(text, pairs, prompt) -> bool:
    """Whether ``text`` is reasoning cut off inside a prompt-opened think
    block: no marker from any pair appears in the text, and ``prompt``
    ends inside an open block. Shared rule for the server's non-stream
    splitter and the retirement mirror -- each supplies the prompt from
    its own source (request contextvar vs. generation-prompt memo)."""
    if not text or not isinstance(prompt, str) or not prompt:
        return False
    for sm, em in pairs:
        if sm in text or em in text:
            return False
    return any(prompt.rfind(sm) > prompt.rfind(em) for sm, em in pairs)


def header_split(text, prompt):
    """``(reasoning, content)`` of a harmony (gpt-oss), ATEM (Muse) or
    Inkling reply, else None. The stock splitter knows none of these
    markers and returns the raw markup as content, which the model's own
    chat template rejects once a client sends the reply back as history. ATEM writes no channel
    marker: a ``prompt`` that ends mid-header and a header close in the
    reply mark it. Shared rule for the server's splitter and the retirement
    mirror, as in :func:`truncated_thinking`."""
    in_header = isinstance(prompt, str) and prompt.rstrip().endswith(
        "<|start|>assistant")
    if not text or not ("<|channel|>" in text or "<|message_model|>" in text
                        or (in_header and "<|message|>" in text)):
        return None
    # Gemma's lopsided "<|channel>thought" lacks the closing pipe, so this
    # cannot misfire on it.
    from gmlx.tui.reasoning import split_harmony_reply

    return split_harmony_reply(text, start_in_header=in_header)


_CHANNEL_HINTS = ("<|channel|>", "<|channel>", "<|start|>assistant")


def _channel_split(full_text: str):
    """Segment channel-marker reasoning (harmony analysis channels,
    gemma-style thought channels) that the tag-pair splitter cannot see.
    Harmony templates refuse messages whose content carries raw
    ``<|channel|>`` tags, so an unsplit echo makes every next-turn
    render prediction fail and retirement stores full-depth unmatchable
    keys. Returns (reasoning, content), or (None, None) when no channel
    marker is present or nothing classified as reasoning."""
    if not any(m in full_text for m in _CHANNEL_HINTS):
        return None, None
    from gmlx.tui.reasoning import ReasoningFilter

    f = ReasoningFilter()
    spans = f.feed(full_text) + f.flush()
    reasoning = "".join(t for t, m in spans if m == "reason").strip()
    content = "".join(t for t, m in spans if m == "answer").strip()
    if not reasoning:
        return None, None
    return reasoning, content


def build_assistant_message(ctx: dict, full_text: str) -> dict:
    """Parse a completion into the assistant message a client echoes back.

    Mirrors the server's response construction: thinking split via the
    request's thinking tokens, tool calls parsed by the request's tool
    module (its ``tool_parser`` override, else the one inferred from the
    template) when the request declares tools, with arguments normalized
    to dicts (the endpoint json-decodes them before templating), and
    post-tool text scrubbed of control tokens.
    """
    from gmlx._vendor.mlx_vlm.server import openai as srv

    kw = ctx.get("kw") or {}
    ts, te = _split_pair(ctx)
    split = header_split(full_text, _gen_prompt_text(ctx))
    reasoning, content = split or srv._split_thinking(full_text, ts, te)
    if reasoning is None:
        ch_reasoning, ch_content = _channel_split(full_text)
        if ch_reasoning is not None:
            reasoning, content = ch_reasoning, ch_content
    if reasoning is None and content and truncated_thinking(
            full_text, _thinking_markers(ctx), _gen_prompt_text(ctx)):
        reasoning, content = content, ""

    tool_calls = None
    tools = kw.get("tools")
    tool_module = None
    if tools:
        # The handlers parse tool calls only for a request that declares
        # tools; without them tool markup stays in the content.
        parser = srv._infer_tool_parser_from_processor(
            ctx["processor"], override=ctx.get("tool_parser"))
        tool_module = srv.load_tool_module(parser) if parser else None
    if tool_module is not None:
        tc = srv.process_tool_calls(
            model_output=full_text, tool_module=tool_module, tools=tools)
        if tc.calls:
            tool_calls = []
            for call in tc.calls:
                call = dict(call) if isinstance(call, dict) else call
                if isinstance(call, dict) and "function" in call:
                    fn = dict(call["function"])
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args)
                        except (json.JSONDecodeError, TypeError):
                            fn["arguments"] = {}
                    call["function"] = fn
                tool_calls.append(call)
            _, content = srv._split_thinking(tc.remaining_text or "", ts, te)
            if content:
                content = _CONTROL_TOKEN_RE.sub("", content).strip()
            content = content or None

    msg: dict = {"role": "assistant", "content": content or ""}
    if reasoning:
        msg["reasoning_content"] = reasoning
        msg["reasoning"] = reasoning
        # Harmony templates read analysis text from this field and raise
        # on raw channel tags in content; think-tag templates ignore it.
        msg["thinking"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _render_ids(ctx: dict, msgs: list) -> list[int] | None:
    """Render ``msgs`` through the request's own template and tokenizer
    (no generation prompt) and return the token ids. The single render
    path behind every prefix prediction; a second renderer diverging
    silently is how the turn-boundary bug stayed invisible."""
    render = ctx.get("render")
    preprocess = ctx.get("preprocess")
    if render is None or preprocess is None:
        return None
    kw = dict(ctx.get("kw") or {})
    kw["add_generation_prompt"] = False
    text = render(ctx["processor"], ctx["config"], msgs, **kw)
    if not isinstance(text, str):
        return None
    raw = preprocess(text)
    ids = raw["input_ids"] if isinstance(raw, dict) else raw
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def predict_next_ids(ctx: dict, assistant_msg: dict | None) -> list[int] | None:
    """Render and tokenize the hypothetical next-turn prefix.

    ``assistant_msg=None`` renders the request's own messages with no
    reply appended -- the render-stable core a next turn extends. None
    for a prefill render: its next request extends the prefill, not a new
    turn."""
    if ctx.get("prefill"):
        return None
    msgs = list(ctx["messages"])
    if assistant_msg is not None:
        msgs.append(assistant_msg)
    return _render_ids(ctx, msgs)


def _lcp_len(seq, nxt) -> int:
    n = min(len(seq), len(nxt))
    lcp = 0
    while lcp < n and int(seq[lcp]) == int(nxt[lcp]):
        lcp += 1
    return lcp


def _str_lcp(a: str, b: str) -> int:
    """Character-level longest common prefix length via C string slice eq."""
    hi = min(len(a), len(b))
    if hi == 0:
        return 0
    if a[:hi] == b[:hi]:
        return hi
    # Most probe renders diverge near the end of the prompt.
    if hi > 256 and a[: hi - 256] == b[: hi - 256]:
        lo = hi - 256
    else:
        lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _as_int_list(raw: Any) -> list[int] | None:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(item)
    return out


def _fast_render_lcp(ctx: dict, text: str, seq) -> int | None:
    """Compute exact token LCP against ``seq`` by re-tokenizing only a
    verified suffix window when ``text`` shares a deep prefix with the
    original rendered prompt. Returns None on any mismatch so callers fall
    back to full ``preprocess(text)`` tokenization."""
    try:
        prompt_text = ctx.get("prompt_text")
        prompt_ids = ctx.get("prompt_ids")
        if not isinstance(prompt_text, str) or not prompt_ids:
            return None
        base_n = len(prompt_ids)
        if base_n < 128 or len(prompt_text) < 1024 or len(seq) < base_n:
            return None
        processor = ctx.get("processor")
        tokenizer = getattr(processor, "tokenizer", processor)
        encode: Any = getattr(tokenizer, "encode", None)
        decode: Any = getattr(tokenizer, "decode", None)
        if not callable(encode) or not callable(decode):
            return None
        base_list = ctx.get("_prompt_ids_list")
        if base_list is None:
            base_list = list(prompt_ids)
            try:
                ctx["_prompt_ids_list"] = base_list
            except TypeError:
                pass
        if isinstance(seq, list):
            if seq[:base_n] != base_list:
                return None
        elif tuple(int(t) for t in seq[:base_n]) != prompt_ids:
            return None
        if text == prompt_text:
            return base_n
        clcp = _str_lcp(prompt_text, text)
        tail_diff = len(prompt_text) - clcp
        if tail_diff > 16384 or clcp < 256:
            return None
        max_w = min(base_n - 1, 4096)
        window = max(64, (tail_diff // 2) + 64)
        for _ in range(4):
            w = min(window, max_w)
            k = base_n - w
            if k < 1:
                return None
            tail_str = decode(base_list[k:base_n], skip_special_tokens=False)
            if not isinstance(tail_str, str) or not tail_str:
                return None
            if not prompt_text.endswith(tail_str):
                return None
            cut = len(prompt_text) - len(tail_str)
            if cut <= 0:
                return None
            if clcp - cut < 64:
                if w >= max_w:
                    return None
                window *= 2
                continue
            re_base = _as_int_list(encode(tail_str, add_special_tokens=False))
            if re_base is None:
                return None
            if len(re_base) != base_n - k:
                if w >= max_w:
                    return None
                window *= 2
                continue
            anchor = min(16, (base_n - k) // 4)
            if anchor < 4 or (base_n - k) <= anchor + 4:
                return None
            if re_base[anchor:] != base_list[k + anchor : base_n]:
                return None
            re_nxt = _as_int_list(encode(text[cut:], add_special_tokens=False))
            if re_nxt is None:
                return None
            if (
                len(re_nxt) < anchor + 4
                or re_nxt[: anchor + 4] != re_base[: anchor + 4]
            ):
                if w >= max_w:
                    return None
                window *= 2
                continue
            return k + anchor + _lcp_len(seq[k + anchor :], re_nxt[anchor:])
        return None
    except Exception:
        return None


def _render_lcp(ctx: dict, msgs: list, seq) -> int | None:
    """Render ``msgs`` and return the token LCP with ``seq``, using the
    verified suffix-window fast path when the rendered string shares a deep
    prefix with the original prompt."""
    render = ctx.get("render")
    preprocess = ctx.get("preprocess")
    if render is None or preprocess is None:
        return None
    kw = dict(ctx.get("kw") or {})
    kw["add_generation_prompt"] = False
    text = render(ctx["processor"], ctx["config"], msgs, **kw)
    if not isinstance(text, str):
        return None
    fast = _fast_render_lcp(ctx, text, seq)
    if fast is not None:
        return fast
    raw = preprocess(text)
    ids = raw["input_ids"] if isinstance(raw, dict) else raw
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    nxt = [int(t) for t in ids]
    if not nxt:
        return None
    return _lcp_len(seq, nxt)


def _system_probe_key(ctx: dict, lead: list):
    """What shapes the probe renders: the template (render, processor,
    config), the leading system messages and the template kwargs. None
    where one of them cannot be keyed."""
    render, processor = ctx.get("render"), ctx.get("processor")
    try:
        refs = (weakref.ref(render), weakref.ref(processor))
        text = json.dumps([lead, ctx.get("kw") or {}], sort_keys=True,
                          default=repr)
    except TypeError:
        return None
    return (id(render), id(processor), id(ctx.get("config")), text), refs


def _system_probe_head(ctx: dict, lead: list) -> list[int] | None:
    """The ids the two probe renders share (see ``system_prefix_lcp``).
    The requests of a session send one system prompt and one tool list,
    so the last few heads are kept across requests and a repeat renders
    and tokenizes nothing."""
    keyed = _system_probe_key(ctx, lead)
    if keyed is not None:
        with _LOCK:
            hit = _SYS_MEMO.get(keyed[0])
            if hit is not None and hit[0]() is ctx.get("render") \
                    and hit[1]() is ctx.get("processor"):
                _SYS_MEMO.move_to_end(keyed[0])
                return hit[2]
    p1 = _render_ids(ctx, lead + [{"role": "user", "content": "0"}])
    p2 = _render_ids(ctx, lead + [{"role": "user", "content": "1"}])
    if not (p1 and p2):
        return None
    head = p1[:_lcp_len(p1, p2)]
    if keyed is not None:
        with _LOCK:
            _SYS_MEMO[keyed[0]] = (*keyed[1], head)
            while len(_SYS_MEMO) > _SYS_MEMO_CAP:
                _SYS_MEMO.popitem(last=False)
    return head


def system_prefix_lcp(ctx: dict, prompt_ids) -> int | None:
    """Token length of the prefix every sibling request shares: the LCP
    of two probe renders that differ only in a dummy first user turn.

    Sibling fan-out requests share the system prompt and tool schemas
    but diverge at the first user message; this is the deepest position
    one checkpoint can serve all of them. A system-only render cannot
    measure it on every template (gemma folds the system prompt into
    the first user turn and renders a lone system message to almost
    nothing), so the offset comes from a divergence probe instead:
    render leading-system + user "0" and leading-system + user "1"
    through the same template, kwargs (tools included), and tokenizer
    as the live request, and take where they split. A folding template
    folds both probes identically, so the split lands exactly where
    real siblings diverge. Clamped by the LCP with the live
    prompt in case a template leaks user content into the header.
    Memoized on the ctx; media prompts return None (expanded media ids
    cannot be re-encoded from text)."""
    if not ctx or ctx.get("media"):
        return None
    memo = ctx.get("_p_system")
    if memo is not None:
        return memo if memo >= 0 else None
    lcp = None
    try:
        msgs = list(ctx.get("messages") or ())
        lead = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "system":
                lead.append(m)
            else:
                break
        # No leading system block, or nothing after it (a system-only
        # prompt is covered by the terminal checkpoint already).
        if lead and len(lead) < len(msgs):
            head = _system_probe_head(ctx, lead)
            if head is not None:
                lcp = _lcp_len(head, prompt_ids)
    except Exception:
        _log.debug("system-prefix prediction failed", exc_info=True)
        lcp = None
    ctx["_p_system"] = -1 if lcp is None else lcp
    return lcp


# Model types whose prompt-stable prediction already failed once: the
# first failure warns with the traceback, repeats log at debug -- one
# broken template must not stack a warning onto every request. Keyed by
# model_type, not object identity: a recycled id would inherit
# "already warned" across a model swap.
_P_STABLE_WARNED: set[str] = set()


def prompt_stable_lcp(ctx: dict, prompt_ids) -> int | None:
    """Longest prefix of the live prompt render that survives a next-turn
    re-render.

    The same messages rendered without the generation prompt: positions
    past the LCP (the gen-prompt tail and any template-opened thinking
    block) are replaced when the client echoes the conversation back, so
    a checkpoint above it can never be adopted by turn 2. Memoized on the
    ctx; returns None when the context is missing, carries media, comes
    from a prefill render, or prediction fails.
    """
    if not ctx or ctx.get("media") or ctx.get("prefill"):
        return None
    memo = ctx.get("_p_stable")
    if memo is not None:
        return memo if memo >= 0 else None
    lcp = None
    try:
        if (ctx.get("kw") or {}).get("tools"):
            msgs = list(ctx["messages"])
        else:
            # Same demotion probe as next_turn_lcp: a toolless next
            # turn appends a user message, demoting the prompt's last
            # assistant so the template strips its think block. Without
            # it p_stable lands past think tokens the next render drops
            # (the 9B probe: every record diverged at the prior
            # assistant's think-open, position 358).
            msgs = list(ctx["messages"]) + [{"role": "user", "content": "0"}]
        lcp = _render_lcp(ctx, msgs, prompt_ids)
    except Exception:
        cfg = ctx.get("config")
        key = str(getattr(cfg, "model_type", None)
                  or (cfg.get("model_type") if isinstance(cfg, dict) else None)
                  or type(cfg).__name__)
        if key in _P_STABLE_WARNED:
            _log.debug("prompt-stable prediction failed", exc_info=True)
        else:
            _P_STABLE_WARNED.add(key)
            _log.warning(
                "prompt-stable prediction failed; turn-boundary reuse is "
                "off for this model (repeats log at debug)", exc_info=True)
        lcp = None
    ctx["_p_stable"] = -1 if lcp is None else lcp
    return lcp


def reply_stable_lcp(ctx: dict | None, prompt_ids) -> int | None:
    """Longest prefix of the live prompt render that a next turn keeps
    once a reply follows it: the same messages, a stand-in reply and a
    new user message. It reaches the end of the prompt where the
    template renders a past reply as it opened this one, and stops short
    where it drops part of the generation prompt from history (an empty
    think block). Memoized on the ctx. None when the context is missing,
    carries media or tools, comes from a prefill render, or the render
    fails."""
    if not ctx or ctx.get("media") or ctx.get("prefill"):
        return None
    memo = ctx.get("_reply_stable")
    if memo is not None:
        return memo if memo >= 0 else None
    lcp = None
    try:
        if not (ctx.get("kw") or {}).get("tools"):
            lcp = _render_lcp(
                ctx,
                list(ctx["messages"])
                + [{"role": "assistant", "content": "0"},
                   {"role": "user", "content": "0"}],
                prompt_ids,
            )
    except Exception:
        _log.debug("reply-stable prediction failed", exc_info=True)
    try:
        ctx["_reply_stable"] = -1 if lcp is None else lcp
    except TypeError:
        pass
    return lcp


def next_turn_lcp(ctx: dict | None, seq: list[int], generated: list[int],
                  *, partial: bool = False) -> int | None:
    """Longest common prefix of ``seq`` with the predicted next-turn render.

    ``partial=True`` marks a mid-decode call (the decode-time snapshot
    tick): an open thinking block is virtually closed before the split,
    since the finished reply this predicts for would close it. At
    retirement the text is what the client will actually echo, so no
    closer is applied. Returns None (caller keeps today's behavior)
    when the context is missing, carries media (re-encoding text cannot
    reproduce expanded media token ids), comes from a prefill render (the
    next request extends the prefill), or any step of the prediction
    fails.
    """
    if not ctx or ctx.get("media") or ctx.get("prefill"):
        return None
    try:
        full_text = _decode_generated(ctx, generated)
        if partial:
            full_text = _virtually_finish(ctx, full_text)
        msg = build_assistant_message(ctx, full_text)
        if (ctx.get("kw") or {}).get("tools"):
            msgs = list(ctx["messages"]) + [msg]
        else:
            # No tools declared: the next message can only be a user
            # turn, and standard clients never resend reasoning fields
            # (the DeepSeek API contract; OpenAI-style clients echo
            # content only), so the probe echoes the message without
            # them. Strip-mode templates strip demoted think either
            # way; keep-mode templates (deepseek4 chat) render attached
            # reasoning verbatim, which would predict a full replay no
            # client performs. The dummy user probe still makes
            # strip-mode templates apply their strip, so the LCP lands
            # where the replay actually diverges.
            # Exception: a truthy preserve_thinking template kwarg is
            # the client declaring the keep-reasoning protocol (agent
            # profiles resend reasoning_content and the template
            # renders it; the faithful-history server patch exists for
            # exactly this), so the echo keeps the fields and the
            # prediction follows the request's own render kwargs.
            if (ctx.get("kw") or {}).get("preserve_thinking"):
                echo = dict(msg)
            else:
                echo = {k: v for k, v in msg.items()
                        if k not in ("reasoning_content", "reasoning",
                                     "thinking")}
            msgs = list(ctx["messages"]) + [
                echo, {"role": "user", "content": "0"}]
        return _render_lcp(ctx, msgs, seq)
    except Exception:
        _log.warning("retire-key prediction failed; storing under the "
                     "forwarded key", exc_info=True)
        return None


def _reset_for_tests() -> None:
    with _LOCK:
        _TEXT_MEMO.clear()
        _IDS_MEMO.clear()
        _SYS_MEMO.clear()
