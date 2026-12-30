"""Streaming reasoning/thinking segmentation + display for the chat REPL.

Reasoning ("thinking") models interleave a private chain-of-thought with their
final answer using model-specific control markers, none of which a user wants
to read raw:

  * think-tag models (Qwen3 / DeepSeek-R1 / GLM): ``<think>`` ... ``</think>``.
    Many open the block *in the chat template's prompt*, so generation streams
    only the closing ``</think>`` - the opener is never emitted. Seed the filter
    with ``start_in_thinking=True`` (see ``thinking_budget.prompt_opens_thinking``)
    so the leading reasoning is still recognised.
  * harmony models (gpt-oss): ``<|channel|>analysis<|message|>`` ... ``<|end|>``
    for reasoning, ``<|start|>assistant<|channel|>final<|message|>`` ... for the
    answer (``commentary`` channels carry tool preludes - treated as reasoning).
  * Onyx ATEM (Muse Glimmer, Muse Spark): the routing is a recipient in the
    message header, ``<|start|>assistant to=self<|message|>`` ... ``<|eom|>``
    for reasoning and ``to=user`` (or a tool name) for everything else. Muse
    Spark's ``to=commentary`` aside also ends at ``<|eom|>`` and is answer
    text, as llama.cpp's muse-spark parser reads it. The prompt ends at
    ``<|start|>assistant``, so the first header arrives without its opener -
    seed with ``start_in_header=True``.
  * Beam: harmony channels, plus tool calls as their own messages,
    ``<|start|>assistant to=NAME<|channel|>analysis <|constrain|>xml<|message|>``
    ... ``<|end|>``. The call is neither reasoning nor answer, so its body is
    dropped. The tool parser reads it from the raw text.
  * Gemma-style ``<|channel>thought`` ... ``<channel|>`` (as detokenized).

``ReasoningFilter`` is a streaming state machine that strips the markers and
tags every span as reasoning vs answer; ``ReasoningPrinter`` renders it three
ways - ``show`` streams the reasoning dimmed inside a gutter-framed block that
closes with a ``thought for Xs * N tok`` payoff, ``hide`` collapses it to a
single live spinner that resolves to the same payoff, and ``raw`` passes
everything through verbatim. A Ctrl-O-style ``set_display`` flips show<->hide
live. Both classes are pure/testable - the filter is text-only, the printer
takes an injectable ``write`` sink and ``clock``.
"""

from __future__ import annotations

import functools
import os
import re
import sys

from .render import _CONTROL_CHARS

# Span/marker actions.
_REASON = "reason"   # enter the chain-of-thought
_ANSWER = "answer"   # enter the final answer
_DROP = "drop"       # strip the marker, keep the current mode

# Control markers across the formats we've observed, with the mode each implies.
# Order is irrelevant (we sort longest-first at construction so the most specific
# marker wins at a shared position); keep it grouped by format for readability.
_MARKERS: tuple[tuple[str, str], ...] = (
    # harmony (gpt-oss): channel headers carry the routing in the marker
    # itself. Name-only forms catch annotated headers too
    # ("<|channel|>commentary to=functions.x <|constrain|>json<|message|>");
    # any "<|channel|>"-prefixed match swallows the rest of the header up to
    # "<|message|>" (see _swallow), and the bare "<|channel|>" catch-all
    # routes unknown channels to reasoning - never to user-visible content.
    ("<|channel|>analysis", _REASON),
    ("<|channel|>commentary", _REASON),
    ("<|channel|>final", _ANSWER),
    ("<|start|>assistant", _DROP),
    ("<|channel|>", _REASON),
    ("<|message|>", _DROP),
    ("<|constrain|>", _DROP),
    ("<|return|>", _DROP),
    ("<|start|>", _DROP),
    ("<|call|>", _DROP),
    ("<|end|>", _DROP),
    # Onyx ATEM (Muse Glimmer, Muse Spark): no channel marker - the
    # recipient lives in the header that "<|start|>assistant" opens and
    # "<|message|>" closes, so the routing is decided in _close_header.
    # "<|eom|>" ends one message of a multi-message turn; the next header
    # re-decides, and until it arrives the safe assumption is answer.
    ("<|eom|>", _ANSWER),
    ("<|eot|>", _DROP),
    # gemma-style channel (as detokenized - note the lopsided pipes).
    ("<|channel>thought", _REASON),
    ("<channel|>", _ANSWER),
    # think-tag family (qwen3 / deepseek-r1 / glm / ...).
    ("<think>", _REASON),
    ("</think>", _ANSWER),
    # Mistral Tekken thinking tags (NemoChonk / Magistral).
    ("[THINK]", _REASON),
    ("[/THINK]", _ANSWER),
    # Hy3: think tags carry the ':opensource' suffix; at reasoning_effort
    # low/high the chat template pre-fills the open tag, so generation streams
    # only the close (seed with start_in_thinking, like <think>).
    ("<think:opensource>", _REASON),
    ("</think:opensource>", _ANSWER),
    # HY4-preview: the same shape under a ':6124c78e' suffix, and its
    # template pre-fills the open tag on every generation prompt.
    ("<think:6124c78e>", _REASON),
    ("</think:6124c78e>", _ANSWER),
    # MiniMax-M3: the model emits the opener itself (legacy '<think>' tokens
    # exist in its vocab but the template only ever uses the mm spelling).
    ("<mm:think>", _REASON),
    ("</mm:think>", _ANSWER),
    # Kimi-K3 XTML sections: the prompt pre-opens the think section (seed with
    # start_in_thinking), generation streams the close, the response section,
    # then the message close + turn terminator. Attribute-carrying openers
    # (e.g. '<|open|>message role=...') only occur in the prompt, never in
    # generation, so literal matching is sufficient here.
    ("<|open|>think<|sep|>", _REASON),
    ("<|close|>think<|sep|>", _ANSWER),
    ("<|open|>response<|sep|>", _ANSWER),
    ("<|close|>response<|sep|>", _DROP),
    ("<|close|>message<|sep|>", _DROP),
    ("<|end_of_msg|>", _DROP),
    # K2 Horizon: one pair per reasoning_effort (high, medium, low). The
    # template pre-opens the chosen one, so generation streams its close.
    ("<ifm|think>", _REASON),
    ("</ifm|think>", _ANSWER),
    ("<ifm|think_fast>", _REASON),
    ("</ifm|think_fast>", _ANSWER),
    ("<ifm|think_faster>", _REASON),
    ("</ifm|think_faster>", _ANSWER),
    # Inkling: each block of a turn is "<|message_model|>", a content
    # marker, the body and "<|end_message|>". A tool call puts the tool name
    # before its content marker, so the header runs up to the content marker.
    # As with "<|eom|>", the mode after a block is answer until the next
    # header decides.
    ("<|message_model|>", _DROP),
    ("<|content_thinking|>", _REASON),
    ("<|content_text|>", _ANSWER),
    ("<|content_invoke_tool_json|>", _DROP),
    ("<|content_invoke_tool_text|>", _DROP),
    ("<|end_message|>", _ANSWER),
    ("<|content_model_end_sampling|>", _DROP),
)

# Markers that open a message header - text from here to the closing
# "<|message|>" is routing metadata, never a display span. Harmony puts the
# channel in the marker itself; ATEM puts the recipient in the header body.
_HEADER_PREFIXES = ("<|channel|>", "<|start|>assistant", "<|message_model|>")

# Inkling content markers. Each ends a "<|message_model|>" header. A tool
# marker opens a call, whose body is dropped.
_BODY_MARKERS = ("<|content_thinking|>", "<|content_text|>")
_TOOL_BODY_MARKERS = ("<|content_invoke_tool_json|>",
                      "<|content_invoke_tool_text|>")

# ATEM's reasoning recipient. "self" is the only recipient that is not
# user-visible; "user", "commentary" and tool namespaces are answer-side.
_SELF_RECIPIENT = "to=self"

# A header with a recipient and this constraint opens a Beam tool call.
_RECIPIENT_RE = re.compile(r"to=([^\s<]+)")
_TOOL_CONSTRAINT = "<|constrain|>xml"
_TOOL_ENDS = ("<|end|>", "<|call|>", "<|return|>", "<|end_message|>")


class ReasoningFilter:
    """Strip reasoning control markers from a token stream and tag the rest.

    Feed it text as it arrives; ``feed`` returns a list of ``(text, mode)``
    spans where ``mode`` is ``"reason"`` or ``"answer"``. A trailing fragment
    that could still be the start of a marker is held back until the next feed,
    so a marker split across chunks still matches; ``flush`` releases whatever
    remains at end-of-stream (a partial marker there is just literal text).
    """

    def __init__(self, *, start_in_thinking: bool = False,
                 start_in_header: bool = False):
        self._markers = sorted(_MARKERS, key=lambda m: len(m[0]), reverse=True)
        self.mode = _REASON if start_in_thinking else _ANSWER
        self.buf = ""
        self._swallow = False  # inside a message header (drop text)
        self._swallow_budget = 0
        self._header = ""
        self._header_at_start = False  # the open header began at "<|start|>"
        self._tool = False  # inside a tool-call body (drop text)
        if start_in_header:
            self._open_header()

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        return self._consume(final=False)

    def flush(self) -> list[tuple[str, str]]:
        return self._consume(final=True)

    # -- internals -----------------------------------------------------------

    def _consume(self, *, final: bool) -> list[tuple[str, str]]:
        spans: list[tuple[str, str]] = []
        while self.buf:
            pos = self._next_marker_pos(final)
            if pos is None:
                self._emit(self.buf, spans)
                self.buf = ""
                break
            if pos > 0:
                self._emit(self.buf[:pos], spans)
                self.buf = self.buf[pos:]
                continue
            # buf now starts at a (possibly partial) marker.
            hit = self._full_marker_at0()
            if hit is None:
                if final:  # an unfinished marker at EOS is just text
                    self._emit(self.buf, spans)
                    self.buf = ""
                break  # otherwise wait for more input
            if not final and self._could_extend():
                break  # a longer marker might still complete - wait
            marker, action = hit
            self.buf = self.buf[len(marker):]
            if action != _DROP:
                self.mode = action
            # Message headers run "<|channel|>NAME [annotations]<|message|>"
            # (harmony) or "<|start|>assistant to=RECIPIENT<|message|>" (ATEM):
            # an opener marker starts the header, "<|message|>" closes it, and
            # the text in between is routing, never a display span.
            if self._tool and (marker in _TOOL_ENDS
                               or marker.startswith(("<|start|>",
                                                     "<|message_model|>"))):
                self._tool = False
            # A channel inside a "<|start|>" header keeps the recipient
            # already read: "<|start|>assistant to=NAME<|channel|>...".
            if marker.startswith("<|channel|>") and self._swallow and self._header_at_start:
                pass
            elif marker.startswith(_HEADER_PREFIXES):
                self._open_header(at_start=marker.startswith("<|start|>"))
            elif marker == "<|message|>":
                self._close_header()
            elif marker in _BODY_MARKERS:
                self._end_header()
            elif marker in _TOOL_BODY_MARKERS:
                self._end_header()
                self._tool = True
            elif marker == "<|constrain|>" and self._swallow:
                self._header += marker
        return [s for s in spans if s[0]]

    def _open_header(self, *, at_start: bool = True) -> None:
        self._swallow = True
        self._swallow_budget = 256
        self._header = ""
        self._header_at_start = at_start

    def _close_header(self) -> None:
        """End the header and apply its routing. Only an explicit ``to=self``
        recipient moves the mode: a harmony header is empty (its channel marker
        already routed), and an ATEM answer/tool header must leave a mode that
        "<|eom|>" or the initial state already set. A recipient with the XML
        constraint opens a tool call, whose body is dropped."""
        self._swallow = False
        header = self._header.strip()
        if header == _SELF_RECIPIENT:
            self.mode = _REASON
        else:
            m = _RECIPIENT_RE.search(header)
            self._tool = (m is not None and m.group(1) != "self"
                          and _TOOL_CONSTRAINT in header)
        self._header = ""
        self._header_at_start = False

    def _end_header(self) -> None:
        """End an Inkling header. Its content marker already set the mode."""
        self._swallow = False
        self._header = ""
        self._header_at_start = False

    def _emit(self, text: str, spans: list[tuple[str, str]]) -> None:
        """Append a display span, unless a message header is being swallowed.
        The budget bounds the swallow: a literal "<|channel|>" in a
        non-harmony reply (no "<|message|>" ever follows) must not eat the
        rest of the message."""
        if self._tool:
            return
        if self._swallow:
            self._swallow_budget -= len(text)
            if self._swallow_budget >= 0:
                self._header += text
                return
            self._swallow = False
            self._header = ""
        spans.append((text, self.mode))

    def _next_marker_pos(self, final: bool) -> int | None:
        """Earliest index of a full marker, or - unless ``final`` - of a trailing
        fragment that could still grow into one. ``None`` if nothing marker-like."""
        best = -1
        for marker, _ in self._markers:
            j = self.buf.find(marker)
            if j != -1 and (best == -1 or j < best):
                best = j
        if not final:
            part = self._partial_tail_start()
            if part != -1 and (best == -1 or part < best):
                return part
        return None if best == -1 else best

    def _partial_tail_start(self) -> int:
        """Start index of the shortest trailing suffix that is a strict prefix of
        some marker (the fragment to hold back), or -1."""
        best = -1
        n = len(self.buf)
        for marker, _ in self._markers:
            kmax = min(n, len(marker) - 1)
            for k in range(kmax, 0, -1):
                if marker.startswith(self.buf[-k:]):
                    pos = n - k
                    if best == -1 or pos < best:
                        best = pos
                    break
        return best

    def _full_marker_at0(self) -> tuple[str, str] | None:
        for marker, action in self._markers:  # longest-first -> most specific wins
            if self.buf.startswith(marker):
                return marker, action
        return None

    def _could_extend(self) -> bool:
        """Could ``buf`` still grow into a marker longer than what it holds now?"""
        for marker, _ in self._markers:
            if len(marker) > len(self.buf) and marker.startswith(self.buf):
                return True
        return False


def prompt_opens_header(prompt) -> bool:
    """Whether a rendered ``prompt`` stops inside a message header, so the
    filter must start mid-header. Both harmony and ATEM generation prompts end
    at ``<|start|>assistant`` and leave the channel or recipient to the model.
    Tolerant of token-id prompts (False for non-strings)."""
    return (isinstance(prompt, str)
            and prompt.rstrip().endswith("<|start|>assistant"))


def split_harmony_reply(text: str, *,
                        start_in_header: bool = False) -> tuple[str | None, str]:
    """Split a complete harmony (gpt-oss) or ATEM reply into
    ``(reasoning, content)``.

    The serve path's stock splitter knows none of the harmony markers, so it
    returns the raw channel markup as content - which the model's own chat
    template rejects with a template error the moment a client sends the
    reply back as history. This runs the same state machine the chat REPL
    streams through, so both surfaces classify identically: analysis and
    commentary channels (tool preludes included) become reasoning, the final
    channel becomes content (as does an ATEM commentary message), and a
    reply truncated inside analysis returns all-reasoning with empty content
    (the convention the truncated-thinking handling already uses for
    think-tag models).

    ``start_in_header`` seeds the ATEM case, where the generation prompt ends
    mid-header at ``<|start|>assistant`` and the reply opens with ``
    to=self<|message|>``."""
    filt = ReasoningFilter(start_in_header=start_in_header)
    spans = filt.feed(text)
    spans += filt.flush()
    reasoning = "".join(t for t, m in spans if m == _REASON).strip()
    content = trim_content_ws("".join(t for t, m in spans if m == _ANSWER))
    return (reasoning or None, content)


def trim_content_ws(text: str) -> str:
    """Trim reply content: drop leading blank lines and trailing whitespace,
    keep the first content line's indent (a full strip eats verbatim-code
    indentation)."""
    lines = (text or "").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).rstrip()


_DIM = "\x1b[2m"
_RESET = "\x1b[0m"
_CLEAR_EOL = "\x1b[K"
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _fmt_elapsed(secs: float) -> str:
    if secs < 60:
        return f"{secs:.1f}s"
    return f"{int(secs // 60)}m{int(secs % 60):02d}s"


class ReasoningPrinter:
    """Render ``(text, mode)`` spans to a writer, with timing + a live indicator.

    ``display``:
      * ``"show"``  - the reasoning streams dimmed inside a gutter-framed block
        that closes with a ``thought for Xs * N tok`` footer (the payoff).
      * ``"hide"``  - the reasoning is collapsed to a single live spinner line
        (``⠹ thinking... Xs * N tok``) that resolves to ``OK thought for Xs * N tok``
        when the answer starts; the body is never printed.
      * ``"raw"``   - everything written verbatim (no stripping, no styling).

    ``color`` toggles ANSI (and the animated spinner); ``write`` defaults to
    stdout; ``clock`` is injectable for tests. ``tick()`` should be called once
    per generated token so the spinner animates and reasoning tokens are counted;
    ``set_display()`` flips show<->hide live (e.g. a Ctrl-O keybinding).
    """

    def __init__(
        self,
        *,
        display: str = "show",
        color: bool = True,
        write=None,
        label: str = "thinking",
        clock=None,
        answer_sink=None,
        theme=None,
    ):
        self.display = display
        self.color = color
        self._w = write or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        self._answer_sink = answer_sink
        self._theme = theme
        self.label = label
        import time

        self._clock = clock or time.monotonic
        self._cur: str | None = None      # last rendered kind
        self._saw_reason = False
        self._reason_done = False         # reasoning region finalized (footer/resolve shown)
        self._answer_lstrip = False
        self._reason_at_bol = False       # at the start of a gutter line (show mode)
        self._block: str | None = None    # None | "expanded" | "collapsed"
        self._t0: float | None = None     # clock at first reasoning token
        self._elapsed = 0.0
        self._tokens = 0
        self._spin = 0

    # -- public --------------------------------------------------------------

    def feed_spans(self, spans) -> None:
        for text, kind in spans:
            if self.display != "raw":    # raw = verbatim by contract
                # Reasoning text is model output: strip ESC/C0 controls so it
                # cannot inject ANSI through the styled gutter (same rule as
                # the answer renderer).
                text = _CONTROL_CHARS.sub("", text)
            self._render(text, kind)

    def tick(self) -> None:
        """One generated token elapsed. Counts reasoning tokens and, in collapsed
        mode, repaints the live spinner."""
        if self.display == "raw" or self._reason_done:
            return
        if self._cur == _ANSWER:
            return
        if self._saw_reason:
            self._tokens += 1
            if self.display == "hide" and self.color:
                self._draw_spinner()

    def set_display(self, display: str) -> None:
        """Switch show<->hide (raw is sticky - set it via the flag/command). Applies
        forward; already-streamed reasoning is left in place."""
        if display == self.display or display == "raw" or self.display == "raw":
            self.display = display
            return
        mid_reason = self._saw_reason and not self._reason_done
        if mid_reason and self.display == "show" and display == "hide":
            if not self._reason_at_bol:
                self._w("\n")  # end the open gutter line; spinner draws on next tick
            self._block = None
        elif mid_reason and self.display == "hide" and display == "show":
            if self._block == "collapsed" and self.color:
                self._w("\r" + _CLEAR_EOL)  # wipe the spinner line
            self._block = None  # _enter_reason reopens the expanded header
            self._cur = None
        self.display = display

    def close(self, canceled: bool = False) -> None:
        if self.display == "raw":
            return
        if self._saw_reason and not self._reason_done:
            # Reasoning never reached an answer (cancel, or a think-only reply):
            # still close it out with the payoff so the block isn't left dangling.
            self._finalize_reason(trailing="\n")
        elif self.color and self._cur == _REASON:
            self._w(_RESET)

    # -- internals -----------------------------------------------------------

    def _render(self, text: str, kind: str) -> None:
        if self.display == "raw":
            self._w(text)
            return
        if kind == _REASON:
            if self._reason_done:  # post-answer reasoning (rare) - drop it
                return
            self._saw_reason = True
            if self._t0 is None:
                self._t0 = self._clock()
            if self.display == "hide":
                return  # body suppressed; the spinner (tick) carries the signal
            self._emit_reason_body(text)
        else:
            if not self._reason_done:
                self._finalize_reason(trailing="\n\n")
            if self._answer_lstrip:
                text = text.lstrip("\n")
                if not text:
                    return
                self._answer_lstrip = False
            self._cur = _ANSWER
            (self._answer_sink or self._w)(text)

    def _emit_reason_body(self, text: str) -> None:
        if self._block != "expanded":
            self._w(self._dim(f"┌ {self.label}\n"))
            self._block = "expanded"
            self._reason_at_bol = True
            text = text.lstrip("\n")  # drop the leading newline after an open marker
        self._cur = _REASON
        if not text:
            return
        out = []
        for ch in text:
            if self._reason_at_bol:
                out.append("│ ")
                self._reason_at_bol = False
            out.append(ch)
            if ch == "\n":
                self._reason_at_bol = True
        self._w(self._dim("".join(out)))

    def _finalize_reason(self, *, trailing: str) -> None:
        """Close the reasoning region with the elapsed/token payoff, exactly once."""
        if self._reason_done:
            return
        self._reason_done = True
        if not self._saw_reason:
            return
        if self._t0 is not None:
            self._elapsed = self._clock() - self._t0
        payoff = f"thought for {_fmt_elapsed(self._elapsed)} · {self._tokens} tok"
        if self._block == "collapsed" and self.color:
            self._w("\r" + self._dim(f"✓ {payoff}") + _CLEAR_EOL + trailing)
        elif self._block == "expanded":
            if not self._reason_at_bol:
                self._w("\n")
            self._w(self._dim(f"└ {payoff}") + trailing)
        else:  # hide without color, or nothing drawn yet
            self._w(self._dim(payoff) + trailing)
        self._answer_lstrip = True

    def _draw_spinner(self) -> None:
        frame = _SPINNER[self._spin % len(_SPINNER)]
        self._spin += 1
        self._block = "collapsed"
        elapsed = self._clock() - self._t0 if self._t0 is not None else 0.0
        line = f"{frame} {self.label}… {_fmt_elapsed(elapsed)} · {self._tokens} tok"
        self._w("\r" + self._dim(line) + _CLEAR_EOL)

    def _dim(self, text: str) -> str:
        if not self.color:
            return text
        if self._theme is not None:
            return self._theme.paint("thinking", text)
        return f"{_DIM}{text}{_RESET}"


class StreamRenderer:
    """One-shot glue for the ``run`` CLI: :class:`ReasoningFilter` +
    :class:`ReasoningPrinter` behind a ``(write, close)`` pair, so the verbose
    generate paths stream a thinking model through the same show/hide styling
    the chat REPL uses. ``start_in_thinking`` seeds the pre-fill-template case
    (the prompt opened the think block, so the stream carries only the close
    marker); ``start_in_header`` the harmony/ATEM case (the prompt stopped
    mid-header)."""

    def __init__(self, display: str = "show", *,
                 start_in_thinking: bool = False,
                 start_in_header: bool = False, color: bool | None = None):
        self._filter = ReasoningFilter(start_in_thinking=start_in_thinking,
                                       start_in_header=start_in_header)
        self._printer = ReasoningPrinter(
            display=display, color=want_color() if color is None else color)

    def write(self, text: str) -> None:
        self._printer.feed_spans(self._filter.feed(text))
        self._printer.tick()

    def close(self) -> None:
        self._printer.feed_spans(self._filter.flush())
        self._printer.close()


def want_color(stream=None) -> bool:
    """ANSI is wanted when the stream is a TTY and ``NO_COLOR`` is unset."""
    stream = stream or sys.stdout
    try:
        tty = stream.isatty()
    except Exception:
        tty = False
    return bool(tty) and os.environ.get("NO_COLOR") is None


# -- provider-doc thinking switch spellings ------------------------------------

def thinking_flag(value) -> bool | None:
    """The z.ai / GLM API spelling of the thinking switch -
    ``{"type": "enabled"|"disabled"}``, with an optional boolean
    ``clear_thinking`` - as a bool; ``None`` for anything else (including
    template variables that happen to be named thinking)."""
    if (isinstance(value, dict) and set(value) <= {"type", "clear_thinking"}
            and value.get("type") in ("enabled", "disabled")
            and isinstance(value.get("clear_thinking", False), bool)):
        return value["type"] == "enabled"
    return None


def history_reasoning_kwargs(value, template: str) -> dict:
    """The template variable for the ``clear_thinking`` key of a z.ai
    thinking dict. ``clear_thinking: false`` asks to keep earlier turns'
    reasoning in the prompt. A template that reads ``clear_thinking`` gets
    it unchanged, and one that reads ``preserve_thinking`` gets the inverse.
    Empty when the key is absent or the template reads neither."""
    if thinking_flag(value) is None or "clear_thinking" not in value:
        return {}
    clear = value["clear_thinking"]
    if _reads(template, "clear_thinking"):
        return {"clear_thinking": clear}
    if _reads(template, "preserve_thinking"):
        return {"preserve_thinking": not clear}
    return {}


def thinking_switch_flag(value) -> bool | None:
    """``value`` (the z.ai dict, a bool, or an on/off string) as an on/off
    bool; None for adaptive or anything unrecognized."""
    flag = thinking_flag(value)
    if flag is not None:
        return flag
    if isinstance(value, (str, bool)):
        return {"on": True, "off": False}.get(_THINKING_LEVELS.get(value))
    return None


def normalize_template_kwargs(kwargs: dict, template: str = "") -> dict:
    """Translate ``thinking: {"type": ...}`` (the z.ai / GLM API request
    schema users copy from provider docs) into ``enable_thinking``, the
    variable chat templates actually read, and its ``clear_thinking`` key
    as :func:`history_reasoning_kwargs` does for ``template``. Any other
    ``thinking`` value passes through untouched as a plain template
    variable. Keys set explicitly win over translated ones."""
    zai = kwargs.get("thinking")
    flag = thinking_flag(zai)
    if flag is None:
        return kwargs
    out = dict(kwargs)
    del out["thinking"]
    out.setdefault("enable_thinking", flag)
    for key, value in history_reasoning_kwargs(zai, template).items():
        out.setdefault(key, value)
    return out


# Values accepted for the model-agnostic `thinking` control (CLI flag,
# config/profile key, z.ai-style request field).
_THINKING_LEVELS = {"on": "on", "off": "off", "adaptive": "adaptive",
                    "enabled": "on", "disabled": "off",
                    True: "on", False: "off"}


# A bare `thinking` template variable (not preserve_thinking / enable_thinking).
_BARE_THINKING_RE = re.compile(r"(?<![A-Za-z_])thinking(?![A-Za-z_])")

_JINJA_COMMENT_RE = re.compile(r"\{#-?.*?-?#\}", re.S)
_JINJA_TAG_RE = re.compile(r"\{\{.*?\}\}|\{%-?.*?-?%\}", re.S)
_JINJA_STRING_RE = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", re.S)


def _jinja_tags(template: str) -> str:
    """Return only Jinja ``{{ ... }}`` and ``{% ... %}`` tags, dropping
    ``{# ... #}`` comments and literal prose while keeping quoted literals
    inside expressions."""
    no_comments = _JINJA_COMMENT_RE.sub("", template)
    return "\n".join(_JINJA_TAG_RE.findall(no_comments))


def _jinja_code(template: str) -> str:
    """``template`` with its literal prose, comments and string literals
    dropped. A name that only appears in prose, or in a string such as a
    ``raise_exception`` message, is text, not a variable the template
    reads."""
    no_comments = _JINJA_COMMENT_RE.sub("", template)
    return "\n".join(_JINJA_STRING_RE.sub("''", tag)
                     for tag in _JINJA_TAG_RE.findall(no_comments))


@functools.lru_cache(maxsize=32)
def _inputs_cached(template: str) -> frozenset[str] | None:
    try:
        from jinja2 import meta

        from gmlx.load.template_parse import parse_chat_template

        return frozenset(meta.find_undeclared_variables(
            parse_chat_template(template)))
    except Exception:
        return None


def _inputs(template: str) -> frozenset[str] | None:
    """The variables ``template`` reads from its caller, or None when it
    does not parse. A name the template sets before every use (V4.1 derives
    its own ``thinking_mode`` from ``enable_thinking``) is not one of them,
    so passing it would be a no-op."""
    if not isinstance(template, str):
        return None
    return _inputs_cached(template)


def _reads(template: str, name: str) -> bool:
    """True when ``template`` reads ``name`` as an input variable."""
    names = _inputs(template)
    if names is not None:
        return name in names
    return name in _jinja_code(template)


def _reads_bare_thinking(template: str) -> bool:
    """True when ``template`` reads a bare ``thinking`` variable (Kimi
    K2.x), not only ``enable_thinking`` or ``preserve_thinking``."""
    names = _inputs(template)
    if names is not None:
        return "thinking" in names
    return bool(_BARE_THINKING_RE.search(_jinja_code(template)))


# Templates that grade reasoning depth under a name of their own. The control
# is spelled reasoning_effort throughout gmlx, so map it onto the template's
# spelling rather than emitting a variable the template ignores (Muse Glimmer's
# ATEM template reads reasoning_strength).
_EFFORT_ALIASES = ("reasoning_strength",)


def _effort_variable(template: str) -> str:
    """The reasoning-depth variable ``template`` reads, defaulting to the
    canonical ``reasoning_effort``."""
    if template and not _reads(template, "reasoning_effort"):
        for alias in _EFFORT_ALIASES:
            if _reads(template, alias):
                return alias
    return "reasoning_effort"


def _thinking_mode(thinking) -> str | None:
    """``thinking`` as on/off/adaptive, or None when unrecognized."""
    if isinstance(thinking, dict):
        return {True: "on", False: "off"}.get(thinking_flag(thinking))
    return _THINKING_LEVELS.get(thinking)


def _has_thinking_switch(template: str) -> bool:
    return (_reads(template, "thinking_mode")
            or _reads(template, "enable_thinking")
            or _reads_bare_thinking(template)
            or ("no_think" in _jinja_tags(template) and _reads(template, "reasoning_effort")))


# MiniMax-M3.1's think pair. Its template has no thinking switch: thinking
# is adaptive, the model deciding each turn whether to open the block.
_MM_THINK_PAIR = ("<mm:think>", "</mm:think>")


def adaptive_minimax(template: str) -> bool:
    """True for a MiniMax template whose thinking is adaptive only: it names
    the ``<mm:think>`` pair and reads no ``thinking_mode`` (MiniMax-M3
    reads one). Keyed on the pair: M3.1 reads only ``reasoning_effort``,
    the same shape as gpt-oss, where reasoning always runs."""
    return (bool(template) and all(t in template for t in _MM_THINK_PAIR)
            and not _reads(template, "thinking_mode"))


def thinking_prefill(thinking, template: str) -> str:
    """The text appended after the rendered prompt for ``thinking``: the
    bare ``<mm:think>`` opener for on with an adaptive MiniMax template,
    else "". No newline follows the opener, as in llama.cpp's M3 parser and
    the template's own render of past reasoning."""
    if _thinking_mode(thinking) == "on" and adaptive_minimax(template):
        return _MM_THINK_PAIR[0]
    return ""


def with_thinking_prefill(prompt, prefill: str):
    """``prompt`` with ``prefill`` appended, unless the prompt already ends
    inside a thinking block or is not text."""
    if not prefill or not isinstance(prompt, str):
        return prompt
    from gmlx.gen.thinking_budget import prompt_opens_thinking

    if prompt_opens_thinking(prompt):
        return prompt
    return prompt + prefill


# The reasoning_effort values Inkling's chat template accepts by name. It
# also takes numbers from 0 to 0.99, and raises on anything else.
_INKLING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# The server's spellings of "no reasoning", which Inkling spells "none".
OFF_EFFORTS = ("none", "off", "disabled", "false", "0")


def inkling_template(template) -> bool:
    """Whether ``template`` is an Inkling chat template."""
    return (isinstance(template, str) and "<|message_model|>" in template
            and "<|content_thinking|>" in template)


def inkling_effort(value):
    """``value`` as Inkling's template takes it. ValueError for a value the
    template would refuse."""
    if isinstance(value, bool):
        raise ValueError(f"reasoning_effort must be a level name or a "
                         f"number, got {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip().lower()
        if text in OFF_EFFORTS:
            return "none"
        if text in _INKLING_EFFORTS:
            return text
        try:
            number = float(text)
        except ValueError:
            number = None
        if number is None:
            raise ValueError(
                f"reasoning_effort {value!r} is not one of "
                f"{', '.join(_INKLING_EFFORTS)} or a number from 0 to 0.99")
    if not 0.0 <= number <= 0.99:
        raise ValueError(
            f"reasoning_effort {value!r} is outside 0 to 0.99")
    return number


# The thinking levels llama.cpp's capability probe tries
# (common/jinja/caps.cpp). Qwen4's own template takes low, high and xhigh
# with thinking on and "off" with it off, and raises on any other; a custom
# one may take more, or spell off otherwise.
_EFFORT_CANDIDATES = ("minimal", "low", "medium", "high", "xhigh", "max")


def qwen4_template(template) -> bool:
    """Whether ``template`` is a Qwen4 chat template."""
    return (isinstance(template, str)
            and "Reasoning effort is set to " in template
            and "<think>" in template)


@functools.lru_cache(maxsize=128)
def _qwen4_renders(template: str, effort: str, thinking: bool) -> bool:
    """Whether ``template`` renders a user turn at ``effort`` with the
    thinking switch ``thinking``, without raising."""
    from transformers.utils.chat_template_utils import render_jinja_template

    try:
        render_jinja_template(
            [[{"role": "user", "content": "x"}]], chat_template=template,
            add_generation_prompt=True, bos_token="", eos_token="",
            reasoning_effort=effort, enable_thinking=thinking)
    except Exception:  # noqa: BLE001
        return False
    return True


@functools.lru_cache(maxsize=32)
def qwen4_off(template: str) -> str | None:
    """The effort a Qwen4-style template takes with thinking off: "off",
    else "none", else None, where thinking off sends no effort (llama.cpp
    drops an off effort the template has no level for)."""
    return next((e for e in ("off", "none")
                 if _qwen4_renders(template, e, False)), None)


@functools.lru_cache(maxsize=32)
def _qwen4_levels_cached(template: str) -> tuple[str, ...]:
    off = qwen4_off(template)
    return tuple(([off] if off else []) + [
        e for e in _EFFORT_CANDIDATES if _qwen4_renders(template, e, True)])


def qwen4_levels(template: str) -> list[str]:
    """The reasoning effort levels a Qwen4-style template takes: its off
    level, then those of :data:`_EFFORT_CANDIDATES` it renders with
    thinking on."""
    if not isinstance(template, str):
        return []
    return list(_qwen4_levels_cached(template))


def qwen4_effort(value, template: str) -> str | None:
    """``value`` as a Qwen4-style template takes it: a level the template
    renders, every off spelling as the template's off (None: thinking off,
    no effort). A template the probe renders at no level says nothing about
    its levels, so its values pass, as in llama.cpp. ValueError for a value
    the template would refuse."""
    text = value.strip().lower() if isinstance(value, str) else ""
    if text in OFF_EFFORTS:
        return qwen4_off(template)
    levels = qwen4_levels(template)
    if text and (not levels or _qwen4_renders(template, text, True)):
        return text
    raise ValueError(f"reasoning_effort {value!r} is not supported by the "
                     f"chat template, supported levels: {', '.join(levels)}")


def qwen4_thinks(effort, template: str) -> bool:
    """Whether a Qwen4-style template runs thinking at ``effort``."""
    text = effort.strip().lower() if isinstance(effort, str) else ""
    return text not in OFF_EFFORTS and effort != qwen4_off(template)


def effort_dialect(template):
    """``(spell, off)`` for a template that takes off as a reasoning effort:
    ``spell`` puts a value in the template's terms, ``off`` is its off
    level. None for any other template. On a Qwen4 template that has no
    off level both ``off`` and a spelled off are None: thinking off with no
    effort."""
    if inkling_template(template):
        return inkling_effort, "none"
    if qwen4_template(template):
        return (functools.partial(qwen4_effort, template=template),
                qwen4_off(template))
    return None


def off_by_budget(thinking, template: str) -> bool:
    """Whether ``thinking`` asks for off on a template that has no thinking
    switch but names a think pair. A thinking budget of 0 serves that off:
    each thinking block closes as soon as it opens."""
    if _thinking_mode(thinking) != "off" or not template:
        return False
    if _has_thinking_switch(template) or inkling_template(template):
        return False
    from gmlx.gen.thinking_budget import think_pairs_in

    return bool(think_pairs_in(template))


def map_thinking_controls(base: dict, thinking=None, reasoning_effort=None,
                          template: str = "", warn=None,
                          prefill: bool = False) -> dict:
    """Overlay the dedicated thinking controls onto ``base`` template kwargs,
    spelled as the variables ``template`` actually reads. ``base`` (an
    explicitly passed ``chat_template_kwargs`` dict) is never reinterpreted -
    its keys pass through verbatim; only the controls given as arguments are
    mapped, and a mapped switch overwrites a same-named base key (the
    dedicated control is the more specific ask).

    ``thinking`` (on/off/adaptive; enabled/disabled, plain bools, and the
    z.ai dict shape accepted) becomes MiniMax's three-state ``thinking_mode``
    where present, ``enable_thinking`` next (Qwen3.x, GLM, DeepSeek-V4
    alias), a bare ``thinking`` variable next (Kimi K2.x), or Hy3's
    ``reasoning_effort: no_think`` dialect. The z.ai dict's
    ``clear_thinking`` maps as :func:`history_reasoning_kwargs` says.
    ``reasoning_effort`` passes through under its own name (level names are
    the model's own; its template validates them), and an explicit level -
    argument or ``base`` key - wins over one a ``thinking`` switch would
    imply. gpt-oss-style templates grade effort but have no switch: off
    there is a thinking budget of 0, which the caller sets (see
    :func:`off_by_budget`). ``warn`` (an optional callable taking a message)
    hears about unmappable controls. With no template text available the
    switch defaults to the ``enable_thinking`` spelling. An adaptive
    MiniMax template (:func:`adaptive_minimax`) takes no variable: adaptive
    is its own mode, off is a budget of 0, and on is the
    :func:`thinking_prefill` a caller passing ``prefill`` appends. On a
    Qwen4 template off is effort off, and the switch follows the effort."""
    _warn = warn or (lambda msg: None)
    out = dict(base)
    dialect = effort_dialect(template)
    effort_off = False
    if reasoning_effort is not None and dialect is not None:
        try:
            spelled = dialect[0](reasoning_effort)
        except ValueError as exc:
            _warn(f"{exc} - ignored")
            spelled = None
        else:
            if spelled is None:
                # Off on a Qwen4 template with no off level: the switch.
                out["enable_thinking"] = False
                out.pop("reasoning_effort", None)
                effort_off = True
        reasoning_effort = spelled
    if reasoning_effort is not None:
        name = _effort_variable(template)
        out[name] = reasoning_effort
        if template and name not in template:
            _warn("this model's chat template has no reasoning_effort "
                  "variable; reasoning_effort is likely a no-op")
    if thinking is None:
        return _qwen4_consistent(out, template)
    if isinstance(thinking, dict):
        out.update(history_reasoning_kwargs(thinking, template))
        flag = thinking_flag(thinking)
        thinking = {True: "on", False: "off", None: thinking}[flag]
    mode = _THINKING_LEVELS.get(thinking) if not isinstance(thinking, dict) \
        else None
    if mode is None:
        _warn(f"unrecognized thinking value {thinking!r} "
              "(expected on/off/adaptive) - ignored")
        return out
    if _reads(template, "thinking_mode"):
        out["thinking_mode"] = {"on": "enabled", "off": "disabled",
                                "adaptive": "adaptive"}[mode]
    elif adaptive_minimax(template):
        if mode == "on" and not prefill:
            _warn("this model's thinking is adaptive (the model decides "
                  "each turn); only gmlx chat can turn it on")
    elif mode == "adaptive":
        _warn("adaptive is a MiniMax-style thinking_mode level; this model's "
              "chat template has no such variable - ignored")
    elif qwen4_template(template):
        # Off is the template's off effort; an explicit level wins, as on
        # Inkling.
        if not effort_off:
            out["enable_thinking"] = mode == "on"
        off = qwen4_off(template)
        if mode == "off" and off is not None:
            out.setdefault("reasoning_effort", off)
    elif _reads(template, "enable_thinking") or not template:
        out["enable_thinking"] = mode == "on"
    elif _reads_bare_thinking(template):
        # Kimi K2.x: a bare `thinking` variable gates the pre-filled
        # think-open (`thinking is defined and thinking is false` renders
        # the closed pair). The lookarounds skip preserve_thinking etc.
        out["thinking"] = mode == "on"
    elif "no_think" in _jinja_tags(template) and _reads(template, "reasoning_effort"):
        out.setdefault("reasoning_effort",
                       "no_think" if mode == "off" else "high")
    elif inkling_template(template):
        # Effort "none" is Inkling's off. On is the template's default.
        if mode == "off":
            out.setdefault("reasoning_effort", "none")
    elif off_by_budget(mode, template):
        pass
    elif _reads(template, "reasoning_effort"):
        _warn("this model has no thinking switch (reasoning always runs); "
              "use reasoning_effort low|medium|high to size it")
    elif any(_reads(template, alias) for alias in _EFFORT_ALIASES):
        _warn("this model has no thinking switch (reasoning always runs); "
              "use reasoning_effort to size it")
    else:
        _warn("this model's chat template has no thinking switch; the "
              "thinking control is likely a no-op")
        out["enable_thinking"] = mode == "on"
    return _qwen4_consistent(out, template)


def _qwen4_consistent(out: dict, template: str) -> dict:
    """``out`` with Qwen4's switch following its effort, which the template
    requires: effort off is thinking off, any other level thinking on."""
    effort = out.get("reasoning_effort")
    if qwen4_template(template) and isinstance(effort, str) and effort:
        out["enable_thinking"] = qwen4_thinks(effort, template)
    return out


def map_enable_thinking(base: dict, on: bool, template: str, *,
                        keep=frozenset(), override: bool = True) -> dict:
    """``base`` with an ``enable_thinking`` value spelled as the switch
    ``template`` reads in its place (``thinking_mode``, a bare
    ``thinking``, or Hy3's ``reasoning_effort: no_think``), as
    :func:`map_thinking_controls` maps ``thinking: on/off``. A template that
    reads ``enable_thinking`` itself, or has no other switch, gets ``base``
    back as is. A key named in ``keep`` stays as set, and so does a switch
    key already in ``base`` when ``override`` is off. With ``override`` on,
    on clears a ``no_think`` effort and off replaces any effort level."""
    if (not template or _reads(template, "enable_thinking")
            or inkling_template(template) or not _has_thinking_switch(template)):
        return base
    if _reads(template, "thinking_mode"):
        key = "thinking_mode"
    elif _reads_bare_thinking(template):
        key = "thinking"
    else:
        key = "reasoning_effort"
    if key in keep or (not override and key in base):
        return base
    out = dict(base)
    if key == "reasoning_effort" and (
            not on or str(out.get(key)).strip().lower() == "no_think"):
        out.pop(key, None)
    return map_thinking_controls(out, "on" if on else "off", None, template)


_DESCRIBE_EFFORT_CANDIDATES = (
    "off",
    "none",
    "no_think",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
_EFFORT_PROBE_SENTINEL = "__gmlx_probe_invalid_effort__"


def _probe_template_render(template: str, **kwargs) -> tuple[bool, str | None]:
    from transformers.utils.chat_template_utils import render_jinja_template

    try:
        rendered = render_jinja_template(
            [[{"role": "user", "content": "x"}]],
            chat_template=template,
            add_generation_prompt=True,
            bos_token="",
            eos_token="",
            **kwargs,
        )[0][0]
    except Exception:  # noqa: BLE001
        return False, None
    return True, rendered


def _probe_numeric_effort(
    template: str, effort_var: str, base_kw: dict[str, object]
) -> bool:
    for a, b in ((50, 25), (0.5, 0.25)):
        ok_a, out_a = _probe_template_render(template, **base_kw, **{effort_var: a})
        ok_b, out_b = _probe_template_render(template, **base_kw, **{effort_var: b})
        if ok_a and ok_b and out_a != out_b:
            return True
    return False


@functools.lru_cache(maxsize=64)
def _describe_template_controls_cached(template: str) -> tuple:
    # Thinking modes supported directly by the chat template.
    if _reads(template, "thinking_mode"):
        thinking_var: str | None = "thinking_mode"
        thinking_modes: tuple[str, ...] = ("on", "off", "adaptive")
    elif adaptive_minimax(template):
        thinking_var = None
        thinking_modes = ("adaptive",)
    elif qwen4_template(template) or _reads(template, "enable_thinking"):
        thinking_var = "enable_thinking"
        thinking_modes = ("on", "off")
    elif _reads_bare_thinking(template):
        thinking_var = "thinking"
        thinking_modes = ("on", "off")
    elif "no_think" in _jinja_tags(template) and _reads(template, "reasoning_effort"):
        thinking_var = "reasoning_effort"
        thinking_modes = ("on", "off")
    elif inkling_template(template):
        thinking_var = "reasoning_effort"
        thinking_modes = ("on", "off")
    else:
        thinking_var = None
        thinking_modes = ()

    off_budget = bool(off_by_budget("off", template))

    # Reasoning effort variable, levels, and numeric support.
    if _reads(template, "reasoning_effort"):
        effort_var: str | None = "reasoning_effort"
    else:
        effort_var = next(
            (alias for alias in _EFFORT_ALIASES if _reads(template, alias)),
            None,
        )

    levels: tuple[str, ...] = ()
    constrained = False
    supports_numeric = False

    if effort_var is not None:
        if inkling_template(template):
            levels = _INKLING_EFFORTS
            constrained = True
            supports_numeric = True
        elif qwen4_template(template):
            levels = tuple(qwen4_levels(template))
            constrained = bool(levels)
            supports_numeric = False
        else:
            base_kw: dict[str, object] = {}
            if thinking_var == "enable_thinking":
                base_kw["enable_thinking"] = True
            elif thinking_var == "thinking":
                base_kw["thinking"] = True
            elif thinking_var == "thinking_mode":
                base_kw["thinking_mode"] = "enabled"
            sent_ok, sent_out = _probe_template_render(
                template, **base_kw, **{effort_var: _EFFORT_PROBE_SENTINEL}
            )
            if not sent_ok:
                # Strict template: raises on unknown effort strings, unless
                # even a baseline render without the effort variable fails on
                # an unrelated missing template input.
                base_ok, _ = _probe_template_render(template, **base_kw)
                cand_levels = tuple(
                    c
                    for c in _DESCRIBE_EFFORT_CANDIDATES
                    if _probe_template_render(
                        template, **base_kw, **{effort_var: c}
                    )[0]
                )
                supports_numeric = _probe_numeric_effort(
                    template, effort_var, base_kw
                )
                if base_ok or cand_levels or supports_numeric:
                    constrained = True
                    levels = cand_levels
                else:
                    constrained = False
                    levels = ()
            elif sent_out is not None and _EFFORT_PROBE_SENTINEL in sent_out:
                # Pass-through template: interpolates the effort string verbatim.
                constrained = False
                levels = ()
                supports_numeric = False
            else:
                # Fallback template: unknown strings fall back to a default branch.
                probed: list[tuple[str, str | None]] = []
                diff_levels: list[str] = []
                for c in _DESCRIBE_EFFORT_CANDIDATES:
                    ok, out = _probe_template_render(
                        template, **base_kw, **{effort_var: c}
                    )
                    if ok:
                        probed.append((c, out))
                        if out != sent_out:
                            diff_levels.append(c)
                if diff_levels:
                    constrained = True
                    tags = _jinja_tags(template)
                    fallback_cands = [
                        c
                        for c, out in probed
                        if out == sent_out
                        and (f"'{c}'" in tags or f'"{c}"' in tags)
                    ]
                    keep = set(diff_levels) | set(fallback_cands)
                    levels = tuple(
                        c for c in _DESCRIBE_EFFORT_CANDIDATES if c in keep
                    )
                supports_numeric = False

    return (
        thinking_var,
        thinking_modes,
        off_budget,
        effort_var,
        levels,
        constrained,
        supports_numeric,
    )


def describe_template_controls(template: str | None) -> dict[str, object]:
    """Inspect ``template`` and return its supported thinking and effort controls.

    Returns a JSON-serializable dictionary covering all gmlx chat-template
    dialects (Qwen4, Qwen3.8, Inkling, DeepSeek V4/V4.1, Beam, Hy4-flash,
    K2 Horizon, Muse Glimmer, Muse Spark, GLM-5, GPT-OSS, MiniMax, Kimi,
    Gemma 4, and generic ``enable_thinking`` / ``reasoning_effort`` templates).
    """
    if not isinstance(template, str) or not template.strip():
        return {
            "has_template": False,
            "thinking_var": None,
            "thinking_modes": [],
            "off_by_budget": False,
            "reasoning_effort_var": None,
            "reasoning_effort_levels": [],
            "reasoning_effort_constrained": False,
            "supports_numeric_effort": False,
        }
    (
        thinking_var,
        thinking_modes,
        off_budget,
        effort_var,
        levels,
        constrained,
        supports_numeric,
    ) = _describe_template_controls_cached(template)
    return {
        "has_template": True,
        "thinking_var": thinking_var,
        "thinking_modes": list(thinking_modes),
        "off_by_budget": off_budget,
        "reasoning_effort_var": effort_var,
        "reasoning_effort_levels": list(levels),
        "reasoning_effort_constrained": constrained,
        "supports_numeric_effort": supports_numeric,
    }
