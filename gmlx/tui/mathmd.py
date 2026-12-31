"""TeX math inside markdown: finding it, and rendering it in both backends.

Markdown reads ``\\(`` as an escaped parenthesis, so math has to be taken out
before the markdown rules run. The delimiters are ``\\( \\)``, ``\\[ \\]``,
``$ $``, ``$$ $$``, a bare ``\\begin{align}`` or similar, and a ``math`` fence.

``live`` marks a block that is still streaming: a formula without its closer
yet renders as far as it goes, so its source never flashes on screen.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from .mathtext import DISPLAY_ENVS, render_display, render_inline

INDENT = 4

_ENV_RE = re.compile(r"\\begin\{(\w+)(\*?)\}")
_FENCE_INFO_RE = re.compile(r"^\s*(?:`{3,}|~{3,})\s*math\s*$")
# Four plain words in a row: text, not a formula.
_PROSE_RE = re.compile(r"(?:(?<![\\A-Za-z])[A-Za-z]{2,}[,.;:]?\s+){3}[A-Za-z]{2,}")
_TEXT_ARG_RE = re.compile(r"\\[a-z]*(?:text|name|box|rm|tag)[a-z]*\*?\s*\{[^{}]*\}?")
# Escaped brackets around a word, a number or a checkbox are markdown.
_LITERAL_BRACKET_RE = re.compile(r"\s*(?:\d+|[xX]?|[A-Za-z]{2,}[\w\s.,'-]*)\s*")
_LITERAL_PAREN_RE = re.compile(r"\s*[A-Za-z]{2,}(?:[\s,]+[A-Za-z]{2,})+[.\s]*")
# An even run of backslashes before the last command is row separators.
_PARTIAL_TAIL_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)(?:\\(?:begin\{\w*\*?|[A-Za-z]*)|[\^_])$")
_PARTIAL_OPENER_RE = re.compile(
    r"\$*(?:\\(?:b|be|beg|begi|begin(?:\{\w*\*?)?)?)?$")
# What may follow a `$` for it to look like math before its closer arrives.
_LIVE_DOLLAR_RE = re.compile(r"[A-Za-z](?![A-Za-z])|[|({\[]|[^\s$]{0,12}[\\^]")
_TRAILING_PUNCT_RE = re.compile(r"[ \t]*([.,;:])(?=\s|$)")


@dataclass(frozen=True)
class Math:
    start: int
    end: int
    tex: str
    display: bool


def trim_partial(tex: str) -> str:
    """Drop a command that is still arriving."""
    return _PARTIAL_TAIL_RE.sub(r"\1", tex.rstrip())


def hold_back(src: str) -> str:
    """A live block without the start of a math delimiter at its end."""
    return _PARTIAL_OPENER_RE.sub("", src, count=1)


def _is_prose(tex: str) -> bool:
    return bool(_PROSE_RE.search(_TEXT_ARG_RE.sub(" ", tex)))


def find_closer(s: str, i: int, closer: str) -> int:
    """Index of ``closer`` at or after ``i``, not counting escaped ones."""
    while i < len(s):
        if s.startswith(closer, i):
            return i
        i += 2 if s[i] == "\\" else 1
    return -1


def _opener(s: str, i: int) -> tuple[str, str, bool] | None:
    """``(opener, closer, display)`` of the math that starts at ``i``."""
    if s.startswith("\\(", i):
        return "\\(", "\\)", False
    if s.startswith("\\[", i):
        return "\\[", "\\]", True
    if s.startswith("$$", i):
        return "$$", "$$", True
    if s.startswith("$", i):
        return "$", "$", False
    m = _ENV_RE.match(s, i)
    if m and m.group(1) in DISPLAY_ENVS:
        return m.group(), f"\\end{{{m.group(1)}{m.group(2)}}}", True
    return None


def _dollar_ok(s: str, end: int, tex: str) -> bool:
    """Pandoc's rules for ``$...$``, so prices and shell variables stay text."""
    if not tex or tex[0].isspace() or tex[-1].isspace() or "\n\n" in tex:
        return False
    after = s[end:end + 1]
    if after.isdigit():
        return False
    marked = "\\" in tex or "^" in tex
    if after.isalpha() and not marked and len(tex) > 1:
        return False
    return marked or not _is_prose(tex)


def match_math(s: str, i: int, live: bool = False) -> Math | None:
    """The formula that starts at ``s[i]``, or None when it is plain text."""
    found = _opener(s, i)
    if found is None:
        return None
    opener, closer, display = found
    env = opener.startswith("\\begin")
    body = i + len(opener)
    at = find_closer(s, body, closer)
    if at < 0:
        return _match_open(s, i, body, opener, live)
    tex, end = s[body:at], at + len(closer)
    if not tex.strip():
        return None
    if opener == "$" and not _dollar_ok(s, end, tex):
        return None
    if opener == "\\[" and _LITERAL_BRACKET_RE.fullmatch(tex):
        return None
    if opener == "\\(" and _LITERAL_PAREN_RE.fullmatch(tex):
        return None
    return Math(i, end, s[i:end] if env else tex, display)


def _match_open(s: str, i: int, body: int, opener: str, live: bool) -> Math | None:
    """A formula with no closer: still streaming, or cut off."""
    tex = s[body:]
    line_start = not s[s.rfind("\n", 0, i) + 1:i].strip(" \t>")
    if opener == "$":
        if not live or not _LIVE_DOLLAR_RE.match(tex):
            return None
    elif opener == "$$":
        if not (line_start or live):
            return None
    elif opener == "\\(" and not live:
        return None
    if _is_prose(tex):
        return None
    tex = s[i:] if opener.startswith("\\begin") else tex
    return Math(i, len(s), trim_partial(tex), opener not in ("$", "\\("))


def iter_math(s: str, live: bool = False) -> Iterator[Math]:
    """Every formula in ``s``, skipping code spans and markdown escapes."""
    i = 0
    while i < len(s):
        c = s[i]
        if c == "`":
            run = len(s) - i - len(s[i:].lstrip("`"))
            close = re.compile(rf"(?<!`)`{{{run}}}(?!`)").search(s, i + run)
            i = close.end() if close else i + run
        elif c in "\\$":
            m = match_math(s, i, live)
            if m:
                yield m
                i = m.end
            else:
                i += 2 if c == "\\" or s.startswith("$$", i) else 1
        else:
            i += 1


# -- block segmentation ---------------------------------------------------------


class DisplayTracker:
    """Whether a line-oriented reader is inside a display formula, so that a
    blank line or a ``-`` in one does not end the block."""

    _MAX_LINES = 200

    def __init__(self):
        self._closer: str | None = None
        self._lines = 0
        self._blank = False

    @property
    def open(self) -> bool:
        return self._closer is not None

    def abandons(self, line: str) -> bool:
        """Whether ``line`` shows that the open formula was never one."""
        return self._lines > self._MAX_LINES or (
            self._blank and "\\" not in line and _is_prose(line))

    def feed(self, line: str) -> None:
        self._lines += 1
        self._blank = not line.strip()
        i = 0
        if self._closer is not None:
            at = find_closer(line, 0, self._closer)
            if at < 0:
                return
            i = at + len(self._closer)
        self._closer, self._lines = None, 0
        while i < len(line):
            c = line[i]
            if c == "`":
                run = len(line) - i - len(line[i:].lstrip("`"))
                at = line.find("`" * run, i + run)
                i = i + run if at < 0 else at + run
                continue
            found = _opener(line, i) if c in "\\$" else None
            if found is None or found[0] == "$":
                i += 2 if c == "\\" else 1
                continue
            opener, closer, display = found
            at = find_closer(line, i + len(opener), closer)
            if at >= 0:
                i = at + len(closer)
                continue
            edge = not line[:i].strip(" \t>") or not line[i + 2:].strip()
            if display and (opener != "$$" or edge):
                self._closer = closer
                return
            i += len(opener)

    def reset(self) -> None:
        self._closer, self._lines, self._blank = None, 0, False


def is_math_fence(line: str) -> bool:
    return bool(_FENCE_INFO_RE.match(line))


def display_lines(tex: str, width: int) -> list[str]:
    """A display formula as indented terminal lines."""
    indent = INDENT if width >= 40 else 0
    return [" " * indent + ln if ln else ""
            for ln in render_display(tex.strip(), width - indent)]


# -- lite backend ---------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """Markdown text, or a display formula (``quoted`` inside a blockquote)."""

    text: str
    math: bool = False
    quoted: bool = False


def _with_punct(s: str, m: Math) -> tuple[str, int]:
    """The formula with a comma or period that follows its closer."""
    p = _TRAILING_PUNCT_RE.match(s, m.end)
    return (m.tex.rstrip() + p.group(1), p.end()) if p else (m.tex, m.end)


def split_display(src: str, live: bool = False) -> list[Segment]:
    """Cut a block at its display formulas."""
    out: list[Segment] = []
    pos = 0
    for m in iter_math(src, live):
        line = src[src.rfind("\n", 0, m.start) + 1:m.start].lstrip()
        if not m.display or m.start < pos or line.startswith(("|", "#")):
            continue
        quoted = line.startswith(">")
        head = src[pos:m.start].rstrip(" \t")
        if quoted:
            head = re.sub(r"(?:^|\n)[ \t]*>\s*$", "\n", head)
        if head.strip():
            out.append(Segment(head))
        tex, pos = _with_punct(src, m)
        if quoted:
            tex = re.sub(r"(?m)^[ \t]*>[ \t]?", "", tex)
        out.append(Segment(tex, True, quoted))
        rest = re.compile(r"[ \t]*\n?").match(src, pos)
        pos = rest.end() if rest else pos
    if src[pos:].strip() or not out:
        out.append(Segment(src[pos:]))
    return out


# Control characters never reach the renderer, so these cannot collide.
MARK_RE = re.compile("\x01(\\d+)\x02")


def extract_inline(src: str, live: bool = False) -> tuple[str, list[str]]:
    """Replace formulas by marks, so the markdown rules cannot touch them."""
    out: list[str] = []
    rendered: list[str] = []
    pos = 0
    for m in iter_math(src, live):
        out += [src[pos:m.start], f"\x01{len(rendered)}\x02"]
        rendered.append(render_inline(m.tex))
        pos = m.end
    out.append(src[pos:])
    return "".join(out), rendered


# -- rich backend ---------------------------------------------------------------


def _inline_rule(state, silent: bool) -> bool:
    if state.src[state.pos] not in "\\$":
        return False
    m = match_math(state.src[:state.posMax], state.pos, state.env.get("live"))
    if m is None:
        return False
    if not silent:
        token = state.push("math_inline", "math", 0)
        token.content = render_inline(m.tex)
        if m.display:
            tex, end = _with_punct(state.src, m)
            token.meta = {"display": tex, "punct": end != m.end}
    state.pos = m.end
    return True


def _block_rule(state, start: int, end: int, silent: bool) -> bool:
    pos = state.bMarks[start] + state.tShift[start]
    if state.src[pos:pos + 1] not in ("\\", "$"):
        return False
    stop = start + 1
    while stop < end and (state.isEmpty(stop) or state.sCount[stop] >= state.blkIndent):
        stop += 1
    src = state.getLines(start, stop, state.sCount[start], False)
    m = match_math(src, 0, state.env.get("live"))
    if m is None or not m.display:
        return False
    tex, at = _with_punct(src, m)
    if src[at:].partition("\n")[0].strip():
        return False                    # text follows: _split_paragraphs has it
    if silent:
        return True
    token = state.push("math_block", "", 0)
    token.content = tex
    state.line = start + src.count("\n", 0, at) + 1
    token.map = [start, state.line]
    return True


def _split_paragraphs(state) -> None:
    """Give a display formula in the middle of a paragraph its own block."""
    from markdown_it.token import Token

    out: list = []
    for token in state.tokens:
        if token.type == "fence" and token.info.strip() == "math":
            tex = token.content
            token = Token("math_block", "", 0,
                          content=trim_partial(tex) if state.env["live"] else tex)
        out.append(token)
        if token.type != "paragraph_close":
            continue
        opened, inline, closed = out[-3:]
        parts = _cut_children(inline.children or [])
        if len(parts) == 1:
            continue
        del out[-3:]
        for part in parts:
            if not isinstance(part, list):
                out.append(Token("math_block", "", 0, content=part.meta["display"]))
            elif any(c.type != "text" or c.content.strip() for c in part):
                out += [opened, Token("inline", "", 0, children=part), closed]
    state.tokens = out


def _cut_children(children: list) -> list:
    """Inline tokens as runs, cut at the display formulas between them."""
    parts: list = [[]]
    depth = 0
    for c in children:
        depth += c.nesting
        if c.type == "math_inline" and c.meta.get("display") and depth == 0:
            while parts[-1] and parts[-1][-1].type == "softbreak":
                parts[-1].pop()
            parts += [c, []]
            continue
        if len(parts) > 1 and not parts[-1]:
            if c.type == "softbreak":
                continue
            if c.type == "text":
                text = c.content
                if parts[-2].meta["punct"]:
                    text = _TRAILING_PUNCT_RE.sub("", text, count=1)
                c.content = text.lstrip()
                if not c.content:
                    continue
        parts[-1].append(c)
    return parts


@lru_cache(maxsize=1)
def _rich_classes():
    from markdown_it import MarkdownIt
    from rich.markdown import Markdown, MarkdownElement
    from rich.text import Text

    parser = MarkdownIt().enable("strikethrough").enable("table")
    parser.inline.ruler.before("escape", "math", _inline_rule)
    parser.block.ruler.before(
        "code", "math", _block_rule,
        {"alt": ["paragraph", "reference", "blockquote", "list"]})
    parser.core.ruler.after("inline", "math", _split_paragraphs)

    class MathBlock(MarkdownElement):
        def __init__(self, tex: str):
            self._tex = tex

        @classmethod
        def create(cls, markdown, token):
            return cls(token.content)

        def __rich_console__(self, console, options):
            lines = display_lines(self._tex, options.max_width)
            if lines:
                yield Text("\n".join(lines), style="markdown.math",
                           no_wrap=True, overflow="ignore")

    class MathMarkdown(Markdown):
        elements = {**Markdown.elements, "math_block": MathBlock}
        inlines = Markdown.inlines | {"math"}

    return parser, MathMarkdown


def _escape_table_bars(src: str) -> str:
    """A ``|`` inside a formula in a table row would end the cell."""
    lines = src.split("\n")
    for k, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        out, pos = [], 0
        for m in iter_math(line):
            body = line[m.start:m.end]
            for bar, name in ((r"\\\|", r"\\Vert"), (r"\|", r"\\vert")):
                body = re.sub(bar + r"(?=[A-Za-z])", name + " ", body)
                body = re.sub(bar, name, body)
            out += [line[pos:m.start], body]
            pos = m.end
        lines[k] = "".join(out) + line[pos:]
    return "\n".join(lines)


def rich_markdown(src: str, code_theme: str, live: bool = False):
    """``rich.markdown.Markdown`` of ``src``, with its math rendered."""
    parser, cls = _rich_classes()
    out = cls("", code_theme=code_theme)
    if "|" in src and not src.lstrip().startswith(("```", "~~~")):
        src = _escape_table_bars(src)
    out.markup = src
    out.parsed = parser.parse(src, {"live": live})
    return out
