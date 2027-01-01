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

from .mathtext import DISPLAY_ENVS, FUNCTION_NAMES, render_display, render_inline

INDENT = 4

_ENV_RE = re.compile(r"\\begin\{(\w+)(\*?)\}")
_FENCE_INFO_RE = re.compile(r"^\s*(?:`{3,}|~{3,})\s*math\s*$")
# Four plain words in a row: text, not a formula.
_PROSE_RE = re.compile(r"(?:(?<![\\A-Za-z])[A-Za-z]{2,}[,.;:]?\s+){3}[A-Za-z]{2,}")
_TEXT_ARG_RE = re.compile(r"\\[a-z]*(?:text|name|box|rm|tag)[a-z]*\*?\s*\{[^{}]*\}?")
# A plain word, and the signs that make a line with one math all the same.
_WORD_RE = re.compile(
    r"(?<![\\A-Za-z])[A-Za-z]{3,}|(?<!\S)(?!d[a-z]\b)[A-Za-z]{2}(?!\S)")
_MARK_RE = re.compile(r"\\[A-Za-z,;:!|{}\\]|[\^=+<>&]|(?<![A-Za-z]{2})_")
_CALL_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]'?\(")
_ENV_BODY_RE = re.compile(r"(?s)\\begin\{\w+\*?\}.*?(?:\\end\{\w+\*?\}|$)")
_REGEX_CLASS_RE = re.compile(
    r"(?<!\\)(?:\\\\)*\\(?:[dDwWsbB]|S(?!\s*\d))(?![A-Za-z])")
_NOT_MATH = frozenset(["", "and", "or", "to", "PATH", "HOME", "USER", "PID", "PWD",
                       "SHELL"])
# The end of a bold run right after a formula, with punctuation in or after it.
_BOLD_END_RE = re.compile(r"[ \t]*([.,;:])?\*\*(?:[ \t]*([.,;:])(?=\s|$))?")
_LIST_LINE_RE = re.compile(r"\n[ \t]*(?:[-*+]|\d+[.)])[ \t]")
_TABLE_RULE_RE = re.compile(
    r"[ \t>]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*")
_LITERAL_PAREN_RE = re.compile(
    r"\s*(?:[A-Za-z][a-z]+(?:[\s,]+[a-z]{2,})+[.\s]*|[a-z]{4,}|x86|x64)\s*")
_QUOTE_MARK_RE = re.compile(r"(?m)^[ \t]*(?:>[ \t]?)+")
# The containers before a formula that starts its line.
_QUOTE_TAIL_RE = re.compile(
    r"((?:^|\n)[ \t]*(?:[-*+]|\d+[.)])?)[ \t]*(?:>[ \t]*)+$")
_QUOTE_PREFIX_RE = re.compile(r"[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(?:>[ \t]*)+")
# An even run of backslashes before the last command is row separators.
_PARTIAL_TAIL_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)(?:\\(?:begin\{\w*\*?|[A-Za-z]*)|[\^_])$")
_PARTIAL_OPENER_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)\$*(?:\\(?:b|be|beg|begi|begin(?:\{\w*\*?)?)?)?$")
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
    return _PARTIAL_OPENER_RE.sub(r"\1", src, count=1)


def strip_quotes(tex: str, depth: int) -> str:
    """``tex`` without the ``>`` marks of the quote it is in. One more ``>`` is
    a greater-than sign."""
    return re.sub(rf"(?m)^[ \t]*(?:>[ \t]?){{1,{depth}}}", "", tex)


def _is_prose(tex: str) -> bool:
    return bool(_PROSE_RE.search(_TEXT_ARG_RE.sub(" ", tex)))


@lru_cache(maxsize=64)
def _closer_re(closer: str, opener: str) -> re.Pattern:
    nested = f"|({re.escape(opener)})" if opener else ""
    return re.compile(rf"({re.escape(closer)}){nested}|\\.", re.S)


def find_closer(s: str, i: int, closer: str, opener: str = "") -> int:
    """Index of ``closer`` at or after ``i``, not counting escaped ones, or -1.
    A second ``opener`` before it must be closed first, or gives -2 for the
    bracket forms, which cannot nest."""
    depth = 0
    for m in _closer_re(closer, opener).finditer(s, i):
        if m.lastindex == 1:
            if not depth:
                return m.start()
            depth -= 1
        elif m.lastindex == 2:
            if not opener.startswith("\\begin"):
                return -2
            depth += 1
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


def _is_formula_line(line: str, alone: bool = False) -> bool:
    """Whether a line could be inside a formula: words need a math sign.
    ``alone`` is math on its own lines, where ``ABCD`` and ``ab`` are names."""
    line = _TEXT_ARG_RE.sub(" \\\\,", line)
    return bool(_MARK_RE.search(line)) or all(
        w in FUNCTION_NAMES or (alone and (w.isupper() or len(w) == 2))
        for w in _WORD_RE.findall(line))


def _at_line_start(s: str, i: int) -> bool:
    return not s[s.rfind("\n", 0, i) + 1:i].strip(" \t>")


def _dollar_ok(s: str, end: int, tex: str) -> bool:
    """Pandoc's rules for ``$...$`` and more, so that prices, shell variables
    and regexes stay text."""
    if tex[0].isspace() or tex[-1].isspace() or "\n\n" in tex:
        return False
    after = s[end:end + 1]
    if (after and after in "{$") or tex[-1] == "(":
        return False
    if after.isascii() and after.isdigit():
        return bool(re.fullmatch(r"\\[A-Za-z]+", tex))      # 3$\times$3
    if tex.startswith("|^"):
        return False                    # the regex ^a$|^b$
    marked = "\\" in tex or "^" in tex or (tex[0] == "_" and len(tex) > 1)
    if len(tex) > 1 and not marked and after.isascii() and after.isalpha():
        return False
    if after == "(" and (tex[-1] in ":/=" or re.fullmatch(r"\w{2,}\W?", tex)):
        return False                    # $PATH:$(pwd)
    return bool(_MARK_RE.search(tex)) or not re.search(r"\s[A-Za-z]{2,}\s", tex)


def _dollar_opens(s: str, i: int) -> bool:
    """``100$`` and ``US$`` do not open math. ``3$\\times$3`` does."""
    before = s[i - 1:i]
    return before != "$" and (
        not (before.isascii() and before.isalnum()) or s[i + 1:i + 2] in ("\\", "^", "_"))


def _display_dollar_ok(s: str, i: int, tex: str, alone: bool) -> bool:
    """``$$`` is also a price range, a process id and a Makefile escape."""
    line = s[s.rfind("\n", 0, i) + 1:i]
    if line.strip(" \t>") and ("\n\n" in tex or _LIST_LINE_RE.search(tex)):
        return False
    if line.lstrip().startswith("|") and ("\n" in tex or " | " in tex):
        return False
    before = s[i - 1:i]
    if before.isascii() and before.isalnum() and not _MARK_RE.search(tex):
        return False
    if "**" in tex or re.search(r"(?<!\\)\$", _TEXT_ARG_RE.sub("", tex)):
        return False
    return _all_formula_lines(tex, alone)


def _all_formula_lines(tex: str, alone: bool) -> bool:
    tex = _ENV_BODY_RE.sub(r"\\,", _QUOTE_MARK_RE.sub("", tex))
    return all(_is_formula_line(line, alone) for line in tex.split("\n"))


def _bracket_ok(tex: str, alone: bool) -> bool:
    """``\\[1\\]`` and ``\\[note\\]`` are escaped brackets. A formula has a math
    sign, has spaces inside its brackets, or stands alone on its lines.
    ``\\[^a\\]`` is a regex."""
    if re.match(r"!|\^[^{\\]", tex) or re.fullmatch(r"\d+|[xX]", tex):
        return False
    if _MARK_RE.search(tex.replace("&", " ")) or _CALL_RE.search(tex):
        return True
    padded = tex[0].isspace() and tex[-1].isspace()
    return (alone or padded) and _all_formula_lines(tex, True)


def match_math(s: str, i: int, live: bool = False) -> Math | None:
    """The formula that starts at ``s[i]``, or None when it is plain text."""
    found = _opener(s, i)
    if found is None:
        return None
    opener, closer, display = found
    if opener == "$" and not _dollar_opens(s, i):
        return None
    if opener == "$$" and "$" in (s[i - 1:i], s[i + 2:i + 3]):
        return None                     # a run of three or more
    env = opener.startswith("\\begin")
    body = i + len(opener)
    at = find_closer(s, body, closer, "" if opener[0] == "$" else opener)
    if at == -2:
        return None                     # the closer belongs to a later opener
    while opener == "$$" and at >= 0 and s.startswith("$", at + 2):
        run = len(s) - at - len(s[at:].lstrip("$"))
        at = find_closer(s, at + run, closer)
    if at < 0:
        return _match_open(s, i, body, opener, live)
    tex, end = s[body:at], at + len(closer)
    if tex.strip() in _NOT_MATH or _REGEX_CLASS_RE.search(tex):
        return None
    if opener == "$$" and not re.search(r"[^\W_]|\\", tex):
        return None                     # the price range $$-$$
    if opener[0] == "$" and ("`" in tex or _is_prose(tex)):
        return None
    if opener == "$" and not _dollar_ok(s, end, tex):
        return None
    alone = (_at_line_start(s, i) or tex[0] == "\n") and not s[end:].partition(
        "\n")[0].strip(" \t.,;")
    tight = not (tex[0].isspace() or tex[-1].isspace())
    if opener == "$$" and not _display_dollar_ok(s, i, tex, alone or tight):
        return None
    if opener == "\\[" and not _bracket_ok(tex, alone):
        return None
    if opener == "\\(" and (_LITERAL_PAREN_RE.fullmatch(tex) or (
            s[i - 1:i].isalpha() and s[i - 1:i].isascii() and tex.isalpha())):
        return None                     # file\(s\), \(see below\)
    return Math(i, end, s[i:end] if env else tex, display)


def _match_open(s: str, i: int, body: int, opener: str, live: bool) -> Math | None:
    """A formula with no closer: still streaming, or cut off."""
    tex = s[body:]
    display = opener not in ("$", "\\(")
    if opener == "$":
        if not live or not _LIVE_DOLLAR_RE.match(tex):
            return None
    elif not display and not live:
        return None
    if opener[0] == "$" and "`" in tex or _is_prose(tex):
        return None
    known = tex
    if live and (opener == "\\[" or _at_line_start(s, i) and (
            "\n" in tex or not tex[:1].isspace())):
        known = tex.rpartition("\n")[0]  # the last line may still get its sign
    if opener == "$$" and not _display_dollar_ok(s, i, known, True):
        return None
    if display and not _all_formula_lines(known, True):
        return None
    if display and not live and not _MARK_RE.search(tex):
        return None
    if opener == "$$" and not live and not _at_line_start(s, i):
        return None
    tex = s[i:] if opener.startswith("\\begin") else tex
    return Math(i, len(s), trim_partial(tex), display)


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
                i += 2 if c == "\\" else len(s) - i - len(s[i:].lstrip("$"))
        else:
            i += 1


# -- block segmentation ---------------------------------------------------------


class DisplayTracker:
    """Whether a line-oriented reader is inside a display formula, so that a
    blank line or a ``-`` in one does not end the block."""

    def __init__(self):
        self._closer: str | None = None
        self._inline = False            # text comes before the opener
        self._blank = False             # a blank line since the opener
        self._envs = 0                  # environments open inside the formula

    @property
    def open(self) -> bool:
        return self._closer is not None

    def abandons(self, line: str) -> bool:
        """Whether ``line`` shows that the open formula was never one."""
        if self._closer == "$$" and self._inline and not line.strip():
            return True
        if self._blank:
            return not _is_formula_line(line)
        return self._closer == "$$" and not self._envs \
            and not _is_formula_line(line, not self._inline)

    def feed(self, line: str) -> None:
        self._blank |= not line.strip()
        i = 0
        if self._closer is not None:
            at = find_closer(line, 0, self._closer)
            self._envs = max(
                0, self._envs + line.count("\\begin{") - line.count("\\end{"))
            if at < 0:
                return
            i = at + len(self._closer)
        self.reset()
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
            run = len(line) - i - len(line[i:].lstrip("$"))
            if display and (opener != "$$" or (edge and run == 2)):
                self._closer = closer
                self._inline = bool(line[:i].strip(" \t>"))
                self._envs = max(
                    0, line.count("\\begin{", i + 2) - line.count("\\end{", i))
                return
            i += max(run, len(opener))

    def reset(self) -> None:
        self._closer, self._inline, self._blank, self._envs = None, False, False, 0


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
    """Markdown text, or a display formula inside ``quoted`` blockquotes."""

    text: str
    math: bool = False
    quoted: int = 0


def _with_punct(s: str, m: Math) -> tuple[str, int]:
    """The formula with a comma or period that follows its closer."""
    p = _TRAILING_PUNCT_RE.match(s, m.end)
    return (m.tex.rstrip() + p.group(1), p.end()) if p else (m.tex, m.end)


def bold_is_open(text: str) -> bool:
    """Whether a ``**`` in ``text`` has no partner there."""
    return re.sub(r"`[^`]*`", "", text).count("**") % 2 == 1


def close_bold(text: str) -> str:
    """``text`` with its open bold run ended, or removed when it is empty."""
    text = text.rstrip()
    return text[:-2] if text.endswith("**") else text + "**"


def split_display(src: str, live: bool = False) -> list[Segment]:
    """Cut a block at its display formulas."""
    out: list[Segment] = []
    pos = 0
    again = ""                          # markup that the text after repeats
    for m in iter_math(src, live):
        line = src[src.rfind("\n", 0, m.start) + 1:m.start]
        if not m.display or m.start < pos \
                or line.lstrip(" \t>").startswith(("|", "#")):
            continue
        marks = _QUOTE_PREFIX_RE.match(line)
        quoted = marks.group().count(">") if marks else 0
        head = again + src[pos:m.start].rstrip(" \t")
        if quoted:
            head = _QUOTE_TAIL_RE.sub(r"\1", head)
        tex, pos = _with_punct(src, m)
        again = ""
        if bold_is_open(head) and "**" in src[m.end:].partition("\n\n")[0]:
            # A bold run spans the formula: close it before, reopen it after.
            head = close_bold(head)
            p = _BOLD_END_RE.match(src, m.end)
            if p:
                tex = m.tex.rstrip() + (p.group(1) or p.group(2) or "")
                pos = p.end()
            else:
                again = "**"
        if quoted:
            tex = strip_quotes(tex, quoted)
        if head.strip():
            # A lone list marker needs its space to stay one.
            out.append(Segment(head.rstrip("\n") + " "))
        out.append(Segment(tex, True, quoted))
        rest = re.compile(r"[ \t]*\n?").match(src, pos)
        pos = rest.end() if rest else pos
        if quoted and src[pos - 1] != "\n":
            again = "> " * quoted + again
    if src[pos:].strip() or not out:
        out.append(Segment(again + src[pos:]))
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
    m = match_math(state.src[:state.posMax], state.pos, state.env["open"])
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
    # Only a scan from the top can tell an opening `$$` from a closing one.
    m = state.env["display"].get(state.bMarks[start] + state.tShift[start])
    if m is None:
        return False
    tex, at = _with_punct(state.src, m)
    if state.src[at:].partition("\n")[0].strip():
        return False                    # text follows: _split_paragraphs has it
    last = start + state.src[m.start:at].rstrip().count("\n") + 1
    if last > end:
        return False                    # it runs on past this quote or list
    if silent:
        return True
    token = state.push("math_block", "", 0)
    line = state.src[state.src.rfind("\n", 0, m.start) + 1:m.start]
    token.content = strip_quotes(tex, line.count(">")) if ">" in line else tex
    state.line = last
    token.map = [start, state.line]
    return True


def _parse_inline(state) -> None:
    """markdown-it's inline pass. Only the last run of text in a live block
    can hold a formula that is still arriving."""
    for token in state.tokens:
        token.content = token.content.replace(_BAR, "|")
    runs = [t for t in state.tokens if t.type == "inline"]
    for token in runs:
        state.env["open"] = state.env["live"] and token is runs[-1]
        state.md.inline.parse(token.content, state.md, state.env, token.children)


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
    parser.core.ruler.at("inline", _parse_inline)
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


# Stands for a ``|`` inside a formula in a table row, where a real one would end
# the cell. A control character never reaches the renderer.
_BAR = "\x03"


def _hide_table_bars(src: str) -> str:
    lines = src.split("\n")
    in_table = False
    for k, line in enumerate(lines):
        if "|" in line and _TABLE_RULE_RE.fullmatch(line):
            in_table = True
            if k:
                lines[k - 1] = _hide_bars(lines[k - 1])
        elif not line.strip(" \t>"):
            in_table = False
        elif in_table:
            lines[k] = _hide_bars(line)
    return "\n".join(lines)


def _hide_bars(line: str) -> str:
    out, pos = [], 0
    for m in iter_math(line):
        out += [line[pos:m.start], line[m.start:m.end].replace("|", _BAR)]
        pos = m.end
    return "".join(out) + line[pos:]


def rich_markdown(src: str, code_theme: str, live: bool = False):
    """``rich.markdown.Markdown`` of ``src``, with its math rendered."""
    parser, cls = _rich_classes()
    out = cls("", code_theme=code_theme)
    if "|" in src and not src.lstrip().startswith(("```", "~~~")):
        src = _hide_table_bars(src)
    out.markup = src
    display = {m.start: m for m in iter_math(src, live) if m.display}
    out.parsed = parser.parse(src, {"live": live, "display": display})
    return out
