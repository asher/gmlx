"""Per-block streaming markdown rendering for the chat TUI.

The answer channel streams token-by-token; markdown structure only settles at
block boundaries. ``StreamRenderer`` therefore segments the stream into
top-level blocks (``BlockBuffer``), live-repaints only the in-progress block in
place (throttled), and prints each completed block's final render permanently -
native scrollback is preserved (no alternate screen, no full-screen app).

Three modes behind one interface:
  plain - raw pass-through (non-TTY / NO_COLOR fallback),
  lite  - hand-rolled ANSI markdown (zero deps),
  rich  - per-block ``rich.Markdown`` (tables, syntax highlighting; optional dep).

``lite`` and ``rich`` also render TeX math, through ``mathmd``.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import time

from . import mathmd
from .mathtext import text_width as _visible_width
from .theme import Theme, resolve_theme

_rich_ok: bool | None = None


def rich_available() -> bool:
    global _rich_ok
    if _rich_ok is None:
        try:
            import rich.markdown  # noqa: F401

            _rich_ok = True
        except ImportError:
            _rich_ok = False
    return _rich_ok


def resolve_render_mode(
    requested: str | None, *, tty: bool, color: bool
) -> tuple[str, str | None]:
    """Pick the effective mode; returns ``(mode, note)`` with a user-facing
    note when the request was downgraded."""
    req = requested or "auto"
    if req == "auto":
        if tty and color and rich_available():
            return "rich", None
        if tty and color:
            return "lite", None
        return "plain", None
    if req == "plain":
        return "plain", None
    if not (tty and color):
        return "plain", f"render={req} needs a color terminal; using plain"
    if req == "rich" and not rich_available():
        from gmlx.commands.extras import install_hint
        return "lite", f"rich not installed ({install_hint('chat')}); using lite"
    return req, None


# -- block segmentation --------------------------------------------------------

_FENCE_RE = re.compile(r"^(\s{0,3})(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^ {0,3}#{1,6}\s")
_HR_RE = re.compile(r"^ {0,3}((-\s*){3,}|(\*\s*){3,}|(_\s*){3,})$")


class BlockBuffer:
    """Incremental top-level markdown block segmentation (line-oriented).

    ``feed`` returns the sources of newly COMPLETED blocks; ``current`` is the
    in-progress block including the partial last line (for live painting);
    ``flush`` returns the unfinished tail at end-of-reply.
    """

    def __init__(self):
        self._lines: list[str] = []  # complete lines of the current block
        self._partial = ""           # text after the last newline
        self._fence: str | None = None  # opening fence marker inside a fence
        self._math = mathmd.DisplayTracker()
        self._tracking = True

    @property
    def current(self) -> str:
        return "".join(self._lines) + self._partial

    def feed(self, text: str) -> list[str]:
        done: list[str] = []
        self._partial += text
        while "\n" in self._partial:
            line, self._partial = self._partial.split("\n", 1)
            self._line(line + "\n", done)
        return done

    def flush(self) -> str:
        src = self.current
        self._lines, self._partial, self._fence = [], "", None
        self._math.reset()
        return src

    # one complete line
    def _line(self, line: str, done: list[str]) -> None:
        stripped = line.strip()
        if self._fence is not None:
            self._lines.append(line)
            if stripped.startswith(self._fence) and stripped == stripped[0] * len(
                stripped
            ):
                self._complete(done)  # closing fence
            return
        m = _FENCE_RE.match(line.rstrip("\n"))
        if m:
            if self._lines:  # fence interrupts a paragraph/list
                self._complete(done)
            self._fence = m.group(2)
            self._lines.append(line)
            return
        if self._math.open:
            if _HEADING_RE.match(line) or self._math.abandons(line):
                held, self._lines = self._lines, []
                self._math.reset()
                self._tracking = False
                for old in held:        # the blocks it held together
                    self._line(old, done)
                self._tracking = True
            else:
                self._lines.append(line)
                self._math.feed(line)
                return
        if not stripped:
            if self._lines:
                self._complete(done)
            return  # collapse extra blank lines
        if _HEADING_RE.match(line) or _HR_RE.match(stripped):
            if self._lines:
                self._complete(done)
            self._lines.append(line)
            self._complete(done)  # single-line block
            return
        self._lines.append(line)
        if self._tracking:
            self._math.feed(line)

    def _complete(self, done: list[str]) -> None:
        if self._lines:
            done.append("".join(self._lines))
        self._lines = []
        self._fence = None
        self._math.reset()


# -- lite renderer --------------------------------------------------------------

_INLINE_RE = re.compile(
    r"(?P<code>`+)(?P<code_t>.+?)(?P=code)"
    r"|\*\*(?P<bold>[^*]+)\*\*"
    r"|__(?P<bold2>[^_]+)__"
    r"|\*(?P<ital>[^*\s][^*]*)\*"
    r"|(?<![\w`])_(?P<ital2>[^_\s][^_]*)_(?![\w`])"
    r"|\[(?P<lt>[^\]]+)\]\((?P<lu>[^)\s]+)\)"
)

_BULLET_RE = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d{1,3}[.)])\s+(.*)$")
_QUOTE_RE = re.compile(r"^ {0,3}((?:>\s?)+)(.*)$")


def _inline_runs(
    text: str, theme: Theme, math: list[str] | None = None
) -> list[tuple[str, str]]:
    """Split a line into ``(text, sgr_prefix)`` runs by inline markdown.
    ``math`` holds the formulas behind the marks in ``text``."""
    runs: list[tuple[str, str]] = []
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            runs.append((text[pos : m.start()], ""))
        if m.group("code_t") is not None:
            runs.append((m.group("code_t"), theme.inline_code))
        elif m.group("bold") is not None or m.group("bold2") is not None:
            runs.append((m.group("bold") or m.group("bold2"), theme.bold))
        elif m.group("ital") is not None or m.group("ital2") is not None:
            runs.append((m.group("ital") or m.group("ital2"), theme.italic))
        elif m.group("lt") is not None:
            runs.append((m.group("lt"), theme.link))
            runs.append((f" ({m.group('lu')})", theme.stat))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], ""))
    if not math:
        return runs
    out: list[tuple[str, str]] = []
    for piece, sgr in runs:
        for k, part in enumerate(mathmd.MARK_RE.split(piece)):
            if k % 2:
                out.append((math[int(part)], sgr + theme.math))
            elif part:
                out.append((part, sgr))
    return out


def _wrap_runs(
    runs: list[tuple[str, str]],
    width: int,
    theme: Theme,
    *,
    first_prefix: str = "",
    prefix: str = "",
    prefix_sgr: str = "",
) -> list[str]:
    """Greedy word-wrap styled runs to ``width`` display columns."""
    # A word is the styled pieces between two spaces: "**bold**," is one word.
    words: list[list[tuple[str, str]]] = []
    glue = False
    for text, sgr in runs:
        for piece in re.split(r"(\s+)", text):
            if not piece:
                continue
            if glue and not piece.isspace():
                words[-1].append((piece, sgr))
            else:
                words.append([(piece, sgr)])
            glue = not piece.isspace()

    lines: list[str] = []
    cur: list[str] = []
    cur_w = _visible_width(first_prefix)
    lead = first_prefix

    def emit():
        nonlocal cur, cur_w, lead
        painted = (
            f"{prefix_sgr}{lead}{theme.reset}" if prefix_sgr and lead else lead
        )
        lines.append(painted + "".join(cur))
        cur, cur_w, lead = [], _visible_width(prefix), prefix

    def push(word: str, sgr: str) -> None:
        nonlocal cur_w
        cur.append(f"{sgr}{word}{theme.reset}" if sgr else word)
        cur_w += _visible_width(word)

    for pieces in words:
        if pieces[0][0].isspace():
            if cur:
                cur.append(" ")
                cur_w += 1
            continue
        w = sum(_visible_width(word) for word, _ in pieces)
        if cur and cur_w + w > width:
            if cur[-1] == " ":
                cur.pop()
                cur_w -= 1
            emit()
        if cur_w + w > width:  # unbreakable overlong word (CJK, URLs): hard-split
            for word, sgr in pieces:
                piece = ""
                for ch in word:
                    if cur_w + _visible_width(piece + ch) > width:
                        push(piece, sgr)
                        emit()
                        piece = ""
                    piece += ch
                if piece:
                    push(piece, sgr)
            continue
        for word, sgr in pieces:
            push(word, sgr)
    if cur or not lines:
        if cur and cur[-1] == " ":
            cur.pop()
        emit()
    return lines


def _render_lite(
    src: str, width: int, theme: Theme, live: bool = False
) -> list[str]:
    raw_lines = src.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    if not raw_lines:
        return []

    m = _FENCE_RE.match(raw_lines[0])
    if m:
        if mathmd.is_math_fence(raw_lines[0]):
            tex = "\n".join(_fence_body(raw_lines))
            return _lite_math(mathmd.trim_partial(tex) if live else tex, width, theme)
        return _render_lite_fence(raw_lines, m.group(3).strip(), width, theme)

    first = raw_lines[0]
    if _HEADING_RE.match(first):
        level = len(first) - len(first.lstrip("#"))
        marked, math = mathmd.extract_inline(
            first.strip().lstrip("#").strip(), live)
        text = mathmd.MARK_RE.sub(lambda m: math[int(m.group(1))], marked)
        line = theme.paint("heading", text)
        if level <= 2:
            under = theme.paint("hr", "─" * min(width, max(4, _visible_width(text))))
            return [line, under]
        return [line]
    if _HR_RE.match(first.strip()):
        return [theme.paint("hr", "─" * max(4, width // 2))]

    out: list[str] = []
    quoted = 0
    for part in mathmd.split_display(src, live):
        if part.math and part.quoted:
            gutter = theme.paint("blockquote", "│ " * part.quoted)
            lines = [gutter + ln for ln in _lite_math(
                part.text, width - 2 * part.quoted, theme)]
        elif part.math:
            lines = _lite_math(part.text, width, theme)
        else:
            lines = _render_lite_text(part.text, width, theme, live)
        if out and lines and not (part.quoted or quoted):
            out.append("")
        out += lines
        quoted = part.quoted
    return out


def _lite_math(tex: str, width: int, theme: Theme) -> list[str]:
    return [theme.paint("math", ln) if ln else ""
            for ln in mathmd.display_lines(tex, width)]


def _bold_ends(lines: list[str]) -> bool:
    """Whether a bold run left open in a quote ends in its next lines."""
    for line in lines:
        q = _QUOTE_RE.match(line)
        if not q or not q.group(2).strip():
            return False
        if mathmd.bold_is_open(q.group(2)):
            return True
    return False


def _render_lite_text(
    src: str, width: int, theme: Theme, live: bool
) -> list[str]:
    src, math = mathmd.extract_inline(src, live)
    raw_lines = src.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    out: list[str] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            runs = _inline_runs(" ".join(para), theme, math)
            out.extend(_wrap_runs(runs, width, theme))
            para.clear()

    bold = False                        # a bold run goes on from the quote line above
    for n, line in enumerate(raw_lines):
        line = line.rstrip("\n")
        q = _QUOTE_RE.match(line)
        if q:
            flush_para()
            text = "**" * bold + q.group(2)
            bold = mathmd.bold_is_open(text) and _bold_ends(raw_lines[n + 1:])
            if bold:
                text = mathmd.close_bold(text)
            gutter = "│ " * q.group(1).count(">")
            out.extend(
                _wrap_runs(
                    _inline_runs(text, theme, math),
                    width,
                    theme,
                    first_prefix=gutter,
                    prefix=gutter,
                    prefix_sgr=theme.blockquote,
                )
            )
            continue
        b = _BULLET_RE.match(line)
        o = _ORDERED_RE.match(line)
        if b:
            flush_para()
            indent, _, rest = b.groups()
            marker = "• "
            pad = " " * len(indent)
            out.extend(
                _wrap_runs(
                    _inline_runs(rest, theme, math),
                    width,
                    theme,
                    first_prefix=f"{pad}{theme.paint('bullet', marker)}",
                    prefix=pad + "  ",
                )
            )
            continue
        if o:
            flush_para()
            indent, num, rest = o.groups()
            pad = " " * len(indent)
            out.extend(
                _wrap_runs(
                    _inline_runs(rest, theme, math),
                    width,
                    theme,
                    first_prefix=f"{pad}{theme.paint('bullet', num + ' ')}",
                    prefix=pad + " " * (len(num) + 1),
                )
            )
            continue
        if line.lstrip().startswith("|"):  # table rows: never reflow
            flush_para()
            out.extend(_wrap_runs(_inline_runs(line, theme, math), width, theme))
            continue
        para.append(line.strip())
    flush_para()
    return out


def _fence_body(raw_lines: list[str]) -> list[str]:
    """The lines inside a fence. One that still streams has no closing line."""
    body = raw_lines[1:]
    close = _FENCE_RE.match(body[-1]) if body else None
    return body[:-1] if close and not close.group(3).strip() else body


def _render_lite_fence(
    raw_lines: list[str], lang: str, width: int, theme: Theme
) -> list[str]:
    body = _fence_body(raw_lines)
    tag = f"─ {lang} " if lang else "─"
    head = "┌" + tag + "─" * max(0, width - 1 - _visible_width(tag))
    out = [theme.paint("code_border", head)]
    border = theme.paint("code_border", "│ ")
    for line in body:
        out.append(border + theme.paint("code_block", line.rstrip("\n")))
    out.append(theme.paint("code_border", "└" + "─" * (width - 1)))
    return out


# -- rich renderer ---------------------------------------------------------------


class _RichBackend:
    """Cached rich Console keyed on width; captures per-block renders."""

    def __init__(self, theme: Theme):
        self._theme = theme
        self._console = None
        self._width = None

    def render(self, src: str, width: int, live: bool = False) -> list[str]:
        from rich.console import Console

        if self._console is None or self._width != width:
            depth_ok = "truecolor" in os.environ.get("COLORTERM", "").lower()
            self._console = Console(
                width=width,
                force_terminal=True,
                color_system="truecolor" if depth_ok else "256",
                theme=self._theme.rich_theme(),
                highlight=False,
                emoji=False,
            )
            self._width = width
        with self._console.capture() as cap:
            self._console.print(
                mathmd.rich_markdown(src, self._theme.code_theme, live), end=""
            )
        lines = cap.get().split("\n")
        while lines and not lines[-1].strip():
            lines.pop()
        return [ln.rstrip() for ln in lines]


# -- streaming renderer -----------------------------------------------------------


def _term_size():
    return shutil.get_terminal_size(fallback=(80, 24))


# Model output is untrusted terminal input: strip ESC + C0 controls (keep
# \n and \t) so an emitted ANSI/OSC sequence cannot restyle, retitle, or
# clear the user's terminal through the renderer. Stripped ESCs leave their
# printable tail visible (e.g. "[31m"), which is the honest rendering.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _find_last(haystack: list[str], needle: list[str]) -> int:
    """Last index where ``needle`` appears as a contiguous run in
    ``haystack``; -1 when absent or empty."""
    if not needle or len(needle) > len(haystack):
        return -1
    for i in range(len(haystack) - len(needle), -1, -1):
        if haystack[i : i + len(needle)] == needle:
            return i
    return -1


class StreamRenderer:
    """Answer-channel sink: repaint the current block in place, print completed
    blocks permanently. Plain mode passes text straight through.

    Repaints are diff-aware: the painted live region is tracked line-by-line
    and only rows that changed since the last paint are rewritten (a token
    append usually costs one row, not a screenful), so a fast stream through
    a slow transport (tmux, ssh, a recorder) does not backpressure the reader
    loop. The paint interval also adapts to measured paint cost, so an
    expensive backend (rich re-renders the whole block) degrades to fewer,
    larger updates instead of falling behind the stream."""

    def __init__(
        self,
        mode: str,
        theme: Theme | None = None,
        *,
        write=None,
        size_fn=None,
        clock=None,
        min_repaint_s: float = 0.04,
        max_repaint_s: float = 0.25,
    ):
        self.mode = mode
        self.theme = theme or resolve_theme(color=(mode != "plain"))
        self._w = write or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        self._size = size_fn or _term_size
        self._clock = clock or time.monotonic
        self._min_repaint = min_repaint_s
        self._max_repaint = max_repaint_s
        self._interval = min_repaint_s
        self._buf = BlockBuffer()
        self._screen: list[str] = []  # painted rows of the live region (for diff)
        self._painted = 0          # terminal lines the live block occupies
        self._committed = 0        # rendered lines of the live block already
        #                            scroll-committed: a block taller than the
        #                            viewport emits its top permanently (it
        #                            scrolls off rendered) and live-paints only
        #                            the last screenful
        self._frozen = False       # resized mid-block: appends raw to block end
        self._raw_emitted = 0      # chars of the current block already raw-written
        self._src_skip = 0         # fence body source lines dropped from live
        #                            renders: once a fence block scrolls far
        #                            past the viewport, its committed body
        #                            lines are immutable, so re-rendering them
        #                            every paint only burns time (rich re-parse
        #                            is O(block)); the live render input stays
        #                            viewport-sized instead
        self._last_paint = 0.0
        self._width = None
        self._status = None        # live one-line ticker under the block
        self._backend = _RichBackend(self.theme) if mode == "rich" else None

    # -- public ------------------------------------------------------------------

    def feed(self, text: str) -> None:
        if not text:
            return
        text = _CONTROL_CHARS.sub("", text)
        if self.mode == "plain":
            self._w(text)
            return
        for src in self._buf.feed(text):
            self._finish_block(src)
        self._paint_live()

    def set_status(self, text: str | None) -> None:
        """Live one-line ticker under the streaming block (e.g. a tok/s
        readout). It lives on the cursor's resting line below the painted
        region, so it needs no diff or commit bookkeeping; block boundaries
        and finalize clear it. Ignored in plain mode, while frozen, and
        before the first paint of a block (no resting line yet)."""
        self._status = text
        if self.mode == "plain" or self._frozen or not self._painted:
            return
        self._paint_status()

    def finalize(self) -> None:
        """End of reply: last unthrottled paint of the tail; cursor ends on a
        fresh line below the rendered output."""
        if self.mode == "plain":
            return
        tail = self._buf.flush()
        if self._frozen:
            self._w(tail[self._raw_emitted :])
            if tail and not tail.endswith("\n"):
                self._w("\n")
            self._reset_block()
            return
        if tail.strip():
            self._repaint(self._render(self._trimmed(tail))[self._committed :])
        if self._status:
            self._w("\x1b[2K")
            self._status = None
        self._painted = 0
        self._committed = 0
        self._src_skip = 0
        self._screen = []

    # -- internals ----------------------------------------------------------------

    def _render(self, src: str, live: bool = False) -> list[str]:
        width = max(20, self._size().columns - 1)
        if live and self._buf._fence is None:
            src = mathmd.hold_back(src)
        if self._backend is not None:
            return self._backend.render(src, width, live)
        return _render_lite(src, width, self.theme, live)

    def _trimmed(self, src: str) -> str:
        """Apply the live trim to a full block source: opening fence line plus
        the untrimmed body tail. Identity when no trim is active."""
        if not self._src_skip:
            return src
        lines = src.splitlines(keepends=True)
        return lines[0] + "".join(lines[1 + self._src_skip :])

    def _paint_source(self, budget: int) -> list[str]:
        """Render the live block for painting. A fence block far taller than
        the viewport gets its committed body dropped from the render input so
        per-paint cost stays viewport-sized: the rebase relocates
        ``_committed`` by finding the currently painted rows inside the
        trimmed render, and skips the trim entirely on any mismatch (always
        correct, only slower)."""
        buf = self._buf
        body = len(buf._lines) - 1
        if (
            buf._fence is not None
            and len(self._screen) > 4
            and body - self._src_skip > 2 * budget + 16
            and not mathmd.is_math_fence(buf._lines[0])
        ):
            new_skip = body - (budget + 16)
            candidate = (
                buf._lines[0]
                + "".join(buf._lines[1 + new_skip :])
                + buf._partial
            )
            rendered = self._render(candidate, live=True)
            i = _find_last(rendered, self._screen[:-1])
            if i >= 0:
                self._src_skip = new_skip
                self._committed = i
                return rendered
        return self._render(self._trimmed(buf.current), live=True)

    def _finish_block(self, src: str) -> None:
        if self._frozen:
            self._w(src[self._raw_emitted :])
            self._w("\n")  # block separator
            self._reset_block()
            return
        if src.strip():
            self._repaint(self._render(self._trimmed(src))[self._committed :])
            self._w("\x1b[2K\n" if self._status else "\n")
        self._painted = 0
        self._raw_emitted = 0
        self._committed = 0
        self._src_skip = 0
        self._screen = []

    def _paint_live(self) -> None:
        cur = self._buf.current
        if self._frozen:
            self._w(cur[self._raw_emitted :])
            self._raw_emitted = len(cur)
            return
        if not cur.strip():
            return
        now = self._clock()
        if now - self._last_paint < self._interval:
            return
        self._last_paint = now
        size = self._size()
        width = max(20, size.columns - 1)
        if self._width is not None and width != self._width and self._painted:
            self._freeze(cur)
            return
        self._width = width
        budget = max(4, size.lines - 2)
        lines = self._paint_source(budget)[self._committed :]
        if len(lines) >= budget:
            # Taller than the viewport: rows above the screen edge cannot be
            # repainted in place. Commit everything but the last screenful
            # permanently - it scrolls into scrollback fully rendered - and
            # keep only the tail live. Rendered prefixes are append-stable
            # for fences, paragraphs and lists (greedy wrap), so committed
            # lines never need rewriting.
            slide = len(lines) - (budget - 1)
            self._committed += slide
            self._repaint(lines[slide:], slide=slide)
        else:
            self._repaint(lines)
        if self._status:
            self._paint_status()
        # Adapt the paint cadence to what a paint actually costs (render +
        # write, which blocks when the transport is saturated): painting may
        # use about a third of wall time, between the min and max. Non-paint
        # work per chunk is sub-millisecond, so this cannot starve the reader
        # loop. The interval runs from paint END, so a slow paint never eats
        # the following quiet period.
        end = self._clock()
        self._interval = min(
            self._max_repaint, max(self._min_repaint, (end - now) * 3.0)
        )
        self._last_paint = end

    def _repaint(self, lines: list[str], slide: int = 0) -> None:
        """Bring the painted live region to ``lines``, rewriting only rows
        that differ from what is on screen. ``slide`` is how many top rows of
        the previous region were scroll-committed by this paint; they stay on
        screen as-is and drop out of the diff."""
        keep = self._screen[slide:] if slide else self._screen
        lim = min(len(keep), len(lines))
        d = 0
        while d < lim and keep[d] == lines[d]:
            d += 1
        out = []
        up = len(keep) - d
        if up > 0:
            out.append(f"\x1b[{up}A")
        for ln in lines[d:]:
            out.append("\x1b[2K" + ln + "\n")
        extra = len(keep) - len(lines)
        if extra > 0:
            # A shrink vacates rows below the new region; the ticker's old
            # resting line sits one row past the vacated span, so clear it
            # too while we are down there.
            span = extra + (1 if self._status else 0)
            out.append("\x1b[2K\n" * span)
            out.append(f"\x1b[{span}A")
        if out:
            self._w("".join(out))
        self._screen = list(lines)
        self._painted = len(lines)

    def _freeze(self, cur: str) -> None:
        """Resized mid-block: the painted region's geometry no longer matches
        the screen, so swap it for the raw source and append-only to the end
        of this block. With part of the block already scroll-committed the
        painted tail just stays as-is (stale width) and the stream continues
        raw below it."""
        if self._status:
            self._w("\x1b[2K")
            self._status = None
        if self._committed:
            self._w("\n")
        else:
            head, _, partial = cur.rpartition("\n")
            self._repaint(head.split("\n") if head else [])
            if partial:
                self._w(partial)  # stays open; later appends continue the line
        self._frozen = True
        self._raw_emitted = len(cur)
        self._painted = 0
        self._screen = []

    def _paint_status(self) -> None:
        sgr = getattr(self.theme, "stat", "")
        text = self._status or ""
        painted = f"{sgr}{text}{self.theme.reset}" if sgr and text else text
        self._w("\x1b[2K" + painted + "\r")

    def _reset_block(self) -> None:
        self._frozen = False
        self._raw_emitted = 0
        self._painted = 0
        self._committed = 0
        self._screen = []
        self._status = None
        self._width = None
