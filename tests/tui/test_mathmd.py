#!/usr/bin/env python3
"""`gmlx.tui.mathmd`: finding math in markdown, in both render backends and
while a reply streams. CPU-only - injected write/size/clock."""
from __future__ import annotations

import re

import pytest

import gmlx.tui.render as rd
from gmlx.tui.mathmd import iter_math
from gmlx.tui.theme import resolve_theme

_THEME = resolve_theme("dark", depth=1 << 24)
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\]8;.*?\x1b\\")


@pytest.fixture(params=["lite", "rich"])
def mode(request):
    if request.param == "rich":
        pytest.importorskip("rich")
    return request.param


class _Size:
    columns = 60
    lines = 200


class _Screen:
    """The cursor moves and line clears that StreamRenderer writes."""

    def __init__(self):
        self.rows = [""]
        self.y = 0

    def write(self, s: str) -> None:
        for tok in re.findall(r"\x1b\[\d+A|\x1b\[2K|\n|\r|[^\x1b\n\r]+|\x1b\[[0-9;]*m"
                              r"|\x1b\]8;.*?\x1b\\", s):
            if tok == "\n":
                self.y += 1
                self.rows += [""] * (self.y + 1 - len(self.rows))
            elif tok == "\x1b[2K":
                self.rows[self.y] = ""
            elif tok.endswith("A") and tok.startswith("\x1b["):
                self.y -= int(tok[2:-1])
            elif tok[0] not in "\x1b\r":
                self.rows[self.y] += tok

    def text(self) -> str:
        return "\n".join(r.rstrip() for r in self.rows).strip("\n")


def _stream(mode: str, src: str, chunk: int, each=None) -> str:
    screen = _Screen()
    now = [0.0]

    def clock():
        now[0] += 1.0                   # every call is past the throttle window
        return now[0]

    r = rd.StreamRenderer(mode, _THEME, write=screen.write,
                          size_fn=lambda: _Size, clock=clock)
    for i in range(0, len(src), chunk):
        r.feed(src[i:i + chunk])
        if each:
            each(screen.text())
    r.finalize()
    return screen.text()


def _render(mode: str, src: str) -> str:
    return _stream(mode, src, len(src))


# -- what counts as math ---------------------------------------------------------


@pytest.mark.parametrize("src, found", [
    (r"a \(x\) b \[y\] c $z$ d $$w$$", ["x", "y", "z", "w"]),
    ("the $n$th and $x^2$s", ["n", "x^2"]),
    ("`$x$` and ``\\(y\\)`` stay code", []),
    ("it costs $5 or $10, or US$6", []),
    ("$HOME/$USER and $PATH", []),
    (r"a price of \$5 and \$6", []),
    (r"see \[1\], \[ \], \[note\]", []),
    (r"an aside \(see the notes\)", []),
    (r"\begin{align}a&=b\end{align}", [r"\begin{align}a&=b\end{align}"]),
    (r"\begin{document}x\end{document}", []),
    (r"row \\(x\\) escaped", []),
])
def test_iter_math(src, found):
    assert [m.tex for m in iter_math(src)] == found


# -- both backends ---------------------------------------------------------------


def test_reported_reply_renders(mode):
    out = _render(mode, (
        "Assuming \\(p\\le q\\): \\(\\;p\\le \\sqrt n<2^{1024}\\) and "
        "\\(\\;q=n/p\\ge \\sqrt n\\).\n\n"
        "\\[ \\varphi(n)=(p-1)(q-1)=n-(p+q)+1, \\]\n\nso **\\(p+q\\)** helps.\n"))
    assert " ".join(out.split()) == (
        "Assuming p ≤ q: p ≤ √n < 2¹⁰²⁴ and q = n/p ≥ √n. "
        "φ(n) = (p − 1)(q − 1) = n − (p + q) + 1, so p + q helps.")


def test_display_inside_a_paragraph_gets_its_own_lines(mode):
    out = _render(mode, "The root\n\\[\n\\frac{a}{b}\n\\].\nof \\(x\\).\n")
    assert out == "The root\n\n     a\n    ───.\n     b\n\nof x."


def test_display_keeps_blank_and_dashed_lines(mode):
    out = _render(mode, "$$\na\n\n- b\n\n= c\n$$\n\nafter\n")
    assert out == "    a − b = c\n\nafter"


def test_unclosed_display_does_not_swallow_the_reply(mode):
    src = "\\[ x = 1\n\nHere is a plain sentence of text.\n\n# Heading\n"
    out = _render(mode, src)
    assert "Here is a plain sentence of text." in out
    assert "Heading" in out


def test_code_fences_keep_tex_and_math_fences_render(mode):
    src = "```latex\n\\frac{a}{b}\n```\n\n```math\nx \\le y\n```\n"
    out = _render(mode, src)
    assert "\\frac{a}{b}" in out
    assert "x ≤ y" in out


def test_heading_quote_and_list_math(mode):
    out = _render(mode, "## The \\(n^2\\) bound\n\n> so $x_1$\n\n- take \\(\\alpha\\)\n")
    assert "The n² bound" in out
    assert "so x₁" in out
    assert "take α" in out


def test_rich_table_cell_with_bars():
    pytest.importorskip("rich")
    out = _render("rich", "| a | b |\n|---|---|\n| $|x|$ | \\(P(A|B)\\) |\n")
    row = next(ln for ln in out.split("\n") if "P(" in ln)
    assert row.split() == ["|x|", "P(A|B)"]


def test_lite_wrap_keeps_punctuation_with_its_word():
    lines = rd._render_lite("aaaa bbbb \\(x^2\\),\n", 12, _THEME)
    assert [_ANSI_RE.sub("", ln) for ln in lines] == ["aaaa bbbb", "x²,"]


# -- streaming -------------------------------------------------------------------

_REPLY = r"""We have \(p \le q\), and $E = mc^2$ too:
\[
\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt\pi}{2}
\]
- item $\frac{1}{2}$
- item

$$\begin{aligned}a &= b \\ &= c\end{aligned}$$

\begin{align}
x &= \begin{pmatrix}1 & 2\\\alpha & 4\end{pmatrix}
\end{align}

```math
\lim_{x \to 0} \frac{\sin x}{x}
```

### The \(O(n^2)\) case
"""


def test_streaming_never_shows_source_and_ends_like_one_shot(mode):
    def no_source(text):
        assert "\\" not in text and "$" not in text, text

    assert _stream(mode, _REPLY, 1, no_source) == _render(mode, _REPLY)
