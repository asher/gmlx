#!/usr/bin/env python3
"""`gmlx.tui.mathmd`: finding math in markdown, in both render backends and
while a reply streams. CPU-only - injected write/size/clock."""
from __future__ import annotations

import re

import pytest

import gmlx.tui.render as rd
from gmlx.tui.mathmd import DisplayTracker, find_closer, hold_back, iter_math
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


def _stream(mode: str, src: str, chunk: int, each=None, size=_Size) -> str:
    screen = _Screen()
    now = [0.0]

    def clock():
        now[0] += 1.0                   # every call is past the throttle window
        return now[0]

    r = rd.StreamRenderer(mode, _THEME, write=screen.write,
                          size_fn=lambda: size, clock=clock)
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
    (r"a \(x\) b \[y=1\] c $z$ d $$w$$", ["x", "y=1", "z", "w"]),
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
    ("\u51fd\u6570$f(x)$\u5728$[0,1]$\u4e0a", ["f(x)", "[0,1]"]),
    (r"3$\times$3 at 10$^\circ$C", [r"\times", r"^\circ"]),
    (r"\[ 42 \]", [" 42 "]),
    ("$y = mx + b$, $ax + by = c$", ["y = mx + b", "ax + by = c"]),
    (r"\(ABCD\) and \(AB, CD\)", ["ABCD", "AB, CD"]),
    (r"\(\begin{pmatrix}a\\b\end{pmatrix}\)", [r"\begin{pmatrix}a\\b\end{pmatrix}"]),
    ("$$\nmax(a, b)\n$$", ["\nmax(a, b)\n"]),
    ("so $$ABCD$$", ["ABCD"]),
    (r"see $\S 1$", [r"\S 1"]),
    (r"The answer is: \[ 42 \], or \[f(x)\]", [" 42 ", "f(x)"]),
    ("H$_2$O, \u6570$f(x)$(\u5b9a)", ["_2", "f(x)"]),
])
def test_iter_math(src, found):
    assert [m.tex for m in iter_math(src)] == found


def test_find_closer_stops_at_a_second_opener():
    # Unclosed openers would otherwise each scan to the end of the block.
    assert find_closer(r"a \( b \)", 0, r"\)", r"\(") == -2
    nested = r"\begin{cases}\end{cases}\end{cases}"
    assert find_closer(nested, 0, r"\end{cases}", r"\begin{cases}") == 24


def test_tracker_abandons_text_after_a_stray_end():
    tracker = DisplayTracker()
    tracker.feed("$$\n")
    tracker.feed("\\end{foo}\n")
    assert tracker.abandons("Cuisine: Italian\n")


@pytest.mark.parametrize("src, shown", [
    ("a\\", "a"), ("a\\be", "a"), ("a $$", "a "),
    ("a\\\\", "a\\\\"), ("a\\$", "a\\$"),
])
def test_hold_back_only_a_delimiter(src, shown):
    assert hold_back(src) == shown


@pytest.mark.parametrize("src", [
    "It is 100$, not 200$, or 5$/kg vs 6$/kg.",
    "Oil is US$/bbl and C$/t. Between $5 and 10$ more.",
    "Price range: $$-$$$ per person, up to $$$$, or $$-$$.",
    "$$ expands to the PID, and $! to the last. Use $$ in names.",
    "write $$HOME instead of $HOME, and $$(date)",
    "$$ is the PID (`echo $$`). The $1 capture (`$`) matters.",
    "- **Joe's** - $$\n- **Bern** - $$$$\n- **Katz** - $$\n",
    "| Joe's | $$ |\n| Katz | $$$ |\n| Bob | $$ |\n| a | $$ | b | $$ |",
    "${HOST}:${PORT} or ${FOO}/${BAR}, PATH=$PATH:$(pwd)/bin, list$a$b",
    "^foo$|^bar$",
    "regex ^[a-z]$|^[0-9]$",
    "- **Joe's** - $$\n- A - $$",
    "$$PATH$$",
    r"\[1\]",
    "$USER-$(date)",
    r"Use \( and \) inline, \[ or \] for display, and $$ to $$.",
    r"I work at \[Company/Org\] as \[Role?\] \[Smith & Co\] \[1, 2\] \[A\]",
    r"file\(s\), Program Files \(x86\), the regex \(\d+\)",
    r"Use \[ to open, \[^abc\] to match, and \(optional\) parts.",
    "\\[!NOTE\\]\nText",
])
def test_plain_text_is_not_math(src):
    assert list(iter_math(src)) == []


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


def test_display_opened_after_text_on_its_line(mode):
    out = _render(mode, "The formula is: $$\nx=1\n$$\nwhere x is one.\n")
    assert out == "The formula is:\n\n    x = 1\n\nwhere x is one."


def test_price_lines_keep_their_blocks(mode):
    out = _render(mode, "**Joe's**\n\nPrice: $$\n\nCuisine: Italian\n\n---\n\n"
                        "**Bob's**\n\n$$\n\nCuisine: Pies\n")
    lines = [ln for ln in out.split("\n") if ln]
    assert [ln for ln in lines if set(ln) - {"\u2500", "-"}] == [
        "Joe's", "Price: $$", "Cuisine: Italian", "Bob's", "$$", "Cuisine: Pies"]
    assert len(lines) == 7


def test_quoted_display_keeps_its_gutter(mode):
    out = _render(mode, "> so\n> $$\n> x = 1\n> $$\n")
    row = next(ln for ln in out.split("\n") if "x = 1" in ln)
    assert row[0] in "│▌" and row[1:].strip() == "x = 1"


def test_display_cases_with_a_plain_word_row(mode):
    out = _render(mode, "$$\nf = \\begin{cases}\n1, & x > 0 \\\\\n"
                        "0, & otherwise\n\\end{cases}\n$$\n")
    assert out == ("        ⎧ 1,  x > 0\n    f = ⎨\n"
                   "        ⎩ 0,  otherwise")


def test_display_keeps_blank_and_dashed_lines(mode):
    out = _render(mode, "$$\na\n\n- b\n\n= c\n$$\n\nafter\n")
    assert out == "    a − b = c\n\nafter"


def test_unclosed_display_does_not_swallow_the_reply(mode):
    out = _render(mode, "\\[ x = 1\n\nHere is a plain sentence.\n\nAnother one.\n")
    assert out.endswith("Here is a plain sentence.\n\nAnother one.")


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


@pytest.mark.parametrize("src", [
    "> | a | b |\n> |---|---|\n> | $|x|$ | $y$ |\n",
    "a | b\n---|---\n$|x|$ | $y$\n",
])
def test_rich_quoted_and_bare_table_bars(src):
    pytest.importorskip("rich")
    row = next(ln for ln in _render("rich", src).split("\n") if "x" in ln)
    assert row.strip("▌ ").split() == ["|x|", "y"]


def test_rich_table_bars_keep_their_meaning():
    pytest.importorskip("rich")
    out = _render("rich", "| a |\n|---|\n| $a\\\\|b$ |\n| $\\text{u | v}$ |\n"
                          "| $\\|x\\|$ |\n")
    assert [ln.strip() for ln in out.split("\n")][-3:] == ["a; |b", "u | v", "‖x‖"]
    out = _render("rich", "- ```\n  a | $|x|$\n  ---|---\n  ```\n")
    assert "a | $|x|$" in out


def test_rich_formula_past_its_quote_is_not_repeated():
    pytest.importorskip("rich")
    out = _render("rich", "- > $$\n> x\n> > 0\n> $$\n")
    assert out.count("x") == 1 and out.count("0") == 1


@pytest.mark.parametrize("src, want", [
    ("**foo**$$x=1$$**bar**\n", "foo\n\n    x = 1\n\nbar"),
    ("**foo $$x=1$$ bar**\n", "foo\n\n    x = 1\n\nbar"),
    ("**$$x=1$$**.\n", "    x = 1."),
    ("**$$x=1$$,**\n", "    x = 1,"),
    ("> **foo\n> $$x=1$$ bar**\n", "│ foo\n│     x = 1\n│ bar"),
    ("> **foo\n> bar $$x=1$$ baz\n> qux** end\n",
     "│ foo\n│ bar\n│     x = 1\n│ baz\n│ qux end"),
    ("> use `**` or\n> 2**3 $$x=1$$\n", "│ use ** or\n│ 2**3\n│     x = 1"),
    ("> a > $$x=1$$\n", "│ a >\n│     x = 1"),
    ("> text $$x = 1$$ more\n", "│ text\n│     x = 1\n│ more"),
    ("> > so\n> > $$\n> > x = 1\n> > $$\n", "│ │ so\n│ │     x = 1"),
    ("- $$x = 1$$\n", "•\n\n    x = 1"),
    ("- > $$\n  > x = 1\n  > $$\n", "•\n│     x = 1"),
])
def test_lite_markup_around_a_display_formula(src, want):
    assert _render("lite", src) == want


def test_quoted_formula_line_may_start_with_greater_than(mode):
    out = _render(mode, "> $$\n> x\n> > 0\n> $$\n")
    assert out.strip("│▌ ") == "x > 0"


def test_long_math_fence_keeps_an_inner_fence_line(mode):
    assert _render(mode, "````math\nx\n```\ny\n````\n").split() == ["x", "```", "y"]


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

$$
Attention(Q, K) = softmax(Q K)
$$

### The \(O(n^2)\) case
"""


def test_streaming_never_shows_source_and_ends_like_one_shot(mode):
    def no_source(text):
        assert "\\" not in text and "$" not in text, text

    assert _stream(mode, _REPLY, 1, no_source) == _render(mode, _REPLY)


def test_streaming_a_block_taller_than_the_terminal(mode):
    class Short(_Size):
        lines = 10

    src = "".join(f"- **Joe {k}** - $$\n  - take $x_{{{k}}}$ and $\\frac{{1}}{{{k}}}$\n"
                  for k in range(1, 15))
    rows = "".join(f"{k} & x = {k} \\\\\n" for k in range(100, 120))
    src += "\n$$\\begin{pmatrix}" + rows + "\\dfrac{1}{2} & y\\end{pmatrix}$$\n"
    assert _stream(mode, src, 3, size=Short) == _render(mode, src)
