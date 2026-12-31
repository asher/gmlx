#!/usr/bin/env python3
"""`gmlx.tui.mathtext`: TeX math on one line and in two dimensions. CPU-only."""
from __future__ import annotations

import random

import pytest

from gmlx.tui.mathtext import render_display, render_inline, text_width


@pytest.mark.parametrize("tex, want", [
    (r"p\le q", "p ≤ q"),
    (r"\;p\le \sqrt n<2^{1024}", "p ≤ √n < 2¹⁰²⁴"),
    (r"\varphi(n)/\lambda(n)", "φ(n)/λ(n)"),
    (r"x=-1, |x|+|-y|", "x = −1, |x| + |−y|"),
    (r"e^{-x^2}dx", "e^(−x²) dx"),
    (r"e^{i\pi}+1=0", "e^(iπ) + 1 = 0"),
    (r"\theta_{\text{new}}x", "θ_new x"),
    (r"a_{i,j}^\top", "aᵢ,ⱼᵀ"),
    (r"\frac{\partial f}{\partial x}", "∂f/∂x"),
    (r"\frac{a+b}{2a}", "(a + b)/(2a)"),
    (r"\frac{\sin x}{x}", "(sin x)/x"),
    (r"\frac{1/2}{3}", "(1/2)/3"),
    (r"\frac{1}{(x-1)(x+1)}", "1/((x − 1)(x + 1))"),
    (r"\frac{1}{n(n+1)}+\frac{1}{f(x)}", "1/(n(n + 1)) + 1/f(x)"),
    (r"a/\frac{b}{c}, \frac{a}{b}^2", "a/(b/c), (a/b)²"),
    (r"x^{2\frac{1}{3}}", "x^(2 1/3)"),
    (r"2\sqrt[5]{x}", "2 ⁵√x"),
    (r"e^{Cx}", "e^(Cx)"),
    (r"\overbrace{1+1}^{n}", "1 + 1 (n)"),
    (r"\begin{aligned}e&=f&g&=h\end{aligned}", "e = f  g = h"),
    (r"\ket{0}, \norm{x}_2, \R", "|0⟩, ‖x‖₂, ℝ"),
    (r"\frac12", "1/2"),
    (r"\sum_{i=1}^{n} x_i^2", "∑ᵢ₌₁ⁿ xᵢ²"),
    (r"\lim_{x\to 0} f(x)", "lim_(x→0) f(x)"),
    (r"2\sin x\cos y", "2 sin x cos y"),
    (r"\mathbb{R}^n, \mathcal{O}(n\log n)", "ℝⁿ, 𝒪(n log n)"),
    (r"10{,}000 + 1,000", "10,000 + 1,000"),
    (r"x \not= y \notin S", "x ≠ y ∉ S"),
    (r"a\equiv b\pmod{n}", "a ≡ b (mod n)"),
    (r"\begin{pmatrix}a&b\\c&d\end{pmatrix}", "(a b; c d)"),
    (r"\hat{x}, \overline{AB}", "x\u0302, A\u0305B\u0305"),
    (r"\ce{2H2 + O2 -> 2H2O}", "2H₂ + O₂ → 2H₂O"),
    (r"\foo{x}+1", r"\foo{x} + 1"),
])
def test_inline(tex, want):
    assert render_inline(tex) == want


def _show(tex: str, width: int = 70) -> str:
    return "\n" + "\n".join(render_display(tex, width)) + "\n"


def test_display_fraction_and_root():
    assert _show(r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}") == """
     −b ± √(b² − 4ac)
x = ──────────────────
            2a
"""


def test_display_limits_go_above_and_below():
    assert _show(r"\sum_{i=1}^{n} i^2=\frac{n(n+1)}{2}") == """
 n        n(n + 1)
 ∑  i² = ──────────
i=1          2
"""


def test_display_integral_and_raised_script():
    assert _show(r"\int_0^\infty e^{-x^2}\,dx") == """
⌠∞  −x²
⎮  e    dx
⌡0
"""


def test_display_delimiters_grow_with_their_body():
    want = """
⎛ a ⎞²
⎜───⎟
⎝ b ⎠
"""
    assert _show(r"\left(\frac{a}{b}\right)^2") == want
    assert _show(r"\Big(\frac{a}{b}\Big)^2") == want


def test_display_cases():
    assert _show(r"f=\begin{cases}x&\text{if }x\ge0\\-x&\text{else}\end{cases}") == """
    ⎧ x   if x ≥ 0
f = ⎨
    ⎩ −x  else
"""


def test_display_augmented_matrix():
    tex = r"\left[\begin{array}{cc|c}1&2&3\\4&5&6\end{array}\right]"
    assert _show(tex) == """
⎡1  2 │ 3⎤
⎣4  5 │ 6⎦
"""


def test_display_aligns_equations_and_tags():
    assert _show(r"\begin{align}(a+b)^2&=c\tag{1}\\&\le d\end{align}") == """
(a + b)² = c    (1)
         ≤ d
"""


def test_display_breaks_a_long_equation_at_a_relation():
    left = "+".join(f"a_{k}" for k in range(8))
    lines = render_display(left + "=" + left.replace("a", "b"), 44)
    assert len(lines) == 2
    assert lines[1].startswith("    = b₀")


def test_display_too_narrow_for_columns_gives_each_equation_a_line():
    assert render_display(r"\begin{align}e&=f+a&g&=h+b\end{align}", 12) == (
        "e = f + a", "g = h + b")


def test_streaming_prefixes_render():
    tex = r"\left[\frac{a_{1}}{\sqrt{b}}\right] + \begin{pmatrix}1&2\\3&4\end{pmatrix}"
    for end in range(len(tex)):
        render_inline(tex[:end])
        render_display(tex[:end], 40)


def test_nesting_past_the_depth_limit_renders():
    for piece in ("{", r"\left(", r"\frac{", "x^", r"\hat", r"\not",
                  r"\begin{pmatrix}", r"\text{$"):
        render_inline(piece * 2000)
        render_display(piece * 2000, 40)


def test_malformed_tex_never_fails_and_fits_the_width():
    pieces = r"""\frac \sqrt \left( \right) \left[ \right. \middle| \\ & { } { } ^ _ '
        \begin{pmatrix} \end{pmatrix} \begin{aligned} \end{aligned} \hline x 1 + = ,
        \begin{cases} \end{cases} \sum \int \text{ab \text{ \mathbf \hat \overline
        \underbrace \xrightarrow \boxed \substack{ \big( \big) \Big| \not \pmod \tag{1}
        \over \choose \quad \foo \binom \limits \ce{H2O} \color{red} \cfrac \dfrac $ # ~
        """.split() + [" ", "\n"]
    rng = random.Random(7)
    for _ in range(1500):
        tex = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 30)))
        assert "\n" not in render_inline(tex), tex
        for line in render_display(tex, 30):
            assert text_width(line) <= 30, tex
