"""TeX math to terminal text.

``render_inline`` writes a formula on one line (``x ≤ √n < 2¹⁰²⁴``).
``render_display`` lays it out in two dimensions: stacked fractions, limits
above and below sums, tall delimiters, matrices and aligned equations.

The parser never fails: an unknown command shows as its own source, and a
formula that stops in the middle, as it does while a reply streams, renders as
far as it goes.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import lru_cache

# -- display width --------------------------------------------------------------


def char_width(ch: str) -> int:
    """Display columns of one character."""
    if ch < "\u0300":
        return 1
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def text_width(text: str) -> int:
    return len(text) if text.isascii() else sum(map(char_width, text))


# -- symbols --------------------------------------------------------------------


def _table(cls: str, spec: str) -> dict[str, tuple[str, str]]:
    words = spec.split()
    return {name: (sym, cls) for name, sym in zip(words[::2], words[1::2])}


_SYMBOLS: dict[str, tuple[str, str]] = {
    **_table("ord", """
        alpha α beta β gamma γ delta δ epsilon ε varepsilon ε zeta ζ eta η
        theta θ vartheta ϑ iota ι kappa κ varkappa ϰ lambda λ mu μ nu ν xi ξ
        omicron ο pi π varpi ϖ rho ρ varrho ϱ sigma σ varsigma ς tau τ
        upsilon υ phi φ varphi φ chi χ psi ψ omega ω digamma ϝ
        Alpha Α Beta Β Gamma Γ Delta Δ Epsilon Ε Zeta Ζ Eta Η Theta Θ Iota Ι
        Kappa Κ Lambda Λ Mu Μ Nu Ν Xi Ξ Omicron Ο Pi Π Rho Ρ Sigma Σ Tau Τ
        Upsilon Υ Phi Φ Chi Χ Psi Ψ Omega Ω
        varGamma Γ varDelta Δ varTheta Θ varLambda Λ varXi Ξ varPi Π
        varSigma Σ varPhi Φ varPsi Ψ varOmega Ω
        infty ∞ partial ∂ nabla ∇ hbar ℏ hslash ℏ ell ℓ wp ℘ Re ℜ Im ℑ
        aleph ℵ beth ℶ gimel ℷ imath ı jmath ȷ emptyset ∅ varnothing ∅
        forall ∀ exists ∃ nexists ∄ neg ¬ lnot ¬ top ⊤ bot ⊥ angle ∠
        measuredangle ∡ triangle △ square □ Box □ blacksquare ■ qed ∎
        Diamond ◇ lozenge ◊ bigstar ★ clubsuit ♣ diamondsuit ♢ heartsuit ♡
        spadesuit ♠ flat ♭ natural ♮ sharp ♯ checkmark ✓ dagger † ddagger ‡
        ldots … dots … dotsc … dotso … cdots ⋯ dotsb ⋯ dotsm ⋯ dotsi ⋯
        vdots ⋮ ddots ⋱ iddots ⋰ prime ′ backprime ‵ degree ° S § P ¶
        pounds £ euro € yen ¥ copyright © circledR ® complement ∁ mho ℧
        Finv Ⅎ eth ð surd √ backslash \\ # # % % $ $ & & _ _ aa å AA Å
        ae æ AE Æ oe œ OE Œ o ø O Ø ss ß lvert | rvert | vert | Vert ‖
        lVert ‖ rVert ‖ | ‖ degreeCelsius °C
    """),
    **_table("bin", """
        pm ± mp ∓ times × div ÷ cdot · cdotp · ast * star ⋆ circ ∘ bullet •
        cup ∪ cap ∩ setminus ∖ smallsetminus ∖ sqcup ⊔ sqcap ⊓ uplus ⊎
        vee ∨ lor ∨ wedge ∧ land ∧ oplus ⊕ ominus ⊖ otimes ⊗ oslash ⊘
        odot ⊙ boxplus ⊞ boxminus ⊟ boxtimes ⊠ boxdot ⊡ amalg ⨿ wr ≀
        diamond ⋄ bigtriangleup △ bigtriangledown ▽ triangleleft ◁
        triangleright ▷ ltimes ⋉ rtimes ⋊ Cup ⋓ Cap ⋒ dotplus ∔ barwedge ⊼
        veebar ⊻ intercal ⊺ curlyvee ⋎ curlywedge ⋏ circledast ⊛
        circledcirc ⊚ divideontimes ⋇
    """),
    **_table("rel", """
        le ≤ leq ≤ leqslant ≤ ge ≥ geq ≥ geqslant ≥ ne ≠ neq ≠ lt < gt >
        ll ≪ gg ≫ lll ⋘ ggg ⋙ equiv ≡ approx ≈ approxeq ≊ sim ∼ simeq ≃
        cong ≅ ncong ≇ nsim ≁ propto ∝ varpropto ∝ asymp ≍ doteq ≐ triangleq ≜
        coloneqq ≔ coloneq ≔ eqqcolon ≕ in ∈ notin ∉ ni ∋ owns ∋ subset ⊂
        supset ⊃ subseteq ⊆ supseteq ⊇ subsetneq ⊊ supsetneq ⊋ nsubseteq ⊈
        nsupseteq ⊉ sqsubset ⊏ sqsupset ⊐ sqsubseteq ⊑ sqsupseteq ⊒
        prec ≺ succ ≻ preceq ⪯ succeq ⪰ precsim ≾ succsim ≿ lesssim ≲
        gtrsim ≳ lessgtr ≶ gtrless ≷ nless ≮ ngtr ≯ nleq ≰ ngeq ≱ lneq ⪇
        gneq ⪈ mid ∣ nmid ∤ divides ∣ parallel ∥ nparallel ∦ perp ⊥
        vdash ⊢ dashv ⊣ models ⊨ vDash ⊨ Vdash ⊩ nvdash ⊬ nvDash ⊭
        bowtie ⋈ smile ⌣ frown ⌢ between ≬ trianglelefteq ⊴
        trianglerighteq ⊵ vartriangleleft ⊲ vartriangleright ⊳
        to → rightarrow → gets ← leftarrow ← leftrightarrow ↔
        Rightarrow ⇒ Leftarrow ⇐ Leftrightarrow ⇔ implies ⇒ impliedby ⇐
        iff ⇔ longrightarrow ⟶ longleftarrow ⟵ longleftrightarrow ⟷
        Longrightarrow ⟹ Longleftarrow ⟸ Longleftrightarrow ⟺ mapsto ↦
        longmapsto ⟼ hookrightarrow ↪ hookleftarrow ↩ uparrow ↑ downarrow ↓
        updownarrow ↕ Uparrow ⇑ Downarrow ⇓ Updownarrow ⇕ nearrow ↗
        searrow ↘ swarrow ↙ nwarrow ↖ rightharpoonup ⇀ rightharpoondown ⇁
        leftharpoonup ↼ leftharpoondown ↽ rightleftharpoons ⇌
        leftrightharpoons ⇋ rightrightarrows ⇉ rightleftarrows ⇄
        nrightarrow ↛ nleftarrow ↚ nRightarrow ⇏ twoheadrightarrow ↠
        rightarrowtail ↣ leadsto ⇝ rightsquigarrow ⇝ circlearrowleft ↺
        circlearrowright ↻ therefore ∴ because ∵ vcentcolon :
    """),
    **_table("open", """
        langle ⟨ lfloor ⌊ lceil ⌈ lbrace { { { lbrack [ llbracket ⟦ lgroup (
    """),
    **_table("close", """
        rangle ⟩ rfloor ⌋ rceil ⌉ rbrace } } } rbrack ] rrbracket ⟧ rgroup )
    """),
    **_table("punct", "colon : semicolon ;"),
}

_BIG_OPS = {
    "sum": "∑", "prod": "∏", "coprod": "∐", "bigcup": "⋃", "bigcap": "⋂",
    "bigsqcup": "⨆", "bigvee": "⋁", "bigwedge": "⋀", "bigoplus": "⨁",
    "bigotimes": "⨂", "bigodot": "⨀", "biguplus": "⨄",
}
_INTEGRALS = {
    "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮", "oiint": "∯",
    "smallint": "∫",
}
_FUNCTIONS = frozenset("""
    arccos arcsin arctan arccot arg cos cosh cot coth csc deg dim exp hom ker
    lg ln log sec sin sinh tan tanh sgn erf
""".split())
_LIMIT_FUNCTIONS = {
    **{n: n for n in "det gcd lcm inf lim max min sup Pr argmax argmin".split()},
    "limsup": "lim sup", "liminf": "lim inf", "injlim": "inj lim",
    "projlim": "proj lim", "varlimsup": "lim sup", "varliminf": "lim inf",
}
FUNCTION_NAMES = _FUNCTIONS | frozenset(_LIMIT_FUNCTIONS)
_CHAR_CLASS = {
    **dict.fromkeys("+-*", "bin"), **dict.fromkeys("=<>:", "rel"),
    **dict.fromkeys("([", "open"), **dict.fromkeys(")]!?", "close"),
    **dict.fromkeys(",;", "punct"),
    # Symbols that arrive as Unicode text keep the class of their command.
    **{s: c for s, c in _SYMBOLS.values() if len(s) == 1 and s > "\x7f"},
    **dict.fromkeys(_BIG_OPS.values(), "op"),
    **dict.fromkeys(_INTEGRALS.values(), "op"),
}
_SPACES = {
    ",": 1, ":": 1, ">": 1, ";": 1, " ": 1, "\n": 1, "thinspace": 1,
    "medspace": 1, "thickspace": 1, "enspace": 1, "space": 1, "quad": 2,
    "qquad": 4, "!": 0, "negthinspace": 0, "allowbreak": 0, "/": 0, "-": 0,
}
_ACCENTS = {
    "hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "tilde": "\u0303",
    "widetilde": "\u0303", "vec": "\u20d7", "dot": "\u0307", "ddot": "\u0308",
    "dddot": "\u20db", "check": "\u030c", "breve": "\u0306", "acute": "\u0301",
    "grave": "\u0300", "mathring": "\u030a", "overrightarrow": "\u20d7",
    "overleftarrow": "\u20d6", "overleftrightarrow": "\u20e1",
}
_FONTS = {
    "mathbf": "BOLD", "boldsymbol": "BOLD", "bm": "BOLD", "pmb": "BOLD",
    "bold": "BOLD", "bf": "BOLD", "mathbb": "DOUBLE-STRUCK", "Bbb": "DOUBLE-STRUCK",
    "mathbbm": "DOUBLE-STRUCK", "mathds": "DOUBLE-STRUCK", "mathcal": "SCRIPT",
    "mathscr": "SCRIPT", "cal": "SCRIPT", "mathfrak": "FRAKTUR",
    "mathrm": "", "mathit": "", "mathsf": "", "mathtt": "", "mathnormal": "",
    "rm": "", "it": "", "sf": "", "tt": "",
}
_TEXT_COMMANDS = frozenset("""
    text textrm textit textsf texttt textnormal textbf textup emph mbox hbox
    fbox textsc
""".split())
_IGNORED = frozenset("""
    displaystyle textstyle scriptstyle scriptscriptstyle nonumber notag
    centering normalsize small large Large hfill relax strut mathstrut
    limits nolimits left right middle nobreak
""".split())
_DROP_ARG = frozenset("label hspace vspace vphantom color ref eqref cite".split())
_KEEP_ARG = frozenset("""
    mathop mathord mathrel mathbin mathopen mathclose mathpunct mathinner
    ensuremath smash hphantom underbar mathchoice
""".split())
_ARROWS = {
    "xrightarrow": ("", "→"), "xleftarrow": ("←", ""),
    "xleftrightarrow": ("←", "→"), "xRightarrow": ("", "⇒"),
    "xmapsto": ("├", "→"), "xrightleftharpoons": ("", "⇌"),
}
# The physics, braket and mathtools shorthands.
_PAIRS = {"ket": ("|", "⟩"), "bra": ("⟨", "|"), "braket": ("⟨", "⟩"),
          "abs": ("|", "|"), "norm": ("‖", "‖"), "set": ("{", "}")}
_NUMBER_SETS = frozenset("RNZQC")
_BIG_RE = re.compile(r"(?:big|Big|bigg|Bigg)([lrm]?)$")
_MATRIX_DELIMS = {
    "matrix": ("", ""), "smallmatrix": ("", ""), "array": ("", ""),
    "pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "Bmatrix": ("{", "}"),
    "vmatrix": ("|", "|"), "Vmatrix": ("‖", "‖"),
    "cases": ("{", ""), "dcases": ("{", ""), "rcases": ("", "}"),
}
DISPLAY_ENVS = frozenset("""
    equation align gather multline eqnarray alignat flalign displaymath math
    aligned gathered split alignedat
""".split()) | frozenset(_MATRIX_DELIMS)

_SUP = dict(zip(
    "0123456789+-−=()abcdefghijklmnoprstuvwxyzABDEGHIJKLMNOPRTUVWβγδθφχ′.×",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵀᵁⱽᵂᵝᵞᵟᶿᵠᵡ′·ˣ"))
_SUB = dict(zip(
    "0123456789+-−=()aehijklmnoprstuvxβγρφχ,.:",
    "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵪ,.:"))
# Symbols that read as a superscript without being raised.
_SUP_WHOLE = {"∘": "°", "*": "*", "†": "†", "‡": "‡", "⊤": "ᵀ", "⊺": "ᵀ",
              "⋆": "⋆", "°": "°"}


def _styled(ch: str, font: str) -> str:
    """``ch`` in one of Unicode's mathematical alphabets, if it has one."""
    if not font or not ch.isalnum():
        return ch
    m = re.fullmatch(r"(?:LATIN|GREEK) (CAPITAL|SMALL) LETTER (\w+)|(DIGIT \w+)",
                     unicodedata.name(ch, ""))
    if not m:
        return ch
    tail = m.group(3) or f"{m.group(1)} {m.group(2)}"
    for name in (f"MATHEMATICAL {font} {tail}", f"{font} {tail}",
                 f"BLACK-LETTER {tail}" if font == "FRAKTUR" else ""):
        try:
            return unicodedata.lookup(name)
        except KeyError:
            continue
    return ch


# -- parser ---------------------------------------------------------------------


@dataclass
class _Node:
    kind: str
    cls: str = "ord"
    text: str = ""
    items: list = field(default_factory=list)   # the body
    sup: list | None = None    # superscript, numerator or label above
    sub: list | None = None    # subscript, denominator or label below
    left: str = ""
    right: str = ""
    n: int = 0
    base: int = 0              # a grown \\big delimiter: n rows around this one
    limits: bool = False
    style: str = ""            # fractions: "d" always stacks, "t" never does
    rows: list = field(default_factory=list)
    spec: str = ""


def _sym(text: str, cls: str = "ord", **kw) -> _Node:
    return _Node("sym", cls, text, **kw)


def _source(text: str) -> _Node:
    """TeX shown as written, on one line."""
    return _Node("text", text=" ".join(text.split()))


_MAX_DEPTH = 24
_MAX_BIG = 4
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# The optional arguments that are not a first cell in brackets.
_COLUMN_ARG_RE = re.compile(r"\s*\[[lcr]\]")
_POSITION_ARG_RE = re.compile(r"\s*\[[tbc]\]")
_ROW_SPACE_RE = re.compile(r"\[\s*(?:-?[\d.]+\s*[a-z]{2}|\\[a-z]+)\s*\]")
_COMMAND_RE = re.compile(r"\\([A-Za-z]+|.|$)", re.S)
_CE_RULES = (
    (re.compile(r"(?<=[A-Za-z)\]])(\d+)"), r"_{\1}"),
    (re.compile(r"\^(\d*[+-])"), r"^{\1}"),
    (re.compile(r"<=>|<-->"), r"\\rightleftharpoons "),
    (re.compile(r"-+>"), r"\\rightarrow "),
    (re.compile(r"(?<=[A-Za-z}])([+-])(?=\s|$)"), r"^{\1}"),
)


class _Parser:
    def __init__(self, src: str, depth: int = 0):
        self.s = src
        self.i = 0
        self.font = ""
        self.depth = depth

    def _ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def _peek_command(self) -> str | None:
        m = _COMMAND_RE.match(self.s, self.i)
        return m.group(1) if m else None

    def raw_arg(self) -> str:
        """The source of a braced argument, braces removed."""
        self._ws()
        if not self.s.startswith("{", self.i):
            start, self.i = self.i, min(self.i + 1, len(self.s))
            return self.s[start:self.i]
        depth, j = 0, self.i
        while j < len(self.s):
            c = self.s[j]
            if c == "\\":
                j += 2
                continue
            depth += (c == "{") - (c == "}")
            j += 1
            if depth == 0:
                out, self.i = self.s[self.i + 1:j - 1], j
                return out
        out, self.i = self.s[self.i + 1:], len(self.s)
        return out

    def opt_arg(self) -> str | None:
        save = self.i
        self._ws()
        if self.s.startswith("[", self.i):
            depth = 0
            for j in range(self.i, len(self.s)):
                c = self.s[j]
                depth += (c in "[{") - (c in "]}")
                if depth == 0:
                    out, self.i = self.s[self.i + 1:j], j + 1
                    return out
        self.i = save
        return None

    def sub_parse(self, src: str) -> list:
        if self.depth >= _MAX_DEPTH:
            return [_source(src)]
        p = _Parser(src, self.depth + 1)
        p.font = self.font
        return p.items()

    def arg(self) -> list:
        """One macro argument: a braced group or a single token."""
        self._ws()
        if self.i >= len(self.s) or self.s[self.i] in "}&":
            return []
        if self.s[self.i] == "{":
            return self.group()
        if self.s[self.i] in "^_":
            self.i += 1
            return []
        if self.depth >= _MAX_DEPTH:
            return [_source(self.raw_arg())]
        self.depth += 1
        node = self.atom()
        self.depth -= 1
        return [node] if node else []

    def group(self) -> list:
        self.i += 1
        if self.depth >= _MAX_DEPTH:
            self.i -= 1
            return [_source(self.raw_arg())]
        font = self.font
        self.depth += 1
        out = self.items()
        self.depth -= 1
        self.font = font
        if self.s.startswith("}", self.i):
            self.i += 1
        return out

    def items(self) -> list:
        """Atoms up to a closer that belongs to the caller."""
        out: list = []
        while True:
            start = self.i
            self._ws()
            if self.i >= len(self.s) or self.s[self.i] in "}&":
                return out
            newline = "\n" in self.s[start:self.i]
            c = self.s[self.i]
            if c == "\\":
                name = self._peek_command()
                if name in ("\\", "cr", "end", "right", "middle", "newline",
                            "hline"):
                    return out
                if name in ("over", "choose", "atop"):
                    self.i += len(name) + 1
                    if self.depth >= _MAX_DEPTH:
                        return [*out, _source(name + self.s[self.i:])]
                    self.depth += 1
                    den = self.items()
                    self.depth -= 1
                    paren = name == "choose"
                    return [_Node("frac", "inner", sup=out, sub=den,
                                  left="(" if paren else "",
                                  right=")" if paren else "",
                                  n=0 if name == "over" else 1)]
                if name in ("limits", "nolimits"):
                    self.i += len(name) + 1
                    if out:
                        out[-1].limits = name == "limits"
                    continue
            if c in "^_'":
                self.script(out)
                continue
            node = self.atom()
            if node is not None:
                if newline and out:
                    out.append(_Node("space", spec="newline"))
                out.append(node)

    def script(self, out: list) -> None:
        base = out.pop() if out and out[-1].kind != "space" else _Node("group")
        if base.kind != "script":
            base = _Node("script", base.cls, items=[base], limits=base.limits)
        out.append(base)
        c = self.s[self.i]
        if c == "'":
            while self.s.startswith("'", self.i):
                self.i += 1
                base.sup = (base.sup or []) + [_sym("′")]
            return
        self.i += 1
        body = self.arg()
        if c == "^":
            base.sup = (base.sup or []) + body
        else:
            base.sub = (base.sub or []) + body

    def delim(self) -> str:
        """The delimiter after ``\\left``, ``\\right``, ``\\middle`` or ``\\big``."""
        self._ws()
        if self.i >= len(self.s):
            return ""
        name = self._peek_command()
        if name is not None:
            self.i += len(name) + 1
            return _SYMBOLS.get(name, ("", ""))[0][:1]
        self.i += 1
        c = self.s[self.i - 1]
        return {".": "", "<": "⟨", ">": "⟩"}.get(c, c)

    def atom(self) -> _Node | None:
        c = self.s[self.i]
        if c == "\\":
            return self.command()
        if c == "{":
            body = self.group()
            return body[0] if len(body) == 1 and body[0].kind in (
                "frac", "matrix", "delim") else _Node("group", items=body)
        self.i += 1
        if c in "$":
            return None
        if c in "~":
            return _Node("space", n=1)
        if c == "|":
            return _sym("|", "bar")
        if c == "," and _THOUSANDS_RE.match(self.s, self.i - 1):
            return _sym(",")
        cls = _CHAR_CLASS.get(c, "ord")
        if c == "." and not self.s[self.i:self.i + 1].isdigit():
            cls = "close"               # a full stop, not a decimal point
        if c == "-":
            return _sym("−", cls)
        return _sym(_styled(c, self.font), cls,
                    limits=c in _BIG_OPS.values())

    def command(self) -> _Node | None:
        name = self._peek_command() or ""
        self.i += len(name) + 1
        if name in _SPACES:
            return _Node("space", n=_SPACES[name])
        if name in ("|", "vert", "Vert", "lvert", "rvert", "lVert", "rVert"):
            cls = {"l": "open", "r": "close"}.get(name[0], "bar")
            return _sym(_SYMBOLS[name][0], cls)
        if name in _PAIRS:
            left, right = _PAIRS[name]
            return _Node("delim", "inner", items=self.arg(), left=left, right=right)
        if name in _NUMBER_SETS:
            return _sym(_styled(name, "DOUBLE-STRUCK"))
        if name in _SYMBOLS:
            text, cls = _SYMBOLS[name]
            return _sym(_styled(text, self.font), cls)
        if name in _BIG_OPS:
            return _sym(_BIG_OPS[name], "op", limits=True)
        if name in _INTEGRALS:
            return _sym(_INTEGRALS[name], "op")
        if name in _FUNCTIONS:
            return _sym(name, "op")
        if name in _LIMIT_FUNCTIONS:
            return _sym(_LIMIT_FUNCTIONS[name], "op", limits=True)
        if name in ("operatorname", "operatornamewithlimits"):
            star = self.s.startswith("*", self.i)
            self.i += star
            text = _flat(self.sub_parse(self.raw_arg()))
            return _sym(text, "op", limits=star or name != "operatorname")
        if name in _TEXT_COMMANDS:
            return self.text(self.raw_arg(), "BOLD" if name == "textbf" else "")
        if name in _FONTS:
            font = _FONTS[name]
            if len(name) <= 3 and name not in ("bm", "Bbb", "pmb"):
                self.font = font        # {\bf x}: until the group ends
                return None
            save, self.font = self.font, font
            body = self.arg()
            self.font = save
            return body[0] if len(body) == 1 else _Node(
                "group", items=body, n=int(name in ("mathrm", "mathsf", "mathtt")))
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            if name == "cfrac":
                self.opt_arg()
            num, den = self.arg(), self.arg()
            style = {"dfrac": "d", "cfrac": "d", "tfrac": "t"}.get(name, "")
            return _Node("frac", "inner", sup=num, sub=den, style=style)
        if name in ("binom", "dbinom", "tbinom"):
            num, den = self.arg(), self.arg()
            return _Node("frac", "inner", sup=num, sub=den, left="(",
                         right=")", n=1)
        if name == "sqrt":
            index = self.opt_arg()
            return _Node("sqrt", sup=self.sub_parse(index) if index else None,
                         items=self.arg())
        if name in _ACCENTS:
            return _Node("accent", text=_ACCENTS[name], items=self.arg())
        if name in ("overline", "underline", "cancel", "bcancel", "xcancel"):
            mark = {"overline": "\u0305", "underline": "\u0332"}.get(name, "\u0336")
            return _Node("accent", text=mark, items=self.arg())
        if name in ("underbrace", "overbrace"):
            return _Node("brace", text=name[:-5], items=self.arg(), limits=True)
        if name in ("overset", "stackrel", "underset"):
            label, base = self.arg(), self.arg()
            cls = base[0].cls if len(base) == 1 else "ord"
            node = _Node("script", cls, limits=True,
                         items=[_Node("group", cls, items=base)])
            setattr(node, "sub" if name == "underset" else "sup", label)
            return node
        if name in _ARROWS:
            under = self.opt_arg()
            left, right = _ARROWS[name]
            return _Node("arrow", "rel", left=left, right=right,
                         sub=self.sub_parse(under) if under else None,
                         sup=self.arg())
        if name == "left":
            return self.fenced()
        big = _BIG_RE.match(name)
        if big:
            text = self.delim()
            cls = _SYM_CLASS.get(text, "ord")
            cls = {"l": "open", "r": "close", "m": "rel"}.get(big.group(1), cls)
            return _Node("big", cls, text)
        if name == "begin":
            return self.environment(self.raw_arg())
        if name in ("right", "middle"):
            return _sym(self.delim())
        if name == "not":
            body = self.arg()
            node = body[0] if body else None
            if node and node.kind == "sym" and node.text:
                node.text = unicodedata.normalize("NFC", node.text + "\u0338")
            return node
        if name in ("pmod", "pod"):
            head = [_sym("mod", "op")] if name == "pmod" else []
            body = [_sym("(", "open"), *head, *self.arg(), _sym(")", "close")]
            return _Node("group", "inner", items=body)
        if name in ("bmod", "mod"):
            return _sym("mod", "bin")
        if name == "substack":
            p = _Parser(self.raw_arg(), min(self.depth + 1, _MAX_DEPTH))
            return _Node("matrix", rows=p.table(), text="substack")
        if name in ("boxed", "framebox"):
            return _Node("boxed", items=self.arg())
        if name == "tag":
            self.i += self.s.startswith("*", self.i)
            return _Node("tag", text=_source(self.raw_arg()).text)
        if name == "ce":
            src = self.raw_arg()
            for pat, repl in _CE_RULES:
                src = pat.sub(repl, src)
            return _Node("group", items=self.sub_parse(src))
        if name in ("textcolor", "colorbox"):
            self.raw_arg()
            return _Node("group", items=self.arg())
        if name == "phantom":
            return _Node("space", n=text_width(_flat(self.arg())))
        if name in _DROP_ARG:
            self.raw_arg()
            return None
        if name in _KEEP_ARG:
            body = self.arg()
            cls = {"mathop": "op", "mathrel": "rel", "mathbin": "bin",
                   "mathopen": "open", "mathclose": "close",
                   "mathpunct": "punct"}.get(name, "ord")
            return _Node("group", cls, items=body, limits=name == "mathop")
        if name in _IGNORED or not name:
            return None
        if len(name) == 1 and not name.isalnum():
            return _sym(name)
        text = "\\" + name              # unknown: show its source
        while self.s.startswith("{", self.i):
            text += "{" + self.raw_arg() + "}"
        return _source(text)

    def text(self, raw: str, font: str = "") -> _Node:
        """``\\text``: words keep their spaces, and ``$...$`` inside is math."""
        parts: list = []
        for k, piece in enumerate(re.split(r"(?<!\\)\$", raw)):
            if k % 2:
                parts.extend(self.sub_parse(piece))
                continue
            piece = re.sub(r"\\([A-Za-z]+)\s*\{([^{}]*)\}", r"\2", piece)
            piece = re.sub(r"\\([^A-Za-z])", r"\1", piece).replace("~", " ")
            piece = re.sub(r"\s+", " ", piece.replace("{", "").replace("}", ""))
            if piece:
                parts.append(_Node("text", text="".join(
                    _styled(c, font) for c in piece)))
        return parts[0] if len(parts) == 1 else _Node("group", items=parts)

    def fenced(self) -> _Node:
        """``\\left( ... \\middle| ... \\right)``."""
        node = _Node("delim", "inner", left=self.delim())
        if self.depth >= _MAX_DEPTH:
            return node
        self.depth += 1
        while True:
            node.items += self.items()
            name = self._peek_command() if self.i < len(self.s) else None
            if name in ("middle", "right"):
                self.i += len(name) + 1
                if name == "right":
                    node.right = self.delim()
                    break
                node.items.append(_Node("big", "rel", self.delim()))
            elif self.s.startswith("&", self.i):
                self.i += 1             # a stray column mark inside the pair
            else:
                break                   # unclosed: the caller's closer is next
        self.depth -= 1
        return node

    def environment(self, name: str) -> _Node | None:
        base = name.rstrip("*")
        spec = ""
        if base == "array":
            self.opt_arg()
            spec = self.raw_arg()
        elif base in ("alignat", "alignedat"):
            self.raw_arg()
        elif name.endswith("matrix*") and _COLUMN_ARG_RE.match(self.s, self.i):
            spec = (self.opt_arg() or "") * 64      # one letter for all columns
        elif base in ("aligned", "gathered") \
                and _POSITION_ARG_RE.match(self.s, self.i):
            self.opt_arg()
        if self.depth >= _MAX_DEPTH:
            return None
        self.depth += 1
        rows = self.table()
        self.depth -= 1
        if self._peek_command() == "end":
            self.i += 4
            self.raw_arg()
        left, right = _MATRIX_DELIMS.get(base, ("", ""))
        return _Node("matrix", rows=rows, spec=spec, left=left, right=right,
                     text=base)

    def table(self, top: bool = False) -> list:
        """Rows of cells up to ``\\end``; an ``\\hline`` is a None row. At the
        ``top`` level no environment is open, so an ``\\end`` is skipped."""
        rows: list = []
        row: list = [self.items()]
        font = self.font
        while self.i < len(self.s):
            if self.s[self.i] == "&":
                self.i += 1
                row.append(self.items())
                continue
            if self.s[self.i] == "}":
                self.i += 1             # unbalanced: skip it
                row[-1] += self.items()
                continue
            name = self._peek_command() or ""
            if name == "end" and not top:
                break
            self.i += len(name) + 1
            if name == "end":
                self.raw_arg()
                row[-1] += self.items()
                continue
            self.font = font
            if name == "hline":
                if any(row):
                    rows.append(row)
                rows.append(None)
                row = [self.items()]
            elif name in ("\\", "cr", "newline"):
                self.i += self.s.startswith("*", self.i)
                if _ROW_SPACE_RE.match(self.s, self.i):
                    self.opt_arg()
                rows.append(row)
                row = [self.items()]
            else:                       # a stray \right or \middle
                self.delim()
                row[-1] += self.items()
        if any(row) or not rows:
            rows.append(row)
        return rows


_SYM_CLASS = {**{s: c for s, c in _SYMBOLS.values()}, **_CHAR_CLASS}


# -- layout ---------------------------------------------------------------------


@dataclass
class _Box:
    rows: list[str]
    base: int = 0

    @property
    def w(self) -> int:
        return text_width(self.rows[0])

    @property
    def h(self) -> int:
        return len(self.rows)


@dataclass
class _Entry:
    box: _Box
    left: str
    right: str
    gap: int = 0


@dataclass(frozen=True)
class _Ctx:
    """``D`` stacks fractions and limits, ``T`` stacks only what asks for it
    (cells, numerators), ``L`` always writes one line. ``tight`` is script
    style: no space around operators."""

    mode: str = "D"
    tight: bool = False


_LINE = _Ctx("L")
_SCRIPT = _Ctx("L", True)


def _fit(text: str, w: int, align: str = "l") -> str:
    pad = max(0, w - text_width(text))
    if align == "r":
        return " " * pad + text
    if align == "c":
        return " " * (pad // 2) + text + " " * (pad - pad // 2)
    return text + " " * pad


def _hcat(boxes: list[_Box]) -> _Box:
    if len(boxes) == 1:
        return boxes[0]
    up = max((b.base for b in boxes), default=0)
    down = max((b.h - b.base for b in boxes), default=1)
    rows = [""] * (up + down)
    for b in boxes:
        top, blank = up - b.base, " " * b.w
        for r in range(up + down):
            k = r - top
            rows[r] += b.rows[k] if 0 <= k < b.h else blank
    return _Box(rows, up)


def _vcat(boxes: list[_Box], base: int, align: str = "c") -> _Box:
    w = max(b.w for b in boxes)
    return _Box([_fit(r, w, align) for b in boxes for r in b.rows], base)


def _gap(a: str, b: str, tight: bool) -> int:
    if tight:
        return int(a in ("op", "inner") and b in ("ord", "op", "inner")
                   or b == "inner" and a in ("ord", "close"))
    if a == "open" or b in ("close", "punct"):
        return 0
    if a == "punct":
        return 1
    if "rel" in (a, b):
        return int(a != b)
    if "bin" in (a, b):
        return 1
    if b == "open":
        return int(a == "inner")
    if "op" in (a, b) or "inner" in (a, b):
        return 1
    return 0


def _is_slash(items: list, k: int) -> bool:
    return 0 <= k < len(items) and items[k].text == "/"


_NO_LEFT_OPERAND = (None, "bin", "rel", "open", "punct", "op")


def _entries(items: list, ctx: _Ctx, prev: str | None = None) -> list[_Entry]:
    """Lay out each atom and the space before it, by TeX's atom classes."""
    items = _pair_big(items)
    row_h = 0
    out: list[_Entry] = []
    pending = 0
    newline = False
    grow: list[tuple[int, _Node]] = []
    for k, node in enumerate(items):
        if node.kind in ("space", "tag"):
            pending = max(pending, node.n)
            newline |= node.spec == "newline"
            continue
        box, left, right = _layout(node, ctx)
        if node.kind == "frac" and box.h == 1 and not node.left and (
                _is_slash(items, k - 1) or _is_slash(items, k + 1)):
            box, left, right = _Box([f"({box.rows[0]})"]), "ord", "ord"
        if left == "bar":
            left = right = "open" if prev in _NO_LEFT_OPERAND else "close"
        if left == "bin":
            after = next((n.cls for n in items[k + 1:] if n.kind != "space"), "")
            if prev in _NO_LEFT_OPERAND or after in ("rel", "close", "punct"):
                left = right = "ord"
        gap = 0 if prev is None else _gap(prev, left, ctx.tight)
        if newline and prev in ("ord", "close") and left == "ord":
            gap = 1                     # terms on separate lines stay apart
        newline = False
        if out or prev is not None:
            gap = max(gap, pending)
        pending = 0
        prev = right
        if node.kind == "big" or (
                node.kind == "script" and node.items[0].kind == "big"):
            grow.append((len(out), node))
        if box.w:
            out.append(_Entry(box, left, right, gap))
            row_h = max(row_h, box.h)
        elif gap and out:
            pending = gap
    if row_h > 1 and grow:              # an unpaired \big| spans the row
        ref = _hcat([e.box for e in out])
        for k, node in grow:
            if k >= len(out):
                continue
            big = node.items[0] if node.kind == "script" else node
            tall = replace(big, n=ref.h, base=ref.base)
            if big is not node:
                tall = replace(node, items=[tall])
            out[k].box = _layout(tall, ctx)[0]
    return out


def _join(entries: list[_Entry]) -> _Box:
    parts: list[_Box] = []
    for e in entries:
        if e.gap:
            parts.append(_Box([" " * e.gap]))
        parts.append(e.box)
    return _hcat(parts) if parts else _Box([""])


def _row(items: list, ctx: _Ctx, prev: str | None = None) -> _Box:
    return _join(_entries(items, ctx, prev))


def _flat(items: list, tight: bool = False) -> str:
    return _row(items, _SCRIPT if tight else _LINE).rows[0]


def _pair_big(items: list) -> list:
    """Turn a matched ``\\big( ... \\big)`` into one growing pair. TeX has four
    big sizes, so a deeper pair stays as it is."""
    if not any(n.kind == "big" for n in items):
        return items
    out: list = []
    stack: list[int] = []
    for node in items:
        base = node.items[0] if node.kind == "script" and node.items else node
        if base.kind == "big" and base.cls == "close" and stack:
            at = stack.pop()
            depth = 1 + max((n.n for n in out[at + 1:]
                             if n.kind in ("delim", "script")), default=0)
            if depth > _MAX_BIG:
                out.append(node)
                continue
            pair = _Node("delim", "inner", left=out[at].text, right=base.text,
                         items=out[at + 1:], n=depth)
            del out[at:]
            if base is not node:
                pair = replace(node, items=[pair], n=depth)
            out.append(pair)
            continue
        if node.kind == "big" and node.cls == "open":
            stack.append(len(out))
        out.append(node)
    return out


_TALL = {
    "(": "⎛⎜⎜⎝", ")": "⎞⎟⎟⎠", "[": "⎡⎢⎢⎣", "]": "⎤⎥⎥⎦", "{": "⎧⎪⎨⎩",
    "}": "⎫⎪⎬⎭", "|": "││││", "∣": "││││", "‖": "‖‖‖‖", "⌊": "⎢⎢⎢⎣",
    "⌋": "⎥⎥⎥⎦", "⌈": "⎡⎢⎢⎢", "⌉": "⎤⎥⎥⎥", "/": "////",
}


def _tall(ch: str, h: int, base: int) -> _Box:
    if h == 1 or not ch:
        return _Box([ch] * h, base)
    if ch in "⟨⟩":
        a, b = ("╱", "╲") if ch == "⟨" else ("╲", "╱")
        half = h // 2
        return _Box([a] * half + [ch] * (h % 2) + [b] * half, base)
    if ch not in _TALL:
        return _Box([ch if r == base else " " for r in range(h)], base)
    top, ext, mid, bottom = _TALL[ch]
    rows = [top] + [ext] * (h - 2) + [bottom]
    if ch in "{}" and h > 2:
        rows[min(max(base, 1), h - 2)] = mid
    return _Box(rows, base)


def _enclose(left: str, body: _Box, right: str) -> _Box:
    if body.h == 2 and (left == "{" or right == "}"):
        body = _Box([body.rows[0], " " * body.w, body.rows[1]], 1)
    parts = [body]
    if left:
        parts.insert(0, _tall(left, body.h, body.base))
    if right:
        parts.append(_tall(right, body.h, body.base))
    return _hcat(parts)


def _compact(items: list | None, table: dict[str, str]) -> str | None:
    """The script as Unicode super- or subscript characters, or None."""
    if not items:
        return ""
    if table is _SUP and len(items) == 1 and items[0].kind == "sym":
        whole = _SUP_WHOLE.get(items[0].text)
        if whole:
            return whole
    out = []
    for node in items:
        if node.kind == "space":
            continue
        if node.kind == "group":
            text = _compact(node.items, table)
        elif node.kind in ("sym", "text") and node.text.strip():
            chars = [table.get(c) for c in node.text.strip()]
            text = None if None in chars else "".join(c or "" for c in chars)
        else:
            text = None
        if text is None:
            return None
        out.append(text)
    return "".join(out)


_SMALL = frozenset(_SUP.values()) | frozenset(_SUB.values())


def _is_word(text: str, items: list | None = None) -> bool:
    """Whether a script reads as one unit: ``n``, ``k₁``, ``12``, or the name
    in ``\\text{new}``, but not the product ``Cx``."""
    if items and len(items) == 1 and (
            items[0].kind in ("sym", "text") or items[0].n) and text.isalpha():
        return True
    return text.isdigit() or all(
        c in _SMALL or not char_width(c) for c in text[1:])


def _enclosed(text: str) -> bool:
    """Whether one bracket pair spans all of ``text``."""
    if len(text) < 2 or text[0] + text[-1] not in ("()", "[]", "{}", "⟨⟩"):
        return False
    depth = 0
    for k, c in enumerate(text):
        depth += (c in "([{⟨") - (c in ")]}⟩")
        if depth == 0:
            return k == len(text) - 1
    return False


def _wrap_parens(text: str, items: list) -> str:
    return text if _is_word(text, items) or _enclosed(text) else f"({text})"


def _script(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    base = node.items[0]
    if node.limits and ctx.mode == "D":
        return _limits(node, base, ctx)
    box, left, right = _layout(base, ctx)
    sup, sub = _compact(node.sup, _SUP), _compact(node.sub, _SUB)
    if ctx.mode != "D" and box.h == 1:
        text = ""
        for mark, small, items in (("_", sub, node.sub), ("^", sup, node.sup)):
            if small is None:
                inner = _flat(items or [], True).strip()
                text += mark + _wrap_parens(inner, items or []) if inner else ""
                right = "inner"
            else:
                text += small
        if base.kind == "brace" and (node.sub or node.sup):
            text = f" ({_flat(node.sub or node.sup or [])})"
        if node.sup and base.kind in ("frac", "sqrt") and not base.left:
            box = _Box([f"({box.rows[0]})"])
        return _hcat([box, _Box([text])]), left, right
    if base.text == "∫" and None in (sup, sub):
        hi = _flat(node.sup or [], True)
        lo = _flat(node.sub or [], True)
        w = max(text_width(hi), text_width(lo))
        rows = ["⌠" + _fit(hi, w), "⎮" + " " * w, "⌡" + _fit(lo, w)]
        return _Box(rows, 1), left, "inner"
    hi = sup if sup is not None else _flat(node.sup or [], True)
    lo = sub if sub is not None else _flat(node.sub or [], True)
    if box.h > 1:
        w = max(text_width(hi), text_width(lo))
        rows = [_fit("", w)] * box.h
        rows[0], rows[-1] = _fit(hi, w), _fit(lo, w)
        return _hcat([box, _Box(rows, box.base)]), left, right
    mid = (sub or "") + (sup or "")
    w = max(map(text_width, (hi if sup is None else "", mid,
                             lo if sub is None else "")))
    rows = [_fit(mid, w)]
    if sup is None:
        rows.insert(0, _fit(hi, w))
    if sub is None:
        rows.append(_fit(lo, w))
    return _hcat([box, _Box(rows, int(sup is None))]), left, right


def _limits(node: _Node, base: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    box, left, right = _layout(base, ctx)
    label = _Ctx("T", base.kind != "brace")
    parts, at = [box], box.base
    if node.sup:
        top = _row(node.sup, label)
        parts.insert(0, top)
        at += top.h
    if node.sub:
        parts.append(_row(node.sub, label))
    if len(parts) > 1 and left == "op":
        right = "inner"
    return _vcat(parts, at), left, right


def _is_call(items: list, k: int) -> bool:
    """Whether the bracket at ``k`` holds arguments, as in ``f(x)``. In
    ``n(n+1)`` and ``(a)(b)`` it is a factor."""
    if not k or items[k - 1].cls not in ("ord", "op"):
        return False
    if items[k - 1].cls == "op":
        return True
    if items[k - 1].text.isdigit():
        return False
    for node in items[k + 1:]:
        if node.cls in ("close", "bin", "rel"):
            return node.cls == "close"
    return True


def _needs_parens(items: list, den: bool) -> bool:
    items = [n for n in items if n.kind != "space"]
    while len(items) == 1 and items[0].kind == "group":
        items = [n for n in items[0].items if n.kind != "space"]
    if len(items) <= 1:
        return bool(items) and (
            (items[0].kind == "frac" and not items[0].left)
            or (items[0].kind == "text" and " " in items[0].text.strip()))
    if all(n.kind == "sym" and (n.text.isdigit() or n.text in ".,") for n in items):
        return False
    if any(n.text == "/" for n in items):
        return True
    depth = 0
    atoms = 0                           # factors at the top level
    for k, node in enumerate(items):
        inner = node.items[0] if node.kind == "script" and node.items else node
        if inner.cls == "close" and inner.text != "!":
            depth -= 1
            continue
        if depth == 0:
            if inner.cls in ("rel", "punct") or (inner.cls == "bin" and k):
                return True
            if inner.cls == "op" and not den:
                return True
            atoms += inner.cls != "open" or not _is_call(items, k)
        if inner.cls == "open":
            depth += 1
    if not den:
        return False
    if items[0].text in ("∂", "d") or (
            items[0].kind == "script" and items[0].items[0].text in ("∂", "d")):
        return atoms > 2
    return atoms > 1


def _frac(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    num, den = node.sup or [], node.sub or []
    stacked = ctx.mode != "L" and (
        node.style == "d" or (ctx.mode == "D" and node.style != "t"))
    if not stacked:
        n, d = _flat(num, ctx.tight), _flat(den, ctx.tight)
        if node.n:
            return _Box([f"C({n}, {d})" if node.left else f"({n}; {d})"]), "ord", "close"
        if _needs_parens(num, False):
            n = f"({n})"
        if _needs_parens(den, True):
            d = f"({d})"
        return _Box([f"{n}/{d}"]), "inner", "inner"
    inner = _Ctx("T", ctx.tight)
    top, bottom = _row(num, inner), _row(den, inner)
    w = max(top.w, bottom.w)
    if node.n:                          # binomial: no bar
        body = _vcat([top, _Box([" " * w]), bottom], top.h)
        if node.left:
            return _enclose(node.left, body, node.right), "open", "close"
        return body, "inner", "inner"
    bar = _Box(["─" * (w + 2)])
    return _vcat([top, bar, bottom], top.h), "inner", "inner"


def _sqrt(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    index = _compact(node.sup, _SUP) if node.sup else ""
    if index is None:
        index = _flat(node.sup or [], True)
    sign = {"³": "∛", "⁴": "∜"}.get(index, index + "√")
    left = "inner" if len(sign) > 1 else "ord"     # 2 ⁵√x, not 2⁵√x
    body = _row(node.items, ctx)
    text = body.rows[0]
    if body.h == 1:
        if text_width(text) <= 1 or text.isdigit() or _enclosed(text) or (
                len(node.items) == 1 and node.items[0].kind in ("sym", "script")
                and " " not in text and "^" not in text and "_" not in text):
            return _Box([sign + text]), left, "inner"
        if ctx.mode != "D":
            return _Box([f"{sign}({text})"]), left, "inner"
        pad = " " * text_width(sign)
        return _Box([pad + "_" * body.w, sign + text], 1), left, "inner"
    pad = text_width(sign)
    rows = [" " * pad + "┌" + "─" * (body.w + 1)]
    for k, r in enumerate(body.rows):
        head = sign if k == body.h - 1 else " " * pad
        rows.append(head + "│" + r + " ")
    return _Box(rows, body.base + 1), left, "inner"


def _accent(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    mark = node.text
    body = _row(node.items, ctx)
    cls = node.items[0].cls if len(node.items) == 1 else "ord"
    if cls not in ("ord", "op", "rel"):
        cls = "ord"
    text = body.rows[0]
    per_char = mark in "\u0305\u0332\u0336"
    if body.h == 1 and (ctx.mode != "D" or body.w <= 1 or mark in "\u0332\u0336"):
        if mark in "\u0304\u0305":
            mark = "\u0304" if body.w == 1 else "\u0305"
            per_char = True
        if per_char and body.w > 1:
            text = "".join(c if c == " " else c + mark for c in text)
        elif text:
            head = {"ı": "i", "ȷ": "j"}.get(text[0], text[0])
            text = unicodedata.normalize("NFC", head + text[1:] + mark)
        return _Box([text]), cls, cls
    w = body.w
    over = {
        "\u0305": "_" * w, "\u0304": "_" * w, "\u20d7": "─" * (w - 1) + "→",
        "\u20d6": "←" + "─" * (w - 1), "\u20e1": "←" + "─" * (w - 2) + "→",
        "\u0302": "^", "\u0303": "~", "\u0307": ".", "\u0308": "..",
    }.get(mark, " ")
    if per_char and mark != "\u0305":
        return body, cls, cls
    return _vcat([_Box([over[:w]]), body], body.base + 1), cls, cls


def _brace(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    body = _row(node.items, ctx)
    if ctx.mode != "D":
        return body, "ord", "ord"
    w = max(body.w, 3)
    left, right = (w - 1) // 2 - 1, w - (w - 1) // 2 - 2
    if node.text == "under":
        line = "╰" + "─" * left + "┬" + "─" * right + "╯"
        return _vcat([body, _Box([line])], body.base), "ord", "ord"
    line = "╭" + "─" * left + "┴" + "─" * right + "╮"
    return _vcat([_Box([line]), body], body.base + 1), "ord", "ord"


def _arrow(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    top, bottom = _flat(node.sup or [], True), _flat(node.sub or [], True)
    if ctx.mode != "D":
        shaft = f"─{top}" if top else "─"
        return _Box([f"{node.left}{shaft}─{node.right}"]), "rel", "rel"
    w = max(text_width(top), text_width(bottom)) + 2
    shaft = "─" * (w - len(node.left) - len(node.right))
    parts = [_Box([node.left + shaft + node.right])]
    if top:
        parts.insert(0, _Box([top]))
    if bottom:
        parts.append(_Box([bottom]))
    return _vcat(parts, int(bool(top))), "rel", "rel"


def _matrix(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    kind = node.text
    is_align = kind not in _MATRIX_DELIMS and kind != "substack"
    rows = [r for r in node.rows if r is not None]
    if ctx.mode == "L":
        sep = " " if not is_align and kind != "substack" else ""
        if kind.endswith("cases"):
            sep = "  "
        lines = [sep.join(t for t in (
            (_flat(c, ctx.tight) if not (is_align and j % 2) else
             _row(c, ctx, "ord").rows[0])
            for j, c in enumerate(r)) if t) for r in rows]
        text = ("; " if kind != "substack" else ", ").join(x for x in lines if x)
        left, right = node.left, node.right
        if kind in ("matrix", "smallmatrix", "array") and not node.n:
            left, right = "[", "]"
        elif kind.endswith("cases"):
            left, right = "{ ", " }"
        return _Box([left + text + right]), "open", "close"
    if is_align:
        return _align(node.rows, ctx), "ord", "ord"
    cell_ctx = _Ctx("T", ctx.tight)
    cells = [[_row(c, cell_ctx) for c in r] for r in rows]
    ncol = max((len(r) for r in cells), default=0)
    if not ncol:
        return _Box([""]), "ord", "ord"
    cols, bars = _column_spec(node.spec, ncol)
    if kind.endswith("cases"):
        cols = ["l"] * ncol
    sep = "  " if kind != "substack" else ""
    body = _grid(cells, cols, [sep] * ncol, node.rows, bars)
    if kind.endswith("cases"):
        pad = _Box([" "])
        body = _hcat([pad, body] if node.left else [body, pad])
    box = _enclose(node.left, body, node.right)
    left = "inner" if node.left in ("|", "‖") else "open" if node.left else "ord"
    return box, left, "close" if node.right else "ord"


def _column_spec(spec: str, ncol: int) -> tuple[list[str], set[int]]:
    cols: list[str] = []
    bars: set[int] = set()
    for c in re.sub(r"[@!pmb]\{[^{}]*\}", "", spec):
        if c == "|":
            bars.add(len(cols))
        elif c in "lcr":
            cols.append(c)
    return (cols + ["c"] * ncol)[:ncol], bars


def _grid(cells: list[list[_Box]], cols: list[str], seps: list[str],
          marks: list | None = None, bars: set[int] | frozenset = frozenset()
          ) -> _Box:
    """Columns of boxes. ``seps[j]`` goes before column j. A None in ``marks``
    is a rule between rows, and ``bars`` are the columns with one before them."""
    widths = [max((r[j].w for r in cells if j < len(r)), default=0)
              for j in range(len(cols))]

    def before(j: int) -> str:
        if j in bars:
            return " │ " if j else "│ "
        return seps[j] if j else ""

    tail = " │" if len(cols) in bars else ""
    lines: list[str] = []
    rule = "".join(before(j).replace(" ", "─").replace("│", "┼") + "─" * w
                   for j, w in enumerate(widths))
    rule += tail.replace(" ", "─").replace("│", "┤")
    at = last = 0
    seen = False                        # the last line is a row, not a rule
    for mark in marks if marks is not None else cells:
        if mark is None:
            lines.append(rule)
            seen = False
            continue
        row = cells[at]
        at += 1
        boxes: list[_Box] = []
        for j, w in enumerate(widths):
            if before(j):
                boxes.append(_Box([before(j)]))
            cell = row[j] if j < len(row) else _Box([""])
            boxes.append(_Box([_fit(r, w, cols[j]) for r in cell.rows], cell.base))
        if tail:
            boxes.append(_Box([tail]))
        line = _hcat(boxes)
        if seen and max(line.h, last) > 1:
            lines.append(" " * text_width(rule))
        lines += line.rows
        seen, last = True, line.h
    return _Box(lines or [""], max(0, (len(lines) - 1) // 2))


def _tag(row: list) -> str:
    return next((n.text for cell in row for n in cell if n.kind == "tag"), "")


def _align(rows: list, ctx: _Ctx) -> _Box:
    """Aligned equations: right- and left-aligned column pairs."""
    rows = [r for r in rows if r is not None]
    cells = [[_row(c, ctx, "ord" if j % 2 else None) for j, c in enumerate(r)]
             for r in rows]
    ncol = max((len(r) for r in cells), default=1)
    cols = ["r" if j % 2 == 0 and ncol > 1 else "l" for j in range(ncol)]
    seps = ["" if j % 2 else "    " for j in range(ncol)]
    if any(_tag(r) for r in rows):
        for r, src in zip(cells, rows):
            r += [_Box([""])] * (ncol - len(r))
            r.append(_Box([f"({_tag(src)})" if _tag(src) else ""]))
        cols.append("l")
        seps.append("    ")
    return _grid(cells, cols, seps)


def _layout(node: _Node, ctx: _Ctx) -> tuple[_Box, str, str]:
    """A node's box and the classes its left and right neighbours see."""
    kind = node.kind
    if kind == "big" and node.n:
        return _tall(node.text, node.n, node.base), node.cls, node.cls
    if kind in ("sym", "text", "big"):
        return _Box([node.text]), node.cls, node.cls
    if kind == "group":
        return _row(node.items, ctx), node.cls, node.cls
    if kind == "script":
        return _script(node, ctx)
    if kind == "frac":
        return _frac(node, ctx)
    if kind == "sqrt":
        return _sqrt(node, ctx)
    if kind == "accent":
        return _accent(node, ctx)
    if kind == "brace":
        return _brace(node, ctx)
    if kind == "arrow":
        return _arrow(node, ctx)
    if kind == "matrix":
        return _matrix(node, ctx)
    if kind == "delim":
        for inner in node.items:
            if inner.kind == "matrix":
                inner.n = 1             # it has its delimiters already
        body = _row(node.items, ctx)
        left = "open" if node.left else "ord"
        if body.h > 1 and node.left in ("|", "‖"):
            left = "inner"
        return _enclose(node.left, body, node.right), left, "close"
    if kind == "boxed":
        body = _row(node.items, ctx)
        if ctx.mode != "D" and body.h == 1:
            return _Box([f"[{body.rows[0]}]"], 0), "ord", "ord"
        line = "─" * (body.w + 2)
        rows = [f"┌{line}┐", *(f"│ {r} │" for r in body.rows), f"└{line}┘"]
        return _Box(rows, body.base + 1), "ord", "ord"
    return _Box([""]), "ord", "ord"


# -- fitting a width ------------------------------------------------------------

_CONTINUATION = 4


def _wrap_text(text: str, width: int) -> list[str]:
    """Break one long line at spaces, or anywhere when a word is too long."""
    lines: list[str] = []
    cur = ""
    for word in re.findall(r"\S+\s*", text):
        if cur and text_width(cur) + text_width(word.rstrip()) > width:
            lines.append(cur.rstrip())
            cur = " " * min(_CONTINUATION, width // 4)
        for ch in word:
            if text_width(cur) + char_width(ch) > width and not ch.isspace():
                lines.append(cur)
                cur = ""
            cur += ch
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def _broken(items: list, width: int) -> list[_Box]:
    """One equation as lines that fit, broken before relations, else before
    binary operators, else after commas."""
    entries = _entries(items, _Ctx())
    out: list[_Box] = []
    start = 0
    while start < len(entries):
        indent = _CONTINUATION if start else 0
        used, end = indent, start
        while end < len(entries):
            e = entries[end]
            used += e.box.w + (e.gap if end > start else 0)
            if used > width:
                break
            end += 1
        if end < len(entries):
            choices = range(end, start, -1)
            for ok in (
                lambda k: entries[k].left == "rel" and k > start + 1,
                lambda k: entries[k].left == "bin",
                lambda k: entries[k - 1].right == "punct",
            ):
                cut = next((k for k in choices if ok(k)), None)
                if cut:
                    end = cut
                    break
            else:
                text = _flat(items)
                return [_Box([ln]) for ln in _wrap_text(text, width)]
        line = entries[start:end]
        lead = [_Box([" " * indent])] if indent else []
        line = [_Entry(e.box, e.left, e.right, e.gap if k else 0)
                for k, e in enumerate(line)]
        out.append(_hcat([*lead, _join(line)]))
        start = end
    return out


def _stack_lines(boxes: list[_Box]) -> list[str]:
    rows: list[str] = []
    last = 1
    for b in boxes:
        if rows and max(b.h, last) > 1:
            rows.append("")
        rows += b.rows
        last = b.h
    return rows


def _equations(row: list) -> list[list]:
    """The equations of an aligned row, each from a pair of its cells."""
    pairs = [[n for cell in row[j:j + 2] for n in cell if n.kind != "tag"]
             for j in range(0, len(row), 2)]
    return [p for p in pairs if p] or [[]]


def _display_rows(src: str) -> list:
    """The rows of a display formula, with an outer environment removed."""
    rows = _Parser(src).table(top=True)
    while len(rows) == 1 and rows[0] is not None and len(rows[0]) == 1:
        cell = [n for n in rows[0][0] if n.kind not in ("space",)]
        if len(cell) != 1 or cell[0].kind != "matrix" \
                or cell[0].text in _MATRIX_DELIMS or cell[0].text == "substack":
            break
        rows = cell[0].rows
    return [r for r in rows if r is not None and any(r)]


@lru_cache(maxsize=256)
def render_display(src: str, width: int) -> tuple[str, ...]:
    """Lay out a display formula in at most ``width`` columns."""
    rows = _display_rows(src)
    if not rows:
        return ()
    lines = None
    if len(rows) > 1 or len(rows[0]) > 1 or _tag(rows[0]):
        box = _align(rows, _Ctx())
        if box.w <= width:
            lines = box.rows
    if lines is None:
        boxes: list[_Box] = []
        for row in rows:
            equations = _equations(row)
            if _tag(row):
                equations[-1] += [_Node("space", n=4),
                                  _Node("text", text=f"({_tag(row)})")]
            for items in equations:
                boxes += _broken(items, width)
        lines = _stack_lines(boxes)
    lines = [ln.rstrip() for ln in lines]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return tuple(lines)


@lru_cache(maxsize=1024)
def render_inline(src: str) -> str:
    """Write a formula on one line."""
    parts = []
    for row in _display_rows(src):
        parts.append("  ".join(_flat(e).strip() for e in _equations(row)))
    return "; ".join(p for p in parts if p)
