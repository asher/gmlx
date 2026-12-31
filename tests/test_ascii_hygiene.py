#!/usr/bin/env python3
"""Tripwire for the repo ASCII policy: non-ASCII may appear only in the
allowlisted glyph modules (rendered TUI furniture, tokenizer logic, or test
fixtures), and the docs tree and the workflows must be pure ASCII.
Typography in messages, comments, and docstrings is ASCII everywhere else.
CPU-only."""
from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

# Each entry earns its place with rendered UI glyphs, glyph logic, or fixtures.
_ALLOWED = {
    "gmlx/tui/chat.py",                    # status-line middot separators
    "gmlx/commands/menubar.py",            # status dots, emoji, HIG menu ellipses
    "gmlx/tui/reasoning.py",               # braille spinner, box drawing, check mark
    "gmlx/tui/render.py",                  # markdown rules, borders, bullets
    "gmlx/tui/mathtext.py",                # math symbols, tall brackets, fraction bars
    "gmlx/tui/sessions.py",                # separators in exported markdown
    "gmlx/spinner.py",                     # braille frames
    "gmlx/talk/main.py",                   # VU-meter blocks, status glyphs
    "gmlx/assistant/memory.py",            # bullet char in list-marker-strip regex
    "gmlx/load/tokenizer.py",              # U+2581 / U+0120 tokenizer markers
    "gmlx/models/deepseek_v41/tools.py",   # fullwidth DSML tag delimiters
    "gmlx/serve/tts.py",                   # speech-text sanitizer dash/fraction glyphs
    "tests/e2e/checks.py",                 # U+FFFD degeneration detection
    "tests/tui/test_chat.py",              # asserts chat status-line separators
    "tests/tui/test_chat_e2e.py",          # asserts toolbar middot tail
    "tests/test_e2e_checks.py",            # U+FFFD fixtures
    "tests/commands/test_menubar.py",      # asserts menubar glyph labels
    "tests/tui/test_reasoning.py",         # asserts spinner/box output
    "tests/tui/test_render.py",            # asserts rendered rules; CJK width fixture
    "tests/tui/test_mathtext.py",          # asserts rendered formulas
    "tests/tui/test_mathmd.py",            # asserts rendered formulas
    "tests/serve/test_server_patches.py",  # multilingual tokenizer fixtures
    "tests/load/test_tokenizer.py",        # U+FFFD control-token / byte-level fixtures
    "tests/models/test_deepseek_v41_chat.py",  # asserts DSML and DeepSeek role tokens
    "tests/serve/test_tts.py",             # multi-script sanitizer fixtures
    "tests/systemone/_openjev_helper_ref.py",  # OpenJev helper, vendored byte for byte
    "tests/talk/test_talk_audio.py",       # asserts VU-meter block output
}


def _non_ascii_files(*dirs) -> set:
    out = set()
    for d in dirs:
        for p in sorted((_ROOT / d).rglob("*.py")):
            rel = p.relative_to(_ROOT).as_posix()
            if rel.startswith(("gmlx/_vendor/", "tests/cache/upstream/")):
                continue                 # upstream's text, kept as it shipped
            if any(b > 0x7F for b in p.read_bytes()):
                out.add(rel)
    return out


def test_code_non_ascii_only_in_glyph_allowlist():
    offenders = _non_ascii_files("gmlx", "scripts", "tests")
    crept = offenders - _ALLOWED
    assert not crept, f"non-ascii crept into: {sorted(crept)}"


def test_docs_are_pure_ascii():
    files = [_ROOT / "README.md", _ROOT / "CONTRIBUTING.md", _ROOT / "AGENTS.md"]
    files += [p for p in sorted((_ROOT / "docs").rglob("*"))
              if p.suffix in (".md", ".tape")]
    bad = [f.relative_to(_ROOT).as_posix() for f in files
           if f.is_file() and any(b > 0x7F for b in f.read_bytes())]
    assert not bad, f"non-ascii in docs: {bad}"


def test_workflows_are_pure_ascii():
    files = sorted((_ROOT / ".github").rglob("*.yml"))
    assert files
    bad = [f.relative_to(_ROOT).as_posix() for f in files
           if any(b > 0x7F for b in f.read_bytes())]
    assert not bad, f"non-ascii in workflows: {bad}"
