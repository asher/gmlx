"""Tripwire for example notebooks under examples/: valid nbformat 4 JSON, pure
ASCII, clean empty outputs, parseable Python code cells, basic house-style
markdown checks, folder README coverage, and links from docs/*.md.
CPU-only; no model."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES = _ROOT / "examples"
_DOCS = _ROOT / "docs"
_EXPECTED_NOTEBOOKS = {
    "examples/capture/control-vectors.ipynb",
    "examples/capture/concise-thinking-lora.ipynb",
    "examples/capture/false-premise-probe.ipynb",
    "examples/rl/rlvr-and-dpo.ipynb",
    "examples/rl/multiturn-env-rlvr.ipynb",
    "examples/rl/adapter-types-and-cvec-rl.ipynb",
    "examples/rl/decision-steering-lora.ipynb",
    "examples/rl/metal-kernel-rlvr.ipynb",
}


def _notebooks() -> list[Path]:
    return sorted(_EXAMPLES.glob("*/*.ipynb"))


def _prose_lines(source: str):
    in_fence = False
    for i, line in enumerate(source.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            yield i, line


def test_expected_notebooks_present():
    found = {p.relative_to(_ROOT).as_posix() for p in _notebooks()}
    assert _EXPECTED_NOTEBOOKS <= found, (
        f"missing expected notebooks: {sorted(_EXPECTED_NOTEBOOKS - found)}"
    )


@pytest.mark.parametrize(
    "path", _notebooks(), ids=lambda p: p.relative_to(_ROOT).as_posix()
)
def test_notebook_structure_and_style(path: Path):
    rel = path.relative_to(_ROOT).as_posix()
    raw = path.read_bytes()
    assert raw.isascii(), f"{rel}: contains non-ASCII bytes"
    nb = json.loads(raw.decode("utf-8"))
    assert nb.get("nbformat") == 4, f"{rel}: expected nbformat 4"
    cells = nb.get("cells")
    assert isinstance(cells, list) and cells, f"{rel}: missing cells"

    seen_ids: set[str] = set()
    for idx, cell in enumerate(cells):
        cid = cell.get("id")
        assert isinstance(cid, str) and cid, f"{rel} cell {idx}: missing id"
        assert cid not in seen_ids, f"{rel} cell {idx}: duplicate id {cid!r}"
        seen_ids.add(cid)

        src = "".join(cell.get("source", ()))
        ctype = cell.get("cell_type")
        if ctype == "code":
            assert cell.get("outputs") == [], f"{rel} {cid}: outputs must be empty"
            assert cell.get("execution_count") is None, (
                f"{rel} {cid}: execution_count must be null"
            )
            ast.parse(src, filename=f"{rel}:{cid}")
        elif ctype == "markdown":
            for lineno, line in _prose_lines(src):
                nocode = re.sub(r"`[^`]*`", "", line)
                assert "**" not in nocode, f"{rel} {cid}:{lineno}: bold emphasis"
                assert " -- " not in nocode, f"{rel} {cid}:{lineno}: dash aside"


@pytest.mark.parametrize("folder", ("capture", "rl"))
def test_notebook_folder_readme_lists_every_notebook(folder: str):
    readme_path = _EXAMPLES / folder / "README.md"
    assert readme_path.is_file(), f"missing {readme_path.relative_to(_ROOT)}"
    text = readme_path.read_text(encoding="utf-8")
    assert text.isascii(), f"{readme_path.relative_to(_ROOT)}: non-ASCII bytes"
    names = sorted(p.name for p in (_EXAMPLES / folder).glob("*.ipynb"))
    missing = [n for n in names if f"`{n}`" not in text]
    assert not missing, f"{readme_path.relative_to(_ROOT)}: missing {missing}"


def test_docs_link_every_notebook():
    docs_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(_DOCS.glob("*.md"))
    )
    missing = []
    for p in _notebooks():
        rel = p.relative_to(_ROOT).as_posix()
        url = f"https://github.com/asher/gmlx/blob/main/{rel}"
        if url not in docs_text:
            missing.append(rel)
    assert not missing, f"notebooks not linked from docs/*.md: {missing}"
