#!/usr/bin/env python3
"""Tripwire for `docs/config.md`: every embedded YAML example must parse,
and the complete examples (first line `# doctest: build`) must build + validate
through the real loader - so a renamed key or changed default can't silently drift
the reference from the code. CPU-only; no model, no server."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

pytest.importorskip("yaml")
import yaml  # noqa: E402

from gmlx import config  # noqa: E402

_DOC = Path(__file__).resolve().parent.parent / "docs" / "config.md"
_FAMILY_DOC = _DOC.parent / "family-defaults.md"
_FENCE = re.compile(r"```yaml\n(.*?)```", re.DOTALL)


def _yaml_blocks() -> list:
    if not _DOC.is_file():
        return []
    return _FENCE.findall(_DOC.read_text())


def test_doc_exists():
    assert _DOC.is_file(), f"missing {_DOC}"


def test_has_yaml_examples():
    assert _yaml_blocks(), "no ```yaml examples found - extractor or doc drifted"


@pytest.mark.parametrize("block", _yaml_blocks())
def test_every_yaml_block_parses(block):
    """No syntactically broken YAML in the reference."""
    doc = yaml.safe_load(block)
    assert doc is None or isinstance(doc, (dict, list))


def test_full_config_examples_build_cleanly():
    """Blocks marked `# doctest: build` go through the real build_config under
    warnings-as-errors: an unknown/typo'd key (which the loader would warn about)
    fails the test, and so does any structural validation error."""
    built = 0
    for block in _yaml_blocks():
        if not block.lstrip().startswith("# doctest: build"):
            continue
        doc = yaml.safe_load(block)
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # a typo'd key warning -> failure
            cfg = config.build_config(doc)
        assert isinstance(cfg, config.ServerCfg)
        built += 1
    assert built >= 1, "no `# doctest: build` example found to validate"


# --- drift tests: the doc's key tables / family table mirror the code ---

def _render_group(group: dict) -> str:
    """The doc family table's value renderer - must match how the table was
    generated so a value change in profiles.py fails this test. A pipe is
    escaped so that it does not split the Markdown cell, and angle brackets
    so that a token such as <think:x> is not read as an HTML tag."""
    parts = [f"{k}={v}" for k, v in (group.get("sampling") or {}).items()]
    parts += [f"{k}={v}"
              for k, v in (group.get("chat_template_kwargs") or {}).items()]
    out = " ".join(parts).replace("|", "\\|")
    return out.replace("<", "&lt;").replace(">", "&gt;")


def _intent_change(fam: str, name: str) -> dict:
    """The values that an intent sets differently from the family base."""
    import gmlx.gen.profiles as fp
    base = fp.groups_for(fam)
    missing = object()
    return {blk: {k: v for k, v in vals.items()
                  if base.get(blk, {}).get(k, missing) != v}
            for blk, vals in fp.groups_for(fam, name).items()}


def test_family_table_in_sync_with_profiles_py():
    """Every family row in the doc table is regenerated from profiles.describe()
    and must appear verbatim - a changed base value, arch list, or intent delta
    in code fails here until the doc row is updated. An intent cell lists only
    what the intent changes, and an intent that changes nothing is left out."""
    import gmlx.gen.profiles as fp
    doc = _FAMILY_DOC.read_text()
    for row in fp.describe():
        fam = row["family"]
        arches = ", ".join(f"`{a}`" for a in row["arches"]) or "(anything else)"
        base = _render_group(row["base"])
        own = fp.FAMILIES[fam]["intents"]
        changes = {n: _render_group(_intent_change(fam, n)) for n in sorted(own)}
        ints = "; ".join(f"`@{n}`: {c}" for n, c in changes.items() if c) or "-"
        line = f"| `{fam}` | {arches} | {base} | {ints} |"
        assert line in doc, f"family table row drifted for {fam!r}:\n{line}"


def _param_reference_ticks() -> set:
    """All `backticked` tokens in the sampling, load and cache sections."""
    doc = _DOC.read_text()
    body = doc.split("\n## Sampling\n", 1)[1].split("\n## Voice\n", 1)[0]
    ticks = set(re.findall(r"`([A-Za-z_0-9.]+)`", body))
    # Key headings carry their block path (`sampling.temperature`), so the
    # last segment is the key itself.
    return ticks | {t.rsplit(".", 1)[-1] for t in ticks}


def test_sampling_keys_documented():
    missing = set(config.SAMPLING_KEYS) - _param_reference_ticks()
    assert not missing, f"sampling keys missing from the docs: {sorted(missing)}"


def test_load_keys_documented():
    ticks = _param_reference_ticks()
    missing = set(config.LOAD_ENV) - ticks
    assert not missing, f"load keys missing from the docs: {sorted(missing)}"


_ENV_DOC = Path(__file__).resolve().parent.parent / "docs" / "env-vars.md"


def _env_names() -> set:
    return (set(config.LOAD_ENV.values()) | set(config.CACHE_ENV.values())
            | set(config.CACHE_DISK_ENV.values()))


def test_env_names_owned_by_env_vars_doc():
    """The env names behind the load and cache keys live in docs/env-vars.md
    and nowhere in docs/config.md: one owner per fact."""
    env_ticks = set(re.findall(r"`([A-Z_0-9]+)`", _ENV_DOC.read_text()))
    missing = _env_names() - env_ticks
    assert not missing, f"env vars missing from env-vars.md: {sorted(missing)}"
    doc = _DOC.read_text()
    leaked = {n for n in _env_names() if re.search(rf"\b{n}\b", doc)}
    assert not leaked, f"env names must not appear in config.md: {sorted(leaked)}"


def test_cache_keys_documented():
    ticks = _param_reference_ticks()
    missing = set(config.CACHE_ENV) - ticks
    assert not missing, f"cache keys missing from the docs: {sorted(missing)}"
    missing_disk = set(config.CACHE_DISK_ENV) - ticks
    assert not missing_disk, f"cache disk keys missing: {sorted(missing_disk)}"


def test_builtin_intents_documented():
    """Every addressable built-in intent is named in the profiles section."""
    import gmlx.gen.profiles as fp
    doc = _DOC.read_text()
    for name in fp.BUILTIN_INTENTS:
        assert f"@{name}" in doc, f"intent @{name} not documented"


# --- yaml blocks in the split-out references must still parse ---

_PARSE_DOCS = ["api.md", "services.md", "chat.md", "menubar.md", "env-vars.md",
               "container-images.md"]


@pytest.mark.parametrize("name", _PARSE_DOCS)
def test_split_docs_yaml_parses(name):
    path = _DOC.parent / name
    assert path.is_file(), f"missing {path}"
    for block in _FENCE.findall(path.read_text()):
        doc = yaml.safe_load(block)
        assert doc is None or isinstance(doc, (dict, list))


@pytest.mark.parametrize("name,min_blocks", [("chat.md", 1), ("menubar.md", 1),
                                             ("decisions.md", 1), ("cluster.md", 1),
                                             ("launch-container.md", 2),
                                             ("container-access.md", 3),
                                             ("launch-agents.md", 3),
                                             ("agent-examples.md", 3)])
def test_client_docs_examples_build_cleanly(name, min_blocks):
    """chat.md (theme/themes), menubar.md (talk.push_to_talk_modifier),
    decisions.md (server.systemone), cluster.md (cluster), launch-container.md
    and container-access.md (launch), launch-agents.md and agent-examples.md
    (launch.agents) hold config keys, so their examples go through
    build_config too."""
    blocks = _FENCE.findall((_DOC.parent / name).read_text())
    assert len(blocks) >= min_blocks, f"{name} yaml examples missing - doc drifted"
    for block in blocks:
        doc = yaml.safe_load(block)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = config.build_config(doc)
        assert isinstance(cfg, config.ServerCfg)


# --- docs/talk.md: its YAML examples are full configs and must build too ---

_TALK_DOC = Path(__file__).resolve().parent.parent / "docs" / "talk.md"


def _talk_yaml_blocks() -> list:
    if not _TALK_DOC.is_file():
        return []
    return _FENCE.findall(_TALK_DOC.read_text())


def test_talk_doc_examples_build_cleanly():
    """Every talk.md YAML example (the server stt/tts lines, the full worked
    example, the talk: reference block) goes through the real build_config
    under warnings-as-errors, so a renamed talk key or drifted default fails
    here."""
    blocks = _talk_yaml_blocks()
    assert len(blocks) >= 2, "talk.md yaml examples missing - doc drifted"
    for block in blocks:
        doc = yaml.safe_load(block)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = config.build_config(doc)
        assert isinstance(cfg, config.ServerCfg)


# --- docs/assistant.md: its YAML examples are full configs and must build too ---

_ASSISTANT_DOC = Path(__file__).resolve().parent.parent / "docs" / "assistant.md"


def _assistant_yaml_blocks() -> list:
    if not _ASSISTANT_DOC.is_file():
        return []
    return _FENCE.findall(_ASSISTANT_DOC.read_text())


def test_assistant_doc_examples_build_cleanly():
    """Every assistant.md YAML example (the assistant: block reference and the
    served-assistants config) goes through the real build_config under
    warnings-as-errors, so a renamed assistant key or drifted default fails
    here."""
    blocks = _assistant_yaml_blocks()
    assert len(blocks) >= 2, "assistant.md yaml examples missing - doc drifted"
    for block in blocks:
        doc = yaml.safe_load(block)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = config.build_config(doc)
        assert isinstance(cfg, config.ServerCfg)
