"""Tests for scripts/verify_homebrew.py without network or mutating Homebrew."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "verify_homebrew.py"
_BREW = _ROOT / "scripts" / "brew_formula.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


vh = _load("_verify_homebrew", _SCRIPT)
bf = _load("_brew_formula", _BREW)


def test_parse_formula_matches_rendered_formula():
    source = {
        "name": "gmlx",
        "url": "https://files/gmlx-0.5.14.tar.gz",
        "sha256": "a" * 64,
    }
    resources = [
        {
            "name": "mlx",
            "url": "https://files/mlx-0.32.5-cp313-cp313-macosx_26_0_arm64.whl",
            "sha256": "b" * 64,
        },
        {
            "name": "mlx-kquant",
            "url": "https://files/mlx_kquant-0.6.2-cp313-cp313-macosx_26_0_arm64.whl",
            "sha256": "c" * 64,
        },
    ]
    text = bf.render(source, resources, "3.13")
    spec = vh.parse_formula(text)
    assert spec.python_version == "3.13"
    assert spec.source == vh.FormulaAsset("gmlx", source["url"], source["sha256"])
    assert [r.name for r in spec.resources] == ["mlx", "mlx-kquant"]
    assert spec.resources[1].filename == (
        "mlx_kquant-0.6.2-cp313-cp313-macosx_26_0_arm64.whl"
    )


def test_download_assets_verifies_sha256_and_rejects_mismatch(tmp_path):
    src_file = tmp_path / "src" / "gmlx-0.5.14.tar.gz"
    res_file = tmp_path / "src" / "mlx-0.32.5-cp313-cp313-macosx_26_0_arm64.whl"
    src_file.parent.mkdir()
    src_file.write_bytes(b"sdist bytes")
    res_file.write_bytes(b"wheel bytes")

    src_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()
    res_sha = hashlib.sha256(res_file.read_bytes()).hexdigest()
    spec = vh.FormulaSpec(
        source=vh.FormulaAsset("gmlx", src_file.as_uri(), src_sha),
        python_version="3.13",
        resources=(vh.FormulaAsset("mlx", res_file.as_uri(), res_sha),),
    )
    out = tmp_path / "dist"
    got_sdist = vh.download_assets(spec, out)
    assert got_sdist == out / "gmlx-0.5.14.tar.gz"
    assert (out / res_file.name).read_bytes() == b"wheel bytes"

    bad_spec = vh.FormulaSpec(
        source=spec.source,
        python_version="3.13",
        resources=(vh.FormulaAsset("mlx", res_file.as_uri(), "0" * 64),),
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        vh.download_assets(bad_spec, tmp_path / "dist-bad")


def test_revert_tap_commit_reverts_only_matching_head(tmp_path):
    remote = tmp_path / "remote.git"
    tap = tmp_path / "tap"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote), str(tap)], check=True, capture_output=True)
    for key, val in (("user.email", "test@example.com"), ("user.name", "Test")):
        subprocess.run(["git", "config", key, val], cwd=tap, check=True)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=tap, check=True, capture_output=True)
    (tap / "gmlx.rb").write_text("v1\n")
    subprocess.run(["git", "add", "gmlx.rb"], cwd=tap, check=True)
    subprocess.run(["git", "commit", "-m", "v1"], cwd=tap, check=True, capture_output=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=tap, check=True, capture_output=True)

    (tap / "gmlx.rb").write_text("v2\n")
    subprocess.run(["git", "add", "gmlx.rb"], cwd=tap, check=True)
    subprocess.run(["git", "commit", "-m", "v2"], cwd=tap, check=True, capture_output=True)
    bad = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tap, capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(["git", "push", "origin", "main"], cwd=tap, check=True, capture_output=True)

    # Mismatched commit refuses to revert.
    with pytest.raises(RuntimeError, match="refusing to revert"):
        vh.revert_tap_commit(tap, "0" * 40)

    # Matching commit reverts cleanly.
    vh.revert_tap_commit(tap, bad)
    assert (tap / "gmlx.rb").read_text() == "v1\n"

    # Dirty checkout refuses to revert.
    (tap / "gmlx.rb").write_text("dirty\n")
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        vh.revert_tap_commit(tap, bad)


def test_parse_formula_rejects_empty_resources_and_cli_rejects_half_revert():
    text = (
        'class Gmlx < Formula\n'
        '  url "https://files/gmlx-0.5.14.tar.gz"\n'
        '  sha256 "' + "a" * 64 + '"\n'
        '  depends_on "python@3.13"\n'
        'end\n'
    )
    with pytest.raises(ValueError, match="no resource blocks"):
        vh.parse_formula(text)

    with pytest.raises(SystemExit):
        vh.main(["--version", "0.5.14", "--tap-dir", "/tmp/tap"])
    with pytest.raises(SystemExit):
        vh.main(["--version", "0.5.14", "--push-revert"])
