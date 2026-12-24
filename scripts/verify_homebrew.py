#!/usr/bin/env python3
"""Verify a gmlx Homebrew formula locally in an isolated scratch prefix.

  python scripts/verify_homebrew.py --formula path/to/Formula/gmlx.rb
  python scripts/verify_homebrew.py --version 0.5.14

Checks Ruby syntax, optional read-only `brew style`, every formula and
resource SHA-256, an offline install of the formula's pinned files into a
fresh scratch virtualenv (never modifying `/opt/homebrew`), the formula's
smoke imports and GPU metallib load, and a scratch ComfyUI node pack
install/status/uninstall using temporary `XDG_DATA_HOME` and
`GMLX_COMFY_SETTINGS`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = "all,video"

_URL_RE = re.compile(r'^  url\s+"([^"]+)"', re.M)
_SHA_RE = re.compile(r'^  sha256\s+"([0-9a-f]{64})"', re.M)
_PY_RE = re.compile(r'^  depends_on\s+"python@([0-9]+\.[0-9]+)"', re.M)
_RES_RE = re.compile(
    r'resource\s+"([^"]+)"\s+do\s+'
    r'url\s+"([^"]+)"\s+'
    r'sha256\s+"([0-9a-f]{64})"\s+'
    r'end',
    re.S,
)


@dataclasses.dataclass(frozen=True)
class FormulaAsset:
    name: str
    url: str
    sha256: str

    @property
    def filename(self) -> str:
        parsed = urllib.parse.urlparse(self.url)
        name = Path(parsed.path).name
        if not name:
            raise ValueError(f"cannot infer filename from URL: {self.url}")
        return name


@dataclasses.dataclass(frozen=True)
class FormulaSpec:
    source: FormulaAsset
    python_version: str
    resources: tuple[FormulaAsset, ...]


def parse_formula(text: str) -> FormulaSpec:
    """Parse source, Python dependency and hashed resources from ``gmlx.rb``."""
    m_url = _URL_RE.search(text)
    m_sha = _SHA_RE.search(text)
    m_py = _PY_RE.search(text)
    if not (m_url and m_sha and m_py):
        raise ValueError(
            "formula is missing top-level url, sha256 or python@X.Y dependency"
        )
    source = FormulaAsset("gmlx", m_url.group(1), m_sha.group(1))
    resources = tuple(
        FormulaAsset(m.group(1), m.group(2), m.group(3))
        for m in _RES_RE.finditer(text)
    )
    if not resources:
        raise ValueError("formula has no resource blocks")
    return FormulaSpec(source=source, python_version=m_py.group(1), resources=resources)


def _download_one(asset: FormulaAsset, dest_dir: Path) -> Path:
    dest = dest_dir / asset.filename
    parsed = urllib.parse.urlparse(asset.url)
    if parsed.scheme == "file":
        data = Path(urllib.request.url2pathname(parsed.path)).read_bytes()
    else:
        with urllib.request.urlopen(asset.url, timeout=120) as resp:
            data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != asset.sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {asset.name} ({asset.filename}): "
            f"got {got}, expected {asset.sha256}"
        )
    dest.write_bytes(data)
    return dest


def download_assets(spec: FormulaSpec, dest_dir: Path, *, workers: int = 8) -> Path:
    """Download and SHA-256 verify the source sdist and all resources."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    all_assets = [spec.source, *spec.resources]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_one, a, dest_dir): a for a in all_assets}
        src_path: Path | None = None
        for fut in concurrent.futures.as_completed(futs):
            asset = futs[fut]
            path = fut.result()
            if asset == spec.source:
                src_path = path
    assert src_path is not None
    return src_path


def _check_ruby_and_style(formula: Path, *, skip_style: bool) -> None:
    if shutil.which("ruby"):
        subprocess.run(["ruby", "-c", str(formula)], check=True)
    if not skip_style and shutil.which("brew"):
        env = dict(os.environ, HOMEBREW_NO_AUTO_UPDATE="1")
        subprocess.run(["brew", "style", str(formula)], env=env, check=True)


def _unpack_sdist(sdist: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(sdist, "r:*") as tf:
        tf.extractall(dest, filter="data")
    dirs = [p for p in dest.iterdir() if p.is_dir()]
    if len(dirs) != 1:
        raise RuntimeError(f"expected one directory inside {sdist}, got {dirs}")
    return dirs[0]


def verify_isolated_install(
    spec: FormulaSpec,
    dist_dir: Path,
    sdist: Path,
    tmp_dir: Path,
    *,
    expect_version: str = "",
) -> None:
    """Install formula resources offline into a scratch venv and run smoke checks."""
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv is required on PATH to create the scratch virtualenv")

    venv = tmp_dir / "venv"
    py = venv / "bin" / "python"
    gmlx_bin = venv / "bin" / "gmlx"
    build_dir = _unpack_sdist(sdist, tmp_dir / "src")

    # Isolated environment: never leak live XDG, ComfyUI, pip, uv or PYTHONPATH paths.
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
        and not k.startswith(("PIP_", "UV_", "XDG_"))
    }
    clean_env["XDG_DATA_HOME"] = str(tmp_dir / "xdg")
    clean_env["XDG_CONFIG_HOME"] = str(tmp_dir / "xdg-config")
    clean_env["XDG_CACHE_HOME"] = str(tmp_dir / "xdg-cache")
    clean_env["GMLX_COMFY_SETTINGS"] = str(tmp_dir / "comfyui.json")

    subprocess.run(
        [uv, "venv", str(venv), "--python", spec.python_version, "--seed"],
        cwd=tmp_dir,
        env=clean_env,
        check=True,
    )
    pip = [str(py), "-m", "pip"]
    offline = [
        "install",
        "--no-index",
        f"--find-links={dist_dir}",
        "--no-build-isolation",
    ]
    subprocess.run([*pip, *offline, "setuptools"], cwd=tmp_dir, env=clean_env, check=True)
    subprocess.run(
        [*pip, *offline, f"{build_dir}[{EXTRAS}]"],
        cwd=tmp_dir,
        env=clean_env,
        check=True,
    )
    subprocess.run([*pip, "check"], cwd=tmp_dir, env=clean_env, check=True)

    ver_out = subprocess.run(
        [str(gmlx_bin), "--version"],
        cwd=tmp_dir,
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if expect_version and expect_version not in ver_out:
        raise RuntimeError(
            f"gmlx --version printed {ver_out!r}, expected {expect_version!r}"
        )

    smoke = (
        "import mlx_kquant as kq, gmlx._vendor.mlx_vlm.utils, gmlx.commands.cli; "
        "assert kq.metallib_loads(), 'mlx_kquant metallib did not load'"
    )
    subprocess.run([str(py), "-c", smoke], cwd=tmp_dir, env=clean_env, check=True)

    # ComfyUI node pack install/status/uninstall in the scratch folder only.
    comfy = tmp_dir / "ComfyUI"
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "main.py").write_text("")
    pre_proc = subprocess.run(
        [str(gmlx_bin), "comfyui", "status", "--json"],
        cwd=tmp_dir,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    try:
        tested = json.loads(pre_proc.stdout)["comfyui_tested"]
    except (ValueError, KeyError) as exc:
        raise RuntimeError(
            f"gmlx comfyui status --json failed (rc={pre_proc.returncode}): "
            f"stdout={pre_proc.stdout!r} stderr={pre_proc.stderr!r}"
        ) from exc
    (comfy / "comfyui_version.py").write_text(f'__version__ = "{tested}"\n')

    subprocess.run(
        [str(gmlx_bin), "comfyui", "install", "--comfyui-dir", str(comfy)],
        cwd=tmp_dir,
        env=clean_env,
        check=True,
    )
    pack = comfy / "custom_nodes" / "comfyui-gmlx"
    if not (pack / "__init__.py").is_file():
        raise RuntimeError(f"ComfyUI node pack missing at {pack}")
    if not (pack / "example_workflows" / "z-image-turbo-t2i.json").is_file():
        raise RuntimeError(f"ComfyUI example workflow missing under {pack}")

    post_proc = subprocess.run(
        [str(gmlx_bin), "comfyui", "status", "--json"],
        cwd=tmp_dir,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    try:
        post = json.loads(post_proc.stdout)
    except ValueError as exc:
        raise RuntimeError(
            f"gmlx comfyui status --json after install failed (rc={post_proc.returncode}): "
            f"stdout={post_proc.stdout!r} stderr={post_proc.stderr!r}"
        ) from exc
    if post.get("copy") != "current" or post.get("problems"):
        raise RuntimeError(f"unexpected ComfyUI status after install: {post}")

    subprocess.run(
        [str(gmlx_bin), "comfyui", "uninstall"],
        cwd=tmp_dir,
        env=clean_env,
        check=True,
    )
    if pack.exists():
        raise RuntimeError(f"ComfyUI node pack still present after uninstall: {pack}")


def revert_tap_commit(tap_dir: Path, commit: str, *, push: bool = False) -> None:
    """Revert ``commit`` in ``tap_dir`` when clean and both HEAD and origin/main match."""
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=tap_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        raise RuntimeError(f"tap checkout {tap_dir} has uncommitted changes; refusing to revert")
    subprocess.run(["git", "fetch", "origin", "main"], cwd=tap_dir, check=True)
    local_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=tap_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    remote_head = subprocess.run(
        ["git", "rev-parse", "origin/main"],
        cwd=tap_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if local_head != commit or remote_head != commit:
        raise RuntimeError(
            f"tap HEAD ({local_head}) or origin/main ({remote_head}) does not match "
            f"{commit}; refusing to revert"
        )
    subprocess.run(["git", "revert", "--no-edit", commit], cwd=tap_dir, check=True)
    if push:
        subprocess.run(["git", "push", "origin", "HEAD:main"], cwd=tap_dir, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--formula", type=Path, help="path to a Formula/gmlx.rb file")
    src.add_argument(
        "--version",
        help="released gmlx version on PyPI; generates a temporary formula first",
    )
    ap.add_argument(
        "--python",
        default="3.13",
        help="Homebrew python@X.Y when generating from --version (default: 3.13)",
    )
    ap.add_argument(
        "--skip-style",
        action="store_true",
        help="skip `brew style` check",
    )
    ap.add_argument(
        "--tap-dir",
        type=Path,
        default=None,
        help="optional homebrew-gmlx checkout to revert if verification fails",
    )
    ap.add_argument(
        "--commit",
        default="",
        help="tap commit SHA to revert with --tap-dir on failure",
    )
    ap.add_argument(
        "--push-revert",
        action="store_true",
        help="push the revert commit to origin/main when --tap-dir reverts",
    )
    a = ap.parse_args(argv)
    if bool(a.tap_dir) != bool(a.commit):
        ap.error("--tap-dir and --commit must be passed together")
    if a.push_revert and not a.tap_dir:
        ap.error("--push-revert requires --tap-dir and --commit")

    with tempfile.TemporaryDirectory(prefix="gmlx-brew-verify-") as tmp:
        tmp_path = Path(tmp)
        if a.version:
            formula = tmp_path / "gmlx.rb"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "brew_formula.py"),
                    a.version,
                    "--python",
                    a.python,
                    "-o",
                    str(formula),
                ],
                check=True,
            )
            expect_ver = a.version
        else:
            formula = a.formula.resolve()
            expect_ver = ""

        try:
            _check_ruby_and_style(formula, skip_style=a.skip_style)
            spec = parse_formula(formula.read_text())
            dist_dir = tmp_path / "homebrew-dist"
            sdist = download_assets(spec, dist_dir)
            verify_isolated_install(
                spec,
                dist_dir,
                sdist,
                tmp_path,
                expect_version=expect_ver,
            )
        except Exception as exc:
            print(f"homebrew verification failed: {exc}", file=sys.stderr)
            if a.tap_dir and a.commit:
                revert_tap_commit(a.tap_dir, a.commit, push=a.push_revert)
            return 1

    print(
        f"homebrew formula verified in scratch prefix "
        f"({spec.source.filename}, {len(spec.resources)} resources, python@{spec.python_version})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
