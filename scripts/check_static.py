#!/usr/bin/env python3
"""Run gmlx's static CI checks in one command, locally and in CI.

  python scripts/check_static.py               # all static checks (ruff, vendor, docs, timing, coverage, pyright)
  python scripts/check_static.py --deps-free   # deps-free lint checks only (CI lint job)
  python scripts/check_static.py --typed       # coverage doc and pyright only
  python scripts/check_static.py --docs        # also run mkdocs build --strict
  python scripts/check_static.py --tests       # also run top-level scanner tests and affected tests

Tools are resolved from the active Python environment first, then PATH.
Pyright also honors --pyright-venv or GMLX_PYRIGHT_VENV when installed in a
separate environment, while still type-checking against the active interpreter.
A missing tool fails the run instead of skipping silently; install the pinned
versions with ``pip install --group lint``. Stdlib only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKERS = 8


def _find_tool(name: str, extra_venv: str | None = None) -> str | None:
    if extra_venv:
        cand = Path(extra_venv).expanduser() / "bin" / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    # Check the active venv's bin/ directory before resolving symlinks,
    # so a venv python symlinked to Homebrew or uv prefers venv tools.
    venv_bin = Path(sys.executable).parent / name
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    sibling = Path(sys.executable).resolve().parent / name
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return shutil.which(name)


def _missing_tool_msg(name: str, group: str = "lint") -> str:
    return (
        f"{name} not found in {Path(sys.executable).parent} or PATH. "
        f"Install the pinned tools with: pip install --group {group}"
    )


def _resolved_kquant(env: dict[str, str]) -> str:
    r = subprocess.run(
        [sys.executable, "-c", "import mlx_kquant as kq; print(kq.__file__)"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() if r.returncode == 0 else "not importable"


def _run_step(
    name: str,
    cmd: list[str],
    env: dict[str, str],
    *,
    root: Path = ROOT,
    ok_codes: tuple[int, ...] = (0,),
    emit: bool = True,
) -> tuple[bool, str]:
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if r.returncode in ok_codes:
        text = f"{name}: ok ({dt:.1f}s)"
        if emit:
            print(text, flush=True)
        return True, text
    buf = [f"{name}: FAILED (exit {r.returncode}, {dt:.1f}s)"]
    out = (r.stdout or "") + (r.stderr or "")
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if len(lines) <= 60:
        buf.extend(f"  {ln}" for ln in lines)
    else:
        buf.extend(f"  {ln}" for ln in lines[:15])
        buf.append(f"  ... ({len(lines) - 60} lines omitted)")
        buf.extend(f"  {ln}" for ln in lines[-45:])
    text = "\n".join(buf)
    if emit:
        print(text, flush=True)
    return False, text


def _steps(
    *,
    deps_free: bool,
    typed: bool,
    docs: bool,
    pyright_venv: str | None,
    root: Path = ROOT,
) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Build (steps, missing_errors) for the requested check groups."""
    py = sys.executable
    steps: list[tuple[str, list[str]]] = []
    missing: list[str] = []

    if deps_free:
        ruff = _find_tool("ruff")
        if ruff is None:
            missing.append(_missing_tool_msg("ruff", "lint"))
        else:
            steps.append(("ruff check", [ruff, "check", "."]))
        steps.extend([
            ("vendor rewrite --check", [py, str(root / "scripts" / "vendor_upstream.py"), "rewrite", "--check"]),
            ("vendor verify", [py, str(root / "scripts" / "vendor_upstream.py"), "verify"]),
            ("vendor lint", [py, str(root / "scripts" / "vendor_upstream.py"), "lint"]),
            ("check-docs", [py, str(root / "scripts" / "check-docs.py")]),
            ("check-test-timing", [py, str(root / "scripts" / "check-test-timing.py")]),
        ])

    if typed:
        steps.append((
            "check-coverage --strict",
            [py, str(root / "scripts" / "check-coverage.py"), "--check", "--strict"],
        ))
        pyright = _find_tool("pyright", extra_venv=pyright_venv)
        if pyright is None:
            missing.append(_missing_tool_msg("pyright", "lint"))
        else:
            steps.append(("pyright", [pyright, "--pythonpath", py]))

    if docs:
        mkdocs = _find_tool("mkdocs")
        if mkdocs is None:
            missing.append(_missing_tool_msg("mkdocs", "docs"))
        else:
            steps.append(("mkdocs build --strict", [mkdocs, "build", "--strict"]))

    return steps, missing


def _run_tests(base: str, workers: int, env: dict[str, str], *, root: Path = ROOT) -> bool:
    """Run top-level tree scanners and affected tests, excluding comfyui_pack."""
    sys.path.insert(0, str(root / "scripts"))
    import affected_tests  # noqa: E402

    py = sys.executable
    test_env = {k: v for k, v in env.items() if k != "KQUANT_TEST_GGUF_DIR"}
    top = sorted(p.relative_to(root).as_posix() for p in (root / "tests").glob("test_*.py"))
    ok = True
    if top:
        cmd = [py, "-m", "pytest", "-q", "-n", str(workers), "--dist", "worksteal",
               "-m", "not nightly", *top]
        ok = _run_step(f"top-level tests ({len(top)} files)", cmd, test_env, root=root)[0] and ok

    paths = affected_tests.changed(base, root=root)
    test_map, notes = affected_tests.load_map(root=root)
    for note in notes:
        print(f"affected_tests: {note}", flush=True)
    selected, _ = affected_tests.select(paths, root=root, test_map=test_map)
    pack = [t for t in selected if t == "tests/comfyui_pack" or t.startswith("tests/comfyui_pack/")]
    if pack:
        print(
            f"affected_tests: skipping {len(pack)} comfyui_pack target(s); "
            "run tests/comfyui_pack/run_tests.py in the ComfyUI venv",
            flush=True,
        )
    top_set = set(top)
    rest = [
        t for t in selected
        if t not in top_set and t != "tests/comfyui_pack" and not t.startswith("tests/comfyui_pack/")
    ]
    if rest:
        cmd = [py, "-m", "pytest", "-q", "-n", str(workers), "--dist", "worksteal",
               "-m", "not nightly", *rest]
        # Exit 5 means all selected targets were filtered out by -m "not nightly".
        ok = _run_step(
            f"affected tests ({len(rest)} targets)", cmd, test_env,
            root=root, ok_codes=(0, 5),
        )[0] and ok
    else:
        print("affected tests: none", flush=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--deps-free",
        action="store_true",
        help="run only the deps-free lint checks (ruff, vendor, docs, test timing)",
    )
    ap.add_argument(
        "--typed",
        action="store_true",
        help="run only the checks that need gmlx dependencies (check-coverage, pyright)",
    )
    ap.add_argument(
        "--docs",
        action="store_true",
        help="also run mkdocs build --strict (requires the docs dependency group)",
    )
    ap.add_argument(
        "--tests",
        action="store_true",
        help="also run top-level scanner tests and affected tests against --base",
    )
    ap.add_argument(
        "--base",
        default="main",
        help="base branch for --tests affected selection (default main)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=WORKERS,
        help=f"pytest-xdist workers for --tests (default {WORKERS})",
    )
    ap.add_argument(
        "--pyright-venv",
        default=os.environ.get("GMLX_PYRIGHT_VENV", ""),
        help="optional venv containing pyright (default GMLX_PYRIGHT_VENV or active venv)",
    )
    a = ap.parse_args(argv)

    run_deps_free = a.deps_free or not a.typed
    run_typed = a.typed or not a.deps_free

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if run_typed:
        print(f"python: {sys.executable}", flush=True)
        print(f"mlx_kquant: {_resolved_kquant(env)}", flush=True)

    steps, missing = _steps(
        deps_free=run_deps_free,
        typed=run_typed,
        docs=a.docs,
        pyright_venv=a.pyright_venv or None,
    )
    ok = True
    for msg in missing:
        print(f"MISSING: {msg}", flush=True)
        ok = False
    if len(steps) > 1:
        max_w = min(len(steps), os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(_run_step, name, cmd, env, emit=False) for name, cmd in steps]
            for fut in futs:
                step_ok, text = fut.result()
                print(text, flush=True)
                ok = step_ok and ok
    else:
        for name, cmd in steps:
            ok = _run_step(name, cmd, env)[0] and ok
    if a.tests and ok:
        ok = _run_tests(a.base, a.workers, env) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
