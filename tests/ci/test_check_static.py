"""scripts/check_static.py: mode selection, missing-tool failures and
pyright venv resolution."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("_check_static", _ROOT / "scripts" / "check_static.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cs = _load()


def test_steps_split_deps_free_and_typed_modes(monkeypatch):
    monkeypatch.setattr(cs, "_find_tool", lambda name, extra_venv=None: f"/bin/{name}")
    deps_free, missing = cs._steps(deps_free=True, typed=False, docs=False, pyright_venv=None)
    assert not missing
    assert [n for n, _ in deps_free] == [
        "ruff check",
        "vendor rewrite --check",
        "vendor verify",
        "vendor lint",
        "check-docs",
        "check-test-timing",
    ]
    typed, missing = cs._steps(deps_free=False, typed=True, docs=False, pyright_venv=None)
    assert not missing
    assert [n for n, _ in typed] == ["check-coverage --strict", "pyright"]
    assert typed[1][1] == ["/bin/pyright", "--pythonpath", sys.executable]

    both, missing = cs._steps(deps_free=True, typed=True, docs=True, pyright_venv=None)
    assert not missing
    assert [n for n, _ in both] == [
        *[n for n, _ in deps_free],
        *[n for n, _ in typed],
        "mkdocs build --strict",
    ]


def test_missing_tools_report_install_group_and_fail(monkeypatch):
    monkeypatch.setattr(cs, "_find_tool", lambda name, extra_venv=None: None)
    _, missing = cs._steps(deps_free=True, typed=True, docs=True, pyright_venv=None)
    assert len(missing) == 3
    assert any("ruff" in m and "--group lint" in m for m in missing)
    assert any("pyright" in m and "--group lint" in m for m in missing)
    assert any("mkdocs" in m and "--group docs" in m for m in missing)


def test_find_tool_honors_pyright_venv(tmp_path):
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    exe = bin_dir / "pyright"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert cs._find_tool("pyright", extra_venv=str(tmp_path / "venv")) == str(exe)


def test_find_tool_prefers_symlinked_venv_over_base_interpreter(tmp_path, monkeypatch):
    base_bin = tmp_path / "base" / "bin"
    venv_bin = tmp_path / "venv" / "bin"
    base_bin.mkdir(parents=True)
    venv_bin.mkdir(parents=True)
    base_py = base_bin / "python"
    base_py.write_text("#!/bin/sh\n")
    base_py.chmod(0o755)
    venv_py = venv_bin / "python"
    venv_py.symlink_to(base_py)
    base_ruff = base_bin / "ruff"
    venv_ruff = venv_bin / "ruff"
    for p in (base_ruff, venv_ruff):
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)
    monkeypatch.setattr(cs.sys, "executable", str(venv_py))
    assert cs._find_tool("ruff") == str(venv_ruff)


def test_main_runs_steps_in_parallel_and_skips_tests_on_failure(monkeypatch, capsys):
    import threading

    started = []
    lock = threading.Lock()
    both_started = threading.Barrier(2, timeout=10.0)
    tests_called = []

    monkeypatch.setattr(cs.os, "cpu_count", lambda: 4)

    monkeypatch.setattr(
        cs,
        "_steps",
        lambda **kwargs: ([("slow-ok", ["ok"]), ("fast-fail", ["fail"])], []),
    )

    def fake_run_step(name, cmd, env, *, emit=True):
        with lock:
            started.append(name)
        both_started.wait()
        if name == "slow-ok":
            return True, f"{name}: ok (0.1s)"
        return False, f"{name}: FAILED (exit 1, 0.0s)"

    monkeypatch.setattr(cs, "_run_step", fake_run_step)
    monkeypatch.setattr(cs, "_run_tests", lambda *args, **kwargs: tests_called.append(True) or True)
    assert cs.main(["--deps-free", "--tests"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out == ["slow-ok: ok (0.1s)", "fast-fail: FAILED (exit 1, 0.0s)"]
    assert set(started) == {"slow-ok", "fast-fail"}
    assert tests_called == []
