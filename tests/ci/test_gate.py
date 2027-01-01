"""scripts/gate.py on scratch clones of a bare origin: setup, recording,
publishing by a plain push, pruning, clean-venv metadata, flaky reruns,
parallel planning, and the gate/gpu decision rules."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("_gate", _ROOT / "scripts" / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gate = _load()
NOW = datetime(2026, 10, 19, tzinfo=timezone.utc)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo,
                          check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, path: str, text: str) -> str:
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", path)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def clones(tmp_path, monkeypatch):
    """A bare origin with one commit on main, and two clones set up for the gate."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", "-q", str(origin), str(seed))
    _commit(seed, "gmlx/a.py", "1")
    _git(seed, "push", "-q", "origin", "HEAD:main")
    out = []
    for name in ("a", "b"):
        repo = tmp_path / name
        _git(tmp_path, "clone", "-q", str(origin), str(repo))
        monkeypatch.setattr(gate, "ROOT", repo)
        gate.setup(None)
        out.append(repo)
    monkeypatch.setattr(gate, "ROOT", out[0])
    return out


def _fake_probe(version: str = "3.14.5", *, pinned: bool = True, kq_ver: str | None = None):
    kq_ver = kq_ver or gate.KQUANT_PIN
    return {
        "python": {"version": version, "path": f"~/venv/{version}/bin/python"},
        "mlx": {"version": gate.MLX_PIN, "path": f"~/venv/{version}/mlx/core.so"},
        "mlx_kquant": {"version": kq_ver, "path": f"~/venv/{version}/mlx_kquant/__init__.py", "pinned": pinned},
    }


def _stub_venvs(monkeypatch, *, pinned: bool = True):
    monkeypatch.setattr(gate, "_create_venv", lambda ver, dest, log: dest / "bin" / "python")

    def fake_probe(py):
        s = str(py)
        for ver, full in (("3.11", "3.11.14"), ("3.12", "3.12.11"), ("3.13", "3.13.7")):
            if f"py{ver}" in s:
                return _fake_probe(full, pinned=pinned)
        return _fake_probe("3.14.5", pinned=pinned)

    monkeypatch.setattr(gate, "_probe_env", fake_probe)
    monkeypatch.setattr(gate, "_build_guest_entry", lambda py, log: "/fake/gmlx-entry")


def _result(passed=True, when=NOW, commit="c" * 40, tiers=("static", "gpu", "logic"),
            pinned: bool | None = True, kq_ver: str | None = None):
    out = {"pass": passed, "commit": commit, "chip": "M3 Max", "when": when.isoformat(),
           "duration_s": 600, "tiers": list(tiers), "log": []}
    if pinned is not None:
        out["mlx_kquant"] = {"version": kq_ver or gate.KQUANT_PIN, "path": "~/v/kq", "pinned": pinned}
    return out


def _gate_status(repo, head, base=""):
    return gate.decide(head, base, cwd=repo, now=NOW)


def test_setup_is_idempotent(clones, monkeypatch, capsys):
    monkeypatch.setattr(gate, "ROOT", clones[0])
    gate.setup(None)
    assert "added" not in capsys.readouterr().out
    assert _git(clones[0], "config", "--get-all", "remote.origin.push").splitlines() == ["HEAD", gate.PUSH]


def test_each_run_records_a_result_under_a_name_of_its_own(clones, monkeypatch):
    """The ref names the tree and the run, never the machine, and records metadata."""
    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "run_tier", lambda tier, workers, log: (0, 90.0))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    for _ in range(2):
        assert gate.run(SimpleNamespace(workers=2, full=False, stress=None, static=True)) == 0
    tree = _git(clones[0], "rev-parse", "HEAD^{tree}")
    found = gate.results(clones[0])
    runs = [run for (t, run) in found if t == tree]
    assert len(runs) == 2 and all(len(run) == 12 and int(run, 16) >= 0 for run in runs)
    for r in found.values():
        assert r["pass"] is True and r["ref"].startswith(f"{gate.MINE}/{tree}/")
        assert r["tiers"] == ["static", "gpu", "logic", "logic-3.11"]
        assert r["python"]["version"] == "3.14.5"
        assert r["python_311"]["version"] == "3.11.14"
        assert r["mlx"]["version"] == gate.MLX_PIN
        assert r["mlx_kquant"]["pinned"] is True


def test_run_aborts_before_gpu_when_static_preflight_fails(clones, monkeypatch):
    """A failing static check stops gate.py before test tiers run and records no ref."""
    ran = []

    def fail_static(log, python=None):
        log.write_text("pyright: FAILED (exit 1)\n")
        return 1, 0.2

    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", fail_static)
    monkeypatch.setattr(gate, "run_tier", lambda tier, workers, log: ran.append(tier) or (0, 1.0))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    assert gate.run(SimpleNamespace(workers=1, full=False, stress=None, static=True)) == 1
    assert ran == []
    assert gate.results(clones[0]) == {}


def test_run_skips_static_preflight_with_no_static(clones, monkeypatch):
    ran_static = []
    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: ran_static.append(True) or (1, 0.1))
    monkeypatch.setattr(gate, "run_tier", lambda tier, workers, log: (0, 1.0))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    assert gate.run(SimpleNamespace(workers=1, full=False, stress=None, static=False)) == 0
    assert ran_static == []
    r = next(iter(gate.results(clones[0]).values()))
    assert "static" not in r["tiers"]


def test_run_detects_docs_only_change_and_runs_only_static_and_docs(clones, monkeypatch):
    ran = []
    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "run_tier", lambda tier, workers, log: ran.append(tier) or (0, 1.0))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["docs/a.md"])
    assert gate.run(SimpleNamespace(workers=1, full=False, stress=None, static=True)) == 0
    assert ran == ["docs"]
    r = next(iter(gate.results(clones[0]).values()))
    assert r["tiers"] == ["static", "docs"]
    assert "python_311" not in r


def test_run_refuses_a_dirty_tree(clones):
    (clones[0] / "gmlx" / "a.py").write_text("dirty")
    with pytest.raises(SystemExit, match="uncommitted"):
        gate.run(SimpleNamespace(workers=1, full=False, stress=None))


def test_a_plain_push_publishes_the_result_for_other_clones(clones):
    a, b = clones
    _git(a, "checkout", "-q", "-b", "feat")
    tree = _git(a, "rev-parse", "HEAD^{tree}")
    run = gate.record(_result(), tree, cwd=a).rsplit("/", 1)[1]
    _git(a, "push", "-q")
    assert _git(a, "ls-remote", "origin", "refs/gmlx-gate/*").endswith(f"refs/gmlx-gate/{tree}/{run}")
    _git(b, "fetch", "-q")
    assert gate.results(b)[(tree, run)]["ref"] == f"{gate.MIRROR}/{tree}/{run}"


def test_a_pruned_result_does_not_come_back(clones, monkeypatch):
    a, b = clones
    tree = _git(a, "rev-parse", "HEAD^{tree}")
    gate.record(_result(when=NOW - timedelta(days=40)), tree, cwd=a)
    _git(a, "push", "-q", "origin", f"{gate.MINE}/*:{gate.MIRROR}/*")
    _git(b, "fetch", "-q")
    assert gate.results(b)
    monkeypatch.setattr(gate, "ROOT", a)
    gate.prune(SimpleNamespace(local=False))
    _git(b, "push", "-q")
    assert _git(a, "ls-remote", "origin", "refs/gmlx-gate/*") == ""


def test_an_unpushed_result_survives_the_pruning_fetch(clones):
    a, _ = clones
    tree = _git(a, "rev-parse", "HEAD^{tree}")
    ref = gate.record(_result(), tree, cwd=a)
    _git(a, "fetch", "--prune", "-q", "origin", gate.FETCH)
    assert [r["ref"] for r in gate.results(a).values()] == [ref]


def test_run_drops_its_own_expired_results_before_recording(clones, monkeypatch):
    a, _ = clones
    gate.record(_result(when=datetime.now(timezone.utc) - timedelta(days=40)), "0" * 40, cwd=a)
    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "run_tier", lambda tier, workers, log: (0, 1.0))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    gate.run(SimpleNamespace(workers=1, full=False, stress=None, static=True))
    assert all(tree != "0" * 40 for tree, _ in gate.results(a))


def _gated_branch(repo, **kwargs):
    _git(repo, "checkout", "-q", "-b", "feat")
    gated = _commit(repo, "gmlx/b.py", "1")
    gate.record(_result(commit=gated, **kwargs), _git(repo, "rev-parse", "HEAD^{tree}"), cwd=repo)
    return gated


def test_a_result_for_the_tree_passes_it(clones):
    a, _ = clones
    head = _gated_branch(a)
    assert _gate_status(a, head) == {"context": "gate/gpu", "state": "success", "description": "passed in 10m"}


def test_full_tiers_also_pass_a_code_change(clones):
    a, _ = clones
    head = _gated_branch(a, tiers=("static", "gpu-full", "cpu-full", "scope"))
    assert _gate_status(a, head)["state"] == "success"


@pytest.mark.parametrize("tiers", [("gpu",), ("static", "gpu"), ("gpu", "logic"), ("static", "docs")])
def test_incomplete_tiers_do_not_pass_a_code_change(clones, tiers):
    a, _ = clones
    head = _gated_branch(a, tiers=tiers)
    status = _gate_status(a, head)
    assert status["state"] == "pending" and "missing tiers" in status["description"]


@pytest.mark.parametrize("pinned, expected", [(False, "unreleased mlx-kquant"), (None, "missing mlx-kquant")])
def test_unpinned_kq_does_not_pass_directly_or_by_inheritance(clones, pinned, expected):
    a, _ = clones
    _gated_branch(a, pinned=pinned)
    status = _gate_status(a, _git(a, "rev-parse", "HEAD"))
    assert status["state"] == "pending" and expected in status["description"]
    head = _commit(a, "docs/a.md", "typo")
    assert _gate_status(a, head)["state"] == "pending"


def test_a_docs_commit_over_a_gated_tree_inherits_its_result(clones):
    a, _ = clones
    gated = _gated_branch(a)
    head = _commit(a, "docs/a.md", "typo")
    status = _gate_status(a, head)
    assert status["state"] == "success" and status["inherits"] == gated
    assert status["description"] == f"inherited from {gated[:10]}, docs-only delta"


def test_an_incomplete_result_cannot_be_inherited(clones):
    a, _ = clones
    _gated_branch(a, tiers=("gpu",))
    head = _commit(a, "docs/a.md", "typo")
    assert _gate_status(a, head)["state"] == "pending"


@pytest.mark.parametrize("path", ["gmlx/b.py", "gmlx/comfyui_pack/README.md"])
def test_a_code_commit_over_a_gated_tree_is_pending(clones, path):
    a, _ = clones
    _gated_branch(a)
    head = _commit(a, path, "changed")
    assert _gate_status(a, head)["state"] == "pending"


def test_a_failure_for_the_tree_beats_an_inherited_pass(clones):
    a, _ = clones
    _gated_branch(a)
    head = _commit(a, "docs/a.md", "typo")
    gate.record(_result(passed=False, commit=head), _git(a, "rev-parse", "HEAD^{tree}"), cwd=a)
    assert _gate_status(a, head) == {"context": "gate/gpu", "state": "failure", "description": "failed"}


def test_a_docs_only_branch_requires_a_docs_result(clones):
    a, _ = clones
    base = _git(a, "rev-parse", "HEAD")
    _git(a, "checkout", "-q", "-b", "docs")
    head = _commit(a, "docs/a.md", "new page")
    assert _gate_status(a, head, base)["state"] == "pending"
    gate.record(_result(commit=head, tiers=("static", "docs")), _git(a, "rev-parse", "HEAD^{tree}"), cwd=a)
    assert _gate_status(a, head, base)["state"] == "success"


def test_an_expired_result_is_ignored(clones):
    a, _ = clones
    _git(a, "checkout", "-q", "-b", "feat")
    head = _commit(a, "gmlx/b.py", "1")
    gate.record(_result(when=NOW - gate.WINDOW - timedelta(days=1)), _git(a, "rev-parse", "HEAD^{tree}"),
                cwd=a)
    assert _gate_status(a, head)["state"] == "pending"


@pytest.mark.parametrize("order,state", [((False, True), "success"), ((True, False), "failure")])
def test_the_newest_result_for_the_tree_decides(clones, order, state):
    a, _ = clones
    _git(a, "checkout", "-q", "-b", "feat")
    head = _commit(a, "gmlx/b.py", "1")
    tree = _git(a, "rev-parse", "HEAD^{tree}")
    for age, passed in zip((2, 1), order):
        gate.record(_result(passed=passed, when=NOW - timedelta(hours=age), commit=head), tree, cwd=a)
    assert _gate_status(a, head)["state"] == state


def test_a_result_names_no_folder_of_this_mac(tmp_path):
    log = tmp_path / "gpu.log"
    home = Path.home()
    log.write_text(f"FAILED tests/test_a.py::test_x - OSError: {home}/m.gguf\n...\n...\n1 failed in {home}/src\n")
    assert gate._summary_lines(log) == [
        "FAILED tests/test_a.py::test_x - OSError: ~/m.gguf", "...", "...", "1 failed in ~/src"]


def _write(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        f = root / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


def test_the_gate_set_is_the_numerics_folders_and_the_mlx_importers(tmp_path, monkeypatch):
    _write(tmp_path, {
        "tests/models/test_m.py": "",
        "tests/serve/test_capacity.py": "def test_a():\n    import mlx.core as mx\n",
        "tests/serve/test_kq.py": "from mlx_kquant import ops\n",
        "tests/serve/test_skip.py": "import pytest\nmx = pytest.importorskip('mlx.core')\n",
        "tests/serve/test_skip_kq.py": "from pytest import importorskip\nkq = importorskip('mlx_kquant')\n",
        "tests/serve/test_skip_other.py": "import pytest\nnp = pytest.importorskip('numpy')\n",
        "tests/serve/test_child.py": "import sys\nCODE = '''\nimport mlx.core\n'''\nRUN = [sys." "executable]\n",
        "tests/serve/test_source_text.py": "SOURCE = '''\nimport mlx.core\n'''\n",
        "tests/serve/test_routes.py": "import gmlx.serve\n",
        "tests/serve/mlx_helper.py": "import mlx.core\n",
        "tests/comfyui_pack/test_pack.py": "",
        "tests/test_extra.py": "",
    })
    monkeypatch.setattr(gate, "GPU_EXTRA", ("tests/test_extra.py", "tests/test_gone.py"))
    assert gate.gate_set(tmp_path) == ["tests/models", "tests/serve/test_capacity.py", "tests/serve/test_child.py",
                                       "tests/serve/test_kq.py", "tests/serve/test_skip.py",
                                       "tests/serve/test_skip_kq.py", "tests/test_extra.py"]
    assert gate.logic_set(tmp_path) == ["tests/serve/test_routes.py", "tests/serve/test_skip_other.py",
                                        "tests/serve/test_source_text.py"]


def test_docs_set_returns_docs_tests():
    picked = gate.docs_set(_ROOT)
    assert "tests/test_docs_cli.py" in picked and "tests/test_mkdocs_hooks.py" in picked
    assert all(p.startswith("tests/test_") for p in picked)


def _junit(cases: dict[str, bool]) -> str:
    rows = "".join(f'<testcase classname="{c}" name="{n}">{"<skipped/>" if s else ""}</testcase>'
                   for (c, n), s in ((k.rsplit("::", 1), s) for k, s in cases.items()))
    return f"<testsuites><testsuite>{rows}</testsuite></testsuites>"


def test_the_scope_check_lists_a_device_dependent_file_outside_the_set(tmp_path):
    _write(tmp_path, {"tests/models/test_m.py": "", "tests/serve/test_gpu.py": "",
                      "tests/serve/test_same.py": ""})
    (tmp_path / "gpu.xml").write_text(_junit({
        "tests.models.test_m::test_a": False, "tests.serve.test_gpu.TestK::test_b": False,
        "tests.serve.test_same::test_c": True}))
    (tmp_path / "cpu.xml").write_text(_junit({
        "tests.models.test_m::test_a": True, "tests.serve.test_gpu.TestK::test_b": True,
        "tests.serve.test_same::test_c": True}))
    assert gate.scope_misses(tmp_path / "gpu.xml", tmp_path / "cpu.xml", tmp_path) == ["tests/serve/test_gpu.py"]


def test_tier_selection_covers_code_docs_full_and_stress():
    assert gate._tiers(["gmlx/a.py"], full=False, stress=None) == ["gpu", "logic", "logic-3.11"]
    assert gate._tiers(["docs/a.md"], full=False, stress=None) == ["docs"]
    assert gate._tiers([], full=False, stress=None) == ["gpu", "logic", "logic-3.11"]
    assert gate._tiers([], full=True, stress=None) == [
        "gpu-full", "cpu-full", "scope", "logic-3.11", "logic-3.12", "logic-3.13"
    ]
    assert gate._tiers(["gmlx/spinner.py"], full=True, stress=None)[-1] == "stress"


def test_parallel_plan_overlaps_gpu_and_logic_only_when_safe():
    lanes, gpu_w, logic_w = gate._parallel_plan(
        ["gpu", "logic", "logic-3.11"], workers=None, cpus=36, mem_gib=256
    )
    assert lanes == [["gpu"], ["logic", "logic-3.11"]]
    assert gpu_w == 16 and logic_w == 8

    lanes, gpu_w, logic_w = gate._parallel_plan(
        ["gpu", "logic", "logic-3.11", "stress"], workers=None, cpus=18, mem_gib=64
    )
    assert lanes == [["gpu"], ["logic", "logic-3.11"], ["stress"]]
    assert gpu_w == 9 and logic_w == 7

    lanes, _, _ = gate._parallel_plan(
        ["gpu", "logic", "logic-3.11"], workers=None, cpus=8, mem_gib=16
    )
    assert lanes == [["gpu", "logic", "logic-3.11"]]

    lanes, _, _ = gate._parallel_plan(
        ["gpu-full", "cpu-full", "scope", "logic-3.11", "logic-3.12", "logic-3.13"],
        workers=None, cpus=36, mem_gib=256
    )
    assert lanes == [["gpu-full", "cpu-full", "scope", "logic-3.11", "logic-3.12", "logic-3.13"]]

    lanes, gpu_w, logic_w = gate._parallel_plan(
        ["gpu", "logic", "logic-3.11"], workers=11, cpus=12, mem_gib=64
    )
    assert lanes == [["gpu", "logic", "logic-3.11"]] and gpu_w == 11 and logic_w == 11

    lanes, gpu_w, logic_w = gate._parallel_plan(
        ["gpu", "logic", "logic-3.11"], workers=10, cpus=12, mem_gib=64
    )
    assert lanes == [["gpu"], ["logic", "logic-3.11"]] and gpu_w == 10 and logic_w == 2

    lanes, gpu_w, logic_w = gate._parallel_plan(
        ["gpu", "logic", "logic-3.11"], workers=1, cpus=12, mem_gib=64
    )
    assert lanes == [["gpu"], ["logic", "logic-3.11"]] and gpu_w == 1 and logic_w == 1

    lanes, gpu_w, logic_w = gate._parallel_plan(["docs"], workers=None, cpus=36, mem_gib=256)
    assert lanes == [["docs"]] and gpu_w == 8

    lanes, gpu_w, _ = gate._parallel_plan(["docs"], workers=None, cpus=4, mem_gib=8)
    assert lanes == [["docs"]] and gpu_w == 2


def test_clean_env_strips_device_and_uv_overrides():
    # Run in a child process so KQ_* env vars never leak into a worker where
    # mlx_kquant may read them once per process.
    import os
    import subprocess
    import sys

    drop = (
        "KQUANT_FORCE_CPU", "KQUANT_TEST_GGUF_DIR", "KQ_CPU_NEON",
        "KQ_DISABLE_NAX", "MLX_ENABLE_TF32", "PYTHONPATH", "VIRTUAL_ENV",
        "GMLX_PYRIGHT_VENV", "UV_FIND_LINKS", "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL", "UV_OVERRIDE", "UV_CONSTRAINT",
    )
    child_env = {k: v for k, v in os.environ.items() if k not in drop}
    for key in drop:
        child_env[key] = "1"
    child_env["KEEP_ME"] = "yes"
    code = (
        "import importlib.util, pathlib\n"
        f"p = pathlib.Path({str(gate.__file__)!r})\n"
        "spec = importlib.util.spec_from_file_location('gate_mod', p)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "env = mod._clean_env()\n"
        "assert env['KEEP_ME'] == 'yes'\n"
        f"for k in {drop!r}: assert k not in env, k\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sanitize_home_respects_path_boundaries(monkeypatch):
    monkeypatch.setattr(gate.Path, "home", lambda: Path("/Users/ash"))
    assert gate._sanitize_home("/Users/ash/repo") == "~/repo"
    assert gate._sanitize_home("/Users/asher/repo") == "/Users/asher/repo"


@pytest.mark.parametrize("case, expected", [
    ("wheel", True),
    ("editable", False),
    ("file_url", False),
    ("wrong_ver", False),
    ("outside_prefix", False),
])
def test_probe_env_classifies_mlx_kquant_install(tmp_path, case, expected):
    prefix = tmp_path / "venv"
    site = prefix / "site-packages"
    outside = tmp_path / "other"
    site.mkdir(parents=True)
    outside.mkdir(parents=True)
    mod_dir = outside if case == "outside_prefix" else site
    ver = "0.0.1" if case == "wrong_ver" else gate.KQUANT_PIN
    direct_url = None
    if case == "editable":
        direct_url = json.dumps({"dir_info": {"editable": True}, "url": "file:///src/kq"})
    elif case == "file_url":
        direct_url = json.dumps({"url": "file:///tmp/kq.whl"})
    script = (
        "import importlib.metadata as md, json, sys, types\n"
        f"mx = types.SimpleNamespace(__file__={str(site / 'core.so')!r})\n"
        f"kq = types.SimpleNamespace(__file__={str(mod_dir / 'kq.py')!r})\n"
        "sys.modules['mlx'] = types.SimpleNamespace(core=mx)\n"
        "sys.modules['mlx.core'] = mx\n"
        "sys.modules['mlx_kquant'] = kq\n"
        f"sys.prefix = {str(prefix)!r}\n"
        f"md.version = lambda name: {ver!r} if name == 'mlx-kquant' else {gate.MLX_PIN!r}\n"
        f"md.distribution = lambda name: types.SimpleNamespace(read_text=lambda f: {direct_url!r})\n"
        f"sys.argv = ['probe', {gate.KQUANT_PIN!r}]\n"
        + gate._PROBE_CODE
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    assert info["mlx_kquant"]["pinned"] is expected
    assert info["mlx_kquant"]["version"] == ver


@pytest.mark.parametrize("stock, bad_vendor, want_rc", [
    (None, False, 0),
    ("mlx-vlm", False, 1),
    (None, True, 1),
])
def test_check_no_stock_rejects_stock_and_manifest_mismatch(tmp_path, monkeypatch, stock, bad_vendor, want_rc):
    # Split package keys so vendor_upstream.py rewrite leaves this fixture alone.
    vlm_pkg, lm_pkg = "mlx" + "_vlm", "mlx" + "_lm"
    manifest = {"packages": {vlm_pkg: {"version": "1.2.3"}, lm_pkg: {"version": "4.5.6"}}}
    _write(tmp_path, {
        "gmlx/_vendor/manifest.json": json.dumps(manifest),
        "gmlx/_vendor/mlx_vlm/version.py": f'__version__ = "{"9.9.9" if bad_vendor else "1.2.3"}"\n',
        "gmlx/_vendor/mlx_lm/_version.py": '__version__ = "4.5.6"\n',
    })
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    orig_run = gate.subprocess.run

    def fake_run(cmd, cwd, env, stdout, stderr):
        code = cmd[2]
        if stock:
            prefix = (
                "import importlib.metadata as md\n"
                f"md.version = lambda d: '0.1.0' if d == {stock!r} else (_ for _ in ()).throw(md.PackageNotFoundError(d))\n"
            )
            code = prefix + code
        else:
            prefix = (
                "import importlib.metadata as md\n"
                "md.version = lambda d: (_ for _ in ()).throw(md.PackageNotFoundError(d))\n"
            )
            code = prefix + code
        return orig_run([cmd[0], cmd[1], code], cwd=cwd, env=env, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    log = tmp_path / "static.log"
    assert gate._check_no_stock(Path(sys.executable), log) == want_rc


def test_run_records_unreleased_kq_and_flips_pinned_when_311_differs(clones, monkeypatch, capsys):
    monkeypatch.setattr(gate, "_create_venv", lambda ver, dest, log: dest / "bin" / "python")
    monkeypatch.setattr(gate, "_probe_env", lambda py: _fake_probe(
        "3.11.14" if "3.11" in str(py) else "3.14.5",
        pinned=("3.11" not in str(py)),
    ))
    monkeypatch.setattr(gate, "_build_guest_entry", lambda py, log: "/fake/gmlx-entry")
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "run_tier", lambda tier, workers, log: (0, 1.0))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    assert gate.run(SimpleNamespace(workers=2, full=False, stress=None, static=True)) == 0
    out = capsys.readouterr().out
    assert "unreleased mlx-kquant" in out
    r = next(iter(gate.results(clones[0]).values()))
    assert r["pass"] is True and r["mlx_kquant"]["pinned"] is False
    assert _gate_status(clones[0], _git(clones[0], "rev-parse", "HEAD"))["state"] == "pending"


def test_run_records_flaky_tests_and_adjusts_counts_in_parallel(clones, monkeypatch):
    import threading

    seen_logic = []
    events = []
    lock = threading.Lock()
    gpu_started = threading.Event()
    logic_started = threading.Event()

    def fake_exec(tier, workers, log, *, python, entry_bin):
        with lock:
            events.append(("start", tier))
        if tier == "gpu":
            gpu_started.set()
            assert logic_started.wait(timeout=10.0)
        elif tier == "logic":
            assert gpu_started.wait(timeout=10.0)
            logic_started.set()
            log.with_suffix(".xml").write_text(
                '<testsuites><testsuite>'
                '<testcase classname="tests.a" name="test_ok" time="0.1"/>'
                '<testcase classname="tests.a" name="test_flaky" time="0.1"><failure message="x"/></testcase>'
                '</testsuite></testsuites>'
            )
            log.with_name(f"{log.stem}.rerun.xml").write_text(
                '<testsuites><testsuite>'
                '<testcase classname="tests.a" name="test_flaky" time="0.1"/>'
                '</testsuite></testsuites>'
            )
            seen_logic.append(tier)
            with lock:
                events.append(("end", tier))
            return 0, 1.0, ["tests/a.py::test_flaky"]
        with lock:
            events.append(("end", tier))
        return 0, 1.0, []

    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "_exec_tier", fake_exec)
    monkeypatch.setattr(gate, "_parallel_plan",
                        lambda tiers, workers: ([["gpu"], ["logic", "logic-3.11"], ["stress"]], 4, 4))
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/spinner.py"])
    assert gate.run(SimpleNamespace(workers=None, full=False, stress=True, static=True)) == 0
    assert seen_logic == ["logic"]
    stress_idx = events.index(("start", "stress"))
    assert events.index(("end", "gpu")) < stress_idx
    assert events.index(("end", "logic-3.11")) < stress_idx
    r = next(iter(gate.results(clones[0]).values()))
    assert r["flaky"] == {"logic": ["tests/a.py::test_flaky"]}
    assert r["counts"]["logic"] == {"passed": 2, "failed": 0, "skipped": 0, "errors": 0, "flaky": 1}
    assert r["tiers"] == ["static", "gpu", "logic", "logic-3.11", "stress"]


def _fake_logic_run(tmp_path, monkeypatch, codes, failed):
    calls = []
    cache_dir = tmp_path / "cache"
    log = tmp_path / "logic.log"

    def fake_run(cmd, cwd, env, stdout, stderr):
        calls.append((cmd, env))
        if len(calls) == 1 and failed:
            lf = cache_dir / "v" / "cache" / "lastfailed"
            lf.parent.mkdir(parents=True, exist_ok=True)
            lf.write_text(json.dumps({n: True for n in failed}))
        return SimpleNamespace(returncode=codes[len(calls) - 1])

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    code, _, flaky = gate._run_logic_with_rerun(
        "logic", 4, log, python=Path(sys.executable), cache_dir=cache_dir, entry_bin="/fake/entry"
    )
    return code, calls, flaky


def test_logic_tier_reruns_failures_alone_and_records_flaky(tmp_path, monkeypatch):
    code, calls, flaky = _fake_logic_run(tmp_path, monkeypatch, [1, 0], ["tests/t.py::test_a"])
    assert code == 0 and flaky == ["tests/t.py::test_a"]
    assert calls[0][1]["KQUANT_FORCE_CPU"] == "1"
    assert calls[0][1]["KQ_CPU_THREADS"] == "1"
    assert "--lf" in calls[1][0] and "no:xdist" in calls[1][0] and "-n" not in calls[1][0]


def test_logic_tier_fails_when_rerun_fails(tmp_path, monkeypatch):
    code, _, flaky = _fake_logic_run(tmp_path, monkeypatch, [1, 1], ["tests/t.py::test_a"])
    assert code == 1 and flaky == []


@pytest.mark.parametrize("first, failed", [(2, ["tests/t.py::test_a"]), (1, [])])
def test_logic_tier_skips_rerun_without_failed_tests(tmp_path, monkeypatch, first, failed):
    code, calls, _ = _fake_logic_run(tmp_path, monkeypatch, [first], failed)
    assert code == first and len(calls) == 1


def test_a_full_run_writes_the_test_map(clones, monkeypatch):
    from coverage import CoverageData

    def fake_tier(tier, workers, log):
        if tier == "gpu-full":
            db = gate._state_dir() / "coverage" / ".coverage"
            db.parent.mkdir(parents=True, exist_ok=True)
            data = CoverageData(basename=str(db))
            data.set_context("tests/test_a.py::test_x|run")
            data.add_lines({str(clones[0] / "gmlx" / "a.py"): [1]})
            data.write()
        return 0, 1.0

    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "run_tier", fake_tier)
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    monkeypatch.setattr(gate.affected_tests, "ROOT", clones[0])
    assert gate.run(SimpleNamespace(workers=1, full=True, stress=None, static=True)) == 0
    test_map, _ = gate.affected_tests.load_map(clones[0])
    assert test_map["tests"] == ["tests/test_a.py"]
    assert test_map["files"] == {"gmlx/a.py": [0]}
    r = next(iter(gate.results(clones[0]).values()))
    assert r["tiers"] == [
        "static", "gpu-full", "cpu-full", "scope", "logic-3.11", "logic-3.12", "logic-3.13"
    ]
    assert r["python"]["version"] == "3.14.5"
    assert r["python_311"]["version"] == "3.11.14"
    assert r["python_312"]["version"] == "3.12.11"
    assert r["python_313"]["version"] == "3.13.7"


def test_full_run_executes_each_extra_python_with_its_own_venv(clones, monkeypatch):
    seen_py: dict[str, str] = {}

    def fake_exec(tier, workers, log, *, python, entry_bin):
        seen_py[tier] = str(python)
        return 0, 1.0, []

    _stub_venvs(monkeypatch)
    monkeypatch.setattr(gate, "_run_static", lambda log, python=None: (0, 0.5))
    monkeypatch.setattr(gate, "_exec_tier", fake_exec)
    monkeypatch.setattr(gate, "_changed_since_main", lambda: ["gmlx/a.py"])
    assert gate.run(SimpleNamespace(workers=2, full=True, stress=None, static=True)) == 0
    assert "py3.14" in seen_py["gpu-full"]
    assert "py3.11" in seen_py["logic-3.11"]
    assert "py3.12" in seen_py["logic-3.12"]
    assert "py3.13" in seen_py["logic-3.13"]
