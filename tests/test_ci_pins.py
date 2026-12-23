#!/usr/bin/env python3
"""The local gate pre-installs some dependencies by exact version to get a
wheel instead of an sdist build. A pin below the pyproject floor is worse than
no pin: the editable install upgrades it, so the gate tests a version nobody
chose. This anchors the gate pins in scripts/gate.py against pyproject, and
the mlx and mlx-kquant pins against the mlx that the copied mlx-vlm needs.
It also checks that the gate installs the all extra and caps native worker
threads, that the drift step fails when its report fails, and the job
conditions and permissions the workflows rely on.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_WORKFLOW = _WORKFLOWS / "test.yml"


def _load_gate():
    spec = importlib.util.spec_from_file_location("_gate_pins", _ROOT / "scripts" / "gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_GATE = _load_gate()


def _canonical(name: str) -> str:
    return name.lower().replace("_", "-")


def _declared() -> dict[str, Requirement]:
    with open(_ROOT / "pyproject.toml", "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    out = {}
    for spec in deps:
        r = Requirement(spec)
        out[_canonical(r.name)] = r
    return out


def _gate_pins() -> dict[str, Requirement]:
    return {
        "mlx": Requirement(f"mlx=={_GATE.MLX_PIN}"),
        "mlx-kquant": Requirement(f"mlx-kquant=={_GATE.KQUANT_PIN}"),
        "uv": Requirement(f"uv=={_GATE.UV_PIN}"),
    }


def _yaml(name: str) -> dict:
    import yaml

    return yaml.safe_load((_WORKFLOWS / name).read_text())


def _run(job: str, step: str) -> str:
    """The run text of the step named ``step`` in workflow job ``job``."""
    steps = _yaml("test.yml")["jobs"][job]["steps"]
    return next(s["run"] for s in steps if s.get("name") == step)


def test_gate_pins_found():
    pins = _gate_pins()
    assert {"mlx", "mlx-kquant", "uv"} <= set(pins), pins


@pytest.mark.parametrize("name", sorted(_gate_pins()))
def test_gate_pin_satisfies_pyproject(name):
    """Each exact gate pin must satisfy the pyproject constraint for that
    package. A wildcard pin checks its lower bound."""
    pin = _gate_pins()[name]
    declared = _declared().get(name)
    if declared is None or not str(declared.specifier):
        pytest.skip(f"{name} is unconstrained in pyproject")
    versions = [s.version for s in pin.specifier
                if s.operator in ("==", "===")]
    if not versions:
        pytest.skip(f"{name} pin is not an exact pin: {pin.specifier}")
    for v in versions:
        probe = v[:-2] + ".0" if v.endswith(".*") else v
        assert declared.specifier.contains(probe, prereleases=True), (
            f"scripts/gate.py pins {name} {pin.specifier}, which does not "
            f"satisfy the pyproject constraint {declared.specifier}. The "
            "editable install would silently upgrade it; bump the gate pin.")


def _exact(req: Requirement) -> str | None:
    versions = [s.version for s in req.specifier if s.operator == "=="]
    return versions[0] if len(versions) == 1 else None


def _local_requirements(name: str, version: str | None):
    try:
        if version is None or metadata.version(name) != version:
            return None
        reqs = metadata.requires(name) or []
    except metadata.PackageNotFoundError:
        return None
    return [Requirement(r) for r in reqs]


def _mlx_specifier(reqs) -> SpecifierSet:
    spec = SpecifierSet()
    for r in reqs:
        if _canonical(r.name) != "mlx":
            continue
        if r.marker is None or r.marker.evaluate({"extra": ""}):
            spec &= r.specifier
    return spec


def _copy_mlx_floor() -> str:
    import json

    manifest = json.loads(
        (_ROOT / "gmlx" / "_vendor" / "manifest.json").read_text())
    reqs = [Requirement(r) for p in manifest["packages"].values()
            for r in p["requires"]]
    floors = [s.version for s in _mlx_specifier(reqs)
              if s.operator in (">=", "==", "~=")]
    assert floors, "the copied releases declare no mlx floor"
    return max(floors, key=Version)


def test_kquant_pin_admits_the_copy_mlx_floor():
    """An mlx-kquant release pins mlx exactly. The gate pin must name one whose
    mlx meets the floor the copied mlx-vlm declares, or gmlx refuses to run
    on it. Read from the local install; skipped when the local mlx-kquant
    is not the pinned version."""
    kq = _local_requirements("mlx-kquant", _exact(_gate_pins()["mlx-kquant"]))
    if kq is None:
        pytest.skip("the local mlx-kquant is not the pinned version")
    floor = _copy_mlx_floor()
    kq_mlx = _mlx_specifier(kq)
    pins = [s.version for s in kq_mlx if s.operator == "=="]
    assert pins and all(Version(p) >= Version(floor) for p in pins), (
        f"the pinned mlx-kquant requires mlx{kq_mlx}, below mlx {floor}, the "
        "floor of the copied mlx-vlm. Bump the mlx-kquant pin to a release "
        "built against that mlx or a later one.")


def test_gate_mlx_pin_meets_the_copy_floor():
    pin = _exact(_gate_pins()["mlx"])
    assert pin is not None, _gate_pins()["mlx"]
    assert Version(pin) >= Version(_copy_mlx_floor()), pin


def test_the_gate_installs_the_all_extra_and_caps_logic_threads():
    import inspect

    src = inspect.getsource(_GATE._create_venv)
    assert '"--only-binary", "mlx"' in src
    assert '"--only-binary", "mlx-kquant"' in src
    assert "MLX_PIN" in src and "KQUANT_PIN" in src
    assert '".[all]"' in src
    assert '"--group", "test", "--group", "lint"' in src
    for key in ("KQUANT_FORCE_CPU", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS", "KQ_CPU_THREADS"):
        assert _GATE.LOGIC_ENV.get(key) == "1", (key, _GATE.LOGIC_ENV)


def test_the_drift_step_fails_when_the_report_fails():
    run = _run("drift", "Drift report")
    assert "set -o pipefail" in run, run
    assert run.index("set -o pipefail") < run.index("| tee"), run


def test_the_comfyui_install_step_pins_uv_and_targets_setup_python():
    run = _run("comfyui-pack", "Install")
    uv_pin = re.search(r"uv==(\d+(?:\.\d+)+)", run)
    assert uv_pin is not None, run
    assert uv_pin.group(1) == _GATE.UV_PIN
    uv_calls = [ln.strip() for ln in run.splitlines()
                if re.match(r"\s*uv\s+pip\s+install\b", ln)]
    assert uv_calls, run
    assert uv_pin.start() < run.index(uv_calls[0]), run
    assert all("--python" in ln for ln in uv_calls), uv_calls


@pytest.mark.parametrize("name", ["test.yml", "gate.yml"])
def test_a_job_that_names_permissions_keeps_contents_read(name):
    jobs = _yaml(name)["jobs"]
    bad = [j for j, job in jobs.items()
           if "permissions" in job and job["permissions"].get("contents") != "read"]
    assert not bad, bad


def test_each_schedule_condition_names_a_declared_cron():
    text = _WORKFLOW.read_text()
    on = _yaml("test.yml")
    crons = {c["cron"] for c in (on.get("on") or on[True])["schedule"]}
    assert crons == {"0 6 * * 1"}, crons
    assert "event_name == 'schedule'" not in text
    assert "github.event_name }}\" = schedule" not in text
    named = set(re.findall(r"github\.event\.schedule\s*==\s*'([^']+)'", text))
    named |= set(re.findall(r'github\.event\.schedule \}\}" = "([^"]+)"', text))
    assert named == crons, (named, crons)


def test_the_gate_status_posts_for_a_fork_without_running_its_code():
    gate = _yaml("gate.yml")
    on = gate.get("on") or gate[True]
    assert set(on) == {"workflow_call", "workflow_dispatch"}, on
    steps = gate["jobs"]["gate-status"]["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout"))
    assert "ref" not in checkout["with"]
    assert checkout["with"]["persist-credentials"] is False
    runs = [s.get("run", "") for s in steps]
    assert not any(re.search(r"git (checkout|switch|worktree)|pip install|pytest", r) for r in runs)
    post = next(s for s in steps if s.get("name") == "Post")
    assert post["if"] == ("github.event_name != 'pull_request' || "
                          "github.event.pull_request.head.repo.full_name == github.repository")


def test_the_gate_job_runs_on_pull_requests_without_macos_test_legs():
    jobs = _yaml("test.yml")["jobs"]
    assert "test" not in jobs
    assert "stress" not in jobs
    job = jobs["gate"]
    assert job["uses"] == "./.github/workflows/gate.yml"
    assert "needs" not in job
    assert job["if"] == "${{ github.event_name == 'pull_request' }}"
    assert job["permissions"] == {"contents": "read", "statuses": "write", "pull-requests": "read"}
    gate = _yaml("gate.yml")
    assert "workflow_call" in (gate.get("on") or gate[True])


def test_guest_entry_checks_wheel_completeness():
    run = _run("guest-entry", "Wheel completeness")
    assert "gmlx/comfyui_pack/" in run
    assert "package-data" in run


def test_lint_group_pins_ruff_and_pyright_matching_workflow():
    with open(_ROOT / "pyproject.toml", "rb") as f:
        groups = tomllib.load(f)["dependency-groups"]
    lint = {_canonical(Requirement(s).name): Requirement(s) for s in groups["lint"]}
    assert "ruff" in lint and _exact(lint["ruff"]) is not None, lint
    assert "pyright" in lint and _exact(lint["pyright"]) is not None, lint
    lint_install = next(
        s["run"] for s in _yaml("test.yml")["jobs"]["lint"]["steps"]
        if "ruff==" in s.get("run", "")
    )
    ruff_pin = re.search(r"ruff==(\d+(?:\.\d+)+)", lint_install)
    assert ruff_pin is not None and ruff_pin.group(1) == _exact(lint["ruff"])
    lint_run = _run("lint", "Static checks (deps-free)")
    assert "check_static.py --deps-free" in lint_run
    gate_text = (_ROOT / "scripts" / "gate.py").read_text()
    assert "check_static.py" in gate_text


def test_the_summary_job_is_the_one_required_check():
    jobs = _yaml("test.yml")["jobs"]
    job = jobs["test-summary"]
    required = {"changes", "guest-entry", "lint", "comfyui-pack"}
    assert set(job["needs"]) == required, job["needs"]
    assert "always()" in job["if"] and "!cancelled()" not in job["if"], job["if"]
    last = job["steps"][-1]
    assert "always()" in str(last.get("if", "")), last
    assert "toJSON(needs)" in str(last.get("env", {}).get("NEEDS", "")), last
    assert "scripts/ci_tests.py verdict" in last.get("run", ""), last
    uploads = [s for s in jobs["comfyui-pack"]["steps"]
               if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert uploads and all(u["with"].get("overwrite") is True for u in uploads)
    others = {name for name, j in jobs.items()
              if name not in required | {"test-summary", "gate"}
              and "github.event.schedule ==" not in str(j.get("if", ""))}
    assert not others, others
