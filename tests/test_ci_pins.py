#!/usr/bin/env python3
"""The CI workflow pre-installs some dependencies by exact version to get a
wheel instead of an sdist build. A pin below the pyproject floor is worse than
no pin: the editable install upgrades it, so the job tests a version nobody
chose. This anchors the workflow pins against pyproject, and the mlx and
mlx-kquant pins against the mlx that the copied mlx-vlm needs. It also
checks that the test job installs the all extra, that the drift step
fails when its report fails, and the job conditions and permissions the
workflows rely on.
"""
from __future__ import annotations

import re
import shlex
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW = _ROOT / ".github" / "workflows" / "test.yml"
_INSTALL = re.compile(r"pip install\s+(.+)")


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


def _ci_pins() -> dict[str, Requirement]:
    """Every version-constrained requirement a `pip install` line in the
    workflow names, quoted or not. Flags, paths, and unconstrained names
    are skipped."""
    out = {}
    for line in _WORKFLOW.read_text().splitlines():
        m = _INSTALL.search(line)
        if m is None:
            continue
        for tok in shlex.split(m.group(1)):
            if tok.startswith("-"):
                continue
            try:
                r = Requirement(tok)
            except InvalidRequirement:
                continue
            if str(r.specifier):
                out[_canonical(r.name)] = r
    return out


def test_workflow_pins_found():
    """A rename of the install step must not turn this file into a no-op."""
    pins = _ci_pins()
    assert pins, f"no version-pinned pip install lines found in {_WORKFLOW}"
    assert "mlx-kquant" in pins, pins


@pytest.mark.parametrize("name", sorted(_ci_pins()))
def test_ci_pin_satisfies_pyproject(name):
    """Each exact CI pin must satisfy the pyproject constraint for that
    package. A wildcard pin checks its lower bound."""
    pin = _ci_pins()[name]
    declared = _declared().get(name)
    if declared is None or not str(declared.specifier):
        pytest.skip(f"{name} is unconstrained in pyproject")
    versions = [s.version for s in pin.specifier
                if s.operator in ("==", "===")]
    if not versions:
        pytest.skip(f"{name} pre-install is not an exact pin: {pin.specifier}")
    for v in versions:
        probe = v[:-2] + ".0" if v.endswith(".*") else v
        assert declared.specifier.contains(probe, prereleases=True), (
            f"CI pins {name} {pin.specifier}, which does not satisfy the "
            f"pyproject constraint {declared.specifier}. The editable "
            "install would silently upgrade it; bump the workflow pin.")


def _exact(req: Requirement) -> str | None:
    versions = [s.version for s in req.specifier if s.operator == "=="]
    return versions[0] if len(versions) == 1 else None


def _local_requirements(name: str, version: str | None):
    """The installed distribution's requirements, or None when it is
    missing or is not `version`."""
    try:
        if version is None or metadata.version(name) != version:
            return None
        reqs = metadata.requires(name) or []
    except metadata.PackageNotFoundError:
        return None
    return [Requirement(r) for r in reqs]


def _mlx_specifier(reqs) -> SpecifierSet:
    """The mlx constraint a plain install (no extras) applies."""
    spec = SpecifierSet()
    for r in reqs:
        if _canonical(r.name) != "mlx":
            continue
        if r.marker is None or r.marker.evaluate({"extra": ""}):
            spec &= r.specifier
    return spec


def _copy_mlx_floor() -> str:
    """The highest mlx floor the copied releases declare, as the manifest
    recorded their requirements."""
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
    """An mlx-kquant release pins mlx exactly. The CI pin must name one whose
    mlx meets the floor the copied mlx-vlm declares, or gmlx refuses to run
    on it. Read from the local install; skipped when the local mlx-kquant
    is not the pinned version."""
    kq = _local_requirements("mlx-kquant", _exact(_ci_pins()["mlx-kquant"]))
    if kq is None:
        pytest.skip("the local mlx-kquant is not the pinned version")
    floor = _copy_mlx_floor()
    kq_mlx = _mlx_specifier(kq)
    pins = [s.version for s in kq_mlx if s.operator == "=="]
    assert pins and all(Version(p) >= Version(floor) for p in pins), (
        f"the pinned mlx-kquant requires mlx{kq_mlx}, below mlx {floor}, the "
        "floor of the copied mlx-vlm. Bump the mlx-kquant pin to a release "
        "built against that mlx or a later one.")


def test_ci_mlx_pin_meets_the_copy_floor():
    pin = _exact(_ci_pins()["mlx"])
    assert pin is not None, _ci_pins()["mlx"]
    assert Version(pin) >= Version(_copy_mlx_floor()), pin


def _run(job: str, step: str) -> str:
    """The run text of the step named ``step`` in workflow job ``job``."""
    import yaml

    steps = yaml.safe_load(_WORKFLOW.read_text())["jobs"][job]["steps"]
    return next(s["run"] for s in steps if s.get("name") == step)


def test_the_test_job_installs_the_all_extra():
    """The chat, voice and assistant tests skip themselves when their extra
    is absent, so the test job installs ``all`` for them to run."""
    toks = [tok for m in _INSTALL.finditer(_run("test", "Install"))
            for tok in shlex.split(m.group(1))]
    assert ".[all]" in toks, toks


def test_the_drift_step_fails_when_the_report_fails():
    """The report is piped through tee. Without pipefail set before the
    pipe, the step ends with the status of tee."""
    run = _run("drift", "Drift report")
    assert "set -o pipefail" in run, run
    assert run.index("set -o pipefail") < run.index("| tee"), run


_WORKFLOWS = _ROOT / ".github" / "workflows"


def _yaml(name: str) -> dict:
    import yaml

    return yaml.safe_load((_WORKFLOWS / name).read_text())


@pytest.mark.parametrize("job", ["test", "stress"])
def test_the_install_step_installs_through_a_pinned_uv(job):
    """The step pins uv first, and every later install names the
    setup-python interpreter, whatever PATH puts first."""
    run = _run(job, "Install")
    lines = [ln.strip() for ln in run.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert re.fullmatch(r'python -m pip install "uv==[\d.]+"', lines[0]), lines
    assert lines[1] == "py=\"$(python -c 'import sys; print(sys.executable)')\"", lines
    installs = [ln for ln in lines[2:] if "pip install" in ln]
    assert installs and all(ln.startswith('uv pip install --python "$py" ') for ln in installs), lines
    assert any("--group test" in ln for ln in installs), lines


@pytest.mark.parametrize("job", ["test", "stress"])
def test_the_uv_cache_is_keyed_on_the_image_with_fallback_and_guarded_prune(job):
    """A new runner image starts a new uv cache with a prefix fallback, and
    the last step prunes it only when uv is installed."""
    steps = _yaml("test.yml")["jobs"][job]["steps"]
    cache = next(s for s in steps if s.get("uses", "").startswith("actions/cache")
                 and s["with"]["path"] == "~/.cache/uv")
    prefix = "uv-${{ steps.image.outputs.image }}-${{ steps.python.outputs.python-version }}-"
    assert cache["with"]["key"].startswith(prefix), cache
    assert prefix in cache["with"].get("restore-keys", ""), cache
    image = next(s for s in steps if s.get("id") == "image")
    assert "$ImageOS-$ImageVersion" in image["run"], image
    last = steps[-1]
    assert last["if"].startswith("always()"), last
    assert "command -v uv" in last["run"] and "uv cache prune --ci" in last["run"], last


@pytest.mark.parametrize("name", ["test.yml", "gate.yml"])
def test_a_job_that_names_permissions_keeps_contents_read(name):
    """A job's permissions block drops each permission it does not name, and
    checkout and every ref fetch need contents: read."""
    jobs = _yaml(name)["jobs"]
    bad = [j for j, job in jobs.items()
           if "permissions" in job and job["permissions"].get("contents") != "read"]
    assert not bad, bad


def test_each_schedule_condition_names_a_declared_cron():
    """The file has a weekly and a daily cron. A condition on the event name
    alone would run a weekly job every day."""
    text = _WORKFLOW.read_text()
    on = _yaml("test.yml")
    crons = {c["cron"] for c in (on.get("on") or on[True])["schedule"]}
    assert "event_name == 'schedule'" not in text
    assert "github.event_name }}\" = schedule" not in text
    named = set(re.findall(r"github\.event\.schedule\s*==\s*'([^']+)'", text))
    named |= set(re.findall(r'github\.event\.schedule \}\}" = "([^"]+)"', text))
    assert named == crons, (named, crons)


def test_the_gate_status_posts_for_a_fork_without_running_its_code():
    """test.yml calls the gate, and a dispatch runs main's gate.py with a
    token that can post for a fork. No pull request event starts it on its
    own. The job keeps the token out of .git/config and reads the pull
    request's commits with git. Called from test.yml, a fork's run has a
    read-only token, so it skips the post instead of failing."""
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


def test_the_gate_job_follows_the_test_legs_of_a_pull_request():
    """A red test leg still posts the gate status, and a push to main has no
    pull request to post on. A called workflow gets only what its caller
    grants, so the job grants what gate.yml needs."""
    job = _yaml("test.yml")["jobs"]["gate"]
    assert job["uses"] == "./.github/workflows/gate.yml"
    assert job["needs"] == ["test"]
    assert job["if"] == "${{ !cancelled() && github.event_name == 'pull_request' }}"
    assert job["permissions"] == {"contents": "read", "statuses": "write", "pull-requests": "read"}
    gate = _yaml("gate.yml")
    assert "workflow_call" in (gate.get("on") or gate[True])


def test_lint_group_pins_ruff_and_pyright_matching_workflow():
    """[dependency-groups].lint is the single source of truth for static tool
    pins: it pins both ruff and pyright, the lint job's ruff pin matches it,
    and the 3.14 pyright step installs --group lint."""
    with open(_ROOT / "pyproject.toml", "rb") as f:
        groups = tomllib.load(f)["dependency-groups"]
    lint = {_canonical(Requirement(s).name): Requirement(s) for s in groups["lint"]}
    assert "ruff" in lint and _exact(lint["ruff"]) is not None, lint
    assert "pyright" in lint and _exact(lint["pyright"]) is not None, lint
    assert _exact(_ci_pins()["ruff"]) == _exact(lint["ruff"])
    pyright_run = _run("test", "Type check (pyright)")
    assert re.search(r"uv pip install --python \S.* --group lint", pyright_run), pyright_run
    assert "check_static.py --typed" in pyright_run
    lint_run = _run("lint", "Static checks (deps-free)")
    assert "check_static.py --deps-free" in lint_run


def test_cpu_test_step_caps_native_worker_threads():
    """xdist runs one worker per core, so BLAS, OpenMP and mlx-kquant's CPU
    thread pool stay single-threaded inside each worker."""
    steps = _yaml("test.yml")["jobs"]["test"]["steps"]
    step = next(s for s in steps if s.get("name") == "Run CPU logic tests")
    env = step["env"]
    for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS", "KQ_CPU_THREADS"):
        assert env.get(key) == "1", (key, env)


def test_summary_job_merges_314_shards_and_uploads_baseline():
    """Sharded 3.14 runs merge their junit and flaky reports in test-summary,
    so flake issues, suite growth and the junit-3.14 baseline see every shard.
    Suite growth and artifact upload still run under always() if Flake issues
    fails, and both upload steps overwrite on re-runs."""
    jobs = _yaml("test.yml")["jobs"]
    test_upload = next(
        s for s in jobs["test"]["steps"]
        if str(s.get("uses", "")).startswith("actions/upload-artifact")
    )
    assert test_upload["with"].get("overwrite") is True
    job = jobs["test-summary"]
    assert job["permissions"] == {"contents": "read", "issues": "write",
                                  "actions": "read"}
    steps = job["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout.get("if") == "always()", checkout
    assert "contains(needs.*.result, 'cancelled')" in job["env"]["REPORT"], job["env"]
    merge = next(s for s in steps if s.get("name") == "Merge shard reports")
    assert merge.get("id") == "merge" and "scripts/ci_tests.py merge" in merge["run"]
    growth = next(s for s in steps if s.get("name") == "Suite growth")
    assert ("always()" in growth["if"] and "!cancelled()" in growth["if"]
            and "steps.merge.outcome == 'success'" in growth["if"]), growth["if"]
    upload = next(s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact"))
    assert ("always()" in upload["if"] and "!cancelled()" in upload["if"]
            and "steps.merge.outcome == 'success'" in upload["if"]), upload["if"]
    assert upload["with"]["name"] == "junit-3.14"
    assert upload["with"].get("overwrite") is True


def test_the_summary_job_is_the_one_required_check():
    """test-summary needs every job a pull request or a push to main must
    pass, runs whatever they ended with, and its last step fails unless
    each passed or was skipped."""
    jobs = _yaml("test.yml")["jobs"]
    job = jobs["test-summary"]
    required = {"changes", "test", "guest-entry", "lint", "comfyui-pack"}
    assert set(job["needs"]) == required, job["needs"]
    assert job["if"].strip().startswith("${{ always()"), job["if"]
    assert "!cancelled()" not in job["if"], job["if"]
    last = job["steps"][-1]
    assert last["name"] == "Required jobs"
    assert last["if"] == "always()"
    assert last["env"]["NEEDS"] == "${{ toJSON(needs) }}"
    assert "scripts/ci_tests.py verdict" in last["run"]
    others = {name for name, j in jobs.items()
              if name not in required | {"test-summary", "gate"}
              and "github.event.schedule ==" not in str(j.get("if", ""))}
    assert not others, others
