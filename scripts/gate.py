#!/usr/bin/env python3
"""Run the local test gate on this Mac and share its result through git.

  python scripts/gate.py setup       # once per clone: push and fetch the results
  python scripts/gate.py run         # test HEAD in clean uv venvs and record the result
  python scripts/gate.py run --full  # every test on both devices, before a release
  python scripts/gate.py status      # who gated HEAD's tree, or what it inherits
  python scripts/gate.py scope       # list the GPU-tier tests
  python scripts/gate.py prune       # drop results older than four weeks

`run` builds clean uv venvs with the pinned mlx and mlx-kquant wheels,
`.[all]`, and the test and lint groups: Python 3.14 for every tier and
Python 3.11 for a second CPU logic run. A code change runs static checks
(including the no-stock check), the GPU tier on 3.14, and the logic tier
(tests outside the GPU set and comfyui_pack, on CPU with thread caps and
single-test flaky reruns) on 3.14 and 3.11. On Macs with enough cores and
memory, venv setup and the guest entry build overlap, and the GPU tier runs
beside the sequential 3.14 -> 3.11 logic lane. A docs-only change runs only
static checks and DOCS_TESTS. `run --full` runs every test, nightly ones
too, on the GPU with coverage and then on the CPU, checks the gate set
against both reports (`scope --check`), writes the test map that
scripts/affected_tests.py reads, and runs the logic tier on Python 3.11,
3.12 and 3.13. Either adds the stress tier when concurrency code changed.

A result is a JSON blob under refs/gmlx-gate-mine/<tree>/<run>, where
<run> is a random name for that run, so a ref never names a machine. After
`setup`, a plain `git push` publishes it on origin as
refs/gmlx-gate/<tree>/<run>, and a fetch brings every result down to
refs/gmlx-gate/*. The gate workflow reads those refs and sets the gate/gpu
status of a pull request.

`decide --head SHA [--base SHA]` prints the status for a commit as JSON.
The newest result for the commit's own tree settles it, pass or fail,
and must cover the required tiers on the pinned mlx-kquant wheel. Without
one, a qualifying passing tree that differs only in docs passes it, and
otherwise it is pending.

Stdlib only, plus git.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import affected_tests  # noqa: E402
import changed_paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MINE = "refs/gmlx-gate-mine"
MIRROR = "refs/gmlx-gate"
PUSH = f"+{MINE}/*:{MIRROR}/*"
FETCH = f"+{MIRROR}/*:{MIRROR}/*"
WINDOW = timedelta(days=28)
STRESS = ("gmlx/container/", "gmlx/stream/", "gmlx/talk/", "gmlx/serve/lifecycle.py",
          "gmlx/serve/engine_jobs.py", "gmlx/spinner.py", "crates/gmlx-entry/")
DESCRIPTION_MAX = 140
WORKERS = 8
MAX_GPU_WORKERS = 16
MAX_LOGIC_WORKERS = 8
PARALLEL_MIN_CPUS = 12
PARALLEL_MIN_MEM_GIB = 32
MLX_PIN = "0.33.0"
KQUANT_PIN = "0.7.2"
UV_PIN = "0.9.17"
GATE_PYTHON = "3.14"
LOGIC_EXTRA_PYTHON = "3.11"
FULL_EXTRA_PYTHONS = ("3.11", "3.12", "3.13")
LOGIC_ENV = {
    "KQUANT_FORCE_CPU": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "KQ_CPU_THREADS": "1",
}
CODE_TIERS = frozenset({"static", "gpu", "logic"})
FULL_TIERS = frozenset({"static", "gpu-full", "cpu-full", "scope"})
DOCS_TIERS = frozenset({"static", "docs"})
DEVICE_MODULES = ("mlx", "mlx_kquant")
_CHILD_IMPORT = re.compile(r"^\s*(?:import|from)\s+(?:mlx|mlx_kquant)\b", re.M)
# Test files whose cases skip on one device and run on the other, that the
# import scan misses. `scope --check` lists candidates.
GPU_EXTRA: tuple[str, ...] = ("tests/serve/test_image_decode_memory.py",)
_PRINT_LOCK = threading.Lock()
_EDITABLE_LOCK = threading.Lock()
_CLEAN_ENV_DROP = frozenset({
    "KQUANT_TEST_GGUF_DIR",
    "KQUANT_FORCE_CPU",
    "KQ_CPU_NEON",
    "KQ_DISABLE_NAX",
    "MLX_ENABLE_TF32",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "GMLX_PYRIGHT_VENV",
    "GMLX_TEST_REAL_HOST",
    "GMLX_TEST_HOST_RAM_GB",
    "UV_FIND_LINKS",
    "UV_INDEX_URL",
    "UV_EXTRA_INDEX_URL",
    "UV_OVERRIDE",
    "UV_CONSTRAINT",
})
_PROBE_CODE = r"""
import importlib.metadata as md, json, sys
from pathlib import Path
import mlx.core as mx
import mlx_kquant as kq

def _is_pinned_wheel(dist_name, mod_file, expected):
    if md.version(dist_name) != expected:
        return False
    raw = md.distribution(dist_name).read_text("direct_url.json")
    if raw:
        info = json.loads(raw)
        if info.get("dir_info", {}).get("editable"):
            return False
        if info.get("url", "").startswith(("file:", "git+")):
            return False
    return Path(mod_file).resolve().is_relative_to(Path(sys.prefix).resolve())

print(json.dumps({
    "python": {"version": sys.version.split()[0], "path": sys.executable},
    "mlx": {"version": md.version("mlx"), "path": mx.__file__},
    "mlx_kquant": {
        "version": md.version("mlx-kquant"),
        "path": kq.__file__,
        "pinned": _is_pinned_wheel("mlx-kquant", kq.__file__, sys.argv[1]),
    },
}))
"""
_NO_STOCK_CODE = r"""
import importlib.metadata as md, json, re, sys
found = []
for dist in ("mlx-vlm", "mlx-lm", "mlx-embeddings"):
    try:
        found.append(f"{dist} {md.version(dist)}")
    except md.PackageNotFoundError:
        pass
problems = [f"installed: {d}" for d in found]
with open("gmlx/_vendor/manifest.json") as f:
    manifest = json.load(f)
files = {"mlx_vlm": "version.py", "mlx_lm": "_version.py"}
for pkg, info in manifest["packages"].items():
    with open(f"gmlx/_vendor/{pkg}/{files[pkg]}") as f:
        text = f.read()
    m = re.search(r"__version__\s*=\s*[\"']([^\"']+)", text)
    if m is None or m.group(1) != info["version"]:
        problems.append(f"{pkg}: version file does not say {info['version']}")
if problems:
    sys.exit("\n".join(problems))
print("no stock mlx-vlm, mlx-lm or mlx-embeddings; the copy holds",
      ", ".join(f"{p} {i['version']}" for p, i in manifest["packages"].items()))
"""


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def git(*args: str, cwd: Path | str | None = None, check: bool = True, stdin: str | None = None) -> str:
    p = subprocess.run(["git", *args], cwd=cwd or ROOT, capture_output=True, text=True, input=stdin)
    if check and p.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout.strip() if p.returncode == 0 else ""


def chip() -> str:
    brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    return brand.strip().removeprefix("Apple ") or platform.machine()


def _memory_gib() -> int:
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
        if out.isdigit():
            return int(out) // (1024 ** 3)
    return 16


def tree_of(rev: str, cwd=None) -> str | None:
    out = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{tree}}"],
                         cwd=cwd or ROOT, capture_output=True, text=True)
    return out.stdout.strip() or None


def _sanitize_home(text: str) -> str:
    home = str(Path.home())
    if len(home) <= 1:
        return text
    return re.sub(re.escape(home) + r"(?![A-Za-z0-9._-])", "~", text)


def _when(result: dict) -> datetime:
    try:
        return datetime.fromisoformat(result["when"])
    except (KeyError, TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)


def results(cwd=None, namespaces=(MINE, MIRROR)) -> dict[tuple[str, str], dict]:
    """Every readable result, keyed by (tree, run)."""
    listing = git("for-each-ref", "--format=%(refname) %(objectname) %(objecttype)",
                  *[f"{n}/" for n in namespaces], cwd=cwd)
    found: dict[tuple[str, str], dict] = {}
    for line in listing.splitlines():
        ref, sha, kind = line.split()
        parts = ref.split("/")
        if kind != "blob" or len(parts) != 4:
            continue
        try:
            result = json.loads(git("cat-file", "blob", sha, cwd=cwd))
        except ValueError:
            continue
        key = (parts[2], parts[3])
        result["ref"] = ref
        if key not in found or _when(result) > _when(found[key]):
            found[key] = result
    return found


def _fresh(found: dict, now: datetime) -> dict:
    return {k: r for k, r in found.items() if now - _when(r) <= WINDOW}


def _duration(result: dict) -> str:
    return f"{round(result.get('duration_s', 0) / 60)}m"


def _has_pinned_kq(result: dict) -> bool:
    # Check the recorded pin flag rather than == KQUANT_PIN so a PR that bumps
    # mlx-kquant still passes when gate.yml runs main's gate.py.
    kq = result.get("mlx_kquant")
    return isinstance(kq, dict) and kq.get("pinned") is True and bool(kq.get("version"))


def _missing_tiers(result: dict, *, docs_change: bool) -> list[str]:
    tiers = set(result.get("tiers") or ())
    if CODE_TIERS <= tiers or FULL_TIERS <= tiers:
        return []
    if docs_change and DOCS_TIERS <= tiers:
        return []
    need = DOCS_TIERS if docs_change else CODE_TIERS
    return sorted(need - tiers)


def _qualifies(result: dict, *, docs_change: bool) -> bool:
    return (bool(result.get("pass"))
            and _has_pinned_kq(result)
            and not _missing_tiers(result, docs_change=docs_change))


def _decide_one(head_tree: str, own: list[dict], passing: list[tuple[str, dict]],
                docs_change: bool, cwd) -> dict:
    if own:
        newest = max(own, key=_when)
        if not newest.get("pass"):
            return {"state": "failure", "description": "failed"}
        if not _has_pinned_kq(newest):
            kq = newest.get("mlx_kquant")
            if isinstance(kq, dict):
                ver = kq.get("version", "unknown")
                return {"state": "pending", "description": f"unreleased mlx-kquant ({ver}); needs pinned wheel"}
            return {"state": "pending", "description": "missing mlx-kquant pin info; rerun gate"}
        missing = _missing_tiers(newest, docs_change=docs_change)
        if missing:
            return {"state": "pending", "description": f"missing tiers: {', '.join(missing)}"}
        return {"state": "success", "description": f"passed in {_duration(newest)}"}
    for tree, r in sorted(passing, key=lambda tr: _when(tr[1]), reverse=True):
        # -r lists files; without it a change shows only as its top-level folder.
        diff = subprocess.run(["git", "diff-tree", "-r", "--name-only", "--no-renames", tree, head_tree],
                              cwd=cwd or ROOT, capture_output=True, text=True)
        if diff.returncode != 0:
            continue
        if all(changed_paths.is_docs(p) for p in diff.stdout.split()):
            commit = r.get("commit", tree)
            return {"state": "success", "description": f"inherited from {commit[:10]}, docs-only delta",
                    "inherits": commit}
    return {"state": "pending", "description": "no gate result for this tree"}


def _is_docs_only(paths: list[str] | None) -> bool:
    return bool(paths) and not changed_paths.classify(paths)["code"]


def decide(head: str, base: str = "", cwd=None, now: datetime | None = None) -> dict:
    """The gate/gpu status for ``head``."""
    now = now or datetime.now(timezone.utc)
    head_tree = tree_of(head, cwd)
    if head_tree is None:
        raise SystemExit(f"{head} is not a commit here")
    found = _fresh(results(cwd), now)
    paths = changed_paths.changed(base, head, cwd=cwd) if base else None
    docs_change = _is_docs_only(paths)
    own = [r for (tree, _), r in found.items() if tree == head_tree]
    passing = [(tree, r) for (tree, _), r in found.items()
               if tree != head_tree and _qualifies(r, docs_change=docs_change)]
    status = _decide_one(head_tree, own, passing, docs_change, cwd)
    status["description"] = status["description"][:DESCRIPTION_MAX]
    return {"context": "gate/gpu", **status}


def prune_local(now: datetime | None = None, namespaces=(MINE, MIRROR), cwd=None) -> list[str]:
    """Delete local results older than the window; return their refs."""
    now = now or datetime.now(timezone.utc)
    old = [r["ref"] for r in results(cwd, namespaces).values() if now - _when(r) > WINDOW]
    for ref in old:
        git("update-ref", "-d", ref, cwd=cwd)
    return old


def record(result: dict, tree: str, cwd=None) -> str:
    blob = git("hash-object", "-w", "--stdin", stdin=json.dumps(result, indent=1) + "\n", cwd=cwd)
    ref = f"{MINE}/{tree}/{secrets.token_hex(6)}"
    git("update-ref", ref, blob, cwd=cwd)
    return ref


def _config_values(key: str, cwd=None) -> list[str]:
    return git("config", "--get-all", key, cwd=cwd, check=False).splitlines()


def setup(a) -> int:
    wanted = [("remote.origin.push", "HEAD"), ("remote.origin.push", PUSH), ("remote.origin.fetch", FETCH)]
    for key, value in wanted:
        if value in _config_values(key):
            print(f"{key} {value}: already set")
        else:
            git("config", "--add", key, value)
            print(f"{key} {value}: added")
    print("A plain `git push` now pushes the current branch and this Mac's gate results.")
    return 0


def _summary_lines(log: Path) -> list[str]:
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    keep = [ln for ln in lines if ln.startswith(("FAILED", "ERROR"))][:20]
    tail = [ln for ln in lines[-3:] if ln.strip()]
    # The result is public on origin, so it names no folder of this Mac.
    return [_sanitize_home(ln) for ln in keep + tail]


def _importorskip_device(node) -> bool:
    """Whether ``node`` is a call of pytest.importorskip, or importorskip,
    on mlx or mlx-kquant."""
    if not isinstance(node, ast.Call) or not node.args:
        return False
    f = node.func
    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
    arg = node.args[0]
    return (name == "importorskip" and isinstance(arg, ast.Constant)
            and isinstance(arg.value, str) and arg.value.split(".")[0] in DEVICE_MODULES)


def imports_device(path: Path) -> bool:
    """Whether a test file imports mlx or mlx-kquant, itself, through
    pytest.importorskip, or in code it runs in a child interpreter."""
    try:
        text = path.read_text()
        tree = ast.parse(text, filename=str(path))
    except (SyntaxError, UnicodeDecodeError):
        return False
    child = "sys.executable" in text
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in DEVICE_MODULES for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level \
                and (node.module or "").split(".")[0] in DEVICE_MODULES:
            return True
        if _importorskip_device(node):
            return True
        if child and isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and _CHILD_IMPORT.search(node.value):
            return True
    return False


def gate_set(root: Path | None = None) -> list[str]:
    """The numerics folders, then every other test file that imports mlx or
    mlx-kquant, and GPU_EXTRA. Helper modules are not followed: the root
    conftest's helpers import mlx, which would pull in every file."""
    root = root or ROOT
    folders = [f"tests/{d}" for d in changed_paths.NUMERICS if (root / "tests" / d).is_dir()]
    files = {p.relative_to(root).as_posix() for p in (root / "tests").rglob("test_*.py")
             if p.relative_to(root).parts[1] not in changed_paths.NUMERICS and imports_device(p)}
    files |= {f for f in GPU_EXTRA if (root / f).exists()}
    return folders + sorted(files)


def logic_set(root: Path | None = None) -> list[str]:
    """Every test file outside gate_set(), excluding tests/comfyui_pack/."""
    root = root or ROOT
    covered = gate_set(root)
    covered_files = {c for c in covered if (root / c).is_file()}
    covered_dirs = tuple(f"{c}/" for c in covered if (root / c).is_dir())
    return sorted(
        rel
        for p in (root / "tests").rglob("test_*.py")
        for rel in (p.relative_to(root).as_posix(),)
        if not rel.startswith("tests/comfyui_pack/")
        and rel not in covered_files
        and not rel.startswith(covered_dirs)
    )


def docs_set(root: Path | None = None) -> list[str]:
    """The doc tests listed by changed_paths.DOCS_TESTS."""
    root = root or ROOT
    return sorted(p.relative_to(root).as_posix()
                  for g in changed_paths.DOCS_TESTS for p in root.glob(g))


def _skips(junit: Path) -> dict[tuple[str, str], bool]:
    return {(c.get("classname", ""), c.get("name", "")): c.find("skipped") is not None
            for c in ET.parse(junit).iter("testcase")}


def _junit_counts(junit: Path) -> dict[str, int] | None:
    if not junit.exists():
        return None
    try:
        root = ET.parse(junit)
    except ET.ParseError:
        return None
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for case in root.iter("testcase"):
        tags = {child.tag for child in case}
        if "error" in tags:
            counts["errors"] += 1
        elif "failure" in tags:
            counts["failed"] += 1
        elif "skipped" in tags:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    return counts


def _case_file(classname: str, root: Path) -> str | None:
    parts = classname.split(".")
    for i in range(len(parts), 0, -1):
        cand = "/".join(parts[:i]) + ".py"
        if (root / cand).is_file():
            return cand
    return None


def scope_misses(gpu_junit: Path, cpu_junit: Path, root: Path | None = None) -> list[str]:
    """Test files with a case that skips on one device and runs on the
    other, outside the gate set."""
    root = root or ROOT
    gpu, cpu = _skips(gpu_junit), _skips(cpu_junit)
    differ = {_case_file(key[0], root) for key in gpu.keys() & cpu.keys() if gpu[key] != cpu[key]}
    covered = gate_set(root)
    return sorted(f for f in differ - {None}
                  if not any(f == c or f.startswith(c + "/") for c in covered))


def _state_dir() -> Path:
    return Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")) / "gmlx-gate"


def _changed_since_main() -> list[str] | None:
    base = git("merge-base", "HEAD", "origin/main", check=False) or git("merge-base", "HEAD", "main", check=False)
    return changed_paths.changed(base, "HEAD") if base else None


def _logic_python(tier: str) -> str | None:
    return tier.removeprefix("logic-") if tier.startswith("logic-") else None


def _is_logic_tier(tier: str) -> bool:
    return tier == "logic" or tier.startswith("logic-")


def _tiers(paths: list[str] | None, *, full: bool, stress: bool | None) -> list[str]:
    def touches(prefixes):
        return paths is None or any(p == x or (x.endswith("/") and p.startswith(x)) for p in paths for x in prefixes)
    if not full and _is_docs_only(paths):
        return ["docs", "stress"] if stress else ["docs"]
    tiers = ["gpu-full", "cpu-full", "scope", *(f"logic-{v}" for v in FULL_EXTRA_PYTHONS)] if full \
        else ["gpu", "logic", f"logic-{LOGIC_EXTRA_PYTHON}"]
    if stress if stress is not None else touches(STRESS):
        tiers.append("stress")
    return tiers


def _parallel_plan(
    tiers: list[str],
    *,
    workers: int | None,
    cpus: int | None = None,
    mem_gib: int | None = None,
) -> tuple[list[list[str]], int, int]:
    """Return (parallel lanes, main workers, logic workers) for ``tiers``.

    For regular code runs on machines with enough cores and memory, the GPU
    tier runs beside the sequential 3.14 -> 3.11 logic lane (disjoint test
    files, and the two logic runs stay serialized against each other). Stress
    always runs alone afterwards. Full runs stay sequential because gpu-full
    and cpu-full overlap every test file with the extra Python logic tiers.
    """
    cpus = cpus if cpus is not None else (os.cpu_count() or WORKERS)
    mem_gib = mem_gib if mem_gib is not None else _memory_gib()
    logic_lane = [t for t in tiers if _is_logic_tier(t)]
    stress_lane = [t for t in tiers if t == "stress"]
    can_parallel = (
        "gpu" in tiers
        and bool(logic_lane)
        and cpus >= PARALLEL_MIN_CPUS
        and mem_gib >= PARALLEL_MIN_MEM_GIB
    )
    if workers is not None:
        gpu_w = max(1, workers)
        if can_parallel and gpu_w + 2 <= cpus:
            logic_w = min(gpu_w, max(2, cpus - gpu_w))
        else:
            logic_w = gpu_w
            can_parallel = False
    else:
        cap = max(1, min(MAX_GPU_WORKERS, cpus // 2, mem_gib // 4))
        gpu_w = min(cap, MAX_LOGIC_WORKERS) if "docs" in tiers else cap
        if can_parallel:
            logic_w = min(MAX_LOGIC_WORKERS, max(2, cpus - gpu_w - 2))
        else:
            logic_w = min(MAX_LOGIC_WORKERS, cap)
    if can_parallel:
        lanes = [["gpu"], logic_lane]
        if stress_lane:
            # stress runs alone after both lanes finish.
            lanes = [["gpu"], logic_lane, stress_lane]
        return lanes, gpu_w, logic_w
    return [list(tiers)], gpu_w, logic_w


def _uv_bin() -> str:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit(
            f"uv is not on PATH. Install uv {UV_PIN} (for example: brew install uv) "
            "so gate.py can build clean test venvs."
        )
    return uv


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _CLEAN_ENV_DROP}


def _create_venv(py_version: str, dest: Path, log: Path) -> Path:
    uv = _uv_bin()
    env = _clean_env()
    if dest.exists():
        shutil.rmtree(dest)
    py = dest / "bin" / "python"
    cmds = [
        [uv, "venv", str(dest), "--python", py_version],
        [uv, "pip", "install", "--python", str(py), "--only-binary", "mlx",
         "--only-binary", "mlx-kquant", f"mlx=={MLX_PIN}", f"mlx-kquant=={KQUANT_PIN}"],
        [uv, "pip", "install", "--python", str(py), "-e", ".[all]"],
        [uv, "pip", "install", "--python", str(py), "--group", "test", "--group", "lint"],
    ]
    with open(log, "w") as f:
        for cmd in cmds:
            f.write("+ " + " ".join(cmd) + "\n")
            f.flush()
            if "-e" in cmd:
                # Serialize editable builds so concurrent venv installs cannot
                # race on in-tree setuptools metadata under ROOT.
                with _EDITABLE_LOCK:
                    rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            else:
                rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise SystemExit(f"venv setup for Python {py_version} failed (exit {rc}); see {log}")
    return py


def _probe_env(py: Path) -> dict:
    proc = subprocess.run([str(py), "-c", _PROBE_CODE, KQUANT_PIN],
                          cwd=ROOT, env=_clean_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"environment probe failed for {py}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout)
    for key in ("python", "mlx", "mlx_kquant"):
        if isinstance(info.get(key), dict) and isinstance(info[key].get("path"), str):
            info[key]["path"] = _sanitize_home(info[key]["path"])
    return info


def _build_guest_entry(py: Path | None, log: Path) -> str:
    exe = str(py or sys.executable)
    cmd = [exe, str(ROOT / "scripts" / "build_guest_entry.py"), "--native"]
    with open(log, "w") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=_clean_env(), capture_output=True, text=True)
        f.write(proc.stdout)
        f.write(proc.stderr)
        f.write(f"exit {proc.returncode}\n")
    if proc.returncode != 0:
        raise SystemExit(f"building the native guest entry failed (exit {proc.returncode}); see {log}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise SystemExit(f"build_guest_entry.py printed no binary path; see {log}")
    return lines[-1]


def _check_no_stock(py: Path, log: Path) -> int:
    cmd = [str(py), "-c", _NO_STOCK_CODE]
    with open(log, "a") as f:
        f.write("+ " + " ".join(cmd[:2]) + " <no-stock-check>\n")
        f.flush()
        code = subprocess.run(cmd, cwd=ROOT, env=_clean_env(), stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"exit {code}\n")
    return code


def _tier_command(
    tier: str,
    workers: int,
    junit: Path,
    *,
    python: Path | None = None,
    cache_dir: Path | None = None,
    entry_bin: str | None = None,
) -> tuple[list[str], dict]:
    env = _clean_env()
    if entry_bin:
        env["GMLX_ENTRY_BIN"] = entry_bin
    py = str(python or sys.executable)
    if tier == "stress":
        return [py, str(ROOT / "scripts" / "stress_tests.py"), "--preset", "concurrency",
                "--rounds", "1", "--count", "3", "--out", str(_state_dir() / "stress")], env
    cmd = [py, "-m", "pytest", "-q", "-rfE", "-n", str(workers), "--dist", "worksteal"]
    if cache_dir is not None:
        cmd += ["-o", f"cache_dir={cache_dir}"]
    cmd.append(f"--junitxml={junit}")
    if tier == "gpu":
        return [*cmd, "-m", "not nightly", *gate_set()], env
    if tier == "gpu-full":
        env["COVERAGE_FILE"] = str(_state_dir() / "coverage" / ".coverage")
        return [*cmd, "--cov=gmlx", "--cov-context=test", "--cov-report="], env
    env.update(LOGIC_ENV)
    if _is_logic_tier(tier):
        return [*cmd, "-m", "not nightly", *logic_set()], env
    if tier == "docs":
        return [*cmd, *docs_set()], env
    return cmd, env


def _lastfailed(cache_dir: Path) -> list[str]:
    path = cache_dir / "v" / "cache" / "lastfailed"
    try:
        return sorted(json.loads(path.read_text()))
    except (OSError, ValueError):
        return []


def _check_scope(log: Path) -> int:
    reports = [log.with_name(log.name.replace("-scope.log", f"-{t}.xml")) for t in ("gpu-full", "cpu-full")]
    if not all(r.exists() for r in reports):
        log.write_text("no junit report from both full tiers\nexit 1\n")
        return 1
    misses = scope_misses(*reports)
    lines = [f"MISSED {f}: skips on one device only; add it to GPU_EXTRA in scripts/gate.py" for f in misses]
    log.write_text("\n".join([*lines, f"exit {1 if misses else 0}"]) + "\n")
    return 1 if misses else 0


def _run_logic_with_rerun(
    tier: str,
    workers: int,
    log: Path,
    *,
    python: Path | None,
    cache_dir: Path,
    entry_bin: str | None,
) -> tuple[int, float, list[str]]:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    junit = log.with_suffix(".xml")
    cmd, env = _tier_command(tier, workers, junit, python=python, cache_dir=cache_dir, entry_bin=entry_bin)
    start = time.monotonic()
    with open(log, "w") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    failed = _lastfailed(cache_dir)
    flaky: list[str] = []
    if code == 1 and failed:
        rerun_junit = log.with_name(f"{log.stem}.rerun.xml")
        rerun_cmd = [
            str(python or sys.executable), "-m", "pytest", "-q", "-rfE",
            "-p", "no:xdist", "--lf", "--lfnf=none", "-m", "not nightly",
            "-o", f"cache_dir={cache_dir}", f"--junitxml={rerun_junit}",
            *logic_set(),
        ]
        with open(log, "a") as f:
            f.write(f"\n{len(failed)} failed; rerunning them alone to tell flaky from broken\n")
            f.write("+ " + " ".join(rerun_cmd) + "\n")
            f.flush()
            code = subprocess.run(rerun_cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if code == 0:
            flaky = failed
            with open(log, "a") as f:
                for nodeid in flaky:
                    f.write(f"FLAKY {nodeid}\n")
    with open(log, "a") as f:
        f.write(f"exit {code}\n")
    return code, time.monotonic() - start, flaky


def run_tier(
    tier: str,
    workers: int,
    log: Path,
    *,
    python: Path | None = None,
    entry_bin: str | None = None,
) -> tuple[int, float]:
    if tier == "scope":
        return _check_scope(log), 0.0
    cache_dir = log.with_name(f"{log.stem}-cache")
    if _is_logic_tier(tier):
        code, took, _ = _run_logic_with_rerun(
            tier, workers, log, python=python, cache_dir=cache_dir, entry_bin=entry_bin
        )
        return code, took
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cmd, env = _tier_command(
        tier, workers, log.with_suffix(".xml"),
        python=python, cache_dir=cache_dir, entry_bin=entry_bin,
    )
    if tier == "gpu-full":
        cov = Path(env["COVERAGE_FILE"])
        cov.parent.mkdir(parents=True, exist_ok=True)
        cov.unlink(missing_ok=True)
    start = time.monotonic()
    with open(log, "w") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    with open(log, "a") as f:
        f.write(f"exit {code}\n")
    return code, time.monotonic() - start


_DEFAULT_RUN_TIER = run_tier


def _exec_tier(
    tier: str,
    workers: int,
    log: Path,
    *,
    python: Path | None,
    entry_bin: str | None,
) -> tuple[int, float, list[str]]:
    if run_tier is _DEFAULT_RUN_TIER and _is_logic_tier(tier):
        cache_dir = log.with_name(f"{log.stem}-cache")
        return _run_logic_with_rerun(
            tier, workers, log, python=python, cache_dir=cache_dir, entry_bin=entry_bin
        )
    if run_tier is _DEFAULT_RUN_TIER:
        code, took = run_tier(tier, workers, log, python=python, entry_bin=entry_bin)
    else:
        code, took = run_tier(tier, workers, log)
    return code, took, []


def _run_static(log: Path, *, python: Path | None = None) -> tuple[int, float]:
    """Run scripts/check_static.py and the no-stock check before the test tiers."""
    py = python or Path(sys.executable)
    cmd = [str(py), str(ROOT / "scripts" / "check_static.py")]
    start = time.monotonic()
    with open(log, "w") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        code = subprocess.run(cmd, cwd=ROOT, env=_clean_env(), stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"exit {code}\n")
    if code == 0:
        code = _check_no_stock(py, log)
    return code, time.monotonic() - start


def _format_counts(counts: dict[str, int] | None) -> str:
    if not counts:
        return ""
    return f" ({counts['passed']} passed, {counts['failed'] + counts['errors']} failed, {counts['skipped']} skipped)"


def _run_with_venvs(a, head: str, tree: str, logs: Path, tiers: list[str]) -> int:
    t_gate_start = time.monotonic()
    extra_pythons = list(dict.fromkeys(
        ver for t in tiers if (ver := _logic_python(t)) is not None
    ))
    need_entry = any(_is_logic_tier(t) or t in ("gpu-full", "cpu-full", "stress") for t in tiers)
    lanes, gpu_w, logic_w = _parallel_plan(tiers, workers=getattr(a, "workers", None))
    venvs_dir = _state_dir() / "venvs"
    venvs_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gate-", dir=venvs_dir) as tmp:
        tmp_path = Path(tmp)

        def setup_venv(ver: str) -> tuple[Path, dict]:
            vlog = logs / f"{tree[:12]}-venv-{ver}.log"
            _log(f"venv {ver}: log {vlog}")
            t0 = time.monotonic()
            py = _create_venv(ver, tmp_path / f"py{ver}", vlog)
            _log(f"venv {ver}: ready in {time.monotonic() - t0:.1f}s")
            return py, _probe_env(py)

        def build_entry() -> str:
            elog = logs / f"{tree[:12]}-guest-entry.log"
            t0 = time.monotonic()
            path = _build_guest_entry(None, elog)
            _log(f"guest-entry: ready in {time.monotonic() - t0:.1f}s")
            return path

        with concurrent.futures.ThreadPoolExecutor(max_workers=2 + len(extra_pythons)) as ex:
            f314 = ex.submit(setup_venv, GATE_PYTHON)
            extra_futs = {ver: ex.submit(setup_venv, ver) for ver in extra_pythons}
            fentry = ex.submit(build_entry) if need_entry else None

            py314, probe314 = f314.result()
            done_by_tier: dict[str, dict] = {}
            if getattr(a, "static", True):
                slog = logs / f"{tree[:12]}-static.log"
                _log(f"static: log {slog}")
                scode, stook = _run_static(slog, python=py314)
                _log(f"static: exit {scode} in {stook:.1f}s")
                if scode != 0:
                    _log(slog.read_text(errors="replace"))
                    _log("static checks failed; fix them before running the test tiers.")
                    # Let background venv/entry jobs finish before tmp cleanup.
                    for fut in (*extra_futs.values(), fentry):
                        if fut is not None:
                            try:
                                fut.result()
                            except (Exception, SystemExit):  # noqa: S110 - static already failed
                                pass
                    return 1
                done_by_tier["static"] = {
                    "tier": "static", "exit": scode, "duration_s": round(stook),
                    "log": str(slog), "summary": _summary_lines(slog), "counts": None,
                }

            extra_venvs = {ver: fut.result() for ver, fut in extra_futs.items()}
            entry_bin = fentry.result() if fentry is not None else None

        _log(f"python {probe314['python']['version']}: {probe314['python']['path']}")
        _log(f"mlx {probe314['mlx']['version']}: {probe314['mlx']['path']}")
        kq_info = dict(probe314["mlx_kquant"])
        for _, probe in extra_venvs.values():
            if not probe["mlx_kquant"]["pinned"]:
                kq_info["pinned"] = False
        _log(f"mlx-kquant {kq_info['version']} (pinned={kq_info['pinned']}): {kq_info['path']}")
        for _, probe in extra_venvs.values():
            _log(f"python {probe['python']['version']}: {probe['python']['path']}")

        tier_order = (["static"] if "static" in done_by_tier else []) + tiers
        if len(lanes) > 1:
            lane_desc = " || ".join(" -> ".join(ln) for ln in lanes if ln != ["stress"])
            if ["stress"] in lanes:
                lane_desc += " ; then stress"
            _log(f"gating {head[:10]} (tree {tree[:10]}): {lane_desc} (gpu_w={gpu_w}, logic_w={logic_w})")
        else:
            _log(f"gating {head[:10]} (tree {tree[:10]}): {', '.join(tier_order)} (workers={gpu_w})")

        flaky_by_tier: dict[str, list[str]] = {}
        results_lock = threading.Lock()

        def run_lane(lane: list[str]) -> None:
            for tier in lane:
                log = logs / f"{tree[:12]}-{tier}.log"
                _log(f"{tier}: log {log}")
                is_logic = _is_logic_tier(tier)
                ver = _logic_python(tier)
                tier_py = extra_venvs[ver][0] if ver is not None else py314
                tier_w = logic_w if is_logic else gpu_w
                code, took, flaky = _exec_tier(tier, tier_w, log, python=tier_py, entry_bin=entry_bin)
                counts = _junit_counts(log.with_suffix(".xml")) if tier not in ("scope", "stress") else None
                if counts is not None and flaky and code == 0:
                    rerun = _junit_counts(log.with_name(f"{log.stem}.rerun.xml"))
                    counts = dict(counts)
                    counts["passed"] += rerun["passed"] if rerun else len(flaky)
                    counts["failed"] = 0
                    counts["errors"] = 0
                    counts["flaky"] = len(flaky)
                sanitized_flaky = [_sanitize_home(n) for n in flaky]
                with results_lock:
                    if sanitized_flaky:
                        flaky_by_tier[tier] = sanitized_flaky
                    done_by_tier[tier] = {
                        "tier": tier, "exit": code, "duration_s": round(took),
                        "log": str(log), "summary": _summary_lines(log), "counts": counts,
                    }
                note = f", {len(sanitized_flaky)} flaky" if sanitized_flaky else ""
                _log(f"{tier}: exit {code} in {took / 60:.1f} min{_format_counts(counts)}{note}")

        concurrent_lanes = [ln for ln in lanes if ln != ["stress"]]
        if len(concurrent_lanes) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(concurrent_lanes)) as ex:
                futs = [ex.submit(run_lane, ln) for ln in concurrent_lanes]
                for fut in futs:
                    fut.result()
        else:
            for ln in concurrent_lanes:
                run_lane(ln)
        if ["stress"] in lanes:
            run_lane(["stress"])

        done = [done_by_tier[t] for t in tier_order]
        passed = all(t["exit"] == 0 for t in done)
        total = time.monotonic() - t_gate_start

        cov = _state_dir() / "coverage" / ".coverage"
        if "gpu-full" in tiers and cov.exists():
            _log(f"test map: {affected_tests.write_map(cov, head, ROOT)}")
        prune_local(namespaces=(MINE,))
        result = {
            "pass": passed,
            "commit": head,
            "chip": chip(),
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_s": round(total),
            "tiers": [t["tier"] for t in done],
            "tier_durations_s": {t["tier"]: t["duration_s"] for t in done},
            "python": probe314["python"],
            "mlx": probe314["mlx"],
            "mlx_kquant": kq_info,
            "counts": {t["tier"]: t["counts"] for t in done if t["counts"] is not None},
            "flaky": flaky_by_tier,
            "log": [line for t in done for line in [f"{t['tier']}: exit {t['exit']}", *t["summary"]]],
        }
        for ver, (_, probe) in extra_venvs.items():
            tag = ver.replace(".", "")
            result[f"python_{tag}"] = probe["python"]
            if (
                probe["mlx_kquant"].get("version") != probe314["mlx_kquant"].get("version")
                or probe["mlx_kquant"].get("pinned") != probe314["mlx_kquant"].get("pinned")
            ):
                result[f"mlx_kquant_{tag}"] = probe["mlx_kquant"]
        ref = record(result, tree)
        label = "passed" if passed else "failed"
        if passed and not kq_info.get("pinned"):
            label = "passed tests on unreleased mlx-kquant (will not pass gate/gpu)"
        _log(f"{label} in {total / 60:.1f} min; recorded {ref}")
        _log("Push it with a plain `git push` (after `scripts/gate.py setup`).")
        return 0 if passed else 1


def run(a) -> int:
    if git("status", "--porcelain"):
        raise SystemExit("the tree has uncommitted changes; commit or stash them first")
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    logs = _state_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tiers = _tiers(_changed_since_main(), full=a.full, stress=a.stress)
    return _run_with_venvs(a, head, tree, logs, tiers)


def status(a) -> int:
    if not a.offline:
        subprocess.run(["git", "fetch", "--prune", "--quiet", "origin", FETCH], cwd=ROOT)
    head = git("rev-parse", a.sha)
    tree = git("rev-parse", f"{head}^{{tree}}")
    mirror = results(namespaces=(MIRROR,))
    own = [(key, r) for key, r in results().items() if key[0] == tree]
    for key, r in sorted(own, key=lambda kr: _when(kr[1])):
        where = "on origin" if key in mirror else "only on this Mac"
        kq = r.get("mlx_kquant")
        kq_note = ""
        if isinstance(kq, dict):
            kq_note = f" on mlx-kquant {kq.get('version', 'unknown')}"
            if not kq.get("pinned"):
                kq_note += " (unreleased)"
        print(f"{'passed' if r.get('pass') else 'failed'} {r.get('when')} on {r.get('chip', 'a Mac')} "
              f"in {_duration(r)}, {', '.join(r.get('tiers', []))}{kq_note}; {where}")
    base = git("merge-base", head, "origin/main", check=False) or git("merge-base", head, "main", check=False)
    gate = decide(head, base)
    if "inherits" in gate:
        print(f"inherits from {gate['inherits'][:10]}: a docs-only delta over a gated tree needs no run")
    print(f"gate/gpu would be {gate['state']}: {gate['description']}")
    return 0


def prune(a) -> int:
    subprocess.run(["git", "fetch", "--prune", "--quiet", "origin", FETCH], cwd=ROOT)
    old_mirror = [r["ref"] for r in results(namespaces=(MIRROR,)).values()
                  if datetime.now(timezone.utc) - _when(r) > WINDOW]
    removed = prune_local()
    if old_mirror and not a.local:
        git("push", "origin", *[f":{ref}" for ref in old_mirror])
    print(f"removed {len(removed)} local result(s)"
          + ("" if a.local else f" and {len(old_mirror)} on origin"))
    return 0


def scope(a) -> int:
    if not a.check:
        picked = gate_set()
        print("\n".join(picked))
        print(f"{len(picked)} folders and files", file=sys.stderr)
        return 0
    if not (a.gpu_junit and a.cpu_junit):
        raise SystemExit("scope --check needs --gpu-junit and --cpu-junit")
    misses = scope_misses(Path(a.gpu_junit), Path(a.cpu_junit))
    for f in misses:
        print(f"{f}: skips on one device only; add it to GPU_EXTRA in scripts/gate.py")
    return 1 if misses else 0


def decide_cmd(a) -> int:
    print(json.dumps(decide(a.head, a.base), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=None,
                   help="pytest-xdist workers (default: sized from CPU cores and memory)")
    r.add_argument("--full", action="store_true",
                   help="every test on the GPU with coverage, then on the CPU, the scope check, and 3.11, 3.12 and 3.13 logic")
    r.add_argument("--stress", action=argparse.BooleanOptionalAction, default=None,
                   help="force the stress tier on or off (default: when concurrency paths change)")
    r.add_argument("--static", action=argparse.BooleanOptionalAction, default=True,
                   help="run scripts/check_static.py and the no-stock check before the tests (default on)")
    s = sub.add_parser("status")
    s.add_argument("sha", nargs="?", default="HEAD")
    s.add_argument("--offline", action="store_true", help="skip the fetch from origin")
    c = sub.add_parser("scope")
    c.add_argument("--check", action="store_true", help="list files with a device skip difference outside the set")
    c.add_argument("--gpu-junit", default="")
    c.add_argument("--cpu-junit", default="")
    p = sub.add_parser("prune")
    p.add_argument("--local", action="store_true", help="leave origin alone")
    d = sub.add_parser("decide")
    d.add_argument("--head", required=True)
    d.add_argument("--base", default="")
    a = ap.parse_args(argv)
    return {"setup": setup, "run": run, "status": status, "scope": scope, "prune": prune,
            "decide": decide_cmd}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
