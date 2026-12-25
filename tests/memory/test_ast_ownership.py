"""AST ownership guards and lazy-import check for gmlx/memory/."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import gmlx

_ROOT = Path(gmlx.__file__).parent
_SETTERS = frozenset({"set_wired_limit", "set_memory_limit", "set_cache_limit"})
_WS_KEY = "max_recommended_working_set_size"


def _owned_modules():
    for py in sorted(_ROOT.rglob("*.py")):
        rel = py.relative_to(_ROOT)
        if "_vendor" in rel.parts:
            continue
        yield rel.as_posix(), ast.parse(py.read_text(), filename=str(py))


def test_only_memory_limits_touches_mlx_limit_setters():
    """No owned module outside gmlx/memory/limits.py may call, import, or
    patch mx.set_wired_limit, mx.set_memory_limit, or mx.set_cache_limit,
    including via getattr or from-imports."""
    offenders: dict[str, list[str]] = {}
    for rel, tree in _owned_modules():
        if rel == "memory/limits.py":
            continue
        # Ignore pure docstring string constants so explanatory prose can name
        # the MLX functions without tripping the code-reference guard.
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_nodes.add(id(node.body[0].value))
        hits: set[str] = set()
        for node in ast.walk(tree):
            if id(node) in docstring_nodes:
                continue
            if isinstance(node, ast.Name) and node.id in _SETTERS:
                hits.add(node.id)
            elif isinstance(node, ast.Attribute) and node.attr in _SETTERS:
                hits.add(node.attr)
            elif isinstance(node, ast.alias) and node.name in _SETTERS:
                hits.add(node.name)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in _SETTERS
            ):
                hits.add(node.value)
        if hits:
            offenders[rel] = sorted(hits)
    assert offenders == {}, f"owned files touching MLX limit setters: {offenders}"


def test_only_memory_ceiling_and_device_read_working_set_key():
    """Owned files outside gmlx/memory/ceiling.py and gmlx/device.py must not
    read max_recommended_working_set_size directly."""
    readers: list[str] = []
    for rel, tree in _owned_modules():
        if rel in ("device.py", "memory/ceiling.py"):
            continue
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_nodes.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if id(node) in docstring_nodes:
                continue
            if isinstance(node, ast.Constant) and node.value == _WS_KEY:
                readers.append(rel)
                break
    assert readers == [], f"direct working-set key readers: {readers}"


def test_memory_package_import_is_lazy_and_does_not_import_mlx():
    """Importing gmlx.memory, kernel, ceiling, or peaks must not pull in mlx.core."""
    repo_root = str(_ROOT.parent)
    code = (
        "import sys; "
        f"sys.path.insert(0, {repo_root!r}); "
        "import gmlx.memory, gmlx.memory.kernel, gmlx.memory.ceiling, gmlx.memory.peaks; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert proc.stdout.strip() == "OK"


_DELETED_SHIMS = (
    "serve/kernel_vm.py",
    "stream/wired_limit.py",
    "serve/idle_release.py",
    "serve/governor.py",
    "serve/memory.py",
    "cluster/memory.py",
)

_RETIRED_ENV_VARS = frozenset({
    "GMLX_PREFLIGHT_MEM",
    "GMLX_TOOL_PREFLIGHT",
    "GMLX_GOV_MARGIN",
    "GMLX_GOV_RESERVE_GB",
    "GMLX_ADMIT_RESERVE_GB",
    "GMLX_GOV_THROTTLE_CACHE_GB",
    "GMLX_GOV_KY",
    "GMLX_GOV_DY",
    "GMLX_GOV_KO",
    "GMLX_GOV_RUNG_TICKS",
    "GMLX_GOV_SHEDS_PER_MIN",
    "GMLX_GOV_REFUSAL_BACKOFF_S",
    "GMLX_GOV_MIN_DWELL_S",
    "GMLX_DECODE_PRESSURE",
})


def test_deleted_compatibility_shims_are_gone():
    present = [rel for rel in _DELETED_SHIMS if (_ROOT / rel).exists()]
    assert present == [], f"retired shim modules still present: {present}"


def test_retired_memory_env_vars_do_not_appear_in_gmlx():
    offenders: dict[str, list[str]] = {}
    for rel, tree in _owned_modules():
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_nodes.add(id(node.body[0].value))
        hits: set[str] = set()
        for node in ast.walk(tree):
            if id(node) in docstring_nodes:
                continue
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in _RETIRED_ENV_VARS
            ):
                hits.add(node.value)
        if hits:
            offenders[rel] = sorted(hits)
    assert offenders == {}, f"owned files reading retired env vars: {offenders}"
