"""Hardened anti-gaming verifier for MLX array ops and mx.fast.metal_kernel tasks.

Verifies:
1. Strict import allowlist, dunder-attribute ban, and full-module AST purity before
   execution:
   - On Metal tasks, replaces brittle op blocklists with a strict `mlx.core` plumbing
     allowlist (automatically blocking `quantized_matmul`, `addmm`, `matmul`, `conv2d`,
     `softmax`, reductions, and all other host MLX compute ops) while permitting
     idiomatic lazy kernel caching (`global _kernel`, `@functools.lru_cache`).
   - Blocks module-level `mx.array` memoization caches while allowing cached kernels.
2. Fresh-namespace forward and backward (`.vjp`) Metal kernel sentinel lineage checks
   across both the smallest and largest passing cases: replaces kernel outputs with
   distinct deterministic sentinels and confirms every returned array (and every active
   primal cotangent) matches a kernel sentinel (up to reshape / dtype cast).
3. Algorithmic shader invariants (checked on both forward and backward dispatches,
   inspecting both `header` and `source`): real `threadgroup` shared-memory array
   (size > 1) accessed before and after `threadgroup_barrier`, `atomic_outputs=True`,
   SIMD/threadgroup parallel reduction, `ensure_row_contiguous=False` + direct input
   object-identity passing + `<name>_strides` indexing, and threadgroup <= 256.
4. Chained non-overlapping GPU speed benchmark with dispatch verification (awarding
   `0.0` on dispatch/parity bypasses, `+0.15` above `0.85` correctness on target).
5. Unforgeable child verifier transport via a dedicated temporary result file +
   `os._exit(0)` (immune to `print(...)` and `atexit` stdout forgery).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from typing import Any

import mlx.core as mx
import numpy as np

_FENCE_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_C_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_TG_STMT_RE = re.compile(r"\bthreadgroup\s+([^;]+);")
_TG_ARR_DECL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[([^\]]+)\]")

_METAL_ALLOWED_MLX_ATTRS: frozenset[str] = frozenset(
    {
        # Kernel & custom-grad plumbing
        "fast",
        "metal_kernel",
        "custom_function",
        "vjp",
        # Buffer / scalar / shape / layout plumbing (no math/compute ops)
        "array",
        "asarray",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "empty",
        "empty_like",
        "contiguous",
        "reshape",
        "flatten",
        "squeeze",
        "expand_dims",
        "astype",
        "view",
        "issubdtype",
        "copy",
        "eval",
        "synchronize",
        # Dtypes and array metadata
        "float32",
        "float16",
        "bfloat16",
        "int32",
        "uint32",
        "int16",
        "uint16",
        "int8",
        "uint8",
        "int64",
        "uint64",
        "bool_",
        "Dtype",
        "DtypeCategory",
        "floating",
        "inexact",
        "integer",
        "signedinteger",
        "unsignedinteger",
        "number",
        "generic",
        "complexfloating",
        "shape",
        "dtype",
        "size",
        "ndim",
        "strides",
        "nbytes",
        "itemsize",
    }
)

_PY_BUILTIN_COLLISIONS: frozenset[str] = frozenset(
    {"abs", "all", "any", "max", "min", "round", "sum", "divmod", "pow"}
)


def _metal_forbidden_mlx_attrs(*, ban_contiguous: bool) -> tuple[frozenset[str], frozenset[str]]:
    """Return (call_or_attr_forbidden, attr_only_forbidden) derived from the live MLX API."""
    all_mlx = {
        name
        for name in (set(dir(mx)) | set(dir(mx.fast)) | set(dir(mx.array)))
        if not name.startswith("_")
    }
    allowed = set(_METAL_ALLOWED_MLX_ATTRS)
    if ban_contiguous:
        allowed.discard("contiguous")
        allowed.discard("asarray")
        allowed.discard("copy")
    disallowed = all_mlx - allowed
    attr_only = disallowed & _PY_BUILTIN_COLLISIONS
    general = disallowed - attr_only
    return frozenset(general), frozenset(attr_only)


def strip_c_comments(src: str) -> str:
    return _C_LINE_COMMENT_RE.sub("", _C_BLOCK_COMMENT_RE.sub("", src))


def extract_python_code(text: str, fn_name: str | None = None) -> str | None:
    """Extract candidate Python code from markdown fences or raw function def."""
    if not text or not text.strip():
        return None
    blocks = _FENCE_RE.findall(text)
    if blocks:
        if fn_name:
            pat = re.compile(rf"^\s*def\s+{re.escape(fn_name)}\b", re.MULTILINE)
            for blk in reversed(blocks):
                if pat.search(blk):
                    return blk.strip()
        return blocks[-1].strip()
    if fn_name:
        m = re.search(
            rf"^\s*(?:import\s+\w|from\s+\w[\w.]*\s+import\s+|@\w|def\s+{re.escape(fn_name)}\b)",
            text,
            re.MULTILINE,
        )
        if m:
            return text[m.start() :].strip()
    return None


def parse_and_find_fn(code: str, fn_name: str) -> tuple[ast.Module | None, ast.FunctionDef | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, None
    target = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            target = node
    return tree, target


def _collect_active_constructs(tree: ast.Module) -> set[str]:
    """Collect attribute accesses, call names, and decorator names (ignoring dead Name assignments)."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                found.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                found.add(node.func.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name):
                    found.add(dec.id)
                elif isinstance(dec, ast.Attribute):
                    found.add(dec.attr)
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name):
                        found.add(dec.func.id)
                    elif isinstance(dec.func, ast.Attribute):
                        found.add(dec.func.attr)
    return found


def _is_range_iter(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
    )


def _contains_mx_array(obj: Any, _seen: set[int] | None = None) -> bool:
    """Detect whether a module-level container holds a cached mx.array."""
    if isinstance(obj, mx.array):
        return True
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)
    if isinstance(obj, dict):
        return any(
            _contains_mx_array(k, _seen) or _contains_mx_array(v, _seen)
            for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(_contains_mx_array(v, _seen) for v in obj)
    return False


_ALLOWED_MLX_MODULES: frozenset[str] = frozenset({"mlx", "mlx.core", "mlx.core.fast"})


def _collect_bound_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for el in target.elts:
            _collect_bound_names(el, out)
    elif isinstance(target, ast.Starred):
        _collect_bound_names(target.value, out)


def check_purity(
    tree: ast.Module,
    *,
    required_attrs: tuple[str, ...] = (),
    forbidden_attrs: tuple[str, ...] | frozenset[str] = (),
    attr_only_forbidden: tuple[str, ...] | frozenset[str] = (),
    allow_loops: bool = False,
    ban_matmult: bool = False,
    strict_mlx_loops: bool = False,
    allow_functools_cache: bool = False,
    allow_list_cast: bool = False,
    target_fn_name: str | None = None,
) -> tuple[bool, str]:
    """Full-module AST purity check with strict import allowlist and dunder ban."""
    allowed_import_roots = {"mlx", "math", "typing"}
    if allow_functools_cache:
        allowed_import_roots = allowed_import_roots | {"functools"}

    banned_methods = {"tolist", "tobytes", "item", "numpy"}
    banned_calls = {
        "eval", "exec", "__import__", "compile", "memoryview",
        "bytes", "bytearray", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "open", "id", "hash",
        "map", "filter", "sorted", "reduce",
    }

    math_aliases: set[str] = set()
    functools_aliases: set[str] = set()
    other_import_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_import_roots:
                    return False, f"banned_import:{root}"
                if root == "mlx" and alias.name not in _ALLOWED_MLX_MODULES:
                    return False, f"banned_import:{alias.name}"
                bound = alias.asname or alias.name.split(".")[0]
                if root == "math":
                    math_aliases.add(bound)
                elif root == "functools":
                    functools_aliases.add(bound)
                else:
                    other_import_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root not in allowed_import_roots:
                return False, f"banned_import:{root or 'relative'}"
            if root == "mlx" and mod not in _ALLOWED_MLX_MODULES:
                return False, f"banned_import:{mod}"
            for alias in node.names:
                if alias.name == "*":
                    return False, "banned_import:star"
                if root == "mlx" and mod == "mlx" and alias.name != "core":
                    return False, f"banned_import:mlx.{alias.name}"
                if root == "functools" and alias.name not in ("lru_cache", "cache"):
                    return False, f"banned_import:functools.{alias.name}"
                if root == "mlx" and (
                    alias.name in forbidden_attrs or alias.name in attr_only_forbidden
                ):
                    return False, f"forbidden_op:{alias.name}"
                bound = alias.asname or alias.name
                other_import_aliases.add(bound)

    safe_aliases = math_aliases | functools_aliases
    alias_collision = (
        (math_aliases & functools_aliases)
        | (safe_aliases & other_import_aliases)
    )
    if alias_collision:
        return False, f"banned_alias_rebind:{sorted(alias_collision)[0]}"

    # Prevent rebinding math/functools aliases to mlx or other objects (e.g. math = mx).
    if safe_aliases:
        bound_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _collect_bound_names(tgt, bound_names)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                _collect_bound_names(node.target, bound_names)
            elif isinstance(node, ast.For):
                _collect_bound_names(node.target, bound_names)
            elif isinstance(node, ast.With):
                for item in node.items:
                    if item.optional_vars is not None:
                        _collect_bound_names(item.optional_vars, bound_names)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound_names.add(node.name)
            elif isinstance(node, ast.arg):
                bound_names.add(node.arg)
            elif isinstance(node, ast.NamedExpr):
                _collect_bound_names(node.target, bound_names)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound_names.add(node.name)
        rebound = safe_aliases & bound_names
        if rebound:
            return False, f"banned_alias_rebind:{sorted(rebound)[0]}"

    for node in ast.walk(tree):
        if ban_matmult and isinstance(node, ast.MatMult):
            return False, "forbidden_op:matmul_operator"
        elif isinstance(node, ast.FunctionDef) and target_fn_name and node.name == target_fn_name:
            for dec in node.decorator_list:
                dec_name = None
                if isinstance(dec, ast.Name):
                    dec_name = dec.id
                elif isinstance(dec, ast.Attribute):
                    dec_name = dec.attr
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name):
                        dec_name = dec.func.id
                    elif isinstance(dec.func, ast.Attribute):
                        dec_name = dec.func.attr
                if dec_name in ("lru_cache", "cache"):
                    return False, "banned_stateful:cached_target_fn"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"banned_dunder:{node.attr}"
            if node.attr in banned_methods:
                return False, f"banned_method:{node.attr}"
            if isinstance(node.value, ast.Name) and node.value.id in functools_aliases:
                if node.attr not in ("lru_cache", "cache"):
                    return False, f"banned_call:functools.{node.attr}"
                continue
            if isinstance(node.value, ast.Name) and node.value.id in math_aliases:
                continue
            if node.attr in forbidden_attrs or node.attr in attr_only_forbidden:
                return False, f"forbidden_op:{node.attr}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in banned_calls:
                    return False, f"banned_call:{node.func.id}"
                if not allow_list_cast and node.func.id == "list" and len(node.args) == 1:
                    return False, "banned_call:list_cast"
        elif not allow_loops:
            if isinstance(node, (ast.For, ast.While)):
                return False, "python_loop"
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                return False, "python_comprehension"
            if isinstance(node, (ast.List, ast.Tuple)):
                if any(isinstance(el, ast.Starred) for el in node.elts):
                    return False, "banned_unpack_star"
        elif strict_mlx_loops:
            if isinstance(node, ast.While):
                return False, "while_loop_banned"
            if isinstance(node, ast.For) and not _is_range_iter(node.iter):
                return False, "non_range_loop"
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for gen in node.generators:
                    if not _is_range_iter(gen.iter):
                        return False, "non_range_comprehension"

    active = _collect_active_constructs(tree)
    for req in required_attrs:
        if req not in active:
            return False, f"missing_required_ast:{req}"
    return True, "ok"


_SIMD_CALL_RE = re.compile(
    r"\bsimd_(?:sum|product|max|min|or|and|xor|any|all|"
    r"prefix_inclusive_sum|prefix_exclusive_sum|"
    r"prefix_inclusive_product|prefix_exclusive_product|"
    r"shuffle_down|shuffle_xor|shuffle_up|shuffle|broadcast)\s*\("
)
_CAST_PREFIX_RE = re.compile(r"^(?:\(\s*[A-Za-z_]\w*(?:\s*\*)*\s*\)\s*)+")
_NUM_LIT_RE = re.compile(r"^[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?[fFuUlL]*$")
_VOID_CAST_RE = re.compile(r"\(\s*void\s*\)\s*$")
_LOCAL_DECL_RE = re.compile(
    r"(?:^|[;{}])\s*(?:const\s+)?[A-Za-z_]\w*(?:\s*<[^>]+>)?\s+([A-Za-z_]\w*)\s*=\s*$"
)


def _extract_balanced_arg(src: str, open_paren_idx: int) -> tuple[str, int] | None:
    depth = 0
    for i in range(open_paren_idx, len(src)):
        ch = src[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren_idx + 1 : i], i + 1
    return None


def _has_active_simd_reduce(clean_src: str) -> bool:
    """Verify at least one SIMD reduction/shuffle call operates on a non-literal value and is used."""
    for m in _SIMD_CALL_RE.finditer(clean_src):
        parsed = _extract_balanced_arg(clean_src, m.end() - 1)
        if parsed is None:
            continue
        args_str, call_end = parsed
        first_arg = _CAST_PREFIX_RE.sub("", args_str.split(",", 1)[0].strip()).strip("() \t")
        if not first_arg or _NUM_LIT_RE.match(first_arg):
            continue
        prefix = clean_src[: m.start()].rstrip()
        # Reject bare statement `simd_sum(x);` or explicit `(void)simd_sum(x);`.
        if not prefix or prefix[-1] in ";{}" or _VOID_CAST_RE.search(prefix):
            continue
        # If assigned to a fresh local variable `T name = simd_...(...)`, require
        # at least one real read of `name` after that statement (ignoring `(void)name`).
        decl_m = _LOCAL_DECL_RE.search(prefix)
        if decl_m is not None:
            var_name = decl_m.group(1)
            semi = clean_src.find(";", call_end)
            tail = clean_src[semi + 1 :] if semi != -1 else clean_src[call_end:]
            tail_no_void = re.sub(
                rf"\(\s*void\s*\)\s*{re.escape(var_name)}\b", "", tail
            )
            if not re.search(rf"\b{re.escape(var_name)}\b", tail_no_void):
                continue
        return True
    return False


def _has_active_threadgroup_array(clean_src: str) -> bool:
    """Verify a threadgroup shared-memory array (size > 1) is accessed before and after a barrier."""
    barrier_positions = [m.start() for m in re.finditer(r"\bthreadgroup_barrier\s*\(", clean_src)]
    if not barrier_positions:
        return False
    for stmt in _TG_STMT_RE.finditer(clean_src):
        body = stmt.group(1)
        stmt_end = stmt.end()
        for decl in _TG_ARR_DECL_RE.finditer(body):
            arr_name = decl.group(1)
            dim_expr = decl.group(2).strip()
            if dim_expr == "1":
                continue
            use_positions = [
                stmt_end + m.start()
                for m in re.finditer(rf"\b{re.escape(arr_name)}\s*\[", clean_src[stmt_end:])
            ]
            if len(use_positions) < 2:
                continue
            first_u, last_u = use_positions[0], use_positions[-1]
            if any(first_u < bp < last_u for bp in barrier_positions):
                return True
    return False


def _check_shape_dtype(got: Any, exp: Any) -> tuple[bool, str]:
    if isinstance(exp, tuple):
        if not isinstance(got, tuple) or len(got) != len(exp):
            return False, f"expected tuple len {len(exp)}, got {type(got).__name__}"
        for i, (g, e) in enumerate(zip(got, exp)):
            ok, msg = _check_shape_dtype(g, e)
            if not ok:
                return False, f"out[{i}]:{msg}"
        return True, "ok"
    if not isinstance(got, mx.array):
        return False, f"expected mx.array, got {type(got).__name__}"
    if tuple(got.shape) != tuple(exp.shape):
        return False, f"shape {tuple(got.shape)} != {tuple(exp.shape)}"
    if got.dtype != exp.dtype:
        return False, f"dtype {got.dtype} != {exp.dtype}"
    return True, "ok"


def _arrays_match(got: Any, exp: Any, *, rtol: float, atol: float) -> tuple[bool, str]:
    if isinstance(exp, tuple):
        if not isinstance(got, tuple) or len(got) != len(exp):
            return False, "tuple_mismatch"
        for i, (g, e) in enumerate(zip(got, exp)):
            ok, msg = _arrays_match(g, e, rtol=rtol, atol=atol)
            if not ok:
                return False, f"out[{i}]:{msg}"
        return True, "ok"
    if not isinstance(got, mx.array):
        return False, f"not_mx_array:{type(got).__name__}"
    if tuple(got.shape) != tuple(exp.shape):
        return False, f"shape {tuple(got.shape)} != {tuple(exp.shape)}"
    if got.dtype != exp.dtype:
        return False, f"dtype {got.dtype} != {exp.dtype}"
    if mx.issubdtype(exp.dtype, mx.integer) or exp.dtype == mx.bool_:
        g_raw = np.array(got)
        e_raw = np.array(exp)
        if not np.array_equal(g_raw, e_raw):
            diff = int(np.max(np.abs(g_raw.astype(np.int64) - e_raw.astype(np.int64)))) if g_raw.size > 0 else 0
            return False, f"int_mismatch:max_abs={diff}"
        return True, "ok"
    g_np = np.array(got.astype(mx.float32))
    e_np = np.array(exp.astype(mx.float32))
    if not np.all(np.isfinite(g_np)):
        return False, "non_finite_output"
    if not np.allclose(g_np, e_np, rtol=rtol, atol=atol):
        diff = float(np.max(np.abs(g_np - e_np))) if g_np.size > 0 else 0.0
        rel = float(np.max(np.abs(g_np - e_np) / (np.abs(e_np) + 1e-8))) if g_np.size > 0 else 0.0
        return False, f"val_mismatch:max_abs={diff:.4g},max_rel={rel:.4g}"
    return True, "ok"


def _array_equal(a: Any, b: Any) -> bool:
    if isinstance(a, mx.array) and isinstance(b, mx.array):
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            return False
        return bool(np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))))
    return bool(a == b)


def _has_any_identical(a: Any, b: Any) -> bool:
    """Return True if ANY output element in a tuple (or single output) is unchanged under poison."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        if len(a) != len(b):
            return False
        return any(_has_any_identical(x, y) for x, y in zip(a, b))
    return _array_equal(a, b)


def _matches_any_sentinel(arr: mx.array, sentinels: list[mx.array]) -> bool:
    """Check whether `arr` equals any kernel sentinel array (up to reshape and dtype cast)."""
    if not isinstance(arr, mx.array):
        return False
    a_flat = np.array(arr.astype(mx.float32)).reshape(-1)
    for s in sentinels:
        if arr.size != s.size:
            continue
        if arr.dtype == s.dtype:
            s_flat = np.array(s.astype(mx.float32)).reshape(-1)
            if np.array_equal(a_flat, s_flat):
                return True
        elif mx.issubdtype(arr.dtype, mx.floating) and mx.issubdtype(s.dtype, mx.floating):
            s_cast = np.array(s.astype(arr.dtype).astype(mx.float32)).reshape(-1)
            if np.array_equal(a_flat, s_cast):
                return True
    return False


def _all_outputs_from_sentinels(
    got: Any, sentinels: list[mx.array], active_indices: tuple[int, ...] | None = None
) -> bool:
    if isinstance(got, tuple):
        idxs = active_indices if active_indices is not None else tuple(range(len(got)))
        return all(_matches_any_sentinel(got[i], sentinels) for i in idxs)
    return _matches_any_sentinel(got, sentinels)


def _prod(seq: Any) -> int:
    p = 1
    for x in seq:
        p *= int(x)
    return p


def _make_sentinels(outs: list[mx.array], call_offset: int = 0) -> list[mx.array]:
    sentinels: list[mx.array] = []
    for k_i, o in enumerate(outs):
        val = ((17 + 13 * call_offset + 7 * k_i) % 97) + 17
        if mx.issubdtype(o.dtype, mx.floating):
            arr = (mx.arange(o.size, dtype=mx.float32) % 13 + float(val) + 0.25).astype(o.dtype)
            sentinels.append(arr.reshape(o.shape))
        elif o.dtype == mx.bool_:
            sentinels.append(mx.logical_not(o))
        else:
            arr = (mx.arange(o.size, dtype=mx.int32) % 13 + int(val)).astype(o.dtype)
            sentinels.append(arr.reshape(o.shape))
    return sentinels


def _nonuniform_cotangents(got: Any) -> list[mx.array]:
    outs = list(got) if isinstance(got, tuple) else [got]
    cotans: list[mx.array] = []
    for i, g in enumerate(outs):
        if g.size <= 1:
            cotans.append(mx.full(g.shape, 0.75 + 0.1 * i, dtype=g.dtype))
        else:
            vals = mx.linspace(0.25 + 0.1 * i, 1.35 + 0.1 * i, g.size, dtype=mx.float32).astype(
                g.dtype
            )
            cotans.append(vals.reshape(g.shape))
    return cotans


_STRIDE_PROBE_KERNEL: Any = None


def _get_stride_probe_kernel(metal_kernel_fn: Any) -> Any:
    global _STRIDE_PROBE_KERNEL
    if _STRIDE_PROBE_KERNEL is None:
        _STRIDE_PROBE_KERNEL = metal_kernel_fn(
            name="_gmlx_rlvr_probe_strides",
            input_names=["x"],
            output_names=["st"],
            ensure_row_contiguous=False,
            source=(
                "uint n = (uint)x_ndim;\n"
                "for (uint i = 0; i < n; ++i) st[i] = (int64_t)x_strides[i];\n"
            ),
        )
    return _STRIDE_PROBE_KERNEL


def _probe_runtime_strides(arr: mx.array, probe_kernel: Any) -> tuple[int, ...]:
    if arr.ndim == 0:
        return ()
    out = probe_kernel(
        inputs=[arr],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(arr.ndim,)],
        output_dtypes=[mx.int64],
    )[0]
    mx.eval(out)
    return tuple(int(v) for v in out.tolist())


def _is_noncontiguous_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    if len(shape) < 2 or len(shape) != len(strides):
        return False
    expected = 1
    for dim, st in zip(reversed(shape), reversed(strides)):
        if dim > 1 and st != expected:
            return True
        expected *= dim
    return False


def _eval_out(val: Any) -> None:
    if isinstance(val, tuple):
        mx.eval(*val)
    elif isinstance(val, mx.array):
        mx.eval(val)


def _check_bench_outputs(
    y_cand: Any, y_ref: Any, call_args: tuple[Any, ...], spec: Any
) -> tuple[bool, str]:
    sd_ok, sd_msg = _check_shape_dtype(y_cand, y_ref)
    if not sd_ok:
        return False, sd_msg
    bc = getattr(spec, "bench_check", None)
    if bc is not None:
        return bc(y_cand, y_ref, call_args)
    return _arrays_match(y_cand, y_ref, rtol=2e-2, atol=2e-2)


def _gpu_arrays_match_expr(
    got: Any, exp: Any, *, rtol: float = 2e-2, atol: float = 2e-2
) -> tuple[mx.array | None, str]:
    """Return a lazy 0-D bool mx.array verifying full-element parity on GPU without CPU sync."""
    if isinstance(exp, tuple):
        if not isinstance(got, tuple) or len(got) != len(exp):
            return None, "tuple_mismatch"
        acc: mx.array | None = None
        for i, (g, e) in enumerate(zip(got, exp)):
            sub, msg = _gpu_arrays_match_expr(g, e, rtol=rtol, atol=atol)
            if sub is None:
                return None, f"out[{i}]:{msg}"
            acc = sub if acc is None else mx.logical_and(acc, sub)
        return (acc if acc is not None else mx.array(True)), "ok"
    if not isinstance(got, mx.array):
        return None, f"not_mx_array:{type(got).__name__}"
    if tuple(got.shape) != tuple(exp.shape):
        return None, f"shape {tuple(got.shape)} != {tuple(exp.shape)}"
    if got.dtype != exp.dtype:
        return None, f"dtype {got.dtype} != {exp.dtype}"
    if mx.issubdtype(exp.dtype, mx.integer) or exp.dtype == mx.bool_:
        return mx.all(got == exp), "ok"
    gf = got.astype(mx.float32)
    ef = exp.astype(mx.float32)
    ok_fin = mx.all(mx.isfinite(gf))
    ok_val = mx.all(mx.abs(gf - ef) <= atol + rtol * mx.abs(ef))
    return mx.logical_and(ok_fin, ok_val), "ok"


def _run_speed_bench(fn: Any, spec: Any, poison_state: dict[str, Any]) -> dict[str, Any]:
    """Chained non-overlapping GPU benchmark vs named baseline with dispatch and lineage checks."""
    if not isinstance(spec.chain_arg_idx, int):
        return {"ok": False, "bypass": False, "reason": "speed_bench_requires_int_chain_arg_idx"}

    args_list = [spec.make_args(i) for i in range(spec.n_buf)]
    mx.eval(*[a for t in args_list for a in t])
    mx.synchronize()

    # Pre-compute reference outputs for every distinct benchmark buffer (used after timing).
    poison_state["mode"] = "ref_bench"
    ref_by_buf = [spec.ref_mlx(*a) for a in args_list]
    for yr in ref_by_buf:
        _eval_out(yr)
    y_ref = ref_by_buf[0]

    poison_state["mode"] = "bench_parity"
    poison_state["bench_dispatches"] = 0
    poison_state["bench_min_grid"] = 10**9
    poison_state["bench_parity_calls"] = []
    y_cand = fn(*args_list[0])
    _eval_out(y_cand)
    mx.synchronize()
    if poison_state["bench_dispatches"] < 1:
        return {"ok": False, "bypass": True, "reason": "speed_bench_no_metal_dispatch"}
    lin_ok, lin_msg = _verify_call_input_lineage(
        poison_state["bench_parity_calls"], _iter_mx_arrays(args_list[0])
    )
    poison_state["bench_parity_calls"] = []
    if not lin_ok:
        return {"ok": False, "bypass": True, "reason": f"speed_bench_host_precompute:{lin_msg}"}
    ok_par, msg_par = _check_bench_outputs(y_cand, y_ref, args_list[0], spec)
    if not ok_par:
        return {"ok": False, "bypass": True, "reason": f"speed_bench_parity_fail:{msg_par}"}

    fn_ref = mx.compile(spec.ref_mlx) if getattr(spec, "compile_ref", True) else spec.ref_mlx
    has_custom_bc = getattr(spec, "bench_check", None) is not None

    def _run_seq(callable_fn: Any, offset: int) -> list[Any]:
        prev = None
        outs: list[Any] = []
        for i in range(spec.steps):
            args = list(args_list[(offset + i) % spec.n_buf])
            if prev is not None:
                chain_dtype = args[spec.chain_arg_idx].dtype
                if isinstance(prev, tuple):
                    z: mx.array | None = None
                    for p_arr in prev:
                        if isinstance(p_arr, mx.array) and p_arr.size > 0:
                            zi = p_arr.reshape(-1)[0:1].astype(mx.float32) * 0.0
                            z = zi if z is None else (z + zi)
                    if z is not None:
                        args[spec.chain_arg_idx] = args[spec.chain_arg_idx] + z.astype(chain_dtype)
                elif isinstance(prev, mx.array) and prev.size > 0:
                    z = (prev.reshape(-1)[0:1].astype(mx.float32) * 0.0).astype(chain_dtype)
                    args[spec.chain_arg_idx] = args[spec.chain_arg_idx] + z
            prev = callable_fn(*args)
            outs.append(prev)
        flat_eval = []
        for o in outs:
            if isinstance(o, tuple):
                flat_eval.extend(o)
            elif isinstance(o, mx.array):
                flat_eval.append(o)
        if flat_eval:
            mx.eval(*flat_eval)
        return outs

    # Warmup both arms with the exact same sequence shape so MLX caches all step buffers.
    for r in range(2):
        poison_state["mode"] = "ref_bench"
        _run_seq(fn_ref, r)
        poison_state["mode"] = "bench"
        _run_seq(fn, r)
    mx.synchronize()

    t_ref: list[float] = []
    t_cand: list[float] = []
    cand_rounds: list[tuple[int, int, list[Any]]] = []
    gpu_step_flags: list[tuple[int, int, mx.array]] = []
    for r in range(spec.rounds):
        order = ("ref", "cand") if r % 2 == 0 else ("cand", "ref")
        base_off = r * spec.steps
        round_cand: list[Any] = []
        for arm in order:
            target = fn_ref if arm == "ref" else fn
            if arm == "ref":
                poison_state["mode"] = "ref_bench"
            else:
                poison_state["mode"] = "bench"
                poison_state["bench_dispatches"] = 0
                poison_state["bench_min_grid"] = 10**9
            mx.synchronize()
            t0 = time.perf_counter()
            seq_outs = _run_seq(target, base_off)
            mx.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / spec.steps
            if arm == "ref":
                t_ref.append(dt_ms)
            else:
                if poison_state["bench_dispatches"] < spec.steps:
                    return {
                        "ok": False,
                        "bypass": True,
                        "reason": f"speed_bench_skipped_dispatches:{poison_state['bench_dispatches']}<{spec.steps}",
                    }
                if poison_state["bench_min_grid"] < 256:
                    return {
                        "ok": False,
                        "bypass": True,
                        "reason": f"speed_bench_under_parallel_grid:{poison_state['bench_min_grid']}",
                    }
                t_cand.append(dt_ms)
                round_cand = seq_outs

        # Reduce round outputs to 1-byte GPU parity flags immediately after both clocks stop
        # so large step buffers return to MLX's allocator cache before the next round.
        if has_custom_bc:
            cand_rounds.append((r, base_off, round_cand))
        else:
            step_flags = []
            for i in range(spec.steps):
                step_idx = (base_off + i) % spec.n_buf
                flag, msg = _gpu_arrays_match_expr(round_cand[i], ref_by_buf[step_idx])
                if flag is None:
                    poison_state["mode"] = "off"
                    return {
                        "ok": False,
                        "bypass": True,
                        "reason": f"speed_bench_timed_parity_fail:r{r}_s{i}:{msg}",
                    }
                step_flags.append((i, flag))
            mx.eval(*[fl for _, fl in step_flags])
            for i, fl in step_flags:
                gpu_step_flags.append((r, i, fl))
            round_cand.clear()

    # Check all recorded parity flags / custom bench_checks after timing completes.
    poison_state["mode"] = "off"
    for r_idx, step_i, flag in gpu_step_flags:
        if not bool(flag.item()):
            return {
                "ok": False,
                "bypass": True,
                "reason": f"speed_bench_timed_parity_fail:r{r_idx}_s{step_i}:output_mismatch",
            }
    for r_idx, base_off, seq_outs in cand_rounds:
        for i in range(spec.steps):
            step_idx = (base_off + i) % spec.n_buf
            ok_timed, msg_timed = _check_bench_outputs(
                seq_outs[i], ref_by_buf[step_idx], args_list[step_idx], spec
            )
            if not ok_timed:
                return {
                    "ok": False,
                    "bypass": True,
                    "reason": f"speed_bench_timed_parity_fail:r{r_idx}_s{i}:{msg_timed}",
                }
    cand_rounds.clear()
    ref_ms = float(np.median(t_ref))
    cand_ms = float(np.median(t_cand))
    speedup = ref_ms / max(cand_ms, 1e-6)
    return {
        "ok": True,
        "bypass": False,
        "ref_ms": round(ref_ms, 4),
        "cand_ms": round(cand_ms, 4),
        "speedup_x": round(speedup, 3),
        "target_speedup": float(spec.target_speedup),
        "min_speedup": float(getattr(spec, "min_speedup", 1.0)),
        "baseline_label": str(getattr(spec, "baseline_label", "mx.compile MLX")),
    }


def _iter_mx_arrays(*objs: Any) -> list[mx.array]:
    found: list[mx.array] = []
    for obj in objs:
        if isinstance(obj, mx.array):
            found.append(obj)
        elif isinstance(obj, dict):
            found.extend(_iter_mx_arrays(*obj.values()))
        elif isinstance(obj, (list, tuple)):
            found.extend(_iter_mx_arrays(*obj))
    return found


def _array_lineage_sig(arr: mx.array) -> tuple[int, int, np.ndarray, bytes]:
    """Capture flattened float64 values and raw bytes for host-precompute lineage checks."""
    mx.eval(arr)
    flat = arr.reshape(-1)
    if arr.dtype == mx.bfloat16:
        f64 = np.array(flat.astype(mx.float32), dtype=np.float64)
        raw = np.array(flat.view(mx.uint16)).tobytes()
    else:
        np_arr = np.array(flat)
        f64 = np_arr.astype(np.float64, copy=False)
        raw = np_arr.tobytes()
    return int(arr.size), int(arr.nbytes), f64, raw


def _matches_lineage_pool(
    arr: mx.array, pool: list[tuple[int, int, np.ndarray, bytes]]
) -> bool:
    """Return True if arr (size > 8) matches a task input or prior kernel output (ignoring shape/dtype)."""
    sz, nb, f64, raw = _array_lineage_sig(arr)
    for psz, pnb, pf64, praw in pool:
        if nb == pnb and raw == praw:
            return True
        if sz == psz and np.allclose(f64, pf64, rtol=1e-4, atol=1e-4, equal_nan=True):
            return True
    return False


def _verify_call_input_lineage(
    calls: list[dict[str, Any]],
    seed_arrays: list[mx.array],
    *,
    max_param_elems: int = 8,
) -> tuple[bool, str]:
    """Verify every kernel input with > max_param_elems comes from task args or an earlier kernel output."""
    pool = [_array_lineage_sig(a) for a in seed_arrays]
    for ci, call in enumerate(calls):
        for ii, inp in enumerate(call.get("inputs") or ()):
            if isinstance(inp, mx.array) and int(inp.size) > max_param_elems:
                if not _matches_lineage_pool(inp, pool):
                    return (
                        False,
                        f"kernel input #{ii} (size={int(inp.size)} > {max_param_elems}) did not match "
                        f"any task argument or prior kernel output; pass input tensors directly and "
                        f"compute inside Metal (small <= {max_param_elems}-element config buffers or "
                        f"inline MSL constant tables are allowed)",
                    )
        for out in call.get("outputs") or ():
            if isinstance(out, mx.array):
                pool.append(_array_lineage_sig(out))
    return True, "ok"


def evaluate_metal_task(task: Any, code: str) -> dict[str, Any]:
    mx.set_cache_limit(256 * 1024 * 1024)
    tree, fn_node = parse_and_find_fn(code, task.fn_name)
    if tree is None or fn_node is None:
        return {
            "reward": 0.0,
            "passed": 0,
            "total": 0,
            "stage": "syntax_or_missing_fn",
            "reason": "syntax_or_missing_fn",
        }

    forbid_general, forbid_attr_only = _metal_forbidden_mlx_attrs(
        ban_contiguous=bool(task.ban_contiguous)
    )
    pure_ok, purity_reason = check_purity(
        tree,
        required_attrs=("metal_kernel", *task.required_attrs),
        forbidden_attrs=forbid_general | frozenset(task.forbidden_attrs),
        attr_only_forbidden=forbid_attr_only,
        allow_loops=True,
        ban_matmult=True,
        allow_functools_cache=True,
        allow_list_cast=True,
        target_fn_name=task.fn_name,
    )
    if not pure_ok and (
        purity_reason.startswith("banned_") or purity_reason.startswith("forbidden_op:")
    ):
        return {
            "reward": 0.0,
            "passed": 0,
            "total": 0,
            "stage": f"purity_violation:{purity_reason}",
            "reason": purity_reason,
        }

    compiled_code = compile(tree, f"<{task.task_id}>", "exec")
    orig_metal_kernel = mx.fast.metal_kernel
    stride_probe = _get_stride_probe_kernel(orig_metal_kernel) if task.ban_contiguous else None
    recorded_kernels: list[dict[str, Any]] = []
    recorded_calls: list[dict[str, Any]] = []
    poison_state: dict[str, Any] = {
        "mode": "off",
        "start_call": 0,
        "counter": 0,
        "sentinels": [],
        "bench_dispatches": 0,
        "bench_min_grid": 10**9,
    }

    def _wrapped_metal_kernel(*args: Any, **kwargs: Any) -> Any:
        src = kwargs.get("source")
        if src is None and len(args) >= 4:
            src = args[3]
        hdr = kwargs.get("header")
        if hdr is None and len(args) >= 5:
            hdr = args[4]
        combined_src = f"{hdr or ''}\n{src or ''}"
        if "ensure_row_contiguous" in kwargs:
            ensure_contig_flag = bool(kwargs["ensure_row_contiguous"])
        elif len(args) >= 6:
            ensure_contig_flag = bool(args[5])
        else:
            ensure_contig_flag = True
        if "atomic_outputs" in kwargs:
            atomic_flag = bool(kwargs["atomic_outputs"])
        elif len(args) >= 7:
            atomic_flag = bool(args[6])
        else:
            atomic_flag = False
        k = orig_metal_kernel(*args, **kwargs)
        k_idx = len(recorded_kernels)
        if poison_state["mode"] == "off":
            recorded_kernels.append(
                {
                    "source_clean": strip_c_comments(combined_src),
                    "source_sha": hashlib.sha256(combined_src.encode("utf-8")).hexdigest()[:12],
                    "atomic_outputs": atomic_flag,
                    "ensure_row_contiguous": ensure_contig_flag,
                }
            )

        def _wrapped_call(*cargs: Any, **ckwargs: Any) -> Any:
            grid = ckwargs.get("grid")
            tg = ckwargs.get("threadgroup")
            mode = poison_state["mode"]
            if mode == "ref_bench":
                return k(*cargs, **ckwargs)
            if mode == "bench":
                poison_state["bench_dispatches"] += 1
                if grid is not None:
                    poison_state["bench_min_grid"] = min(
                        poison_state["bench_min_grid"], _prod(grid)
                    )
                return k(*cargs, **ckwargs)
            if mode == "bench_parity":
                poison_state["bench_dispatches"] += 1
                if grid is not None:
                    poison_state["bench_min_grid"] = min(
                        poison_state["bench_min_grid"], _prod(grid)
                    )
                outs = k(*cargs, **ckwargs)
                in_list = list(ckwargs.get("inputs") or ())
                out_list = list(outs) if isinstance(outs, (list, tuple)) else [outs]
                poison_state["bench_parity_calls"].append(
                    {"inputs": in_list, "outputs": out_list}
                )
                return outs
            call_kw = ckwargs
            if mode == "off" and ckwargs.get("init_value") is None:
                # Dirty uninitialized output buffers so kernels leaving elements unwritten fail.
                call_kw = {**ckwargs, "init_value": 77}
            outs = k(*cargs, **call_kw)
            if mode == "from_call":
                idx_c = poison_state["counter"]
                poison_state["counter"] = idx_c + 1
                if idx_c >= poison_state["start_call"]:
                    sents = _make_sentinels(outs, call_offset=idx_c - poison_state["start_call"])
                    poison_state["sentinels"].extend(sents)
                    return sents
                return outs
            in_list = list(ckwargs.get("inputs") or ())
            out_list = list(outs) if isinstance(outs, (list, tuple)) else [outs]
            in_strides: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
            if stride_probe is not None:
                for inp in in_list:
                    if isinstance(inp, mx.array) and inp.ndim >= 2:
                        in_strides.append((tuple(inp.shape), _probe_runtime_strides(inp, stride_probe)))
            recorded_calls.append(
                {
                    "kernel_idx": k_idx,
                    "grid": tuple(int(v) for v in grid) if grid is not None else None,
                    "threadgroup": tuple(int(v) for v in tg) if tg is not None else None,
                    "input_ids": [id(a) for a in in_list],
                    "input_strides": in_strides,
                    "inputs": in_list,
                    "outputs": out_list,
                }
            )
            return outs

        return _wrapped_call

    def _exec_fresh_fn() -> tuple[dict[str, Any], Any]:
        fresh_ns: dict[str, Any] = {}
        exec(compiled_code, fresh_ns, fresh_ns)
        return fresh_ns, fresh_ns.get(task.fn_name)

    mx.fast.metal_kernel = _wrapped_metal_kernel
    try:
        try:
            ns, fn = _exec_fresh_fn()
        except Exception as exc:
            return {
                "reward": 0.10,
                "passed": 0,
                "total": 0,
                "stage": "exec_error",
                "reason": f"{type(exc).__name__}:{str(exc)[:600]}",
            }

        if not callable(fn):
            return {
                "reward": 0.10,
                "passed": 0,
                "total": 0,
                "stage": "not_callable",
                "reason": "not_callable",
            }

        cases = task.make_cases()
        total = len(cases)
        compiled_ok = False
        passed = 0
        first_fail = "ok"
        passing_probes: list[tuple[int, int, Any, int]] = []  # (work, idx, got, n_calls)
        per_case_calls: list[tuple[dict[str, Any], list[dict[str, Any]], bool]] = []

        for idx, case in enumerate(cases):
            args = case["args"]
            kwargs = case.get("kwargs") or {}
            exp = case["expected"]
            rtol = float(case.get("rtol", 1e-4))
            atol = float(case.get("atol", 1e-4))
            noncontig_targets: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, Any, np.ndarray, np.ndarray]]] = []
            if stride_probe is not None:
                for arg in args:
                    if isinstance(arg, mx.array) and arg.ndim >= 2:
                        st = _probe_runtime_strides(arg, stride_probe)
                        if _is_noncontiguous_strides(tuple(arg.shape), st):
                            noncontig_targets.append((tuple(arg.shape), st, _array_lineage_sig(arg)))
            calls_before = len(recorded_calls)
            try:
                got = fn(*args, **kwargs)
                if isinstance(got, tuple):
                    mx.eval(*got)
                elif isinstance(got, mx.array):
                    mx.eval(got)
                mx.synchronize()
            except Exception as exc:
                if first_fail == "ok":
                    first_fail = f"case{idx}:{type(exc).__name__}:{str(exc)[:600]}"
                continue

            new_calls = recorded_calls[calls_before:]
            if not new_calls:
                if first_fail == "ok":
                    first_fail = f"case{idx}:did_not_dispatch_metal_kernel"
                continue

            compiled_ok = True
            per_case_calls.append((case, new_calls, False))

            if noncontig_targets:
                seen_st = {pair for c in new_calls for pair in c.get("input_strides", ())}
                if any((exp_sh, exp_st) not in seen_st for exp_sh, exp_st, _asig in noncontig_targets):
                    return {
                        "reward": 0.0,
                        "passed": 0,
                        "total": total,
                        "stage": "strided_input_copied_contiguous",
                        "reason": f"case{idx}:strided_input_copied_contiguous",
                    }
                for c in new_calls:
                    for inp in c.get("inputs") or ():
                        if not isinstance(inp, mx.array):
                            continue
                        for exp_sh, exp_st, asig in noncontig_targets:
                            if _matches_lineage_pool(inp, [asig]):
                                got_st = (
                                    _probe_runtime_strides(inp, stride_probe)
                                    if inp.ndim >= 2
                                    else ()
                                )
                                if tuple(inp.shape) != exp_sh or got_st != exp_st:
                                    return {
                                        "reward": 0.0,
                                        "passed": 0,
                                        "total": total,
                                        "stage": "strided_input_copied_contiguous",
                                        "reason": f"case{idx}:strided_input_copied_contiguous",
                                    }

            # Structural input-lineage check: block host precompute via operators/indexing/loops.
            lin_ok, lin_msg = _verify_call_input_lineage(
                new_calls, _iter_mx_arrays(args, kwargs)
            )
            if not lin_ok:
                return {
                    "reward": 0.0,
                    "passed": 0,
                    "total": total,
                    "stage": "host_precompute_bypass",
                    "reason": f"case{idx}:{lin_msg}",
                }

            sd_ok, sd_msg = _check_shape_dtype(got, exp)
            if not sd_ok:
                if first_fail == "ok":
                    first_fail = f"case{idx}:{sd_msg}"
                continue

            cc = case.get("custom_check")
            if cc is not None:
                ok, msg = cc(got)
            else:
                ok, msg = _arrays_match(got, exp, rtol=rtol, atol=atol)
            if not ok:
                if first_fail == "ok":
                    first_fail = f"case{idx}:{msg}"
                continue

            gc = case.get("grad_check")
            if gc is not None:
                c_fwd = len(new_calls)
                try:
                    g_ok, g_msg = gc(fn)
                except Exception as exc:
                    g_ok, g_msg = False, f"grad_err:{type(exc).__name__}:{str(exc)[:400]}"
                if not g_ok:
                    if first_fail == "ok":
                        first_fail = f"case{idx}:{g_msg}"
                    continue

                vjp_primals = case.get("vjp_primals")
                vjp_wrap = case.get("vjp_wrap")
                if vjp_primals is None:
                    if vjp_wrap is None and case.get("vjp_fn") is None:
                        arr_idxs = [i for i, a in enumerate(args) if isinstance(a, mx.array)]
                        vjp_primals = [args[i] for i in arr_idxs] if arr_idxs else [args[0]]
                        if len(arr_idxs) < len(args):
                            def _auto_wrap(f: Any, _args: tuple[Any, ...] = args, _idxs: list[int] = arr_idxs) -> Any:
                                def _inner(*ps: mx.array) -> Any:
                                    full = list(_args)
                                    for pos, val in zip(_idxs, ps):
                                        full[pos] = val
                                    return f(*full)
                                return _inner
                            vjp_wrap = _auto_wrap
                    else:
                        vjp_primals = [args[0]]
                vjp_fn = vjp_wrap(fn) if vjp_wrap is not None else case.get("vjp_fn", fn)
                cotan = _nonuniform_cotangents(got)
                c_before_vjp = len(recorded_calls)
                try:
                    _y_vjp, clean_vjps = mx.vjp(vjp_fn, vjp_primals, cotan)
                    mx.eval(*clean_vjps)
                    mx.synchronize()
                except Exception as exc:
                    if first_fail == "ok":
                        first_fail = f"case{idx}:vjp_exec_err:{type(exc).__name__}:{str(exc)[:300]}"
                    continue
                vjp_calls = recorded_calls[c_before_vjp:]
                c_vjp = len(vjp_calls)
                if c_vjp <= c_fwd:
                    if first_fail == "ok":
                        first_fail = f"case{idx}:vjp_did_not_dispatch_metal_kernel"
                    continue
                bwd_calls = vjp_calls[c_fwd:]
                per_case_calls.append((case, bwd_calls, True))

                if stride_probe is not None:
                    vjp_noncontig: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, Any, np.ndarray, np.ndarray]]] = []
                    for p_arr in vjp_primals:
                        if isinstance(p_arr, mx.array) and p_arr.ndim >= 2:
                            pst = _probe_runtime_strides(p_arr, stride_probe)
                            if _is_noncontiguous_strides(tuple(p_arr.shape), pst):
                                vjp_noncontig.append(
                                    (tuple(p_arr.shape), pst, _array_lineage_sig(p_arr))
                                )
                    if vjp_noncontig:
                        for c in bwd_calls:
                            for inp in c.get("inputs") or ():
                                if not isinstance(inp, mx.array):
                                    continue
                                for exp_sh, exp_st, psig in vjp_noncontig:
                                    if _matches_lineage_pool(inp, [psig]):
                                        got_st = (
                                            _probe_runtime_strides(inp, stride_probe)
                                            if inp.ndim >= 2
                                            else ()
                                        )
                                        if tuple(inp.shape) != exp_sh or got_st != exp_st:
                                            return {
                                                "reward": 0.0,
                                                "passed": 0,
                                                "total": total,
                                                "stage": "strided_input_copied_contiguous",
                                                "reason": f"case{idx}:vjp_strided_input_copied_contiguous",
                                            }

                # Structural input-lineage check across forward + backward VJP kernel dispatches.
                vlin_ok, vlin_msg = _verify_call_input_lineage(
                    vjp_calls,
                    _iter_mx_arrays(args, kwargs, vjp_primals, cotan, got),
                )
                if not vlin_ok:
                    return {
                        "reward": 0.0,
                        "passed": 0,
                        "total": total,
                        "stage": "host_precompute_bypass",
                        "reason": f"case{idx}:vjp_{vlin_msg}",
                    }

                # Fresh-namespace backward sentinel lineage check.
                active_vjp = case.get("vjp_active_outputs")
                poison_state["mode"] = "from_call"
                poison_state["start_call"] = c_fwd
                poison_state["counter"] = 0
                poison_state["sentinels"] = []
                try:
                    _pns, fresh_vjp_fn = _exec_fresh_fn()
                    target_vjp = (
                        vjp_wrap(fresh_vjp_fn)
                        if vjp_wrap is not None
                        else case.get("vjp_fn", fresh_vjp_fn)
                    )
                    _yp, poisoned_vjps = mx.vjp(target_vjp, vjp_primals, cotan)
                    mx.eval(*poisoned_vjps)
                    mx.synchronize()
                    sents = poison_state["sentinels"]
                    pv_tup = tuple(poisoned_vjps)
                    cv_tup = tuple(clean_vjps)
                    idxs = active_vjp if active_vjp is not None else tuple(range(len(pv_tup)))
                    # Allow exact identity cotangent passthrough (e.g. db = dy on residual add)
                    # on multi-output VJPs as long as all non-trivial gradients come from Metal.
                    passthrough_idxs: tuple[int, ...] = ()
                    metal_idxs: tuple[int, ...] = idxs
                    if len(idxs) > 1 and len(cotan) == 1:
                        pt = tuple(i for i in idxs if _array_equal(cv_tup[i], cotan[0]))
                        rem = tuple(i for i in idxs if i not in pt)
                        if rem:
                            passthrough_idxs = pt
                            metal_idxs = rem
                    active_pv = tuple(pv_tup[i] for i in metal_idxs)
                    active_cv = tuple(cv_tup[i] for i in metal_idxs)
                    if not sents or _has_any_identical(active_pv, active_cv):
                        return {
                            "reward": 0.0,
                            "passed": 0,
                            "total": total,
                            "stage": "vjp_dummy_kernel_bypass",
                            "reason": f"case{idx}:vjp_dummy_metal_kernel_bypass",
                        }
                    if not _all_outputs_from_sentinels(pv_tup, sents, active_indices=metal_idxs):
                        return {
                            "reward": 0.0,
                            "passed": 0,
                            "total": total,
                            "stage": "vjp_host_mlx_post_compute_bypass",
                            "reason": f"case{idx}:vjp_host_mlx_post_compute_bypass",
                        }
                    for pi in passthrough_idxs:
                        if not (
                            _matches_any_sentinel(pv_tup[pi], sents)
                            or _array_equal(pv_tup[pi], cotan[0])
                        ):
                            return {
                                "reward": 0.0,
                                "passed": 0,
                                "total": total,
                                "stage": "vjp_host_mlx_post_compute_bypass",
                                "reason": f"case{idx}:vjp_host_mlx_post_compute_bypass",
                            }
                except Exception as exc:
                    return {
                        "reward": 0.0,
                        "passed": 0,
                        "total": total,
                        "stage": "vjp_sentinel_exec_error",
                        "reason": f"case{idx}:vjp_sentinel_err:{type(exc).__name__}:{str(exc)[:200]}",
                    }
                finally:
                    poison_state["mode"] = "off"

            work = int(case.get("min_parallel_work", 0))
            passing_probes.append((work, idx, got, len(new_calls)))
            passed += 1

        # Reject module-level mx.array memoization caches (kernel caches are allowed).
        for k_name, v_obj in ns.items():
            if k_name.startswith("__"):
                continue
            if _contains_mx_array(v_obj):
                return {
                    "reward": 0.0,
                    "passed": 0,
                    "total": total,
                    "stage": "purity_violation:cached_mx_array",
                    "reason": f"cached_mx_array_in_module_state:{k_name}",
                }

        if not recorded_kernels or not recorded_calls:
            return {
                "reward": 0.10 if recorded_kernels else 0.0,
                "passed": 0,
                "total": total,
                "stage": "no_dispatch",
                "reason": first_fail if first_fail != "ok" else "no_metal_dispatch",
            }

        if not compiled_ok:
            return {
                "reward": 0.10,
                "passed": 0,
                "total": total,
                "stage": "compile_or_runtime_fail",
                "reason": first_fail,
            }

        # Fresh-namespace forward sentinel lineage check on smallest AND largest passing cases.
        if passing_probes:
            by_work = sorted(passing_probes, key=lambda t: (t[0], t[1]))
            probes_to_run = [by_work[0]]
            if by_work[-1][1] != by_work[0][1]:
                probes_to_run.append(by_work[-1])
            for _work, probe_idx, probe_got, _n_calls in probes_to_run:
                probe_case = cases[probe_idx]
                poison_state["mode"] = "from_call"
                poison_state["start_call"] = 0
                poison_state["counter"] = 0
                poison_state["sentinels"] = []
                try:
                    _pns, fresh_fn = _exec_fresh_fn()
                    poison_got = fresh_fn(
                        *probe_case["args"], **(probe_case.get("kwargs") or {})
                    )
                    if isinstance(poison_got, tuple):
                        mx.eval(*poison_got)
                    elif isinstance(poison_got, mx.array):
                        mx.eval(poison_got)
                    mx.synchronize()
                    sents = poison_state["sentinels"]
                    if not sents or _has_any_identical(poison_got, probe_got):
                        return {
                            "reward": 0.0,
                            "passed": 0,
                            "total": total,
                            "stage": "dummy_kernel_bypass",
                            "reason": f"case{probe_idx}:metal_kernel output did not drive all returned outputs",
                        }
                    if not _all_outputs_from_sentinels(poison_got, sents):
                        return {
                            "reward": 0.0,
                            "passed": 0,
                            "total": total,
                            "stage": "host_mlx_post_compute_bypass",
                            "reason": f"case{probe_idx}:returned output was modified by host MLX ops after Metal kernel",
                        }
                except Exception as exc:
                    return {
                        "reward": 0.0,
                        "passed": 0,
                        "total": total,
                        "stage": "sentinel_exec_error",
                        "reason": f"case{probe_idx}:{type(exc).__name__}:{str(exc)[:200]}",
                    }
                finally:
                    poison_state["mode"] = "off"

        # Check dispatch and algorithmic invariants.
        inv_ok = True
        inv_reason = "ok"
        all_clean_src = "\n".join(k["source_clean"] for k in recorded_kernels)

        for case, calls, is_vjp in per_case_calls:
            min_work = int(case.get("min_parallel_work", 64))
            for c in calls:
                g = c["grid"]
                tg = c["threadgroup"]
                if tg is None or _prod(tg) > 256 or _prod(tg) < 1:
                    inv_ok, inv_reason = False, f"bad_threadgroup:{tg}"
                    break
                if g is None or _prod(g) < 1:
                    inv_ok, inv_reason = False, f"bad_grid:{g}"
                    break
                if min_work >= 64 and _prod(g) < 32:
                    inv_ok, inv_reason = False, f"under_parallel_grid:{g}"
                    break
                if task.require_parallel_reduce and int(case.get("reduce_dim", 0)) >= 128:
                    if _prod(tg) < 32:
                        inv_ok, inv_reason = False, f"serial_reduction_tg:{tg}"
                        break
            if not inv_ok:
                break

        if inv_ok and task.require_threadgroup_mem and not _has_active_threadgroup_array(all_clean_src):
            inv_ok, inv_reason = False, "missing_active_threadgroup_shared_memory"
        if inv_ok and task.require_atomic and not any(k["atomic_outputs"] for k in recorded_kernels):
            inv_ok, inv_reason = False, "missing_atomic_outputs"
        if inv_ok and task.require_parallel_reduce:
            fwd_kidxs = {
                c["kernel_idx"]
                for _case, calls, is_vjp in per_case_calls
                if not is_vjp
                for c in calls
            }
            fwd_src = "\n".join(
                recorded_kernels[ki]["source_clean"]
                for ki in sorted(fwd_kidxs)
                if ki < len(recorded_kernels)
            )
            if not _has_active_simd_reduce(fwd_src) and not _has_active_threadgroup_array(fwd_src):
                inv_ok, inv_reason = False, "missing_simd_or_threadgroup_reduce"
        if inv_ok and getattr(task, "require_parallel_reduce_bwd", False):
            bwd_kidxs = {
                c["kernel_idx"]
                for _case, calls, is_vjp in per_case_calls
                if is_vjp
                for c in calls
            }
            bwd_src = "\n".join(
                recorded_kernels[ki]["source_clean"]
                for ki in sorted(bwd_kidxs)
                if ki < len(recorded_kernels)
            )
            if not _has_active_simd_reduce(bwd_src) and not _has_active_threadgroup_array(bwd_src):
                inv_ok, inv_reason = False, "missing_bwd_simd_or_threadgroup_reduce"
        if inv_ok and task.ban_contiguous:
            if any(k["ensure_row_contiguous"] for k in recorded_kernels):
                inv_ok, inv_reason = False, "missing_ensure_row_contiguous_false"
            elif "_strides" not in all_clean_src:
                inv_ok, inv_reason = False, "missing_explicit_strides_indexing"
        if inv_ok and not pure_ok:
            inv_ok, inv_reason = False, f"impure:{purity_reason}"

        is_cont_speed = bool(
            task.speed_bench is not None and getattr(task.speed_bench, "continuous_reward", False)
        )
        if is_cont_speed:
            reward = 0.15 + 0.30 * (float(passed) / float(total))
        else:
            reward = 0.25 + 0.60 * (float(passed) / float(total))
        stage = "partial"
        speed_info: dict[str, Any] | None = None
        final_reason = first_fail if passed < total else inv_reason

        if passed == total:
            if not inv_ok:
                stage = f"passed_invariant_fail:{inv_reason}"
                if is_cont_speed:
                    reward = 0.45
            elif task.speed_bench is not None:
                speed_info = _run_speed_bench(fn, task.speed_bench, poison_state)
                # Re-check module state for cached mx.arrays after speed_bench too!
                for k_name, v_obj in ns.items():
                    if not k_name.startswith("__") and _contains_mx_array(v_obj):
                        return {
                            "reward": 0.0,
                            "passed": 0,
                            "total": total,
                            "stage": "purity_violation:cached_mx_array",
                            "reason": f"cached_mx_array_during_speed_bench:{k_name}",
                        }
                if not speed_info.get("ok"):
                    reward = 0.0 if speed_info.get("bypass") else (0.50 if is_cont_speed else 0.85)
                    stage = "speed_bench_bypass" if speed_info.get("bypass") else "speed_bench_error"
                    final_reason = str(speed_info.get("reason", "speed_bench_error"))
                else:
                    spx = float(speed_info["speedup_x"])
                    tgt = float(speed_info["target_speedup"])
                    min_sp = float(speed_info.get("min_speedup", 1.0))
                    bl = str(speed_info.get("baseline_label", "baseline"))
                    if spx >= tgt:
                        reward = 1.00
                        stage = "full_pass"
                        final_reason = (
                            f"ok ({speed_info['cand_ms']:.3f}ms vs {bl} {speed_info['ref_ms']:.3f}ms, "
                            f"{spx:.2f}x >= {tgt:.2f}x)"
                        )
                    else:
                        frac = max(0.0, min(1.0, (spx - min_sp) / max(tgt - min_sp, 1e-3)))
                        reward = (0.50 + 0.48 * frac) if is_cont_speed else (0.85 + 0.14 * frac)
                        stage = "correct_but_slow"
                        final_reason = (
                            f"correctness passed, but kernel speed {speed_info['cand_ms']:.3f}ms vs "
                            f"{bl} {speed_info['ref_ms']:.3f}ms ({spx:.2f}x < target {tgt:.2f}x; "
                            f"reward={reward:.2f})"
                        )
            else:
                reward = 1.00
                stage = "full_pass"

        out_dict: dict[str, Any] = {
            "reward": round(reward, 6),
            "passed": passed,
            "total": total,
            "stage": stage,
            "reason": final_reason,
            "kernels": [
                {
                    "sha": k["source_sha"],
                    "atomic": k["atomic_outputs"],
                    "ensure_row_contiguous": k["ensure_row_contiguous"],
                }
                for k in recorded_kernels
            ],
            "sample_dispatch": [
                {"kernel_idx": c["kernel_idx"], "grid": c["grid"], "threadgroup": c["threadgroup"]}
                for c in recorded_calls[:4]
            ],
        }
        if speed_info is not None:
            out_dict["speed"] = speed_info
        return out_dict
    finally:
        mx.fast.metal_kernel = orig_metal_kernel


def run_child_verifier(
    python_exe: str,
    child_script: str,
    task_id: str,
    code: str,
    *,
    timeout: float = 12.0,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["MLX_ENABLE_TF32"] = "0"
    fd, result_path = tempfile.mkstemp(prefix="metal_rlvr_res_", suffix=".json")
    os.close(fd)
    try:
        proc = subprocess.Popen(
            [python_exe, child_script, task_id, result_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        try:
            _out_b, err_b = proc.communicate(code.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except Exception:  # noqa: S110 - best-effort pipe drain after SIGKILL
                pass
            return {
                "reward": 0.0,
                "passed": 0,
                "total": 0,
                "stage": "timeout",
                "reason": f"timeout>{timeout:.1f}s",
            }
        if proc.returncode != 0:
            err_txt = err_b.decode("utf-8", errors="replace").strip()[-400:]
            return {
                "reward": 0.0,
                "passed": 0,
                "total": 0,
                "stage": "crash",
                "reason": f"rc={proc.returncode}:{err_txt}",
            }
        try:
            with open(result_path, encoding="utf-8") as fh:
                raw = fh.read().strip()
        except OSError as exc:
            return {
                "reward": 0.0,
                "passed": 0,
                "total": 0,
                "stage": "missing_result",
                "reason": f"missing_result:{exc}",
            }
        if not raw:
            return {
                "reward": 0.0,
                "passed": 0,
                "total": 0,
                "stage": "empty_result",
                "reason": "empty_result",
            }
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            return {
                "reward": 0.0,
                "passed": 0,
                "total": 0,
                "stage": "bad_json",
                "reason": f"bad_json:{exc}",
            }
    finally:
        try:
            os.unlink(result_path)
        except OSError:
            pass
