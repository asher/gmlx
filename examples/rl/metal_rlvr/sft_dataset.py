"""Stage 1B on-policy context-distilled RFT collector, dataset builder, and promotion gate.

Collects verified 1-turn passes and genuine 2-turn verifier-feedback repair
trajectories directly from the target GGUF model on the 140 disjoint `sft_train`
tasks (70 VJP + 70 Perf), plus on-policy verified general Python and prose
replay traces, and exports `train.jsonl` / `valid.jsonl` (`{"messages": [...]}`)
for `gmlx train --mask-prompt --reasoning-effort ...`.

Never touches any task from `rl_train` (180), locked `dev` (10), locked
`test_ood` (36), or locked `retention` (20).
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from gmlx.gen.rollout import build_multiturn_formatter, rollout_batch, rollout_multiturn_batch
from gmlx.load.adapter import base_tensor_names
from gmlx.load.gguf_meta import read_string
from gmlx.load.headerscan import scan_gguf
from gmlx.load.loader import load_model, preflight
from gmlx.load.remap import parse_gguf_name
from gmlx.load.tokenizer import bundled_chat_template_for_arch, load_tokenizer_from_gguf
from gmlx.tune.lora import LORA_KEYS, resolve_model_arg
from gmlx.tune.rl_env import EnvWorker
from gmlx.tune.sft import SFTConfigError, TemplatedChatDataset, validate_sft_template_controls

from .eval_harness import ENV_WORKER, detect_reasoning_controls
from .prompts import TaskSpec
from .task_registry import get_sft_train_tasks
from .verifier import extract_python_code

# 24 general Python algorithm replay tasks strictly disjoint from tasks_retention.py
# (no rle, brackets, intervals, coin_change, lis, int_to_roman, spiral, topo,
# longest_unique_substring, kadane, edit_distance, two_sum, group_anagrams,
# product_except_self, lru, basic_expr, search_range, trap_water, subarrays_sum_k, primes).
GENERAL_PYTHON_REPLAY: list[dict[str, str]] = [
    {
        "id": "replay_py_01",
        "fn_name": "search_insert",
        "prompt": "Write a Python function `search_insert(nums: list[int], target: int) -> int`.\n\nGiven a sorted list of distinct integers `nums` and a `target`, return the index if found or the index where it would be inserted in order (`O(log n)`).\n\nReturn a single ```python ... ``` block.",
        "code": "def search_insert(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n",
        "check": "assert search_insert([1, 3, 5, 6], 5) == 2 and search_insert([1, 3, 5, 6], 2) == 1 and search_insert([], 7) == 0",
    },
    {
        "id": "replay_py_02",
        "fn_name": "flatten_nested",
        "prompt": "Write a Python function `flatten_nested(items: list) -> list`.\n\nRecursively flatten arbitrarily nested Python lists into a single flat list while preserving order.\n\nReturn a single ```python ... ``` block.",
        "code": "def flatten_nested(items: list) -> list:\n    out = []\n    for item in items:\n        if isinstance(item, list):\n            out.extend(flatten_nested(item))\n        else:\n            out.append(item)\n    return out\n",
        "check": "assert flatten_nested([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]",
    },
    {
        "id": "replay_py_03",
        "fn_name": "is_alnum_palindrome",
        "prompt": "Write a Python function `is_alnum_palindrome(s: str) -> bool`.\n\nReturn True iff `s` reads the same forward and backward after converting letters to lowercase and ignoring non-alphanumeric characters.\n\nReturn a single ```python ... ``` block.",
        "code": "def is_alnum_palindrome(s: str) -> bool:\n    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n    return cleaned == cleaned[::-1]\n",
        "check": "assert is_alnum_palindrome('A man, a plan, a canal: Panama') is True and is_alnum_palindrome('race a car') is False",
    },
    {
        "id": "replay_py_04",
        "fn_name": "sort_semver",
        "prompt": "Write a Python function `sort_semver(versions: list[str]) -> list[str]`.\n\nSort a list of semantic version strings `'MAJOR.MINOR.PATCH'` in ascending numeric order.\n\nReturn a single ```python ... ``` block.",
        "code": "def sort_semver(versions: list[str]) -> list[str]:\n    return sorted(versions, key=lambda v: tuple(int(p) for p in v.split('.')))\n",
        "check": "assert sort_semver(['1.10.0', '1.2.3', '0.9.1', '1.2.10']) == ['0.9.1', '1.2.3', '1.2.10', '1.10.0']",
    },
    {
        "id": "replay_py_05",
        "fn_name": "transpose_matrix",
        "prompt": "Write a Python function `transpose_matrix(grid: list[list[int]]) -> list[list[int]]`.\n\nReturn the transpose of a rectangular 2D list `grid` (empty list returns `[]`).\n\nReturn a single ```python ... ``` block.",
        "code": "def transpose_matrix(grid: list[list[int]]) -> list[list[int]]:\n    if not grid or not grid[0]:\n        return []\n    return [list(col) for col in zip(*grid)]\n",
        "check": "assert transpose_matrix([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]] and transpose_matrix([]) == []",
    },
    {
        "id": "replay_py_06",
        "fn_name": "merge_sorted_lists",
        "prompt": "Write a Python function `merge_sorted_lists(a: list[int], b: list[int]) -> list[int]`.\n\nMerge two ascending sorted lists `a` and `b` into one ascending sorted list in `O(len(a) + len(b))` time.\n\nReturn a single ```python ... ``` block.",
        "code": "def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:\n    out: list[int] = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
        "check": "assert merge_sorted_lists([1, 3, 5], [2, 3, 6]) == [1, 2, 3, 3, 5, 6]",
    },
    {
        "id": "replay_py_07",
        "fn_name": "rotate_right",
        "prompt": "Write a Python function `rotate_right(nums: list[int], k: int) -> list[int]`.\n\nReturn a new list rotated right by `k` steps (non-negative `k`; empty list returns `[]`).\n\nReturn a single ```python ... ``` block.",
        "code": "def rotate_right(nums: list[int], k: int) -> list[int]:\n    if not nums:\n        return []\n    shift = k % len(nums)\n    return nums[-shift:] + nums[:-shift] if shift else list(nums)\n",
        "check": "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3] and rotate_right([], 3) == []",
    },
    {
        "id": "replay_py_08",
        "fn_name": "longest_common_prefix",
        "prompt": "Write a Python function `longest_common_prefix(words: list[str]) -> str`.\n\nReturn the longest common prefix shared by all strings in `words`, or `''` if `words` is empty.\n\nReturn a single ```python ... ``` block.",
        "code": "def longest_common_prefix(words: list[str]) -> str:\n    if not words:\n        return ''\n    lo, hi = min(words), max(words)\n    i = 0\n    while i < len(lo) and lo[i] == hi[i]:\n        i += 1\n    return lo[:i]\n",
        "check": "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl' and longest_common_prefix([]) == ''",
    },
    {
        "id": "replay_py_09",
        "fn_name": "nth_fibonacci",
        "prompt": "Write a Python function `nth_fibonacci(n: int) -> int`.\n\nReturn the `n`-th Fibonacci number (`F(0) = 0, F(1) = 1`) in `O(n)` time and `O(1)` space.\n\nReturn a single ```python ... ``` block.",
        "code": "def nth_fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "check": "assert nth_fibonacci(0) == 0 and nth_fibonacci(1) == 1 and nth_fibonacci(10) == 55",
    },
    {
        "id": "replay_py_10",
        "fn_name": "gcd_lcm",
        "prompt": "Write a Python function `gcd_lcm(a: int, b: int) -> tuple[int, int]`.\n\nGiven two positive integers `a` and `b`, return `(gcd(a, b), lcm(a, b))`.\n\nReturn a single ```python ... ``` block.",
        "code": "def gcd_lcm(a: int, b: int) -> tuple[int, int]:\n    x, y = a, b\n    while y:\n        x, y = y, x % y\n    return (x, (a // x) * b)\n",
        "check": "assert gcd_lcm(12, 18) == (6, 36) and gcd_lcm(7, 5) == (1, 35)",
    },
    {
        "id": "replay_py_11",
        "fn_name": "unique_grid_paths",
        "prompt": "Write a Python function `unique_grid_paths(m: int, n: int) -> int`.\n\nReturn the number of distinct paths from top-left to bottom-right of an `m x n` grid moving only right or down.\n\nReturn a single ```python ... ``` block.",
        "code": "def unique_grid_paths(m: int, n: int) -> int:\n    dp = [1] * n\n    for _ in range(1, m):\n        for c in range(1, n):\n            dp[c] += dp[c - 1]\n    return dp[-1]\n",
        "check": "assert unique_grid_paths(3, 7) == 28 and unique_grid_paths(3, 2) == 3",
    },
    {
        "id": "replay_py_12",
        "fn_name": "pascal_row",
        "prompt": "Write a Python function `pascal_row(row_index: int) -> list[int]`.\n\nReturn the 0-indexed `row_index`-th row of Pascal's triangle.\n\nReturn a single ```python ... ``` block.",
        "code": "def pascal_row(row_index: int) -> list[int]:\n    row = [1] * (row_index + 1)\n    for i in range(2, row_index + 1):\n        for j in range(i - 1, 0, -1):\n            row[j] += row[j - 1]\n    return row\n",
        "check": "assert pascal_row(0) == [1] and pascal_row(4) == [1, 4, 6, 4, 1]",
    },
    {
        "id": "replay_py_13",
        "fn_name": "can_reach_end",
        "prompt": "Write a Python function `can_reach_end(jumps: list[int]) -> bool`.\n\nStarting at index 0, `jumps[i]` is the maximum jump length from index `i`. Return True iff the last index is reachable.\n\nReturn a single ```python ... ``` block.",
        "code": "def can_reach_end(jumps: list[int]) -> bool:\n    reach = 0\n    for i, step in enumerate(jumps):\n        if i > reach:\n            return False\n        reach = max(reach, i + step)\n    return True\n",
        "check": "assert can_reach_end([2, 3, 1, 1, 4]) is True and can_reach_end([3, 2, 1, 0, 4]) is False",
    },
    {
        "id": "replay_py_14",
        "fn_name": "majority_element",
        "prompt": "Write a Python function `majority_element(nums: list[int]) -> int`.\n\nReturn the element that appears strictly more than `len(nums) // 2` times using `O(1)` extra space.\n\nReturn a single ```python ... ``` block.",
        "code": "def majority_element(nums: list[int]) -> int:\n    cand = nums[0]\n    count = 0\n    for x in nums:\n        if count == 0:\n            cand = x\n        count += 1 if x == cand else -1\n    return cand\n",
        "check": "assert majority_element([2, 2, 1, 1, 1, 2, 2]) == 2",
    },
    {
        "id": "replay_py_15",
        "fn_name": "moving_average",
        "prompt": "Write a Python function `moving_average(vals: list[float], window: int) -> list[float]`.\n\nReturn the list of sliding-window averages of length `window` across `vals` (`len(vals) >= window >= 1`).\n\nReturn a single ```python ... ``` block.",
        "code": "def moving_average(vals: list[float], window: int) -> list[float]:\n    cur = sum(vals[:window])\n    out = [cur / window]\n    for i in range(window, len(vals)):\n        cur += vals[i] - vals[i - window]\n        out.append(cur / window)\n    return out\n",
        "check": "assert moving_average([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]",
    },
    {
        "id": "replay_py_16",
        "fn_name": "caesar_shift",
        "prompt": "Write a Python function `caesar_shift(text: str, shift: int) -> str`.\n\nShift ASCII letters in `text` forward by `shift` positions preserving case and leaving non-letters unchanged.\n\nReturn a single ```python ... ``` block.",
        "code": "def caesar_shift(text: str, shift: int) -> str:\n    out = []\n    for ch in text:\n        if 'a' <= ch <= 'z':\n            out.append(chr(ord('a') + (ord(ch) - ord('a') + shift) % 26))\n        elif 'A' <= ch <= 'Z':\n            out.append(chr(ord('A') + (ord(ch) - ord('A') + shift) % 26))\n        else:\n            out.append(ch)\n    return ''.join(out)\n",
        "check": "assert caesar_shift('Hello, World!', 3) == 'Khoor, Zruog!'",
    },
    {
        "id": "replay_py_17",
        "fn_name": "invert_mapping",
        "prompt": "Write a Python function `invert_mapping(d: dict[str, int]) -> dict[int, list[str]]`.\n\nInvert `d` so each integer value maps to a sorted list of keys that had that value.\n\nReturn a single ```python ... ``` block.",
        "code": "def invert_mapping(d: dict[str, int]) -> dict[int, list[str]]:\n    inv: dict[int, list[str]] = {}\n    for k, v in d.items():\n        inv.setdefault(v, []).append(k)\n    return {v: sorted(ks) for v, ks in inv.items()}\n",
        "check": "assert invert_mapping({'b': 1, 'a': 1, 'c': 2}) == {1: ['a', 'b'], 2: ['c']}",
    },
    {
        "id": "replay_py_18",
        "fn_name": "eval_rpn",
        "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int`.\n\nEvaluate Reverse Polish Notation tokens containing integers and `+`, `-`, `*`, `/` (integer division truncating toward zero).\n\nReturn a single ```python ... ``` block.",
        "code": "def eval_rpn(tokens: list[str]) -> int:\n    st: list[int] = []\n    for tok in tokens:\n        if tok in ('+', '-', '*', '/'):\n            b = st.pop()\n            a = st.pop()\n            if tok == '+':\n                st.append(a + b)\n            elif tok == '-':\n                st.append(a - b)\n            elif tok == '*':\n                st.append(a * b)\n            else:\n                st.append(int(a / b))\n        else:\n            st.append(int(tok))\n    return st[-1]\n",
        "check": "assert eval_rpn(['2', '1', '+', '3', '*']) == 9 and eval_rpn(['4', '13', '5', '/', '+']) == 6",
    },
    {
        "id": "replay_py_19",
        "fn_name": "dedup_preserve_order",
        "prompt": "Write a Python function `dedup_preserve_order(items: list) -> list`.\n\nReturn a list with duplicate hashable items removed while preserving first-occurrence order.\n\nReturn a single ```python ... ``` block.",
        "code": "def dedup_preserve_order(items: list) -> list:\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
        "check": "assert dedup_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
    },
    {
        "id": "replay_py_20",
        "fn_name": "max_stock_profit",
        "prompt": "Write a Python function `max_stock_profit(prices: list[int]) -> int`.\n\nReturn the maximum profit from buying once and selling once later (or `0` if no profit is possible).\n\nReturn a single ```python ... ``` block.",
        "code": "def max_stock_profit(prices: list[int]) -> int:\n    if not prices:\n        return 0\n    lo = prices[0]\n    best = 0\n    for p in prices[1:]:\n        if p < lo:\n            lo = p\n        elif p - lo > best:\n            best = p - lo\n    return best\n",
        "check": "assert max_stock_profit([7, 1, 5, 3, 6, 4]) == 5 and max_stock_profit([7, 6, 4]) == 0",
    },
    {
        "id": "replay_py_21",
        "fn_name": "count_set_bits",
        "prompt": "Write a Python function `count_set_bits(n: int) -> int`.\n\nReturn the number of 1-bits in the binary representation of non-negative integer `n`.\n\nReturn a single ```python ... ``` block.",
        "code": "def count_set_bits(n: int) -> int:\n    c = 0\n    while n > 0:\n        n &= n - 1\n        c += 1\n    return c\n",
        "check": "assert count_set_bits(0) == 0 and count_set_bits(11) == 3 and count_set_bits(255) == 8",
    },
    {
        "id": "replay_py_22",
        "fn_name": "chunk_list",
        "prompt": "Write a Python function `chunk_list(items: list, size: int) -> list[list]`.\n\nSplit `items` into consecutive sublists of length `size` (the last chunk may be shorter).\n\nReturn a single ```python ... ``` block.",
        "code": "def chunk_list(items: list, size: int) -> list[list]:\n    return [items[i : i + size] for i in range(0, len(items), size)]\n",
        "check": "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]] and chunk_list([], 3) == []",
    },
    {
        "id": "replay_py_23",
        "fn_name": "top_k_frequent",
        "prompt": "Write a Python function `top_k_frequent(words: list[str], k: int) -> list[str]`.\n\nReturn the `k` most frequent strings in `words`, ordered by descending frequency and ascending lexicographical order on ties.\n\nReturn a single ```python ... ``` block.",
        "code": "def top_k_frequent(words: list[str], k: int) -> list[str]:\n    counts: dict[str, int] = {}\n    for w in words:\n        counts[w] = counts.get(w, 0) + 1\n    return sorted(counts, key=lambda w: (-counts[w], w))[:k]\n",
        "check": "assert top_k_frequent(['i', 'love', 'code', 'i', 'love', 'mlx'], 2) == ['i', 'love']",
    },
    {
        "id": "replay_py_24",
        "fn_name": "matrix_diag_sum",
        "prompt": "Write a Python function `matrix_diag_sum(mat: list[list[int]]) -> int`.\n\nReturn the sum of elements on the primary and secondary diagonals of a square matrix `mat` without double-counting the center element when `len(mat)` is odd.\n\nReturn a single ```python ... ``` block.",
        "code": "def matrix_diag_sum(mat: list[list[int]]) -> int:\n    n = len(mat)\n    total = sum(mat[i][i] + mat[i][n - 1 - i] for i in range(n))\n    if n % 2 == 1:\n        total -= mat[n // 2][n // 2]\n    return total\n",
        "check": "assert matrix_diag_sum([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 25 and matrix_diag_sum([[1, 2], [3, 4]]) == 10",
    },
]

# 16 general prose and technical reasoning prompts (unrelated to Metal/MLX and disjoint from
# pydoc(pathlib) used by gmlx kld) collected on-policy from the target model to anchor prose
# next-token distributions and natural thinking length during Stage 1B RFT.
GENERAL_PROSE_REPLAY: list[dict[str, str]] = [
    {"id": "replay_prose_01", "prompt": "Explain why ocean tides have two high waters per day on most coastlines in two concise paragraphs."},
    {"id": "replay_prose_02", "prompt": "Compare B-trees and log-structured merge-trees (LSM-trees) for write-heavy vs read-heavy database workloads."},
    {"id": "replay_prose_03", "prompt": "A fair six-sided die is rolled twice. What is the probability that the sum is 8 given that the first roll is odd? Show the steps briefly."},
    {"id": "replay_prose_04", "prompt": "Why does IEEE 754 floating-point addition fail to be associative? Give a short concrete example."},
    {"id": "replay_prose_05", "prompt": "Explain how negative feedback stabilizes an operational amplifier circuit and what happens when phase margin approaches zero."},
    {"id": "replay_prose_06", "prompt": "Summarize the main differences between TCP Reno congestion control and BBR in three short bullet points."},
    {"id": "replay_prose_07", "prompt": "Why does bread go stale faster in a refrigerator than at room temperature, yet keep well in a freezer?"},
    {"id": "replay_prose_08", "prompt": "Prove concisely that the square root of 3 is irrational."},
    {"id": "replay_prose_09", "prompt": "Explain the difference between symmetric-key encryption, asymmetric encryption, and cryptographic hash functions, and how TLS combines them."},
    {"id": "replay_prose_10", "prompt": "What causes false sharing in multi-core CPU programs, and what are two practical ways to eliminate it?"},
    {"id": "replay_prose_11", "prompt": "Explain how mRNA vaccines instruct cells to trigger an immune response without altering nuclear DNA."},
    {"id": "replay_prose_12", "prompt": "Describe the tradeoff between precision and recall in binary classification and when F1 score can be misleading."},
    {"id": "replay_prose_13", "prompt": "Why do high-altitude aircraft fly faster in true airspeed than indicated airspeed?"},
    {"id": "replay_prose_14", "prompt": "Explain what copy-on-write fork does in Unix operating systems and why garbage-collected runtimes can defeat it."},
    {"id": "replay_prose_15", "prompt": "How does a Kalman filter balance process noise and measurement noise when updating a state estimate?"},
    {"id": "replay_prose_16", "prompt": "Write a brief, clear checklist for diagnosing a sudden p99 latency spike in a stateless web service."},
]

_CANDIDATE_LORA_KEYS: tuple[str, ...] = (
    *LORA_KEYS,
    "self_attn.gate_proj",
    "self_attn.attn_gate",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
    "linear_attn.out_proj",
)

# Temporary API syntax references appended ONLY during Pass-2 context distillation on cold-start
# sft_train tasks that score 0 passes in Pass 1. Stripped before saving, and any assistant trace
# referencing the note is discarded. Contains only general MLX/Metal API syntax (never solutions).
_VJP_API_HINT = (
    "\n\nTemporary MLX API syntax reference (do not refer to this note in your reply):\n"
    "- In MLX, `@mx.custom_function` registers a function and `@fn.vjp` defines `def _bwd(primals, cotangents, outputs):`.\n"
    "- MLX has NO `ctx.save_for_backward`: `primals`, `cotangents`, and `outputs` are passed directly.\n"
    "- IMPORTANT arity rule: if `fn(x)` takes 1 argument, `primals` is that single `mx.array` directly (NOT a 1-tuple), "
    "and `_bwd` returns a single `mx.array` (or `(dx,)`). If `fn(a, b, ...)` takes 2+ arguments, `primals` is a tuple "
    "`(a, b, ...)` and `_bwd` must return a tuple of matching length `(da, db, ...)` (use `None` for non-array scalar args).\n"
    "- Similarly, if `fn` returns 1 output, `cotangents` and `outputs` are single `mx.array`s; if it returns a tuple, they are tuples.\n"
    "- Both forward and backward must compute inside `mx.fast.metal_kernel` (no host MLX math on outputs or gradients)."
)

_VJP_STRIDED_EXTRA = (
    "\n- For explicit-stride tasks: pass `ensure_row_contiguous=False` on BOTH forward and backward kernels, pass the raw "
    "strided inputs directly (never `mx.contiguous` or `.copy()`), and index `x[r * x_strides[0] + c * x_strides[1]]`."
)

_VJP_REDUCE_EXTRA = (
    "\n- For row-reduction VJP tasks: BOTH forward and backward kernels must use parallel row reductions "
    "(`threadgroup <= 256`, one SIMD/threadgroup per row using `simd_sum`/`simd_max` + `threadgroup` memory, never 1-thread-per-row loops)."
)

_GEMM_API_HINT = (
    "\n\nTemporary Metal simdgroup_matrix API reference (do not refer to this note in your reply):\n"
    "- Put `header='#include <metal_simdgroup_matrix>\\n'` in `header=` with a trailing `\\n` (NOT inside `source=`, and "
    "never omit `\\n` or MLX concatenates `#include <metal_simdgroup_matrix>[[kernel]]` and fails to compile).\n"
    "- Exact type names are `simdgroup_float8x8` and `simdgroup_half8x8` (NOT `simdgroup_float<8, 8>`). Use `constexpr uint` "
    "or `const uint` for local tile constants (never `constant uint` on local variables).\n"
    "- Initialize accumulators with `make_filled_simdgroup_matrix<float, 8, 8>(0.0f)` (or `<half, 8, 8>(half(0.0f))`).\n"
    "- MLX may bind small inputs in `constant` address space where `simdgroup_load` fails: ALWAYS stage A and B tiles into "
    "`threadgroup` shared memory with scalar element loops and zero-padding for out-of-bounds indices so ONE uniform "
    "`simdgroup_matrix` loop handles both large and odd/small shapes cleanly (no separate scalar fallback needed).\n"
    "- Exact MSL signatures: `simdgroup_load(frag, ptr, stride)` (3 args, non-transposed; transpose during `threadgroup` "
    "staging or use 5-arg `simdgroup_load(frag, ptr, stride, ulong2(0), true)`, never 4 args), "
    "`simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);` (ALWAYS 4-arg void in-place, never `acc = ...` and never 3 args), "
    "and `simdgroup_store(acc, &Cs[...], stride)` into `threadgroup` scratch followed by `threadgroup_barrier` and a "
    "`for (uint i = tid; i < BM * BN; i += tgs)` bounds-checked epilogue+store loop covering ALL `BM * BN` output elements.\n"
    "- Standard Apple Silicon 32x32 tile with 4 simdgroups (`threadgroup=(128, 1, 1)`, 2x2 `8x8` fragments per simdgroup): "
    "launch `grid=(((N + 31) // 32) * 128, (M + 31) // 32, 1)` (remember `grid` is TOTAL threads)."
)

_PERF_API_HINT = (
    "\n\nTemporary Metal optimization API reference (do not refer to this note in your reply):\n"
    "- Output buffers are initialized to non-zero sentinel values before launch: explicitly write EVERY output slot "
    "(including trailing zero-filled compaction slots) or pass `init_value=0` when accumulating with atomics.\n"
    "- Use 32-lane SIMD intrinsics (`simd_sum`, `simd_max`, `simd_min`, `simd_prefix_inclusive_sum`, "
    "`simd_prefix_exclusive_sum`, `simd_shuffle_xor`) with `threadgroup` shared memory (`threadgroup <= 256`, `grid` = total threads).\n"
    "- For quantized GEMV, decode nibbles/bytes in registers inside the reduction loop without materializing float32 weight matrices."
)

_HINT_REF_RE = re.compile(
    r"\b(?:"
    r"the\s+hint|hint\s+above|provided\s+hint|api\s+hint|"
    r"note\s+above|as\s+noted\s+above|provided\s+note|temporary\s+note|per\s+the\s+note|"
    r"temporary\s+mlx|temporary\s+metal|do\s+not\s+refer\s+to\s+this\s+note|"
    r"reference\s+above|syntax\s+reference\s+above|provided\s+snippet|given\s+above"
    r")\b",
    re.IGNORECASE,
)


def api_hint_for_task(task: TaskSpec) -> str:
    """Return a concise general MLX/Metal API syntax reference for Pass-2 context distillation."""
    if "vjp" in task.family:
        hint = _VJP_API_HINT
        if task.ban_contiguous:
            hint += _VJP_STRIDED_EXTRA
        if task.require_parallel_reduce or task.require_parallel_reduce_bwd:
            hint += _VJP_REDUCE_EXTRA
        return hint
    if task.family == "perf_gemm":
        return _GEMM_API_HINT
    return _PERF_API_HINT


def contains_hint_reference(text: str) -> bool:
    """Return True if a reasoning trace or answer references the temporary API hint."""
    return bool(text and _HINT_REF_RE.search(text))


def _verify_replay_examples() -> None:
    for item in GENERAL_PYTHON_REPLAY:
        ns: dict[str, Any] = {}
        exec(compile(item["code"], f"<{item['id']}>", "exec"), ns, ns)
        exec(compile(item["check"], f"<{item['id']}_chk>", "exec"), ns, ns)


def _run_python_replay_check(code: str, check_src: str) -> tuple[bool, str]:
    driver = (
        "import json, sys\n"
        "code = sys.stdin.read()\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(code, '<replay>', 'exec'), ns, ns)\n"
        f"    exec(compile({check_src!r}, '<replay_chk>', 'exec'), ns, ns)\n"
        "    print(json.dumps({'passed': True, 'reason': 'ok'}))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'passed': False, 'reason': f'{type(e).__name__}:{str(e)[:200]}'}))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", driver],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out_b, err_b = proc.communicate(code.encode("utf-8"), timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=1.0)
        except Exception:  # noqa: S110 - best-effort pipe drain after SIGKILL
            pass
        return False, "timeout>5.0s"
    if proc.returncode != 0:
        return False, f"rc={proc.returncode}:{err_b.decode('utf-8', errors='replace')[-200:]}"
    lines = [ln for ln in out_b.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return False, "empty"
    res = json.loads(lines[-1])
    return bool(res.get("passed")), str(res.get("reason", ""))


def load_gguf_tokenizer(model_path: str) -> tuple[Any, str]:
    """Load the GGUF tokenizer in <1s without loading any model weights."""
    cand, _note, err = resolve_model_arg(model_path)
    resolved = os.path.expanduser(cand) if not err else os.path.expanduser(model_path)
    pf = preflight(resolved)
    shard0 = pf.shards[0] if pf.shards else resolved
    scan = scan_gguf(shard0, include_tensors=False, array_limit=10_000_000)
    arch = read_string(scan.kv, "general.architecture") or str(scan.kv.get("general.architecture", ""))
    override = bundled_chat_template_for_arch(arch)
    tok = load_tokenizer_from_gguf(scan.kv, arch, chat_template_override=override)
    return tok, arch


def detect_adapter_targets(model_path: str) -> dict[str, Any]:
    """Inspect a GGUF header and return exact adaptable dense keys and layer count.

    Ensures Stage 1B `gmlx train --num-layers ... --keys ...` and Stage 2
    `gmlx rl --num-layers ... --keys ...` cover the exact same dense modules
    across architectures (for example adding `self_attn.gate_proj` on
    Muse-Glimmer or `linear_attn.out_proj` on Qwen3.5 without passing
    unmatched keys that `gmlx train --keys` refuses).
    """
    cand, _note, err = resolve_model_arg(model_path)
    resolved = os.path.expanduser(cand) if not err else os.path.expanduser(model_path)
    pf = preflight(resolved)
    shard0 = pf.shards[0] if pf.shards else resolved
    scan = scan_gguf(shard0, include_tensors=False)
    arch = read_string(scan.kv, "general.architecture") or str(scan.kv.get("general.architecture", ""))
    blocks = scan.kv.get(f"{arch}.block_count") if arch else None
    nextn = (scan.kv.get(f"{arch}.nextn_predict_layers") or 0) if arch else 0
    kv_n_layer = (
        int(blocks) - int(nextn)
        if blocks is not None and not isinstance(blocks, bool)
        else None
    )
    names = base_tensor_names(resolved)
    layers: set[int] = set()
    rel_keys: set[str] = set()
    for name in names:
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
            bid = int(parts[1])
            if kv_n_layer is not None and bid >= kv_n_layer:
                continue
            layers.add(bid)
            if name.endswith(".weight"):
                dec = parse_gguf_name(arch, name)
                if dec.kind == dec.KIND_MAP and dec.hf_name:
                    m = re.search(r"\.layers\.\d+\.(.+)\.weight$", dec.hf_name)
                    if m:
                        rel_keys.add(m.group(1))
    matched = [k for k in _CANDIDATE_LORA_KEYS if k in rel_keys]
    if not matched:
        matched = list(LORA_KEYS)
    return {
        "arch": arch,
        "num_layers": kv_n_layer if kv_n_layer is not None else len(layers),
        "keys": matched,
    }


def _build_assistant_msg(
    reasoning: str,
    content: str,
    *,
    include_reasoning: bool = True,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content.strip()}
    if include_reasoning and reasoning and reasoning.strip():
        msg["reasoning_content"] = reasoning.strip()
    return msg


def build_messages_row(
    prompt: str,
    reasoning: str,
    content: str,
    *,
    include_reasoning: bool = True,
) -> dict[str, Any]:
    """Build a 1-turn `{"messages": [...]}` training row."""
    return {
        "messages": [
            {"role": "user", "content": prompt},
            _build_assistant_msg(reasoning, content, include_reasoning=include_reasoning),
        ]
    }


def build_repair_messages_row(
    prompt: str,
    t0_reasoning: str,
    t0_content: str,
    obs_text: str,
    t1_reasoning: str,
    t1_content: str,
    *,
    include_reasoning: bool = True,
) -> dict[str, Any]:
    """Build a 2-turn repair `{"messages": [...]}` row (`mask_prompt=True` scores only Turn 1)."""
    return {
        "messages": [
            {"role": "user", "content": prompt},
            _build_assistant_msg(t0_reasoning, t0_content, include_reasoning=include_reasoning),
            {"role": "user", "content": obs_text},
            _build_assistant_msg(t1_reasoning, t1_content, include_reasoning=include_reasoning),
        ]
    }


def _balance_bucket(family: str) -> str:
    if family.startswith("vjp_elem"):
        return "vjp_elem"
    return family


def _normalize_code(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in (code or "").strip().splitlines())


def build_balanced_rft_split(
    metal_records: list[dict[str, Any]],
    replay_python_records: list[dict[str, Any]],
    replay_prose_records: list[dict[str, Any]],
    *,
    tokenizer: Any | None = None,
    template_kwargs: dict[str, Any] | None = None,
    include_reasoning: bool = True,
    max_seq_length: int = 6144,
    max_elem_tasks: int = 18,
    target_repair_frac: float = 0.33,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Assemble balanced, filtered, validated train/valid `messages` splits from collected RFT records.

    Pure function (CPU-testable): enforces `sft_train`-only split hygiene, strips hint leaks,
    filters verbatim t0 == t1 repeats, caps over-represented `vjp_elem*`, balances 1-turn vs
    2-turn repair rows (~67% / ~33%), and validates every row against `TemplatedChatDataset`.
    """
    sft_by_id = {t.task_id: t for t in get_sft_train_tasks()}
    rng_s = random.Random(seed)
    extra = dict(template_kwargs or {})

    n_hint_filtered = 0
    n_repeat_filtered = 0
    n_too_long_filtered = 0
    n_mask_err_filtered = 0
    n_invalid_split_filtered = 0

    def _validate_row(row: dict[str, Any]) -> int | None:
        nonlocal n_too_long_filtered, n_mask_err_filtered
        if tokenizer is None:
            return 0
        ds = TemplatedChatDataset(
            [row],
            tokenizer,
            mask_prompt=True,
            template_kwargs=extra,
            max_seq_length=max_seq_length,
        )
        try:
            toks, _off = ds.process(row)
        except SFTConfigError:
            n_mask_err_filtered += 1
            return None
        if len(toks) > max_seq_length:
            n_too_long_filtered += 1
            return None
        return len(toks)

    # Group clean, validated Metal candidates per sft_train task_id into 1-turn and 2-turn lists.
    per_task_1t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    per_task_2t: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for rec in metal_records:
        tid = str(rec.get("task_id", ""))
        if tid not in sft_by_id:
            n_invalid_split_filtered += 1
            continue
        task = sft_by_id[tid]
        rec_type = str(rec.get("type", "1turn"))
        used_hint = bool(rec.get("used_hint", False))
        if rec_type == "1turn":
            rc = str(rec.get("reasoning_content") or "")
            ans = str(rec.get("content") or "")
            if not ans.strip():
                continue
            if used_hint and (contains_hint_reference(rc) or contains_hint_reference(ans)):
                n_hint_filtered += 1
                continue
            row = build_messages_row(task.prompt, rc, ans, include_reasoning=include_reasoning)
            tlen = _validate_row(row)
            if tlen is None:
                continue
            per_task_1t[tid].append({
                "row": row,
                "task_id": tid,
                "family": task.family,
                "pillar": "vjp" if "vjp" in task.family else "perf",
                "type": "1turn",
                "used_hint": used_hint,
                "tokens": tlen,
            })
        elif rec_type == "2turn":
            rec_turns = rec.get("turns")
            if isinstance(rec_turns, list) and len(rec_turns) >= 2:
                if any(
                    not str(t.get("content") or "").strip()
                    for t in rec_turns
                ) or any(
                    not str(t.get("observation") or "").strip()
                    for t in rec_turns[:-1]
                ):
                    continue
                t_prev_ans = str(rec_turns[-2].get("content") or "")
                t_last_ans = str(rec_turns[-1].get("content") or "")
                c0 = extract_python_code(t_prev_ans, fn_name=task.fn_name) or ""
                c1 = extract_python_code(t_last_ans, fn_name=task.fn_name) or ""
                if c0 and c1 and _normalize_code(c0) == _normalize_code(c1):
                    n_repeat_filtered += 1
                    continue
                if used_hint and any(
                    contains_hint_reference(str(t.get(k) or ""))
                    for t in rec_turns
                    for k in ("reasoning_content", "content")
                ):
                    n_hint_filtered += 1
                    continue
                msgs: list[dict[str, Any]] = [{"role": "user", "content": task.prompt}]
                for idx_t, t_rec in enumerate(rec_turns):
                    msgs.append(
                        _build_assistant_msg(
                            str(t_rec.get("reasoning_content") or ""),
                            str(t_rec.get("content") or ""),
                            include_reasoning=include_reasoning,
                        )
                    )
                    if idx_t < len(rec_turns) - 1:
                        msgs.append({"role": "user", "content": str(t_rec.get("observation") or "")})
                row = {"messages": msgs}
            else:
                t0_rc = str(rec.get("t0_reasoning_content") or "")
                t0_ans = str(rec.get("t0_content") or "")
                obs = str(rec.get("observation") or "")
                t1_rc = str(rec.get("t1_reasoning_content") or "")
                t1_ans = str(rec.get("t1_content") or "")
                if not (t0_ans.strip() and obs.strip() and t1_ans.strip()):
                    continue
                c0 = extract_python_code(t0_ans, fn_name=task.fn_name) or ""
                c1 = extract_python_code(t1_ans, fn_name=task.fn_name) or ""
                if c0 and c1 and _normalize_code(c0) == _normalize_code(c1):
                    n_repeat_filtered += 1
                    continue
                if used_hint and any(
                    contains_hint_reference(txt) for txt in (t0_rc, t0_ans, t1_rc, t1_ans)
                ):
                    n_hint_filtered += 1
                    continue
                row = build_repair_messages_row(
                    task.prompt,
                    t0_rc,
                    t0_ans,
                    obs,
                    t1_rc,
                    t1_ans,
                    include_reasoning=include_reasoning,
                )
            tlen = _validate_row(row)
            if tlen is None:
                continue
            per_task_2t[tid].append({
                "row": row,
                "task_id": tid,
                "family": task.family,
                "pillar": "vjp" if "vjp" in task.family else "perf",
                "type": "2turn",
                "used_hint": used_hint,
                "tokens": tlen,
            })

    def _pick_representative(lst: list[dict[str, Any]]) -> dict[str, Any]:
        # Prefer un-hinted trajectories first, then pick median token length to avoid
        # systematically biasing RFT targets toward shortest or extreme-length completions.
        unhinted = [x for x in lst if not x["used_hint"]]
        pool = sorted(unhinted if unhinted else lst, key=lambda x: x["tokens"])
        return pool[len(pool) // 2]

    solved_tids = sorted(set(per_task_1t) | set(per_task_2t))

    # Balance families: cap combined vjp_elem1/2/3 at max_elem_tasks spread across arities.
    elem_by_fam: dict[str, list[str]] = collections.defaultdict(list)
    selected_tids: list[str] = []
    for tid in solved_tids:
        fam = sft_by_id[tid].family
        if fam.startswith("vjp_elem"):
            elem_by_fam[fam].append(tid)
        else:
            selected_tids.append(tid)
    elem_selected: list[str] = []
    for fam in ("vjp_elem1", "vjp_elem2", "vjp_elem3"):
        rng_s.shuffle(elem_by_fam[fam])
    # Round-robin pick across vjp_elem1/2/3 up to max_elem_tasks
    fams_cycle = ["vjp_elem1", "vjp_elem2", "vjp_elem3"]
    while len(elem_selected) < max_elem_tasks:
        picked_any = False
        for fam in fams_cycle:
            if elem_by_fam[fam] and len(elem_selected) < max_elem_tasks:
                elem_selected.append(elem_by_fam[fam].pop())
                picked_any = True
        if not picked_any:
            break
    selected_tids.extend(elem_selected)
    selected_tids.sort()

    # Choose 1-turn and 2-turn rows per task targeting ~target_repair_frac 2-turn overall
    # (never >2 rows per task, preferring un-hinted demos).
    selected_metal: list[dict[str, Any]] = []
    extra_2t_pool: list[dict[str, Any]] = []
    for tid in selected_tids:
        has_1 = bool(per_task_1t[tid])
        has_2 = bool(per_task_2t[tid])
        if has_1 and has_2:
            selected_metal.append(_pick_representative(per_task_1t[tid]))
            extra_2t_pool.append(_pick_representative(per_task_2t[tid]))
        elif has_1:
            selected_metal.append(_pick_representative(per_task_1t[tid]))
        elif has_2:
            selected_metal.append(_pick_representative(per_task_2t[tid]))

    # Add 2-turn repair rows from extra_2t_pool up to target_repair_frac across families.
    cur_2t = sum(1 for x in selected_metal if x["type"] == "2turn")
    rng_s.shuffle(extra_2t_pool)
    # Sort extra_2t_pool so rarer families get priority
    fam_2t_cnt: collections.Counter[str] = collections.Counter(
        _balance_bucket(x["family"]) for x in selected_metal if x["type"] == "2turn"
    )
    extra_2t_pool.sort(key=lambda x: (int(x["used_hint"]), fam_2t_cnt[_balance_bucket(x["family"])]))
    for cand in extra_2t_pool:
        total_if_added = len(selected_metal) + 1
        if (cur_2t + 1) / total_if_added <= target_repair_frac + 0.03:
            selected_metal.append(cand)
            cur_2t += 1
            fam_2t_cnt[_balance_bucket(cand["family"])] += 1

    # Stratified train/valid holdout by task_id (only hold out from a pillar with >= 2 tasks
    # so small smoke runs never move all solved Metal tasks out of train.jsonl).
    vjp_tids = [t for t in selected_tids if "vjp" in sft_by_id[t].family]
    perf_tids = [t for t in selected_tids if "vjp" not in sft_by_id[t].family]
    rng_s.shuffle(vjp_tids)
    rng_s.shuffle(perf_tids)
    n_val_vjp = min(5, max(1, len(vjp_tids) // 10)) if len(vjp_tids) >= 2 else 0
    n_val_perf = min(5, max(1, len(perf_tids) // 10)) if len(perf_tids) >= 2 else 0
    valid_tid_set = set(vjp_tids[:n_val_vjp]) | set(perf_tids[:n_val_perf])

    train_items: list[dict[str, Any]] = []
    valid_items: list[dict[str, Any]] = []
    for item in selected_metal:
        if item["task_id"] in valid_tid_set:
            valid_items.append(item)
        else:
            train_items.append(item)

    # Validate and add on-policy Python & Prose replay records.
    valid_py: list[dict[str, Any]] = []
    for rec in replay_python_records:
        row = build_messages_row(
            str(rec["prompt"]),
            str(rec.get("reasoning_content") or ""),
            str(rec["content"]),
            include_reasoning=include_reasoning,
        )
        tlen = _validate_row(row)
        if tlen is not None:
            valid_py.append({"row": row, "type": "replay_python", "id": rec["id"], "tokens": tlen})

    valid_prose: list[dict[str, Any]] = []
    for rec in replay_prose_records:
        row = build_messages_row(
            str(rec["prompt"]),
            str(rec.get("reasoning_content") or ""),
            str(rec["content"]),
            include_reasoning=include_reasoning,
        )
        tlen = _validate_row(row)
        if tlen is not None:
            valid_prose.append({"row": row, "type": "replay_prose", "id": rec["id"], "tokens": tlen})

    rng_s.shuffle(valid_py)
    rng_s.shuffle(valid_prose)
    n_val_py = min(2, max(1, len(valid_py) // 10)) if len(valid_py) >= 4 else 0
    n_val_pr = min(2, max(1, len(valid_prose) // 10)) if len(valid_prose) >= 4 else 0
    valid_items.extend(valid_py[:n_val_py])
    train_items.extend(valid_py[n_val_py:])
    valid_items.extend(valid_prose[:n_val_pr])
    train_items.extend(valid_prose[n_val_pr:])

    rng_s.shuffle(train_items)
    rng_s.shuffle(valid_items)

    train_rows = [x["row"] for x in train_items]
    valid_rows = [x["row"] for x in valid_items]
    all_items = [*train_items, *valid_items]
    tok_lens = sorted(int(x["tokens"]) for x in all_items)
    metal_all = [x for x in all_items if x["type"] in ("1turn", "2turn")]
    train_metal_rows = sum(1 for x in train_items if x["type"] in ("1turn", "2turn"))
    fam_counts = dict(collections.Counter(x["family"] for x in metal_all))
    stats = {
        "train_count": len(train_rows),
        "valid_count": len(valid_rows),
        "train_metal_rows": train_metal_rows,
        "unique_metal_tasks_solved": len(solved_tids),
        "unique_metal_tasks_selected": len(selected_tids),
        "metal_rows_total": len(metal_all),
        "metal_rows_1turn": sum(1 for x in metal_all if x["type"] == "1turn"),
        "metal_rows_2turn": sum(1 for x in metal_all if x["type"] == "2turn"),
        "metal_rows_hint_distilled": sum(1 for x in metal_all if x.get("used_hint")),
        "replay_python_rows": len(valid_py),
        "replay_prose_rows": len(valid_prose),
        "filtered_hint_refs": n_hint_filtered,
        "filtered_verbatim_repeats": n_repeat_filtered,
        "filtered_over_max_seq_len": n_too_long_filtered,
        "filtered_mask_prompt_err": n_mask_err_filtered,
        "filtered_invalid_split": n_invalid_split_filtered,
        "family_counts": fam_counts,
        "token_len_min": tok_lens[0] if tok_lens else 0,
        "token_len_median": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
        "token_len_p95": tok_lens[int(0.95 * (len(tok_lens) - 1))] if tok_lens else 0,
        "token_len_max": tok_lens[-1] if tok_lens else 0,
        "train_metal_task_ids": sorted(set(selected_tids) - valid_tid_set),
        "valid_metal_task_ids": sorted(valid_tid_set),
    }
    return train_rows, valid_rows, stats


def _collect_metal_pass(
    model: Any,
    tokenizer: Any,
    config: Any,
    tasks: list[TaskSpec],
    *,
    used_hint: bool,
    reasoning_effort: str | None,
    thinking: str | None,
    group_size: int,
    max_turns: int,
    max_tokens: int,
    batch_size: int,
    temperature: float,
    top_p: float,
    seed: int,
    tag: str,
    chunk_size: int = 20,
) -> list[dict[str, Any]]:
    if not tasks:
        return []
    fmt = build_multiturn_formatter(
        tokenizer,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        apply_chat_template=True,
        max_obs_tokens=512,
    )
    metal_timeout = float(os.environ.get("METAL_VERIFIER_TIMEOUT", "18.0"))
    collected: list[dict[str, Any]] = []
    n_chunks = (len(tasks) + chunk_size - 1) // chunk_size
    for c_idx in range(n_chunks):
        chunk = tasks[c_idx * chunk_size : (c_idx + 1) * chunk_size]
        prompts = []
        for t in chunk:
            prompt_text = t.prompt + (api_hint_for_task(t) if used_hint else "")
            prompts.append({
                "id": t.task_id,
                "prompt": prompt_text,
                "meta": {
                    "task_id": t.task_id,
                    "kind": t.kind,
                    "family": t.family,
                    "fn_name": t.fn_name,
                    "has_speed_bench": t.speed_bench is not None,
                },
            })
        ep_turns: dict[tuple[int, int], list[dict[str, Any]]] = collections.defaultdict(list)
        worker_timeout = max(300.0, len(prompts) * group_size * (metal_timeout + 4.0))
        worker_cmd = [sys.executable, ENV_WORKER, "--max-turns", str(max_turns), "--workers", "1"]
        prefix = f"rft_{tag}_c{c_idx}_"
        t_c0 = time.perf_counter()
        with EnvWorker(worker_cmd, timeout=worker_timeout) as worker:

            def _traced_step(st: int, tu: int, items: list[Any]) -> tuple[Any, Any, Any]:
                outs, val, errs = worker.step_batch(st, tu, items, on_env_error="abort")
                for it, o in zip(items, outs):
                    key = (int(it.prompt_idx), int(it.sample_idx))
                    ep_turns[key].append({
                        "turn": int(tu),
                        "thinking_text": it.thinking_text or "",
                        "answer_text": it.answer_text or "",
                        "finish_reason": it.finish_reason,
                        "done": bool(o.done),
                        "reward": float(o.reward),
                        "observation": o.observation or "",
                    })
                return outs, val, errs

            trajs, rewards, valid, _n_errs, _stats, _ver_s = rollout_multiturn_batch(
                model,
                tokenizer,
                config,
                prompts,
                _traced_step,
                fmt,
                group_size=group_size,
                max_turns=max_turns,
                max_completion_tokens=max_tokens,
                max_episode_tokens=None,
                rollout_batch_size=batch_size,
                seed=seed + c_idx * 97,
                greedy=False,
                temperature=temperature,
                top_p=top_p,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
                apply_chat_template=True,
                on_env_error="abort",
                episode_id_prefix=prefix,
            )
            all_eids = [
                f"{prefix}0:{pi}:{si}"
                for pi in range(len(prompts))
                for si in range(group_size)
            ]
            worker.close_episodes(all_eids)

        mx.synchronize()
        mx.clear_cache()

        chunk_new = 0
        for tr, rew, ok in zip(trajs, rewards, valid):
            if not (ok and rew >= 0.799999):
                continue
            meta = tr.meta or {}
            tid = str(meta["task_id"])
            turns = ep_turns.get((int(tr.prompt_idx), int(tr.sample_idx)), [])
            if not turns:
                continue
            if len(turns) == 1:
                t0 = turns[0]
                collected.append({
                    "task_id": tid,
                    "type": "1turn",
                    "used_hint": used_hint,
                    "reasoning_content": t0["thinking_text"],
                    "content": t0["answer_text"],
                    "reward": round(float(rew), 6),
                })
                chunk_new += 1
            elif len(turns) >= 2:
                # Preserve all prior turns in multi-turn repair trajectories so the final
                # assistant turn stays conditioned on the exact full conversation history.
                if all(t["observation"].strip() for t in turns[:-1]):
                    collected.append({
                        "task_id": tid,
                        "type": "2turn",
                        "used_hint": used_hint,
                        "turns": [
                            {
                                "reasoning_content": t["thinking_text"],
                                "content": t["answer_text"],
                                "observation": t["observation"],
                            }
                            for t in turns
                        ],
                        "reward": round(float(rew), 6),
                    })
                    chunk_new += 1
        solved_so_far = len({r["task_id"] for r in collected})
        print(
            f"[rft] {tag} chunk {c_idx + 1}/{n_chunks}: +{chunk_new} passing trajs "
            f"(unique solved so far: {solved_so_far}/{len(tasks)}, {time.perf_counter() - t_c0:.1f}s)",
            flush=True,
        )
    return collected


def _collect_onpolicy_replay(
    model: Any,
    tokenizer: Any,
    config: Any,
    *,
    reasoning_effort: str | None,
    thinking: str | None,
    batch_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    _verify_replay_examples()

    # 1. On-policy verified General Python replay (greedy first, sampled fallback for any misses).
    py_prompts = [
        {"id": item["id"], "prompt": item["prompt"], "meta": {"idx": i}}
        for i, item in enumerate(GENERAL_PYTHON_REPLAY)
    ]
    trajs_py, _ = rollout_batch(
        model,
        tokenizer,
        config,
        py_prompts,
        group_size=1,
        max_completion_tokens=2048,
        rollout_batch_size=batch_size,
        greedy=True,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        apply_chat_template=True,
    )
    mx.synchronize()
    mx.clear_cache()

    py_passed: dict[str, dict[str, Any]] = {}
    missed_indices: list[int] = []
    for idx_py, (item, tr) in enumerate(zip(GENERAL_PYTHON_REPLAY, trajs_py)):
        code = extract_python_code(tr.answer_text or "", fn_name=item["fn_name"])
        ok, _ = _run_python_replay_check(code, item["check"]) if code else (False, "no_code")
        if ok and tr.finish_reason == "stop":
            py_passed[item["id"]] = {
                "id": item["id"],
                "prompt": item["prompt"],
                "reasoning_content": tr.thinking_text or "",
                "content": tr.answer_text or "",
            }
        else:
            missed_indices.append(idx_py)

    if missed_indices:
        retry_prompts = [
            {"id": GENERAL_PYTHON_REPLAY[i]["id"], "prompt": GENERAL_PYTHON_REPLAY[i]["prompt"], "meta": {"idx": i}}
            for i in missed_indices
        ]
        trajs_r, _ = rollout_batch(
            model,
            tokenizer,
            config,
            retry_prompts,
            group_size=3,
            max_completion_tokens=2048,
            rollout_batch_size=batch_size,
            seed=seed + 777,
            greedy=False,
            temperature=0.7,
            top_p=1.0,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            apply_chat_template=True,
        )
        mx.synchronize()
        mx.clear_cache()
        for tr in trajs_r:
            idx = int((tr.meta or {})["idx"])
            item = GENERAL_PYTHON_REPLAY[idx]
            if item["id"] in py_passed:
                continue
            code = extract_python_code(tr.answer_text or "", fn_name=item["fn_name"])
            ok, _ = _run_python_replay_check(code, item["check"]) if code else (False, "no_code")
            if ok and tr.finish_reason == "stop":
                py_passed[item["id"]] = {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "reasoning_content": tr.thinking_text or "",
                    "content": tr.answer_text or "",
                }

    # 2. On-policy General Prose / Technical Reasoning replay.
    prose_prompts = [
        {"id": item["id"], "prompt": item["prompt"], "meta": {"id": item["id"]}}
        for item in GENERAL_PROSE_REPLAY
    ]
    trajs_pr, _ = rollout_batch(
        model,
        tokenizer,
        config,
        prose_prompts,
        group_size=1,
        max_completion_tokens=1024,
        rollout_batch_size=batch_size,
        greedy=True,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        apply_chat_template=True,
    )
    mx.synchronize()
    mx.clear_cache()
    prose_records: list[dict[str, Any]] = []
    for item, tr in zip(GENERAL_PROSE_REPLAY, trajs_pr):
        if tr.finish_reason == "stop" and (tr.answer_text or "").strip():
            prose_records.append({
                "id": item["id"],
                "prompt": item["prompt"],
                "reasoning_content": tr.thinking_text or "",
                "content": tr.answer_text or "",
            })

    return list(py_passed.values()), prose_records


def collect_rft_dataset(
    model_path: str,
    out_dir: str | Path,
    *,
    preferred_effort: str = "low",
    k_samples: int = 4,
    k_hint_samples: int = 4,
    max_turns: int = 2,
    max_tokens: int = 4096,
    max_seq_length: int = 6144,
    batch_size: int = 6,
    temperature: float = 0.7,
    top_p: float = 1.0,
    max_elem_tasks: int = 18,
    target_repair_frac: float = 0.33,
    limit_tasks: int | None = None,
    include_replay: bool = True,
    rebuild_from_cache: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Collect on-policy context-distilled RFT data from `model_path` and write train/valid JSONLs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_path = out_path / "rft_raw_cache.json"

    tok, arch = load_gguf_tokenizer(model_path)
    ctrl = detect_reasoning_controls(model_path, preferred_effort=preferred_effort)
    extra = validate_sft_template_controls(
        getattr(tok, "chat_template", None),
        thinking=ctrl.get("thinking"),
        reasoning_effort=ctrl.get("reasoning_effort"),
        mask_prompt=True,
        bos_token=getattr(tok, "bos_token", None) or "",
        eos_token=getattr(tok, "eos_token", None) or "",
    )
    include_reasoning = ctrl.get("thinking") != "off"

    t0 = time.perf_counter()
    if rebuild_from_cache and cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        metal_records = cache.get("metal_records") or []
        py_records = cache.get("replay_python") or []
        prose_records = cache.get("replay_prose") or []
    else:
        sft_tasks = get_sft_train_tasks()
        if limit_tasks is not None and limit_tasks > 0:
            sft_tasks = sft_tasks[:limit_tasks]

        mx.set_cache_limit(4 * 1024 * 1024 * 1024)
        model, config, live_tok = load_model(model_path)
        model.eval()
        mx.synchronize()
        try:
            # Pass 1: un-hinted 2-turn rollouts on sft_train.
            p1_records = _collect_metal_pass(
                model,
                live_tok,
                config,
                sft_tasks,
                used_hint=False,
                reasoning_effort=ctrl.get("reasoning_effort"),
                thinking=ctrl.get("thinking"),
                group_size=k_samples,
                max_turns=max_turns,
                max_tokens=max_tokens,
                batch_size=batch_size,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                tag="p1",
            )
            solved_p1 = {r["task_id"] for r in p1_records}
            unsolved_tasks = [t for t in sft_tasks if t.task_id not in solved_p1]
            print(
                f"[rft] Pass 1 (un-hinted): {len(solved_p1)}/{len(sft_tasks)} tasks solved, "
                f"{len(p1_records)} passing trajectories ({sum(r['type'] == '2turn' for r in p1_records)} 2-turn)",
                flush=True,
            )

            # Pass 2: temporary API-syntax hint fallback ONLY on cold-start unsolved sft_train tasks.
            p2_records: list[dict[str, Any]] = []
            if unsolved_tasks and k_hint_samples > 0:
                p2_records = _collect_metal_pass(
                    model,
                    live_tok,
                    config,
                    unsolved_tasks,
                    used_hint=True,
                    reasoning_effort=ctrl.get("reasoning_effort"),
                    thinking=ctrl.get("thinking"),
                    group_size=k_hint_samples,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    batch_size=batch_size,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + 1000,
                    tag="p2",
                )
                solved_p2 = {r["task_id"] for r in p2_records}
                print(
                    f"[rft] Pass 2 (context-distilled hint): {len(solved_p2)}/{len(unsolved_tasks)} "
                    f"additional tasks solved, {len(p2_records)} trajectories "
                    f"({sum(r['type'] == '2turn' for r in p2_records)} 2-turn)",
                    flush=True,
                )

            metal_records = [*p1_records, *p2_records]

            # Pass 3: on-policy verified Python + general Prose replay.
            if include_replay:
                py_records, prose_records = _collect_onpolicy_replay(
                    model,
                    live_tok,
                    config,
                    reasoning_effort=ctrl.get("reasoning_effort"),
                    thinking=ctrl.get("thinking"),
                    batch_size=batch_size,
                    seed=seed,
                )
                print(
                    f"[rft] Pass 3 (on-policy replay): {len(py_records)}/{len(GENERAL_PYTHON_REPLAY)} "
                    f"Python + {len(prose_records)}/{len(GENERAL_PROSE_REPLAY)} prose",
                    flush=True,
                )
            else:
                py_records, prose_records = [], []
        finally:
            del model, config, live_tok
            gc.collect()
            mx.clear_cache()

        cache_path.write_text(
            json.dumps(
                {
                    "model_path": str(model_path),
                    "arch": arch,
                    "controls": ctrl,
                    "metal_records": metal_records,
                    "replay_python": py_records,
                    "replay_prose": prose_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    train_rows, valid_rows, stats = build_balanced_rft_split(
        metal_records,
        py_records,
        prose_records,
        tokenizer=tok,
        template_kwargs=extra,
        include_reasoning=include_reasoning,
        max_seq_length=max_seq_length,
        max_elem_tasks=max_elem_tasks,
        target_repair_frac=target_repair_frac,
        seed=seed,
    )

    (out_path / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
    )
    valid_path = out_path / "valid.jsonl"
    if valid_rows:
        valid_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in valid_rows) + "\n",
            encoding="utf-8",
        )
    else:
        valid_path.unlink(missing_ok=True)

    manifest = {
        "format": "messages",
        "collection_mode": "on_policy_context_distilled_rft",
        "model_path": str(model_path),
        "arch": arch,
        "reasoning_effort": ctrl.get("reasoning_effort"),
        "thinking": ctrl.get("thinking"),
        "max_seq_length": max_seq_length,
        "wall_s": round(time.perf_counter() - t0, 2),
        **stats,
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _verbatim_repeat_rate(eval_res: dict[str, Any]) -> tuple[float, int, int]:
    """Return (rate, n_repeats, n_failed_multiturn) for t0 == t1 code submissions on failed episodes."""
    n_rep = 0
    n_tot = 0
    for it in eval_res.get("items") or []:
        if it.get("passed_t0"):
            continue
        turns = it.get("turns") or []
        if len(turns) < 2:
            continue
        c0 = _normalize_code(str(turns[0].get("code") or ""))
        c1 = _normalize_code(str(turns[1].get("code") or ""))
        if not c0:
            continue
        n_tot += 1
        if c0 == c1:
            n_rep += 1
    return (round(n_rep / n_tot, 4) if n_tot else 0.0), n_rep, n_tot


def check_stage1b_promotion_gate(
    base_dev: dict[str, Any],
    sft_dev: dict[str, Any],
    base_ret: dict[str, Any],
    sft_ret: dict[str, Any],
    *,
    kld_mean: float,
    same_top_p: float | None = None,
    max_kld: float = 0.08,
    min_same_top_p: float = 0.92,
    think_ratio_bounds: tuple[float, float] | None = None,
    dev_think_ratio_bounds: tuple[float, float] = (0.70, 1.75),
    ret_think_ratio_bounds: tuple[float, float] = (0.70, 1.30),
    max_repeat_rate: float = 0.05,
) -> dict[str, Any]:
    """Audit whether a Stage 1B RFT adapter is healthy enough to initialize Stage 2 RLVR."""
    failures: list[str] = []
    checks: dict[str, Any] = {}

    kld_ok = float(kld_mean) <= max_kld
    checks["kld"] = {"value": round(float(kld_mean), 4), "limit": max_kld, "ok": kld_ok}
    if not kld_ok:
        failures.append(f"prose kld {kld_mean:.4f} > {max_kld:.2f}")

    if same_top_p is not None:
        top_ok = float(same_top_p) >= min_same_top_p
        checks["same_top_p"] = {
            "value": round(float(same_top_p), 4),
            "limit": min_same_top_p,
            "ok": top_ok,
        }
        if not top_ok:
            failures.append(f"same_top_p {same_top_p:.4f} < {min_same_top_p:.2f}")

    dev_bounds = think_ratio_bounds if think_ratio_bounds is not None else dev_think_ratio_bounds
    ret_bounds = think_ratio_bounds if think_ratio_bounds is not None else ret_think_ratio_bounds
    for name, b_res, s_res, (lo_r, hi_r) in (
        ("dev", base_dev, sft_dev, dev_bounds),
        ("retention", base_ret, sft_ret, ret_bounds),
    ):
        b_th = float(b_res.get("mean_thinking_chars", 0.0))
        s_th = float(s_res.get("mean_thinking_chars", 0.0))
        if b_th >= 50.0:
            ratio = s_th / b_th
            ok_th = lo_r <= ratio <= hi_r
            checks[f"{name}_thinking_ratio"] = {
                "base": round(b_th, 1),
                "sft": round(s_th, 1),
                "ratio": round(ratio, 3),
                "bounds": [lo_r, hi_r],
                "ok": ok_th,
            }
            if not ok_th:
                failures.append(
                    f"{name} mean_thinking_chars ratio {ratio:.2f} outside [{lo_r:.2f}, {hi_r:.2f}]"
                )

    ret_ok = int(sft_ret.get("passed", 0)) >= int(base_ret.get("passed", 0)) - 1
    checks["retention_pass"] = {
        "base": int(base_ret.get("passed", 0)),
        "sft": int(sft_ret.get("passed", 0)),
        "n": int(sft_ret.get("n", 0)),
        "ok": ret_ok,
    }
    if not ret_ok:
        failures.append(
            f"retention regressed {base_ret.get('passed')}/{base_ret.get('n')} -> "
            f"{sft_ret.get('passed')}/{sft_ret.get('n')}"
        )

    rep_rate, rep_n, rep_tot = _verbatim_repeat_rate(sft_dev)
    rep_ok = rep_rate < max_repeat_rate
    checks["dev_repeat_rate"] = {
        "rate": rep_rate,
        "repeats": rep_n,
        "failed_multiturn": rep_tot,
        "limit": max_repeat_rate,
        "ok": rep_ok,
    }
    if not rep_ok:
        failures.append(
            f"dev t0==t1 repeat rate {rep_rate:.2%} ({rep_n}/{rep_tot}) >= {max_repeat_rate:.0%}"
        )

    # Check family non-regression on perf_quant + perf_scan and progress on cold-start families (vjp / perf_gemm).
    def _fam_pass(res: dict[str, Any], fams: tuple[str, ...]) -> int:
        return sum(
            1
            for it in (res.get("items") or [])
            if any(str(it.get("family", "")).startswith(f) for f in fams) and it.get("passed_any")
        )

    b_qs = _fam_pass(base_dev, ("perf_quant", "perf_scan"))
    s_qs = _fam_pass(sft_dev, ("perf_quant", "perf_scan"))
    qs_ok = s_qs >= b_qs
    checks["dev_perf_quant_scan"] = {"base": b_qs, "sft": s_qs, "ok": qs_ok}
    if not qs_ok:
        failures.append(f"dev perf_quant+perf_scan regressed {b_qs} -> {s_qs}")

    b_vg = _fam_pass(base_dev, ("vjp", "perf_gemm"))
    s_vg = _fam_pass(sft_dev, ("vjp", "perf_gemm"))
    vg_total = sum(
        1
        for it in (base_dev.get("items") or [])
        if any(str(it.get("family", "")).startswith(f) for f in ("vjp", "perf_gemm"))
    )
    b_p1 = int(base_dev.get("pass_t0", 0))
    s_p1 = int(sft_dev.get("pass_t0", 0))
    b_mt = int(base_dev.get("pass_any", 0))
    s_mt = int(sft_dev.get("pass_any", 0))
    # Require unlocking at least one cold-start vjp/perf_gemm task when Base has headroom there;
    # otherwise require improving pass@1 or pass@mt without regression.
    if b_vg < vg_total:
        prog_ok = (s_mt >= b_mt) and (s_vg > b_vg)
    else:
        prog_ok = (s_mt >= b_mt) and (s_p1 > b_p1 or s_mt > b_mt)
    checks["dev_progress"] = {
        "base_pass_t0": b_p1,
        "sft_pass_t0": s_p1,
        "base_pass_any": b_mt,
        "sft_pass_any": s_mt,
        "base_vjp_gemm": b_vg,
        "sft_vjp_gemm": s_vg,
        "vjp_gemm_total": vg_total,
        "ok": prog_ok,
    }
    if not prog_ok:
        failures.append(
            f"dev did not improve without regression (pass@1 {b_p1}->{s_p1}, "
            f"pass@mt {b_mt}->{s_mt}, vjp+gemm {b_vg}->{s_vg})"
        )

    return {"passed": not failures, "checks": checks, "failures": failures}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 1B on-policy context-distilled RFT collector.")
    p.add_argument("model", help="Path to target GGUF model.")
    p.add_argument("--out-dir", required=True, help="Output directory for train.jsonl / valid.jsonl.")
    p.add_argument("--reasoning-effort", default="low", help="Preferred reasoning effort (default: low).")
    p.add_argument("--k-samples", type=int, default=4, help="Pass-1 un-hinted samples per task (default: 4).")
    p.add_argument("--k-hint-samples", type=int, default=4, help="Pass-2 API-hint samples per unsolved task (default: 4).")
    p.add_argument("--max-turns", type=int, default=2, help="Max turns per collection episode (default: 2).")
    p.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens per turn (default: 4096).")
    p.add_argument("--max-seq-length", type=int, default=6144, help="Filter rows exceeding this token length (default: 6144).")
    p.add_argument("--batch-size", type=int, default=6, help="Rollout batch size (default: 6).")
    p.add_argument("--max-elem-tasks", type=int, default=18, help="Cap on vjp_elem* tasks for family balance (default: 18).")
    p.add_argument("--limit-tasks", type=int, default=None, help="Optional cap on sft_train tasks (for smoke runs).")
    p.add_argument("--rebuild-from-cache", action="store_true", help="Rebuild splits from existing rft_raw_cache.json.")
    p.add_argument("--no-replay", action="store_true", help="Omit on-policy Python and prose replay.")
    p.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42).")
    a = p.parse_args(argv)
    m = collect_rft_dataset(
        a.model,
        a.out_dir,
        preferred_effort=a.reasoning_effort,
        k_samples=a.k_samples,
        k_hint_samples=a.k_hint_samples,
        max_turns=a.max_turns,
        max_tokens=a.max_tokens,
        max_seq_length=a.max_seq_length,
        batch_size=a.batch_size,
        max_elem_tasks=a.max_elem_tasks,
        limit_tasks=a.limit_tasks,
        include_replay=not a.no_replay,
        rebuild_from_cache=a.rebuild_from_cache,
        seed=a.seed,
    )
    print(json.dumps({k: v for k, v in m.items() if not k.endswith("_ids")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
