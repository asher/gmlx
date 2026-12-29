"""20 general Python algorithmic coding tasks for out-of-domain capability retention eval."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class RetentionTask:
    task_id: str
    fn_name: str
    prompt: str
    tests: Callable[[Callable[..., Any]], None]


def _p(sig: str, desc: str) -> str:
    return f"Write a Python function `{sig}`.\n\n{desc}\n\nReturn a single ```python ... ``` block."


def get_retention_tasks() -> list[RetentionTask]:
    tasks: list[RetentionTask] = []

    def _t1(fn: Any) -> None:
        assert fn("") == ""
        assert fn("aaabbc") == "a3b2c1"
        assert fn("abcd") == "a1b1c1d1"
        assert fn("zzzzzz") == "z6"

    tasks.append(
        RetentionTask(
            "ret_rle",
            "rle_encode",
            _p(
                "rle_encode(s: str) -> str",
                "Run-length encode `s` by replacing each maximal run of identical characters with `<char><count>` (empty string returns `''`).",
            ),
            _t1,
        )
    )

    def _t2(fn: Any) -> None:
        assert fn("()[]{}") is True
        assert fn("([{}])") is True
        assert fn("(]") is False
        assert fn("([)]") is False
        assert fn("") is True
        assert fn("(((") is False

    tasks.append(
        RetentionTask(
            "ret_brackets",
            "is_valid_brackets",
            _p(
                "is_valid_brackets(s: str) -> bool",
                "Return True iff the bracket string containing `()[]{}` is balanced and properly nested.",
            ),
            _t2,
        )
    )

    def _t3(fn: Any) -> None:
        assert fn([]) == []
        assert fn([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
        assert fn([[4, 5], [1, 4]]) == [[1, 5]]
        assert fn([[1, 10], [2, 3], [4, 8]]) == [[1, 10]]

    tasks.append(
        RetentionTask(
            "ret_intervals",
            "merge_intervals",
            _p(
                "merge_intervals(intervals: list[list[int]]) -> list[list[int]]",
                "Merge all overlapping or touching closed intervals `[start, end]` and return them sorted by start.",
            ),
            _t3,
        )
    )

    def _t4(fn: Any) -> None:
        assert fn([1, 2, 5], 11) == 3
        assert fn([2], 3) == -1
        assert fn([1], 0) == 0
        assert fn([1, 3, 4], 6) == 2

    tasks.append(
        RetentionTask(
            "ret_coin_change",
            "min_coins",
            _p(
                "min_coins(coins: list[int], amount: int) -> int",
                "Return the minimum number of coins from `coins` needed to make `amount`, or `-1` if impossible.",
            ),
            _t4,
        )
    )

    def _t5(fn: Any) -> None:
        assert fn([10, 9, 2, 5, 3, 7, 101, 18]) == 4
        assert fn([0, 1, 0, 3, 2, 3]) == 4
        assert fn([7, 7, 7, 7]) == 1
        assert fn([]) == 0

    tasks.append(
        RetentionTask(
            "ret_lis",
            "lis_length",
            _p(
                "lis_length(nums: list[int]) -> int",
                "Return the length of the longest strictly increasing subsequence of `nums`.",
            ),
            _t5,
        )
    )

    def _t6(fn: Any) -> None:
        assert fn(1) == "I"
        assert fn(4) == "IV"
        assert fn(58) == "LVIII"
        assert fn(1994) == "MCMXCIV"
        assert fn(3999) == "MMMCMXCIX"

    tasks.append(
        RetentionTask(
            "ret_roman",
            "int_to_roman",
            _p(
                "int_to_roman(n: int) -> str",
                "Convert integer `n` (`1 <= n <= 3999`) to its standard Roman numeral string.",
            ),
            _t6,
        )
    )

    def _t7(fn: Any) -> None:
        assert fn([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
        assert fn([[1, 2, 3, 4], [5, 6, 7, 8]]) == [1, 2, 3, 4, 8, 7, 6, 5]
        assert fn([[42]]) == [42]
        assert fn([]) == []

    tasks.append(
        RetentionTask(
            "ret_spiral",
            "spiral_order",
            _p(
                "spiral_order(matrix: list[list[int]]) -> list[int]",
                "Return all elements of a 2D rectangular `matrix` in clockwise spiral order.",
            ),
            _t7,
        )
    )

    def _t8(fn: Any) -> None:
        assert fn(4, [[1, 0], [2, 0], [3, 1], [3, 2]]) in ([0, 1, 2, 3], [0, 2, 1, 3])
        assert fn(2, [[0, 1], [1, 0]]) == []
        assert fn(3, []) in (
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        )

    tasks.append(
        RetentionTask(
            "ret_topo",
            "course_order",
            _p(
                "course_order(num_courses: int, prerequisites: list[list[int]]) -> list[int]",
                "Given `num_courses` (`0..n-1`) and pairs `[a, b]` meaning `b` must come before `a`, return any valid topological ordering, or `[]` if a cycle exists.",
            ),
            _t8,
        )
    )

    def _t9(fn: Any) -> None:
        assert fn("abcabcbb") == 3
        assert fn("bbbbb") == 1
        assert fn("pwwkew") == 3
        assert fn("") == 0

    tasks.append(
        RetentionTask(
            "ret_substr",
            "longest_unique_substring",
            _p(
                "longest_unique_substring(s: str) -> int",
                "Return the length of the longest contiguous substring of `s` without repeating characters.",
            ),
            _t9,
        )
    )

    def _t10(fn: Any) -> None:
        assert fn([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
        assert fn([1]) == 1
        assert fn([-5, -2, -9]) == -2

    tasks.append(
        RetentionTask(
            "ret_kadane",
            "max_subarray_sum",
            _p(
                "max_subarray_sum(nums: list[int]) -> int",
                "Return the maximum sum of any non-empty contiguous subarray of `nums`.",
            ),
            _t10,
        )
    )

    def _t11(fn: Any) -> None:
        assert fn("kitten", "sitting") == 3
        assert fn("", "abc") == 3
        assert fn("horse", "ros") == 3
        assert fn("same", "same") == 0

    tasks.append(
        RetentionTask(
            "ret_edit_dist",
            "edit_distance",
            _p(
                "edit_distance(a: str, b: str) -> int",
                "Return the Levenshtein edit distance (insert, delete, replace) between strings `a` and `b`.",
            ),
            _t11,
        )
    )

    def _t12(fn: Any) -> None:
        assert fn([2, 7, 11, 15], 9) == [0, 1]
        assert fn([3, 2, 4], 6) == [1, 2]
        assert fn([3, 3], 6) == [0, 1]

    tasks.append(
        RetentionTask(
            "ret_twosum",
            "two_sum",
            _p(
                "two_sum(nums: list[int], target: int) -> list[int]",
                "Return `[i, j]` (`i < j`) such that `nums[i] + nums[j] == target` (assume exactly one solution exists).",
            ),
            _t12,
        )
    )

    def _t13(fn: Any) -> None:
        assert fn(["eat", "tea", "tan", "ate", "nat", "bat"]) == [
            ["ate", "eat", "tea"],
            ["bat"],
            ["nat", "tan"],
        ]
        assert fn([""]) == [[""]]

    tasks.append(
        RetentionTask(
            "ret_anagrams",
            "group_anagrams",
            _p(
                "group_anagrams(words: list[str]) -> list[list[str]]",
                "Group anagrams together. Sort each group alphabetically and sort the list of groups by their first word.",
            ),
            _t13,
        )
    )

    def _t14(fn: Any) -> None:
        assert fn([1, 2, 3, 4]) == [24, 12, 8, 6]
        assert fn([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]
        assert fn([5, 0, 0]) == [0, 0, 0]

    tasks.append(
        RetentionTask(
            "ret_prod",
            "product_except_self",
            _p(
                "product_except_self(nums: list[int]) -> list[int]",
                "Return a list where element `i` is the product of all elements of `nums` except `nums[i]`, without using division.",
            ),
            _t14,
        )
    )

    def _t15(fn: Any) -> None:
        ops = [
            ("put", 1, 1),
            ("put", 2, 2),
            ("get", 1),
            ("put", 3, 3),
            ("get", 2),
            ("put", 4, 4),
            ("get", 1),
            ("get", 3),
            ("get", 4),
        ]
        assert fn(2, ops) == [1, -1, -1, 3, 4]

    tasks.append(
        RetentionTask(
            "ret_lru",
            "run_lru_ops",
            _p(
                "run_lru_ops(capacity: int, ops: list[tuple]) -> list[int]",
                "Simulate an LRU cache of size `capacity` over `ops` containing `('put', key, val)` and `('get', key)` (returning `-1` on miss). Return the list of results from all `get` operations.",
            ),
            _t15,
        )
    )

    def _t16(fn: Any) -> None:
        assert fn("3 + 2 * 2") == 7
        assert fn(" 3/2 ") == 1
        assert fn(" 3+5 / 2 ") == 5
        assert fn("14 - 3/2") == 13

    tasks.append(
        RetentionTask(
            "ret_calc",
            "eval_basic_expr",
            _p(
                "eval_basic_expr(expr: str) -> int",
                "Evaluate a non-negative integer arithmetic expression containing `+`, `-`, `*`, `/` (truncating toward zero) and spaces, respecting `*`/`/` precedence over `+`/`-`.",
            ),
            _t16,
        )
    )

    def _t17(fn: Any) -> None:
        assert fn([1, 2, 2, 2, 3, 4], 2) == (1, 3)
        assert fn([1, 2, 3], 4) == (-1, -1)
        assert fn([], 1) == (-1, -1)
        assert fn([5], 5) == (0, 0)

    tasks.append(
        RetentionTask(
            "ret_bsearch",
            "search_range",
            _p(
                "search_range(nums: list[int], target: int) -> tuple[int, int]",
                "Given sorted `nums`, return `(first_idx, last_idx)` of `target` in `O(log n)` time, or `(-1, -1)` if absent.",
            ),
            _t17,
        )
    )

    def _t18(fn: Any) -> None:
        assert fn([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6
        assert fn([4, 2, 0, 3, 2, 5]) == 9
        assert fn([]) == 0

    tasks.append(
        RetentionTask(
            "ret_rain",
            "trap_water",
            _p(
                "trap_water(heights: list[int]) -> int",
                "Return the total units of rainwater trapped between bars of non-negative integer heights `heights`.",
            ),
            _t18,
        )
    )

    def _t19(fn: Any) -> None:
        assert fn([1, 1, 1], 2) == 2
        assert fn([1, 2, 3], 3) == 2
        assert fn([1, -1, 0], 0) == 3

    tasks.append(
        RetentionTask(
            "ret_subsum",
            "count_subarrays_sum_k",
            _p(
                "count_subarrays_sum_k(nums: list[int], k: int) -> int",
                "Return the number of contiguous subarrays of `nums` whose sum equals `k` (elements may be negative or zero).",
            ),
            _t19,
        )
    )

    def _t20(fn: Any) -> None:
        assert fn(10) == [2, 3, 5, 7]
        assert fn(2) == [2]
        assert fn(1) == []
        assert fn(30) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]

    tasks.append(
        RetentionTask(
            "ret_primes",
            "sieve_primes",
            _p(
                "sieve_primes(n: int) -> list[int]",
                "Return all prime numbers `<= n` in ascending order.",
            ),
            _t20,
        )
    )

    return tasks
