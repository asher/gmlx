"""The owned cache classes and SDPA helpers behave as stock, except where
an owned fix changes a result.

cache_equivalence_ops.py runs one fixed operation sequence per cache class
(``update_and_fetch`` at widths 1 and N, ``make_mask``, ``trim``, the state
and meta_state round trip, ``from_state``, ``extract``, ``merge``,
``filter``, ``extend``, ``prepare``, ``finalize`` and ``to_quantized``),
over the module helpers and over the SDPA helpers, in a child on the CPU
device on gmlx.cache.kv_cache and gmlx.cache.attention. The same driver on
stock mlx-vlm and mlx-lm is recorded in golden/cache_equivalence.json
(stock_golden.py). The owned run must equal the mlx-vlm run in every
result, a raised exception included, except in the records OWNED_FIXES
names: there an owned fix changes the result, and the two runs must
differ. Against mlx-lm it must agree in every other method whose body the
two packages share. An SDPA value compares within two units in the last
place of the larger of the two values, in its dtype, since another machine
may round a matmul differently.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from cache_equivalence_ops import GROUPS, same
from stock_golden import load_golden

DRIVER = Path(__file__).with_name("cache_equivalence_ops.py")

# Methods whose mlx-lm 0.31.3 body is identical to the mlx-vlm 0.7.3 one.
# A class that does not define a method inherits the _BaseCache entry.
LM_SAME = {
    "_BaseCache": {"empty", "from_state", "is_trimmable", "meta_state",
                   "meta_state.setter", "nbytes", "size", "state",
                   "state.setter"},
    "ConcatenateKVCache": {"__init__", "empty", "is_trimmable", "make_mask",
                           "nbytes", "state", "update_and_fetch"},
    "QuantizedKVCache": {"__init__", "empty", "is_trimmable", "make_mask",
                         "meta_state", "meta_state.setter", "nbytes", "state",
                         "state.setter", "trim", "update_and_fetch"},
    "KVCache": {"__init__", "empty", "is_trimmable", "make_mask", "merge",
                "nbytes", "size", "to_quantized", "trim", "update_and_fetch"},
    "RotatingKVCache": {"__init__", "_temporal_order", "_trim",
                        "_update_concat", "_update_in_place", "empty",
                        "is_trimmable", "make_mask", "merge", "meta_state",
                        "meta_state.setter", "nbytes", "size", "state.setter",
                        "to_quantized", "trim", "update_and_fetch"},
    "ArraysCache": {"__getitem__", "__init__", "__setitem__", "extend",
                    "filter", "finalize", "make_mask", "prepare", "state",
                    "state.setter"},
    "ChunkedKVCache": {"__init__", "empty", "is_trimmable", "meta_state",
                       "meta_state.setter", "nbytes", "state", "state.setter",
                       "trim", "update_and_fetch"},
    "CacheList": {"__getitem__", "__init__", "empty", "extend", "extract",
                  "filter", "finalize", "from_state", "is_trimmable", "merge",
                  "meta_state", "meta_state.setter", "nbytes", "prepare",
                  "size", "state", "state.setter", "trim"},
    "BatchKVCache": {"empty", "extend", "extract", "is_trimmable", "nbytes",
                     "size", "trim", "update_and_fetch"},
    "BatchRotatingKVCache": {"_temporal_order", "_trim", "_update_in_place",
                             "empty", "extend", "extract", "finalize",
                             "is_trimmable", "meta_state",
                             "meta_state.setter", "nbytes", "size", "state",
                             "state.setter", "to_quantized", "trim"},
}
# Methods each class overrides with a body that differs from mlx-lm, or
# that mlx-lm lacks; the _BaseCache entry does not apply to them.
LM_OWN = {
    "ConcatenateKVCache": {"state.setter", "trim"},
    "KVCache": {"state", "state.setter", "extract"},
    "RotatingKVCache": {"state"},
    "ArraysCache": {"advance", "batch_size", "empty", "extract", "merge",
                    "nbytes", "left_padding", "lengths"},
    "ChunkedKVCache": {"maybe_trim_front"},
    "BatchKVCache": {"filter", "finalize", "merge", "state", "state.setter",
                     "batch_size", "is_single_row", "make_mask", "prepare"},
    "BatchRotatingKVCache": {"filter", "make_mask", "merge",
                             "update_and_fetch", "batch_size",
                             "is_single_row", "_update_concat", "prepare"},
}
# Record names that call more than one method.
LM_CALLS = {"from_state": {"from_state", "state.setter", "meta_state.setter"},
            "state.setter": {"state.setter", "meta_state.setter"}}
# The mlx-lm body of these calls leaves different state behind (valid
# tokens dropped from the front, left padding subtracted in place, stale
# keys kept past a trim), so each group is compared up to that call.
LM_DIVERGES = {"ChunkedKVCache": "maybe_trim_front", "ArraysCache": "advance",
               "ConcatenateKVCache": "trim"}
# Module helpers both packages define with one body. The two-row GQA
# quantized SDPA is left out: mlx-lm broadcasts its pad mask wrongly.
LM_FUNCTIONS = {"create_causal_mask", "create_attention_mask.cache",
                "dynamic_roll", "make_prompt_cache", "sdpa", "quantized_sdpa",
                "create_attention_mask.base", "create_ssm_mask"}
LM_GROUPS = ("KVCache", "RotatingKVCache", "RotatingKVCache keep",
             "ConcatenateKVCache", "QuantizedKVCache 4", "QuantizedKVCache 8",
             "ChunkedKVCache", "BatchKVCache", "BatchRotatingKVCache",
             "ArraysCache", "CacheList", "functions", "sdpa")
# Records whose owned result differs from stock on purpose, per group: the
# record an owned fix changes, and the later records that carry its state.
_TRIMMED = ("024 view", "025 after trim", "026 view", "027 state",
            "029 from_state", "030 state.setter", "037 merge", "038 deepcopy",
            "039 prefix_cache_snapshot", "040 prefix_cache_restore",
            "041 prefix_cache_reserve", "042 prefix_cache_merge")
OWNED_FIXES = {
    # A trim through a buffer in temporal order drops the trimmed columns.
    "RotatingKVCache": {f"RotatingKVCache/{k}" for k in _TRIMMED},
    "RotatingKVCache keep": {f"RotatingKVCache keep/{k}" for k in _TRIMMED},
    # from_state orders meta_state before state and preserves keep > 0 _idx,
    # prefix_cache_snapshot slices keep == 0 buffers to _idx, and
    # prefix_cache_restore un-rotates 4-tuple snapshots when keep == 0.
    "BufferedRotatingKVCache": {
        "BufferedRotatingKVCache/029 from_state",
        "BufferedRotatingKVCache/039 prefix_cache_snapshot",
        "BufferedRotatingKVCache/040 prefix_cache_restore",
    },
    "BatchRotatingKVCache": {
        f"BatchRotatingKVCache/{k}" for k in (
            "021 view", "022 after trim", "029 state", "032 extract 0",
            "033 extract 1", "034 filter", "035 extend", "039 deepcopy")}
    # from_state seeds _lengths, which the stock restore leaves unset.
    | {"BatchRotatingKVCache/031 from_state"}
    # state guards keys is None after an empty filter.
    | {"BatchRotatingKVCache/040 state of an empty cache"}
    # A decode step over unpadded rows takes no mask.
    | {"BatchRotatingKVCache/014 make_mask (1,) "
       "[('return_array', False), ('window_size', None)]"},
    # A decode mask reads the rows' host padding bound, which the cache
    # keeps as an attribute.
    "BatchKVCache": {f"BatchKVCache/{k}" for k in (
        "021 view", "034 filter", "035 extend", "039 deepcopy")},
    "CacheList": {"CacheList/009 nbytes", "CacheList/013 deepcopy"}
    | {"CacheList/024 batch from_state"},
    # The profile of a cache that grows on the capacity grid carries it.
    "KVCache": {"KVCache/034 memory_profile"},
    "QuantizedKVCache 4": {"QuantizedKVCache 4/034 memory_profile"},
    "QuantizedKVCache 8": {"QuantizedKVCache 8/034 memory_profile"},
    "functions": {"functions/018 CacheMemory.footprint"},
    # prepare(lengths=...) drops the left padding, so the mask reads lengths.
    "ArraysCache": {"ArraysCache/019 make_mask after prepare",
                    "ArraysCache/022 prefix_cache_snapshot",
                    "ArraysCache/023 deepcopy",
                    "ArraysCache/025 left_padding after advance",
                    "ArraysCache/027 make_mask after advance",
                    "ArraysCache/028 view"},
}


def _child_env() -> dict:
    """The environment of the driver's child: the parent's, with the tree
    of the gmlx under test first on its path. The child's path starts at
    the driver's folder, so without it an installed gmlx from another
    tree would answer for the owned run."""
    import gmlx

    root = str(Path(gmlx.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    return env


def _child(mode: str) -> dict:
    r = subprocess.run([sys.executable, str(DRIVER), mode], capture_output=True,
                       text=True, env=_child_env(), timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout)


def _stock(golden: dict, field: str) -> dict:
    rows = [{"key": key, "group": key.split("/", 1)[0],
             field: json.dumps(value, sort_keys=True)}
            for key, value in golden["rows"].items()]
    return {**golden, "rows": rows}


@pytest.fixture(scope="module")
def runs():
    golden = load_golden("cache_equivalence", DRIVER.read_text())
    return {"owned": _child("owned"), "vlm": _stock(golden["vlm"], "full"),
            "lm": _stock(golden["lm"], "reduced")}


def _rows(run: dict, group: str) -> dict:
    return {row["key"]: row for row in run["rows"] if row["group"] == group}


def _lm_same(cls: str, method: str) -> bool:
    if not cls:
        return method in LM_FUNCTIONS
    if cls not in LM_SAME:
        return False
    same, own = LM_SAME[cls], LM_OWN.get(cls, set())
    return all(m in same or (m in LM_SAME["_BaseCache"] and m not in own)
               for m in LM_CALLS.get(method, {method}))


def test_the_child_imports_the_gmlx_under_test(tmp_path, monkeypatch):
    # Another gmlx first on PYTHONPATH, as an editable install of another
    # checkout is: the driver's child still imports this tree's.
    import gmlx

    other = tmp_path / "other" / "gmlx"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(other.parent))
    r = subprocess.run(
        [sys.executable, "-c", "import gmlx; print(gmlx.__file__)"],
        capture_output=True, text=True, env=_child_env(), cwd=DRIVER.parent,
        timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert Path(r.stdout.strip()).resolve() == Path(gmlx.__file__).resolve()


def test_children_load_one_package_each(runs):
    # The owned modules import nothing from the copies, and each stock run
    # loaded only its own package.
    assert runs["owned"]["loaded"] == ["gmlx"]
    assert runs["owned"]["cache_module"] == "gmlx.cache.kv_cache"
    for mode in ("vlm", "lm"):
        run = runs[mode]
        assert run["loaded"] == [run["cache_module"].split(".")[0]], run["loaded"]


@pytest.mark.parametrize("group", GROUPS)
def test_owned_matches_mlx_vlm(runs, group):
    own, vlm = _rows(runs["owned"], group), _rows(runs["vlm"], group)
    assert list(own) == list(vlm)
    assert len(own) >= 9
    diff = {key for key in own if not same(own[key]["full"], vlm[key]["full"])}
    assert diff == OWNED_FIXES.get(group, set()), sorted(diff)[:10]


@pytest.mark.parametrize("group", LM_GROUPS)
def test_owned_matches_mlx_lm_where_bodies_agree(runs, group):
    own, lm = _rows(runs["owned"], group), _rows(runs["lm"], group)
    assert list(own) == list(lm)
    compared, diff = 0, []
    for key, row in own.items():
        if LM_DIVERGES.get(row["cls"]) == row["method"]:
            break
        if (row["method"] == "__dict__" or key in OWNED_FIXES.get(group, ())
                or not _lm_same(row["cls"], row["method"])):
            continue
        compared += 1
        if not same(row["reduced"], lm[key]["reduced"]):
            diff.append(key)
    assert compared >= 9
    assert not diff, diff[:10]


def test_sdpa_cases_cover_dtypes_masks_sinks_and_bits(runs):
    keys = [row["key"].split(" ", 1)[1] for row in runs["owned"]["rows"]
            if row["group"] == "sdpa"]
    for dtype in ("float16", "bfloat16"):
        for mask in ("none", "causal", "bool", "additive"):
            assert f"{dtype} L4 {mask}" in keys
            assert f"{dtype} L4 {mask} sinks" in keys
            for bits in (4, 8):
                assert f"{dtype} L1 bits{bits} {mask}" in keys


def test_sdpa_values_compare_within_two_ulps():
    """Two units in the last place of the larger magnitude agree and three
    do not, at every scale from the subnormals up: no absolute term hides a
    difference in a small value. A NaN matches only a NaN, and an infinity
    only itself."""
    import mlx.core as mx
    from cache_equivalence_ops import ULPS, flat

    assert ULPS == 2
    enc = lambda x: json.dumps(flat(x, values=True), sort_keys=True)  # noqa: E731
    for dtype, bits in ((mx.float16, mx.uint16), (mx.bfloat16, mx.uint16),
                        (mx.float32, mx.uint32)):
        # Zero, then values inside a binade, so each bit step is one unit.
        a = mx.array([0.0, 1.3e-3, -0.3, 1.5, 300.0]).astype(dtype)
        for i in range(a.size):
            for k, agree in ((1, True), (2, True), (3, False)):
                b = mx.array(a)
                b[i] = (a[i].view(bits) + k).view(dtype)
                assert same(enc(a), enc(b)) is agree, (dtype, i, k)
        # Across a power of two the unit is that of the larger value: the
        # step below 2 is half a unit of 2, so the two differ by 1.5 units.
        two = mx.array([2.0]).astype(dtype).view(bits)
        assert same(enc((two - 1).view(dtype)), enc((two + 1).view(dtype)))
        inf, nan = mx.array([float("inf")]), mx.array([float("nan")])
        top = mx.array([mx.finfo(dtype).max]).astype(dtype)
        for x, y, agree in ((nan, nan, True), (inf, inf, True),
                            (inf, top, False), (nan, top, False),
                            (inf, -inf, False)):
            assert same(enc(x.astype(dtype)), enc(y.astype(dtype))) is agree, (
                dtype, x, y)
