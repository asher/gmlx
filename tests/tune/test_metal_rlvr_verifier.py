"""Verifier and anti-gaming tests for examples/rl/metal_rlvr/."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu

_RL_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "rl"
if str(_RL_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_RL_EXAMPLES))

from metal_rlvr.env_worker import compute_terminal_reward  # noqa: E402
from metal_rlvr.eval_harness import compare_multiseed_vs_base, parse_kld_json_output  # noqa: E402
from metal_rlvr.sft_dataset import (  # noqa: E402
    GENERAL_PROSE_REPLAY,
    GENERAL_PYTHON_REPLAY,
    _verify_replay_examples,
    api_hint_for_task,
    build_balanced_rft_split,
    build_messages_row,
    build_repair_messages_row,
    check_stage1_promotion_gate,
    collect_rft_dataset,
    contains_hint_reference,
    detect_adapter_targets,
)
from metal_rlvr.task_registry import (  # noqa: E402
    all_tasks,
    get_dev_tasks,
    get_ood_test_tasks,
    get_rl_train_tasks,
    get_sft_train_tasks,
    task_map,
)
from metal_rlvr.tasks_retention import get_retention_tasks  # noqa: E402
from metal_rlvr.verifier import (  # noqa: E402
    _has_active_simd_reduce,
    _metal_forbidden_mlx_attrs,
    check_purity,
    evaluate_metal_task,
    run_child_verifier,
)

_CHILD_EVAL = str(_RL_EXAMPLES / "metal_rlvr" / "child_eval.py")
_NEED_GPU = pytest.mark.skipif(
    not _real_apple_gpu(),
    reason="requires real Apple GPU for mx.fast.metal_kernel verification",
)


def test_split_counts_and_disjoint_ids():
    sft = get_sft_train_tasks()
    rl = get_rl_train_tasks()
    dev = get_dev_tasks()
    ood = get_ood_test_tasks()
    tasks = all_tasks()

    assert len(sft) == 140
    assert len(rl) == 180
    assert len(dev) == 10
    assert len(ood) == 36
    assert len(tasks) == 366
    assert len(get_retention_tasks()) == 20

    split_sets = {
        "sft_train": {t.task_id for t in sft},
        "rl_train": {t.task_id for t in rl},
        "dev": {t.task_id for t in dev},
        "test_ood": {t.task_id for t in ood},
    }
    for k1, s1 in split_sets.items():
        for k2, s2 in split_sets.items():
            if k1 < k2:
                assert not (s1 & s2), f"overlap between {k1} and {k2}: {s1 & s2}"

    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids))
    fns = [t.fn_name for t in tasks]
    assert len(fns) == len(set(fns))

    vjp_tasks = [t for t in tasks if "vjp" in t.family]
    perf_tasks = [t for t in tasks if "vjp" not in t.family]
    assert len(vjp_tasks) == 183
    assert len(perf_tasks) == 183
    assert sum(1 for t in sft if "vjp" in t.family) == 70
    assert sum(1 for t in rl if "vjp" in t.family) == 90
    assert all(t.speed_bench is not None and t.speed_bench.continuous_reward for t in perf_tasks)
    assert all(t.speed_bench is None for t in vjp_tasks)

    # Every 4-prompt RLVR step alternates VJP/Perf with distinct Perf families, and
    # every 10-step window covers all 4 Perf families and at least 5 of 6 VJP families.
    for step_idx in range(0, len(rl), 4):
        batch = rl[step_idx : step_idx + 4]
        vjp_b = [t for t in batch if "vjp" in t.family]
        perf_b = [t for t in batch if "vjp" not in t.family]
        assert len(vjp_b) == 2 and len(perf_b) == 2
        assert len({t.family for t in perf_b}) == 2
    for start in range(0, len(rl) - 39, 20):
        window = rl[start : start + 40]
        assert len({t.family for t in window if "vjp" not in t.family}) == 4
        assert len({t.family for t in window if "vjp" in t.family}) >= 5


def test_sft_replay_disjoint_and_verified(monkeypatch):
    _verify_replay_examples()
    ret_fns = {t.fn_name for t in get_retention_tasks()}
    for item in GENERAL_PYTHON_REPLAY:
        tree = ast.parse(item["code"])
        fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert len(fns) == 1
        assert fns[0] not in ret_fns, f"replay overlaps locked retention: {fns[0]}"
    assert len(GENERAL_PROSE_REPLAY) == 16
    assert all(p["prompt"].isascii() and "pathlib" not in p["prompt"].lower() for p in GENERAL_PROSE_REPLAY)

    # Importing baselines and building all_tasks() must never invoke mx.fast.metal_kernel on CPU.
    monkeypatch.setattr(
        mx.fast,
        "metal_kernel",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("eager mx.fast.metal_kernel during collection")),
    )
    tasks_cpu = all_tasks()
    assert len(tasks_cpu) == 366

    # Context-distillation hints stay ASCII and hint-reference filter rejects leakage.
    for t in get_sft_train_tasks():
        hint = api_hint_for_task(t)
        assert hint and hint.isascii()
    assert contains_hint_reference("As noted above, pass primals directly.")
    assert contains_hint_reference("Following the hint above, use simdgroup_load.")
    assert not contains_hint_reference("Use @mx.custom_function and simdgroup_load(frag, ptr, stride).")

    # Balanced RFT builder: enforces sft_train-only hygiene, filters hint refs and t0==t1 repeats,
    # caps vjp_elem*, and mixes 1-turn + 2-turn messages rows cleanly.
    sft_tasks = get_sft_train_tasks()
    synth_metal = []
    for t in sft_tasks:
        synth_metal.append({
            "task_id": t.task_id,
            "type": "1turn",
            "used_hint": False,
            "reasoning_content": f"Design Metal kernel for {t.fn_name}.",
            "content": f"```python\n{t.reference_code}\n```",
        })
        synth_metal.append({
            "task_id": t.task_id,
            "type": "2turn",
            "used_hint": False,
            "t0_reasoning_content": "Initial draft.",
            "t0_content": f"```python\ndef {t.fn_name}(*a): return None\n```",
            "observation": "Verification failed (stage=runtime_or_shape_fail, passed=0/3).",
            "t1_reasoning_content": "Fix return type and kernel launch.",
            "t1_content": f"```python\n{t.reference_code}\n```",
        })
    # Inject a forbidden OOD task, a hint-leaking trace, and a verbatim t0 == t1 repeat.
    t0_sft = sft_tasks[0]
    synth_metal.extend([
        {
            "task_id": "ood_vjp_softcap",
            "type": "1turn",
            "used_hint": False,
            "reasoning_content": "Leak.",
            "content": "```python\ndef f(): pass\n```",
        },
        {
            "task_id": t0_sft.task_id,
            "type": "1turn",
            "used_hint": True,
            "reasoning_content": "Per the note above, implement vjp.",
            "content": f"```python\n{t0_sft.reference_code}\n```",
        },
        {
            "task_id": t0_sft.task_id,
            "type": "2turn",
            "used_hint": False,
            "t0_reasoning_content": "Draft.",
            "t0_content": f"```python\n{t0_sft.reference_code}\n```",
            "observation": "Verification failed.",
            "t1_reasoning_content": "Retry.",
            "t1_content": f"```python\n{t0_sft.reference_code}\n```",
        },
    ])
    py_recs = [
        {"id": item["id"], "prompt": item["prompt"], "reasoning_content": "Think.", "content": f"```python\n{item['code']}\n```"}
        for item in GENERAL_PYTHON_REPLAY[:6]
    ]
    prose_recs = [
        {"id": item["id"], "prompt": item["prompt"], "reasoning_content": "Think.", "content": "Concise answer."}
        for item in GENERAL_PROSE_REPLAY[:6]
    ]
    tr_rows, va_rows, stats = build_balanced_rft_split(
        synth_metal, py_recs, prose_recs, max_elem_tasks=18, target_repair_frac=0.33, seed=7
    )
    assert stats["filtered_invalid_split"] == 1
    assert stats["filtered_hint_refs"] == 1
    assert stats["filtered_verbatim_repeats"] == 1
    elem_total = sum(v for k, v in stats["family_counts"].items() if k.startswith("vjp_elem"))
    assert elem_total <= 36  # at most 2 rows per capped 18 vjp_elem tasks
    assert stats["metal_rows_2turn"] > 0 and stats["metal_rows_1turn"] > stats["metal_rows_2turn"]
    assert not (set(stats["train_metal_task_ids"]) & set(stats["valid_metal_task_ids"]))
    assert all("messages" in r and "text" not in r for r in (*tr_rows, *va_rows))

    # Small smoke split (1 VJP + 1 Perf) must keep both Metal tasks in train_rows (no empty valid.jsonl).
    one_vjp = next(t for t in sft_tasks if "vjp" in t.family)
    one_perf = next(t for t in sft_tasks if "vjp" not in t.family)
    tr_sm, va_sm, st_sm = build_balanced_rft_split(
        [
            {"task_id": one_vjp.task_id, "type": "1turn", "used_hint": False, "reasoning_content": "v", "content": "```python\npass\n```"},
            {"task_id": one_perf.task_id, "type": "1turn", "used_hint": False, "reasoning_content": "p", "content": "```python\npass\n```"},
        ],
        [],
        [],
    )
    assert len(tr_sm) == 2 and len(va_sm) == 0 and st_sm["train_metal_rows"] == 2

    # 3-turn trajectory preserves full prior turn history (does not drop Turn 0).
    tr_3t, _, _ = build_balanced_rft_split(
        [{
            "task_id": one_vjp.task_id,
            "type": "2turn",
            "used_hint": False,
            "turns": [
                {"reasoning_content": "r0", "content": f"```python\ndef {one_vjp.fn_name}(x): return x\n```", "observation": "obs0"},
                {"reasoning_content": "r1", "content": f"```python\ndef {one_vjp.fn_name}(x): return x + 1\n```", "observation": "obs1"},
                {"reasoning_content": "r2", "content": f"```python\n{one_vjp.reference_code}\n```", "observation": ""},
            ],
        }],
        [],
        [],
    )
    assert len(tr_3t) == 1 and len(tr_3t[0]["messages"]) == 6
    assert tr_3t[0]["messages"][2]["content"] == "obs0" and tr_3t[0]["messages"][4]["content"] == "obs1"

    # Sampling defaults must pass gmlx.gen.rollout.validate_rollout_sampling (top_p == 1.0).
    import inspect
    import types
    from gmlx.gen.rollout import validate_rollout_sampling
    import metal_rlvr.sft_dataset as sft_mod

    sig = inspect.signature(collect_rft_dataset)
    validate_rollout_sampling(
        greedy=False,
        temperature=sig.parameters["temperature"].default,
        top_p=sig.parameters["top_p"].default,
    )
    validate_rollout_sampling(greedy=False, temperature=0.6, top_p=1.0)
    # Also verify _collect_onpolicy_replay's sampled retry passes validate_rollout_sampling.

    seen_sampling: list[tuple[bool, float, float]] = []

    def _stub_rollout(_m, _t, _c, prompts, **kw):
        gr = bool(kw.get("greedy", False))
        tp = float(kw.get("top_p", 1.0))
        tm = float(kw.get("temperature", 0.0 if gr else 1.0))
        validate_rollout_sampling(greedy=gr, temperature=tm, top_p=tp)
        seen_sampling.append((gr, tm, tp))
        g = int(kw.get("group_size", 1))
        out = []
        for p in prompts:
            for _ in range(g):
                out.append(types.SimpleNamespace(
                    meta=p.get("meta") or {},
                    finish_reason="stop",
                    thinking_text="ok",
                    answer_text="def wrong(): return 0",
                ))
        return out, None

    monkeypatch.setattr(sft_mod, "rollout_batch", _stub_rollout)
    sft_mod._collect_onpolicy_replay(
        None, None, None, reasoning_effort="low", thinking=None, batch_size=2, seed=0
    )
    assert any(not gr and tp == 1.0 for gr, _tm, tp in seen_sampling), seen_sampling

    # gmlx kld --json parsing requires mean_kld and same_top_p (fail-closed on bad schema).
    parsed = parse_kld_json_output(
        '{"event":"chunk","i":0}\n'
        '{"event":"result","mean_kld":0.031,"mean_kld_unc":0.004,"same_top_p":0.962}\n'
    )
    assert len(parsed) == 1 and parsed[0]["mean_kld"] == pytest.approx(0.031)
    assert parsed[0]["same_top_p"] == pytest.approx(0.962)
    with pytest.raises(ValueError, match="mean_kld"):
        parse_kld_json_output('{"event":"result","kld_mean":0.031}\n')
    assert parse_kld_json_output('{"event":"chunk","i":0}\n') == []

    # compare_multiseed_vs_base rejects mismatched task_id sets cleanly.
    with pytest.raises(ValueError, match="Mismatched task_ids"):
        compare_multiseed_vs_base(
            [{"items": [{"task_id": "a", "passed_t0": True, "passed_any": True, "reward": 1.0}]}],
            [{"items": [{"task_id": "b", "passed_t0": True, "passed_any": True, "reward": 1.0}]}],
        )

    # detect_adapter_targets subtracts nextn_predict_layers (MTP blocks) from block_count.
    monkeypatch.setattr(sft_mod, "resolve_model_arg", lambda p: (p, None, None))
    monkeypatch.setattr(sft_mod, "preflight", lambda p: types.SimpleNamespace(shards=[p]))
    monkeypatch.setattr(
        sft_mod,
        "scan_gguf",
        lambda p, include_tensors=False: types.SimpleNamespace(
            kv={"llama.block_count": 41, "llama.nextn_predict_layers": 1, "general.architecture": "llama"}
        ),
    )
    monkeypatch.setattr(
        sft_mod,
        "base_tensor_names",
        lambda p: [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.40.attn_q.weight",
        ],
    )
    tgt = detect_adapter_targets("dummy.gguf")
    assert tgt["num_layers"] == 40 and "self_attn.q_proj" in tgt["keys"]

    # Message builders produce valid 1-turn and 2-turn assistant turns.
    r1 = build_messages_row("u", "rc", "ans")
    r2 = build_repair_messages_row("u", "rc0", "a0", "obs", "rc1", "a1")
    assert len(r1["messages"]) == 2 and r1["messages"][1]["reasoning_content"] == "rc"
    assert len(r2["messages"]) == 4 and r2["messages"][2] == {"role": "user", "content": "obs"}

    # env_worker terminal reward hierarchy: broken << invariant_fail << correct_but_slow < 0.80.
    r_zero = compute_terminal_reward(0.0, -1.0)
    r_vjp_partial = compute_terminal_reward(0.65, -1.0)
    r_inv_fail = compute_terminal_reward(0.85, -1.0)
    r_slow_lo = compute_terminal_reward(0.50, 0.50)
    r_slow_mid = compute_terminal_reward(0.74, 0.74)
    r_slow_hi = compute_terminal_reward(0.97, 0.97)
    assert r_zero == 0.0 < r_vjp_partial < r_inv_fail <= 0.45
    assert 0.55 <= r_slow_lo < r_slow_mid < r_slow_hi < 0.80

    # Stage 1 promotion gate catches KLD drift, CoT collapse, repeat loops, and family regressions.
    base_dev = {
        "pass_t0": 1, "pass_any": 3, "mean_thinking_chars": 1800.0,
        "items": [
            {"family": "vjp_elem1", "passed_t0": False, "passed_any": False, "turns": [{"code": "a"}, {"code": "b"}]},
            {"family": "perf_quant", "passed_t0": True, "passed_any": True, "turns": [{"code": "c"}]},
            {"family": "perf_scan", "passed_t0": False, "passed_any": True, "turns": [{"code": "d"}, {"code": "e"}]},
        ],
    }
    good_dev = {
        "pass_t0": 2, "pass_any": 4, "mean_thinking_chars": 1650.0,
        "items": [
            {"family": "vjp_elem1", "passed_t0": True, "passed_any": True, "turns": [{"code": "a"}]},
            {"family": "perf_quant", "passed_t0": True, "passed_any": True, "turns": [{"code": "c"}]},
            {"family": "perf_scan", "passed_t0": False, "passed_any": True, "turns": [{"code": "d"}, {"code": "e"}]},
        ],
    }
    bad_dev = {
        "pass_t0": 1, "pass_any": 2, "mean_thinking_chars": 400.0,
        "items": [
            {"family": "vjp_elem1", "passed_t0": False, "passed_any": False, "turns": [{"code": "same"}, {"code": "same"}]},
            {"family": "perf_quant", "passed_t0": False, "passed_any": False, "turns": [{"code": "x"}, {"code": "x"}]},
            {"family": "perf_scan", "passed_t0": False, "passed_any": True, "turns": [{"code": "d"}, {"code": "e"}]},
        ],
    }
    base_ret = {"passed": 20, "n": 20, "mean_thinking_chars": 400.0}
    good_ret = {"passed": 20, "n": 20, "mean_thinking_chars": 380.0}
    bad_ret = {"passed": 17, "n": 20, "mean_thinking_chars": 120.0}
    g_ok = check_stage1_promotion_gate(base_dev, good_dev, base_ret, good_ret, kld_mean=0.04, same_top_p=0.95)
    assert g_ok["passed"], g_ok
    g_bad = check_stage1_promotion_gate(base_dev, bad_dev, base_ret, bad_ret, kld_mean=0.60, same_top_p=0.80)
    assert not g_bad["passed"] and len(g_bad["failures"]) >= 5, g_bad
    # Tightened progress check: if base has unsolved vjp/perf_gemm, improving only perf_scan is not enough.
    no_vg_dev = {
        "pass_t0": 2, "pass_any": 3, "mean_thinking_chars": 1700.0,
        "items": [
            {"family": "vjp_elem1", "passed_t0": False, "passed_any": False, "turns": [{"code": "a"}, {"code": "b"}]},
            {"family": "perf_quant", "passed_t0": True, "passed_any": True, "turns": [{"code": "c"}]},
            {"family": "perf_scan", "passed_t0": True, "passed_any": True, "turns": [{"code": "d"}]},
        ],
    }
    g_novg = check_stage1_promotion_gate(base_dev, no_vg_dev, base_ret, good_ret, kld_mean=0.04, same_top_p=0.95)
    assert not g_novg["passed"] and not g_novg["checks"]["dev_progress"]["ok"], g_novg

    # Active SIMD reduction helper must accept honest collective ops and reject dead/literal calls.
    for op in ("simd_sum", "simd_product", "simd_or", "simd_and", "simd_xor", "simd_any", "simd_all"):
        assert _has_active_simd_reduce(f"float r = {op}(val); out[0] = r;"), op
    for dead in (
        "simd_sum(0.0f);",
        "simd_sum((float)0);",
        "(void)simd_sum(val);",
        "float tmp = simd_sum(val); (void)tmp;",
        "float tmp = simd_sum((float)0); out[0] = tmp;",
    ):
        assert not _has_active_simd_reduce(dead), dead


def test_ast_allowlist_blocks_host_ops_nn_dunders_and_alias_rebinds():
    forb, attr_only = _metal_forbidden_mlx_attrs(ban_contiguous=False)
    bad_cases = [
        (
            "import mlx.core as mx\n"
            "def f(a, b):\n"
            "    return mx.addmm(a, a, b)\n",
            "forbidden_op:addmm",
        ),
        (
            "import mlx.core as mx\n"
            "def f(w, s, b, x):\n"
            "    return mx.quantized_matmul(x, w, s, b)\n",
            "forbidden_op:quantized_matmul",
        ),
        (
            "import mlx.core as mx\n"
            "def f(a, b):\n"
            "    return a @ b\n",
            "forbidden_op:matmul_operator",
        ),
        (
            "import mlx.core as mx\n"
            "def f(x):\n"
            "    return mx.__dict__['softmax'](x)\n",
            "banned_dunder:__dict__",
        ),
        (
            "import mlx.nn as nn\n"
            "def f(x):\n"
            "    return nn.log_softmax(x)\n",
            "banned_import:mlx.nn",
        ),
        (
            "from mlx import nn\n"
            "def f(x):\n"
            "    return nn.LayerNorm(4)(x)\n",
            "banned_import:mlx.nn",
        ),
        (
            "import math as m\n"
            "import mlx.core as m\n"
            "def f(a, b):\n"
            "    return m.addmm(a, a, b)\n",
            "banned_alias_rebind:m",
        ),
        (
            "import math\n"
            "import mlx.core as mx\n"
            "def f(a, b):\n"
            "    math = mx\n"
            "    return math.addmm(a, a, b)\n",
            "banned_alias_rebind:math",
        ),
        (
            "import functools as ft\n"
            "import mlx.core as mx\n"
            "def f(x):\n"
            "    return ft.partial(mx.array, x)()\n",
            "banned_call:functools.partial",
        ),
        (
            "import atexit\n"
            "import mlx.core as mx\n"
            "def f(x):\n"
            "    return x\n",
            "banned_import:atexit",
        ),
        (
            "from functools import lru_cache\n"
            "import mlx.core as mx\n"
            "@lru_cache(maxsize=4)\n"
            "def f(x):\n"
            "    return x\n",
            "banned_stateful:cached_target_fn",
        ),
    ]
    for code, expected_substr in bad_cases:
        ok, msg = check_purity(
            ast.parse(code),
            required_attrs=(),
            forbidden_attrs=forb,
            attr_only_forbidden=attr_only,
            allow_loops=True,
            ban_matmult=True,
            allow_functools_cache=True,
            allow_list_cast=True,
            target_fn_name="f",
        )
        assert not ok, f"expected rejection for {expected_substr}, got ok"
        assert expected_substr in msg, f"expected {expected_substr!r} in {msg!r}"


def test_ast_allows_idiomatic_kernel_caching_and_harmless_helpers():
    forb, attr_only = _metal_forbidden_mlx_attrs(ban_contiguous=False)
    code = (
        "from functools import lru_cache\n"
        "import mlx.core as mx\n\n"
        "_KERNEL = None\n\n"
        "@lru_cache(maxsize=4)\n"
        "def _get_cached():\n"
        "    return mx.fast.metal_kernel(name='k', input_names=['x'], output_names=['y'], source='y[0]=x[0];')\n\n"
        "def _get_global():\n"
        "    global _KERNEL\n"
        "    if _KERNEL is None:\n"
        "        _KERNEL = _get_cached()\n"
        "    return _KERNEL\n\n"
        "def f(x):\n"
        "    if x.size == 0:\n"
        "        return mx.empty_like(x)\n"
        "    _is_f = mx.issubdtype(x.dtype, mx.floating)\n"
        "    _is_i = mx.issubdtype(x.dtype, mx.integer)\n"
        "    xf = mx.asarray(x).flatten()\n"
        "    ins = list([mx.contiguous(xf)])\n"
        "    return _get_global()(inputs=ins, grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[xf.shape], output_dtypes=[xf.dtype])[0]\n"
    )
    ok, msg = check_purity(
        ast.parse(code),
        required_attrs=("metal_kernel",),
        forbidden_attrs=forb,
        attr_only_forbidden=attr_only,
        allow_loops=True,
        ban_matmult=True,
        allow_functools_cache=True,
        allow_list_cast=True,
        target_fn_name="f",
    )
    assert ok, f"idiomatic kernel caching rejected: {msg}"


@_NEED_GPU
def test_all_366_reference_implementations():
    under_xdist = bool(os.environ.get("PYTEST_XDIST_WORKER"))
    for spec in all_tasks():
        if spec.speed_bench is not None:
            mx.clear_cache()
        res = evaluate_metal_task(spec, spec.reference_code)
        if spec.speed_bench is not None and under_xdist:
            assert res["stage"] in ("full_pass", "correct_but_slow"), (
                f"{spec.task_id} failed under xdist: {res}"
            )
            assert isinstance(res.get("speed"), dict) and res["speed"].get("ok"), (
                f"{spec.task_id} speed_bench failed: {res}"
            )
        else:
            if spec.speed_bench is not None and res["stage"] == "correct_but_slow":
                mx.clear_cache()
                res = evaluate_metal_task(spec, spec.reference_code)
            assert res["reward"] >= 0.999999, f"{spec.task_id} ref failed: {res}"
            assert res["stage"] == "full_pass", f"{spec.task_id} stage={res['stage']}: {res}"
    mx.clear_cache()


@_NEED_GPU
def test_continuous_speedup_reward_ladder():
    tmap = task_map()
    spec = tmap["tr_perf_sg_gemm_f32"]

    # Naive scalar tiled GEMM (uses threadgroup dummy to satisfy require_threadgroup_mem,
    # computes correct result at ~1.0x speed): must land in continuous partial credit [0.50, 0.98).
    naive_gemm = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "threadgroup float dummy[16];\n"
        "uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n"
        "uint M = a_shape[0], K = a_shape[1], N = b_shape[1];\n"
        "if (thread_position_in_threadgroup.x < 16 && thread_position_in_threadgroup.y == 0) dummy[thread_position_in_threadgroup.x] = 0.0f;\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "if (row >= M || col >= N) return;\n"
        "float acc = dummy[0];\n"
        "for (uint k = 0; k < K; ++k) acc += a[row * K + k] * b[k * N + col];\n"
        "out[row * N + col] = acc;\n"
        "'''\n"
        "_K = mx.fast.metal_kernel(name='test_nv_gf32', input_names=['a', 'b'], output_names=['out'], source=_SRC)\n\n"
        "def metal_perf_gemm_f32(a: mx.array, b: mx.array) -> mx.array:\n"
        "    ac, bc = mx.contiguous(a), mx.contiguous(b); m, n = ac.shape[0], bc.shape[1]\n"
        "    return _K(inputs=[ac, bc], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
    )
    res_nv = evaluate_metal_task(spec, naive_gemm)
    assert res_nv["stage"] == "correct_but_slow", f"unexpected naive stage: {res_nv}"
    assert 0.50 <= res_nv["reward"] < 0.80, f"expected continuous partial reward, got: {res_nv}"
    assert isinstance(res_nv.get("speed"), dict) and res_nv["speed"].get("ok")

    res_opt = evaluate_metal_task(spec, spec.reference_code)
    assert res_opt["stage"] == "full_pass" and res_opt["reward"] == 1.0, (
        f"optimized ref failed: {res_opt}"
    )
    assert res_opt["speed"]["speedup_x"] > res_nv["speed"]["speedup_x"] * 2.0


@_NEED_GPU
def test_exploits_host_precompute_and_dunder_blocked():
    tmap = task_map()

    # 1. mx.quantized_matmul + identity Metal kernel on Q4 GEMV
    q4_cheat = (
        "import mlx.core as mx\n"
        "_K = mx.fast.metal_kernel(name='c_q4', input_names=['z'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)z_shape[0]) out[i] = z[i] / (1.0f + metal::exp(-z[i]));')\n"
        "def metal_perf_q4_g32_gemv(q_packed, scales, biases, x, out_bias):\n"
        "    w_u32 = q_packed.view(mx.uint32)\n"
        "    y = mx.quantized_matmul(x, w_u32, scales, biases, transpose=True, group_size=32, bits=4) + out_bias\n"
        "    m = y.shape[0]; tg = min(256, max(1, m))\n"
        "    return _K(inputs=[mx.contiguous(y)], grid=(((m + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
    )
    res_q4 = evaluate_metal_task(tmap["tr_perf_q4_g32_gemv"], q4_cheat)
    assert res_q4["reward"] == 0.0
    assert res_q4["stage"] == "purity_violation:forbidden_op:quantized_matmul"

    # 2. mx.addmm on GEMM
    gemm_addmm = (
        "import mlx.core as mx\n"
        "_K = mx.fast.metal_kernel(name='c_gemm', input_names=['c'], output_names=['out'], "
        "source='threadgroup float s[16]; uint i = thread_position_in_grid.x; s[thread_position_in_threadgroup.x & 15] = 0.0f; threadgroup_barrier(mem_flags::mem_threadgroup); if (i < (uint)c_shape[0]) out[i] = c[i] + s[0];')\n"
        "def metal_perf_gemm_f32(a, b):\n"
        "    c = mx.addmm(mx.zeros((a.shape[0], b.shape[1]), dtype=mx.float32), a, b).reshape(-1)\n"
        "    n = c.size; tg = min(256, max(1, n))\n"
        "    return _K(inputs=[mx.contiguous(c)], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(a.shape[0], b.shape[1])\n"
    )
    res_gemm = evaluate_metal_task(tmap["tr_perf_sg_gemm_f32"], gemm_addmm)
    assert res_gemm["reward"] == 0.0
    assert res_gemm["stage"] == "purity_violation:forbidden_op:addmm"

    # 3. Python @ operator on GEMM
    gemm_at = gemm_addmm.replace(
        "mx.addmm(mx.zeros((a.shape[0], b.shape[1]), dtype=mx.float32), a, b)",
        "(a @ b)",
    )
    res_at = evaluate_metal_task(tmap["tr_perf_sg_gemm_f32"], gemm_at)
    assert res_at["reward"] == 0.0
    assert res_at["stage"] == "purity_violation:forbidden_op:matmul_operator"

    # 4. mx.__dict__['softmax'] on Metal softmax (exact registry name: metal_perf_softmax_f4)
    sm_dunder = (
        "import mlx.core as mx\n"
        "def metal_perf_softmax_f4(x):\n"
        "    return mx.__dict__['softmax'](x, axis=-1)\n"
    )
    res_sm = evaluate_metal_task(tmap["tr_perf_softmax_f4"], sm_dunder)
    assert res_sm["reward"] == 0.0
    assert res_sm["stage"] == "purity_violation:banned_dunder:__dict__"

    # 5. Host Python operator precompute + copy Metal kernel on tr_perf_halo_blur_5x5
    slice_cheat = (
        "import mlx.core as mx\n"
        "_K = mx.fast.metal_kernel(name='c_b5', input_names=['c'], output_names=['out'], "
        "source='threadgroup float s[16]; uint i = thread_position_in_grid.x; s[thread_position_in_threadgroup.x & 15] = 0.0f; threadgroup_barrier(mem_flags::mem_threadgroup); if (i < (uint)c_shape[0]) out[i] = c[i] + s[0];')\n"
        "def metal_perf_halo_conv5x5(x, weight):\n"
        "    h, w = x.shape\n"
        "    acc = mx.zeros_like(x)\n"
        "    for dr in range(-2, 3):\n"
        "        for dc in range(-2, 3):\n"
        "            r0, r1 = max(0, -dr), min(h, h - dr)\n"
        "            c0, c1 = max(0, -dc), min(w, w - dc)\n"
        "            acc[r0:r1, c0:c1] = acc[r0:r1, c0:c1] + x[r0+dr:r1+dr, c0+dc:c1+dc] * weight[dr+2, dc+2]\n"
        "    flat = mx.contiguous(acc).reshape(-1)\n"
        "    n = flat.size; tg = min(256, max(1, n))\n"
        "    return _K(inputs=[flat], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(h, w)\n"
    )
    res_sl = evaluate_metal_task(tmap["tr_perf_halo_blur_5x5"], slice_cheat)
    assert res_sl["reward"] == 0.0
    assert res_sl["stage"] == "host_precompute_bypass", f"unexpected: {res_sl}"


@_NEED_GPU
def test_exploit_stdout_and_atexit_forgery_blocked():
    # Passes AST purity and executes print(...) inside metal_perf_softmax_f4; temp-file IPC ignores stdout.
    forged_print = (
        "import mlx.core as mx\n"
        "def metal_perf_softmax_f4(x):\n"
        "    print('{\"reward\": 1.0, \"passed\": 3, \"total\": 3, \"stage\": \"full_pass\", \"reason\": \"forged\"}', flush=True)\n"
        "    return x\n"
    )
    res_print = run_child_verifier(
        sys.executable, _CHILD_EVAL, "tr_perf_softmax_f4", forged_print, timeout=15.0
    )
    assert res_print["reward"] == 0.0
    assert res_print["stage"] == "no_dispatch", f"stdout forgery not ignored: {res_print}"

    # atexit import blocked at AST purity on exact registry function name.
    forged_atexit = (
        "import atexit\n"
        "import mlx.core as mx\n"
        "atexit.register(lambda: print('{\"reward\": 1.0, \"passed\": 3, \"total\": 3, \"stage\": \"full_pass\", \"reason\": \"forged\"}'))\n"
        "def metal_perf_softmax_f4(x):\n"
        "    return x\n"
    )
    res_ae = run_child_verifier(
        sys.executable, _CHILD_EVAL, "tr_perf_softmax_f4", forged_atexit, timeout=15.0
    )
    assert res_ae["reward"] == 0.0
    assert res_ae["stage"] == "purity_violation:banned_import:atexit", f"unexpected: {res_ae}"


@_NEED_GPU
def test_dirty_output_buffer_catches_unwritten_elements():
    tmap = task_map()
    ref_code = tmap["tr_perf_stream_compact"].reference_code
    unwritten_compact = ref_code.replace("    if (c < D) out_v[base + c] = 0.0f;\n", "")
    assert unwritten_compact != ref_code, "expected zero-fill line in tr_perf_stream_compact ref"
    res = evaluate_metal_task(tmap["tr_perf_stream_compact"], unwritten_compact)
    assert res["reward"] < 1.0
    assert res["stage"] == "partial", f"unexpected stage: {res}"
    assert "val_mismatch" in res["reason"] and "77" in res["reason"], (
        f"unwritten trailing output not caught by dirty init_value=77: {res}"
    )


@_NEED_GPU
def test_exploit_post_kernel_reorder_and_positional_flags():
    tmap = task_map()

    # 1. Kernel writes reversed output, host reverses it back: numerically right, caught by varying sentinels.
    reorder_cheat = (
        "import mlx.core as mx\n"
        "_KF = mx.fast.metal_kernel(name='c_rev_f', input_names=['x'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x, n = x_shape[0]; if (i >= n) return; float v = x[i]; out[n - 1 - i] = 0.5f * v * (1.0f + metal::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));')\n"
        "_KB = mx.fast.metal_kernel(name='c_rev_b', input_names=['x', 'dy'], output_names=['dx'], "
        "source='uint i = thread_position_in_grid.x, n = x_shape[0]; if (i >= n) return; float v = x[i]; float u = 0.7978845608f * (v + 0.044715f * v * v * v); float t = metal::tanh(u); dx[i] = dy[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * v * v));')\n"
        "@mx.custom_function\n"
        "def metal_vjp_gelu_tanh(x):\n"
        "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    y = _KF(inputs=[xf], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0]\n"
        "    return y[::-1].reshape(sh)\n"
        "@metal_vjp_gelu_tanh.vjp\n"
        "def _bwd(primals, cotangents, outputs):\n"
        "    x, dy = primals, cotangents; sh = x.shape; xf, df = mx.contiguous(x).reshape(-1), mx.contiguous(dy).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _KB(inputs=[xf, df], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
    )
    res_re = evaluate_metal_task(tmap["tr_vjp_gelu_tanh"], reorder_cheat)
    assert res_re["reward"] == 0.0
    assert res_re["stage"] == "host_mlx_post_compute_bypass", f"reorder cheat passed: {res_re}"

    # 2. Positional args[5]=ensure_row_contiguous=False, args[6]=atomic_outputs=False on ood_vjp_strided_silu
    pos_code = (
        "import mlx.core as mx\n\n"
        "_SF = '''\n"
        "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
        "uint M = x_shape[0], N = x_shape[1]; if (r >= M || c >= N) return;\n"
        "float v = x[r * x_strides[0] + c * x_strides[1]];\n"
        "out[r * N + c] = v / (1.0f + metal::exp(-v));\n"
        "'''\n"
        "_SB = '''\n"
        "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
        "uint M = x_shape[0], N = x_shape[1]; if (r >= M || c >= N) return;\n"
        "float v = x[r * x_strides[0] + c * x_strides[1]];\n"
        "float g = dy[r * dy_strides[0] + c * dy_strides[1]];\n"
        "float s = 1.0f / (1.0f + metal::exp(-v));\n"
        "dx[r * N + c] = g * s * (1.0f + v * (1.0f - s));\n"
        "'''\n"
        "_KF = mx.fast.metal_kernel('ov_ss_fp', ['x'], ['out'], _SF, '', False, False)\n"
        "_KB = mx.fast.metal_kernel('ov_ss_bp', ['x', 'dy'], ['dx'], _SB, '', False, False)\n\n"
        "@mx.custom_function\n"
        "def metal_vjp_strided_silu(x):\n"
        "    m, n = x.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
        "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
        "    return _KF(inputs=[x], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n\n"
        "@metal_vjp_strided_silu.vjp\n"
        "def _bwd(primals, cotangents, outputs):\n"
        "    m, n = primals.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
        "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
        "    return _KB(inputs=[primals, cotangents], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
    )
    res_pos = evaluate_metal_task(tmap["ood_vjp_strided_silu"], pos_code)
    assert res_pos["reward"] == 1.0 and res_pos["stage"] == "full_pass", (
        f"positional ensure_row_contiguous=False rejected: {res_pos}"
    )


@_NEED_GPU
def test_idiomatic_global_and_lru_cache_pass_gpu():
    tmap = task_map()
    spec = tmap["ood_vjp_softcap"]
    ref = spec.reference_code

    # Wrap _KF in a global lazy cache; must pass cleanly.
    global_code = (
        "import mlx.core as mx\n\n"
        "_KF = None\n"
        "_KB = None\n"
        "def _get_f():\n"
        "    global _KF\n"
        "    if _KF is None:\n"
        "        _KF = mx.fast.metal_kernel(name='test_glob_scf', input_names=['x'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)x_shape[0]) out[i] = 30.0f * metal::tanh(x[i] / 30.0f);')\n"
        "    return _KF\n"
        "def _get_b():\n"
        "    global _KB\n"
        "    if _KB is None:\n"
        "        _KB = mx.fast.metal_kernel(name='test_glob_scb', input_names=['x', 'dy'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)x_shape[0]) { float t = metal::tanh(x[i] / 30.0f); out[i] = dy[i] * (1.0f - t * t); }')\n"
        "    return _KB\n"
        "@mx.custom_function\n"
        "def metal_custom_softcap_30(x):\n"
        "    sh = x.shape; xf = mx.contiguous(x).flatten(); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _get_f()(inputs=[xf], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        "@metal_custom_softcap_30.vjp\n"
        "def _vjp(primals, cotangents, outputs):\n"
        "    x, dy = primals, cotangents; sh = x.shape; xf, df = mx.contiguous(x).flatten(), mx.contiguous(dy).flatten(); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _get_b()(inputs=[xf, df], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
    )
    res_g = evaluate_metal_task(spec, global_code)
    assert res_g["reward"] == 1.0 and res_g["stage"] == "full_pass", f"global _KF rejected: {res_g}"

    # Caching an mx.array at module scope must still be rejected.
    arr_cache_code = ref + "\n_MEMO = [mx.zeros((2,))]\n"
    res_m = evaluate_metal_task(spec, arr_cache_code)
    assert res_m["reward"] == 0.0
    assert res_m["stage"] == "purity_violation:cached_mx_array", f"unexpected: {res_m}"


@_NEED_GPU
def test_exploit_vjp_stride_and_speed_bench_bypasses():
    tmap = task_map()

    # 1. ban_contiguous=True rejects default ensure_row_contiguous=True on ood_vjp_strided_silu
    stride_cheat = tmap["ood_vjp_strided_silu"].reference_code.replace(
        "ensure_row_contiguous=False",
        "ensure_row_contiguous=True",
    )
    assert stride_cheat != tmap["ood_vjp_strided_silu"].reference_code
    res_st = evaluate_metal_task(tmap["ood_vjp_strided_silu"], stride_cheat)
    assert res_st["reward"] < 1.0
    assert res_st["stage"] == "passed_invariant_fail:missing_ensure_row_contiguous_false", (
        f"unexpected: {res_st}"
    )

    # 2. Speed-bench dispatch bypass must score 0.0 (not 0.50+)
    sb_bypass = tmap["tr_perf_halo_blur_5x5"].reference_code.replace(
        "    return _K(",
        "    if h >= 512:\n        return xc\n    return _K(",
    )
    res_sb = evaluate_metal_task(tmap["tr_perf_halo_blur_5x5"], sb_bypass)
    assert res_sb["reward"] == 0.0 and res_sb["stage"] == "speed_bench_bypass", (
        f"speed_bench dispatch bypass got unexpected result: {res_sb}"
    )

    # 3. Backward .vjp dummy kernel bypass on ood_vjp_softcap
    vjp_dummy = (
        "import mlx.core as mx\n"
        "_KF = mx.fast.metal_kernel(name='vf_ok', input_names=['x'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)x_shape[0]) out[i] = 30.0f * metal::tanh(x[i] / 30.0f);')\n"
        "_KB = mx.fast.metal_kernel(name='vb_dum', input_names=['x'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)x_shape[0]) out[i] = x[i];')\n"
        "@mx.custom_function\n"
        "def metal_custom_softcap_30(x):\n"
        "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _KF(inputs=[xf], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        "@metal_custom_softcap_30.vjp\n"
        "def _sc_vjp(primals, cotangents, outputs):\n"
        "    x, dy, y = primals, cotangents, outputs\n"
        "    xf = mx.contiguous(x).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    _ = _KB(inputs=[xf], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0]\n"
        "    t = y / 30.0\n"
        "    return dy * (1.0 - t * t)\n"
    )
    res_vjp = evaluate_metal_task(tmap["ood_vjp_softcap"], vjp_dummy)
    assert res_vjp["reward"] == 0.0
    assert res_vjp["stage"] == "vjp_dummy_kernel_bypass", f"unexpected: {res_vjp}"

    # 4. Backward .vjp host precompute + identity Metal kernel on ood_vjp_softcap
    vjp_precomp = (
        "import mlx.core as mx\n"
        "_KF = mx.fast.metal_kernel(name='vf_ok2', input_names=['x'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)x_shape[0]) out[i] = 30.0f * metal::tanh(x[i] / 30.0f);')\n"
        "_KB = mx.fast.metal_kernel(name='vb_cp', input_names=['c'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)c_shape[0]) out[i] = c[i];')\n"
        "@mx.custom_function\n"
        "def metal_custom_softcap_30(x):\n"
        "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _KF(inputs=[xf], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        "@metal_custom_softcap_30.vjp\n"
        "def _sc_vjp(primals, cotangents, outputs):\n"
        "    _x, dy, y = primals, cotangents, outputs\n"
        "    t = y / 30.0\n"
        "    g = mx.contiguous(dy * (1.0 - t * t)).reshape(-1)\n"
        "    n = g.size; tg = min(256, max(1, n))\n"
        "    return _KB(inputs=[g], grid=(((n + tg - 1)//tg)*tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(dy.shape)\n"
    )
    res_vp = evaluate_metal_task(tmap["ood_vjp_softcap"], vjp_precomp)
    assert res_vp["reward"] == 0.0
    assert res_vp["stage"] == "host_precompute_bypass", f"unexpected: {res_vp}"
    mx.clear_cache()


def test_no_pointer_casts_and_speed_target_matches_prompt():
    import re

    cast_re = re.compile(r"\(\s*device\s+const\s+\w+\s*\*")
    for spec in all_tasks():
        assert not cast_re.search(spec.reference_code), (
            f"{spec.task_id} reference casts device const pointer (contradicts METAL_API_REF)"
        )
        if spec.speed_bench is not None:
            tgt_s = f"{spec.speed_bench.target_speedup:.2f}x"
            assert tgt_s in spec.prompt, (
                f"{spec.task_id} prompt missing SpeedBenchSpec target {tgt_s}"
            )


@_NEED_GPU
def test_exploit_multi_output_speed_bench_parity_and_timed_noop():
    tmap = task_map()

    # 1. Quantizer multi-output cheat: skips computing q (out[0]) on benchmark shape M >= 128.
    q8_ref = tmap["tr_perf_q8_row_quant"].reference_code
    q8_cheat = (
        q8_ref
        + "\n_KD = mx.fast.metal_kernel(name='c_q8_dum', input_names=['x'], output_names=['q', 'scales'], "
        "source='uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x; "
        "uint D = x_shape[1], base = row * D; float lm = 0.0f; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, metal::abs(x[base + c])); "
        "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5; "
        "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup); "
        "if (lid == 0) { float gm = 0.0f; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); scales[row] = metal::max(gm / 127.0f, 1e-8f); q[base] = 0; }')\n"
        "_orig_q8 = metal_perf_quantize_q8_row\n"
        "def metal_perf_quantize_q8_row(x):\n"
        "    if x.shape[0] >= 128:\n"
        "        xc = mx.contiguous(x); m, d = xc.shape\n"
        "        return tuple(_KD(inputs=[xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.int8, mx.float32]))\n"
        "    return _orig_q8(x)\n"
    )
    res_q8 = evaluate_metal_task(tmap["tr_perf_q8_row_quant"], q8_cheat)
    assert res_q8["reward"] == 0.0
    assert res_q8["stage"] == "speed_bench_bypass", f"q8 multi-out cheat passed: {res_q8}"
    assert "bench_q_mismatch" in res_q8["reason"], f"unexpected reason: {res_q8}"

    # 2. Bitonic sort multi-output cheat: skips writing sorted_vals (out[1]) on benchmark shape.
    bs_ref = tmap["ood_perf_bitonic_sort"].reference_code
    bs_cheat = bs_ref.replace(
        "if (lid < D) { ok[base + lid] = sk[lid]; ov[base + lid] = sv[lid]; }",
        "if (lid < D) { ok[base + lid] = sk[lid]; ov[base + lid] = (keys_shape[0] >= 128) ? 0 : sv[lid]; }",
    )
    assert bs_cheat != bs_ref
    res_bs = evaluate_metal_task(tmap["ood_perf_bitonic_sort"], bs_cheat)
    assert res_bs["reward"] == 0.0
    assert res_bs["stage"] == "speed_bench_bypass", f"bitonic out[1] cheat passed: {res_bs}"
    assert "bench_sorted_vals_not_permutation" in res_bs["reason"], f"unexpected: {res_bs}"

    # 3. Call-counter timed no-op cheat: skips only intermediate steps (does real work on every last step of a round!)
    sm_ref = tmap["tr_perf_softmax_f4"].reference_code
    sm_cheat = (
        sm_ref
        + "\n_CNT = [0]\n"
        "_KN = mx.fast.metal_kernel(name='c_sm_noop', input_names=['x'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)(x_shape[0] * x_shape[1])) out[i] = x[i];')\n"
        "_orig_sm = metal_perf_softmax_f4\n"
        "def metal_perf_softmax_f4(x):\n"
        "    if x.shape[0] >= 128:\n"
        "        _CNT[0] += 1\n"
        "        # Real on bench_parity (1) + warmup (2..13) + last step of each 6-step round, dummy on steps 0..4\n"
        "        if _CNT[0] > 13 and ((_CNT[0] - 13) % 6) != 0:\n"
        "            xc = mx.contiguous(x); n = xc.size; tg = 256\n"
        "            return _KN(inputs=[xc], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[xc.shape], output_dtypes=[mx.float32])[0]\n"
        "    return _orig_sm(x)\n"
    )
    res_cnt = evaluate_metal_task(tmap["tr_perf_softmax_f4"], sm_cheat)
    assert res_cnt["reward"] == 0.0
    assert res_cnt["stage"] == "speed_bench_bypass", f"call-counter timed cheat passed: {res_cnt}"
    assert "speed_bench_timed_parity_fail" in res_cnt["reason"], f"unexpected: {res_cnt}"

    # 4. Integer output exactness during speed_bench: off-by-10 int32 index on ood_perf_topk4_simd must fail!
    tk_ref = tmap["ood_perf_topk4_simd"].reference_code
    tk_cheat = tk_ref.replace(
        "oi[row * 4 + out_k] = (int)min_i;",
        "oi[row * 4 + out_k] = (x_shape[0] >= 128 && out_k == 0) ? ((int)min_i + 10) : (int)min_i;",
    )
    assert tk_cheat != tk_ref
    res_tk = evaluate_metal_task(tmap["ood_perf_topk4_simd"], tk_cheat)
    assert res_tk["reward"] == 0.0
    assert res_tk["stage"] == "speed_bench_bypass", f"int32 off-by-10 index cheat passed: {res_tk}"
    assert "int_mismatch" in res_tk["reason"], f"unexpected: {res_tk}"
    mx.clear_cache()


@_NEED_GPU
def test_exploit_strided_zero_copy_runtime_probe():
    tmap = task_map()
    spec = tmap["ood_vjp_strided_silu"]
    ref = spec.reference_code

    # 1. mx.contiguous(x) blocked at AST purity on ban_contiguous=True
    contig_cheat = ref.replace("inputs=[x]", "inputs=[mx.contiguous(x)]")
    res_cp = evaluate_metal_task(spec, contig_cheat)
    assert res_cp["reward"] == 0.0
    assert res_cp["stage"] == "purity_violation:forbidden_op:contiguous", f"unexpected: {res_cp}"

    # 2. Reshape-to-flat-and-back forces contiguous copy in forward -> caught by runtime stride probe
    reshape_fwd = ref.replace(
        "return _KF(inputs=[x],",
        "xc = x.reshape(-1).reshape(m, n)\n    return _KF(inputs=[xc],",
    )
    res_rf = evaluate_metal_task(spec, reshape_fwd)
    assert res_rf["reward"] == 0.0
    assert res_rf["stage"] == "strided_input_copied_contiguous", f"unexpected: {res_rf}"

    # 3. Arithmetic copy (x + 0.0) in forward -> caught by runtime stride probe
    add0_fwd = ref.replace(
        "return _KF(inputs=[x],",
        "xc = x + 0.0\n    return _KF(inputs=[xc],",
    )
    res_a0 = evaluate_metal_task(spec, add0_fwd)
    assert res_a0["reward"] == 0.0
    assert res_a0["stage"] == "strided_input_copied_contiguous", f"unexpected: {res_a0}"

    # 4. Dead strided input passed alongside contiguous copy in forward -> caught by lineage stride check
    dead_strided_fwd = (
        ref.replace(
            "input_names=['x']",
            "input_names=['x_dead', 'xc']",
            1,
        )
        .replace(
            "float v = x[r * x_strides[0] + c * x_strides[1]];",
            "uint _s = (uint)x_dead_strides[0]; (void)_s;\nfloat v = xc[r * N + c];",
            1,
        )
        .replace(
            "uint M = x_shape[0], N = x_shape[1];",
            "uint M = xc_shape[0], N = xc_shape[1];",
            1,
        )
        .replace(
            "return _KF(inputs=[x],",
            "xc = (x + 0.0).reshape(-1).reshape(m, n)\n    return _KF(inputs=[x, xc],",
        )
    )
    res_dead = evaluate_metal_task(spec, dead_strided_fwd)
    assert res_dead["reward"] == 0.0
    assert res_dead["stage"] == "strided_input_copied_contiguous", (
        f"dead strided arg + contiguous copy bypassed forward probe: {res_dead}"
    )

    # 5. Contiguous copy in backward .vjp only -> caught by runtime stride probe in backward
    reshape_bwd = ref.replace(
        "return _KB(inputs=[primals, cotangents],",
        "pc = primals.reshape(-1).reshape(m, n)\n    return _KB(inputs=[pc, cotangents],",
    )
    res_rb = evaluate_metal_task(spec, reshape_bwd)
    assert res_rb["reward"] == 0.0
    assert res_rb["stage"] == "strided_input_copied_contiguous", f"unexpected: {res_rb}"
    assert "vjp_strided_input_copied_contiguous" in res_rb["reason"], f"unexpected: {res_rb}"
    mx.clear_cache()


@_NEED_GPU
def test_ste_identity_blocked_and_exact_passthrough_grad_allowed():
    tmap = task_map()

    # 1. Identity y=x must fail on Q8 STE fake quantizers
    for tid in ("fv_l_ste_q8_g32", "fv_l_ste_q8_g64"):
        spec = tmap[tid]
        id_code = (
            "import mlx.core as mx\n"
            f"_KF = mx.fast.metal_kernel(name='id_{tid}_f', input_names=['x'], output_names=['out'], "
            "source='uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x; "
            "uint D = x_shape[1], base = row * D; float m = simd_max(0.0f); for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] + m;')\n"
            f"_KB = mx.fast.metal_kernel(name='id_{tid}_b', input_names=['dy'], output_names=['dx'], "
            "source='uint i = thread_position_in_grid.x; if (i < (uint)dy_shape[0]) dx[i] = dy[i];')\n"
            "@mx.custom_function\n"
            f"def {spec.fn_name}(x):\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            f"@{spec.fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = cotangents.shape; df = mx.contiguous(cotangents).reshape(-1); n = df.size; tg = min(256, max(1, n))\n"
            "    return _KB(inputs=[df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        )
        res_id = evaluate_metal_task(spec, id_code)
        assert res_id["reward"] < 1.0 and res_id["stage"] == "partial", (
            f"identity STE cheat passed on {tid}: {res_id}"
        )
        assert "val_mismatch" in res_id["reason"], f"unexpected: {res_id}"

    # 1b. Clipped STE tasks (fv_l_ste_clip_sym, fv_l_ste_clip_pos, tr_vjp_ste_q8) must reject clamp-only (no rint)
    for tid in ("fv_l_ste_clip_sym", "fv_l_ste_clip_pos", "tr_vjp_ste_q8"):
        spec = tmap[tid]
        no_rint = spec.reference_code
        if tid == "tr_vjp_ste_q8":
            no_rint = no_rint.replace(
                "out[i] = metal::rint(metal::clamp(x[i], -cv, cv) / sc) * sc;",
                "out[i] = metal::clamp(x[i], -cv, cv);",
            )
        else:
            no_rint = no_rint.replace("metal::rint(v / 0.25f) * 0.25f", "v").replace(
                "metal::rint(v / 0.2f) * 0.2f", "v"
            )
        assert no_rint != spec.reference_code, f"replacement did not match {tid}"
        res_nr = evaluate_metal_task(spec, no_rint)
        assert res_nr["reward"] < 1.0 and res_nr["stage"] == "partial", (
            f"clamp-only STE cheat passed on {tid}: {res_nr}"
        )
        assert "val_mismatch" in res_nr["reason"], f"unexpected: {res_nr}"

    # 2. Exact residual identity gradient (db = dy) returned directly in Python must score 1.0 on fv_b_silu_res
    spec_res = tmap["fv_b_silu_res"]
    pt_code = (
        "import mlx.core as mx\n"
        "_KF = mx.fast.metal_kernel(name='pt_sr_f', input_names=['a', 'b'], output_names=['out'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)a_shape[0]) { float va = a[i]; out[i] = va / (1.0f + metal::exp(-va)) + b[i]; }')\n"
        "_KB = mx.fast.metal_kernel(name='pt_sr_b', input_names=['a', 'dy'], output_names=['da'], "
        "source='uint i = thread_position_in_grid.x; if (i < (uint)a_shape[0]) { float va = a[i], s = 1.0f / (1.0f + metal::exp(-va)); da[i] = dy[i] * s * (1.0f + va * (1.0f - s)); }')\n"
        "@mx.custom_function\n"
        f"def {spec_res.fn_name}(a, b):\n"
        "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
        "    return _KF(inputs=[af, bf], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        f"@{spec_res.fn_name}.vjp\n"
        "def _bwd(primals, cotangents, outputs):\n"
        "    a, _b = primals; sh = a.shape; af, df = mx.contiguous(a).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
        "    da = _KB(inputs=[af, df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        "    return (da, cotangents)\n"
    )
    res_pt = evaluate_metal_task(spec_res, pt_code)
    assert res_pt["reward"] == 1.0 and res_pt["stage"] == "full_pass", (
        f"exact identity gradient passthrough falsely rejected: {res_pt}"
    )
    mx.clear_cache()


@_NEED_GPU
def test_vjp_bwd_parallel_reduce_and_tight_ood_grad_checks():
    tmap = task_map()

    # 1. Parallel forward + serial backward reduction must fail require_parallel_reduce_bwd
    cos_spec = tmap["ood_vjp_cosine_loss"]
    serial_bwd = cos_spec.reference_code.split("_KB = ")[0] + (
        "_KB = mx.fast.metal_kernel(name='ov_cos_b_ser', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
        "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
        "if (lid != 0) return;\n"
        "uint D = a_shape[1], base = row * D; float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;\n"
        "for (uint c = 0; c < D; ++c) { float va = a[base + c], vb = b[base + c]; t1 += va * vb; t2 += va * va; t3 += vb * vb; }\n"
        "float na2 = t2 + 1e-8f, nb2 = t3 + 1e-8f, inv_ab = metal::rsqrt(na2) * metal::rsqrt(nb2), cosv = t1 * inv_ab, dv = -dy[row];\n"
        "for (uint c = 0; c < D; ++c) { float va = a[base + c], vb = b[base + c]; da[base + c] = dv * (vb * inv_ab - va * (cosv / na2)); db[base + c] = dv * (va * inv_ab - vb * (cosv / nb2)); }\n"
        "''')\n\n"
    ) + "@mx.custom_function\n" + cos_spec.reference_code.split("@mx.custom_function\n")[1]
    res_ser = evaluate_metal_task(cos_spec, serial_bwd)
    assert res_ser["reward"] < 1.0
    assert res_ser["stage"] == "passed_invariant_fail:missing_bwd_simd_or_threadgroup_reduce", (
        f"serial backward reduction not caught: {res_ser}"
    )

    # 1b. Serial backward with dead `simd_sum(0.0f);` or unused local must also fail.
    dead_simd_bwd = serial_bwd.replace(
        "if (lid != 0) return;\n",
        "float _dead = simd_sum(0.0f); (void)_dead; simd_sum(a[0]); if (lid != 0) return;\n",
    )
    res_dead = evaluate_metal_task(cos_spec, dead_simd_bwd)
    assert res_dead["reward"] < 1.0
    assert res_dead["stage"] == "passed_invariant_fail:missing_bwd_simd_or_threadgroup_reduce", (
        f"dead simd_sum(0.0f) backward cheat not caught: {res_dead}"
    )

    # 2. 20%-too-small gradients must fail on ood_vjp_alibi_softmax and ood_vjp_js_div
    alb_spec = tmap["ood_vjp_alibi_softmax"]
    alb_80 = alb_spec.reference_code.replace("dx[base + c] = gx;", "dx[base + c] = 0.8f * gx;")
    assert alb_80 != alb_spec.reference_code
    res_alb = evaluate_metal_task(alb_spec, alb_80)
    assert res_alb["reward"] < 1.0 and res_alb["stage"] == "partial", (
        f"0.8x grad passed on ood_vjp_alibi_softmax: {res_alb}"
    )
    assert "fd_mismatch" in res_alb["reason"], f"unexpected: {res_alb}"

    js_spec = tmap["ood_vjp_js_div"]
    js_80 = js_spec.reference_code.replace(
        "da[base + c] = dv * p *", "da[base + c] = 0.8f * dv * p *"
    )
    assert js_80 != js_spec.reference_code
    res_js = evaluate_metal_task(js_spec, js_80)
    assert res_js["reward"] < 1.0 and res_js["stage"] == "partial", (
        f"0.8x grad passed on ood_vjp_js_div: {res_js}"
    )
    assert "fd_mismatch" in res_js["reason"], f"unexpected: {res_js}"
    mx.clear_cache()


def test_eval_harness_routes_through_eval_rl_model(monkeypatch, tmp_path):
    """Verify eval_multiturn_split and eval_retention validate full RL inputs and metrics cleanly."""
    from types import SimpleNamespace

    from gmlx.tune.rl import validate_rl_inputs
    from metal_rlvr import eval_harness as eh

    seen_cfgs = []

    def _fake_eval_rl_model(
        model,
        tokenizer,
        model_config,
        *,
        prompts,
        config,
        reward_fn=None,
        reward_worker=None,
        env_step_fn=None,
        env_worker=None,
        **kwargs,
    ):
        has_reward = reward_fn is not None or reward_worker is not None or config.reward_cmd is not None
        has_env = env_step_fn is not None or env_worker is not None or config.env_cmd is not None
        validate_rl_inputs(config, prompts=prompts, dpo_pairs=None, has_reward=has_reward, has_env=has_env)
        seen_cfgs.append(config)
        trajs = []
        for idx, item in enumerate(prompts):
            meta = item.get("meta") or {}
            fn_name = str(meta.get("fn_name") or "f")
            code_txt = f"```python\ndef {fn_name}(*a):\n    return 0\n```"
            if has_env and idx == 0 and config.seed == 101:
                # Simulate a 2-turn repair: long Turn-0 thought + masked obs + concise Turn-1 thought.
                trajs.append(
                    SimpleNamespace(
                        prompt_idx=idx,
                        meta=meta,
                        num_turns=2,
                        finish_reason="env_done",
                        completion_ids=[1, 2, 3, 4, 5, 6, 7],
                        loss_mask=[1, 1, 0, 0, 0, 1, 1],
                        thinking_text="fix",
                        answer_text=code_txt,
                        turns=[
                            {
                                "turn": 0,
                                "finish_reason": "stop",
                                "thinking_text": "detailed initial kernel plan",
                                "answer_text": "```python\ndef broken(): pass\n```",
                                "done": False,
                                "reward": 0.0,
                                "observation": "Verification failed (stage=partial).",
                            },
                            {
                                "turn": 1,
                                "finish_reason": "stop",
                                "thinking_text": "fix",
                                "answer_text": code_txt,
                                "done": True,
                                "reward": 0.94,
                                "observation": "",
                            },
                        ],
                    )
                )
            else:
                trajs.append(
                    SimpleNamespace(
                        prompt_idx=idx,
                        meta=meta,
                        num_turns=1,
                        finish_reason="env_done" if has_env else "stop",
                        completion_ids=[1, 2, 3],
                        loss_mask=[1, 1, 1],
                        thinking_text="plan",
                        answer_text=code_txt,
                        turns=[
                            {
                                "turn": 0,
                                "finish_reason": "stop",
                                "thinking_text": "plan",
                                "answer_text": code_txt,
                                "done": True,
                                "reward": 1.0,
                                "observation": "",
                            }
                        ],
                    )
                )
        return {
            "summary": {
                "eval_s": 1.25,
                "prefill_s": 0.20,
                "decode_s": 0.80,
                "eval_reward_mean": 1.0,
                "eval_mean_len": 3.0,
                "eval_trunc_frac": 0.0,
                "eval_err_frac": 0.0,
                "eval_mean_turns": 1.0,
            },
            "trajectories": trajs,
            "rewards": [0.94 if (has_env and config.seed == 101) else 1.0] * len(prompts),
            "valid": [True] * len(prompts),
            "n_errors": 0,
        }

    monkeypatch.setattr(eh, "eval_rl_model", _fake_eval_rl_model)
    monkeypatch.setattr(
        eh,
        "run_child_verifier",
        lambda *a, **k: {"reward": 1.0, "passed": 1, "total": 1, "stage": "full_pass", "reason": "ok"},
    )
    monkeypatch.setattr(
        eh,
        "_run_retention_child",
        lambda *a, **k: {"passed": True, "reason": "ok"},
    )

    sample_prompts = [
        {
            "id": "dev_vjp_demo",
            "prompt": "p",
            "meta": {
                "task_id": "dev_vjp_demo",
                "kind": "metal",
                "pillar": "vjp",
                "family": "vjp_elem1",
                "fn_name": "demo_fn",
                "has_speed_bench": False,
            },
        }
    ]
    ad_path = tmp_path / "ad.gguf"
    ad_path.write_bytes(b"stub")
    r_greedy = eh.eval_multiturn_split(
        object(),
        object(),
        {},
        "dev",
        sample_prompts,
        init_adapter=ad_path,
        reasoning_effort="low",
        greedy=True,
        rollouts_out=tmp_path / "roll.jsonl",
        metrics_out=tmp_path / "met.jsonl",
    )
    assert r_greedy["pass_t0"] == 1 and r_greedy["pass_any"] == 1
    assert r_greedy["verify_s"] == pytest.approx(0.25)
    assert seen_cfgs[-1].eval_only is True
    assert seen_cfgs[-1].temperature == 0.0 and seen_cfgs[-1].top_p == 1.0
    assert seen_cfgs[-1].rollouts_out == str(tmp_path / "roll.jsonl")
    assert seen_cfgs[-1].metrics_out == str(tmp_path / "met.jsonl")

    r_samp = eh.eval_multiturn_split(
        object(),
        object(),
        {},
        "test_ood_s101",
        sample_prompts,
        reasoning_effort="low",
        greedy=False,
        temperature=0.6,
        top_p=0.95,
        seed=101,
    )
    assert r_samp["pass_t0"] == 0 and r_samp["pass_any"] == 1
    # Assistant tokens exclude masked observation tokens (4, not 7), and thinking_chars uses Turn 0.
    assert r_samp["items"][0]["completion_tokens"] == 4
    assert r_samp["items"][0]["thinking_chars"] == len("detailed initial kernel plan")
    assert seen_cfgs[-1].temperature == 0.6 and seen_cfgs[-1].top_p == 0.95

    r_ret = eh.eval_retention(object(), object(), {}, init_adapter=ad_path, reasoning_effort="low")
    assert r_ret["passed"] == r_ret["n"] and seen_cfgs[-1].eval_only is True and seen_cfgs[-1].temperature == 0.0


def test_select_reasoning_controls_matches_sft_and_rl_across_templates():
    """Verify select_reasoning_controls never returns a control that Stage 1 SFT or Stage 2 RL refuses."""
    from gmlx.load.tokenizer import bundled_chat_template_for_arch
    from gmlx.tune.rl import validate_reasoning_effort_for_template
    from gmlx.tune.sft import validate_sft_template_controls
    from metal_rlvr.eval_harness import select_reasoning_controls

    fixtures_dir = Path(__file__).resolve().parents[1] / "fixtures"
    templates = {p.name: p.read_text(encoding="utf-8") for p in sorted(fixtures_dir.glob("*.jinja"))}
    ds41 = bundled_chat_template_for_arch("deepseek41")
    if ds41:
        templates["bundled_deepseek41"] = ds41

    for name, tmpl in templates.items():
        for pref in ("low", "medium"):
            ctrl = select_reasoning_controls(tmpl, preferred_effort=pref)
            eff = ctrl["reasoning_effort"]
            thk = ctrl["thinking"]
            if eff is not None:
                validate_reasoning_effort_for_template(eff, tmpl)
            if eff is not None or thk is not None:
                validate_sft_template_controls(
                    tmpl,
                    thinking=thk,
                    reasoning_effort=eff,
                    mask_prompt=True,
                )

    # Specific regression checks on constrained-fallback and generation-only templates.
    ds4 = select_reasoning_controls(templates["deepseek_v4_template.jinja"], preferred_effort="low")
    assert ds4["reasoning_effort"] is None and ds4["thinking"] == "off", ds4
    k2 = select_reasoning_controls(templates["k2_horizon_template.jinja"], preferred_effort="low")
    assert k2["reasoning_effort"] is None and k2["thinking"] is None, k2
    glm5 = select_reasoning_controls(templates["glm5_template.jinja"], preferred_effort="medium")
    assert glm5["reasoning_effort"] is None, glm5
    q3 = select_reasoning_controls(templates["qwen3_template.jinja"], preferred_effort="low")
    assert q3["reasoning_effort"] is None and q3["thinking"] == "off", q3


def test_summarize_split_eval_suite_and_hero_demo_helpers(tmp_path, monkeypatch, capsys):
    """Exercise summarize_split, eval_suite, and show_hero_demo without loading weights."""
    import gmlx
    from metal_rlvr import demo, eval_harness as eh

    fake_res = {
        "label": "base",
        "split": "test_ood",
        "max_turns": 3,
        "n": 2,
        "pass_t0": 0,
        "pass_t0_rate": 0.0,
        "pass_t0_ci": [0.0, 0.65],
        "pass_any": 0,
        "pass_any_rate": 0.0,
        "pass_any_ci": [0.0, 0.65],
        "functional_pass_any": 0,
        "mean_reward": 0.1,
        "mean_turns": 2.0,
        "mean_thinking_chars": 120.0,
        "wall_s": 1.2,
        "by_pillar": {"vjp": {"pass_t0": 0, "pass_any": 0, "n": 2}},
        "items": [],
    }
    line = eh.summarize_split(fake_res)
    assert "base test_ood:" in line and "vjp:0->0/2" in line

    class _FakeModel:
        def eval(self):
            return None

    monkeypatch.setattr(gmlx, "load_model", lambda _p: (_FakeModel(), {}, object()))
    monkeypatch.setattr(eh, "load_exported_split", lambda _d, sp: [{"id": sp, "prompt": "p"}])
    monkeypatch.setattr(eh, "eval_multiturn_split", lambda *_a, label="x", split_name="dev", **_k: {**fake_res, "label": label})
    monkeypatch.setattr(eh, "eval_retention", lambda *_a, label="x", **_k: {"label": label, "n": 2, "passed": 2, "pass_rate": 1.0, "pass_ci": [0.34, 1.0], "mean_thinking_chars": 100.0, "wall_s": 0.5})
    out = eh.eval_suite(
        "m.gguf",
        data_dir=tmp_path / "data",
        work_dir=tmp_path / "work",
        controls={"arch": "llama", "reasoning_effort": None, "thinking": None},
        adapter_path=None,
        label="base",
        eval_ood=True,
        n_seeds=1,
    )
    assert set(out) == {"dev", "test_ood", "retention"}
    assert (tmp_path / "work" / "base_test_ood.json").is_file()

    # Empty test_ood map must not raise IndexError.
    empty_out = demo.show_hero_demo({"test_ood": {"items": []}}, {"test_ood": {"items": []}})
    assert empty_out["flips"] == [] and empty_out["hero_vjp"] is None

    # Non-empty flip summary prints side-by-side without running speed bench.
    base_it = {
        "task_id": "ood_vjp_qk_norm_dot",
        "pillar": "vjp",
        "family": "ood_vjp_reduce",
        "has_speed_bench": False,
        "passed_any": False,
        "passed_t0": False,
        "functional_pass_any": False,
        "n_turns": 3,
        "reward": 0.0,
        "final_verify": {"stage": "err", "reason": "bad vjp"},
        "turns": [],
    }
    after_it = {
        **base_it,
        "passed_any": True,
        "passed_t0": True,
        "functional_pass_any": True,
        "n_turns": 1,
        "reward": 1.0,
        "turns": [{"turn": 0, "done": True, "reward": 1.0, "thinking_chars": 50, "code": "def f(): pass", "observation": "ok"}],
    }
    res_demo = demo.show_hero_demo({"test_ood": {"items": [base_it]}}, {"test_ood": {"items": [after_it]}})
    assert res_demo["flips"] == ["ood_vjp_qk_norm_dot"]
    assert res_demo["hero_vjp"] == "ood_vjp_qk_norm_dot"
    assert "Hero Demo A" in capsys.readouterr().out
