"""Side-by-side before/after hero demo and live Thue-Morse GPU benchmark."""

from __future__ import annotations

import time
from typing import Any

import mlx.core as mx
import numpy as np

from .task_registry import task_map


def _pick_hero(preferred: tuple[str, ...], pool: list[str]) -> str | None:
    for tid in preferred:
        if tid in pool:
            return tid
    return pool[0] if pool else None


def _eval_any(val: Any) -> None:
    if isinstance(val, tuple):
        mx.eval(*val)
    elif isinstance(val, mx.array):
        mx.eval(val)


def _max_abs_fp64(a: Any, b: Any) -> float:
    if isinstance(a, tuple):
        return max(_max_abs_fp64(x, y) for x, y in zip(a, b))
    return float(
        np.max(
            np.abs(np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64))
        )
    )


def _chain_zero(prev: Any, dtype: Any) -> mx.array:
    outs = prev if isinstance(prev, tuple) else (prev,)
    acc = None
    for o in outs:
        if isinstance(o, mx.array) and o.size > 0:
            z = (o.reshape(-1)[0:1].astype(mx.float32) * 0.0).astype(dtype)
            acc = z if acc is None else (acc + z)
    return acc if acc is not None else mx.zeros((1,), dtype=dtype)


def show_hero_demo(
    base_results: dict[str, Any],
    after_results: dict[str, Any],
) -> dict[str, Any]:
    """Print side-by-side OOD flips and run a live Thue-Morse GPU benchmark."""
    base_ood_map = {it["task_id"]: it for it in base_results["test_ood"]["items"]}
    after_ood_map = {it["task_id"]: it for it in after_results["test_ood"]["items"]}

    flips = [
        tid
        for tid, a in after_ood_map.items()
        if a["passed_any"] and not base_ood_map[tid]["passed_any"]
    ]
    mt_recoveries = [
        tid
        for tid, a in after_ood_map.items()
        if a["passed_any"] and a["n_turns"] > 1
    ]
    print(f"test_ood pass@mt(3) flips (+after / -base): {len(flips)} -> {flips[:10]}")
    print(
        f"test_ood multi-turn recoveries (turns > 1): {len(mt_recoveries)} -> "
        f"{mt_recoveries[:10]}"
    )

    def _show_side_by_side(tid: str, heading: str) -> None:
        b = base_ood_map[tid]
        a = after_ood_map[tid]
        b_fv = b.get("final_verify") or {}
        a_fv = a.get("final_verify") or {}
        a_spd = (a_fv.get("speed") or {}).get("speedup_x")
        print(f"\n=== {heading}: {tid} ({a['pillar']}/{a['family']}) ===")
        print(
            f"  BASE   : pass={b['passed_any']} turns={b['n_turns']} r={b['reward']:.2f} "
            f"stage={b_fv.get('stage')} reason={str(b_fv.get('reason', ''))[:100]}"
        )
        spd_s = f" speedup={a_spd:.2f}x" if a_spd else ""
        print(
            f"  STAGE 2: pass={a['passed_any']} (pass@1={a['passed_t0']}) turns={a['n_turns']} "
            f"r={a['reward']:.2f}{spd_s}"
        )
        for turn_rec in a["turns"]:
            obs_line = (turn_rec["observation"] or "").splitlines()[:2]
            print(
                f"    turn {turn_rec['turn']}: done={turn_rec['done']} r={turn_rec['reward']:.2f} "
                f"think_ch={turn_rec['thinking_chars']} code_ch={len(turn_rec['code'])}"
            )
            if obs_line:
                print(f"      obs: {' | '.join(obs_line)}")

    vjp_flips = [tid for tid in flips if after_ood_map[tid]["pillar"] == "vjp"]
    perf_flips = [tid for tid in flips if after_ood_map[tid]["pillar"] == "perf"]
    hero_vjp = _pick_hero(
        ("ood_vjp_qk_norm_dot", "ood_vjp_ste_q4_group", "ood_vjp_softcap"),
        vjp_flips,
    )
    perf_pool = perf_flips or [tid for tid in mt_recoveries if tid != hero_vjp]
    hero_perf = _pick_hero(
        (
            "ood_perf_nf4_g64_gemv",
            "ood_perf_fp8_e4m3_gemv",
            "ood_perf_csr_spmm",
            "ood_perf_gla_state_scan",
            "ood_perf_paged_kv_flash",
        ),
        perf_pool,
    )
    if hero_vjp:
        _show_side_by_side(hero_vjp, "Hero Demo A (Custom Metal Autograd .vjp Flip)")
    if hero_perf:
        _show_side_by_side(hero_perf, "Hero Demo B (Fast Metal Kernel / Multi-Turn Repair)")
    if not hero_vjp and not hero_perf and after_ood_map:
        _show_side_by_side(list(after_ood_map)[0], "Sample Episode")

    out: dict[str, Any] = {
        "flips": flips,
        "mt_recoveries": mt_recoveries,
        "hero_vjp": hero_vjp,
        "hero_perf": hero_perf,
    }
    tmap = task_map()
    spd_candidates = [
        tid
        for tid, a in after_ood_map.items()
        if a["has_speed_bench"] and a["passed_any"] and a.get("best_functional_code")
    ] or [
        tid
        for tid, a in after_ood_map.items()
        if a["has_speed_bench"]
        and a["functional_pass_any"]
        and a.get("best_functional_code")
    ]
    if not spd_candidates:
        return out

    tid = _pick_hero(
        (
            "ood_perf_nf4_g64_gemv",
            "ood_perf_fp8_e4m3_gemv",
            "ood_perf_csr_spmm",
            "ood_perf_gla_state_scan",
            "ood_perf_paged_kv_flash",
        ),
        spd_candidates,
    )
    assert tid is not None
    spec = tmap[tid]
    sb = spec.speed_bench
    assert sb is not None
    ns_ref: dict[str, Any] = {}
    ns_mod: dict[str, Any] = {}
    exec(compile(spec.reference_code, "<ref>", "exec"), ns_ref, ns_ref)
    exec(compile(after_ood_map[tid]["best_functional_code"], "<mod>", "exec"), ns_mod, ns_mod)
    fn_ref_met = ns_ref[spec.fn_name]
    fn_mod_met = ns_mod[spec.fn_name]

    args_list = [sb.make_args(i) for i in range(sb.n_buf)]
    mx.eval(*[a for t in args_list for a in t])
    mx.synchronize()

    y_bl = sb.ref_mlx(*args_list[0])
    y_mod = fn_mod_met(*args_list[0])
    _eval_any(y_bl)
    _eval_any(y_mod)
    mx.synchronize()
    max_diff = _max_abs_fp64(y_bl, y_mod)

    def _run_seq(fn: Any, off: int) -> None:
        prev = None
        for i in range(sb.steps):
            a = list(args_list[(off + i) % sb.n_buf])
            if prev is not None:
                a[sb.chain_arg_idx] = a[sb.chain_arg_idx] + _chain_zero(
                    prev, a[sb.chain_arg_idx].dtype
                )
            prev = fn(*a)
        _eval_any(prev)

    bl_name = sb.baseline_label
    if sb.compile_ref:
        arms = [
            ("eager MLX", sb.ref_mlx),
            (bl_name, mx.compile(sb.ref_mlx)),
            ("reference Metal", fn_ref_met),
            ("model Metal", fn_mod_met),
        ]
    else:
        arms = [
            (bl_name, sb.ref_mlx),
            ("reference Metal", fn_ref_met),
            ("model Metal", fn_mod_met),
        ]
    for r in range(2):
        for _name, fn in arms:
            _run_seq(fn, r)
    mx.synchronize()
    samples: dict[str, list[float]] = {name: [] for name, _ in arms}
    for r, rev in enumerate((0, 1, 1, 0, 1, 0, 0, 1)):
        order = list(reversed(arms)) if rev else arms
        for name, fn in order:
            mx.synchronize()
            t0 = time.perf_counter()
            _run_seq(fn, r * sb.steps)
            mx.synchronize()
            samples[name].append((time.perf_counter() - t0) * 1000.0 / sb.steps)

    meds = {name: float(np.median(vals)) for name, vals in samples.items()}
    print(f"\n=== Live Thue-Morse GPU benchmark on {tid} (fp64 max_diff={max_diff:.2e}) ===")
    bl_ms = meds[bl_name]
    for name, vals in samples.items():
        med = meds[name]
        spd = bl_ms / med if med > 0 else 0.0
        print(
            f"  {name:34s}: median={med:.4f} ms "
            f"[{min(vals):.4f}..{max(vals):.4f}] ({spd:.2f}x vs {bl_name})"
        )
    out["bench"] = {"task_id": tid, "max_diff": max_diff, "medians_ms": meds, "samples_ms": samples}
    return out
