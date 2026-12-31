"""Auditable multi-turn evaluator: dev (n=10), locked test_ood (n=36), retention (n=20), and paired stats."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from gmlx.load.gguf_meta import read_string
from gmlx.load.headerscan import scan_gguf
from gmlx.load.loader import preflight
from gmlx.load.tokenizer import bundled_chat_template_for_arch, load_tokenizer_from_gguf
from gmlx.tui.reasoning import describe_template_controls
from gmlx.tune.lora import resolve_model_arg
from gmlx.tune.rl import RLConfig, eval_rl_model, validate_reasoning_effort_for_template
from gmlx.tune.sft import SFTConfigError, validate_sft_template_controls

from .task_registry import export_prompts_jsonl, task_map
from .tasks_retention import get_retention_tasks
from .verifier import extract_python_code, run_child_verifier

HERE = Path(__file__).resolve().parent
CHILD_EVAL = str(HERE / "child_eval.py")
ENV_WORKER = str(HERE / "env_worker.py")


def select_reasoning_controls(
    tmpl: str | None,
    *,
    arch: str = "",
    preferred_effort: str = "low",
    bos_token: str = "",
    eos_token: str = "",
) -> dict[str, Any]:
    """Select reasoning_effort or thinking kwargs compatible with both Stage 1 SFT and Stage 2 RL."""
    tc = describe_template_controls(tmpl)
    if not tc["has_template"] or not tmpl:
        return {"reasoning_effort": None, "thinking": None, "arch": arch, "template_controls": tc}

    levels = tc.get("reasoning_effort_levels") or ()
    numeric_ok = False
    if preferred_effort and tc.get("supports_numeric_effort"):
        try:
            float(preferred_effort)
            numeric_ok = True
        except ValueError:
            numeric_ok = False
    effort_allowed = (
        not tc.get("reasoning_effort_constrained")
        or preferred_effort in levels
        or numeric_ok
    )
    if preferred_effort and tc.get("reasoning_effort_var") and effort_allowed:
        try:
            validate_reasoning_effort_for_template(
                preferred_effort, tmpl, bos_token=bos_token, eos_token=eos_token
            )
            validate_sft_template_controls(
                tmpl,
                reasoning_effort=preferred_effort,
                mask_prompt=True,
                bos_token=bos_token,
                eos_token=eos_token,
            )
            return {
                "reasoning_effort": preferred_effort,
                "thinking": None,
                "arch": arch,
                "template_controls": tc,
            }
        except (ValueError, SFTConfigError):
            pass

    if "off" in (tc.get("thinking_modes") or ()):
        try:
            validate_sft_template_controls(
                tmpl,
                thinking="off",
                mask_prompt=True,
                bos_token=bos_token,
                eos_token=eos_token,
            )
            return {"reasoning_effort": None, "thinking": "off", "arch": arch, "template_controls": tc}
        except SFTConfigError:
            pass
    return {"reasoning_effort": None, "thinking": None, "arch": arch, "template_controls": tc}


def detect_reasoning_controls(model_path: str, preferred_effort: str = "low") -> dict[str, Any]:
    """Inspect a GGUF's effective chat template via describe_template_controls."""
    cand, _note, err = resolve_model_arg(model_path)
    resolved = os.path.expanduser(cand) if not err else os.path.expanduser(model_path)
    pf = preflight(resolved)
    shard0 = pf.shards[0] if pf.shards else resolved
    scan = scan_gguf(shard0, include_tensors=False)
    kv = scan.kv
    arch = read_string(kv, "general.architecture") or str(kv.get("general.architecture", ""))
    tmpl = bundled_chat_template_for_arch(arch) or read_string(kv, "tokenizer.chat_template")
    bos = ""
    eos = ""
    if tmpl:
        try:
            tok = load_tokenizer_from_gguf(kv, arch, chat_template_override=tmpl)
            bos = str(getattr(tok, "bos_token", None) or "")
            eos = str(getattr(tok, "eos_token", None) or "")
        except (KeyError, ValueError, RuntimeError):
            bos, eos = "", ""
    return select_reasoning_controls(
        tmpl, arch=arch, preferred_effort=preferred_effort, bos_token=bos, eos_token=eos
    )


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts (b=+spec/-base, c=-spec/+base)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def compare_vs_base(res: dict[str, Any], base_res: dict[str, Any]) -> dict[str, Any]:
    items = res.get("items") or []
    base_items = base_res.get("items") or []
    if not items:
        return {}
    bmap = {it["task_id"]: it for it in base_items}
    ids = {it["task_id"] for it in items}
    if ids != set(bmap):
        raise ValueError(f"Mismatched task_ids between runs: {len(ids)} vs {len(bmap)}")
    if "passed_t0" in items[0]:
        b_t0 = sum(1 for it in items if it["passed_t0"] and not bmap[it["task_id"]]["passed_t0"])
        c_t0 = sum(1 for it in items if not it["passed_t0"] and bmap[it["task_id"]]["passed_t0"])
        b_mt = sum(1 for it in items if it["passed_any"] and not bmap[it["task_id"]]["passed_any"])
        c_mt = sum(1 for it in items if not it["passed_any"] and bmap[it["task_id"]]["passed_any"])
        out: dict[str, Any] = {
            "pass_t0": {"plus": b_t0, "minus": c_t0, "p": mcnemar_exact_p(b_t0, c_t0)},
            "pass_any": {"plus": b_mt, "minus": c_mt, "p": mcnemar_exact_p(b_mt, c_mt)},
        }
        if "functional_pass_any" in items[0] and "functional_pass_any" in base_items[0]:
            b_fn = sum(
                1
                for it in items
                if it["functional_pass_any"] and not bmap[it["task_id"]]["functional_pass_any"]
            )
            c_fn = sum(
                1
                for it in items
                if not it["functional_pass_any"] and bmap[it["task_id"]]["functional_pass_any"]
            )
            out["functional_pass_any"] = {
                "plus": b_fn,
                "minus": c_fn,
                "p": mcnemar_exact_p(b_fn, c_fn),
            }
        return out
    b_p = sum(1 for it in items if it["passed"] and not bmap[it["task_id"]]["passed"])
    c_p = sum(1 for it in items if not it["passed"] and bmap[it["task_id"]]["passed"])
    return {"pass_t0": {"plus": b_p, "minus": c_p, "p": mcnemar_exact_p(b_p, c_p)}}


def paired_permutation_p(deltas: list[float], *, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value over per-task deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0 or float(np.all(arr == 0.0)):
        return 1.0
    obs = abs(float(np.mean(arr)))
    rng_p = np.random.default_rng(seed)
    signs = rng_p.choice(np.array([-1.0, 1.0]), size=(n_perm, arr.size))
    null_means = np.abs(np.mean(signs * arr[None, :], axis=1))
    return round(float((np.sum(null_means >= obs - 1e-12) + 1) / (n_perm + 1)), 6)


def _paired_metric_stats(
    after_runs: list[dict[str, Any]],
    base_runs: list[dict[str, Any]],
    task_ids: list[str],
    extractor: Any,
) -> dict[str, Any]:
    b_vals = [
        float(np.mean([extractor(next(x for x in r["items"] if x["task_id"] == tid)) for r in base_runs]))
        for tid in task_ids
    ]
    a_vals = [
        float(np.mean([extractor(next(x for x in r["items"] if x["task_id"] == tid)) for r in after_runs]))
        for tid in task_ids
    ]
    deltas = [a - b for a, b in zip(a_vals, b_vals)]
    b_per_seed = [
        float(np.mean([extractor(it) for it in r["items"] if it["task_id"] in task_ids]))
        for r in base_runs
    ]
    a_per_seed = [
        float(np.mean([extractor(it) for it in r["items"] if it["task_id"] in task_ids]))
        for r in after_runs
    ]
    rng_b = np.random.default_rng(42)
    d_arr = np.asarray(deltas, dtype=np.float64)
    boots = np.mean(rng_b.choice(d_arr, size=(10000, d_arr.size), replace=True), axis=1)
    ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    return {
        "base_mean": round(float(np.mean(b_vals)), 4),
        "base_seed_range": [round(min(b_per_seed), 4), round(max(b_per_seed), 4)],
        "after_mean": round(float(np.mean(a_vals)), 4),
        "after_seed_range": [round(min(a_per_seed), 4), round(max(a_per_seed), 4)],
        "delta_mean": round(float(np.mean(deltas)), 4),
        "delta_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "tasks_improved": sum(1 for d in deltas if d > 1e-9),
        "tasks_regressed": sum(1 for d in deltas if d < -1e-9),
        "paired_perm_p": paired_permutation_p(deltas),
    }


def parse_kld_json_output(stdout_text: str) -> list[dict[str, Any]]:
    """Parse `gmlx kld --json` result events and require `mean_kld` and `same_top_p`."""
    results: list[dict[str, Any]] = []
    for ln in stdout_text.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        rec = json.loads(ln)
        if rec.get("event") == "result":
            if "mean_kld" not in rec or "same_top_p" not in rec:
                raise ValueError(f"gmlx kld --json result missing mean_kld/same_top_p: {rec}")
            results.append(rec)
    return results


def compare_multiseed_vs_base(
    after_runs: list[dict[str, Any]], base_runs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare per-task mean pass rates and continuous rewards across multiple sampled seeds."""
    if not after_runs or not base_runs:
        raise ValueError("compare_multiseed_vs_base requires non-empty after_runs and base_runs")
    base_items = base_runs[0]["items"]
    task_ids = [it["task_id"] for it in base_items]
    expected_set = set(task_ids)
    for group_name, runs in (("base", base_runs), ("after", after_runs)):
        for idx, run in enumerate(runs):
            got_set = {it["task_id"] for it in (run.get("items") or ())}
            if got_set != expected_set:
                raise ValueError(
                    f"Mismatched task_ids in {group_name}[{idx}]: "
                    f"expected {len(expected_set)}, got {len(got_set)}"
                )
    out: dict[str, Any] = {"n_tasks": len(task_ids), "n_seeds": len(after_runs)}
    metrics = (
        ("pass_t0", lambda it: float(int(it["passed_t0"]))),
        ("pass_any", lambda it: float(int(it["passed_any"]))),
        ("functional_pass_any", lambda it: float(int(it.get("functional_pass_any", it["passed_any"])))),
        ("mean_reward", lambda it: float(it["reward"])),
    )
    for out_key, fn in metrics:
        out[out_key] = _paired_metric_stats(after_runs, base_runs, task_ids, fn)

    by_pillar: dict[str, dict[str, Any]] = {}
    for pil in ("vjp", "perf"):
        sub_ids = [
            it["task_id"]
            for it in base_items
            if (it.get("pillar") or ("vjp" if "vjp" in str(it.get("family", "")) else "perf")) == pil
        ]
        if sub_ids:
            by_pillar[pil] = {"n_tasks": len(sub_ids)}
            for out_key, fn in metrics:
                by_pillar[pil][out_key] = _paired_metric_stats(after_runs, base_runs, sub_ids, fn)
    if by_pillar:
        out["by_pillar"] = by_pillar
    return out


def eval_multiturn_split(
    model: Any,
    tokenizer: Any,
    config: Any,
    split_name: str,
    prompts: list[dict[str, Any]],
    *,
    init_adapter: str | Path | None = None,
    base_arch: str | None = None,
    reasoning_effort: str | None = None,
    thinking: str | None = None,
    max_turns: int = 3,
    max_tokens: int = 4096,
    max_obs_tokens: int = 512,
    batch_size: int = 6,
    greedy: bool = True,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 0,
    label: str = "base",
    rollouts_out: str | Path | None = None,
    metrics_out: str | Path | None = None,
) -> dict[str, Any]:
    metal_timeout = float(os.environ.get("METAL_VERIFIER_TIMEOUT", "18.0"))
    worker_timeout = max(300.0, len(prompts) * (metal_timeout + 4.0))
    t0 = time.perf_counter()
    worker_cmd = [sys.executable, ENV_WORKER, "--max-turns", str(max_turns), "--workers", "1"]
    ev_res = eval_rl_model(
        model,
        tokenizer,
        config,
        prompts=prompts,
        config=RLConfig(
            eval_only=True,
            init_adapter=str(init_adapter) if init_adapter is not None else None,
            env_cmd=worker_cmd,
            env_timeout=worker_timeout,
            on_env_error="abort",
            group_size=1,
            max_turns=max_turns,
            max_completion_tokens=max_tokens,
            max_obs_tokens=max_obs_tokens,
            rollout_batch_size=batch_size,
            temperature=0.0 if greedy else temperature,
            top_p=1.0 if greedy else top_p,
            seed=seed,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            apply_chat_template=True,
            rollouts_out=str(rollouts_out) if rollouts_out is not None else None,
            metrics_out=str(metrics_out) if metrics_out is not None else None,
        ),
        base_arch=base_arch,
    )
    trajs = ev_res["trajectories"]
    rewards = ev_res["rewards"]
    valid = ev_res["valid"]
    n_errs = int(ev_res["n_errors"])
    summ = ev_res.get("summary") or {}
    ver_s = max(
        0.0,
        float(summ.get("eval_s", 0.0))
        - float(summ.get("prefill_s", 0.0))
        - float(summ.get("decode_s", 0.0)),
    )

    wall_s = time.perf_counter() - t0
    mx.synchronize()
    mx.clear_cache()

    # Serialized final audit (honoring METAL_VERIFIER_TIMEOUT) tracking turn-0 functional pass
    # and the exact code of the best functionally passing turn for downstream benchmarking.
    items: list[dict[str, Any]] = []
    for tr, rew, ok in zip(trajs, rewards, valid):
        meta = tr.meta or {}
        fn_name = str(meta.get("fn_name") or "")
        turns = [
            {
                "turn": int(trec.get("turn", idx)),
                "finish_reason": trec.get("finish_reason", ""),
                "thinking_chars": len(trec.get("thinking_text") or ""),
                "answer_chars": len(trec.get("answer_text") or ""),
                "code": extract_python_code(trec.get("answer_text") or "", fn_name=fn_name) or "",
                "done": bool(trec.get("done", False)),
                "reward": float(trec.get("reward", 0.0)),
                "observation": trec.get("observation"),
            }
            for idx, trec in enumerate(getattr(tr, "turns", None) or ())
        ]
        n_turns = int(getattr(tr, "num_turns", 1) or 1)
        passed_any = bool(ok and rew >= 0.799999)
        passed_t0 = bool(passed_any and n_turns == 1)
        best_func_code = ""
        if passed_any:
            pass_code = turns[-1]["code"] if turns else ""
            audit = (
                run_child_verifier(
                    sys.executable, CHILD_EVAL, str(meta["task_id"]), pass_code, timeout=metal_timeout
                )
                if pass_code
                else {"reward": 0.0, "passed": 0, "total": 0, "stage": "no_code", "reason": "no_code"}
            )
            best_func_code = pass_code
            func_any = True
            if passed_t0:
                func_t0 = True
            else:
                # Check whether turn 0 was already functionally correct (e.g. correct_but_slow).
                t0_obs = str(turns[0].get("observation") or "") if turns else ""
                func_t0 = "stage=correct_but_slow" in t0_obs
        else:
            audit = {"reward": 0.0, "passed": 0, "total": 0, "stage": "no_code", "reason": "no_code"}
            best_r = -1.0
            best_func_r = -1.0
            func_t0 = False
            func_any = False
            for t in turns:
                c = t.get("code") or ""
                if not c:
                    continue
                res_t = run_child_verifier(
                    sys.executable, CHILD_EVAL, str(meta["task_id"]), c, timeout=metal_timeout
                )
                st_t = str(res_t.get("stage", ""))
                r_t = float(res_t.get("reward", 0.0))
                if st_t in ("full_pass", "correct_but_slow"):
                    func_any = True
                    if int(t.get("turn", 0)) == 0:
                        func_t0 = True
                    if r_t >= best_func_r:
                        best_func_r = r_t
                        best_func_code = c
                if r_t >= best_r:
                    best_r = r_t
                    audit = res_t
        pillar = str(meta.get("pillar") or ("vjp" if "vjp" in str(meta.get("family", "")) else "perf"))
        loss_mask = getattr(tr, "loss_mask", None)
        asst_tokens = (
            sum(1 for m in loss_mask if m)
            if loss_mask is not None
            else len(tr.completion_ids)
        )
        t0_thinking_chars = (
            int(turns[0]["thinking_chars"]) if turns else len(tr.thinking_text or "")
        )
        items.append(
            {
                "task_id": str(meta["task_id"]),
                "kind": str(meta["kind"]),
                "pillar": pillar,
                "family": str(meta["family"]),
                "fn_name": str(meta["fn_name"]),
                "has_speed_bench": bool(meta.get("has_speed_bench")),
                "reward": round(float(rew), 6),
                "passed_t0": passed_t0,
                "passed_any": passed_any,
                "functional_pass_t0": func_t0,
                "functional_pass_any": func_any,
                "best_functional_code": best_func_code,
                "n_turns": n_turns,
                "finish_reason": tr.finish_reason,
                "completion_tokens": asst_tokens,
                "thinking_chars": t0_thinking_chars,
                "final_verify": audit,
                "turns": turns,
            }
        )

    n = len(items)
    p0 = sum(1 for it in items if it["passed_t0"])
    pa = sum(1 for it in items if it["passed_any"])
    fp0 = sum(1 for it in items if it["functional_pass_t0"])
    fpa = sum(1 for it in items if it["functional_pass_any"])
    trunc = sum(1 for it in items if it["finish_reason"] in ("length", "episode_length"))
    speed_items = [it for it in items if it["has_speed_bench"]]
    speed_ratios = [
        float(it["final_verify"]["speed"]["speedup_x"])
        for it in speed_items
        if isinstance(it["final_verify"].get("speed"), dict) and it["final_verify"]["speed"].get("ok")
    ]
    by_kind: dict[str, dict[str, Any]] = {}
    for k in ("mlx", "metal"):
        sub = [it for it in items if it["kind"] == k]
        if sub:
            sp0 = sum(1 for it in sub if it["passed_t0"])
            spa = sum(1 for it in sub if it["passed_any"])
            sfpa = sum(1 for it in sub if it["functional_pass_any"])
            by_kind[k] = {
                "n": len(sub),
                "pass_t0": sp0,
                "pass_t0_ci": list(wilson_ci(sp0, len(sub))),
                "pass_any": spa,
                "pass_any_ci": list(wilson_ci(spa, len(sub))),
                "functional_pass_any": sfpa,
                "mean_turns": round(sum(it["n_turns"] for it in sub) / len(sub), 2),
                "mean_tokens": round(sum(it["completion_tokens"] for it in sub) / len(sub), 1),
                "mean_thinking_chars": round(sum(it["thinking_chars"] for it in sub) / len(sub), 1),
            }

    by_pillar: dict[str, dict[str, Any]] = {}
    for pil in ("vjp", "perf"):
        sub = [it for it in items if it["pillar"] == pil]
        if sub:
            sp0 = sum(1 for it in sub if it["passed_t0"])
            spa = sum(1 for it in sub if it["passed_any"])
            sfpa = sum(1 for it in sub if it["functional_pass_any"])
            s_ratios = [
                float(it["final_verify"]["speed"]["speedup_x"])
                for it in sub
                if isinstance(it["final_verify"].get("speed"), dict)
                and it["final_verify"]["speed"].get("ok")
            ]
            by_pillar[pil] = {
                "n": len(sub),
                "pass_t0": sp0,
                "pass_t0_ci": list(wilson_ci(sp0, len(sub))),
                "pass_any": spa,
                "pass_any_ci": list(wilson_ci(spa, len(sub))),
                "functional_pass_any": sfpa,
                "mean_reward": round(sum(it["reward"] for it in sub) / len(sub), 4),
                "mean_turns": round(sum(it["n_turns"] for it in sub) / len(sub), 2),
                "mean_tokens": round(sum(it["completion_tokens"] for it in sub) / len(sub), 1),
                "median_speedup_x": round(float(np.median(s_ratios)), 2) if s_ratios else 0.0,
                "mean_speedup_x": round(float(np.mean(s_ratios)), 2) if s_ratios else 0.0,
            }

    return {
        "label": label,
        "split": split_name,
        "reasoning_effort": reasoning_effort,
        "thinking": thinking,
        "max_turns": max_turns,
        "max_tokens": max_tokens,
        "n": n,
        "pass_t0": p0,
        "pass_t0_rate": round(p0 / max(1, n), 4),
        "pass_t0_ci": list(wilson_ci(p0, n)),
        "pass_any": pa,
        "pass_any_rate": round(pa / max(1, n), 4),
        "pass_any_ci": list(wilson_ci(pa, n)),
        "functional_pass_t0": fp0,
        "functional_pass_any": fpa,
        "mean_reward": round(sum(it["reward"] for it in items) / max(1, n), 4),
        "mean_turns": round(sum(it["n_turns"] for it in items) / max(1, n), 2),
        "truncated": trunc,
        "mean_tokens": round(sum(it["completion_tokens"] for it in items) / max(1, n), 1),
        "mean_thinking_chars": round(sum(it["thinking_chars"] for it in items) / max(1, n), 1),
        "speed_bench_n": len(speed_items),
        "speed_bench_passed": sum(1 for it in speed_items if it["passed_any"]),
        "speed_bench_functional": sum(1 for it in speed_items if it["functional_pass_any"]),
        "speed_ratios": speed_ratios,
        "by_kind": by_kind,
        "by_pillar": by_pillar,
        "wall_s": round(wall_s, 2),
        "verify_s": round(ver_s, 2),
        "n_env_errors": n_errs,
        "items": items,
    }


def _run_retention_child(task_id: str, code: str) -> dict[str, Any]:
    driver = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(HERE.parent)!r})\n"
        "from metal_rlvr.tasks_retention import get_retention_tasks\n"
        "tmap = {t.task_id: t for t in get_retention_tasks()}\n"
        "t = tmap[sys.argv[1]]\n"
        "code = sys.stdin.read()\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(code, '<ret>', 'exec'), ns, ns)\n"
        "    t.tests(ns[t.fn_name])\n"
        "    print(json.dumps({'passed': True, 'reason': 'ok'}))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'passed': False, 'reason': f'{type(e).__name__}:{str(e)[:200]}'}))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", driver, task_id],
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
        return {"passed": False, "reason": "timeout>5.0s"}
    if proc.returncode != 0:
        err_txt = err_b.decode("utf-8", errors="replace").strip()[-200:]
        return {"passed": False, "reason": f"rc={proc.returncode}:{err_txt}"}
    lines = [ln for ln in out_b.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {"passed": False, "reason": "empty"}


def eval_retention(
    model: Any,
    tokenizer: Any,
    config: Any,
    *,
    init_adapter: str | Path | None = None,
    base_arch: str | None = None,
    reasoning_effort: str | None = None,
    thinking: str | None = None,
    max_tokens: int = 2048,
    batch_size: int = 6,
    label: str = "base",
) -> dict[str, Any]:
    rtasks = get_retention_tasks()
    prompts = [
        {"id": t.task_id, "prompt": t.prompt, "meta": {"task_id": t.task_id, "fn_name": t.fn_name}}
        for t in rtasks
    ]
    t0 = time.perf_counter()
    ev_res = eval_rl_model(
        model,
        tokenizer,
        config,
        prompts=prompts,
        reward_fn=lambda _meta, _traj: 0.0,
        config=RLConfig(
            eval_only=True,
            init_adapter=str(init_adapter) if init_adapter is not None else None,
            group_size=1,
            max_completion_tokens=max_tokens,
            rollout_batch_size=batch_size,
            temperature=0.0,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            apply_chat_template=True,
        ),
        base_arch=base_arch,
    )
    trajs = ev_res["trajectories"]
    wall_s = time.perf_counter() - t0
    mx.synchronize()
    mx.clear_cache()

    items = []
    passed = 0
    for t, tr in zip(rtasks, trajs):
        code = extract_python_code(tr.answer_text or "", fn_name=t.fn_name)
        res = _run_retention_child(t.task_id, code) if code else {"passed": False, "reason": "no_code"}
        ok = bool(res.get("passed"))
        passed += int(ok)
        items.append(
            {
                "task_id": t.task_id,
                "fn_name": t.fn_name,
                "passed": ok,
                "reason": res.get("reason", ""),
                "finish_reason": tr.finish_reason,
                "completion_tokens": len(tr.completion_ids),
                "thinking_chars": len(tr.thinking_text or ""),
                "code": code or "",
            }
        )
    n = len(items)
    return {
        "label": label,
        "split": "retention_python",
        "reasoning_effort": reasoning_effort,
        "thinking": thinking,
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "pass_ci": list(wilson_ci(passed, n)),
        "mean_tokens": round(sum(it["completion_tokens"] for it in items) / n, 1),
        "mean_thinking_chars": round(sum(it["thinking_chars"] for it in items) / n, 1),
        "wall_s": round(wall_s, 2),
        "items": items,
    }


def load_exported_split(data_dir: str | Path, split: str) -> list[dict[str, Any]]:
    """Export fresh split JSONLs if missing or out of sync with task_registry, then load."""
    p = Path(data_dir) / f"{split}.jsonl"
    expected_split = "rl_train" if split == "train" else split
    expected_ids = [tid for tid, t in task_map().items() if t.split == expected_split]
    needs_export = not p.is_file()
    if not needs_export:
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if [r.get("id") for r in rows] != expected_ids:
            needs_export = True
    if needs_export:
        export_prompts_jsonl(data_dir)
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def summarize_split(res: dict[str, Any]) -> str:
    """Format a compact one-line summary for a multi-turn eval result."""
    pil_parts = []
    for pil, pv in (res.get("by_pillar") or {}).items():
        spd = f" spd={pv['median_speedup_x']:.2f}x" if pv.get("median_speedup_x") else ""
        pil_parts.append(f"{pil}:{pv['pass_t0']}->{pv['pass_any']}/{pv['n']}{spd}")
    pil_txt = " ".join(pil_parts)
    return (
        f"{res['label']} {res['split']}: "
        f"pass@1={res['pass_t0']}/{res['n']} ({100 * res['pass_t0_rate']:.1f}%, CI={res['pass_t0_ci']}) "
        f"pass@mt({res['max_turns']})={res['pass_any']}/{res['n']} ({100 * res['pass_any_rate']:.1f}%, CI={res['pass_any_ci']}) "
        f"func@mt={res['functional_pass_any']}/{res['n']} [{pil_txt}] "
        f"r={res['mean_reward']:.4f} turns={res['mean_turns']} "
        f"think_ch={res['mean_thinking_chars']:.0f} wall={res['wall_s']:.1f}s"
    )


def eval_suite(
    model_path: str,
    *,
    data_dir: str | Path,
    work_dir: str | Path,
    controls: dict[str, Any],
    adapter_path: str | Path | None,
    label: str,
    eval_ood: bool = True,
    n_seeds: int = 1,
    batch_size: int = 6,
) -> dict[str, Any]:
    """Load ``model_path`` once and evaluate ``dev``, optional ``test_ood``, and ``retention``."""
    import gc

    from gmlx import load_model

    data_p = Path(data_dir)
    work_p = Path(work_dir)
    work_p.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(4 * 1024 * 1024 * 1024)
    model, cfg, tok = load_model(model_path)
    model.eval()
    mx.synchronize()
    out: dict[str, Any] = {}
    base_arch = controls.get("arch") or None
    effort = controls.get("reasoning_effort")
    thinking = controls.get("thinking")
    try:
        dev_prompts = load_exported_split(data_p, "dev")
        out["dev"] = eval_multiturn_split(
            model,
            tok,
            cfg,
            "dev",
            dev_prompts,
            init_adapter=adapter_path,
            base_arch=base_arch,
            reasoning_effort=effort,
            thinking=thinking,
            max_turns=3,
            max_tokens=4096,
            max_obs_tokens=512,
            batch_size=batch_size,
            greedy=True,
            label=label,
        )
        (work_p / f"{label}_dev.json").write_text(json.dumps(out["dev"], indent=2), encoding="utf-8")
        print(summarize_split(out["dev"]), flush=True)

        if eval_ood:
            ood_prompts = load_exported_split(data_p, "test_ood")
            out["test_ood"] = eval_multiturn_split(
                model,
                tok,
                cfg,
                "test_ood",
                ood_prompts,
                init_adapter=adapter_path,
                base_arch=base_arch,
                reasoning_effort=effort,
                thinking=thinking,
                max_turns=3,
                max_tokens=4096,
                max_obs_tokens=512,
                batch_size=batch_size,
                greedy=True,
                label=label,
                rollouts_out=work_p / f"{label}_test_ood_rollouts.jsonl",
                metrics_out=work_p / f"{label}_test_ood_metrics.jsonl",
            )
            (work_p / f"{label}_test_ood.json").write_text(
                json.dumps(out["test_ood"], indent=2), encoding="utf-8"
            )
            print(summarize_split(out["test_ood"]), flush=True)

            if n_seeds > 1:
                sampled_runs = []
                for sd in (101, 202, 303)[:n_seeds]:
                    r_s = eval_multiturn_split(
                        model,
                        tok,
                        cfg,
                        f"test_ood_s{sd}",
                        ood_prompts,
                        init_adapter=adapter_path,
                        base_arch=base_arch,
                        reasoning_effort=effort,
                        thinking=thinking,
                        max_turns=3,
                        max_tokens=4096,
                        max_obs_tokens=512,
                        batch_size=batch_size,
                        greedy=False,
                        temperature=0.6,
                        top_p=1.0,
                        seed=sd,
                        label=f"{label}_s{sd}",
                    )
                    (work_p / f"{label}_test_ood_s{sd}.json").write_text(
                        json.dumps(r_s, indent=2), encoding="utf-8"
                    )
                    print(summarize_split(r_s), flush=True)
                    sampled_runs.append(r_s)
                out["test_ood_sampled"] = sampled_runs

        out["retention"] = eval_retention(
            model,
            tok,
            cfg,
            init_adapter=adapter_path,
            base_arch=base_arch,
            reasoning_effort=effort,
            thinking=thinking,
            max_tokens=2048,
            batch_size=batch_size,
            label=label,
        )
        (work_p / f"{label}_retention.json").write_text(
            json.dumps(out["retention"], indent=2), encoding="utf-8"
        )
        ret = out["retention"]
        print(
            f"{label} retention: pass@1={ret['passed']}/{ret['n']} "
            f"({100 * ret['pass_rate']:.1f}%, CI={ret['pass_ci']}) "
            f"think_ch={ret['mean_thinking_chars']:.0f} wall={ret['wall_s']:.1f}s",
            flush=True,
        )
    finally:
        del model, cfg, tok
        gc.collect()
        mx.clear_cache()
    return out
