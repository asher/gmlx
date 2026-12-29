"""Persistent JSONL multi-turn compile-test-optimize environment worker.

Returns only raw compiler, runtime, test, invariant, or GPU timing diagnostics on
failed turns (no hand-crafted rubric hints). Serializes GPU child verifiers by
default (`ENV_VERIFIER_WORKERS=1`) so GPU speed benchmarks never contend with each
other or double transient memory beside the resident LLM.

Reward schedule (summed across episode turns):
- Intermediate failed turn (turn < max_turns - 1 and not truncated):
  done=False, reward=0.0, observation=<raw diagnostic>
- Full pass (verifier reward == 1.0, including speed target when configured):
  done=True, reward=1.00 (turn 0), 0.94 (turn 1), 0.88 (turn 2), ... (floored at 0.80)
- Terminal failure (turn == max_turns - 1 or finish_reason == "length"):
  done=True, with a clean advantage hierarchy strictly below 0.80:
  - broken / partial / invariant-fail: min(0.45, 0.50 * best_raw_score) in [0.00, 0.45]
  - functionally correct but slow (stage == "correct_but_slow"):
    smoothly mapped from verifier [0.50, 0.98] into [0.55, 0.78]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from metal_rlvr.verifier import extract_python_code, run_child_verifier  # noqa: E402

CHILD_SCRIPT = os.path.join(HERE, "child_eval.py")
METAL_TIMEOUT = float(os.environ.get("METAL_VERIFIER_TIMEOUT", "18.0"))
MAX_WORKERS = int(os.environ.get("ENV_VERIFIER_WORKERS", "1"))
MAX_OBS_CHARS = int(os.environ.get("ENV_MAX_OBS_CHARS", "950"))


def compute_terminal_reward(cur_best: float, best_slow_score: float) -> float:
    """Map terminal non-full_pass episode outcomes to a cliff-free reward < 0.80."""
    if best_slow_score >= 0.0:
        slow_frac = max(0.0, min(1.0, (best_slow_score - 0.50) / 0.48))
        return round(0.55 + 0.23 * slow_frac, 6)
    return round(min(0.45, 0.50 * max(0.0, cur_best)), 6)


def _clean_ascii(text: str, limit: int) -> str:
    cleaned = text.encode("ascii", errors="replace").decode("ascii").strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3] + "..."
    return cleaned


def _format_raw_observation(fn_name: str, res: dict, code_missing: bool) -> str:
    if code_missing:
        return (
            f"Verification failed: no Python code block defining `{fn_name}` was found. "
            f"Return the complete implementation of `{fn_name}` inside one ```python ... ``` block."
        )
    st = str(res.get("stage", "failed"))
    passed = int(res.get("passed", 0))
    total = int(res.get("total", 0))
    reason = _clean_ascii(str(res.get("reason", "unknown")), MAX_OBS_CHARS - 190)
    obs = (
        f"Verification failed (stage={st}, passed={passed}/{total}).\n"
        f"Diagnostic: {reason}\n"
        f"Fix `{fn_name}` and return the complete corrected code in one ```python ... ``` block."
    )
    return _clean_ascii(obs, MAX_OBS_CHARS)


def _eval_one(item: dict) -> tuple[dict, bool]:
    meta = item.get("meta") or {}
    task_id = meta.get("task_id")
    fn_name = meta.get("fn_name")
    if not task_id or not fn_name:
        return {
            "reward": 0.0,
            "passed": 0,
            "total": 0,
            "stage": "missing_meta",
            "reason": "missing_meta",
        }, True
    text = item.get("answer_text") or ""
    code = extract_python_code(text, fn_name=fn_name)
    if not code:
        return {
            "reward": 0.0,
            "passed": 0,
            "total": 0,
            "stage": "no_code",
            "reason": "no_code",
        }, True
    res = run_child_verifier(sys.executable, CHILD_SCRIPT, str(task_id), code, timeout=METAL_TIMEOUT)
    return res, False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent JSONL verifier worker for metal_rlvr.")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=int(os.environ.get("ENV_MAX_TURNS", "3")),
        help="Maximum assistant turns per episode (must match gmlx rl --max-turns).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help="Concurrent child verifier processes (default 1 to avoid GPU timing contention).",
    )
    args = parser.parse_args(argv)
    max_turns = max(1, int(args.max_turns))
    n_workers = max(1, int(args.workers))

    best_scores: dict[str, float] = {}
    best_slow: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for line in sys.stdin:
            stripped = line.strip()
            if not stripped:
                continue
            req = json.loads(stripped)
            rtype = req.get("type")
            if rtype == "close_episodes":
                for eid in req.get("episode_ids") or []:
                    best_scores.pop(str(eid), None)
                    best_slow.pop(str(eid), None)
                continue
            if rtype != "step":
                continue

            items = req.get("items") or []
            eval_results = list(pool.map(_eval_one, items))

            observations: list[str] = []
            dones: list[bool] = []
            rewards: list[float] = []
            roles: list[str] = []
            errors: list[None] = []

            for item, (res, code_missing) in zip(items, eval_results):
                ep_id = str(item.get("episode_id", ""))
                turn = int(item.get("turn", 0))
                finish_reason = str(item.get("finish_reason") or "")
                meta = item.get("meta") or {}
                fn_name = str(meta.get("fn_name") or "solution")

                score = float(res.get("reward", 0.0))
                stage = str(res.get("stage", ""))
                cur_best = max(best_scores.get(ep_id, 0.0), score)
                best_scores[ep_id] = cur_best
                cur_slow = best_slow.get(ep_id, -1.0)
                if stage == "correct_but_slow":
                    cur_slow = max(cur_slow, score)
                    best_slow[ep_id] = cur_slow

                is_full_pass = score >= 0.999999
                is_terminal = is_full_pass or finish_reason == "length" or turn >= (max_turns - 1)

                if is_full_pass:
                    ep_reward = round(max(0.80, 1.00 - 0.06 * turn), 6)
                    best_scores.pop(ep_id, None)
                    best_slow.pop(ep_id, None)
                    observations.append("")
                    dones.append(True)
                    rewards.append(ep_reward)
                elif is_terminal:
                    ep_reward = compute_terminal_reward(cur_best, cur_slow)
                    best_scores.pop(ep_id, None)
                    best_slow.pop(ep_id, None)
                    observations.append("")
                    dones.append(True)
                    rewards.append(ep_reward)
                else:
                    observations.append(_format_raw_observation(fn_name, res, code_missing))
                    dones.append(False)
                    rewards.append(0.0)

                roles.append("user")
                errors.append(None)

            sys.stdout.write(
                json.dumps(
                    {
                        "observations": observations,
                        "dones": dones,
                        "rewards": rewards,
                        "roles": roles,
                        "errors": errors,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
