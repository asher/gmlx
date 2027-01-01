"""Isolated child-process verifier entrypoint for one task.

Writes structured JSON to the dedicated result file passed as argv[2] and exits
via os._exit(0) so candidate stdout prints or atexit hooks can never forge rewards.
"""

from __future__ import annotations

import json
import os
import sys

import mlx.core as mx

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from metal_rlvr.task_registry import task_map  # noqa: E402
from metal_rlvr.verifier import evaluate_metal_task  # noqa: E402


def _write_result(result_path: str | None, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=True) + "\n"
    if result_path:
        with open(result_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def main() -> int:
    result_path = sys.argv[2] if len(sys.argv) >= 3 else None
    if len(sys.argv) < 2:
        _write_result(result_path, {"reward": 0.0, "stage": "bad_args", "reason": "missing task_id"})
        os._exit(0)
    task_id = sys.argv[1]
    tmap = task_map()
    task = tmap.get(task_id)
    if task is None:
        _write_result(
            result_path,
            {"reward": 0.0, "stage": "unknown_task", "reason": f"unknown task {task_id}"},
        )
        os._exit(0)
    code = sys.stdin.read()
    if not mx.metal.is_available() or os.environ.get("KQUANT_FORCE_CPU"):
        res = {
            "reward": 0.0,
            "passed": 0,
            "total": 0,
            "stage": "metal_unavailable",
            "reason": "Metal GPU is unavailable",
        }
    else:
        mx.set_default_device(mx.gpu)
        res = evaluate_metal_task(task, code)
    _write_result(result_path, res)
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
