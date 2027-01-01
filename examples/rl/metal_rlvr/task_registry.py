"""Unified registry and JSONL exporter for SFT Train (140), RLVR Train (180), Dev (10), and Locked OOD Test (36) tasks.

Two high-headroom Apple Silicon Metal pillars (183 tasks each, 366 total):
- Pillar 1 (vjp): Fused Metal autograd (@mx.custom_function + forward/backward Metal .vjp).
  70 sft_train + 90 rl_train + 5 locked dev + 18 locked test_ood.
- Pillar 2 (perf): Performance-driven Apple Silicon Metal optimization (simdgroup_matrix,
  bit-packed quant GEMVs, parallel scans/FWHT/sparse, halo stencils, causal Conv1D, FlashDecode)
  with continuous speedup rewards.
  70 sft_train + 90 rl_train + 5 locked dev + 18 locked test_ood.

All four splits (sft_train, rl_train, dev, test_ood) are strictly disjoint by task_id and fn_name.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .perf_factory_a import get_perf_factory_a_tasks
from .perf_factory_b import get_perf_factory_b_tasks
from .prompts import TaskSpec
from .tasks_perf_ood import get_perf_ood_tasks
from .tasks_perf_train import get_perf_train_and_dev_tasks
from .tasks_vjp_ood import get_vjp_ood_tasks
from .tasks_vjp_train import get_vjp_train_and_dev_tasks
from .vjp_factory import get_factory_vjp_tasks

_BASE_SFT_VJP_IDS = frozenset({
    "tr_vjp_gelu_tanh",
    "tr_vjp_geglu",
    "tr_vjp_rmsnorm_x",
    "tr_vjp_rope_half",
    "tr_vjp_ste_q8",
})

_BASE_SFT_PERF_IDS = frozenset({
    "tr_perf_sg_gemm_f32",
    "tr_perf_sg_gemm_f16",
    "tr_perf_q4_g32_gemv",
    "tr_perf_par_scan_512",
    "tr_perf_flash_decode_f4",
})


def _pillar_for(task: TaskSpec) -> str:
    return "vjp" if "vjp" in task.family else "perf"


def _interleave(a: list[TaskSpec], b: list[TaskSpec]) -> list[TaskSpec]:
    out: list[TaskSpec] = []
    for x, y in zip(a, b):
        out.append(x)
        out.append(y)
    out.extend(a[len(b) :])
    out.extend(b[len(a) :])
    return out


def _stratify_by_family(tasks: list[TaskSpec]) -> list[TaskSpec]:
    """Spread families evenly so sequential RLVR steps stay mixed across the schedule."""
    groups: dict[str, list[TaskSpec]] = {}
    for t in tasks:
        groups.setdefault(t.family, []).append(t)
    fam_order = sorted(groups, key=lambda f: (-len(groups[f]), f))
    ranked: list[tuple[float, int, int, TaskSpec]] = []
    for fam_idx, fam in enumerate(fam_order):
        bucket = groups[fam]
        n = len(bucket)
        for i, task in enumerate(bucket):
            ranked.append(((i + 0.5) / n, fam_idx, i, task))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in ranked]


def get_sft_train_tasks() -> list[TaskSpec]:
    """Return 140 Stage-1 cold-start SFT tasks (70 VJP + 70 Perf), disjoint from rl_train/dev/test_ood."""
    vjp_base = [
        replace(t, split="sft_train")
        for t in get_vjp_train_and_dev_tasks()
        if t.split == "train" and t.task_id in _BASE_SFT_VJP_IDS
    ]
    vjp_fac = [t for t in get_factory_vjp_tasks() if t.split == "sft_train"]
    perf_base = [
        replace(t, split="sft_train")
        for t in get_perf_train_and_dev_tasks()
        if t.split == "train" and t.task_id in _BASE_SFT_PERF_IDS
    ]
    perf_fac = [
        t
        for t in (*get_perf_factory_a_tasks(), *get_perf_factory_b_tasks())
        if t.split == "sft_train"
    ]
    return _interleave([*vjp_base, *vjp_fac], [*perf_base, *perf_fac])


def get_rl_train_tasks() -> list[TaskSpec]:
    """Return 180 Stage-2 RLVR tasks (90 VJP + 90 Perf), disjoint from sft_train/dev/test_ood."""
    vjp_base = [
        replace(t, split="rl_train")
        for t in get_vjp_train_and_dev_tasks()
        if t.split == "train" and t.task_id not in _BASE_SFT_VJP_IDS
    ]
    vjp_fac = [t for t in get_factory_vjp_tasks() if t.split == "rl_train"]
    perf_base = [
        replace(t, split="rl_train")
        for t in get_perf_train_and_dev_tasks()
        if t.split == "train" and t.task_id not in _BASE_SFT_PERF_IDS
    ]
    perf_fac = [
        t
        for t in (*get_perf_factory_a_tasks(), *get_perf_factory_b_tasks())
        if t.split == "rl_train"
    ]
    return _interleave(
        _stratify_by_family([*vjp_base, *vjp_fac]),
        _stratify_by_family([*perf_base, *perf_fac]),
    )


def get_train_tasks() -> list[TaskSpec]:
    """Return the 180 Stage-2 RLVR training tasks (alias for get_rl_train_tasks)."""
    return get_rl_train_tasks()


def get_dev_tasks() -> list[TaskSpec]:
    vjp = [t for t in get_vjp_train_and_dev_tasks() if t.split == "dev"]
    perf = [t for t in get_perf_train_and_dev_tasks() if t.split == "dev"]
    return [*vjp, *perf]


def get_ood_test_tasks() -> list[TaskSpec]:
    return [*get_vjp_ood_tasks(), *get_perf_ood_tasks()]


def all_tasks() -> list[TaskSpec]:
    return [*get_sft_train_tasks(), *get_rl_train_tasks(), *get_dev_tasks(), *get_ood_test_tasks()]


def task_map() -> dict[str, TaskSpec]:
    out: dict[str, TaskSpec] = {}
    seen_fns: dict[str, str] = {}
    for t in all_tasks():
        assert t.task_id not in out, f"duplicate task_id: {t.task_id}"
        assert t.fn_name not in seen_fns, (
            f"duplicate fn_name: {t.fn_name} in {t.task_id} and {seen_fns[t.fn_name]}"
        )
        out[t.task_id] = t
        seen_fns[t.fn_name] = t.task_id
    return out


def export_prompts_jsonl(out_dir: str | Path) -> dict[str, Path]:
    """Write sft_train.jsonl, train.jsonl (rl_train), dev.jsonl, and test_ood.jsonl."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    splits = {
        "sft_train": get_sft_train_tasks(),
        "train": get_rl_train_tasks(),
        "dev": get_dev_tasks(),
        "test_ood": get_ood_test_tasks(),
    }
    written: dict[str, Path] = {}
    for split_name, tasks in splits.items():
        p = out_path / f"{split_name}.jsonl"
        rows = []
        for t in tasks:
            row = {
                "id": t.task_id,
                "prompt": t.prompt,
                "meta": {
                    "task_id": t.task_id,
                    "kind": t.kind,
                    "pillar": _pillar_for(t),
                    "family": t.family,
                    "fn_name": t.fn_name,
                    "has_speed_bench": t.speed_bench is not None,
                },
            }
            if split_name == "dev":
                row["split"] = "eval"
            rows.append(json.dumps(row, ensure_ascii=True))
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        written[split_name] = p
    return written
