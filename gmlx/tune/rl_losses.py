"""Pure float32 RLVR advantages, Dr.GRPO loss, and right-padded micro-batching."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

if TYPE_CHECKING:
    from gmlx.gen.rollout import RolloutTrajectory


@dataclass
class MicroBatch:
    traj_indices: list[int]
    input_ids: mx.array
    positions: mx.array
    next_ids: mx.array
    token_advantages: mx.array
    token_rollout_logprobs: mx.array
    traj_slices: list[tuple[int, int, int]]


def dr_grpo_advantages(
    rewards: Sequence[float],
    kept: Sequence[bool],
    group_ids: Sequence[int],
) -> tuple[list[float], int, float]:
    """Centered group advantages ``A_i = r_i - mean(r_g)`` over non-masked
    trajectories.

    Returns ``(advantages, n_kept, zero_var_group_frac)``. Groups with 0 kept
    items are skipped; groups with 1 kept item get ``A_i = 0.0`` and count as
    zero-variance.
    """
    n = len(rewards)
    if len(kept) != n or len(group_ids) != n:
        raise ValueError("rewards, kept, and group_ids must have equal length")
    groups: dict[int, list[int]] = defaultdict(list)
    for i, gid in enumerate(group_ids):
        groups[gid].append(i)

    adv = [0.0] * n
    n_kept = 0
    zero_var_groups = 0
    active_groups = 0
    for members in groups.values():
        s_g = [i for i in members if kept[i]]
        if not s_g:
            continue
        active_groups += 1
        n_kept += len(s_g)
        if len(s_g) == 1:
            zero_var_groups += 1
            continue
        mean_r = sum(float(rewards[i]) for i in s_g) / len(s_g)
        vals = [float(rewards[i]) - mean_r for i in s_g]
        if all(v == 0.0 for v in vals):
            zero_var_groups += 1
        for i, v in zip(s_g, vals):
            adv[i] = v
    zero_var_frac = (
        float(zero_var_groups) / float(active_groups) if active_groups > 0 else 1.0
    )
    return adv, n_kept, zero_var_frac


def dr_grpo_loss(
    logp: mx.array,
    token_advantages: mx.array,
    *,
    n_kept: int,
    max_completion_tokens: int,
) -> mx.array:
    """On-policy Dr.GRPO loss with global denominator ``n_kept * max_completion_tokens``."""
    denom = float(max(n_kept, 1) * max(max_completion_tokens, 1))
    return -mx.sum(logp.astype(mx.float32) * token_advantages.astype(mx.float32)) / denom


def build_microbatches(
    trajs: Sequence[RolloutTrajectory],
    advantages: Sequence[float],
    kept: Sequence[bool],
    *,
    micro_batch: int = 1,
    skip_zero_adv: bool = True,
    pad_token_id: int = 0,
) -> list[MicroBatch]:
    """Filter, length-sort, and right-pad trajectories into micro-batches.

    ``input_ids`` keeps the final completion token so ``T = max_b(P_b + L_b)``.
    ``gather_positions`` flattens ``hidden[:, :-1, :]``, so row ``b`` uses flat
    stride ``T - 1``: index ``b * (T - 1) + (P_b - 1 + k)`` predicts
    ``completion_ids[k]``.
    """
    if micro_batch < 1:
        raise ValueError(f"micro_batch must be >= 1, got {micro_batch}")
    active: list[int] = []
    for i, t in enumerate(trajs):
        if not kept[i]:
            continue
        if not t.completion_ids or not any(t.loss_mask):
            continue
        if skip_zero_adv and advantages[i] == 0.0:
            continue
        active.append(i)

    active.sort(key=lambda i: len(trajs[i].prompt_ids) + len(trajs[i].completion_ids))

    batches: list[MicroBatch] = []
    for s in range(0, len(active), micro_batch):
        chunk = active[s : s + micro_batch]
        t_max = max(
            len(trajs[i].prompt_ids) + len(trajs[i].completion_ids) for i in chunk
        )
        rows: list[list[int]] = []
        positions: list[int] = []
        next_ids: list[int] = []
        tok_advs: list[float] = []
        tok_rlps: list[float] = []
        traj_slices: list[tuple[int, int, int]] = []
        stride = t_max - 1
        for b, idx in enumerate(chunk):
            t = trajs[idx]
            p_len = len(t.prompt_ids)
            if p_len < 1:
                raise ValueError(
                    f"trajectory {idx} has empty prompt_ids; at least 1 prompt token is required"
                )
            if not (len(t.completion_ids) == len(t.loss_mask) == len(t.rollout_logprobs)):
                raise ValueError(
                    f"trajectory {idx} has mismatched lengths: "
                    f"completion_ids={len(t.completion_ids)}, "
                    f"loss_mask={len(t.loss_mask)}, "
                    f"rollout_logprobs={len(t.rollout_logprobs)}"
                )
            seq = list(t.prompt_ids) + list(t.completion_ids)
            if len(seq) < t_max:
                seq.extend([pad_token_id] * (t_max - len(seq)))
            rows.append(seq)
            start = len(positions)
            adv_i = float(advantages[idx])
            for k, (tok, m, rlp) in enumerate(
                zip(t.completion_ids, t.loss_mask, t.rollout_logprobs)
            ):
                if m:
                    positions.append(b * stride + (p_len - 1 + k))
                    next_ids.append(int(tok))
                    tok_advs.append(adv_i)
                    tok_rlps.append(float(rlp))
            traj_slices.append((idx, start, len(positions)))
        if not positions:
            continue
        batches.append(
            MicroBatch(
                traj_indices=list(chunk),
                input_ids=mx.array(rows, dtype=mx.int32),
                positions=mx.array(positions, dtype=mx.int32),
                next_ids=mx.array(next_ids, dtype=mx.int32),
                token_advantages=mx.array(tok_advs, dtype=mx.float32),
                token_rollout_logprobs=mx.array(tok_rlps, dtype=mx.float32),
                traj_slices=traj_slices,
            )
        )
    return batches
