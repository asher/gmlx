"""Pure float32 RLVR advantages, overlong handling, objectives, and micro-batching."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx

if TYPE_CHECKING:
    from gmlx.gen.rollout import RolloutTrajectory

_SUPPORTED_ALGOS = ("dr_grpo", "grpo", "dapo")
_EPS = 1e-8


@dataclass
class MicroBatch:
    traj_indices: list[int]
    input_ids: mx.array
    positions: mx.array
    next_ids: mx.array
    token_advantages: mx.array
    token_rollout_logprobs: mx.array
    token_inv_lengths: mx.array
    traj_slices: list[tuple[int, int, int]]


def apply_overlong_handling(
    trajs: Sequence[RolloutTrajectory],
    rewards: Sequence[float],
    reward_valid: Sequence[bool],
    *,
    handling: str,
    max_completion_tokens: int,
    overlong_buffer: int = 256,
    overlong_max_penalty: float = 1.0,
) -> tuple[list[float], list[bool], int]:
    """Apply truncation policy and return ``(adjusted_rewards, kept, n_truncated)``.

    Zeros ``traj.loss_mask`` on every non-kept trajectory. Under
    ``soft_penalty``, ramps linearly over ``(L_max - L_buf, L_max]`` across
    all completions (both ``stop`` and ``length``).
    """
    if handling not in ("mask", "soft_penalty", "keep"):
        raise ValueError(
            f"overlong_handling must be 'mask', 'soft_penalty', or 'keep', "
            f"got {handling!r}"
        )
    if handling == "soft_penalty" and int(overlong_buffer) < 1:
        raise ValueError(
            f"overlong_buffer must be >= 1 for soft_penalty, got {overlong_buffer}"
        )
    adj_rewards: list[float] = []
    kept: list[bool] = []
    truncated = 0
    l_max = int(max_completion_tokens)
    l_buf = int(overlong_buffer)
    max_pen = float(overlong_max_penalty)
    start_ramp = l_max - l_buf

    for traj, r, ok in zip(trajs, rewards, reward_valid):
        is_trunc = traj.finish_reason == "length"
        if is_trunc:
            truncated += 1
        r_out = float(r)
        if handling == "mask":
            keep_i = bool(ok and not is_trunc)
        elif handling == "keep":
            keep_i = bool(ok)
        else:
            keep_i = bool(ok)
            length = len(traj.completion_ids)
            frac = min(1.0, max(0.0, (length - start_ramp) / float(l_buf)))
            r_out = r_out - max_pen * frac
        if not keep_i:
            traj.loss_mask = [0] * len(traj.completion_ids)
        adj_rewards.append(r_out)
        kept.append(keep_i)
    return adj_rewards, kept, truncated


def compute_group_advantages(
    rewards: Sequence[float],
    kept: Sequence[bool],
    group_ids: Sequence[int],
    *,
    algo: str,
    norm_adv: bool | None = None,
) -> tuple[list[float], int, float]:
    """Compute within-group advantages for ``dr_grpo``, ``grpo``, or ``dapo``.

    Returns ``(advantages, n_kept, zero_var_group_frac)``. Groups with 0 kept
    items are skipped; groups with 1 kept item or zero variance get ``A_i = 0``
    and count toward ``zero_var_group_frac`` while remaining in ``n_kept``.
    """
    if algo not in _SUPPORTED_ALGOS:
        raise ValueError(
            f"unsupported algo {algo!r}; expected one of {_SUPPORTED_ALGOS}"
        )
    use_std = (algo != "dr_grpo") if norm_adv is None else bool(norm_adv)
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
        first_r = float(rewards[s_g[0]])
        if all(float(rewards[i]) == first_r for i in s_g):
            zero_var_groups += 1
            continue
        mean_r = sum(float(rewards[i]) for i in s_g) / len(s_g)
        centered = [float(rewards[i]) - mean_r for i in s_g]
        if use_std:
            var_r = sum(v * v for v in centered) / len(s_g)
            denom = math.sqrt(var_r) + _EPS
            vals = [v / denom for v in centered]
        else:
            vals = centered
        for i, v in zip(s_g, vals):
            adv[i] = v
    zero_var_frac = (
        float(zero_var_groups) / float(active_groups) if active_groups > 0 else 1.0
    )
    return adv, n_kept, zero_var_frac


def dr_grpo_advantages(
    rewards: Sequence[float],
    kept: Sequence[bool],
    group_ids: Sequence[int],
) -> tuple[list[float], int, float]:
    """Centered group advantages ``A_i = r_i - mean(r_g)`` over non-masked
    trajectories."""
    return compute_group_advantages(
        rewards, kept, group_ids, algo="dr_grpo", norm_adv=False
    )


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


def _normalize_rlvr(
    per_tok: mx.array,
    *,
    algo: str,
    n_kept: int,
    max_completion_tokens: int,
    total_kept_tokens: int,
    token_inv_lengths: mx.array | None,
) -> mx.array:
    if algo == "dr_grpo":
        denom = float(max(n_kept, 1) * max(max_completion_tokens, 1))
        return mx.sum(per_tok) / denom
    if algo == "grpo":
        if token_inv_lengths is None:
            raise ValueError("grpo normalization requires token_inv_lengths")
        denom = float(max(n_kept, 1))
        return mx.sum(per_tok * token_inv_lengths.astype(mx.float32)) / denom
    if algo == "dapo":
        denom = float(max(total_kept_tokens, 1))
        return mx.sum(per_tok) / denom
    raise ValueError(f"unsupported algo {algo!r}; expected one of {_SUPPORTED_ALGOS}")


def rlvr_loss(
    logp: mx.array,
    token_advantages: mx.array,
    *,
    old_logp: mx.array,
    rollout_logp: mx.array,
    algo: str,
    n_kept: int,
    max_completion_tokens: int,
    total_kept_tokens: int,
    token_inv_lengths: mx.array | None = None,
    tis_cap: float | None = 2.0,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    ref_logp: mx.array | None = None,
    kl_beta: float = 0.0,
    entropy: mx.array | None = None,
    entropy_coef: float = 0.0,
) -> mx.array:
    """Combined RLVR objective with TIS (policy term only), asymmetric PPO
    clipping, Schulman ``k_3`` KL, and subtracted token entropy bonus."""
    logp_f = logp.astype(mx.float32)
    adv_f = mx.stop_gradient(token_advantages.astype(mx.float32))
    old_f = mx.stop_gradient(old_logp.astype(mx.float32))
    rollout_f = mx.stop_gradient(rollout_logp.astype(mx.float32))

    rho = mx.exp(mx.clip(logp_f - old_f, -20.0, 20.0))
    rho_clip = mx.clip(rho, 1.0 - float(clip_low), 1.0 + float(clip_high))
    pg_raw = mx.minimum(rho * adv_f, rho_clip * adv_f)

    if tis_cap is not None and float(tis_cap) > 0.0:
        w_tis = mx.stop_gradient(
            mx.minimum(mx.exp(mx.clip(old_f - rollout_f, -20.0, 20.0)), float(tis_cap))
        )
        ell = w_tis * pg_raw
    else:
        ell = pg_raw

    per_tok = -ell
    if float(kl_beta) > 0.0:
        if ref_logp is None:
            raise ValueError("kl_beta > 0 requires ref_logp")
        delta = mx.clip(mx.stop_gradient(ref_logp.astype(mx.float32)) - logp_f, -10.0, 10.0)
        kl_tok = mx.exp(delta) - delta - 1.0
        per_tok = per_tok + float(kl_beta) * kl_tok
    if float(entropy_coef) > 0.0:
        if entropy is None:
            raise ValueError("entropy_coef > 0 requires entropy")
        per_tok = per_tok - float(entropy_coef) * entropy.astype(mx.float32)

    return _normalize_rlvr(
        per_tok,
        algo=algo,
        n_kept=n_kept,
        max_completion_tokens=max_completion_tokens,
        total_kept_tokens=total_kept_tokens,
        token_inv_lengths=token_inv_lengths,
    )


def rlvr_token_stats(
    logp: mx.array,
    token_advantages: mx.array,
    *,
    old_logp: mx.array,
    rollout_logp: mx.array,
    algo: str,
    n_kept: int,
    max_completion_tokens: int,
    total_kept_tokens: int,
    token_inv_lengths: mx.array | None = None,
    tis_cap: float | None = 2.0,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    ref_logp: mx.array | None = None,
    entropy: mx.array | None = None,
) -> tuple[float, float, float, int, int, int]:
    """Return ``(pg_loss_contrib, kl_sum, ent_sum, clipped_cnt, tis_clipped_cnt, n_tok)``."""
    n_tok = int(logp.shape[0])
    if n_tok == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0
    logp_f = logp.astype(mx.float32)
    adv_f = token_advantages.astype(mx.float32)
    old_f = old_logp.astype(mx.float32)
    rollout_f = rollout_logp.astype(mx.float32)

    rho = mx.exp(mx.clip(logp_f - old_f, -20.0, 20.0))
    lo = 1.0 - float(clip_low)
    hi = 1.0 + float(clip_high)
    rho_clip = mx.clip(rho, lo, hi)
    pg_raw = mx.minimum(rho * adv_f, rho_clip * adv_f)
    clipped = mx.sum(
        ((adv_f > 0.0) & (rho > hi)) | ((adv_f < 0.0) & (rho < lo))
    )

    if tis_cap is not None and float(tis_cap) > 0.0:
        cap = float(tis_cap)
        raw_tis = mx.exp(mx.clip(old_f - rollout_f, -20.0, 20.0))
        tis_clipped = mx.sum(raw_tis > cap)
        w_tis = mx.minimum(raw_tis, cap)
        ell = w_tis * pg_raw
    else:
        tis_clipped = mx.array(0)
        ell = pg_raw

    pg_contrib = _normalize_rlvr(
        -ell,
        algo=algo,
        n_kept=n_kept,
        max_completion_tokens=max_completion_tokens,
        total_kept_tokens=total_kept_tokens,
        token_inv_lengths=token_inv_lengths,
    )
    if ref_logp is not None:
        delta = mx.clip(ref_logp.astype(mx.float32) - logp_f, -10.0, 10.0)
        kl_sum = mx.sum(mx.exp(delta) - delta - 1.0)
    else:
        kl_sum = mx.array(0.0, dtype=mx.float32)
    ent_sum = (
        mx.sum(entropy.astype(mx.float32))
        if entropy is not None
        else mx.array(0.0, dtype=mx.float32)
    )
    mx.eval(pg_contrib, kl_sum, ent_sum, clipped, tis_clipped)
    return (
        float(pg_contrib.item()),
        float(kl_sum.item()),
        float(ent_sum.item()),
        int(clipped.item()),
        int(tis_clipped.item()),
        n_tok,
    )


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
        tok_inv_lens: list[float] = []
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
            inv_len = 1.0 / float(max(sum(1 for m in t.loss_mask if m), 1))
            for k, (tok, m, rlp) in enumerate(
                zip(t.completion_ids, t.loss_mask, t.rollout_logprobs)
            ):
                if m:
                    positions.append(b * stride + (p_len - 1 + k))
                    next_ids.append(int(tok))
                    tok_advs.append(adv_i)
                    tok_rlps.append(float(rlp))
                    tok_inv_lens.append(inv_len)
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
                token_inv_lengths=mx.array(tok_inv_lens, dtype=mx.float32),
                traj_slices=traj_slices,
            )
        )
    return batches
