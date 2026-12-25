"""Antithetic seed-replayed Randomized Gradient Estimation (ES) for ``gmlx rl``.

Maintains an exact float32 master copy of every trainable parameter, handles
TinyLoRA tie groups so tied leaves receive identical perturbations and updates,
clears cached LoRA tables and recorded decode graphs on every parameter write,
and guarantees master-weight restoration via ``try ... finally``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

ES_LARGE_PARAM_WARN_THRESHOLD = 50_000


@dataclass(frozen=True)
class ESParamUnit:
    """One logical perturbation unit (a single parameter or a TinyLoRA tie group)."""

    rep_path: str
    paths: tuple[str, ...]
    shape: tuple[int, ...]


@dataclass
class ESMasterState:
    """Exact float32 master parameters and tie-aware unit layout for ES."""

    master_f32: dict[str, mx.array]
    live_dtypes: dict[str, mx.Dtype]
    units: tuple[ESParamUnit, ...]
    effective_params: int


@dataclass
class ESArmResult:
    """Scored outputs from evaluating one perturbed arm (+eps or -eps)."""

    adj_rewards: list[float]
    kept: list[bool]
    n_truncated: int = 0
    n_errors: int = 0
    completion_tokens: int = 0
    mean_completion_len: float = 0.0
    mean_turns: float = 1.0
    prefill_s: float = 0.0
    decode_s: float = 0.0


@dataclass
class ESStepResult:
    """Summary of one antithetic ES step."""

    stopped_early: bool = False
    updated: bool = False
    reward_mean: float = 0.0
    reward_std: float = 0.0
    valid_pairs: int = 0
    total_pairs: int = 0
    skipped_pairs: int = 0
    update_norm: float = 0.0
    n_truncated: int = 0
    n_errors: int = 0
    n_items: int = 0
    completion_tokens: int = 0
    mean_completion_len: float = 0.0
    mean_turns: float = 1.0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    pair_rewards: list[tuple[float, float]] = field(default_factory=list)


def clear_adapter_caches(model: Any) -> None:
    """Clear LoRA lookup tables and recorded decode graphs after parameter writes."""
    named = getattr(model, "named_modules", None)
    if named is not None:
        for _path, mod in named():
            for attr in ("_kq_tables", "_tables"):
                tbl = getattr(mod, attr, None)
                if isinstance(tbl, dict) and tbl:
                    tbl.clear()
    from gmlx.load.modules import invalidate_recorded_graphs

    invalidate_recorded_graphs()


def build_es_master_state(
    model: Any,
    *,
    tie_groups: dict[int, list[str]] | None = None,
) -> ESMasterState:
    """Build exact float32 master parameters and logical perturbation units."""
    flat_items = sorted(
        cast(list[tuple[str, mx.array]], tree_flatten(model.trainable_parameters())),
        key=lambda kv: kv[0],
    )
    if not flat_items:
        raise ValueError("ES training found no trainable parameters on model")

    live_dtypes: dict[str, mx.Dtype] = {}
    master_f32: dict[str, mx.array] = {}
    for path, arr in flat_items:
        live_dtypes[path] = arr.dtype
        master_f32[path] = mx.contiguous(arr.astype(mx.float32))

    tied_seen: set[str] = set()
    units: list[ESParamUnit] = []

    if tie_groups:
        for gid in sorted(tie_groups):
            members = tuple(sorted(p for p in tie_groups[gid] if p in master_f32))
            if not members:
                continue
            rep = members[0]
            rep_shape = tuple(int(d) for d in master_f32[rep].shape)
            rep_arr = master_f32[rep]
            for p in members[1:]:
                p_shape = tuple(int(d) for d in master_f32[p].shape)
                if p_shape != rep_shape:
                    raise ValueError(
                        f"tied TinyLoRA parameters {rep} ({rep_shape}) and "
                        f"{p} ({p_shape}) have mismatched shapes"
                    )
                master_f32[p] = rep_arr
            units.append(ESParamUnit(rep_path=rep, paths=members, shape=rep_shape))
            tied_seen.update(members)

    for path, _arr in flat_items:
        if path in tied_seen:
            continue
        shape = tuple(int(d) for d in master_f32[path].shape)
        units.append(ESParamUnit(rep_path=path, paths=(path,), shape=shape))

    units.sort(key=lambda u: u.rep_path)
    mx.eval(list(master_f32.values()))
    eff_params = sum(int(master_f32[u.rep_path].size) for u in units)
    return ESMasterState(
        master_f32=master_f32,
        live_dtypes=live_dtypes,
        units=tuple(units),
        effective_params=eff_params,
    )


def apply_es_params(
    model: Any,
    params_f32: dict[str, mx.array],
    live_dtypes: dict[str, mx.Dtype],
) -> None:
    """Copy float32 parameter dict onto live model parameters and clear caches."""
    updates: list[tuple[str, mx.array]] = []
    for path, arr in params_f32.items():
        dtype = live_dtypes[path]
        val = arr if arr.dtype == dtype else arr.astype(dtype)
        updates.append((path, val))
    model.update(tree_unflatten(updates))
    clear_adapter_caches(model)
    mx.eval(model.trainable_parameters())


def restore_es_master(model: Any, state: ESMasterState) -> None:
    """Restore exact unperturbed master weights onto live model parameters."""
    apply_es_params(model, state.master_f32, state.live_dtypes)


def sync_es_master_from_dict(
    model: Any,
    state: ESMasterState,
    loaded_f32: dict[str, mx.array],
) -> None:
    """Overwrite master float32 state from loaded checkpoint tensors and sync model."""
    missing = [p for p in state.master_f32 if p not in loaded_f32]
    if missing:
        raise ValueError(
            f"ES checkpoint is missing trainable parameter(s): {missing[:5]}"
        )
    for unit in state.units:
        rep_val = mx.contiguous(loaded_f32[unit.rep_path].astype(mx.float32))
        for p in unit.paths:
            state.master_f32[p] = rep_val
    mx.eval(list(state.master_f32.values()))
    restore_es_master(model, state)


def es_pair_seed(run_seed: int, step: int, pair_idx: int) -> int:
    """Deterministic uint32 perturbation seed for ``(run_seed, step, pair_idx)``."""
    payload = f"es:eps:{run_seed}:{step}:{pair_idx}".encode()
    digest = hashlib.blake2b(payload, digest_size=4).digest()
    return int.from_bytes(digest, "little")


def es_pair_rollout_seed(run_seed: int, step: int, pair_idx: int) -> int:
    """Deterministic CRN rollout seed shared by +eps and -eps arms of pair ``k``."""
    payload = f"es:rollout:{run_seed}:{step}:{pair_idx}".encode()
    digest = hashlib.blake2b(payload, digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def sample_unit_epsilons(
    units: Sequence[ESParamUnit], seed_k: int
) -> list[mx.array]:
    """Deterministically sample standard-normal float32 perturbations per unit."""
    n = len(units)
    if n == 0:
        return []
    base_key = mx.random.key(int(seed_k))
    if n == 1:
        keys = [base_key]
    else:
        split_keys = mx.random.split(base_key, num=n)
        keys = [split_keys[i] for i in range(n)]
    return [
        mx.random.normal(unit.shape, dtype=mx.float32, key=keys[i])
        for i, unit in enumerate(units)
    ]


def apply_es_perturbation(
    model: Any,
    state: ESMasterState,
    seed_k: int,
    *,
    sigma: float,
    sign: float,
) -> None:
    """Set live parameters to ``theta_f32 + (sign * sigma) * eps(seed_k)``."""
    scale = mx.array(float(sign) * float(sigma), dtype=mx.float32)
    eps_list = sample_unit_epsilons(state.units, seed_k)
    perturbed: dict[str, mx.array] = {}
    for unit, eps_u in zip(state.units, eps_list):
        val = state.master_f32[unit.rep_path] + scale * eps_u
        for p in unit.paths:
            perturbed[p] = val
    apply_es_params(model, perturbed, state.live_dtypes)


def symmetric_pair_rewards(
    adj_pos: Sequence[float],
    kept_pos: Sequence[bool],
    adj_neg: Sequence[float],
    kept_neg: Sequence[bool],
) -> tuple[float, float, int] | None:
    """Drop any prompt index invalid/masked in either arm and return pair means.

    Returns ``None`` if no prompt index survives in both arms.
    """
    if not (
        len(adj_pos) == len(kept_pos) == len(adj_neg) == len(kept_neg)
    ):
        raise ValueError(
            "antithetic pair arms returned mismatched item counts: "
            f"pos={len(adj_pos)}/{len(kept_pos)}, neg={len(adj_neg)}/{len(kept_neg)}"
        )
    pos_vals: list[float] = []
    neg_vals: list[float] = []
    for rp, kp, rn, kn in zip(adj_pos, kept_pos, adj_neg, kept_neg):
        if kp and kn:
            pos_vals.append(float(rp))
            neg_vals.append(float(rn))
    if not pos_vals:
        return None
    n = float(len(pos_vals))
    return sum(pos_vals) / n, sum(neg_vals) / n, len(pos_vals)


def compute_es_advantages(
    pair_rewards: Sequence[tuple[int, float, float]],
) -> tuple[list[tuple[int, float]], float, float]:
    """Compute normalized antithetic advantages ``A_k = (r_pos - r_neg) / (2 * std)``.

    Uses population standard deviation across all ``[r_pos_k, r_neg_k, ...]``
    values from valid pairs. Returns an empty advantage list when ``std == 0``
    so callers skip the step cleanly.
    """
    if not pair_rewards:
        return [], 0.0, 0.0
    all_r: list[float] = []
    for _seed_k, rp, rn in pair_rewards:
        all_r.append(float(rp))
        all_r.append(float(rn))
    mean_r = sum(all_r) / float(len(all_r))
    var_r = sum((x - mean_r) ** 2 for x in all_r) / float(len(all_r))
    std_r = math.sqrt(var_r)
    if not (math.isfinite(std_r) and std_r > 0.0):
        return [], mean_r, 0.0
    denom = 2.0 * std_r
    advs = [
        (int(seed_k), (float(rp) - float(rn)) / denom)
        for seed_k, rp, rn in pair_rewards
    ]
    return advs, mean_r, std_r


def apply_es_update(
    model: Any,
    state: ESMasterState,
    pair_advantages: Sequence[tuple[int, float]],
    *,
    lr_step: float,
) -> float:
    """Replay each ``seed_k`` once in float32 and update master and live params.

    Computes ``theta_f32 += lr_step * mean_k(A_k * eps(seed_k))`` with no extra
    ``1 / sigma`` division, keeping tied leaves identical. Returns the L2 norm
    of the applied parameter delta across logical units.
    """
    if not pair_advantages:
        restore_es_master(model, state)
        return 0.0
    m_pairs = float(len(pair_advantages))
    acc: list[mx.array] = [
        mx.zeros(unit.shape, dtype=mx.float32) for unit in state.units
    ]
    for seed_k, adv_k in pair_advantages:
        weight = mx.array(float(adv_k) / m_pairs, dtype=mx.float32)
        eps_list = sample_unit_epsilons(state.units, seed_k)
        for i, eps_u in enumerate(eps_list):
            acc[i] = acc[i] + weight * eps_u
        # Materialize per pair so update memory stays bounded to one pair even
        # for large adapters and large population sizes.
        mx.eval(*acc)

    lr_arr = mx.array(float(lr_step), dtype=mx.float32)
    sq_norm = mx.array(0.0, dtype=mx.float32)
    new_master: dict[str, mx.array] = {}
    for i, unit in enumerate(state.units):
        delta = lr_arr * acc[i]
        sq_norm = sq_norm + mx.sum(delta * delta)
        updated = state.master_f32[unit.rep_path] + delta
        for p in unit.paths:
            new_master[p] = updated

    mx.eval(sq_norm, *new_master.values())
    state.master_f32.update(new_master)
    restore_es_master(model, state)
    return float(math.sqrt(max(0.0, float(cast(float, sq_norm.item())))))


def run_es_step(
    model: Any,
    state: ESMasterState,
    *,
    step: int,
    run_seed: int,
    es_pop: int,
    es_sigma: float,
    lr_step: float,
    eval_arm_fn: Callable[[int, str, int], ESArmResult],
    should_stop: Callable[[], bool] | None = None,
) -> ESStepResult:
    """Run one full antithetic ES step across ``es_pop // 2`` pairs.

    Wraps the entire pair loop in ``try ... finally`` so master weights are
    always restored before returning or propagating any exception. Checks
    ``should_stop()`` between arms as well as between pairs.
    """
    n_pairs = int(es_pop) // 2
    res = ESStepResult(total_pairs=n_pairs)
    valid_pair_rewards: list[tuple[int, float, float]] = []
    len_sum = 0.0
    turns_sum = 0.0
    arms_run = 0

    def _accum_arm(arm: ESArmResult) -> None:
        nonlocal len_sum, turns_sum, arms_run
        arms_run += 1
        res.n_truncated += int(arm.n_truncated)
        res.n_errors += int(arm.n_errors)
        res.n_items += len(arm.adj_rewards)
        res.completion_tokens += int(arm.completion_tokens)
        res.prefill_s += float(arm.prefill_s)
        res.decode_s += float(arm.decode_s)
        len_sum += float(arm.mean_completion_len)
        turns_sum += float(arm.mean_turns)

    try:
        for k in range(n_pairs):
            if should_stop is not None and should_stop():
                res.stopped_early = True
                break
            seed_k = es_pair_seed(run_seed, step, k)
            rollout_seed = es_pair_rollout_seed(run_seed, step, k)

            apply_es_perturbation(
                model, state, seed_k, sigma=es_sigma, sign=1.0
            )
            arm_pos = eval_arm_fn(k, "pos", rollout_seed)
            _accum_arm(arm_pos)

            if should_stop is not None and should_stop():
                res.stopped_early = True
                break

            apply_es_perturbation(
                model, state, seed_k, sigma=es_sigma, sign=-1.0
            )
            arm_neg = eval_arm_fn(k, "neg", rollout_seed)
            _accum_arm(arm_neg)

            paired = symmetric_pair_rewards(
                arm_pos.adj_rewards,
                arm_pos.kept,
                arm_neg.adj_rewards,
                arm_neg.kept,
            )
            if paired is None:
                res.skipped_pairs += 1
            else:
                rp, rn, _n_kept = paired
                valid_pair_rewards.append((seed_k, rp, rn))
                res.pair_rewards.append((rp, rn))
    finally:
        restore_es_master(model, state)

    if arms_run > 0:
        res.mean_completion_len = len_sum / float(arms_run)
        res.mean_turns = turns_sum / float(arms_run)
    res.valid_pairs = len(valid_pair_rewards)

    if res.stopped_early:
        return res

    advs, mean_r, std_r = compute_es_advantages(valid_pair_rewards)
    res.reward_mean = mean_r
    res.reward_std = std_r
    if advs:
        res.update_norm = apply_es_update(
            model, state, advs, lr_step=lr_step
        )
        res.updated = True
    return res
