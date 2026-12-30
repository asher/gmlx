"""Atomic, fingerprinted checkpoints for RLVR training and resume."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from gmlx.tune.rl import RLConfig


def prompts_digest(prompts: Sequence[dict[str, Any]]) -> str:
    """Stable SHA-256 digest of a prompt list."""
    raw = json.dumps(
        list(prompts), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def model_file_identity(
    path: str | None, *, base_arch: str | None = None
) -> dict[str, Any]:
    """Identify a GGUF base (or shard set) by total size and leading bytes."""
    if path is None or not os.path.isfile(path):
        return {"arch": base_arch}
    from gmlx.load.preflight import find_split_shards

    shards = find_split_shards(path) or [path]
    total_size = 0
    h = hashlib.sha256()
    for p in shards:
        total_size += os.path.getsize(p)
        with open(p, "rb") as f:
            h.update(f.read(65536))
    return {"arch": base_arch, "size": total_size, "sha256_head": h.hexdigest()}


def adapter_file_identity(path: str | None) -> dict[str, Any] | None:
    """Identify an ``--init-adapter`` GGUF file by total size and full SHA-256."""
    if path is None:
        return None
    expanded = os.path.expanduser(path)
    if not os.path.isfile(expanded):
        return None
    with open(expanded, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"size": os.path.getsize(expanded), "sha256": digest}


def effective_dpo_beta(cfg: Any) -> float:
    """Resolve default ``dpo_beta`` (``0.1`` for DPO, ``2.0`` for SimPO)."""
    if cfg.dpo_beta is not None:
        return float(cfg.dpo_beta)
    return 2.0 if cfg.algo == "simpo" else 0.1


def effective_learning_rate(cfg: Any) -> float:
    """Resolve default ``learning_rate`` by adapter type and algorithm.

    Backprop defaults:
    - ``lora``: ``1e-5`` for DPO/SimPO, ``3e-5`` for RLVR
    - ``vera``: ``1e-3`` for DPO/SimPO, ``1e-2`` for RLVR
    - ``tinylora``: ``3e-3`` for all backprop algorithms
    - ``cvec``: ``1e-5`` for all backprop algorithms

    ES defaults (normalized RGE updates without ``1 / sigma``):
    - ``tinylora``: ``1e-2``
    - ``vera``: ``1e-2``
    - ``cvec``: ``5e-3``
    - ``lora``: ``1e-3``
    """
    if cfg.learning_rate is not None:
        return float(cfg.learning_rate)
    adapter_type = getattr(cfg, "adapter_type", None) or (
        "tinylora" if cfg.algo == "es" else "lora"
    )
    if cfg.algo == "es":
        if adapter_type == "cvec":
            return 5e-3
        if adapter_type == "tinylora":
            return 1e-2
        if adapter_type == "vera":
            return 1e-2
        return 1e-3
    is_pref = cfg.algo in ("dpo", "simpo")
    if adapter_type == "cvec":
        return 1e-5
    if adapter_type == "tinylora":
        return 3e-3
    if adapter_type == "vera":
        return 1e-3 if is_pref else 1e-2
    return 1e-5 if is_pref else 3e-5


def effective_steps(
    cfg: Any,
    *,
    offline_pref: bool,
    n_pairs: int | None = None,
    n_prompts: int | None = None,
) -> int:
    """Resolve training step count from ``steps``, ``epochs``, or mode defaults.

    When ``epochs`` is set, resolves to
    ``max(1, ceil(epochs * n_items / prompts_per_step))`` for both online
    prompts and offline preference pairs. Otherwise defaults to 1 epoch for
    offline preference mode when ``n_pairs`` is known, else ``100``.
    """
    if cfg.steps is not None:
        return int(cfg.steps)
    epochs = getattr(cfg, "epochs", None)
    if epochs is not None:
        n_items = n_pairs if offline_pref else n_prompts
        if n_items is None or int(n_items) <= 0:
            raise ValueError(
                "--epochs requires a non-empty training dataset to compute step count"
            )
        return max(
            1,
            math.ceil(
                float(epochs) * int(n_items) / max(1, int(cfg.prompts_per_step))
            ),
        )
    if offline_pref:
        if n_pairs is not None and n_pairs > 0:
            return max(1, math.ceil(int(n_pairs) / max(1, int(cfg.prompts_per_step))))
        return 20
    return 100


def effective_max_turns(cfg: Any, *, has_env: bool) -> int:
    """Resolve default ``max_turns`` (``4`` with an environment, ``1`` otherwise)."""
    mt = getattr(cfg, "max_turns", None)
    if mt is not None:
        return int(mt)
    return 4 if has_env else 1


def rl_fingerprint(
    cfg: RLConfig,
    *,
    lora_mult: float,
    model_ident: dict[str, Any],
    prompts_hash: str,
    rollout_batch_size: int | None = None,
    init_adapter_ident: dict[str, Any] | None = None,
    dpo_pairs_hash: str | None = None,
    n_dpo_pairs: int | None = None,
    n_prompts: int | None = None,
    resolved_keys: Sequence[str] | None = None,
    has_env: bool = False,
) -> dict[str, Any]:
    """Fields that must match when resuming an RL checkpoint."""
    norm_adv = (
        bool(cfg.algo != "dr_grpo") if cfg.norm_adv is None else bool(cfg.norm_adv)
    )
    tis_cap = (
        None
        if cfg.tis_cap is None or float(cfg.tis_cap) == 0.0
        else float(cfg.tis_cap)
    )
    reward_cmd = (
        None
        if cfg.reward_cmd is None
        else (
            cfg.reward_cmd
            if isinstance(cfg.reward_cmd, str)
            else list(cfg.reward_cmd)
        )
    )
    eff_dpo_beta = effective_dpo_beta(cfg)
    eff_lr = effective_learning_rate(cfg)
    eff_steps = effective_steps(
        cfg,
        offline_pref=(dpo_pairs_hash is not None),
        n_pairs=n_dpo_pairs,
        n_prompts=n_prompts,
    )
    is_cvec = cfg.adapter_type == "cvec"
    key_list = (
        None
        if is_cvec
        else (
            list(resolved_keys)
            if resolved_keys is not None
            else (None if cfg.keys is None else list(cfg.keys))
        )
    )
    fp: dict[str, Any] = {
        "algo": cfg.algo,
        "steps": eff_steps,
        "prompts_per_step": int(cfg.prompts_per_step),
        "prompt_order": str(getattr(cfg, "prompt_order", "sequential")),
        "stratify_key": getattr(cfg, "stratify_key", None),
        "group_size": int(cfg.group_size),
        "rollout_batch_size": (
            cfg.rollout_batch_size
            if rollout_batch_size is None
            else int(rollout_batch_size)
        ),
        "micro_batch": int(cfg.micro_batch),
        "mu_steps": int(cfg.mu_steps),
        "max_completion_tokens": int(cfg.max_completion_tokens),
        "overlong_handling": cfg.overlong_handling,
        "overlong_buffer": int(cfg.overlong_buffer),
        "overlong_max_penalty": float(cfg.overlong_max_penalty),
        "norm_adv": norm_adv,
        "kl_beta": float(cfg.kl_beta),
        "dpo_beta": eff_dpo_beta,
        "simpo_gamma": float(cfg.simpo_gamma),
        "temperature": float(cfg.temperature),
        "tis_cap": tis_cap,
        "clip_low": float(cfg.clip_low),
        "clip_high": float(cfg.clip_high),
        "entropy_coef": float(cfg.entropy_coef),
        "rank": (
            None
            if is_cvec
            else (
                (
                    64
                    if cfg.adapter_type == "vera"
                    else (2 if cfg.adapter_type == "tinylora" else 8)
                )
                if cfg.rank is None
                and (cfg.init_adapter is None or cfg.stack_init_adapter)
                else (None if cfg.rank is None else int(cfg.rank))
            )
        ),
        "adapter_type": cfg.adapter_type,
        "vera_d_init": float(cfg.vera_d_init),
        "tinylora_u": int(cfg.tinylora_u),
        "tinylora_tie": int(cfg.tinylora_tie),
        "lora_alpha": None if cfg.lora_alpha is None else float(cfg.lora_alpha),
        "raw_scale": None if cfg.scale is None else float(cfg.scale),
        "lora_scale": 1.0 if is_cvec else float(lora_mult),
        "rslora": bool(cfg.rslora),
        "init_adapter": init_adapter_ident,
        "rescale_init_scale": bool(cfg.rescale_init_scale),
        "stack_init_adapter": bool(cfg.stack_init_adapter),
        "expert_lora": bool(cfg.expert_lora),
        "expert_rank": (
            None if cfg.expert_rank is None else int(cfg.expert_rank)
        ),
        "learning_rate": eff_lr,
        "lora_plus_ratio": float(cfg.lora_plus_ratio),
        "warmup": float(cfg.warmup),
        "weight_decay": float(cfg.weight_decay),
        "grad_clip": 0.0 if cfg.grad_clip is None else float(cfg.grad_clip),
        "num_layers": None if is_cvec else cfg.num_layers,
        "keys": key_list,
        "kv_bits": cfg.kv_bits,
        "system_prompt": cfg.system_prompt,
        "thinking": cfg.thinking,
        "reasoning_effort": cfg.reasoning_effort,
        "apply_chat_template": bool(cfg.apply_chat_template),
        "reward_cmd": reward_cmd,
        "on_reward_error": cfg.on_reward_error,
        "seed": int(cfg.seed),
        "hf_source": cfg.hf_source,
        "prompts_hash": prompts_hash,
        "dpo_pairs_hash": dpo_pairs_hash,
        "model": dict(model_ident),
    }
    if is_cvec:
        fp["cvec_layers"] = getattr(cfg, "cvec_layers", None)
    if cfg.algo == "es":
        fp["es_sigma"] = float(cfg.es_sigma)
        fp["es_pop"] = int(cfg.es_pop)
    if has_env:
        env_cmd = (
            None
            if cfg.env_cmd is None
            else (
                cfg.env_cmd
                if isinstance(cfg.env_cmd, str)
                else list(cfg.env_cmd)
            )
        )
        fp["max_turns"] = effective_max_turns(cfg, has_env=True)
        fp["max_obs_tokens"] = int(cfg.max_obs_tokens)
        fp["max_episode_tokens"] = (
            None
            if cfg.max_episode_tokens is None
            else int(cfg.max_episode_tokens)
        )
        fp["env_cmd"] = env_cmd
        fp["on_env_error"] = cfg.on_env_error
    return fp


def _probe_dir_writable(d: Path) -> None:
    if d.exists() and not d.is_dir():
        raise ValueError(f"checkpoint path {d} exists and is not a directory")
    made: list[Path] = []
    cur = d.resolve()
    while not cur.exists() and cur.parent != cur:
        made.append(cur)
        cur = cur.parent
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write_probe"
        with open(probe, "wb"):
            pass
        os.remove(probe)
    except OSError as e:
        raise OSError(f"cannot write checkpoint directory {d}: {e}") from e
    finally:
        for p in made:
            try:
                p.rmdir()
            except OSError:
                break


def _restore_old_if_needed(ckpt_dir: Path) -> Path:
    last = ckpt_dir / "last"
    old = ckpt_dir / "last.old"
    if not last.exists() and old.exists():
        os.replace(old, last)
    return last


def check_ckpt_dir_ready(ckpt_dir: Path, *, resume: bool) -> Path | None:
    """Validate ``ckpt_dir`` before model load or training.

    Without ``resume``, refuses existing checkpoints so a fresh run never
    overwrites an earlier run. With ``resume``, recovers ``last.old`` if needed
    and returns the checkpoint directory to load from.
    """
    _probe_dir_writable(ckpt_dir)
    if not resume:
        held = [
            name
            for name in ("last", "last.old", "last.tmp", "state.json")
            if (ckpt_dir / name).exists()
        ]
        if held:
            raise ValueError(
                f"checkpoint directory {ckpt_dir} already contains "
                f"{', '.join(held)}; pass --resume to continue it, choose "
                "another --ckpt-dir, or remove it"
            )
        return None
    last = _restore_old_if_needed(ckpt_dir)
    if not (last / "state.json").is_file():
        raise ValueError(
            f"--resume requested, but no checkpoint state.json found under {last}"
        )
    return last


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json_fsync(path: Path, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def check_ckpt_fingerprint(
    ckpt_dir: Path,
    expected_fingerprint: dict[str, Any],
    *,
    ignore_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate ``state.json`` fingerprint before spawning workers or loading."""
    last = _restore_old_if_needed(ckpt_dir)
    state_path = last / "state.json"
    if not state_path.is_file():
        raise ValueError(f"no checkpoint state.json found under {last}")
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    saved_fp = state.get("fingerprint") or {}
    skip = set(ignore_keys)
    diffs = []
    for k in sorted(set(saved_fp) | set(expected_fingerprint)):
        if k in skip:
            continue
        sv = (
            "sequential"
            if (k == "prompt_order" and k not in saved_fp)
            else saved_fp.get(k)
        )
        ev = expected_fingerprint.get(k)
        if sv != ev:
            diffs.append(f"{k}: {sv!r} -> {ev!r}")
    if diffs:
        raise ValueError(
            "checkpoint fingerprint mismatch on --resume ("
            + ", ".join(diffs)
            + "); use a fresh --ckpt-dir or match the original settings"
        )
    return state


def save_rl_checkpoint(
    ckpt_dir: Path,
    model: Any,
    opt: Any,
    state: dict[str, Any],
    *,
    master_params: dict[str, Any] | None = None,
) -> None:
    """Atomically write trainable weights, optional optimizer state, and run state to ``ckpt_dir/last``.

    When ``opt is None`` (ES mode), writes exact float32 master weights to
    ``trainable.safetensors`` and skips ``optimizer.safetensors``.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten

    is_es = opt is None or state.get("algo") == "es"
    if is_es:
        if master_params is not None:
            params: dict[str, Any] = {
                k: mx.contiguous(v.astype(mx.float32))
                for k, v in master_params.items()
            }
        else:
            flat_t = cast(
                list[tuple[str, Any]], tree_flatten(model.trainable_parameters())
            )
            params = {
                k: mx.contiguous(v.astype(mx.float32)) for k, v in flat_t
            }
        mx.eval(list(params.values()))
        ostate: dict[str, Any] | None = None
    else:
        subs = getattr(opt, "optimizers", (opt,))
        if not any(
            set(getattr(sub, "state", None) or ()) - {"step", "learning_rate"}
            for sub in subs
        ):
            opt.init(model.trainable_parameters())
        mx.eval(model.trainable_parameters(), opt.state)
        params = dict(tree_flatten(model.trainable_parameters()))
        ostate = dict(tree_flatten(opt.state))

    last = ckpt_dir / "last"
    tmp = ckpt_dir / "last.tmp"
    old = ckpt_dir / "last.old"
    for stale in (tmp, old):
        if stale.exists():
            shutil.rmtree(stale)
    tmp.mkdir(parents=True)
    try:
        mx.save_safetensors(str(tmp / "trainable.safetensors"), params)
        _fsync_file(tmp / "trainable.safetensors")
        if ostate is not None:
            mx.save_safetensors(str(tmp / "optimizer.safetensors"), ostate)
            _fsync_file(tmp / "optimizer.safetensors")
        _write_json_fsync(tmp / "state.json", state)
        if last.exists():
            os.replace(last, old)
        os.replace(tmp, last)
        _fsync_dir(ckpt_dir)
        if old.exists():
            shutil.rmtree(old)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_rl_checkpoint(
    ckpt_dir: Path,
    model: Any,
    opt: Any,
    expected_fingerprint: dict[str, Any],
    *,
    master_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate fingerprint and restore trainable weights (and optimizer state for backprop).

    When ``opt is None`` (ES mode), skips ``optimizer.safetensors``, populates
    ``master_out`` (if provided) with the exact float32 master tensors, and
    updates ``model`` in each parameter's live dtype.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    state = check_ckpt_fingerprint(ckpt_dir, expected_fingerprint)
    is_es = opt is None or expected_fingerprint.get("algo") == "es"
    if is_es:
        es_rng = state.get("es_rng")
        if isinstance(es_rng, dict):
            scheme = es_rng.get("scheme")
            if scheme is not None and scheme != "blake2b-v1":
                raise ValueError(
                    f"unsupported ES RNG scheme {scheme!r} in checkpoint"
                )
    last = ckpt_dir / "last"
    params = mx.load(str(last / "trainable.safetensors"))
    if not isinstance(params, dict):
        raise ValueError(f"unexpected trainable.safetensors payload in {last}")

    if is_es:
        flat_live = cast(
            list[tuple[str, Any]], tree_flatten(model.trainable_parameters())
        )
        live_dtypes = {k: v.dtype for k, v in flat_live}
        casted = []
        for k, v in params.items():
            v_f32 = mx.contiguous(v.astype(mx.float32))
            if master_out is not None:
                master_out[k] = v_f32
            target_dt = live_dtypes.get(k, v_f32.dtype)
            casted.append((k, v_f32 if v_f32.dtype == target_dt else v_f32.astype(target_dt)))
        model.update(tree_unflatten(casted))
        if master_out is not None:
            mx.eval(model.trainable_parameters(), list(master_out.values()))
        else:
            mx.eval(model.trainable_parameters())
        return state

    model.update(tree_unflatten(list(params.items())))
    ostate = mx.load(str(last / "optimizer.safetensors"))
    if not isinstance(ostate, dict):
        raise ValueError(f"unexpected optimizer.safetensors payload in {last}")
    opt.state = tree_unflatten(list(ostate.items()))
    mx.eval(model.trainable_parameters(), opt.state)
    return state
