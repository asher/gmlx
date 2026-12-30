"""VeRA and TinyLoRA adapters over frozen K-quant and float linear layers.

Both parameterizations initialize at exact zero delta (``Delta W = 0``),
train only tiny vectors (``lambda_d``/``lambda_b`` for VeRA; ``v`` for
TinyLoRA), and compile down to standard ``(lora_a, lora_b)`` GGUF LoRA pairs
via :meth:`to_gguf_pair` so exported adapters serve natively across ``gmlx``
and ``llama.cpp`` with zero new serving kernels.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

from gmlx.tune.checkpoint import layer_list
from gmlx.tune.lora import _all_switch_types, resolve_dense_keys

_FORBIDDEN_HEAD_KEYS = frozenset({"lm_head", "output.weight"})


def _dense_in_out(layer: Any) -> tuple[int, int]:
    """Return ``(in_dims, out_dims)`` for a wrappable dense linear layer."""
    from mlx_kquant.codec_geometry import in_features
    from mlx_kquant.nn import KQuantLinear

    if isinstance(layer, KQuantLinear):
        out_dims, row_bytes = layer.weight.shape
        return int(in_features(layer.kquant_type, row_bytes)), int(out_dims)
    if isinstance(layer, nn.QuantizedLinear):
        out_dims = int(layer.weight.shape[0])
        in_dims = int(layer.weight.shape[1]) * 32 // int(layer.bits)
        return in_dims, out_dims
    if isinstance(layer, nn.Linear):
        out_dims, in_dims = layer.weight.shape
        return int(in_dims), int(out_dims)
    raise ValueError(
        f"cannot determine (in_dims, out_dims) for layer of type {type(layer).__name__}"
    )


def _is_wrappable_dense(mod: Any, switch_types: tuple[type, ...]) -> bool:
    from mlx_kquant.nn import KQuantEmbedding, KQuantLinear

    if isinstance(mod, switch_types) or isinstance(
        mod, (nn.Embedding, nn.QuantizedEmbedding, KQuantEmbedding)
    ):
        return False
    return isinstance(mod, (KQuantLinear, nn.Linear, nn.QuantizedLinear))


def _randomized_top_svd(
    layer: Any,
    *,
    in_dims: int,
    out_dims: int,
    rank: int,
    key: mx.array,
    oversample: int = 8,
    n_iter: int = 2,
) -> tuple[mx.array, mx.array]:
    """Compute top-``rank`` randomized SVD of ``layer`` without full dequantization.

    Uses forward matmul ``layer(Omega)`` and exact ``mx.vjp`` adjoint calls
    (with ``n_iter`` subspace power iterations) so ``KQuantLinear`` runs
    directly on its packed zero-copy bytes. Returns ``(v_mat, u_s_t)`` in
    float32 with shapes ``(in_dims, rank)`` and ``(rank, out_dims)`` such that
    ``(x @ v_mat) @ u_s_t`` approximates ``x @ W.T``.
    """
    r = min(int(rank), in_dims, out_dims)
    k = min(in_dims, out_dims, r + int(oversample))
    bias = layer.get("bias") if hasattr(layer, "get") else getattr(layer, "bias", None)

    def _linear_no_bias(x: mx.array) -> mx.array:
        y = layer(x)
        if bias is not None:
            y = y - bias.astype(y.dtype)
        return y

    w_arr = getattr(layer, "weight", None)
    in_dt = (
        w_arr.dtype
        if (
            w_arr is not None
            and w_arr.dtype in (mx.float32, mx.bfloat16, mx.float16)
        )
        else mx.float32
    )
    omega = mx.random.normal((k, in_dims), key=key, dtype=mx.float32).astype(in_dt)
    y_t = _linear_no_bias(omega)                         # (k, out_dims)
    act_dt = y_t.dtype
    y = y_t.astype(mx.float32).T                         # (out_dims, k)
    mx.eval(y)
    q, _ = mx.linalg.qr(y, stream=mx.cpu)                # (out_dims, k)
    zeros = mx.zeros((k, in_dims), dtype=in_dt)
    for _ in range(int(n_iter)):
        _, (z_t,) = mx.vjp(_linear_no_bias, [zeros], [q.T.astype(act_dt)])  # (k, in_dims)
        z = z_t.astype(mx.float32).T                     # (in_dims, k)
        mx.eval(z)
        qz, _ = mx.linalg.qr(z, stream=mx.cpu)           # (in_dims, k)
        y_t = _linear_no_bias(qz.T.astype(in_dt))        # (k, out_dims)
        y = y_t.astype(mx.float32).T
        mx.eval(y)
        q, _ = mx.linalg.qr(y, stream=mx.cpu)
    q_t = q.T.astype(act_dt)                             # (k, out_dims)
    _, (b_mat,) = mx.vjp(_linear_no_bias, [zeros], [q_t])  # (k, in_dims) = Q^T W
    b_f32 = b_mat.astype(mx.float32)
    mx.eval(b_f32)
    # Thin SVD of b_f32 (k, in_dims) via QR of b_f32.T: avoids MLX's full
    # (in_dims, in_dims) Vt allocation from LAPACK jobz='A'.
    q_b, r_b = mx.linalg.qr(b_f32.T, stream=mx.cpu)      # (in_dims, k), (k, k)
    u_b, s_vals, vt_b = mx.linalg.svd(r_b.T, stream=mx.cpu)
    u = q @ u_b[:, :r]                                   # (out_dims, r)
    s_top = s_vals[:r]                                   # (r,)
    v_top = q_b @ vt_b[:r, :].T                          # (in_dims, r)
    # Deterministic sign canonicalization so resume cannot flip singular vectors.
    max_idx = mx.argmax(mx.abs(u), axis=0)
    col_idx = mx.arange(r, dtype=max_idx.dtype)
    signs = mx.where(u[max_idx, col_idx] < 0, -1.0, 1.0).astype(mx.float32)
    u = u * signs[None, :]
    v_top = v_top * signs[None, :]
    v_mat = mx.contiguous(v_top.astype(mx.float32))      # (in_dims, r)
    u_s_t = mx.contiguous((u * s_top[None, :]).T.astype(mx.float32))  # (r, out_dims)
    mx.eval(v_mat, u_s_t)
    return v_mat, u_s_t


class VeRALinear(nn.Module):
    """Vector-based Random Matrix Adaptation (Kopiczko et al., ICLR 2024).

    Wraps a frozen dense base linear with shared frozen random bases
    ``A_rand (in, r)`` and ``B_rand (r, out)`` and tiny per-layer trainable
    scaling vectors ``lambda_d (r,)`` and ``lambda_b (out,)``. Initializes
    at exact zero delta (``lambda_b = 0``) and compiles to standard GGUF LoRA.
    """

    def __init__(
        self,
        linear: Any,
        *,
        a_rand_t: mx.array,
        b_rand_t: mx.array,
        d_init: float = 0.1,
        scale: float = 1.0,
    ):
        super().__init__()
        self.linear = linear
        a_c = a_rand_t if a_rand_t.dtype == mx.float32 else mx.contiguous(a_rand_t.astype(mx.float32))
        b_c = b_rand_t if b_rand_t.dtype == mx.float32 else mx.contiguous(b_rand_t.astype(mx.float32))
        if a_c is not a_rand_t or b_c is not b_rand_t:
            mx.eval(a_c, b_c)
        object.__setattr__(self, "_a_rand_t", a_c)       # (in_dims, r)
        object.__setattr__(self, "_b_rand_t", b_c)       # (r, out_dims)
        self.input_dims = int(a_c.shape[0])
        self.rank = int(a_c.shape[1])
        self.output_dims = int(b_c.shape[1])
        self.scale = float(scale)
        self.lambda_d = mx.full((self.rank,), float(d_init), dtype=mx.float32)
        self.lambda_b = mx.zeros((self.output_dims,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        if self.scale == 0.0:
            return y
        z = (x.astype(mx.float32) @ self._a_rand_t) * self.lambda_d
        delta = ((z @ self._b_rand_t) * self.lambda_b) * self.scale
        return y + delta.astype(y.dtype)

    def to_gguf_pair(
        self, *, export_delta_only: bool = False
    ) -> tuple[mx.array, mx.array, int, float]:
        """Fold ``lambda_d`` into ``A`` and ``lambda_b`` into ``B`` in GGUF orientation."""
        del export_delta_only
        a_g = (self._a_rand_t * self.lambda_d[None, :]).T          # (r, in)
        b_g = (self._b_rand_t * self.lambda_b[None, :]).T          # (out, r)
        return a_g, b_g, self.rank, float(self.scale)


class TinyLoRALinear(nn.Module):
    """TinyLoRA (Morris et al., arXiv:2602.04118): ``U Sigma (sum_i v_i P_i) V^T``.

    Holds frozen top-``r`` SVD factors of the base weight and ``u`` fixed
    random ``(r, r)`` projections, training only a ``(u,)`` vector ``v``
    initialized to zero (optionally tied across modules via gradient sync).
    Compiles directly to standard GGUF LoRA on export.
    """

    def __init__(
        self,
        linear: Any,
        *,
        v_mat: mx.array,
        u_s_t: mx.array,
        p_proj: mx.array,
        scale: float = 1.0,
        tie_group: int = -1,
    ):
        super().__init__()
        self.linear = linear
        object.__setattr__(self, "_v_mat", v_mat)        # (in_dims, r)
        object.__setattr__(self, "_u_s_t", u_s_t)        # (r, out_dims)
        object.__setattr__(self, "_p_proj", p_proj)      # (u, r, r)
        object.__setattr__(self, "_tie_group", int(tie_group))
        self.input_dims = int(v_mat.shape[0])
        self.rank = int(v_mat.shape[1])
        self.output_dims = int(u_s_t.shape[1])
        self.u_dim = int(p_proj.shape[0])
        self.scale = float(scale)
        self.v = mx.zeros((self.u_dim,), dtype=mx.float32)

    def _r_matrix(self) -> mx.array:
        return (self.v[:, None, None] * self._p_proj).sum(axis=0)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        if self.scale == 0.0:
            return y
        r_mat = self._r_matrix()
        z = x.astype(mx.float32) @ self._v_mat
        delta = ((z @ r_mat) @ self._u_s_t) * self.scale
        return y + delta.astype(y.dtype)

    def to_gguf_pair(
        self, *, export_delta_only: bool = False
    ) -> tuple[mx.array, mx.array, int, float]:
        """Compile ``U Sigma R V^T`` into GGUF ``(lora_a, lora_b, rank, scale)``."""
        del export_delta_only
        r_mat = self._r_matrix()
        a_g = self._v_mat.T                                        # (r, in)
        b_g = (r_mat @ self._u_s_t).T                              # (out, r)
        return a_g, b_g, self.rank, float(self.scale)


def _collect_dense_targets(
    model: Any,
    *,
    num_layers: int | None,
    keys: Iterable[str] | None,
) -> list[tuple[Any, str, Any]]:
    """Return ``[(owner_module, relative_key, leaf), ...]`` for dense targets."""
    layers = layer_list(model)
    switch_types = _all_switch_types()
    target_layers = (
        layers if num_layers is None else layers[-max(int(num_layers), 0) :]
    )
    if keys is None:
        key_set: set[str] = set()

        def _collect(p: str, m: Any) -> None:
            if _is_wrappable_dense(m, switch_types):
                key_set.add(p)

        for layer in layers:
            layer.apply_to_modules(_collect)
    else:
        resolved = resolve_dense_keys(
            model, keys, num_layers=num_layers, allow_empty=True
        )
        key_set = set(resolved or ())

    found: list[tuple[Any, str, Any]] = []
    seen_ids: set[int] = set()
    if key_set:
        for layer in target_layers:
            for k, m in layer.named_modules():
                if (
                    k in key_set
                    and id(m) not in seen_ids
                    and _is_wrappable_dense(m, switch_types)
                    and not (
                        k in _FORBIDDEN_HEAD_KEYS
                        or k.endswith(".lm_head")
                        or k.endswith(".output.weight")
                    )
                ):
                    seen_ids.add(id(m))
                    found.append((layer, k, m))
    return found


def prepare_vera_student(
    model: Any,
    *,
    rank: int = 64,
    d_init: float = 0.1,
    scale: float = 1.0,
    num_layers: int | None = None,
    keys: Iterable[str] | None = None,
    seed: int = 0,
) -> int:
    """Adapt ``model`` in place with VeRA over frozen shared random bases."""
    from gmlx.load.modules import clear_lora_lut_caches

    if int(rank) < 1:
        raise ValueError(f"VeRA rank must be >= 1, got {rank}")
    if not (math.isfinite(float(d_init)) and float(d_init) != 0.0):
        raise ValueError(f"VeRA d_init must be finite and non-zero, got {d_init}")
    if not (math.isfinite(float(scale)) and float(scale) > 0.0):
        raise ValueError(f"VeRA scale must be finite and > 0, got {scale}")

    clear_lora_lut_caches(model)
    targets = _collect_dense_targets(model, num_layers=num_layers, keys=keys)
    if not targets:
        raise ValueError("no module matched requested keys for VeRA; nothing would train")

    dims = [_dense_in_out(m) for _owner, _k, m in targets]
    max_in = max(d[0] for d in dims)
    max_out = max(d[1] for d in dims)
    r = int(rank)

    # Single shared frozen random basis sliced and deduplicated by unique dim.
    k_a, k_b = mx.random.split(mx.random.key(int(seed) ^ 0x56455241))
    lim_a = 1.0 / math.sqrt(float(max_in))
    lim_b = 1.0 / math.sqrt(float(r))
    shared_a = mx.random.uniform(-lim_a, lim_a, shape=(max_in, r), key=k_a, dtype=mx.float32)
    shared_b = mx.random.uniform(-lim_b, lim_b, shape=(r, max_out), key=k_b, dtype=mx.float32)
    mx.eval(shared_a, shared_b)

    a_by_in: dict[int, mx.array] = {}
    b_by_out: dict[int, mx.array] = {}
    for in_d in sorted({d[0] for d in dims}):
        a_by_in[in_d] = (
            shared_a if in_d == max_in else mx.contiguous(shared_a[:in_d, :])
        )
    for out_d in sorted({d[1] for d in dims}):
        b_by_out[out_d] = (
            shared_b if out_d == max_out else mx.contiguous(shared_b[:, :out_d])
        )
    mx.eval(*a_by_in.values(), *b_by_out.values())
    mx.clear_cache()

    by_owner: dict[int, tuple[Any, list[tuple[str, Any]]]] = {}
    for (owner, k, mod), (in_d, out_d) in zip(targets, dims):
        wrapped = VeRALinear(
            mod,
            a_rand_t=a_by_in[in_d],
            b_rand_t=b_by_out[out_d],
            d_init=d_init,
            scale=scale,
        )
        by_owner.setdefault(id(owner), (owner, []))[1].append((k, wrapped))

    for owner, updates in by_owner.values():
        owner.update_modules(tree_unflatten(updates))

    model.freeze()
    count = 0

    def _unfreeze(_k: str, m: Any) -> None:
        nonlocal count
        if isinstance(m, VeRALinear):
            m.unfreeze(keys=["lambda_d", "lambda_b"], recurse=False)
            count += 1

    model.apply_to_modules(_unfreeze)
    clear_lora_lut_caches(model)
    return count


def prepare_tinylora_student(
    model: Any,
    *,
    rank: int = 2,
    u_dim: int = 1,
    tie: int = 1,
    scale: float = 1.0,
    num_layers: int | None = None,
    keys: Iterable[str] | None = None,
    seed: int = 0,
) -> tuple[int, int]:
    """Adapt ``model`` in place with TinyLoRA (randomized SVD + fixed projections).

    Returns ``(n_modules, n_effective_params)``. ``tie == 1`` gives each module
    its own ``v``; ``tie == 0`` ties all adapted modules into one group of
    ``u_dim`` effective parameters; ``tie > 1`` groups every ``tie`` modules.
    """
    from gmlx.load.modules import clear_lora_lut_caches

    if int(rank) < 1:
        raise ValueError(f"TinyLoRA rank must be >= 1, got {rank}")
    if int(u_dim) < 1:
        raise ValueError(f"TinyLoRA u_dim must be >= 1, got {u_dim}")
    if int(tie) < 0:
        raise ValueError(f"TinyLoRA tie must be >= 0 (0 = tie all), got {tie}")
    if not (math.isfinite(float(scale)) and float(scale) > 0.0):
        raise ValueError(f"TinyLoRA scale must be finite and > 0, got {scale}")

    clear_lora_lut_caches(model)
    targets = _collect_dense_targets(model, num_layers=num_layers, keys=keys)
    if not targets:
        raise ValueError(
            "no module matched requested keys for TinyLoRA; nothing would train"
        )

    r_req = int(rank)
    u = int(u_dim)
    tie_n = int(tie)
    base_key = mx.random.key(int(seed) ^ 0x54494E59)
    layer_keys = mx.random.split(base_key, len(targets))

    by_owner: dict[int, tuple[Any, list[tuple[str, Any]]]] = {}
    groups_used: set[int] = set()
    # Run randomized SVD in training mode so fused eval-only primitives without
    # a VJP (such as KQuantHadamard) take their differentiable fallback path.
    was_training = bool(model.training)
    model.train()
    try:
        for idx, (owner, k, mod) in enumerate(targets):
            in_d, out_d = _dense_in_out(mod)
            k_svd, k_p = mx.random.split(layer_keys[idx])
            v_mat, u_s_t = _randomized_top_svd(
                mod, in_dims=in_d, out_dims=out_d, rank=r_req, key=k_svd
            )
            r_eff = int(v_mat.shape[1])
            p_scale = 1.0 / math.sqrt(float(u * r_eff))
            p_proj = mx.random.normal((u, r_eff, r_eff), key=k_p, dtype=mx.float32) * p_scale
            mx.eval(p_proj)
            if tie_n == 0:
                grp = 0
            elif tie_n == 1:
                grp = -1
            else:
                grp = idx // tie_n
            if grp >= 0:
                groups_used.add(grp)
            wrapped = TinyLoRALinear(
                mod,
                v_mat=v_mat,
                u_s_t=u_s_t,
                p_proj=p_proj,
                scale=scale,
                tie_group=grp,
            )
            by_owner.setdefault(id(owner), (owner, []))[1].append((k, wrapped))
            if (idx + 1) % 8 == 0:
                mx.clear_cache()
        mx.clear_cache()
    finally:
        model.train(was_training)

    for owner, updates in by_owner.values():
        owner.update_modules(tree_unflatten(updates))

    model.freeze()
    count = 0

    def _unfreeze(_k: str, m: Any) -> None:
        nonlocal count
        if isinstance(m, TinyLoRALinear):
            m.unfreeze(keys=["v"], recurse=False)
            count += 1

    model.apply_to_modules(_unfreeze)
    clear_lora_lut_caches(model)
    n_groups = len(groups_used) if groups_used else count
    return count, n_groups * u


def tinylora_tie_groups(model: Any) -> dict[int, list[str]]:
    """Map each active TinyLoRA tie group id (>= 0) to sorted parameter leaf paths."""
    groups: dict[int, list[str]] = {}
    for mp, m in sorted(model.named_modules()):
        if isinstance(m, TinyLoRALinear) and m._tie_group >= 0:
            groups.setdefault(m._tie_group, []).append(f"{mp}.v")
    return {gid: paths for gid, paths in groups.items() if len(paths) > 1}


def sync_tied_tinylora_grads(
    grads: Any, tie_groups: dict[int, list[str]]
) -> Any:
    """Sum gradients across every module sharing a TinyLoRA tie group.

    Because every member starts at identical ``v = 0`` and receives the exact
    same summed gradient before AdamW, all members stay bit-for-bit identical
    while keeping full compatibility with per-layer ``mx.checkpoint``.
    """
    if not tie_groups:
        return grads
    from mlx.utils import tree_flatten

    flat = dict(tree_flatten(grads))
    changed = False
    for paths in tie_groups.values():
        present = [p for p in paths if p in flat]
        if len(present) < 2:
            continue
        g_sum = flat[present[0]]
        for p in present[1:]:
            g_sum = g_sum + flat[p]
        for p in present:
            flat[p] = g_sum
        changed = True
    if not changed:
        return grads
    return tree_unflatten(list(flat.items()))


def frozen_adapter_nbytes(model: Any) -> float:
    """Return deduplicated bytes held in frozen VeRA/TinyLoRA auxiliary buffers."""
    seen: set[int] = set()
    total = 0.0
    for _p, mod in model.named_modules():
        if isinstance(mod, VeRALinear):
            for arr in (mod._a_rand_t, mod._b_rand_t):
                if id(arr) not in seen:
                    seen.add(id(arr))
                    total += float(arr.nbytes)
        elif isinstance(mod, TinyLoRALinear):
            for arr in (mod._v_mat, mod._u_s_t, mod._p_proj):
                if id(arr) not in seen:
                    seen.add(id(arr))
                    total += float(arr.nbytes)
    return total
