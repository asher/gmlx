"""The fused chunked head: logits per chunk with a closed-form backward,
the slot masses of the student over the projected groups, the on-path
log-prob and the boundary mass. The head runs outside the trunk's gradient
transform, and no full logits array outlives a chunk."""
from __future__ import annotations

import numpy as np

from gmlx.tune.head import (  # noqa: F401
    HEAD_PARITY_TOL,
    HeadSpec,
    _head_logits_f32,
    _input_transform,
    h_dim,
    head_backward_gap,
    head_parity_gap,
    head_scale,
    head_spec_from_model,
    head_weight_fn,
    head_weight_rows,
    linear_head,
    model_args,
    mx_zeros,
)

from .constants import LOG_FLOOR, NEG_INF

# ---------------------------------------------------------------------------
# fused chunked head
# ---------------------------------------------------------------------------

def _bnd_chunk_fn(head: HeadSpec, next_c, gid_c, group_of, G: int, Kp: int, log_bmask):
    """inner(params, h_c) -> (onpath [c], Q_slot [c, Kp + 1], log_bm [c])
    for a boundary chunk. Index arrays are closed over: gather has no VJP
    with respect to indices."""
    import mlx.core as mx
    V = head.V
    arange_kp = mx.arange(Kp, dtype=mx.int32)

    def inner(params, h_c):
        z = _head_logits_f32(head, params, h_c)
        logZ = mx.logsumexp(z, axis=-1, keepdims=True)
        onpath = mx.take_along_axis(z, next_c[:, None], axis=-1)[:, 0] - logZ[:, 0]
        q = mx.exp(z - logZ)
        c = int(h_c.shape[0])
        slot_map = mx.full((c, G + 1), Kp, dtype=mx.int32)
        slot_map = mx.put_along_axis(
            slot_map, gid_c, mx.broadcast_to(arange_kp[None, :], gid_c.shape), axis=1)
        if group_of is None:
            slot_of_u = slot_map[:, :V]
        else:
            slot_of_u = mx.take(slot_map, group_of, axis=1)
        rows = mx.broadcast_to(mx.arange(c)[:, None], (c, V))
        Q_slot = mx.zeros((c, Kp + 1), dtype=mx.float32).at[rows, slot_of_u].add(q)
        log_bm = mx.logsumexp(z + log_bmask[None, :], axis=-1) - logZ[:, 0]
        return onpath, Q_slot, log_bm
    return inner


def _plain_chunk_fn(head: HeadSpec, next_c):
    import mlx.core as mx

    def inner(params, h_c):
        z = _head_logits_f32(head, params, h_c)
        logZ = mx.logsumexp(z, axis=-1, keepdims=True)
        return (mx.take_along_axis(z, next_c[:, None], axis=-1)[:, 0] - logZ[:, 0],)
    return inner


def _head_chunks(N: int, n_bnd: int, C: int) -> list[tuple[int, int, bool]]:
    """(start, end, is_boundary) head chunks: boundary positions first."""
    out = []
    s = 0
    while s < n_bnd:
        e = min(s + C, n_bnd)
        out.append((s, e, True))
        s = e
    while s < N:
        e = min(s + C, N)
        out.append((s, e, False))
        s = e
    return out


def chunked_head(hidden, head: HeadSpec, next_ids, *, n_bnd: int, target_gid,
                 group_of, G: int, Kp: int, log_bmask, C: int = 512, params=None):
    """Per-chunk head forward, each chunk evaluated before the next is
    built, so no [C, V] array outlives its chunk (one lazy graph over all
    chunks would hold every chunk's logits at once).

    hidden [N, d] in the loader's order (the first n_bnd rows are boundary
    positions), next_ids [N] the token each position predicts, target_gid
    [n_bnd, Kp] (sentinel G at pads), group_of [V] int32 or None on the
    identity path (G == V), log_bmask [V] f32 (0 for whitespace-initial and
    EOS ids, -inf elsewhere).

    Returns onpath_log_q [N], Q_slot [n_bnd, Kp + 1] (support slots then
    the exact tail slot, linear domain), log_bm [n_bnd]."""
    import mlx.core as mx
    N = int(hidden.shape[0])
    if params is None:
        params = head.current()
    onpath_parts, q_parts, bm_parts = [], [], []
    for s, e, is_bnd in _head_chunks(N, n_bnd, C):
        if is_bnd:
            o, qs, bm = _bnd_chunk_fn(head, next_ids[s:e], target_gid[s:e], group_of, G, Kp,
                                      log_bmask)(params, hidden[s:e])
            q_parts.append(qs)
            bm_parts.append(bm)
        else:
            (o,) = _plain_chunk_fn(head, next_ids[s:e])(params, hidden[s:e])
        onpath_parts.append(o)
        mx.eval(o, *((qs, bm) if is_bnd else ()))
    onpath = mx.concatenate(onpath_parts) if onpath_parts else mx.zeros((0,), dtype=mx.float32)
    Q_slot = mx.concatenate(q_parts) if q_parts else mx.zeros((0, Kp + 1), dtype=mx.float32)
    log_bm = mx.concatenate(bm_parts) if bm_parts else mx.zeros((0,), dtype=mx.float32)
    return onpath, Q_slot, log_bm


def chunked_head_vjp(hidden, head: HeadSpec, next_ids, *, n_bnd: int, target_gid, group_of, G: int,
                     Kp: int, log_bmask, C: int, params, d_onpath, d_Qslot, d_logbm,
                     want_params: bool):
    """Closed-form cotangent of the chunked head: dL/dhidden [N, d] (and
    dL/dW summed over chunks when want_params) from the cotangents of its
    three outputs. Per chunk: recompute z, q and the slot map, form
    dL/dz in one expression (softmax and slot-sum Jacobians applied by
    hand, softcap by its derivative), then dh = dz @ W and dW += dz^T h,
    with h taken through the head's input transform when it has one.
    Forward ops only, each chunk evaluated before the next, so no
    transform is nested and no [C, V] array outlives its chunk."""
    import mlx.core as mx
    N = int(hidden.shape[0])
    V = head.V
    W = head.dense_weight(params)
    if W.dtype == mx.float16:
        # an f16 head with no cached bf16 copy: the softmax cotangents
        # (about q / N) underflow f16
        W = W.astype(mx.bfloat16)
    arange_kp = mx.arange(Kp, dtype=mx.int32)
    in_B = mx.exp(log_bmask)[None, :]            # 0/1 [1, V]
    lo = mx.array(LOG_FLOOR, dtype=mx.float32)
    dh_parts = []
    dW = None
    for s, e, is_bnd in _head_chunks(N, n_bnd, C):
        h_c = hidden[s:e]
        c = int(h_c.shape[0])
        z_pre = head.fn(params, h_c).astype(mx.float32)
        z = head.softcap * mx.tanh(z_pre / head.softcap) if head.softcap else z_pre
        logZ = mx.logsumexp(z, axis=-1, keepdims=True)
        q = mx.exp(z - logZ)
        a = d_onpath[s:e]
        coef = -a[:, None]                        # onpath: a (onehot(next) - q)
        if is_bnd:
            gid_c = target_gid[s:e]
            slot_map = mx.full((c, G + 1), Kp, dtype=mx.int32)
            slot_map = mx.put_along_axis(
                slot_map, gid_c, mx.broadcast_to(arange_kp[None, :], gid_c.shape), axis=1)
            slot_of_u = slot_map[:, :V] if group_of is None else mx.take(slot_map, group_of, axis=1)
            rows = mx.broadcast_to(mx.arange(c)[:, None], (c, V))
            Q_slot = mx.zeros((c, Kp + 1), dtype=mx.float32).at[rows, slot_of_u].add(q)
            cs = d_Qslot[s:e]                     # [c, Kp + 1]
            cu = mx.take_along_axis(cs, slot_of_u, axis=1)   # [c, V]
            cQ = mx.sum(cs * Q_slot, axis=1, keepdims=True)   # [c, 1]
            coef = coef + cu - cQ                  # slot sums: q (c_slot(u) - <c, Q>)
            b = d_logbm[s:e]
            log_bm = mx.logsumexp(z + log_bmask[None, :], axis=-1, keepdims=True) - logZ
            inv_bm = mx.exp(-mx.maximum(log_bm, lo))
            bterm = mx.where(b[:, None] != 0, b[:, None] * (in_B * inv_bm - 1.0), mx.zeros((c, 1)))
            coef = coef + bterm                    # boundary mass: b q (1_B / bm - 1)
        dz = q * coef
        dz = mx.put_along_axis(dz, next_ids[s:e][:, None],
                               mx.take_along_axis(dz, next_ids[s:e][:, None], axis=1) + a[:, None], axis=1)
        if head.softcap:
            dz = dz * (1.0 - (z / head.softcap) ** 2)
        if head.scale != 1.0:
            dz = dz * head.scale                    # fn scales the projection, so dh and dW scale too
        dh_c = (dz.astype(W.dtype) @ W).astype(mx.float32)
        if head.pre is not None:
            # z = pre(h) @ W.T: the cotangent reaches h through the transform
            _, (dh_c,) = mx.vjp(head.pre, [h_c.astype(mx.float32)], [dh_c])
        if want_params:
            h_in = head.pre(h_c) if head.pre is not None else h_c
            dW_c = dz.T @ h_in.astype(mx.float32)
            dW = dW_c if dW is None else dW + dW_c
            mx.eval(dh_c, dW)
        else:
            mx.eval(dh_c)
        dh_parts.append(dh_c)
    dh = mx.concatenate(dh_parts) if dh_parts else mx.zeros_like(hidden)
    dparams = {"weight": dW} if (want_params and dW is not None) else None
    return dh, dparams


def log_bmask_from(bmask: np.ndarray):
    import mlx.core as mx
    return mx.array(np.where(bmask, 0.0, NEG_INF).astype(np.float32))


