# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Float32 router logits that a row computes the same in a decode batch as
alone.

A row alone runs ``x @ w.T`` in float32 as MLX's matrix-vector kernel. From
two rows MLX runs a GEMM, at TF32 on an M5, which rounds the inputs: the
router's top-k then sees other logits for a row beside another request
than for the row alone. From 2 to ``MAX_ROWS`` rows ``kq.skinny_matmul``
keeps float32, in 16-row chunks past 16 rows. Past ``MAX_ROWS`` the
chunks' weight rereads cost more than the GEMM. One row, training (the
kernel has no backward) and the CPU keep the matmul.
GMLX_KQ_SKINNY=0 keeps the matmul at every width.
"""

from __future__ import annotations

from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from gmlx.envflags import env_bool

MAX_ROWS = 64
_CHUNK = 16
_SKINNY = env_bool("GMLX_KQ_SKINNY", True)
_STATE = {"ok": None}


def _kq_ok() -> bool:
    ok = _STATE["ok"]
    if ok is None:
        try:
            import mlx_kquant as kq

            ok = mx.metal.is_available() and hasattr(kq, "skinny_matmul")
        except Exception:  # noqa: BLE001 - optional dependency
            ok = False
        _STATE["ok"] = ok
    return ok


def _skinny(x: mx.array, w: mx.array) -> Optional[mx.array]:
    """``x @ w.T`` in float32 on the skinny kernel, or None where it does
    not run."""
    d = x.shape[-1]
    t = x.size // d
    if not (_SKINNY and 2 <= t <= MAX_ROWS and d % 4 == 0
            and x.dtype in (mx.float16, mx.bfloat16, mx.float32)
            and mx.default_device() == mx.gpu and _kq_ok()):
        return None
    import mlx_kquant as kq

    xf = x.reshape(t, d)
    wf = w.astype(mx.float32)
    if t <= _CHUNK:
        y = kq.skinny_matmul(xf, wf)
    else:
        y = mx.concatenate([kq.skinny_matmul(xf[i:i + _CHUNK], wf)
                            for i in range(0, t, _CHUNK)], axis=0)
    return y.reshape(*x.shape[:-1], w.shape[0])


def router_logits(x: mx.array, w: mx.array, training: bool = False) -> mx.array:
    """``x @ w.T`` in float32, as a row alone computes it, at every width."""
    y = None if training else _skinny(x, w)
    if y is None:
        y = x.astype(mx.float32) @ w.T.astype(mx.float32)
    return y


def router_linear(lin: nn.Module, x: mx.array) -> mx.array:
    """``lin(x.astype(float32))``, as a row alone computes it, at every
    width. A quantized or biased module keeps its own call."""
    y = None
    if type(lin) is nn.Linear and "bias" not in lin and not lin.training:
        y = _skinny(x, lin.weight)
    if y is None:
        y = lin(x.astype(mx.float32))
    return y
