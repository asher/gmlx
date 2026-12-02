"""The copied mlx-lm and mlx-vlm SSM scan over a right-padded batch fed in
chunks, as the engine runs a mixed prefill: it stops each chunk at a
shorter row's end or a prefix cache checkpoint, so a longer row runs past
the chunk and a finished row sees pad columns only. Each row's outputs and
final state equal the row's alone, unpadded, in one call."""
from __future__ import annotations

import importlib

import mlx.core as mx
import numpy as np
import pytest

_COPIES = ("gmlx._vendor.mlx_lm.models.ssm", "gmlx._vendor.mlx_vlm.models.ssm")
B_, H, DH, G, DS = 2, 4, 8, 1, 8


def _inputs(width, seed=3):
    r = np.random.default_rng(seed)

    def a(*shape, s=0.5):
        return mx.array((r.standard_normal(shape) * s).astype(np.float32))

    return dict(x=a(B_, width, H, DH), B=a(B_, width, G, DS), C=a(B_, width, G, DS),
                dt=a(B_, width, H, s=1.0), state=a(B_, H, DH, DS),
                A_log=mx.log(mx.arange(1, H + 1, dtype=mx.float32)), D=mx.ones((H,)),
                # A step near 0.1 decays slowly, as trained heads do, so a
                # carried state still reaches the last column.
                dt_bias=mx.full((H,), -2.0))


def _alone(ssm, t, row, n):
    y, state = ssm.ssm_attn(t["x"][row:row + 1, :n], t["A_log"], t["B"][row:row + 1, :n],
                            t["C"][row:row + 1, :n], t["D"], t["dt"][row:row + 1, :n],
                            t["dt_bias"], t["state"][row:row + 1])
    return y[0], state[0]


def _chunked(ssm, t, lengths, chunks):
    state, ys, done = t["state"], [], 0
    for s in chunks:
        left = mx.array([n - done for n in lengths])
        mask = mx.arange(s)[None] < left[:, None]
        cut = slice(done, done + s)
        y, state = ssm.ssm_attn(t["x"][:, cut], t["A_log"], t["B"][:, cut], t["C"][:, cut],
                                t["D"], t["dt"][:, cut], t["dt_bias"], state,
                                mask=mask, lengths=left)
        ys.append(y)
        done += s
    return mx.concatenate(ys, axis=1), state


# Rows of 5 and 13 columns. [5, 8]: the short row ends on the chunk edge
# and sees 8 pad columns next; [3, 10]: it ends inside the second chunk;
# [13]: one call; [4, 4, 5]: the long row runs past two short chunks.
@pytest.mark.parametrize("copy", _COPIES)
@pytest.mark.parametrize("chunks", [(5, 8), (3, 10), (13,), (4, 4, 5)])
def test_each_row_of_a_right_padded_batch_scans_as_the_row_alone(copy, chunks):
    ssm = importlib.import_module(copy)
    lengths = [5, 13]
    t = _inputs(sum(chunks))
    y, state = _chunked(ssm, t, lengths, chunks)
    mx.eval(y, state)
    for row, n in enumerate(lengths):
        ry, rstate = _alone(ssm, t, row, n)
        mx.eval(ry, rstate)
        # The GPU's float32 matmul rounds a chunked scan to about 5e-4 of
        # the one-call scan; a wrong row is off by more than 0.1.
        np.testing.assert_allclose(np.array(y[row, :n]), np.array(ry), rtol=1e-3, atol=2e-3)
        np.testing.assert_allclose(np.array(state[row]), np.array(rstate),
                                   rtol=1e-3, atol=2e-3)
