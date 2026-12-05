"""The tail of the QSA indexer's prefill scores in one kernel.

A prefill window scores every query against every block: a float32 matmul
per indexer head, then relu, the sum over the heads, the scale, the
visibility mask and the cast to the 16-bit dtype the top-k reads. The ops
after the matmul each read and write a [L, n_blocks] plane or four. The
kernel here reads the matmul's planes once and writes the 16-bit masked
scores, with the ops' bits: MLX's maximum, its small column reduce (one
lane a head, then the lanes added in order), the multiply and the cast.
``GMLX_Q4_SCORE_TAIL=0`` keeps the ops.
"""
import mlx.core as mx

from gmlx.envflags import env_bool

_SRC = r"""
    constexpr int W = 8;
    const int NB = s_shape[3];
    const int LQ = s_shape[2];
    const int HH = s_shape[1];
    const int col0 = int(thread_position_in_grid.x) * W;
    const int row = int(thread_position_in_grid.y);
    const int l = row % LQ;
    const int b = row / LQ;
    const size_t plane = (size_t)LQ * NB;
    // s is indexed, not aliased: MLX binds an input of under 8 elements
    // as constant.
    const size_t sp = (size_t)b * HH * plane + (size_t)l * NB + col0;
    const size_t op = (size_t)row * NB + col0;
    const int comp = complete[l];
    const float c = sc[0];
    const int n = min(W, NB - col0);
    for (int j = 0; j < n; j++) {
        float x = s[sp + j];
        float acc = isnan(x) ? x : (x > 0.0f ? x : 0.0f);
        for (int h = 1; h < HH; h++) {
            x = s[sp + (size_t)h * plane + j];
            acc = (isnan(x) ? x : (x > 0.0f ? x : 0.0f)) + acc;
        }
        acc = acc * c;
        out[op + j] = OT(col0 + j < comp ? acc : -INFINITY);
    }
"""

_kernel = None
_HALF = (mx.bfloat16, mx.float16)


def _kern():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="gmlx_q4_score_tail", input_names=["s", "complete", "sc"],
            output_names=["out"], source=_SRC)
    return _kernel


def score_tail(s, complete, scale: float, dtype):
    """``where(arange(n_blocks) < complete[:, None],
    maximum(s, 0).sum(axis=1) * scale, -inf).astype(dtype)`` for the head
    scores ``s`` [B, heads, L, n_blocks] float32 and the complete block
    counts ``complete`` [L] int32: [B, L, n_blocks] in ``dtype`` with the
    ops' bits, or None where the kernel does not apply."""
    if not env_bool("GMLX_Q4_SCORE_TAIL", True):
        return None
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    if (s.ndim != 4 or s.dtype != mx.float32 or dtype not in _HALF
            or complete.ndim != 1 or complete.dtype != mx.int32):
        return None
    B, heads, L, nb = s.shape
    # Past 8 heads MLX's reduce puts several heads on a lane.
    if (not 1 <= heads <= 8 or complete.shape[0] != L or B < 1 or L < 1
            or nb < 1):
        return None
    cols = (nb + 7) // 8
    return _kern()(
        inputs=[s, complete, mx.array([scale], dtype=mx.float32)],
        template=[("OT", dtype)], grid=(cols, B * L, 1),
        threadgroup=(min(32, cols), 1, 1),
        output_shapes=[(B, L, nb)], output_dtypes=[dtype])[0]
