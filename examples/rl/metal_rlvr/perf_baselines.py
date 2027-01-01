"""Clean, honest named GPU baselines for Pillar 2 continuous-speedup Metal tasks."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

_BL_CACHE: dict[str, Any] = {}
_ORIG_METAL_KERNEL = mx.fast.metal_kernel


def lazy_metal_kernel(
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
) -> Any:
    """Defer mx.fast.metal_kernel construction until first GPU invocation."""

    def _call(**kwargs: Any) -> Any:
        k = _BL_CACHE.get(name)
        if k is None:
            k = _ORIG_METAL_KERNEL(
                name=name,
                input_names=input_names,
                output_names=output_names,
                source=source,
            )
            _BL_CACHE[name] = k
        return k(**kwargs)

    return _call


# --- Sub-family 2A: Naive scalar Metal GEMM / contraction baselines ---

_NV_GEMM_F32 = lazy_metal_kernel(
    name="bl_nv_gemm_f32",
    input_names=["a", "b"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = a_shape[0], K = a_shape[1], N = b_shape[1];
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += a[row * K + k] * b[k * N + col];
    out[row * N + col] = acc;
    """,
)

_NV_GEMM_BT_F32 = lazy_metal_kernel(
    name="bl_nv_gemm_bt_f32",
    input_names=["a", "b"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = a_shape[0], K = a_shape[1], N = b_shape[0];
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += a[row * K + k] * b[col * K + k];
    out[row * N + col] = acc;
    """,
)

_NV_GEMM_BT_SILU = lazy_metal_kernel(
    name="bl_nv_gemm_bt_silu",
    input_names=["a", "b", "bias"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = a_shape[0], K = a_shape[1], N = b_shape[0];
    if (row >= M || col >= N) return;
    float acc = bias[col];
    for (uint k = 0; k < K; ++k) acc += a[row * K + k] * b[col * K + k];
    out[row * N + col] = acc / (1.0f + metal::exp(-acc));
    """,
)

_NV_GEMM_BT_GELU = lazy_metal_kernel(
    name="bl_nv_gemm_bt_gelu",
    input_names=["a", "b", "bias"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = a_shape[0], K = a_shape[1], N = b_shape[0];
    if (row >= M || col >= N) return;
    float acc = bias[col];
    for (uint k = 0; k < K; ++k) acc += a[row * K + k] * b[col * K + k];
    float k0 = 0.7978845608f;
    out[row * N + col] = 0.5f * acc * (1.0f + metal::tanh(k0 * (acc + 0.044715f * acc * acc * acc)));
    """,
)

_NV_GEMM_F16 = lazy_metal_kernel(
    name="bl_nv_gemm_f16",
    input_names=["a", "b"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = a_shape[0], K = a_shape[1], N = b_shape[1];
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += (float)a[row * K + k] * (float)b[k * N + col];
    out[row * N + col] = (half)acc;
    """,
)

_NV_GEMM_AT_B_F16 = lazy_metal_kernel(
    name="bl_nv_gemm_atb_f16",
    input_names=["a", "b"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint K = a_shape[0], M = a_shape[1], N = b_shape[1];
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += (float)a[k * M + row] * (float)b[k * N + col];
    out[row * N + col] = (half)acc;
    """,
)

_NV_BGEMM_F32 = lazy_metal_kernel(
    name="bl_nv_bgemm_f32",
    input_names=["a", "b"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y, b_i = thread_position_in_grid.z;
    uint M = a_shape[1], K = a_shape[2], N = b_shape[2];
    if (row >= M || col >= N) return;
    uint ao = b_i * M * K + row * K, bo = b_i * K * N + col;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += a[ao + k] * b[bo + k * N];
    out[(b_i * M + row) * N + col] = acc;
    """,
)

_NV_OUTER_DW = lazy_metal_kernel(
    name="bl_nv_outer_dw",
    input_names=["dy", "x"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint B = dy_shape[0], M = dy_shape[1], N = x_shape[1];
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint b = 0; b < B; ++b) acc += dy[b * M + row] * x[b * N + col];
    out[row * N + col] = acc;
    """,
)

_NV_CAUSAL_QK = lazy_metal_kernel(
    name="bl_nv_causal_qk",
    input_names=["q", "k", "cfg", "ob"],
    output_names=["out"],
    source="""
    uint ki = thread_position_in_grid.x, qi = thread_position_in_grid.y, bh = thread_position_in_grid.z;
    uint Tq = q_shape[2], D = q_shape[3], Tk = k_shape[2];
    if (qi >= Tq || ki >= Tk) return;
    if ((int)ki > (int)qi + ob[0]) { out[(bh * Tq + qi) * Tk + ki] = -1e9f; return; }
    uint qo = (bh * Tq + qi) * D, ko = (bh * Tk + ki) * D;
    float acc = 0.0f;
    for (uint d = 0; d < D; ++d) acc += q[qo + d] * k[ko + d];
    out[(bh * Tq + qi) * Tk + ki] = acc * cfg[0];
    """,
)

_NV_GEMM_RES = lazy_metal_kernel(
    name="bl_nv_gemm_res",
    input_names=["a", "b", "c", "cfg"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = a_shape[0], K = a_shape[1], N = b_shape[1];
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += a[row * K + k] * b[k * N + col];
    out[row * N + col] = cfg[0] * acc + cfg[1] * c[row * N + col];
    """,
)

_NV_DUAL_SWIGLU = lazy_metal_kernel(
    name="bl_nv_dual_swiglu",
    input_names=["x", "wg", "wu"],
    output_names=["out"],
    source="""
    uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
    uint M = x_shape[0], K = x_shape[1], N = wg_shape[0];
    if (row >= M || col >= N) return;
    float ag = 0.0f, au = 0.0f;
    for (uint k = 0; k < K; ++k) { float xv = x[row * K + k]; ag += xv * wg[col * K + k]; au += xv * wu[col * K + k]; }
    out[row * N + col] = (ag / (1.0f + metal::exp(-ag))) * au;
    """,
)


def bl_gemm_f32(a: mx.array, b: mx.array) -> mx.array:
    m, n = a.shape[0], b.shape[1]
    return _NV_GEMM_F32(inputs=[a, b], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


def bl_gemm_bt_f32(a: mx.array, b: mx.array) -> mx.array:
    m, n = a.shape[0], b.shape[0]
    return _NV_GEMM_BT_F32(inputs=[a, b], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


def bl_gemm_bt_silu(a: mx.array, b: mx.array, bias: mx.array) -> mx.array:
    m, n = a.shape[0], b.shape[0]
    return _NV_GEMM_BT_SILU(inputs=[a, b, bias], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


def bl_gemm_bt_gelu(a: mx.array, b: mx.array, bias: mx.array) -> mx.array:
    m, n = a.shape[0], b.shape[0]
    return _NV_GEMM_BT_GELU(inputs=[a, b, bias], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


def bl_gemm_f16(a: mx.array, b: mx.array) -> mx.array:
    m, n = a.shape[0], b.shape[1]
    return _NV_GEMM_F16(inputs=[a, b], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float16])[0]


def bl_gemm_at_b_f16(a: mx.array, b: mx.array) -> mx.array:
    m, n = a.shape[1], b.shape[1]
    return _NV_GEMM_AT_B_F16(inputs=[a, b], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float16])[0]


def bl_bgemm_f32(a: mx.array, b: mx.array) -> mx.array:
    bs, m, _ = a.shape
    n = b.shape[2]
    return _NV_BGEMM_F32(inputs=[a, b], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, bs), threadgroup=(16, 16, 1), output_shapes=[(bs, m, n)], output_dtypes=[mx.float32])[0]


def bl_outer_dw(dy: mx.array, x: mx.array) -> mx.array:
    m, n = dy.shape[1], x.shape[1]
    return _NV_OUTER_DW(inputs=[dy, x], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


def bl_causal_qk(q: mx.array, k: mx.array, scale: float, offset: int) -> mx.array:
    b, h, tq, _ = q.shape
    tk = k.shape[2]
    return _NV_CAUSAL_QK(
        inputs=[q, k, mx.array([float(scale)], dtype=mx.float32), mx.array([int(offset)], dtype=mx.int32)],
        grid=(((tk + 15) // 16) * 16, ((tq + 15) // 16) * 16, b * h),
        threadgroup=(16, 16, 1),
        output_shapes=[(b, h, tq, tk)],
        output_dtypes=[mx.float32],
    )[0]


def bl_gemm_res(a: mx.array, b: mx.array, c: mx.array, alpha: float, beta: float) -> mx.array:
    m, n = a.shape[0], b.shape[1]
    return _NV_GEMM_RES(
        inputs=[a, b, c, mx.array([float(alpha), float(beta)], dtype=mx.float32)],
        grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1),
        threadgroup=(16, 16, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float32],
    )[0]


def bl_dual_swiglu(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array:
    m, n = x.shape[0], wg.shape[0]
    return _NV_DUAL_SWIGLU(inputs=[x, wg, wu], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


# --- Sub-family 2C: Naive serial-row / uncoalesced Metal baselines ---

_NV_INCL_SCAN = lazy_metal_kernel(
    name="bl_nv_iscan",
    input_names=["x"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    float s = 0.0f; uint base = row * D;
    for (uint c = 0; c < D; ++c) { s += x[base + c]; out[base + c] = s; }
    """,
)

_NV_EXCL_SCAN = lazy_metal_kernel(
    name="bl_nv_escan",
    input_names=["x"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    float s = 0.0f; uint base = row * D;
    for (uint c = 0; c < D; ++c) { out[base + c] = s; s += x[base + c]; }
    """,
)

_NV_SEG_ESCAN = lazy_metal_kernel(
    name="bl_nv_sescan",
    input_names=["x", "flags"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    float s = 0.0f; uint base = row * D;
    for (uint c = 0; c < D; ++c) {
        if (flags[base + c] != 0) s = 0.0f;
        out[base + c] = s; s += x[base + c];
    }
    """,
)

_NV_COMPACT = lazy_metal_kernel(
    name="bl_nv_compact",
    input_names=["x"],
    output_names=["out_v", "out_c"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    uint base = row * D, cnt = 0;
    for (uint c = 0; c < D; ++c) { float v = x[base + c]; if (v > 0.0f) out_v[base + cnt++] = v; }
    for (uint c = cnt; c < D; ++c) out_v[base + c] = 0.0f;
    out_c[row] = (int)cnt;
    """,
)

_NV_LIN_REC = lazy_metal_kernel(
    name="bl_nv_linrec",
    input_names=["a", "x"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    uint base = row * D; float y = 0.0f;
    for (uint c = 0; c < D; ++c) { y = a[base + c] * y + x[base + c]; out[base + c] = y; }
    """,
)

_NV_MOE_TOP2 = lazy_metal_kernel(
    name="bl_nv_moetop2",
    input_names=["x"],
    output_names=["ow", "oi"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], E = x_shape[1];
    if (row >= M) return;
    uint base = row * E;
    float b0 = -INFINITY, b1 = -INFINITY; int i0 = -1, i1 = -1;
    for (uint c = 0; c < E; ++c) {
        float v = x[base + c];
        if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = (int)c; }
        else if (v > b1) { b1 = v; i1 = (int)c; }
    }
    float mxv = metal::max(b0, b1);
    float e0 = metal::exp(b0 - mxv), e1 = metal::exp(b1 - mxv), inv = 1.0f / (e0 + e1);
    ow[row * 2] = e0 * inv; ow[row * 2 + 1] = e1 * inv;
    oi[row * 2] = i0; oi[row * 2 + 1] = i1;
    """,
)

_NV_Q4_PACK = lazy_metal_kernel(
    name="bl_nv_q4pack",
    input_names=["x"],
    output_names=["packed", "scales"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1], ng = D >> 5;
    if (row >= M) return;
    uint base = row * D, pbase = row * (D >> 1), sbase = row * ng;
    for (uint g = 0; g < ng; ++g) {
        uint kb = base + (g << 5);
        float amax = 0.0f;
        for (uint c = 0; c < 32; ++c) amax = metal::max(amax, metal::abs(x[kb + c]));
        float sc = metal::max(amax / 7.0f, 1e-8f), inv = 1.0f / sc;
        scales[sbase + g] = sc;
        for (uint p = 0; p < 16; ++p) {
            uint q0 = (uint)((int)metal::clamp(metal::rint(x[kb + 2 * p] * inv), -7.0f, 7.0f) + 8);
            uint q1 = (uint)((int)metal::clamp(metal::rint(x[kb + 2 * p + 1] * inv), -7.0f, 7.0f) + 8);
            packed[pbase + (g << 4) + p] = (uchar)(q0 | (q1 << 4));
        }
    }
    """,
)

_NV_FP8_GEMV = lazy_metal_kernel(
    name="bl_nv_fp8gv",
    input_names=["w_fp8", "row_scales", "x"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = w_fp8_shape[0], K = w_fp8_shape[1];
    if (row >= M) return;
    uint base = row * K; float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        uint b = (uint)w_fp8[base + k];
        uint s = b >> 7, e = (b >> 3) & 15u, m = b & 7u;
        float val = (e == 0u) ? ((float)m * 0.001953125f) : ((1.0f + (float)m * 0.125f) * metal::ldexp(1.0f, (int)e - 7));
        if (s) val = -val;
        acc += val * x[k];
    }
    out[row] = acc * row_scales[row];
    """,
)

_NV_SPMV = lazy_metal_kernel(
    name="bl_nv_spmv",
    input_names=["rp", "ci", "vals", "x"],
    output_names=["out"],
    source="""
    uint r = thread_position_in_grid.x;
    uint M = rp_shape[0] - 1;
    if (r >= M) return;
    float s = 0.0f;
    for (int k = rp[r]; k < rp[r + 1]; ++k) s += vals[k] * x[ci[k]];
    out[r] = s;
    """,
)

_NV_BITONIC = lazy_metal_kernel(
    name="bl_nv_bsort",
    input_names=["keys", "vals"],
    output_names=["ok", "ov"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = keys_shape[0], D = keys_shape[1];
    if (row >= M) return;
    uint base = row * D;
    for (uint c = 0; c < D; ++c) { ok[base + c] = keys[base + c]; ov[base + c] = vals[base + c]; }
    for (uint i = 1; i < D; ++i) {
        float kv = ok[base + i]; int vv = ov[base + i];
        int j = (int)i - 1;
        while (j >= 0 && ok[base + j] > kv) { ok[base + j + 1] = ok[base + j]; ov[base + j + 1] = ov[base + j]; --j; }
        ok[base + j + 1] = kv; ov[base + j + 1] = vv;
    }
    """,
)

_NV_TOPK4 = lazy_metal_kernel(
    name="bl_nv_topk4",
    input_names=["x"],
    output_names=["ov", "oi"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    uint base = row * D;
    float bv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int bi[4] = {-1, -1, -1, -1};
    for (uint c = 0; c < D; ++c) {
        float v = x[base + c]; int idx = (int)c;
        for (int k = 0; k < 4; ++k) {
            if (v > bv[k] || (v == bv[k] && (bi[k] < 0 || idx < bi[k]))) {
                for (int s = 3; s > k; --s) { bv[s] = bv[s - 1]; bi[s] = bi[s - 1]; }
                bv[k] = v; bi[k] = idx; break;
            }
        }
    }
    for (int k = 0; k < 4; ++k) { ov[row * 4 + k] = bv[k]; oi[row * 4 + k] = bi[k]; }
    """,
)

_NV_CSR_SPMM = lazy_metal_kernel(
    name="bl_nv_csr_spmm",
    input_names=["rp", "ci", "vals", "b"],
    output_names=["out"],
    source="""
    uint r = thread_position_in_grid.x;
    uint M = rp_shape[0] - 1, N = b_shape[1];
    if (r >= M) return;
    int s = rp[r], e = rp[r + 1];
    for (uint c = 0; c < N; ++c) {
        float acc = 0.0f;
        for (int k = s; k < e; ++k) acc += vals[k] * b[ci[k] * N + c];
        out[r * N + c] = acc;
    }
    """,
)


def bl_incl_scan(x: mx.array) -> mx.array:
    m, d = x.shape
    return _NV_INCL_SCAN(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]


def bl_excl_scan(x: mx.array) -> mx.array:
    m, d = x.shape
    return _NV_EXCL_SCAN(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]


def bl_seg_escan(x: mx.array, flags: mx.array) -> mx.array:
    m, d = x.shape
    return _NV_SEG_ESCAN(inputs=[x, flags], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]


def bl_compact(x: mx.array) -> tuple[mx.array, mx.array]:
    m, d = x.shape
    ov, oc = _NV_COMPACT(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.float32, mx.int32])
    return ov, oc


def bl_lin_rec(a: mx.array, x: mx.array) -> mx.array:
    m, d = x.shape
    return _NV_LIN_REC(inputs=[a, x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]


def bl_moe_top2(x: mx.array) -> tuple[mx.array, mx.array]:
    m = x.shape[0]
    ow, oi = _NV_MOE_TOP2(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, 2), (m, 2)], output_dtypes=[mx.float32, mx.int32])
    return ow, oi


def bl_q4_pack(x: mx.array) -> tuple[mx.array, mx.array]:
    m, d = x.shape
    p, s = _NV_Q4_PACK(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d // 2), (m, d // 32)], output_dtypes=[mx.uint8, mx.float32])
    return p, s


def bl_fp8_gemv(w_fp8: mx.array, row_scales: mx.array, x: mx.array) -> mx.array:
    m = w_fp8.shape[0]
    return _NV_FP8_GEMV(inputs=[w_fp8, row_scales, x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]


def bl_spmv(rp: mx.array, ci: mx.array, vals: mx.array, x: mx.array) -> mx.array:
    m = rp.shape[0] - 1
    return _NV_SPMV(inputs=[rp, ci, vals, x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]


def bl_bitonic(keys: mx.array, vals: mx.array) -> tuple[mx.array, mx.array]:
    m, d = keys.shape
    ok, ov = _NV_BITONIC(inputs=[keys, vals], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.int32])
    return ok, ov


def bl_topk4(x: mx.array) -> tuple[mx.array, mx.array]:
    m = x.shape[0]
    ov, oi = _NV_TOPK4(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, 4), (m, 4)], output_dtypes=[mx.float32, mx.int32])
    return ov, oi


def bl_csr_spmm(rp: mx.array, ci: mx.array, vals: mx.array, b: mx.array) -> mx.array:
    m = rp.shape[0] - 1
    n = b.shape[1]
    return _NV_CSR_SPMM(inputs=[rp, ci, vals, b], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]


# --- Sub-family 2D: Naive serial-row Metal baselines for reductions & attention ---

_NV_RMSNORM = lazy_metal_kernel(
    name="bl_nv_rms",
    input_names=["x", "w", "cfg"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    uint base = row * D; float s = 0.0f;
    for (uint c = 0; c < D; ++c) { float v = x[base + c]; s += v * v; }
    float inv = metal::rsqrt(s / (float)D + cfg[0]);
    for (uint c = 0; c < D; ++c) out[base + c] = x[base + c] * inv * w[c];
    """,
)

_NV_SOFTMAX = lazy_metal_kernel(
    name="bl_nv_sm",
    input_names=["x"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint M = x_shape[0], D = x_shape[1];
    if (row >= M) return;
    uint base = row * D; float m = -INFINITY;
    for (uint c = 0; c < D; ++c) m = metal::max(m, x[base + c]);
    float s = 0.0f;
    for (uint c = 0; c < D; ++c) s += metal::exp(x[base + c] - m);
    for (uint c = 0; c < D; ++c) out[base + c] = metal::exp(x[base + c] - m) / s;
    """,
)

_NV_FLASH_DEC = lazy_metal_kernel(
    name="bl_nv_fdec",
    input_names=["q", "k", "v", "cfg"],
    output_names=["out"],
    source="""
    uint bh = thread_position_in_grid.x;
    uint B = q_shape[0], Hq = q_shape[1], D = q_shape[2], Hk = k_shape[1], S = k_shape[2];
    if (bh >= B * Hq) return;
    uint b = bh / Hq, qh = bh % Hq, kh = qh / (Hq / Hk);
    uint qo = bh * D, kvo = (b * Hk + kh) * S * D;
    float sc = cfg[0], m = -INFINITY;
    for (uint t = 0; t < S; ++t) {
        float dot = 0.0f;
        for (uint d = 0; d < D; ++d) dot += q[qo + d] * k[kvo + t * D + d];
        m = metal::max(m, dot * sc);
    }
    float ls = 0.0f;
    for (uint d = 0; d < D; ++d) out[qo + d] = 0.0f;
    for (uint t = 0; t < S; ++t) {
        float dot = 0.0f;
        for (uint d = 0; d < D; ++d) dot += q[qo + d] * k[kvo + t * D + d];
        float e = metal::exp(dot * sc - m);
        ls += e;
        for (uint d = 0; d < D; ++d) out[qo + d] += e * v[kvo + t * D + d];
    }
    for (uint d = 0; d < D; ++d) out[qo + d] /= ls;
    """,
)

_NV_PAGED_FLASH = lazy_metal_kernel(
    name="bl_nv_pfdec",
    input_names=["q", "kc", "vc", "bt", "sl", "cfg"],
    output_names=["out"],
    source="""
    uint bh = thread_position_in_grid.x;
    uint B = q_shape[0], Hq = q_shape[1], D = q_shape[2], Hk = kc_shape[1], BS = kc_shape[2], MB = bt_shape[1];
    if (bh >= B * Hq) return;
    uint b = bh / Hq, qh = bh % Hq, kh = qh / (Hq / Hk), S = (uint)sl[b];
    uint qo = bh * D; float sc = cfg[0], m = -INFINITY;
    for (uint t = 0; t < S; ++t) {
        uint blk = (uint)bt[b * MB + (t / BS)], off = t % BS;
        uint kvo = ((blk * Hk + kh) * BS + off) * D;
        float dot = 0.0f;
        for (uint d = 0; d < D; ++d) dot += q[qo + d] * kc[kvo + d];
        m = metal::max(m, dot * sc);
    }
    float ls = 0.0f;
    for (uint d = 0; d < D; ++d) out[qo + d] = 0.0f;
    for (uint t = 0; t < S; ++t) {
        uint blk = (uint)bt[b * MB + (t / BS)], off = t % BS;
        uint kvo = ((blk * Hk + kh) * BS + off) * D;
        float dot = 0.0f;
        for (uint d = 0; d < D; ++d) dot += q[qo + d] * kc[kvo + d];
        float e = metal::exp(dot * sc - m); ls += e;
        for (uint d = 0; d < D; ++d) out[qo + d] += e * vc[kvo + d];
    }
    for (uint d = 0; d < D; ++d) out[qo + d] /= ls;
    """,
)

_NV_GLA = lazy_metal_kernel(
    name="bl_nv_gla",
    input_names=["q", "k", "v", "dec"],
    output_names=["out"],
    source="""
    uint h = thread_position_in_grid.x;
    uint H = q_shape[0], T = q_shape[1], Dk = q_shape[2], Dv = v_shape[2];
    if (h >= H) return;
    float S[32 * 32];
    for (uint i = 0; i < Dk * Dv; ++i) S[i] = 0.0f;
    for (uint t = 0; t < T; ++t) {
        float g = dec[h * T + t];
        uint qk_off = (h * T + t) * Dk, v_off = (h * T + t) * Dv;
        for (uint i = 0; i < Dk; ++i) {
            float kv = k[qk_off + i];
            for (uint j = 0; j < Dv; ++j) S[i * Dv + j] = g * S[i * Dv + j] + kv * v[v_off + j];
        }
        for (uint j = 0; j < Dv; ++j) {
            float acc = 0.0f;
            for (uint i = 0; i < Dk; ++i) acc += q[qk_off + i] * S[i * Dv + j];
            out[v_off + j] = acc;
        }
    }
    """,
)

_NV_RMS_ROPE = lazy_metal_kernel(
    name="bl_nv_rmsrp",
    input_names=["x", "w", "cfg", "ob"],
    output_names=["out"],
    source="""
    uint row = thread_position_in_grid.x;
    uint B = x_shape[0], H = x_shape[1], T = x_shape[2], D = x_shape[3], hd = D >> 1;
    if (row >= B * H * T) return;
    uint base = row * D, t = row % T;
    float s = 0.0f; for (uint c = 0; c < D; ++c) { float v = x[base + c]; s += v * v; }
    float inv = metal::rsqrt(s / (float)D + cfg[1]);
    float pos = (float)(t + (uint)ob[0]), inv_d = -2.0f / (float)D;
    for (uint j = 0; j < hd; ++j) {
        float x0 = x[base + j] * inv * w[j], x1 = x[base + j + hd] * inv * w[j + hd];
        float th = pos * metal::pow(cfg[0], (float)j * inv_d);
        float cs = metal::cos(th), sn = metal::sin(th);
        out[base + j] = x0 * cs - x1 * sn; out[base + j + hd] = x0 * sn + x1 * cs;
    }
    """,
)


def bl_rmsnorm(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
    m, d = x.shape
    return _NV_RMSNORM(inputs=[x, w, mx.array([float(eps)], dtype=mx.float32)], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]


def bl_softmax(x: mx.array) -> mx.array:
    m, d = x.shape
    return _NV_SOFTMAX(inputs=[x], grid=(((m + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]


def bl_flash_decode(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    b, hq, d = q.shape
    n = b * hq
    return _NV_FLASH_DEC(inputs=[q, k, v, mx.array([float(scale)], dtype=mx.float32)], grid=(((n + 31) // 32) * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(b, hq, d)], output_dtypes=[mx.float32])[0]


def bl_paged_flash(q: mx.array, kc: mx.array, vc: mx.array, bt: mx.array, sl: mx.array, scale: float) -> mx.array:
    b, hq, d = q.shape
    n = b * hq
    return _NV_PAGED_FLASH(inputs=[q, kc, vc, bt, sl, mx.array([float(scale)], dtype=mx.float32)], grid=(((n + 31) // 32) * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(b, hq, d)], output_dtypes=[mx.float32])[0]


def bl_gla(q: mx.array, k: mx.array, v: mx.array, dec: mx.array) -> mx.array:
    h, t, _ = q.shape
    dv = v.shape[2]
    return _NV_GLA(inputs=[q, k, v, dec], grid=(((h + 31) // 32) * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(h, t, dv)], output_dtypes=[mx.float32])[0]


def bl_rms_rope(x: mx.array, w: mx.array, base: float, offset: int, eps: float = 1e-6) -> mx.array:
    b, h, t, d = x.shape
    rows = b * h * t
    return _NV_RMS_ROPE(inputs=[x, w, mx.array([float(base), float(eps)], dtype=mx.float32), mx.array([int(offset)], dtype=mx.int32)], grid=(((rows + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(b, h, t, d)], output_dtypes=[mx.float32])[0]
