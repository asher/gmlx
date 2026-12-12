"""The single-threadgroup RIF gated-delta decode kernel matches the scalar
one-threadgroup reference bit for bit (when b/a are precomputed) and matches
the separate b/a projections when BA_FOLD runs inline (float or q8_0).
"""

from __future__ import annotations

import os

import mlx.core as mx
import pytest

import gmlx.upstream.gdn_patches as gp

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="Metal kernels")

# Reference scalar one-threadgroup-per-head template (no RIF, no float4,
# no shared q/k/v staging, no inline b/a).
_REF_TEMPLATE = r"""
    constexpr int n_per_t = Dk / 32;
    constexpr int key_dim = Hk * Dk;
    constexpr int value_dim = Hv * Dv;
    constexpr int conv_dim = 2 * key_dim + value_dim;
    constexpr int n_dv = Dv / SG;
    const float inv_scale = metal::fast::rsqrt((float)Dk);

    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint n = thread_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv_idx = n % Hv;
    uint hk_idx = TILED ? (hv_idx % Hk) : (hv_idx / (Hv / Hk));

    threadgroup float sumsq_sh[SG];

    float ab = (float)a[b_idx * Hv + hv_idx] + dt_bias[hv_idx];
    float sp = ab > 20.0f ? ab : metal::fast::log(1.0f + metal::fast::exp(ab));
    float g = metal::fast::exp(-metal::fast::exp(A_log[hv_idx]) * sp);
    float beta = metal::precise::divide(
        1.0f, 1.0f + metal::fast::exp(-(float)b[b_idx * Hv + hv_idx]));

/*CI*/
    float qn[n_per_t], kn[n_per_t];
    float qsq = 0.0f, ksq = 0.0f;
    for (int i = 0; i < n_per_t; ++i) {
        int dk = n_per_t * lane + i;
        int qch = hk_idx * Dk + dk;
        int kch = key_dim + hk_idx * Dk + dk;
        float qa = 0.0f, ka = 0.0f;
        for (int w = 0; w < K_size; ++w) {
            qa += CI(w, qch) * conv_weight[w * conv_dim + qch];
            ka += CI(w, kch) * conv_weight[w * conv_dim + kch];
        }
        if (CONV_BF16) { qa = (float)(InT)qa; ka = (float)(InT)ka; }
        float qs = qa * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-qa));
        float ks = ka * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-ka));
        qn[i] = qs; kn[i] = ks; qsq += qs * qs; ksq += ks * ks;
    }
    qsq = simd_sum(qsq); ksq = simd_sum(ksq);
    float qscale = inv_scale * inv_scale
        * metal::fast::rsqrt(metal::precise::divide(qsq, (float)Dk) + 1e-6f);
    float kscale = inv_scale
        * metal::fast::rsqrt(metal::precise::divide(ksq, (float)Dk) + 1e-6f);
    for (int i = 0; i < n_per_t; ++i) { qn[i] *= qscale; kn[i] *= kscale; }

    float my_out[n_dv];
    float my_sumsq = 0.0f;
    for (int td = 0; td < n_dv; ++td) {
        int dv = sg * n_dv + td;
        auto i_state = state_in + ((uint)(n * Dv + dv)) * Dk;
        auto o_state = state_out + ((uint)(n * Dv + dv)) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) state[i] = (float)i_state[n_per_t * lane + i];
/*REPLAY*/
        int vch = 2 * key_dim + hv_idx * Dv + dv;
        float va = 0.0f;
        for (int w = 0; w < K_size; ++w)
            va += CI(w, vch) * conv_weight[w * conv_dim + vch];
        if (CONV_BF16) va = (float)(InT)va;
        float v_val = va * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-va));
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) { state[i] *= g; kv_mem += state[i] * kn[i]; }
        kv_mem = simd_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta;
        float out = 0.0f;
        for (int i = 0; i < n_per_t; ++i) { state[i] += kn[i] * delta; out += state[i] * qn[i]; }
        out = simd_sum(out);
        for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * lane + i] = (StT)state[i];
        my_out[td] = out;
        if (lane == 0) my_sumsq = metal::fma(out, out, my_sumsq);
    }

    if (lane == 0) sumsq_sh[sg] = my_sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int s = 0; s < SG; ++s) tot += sumsq_sh[s];
    float rms_denom = metal::fast::rsqrt(metal::precise::divide(tot, (float)Dv) + 1e-6f);

    if (lane == 0) {
        for (int td = 0; td < n_dv; ++td) {
            int dv = sg * n_dv + td;
            float xn = my_out[td] * rms_denom * (float)norm_weight[dv];
            float zv = (float)z[(b_idx * Hv + hv_idx) * Dv + dv];
            float sig = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-zv));
            float gate = GATE_SIGMOID ? sig : zv * sig;
            y[(b_idx * Hv + hv_idx) * Dv + dv] = (InT)(gate * xn);
        }
    }
/*CS*/"""

_REF_REPLAY = r"""
        for (int p = 0; p < R[b_idx]; ++p) {
            uint rb = (b_idx * (uint)rd_shape[1] + p) * Hv + hv_idx;
            float gp = rg[rb];
            float dp = rd[rb * Dv + dv];
            for (int i = 0; i < n_per_t; ++i) {
                state[i] *= gp;
                state[i] += rk[rb * Dk + n_per_t * lane + i] * dp;
            }
        }
"""

_REF_CS = """    if ((TILED ? hv_idx < (uint)Hk : hv_idx % (Hv / Hk) == 0) && sg == 0) {
        for (int i = 0; i < n_per_t; ++i) {
            int qch = hk_idx * Dk + n_per_t * lane + i;
            int kch = key_dim + qch;
            for (int w = 0; w + 1 < K_size; ++w) {
                co[w * conv_dim + qch] = (InT)CI(w + 1, qch);
                co[w * conv_dim + kch] = (InT)CI(w + 1, kch);
            }
        }
    }
    if (lane == 0) {
        for (int td = 0; td < n_dv; ++td) {
            int vch = 2 * key_dim + hv_idx * Dv + sg * n_dv + td;
            for (int w = 0; w + 1 < K_size; ++w)
                co[w * conv_dim + vch] = (InT)CI(w + 1, vch);
        }
    }
"""

_REF_KERNELS: dict = {}


def _ref_kernel(replay: bool, split: bool):
    k = _REF_KERNELS.get((replay, split))
    if k is None:
        src = _REF_TEMPLATE.replace("/*REPLAY*/\n", _REF_REPLAY if replay else "")
        src = src.replace("/*CI*/\n", gp._GDN_CI_SPLIT if split else gp._GDN_CI_JOINED)
        src = src.replace("/*CS*/", _REF_CS if split else "")
        k = _REF_KERNELS[(replay, split)] = mx.fast.metal_kernel(
            name="test_gdn_decode_ref" + ("_split" if split else "")
            + ("_replay" if replay else ""),
            input_names=(gp._GDN_SPLIT_INPUTS if split else gp._GDN_JOINED_INPUTS)
            + (gp._GDN_REPLAY_INPUTS if replay else []),
            output_names=["y", "state_out"] + (["conv_out"] if split else []),
            source=src)
    return k


def _inputs(B, hk, hv, Dk, Dv, replay, split, seed, dt, st_dt=mx.float32):
    mx.random.seed(seed)
    K = 4
    cd = 2 * hk * Dk + hv * Dv
    r = mx.random.normal
    win = ([r((B, K - 1, cd)).astype(dt), r((B, 1, cd)).astype(dt)]
           if split else [r((B, K, cd)).astype(dt)])
    ins = win + [r((K, cd)) * 0.5, r((B, 1, hv)), r((B, 1, hv)), r((hv,)) * 0.1,
                 r((hv,)) * 0.1, (r((B, hv, Dv, Dk)) * 0.05).astype(st_dt),
                 r((B, 1, hv, Dv)).astype(dt), r((Dv,)) * 0.2 + 1]
    if replay:
        rk = r((B, 4, hv, Dk))
        ins += [r((B, 4, hv, Dv)) * 0.05, rk / mx.sqrt((rk * rk).sum(-1, keepdims=True)),
                mx.random.uniform(0.8, 1.0, (B, 4, hv)),
                mx.array([3, 0, 4, 1, 2, 1, 0, 3][:B], dtype=mx.int32)]
    return ins, cd


def _run_ref(kernel, ins, B, hk, hv, Dk, Dv, cd, split, tiled, SG, st_dt=mx.float32):
    dt = ins[0].dtype
    tm = [("InT", dt), ("StT", st_dt), ("Dk", Dk), ("Dv", Dv),
          ("Hk", hk), ("Hv", hv), ("K_size", 4), ("SG", SG), ("TILED", tiled),
          ("CONV_BF16", 1), ("GATE_SIGMOID", 1)]
    shapes = [(B, 1, hv, Dv), (B, hv, Dv, Dk)] + ([(B, 3, cd)] if split else [])
    dts = [dt, st_dt] + ([dt] if split else [])
    return kernel(inputs=ins, template=tm, grid=(32, SG, B * hv),
                  threadgroup=(32, SG, 1), output_shapes=shapes, output_dtypes=dts)


def _run_rif(kernel, ins, B, hk, hv, Dk, Dv, cd, split, tiled, SGL, NG,
             st_dt=mx.float32, ba_fold=0, ba_in=None, x_in=None, xk=256):
    dt = ins[0].dtype
    dummy = gp._no_conv_rows(dt)
    ba_arg = dummy if ba_in is None else ba_in
    x_arg = dummy if x_in is None else x_in
    rif = 2 if (Dv // SGL) % 2 == 0 else 1
    vec4 = int(st_dt == mx.float32 and Dk == 128)
    tm = [("InT", dt), ("StT", st_dt), ("TX", x_arg.dtype), ("Dk", Dk), ("Dv", Dv),
          ("Hk", hk), ("Hv", hv), ("K_size", 4), ("SG", SGL), ("RIF", rif),
          ("NG", NG), ("GS", Dv // NG), ("TILED", tiled), ("CONV_BF16", 1),
          ("GATE_SIGMOID", 1), ("BA_FOLD", ba_fold), ("XK", xk), ("VEC4", vec4)]
    shapes = [(B, 1, hv, Dv), (B, hv, Dv, Dk)] + ([(B, 3, cd)] if split else [])
    dts = [dt, st_dt] + ([dt] if split else [])
    return kernel(inputs=ins + [ba_arg, x_arg], template=tm,
                  grid=(32, SGL, B * hv), threadgroup=(32, SGL, 1),
                  output_shapes=shapes, output_dtypes=dts)


@pytest.mark.parametrize("dt", (mx.bfloat16, mx.float32), ids=("bf16", "f32"))
@pytest.mark.parametrize("B", (1, 3, 8))
@pytest.mark.parametrize("replay", (False, True), ids=("step", "replay"))
@pytest.mark.parametrize("split", (False, True), ids=("joined", "split"))
@pytest.mark.parametrize(
    "hk,hv,Dk,Dv,tiled,st_dt",
    (
        (16, 32, 128, 128, 1, mx.float32),
        (2, 6, 32, 32, 0, mx.float32),
        (4, 8, 64, 24, 1, mx.float32),
        (4, 8, 128, 128, 1, mx.float16),
    ),
    ids=("128x32h", "32x6h", "64x24_rif1", "128_f16st"),
)
def test_rif_decode_has_the_bits_of_scalar_reference(
        hk, hv, Dk, Dv, tiled, st_dt, split, replay, B, dt):
    NG = 8 if Dv == 24 else gp.gdn_sg(B)
    SGL = gp._gdn_decode_sg(B, hv, Dv)
    kern = (gp._gdn_split_decode_kernels[int(replay)] if split else
            gp._gdn_fused_decode_replay_kernel if replay else gp._gdn_fused_decode_kernel)
    for seed in range(2):
        ins, cd = _inputs(B, hk, hv, Dk, Dv, replay, split, seed, dt, st_dt=st_dt)
        want = _run_ref(_ref_kernel(replay, split), ins, B, hk, hv, Dk, Dv, cd,
                        split, tiled, NG, st_dt=st_dt)
        got = _run_rif(kern, ins, B, hk, hv, Dk, Dv, cd, split, tiled, SGL, NG,
                       st_dt=st_dt)
        mx.eval(got, want)
        for g, w in zip(got, want, strict=True):
            assert g.dtype == w.dtype and mx.array_equal(g, w).item()


@pytest.mark.parametrize("B", (1, 4, 16))
@pytest.mark.parametrize("mode", ("float_bf16", "float_f32", "q8_0"))
def test_rif_decode_inline_ba_fold_matches_separate_ba(B, mode):
    """Inline BA_FOLD (1: float weight, 2: q8_0 weight) matches the separate
    b/a projection inside the decode step."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear

    hk, hv, Dk, Dv, xk = 4, 8, 128, 128, 256
    dt = mx.float32 if mode == "float_f32" else mx.bfloat16
    ins, cd = _inputs(B, hk, hv, Dk, Dv, False, True, 7, dt)
    x = (mx.random.normal((B, 1, xk)) * 0.2).astype(dt)
    w_f = (mx.random.normal((2 * hv, xk)) * 0.1).astype(dt)
    if mode == "q8_0":
        wq, _ = kq.quantize(w_f.astype(mx.float32), "q8_0")
        ba_lin = KQuantLinear(xk, 2 * hv, False, "q8_0")
        ba_lin.weight = wq
        ba = ba_lin(x)
        ba_fold, ba_in = 2, wq
    else:
        ba = gp._f16_head_gemv(x.reshape(1, B, xk), w_f).reshape(B, 1, 2 * hv)
        ba_fold, ba_in = 1, w_f
    ins_ref = list(ins)
    # Split inputs: 0=conv_state, 1=qkv, 2=conv_weight, 3=a, 4=b
    ins_ref[3] = ba[..., hv:]
    ins_ref[4] = ba[..., :hv]
    mx.eval(ins_ref, ba_in, x)

    NG = gp.gdn_sg(B)
    SGL = gp._gdn_decode_sg(B, hv, Dv)
    kern = gp._gdn_split_decode_kernels[0]
    want = _run_rif(kern, ins_ref, B, hk, hv, Dk, Dv, cd, True, 1, SGL, NG,
                    ba_fold=0)
    got = _run_rif(kern, ins_ref, B, hk, hv, Dk, Dv, cd, True, 1, SGL, NG,
                   ba_fold=ba_fold, ba_in=ba_in, x_in=x, xk=xk)
    mx.eval(got, want)
    if mode != "q8_0":
        for g, w in zip(got, want, strict=True):
            assert mx.array_equal(g, w).item()
    else:
        for g, w in zip(got, want, strict=True):
            assert mx.allclose(g.astype(mx.float32), w.astype(mx.float32),
                               atol=2e-2, rtol=2e-2).item()


def test_decode_sg_policy(monkeypatch):
    monkeypatch.delenv("GMLX_GDN_SG", raising=False)
    import gmlx.load.dtypes as dt_mod

    monkeypatch.setattr(dt_mod, "gpu_arch_gen", lambda: 16)
    assert gp._gdn_decode_sg(1, 16, 128) == 16
    assert gp._gdn_decode_sg(1, 32, 128) == 8
    assert gp._gdn_decode_sg(4, 32, 128) == 8
    assert gp._gdn_decode_sg(1, 32, 24) == 8
    monkeypatch.setattr(dt_mod, "gpu_arch_gen", lambda: 13)
    assert gp._gdn_decode_sg(1, 16, 128) == 8


def test_calls_in_flight_together_on_two_streams():
    """Concurrent decode calls on default and generation streams share no
    mutable state and match single-call results bit for bit."""
    B, hk, hv, D = 1, 16, 32, 128
    NG = gp.gdn_sg(B)
    SGL = gp._gdn_decode_sg(B, hv, D)
    cases = [_inputs(B, hk, hv, D, D, False, False, seed, mx.bfloat16) for seed in range(8)]
    mx.eval(cases)
    want = [_run_ref(_ref_kernel(False, False), ins, B, hk, hv, D, D, cd, False, 1, NG)
            for ins, cd in cases]
    mx.eval(want)
    gen = mx.new_thread_local_stream(mx.gpu)
    for trial in range(4):
        got = []
        for i, (ins, cd) in enumerate(cases):
            on_gen = trial % 2 == 1 and i % 2 == 1
            with mx.stream(gen if on_gen else mx.default_stream(mx.gpu)):
                got.append(_run_rif(gp._gdn_fused_decode_kernel, ins, B, hk, hv,
                                    D, D, cd, False, 1, SGL, NG))
        mx.eval(got)
        for g2, w2 in zip(got, want, strict=True):
            for g, w in zip(g2, w2, strict=True):
                assert mx.array_equal(g, w).item()
