"""The regrouped form of the one-row Qwen4 mixer (hc_fold, "reg"): the
products, groups and gain-dtype roundings of kq's form with the float32
sums in another order, the default on GPUs with the tensor-op units.

- Drift: over the same calls, the regrouped row's and inject's distance
  from a float64 run of the mixer (the same roundings to the gain's
  dtype, at the same points) is at most a factor times the widest of
  kq's own forms' (fn at 4, 8 and 16 lanes, the norm and front pair with
  the one-lane epilogue), in the largest element and in the mean. On
  1232 real fold calls of a Q4_K_S file (8 decode steps on a prose and a
  code text, lab Z2 hc-floor2) the regrouped form's over the widest of
  kq's forms is: row largest 1.0, row mean 0.99994, inject largest 1.075,
  inject mean 1.054; the factors are the tops of their 95% ranges over
  those calls. The row error of a random mixer comes from a few
  roundings to the gain's dtype, so the test pools a gain's calls of
  every width, as the floor pools its layers' (lab Z2 reg-rand).
- Exact sums: where every float32 sum is exact in any order, the row and
  inject are kq's bits, so the products, roundings and gates are kq's.
- Exact: the combined streams are the combine's bits, and the 16-bit copy
  is the cast of the float32 row.
- The form: the load reads it once; GMLX_Q4_HC_REGROUP=0, a kq lever
  that picks another form, or a GPU without the tensor-op units keeps
  kq's.
Run on an Apple M5 Ultra (tensor-op units).
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx
import pytest

from tests.models.test_qwen4exp_hc_fold import (_folds, _front_epi, _inputs,
                                                _mixer, _model, _run, _same)

import gmlx.models.qwen4_exp.hc_fold as hf  # noqa: E402
import gmlx.models.qwen4_exp.model as q4  # noqa: E402
import mlx_kquant as kq  # noqa: E402

_KQ_FORMS = (("fn", 4), ("fn", 8), ("fn", 16), ("jit", 0))
_F_ROW_MAX = 1.0
_F_ROW_MEAN = 1.00007
_F_INJ_MAX = 1.327
_F_INJ_MEAN = 1.092

_LEVERS = ("KQ_HC_EPI_LPR", "KQ_HC_MIX_FN", "KQ_HC_EPI_MMA",
           "KQ_HC_FRONT_MMA", "KQ_HC_FRONT_FN_NO", "KQ_HC_FRONT_FN_SPS",
           "GMLX_Q4_HC_FOLD", "GMLX_Q4_HC_REGROUP")
_NAX = bool(kq.nax_available())


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in _LEVERS:
        monkeypatch.delenv(k, raising=False)
    real = hf._kernels
    real.cache_clear()
    hf._fold_fn.cache_clear()
    yield
    real.cache_clear()
    hf._fold_fn.cache_clear()


def _rnd(x, dt):
    a = mx.array(np.asarray(x, dtype=np.float32))
    return np.array(a.astype(dt).astype(mx.float32)).astype(np.float64)


def _deq(w):
    return np.array(kq.dequantize(w, mx.zeros((1,)), "q8_0",
                                  mx.float32)).astype(np.float64)


def _ref64(m, hn):
    """The mixer in float64 on the combined streams ``hn`` [4, D]: the
    norm folded into the down and inject dots, the gain-dtype roundings
    of t, its gate and lo, and of the up dot and its gate, where the
    kernels round. Returns (mixed [D], inject [4])."""
    H = m.norm.weight.dtype
    hv = np.array(hn).astype(np.float64).reshape(4, -1)
    D = hv.shape[1]
    K = 4 * D
    LR = m.down.weight.shape[0]
    wd = _deq(m.down.weight).reshape(LR, K)
    wu = _deq(m.up.weight).reshape(K, LR)
    wi = np.array(m.inject.weight).astype(np.float64)
    gam = np.array(m.norm.weight.astype(mx.float32)).astype(np.float64)
    x = hv * gam.reshape(4, D)
    iv = 1.0 / np.sqrt((hv * hv).sum(1) / D + m.norm.eps)
    pd = np.stack([wd[:, s * D:(s + 1) * D] @ x[s] for s in range(4)])
    pi = np.stack([wi[:, s * D:(s + 1) * D] @ x[s] for s in range(4)])
    t = _rnd((iv[:, None] * pd).sum(0), H) * 0.25
    lo = _rnd(t * _rnd(1.0 / (1.0 + np.exp(-t)), H), H)
    inj = 2.0 / (1.0 + np.exp(-0.25 * (iv[:, None] * pi).sum(0)))
    acc = (wu @ lo).reshape(4, D)
    g = _rnd(1.0 / (1.0 + np.exp(-_rnd(acc, H))), H)
    xn = hv * iv[:, None] * gam.reshape(4, D)
    return 0.25 * (g * xn).sum(0), inj


def _fold(m, h0, comb=None, form=hf._REG, also16=False):
    return hf.hc_fold_mix(h0, m.norm.weight, m.down.weight, m.inject.weight,
                          m.up.weight, m.norm.eps, None, comb=comb,
                          form=form, also16=also16)


@pytest.mark.parametrize("gain", [mx.bfloat16, mx.float16])
def test_the_drift_from_float64_is_within_kq_s_own_forms(gain):
    """Over 24 mixers of 2048 x 256, 8 of 512 x 64 and 4 of 4096 x 512,
    each with a combine: the regrouped row's and inject's largest and
    mean distance from the float64 run (the row's over its largest value)
    are at most the factors times the largest of kq's forms' on the same
    calls."""
    forms = (*_KQ_FORMS, hf._REG)
    err = {f: {"row": [], "inj": []} for f in forms}
    for dims, seeds in (((2048, 256), 24), ((512, 64), 8), ((4096, 512), 4)):
        for seed in range(seeds):
            m = _mixer(*dims, gain=gain, seed=seed)
            h0, out, inj = _inputs(dims[0], seed=seed + 1)
            got = {f: _fold(m, h0, (out, inj), form=f) for f in forms}
            mx.eval(got)
            hn = got[("fn", 8)][2]
            assert all(_same(r[2], hn) for r in got.values())
            rm, ri = _ref64(m, hn)
            scale = np.abs(rm).max()
            for f, r in got.items():
                err[f]["row"].append(
                    np.abs(np.array(r[0]).reshape(-1) - rm) / scale)
                err[f]["inj"].append(np.abs(np.array(r[1]).reshape(-1) - ri))
    e = {f: {k: np.concatenate(v) for k, v in d.items()}
         for f, d in err.items()}

    def widest(k, stat):
        return max(stat(e[f][k]) for f in _KQ_FORMS)

    reg = e[hf._REG]
    assert reg["row"].max() <= _F_ROW_MAX * widest("row", np.max)
    assert reg["row"].mean() <= _F_ROW_MEAN * widest("row", np.mean)
    assert reg["inj"].max() <= _F_INJ_MAX * widest("inj", np.max)
    assert reg["inj"].mean() <= _F_INJ_MEAN * widest("inj", np.mean)


def _q8(q, scale):
    """q8_0 wire of int8 rows ``q`` [N, K], every block's scale ``scale``."""
    n, k = q.shape
    blocks = q.astype(np.int8).reshape(n, k // 32, 32).view(np.uint8)
    d = np.full((n, k // 32, 1), scale, np.float16).view(np.uint8)
    return mx.array(np.concatenate([d, blocks], -1).reshape(n, -1))


def _exact(D, LR, gain, seed):
    """A mixer and a combine whose float32 sums are exact in any order:
    streams and layer output on a grid of 0.5 and integers, inject and
    gains powers of two, down rows and inject weights on grids of 2^-8,
    up rows with one nonzero weight (2^-7 times at most 127) each."""
    rng = np.random.default_rng(seed)
    m = _mixer(D, LR, gain=gain, seed=seed)
    K = 4 * D
    m.norm.weight = mx.array(2.0 ** rng.integers(-1, 2, K)).astype(gain)
    m.down.weight = _q8(rng.integers(-127, 128, (LR, K)), 2.0 ** -8)
    up = np.zeros((K, LR), np.int64)
    up[np.arange(K), rng.integers(0, LR, K)] = rng.integers(1, 128, K) * rng.choice([-1, 1], K)
    m.up.weight = _q8(up, 2.0 ** -7)
    m.inject.weight = mx.array(rng.integers(-64, 65, (4, K)) * 2.0 ** -8,
                               dtype=mx.float32)
    mx.eval(m.parameters())
    h0 = mx.array(rng.integers(-3, 4, (1, 1, 4, D)), dtype=mx.float32)
    out = mx.array(rng.integers(-2, 3, (1, 1, D))).astype(mx.bfloat16)
    inj = mx.array(2.0 ** rng.integers(-1, 2, (1, 1, 4)), dtype=mx.float32)
    return m, h0, out, inj


@pytest.mark.parametrize("gain", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("dims", [(512, 64), (2048, 256), (4096, 512)])
def test_where_every_sum_is_exact_the_regrouped_form_gives_kq_s_bits(
        gain, dims):
    """Sums exact in any order leave the order nothing to change: the
    regrouped row, inject and streams are kq's (fn at 8 lanes), for
    float32 and narrow rows, over 4 mixers."""
    for seed in range(4):
        m, h0, out, inj = _exact(*dims, gain, seed)
        for mt in (None, gain):
            want, got = (hf.hc_fold_mix(
                h0, m.norm.weight, m.down.weight, m.inject.weight,
                m.up.weight, m.norm.eps, mt, comb=(out, inj), form=f)
                for f in (("fn", 8), hf._REG))
            mx.eval(want, got)
            assert all(_same(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("dims", [(256, 32), (512, 64), (2048, 256),
                                  (2560, 320), (4096, 512)])
@pytest.mark.parametrize("narrow", [False, True])
def test_the_streams_and_the_copy_are_exact(dims, narrow):
    """The combined streams are the combine's bits; with the copy asked
    for, it is the float32 row cast to the gain's dtype; a narrow row is
    in the gain's dtype. Without a combine, the mixer of those streams
    gives the same row and inject."""
    m = _mixer(*dims)
    h0, out, inj = _inputs(dims[0])
    H = m.norm.weight.dtype
    mt = H if narrow else None

    def fold(h, comb=None, also16=False):
        return hf.hc_fold_mix(h, m.norm.weight, m.down.weight,
                              m.inject.weight, m.up.weight, m.norm.eps, mt,
                              comb=comb, form=hf._REG, also16=also16)

    got = fold(h0, (out, inj), also16=not narrow)
    mx.eval([g for g in got if g is not None])
    assert _same(got[2], q4._hc_combine(h0, out, inj))
    if narrow:
        assert got[0].dtype == H and len(got) == 3
    else:
        assert got[0].dtype == mx.float32
        assert _same(got[3], got[0].astype(H))
    plain = fold(got[2])
    assert plain[2] is None
    assert _same(plain[0], got[0]) and _same(plain[1], got[1])


@pytest.mark.skipif(not _NAX, reason="the default needs the tensor-op units")
def test_the_form_where_kq_s_default_is_fn_at_8_lanes(monkeypatch):
    assert hf.kq_form() == ("fn", 8)
    assert hf.fold_form() == hf._REG
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    assert hf.fold_form() == hf._REG
    monkeypatch.setenv("GMLX_Q4_HC_REGROUP", "0")
    assert hf.fold_form() == ("fn", 8)
    monkeypatch.delenv("GMLX_Q4_HC_REGROUP")
    monkeypatch.setenv("KQ_HC_EPI_LPR", "4")
    assert hf.fold_form() == ("fn", 4)
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    assert hf.fold_form() == ("jit", 8)


def test_a_gpu_without_the_tensor_op_units_keeps_kq_s_form(monkeypatch):
    monkeypatch.setattr(hf, "_nax", lambda: False)
    assert hf.fold_form() == hf.kq_form() == ("jit", 0)
    monkeypatch.setenv("KQ_HC_EPI_LPR", "8")
    assert hf.fold_form() == hf.kq_form() == ("fn", 8)


def test_the_dispatch_shapes(monkeypatch):
    """The regrouped fold runs its two kernels at their grids, and not
    kq's op."""
    D, LR = 2048, 256
    m = _mixer(D, LR)
    h0, out, inj = _inputs(D)
    m.arm_fold(hf._REG)
    # Run the one-time launch probe before spying on hf._kernels so the
    # dispatch count does not depend on an earlier test populating _REG_OK.
    assert m.foldable()
    real = hf._kernels()
    calls = []

    def spy(name, k):
        def run(**kw):
            calls.append((name, kw["grid"], kw["threadgroup"]))
            return k(**kw)
        return run

    spies = {n: spy(n, k) for n, k in real.items()}
    kq_calls = []
    op = q4._kq_hc_mix()
    monkeypatch.setattr(hf, "_kernels", lambda: spies)
    monkeypatch.setattr(q4, "_kq_hc_mix",
                        lambda: lambda *a, **k: kq_calls.append(1) or op(*a, **k))
    mx.eval(q4._mix_after(m, h0, out, inj, form=hf._REG))
    R, E = hf._RPT, hf._ESG
    assert calls == [(("reg", True), (32 * (LR // R + 1), 32, 1), (32, 8, 1)),
                     ("reg", (32 * D // E, E, 1), (32, E, 1))]
    assert kq_calls == []


def test_a_repeat_call_replays_the_kernels_without_building_them(
        monkeypatch):
    m = _mixer(512, 64)
    m.arm_fold(hf._REG)
    # Run the one-time launch probe before spying on hf._kernels so the
    # build count does not depend on an earlier test populating _REG_OK.
    assert m.foldable()
    real = hf._kernels()
    built = []

    def spy(k):
        def run(**kw):
            built.append(1)
            return k(**kw)
        return run

    monkeypatch.setattr(hf, "_kernels",
                        lambda: {n: spy(k) for n, k in real.items()})
    for seed in range(3):
        h0, out, inj = _inputs(512, seed=seed)
        got = m.fold(h0, out, inj)
        assert _same(got[0], q4._hc_combine(h0, out, inj))
    assert len(built) == 2


@pytest.mark.parametrize("gain", [mx.bfloat16, mx.float16])
def test_a_gpu_that_cannot_launch_the_regrouped_kernels_keeps_kq_s_form(
        monkeypatch, gain):
    """Where the regrouped epilogue's launch raises (a pipeline compiled
    to a lower thread ceiling), the plan is kq's form and the fold gives
    its bits; the launch is tried once a shape."""
    form = hf.kq_form()
    if form is None:
        pytest.skip("kq runs a form the fold does not copy")
    m = _mixer(512, 64, gain)
    h0, out, inj = _inputs(512)
    want = _fold(m, h0, (out, inj), form=form)
    mx.eval(want)
    monkeypatch.setattr(hf, "_REG_OK", {})
    assert _fold(m, h0, (out, inj)) is not None and len(hf._REG_OK) == 1
    assert all(hf._REG_OK.values())
    real = hf._kernels()
    tried = []

    def raising(*a, **kw):
        tried.append(1)
        raise RuntimeError("[metal_kernel] Threadgroup size too large")

    hf._kernels.cache_clear()
    hf._fold_fn.cache_clear()
    monkeypatch.setattr(hf, "_kernels", lambda: {
        **real, "reg": raising, "reg16": raising})
    monkeypatch.setattr(hf, "_REG_OK", {})
    got = _fold(m, h0, (out, inj))
    mx.eval(got)
    assert tried == [1] and list(hf._REG_OK.values()) == [False]
    for g, w in zip(got, want):
        assert mx.array_equal(g, w).item()
    mx.eval(_fold(m, h0, (out, inj)))
    assert tried == [1]


@pytest.mark.skipif(not _NAX, reason="the default needs the tensor-op units")
def test_a_model_loads_the_regrouped_form(monkeypatch):
    """Loaded with no lever, every one-row mixer that folds runs the
    regrouped kernels (GDN layers take the epilogue with the copy); the
    lever set after the load is not read; loaded with the lever off, the
    model folds through kq's form."""
    m = _model()
    assert m.model.__dict__["_hc_fold"] == hf._REG
    monkeypatch.setenv("GMLX_Q4_HC_REGROUP", "0")
    calls = _front_epi(monkeypatch)
    n = _folds(monkeypatch)
    _run(m, 1, 3)
    assert n == [True] * (3 * 7)
    assert set(calls) == {("reg", True), "reg", "reg16"}
    q4.arm_fold(m)
    assert m.model.__dict__["_hc_fold"] == ("fn", 8)


@pytest.mark.skipif(not _NAX, reason="regrouped fold needs tensor-op units")
@pytest.mark.parametrize("wu_dtype", [mx.bfloat16, mx.float16], ids=str)
def test_half_weight_up_regrouped_fold_matches_plain(wu_dtype):
    """Half-weight up projections (Q8_K_XL layout) take the reg_half/reg_half16
    epilogue and match the plain combine + mixer."""
    if mx.default_device().type != mx.DeviceType.gpu:
        pytest.skip("hc_fold requires Metal GPU")
    import mlx.nn as nn

    D, R = 256, 32
    m = _mixer(D, R, wu_dtype)
    up = nn.Linear(R, 4 * D, bias=False)
    up.weight = (mx.random.normal((4 * D, R)) * 0.05).astype(wu_dtype)
    m.up = up
    m.arm_fold(hf._REG)
    h, out, inj = _inputs(D)
    mx.eval(h, out, inj, m.parameters())

    plan = m._fold_plan()
    assert plan is not None

    comb = q4._hc_combine(h, out, inj, kern=False)
    want_mixed, want_inj = m(comb)
    mx.eval(comb, want_mixed, want_inj)

    x16 = []
    got_h, got_mixed, got_inj = m.fold(h, out, inj, x16=x16)
    mx.eval(got_h, got_mixed, got_inj, x16[0])
    assert _same(got_h, comb)
    np.testing.assert_allclose(
        np.array(got_mixed.astype(mx.float32)),
        np.array(want_mixed.astype(mx.float32)),
        rtol=2e-2, atol=2e-2,
    )
    np.testing.assert_allclose(
        np.array(got_inj.astype(mx.float32)),
        np.array(want_inj.astype(mx.float32)),
        rtol=2e-2, atol=2e-2,
    )
    assert _same(x16[0], got_mixed.astype(wu_dtype))
