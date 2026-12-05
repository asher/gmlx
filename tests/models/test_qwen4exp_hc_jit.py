"""The Qwen4 stream mixer (q8_0 down, float32 inject, half up) on float32
streams runs as two Metal kernels built for its shapes. They must give the
bits of kq's one-op mixer, and decline what they do not read."""
from __future__ import annotations

import os

import mlx.core as mx
import pytest

import gmlx.models.qwen4_exp.hc_jit as hj
import gmlx.models.qwen4_exp.model as q4

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernels need a real GPU and a GPU default device",
                allow_module_level=True)
if q4._kq_hc_mix() is None or "bf16" not in q4._kq_hc_mix_codecs():
    pytest.skip("needs the kq one-op mixer for float up rows",
                allow_module_level=True)

import mlx_kquant as kq  # noqa: E402
from mlx_kquant.nn import KQuantLinear  # noqa: E402

_TYPES = {"down_type": "q8_0", "inject_type": "", "up_type": ""}


@pytest.fixture(autouse=True)
def _fresh_kernels():
    hj._kernels.cache_clear()
    yield
    hj._kernels.cache_clear()


def _mixer(D, LR, gain=mx.bfloat16, up=mx.bfloat16, seed=0):
    """The mixer of a Qwen4 Q8_K file: q8_0 down, half up, float32
    inject, half norm gain."""
    mx.random.seed(seed)
    m = q4.HyperConnection(D, 4, LR, 1e-6)
    K = 4 * D
    m.norm.weight = (1.0 + 0.1 * mx.random.normal((K,))).astype(gain)
    lin = KQuantLinear(K, LR, bias=False, codec="q8_0")
    lin.weight = kq.quantize(0.02 * mx.random.normal((LR, K)), "q8_0")[0]
    m.down = lin
    m.up.weight = (0.05 * mx.random.normal((K, LR))).astype(up)
    m.inject.weight = 0.02 * mx.random.normal((4, K))
    m.eval()
    mx.eval(m.parameters())
    return m


def _args(m):
    return (m.norm.weight, m.down.weight, m.inject.weight, m.up.weight,
            m.norm.eps)


def _same(got, ref):
    return all(a.shape == b.shape and a.dtype == b.dtype
               and mx.array_equal(a, b).item() for a, b in zip(got, ref))


def _streams(shape, D, seed=1):
    """Streams of unlike scale, so a wrong statistic or a wrong stream
    shows."""
    mx.random.seed(seed)
    scale = mx.array([0.3, 1.0, 2.5, 7.0]).reshape(4, 1)
    return mx.random.normal((*shape, 4, D)) * scale


@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (3, 1), (1, 3), (4, 1),
                                   (1, 8), (9, 1), (16, 1)])
@pytest.mark.parametrize("dims", [(256, 32), (512, 64), (2048, 256),
                                  (2560, 320)])
def test_the_kernels_give_the_bits_of_the_kq_op(shape, dims):
    m = _mixer(*dims)
    h = _streams(shape, dims[0])
    got = hj.hc_jit_mix(h, *_args(m))
    assert got is not None
    assert _same(got, kq.hc_lowrank_mix(h, *_args(m), **_TYPES))
    narrow = hj.hc_jit_mix(h, *_args(m), mx.bfloat16)
    assert _same(narrow, kq.hc_lowrank_mix(h, *_args(m),
                                           mixed_dtype=mx.bfloat16, **_TYPES))


@pytest.mark.parametrize("gain", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("up", [mx.bfloat16, mx.float16])
def test_either_half_type_of_the_gain_and_the_up_rows(gain, up):
    m = _mixer(512, 64, gain, up)
    h = _streams((4, 1), 512)
    assert _same(hj.hc_jit_mix(h, *_args(m)),
                 kq.hc_lowrank_mix(h, *_args(m), **_TYPES))


def test_each_row_gets_what_it_gets_alone():
    m = _mixer(512, 64)
    h = _streams((16, 1), 512)
    mixed, inj = hj.hc_jit_mix(h, *_args(m))
    for r in range(16):
        one, one_inj = hj.hc_jit_mix(h[r:r + 1], *_args(m))
        assert mx.array_equal(one[0], mixed[r]).item()
        assert mx.array_equal(one_inj[0], inj[r]).item()
    # Rows differ, so a kernel that read row 0 for all would fail above.
    assert not mx.array_equal(mixed[0], mixed[1]).item()


def test_inputs_the_kernels_do_not_read_are_declined():
    m = _mixer(512, 64)
    g, wd, wi, wu, eps = _args(m)
    h = _streams((2, 1), 512)
    assert hj.hc_jit_mix(h, g, wd, wi, wu, eps) is not None
    declined = [
        (h.astype(mx.bfloat16), g, wd, wi, wu, eps),      # half streams
        (_streams((17, 1), 512), g, wd, wi, wu, eps),     # 17 rows
        (h[..., :3, :], g, wd, wi, wu, eps),              # three streams
        (h, g.astype(mx.float32), wd, wi, wu, eps),       # float32 gain
        (h, g, wd.astype(mx.float32), wi, wu, eps),       # a float down
        (h, g, wd[:, :-34], wi, wu, eps),                 # a short down row
        (h, g, wd, wi.astype(mx.bfloat16), wu, eps),      # half inject
        (h, g, wd, wi, wu.astype(mx.float32), eps),       # float32 up
        (h, g, wd, wi, wu[:, :32], eps),                  # another rank
        (h, g, wd, wi, wu, eps, mx.float16),              # row narrower than the gain
    ]
    for a in declined:
        assert hj.hc_jit_mix(*a) is None
    odd = _mixer(128, 32)                                 # 256 does not divide D
    assert hj.hc_jit_mix(_streams((1, 1), 128), *_args(odd)) is None


def test_a_cpu_default_device_is_declined():
    m = _mixer(512, 64)
    h = _streams((1, 1), 512)
    mx.set_default_device(mx.cpu)
    try:
        assert hj.hc_jit_mix(h, *_args(m)) is None
    finally:
        mx.set_default_device(mx.gpu)


@pytest.mark.parametrize("env", [("GMLX_Q4_HC_JIT", "0"),
                                 ("KQ_HC_MIX_FN", "2")])
def test_the_levers_keep_the_kq_op(monkeypatch, env):
    monkeypatch.setenv(*env)
    hj._kernels.cache_clear()
    m = _mixer(512, 64)
    assert hj.hc_jit_mix(_streams((1, 1), 512), *_args(m)) is None


def _spies(monkeypatch):
    calls = {"jit": 0, "kq": 0}
    jit, op = q4._hc_jit_mix, q4._kq_hc_mix()

    def spy_jit(*a):
        r = jit(*a)
        calls["jit"] += r is not None
        return r

    def spy_kq(*a, **k):
        calls["kq"] += 1
        return op(*a, **k)

    monkeypatch.setattr(q4, "_hc_jit_mix", spy_jit)
    monkeypatch.setattr(q4, "_kq_hc_mix", lambda: spy_kq)
    return calls


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (16, 1)])
def test_the_mixer_module_takes_the_kernels_with_the_op_s_output(
        monkeypatch, shape):
    m = _mixer(512, 64)
    h = _streams(shape, 512)
    want = kq.hc_lowrank_mix(h, *_args(m), **_TYPES)
    calls = _spies(monkeypatch)
    assert _same(m(h), want)
    assert calls == {"jit": 1, "kq": 0}
    # Readers that cast: the row comes back in the gain's type.
    m.__dict__["_hcmix_readers"] = (q4._VERIFY_EPOCH, True)
    if q4._hc_mix_narrow():
        got = m(h)
        assert got[0].dtype == mx.bfloat16
        assert _same(got, kq.hc_lowrank_mix(h, *_args(m),
                                            mixed_dtype=mx.bfloat16, **_TYPES))
        assert calls == {"jit": 2, "kq": 0}


def test_the_mixer_module_keeps_the_op_for_other_weights(monkeypatch):
    calls = _spies(monkeypatch)
    # A q8_0 up (Flash-Next), half streams, and a width 256 does not divide.
    q8up = _mixer(512, 64)
    lin = KQuantLinear(64, 2048, bias=False, codec="q8_0")
    lin.weight = kq.quantize(0.05 * mx.random.normal((2048, 64)), "q8_0")[0]
    q8up.up = lin
    q8up.__dict__.pop("_hcmix_cache", None)
    mx.eval(q8up(_streams((1, 1), 512)))
    mx.eval(_mixer(512, 64)(_streams((1, 1), 512).astype(mx.bfloat16)))
    mx.eval(_mixer(128, 32)(_streams((1, 1), 128)))
    assert calls == {"jit": 0, "kq": 3}
