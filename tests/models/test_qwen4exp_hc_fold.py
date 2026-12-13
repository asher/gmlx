"""The one-row Qwen4 mixer of a Q4_K_S file (q8_0 down and up, float32
inject, float32 streams) with the residual combine before it folded into
its front (hc_fold). hc_fold copies kq's kernels for that mixer, so:

- every form kq picks on some chip gives the bits of the combine and kq's
  one op: KQ_HC_EPI_LPR 0 (the default without the tensor-op units), 4, 8
  (the default with them) and 16, each forced by kq's own lever, and the
  norm and front pair under KQ_HC_MIX_FN=0. A kq change to
  kq_hc_lowrank_front_fn, kq_hc_lowrank_norm, kq_hc_lowrank_front or the
  epilogues fails here instead of moving gmlx's numbers.
- a form not copied declines, and the call keeps the combine and kq's op;
- the combine a layer leaves to the next layer's mixer does not escape a
  forward: the streams and logits equal the unfolded ones at the last
  layer, before a PLE layer, at a tap and in a verify of more rows;
- the form is read at load: a lever set before it picks its form, one set
  after it does not; a mixer's plan follows its weights;
- a repeat call replays the two kernels (mx.compile) without building
  them again;
- with a copy asked for, the epilogue also writes the float32 row in the
  gain's dtype, the cast's bits, and a GDN layer's decode step gets it.
Run on an Apple M5 Ultra (tensor-op units), each form forced by its lever,
with ``GMLX_Q4_HC_REGROUP=0``: the regrouped form, the default there, has
its own file (test_qwen4exp_hc_fold_regroup.py).
"""
from __future__ import annotations

import itertools
import os

import mlx.core as mx
import mlx.nn as nn
import pytest

import gmlx.models.qwen4_exp.hc_fold as hf
import gmlx.models.qwen4_exp.model as q4

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernels need a real GPU and a GPU default device",
                allow_module_level=True)
if q4._kq_hc_mix() is None:
    pytest.skip("needs the kq one-op mixer", allow_module_level=True)

import mlx_kquant as kq  # noqa: E402
from mlx_kquant.nn import KQuantLinear  # noqa: E402

_LEVERS = ("KQ_HC_EPI_LPR", "KQ_HC_MIX_FN", "KQ_HC_EPI_MMA",
           "KQ_HC_FRONT_MMA", "KQ_HC_FRONT_FN_NO", "KQ_HC_FRONT_FN_SPS",
           "GMLX_Q4_HC_FOLD")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in _LEVERS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GMLX_Q4_HC_REGROUP", "0")
    real = hf._kernels
    real.cache_clear()
    hf._fold_fn.cache_clear()
    yield
    real.cache_clear()
    hf._fold_fn.cache_clear()


def _mixer(D, LR, gain=mx.bfloat16, seed=0):
    """The mixer of a Qwen4 Q4_K_S file: q8_0 down and up, float32
    inject, half norm gain."""
    mx.random.seed(seed)
    m = q4.HyperConnection(D, 4, LR, 1e-6)
    K = 4 * D
    m.norm.weight = (1.0 + 0.1 * mx.random.normal((K,))).astype(gain)
    down = KQuantLinear(K, LR, bias=False, codec="q8_0")
    down.weight = kq.quantize(0.02 * mx.random.normal((LR, K)), "q8_0")[0]
    up = KQuantLinear(LR, K, bias=False, codec="q8_0")
    up.weight = kq.quantize(0.05 * mx.random.normal((K, LR)), "q8_0")[0]
    m.down, m.up = down, up
    m.inject.weight = 0.02 * mx.random.normal((4, K))
    m.eval()
    mx.eval(m.parameters())
    return m


def _inputs(D, shape=(1, 1), out_dtype=mx.bfloat16, seed=1):
    """Streams of unlike scale, a layer output and its inject."""
    mx.random.seed(seed)
    scale = mx.array([0.3, 1.0, 2.5, 7.0]).reshape(4, 1)
    h = mx.random.normal((*shape, 4, D)) * scale
    out = mx.random.normal((*shape, D)).astype(out_dtype)
    inj = 2.0 * mx.sigmoid(mx.random.normal((*shape, 4)))
    return h, out, inj


def _kq(m, h, narrow):
    kw = dict(m._hcmix_types(mx.float32))
    if narrow:
        kw["mixed_dtype"] = m.norm.weight.dtype
    return q4._kq_hc_mix()(h, m.norm.weight, m.down.weight, m.inject.weight,
                           m.up.weight, m.norm.eps, **kw)


def _fold(m, h, comb=None, narrow=False, form=None, also16=False):
    return hf.hc_fold_mix(h, m.norm.weight, m.down.weight, m.inject.weight,
                          m.up.weight, m.norm.eps,
                          m.norm.weight.dtype if narrow else None,
                          comb=comb, form=form, also16=also16)


def _same(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype
            and mx.array_equal(a, b).item())


# (KQ_HC_EPI_LPR, KQ_HC_MIX_FN) and the form kq runs at one row.
_NAX = bool(kq.nax_available())
_FORMS = [
    (None, None, ("fn", 8) if _NAX else ("jit", 0)),
    ("0", None, ("jit", 0)),
    ("4", None, ("fn", 4)),
    ("8", None, ("fn", 8)),
    ("16", None, ("fn", 16)),
    ("12", None, ("fn", 8) if _NAX else ("jit", 0)),  # not a lane count
    ("8", "0", ("jit", 8)),
    ("0", "0", ("jit", 0)),
]


def _set(monkeypatch, lanes, mix_fn):
    if lanes is not None:
        monkeypatch.setenv("KQ_HC_EPI_LPR", lanes)
    if mix_fn is not None:
        monkeypatch.setenv("KQ_HC_MIX_FN", mix_fn)


@pytest.mark.parametrize("lanes,mix_fn,form", _FORMS)
@pytest.mark.parametrize("dims", [(256, 32), (512, 64), (2048, 256),
                                  (2560, 320)])
@pytest.mark.parametrize("narrow", [False, True])
def test_each_kq_form_gives_the_bits_of_the_combine_and_the_kq_op(
        monkeypatch, lanes, mix_fn, form, dims, narrow):
    _set(monkeypatch, lanes, mix_fn)
    assert hf.kq_form() == form
    m = _mixer(*dims)
    h0, out, inj = _inputs(dims[0])
    h = q4._hc_combine(h0, out, inj)
    want = _kq(m, h, narrow)
    got = _fold(m, h0, (out, inj), narrow)
    assert got is not None
    assert _same(got[2], h)
    assert _same(got[0], want[0]) and _same(got[1], want[1])
    # Without a combine: the mixer of the streams as they are.
    plain = _fold(m, h, None, narrow)
    assert plain[2] is None
    assert _same(plain[0], want[0]) and _same(plain[1], want[1])


@pytest.mark.parametrize("lanes,mix_fn,form", _FORMS[1:5] + _FORMS[6:])
@pytest.mark.parametrize("gain", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("dims", [(512, 64), (2560, 320)])
def test_the_16_bit_copy_is_the_cast_of_the_float32_row(
        monkeypatch, lanes, mix_fn, form, gain, dims):
    _set(monkeypatch, lanes, mix_fn)
    assert hf.kq_form() == form
    m = _mixer(*dims, gain=gain)
    h0, out, inj = _inputs(dims[0])
    want = _fold(m, h0, (out, inj))
    got = _fold(m, h0, (out, inj), also16=True)
    assert len(got) == 4 and all(_same(a, b) for a, b in zip(got, want))
    assert got[3].dtype == gain
    assert mx.array_equal(got[3], want[0].astype(gain)).item()
    if gain == mx.bfloat16 and q4._hc_mix_narrow():
        # A row written in the gain's dtype has no copy to make.
        narrow = _fold(m, h0, (out, inj), narrow=True, also16=True)
        assert narrow[3] is None and narrow[0].dtype == gain


@pytest.mark.parametrize("out_dtype", [mx.float16, mx.float32])
def test_the_combine_of_other_output_types(monkeypatch, out_dtype):
    m = _mixer(512, 64)
    h0, out, inj = _inputs(512, out_dtype=out_dtype)
    h = q4._hc_combine(h0, out, inj)
    got = _fold(m, h0, (out, inj))
    assert _same(got[2], h)
    want = _kq(m, h, False)
    assert _same(got[0], want[0]) and _same(got[1], want[1])


def test_each_lane_count_where_its_bits_differ(monkeypatch):
    """kq's epilogue rounds its up sums to the half type before the gate,
    so its lane counts seldom differ in bits. Over these 24 mixers each
    pair of lane counts differs somewhere (the levers reach kq), and the
    fold gives kq's bits on every one, so each lane count's sum order is
    checked where it shows."""
    forms = (("0", None), ("4", None), ("8", None), ("16", None), ("8", "0"))
    seen = {}
    for seed in range(24):
        m = _mixer(2048, 256, gain=mx.float16, seed=seed)
        h0, out, inj = _inputs(2048, seed=seed + 1)
        h = q4._hc_combine(h0, out, inj)
        for lanes, mix_fn in forms:
            with pytest.MonkeyPatch.context() as mp:
                _set(mp, lanes, mix_fn)
                want = _kq(m, h, False)
                got = _fold(m, h0, (out, inj))
                assert _same(got[0], want[0]) and _same(got[1], want[1])
            seen[seed, lanes, mix_fn] = want[0]
    for a, b in itertools.combinations(forms[:4], 2):
        assert any(not mx.array_equal(seen[(s, *a)], seen[(s, *b)]).item()
                   for s in range(24)), (a, b)


@pytest.mark.parametrize("lanes", ["0", "4", "8", "16"])
def test_the_dispatch_shapes(monkeypatch, lanes):
    """The fold runs its two kernels at kq's grids, and not kq's op: a
    change that sent it elsewhere fails here."""
    monkeypatch.setenv("KQ_HC_EPI_LPR", lanes)
    D, LR = 2048, 256
    m = _mixer(D, LR)
    h0, out, inj = _inputs(D)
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
    m.arm_fold(hf.fold_form())
    got = q4._mix_after(m, h0, out, inj, form=hf.fold_form())
    mx.eval(got)
    n = int(lanes)
    if n:
        want = [(("fn", True), (32 * (LR // 4 + 1), 8, 1), (32, 8, 1)),
                ("mr", (32 * (D * n // 128), 4, 1), (32, 4, 1))]
    else:
        want = [(("jit", True), (256 * (LR // 8 + 1), 1, 1), (256, 1, 1)),
                ("lane", (D, 1, 1), (256, 1, 1))]
    assert calls == want
    assert kq_calls == []


@pytest.mark.parametrize("env", [
    {"KQ_HC_EPI_LPR": "8", "KQ_HC_EPI_MMA": "1"},
    {"KQ_HC_EPI_LPR": "8", "KQ_HC_FRONT_MMA": "1"},
    {"KQ_HC_EPI_LPR": "8", "KQ_HC_FRONT_FN_NO": "8"},
    {"KQ_HC_EPI_LPR": "8", "KQ_HC_FRONT_FN_SPS": "1"},
    {"KQ_HC_EPI_LPR": "8", "KQ_HC_FRONT_FN_SPS": "4"},
])
def test_a_form_not_copied_keeps_the_combine_and_the_kq_op(monkeypatch, env):
    """Levers no chip takes by default pick kq forms hc_fold does not copy
    (the MMA front and epilogue, eight down rows a threadgroup, one or
    four simdgroups a stream): the call keeps the combine and kq's op."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert hf.kq_form() is None
    m = _mixer(512, 64)
    h0, out, inj = _inputs(512)
    assert _fold(m, h0, (out, inj)) is None
    h = q4._hc_combine(h0, out, inj)
    want = _kq(m, h, False)
    m.arm_fold(hf.fold_form())
    assert not m.foldable()
    got = q4._mix_after(m, h0, out, inj, form=hf.fold_form())
    assert _same(got[0], h) and _same(got[1], want[0])
    assert _same(got[2], want[1])


def test_inputs_the_kernels_do_not_take_decline():
    m = _mixer(512, 64)
    h0, out, inj = _inputs(512)
    assert _fold(m, *_inputs(512, shape=(2, 1))[:1]) is None       # 2 rows
    assert _fold(m, h0.astype(mx.bfloat16), (out, inj)) is None    # half streams
    assert _fold(_mixer(128, 32), _inputs(128)[0]) is None         # D 128
    assert _fold(m, h0, (out[..., :256], inj)) is None
    assert _fold(m, h0, (out, inj.astype(mx.bfloat16))) is None
    m.arm_fold(hf.kq_form())
    assert m.foldable()
    float_up = _mixer(512, 64)
    float_up.up = nn.Linear(64, 2048, bias=False)
    float_up.arm_fold(hf.kq_form())
    assert not float_up.foldable()
    m.train()
    assert not m.foldable()


def test_a_plan_made_off_the_gpu_declines():
    """With the CPU as the default device a plan declines, so a mixer whose
    first fold runs there keeps the combine and kq's op."""
    m = _mixer(512, 64)
    form = hf.kq_form()
    w = (m.norm.weight, m.down.weight, m.inject.weight, m.up.weight,
         m.norm.eps)
    assert hf.plan(*w, form=form) is not None
    gpu = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert hf.plan(*w, form=form) is None
        m.arm_fold(form)
        assert not m.foldable()
    finally:
        mx.set_default_device(gpu)
    m.arm_fold(form)
    assert m.foldable()


def test_a_repeat_call_replays_the_kernels_without_building_them(
        monkeypatch):
    m = _mixer(512, 64)
    real = hf._kernels()
    built = []

    def spy(k):
        def run(**kw):
            built.append(1)
            return k(**kw)
        return run

    monkeypatch.setattr(hf, "_kernels",
                        lambda: {n: spy(k) for n, k in real.items()})
    m.arm_fold(hf.kq_form())
    for seed in range(3):
        h0, out, inj = _inputs(512, seed=seed)
        h = q4._hc_combine(h0, out, inj)
        got = m.fold(h0, out, inj)
        want = _kq(m, h, False)
        assert _same(got[0], h)
        assert _same(got[1], want[0]) and _same(got[2], want[1])
    # The front and the epilogue, built once: the later calls replay them.
    assert len(built) == 2


def test_a_mixer_s_plan_follows_its_weights():
    """New weights (a reload) rebuild the plan: the fold reads them, not
    the arrays it first checked. A LoRA wrapper (no weight of its own)
    has none."""
    m = _mixer(512, 64)
    m.arm_fold(hf.kq_form())
    h0, out, inj = _inputs(512)
    assert m.fold(h0, out, inj) is not None
    m.up.weight = kq.quantize(0.07 * mx.random.normal((2048, 64)), "q8_0")[0]
    m.inject.weight = 0.03 * mx.random.normal((4, 2048))
    h = q4._hc_combine(h0, out, inj)
    got = m.fold(h0, out, inj)
    want = _kq(m, h, False)
    assert _same(got[1], want[0]) and _same(got[2], want[1])

    class Wrap(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def __call__(self, x):
            return self.base(x)

    m.down = Wrap(m.down)
    assert not m.foldable() and m.fold(h0, out, inj) is None


def test_the_lever_turns_the_fold_off(monkeypatch):
    monkeypatch.setenv("GMLX_Q4_HC_FOLD", "0")
    hf._kernels.cache_clear()
    assert hf.fold_form() is None
    m = _mixer(512, 64)
    h0, out, inj = _inputs(512)
    assert _fold(m, h0, (out, inj)) is None
    m.arm_fold(hf.fold_form())
    assert not m.foldable()


# The model: a forward never lets a combine out of the loop.

class _Ple(nn.Module):
    """A stand-in PLE block: it must see the streams, never a combine
    left for a mixer."""

    def __call__(self, h, input_ids, cache, table, mask, gdn_sink=None):
        assert isinstance(h, mx.array)
        return h + 0.25 * mx.sin(h)


def _model(ple_at=None, narrow=False):
    args = q4.ModelArgs(
        hidden_size=256, num_hidden_layers=4, vocab_size=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        layer_types=["linear_attention", "linear_attention",
                     "full_attention", "linear_attention"],
        linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=32, linear_value_head_dim=32, num_experts=0,
        intermediate_size=64, hc_lowrank=32)
    m = q4.Model(args)
    mx.random.seed(0)
    m.load_weights([(k, mx.random.normal(v.shape) * 0.1)
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    m.set_dtype(mx.bfloat16)
    for i, layer in enumerate(m.layers):
        layer.hc_attn = _mixer(256, 32, seed=10 + 2 * i)
        layer.hc_ffn = _mixer(256, 32, seed=11 + 2 * i)
        if narrow:
            for hc in (layer.hc_attn, layer.hc_ffn):
                hc.__dict__["_hcmix_readers"] = (q4._VERIFY_EPOCH, True)
    if ple_at is not None:
        m.layers[ple_at].ple = _Ple()
    m.eval()
    mx.eval(m.parameters())
    q4.arm_fold(m)  # the load's read of the form
    return m


def _run(m, rows, steps, capture=None):
    """Streams, logits and cache states of a prefill of 5 tokens, then
    ``steps`` calls of ``rows`` tokens, on float32 streams."""
    mx.random.seed(7)
    emb = mx.random.normal((1, 5 + rows * steps, 256))
    ids = mx.arange(emb.shape[1]).reshape(1, -1) % 64
    cache = m.make_cache()
    mx.eval(m.model(ids[:, :5], cache, input_embeddings=emb[:, :5]))
    outs = []
    for s in range(steps):
        a = 5 + rows * s
        y, h = m.model(ids[:, a:a + rows], cache,
                       input_embeddings=emb[:, a:a + rows],
                       return_streams=True, capture=capture)
        mx.eval(y, h, [c.state for c in cache])
        outs += [y, h]
    return outs + [x for c in cache for x in c.state if x is not None]


def _folds(monkeypatch):
    n = []
    real = q4._hc_fold_run

    def count(*a, **k):
        r = real(*a, **k)
        n.append(r is not None)
        return r

    monkeypatch.setattr(q4, "_hc_fold_run", count)
    return n


def _off(monkeypatch, m, *a, **k):
    """The run of a model loaded with ``GMLX_Q4_HC_FOLD=0``; the model is
    then armed again as it was."""
    form = m.model.__dict__["_hc_fold"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GMLX_Q4_HC_FOLD", "0")
        hf._kernels.cache_clear()
        try:
            assert q4.arm_fold(m) == 0
            return _run(m, *a, **k)
        finally:
            hf._kernels.cache_clear()
            q4.arm_fold(m, form)


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("ple_at,folds", [(None, 7), (2, 6)])
def test_decode_steps_keep_the_streams(monkeypatch, narrow, ple_at, folds):
    """Every layer folds both combines but the first layer's (no combine
    before it) and a PLE layer's first; the last layer's combine never
    leaves the forward."""
    if narrow and not q4._hc_mix_narrow():
        pytest.skip("the kq mixer writes no 16-bit row")
    m = _model(ple_at, narrow)
    want = _off(monkeypatch, m, 1, 3)
    n = _folds(monkeypatch)
    got = _run(m, 1, 3)
    assert n == [True] * (3 * folds)
    assert len(got) == len(want)
    assert all(_same(a, b) for a, b in zip(got, want))


def test_a_load_off_the_gpu_folds_from_the_first_call_on_it(monkeypatch):
    """A model armed off the GPU reads the fold's form at its first call on
    the GPU, and folds as a model loaded there does."""
    m = _model()
    form = m.model.__dict__["_hc_fold"]
    assert form is not None
    n = _folds(monkeypatch)
    want = _run(m, 1, 3)
    folds = list(n)
    n.clear()
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert q4.arm_fold(m) == 0
    finally:
        mx.set_default_device(dev)
    got = _run(m, 1, 3)
    assert m.model.__dict__["_hc_fold"] == form
    assert n == folds and folds
    assert all(_same(a, b) for a, b in zip(got, want, strict=True))


def test_a_tap_reads_the_combined_streams(monkeypatch):
    m = _model()
    sink_off, sink_on = [], []
    want = _off(monkeypatch, m, 1, 2, capture=([1], sink_off))
    n = _folds(monkeypatch)
    got = _run(m, 1, 2, capture=([1], sink_on))
    assert n == [True] * (2 * 6)
    assert all(_same(a, b) for a, b in zip(got, want))
    assert len(sink_on) == len(sink_off) == 2
    assert all(_same(a, b) for a, b in zip(sink_on, sink_off))


def test_a_verify_of_more_rows_does_not_fold(monkeypatch):
    m = _model()
    want = _off(monkeypatch, m, 3, 2)
    n = _folds(monkeypatch)
    got = _run(m, 3, 2)
    assert n == []
    assert all(_same(a, b) for a, b in zip(got, want))


def test_a_layer_called_alone_does_not_fold(monkeypatch):
    """Outside the model's loop a layer has no form: no fold, no
    pending combine, whatever ``pend`` says."""
    m = _model()
    n = _folds(monkeypatch)
    h = mx.random.normal((1, 1, 4, 256))
    y = m.layers[2](h, mx.array([[3]]), cache=None, pend=True)
    assert isinstance(y, mx.array) and n == []


def _front_epi(monkeypatch):
    """The (front, epilogue) kernel names each fold call ran."""
    real = hf._kernels()
    calls = []

    def spy(name, k):
        def run(**kw):
            calls.append(name)
            return k(**kw)
        return run

    monkeypatch.setattr(hf, "_kernels",
                        lambda: {n: spy(n, k) for n, k in real.items()})
    hf._fold_fn.cache_clear()
    return calls


@pytest.mark.parametrize("lanes,mix_fn,form", [
    ("0", None, ("jit", 0)), ("4", None, ("fn", 4)), ("8", "0", ("jit", 8))])
def test_a_lever_set_before_load_picks_its_form(monkeypatch, lanes, mix_fn,
                                                form):
    _set(monkeypatch, lanes, mix_fn)
    m = _model()
    assert m.model.__dict__["_hc_fold"] == form
    want = _off(monkeypatch, m, 1, 2)
    calls = _front_epi(monkeypatch)
    n = _folds(monkeypatch)
    got = _run(m, 1, 2)
    assert n == [True] * (2 * 7)
    assert all(_same(a, b) for a, b in zip(got, want))
    epi = "mr" if form[1] else "lane"
    # GDN layers take the epilogue that also writes the 16-bit copy.
    assert set(calls) == {(form[0], True), epi, epi + "16"}


@pytest.mark.parametrize("cpu_load", [False, True])
def test_a_lever_set_after_load_is_not_read(monkeypatch, cpu_load):
    """Nor after a load off the GPU, whose first call on it folds with the
    form the levers gave at load."""
    m = _model()
    form = m.model.__dict__["_hc_fold"]
    if cpu_load:
        dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            q4.arm_fold(m)
        finally:
            mx.set_default_device(dev)
    monkeypatch.setenv("KQ_HC_EPI_LPR", "16" if form[1] != 16 else "4")
    monkeypatch.setenv("KQ_HC_MIX_FN", "0")
    calls = _front_epi(monkeypatch)
    _run(m, 1, 1)
    epi = "mr" if form[1] else "lane"
    # GDN layers take the epilogue that also writes the 16-bit copy.
    assert set(calls) == {(form[0], True), epi, epi + "16"}
    assert m.model.__dict__["_hc_fold"] == form
    # A mixer not yet folded through still holds the form read at load.
    held = {x.__dict__["_fold"][0] for x in m.modules()
            if isinstance(x, q4.HyperConnection) and "_fold" in x.__dict__}
    assert {getattr(f, "form", f) for f in held} == {form}


@pytest.mark.parametrize("narrow,lever,copies", [
    (False, None, True), (True, None, False), (False, "0", False)])
def test_a_gdn_layer_gets_the_copy_from_the_fold(monkeypatch, narrow, lever,
                                                copies):
    """A GDN layer after a folded combine (layers 1 and 3; layer 0 has no
    combine before it) gets its row's 16-bit copy from the fold's
    epilogue, for its k-quant rows; not with a row in 16 bits already or
    with ``GMLX_Q4_MIXED16=0``."""
    if narrow and not q4._hc_mix_narrow():
        pytest.skip("the kq mixer writes no 16-bit row")
    m = _model(narrow=narrow)
    seen = []
    real = q4.GatedDeltaNet.__call__

    def gdn(self, inputs, *a, x16=None, **k):
        seen.append((inputs, x16))
        return real(self, inputs, *a, x16=x16, **k)

    monkeypatch.setattr(q4.GatedDeltaNet, "__call__", gdn)
    if lever is not None:
        monkeypatch.setenv("GMLX_Q4_MIXED16", lever)
    q4._mixed16.cache_clear()
    n = _folds(monkeypatch)
    try:
        _run(m, 1, 1)
    finally:
        q4._mixed16.cache_clear()
    assert n == [True] * 7
    step = seen[-3:]        # the decode step's three GDN layers
    assert step[0][1] is None
    for inputs, x16 in step[1:]:
        if not copies:
            assert x16 is None
            continue
        assert inputs.dtype == mx.float32 and x16.dtype == mx.bfloat16
        assert mx.array_equal(x16, inputs.astype(mx.bfloat16)).item()
