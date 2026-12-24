"""qwen4exp prefill-path coverage: HC prefill kernels (norm/epi/combine/
inject) vs the eager ops, the MoE residual-dtype contract, the QSA
prefill dispatch (split-regime and ragged-L) vs the dense token-mask
reference, and the QSA training route through blocked attention."""

from __future__ import annotations


import math

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from helpers import _real_apple_gpu
from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta

import gmlx.models.qwen4_exp.model as q4
from gmlx.load.config_synth import synthesize_config
from gmlx.models.qwen4_exp.model import (
    Attention,
    HyperConnection,
    Model,
    ModelArgs,
    QSAKVCache,
    SparseMoeBlock,
    ensure_registered,
)
from gmlx.tune.indices import install_index_stop_gradient


gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")


# HC prefill kernels


def _hc_module(hidden=256, hc=4, lowrank=32, dtype=mx.bfloat16):
    mx.random.seed(11)
    m = HyperConnection(hidden, hc, lowrank, eps=1e-6)
    m.norm.weight = mx.random.normal((hc * hidden,)).astype(dtype) * 0.1 + 1.0
    m.down.weight = (mx.random.normal(m.down.weight.shape) * 0.05).astype(dtype)
    m.up.weight = (mx.random.normal(m.up.weight.shape) * 0.05).astype(dtype)
    # the loader keeps inject weights fp32
    m.inject.weight = mx.random.normal(m.inject.weight.shape) * 0.05
    return m


def _eager_arm(fn):
    """Run ``fn`` with the HC prefill kernels disarmed (ops fallback)."""
    saved = q4._hc_prefill_kerns
    q4._hc_prefill_kerns = False
    try:
        return fn()
    finally:
        q4._hc_prefill_kerns = saved


@gpu_only
def test_hc_inject_kern_matches_fp32_matmul():
    B, T, hc, hidden = 1, 32, 4, 256
    mx.random.seed(3)
    xf = mx.random.normal((B, T, hc * hidden)).astype(mx.bfloat16)
    w = mx.random.normal((hc, hc * hidden)) * 0.05
    got = q4._hc_inject_kern(xf, w)
    assert got is not None
    mx.eval(got)
    # float64 reference: mx.matmul's fp32 GEMM runs TF32 on M5-class GPUs,
    # so it is the noisier arm; the kernel accumulates exact fp32
    import numpy as np
    ref = (np.asarray(xf.astype(mx.float32), dtype=np.float64)
           @ np.asarray(w, dtype=np.float64).T)
    assert got.dtype == mx.float32
    assert float(np.abs(np.asarray(got, dtype=np.float64) - ref).max()) < 1e-5


@gpu_only
def test_hc_inject_kern_guards():
    hc, n = 4, 1024
    w = mx.zeros((hc, n))
    small = mx.zeros((1, 4, n), dtype=mx.bfloat16)
    assert q4._hc_inject_kern(small, w) is None          # B*T <= 8
    odd = mx.zeros((1, 32, n + 32), dtype=mx.bfloat16)
    assert q4._hc_inject_kern(odd, mx.zeros((hc, n + 32))) is None  # N % 256
    f32x = mx.zeros((1, 32, n))
    assert q4._hc_inject_kern(f32x, w) is None           # fp32 activations
    bf16w = mx.zeros((hc, n), dtype=mx.bfloat16)
    x = mx.zeros((1, 32, n), dtype=mx.bfloat16)
    assert q4._hc_inject_kern(x, bf16w) is None          # non-fp32 weight


@gpu_only
def test_hc_call_kernel_path_matches_eager():
    m = _hc_module()
    B, T, hc, hidden = 1, 32, 4, 256
    mx.random.seed(5)
    h = mx.random.normal((B, T, hc, hidden)).astype(mx.bfloat16)
    mixed_k, inj_k = m(h)
    mixed_e, inj_e = _eager_arm(lambda: m(h))
    mx.eval(mixed_k, inj_k, mixed_e, inj_e)
    assert mixed_k.dtype == mixed_e.dtype == mx.bfloat16
    dm = mx.abs(mixed_k.astype(mx.float32) - mixed_e.astype(mx.float32))
    di = mx.abs(inj_k - inj_e)
    # the kernels mirror the eager rounding points; residual is the fp32
    # sigmoid lsb class plus the inject GEMV's reduction order
    assert float(dm.max()) < 2e-2
    assert float(di.max()) < 2e-2


@gpu_only
def test_hc_combine_kernel_matches_ops():
    B, T, hc, hidden = 1, 32, 4, 256
    mx.random.seed(7)
    h = mx.random.normal((B, T, hc, hidden)).astype(mx.bfloat16)
    out = mx.random.normal((B, T, hidden)).astype(mx.bfloat16)
    # live inj is 2*sigmoid(...), so (0, 2)
    inj = 2.0 * mx.sigmoid(mx.random.normal((B, T, hc)))
    got = q4._hc_combine_kern(h, out, inj)
    assert got is not None
    # the ops fallback keeps the fp32 promotion (that is the escape
    # hatch's contract); the kernel result differs by its two InT
    # roundings, so compare in the bf16 grid at a couple of ulps
    ref = q4._hc_combine_ops(h, out, inj).astype(mx.bfloat16)
    mx.eval(got, ref)
    assert got.dtype == mx.bfloat16
    d = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    assert float(d.max()) < 6e-2


# MoE residual-dtype contract (the fp32 stream poison regression)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_moe_output_keeps_activation_dtype(dtype):
    args = ModelArgs(hidden_size=64, num_experts=8, num_experts_per_tok=2,
                     moe_intermediate_size=32,
                     shared_expert_intermediate_size=32,
                     num_hidden_layers=1)
    moe = SparseMoeBlock(args)
    moe.set_dtype(dtype)
    # the loader keeps router weights fp32; the weighted sum must still
    # return the activation dtype or every downstream layer runs fp32
    moe.gate.weight = moe.gate.weight.astype(mx.float32)
    # the expert matmuls return the activation dtype on every backend;
    # stub them (CPU gather_mm is fp32-only) so the test pins the
    # routing-scores promotion path itself
    moe.switch_mlp = lambda x, inds: mx.ones(
        inds.shape + (x.shape[-1],), dtype=x.dtype)
    x = mx.random.normal((1, 16, 64)).astype(dtype)
    y = moe(x)
    mx.eval(y)
    assert y.dtype == dtype


# QSA prefill dispatch vs the dense token-mask reference


def _qsa_args():
    return ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=12, num_key_value_heads=1,
                     head_dim=256, indexer_budget=8, compress_ratios=[4],
                     layer_types=["full_attention"])


def _qsa_layer(dtype=mx.bfloat16):
    mx.random.seed(13)
    layer = Attention(_qsa_args(), 0)
    layer.set_dtype(dtype)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
    return layer


def _run_arm(layer, xs, kernel: bool):
    """Forward each window in ``xs`` through a fresh cache; ``kernel=False``
    disarms the kq block-sparse handle so dispatch falls back to the dense
    token-mask SDPA reference."""
    saved = q4._kq_bs_prefill
    if not kernel:
        q4._kq_bs_prefill = lambda: None
    try:
        cache = QSAKVCache(ratio=4)
        outs = [layer(x, mask=None, cache=cache) for x in xs]
        mx.eval(*outs)
        return outs
    finally:
        q4._kq_bs_prefill = saved


def _assert_close(a, b, tol):
    d = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
    assert float(d.max()) < tol, float(d.max())


@gpu_only
@pytest.mark.parametrize("L", [44, 45])
def test_qsa_prefill_dispatch_matches_dense_mask(L):
    """L=44: aligned split-regime window. L=45: ragged-L window (split
    head + gathered tail) -- the serve one-shot shape class."""
    if q4._kq_bs_prefill() is None:
        pytest.skip("kq block-sparse prefill kernel unavailable")
    layer = _qsa_layer()
    mx.random.seed(17)
    x = mx.random.normal((1, L, 128)).astype(mx.bfloat16)
    (got,) = _run_arm(layer, [x], kernel=True)
    (ref,) = _run_arm(layer, [x], kernel=False)
    _assert_close(got, ref, 2e-2)


@gpu_only
def test_qsa_ragged_all_sparse_matches_dense_mask():
    """Ragged second window past the sparse boundary (block-sparse head +
    gathered tail at offset > 0)."""
    if q4._kq_bs_prefill() is None:
        pytest.skip("kq block-sparse prefill kernel unavailable")
    layer = _qsa_layer()
    mx.random.seed(19)
    x1 = mx.random.normal((1, 64, 128)).astype(mx.bfloat16)
    x2 = mx.random.normal((1, 13, 128)).astype(mx.bfloat16)
    _, got = _run_arm(layer, [x1, x2], kernel=True)
    _, ref = _run_arm(layer, [x1, x2], kernel=False)
    _assert_close(got, ref, 2e-2)


def _qsa16_layer(dtype=mx.bfloat16):
    """16 heads on 2 KV heads, the Qwen4 35B grouping: the paged-rows
    kernel takes it, the block-sparse kernel (12 a KV head) does not."""
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=16, num_key_value_heads=2,
                     head_dim=256, indexer_budget=8, compress_ratios=[4],
                     layer_types=["full_attention"])
    mx.random.seed(13)
    layer = Attention(args, 0)
    layer.set_dtype(dtype)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
    return layer


@pytest.fixture
def qsa_paths(monkeypatch):
    seen = []
    for name in ("_split_regime_prefill", "_rows_attention"):
        real = getattr(Attention, name)

        def spy(self, *a, _real=real, _name=name, **kw):
            seen.append(_name)
            return _real(self, *a, **kw)

        monkeypatch.setattr(Attention, name, spy)
    mask = q4._qsa_token_mask

    def mask_spy(*a, **kw):
        seen.append("dense_mask")
        return mask(*a, **kw)

    monkeypatch.setattr(q4, "_qsa_token_mask", mask_spy)
    return seen


def _windows(layer, xs):
    cache = QSAKVCache(ratio=4)
    outs = [layer(x, mask="causal", cache=cache) for x in xs]
    mx.eval(*outs)
    return outs


def _x(L, seed, dtype=mx.bfloat16):
    mx.random.seed(seed)
    return mx.random.normal((1, L, 128)).astype(dtype)


@gpu_only
@pytest.mark.parametrize("lens", [(44,), (45,), (301,), (5, 44), (9, 300)])
def test_qsa_boundary_window_splits_for_a_rows_head_grouping(
        monkeypatch, qsa_paths, lens):
    """A window that spans the causal to sparse boundary runs its causal
    queries dense and the rest through the paged-rows kernel, for a head
    grouping the block-sparse kernel does not take; the dense token mask
    is the reference."""
    if not q4._kq_rows_prefill() or q4._kq_paged_rows() is None:
        pytest.skip("kq paged-rows prefill kernel unavailable")
    layer = _qsa16_layer()
    xs = [_x(L, 17 + i) for i, L in enumerate(lens)]
    got = _windows(layer, xs)
    assert qsa_paths[-2:] == ["_split_regime_prefill", "_rows_attention"]
    assert "dense_mask" not in qsa_paths
    qsa_paths.clear()
    monkeypatch.setenv("GMLX_Q4_QSA_SPLIT_ROWS", "0")
    ref = _windows(layer, xs)
    assert qsa_paths[-1] == "dense_mask"
    assert "_split_regime_prefill" not in qsa_paths
    _assert_close(got[-1], ref[-1], 2e-2)
    # The window has sparse queries: a causal mask alone is another output.
    d = mx.abs(got[-1].astype(mx.float32) - ref[-1].astype(mx.float32)).max()
    causal = mx.abs(got[-1].astype(mx.float32)).max()
    assert float(d) < 0.05 * float(causal)


@gpu_only
@pytest.mark.parametrize("why", ["float32", "few_sparse", "all_causal"])
def test_qsa_boundary_window_keeps_the_dense_mask_off_the_rows_guard(
        qsa_paths, why):
    if not q4._kq_rows_prefill() or q4._kq_paged_rows() is None:
        pytest.skip("kq paged-rows prefill kernel unavailable")
    # 11 causal queries, then sparse ones: 16 of them are not a prefill
    # block for the rows kernel.
    dtype = mx.float32 if why == "float32" else mx.bfloat16
    L = {"float32": 44, "few_sparse": 27, "all_causal": 13}[why]
    layer = _qsa16_layer(dtype)
    _windows(layer, [_x(L, 17, dtype)])
    assert "_split_regime_prefill" not in qsa_paths
    assert qsa_paths.count("dense_mask") == 1


@gpu_only
def test_qsa_sparse_prefill_page_bound_has_the_bits_of_the_host_read(
        monkeypatch):
    """The page lists sized by the widest union a window can have against
    the lists sized by a host read of the widest one
    (GMLX_Q4_QSA_BS_STATIC_PAGES=0), at a second window past the sparse
    boundary."""
    if q4._kq_bs_prefill() is None:
        pytest.skip("kq block-sparse prefill kernel unavailable")
    layer = _qsa_layer()
    mx.random.seed(23)
    xs = [mx.random.normal((1, n, 128)).astype(mx.bfloat16) for n in (64, 40)]
    monkeypatch.delenv("GMLX_Q4_QSA_BS_STATIC_PAGES", raising=False)
    got = _run_arm(layer, xs, kernel=True)
    monkeypatch.setenv("GMLX_Q4_QSA_BS_STATIC_PAGES", "0")
    ref = _run_arm(layer, xs, kernel=True)
    for g, r in zip(got, ref):
        assert mx.array_equal(g, r).item()


@gpu_only
def test_prefill_forward_submits_each_layer_with_the_same_bits(monkeypatch):
    """A forward of prefill width submits its table rows, then each layer
    but the last as it is built; a decode step does not;
    GMLX_Q4_LAST_LAZY=0 submits the last layer too, GMLX_Q4_PLE_EARLY=0
    leaves the rows to their layer and GMLX_Q4_PREFILL_PIPELINE=0 builds
    the forward whole, each with the same output."""
    m = _train_model()
    m.eval()
    assert sum("ple" in layer for layer in m.layers) == 1
    mx.random.seed(31)
    ids = mx.random.randint(0, 32, (1, 40))
    calls = []
    real = mx.async_eval
    monkeypatch.setattr(q4.mx, "async_eval",
                        lambda *a: calls.append(len(a)) or real(*a))
    monkeypatch.delenv("GMLX_Q4_PREFILL_PIPELINE", raising=False)
    monkeypatch.delenv("GMLX_Q4_PLE_EARLY", raising=False)
    monkeypatch.setenv("GMLX_Q4_LAST_LAZY", "1")
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    got = m(ids, cache=m.make_cache())
    mx.eval(got)
    assert len(calls) == len(m.layers)
    del calls[:]
    monkeypatch.setenv("GMLX_Q4_LAST_LAZY", "0")
    every = m(ids, cache=m.make_cache())
    mx.eval(every)
    assert len(calls) == len(m.layers) + 1
    assert mx.array_equal(got, every).item()
    del calls[:]
    monkeypatch.delenv("GMLX_Q4_LAST_LAZY")
    monkeypatch.setenv("GMLX_Q4_PLE_EARLY", "0")
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    late = m(ids, cache=m.make_cache())
    mx.eval(late)
    assert len(calls) == len(m.layers) - 1
    assert mx.array_equal(got, late).item()
    del calls[:]
    c = m.make_cache()
    mx.eval(m(ids[:, :1], cache=c))
    assert not calls
    monkeypatch.setenv("GMLX_Q4_PREFILL_PIPELINE", "0")
    ref = m(ids, cache=m.make_cache())
    mx.eval(ref)
    assert not calls
    assert mx.array_equal(got, ref).item()


@gpu_only
def test_prefill_forward_submits_a_drafter_tap_with_its_layer(monkeypatch):
    """A layer the DFlash drafter taps is submitted with its stream mean,
    which has the bits of the tap a forward built whole takes."""
    m = _train_model()
    m.eval()
    mx.random.seed(31)
    ids = mx.random.randint(0, 32, (1, 40))
    taps = (1, 3)
    subs = []
    real = mx.async_eval
    monkeypatch.setattr(q4.mx, "async_eval",
                        lambda *a: subs.append(a) or real(*a))
    monkeypatch.setenv("GMLX_Q4_PLE_EARLY", "0")
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    monkeypatch.delenv("GMLX_Q4_PREFILL_PIPELINE", raising=False)
    caps = []
    mx.eval(m.model(ids, m.make_cache(), capture=(taps, caps)))
    assert [len(s) for s in subs] == [2 if i in taps else 1
                                      for i in range(len(m.layers))]
    assert all(subs[i][1] is cap for i, cap in zip(taps, caps))
    monkeypatch.setenv("GMLX_Q4_PREFILL_PIPELINE", "0")
    whole = []
    mx.eval(m.model(ids, m.make_cache(), capture=(taps, whole)))
    assert len(whole) == len(caps) == len(taps)
    for g, r in zip(caps, whole):
        assert mx.array_equal(g, r).item()


def _leaves(tree):
    return [v for _, v in tree_flatten(tree)]


@gpu_only
def test_prefill_forward_leaves_its_last_layer_to_the_caller(monkeypatch):
    """Two prefill chunks that evaluate only the cache states, as a served
    prompt does: the last layer is not submitted, the states have the bits
    of chunks that ran it, and so does each chunk's output, read after the
    next chunk. A drafter tap below the last layer changes nothing."""
    m = _train_model()
    m.eval()
    mx.random.seed(31)
    ids = mx.random.randint(0, 32, (1, 76))
    last = len(m.layers) - 1
    subs = []
    real = mx.async_eval
    monkeypatch.setattr(q4.mx, "async_eval",
                        lambda *a: subs.append(a) or real(*a))
    monkeypatch.setenv("GMLX_Q4_PLE_EARLY", "0")
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    monkeypatch.delenv("GMLX_Q4_PREFILL_PIPELINE", raising=False)

    def chunks(lazy, taps=()):
        monkeypatch.setenv("GMLX_Q4_LAST_LAZY", "1" if lazy else "0")
        del subs[:]
        cache, outs, caps, counts = m.make_cache(), [], [], []
        for part in (ids[:, :40], ids[:, 40:]):
            n = len(subs)
            outs.append(m.model(part, cache, capture=(taps, caps)))
            counts.append([len(sub) for sub in subs[n:]])
            mx.eval([c.state for c in cache])
        states = _leaves([c.state for c in cache])
        mx.eval(outs, caps)
        return outs, states, caps, counts

    got, got_states, _, counts = chunks(True)
    assert counts == [[1] * last] * 2
    ref, ref_states, _, counts = chunks(False)
    assert counts == [[1] * (last + 1)] * 2
    assert len(got_states) == len(ref_states) > 0
    for g, r in zip(got_states + got, ref_states + ref):
        assert g.dtype == r.dtype and mx.array_equal(g, r).item()
    # the chunks differ and the second reads the first's cache
    assert not mx.array_equal(got[0][:, :36], got[1]).item()
    tapped, _, caps, counts = chunks(True, taps=(1,))
    assert counts == [[2 if i == 1 else 1 for i in range(last)]] * 2
    for g, r in zip(tapped, ref):
        assert mx.array_equal(g, r).item()
    assert len(caps) == 2


@gpu_only
def test_prefill_forward_runs_a_deferred_clear_after_its_first_submit(
        monkeypatch):
    """A cache clear a chunk left for the GPU's next work runs once during
    the next prefill forward after enough rows are submitted to keep the GPU
    busy, and a decode step leaves it waiting."""
    from gmlx.gen import deferred_clear

    m = _train_model()
    m.eval()
    mx.random.seed(31)
    ids = mx.random.randint(0, 32, (1, 40))
    events = []
    real = mx.async_eval
    monkeypatch.setattr(q4.mx, "async_eval",
                        lambda *a: events.append("submit") or real(*a))
    monkeypatch.setattr(deferred_clear, "clear_now",
                        lambda: (events.append("clear"),
                                 deferred_clear.settled()))
    monkeypatch.setattr(deferred_clear, "_pending", True)
    mx.eval(m(ids[:, :1], cache=m.make_cache()))
    assert events == [] and deferred_clear.pending()
    monkeypatch.setenv("GMLX_Q4_PLE_EARLY", "0")
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    mx.eval(m(ids, cache=m.make_cache()))
    # Short tail chunk waits until multiple layers are queued before clearing.
    assert events[0] == "submit" and "clear" in events
    assert events.index("clear") == max(0, len(m.layers) - 2) + 1
    assert events.count("clear") == 1 and not deferred_clear.pending()
    # Large chunk (B * T >= 2048) clears right after the first layer submit.
    events.clear()
    big = mx.random.randint(0, 32, (64, 32))
    monkeypatch.setattr(deferred_clear, "_pending", True)
    mx.eval(m(big, cache=m.make_cache()))
    assert events[:3] == ["submit", "clear", "submit"]
    assert events.count("clear") == 1 and not deferred_clear.pending()


@gpu_only
@pytest.mark.parametrize("L", [1, 3])
def test_qsa_gathered_decode_batches_rows(L):
    """Two rows decoded together past the sparse boundary take the gathered
    path and match each row decoded alone."""
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=4, num_key_value_heads=1,
                     head_dim=64, indexer_budget=8, compress_ratios=[4],
                     layer_types=["full_attention"])
    mx.random.seed(23)
    layer = Attention(args, 0)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = mx.random.normal(lin.weight.shape) * 0.05
    x = mx.random.normal((2, 40, 128))
    xd = mx.random.normal((2, L, 128))

    def decode(rows):
        cache = QSAKVCache(ratio=4)
        layer(x[rows], mask=None, cache=cache)
        return layer(xd[rows], mask=None, cache=cache)

    both = decode(slice(0, 2))
    # fp32 GEMM runs TF32 on M5-class GPUs while a one-row GEMV is exact
    for i in range(2):
        _assert_close(both[i:i + 1], decode(slice(i, i + 1)), 2e-3)


def test_score_head_weights_are_kept_per_shape():
    w = q4._kq_score_weights(1, 4, 4, 128, mx.bfloat16)
    assert w is q4._kq_score_weights(1, 4, 4, 128, mx.bfloat16)
    assert w is not q4._kq_score_weights(1, 2, 4, 128, mx.bfloat16)
    assert q4._kq_score_weights(1, 4, 4, 128, mx.float16).dtype == mx.float16
    want = mx.full((1, 4, 4), 1.0 / math.sqrt(128), dtype=mx.bfloat16)
    assert w.dtype == mx.bfloat16 and mx.array_equal(w, want).item()


# QSA training route


def _train_model():
    """Tiny full model (indexer budget 8 = 2 blocks of 4) with unit q/k
    norms on the QSA layer, so its scores are not flat."""
    ensure_registered()
    cfg = synthesize_config(_qwen4exp_meta(True, True), _QWEN4EXP_SHAPES)
    m = Model(ModelArgs.from_dict(cfg))
    mx.random.seed(29)
    m.load_weights([(k, mx.random.normal(v.shape) * 0.1)
                    for k, v in tree_flatten(m.parameters())])
    attn = m.layers[3].self_attn
    attn.q_norm.weight = mx.full(attn.q_norm.weight.shape, 3.0)
    attn.k_norm.weight = mx.full(attn.k_norm.weight.shape, 3.0)
    mx.eval(m.parameters())
    assert attn.indexer.block_topk == 2
    return m


def test_qsa_training_takes_blocked_attention(monkeypatch):
    """A training row past the indexer budget attends through
    blocked_attention on the QSA token mask, with the loss and gradients
    of the sdpa route; GMLX_TRAIN_BLOCKED_ATTN=0 and eval take sdpa."""
    m = _train_model()
    calls = {"blocked": 0, "sdpa": 0}
    blocked, sdpa = q4.blocked_attention, mx.fast.scaled_dot_product_attention

    def blocked_spy(*a, **kw):
        calls["blocked"] += 1
        return blocked(*a, **kw)

    def sdpa_spy(*a, **kw):
        calls["sdpa"] += 1
        return sdpa(*a, **kw)

    monkeypatch.setattr(q4, "blocked_attention", blocked_spy)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", sdpa_spy)
    # 300 rows span two 256-row query blocks; rows from 11 on are sparse
    ids = mx.random.randint(3, 32, (2, 301))
    x, y = ids[:, :-1], ids[:, 1:]

    def loss_fn(model):
        return nn.losses.cross_entropy(model(x).astype(mx.float32), y,
                                       reduction="mean")

    arms = {}
    m.train()
    restore = install_index_stop_gradient()
    try:
        for arm, flag in (("blocked", "1"), ("sdpa", "0")):
            monkeypatch.setenv("GMLX_TRAIN_BLOCKED_ATTN", flag)
            calls.update(blocked=0, sdpa=0)
            loss, g = nn.value_and_grad(m, loss_fn)(m)
            mx.eval(loss, g)
            arms[arm] = (float(loss), dict(tree_flatten(g)), dict(calls))
    finally:
        restore()
    assert arms["blocked"][2] == {"blocked": 1, "sdpa": 0}
    assert arms["sdpa"][2] == {"blocked": 0, "sdpa": 1}

    (l_b, g_b, _), (l_s, g_s, _) = arms["blocked"], arms["sdpa"]
    assert abs(l_b - l_s) < 1e-4, (l_b, l_s)
    assert g_b.keys() == g_s.keys()
    # fp32 GEMM runs TF32 on M5-class GPUs: under 2e-3 here, and a dense
    # causal mask in place of the QSA one moves these by more than 1
    for k in g_s:
        ref = float(mx.abs(g_s[k]).max())
        err = float(mx.abs(g_b[k] - g_s[k]).max())
        assert err <= 2e-2 * ref + 1e-12, (k, err, ref)

    monkeypatch.delenv("GMLX_TRAIN_BLOCKED_ATTN")
    m.eval()
    calls.update(blocked=0, sdpa=0)
    mx.eval(m(x))
    assert calls["blocked"] == 0


@gpu_only
@pytest.mark.parametrize("L", [44, 45])
def test_qsa_one_row_training_batch_takes_blocked_attention(monkeypatch, L):
    """A one-row batch at the real head shape past the indexer budget
    would take the kq split-regime or ragged kernels, which have no
    backward. Training takes blocked_attention on the token mask, with the
    loss and gradients of the sdpa route."""
    if q4._kq_bs_prefill() is None:
        pytest.skip("needs the kq block-sparse prefill kernel")
    layer = _qsa_layer()
    layer.train()
    calls = {"blocked": 0}
    blocked = q4.blocked_attention

    def blocked_spy(*a, **kw):
        calls["blocked"] += 1
        return blocked(*a, **kw)

    monkeypatch.setattr(q4, "blocked_attention", blocked_spy)
    mx.random.seed(31)
    x = mx.random.normal((1, L, 128)).astype(mx.bfloat16)

    def loss_fn(m):
        return m(x, mask="causal").astype(mx.float32).square().mean()

    arms = {}
    restore = install_index_stop_gradient()
    try:
        for arm, flag in (("blocked", "1"), ("sdpa", "0")):
            monkeypatch.setenv("GMLX_TRAIN_BLOCKED_ATTN", flag)
            calls["blocked"] = 0
            loss, g = nn.value_and_grad(layer, loss_fn)(layer)
            mx.eval(loss, g)
            arms[arm] = (float(loss), dict(tree_flatten(g)), calls["blocked"])
    finally:
        restore()
    assert arms["blocked"][2] == 1 and arms["sdpa"][2] == 0
    (l_b, g_b, _), (l_s, g_s, _) = arms["blocked"], arms["sdpa"]
    assert abs(l_b - l_s) <= 2e-2 * abs(l_s), (l_b, l_s)
    for k in g_s:
        ref = float(mx.abs(g_s[k].astype(mx.float32)).max())
        err = float(mx.abs(g_b[k].astype(mx.float32) - g_s[k].astype(mx.float32)).max())
        assert err <= 5e-2 * ref + 1e-12, (k, err, ref)


def _streamed(m):
    """The model's lookup table as a streamed load wraps it: the row read
    on the table stream, apart from what the block does with the rows."""
    import gmlx.stream.table_stream as ts

    t = m.model.ple_embed
    t.__class__ = ts._wrapped_class(type(t), hasattr(t, "kquant_type"))
    assert q4.PLEEmbedding.reads_ahead(t)
    return t


def _submits(monkeypatch):
    """What a forward submits, and the row reads of a streamed table
    (call it once the table is wrapped)."""
    import gmlx.stream.table_stream as ts

    calls, reads = [], []
    real = mx.async_eval
    monkeypatch.setattr(q4.mx, "async_eval",
                        lambda *a: calls.append(a) or real(*a))
    for kquant in (False, True):
        for cls in [c for (_, k), c in ts._WRAP_CACHE.items() if k == kquant]:
            read = cls.kq_gather_rows
            monkeypatch.setattr(
                cls, "kq_gather_rows",
                lambda self, x, read=read: reads.append(read(self, x))
                or reads[-1])
    monkeypatch.delenv("GMLX_Q4_PREFILL_PIPELINE", raising=False)
    monkeypatch.delenv("GMLX_Q4_PLE_EARLY", raising=False)
    monkeypatch.delenv("GMLX_Q4_LAST_LAZY", raising=False)
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    return calls, reads


_SPANS = ((0, 40), (40, 41), (41, 42), (42, 47), (47, 48))


def _spans(m, ids):
    """A prefill chunk, two decode steps, a narrow prefill and a step."""
    c = m.make_cache()
    outs = [m(ids[:, a:b], cache=c) for a, b in _SPANS]
    mx.eval(outs)
    return outs


def test_a_streamed_table_submits_its_row_read_alone(monkeypatch):
    """Each forward of a model with a streamed lookup table submits the
    row read as its PLE block is built (a prefill chunk before its first
    layer), alone: the wait for the rows then sits with the block that
    reads them, behind the layers below it. The bits are those of the
    table in memory, and of GMLX_Q4_PLE_EARLY=0, which submits no read."""
    m = _train_model()
    m.eval()
    mx.random.seed(31)
    ids = mx.random.randint(0, 32, (1, 48))
    want = _spans(m, ids)
    _streamed(m)
    calls, reads = _submits(monkeypatch)
    c = m.make_cache()
    outs = []
    for (a, b), n in zip(_SPANS, (len(m.layers), 1, 1, 1, 1)):
        outs.append(m(ids[:, a:b], cache=c))
        assert len(calls) == n and len(reads) == 1
        # the read, and nothing with it; then the layers of a chunk
        assert len(calls[0]) == 1 and calls[0][0] is reads[0]
        assert all(x is not reads[0] for call in calls[1:] for x in call)
        del calls[:], reads[:]
    mx.eval(outs)
    for got, ref in zip(outs, want):
        assert mx.array_equal(got, ref).item()
    monkeypatch.setenv("GMLX_Q4_PLE_EARLY", "0")
    monkeypatch.setattr(q4, "_PLE_EARLY", None)
    c = m.make_cache()
    late = []
    for (a, b), n in zip(_SPANS, (len(m.layers) - 1, 0, 0, 0, 0)):
        late.append(m(ids[:, a:b], cache=c))
        assert len(calls) == n and len(reads) == 1
        assert all(x is not reads[0] for call in calls for x in call)
        del calls[:], reads[:]
    mx.eval(late)
    for got, ref in zip(late, want):
        assert mx.array_equal(got, ref).item()


@pytest.mark.parametrize("why", ["no_cache", "training", "verify",
                                 "table_in_memory"])
def test_a_block_that_is_not_a_decode_of_a_streamed_table_reads_with_its_rows(
        monkeypatch, why):
    m = _train_model()
    m.eval()
    li, layer = next((i, x) for i, x in enumerate(m.layers) if "ple" in x)
    table = m.model.ple_embed
    if why != "table_in_memory":
        table = _streamed(m)
    calls, reads = _submits(monkeypatch)
    mx.random.seed(5)
    ids = mx.random.randint(0, 32, (1, 3))
    h = mx.random.normal((1, 3, m.model.hc, m.args.hidden_size))
    c = m.make_cache()[li]
    out = layer.ple(h, ids, c, table)
    mx.eval(out)
    if why == "table_in_memory":
        assert not calls and not reads
        return
    # a decode block of the streamed table: the read goes out
    assert len(calls) == 1 and calls[0][0] is reads[0]
    del calls[:], reads[:]
    sink = None
    if why == "no_cache":
        c = None
    elif why == "training":
        layer.ple.train()
        c = m.make_cache()[li]
    elif why == "verify":
        sink = []
        c = m.make_cache()[li]
    got = layer.ple(h, ids, c, table, gdn_sink=sink)
    assert len(reads) == 1
    if why == "verify":
        # a verify submits the rows it reads, as before: not the read alone
        assert len(calls) == 1 and calls[0][0] is not reads[0]
    else:
        assert not calls
    mx.eval(got)
    if why != "training":
        assert mx.array_equal(got, out).item()
