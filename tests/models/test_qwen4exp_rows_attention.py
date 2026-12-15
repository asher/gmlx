"""Decode rows and verify-width blocks past the sparse boundary on the kq
paged-rows kernel: each query walks its own selected blocks and its own
tail block, with K and V read in place. The outputs match the gathered
path with the rows in the cache tail and in its base, and the blocks the
kernel does not serve keep the gathered path."""

from __future__ import annotations

import functools
import weakref
from types import SimpleNamespace

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.model import Attention, ModelArgs, QSAKVCache


gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")

# relative norm of the difference, per 16-bit float dtype
REL_BOUND = {mx.bfloat16: 5e-3, mx.float16: 2e-3}


def _layer(head_dim, dtype, ratio=4, heads=12):
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=heads, num_key_value_heads=2,
                     head_dim=head_dim, indexer_budget=2048,
                     compress_ratios=[ratio], layer_types=["full_attention"])
    mx.random.seed(13)
    layer = Attention(args, 0)
    layer.set_dtype(dtype)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
    return layer


def _steps(layer, widths, cap, monkeypatch, calls=None):
    """A prompt past the sparse boundary, then verify blocks of ``widths``
    rows, each rolled back to its first row. ``calls`` keeps the steps'
    kernel calls only: the prompt's sparse rows take the kernel too."""
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", str(cap))
    mx.random.seed(31)
    dtype = layer.q_proj.weight.dtype
    cache = QSAKVCache(ratio=4)
    mx.eval(layer(mx.random.normal((1, 2301, 128)).astype(dtype), mask=None,
                  cache=cache))
    if calls is not None:
        calls.clear()
    outs = []
    for w in widths:
        outs.append(layer(mx.random.normal((1, w, 128)).astype(dtype),
                          mask=None, cache=cache))
        cache.trim(w - 1)
    mx.eval(*outs)
    return outs


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("cap", [8, 0])
def test_rows_kernel_matches_gathered(monkeypatch, dtype, cap):
    """Blocks of 2 to 8 rows land in the tail (``cap`` 8, with folds) or in
    the base (``cap`` 0); blocks of 9 to 16 rows always land in the base."""
    rows = q4._kq_paged_rows()
    if rows is None:
        pytest.skip("kq.sdpa_paged_rows unavailable")
    layer = _layer(256, dtype)
    widths = [2, 3, 8, 5, 4, 12, 7, 16, 6, 2, 9]
    calls = []

    @functools.wraps(rows)
    def spy(*args, **kw):
        calls.append(len(args))
        return rows(*args, **kw)

    monkeypatch.setattr(q4, "_kq_rows_fn", spy)
    got = _steps(layer, widths, cap, monkeypatch, calls)
    assert len(calls) == len(widths)
    # nine operands: the base and the tail; six: one buffer
    assert sum(n == 9 for n in calls) == (8 if cap else 0)
    monkeypatch.setattr(q4, "_kq_rows_fn", None)
    ref = _steps(layer, widths, cap, monkeypatch)
    for w, a, b in zip(widths, got, ref):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        rel = float(mx.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
        assert rel < REL_BOUND[dtype], (w, rel)


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("cap", [8, 0])
def test_a_decode_row_reads_the_cache_in_place(monkeypatch, dtype, cap):
    """One-row steps past the sparse boundary, at every remainder of the
    offset and through folds of the tail, between verify blocks: the rows
    kernel on the base and the tail (``cap`` 8) or on one buffer (``cap``
    0), against the paged decode kernel with the lever off."""
    rows = q4._kq_paged_rows()
    if rows is None:
        pytest.skip("kq.sdpa_paged_rows unavailable")
    layer = _layer(256, dtype)
    widths = [1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 1]
    calls = []

    @functools.wraps(rows)
    def spy(*args, **kw):
        calls.append((args[0].shape[2], len(args)))
        return rows(*args, **kw)

    monkeypatch.setattr(q4, "_kq_rows_fn", spy)
    got = _steps(layer, widths, cap, monkeypatch, calls)
    assert [c[0] for c in calls] == widths
    # nine operands: the base and the tail; six: one buffer
    assert all(n == (9 if cap else 6) for _, n in calls)
    calls.clear()
    monkeypatch.setenv("GMLX_Q4_QSA_ROWS_DECODE", "0")
    ref = _steps(layer, widths, cap, monkeypatch, calls)
    assert [c[0] for c in calls] == [w for w in widths if w > 1]
    for w, a, b in zip(widths, got, ref):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        rel = float(mx.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
        assert rel < REL_BOUND[dtype], (w, rel)


@gpu_only
def test_rows_kernel_declines_what_it_does_not_serve(monkeypatch):
    if q4._kq_paged_rows() is None:
        pytest.skip("kq.sdpa_paged_rows unavailable")
    layer = _layer(256, mx.bfloat16)
    q = mx.zeros((1, 12, 4, 256), mx.bfloat16)
    k = mx.zeros((1, 2, 64, 256), mx.bfloat16)
    assert layer._rows_kernel(q, k, k, None, False, 4) is not None
    # one row is the paged decode kernel's with its lever off; past 16 rows
    # is prefill, served only on tensor-op GPUs and with the lever on
    assert layer._rows_kernel(q, k, k, None, False, 1) is not None
    monkeypatch.setenv("GMLX_Q4_QSA_ROWS_DECODE", "0")
    assert layer._rows_kernel(q, k, k, None, False, 1) is None
    assert layer._rows_kernel(q, k, k, None, False, 2) is not None
    monkeypatch.delenv("GMLX_Q4_QSA_ROWS_DECODE")
    assert (layer._rows_kernel(q, k, k, None, False, 17) is not None) == (
        q4._kq_rows_prefill())
    monkeypatch.setenv("GMLX_Q4_QSA_ROWS_PREFILL", "0")
    assert layer._rows_kernel(q, k, k, None, False, 17) is None
    monkeypatch.delenv("GMLX_Q4_QSA_ROWS_PREFILL")
    # a float32 step after a restore, or a cache in another dtype
    assert layer._rows_kernel(q.astype(mx.float32), k, k, None, False, 4) is None
    assert layer._rows_kernel(q, k.astype(mx.float16), k, None, False, 4) is None
    # a block ratio that is not a page size at this head dim
    assert _layer(64, mx.bfloat16)._rows_kernel(
        mx.zeros((1, 12, 4, 64), mx.bfloat16),
        mx.zeros((1, 2, 64, 64), mx.bfloat16),
        mx.zeros((1, 2, 64, 64), mx.bfloat16), None, False, 4) is None


@gpu_only
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_rows_kernel_prefill_matches_block_sparse(monkeypatch, dtype):
    """Prefill chunks on tensor-op GPUs: one that crosses the sparse
    boundary (its sparse rows), then whole sparse chunks, 4-aligned and
    ragged. The outputs match the block-sparse prefill kernel."""
    rows = q4._kq_paged_rows()
    if rows is None or q4._kq_bs_prefill() is None or not q4._kq_rows_prefill():
        pytest.skip("needs kq paged rows on a tensor-op GPU")
    # Flash-Next's 24 query heads over 2: the block-sparse kernel's grouping
    layer = _layer(256, dtype, heads=24)
    chunks = [2301, 213, 64, 37]
    calls = []

    @functools.wraps(rows)
    def spy(*args, **kw):
        calls.append(args[0].shape[2])
        return rows(*args, **kw)

    def run():
        mx.random.seed(37)
        cache = QSAKVCache(ratio=4)
        outs = [layer(mx.random.normal((1, n, 128)).astype(dtype), mask=None,
                      cache=cache) for n in chunks]
        mx.eval(*outs)
        return outs

    monkeypatch.setattr(q4, "_kq_rows_fn", spy)
    got = run()
    # the first chunk's 4-aligned sparse rows (queries 2051 to 2299; its
    # ragged last query keeps the gathered path), then every chunk whole
    assert calls == [249, 213, 64, 37]
    monkeypatch.setenv("GMLX_Q4_QSA_ROWS_PREFILL", "0")
    calls.clear()
    ref = run()
    assert calls == []
    for n, a, b in zip(chunks, got, ref):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        rel = float(mx.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
        assert rel < REL_BOUND[dtype], (n, rel)



_RESOLVED = ("_kq_hc_fns", "_kq_hc_mix_fn", "_kq_paged_fn", "_kq_bs_fn",
             "_kq_rows_fn", "_kq_topk_fn", "_kq_score_fn")
_PROBED = ("_kq_hc_mix_tiled", "_kq_hc_epi_nax", "_kq_hc_mix_combines",
           "_kq_hc_mix_combines_half", "_kq_score_wide_ok",
           "_kq_hc_mix_narrows", "_hc_float_kerns_cache",
           "_kv_gather_kernel", "_kv_gather_sel_kernel", "_norm_rope_kernel",
           "_ple_hash_kernel")


def _mixer():
    """A bfloat16 HyperConnection the kq mixer reads, as a loaded layer
    holds one."""
    mx.random.seed(0)
    m = q4.HyperConnection(128, 4, 32, 1e-6)
    k = 512
    m.norm.weight = (1.0 + 0.1 * mx.random.normal((k,))).astype(mx.bfloat16)
    m.down.weight = (0.02 * mx.random.normal((32, k))).astype(mx.bfloat16)
    m.up.weight = (0.05 * mx.random.normal((k, 32))).astype(mx.bfloat16)
    m.inject.weight = (0.02 * mx.random.normal((4, k))).astype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    return m


def _kernel_choices(monkeypatch, cpu_first):
    """What the kq resolvers, the kernel caches and a mixer module answer
    on the GPU from a fresh process state, after a first round of asks
    and a mixer forward on the CPU when ``cpu_first``."""
    for name in _RESOLVED:
        monkeypatch.setattr(q4, name, q4._KQ_TOPK_UNSET)
    for name in _PROBED:
        monkeypatch.setattr(q4, name, None)
    monkeypatch.setattr(q4, "_kq_skinny_dtypes", {})
    m = _mixer()

    def ask():
        found = [q4._kq_hc(), q4._kq_hc_mix(), q4._kq_paged(),
                 q4._kq_bs_prefill(), q4._kq_paged_rows(), q4._kq_topk(),
                 q4._kq_score(), q4._kq_skinny(mx.bfloat16, mx.bfloat16),
                 q4._kq_hc_mix_max_rows(), q4._kq_hc_epi_has_nax(),
                 q4._kq_hc_mix_can_combine(),
                 q4._kq_hc_mix_can_combine_half(), q4._kq_score_wide(),
                 q4._hc_mix_narrow()]
        # A Metal kernel object is made anew in a fresh state: only
        # whether there is one counts.
        found += [k() is not None for k in (
            q4._hc_float_kerns, q4._kv_gather, q4._kv_gather_sel,
            q4._norm_rope, q4._ple_hash)]
        found.append(m._hcmix_types(mx.float32))
        return found

    if cpu_first:
        dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            ask()
            mx.eval(m(mx.random.normal((1, 1, 4, 128))))
        finally:
            mx.set_default_device(dev)
    return ask()


@gpu_only
def test_a_first_ask_off_the_gpu_turns_no_kernel_off(monkeypatch):
    """A forward on the CPU before the first on the GPU leaves the GPU's
    kernel choices as a fresh process makes them."""
    want = _kernel_choices(monkeypatch, cpu_first=False)
    assert want[0] is not None and want[-1] is not None
    assert _kernel_choices(monkeypatch, cpu_first=True) == want


class _Layer:
    """The part of a decoder layer the fold tables read: no PLE block and
    its attention mixer."""

    def __init__(self, mixer):
        self.hc_attn = mixer

    def __contains__(self, name):
        return False


def _epoch_answers(cpu_first):
    """A fresh mixer's readers cast and fold plan, and a two-layer model's
    fold tables, asked on the GPU, after a first round on the CPU when
    ``cpu_first``."""
    m = _mixer()
    owner = _Layer(m)
    m.__dict__["_hcmix_owner"] = (weakref.ref(owner), "attn")
    m.arm_fold("form")
    model = SimpleNamespace(layers=[_Layer(_mixer()), owner])

    def ask():
        return (m._readers_cast(), m._fold_plan(),
                q4.Qwen4ExpModel._fold_next(model),
                q4.Qwen4ExpModel._kq_fold_next(model))

    if cpu_first:
        dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            ask()
        finally:
            mx.set_default_device(dev)
    return ask()


@gpu_only
def test_the_epoch_caches_keep_no_answer_made_off_the_gpu(monkeypatch):
    """A mixer's readers cast and fold plan and the model's fold tables
    are kept for the verify epoch, and an answer made on the CPU first is
    not among them."""
    monkeypatch.setattr(q4, "_mixed_row_readers_cast",
                        lambda layer, which: q4._on_gpu())
    monkeypatch.setattr(q4, "_hc_fold_plan", lambda *a: "plan")
    want = _epoch_answers(cpu_first=False)
    assert want[:3] == (True, "plan", (True, False))
    assert _epoch_answers(cpu_first=True) == want


def _on_cpu(fn):
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        return fn()
    finally:
        mx.set_default_device(dev)


@gpu_only
def test_a_verify_record_table_keeps_nothing_asked_off_the_gpu():
    """A layout's first use marks it and its second records it. Calls off
    the GPU take the plain code and leave the layer's table as it was."""
    import mlx.nn as nn

    layer, table = nn.Module(), {}
    layer.__dict__["_verify_fused"] = (q4._VERIFY_EPOCH, table, [])
    ple = SimpleNamespace(training=False)
    h = mx.zeros((1, 3, 256), mx.bfloat16)
    emb = mx.zeros((1, 3, 64), mx.bfloat16)
    cache = [None, None, mx.zeros((1, 3, 256), mx.bfloat16)]

    def call():
        return q4._fused_ple_verify(layer, ple, h, emb, cache)

    assert _on_cpu(call) is None
    assert table == {}
    assert call() is None
    assert list(table.values()) == [False]
    assert _on_cpu(call) is None
    assert list(table.values()) == [False]


def _tiny_model(kind):
    """A bfloat16 Qwen4 Exp model of the synthesized config (QSA, PLE,
    gated delta, no experts: the CPU's gather_mm takes float32 only), or
    the four-layer one whose mixers fold their combines (``fold``)."""
    if kind == "fold":
        from test_qwen4exp_hc_fold import _model

        return _model()
    from test_qwen4exp_mtp import _args, _randomize

    m = q4.Model(_args(num_experts=0, num_experts_per_tok=0))
    _randomize(m)
    m.set_dtype(mx.bfloat16)
    m.eval()
    return m


def _decode(m):
    """Last-row logits of a 9-token prefill and 5 one-row steps."""
    ids = mx.array([[(i * 7 + 3) % 29 + 3 for i in range(14)]])
    cache = m.make_cache()
    outs = [m(ids[:, :9], cache=cache)[:, -1]]
    for i in range(9, 14):
        outs.append(m(ids[:, i:i + 1], cache=cache)[:, -1])
    mx.eval(outs)
    return outs


@gpu_only
@pytest.mark.parametrize("kind", ["qsa", "fold"])
def test_a_model_run_on_the_gpu_then_the_cpu_runs_there(kind):
    """The default device moves to the CPU after the model ran on the GPU
    (a `stream: cpu` model loaded beside it). Its next run takes the code
    a run off the GPU takes from the start, and back on the GPU it runs as
    it did there."""
    m = _tiny_model(kind)
    first = _on_cpu(lambda: _decode(m))
    _decode(m)
    gpu = _decode(m)
    assert q4._kq_hc() is not None
    after = _on_cpu(lambda: _decode(m))
    for a, b in zip(first, after, strict=True):
        assert mx.array_equal(a, b)
    for a, b in zip(gpu, _decode(m), strict=True):
        assert mx.array_equal(a, b)
