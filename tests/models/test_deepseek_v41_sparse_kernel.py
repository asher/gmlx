"""The mlx-kquant sparse decode attention kernel behind DeepSeek-V4.1
decode: the first-use probe, the mask shaping, the fallbacks, and (on a GPU
whose mlx-kquant carries the kernel) its agreement with the chain."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import mlx.core as mx
import pytest
from f32_exact import f32_exact

from gmlx.models.deepseek_v4 import model as v4

_SIBLING = pathlib.Path(__file__).with_name("test_deepseek_v41_model.py")


def _model_module():
    spec = importlib.util.spec_from_file_location("_v41_model_tests", _SIBLING)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _chain_kernel(calls=None):
    """A stand-in kernel that runs the fp32 chain over the kernel's own
    argument shapes, so a call through it also checks the shaping."""

    def fake(q, window, pool, idx, scale, sinks=None, win_mask=None,
             sel_mask=None, splits=0):
        B, _, L, D = q.shape
        assert window.shape[:2] == (B, 1) and window.shape[3] == D
        assert pool.shape[0] == B and pool.shape[2] == D
        assert idx.shape == (B, L, idx.shape[-1])
        assert idx.dtype in (mx.int32, mx.uint32)
        if win_mask is not None:
            assert win_mask.dtype == mx.bool_
            assert win_mask.shape[1:] == (L, window.shape[2])
            win_mask = win_mask[:, None]
        if sel_mask is not None:
            assert sel_mask.dtype == mx.bool_
            assert sel_mask.shape[1:] == (L, idx.shape[-1])
            sel_mask = sel_mask[:, None]
        if calls is not None:
            calls.append((L, win_mask is not None, sel_mask is not None))
        f32 = lambda a: a.astype(mx.float32)  # noqa: E731
        g = v4._sparse_topk_gather(f32(pool), idx, L, D)
        out = v4._sparse_gathered_attention(
            f32(q), f32(window), g, win_mask, sel_mask, scale,
            None if sinks is None else f32(sinks),
        )
        return out.astype(q.dtype)

    return fake


def _band_kernel(calls=None):
    """A stand-in prefill kernel: the fp32 chain over the window band each
    query's position reaches, so a call through it also checks the
    shaping and the band contract."""

    def fake(q, window, pool, idx, scale, band, sinks=None, sel_mask=None):
        B, _, L, D = q.shape
        S = window.shape[2]
        assert window.shape[:2] == (B, 1) and window.shape[3] == D
        assert S >= L and band >= 1
        assert pool.shape[0] == B and pool.shape[2] == D
        assert idx.shape == (B, L, idx.shape[-1])
        assert idx.dtype in (mx.int32, mx.uint32)
        rows = mx.arange(S - L, S)[:, None]
        cols = mx.arange(S)[None]
        mask = (cols <= rows) & (cols > rows - band)
        if sel_mask is not None:
            assert sel_mask.dtype == mx.bool_
            assert sel_mask.shape[1:] == (L, idx.shape[-1])
            sel_mask = sel_mask[:, None]
        if calls is not None:
            calls.append((L, band, sel_mask is not None))
        f32 = lambda a: a.astype(mx.float32)  # noqa: E731
        g = v4._sparse_topk_gather(f32(pool), idx, L, D)
        out = v4._sparse_gathered_attention(
            f32(q), f32(window), g, mask, sel_mask, scale,
            None if sinks is None else f32(sinks),
        )
        return out.astype(q.dtype)

    return fake


def _install_kq(monkeypatch, fn, prefill=None):
    """An mlx_kquant whose sdpa_sparse_decode is ``fn`` and whose
    sdpa_sparse_prefill is ``prefill`` (absent when None); every other
    attribute is the real package's, so the rest of the model still runs."""
    real = sys.modules.get("mlx_kquant")
    if real is None:
        try:
            import mlx_kquant as real
        except ImportError:  # pragma: no cover - bare test env
            real = None

    class _Fake:
        sdpa_sparse_decode = staticmethod(fn)

        def __getattr__(self, name):
            if name == "sdpa_sparse_prefill":
                if prefill is None:
                    raise AttributeError(name)
                return prefill
            if real is None:
                raise AttributeError(name)
            return getattr(real, name)

    monkeypatch.setitem(sys.modules, "mlx_kquant", _Fake())
    _reset(monkeypatch)


def _reset(monkeypatch):
    monkeypatch.setitem(v4._SPARSE_KERNEL, "on", None)
    monkeypatch.setitem(v4._SPARSE_KERNEL, "wide", None)
    monkeypatch.setitem(v4._SPARSE_KERNEL, "prefill", None)
    monkeypatch.setitem(v4._SPARSE_KERNEL, "fp4", None)


def test_switch_off_keeps_the_chain(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setenv("GMLX_DS41_SPARSE_KERNEL", "0")
    assert v4._sparse_kernel_ok() is False


def test_probe_declines_a_kquant_without_the_kernel(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_kquant", types.SimpleNamespace())
    assert v4._sparse_kernel_probe() is False


def test_probe_rejects_a_wrong_kernel(monkeypatch):
    _install_kq(monkeypatch, lambda q, *a, **k: mx.zeros_like(q))
    assert v4._sparse_kernel_probe() is False


def test_probe_accepts_a_kernel_as_close_as_the_chain(monkeypatch):
    calls = []
    _install_kq(monkeypatch, _chain_kernel(calls))
    assert v4._sparse_kernel_probe() is True
    assert calls == [(2, True, True)]


def test_wrapper_declines_what_the_kernel_cannot_take(monkeypatch):
    calls = []
    _install_kq(monkeypatch, _chain_kernel(calls))
    B, H, L, D, W, P, N = 1, 2, 1, 128, 8, 12, 4
    q = mx.random.normal((B, H, L, D)).astype(mx.bfloat16)
    kv = mx.random.normal((B, 1, W, D)).astype(mx.bfloat16)
    pooled = mx.random.normal((B, P, D)).astype(mx.bfloat16)
    topk = mx.array([[[0, 3, 5, 9]]], mx.uint32)
    sinks = mx.zeros((H,), mx.bfloat16)
    args = (q, kv, pooled, topk, None, None, D ** -0.5, sinks)

    assert v4._sparse_kernel_attention(*args) is not None
    assert calls == [(1, False, False)]
    # head dim outside the kernel's set
    narrow = (q[..., :64], kv[..., :64], pooled[..., :64]) + args[3:]
    assert v4._sparse_kernel_attention(*narrow) is None
    # an additive float mask
    add = args[:4] + (mx.zeros((L, W), mx.float32), None) + args[6:]
    assert v4._sparse_kernel_attention(*add) is None
    # a 64-bit index list
    i64 = args[:3] + (topk.astype(mx.int64),) + args[4:]
    assert v4._sparse_kernel_attention(*i64) is None
    # a bool mask whose size is not [L, W]
    odd = args[:4] + (mx.ones((L, W + 1), mx.bool_), None) + args[6:]
    assert v4._sparse_kernel_attention(*odd) is None
    assert len(calls) == 1
    # more queries than one call takes (the 17-query probe asks the kernel
    # once whether it takes prefill blocks at all)
    _reset(monkeypatch)
    wide = (mx.broadcast_to(q, (B, H, 4097, D)), kv, pooled,
            mx.broadcast_to(topk, (B, 4097, N))) + args[4:]
    assert v4._sparse_kernel_attention(*wide) is None
    assert [c[0] for c in calls] == [1, 17]
    # a kernel that stops at 16 queries
    monkeypatch.setitem(v4._SPARSE_KERNEL, "wide", False)
    wide17 = (mx.broadcast_to(q, (B, H, 17, D)), kv, pooled,
              mx.broadcast_to(topk, (B, 17, N))) + args[4:]
    assert v4._sparse_kernel_attention(*wide17) is None
    assert v4._sparse_kernel_block() == 16
    monkeypatch.setitem(v4._SPARSE_KERNEL, "wide", True)
    assert v4._sparse_kernel_attention(*wide17) is not None
    assert [c[0] for c in calls] == [1, 17, 17]


def test_decode_steps_take_the_kernel_and_match_the_chain(monkeypatch):
    """One-token and two-token steps on a full window and an outgrown
    pool route through the kernel (so does the 14-token prompt, which is
    inside the kernel's query width); their logits match the chain."""
    tm = _model_module()
    calls = []
    _install_kq(monkeypatch, _chain_kernel(calls))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DIMS", (16,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DTYPES", (mx.float32,))
    args = tm._args()
    model = tm._randomized(tm.Model(args))
    model.eval()  # serve mode, as the loader leaves it
    prompt = mx.array([[5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]])
    steps = [mx.array([[33]]), mx.array([[35, 37]])]

    outs = {}
    for on in (True, False):
        monkeypatch.setitem(v4._SPARSE_KERNEL, "on", on)
        cache = model.make_cache()
        mx.eval(model(prompt, cache=cache))
        n = len(calls)
        got = []
        for tok in steps:
            out = model(tok, cache=cache)
            mx.eval(out)
            got.append(out)
        outs[on] = got
        assert (len(calls) > n) == on
    widths = sorted({c[0] for c in calls})
    assert widths == [1, 2, 14]
    assert all(c[1] == (c[0] > 1) for c in calls), calls
    for a, b in zip(outs[True], outs[False]):
        assert mx.allclose(a, b, atol=1e-4, rtol=1e-4)


@f32_exact
def test_prefill_blocks_take_the_kernel_and_match_the_chain(monkeypatch):
    """A 22-token prompt in kernel blocks of 4 (window 4: each block reads
    3 rows of the block before it) gives the chain's logits. The 17-wide
    call is the one-time probe for prefill-block support."""
    tm = _model_module()
    calls = []
    _install_kq(monkeypatch, _chain_kernel(calls))
    _reset(monkeypatch)
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DIMS", (16,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DTYPES", (mx.float32,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_BLOCK", 4)
    model = tm._randomized(tm.Model(tm._args()))
    model.eval()  # serve mode, as the loader leaves it
    prompt = mx.array([[5 + 2 * i for i in range(22)]])
    outs = {}
    for on in (True, False):
        monkeypatch.setitem(v4._SPARSE_KERNEL, "on", on)
        cache = model.make_cache()
        out = model(prompt, cache=cache)
        step = model(mx.array([[49]]), cache=cache)
        mx.eval(out, step)
        outs[on] = (out, step)
    assert sorted({c[0] for c in calls}) == [1, 2, 4, 17]
    for a, b in zip(outs[True], outs[False]):
        assert mx.allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Metal-only kernel",
)
def test_probe_passes_with_the_real_kernel(monkeypatch):
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "sdpa_sparse_decode"):
        pytest.skip("mlx-kquant without sdpa_sparse_decode")
    _reset(monkeypatch)
    monkeypatch.delenv("GMLX_DS41_SPARSE_KERNEL", raising=False)
    assert v4._sparse_kernel_probe() is True
    assert v4._sparse_kernel_ok() is True


# --- the prefill kernel ----------------------------------------------------


def test_prefill_switch_off_keeps_the_bands(monkeypatch):
    _install_kq(monkeypatch, _chain_kernel(), _band_kernel())
    monkeypatch.setenv("GMLX_DS41_SPARSE_PREFILL", "0")
    assert v4._sparse_prefill_ok() is False


def test_prefill_probe_declines_a_kquant_without_the_kernel(monkeypatch):
    _install_kq(monkeypatch, _chain_kernel())
    assert v4._sparse_prefill_probe() is False
    assert v4._sparse_prefill_ok() is False


def test_prefill_probe_rejects_a_wrong_kernel(monkeypatch):
    _install_kq(monkeypatch, _chain_kernel(), lambda q, *a, **k: mx.zeros_like(q))
    assert v4._sparse_prefill_probe() is False


def test_prefill_probe_accepts_a_kernel_as_close_as_the_chain(monkeypatch):
    calls = []
    _install_kq(monkeypatch, _chain_kernel(), _band_kernel(calls))
    assert v4._sparse_prefill_probe() is True
    assert calls == [(5, 3, True)]


def test_prefill_wrapper_declines_what_the_kernel_cannot_take(monkeypatch):
    calls = []
    _install_kq(monkeypatch, _chain_kernel(), _band_kernel(calls))
    B, H, L, D, S, P, N, W = 1, 2, 6, 128, 9, 12, 4, 3
    q = mx.random.normal((B, H, L, D)).astype(mx.bfloat16)
    kv = mx.random.normal((B, 1, S, D)).astype(mx.bfloat16)
    pooled = mx.random.normal((B, P, D)).astype(mx.bfloat16)
    topk = mx.broadcast_to(mx.array([[[0, 3, 5, 9]]], mx.uint32), (B, L, N))
    sinks = mx.zeros((H,), mx.bfloat16)
    band = mx.ones((L, S), mx.bool_)
    args = (q, kv, pooled, topk, band, None, D ** -0.5, sinks, W)

    assert v4._sparse_kernel_prefill(*args) is not None
    assert calls == [(L, W, False)]
    # no mask at all is the band too
    assert v4._sparse_kernel_prefill(*(args[:4] + (None,) + args[5:])) is not None
    # an additive float mask
    add = args[:4] + (mx.zeros((L, S), mx.float32),) + args[5:]
    assert v4._sparse_kernel_prefill(*add) is None
    # a bool mask whose shape is not [L, S]
    odd = args[:4] + (mx.ones((L, S + 1), mx.bool_),) + args[5:]
    assert v4._sparse_kernel_prefill(*odd) is None
    # fewer window rows than queries
    short = (q, kv[:, :, :L - 1]) + args[2:4] + (None,) + args[5:]
    assert v4._sparse_kernel_prefill(*short) is None
    # head dim outside the kernel's set
    narrow = (q[..., :64], kv[..., :64], pooled[..., :64]) + args[3:]
    assert v4._sparse_kernel_prefill(*narrow) is None
    assert len(calls) == 2
    # the banded wrapper takes the prefill kernel first, bands otherwise
    assert v4._sparse_kernel_attention_banded(*args, 2) is not None
    assert calls[-1] == (L, W, False)
    monkeypatch.setitem(v4._SPARSE_KERNEL, "prefill", False)
    n = len(calls)
    assert v4._sparse_kernel_attention_banded(*args, 2) is not None
    assert len(calls) == n


def test_prefill_kernel_takes_the_prompt_and_matches_the_chain(monkeypatch):
    """The 22-token prompt goes through the prefill kernel in one call (the
    last token and the decode step through the decode kernel); its logits
    match the chain's."""
    tm = _model_module()
    calls = []
    band_calls = []
    _install_kq(monkeypatch, _chain_kernel(calls), _band_kernel(band_calls))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DIMS", (16,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DTYPES", (mx.float32,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_BLOCK", 4)
    model = tm._randomized(tm.Model(tm._args()))
    model.eval()  # serve mode, as the loader leaves it
    prompt = mx.array([[5 + 2 * i for i in range(22)]])
    outs = {}
    for on in (True, False):
        monkeypatch.setitem(v4._SPARSE_KERNEL, "on", on)
        monkeypatch.setitem(v4._SPARSE_KERNEL, "prefill", on)
        cache = model.make_cache()
        out = model(prompt, cache=cache)
        step = model(mx.array([[49]]), cache=cache)
        mx.eval(out, step)
        outs[on] = (out, step)
    assert [c[0] for c in band_calls] and all(c[0] > 16 for c in band_calls)
    assert all(c[1] == tm._args().sliding_window for c in band_calls)
    assert 4 not in {c[0] for c in calls}
    for a, b in zip(outs[True], outs[False]):
        assert mx.allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Metal-only kernel",
)
def test_prefill_probe_passes_with_the_real_kernel(monkeypatch):
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "sdpa_sparse_prefill"):
        pytest.skip("mlx-kquant without sdpa_sparse_prefill")
    _reset(monkeypatch)
    monkeypatch.delenv("GMLX_DS41_SPARSE_PREFILL", raising=False)
    assert v4._sparse_prefill_probe() is True
    assert v4._sparse_prefill_ok() is True


@pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Metal-only kernel",
)
@pytest.mark.parametrize("head_dim", [128, 512])
def test_window_and_small_pool_prefill_take_the_real_kernel(head_dim, monkeypatch):
    """At prefill widths (>= 16), both window-only (N=0) and small-pool
    (plen <= index_topk) layers route through sdpa_sparse_prefill (simdgroup
    at head_dim=128 and NAX at head_dim=512) and match the dense fallback."""
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "sdpa_sparse_prefill"):
        pytest.skip("mlx-kquant without sdpa_sparse_prefill")
    tm = _model_module()
    _reset(monkeypatch)
    monkeypatch.delenv("GMLX_DS41_SPARSE_KERNEL", raising=False)
    monkeypatch.delenv("GMLX_DS41_SPARSE_PREFILL", raising=False)
    rope_dim = 64 if head_dim == 512 else 4
    idx_dim = 128 if head_dim == 512 else 8
    args = tm._args(
        head_dim=head_dim,
        qk_rope_head_dim=rope_dim,
        index_head_dim=idx_dim,
        index_topk=64,
        sliding_window=16,
    )
    mx.random.seed(13)
    from mlx.utils import tree_map

    model = tm._randomized(tm.Model(args))
    model.update(
        tree_map(
            lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a,
            model.parameters(),
        )
    )
    model.eval()
    prompt = mx.array([[(5 + 3 * i) % 60 for i in range(32)]])
    seen = []
    orig = kq.sdpa_sparse_prefill

    def spy(*a, **k):
        seen.append(int(a[3].shape[-1]))
        return orig(*a, **k)

    monkeypatch.setattr(kq, "sdpa_sparse_prefill", spy)
    out_k = model(prompt, cache=model.make_cache())
    mx.eval(out_k)
    assert 0 in seen and any(n > 0 for n in seen), seen

    monkeypatch.setitem(v4._SPARSE_KERNEL, "prefill", False)
    out_d = model(prompt, cache=model.make_cache())
    mx.eval(out_d)
    diff = mx.abs(out_k.astype(mx.float32) - out_d.astype(mx.float32)).max().item()
    assert diff < 0.2, diff


def test_batched_left_padded_prefill_skips_sparse_prefill_kernel(monkeypatch):
    """4D left-padded local masks (B > 1 batched prefill) must decline
    _sparse_kernel_prefill so left-padding KV slots are never attended."""
    calls = []
    _install_kq(monkeypatch, _chain_kernel(calls), _band_kernel(calls))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DIMS", (16,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DTYPES", (mx.float32,))
    monkeypatch.setitem(v4._SPARSE_KERNEL, "on", True)
    monkeypatch.setitem(v4._SPARSE_KERNEL, "prefill", True)

    B, H, L, S, D = 2, 4, 20, 20, 16
    q = mx.ones((B, H, L, D), dtype=mx.float32)
    local_kv = mx.ones((B, 1, S, D), dtype=mx.float32)
    pooled = mx.zeros((B, 0, D), dtype=mx.float32)
    topk = mx.zeros((B, L, 0), dtype=mx.int32)
    mask_4d = mx.ones((B, 1, L, S), dtype=mx.bool_)
    got = v4._sparse_kernel_prefill(
        q, local_kv, pooled, topk, mask_4d, None, 0.25, None, window=8,
    )
    assert got is None
    assert calls == []


def test_nax_sparse_decode_force_switch(monkeypatch):
    """_choose_nax_sparse_decode and GMLX_DS41_NAX_SPARSE_DECODE let any Mac
    force window-only / small-pool sdpa_sparse_decode on or off."""
    from gmlx.models.deepseek_v41 import model as dm

    assert dm._choose_nax_sparse_decode(None, False) is False
    assert dm._choose_nax_sparse_decode(None, True) is True
    assert dm._choose_nax_sparse_decode(True, False) is True
    assert dm._choose_nax_sparse_decode(False, True) is False

    _reset(monkeypatch)
    monkeypatch.setitem(v4._SPARSE_KERNEL, "on", True)
    q = mx.zeros((1, 4, 1, 512), dtype=mx.bfloat16)

    monkeypatch.setitem(dm._NAX_SPARSE_DECODE, "ok", False)
    monkeypatch.delenv("GMLX_DS41_NAX_SPARSE_DECODE", raising=False)
    assert dm._nax_sparse_decode_ok(q) is False
    monkeypatch.setenv("GMLX_DS41_NAX_SPARSE_DECODE", "1")
    assert dm._nax_sparse_decode_ok(q) is True

    monkeypatch.setitem(dm._NAX_SPARSE_DECODE, "ok", True)
    monkeypatch.setenv("GMLX_DS41_NAX_SPARSE_DECODE", "0")
    assert dm._nax_sparse_decode_ok(q) is False
    assert dm._nax_sparse_decode_enabled() is False
    monkeypatch.delenv("GMLX_DS41_NAX_SPARSE_DECODE", raising=False)
    assert dm._nax_sparse_decode_ok(q) is True
    assert dm._nax_sparse_decode_enabled() is True


@pytest.mark.skipif(
    mx.default_device() != mx.gpu or not mx.metal.is_available(),
    reason="Metal-only sparse decode test",
)
@pytest.mark.parametrize("B", [1, 2])
def test_decode_window_only_and_small_pool_take_sparse_kernel(monkeypatch, B):
    """With head_dim == 512, window-only and small-pool decode steps (both B=1
    and staggered B=2) route through sdpa_sparse_decode when forced on via
    GMLX_DS41_NAX_SPARSE_DECODE=1 and match the dense SDPA fallback."""
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "sdpa_sparse_decode"):
        pytest.skip("mlx-kquant lacks sdpa_sparse_decode")
    from mlx.utils import tree_map

    from gmlx.models.deepseek_v41 import model as dm

    tm = _model_module()
    args = tm._args(
        head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        index_topk=64,
        sliding_window=16,
    )
    mx.random.seed(19)
    model = tm._randomized(tm.Model(args))
    model.update(
        tree_map(
            lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a,
            model.parameters(),
        )
    )
    model.eval()
    _reset(monkeypatch)
    monkeypatch.setitem(dm._NAX_SPARSE_DECODE, "ok", None)

    def run_decode(use_nax_small: bool):
        monkeypatch.setenv(
            "GMLX_DS41_NAX_SPARSE_DECODE", "1" if use_nax_small else "0"
        )
        per_seq = []
        for b in range(B):
            c = model.make_cache()
            plen = 18 + 5 * b
            p = mx.array([[(5 + 3 * i + b) % 60 for i in range(plen)]])
            mx.eval(model(p, cache=c), [x.state for x in c])
            per_seq.append(c)
        cache = (
            per_seq[0]
            if B == 1
            else [layer[0].merge(list(layer)) for layer in zip(*per_seq)]
        )
        seen = []
        orig = kq.sdpa_sparse_decode

        def spy(*a, **k):
            seen.append(int(a[3].shape[-1]))
            return orig(*a, **k)

        monkeypatch.setattr(kq, "sdpa_sparse_decode", spy)
        step = model(mx.array([[11 + b] for b in range(B)]), cache=cache)
        mx.eval(step)
        monkeypatch.setattr(kq, "sdpa_sparse_decode", orig)
        return step, seen

    out_k, seen_k = run_decode(True)
    out_d, seen_d = run_decode(False)
    assert 0 in seen_k and any(n > 0 for n in seen_k), seen_k
    assert seen_d == [], seen_d
    diff = mx.abs(out_k.astype(mx.float32) - out_d.astype(mx.float32)).max().item()
    assert diff < 0.25, diff


def test_sparse_kernel_prefill_slices_queries_above_max_l(monkeypatch):
    """Queries wider than _SPARSE_KERNEL_MAX_L slice into <= max_l bands with
    aligned local_kv windows, sel_mask slices, PackedPool scales, and shifted
    left_padding; L == _SPARSE_KERNEL_MAX_L stays a single unsliced call."""
    from gmlx.models.deepseek_v4.cache import PackedPool

    seen = []

    def fake_prefill(q, local_kv, pooled, topk, scale, window,
                     sinks=None, sel_mask=None, left_padding=None,
                     pool_scales=None, **kw):
        seen.append((
            int(q.shape[2]),
            int(local_kv.shape[2]),
            None if sel_mask is None else tuple(sel_mask.shape),
            None if left_padding is None else left_padding.tolist(),
            pool_scales is not None,
        ))
        return mx.zeros_like(q)

    _install_kq(monkeypatch, _chain_kernel([]), fake_prefill)
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DIMS", (16,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_DTYPES", (mx.float32,))
    monkeypatch.setattr(v4, "_SPARSE_KERNEL_MAX_L", 4)
    monkeypatch.setattr(v4, "_SPARSE_PREFILL_LP", [True])

    B, H, L, S, D, W, P, N = 2, 2, 10, 14, 16, 5, 8, 3
    q = mx.zeros((B, H, L, D), dtype=mx.float32)
    kv = mx.zeros((B, 1, S, D), dtype=mx.float32)
    packed = PackedPool(
        mx.zeros((B, P, D // 2), dtype=mx.uint8),
        mx.zeros((B, P, D // 16), dtype=mx.uint8),
    )
    topk = mx.zeros((B, L, N), dtype=mx.int32)
    sel = mx.ones((B, 1, L, N), dtype=mx.bool_)
    lp = mx.array([0, 6], dtype=mx.int32)

    out = v4._sparse_kernel_prefill(
        q, kv, packed, topk, None, sel, 0.25, None, W, left_padding=lp,
    )
    assert out is not None and out.shape == (B, H, L, D)
    # koff = 4, W = 5 -> bands:
    #   qs=0..4: ks=0, ke=8   (S=8),  lp=[0, 6]
    #   qs=4..8: ks=4, ke=12  (S=8),  lp=[0, 2]
    #   qs=8..10: ks=8, ke=14 (S=6),  lp=[0, 0]
    assert seen == [
        (4, 8, (B, 4, N), [0, 6], True),
        (4, 8, (B, 4, N), [0, 2], True),
        (2, 6, (B, 2, N), [0, 0], True),
    ]

    # Exact L == _SPARSE_KERNEL_MAX_L boundary stays one unsliced call.
    seen.clear()
    out_eq = v4._sparse_kernel_prefill(
        q[:, :, :4], kv[:, :, :6], packed, topk[:, :4], None,
        mx.ones((1, 4, N), dtype=mx.bool_), 0.25, None, W, left_padding=lp,
    )
    assert out_eq is not None and out_eq.shape == (B, H, 4, D)
    assert seen == [(4, 6, (1, 4, N), [0, 6], True)]

    # Value parity on CPU/GPU via _band_kernel, including S == L, window == 1,
    # and broadcast [1, L, N] sel_mask.
    calls = []
    _install_kq(monkeypatch, _chain_kernel([]), _band_kernel(calls))
    keys = mx.random.split(mx.random.key(99), 4)
    qr = mx.random.normal((B, H, L, D), key=keys[0])
    kvr = mx.random.normal((B, 1, L, D), key=keys[1])
    pr = mx.random.normal((B, P, D), key=keys[2])
    ti = mx.random.randint(0, P, (B, L, N), key=keys[3], dtype=mx.int32)
    bcast_sel = mx.arange(N)[None, None, :] < (mx.arange(L)[None, :, None] % N + 1)
    for win in (1, 5):
        calls.clear()
        monkeypatch.setattr(v4, "_SPARSE_KERNEL_MAX_L", L)
        ref = v4._sparse_kernel_prefill(qr, kvr, pr, ti, None, bcast_sel, 0.25, None, win)
        monkeypatch.setattr(v4, "_SPARSE_KERNEL_MAX_L", 4)
        got = v4._sparse_kernel_prefill(qr, kvr, pr, ti, None, bcast_sel, 0.25, None, win)
        assert ref is not None and got is not None
        mx.eval(ref, got)
        assert [c[0] for c in calls] == [L, 4, 4, 2]
        assert mx.allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_sparse_kernel_prefill_sliced_matches_unsliced_on_metal(monkeypatch):
    """Slicing L > _SPARSE_KERNEL_MAX_L into <= max_l bands matches the
    unsliced sdpa_sparse_prefill output with and without left_padding."""
    from helpers import _real_apple_gpu

    if not _real_apple_gpu():
        pytest.skip("needs a real Apple GPU")
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "sdpa_sparse_prefill"):
        pytest.skip("mlx-kquant without sdpa_sparse_prefill")

    monkeypatch.setattr(v4, "_SPARSE_PREFILL_LP", [None])
    has_lp = v4._sparse_prefill_takes_left_padding()

    keys = mx.random.split(mx.random.key(42), 5)
    B, H, L, S, D, W, P, N = 2, 4, 10, 14, 512, 5, 16, 4
    q = mx.random.normal((B, H, L, D), key=keys[0]).astype(mx.bfloat16)
    kv = mx.random.normal((B, 1, S, D), key=keys[1]).astype(mx.bfloat16)
    pooled = mx.random.normal((B, P, D), key=keys[2]).astype(mx.bfloat16)
    sinks = mx.random.normal((H,), key=keys[3]).astype(mx.bfloat16)
    topk = mx.random.randint(0, P, (B, L, N), key=keys[4], dtype=mx.int32)
    sel_mask = mx.broadcast_to(
        mx.arange(N)[None, None, :] < (mx.arange(L)[None, :, None] % N + 1),
        (B, L, N),
    )
    lp = mx.array([0, 6], dtype=mx.int32)
    scale = D ** -0.5

    ref_no_lp = v4._sparse_kernel_prefill(
        q, kv, pooled, topk, None, sel_mask, scale, sinks, W,
    )
    assert ref_no_lp is not None
    mx.eval(ref_no_lp)
    ref_lp = None
    if has_lp:
        ref_lp = v4._sparse_kernel_prefill(
            q, kv, pooled, topk, None, sel_mask, scale, sinks, W, left_padding=lp,
        )
        assert ref_lp is not None
        mx.eval(ref_lp)

    monkeypatch.setattr(v4, "_SPARSE_KERNEL_MAX_L", 4)
    got_no_lp = v4._sparse_kernel_prefill(
        q, kv, pooled, topk, None, sel_mask, scale, sinks, W,
    )
    assert got_no_lp is not None
    mx.eval(got_no_lp)
    assert mx.abs(got_no_lp.astype(mx.float32) - ref_no_lp.astype(mx.float32)).max().item() == 0.0

    if has_lp:
        got_lp = v4._sparse_kernel_prefill(
            q, kv, pooled, topk, None, sel_mask, scale, sinks, W, left_padding=lp,
        )
        assert got_lp is not None
        mx.eval(got_lp)
        assert mx.abs(got_lp.astype(mx.float32) - ref_lp.astype(mx.float32)).max().item() == 0.0


def test_split_softmax_handles_equal_then_unequal_shapes():
    """Guard against mlx 0.33.0's shapeless multi-output compile defect
    (docs/upstream-defects.md): an equal-shape call followed by an
    unequal-shape call must not broadcast logits_a and logits_b together."""
    from gmlx._vendor.mlx_vlm.models.deepseek_v4 import language as v4_vendor

    mx.random.seed(0)
    n = mx.random.normal((2, 2, 10, 1))
    sinks = mx.random.normal((1, 2, 1, 1))
    a0 = mx.random.normal((2, 2, 10, 4))
    b0 = mx.random.normal((2, 2, 10, 4))
    a1 = mx.random.normal((2, 2, 10, 10))
    b1 = mx.random.normal((2, 2, 10, 3))
    ns = mx.logaddexp(n, sinks)
    ref_a0, ref_b0 = mx.exp(a0 - n), mx.exp(b0 - n)
    ref_a1, ref_b1 = mx.exp(a1 - ns), mx.exp(b1 - ns)
    mx.eval(n, sinks, a0, b0, a1, b1, ref_a0, ref_b0, ref_a1, ref_b1)

    for fn in (v4._split_softmax, v4_vendor._split_softmax):
        wa0, wb0 = fn(n, a0, b0)
        mx.eval(wa0, wb0)
        assert wa0.shape == (2, 2, 10, 4) and wb0.shape == (2, 2, 10, 4)
        assert mx.allclose(wa0, ref_a0, atol=1e-6).item()
        assert mx.allclose(wb0, ref_b0, atol=1e-6).item()
        wa1, wb1 = fn(n, a1, b1, sinks=sinks)
        mx.eval(wa1, wb1)
        assert wa1.shape == (2, 2, 10, 10) and wb1.shape == (2, 2, 10, 3)
        assert mx.allclose(wa1, ref_a1, atol=1e-6).item()
        assert mx.allclose(wb1, ref_b1, atol=1e-6).item()
