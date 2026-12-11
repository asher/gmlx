"""Decode routes of the qwen4exp layers that replace an op chain: the
sparse gather that makes its rows from the block selection, the host
build of the gather rows and mask, the batched indexer query projection
and the float32-row projections of half weights. Each matches the route
it replaces (bit for bit where it claims to) and declines the inputs it
does not cover."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.model import Attention, ModelArgs, QSAKVCache


gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")

H, R = 2, 4


@pytest.fixture
def fresh_sel(monkeypatch):
    """Rebuild the selection gather kernel under this test's environment."""
    monkeypatch.setattr(q4, "_kv_gather_sel_kernel", None)


def _cache(monkeypatch, B, D, dtype, cap="16"):
    """A cache of B rows, 41 in the base and 7 in the tail."""
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", cap)
    c, ks, vs = QSAKVCache(ratio=R), [], []
    for i, n in enumerate([41, 1, 1, 1, 3, 1]):
        mx.random.seed(600 + i)
        k = mx.random.normal((B, H, n, D)).astype(dtype)
        v = mx.random.normal((B, H, n, D)).astype(dtype)
        c.append_qsa(k, v, mx.random.normal((B, n, 8)))
        ks.append(np.asarray(k.astype(mx.float32)))
        vs.append(np.asarray(v.astype(mx.float32)))
    return c, np.concatenate(ks, axis=2), np.concatenate(vs, axis=2)


def _selection(B, L, offset, topk, seed):
    """Distinct complete blocks per row and query, different across rows."""
    rng = np.random.default_rng(seed)
    n = (offset + 1) // R
    sel = np.stack([np.stack([rng.permutation(n)[:topk] for _ in range(L)])
                    for _ in range(B)])
    return mx.array(sel.astype(np.int32))


# ---------------------------------------------------------------------------
# The selection gather
# ---------------------------------------------------------------------------


@gpu_only
@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_selection_gather_reads_the_rows_of_the_row_gather(
        monkeypatch, fresh_sel, L, dtype):
    """Two batch rows with different selections, blocks on both sides of
    the base and tail boundary, read in the cache dtype and widened."""
    B, D, topk = 2, 32, 5
    c, k_ref, v_ref = _cache(monkeypatch, B, D, dtype)
    assert c._tl == 7
    offset = c.offset - L
    sel = _selection(B, L, offset, topk, seed=L)
    tail = q4._gather_tail_host(offset, L, R)
    idx, _ = q4._gather_rows_host(sel, offset, L, R, topk)
    rows = idx.reshape(B, -1).astype(mx.int32)
    for want in (None, mx.float32):
        got = c.gather_kv_sel(sel, tail, want)
        assert got is not None
        ref = c.gather_kv(rows, want)
        for g, r in zip(got, ref):
            assert g.dtype == (want or dtype)
            assert mx.array_equal(g, r).item()
    flat = np.asarray(rows)
    k, v = c.gather_kv_sel(sel, tail, mx.float32)
    for b in range(B):
        assert np.array_equal(np.asarray(k)[b], k_ref[b][:, flat[b]])
        assert np.array_equal(np.asarray(v)[b], v_ref[b][:, flat[b]])


def _refuses(*a, **k):
    raise AssertionError("the kernel ran on an input it does not cover")


@pytest.mark.parametrize("case", ["no_kernel", "no_tail", "head_dim"])
def test_selection_gather_declines(monkeypatch, case):
    D = 24 if case == "head_dim" else 32
    c, _, _ = _cache(monkeypatch, 1, D, mx.float32,
                     cap="0" if case == "no_tail" else "16")
    monkeypatch.setattr(q4, "_kv_gather_sel",
                        (lambda: None) if case == "no_kernel"
                        else (lambda: _refuses))
    offset = c.offset - 1
    sel = _selection(1, 1, offset, 3, seed=0)
    assert c.gather_kv_sel(sel, q4._gather_tail_host(offset, 1, R)) is None


def test_selection_gather_lever(monkeypatch, fresh_sel):
    monkeypatch.setenv("GMLX_Q4_GATHER_SEL", "0")
    assert q4._kv_gather_sel() is None


def _layer(head_dim, dtype):
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=12, num_key_value_heads=2,
                     head_dim=head_dim, indexer_budget=8,
                     compress_ratios=[R], layer_types=["full_attention"])
    mx.random.seed(13)
    layer = Attention(args, 0)
    layer.set_dtype(dtype)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
    return layer


def _decode(layer, widths):
    mx.random.seed(31)
    cache = QSAKVCache(ratio=R)
    dtype = layer.q_proj.weight.dtype
    outs = [layer(mx.random.normal((1, 41, 128)).astype(dtype), mask=None,
                  cache=cache)]
    for w in widths:
        outs.append(layer(mx.random.normal((1, w, 128)).astype(dtype),
                          mask=None, cache=cache))
        if w > 1:
            cache.trim(w - 1)
    mx.eval(*outs)
    return outs


@gpu_only
@pytest.mark.parametrize("head_dim, dtype", [(64, mx.float32),
                                             (128, mx.bfloat16)])
def test_the_layer_takes_the_selection_gather_with_the_bits_of_the_row_gather(
        monkeypatch, fresh_sel, head_dim, dtype):
    """Decode and verify-width steps on the gathered attention path, with
    rollbacks and tail folds."""
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", "4")
    used = []
    orig = QSAKVCache.gather_kv_sel

    def counted(self, *a, **k):
        out = orig(self, *a, **k)
        used.append(out is not None)
        return out

    monkeypatch.setattr(QSAKVCache, "gather_kv_sel", counted)
    layer = _layer(head_dim, dtype)
    widths = [1, 1, 3, 1, 4, 1, 1, 2, 1, 1, 1, 1, 3, 1]
    got = _decode(layer, widths)
    assert sum(used) >= len(widths) // 2
    monkeypatch.setattr(q4, "_kv_gather_sel", lambda: None)
    ref = _decode(layer, widths)
    for a, b in zip(got, ref):
        assert mx.array_equal(a, b).item()


# ---------------------------------------------------------------------------
# Host gather rows and mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("L", [1, 2, 4])
@pytest.mark.parametrize("offset", [40, 41, 42, 43, 517])
def test_host_gather_rows_are_the_device_chain(offset, L):
    """The selected blocks' members, then each query's tail block clamped
    to the query, with the rows past the query masked out."""
    B, topk = 2, 3
    sel = _selection(B, L, offset, topk, seed=offset)
    idx, bias = q4._gather_rows_host(sel, offset, L, R, topk)
    s = np.asarray(sel)
    for b in range(B):
        for i in range(L):
            end = offset + i + 1
            members = (s[b, i][:, None] * R + np.arange(R)).reshape(-1)
            tail = end // R * R + np.arange(R)
            assert np.array_equal(np.asarray(idx)[b, i],
                                  np.concatenate([members,
                                                  np.minimum(tail, end - 1)]))
            assert np.array_equal(np.asarray(bias)[b, i],
                                  np.concatenate([np.ones(topk * R, bool),
                                                  tail < end]))
    tail = q4._gather_tail_host(offset, L, R)
    none, same = q4._gather_rows_host(sel, offset, L, R, topk, tail)
    assert none is None and mx.array_equal(same, bias).item()


# ---------------------------------------------------------------------------
# The batched indexer query projection
# ---------------------------------------------------------------------------


def _lin(K, N, bias=False):
    mx.random.seed(5)
    lin = nn.Linear(K, N, bias=bias)
    lin.weight = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
    return lin


@pytest.mark.parametrize("case", ["width", "rows", "bias", "k", "quant"])
def test_batched_indexer_projection_declines(monkeypatch, case):
    monkeypatch.setattr(q4, "_kq_skinny", lambda xdt, wdt: _refuses)
    B, L, K = {"width": (2, 2, 64), "rows": (17, 1, 64),
               "k": (2, 1, 66)}.get(case, (2, 1, 64))
    lin = _lin(K, 32, bias=case == "bias")
    if case == "quant":
        lin.set_dtype(mx.float32)
        lin = nn.QuantizedLinear.from_linear(lin)
    assert q4._indexer_proj_rows(lin, mx.zeros((B, L, K))) is None


@gpu_only
@pytest.mark.parametrize("B", [1, 5, 16])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_batched_indexer_projection_is_each_rows_own(B, dtype):
    lin = _lin(256, 512)
    mx.random.seed(B)
    x = mx.random.normal((B, 1, 256)).astype(dtype)
    got = q4._indexer_proj_rows(lin, x)
    assert got is not None and got.shape == (B, 1, 512)
    for b in range(B):
        assert mx.array_equal(got[b:b + 1],
                              q4._indexer_proj(lin, x[b:b + 1])).item()


# ---------------------------------------------------------------------------
# Float32 rows on half weights
# ---------------------------------------------------------------------------


@pytest.fixture
def row1_lever():
    q4._row1_gemv.cache_clear()
    q4._row1_mlx_lever.cache_clear()
    yield
    q4._row1_gemv.cache_clear()
    q4._row1_mlx_lever.cache_clear()


def _row_linear(K=64, N=48):
    lin = _lin(K, N)
    lin.__class__ = q4._F32RowLinear
    lin.eval()
    return lin


def _routes(monkeypatch):
    seen = []

    def skinny(x, w):
        seen.append("skinny")
        return x @ w.astype(x.dtype).T

    def gemv(x, w):
        seen.append("gemv")
        return x @ w.astype(x.dtype).T

    monkeypatch.setattr(q4, "_kq_skinny", lambda xdt, wdt: skinny)
    monkeypatch.setattr(q4, "_gp_head_gemv", lambda: gemv)
    return seen


@pytest.mark.parametrize("lever", [False, True])
def test_float32_rows_take_their_kernel(monkeypatch, row1_lever, lever):
    """Float32 rows take kq.skinny_matmul at 1 (head gemv under
    GMLX_Q4_ROW1_GEMV) and 9..16, head gemv at 2..8; bfloat16 rows take
    kq.skinny_matmul at 1 and 8..16 (and 2..7 for large square/wide
    weights); anything else nn.Linear."""
    if lever:
        monkeypatch.setenv("GMLX_Q4_ROW1_GEMV", "1")
    seen = _routes(monkeypatch)
    lin = _row_linear()
    cases = [
        ((1, 1, 64), mx.float32, "gemv" if lever else "skinny"),
        ((1, 7, 64), mx.float32, "gemv"),
        ((4, 4, 64), mx.float32, "skinny"),
        ((17, 1, 64), mx.float32, None),
        ((64,), mx.float32, None),
        ((1, 1, 64), mx.bfloat16, "skinny"),
        ((1, 4, 64), mx.bfloat16, None),
        ((2, 4, 64), mx.bfloat16, "skinny"),
    ]
    for shape, dtype, route in cases:
        seen.clear()
        x = mx.random.normal(shape).astype(dtype)
        y = lin(x)
        assert y.shape == shape[:-1] + (48,)
        assert seen == ([route] if route else []), (shape, dtype)
    seen.clear()
    lin.train()
    lin(mx.zeros((1, 1, 64)))
    assert seen == []


@pytest.mark.parametrize("case,route", [
    ("fits", "mlx"), ("f16", "mlx"), ("k_off_128", "skinny"),
    ("n_off_4", "skinny"), ("k_16n", "skinny"), ("f32_weight", "skinny"),
    ("lever_off", "skinny"), ("row1_gemv", "gemv")])
def test_one_float32_row_takes_the_mlx_order_kernel(monkeypatch, row1_lever,
                                                    case, route):
    """One row of a half weight in whole 128-input steps, N in fours and
    K under 16 N takes the MLX-order kernel; any other weight,
    GMLX_Q4_ROW1_MLX=0 and GMLX_Q4_ROW1_GEMV keep their routes."""
    seen = _routes(monkeypatch)
    monkeypatch.setattr(
        q4, "_row1_mlx",
        lambda x, w: seen.append("mlx") or x @ w.astype(x.dtype).T)
    if case != "lever_off":
        monkeypatch.setattr(
            q4, "_row1_mlx_on", lambda: q4._row1_mlx_lever())
    K, N = {"k_off_128": (192, 48), "n_off_4": (128, 46),
            "k_16n": (768, 48)}.get(case, (128, 48))
    if case == "lever_off":
        monkeypatch.setenv("GMLX_Q4_ROW1_MLX", "0")
    if case == "row1_gemv":
        monkeypatch.setenv("GMLX_Q4_ROW1_GEMV", "1")
    lin = _row_linear(K=K, N=N)
    if case == "f16":
        lin.weight = lin.weight.astype(mx.float16)
    if case == "f32_weight":
        lin.weight = lin.weight.astype(mx.float32)
    y = lin(mx.random.normal((1, 1, K)))
    assert y.shape == (1, 1, N)
    assert seen == [route]


@gpu_only
@pytest.mark.parametrize("wdt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("N,K", [(48, 128), (96, 512), (4096, 2048),
                                 (2048, 4096), (512, 2048), (2048, 512)])
def test_one_float32_row_has_the_bits_of_mlx_float32_matmul(row1_lever, N, K,
                                                            wdt):
    """The kernel's sums are MLX's float32 gemv's: the bits of x @ w.T on
    the float32 copy of w that MLX's own matmul would make."""
    lin = _row_linear(K=K, N=N)
    lin.weight = lin.weight.astype(wdt)
    for seed in range(3):
        mx.random.seed(seed)
        x = mx.random.normal((1, 1, K)) * (1.0 + seed)
        want = x @ lin.weight.astype(mx.float32).T
        assert q4._row1_mlx_fits(lin.weight) and q4._row1_mlx_on()
        assert mx.array_equal(lin(x), want), (N, K, wdt, seed)


def test_float32_rows_decline_a_k_off_four(monkeypatch, row1_lever):
    seen = _routes(monkeypatch)
    _row_linear(K=66)(mx.zeros((1, 1, 66)))
    assert seen == []


@gpu_only
@pytest.mark.parametrize("rows", [1, 2, 8, 16])
def test_float32_rows_compute_the_float32_product(row1_lever, rows):
    lin = _row_linear(K=512, N=96)
    mx.random.seed(rows)
    x = mx.random.normal((rows, 1, 512))
    # float64 on the host: MLX's own float32 matmul from 2 rows is about
    # 1e-3 off it, these routes stay within float32 rounding.
    want = (np.asarray(x, dtype=np.float64)
            @ np.asarray(lin.weight.astype(mx.float32), dtype=np.float64).T)
    got = lin(x)
    assert got.dtype == mx.float32
    assert np.abs(np.asarray(got) - want).max() < 1e-5


def test_float32_row_swap_skips_the_indexer(monkeypatch):
    """The owner's bias-free half projections swap; the indexer's keep
    their own route."""

    class _Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [_layer(64, mx.bfloat16)]

    held = _Holder()
    assert q4._f32_row_linears(held, owners=(Attention,)) == 4
    layer = held.layers[0]
    assert type(layer.q_proj) is q4._F32RowLinear
    assert type(layer.indexer.q_proj) is nn.Linear
    monkeypatch.setenv("GMLX_Q4_F32_SKINNY", "0")
    assert q4._f32_row_linears(_Holder(), owners=(Attention,)) == 0


@pytest.mark.parametrize("slot", ["_gdn_ba_weight", "_gdn_zba_weight"])
def test_float32_row_swap_keeps_a_cut_and_a_borrowed_head(slot):
    """The members of a gated-delta weight cut stay plain Linears, so the
    decode keeps reading the cut, and a module held under a ``_`` name (a
    drafter's reference to the target's head) is not the owner's."""
    from gmlx.upstream.gdn_patches import _live_cat

    class _Gdn(nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b",
                         "in_proj_a"):
                setattr(self, name, _lin(64, 32))
            self._head = _lin(64, 48)

    gdn = _Gdn()
    members = (("in_proj_z", "in_proj_b", "in_proj_a")
               if slot == "_gdn_zba_weight" else ("in_proj_b", "in_proj_a"))
    cut = mx.concatenate([getattr(gdn, k).weight for k in members])
    object.__setattr__(gdn, slot, cut)
    swapped = q4._f32_row_linears(gdn, owners=(_Gdn,))
    assert swapped == 4 - len(members)
    assert type(gdn.in_proj_qkv) is q4._F32RowLinear
    assert type(gdn._head) is nn.Linear
    assert _live_cat(gdn, slot, members) is cut


@gpu_only
def test_gdn_verify_v2_ba_q8_fold_matches_plain():
    """BA_FOLD == 2 (inline q8_0 ba_weight in _gdn_verify_v2) matches
    running ba_kq(inputs) separately before _gdn_verify_v2."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear
    from gmlx.upstream import gdn_patches as gp

    mx.random.seed(17)
    args = q4.ModelArgs(
        hidden_size=256, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4,
        layer_types=["linear_attention"], vocab_size=32,
    )
    gdn = q4.GatedDeltaNet(args)
    gdn.set_dtype(mx.bfloat16)
    gdn.eval()
    # Replace b/a with q8_0 KQuantLinears and _gdn_ba_kq matching Qwen4 GGUF loads.
    w_ba = mx.random.normal((2 * gdn.num_v_heads, args.hidden_size)) * 0.05
    wq, _ = kq.quantize(w_ba, "q8_0")
    ba_lin = KQuantLinear(args.hidden_size, 2 * gdn.num_v_heads, False, "q8_0")
    ba_lin.weight = wq
    gdn.in_proj_b = KQuantLinear(args.hidden_size, gdn.num_v_heads, False, "q8_0")
    gdn.in_proj_a = KQuantLinear(args.hidden_size, gdn.num_v_heads, False, "q8_0")
    object.__setattr__(gdn, "_gdn_ba_kq", ba_lin)
    mx.eval(gdn.parameters(), ba_lin.weight)

    B, S = 2, 4
    x = (mx.random.normal((B, S, args.hidden_size)) * 0.1).astype(mx.bfloat16)
    qkv = gdn.in_proj_qkv(x)
    z = gdn.in_proj_z(x).reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
    ba = ba_lin(x)
    conv0 = mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=mx.bfloat16)
    state0 = mx.zeros(
        (B, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32
    )
    mx.eval(x, qkv, z, ba, conv0, state0)

    from gmlx.cache.kv_cache import ArraysCache

    c_ref = ArraysCache(2)
    c_ref[0], c_ref[1] = conv0, state0
    c_fold = ArraysCache(2)
    c_fold[0], c_fold[1] = conv0, state0
    w_q8 = gp._gdn_ba_q8_weight(gdn, x)
    assert w_q8 is ba_lin.weight
    y_ref = gp._gdn_verify_v2(gdn, x, qkv, ba, z, None, c_ref, [], ba_weight=None)
    y_fold = gp._gdn_verify_v2(gdn, x, qkv, None, z, None, c_fold, [], ba_weight=w_q8)
    mx.eval(y_ref, y_fold, c_ref[0], c_fold[0])
    np.testing.assert_allclose(
        np.array(y_fold.astype(mx.float32)),
        np.array(y_ref.astype(mx.float32)),
        rtol=2e-2, atol=2e-2,
    )
