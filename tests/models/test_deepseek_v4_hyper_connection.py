"""HyperConnection parity: module output vs a naive-ops reference.

On a Metal GPU the module dispatches the fused norm+mix+sinkhorn+collapse
kernel; under KQUANT_FORCE_CPU (or non-Metal) it takes the compiled ops
path. Both are checked against the same eager reference.
"""

import mlx.core as mx
import pytest

from gmlx.models.deepseek_v4.hyper_connection import (
    HyperConnection,
    hc_expand,
    hc_expand_collapse,
)


class _Cfg:
    hc_mult = 4
    hc_sinkhorn_iters = 5
    hc_eps = 1e-6
    rms_norm_eps = 1e-6
    hidden_size = 256


def _reference(x, fn, base, scale, cfg):
    hc, eps = cfg.hc_mult, cfg.hc_eps
    y = x.astype(mx.float32)
    z = mx.fast.rms_norm(y.flatten(-2), None, cfg.rms_norm_eps)
    mixes = z @ fn.T
    pre = mx.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * mx.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = mixes[..., 2 * hc :].reshape(*mixes.shape[:-1], hc, hc) * scale[2]
    comb = comb + base[2 * hc :].reshape(hc, hc)
    comb = mx.softmax(comb, axis=-1, precise=True) + eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    for _ in range(cfg.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    collapsed = (pre[..., None] * y).sum(axis=2).astype(x.dtype)
    return collapsed, post, comb


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("length", [1, 4, 13])
def test_hyper_connection_matches_reference(dtype, length):
    cfg = _Cfg()
    mx.random.seed(11)
    hc = HyperConnection(cfg)
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)

    x = (
        mx.random.normal((1, length, cfg.hc_mult, cfg.hidden_size)) * 1.7
    ).astype(dtype)
    collapsed, post, comb = hc(x)
    ref_collapsed, ref_post, ref_comb = _reference(
        x, hc.fn, hc.base, hc.scale, cfg
    )
    mx.eval(collapsed, post, comb, ref_collapsed, ref_post, ref_comb)

    ctol = 2e-2 if dtype == mx.float16 else 1e-1
    assert collapsed.shape == ref_collapsed.shape
    assert (
        mx.abs(collapsed.astype(mx.float32) - ref_collapsed.astype(mx.float32))
        .max()
        .item()
        < ctol
    )
    assert mx.abs(post - ref_post).max().item() < 3e-3
    assert mx.abs(comb - ref_comb).max().item() < 3e-3


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("length", [1, 4, 13])
def test_hc_expand_collapse_matches_pair(dtype, length):
    cfg = _Cfg()
    mx.random.seed(23)
    hc = HyperConnection(cfg)
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)

    x = (mx.random.normal((1, length, cfg.hidden_size)) * 1.7).astype(dtype)
    residual = (
        mx.random.normal((1, length, cfg.hc_mult, cfg.hidden_size)) * 1.7
    ).astype(dtype)
    post = (mx.random.normal((1, length, cfg.hc_mult)) * 0.5 + 1.0).astype(
        mx.float32
    )
    comb = mx.softmax(
        mx.random.normal((1, length, cfg.hc_mult, cfg.hc_mult)), axis=-1
    ).astype(mx.float32)

    h, collapsed, post2, comb2 = hc_expand_collapse(hc, x, residual, post, comb)
    ref_h = hc_expand(x, residual, post, comb)
    ref_collapsed, ref_post2, ref_comb2 = _reference(
        ref_h, hc.fn, hc.base, hc.scale, cfg
    )
    mx.eval(h, collapsed, post2, comb2, ref_h, ref_collapsed, ref_post2,
            ref_comb2)

    htol = 1e-3 if dtype == mx.float16 else 8e-3
    ctol = 2e-2 if dtype == mx.float16 else 1e-1
    assert (
        mx.abs(h.astype(mx.float32) - ref_h.astype(mx.float32)).max().item()
        < htol
    )
    assert (
        mx.abs(collapsed.astype(mx.float32) - ref_collapsed.astype(mx.float32))
        .max()
        .item()
        < ctol
    )
    assert mx.abs(post2 - ref_post2).max().item() < 3e-3
    assert mx.abs(comb2 - ref_comb2).max().item() < 3e-3


@pytest.mark.parametrize("length", [2, 5, 8])
def test_fused_front_matches_reference_over_short_block(length):
    """The fused front (front_reduce + sinkhorn collapse with the folded
    RMSNorm) applies to steps up to GMLX_HC_M1_MAX_ROWS rows, not only
    the single decode row: an MTP verify block matches the eager module
    plus the norm, and the expand-fused front matches expand + front."""
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    # The fused front needs a hidden size that is a multiple of 1024.
    cfg = _Cfg()
    cfg.hidden_size = 1024
    mx.random.seed(31)
    hc = HyperConnection(cfg)
    hc.eval()  # the fused route is inference-only; modules start in training mode
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    w = (mx.random.normal((cfg.hidden_size,)) * 0.1 + 1.0).astype(mx.bfloat16)
    x = (
        mx.random.normal((1, length, cfg.hc_mult, cfg.hidden_size)) * 1.7
    ).astype(mx.bfloat16)
    if not hc.m1_fused_ok(x):
        pytest.skip("fused hyper-connection front unavailable here")
    assert not hc.m1_fused_ok(
        mx.zeros((1, hcm._HC_M1_MAX_ROWS + 1, cfg.hc_mult, cfg.hidden_size),
                 dtype=mx.bfloat16))

    normed, post, comb = hc.fused_m1(x, w)
    ref_collapsed, ref_post, ref_comb = _reference(
        x, hc.fn, hc.base, hc.scale, cfg)
    ref_normed = mx.fast.rms_norm(ref_collapsed, w, cfg.rms_norm_eps)
    mx.eval(normed, post, comb, ref_normed, ref_post, ref_comb)
    assert normed.shape == ref_normed.shape == (1, length, cfg.hidden_size)
    assert mx.abs(normed.astype(mx.float32)
                  - ref_normed.astype(mx.float32)).max().item() < 1e-1
    assert mx.abs(post - ref_post).max().item() < 3e-3
    assert mx.abs(comb - ref_comb).max().item() < 3e-3

    x_sub = (mx.random.normal((1, length, cfg.hidden_size)) * 1.7).astype(
        mx.bfloat16)
    h, (normed2, post2, comb2) = hc.fused_m1_expand(
        (x_sub, x, post, comb), w)
    # The kernel is bit-identical to the M=1 eager expand (one fp32 pass,
    # one cast); the generic hc_expand rounds per op and sits a bf16 ulp
    # or two away even at one row.
    ref_h = hcm.hc_expand_m1(x_sub, x, post, comb)
    ref_normed2, ref_post2, ref_comb2 = hc.fused_m1(ref_h, w)
    mx.eval(h, normed2, post2, comb2, ref_h, ref_normed2, ref_post2,
            ref_comb2)
    assert mx.array_equal(h, ref_h)
    assert mx.abs(normed2.astype(mx.float32)
                  - ref_normed2.astype(mx.float32)).max().item() < 1e-1
    assert mx.abs(post2 - ref_post2).max().item() < 3e-3
    assert mx.abs(comb2 - ref_comb2).max().item() < 3e-3


@pytest.mark.parametrize("length", [1, 2, 5])
def test_fused_cycle_matches_pair(length, monkeypatch):
    """The one-dispatch cycle (mlx-kquant hc_front_expand_collapse) and
    the two-kernel pair give bit-identical h, normed output, post and
    comb; GMLX_HC_FUSED_CYCLE=0 selects the pair."""
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    if not hcm._KQ_HC_CYCLE:
        pytest.skip("mlx-kquant hc_front_expand_collapse unavailable here")
    cfg = _Cfg()
    cfg.hidden_size = 1024
    mx.random.seed(37)
    hc = HyperConnection(cfg)
    hc.eval()
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    w = (mx.random.normal((cfg.hidden_size,)) * 0.1 + 1.0).astype(mx.bfloat16)
    x = (
        mx.random.normal((1, length, cfg.hc_mult, cfg.hidden_size)) * 1.7
    ).astype(mx.bfloat16)
    if not hc.m1_fused_ok(x):
        pytest.skip("fused hyper-connection front unavailable here")
    _, post, comb = hc.fused_m1(x, w)
    x_sub = (mx.random.normal((1, length, cfg.hidden_size)) * 1.7).astype(
        mx.bfloat16)
    mx.eval(post, comb, x_sub)

    monkeypatch.setenv("GMLX_HC_FUSED_CYCLE", "0")
    h_p, (n_p, post_p, comb_p) = hc.fused_m1_expand((x_sub, x, post, comb), w)
    monkeypatch.setenv("GMLX_HC_FUSED_CYCLE", "1")
    h_f, (n_f, post_f, comb_f) = hc.fused_m1_expand((x_sub, x, post, comb), w)
    mx.eval(h_p, n_p, post_p, comb_p, h_f, n_f, post_f, comb_f)
    assert mx.array_equal(h_f, h_p)
    assert mx.array_equal(n_f, n_p)
    assert mx.array_equal(post_f, post_p)
    assert mx.array_equal(comb_f, comb_p)


def test_cycle_takes_the_pair_by_default(monkeypatch):
    """A decode cycle runs the two-kernel pair unless GMLX_HC_FUSED_CYCLE=1
    asks for the one-dispatch cycle, which serves slower."""
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    if not hcm._KQ_HC_CYCLE:
        pytest.skip("mlx-kquant hc_front_expand_collapse unavailable here")
    cfg = _Cfg()
    cfg.hidden_size = 1024
    mx.random.seed(41)
    hc = HyperConnection(cfg)
    hc.eval()
    w = mx.ones((cfg.hidden_size,), dtype=mx.bfloat16)
    x = mx.random.normal((1, 1, cfg.hc_mult, cfg.hidden_size)).astype(
        mx.bfloat16)
    if not hc.m1_fused_ok(x):
        pytest.skip("fused hyper-connection front unavailable here")
    _, post, comb = hc.fused_m1(x, w)
    x_sub = mx.random.normal((1, 1, cfg.hidden_size)).astype(mx.bfloat16)
    calls = []
    fused_op = hcm._kq.hc_front_expand_collapse

    def spy(*a, **k):
        calls.append(1)
        return fused_op(*a, **k)

    monkeypatch.setattr(hcm._kq, "hc_front_expand_collapse", spy)
    monkeypatch.delenv("GMLX_HC_FUSED_CYCLE", raising=False)
    mx.eval(hc.fused_m1_expand((x_sub, x, post, comb), w))
    assert not calls
    monkeypatch.setenv("GMLX_HC_FUSED_CYCLE", "1")
    mx.eval(hc.fused_m1_expand((x_sub, x, post, comb), w))
    assert calls


@pytest.mark.parametrize("length", [1, 2, 5])
def test_lag_collapse_matches_reference(length):
    """The lagged M=1 route (V4.1): the front reduction plus the sinkhorn
    kernel that emits this sublayer's pre and collapses with a pre handed
    in, the sublayer RMSNorm folded into the output."""
    cfg = _Cfg()
    cfg.hidden_size = 1024
    mx.random.seed(41)
    hc = HyperConnection(cfg)
    hc.eval()
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    w = (mx.random.normal((cfg.hidden_size,)) * 0.1 + 1.0).astype(mx.bfloat16)
    x = (
        mx.random.normal((1, length, cfg.hc_mult, cfg.hidden_size)) * 1.7
    ).astype(mx.bfloat16)
    pre_in = mx.softmax(mx.random.normal((1, length, cfg.hc_mult)), axis=-1)
    if not hc.m1_fused_ok(x):
        pytest.skip("fused hyper-connection front unavailable here")

    mixes_raw, ssq = hc.front_m1(x)
    normed, pre, post, comb = hc.lag_collapse_m1(x, mixes_raw, ssq, w, pre_in)

    ref_collapsed, ref_post, ref_comb = _reference(
        x, hc.fn, hc.base, hc.scale, cfg)
    y = x.astype(mx.float32)
    z = mx.fast.rms_norm(y.flatten(-2), None, cfg.rms_norm_eps)
    mixes = z @ hc.fn.T
    ref_pre = mx.sigmoid(
        mixes[..., :cfg.hc_mult] * hc.scale[0] + hc.base[:cfg.hc_mult]
    ) + cfg.hc_eps
    ref_lag = (pre_in[..., None] * y).sum(axis=2).astype(x.dtype)
    ref_normed = mx.fast.rms_norm(ref_lag, w, cfg.rms_norm_eps)
    mx.eval(normed, pre, post, comb, ref_normed, ref_pre, ref_post, ref_comb)

    assert normed.shape == ref_normed.shape == (1, length, cfg.hidden_size)
    assert mx.abs(normed.astype(mx.float32)
                  - ref_normed.astype(mx.float32)).max().item() < 1e-1
    assert mx.abs(pre - ref_pre).max().item() < 3e-3
    assert mx.abs(post - ref_post).max().item() < 3e-3
    assert mx.abs(comb - ref_comb).max().item() < 3e-3
    # the collapse read pre_in, not this sublayer's pre
    own = (pre[..., None] * y).sum(axis=2).astype(x.dtype)
    mx.eval(own)
    assert mx.abs(own.astype(mx.float32)
                  - ref_lag.astype(mx.float32)).max().item() > 1e-1


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("length", [17, 48])
def test_wide_lag_expand_matches_reference(dtype, length):
    """Prefill-width front_wide and fused_lag_expand_wide match the eager
    reference on both aligned and unaligned row counts, on GPU and CPU."""
    cfg = _Cfg()
    cfg.hidden_size = 1024
    mx.random.seed(53)
    hc = HyperConnection(cfg)
    hc.eval()
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    w = (mx.random.normal((cfg.hidden_size,)) * 0.1 + 1.0).astype(dtype)
    resid = (
        mx.random.normal((1, length, cfg.hc_mult, cfg.hidden_size)) * 1.5
    ).astype(dtype)
    x_sub = (mx.random.normal((1, length, cfg.hidden_size)) * 1.5).astype(dtype)
    post_in = (mx.random.normal((1, length, cfg.hc_mult)) * 0.3 + 1.0).astype(
        mx.float32
    )
    comb_in = mx.softmax(
        mx.random.normal((1, length, cfg.hc_mult, cfg.hc_mult)), axis=-1
    ).astype(mx.float32)
    pre_in = mx.softmax(
        mx.random.normal((1, length, cfg.hc_mult)), axis=-1
    ).astype(mx.float32)

    h, (normed, pre, post, comb) = hc.fused_lag_expand_wide(
        (x_sub, resid, post_in, comb_in), w, pre_in
    )
    ref_h = hc_expand(x_sub, resid, post_in, comb_in)
    y = ref_h.astype(mx.float32)
    z = mx.fast.rms_norm(y.flatten(-2), None, cfg.rms_norm_eps)
    mixes = z @ hc.fn.T
    _, ref_post, ref_comb = _reference(ref_h, hc.fn, hc.base, hc.scale, cfg)
    ref_pre = mx.sigmoid(
        mixes[..., : cfg.hc_mult] * hc.scale[0] + hc.base[: cfg.hc_mult]
    ) + cfg.hc_eps
    ref_lag = (pre_in[..., None] * y).sum(axis=2).astype(dtype)
    ref_normed = mx.fast.rms_norm(ref_lag, w, cfg.rms_norm_eps)
    mx.eval(h, normed, pre, post, comb, ref_h, ref_normed, ref_pre, ref_post, ref_comb)

    htol = 1e-3 if dtype == mx.float16 else 2e-2
    ctol = 2e-2 if dtype == mx.float16 else 1e-1
    assert mx.abs(h.astype(mx.float32) - ref_h.astype(mx.float32)).max().item() < htol
    assert (
        mx.abs(normed.astype(mx.float32) - ref_normed.astype(mx.float32)).max().item()
        < ctol
    )
    assert mx.abs(pre - ref_pre).max().item() < 3e-3
    assert mx.abs(post - ref_post).max().item() < 3e-3
    assert mx.abs(comb - ref_comb).max().item() < 3e-3


def test_lag_cycle_switch_is_independent_of_non_lag_switch(monkeypatch):
    """GMLX_HC_FUSED_LAG_CYCLE controls the lagged cycle (default on, 0 off)
    without sharing GMLX_HC_FUSED_CYCLE's opposite default."""
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    monkeypatch.delenv("GMLX_HC_FUSED_CYCLE", raising=False)
    monkeypatch.delenv("GMLX_HC_FUSED_LAG_CYCLE", raising=False)
    assert hcm._hc_fused_cycle() is False
    assert hcm._hc_fused_lag_cycle() is True

    monkeypatch.setenv("GMLX_HC_FUSED_CYCLE", "0")
    assert hcm._hc_fused_lag_cycle() is True
    monkeypatch.setenv("GMLX_HC_FUSED_CYCLE", "1")
    assert hcm._hc_fused_cycle() is True
    assert hcm._hc_fused_lag_cycle() is True

    monkeypatch.setenv("GMLX_HC_FUSED_LAG_CYCLE", "0")
    assert hcm._hc_fused_lag_cycle() is False
    assert hcm._hc_fused_cycle() is True


def test_wide_mma_probe_succeeds_on_apple_gpu():
    """The float16 wide MMA probe passes on any real Apple GPU (catches
    guard.eval signature regressions swallowed by except Exception)."""
    from helpers import _real_apple_gpu
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    if not _real_apple_gpu() or not hcm._HC_WIDE_FUSED_ENABLED:
        pytest.skip("wide MMA probe needs a real Apple GPU with wide fused enabled")
    hcm._WIDE_MMA_PROBE.pop(mx.float16, None)
    assert hcm._wide_mma_ok(mx.float16) is True


def test_front_wide_mma_width_cap(monkeypatch):
    """Standalone front_wide caps the two-term MMA kernel at
    _HC_FRONT_WIDE_MMA_MAX_ROWS rows, while fused_lag_expand_wide keeps
    taking the wide MMA pair past the cap."""
    from helpers import _real_apple_gpu
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    if not _real_apple_gpu() or not hcm._HC_WIDE_FUSED_ENABLED:
        pytest.skip("wide MMA dispatch needs a real Apple GPU with wide fused enabled")

    cfg = _Cfg()
    cfg.hidden_size = 256
    mx.random.seed(71)
    hc = HyperConnection(cfg)
    hc.eval()
    mix_rows = (2 + cfg.hc_mult) * cfg.hc_mult
    hc.fn = (
        mx.random.normal((mix_rows, cfg.hc_mult * cfg.hidden_size)) * 0.02
    ).astype(mx.float32)
    hc.base = (mx.random.normal((mix_rows,)) * 0.5).astype(mx.float32)
    hc.scale = mx.array([1.1, 0.9, 1.3], dtype=mx.float32)
    w = (mx.random.normal((cfg.hidden_size,)) * 0.1 + 1.0).astype(mx.float16)
    mx.eval(hc.fn, hc.base, hc.scale, w)

    seen: list[str] = []
    orig_kern = hcm._kern

    def spy_kern(name):
        seen.append(name)
        return orig_kern(name)

    monkeypatch.setattr(hcm, "_kern", spy_kern)
    cap = hcm._HC_FRONT_WIDE_MMA_MAX_ROWS

    # At the cap, front_wide takes the two-term MMA kernel.
    x_at = mx.random.normal((1, cap, cfg.hc_mult, cfg.hidden_size)).astype(mx.float16)
    mx.eval(x_at)
    seen.clear()
    m_at, s_at = hc.front_wide(x_at)
    mx.eval(m_at, s_at)
    assert "_hc_front_wide_mma_kernel" in seen
    assert "_hc_front_wide_kernel" not in seen

    # Past the cap, front_wide falls back to the 32-row f32 kernel and matches reference.
    x_over = mx.random.normal((1, cap + 1, cfg.hc_mult, cfg.hidden_size)).astype(
        mx.float16
    )
    mx.eval(x_over)
    seen.clear()
    m_over, s_over = hc.front_wide(x_over)
    y_ref = x_over.astype(mx.float32).flatten(-2)
    m_ref = y_ref @ hc.fn.T
    s_ref = mx.square(mx.linalg.norm(y_ref, axis=-1, keepdims=True))
    mx.eval(m_over, s_over, m_ref, s_ref)
    assert seen == ["_hc_front_wide_kernel"]
    assert mx.abs(m_over - m_ref).max().item() < 1e-2
    assert mx.abs(s_over - s_ref).max().item() < 1e-1

    # The cap applies to total rows M = B * L, not only L.
    x_batch = mx.random.normal((2, cap // 2 + 1, cfg.hc_mult, cfg.hidden_size)).astype(
        mx.float16
    )
    mx.eval(x_batch)
    seen.clear()
    m_b, s_b = hc.front_wide(x_batch)
    mx.eval(m_b, s_b)
    assert seen == ["_hc_front_wide_kernel"]

    # fused_lag_expand_wide still uses the wide MMA pair past the cap.
    x_sub = mx.random.normal((1, cap + 1, cfg.hidden_size)).astype(mx.float16)
    post_in = mx.ones((1, cap + 1, cfg.hc_mult), dtype=mx.float32)
    comb_in = mx.softmax(
        mx.random.normal((1, cap + 1, cfg.hc_mult, cfg.hc_mult)), axis=-1
    ).astype(mx.float32)
    pre_in = mx.softmax(
        mx.random.normal((1, cap + 1, cfg.hc_mult)), axis=-1
    ).astype(mx.float32)
    mx.eval(x_sub, post_in, comb_in, pre_in)
    seen.clear()
    h_out, outs = hc.fused_lag_expand_wide((x_sub, x_over, post_in, comb_in), w, pre_in)
    mx.eval(h_out, *outs)
    assert "_hc_expand_lag_front_wide_kernel" in seen
    assert "_hc_lag_epi_wide_kernel" in seen
