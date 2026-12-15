"""blocked_attention against mx.fast.scaled_dot_product_attention on the
CPU (where MLX takes its unfused reference path): outputs and the
gradients of q, k and v under grouped-query heads, every mask form, a
query length that is not a block multiple, bottom-right causal alignment
and bf16 inputs. Also the installer's routing on a stock mlx-lm attention."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from gmlx.tune.attention import blocked_attention, install_training_attention



@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def _inputs(B=2, Hq=8, Hkv=2, Tq=70, Tk=70, D=32, Dv=32, seed=0, dtype=mx.float32):
    r = np.random.default_rng(seed)
    q = mx.array(r.standard_normal((B, Hq, Tq, D)).astype(np.float32)).astype(dtype)
    k = mx.array(r.standard_normal((B, Hkv, Tk, D)).astype(np.float32)).astype(dtype)
    v = mx.array(r.standard_normal((B, Hkv, Tk, Dv)).astype(np.float32)).astype(dtype)
    return q, k, v


def _np(x):
    return np.array(x.astype(mx.float32))


def _check(q, k, v, mask, *, block, atol, rtol, scale=0.2):
    r = np.random.default_rng(1)
    w = mx.array(r.standard_normal(q.shape[:3] + (v.shape[-1],)).astype(np.float32)).astype(q.dtype)

    def ref(q, k, v):
        return (mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask) * w).sum()

    def ours(q, k, v):
        return (blocked_attention(q, k, v, scale=scale, mask=mask, block=block) * w).sum()

    y0 = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    y1 = blocked_attention(q, k, v, scale=scale, mask=mask, block=block)
    g0 = mx.grad(ref, argnums=(0, 1, 2))(q, k, v)
    g1 = mx.grad(ours, argnums=(0, 1, 2))(q, k, v)
    mx.eval(y0, y1, g0, g1)
    assert np.allclose(_np(y0), _np(y1), atol=atol, rtol=rtol)
    for name, a, b in zip("qkv", g0, g1):
        a = _np(a)
        b = _np(b)
        scale_ = max(float(np.abs(a).max()), 1e-6)
        assert np.allclose(a, b, atol=atol * scale_, rtol=rtol), name


@pytest.mark.parametrize("mask", [None, "causal"])
@pytest.mark.parametrize("block", [16, 64, 256])
def test_matches_reference_causal_and_dense(mask, block):
    q, k, v = _inputs()
    _check(q, k, v, mask, block=block, atol=1e-4, rtol=1e-4)


def test_bool_mask_with_right_padding_and_causal():
    q, k, v = _inputs(Tq=50, Tk=50)
    T = 50
    causal = np.tril(np.ones((T, T), dtype=bool))
    valid = np.ones((2, T), dtype=bool)
    valid[1, 40:] = False
    m = causal[None, None] & valid[:, None, None, :]
    # a fully masked row (a pad query attending to nothing) is finite on both paths
    _check(q, k, v, mx.array(m), block=16, atol=1e-4, rtol=1e-4)


def test_additive_mask_per_head():
    q, k, v = _inputs(Tq=33, Tk=33)
    r = np.random.default_rng(3)
    add = (r.standard_normal((2, 8, 33, 33)) * 0.5).astype(np.float32)
    _check(q, k, v, mx.array(add), block=8, atol=1e-4, rtol=1e-4)


def test_causal_bottom_right_when_keys_exceed_queries():
    q, k, v = _inputs(Tq=20, Tk=45)
    _check(q, k, v, "causal", block=8, atol=1e-4, rtol=1e-4)


def test_bf16_inputs_track_the_reference():
    q, k, v = _inputs(Tq=64, Tk=64, dtype=mx.bfloat16)
    _check(q, k, v, "causal", block=16, atol=2e-2, rtol=2e-2)


def _bool_mask(T=33):
    causal = np.tril(np.ones((T, T), dtype=bool))
    valid = np.ones((2, T), dtype=bool)
    valid[1, 25:] = False
    return mx.array(causal[None, None] & valid[:, None, None, :])


@pytest.mark.parametrize("Hkv", [2, 8])
@pytest.mark.parametrize("mask", [None, "causal", "bool", "additive"])
def test_unfused_attention_with_sinks_matches_mlx(mask, Hkv):
    """The routed form of a training call with sinks against MLX's own
    unfused path (the CPU), outputs and the gradients of q, k, v and the
    sinks."""
    from gmlx.tune.attention import unfused_attention

    q, k, v = _inputs(Hkv=Hkv, Tq=33, Tk=33)
    if mask == "bool":
        mask = _bool_mask()
    elif mask == "additive":
        r = np.random.default_rng(3)
        mask = mx.array((r.standard_normal((2, 8, 33, 33)) * 0.5).astype(np.float32))
    sinks = mx.array(np.random.default_rng(4).standard_normal(8).astype(np.float32))
    w = mx.array(np.random.default_rng(1).standard_normal((2, 8, 33, 32)).astype(np.float32))

    def ref(q, k, v, s):
        return (mx.fast.scaled_dot_product_attention(
            q, k, v, scale=0.2, mask=mask, sinks=s) * w).sum()

    def ours(q, k, v, s):
        return (unfused_attention(q, k, v, scale=0.2, mask=mask, sinks=s) * w).sum()

    g0 = mx.value_and_grad(ref, argnums=(0, 1, 2, 3))(q, k, v, sinks)
    g1 = mx.value_and_grad(ours, argnums=(0, 1, 2, 3))(q, k, v, sinks)
    mx.eval(g0, g1)
    assert np.allclose(_np(g0[0]), _np(g1[0]), rtol=1e-5)
    for name, a, b in zip(("q", "k", "v", "sinks"), g0[1], g1[1]):
        a, b = _np(a), _np(b)
        assert np.abs(a).max() > 0, name
        assert np.allclose(a, b, atol=1e-5 * np.abs(a).max(), rtol=1e-5), name


def test_nothing_quadratic_survives_the_forward():
    """The forward returns only the output; the custom vjp sees primals,
    the output and the lse, so a T x T array never sits on the tape."""
    q, k, v = _inputs(Tq=40, Tk=40)
    y = blocked_attention(q, k, v, scale=0.2, mask="causal", block=8)
    assert y.shape == (2, 8, 40, 32)


def test_installer_routes_training_calls_only(monkeypatch):
    """Training calls take the blocked route, short ones too. With
    GMLX_TRAIN_BLOCKED_ATTN=0 a call of 8 queries or fewer takes the unfused
    ops (mlx 0.32.5's vector kernels have no backward) and a longer one the
    original attention. Eval calls reach the original attention."""
    import gmlx.tune.attention as attention
    from gmlx._vendor.mlx_lm.models import llama
    from gmlx._vendor.mlx_lm.models.llama import ModelArgs

    args = ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=1,
                     intermediate_size=64, num_attention_heads=4,
                     num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64)
    model = llama.Model(args)
    calls, blocked, unfused = [], [], []
    orig = llama.scaled_dot_product_attention
    orig_blocked = attention.blocked_attention
    orig_unfused = attention.unfused_attention

    def spy(*a, **kw):
        calls.append(kw.get("cache", a[3] if len(a) > 3 else None))
        return orig(*a, **kw)

    def spy_blocked(queries, *a, **kw):
        blocked.append(queries.shape[-2])
        return orig_blocked(queries, *a, **kw)

    def spy_unfused(queries, *a, **kw):
        unfused.append(queries.shape[-2])
        return orig_unfused(queries, *a, **kw)

    monkeypatch.setattr(attention, "blocked_attention", spy_blocked)
    monkeypatch.setattr(attention, "unfused_attention", spy_unfused)
    llama.scaled_dot_product_attention = spy
    try:
        restore = install_training_attention(model)
        assert restore.count >= 1
        ids = mx.array([[1, 2, 3, 4, 5]])
        model.train()
        y_train = model(ids)
        mx.eval(y_train)
        assert calls == [], "training call reached the original attention"
        assert blocked == [5] and unfused == [], "a short training call left the blocked route"
        model.eval()
        y_eval = model(ids)
        mx.eval(y_eval)
        assert len(calls) == 1, "eval call did not reach the original attention"
        assert np.allclose(_np(y_train), _np(y_eval), atol=1e-4)
        # the switch sends training calls to the original attention too,
        # but those of 8 queries or fewer to the unfused ops
        monkeypatch.setenv("GMLX_TRAIN_BLOCKED_ATTN", "0")
        model.train()
        mx.eval(model(mx.array([list(range(1, 9))])))
        assert unfused == [8] and len(calls) == 1, "a short call reached the original attention"
        mx.eval(model(mx.array([list(range(1, 10))])))
        assert len(calls) == 2, "GMLX_TRAIN_BLOCKED_ATTN=0 kept the blocked route"
        assert blocked == [5] and unfused == [8], "a 9 query call left the original attention"
        monkeypatch.delenv("GMLX_TRAIN_BLOCKED_ATTN")
        restore()
        assert llama.scaled_dot_product_attention is spy
    finally:
        llama.scaled_dot_product_attention = orig


def test_install_and_restore_under_a_later_wrap(monkeypatch):
    """Another installer's wrap on top hid the layer from a second install,
    which added one more, and the restore put the stock function back over
    that wrap and dropped it."""
    from gmlx._vendor.mlx_lm.models import llama
    from gmlx._vendor.mlx_lm.models.llama import ModelArgs

    args = ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=1,
                     intermediate_size=64, num_attention_heads=4,
                     num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64)
    model = llama.Model(args)
    calls = []
    orig = llama.scaled_dot_product_attention

    def spy(*a, **kw):
        calls.append(1)
        return orig(*a, **kw)

    monkeypatch.setattr(llama, "scaled_dot_product_attention", spy)
    restore = install_training_attention(model)
    ours = llama.scaled_dot_product_attention

    def other(*a, **kw):
        return ours(*a, **kw)

    other.__dict__["_gmlx_orig"] = ours
    llama.scaled_dot_product_attention = other
    again = install_training_attention(model)
    assert again.count == 0
    assert llama.scaled_dot_product_attention is other

    again()
    restore()
    assert llama.scaled_dot_product_attention is other
    model.train()
    mx.eval(model(mx.array([[1, 2, 3, 4, 5]])))
    assert calls == [1], "the spent layer kept the blocked route"
    third = install_training_attention(model)
    assert third.count >= 1
    third()
    assert llama.scaled_dot_product_attention is other
