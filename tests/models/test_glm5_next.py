#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""GLM-5.3-Flash vendored model: forward smoke, KDA layer parity vs a naive
reference, MLA absorbed/naive equivalence, pooled-indexer selection and mask
invariants, MoE selection, and the synth -> ModelArgs round-trip.

All tests run on tiny dims with random weights - no GGUF, no download. The
numeric references are self-contained (naive python loops implementing the
llama.cpp PR-27754 glm5next semantics), so a behavior drift in the vendored
module fails here before any conversion-level parity run.
"""

from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx

import gmlx.models.glm5_next.model as glm5_model
from gmlx.models.deepseek_v4.cache import DS4PoolingCache
from gmlx.models.glm5_next.model import (
    Glm5NextIndexer,
    Glm5NextMLAAttention,
    Model,
    ModelArgs,
    _limited_swiglu,
)


def _tiny_args(**over) -> ModelArgs:
    kw = dict(
        model_type="glm5_next",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=96,
        rms_norm_eps=1e-5,
        layer_types=["linear_attention", "full_attention",
                     "linear_attention", "full_attention"],
        kda_head_dim=16,
        ssm_conv_kernel=4,
        kda_gate_lower_bound=-5.0,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=0,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=8,
        index_kpool=4,
        index_knorm_eps=1e-6,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        n_shared_experts=1,
        first_k_dense_replace=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        swiglu_limit=10.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
    )
    kw.update(over)
    return ModelArgs(**kw)


def _random_model(args: ModelArgs, seed: int = 0) -> Model:
    mx.random.seed(seed)
    model = Model(args)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, mx.random.normal(v.shape) * 0.05)
              for k, v in tree_flatten(model.parameters())]
    model.update(tree_unflatten(params))
    # a_folded must stay negative (-exp(A_log)); rebuild it explicitly.
    for layer in model.layers:
        if layer.is_linear:
            layer.self_attn.a_folded = -mx.random.uniform(
                low=1.0, high=4.0, shape=(args.num_attention_heads,))
    mx.eval(model.parameters())
    return model


# n_select = index_topk + kpool - 1 = 11 for the tiny args: prompts of
# length <= 11 are exactly dense; longer ones engage sparse selection.
_N_SELECT = 11


def test_forward_smoke_and_cache_shapes():
    args = _tiny_args()
    model = _random_model(args)
    out = model(mx.array([[1, 2, 3, 4, 5]]))
    mx.eval(out)
    assert out.shape == (1, 5, args.vocab_size)
    assert bool(mx.isfinite(out).all())

    caches = model.make_cache()
    out = model(mx.array([[1, 2, 3, 4, 5]]), cache=caches)
    mx.eval(out)
    d_inner = args.num_attention_heads * args.kda_head_dim
    for layer, c in zip(model.layers, caches):
        if layer.is_linear:
            # slots 0..2 = per-branch conv tails, 3 = fp32 recurrent state.
            for slot in range(3):
                assert c[slot].shape == (1, args.ssm_conv_kernel - 1, d_inner)
            assert c[3].shape == (1, args.num_attention_heads,
                                  args.kda_head_dim, args.kda_head_dim)
            assert c[3].dtype == mx.float32
        else:
            assert c[0].offset == 5
            pool = c[1]
            assert isinstance(pool, DS4PoolingCache)
            assert pool.lookback is False
            assert pool.quantizable is False
            assert pool._plen == 1 and pool.remainder == 1  # 5 = 4 + 1


def test_pool_bookkeeping_and_make_mask_convention():
    # make_mask pins the +1 pool-visibility form: query at absolute position
    # q sees pool p iff p < (q + 1) // ratio - the query's own just-completed
    # pool included at q % 4 == 3 (llama.cpp PR-27754 pool_visible).
    pool = DS4PoolingCache(4, lookback=False)
    k = mx.random.normal((1, 10, 8))
    g = mx.random.normal((1, 10, 8))
    rk, rg, _ = pool.accumulate_windows(k, g, 0)
    assert rk.shape[1] == 8 and pool.remainder == 2  # disjoint: exact windows
    pool.update_and_fetch(mx.random.normal((1, 2, 8)))
    assert pool._plen == 2

    m = np.array(pool.make_mask(L=8, offset=2))
    for j in range(8):
        q = 2 + j
        for p in range(2):
            assert m[j, p] == (p < (q + 1) // 4), (j, p)


def test_prefill_matches_stepwise_decode():
    # T tokens in one forward == the same T tokens fed one at a time, kept
    # below the sparse threshold so both runs are exactly dense (sparse
    # selection tie-breaks are covered by the dedicated tests below).
    args = _tiny_args()
    model = _random_model(args)
    toks = [3, 9, 27, 40, 11, 5, 33, 60, 2, 17]

    full = model(mx.array([toks]), cache=model.make_cache())
    step_cache = model.make_cache()
    steps = [model(mx.array([[t]]), cache=step_cache) for t in toks]
    mx.eval(full, steps)

    last_full = np.array(full[0, -1], dtype=np.float32)
    last_step = np.array(steps[-1][0, 0], dtype=np.float32)
    np.testing.assert_allclose(last_step, last_full, rtol=2e-2, atol=2e-2)
    for t, s in enumerate(steps):
        a = np.array(full[0, t], dtype=np.float32).argmax()
        b = np.array(s[0, 0], dtype=np.float32).argmax()
        assert a == b, f"argmax diverged at position {t}"


def test_batched_matches_single():
    args = _tiny_args()
    model = _random_model(args)
    toks = [3, 9, 27, 40]
    single = model(mx.array([toks]), cache=model.make_cache())
    batched = model(mx.array([toks, toks]), cache=model.make_cache())
    mx.eval(single, batched)
    for b in range(2):
        np.testing.assert_allclose(
            np.array(batched[b, -1], dtype=np.float32),
            np.array(single[0, -1], dtype=np.float32),
            rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("short", [5, 19])
def test_a_batched_request_decodes_as_it_does_alone(monkeypatch, short):
    # A decode batch ran dense attention, so a row past n_select tokens
    # attended pools its selection leaves out alone, and its load warning
    # said exact to 2051 tokens whatever the config's top-k. Each row now
    # selects its own pools: one below n_select beside one past it, and
    # two past it.
    # On the GPU the weights take the loader's types, where a batch's
    # float32 router and indexer head weights ran as one TF32 GEMM over
    # the rows and a row alone as a float32 GEMV.
    from helpers import batched_gap, production_dtypes

    from gmlx.models.vlm_text_only import TextOnlyModel

    lm = TextOnlyModel(
        production_dtypes(_random_model(_tiny_args()))).language_model
    a = [(7 * i + 3) % 61 + 3 for i in range(30)]
    b = [(5 * i + 11) % 61 + 3 for i in range(short)]
    gaps, widest = batched_gap(monkeypatch, lm, [a, b], 8)
    assert widest == 2
    assert max(gaps) < 1e-4, gaps


def test_fused_hc_cycle_decode_matches_pair(monkeypatch):
    """Decode on the one-dispatch hyper-connection cycle gives the same
    logits, bit for bit, as the two-kernel pair at GLM-5.3-Flash's hidden
    size. An M5 Ultra decoded garbage on the fused cycle (issue #187)."""
    import gmlx.models.deepseek_v4.hyper_connection as hcm

    if not hcm._KQ_HC_CYCLE:
        pytest.skip("mlx-kquant hc_front_expand_collapse unavailable here")
    args = _tiny_args(hidden_size=4096, vocab_size=256)
    model = _random_model(args, seed=5)
    from mlx.utils import tree_flatten, tree_unflatten
    keep = model.cast_predicate
    model.update(tree_unflatten([
        (k, v.astype(mx.bfloat16) if keep(k) else v)
        for k, v in tree_flatten(model.parameters())]))
    model.eval()
    probe = mx.zeros((1, 1, args.hc_mult, args.hidden_size), mx.bfloat16)
    if not model.layers[0].attn_hc.m1_fused_ok(probe):
        pytest.skip("fused hyper-connection front unavailable here")

    calls = []
    fused_op = hcm._kq.hc_front_expand_collapse

    def spy(*a, **k):
        calls.append(1)
        return fused_op(*a, **k)

    monkeypatch.setattr(hcm._kq, "hc_front_expand_collapse", spy)
    toks = [3, 9, 27, 40, 11, 5, 33, 60, 2, 17, 44, 8, 21, 50, 1, 30]

    def decode(flag):
        monkeypatch.setenv("GMLX_HC_FUSED_CYCLE", flag)
        cache = model.make_cache()
        out = [model(mx.array([[t]]), cache=cache) for t in toks]
        mx.eval(out)
        return out

    pair = decode("0")
    assert not calls
    fused = decode("1")
    assert calls
    for t, (f, p) in enumerate(zip(fused, pair)):
        assert mx.array_equal(f, p), f"logits differ at step {t}"


def _np_rms(x, eps):
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)


@pytest.mark.parametrize("width", [1, 2, 3])
def test_kda_chained_fused_step_matches_op_chain(monkeypatch, width):
    """A cached step of `width` tokens through the chained fused kernels
    (GMLX_GLM5_KDA_FUSED_MAX_T) matches the eager op chain: the layer
    output, the conv tails and the recurrent state."""
    args = _tiny_args()
    model = _random_model(args, seed=7)
    attn = model.layers[0].self_attn
    mx.random.seed(21)
    prompt = mx.random.normal((1, 5, args.hidden_size)) * 0.5
    step = mx.random.normal((1, width, args.hidden_size)) * 0.5

    def run(max_t):
        monkeypatch.setattr(glm5_model, "_KDA_FUSED_MAX_T", max_t)
        cache = glm5_model.ArraysCache(size=4)
        attn(prompt, cache=cache)
        y = attn(step, cache=cache)
        mx.eval(y, *[cache[i] for i in range(4)])
        return y, [cache[i] for i in range(4)]

    y_ref, st_ref = run(0)
    y_fused, st_fused = run(8)
    assert float(mx.abs(y_fused - y_ref).max()) < 2e-2
    for a, b in zip(st_fused, st_ref):
        assert a.shape == b.shape
        assert float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()) < 2e-2


@pytest.mark.skipif(
    not glm5_model._kda_chunk_op(),
    reason="mlx-kquant kda_chunk needs tensor-op (NAX) hardware")
@pytest.mark.parametrize("length", [32, 40])
def test_kda_chunk_prefill_matches_sequential_kernel(monkeypatch, length):
    """A prefill of `length` tokens through mlx-kquant's chunked delta-rule
    kernel (GMLX_GLM5_KDA_CHUNK) matches the token-sequential kernel: the
    layer output, the conv tails and the recurrent state, for a
    chunk-aligned and a ragged length."""
    args = _tiny_args(kda_head_dim=128)
    model = _random_model(args, seed=7)
    model.set_dtype(mx.bfloat16)
    model.eval()
    attn = model.layers[0].self_attn
    mx.random.seed(21 + length)
    x = (mx.random.normal((1, length, args.hidden_size)) * 0.5).astype(
        mx.bfloat16)

    def run(on):
        monkeypatch.setattr(glm5_model, "_KDA_CHUNK", on)
        cache = glm5_model.ArraysCache(size=4)
        y = attn(x, cache=cache)
        mx.eval(y, *[cache[i] for i in range(4)])
        return y.astype(mx.float32), [cache[i].astype(mx.float32)
                                      for i in range(4)]

    y_ref, st_ref = run(False)
    y_chunk, st_chunk = run(True)

    def rel(a, b):
        return float(mx.linalg.norm(a - b) / (mx.linalg.norm(b) + 1e-9))

    assert rel(y_chunk, y_ref) < 1e-2
    for a, b in zip(st_chunk, st_ref):
        assert a.shape == b.shape
        assert rel(a, b) < 1e-2


@pytest.mark.skipif(
    not glm5_model._kda_conv_op(),
    reason="mlx-kquant build without kda_conv")
@pytest.mark.parametrize("length", [1, 2, 40])
@pytest.mark.parametrize("chunk", [False, True])
def test_kda_conv_prefill_matches_eager_chain(monkeypatch, length, chunk):
    """A step of `length` tokens through mlx-kquant's fused short conv
    (GMLX_GLM5_KDA_CONV), and with the chunk route the in-kernel decay and
    fused output gate, matches the eager chain: the layer output, the conv
    tails and the recurrent state, for a step shorter than the carried
    rows, one equal to them and a long one, each continued from a warm
    cache."""
    args = _tiny_args(kda_head_dim=128)
    model = _random_model(args, seed=7)
    model.set_dtype(mx.bfloat16)
    model.eval()
    attn = model.layers[0].self_attn
    mx.random.seed(31 + length)
    x0 = (mx.random.normal((1, 5, args.hidden_size)) * 0.5).astype(mx.bfloat16)
    x = (mx.random.normal((1, length, args.hidden_size)) * 0.5).astype(
        mx.bfloat16)

    if chunk and not glm5_model._kda_chunk_op():
        pytest.skip("mlx-kquant kda_chunk needs tensor-op (NAX) hardware")

    def run(on):
        # With the chunk route on, the fused arm also takes the in-kernel
        # decay (kda_chunk_gated) and the fused output gate.
        monkeypatch.setattr(glm5_model, "_KDA_CONV", on)
        monkeypatch.setattr(glm5_model, "_KDA_CHUNK", chunk)
        cache = glm5_model.ArraysCache(size=4)
        attn(x0, cache=cache)
        y = attn(x, cache=cache)
        mx.eval(y, *[cache[i] for i in range(4)])
        return y.astype(mx.float32), [cache[i].astype(mx.float32)
                                      for i in range(4)]

    y_ref, st_ref = run(False)
    y_fused, st_fused = run(True)

    def rel(a, b):
        return float(mx.linalg.norm(a - b) / (mx.linalg.norm(b) + 1e-9))

    assert rel(y_fused, y_ref) < 1e-2
    for a, b in zip(st_fused, st_ref):
        assert a.shape == b.shape
        assert rel(a, b) < 1e-2


def test_kda_layer_matches_naive_reference():
    # End-to-end KDA layer vs a step-loop reference implementing the
    # llama.cpp semantics: causal depthwise conv then silu, l2-normalized
    # q/k with the scale folded (q carries 1/sqrt(d) twice), decay
    # exp(lb * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))) per key
    # channel, delta-rule state update, then rmsnorm * sigmoid(low-rank
    # gate) and o_proj.
    args = _tiny_args()
    model = _random_model(args, seed=7)
    attn = model.layers[0].self_attn
    H, D = args.num_attention_heads, args.kda_head_dim
    T = 6
    mx.random.seed(11)
    x = mx.random.normal((1, T, args.hidden_size)) * 0.5
    got = np.array(attn(x), dtype=np.float32)[0]

    xn = np.array(x, dtype=np.float64)[0]

    def lin(w):
        return np.array(w, dtype=np.float64)

    def conv_silu(y, conv_w):
        w = np.array(conv_w, dtype=np.float64)[:, :, 0]  # (C, K)
        K = w.shape[1]
        pad = np.concatenate([np.zeros((K - 1, y.shape[1])), y], axis=0)
        out = np.stack(
            [sum(w[:, j] * pad[t + j] for j in range(K)) for t in range(len(y))])
        return out / (1.0 + np.exp(-out))

    q = conv_silu(xn @ lin(attn.q_proj.weight).T, attn.q_conv.conv.weight)
    k = conv_silu(xn @ lin(attn.k_proj.weight).T, attn.k_conv.conv.weight)
    v = conv_silu(xn @ lin(attn.v_proj.weight).T, attn.v_conv.conv.weight)
    q = q.reshape(T, H, D)
    k = k.reshape(T, H, D)
    v = v.reshape(T, H, D)
    scale = D ** -0.5
    q = (scale ** 2) * _np_rms(q, 1e-6)
    k = scale * _np_rms(k, 1e-6)

    a_raw = (xn @ lin(attn.f_a_proj.weight).T @ lin(attn.f_b_proj.weight).T
             ).reshape(T, H, D)
    dt = np.array(attn.dt_bias, dtype=np.float64).reshape(H, D)
    a_exp = -np.array(attn.a_folded, dtype=np.float64)  # exp(A_log)
    g = np.exp(-5.0 / (1.0 + np.exp(-a_exp[:, None] * (a_raw + dt))))
    beta = 1.0 / (1.0 + np.exp(-(xn @ lin(attn.b_proj.weight).T)))

    y = np.zeros((T, H, D))
    S = np.zeros((H, D, D))  # [head, key channel, value channel]
    for t in range(T):
        for h in range(H):
            S[h] *= g[t, h][:, None]
            kv = (k[t, h][:, None] * S[h]).sum(0)
            delta = (v[t, h] - kv) * beta[t, h]
            S[h] += k[t, h][:, None] * delta[None, :]
            y[t, h] = (q[t, h][:, None] * S[h]).sum(0)

    onw = np.array(attn.o_norm.weight, dtype=np.float64)
    gate = (xn @ lin(attn.g_a_proj.weight).T @ lin(attn.g_b_proj.weight).T
            ).reshape(T, H, D)
    out = _np_rms(y, args.rms_norm_eps) * onw * (1.0 / (1.0 + np.exp(-gate)))
    ref = out.reshape(T, -1) @ lin(attn.o_proj.weight).T

    np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3)


def test_mla_absorbed_matches_naive_prefill(monkeypatch):
    # The absorbed form (embed_q -> MQA over the latent -> unembed_out) and
    # the naive expansion are the same function up to rounding order.
    args = _tiny_args()
    model = _random_model(args, seed=3)
    attn = model.layers[1].self_attn
    mx.random.seed(4)
    x = mx.random.normal((1, 7, args.hidden_size)) * 0.5
    mask = mx.tril(mx.ones((7, 7), dtype=mx.bool_))

    monkeypatch.setattr(glm5_model, "_ABSORBED_MAX_L", 0)
    naive = np.array(attn(x, mask=mask), dtype=np.float32)
    monkeypatch.setattr(glm5_model, "_ABSORBED_PREFILL", True)
    absorbed = np.array(attn(x, mask=mask), dtype=np.float32)
    np.testing.assert_allclose(absorbed, naive, rtol=2e-3, atol=2e-3)


def test_mla_small_l_step_takes_absorbed_form(monkeypatch):
    # An MTP verify is a 2..8 token forward on a warm cache. Under
    # _ABSORBED_MAX_L it takes the absorbed MQA form (decode's route)
    # instead of expanding the latent to per-head K/V over every key;
    # both give the same logits up to rounding order.
    args = _tiny_args()
    model = _random_model(args, seed=5)
    prompt = [3, 9, 27, 40, 11, 5, 33, 60, 2, 17, 8, 21, 14, 6, 30, 1,
              19, 42, 7, 12]
    verify = [22, 35, 4]

    def run(max_l):
        monkeypatch.setattr(glm5_model, "_ABSORBED_MAX_L", max_l)
        cache = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=cache))
        out = model(mx.array([verify]), cache=cache)
        mx.eval(out)
        return np.array(out[0], dtype=np.float32)

    naive = run(0)
    absorbed = run(16)
    np.testing.assert_allclose(absorbed, naive, rtol=2e-2, atol=2e-2)


def test_indexer_dense_bypass_thresholds():
    # Selection must bind only above n_select total keys (and once enough
    # pools exist); below, it returns None and the dense path runs.
    args = _tiny_args()
    mx.random.seed(9)
    idx = Glm5NextIndexer(args)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, mx.random.normal(v.shape) * 0.1)
              for k, v in tree_flatten(idx.parameters())]
    idx.update(tree_unflatten(params))

    x = mx.random.normal((1, 20, args.hidden_size))
    qr = mx.random.normal((1, 20, args.q_lora_rank))
    pool = DS4PoolingCache(4, lookback=False)
    assert idx(x[:, :11], qr[:, :11], pool, 0, 11) is None  # at threshold
    pool2 = DS4PoolingCache(4, lookback=False)
    sel = idx(x, qr, pool2, 0, 20)
    assert sel is not None and sel.shape == (1, 20, idx.select_k)


def test_indexer_selection_matches_naive_reference():
    # Pooled scoring reference: per-channel softmax over slots with the ape
    # table, relu between the per-head dot and the (sign-free, 1/sqrt(h*d)-
    # scaled) head weighting, validity p < (q+1)//4, top-k over POOLS.
    args = _tiny_args()
    mx.random.seed(13)
    idx = Glm5NextIndexer(args)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, mx.random.normal(v.shape) * 0.2)
              for k, v in tree_flatten(idx.parameters())]
    idx.update(tree_unflatten(params))
    mx.eval(idx.parameters())

    T = 20
    x = mx.random.normal((1, T, args.hidden_size)) * 0.5
    qr = mx.random.normal((1, T, args.q_lora_rank)) * 0.5
    pool = DS4PoolingCache(4, lookback=False)
    sel = np.array(idx(x, qr, pool, 0, T))[0]  # [T, select_k]

    xn = np.array(x, dtype=np.float64)[0]
    qn = np.array(qr, dtype=np.float64)[0]
    wk = np.array(idx.wk.weight, dtype=np.float64)
    kw = np.array(idx.k_norm.weight, dtype=np.float64)
    kb = np.array(idx.k_norm.bias, dtype=np.float64)
    keys = xn @ wk.T
    keys = ((keys - keys.mean(-1, keepdims=True))
            / np.sqrt(keys.var(-1, keepdims=True) + 1e-6)) * kw + kb
    gates = xn @ np.array(idx.compressor.wgate.weight, dtype=np.float64).T
    ape = np.array(idx.compressor.ape, dtype=np.float64)

    n_pools = T // 4
    pooled = np.zeros((n_pools, args.index_head_dim))
    for p in range(n_pools):
        gw = gates[4 * p:4 * p + 4] + ape          # [slot, channel]
        pw = np.exp(gw - gw.max(0, keepdims=True))
        pw = pw / pw.sum(0, keepdims=True)          # softmax over slots
        pooled[p] = (keys[4 * p:4 * p + 4] * pw).sum(0)

    Hh, Dd = args.index_n_heads, args.index_head_dim
    q = (qn @ np.array(idx.wq_b.weight, dtype=np.float64).T).reshape(T, Hh, Dd)
    w = (xn @ np.array(idx.weights_proj.weight, dtype=np.float64).T
         ) * (Hh * Dd) ** -0.5
    scores = np.maximum(np.einsum("thd,pd->thp", q, pooled), 0.0)
    scores = (scores * w[..., None]).sum(1)          # [T, n_pools]
    for j in range(T):
        scores[j, (j + 1) // 4:] = -np.inf           # validity mask

    for j in range(T):
        order = np.argsort(-scores[j])
        n_valid = (j + 1) // 4
        if n_valid < idx.select_k:
            continue  # spill rows neutralize downstream; order unconstrained
        # Tie robustness: only rows with a clear margin at the cut count.
        cut, nxt = scores[j, order[idx.select_k - 1]], scores[j, order[idx.select_k]]
        if not np.isfinite(nxt) or cut - nxt > 1e-6:
            assert set(sel[j]) == set(order[:idx.select_k]), f"row {j}"
        got_valid = [p for p in sel[j] if p < n_valid]
        assert len(set(got_valid)) == len(got_valid)


def test_sparse_mask_full_selection_equals_causal():
    # With every pool selected the sparse mask must reduce to plain causal:
    # pools + tail partition [0..q] for every query (coverage invariant),
    # swept over all four q % 4 residues via L=8 at offset 4.
    args = _tiny_args()
    attn = Glm5NextMLAAttention(args)
    L, offset = 8, 4
    S = offset + L
    n_pools = S // 4
    sel = mx.broadcast_to(mx.arange(n_pools)[None, None], (1, L, n_pools))
    m = np.array(attn._sparse_mask(sel, offset, L, S))[0]
    for j in range(L):
        q = offset + j
        causal = np.arange(S) <= q
        np.testing.assert_array_equal(m[j], causal, err_msg=f"row {j} (q={q})")


def test_sparse_mask_tail_and_selection_semantics():
    # A single selected pool: visible keys are exactly that pool's members
    # (causally visible ones) plus the incomplete trailing pool.
    args = _tiny_args()
    attn = Glm5NextMLAAttention(args)
    L, offset, S = 4, 8, 12
    sel = mx.ones((1, L, 1), dtype=mx.int32)  # pool 1 = keys 4..7
    m = np.array(attn._sparse_mask(sel, offset, L, S))[0]
    for j in range(L):
        q = offset + j
        tail_start = (q + 1) // 4 * 4
        expect = np.zeros(S, dtype=bool)
        expect[4:8] = True                      # selected pool members
        expect[tail_start:q + 1] = True          # trailing tail
        expect[q + 1:] = False                   # causal
        np.testing.assert_array_equal(m[j], expect, err_msg=f"q={q}")


def test_sparse_decode_gather_matches_masked_path():
    # The decode gather (selected latents + tail rows, no mask) and the
    # masked-SDPA application must agree at every q % 4 residue.
    args = _tiny_args()
    a = _random_model(args, seed=21)
    b = _random_model(args, seed=21)
    for layer in b.model.layers:
        if not layer.is_linear:
            layer.self_attn._decode_gather = False

    toks = [3, 9, 27, 40, 11, 5, 33, 60, 2, 17, 44, 8, 19, 52]  # T=14 > 11
    ca, cb = a.make_cache(), b.make_cache()
    oa = a(mx.array([toks]), cache=ca)
    ob = b(mx.array([toks]), cache=cb)
    mx.eval(oa, ob)
    np.testing.assert_allclose(
        np.array(oa[0, -1], dtype=np.float32),
        np.array(ob[0, -1], dtype=np.float32), rtol=2e-3, atol=2e-3)
    for step, t in enumerate([7, 21, 42, 13, 30, 6]):  # offsets 14..19
        oa = a(mx.array([[t]]), cache=ca)
        ob = b(mx.array([[t]]), cache=cb)
        mx.eval(oa, ob)
        np.testing.assert_allclose(
            np.array(oa[0, 0], dtype=np.float32),
            np.array(ob[0, 0], dtype=np.float32),
            rtol=2e-3, atol=2e-3, err_msg=f"decode step {step}")


@pytest.mark.parametrize("width", [2, 3, 4])
def test_sparse_verify_gather_matches_masked_path(width):
    # An MTP verify forward (2..4 queries on a warm sparse cache) takes
    # the per-query decode gather; it must match the masked application
    # for every query row, across the q % 4 residues the block straddles.
    args = _tiny_args()
    a = _random_model(args, seed=23)
    b = _random_model(args, seed=23)
    for layer in b.model.layers:
        if not layer.is_linear:
            layer.self_attn._decode_gather = False

    toks = [3, 9, 27, 40, 11, 5, 33, 60, 2, 17, 44, 8, 19, 52, 6]  # T=15
    ca, cb = a.make_cache(), b.make_cache()
    mx.eval(a(mx.array([toks]), cache=ca), b(mx.array([toks]), cache=cb))
    verify = [7, 21, 42, 13, 30, 6, 25, 1]
    for start in range(0, 8 - width + 1, width):
        blk = verify[start:start + width]
        oa = a(mx.array([blk]), cache=ca)
        ob = b(mx.array([blk]), cache=cb)
        mx.eval(oa, ob)
        np.testing.assert_allclose(
            np.array(oa[0], dtype=np.float32),
            np.array(ob[0], dtype=np.float32),
            rtol=2e-3, atol=2e-3, err_msg=f"verify block at {start}")


@pytest.mark.parametrize("L,offset,topk", [(1, 63, 32), (2, 17, 32), (3, 70, 32)])
def test_sparse_decode_indexed_matches_gather_loop(L, offset, topk):
    # The index-list route (one sdpa_fa_indexed call over every query's
    # selected latent rows) must match the per-query gather + sdpa loop
    # it replaces, including a spilled block (L=2 at offset 17: fewer
    # visible pools than select_k) and lists of unequal tail length.
    from gmlx._vendor.mlx_lm.models.base import scaled_dot_product_attention

    if glm5_model._indexed_sdpa() is None:
        pytest.skip("mlx-kquant sdpa_fa_indexed unavailable here")
    args = _tiny_args(kv_lora_rank=512, index_topk=topk)
    attn = Glm5NextMLAAttention(args)
    r, S = args.index_kpool, offset + L
    select_k = attn.indexer.select_k
    spill = L > 1 and (offset + 1) // r < select_k
    mx.random.seed(offset)
    q = (mx.random.normal((1, args.num_attention_heads, L, 512)) * 0.3
         ).astype(mx.bfloat16)
    latent = (mx.random.normal((1, 1, S, 512)) * 0.5).astype(mx.bfloat16)
    n_vis = max(1, (offset + L) // r)
    sel = mx.stack([mx.sort(mx.random.permutation(n_vis)[:select_k])
                    if n_vis >= select_k else
                    mx.concatenate([mx.arange(n_vis), mx.zeros(
                        (select_k - n_vis,), dtype=mx.int32)])
                    for _ in range(L)])[None].astype(mx.int32)
    mx.eval(q, latent, sel)
    scale = 512 ** -0.5
    outs = []
    for j in range(L):
        kv_g, gmask = attn._sparse_decode_keys(
            latent, sel[:, j], offset + j, 1, spill=spill)
        outs.append(scaled_dot_product_attention(
            q[:, :, j:j + 1], kv_g, kv_g, cache=None, scale=scale, mask=gmask))
    ref = outs[0] if L == 1 else mx.concatenate(outs, axis=2)
    idx = attn._sparse_decode_index(latent, sel, offset, L, spill)
    got = glm5_model._indexed_sdpa()(q, latent, idx, scale)
    mx.eval(ref, got, idx)
    assert idx.shape[0] == L and idx.dtype == mx.int32
    if spill:
        assert int((idx < 0).sum()) > 0
    rf, gf = ref.astype(mx.float32), got.astype(mx.float32)
    rel = float(mx.linalg.norm(gf - rf) / mx.linalg.norm(rf))
    assert rel < 5e-3, f"indexed vs gather loop rel {rel:.3e}"


def test_streamed_absorbed_attention_matches_sdpa(monkeypatch):
    # The online-softmax key-block accumulation must reproduce plain
    # masked SDPA, including rows whose first blocks are fully masked.
    import mlx.core as _mx

    monkeypatch.setattr(glm5_model, "_STREAM_BLOCK", 8)
    mx.random.seed(17)
    B, H, L, S, D = 1, 4, 6, 29, 16
    q = mx.random.normal((B, H, L, D)) * 0.5
    latent = mx.random.normal((B, 1, S, D)) * 0.5
    mask = _mx.random.uniform(shape=(B, 1, L, S)) > 0.4
    # Guarantee every row attends to something.
    mask = mask | (mx.arange(S) == 0)[None, None, None]

    got = np.array(glm5_model._streamed_absorbed_attention(
        q, latent, mask, 0.25), dtype=np.float32)

    qn = np.array(q, dtype=np.float64) * 0.25
    kn = np.array(latent, dtype=np.float64)[:, 0]
    s = np.einsum("bhld,bsd->bhls", qn, kn)
    s = np.where(np.array(mask), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p = p / p.sum(-1, keepdims=True)
    ref = np.einsum("bhls,bsd->bhld", p, kn)
    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)


def test_streamed_prefill_matches_short_path(monkeypatch):
    # Force the streaming thresholds tiny: a full-model prefill through the
    # streamed branches must match the plain (unstreamed) forward.
    args = _tiny_args()
    model = _random_model(args, seed=31)
    toks = [3, 9, 27, 40, 11, 5, 33, 60, 2, 17, 44, 8, 19, 52, 7, 21]

    base = np.array(model(mx.array([toks]), cache=model.make_cache()),
                    dtype=np.float32)
    monkeypatch.setattr(glm5_model, "_STREAM_MIN_KEYS", 4)
    monkeypatch.setattr(glm5_model, "_STREAM_BLOCK", 8)
    streamed = np.array(model(mx.array([toks]), cache=model.make_cache()),
                        dtype=np.float32)
    np.testing.assert_allclose(streamed, base, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("total", [14, 15, 16, 17, 21])
def test_gathered_sparse_prefill_matches_masked_path(monkeypatch, total):
    # The union-gather sparse application must match both the full-width
    # masked (streamed) application and the plain unstreamed forward, at
    # every prompt-length residue mod kpool, with multi-block and partial
    # query blocks, and at nonzero chunk offsets.
    args = _tiny_args()
    model = _random_model(args, seed=31)
    toks = [int(t) for t in
            np.random.RandomState(3).randint(2, 60, size=total)]
    base = np.array(model(mx.array([toks]), cache=model.make_cache()),
                    dtype=np.float32)

    monkeypatch.setattr(glm5_model, "_STREAM_MIN_KEYS", 4)
    monkeypatch.setattr(glm5_model, "_STREAM_Q", 4)

    def run(split):
        cache = model.make_cache()
        if split:
            model(mx.array([toks[:split]]), cache=cache)
            out = model(mx.array([toks[split:]]), cache=cache)
        else:
            out = model(mx.array([toks]), cache=cache)
        return np.array(out, dtype=np.float32)[0, -1]

    for split in (0, 6, 9):
        monkeypatch.setattr(glm5_model, "_SPARSE_GATHER", True)
        gathered = run(split)
        monkeypatch.setattr(glm5_model, "_SPARSE_GATHER", False)
        masked = run(split)
        np.testing.assert_allclose(
            gathered, masked, rtol=2e-3, atol=2e-3,
            err_msg=f"gather vs masked, split={split}")
        np.testing.assert_allclose(
            gathered, base[0, -1], rtol=5e-3, atol=5e-3,
            err_msg=f"gather vs base, split={split}")


def test_sparse_disable_is_identity_below_threshold(monkeypatch):
    args = _tiny_args()
    model = _random_model(args)
    toks = [3, 9, 27, 40, 11]
    on = np.array(model(mx.array([toks]), cache=model.make_cache()),
                  dtype=np.float32)
    monkeypatch.setattr(glm5_model, "_SPARSE_DISABLE", True)
    off = np.array(model(mx.array([toks]), cache=model.make_cache()),
                   dtype=np.float32)
    np.testing.assert_array_equal(on, off)


def test_limited_swiglu_matches_reference():
    # gate is clamped one-sided (min with limit), up two-sided; silu after.
    g = mx.array([[-20.0, -1.0, 0.0, 5.0, 15.0]])
    u = mx.array([[-20.0, -1.0, 0.5, 5.0, 15.0]])
    got = np.array(_limited_swiglu(g, u, 10.0), dtype=np.float64)
    gn = np.minimum(np.array(g, dtype=np.float64), 10.0)
    un = np.clip(np.array(u, dtype=np.float64), -10.0, 10.0)
    ref = gn / (1.0 + np.exp(-gn)) * un
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_moe_gate_selection_matches_reference():
    # Correction bias steers SELECTION only; weights are the unbiased
    # sigmoid scores of the selected experts, renormalized, then x2.5.
    args = _tiny_args()
    mx.random.seed(5)
    moe = glm5_model.Glm5NextMoE(args)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, mx.random.normal(v.shape) * 0.1)
              for k, v in tree_flatten(moe.parameters())]
    moe.update(tree_unflatten(params))
    bias = mx.array([10.0, 0.0, 0.0, 0.0])   # force expert 0 into the top-k
    moe.gate.e_score_correction_bias = bias
    mx.eval(moe.parameters())

    x = mx.random.normal((1, 3, args.hidden_size)) * 0.5
    inds, weights = moe.gate(x)
    inds_n = np.array(inds)
    w_n = np.array(weights, dtype=np.float64)

    logits = (np.array(x, dtype=np.float64)
              @ np.array(moe.gate.weight, dtype=np.float64).T)
    scores = 1.0 / (1.0 + np.exp(-logits))
    biased = scores + np.array(bias, dtype=np.float64)
    ref_inds = np.argsort(-biased, axis=-1)[..., :2]
    assert (inds_n == 0).any(), "bias must pull expert 0 into selection"
    assert (np.sort(inds_n, -1) == np.sort(ref_inds, -1)).all()
    picked = np.take_along_axis(scores, ref_inds, axis=-1)
    ref_w = picked / picked.sum(-1, keepdims=True) * 2.5
    # M5 f32 GEMM runs at TF32 precision by default (~1e-4 here); a real
    # renorm or bias-in-weights bug is O(1).
    np.testing.assert_allclose(np.sort(w_n, -1), np.sort(ref_w, -1),
                               rtol=2e-3, atol=1e-3)

    out = moe(x)
    mx.eval(out)
    assert out.shape == x.shape and bool(mx.isfinite(out).all())


def test_synth_config_instantiates_model():
    # The _synth_glm5next output must build this module 1:1 via ModelArgs
    # (the same path loader.build_model takes after ensure_registered).
    from gmlx.load.config_synth import synthesize_config
    from test_config_synth import _GLM5NEXT_SHAPES, _glm5next_meta

    glm5_model.ensure_registered()
    c = synthesize_config(_glm5next_meta(), tensor_shapes=_GLM5NEXT_SHAPES)
    args = ModelArgs.from_dict(c)
    assert args.layer_types == ["linear_attention", "full_attention",
                                "linear_attention", "full_attention"]
    model = Model(args)
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == c["vocab_size"]
    # KDA layer 0 dense (first_k_dense_replace=1); MLA layer 1 MoE + indexer.
    assert hasattr(model.layers[0].mlp, "gate_proj")
    assert hasattr(model.layers[1].mlp, "switch_mlp")
    assert hasattr(model.layers[1].self_attn, "indexer")
    assert hasattr(model.layers[1].self_attn, "embed_q")
    assert model.layers[1].self_attn.scale == pytest.approx(16 ** -0.5)


def test_nope_and_softmax_configs_rejected():
    with pytest.raises(ValueError, match="nope-only"):
        _tiny_args(qk_rope_head_dim=8)
    with pytest.raises(ValueError, match="sigmoid"):
        _tiny_args(scoring_func="softmax")


def test_cast_predicate_pins_fp32_params():
    args = _tiny_args()
    model = Model(args)
    pred = model.cast_predicate
    for path in ("model.layers.1.mlp.gate.e_score_correction_bias",
                 "model.layers.0.self_attn.a_folded",
                 "model.layers.0.self_attn.dt_bias",
                 "model.layers.1.attn_hc.fn",
                 "model.layers.1.ffn_hc.scale",
                 "model.layers.1.mlp.gate.weight",
                 "model.layers.1.self_attn.indexer.weights_proj.weight",
                 "model.layers.1.self_attn.indexer.compressor.ape"):
        assert pred(path) is False, path
    assert pred("model.layers.0.self_attn.q_proj.weight") is True

    qpred = model.quant_predicate
    assert qpred("model.layers.1.self_attn.indexer.weights_proj", None) is False
    assert qpred("model.layers.1.self_attn.indexer.wq_b", None) == {
        "group_size": 64, "bits": 8}
    assert qpred("model.layers.1.self_attn.indexer.compressor.wgate",
                 None) == {"group_size": 64, "bits": 8}
    assert qpred("model.layers.0.self_attn.q_proj", None) is True


@pytest.mark.parametrize("arch", ["glm5-next", "glm5next"])
def test_remap_covers_every_wire_tensor_onto_real_params(arch):
    # Enumerate every GGUF name the converter emits for the tiny config and
    # assert each one remaps onto an actual parameter path of the built
    # model, under the llama.cpp arch name and the earlier PR-27754 one.
    # Catches typos in both directions.
    from mlx.utils import tree_flatten

    from gmlx.load.remap import RemapDecision, parse_gguf_name

    args = _tiny_args()
    model = Model(args)
    params = {name for name, _ in tree_flatten(model.parameters())}

    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for i, lt in enumerate(args.layer_types):
        names += [f"blk.{i}.attn_norm.weight", f"blk.{i}.ffn_norm.weight",
                  f"blk.{i}.attn_output.weight"]
        names += [f"blk.{i}.{t}.weight" for t in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
            "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale")]
        if lt == "linear_attention":
            names += [f"blk.{i}.{t}" for t in (
                "attn_q.weight", "attn_k.weight", "attn_v.weight",
                "ssm_conv1d_q.weight", "ssm_conv1d_k.weight",
                "ssm_conv1d_v.weight", "ssm_f_a.weight", "ssm_f_b.weight",
                "ssm_beta.weight", "ssm_a", "ssm_dt.bias",
                "ssm_g_a.weight", "ssm_g_b.weight", "ssm_norm.weight")]
        else:
            names += [f"blk.{i}.{t}" for t in (
                "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
                "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
                "attn_k_b.weight", "attn_v_b.weight",
                "indexer.attn_q_b.weight", "indexer.attn_k.weight",
                "indexer.k_norm.weight", "indexer.k_norm.bias",
                "indexer.proj.weight", "indexer_compressor_ape.weight",
                "indexer_compressor_gate.weight")]
        if i < args.first_k_dense_replace:
            names += [f"blk.{i}.ffn_{t}.weight"
                      for t in ("gate", "up", "down")]
        else:
            names += [f"blk.{i}.{t}" for t in (
                "ffn_gate_inp.weight", "exp_probs_b.bias",
                "ffn_gate_exps.weight", "ffn_up_exps.weight",
                "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight", "ffn_down_shexp.weight")]

    for name in names:
        dec = parse_gguf_name(arch, name)
        assert dec.kind == RemapDecision.KIND_MAP, (name, dec.reason)
        assert dec.hf_name in params, (name, dec.hf_name)

    # The MTP tail block: standard tensors map one past the trunk (sanitize
    # drops them; the drafter loads them separately); nextn extras skip.
    n = args.num_hidden_layers
    dec = parse_gguf_name(arch, f"blk.{n}.attn_q_a.weight")
    assert dec.kind == RemapDecision.KIND_MAP
    assert dec.hf_name.startswith(f"model.layers.{n}.")
    for t in ("nextn.eh_proj.weight", "nextn.enorm.weight",
              "nextn.hnorm.weight", "nextn.shared_head_norm.weight"):
        dec = parse_gguf_name(arch, f"blk.{n}.{t}")
        assert dec.kind == RemapDecision.KIND_SKIP, (t, dec.kind)


def test_dequantized_fetch_strided_cache_slices():
    # _dequantized must hold the round trip on strided cache slices.
    class _QCache:
        group_size, bits = 64, 8

    mx.random.seed(11)
    k = mx.random.normal((1, 4, 63, 64)).astype(mx.float16)
    w, s, b = mx.quantize(k, group_size=64, bits=8)
    bufs = tuple(
        mx.zeros((1, 4, 256, t.shape[-1]), dtype=t.dtype)
        for t in (w, s, b))
    for buf, t in zip(bufs, (w, s, b)):
        buf[..., :63, :] = t
    fetch = tuple(buf[..., :63, :] for buf in bufs)
    got = glm5_model._dequantized(fetch, _QCache())
    err = mx.abs(got - k).max().item()
    assert err < 0.05, f"strided dequantized fetch err={err}"
    # dense fetches pass through untouched
    assert glm5_model._dequantized(k, _QCache()) is k


def test_moe_gate_kq_router_matches_compiled_select(monkeypatch):
    import gmlx.models.glm5_next.model as glm
    if not mx.metal.is_available() or not glm._kq_router_available():
        pytest.skip("kq router sigmoid arm unavailable")
    args = _tiny_args()
    model = _random_model(args, seed=7)
    gate = next(ly.mlp.gate for ly in model.layers
                if hasattr(ly.mlp, "gate"))
    gate.e_score_correction_bias = mx.random.normal(gate.e_score_correction_bias.shape)
    x = mx.random.normal((1, 3, args.hidden_size)).astype(mx.bfloat16)
    monkeypatch.setattr(glm, "_KQ_ROUTER_ENABLED", True)
    inds_kq, w_kq = gate(x)
    monkeypatch.setattr(glm, "_KQ_ROUTER_ENABLED", False)
    inds_ref, w_ref = gate(x)
    mx.eval(inds_kq, w_kq, inds_ref, w_ref)
    assert inds_kq.shape == inds_ref.shape and w_kq.shape == w_ref.shape
    ik, ir = np.array(inds_kq).reshape(-1, gate.top_k), np.array(inds_ref).reshape(-1, gate.top_k)
    wk, wr = np.array(w_kq).reshape(-1, gate.top_k), np.array(w_ref).reshape(-1, gate.top_k)
    for t in range(ik.shape[0]):
        assert set(ik[t]) == set(ir[t]), t
        ok = np.argsort(ik[t])
        orr = np.argsort(ir[t])
        np.testing.assert_allclose(wk[t][ok], wr[t][orr], rtol=1e-5, atol=1e-6)


def test_moe_gate_cpu_device_keeps_compiled_select():
    # The kq router kernel is Metal-only: with a CPU default device
    # (KQUANT_FORCE_CPU on hosted CI, mx.stream(mx.cpu)) the gate must
    # take the compiled select, not enqueue an op with no CPU path.
    import gmlx.models.glm5_next.model as glm
    args = _tiny_args()
    model = _random_model(args, seed=7)
    gate = next(ly.mlp.gate for ly in model.layers
                if hasattr(ly.mlp, "gate"))
    x = mx.random.normal((1, 3, args.hidden_size)).astype(mx.bfloat16)
    with mx.stream(mx.cpu):
        assert not glm._kq_router_available()
        inds, w = gate(x)
        mx.eval(inds, w)
    assert inds.shape == (1, 3, gate.top_k)
    assert bool(mx.isfinite(w).all())


def test_a_decode_batch_row_routes_as_it_does_alone():
    # A decode batch holds one token a row. One GEMM over the rows ran the
    # float32 router at TF32 on an M5, where a row alone runs a float32
    # GEMV, so a row's expert weights moved beside another request.
    from helpers import tf32_route_or_skip

    from gmlx.models.glm5_next.model import Glm5NextMoEGate

    tf32_route_or_skip()

    args = _tiny_args(hidden_size=1024, n_routed_experts=64,
                      num_experts_per_tok=8)
    mx.random.seed(5)
    gate = Glm5NextMoEGate(args)
    gate.weight = mx.random.normal(gate.weight.shape) * 0.05
    gate.eval()
    x = mx.random.normal((4, 1, args.hidden_size)).astype(mx.bfloat16)
    inds, w = gate(x)
    for r in range(x.shape[0]):
        i1, w1 = gate(x[r:r + 1])
        mx.eval(inds, w, i1, w1)
        assert np.array_equal(np.array(inds[r]), np.array(i1[0])), r
        np.testing.assert_allclose(np.array(w[r]), np.array(w1[0]),
                                   rtol=1e-5, atol=0)


@pytest.mark.parametrize("length", [1, 2, 4])
def test_indexer_decode_route_agrees_with_inline(monkeypatch, length):
    """Decode-width steps score through mlx-kquant's fused scorer and
    radix top-k; the selected pool set must match the inline f32
    argpartition up to pools inside the bf16 rounding of the threshold."""
    import gmlx.models.glm5_next.model as glm5_model

    if not glm5_model._indexer_decode_available():
        pytest.skip("mlx-kquant decode indexer unavailable here")
    args = _tiny_args()
    args.hidden_size = 256
    args.q_lora_rank = 64
    args.index_n_heads = 32
    args.index_head_dim = 128
    args.index_topk = 2048
    args.index_kpool = 4
    mx.random.seed(17)
    idx = Glm5NextIndexer(args)
    idx.set_dtype(mx.bfloat16)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, (mx.random.normal(v.shape) * 0.2).astype(v.dtype))
              for k, v in tree_flatten(idx.parameters())]
    idx.update(tree_unflatten(params))
    idx.weights_proj.weight = idx.weights_proj.weight.astype(mx.float32)
    mx.eval(idx.parameters())

    T = 2400  # 600 complete pools, past the 512-pool selection width
    x = (mx.random.normal((1, T, args.hidden_size)) * 0.5).astype(mx.bfloat16)
    qr = (mx.random.normal((1, T, args.q_lora_rank)) * 0.5).astype(mx.bfloat16)
    xs = (mx.random.normal((1, length, args.hidden_size)) * 0.5).astype(mx.bfloat16)
    qs = (mx.random.normal((1, length, args.q_lora_rank)) * 0.5).astype(mx.bfloat16)

    sels = {}
    for arm in ("kq", "inline"):
        monkeypatch.setitem(glm5_model._INDEXER_DECODE_STATE, "ok",
                            arm == "kq")
        pool = DS4PoolingCache(4, lookback=False)
        assert idx(x, qr, pool, 0, T) is not None      # prefill, inline (L > 4)
        sel = idx(xs, qs, pool, T, T + length)
        mx.eval(sel)
        # a kernel error flips the state off and falls back inline, which
        # would make the arms trivially equal
        assert glm5_model._INDEXER_DECODE_STATE["ok"] is (arm == "kq")
        sels[arm] = np.array(sel)[0]
    assert sels["kq"].shape == sels["inline"].shape == (length, idx.select_k)
    for j in range(length):
        a, b = set(sels["kq"][j].tolist()), set(sels["inline"][j].tolist())
        assert len(a) == idx.select_k
        assert len(a & b) >= idx.select_k - 8, f"row {j}: {idx.select_k - len(a & b)} differ"


def test_indexer_decode_batch_picks_each_rows_own_pools():
    """A decode batch scores through the same fused scorer as a row alone.
    Its rows' pools are zero-padded to the longest row, so a row picks the
    pools it picks alone, and a row with fewer pools than select_k picks
    all of its own."""
    import gmlx.models.glm5_next.model as glm5_model

    if not glm5_model._indexer_decode_available():
        pytest.skip("mlx-kquant decode indexer unavailable here")
    args = _tiny_args()
    args.hidden_size = 256
    args.q_lora_rank = 64
    args.index_n_heads = 32
    args.index_head_dim = 128
    args.index_topk = 2048
    args.index_kpool = 4
    mx.random.seed(17)
    idx = Glm5NextIndexer(args)
    idx.set_dtype(mx.bfloat16)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, (mx.random.normal(v.shape) * 0.2).astype(v.dtype))
              for k, v in tree_flatten(idx.parameters())]
    idx.update(tree_unflatten(params))
    idx.weights_proj.weight = idx.weights_proj.weight.astype(mx.float32)
    mx.eval(idx.parameters())

    def rand(*shape):
        return (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)

    lengths = (2400, 2101, 1500)  # 600, 525 and 375 complete pools
    pools, steps, alone = [], [], []
    for T in lengths:
        x, qr = rand(1, T, args.hidden_size), rand(1, T, args.q_lora_rank)
        xs, qs = rand(1, 1, args.hidden_size), rand(1, 1, args.q_lora_rank)
        for keep in (False, True):
            pool = DS4PoolingCache(4, lookback=False)
            idx(x, qr, pool, 0, T)
            if keep:
                pools.append(pool)
            else:
                sel = idx(xs, qs, pool, T, T + 1)
                alone.append(None if sel is None else np.array(sel)[0, 0])
        steps.append((xs, qs))
    assert glm5_model._INDEXER_DECODE_STATE["ok"]
    batch = DS4PoolingCache.merge(pools)
    sel = idx(mx.concatenate([s[0] for s in steps]),
              mx.concatenate([s[1] for s in steps]),
              batch, mx.array(lengths), None)
    mx.eval(sel)
    assert glm5_model._INDEXER_DECODE_STATE["ok"]
    sel = np.array(sel)[:, 0]
    for row, T in enumerate(lengths):
        own = T // 4
        if alone[row] is not None:
            assert set(sel[row].tolist()) == set(alone[row].tolist())
        else:
            picked = {p for p in sel[row].tolist() if p < own}
            assert picked == set(range(own))


def _default_key_step(model, T, monkeypatch=None):
    import mlx.nn as nn

    from gmlx.tune.indices import install_index_stop_gradient
    from gmlx.tune.lora import prepare_lora_student

    prepare_lora_student(model, rank=4, scale=2.0, keys=None)
    model.train()
    restore = install_index_stop_gradient()
    try:
        ids = mx.array([[i % 60 + 1 for i in range(T)]])
        loss, g = nn.value_and_grad(model, lambda m, t: m(t).astype(mx.float32).sum())(model, ids)
        mx.eval(loss, g)
    finally:
        restore()
    return g


def test_default_lora_keys_train_through_the_indexer():
    """gmlx train wraps every Linear, the indexer's weights_proj included.
    A row long enough to select pools reads that projection through the
    wrapper."""
    from mlx.utils import tree_flatten

    g = _default_key_step(_random_model(_tiny_args()), 24)
    names = [k for k, _ in tree_flatten(g)]
    assert any("weights_proj.lora_a" in k for k in names)


def test_training_skips_the_gathered_sparse_prefill(monkeypatch):
    """The gathered path evaluates each key block as it goes, which no
    gradient transform allows."""
    def gathered(self, *a, **k):
        raise AssertionError("gathered path reached")

    monkeypatch.setattr(glm5_model, "_STREAM_MIN_KEYS", 8)
    monkeypatch.setattr(glm5_model.Glm5NextMLAAttention, "_gathered_sparse_prefill", gathered)
    model = _random_model(_tiny_args())
    model.eval()
    ids = mx.array([[i % 60 + 1 for i in range(24)]])
    with pytest.raises(AssertionError, match="gathered path reached"):
        model(ids)
    _default_key_step(model, 24)


def test_affine_kv_quantizes_the_mla_latent():
    """The MLA attention dequantizes its latent fetch, so the MLA decline
    leaves GLM-5.3 alone and a quantized stack decodes close to fp16."""
    from gmlx.cache.kv_policy import (attention_kv_decline, quantize_stack,
                                      resolve_kv_quant_policy)

    model = _random_model(_tiny_args(kv_lora_rank=64))
    assert attention_kv_decline(model) is None
    stack = model.make_cache()
    pol = resolve_kv_quant_policy(stack, kv_bits=8, kv_group_size=64)
    _, converted = quantize_stack(stack, pol)
    assert converted > 0
    ref = model.make_cache()
    # Past _N_SELECT the prefill and the decode take the sparse routes.
    prompt = mx.array([list(range(1, _N_SELECT + 6))])
    model(prompt, cache=stack)
    model(prompt, cache=ref)
    for tok in (7, 8):
        step = mx.array([[tok]])
        got, want = model(step, cache=stack), model(step, cache=ref)
        mx.eval(got, want)
        assert bool(mx.isfinite(got).all())
        assert float(mx.abs(got - want).max()) < 0.05



def _glm5_held(cache):
    """What the caches hold, as numpy arrays: the latent keys and the
    whole state of every other cache."""
    from mlx.utils import tree_flatten

    from gmlx.cache.kv_cache import KVCache

    held = []
    for entry in cache:
        for c in getattr(entry, "caches", None) or (entry,):
            if isinstance(c, KVCache):
                held.append(np.array(c.state[0]))
            else:
                held += [np.array(x) for _, x in tree_flatten(c.state)
                         if isinstance(x, mx.array)]
    return held


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_an_apc_restore_decodes_as_the_cache_it_stored(tmp_path, tier):
    # The indexer pool takes disjoint windows (no lookback). The restore
    # keeps that, so steps past the selection width give the logits and
    # caches of the cache it stored, bit for bit.
    from helpers import apc_disk_restore

    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_pooling import install_pooling_apc_support

    install_pooling_apc_support()
    args = _tiny_args()
    model = _random_model(args)
    toks = [int(v) for v in
            np.random.default_rng(9).integers(0, args.vocab_size, 32)]
    cache = model.make_cache()
    mx.eval(model(mx.array([toks[:14]]), cache=cache))
    restored = (apc._clone_prompt_cache_for_apc(cache) if tier == "memory"
                else apc_disk_restore(tmp_path, cache, toks[:14]))
    pools = [c for e in restored for c in getattr(e, "caches", ())
             if isinstance(c, DS4PoolingCache)]
    assert pools and all(p.lookback is False for p in pools)

    def resume(c):
        logits = [np.array(model(mx.array([[t]]), cache=c)) for t in toks[14:]]
        return logits + _glm5_held(c)

    got, want = resume(restored), resume(cache)
    assert len(got) == len(want)
    for x, y in zip(got, want):
        assert x.shape == y.shape and np.array_equal(x, y)


def test_a_decode_step_appends_the_latent_cache_in_place(monkeypatch):
    # The latent cache's value slot has zero width. Re-rooting it keeps the
    # append handle, so each decode step writes its latent row in place
    # (two in-place appends a full-attention layer), with the logits and
    # caches the slot rebound to fresh zeros gave, bit for bit. On the
    # CPU, for exact fp32.
    from types import SimpleNamespace

    from gmlx.cache import kv_append

    calls = []
    real = kv_append._kq.kv_append

    def spy(buf, x, offset):
        calls.append(offset)
        return real(buf, x, offset)

    def fresh_zeros(cache):
        v = cache.values
        if v is not None and not isinstance(v, tuple) and v.shape[-1] == 0:
            cache.values = mx.zeros(v.shape, dtype=v.dtype)

    monkeypatch.setattr(kv_append, "_kq", SimpleNamespace(kv_append=spy))
    args = _tiny_args()
    n_full = sum(t == "full_attention" for t in args.layer_types)
    toks = [int(v) for v in
            np.random.default_rng(4).integers(0, args.vocab_size, 20)]
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _random_model(args)

        def run():
            cache = model.make_cache()
            mx.eval(model(mx.array([toks[:12]]), cache=cache))
            calls.clear()
            logits = [np.array(model(mx.array([[t]]), cache=cache))
                      for t in toks[12:]]
            return logits + _glm5_held(cache), len(calls)

        got, appends = run()
        monkeypatch.setattr(glm5_model, "root_values", fresh_zeros)
        want, appends_fresh = run()
    finally:
        mx.set_default_device(prev)
    assert appends == 2 * n_full * len(toks[12:]) and appends_fresh == 0
    assert len(got) == len(want)
    for x, y in zip(got, want):
        assert x.shape == y.shape and np.array_equal(x, y)


def test_indexer_decode_batch_scores_a_narrowed_pool_dense(monkeypatch):
    """After the widest row leaves a decode batch, the fused scorer reads
    the pool's dense buffer, not its narrowed prefix (which the kernel
    would copy whole each step), and picks what the narrowed pool picks."""
    import mlx_kquant as kq

    if not glm5_model._indexer_decode_available():
        pytest.skip("mlx-kquant decode indexer unavailable here")
    args = _tiny_args()
    args.hidden_size = 256
    args.q_lora_rank = 64
    args.index_n_heads = 32
    args.index_head_dim = 128
    args.index_topk = 2048
    args.index_kpool = 4
    mx.random.seed(23)
    idx = Glm5NextIndexer(args)
    idx.set_dtype(mx.bfloat16)
    from mlx.utils import tree_flatten, tree_unflatten
    params = [(k, (mx.random.normal(v.shape) * 0.2).astype(v.dtype))
              for k, v in tree_flatten(idx.parameters())]
    idx.update(tree_unflatten(params))
    idx.weights_proj.weight = idx.weights_proj.weight.astype(mx.float32)
    mx.eval(idx.parameters())

    def rand(*shape):
        return (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)

    lengths = (2400, 2101, 2061)  # 600, 525 and 515 complete pools
    pools = []
    for T in lengths:
        pool = DS4PoolingCache(4, lookback=False)
        idx(rand(1, T, args.hidden_size), rand(1, T, args.q_lora_rank),
            pool, 0, T)
        pools.append(pool)
    xs, qs = rand(2, 1, args.hidden_size), rand(2, 1, args.q_lora_rank)

    real = kq.dsa_indexer_score_decode
    widths = []

    def spy(q, keys, *a, **kw):
        widths.append(keys.shape[1])
        return real(q, keys, *a, **kw)

    monkeypatch.setattr(kq, "dsa_indexer_score_decode", spy)
    sels = []
    for compact in (False, True):
        batch = DS4PoolingCache.merge(pools)
        batch.filter(mx.array([1, 2], dtype=mx.int32))
        assert batch.size() == 525 and batch.buffer.shape[1] == 600
        if compact:
            batch.pooled = mx.contiguous(batch.pooled)
        widths.clear()
        sel = idx(xs, qs, batch, mx.array(lengths[1:]), None)
        mx.eval(sel)
        assert glm5_model._INDEXER_DECODE_STATE["ok"]
        assert widths == [525 if compact else 600]
        sels.append(np.array(sel))
    np.testing.assert_array_equal(sels[0], sels[1])
