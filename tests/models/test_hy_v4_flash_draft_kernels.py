"""The Hy4-flash DFly2 context kernel against the ops path it replaces
(the context rows and bias) and a whole block, bit for bit, on a tiny
bf16 target; the compiled attention weights of both DFly2 drafters
against their ops (up to 15 float32 ulps where a sink tops a row's
scores), the Hy4-flash correction's reads among them."""
from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear
from gmlx.models.hy_v4 import dfly2 as base
from gmlx.models.hy_v4_flash import draft_kernels
from test_hy_v4_flash_dfly2 import READS, _drafter, _lm, _prefill, _prompt, _target


@pytest.fixture(autouse=True)
def _on_gpu():
    if (os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available()
            or draft_kernels._kernels() is None):
        pytest.skip("needs the GPU")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _bf16(module):
    # The projections, experts and norms in bf16 as a loaded file gives
    # them; the router and sinks stay fp32.
    for _, m in module.named_modules():
        if isinstance(m, (nn.Linear, nn.RMSNorm, nn.Embedding, MultiLinear,
                          SwitchLinear)):
            m.update({k: v.astype(mx.bfloat16) for k, v in m.items()
                      if isinstance(v, mx.array)})
    mx.eval(module.parameters())
    return module


def _bound(n=41):
    """A bf16 target prefilled with ``n`` tokens (past the key budget of
    8 keys in 2 pools of 4, so the indexer picks 1 pool), a drafter bound
    to it, and the cache, which the caller holds: the drafter keeps only
    weak references to it. Both in eval mode, as the loader leaves them,
    so the norm kernels a training module keeps off run (the router's
    row kernels need a gate width of a multiple of 256, past this one)."""
    lm = _bf16(_lm())
    drafter = _bf16(_drafter(lm.args))
    lm.eval()
    drafter.eval()
    drafter.bind(_target(lm))
    cache = lm.make_cache()
    _prefill(lm, _prompt(lm, n), cache)
    return lm, drafter, cache


def _u(a) -> np.ndarray:
    return np.array(a.view(mx.uint16 if a.dtype in (mx.bfloat16, mx.float16)
                           else mx.uint32))


def _same(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == w.shape and g.dtype == w.dtype
        np.testing.assert_array_equal(_u(g), _u(w))


def _ops(monkeypatch, fn):
    monkeypatch.setenv("GMLX_HY4_DRAFT_KERNELS", "0")
    try:
        return fn()
    finally:
        monkeypatch.delenv("GMLX_HY4_DRAFT_KERNELS")


@pytest.mark.parametrize("n", [41, 42, 43, 44])
def test_the_context_is_the_ops_context(monkeypatch, n):
    # The selection the target made, at the anchor as an int and as the
    # array a counted draft passes; then picks past the row's group, a
    # pick of -1 (a wrapped row, as mx.take reads it) and the group's own
    # pool. The row before the anchor at each place in its group of 4, so
    # the group keeps 1 to 4 of its rows.
    lm, drafter, cache = _bound(n)
    rank = lm.args.kv_lora_rank
    anchor = drafter._anchor()
    for i, layer in enumerate(READS):
        sel = drafter._picked(layer, anchor)
        keys = drafter._entry(layer).caches[0].keys
        assert draft_kernels.context_eligible(keys, sel, rank)
        for at in (anchor, mx.array(anchor, dtype=mx.int32)):
            got = drafter._context(i, at)
            want = _ops(monkeypatch, lambda: drafter._context(i, at))
            _same(got, want)
    group = (anchor - 1) // lm.args.index_kpool
    picks = mx.array([group, group + 1, -1, 0, group - 1, 3, group, 2],
                     dtype=mx.int32)
    object.__setattr__(drafter, "_picked", lambda layer, at: picks)
    got = drafter._context(0, anchor)
    want = _ops(monkeypatch, lambda: drafter._context(0, anchor))
    _same(got, want)
    assert (np.array(got[2]) == 0).sum() < got[2].size


def test_the_weights_follow_the_ops_weights():
    # The compiled weights against the ops, at a Hy4-flash drafter block
    # (32 heads, 6 rows, a context of 2048 keys), wider heads, and a small
    # block; with dropped context rows, the block's causal bias, and sinks
    # above and below the rows' scores. The fused sum with the sinks moves
    # a weight by an ulp or so of the row's total, relative.
    mx.random.seed(6)
    for heads, n, k in ((32, 6, 2048), (64, 6, 2048), (4, 5, 36)):
        qk = mx.random.normal((1, heads, n, k + n)) * 3
        pp = mx.random.normal((1, heads, n, k + n))
        c_bias = mx.where(mx.random.uniform(shape=(k,)) < 0.2, base._NEG,
                          0.0).astype(mx.float32)
        causal = mx.where(mx.triu(mx.ones((n, n)), 1) > 0, base._NEG,
                          0.0).astype(mx.float32)
        bias = mx.concatenate(
            [mx.broadcast_to(c_bias[None], (n, k)), causal], axis=1)
        sink = (mx.random.normal((1, heads, 1, 1)) * 4).astype(mx.float32)
        got = base._weights(qk, pp, bias, sink, 192 ** -0.5)
        want = base._weights_ops(qk, pp, bias, sink, 192 ** -0.5)
        assert got.shape == want.shape and got.dtype == mx.float32
        np.testing.assert_allclose(np.array(got), np.array(want),
                                   rtol=1e-5, atol=0)


def test_a_block_drafts_the_ops_bits(monkeypatch):
    lm, drafter, cache = _bound()
    calls = []
    real = draft_kernels.context

    def spy(*a):
        calls.append(1)
        return real(*a)
    monkeypatch.setattr(draft_kernels, "context", spy)
    fused = []
    real_fused = base._weights_fused

    def fused_spy(*a):
        fused.append(1)
        return real_fused(*a)
    monkeypatch.setattr(base, "_weights_fused", fused_spy)
    mx.random.seed(4)
    h_prev = mx.random.normal((1, 1, lm.args.hidden_size)).astype(mx.bfloat16)
    anchor_tok = mx.array([5], dtype=mx.int32)

    def block():
        anchor = drafter._anchor()
        ctxs = [drafter._context(i, anchor) for i in range(len(READS))]
        h = drafter.block_hidden(anchor_tok, h_prev, ctxs, anchor)
        rows, toks, _ = drafter.chain(h, anchor_tok, 5,
                                      lambda r: mx.argmax(r, axis=-1))
        return h, rows, toks

    got = block()
    assert len(calls) == len(READS)
    # Each draft layer's weights on the compiled chain, and each corrected
    # row's two reads (the context's and the block's).
    assert len(fused) == len(READS) + 2 * 5
    _same(got, _ops(monkeypatch, block))
    assert len(calls) == len(READS)


# Target layers the wide round's drafter reads: the records stack's full
# layers past the first, each with an indexer.
WIDE_READS = (1, 3)
# In bf16 a verify of several rows rounds otherwise than a step of one.
# Over 8 weight seeds and 3 prompts at these widths, each of the 5 flips
# fell on a step whose top two logits were 1/16 apart or closer: a tie,
# not a lost token. The seeds below clear twice that on every step.
WIDE_TIE_TOL = 0.125


def _wide(seed):
    """The records test's bf16 target at the deployed MLA widths (latent
    512, rope 64, so the row kernels and kq's sparse decode run), with
    the speculative hooks, and an oracle drafter at those widths."""
    from test_hy_v4_flash_dfly2 import _OracleDrafter, _randomize
    from test_hy_v4_flash_records import _args as wide_args

    from gmlx.models.hy_v4_flash.dfly2 import HyV4FlashDFly2Config
    from gmlx.models.hy_v4_flash.mtp import HyV4FlashSpecLM

    args = wide_args()
    lm = HyV4FlashSpecLM(args)
    _randomize(lm, seed, 0.5)
    lm = _bf16(lm)
    lm.eval()
    config = HyV4FlashDFly2Config(
        text=args, kv_layers=WIDE_READS, index_layers=WIDE_READS,
        mask_token_id=31, num_heads=2, top_k=args.index_topk,
        n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
        moe_latent_size=16, routed_scaling_factor=2.0, correction_size=24)
    drafter = _OracleDrafter(config)
    _randomize(drafter, 3, 0.3)
    drafter = _bf16(drafter)
    drafter.eval()
    return lm, drafter


def _wide_seeds() -> list[tuple[int, int]]:
    import mlx_kquant as kq

    # 41 tokens select from the start; 20 cross the key budget in decode.
    # Random bf16 trajectories depend on the chip's matrix-unit rounding
    # (NAX on M5 vs SIMDgroup on earlier Apple GPUs), so each family uses
    # seeds whose greedy reference clears WIDE_TIE_TOL on every step.
    if getattr(kq, "nax_available", lambda: False)():
        return [(45, 41), (13, 20)]
    return [(210, 41), (336, 20)]


@pytest.mark.parametrize("seed, prompt_len", _wide_seeds())
def test_a_wide_round_on_the_gpu_gives_the_plain_tokens(
        seed, prompt_len, monkeypatch):
    """DFly2 rounds on the GPU at the deployed MLA widths: the target's
    verify and decode on the row kernels and kq's sparse decode, the
    drafter's context on its kernel. A drafter that knows the plain chain
    but for four misses gives it whole, through rejections and accepts."""
    from test_hy_v4_flash_dfly2 import N_GEN, _greedy_reference, _spec_decode

    from gmlx.models.hy_v4_flash import model as hm

    lm, oracle = _wide(seed)
    prompt = _prompt(lm, prompt_len)
    ref, gaps = _greedy_reference(lm, prompt, N_GEN)
    assert min(gaps) > WIDE_TIE_TOL, gaps
    oracle._script = ref
    oracle._prompt_len = prompt.shape[1]
    oracle._miss = frozenset({3, 4, 11, 19})
    widths, contexts = [], []
    rows = hm.HyV4FlashAttention.rows

    def rows_spy(self, q_flat, *a, **k):
        widths.append(int(q_flat.shape[1]))
        return rows(self, q_flat, *a, **k)

    monkeypatch.setattr(hm.HyV4FlashAttention, "rows", rows_spy)
    context = draft_kernels.context
    monkeypatch.setattr(draft_kernels, "context",
                        lambda *a: contexts.append(1) or context(*a))
    spec = _spec_decode(lm, oracle, prompt, N_GEN)
    assert spec == ref
    accepts = list(oracle.accept_lens)
    assert 0 in accepts and max(accepts) >= 3
    # Verifies of several rows and steps of one took the row kernels.
    assert max(widths) > 1 and contexts
