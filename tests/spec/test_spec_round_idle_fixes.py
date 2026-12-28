"""Speculative round idle fixes: runtime block length L in DFlash 2 Metal
kernels and single-mask / lazy-sentinel drafting in Gemma 4 assistant."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu
from gmlx.spec import dflash_drafter as dd

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU"
)


@gpu_only
@pytest.mark.parametrize("L", [2, 5, 7, 15])
def test_dflash2_conv_and_walk_kernels_keep_L_runtime(monkeypatch, L):
    """DFlash 2 grouped conv, lattice walk, and selector walk keep block
    length L as a runtime shape dimension instead of a Metal template
    parameter, matching the op-chain reference across varying tail lengths."""
    seen_templates: list[list[tuple]] = []

    def wrap_pair(pair):
        if pair is None:
            return None
        wrapped = []
        for fn in pair:
            def _call(*args, _fn=fn, **kwargs):
                seen_templates.append(list(kwargs.get("template") or ()))
                return _fn(*args, **kwargs)
            wrapped.append(_call)
        return tuple(wrapped)

    conv_pair = wrap_pair(dd._conv_kernels())
    lwalk_pair = wrap_pair(dd._lattice_walk_kernels())
    walk_pair = wrap_pair(dd._walk_kernels())
    assert conv_pair and lwalk_pair and walk_pair
    monkeypatch.setattr(dd, "_conv_kernels", lambda: conv_pair)
    monkeypatch.setattr(dd, "_lattice_walk_kernels", lambda: lwalk_pair)
    monkeypatch.setattr(dd, "_walk_kernels", lambda: walk_pair)

    mx.random.seed(10 + L)
    # 1. GroupedDynamicConv side 0 and side 1 + residual.
    conv = dd.GroupedDynamicConv(hidden_size=64, kernel_size=3, group_size=16)
    conv.base_kernel = (mx.random.normal(conv.base_kernel.shape) * 0.1).astype(
        mx.bfloat16
    )
    conv.kernel_projection.weight = (
        mx.random.normal(conv.kernel_projection.weight.shape) * 0.1
    ).astype(mx.bfloat16)
    x = (mx.random.normal((1, L, 64)) * 0.5).astype(mx.bfloat16)
    res = (mx.random.normal((1, L, 64)) * 0.5).astype(mx.bfloat16)
    y0, proj = conv.prepare(x)
    ref0 = conv._side(x, proj, 0)
    assert mx.array_equal(y0, ref0).item()
    y1 = conv.finish(y0, proj, res)
    ref1 = res + conv._side(y0, proj, 1)
    assert mx.array_equal(y1, ref1).item()

    # 2. CandidateSelector.walk (greedy) + walk_batch_greedy + selector_walk.
    sel = dd.CandidateSelector(hidden_size=32, vocab_size=64, rank=16, top_k=4)
    for m in (sel.hidden_projection, sel.predecessor_codebook, sel.successor_codebook):
        m.weight = (mx.random.normal(m.weight.shape) * 0.1).astype(mx.bfloat16)
    h = (mx.random.normal((L, 32)) * 0.5).astype(mx.bfloat16)
    logits = (mx.random.normal((L, 64)) * 0.5).astype(mx.bfloat16)
    anchor = mx.array(3, dtype=mx.int32)
    cands, first, edges = sel.lattice(h, logits, anchor)
    ref_cols = dd.greedy_path(first, edges)
    ref_toks = mx.take_along_axis(cands, ref_cols[:, None], axis=-1)[:, 0]

    w_out = sel.walk(h, logits, anchor, floor=0.0, proposal=None)
    assert w_out is not None
    assert mx.array_equal(w_out[1], ref_toks).item()

    sw_out = dd.selector_walk(cands, first, edges, floor=0.0, proposal=None)
    assert sw_out is not None
    assert mx.array_equal(sw_out[0], ref_toks).item()

    hb = mx.stack([h, h], axis=0)
    lb = mx.stack([logits, logits], axis=0)
    ab = mx.array([3, 3], dtype=mx.int32)
    wb = sel.walk_batch_greedy(hb, lb, ab)
    assert wb is not None
    assert mx.array_equal(wb[0], ref_toks).item()
    assert mx.array_equal(wb[1], ref_toks).item()

    # 3. Sampled walk + selector_walk parity (exercises u[p] and qc[L, k]).
    proposal = (0.8, 3, 0.9, 0.05)
    mx.random.seed(99 + L)
    w_s = sel.walk(h, logits, anchor, floor=0.0, proposal=proposal)
    assert w_s is not None and w_s[5] is not None
    mx.random.seed(99 + L)
    sw_s = dd.selector_walk(cands, first, edges, floor=0.0, proposal=proposal)
    assert sw_s is not None and sw_s[4] is not None
    assert mx.array_equal(w_s[1], sw_s[0]).item()
    assert mx.allclose(w_s[5], sw_s[4], atol=1e-5).item()

    assert seen_templates
    for tmpl in seen_templates:
        names = [k for k, _ in tmpl]
        assert "L" not in names, f"L must stay runtime, got template={tmpl}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_gemma4_masked_embedder_stays_lazy_and_matches_reference(dtype):
    """MaskedEmbedder.__call__ computes the min-1 sentinel lazily on device
    without calling .item(), matching the scalar reference bit-for-bit."""
    from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.masked_embedder import (
        MaskedEmbedder,
    )

    cfg = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=16, vocab_size=64),
        num_centroids=8,
        centroid_intermediate_top_k=2,
    )
    me = MaskedEmbedder(cfg)
    mx.random.seed(17)
    me.centroids.weight = (mx.random.normal(me.centroids.weight.shape) * 0.2).astype(
        dtype
    )
    me.token_ordering = mx.arange(64, dtype=mx.int32)
    h = (mx.random.normal((1, 1, 16)) * 0.5).astype(dtype)
    w = (mx.random.normal((64, 16)) * 0.2).astype(dtype)

    got = me(h, w)
    sel_ids, sel_logits = me._selected_logits(h, w)
    ref_val = float(sel_logits.min().item()) - 1.0
    ref = mx.put_along_axis(
        mx.full((1, 1, 64), vals=ref_val, dtype=dtype),
        sel_ids.reshape(1, 1, -1),
        sel_logits,
        axis=-1,
    )
    mx.eval(got, ref)
    assert got.dtype == ref.dtype
    assert mx.array_equal(got, ref).item()


def test_gemma4_assistant_draft_block_builds_masks_once(monkeypatch):
    """Gemma 4 assistant draft_block builds drafter masks once across all
    block_size - 1 autoregressive steps and avoids per-step position_ids
    .item() syncs while producing identical draft tokens."""
    from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant import (
        gemma4_assistant as ga,
    )

    class _FakeLayer:
        layer_type = "sliding_attention"

        def __call__(self, h, mask=None, cache=None, per_layer_input=None,
                     shared_kv=None, offset=None):
            return h + mx.array(0.1, dtype=h.dtype), None, None

    drafter = ga.Gemma4AssistantDraftModel.__new__(ga.Gemma4AssistantDraftModel)
    dict.__init__(drafter)
    drafter.config = SimpleNamespace(
        text_config=SimpleNamespace(sliding_window=128)
    )
    drafter.pre_projection = lambda x: x[..., :8]
    drafter.post_projection = lambda x: x
    drafter.model = SimpleNamespace(
        layers=[_FakeLayer()],
        norm=lambda x: x,
        embed_tokens=SimpleNamespace(
            weight=mx.zeros((16, 8), dtype=mx.float32),
            as_linear=lambda h: mx.broadcast_to(
                mx.arange(16, dtype=mx.float32), (*h.shape[:-1], 16)
            ),
        ),
    )
    drafter._lm_head_fn = None
    drafter.masked_embedding = None
    drafter._input_embed = lambda tok: mx.ones((*tok.shape, 8), dtype=mx.float32)
    drafter._input_embed_scale = 1.0
    drafter._shared_kv = {
        "sliding_attention": (
            mx.zeros((1, 1, 8, 8), dtype=mx.float32),
            mx.zeros((1, 1, 8, 8), dtype=mx.float32),
        )
    }
    drafter._position = 7
    drafter._kv_valid_len = 8

    mask_calls = []
    real_masks = ga.make_drafter_masks

    def spy_masks(*args, **kwargs):
        mask_calls.append(kwargs.get("query_offset"))
        return real_masks(*args, **kwargs)

    monkeypatch.setattr(ga, "make_drafter_masks", spy_masks)
    hidden = mx.zeros((1, 1, 8), dtype=mx.float32)
    toks = drafter.draft_block(
        last_bonus=1,
        hidden=hidden,
        cache=None,
        block_size=5,
        sampler=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[:, None],
        greedy=True,
    )
    mx.eval(toks)
    assert toks.shape == (1, 4)
    assert mask_calls == [7]

    # Batched B=2 drafting with mx.array positions also builds masks once.
    mask_calls.clear()
    drafter._shared_kv = {
        "sliding_attention": (
            mx.zeros((2, 1, 8, 8), dtype=mx.float32),
            mx.zeros((2, 1, 8, 8), dtype=mx.float32),
        )
    }
    drafter._position = mx.array([5, 7], dtype=mx.int32)
    drafter._kv_valid_len = mx.array([6, 8], dtype=mx.int32)
    toks_b = drafter.draft_block(
        last_bonus=mx.array([1, 2], dtype=mx.int32),
        hidden=mx.zeros((2, 1, 8), dtype=mx.float32),
        cache=None,
        block_size=4,
        sampler=lambda lg: mx.argmax(lg[:, -1, :], axis=-1)[:, None],
        greedy=True,
    )
    mx.eval(toks_b)
    assert toks_b.shape == (2, 3)
    assert len(mask_calls) == 1


@pytest.mark.parametrize("valid", [20, "array"])
def test_gemma4_drafter_sees_every_key_a_trimmed_window_kept(valid):
    """A window of 8 that dropped its first 12 positions masks the keys it
    kept as the untrimmed K/V masks the same positions."""
    from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.masks import (
        make_drafter_masks,
    )

    def visible(kv_len, offset, valid_len):
        K = mx.zeros((1, 1, kv_len, 4))
        mask = make_drafter_masks(
            {"sliding_attention": (K, K)}, query_len=1, query_offset=offset,
            sliding_window=8, kv_valid_len=valid_len)["sliding_attention"]
        if mask is None:
            return [[True] * kv_len]
        return (mask[:, 0, 0] == 0).tolist()

    if valid == "array":
        valid = mx.array([20], dtype=mx.int32)
    full = visible(20, 19, valid)
    assert visible(8, 19, valid) == [full[0][12:]] == [[True] * 8]

    # A batch with a second row that is still shorter than its window.
    rows = visible(8, mx.array([19, 5]), mx.array([20, 6]))
    assert rows == [[True] * 8, [True] * 6 + [False] * 2]
