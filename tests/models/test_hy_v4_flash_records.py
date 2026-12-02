"""Hy4-flash recorded layers: decode steps and verify blocks through kq
records give the plain call's bits, and the records go when their layout,
their weights or their model does.

The records cover calls whose attention takes the row kernels, which need
the deployed latent and rope widths in a 16-bit type on the GPU, so the
model here is a small bf16 stack at those widths, with an engram layer
between recorded layers.
"""
from __future__ import annotations

import gc

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models.mla import MultiLinear
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear
from gmlx.models.hy_v4_flash import model as hm
from gmlx.models.hy_v4_flash import records, row_kernels
from gmlx.models.hy_v4_flash.model import Model, ModelArgs

VOCAB = 97
SWA = [False, False, True, False, True]
NGRAM, N_HEADS, HEAD_DIM = 3, 2, 8
# One engram layer: NGRAM multipliers, (NGRAM - 1) * N_HEADS primes.
PRIMES = [11, 13, 17, 19]
OFFSETS = list(np.concatenate([[0], np.cumsum(PRIMES)[:-1]]).astype(int))
MULT = [1000003, 39690085502883, 24229915018165]


def _args() -> ModelArgs:
    return ModelArgs(
        model_type="hy_v4_flash", vocab_size=VOCAB, hidden_size=64,
        intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=len(SWA),
        num_attention_heads=[4 if s else 2 for s in SWA],
        q_lora_rank=32, kv_lora_rank=row_kernels.LATENT,
        qk_nope_head_dim=32, qk_rope_head_dim=row_kernels.ROPE,
        v_head_dim=16, n_routed_experts=8, num_experts_per_tok=2,
        n_shared_experts=1, first_k_dense_replace=1, rms_norm_eps=1e-5,
        hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0, sliding_window=6,
        sliding_window_pattern=SWA, rope_theta=1e7, rope_theta_swa=1e4,
        moe_latent_size=16, index_n_heads=2, index_head_dim=128,
        index_topk=8, index_kpool=4, index_select_tail=True,
        index_types=[not s for s in SWA], routed_scaling_factor=2.0,
        swiglu_limit=10.0, engram_layer_ids=[2],
        engram_max_ngram_size=NGRAM, engram_n_heads=N_HEADS,
        engram_head_dim=HEAD_DIM, engram_multipliers=MULT,
        engram_primes=PRIMES, engram_offsets=OFFSETS,
        engram_pad_id=VOCAB - 1,
        engram_token_map=[(7 * i + 3) % VOCAB for i in range(VOCAB)],
        engram_table_rows=int(OFFSETS[-1] + PRIMES[-1]),
    )


def _model() -> Model:
    mx.random.seed(7)
    model = Model(_args())
    params = dict(tree_flatten(model.parameters()))
    model.load_weights([(k, mx.random.normal(v.shape, scale=0.5).astype(
        v.dtype)) for k, v in params.items()])
    # The projections, experts and norms in bf16 as a loaded file gives
    # them; the router, sinks, mixes and the engram's terms stay fp32.
    for _, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.RMSNorm, nn.Embedding, MultiLinear,
                          SwitchLinear)):
            m.update({k: v.astype(mx.bfloat16) for k, v in m.items()
                      if isinstance(v, mx.array)})
    mx.eval(model.parameters())
    # Records stay off while training, and a loaded model is in eval mode.
    model.eval()
    attn = model.model.layers[0].self_attn
    if (mx.default_device() != mx.gpu or row_kernels._kernels() is None
            or not attn._kq_ok(hm._kq_tail_kernel("sdpa_sparse_decode"),
                               mx.zeros((1,), dtype=mx.bfloat16))):
        pytest.skip("the row kernels or kq's sparse decode kernel are "
                    "unavailable")
    return model


@pytest.fixture
def recs(monkeypatch):
    """The records module, off; ``on(True)`` turns it on. Records are
    made on any kq: the bits are the check, not the replay's speed.
    Models of other tests go first, so their records release onto their
    own count, and this test's go before its count is put back."""
    gc.collect()
    monkeypatch.setattr(records, "DIRECT_ONLY", [False])
    monkeypatch.setattr(records, "_BLOCKED", [False])
    monkeypatch.setattr(records, "_ON", [False])
    monkeypatch.setattr(records, "_HELD", [0])
    monkeypatch.setattr(records, "STATS", dict.fromkeys(records.STATS, 0))
    monkeypatch.setattr(hm, "_VERIFY_LAYER_HOOK", None)

    def on(flag: bool):
        records._ON[0] = flag
        records.invalidate()

    records.on = on
    yield records
    del records.on
    gc.collect()


def _bits(a) -> np.ndarray:
    a = a.astype(mx.float32) if a.dtype == mx.bfloat16 else a
    return np.array(a)


def _decode(model, ids, prompt: int, rows: int):
    """Logits of a prompt in one chunk, then steps of ``rows`` tokens;
    also the layers each step's verify marks and taps saw, the kept
    selection of layer 3 at each step and the caches' end state."""
    cache = model.make_cache()
    inner = model.model
    seen = []
    hook = lambda i, h: (seen.append(("mark", i)), h)[1]  # noqa: E731
    inner.layer_tap = lambda i, entry, attn: seen.append(("tap", i))
    attn3 = inner.layers[3].self_attn
    object.__setattr__(attn3, "keep_sel", True)
    out = model(mx.array([ids[:prompt]]), cache)
    mx.eval(out, [c.state for c in cache])
    logits, sels = [], []
    for a in range(prompt, len(ids), rows):
        hm._VERIFY_LAYER_HOOK = hook
        out = model(mx.array([ids[a:a + rows]]), cache)
        hm._VERIFY_LAYER_HOOK = None
        sel = getattr(attn3, "last_sel", None)
        mx.eval(out, [c.state for c in cache])
        logits.append(_bits(out))
        sels.append(None if sel is None else _bits(sel))
    inner.layer_tap = None
    object.__setattr__(attn3, "keep_sel", False)
    state = [_bits(a) for c in cache for a in tree_flatten(c.state)
             if isinstance(a, mx.array)]
    return logits, seen, sels, state


@pytest.mark.parametrize("rows", [1, 3])
def test_recorded_steps_give_the_plain_bits(recs, rows):
    model = _model()
    rng = np.random.default_rng(3)
    ids = [int(v) for v in rng.integers(0, VOCAB - 1, 20 + 6 * rows)]
    recs.on(False)
    plain = _decode(model, ids, 20, rows)
    recs.on(True)
    got = _decode(model, ids, 20, rows)
    # Step 1 plain, step 2 records, steps 3 to 6 replay.
    assert recs.STATS["recorded"] > 0 and recs.STATS["replayed"] > 0
    assert recs._HELD[0] == recs.STATS["recorded"]
    for p, g in zip(plain[0], got[0]):
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(p, g)
    # The marks and taps land on the same layers; the kept selections
    # bind past the key budget and match.
    assert plain[1] == got[1]
    assert any(s is not None for s in plain[2])
    for p, g in zip(plain[2], got[2]):
        assert (p is None) == (g is None)
        if p is not None:
            np.testing.assert_array_equal(p, g)
    for p, g in zip(plain[3], got[3]):
        np.testing.assert_array_equal(p, g)


def test_with_the_row_kernels_off_the_steps_run_plain(recs, monkeypatch):
    model = _model()
    ids = [int(v) for v in np.random.default_rng(4).integers(0, VOCAB - 1, 32)]
    monkeypatch.setenv("GMLX_HY4_ROW_KERNEL", "0")
    recs.on(False)
    off = _decode(model, ids, 20, 3)
    recs.on(True)
    got = _decode(model, ids, 20, 3)
    # The second step found layer 0 off the row kernels and went on plain.
    assert recs.STATS["recorded"] == recs.STATS["replayed"] == 0
    assert recs._HELD[0] == 0
    assert vars(model.model)["_hy4_records"][1][(3, mx.bfloat16)] == "plain"
    assert off[1] == got[1]
    for o, g in zip(off[0] + off[3], got[0] + got[3]):
        np.testing.assert_array_equal(o, g)


def test_records_go_with_their_epoch_and_their_model(recs):
    model = _model()
    cache = model.make_cache()
    ids = mx.array([[int(v) for v in range(1, 21)]])
    mx.eval(model(ids, cache), [c.state for c in cache])
    recs.on(True)
    step = lambda t: mx.eval(model(mx.array([[t, t + 1]]), cache))  # noqa
    for t in range(3):
        step(t)
    held = recs._HELD[0]
    assert held > 0
    # A LoRA install or a swap of a layer's arrays drops the records; the
    # layout runs plain once more, then records again.
    recs.invalidate()
    step(5)
    assert recs._HELD[0] == 0
    step(6)
    assert recs._HELD[0] == held
    del model, cache
    gc.collect()
    assert recs._HELD[0] == 0
