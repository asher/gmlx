"""Hy4-flash recorded layers: decode steps and verify blocks through kq
records give the plain call's bits, and the records go when their layout,
their weights or their model does.

The records cover calls whose attention takes the row kernels, which need
the deployed latent and rope widths in a 16-bit type on the GPU, so the
model here is a small bf16 stack at those widths, with an engram layer
between recorded layers.
"""
from __future__ import annotations

import dataclasses
import gc
import sys
import threading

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


def _model(**args) -> Model:
    mx.random.seed(7)
    model = Model(dataclasses.replace(_args(), **args))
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
    monkeypatch.setattr(records, "_CHECKED", set())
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


@pytest.mark.parametrize("rows", [1, 3])
def test_records_on_the_released_indexer_give_the_plain_bits(
        recs, monkeypatch, rows):
    """The released indexer's shape, 16 heads of 128 and a 511-wide select
    of pools of 4, takes kq's score and select (``kq_route``): past the
    key budget its selections bind under records as plain."""
    model = _model(index_n_heads=16, index_head_dim=128, index_topk=2048,
                   index_kpool=4)
    indexers = [layer.self_attn.indexer for layer in model.model.layers
                if layer.self_attn.indexer is not None]
    assert indexers and all(i.kq_route for i in indexers)
    took = []
    real = hm.HyV4FlashIndexer._select_kq

    def select_kq(self, *a, **k):
        took.append(records._ON[0])
        return real(self, *a, **k)

    monkeypatch.setattr(hm.HyV4FlashIndexer, "_select_kq", select_kq)
    rng = np.random.default_rng(5)
    prompt = 2048 + 60
    ids = [int(v) for v in rng.integers(0, VOCAB - 1, prompt + 6 * rows)]
    recs.on(False)
    plain = _decode(model, ids, prompt, rows)
    recs.on(True)
    got = _decode(model, ids, prompt, rows)
    assert recs.STATS["recorded"] > 0 and recs.STATS["replayed"] > 0
    assert True in took and False in took
    for p, g in zip(plain[0], got[0]):
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(p, g)
    assert plain[1] == got[1]
    assert all(s is not None for s in plain[2])
    for p, g in zip(plain[2], got[2]):
        np.testing.assert_array_equal(p, g)
    for p, g in zip(plain[3], got[3]):
        np.testing.assert_array_equal(p, g)


# The released file's codecs: the routed experts q6_k; every other
# projection in a layer q8_0 but the indexer's weights and pool, which stay
# fp32. q6_k needs 256 columns, so the experts' widths are 256 here. The
# query's low-rank projection has the released shape (1024 by 3072), whose
# q8_0 matmul and norm kq runs as one primitive at some widths.
_KQ_ARGS = dict(hidden_size=3072, q_lora_rank=1024, moe_latent_size=256,
                moe_intermediate_size=256, intermediate_size=64)
_KQ_FP = ("indexer.weights_proj", "indexer.pool_value", "indexer.pool_gate")


def _kquant(model) -> dict:
    """The layers' projections as a loaded K-quant file gives them: the
    loader's K-quant install, then its installs that walk the model (the
    fused expert classes among them), then the wire bytes loaded. The
    experts and the attention heads go through kq's gathers, the rest
    through its matmuls."""
    import mlx_kquant as kq

    from gmlx.load.invariant_linear import install_batch_invariant_linears
    from gmlx.load.modules import (install_fused_moe_glu,
                                   install_hyv3_shexp_fold,
                                   install_kquant_modules,
                                   install_switch_glu_block_routing)
    from gmlx.upstream.occupancy_fuse import install_occupancy_fuse
    from gmlx.upstream.qkv_fuse import install_fused_qkv

    old = {p: m for p, m in tree_flatten(
        model.leaf_modules(), is_leaf=nn.Module.is_module)
        if p.startswith("model.layers.") and not p.endswith(_KQ_FP)
        and isinstance(m, (nn.Linear, MultiLinear, SwitchLinear))}
    meta = {f"{p}.weight": "q6_k" if isinstance(m, SwitchLinear) else "q8_0"
            for p, m in old.items()}
    assert install_kquant_modules(
        model, meta, act_dtype=mx.bfloat16) == len(old)
    for install in (install_fused_moe_glu, install_switch_glu_block_routing,
                    install_batch_invariant_linears, install_hyv3_shexp_fold,
                    install_fused_qkv, install_occupancy_fuse):
        install(model)
    # The experts mix their scores in kq's down gather, as served.
    assert all(getattr(layer.mlp.switch_mlp, "_kq_mix_scores", False)
               for layer in model.model.layers[1:])
    weights = []
    for p, m in old.items():
        w = m.weight
        wire = kq.quantize(w.astype(mx.float32).reshape(-1, w.shape[-1]),
                           meta[f"{p}.weight"])
        wire = wire[0] if isinstance(wire, (list, tuple)) else wire
        weights.append((f"{p}.weight", wire.reshape(*w.shape[:-1], -1)))
        weights += [(f"{p}.{k}", v) for k, v in m.items()
                    if k != "weight" and isinstance(v, mx.array)]
    model.load_weights(weights, strict=False)
    params = dict(tree_flatten(model.parameters()))
    for k, v in weights:
        assert params[k] is v, k
    mx.eval(model.parameters())
    return meta


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "any"])
@pytest.mark.parametrize("rows", range(1, 7))
def test_records_of_a_k_quant_stack_replay(recs, monkeypatch, rows, direct):
    """The layers K-quant with the released file's codecs, so the segments
    hold kq's gathers and matmuls, not the bf16 stack's. ``direct`` is the
    served setting: a record kq will not replay as Metal calls is built
    plain, so one primitive off kq's direct list leaves its segments built
    and none replayed. The other tests record on any kq and check the bits
    only, which this one does too."""
    monkeypatch.setattr(records, "DIRECT_ONLY", [direct])
    model = _model(**_KQ_ARGS)
    meta = _kquant(model)
    assert {"q6_k", "q8_0"} == set(meta.values())
    ids = _ids(9, 20 + 6 * rows)
    recs.on(False)
    plain = _decode(model, ids, 20, rows)
    recs.on(True)
    got = _decode(model, ids, 20, rows)
    st = recs.stats(model.model)
    assert st["recorded"] > 0 and st["built"] == 0, st
    assert st["replayed"] >= 4 * st["recorded"], st
    if direct:
        assert st["refused"] == {}, st
        assert st["states"] == {"replay": st["records"]}, st
    assert plain[1] == got[1]
    for p, g in zip(plain[0] + plain[3], got[0] + got[3]):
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
    # The records hold no reference back to the model: dropping it frees
    # them without the cycle collector.
    gc.disable()
    try:
        del model, cache
        assert recs._HELD[0] == 0
    finally:
        gc.enable()


def _start(model, ids, prompt: int):
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:prompt]]), cache), [c.state for c in cache])
    return cache


def _step(model, cache, ids, a: int, rows: int) -> np.ndarray:
    out = model(mx.array([ids[a:a + rows]]), cache)
    mx.eval(out, [c.state for c in cache])
    return _bits(out)


def _segs(model, rows: int):
    return vars(model.model)["_hy4_records"][1].get((rows, mx.bfloat16))


def _ids(seed: int, n: int) -> list:
    return [int(v) for v in np.random.default_rng(seed).integers(
        0, VOCAB - 1, n)]


def test_a_layer_off_the_row_kernels_past_a_boundary_resumes_with_its_mark(
        recs):
    """Layer 3's latent norm in float32 keeps it off the row kernels. The
    walk finds that inside the boundary record that closes layer 2, and
    the plain walk takes over at layer 3 from the expand it left pending,
    layer 3's mark not yet made."""
    model = _model()
    attn3 = model.model.layers[3].self_attn
    attn3.kv_a_layernorm.weight = attn3.kv_a_layernorm.weight.astype(
        mx.float32)
    ids = _ids(5, 32)
    recs.on(False)
    plain = _decode(model, ids, 20, 3)
    recs.on(True)
    got = _decode(model, ids, 20, 3)
    assert recs.STATS["recorded"] > 0 and recs.STATS["replayed"] == 0
    assert recs._HELD[0] == 0 and _segs(model, 3) == "plain"
    assert plain[1] == got[1]
    for p, g in zip(plain[0] + plain[3], got[0] + got[3]):
        np.testing.assert_array_equal(p, g)


@pytest.mark.parametrize("stream", [False, True])
def test_records_under_the_verify_marks_give_the_plain_bits(recs, stream):
    """The one-submit verify's marks (spec/verify_submit.py): a commit
    boundary ahead of the marked layers, or with ``stream`` a submit of the
    layers built so far, in the middle of the recorded walk."""
    from gmlx.spec import verify_submit

    model = _model()
    if not verify_submit._kq():
        pytest.skip("kq build without cb_commit_mark")
    ids = _ids(6, 38)

    def run():
        cache = _start(model, ids, 20)
        logits, made = [], dict(verify_submit._state)
        for a in range(20, len(ids), 3):
            with verify_submit.marks(model, frozenset({1, 2, 3})), \
                    verify_submit.now(stream=stream):
                out = model(mx.array([ids[a:a + 3]]), cache)
                verify_submit.submit(out)
            mx.eval(out, [c.state for c in cache])
            logits.append(_bits(out))
        return logits, {k: verify_submit._state[k] - made[k]
                        for k in ("made", "streamed")}

    recs.on(False)
    plain = run()
    recs.on(True)
    got = run()
    assert recs.STATS["replayed"] > 0
    assert plain[1] == got[1] and plain[1]["made"] == 3 * 6
    assert plain[1]["streamed"] == (3 * 6 if stream else 0)
    for p, g in zip(plain[0], got[0]):
        np.testing.assert_array_equal(p, g)


def test_a_route_control_installed_after_the_records_runs_plain(recs):
    """Route controls hook the MoE gate (moe_experts._hook_target). Route
    replay has no weights adapter on Hy4-flash's gate, so the route
    recorder stands in: installed once records replay, the calls run plain
    and the recorder sees every MoE layer; cleared, the records replay
    again."""
    from gmlx.stream import moe_routes

    ids = _ids(7, 41)

    def run(on: bool):
        model = _model()
        recs.on(on)
        cache = _start(model, ids, 20)
        logits = [_step(model, cache, ids, a, 3) for a in (20, 23, 26)]
        replayed = recs.STATS["replayed"]
        rec = moe_routes.install_moe_route_record(model)
        logits += [_step(model, cache, ids, a, 3) for a in (29, 32)]
        routes = rec.take()
        assert recs.STATS["replayed"] == replayed
        moe_routes.clear_moe_route_controls(model)
        logits += [_step(model, cache, ids, a, 3) for a in (35, 38)]
        return logits, routes, rec.layers

    plain, plain_routes, layers = run(False)
    recorded = recs.STATS["recorded"]
    got, routes, _ = run(True)
    assert recs.STATS["recorded"] > recorded == 0
    assert recs.STATS["replayed"] > 0
    assert layers and routes.shape[:3] == (len(layers), 1, 2 * 3)
    np.testing.assert_array_equal(routes, plain_routes)
    for p, g in zip(plain, got):
        np.testing.assert_array_equal(p, g)


def test_a_record_kq_refuses_at_its_first_replay_is_built_plain_after(
        recs, monkeypatch):
    """kq learns a record's Metal calls at its first replay and may refuse
    them there. That segment is released and built plain from then on;
    the others replay. ``stats`` counts kq's pool, which every record
    reports, once."""
    import mlx_kquant as kq

    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    real = kq.fused_direct_info
    victim: list = []

    def info(handle):
        d = dict(real(handle))
        if handle in victim and d.get("state") == "replay":
            d.update(state="refused", reason="a primitive ended the encoder")
        return d

    monkeypatch.setattr(kq, "fused_direct_info", info)
    model = _model()
    ids = _ids(8, 38)
    recs.on(False)
    plain = _decode(model, ids, 20, 3)
    recs.on(True)
    cache = _start(model, ids, 20)
    got = [_step(model, cache, ids, a, 3) for a in (20, 23)]
    segs = _segs(model, 3)
    made = {k: v for k, v in segs.items() if isinstance(v, tuple)}
    if len(made) < 2:
        pytest.skip("kq replays too few of the test model's records")
    name = sorted(made)[0]
    victim.append(made[name][0])
    got += [_step(model, cache, ids, a, 3) for a in (26, 29, 32, 35)]
    assert segs[name] == "built"
    assert recs._HELD[0] == len(made) - 1
    assert recs.STATS["replayed"] == 1 + 4 * (len(made) - 1)
    st = recs.stats(model.model)
    assert st["records"] == len(made) - 1
    assert st["states"] == {"replay": len(made) - 1}
    live = next(v[0] for v in segs.values() if isinstance(v, tuple))
    assert st["pool_bytes"] == real(live)["pool_bytes"] > 0
    assert st["replays"] > 0 and "plain_runs" in st and "opened" in st
    for p, g in zip(plain[0], got):
        np.testing.assert_array_equal(p, g)


def test_a_replaced_weight_drops_the_records(recs):
    """A weight replaced in place (``update``, a reload) with no
    invalidate: the records that froze it go at the next call."""
    ids = _ids(9, 35)

    def run(on: bool):
        model = _model()
        recs.on(on)
        cache = _start(model, ids, 20)
        logits = [_step(model, cache, ids, a, 3) for a in (20, 23, 26)]
        held = recs._HELD[0]
        norm = model.model.layers[1].input_layernorm
        norm.update({"weight": norm.weight * 2})
        logits.append(_step(model, cache, ids, 29, 3))
        dropped = recs._HELD[0]
        logits.append(_step(model, cache, ids, 32, 3))
        return logits, held, dropped, recs._HELD[0]

    plain = run(False)
    got = run(True)
    assert got[1] > 0 and got[2] == 0 and got[3] == got[1]
    for p, g in zip(plain[0], got[0]):
        np.testing.assert_array_equal(p, g)


@pytest.mark.parametrize("what", ["norm", "hc_head.fn", "hc_head.base",
                                  "new norm"])
def test_a_replaced_head_or_final_norm_drops_the_records(recs, what):
    """The last record ends in the head's mix and the final norm: their
    arrays, or a module put in the norm's place, replaced with no
    invalidate, drop the records at the next call."""
    ids = _ids(9, 35)

    def replace(model):
        inner = model.model
        if what == "norm":
            inner.norm.update({"weight": inner.norm.weight * 2})
        elif what == "new norm":
            norm = nn.RMSNorm(inner.norm.weight.shape[0],
                              eps=inner.norm.eps)
            norm.update({"weight": inner.norm.weight * 2})
            inner.norm = norm
        else:
            name = what.split(".")[1]
            head = inner.hc_head
            setattr(head, name, getattr(head, name) * 1.5)

    def run(on: bool):
        model = _model()
        recs.on(on)
        cache = _start(model, ids, 20)
        logits = [_step(model, cache, ids, a, 3) for a in (20, 23, 26)]
        held = recs._HELD[0]
        replace(model)
        logits.append(_step(model, cache, ids, 29, 3))
        dropped = recs._HELD[0]
        logits.append(_step(model, cache, ids, 32, 3))
        return logits, held, dropped

    plain = run(False)
    got = run(True)
    assert got[1] > 0 and got[2] == 0
    for p, g in zip(plain[0], got[0]):
        np.testing.assert_array_equal(p, g)


def test_with_a_lora_installed_the_steps_run_plain(recs):
    """A LoRA install drops the records; with an adapter under a layer the
    layouts run plain, since a record would freeze the adapter's slots."""
    from gmlx.load import adapter, modules

    path = "model.layers.1.self_attn.o_proj"
    mx.random.seed(11)
    lm = adapter.LoraModule(
        module_path=path, a=mx.random.normal((2, 32)).astype(mx.bfloat16),
        b=mx.random.normal((64, 2)).astype(mx.bfloat16), rank=2, scale=0.5)
    ids = _ids(10, 35)

    def run(on: bool):
        model = _model()
        recs.on(on)
        cache = _start(model, ids, 20)
        logits = [_step(model, cache, ids, a, 3) for a in (20, 23, 26)]
        plan = adapter.LoraAdapter(alpha=1.0, arch="hy_v4_flash",
                                   modules={path: lm})
        assert modules.install_lora_adapter(model, plan) == 1
        stats = dict(recs.STATS)
        logits += [_step(model, cache, ids, a, 3) for a in (29, 32)]
        return logits, model, stats

    plain, _, _ = run(False)
    got, model, before = run(True)
    assert before["replayed"] > 0
    assert recs.STATS["replayed"] == before["replayed"]
    assert recs.STATS["recorded"] == before["recorded"]
    assert recs._HELD[0] == 0 and _segs(model, 3) == "plain"
    for p, g in zip(plain, got):
        np.testing.assert_array_equal(p, g)


def _swap_alone(monkeypatch):
    """feeder_common.swapped_weights; the block it sets on the other
    recorded models of the process undone with the test."""
    from gmlx.stream.feeder_common import swapped_weights

    ink = sys.modules.get("gmlx.models.inkling2.records")
    if ink is not None:
        monkeypatch.setattr(ink, "_BLOCKED", [False])
    q4 = sys.modules.get("gmlx.models.qwen4_exp.model")
    if q4 is not None:
        monkeypatch.setattr(q4, "_VERIFY_BLOCKED", True)
    return swapped_weights


@pytest.mark.parametrize("at", [23, 26], ids=["recording", "replaying"])
def test_a_weight_swap_inside_a_call_turns_the_records_off(
        recs, monkeypatch, at):
    """Streamed experts swap a layer's weights inside its call
    (feeder_common.swapped_weights), here at layer 3 of the call that
    records or of one that replays: the rest of that call is built, none
    recorded or replayed, the model's next call releases its records, and
    the calls after run plain."""
    swapped_weights = _swap_alone(monkeypatch)
    ids = _ids(12, 35)
    seen = []

    def swap(i, h):
        if i == 3:
            seen.append((recs.STATS["recorded"], recs.STATS["replayed"],
                         recs._HELD[0]))
            with swapped_weights({}, {}):
                pass
        return h

    def run(on: bool):
        model = _model()
        recs.on(on)
        cache = _start(model, ids, 20)
        logits = [_step(model, cache, ids, a, 3) for a in range(20, at, 3)]
        hm._VERIFY_LAYER_HOOK = swap
        logits.append(_step(model, cache, ids, at, 3))
        hm._VERIFY_LAYER_HOOK = None
        held = recs._HELD[0]
        logits += [_step(model, cache, ids, a, 3)
                   for a in range(at + 3, 33, 3)]
        return logits, model, held

    plain, _, _ = run(False)
    recs._BLOCKED[0] = False
    seen.clear()
    got, model, held = run(True)
    [(recorded, replayed, at_swap)] = seen
    assert recorded > 0 and (replayed > 0) == (at == 26)
    assert recs.STATS["recorded"] == recorded
    assert recs.STATS["replayed"] == replayed
    assert held == at_swap > 0
    assert recs._HELD[0] == 0 and "_hy4_records" not in vars(model.model)
    for p, g in zip(plain, got):
        np.testing.assert_array_equal(p, g)


def test_a_swap_on_another_thread_leaves_a_replay_in_flight_alone(
        recs, monkeypatch):
    """A worker's swap blocks the records for the process while a model
    on another thread has read a record and not yet replayed it: that
    replay runs on its record, the rest of the call is built, and the
    model's next call releases its records. The model runs on its own
    thread, on the engine's thread-local stream, as a served one does."""
    from gmlx._vendor.mlx_lm.generate import generation_stream

    swapped_weights = _swap_alone(monkeypatch)
    model = _model()
    ids = _ids(13, 35)
    recs.on(False)
    plain = _decode(model, ids, 20, 3)[0]
    recs.on(True)
    real = records.replay_graph
    pause = [False]
    reached, swapped = threading.Event(), threading.Event()

    def paused(rec, ins):
        if pause[0]:
            pause[0] = False
            reached.set()
            swapped.wait(60)
        return real(rec, ins)

    monkeypatch.setattr(records, "replay_graph", paused)
    out: dict = {}

    def work():
        try:
            with mx.stream(generation_stream):
                cache = _start(model, ids, 20)
                got = [_step(model, cache, ids, a, 3) for a in (20, 23, 26)]
                out["before"] = (recs.STATS["replayed"], recs._HELD[0])
                pause[0] = True
                got.append(_step(model, cache, ids, 29, 3))
                out["after"] = (recs.STATS["replayed"], recs._HELD[0])
                got.append(_step(model, cache, ids, 32, 3))
                out["logits"] = got
        except Exception as e:  # noqa: BLE001 (the test reads it)
            out["error"] = e
            reached.set()

    worker = threading.Thread(target=work)
    worker.start()
    assert reached.wait(60)
    with swapped_weights({}, {}):
        pass
    swapped.set()
    worker.join(60)
    assert "error" not in out, out.get("error")
    replayed, held = out["before"]
    assert held > 0 and out["after"] == (replayed + 1, held)
    assert recs._HELD[0] == 0 and "_hy4_records" not in vars(model.model)
    for p, g in zip(plain, out["logits"]):
        np.testing.assert_array_equal(p, g)
