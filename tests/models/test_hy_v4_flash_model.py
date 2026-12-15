"""Hy4-flash model: hash, pooled selection and cache consistency on a tiny
random config."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from helpers import _real_apple_gpu, generation_streams_on_cpu
from mlx.utils import tree_flatten

import gmlx.models.hy_v4_flash.model as hf
from gmlx.models.hy_v4_flash.model import (
    EngramHash,
    Model,
    ModelArgs,
    rope_at,
    split_cache,
)



@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    # Exact fp32: the GPU's matmul precision varies with the chunk shape,
    # which hides a cache bug behind float noise on random weights. The
    # generators' streams too, which their modules made on the GPU.
    generation_streams_on_cpu(monkeypatch)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


N_LAYER = 6
SWA = [False, False, True, True, False, True]
VOCAB = 97
ENGRAM_LAYERS = [1, 4]
NGRAM, N_HEADS, HEAD_DIM = 3, 2, 8
COLS = (NGRAM - 1) * N_HEADS
PRIMES = [11, 13, 17, 19, 23, 29, 31, 37]
OFFSETS = list(np.concatenate([[0], np.cumsum(PRIMES)[:-1]]).astype(int))
# Two multipliers whose product with a mapped id passes 2**63, as two of
# the released model's do.
MULT = [(1 << 62) + 12345, 39690085502883, 24229915018165,
        19457948045719, (1 << 63) + 99, 84779352922315]


def _args(**kw) -> ModelArgs:
    base = dict(
        model_type="hy_v4_flash", vocab_size=VOCAB, hidden_size=32,
        intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=N_LAYER,
        num_attention_heads=[4 if s else 2 for s in SWA],
        q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8,
        qk_rope_head_dim=8, v_head_dim=8, n_routed_experts=8,
        num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1,
        rms_norm_eps=1e-5, hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0,
        sliding_window=6, sliding_window_pattern=SWA,
        rope_theta=1e7, rope_theta_swa=1e4, moe_latent_size=16,
        index_n_heads=2, index_head_dim=16, index_topk=8, index_kpool=4,
        index_select_tail=True, index_types=[not s for s in SWA],
        routed_scaling_factor=2.0, swiglu_limit=10.0,
        engram_layer_ids=ENGRAM_LAYERS, engram_max_ngram_size=NGRAM,
        engram_n_heads=N_HEADS, engram_head_dim=HEAD_DIM,
        engram_multipliers=MULT, engram_primes=PRIMES,
        engram_offsets=OFFSETS, engram_pad_id=VOCAB - 1,
        engram_token_map=[(7 * i + 3) % VOCAB for i in range(VOCAB)],
        engram_table_rows=int(OFFSETS[-1] + PRIMES[-1]),
    )
    base.update(kw)
    return ModelArgs(**base)


def _model(**kw) -> Model:
    mx.random.seed(7)
    model = Model(_args(**kw))
    # Random values for the raw arrays nn.Module init leaves at 0 or 1, so
    # every term of the forward is exercised.
    params = dict(tree_flatten(model.parameters()))
    upd = [(k, mx.random.normal(v.shape, scale=0.5).astype(v.dtype))
           for k, v in params.items()]
    model.load_weights(upd)
    mx.eval(model.parameters())
    return model


def test_rope_at_matches_the_rope_module():
    x = mx.random.normal((1, 2, 5, 8))
    ref = nn.RoPE(8, traditional=True, base=1e7)(x, offset=11)
    got = rope_at(x, mx.arange(11, 16), 1e7)
    assert mx.allclose(ref, got, atol=1e-5).item()


def _hash_reference(args: ModelArgs, ids: list[int]) -> np.ndarray:
    tmap = args.engram_token_map
    pad = tmap[args.engram_pad_id]
    n_e = len(args.engram_layer_ids)
    out = np.zeros((len(ids), n_e, COLS), dtype=np.int64)
    mask = (1 << 64) - 1
    for i in range(len(ids)):
        toks = [tmap[ids[i - s]] if i - s >= 0 else pad
                for s in range(NGRAM)]
        for e in range(n_e):
            mult = args.engram_multipliers[e * NGRAM:(e + 1) * NGRAM]
            rolling = (toks[0] * mult[0]) & mask
            for o in range(1, NGRAM):
                rolling ^= (toks[o] * mult[o]) & mask
                for h in range(N_HEADS):
                    col = (o - 1) * N_HEADS + h
                    out[i, e, col] = (rolling % PRIMES[e * COLS + col]
                                      + OFFSETS[e * COLS + col])
    return out


def test_hash_is_the_uint64_reference_in_one_call_and_across_calls():
    args = _args()
    ids = [int(v) for v in np.random.default_rng(0).integers(0, VOCAB, 23)]
    want = _hash_reference(args, ids)
    h = EngramHash(args)
    got, live, _ = h(mx.array([ids]), None)
    assert np.array_equal(np.array(got[0]), want)
    assert bool(live.all().item())
    # Fed in pieces, the history carries the look-back.
    hist, parts = None, []
    for a, b in ((0, 1), (1, 9), (9, 10), (10, 23)):
        part, _, hist = h(mx.array([ids[a:b]]), hist)
        parts.append(np.array(part[0]))
    assert np.array_equal(np.concatenate(parts), want)


def test_a_token_with_no_map_entry_is_masked_and_reads_as_pad_later():
    args = _args()
    ids = [5, 9, 20, 31, 44]
    unmapped = list(args.engram_token_map)
    unmapped[20] = EngramHash.DEAD
    h = EngramHash(_args(engram_token_map=unmapped))
    got, live, _ = h(mx.array([ids]), None)
    assert np.array(live[0]).tolist() == [True, True, False, True, True]
    # The reference with the dead token's mapped id replaced by the pad id.
    tmap = list(args.engram_token_map)
    tmap[20] = tmap[args.engram_pad_id]
    want = _hash_reference(_args(engram_token_map=tmap), ids)
    assert np.array_equal(np.array(got[0]), want)


def _logits(model, ids, splits):
    cache = model.make_cache()
    outs, a = [], 0
    for b in splits:
        outs.append(model(mx.array([ids[a:b]]), cache))
        mx.eval(outs[-1], [c.state for c in cache])
        a = b
    return mx.concatenate(outs, axis=1)


@pytest.mark.parametrize("sparse", [True, False])
def test_chunked_prefill_and_decode_match_one_pass(sparse, monkeypatch):
    if not sparse:
        monkeypatch.setenv("GMLX_HY4_SPARSE_DISABLE", "1")
    model = _model()
    ids = [int(v) for v in np.random.default_rng(1).integers(0, VOCAB, 41)]
    one = _logits(model, ids, [41])
    # A prefill in uneven chunks, then single-token decode steps.
    split = _logits(model, ids, [5, 18, 19, 30] + list(range(31, 42)))
    assert mx.allclose(one, split, atol=1e-4, rtol=1e-4).item()


def test_a_table_that_reads_by_slot_gives_the_one_gather_logits():
    model = _model()
    ids = [int(v) for v in np.random.default_rng(2).integers(0, VOCAB, 23)]
    splits = [9, 20, 21, 22, 23]
    want = _logits(model, ids, splits)
    table = model.model.engram_embed
    shapes = []

    class BySlot:
        """The file-backed table's face: no gather of every slot at once."""

        def rows_by_slot(self, x):
            shapes.append(tuple(x.shape))
            return [table(x[:, :, s]) for s in range(x.shape[2])]

    model.model.engram_embed = BySlot()
    got = _logits(model, ids, splits)
    assert shapes == [(1, n, len(ENGRAM_LAYERS), COLS) for n in (9, 11, 1, 1, 1)]
    assert mx.array_equal(got, want)


def _held_table(table):
    """The file-backed table's face over ``table``, holding the rows of
    one call: the chunk widths it was asked to hold, and per read whether
    the held rows were this call's."""
    held, served = [], []

    class Held:
        ahead = None

        def hold_ahead(self, x):
            held.append(x.shape[1])
            self.ahead = x

        def rows_by_slot(self, x):
            ahead, self.ahead = self.ahead, None
            n = x.shape[1]
            served.append(ahead is not None and n <= ahead.shape[1]
                          and mx.array_equal(x, ahead[:, :n]).item())
            return [table(x[:, :, s]) for s in range(x.shape[2])]

    return Held(), held, served


def test_a_planned_chunk_reads_its_rows_during_the_chunk_before():
    model = _model()
    ids = [int(v) for v in np.random.default_rng(3).integers(0, VOCAB, 30)]
    splits = [8, 16, 21, 29, 30]
    want = _logits(model, ids, splits)
    model.model.engram_embed, held, served = _held_table(
        model.model.engram_embed)
    cache, outs, lo = model.make_cache(), [], 0
    for hi in splits:
        # As a prefill loop plans: a step of 8, the last token no chunk's.
        rest = len(ids) - hi - 1
        if rest >= 1:
            model.table_rows_ahead(
                mx.array([ids[hi:hi + min(8, rest)]]), hi - lo)
        outs.append(model(mx.array([ids[lo:hi]]), cache))
        mx.eval(outs[-1], [c.state for c in cache])
        lo = hi
    got = mx.concatenate(outs, axis=1)
    # Chunks of 8, 8, 5 (short of its plan), 8, then the last token.
    assert held == [8, 8, 8]
    assert served == [False, True, True, True, False]
    assert mx.array_equal(got, want)

    # A plan for a call of another length is dropped, not read.
    model.table_rows_ahead(mx.array([ids[:4]]), 7)
    model(mx.array([ids[:3]]), model.make_cache())
    assert held == [8, 8, 8]


def test_generate_reads_each_chunk_s_rows_a_chunk_ahead(monkeypatch):
    # The prefill loop of run and chat: every chunk after the first finds
    # its rows held, and the token it keeps for the first step reads its
    # own.
    from gmlx._vendor.mlx_lm.generate import generate_step

    model = _model()
    ids = [int(v) for v in np.random.default_rng(4).integers(0, VOCAB, 30)]

    def first_token():
        return next(generate_step(mx.array(ids), model, max_tokens=1,
                                  prefill_step_size=8))[0]

    want = first_token()
    model.model.engram_embed, held, served = _held_table(
        model.model.engram_embed)
    assert first_token() == want
    # Chunks of 8, 8, 8, 5, then the decode steps.
    assert held == [8, 8, 5]
    assert served[:4] == [False, True, True, True] and not any(served[4:])

    monkeypatch.setenv("GMLX_TABLE_READAHEAD", "0")
    del held[:], served[:]
    assert first_token() == want
    assert held == [] and not any(served)


def test_a_deep_prefill_chunk_is_sized_by_the_pooled_scores(monkeypatch):
    # The server sizes each prefill chunk by the score transient. A head
    # count per layer failed that sizing, and the dense model (64 heads
    # against the whole depth) would cut a 128k-deep chunk to a few rows.
    import gmlx.gen.prefill_decay as pd
    import gmlx.models.hy_v4_flash.model as hy

    assert pd._SCORE_PROFILES["hy_v4_flash"] is hy._prefill_score_profile
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "6")
    model = _model()
    cache = model.make_cache()
    kpool = model.args.index_kpool
    heads = pd.score_heads(model.args)
    assert heads == max(model.args.num_attention_heads)

    # The ops path: 512 queries at a time, every indexer head in fp32.
    ops = pd.resolve_score_profile(model, cache)
    assert ops == pd.ScoreTransientProfile(
        heads=model.args.index_n_heads + 1, bytes_per_elem=4,
        depth_divisor=kpool, rows=512)
    # kq's chunk kernel: one score per query and pool.
    monkeypatch.setattr(hy, "_kq_indexer_kernels", lambda: (None, None))
    monkeypatch.setattr(hy, "_kq_indexer_chunk_kernel", lambda: object())
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
    kq = pd.resolve_score_profile(model, cache)
    assert kq == pd.ScoreTransientProfile(
        heads=1, bytes_per_elem=4, depth_divisor=kpool)

    depth = 131072
    for prof in (ops, kq):
        assert pd.decayed_step(2048, depth, 64, profile=prof) == 2048
    assert pd.decayed_step(2048, depth, 64) < 512
    assert pd.score_transient_bytes(model, cache, depth) < 0.5e9


def _pending_nodes(arrays) -> int:
    """Primitive nodes not yet evaluated behind ``arrays``."""
    import io

    f = io.StringIO()
    mx.export_to_dot(f, *[a for a in arrays if a is not None])
    return f.getvalue().count("shape=rectangle")


def _decode_pending(model, rows):
    """A prefill, then steps of ``rows`` tokens with only the logits
    evaluated, as a decode loop does. Returns each step's logits, the
    pending nodes behind the pools and the value slots after each step,
    and the cache state at the end."""
    ids = [int(v) for v in np.random.default_rng(5).integers(0, VOCAB, 64)]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:5]]), cache), [c.state for c in cache])
    logits, pools, values, a = [], [], [], 5
    for _ in range(24 // rows):
        out = model(mx.array([ids[a:a + rows]]), cache)
        mx.eval(out)
        logits.append(np.array(out))
        a += rows
        kv = [split_cache(c)[0] for c in cache]
        pool = [split_cache(c)[1] for c in cache]
        pools.append(_pending_nodes(
            [t for p in pool if p is not None for t in p.state]))
        values.append(_pending_nodes([c.values for c in kv]))
    assert a <= 64
    state = [np.array(x) for _, x in tree_flatten([c.state for c in cache])
             if isinstance(x, mx.array)]
    return logits, pools, values, state


@pytest.mark.parametrize("rows", [1, 3])
def test_a_step_leaves_no_cache_write_to_grow_unevaluated(monkeypatch, rows):
    # Below the selection width no step reads the indexer's pool, and no
    # step reads a value slot. Evaluating only each step's logits, as a
    # decode loop does, must leave neither write's graph growing with
    # every step until the next full eval: the value slots drop their
    # write, and the pool is evaluated a step later. A step of 3 rows is a
    # verify block's form.
    import gmlx.models.hy_v4_flash.model as hf

    model = _model(index_topk=64)
    logits, pools, values, state = _decode_pending(model, rows)
    half = len(pools) // 2
    # A pooled row lands every 4 keys, so the count cycles; it must not
    # climb.
    assert max(pools[half:]) <= max(pools[:half]), pools
    assert set(values) == {0}, values
    # The path that leaves the pool to the full eval: same logits, same
    # cache state, bit for bit.
    monkeypatch.setattr(hf, "_keep_writes", lambda *a: None)
    logits0, pools0, values0, state0 = _decode_pending(model, rows)
    assert len(logits0) == len(logits) and len(state0) == len(state)
    for x, y in zip(logits + state, logits0 + state0):
        assert x.shape == y.shape and np.array_equal(x, y)
    # That path does leave it growing.
    assert pools0[-1] > max(pools0[:half]), pools0


@pytest.mark.parametrize("rows", [1, 3])
def test_a_step_that_scores_the_pool_hangs_nothing(monkeypatch, rows):
    # Past the selection width the indexer scores its pool every step, so
    # the pool's writes are read: hanging them would only hold each pool
    # buffer a step longer, and the next step's pool write could then copy
    # the whole pool. Below the width the pool hangs, and the value slot
    # never does: its write is dropped.
    import gmlx.models.hy_v4_flash.model as hf

    hung = []
    real = hf.depends_keys

    def spy(cache, deps):
        hung.append({id(d) for d in deps})
        return real(cache, deps)

    monkeypatch.setattr(hf, "depends_keys", spy)
    model = _model()
    topk = model.args.index_topk
    ids = [int(v) for v in np.random.default_rng(6).integers(0, VOCAB, 40)]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:2]]), cache), [c.state for c in cache])
    a, below, past = 2, 0, 0
    while a + rows <= 26:
        hung.clear()
        mx.eval(model(mx.array([ids[a:a + rows]]), cache))
        deps = set().union(*hung)
        parts = [split_cache(c) for c in cache]
        pool = {id(t) for _, p in parts if p is not None
                for t in p.stored_arrays if t is not None}
        assert pool
        if a + rows <= topk:
            assert deps == pool
            below += 1
        else:
            assert not hung
            past += 1
        a += rows
    assert below and past


def _held(cache):
    """What the caches hold, as numpy arrays: the keys of a key cache and
    the whole state of a pool or the token history, and the widths of the
    value slots."""
    from gmlx.cache.kv_cache import KVCache, RotatingKVCache

    held, widths = [], set()
    for entry in cache:
        for c in getattr(entry, "caches", None) or (entry,):
            if isinstance(c, (KVCache, RotatingKVCache)):
                held.append(np.array(c.state[0]))
                widths.add(c.values.shape[-1])
            else:
                held += [np.array(x) for _, x in tree_flatten(c.state)
                         if isinstance(x, mx.array)]
    return held, widths


def _resume(model, cache, ids, rows=1):
    """The logits of steps of ``rows`` tokens over ``ids`` from ``cache``,
    then what the caches hold (``_held``)."""
    logits = [np.array(model(mx.array([ids[a:a + rows]]), cache))
              for a in range(0, len(ids), rows)]
    held, widths = _held(cache)
    return logits + held, widths


@pytest.mark.parametrize("rows", [1, 3])
def test_empty_value_slots_give_the_logits_and_caches_of_a_zero_column(
        monkeypatch, rows):
    # Nothing reads a value slot. Zero width gives the logits and caches
    # the one zero column the slots held before gave, bit for bit, through
    # a prefill chunk wider than a verify block and steps past the
    # selection width and around the sliding window.
    import gmlx.models.hy_v4_flash.model as hf

    ids = [int(v) for v in np.random.default_rng(7).integers(0, VOCAB, 40)]

    def run(model):
        cache = model.make_cache()
        first = np.array(model(mx.array([ids[:12]]), cache))
        got, widths = _resume(model, cache, ids[12:12 + 8 * rows], rows)
        return [first] + got, widths

    model = _model()
    got, widths = run(model)
    monkeypatch.setattr(
        hf, "_zero_values",
        lambda B, L, dtype: mx.zeros((B, 1, L, 1), dtype=dtype))
    want, widths1 = run(model)
    assert widths == {0} and widths1 == {1}
    assert len(got) == len(want)
    for x, y in zip(got, want):
        assert x.shape == y.shape and np.array_equal(x, y)


def test_with_sparse_attention_off_the_pool_still_evaluates_a_step_later(
        monkeypatch):
    # GMLX_HY4_SPARSE_DISABLE=1 drops each selection unread, so past the
    # selection width too no step reads the pool, and its writes must be
    # evaluated a step later rather than grow until the next full eval.
    monkeypatch.setenv("GMLX_HY4_SPARSE_DISABLE", "1")
    model = _model()
    _, pools, _, _ = _decode_pending(model, 1)
    half = len(pools) // 2
    assert max(pools[half:]) <= max(pools[:half]), pools


def test_a_sliding_window_layer_holds_its_window_alone(monkeypatch):
    model = _model()
    ids = [int(v) for v in np.random.default_rng(4).integers(0, VOCAB, 41)]
    splits = [30] + list(range(31, 42))
    cache = model.make_cache()
    outs, a = [], 0
    for b in splits:
        outs.append(model(mx.array([ids[a:b]]), cache))
        mx.eval(outs[-1], [c.state for c in cache])
        a = b
    window = model.args.sliding_window
    for i, swa in enumerate(SWA):
        rows = split_cache(cache[i])[0].state[0].shape[2]
        assert rows == (window if swa else 41), i
    # The same steps over caches that keep every key.
    monkeypatch.setenv("GMLX_HY4_SWA_ROLL", "0")
    full = _logits(model, ids, splits)
    rolled = mx.concatenate(outs, axis=1)
    assert mx.allclose(rolled, full, atol=1e-4, rtol=1e-4).item()


def test_the_config_prices_the_windows_of_the_caches_it_builds():
    """The boot table and the prefix pool price each layer from the
    config, where sliding_window_pattern holds a flag per layer; live
    admission reads the caches. The full layers grow to the full depth,
    where the config priced every layer at the window."""
    from types import SimpleNamespace

    from gmlx.serve import mem_preflight as mp

    args = _args()
    model = Model(args)
    priced = mp.config_geometry(args)
    assert [g.window for g in priced] == [6 if s else None for s in SWA]
    held = SimpleNamespace(config=args)
    assert priced == mp.stack_geometry(held, model.make_cache())


def test_the_selection_binds_past_the_key_budget():
    # 41 tokens against an 8-key budget: the sparse forward must differ
    # from the dense one, and agree with it up to the budget.
    import os

    model = _model()
    ids = [int(v) for v in np.random.default_rng(2).integers(0, VOCAB, 41)]
    sparse = _logits(model, ids, [41])
    os.environ["GMLX_HY4_SPARSE_DISABLE"] = "1"
    try:
        dense = _logits(model, ids, [41])
    finally:
        del os.environ["GMLX_HY4_SPARSE_DISABLE"]
    assert not mx.allclose(sparse[:, -1], dense[:, -1], atol=1e-4).item()
    short = _logits(model, ids[:8], [8])
    assert mx.allclose(short, dense[:, :8], atol=1e-4, rtol=1e-4).item()
    assert mx.allclose(short, sparse[:, :8], atol=1e-4, rtol=1e-4).item()


def _layer_positions(offset, L, start, n, window, r, picks):
    """The window mask and pool groups as each layer built them."""
    q_pos = offset + mx.arange(L)
    key_pos = start + mx.arange(n)
    mask = key_pos <= q_pos[:, None]
    if window:
        mask = mask & (key_pos >= (q_pos - window + 1)[:, None])
    elif picks:
        mask = mask & (key_pos >= (q_pos // r * r)[:, None])
    own = (q_pos // r)[None, :, None] if picks else None
    return mask, own


@pytest.mark.parametrize("window,picks", [(512, False), (6, False),
                                          (0, True), (0, False)])
def test_a_verify_block_s_positions_are_each_layer_s(window, picks):
    # One pair a call for every layer of a kind: the values each layer
    # computed for itself, across window edges, pool group edges and a
    # rolled cache's restore.
    r = 4
    for offset in (1, 3, 4, 7, 511, 512, 513, 1027, 16381):
        for L in (2, 5, 8):
            if window:
                first = max(0, offset + 1 - window)
            elif picks:
                first = offset // r * r
            else:
                first = 0
            for base in sorted({0, first, max(0, first - 3), first + 1}):
                start = max(first, base)
                n = offset + L - start
                got = hf._step_positions(offset, L, start, n, window, r,
                                         picks)
                want = _layer_positions(offset, L, start, n, window, r, picks)
                assert got[0].dtype == mx.bool_ and got[0].shape == (L, n)
                np.testing.assert_array_equal(np.array(got[0]),
                                              np.array(want[0]))
                if picks:
                    assert got[1].dtype == mx.int32
                    np.testing.assert_array_equal(np.array(got[1]),
                                                  np.array(want[1]))
                else:
                    assert got[1] is None


def _old_step(attn, q, kv, sel, offset: int, base: int):
    """The kernel call of a verify step with the masks and pool groups
    each layer built for itself (``_layer_positions``) and the picked rows
    from ops."""
    kernel = hf._kq_tail_kernel("sdpa_sparse_decode")
    B, _, L, _ = q.shape
    r = attn.kpool
    if attn.window:
        start = max(0, offset + 1 - attn.window)
    elif sel is not None:
        start = offset // r * r
    else:
        start = 0
    start = max(start, base)
    lo = start - base
    win = kv[:, :, lo:]
    mask, own = _layer_positions(offset, L, start, kv.shape[2] - lo,
                                 attn.window, r, sel is not None)
    if sel is not None:
        pos = (sel[..., None] * r + mx.arange(r)).reshape(B, L, -1)
        seen = mx.broadcast_to((sel < own)[..., None],
                               sel.shape + (r,)).reshape(B, L, -1)
        idx, pool = mx.where(seen, pos, -1).astype(mx.int32), kv[:, 0]
    else:
        idx, pool = mx.full((B, L, 1), -1, dtype=mx.int32), win[:, 0, :1]
    return kernel(q, win, pool, idx, attn.scale,
                  sinks=attn.sinks.astype(q.dtype), win_mask=mask,
                  score_tail=64)


@pytest.mark.parametrize("L", [2, 5])
def test_a_verify_step_reads_the_rows_its_positions_name(L):
    # _step_raw's use of the shared positions on kq's kernel, at the
    # released latent and rope widths: a rolled window layer (its cache
    # starts past 0, its window past that), a sparse layer past the key
    # budget and one with no picks, under the budget and past it. Bits
    # against the kernel given each layer's own masks.
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    mx.set_default_device(mx.gpu)
    model = _model(kv_lora_rank=512, qk_rope_head_dim=64)
    kernel = hf._kq_tail_kernel("sdpa_sparse_decode")
    win_at = model.layers[SWA.index(True)].self_attn
    sparse_at = model.layers[0].self_attn
    assert win_at.window and not sparse_at.window
    if not sparse_at._kq_ok(kernel, mx.zeros((1,), dtype=mx.bfloat16)):
        pytest.skip("kq's sparse decode kernel is unavailable")
    rng = np.random.default_rng(L)

    def step(attn, offset, base, picks):
        rows = offset + L - base
        q = mx.random.normal((1, attn.num_heads, L, 576)).astype(mx.bfloat16)
        kv = mx.random.normal((1, 1, rows, 576)).astype(mx.bfloat16)
        sel = None
        if picks:
            own = (offset + np.arange(L)) // attn.kpool
            s = rng.integers(0, own.max() + 3, (1, L, 8))
            s[..., 0], s[..., -1] = own - 1, own
            sel = mx.array(s.astype(np.int32))
        got = attn._step_raw(q, kv, sel, offset, base)
        want = _old_step(attn, q, kv, sel, offset, base)
        np.testing.assert_array_equal(np.array(got.view(mx.uint16)),
                                      np.array(want.view(mx.uint16)))

    def held():
        return hf._step_positions.cache_info().currsize

    hf._step_positions.cache_clear()
    # Up to the key budget with no picks yet (a short chat): held, one
    # pair for every layer of the kind.
    step(sparse_at, 8 - L, 0, False)
    assert held() == 1
    # No window and no picks past the budget plus the block: built for
    # the call, never held.
    assert 20 + L > sparse_at.held_rows
    step(sparse_at, 20, 0, False)
    assert held() == 1
    step(win_at, 41, 33, False)
    assert held() == 2
    step(sparse_at, 46, 0, True)


def test_the_kernel_s_sinks_follow_a_weight_load():
    model = _model()
    attn = model.layers[0].self_attn
    def bits(a):
        return np.array(a.view(mx.uint16))

    first = attn._sinks_as(mx.bfloat16)
    # Held evaluated: no thread holds a lazy cast.
    assert _pending_nodes([first]) == 0
    np.testing.assert_array_equal(bits(first),
                                  bits(attn.sinks.astype(mx.bfloat16)))
    assert attn._sinks_as(mx.bfloat16) is first
    model.load_weights([("model.layers.0.self_attn.sinks",
                         attn.sinks + 1.0)], strict=False)
    np.testing.assert_array_equal(bits(attn._sinks_as(mx.bfloat16)),
                                  bits(attn.sinks.astype(mx.bfloat16)))
    assert not any("_sinks_held" in k
                   for k, _ in tree_flatten(model.parameters()))


def test_sparse_keys_are_the_reference_set():
    # Brute force over one query: top (budget / kpool - 1) pools that end
    # before the query's group, plus the group up to the query.
    model = _model()
    attn = model.layers[0].self_attn
    r, select_k = 4, 8 // 4 - 1
    for q_abs in (9, 10, 11, 12, 20):
        sel = mx.array([[q_abs // r - 1][:select_k]])
        tok, keep = attn._sparse_keys(sel, q_abs, 1)
        got = sorted(int(t) for t, k in zip(np.array(tok[0]),
                                            np.array(keep[0])) if k)
        pool = q_abs // r - 1
        want = list(range(pool * r, pool * r + r)) + list(
            range(q_abs // r * r, q_abs + 1))
        assert got == want
        mask = attn._sparse_mask(sel[None], q_abs, 1, q_abs + 1)
        assert sorted(np.flatnonzero(np.array(mask[0, 0])).tolist()) == want


def test_gathered_sparse_chunk_matches_the_masked_dense_form():
    # The chunk path gathers each query's keys; the same selection as a
    # visibility mask over every key is the reference.
    model = _model()
    attn = model.layers[0].self_attn
    B, L, S, offset = 1, 23, 37, 14
    H, R = attn.num_heads, attn.kv_lora_rank
    q_nope = mx.random.normal((B, H, L, attn.qk_nope_head_dim))
    q_pe = mx.random.normal((B, H, L, attn.qk_rope_head_dim))
    latent = mx.random.normal((B, 1, S, R))
    k_pe = mx.random.normal((B, 1, S, attn.qk_rope_head_dim))
    n_pool = S // attn.kpool
    # Distinct pools per query, as a top-k hands out.
    rng = np.random.default_rng(3)
    sel = mx.array(np.stack([[rng.permutation(n_pool)[:3]
                              for _ in range(L)]]).astype(np.int32))
    got = attn._sparse_prefill(q_nope, q_pe, latent, k_pe, sel, offset)
    mask = attn._sparse_mask(sel, offset, L, S)[:, None]
    want = attn._attend(q_nope, q_pe, latent, k_pe, mask)
    assert mx.allclose(got, want, atol=1e-4, rtol=1e-4).item()


def test_window_keys_from_the_dequantized_stack_match_the_gather(monkeypatch):
    """A prefill chunk's per-head keys: the K-quant stack dequantized and
    multiplied in one matmul, against kq's untransposed gather."""
    kq = pytest.importorskip("mlx_kquant")
    from mlx_kquant.nn import KQuantMultiLinear

    from gmlx.models.hy_v4_flash.model import _head_keys

    heads, nope, rank, rows = 4, 64, 96, 37
    mx.random.seed(3)
    wire = kq.quantize(
        mx.random.normal((heads * rank, nope)) * 0.05, "q8_0")
    wire = wire[0] if isinstance(wire, (list, tuple)) else wire
    emb = KQuantMultiLinear(nope, rank, heads, "q8_0")
    emb.weight = wire.reshape(heads, rank, -1)
    latent = mx.random.normal((2, 1, rows, rank)).astype(mx.bfloat16)

    want = np.array(emb(latent, transpose=False).astype(mx.float32))
    got = _head_keys(emb, latent)
    assert got.shape == (2, heads, rows, nope) and got.dtype == mx.bfloat16
    # The matmul reads the weights rounded to bf16, the gather exact.
    np.testing.assert_allclose(
        np.array(got.astype(mx.float32)), want, rtol=0,
        atol=0.02 * np.abs(want).max())

    monkeypatch.setenv("GMLX_HY4_KEYS_DENSE", "0")
    np.testing.assert_array_equal(
        np.array(_head_keys(emb, latent).astype(mx.float32)), want)


# The released file's tensor names, by the parts a block is made of.
_ATTN_TENSORS = (
    "attn_gate", "attn_k_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_norm",
    "attn_output", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_sinks",
    "attn_v_b", "ffn_norm", "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
    "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale", "post_attention_norm",
    "post_ffw_norm")
_DENSE_TENSORS = ("ffn_down", "ffn_gate", "ffn_up")
_MOE_TENSORS = (
    "ffn_down_exps", "ffn_down_shexp", "ffn_gate_exps", "ffn_gate_inp",
    "ffn_gate_shexp", "ffn_routed_down", "ffn_routed_up", "ffn_up_exps",
    "ffn_up_shexp")
_INDEXER_TENSORS = (
    "indexer.attn_k", "indexer.attn_q_b", "indexer.k_norm", "indexer.proj",
    "indexer_compressor_ape", "indexer_compressor_gate",
    "indexer_compressor_norm", "indexer_compressor_value")
_ENGRAM_TENSORS = (
    "engram_gate", "engram_hc_scale", "engram_kv", "engram_kv_b",
    "engram_lookup_norm", "engram_pre_gamma")
_GLOBAL_TENSORS = (
    "output", "output_hc_base", "output_hc_fn", "output_hc_scale",
    "output_norm", "token_embd", "per_layer_token_embd")


def test_the_file_s_tensor_names_fill_the_model_and_nothing_else():
    """Every kind of block the released file has: the dense first block,
    sparse and window blocks with and without engram, and the draft block
    after the trunk, which a load without MTP drops."""
    from gmlx.load.wire import remap_arrays

    # Engram on a sparse layer (1) and on a window layer (3), as blocks 1
    # and 11 of the file.
    args = _args(engram_layer_ids=[1, 3])
    model = Model(args)
    params = {k for k, _ in tree_flatten(model.parameters())}

    names = [f"{t}.weight" for t in _GLOBAL_TENSORS]
    for i in range(N_LAYER):
        parts = _ATTN_TENSORS + (_DENSE_TENSORS if i == 0 else _MOE_TENSORS)
        if not SWA[i]:
            parts += _INDEXER_TENSORS
        if i in (1, 3):
            parts += _ENGRAM_TENSORS
        names += [f"blk.{i}.{t}.weight" for t in parts]
        if i:
            names.append(f"blk.{i}.exp_probs_b.bias")
    trunk = len(names)
    draft = _ATTN_TENSORS[:12] + _ATTN_TENSORS[18:] + _MOE_TENSORS \
        + _INDEXER_TENSORS
    names += [f"blk.{N_LAYER}.{t}.weight" for t in draft]
    names.append(f"blk.{N_LAYER}.exp_probs_b.bias")
    block = len(names) - trunk
    # The draft block's own four, which only the MTP load reads.
    nextn = [f"blk.{N_LAYER}.nextn.{t}.weight" for t in (
        "eh_proj", "enorm", "hnorm", "shared_head_norm")]

    weights, _, stats = remap_arrays(
        {n: mx.zeros((4, 4)) for n in names + nextn}, {}, "hy_v4_flash",
        n_head=2, n_head_kv=1)
    assert stats["mapped"] == len(names) and stats["failed"] == 0
    assert stats["skipped"] == len(nextn)
    kept = set(model.sanitize(weights))
    assert len(weights) - len(kept) == block
    assert kept == params, (
        f"only in the file: {sorted(kept - params)}; only in the model: "
        f"{sorted(params - kept)}")


def _serve_generator(lm, n):
    """A greedy batch generator of ``n`` tokens a request, built through
    the serve's init (gmlx.spec.engine)."""
    import importlib
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    return ar.BatchGenerator(lm, proc, max_tokens=n,
                             sampler=lambda x: mx.argmax(x, axis=-1))


def _requests(lm, prompts, n, join_at=3, cancel_at=None):
    """Each request's tokens, ``prompts[0]`` first and the rest arriving at
    step ``join_at`` (0: with it), and the widest decode batch.
    ``cancel_at``: the step after which the first request is cancelled."""
    gen = _serve_generator(lm, n)
    uids, out, widest, step = [], {}, 0, 0

    def insert(p):
        uids.extend(gen.insert([p], n, prompt_kwargs=[
            {"inputs_embeds": lm.input_embeds(mx.array([p]))}]))
    try:
        for p in prompts if join_at == 0 else prompts[:1]:
            insert(p)
        while gen.has_work:
            for r in gen.next()[1]:
                out.setdefault(r.uid, []).append(int(r.token))
            if gen._generation_batch is not None:
                widest = max(widest, len(gen._generation_batch.uids))
            step += 1
            if step == join_at:
                for p in prompts[1:]:
                    insert(p)
            if step == cancel_at:
                assert gen.remove(uids[0])
    finally:
        gen.close()
    return [out.get(u, []) for u in uids], widest


def _install_serve(monkeypatch):
    # The serve's generator init and its admission's cache extend
    # (gmlx.cache.apc_pooling), each put back after the test.
    import importlib

    from gmlx.cache.apc_pooling import install_batched_cachelist_admission
    from gmlx.spec import engine

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    monkeypatch.delenv("GMLX_DECODE_BATCH", raising=False)
    monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
    monkeypatch.setattr(ar.BatchGenerator, "__init__",
                        ar.BatchGenerator.__init__)
    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    engine._install_apc_manager_stash()
    install_batched_cachelist_admission()


# Prompts past the selection width (8 keys), one below it, and lengths off
# the pool size, so a batch holds rows that pick pools beside one that
# reads its whole context, and rows that pool on different steps.
_PROMPTS = ([3, 9, 4, 7, 1, 11, 2, 6, 5, 12, 10, 13, 8, 4, 9, 3, 1, 7, 2, 6, 11],
            [5, 2, 8],
            [6, 1, 9, 12, 4, 3, 10, 2, 7, 5, 8, 11, 13, 1],
            [2, 7, 11, 3, 8, 13, 5, 9, 1, 4, 12, 6, 10, 3, 7, 2, 9, 5, 11, 8,
             1, 6, 4, 13, 12, 10, 3, 2, 8])


@pytest.mark.parametrize("n_requests", [2, 4])
@pytest.mark.parametrize("join_at", [1, 3])
def test_concurrent_requests_batch_and_each_decodes_as_alone(
        monkeypatch, n_requests, join_at):
    # The attention and the indexer read one offset per call, so a second
    # request joining the first's decode batch failed the batch's first
    # step, and the serve held Hy4-flash to one request at a time. Each
    # row now reads its own window, pools and picks: the requests share
    # the batch and each decodes the tokens it decodes alone.
    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.serve.decode_batch import decode_batch

    _install_serve(monkeypatch)
    lm = TextOnlyModel(_model()).language_model
    prompts = list(_PROMPTS[:n_requests])
    alone = [_requests(lm, [p], 10)[0][0] for p in prompts]
    both, widest = _requests(lm, prompts, 10, join_at=join_at)
    assert both == alone and widest == n_requests
    flash = _serve_generator(lm, 6)
    try:
        assert flash.completion_batch_size == decode_batch() > 1
    finally:
        flash.close()


def test_requests_that_arrive_together_prefill_one_at_a_time(monkeypatch):
    # A decode batch wider than the prompt batch let the serve prefill
    # requests that arrived together as one batch, whose cache the
    # indexer layers refuse to build, and the step failed.
    from gmlx.models.vlm_text_only import TextOnlyModel

    _install_serve(monkeypatch)
    monkeypatch.setenv("GMLX_DECODE_BATCH", "16")
    lm = TextOnlyModel(_model()).language_model
    prompts = list(_PROMPTS)
    alone = [_requests(lm, [p], 8)[0][0] for p in prompts]
    together, widest = _requests(lm, prompts, 8, join_at=0)
    assert together == alone and widest == len(prompts)


def test_two_requests_together_prefill_alone_then_decode_as_two(monkeypatch):
    # The indexer layers refuse a prompt batch's cache, so each request
    # prefills as a batch of one row, and the two rows then decode as one
    # batch of 2. The model answers the cache probe once: a later
    # generator does not build its caches again.
    import importlib

    from gmlx.models.vlm_text_only import TextOnlyModel

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    _install_serve(monkeypatch)
    monkeypatch.setenv("GMLX_DECODE_BATCH", "16")
    lm = TextOnlyModel(_model()).language_model
    widths = []
    build = ar.BatchGenerator._build_mixed_prompt_batch

    def spy(self, sequences):
        widths.append(len(sequences))
        return build(self, sequences)
    monkeypatch.setattr(ar.BatchGenerator, "_build_mixed_prompt_batch", spy)
    makes = []
    make = lm.make_cache
    monkeypatch.setattr(lm, "make_cache",
                        lambda *a, **k: makes.append(1) or make(*a, **k))
    prompts = [_PROMPTS[0], _PROMPTS[2]]
    _, widest = _requests(lm, prompts, 6, join_at=0)
    assert widths == [1, 1] and widest == 2
    probes = len(makes)
    _serve_generator(lm, 6).close()
    assert len(makes) == probes


@pytest.mark.skipif(not _real_apple_gpu(),
                    reason="the generation streams sit on the CPU under "
                           "KQUANT_FORCE_CPU, and bf16 needs the Metal device")
def test_a_batched_request_decodes_as_it_does_alone(monkeypatch):
    # The same at the loader's types, by log-probability: on the GPU, where
    # the serve's stream runs whatever the default device, with bf16
    # weights and the float32 pins.
    from helpers import (
        batched_gap,
        generation_streams_as_imported,
        production_dtypes,
    )

    from gmlx.models.vlm_text_only import TextOnlyModel

    mx.set_default_device(mx.gpu)
    generation_streams_as_imported(monkeypatch)
    lm = TextOnlyModel(production_dtypes(_model())).language_model
    gaps, widest = batched_gap(monkeypatch, lm, list(_PROMPTS[:2]), 10)
    assert widest == 2 and max(gaps) < 1e-4, gaps


def test_the_batched_decode_test_skips_under_kquant_force_cpu():
    # CI runs with KQUANT_FORCE_CPU=1: the conftest makes the CPU the
    # default device before the generate modules make their streams, so a
    # bf16 decode on those streams drifts from the same request alone.
    node = (f"{Path(__file__).resolve()}::"
            "test_a_batched_request_decodes_as_it_does_alone")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["KQUANT_FORCE_CPU"] = "1"
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
         node],
        cwd=Path(__file__).resolve().parents[2], env=env,
        capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    assert "1 skipped" in r.stdout and "KQUANT_FORCE_CPU" in r.stdout, (
        r.stdout[-3000:])

def test_a_cancelled_request_leaves_the_batch_decoding_as_alone(monkeypatch):
    # Cancelling the first request drops its row from the batch; the
    # other keeps decoding the tokens it decodes alone.
    from gmlx.models.vlm_text_only import TextOnlyModel

    _install_serve(monkeypatch)
    lm = TextOnlyModel(_model()).language_model
    a, b = _PROMPTS[0], _PROMPTS[2]
    (alone_b,), _ = _requests(lm, [b], 10)
    (cut_a, got_b), widest = _requests(lm, [a, b], 10, join_at=1,
                                       cancel_at=5)
    assert len(cut_a) < 10 and got_b == alone_b and widest == 2


@pytest.mark.parametrize("window", [8, 5])
def test_a_rolling_batch_window_mask_is_built_on_the_host_as_the_cache_builds_it(
        monkeypatch, window):
    # A decode step built each rolling layer's window mask with int32 and
    # bool ops on the GPU, ten dispatches a layer. The mask now comes off
    # the host from the ring's counters and the rows' positions, one for
    # the step's rolling layers, and is the cache's own mask bit for bit:
    # rows merged at different lengths, while the ring fills and after it
    # rolls, after a row joins and after one leaves.
    from gmlx.cache.kv_cache import RotatingKVCache

    size = 8
    built = []
    real = hf._batch_ring_mask

    def spy(*a):
        built.append(a)
        return real(*a)
    monkeypatch.setattr(hf, "_batch_ring_mask", spy)

    def kv(B, n):
        return mx.random.normal((B, 1, n, 2)), mx.random.normal((B, 1, n, 2))

    def solo(n, chunk):
        c = RotatingKVCache(max_size=size)
        for s in range(0, n, chunk):
            c.update_and_fetch(*kv(1, min(chunk, n - s)))
        return c

    def check(c, positions):
        want = c.make_mask(1, window_size=window, return_array=True)[:, 0]
        got = hf._ring_mask(c, window, tuple(positions))
        mx.eval(want, got)
        assert got.shape == want.shape and got.dtype == want.dtype
        assert np.array_equal(np.array(got), np.array(want)), positions

    lengths = [3, 1, 6]
    c = RotatingKVCache.merge([solo(n, 2) for n in lengths])
    positions = list(lengths)
    steps = 0
    for step in range(3 * size):
        if step == size - 2:
            # A row joins mid-fill, prefilled in one chunk past the ring.
            other = RotatingKVCache.merge([solo(size + 3, size + 3)])
            c.extend(other)
            positions.append(size + 3)
        if step == 2 * size:
            c.filter([0, 2, 3])
            positions = [positions[i] for i in (0, 2, 3)]
        check(c, positions)
        steps += 1
        c.update_and_fetch(*kv(len(positions), 1))
        positions = [p + 1 for p in positions]
    # The host built the mask on all but the steps the ring was out of
    # its in-place layout.
    assert len(built) >= steps - 2, (len(built), steps)


def test_a_decode_batch_row_routes_as_it_does_alone():
    # A batch of more rows than the router's row kernels take ran its
    # float32 gate as one GEMM, at TF32 on an M5, where a row alone runs
    # a float32 GEMV, so a row picked other experts beside the others.
    from gmlx.models.hy_v4_flash.model import HyV4FlashMoEGate

    if not mx.metal.is_available():
        pytest.skip("TF32 is a GPU path")
    mx.set_default_device(mx.gpu)
    args = _args(hidden_size=3072, n_routed_experts=512,
                 num_experts_per_tok=8)
    gate = HyV4FlashMoEGate(args)
    gate.weight = mx.random.normal(gate.weight.shape) * 0.02
    gate.eval()
    x = mx.random.normal((12, 1, args.hidden_size)).astype(mx.bfloat16)
    inds, w = gate(x)
    for r in range(x.shape[0]):
        i1, w1 = gate(x[r:r + 1])
        mx.eval(inds, w, i1, w1)
        assert np.array_equal(np.array(inds[r]), np.array(i1[0])), r
        # The weights come off another float32 kernel's sums.
        np.testing.assert_allclose(np.array(w[r]), np.array(w1[0]),
                                   rtol=1e-5)


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_an_apc_restore_decodes_as_the_cache_it_stored(tmp_path, tier):
    # Either store's restore of the indexer pools keeps their disjoint
    # windows (no lookback); a suffix chunk and steps past the selection
    # width then give the logits and caches of the cache it stored, bit
    # for bit.
    from helpers import apc_disk_restore

    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_pooling import install_pooling_apc_support

    install_pooling_apc_support()
    ids = [int(v) for v in np.random.default_rng(8).integers(0, VOCAB, 28)]
    model = _model()
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:12]]), cache))
    memory = (apc._clone_prompt_cache_for_apc(cache) if tier == "memory"
              else apc_disk_restore(tmp_path, cache, ids[:12]))
    pools = [split_cache(c)[1] for c in memory]
    assert any(p is not None for p in pools)
    assert all(p.lookback is False for p in pools if p is not None)

    def resume(c):
        chunk, _ = _resume(model, c, ids[12:16], rows=4)
        steps, _ = _resume(model, c, ids[16:])
        return chunk + steps

    got, want = resume(memory), resume(cache)
    assert len(got) == len(want)
    for x, y in zip(got, want):
        assert x.shape == y.shape and np.array_equal(x, y)
