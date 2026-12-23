"""GMLX_Q4_VERIFY_FUSED_WHOLE: an attention layer of a verify past the
sparse boundary replays as one record, its rope offset, append offsets,
base length and block counts read from a parameter block. The hiddens and
the cache states carry the bits of the plain path through full accepts,
rollbacks, folds of the tail and rebuilds of the block base; a call the
record does not cover takes the split form or the plain call."""

import functools

import mlx.core as mx
import mlx_kquant as kq
import numpy as np
import pytest

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp import qsa_whole
from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM

from helpers import _real_apple_gpu
from test_qwen4exp_mtp import _args, _randomize

pytestmark = pytest.mark.skipif(
    not (hasattr(kq, "fused_bind") and _real_apple_gpu()),
    reason="needs a kq build with parameter blocks and a real Apple GPU")

# (rows, kept rows) of one pass; 36 tokens are kept a pass.
PASS = [(4, 4), (4, 4), (4, 4), (4, 2), (3, 3), (3, 1), (8, 8), (8, 3),
        (2, 2), (5, 5)]
PROMPT = 2301


@pytest.fixture(autouse=True)
def _levers(monkeypatch):
    monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(q4, "_VERIFY_FUSED", False)
    monkeypatch.setattr(q4, "_VERIFY_FUSED_QSA", True)
    monkeypatch.setattr(q4, "_VERIFY_FUSED_CAP", True)
    monkeypatch.setattr(q4, "_FUSED_WHOLE", False)
    monkeypatch.setattr(q4, "_FUSED_LIMITS", (4096, 256 << 20))
    yield
    kq.env_cache(False)


def _q8(parent, *names):
    from mlx_kquant.nn import KQuantLinear

    for name in names:
        w = getattr(parent, name).weight.astype(mx.float32)
        lin = KQuantLinear(w.shape[1], w.shape[0], bias=False, codec="q8_0")
        lin.weight = kq.quantize(w, "q8_0")[0]
        setattr(parent, name, lin)


def _lm(dtype, quant=False):
    """quant: a quantized file's layout. q8_0 mixers at a rank the one-op
    mixer takes, with a float32 inject, so the streams run float32; q8_0
    GDN and attention projections; float indexer projections."""
    over = {"hc_lowrank": 64} if quant else {}
    args = _args(head_dim=256, indexer_budget=2048, indexer_n_heads=4,
                 indexer_head_dim=128, mrope_section=[22, 22, 22], **over)
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    lm.set_dtype(dtype)
    if quant:
        for m in lm.modules():
            if isinstance(m, q4.HyperConnection) and "inject" in m:
                _q8(m, "down", "up")
                m.inject.weight = m.inject.weight.astype(mx.float32)
            elif isinstance(m, q4.GatedDeltaNet):
                _q8(m, "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
            elif isinstance(m, q4.Attention):
                _q8(m, "q_proj", "k_proj", "v_proj")
    mx.eval(lm.parameters())
    q4.prepare_runtime(lm)
    for m in lm.modules():
        if isinstance(m, q4.GatedDeltaNet):
            m._verify_v2 = True
    lm.eval()
    return lm, args


def _walk(monkeypatch, mode, dtype=mx.bfloat16, passes=6, tail=64,
          rounds=None, steps_at=(), prompt=PROMPT, restore=False, decode=0,
          quant=False):
    """mode: "plain", "split" (two records and the Python middle) or
    "whole". restore: the attention caches are set from their state after
    the prefill, as a prompt cache restore sets them. decode: one-row steps
    after the rounds."""
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", str(tail))
    monkeypatch.setattr(q4, "_VERIFY_FUSED", mode != "plain")
    monkeypatch.setattr(q4, "_FUSED_WHOLE", mode == "whole")
    kq.env_cache(mode != "plain")
    lm, args = _lm(dtype, quant)
    lm.whole_calls = 0
    if mode == "whole":
        inner = q4._fused_qsa_whole

        @functools.wraps(inner)
        def counted(*a, **k):
            out = inner(*a, **k)
            lm.whole_calls += out is not None
            return out

        monkeypatch.setattr(q4, "_fused_qsa_whole", counted)
    mx.random.seed(5)
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, prompt)),
               cache=cache).logits)
    if restore:
        for c in cache:
            if isinstance(c, q4.QSAKVCache):
                c.state = c.state
    out = []
    for i, (S, kept) in enumerate(rounds or PASS * passes):
        if i in steps_at:
            tok = mx.random.randint(0, args.vocab_size, (1, 1))
            out.append(np.array(lm(tok, cache=cache).logits.astype(mx.float32)))
        block = mx.random.randint(0, args.vocab_size, (1, S))
        hid, _, sink = lm.speculative_verify_hidden(block, cache)
        lm.rollback_speculative_cache(cache, sink, kept - 1, S)
        mx.eval(hid, [c.state for c in cache])
        out.append(np.array(hid.astype(mx.float32)))
    for _ in range(decode):
        tok = mx.random.randint(0, args.vocab_size, (1, 1))
        out.append(np.array(lm(tok, cache=cache).logits.astype(mx.float32)))
    out.extend(np.array(a.astype(mx.float32))
               for c in cache for a in c.state if isinstance(a, mx.array))
    return lm, out


def _equal(a, b):
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.shape == y.shape and np.array_equal(x, y), i


def _whole(lm):
    """(records, layer calls the whole form ran, whole-form primitives that refused
    a direct replay) of the whole-layer records."""
    recs = [r for layer in lm.model.layers if not layer.is_linear
            for r in vars(layer).get("_verify_fused", (0, {}, []))[1].values()
            if isinstance(r, tuple) and r[2] == "whole"]
    infos = [kq.fused_direct_info(r[0]) for r in recs]
    # The tiny model's hyper-connection norm and float MoE are not on the
    # direct list, so its records run their primitives; none of the
    # primitives the whole form adds may be a reason for that.
    bad = sorted({n for i in infos for n in i["primitives"]
                  if n.split()[0] in _WHOLE_PRIMS})
    return len(recs), lm.whole_calls, bad


_WHOLE_PRIMS = {
    "KQuantKVAppend", "RoPE", "View", "Gather", "Slice", "Squeeze",
    "CustomKernel", "KQDsaIndexerScoreDecode", "KQDsaTopKIndices",
    "KQuantSDPAPagedRows", "LessEqual", "ScaledDotProductAttention",
    "Concatenate", "KQuantSDPAGQA", "Multiply", "Broadcast"}


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=str)
def test_whole_layer_records_equal_the_plain_path(monkeypatch, dtype):
    _, plain = _walk(monkeypatch, "plain", dtype)
    lm, whole = _walk(monkeypatch, "whole", dtype)
    n, used, refused = _whole(lm)
    assert not refused
    # Three folds of the tail in the walk: a layout a width and a fold.
    assert n >= 8 and used >= 20, (n, used)
    _equal(plain, whole)
    _, split = _walk(monkeypatch, "split", dtype)
    _equal(plain, split)


def test_a_restored_cache_keeps_the_whole_form_past_a_rollback(monkeypatch):
    # A restored cache has no block base: the first verify builds it with
    # the blocks its own rows finish, and the rollback drops two of them.
    # The base the rounds after it see must still be one the record reads.
    rounds = [(8, 1)] + PASS * 2
    _, plain = _walk(monkeypatch, "plain", rounds=rounds, restore=True)
    lm, whole = _walk(monkeypatch, "whole", rounds=rounds, restore=True)
    assert _whole(lm)[1] >= 8
    _equal(plain, whole)


def test_decode_steps_between_whole_layer_rounds(monkeypatch):
    # A one-row step runs the plain attention and leaves the block tail in
    # the form the record reads.
    at = (7, 8, 19, 33, 34, 35)
    _, plain = _walk(monkeypatch, "plain", passes=4, steps_at=at)
    lm, whole = _walk(monkeypatch, "whole", passes=4, steps_at=at)
    assert _whole(lm)[1] >= 8
    _equal(plain, whole)


@pytest.mark.parametrize("in_place", [True, False])
def test_decode_steps_replay_whole_layer_records(monkeypatch, in_place):
    # GMLX_Q4_DECODE_FUSED with the whole forms on (by hand, or with the
    # bound verify): a one-row step's attention layers replay a whole-layer
    # record of their own, keyed by the step's place in the compression
    # block, and carry the plain bits through folds of the tail. The core
    # is the plain path's: K and V read in place, or their gather with
    # GMLX_Q4_QSA_ROWS_DECODE=0.
    from gmlx.models.qwen4_exp import verify_bound as vb

    if not in_place:
        monkeypatch.setenv("GMLX_Q4_QSA_ROWS_DECODE", "0")

    monkeypatch.setattr(q4, "_DECODE_FUSED", False)
    _, plain = _walk(monkeypatch, "plain", passes=1, tail=16, decode=56)
    calls, real = [], vb.call

    def call(handle, ins):
        calls.append(handle)
        return real(handle, ins)

    monkeypatch.setattr(vb, "call", call)
    monkeypatch.setattr(q4, "_DECODE_FUSED", True)
    lm, whole = _walk(monkeypatch, "whole", passes=1, tail=16, decode=56)
    one_row = {r[0] for layer in lm.model.layers if not layer.is_linear
               for k, r in vars(layer).get("_verify_fused", (0, {}, []))[1]
               .items() if isinstance(r, tuple) and r[2] == "whole"
               and k[1][1] == 1}
    assert sum(h in one_row for h in calls) >= 8, len(one_row)
    _equal(plain, whole)


def test_a_mixer_narrows_only_for_readers_that_cast():
    # Quantized GDN and attention projections promote a float32 row to
    # bfloat16, and the indexer's float projections are let through. The
    # tiny model's MoE is the plain block on bfloat16 expert stacks, which
    # casts at its entry as the fused block does.
    lm, _ = _lm(mx.bfloat16, quant=True)
    gdn = [la for la in lm.model.layers if la.is_linear]
    att = [la for la in lm.model.layers if not la.is_linear]
    assert gdn and att
    assert all(la.hc_attn._readers_cast() for la in lm.model.layers)
    assert all(la.hc_ffn._readers_cast() for la in lm.model.layers)
    # A float file's projections read the row as it is.
    flo, _ = _lm(mx.bfloat16)
    assert not any(la.hc_attn._readers_cast() for la in flo.model.layers)
    assert not q4.HyperConnection(64, 4, 64, 1e-6)._readers_cast()
    # A float gate head, as Flash-Next files keep: asked again once a
    # module of the model is replaced.
    g = gdn[0].linear_attn
    g.in_proj_b = q4.nn.Linear(g.hidden_size, g.num_v_heads, bias=False)
    assert gdn[0].hc_attn._readers_cast()
    q4.invalidate_verify_compile()
    assert not gdn[0].hc_attn._readers_cast()
    assert gdn[1].hc_attn._readers_cast()
    # An expert stack that is not bfloat16 reads the row as it is.
    up = att[0].mlp.switch_mlp.up_proj
    up.weight = up.weight.astype(mx.float32)
    q4.invalidate_verify_compile()
    assert not att[0].hc_ffn._readers_cast()
    assert gdn[1].hc_ffn._readers_cast()


def test_records_carry_the_narrowed_mixed_row(monkeypatch):
    # The mixer in front of quantized GDN or attention projections writes
    # the mixed row of the float32 streams in bfloat16
    # (GMLX_Q4_HC_MIX_NARROW). The verify and decode records trace the
    # same op and carry the plain bits.
    monkeypatch.delenv("GMLX_Q4_HC_MIX_NARROW", raising=False)
    real = q4._kq_hc_mix()
    if real is None or not q4._hc_mix_narrow():
        pytest.skip("needs a kq one-op mixer that takes mixed_dtype")
    narrowed = []

    @functools.wraps(real)
    def mix(h, *a, **k):
        out = real(h, *a, **k)
        if "mixed_dtype" in k:
            narrowed.append((h.dtype, out[0].dtype))
        return out

    from gmlx.models.qwen4_exp import verify_bound as vb

    monkeypatch.setattr(q4, "_kq_hc_mix", lambda: mix)
    monkeypatch.setattr(q4, "_DECODE_FUSED", False)
    lm, plain = _walk(monkeypatch, "plain", passes=1, tail=16, decode=24,
                      quant=True)
    # The mixers that read float32 streams, each round and step: three in
    # front of GDN or attention projections, four in front of MoE blocks.
    assert len(narrowed) == 7 * (len(PASS) + 24), len(narrowed)
    assert set(narrowed) == {(mx.float32, mx.bfloat16)}
    narrowed.clear()
    calls, real_call = [], vb.call

    def call(handle, ins):
        calls.append(handle)
        return real_call(handle, ins)

    monkeypatch.setattr(vb, "call", call)
    monkeypatch.setattr(q4, "_DECODE_FUSED", True)
    lm, whole = _walk(monkeypatch, "whole", passes=1, tail=16, decode=24,
                      quant=True)
    assert narrowed and set(narrowed) == {(mx.float32, mx.bfloat16)}
    one_row = {r[0] for layer in lm.model.layers if not layer.is_linear
               for k, r in vars(layer).get("_verify_fused", (0, {}, []))[1]
               .items() if isinstance(r, tuple) and r[2] == "whole"
               and k[1][1] == 1}
    assert _whole(lm)[1] >= 4 and sum(h in one_row for h in calls) >= 4
    _equal(plain, whole)


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_a_short_forward_keeps_its_bits_with_the_row_narrowed(monkeypatch,
                                                              rows):
    # A forward of 2 to 8 rows with no verify sink runs the GDN's op
    # chain, which keeps its conv state in the stream dtype: the narrowed
    # row changes neither its logits nor those of the steps after it.
    if q4._kq_hc_mix() is None or not q4._hc_mix_narrow():
        pytest.skip("needs a kq one-op mixer that takes mixed_dtype")
    monkeypatch.setattr(q4, "_VERIFY_FUSED", False)
    kq.env_cache(False)

    def run(lever):
        monkeypatch.setenv("GMLX_Q4_HC_MIX_NARROW", lever)
        lm, args = _lm(mx.bfloat16, quant=True)
        mx.random.seed(11)
        cache = lm.make_cache()
        mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 700)),
                   cache=cache).logits)
        out = [lm(mx.random.randint(0, args.vocab_size, (1, rows)),
                  cache=cache).logits]
        mx.eval(out)
        conv = [str(c[0].dtype) for la, c in zip(lm.model.layers, cache)
                if la.is_linear]
        for _ in range(6):
            out.append(lm(mx.random.randint(0, args.vocab_size, (1, 1)),
                          cache=cache).logits)
            mx.eval(out[-1])
        return [np.array(o.astype(mx.float32)) for o in out], conv

    wide, wide_conv = run("0")
    narrow, narrow_conv = run("1")
    assert narrow_conv == wide_conv
    _equal(wide, narrow)


def test_a_small_tail_folds_often(monkeypatch):
    _, plain = _walk(monkeypatch, "plain", passes=3, tail=16)
    lm, whole = _walk(monkeypatch, "whole", passes=3, tail=16)
    assert not _whole(lm)[2]
    _equal(plain, whole)


def test_a_call_outside_the_record_takes_the_other_paths(monkeypatch):
    lm, _ = _walk(monkeypatch, "whole", passes=1)
    layer = next(m for m in lm.model.layers if not m.is_linear)
    attn = layer.self_attn
    c = q4.QSAKVCache(ratio=attn.ratio)
    # No cache rows, a dense depth, one row, nine rows: not covered.
    assert qsa_whole.state(attn, c, 4) is None
    lm2, args = _lm(mx.bfloat16)
    cache = lm2.make_cache()
    mx.eval(lm2(mx.random.randint(0, args.vocab_size, (1, 40)),
                cache=cache).logits)
    qc = next(c for c in cache if type(c) is q4.QSAKVCache)
    a2 = next(m for m in lm2.model.layers if not m.is_linear).self_attn
    assert qsa_whole.state(a2, qc, 4) is None


def test_a_block_outside_the_ranges_is_refused_by_the_record(monkeypatch):
    lm, _ = _walk(monkeypatch, "whole", passes=2)
    layer = next(m for m in lm.model.layers if not m.is_linear)
    table = vars(layer)["_verify_fused"][1]
    key, rec = next((k, r) for k, r in table.items()
                    if isinstance(r, tuple) and r[2] == "whole")
    L, cap = key[1][1], 64
    kb_shape, vb_shape, ib_shape, nbb = key[3], key[5], key[6], key[7]
    dt = key[4]
    h = mx.zeros(key[1], key[2])
    kt = mx.zeros(kb_shape[:2] + (cap, kb_shape[3]), dt)
    it = mx.zeros((1, cap, ib_shape[2]), dt)
    bt = mx.zeros((1, cap // 4 + qsa_whole.MAX_NEW, ib_shape[2]), dt)
    ins = [h, kt, kt, it, bt, mx.zeros(kb_shape, dt), mx.zeros(vb_shape, dt),
           mx.zeros(ib_shape, dt), mx.zeros((1, nbb, ib_shape[2]), dt)]
    good = [2400, 8, 2392, 2, 600]
    kq.fused_call(rec[0], ins + [mx.array(good, dtype=mx.int32)])
    for slot, bad in ((0, 2000), (1, cap - L + 1), (2, kb_shape[2] + 1),
                      (3, cap // 4 + 1), (4, -1)):
        vals = list(good)
        vals[slot] = bad
        with pytest.raises(ValueError, match="outside the range"):
            kq.fused_call(rec[0], ins + [mx.array(vals, dtype=mx.int32)])


def test_the_dense_record_takes_at_most_32_query_heads_a_key_head(monkeypatch):
    # Past 32 the vector kernel takes no row of the block, so no row chunk
    # keeps the plain path's bits.
    import types

    monkeypatch.setenv("GMLX_Q4_KV_TAIL", "64")
    lm, args = _lm(mx.bfloat16)
    mx.random.seed(5)
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 700)),
               cache=cache).logits)
    # A decode step opens the tails the record reads.
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 1)),
               cache=cache).logits)
    qc = next(c for c in cache if type(c) is q4.QSAKVCache)
    attn = next(m for m in lm.model.layers if not m.is_linear).self_attn
    assert qsa_whole.dense_state(attn, qc, 4) is not None
    for H, Hkv, ok in ((64, 2, True), (64, 1, False), (66, 2, False)):
        wide = types.SimpleNamespace(
            ratio=attn.ratio, indexer=attn.indexer, num_attention_heads=H,
            num_key_value_heads=Hkv, head_dim=attn.head_dim)
        assert (qsa_whole.dense_state(wide, qc, 4) is not None) == ok, (H, Hkv)


# Dense depth: widths of 1 to 8 rows take the dense record; at 6 query
# heads a key head, 6 to 8 rows run the attention in two row chunks.
DENSE = [(4, 4), (5, 2), (3, 3), (1, 1), (5, 5), (8, 3), (2, 1), (4, 2),
         (6, 6), (5, 3), (3, 1), (2, 2)]


@pytest.mark.parametrize("prompt,least", [(700, 12), (985, 4), (1010, 0),
                                          (1990, 4)])
def test_dense_depth_records_equal_the_plain_path(monkeypatch, prompt, least):
    # 985 and 1010 reach 1024 keys, where mlx changes its kernel and the
    # split form takes over; 1990 crosses into the sparse depth.
    kw = dict(rounds=DENSE * 3, tail=256, prompt=prompt)
    _, plain = _walk(monkeypatch, "plain", **kw)
    lm, whole = _walk(monkeypatch, "whole", **kw)
    n, used, refused = _whole(lm)
    assert not refused
    assert used >= least, (n, used)
    _equal(plain, whole)


def test_a_process_that_starts_at_dense_depth_reaches_the_sparse_depth(monkeypatch):
    # The dense record makes its copy kernel first; the sparse record's
    # kernels must still be built when a later verify is at sparse depth
    # (a served session that began on a short prompt raised KeyError
    # there).
    monkeypatch.setattr(qsa_whole, "_KERNELS", {})
    _walk(monkeypatch, "whole", rounds=DENSE * 2, tail=256, prompt=700)
    assert set(qsa_whole._KERNELS) == {"cat"}
    _, whole = _walk(monkeypatch, "whole", passes=2)
    assert {"cat", "finish", "queries"} <= set(qsa_whole._KERNELS)
    _, plain = _walk(monkeypatch, "plain", passes=2)
    _equal(plain, whole)


def test_dense_depth_over_1024_keys_takes_the_split_form(monkeypatch):
    # On the real model a 2 row verify over 1024 keys is not bit equal
    # under a capped dense record, so that depth has none.
    kw = dict(rounds=DENSE * 2, tail=256, prompt=1500)
    lm, whole = _walk(monkeypatch, "whole", **kw)
    assert lm.whole_calls == 0
    _, split = _walk(monkeypatch, "split", **kw)
    _equal(split, whole)


def test_dense_depth_in_float16(monkeypatch):
    kw = dict(rounds=DENSE * 2, tail=64, prompt=700, dtype=mx.float16)
    _, plain = _walk(monkeypatch, "plain", **kw)
    lm, whole = _walk(monkeypatch, "whole", **kw)
    assert lm.whole_calls >= 8
    _equal(plain, whole)


def test_one_row_rounds_at_sparse_depth(monkeypatch):
    # A verify of one row at each remainder of the offset, between wider
    # rounds, rollbacks and folds.
    rounds = [(1, 1), (4, 4), (1, 1), (1, 1), (3, 2), (1, 1), (8, 8),
              (1, 1), (1, 1), (1, 1), (1, 1), (5, 1)] * 5
    for dtype in (mx.bfloat16, mx.float16):
        kw = dict(rounds=rounds, tail=64, dtype=dtype)
        _, plain = _walk(monkeypatch, "plain", **kw)
        lm, whole = _walk(monkeypatch, "whole", **kw)
        n, used, refused = _whole(lm)
        assert not refused
        assert used >= 30, (n, used)
        _equal(plain, whole)


def test_a_copied_cache_keeps_its_rows(monkeypatch):
    # A prompt cache entry and its deep copy share arrays. The copy is
    # trimmed and continues; the entry must still hold its rows after.
    import copy

    def run(mode):
        monkeypatch.setenv("GMLX_Q4_KV_TAIL", "64")
        monkeypatch.setattr(q4, "_VERIFY_FUSED", mode != "plain")
        monkeypatch.setattr(q4, "_FUSED_WHOLE", mode == "whole")
        kq.env_cache(mode != "plain")
        lm, args = _lm(mx.bfloat16)
        mx.random.seed(7)
        entry = lm.make_cache()
        mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, PROMPT)),
                   cache=entry).logits)
        out = []

        def rounds(cache, n):
            for _ in range(n):
                for S, kept in ((4, 4), (5, 2), (3, 3), (4, 4)):
                    block = mx.random.randint(0, args.vocab_size, (1, S))
                    hid, _, sink = lm.speculative_verify_hidden(block, cache)
                    lm.rollback_speculative_cache(cache, sink, kept - 1, S)
                    mx.eval(hid)
                    out.append(np.array(hid.astype(mx.float32)))

        rounds(entry, 3)
        clone = copy.deepcopy(entry)
        for c in clone:
            if type(c) is q4.QSAKVCache:
                c.trim(9)
        rounds(clone, 3)
        rounds(entry, 3)
        return out

    _equal(run("plain"), run("whole"))


def test_a_handout_before_the_rollback_keeps_its_rows(monkeypatch):
    # A holder that took the tail arrays after a verify appended and
    # before its rollback still reads the rows it took.
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", "64")
    monkeypatch.setattr(q4, "_VERIFY_FUSED", True)
    monkeypatch.setattr(q4, "_FUSED_WHOLE", True)
    kq.env_cache(True)
    lm, args = _lm(mx.bfloat16)
    mx.random.seed(11)
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, PROMPT)),
               cache=cache).logits)
    held = []
    for i in range(12):
        block = mx.random.randint(0, args.vocab_size, (1, 4))
        hid, _, sink = lm.speculative_verify_hidden(block, cache)
        mx.eval(hid, [c._kt for c in cache if type(c) is q4.QSAKVCache])
        if i >= 4:
            for c in cache:
                if type(c) is q4.QSAKVCache:
                    for a in (c._kt, c._vt):
                        held.append((a, c._tl, np.array(
                            a[..., :c._tl, :].astype(mx.float32))))
        lm.rollback_speculative_cache(cache, sink, 0, 4)
    assert held
    for a, tl, want in held:
        assert np.array_equal(
            np.array(a[..., :tl, :].astype(mx.float32)), want)


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
@pytest.mark.parametrize("pend_in", [False, True], ids=["plain_in", "pend_in"])
@pytest.mark.parametrize("pend_out", [False, True], ids=["plain_out", "pend_out"])
@pytest.mark.parametrize("kq_fold", [False, True], ids=["no_fold", "kq_fold"])
def test_whole_and_dense_pending_input_and_output(
    monkeypatch, dense, pend_in, pend_out, kq_fold
):
    """Whole-layer attention records (both sparse and dense depth) accept a
    _Pending input and emit a _Pending output with the bits of the resolved
    call, on both record creation and replay."""
    import copy

    monkeypatch.setenv("GMLX_Q4_KV_TAIL", "256")
    monkeypatch.setattr(q4, "_VERIFY_FUSED", True)
    monkeypatch.setattr(q4, "_FUSED_WHOLE", True)
    kq.env_cache(True)
    lm, args = _lm(mx.bfloat16, quant=True)
    prompt = 700 if dense else PROMPT
    mx.random.seed(19)
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, prompt)),
               cache=cache).logits)
    # One decode step opens the tail buffers that dense_state expects.
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 1)),
               cache=cache).logits)
    att_idx, layer = next(
        (i, la) for i, la in enumerate(lm.model.layers) if not la.is_linear)
    c0 = cache[att_idx]
    assert type(c0) is q4.QSAKVCache
    L, D = 4, args.hidden_size
    h_raw = mx.random.normal((1, L, 4, D)).astype(mx.float32) * 0.1
    p_out = mx.random.normal((1, L, D)).astype(mx.bfloat16) * 0.1
    p_inj = mx.random.normal((1, L, 4)).astype(mx.float32) * 0.1
    mx.eval(h_raw, p_out, p_inj)
    resolved_in = h_raw + p_out[:, :, None, :].astype(mx.float32) * p_inj[..., None]
    mx.eval(resolved_in)

    def run_once(fn_cache, table, h_arg, pend, kq_fold):
        if dense:
            return q4._fused_qsa_whole_dense(
                layer, h_arg, fn_cache, table, pend=pend, kq_fold=kq_fold)
        return q4._fused_qsa_whole(
            layer, h_arg, fn_cache, None, None, table, pend=pend, kq_fold=kq_fold)

    c_ref = copy.deepcopy(c0)
    t_ref: dict = {}
    assert run_once(c_ref, t_ref, resolved_in, False, False) is None
    ref_rec = run_once(c_ref, t_ref, resolved_in, False, False)
    assert ref_rec is not None and not isinstance(ref_rec, q4._Pending)
    mx.eval(ref_rec)

    c_test = copy.deepcopy(c0)
    t_test: dict = {}
    h_arg = q4._Pending(h_raw, p_out, p_inj) if pend_in else resolved_in
    # First call registers the layout, second records, third replays.
    assert run_once(c_test, t_test, h_arg, pend_out, kq_fold) is None
    out_build = run_once(c_test, t_test, h_arg, pend_out, kq_fold)
    assert out_build is not None
    assert isinstance(out_build, q4._Pending) is pend_out
    got_build = out_build.resolve() if isinstance(out_build, q4._Pending) else out_build
    mx.eval(got_build)
    assert mx.array_equal(got_build, ref_rec)
    recs = [v for v in t_test.values() if isinstance(v, tuple) and v[2] == "whole"]
    assert len(recs) == 1 and recs[0][1] is pend_out
    c_replay = copy.deepcopy(c0)
    out_replay = run_once(c_replay, t_test, h_arg, pend_out, kq_fold)
    assert out_replay is not None
    assert isinstance(out_replay, q4._Pending) is pend_out
    got_rep = out_replay.resolve() if isinstance(out_replay, q4._Pending) else out_replay
    mx.eval(got_rep)
    assert mx.array_equal(got_rep, got_build)
