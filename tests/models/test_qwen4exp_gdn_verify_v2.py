"""One-kernel GDN verify (v2): bits against the two-kernel form, and the
records rollback of qwen4exp at partial accepts.

The v2 kernel runs the float ops of the records-form scan and the gate
kernel in their order, so its output, records and replayed states equal
theirs bit for bit, and a qwen4exp verify, rollback and next step equal the
states form's.
"""

import os

import mlx.core as mx
import pytest

import gmlx.models.qwen4_exp.model as q4
import gmlx.upstream.gdn_patches as gp
from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM

from test_qwen4exp_mtp import _args, _randomize, _served_batch

pytestmark = [
    pytest.mark.skipif(
        bool(os.environ.get("KQUANT_FORCE_CPU")),
        reason="the fused GDN kernels are Metal-only"),
    pytest.mark.skipif(gp._gdn_verify_v2_kernel is None, reason="no Metal device"),
]


# -- kernel bits ---------------------------------------------------------


class _Gdn:
    """The attributes _gdn_verify_v2 reads, around random weights."""

    def __init__(self, Hk, Hv, Dk, Dv, K, tiled, sigmoid):
        self.num_k_heads, self.num_v_heads = Hk, Hv
        self.head_k_dim, self.head_v_dim = Dk, Dv
        self.conv_kernel_size = K
        self.conv_dim = 2 * Hk * Dk + Hv * Dv
        self.gdn_kv_tiled = bool(tiled)
        self.gdn_gate_sigmoid = bool(sigmoid)
        self.conv1d = _Box(weight=mx.random.normal((self.conv_dim, K, 1)) * 0.5)
        self.A_log = mx.random.uniform(-1, 1, (Hv,))
        self.dt_bias = mx.random.uniform(-1, 1, (Hv,))
        self.norm = _Box(weight=mx.random.uniform(0.5, 1.5, (Dv,)))
        self.out_proj = lambda y: y


class _Box:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Cache(list):
    """A two-slot cache without row lengths."""

    lengths = None


def _two_kernel(g, conv_input, ba, z, state):
    """The records-form scan and the gate kernel on a concatenated conv
    input: the gated output and the records."""
    B, S = z.shape[:2]
    Hk, Hv, Dk, Dv = g.num_k_heads, g.num_v_heads, g.head_k_dim, g.head_v_dim
    SGS, RPS = gp._GDN_VERIFY_SGS, gp._GDN_VERIFY_RPS
    cw = g.conv1d.weight[:, :, 0].T.astype(mx.float32)
    pre, _, rd, rk, rg = gp._gdn_verify_rec_kernel(
        inputs=[conv_input, cw, ba, g.A_log, g.dt_bias, state, S,
                *gp._no_records(), gp.replay_steps(0, B)],
        template=[("InT", conv_input.dtype), ("StT", state.dtype), ("Dk", Dk),
                  ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("K_size", g.conv_kernel_size),
                  ("SGS", SGS), ("RPS", RPS), ("TILED", gp._kv_heads_tiled(g)),
                  ("CONV_BF16", 1), ("REPLAY", 0)],
        grid=(32, SGS, B * Hv * (Dv // gp._GDN_VERIFY_ROWS)),
        threadgroup=(32, SGS, 1),
        output_shapes=[(B, S, Hv, Dv), (1,), (B, S, Hv, Dv), (B, S, Hv, Dk),
                       (B, S, Hv)],
        output_dtypes=[mx.float32] * 5)
    nrows = B * S * Hv
    (y,) = gp._gdn_verify_gate_kernel(
        inputs=[pre, z, g.norm.weight, nrows],
        template=[("InT", conv_input.dtype), ("Dv", Dv),
                  ("GATE_SIGMOID", int(g.gdn_gate_sigmoid))],
        grid=(32, nrows, 1), threadgroup=(32, 8, 1),
        output_shapes=[(B, S, Hv, Dv)], output_dtypes=[conv_input.dtype])
    return y, (rd, rk, rg)


SHAPES = [
    # Hk, Hv, Dk, Dv, tiled, sigmoid gate
    (16, 48, 128, 128, 1, 1),   # Qwen3.8-Flash-Next
    (4, 4, 128, 128, 0, 0),     # equal heads, silu gate
    (2, 6, 64, 128, 0, 0),      # grouped heads
    (2, 4, 32, 32, 1, 1),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("cap", [False, True])
def test_rounds_equal_the_two_kernel_form(shape, dtype, cap):
    """Rounds of several widths with partial accepts of every size, two
    rows that keep different counts: each round's output and records, and
    the state and conv window each rollback leaves, equal the two-kernel
    form's on the materialized state. Every other round the kernel computes
    b and a itself, from x and the b/a weight. In the fixed row capacity
    form the records and conv rows have 8 or 16 rows whatever the width,
    and their first S rows carry the same bits."""
    Hk, Hv, Dk, Dv, tiled, sigmoid = shape
    K, B = 4, 2
    mx.random.seed(3)
    g = _Gdn(Hk, Hv, Dk, Dv, K, tiled, sigmoid)
    g._verify_row_cap = cap
    cache = _Cache([(mx.random.normal((B, K - 1, g.conv_dim)) * 0.5).astype(dtype),
                    mx.random.normal((B, Hv, Dv, Dk)) * 0.05])
    conv_ref, state_ref = cache[0], cache[1]
    rounds = [(2, (1, 2)), (8, (3, 8)), (3, (2, 1)), (5, (0, 0)), (16, (16, 5)),
              (9, (1, 9)), (4, (4, 4)), (8, (7, 2))]
    for i, (S, kept) in enumerate(rounds):
        qkv = (mx.random.normal((B, S, g.conv_dim)) * 0.5).astype(dtype)
        # A width that is no multiple of the GEMV's 64-wide step.
        x = mx.random.normal((B, S, 200)).astype((mx.float32, dtype)[i % 4 // 2])
        w = (mx.random.normal((2 * Hv, 200)) * 0.07).astype(mx.bfloat16)
        ba = gp._f16_head_gemv(x, w)
        z = mx.random.normal((B, S, Hv, Dv)).astype(dtype)
        sink: list = []
        if i % 2:
            y = gp._gdn_verify_v2(g, x, qkv, None, z, None, cache, sink, ba_weight=w)
        else:
            y = gp._gdn_verify_v2(g, x, qkv, ba, z, None, cache, sink)
        assert y is not None
        conv, rec = sink[-1][9], sink[-1][11]
        assert isinstance(conv, gp.GdnConvRows) and isinstance(rec, gp.GdnRecords)

        conv_input = mx.concatenate([conv_ref, qkv], axis=1)
        y_ref, rec_ref = _two_kernel(g, conv_input, ba, z, state_ref)
        assert mx.array_equal(y.reshape(y_ref.shape), y_ref)
        rows = (8 if S <= 8 else 16) if cap else S
        assert conv.rows.shape == (B, rows, g.conv_dim)
        assert (conv.rows is qkv) is not cap
        assert mx.array_equal(conv.rows[:, :S], qkv)
        for got, want in zip(rec.records, rec_ref, strict=True):
            assert got.shape[1] == rows
            assert mx.array_equal(got[:, :S], want)
        assert mx.array_equal(rec.base, state_ref)
        assert mx.array_equal(conv.base, conv_ref)
        # Left as fully accepted.
        assert mx.array_equal(cache[0], conv_input[:, -(K - 1):])
        assert mx.array_equal(cache[1], gp.gdn_replay_state(state_ref, rec_ref, S))

        if kept != (0, 0):
            steps = mx.array(kept, dtype=mx.int32)
            gp.set_gdn_replay(cache, rec.base, rec.records, steps)
            gp.set_gdn_conv(cache, conv.base, conv.rows, steps)
        else:
            # A reader replaced both states: the pending ones are void.
            cache[0] = mx.array(cache[0]) + 0
            cache[1] = mx.array(cache[1]) + 0
            steps = mx.array([S, S], dtype=mx.int32)
        state_ref = gp.gdn_replay_state(state_ref, rec_ref, steps)
        idx = steps[:, None] + mx.arange(K - 1, dtype=mx.int32)[None, :]
        conv_ref = mx.take_along_axis(conv_input, idx[..., None], axis=1)
        mx.eval(state_ref, conv_ref)
        assert mx.array_equal(cache[1], state_ref)
        assert mx.array_equal(cache[0], conv_ref)


def test_declines_what_it_does_not_cover():
    g = _Gdn(2, 4, 32, 32, 4, 1, 1)
    C = g.conv_dim

    def call(S, conv_dtype=mx.float32, lengths=None, Dv=32):
        g.head_v_dim = Dv
        cache = _Cache([mx.zeros((1, 3, C), dtype=conv_dtype), mx.zeros((1, 4, Dv, 32))])
        cache.lengths = lengths
        qkv = mx.zeros((1, S, C))
        return gp._gdn_verify_v2(g, qkv, qkv, mx.zeros((1, S, 8)),
                                 mx.zeros((1, S, 4, Dv)), None, cache, [])

    assert call(4) is not None
    assert call(17) is None                               # more rows than its memory holds
    assert call(4, conv_dtype=mx.bfloat16) is None        # conv state of another dtype
    assert call(4, lengths=mx.array([4])) is None         # ragged rows
    assert call(4, Dv=24) is None                         # rows that do not tile


def test_lever(monkeypatch):
    """On from the M3 generation up, where its 256-thread groups (512 on M5
    and later with GMLX_GDN_V2_FAST) are validated; the lever forces either
    way."""
    import gmlx.load.dtypes as dtypes

    monkeypatch.delenv("GMLX_GDN_VERIFY_V2", raising=False)
    for gen, want in ((13, False), (14, False), (15, True), (17, True), (0, True)):
        monkeypatch.setattr(dtypes, "gpu_arch_gen", lambda g=gen: g)
        assert gp.gdn_verify_v2_default() is want
    monkeypatch.setattr(dtypes, "gpu_arch_gen", lambda: 17)
    monkeypatch.setenv("GMLX_GDN_VERIFY_V2", "0")
    assert gp.gdn_verify_v2_default() is False
    monkeypatch.setattr(dtypes, "gpu_arch_gen", lambda: 13)
    monkeypatch.setenv("GMLX_GDN_VERIFY_V2", "1")
    assert gp.gdn_verify_v2_default() is True


def test_v2_fast_default_and_invalid_override(monkeypatch):
    """V2_FAST=1 matches V2_FAST=0 bit for bit on BA_FOLD=0 (at default
    NSG/RIF and NSG=8), BA_FOLD=1 stays on the exact head-GEMV loop, and an
    invalid GMLX_GDN_V2_NSG=0 falls back cleanly."""
    B, S, Hk, Hv, Dk, Dv, K, XK = 1, 12, 2, 4, 128, 128, 4, 64
    g = _Gdn(Hk, Hv, Dk, Dv, K, True, True)
    mx.random.seed(99)
    x = mx.random.normal((B, S, XK)).astype(mx.float32) * 0.2
    w_ba = mx.random.normal((2 * Hv, XK)).astype(mx.float32) * 0.2
    ba = gp._f16_head_gemv(x, w_ba)
    qkv = mx.random.normal((B, S, g.conv_dim)).astype(mx.float32) * 0.2
    z = mx.random.normal((B, S, Hv, Dv)).astype(mx.float32) * 0.2

    def run(use_ba_w, fast, nsg=None, rif=None):
        monkeypatch.setenv("GMLX_GDN_V2_FAST", fast)
        if nsg is None:
            monkeypatch.delenv("GMLX_GDN_V2_NSG", raising=False)
        else:
            monkeypatch.setenv("GMLX_GDN_V2_NSG", nsg)
        if rif is None:
            monkeypatch.delenv("GMLX_GDN_V2_RIF", raising=False)
        else:
            monkeypatch.setenv("GMLX_GDN_V2_RIF", rif)
        c = _Cache([mx.zeros((B, K - 1, g.conv_dim)), mx.zeros((B, Hv, Dv, Dk))])
        out = gp._gdn_verify_v2(
            g, x, qkv, None if use_ba_w else ba, z, None, c, [],
            ba_weight=w_ba if use_ba_w else None,
        )
        assert out is not None
        mx.eval(out)
        return out

    y_ref = run(False, "0")
    assert mx.array_equal(run(False, "1"), y_ref)
    assert mx.array_equal(run(False, "1", "8", "2"), y_ref)
    assert mx.array_equal(run(False, "1", "0", "2"), y_ref)
    y_ba_ref = run(True, "0")
    assert mx.array_equal(run(True, "1"), y_ba_ref)


def test_v2_fast_q8_0_ba_fold_matches_v2_fast_0(monkeypatch):
    """Packed q8_0 ba_weight (BA_FOLD=2) with V2_FAST=1 matches V2_FAST=0
    bit for bit across 1 to 16 positions on output, records, and conv rows."""
    import mlx_kquant as kq

    B, Hk, Hv, Dk, Dv, K, XK = 2, 4, 8, 128, 128, 4, 256
    g = _Gdn(Hk, Hv, Dk, Dv, K, True, True)
    mx.random.seed(103)
    w_f = (mx.random.normal((2 * Hv, XK)) * 0.05).astype(mx.float32)
    w_q8, _ = kq.quantize(w_f, "q8_0")
    mx.eval(w_q8)
    for S in range(1, 17):
        x = mx.random.normal((B, S, XK)).astype(mx.bfloat16) * 0.2
        qkv = mx.random.normal((B, S, g.conv_dim)).astype(mx.bfloat16) * 0.2
        z = mx.random.normal((B, S, Hv, Dv)).astype(mx.bfloat16) * 0.2
        cb = mx.random.normal((B, K - 1, g.conv_dim)).astype(mx.bfloat16) * 0.2
        st = mx.random.normal((B, Hv, Dv, Dk)).astype(mx.float32) * 0.05
        mx.eval(x, qkv, z, cb, st)
        outputs = {}
        for fast in ("0", "1"):
            monkeypatch.setenv("GMLX_GDN_V2_FAST", fast)
            monkeypatch.delenv("GMLX_GDN_V2_NSG", raising=False)
            monkeypatch.delenv("GMLX_GDN_V2_RIF", raising=False)
            c = _Cache([cb, st])
            sink: list = []
            y = gp._gdn_verify_v2(g, x, qkv, None, z, None, c, sink, ba_weight=w_q8)
            assert y is not None
            conv, rec = sink[-1][9], sink[-1][11]
            mx.eval(y, conv.rows, *rec.records, c[0], c[1])
            outputs[fast] = (y, conv.rows, rec.records, c[0], c[1])
        y0, cr0, recs0, c00, c10 = outputs["0"]
        y1, cr1, recs1, c01, c11 = outputs["1"]
        assert mx.array_equal(y1, y0), S
        assert mx.array_equal(cr1, cr0), S
        for a, b in zip(recs1, recs0, strict=True):
            assert mx.array_equal(a, b), S
        assert mx.array_equal(c01, c00) and mx.array_equal(c11, c10), S


def test_v2_fast_default_nsg_stays_256_before_m5(monkeypatch):
    """M3/M4 and unknown chips keep NSG=8 (256 threads) under V2_FAST=1
    unless GMLX_GDN_V2_NSG overrides; M5+ defaults to NSG=16."""
    import gmlx.load.dtypes as dtypes

    B, S, Hk, Hv, Dk, Dv, K, XK = 1, 4, 2, 4, 128, 128, 4, 64
    g = _Gdn(Hk, Hv, Dk, Dv, K, True, True)
    seen = []
    real = gp._gdn_verify_v2_kernel

    def spy(*a, **kw):
        seen.append(kw["threadgroup"])
        return real(*a, **kw)

    monkeypatch.setattr(gp, "_gdn_verify_v2_kernel", spy)
    monkeypatch.setenv("GMLX_GDN_V2_FAST", "1")
    monkeypatch.delenv("GMLX_GDN_V2_NSG", raising=False)
    monkeypatch.delenv("GMLX_GDN_V2_RIF", raising=False)
    x = mx.zeros((B, S, XK), mx.float32)
    qkv = mx.zeros((B, S, g.conv_dim), mx.float32)
    ba = mx.zeros((B, S, 2 * Hv), mx.float32)
    z = mx.zeros((B, S, Hv, Dv), mx.float32)
    for gen, want_nsg in ((0, 8), (15, 8), (16, 8), (17, 16)):
        seen.clear()
        monkeypatch.setattr(dtypes, "gpu_arch_gen", lambda g=gen: g)
        c = _Cache([mx.zeros((B, K - 1, g.conv_dim)), mx.zeros((B, Hv, Dv, Dk))])
        assert gp._gdn_verify_v2(g, x, qkv, ba, z, None, c, []) is not None
        assert seen == [(32, want_nsg, 1)], (gen, seen)


# -- qwen4exp verify and rollback ----------------------------------------


def _lm(v2):
    args = _args()
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    counts = q4.prepare_runtime(lm)
    assert counts["gdn_fused_verify"] > 0
    for m in lm.modules():
        if isinstance(m, q4.GatedDeltaNet):
            m._verify_v2 = v2
    return lm, args


def _gdn_caches(sink):
    return [e["cache"] for e in sink if e["kind"] == "gdn"]


def _walk(v2, rounds, prompt_len=9):
    """Prefill, then verify rounds of (rows, kept rows) with a rollback
    after each, a decode step, and one more verify. Returns every hidden,
    the step's logits and the GDN states at the end."""
    lm, args = _lm(v2)
    mx.random.seed(5)
    vocab = args.vocab_size
    prompt = mx.random.randint(0, vocab, (1, prompt_len))
    cache = lm.make_cache()
    mx.eval(lm(prompt, cache=cache).logits)
    out = []
    gdn = []
    for S, kept in rounds:
        block = mx.random.randint(0, vocab, (1, S))
        hid, _, sink = lm.speculative_verify_hidden(block, cache)
        gdn = _gdn_caches(sink)
        assert gdn
        for e in sink:
            if e["kind"] == "gdn":
                assert (e.get("records") is not None) == v2
                assert (e["inter"] is None) == v2
        lm.rollback_speculative_cache(cache, sink, kept - 1, S)
        if v2 and kept < S:
            for c in gdn:
                assert c._gdn_replay[0] is c[1] and c._gdn_conv[0] is c[0]
        mx.eval(hid)
        out.append(hid)
    step = lm(mx.random.randint(0, vocab, (1, 1)), cache=cache).logits
    hid, _, sink = lm.speculative_verify_hidden(mx.random.randint(0, vocab, (1, 4)), cache)
    states = [a for c in gdn for a in (c[0], c[1])]
    mx.eval(step, hid, states)
    return out + [step, hid] + states


def _verify_hidden(dv, route):
    args = _args(linear_value_head_dim=dv)
    lm = Qwen4ExpSpecLM(args)
    _randomize(lm)
    q4.prepare_runtime(lm)
    for m in lm.modules():
        if isinstance(m, q4.GatedDeltaNet):
            m._fused_verify = route != "unfused"
            m._verify_v2 = route == "v2"
    mx.random.seed(5)
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, args.vocab_size, (1, 9)), cache=cache).logits)
    hid, _, _ = lm.speculative_verify_hidden(
        mx.random.randint(0, args.vocab_size, (1, 4)), cache)
    mx.eval(hid)
    return hid


@pytest.mark.parametrize("route", ["v1", "v2"])
def test_a_value_dim_off_the_lanes_verifies_as_the_unfused_layer(route):
    """The two-kernel verify's gate puts Dv / 32 value entries on each of 32
    lanes, so at a value dim of 48 a verify came out 1.25 off (v1) or 5e-2
    off (v2, which hands that dim to the two-kernel form) against hiddens of
    0.28. Such a verify takes the unfused layer now."""
    assert mx.array_equal(_verify_hidden(48, route), _verify_hidden(48, "unfused"))


ROUNDS = [
    [(4, 1), (4, 3), (4, 2)],
    [(2, 1), (8, 5), (8, 8), (3, 1)],
    [(16, 9), (8, 1), (16, 16), (2, 1)],
]


@pytest.mark.parametrize("rounds", ROUNDS)
def test_rounds_match_the_states_form(rounds):
    """Partial accepts of every size, full accepts among them: hiddens,
    the decode step after the last rollback, the next verify and the GDN
    states match the two-kernel states form bit for bit."""
    got, want = _walk(True, rounds), _walk(False, rounds)
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        assert a.shape == b.shape
        assert mx.array_equal(a, b)


@pytest.mark.parametrize("kept", [1, 2, 3])
def test_rollback_matches_a_prefix_forward(kept):
    """A verify block of 4 rolled back to its first rows leaves the GDN
    caches as a forward over the prompt and the kept tokens does, and the
    next decode step agrees."""
    lm, args = _lm(True)
    vocab = args.vocab_size
    mx.random.seed(1)
    prompt = mx.random.randint(0, vocab, (1, 9))
    block = mx.random.randint(0, vocab, (1, 4))
    nxt = mx.random.randint(0, vocab, (1, 1))

    cache_a = lm.make_cache()
    lm(prompt, cache=cache_a)
    _, _, sink = lm.speculative_verify_hidden(block, cache_a)
    lm.rollback_speculative_cache(cache_a, sink, kept - 1, 4)
    logits_a = lm(nxt, cache=cache_a).logits

    cache_b = lm.make_cache()
    lm(mx.concatenate([prompt, block[:, :kept]], axis=1), cache=cache_b)
    logits_b = lm(nxt, cache=cache_b).logits
    mx.eval(logits_a, logits_b)
    assert mx.abs(logits_a - logits_b).max() < 2e-3
    gdn = set(map(id, _gdn_caches(sink)))
    n = 0
    for ca, cb in zip(cache_a, cache_b):
        if id(ca) not in gdn:
            continue
        n += 1
        for x, y in ((ca[0], cb[0]), (ca[1], cb[1])):
            assert x.shape == y.shape
            assert mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max() < 2e-4
    assert n == len(gdn)


def test_a_gated_round_restores_the_pending_states():
    """A verify built and discarded (a snapshot restore) leaves the pending
    replay and conv window in place for the next verify."""
    import gmlx.spec.speculative as sp

    lm, args = _lm(True)
    mx.random.seed(2)
    vocab = args.vocab_size
    cache = lm.make_cache()
    mx.eval(lm(mx.random.randint(0, vocab, (1, 9)), cache=cache).logits)
    block = mx.random.randint(0, vocab, (1, 4))
    _, _, sink = lm.speculative_verify_hidden(block, cache)
    lm.rollback_speculative_cache(cache, sink, 1, 4)
    snap = sp._cache_snapshot(cache)
    assert snap is not None
    lm.speculative_verify_hidden(block, cache)
    sp._cache_restore(snap)
    for c in _gdn_caches(sink):
        assert c._gdn_replay[0] is c[1] and c._gdn_conv[0] is c[0]


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("accepted", [[2, 0], [0, 3], [3, 1]])
def test_a_batch_rolls_each_row_back_on_the_fused_forms(v2, accepted):
    """Two rows verify a block of 4 on the one-kernel (records) or the
    two-kernel (intermediates) form and each rolls back to its own accept
    count, a row that kept the whole block included: each row then decodes
    what it decodes after the same verify and rollback alone."""
    lm, args = _lm(v2)
    mx.random.seed(5)
    prompts = mx.random.randint(0, args.vocab_size, (2, 7))
    block = mx.random.randint(0, args.vocab_size, (2, 4))
    nxt = mx.random.randint(0, args.vocab_size, (2, 1))
    cache = _served_batch(lm, [prompts[:1], prompts[1:]])
    _, _, sink = lm.speculative_verify_hidden(block, cache)
    gdn = [e for e in sink if e["kind"] == "gdn"]
    assert gdn
    if v2:
        assert all(e.get("records") is not None for e in gdn)
    else:
        assert all(e.get("records") is None and e["inter"] is not None
                   for e in gdn)
    lm.rollback_speculative_cache(cache, sink, accepted, 4)
    batch = lm(nxt, cache=cache).logits
    mx.eval(batch)
    for r, a in enumerate(accepted):
        own = lm.make_cache()
        lm(prompts[r:r + 1], cache=own)
        _, _, s1 = lm.speculative_verify_hidden(block[r:r + 1], own)
        lm.rollback_speculative_cache(own, s1, a, 4)
        ref = lm(nxt[r:r + 1], cache=own).logits
        mx.eval(ref)
        assert mx.abs(batch[r:r + 1] - ref).max().item() < 2e-3, r
        for c, o in zip(cache, own):
            if isinstance(o, q4.ArraysCache):
                for slot in (0, 1):
                    got = c[slot][r:r + 1].astype(mx.float32)
                    want = o[slot].astype(mx.float32)
                    assert mx.abs(got - want).max().item() < 1e-4, (r, slot)


def test_a_target_with_a_plain_attention_layer_keeps_one_accept_count():
    """Only QSA caches trim rows apart: a target with a plain attention
    layer keeps its batch at one accept count and one row of width."""
    from gmlx.load.config_synth import synthesize_config
    from gmlx.models.qwen4_exp.model import ModelArgs
    from gmlx.spec.speculative import _ragged_rollback

    from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta

    meta = _qwen4exp_meta(True, False)
    meta["qwen4exp.full_attention_interval"] = 2
    meta["qwen4exp.attention.compress_ratios"] = [0, 4, 0, 0]
    mixed = Qwen4ExpSpecLM(ModelArgs.from_dict(
        synthesize_config(meta, _QWEN4EXP_SHAPES)))
    assert not _ragged_rollback(mixed)
    assert mixed.requires_uniform_batch_acceptance
    lm, _ = _lm(True)
    assert _ragged_rollback(lm) and not lm.requires_uniform_batch_acceptance


# -- split conv window decode ---------------------------------------------


def _decode_walk(split, monkeypatch, steps=3):
    """Prefill, decode steps, a verify rolled back to half its block (the
    next step replays the pending records), more decode steps. Returns the
    logits of every step and the GDN caches' windows and states."""
    monkeypatch.setenv("GMLX_GDN_SPLIT_CONV", "1" if split else "0")
    gp._gdn_split_conv_on.cache_clear()
    calls = []
    real = gp._gdn_split_decode_kernels

    def counted(i):
        return lambda *a, **k: calls.append(i) or real[i](*a, **k)

    monkeypatch.setattr(gp, "_gdn_split_decode_kernels",
                        (counted(0), counted(1)))
    lm, args = _lm(True)
    mx.random.seed(8)
    vocab = args.vocab_size
    cache = lm.make_cache()
    out = [lm(mx.random.randint(0, vocab, (1, 9)), cache=cache).logits]
    for _ in range(steps):
        out.append(lm(mx.random.randint(0, vocab, (1, 1)), cache=cache).logits)
    _, _, sink = lm.speculative_verify_hidden(
        mx.random.randint(0, vocab, (1, 4)), cache)
    lm.rollback_speculative_cache(cache, sink, 1, 4)
    for _ in range(steps):
        out.append(lm(mx.random.randint(0, vocab, (1, 1)), cache=cache).logits)
    gdn = _gdn_caches(sink)
    out += [a for c in gdn for a in (c[0], c[1])]
    mx.eval(out)
    gp._gdn_split_conv_on.cache_clear()
    return out, calls, len(gdn)


def test_split_window_decode_has_the_bits_of_the_joined_window(monkeypatch):
    """The decode kernel that reads the cached conv rows and the step's row
    in place and writes the next window matches the one that reads a
    concatenated window, on plain steps and on a step that replays a
    rollback's records."""
    got, calls, n = _decode_walk(True, monkeypatch)
    want, none, _ = _decode_walk(False, monkeypatch)
    assert none == []
    assert calls.count(1) == n and calls.count(0) == 5 * n
    for a, b in zip(got, want, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert mx.array_equal(a, b)
