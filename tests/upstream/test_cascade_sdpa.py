"""Shared-prefix cascade decode route: claim gates, fused-kernel numerics
vs the masked reference on stamped caches, ragged left pads, stamp
formation and install hygiene. The owned batch caches carry the stamp
through filter and extend (tests/cache/test_owned_cascade_stamp.py).

Numerics require the mlx_kquant fused op (GPU); those tests skip on
platforms where the op is unavailable. Stamp-detection tests are pure
host logic and always run."""

import mlx.core as mx
import pytest

import importlib

from gmlx._vendor.mlx_lm.models import llama as llama_mod

import gmlx.upstream.cascade_sdpa as cs
from gmlx.upstream.patching import wrapped_with

_SEAM_MODS = []
for _pkg, _name in cs._MODULES:
    try:
        _mod = importlib.import_module(f"{_pkg}.{_name}")
    except ImportError:
        continue
    if getattr(_mod, "scaled_dot_product_attention", None) is not None:
        _SEAM_MODS.append(_mod)


def _has_cascade_op():
    try:
        from mlx_kquant import sdpa_decode_gqa_cascade  # noqa: F401
    except ImportError:
        return False
    return mx.default_device() == mx.Device(mx.gpu)


@pytest.fixture(scope="module", autouse=True)
def _fresh_route_state():
    """Other suites can leave cs._installed_route latched while the seam
    symbols hold a chain without the cascade route (a teardown elsewhere
    rebound them). Clear the latch so _install() wraps fresh on whatever
    chain exists, and restore the entry state on exit instead of severing
    chains to import-time symbols."""
    snap = [(m, m.scaled_dot_product_attention) for m in _SEAM_MODS]
    snap_route = cs._installed_route
    snap_stamp = cs._installed_stamp
    cs._installed_route = False
    yield
    for m, fn in snap:
        m.scaled_dot_product_attention = fn
    cs._installed_route = snap_route
    cs._installed_stamp = snap_stamp


class _FakeBatchCache:
    def __init__(self, pads, P=None):
        self.left_padding = mx.array(pads)
        self._right_padding = None
        if P is not None:
            self._gmlx_cascade = {"P": P}


def _install():
    assert cs.install_cascade_sdpa()


def _shared_batch(B, hq, hkv, P, sp, pads, d=128, dtype=mx.float16):
    """[B, hkv, maxpad+P+sp, d] buffer whose rows carry one shared prefix
    copy at [pads[b], pads[b]+P) and private tails after it."""
    mx.random.seed(11)
    L = max(pads) + P + sp
    kb = mx.random.normal((B, hkv, L, d)).astype(dtype)
    vb = mx.random.normal((B, hkv, L, d)).astype(dtype)
    pk = kb[0:1, :, pads[0]:pads[0] + P]
    pv = vb[0:1, :, pads[0]:pads[0] + P]
    rk, rv = [], []
    for b in range(B):
        rk.append(mx.concatenate(
            [kb[b:b + 1, :, :pads[b]], pk, kb[b:b + 1, :, pads[b] + P:]],
            axis=2))
        rv.append(mx.concatenate(
            [vb[b:b + 1, :, :pads[b]], pv, vb[b:b + 1, :, pads[b] + P:]],
            axis=2))
    k = mx.concatenate(rk, axis=0)
    v = mx.concatenate(rv, axis=0)
    q = mx.random.normal((B, hq, 1, d)).astype(dtype)
    mx.eval(q, k, v)
    return q, k, v


def _masked_ref(q, k, v, pads, scale):
    B, hkv, L, d = k.shape
    hq = q.shape[1]
    kr = mx.repeat(k, hq // hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, hq // hkv, axis=1).astype(mx.float32)
    s = (q.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2)
    pos = mx.arange(L)[None, :]
    keep = pos >= mx.array(pads)[:, None]
    bias = mx.where(keep, mx.zeros(keep.shape),
                    mx.full(keep.shape, -mx.inf))[:, None, None, :]
    return mx.softmax(s + bias, axis=-1) @ vr


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
@pytest.mark.parametrize("pads", [[0, 0, 0, 0], [0, 64, 128, 32]])
def test_route_matches_masked_reference(monkeypatch, pads):
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P, sp = 2048, 96
    q, k, v = _shared_batch(4, 16, 8, P, sp, pads)
    cache = _FakeBatchCache(pads, P=P)
    n0 = cs.claims()
    got = llama_mod.scaled_dot_product_attention(
        q, k, v, cache=cache, scale=0.125, mask=None)
    assert cs.claims() == n0 + 1
    ref = _masked_ref(q, k, v, pads, 0.125)
    err = mx.abs(got.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"cascade vs masked ref err={err}"


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_non_claims_fall_through(monkeypatch):
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P = 1024
    q, k, v = _shared_batch(2, 16, 8, P, 64, [0, 0])
    n0 = cs.claims()

    # no stamp
    llama_mod.scaled_dot_product_attention(
        q, k, v, cache=_FakeBatchCache([0, 0]), scale=0.125, mask=None)
    # B == 1
    llama_mod.scaled_dot_product_attention(
        q[:1], k[:1], v[:1], cache=_FakeBatchCache([0], P=P), scale=0.125,
        mask=None)
    # quantized cache (checked via _claim: the stock fallback would then
    # route the fake into the real quantized path and fail on its own)
    qc = _FakeBatchCache([0, 0], P=P)
    qc.bits = 8
    assert cs._claim(q, k, v, qc, 0.125, None, None) is None
    # P below MIN_P
    llama_mod.scaled_dot_product_attention(
        q, k, v, cache=_FakeBatchCache([0, 0], P=128), scale=0.125, mask=None)
    # verify width (qL > 1)
    q2 = mx.concatenate([q, q], axis=2)
    llama_mod.scaled_dot_product_attention(
        q2, k, v, cache=_FakeBatchCache([0, 0], P=P), scale=0.125, mask=None)
    assert cs.claims() == n0


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
@pytest.mark.parametrize("qL,pads", [(4, [0, 0, 0]), (8, [0, 64, 32])])
def test_route_verify_width_matches_masked_reference(monkeypatch, qL, pads):
    """qL 2..8 claims: end-aligned causal on each row's private tail plus
    full shared visibility, ragged left pads included."""
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P, sp = 2048, 96
    B, hq, hkv = 3, 8, 4
    mx.random.seed(17)
    L = max(pads) + P + sp
    kb = mx.random.normal((B, hkv, L, 128)).astype(mx.float16)
    vb = mx.random.normal((B, hkv, L, 128)).astype(mx.float16)
    pk = kb[0:1, :, pads[0]:pads[0] + P]
    pv = vb[0:1, :, pads[0]:pads[0] + P]
    rk, rv = [], []
    for b in range(B):
        rk.append(mx.concatenate(
            [kb[b:b + 1, :, :pads[b]], pk, kb[b:b + 1, :, pads[b] + P:]],
            axis=2))
        rv.append(mx.concatenate(
            [vb[b:b + 1, :, :pads[b]], pv, vb[b:b + 1, :, pads[b] + P:]],
            axis=2))
    k = mx.concatenate(rk, axis=0)
    v = mx.concatenate(rv, axis=0)
    q = mx.random.normal((B, hq, qL, 128)).astype(mx.float16)
    cache = _FakeBatchCache(pads, P=P)
    n0 = cs.claims()
    got = llama_mod.scaled_dot_product_attention(
        q, k, v, cache=cache, scale=0.088, mask="causal")
    assert cs.claims() == n0 + 1

    kr = mx.repeat(k, hq // hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, hq // hkv, axis=1).astype(mx.float32)
    sc = (q.astype(mx.float32) * 0.088) @ kr.swapaxes(-1, -2)
    pos = mx.arange(L)[None, None, None, :]
    end = (L - qL) + mx.arange(qL)[None, None, :, None]
    pad = mx.array(pads)[:, None, None, None]
    keep = (pos >= pad) & (pos <= end)
    ref = mx.softmax(
        mx.where(keep, sc, mx.array(-mx.inf)), axis=-1) @ vr
    err = mx.abs(got.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"verify-width cascade err={err}"

    # None mask at verify width = unmasked block: never claimed
    llama_mod.scaled_dot_product_attention(
        q, k, v, cache=_FakeBatchCache(pads, P=P), scale=0.088, mask=None)
    assert cs.claims() == n0 + 1
    # over the folded-row cap (3 * 2 * 8 = 48 ok; force with wider gqa)
    qw = mx.random.normal((B, 32, 8, 128)).astype(mx.float16)
    llama_mod.scaled_dot_product_attention(
        qw, k, v, cache=_FakeBatchCache(pads, P=P), scale=0.088,
        mask="causal")
    assert cs.claims() == n0 + 1


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_qwen_owned_path_claims(monkeypatch):
    """The owned qwen left-padded decode resolver routes stamped B>1
    qL==1 calls through the cascade claim before the ragged kernels."""
    import gmlx.models.qwen35.attn as qa

    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P, pads = 1024, [0, 64, 32]
    q, k, v = _shared_batch(3, 16, 8, P, 96, pads)
    cache = _FakeBatchCache(pads, P=P)
    n0 = cs.claims()
    got = qa._left_padded_attention(q, k, v, cache=cache, scale=0.125,
                                    mask=None)
    assert cs.claims() == n0 + 1
    ref = _masked_ref(q, k, v, pads, 0.125)
    err = mx.abs(got.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"qwen cascade vs masked ref err={err}"

    # kill switch: claim skipped, ragged path answers instead
    monkeypatch.setenv("GMLX_CASCADE_SDPA", "0")
    cache2 = _FakeBatchCache(pads, P=P)
    got2 = qa._left_padded_attention(q, k, v, cache=cache2, scale=0.125,
                                     mask=None)
    assert cs.claims() == n0 + 1
    assert got2 is not None
    err2 = mx.abs(got2.astype(mx.float32) - ref).max().item()
    assert err2 < 2e-2

    # unstamped cache: falls through to ragged, no claim
    cache3 = _FakeBatchCache(pads)
    monkeypatch.delenv("GMLX_CASCADE_SDPA", raising=False)
    qa._left_padded_attention(q, k, v, cache=cache3, scale=0.125, mask=None)
    assert cs.claims() == n0 + 1


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_qwen_owned_verify_width_claims(monkeypatch):
    """The owned qwen verify resolver gives stamped B>1 qL>1 calls one
    fused call per row ahead of the cascade claim; with the per-row route
    off, the claim takes them ahead of the padded masked-sdpa branch."""
    import gmlx.models.qwen35.attn as qa

    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P, sp, qL = 1024, 96, 4
    B, hq, hkv = 2, 16, 8
    pads = [0, 48]
    _, k, v = _shared_batch(B, hq, hkv, P, sp, pads)
    mx.random.seed(23)
    q = mx.random.normal((B, hq, qL, 128)).astype(mx.float16)
    mx.eval(q)
    L = k.shape[-2]

    def _cache(stamped=True):
        c = _FakeBatchCache(pads, P=P if stamped else None)
        c._qwen3_5_decode_left_padding = list(pads)
        return c

    n0 = cs.claims()
    per_row = qa._verify_attention(q, k, v, cache=_cache(), scale=0.088,
                                   mask=None)
    assert cs.claims() == n0
    monkeypatch.setenv("GMLX_QWEN35_VERIFY_FOLD", "0")
    got = qa._verify_attention(q, k, v, cache=_cache(), scale=0.088,
                               mask=None)
    assert cs.claims() == n0 + 1

    # padded verify reference: left-pad visibility + end-aligned causal
    kr = mx.repeat(k, hq // hkv, axis=1).astype(mx.float32)
    vr = mx.repeat(v, hq // hkv, axis=1).astype(mx.float32)
    sc = (q.astype(mx.float32) * 0.088) @ kr.swapaxes(-1, -2)
    pos = mx.arange(L)[None, None, None, :]
    end = (L - qL) + mx.arange(qL)[None, None, :, None]
    pad = mx.array(pads)[:, None, None, None]
    keep = (pos >= pad) & (pos <= end)
    ref = mx.softmax(
        mx.where(keep, sc, mx.array(-mx.inf)), axis=-1) @ vr
    err = mx.abs(got.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"qwen verify-width cascade err={err}"
    err0 = mx.abs(per_row.astype(mx.float32) - ref).max().item()
    assert err0 < 2e-2, f"qwen verify-width per-row err={err0}"

    # kill switch: masked-sdpa branch answers instead, no claim
    monkeypatch.setenv("GMLX_CASCADE_SDPA", "0")
    got2 = qa._verify_attention(q, k, v, cache=_cache(), scale=0.088,
                                mask=None)
    assert cs.claims() == n0 + 1
    err2 = mx.abs(got2.astype(mx.float32) - ref).max().item()
    assert err2 < 2e-2
    monkeypatch.delenv("GMLX_CASCADE_SDPA", raising=False)

    # unstamped cache: no claim, masked branch still answers
    got3 = qa._verify_attention(q, k, v, cache=_cache(stamped=False),
                                scale=0.088, mask=None)
    assert cs.claims() == n0 + 1
    err3 = mx.abs(got3.astype(mx.float32) - ref).max().item()
    assert err3 < 2e-2

    # width-matched array masks claim too: this tree's masks are always
    # cache-derived pad+causal, and the claim re-derives from pads
    am = mx.zeros((B, 1, qL, L), dtype=q.dtype)
    got4 = qa._verify_attention(q, k, v, cache=_cache(), scale=0.088,
                                mask=am)
    assert cs.claims() == n0 + 2
    err4 = mx.abs(got4.astype(mx.float32) - ref).max().item()
    assert err4 < 2e-2

    # right padding: claim declines, masked branch answers
    c5 = _cache()
    c5._right_padding = [0, 1]
    qa._verify_attention(q, k, v, cache=c5, scale=0.088, mask=None)
    assert cs.claims() == n0 + 2


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_starts_memoized_on_pad_identity(monkeypatch):
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P = 1024
    pads = [0, 32]
    q, k, v = _shared_batch(2, 16, 8, P, 64, pads)
    cache = _FakeBatchCache(pads, P=P)
    llama_mod.scaled_dot_product_attention(
        q, k, v, cache=cache, scale=0.125, mask=None)
    memo = cache._gmlx_casc_starts
    llama_mod.scaled_dot_product_attention(
        q, k, v, cache=cache, scale=0.125, mask=None)
    assert cache._gmlx_casc_starts is memo
    cache.left_padding = mx.array(pads)  # rebinding invalidates
    llama_mod.scaled_dot_product_attention(
        q, k, v, cache=cache, scale=0.125, mask=None)
    assert cache._gmlx_casc_starts is not memo


def test_a_stamped_decode_on_the_cpu_device_is_not_claimed(monkeypatch):
    """The fused op has no CPU kernel and refuses a CPU stream only at
    eval, past the claim's except. A stamped decode step on the CPU device,
    as `gmlx run --stream-cpu` runs it, falls through to the seam's
    original and evaluates."""
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        pads = [0, 64, 128, 32]
        q, k, v = _shared_batch(4, 16, 8, 2048, 96, pads)
        cache = _FakeBatchCache(pads, P=2048)
        assert cs._claim(q, k, v, cache, 0.125, None, None) is None
        n0 = cs.claims()
        out = llama_mod.scaled_dot_product_attention(
            q, k, v, cache=cache, scale=0.125, mask=None)
        mx.eval(out)
    finally:
        mx.set_default_device(prev)
    assert cs.claims() == n0


def test_install_idempotent_and_killable(monkeypatch):
    _install()
    route = llama_mod.scaled_dot_product_attention
    assert cs.install_cascade_sdpa()
    assert llama_mod.scaled_dot_product_attention is route
    monkeypatch.setenv("GMLX_CASCADE_SDPA", "0")
    cs._installed_route = False
    assert not cs.install_cascade_sdpa()


@pytest.mark.parametrize("origin", ["gmlx._vendor.mlx_lm.models.cache",
                                    "gmlx._vendor.mlx_vlm.models.cache"])
def test_rotating_cache_declined_past_window(monkeypatch, origin):
    """A stamped BatchRotatingKVCache past its window holds a trimmed,
    rotated buffer with negative pads that its updates move in place.
    Claiming it attends the wrong slots and other rows' keys, so the
    route declines it; a BatchKVCache with the same stamp still claims.
    Host-only: a spy stands in for the fused op."""
    import mlx_kquant

    cm = pytest.importorskip(origin)
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "16")
    calls = []

    def spy(q, *a, **kw):
        calls.append(q.shape)
        return mx.zeros(q.shape, q.dtype)

    monkeypatch.setattr(mlx_kquant, "sdpa_decode_gqa_cascade", spy,
                        raising=False)
    # The spy stands in for the Metal kernel, so the claim runs on either
    # device.
    monkeypatch.setattr(cs, "cpu_default_device", lambda: False)
    route = llama_mod.scaled_dot_product_attention
    W, P, suf, hq, hkv, d = 64, 96, [10, 7], 4, 2, 64
    L = P + max(suf)
    pads = [L - P - s for s in suf]
    rows = [_rb(list(range(P)) + [1000 + 100 * b + j for j in range(s)])
            for b, s in enumerate(suf)]
    mx.random.seed(5)
    kv = mx.random.normal((2, hkv, L, d)).astype(mx.float16)

    def decode(cache, **mask_kw):
        assert cs._stamp_caches([cache], rows)
        for s in range(0, L, 32):
            cache.update_and_fetch(kv[:, :, s:s + 32], kv[:, :, s:s + 32])
        for _ in range(4):
            mask = cache.make_mask(1, **mask_kw)  # models mask first
            nk = mx.random.normal((2, hkv, 1, d)).astype(mx.float16)
            k, v = cache.update_and_fetch(nk, nk)
            q = mx.random.normal((2, hq, 1, d)).astype(mx.float16)
            got = route(q, k, v, cache=cache, scale=0.125, mask=mask)
            ref = route._gmlx_orig(q, k, v, cache=cache, scale=0.125,
                                   mask=mask)
            yield got, ref

    rot = cm.BatchRotatingKVCache(max_size=W, left_padding=pads)
    for got, ref in decode(rot, window_size=W):
        assert mx.array_equal(got, ref)
    assert rot.rotated and min(rot.left_padding.tolist()) < 0
    assert calls == []

    for _ in decode(cm.BatchKVCache(left_padding=pads)):
        pass
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# Stamp v3: token-prefix currency (host-only)
# ---------------------------------------------------------------------------


def _rb(ids):
    return cs._row_bytes(ids)


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_kv_q8_claim(monkeypatch):
    """Quantized batch caches (bits 8, group 64) claim through the fused
    op's q8 operands; other quant configs decline."""

    class _FakeQuantCache(_FakeBatchCache):
        bits = 8
        group_size = 64

    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "256")
    P, pads = 1024, [0, 64, 32]
    q, k, v = _shared_batch(3, 16, 8, P, 96, pads)
    kq_t = mx.quantize(k, group_size=64, bits=8)
    vq_t = mx.quantize(v, group_size=64, bits=8)
    cache = _FakeQuantCache(pads, P=P)
    n0 = cs.claims()
    got = cs._claim(q, kq_t, vq_t, cache, 0.125, None, None)
    assert got is not None
    assert cs.claims() == n0 + 1

    kd = mx.dequantize(*kq_t, group_size=64, bits=8).astype(mx.float16)
    vd = mx.dequantize(*vq_t, group_size=64, bits=8).astype(mx.float16)
    ref = _masked_ref(q, kd, vd, pads, 0.125)
    err = mx.abs(got.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"kv_q8 cascade vs dequant masked ref err={err}"

    # verify width composes with q8 operands
    q5 = mx.random.normal((3, 16, 5, 128)).astype(mx.float16)
    got5 = cs._claim(q5, kq_t, vq_t, _FakeQuantCache(pads, P=P), 0.125,
                     "causal", None)
    assert got5 is not None
    assert got5.shape == q5.shape

    # wrong quant config declines: bits 4
    class _FakeQ4(_FakeBatchCache):
        bits = 4
        group_size = 64

    n1 = cs.claims()
    assert cs._claim(q, kq_t, vq_t, _FakeQ4(pads, P=P), 0.125,
                     None, None) is None
    assert cs.claims() == n1


def test_carry_stamp():
    """Owned prefill merge rebuilds cache objects; carry_stamp moves the
    formation stamp onto the merged cache."""
    src = _FakeBatchCache([0, 0], P=512)
    dst = _FakeBatchCache([0, 0])
    cs.carry_stamp(src, dst)
    assert dst._gmlx_cascade == src._gmlx_cascade
    # unstamped src is a no-op
    dst2 = _FakeBatchCache([0, 0])
    cs.carry_stamp(_FakeBatchCache([0, 0]), dst2)
    assert "_gmlx_cascade" not in dst2.__dict__


def test_stamp_no_common_prefix_no_stamp():
    cache = _FakeBatchCache([0, 0])
    assert not cs._stamp_caches([cache], [_rb([1, 2]), _rb([3, 4])])
    assert not hasattr(cache, "_gmlx_cascade")


class _FakePromptBatch:
    def __init__(self, rows, apc_meta=None, rp=None):
        import mlx.core as mx

        self.prompt_cache = [_FakeBatchCache([0] * len(rows))]
        self._apc_meta = apc_meta
        L = max(len(r) for r in rows)
        self._left_padding_per_row = [L - len(r) for r in rows]
        self._right_pad_per_row = rp or [0] * len(rows)
        self._input_ids = mx.array(
            [[0] * (L - len(r)) + list(r) for r in rows])


def test_rows_from_prompt_batch_cold():
    pre = list(range(48))
    pb = _FakePromptBatch([pre + [7], pre])
    rows = cs._rows_from_prompt_batch(pb)
    assert rows == [_rb(pre + [7]), _rb(pre)]


def test_rows_from_prompt_batch_empty_meta_is_cold():
    """PPB normalizes absent meta to [] (kv-quantized serving disables
    APC): an empty list must fall through to the _input_ids currency,
    not read as meta-without-ids."""
    pre = list(range(48))
    pb = _FakePromptBatch([pre + [7], pre], apc_meta=[])
    rows = cs._rows_from_prompt_batch(pb)
    assert rows == [_rb(pre + [7]), _rb(pre)]


def test_rows_from_prompt_batch_apc_meta_wins():
    full = list(range(64))
    pb = _FakePromptBatch([[1, 2], [3, 4]],
                          apc_meta=[{"full_input_ids": full},
                                    {"full_input_ids": full + [5]}])
    rows = cs._rows_from_prompt_batch(pb)
    assert rows == [_rb(full), _rb(full + [5])]
    # meta present but incomplete: bail rather than mix currencies
    pb2 = _FakePromptBatch([[1, 2], [3, 4]],
                           apc_meta=[{"full_input_ids": full}, {}])
    assert cs._rows_from_prompt_batch(pb2) is None


def test_stamped_ppb_init_wrapper():
    pre = list(range(40))

    def fake_init(self, rows=None):
        _FakePromptBatch.__init__(self, rows)

    wrapped = cs._make_stamped_ppb_init(fake_init)
    pb = _FakePromptBatch.__new__(_FakePromptBatch)
    wrapped(pb, rows=[pre + [1], pre + [2]])
    assert pb.prompt_cache[0]._gmlx_cascade["P"] == 40


def test_extend_cache_lift_carries_stamp():
    pre = list(range(50))

    class _Plain:
        pass

    def fake_extend_cache(a, b):
        out = []
        for ca, cb in zip(a, b):
            oc = _Plain()  # simulates the merge([ca]) lift: attrs dropped
            out.append(oc)
        return out

    wrapped = cs._make_stamped_extend_cache(fake_extend_cache)
    ca, cb = _FakeBatchCache([0]), _FakeBatchCache([0])
    cs._stamp_caches([ca], [_rb(pre + [1])])
    cs._stamp_caches([cb], [_rb(pre + [2])])
    out = wrapped([ca], [cb])
    assert out[0]._gmlx_cascade["P"] == 50
    assert len(out[0]._gmlx_cascade["tok"]) == 2
    # unstamped side clears
    out2 = wrapped([ca], [_FakeBatchCache([0])])
    assert not hasattr(out2[0], "_gmlx_cascade")


def test_stamp_install_killable(monkeypatch):
    monkeypatch.setenv("GMLX_CASCADE_SDPA", "0")
    cs._installed_stamp = False
    assert not cs.install_cascade_stamp()


def test_stamp_install_real_seams(monkeypatch):
    """The stamp is somewhere in each chain: another installer, such as
    the kvarn fast path, may wrap on top of it."""
    monkeypatch.delenv("GMLX_CASCADE_SDPA", raising=False)
    cs._installed_stamp = False
    from gmlx._vendor.mlx_vlm.generate import ar

    orig_init = ar.PromptProcessingBatch.__init__
    orig_ext = ar._extend_cache
    try:
        assert cs.install_cascade_stamp()
        assert wrapped_with(ar.PromptProcessingBatch.__init__,
                            "_gmlx_cascade_stamp")
        assert wrapped_with(ar._extend_cache, "_gmlx_cascade_stamp")
        assert cs.install_cascade_stamp()  # idempotent
    finally:
        ar.PromptProcessingBatch.__init__ = orig_init
        ar._extend_cache = orig_ext
        cs._installed_stamp = False


# A row the speculative engine restores from the prompt cache keeps the
# formation stamp, so a batch it joins keeps the shared prefix route.

_SHARED = list(range(900, 996))


def _hd_hybrid_cache(p, seed=0):
    """The checkpoint tier's hybrid layout, with attention layers of 8 KV
    heads of 128, the shape the route claims."""
    from test_ckpt_tier import make_hybrid_cache

    caches = make_hybrid_cache(p, seed)
    for i, c in enumerate(caches):
        if hasattr(c, "keys"):
            mx.random.seed(seed * 1000 + i)
            k = mx.random.normal((1, 8, p, 128)).astype(mx.float16)
            c.state = (k, k)
    return caches


def _restore_row(ids, stamp_row=None):
    """Store the shared prefix as a checkpoint, then restore it into a
    stamped single-row speculative prompt batch for ``ids`` and prefill
    the rest, as the engine's first prompt step and chunks do."""
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.apc import APCManager
    import gmlx.spec.ckpt as ckpt
    import gmlx.spec.engine as se
    import gmlx.spec.mtp_prefill as mtp_prefill
    from test_spec_apc_salt import _l1_batch

    se._bind_l1_view()
    man = APCManager(num_blocks=256, block_size=16)
    model = SimpleNamespace(
        _kq_apc_manager=man, _kq_apc_mode="exact", config=SimpleNamespace(),
        make_cache=lambda: _hd_hybrid_cache(0))
    first = _l1_batch(model, _SHARED + list(range(50, 74)), 111)
    mtp_prefill._mtp_prefill_init(first)
    cl = int(first._apc_meta[0]["checkpoint_len"])
    first.prompt_cache = _hd_hybrid_cache(cl, seed=1)
    first._row_real_tokens_processed = lambda idx: cl
    ckpt._ckpt_mid_prefill_store(first)

    batch = _l1_batch(model, ids, 111)
    batch.prompt_cache = _hd_hybrid_cache(0)
    cs._stamp_caches(batch.prompt_cache, [cs._row_bytes(stamp_row or ids)])
    mtp_prefill._mtp_prefill_init(batch)
    assert batch._mtp_l1_prefix_len == len(_SHARED)
    kv = batch.prompt_cache[0]
    rest = len(ids) - len(_SHARED)
    k = mx.random.normal((1, 8, rest, 128)).astype(mx.float16)
    kv.update_and_fetch(k, k)
    return batch.prompt_cache


def _join_and_step(rows, row_cache):
    """A stamped live batch of ``rows`` takes in ``row_cache`` through the
    engine's join, then runs one decode step; returns the joined cache."""
    from gmlx.cache import kv_cache as owned
    from gmlx.spec.speculative import _lift_injected_cache

    lens = [len(r) for r in rows]
    live = owned.BatchKVCache([max(lens) - n for n in lens])
    k = mx.random.normal((len(rows), 8, max(lens), 128)).astype(mx.float16)
    live.update_and_fetch(k, k)
    cs._stamp_caches([live], [cs._row_bytes(r) for r in rows])
    live.extend(_lift_injected_cache(live, row_cache))
    b = len(rows) + 1
    kn = mx.random.normal((b, 8, 1, 128)).astype(mx.float16)
    keys, values = live.update_and_fetch(kn, kn)
    q = mx.random.normal((b, 16, 1, 128)).astype(mx.float16)
    mx.eval(llama_mod.scaled_dot_product_attention(
        q, keys, values, cache=live, scale=0.088, mask=None))
    return live


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_a_restored_row_joins_a_stamped_batch_and_the_step_claims(monkeypatch):
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "64")
    ids = _SHARED + list(range(700, 740))
    restored = _restore_row(ids)
    want = {"P": len(ids), "tok": (cs._row_bytes(ids),)}
    assert [c.__dict__.get("_gmlx_cascade") for c in restored] == \
        [want] * len(restored)
    n0 = cs.claims()
    live = _join_and_step([_SHARED + [1, 2, 3], _SHARED + [4, 5]], restored[0])
    assert live._gmlx_cascade["P"] == len(_SHARED)
    assert cs.claims() == n0 + 1


@pytest.mark.skipif(not _has_cascade_op(), reason="fused cascade op needs GPU")
def test_a_restored_row_with_another_prefix_leaves_the_batch_unstamped(
        monkeypatch):
    _install()
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "64")
    restored = _restore_row(_SHARED + list(range(700, 740)))
    n0 = cs.claims()
    other = list(range(5000, 5096))
    live = _join_and_step([other + [1, 2, 3], other + [4, 5]], restored[0])
    assert "_gmlx_cascade" not in live.__dict__
    assert cs.claims() == n0


def test_a_restore_under_another_row_s_stamp_stamps_nothing():
    ids = _SHARED + list(range(700, 740))
    restored = _restore_row(ids, stamp_row=_SHARED + list(range(800, 840)))
    assert all("_gmlx_cascade" not in c.__dict__ for c in restored)


def test_cascade_lcp_matches_commonprefix_and_extend_memoizes(monkeypatch):
    import os
    from types import SimpleNamespace
    from gmlx.cache import kv_cache as owned

    cases = [
        [],
        [b""],
        [b"ab", b"ab"],
        [b"abcd" * 5, b"abcd" * 5],
        [b"abcd" * 100 + b"1234", b"abcd" * 100 + b"1235"],
        [b"abcd" * 100 + b"1234", b"abcd" * 100 + b"5678"],
        [b"xxxx" * 8, b"yyyy" * 8],
        [b"abcd" * 20 + b"1234", b"abcd" * 15 + b"9999", b"abcd" * 12 + b"8888"],
        [b"abcd" * 3 + b"xy", b"abcd" * 3 + b"xz"],
    ]
    for rows in cases:
        want = 0 if (not rows or any(not r for r in rows)) else (
            len(os.path.commonprefix(rows)) // 4
        )
        assert owned._cascade_lcp(rows) == want

    # Memoize _cascade_merge across layers sharing identical stamps in one extend.
    calls = []
    orig_merge = cs._cascade_merge

    def spy_merge(sa, sb):
        calls.append(1)
        return orig_merge(sa, sb)

    monkeypatch.setattr(cs, "_cascade_merge", spy_merge)
    tok_a = (cs._row_bytes(list(range(64))),)
    tok_b = (cs._row_bytes(list(range(50)) + [999] * 14),)
    a = [SimpleNamespace(_gmlx_cascade={"P": 64, "tok": tok_a}) for _ in range(8)]
    b = [SimpleNamespace(_gmlx_cascade={"P": 64, "tok": tok_b}) for _ in range(8)]
    wrapped = cs._make_stamped_extend_cache(lambda x, y: list(x))
    out = wrapped(a, b)
    assert len(calls) == 1
    assert all(c._gmlx_cascade["P"] == 50 for c in out)
    # Distinct dicts per layer so a later per-layer update cannot alias peers.
    assert len({id(c._gmlx_cascade) for c in out}) == 8

    # Per-layer tuple wrappers (as _cascade_filter produces) still hit the memo
    # because the underlying row byte objects are shared across layers.
    calls.clear()
    row_a = tok_a[0]
    row_b = tok_b[0]
    a_filt = [SimpleNamespace(_gmlx_cascade={"P": 64, "tok": (row_a,)}) for _ in range(8)]
    b_filt = [SimpleNamespace(_gmlx_cascade={"P": 64, "tok": (row_b,)}) for _ in range(8)]
    out2 = wrapped(a_filt, b_filt)
    assert len(calls) == 1
    assert all(c._gmlx_cascade["P"] == 50 for c in out2)
