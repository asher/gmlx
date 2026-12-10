"""hd512/hd256 speculative-verify routes: numerics vs stock SDPA + gating."""

import contextlib
import os

import mlx.core as mx
import pytest

import gmlx.upstream.attn_hd512 as attn_hd512

HQ, HKV, D = 32, 4, 512
KL = 4096
SCALE = D**-0.5


@pytest.fixture(autouse=True)
def _fresh_install(monkeypatch):
    """Each test's install wraps the SDPA it finds. A flag left set by an
    earlier test over a restored stock SDPA would skip the wrap, and the
    route counters would never move."""
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention",
                        mx.fast.scaled_dot_product_attention)
    monkeypatch.setattr(attn_hd512, "_installed", False)
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", attn_hd512._orig_sdpa)


def _stock_sdpa():
    """The stock kernel, even when an earlier test left the hd512 wrapper
    installed on mx.fast: pinning _orig_sdpa to the wrapper itself makes
    the fallback recurse into the wrapper (an exponential hang under the
    chunked-prefill tile loop)."""
    from gmlx.upstream.patching import under

    return under(mx.fast.scaled_dot_product_attention, attn_hd512._FLAG)

def _rand(qL, kL=KL, hq=HQ, hkv=HKV, d=D):
    # keyed by the shape, so a draw does not depend on which tests ran first
    kq, kk, kv = mx.random.split(mx.random.key(qL * 7919 + kL * 31 + d), 3)
    q = mx.random.normal((1, hq, qL, d), key=kq).astype(mx.bfloat16)
    k = mx.random.normal((1, hkv, kL, d), key=kk).astype(mx.bfloat16)
    v = mx.random.normal((1, hkv, kL, d), key=kv).astype(mx.bfloat16)
    mx.eval(q, k, v)
    return q, k, v


def _ref(q, k, v, causal, scale=SCALE):
    # f32 materialized reference with bottom-right causal alignment
    g = q.shape[1] // k.shape[1]
    qL, kL = q.shape[2], k.shape[2]
    kf = mx.repeat(k.astype(mx.float32), g, axis=1)
    vf = mx.repeat(v.astype(mx.float32), g, axis=1)
    s = (q.astype(mx.float32) * scale) @ kf.swapaxes(-1, -2)
    if causal:
        rows = mx.arange(kL - qL, kL).reshape(qL, 1)
        s = mx.where(mx.arange(kL).reshape(1, kL) <= rows, s, -mx.inf)
    return mx.softmax(s, axis=-1) @ vf


@pytest.mark.parametrize("qL,kL", [(96, 96), (96, 224), (100, 228)])
def test_chunked_prefill_causal_with_cached_prefix(qL, kL, monkeypatch):
    # kL > qL is chunk 2+ of a chunked prefill into an accumulating cache:
    # every query row's causal horizon is offset by the cached prefix.
    monkeypatch.setattr(
        attn_hd512, "_orig_sdpa", _stock_sdpa())
    q, k, v = _rand(qL, kL=kL)
    out = attn_hd512._chunked_prefill(q, k, v, SCALE, "causal", tile=32)
    ref = _ref(q, k, v, True)
    assert out.shape == (1, HQ, qL, D)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"qL={qL} kL={kL} err={err}"


@pytest.mark.parametrize("d", [96, 512])
@pytest.mark.parametrize("qL", [32, 96])
def test_chunked_prefill_unmasked_stays_unmasked(d, qL, monkeypatch):
    # mask=None is *unmasked*, not causal. A bidirectional encoder (the
    # muse-glimmer ViT, hd 96) attends to every key from every query row;
    # treating None as "causal" silently halved its receptive field.
    monkeypatch.setattr(
        attn_hd512, "_orig_sdpa", _stock_sdpa())
    scale = d**-0.5
    q, k, v = _rand(qL, kL=qL, hq=16, hkv=16, d=d)
    out = attn_hd512._chunked_prefill(q, k, v, scale, None, tile=32)
    err = mx.abs(out.astype(mx.float32)
                 - _ref(q, k, v, False, scale=scale)).max().item()
    assert err < 2e-2, f"d={d} qL={qL} err={err}"
    if qL > 32:
        causal_err = mx.abs(out.astype(mx.float32)
                            - _ref(q, k, v, True, scale=scale)).max().item()
        assert causal_err > 1e-2, "unmasked output collapsed onto the causal one"


def test_chunked_prefill_block_diagonal_mask(monkeypatch):
    # the ViT's window attention: a non-causal array mask, sliced per tile
    monkeypatch.setattr(
        attn_hd512, "_orig_sdpa", _stock_sdpa())
    qL, d = 96, 96
    q, k, v = _rand(qL, kL=qL, hq=16, hkv=16, d=d)
    seg = mx.arange(qL) // 32
    mask = (seg[:, None] == seg[None, :])[None, None]
    out = attn_hd512._chunked_prefill(q, k, v, d**-0.5, mask, tile=32)
    ref = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=d**-0.5, mask=mask)
    err = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max().item()
    assert err < 2e-2, f"err={err}"


@pytest.mark.parametrize("qL", [3, 4, 6])
@pytest.mark.parametrize("causal", [True, False])
def test_verify_gemm_matches_reference(qL, causal):
    q, k, v = _rand(qL)
    out = attn_hd512._verify_gemm(q, k, v, SCALE, causal)
    ref = _ref(q, k, v, causal)
    assert out.shape == (1, HQ, qL, D)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"qL={qL} causal={causal} err={err}"


@pytest.mark.parametrize("qL", [3, 4])
def test_verify_gemm_hkv1(qL):
    # gemma-4-12b global layers (Hkv=1): numerically fine but never routed,
    # since stock's broadcast matmul is the same GEMM at one KV head
    q, k, v = _rand(qL, hq=16, hkv=1)
    out = attn_hd512._verify_gemm(q, k, v, SCALE, True)
    err = mx.abs(out.astype(mx.float32) - _ref(q, k, v, True)).max().item()
    assert err < 2e-2
    assert not attn_hd512._verify_gemm_eligible(q, k, v, "causal")


def test_verify_gemm_eligibility():
    ok = _rand(4)
    assert attn_hd512._verify_gemm_eligible(*ok, "causal")
    assert attn_hd512._verify_gemm_eligible(*ok, None)
    # every verify width at 4 KV heads, never decode or past qL 8
    assert attn_hd512._verify_gemm_eligible(*_rand(2), "causal")
    assert attn_hd512._verify_gemm_eligible(*_rand(8), "causal")
    assert not attn_hd512._verify_gemm_eligible(*_rand(1), "causal")
    assert not attn_hd512._verify_gemm_eligible(*_rand(9), "causal")
    # shallow KV stays on stock
    assert not attn_hd512._verify_gemm_eligible(*_rand(4, kL=256), "causal")
    # non-hd512 and array masks fall through
    assert not attn_hd512._verify_gemm_eligible(*_rand(4, d=256), "causal")
    q, k, v = ok
    arr_mask = mx.zeros((4, KL), dtype=mx.bool_)
    assert not attn_hd512._verify_gemm_eligible(q, k, v, arr_mask)


def test_fa_chunks():
    # split sizing: smallest kv-major split with (g/n)*qL <= tile cap
    assert attn_hd512._fa_chunks(4, 4, cap=32) == 1
    assert attn_hd512._fa_chunks(8, 4, cap=32) == 1
    assert attn_hd512._fa_chunks(16, 4, cap=32) == 2   # 122b on 32-row kernel
    assert attn_hd512._fa_chunks(16, 4, cap=64) == 1   # 122b on 64-row kernel
    assert attn_hd512._fa_chunks(16, 5, cap=32) == 4
    assert attn_hd512._fa_chunks(16, 5, cap=64) == 2
    assert attn_hd512._fa_chunks(12, 5, cap=32) == 2
    assert attn_hd512._fa_chunks(14, 5, cap=32) is None  # 14 % {2,4} != 0
    # live cap must be a real tile size when the kernel is present
    if attn_hd512._HAS_FA_VERIFY:
        assert attn_hd512._FA_MAX_ROWS in (32, 64)


def _routed_sdpa(q, k, v, scale):
    # causal call through the installed wrapper, with the routes it bumped
    attn_hd512.install_hd512_sdpa()
    before = attn_hd512.route_counts()
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale,
                                               mask="causal")
    after = attn_hd512.route_counts()
    return out, [key[0] for key in after if after[key] > before.get(key, 0)]


_NEEDS_FA = pytest.mark.skipif(
    not attn_hd512._HAS_FA_VERIFY or os.environ.get("KQUANT_FORCE_CPU"),
    reason="mlx_kquant.sdpa_fa_verify unavailable")


@_NEEDS_FA
@pytest.mark.parametrize("hq,hkv,qL", [
    (24, 4, 4),   # in-tile fold (rows 24), the pre-existing single-call path
    (32, 2, 4),   # qwen3.5-122b geometry: gqa16 -> 64 rows -> 2 chunks
    (16, 2, 5),   # gqa8 x 5 = 40 rows -> 2 chunks
    (32, 2, 5),   # gqa16 x 5 = 80 rows -> 4 chunks
])
def test_fa_verify_fold_matches_reference(hq, hkv, qL):
    scale = 256**-0.5
    q, k, v = _rand(qL, kL=KL, hq=hq, hkv=hkv, d=256)
    assert attn_hd512._fa_verify_eligible(q, k, v, "causal")
    attn_hd512.install_hd512_sdpa()
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale,
                                               mask="causal")
    ref = _ref(q, k, v, True, scale=scale)
    assert out.shape == (1, hq, qL, 256)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"hq/hkv={hq}/{hkv} qL={qL} err={err}"


@_NEEDS_FA
@pytest.mark.parametrize("hq,hkv,qL", [
    (16, 2, 4),   # gemma-4-26b-a4b globals: g8 x qL4 = one 32-row tile
    (16, 2, 3),   # 24 rows
    (8, 2, 6),    # gemma-4-e4b globals: g4 x qL6 = 24 rows
    (8, 2, 8),    # 32 rows
])
def test_fa_verify_hd512_fold_matches_reference(hq, hkv, qL):
    q, k, v = _rand(qL, kL=KL, hq=hq, hkv=hkv)
    assert attn_hd512._fa_verify_eligible(q, k, v, "causal")
    out, grew = _routed_sdpa(q, k, v, SCALE)
    assert grew and all(r.startswith("fa_verify") for r in grew), grew
    ref = _ref(q, k, v, True)
    assert out.shape == (1, hq, qL, D)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"hq/hkv={hq}/{hkv} qL={qL} err={err}"


@pytest.mark.parametrize("hq,hkv,qL,kL,want", [
    (32, 4, 1, 1023, None),     # 2+ KV heads: decode from 1024 keys
    (32, 4, 1, 1024, "vector"),
    (16, 2, 1, 1023, None),
    (16, 2, 1, 1024, "vector"),
    (8, 1, 1, 383, None),       # one KV head: every route starts at 384
    (8, 1, 1, 384, "vector"),
    (8, 1, 1, 16384, "vector"),  # 8 rows: vector to 16384 keys, decode too
    (8, 1, 1, 16385, None),
    (16, 1, 1, 8192, "vector"),  # 16 rows: to 8192
    (16, 1, 1, 8193, None),
    (8, 1, 2, 383, None),
    (8, 1, 2, 384, "vector"),
    (8, 1, 2, 8192, "vector"),
    (8, 1, 2, 8193, None),
    (8, 1, 3, 4096, "vector"),  # 24 rows: to 4096
    (8, 1, 3, 4097, None),
    (16, 1, 2, 1024, "vector"),  # 32 rows: to 1024
    (16, 1, 2, 1025, None),
    (16, 1, 3, 1024, None),     # 48 rows: stock at any depth
    (32, 4, 2, 383, None),
    (32, 4, 2, 384, "gemm"),    # 4 KV heads: the GEMM at every verify width
    (32, 4, 8, 65536, "gemm"),
    (16, 2, 2, 384, "vector"),  # 2 KV heads, up to 16 rows: vector
    (8, 2, 5, 384, "vector"),   # 20 rows: vector below 65536 keys, fa from there
    (8, 2, 5, 65535, "vector"),
    (8, 2, 5, 65536, "fa"),
    (16, 2, 3, 1023, None),     # 21 to 31 rows: fa from 1024
    (16, 2, 3, 1024, "fa"),
    (8, 2, 7, 1024, "fa"),
    (8, 2, 8, 512, "gemm"),     # 32 rows: GEMM below 4096, fa from there
    (16, 2, 4, 4095, "gemm"),
    (16, 2, 4, 4096, "fa"),
    (16, 2, 5, 512, "gemm"),    # over 32 rows: GEMM
    (16, 2, 9, 4096, None),     # past qL 8
    (12, 8, 2, 4096, None),     # query heads not a multiple of KV heads
    (8, 0, 2, 4096, None),      # no KV heads
])
def test_hd512_route_table(hq, hkv, qL, kL, want):
    # the table reads shapes only, so the operands stay unevaluated
    q = mx.zeros((1, hq, qL, 512), dtype=mx.bfloat16)
    k = mx.zeros((1, hkv, kL, 512), dtype=mx.bfloat16)
    assert attn_hd512._hd512_route(q, k) == want


def test_hd512_route_max_ql(monkeypatch):
    # GMLX_HD512_MAXQL caps kq.sdpa_vector; a vector shape past it goes to
    # stock, and the other routes do not move
    def route(hq, hkv, qL, kL):
        return attn_hd512._hd512_route(
            mx.zeros((1, hq, qL, 512), dtype=mx.bfloat16),
            mx.zeros((1, hkv, kL, 512), dtype=mx.bfloat16))

    monkeypatch.setattr(attn_hd512, "_MAX_QL", 3)
    assert route(8, 2, 3, 2048) == "vector"
    assert route(8, 2, 4, 2048) is None
    assert route(8, 1, 4, 2048) is None
    assert route(8, 2, 7, 2048) == "fa"
    assert route(32, 4, 4, 2048) == "gemm"


def _gqa_elig(hq, hkv, kL):
    return attn_hd512._gqa_decode_eligible(
        mx.zeros((1, hq, 1, 512), dtype=mx.bfloat16),
        mx.zeros((1, hkv, kL, 512), dtype=mx.bfloat16),
        mx.zeros((1, hkv, kL, 512), dtype=mx.bfloat16), None)


def test_gqa_decode_hd512_eligibility(monkeypatch):
    # Without the tensor-op pass, head_dim 512 decode takes
    # kq.sdpa_decode_gqa from 32768 keys at 4 or more KV heads or a group
    # of 4 or less. 16/2 and one KV head stay on _hd512_route.
    monkeypatch.setattr(attn_hd512, "_GQA_NAX512", False)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 0)
    assert _gqa_elig(32, 4, 32768)
    assert _gqa_elig(8, 2, 32768)
    assert not _gqa_elig(8, 2, 32767)
    assert not _gqa_elig(16, 2, 32768)
    assert not _gqa_elig(8, 1, 32768)
    assert not _gqa_elig(16, 1, 65536)


def _unmasked_elig(hq, hkv, kL, b=1, dtype=mx.bfloat16):
    return attn_hd512._gqa_decode_eligible(
        mx.zeros((b, hq, 1, 128), dtype=dtype),
        mx.zeros((b, hkv, kL, 128), dtype=dtype),
        mx.zeros((b, hkv, kL, 128), dtype=dtype), None)


@pytest.fixture
def _hd128_floors(monkeypatch):
    """The head_dim 128 floors at their defaults, whatever the environment
    set."""
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128", 1024)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128_MID", 2048)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128_MASK", 4096)


def test_gqa_decode_hd128_routes_flint_from_the_floor(_hd128_floors):
    # With no mask, one row with a group of 8 at head_dim 128 takes
    # kq.sdpa_decode_gqa at and above GMLX_GQA_SDPA_MINKV128; a batch stays
    # stock.
    assert _unmasked_elig(32, 4, 1024)
    assert not _unmasked_elig(32, 4, 1023)
    assert not _unmasked_elig(32, 4, 65536, b=2)


# Query and KV heads at GQA groups 2 to 7, in order, with the floor of
# each group: GMLX_GQA_SDPA_MINKV128_MASK at 2 to 4 (the Llama 3 class
# 32/8 is 4), GMLX_GQA_SDPA_MINKV128_MID at 5 to 7.
_GROUPS_2_TO_7 = [(32, 16, 4096), (24, 8, 4096), (32, 8, 4096),
                  (40, 8, 2048), (48, 8, 2048), (56, 8, 2048)]


@pytest.mark.parametrize("hq,hkv,floor", _GROUPS_2_TO_7)
def test_one_unmasked_hd128_row_at_a_group_of_2_to_7_takes_the_kernel_from_its_floor(
        hq, hkv, floor, _hd128_floors):
    # With no mask, as a single-stream decode on a plain KV cache passes,
    # one row at a group of 2 to 7 takes kq.sdpa_decode_gqa from the floor
    # of its group, not from GMLX_GQA_SDPA_MINKV128. A batch with no mask
    # stays stock.
    assert _unmasked_elig(hq, hkv, floor)
    assert _unmasked_elig(hq, hkv, 67000)
    assert not _unmasked_elig(hq, hkv, floor - 1)
    assert not _unmasked_elig(hq, hkv, 1024)
    assert not _unmasked_elig(hq, hkv, 67000, b=2)


@pytest.mark.parametrize("hq,hkv", [(32, 8), (32, 4)])
def test_a_float32_hd128_row_with_no_mask_stays_stock(hq, hkv, _hd128_floors):
    # The kernel takes float16 and bfloat16 only. A float32 row goes to
    # stock up front, where the op would refuse it and warn.
    assert _unmasked_elig(hq, hkv, 67000)
    assert not _unmasked_elig(hq, hkv, 67000, dtype=mx.float32)


@pytest.mark.skipif(bool(os.environ.get("KQUANT_FORCE_CPU")),
                    reason="mlx_kquant.sdpa_decode_gqa runs on the Metal device")
@pytest.mark.parametrize("deep", [False, True], ids=["floor", "17000"])
@pytest.mark.parametrize("hq,hkv,floor", _GROUPS_2_TO_7)
def test_one_unmasked_hd128_row_at_a_group_of_2_to_7_matches_stock(
        hq, hkv, floor, deep, _hd128_floors, monkeypatch):
    """A single-stream decode step at a group of 2 to 7 takes the kernel
    and matches stock SDPA."""
    stock = _stock_sdpa()
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", stock)
    kL = 17000 if deep else floor
    kq_, kk, kv_ = mx.random.split(mx.random.key(hq * 31 + hkv * 7 + kL), 3)
    q = mx.random.normal((1, hq, 1, 128), key=kq_).astype(mx.bfloat16)
    k = mx.random.normal((1, hkv, kL, 128), key=kk).astype(mx.bfloat16)
    v = mx.random.normal((1, hkv, kL, 128), key=kv_).astype(mx.bfloat16)
    mx.eval(q, k, v)
    out, grew = _routed(q, k, v, None)
    assert grew == ["gqa_decode"], grew
    want = stock(q, k, v, scale=128**-0.5, mask=None)
    err = mx.abs(out.astype(mx.float32) - want.astype(mx.float32)).max().item()
    assert err < 2e-3, f"{hq}/{hkv} kL={kL} err={err}"


@contextlib.contextmanager
def _on_the_cpu():
    """The CPU as the default device, as ``gmlx run --stream-cpu`` sets it,
    and the device before it back after."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("hq,hkv,hd,qL,kL,sinks,route", [
    # a group of 4 from its floor
    (32, 8, 128, 1, 4096, False, "gqa_decode"),
    # a group of 8 from its floor
    (32, 4, 128, 1, 1024, False, "gqa_decode"),
    # head dim 64 with sinks, as gpt-oss
    (64, 8, 64, 1, 4096, True, "gqa_decode"),
    # a Gemma 4 global layer at 16/2, as the 26B
    (16, 2, 512, 1, 1024, False, "sdpa_vector"),
    # head dim 256 at a group of 16, as Qwen3.5 122B, from the fa floor
    (32, 2, 256, 1, 32768, False, "fa_decode"),
    # a head dim 128 verify of 4 tokens at a group of 16
    (32, 2, 128, 4, 1024, False, "fa_verify"),
], ids=["hd128-g4", "hd128-g8", "hd64-sinks", "hd512-vector",
        "hd256-fa-decode", "hd128-fa-verify"])
def test_a_decode_on_the_cpu_device_takes_no_kq_route(
        hq, hkv, hd, qL, kL, sinks, route, _hd128_floors, monkeypatch):
    """The kq ops have no CPU kernel and refuse a CPU stream only at eval,
    past the wrapper's fallback. A decode or verify step that takes a kq
    route on the GPU goes to stock on the CPU device and evaluates."""
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", _stock_sdpa())
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV", 4096)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 0)
    monkeypatch.setattr(attn_hd512, "_GQA_HD256", False)
    monkeypatch.setattr(attn_hd512, "_FA_DECODE_MIN_KV", 32768)
    mask = "causal" if qL > 1 else None

    def call():
        kq_, kk, kv_ = mx.random.split(mx.random.key(hq + hd + kL), 3)
        q = mx.random.normal((1, hq, qL, hd), key=kq_).astype(mx.bfloat16)
        k = mx.random.normal((1, hkv, kL, hd), key=kk).astype(mx.bfloat16)
        v = mx.random.normal((1, hkv, kL, hd), key=kv_).astype(mx.bfloat16)
        kw = {"sinks": mx.zeros((hq,), dtype=mx.bfloat16)} if sinks else {}
        out, grew = _routed(q, k, v, mask, **kw)
        mx.eval(out)
        return out, [name.split("(")[0] for name in grew]

    if mx.default_device() == mx.Device(mx.gpu):
        # The same call on the GPU takes the named route, so the call on
        # the CPU below meets the device check, not the route table.
        _, grew = call()
        assert grew == [route], grew
    with _on_the_cpu():
        out, grew = call()
    assert grew == ["stock"], grew
    assert out.shape == (1, hq, qL, hd)


def test_gqa_decode_hd128_group_10_needs_the_wide_probe(monkeypatch):
    # A group of 10 (Ripple, 80/8) takes the op from the same floor, but its
    # 320-thread pass needs a pipeline that fits it. A failed probe keeps
    # stock; a group of 12 is unmeasured and stays stock.
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128", 1024)
    probes = []

    def fake_probe(dtype, hd, group):
        probes.append((dtype, hd, group))
        return fits

    monkeypatch.setattr(attn_hd512, "_gqa_wide_ok", fake_probe)

    def elig(hq, hkv, kL):
        return attn_hd512._gqa_decode_eligible(
            mx.zeros((1, hq, 1, 128), dtype=mx.bfloat16),
            mx.zeros((1, hkv, kL, 128), dtype=mx.bfloat16),
            mx.zeros((1, hkv, kL, 128), dtype=mx.bfloat16), None)

    fits = True
    assert elig(80, 8, 1024)
    assert not elig(80, 8, 1023)
    assert not elig(96, 8, 65536)
    assert elig(32, 4, 1024)
    assert probes == [(mx.bfloat16, 128, 10)]
    fits = False
    assert not elig(80, 8, 65536)


def _served_step(b, hq, hkv, kL, pads, window=None):
    """One decode step of a served batch at head_dim 128: ``b`` rows
    left-padded by ``pads`` in a BatchKVCache holding kL - 1 keys. Returns
    the query, the keys and values after the step's append, and the mask
    the model builds for the step. The padding holds values of 64, so an
    output that reads any of it is far off."""
    from gmlx.cache.attention import create_attention_mask
    from gmlx.cache.kv_cache import BatchKVCache

    kq_, kk, kv_ = mx.random.split(mx.random.key(b * 7919 + hq * 31 + kL), 3)
    q = mx.random.normal((b, hq, 1, 128), key=kq_).astype(mx.bfloat16)
    k = mx.random.normal((b, hkv, kL, 128), key=kk).astype(mx.bfloat16)
    v = mx.random.normal((b, hkv, kL, 128), key=kv_).astype(mx.bfloat16)
    pad = mx.arange(kL)[None, :] < mx.array(pads)[:, None]
    v = mx.where(pad[:, None, :, None], mx.array(64.0, mx.bfloat16), v)
    cache = BatchKVCache(left_padding=list(pads))
    cache.update_and_fetch(k[:, :, :-1], v[:, :, :-1])
    mask = create_attention_mask(mx.zeros((b, 1, 8)), cache, window_size=window)
    keys, values = cache.update_and_fetch(k[:, :, -1:], v[:, :, -1:])
    mx.eval(q, keys, values, mask)
    return q, keys, values, mask


_NEEDS_STARTS = pytest.mark.skipif(
    not attn_hd512._GQA_STARTS, reason="mlx_kquant.sdpa_decode_gqa takes no row starts")


@_NEEDS_STARTS
def test_gqa_decode_hd128_under_a_batch_mask_from_its_floor(_hd128_floors):
    # Under a batch cache's decode mask, a group of 2 to 8 at any batch
    # takes kq.sdpa_decode_gqa from GMLX_GQA_SDPA_MINKV128_MASK keys, and
    # one row from the floor of its group with no mask: a group of 8 from
    # GMLX_GQA_SDPA_MINKV128, 5 to 7 from GMLX_GQA_SDPA_MINKV128_MID. A
    # group of 16 stays stock.
    def elig(hq, hkv, kL, pads):
        q, k, v, mask = _served_step(len(pads), hq, hkv, kL, pads)
        return attn_hd512._gqa_decode_eligible(q, k, v, mask)

    assert elig(32, 8, 4096, [0])
    assert not elig(32, 8, 4095, [0])
    assert elig(32, 8, 4096, [0, 900])
    assert elig(32, 16, 4096, [300, 0])
    assert elig(32, 4, 1024, [0])
    assert not elig(32, 4, 4095, [0, 900])
    assert elig(32, 4, 4096, [0, 900])
    assert elig(40, 8, 2048, [0])
    assert not elig(40, 8, 2047, [0])
    assert not elig(40, 8, 4095, [0, 900])
    assert elig(40, 8, 4096, [0, 900])
    assert not elig(32, 2, 8192, [0])


def _routed(q, k, v, mask, **kw):
    """The wrapper's output for a head_dim 128 call, with the routes it
    bumped."""
    before = attn_hd512.route_counts()
    out = attn_hd512._wrapped_sdpa(q, k, v, scale=128**-0.5, mask=mask, **kw)
    after = attn_hd512.route_counts()
    return out, [key[0] for key in after if after[key] > before.get(key, 0)]


@_NEEDS_STARTS
@pytest.mark.skipif(bool(os.environ.get("KQUANT_FORCE_CPU")),
                    reason="mlx_kquant.sdpa_decode_gqa runs on the Metal device")
@pytest.mark.parametrize("hq,hkv,pads", [
    (32, 8, [0]), (32, 8, [0, 900]), (32, 4, [0]), (32, 4, [900, 0])])
def test_a_served_hd128_decode_takes_the_kernel_with_the_masks_row_starts(
        hq, hkv, pads, monkeypatch):
    """Served decode passes the batch cache's bool mask when a row holds
    padding, and no mask when none does (BatchKVCache.make_mask). A group
    of 4 (32/8) or 8 (32/4) takes kq.sdpa_decode_gqa, with the cache's
    left padding as the row starts under a mask, and matches stock."""
    import functools

    stock = _stock_sdpa()
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", stock)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128", 1024)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128_MASK", 4096)
    kq = attn_hd512.mlx_kquant
    real, starts = kq.sdpa_decode_gqa, []

    @functools.wraps(real)
    def spy(*a, **kw):
        starts.append(kw.get("starts"))
        return real(*a, **kw)

    monkeypatch.setattr(kq, "sdpa_decode_gqa", spy)
    q, k, v, mask = _served_step(len(pads), hq, hkv, 4096, pads)
    assert (mask is None) is not any(pads)
    out, grew = _routed(q, k, v, mask)
    assert grew == ["gqa_decode"], grew
    assert [s if s is None else s.tolist() for s in starts] == [
        pads if any(pads) else None]
    want = stock(q, k, v, scale=128**-0.5, mask=mask)
    err = mx.abs(out.astype(mx.float32) - want.astype(mx.float32)).max().item()
    assert err < 2e-2, f"{hq}/{hkv} pads={pads} err={err}"


@_NEEDS_STARTS
def test_a_mask_without_recorded_starts_or_with_a_window_stays_stock(monkeypatch):
    """The kernel reads only row starts. The cache's own decode mask takes
    it; the same mask built outside the cache and the cache's mask under a
    sliding window stay stock. A window_size call is stock before any
    route (test_a_sliding_window_takes_the_stock_op)."""
    from gmlx.cache.kv_cache import create_causal_mask

    monkeypatch.setattr(attn_hd512, "_orig_sdpa", _stock_sdpa())
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_128_MASK", 4096)
    # A stand-in for the Metal kernel, so the route runs on either device.
    monkeypatch.setattr(attn_hd512, "_on_gpu", lambda kw: True)
    monkeypatch.setattr(attn_hd512, "mlx_kquant", type("KQ", (), {
        "sdpa_decode_gqa": staticmethod(lambda q, k, v, scale, **kw: q)}))
    pads = [0, 900]
    q, k, v, mask = _served_step(2, 32, 8, 4096, pads)
    windowed = _served_step(2, 32, 8, 4096, pads, window=2048)[3]
    built = create_causal_mask(1, offset=4095, left_padding=mx.array(pads))
    assert mx.array_equal(built, mask).item()
    assert _routed(q, k, v, mask)[1] == ["gqa_decode"]
    assert _routed(q, k, v, built)[1] == ["stock"]
    assert _routed(q, k, v, windowed)[1] == ["stock"]


def test_gqa_wide_probe_caches_a_refusal(monkeypatch):
    # The probe runs once per shape; a kernel that refuses the width is
    # remembered, so later calls pay nothing.
    calls = []

    def refuse(*a, **kw):
        calls.append(1)
        raise RuntimeError("threadgroup of 320 threads exceeds the limit")

    monkeypatch.setattr(attn_hd512, "_GQA_WIDE_OK", {})
    monkeypatch.setattr(attn_hd512, "mlx_kquant",
                        type("KQ", (), {"sdpa_decode_gqa": staticmethod(refuse)}))
    assert not attn_hd512._gqa_wide_ok(mx.bfloat16, 128, 10)
    assert not attn_hd512._gqa_wide_ok(mx.bfloat16, 128, 10)
    assert len(calls) == 1


def test_gqa_decode_hd512_nax_eligibility(monkeypatch):
    # With it, every KV-head count with a group of 2 to 8 takes the op
    # once KV heads x batch x keys reaches 3072. A group of 16 stays on
    # _hd512_route, and GMLX_GQA_SDPA_MINKV512 sets a fixed floor.
    monkeypatch.setattr(attn_hd512, "_GQA_NAX512", True)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 0)
    assert _gqa_elig(32, 4, 768)
    assert not _gqa_elig(32, 4, 767)
    assert _gqa_elig(16, 2, 1536)
    assert not _gqa_elig(16, 2, 1535)
    assert _gqa_elig(8, 2, 4096)
    assert _gqa_elig(8, 1, 3072)
    assert not _gqa_elig(8, 1, 3071)
    assert _gqa_elig(8, 1, 131072)
    assert not _gqa_elig(16, 1, 65536)
    b2 = mx.zeros((2, 4, 384, 512), dtype=mx.bfloat16)
    assert attn_hd512._gqa_decode_eligible(
        mx.zeros((2, 32, 1, 512), dtype=mx.bfloat16), b2, b2, None)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 512)
    assert _gqa_elig(8, 1, 512)


def test_gqa_decode_hd512_nax_detection(monkeypatch):
    # The route needs the kq release with the tensor-op pass. KQ_GQA_NAX
    # turns the detection off for every value kq's atoi reads as 0.
    kq = attn_hd512.mlx_kquant
    if kq is None or not attn_hd512._HAS_GQA_DECODE:
        pytest.skip("mlx_kquant.sdpa_decode_gqa unavailable")
    monkeypatch.setattr(kq, "nax_available", lambda: True)
    monkeypatch.delenv("KQ_GQA_NAX", raising=False)
    monkeypatch.setattr(kq, "__version__", "0.4.15")
    assert attn_hd512._nax512_default()
    monkeypatch.setattr(kq, "__version__", "0.4.14")
    assert not attn_hd512._nax512_default()
    monkeypatch.setattr(kq, "__version__", "0.5.0")
    assert attn_hd512._nax512_default()
    monkeypatch.setattr(kq, "__version__", "0.4.15.dev0")
    assert attn_hd512._nax512_default()
    for flag, on in (("0", False), ("", False), ("false", False),
                     ("00", False), (" 0", False), ("1", True), ("2x", True)):
        monkeypatch.setenv("KQ_GQA_NAX", flag)
        assert attn_hd512._nax512_default() is on, repr(flag)
    monkeypatch.delenv("KQ_GQA_NAX")
    monkeypatch.delattr(kq, "__version__")
    assert not attn_hd512._nax512_default()
    monkeypatch.setattr(kq, "__version__", "0.4.15", raising=False)
    monkeypatch.setattr(kq, "nax_available", lambda: False)
    assert not attn_hd512._nax512_default()


@_NEEDS_FA
@pytest.mark.parametrize("hq,hkv,qL,kL,route", [
    (8, 2, 4, 2048, "sdpa_vector"),
    (8, 2, 8, 4096, "fa_verify"),
    (32, 4, 8, 1024, "verify_gemm"),
    (16, 2, 6, 1024, "verify_gemm"),
    (16, 1, 2, 2048, "stock"),
    (8, 1, 1, 512, "sdpa_vector"),
    (16, 1, 1, 8193, "stock"),
    (8, 2, 1, 2048, "sdpa_vector"),
])
def test_hd512_routes_match_reference(hq, hkv, qL, kL, route, monkeypatch):
    # each route of the table, through the installed wrapper, with decode
    # off the tensor-op pass
    monkeypatch.setattr(attn_hd512, "_GQA_NAX512", False)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 0)
    q, k, v = _rand(qL, kL=kL, hq=hq, hkv=hkv)
    out, grew = _routed_sdpa(q, k, v, SCALE)
    assert grew and all(r.startswith(route) for r in grew), grew
    ref = _ref(q, k, v, qL > 1)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"{hq}/{hkv} qL={qL} kL={kL} err={err}"


@pytest.mark.skipif(
    not attn_hd512._HAS_GQA_DECODE or bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="mlx_kquant.sdpa_decode_gqa unavailable")
@pytest.mark.parametrize("hq,hkv,kL", [
    (32, 4, 768), (16, 2, 4300), (8, 2, 2048), (8, 1, 3072)])
def test_hd512_nax_decode_matches_reference(hq, hkv, kL, monkeypatch):
    # with the tensor-op pass, decode at every KV-head count goes to
    # kq.sdpa_decode_gqa
    monkeypatch.setattr(attn_hd512, "_GQA_NAX512", True)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 0)
    q, k, v = _rand(1, kL=kL, hq=hq, hkv=hkv)
    out, grew = _routed_sdpa(q, k, v, SCALE)
    assert grew == ["gqa_decode"], grew
    err = mx.abs(out.astype(mx.float32) - _ref(q, k, v, False)).max().item()
    assert err < 2e-2, f"{hq}/{hkv} kL={kL} err={err}"


@pytest.mark.skipif(
    not attn_hd512._HAS_GQA_DECODE or bool(os.environ.get("KQUANT_FORCE_CPU"))
    or not attn_hd512.mlx_kquant.nax_available(),
    reason="the tensor-op pass needs NAX and mlx_kquant.sdpa_decode_gqa")
@pytest.mark.parametrize("b,hq,hkv,kL", [
    (1, 32, 4, 768), (1, 16, 2, 1536), (1, 8, 1, 3072), (2, 32, 4, 384)])
def test_hd512_nax_route_runs_the_tensor_op_pass(b, hq, hkv, kL, monkeypatch):
    # The two kq kernels round differently, so the routed output equals a
    # direct call on the tensor-op pass and differs from one on the
    # simdgroup kernel. A kq build without the pass runs the simdgroup
    # kernel for both flags. kq reads KQ_GQA_NAX when it evaluates, so each
    # arm evaluates before the flag changes.
    monkeypatch.setattr(attn_hd512, "_GQA_NAX512", True)
    monkeypatch.setattr(attn_hd512, "_GQA_MIN_KV_512", 0)
    monkeypatch.delenv("KQ_GQA_NAX", raising=False)
    kq = attn_hd512.mlx_kquant
    q, k, v = _rand(1, kL=kL, hq=hq, hkv=hkv)
    if b > 1:
        q, k, v = (mx.concatenate([t, t * 0.5]) for t in (q, k, v))
    out, grew = _routed_sdpa(q, k, v, SCALE)
    mx.eval(out)
    assert grew == ["gqa_decode"], grew
    arms = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("KQ_GQA_NAX", flag)
        arms[flag] = kq.sdpa_decode_gqa(q, k, v, SCALE)
        mx.eval(arms[flag])
    if mx.array_equal(arms["1"], arms["0"]).item():
        pytest.skip("mlx-kquant without the hd512 tensor-op pass")
    assert mx.array_equal(out, arms["1"]).item()


def test_hd512_fa_shape_unmasked_is_stock():
    # fa is causal only: an unmasked call on a shape the table gives fa
    # lands on stock and attends to every key
    q, k, v = _rand(8, kL=KL, hq=8, hkv=2)
    assert attn_hd512._hd512_route(q, k) == "fa"
    attn_hd512.install_hd512_sdpa()
    before = attn_hd512.route_counts()
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE, mask=None)
    after = attn_hd512.route_counts()
    grew = [key[0] for key in after if after[key] > before.get(key, 0)]
    assert grew == ["stock"], grew
    err = mx.abs(out.astype(mx.float32) - _ref(q, k, v, False)).max().item()
    assert err < 2e-2, f"err={err}"


def test_fa_verify_hd512_eligibility():
    # d-split tile is 32 rows regardless of the probed hd256 cap
    assert attn_hd512._fa_row_cap(512) == 32
    # Hkv==1 (gemma-4-12b globals) stays off, same as the verify_gemm gate
    assert not attn_hd512._fa_verify_eligible(
        *_rand(4, hq=16, hkv=1), "causal")
    # 4 KV heads belong to the GEMM, and fa takes causal masks only
    assert not attn_hd512._fa_verify_eligible(*_rand(2), "causal")
    fa_shape = _rand(4, hq=16, hkv=2)
    assert attn_hd512._fa_verify_eligible(*fa_shape, "causal")
    assert not attn_hd512._fa_verify_eligible(*fa_shape, None)


@_NEEDS_FA
def test_fa_verify_chunked_matches_single_call():
    # the 2-chunk fold must agree with the kernel's own in-tile answer on a
    # shape both can run (gqa8 x qL4 = 32 rows)
    scale = 256**-0.5
    q, k, v = _rand(4, kL=KL, hq=16, hkv=2, d=256)
    import mlx_kquant
    single = mlx_kquant.sdpa_fa_verify(
        q.reshape(1, 2, 32, 256), k, v, scale, 4).reshape(1, 16, 4, 256)
    qc = q.reshape(1, 2, 2, 16, 256)
    chunked = mx.concatenate(
        [mlx_kquant.sdpa_fa_verify(mx.contiguous(qc[:, :, i]), k, v, scale, 4)
         for i in range(2)], axis=2).reshape(1, 16, 4, 256)
    err = mx.abs(single.astype(mx.float32)
                 - chunked.astype(mx.float32)).max().item()
    assert err < 1e-3


@_NEEDS_FA
def test_fa_decode_matches_reference():
    # 122b decode shape: gqa16 (32/2) hd256 qL=1 routes to the fa kernel as a
    # 1-query fold; numerics vs the f32 reference
    scale = 256**-0.5
    q, k, v = _rand(1, kL=32768, hq=32, hkv=2, d=256)
    assert attn_hd512._fa_decode_eligible(q, k, v, None)
    attn_hd512.install_hd512_sdpa()
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=None)
    ref = _ref(q, k, v, False, scale=scale)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"err={err}"


def test_fa_decode_eligibility():
    # ratio gate: only wide groups (> 8) leave the stock/gqa-kernel path
    ok = _rand(1, kL=32768, hq=32, hkv=2, d=256)
    assert attn_hd512._fa_decode_eligible(*ok, None)
    assert attn_hd512._fa_decode_eligible(*ok, "causal")
    # ratio 8 stays put (stock hd256 vector is bandwidth-healthy there)
    assert not attn_hd512._fa_decode_eligible(
        *_rand(1, kL=32768, hq=16, hkv=2, d=256), None)
    # shallow KV stays on stock
    assert not attn_hd512._fa_decode_eligible(
        *_rand(1, kL=8192, hq=32, hkv=2, d=256), None)
    # verify width is the verify route's business
    assert not attn_hd512._fa_decode_eligible(
        *_rand(4, kL=32768, hq=32, hkv=2, d=256), None)
    # array masks fall through
    q, k, v = ok
    assert not attn_hd512._fa_decode_eligible(
        q, k, v, mx.zeros((1, 32768), dtype=mx.bool_))


def test_fa_verify_eligibility_oversized_fold():
    # gqa16 x qL4 (122b) is now eligible; indivisible folds stay out
    q, k, v = _rand(4, hq=32, hkv=2, d=256)
    assert attn_hd512._fa_verify_eligible(q, k, v, "causal")
    assert not attn_hd512._fa_verify_eligible(q, k, v, None)
    # g=27: odd and >64 rows unfolded -- no valid split at either tile cap
    q2, k2, v2 = _rand(4, hq=27, hkv=1, d=256)
    assert not attn_hd512._fa_verify_eligible(q2, k2, v2, "causal")


@_NEEDS_FA
@pytest.mark.parametrize("qL,kL", [(6, 512), (8, 512), (7, 4096), (8, 16384)])
def test_fa_verify_wide_fold_matches_reference(qL, kL):
    # qwen3.x full attention (24/4) at DFlash block widths: a fold over 32
    # rows is stock's materialized fallback, so fa claims it from 512 keys
    scale = 256**-0.5
    q, k, v = _rand(qL, kL=kL, hq=24, hkv=4, d=256)
    assert attn_hd512._fa_verify_eligible(q, k, v, "causal")
    out, grew = _routed_sdpa(q, k, v, scale)
    assert grew and all(r.startswith("fa_verify") for r in grew), grew
    ref = _ref(q, k, v, True, scale=scale)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"qL={qL} kL={kL} err={err}"


@_NEEDS_FA
def test_fa_verify_qL2_wide_group_matches_reference():
    # qwen3.5-122b (32/2) MTP verifying 2 tokens: a 32-row fold, fa from 1024
    scale = 256**-0.5
    q, k, v = _rand(2, kL=1024, hq=32, hkv=2, d=256)
    out, grew = _routed_sdpa(q, k, v, scale)
    assert grew and all(r.startswith("fa_verify") for r in grew), grew
    ref = _ref(q, k, v, True, scale=scale)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"err={err}"


@_NEEDS_FA
@pytest.mark.parametrize("qL", [3, 4])
def test_narrow_fold_at_depth_routes_sdpa_vector(qL):
    # qwen3.5-9b (16/4) MTP: folds of 12 and 16 rows, where fa loses, stay
    # on kq.sdpa_vector at depth
    scale = 256**-0.5
    q, k, v = _rand(qL, kL=8192, hq=16, hkv=4, d=256)
    out, grew = _routed_sdpa(q, k, v, scale)
    assert grew == ["sdpa_vector"], grew
    ref = _ref(q, k, v, True, scale=scale)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"qL={qL} err={err}"


@pytest.mark.parametrize("qL,hq,hkv,below,from_kv", [
    (8, 24, 4, 511, 512),     # 48 rows, one tile
    (5, 32, 2, 1023, 1024),   # 80 rows, two chunks
    (8, 16, 4, 511, 512),     # 32 rows at 4 KV heads
    (4, 16, 2, 1023, 1024),   # 32 rows at 2 KV heads
    (2, 32, 2, 1023, 1024),   # qL 2 with a 16-wide group
    (3, 24, 4, 1023, 1024),   # 18 rows at 4 KV heads
    (5, 8, 2, 8191, 8192),    # 20 rows at 2 KV heads
])
def test_fa_verify_eligibility_by_fold(qL, hq, hkv, below, from_kv):
    def elig(kL):
        return attn_hd512._fa_verify_eligible(
            *_rand(qL, kL=kL, hq=hq, hkv=hkv, d=256), "causal")

    assert not elig(below)
    assert elig(from_kv)


def test_fa_verify_eligibility_narrow_fold():
    def elig(qL, kL, hq, hkv, d=256):
        return attn_hd512._fa_verify_eligible(
            *_rand(qL, kL=kL, hq=hq, hkv=hkv, d=d), "causal")

    # folds under 18 rows stay on stock or kq.sdpa_vector at any depth
    assert not elig(4, 32768, 16, 4)
    assert not elig(8, 16384, 16, 8)
    assert not elig(2, 16384, 24, 4)
    # past the DFlash block width, and hd512 at 4 KV heads (the GEMM's),
    # fall through
    assert not elig(9, 512, 24, 4)
    assert not elig(6, KL, 32, 4, d=512)


@pytest.mark.parametrize("qL,hq,hkv,below,from_kv", [
    (3, 32, 2, 511, 512),     # nemotron-h: 48 rows, one tile
    (8, 32, 2, 511, 512),     # 128 rows, two chunks
    (3, 32, 4, 1023, 1024),   # 24 rows at 4 KV heads
    (2, 32, 2, 4095, 4096),   # 32 rows at 2 KV heads
    (2, 32, 4, 8191, 8192),   # 16 rows at 4 KV heads
    (3, 24, 2, 511, 512),     # a group of 12, not measured: 36 rows
    (2, 24, 2, 4095, 4096),   # a group of 12 at 24 rows
    (8, 32, 8, 1023, 1024),   # a group of 4 at 32 rows
    (4, 32, 8, 8191, 8192),   # a group of 4 at 16 rows
])
def test_fa_verify_hd128_eligibility_by_fold(qL, hq, hkv, below, from_kv):
    def elig(kL):
        return attn_hd512._fa_verify_eligible(
            *_rand(qL, kL=kL, hq=hq, hkv=hkv, d=128), "causal")

    assert not elig(below)
    assert elig(from_kv)


@pytest.mark.parametrize("qL,hq,hkv", [
    (2, 32, 8),    # a group of 4 under 16 rows
    (3, 32, 8),
    (3, 16, 4),
    (3, 32, 1),    # one KV head: stock's broadcast matmul
    (2, 32, 1),
    (5, 64, 2),    # a group of 32 at 160 rows: four chunks
    (2, 16, 2),    # 16 rows at 2 KV heads
    (9, 32, 2),    # past the kernel's q_len
])
def test_fa_verify_hd128_stays_stock(qL, hq, hkv):
    q, k, v = _rand(qL, kL=65536, hq=hq, hkv=hkv, d=128)
    assert not attn_hd512._fa_verify_eligible(q, k, v, "causal")


@_NEEDS_FA
@pytest.mark.parametrize("hq,hkv,qL,kL,route", [
    (32, 2, 3, 512, "fa_verify(chunks=1)"),    # nemotron-h MTP, 2 drafts
    (32, 2, 8, 4096, "fa_verify(chunks=2)"),   # 7 drafts
    (32, 4, 4, 1024, "fa_verify(chunks=1)"),
    (32, 8, 8, 1024, "fa_verify(chunks=1)"),
])
def test_fa_verify_hd128_matches_reference(hq, hkv, qL, kL, route):
    scale = 128**-0.5
    q, k, v = _rand(qL, kL=kL, hq=hq, hkv=hkv, d=128)
    out, grew = _routed_sdpa(q, k, v, scale)
    assert grew == [route], grew
    ref = _ref(q, k, v, True, scale=scale)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2, f"hq/hkv={hq}/{hkv} qL={qL} err={err}"


@_NEEDS_FA
def test_fa_verify_hd128_kill_switch(monkeypatch):
    scale = 128**-0.5
    q, k, v = _rand(3, kL=1024, hq=32, hkv=2, d=128)
    monkeypatch.setattr(attn_hd512, "_VERIFY_FA", False)
    out, grew = _routed_sdpa(q, k, v, scale)
    assert grew == ["stock"], grew
    err = mx.abs(out.astype(mx.float32) - _ref(q, k, v, True, scale=scale)).max().item()
    assert err < 2e-2


def test_stock_depth_warning_hd128(capsys, monkeypatch):
    attn_hd512._STOCK_WARNED.clear()
    # a fold stock materializes warns once
    q, k, _ = _rand(4, kL=16384, d=128, hq=32, hkv=2)
    attn_hd512._stock_depth_warning(q, k, "causal", None)
    attn_hd512._stock_depth_warning(q, k, "causal", None)
    assert capsys.readouterr().err.count("stock materialized") == 1
    # folds stock fuses, one KV head and the kill switch stay quiet
    attn_hd512._STOCK_WARNED.clear()
    q2, k2, _ = _rand(4, kL=16384, d=128, hq=32, hkv=8)
    attn_hd512._stock_depth_warning(q2, k2, "causal", None)
    q3, k3, _ = _rand(4, kL=16384, d=128, hq=32, hkv=1)
    attn_hd512._stock_depth_warning(q3, k3, "causal", None)
    monkeypatch.setattr(attn_hd512, "_VERIFY_FA", False)
    attn_hd512._stock_depth_warning(q, k, "causal", None)
    assert "stock materialized" not in capsys.readouterr().err


@_NEEDS_FA
def test_wrapped_sdpa_routes_verify(monkeypatch):
    # the wrapper produces the GEMM result at verify width, and the kill
    # switches leave the GEMM's and fa's shapes to stock
    q, k, v = _rand(4)
    out, grew = _routed_sdpa(q, k, v, SCALE)
    assert grew == ["verify_gemm"], grew
    ref = _ref(q, k, v, True)
    err = mx.abs(out.astype(mx.float32) - ref).max().item()
    assert err < 2e-2
    monkeypatch.setattr(attn_hd512, "_VERIFY_GEMM", False)
    out2, grew = _routed_sdpa(q, k, v, SCALE)
    assert grew == ["stock"], grew
    err2 = mx.abs(out2.astype(mx.float32) - ref).max().item()
    assert err2 < 2e-2
    q3, k3, v3 = _rand(4, hq=16, hkv=2)
    monkeypatch.setattr(attn_hd512, "_VERIFY_FA", False)
    out3, grew = _routed_sdpa(q3, k3, v3, SCALE)
    assert grew == ["stock"], grew
    err3 = mx.abs(out3.astype(mx.float32) - _ref(q3, k3, v3, True)).max().item()
    assert err3 < 2e-2


@_NEEDS_FA
def test_route_counts_and_stock_warning(capsys, monkeypatch):
    attn_hd512.install_hd512_sdpa()
    before = attn_hd512.route_counts()
    q, k, v = _rand(4)
    mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=SCALE,
                                                 mask="causal"))
    after = attn_hd512.route_counts()
    grew = [key for key in after if after[key] > before.get(key, 0)]
    assert grew, "verify call did not bump any route counter"
    assert all(key[0] != "stock" for key in grew), f"verify landed stock: {grew}"

    # stock-at-depth tripwire: verify-shaped causal on stock warns ONCE per shape
    attn_hd512._STOCK_WARNED.clear()
    q2, k2, v2 = _rand(4, kL=16384, d=256, hq=32, hkv=2)
    attn_hd512._stock_depth_warning(q2, k2, "causal", None)
    attn_hd512._stock_depth_warning(q2, k2, "causal", None)
    err = capsys.readouterr().err
    assert err.count("stock materialized") == 1
    # decode (qL=1) and shallow KV never warn
    attn_hd512._STOCK_WARNED.clear()
    q3, k3, v3 = _rand(1, kL=16384, d=256, hq=32, hkv=2)
    attn_hd512._stock_depth_warning(q3, k3, "causal", None)
    q4, k4, v4 = _rand(4, kL=4096, d=256, hq=32, hkv=2)
    attn_hd512._stock_depth_warning(q4, k4, "causal", None)
    # head_dim 512: the table's stock pick (one KV head) stays quiet, a
    # shape the table routes elsewhere warns
    q5, k5, v5 = _rand(4, kL=16384, d=512, hq=8, hkv=1)
    assert attn_hd512._hd512_route(q5, k5) is None
    attn_hd512._stock_depth_warning(q5, k5, "causal", None)
    assert "stock materialized" not in capsys.readouterr().err
    q6, k6, v6 = _rand(4, kL=16384, d=512, hq=16, hkv=2)
    assert attn_hd512._hd512_route(q6, k6) == "fa"
    attn_hd512._stock_depth_warning(q6, k6, "causal", None)
    assert capsys.readouterr().err.count("stock materialized") == 1
    # a kill switch that sends its route's shapes to stock stays quiet
    attn_hd512._STOCK_WARNED.clear()
    monkeypatch.setattr(attn_hd512, "_VERIFY_FA", False)
    attn_hd512._stock_depth_warning(q6, k6, "causal", None)
    q7, k7, v7 = _rand(4, kL=16384, d=512, hq=32, hkv=4)
    assert attn_hd512._hd512_route(q7, k7) == "gemm"
    monkeypatch.setattr(attn_hd512, "_VERIFY_GEMM", False)
    attn_hd512._stock_depth_warning(q7, k7, "causal", None)
    assert "stock materialized" not in capsys.readouterr().err


def _stock_sdpa():
    # unwrap a prior install's wrapper to the true stock function
    from gmlx.upstream.patching import under

    return under(mx.fast.scaled_dot_product_attention, attn_hd512._FLAG)


@pytest.mark.parametrize("arr_mask", [False, True])
def test_chunked_prefill_forwards_sinks(arr_mask, monkeypatch):
    stock = _stock_sdpa()
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", stock)
    qL, kL = 96, 224
    q, k, v = _rand(qL, kL=kL)
    sinks = mx.random.normal((HQ,)).astype(mx.bfloat16)
    mx.eval(sinks)
    if arr_mask:
        rows = mx.arange(kL - qL, kL).reshape(qL, 1)
        keep = mx.arange(kL).reshape(1, kL) <= rows
        mask = mx.where(keep, 0.0, -mx.inf).astype(mx.bfloat16)[None, None]
    else:
        mask = "causal"
    tiled = attn_hd512._chunked_prefill(
        q, k, v, SCALE, mask, tile=32, sinks=sinks)
    ref = stock(q, k, v, scale=SCALE, mask=mask, sinks=sinks)
    err = mx.abs(tiled.astype(mx.float32)
                 - ref.astype(mx.float32)).max().item()
    assert err < 2e-2, f"arr_mask={arr_mask} err={err}"
    # and the result must differ from a sink-less pass (the old silent drop)
    dropped = stock(q, k, v, scale=SCALE, mask=mask)
    delta = mx.abs(ref.astype(mx.float32)
                   - dropped.astype(mx.float32)).max().item()
    assert delta > 1e-3


def test_wrapped_sdpa_prefill_route_forwards_sinks(monkeypatch):
    calls = []

    def rec(q, k, v, *, scale=1.0, mask=None, **kw):
        calls.append(kw)
        return q

    monkeypatch.setattr(attn_hd512, "_orig_sdpa", rec)
    q, k, v = _rand(100, kL=100)
    sinks = mx.zeros((HQ,), dtype=mx.bfloat16)
    attn_hd512._wrapped_sdpa(q, k, v, scale=SCALE, mask="causal", sinks=sinks)
    assert calls and all(c.get("sinks") is sinks for c in calls)


def test_reinstall_under_another_wrap_keeps_it(monkeypatch):
    """A reinstall after a module state reset, with another wrap on top of
    the hd512 wrapper, took that wrap for the original: the stock route
    called the wrap, which called the wrapper again, without end."""
    attn_hd512.install_hd512_sdpa()
    wrapped = mx.fast.scaled_dot_product_attention
    calls = []

    def other(*args, **kwargs):
        calls.append(1)
        return wrapped(*args, **kwargs)

    other.__dict__["_gmlx_orig"] = wrapped
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", other)
    monkeypatch.setattr(attn_hd512, "_installed", False)
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", attn_hd512._orig_sdpa)
    assert attn_hd512.install_hd512_sdpa()
    assert mx.fast.scaled_dot_product_attention is other
    assert attn_hd512._orig_sdpa is _stock_sdpa()
    q = mx.ones((1, 4, 1, 64), dtype=mx.float16)
    k = mx.ones((1, 4, 8, 64), dtype=mx.float16)
    mx.eval(mx.fast.scaled_dot_product_attention(q, k, k, scale=1.0))
    assert calls == [1]


def test_a_sliding_window_takes_the_stock_op(monkeypatch):
    """mlx 0.32.5 gives the stock op a window_size. The kq routes attend
    over every key, so a call with a window goes to the stock op with it,
    and the same call without one takes its route."""
    stock = _stock_sdpa()
    monkeypatch.setattr(attn_hd512, "_orig_sdpa", stock)
    monkeypatch.setattr(attn_hd512, "_PREFILL_TILE", 8)
    q, k, v = (a.astype(mx.float32) for a in _rand(24, kL=24, hq=4, hkv=2))

    def routed(**kw):
        before = attn_hd512.route_counts()
        out = attn_hd512._wrapped_sdpa(q, k, v, scale=SCALE, mask="causal",
                                       **kw)
        after = attn_hd512.route_counts()
        return out, [key[0] for key in after if after[key] > before.get(key, 0)]

    out, grew = routed(window_size=5)
    assert grew == ["stock"], grew
    want = stock(q, k, v, scale=SCALE, mask="causal", window_size=5)
    assert mx.allclose(out, want, atol=1e-5).item()
    full, grew = routed()
    assert grew == ["chunked_prefill"], grew
    assert not mx.allclose(full, want, atol=1e-3).item()


def test_kq_routes_leave_a_query_their_kernels_refuse_to_stock(monkeypatch):
    # The kq kernels raise on a float32 query (a verify of float32 streams)
    # and on keys of another dtype; the routes leave those calls to stock
    # instead of failing on every call.
    def qkv(hq, hkv, qL, kL, dq=mx.bfloat16, dk=mx.bfloat16):
        k = mx.zeros((1, hkv, kL, 256), dk)
        return mx.zeros((1, hq, qL, 256), dq), k, k

    monkeypatch.setattr(attn_hd512, "_FA_DECODE_MIN_KV", 1024)
    for ok, shape in ((attn_hd512._fa_verify_eligible, (16, 2, 4, 1500)),
                      (attn_hd512._fa_decode_eligible, (32, 2, 1, 2048)),
                      (attn_hd512._eligible, (16, 2, 4, 8192))):
        assert ok(*qkv(*shape), "causal"), ok.__name__
        assert ok(*qkv(*shape, mx.float16, mx.float16), "causal"), ok.__name__
        assert not ok(*qkv(*shape, mx.float32), "causal"), ok.__name__
        assert not ok(*qkv(*shape, mx.float32, mx.float32), "causal"), ok.__name__
        assert not ok(*qkv(*shape, mx.bfloat16, mx.float16), "causal"), ok.__name__
