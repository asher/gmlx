"""Owned verify-linear family: upstream drift tripwires + wrapper parity.

The verbatim copies must stay byte-identical to the pinned mlx-vlm
release (a release upgrade that changes a body fails here).
The gmlx wrappers must reproduce the patched-global chain the stock
fallback used to compose: the bf16 GEMV-ext lever first, the verbatim
upstream dispatcher for everything else.
"""

import ast
import inspect
import os
import textwrap

import mlx.core as mx
import mlx.nn as nn
import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm.models.qwen3_5.language")

from gmlx.models.qwen35 import language as _L

import gmlx.upstream.gdn_patches as gp
import gmlx.models.qwen35.verify_linear as vl

_NEEDS_GPU = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")),
    reason="the verify GEMV kernels are Metal-only")

_COPIES = (
    "_use_target_verify_dense",
    "_target_verify_weight",
    "_target_verify_qlinear_header",
    "_target_verify_qmv_kernel",
    "_target_verify_qargmax_kernel",
    "_target_verify_masked_qargmax_kernel",
    "_can_target_verify_quantized_head",
    "_can_target_verify_quantized",
    "_target_verify_quantized_linear",
    "_decode_quantized_linears_fused",
    "_target_verify_quantized_argmax",
    "_target_verify_timewise",
    "_target_verify_singletons",
    "_target_verify_linear",
    "_target_verify_linears",
    "_target_verify_embedding_as_linear",
)


def _norm(fn):
    return [
        line.rstrip()
        for line in textwrap.dedent(inspect.getsource(fn)).splitlines()
        if line.strip()
    ]


def _assign_source(mod, name):
    src = inspect.getsource(mod)
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} not found at top level of {mod.__name__}")


def test_copies_match_upstream_source():
    for name in _COPIES:
        assert _norm(getattr(vl, name)) == _norm(getattr(_L, name)), (
            f"owned copy of {name} drifted from the upstream original"
        )


def test_gemv_kernel_assignment_matches_upstream_source():
    """The module-level GEMV kernel build (Metal source included) is a
    byte-identical copy of the upstream assignment."""
    assert _assign_source(vl, "_TARGET_VERIFY_GEMV") == _assign_source(
        _L, "_TARGET_VERIFY_GEMV"
    )


def test_masked_source_assignment_matches_upstream_source():
    """The masked-argmax Metal source is derived from the base argmax
    source by the same replace upstream applies."""
    assert _assign_source(
        vl, "_TARGET_VERIFY_MASKED_QARGMAX_SOURCE"
    ) == _assign_source(_L, "_TARGET_VERIFY_MASKED_QARGMAX_SOURCE")


# ---------------------------------------------------------------------------
# kquant leaves stay on the mlx-kquant kernel path
# ---------------------------------------------------------------------------


def test_kquant_leaf_declines_affine_fast_paths():
    """A kquant leaf must decline every affine fast-path gate and reach its
    own __call__ with the input untouched: that call is where mlx-kquant's
    verify kernels engage (kq.quantized_matmul picks verify_qmv at verify
    shapes). Four independent facts exclude it from the affine qmv/argmax/
    masked-argmax kernels and the fused decode concat; if any one flips in
    a future resplice or mlx-kquant change, re-audit the routing."""
    kqnn = pytest.importorskip("mlx_kquant.nn")
    kql = kqnn.KQuantLinear(512, 1024, False, "q6_k")

    assert not isinstance(kql, nn.QuantizedLinear)
    assert kql.mode != "affine"
    assert kql.biases is None
    assert kql.scales.dtype == mx.uint8

    xv = mx.zeros((2, 5, 512), dtype=mx.bfloat16)  # verify-shaped
    assert not vl._can_target_verify_quantized_head(kql)
    assert not vl._can_target_verify_quantized(kql, xv)
    assert vl._decode_quantized_linears_fused(
        [kql] * 4, mx.zeros((1, 1, 512), dtype=mx.bfloat16)
    ) is None


def test_kquant_leaf_routes_to_own_forward(monkeypatch):
    """verify_linear/verify_linears hand a kquant leaf straight to
    linear(x): one call, the same array object, no timewise slicing and no
    affine kernel in between."""
    kqnn = pytest.importorskip("mlx_kquant.nn")
    kql = kqnn.KQuantLinear(512, 1024, False, "q6_k")
    calls = []
    sentinel = mx.zeros((2, 5, 1024), dtype=mx.bfloat16)
    monkeypatch.setattr(
        kqnn.KQuantLinear,
        "__call__",
        lambda self, x: (calls.append(x), sentinel)[1],
    )

    xv = mx.zeros((2, 5, 512), dtype=mx.bfloat16)
    out = vl.verify_linear(kql, xv, True)
    assert out is sentinel
    assert len(calls) == 1 and calls[0] is xv

    calls.clear()
    outs = vl.verify_linears((kql, kql), xv, True)
    assert outs == (sentinel, sentinel)
    assert len(calls) == 2 and all(c is xv for c in calls)


# ---------------------------------------------------------------------------
# wrapper parity vs the patched-global oracle
# ---------------------------------------------------------------------------


@pytest.fixture
def _bf16_oracle():
    """Install the bf16 verify-linear patch on the upstream global and
    restore it afterwards (the patch itself has no uninstall)."""
    saved_fn = _L._target_verify_linear
    saved_flag = gp._BF16_VERIFY_LINEAR_PATCHED
    gp._BF16_VERIFY_LINEAR_PATCHED = False
    gp._patch_bf16_verify_linear()
    yield
    _L._target_verify_linear = saved_fn
    gp._BF16_VERIFY_LINEAR_PATCHED = saved_flag


def _linears():
    mx.random.seed(5)
    plain = nn.Linear(64, 128, bias=False)
    plain.weight = plain.weight.astype(mx.bfloat16)
    biased = nn.Linear(64, 128, bias=True)
    biased.weight = biased.weight.astype(mx.bfloat16)
    biased.bias = biased.bias.astype(mx.bfloat16)
    quant = nn.QuantizedLinear(64, 128, bias=False, group_size=32, bits=4)
    return plain, biased, quant


@_NEEDS_GPU
def test_verify_linear_matches_patched_oracle(_bf16_oracle):
    plain, biased, quant = _linears()
    mx.random.seed(7)
    xv = mx.random.normal((2, 5, 64)).astype(mx.bfloat16)  # verify-shaped
    xd = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)  # decode-shaped
    for linear in (plain, biased, quant):
        for x in (xv, xd):
            for tv in (True, False):
                want = _L._target_verify_linear(linear, x, tv)
                got = vl.verify_linear(linear, x, tv)
                mx.eval(want, got)
                assert mx.array_equal(want, got).item(), (
                    type(linear).__name__, x.shape, tv,
                )


@_NEEDS_GPU
def test_verify_linears_matches_patched_oracle(_bf16_oracle):
    plain, biased, quant = _linears()
    mx.random.seed(9)
    xv = mx.random.normal((2, 5, 64)).astype(mx.bfloat16)
    xd = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
    q4 = tuple(
        nn.QuantizedLinear(64, 128, bias=True, group_size=32, bits=4)
        for _ in range(4)
    )
    for linears, x, tv in (
        ((plain, biased), xv, True),
        ((plain, quant), xv, True),
        ((plain, biased), xv, False),
        (q4, xd, False),  # fused decode concat route
        ((plain, quant), xd, True),  # non-verify-shaped falls through
    ):
        want = _L._target_verify_linears(linears, x, tv)
        got = vl.verify_linears(linears, x, tv)
        mx.eval(*want, *got)
        assert len(want) == len(got)
        for a, b in zip(want, got):
            assert mx.array_equal(a, b).item(), (x.shape, tv)


@_NEEDS_GPU
def test_bf16_lever_engages(monkeypatch):
    """The wrapper claims verify-shaped non-quantized linears on the
    GEMV-ext kernel exactly where the old patch did."""
    plain, _biased, quant = _linears()
    calls = {"n": 0}
    inner = vl._f16_head_gemv

    def counting(x, w):
        calls["n"] += 1
        return inner(x, w)

    monkeypatch.setattr(vl, "_f16_head_gemv", counting)
    mx.random.seed(3)
    xv = mx.random.normal((2, 5, 64)).astype(mx.bfloat16)
    mx.eval(vl.verify_linear(plain, xv, True))
    assert calls["n"] == 1
    mx.eval(vl.verify_linear(quant, xv, True))  # quantized: never claimed
    assert calls["n"] == 1
    mx.eval(vl.verify_linear(plain, xv, False))  # not verify: never claimed
    assert calls["n"] == 1


def test_an_adapted_linear_takes_its_own_forward(monkeypatch):
    """A GGUF adapter wrapper has no weight for the head GEMV to read, so
    both verify levers call it. Metal is stubbed so this runs on any
    device."""
    from gmlx.load.modules import LoRAKQuantLinear

    calls = []

    def gemv(x, w):
        calls.append(w.shape)
        return x @ w.T

    monkeypatch.setattr(vl, "gpu_active", lambda: True)
    monkeypatch.setattr(vl, "_F16_HEAD_GEMV", object())
    monkeypatch.setattr(vl, "_f16_head_gemv", gemv)
    monkeypatch.setattr(gp, "_F16_HEAD_GEMV", object())
    monkeypatch.setattr(gp, "_f16_head_gemv", gemv)
    mx.random.seed(5)
    base = nn.Linear(64, 64, bias=False)
    wrapped = LoRAKQuantLinear(base, mx.random.normal((4, 64)),
                               mx.random.normal((64, 4)), 0.5)
    x = mx.random.normal((1, 3, 64))
    for fn in (lambda m: vl.verify_linear(m, x, True),
               lambda m: gp._bf16_verify_linear(m, x)):
        assert mx.allclose(fn(wrapped), wrapped(x))
        assert calls == []
        fn(base)
        assert len(calls) == 1
        calls.clear()


def test_bf16_verify_linear_delegates_subclasses_and_flattens_small_batches(
        monkeypatch):
    """Subclasses of nn.Linear keep their own forward; plain nn.Linear
    flattens B > 1 with B * M <= 8 into one batch so the weight is read
    once."""
    gemv_shapes = []
    sub_calls = []

    def gemv(x, w):
        gemv_shapes.append(x.shape)
        return x @ w.T

    class _SubLinear(nn.Linear):
        def __call__(self, x):
            sub_calls.append(x.shape)
            return super().__call__(x)

    monkeypatch.setattr(gp, "_F16_HEAD_GEMV", object())
    monkeypatch.setattr(gp, "_f16_head_gemv", gemv)
    mx.random.seed(11)
    plain = nn.Linear(64, 128, bias=False)
    plain.weight = plain.weight.astype(mx.bfloat16)
    sub = _SubLinear(64, 128, bias=False)
    sub.weight = plain.weight

    x_small = mx.random.normal((4, 2, 64)).astype(mx.bfloat16)
    out_sub = gp._bf16_verify_linear(sub, x_small)
    assert gemv_shapes == []
    assert sub_calls == [(4, 2, 64)]
    assert mx.allclose(out_sub, plain(x_small)).item()

    out_flat = gp._bf16_verify_linear(plain, x_small)
    assert gemv_shapes == [(1, 8, 64)]
    assert out_flat.shape == (4, 2, 128)
    assert mx.allclose(out_flat, plain(x_small)).item()

    gemv_shapes.clear()
    x_wide = mx.random.normal((4, 4, 64)).astype(mx.bfloat16)
    out_wide = gp._bf16_verify_linear(plain, x_wide)
    assert gemv_shapes == [(4, 4, 64)]
    assert out_wide.shape == (4, 4, 128)
    assert mx.allclose(out_wide, plain(x_wide)).item()
