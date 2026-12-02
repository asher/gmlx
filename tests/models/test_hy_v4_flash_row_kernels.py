"""Hy4-flash row kernels: the fused key row and query rows of a decode
step against the ops they replace (RMSNorm, rope, the join).

The kernels repeat the arithmetic of mx.fast.rms_norm and mx.fast.rope,
so the gate is equal bits.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx.models.hy_v4_flash import row_kernels

LATENT, ROPE = row_kernels.LATENT, row_kernels.ROPE
HEADS, NOPE = 16, 128


def _gpu() -> bool:
    return (mx.default_device().type == mx.DeviceType.gpu
            and row_kernels._kernels() is not None)


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16))


def _norm(dtype) -> nn.RMSNorm:
    norm = nn.RMSNorm(LATENT, eps=1e-5)
    norm.weight = mx.random.normal((LATENT,)).astype(dtype)
    return norm


def _ops_kv(compressed, norm, rope, offset):
    B, L, _ = compressed.shape
    lat, pe = mx.split(compressed, [LATENT], axis=-1)
    pe = pe.reshape(B, L, 1, ROPE).transpose(0, 2, 1, 3)
    lat = mx.expand_dims(norm(lat), axis=1)
    return mx.concatenate([lat, rope(pe, offset)], axis=-1)


def _ops_q(emb, q_flat, rope, offset):
    B, H, L, _ = emb.shape
    q = q_flat.reshape(B, L, H, -1).transpose(0, 2, 1, 3)
    _, pe = mx.split(q, [NOPE], axis=-1)
    return mx.concatenate([emb, rope(pe, offset)], axis=-1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("theta", [1e7, 1e4])
@pytest.mark.parametrize("batch,length", [(1, 1), (1, 4), (2, 1), (3, 8)])
@pytest.mark.parametrize("traditional", [True, False])
def test_the_rows_carry_the_ops_bits(dtype, theta, batch, length,
                                     traditional):
    # Hy4-flash rotates consecutive pairs; the full Hy4 file rotates the
    # NeoX halves.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(11)
    norm = _norm(dtype)
    rope = nn.RoPE(ROPE, traditional=traditional, base=theta)
    for offset in (0, 1, 511, 16385, 131071, 1048577):
        # Rows of mixed size, one near zero where eps carries the norm.
        scale = mx.array([[[3.0]], [[1e-3]], [[40.0]]])[:batch]
        compressed = (mx.random.normal((batch, length, LATENT + ROPE))
                      * scale).astype(dtype)
        assert row_kernels.eligible(compressed, norm, rope, LATENT, ROPE)
        got = row_kernels.kv_row(compressed, norm, rope, offset)
        want = _ops_kv(compressed, norm, rope, offset)
        assert got.shape == want.shape and got.dtype == dtype
        np.testing.assert_array_equal(_bits(got), _bits(want))

        emb = mx.random.normal((batch, HEADS, length, LATENT)).astype(dtype)
        q_flat = mx.random.normal(
            (batch, length, HEADS * (NOPE + ROPE))).astype(dtype)
        got = row_kernels.q_row(emb, q_flat, rope, offset)
        want = _ops_q(emb, q_flat, rope, offset)
        assert got.shape == want.shape and got.dtype == dtype
        np.testing.assert_array_equal(_bits(got), _bits(want))


def test_the_kernels_leave_other_shapes_to_the_ops(monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    norm = _norm(mx.bfloat16)
    rope = nn.RoPE(ROPE, traditional=True, base=1e4)
    x = mx.zeros((1, 1, LATENT + ROPE), dtype=mx.bfloat16)
    assert row_kernels.eligible(x, norm, rope, LATENT, ROPE)
    # A prefill chunk, fp32 rows, another rank, a scaled rope.
    wide = mx.zeros((1, row_kernels.MAX_ROWS + 1, LATENT + ROPE),
                    dtype=mx.bfloat16)
    assert not row_kernels.eligible(wide, norm, rope, LATENT, ROPE)
    assert not row_kernels.eligible(
        x.astype(mx.float32), norm, rope, LATENT, ROPE)
    assert not row_kernels.eligible(x, norm, rope, 256, ROPE)
    assert not row_kernels.eligible(
        x, norm, nn.RoPE(ROPE, traditional=True, base=1e4, scale=0.5),
        LATENT, ROPE)
    monkeypatch.setenv("GMLX_HY4_ROW_KERNEL", "0")
    assert not row_kernels.eligible(x, norm, rope, LATENT, ROPE)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 3])
def test_router_logits_are_the_fp32_products(dtype, rows, monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(5)
    experts, width = 24, 512
    w = mx.random.normal((experts, width)) * 0.05
    x = mx.random.normal((1, rows, width)).astype(dtype)
    assert row_kernels.router_eligible(x, w)
    got = np.array(row_kernels.router_logits(x, w))
    want = (np.array(x.astype(mx.float32)).astype(np.float64)
            @ np.array(w).astype(np.float64).T)
    assert got.shape == (1, rows, experts)
    np.testing.assert_allclose(
        got, want, rtol=0, atol=1e-5 * np.abs(want).max())
    # A prefill chunk, a width that does not split, fp32 rows, the switch.
    wide = mx.zeros((1, row_kernels.MAX_ROWS + 1, width), dtype=dtype)
    assert not row_kernels.router_eligible(wide, w)
    assert not row_kernels.router_eligible(x[..., :500], w[:, :500])
    assert not row_kernels.router_eligible(x.astype(mx.float32), w)
    # A caller's own switch: the indexer's head weights keep theirs.
    monkeypatch.setenv("GMLX_HY4_ROUTER_SPLIT", "0")
    assert not row_kernels.router_eligible(x, w)
    assert row_kernels.router_eligible(x, w, "GMLX_HY4_IDX_W_ROWS")
    monkeypatch.setenv("GMLX_HY4_IDX_W_ROWS", "0")
    assert not row_kernels.router_eligible(x, w, "GMLX_HY4_IDX_W_ROWS")


def _ops_picked(sel, own, r):
    B, L, _ = sel.shape
    pos = (sel[..., None] * r + mx.arange(r)).reshape(B, L, -1)
    seen = mx.broadcast_to(
        (sel < own)[..., None], sel.shape + (r,)).reshape(B, L, -1)
    return mx.where(seen, pos, -1).astype(mx.int32)


@pytest.mark.parametrize("batch,length,picks", [
    (1, 2, 511),     # a verify block at the released model's selection
    (1, 8, 511),
    (2, 5, 7),
    (1, 300, 7),     # a prefill chunk
])
def test_picked_rows_are_the_ops_rows(batch, length, picks, monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    r, offset = 4, 4093
    rng = np.random.default_rng(length)
    own = ((offset + np.arange(length)) // r).astype(np.int32)
    # Picks on both sides of each row's group, its edge among them.
    sel = rng.integers(0, own.max() + 3, (batch, length, picks))
    sel[..., 0] = own - 1
    sel[..., -1] = own
    sel = mx.array(sel.astype(np.int32))
    own = mx.array(own.reshape(1, length, 1))
    assert row_kernels.picked_eligible(sel, own)
    got = row_kernels.picked_rows(sel, own, r)
    want = _ops_picked(sel, own, r)
    assert got.shape == want.shape == (batch, length, picks * r)
    assert got.dtype == mx.int32
    np.testing.assert_array_equal(np.array(got), np.array(want))
    assert not row_kernels.picked_eligible(sel.astype(mx.uint32), own)
    # No picks: no kernel launch of zero threads.
    assert not row_kernels.picked_eligible(sel[..., :0], own)
    monkeypatch.setenv("GMLX_HY4_PICKED_KERNEL", "0")
    assert not row_kernels.picked_eligible(sel, own)


def _u32(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint32))


# The gates router_logits serves: Hy4-flash's MoE gate, the indexer's head
# weights, its DFly2 drafter's gate, Hy4's gate, and a small one.
_GATES = [(512, 3072), (16, 3072), (128, 3072), (256, 6144), (24, 512)]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("experts,width", _GATES)
def test_a_verify_block_s_router_logits_are_each_row_s_bits(
        dtype, experts, width, monkeypatch):
    # The rows kernel reads the gate once for every row of the block, each
    # row's sums in the one-row kernel's order: its bits, row by row, at
    # every width, whichever kernel router_logits picks for the gate.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(9)
    w = mx.random.normal((experts, width)) * 0.05
    shapes = [(1, rows, width) for rows in range(2, row_kernels.MAX_ROWS + 1)]
    for shape in shapes + [(2, 3, width)]:
        x = mx.random.normal(shape).astype(dtype)
        flat = x.reshape(-1, 1, width)
        want = mx.concatenate(
            [row_kernels.router_logits(flat[j], w)
             for j in range(flat.shape[0])]).reshape(shape[:-1] + (experts,))
        for got in (row_kernels._router_rows(x, w),
                    row_kernels.router_logits(x, w)):
            assert got.shape == want.shape
            np.testing.assert_array_equal(_u32(got), _u32(want))
    monkeypatch.setenv("GMLX_HY4_ROUTER_ROWS", "0")
    np.testing.assert_array_equal(_u32(row_kernels.router_logits(x, w)),
                                  _u32(want))


def _count_rows_kernel(monkeypatch):
    calls = []
    real = row_kernels._router_rows

    def spy(x, w):
        calls.append(x.size // x.shape[-1])
        return real(x, w)
    monkeypatch.setattr(row_kernels, "_router_rows", spy)
    return calls


@pytest.mark.parametrize("experts,width,most", [
    (512, 3072, 8), (512, 6144, 2), (256, 6144, 2), (128, 3072, 2),
    (16, 3072, 1), (64, 3072, 1)])
def test_a_gate_takes_the_rows_kernel_where_it_was_timed_ahead(
        experts, width, most, monkeypatch):
    # 2 to ``most`` rows take the rows kernel; more, one row, or a call of
    # more than MAX_ROWS rows (a prefill chunk) the one-row kernel.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    calls = _count_rows_kernel(monkeypatch)
    assert row_kernels.rows_kernel_rows(experts, width) == most
    w = mx.zeros((experts, width))
    for rows in range(1, row_kernels.MAX_ROWS + 2):
        mx.eval(row_kernels.router_logits(
            mx.zeros((1, rows, width), dtype=mx.bfloat16), w))
    assert calls == list(range(2, most + 1))


def test_a_call_past_max_rows_keeps_the_one_row_kernel(monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    calls = _count_rows_kernel(monkeypatch)
    monkeypatch.setattr(row_kernels, "rows_kernel_rows", lambda e, k: 64)
    w = mx.zeros((512, 3072))
    mx.eval(row_kernels.router_logits(
        mx.zeros((1, row_kernels.MAX_ROWS + 1, 3072), dtype=mx.bfloat16), w))
    assert calls == []


class _Gate(nn.Module):
    def __init__(self, experts, width):
        super().__init__()
        self.weight = mx.zeros((experts, width))
        self.e_score_correction_bias = mx.zeros((experts,))


def test_the_load_builds_each_width_a_gate_takes(monkeypatch):
    # Every rows-kernel width of each gate shape once, for the rows'
    # dtype; a gate the rows kernel never takes and a wide fp32 linear
    # with no correction bias build none. Either router switch off builds
    # none.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    calls = _count_rows_kernel(monkeypatch)
    model = nn.Module()
    model.layers = [_Gate(512, 3072), _Gate(512, 3072), _Gate(512, 6144),
                    _Gate(128, 3072), _Gate(16, 3072)]
    model.proj = nn.Linear(3072, 1024, bias=False)
    assert row_kernels.warm_router_rows(model, mx.bfloat16) == 9
    assert sorted(calls) == [2, 2, 2, 3, 4, 5, 6, 7, 8]
    assert row_kernels.warm_router_rows(model, mx.float32) == 0
    for switch in ("GMLX_HY4_ROUTER_ROWS", "GMLX_HY4_ROUTER_SPLIT"):
        with monkeypatch.context() as m:
            m.setenv(switch, "0")
            assert row_kernels.warm_router_rows(model, mx.bfloat16) == 0
    assert len(calls) == 9


def test_a_failed_build_logs_one_line_at_load(monkeypatch, capsys):
    # The widths before the failure are built, the rest are left to their
    # first call, and the load says so in one line.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    built, real = [], row_kernels._router_rows

    def fails_third(x, w):
        if len(built) == 2:
            raise RuntimeError("Unable to build metal library\nline two")
        built.append(x.size // x.shape[-1])
        return real(x, w)
    monkeypatch.setattr(row_kernels, "_router_rows", fails_third)
    model = nn.Module()
    model.layers = [_Gate(512, 3072)]
    capsys.readouterr()
    assert row_kernels.warm_router_rows(model, mx.bfloat16) == 2
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1, err
    assert "Unable to build metal library" in err[0] and "after 2" in err[0]


class _Stop(Exception):
    """Raised at the warm: the load reached it."""


def _hy4_ggufs(tmp_path, arch):
    """A text GGUF of ``arch`` and an mmproj for it, one tensor each; the
    loads below stand in for the config synthesis and the model build."""
    gguf = pytest.importorskip("gguf")
    f32 = gguf.GGMLQuantizationType.F32
    text = str(tmp_path / f"{arch}.gguf")
    mmproj = str(tmp_path / "mmproj.gguf")
    proj = {"hy_v4_flash": "hy_v4_flash", "hy_v4": "hy_v4_vl"}[arch]
    for path, kind, name in ((text, arch, "token_embd.weight"),
                             (mmproj, "clip", "v.post_ln.weight")):
        w = gguf.GGUFWriter(path, kind)
        if kind == "clip":
            w.add_string("clip.vision.projector_type", proj)
        w.add_tensor(name, np.zeros((4, 8), np.float32), raw_dtype=f32)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    return text, mmproj


@pytest.mark.parametrize("arch,via,model_type", [
    ("hy_v4_flash", "load_model", "hy_v4_flash"),
    ("hy_v4", "load_model", "hy_v4"),
    ("hy_v4_flash", "load_vlm_model", "hy_v4_flash_vl"),
    ("hy_v4", "load_vlm_model", "hy_v4_vl"),
])
def test_a_load_builds_the_router_kernels_of_the_model_it_built(
        tmp_path, monkeypatch, arch, via, model_type):
    # The text load and the vision load (--mmproj) of Hy4 and Hy4-flash
    # each build the rows kernels for the model they built, at its
    # activation dtype, before the tokenizer.
    import gmlx.load.loader as loader
    import gmlx.load.vlm as vlm
    from gmlx.load.dtypes import activation_dtype

    shell, warmed = nn.Module(), []

    def warm(model, dtype):
        warmed.append((model, dtype))
        raise _Stop

    def stop(*_a, **_k):
        raise _Stop

    built = lambda cfg, **k: (shell, dict(cfg))  # noqa: E731
    monkeypatch.setattr(row_kernels, "warm_router_rows", warm)
    monkeypatch.setattr("gmlx.load.config_synth.synthesize_config",
                        lambda *a, **k: {"model_type": model_type})
    monkeypatch.setattr(loader, "build_model", built)
    monkeypatch.setattr(vlm, "build_vlm_model", built)
    monkeypatch.setattr(vlm, "synthesize_vlm_config", lambda *a, **k: {
        "model_type": model_type, "text_config": {}})
    monkeypatch.setattr("gmlx.load.tokenizer.load_tokenizer_from_gguf", stop)
    text, mmproj = _hy4_ggufs(tmp_path, arch)
    with pytest.raises(_Stop):
        if via == "load_model":
            loader.load_model(text)
        else:
            vlm.load_vlm_model(text, mmproj)
    assert len(warmed) == 1 and warmed[0][0] is shell
    assert warmed[0][1] == activation_dtype(model_type)
