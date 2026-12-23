"""llama.cpp's fused shared-input tensors (attn_qkv_gate, ssm_beta_alpha,
hc_*_down_inject) load as the split tensors they merge."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
import qwen35_tiny as T  # noqa: E402

from gmlx.load.gguf_layout import split_shared_input  # noqa: E402

IDS = [[5, 9, 30, 41, 7, 66, 12, 3, 90, 100, 15, 22]]


def _logits(path):
    import gmlx

    model = gmlx.load_model(str(path), verbose=False)[0]
    return np.array(model(mx.array(IDS)).astype(mx.float32))


@pytest.mark.parametrize("q8", [(), ("attn_qkv.weight", "attn_gate.weight",
                                     "attn_qkv_gate.weight")],
                         ids=["f32", "q8_0"])
def test_a_fused_qwen35_file_gives_the_split_file_logits(tmp_path, q8):
    v = T.values("qwen35")
    T.write(tmp_path / "split.gguf", "qwen35", v, q8=q8)
    T.write(tmp_path / "fused.gguf", "qwen35", v, fused=True, q8=q8)
    split = _logits(tmp_path / "split.gguf")
    fused = _logits(tmp_path / "fused.gguf")
    assert split.shape == (1, len(IDS[0]), len(T.tokens()))
    np.testing.assert_array_equal(split, fused)


@pytest.mark.parametrize("float_inject", [True, False])
def test_the_qwen4_inject_rows_split_off_as_float32(monkeypatch, float_inject):
    # qwen4exp: [hc_attn_down | hc_attn_inject], inject rows = streams. The
    # inject rows load as the float32 values of their wire;
    # GMLX_Q4_HC_INJECT_F32=0 keeps the wire.
    import mlx_kquant as kq

    monkeypatch.delenv("GMLX_Q4_HC_INJECT_F32", raising=False)
    if not float_inject:
        monkeypatch.setenv("GMLX_Q4_HC_INJECT_F32", "0")
    streams, rank, width = 4, 8, 64
    mx.random.seed(3)
    merged = kq.quantize(mx.random.normal((rank + streams, width)), "q8_0")[0]
    name = "blk.3.hc_attn_down_inject.weight"
    arrays = {name: merged, "blk.3.hc_attn_down_inject.scales": mx.zeros((1,))}
    codec = {name: "q8_0"}
    shapes = {name: [width, rank + streams]}
    meta = {"qwen4exp.hyper_connection.count": streams}

    assert split_shared_input(arrays, codec, meta, shapes, "qwen4exp") == 1
    down = arrays["blk.3.hc_attn_down.weight"]
    inject = arrays["blk.3.hc_attn_inject.weight"]
    assert mx.array_equal(down, merged[:rank])
    if float_inject:
        values = kq.dequantize(merged, mx.zeros((1,), dtype=mx.uint8), "q8_0",
                               dtype=mx.float32)
        assert inject.dtype == mx.float32
        assert inject.shape == (streams, width)
        assert mx.array_equal(inject, values[rank:])
        assert codec == {"blk.3.hc_attn_down.weight": "q8_0"}
        assert "blk.3.hc_attn_inject.scales" not in arrays
    else:
        assert mx.array_equal(inject, merged[rank:])
        assert codec == {"blk.3.hc_attn_down.weight": "q8_0",
                         "blk.3.hc_attn_inject.weight": "q8_0"}
    assert shapes == {"blk.3.hc_attn_down.weight": [width, rank],
                      "blk.3.hc_attn_inject.weight": [width, streams]}
    assert name not in arrays and "blk.3.hc_attn_down_inject.scales" not in arrays


def test_a_bf16_merged_inject_loads_as_float32(monkeypatch):
    # A BF16 file keeps its down rows bf16 and gets float32 inject rows.
    monkeypatch.delenv("GMLX_Q4_HC_INJECT_F32", raising=False)
    streams, rank, width = 4, 8, 64
    mx.random.seed(5)
    merged = mx.random.normal((rank + streams, width)).astype(mx.bfloat16)
    name = "blk.3.hc_ffn_down_inject.weight"
    arrays, codec = {name: merged}, {}
    shapes = {name: [width, rank + streams]}
    meta = {"qwen4exp.hyper_connection.count": streams}

    assert split_shared_input(arrays, codec, meta, shapes, "qwen4exp") == 1
    down = arrays["blk.3.hc_ffn_down.weight"]
    inject = arrays["blk.3.hc_ffn_inject.weight"]
    assert down.dtype == mx.bfloat16 and mx.array_equal(down, merged[:rank])
    assert inject.dtype == mx.float32
    assert mx.array_equal(inject, merged[rank:].astype(mx.float32))
    assert codec == {}


def test_split_shared_input_splits_shape_only_skipped_layers_and_isolates_joined_rows():
    import threading

    from gmlx.load import gguf_layout

    width, qkv, gate = 64, 96, 32
    meta = {"qwen35.ssm.inner_size": gate}
    # Simulate a segment load where blk.0 was skipped via extra_skip (present only in shapes).
    arrays: dict = {}
    codec: dict = {}
    shapes = {
        "blk.0.attn_qkv_gate.weight": [width, qkv + gate],
        "blk.0.attn_qkv_gate.qscale": [qkv + gate],
    }
    assert split_shared_input(arrays, codec, meta, shapes, "qwen35") == 1
    assert shapes == {
        "blk.0.attn_qkv.weight": [width, qkv],
        "blk.0.attn_gate.weight": [width, gate],
        "blk.0.attn_qkv.qscale": [qkv],
        "blk.0.attn_gate.qscale": [gate],
    }

    # Non-qwen4exp archs do not populate _JOINED_ROWS (avoiding stale array refs on worker threads).
    gguf_layout.clear_joined_rows()
    merged_q35 = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
    a_q35 = {"blk.0.attn_qkv_gate.weight": merged_q35}
    assert split_shared_input(a_q35, {}, meta, {}, "qwen35") == 1
    assert gguf_layout.take_joined_rows(
        a_q35["blk.0.attn_qkv.weight"], a_q35["blk.0.attn_gate.weight"]
    ) is None
    assert not gguf_layout._JOINED_ROWS

    # Concurrent split_shared_input on another thread must not wipe this thread's _JOINED_ROWS.
    meta_q4 = {"qwen4exp.ssm.inner_size": gate}
    merged_main = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
    a_main = {"blk.0.attn_qkv_gate.weight": merged_main}
    try:
        assert split_shared_input(a_main, {}, meta_q4, {}, "qwen4exp") == 1
        first_main = a_main["blk.0.attn_qkv.weight"]
        second_main = a_main["blk.0.attn_gate.weight"]

        def other_thread():
            merged_other = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
            a_other = {"blk.1.attn_qkv_gate.weight": merged_other}
            try:
                assert split_shared_input(a_other, {}, meta_q4, {}, "qwen4exp") == 1
            finally:
                gguf_layout.clear_joined_rows()

        t = threading.Thread(target=other_thread)
        t.start()
        t.join(10)
        assert not t.is_alive()
        assert gguf_layout.take_joined_rows(first_main, second_main) is merged_main
    finally:
        gguf_layout.clear_joined_rows()


def test_clear_joined_after_and_install_view_rebinds_clear_joined_rows(monkeypatch):
    from types import SimpleNamespace

    from gmlx.load import gguf_layout, loader
    from gmlx.models.qwen4_exp import model as q4_model

    width, qkv, gate = 64, 96, 32
    meta_q4 = {"qwen4exp.ssm.inner_size": gate}

    @gguf_layout.clear_joined_after
    def _ok_load():
        merged = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
        split_shared_input({"blk.0.attn_qkv_gate.weight": merged}, {}, meta_q4, {}, "qwen4exp")
        assert len(gguf_layout._JOINED_ROWS) == 1
        return "done"

    @gguf_layout.clear_joined_after
    def _fail_load():
        merged = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
        split_shared_input({"blk.0.attn_qkv_gate.weight": merged}, {}, meta_q4, {}, "qwen4exp")
        assert len(gguf_layout._JOINED_ROWS) == 1
        raise RuntimeError("boom")

    assert _ok_load() == "done"
    assert not gguf_layout._JOINED_ROWS

    with pytest.raises(RuntimeError, match="boom"):
        _fail_load()
    assert not gguf_layout._JOINED_ROWS

    # install_view_rebinds clears _JOINED_ROWS in finally even if prepare_runtime raises.
    merged = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
    split_shared_input({"blk.0.attn_qkv_gate.weight": merged}, {}, meta_q4, {}, "qwen4exp")
    assert len(gguf_layout._JOINED_ROWS) == 1
    monkeypatch.setattr(
        q4_model, "prepare_runtime",
        lambda m: (_ for _ in ()).throw(RuntimeError("prep boom")),
    )
    with pytest.raises(RuntimeError, match="prep boom"):
        loader.install_view_rebinds(SimpleNamespace(), "qwen4_exp")
    assert not gguf_layout._JOINED_ROWS

    # MTP / VLM-MTP entry points and _arm_spec_target also clear _JOINED_ROWS
    # on both success and failure.
    from gmlx.spec import mtp_load

    def _seed_joined():
        m = mx.zeros((qkv + gate, width), dtype=mx.bfloat16)
        split_shared_input({"blk.0.attn_qkv_gate.weight": m}, {}, meta_q4, {}, "qwen4exp")
        assert len(gguf_layout._JOINED_ROWS) == 1

    # _arm_spec_target(qwen4_exp) clears _JOINED_ROWS on both failure and success.
    _seed_joined()
    monkeypatch.setattr(mtp_load, "require_tiled_gdn", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="prep boom"):
        mtp_load._arm_spec_target(
            SimpleNamespace(), {"model_type": "qwen4_exp"}, log=lambda *a: None,
        )
    assert not gguf_layout._JOINED_ROWS

    _seed_joined()
    monkeypatch.setattr(
        q4_model, "prepare_runtime",
        lambda m: {"gdn_fused": 0, "gdn_fused_verify": 0, "gdn_ba_cat": 0},
    )
    mtp_load._arm_spec_target(
        SimpleNamespace(), {"model_type": "qwen4_exp"}, log=lambda *a: None,
    )
    assert not gguf_layout._JOINED_ROWS

    # _load_qwen4exp_mtp_drafter clears _JOINED_ROWS on both success and failure.
    def _fake_wire(*a, **k):
        _seed_joined()
        return {}, {}, "qwen4exp", {}, {}

    monkeypatch.setattr(mtp_load, "load_gguf_wire_bytes", _fake_wire)
    monkeypatch.setattr(mtp_load, "_build_qwen4exp_mtp_drafter", lambda *a, **k: "drafter")
    assert mtp_load._load_qwen4exp_mtp_drafter("/d.gguf", SimpleNamespace(), {}) == "drafter"
    assert not gguf_layout._JOINED_ROWS

    monkeypatch.setattr(
        mtp_load, "_build_qwen4exp_mtp_drafter",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("drafter boom")),
    )
    with pytest.raises(RuntimeError, match="drafter boom"):
        mtp_load._load_qwen4exp_mtp_drafter("/d.gguf", SimpleNamespace(), {})
    assert not gguf_layout._JOINED_ROWS

    # load_mtp_model and load_vlm_mtp_model clear _JOINED_ROWS on error exit.
    monkeypatch.setattr(
        mtp_load, "preflight",
        lambda *a, **k: (_seed_joined(), (_ for _ in ()).throw(RuntimeError("mtp boom"))),
    )
    with pytest.raises(RuntimeError, match="mtp boom"):
        mtp_load.load_mtp_model("/t.gguf")
    assert not gguf_layout._JOINED_ROWS

    from gmlx.load import vlm as vlm_mod

    monkeypatch.setattr(
        vlm_mod, "load_vlm_model",
        lambda *a, **k: (_seed_joined(), (_ for _ in ()).throw(RuntimeError("vlm mtp boom"))),
    )
    with pytest.raises(RuntimeError, match="vlm mtp boom"):
        mtp_load.load_vlm_mtp_model("/t.gguf", "/m.gguf")
    assert not gguf_layout._JOINED_ROWS
