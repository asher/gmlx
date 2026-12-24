"""Tests for llama.cpp-compatible control-vector GGUF I/O, discovery,
``gmlx validate``, and ``gmlx cvec`` (make / inspect)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import gguf
import numpy as np
import pytest
from safetensors.numpy import save_file as save_safetensors

from gmlx.commands import cvec as cvec_cmd
from gmlx.commands import manage
from gmlx.commands.cvec_flag import (
    duplicate_cvec,
    format_control_vector,
    parse_control_vector,
)
from gmlx.load.cvec import (
    SUPPORTED_CVEC_ARCHES,
    SUPPORTED_CVEC_TRAIN_ARCHES,
    cvec_arch_refusal,
    inspect_control_vector,
    is_control_vector_meta,
    load_control_vector,
    parse_layer_range,
    parse_layer_spec,
    save_control_vector,
    scan_control_vector_header,
)
from gmlx.load.discovery import classify_gguf
from gmlx.load.headerscan import scan_gguf


def _random_layers(n_layer: int, n_embd: int, seed: int = 0) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        k: rng.standard_normal(n_embd).astype(np.float32)
        for k in range(1, n_layer)
    }


def test_save_and_load_roundtrip_schema_and_i32_layer_count(tmp_path: Path):
    out = tmp_path / "vec.gguf"
    layers = _random_layers(n_layer=5, n_embd=32, seed=1)
    n = save_control_vector(layers, str(out), base_arch="qwen3", n_layer=5)
    assert n == 4

    # Verify GGUF wire schema matches llama-cvector-generator:
    # general.architecture = "controlvector", no general.type,
    # controlvector.layer_count = i32 (n_layer - 1), direction.1..direction.4.
    reader = gguf.GGUFReader(str(out))
    arch_f = reader.get_field("general.architecture")
    assert arch_f is not None and arch_f.contents() == "controlvector"
    assert reader.get_field("general.type") is None
    hint_f = reader.get_field("controlvector.model_hint")
    assert hint_f is not None and hint_f.contents() == "qwen3"
    lc_f = reader.get_field("controlvector.layer_count")
    assert lc_f is not None
    assert lc_f.types == [gguf.GGUFValueType.INT32]
    assert int(lc_f.contents()) == 4
    tensor_names = [t.name for t in reader.tensors]
    assert tensor_names == ["direction.1", "direction.2", "direction.3", "direction.4"]

    scan = scan_gguf(str(out))
    assert is_control_vector_meta(scan.kv)

    cv = load_control_vector(str(out), base_arch="qwen3", n_layer=5, n_embd=32)
    assert cv.model_hint == "qwen3"
    assert cv.n_layer == 5
    assert cv.n_embd == 32
    assert cv.active_layers == (1, 2, 3, 4)
    for k, expected in layers.items():
        np.testing.assert_allclose(np.asarray(cv.layers[k]), expected, atol=1e-6)


def test_load_warns_not_fails_on_loose_model_hint_and_ignores_direction_n_layer(
    tmp_path: Path, caplog
):
    # Simulate an external repeng/cvector-generator file with loose model_hint
    # ("qwen3" on a "qwen35" base) and an extra direction.<n_layer> tensor.
    path = tmp_path / "external.gguf"
    w = gguf.GGUFWriter(str(path), "controlvector")
    w.add_string("controlvector.model_hint", "qwen3")
    w.add_int32("controlvector.layer_count", 4)
    rng = np.random.default_rng(7)
    for k in (1, 2, 3, 4):  # 4 == n_layer on a 4-layer model
        w.add_tensor(f"direction.{k}", rng.standard_normal(16).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    with caplog.at_level(logging.WARNING, logger="gmlx.load.cvec"):
        hdr = scan_control_vector_header(
            str(path), base_arch="qwen35", n_layer=4, n_embd=16
        )
        assert hdr["layers"] == [1, 2, 3]
        assert hdr["ignored_layers"] == [4]

        cv = load_control_vector(
            str(path), base_arch="qwen35", n_layer=4, n_embd=16
        )
        assert cv.active_layers == (1, 2, 3)
        assert 4 not in cv.layers
    assert any("model_hint" in r.message for r in caplog.records)
    assert any("ignoring direction.4" in r.message for r in caplog.records)


def test_load_refuses_block_zero_out_of_range_and_wrong_embd(tmp_path: Path):
    # direction.0 must be refused.
    p0 = tmp_path / "blk0.gguf"
    w = gguf.GGUFWriter(str(p0), "controlvector")
    w.add_int32("controlvector.layer_count", 2)
    w.add_tensor("direction.0", np.ones(8, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(ValueError, match="block 0"):
        scan_control_vector_header(str(p0), base_arch="qwen3", n_layer=4, n_embd=8)
    with pytest.raises(ValueError, match="block 0"):
        load_control_vector(str(p0), base_arch="qwen3", n_layer=4, n_embd=8)

    # direction.5 on a 4-layer model (> n_layer) must be refused.
    p_hi = tmp_path / "hi.gguf"
    save_control_vector({1: np.ones(8, np.float32), 5: np.ones(8, np.float32)}, str(p_hi))
    with pytest.raises(ValueError, match="exceeds model layer count"):
        scan_control_vector_header(str(p_hi), base_arch="qwen3", n_layer=4, n_embd=8)
    with pytest.raises(ValueError, match="exceeds model layer count"):
        load_control_vector(str(p_hi), base_arch="qwen3", n_layer=4, n_embd=8)

    # Wrong n_embd must be refused strictly.
    p_ok = tmp_path / "ok.gguf"
    save_control_vector(_random_layers(4, 16), str(p_ok), base_arch="qwen3", n_layer=4)
    with pytest.raises(ValueError, match="hidden size"):
        load_control_vector(str(p_ok), base_arch="qwen3", n_layer=4, n_embd=32)

    # Non-float tensor dtype (e.g. I32) must be refused by both scan and load.
    p_int = tmp_path / "int32.gguf"
    wi = gguf.GGUFWriter(str(p_int), "controlvector")
    wi.add_int32("controlvector.layer_count", 2)
    wi.add_tensor("direction.1", np.ones(8, dtype=np.int32))
    wi.write_header_to_file()
    wi.write_kv_data_to_file()
    wi.write_tensors_to_file()
    wi.close()
    with pytest.raises(ValueError, match="dtype"):
        scan_control_vector_header(str(p_int), base_arch="qwen3", n_layer=3, n_embd=8)
    with pytest.raises(ValueError, match="dtype"):
        load_control_vector(str(p_int), base_arch="qwen3", n_layer=3, n_embd=8)

    # Layer range filtering works and rejects invalid bounds.
    cv = load_control_vector(
        str(p_ok), base_arch="qwen3", n_layer=4, n_embd=16, layer_range=(2, 3)
    )
    assert cv.active_layers == (2, 3)
    with pytest.raises(ValueError, match=">= 1"):
        parse_layer_range(0, 2, 4)
    with pytest.raises(ValueError, match="exceeds last steerable block"):
        parse_layer_range(1, 4, 4)
    assert parse_layer_spec("1,3-4", 6) == (1, 3, 4)


def test_discovery_and_validate_classify_control_vector_as_companion(
    tmp_path: Path, capsys
):
    path = tmp_path / "mood.gguf"
    save_control_vector(_random_layers(4, 16), str(path), base_arch="qwen3", n_layer=4)

    cls = classify_gguf(str(path))
    assert cls is not None
    assert cls.kind == "controlvector"
    assert cls.loadable is False

    # gmlx validate treats a control vector as a usable companion, not an
    # unsupported standalone model.
    rc = manage.cmd_validate(["--json", str(path)])
    assert rc == 0
    v = json.loads(capsys.readouterr().out)
    assert v["controlvector"] is True
    assert v["loadable"] is False
    assert v["usable"] is True
    assert v["arch_error"] is None


def test_arch_allowlist_and_refusals():
    for arch in ("llama", "mistral3", "qwen3", "qwen35", "qwen35moe",
                 "gemma4", "gpt-oss", "muse-glimmer", "kimi-k3"):
        assert arch in SUPPORTED_CVEC_ARCHES
        assert cvec_arch_refusal(arch) is None

    # kimi-k3 is inference-only (not RL-trainable).
    assert "kimi-k3" not in SUPPORTED_CVEC_TRAIN_ARCHES
    assert cvec_arch_refusal("kimi-k3", training=True) is not None
    assert cvec_arch_refusal("qwen3", training=True) is None

    # Known incompatible and unlisted architectures are refused.
    for bad in ("qwen4exp", "deepseek4", "deepseek41", "glm5-next",
                "hy_v4", "hy_v4_flash", "nemochonk", "gemma3n",
                "inkling2", "inkling2_loop", "sensenova_loop",
                "diffusion-gemma", "some-unlisted-arch"):
        assert cvec_arch_refusal(bad) is not None


def test_cvec_flag_parsing():
    assert parse_control_vector("mood.gguf") == ("mood.gguf", 1.0)
    assert parse_control_vector("mood.gguf:-1.5") == ("mood.gguf", -1.5)
    assert parse_control_vector("dir:with:colon/mood.gguf:0.25") == (
        "dir:with:colon/mood.gguf",
        0.25,
    )
    assert parse_control_vector(format_control_vector("v.gguf", -0.5)) == ("v.gguf", -0.5)
    assert duplicate_cvec([("a.gguf", 1.0), ("./a.gguf", 2.0)]) == "./a.gguf"
    with pytest.raises(Exception):
        parse_control_vector("v.gguf:1_0")


def test_cli_cvec_make_and_inspect(tmp_path: Path, capsys):
    cap_path = tmp_path / "cap.safetensors"
    out_path = tmp_path / "out.gguf"
    # 5 layers x 12 dims; layer 2 has zero difference to exercise zero-norm guard.
    pos = np.zeros((5, 12), dtype=np.float32)
    neg = np.zeros((5, 12), dtype=np.float32)
    pos[0] = 99.0  # block 0 must never be written
    pos[1] = np.arange(12, dtype=np.float32) * 0.1
    pos[2] = 5.0
    neg[2] = 5.0   # zero diff -> skipped with warning
    pos[3] = np.arange(12, dtype=np.float32) * 2.0
    pos[4] = np.arange(12, dtype=np.float32) * 10.0
    save_safetensors(
        {"pos.mean": pos, "neg.mean": neg},
        str(cap_path),
        metadata={"arch": "qwen3"},
    )

    rc = cvec_cmd.main([
        "make", str(cap_path),
        "--pos", "pos", "--neg", "neg",
        "--out", str(out_path),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "raw_l2" in captured.out
    assert "(skipped)" in captured.out
    assert "zero difference" in captured.err

    # Inspect text + JSON; capture row L mapped directly to direction.L,
    # unit-normalized to L2 norm 1.0.
    info = inspect_control_vector(str(out_path))
    assert info["model_hint"] == "qwen3"
    assert info["layer_count"] == 4
    assert [row["layer"] for row in info["layers"]] == [1, 3, 4]
    for row in info["layers"]:
        assert row["norm"] == pytest.approx(1.0, abs=1e-5)

    rc_ins = cvec_cmd.main(["inspect", str(out_path), "--json"])
    assert rc_ins == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["sha256"] == info["sha256"]

    # --no-normalize + --layers + --arch override.
    out_raw = tmp_path / "raw.gguf"
    rc_raw = cvec_cmd.main([
        "make", str(cap_path),
        "--pos", "pos", "--neg", "neg",
        "--layers", "3-4",
        "--arch", "llama",
        "--no-normalize",
        "--out", str(out_raw),
    ])
    assert rc_raw == 0
    capsys.readouterr()
    cv_raw = load_control_vector(str(out_raw), base_arch="llama", n_layer=5, n_embd=12)
    assert cv_raw.active_layers == (3, 4)
    np.testing.assert_allclose(np.asarray(cv_raw.layers[3]), pos[3] - neg[3], atol=1e-5)

    # All-zero selected layer returns error (no NaN written).
    rc_zero = cvec_cmd.main([
        "make", str(cap_path),
        "--pos", "pos", "--neg", "neg",
        "--layers", "2",
        "--out", str(tmp_path / "zero.gguf"),
    ])
    assert rc_zero == 1
    assert not (tmp_path / "zero.gguf").exists()


def test_wrong_width_does_not_warn_hidden_size_matches_and_save_cleans_tmp(
    tmp_path: Path, caplog, monkeypatch
):
    import logging
    import gguf

    path = tmp_path / "wide.gguf"
    save_control_vector(_random_layers(4, 16), str(path), base_arch="llama", n_layer=4)

    with caplog.at_level(logging.WARNING, logger="gmlx.load.cvec"):
        with pytest.raises(ValueError, match="expected model hidden size 32"):
            scan_control_vector_header(str(path), base_arch="qwen3", n_layer=4, n_embd=32)
        with pytest.raises(ValueError, match="expected model hidden size 32"):
            load_control_vector(str(path), base_arch="qwen3", n_layer=4, n_embd=32)
    assert "continuing because hidden size matches" not in caplog.text

    # Write failure leaves no .tmp or .temp files behind.
    out = tmp_path / "fail.gguf"
    orig_write = gguf.GGUFWriter.write_tensors_to_file

    def _boom(self, *a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(gguf.GGUFWriter, "write_tensors_to_file", _boom)
    try:
        with pytest.raises(OSError, match="disk full"):
            save_control_vector(_random_layers(3, 8), str(out), base_arch="qwen3", n_layer=3)
    finally:
        monkeypatch.setattr(gguf.GGUFWriter, "write_tensors_to_file", orig_write)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "wide.gguf"]
    assert leftovers == []
