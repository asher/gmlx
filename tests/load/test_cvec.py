"""Tests for llama.cpp-compatible control-vector GGUF I/O, discovery,
``gmlx validate``, and ``gmlx cvec`` (make / merge / inspect)."""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import gguf
import numpy as np
import pytest
from f32_exact import f32_exact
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


@f32_exact
def test_cli_cvec_make_pca_recovery_sign_and_guards(tmp_path: Path, capsys):
    cap_path = tmp_path / "pca_cap.safetensors"
    out_path = tmp_path / "pca.gguf"

    # 6 layers, 6 paired prompts, 8 dims.
    n_layer, n_prompts, n_embd = 6, 6, 8
    pos_rows = np.zeros((n_layer, n_prompts, n_embd), dtype=np.float32)
    neg_rows = np.zeros((n_layer, n_prompts, n_embd), dtype=np.float32)

    # Layer 1: constant steering vector u + small orthogonal noise.
    # If mean(D) were subtracted, u would vanish and PCA would pick orthogonal noise.
    u1 = np.array([1.0, -2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u1 /= np.linalg.norm(u1)
    orth = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    base1 = np.arange(n_prompts * n_embd, dtype=np.float64).reshape(n_prompts, n_embd) * 0.1
    noise_scales = np.array([-0.05, 0.05, -0.04, 0.04, -0.03, 0.03], dtype=np.float64)
    neg_rows[1] = base1.astype(np.float32)
    pos_rows[1] = (base1 + 3.0 * u1[None, :] + noise_scales[:, None] * orth[None, :]).astype(np.float32)

    # Layer 2: zero-variance paired diffs -> skipped with warning.
    pos_rows[2] = 4.0
    neg_rows[2] = 4.0

    # Layer 3: exact zero mean (mu == 0) with majority negative projection along +e0:
    # diffs are [-1, -1, -1, -1, +2, +2] * e0 -> sum = 0, majority is along -e0.
    e0 = np.zeros(n_embd, dtype=np.float64)
    e0[0] = 1.0
    coeffs3 = np.array([-1.0, -1.0, -1.0, -1.0, 2.0, 2.0], dtype=np.float64)
    pos_rows[3] = (coeffs3[:, None] * e0[None, :]).astype(np.float32)

    # Layer 4: varied positive amplitudes along a known negative-leading unit direction
    # to verify sign disambiguation aligns with mu = D.mean(axis=0).
    u4 = np.array([-0.6, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    amps4 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    pos_rows[4] = (amps4[:, None] * u4[None, :]).astype(np.float32)

    # Layer 5: exact zero mean (mu == 0) with opposite majority (+e0):
    # guarantees the v = -v tie-breaker runs regardless of BLAS singular vector sign.
    coeffs5 = np.array([1.0, 1.0, 1.0, 1.0, -2.0, -2.0], dtype=np.float64)
    pos_rows[5] = (coeffs5[:, None] * e0[None, :]).astype(np.float32)

    save_safetensors(
        {
            "pos.mean": pos_rows.mean(axis=1),
            "neg.mean": neg_rows.mean(axis=1),
            "pos.rows": pos_rows.astype(np.float16),
            "neg.rows": neg_rows.astype(np.float16),
        },
        str(cap_path),
        metadata={"arch": "qwen3"},
    )

    rc = cvec_cmd.main([
        "make", str(cap_path),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--out", str(out_path),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "raw_l2" in captured.out
    assert "out_l2" in captured.out
    assert "zero variance" in captured.err
    # Layers 3 and 5 have raw_l2 == 0.0 but non-zero variance, so they must not be marked skipped.
    lines_by_layer = {
        int(ln.split()[0]): ln
        for ln in captured.out.splitlines()
        if ln.strip() and ln.strip()[0].isdigit()
    }
    assert "(skipped)" in lines_by_layer[2]
    assert "(skipped)" not in lines_by_layer[3]
    assert "(skipped)" not in lines_by_layer[5]

    cv = load_control_vector(str(out_path), base_arch="qwen3", n_layer=n_layer, n_embd=n_embd)
    assert cv.active_layers == (1, 3, 4, 5)

    # Layer 1 matches u1 closely (proving mean(D) was not subtracted).
    v1 = np.asarray(cv.layers[1], dtype=np.float64)
    assert float(np.linalg.norm(v1)) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(v1, u1)) > 0.999

    # Layer 3 tie-breaker picks -e0; layer 5 tie-breaker picks +e0.
    v3 = np.asarray(cv.layers[3], dtype=np.float64)
    np.testing.assert_allclose(v3, -e0, atol=1e-5)
    v5 = np.asarray(cv.layers[5], dtype=np.float64)
    np.testing.assert_allclose(v5, e0, atol=1e-5)

    # Layer 4 matches exact float64 PCA of the float16-stored rows and aligns with mu.
    v4 = np.asarray(cv.layers[4], dtype=np.float64)
    d4_f16 = (pos_rows[4].astype(np.float16).astype(np.float64)
              - neg_rows[4].astype(np.float16).astype(np.float64))
    _, _, vt4_ref = np.linalg.svd(d4_f16, full_matrices=False)
    ref4 = vt4_ref[0]
    if float(np.dot(ref4, d4_f16.mean(axis=0))) < 0.0:
        ref4 = -ref4
    np.testing.assert_allclose(v4, ref4, atol=1e-6)
    assert float(np.dot(v4, u4)) > 0.9999

    # PCA table prints cos_mean: ~1.0 on aligned layers, 0.0 on zero-mean layers.
    assert "cos_mean" in captured.out
    assert float(lines_by_layer[1].split()[2]) == pytest.approx(1.0, abs=1e-3)
    assert float(lines_by_layer[3].split()[2]) == pytest.approx(0.0, abs=1e-6)
    assert float(lines_by_layer[4].split()[2]) == pytest.approx(1.0, abs=1e-3)


def test_cli_cvec_make_pca_errors_and_refusals(tmp_path: Path, capsys):
    # 1. Missing .rows -> exit 2 with actionable gmlx capture --rows hint.
    no_rows = tmp_path / "no_rows.safetensors"
    save_safetensors(
        {
            "pos.mean": np.ones((4, 8), dtype=np.float32),
            "neg.mean": np.zeros((4, 8), dtype=np.float32),
        },
        str(no_rows),
    )
    rc = cvec_cmd.main([
        "make", str(no_rows),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--out", str(tmp_path / "out.gguf"),
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "gmlx capture" in err and "--rows pos,neg" in err

    # 2. --no-normalize with --method pca -> exit 2.
    rc = cvec_cmd.main([
        "make", str(no_rows),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--no-normalize",
        "--out", str(tmp_path / "out.gguf"),
    ])
    assert rc == 2
    assert "--no-normalize" in capsys.readouterr().err

    # 2b. Overwriting the input capture file (direct or symlink, mean or pca) -> exit 2.
    before_bytes = no_rows.read_bytes()
    cap_link = tmp_path / "cap_link.safetensors"
    cap_link.symlink_to(no_rows)
    for method, target in (("mean", no_rows), ("mean", cap_link), ("pca", no_rows)):
        rc = cvec_cmd.main([
            "make", str(no_rows),
            "--pos", "pos", "--neg", "neg",
            "--method", method,
            "--out", str(target),
        ])
        assert rc == 2
        assert "must not overwrite" in capsys.readouterr().err
    assert no_rows.read_bytes() == before_bytes

    # 3. Single prompt (n_prompts < 2) -> exit 2.
    one_prompt = tmp_path / "one.safetensors"
    save_safetensors(
        {
            "pos.rows": np.ones((3, 1, 8), dtype=np.float16),
            "neg.rows": np.zeros((3, 1, 8), dtype=np.float16),
        },
        str(one_prompt),
    )
    rc = cvec_cmd.main([
        "make", str(one_prompt),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--out", str(tmp_path / "out.gguf"),
    ])
    assert rc == 2
    assert "at least 2" in capsys.readouterr().err

    # 4. Mismatched prompt counts -> exit 2.
    mismatch = tmp_path / "mismatch.safetensors"
    save_safetensors(
        {
            "pos.rows": np.ones((3, 4, 8), dtype=np.float16),
            "neg.rows": np.zeros((3, 3, 8), dtype=np.float16),
        },
        str(mismatch),
    )
    rc = cvec_cmd.main([
        "make", str(mismatch),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--out", str(tmp_path / "out.gguf"),
    ])
    assert rc == 2
    assert "line by line" in capsys.readouterr().err

    # 5. Non-finite (NaN) paired diff -> exit 1 before SVD, nothing written.
    nan_cap = tmp_path / "nan.safetensors"
    p_nan = np.ones((3, 3, 8), dtype=np.float16)
    p_nan[1, 0, 2] = np.nan
    save_safetensors(
        {
            "pos.rows": p_nan,
            "neg.rows": np.zeros((3, 3, 8), dtype=np.float16),
        },
        str(nan_cap),
    )
    nan_out = tmp_path / "nan.gguf"
    rc = cvec_cmd.main([
        "make", str(nan_cap),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--out", str(nan_out),
    ])
    assert rc == 1
    assert "NaN or Inf" in capsys.readouterr().err
    assert not nan_out.exists()

    # 6. All selected layers zero-variance -> exit 1, nothing written.
    zero_cap = tmp_path / "zero.safetensors"
    same = np.ones((3, 4, 8), dtype=np.float16)
    save_safetensors({"pos.rows": same, "neg.rows": same}, str(zero_cap))
    zero_out = tmp_path / "zero_pca.gguf"
    rc = cvec_cmd.main([
        "make", str(zero_cap),
        "--pos", "pos", "--neg", "neg",
        "--method", "pca",
        "--out", str(zero_out),
    ])
    assert rc == 1
    assert "zero variance" in capsys.readouterr().err
    assert not zero_out.exists()


@f32_exact
def test_cli_cvec_merge_weighted_policies_normalize_and_layer_count(
    tmp_path: Path, capsys
):
    # Partial vectors on a 32-layer model (controlvector.layer_count = 31):
    # a has layers {10, 12}, b has layers {12, 15}.
    va10 = np.array([1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    va12 = np.array([0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vb12 = np.array([0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vb15 = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32)

    pa = tmp_path / "a.gguf"
    pb = tmp_path / "b.gguf"
    save_control_vector({10: va10, 12: va12}, str(pa), base_arch="qwen3", n_layer=32)
    save_control_vector({12: vb12, 15: vb15}, str(pb), base_arch="qwen3", n_layer=32)

    # Default union, negative subtraction (a*1.0 + b*-0.5), preserves weights and layer_count=31.
    out_union = tmp_path / "union.gguf"
    rc = cvec_cmd.main([
        "merge", str(pa), f"{pb}:-0.5",
        "--out", str(out_union),
    ])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "out_l2" in out_txt
    info = inspect_control_vector(str(out_union))
    assert info["layer_count"] == 31
    assert info["model_hint"] == "qwen3"
    assert [row["layer"] for row in info["layers"]] == [10, 12, 15]
    cv = load_control_vector(str(out_union), base_arch="qwen3", n_layer=32, n_embd=8)
    np.testing.assert_allclose(np.asarray(cv.layers[10]), va10, atol=1e-6)
    np.testing.assert_allclose(np.asarray(cv.layers[12]), va12 - 0.5 * vb12, atol=1e-6)
    np.testing.assert_allclose(np.asarray(cv.layers[15]), -0.5 * vb15, atol=1e-6)

    # Intersect + --normalize + --layers spanning up to preserved layer_count (31).
    out_inter = tmp_path / "inter.gguf"
    rc = cvec_cmd.main([
        "merge", f"{pa}:2.0", f"{pb}:0.5",
        "--layer-policy", "intersect",
        "--layers", "10-31",
        "--normalize",
        "--out", str(out_inter),
    ])
    assert rc == 0
    capsys.readouterr()
    info_i = inspect_control_vector(str(out_inter))
    assert info_i["layer_count"] == 31
    assert [row["layer"] for row in info_i["layers"]] == [12]
    assert info_i["layers"][0]["norm"] == pytest.approx(1.0, abs=1e-5)
    expected12 = 2.0 * va12.astype(np.float64) + 0.5 * vb12.astype(np.float64)
    expected12 /= np.linalg.norm(expected12)
    cv_i = load_control_vector(str(out_inter), base_arch="qwen3", n_layer=32, n_embd=8)
    np.testing.assert_allclose(np.asarray(cv_i.layers[12]), expected12, atol=1e-5)


def test_cli_cvec_merge_understated_header_and_guards(tmp_path: Path, capsys):
    # Understated header: controlvector.layer_count = 2 even though direction.6 exists.
    under = tmp_path / "understated.gguf"
    w = gguf.GGUFWriter(str(under), "controlvector", use_temp_file=False)
    w.add_string("controlvector.model_hint", "qwen3")
    w.add_int32("controlvector.layer_count", 2)
    w.add_tensor("direction.1", np.ones(8, dtype=np.float32))
    w.add_tensor("direction.6", np.full(8, 2.0, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    other = tmp_path / "other.gguf"
    save_control_vector(
        {1: np.full(8, 3.0, dtype=np.float32)},
        str(other),
        base_arch="llama",
        n_layer=4,
    )

    # Merging warns on disagreeing model_hint and hardens layer_count to >= max(layers)=6.
    merged = tmp_path / "merged.gguf"
    rc = cvec_cmd.main(["merge", str(under), str(other), "--out", str(merged)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "different model_hint" in captured.err
    info = inspect_control_vector(str(merged))
    assert info["layer_count"] == 6
    assert info["model_hint"] == "qwen3"
    assert [row["layer"] for row in info["layers"]] == [1, 6]

    # Passing --arch suppresses the model_hint disagreement warning.
    merged_arch = tmp_path / "merged_arch.gguf"
    rc = cvec_cmd.main([
        "merge", str(under), str(other),
        "--arch", "qwen35",
        "--out", str(merged_arch),
    ])
    assert rc == 0
    assert "different model_hint" not in capsys.readouterr().err
    assert inspect_control_vector(str(merged_arch))["model_hint"] == "qwen35"

    # Overwrite refusal: direct path and symlink -> exit 2, input untouched.
    before_sha = inspect_control_vector(str(other))["sha256"]
    rc = cvec_cmd.main(["merge", str(under), str(other), "--out", str(other)])
    assert rc == 2
    assert "must not overwrite" in capsys.readouterr().err
    sym = tmp_path / "link_to_other.gguf"
    sym.symlink_to(other)
    rc = cvec_cmd.main(["merge", str(under), str(other), "--out", str(sym)])
    assert rc == 2
    assert "must not overwrite" in capsys.readouterr().err
    assert inspect_control_vector(str(other))["sha256"] == before_sha

    # Fewer than 2 inputs -> exit 2.
    rc = cvec_cmd.main(["merge", str(other), "--out", str(tmp_path / "one.gguf")])
    assert rc == 2
    assert "at least 2" in capsys.readouterr().err

    # Mismatched n_embd -> exit 1.
    wide = tmp_path / "wide16.gguf"
    save_control_vector({1: np.ones(16, dtype=np.float32)}, str(wide), base_arch="qwen3", n_layer=4)
    rc = cvec_cmd.main(["merge", str(other), str(wide), "--out", str(tmp_path / "bad.gguf")])
    assert rc == 1
    assert "hidden size mismatch" in capsys.readouterr().err

    # Cancellation to exact zero norm -> skipped layer warning, or exit 1 if all zero.
    rc_all_zero = cvec_cmd.main([
        "merge", f"{other}:1.0", f"{other}:-1.0",
        "--out", str(tmp_path / "cancelled.gguf"),
    ])
    assert rc_all_zero == 1
    assert "zero norm" in capsys.readouterr().err
    assert not (tmp_path / "cancelled.gguf").exists()

    # Partial cancellation: layer 1 cancels (3 - 3 = 0), layer 6 survives.
    partial_cancel = tmp_path / "partial_cancel.gguf"
    rc_part = cvec_cmd.main([
        "merge", f"{under}:3.0", f"{other}:-1.0",
        "--arch", "qwen3",
        "--out", str(partial_cancel),
    ])
    assert rc_part == 0
    cap_part = capsys.readouterr()
    assert "zero norm" in cap_part.err
    assert "(skipped)" in cap_part.out
    assert [r["layer"] for r in inspect_control_vector(str(partial_cancel))["layers"]] == [6]

    # Overflow weights: 1e200 (non-finite float64 norm) and 1e40 (float32 overflow) -> exit 1.
    for bad_w, tag, expected_err in (
        ("1e200", "ovf64", "non-finite"),
        ("1e40", "ovf32", "overflows float32"),
    ):
        ovf_out = tmp_path / f"{tag}.gguf"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rc_ovf = cvec_cmd.main([
                "merge", f"{other}:{bad_w}", f"{other}:{bad_w}",
                "--out", str(ovf_out),
            ])
        assert rc_ovf == 1
        assert expected_err in capsys.readouterr().err
        assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
        assert not ovf_out.exists()

    # Float32 underflow weight (1e-50): all underflow -> exit 1, nothing written.
    uf_all_out = tmp_path / "uf_all.gguf"
    rc_uf_all = cvec_cmd.main([
        "merge", f"{other}:1e-50", f"{other}:1e-50",
        "--out", str(uf_all_out),
    ])
    assert rc_uf_all == 1
    assert "zero norm" in capsys.readouterr().err
    assert not uf_all_out.exists()

    # Float32 underflow on one layer only -> underflowing layer skipped, surviving layer kept.
    big_other = tmp_path / "big_other.gguf"
    save_control_vector(
        {
            1: np.ones(8, dtype=np.float32),
            6: np.full(8, 1e20, dtype=np.float32),
        },
        str(big_other),
        base_arch="qwen3",
        n_layer=8,
    )
    uf_part_out = tmp_path / "uf_part.gguf"
    rc_uf_part = cvec_cmd.main([
        "merge", f"{other}:1e-50", f"{big_other}:1e-50",
        "--arch", "qwen3",
        "--out", str(uf_part_out),
    ])
    assert rc_uf_part == 0
    cap_uf = capsys.readouterr()
    assert "zero norm" in cap_uf.err
    assert "(skipped)" in cap_uf.out
    assert [r["layer"] for r in inspect_control_vector(str(uf_part_out))["layers"]] == [6]

    # Disjoint layer sets under --layer-policy intersect -> exit 1, nothing written.
    disjoint_a = tmp_path / "disjoint_a.gguf"
    disjoint_b = tmp_path / "disjoint_b.gguf"
    save_control_vector({1: np.ones(8, dtype=np.float32)}, str(disjoint_a), base_arch="qwen3", n_layer=4)
    save_control_vector({2: np.ones(8, dtype=np.float32)}, str(disjoint_b), base_arch="qwen3", n_layer=4)
    disjoint_out = tmp_path / "disjoint.gguf"
    rc_disj = cvec_cmd.main([
        "merge", str(disjoint_a), str(disjoint_b),
        "--layer-policy", "intersect",
        "--out", str(disjoint_out),
    ])
    assert rc_disj == 1
    assert "no layers remain" in capsys.readouterr().err
    assert not disjoint_out.exists()

    # Non-existent input path -> exit 2, nothing written.
    missing_out = tmp_path / "missing_out.gguf"
    rc_miss = cvec_cmd.main([
        "merge", str(other), str(tmp_path / "does_not_exist.gguf"),
        "--out", str(missing_out),
    ])
    assert rc_miss == 2
    assert "not found" in capsys.readouterr().err
    assert not missing_out.exists()
