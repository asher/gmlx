"""Tests for control-vector project/clamp modes (static, mixed rows batching,
live updates, config/request/APC salting), cvec preset/auto layer selection and
KLD calibration, and offline ``gmlx tokenize``."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import yaml

from f32_exact import f32_exact
from gmlx import lora_rows
from gmlx.commands import cvec as cvec_cmd
from gmlx.commands import tokenize as tokenize_cmd
from gmlx.config import build_config, load_config, resolve_model
from gmlx.load.cvec import (
    CVEC_MODE_TO_CODE,
    ControlVector,
    load_control_vector,
    save_control_vector,
    validate_cvec_apply_mode,
)
from gmlx.load.cvec_runtime import (
    CvecIdentity,
    cvec_state,
    install_control_vectors,
    remove_control_vectors,
)
from gmlx.serve.bridge_vlm import _fill_adapters, cvec_listing
from gmlx.serve.lora_request import AdapterRequestError, request_lora, salted
from gmlx.tune.cvec_presets import (
    CVEC_PRESETS,
    CalibrationPoint,
    extract_directions,
    layer_probe_stats,
    pick_recommended_strength,
    select_layer_band,
)


class _PassBlock(nn.Module):
    """Identity residual block so exact residual math is verifiable to float32 precision."""

    def __call__(self, x, mask=None, cache=None):
        return x


class _PassTrunk(nn.Module):
    def __init__(self, n_layers: int, embed_table: mx.array):
        super().__init__()
        self.embed = embed_table
        self.layers = [_PassBlock() for _ in range(n_layers)]
        self.args = SimpleNamespace(
            num_hidden_layers=n_layers, hidden_size=int(embed_table.shape[1])
        )

    def __call__(self, inputs, cache=None):
        h = self.embed[inputs]
        for layer in self.layers:
            h = layer(h)
        return h


class _PassModel(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.model = trunk
        self.args = trunk.args

    @property
    def layers(self):
        return self.model.layers

    def __call__(self, inputs, cache=None):
        return self.model(inputs, cache=cache)


def _unit_cv(path: str, n_layer: int, d: int, layer_idx: int, vec: np.ndarray) -> ControlVector:
    arr = mx.array(vec.astype(np.float32))
    mx.eval(arr)
    return ControlVector(
        path=path,
        model_hint="qwen3",
        n_layer=n_layer,
        n_embd=d,
        layers={layer_idx: arr},
        sha256="sha-unit",
    )


# ---------------------------------------------------------------------------
# 1. Control-vector project and clamp modes (static + rows + APC salt)
# ---------------------------------------------------------------------------


@f32_exact
def test_cvec_project_and_clamp_exact_math_static():
    d = 4
    # Token 0: positive projection along e0 (+3, 1, 0, 0)
    # Token 1: negative projection along e0 (-2, 5, 0, 0)
    # Token 2: orthogonal to e0 (0, 4, -1, 2)
    embed = mx.array(
        [[3.0, 1.0, 0.0, 0.0], [-2.0, 5.0, 0.0, 0.0], [0.0, 4.0, -1.0, 2.0]],
        dtype=mx.float32,
    )
    m = _PassModel(_PassTrunk(3, embed))
    x = mx.array([[0, 1, 2]], dtype=mx.int32)
    # Use a non-unit vector (length 5) to confirm project/clamp normalize to unit u.
    cv = _unit_cv("dir.gguf", 3, d, 1, np.array([5.0, 0.0, 0.0, 0.0]))

    # project at s=1.0: zeros out e0 on both positive and negative tokens; orthogonal unchanged.
    install_control_vectors(
        m, [(cv, 1.0)], base_arch="qwen3", mode="static", apply_modes=["project"]
    )
    out_proj = np.asarray(m(x))
    expected_proj = np.array([[[0.0, 1.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 4.0, -1.0, 2.0]]])
    np.testing.assert_allclose(out_proj, expected_proj, atol=1e-6)

    # Switch live to clamp (s=1.0) without reloading:
    # token 0 (+3) clamped to 0; token 1 (-2) and token 2 (0) UNCHANGED bit-exact!
    st = cvec_state(m)
    assert st is not None
    st.set_static_modes(["clamp"])
    out_clamp = np.asarray(m(x))
    expected_clamp = np.array([[[0.0, 1.0, 0.0, 0.0], [-2.0, 5.0, 0.0, 0.0], [0.0, 4.0, -1.0, 2.0]]])
    np.testing.assert_allclose(out_clamp, expected_clamp, atol=1e-6)

    # Negative strength in clamp (s=-1.0): clamps negative side (token 1 -> 0), leaves +3 untouched!
    st.set_static_strengths([-1.0])
    out_clamp_neg = np.asarray(m(x))
    expected_neg = np.array([[[3.0, 1.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 4.0, -1.0, 2.0]]])
    np.testing.assert_allclose(out_clamp_neg, expected_neg, atol=1e-6)

    # Live switch back to add (s=1.0): adds raw vector [5, 0, 0, 0] everywhere.
    st.set_static_strengths([1.0])
    st.set_static_modes(["add"])
    out_add = np.asarray(m(x))
    np.testing.assert_allclose(out_add[0, :, 0], [8.0, 3.0, 5.0], atol=1e-6)
    remove_control_vectors(m)


@f32_exact
def test_cvec_rows_mixed_batch_add_project_clamp_and_bare():
    d = 4
    embed = mx.array(
        [[3.0, 1.0, 0.0, 0.0], [-2.0, 5.0, 0.0, 0.0]], dtype=mx.float32
    )
    m = _PassModel(_PassTrunk(3, embed))
    cv = _unit_cv("dir.gguf", 3, d, 1, np.array([2.0, 0.0, 0.0, 0.0]))

    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        lora_rows.configure("rows", 1)
        install_control_vectors(
            m, [(cv, 1.0)], base_arch="qwen3", mode="rows", slot_offset=0
        )
        reg = lora_rows.UidRegistry()
        # 4 rows in ONE batch:
        # row 0: bare (scale 0)
        # row 1: add (scale 1.0, mode=0) -> +2 along e0
        # row 2: project (scale 1.0, mode=1) -> e0 zeroed on both +3 and -2
        # row 3: clamp (scale 1.0, mode=2) -> +3 zeroed, -2 untouched!
        reg.register(0, [0.0], modes=[CVEC_MODE_TO_CODE["add"]])
        reg.register(1, [1.0], modes=[CVEC_MODE_TO_CODE["add"]])
        reg.register(2, [1.0], modes=[CVEC_MODE_TO_CODE["project"]])
        reg.register(3, [1.0], modes=[CVEC_MODE_TO_CODE["clamp"]])

        x = mx.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=mx.int32)
        with lora_rows.bind(reg), lora_rows.published([0, 1, 2, 3]):
            out = np.asarray(m(x))

        np.testing.assert_allclose(out[0, :, 0], [3.0, -2.0], atol=1e-6)
        np.testing.assert_allclose(out[1, :, 0], [5.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out[2, :, 0], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out[3, :, 0], [0.0, -2.0], atol=1e-6)
        remove_control_vectors(m)
    finally:
        lora_rows.configure(prev_mode, prev_slots)


def test_cvec_mode_config_request_and_apc_salt_isolation(tmp_path: Path):
    base = tmp_path / "base.gguf"
    base.write_bytes(b"GGUF")
    cv = tmp_path / "mood.gguf"
    save_control_vector({1: np.ones(8, dtype=np.float32)}, str(cv), base_arch="qwen3", n_layer=4)

    cfg = build_config({
        "models": {
            "m-clamp": {
                "path": str(base),
                "control_vectors": [
                    {"path": str(cv), "strength": 1.0, "layer_range": [1, 2], "mode": "clamp"}
                ],
            },
            "m-add": {
                "path": str(base),
                "control_vectors": [
                    {"path": str(cv), "strength": 1.0, "layer_range": [1, 2]}
                ],
            },
        }
    })
    assert cfg.models["m-clamp"].control_vectors == ((str(cv), 1.0, (1, 2), "clamp"),)
    assert cfg.models["m-add"].control_vectors == ((str(cv), 1.0, (1, 2)),)

    rm_clamp = resolve_model("m-clamp", cfg)
    rm_add = resolve_model("m-add", cfg)
    models = {"m-clamp": rm_clamp, "m-add": rm_add}
    _fill_adapters(rm_clamp, models)
    _fill_adapters(rm_add, models)
    # Both share ONE resident slot!
    assert len(rm_clamp.control_vectors) == 1
    assert rm_clamp.cvec_slots == (0,)
    assert rm_add.cvec_slots == (0,)

    # /v1/models listing exposes mode only when non-default.
    assert cvec_listing(rm_clamp)[0]["mode"] == "clamp"
    assert "mode" not in cvec_listing(rm_add)[0]

    # Request override + APC salt isolation across add, project, clamp!
    ids = (CvecIdentity(str(cv), "abc123", (1, 2), "add"),)
    r_add = salted(request_lora(rm_add, {}), ids)
    r_clamp = salted(request_lora(rm_clamp, {}), ids)
    r_proj = salted(
        request_lora(rm_add, {"control_vectors": [{"id": "mood.gguf", "strength": 1.0, "mode": "project"}]}),
        ids,
    )
    assert r_add.salt != 0
    assert len({r_add.salt, r_clamp.salt, r_proj.salt}) == 3

    # Bad mode rejected in request and config.
    with pytest.raises(AdapterRequestError, match="mode"):
        request_lora(rm_add, {"control_vectors": [{"id": "mood.gguf", "mode": "bogus"}]})
    with pytest.raises(ValueError, match="control-vector mode"):
        validate_cvec_apply_mode("bogus")

    # --print-config round-trip preserves mode.
    from gmlx.serve.server import _dump_cfg_yaml

    text = _dump_cfg_yaml(cfg)
    p = tmp_path / "out.yaml"
    p.write_text(text)
    cfg2 = load_config(str(p))
    assert cfg2.models["m-clamp"].control_vectors == ((str(cv), 1.0, (1, 2), "clamp"),)
    assert cfg2.models["m-add"].control_vectors == ((str(cv), 1.0, (1, 2)),)


# ---------------------------------------------------------------------------
# 2. Built-in cvec presets, auto layer selection, and direction extraction
# ---------------------------------------------------------------------------


def test_cvec_presets_catalog_and_cli_list(capsys):
    assert set(CVEC_PRESETS) == {"concise", "direct", "terse-thinking", "formal"}
    for name, preset in CVEC_PRESETS.items():
        assert preset.name == name
        assert len(preset.prompts) >= 16
        assert preset.pos_system and preset.neg_system
        assert preset.pos_system != preset.neg_system
    assert CVEC_PRESETS["terse-thinking"].think is True
    assert CVEC_PRESETS["concise"].think is False

    rc = cvec_cmd.main(["preset", "--list", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["name"] for r in rows} == set(CVEC_PRESETS)


def test_auto_layer_band_selection_and_direction_extraction():
    rng = np.random.default_rng(42)
    n_layer, n_prompts, d = 20, 24, 32
    pos = rng.standard_normal((n_layer, n_prompts, d)).astype(np.float32) * 0.5
    neg = rng.standard_normal((n_layer, n_prompts, d)).astype(np.float32) * 0.5

    # Inject a strong, clean semantic separation exclusively in layers 8..13.
    true_dir = np.zeros(d, dtype=np.float32)
    true_dir[0] = 1.0
    for k in range(8, 14):
        pos[k] += 2.5 * true_dir
        neg[k] -= 2.5 * true_dir

    stats = layer_probe_stats(pos, neg)
    assert len(stats) == n_layer - 1  # blocks 1..19 (never block 0)
    selected, layer_stats = select_layer_band(stats, n_layer)
    assert all(1 <= k < n_layer for k in selected)
    # Every layer in 8..13 has near-perfect held-out AUROC and dominates the selected band.
    auroc_by_layer = {s.layer: s.auroc for s in layer_stats}
    for k in range(8, 14):
        assert auroc_by_layer[k] >= 0.95
    overlap = set(selected) & set(range(8, 14))
    assert len(overlap) >= 5

    # Extract mean & pca directions and verify unit norms and alignment with true_dir.
    dirs_mean = extract_directions(pos, neg, selected, method="mean", normalize=True)
    dirs_pca = extract_directions(pos, neg, selected, method="pca", normalize=True)
    for k in overlap:
        np.testing.assert_allclose(np.linalg.norm(dirs_mean[k]), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(dirs_pca[k]), 1.0, atol=1e-5)
        assert float(dirs_mean[k] @ true_dir) > 0.95
        assert float(dirs_pca[k] @ true_dir) > 0.90

    # Calibration recommender picks strongest magnitude <= target_kld, and
    # returns None (never a failing strength) when all candidates exceed target.
    pts = [
        CalibrationPoint(0.5, 0.002, 0.0001, 0.98, True),
        CalibrationPoint(1.0, 0.008, 0.0002, 0.95, True),
        CalibrationPoint(1.5, 0.025, 0.001, 0.88, False),
    ]
    assert pick_recommended_strength(pts, target_kld=0.01) == 1.0
    assert pick_recommended_strength([pts[2]], target_kld=0.01) is None

    # Negative clamp sweep picks largest magnitude (-1.0 over -0.5) within target.
    clamp_pts = [
        CalibrationPoint(-0.25, 0.001, 0.0001, 0.99, True),
        CalibrationPoint(-0.5, 0.004, 0.0002, 0.97, True),
        CalibrationPoint(-1.0, 0.009, 0.0003, 0.94, True),
        CalibrationPoint(-1.5, 0.04, 0.001, 0.85, False),
    ]
    assert pick_recommended_strength(clamp_pts, target_kld=0.01) == -1.0

    # When AUROC saturates at 1.0 on every layer, Fisher separation still
    # distinguishes the strongest band even if late layers have larger raw_l2.
    sat_stats = [
        (k, 1.0 + 0.5 * k, 1.0, 8.0 if 4 <= k <= 7 else 0.5)
        for k in range(1, 12)
    ]
    sat_sel, _ = select_layer_band(sat_stats, n_layer=12)
    assert set(sat_sel) == {4, 5, 6, 7}


# ---------------------------------------------------------------------------
# 3. Offline `gmlx tokenize` CLI (header-only minimal GGUF, zero weights)
# ---------------------------------------------------------------------------


def _write_header_only_gguf(path: Path, *, extra_vocab: int = 0) -> None:
    """Write a minimal valid GGUF v3 file with only tokenizer KV metadata
    (0 tensors) for offline ``gmlx tokenize`` tests."""
    # GGUF types: UINT32=4, INT32=5, FLOAT32=6, BOOL=7, STRING=8, ARRAY=9
    def _u32(v: int) -> bytes:
        return struct.pack("<I", v)

    def _u64(v: int) -> bytes:
        return struct.pack("<Q", v)

    def _s(text: str) -> bytes:
        b = text.encode("utf-8")
        return _u64(len(b)) + b

    def _kv_str(key: str, val: str) -> bytes:
        return _s(key) + _u32(8) + _s(val)

    def _kv_u32(key: str, val: int) -> bytes:
        return _s(key) + _u32(4) + _u32(val)

    def _kv_bool(key: str, val: bool) -> bytes:
        return _s(key) + _u32(7) + struct.pack("<B", 1 if val else 0)

    def _kv_str_arr(key: str, items: list[str]) -> bytes:
        return _s(key) + _u32(9) + _u32(8) + _u64(len(items)) + b"".join(_s(x) for x in items)

    def _kv_i32_arr(key: str, items: list[int]) -> bytes:
        return _s(key) + _u32(9) + _u32(5) + _u64(len(items)) + b"".join(struct.pack("<i", x) for x in items)

    from tokenizers import pre_tokenizers

    from gmlx.gen.bias_rules import _GPT2_U2B

    b2u = {v: k for k, v in _GPT2_U2B.items()}

    def _bl(text: str) -> str:
        return "".join(b2u[b] for b in text.encode("utf-8"))

    specials = ["<|endoftext|>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    # Add merges for a whole emoji (U+1F600 = F0 9F 98 80), "Wait", "As", " an", " AI".
    emoji_bytes = "\U0001F600".encode("utf-8")
    eb = [b2u[b] for b in emoji_bytes]
    e01 = eb[0] + eb[1]
    e23 = eb[2] + eb[3]
    e_full = e01 + e23
    sp = b2u[0x20]
    merged = [
        "Wa", "it", "Wait",
        "As", sp + "a", sp + "an", sp + "A", sp + "AI",
        e01, e23, e_full,
    ]
    merges = [
        "W a", "i t", "Wa it",
        "A s", f"{sp} a", f"{sp}a n", f"{sp} A", f"{sp}A I",
        f"{eb[0]} {eb[1]}", f"{eb[2]} {eb[3]}", f"{e01} {e23}",
    ]
    tokens = specials + alphabet + merged
    if extra_vocab > 0:
        tokens.extend(f"tok_{i}" for i in range(extra_vocab))
    ttypes = [3] + [1] * (len(tokens) - 1)
    chat_tmpl = (
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    kvs = [
        _kv_str("general.architecture", "qwen2"),
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_str("tokenizer.ggml.pre", "qwen2"),
        _kv_str_arr("tokenizer.ggml.tokens", tokens),
        _kv_i32_arr("tokenizer.ggml.token_type", ttypes),
        _kv_str_arr("tokenizer.ggml.merges", merges),
        _kv_u32("tokenizer.ggml.eos_token_id", 0),
        _kv_bool("tokenizer.ggml.add_bos_token", False),
        _kv_str("tokenizer.chat_template", chat_tmpl),
    ]
    header = b"GGUF" + _u32(3) + _u64(0) + _u64(len(kvs)) + b"".join(kvs)
    path.write_bytes(header)


def test_offline_gmlx_tokenize_encode_decode_and_preview_rule(tmp_path: Path, capsys):
    gguf = tmp_path / "tiny-tok.gguf"
    _write_header_only_gguf(gguf)

    # Encode text -> JSON
    rc = tokenize_cmd.cmd_tokenize([str(gguf), "Hello, world!", "--json"])
    assert rc == 0
    enc = json.loads(capsys.readouterr().out)
    assert enc["count"] == len(enc["tokens"])
    assert enc["count"] >= 1
    assert enc["vocab_size"] == 1 + 256 + 11

    # Decode ids -> text
    id_str = ",".join(str(t) for t in enc["tokens"])
    rc = tokenize_cmd.cmd_tokenize([str(gguf), "--decode", id_str])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "Hello, world!"

    # Preview symbolic preset `no_emoji` + export static logit bias JSON
    rc = tokenize_cmd.cmd_tokenize([str(gguf), "--preview-rule", "no_emoji", "--json"])
    assert rc == 0
    pvs = json.loads(capsys.readouterr().out)
    assert len(pvs) == 1
    assert pvs[0]["rule"]["preset"] == "no_emoji"
    assert pvs[0]["static_count"] >= 2  # both partial \xf0\x9f and full U+1F600!
    assert pvs[0]["has_utf8_guard"] is True

    rc = tokenize_cmd.cmd_tokenize([
        str(gguf), "--preview-rule", "no_emoji", "--export-logit-bias"
    ])
    assert rc == 0
    exported = json.loads(capsys.readouterr().out)
    emoji_id = str(1 + 256 + 10)  # full emoji token id
    assert emoji_id in exported and exported[emoji_id] < -1e6

    # Preview text_bias (single word + negative byte-suffix phrase + positive phrase)
    rc = tokenize_cmd.cmd_tokenize([
        str(gguf),
        "--text-bias",
        json.dumps({"Wait": -1.5, "As an AI": -100}),
        "--json",
    ])
    assert rc == 0
    tb_pvs = json.loads(capsys.readouterr().out)
    assert len(tb_pvs) == 2
    wait_pv = next(p for p in tb_pvs if p["rule"]["text"] == "Wait")
    phrase_pv = next(p for p in tb_pvs if p["rule"]["text"] == "As an AI")
    assert wait_pv["static_count"] >= 1
    assert phrase_pv["phrase_count"] == 0
    assert phrase_pv["has_completion_guard"] is True
    assert phrase_pv["completion_prefixes"] >= 1

    rc = tokenize_cmd.cmd_tokenize([
        str(gguf),
        "--text-bias",
        json.dumps({"As an AI": 5}),
        "--json",
    ])
    assert rc == 0
    pos_pvs = json.loads(capsys.readouterr().out)
    assert pos_pvs[0]["phrase_count"] >= 1

    # Chat template rendering mode
    rc = tokenize_cmd.cmd_tokenize([str(gguf), "--chat", "Hello", "--json"])
    assert rc == 0
    chat_out = json.loads(capsys.readouterr().out)
    assert "assistant: " in chat_out["rendered"]
    assert yaml.safe_load("ok: true") == {"ok": True}


@f32_exact
def test_calibrate_cvec_kld_and_capture_contrast_rows_end_to_end(tmp_path: Path, monkeypatch):
    """Exercise ``capture_contrast_rows`` and ``calibrate_cvec_kld`` end to end
    on a tiny in-memory model with an output head."""
    from gmlx.tune.cvec_presets import calibrate_cvec_kld, capture_contrast_rows

    vocab = 32
    d = 8
    rng = np.random.default_rng(7)
    embed = mx.array(rng.standard_normal((vocab, d)).astype(np.float32) * 0.25)
    head_w = mx.array(rng.standard_normal((vocab, d)).astype(np.float32) * 0.25)

    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _PassTrunk(4, embed)
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.lm_head.weight = head_w
            self.args = self.model.args

        @property
        def layers(self):
            return self.model.layers

        def __call__(self, inputs, cache=None):
            return self.lm_head(self.model(inputs, cache=cache))

    class _Backend:
        encode_special_tokens = False

        def encode(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(
                ids=[(ord(ch) % (vocab - 2)) + 1 for ch in text]
            )

    class _Tok:
        bos_token_id = None
        add_bos_token = False
        _tokenizer = _Backend()

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(ch) % (vocab - 2)) + 1 for ch in text]

    lm = _TinyLM()
    tok = _Tok()

    # Capture 4 pos / 4 neg prompts via capture_contrast_rows.
    monkeypatch.setattr(
        "gmlx.commands.capture.prompt_ids",
        lambda _m, _p, _c, user, system, _kw: tok.encode((system or "") + user),
    )
    pos_rows, neg_rows = capture_contrast_rows(
        lm,
        tok,
        {},
        pos_prompts=["alpha", "beta", "gamma", "delta"],
        neg_prompts=["alpha", "beta", "gamma", "delta"],
        pos_system="POS ",
        neg_system="NEG ",
    )
    assert pos_rows.shape == (4, 4, d)
    assert neg_rows.shape == (4, 4, d)

    # Save a non-zero control vector and sweep KLD in both add and clamp modes.
    cv_path = tmp_path / "cal.gguf"
    vec = np.zeros(d, dtype=np.float32)
    vec[0] = 1.0
    save_control_vector({1: vec, 2: vec}, str(cv_path), base_arch="qwen3", n_layer=4)

    cal_text = " ".join(["the quick brown fox jumps over the lazy dog"] * 20)
    pts_add = calibrate_cvec_kld(
        lm,
        tok,
        {},
        str(cv_path),
        base_arch="qwen3",
        apply_mode="add",
        text=cal_text,
        strengths=(0.0, 0.5, 2.0),
        n_ctx=16,
        max_chunks=2,
        target_kld=0.05,
    )
    assert len(pts_add) == 3
    assert pts_add[0].mean_kld == pytest.approx(0.0, abs=1e-5)
    assert pts_add[2].mean_kld > pts_add[1].mean_kld > pts_add[0].mean_kld

    pts_clamp = calibrate_cvec_kld(
        lm,
        tok,
        {},
        str(cv_path),
        base_arch="qwen3",
        apply_mode="clamp",
        text=cal_text,
        strengths=(0.0, 1.0),
        n_ctx=16,
        max_chunks=2,
        target_kld=0.05,
    )
    assert len(pts_clamp) == 2
    assert pts_clamp[0].mean_kld == pytest.approx(0.0, abs=1e-5)
    assert pts_clamp[1].mean_kld >= 0.0


@f32_exact
def test_cvec_static_rows_mixed_order_parity_and_scopes(tmp_path: Path):
    """Static and rows modes agree bit-for-bit on non-commuting stacked
    [project, add] vectors; kq_levers.has_lora detects static proj_ops;
    rows_scope propagates modes; row_salt preserves non-additive order;
    request_lora honors explicit mode='add' override; capture cvec_metadata
    records non-default mode."""
    from gmlx.commands.capture import cvec_metadata
    from gmlx.models.kq_levers import has_lora
    from gmlx.serve.lora_request import request_lora

    d = 6
    embed = mx.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0, -2.0, 1.5, 0.5, -1.0, 2.0],
    ], dtype=mx.float32)

    p0 = tmp_path / "v0.gguf"
    p1 = tmp_path / "v1.gguf"
    v0 = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([0.0, 2.0, -1.0, 0.5, 0.0, 0.0], dtype=np.float32)
    save_control_vector({1: v0, 2: v0}, str(p0), base_arch="qwen3", n_layer=3)
    save_control_vector({1: v1, 2: v1}, str(p1), base_arch="qwen3", n_layer=3)
    cv0 = load_control_vector(str(p0), base_arch="qwen3", n_layer=3, n_embd=d)
    cv1 = load_control_vector(str(p1), base_arch="qwen3", n_layer=3, n_embd=d)

    x = mx.array([[1]], dtype=mx.int32)

    # Static mode: [cv0(project, s=1.0), cv1(add, s=0.5)]
    m_static = _PassTrunk(3, embed)
    install_control_vectors(
        m_static,
        [(cv0, 1.0), (cv1, 0.5)],
        base_arch="qwen3",
        mode="static",
        apply_modes=["project", "add"],
    )
    try:
        assert has_lora(m_static) is True
        y_static = np.asarray(m_static(x))
        meta = cvec_metadata(m_static, [(str(p0), 1.0), (str(p1), 0.5)])
        assert meta[0]["mode"] == "project"
        assert "mode" not in meta[1]
    finally:
        remove_control_vectors(m_static)

    # Rows mode via lora_rows.rows_scope(scales, modes=...)
    m_rows = _PassTrunk(3, embed)
    lora_rows.configure("rows", 2)
    try:
        st_rows = install_control_vectors(
            m_rows,
            [(cv0, 1.0), (cv1, 1.0)],
            base_arch="qwen3",
            mode="rows",
            slot_offset=0,
            apply_modes=["add", "add"],
        )
        scope = lora_rows.rows_scope((1.0, 0.5), modes=(1, 0))  # project, add
        with scope(1):
            y_rows = np.asarray(m_rows(x))
        np.testing.assert_allclose(y_rows, y_static, atol=1e-5)

        # row_salt distinguishes non-commuting slot orders for project+add
        # while remaining order-independent for pure add+add.
        id0, id1 = st_rows.identities
        s_pa = lora_rows.row_salt((id0, id1), (1.0, 0.5), modes=(1, 0))
        s_ap = lora_rows.row_salt((id1, id0), (0.5, 1.0), modes=(0, 1))
        assert s_pa != s_ap
        s_aa1 = lora_rows.row_salt((id0, id1), (1.0, 0.5), modes=(0, 0))
        s_aa2 = lora_rows.row_salt((id1, id0), (0.5, 1.0), modes=(0, 0))
        assert s_aa1 == s_aa2
    finally:
        remove_control_vectors(m_rows)
        lora_rows.configure("static")

    # request_lora preserves explicit mode='add' override even when default is clamp.
    from gmlx.config import ControlVectorRef

    spec = SimpleNamespace(
        id="m",
        adapter_list=(),
        adapters=(),
        adapter_slots=(),
        cvec_list=(
            ControlVectorRef(
                path=str(p0), written="v0.gguf", strength=1.0,
                layer_range=None, apply_mode="clamp",
            ),
        ),
        control_vectors=((str(p0), None),),
        cvec_slots=(0,),
    )
    rl = request_lora(
        spec,
        SimpleNamespace(control_vectors=[{"id": "v0.gguf", "strength": 0.5, "mode": "add"}]),
    )
    assert rl.modes == (0,)
    assert rl.modes_row is not None and int(rl.modes_row[0]) == 0


def test_select_layer_band_gap_and_tokenize_cli_edge_cases(tmp_path: Path, capsys):
    """select_layer_band stays strictly contiguous across zero-difference gaps;
    gmlx tokenize loads --chat-template files and rejects invalid flag combos."""
    # Layer 5 has raw_l2 == 0 creating a gap in layers 1..9; layers 6..8 (len 3)
    # have strong separation while layers 2..4 (len 3) or 1..4 (len 4) are noisy.
    # Shorter strong contiguous run (6..8) must win over longer noisy run (1..4).
    raw_stats = [
        (k, 0.0 if k == 5 else (2.0 if k >= 6 else 0.1), 0.5 if k <= 5 else 0.98)
        for k in range(1, 10)
    ]
    selected, _ = select_layer_band(raw_stats, n_layer=10)
    assert selected
    assert 5 not in selected
    assert all(k >= 6 for k in selected)
    # Strictly contiguous.
    assert list(selected) == list(range(selected[0], selected[-1] + 1))

    gguf = tmp_path / "tiny-tok2.gguf"
    _write_header_only_gguf(gguf)

    # --chat-template FILE loads Jinja template from disk.
    tmpl_file = tmp_path / "custom.jinja"
    tmpl_file.write_text(
        "{% for m in messages %}CUSTOM[{{ m.role }}]={{ m.content }}|{% endfor %}GEN:",
        encoding="utf-8",
    )
    rc = tokenize_cmd.cmd_tokenize([
        str(gguf), "--chat", "--chat-template", str(tmpl_file), "Hi", "--json"
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rendered"] == "CUSTOM[user]=Hi|GEN:"

    # --export-logit-bias without preview rule exits 2 cleanly.
    rc = tokenize_cmd.cmd_tokenize([str(gguf), "--export-logit-bias", "Hi"])
    assert rc == 2
    assert "requires" in capsys.readouterr().err

    # Out-of-range --decode id exits 2 cleanly (no raw traceback).
    rc = tokenize_cmd.cmd_tokenize([str(gguf), "--decode", "999999"])
    assert rc == 2
    assert "out of range" in capsys.readouterr().err

    # Overlapping text_bias rules sum in --export-logit-bias (matching runtime).
    rc = tokenize_cmd.cmd_tokenize([
        str(gguf),
        "--preview-rule", json.dumps({"text": "Wait", "bias": -1.5}),
        "--preview-rule", json.dumps({"text": "Wait", "bias": -2.0}),
        "--export-logit-bias",
    ])
    assert rc == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported
    assert all(val == pytest.approx(-3.5) for val in exported.values())

    # Realistic vocab (> 2048 scan_gguf default array_limit) succeeds cleanly!
    big_gguf = tmp_path / "big-vocab.gguf"
    _write_header_only_gguf(big_gguf, extra_vocab=2500)
    rc = tokenize_cmd.cmd_tokenize([str(big_gguf), "Hello", "--json"])
    assert rc == 0
    big_out = json.loads(capsys.readouterr().out)
    assert big_out["vocab_size"] > 2500
    assert big_out["count"] >= 1

    # --export-logit-bias warns on stderr when dropping phrases, scopes, or guards.
    rc = tokenize_cmd.cmd_tokenize([
        str(big_gguf),
        "--preview-rule", "no_emoji:answer",
        "--text-bias", json.dumps({"As an AI": -100}),
        "--export-logit-bias",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert isinstance(json.loads(captured.out), dict)
    assert "multi-token phrase" in captured.err
    assert "scope (answer)" in captured.err
    assert "UTF-8" in captured.err


@f32_exact
def test_calibrate_nested_vlm_root_clamp_polarity_and_stepdown(tmp_path: Path):
    """Covers Review 3 findings 2, 3, and 4:
    - calibrate_cvec_kld unwraps nested TextOnlyModel -> LanguageModel -> VLM.language_model;
    - default_strength_grid('clamp') sweeps negative strengths (steering toward pos);
    - auto-grid steps down when weakest point exceeds target_kld, and never recommends a failing point."""
    from gmlx.models.vlm_text_only import LanguageModel, TextOnlyModel
    from gmlx.tune.cvec_presets import calibrate_cvec_kld, default_strength_grid

    assert all(s < 0 for s in default_strength_grid("clamp"))
    assert all(s > 0 for s in default_strength_grid("add"))
    assert all(s > 0 for s in default_strength_grid("project"))

    vocab, d = 32, 8
    rng = np.random.default_rng(19)
    embed = mx.array(rng.standard_normal((vocab, d)).astype(np.float32) * 0.5)
    head_w = mx.array(rng.standard_normal((vocab, d)).astype(np.float32) * 1.5)

    class _InnerLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _PassTrunk(4, embed)
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.lm_head.weight = head_w
            self.args = self.model.args

        @property
        def layers(self):
            return self.model.layers

        def __call__(self, inputs, cache=None):
            return self.lm_head(self.model(inputs, cache=cache))

    class _OuterVLM(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.language_model = inner
            self.args = inner.args

    class _Backend:
        encode_special_tokens = False

        def encode(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(ids=[(ord(ch) % (vocab - 2)) + 1 for ch in text])

    class _Tok:
        bos_token_id = None
        add_bos_token = False
        _tokenizer = _Backend()

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(ch) % (vocab - 2)) + 1 for ch in text]

    # Nest 3 levels deep (exact shape capture.load produces for Qwen3.5 / MiniCPM-V).
    inner = _InnerLM()
    wrapped = TextOnlyModel(_OuterVLM(inner), config={"num_hidden_layers": 4, "hidden_size": d})
    assert isinstance(wrapped.language_model, LanguageModel)

    cv_path = tmp_path / "nested.gguf"
    vec = np.zeros(d, dtype=np.float32)
    vec[0] = 1.0
    save_control_vector({1: vec, 2: vec}, str(cv_path), base_arch="qwen35", n_layer=4)

    cal_text = " ".join(["the quick brown fox jumps over the lazy dog"] * 20)
    # Clamp auto-grid sweeps negative strengths and succeeds on nested VLM wrapper.
    pts_clamp = calibrate_cvec_kld(
        wrapped,
        _Tok(),
        {},
        str(cv_path),
        base_arch="qwen35",
        apply_mode="clamp",
        text=cal_text,
        n_ctx=16,
        max_chunks=2,
        target_kld=0.01,
    )
    assert pts_clamp
    assert all(p.strength < 0.0 for p in pts_clamp)
    # Sorted ascending by abs(strength).
    assert [abs(p.strength) for p in pts_clamp] == sorted(abs(p.strength) for p in pts_clamp)

    # Very tight target forces step-down halving below 0.5 (adds 0.25, 0.125, 0.0625)
    # and returns None from pick_recommended_strength if none passes.
    pts_tight = calibrate_cvec_kld(
        wrapped,
        _Tok(),
        {},
        str(cv_path),
        base_arch="qwen35",
        apply_mode="add",
        text=cal_text,
        strengths=(),  # empty tuple falls back to default auto grid
        n_ctx=16,
        max_chunks=2,
        target_kld=1e-9,
    )
    assert any(p.strength < 0.5 for p in pts_tight)
    assert pick_recommended_strength(pts_tight, target_kld=1e-9) is None


@f32_exact
def test_server_cvec_default_apply_mode_installed_and_overridable(tmp_path: Path, monkeypatch):
    """Server _fill_adapters and _apply_gguf_cvec preserve configured apply_mode
    on CvecState and CvecIdentity when unambiguous, while letting conflicting
    sibling ids share one slot cleanly."""
    from gmlx.serve.bridge_vlm import _apply_gguf_cvec

    base = tmp_path / "base.gguf"
    base.write_bytes(b"GGUF")
    cv = tmp_path / "dir.gguf"
    save_control_vector({1: np.ones(4, dtype=np.float32)}, str(cv), base_arch="qwen3", n_layer=3)
    monkeypatch.setattr("gmlx.load.discovery.header_meta", lambda _p: {"arch": "qwen3"})

    cfg_single = build_config({
        "models": {
            "m-clamp": {
                "path": str(base),
                "control_vectors": [{"path": str(cv), "strength": 1.0, "mode": "clamp"}],
            }
        }
    })
    rm = resolve_model("m-clamp", cfg_single)
    _fill_adapters(rm, {"m-clamp": rm})
    assert rm.effective_control_vector_modes() == ("clamp",)

    # Changing a model's default mode (or introducing a conflicting sibling)
    # changes load_signature so /v1/reload forks a copy with the right CvecState.
    cfg_reloaded = build_config({
        "models": {
            "m-clamp": {
                "path": str(base),
                "control_vectors": [{"path": str(cv), "strength": 1.0, "mode": "clamp"}],
            },
            "m-add": {
                "path": str(base),
                "control_vectors": [{"path": str(cv), "strength": 1.0, "mode": "add"}],
            },
        }
    })
    rm_c2 = resolve_model("m-clamp", cfg_reloaded)
    rm_a2 = resolve_model("m-add", cfg_reloaded)
    sibs = {"m-clamp": rm_c2, "m-add": rm_a2}
    _fill_adapters(rm_c2, sibs)
    _fill_adapters(rm_a2, sibs)
    assert rm_c2.effective_control_vector_modes() == ("add",)
    assert rm_c2.load_signature() == rm_a2.load_signature()
    assert rm_c2.load_signature() != rm.load_signature()

    embed = mx.ones((4, 4), dtype=mx.float32)
    m = _PassModel(_PassTrunk(3, embed))
    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        lora_rows.configure("rows", 1)
        ids = _apply_gguf_cvec(
            m, {}, rm.effective_control_vectors(),
            base_gguf_path=str(base),
            apply_modes=rm.effective_control_vector_modes(),
        )
        st = cvec_state(m)
        assert st is not None
        assert st.apply_modes == ("clamp",)
        assert ids[0].apply_mode == "clamp"
        # Explicit request override to "add" on a "clamp"-default slot populates modes_row=[0].
        rl = request_lora(
            rm, SimpleNamespace(control_vectors=[{"id": "dir.gguf", "strength": 1.0, "mode": "add"}])
        )
        assert rl.modes == (0,)
        assert rl.modes_row is not None and int(rl.modes_row[0]) == 0
        remove_control_vectors(m)
    finally:
        lora_rows.configure(prev_mode, prev_slots)


def test_cvec_recipe_preflight_same_file_and_streaming_teardown(tmp_path: Path, monkeypatch, capsys):
    """gmlx cvec preset/auto refuses overwriting input files, runs memory
    preflight and config placement overlay, and always releases streaming
    installs in finally even when capture fails."""
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    out_path = tmp_path / "out.gguf"

    # Overwriting model file refused before any load.
    rc = cvec_cmd.main(["preset", "concise", str(gguf), "--out", str(gguf)])
    assert rc == 2
    assert "cannot overwrite" in capsys.readouterr().err

    # Missing --text with existing --out returns exit 2 cleanly (no FileNotFoundError).
    from gmlx.commands import capture as cap_cmd

    monkeypatch.setattr(cap_cmd, "gguf_facts", lambda _p: {"arch": "qwen3", "n_layer": 4})
    out_path.write_bytes(b"existing")
    rc_missing = cvec_cmd.main([
        "preset", "concise", str(gguf), "--text", str(tmp_path / "nope.txt"),
        "--out", str(out_path),
    ])
    assert rc_missing == 2
    assert "cannot read --text" in capsys.readouterr().err
    out_path.unlink()

    # Preflight hooks + config stream placement + no_speculative + finally teardown on error.
    calls: list[str] = []
    from gmlx.commands import cli as cli_mod
    from gmlx.commands import tool_preflight
    from gmlx.memory import ceiling as ceiling_mod
    from gmlx.stream import budget as budget_mod
    from gmlx.stream import installs as installs_mod
    from gmlx.stream import pagecache as pagecache_mod

    fake_rm = SimpleNamespace(
        path=str(gguf),
        sampling={},
        chat_template_kwargs={},
        load={},
        system=None,
        chat_template="TMPL",
        thinking=None,
        reasoning_effort=None,
        mmproj=None,
        adapter_list=(),
        cvec_list=(),
        draft_gguf=None,
        typical_accept=None,
        asr=None,
        no_asr=False,
        rope_scaling=None,
        speculative=False,
        speculative_auto=False,
        stream="experts",
        prefill_feeder=False,
        tables=None,
    )
    monkeypatch.setattr(cvec_cmd, "_resolve_recipe_model", lambda _raw, _cfg: (str(gguf), fake_rm))
    monkeypatch.setattr(cli_mod, "_decide_table_cap", lambda ns: calls.append(f"table_cap:{ns.stream_experts}:{ns.no_speculative}"))
    monkeypatch.setattr(cli_mod, "preload_wire_check", lambda ns, depth: calls.append(f"wire:{depth}:{ns.chat_template}:{ns.prefill_feeder}"))
    monkeypatch.setattr(tool_preflight, "check_or_exit", lambda p, ctx_tokens, streaming: calls.append(f"check:{streaming}"))
    monkeypatch.setattr(cli_mod, "_ensure_stream_cb_caps", lambda ns: calls.append("cb_caps"))
    monkeypatch.setattr(
        ceiling_mod,
        "apply_local_cache_limit",
        lambda *a, **kw: (print("[cache] noisy stdout"), calls.append("cache_limit")),
    )
    monkeypatch.setattr(cap_cmd, "install_render_fixes", lambda: None)

    sentinel_model = object()
    monkeypatch.setattr(cap_cmd, "load", lambda ns: (sentinel_model, SimpleNamespace(), {}))
    monkeypatch.setattr(
        "gmlx.tune.cvec_presets.capture_contrast_rows",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(installs_mod, "release", lambda m: calls.append(f"release:{m is sentinel_model}"))
    monkeypatch.setattr(pagecache_mod, "release_streaming_for", lambda p: calls.append(f"pagecache:{p == str(gguf)}"))
    monkeypatch.setattr(budget_mod, "set_wire_room_depth", lambda d: calls.append(f"wire_depth:{d}"))

    rc2 = cvec_cmd.main([
        "preset", "concise", "my-model", "--out", str(out_path),
        "--limit", "2", "--json", "--verbose",
    ])
    assert rc2 == 1
    io_cap = capsys.readouterr()
    assert io_cap.out == ""  # --json stdout stayed clean even with verbose cache message
    assert "[cache] noisy stdout" in io_cap.err
    assert "table_cap:True:True" in calls
    assert any(c.startswith("wire:") and ":TMPL:False" in c for c in calls)
    assert "check:True" in calls
    assert "cb_caps" in calls
    assert "wire_depth:None" in calls
    assert "release:True" in calls
    assert "pagecache:True" in calls


def test_fisher_uncapped_monotonic_and_trimmed_kld_resists_outliers():
    """_fisher_d stays uncapped past 20, returns math.inf on zero variance
    without collapsing finite layers in score_layer_stats, and
    pick_recommended_strength uses trimmed_kld when present so sparse outlier
    spikes do not force calibration to fail."""
    import math

    from gmlx.tune.cvec_presets import _fisher_d, _trimmed_mean, score_layer_stats

    rng = np.random.default_rng(7)
    noise = rng.standard_normal(40)
    d_mod = _fisher_d(noise + 25.0, noise)
    d_hi = _fisher_d(noise + 80.0, noise)
    assert d_hi > d_mod > 20.0

    # Zero-variance perfect separation ranks monotonically above finite layers
    # while keeping finite layers discriminated in score_layer_stats.
    d_inf = _fisher_d(np.ones(10), np.zeros(10))
    assert math.isinf(d_inf) and d_inf > d_hi

    scored = score_layer_stats([
        (1, 1.0, 1.0, 0.0),
        (2, 1.0, 1.0, 25.0),
        (3, 1.0, 1.0, 80.0),
        (4, 1.0, 1.0, d_inf),
    ])
    by_layer = {row[0]: row[4] for row in scored}
    assert by_layer[4] == pytest.approx(by_layer[3])
    assert by_layer[3] > by_layer[2] > by_layer[1]

    # 10% two-sided trimmed mean drops 10/381 massive spikes while refusing
    # non-finite NaN/Inf overflow rather than masking it in the trimmed tail.
    vals = np.full(381, 0.002, dtype=np.float64)
    vals[:10] = 4.0
    assert vals.mean() > 0.1
    assert _trimmed_mean(vals, frac=0.10) == pytest.approx(0.002, abs=1e-9)
    vals_nan = vals.copy()
    vals_nan[0] = math.nan
    assert math.isnan(_trimmed_mean(vals_nan, frac=0.10))

    pts = [
        CalibrationPoint(0.5, 0.12, 0.02, 0.97, True, trimmed_kld=0.003),
        CalibrationPoint(1.0, 0.18, 0.03, 0.95, True, trimmed_kld=0.008),
        CalibrationPoint(1.5, 0.25, 0.04, 0.85, False, trimmed_kld=0.03),
        CalibrationPoint(2.0, math.nan, 0.0, 0.5, False, trimmed_kld=math.nan),
    ]
    assert pick_recommended_strength(pts, target_kld=0.01) == 1.0
    # When trimmed_kld is omitted, falls back to mean_kld.
    legacy = [CalibrationPoint(0.5, 0.05, 0.01, 0.9, False)]
    assert pick_recommended_strength(legacy, target_kld=0.01) is None


def test_cvec_nonfinite_summary_and_stderr(tmp_path: Path, monkeypatch, capsys):
    """Non-JSON lowest-drift summary ignores leading NaN points (and prints a
    distinct message when all points are non-finite), and calibrate_cvec_kld
    reports stderr=math.nan on non-finite KLD rows."""
    import math

    from gmlx.commands import capture as cap_cmd
    from gmlx.commands import cli as cli_mod
    from gmlx.commands import tool_preflight
    from gmlx.gen import kld as kld_mod
    from gmlx.memory import ceiling as ceiling_mod
    from gmlx.stream import budget as budget_mod
    from gmlx.stream import installs as installs_mod
    from gmlx.stream import pagecache as pagecache_mod
    from gmlx.tune import cvec_presets as cp_mod

    # 1. calibrate_cvec_kld reports stderr=math.nan when KLD rows contain NaN.
    vocab, d = 16, 4
    embed = mx.zeros((vocab, d), dtype=mx.float32)

    class _SimpleLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _PassTrunk(3, embed)
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.args = self.model.args

        @property
        def layers(self):
            return self.model.layers

        def __call__(self, inputs, cache=None):
            return self.lm_head(self.model(inputs, cache=cache))

    class _Backend:
        encode_special_tokens = False

        def encode(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(ids=[(ord(ch) % (vocab - 2)) + 1 for ch in text])

    class _Tok:
        bos_token_id = None
        add_bos_token = False
        _tokenizer = _Backend()

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(ch) % (vocab - 2)) + 1 for ch in text]

    cv_path = tmp_path / "nan.gguf"
    vec = np.zeros(d, dtype=np.float32)
    vec[0] = 1.0
    save_control_vector({1: vec}, str(cv_path), base_arch="llama", n_layer=3)

    monkeypatch.setattr(
        kld_mod,
        "kld_rows",
        lambda z, _ref: (
            np.array([math.nan] + [0.01] * (len(z) - 1), dtype=np.float64),
            np.ones(len(z), dtype=bool),
        ),
    )
    pts_nan = cp_mod.calibrate_cvec_kld(
        _SimpleLM(),
        _Tok(),
        {},
        str(cv_path),
        base_arch="llama",
        strengths=(0.5,),
        text=" ".join(["hello world foo bar"] * 20),
        n_ctx=16,
        max_chunks=2,
        target_kld=0.01,
    )
    assert len(pts_nan) == 1
    assert math.isnan(pts_nan[0].trimmed_kld)
    assert math.isnan(pts_nan[0].stderr)
    assert pts_nan[0].within_target is False

    # 2. cvec CLI non-JSON summary skips leading NaN and picks lowest finite point.
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    out_path = tmp_path / "out.gguf"
    monkeypatch.setattr(cvec_cmd, "_resolve_recipe_model", lambda _raw, _cfg: (str(gguf), None))
    monkeypatch.setattr(cli_mod, "_decide_table_cap", lambda _ns: None)
    monkeypatch.setattr(cli_mod, "preload_wire_check", lambda _ns, depth: None)
    monkeypatch.setattr(tool_preflight, "check_or_exit", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_ensure_stream_cb_caps", lambda _ns: None)
    monkeypatch.setattr(ceiling_mod, "apply_local_cache_limit", lambda *_a, **_kw: None)
    monkeypatch.setattr(cap_cmd, "install_render_fixes", lambda: None)
    monkeypatch.setattr(
        cap_cmd,
        "gguf_facts",
        lambda _p: {"arch": "llama", "n_layer": 4, "n_embd": 4},
    )
    monkeypatch.setattr(cap_cmd, "load", lambda _ns: (object(), SimpleNamespace(tokenizer=_Tok()), {}))
    monkeypatch.setattr(installs_mod, "release", lambda _m: None)
    monkeypatch.setattr(pagecache_mod, "release_streaming_for", lambda _p: None)
    monkeypatch.setattr(budget_mod, "set_wire_room_depth", lambda _d: None)
    monkeypatch.setattr(cvec_cmd, "save_control_vector", lambda *_a, **_kw: 1)
    monkeypatch.setattr(
        cp_mod,
        "capture_contrast_rows",
        lambda *_a, **_kw: (
            np.ones((4, 2, 4), dtype=np.float32),
            np.zeros((4, 2, 4), dtype=np.float32),
        ),
    )

    monkeypatch.setattr(
        cp_mod,
        "calibrate_cvec_kld",
        lambda *_a, **_kw: [
            CalibrationPoint(0.25, math.nan, math.nan, 0.0, False, trimmed_kld=math.nan),
            CalibrationPoint(0.5, 0.08, 0.01, 0.9, False, trimmed_kld=0.04),
        ],
    )
    rc1 = cvec_cmd.main(["preset", "concise", str(gguf), "--out", str(out_path)])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "lowest drift: 0.5 at trim_kld=0.04000, mean_kld=0.08000" in out1

    monkeypatch.setattr(
        cp_mod,
        "calibrate_cvec_kld",
        lambda *_a, **_kw: [
            CalibrationPoint(0.25, math.nan, math.nan, 0.0, False, trimmed_kld=math.nan),
        ],
    )
    rc2 = cvec_cmd.main(["preset", "concise", str(gguf), "--out", str(out_path)])
    assert rc2 == 0
    assert "no tested strength produced finite KLD drift" in capsys.readouterr().out


