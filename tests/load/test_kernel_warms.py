"""The load-time kernel warms: every loader (text, vision, MTP target)
builds the kernels of its model's family once after the install, at the
model's activation dtype, before the first request. DeepSeek-V4 warms its
dsa indexer pipelines, Hy4 and Hy4-flash their router rows kernels and
their row kernels (key row, query rows, indexer query) at each decode
width; DeepSeek-V4.1, whose kernels are other variants, warms none."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import gmlx.load.loader as loader
from gmlx.load.dtypes import activation_dtype

gguf = pytest.importorskip("gguf")

# GGUF arch and mmproj projector of each text model type.
_ARCH = {"hy_v4_flash": ("hy_v4_flash", "hy_v4_flash"),
         "hy_v4": ("hy_v4", "hy_v4_vl"),
         "deepseek_v4": ("deepseek4", "deepseek4v"),
         "deepseek_v41": ("deepseek41", "deepseek41v")}


class _Stop(Exception):
    """Raised at a warm, or at the tokenizer for a load with none."""


def _ggufs(tmp_path, text_type):
    """A text GGUF of ``text_type``'s arch and an mmproj for it, one tensor
    each: the loads below stand in for the config synthesis and the model
    build."""
    arch, proj = _ARCH[text_type]
    f32 = gguf.GGMLQuantizationType.F32
    text = str(tmp_path / f"{arch}.gguf")
    mmproj = str(tmp_path / "mmproj.gguf")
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


def _spy_warms(monkeypatch):
    """Each warm recorded, then the load stopped there."""
    from gmlx.models.deepseek_v4 import model as dsv4
    from gmlx.models.hy_v4_flash import row_kernels

    warmed = []

    def router(model, dtype):
        warmed.append(("router", model, dtype))
        return 0

    def rows(model, dtype):
        warmed.append(("rows", model, dtype))
        raise _Stop

    def dsa():
        warmed.append(("dsa", None, None))
        raise _Stop

    monkeypatch.setattr(row_kernels, "warm_router_rows", router)
    monkeypatch.setattr(row_kernels, "warm_row_kernels", rows)
    monkeypatch.setattr(dsv4, "warm_kernel_pipelines", dsa)
    return warmed


@pytest.mark.parametrize("via,text_type,model_type,warm", [
    ("load_model", "hy_v4_flash", "hy_v4_flash", "router"),
    ("load_model", "hy_v4", "hy_v4", "router"),
    ("load_model", "deepseek_v4", "deepseek_v4", "dsa"),
    ("load_model", "deepseek_v41", "deepseek_v41", None),
    ("load_vlm_model", "hy_v4_flash", "hy_v4_flash_vl", "router"),
    ("load_vlm_model", "hy_v4", "hy_v4_vl", "router"),
    ("load_vlm_model", "deepseek_v4", "deepseek_v4_vl", "dsa"),
    ("load_vlm_model", "deepseek_v41", "deepseek_v41_vl", None),
    ("load_mtp_model", "hy_v4_flash", "hy_v4_flash", "router"),
    ("load_mtp_model", "hy_v4", "hy_v4", "router"),
    ("load_mtp_model", "deepseek_v4", "deepseek_v4", "dsa"),
])
def test_a_load_warms_the_kernels_of_the_model_it_built(
        tmp_path, monkeypatch, via, text_type, model_type, warm):
    import gmlx.load.vlm as vlm
    import gmlx.spec.mtp_load as mtp_load

    shell = nn.Module()
    # The MTP target and the VLM hold the text model as language_model.
    shell.language_model = nn.Module()
    warmed = _spy_warms(monkeypatch)

    def stop(*_a, **_k):
        raise _Stop

    class _Tokenizer:
        pass

    def built(cfg, **_k):
        return shell, dict(cfg)

    text, mmproj = _ggufs(tmp_path, text_type)
    monkeypatch.setattr("gmlx.load.config_synth.synthesize_config",
                        lambda *a, **k: {"model_type": model_type})
    monkeypatch.setattr(loader, "build_model", built)
    monkeypatch.setattr(mtp_load, "build_model", built)
    monkeypatch.setattr(vlm, "build_vlm_model", built)
    monkeypatch.setattr(vlm, "synthesize_vlm_config", lambda *a, **k: {
        "model_type": model_type, "text_config": {}})
    # The MTP target's drafter is a companion GGUF, built here as an empty
    # module; that load warms after its tokenizer, the others before it.
    monkeypatch.setattr(mtp_load, "_resolve_companion_drafter",
                        lambda *a, **k: str(tmp_path / "drafter.gguf"))
    monkeypatch.setattr(mtp_load, "_load_assistant_drafter",
                        lambda *a, **k: nn.Module())
    monkeypatch.setattr(mtp_load, "_arm_spec_target", lambda *a, **k: None)
    monkeypatch.setattr("gmlx._vendor.mlx_lm.tokenizer_utils.TokenizerWrapper",
                        lambda raw, **_k: raw)
    monkeypatch.setattr(
        "gmlx.load.tokenizer.load_tokenizer_from_gguf",
        (lambda *a, **k: _Tokenizer()) if via == "load_mtp_model" else stop)
    with pytest.raises(_Stop):
        if via == "load_model":
            loader.load_model(text)
        elif via == "load_mtp_model":
            mtp_load.load_mtp_model(text)
        else:
            vlm.load_vlm_model(text, mmproj)
    if warm is None:
        assert warmed == []
        return
    assert [w[0] for w in warmed] == (
        ["router", "rows"] if warm == "router" else [warm])
    for kind, model, dtype in warmed:
        if kind != "dsa":
            assert model is shell and dtype == activation_dtype(model_type)


@pytest.mark.parametrize("model_type", [
    "deepseek_v41", "deepseek_v41_vl", "qwen3", "gemma4", None])
def test_types_without_a_warm_build_none(monkeypatch, model_type):
    warmed = _spy_warms(monkeypatch)
    assert loader.warm_family_kernels(nn.Module(), model_type,
                                      mx.bfloat16, print) == 0
    assert warmed == []


def test_the_warm_logs_what_it_built(monkeypatch):
    from gmlx.models.hy_v4_flash import row_kernels

    monkeypatch.setattr(row_kernels, "warm_router_rows", lambda m, d: 9)
    monkeypatch.setattr(row_kernels, "warm_row_kernels", lambda m, d: 5)
    lines = []
    assert loader.warm_family_kernels(nn.Module(), "hy_v4_flash",
                                      mx.bfloat16, lines.append) == 14
    assert len(lines) == 1 and lines[0].startswith(
        "[warm] 14 router rows and row kernels compiled")
