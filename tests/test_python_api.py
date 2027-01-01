"""CPU unit tests for the top-level gmlx Python API helpers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def test_resolve_model_local_file_and_pathlike(tmp_path: Path):
    import gmlx

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    assert gmlx.resolve_model(str(gguf)) == os.path.abspath(gguf)
    assert gmlx.resolve_model(gguf) == os.path.abspath(gguf)


def test_resolve_model_missing_path_raises(tmp_path: Path):
    import gmlx

    missing = tmp_path / "nope.gguf"
    with pytest.raises(FileNotFoundError, match="model not found"):
        gmlx.resolve_model(missing)


def test_resolve_model_config_alias(tmp_path: Path):
    import gmlx

    gguf = tmp_path / "alias.gguf"
    gguf.write_bytes(b"GGUF")

    class _RM:
        path = str(gguf)

    class _Cfg:
        models: dict = {}
        aliases: dict = {}

    with (
        patch("gmlx.config.load_cli_config", return_value=(_Cfg(), "gmlx.yaml")),
        patch("gmlx.load.discovery.merge_discovered"),
        patch("gmlx.load.discovery.fill_families"),
        patch("gmlx.config.resolve_cli_model", return_value=_RM()),
    ):
        assert gmlx.resolve_model("my-alias") == os.path.abspath(gguf)


def test_resolve_model_unknown_bare_id_raises():
    import gmlx

    with patch("gmlx.config.load_cli_config", return_value=(None, None)):
        with pytest.raises(FileNotFoundError, match="model not found"):
            gmlx.resolve_model("no-such-model-id")


def test_resolve_model_arg_uses_discovered_models(tmp_path: Path):
    from gmlx.tune.lora import resolve_model_arg

    gguf = tmp_path / "disc.gguf"
    gguf.write_bytes(b"GGUF")

    class _RM:
        path = str(gguf)

    class _Cfg:
        models: dict = {}
        aliases: dict = {}

    with (
        patch("gmlx.config.load_cli_config", return_value=(_Cfg(), "gmlx.yaml")),
        patch("gmlx.load.discovery.merge_discovered") as mock_merge,
        patch("gmlx.load.discovery.fill_families") as mock_fill,
        patch("gmlx.config.resolve_cli_model", return_value=_RM()),
    ):
        path, note, err = resolve_model_arg("disc-model@fast")
    assert path == str(gguf)
    assert err is None
    assert note and "disc-model@fast" in note
    mock_merge.assert_called_once()
    mock_fill.assert_called_once()


def test_validate_returns_verdict_dict_and_accepts_path(tmp_path: Path):
    import gmlx
    from gmlx.load.remote import RemoteError

    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not-a-gguf")
    with pytest.raises(RemoteError):
        gmlx.validate(bad)


def test_validate_expands_tilde_local_path(tmp_path: Path, monkeypatch):
    import gmlx
    from gmlx.load.remote import RemoteError

    monkeypatch.setenv("HOME", str(tmp_path))
    bad = tmp_path / "tilde_bad.gguf"
    bad.write_bytes(b"not-a-gguf")
    with pytest.raises(RemoteError, match="cannot read ~/tilde_bad.gguf"):
        gmlx.validate("~/tilde_bad.gguf")


def test_kld_empty_texts_raises():
    import gmlx
    from gmlx.commands.kld import Refusal

    with pytest.raises(Refusal, match="at least one text path"):
        gmlx.kld("model.gguf", [])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adapters": [""]},
        {"adapters": ["a.gguf:nan"]},
        {"adapters": ["a.gguf:inf"]},
        {"adapters": ["a.gguf:1_0"]},
        {"control_vector_layer_range": (1,)},
        {"control_vector_layer_range": (1, 2, 3)},
        {"control_vector_layer_range": "1,2"},
        {"ctx": "bad"},
    ],
)
def test_kld_invalid_inputs_raise_refusal_not_system_exit(tmp_path: Path, kwargs: dict):
    import gmlx
    from gmlx.commands.kld import Refusal

    txt = tmp_path / "prose.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(Refusal):
        gmlx.kld("model.gguf", txt, **kwargs)


def test_kld_accepts_single_adapter_and_cvec_strings_and_paths(tmp_path: Path):
    import gmlx

    txt = tmp_path / "prose.txt"
    txt.write_text("hello", encoding="utf-8")
    captured: dict = {}

    def _fake_run(args, emit, log):
        captured["adapter"] = args.adapter
        captured["control_vector"] = args.control_vector
        return [{"event": "result", "mean_kld": 0.0, "same_top_p": 1.0}]

    with patch("gmlx.commands.kld.run", side_effect=_fake_run):
        gmlx.kld("m.gguf", txt, adapters="stage1.gguf", control_vectors=Path("cv.gguf"))
    assert captured["adapter"] == [("stage1.gguf", 1.0)]
    assert captured["control_vector"] == [("cv.gguf", 1.0)]


def test_kld_builds_argv_and_calls_run(tmp_path: Path):
    import gmlx

    txt = tmp_path / "prose.txt"
    txt.write_text("hello", encoding="utf-8")
    captured: dict = {}

    def _fake_run(args, emit, log):
        captured["model"] = args.model
        captured["text"] = args.text
        captured["adapter"] = args.adapter
        captured["control_vector"] = args.control_vector
        captured["ctx"] = args.ctx
        captured["chunks"] = args.chunks
        return [{"event": "result", "mean_kld": 0.01, "same_top_p": 0.99}]

    with patch("gmlx.commands.kld.run", side_effect=_fake_run):
        rows = gmlx.kld(
            Path("-dash-model.gguf"),
            txt,
            adapters=["a.gguf:0.5", Path("b.gguf")],
            control_vectors=["v.gguf:0.25"],
            control_vector_layer_range=(2, 4),
            control_vector_mode="add",
            ctx=256,
            chunks=4,
        )
    assert rows == [{"event": "result", "mean_kld": 0.01, "same_top_p": 0.99}]
    assert captured["model"] == "-dash-model.gguf"
    assert captured["text"] == [str(txt)]
    assert captured["adapter"] == [("a.gguf", 0.5), ("b.gguf", 1.0)]
    assert captured["control_vector"] == [("v.gguf", 0.25)]
    assert captured["ctx"] == 256
    assert captured["chunks"] == 4


def test_train_lora_preload_guards_and_pathlike(tmp_path: Path):
    import gmlx
    from gmlx.commands.train import TrainRefused

    missing_dir = tmp_path / "missing-data"
    with pytest.raises(TrainRefused, match="no such directory"):
        gmlx.train_lora(tmp_path / "m.gguf", missing_dir, tmp_path / "out.gguf")

    empty_dir = tmp_path / "empty-data"
    empty_dir.mkdir()
    with pytest.raises(TrainRefused, match="no train.jsonl"):
        gmlx.train_lora(tmp_path / "m.gguf", empty_dir, tmp_path / "out.gguf")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"text": "hi"}\n', encoding="utf-8")
    out_dir = tmp_path / "as-dir"
    out_dir.mkdir()
    with pytest.raises(TrainRefused, match="not writable"):
        gmlx.train_lora(tmp_path / "m.gguf", data_dir, out_dir)


@pytest.mark.parametrize(
    "kwargs,pattern",
    [
        ({"rank": 0}, "--rank"),
        ({"rank": -4}, "--rank"),
        ({"scale": 0.0}, "--scale"),
        ({"scale": float("nan")}, "--scale"),
        ({"num_layers": -1}, "--num-layers"),
        ({"val_batches": -2}, "--val-batches"),
        ({"steps_per_report": 0}, "--steps-per-report"),
        ({"steps_per_eval": 0}, "--steps-per-eval"),
    ],
)
def test_train_lora_validates_knobs_before_load(tmp_path: Path, kwargs: dict, pattern: str):
    import gmlx
    from gmlx.commands.train import TrainRefused

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"text": "hi"}\n', encoding="utf-8")
    with pytest.raises(TrainRefused, match=pattern):
        gmlx.train_lora(
            tmp_path / "m.gguf", data_dir, tmp_path / "out.gguf", iters=1, **kwargs
        )


def test_top_level_exports_lazy_without_mlx():
    import gmlx

    for name in (
        "resolve_model",
        "validate",
        "kld",
        "train_lora",
        "train_rl",
        "RLConfig",
        "eval_rl_model",
    ):
        assert name in gmlx.__all__

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, gmlx; "
                "_ = gmlx.resolve_model, gmlx.validate; "
                "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
