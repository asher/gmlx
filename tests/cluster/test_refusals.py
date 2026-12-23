"""The exact texts of a split a model's settings rule out: under
``cluster: always`` a ClusterRefusal that names the setting and says to
remove it or set ``cluster: auto``; under ``auto`` one line, once, and the
model loads as it does without a cluster. A split's load refuses every
shape but the plain text model."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from gmlx.cluster.errors import ClusterRefusal
from gmlx.cluster.pairing import ClusterHome
from gmlx.cluster.prepare import Splits
from gmlx.config import ClusterCfg, ModelClusterCfg
from split_macs import Spec

PATH = "/models/big.gguf"

# Each setting a split leaves out, and the words that name it.
KEPT = [
    (dict(stream="experts"), None, "stream: experts"),
    (dict(stream="cpu"), None, "stream: cpu"),
    (dict(speculative=True), None, "speculative: true"),
    (dict(adapters=("/a/lora.gguf",)), None, "adapters"),
    ({}, {"KV_BITS": "8"}, "kv_bits"),
    ({}, {"KV_QUANT_SCHEME": "kvarn"}, "kv_quant_scheme"),
    (dict(asr="/a/asr.gguf"), None, "asr"),
    (dict(mmproj="/a/mmproj.gguf"), None, "mmproj"),
]


@pytest.fixture
def splits(tmp_path):
    return Splits(ClusterHome(tmp_path / "home"), ClusterCfg(name="alpha"), name="alpha")


@pytest.mark.parametrize("fields,env,named", KEPT, ids=[k[2] for k in KEPT])
def test_always_refuses_a_setting_it_cannot_split_naming_it(splits, fields, env, named):
    spec = Spec(cluster=ModelClusterCfg(split="always"), **fields)
    with pytest.raises(ClusterRefusal) as got:
        splits.prepare(PATH, spec, env)
    assert str(got.value) == (f"cluster: always cannot split big.gguf: {named} keeps it "
                              "on one Mac; remove that setting or set cluster: auto")


@pytest.mark.parametrize("key", ["KV_BITS", "KV_QUANT_SCHEME"])
def test_always_refusing_an_exported_kv_setting_names_the_variable(splits, monkeypatch, key):
    """No config key is set: the refusal names the variable exported to
    the server, which is what to remove."""
    import gmlx.cluster

    monkeypatch.setattr(gmlx.cluster, "_server_env", {key: "8"})
    spec = Spec(cluster=ModelClusterCfg(split="always"))
    with pytest.raises(ClusterRefusal) as got:
        splits.prepare(PATH, spec, {})
    assert str(got.value) == (f"cluster: always cannot split big.gguf: {key} in the server's "
                              "environment keeps it on one Mac; remove that setting or set "
                              "cluster: auto")


@pytest.mark.parametrize("fields,env,named", KEPT, ids=[k[2] for k in KEPT])
def test_auto_keeps_the_model_here_with_one_line_naming_the_setting(
        splits, fields, env, named, caplog):
    caplog.set_level(logging.INFO)
    spec = Spec(**fields)
    assert splits.prepare(PATH, spec, env) is None
    assert splits.prepare(PATH, spec, env) is None
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [f"cluster: big.gguf stays on this Mac if it does not fit: {named} "
                     "keeps it on one Mac"]


def test_never_a_file_that_is_not_a_gguf_and_the_automatic_drafter_need_no_line(
        splits, caplog):
    caplog.set_level(logging.INFO)
    assert splits.prepare(PATH, Spec(cluster=ModelClusterCfg(split="never"))) is None
    assert splits.prepare("/models/big", Spec(cluster=ModelClusterCfg(split="always"))) is None
    prep = splits.prepare(PATH, Spec(speculative=True, speculative_auto=True))
    assert prep is not None and not prep.tried and not prep.claimed
    assert caplog.records == []


@pytest.mark.parametrize("kw,named", [
    (dict(mmproj_path="/a/mmproj.gguf"), "mmproj"),
    (dict(speculative=True), "drafter"),
    (dict(stream="experts"), "stream setting"),
    (dict(adapter_gguf=("/a/lora.gguf",)), "adapter"),
])
def test_a_splits_load_refuses_every_shape_but_the_plain_text_model(kw, named):
    from gmlx.serve.bridge_vlm import load_serveable_model

    with pytest.raises(ClusterRefusal) as got:
        load_serveable_model(PATH, split=SimpleNamespace(), **kw)
    assert str(got.value) == f"big.gguf is split, so it loads with no {named}"
