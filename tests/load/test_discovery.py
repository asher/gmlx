#!/usr/bin/env python3
"""GGUF discovery: header classification, deterministic id derivation, directory
scan + mmproj pairing, and the YAML scaffold. Pure CPU - verdict logic runs on
plain metadata dicts and the scan monkeypatches ``classify_gguf``, so no GGUF
files, no GPU, no model load."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("yaml")

import gmlx.load.discovery as disc  # noqa: E402
from gmlx.config import DiscoverSpec, ModelCfg, build_config  # noqa: E402


# _classify_meta - the header verdict, exercised on plain dicts
def _classify(meta, name):
    return disc._classify_meta(meta, basename=name, path=f"/d/{name}")


def test_clip_arch_is_mmproj():
    c = _classify({"general.architecture": "clip"}, "mmproj-x-bf16.gguf")
    assert c.kind == "mmproj"


def test_mmproj_filename_is_mmproj_even_without_clip_arch():
    c = _classify({"general.architecture": "gemma4"}, "mmproj-gemma-bf16.gguf")
    assert c.kind == "mmproj"


def test_native_head_mtp_model():
    c = _classify({"general.architecture": "qwen35",
                   "qwen35.nextn_predict_layers": 1},
                  "Qwen3.6-27B-Q4_K_S.gguf")
    assert c.kind == "model"
    assert c.mtp is True
    assert c.loadable is True                    # qwen35 is a supported arch


def test_plain_text_model_not_mtp():
    c = _classify({"general.architecture": "qwen3",
                   "qwen3.nextn_predict_layers": 0}, "qwen3-0.6b-Q8_0.gguf")
    assert c.kind == "model"
    assert c.mtp is False


def test_assistant_arch_is_drafter():
    c = _classify({"general.architecture": "gemma4_assistant"},
                  "gemma-4-31B-it-assistant.Q8_0.gguf")
    assert c.kind == "drafter"


def test_mtp_support_arch_is_drafter():
    """llama.cpp writes the DeepSeek-V4 MTP module as `<arch>_mtp_support`."""
    c = _classify({"general.architecture": "deepseek4_mtp_support"},
                  "DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf")
    assert c.kind == "drafter"


def test_dflash_arch_is_drafter():
    """llama.cpp packages the DSpark drafter under arch `dflash` (the unsloth
    release); it must classify as a companion, not an unsupported model."""
    c = _classify({"general.architecture": "dflash"},
                  "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf")
    assert c.kind == "drafter"


def test_companion_prefers_native_dspark_over_dflash(tmp_path, monkeypatch):
    """With both containers next to the target, the gmlx-native sidecar wins."""
    target = tmp_path / "model.gguf"
    for name in ("a-dflash.gguf", "b-dspark.gguf", "model.gguf"):
        (tmp_path / name).write_bytes(b"GGUF")
    metas = {str(tmp_path / "a-dflash.gguf"): {"arch": "dflash"},
             str(tmp_path / "b-dspark.gguf"): {"arch": "deepseek4-dspark"},
             str(target): {"arch": "deepseek4"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    assert disc.find_mtp_companion(str(target)) == str(tmp_path / "b-dspark.gguf")


def test_companion_accepts_dflash_alone(tmp_path, monkeypatch):
    target = tmp_path / "model.gguf"
    for name in ("dspark-q8.gguf", "model.gguf"):
        (tmp_path / name).write_bytes(b"GGUF")
    metas = {str(tmp_path / "dspark-q8.gguf"): {"arch": "dflash"},
             str(target): {"arch": "deepseek4"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    assert disc.find_mtp_companion(str(target)) == str(tmp_path / "dspark-q8.gguf")


def test_companion_finds_a_same_arch_sidecar_in_a_sibling_mtp_folder(
        tmp_path, monkeypatch):
    """The Hugging Face layout keeps the quant shards in a subfolder and the
    llama.cpp MTP sidecars in MTP/. The sidecar keeps the target's arch, so
    only a drafter verdict makes it a companion, never the target's own
    shards."""
    quant, mtp = tmp_path / "UD-Q4_K_XL", tmp_path / "MTP"
    quant.mkdir()
    mtp.mkdir()
    target = quant / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
    shard = quant / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"
    sidecar = mtp / "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
    for p in (target, shard, sidecar):
        p.write_bytes(b"GGUF")
    metas = {str(target): {"arch": "qwen4exp", "kind": "model"},
             str(shard): {"arch": "qwen4exp", "kind": "model"},
             str(sidecar): {"arch": "qwen4exp", "kind": "drafter"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    arches = ("qwen4exp-mtp", "qwen4exp")
    assert disc.find_mtp_companion(str(target), arches) == str(sidecar)
    metas[str(sidecar)]["kind"] = "model"
    assert disc.find_mtp_companion(str(target), arches) is None


def test_companion_finds_repo_root_sidecar_from_quant_subfolder(
        tmp_path, monkeypatch):
    """Unsloth places mtp-*.gguf at the repo root one folder above a quant
    subfolder (UD-Q8_K_XL/), while a non-quant folder never searches its
    parent."""
    quant = tmp_path / "UD-Q8_K_XL"
    plain = tmp_path / "models"
    quant.mkdir()
    plain.mkdir()
    target = quant / "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf"
    other = plain / "NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    sidecar = tmp_path / "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    for p in (target, other, sidecar):
        p.write_bytes(b"GGUF")
    decl = ["nemochonk-nano-95b-a7b-preview"]
    metas = {
        str(target): {"arch": "nemochonk", "kind": "model", "mtp": False,
                      "n_embd": 3072, "declared": decl},
        str(other): {"arch": "nemochonk", "kind": "model", "mtp": False,
                     "n_embd": 3072, "declared": decl},
        str(sidecar): {"arch": "nemochonk", "kind": "drafter",
                       "n_embd": 3072, "declared": decl},
    }
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    assert disc.companion_drafter("nemochonk", str(target)) == str(sidecar)
    assert disc.companion_drafter("nemochonk", str(other)) is None


def test_companion_prefers_the_model_folder_over_an_mtp_folder(
        tmp_path, monkeypatch):
    (tmp_path / "MTP").mkdir()
    target = tmp_path / "model.gguf"
    near, far = tmp_path / "z-mtp.gguf", tmp_path / "MTP" / "a-mtp.gguf"
    for p in (target, near, far):
        p.write_bytes(b"GGUF")
    metas = {str(near): {"arch": "qwen4exp-mtp"},
             str(far): {"arch": "qwen4exp-mtp"},
             str(target): {"arch": "qwen4exp", "kind": "model"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    assert disc.find_mtp_companion(str(target), ("qwen4exp-mtp",)) == str(near)


def test_backbone_field_implies_drafter():
    """A future/unknown drafter arch is still caught by its target-backbone field."""
    c = _classify({"general.architecture": "gemma4-weird-draft",
                   "gemma4-weird-draft.embedding_length_out": 5120},
                  "drafter.Q8_0.gguf")
    assert c.kind == "drafter"


def test_unsupported_arch_model_marked_unloadable():
    c = _classify({"general.architecture": "mamba2"}, "mamba-Q4_K.gguf")
    assert c.kind == "model"
    assert c.loadable is False                   # arch builds no model


def test_missing_arch_is_unloadable_model():
    c = _classify({}, "mystery.gguf")
    assert c.kind == "model" and c.loadable is False


# id derivation + quant tag
@pytest.mark.parametrize("name,expect_id,expect_q", [
    ("Qwen3.6-27B-Q4_K_S.gguf", "qwen3.6-27b", "Q4_K_S"),
    ("google_gemma-4-31B-it-Q6_K_L.gguf", "google-gemma-4-31b-it", "Q6_K_L"),
    ("gemma-4-31B-it-assistant.Q8_0.gguf", "gemma-4-31b-it", "Q8_0"),
    ("mmproj-gemma-4-E4B-it-bf16.gguf", "gemma-4-e4b-it", "BF16"),
    ("Qwen3.6-27B-Q4_K.gguf", "qwen3.6-27b", "Q4_K"),
    ("Llama-3.1-8B-Instruct-UD-Q4_K_XL.gguf", "llama-3.1-8b-instruct", "Q4_K_XL"),
    # imatrix provenance markers are stripped (not part of the model name), so a
    # model's i1 quants share its base id instead of splitting onto `...instruct.i1`.
    ("Llama-3.2-1B-Instruct.i1-IQ2_M.gguf", "llama-3.2-1b-instruct", "IQ2_M"),
    ("Some-Model.imatrix-Q4_K_M.gguf", "some-model", "Q4_K_M"),
])
def test_derive_id_and_quant(name, expect_id, expect_q):
    mid, q = disc.derive_id(name)
    assert mid == expect_id
    assert q == expect_q


# embedding / reranker classification - not generative chat models
@pytest.mark.parametrize("arch,name,kind", [
    ("qwen3", "Qwen3-Embedding-0.6B-Q8_0.gguf", "embedding"),
    ("qwen3", "Qwen3-Reranker-0.6B-Q4_K_M.gguf", "reranker"),
    ("bert", "bge-small-en-v1.5-bf16.gguf", "embedding"),     # encoder arch
])
def test_embedding_reranker_classified(arch, name, kind):
    c = _classify({"general.architecture": arch}, name)
    assert c.kind == kind


def test_pooling_type_implies_embedding():
    c = _classify({"general.architecture": "qwen3", "qwen3.pooling_type": 3}, "x.gguf")
    assert c.kind == "embedding"


def test_pooling_type_zero_is_a_normal_model():
    c = _classify({"general.architecture": "qwen3", "qwen3.pooling_type": 0}, "x.gguf")
    assert c.kind == "model"


def test_adapter_general_type_is_adapter_kind():
    # A trained LoRA adapter carries its BASE model's arch; without the
    # general.type check it would classify as a loadable chat model.
    c = _classify({"general.architecture": "qwen3", "general.type": "adapter",
                   "adapter.type": "lora"}, "my-lora.gguf")
    assert c.kind == "adapter"
    assert c.loadable is False


def test_adapter_type_key_alone_is_adapter_kind():
    c = _classify({"general.architecture": "qwen3", "adapter.type": "lora"},
                  "trained-lora.gguf")
    assert c.kind == "adapter"


def test_gemma_embedding_arch_classified_as_embedding():
    # EmbeddingGemma classifies as an embedder by arch alone, with no
    # pooling_type and no embed token in its file name, as it is in
    # ENCODER_ARCHES.
    c = _classify({"general.architecture": "gemma-embedding"}, "model-Q8_0.gguf")
    assert c.kind == "embedding"


def test_derive_id_is_deterministic():
    assert disc.derive_id("Foo-Bar-Q5_K_M.gguf") == disc.derive_id("Foo-Bar-Q5_K_M.gguf")


def test_quant_tag_none_when_absent():
    assert disc.quant_tag("some-model.gguf") is None


def test_quant_tag_stq1_0():
    # STQ needs its own regex alternative: Q\d+ requires a separator right
    # before the Q and finds a T there instead.
    assert disc.quant_tag("Hy-MT1.5-1.8B-STQ1_0.gguf") == "STQ1_0"
    assert disc.quant_tag("model-UD-STQ1_0.gguf") == "STQ1_0"


def test_stq1_0_tag_collapses_to_same_id():
    a, _ = disc.derive_id("Foo-Bar-STQ1_0.gguf")
    b, _ = disc.derive_id("Foo-Bar-Q6_K.gguf")
    assert a == b


def test_quant_tag_prism_codecs():
    # PTQ and PQ each need an alternative for the same reason as STQ.
    assert disc.quant_tag("Ternary-Bonsai-2-27B-PTQ1_0.gguf") == "PTQ1_0"
    assert disc.quant_tag("Ternary-Bonsai-2-27B-PQ2_0.gguf") == "PQ2_0"
    assert disc.quant_tag("model-UD-PQ2_0.gguf") == "PQ2_0"


def test_prism_tags_collapse_to_same_id():
    a, _ = disc.derive_id("Ternary-Bonsai-2-27B-PTQ1_0.gguf")
    b, _ = disc.derive_id("Ternary-Bonsai-2-27B-PQ2_0.gguf")
    c, _ = disc.derive_id("Ternary-Bonsai-2-27B-Q6_K.gguf")
    assert a == b == c


def test_sharded_name_collapses_to_one_id():
    a, _ = disc.derive_id("BigModel-Q6_K-00001-of-00005.gguf")
    b, _ = disc.derive_id("BigModel-Q6_K.gguf")
    assert a == b == "bigmodel"


# scan_dirs - monkeypatched classify, real empty files on disk
def _write(root, *names):
    for n in names:
        (root / n).write_bytes(b"GGUF")
    return root


@pytest.fixture
def fake_classify(monkeypatch):
    """Classify by basename heuristic so the scan needs no real GGUF headers."""
    def _f(path):
        import os
        name = os.path.basename(path).lower()
        meta = {"general.architecture": "qwen35"}
        if name.startswith("mmproj"):
            meta = {"general.architecture": "clip"}
        elif "assistant" in name:
            # the drafter carries the hidden size of the target it drafts for
            meta = {"general.architecture": "gemma4_assistant",
                    "gemma4_assistant.embedding_length_out": 5376}
        elif "gemma" in name:
            meta = {"general.architecture": "gemma4",
                    "gemma4.embedding_length": 5376}
        elif "nomtp" in name:
            meta = {"general.architecture": "qwen3"}
        elif "bad" in name:
            meta = {"general.architecture": "mamba2"}     # unsupported
        else:
            meta["qwen35.nextn_predict_layers"] = 1       # native-head MTP
        return disc._classify_meta(meta, basename=os.path.basename(path), path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    return _f


def _scan(root, **spec_kw):
    spec = DiscoverSpec(dir=str(root), recursive=spec_kw.pop("recursive", False),
                        pair_mmproj=spec_kw.pop("pair_mmproj", True),
                        speculative=spec_kw.pop("speculative", "auto"))
    return disc.scan_dirs([spec], [str(root)])


def test_scan_emits_model_with_speculative(tmp_path, fake_classify):
    root = _write(tmp_path, "Qwen3.6-27B-Q4_K_S.gguf")
    models = _scan(root)
    assert len(models) == 1
    assert models[0].id == "qwen3.6-27b-q4"        # quant codec always in the id
    assert models[0].speculative is True          # native-head MTP, speculative=auto
    # No key asked for it, so a load short of memory may leave it out, and
    # the config gmlx init writes says so.
    assert models[0].speculative_auto is True
    assert "    speculative: auto\n" in disc.scaffold_yaml(
        models, model_dirs=[str(root)])
    assert disc.model_to_entry(models[0], [str(root)])["speculative"] == "auto"
    assert _scan(root, speculative=True)[0].speculative_auto is False


def test_scan_speculative_false_disables(tmp_path, fake_classify):
    root = _write(tmp_path, "Qwen3.6-27B-Q4_K_S.gguf")
    models = _scan(root, speculative=False)
    assert models[0].speculative is False


def test_scan_pairs_sibling_mmproj(tmp_path, fake_classify):
    root = _write(tmp_path, "qwen3.6-27b-Q4_K_S.gguf",
                  "mmproj-qwen3.6-27b-bf16.gguf")
    models = _scan(root)
    assert len(models) == 1                       # mmproj is a companion, not a model
    assert models[0].mmproj.endswith("mmproj-qwen3.6-27b-bf16.gguf")
    # The scan paired it, not the config: a split under cluster: always
    # drops it.
    assert models[0].mmproj_paired


def test_scan_skips_unsupported_arch(tmp_path, fake_classify):
    root = _write(tmp_path, "good-Q4_K_S.gguf", "bad-arch-Q4_K.gguf")
    ids = {m.id for m in _scan(root)}
    assert "good-q4" in ids
    assert not any("bad" in i for i in ids)       # unsupported arch dropped


def test_scan_drafter_not_standalone(tmp_path, fake_classify):
    root = _write(tmp_path, "gemma-4-31B-it-Q6_K.gguf",
                  "gemma-4-31B-it-assistant.Q8_0.gguf")
    models = _scan(root)
    assert len(models) == 1                       # the assistant is not a model
    assert models[0].id == "gemma-4-31b-it-q6"
    # the assistant pairs into the model it serves, not into an entry of its own
    assert models[0].draft_gguf.endswith("gemma-4-31B-it-assistant.Q8_0.gguf")
    assert models[0].speculative is True


# drafter pairing - a sibling drafter becomes the `draft_gguf` of its target
def _drafter_classify(monkeypatch, *, target_arch="muse-glimmer",
                      target_embd=6656, draft_embd=6656):
    """Classify a `dflash*` file as a drafter and every other file as a
    target of ``target_arch``, with the hidden size each one declares."""
    def _f(path):
        name = os.path.basename(path)
        if name.lower().startswith("dflash"):
            meta = {"general.architecture": "dflash",
                    "dflash.embedding_length": draft_embd}
        else:
            meta = {"general.architecture": target_arch,
                    f"{target_arch}.embedding_length": target_embd}
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)


def test_scan_pairs_sibling_dflash_drafter(tmp_path, monkeypatch):
    _drafter_classify(monkeypatch)
    root = _write(tmp_path, "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
                  "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    models = _scan(root)
    assert len(models) == 1
    assert models[0].draft_gguf.endswith("dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    assert models[0].speculative is True


def test_scan_pairs_a_dflash_drafter_with_a_gemma4_target(tmp_path, monkeypatch):
    _drafter_classify(monkeypatch, target_arch="gemma4", target_embd=2560,
                      draft_embd=2560)
    root = _write(tmp_path, "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf",
                  "dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")
    models = _scan(root)
    assert len(models) == 1
    assert models[0].draft_gguf.endswith("dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf")
    assert models[0].speculative is True


def test_drafter_pairs_into_every_quant_of_its_target(tmp_path, monkeypatch):
    # Two quants of one target share the drafter: each entry can serve.
    _drafter_classify(monkeypatch)
    root = _write(tmp_path, "Muse-Glimmer-30B-Q4_K_M.gguf",
                  "Muse-Glimmer-30B-Q6_K.gguf",
                  "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    models = _scan(root)
    assert len(models) == 2
    assert all(m.draft_gguf and m.speculative for m in models)


def test_drafter_unpaired_on_hidden_size_mismatch(tmp_path, monkeypatch, capsys):
    # llama.cpp writes the DeepSeek DSpark sidecar under the same `dflash` arch,
    # so the arch alone must not pair it with a muse-glimmer target.
    _drafter_classify(monkeypatch, target_embd=4096, draft_embd=6656)
    root = _write(tmp_path, "Muse-Glimmer-30B-Q4_K_M.gguf",
                  "dflash-DeepSeek-V4-Q4_K_M.gguf")
    models = _scan(root)
    assert models[0].draft_gguf is None
    assert models[0].speculative is False
    assert "drafter not paired (configure via" in capsys.readouterr().err


def test_drafter_unpaired_when_speculative_false(tmp_path, monkeypatch):
    _drafter_classify(monkeypatch)
    root = _write(tmp_path, "Muse-Glimmer-30B-Q4_K_M.gguf",
                  "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    models = _scan(root, speculative=False)
    assert models[0].draft_gguf is None
    assert models[0].speculative is False


def test_drafter_unpaired_when_arch_has_no_mtp_class(tmp_path, monkeypatch):
    # `llama` builds a model, but the loader has no MTP target class for it,
    # so `speculative` would fail at build time.
    _drafter_classify(monkeypatch, target_arch="llama", target_embd=6656)
    root = _write(tmp_path, "Some-Llama-8B-Q4_K_M.gguf",
                  "dflash-Some-Llama-8B-Q4_K_M.gguf")
    models = _scan(root)
    assert models[0].draft_gguf is None


def test_generic_drafter_name_unpaired_when_several_candidates(
        tmp_path, monkeypatch):
    # A filename with no model name in it carries no signal, and two targets
    # of equal hidden size are both plausible.
    _drafter_classify(monkeypatch)
    root = _write(tmp_path, "Muse-Glimmer-30B-Q4_K_M.gguf",
                  "Other-Muse-Model-Q4_K_M.gguf", "dflash-Q4_K_M.gguf")
    models = _scan(root)
    assert all(m.draft_gguf is None for m in models)


def test_drafter_pairs_into_a_model_already_in_the_config(tmp_path, monkeypatch):
    # The scan skips a configured file, so the drafter would have no candidate
    # without `known_models`. The pairing goes to stats for the caller to write.
    _drafter_classify(monkeypatch)
    root = _write(tmp_path, "Muse-Glimmer-30B-Q4_K_M.gguf",
                  "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    target = str(root / "Muse-Glimmer-30B-Q4_K_M.gguf")
    mc = ModelCfg(id="muse-30b", path=target)
    spec = DiscoverSpec(dir=str(root), recursive=False, pair_mmproj=True,
                        speculative="auto")
    stats = {}
    models = disc.scan_dirs([spec], [str(root)], known_paths={target},
                            known_models={target: mc}, stats=stats)
    assert models == []                          # the target stays configured
    assert stats["draft_pairs"] == {
        "muse-30b": str(root / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")}
    assert mc.draft_gguf and mc.speculative is True


def _inkling_classify(monkeypatch):
    """Inkling-2-Mini's official headers: the drafter's size label gives
    its own size (318M), the target's its own (128x1.8B). The DFlash 2
    drafter (maternion's conversion) declares its base model."""
    def _f(path):
        name = os.path.basename(path)
        if "DFlash2" in name:
            meta = {"general.architecture": "dflash",
                    "general.name": "Inkling 2 Mini DFlash2",
                    "general.basename": "Inkling-2",
                    "general.size_label": "Mini",
                    "general.base_model.count": 1,
                    "general.base_model.0.name": "Inkling 2 Mini",
                    "dflash.embedding_length": 2304,
                    "dflash.selector_top_k": 16}
            return disc._classify_meta(meta, basename=name, path=path,
                                       container="dflash2")
        if name.startswith("dspark-"):
            meta = {"general.architecture": "dflash",
                    "general.basename": "Inkling-2-Mini",
                    "general.size_label": "318M",
                    "general.name": "Inkling-2-Mini",
                    "dflash.embedding_length": 2304}
            container = "dflash_dspark_inkling2"
        else:
            meta = {"general.architecture": "inkling2",
                    "general.basename": "Inkling-2-Mini",
                    "general.size_label": "128x1.8B",
                    "general.name": "Inkling-2-Mini",
                    "inkling2.embedding_length": 2304}
            container = None
        return disc._classify_meta(meta, basename=name, path=path,
                                   container=container)

    monkeypatch.setattr(disc, "classify_gguf", _f)


@pytest.mark.parametrize("configured", [False, True])
def test_a_drafter_whose_size_label_is_its_own_pairs_with_its_target(
        tmp_path, monkeypatch, configured):
    _inkling_classify(monkeypatch)
    root = _write(tmp_path, "Inkling-2-Mini-UD-Q4_K_M.gguf",
                  "Inkling-2-Mini-UD-Q8_K_XL.gguf",
                  "dspark-Inkling-2-Mini-Q8_0.gguf")
    drafter = str(root / "dspark-Inkling-2-Mini-Q8_0.gguf")
    spec = DiscoverSpec(dir=str(root), recursive=False, pair_mmproj=True,
                        speculative="auto")
    if not configured:
        models = disc.scan_dirs([spec], [str(root)])
        assert [m.draft_gguf for m in models] == [drafter, drafter]
        return
    # sync-models --add-companions: the drafter pairs into the entry.
    target = str(root / "Inkling-2-Mini-UD-Q4_K_M.gguf")
    mc = ModelCfg(id="inkling-2-mini-q4", path=target)
    stats = {}
    disc.scan_dirs([spec], [str(root)], known_paths={target},
                   known_models={target: mc}, stats=stats)
    assert stats["draft_pairs"]["inkling-2-mini-q4"] == drafter


@pytest.mark.parametrize("dspark", [True, False])
def test_inkling_pairs_the_dflash2_drafter_over_the_dspark(tmp_path, monkeypatch, dspark):
    """With the DSpark drafter beside the target (as a pull leaves it) and
    the DFlash 2 drafter in its own repo folder, both quants pair DFlash 2;
    without the DSpark it pairs all the same."""
    _inkling_classify(monkeypatch)
    target = tmp_path / "unsloth__Inkling-2-Mini-GGUF"
    target.mkdir()
    names = ["Inkling-2-Mini-UD-Q4_K_M.gguf", "Inkling-2-Mini-UD-Q8_K_XL.gguf"]
    _write(target, *names, *(["dspark-Inkling-2-Mini-Q8_0.gguf"] if dspark else []))
    other = tmp_path / "maternion__Inkling-2-Mini-DFlash2-GGUF"
    other.mkdir()
    _write(other, "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf")
    models = _scan(tmp_path, recursive=True)
    assert sorted(os.path.basename(m.path) for m in models) == names
    assert {m.draft_gguf for m in models} == {
        str(other / "Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf")}
    assert all(m.speculative for m in models)


def test_inkling_pairs_the_dspark_drafter_on_its_own(tmp_path, monkeypatch):
    _inkling_classify(monkeypatch)
    target = tmp_path / "unsloth__Inkling-2-Mini-GGUF"
    target.mkdir()
    _write(target, "Inkling-2-Mini-UD-Q4_K_M.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf")
    models = _scan(tmp_path, recursive=True)
    assert [m.draft_gguf for m in models] == [str(target / "dspark-Inkling-2-Mini-Q8_0.gguf")]


def _gemma_classify(monkeypatch, target_width=3840):
    """gemma-4-12b-it's official headers: the assistant names only its
    family (``gemma-4``) at its own size, 423M."""
    def _f(path):
        name = os.path.basename(path)
        if name.startswith("mtp-"):
            meta = {"general.architecture": "gemma4-assistant",
                    "general.basename": "gemma-4",
                    "general.size_label": "423M",
                    "gemma4-assistant.embedding_length": 1024,
                    "gemma4-assistant.embedding_length_out": 3840}
        else:
            meta = {"general.architecture": "gemma4",
                    "general.basename": "Gemma-4-12B-It",
                    "general.size_label": "12B",
                    "general.name": "Gemma-4-12B-It",
                    "general.base_model.0.name": "Gemma 4 12b It",
                    "gemma4.embedding_length": target_width}
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)


@pytest.mark.parametrize("width,paired", [(3840, True), (5376, False)])
def test_a_drafter_that_names_only_its_family_pairs_by_filename(
        tmp_path, monkeypatch, width, paired):
    _gemma_classify(monkeypatch, target_width=width)
    root = _write(tmp_path, "gemma-4-12b-it-Q3_K_S.gguf",
                  "gemma-4-12b-it-Q4_K_M.gguf", "mtp-gemma-4-12b-it.gguf")
    drafter = str(root / "mtp-gemma-4-12b-it.gguf")
    want = drafter if paired else None
    assert [m.draft_gguf for m in _scan(root)] == [want, want]


def test_a_family_drafter_stays_off_another_family(tmp_path, monkeypatch):
    def _f(path):
        name = os.path.basename(path)
        if name.startswith("mtp-"):
            meta = {"general.architecture": "gemma4-assistant",
                    "general.basename": "gemma-4",
                    "general.size_label": "423M",
                    "gemma4-assistant.embedding_length_out": 3840}
        else:
            meta = {"general.architecture": "gemma4",
                    "general.basename": "Gemma-3n-E4B",
                    "general.name": "Gemma-3n-E4B",
                    "gemma4.embedding_length": 3840}
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    root = _write(tmp_path, "gemma-3n-E4B-Q4_K_M.gguf",
                  "mtp-gemma-4-12b-it.gguf")
    assert [m.draft_gguf for m in _scan(root)] == [None]


def _repo_with_mtp_folder(root):
    """The Hugging Face layout: each quant in its own folder, the drafter
    in MTP/."""
    for d in ("UD-IQ4_XS", "Q8_0", "MTP"):
        (root / d).mkdir()
    _write(root / "UD-IQ4_XS", "Muse-Glimmer-30B-UD-IQ4_XS-00001-of-00002.gguf")
    _write(root / "Q8_0", "Muse-Glimmer-30B-Q8_0.gguf")
    _write(root / "MTP", "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    return str(root / "MTP" / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")


def test_repo_mtp_folder_drafter_pairs_with_every_quant(tmp_path, monkeypatch):
    _drafter_classify(monkeypatch)
    drafter = _repo_with_mtp_folder(tmp_path)
    models = _scan(tmp_path, recursive=True)
    assert len(models) == 2
    assert all(m.draft_gguf == drafter and m.speculative for m in models)


def test_pulled_repo_mtp_folder_drafter_pairs_into_a_configured_quant(
        tmp_path, monkeypatch):
    # `gmlx pull` of the drafter scans only MTP/; the quant beside it is
    # configured already, and a model of another repo is not a candidate.
    _drafter_classify(monkeypatch)
    repo, other = tmp_path / "repo", tmp_path / "other"
    repo.mkdir()
    other.mkdir()
    drafter = _repo_with_mtp_folder(repo)
    target = str(repo / "UD-IQ4_XS" / "Muse-Glimmer-30B-UD-IQ4_XS-00001-of-00002.gguf")
    stranger = str(_write(other, "Muse-Glimmer-30B-Q4_K_M.gguf")
                   / "Muse-Glimmer-30B-Q4_K_M.gguf")
    known = {target: ModelCfg(id="muse-iq4", path=target),
             stranger: ModelCfg(id="muse-other", path=stranger)}
    spec = DiscoverSpec(dir=str(repo / "MTP"), recursive=False,
                        pair_mmproj=True, speculative="auto")
    stats = {}
    disc.scan_dirs([spec], [str(tmp_path)], known_paths=set(known),
                   known_models=known, stats=stats)
    assert stats["draft_pairs"] == {"muse-iq4": drafter}


# Real headers: the scan classifies each file and the load's companion
# search reads the folders, as on a Mac.
@pytest.fixture
def real_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)


def _gguf(path, arch, kv=None, tensors=("token_embd.weight", "blk.0.attn_q.weight"),
          bools=None):
    """A small GGUF with the given arch, uint32 and bool header values and
    tensors."""
    import numpy as np
    from gguf import GGUFWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), arch)
    for key, value in (kv or {}).items():
        w.add_uint32(key, value)
    for key, value in (bools or {}).items():
        w.add_bool(key, value)
    for name in tensors:
        w.add_tensor(name, np.zeros(64, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _flash_next(path, experts=False):
    kv = {"qwen4exp.block_count": 2, "qwen4exp.embedding_length": 4096}
    if experts:
        kv["qwen4exp.expert_count"] = 4
    return _gguf(path, "qwen4exp", kv)


def _flash_next_drafter(path, arch):
    """Flash-Next's MTP drafter: gmlx's ``qwen4exp-mtp`` companion, which
    declares no hidden size, or llama.cpp's NextN sidecar, which keeps the
    target's arch and holds only the nextn block."""
    if arch == "qwen4exp-mtp":
        return _gguf(path, arch, {"qwen4exp-mtp.block_count": 1},
                     ("mtp.layers.0.hc_attn.norm.weight",))
    return _gguf(path, "qwen4exp",
                 {"qwen4exp.block_count": 3, "qwen4exp.embedding_length": 4096,
                  "qwen4exp.nextn_predict_layers": 1},
                 ("blk.2.nextn.eh_proj.weight",))


def _entry(models, path):
    """``(speculative, speculative_auto, draft_gguf)`` of the entry for
    ``path``."""
    (mc,) = [m for m in models if m.path == path]
    return mc.speculative, mc.speculative_auto, mc.draft_gguf


def test_a_flash_next_mtp_drafter_beside_its_model_pairs(
        tmp_path, real_headers, capsys):
    """gmlx's Flash-Next drafter (arch ``qwen4exp-mtp``) is a drafter, so
    it pairs with the model beside it, where the scan skipped it as a
    model of an unsupported arch."""
    target = _flash_next(tmp_path / "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf")
    drafter = _flash_next_drafter(
        tmp_path / "Qwen3.8-Flash-Next-mtp-drafter-Q8_0.gguf", "qwen4exp-mtp")
    assert disc.classify_gguf(drafter).kind == "drafter"
    models = _scan(tmp_path)
    assert [m.path for m in models] == [target]
    assert _entry(models, target) == (True, True, drafter)
    err = capsys.readouterr().err
    assert "unsupported arch" not in err
    assert f"faster replies paired (speculative on for {models[0].id}): {drafter}" in err


@pytest.mark.parametrize("recursive", [False, True])
@pytest.mark.parametrize("arch", ["qwen4exp", "qwen4exp-mtp"])
def test_a_scan_of_a_quant_folder_pairs_the_repo_mtp_folder(
        tmp_path, real_headers, capsys, arch, recursive):
    """The Hugging Face layout keeps each quant in a folder and the MTP
    drafter in the repo's MTP/. A scan of the quant folder alone pairs the
    drafter `gmlx run` on the model drafts with, where it left speculative
    decoding off."""
    repo = tmp_path / "unsloth__Qwen3.8-Flash-Next-GGUF"
    target = _flash_next(repo / "UD-IQ4_XS" / "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf")
    drafter = _flash_next_drafter(
        repo / "MTP" / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", arch)
    assert disc.companion_drafter("qwen4_exp", target) == drafter
    models = _scan(repo / "UD-IQ4_XS", recursive=recursive)
    assert _entry(models, target) == (True, True, drafter)
    assert f"faster replies paired (speculative on for {models[0].id}): {drafter}" \
        in capsys.readouterr().err
    assert _entry(_scan(repo / "UD-IQ4_XS", speculative=False), target) == (
        False, False, None)


@pytest.mark.parametrize("configured", [False, True])
def test_a_drafter_the_load_takes_is_not_reported_unpaired(
        tmp_path, real_headers, capsys, configured):
    """Two Flash-Next quants beside a sidecar whose name names no model:
    the filename picks neither quant, and the load of each takes the
    sidecar, so both pair with it and no line calls it unpaired, for new
    entries and for configured ones that name no drafter."""
    quants = [_flash_next(tmp_path / name) for name in (
        "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf", "Qwen3.8-Flash-Next-Q8_0.gguf")]
    drafter = _flash_next_drafter(tmp_path / "mtp-Q8_0.gguf", "qwen4exp")
    if configured:
        known = {p: ModelCfg(id=i, path=p) for i, p in zip(("fn-iq4", "fn-q8"), quants)}
        stats = {}
        spec = DiscoverSpec(dir=str(tmp_path), recursive=False, pair_mmproj=True,
                            speculative="auto")
        assert disc.scan_dirs([spec], [str(tmp_path)], known_paths=set(known),
                              known_models=known, stats=stats) == []
        assert stats["draft_pairs"] == {"fn-iq4": drafter, "fn-q8": drafter}
    else:
        models = _scan(tmp_path)
        assert [_entry(models, p) for p in quants] == [(True, True, drafter)] * 2
    assert "drafter not paired" not in capsys.readouterr().err


def test_a_flash_next_that_streams_its_experts_pairs_no_drafter(
        tmp_path, real_headers, monkeypatch):
    """A Flash-Next over the memory budget streams its experts, and a
    drafter needs the whole model in memory, so its entry stays plain."""
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: 1)
    repo = tmp_path / "unsloth__Qwen3.8-Flash-Next-GGUF"
    target = _flash_next(repo / "UD-IQ4_XS" / "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf",
                         experts=True)
    _flash_next_drafter(repo / "MTP" / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
                        "qwen4exp")
    (mc,) = _scan(repo / "UD-IQ4_XS")
    assert (mc.path, mc.stream, mc.speculative, mc.draft_gguf) == (
        target, "experts", False, None)


def _muse(path):
    return _gguf(path, "muse-glimmer", {"muse-glimmer.embedding_length": 6656})


def _dsv4(path, head=True):
    kv = {"deepseek4.block_count": 2, "deepseek4.embedding_length": 4096}
    if head:
        kv["deepseek4.nextn_predict_layers"] = 1
    return _gguf(path, "deepseek4", kv)


def _qwen35(path):
    return _gguf(path, "qwen35", {"qwen35.block_count": 2,
                                  "qwen35.embedding_length": 4096,
                                  "qwen35.nextn_predict_layers": 1})


@pytest.mark.parametrize("layout", [
    "muse-dflash-beside", "dsv4-dspark-beside", "dsv4-head-no-companion",
    "dsv4-head-quant-folder", "qwen35-head-quant-folder"])
def test_the_load_companion_leaves_other_entries_as_they_were(
        tmp_path, real_headers, layout):
    """Muse Glimmer pairs its DFlash drafter beside it; DeepSeek-V4 pairs
    the DSpark one beside it or in the repo's MTP/, and with a declared
    head and no drafter found stays speculative with none, for the build
    to find its companion; Qwen3.5 drafts with its own head, whatever
    drafter sits in the repo's MTP/."""
    repo = tmp_path / "repo-GGUF"
    want_draft = None
    scan_dir = repo
    if layout == "muse-dflash-beside":
        target = _muse(repo / "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf")
        want_draft = _gguf(repo / "dflash-Muse-Glimmer-30B-Q4_K_M.gguf", "dflash",
                           {"dflash.embedding_length": 6656})
    elif layout == "dsv4-dspark-beside":
        target = _dsv4(repo / "DeepSeek-V4-Flash-Q4_K_M.gguf")
        want_draft = _gguf(repo / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                           "deepseek4-dspark",
                           {"deepseek4-dspark.embedding_length": 4096})
    elif layout == "dsv4-head-no-companion":
        target = _dsv4(repo / "DeepSeek-V4-Flash-Q4_K_M.gguf")
    else:
        scan_dir = repo / "Q4_K_M"
        if layout == "dsv4-head-quant-folder":
            target = _dsv4(scan_dir / "DeepSeek-V4-Flash-Q4_K_M.gguf")
            want_draft = _gguf(
                repo / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                "deepseek4-dspark", {"deepseek4-dspark.embedding_length": 4096})
        else:
            target = _qwen35(scan_dir / "Qwen3.5-9B-Q4_K_M.gguf")
            _gguf(repo / "MTP" / "dflash-Qwen3.5-9B-Q8_0.gguf", "dflash",
                  {"dflash.embedding_length": 4096})
    for recursive in (False, True):
        assert _entry(_scan(scan_dir, recursive=recursive), target) == (
            True, True, want_draft)


@pytest.mark.parametrize("companion", [False, True])
def test_a_folder_set_to_speculative_true_leaves_a_dsv4_with_no_drafter_plain(
        tmp_path, real_headers, companion):
    """DeepSeek-V4 declares a head it never drafts with. Under a folder's
    `speculative: true` it drafts with the DSpark drafter its load finds
    in the repo's MTP/, and with none it is plain, where its entry asked
    for speculative decoding that its load refused."""
    repo = tmp_path / "repo-GGUF"
    target = _dsv4(repo / "Q4_K_M" / "DeepSeek-V4-Flash-Q4_K_M.gguf")
    draft = (_gguf(repo / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                   "deepseek4-dspark",
                   {"deepseek4-dspark.embedding_length": 4096})
             if companion else None)
    models = _scan(repo / "Q4_K_M", speculative=True)
    assert _entry(models, target) == (companion, False, draft)


def test_a_configured_native_mtp_entry_takes_no_companion(tmp_path,
                                                          real_headers):
    """sync-models --add-companions over a Flash-Next quant whose entry
    drafts with its own head (`native_mtp: true`) writes it no drafter,
    which its load would not take."""
    quant, target = _flash_next_quant(tmp_path)
    _nextn_sidecar(quant.parent / "MTP" / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
                   "qwen4exp")
    known = {target: ModelCfg(id="fn-iq4", path=target, native_mtp=True)}
    stats = {}
    spec = DiscoverSpec(dir=str(quant), recursive=False, pair_mmproj=True,
                        speculative="auto")
    assert disc.scan_dirs([spec], [str(quant)], known_paths=set(known),
                          known_models=known, stats=stats) == []
    assert stats["draft_pairs"] == {}


def _nextn_sidecar(path, arch, n_embd=4096):
    """llama.cpp's NextN sidecar: the target's arch, only the nextn block."""
    return _gguf(path, arch, {f"{arch}.block_count": 3,
                              f"{arch}.embedding_length": n_embd,
                              f"{arch}.nextn_predict_layers": 1},
                 ("blk.2.nextn.eh_proj.weight",))


@pytest.mark.parametrize("layout", [
    "nemotron-mtp-sidecar", "nemotron-lilicorr-sibling",
    "qwen35-head-dspark-sibling"])
def test_a_scan_pairs_the_drafter_the_load_finds_outside_it(
        tmp_path, real_headers, layout):
    """A headless Nemotron-H MoE drafts in `gmlx run` with the NextN
    sidecar in its repo's MTP/, or with the drafter of the
    `<repo>-LiLiCorr-GGUF` repo beside its own. A scan of its quant folder,
    or of its repo, gives the entry that drafter, priced as run prices it,
    where it served the model plain. Qwen3.5 drafts with its own head,
    whatever drafter a sibling repo holds."""
    from types import SimpleNamespace

    from gmlx.commands import cli
    from gmlx.serve.residency_footprint import _drafter_bytes

    if layout == "nemotron-mtp-sidecar":
        repo = tmp_path / "nvidia__Nemotron-3.5-Bolt-GGUF"
        scan_dir = repo / "Q4_K_M"
        target = _gguf(scan_dir / "Nemotron-3.5-Bolt-Q4_K_M.gguf", "nemotron_h_moe",
                       {"nemotron_h_moe.block_count": 2,
                        "nemotron_h_moe.embedding_length": 4096})
        want = _nextn_sidecar(repo / "MTP" / "mtp-Nemotron-3.5-Bolt-Q8_0.gguf",
                              "nemotron_h_moe")
    elif layout == "nemotron-lilicorr-sibling":
        # The sibling search reads the target's folder as its repo.
        scan_dir = tmp_path / "nvidia__Nemotron-3.5-Bolt-GGUF"
        target = _gguf(scan_dir / "Nemotron-3.5-Bolt-Q4_K_M.gguf", "nemotron_h_moe",
                       {"nemotron_h_moe.block_count": 2,
                        "nemotron_h_moe.embedding_length": 4096})
        want = _gguf(tmp_path / "nvidia__Nemotron-3.5-Bolt-LiLiCorr-GGUF"
                     / "Nemotron-3.5-Bolt-LiLiCorr-Q8_0.gguf", "dflash",
                     {"dflash.embedding_length": 4096},
                     ("lilicorr.head.weight", "blk.0.attn_q.weight"))
    else:
        scan_dir = tmp_path / "org__Qwen3.5-9B-GGUF"
        target = _qwen35(scan_dir / "Qwen3.5-9B-Q4_K_M.gguf")
        _gguf(tmp_path / "org__Qwen3.5-9B-DSpark-GGUF" / "Qwen3.5-9B-DSpark-Q8_0.gguf",
              "dflash", {"dflash.embedding_length": 4096},
              ("markov_w1.weight", "blk.0.attn_q.weight"))
        want = None
    assert disc.companion_drafter(disc.header_model_type(target), target) == want
    args = cli._build_parser().parse_args([target])
    assert cli.resolve_speculative(args, target)[0] is True
    for recursive in (False, True):
        (mc,) = [m for m in _scan(scan_dir, recursive=recursive) if m.path == target]
        assert (mc.speculative, mc.speculative_auto, mc.draft_gguf) == (True, True, want)
        price = _drafter_bytes(target, SimpleNamespace(speculative=True,
                                                       draft_gguf=mc.draft_gguf))
        assert price == cli.bare_run_drafter_bytes(target)
        if want:
            assert price == disc.drafter_resident_bytes(want) > 0


def _flash_next_quant(tmp_path, bools=None):
    """A Flash-Next quant in its own folder of the Hugging Face layout:
    ``(quant folder, target)``. The repo's MTP/ is beside the folder."""
    quant = tmp_path / "unsloth__Qwen3.8-Flash-Next-GGUF" / "UD-IQ4_XS"
    target = _gguf(quant / "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf", "qwen4exp",
                   {"qwen4exp.block_count": 2, "qwen4exp.embedding_length": 4096},
                   bools=bools)
    return quant, target


@pytest.mark.parametrize("case", ["open", "named", "folder-off"])
def test_a_configured_quant_takes_the_drafter_its_load_finds(
        tmp_path, real_headers, case):
    """sync-models --add-companions over a quant folder: an entry for the
    quant that names no drafter pairs with the one its load finds in the
    repo's MTP/, as a scan of the repo pairs it, where the quant folder
    scan named none. The scan leaves the entry for the caller to write.
    An entry that names its own drafter keeps it, a new quant beside it
    pairs with the sidecar, and a folder set to `speculative: false`
    pairs neither."""
    named = case == "named"
    quant, target = _flash_next_quant(tmp_path)
    sidecar = _nextn_sidecar(quant.parent / "MTP" / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
                             "qwen4exp")
    mine = _nextn_sidecar(tmp_path / "mine" / "my-drafter.gguf", "qwen4exp")
    other = _flash_next(quant / "Qwen3.8-Flash-Next-UD-Q4_K_M.gguf")
    mc = ModelCfg(id="fn-iq4", path=target, draft_gguf=mine if named else None,
                  speculative=named)
    known = {target: mc}
    for scan_dir in (quant, quant.parent):
        stats = {}
        spec = DiscoverSpec(dir=str(scan_dir), recursive=True, pair_mmproj=True,
                            speculative=False if case == "folder-off" else "auto")
        models = disc.scan_dirs([spec], [str(scan_dir)], known_paths=set(known),
                                known_models=known, stats=stats)
        assert stats["draft_pairs"] == ({"fn-iq4": sidecar} if case == "open" else {})
        assert [(m.path, m.draft_gguf) for m in models] == [
            (other, None if case == "folder-off" else sidecar)]
        if scan_dir == quant:
            assert (mc.speculative, mc.draft_gguf) == (named, mine if named else None)


@pytest.mark.parametrize("gate", ["width", "container", "decision", "wired"])
def test_a_sidecar_the_model_cannot_take_stays_out_of_its_entry(
        tmp_path, real_headers, monkeypatch, gate):
    """The drafter a quant's load finds in the repo's MTP/ pairs only on
    the rule a drafter in the scan pairs on: one of another hidden size,
    a DFlash container that cannot drive the model, a decision model, and
    a family with no MTP target wired leave the entry plain, a new one and
    a configured one sync-models --add-companions scans."""
    import gmlx.load.arch_table as arch_table
    import gmlx.load.decision as decision

    mtp = tmp_path / "unsloth__Qwen3.8-Flash-Next-GGUF" / "MTP"
    bools = None
    if gate == "decision":
        monkeypatch.setattr(decision, "DECISION_ARCHES",
                            decision.DECISION_ARCHES | {"qwen4exp"})
        bools = {"qwen4exp.attention.causal": False}
    if gate == "wired":
        monkeypatch.setattr(arch_table, "MTP_WIRED_MODEL_TYPES",
                            arch_table.MTP_WIRED_MODEL_TYPES - {"qwen4_exp"})
    quant, target = _flash_next_quant(tmp_path, bools=bools)
    if gate == "container":
        # Plain DFlash drives Muse Glimmer and gemma-4, not Flash-Next.
        sidecar = _gguf(mtp / "dflash-Qwen3.8-Flash-Next-Q8_0.gguf", "dflash",
                        {"dflash.embedding_length": 4096},
                        ("blk.0.attn_q_norm.weight",))
        assert disc.classify_gguf(sidecar).container == "dflash"
    else:
        sidecar = _nextn_sidecar(mtp / "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
                                 "qwen4exp", n_embd=2048 if gate == "width" else 4096)
    assert disc.classify_gguf(target).decision is (gate == "decision")
    assert disc.companion_drafter("qwen4_exp", target) == (
        None if gate in ("width", "container") else sidecar)
    assert _entry(_scan(quant), target) == (False, False, None)
    known = {target: ModelCfg(id="fn-iq4", path=target)}
    stats = {}
    spec = DiscoverSpec(dir=str(quant), recursive=False, pair_mmproj=True,
                        speculative="auto")
    assert disc.scan_dirs([spec], [str(quant)], known_paths=set(known),
                          known_models=known, stats=stats) == []
    assert stats["draft_pairs"] == {}


def test_a_drafter_a_configured_model_names_already_is_no_pair(
        tmp_path, monkeypatch):
    # A DFlash 2 drafter may replace a drafter of another kind, so only the
    # path tells that the one the entry names is this one.
    heads = {
        "Muse-Glimmer-30B-Q6_K_L.gguf": {
            "general.architecture": "muse-glimmer",
            "general.basename": "Muse-Glimmer", "general.size_label": "30B",
            "muse-glimmer.embedding_length": 6656},
        "Muse-Glimmer-30B-DFlash2-Q8_0.gguf": {
            "general.architecture": "dflash",
            "general.basename": "Muse-Glimmer-30B",
            "dflash.selector_top_k": 16, "dflash.embedding_length": 6656},
    }
    monkeypatch.setattr(disc, "classify_gguf", lambda path: disc._classify_meta(
        dict(heads[os.path.basename(path)]), basename=os.path.basename(path),
        path=path))
    root = _write(tmp_path, *heads)
    target = str(root / "Muse-Glimmer-30B-Q6_K_L.gguf")
    mc = ModelCfg(id="muse-30b", path=target,
                  draft_gguf=str(root / "Muse-Glimmer-30B-DFlash2-Q8_0.gguf"))
    spec = DiscoverSpec(dir=str(root), recursive=False, pair_mmproj=True,
                        speculative="auto")
    stats = {}
    disc.scan_dirs([spec], [str(root)], known_paths={target},
                   known_models={target: mc}, stats=stats)
    assert stats["draft_pairs"] == {}


def test_drafter_without_a_hidden_size_pairs_with_its_lone_target(
        tmp_path, monkeypatch):
    # A DSpark sidecar declares no hidden size, and its filename shares too
    # little with the target quant to pass the name test. The arch table plus
    # a single candidate still settle it (llama.cpp's own sidecar layout).
    def _f(path):
        name = os.path.basename(path)
        meta = ({"general.architecture": "deepseek4-dspark"}
                if "DSpark" in name else {"general.architecture": "deepseek4"})
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    root = _write(tmp_path, "DeepSeek-V4-Flash-0731-UD-IQ3_XXS.gguf",
                  "DeepSeek-V4-Flash-0731-DSpark-MXFP4-Q8_0.gguf")
    models = _scan(root)
    assert len(models) == 1
    assert models[0].draft_gguf.endswith("DSpark-MXFP4-Q8_0.gguf")


def test_drafter_unpaired_across_model_families(tmp_path, fake_classify):
    # A gemma4 assistant cannot draft for a qwen target: the arch table says
    # which model types each drafter arch serves.
    root = _write(tmp_path, "Qwen3.6-27B-Q4_K_S.gguf",
                  "gemma-4-31B-it-assistant.Q8_0.gguf")
    by_id = {m.id: m for m in _scan(root)}
    assert by_id["qwen3.6-27b-q4"].draft_gguf is None


def test_streamed_model_gets_no_drafter():
    # MTP needs a fully resident base, thus an over-RAM entry stays plain.
    mc = ModelCfg(id="m-q4", path="/m/M-Q4_K_M.gguf", stream="experts")
    target = disc.ClassifiedGguf("/m/M-Q4_K_M.gguf", "model", "muse-glimmer",
                                 False, "Q4_K_M", True, n_embd=6656)
    drafter = disc.ClassifiedGguf("/m/dflash-M-Q4_K_M.gguf", "drafter", "dflash",
                                  False, "Q4_K_M", False, n_embd=6656)
    assert disc._drafter_targets(drafter, [(mc, target)]) == []


def test_scan_adapter_not_standalone(tmp_path, monkeypatch, capsys):
    # The documented `adapter:` shape wants the adapter GGUF under model_dirs,
    # so the scan must announce-and-drop it, never register it as a chat model.
    def _f(path):
        name = os.path.basename(path).lower()
        meta = {"general.architecture": "qwen3"}
        if "lora" in name:
            meta["general.type"] = "adapter"
        return disc._classify_meta(meta, basename=os.path.basename(path),
                                    path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    root = _write(tmp_path, "base-Q4_K_M.gguf", "my-lora.gguf")
    models = _scan(root)
    assert [m.id for m in models] == ["base-q4"]
    assert "LoRA adapter - not a chat model" in capsys.readouterr().err


def test_scan_compact_codec_when_unique(tmp_path, fake_classify):
    # Distinct base codecs in one base -> each keeps the compact form, no clash.
    root = _write(tmp_path, "Llama-3.2-1B-Instruct-IQ2_M.gguf",
                  "Llama-3.2-1B-Instruct-IQ3_M.gguf",
                  "Llama-3.2-1B-Instruct-IQ4_M.gguf")
    ids = {m.id for m in _scan(root)}
    assert ids == {"llama-3.2-1b-instruct-iq2", "llama-3.2-1b-instruct-iq3",
                   "llama-3.2-1b-instruct-iq4"}


def test_scan_collision_uses_full_codec(tmp_path, fake_classify):
    # Two quants sharing a compact codec (both Q4*) -> full codec on BOTH, none bare.
    root = _write(tmp_path, "Qwen3.6-27B-Q4_K_S.gguf", "Qwen3.6-27B-Q4_K.gguf")
    ids = {m.id for m in _scan(root)}
    assert ids == {"qwen3.6-27b-q4-k-s", "qwen3.6-27b-q4-k"}
    assert "qwen3.6-27b" not in ids               # no asymmetric bare member


def test_scan_skips_non_first_shards(tmp_path, fake_classify):
    root = _write(tmp_path, "Big-Q6_K-00001-of-00002.gguf",
                  "Big-Q6_K-00002-of-00002.gguf")
    models = _scan(root)
    assert len(models) == 1                       # only the first shard is a model
    assert models[0].id == "big-q6"


def test_scan_dedupes_against_known(tmp_path, fake_classify):
    root = _write(tmp_path, "Qwen3.6-27B-Q4_K_S.gguf")
    spec = DiscoverSpec(dir=str(root))
    known_path = str(root / "Qwen3.6-27B-Q4_K_S.gguf")
    models = disc.scan_dirs([spec], [str(root)], known_paths={known_path})
    assert models == []                           # already configured -> skipped


def test_scan_dedupes_overlapping_roots(tmp_path, fake_classify):
    """`discover: [{dir: null}, {dir: <sub>}]` over overlapping roots used to
    register the same GGUF twice (x-q4 and x-q4-2), double-counting residency."""
    sub = tmp_path / "sub"
    sub.mkdir()
    _write(sub, "Qwen3.6-27B-Q4_K_S.gguf")
    specs = [DiscoverSpec(dir=str(tmp_path), recursive=True),
             DiscoverSpec(dir=str(sub), recursive=False)]
    models = disc.scan_dirs(specs, [str(tmp_path)])
    assert len(models) == 1
    assert len({m.path for m in models}) == 1


def test_scan_dedupes_repeated_model_dirs(tmp_path, fake_classify):
    """A `dir: null` spec resolving to overlapping model_dirs dedupes too."""
    sub = tmp_path / "sub"
    sub.mkdir()
    _write(sub, "Qwen3.6-27B-Q4_K_S.gguf")
    spec = DiscoverSpec(dir=None, recursive=True)
    models = disc.scan_dirs([spec], [str(tmp_path), str(sub)])
    assert len(models) == 1


def test_scan_multi_model_mmproj_prefix_match(tmp_path, fake_classify):
    root = _write(tmp_path, "alpha-vision-Q4_K.gguf", "beta-Q4_K.gguf",
                  "mmproj-alpha-vision-bf16.gguf")
    by_id = {m.id: m for m in _scan(root)}
    assert by_id["alpha-vision-q4"].mmproj is not None   # prefix-matched to alpha
    assert by_id["beta-q4"].mmproj is None


def test_scan_mmproj_not_paired_on_weak_prefix(tmp_path, fake_classify):
    # A named projector must really match - a bare "qwen" family overlap between a
    # Qwen2-VL projector and a Qwen3 chat model is not enough (the mis-pair bug).
    root = _write(tmp_path, "qwen3-chat-Q4_K_M.gguf", "gemma-foo-Q4_K_M.gguf",
                  "mmproj-Qwen2-VL-2B-Instruct-f16.gguf")
    by_id = {m.id: m for m in _scan(root)}
    assert all(m.mmproj is None for m in by_id.values())


# A projector at a repository root over one folder per quant (unsloth's
# layout) pairs into every quant below it.
_DS41_IQ2 = "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf"
_DS41_Q4 = "DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00008.gguf"


@pytest.fixture
def ds41_classify(monkeypatch):
    def _f(path):
        name = os.path.basename(path)
        meta = ({"general.architecture": "clip"} if name.startswith("mmproj")
                else {"general.architecture": "deepseek41",
                      "deepseek41.expert_count": 384})
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)


def _quant_tree(root, *quants, mmprojs=("mmproj-BF16.gguf", "mmproj-F16.gguf")):
    _write(root, *mmprojs)
    for name in quants:
        sub = root / ("UD-" + name.split("-UD-")[1].split("-")[0])
        sub.mkdir(exist_ok=True)
        _write(sub, name)
    return root


def test_root_mmproj_pairs_into_every_quant_folder_of_one_model(
        tmp_path, ds41_classify):
    root = _quant_tree(tmp_path, _DS41_IQ2, _DS41_Q4)
    models = _scan(root, recursive=True)
    assert sorted(os.path.basename(os.path.dirname(m.path)) for m in models) \
        == ["UD-IQ2_XXS", "UD-Q4_K_XL"]
    # the first projector in scan order wins, as beside a model
    assert all(m.mmproj == str(root / "mmproj-BF16.gguf") and m.mmproj_paired
               for m in models)


def test_root_mmproj_unpaired_when_a_quant_folder_holds_another_model(
        tmp_path, ds41_classify, capsys):
    other = "DeepSeek-V4.1-Flash-UD-Q4_K_XL-00001-of-00008.gguf"
    root = _quant_tree(tmp_path, _DS41_IQ2, other)
    models = _scan(root, recursive=True)
    assert len(models) == 2 and all(m.mmproj is None for m in models)
    assert "differ in name or arch" in capsys.readouterr().err


def test_named_root_mmproj_must_match_the_quants(tmp_path, ds41_classify):
    root = _quant_tree(tmp_path, _DS41_IQ2, _DS41_Q4,
                       mmprojs=("mmproj-Kimi-K2.7-BF16.gguf",))
    assert all(m.mmproj is None for m in _scan(root, recursive=True))


def _clip(basename, size, width=None, base=None):
    meta = {"general.architecture": "clip", "general.type": "mmproj",
            "general.basename": basename, "general.size_label": size}
    if width:
        meta["clip.vision.projection_dim"] = width
    if base:
        meta["general.base_model.0.name"] = base
    return meta


def _llm(arch, basename, size, name, width=None, base=None):
    meta = {"general.architecture": arch, "general.basename": basename,
            "general.size_label": size, "general.name": name}
    if width:
        meta[f"{arch}.embedding_length"] = width
    if base:
        meta["general.base_model.0.name"] = base
    return meta


# The header fields of real files: unsloth's two DeepSeek layouts, the
# Vision-Exp projector with the odd basename its conversion wrote, and
# projectors of one size over the quants of another size in their family.
# The last entry is the reason a sync prints, or None when it pairs.
_ROOT_MMPROJ_LAYOUTS = {
    "ds41": (_clip("DeepSeek-V4.1-Flash", "485M", 5120),
             {**_llm("deepseek41", "DeepSeek-V4.1-Flash", "748B-A16B",
                     "DeepSeek-V4.1-Flash-1017", 5120, "DeepSeek V4.1 Flash 1017"),
              "deepseek41.expert_count": 384},
             _DS41_IQ2, None),
    "vision-exp": (_clip("downloaded_cache_model_DeepSeek-V4-Flash", "466M", 4096),
                   {**_llm("deepseek4", "Deepseek-V4-Flash-Vision-Exp", "256x8.4B",
                           "Deepseek-V4-Flash-Vision-Exp", 4096,
                           "DeepSeek V4 Flash Vision Exp"),
                    "deepseek4.expert_count": 256},
                   "DeepSeek-V4-Flash-Vision-Exp-UD-IQ3_XXS-00001-of-00004.gguf",
                   None),
    "gemma-4-31B over 12B": (
        _clip("Gemma-4-31B-It", "576M", 5376, "Gemma 4 31B It"),
        _llm("gemma4", "Gemma-4-12B-It", "12B", "Gemma-4-12B-It", 3840,
             "Gemma 4 12b It"),
        "gemma-4-12b-it-Q6_K.gguf", "hidden size of 5376, the models below have 3840"),
    "gemma-4-E4B over E2B": (
        _clip("Gemma-4-E4B-It", "478M", 2560, "Gemma 4 E4B It"),
        _llm("gemma4", "Gemma-4-E2B-It", "4.6B", "Gemma-4-E2B-It", 1536,
             "Gemma 4 E2B It"),
        "gemma-4-E2B-it-UD-Q6_K_XL.gguf", "hidden size of 2560, the models below have 1536"),
    "Qwen3.6-27B over 35B-A3B": (
        _clip("Qwen3.6-27B", "461M", 5120, "Qwen3.6 27B"),
        _llm("qwen35moe", "Qwen3.6-35B-A3B", "35B-A3B", "Qwen3.6-35B-A3B", 2048,
             "Qwen3.6 35B A3B"),
        "Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf", "hidden size of 5120, the models below have 2048"),
    "audio-only projector over the quants": (
        {**_clip("Muse-Spark-Open", "1.1B", base="Muse Spark Open 816B A42B"),
         "clip.has_vision_encoder": False, "clip.has_audio_encoder": True,
         "clip.audio.projection_dim": 8192},
        _llm("muse-spark", "Muse-Spark-Open", "816B-A42B",
             "Muse-Spark-Open-816B-A42B", 8192, "Muse Spark Open 816B A42B"),
        "Muse-Spark-Open-816B-A42B-UD-Q2_K_XL-00001-of-00009.gguf", None),
    "one-word name": (_clip("SmolVLM2", "434M"),
                      _llm("llama", "SmolVLM2", "2.2B", "SmolVLM2 2.2B Instruct"),
                      "SmolVLM2-2.2B-Instruct-Q8_0.gguf", None),
    "gemma over llama": (_clip("gemma-3", "4B"),
                         _llm("llama", "Llama-3.2", "1B", "Llama 3.2 1B Instruct"),
                         "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
                         "its header names 'gemma-3-4b', not the models below"),
    "gemma 3 over gemma 2": (_clip("gemma-3", "4B"),
                             _llm("gemma2", "gemma-2", "9B", "Gemma 2 9b It"),
                             "gemma-2-9b-it-Q4_K_M.gguf",
                             "its header names 'gemma-3-4b', not the models below"),
}


@pytest.mark.parametrize("layout", sorted(_ROOT_MMPROJ_LAYOUTS))
def test_a_root_mmproj_pairs_only_with_the_model_its_header_names(
        tmp_path, monkeypatch, capsys, layout):
    """A projector above one model's quant folders pairs when its header
    and theirs give one hidden size and name one model, past their size
    words. A projector of another model, or of another size of the same
    family, stays unpaired."""
    mm_meta, model_meta, quant, why = _ROOT_MMPROJ_LAYOUTS[layout]

    def _f(path):
        name = os.path.basename(path)
        meta = mm_meta if name.startswith("mmproj") else model_meta
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, "mmproj-F16.gguf")
    (tmp_path / "q").mkdir()
    _write(tmp_path / "q", quant)
    models = _scan(tmp_path, recursive=True)
    assert [m.mmproj for m in models] == [
        None if why else str(tmp_path / "mmproj-F16.gguf")]
    err = capsys.readouterr().err
    assert ("mmproj unpaired" in err) is bool(why)
    assert why is None or why in err


_GEMMA4_31B = _llm("gemma4", "Gemma-4-31B-It", "31B", "Gemma-4-31B-It", 5376,
                   "Gemma 4 31B It")
_GEMMA4_E4B = _llm("gemma4", "Gemma-4-E4B-It", "7.5B", "Gemma-4-E4B-It", 2560,
                   "Gemma 4 E4B It")

_MUSE_AUDIO_MM, _MUSE, _MUSE_QUANT, _ = _ROOT_MMPROJ_LAYOUTS[
    "audio-only projector over the quants"]

# The header fields of real files: a projector beside one quant, the last
# entry the reason the scan prints, or None when it pairs.
# mys's LLaVA-1.5 7B. llama.cpp's older LLaVA converter writes CLIP's
# projection width and no general.type.
_LLAVA_MM = {"general.architecture": "clip", "clip.has_llava_projector": True,
             "general.name": "openai/clip-vit-large-patch14-336",
             "clip.vision.projection_dim": 768}
_LLAVA_7B = {"general.architecture": "llama", "general.name": "LLaMA v2",
             "llama.embedding_length": 4096, "llama.block_count": 32}

_SIBLING_MMPROJ_LAYOUTS = {
    "31B projector beside the 31B quant": (
        "mmproj-F16.gguf", _clip("Gemma-4-31B-It", "576M", 5376, "Gemma 4 31B It"),
        "gemma-4-31B-it-Q6_K.gguf", _GEMMA4_31B, None),
    "12B repository's projector beside the 31B quant": (
        "mmproj-F16.gguf", _clip("Gemma-4-12B-It", "52M", 3840, "Gemma 4 12B"),
        "gemma-4-31B-it-Q6_K.gguf", _GEMMA4_31B,
        "hidden size of 3840, gemma-4-31b-it-q6 has 5376"),
    "E2B projector beside the E4B quant": (
        "mmproj-gemma-4-E2B-it-bf16.gguf",
        _clip("Gemma-4-E2B-It", "476M", 1536, "Gemma 4 E2B It"),
        "gemma-4-E4B-it-Q6_K.gguf", _GEMMA4_E4B,
        "hidden size of 1536, gemma-4-e4b-it-q6 has 2560"),
    "audio-only projector beside the quant": (
        "mmproj-F16.gguf", _MUSE_AUDIO_MM, _MUSE_QUANT, _MUSE, None),
    "LLaVA-1.5 projector beside its quant": (
        "mmproj-model-f16.gguf", _LLAVA_MM, "ggml-model-q4_k.gguf", _LLAVA_7B,
        None),
}


@pytest.mark.parametrize("layout", sorted(_SIBLING_MMPROJ_LAYOUTS))
def test_an_mmproj_beside_a_model_pairs_only_at_its_hidden_size(
        tmp_path, monkeypatch, capsys, layout):
    """A projector beside one quant pairs with it when their headers give
    one hidden size, or the projector gives none, as an audio-only one does.
    A projector of another size of the family, generic or named close enough
    to match, stays unpaired."""
    mm_name, mm_meta, quant, model_meta, why = _SIBLING_MMPROJ_LAYOUTS[layout]

    def _f(path):
        name = os.path.basename(path)
        meta = mm_meta if name.startswith("mmproj") else model_meta
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, mm_name, quant)
    models = _scan(tmp_path)
    assert [m.mmproj for m in models] == [
        None if why else str(tmp_path / mm_name)]
    err = capsys.readouterr().err
    assert ("mmproj unpaired" in err) is bool(why)
    assert why is None or why in err


# The header fields of real files: a projector beside two quants of one
# model, named in prism-ml's repository and generic in unsloth's.
_SAME_MODEL_QUANTS = {
    "named, Ternary-Bonsai": (
        "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf",
        {"general.architecture": "clip", "general.type": "mmproj",
         "general.name": "Hf", "general.size_label": "461M",
         "clip.has_vision_encoder": True, "clip.vision.projection_dim": 5120},
        ("Ternary-Bonsai-2-27B-PQ2_0.gguf", "Ternary-Bonsai-2-27B-PTQ1_0.gguf"),
        {"general.architecture": "qwen35", "general.type": "model",
         "general.basename": "folded", "general.name": "Hf",
         "general.size_label": "27B", "qwen35.embedding_length": 5120}),
    "generic, Qwen3-VL-8B": (
        "mmproj-BF16.gguf",
        _clip("Qwen3-Vl-8B-Instruct", "576M", 4096, "Qwen3 VL 8B Instruct"),
        ("Qwen3-VL-8B-Instruct-Q4_K_M.gguf", "Qwen3-VL-8B-Instruct-Q8_0.gguf"),
        _llm("qwen3vl", "Qwen3-Vl-8B-Instruct", "8B", "Qwen3-Vl-8B-Instruct",
             4096, "Qwen3 VL 8B Instruct")),
}


@pytest.mark.parametrize("layout", sorted(_SAME_MODEL_QUANTS))
def test_an_mmproj_pairs_with_every_quant_of_its_model_beside_it(
        tmp_path, monkeypatch, capsys, layout):
    """A repository that keeps several quants of one model beside one
    projector: each quant pairs with it."""
    mm_name, mm_meta, quants, model_meta = _SAME_MODEL_QUANTS[layout]

    def _f(path):
        name = os.path.basename(path)
        meta = mm_meta if name == mm_name else model_meta
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, mm_name, *quants)
    models = _scan(tmp_path)
    assert sorted(os.path.basename(m.path) for m in models) == sorted(quants)
    assert [m.mmproj for m in models] == [str(tmp_path / mm_name)] * len(quants)
    assert "mmproj unpaired" not in capsys.readouterr().err


def test_named_mmprojs_of_two_sizes_pair_each_with_its_own_quant(
        tmp_path, monkeypatch, capsys):
    """gemma-4 E2B and E4B quants in one folder with their named projectors.
    Each projector's name also matches the other size's id, and each still
    pairs with its own size only."""
    metas = {
        "mmproj-gemma-4-E2B-it-bf16.gguf":
            _clip("Gemma-4-E2B-It", "476M", 1536, "Gemma 4 E2B It"),
        "mmproj-gemma-4-E4B-it-bf16.gguf":
            _clip("Gemma-4-E4B-It", "478M", 2560, "Gemma 4 E4B It"),
        "gemma-4-E2B-it-UD-Q8_K_XL.gguf":
            _llm("gemma4", "Gemma-4-E2B-It", "4.6B", "Gemma-4-E2B-It", 1536,
                 "Gemma 4 E2B It"),
        "gemma-4-E4B-it-Q6_K.gguf": _GEMMA4_E4B,
    }

    def _f(path):
        name = os.path.basename(path)
        return disc._classify_meta(metas[name], basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, *metas)
    got = {os.path.basename(m.path): os.path.basename(m.mmproj)
           for m in _scan(tmp_path)}
    assert got == {"gemma-4-E2B-it-UD-Q8_K_XL.gguf": "mmproj-gemma-4-E2B-it-bf16.gguf",
                   "gemma-4-E4B-it-Q6_K.gguf": "mmproj-gemma-4-E4B-it-bf16.gguf"}
    assert "mmproj unpaired" not in capsys.readouterr().err


def test_a_legacy_mmproj_beside_two_models_of_one_file_name_stays_unpaired(
        tmp_path, monkeypatch, capsys):
    """mys's LLaVA-1.5 7B and 13B both name their quants
    ggml-model-<quant>.gguf. A folder with a quant of each and the 7B's
    projector, which gives no hidden size: the quants' headers give two,
    so they are two models, and the projector stays unpaired."""
    metas = {
        "mmproj-model-f16.gguf": _LLAVA_MM,
        "ggml-model-q4_k.gguf": _LLAVA_7B,
        "ggml-model-q5_k.gguf": dict(_LLAVA_7B, **{
            "llama.embedding_length": 5120, "llama.block_count": 40}),
    }

    def _f(path):
        name = os.path.basename(path)
        return disc._classify_meta(metas[name], basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, *metas)
    assert [m.mmproj for m in _scan(tmp_path)] == [None, None]
    assert "mmproj unpaired (ambiguous; several models)" in \
        capsys.readouterr().err


def test_quants_beside_several_mmprojs_each_take_the_first_by_file_name(
        tmp_path, monkeypatch):
    """unsloth's repositories keep mmproj-BF16, -F16 and -F32 side by
    side. Each quant of the model takes mmproj-BF16.gguf."""
    mm_name, mm_meta, quants, model_meta = _SAME_MODEL_QUANTS[
        "generic, Qwen3-VL-8B"]
    mms = ("mmproj-F32.gguf", "mmproj-F16.gguf", mm_name)

    def _f(path):
        name = os.path.basename(path)
        meta = mm_meta if name in mms else model_meta
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, *mms, *quants)
    assert [m.mmproj for m in _scan(tmp_path)] == \
        [str(tmp_path / "mmproj-BF16.gguf")] * len(quants)


# The header fields of the LFM3 repositories, which keep one projector per
# quant beside the models.
def _lfm3_mm(name: str, vision: bool) -> dict:
    meta = {"general.architecture": "clip", "general.type": "mmproj",
            "general.name": f"LFM3 {name} 2B",
            "general.basename": f"LFM3-{name}", "general.size_label": "475M",
            "clip.has_audio_encoder": True,
            "clip.audio.projection_dim": 2048,
            "clip.audio.projector_type": "lfm3a"}
    if vision:
        meta.update({"clip.has_vision_encoder": True,
                     "clip.vision.projection_dim": 2048,
                     "clip.vision.projector_type": "lfm3vl"})
    return meta


def _lfm3_model(name: str) -> dict:
    return {"general.architecture": "lfm3", "general.type": "model",
            "general.name": f"LFM3 {name} 2B",
            "general.basename": f"LFM3-{name}", "general.size_label": "2B",
            "lfm3.embedding_length": 2048}


_LFM3_FOLDERS = {
    # name: (vision, projector quants shipped)
    "Omni": (True, ("BF16", "F16", "Q4_0", "Q4_K_M", "Q8_0")),
    "Audio": (False, ("BF16", "F16", "Q4_0", "Q4_K_M")),
}


def _lfm3_folder(tmp_path, monkeypatch, name, quants, bf16):
    import gmlx.load.dtypes as dtypes

    vision, _shipped = _LFM3_FOLDERS[name]
    monkeypatch.setattr(dtypes, "has_native_bfloat16", lambda: bf16)

    def _f(path):
        base = os.path.basename(path)
        meta = (_lfm3_mm(name, vision) if base.startswith("mmproj")
                else _lfm3_model(name))
        return disc._classify_meta(meta, basename=base, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    models = (f"LFM3-{name}-2B-Q4_K_M.gguf", f"LFM3-{name}-2B-Q8_0.gguf")
    _write(tmp_path, *models,
           *(f"mmproj-LFM3-{name}-2B-{q}.gguf" for q in quants))
    got = {os.path.basename(m.mmproj) for m in _scan(tmp_path)}
    assert len(got) == 1
    return got.pop()


@pytest.mark.parametrize("name", sorted(_LFM3_FOLDERS))
@pytest.mark.parametrize("bf16, want", [(True, "BF16"), (False, "F16")])
def test_lfm3_quants_pair_with_the_16_bit_projector_of_this_chip(
        tmp_path, monkeypatch, name, bf16, want):
    """Every quant of the model takes the BF16 projector on M3 and later,
    and the F16 one on M1 and M2."""
    got = _lfm3_folder(tmp_path, monkeypatch, name, _LFM3_FOLDERS[name][1],
                       bf16)
    assert got == f"mmproj-LFM3-{name}-2B-{want}.gguf"


@pytest.mark.parametrize("quants, want", [
    (("F16", "Q8_0"), "F16"),           # the other 16-bit type is next
    (("Q4_0", "Q4_K_M", "Q8_0"), "Q8_0"),
    (("Q4_0", "Q4_K_M"), "Q4_K_M"),
    (("Q4_0",), "Q4_0"),
])
def test_lfm3_quants_pair_with_the_best_projector_on_disk(
        tmp_path, monkeypatch, quants, want):
    """Without the chip's 16-bit projector, the other 16-bit one pairs,
    then Q8_0, Q4_K_M and Q4_0. Name order would give Q4_0 first."""
    got = _lfm3_folder(tmp_path, monkeypatch, "Omni", quants, True)
    assert got == f"mmproj-LFM3-Omni-2B-{want}.gguf"


def test_a_root_lfm3_projector_pairs_by_chip_into_the_quant_folders(
        tmp_path, monkeypatch):
    import gmlx.load.dtypes as dtypes

    monkeypatch.setattr(dtypes, "has_native_bfloat16", lambda: False)

    def _f(path):
        base = os.path.basename(path)
        meta = (_lfm3_mm("Omni", True) if base.startswith("mmproj")
                else _lfm3_model("Omni"))
        return disc._classify_meta(meta, basename=base, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, "mmproj-LFM3-Omni-2B-BF16.gguf",
           "mmproj-LFM3-Omni-2B-F16.gguf")
    for quant in ("Q4_K_M", "Q8_0"):
        (tmp_path / quant).mkdir()
        _write(tmp_path / quant, f"LFM3-Omni-2B-{quant}.gguf")
    models = _scan(tmp_path, recursive=True)
    assert [m.mmproj for m in models] == \
        [str(tmp_path / "mmproj-LFM3-Omni-2B-F16.gguf")] * 2


def test_another_family_keeps_name_order_on_every_chip(tmp_path, monkeypatch):
    """The by-chip order is LFM3's alone. A Qwen3-VL folder with BF16 and
    F16 projectors pairs the first by name on M1 and M2 too."""
    import gmlx.load.dtypes as dtypes

    monkeypatch.setattr(dtypes, "has_native_bfloat16", lambda: False)
    mm_name, mm_meta, quants, model_meta = _SAME_MODEL_QUANTS[
        "generic, Qwen3-VL-8B"]
    mms = ("mmproj-F32.gguf", "mmproj-F16.gguf", mm_name)

    def _f(path):
        name = os.path.basename(path)
        meta = mm_meta if name in mms else model_meta
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    _write(tmp_path, *mms, *quants)
    assert [m.mmproj for m in _scan(tmp_path)] == \
        [str(tmp_path / "mmproj-BF16.gguf")] * len(quants)


def _known(*paths):
    """``known_models`` for configured entries at ``paths``."""
    return {str(p): ModelCfg(id=f"m{i}", path=str(p))
            for i, p in enumerate(paths)}


def _scan_known(root, known):
    stats = {}
    spec = DiscoverSpec(dir=str(root), recursive=True, pair_mmproj=True,
                        speculative="auto")
    models = disc.scan_dirs([spec], [str(root)], known_paths=set(known),
                            known_models=known, stats=stats)
    return models, stats["mmproj_pairs"]


@pytest.mark.parametrize("configured", [False, True])
def test_root_mmproj_beside_a_model_stays_out_of_the_quant_folders(
        tmp_path, ds41_classify, configured):
    """A model beside the mmproj, scanned or in the config, takes it as a
    sibling; the quant folder below gets none."""
    root = _quant_tree(tmp_path, _DS41_Q4, mmprojs=("mmproj-BF16.gguf",))
    _write(root, _DS41_IQ2)
    beside, below = root / _DS41_IQ2, root / "UD-Q4_K_XL" / _DS41_Q4
    mm = str(root / "mmproj-BF16.gguf")
    if configured:
        models, pairs = _scan_known(root, _known(beside, below))
        assert models == [] and pairs == {"m0": mm}
    else:
        by_path = {m.path: m.mmproj for m in _scan(root, recursive=True)}
        assert by_path == {str(beside): mm, str(below): None}


def _qwen3vl_classify(monkeypatch):
    def _f(path):
        name = os.path.basename(path)
        meta = ({"general.architecture": "clip"} if name.startswith("mmproj")
                else {"general.architecture": "qwen3vl"})
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)


def test_generic_mmproj_beside_configured_quants_of_one_model_pairs_with_each(
        tmp_path, monkeypatch, capsys):
    """Two configured quants of a VLM and a generic mmproj that arrived
    later: each quant takes it."""
    _qwen3vl_classify(monkeypatch)
    root = _write(tmp_path, "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
                  "Qwen3-VL-8B-Instruct-Q8_0.gguf", "mmproj-BF16.gguf")
    known = _known(root / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
                   root / "Qwen3-VL-8B-Instruct-Q8_0.gguf")
    _models, pairs = _scan_known(root, known)
    assert pairs == {"m0": str(root / "mmproj-BF16.gguf"),
                     "m1": str(root / "mmproj-BF16.gguf")}
    assert "mmproj unpaired" not in capsys.readouterr().err


@pytest.mark.parametrize("chosen", [False, True])
def test_generic_mmproj_beside_configured_quants_of_two_models_says_why_it_stays_unpaired(
        tmp_path, monkeypatch, capsys, chosen):
    """Configured quants of two VLMs and a generic mmproj that arrived
    later: the scan cannot tell which model it belongs to, and says so,
    unless an entry names an mmproj already."""
    _qwen3vl_classify(monkeypatch)
    root = _write(tmp_path, "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
                  "Qwen3-VL-4B-Instruct-Q8_0.gguf", "mmproj-BF16.gguf")
    known = _known(root / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
                   root / "Qwen3-VL-4B-Instruct-Q8_0.gguf")
    if chosen:
        known[str(root / "Qwen3-VL-4B-Instruct-Q8_0.gguf")].mmproj = \
            "mmproj-BF16.gguf"
    _models, pairs = _scan_known(root, known)
    assert pairs == {}
    said = "mmproj unpaired (ambiguous; several models)" in \
        capsys.readouterr().err
    assert said is not chosen


def test_family_comment_matcher_takes_only_the_lines_discovery_writes(
        monkeypatch):
    written = [disc.family_comment(ModelCfg(id="m", path="/none.gguf",
                                            family="qwen3.6"))]
    monkeypatch.setattr(disc, "header_sampling", lambda p: {
        "temperature": 0.7, "min_p": 0.05, "repetition_penalty": 1.05})
    written += [disc.family_comment(ModelCfg(id="m", path="/none.gguf",
                                             family=f)) for f in ("glm", None)]
    assert written == ["sampling (qwen3.6): t=1 top_p=0.95 top_k=20",
                       "sampling (glm + gguf): t=0.7 top_p=0.95 min_p=0.05 rep=1.05",
                       "sampling (gguf): t=0.7 min_p=0.05 rep=1.05"]
    assert all(disc.is_family_comment(f"  # {w}\n") for w in written)
    for mine in ("# sampling: t=0.3", "# sampling (mine): t=0.3",
                 "# sampling (qwen3.6): t=1, as I serve it",
                 "# sampling (qwen3.6): t=1 top_p=0.95 top_k=20 # mine",
                 "#sampling (qwen3.6): t=1"):
        assert not disc.is_family_comment(mine), mine


def test_root_mmproj_unpaired_when_pair_mmproj_is_off(tmp_path, ds41_classify):
    root = _quant_tree(tmp_path, _DS41_IQ2, _DS41_Q4)
    models = _scan(root, recursive=True, pair_mmproj=False)
    assert len(models) == 2 and all(m.mmproj is None for m in models)


def test_scan_excludes_embedding_and_reranker(tmp_path, fake_classify):
    root = _write(tmp_path, "Qwen3-Embedding-0.6B-Q4_K_M.gguf",
                  "Qwen3-Reranker-0.6B-Q4_K_M.gguf", "real-chat-Q4_K_M.gguf")
    ids = {m.id for m in _scan(root)}
    assert ids == {"real-chat-q4"}                  # embedder/reranker not chat models


def test_scan_embedding_with_stray_mmproj_no_pairing(tmp_path, fake_classify):
    # The original bug: a lone embedding GGUF beside an unrelated projector.
    root = _write(tmp_path, "Qwen3-Embedding-0.6B-Q4_K_M.gguf",
                  "mmproj-Qwen2-VL-2B-Instruct-f16.gguf")
    assert _scan(root) == []                         # embedder excluded; nothing to pair


# scaffold_yaml - parses back through the loader
@pytest.mark.parametrize("peer", [True, False], ids=["peer", "no-peer"])
def test_scaffold_round_trips_through_build_config(monkeypatch, peer):
    import yaml
    monkeypatch.setattr(disc, "paired_mark_matters", lambda: peer)
    models = [
        ModelCfg(id="qwen3.6-27b", path="/models/qwen3.6-27b/m-Q4_K_S.gguf",
                 speculative=True),
        ModelCfg(id="gemma-e4b-vlm", path="/models/gemma/llm-Q6_K.gguf",
                 mmproj="/models/gemma/mmproj-bf16.gguf", mmproj_paired=True),
    ]
    text = disc.scaffold_yaml(models, model_dirs=["/models"])
    cfg = build_config(yaml.safe_load(text))
    assert set(cfg.models) == {"qwen3.6-27b", "gemma-e4b-vlm"}
    assert cfg.models["qwen3.6-27b"].speculative is True
    assert cfg.models["gemma-e4b-vlm"].mmproj.endswith("mmproj-bf16.gguf")
    # The scan paired it, and a config written beside a peer says so;
    # with no peer, which no split reads, the key is left out.
    assert cfg.models["gemma-e4b-vlm"].mmproj_paired is peer
    assert ("mmproj_paired" in text) is peer
    assert not cfg.models["qwen3.6-27b"].mmproj_paired
    # Paths rendered relative to the model_dirs root.
    assert cfg.models["qwen3.6-27b"].path == "qwen3.6-27b/m-Q4_K_S.gguf"


@pytest.mark.parametrize("auto", [False, True])
def test_scaffold_writes_a_paired_drafter(auto):
    # A drafter that a scan paired with no key asking for it (auto) is one
    # a load may leave out, and the entry it writes keeps it so.
    import yaml
    models = [ModelCfg(id="muse-glimmer-30b-q4",
                       path="/models/muse/m-Q4_K_M.gguf",
                       draft_gguf="/models/muse/dflash-m-Q4_K_M.gguf",
                       speculative=True, speculative_auto=auto)]
    text = disc.scaffold_yaml(models, model_dirs=["/models"])
    cfg = build_config(yaml.safe_load(text))
    mc = cfg.models["muse-glimmer-30b-q4"]
    assert mc.draft_gguf == "muse/dflash-m-Q4_K_M.gguf"
    # The drafter key turns it on at load.
    assert mc.speculative is mc.speculative_auto is auto
    entry = disc.model_to_entry(models[0], ["/models"])
    assert entry.get("speculative") == ("auto" if auto else None)
    # no live `speculative` key: the drafter key alone turns it on
    assert not [ln for ln in text.splitlines() if ln.strip() == "speculative: true"]


def test_scaffold_anchors_relative_model_dirs(tmp_path, monkeypatch):
    # A cwd-relative root would resolve against the SERVER's cwd later (launchd
    # runs at /), silently serving zero models - the scaffold anchors it. `~`
    # and `$VAR` forms stay verbatim (they expand at load, portably).
    monkeypatch.chdir(tmp_path)
    text = disc.scaffold_yaml([], model_dirs=["models", "~/m", "/abs/dir"])
    roots = [ln.strip()[2:] for ln in text.splitlines()
             if ln.strip().startswith("- ")]
    assert roots[0] == os.path.join(os.getcwd(), "models")
    assert os.path.isabs(roots[0])
    assert roots[1] == "~/m"
    assert roots[2] == "/abs/dir"


def test_scaffold_empty_is_valid():
    import yaml
    text = disc.scaffold_yaml([], model_dirs=["~/llm/gguf"])
    cfg = build_config(yaml.safe_load(text))     # must not raise
    assert cfg.models == {}
    # No generated profile / defaults.profile - the family base layer is the
    # default sampling now; the profiles section is documentation only.
    assert cfg.profiles == {}
    assert cfg.defaults.profile is None
    # Default scaffold ships the prompt cache on (disk tier off).
    assert cfg.cache["enabled"] is True


def test_scaffold_family_comments_above_entry():
    """Detected families render as a comment line above the entry with the
    model-card base sampling; an unknown family renders no comment."""
    models = [
        ModelCfg(id="qw", path="/m/qw.gguf", family="qwen3.6"),
        ModelCfg(id="gm", path="/m/gm.gguf", family="gemma"),
        ModelCfg(id="mystery", path="/m/x.gguf"),
    ]
    text = disc.scaffold_yaml(models, model_dirs=["/m"])
    assert "  # sampling (qwen3.6): t=1 top_p=0.95 top_k=20\n  qw:\n" in text
    assert "  # sampling (gemma): t=1 top_p=0.95 top_k=64\n  gm:\n" in text
    assert "  mystery:\n" in text                # no family -> bare key


def test_scaffold_is_values_only():
    """The file holds the header, the chosen values and the model entries. It
    carries no commented-out keys, and its header links the key reference."""
    import re
    models = [ModelCfg(id="qw", path="/m/qw.gguf", family="qwen3.6")]
    text = disc.scaffold_yaml(models, model_dirs=["/m"])
    assert disc.CONFIG_DOCS_URL in text.splitlines()[1]
    key_rx = re.compile(r"^ *# *(- |[A-Za-z0-9_.-]+: )")
    assert not [ln for ln in text.splitlines() if key_rx.match(ln)]


def test_scaffold_emits_rerank_when_set():
    import yaml
    text = disc.scaffold_yaml([], model_dirs=["/m"],
                              embeddings="qwen3-embed-0.6b",
                              rerank="qwen3-rerank-0.6b")
    cfg = build_config(yaml.safe_load(text))
    assert cfg.embeddings == "qwen3-embed-0.6b"
    assert cfg.rerank == "qwen3-rerank-0.6b"


def test_find_retrieval_models_filters_to_decoder_archs(monkeypatch):
    """Only decoder-arch (supported) embedder / reranker GGUFs are returned; chat
    models and encoder-arch retrieval GGUFs are dropped."""
    from gmlx.load.discovery import ClassifiedGguf
    files = {
        "/m/qwen3-embed.gguf":
            ClassifiedGguf("/m/qwen3-embed.gguf", "embedding", "qwen3", False, "Q8_0", False),
        "/m/qwen3-rerank.gguf":
            ClassifiedGguf("/m/qwen3-rerank.gguf", "reranker", "qwen3", False, "Q8_0", False),
        "/m/bge-m3.gguf":            # encoder arch - not decoder-servable
            ClassifiedGguf("/m/bge-m3.gguf", "embedding", "bert", False, "Q8_0", False),
        "/m/chat.gguf":              # a plain chat model - not retrieval
            ClassifiedGguf("/m/chat.gguf", "model", "llama", False, "Q4_K_M", True),
    }
    monkeypatch.setattr(disc, "_iter_gguf_files", lambda root, recursive: list(files))
    monkeypatch.setattr(disc, "classify_gguf", lambda p: files[p])
    monkeypatch.setattr(disc, "supported_arches", lambda: {"qwen3", "llama"})

    emb, rr = disc.find_retrieval_models(["/m"])
    assert [c.path for c in emb] == ["/m/qwen3-embed.gguf"]
    assert [c.path for c in rr] == ["/m/qwen3-rerank.gguf"]


def test_find_retrieval_models_surfaces_supported_encoder(monkeypatch):
    """An encoder embedder we CAN build (gemma-embedding, now in supported_arches)
    is surfaced; an encoder we can't (bert) is still dropped."""
    from gmlx.load.discovery import ClassifiedGguf
    files = {
        "/m/egemma.gguf":
            ClassifiedGguf("/m/egemma.gguf", "embedding", "gemma-embedding",
                           False, "Q8_0", False),
        "/m/bge-m3.gguf":            # encoder arch we can't build -> dropped
            ClassifiedGguf("/m/bge-m3.gguf", "embedding", "bert", False, "Q8_0", False),
    }
    monkeypatch.setattr(disc, "_iter_gguf_files", lambda root, recursive: list(files))
    monkeypatch.setattr(disc, "classify_gguf", lambda p: files[p])
    monkeypatch.setattr(disc, "supported_arches", lambda: {"gemma-embedding"})

    emb, rr = disc.find_retrieval_models(["/m"])
    assert [c.path for c in emb] == ["/m/egemma.gguf"]
    assert rr == []


def test_scaffold_disk_cache_writes_active_block():
    """`init --disk-cache` emits a live cache block (enabled + SSD tier), not comments."""
    import yaml
    text = disc.scaffold_yaml([], model_dirs=["~/llm/gguf"], disk_cache=True)
    cfg = build_config(yaml.safe_load(text))     # must not raise
    assert cfg.cache["enabled"] is True
    assert cfg.cache["disk"]["path"].endswith("gmlx/apc")


def test_scaffold_default_enables_cache_disk_off():
    """The default scaffold ships the prompt cache on and the disk tier off."""
    import yaml
    text = disc.scaffold_yaml([], model_dirs=["~/llm/gguf"])
    cfg = build_config(yaml.safe_load(text))
    assert cfg.cache == {"enabled": True}


# model_to_entry - the per-model dict `sync-models` splices into a config
def test_model_to_entry_relative_path_only():
    mc = ModelCfg(id="qwen", path="/models/sub/qwen-Q4_K_S.gguf")
    assert disc.model_to_entry(mc, ["/models"]) == {"path": "sub/qwen-Q4_K_S.gguf"}


def test_model_to_entry_includes_mmproj_and_speculative():
    mc = ModelCfg(id="g", path="/models/llm-Q6_K.gguf",
                  mmproj="/models/mmproj-bf16.gguf", speculative=True)
    assert disc.model_to_entry(mc, ["/models"]) == {
        "path": "llm-Q6_K.gguf",
        "mmproj": "mmproj-bf16.gguf",
        "speculative": True,
    }


@pytest.mark.parametrize("peer", [True, False], ids=["peer", "no-peer"])
def test_model_to_entry_marks_an_mmproj_the_scan_paired(tmp_path, monkeypatch, peer):
    """The mark a split under cluster: always reads outlives the write on
    a Mac with a peer paired, and the config written loads with it. With
    no peer the entry leaves it out, so a release that does not know the
    key loads the config."""
    from gmlx.config import build_config, resolve_model

    monkeypatch.setattr(disc, "paired_mark_matters", lambda: peer)

    for name in ("llm-Q6_K.gguf", "mmproj-bf16.gguf"):
        (tmp_path / name).write_bytes(b"")
    d = str(tmp_path)
    mc = ModelCfg(id="g", path=f"{d}/llm-Q6_K.gguf",
                  mmproj=f"{d}/mmproj-bf16.gguf", mmproj_paired=True)
    entry = disc.model_to_entry(mc, [d])
    want = {"path": "llm-Q6_K.gguf", "mmproj": "mmproj-bf16.gguf"}
    assert entry == ({**want, "mmproj_paired": True} if peer else want)
    cfg = build_config({"server": {"model_dirs": [d]}, "models": {"g": entry}})
    assert resolve_model("g", cfg).mmproj_paired is peer


def test_the_paired_mark_is_written_only_beside_a_paired_peer(tmp_path, monkeypatch):
    """paired_mark_matters reads this Mac's pairing store: none, or a
    damaged one, writes no mark."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert not disc.paired_mark_matters()
    home = tmp_path / "gmlx" / "cluster"
    home.mkdir(parents=True)
    (home / "peers.json").write_text("{not json")
    assert not disc.paired_mark_matters()


def test_model_to_entry_draft_gguf_implies_speculative():
    # `draft_gguf` turns speculative decoding on by itself, so the entry keeps
    # no second `speculative` key.
    mc = ModelCfg(id="g", path="/models/llm-Q6_K.gguf",
                  draft_gguf="/models/dflash-llm-Q4_K_M.gguf", speculative=True)
    assert disc.model_to_entry(mc, ["/models"]) == {
        "path": "llm-Q6_K.gguf",
        "draft_gguf": "dflash-llm-Q4_K_M.gguf",
    }


def test_model_to_entry_absolute_when_outside_model_dirs():
    mc = ModelCfg(id="x", path="/elsewhere/x-Q4_0.gguf")
    assert disc.model_to_entry(mc, ["/models"]) == {"path": "/elsewhere/x-Q4_0.gguf"}


def test_model_to_entry_hf_ref_passthrough():
    mc = ModelCfg(id="x", path="hf:org/repo/x-Q4_K_M.gguf")
    assert disc.model_to_entry(mc, ["/models"]) == {
        "path": "hf:org/repo/x-Q4_K_M.gguf"}


# scan_hf_cache - emit portable hf: entries from a (monkeypatched) HF cache
def _repo(repo_id, files, *, refs=("main",), repo_type="model"):
    # SimpleNamespace is unhashable, so model the cache structure with plain lists
    # (the scanner only iterates repos / revisions / files - never set-membership).
    from types import SimpleNamespace
    rev = SimpleNamespace(
        refs=frozenset(refs), commit_hash="cafef00d", last_modified=1.0,
        snapshot_path=f"/cache/{repo_id}",
        files=[SimpleNamespace(file_name=fn, file_path=f"/cache/{repo_id}/{fn}")
               for fn in files])
    return SimpleNamespace(repo_id=repo_id, repo_type=repo_type, revisions=[rev])


def _fake_scan(monkeypatch, repos):
    import huggingface_hub
    from types import SimpleNamespace
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir",
                        lambda: SimpleNamespace(repos=list(repos)))

    def _classify(path):
        import os
        name = os.path.basename(path).lower()
        meta = ({"general.architecture": "clip"} if name.startswith("mmproj")
                else {"general.architecture": "qwen35"})    # supported, non-MTP
        return disc._classify_meta(meta, basename=os.path.basename(path), path=path)

    monkeypatch.setattr(disc, "classify_gguf", _classify)


def test_scan_hf_cache_emits_hf_ref(monkeypatch):
    _fake_scan(monkeypatch, [_repo("org/Model-GGUF", ["model-Q4_K_M.gguf"])])
    models = disc.scan_hf_cache()
    assert len(models) == 1
    assert models[0].id == "model-q4"
    assert models[0].path == "hf:org/Model-GGUF/model-Q4_K_M.gguf"


def test_scan_hf_cache_pairs_mmproj(monkeypatch):
    _fake_scan(monkeypatch, [
        _repo("org/VLM-GGUF", ["llm-Q4_K_M.gguf", "mmproj-F16.gguf"])])
    models = disc.scan_hf_cache()
    assert len(models) == 1                         # mmproj is a companion
    assert models[0].path == "hf:org/VLM-GGUF/llm-Q4_K_M.gguf"
    assert models[0].mmproj == "hf:org/VLM-GGUF/mmproj-F16.gguf"


def test_scan_hf_cache_non_main_revision_suffix(monkeypatch):
    _fake_scan(monkeypatch, [
        _repo("org/Old-GGUF", ["old-Q4_K_M.gguf"], refs=("v1",))])
    models = disc.scan_hf_cache()
    assert models[0].path == "hf:org/Old-GGUF/old-Q4_K_M.gguf@v1"


def test_scan_hf_cache_first_shard_only(monkeypatch):
    _fake_scan(monkeypatch, [_repo("org/Big-GGUF", [
        "big-Q6_K-00001-of-00002.gguf", "big-Q6_K-00002-of-00002.gguf"])])
    models = disc.scan_hf_cache()
    assert len(models) == 1
    assert models[0].path == "hf:org/Big-GGUF/big-Q6_K-00001-of-00002.gguf"


def test_scan_hf_cache_dedupes_known_refs(monkeypatch):
    _fake_scan(monkeypatch, [_repo("org/Model-GGUF", ["model-Q4_K_M.gguf"])])
    models = disc.scan_hf_cache(
        known_refs={"hf:org/Model-GGUF/model-Q4_K_M.gguf"})
    assert models == []


def test_scan_hf_cache_skips_non_model_repos(monkeypatch):
    _fake_scan(monkeypatch, [
        _repo("org/Dataset", ["d-Q4_K_M.gguf"], repo_type="dataset")])
    assert disc.scan_hf_cache() == []


def _cache_snapshot(repo_id, sha):
    """The snapshot folder of ``repo_id`` at commit ``sha`` in the scratch
    Hugging Face cache, with ``main`` pointing at it."""
    from pathlib import Path

    from huggingface_hub import constants

    root = Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(sha)
    return root / "snapshots" / sha


@pytest.fixture
def scratch_hf_cache(empty_hf_cache, monkeypatch):
    """The scratch Hugging Face cache, which the cache scan reads too."""
    import huggingface_hub
    from huggingface_hub import constants

    # The scanner read the cache folder at import: point it at the scratch one.
    scan = huggingface_hub.scan_cache_dir
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir",
                        lambda: scan(constants.HF_HUB_CACHE))


_BOLT, _BOLT_SIB = "nvidia/Nemotron-3.5-Bolt-GGUF", "nvidia/Nemotron-3.5-Bolt-LiLiCorr-GGUF"
_BOLT_NAME, _BOLT_DRAFTER = ("Nemotron-3.5-Bolt-Q4_K_M.gguf",
                             "Nemotron-3.5-Bolt-LiLiCorr-Q8_0.gguf")


def _cached_bolt(sha="a" * 40):
    """A headless Nemotron-H MoE in the scratch cache."""
    return _gguf(_cache_snapshot(_BOLT, sha) / _BOLT_NAME, "nemotron_h_moe",
                 {"nemotron_h_moe.block_count": 2,
                  "nemotron_h_moe.embedding_length": 4096})


def _cached_bolt_drafter(sha):
    """Its LiLiCorr drafter in the sibling repo, cached at commit ``sha``."""
    return _gguf(_cache_snapshot(_BOLT_SIB, sha) / _BOLT_DRAFTER, "dflash",
                 {"dflash.embedding_length": 4096},
                 ("lilicorr.head.weight", "blk.0.attn_q.weight"))


@pytest.mark.parametrize("layout", ["beside", "mtp-folder", "sibling-repo"])
def test_an_hf_cache_scan_names_the_drafter_by_hf_ref(
        real_headers, scratch_hf_cache, layout):
    """init --from-hf-cache, the init wizard and sync-models write a drafter
    in the Hugging Face cache as the `hf:` ref they write the model as, in
    the model's snapshot or in a marked sibling repo, so the entry outlives
    the snapshot path. A model or drafter in a repo subfolder keeps the
    folder in its ref. Each ref resolves to the file."""
    from gmlx.config import resolve_path

    if layout == "sibling-repo":
        target = _cached_bolt()
        drafter = _cached_bolt_drafter("b" * 40)
        refs = (f"hf:{_BOLT}/{_BOLT_NAME}", f"hf:{_BOLT_SIB}/{_BOLT_DRAFTER}")
    else:
        repo = "unsloth/Qwen3.8-Flash-Next-GGUF"
        snap = _cache_snapshot(repo, "c" * 40)
        if layout == "beside":
            name, dname = "Qwen3.8-Flash-Next-UD-IQ4_XS.gguf", "Qwen3.8-Flash-Next-MTP.gguf"
            drafter = _flash_next_drafter(snap / dname, "qwen4exp-mtp")
        else:
            name = "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS.gguf"
            dname = "MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"
            drafter = _flash_next_drafter(snap / dname, "qwen4exp")
        target = _flash_next(snap / name)
        refs = (f"hf:{repo}/{name}", f"hf:{repo}/{dname}")
    (mc,) = disc.scan_hf_cache()
    assert (mc.path, mc.draft_gguf, mc.speculative) == (*refs, True)
    assert disc.model_to_entry(mc, [])["draft_gguf"] == refs[1]
    assert [os.path.realpath(resolve_path(r, [])) for r in refs] == [
        os.path.realpath(target), os.path.realpath(drafter)]


def test_run_loads_main_of_a_sibling_drafter_cached_at_two_commits(
        real_headers, scratch_hf_cache):
    """A LiLiCorr drafter cached only at an older commit, where main holds
    no drafter, loads in `gmlx run`. Once main's copy is cached too, run
    loads that one, the file the cache scan names by ref, where it took the
    older commit's."""
    from gmlx.commands import cli
    from gmlx.config import resolve_path

    target = _cached_bolt()
    old = _cached_bolt_drafter("1" * 40)
    newer = _cache_snapshot(_BOLT_SIB, "f" * 40)
    newer.mkdir(parents=True)
    (newer / "README.md").write_text("x")
    assert cli._companion_drafter(target) == old
    new = _cached_bolt_drafter("f" * 40)
    (mc,) = disc.scan_hf_cache()
    assert mc.draft_gguf == f"hf:{_BOLT_SIB}/{_BOLT_DRAFTER}"
    assert cli._companion_drafter(target) == new
    assert os.path.realpath(resolve_path(mc.draft_gguf, [])) == os.path.realpath(new)


def test_an_hf_cache_scan_pins_a_drafter_cached_only_at_another_commit(
        real_headers, scratch_hf_cache):
    """A LiLiCorr drafter cached only at a commit main does not name is
    written as an `hf:` ref pinned to that commit, the file `gmlx run`
    loads, so the entry does not hold a snapshot path."""
    from gmlx.commands import cli
    from gmlx.config import resolve_path

    target = _cached_bolt()
    old = _cached_bolt_drafter("1" * 40)
    newer = _cache_snapshot(_BOLT_SIB, "f" * 40)
    newer.mkdir(parents=True)
    (newer / "README.md").write_text("x")
    ref = f"hf:{_BOLT_SIB}/{_BOLT_DRAFTER}@{'1' * 40}"
    (mc,) = disc.scan_hf_cache()
    assert (mc.draft_gguf, mc.speculative) == (ref, True)
    assert disc.model_to_entry(mc, [])["draft_gguf"] == ref
    assert cli._companion_drafter(target) == old
    assert os.path.realpath(resolve_path(ref, [])) == os.path.realpath(old)


# header_meta - the two-tier (memo + JSON) header cache behind family
# detection and run/chat MTP auto-detection.
@pytest.fixture()
def _hm(monkeypatch, tmp_path):
    """Isolated caches: fresh memo/disk state, XDG cache under tmp_path, and a
    counting _read_header stub returning a gemma4 model header."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)
    calls = {"n": 0}

    def _fake_read(path):
        calls["n"] += 1
        c = disc._classify_meta(
            {"general.architecture": "gemma4"},
            basename=os.path.basename(path), path=path)
        return c, "Gemma 4 12B It", {}

    monkeypatch.setattr(disc, "_read_header", _fake_read)
    return calls


def test_header_meta_missing_file_is_silent(tmp_path, capsys):
    assert disc.header_meta(str(tmp_path / "absent.gguf")) is None
    assert capsys.readouterr().err == ""


def test_header_meta_reads_and_memoizes(_hm, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    meta = disc.header_meta(str(f))
    assert meta == {"arch": "gemma4", "name": "Gemma 4 12B It",
                    "kind": "model", "mtp": False, "sampling": {},
                    "drafter_kind": None, "declared": [],
                    "speech_checkpoint": None, "decision": False,
                    "n_embd": None, "container": None}
    disc.header_meta(str(f))
    assert _hm["n"] == 1                         # second hit is the memo


def test_header_meta_disk_cache_survives_new_process(_hm, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    disc.header_meta(str(f))
    assert _hm["n"] == 1
    # Simulate a new process: drop the memo, keep the JSON on disk.
    disc._HEADER_MEMO.clear()
    disc._HEADER_DISK = None
    meta = disc.header_meta(str(f))
    assert meta["arch"] == "gemma4"
    assert _hm["n"] == 1                         # stat-only, no re-read


def test_header_meta_invalidates_on_mtime_size_change(_hm, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    disc.header_meta(str(f))
    disc._HEADER_MEMO.clear()
    disc._HEADER_DISK = None
    f.write_bytes(b"xy")                         # size change
    disc.header_meta(str(f))
    assert _hm["n"] == 2


def test_no_test_writes_the_header_cache_of_the_user_running_the_suite():
    """The suite runs with a cache folder of its own (conftest.py), so the
    header-meta cache that every scan of a test writes lands there, out of
    the home folder of the user running it."""
    home = os.path.realpath(os.path.expanduser("~"))
    got = os.path.realpath(disc._header_cache_path())
    assert not (got + os.sep).startswith(home + os.sep), got


def test_header_meta_unreadable_is_silent_none(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)

    def _boom(path):
        raise ValueError("not a gguf")

    monkeypatch.setattr(disc, "_read_header", _boom)
    f = tmp_path / "junk.gguf"
    f.write_bytes(b"junk")
    assert disc.header_meta(str(f)) is None
    assert capsys.readouterr().err == ""


def test_header_meta_corrupt_disk_cache_ignored(_hm, tmp_path):
    p = tmp_path / "xdg" / "gmlx" / "header-meta.json"
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    assert disc.header_meta(str(f))["arch"] == "gemma4"


def test_scan_pairs_llamacpp_default_mmproj_name(tmp_path, fake_classify):
    """llama.cpp's conversion default mmproj-model-f16.gguf leaves a residual
    core of 'model' - a generic projector, pairing to the sole model."""
    root = _write(tmp_path, "llava-v1.6-7b-Q4_K_S.gguf",
                  "mmproj-model-f16.gguf")
    models = _scan(root)
    assert len(models) == 1
    assert models[0].mmproj.endswith("mmproj-model-f16.gguf")


# MTP wiring gate + memory-fit placement (over-RAM models)
def test_expert_count_sets_moe():
    c = _classify({"general.architecture": "qwen35moe",
                   "qwen35moe.expert_count": 128}, "m-Q4_K_M.gguf")
    assert c.moe is True


def test_dense_model_not_moe():
    c = _classify({"general.architecture": "qwen35"}, "m-Q4_K_M.gguf")
    assert c.moe is False


def _classify_as(arch, extra=None):
    """A classify_gguf stand-in returning one fixed arch (plus extra KV)."""
    def _f(path):
        meta = {"general.architecture": arch, **(extra or {})}
        return disc._classify_meta(meta, basename=os.path.basename(path),
                                   path=path)
    return _f


def test_scan_mtp_head_on_unwired_arch_stays_plain(tmp_path, monkeypatch, capsys):
    # GLM-5.2: an MTP/nextn head in the GGUF, but no MTP target class wired for
    # glm-dsa -> `speculative: true` would fail at load, so it must stay off.
    monkeypatch.setattr(disc, "classify_gguf", _classify_as(
        "glm-dsa", {"glm-dsa.nextn_predict_layers": 1,
                    "glm-dsa.expert_count": 160}))
    root = _write(tmp_path, "GLM-5.2-UD-IQ3_XXS.gguf")
    models = _scan(root)
    assert models[0].speculative is False
    assert "faster-replies head present but not wired" in capsys.readouterr().err


def test_scan_wired_mtp_arch_keeps_speculative(tmp_path, monkeypatch):
    monkeypatch.setattr(disc, "classify_gguf", _classify_as(
        "hy_v3", {"hy_v3.nextn_predict_layers": 1, "hy_v3.expert_count": 64}))
    root = _write(tmp_path, "Hy3-IQ4_XS.gguf")
    models = _scan(root)
    assert models[0].speculative is True
    assert models[0].stream is None               # tiny file: fits in RAM


def test_scan_overram_moe_streams_experts_and_drops_mtp(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(disc, "classify_gguf", _classify_as(
        "hy_v3", {"hy_v3.nextn_predict_layers": 1, "hy_v3.expert_count": 64}))
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: 100 * 10**9)
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: 200 * 10**9)
    root = _write(tmp_path, "Hy3-IQ4_XS.gguf")
    m = _scan(root)[0]
    assert m.stream == "experts"
    assert m.speculative is False                 # MTP needs a resident base
    err = capsys.readouterr().err
    assert "larger than memory" in err and "faster replies off" in err


def test_the_stream_mark_is_keyed_on_the_resident_budget(tmp_path, monkeypatch):
    """The mark forces streaming, so a MoE under the installer's budget gets
    none, even when it is over 0.8 x RAM; without Metal, 0.8 x RAM stands in."""
    monkeypatch.setattr(disc, "classify_gguf", _classify_as(
        "hy_v3", {"hy_v3.expert_count": 64}))
    monkeypatch.setattr(disc, "_physmem_bytes", lambda: 128 * 10**9)
    import gmlx.device as dev
    monkeypatch.setattr(dev, "stream_budget_bytes", lambda: 108 * 10**9)
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: 105 * 10**9)
    root = _write(tmp_path, "Hy3-IQ4_XS.gguf")
    assert _scan(root)[0].stream is None          # over 0.8 x RAM, under budget
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: 110 * 10**9)
    assert _scan(root)[0].stream == "experts"
    monkeypatch.setattr(dev, "stream_budget_bytes", lambda: None)
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: 105 * 10**9)
    assert _scan(root)[0].stream == "experts"     # no Metal: 0.8 x 128 GB

    def broken():
        raise RuntimeError("[metal::Device] Unable to load device")

    monkeypatch.setattr(dev, "stream_budget_bytes", broken)
    assert _scan(root)[0].stream == "experts"     # a Metal error: the same


def _moe_with_mtp_block(path, expert_floats=4096, mtp_floats=2048):
    """A GGUF with one trunk expert stack and one NextN/MTP block."""
    import numpy as np
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "hy_v3")
    w.add_uint32("hy_v3.block_count", 2)
    w.add_uint32("hy_v3.nextn_predict_layers", 1)
    w.add_uint32("hy_v3.expert_count", 4)
    w.add_tensor("blk.0.ffn_gate_exps.weight",
                 np.zeros(expert_floats, dtype=np.float32))
    w.add_tensor("blk.1.attn_q.weight", np.zeros(mtp_floats, dtype=np.float32))
    w.add_tensor("blk.1.nextn.eh_proj.weight",
                 np.zeros(mtp_floats, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return 4 * expert_floats


def test_the_stream_mark_compares_thetext_tensor_bytes(tmp_path, monkeypatch):
    """The installer compares the loaded text tower with its budget, so the
    mark leaves out the MTP block and the metadata the file carries."""
    monkeypatch.setattr(disc, "classify_gguf", _classify_as(
        "hy_v3", {"hy_v3.expert_count": 64}))
    path = tmp_path / "Hy3-IQ4_XS.gguf"
    text = _moe_with_mtp_block(path)
    assert disc.text_tensor_bytes(str(path)) == text
    assert os.path.getsize(path) > text + 16384      # MTP block + metadata
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: text + 1)
    assert _scan(tmp_path)[0].stream is None      # over by file, under by text
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: text - 1)
    assert _scan(tmp_path)[0].stream == "experts"


def _moe_with_table(path, table_rows=4096, expert_floats=1024):
    """A deepseek41 GGUF with one engram table and one expert stack."""
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFWriter

    w = GGUFWriter(str(path), "deepseek41")
    w.add_uint32("deepseek41.block_count", 2)
    w.add_uint32("deepseek41.expert_count", 4)
    w.add_tensor("blk.1.engram_embd.weight",
                 np.ones((table_rows, 33), np.int8),
                 raw_dtype=GGMLQuantizationType.I8)
    w.add_tensor("blk.0.ffn_gate_exps.weight",
                 np.zeros(expert_floats, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return table_rows * 33, 4 * expert_floats


def test_a_table_that_brings_the_model_under_the_budget_gets_no_mark(
        tmp_path, monkeypatch):
    """A MoE over the budget whose lookup table alone brings it under
    loads with the table read from the file and its experts resident, so
    discovery writes no stream mark, which would turn speculative off."""
    monkeypatch.setattr(disc, "classify_gguf", _classify_as(
        "deepseek41", {"deepseek41.expert_count": 64}))
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    table, rest = _moe_with_table(tmp_path / "DS-IQ2_XXS.gguf")
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: rest)
    assert _scan(tmp_path)[0].stream is None
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: rest - 1)
    assert _scan(tmp_path)[0].stream == "experts"


def test_scan_overram_dense_gets_hint_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(disc, "classify_gguf", _classify_as("llama"))
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: 50 * 10**9)
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: 100 * 10**9)
    root = _write(tmp_path, "Big-Dense-Q8_0.gguf")
    m = _scan(root)[0]
    assert m.stream is None                       # dense: streaming stays opt-in
    assert "stream: cpu" in capsys.readouterr().err


def test_gguf_set_bytes_sums_shards(tmp_path):
    (tmp_path / "m-Q4-00001-of-00002.gguf").write_bytes(b"x" * 10)
    (tmp_path / "m-Q4-00002-of-00002.gguf").write_bytes(b"y" * 7)
    assert disc._gguf_set_bytes(str(tmp_path / "m-Q4-00001-of-00002.gguf")) == 17


def test_model_to_entry_includes_stream():
    mc = ModelCfg(id="x", path="/models/x.gguf", stream="experts")
    assert disc.model_to_entry(mc, ["/models"])["stream"] == "experts"


def test_scaffold_stream_round_trips_through_build_config():
    import yaml
    models = [ModelCfg(id="hy3-iq4", path="/models/Hy3-IQ4_XS.gguf",
                       stream="experts")]
    text = disc.scaffold_yaml(models, model_dirs=["/models"])
    cfg = build_config(yaml.safe_load(text))
    assert cfg.models["hy3-iq4"].stream == "experts"


# GGUF-embedded model-card sampling (general.sampling.*)
def test_read_sampling_maps_header_keys():
    kv = {"general.sampling.temp": 0.7, "general.sampling.top_p": 0.8,
          "general.sampling.top_k": 20}
    assert disc._read_sampling(kv) == {"temperature": 0.7, "top_p": 0.8,
                                       "top_k": 20}


def test_read_sampling_absent_is_empty():
    assert disc._read_sampling({"general.architecture": "qwen3"}) == {}


def test_family_comment_merges_gguf_sampling(monkeypatch):
    monkeypatch.setattr(disc, "header_sampling",
                        lambda p: {"temperature": 0.7, "top_p": 0.8})
    mc = ModelCfg(id="x", path="/m/x.gguf", family="qwen3")
    assert disc.family_comment(mc) == \
        "sampling (qwen3 + gguf): t=0.7 top_p=0.8 top_k=20"


def test_family_comment_gguf_only_without_family(monkeypatch):
    monkeypatch.setattr(disc, "header_sampling", lambda p: {"temperature": 0.9})
    mc = ModelCfg(id="x", path="/m/x.gguf")
    assert disc.family_comment(mc) == "sampling (gguf): t=0.9"


def test_read_sampling_normalizes_disabled_sentinels():
    kv = {"general.sampling.temp": 0.9, "general.sampling.top_p": 1.0,
          "general.sampling.top_k": -1, "general.sampling.repeat_penalty": 1.0}
    assert disc._read_sampling(kv) == {"temperature": 0.9, "top_p": 0.0,
                                       "top_k": 0}


# muse-glimmer: the per-family arch tuple, and the "dflash" id marker


def test_muse_glimmer_companion_is_found_by_arch_tuple(tmp_path, monkeypatch):
    """A muse-glimmer target asks for ``dflash`` only - the deepseek4 arches
    are not in its tuple, so a dspark sidecar next door is not picked up."""
    target = tmp_path / "Muse-Glimmer-30B-Q6_K_L.gguf"
    for name in ("dflash-kquant.gguf", target.name):
        (tmp_path / name).write_bytes(b"GGUF")
    metas = {str(tmp_path / "dflash-kquant.gguf"): {"arch": "dflash"},
             str(target): {"arch": "muse-glimmer"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    assert disc.find_mtp_companion(str(target), ("dflash",)) == str(
        tmp_path / "dflash-kquant.gguf")


def test_muse_glimmer_companion_ignores_a_native_dspark_sidecar(
        tmp_path, monkeypatch):
    target = tmp_path / "Muse-Glimmer-30B-Q6_K_L.gguf"
    for name in ("dspark-sidecar.gguf", target.name):
        (tmp_path / name).write_bytes(b"GGUF")
    metas = {str(tmp_path / "dspark-sidecar.gguf"): {"arch": "deepseek4-dspark"},
             str(target): {"arch": "muse-glimmer"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    assert disc.find_mtp_companion(str(target), ("dflash",)) is None


def test_dflash_is_an_id_marker():
    """Without this the drafter quant splits the model id and a dflash sidecar
    is mistaken for a separate model."""
    assert "dflash" in disc._ID_MARKERS


def test_model_classification_carries_general_name_for_family_refinement():
    """Kimi K2.x and DeepSeek share the 'deepseek2' arch, so the generated
    config's family is only right if the classifier hands general.name to
    detect_family. Without it every K2 GGUF would inherit DeepSeek's card."""
    c = _classify({"general.architecture": "deepseek2",
                   "general.name": "Kimi-K2.7-Code",
                   "deepseek2.expert_count": 384}, "kimi-k2.7-UD-Q2_K_XL.gguf")
    assert c.kind == "model"
    assert c.name == "Kimi-K2.7-Code"

    from gmlx.gen.profiles import detect_family
    assert detect_family(c.arch, c.name) == "kimi-k2"


def test_supported_main_arch_with_backbone_field_is_model():
    """Vision-Exp LLM GGUFs (and any llama.cpp DeepSeek-V4 reconversion)
    carry deepseek4.embedding_length_out; a supported main arch is a model,
    the backbone-field probe is for unknown drafter archs only."""
    c = _classify({"general.architecture": "deepseek4",
                   "deepseek4.embedding_length_out": 16384},
                  "DeepSeek-V4-Flash-Vision-Exp-UD-IQ3_XXS-00001-of-00004.gguf")
    assert c.kind == "model"


def _nemotron_classify(monkeypatch):
    def _f(path):
        name = os.path.basename(path)
        if "LiLiCorr" in name:
            meta = {"general.architecture": "dflash",
                    "dflash.embedding_length": 4096}
        else:
            meta = {"general.architecture": "nemotron_h_moe",
                    "nemotron_h_moe.embedding_length": 4096}
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)


def test_lilicorr_sibling_repo_pairs_its_target(tmp_path, monkeypatch):
    # NVIDIA ships the drafter as <repo>-LiLiCorr-GGUF beside <repo>-GGUF,
    # with no base-model id in its header.
    _nemotron_classify(monkeypatch)
    repo = "nvidia__NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB"
    (tmp_path / f"{repo}-GGUF").mkdir()
    (tmp_path / f"{repo}-LiLiCorr-GGUF").mkdir()
    _write(tmp_path / f"{repo}-GGUF", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf")
    _write(tmp_path / f"{repo}-LiLiCorr-GGUF",
           "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf")
    models = _scan(tmp_path, recursive=True)
    assert len(models) == 1
    assert models[0].draft_gguf.endswith("-LiLiCorr.gguf")
    assert models[0].speculative is True


def test_lilicorr_sibling_rule_needs_the_matching_repo(tmp_path, monkeypatch):
    _nemotron_classify(monkeypatch)
    (tmp_path / "nvidia__Other-GGUF").mkdir()
    (tmp_path / "nvidia__Bolt-LiLiCorr-GGUF").mkdir()
    _write(tmp_path / "nvidia__Other-GGUF", "Other-Q4_K_M.gguf")
    _write(tmp_path / "nvidia__Bolt-LiLiCorr-GGUF", "Bolt-LiLiCorr.gguf")
    models = _scan(tmp_path, recursive=True)
    assert [m.draft_gguf for m in models] == [None]


def test_repo_name_reads_both_layouts():
    assert disc._repo_name("/m/nvidia__X-GGUF/X.gguf") == "nvidia__X-GGUF"
    assert disc._repo_name(
        "/hf/models--nvidia--X-LiLiCorr-GGUF/snapshots/abc/X.gguf"
    ) == "nvidia__X-LiLiCorr-GGUF"
    assert disc._sibling_drafter_repo(
        "/hf/models--nvidia--X-LiLiCorr-GGUF/snapshots/abc/X.gguf"
    ) == "nvidia__x-gguf"
    assert disc._sibling_drafter_repo("/m/nvidia__X-GGUF/X.gguf") is None


def _bolt_pair(target_dir, drafter_dir, monkeypatch, *, mtp=False):
    target_dir.mkdir(parents=True)
    drafter_dir.mkdir(parents=True)
    target = target_dir / "Bolt.gguf"
    drafter = drafter_dir / "Bolt-LiLiCorr.gguf"
    for p in (target, drafter):
        p.write_bytes(b"GGUF")
    metas = {str(target): {"arch": "nemotron_h_moe", "kind": "model", "mtp": mtp},
             str(drafter): {"arch": "dflash", "kind": "drafter"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    return str(target), str(drafter)


def test_sibling_drafter_in_the_local_layout(tmp_path, monkeypatch):
    target, drafter = _bolt_pair(tmp_path / "nvidia__Bolt-GGUF",
                                 tmp_path / "nvidia__Bolt-LiLiCorr-GGUF",
                                 monkeypatch)
    assert disc.find_sibling_drafter(target, ("dflash",)) == drafter
    assert disc.find_mtp_companion(target, ("dflash",)) is None


def test_sibling_drafter_in_the_hf_cache(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    target, drafter = _bolt_pair(
        hub / "models--nvidia--Bolt-GGUF" / "snapshots" / "r1",
        hub / "models--nvidia--Bolt-LiLiCorr-GGUF" / "snapshots" / "r2",
        monkeypatch)
    assert disc.find_sibling_drafter(target, ("dflash",)) == drafter


def test_sibling_drafter_leaves_a_native_head_alone(tmp_path, monkeypatch):
    target, _ = _bolt_pair(tmp_path / "nvidia__Lightning-GGUF",
                           tmp_path / "nvidia__Lightning-LiLiCorr-GGUF",
                           monkeypatch, mtp=True)
    assert disc.find_sibling_drafter(target, ("dflash",)) is None


def test_run_auto_enables_the_sibling_drafter(tmp_path, monkeypatch):
    from gmlx.commands import cli

    target, drafter = _bolt_pair(tmp_path / "nvidia__Bolt-GGUF",
                                 tmp_path / "nvidia__Bolt-LiLiCorr-GGUF",
                                 monkeypatch)
    assert cli._companion_drafter(target) == drafter


def _super_vl(tmp_path, monkeypatch, *, mtp=False):
    target = tmp_path / "Super-VL-Q4_0.gguf"
    sidecar = tmp_path / "mtp-Super-VL-Q4_0.gguf"
    for p in (target, sidecar):
        p.write_bytes(b"GGUF")
    metas = {str(target): {"arch": "nemotron_h_moe", "kind": "model", "mtp": mtp},
             str(sidecar): {"arch": "nemotron_h_moe", "kind": "drafter"}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    return str(target), str(sidecar)


def test_headless_target_takes_its_nextn_sidecar(tmp_path, monkeypatch):
    # llama.cpp ships Super VL's MTP head as mtp-*.gguf beside the model.
    from gmlx.commands import cli

    target, sidecar = _super_vl(tmp_path, monkeypatch)
    arches = ("dflash", "nemotron_h_moe")
    assert disc.find_headless_drafter(target, arches) == sidecar
    assert cli._companion_drafter(target) == sidecar
    # Only a family whose row lists its own arch loads such a sidecar.
    assert disc.find_headless_drafter(target, ("dflash",)) is None


def test_headless_lookup_leaves_a_native_head_alone(tmp_path, monkeypatch):
    target, _ = _super_vl(tmp_path, monkeypatch, mtp=True)
    assert disc.find_headless_drafter(target, ("nemotron_h_moe",)) is None


# MiniCPM-V 4.7: OpenBMB ships two quants, two mmprojs and an F16 DSpark
# drafter in one folder, and quantized drafters in <repo>-DSpark-gguf.
_MINICPM_SIZES = {"35B-A3B": ("qwen35moe", 2048), "1B": ("qwen35", 1024)}


def _minicpm_meta(name, arch, width):
    low = name.lower()
    if low.startswith("mmproj"):
        return {"general.architecture": "clip", "general.type": "mmproj",
                "clip.vision.projection_dim": width}, None
    if low.startswith("dspark"):
        # The official headers name the drafter's own size, not the target's.
        size = "214M" if width == 1024 else "A3B"
        return {"general.architecture": "dflash",
                "general.basename": "MiniCPM-V-4.7",
                "general.size_label": size,
                "dflash.embedding_length": width}, "dflash_dspark"
    if low.startswith("dflash2"):
        return {"general.architecture": "dflash",
                "dflash.embedding_length": width,
                "dflash.selector_top_k": 4}, "dflash2"
    if low.startswith("dflash"):
        return {"general.architecture": "dflash",
                "dflash.embedding_length": width}, "dflash"
    return {"general.architecture": arch, f"{arch}.embedding_length": width,
            "general.name": "MiniCPM-V-4.7"}, None


def _minicpm_classify(monkeypatch, arch, width):
    def _f(path):
        name = os.path.basename(path)
        meta, container = _minicpm_meta(name, arch, width)
        return disc._classify_meta(meta, basename=name, path=path,
                                   container=container)

    monkeypatch.setattr(disc, "classify_gguf", _f)


@pytest.mark.parametrize("size", sorted(_MINICPM_SIZES))
def test_minicpm_v_official_folder_pairs_the_16x_mmproj_and_the_dspark(
        tmp_path, monkeypatch, size):
    arch, width = _MINICPM_SIZES[size]
    _minicpm_classify(monkeypatch, arch, width)
    stem = f"MiniCPM-V-4_7-{size}"
    root = _write(tmp_path, f"{stem}-IQ3_M.gguf", f"{stem}-Q4_K_M.gguf",
                  "mmproj-model-f16.gguf", "mmproj-model-f16-4x.gguf",
                  f"dspark-{stem}-F16.gguf")
    models = _scan(root)
    assert len(models) == 2
    for m in models:
        # The 4x file sorts first; its name is not generic, so it stays out.
        assert os.path.basename(m.mmproj) == "mmproj-model-f16.gguf"
        if size == "1B":
            # Its DSpark decodes slower than the 1B alone.
            assert m.draft_gguf is None and not m.speculative
        else:
            assert os.path.basename(m.draft_gguf) == f"dspark-{stem}-F16.gguf"
            assert m.speculative is True


def test_dspark_is_an_id_marker():
    assert disc.derive_id("dspark-MiniCPM-V-4_7-35B-A3B-F16.gguf") == (
        "minicpm-v-4-7-35b-a3b", "F16")


@pytest.mark.parametrize("drafter", ["dflash2-Qwen3.6-35B-A3B-Q8_0.gguf",
                                     "dflash-Qwen3.6-35B-A3B-Q8_0.gguf"])
def test_other_dflash_containers_stay_off_a_qwen35moe_target(
        tmp_path, monkeypatch, drafter):
    # 2048-wide A3B DFlash and DFlash 2 drafters exist upstream; the loader
    # takes only the DSpark container on qwen3_5_moe.
    _minicpm_classify(monkeypatch, "qwen35moe", 2048)
    root = _write(tmp_path, "Qwen3.6-35B-A3B-Q4_K_M.gguf", drafter)
    models = _scan(root)
    assert [m.draft_gguf for m in models] == [None]


def test_an_unknown_dflash_container_pairs_as_before(tmp_path, monkeypatch):
    def _f(path):
        name = os.path.basename(path)
        meta, container = _minicpm_meta(name, "muse-glimmer", 6656)
        return disc._classify_meta(meta, basename=name, path=path,
                                   container=None)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    root = _write(tmp_path, "Muse-Glimmer-30B-Q4_K_M.gguf",
                  "dflash-Muse-Glimmer-30B-Q4_K_M.gguf")
    assert _scan(root)[0].draft_gguf is not None


@pytest.mark.parametrize("target_arch,container,width", [
    ("nemotron_h_moe", "lilicorr", 4096),
    ("deepseek4", "dspark", None),
])
def test_known_containers_still_pair_their_targets(
        tmp_path, monkeypatch, target_arch, container, width):
    def _f(path):
        name = os.path.basename(path)
        if name.startswith("dflash"):
            meta = {"general.architecture": "dflash"}
            if width:
                meta["dflash.embedding_length"] = width
            return disc._classify_meta(meta, basename=name, path=path,
                                       container=container)
        meta = {"general.architecture": target_arch}
        if width:
            meta[f"{target_arch}.embedding_length"] = width
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    root = _write(tmp_path, "Target-Q4_K_M.gguf", "dflash-Target-Q8_0.gguf")
    assert _scan(root)[0].draft_gguf is not None


def test_the_dflash_container_is_read_off_the_tensor_table(tmp_path):
    from gguf import GGUFWriter
    import numpy as np

    path = str(tmp_path / "dspark-X-F16.gguf")
    w = GGUFWriter(path, "dflash")
    w.add_uint32("dflash.embedding_length", 2048)
    for name in ("blk.0.attn_q.weight", "markov_w1.weight"):
        w.add_tensor(name, np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    c = disc.classify_gguf(path)
    assert (c.kind, c.container, c.n_embd) == ("drafter", "dflash_dspark",
                                               2048)


@pytest.mark.parametrize("size,arch,declared,paired", [
    ("35B-A3B", "qwen35moe", ["minicpm-v-4.7-a3b"], True),
    ("1B", "qwen35", ["minicpm-v-4.7-214m"], False),
])
def test_dspark_sibling_repo_turns_on_the_quantized_drafter(
        tmp_path, monkeypatch, size, arch, declared, paired):
    from gmlx.commands import cli

    repo = f"openbmb__MiniCPM-V-4.7-{size}"
    target_dir = tmp_path / f"{repo}-gguf"
    drafter_dir = tmp_path / f"{repo}-DSpark-gguf"
    target_dir.mkdir()
    drafter_dir.mkdir()
    target = target_dir / f"MiniCPM-V-4_7-{size}-Q4_K_M.gguf"
    drafter = drafter_dir / f"dspark-MiniCPM-V-4_7-{size}-Q8_0.gguf"
    for p in (target, drafter):
        p.write_bytes(b"GGUF")
    metas = {str(target): {"arch": arch, "kind": "model", "mtp": False},
             str(drafter): {"arch": "dflash", "kind": "drafter",
                            "declared": declared}}
    monkeypatch.setattr(disc, "header_meta", lambda p: metas.get(str(p)))
    want = str(drafter) if paired else None
    assert cli._companion_drafter(str(target)) == want
    assert disc.find_headless_drafter(str(target), ("dflash",)) == want


def test_minicpm_v_1b_dspark_sibling_repo_stays_off_in_the_scan(
        tmp_path, monkeypatch):
    _minicpm_classify(monkeypatch, "qwen35", 1024)
    repo = "openbmb__MiniCPM-V-4.7-1B"
    target_dir = tmp_path / f"{repo}-gguf"
    drafter_dir = tmp_path / f"{repo}-DSpark-gguf"
    target_dir.mkdir()
    drafter_dir.mkdir()
    (target_dir / "MiniCPM-V-4_7-1B-Q4_K_M.gguf").write_bytes(b"GGUF")
    (drafter_dir / "dspark-MiniCPM-V-4_7-1B-Q8_0.gguf").write_bytes(b"GGUF")
    models = _scan(str(tmp_path), recursive=True)
    assert [m.draft_gguf for m in models] == [None]


def test_header_meta_keeps_the_declared_base_ids(tmp_path, monkeypatch):
    from gguf import GGUFWriter
    import numpy as np

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)
    path = str(tmp_path / "dspark-MiniCPM-V-4_7-1B-F16.gguf")
    w = GGUFWriter(path, "dflash")
    w.add_string("general.basename", "MiniCPM-V-4.7")
    w.add_string("general.size_label", "214M")
    w.add_uint32("dflash.embedding_length", 1024)
    w.add_tensor("markov_w1.weight", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    want = ["minicpm-v-4.7-214m", "minicpm-v-4.7"]
    assert disc.header_meta(path)["declared"] == want
    disc._HEADER_MEMO.clear()
    disc._HEADER_DISK = None                    # read back from the file
    assert disc.header_meta(path)["declared"] == want


def test_a_scan_skips_pull_stages_and_takes_video_ids(tmp_path, monkeypatch):
    from gmlx.config import load_config

    stage = tmp_path / "unsloth__X" / ".gmlx-pull-0123456789abcdef"
    stage.mkdir(parents=True)
    (stage / "x.gguf").write_bytes(b"x")
    (tmp_path / "y.gguf").write_bytes(b"x")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "z.gguf").write_bytes(b"x")
    assert list(disc._iter_gguf_files(str(tmp_path), True)) == [
        str(tmp_path / ".cache" / "z.gguf"), str(tmp_path / "y.gguf")]
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"discover:\n  - {{dir: {tmp_path}}}\nvideo_models:\n"
                   "  h3:\n    path: h3.gguf\n    encoder: e.gguf\n"
                   "    vae: v.safetensors\n    audio_vae: a.safetensors\n")
    seen = {}
    monkeypatch.setattr(disc, "scan_dirs",
                        lambda *a, **kw: seen.update(kw) or [])
    disc.discovered_models(load_config(str(cfg)))
    assert "h3" in seen["known_ids"]


def test_a_scan_passes_over_the_configured_video_dit_quietly(
        tmp_path, monkeypatch, capsys):
    """A video model's DiT in a discover folder is a configured file, as
    a chat or image model's is: the scan skips it and prints no skip line
    for its arch, which no chat model loads."""
    from gguf import GGUFWriter
    import numpy as np

    from gmlx.config import load_config

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)
    models = tmp_path / "models"
    models.mkdir()
    w = GGUFWriter(str(models / "h3.gguf"), "minimax_h3")
    w.add_tensor("x.weight", np.zeros(4, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    stray = models / "other-h3.gguf"
    stray.write_bytes((models / "h3.gguf").read_bytes())
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"server:\n  model_dirs: [{models}]\n"
                   f"discover:\n  - {{dir: {models}}}\n"
                   "video_models:\n  h3:\n    path: h3.gguf\n"
                   "    encoder: e.gguf\n    vae: v.safetensors\n"
                   "    audio_vae: a.safetensors\n")
    assert disc.discovered_models(load_config(str(cfg))) == []
    err = capsys.readouterr().err
    assert str(models / "h3.gguf") not in err
    # A video DiT no entry names is still reported.
    assert f"[discover] skip (unsupported arch 'minimax_h3'): {stray}" in err


# Nemotron 3.5 Transcribe: a speech encoder pairs by NeMo checkpoint id
def _speech_classify(monkeypatch):
    def _f(path):
        import os
        name = os.path.basename(path)
        if "Encoder" in name:
            meta = {"general.architecture": "pee", "pee.fusion.proj_dim": 2688,
                    "nemo_speech.checkpoint_id": "ck"}
        else:
            meta = {"general.architecture": "nemotron_h_moe",
                    "nemotron_h_moe.embedding_length": 2688}
            if "Transcribe" in name:
                meta["nemo_speech.checkpoint_id"] = "ck"
        return disc._classify_meta(meta, basename=name, path=path)

    monkeypatch.setattr(disc, "classify_gguf", _f)
    return _f


def test_speech_encoder_classifies_as_mmproj():
    c = _classify({"general.architecture": "pee", "pee.fusion.proj_dim": 2688,
                   "nemo_speech.checkpoint_id": "ck"}, "x-Encoder-F16.gguf")
    assert (c.kind, c.n_embd, c.speech_checkpoint) == ("mmproj", 2688, "ck")


def test_speech_encoder_pairs_only_with_its_checkpoint(tmp_path, monkeypatch,
                                                       capsys):
    _speech_classify(monkeypatch)
    root = _write(tmp_path, "Transcribe-30B-A4B-AD-NVFP4.gguf",
                  "Transcribe-30B-A4B-Encoder-F16.gguf",
                  "Lightning-30B-A3B-Q4_K_M.gguf")
    models = {m.id: m for m in _scan(root)}
    paired = [m for m in models.values() if m.mmproj]
    assert len(models) == 2 and len(paired) == 1
    assert paired[0].mmproj.endswith("Encoder-F16.gguf")
    assert "transcribe" in paired[0].id


def test_speech_encoder_stays_unpaired_without_its_model(tmp_path, monkeypatch,
                                                         capsys):
    _speech_classify(monkeypatch)
    root = _write(tmp_path, "Transcribe-30B-A4B-Encoder-F16.gguf",
                  "Lightning-30B-A3B-Q4_K_M.gguf")
    models = _scan(root)
    assert [m.mmproj for m in models] == [None]
    assert "speech encoder unpaired" in capsys.readouterr().err


def test_find_speech_encoder_reads_the_model_folder(tmp_path, monkeypatch):
    metas = {
        "model.gguf": {"arch": "nemotron_h_moe", "speech_checkpoint": "ck"},
        "a-other-Encoder.gguf": {"arch": "pee", "speech_checkpoint": "zz"},
        "b-Encoder.gguf": {"arch": "pee", "speech_checkpoint": "ck"},
        "lightning.gguf": {"arch": "nemotron_h_moe"},
    }
    _write(tmp_path, *metas)
    monkeypatch.setattr(disc, "header_meta",
                        lambda p: metas.get(os.path.basename(p)))
    assert disc.find_speech_encoder(str(tmp_path / "model.gguf")) == str(
        tmp_path / "b-Encoder.gguf")
    assert disc.find_speech_encoder(str(tmp_path / "lightning.gguf")) is None


def test_header_cache_keeps_the_speech_checkpoint(tmp_path, monkeypatch):
    p = str(_write(tmp_path, "Transcribe-AD-NVFP4.gguf")
            / "Transcribe-AD-NVFP4.gguf")
    classify = _speech_classify(monkeypatch)
    reads = []

    def read(path):
        reads.append(path)
        return classify(path), None, None

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(disc, "_read_header", read)
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)
    assert disc.header_meta(p)["speech_checkpoint"] == "ck"
    # A fresh process reads the disk cache, and drops an entry from an
    # older cache version.
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)
    assert disc.header_meta(p)["speech_checkpoint"] == "ck"
    assert len(reads) == 1
    disk = disc._load_header_cache()
    disk[os.path.abspath(p)]["v"] = disc._HEADER_CACHE_V - 1
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    disc.header_meta(p)
    assert len(reads) == 2


def _llama(path, **strings):
    """A small llama GGUF with one tensor and the given string values."""
    import numpy as np
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "llama")
    for key, value in strings.items():
        w.add_string(key, value)
    w.add_tensor("blk.0.attn_q.weight", np.zeros(64, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_a_gguf_whose_header_does_not_classify_hides_no_other_model(tmp_path, capsys):
    """One GGUF of a folder holds a value of the wrong type, as a broken
    converter writes it: the scan skips that file with one line naming it,
    and the other models stay discovered."""
    _llama(tmp_path / "Good-Q4_K_M.gguf")
    _llama(tmp_path / "Bad-Q4_K_M.gguf", **{"llama.nextn_predict_layers": "x"})
    assert [m.id for m in _scan(tmp_path)] == ["good-q4"]
    lines = [ln for ln in capsys.readouterr().err.splitlines() if "Bad-Q4_K_M" in ln]
    assert len(lines) == 1 and "Bad-Q4_K_M.gguf: its header does not classify: " in lines[0]


def _qwen4_file(path, head: bool):
    """A qwen4exp model GGUF whose header declares an MTP head; ``head``
    says whether the file still carries its nextn block."""
    import numpy as np
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_tensor("blk.0.attn_norm.weight", np.zeros(8, dtype=np.float32))
    if head:
        w.add_tensor("blk.1.nextn.eh_proj.weight", np.zeros(8, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.mark.parametrize("head", [True, False])
def test_a_qwen4_head_in_the_model_file_beats_a_companion(tmp_path, head):
    """Serve pairs as ``gmlx run`` loads: the head in the file drafts, and a
    quant that stripped it takes the companion. A DFlash 2 drafter pairs
    over either."""
    path = _qwen4_file(tmp_path / "Qwen4-35B-A3B-Q4_K_M.gguf", head)
    mc = ModelCfg(id="qwen4-35b-a3b-q4", path=path)
    target = disc.ClassifiedGguf(path, "model", "qwen4exp", True, "Q4_K_M",
                                 True, n_embd=2048)
    companion = disc.ClassifiedGguf(
        str(tmp_path / "mtp-Qwen4-35B-A3B.gguf"), "drafter", "qwen4exp-mtp",
        False, None, False, n_embd=2048)
    dflash2 = disc.ClassifiedGguf(
        str(tmp_path / "Qwen4-35B-A3B-DFlash.gguf"), "drafter", "dflash",
        False, None, False, n_embd=2048, drafter_kind="dflash2")
    assert disc.carries_nextn_block(path) is head
    assert disc._drafter_targets(companion, [(mc, target)]) == (
        [] if head else [mc])
    assert disc._drafter_targets(dflash2, [(mc, target)]) == [mc]


@pytest.mark.parametrize("head", [True, False])
def test_the_cli_reads_a_qwen4_head_off_the_tensors(tmp_path, head):
    """``gmlx run`` prices and announces the drafter the loader takes: a
    Qwen4 quant that stripped its head drafts with a companion."""
    from gmlx.commands.cli import _has_native_mtp_head

    path = _qwen4_file(tmp_path / "Qwen4-35B-A3B-Q4_K_M.gguf", head)
    assert _has_native_mtp_head(path) is head


def _mini_gguf(path, arch, tensors, *, ints=(), strings=()):
    import numpy as np
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), arch)
    for k, v in ints:
        w.add_uint32(k, v)
    for k, v in strings:
        w.add_string(k, v)
    for name, shape in tensors:
        w.add_tensor(name, np.zeros(shape, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def test_companion_drafter_rejects_unfit_containers_widths_and_families(
        tmp_path, monkeypatch):
    """companion_drafter checks container, hidden width (including norm-tensor
    fallback on deepseek4-dspark sidecars), and declared family before picking
    a neighbouring drafter, so an unrelated drafter leaves the model plain."""
    from types import SimpleNamespace
    from gmlx.commands import cli

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)

    # 1. V4.1 beside a Qwen3.5 DFlash 2 drafter (wrong container and width,
    #    and wrong container even at matching width): stays plain.
    d1 = tmp_path / "v41_dflash2"
    d1.mkdir()
    t1 = _mini_gguf(
        d1 / "DeepSeek-V4.1-Flash.gguf", "deepseek41",
        [("token_embd.weight", (4, 4))],
        ints=[("deepseek41.embedding_length", 5120)],
        strings=[("general.basename", "DeepSeek-V4.1-Flash"),
                 ("general.size_label", "748B-A16B")],
    )
    _mini_gguf(
        d1 / "Qwen3.5-DFlash2.gguf", "dflash",
        [("blk.0.attn_q.weight", (4, 4)),
         ("selector_hidden.weight", (4, 4))],
        ints=[("dflash.embedding_length", 5120)],
    )
    assert disc.companion_drafter("deepseek_v41", t1) is None
    assert cli.resolve_speculative(SimpleNamespace(gguf=t1), t1) == (False, "")

    # 2. V4 beside a DFlash 2 drafter: also stays plain.
    d2 = tmp_path / "v4_dflash2"
    d2.mkdir()
    t2 = _mini_gguf(
        d2 / "DeepSeek-V4-Flash.gguf", "deepseek4",
        [("token_embd.weight", (4, 4))],
        ints=[("deepseek4.embedding_length", 4096)],
    )
    _mini_gguf(
        d2 / "Qwen3.5-DFlash2.gguf", "dflash",
        [("blk.0.attn_q.weight", (4, 4)),
         ("selector_hidden.weight", (4, 4))],
        ints=[("dflash.embedding_length", 4096)],
    )
    assert disc.companion_drafter("deepseek_v4", t2) is None

    # 3. V4.1 beside a V4-Flash DSpark sidecar in both layouts:
    #    (a) dflash container with embedding_length=4096,
    #    (b) deepseek4-dspark sidecar with no embedding_length KV and 4096 norm,
    #    (c) dflash container with matching 5120 width but DeepSeek-V4-Flash base.
    d3 = tmp_path / "v41_v4_sidecars"
    d3.mkdir()
    t3 = _mini_gguf(
        d3 / "DeepSeek-V4.1-Flash-1214.gguf", "deepseek41",
        [("token_embd.weight", (4, 4))],
        ints=[("deepseek41.embedding_length", 5120)],
        strings=[("general.basename", "DeepSeek-V4.1-Flash"),
                 ("general.size_label", "748B-A16B"),
                 ("general.base_model.0.name", "DeepSeek V4.1 Flash 1214")],
    )
    _mini_gguf(
        d3 / "a-v4-dflash.gguf", "dflash",
        [("output_hc_fn", (4, 4)), ("enc.output_norm.weight", (4096,))],
        ints=[("dflash.embedding_length", 4096)],
    )
    v4_native = _mini_gguf(
        d3 / "b-v4-native.gguf", "deepseek4-dspark",
        [("mtp.0.main_norm.weight", (4096,))],
    )
    _mini_gguf(
        d3 / "c-v4-same-width.gguf", "dflash",
        [("output_hc_fn", (4, 4)), ("enc.output_norm.weight", (5120,))],
        ints=[("dflash.embedding_length", 5120)],
        strings=[("general.basename", "DeepSeek-V4-Flash"),
                 ("general.size_label", "128x742M")],
    )
    assert disc.companion_drafter("deepseek_v41", t3) is None

    # A V4 target (width 4096) in the same folder still picks the 4096 V4 sidecar.
    t3_v4 = _mini_gguf(
        d3 / "DeepSeek-V4-Flash.gguf", "deepseek4",
        [("token_embd.weight", (4, 4))],
        ints=[("deepseek4.embedding_length", 4096)],
    )
    assert disc.companion_drafter("deepseek_v4", t3_v4) == v4_native

    # 4. Adding a fitting V4.1 DSpark sidecar after an earlier-sorting DFlash 2
    #    file skips the DFlash 2 file and selects the fitting DSpark sidecar.
    d4 = tmp_path / "v41_mixed"
    d4.mkdir()
    t4 = _mini_gguf(
        d4 / "DeepSeek-V4.1-Flash-1214.gguf", "deepseek41",
        [("token_embd.weight", (4, 4))],
        ints=[("deepseek41.embedding_length", 5120)],
        strings=[("general.basename", "DeepSeek-V4.1-Flash"),
                 ("general.size_label", "748B-A16B"),
                 ("general.base_model.0.name", "DeepSeek V4.1 Flash 1214")],
    )
    _mini_gguf(
        d4 / "aaa-Qwen3.5-DFlash2.gguf", "dflash",
        [("blk.0.attn_q.weight", (4, 4)),
         ("selector_hidden.weight", (4, 4))],
        ints=[("dflash.embedding_length", 5120)],
    )
    good = _mini_gguf(
        d4 / "zzz-dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "dflash",
        [("output_hc_fn", (4, 4)), ("enc.output_norm.weight", (5120,))],
        ints=[("dflash.embedding_length", 5120)],
        strings=[("general.basename", "DeepSeek-V4.1-Flash"),
                 ("general.size_label", "128x742M")],
    )
    assert disc.companion_drafter("deepseek_v41", t4) == good

    # 5. Reload n_embd (including norm-probed deepseek4-dspark) and container
    #    from the v9 disk cache in a fresh process state.
    disc._HEADER_MEMO.clear()
    disc._HEADER_DISK = None
    assert disc.header_meta(v4_native)["n_embd"] == 4096
    assert disc.header_meta(good)["container"] == "dspark"
    assert disc.companion_drafter("deepseek_v41", t3) is None
    assert disc.companion_drafter("deepseek_v41", t4) == good

    # 6. Marked sibling repo bypasses the declared-id veto while still enforcing
    #    container and width checks (matching _drafter_targets).
    sib_t_dir = tmp_path / "openbmb__MiniCPM-V-4.7-35B-A3B-gguf"
    sib_d_dir = tmp_path / "openbmb__MiniCPM-V-4.7-35B-A3B-DSpark-gguf"
    sib_t_dir.mkdir()
    sib_d_dir.mkdir()
    sib_t = _mini_gguf(
        sib_t_dir / "MiniCPM-V-4_7-35B-A3B.gguf", "qwen35moe",
        [("token_embd.weight", (4, 4))],
        ints=[("qwen35moe.embedding_length", 2048)],
        strings=[("general.basename", "MiniCPM-V-4_7"),
                 ("general.size_label", "35B-A3B")],
    )
    sib_d = _mini_gguf(
        sib_d_dir / "dspark-MiniCPM-V-4.7-35B-A3B-Q8_0.gguf", "dflash",
        [("markov_w1.weight", (4, 4))],
        ints=[("dflash.embedding_length", 2048)],
        strings=[("general.basename", "MiniCPM-V-4.7"),
                 ("general.size_label", "318M")],
    )
    assert disc.find_sibling_drafter(sib_t, ("dflash",)) == sib_d


def test_companion_drafter_uses_resolved_model_type_over_unknown_header_arch(
        tmp_path, monkeypatch):
    """When the caller resolves model_type (e.g. --arch with --mtp on a file
    whose header arch gmlx does not know), companion_drafter checks drafters
    against that model_type instead of rejecting on the unknown header arch."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(disc, "_HEADER_MEMO", {})
    monkeypatch.setattr(disc, "_HEADER_DISK", None)

    d1 = tmp_path / "unknown_arch"
    d1.mkdir()
    target = _mini_gguf(
        d1 / "DeepSeek-V4.1-Flash.gguf", "unknown_custom_arch",
        [("token_embd.weight", (4, 4))],
        ints=[("unknown_custom_arch.embedding_length", 5120)],
    )
    _mini_gguf(
        d1 / "aaa-Qwen3.5-DFlash2.gguf", "dflash",
        [("blk.0.attn_q.weight", (4, 4)),
         ("selector_hidden.weight", (4, 4))],
        ints=[("dflash.embedding_length", 5120)],
    )
    _mini_gguf(
        d1 / "aab-legacy-nextn.gguf", "deepseek4_mtp_support",
        [("blk.0.attn_norm.weight", (5120,))],
    )
    dspark = _mini_gguf(
        d1 / "zzz-dspark-DeepSeek-V4.1-Flash-Q8_0.gguf", "dflash",
        [("output_hc_fn", (4, 4)), ("enc.output_norm.weight", (5120,))],
        ints=[("dflash.embedding_length", 5120)],
    )

    assert disc.companion_drafter("deepseek_v41", target) == dspark
    # Unfit drafter arch (deepseek4_mtp_support) is rejected by drafter_serves_type
    # even when ranked ahead of dflash or queried alone for model_type.
    assert disc.find_mtp_companion(
        target, ("deepseek4_mtp_support", "dflash"),
        model_type="deepseek_v41") == dspark
    assert disc.find_mtp_companion(
        target, ("deepseek4_mtp_support",), model_type="deepseek_v41") is None
    # Without a caller-supplied model_type, lookup falls back to the header arch.
    assert disc.find_mtp_companion(target) is None

    # A caller-supplied model_type also overrides a known different header arch.
    other_target = _mini_gguf(
        d1 / "Rebadged-Target.gguf", "qwen35",
        [("token_embd.weight", (4, 4))],
        ints=[("qwen35.embedding_length", 5120)],
    )
    assert disc.companion_drafter("deepseek_v41", other_target) == dspark

    # Headless NextN sidecar lookup also honors model_type over an unknown header.
    d2 = tmp_path / "headless_unknown"
    d2.mkdir()
    h_target = _mini_gguf(
        d2 / "Super-VL.gguf", "unknown_headless_arch",
        [("token_embd.weight", (4, 4))],
        ints=[("unknown_headless_arch.embedding_length", 4096)],
    )
    h_sidecar = _mini_gguf(
        d2 / "mtp-Super-VL.gguf", "nemotron_h_moe",
        [("blk.51.nextn.eh_proj.weight", (4, 4))],
        ints=[("nemotron_h_moe.nextn_predict_layers", 1),
              ("nemotron_h_moe.embedding_length", 4096)],
    )
    assert disc.companion_drafter("nemotron_h", h_target) == h_sidecar


def test_iter_gguf_files_skips_appledouble_metadata_files(tmp_path, capsys):
    """macOS AppleDouble ._*.gguf resource-fork files on external/exFAT volumes
    are ignored during discovery so they never produce warnings or break
    strict scans."""
    _llama(tmp_path / "Good-Q4_K_M.gguf")
    (tmp_path / "._Good-Q4_K_M.gguf").write_bytes(b"\x00\x05\x16\x07appledouble")
    found = list(disc._iter_gguf_files(str(tmp_path), recursive=False))
    assert [os.path.basename(p) for p in found] == ["Good-Q4_K_M.gguf"]
    assert [m.id for m in _scan(tmp_path)] == ["good-q4"]
    assert "._Good-Q4_K_M.gguf" not in capsys.readouterr().err
