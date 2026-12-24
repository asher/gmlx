"""Tests for control-vector runtime steering, unified lora_rows batching,
APC salting, serve config/request integration, Muse Glimmer fast-path
preservation, Qwen3.5 heterogeneous-length prefill, and cross-arch hooks."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from f32_exact import f32_exact
from gmlx import lora_rows
from gmlx.cluster.prepare import kept_here
from gmlx.config import load_config, resolve_model
from gmlx.load.adapter import AdapterIdentity
from gmlx.load.cvec import ControlVector, save_control_vector
from gmlx.load.cvec_runtime import (
    CvecIdentity,
    cvec_active_for_model,
    cvec_disabled,
    cvec_state,
    install_control_vectors,
    remove_control_vectors,
)
from gmlx.serve.bridge_vlm import _fill_adapters, cvec_listing
from gmlx.serve.lora_request import AdapterRequestError, request_lora, salted
from gmlx.tune.capture import block_outputs, capture_layers, layer_capture


class _SimpleBlock(nn.Module):
    def __init__(self, d: int, seed: int):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.w = mx.array(rng.standard_normal((d, d)).astype(np.float32) * 0.1)

    def __call__(self, x, mask=None, cache=None):
        return x + mx.tanh(x @ self.w.astype(x.dtype))


class _TupleBlock(_SimpleBlock):
    """Gemma 4-style tuple return with _kq_next handoff simulation."""

    def __call__(self, x, mask=None, cache=None):
        ho = self.__dict__.pop("_kq_handoff", None)
        if ho is not None and ho[0] is x:
            self.__dict__.setdefault("_handoff_hits", []).append(1)
        h = super().__call__(x, mask=mask, cache=cache)
        nxt = self.__dict__.get("_kq_next")
        if nxt is not None:
            object.__setattr__(nxt, "_kq_handoff", (h, h))
        return h, None, 0


class _Trunk(nn.Module):
    def __init__(self, layers, vocab: int = 32, d: int = 16, skip_layer: int | None = None):
        super().__init__()
        rng = np.random.default_rng(1)
        self.embed = mx.array(rng.standard_normal((vocab, d)).astype(np.float32) * 0.2)
        self.layers = layers
        self.skip_layer = skip_layer
        self.args = SimpleNamespace(num_hidden_layers=len(layers), hidden_size=d)

    def __call__(self, inputs, cache=None):
        h = self.embed[inputs]
        for i, layer in enumerate(self.layers):
            if self.skip_layer == i:
                continue
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


class _Model(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.model = trunk
        self.args = trunk.args

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [None] * len(self.layers)

    def __call__(self, inputs, cache=None):
        return self.model(inputs, cache=cache)


def _make_cv(path: str, n_layer: int, n_embd: int, seed: int,
             layers_subset: list[int] | None = None) -> ControlVector:
    rng = np.random.default_rng(seed)
    ks = layers_subset if layers_subset is not None else list(range(1, n_layer))
    vecs = {k: mx.array(rng.standard_normal(n_embd).astype(np.float32)) for k in ks}
    mx.eval(*vecs.values())
    return ControlVector(
        path=path,
        model_hint="qwen3",
        n_layer=n_layer,
        n_embd=n_embd,
        layers=vecs,
        sha256=f"sha-{seed}",
    )


@f32_exact
def test_static_vs_rows_parity_and_dtype_preservation():
    d = 16
    m = _Model(_Trunk([_SimpleBlock(d, i) for i in range(4)], d=d))
    x = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
    # Use bfloat16 embeddings to verify float32 accumulation returns bf16.
    m.model.embed = m.model.embed.astype(mx.bfloat16)
    mx.eval(m.model.embed)

    bare = m(x)
    mx.eval(bare)
    assert bare.dtype == mx.bfloat16

    cv1 = _make_cv("v1.gguf", 4, d, seed=10)
    cv2 = _make_cv("v2.gguf", 4, d, seed=20)

    # Static combination of 2 vectors.
    install_control_vectors(
        m, [(cv1, 1.5), (cv2, -0.5)], base_arch="qwen3", mode="static"
    )
    out_static = m(x[0:1])
    mx.eval(out_static)
    assert out_static.dtype == mx.bfloat16
    assert not np.allclose(np.asarray(out_static.astype(mx.float32)),
                           np.asarray(bare[0:1].astype(mx.float32)))

    # Live strength update (/cvec off -> bare, /cvec on -> steered).
    st = cvec_state(m)
    assert st is not None
    st.set_static_strengths([0.0, 0.0])
    assert not cvec_active_for_model(m)
    out_zero = m(x[0:1])
    mx.eval(out_zero)
    np.testing.assert_allclose(
        np.asarray(out_zero.astype(mx.float32)),
        np.asarray(bare[0:1].astype(mx.float32)),
        atol=0.0,
    )
    with cvec_disabled(m):
        st.set_static_strengths([1.5, -0.5])
        out_dis = m(x[0:1])
        mx.eval(out_dis)
        np.testing.assert_allclose(
            np.asarray(out_dis.astype(mx.float32)),
            np.asarray(bare[0:1].astype(mx.float32)),
            atol=0.0,
        )
    remove_control_vectors(m)

    # Rows mode: row 0 steered (1.5, -0.5), row 1 bare (0.0, 0.0) in one batch.
    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        lora_rows.configure("rows", 2)
        install_control_vectors(
            m, [(cv1, 1.0), (cv2, 1.0)], base_arch="qwen3", mode="rows", slot_offset=0
        )
        reg = lora_rows.UidRegistry()
        reg.register(0, (1.5, -0.5))
        reg.register(1, (0.0, 0.0))
        with lora_rows.bind(reg), lora_rows.published([0, 1]):
            out_batch = m(x)
            mx.eval(out_batch)
        assert out_batch.dtype == mx.bfloat16
        np.testing.assert_allclose(
            np.asarray(out_batch[0:1].astype(mx.float32)),
            np.asarray(out_static.astype(mx.float32)),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(out_batch[1:2].astype(mx.float32)),
            np.asarray(bare[1:2].astype(mx.float32)),
            atol=0.0,
        )
    finally:
        remove_control_vectors(m)
        lora_rows.configure(prev_mode, prev_slots)


def test_every_steered_forward_hook_check_catches_late_skip():
    d = 16
    trunk = _Trunk([_SimpleBlock(d, i) for i in range(4)], d=d)
    m = _Model(trunk)
    cv = _make_cv("v.gguf", 4, d, seed=3)
    install_control_vectors(m, [(cv, 1.0)], base_arch="qwen3", mode="static")
    x = mx.array([[1, 2, 3]], dtype=mx.int32)
    try:
        # Step 0 and step 1 succeed.
        mx.eval(m(x))
        mx.eval(m(x))
        # Simulate a recorded path kicking in on step 2 and skipping block 2:
        # check stays active on every steered forward and raises RuntimeError.
        trunk.skip_layer = 2
        with pytest.raises(RuntimeError, match="hook mismatch"):
            m(x)
        # On an unsteered forward (strength 0), zero hook calls are valid.
        cvec_state(m).set_static_strengths([0.0])
        mx.eval(m(x))
    finally:
        remove_control_vectors(m)


def test_static_partial_zero_multi_vector_and_chat_slash_cvec(tmp_path: Path):
    """P0 regressions:
    1. Multi-vector static mode where one vector has strength 0.0 on disjoint
       layers must not trip the hook-count check.
    2. /cvec in gmlx chat must update the bound model's installed CvecState.
    3. gmlx serve --print-config must serialize control_vectors as valid YAML
       that round-trips cleanly through load_config.
    """
    import yaml
    from gmlx.serve.server import _dump_cfg_yaml
    from gmlx.tui.chat import ChatState, _slash_cvec

    d = 16
    m = _Model(_Trunk([_SimpleBlock(d, i) for i in range(5)], d=d))
    cv_a = _make_cv("a.gguf", 5, d, seed=11, layers_subset=[1, 2])
    cv_b = _make_cv("b.gguf", 5, d, seed=12, layers_subset=[3, 4])
    x = mx.array([[1, 2, 3]], dtype=mx.int32)
    bare = m(x)
    mx.eval(bare)

    install_control_vectors(
        m, [(cv_a, 0.0), (cv_b, 1.0)], base_arch="qwen3", mode="static"
    )
    try:
        # Only layers 3 and 4 are non-zero; must succeed without hook mismatch.
        out = m(x)
        mx.eval(out)
        assert not np.allclose(np.asarray(out), np.asarray(bare))

        # /cvec off -> updates bound model state so output matches bare.
        chat_state = ChatState(
            cvec_strengths=(0.0, 1.0),
            cvec_live=(0.0, 1.0),
            cvec_model=m,
        )
        _slash_cvec("/cvec", "off", chat_state)
        out_off = m(x)
        mx.eval(out_off)
        np.testing.assert_allclose(np.asarray(out_off), np.asarray(bare), atol=1e-6)

        _slash_cvec("/cvec", "2.0", chat_state)
        out_2 = m(x)
        mx.eval(out_2)
        assert not np.allclose(np.asarray(out_2), np.asarray(bare))
    finally:
        remove_control_vectors(m)

    # --print-config round-trip with control_vectors + layer_range + video_models.
    base = tmp_path / "base.gguf"
    base.write_bytes(b"")
    vid_dit = tmp_path / "vid_dit.gguf"
    vid_dit.write_bytes(b"")
    vid_vae = tmp_path / "vid_vae.gguf"
    vid_vae.write_bytes(b"")
    vid_audio = tmp_path / "vid_audio.gguf"
    vid_audio.write_bytes(b"")
    cv_file = tmp_path / "vec.gguf"
    save_control_vector(
        {1: np.ones(8, np.float32), 2: np.ones(8, np.float32)},
        str(cv_file),
        base_arch="qwen3",
        n_layer=3,
    )
    cfg_path = tmp_path / "in.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "models": {
            "m": {
                "path": str(base),
                "control_vectors": [
                    {"path": str(cv_file), "strength": 1.25, "layer_range": [1, 2]},
                ],
            }
        },
        "video_models": {
            "h3": {
                "path": str(vid_dit),
                "vae": str(vid_vae),
                "audio_vae": str(vid_audio),
                "encoder": str(base),
            }
        },
    }))
    cfg = load_config(str(cfg_path))
    dumped = _dump_cfg_yaml(cfg)
    re_path = tmp_path / "re.yaml"
    re_path.write_text(dumped)
    cfg2 = load_config(str(re_path))
    assert cfg2.models["m"].control_vectors == ((str(cv_file), 1.25, (1, 2)),)
    assert "h3" in cfg2.video_models


def test_tuple_block_gemma4_handoff_static_clear_and_rows_preserve():
    d = 16
    layers = [_TupleBlock(d, i) for i in range(4)]
    for i in range(3):
        object.__setattr__(layers[i], "_kq_next", layers[i + 1])
    m = _Model(_Trunk(layers, d=d))
    x = mx.array([[1, 2, 3]], dtype=mx.int32)
    cv = _make_cv("g4.gguf", 4, d, seed=4)

    # Static mode clears _kq_next on steered layers 1..3 and restores on remove.
    install_control_vectors(m, [(cv, 1.0)], base_arch="gemma4", mode="static")
    assert layers[1].__dict__["_kq_next"] is None
    assert layers[2].__dict__["_kq_next"] is None
    mx.eval(m(x))
    remove_control_vectors(m)
    assert layers[1].__dict__["_kq_next"] is layers[2]

    # Rows mode preserves ho[0] is x handoff on unsteered (all_off) batches.
    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        lora_rows.configure("rows", 1)
        install_control_vectors(m, [(cv, 1.0)], base_arch="gemma4", mode="rows")
        reg = lora_rows.UidRegistry()
        reg.register(0, (0.0,))
        layers[2].__dict__["_handoff_hits"] = []
        with lora_rows.bind(reg), lora_rows.published([0]):
            mx.eval(m(x))
        assert len(layers[2].__dict__["_handoff_hits"]) == 1
    finally:
        remove_control_vectors(m)
        lora_rows.configure(prev_mode, prev_slots)


def test_capture_records_steered_block_outputs():
    d = 16
    m = _Model(_Trunk([_SimpleBlock(d, i) for i in range(4)], d=d))
    ids = [1, 2, 3, 4]
    cv = _make_cv("cap.gguf", 4, d, seed=5)

    with layer_capture(capture_layers(m), positions=1) as rec:
        bare = block_outputs(m, ids, rec)
        mx.eval(bare)

    # cvec installed before layer_capture sits inside it, so capture records
    # the steered output matching llama.cpp's build_cvec -> cb(l_out).
    install_control_vectors(m, [(cv, 2.0)], base_arch="qwen3", mode="static")
    try:
        with layer_capture(capture_layers(m), positions=1) as rec:
            steered = block_outputs(m, ids, rec)
            mx.eval(steered)
        # Block 0 is unsteered -> identical.
        np.testing.assert_allclose(np.asarray(steered[0]), np.asarray(bare[0]), atol=1e-6)
        # Block 1..3 are steered -> differ.
        assert not np.allclose(np.asarray(steered[1]), np.asarray(bare[1]))
    finally:
        remove_control_vectors(m)


def test_apc_row_salt_includes_layer_range_and_preserves_lora_salt():
    a0 = AdapterIdentity("a.gguf", "sha-a", 100)
    # LoRA-only salt stays stable and non-zero.
    s_lora = lora_rows.row_salt([a0], (1.0,))
    assert s_lora != 0
    assert lora_rows.row_salt([a0], (0.0,)) == 0

    # Same control vector file with two different layer ranges MUST produce
    # distinct APC salts, while strength 0 produces 0.
    c1 = CvecIdentity("mood.gguf", "sha-mood", (1, 2, 3))
    c2 = CvecIdentity("mood.gguf", "sha-mood", (2, 3))
    s1 = lora_rows.row_salt([c1], (1.0,))
    s2 = lora_rows.row_salt([c2], (1.0,))
    assert s1 != 0 and s2 != 0 and s1 != s2
    assert lora_rows.row_salt([c1], (0.0,)) == 0
    # Negative vs positive strength produce distinct salts.
    assert lora_rows.row_salt([c1], (-1.0,)) != s1


def test_serve_config_union_cluster_guard_and_request_lora(tmp_path: Path):
    base = tmp_path / "base.gguf"
    base.write_bytes(b"")
    cv_path = tmp_path / "happy.gguf"
    save_control_vector(
        {1: np.ones(8, np.float32), 2: np.ones(8, np.float32)},
        str(cv_path),
        base_arch="qwen3",
        n_layer=3,
    )
    import yaml

    cfg_path = tmp_path / "gmlx.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "models": {
            "m-a": {
                "path": str(base),
                "control_vectors": [
                    {"path": str(cv_path), "strength": 1.0, "layer_range": [1, 2]},
                ],
            },
            "m-b": {
                "path": str(base),
                "control_vectors": [
                    {"path": str(cv_path), "strength": 0.5, "layer_range": [2, 2]},
                ],
            },
            "m-bare": {"path": str(base)},
        }
    }))
    cfg = load_config(str(cfg_path))
    rm_a = resolve_model("m-a", cfg)
    rm_b = resolve_model("m-b", cfg)
    rm_bare = resolve_model("m-bare", cfg)
    models = {"m-a": rm_a, "m-b": rm_b, "m-bare": rm_bare}
    for rm in models.values():
        _fill_adapters(rm, models)

    # All three share one resident entry via unioned load_signature.
    assert rm_a.load_signature() == rm_b.load_signature() == rm_bare.load_signature()
    assert len(rm_a.control_vectors) == 2
    assert rm_a.cvec_slots != rm_b.cvec_slots

    # Cluster splitting refuses models with control vectors.
    setting, _drop = kept_here(rm_a, {}, "auto")
    assert setting == "control_vectors"

    # Per-request strength override and zero-strength bare sharing.
    r_def = request_lora(rm_a, {})
    assert r_def.scales == (1.0, 0.0) and r_def.salt is None
    r_ov = request_lora(rm_a, {"control_vectors": [{"id": "happy.gguf", "strength": -0.5}]})
    assert r_ov.scales == (-0.5, 0.0)
    r_off = request_lora(rm_a, {"control_vectors": [{"id": "happy", "strength": 0.0}]})
    assert r_off.scales == (0.0, 0.0) and r_off.salt == 0
    r_bare = request_lora(rm_bare, {})
    assert r_bare.scales == (0.0, 0.0) and r_bare.salt == 0
    with pytest.raises(AdapterRequestError, match="loads no control vectors"):
        request_lora(rm_bare, {"control_vectors": [{"id": "happy", "strength": 1.0}]})

    # Salted with loaded CvecIdentities distinguishes the two layer-range slots.
    ids = (
        CvecIdentity(str(cv_path), "sha-h", (1, 2)),
        CvecIdentity(str(cv_path), "sha-h", (2,)),
    )
    sa = salted(r_def, ids)
    sb = salted(request_lora(rm_b, {"control_vectors": [{"id": "happy", "strength": 1.0}]}), ids)
    assert sa.salt and sb.salt and sa.salt != sb.salt

    # /v1/models listing exposes control_vectors cleanly (no absolute paths).
    listing = cvec_listing(rm_a)
    assert listing == [{
        "index": 0,
        "name": "happy.gguf",
        "strength": 1.0,
        "sha256": None,
        "layer_range": [1, 2],
    }]


def test_muse_glimmer_preserves_unsteered_fast_path_and_steers_when_on():
    from tests.tune import tiny_train_archs as ta

    model, cfg, _case = ta.build("muse_glimmer")
    model.eval()
    n_layer = ta.num_layers(cfg)
    d = int(cfg["hidden_size"])
    cv = _make_cv("mg.gguf", n_layer, d, seed=31)
    x = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

    # Bare decode baseline across 4 steps (exercises records.py warm->record->replay).
    cache_bare = model.make_cache()
    bare_prefill = model(x, cache=cache_bare)
    bare_steps = [model(mx.array([[5]], dtype=mx.int32), cache=cache_bare) for _ in range(4)]
    mx.eval(bare_prefill, *bare_steps)

    # Rows mode: unsteered row keeps exact parity with bare; steered row
    # changes logits on every decode step (including step 2+ past record warm).
    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        lora_rows.configure("rows", 1)
        install_control_vectors(
            model, [(cv, 1.0)], base_arch="muse-glimmer", config=cfg, mode="rows"
        )
        reg = lora_rows.UidRegistry()
        reg.register(0, (0.0,))
        reg.register(1, (1.5,))
        cache_u = model.make_cache()
        with lora_rows.bind(reg), lora_rows.published([0]):
            assert not cvec_active_for_model(model)
            u_prefill = model(x, cache=cache_u)
            u_steps = [model(mx.array([[5]], dtype=mx.int32), cache=cache_u) for _ in range(4)]
            mx.eval(u_prefill, *u_steps)
        np.testing.assert_allclose(
            np.asarray(u_steps[-1].astype(mx.float32)),
            np.asarray(bare_steps[-1].astype(mx.float32)),
            atol=1e-4,
        )

        cache_s = model.make_cache()
        with lora_rows.bind(reg), lora_rows.published([1]):
            assert cvec_active_for_model(model)
            s_prefill = model(x, cache=cache_s)
            s_steps = [model(mx.array([[5]], dtype=mx.int32), cache=cache_s) for _ in range(4)]
            mx.eval(s_prefill, *s_steps)
        assert not np.allclose(
            np.asarray(s_steps[-1].astype(mx.float32)),
            np.asarray(bare_steps[-1].astype(mx.float32)),
        )
    finally:
        remove_control_vectors(model)
        lora_rows.configure(prev_mode, prev_slots)


def test_qwen35_heterogeneous_batched_prefill_with_lora_rows_and_cvec(monkeypatch):
    """Regression test for pre-existing Qwen3.5 heterogeneous-length batched
    prefill crash (owned.py:279 splitting B=2 into per-row B=1 forwards while
    lora_rows has B=2 published), plus per-row all_off skipping and exact
    match against solo runs."""
    import contextlib
    import types
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.models.qwen35.owned import OwnedQwen3_5LanguageModel, _Q35TextConfig
    from gmlx.models.vlm_text_only import StoppingCriteria
    from gmlx.serve.lora_request import RowLora
    from gmlx.serve.row_sampling import RowSettings

    cfg = dict(
        model_type="qwen3_5", hidden_size=64, num_hidden_layers=4,
        intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        full_attention_interval=4, rms_norm_eps=1e-6, vocab_size=64,
        max_position_embeddings=256,
        rope_parameters={
            "type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )
    outer_cfg = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=2),
        image_token_id=62,
        video_token_id=63,
        vision_start_token_id=61,
    )
    mx.random.seed(41)
    model = OwnedQwen3_5LanguageModel(_Q35TextConfig.from_dict(cfg), config=outer_cfg)
    model.eval()
    cv = _make_cv("q35.gguf", 4, 64, seed=41)

    for cls, attr in (
        (ar.BatchGenerator, "insert"),
        (ar.BatchGenerator, "_next"),
        (ar.GenerationBatch, "_step"),
        (ar.PromptProcessingBatch, "generate"),
        (ar.PromptProcessingBatch, "prompt_step"),
    ):
        monkeypatch.setattr(cls, attr, getattr(cls, attr))
    monkeypatch.setattr(lora_rows, "_channel_installed", lora_rows._channel_installed)
    lora_rows.install_row_channel()
    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        proc = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(
                stopping_criteria=StoppingCriteria([], None)
            )
        )
        p_long = [1, 2, 3, 4, 5, 6, 7]
        p_short = [9, 10, 11]
        rl_on = RowLora((1.0,), np.asarray((1.0,), np.float32), 11, "m")
        rl_off = RowLora((0.0,), np.asarray((0.0,), np.float32), 0, "m")

        def _run_gen(prompts, loras):
            gen = ar.BatchGenerator(
                model, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                completion_batch_size=4, prefill_batch_size=4,
            )
            out: dict[int, list[int]] = {}
            try:
                kw = [
                    {"inputs_embeds": model.model.embed_tokens(mx.array([p]))}
                    for p in prompts
                ]
                rs = [RowSettings(lora=lr) for lr in loras]
                uids = list(gen.insert(prompts, [3] * len(prompts),
                                       prompt_kwargs=kw, row_settings=rs))
                steps = 0
                while gen.has_work:
                    _p, resp = gen.next()
                    for r in resp:
                        out.setdefault(r.uid, []).append(int(r.token))
                    steps += 1
                    assert steps < 50
            finally:
                gen.close()
            return [out[u] for u in uids]

        # Baseline bare batched run (no control vectors installed).
        bare_batched = _run_gen([p_long, p_short], [rl_off, rl_off])

        lora_rows.configure("rows", 1)
        install_control_vectors(
            model, [(cv, 1.0)], base_arch="qwen35", config=cfg, mode="rows"
        )

        # Record row_slice calls and per-row all_off((0,)) during the batched run.
        slice_obs: list[tuple[int, bool]] = []
        orig_slice = lora_rows.row_slice

        @contextlib.contextmanager
        def _spy_slice(row_index: int):
            with orig_slice(row_index):
                slice_obs.append((row_index, lora_rows.all_off((0,))))
                yield

        monkeypatch.setattr(lora_rows, "row_slice", _spy_slice)
        batched = _run_gen([p_long, p_short], [rl_on, rl_off])
        swapped = _run_gen([p_long, p_short], [rl_off, rl_on])
        monkeypatch.setattr(lora_rows, "row_slice", orig_slice)

        # Must actually hit the per-row split, with per-row all_off flipping
        # cleanly on bare rows in both orders.
        assert (0, False) in slice_obs and (1, True) in slice_obs, (
            f"missing expected (row, all_off) observations: {slice_obs}"
        )
        assert (0, True) in slice_obs and (1, False) in slice_obs, (
            f"missing swapped (row, all_off) observations: {slice_obs}"
        )

        # Row 0 steered matches solo steered and differs from bare; row 1 bare
        # matches bare batched identically.
        solo_long = _run_gen([p_long], [rl_on])[0]
        assert batched[0] == solo_long
        assert batched[0] != bare_batched[0]
        assert batched[1] == bare_batched[1]
        # Swapped: row 0 bare matches bare batched; left-padded row 1 steered
        # differs from bare.
        assert swapped[0] == bare_batched[0]
        assert swapped[1] != bare_batched[1]
    finally:
        remove_control_vectors(model)
        lora_rows.configure(prev_mode, prev_slots)


def test_cross_arch_tiny_models_support_cvec_inference():
    """Verify real owned tiny architectures on SUPPORTED_CVEC_ARCHES run
    steered prefill + decode cleanly with equal-count hook verification."""
    from tests.tune import tiny_train_archs as ta

    cases = [
        ("qwen3_moe", "qwen3moe"),
        ("qwen3_5", "qwen35"),
        ("qwen3_5_moe", "qwen35moe"),
        ("qwen3_next", "qwen3next"),
        ("granite_switch", "graniteswitch"),
        ("muse_glimmer", "muse-glimmer"),
        ("kimi_k3", "kimi-k3"),
    ]
    for cfg_name, gguf_arch in cases:
        model, cfg, _case = ta.build(cfg_name)
        model.eval()
        n_layer = ta.num_layers(cfg)
        tc = cfg.get("text_config", cfg)
        d = int(tc["hidden_size"])
        cv = _make_cv(f"{gguf_arch}.gguf", n_layer, d, seed=7)
        x = mx.array([[1, 2, 3]], dtype=mx.int32)

        bare = ta.logits_of(model(x))
        mx.eval(bare)

        install_control_vectors(
            model, [(cv, 1.0)], base_arch=gguf_arch, config=cfg, mode="static"
        )
        try:
            steered = ta.logits_of(model(x))
            mx.eval(steered)
            assert steered.shape == bare.shape
            assert bool(mx.all(mx.isfinite(steered)).item())
            assert not np.allclose(
                np.asarray(steered.astype(mx.float32)),
                np.asarray(bare.astype(mx.float32)),
            ), f"{gguf_arch} output did not change under control vector"
        finally:
            remove_control_vectors(model)


def test_every_allowlisted_arch_covered_by_model_test():
    """Build tiny models for the remaining mlx-lm architectures in
    SUPPORTED_CVEC_ARCHES (including Mixtral under base_arch='llama' and
    Gemma 4 tuple-returning blocks) so every entry in SUPPORTED_CVEC_ARCHES
    has an executed hook-invocation test."""
    from gmlx.load.cvec import SUPPORTED_CVEC_ARCHES
    from gmlx.load.loader import build_model
    from tests.tune import tiny_train_archs as ta

    # (gguf_arch, model_cfg_dict)
    tiny_specs = [
        ("llama", dict(
            model_type="llama", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
        )),
        # Mixtral ships under GGUF arch "llama" -> loader rewrites model_type="mixtral".
        ("llama", dict(
            model_type="mixtral", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            num_local_experts=4, num_experts_per_tok=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
        )),
        ("mistral3", dict(
            model_type="llama", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
        )),
        ("smollm3", dict(
            model_type="smollm3", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
        )),
        ("qwen2", dict(
            model_type="qwen2", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256,
        )),
        ("qwen2moe", dict(
            model_type="qwen2_moe", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, moe_intermediate_size=32,
            shared_expert_intermediate_size=32, num_experts=4,
            num_experts_per_tok=2, decoder_sparse_step=1,
            num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256,
        )),
        ("qwen3", dict(
            model_type="qwen3", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256, tie_word_embeddings=True,
        )),
        ("qwen3vl", dict(
            model_type="qwen3", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256, tie_word_embeddings=True,
        )),
        ("qwen3vlmoe", dict(
            model_type="qwen3_moe", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, moe_intermediate_size=32,
            num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
            mlp_only_layers=[], norm_topk_prob=True,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            rms_norm_eps=1e-6, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256, tie_word_embeddings=False,
        )),
        ("phi3", dict(
            model_type="phi3", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256,
        )),
        ("gemma", dict(
            model_type="gemma", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, vocab_size=64,
        )),
        ("gemma2", dict(
            model_type="gemma2", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, vocab_size=64,
            query_pre_attn_scalar=8.0, attn_logit_softcapping=50.0,
            final_logit_softcapping=30.0,
        )),
        ("gemma3", dict(
            model_type="gemma3_text", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, rms_norm_eps=1e-6, vocab_size=64,
            sliding_window=16, sliding_window_pattern=2,
            query_pre_attn_scalar=8.0,
        )),
        ("gemma4", dict(
            model_type="gemma4_text", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, global_head_dim=8, rms_norm_eps=1e-6, vocab_size=64,
            num_kv_shared_layers=0,
            sliding_window=16, layer_types=["sliding_attention", "full_attention", "sliding_attention"],
            rope_parameters={"sliding_attention": {"rope_theta": 10000.0},
                             "full_attention": {"rope_theta": 10000.0}},
        )),
        ("glm4", dict(
            model_type="glm4", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, partial_rotary_factor=0.5, rms_norm_eps=1e-5,
            vocab_size=64, rope_theta=10000.0, max_position_embeddings=256,
            attention_bias=False,
        )),
        ("glm4moe", dict(
            model_type="glm4_moe", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, moe_intermediate_size=32, n_routed_experts=4,
            n_shared_experts=1, num_experts_per_tok=2, first_k_dense_replace=1,
            n_group=1, topk_group=1, routed_scaling_factor=1.0,
            norm_topk_prob=True, use_qk_norm=False, tie_word_embeddings=False,
            attention_bias=False, rope_scaling=None,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            partial_rotary_factor=0.5, rms_norm_eps=1e-5, vocab_size=64,
            rope_theta=10000.0, max_position_embeddings=256,
        )),
        ("deepseek2", dict(
            model_type="deepseek_v2", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, moe_intermediate_size=32, n_routed_experts=4,
            n_shared_experts=1, num_experts_per_tok=2, first_k_dense_replace=1,
            n_group=1, topk_group=1, routed_scaling_factor=1.0,
            num_attention_heads=4, num_key_value_heads=4,
            kv_lora_rank=8, q_lora_rank=8, qk_nope_head_dim=4,
            qk_rope_head_dim=4, v_head_dim=8, rms_norm_eps=1e-6,
            vocab_size=64, rope_theta=10000.0, max_position_embeddings=256,
            rope_scaling={"factor": 1.0, "beta_fast": 32, "beta_slow": 1,
                          "original_max_position_embeddings": 256},
            scoring_func="sigmoid", topk_method="noaux_tc",
        )),
        ("gpt-oss", dict(
            model_type="gpt_oss", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, num_local_experts=4, num_experts_per_tok=2,
            sliding_window=16, layer_types=["sliding_attention", "full_attention", "sliding_attention"],
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
        )),
        ("granite", dict(
            model_type="granite", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
            max_position_embeddings=256, attention_bias=False, mlp_bias=False,
            embedding_multiplier=1.0, residual_multiplier=1.0,
            attention_multiplier=0.25, logits_scaling=1.0,
        )),
        ("granitehybrid", dict(
            model_type="granitemoehybrid", hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, shared_intermediate_size=32,
            num_attention_heads=4, num_key_value_heads=2,
            num_local_experts=0, num_experts_per_tok=0,
            max_position_embeddings=256, attention_bias=False,
            layer_types=["attention", "attention", "attention"],
            rms_norm_eps=1e-5, vocab_size=64, rope_theta=10000.0,
            embedding_multiplier=1.0, residual_multiplier=1.0,
            attention_multiplier=0.25, logits_scaling=1.0,
        )),
    ]
    covered = {"qwen3moe", "qwen35", "qwen35moe", "qwen3next",
               "graniteswitch", "muse-glimmer", "kimi-k3"}
    x = mx.array([[1, 2, 3]], dtype=mx.int32)
    for gguf_arch, cfg in tiny_specs:
        model, built_cfg = build_model(dict(cfg))
        model.eval()
        n_layer = len(capture_layers(model))
        d = int(built_cfg.get("text_config", built_cfg)["hidden_size"])
        cv = _make_cv(f"{gguf_arch}.gguf", n_layer, d, seed=9)
        bare = ta.logits_of(model(x))
        mx.eval(bare)
        install_control_vectors(
            model, [(cv, 1.0)], base_arch=gguf_arch, config=built_cfg, mode="static"
        )
        try:
            steered = ta.logits_of(model(x))
            mx.eval(steered)
            assert bool(mx.all(mx.isfinite(steered)).item())
            assert not np.allclose(
                np.asarray(steered.astype(mx.float32)),
                np.asarray(bare.astype(mx.float32)),
            ), f"{gguf_arch} ({cfg['model_type']}) did not change under cvec"
        finally:
            remove_control_vectors(model)
        covered.add(gguf_arch)

    assert covered == set(SUPPORTED_CVEC_ARCHES), (
        f"untested SUPPORTED_CVEC_ARCHES entries: {sorted(set(SUPPORTED_CVEC_ARCHES) - covered)}"
    )


def test_qwen35_capture_trunk_unwraps_language_model_and_enforces_hook_check():
    """_model_trunk must unwrap vlm_text_only.LanguageModel to Qwen35TextModel
    so capture.block_outputs runs the cvec equal-count hook check (not skipped
    by _TrunkDone on Qwen35Model)."""
    from gmlx.load.cvec_runtime import _model_trunk
    from gmlx.models.vlm_text_only import Model as TextOnlyModel
    from gmlx.tune.capture import _trunk_owner, block_outputs, layer_capture
    from tests.tune import tiny_train_archs as ta

    raw, cfg, _case = ta.build("qwen3_5")
    raw.eval()
    wrapped = TextOnlyModel(raw, cfg)
    n_layer = ta.num_layers(cfg)
    d = int(cfg.get("text_config", cfg)["hidden_size"])
    cv = _make_cv("q35-cap.gguf", n_layer, d, seed=51)

    expected_trunk = _trunk_owner(wrapped).model
    assert _model_trunk(wrapped) is expected_trunk
    assert _model_trunk(wrapped.language_model) is expected_trunk

    install_control_vectors(
        wrapped.language_model, [(cv, 1.0)], base_arch="qwen35", config=cfg, mode="static"
    )
    try:
        layers = capture_layers(wrapped)
        with layer_capture(layers, positions=1) as rec:
            out = block_outputs(wrapped, [1, 2, 3, 4], rec)
            mx.eval(out)
        assert out.shape == (n_layer, d)

        # Simulate a skipped steered layer (e.g. a broken fast path) and prove
        # the hook-count check fires during capture.block_outputs.
        st = cvec_state(wrapped.language_model)
        assert st is not None
        st.layers[999] = mx.zeros((d,), dtype=mx.float32)
        with pytest.raises(RuntimeError, match="control vector hook mismatch"):
            with layer_capture(layers, positions=1) as rec:
                block_outputs(wrapped, [1, 2, 3, 4], rec)
    finally:
        remove_control_vectors(wrapped.language_model)


def test_kld_and_capture_cli_cvec_wiring(tmp_path: Path):
    """Verify gmlx kld --control-vector planning/refusals and gmlx capture
    cvec_metadata safetensors serialization."""
    import os
    import gguf
    import yaml
    from gmlx.commands import kld
    from gmlx.commands.capture import cvec_metadata

    base = tmp_path / "base.gguf"
    bw = gguf.GGUFWriter(str(base), "qwen3", use_temp_file=False)
    bw.add_uint32("qwen3.block_count", 4)
    bw.add_uint32("qwen3.embedding_length", 8)
    bw.add_tensor("token_embd.weight", np.zeros((16, 8), dtype=np.float32))
    bw.write_header_to_file()
    bw.write_kv_data_to_file()
    bw.write_tensors_to_file()
    bw.close()

    a = tmp_path / "a.lora.gguf"
    aw = gguf.GGUFWriter(str(a), "qwen3", use_temp_file=False)
    aw.add_string("general.type", "adapter")
    aw.add_string("adapter.type", "lora")
    aw.add_float32("adapter.lora.alpha", 4.0)
    aw.add_tensor("blk.0.attn_q.weight.lora_a", np.ones((2, 8), dtype=np.float32))
    aw.add_tensor("blk.0.attn_q.weight.lora_b", np.ones((8, 2), dtype=np.float32))
    aw.write_header_to_file()
    aw.write_kv_data_to_file()
    aw.write_tensors_to_file()
    aw.close()

    v = tmp_path / "v.cvec.gguf"
    save_control_vector(
        {1: np.ones(8, np.float32), 2: np.ones(8, np.float32), 3: np.ones(8, np.float32)},
        str(v),
        base_arch="qwen3",
        n_layer=4,
    )

    # Combined --adapter + --control-vector packs distinct slots cleanly.
    slots, cvec_slots, points = kld.adapter_points(
        [(str(a), 0.5)],
        str(base),
        with_bare=False,
        cvec_items=[(str(v), 1.5), (str(v), -0.5)],
        cvec_layer_range=(1, 3),
    )
    assert len(slots) == 1
    assert len(cvec_slots) == 1
    assert len(points) == 3
    assert points[0].scales == (0.5, 0.0)
    assert points[0].adapter == os.path.abspath(str(a))
    assert points[0].control_vector is None
    assert points[1].scales == (0.0, 1.5)
    assert points[1].adapter is None
    assert points[1].control_vector == os.path.abspath(str(v))
    assert points[2].scales == (0.0, -0.5)
    assert points[2].control_vector == os.path.abspath(str(v))

    # Config entry with control_vectors is refused by kld.resolve_model.
    cfg_file = tmp_path / "gmlx.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "server": {"model_dirs": [str(tmp_path)]},
        "models": {"m": {"path": "base.gguf", "control_vectors": ["v.cvec.gguf"]}},
    }))
    with pytest.raises(kld.Refusal, match="control_vectors"):
        kld.resolve_model("m", str(cfg_file))

    # Capture cvec_metadata serialization on an installed model.
    m = _Model(_Trunk([_SimpleBlock(8, i) for i in range(4)], d=8))
    cv = _make_cv(str(v), 4, 8, seed=19)
    install_control_vectors(m, [(cv, 1.5)], base_arch="qwen3", mode="static")
    try:
        meta = cvec_metadata(m, [(str(v), 1.5)])
        assert len(meta) == 1
        assert meta[0]["file"] == "v.cvec.gguf"
        assert meta[0]["strength"] == 1.5
        assert meta[0]["sha256"] == cv.sha256
        assert meta[0]["layers"] == [1, 2, 3]
    finally:
        remove_control_vectors(m)


def test_llama_cpp_kld_cvec_parity_gated(tmp_path: Path):
    """KQUANT_TEST_GGUF-gated parity test against llama-perplexity --control-vector.
    Skips cleanly when KQUANT_TEST_GGUF or a llama-perplexity binary is absent."""
    import json
    import os
    import re
    import shutil
    import subprocess
    import sys
    from gmlx.load.cvec import cvec_arch_refusal
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.preflight import preflight

    gguf_path = os.environ.get("KQUANT_TEST_GGUF")
    if not gguf_path or not os.path.isfile(gguf_path):
        pytest.skip("KQUANT_TEST_GGUF not set")
    lp = os.environ.get("LLAMA_PERPLEXITY") or shutil.which("llama-perplexity")
    if not lp or not os.path.isfile(lp):
        pytest.skip("llama-perplexity binary not available (set LLAMA_PERPLEXITY)")

    pf = preflight(gguf_path)
    if cvec_arch_refusal(pf.arch) is not None:
        pytest.skip(f"arch {pf.arch!r} not in SUPPORTED_CVEC_ARCHES")
    kv = scan_gguf(gguf_path, include_tensors=False).kv
    n_embd = int(kv[f"{pf.arch}.embedding_length"])
    nextn = int(kv.get(f"{pf.arch}.nextn_predict_layers") or 0)
    n_layer = int(kv[f"{pf.arch}.block_count"]) - nextn

    rng = np.random.default_rng(7)
    vec = rng.standard_normal(n_embd).astype(np.float32)
    vec /= float(np.linalg.norm(vec))
    cv_path = tmp_path / "parity.gguf"
    save_control_vector({1: vec}, str(cv_path), base_arch=pf.arch, n_layer=n_layer)

    text_path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "kld" / "streaming.txt"
    assert text_path.is_file(), f"missing KLD prose fixture: {text_path}"
    logits_bin = tmp_path / "base.logits"

    r_base = subprocess.run(
        [lp, "-m", gguf_path, "-f", str(text_path), "--ctx-size", "128",
         "--chunks", "2", "--kl-divergence-base", str(logits_bin)],
        capture_output=True, text=True, check=False,
    )
    assert r_base.returncode == 0, (
        f"llama-perplexity base run failed (exit {r_base.returncode}):\n"
        f"{r_base.stdout}\n{r_base.stderr}"
    )
    r_kld = subprocess.run(
        [lp, "-m", gguf_path, "--ctx-size", "128", "--chunks", "2",
         "--kl-divergence-base", str(logits_bin), "--kl-divergence",
         "--control-vector-scaled", f"{cv_path}:5.0"],
        capture_output=True, text=True, check=False,
    )
    assert r_kld.returncode == 0, (
        f"llama-perplexity kld run failed (exit {r_kld.returncode}):\n"
        f"{r_kld.stdout}\n{r_kld.stderr}"
    )
    m = re.search(r"Mean\s+KLD:\s+([0-9.eE+-]+)", r_kld.stdout + r_kld.stderr)
    assert m is not None, (
        f"could not parse llama-perplexity Mean KLD:\n{r_kld.stdout}\n{r_kld.stderr}"
    )
    ref_kld = float(m.group(1))

    env = dict(os.environ, MLX_ENABLE_TF32="0")
    r_gmlx = subprocess.run(
        [sys.executable, "-m", "gmlx", "kld", gguf_path,
         "--text", str(text_path), "--ctx", "128", "--chunks", "2",
         "--control-vector", f"{cv_path}:5.0", "--json"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_gmlx.returncode == 0, (
        f"gmlx kld failed (exit {r_gmlx.returncode}):\n{r_gmlx.stdout}\n{r_gmlx.stderr}"
    )
    lines = [json.loads(ln) for ln in r_gmlx.stdout.splitlines() if ln.strip()]
    res = [ln for ln in lines if ln.get("event") == "result"]
    assert len(res) == 1
    got_kld = float(res[0]["mean_kld"])
    assert ref_kld > 1e-4 and got_kld > 1e-4, (
        f"expected non-trivial KLD, got gmlx={got_kld} ref={ref_kld}"
    )
    assert abs(got_kld - ref_kld) <= max(0.0005, 0.10 * ref_kld), (
        f"gmlx kld {got_kld} vs llama-perplexity {ref_kld}"
    )
