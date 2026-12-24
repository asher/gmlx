"""In-place LoRA slot and control-vector reload tests.

Covers linear LoRA (slot 0 and non-contiguous extra slots matched by .slot),
rank/alpha changes, Llama qk_permute, token-embedding LoRA (_lora_bt rebuild),
expert LoRA (preserving streaming .owner), target-set mismatch refusal,
corrupt-file refusal, plain recorded-graph invalidation (never block=True),
and control-vector reload preserving layer_range and rotating row_salt.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from f32_exact import f32_exact
from gmlx import lora_rows
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
import gmlx.load.adapter as adapter
from gmlx.load.cvec import load_control_vector, save_control_vector
from gmlx.load.cvec_runtime import cvec_state, install_control_vectors
import gmlx.load.modules as modules
from gmlx.load.transforms import qk_permute_wire

gguf = pytest.importorskip("gguf")


@pytest.fixture(autouse=True)
def _reset_lora_rows():
    lora_rows.configure("static", 1)
    yield
    lora_rows.configure("static", 1)


def _lm(path, a, b, scale, *, transform="passthrough", experts=False,
        embedding=False):
    if embedding:
        rank = int(a.shape[1])
    elif experts:
        rank = int(a.shape[1])
    else:
        rank = int(a.shape[0])
    return adapter.LoraModule(
        module_path=path, a=a, b=b, rank=rank, scale=scale,
        transform=transform, experts=experts, embedding=embedding)


def _plan(modules_map, *, alpha=16.0, arch="qwen3", nbytes=0):
    return adapter.LoraAdapter(
        alpha=alpha, arch=arch, modules=modules_map, nbytes=nbytes)


class _TwoProj(nn.Module):
    def __init__(self, in_dims=4, out_q=8, out_k=4):
        super().__init__()
        self.q_proj = nn.Linear(in_dims, out_q, bias=False)
        self.k_proj = nn.Linear(in_dims, out_k, bias=False)
        self.v_proj = nn.Linear(in_dims, out_k, bias=False)


@f32_exact
def test_replace_linear_slot0_and_extra_slot_matched_by_slot_id():
    """Slot matching keys on .slot (never _kq_extra list index): slot 2 sits
    at _kq_extra[0] on q_proj (primary=0) and at _kq_extra[0] on v_proj
    (primary=1), while k_proj holds only slot 0."""
    mx.random.seed(10)
    m = _TwoProj(4, 6, 4)
    x = mx.random.normal((2, 3, 4))

    # Slot 0 targets q_proj and k_proj.
    a0_q, b0_q = mx.random.normal((2, 4)), mx.random.normal((6, 2))
    a0_k, b0_k = mx.random.normal((2, 4)), mx.random.normal((4, 2))
    modules.install_lora_adapter(
        m, _plan({
            "q_proj": _lm("q_proj", a0_q, b0_q, 1.0),
            "k_proj": _lm("k_proj", a0_k, b0_k, 1.0),
        }), slot=0)

    # Slot 1 targets v_proj only (so v_proj.slot == 1).
    a1_v, b1_v = mx.random.normal((2, 4)), mx.random.normal((4, 2))
    modules.install_lora_adapter(
        m, _plan({"v_proj": _lm("v_proj", a1_v, b1_v, 0.5)}), slot=1)

    # Slot 2 targets q_proj and v_proj (at _kq_extra[0] on both!).
    a2_q, b2_q = mx.random.normal((2, 4)), mx.random.normal((6, 2))
    a2_v, b2_v = mx.random.normal((2, 4)), mx.random.normal((4, 2))
    modules.install_lora_adapter(
        m, _plan({
            "q_proj": _lm("q_proj", a2_q, b2_q, 0.75),
            "v_proj": _lm("v_proj", a2_v, b2_v, 0.75),
        }), slot=2)

    assert m.q_proj.slots == (0, 2)
    assert m.v_proj.slots == (1, 2)
    assert m.k_proj.slots == (0,)

    # Prime cached _kq_tables before reload.
    lora_rows.configure("rows", 3)
    with lora_rows.tuple_scope((1.0, 1.0, 1.0), rows=2):
        _ = m.q_proj(x), m.k_proj(x), m.v_proj(x)
    assert m.q_proj._kq_tables and m.v_proj._kq_tables

    # Replace slot 2 with higher rank (2 -> 5) and different scale (0.75 -> 2.0).
    na2_q, nb2_q = mx.random.normal((5, 4)), mx.random.normal((6, 5))
    na2_v, nb2_v = mx.random.normal((5, 4)), mx.random.normal((4, 5))
    n = modules.replace_lora_slot(
        m, _plan({
            "q_proj": _lm("q_proj", na2_q, nb2_q, 2.0),
            "v_proj": _lm("v_proj", na2_v, nb2_v, 2.0),
        }), slot=2)
    assert n == 2
    assert m.q_proj._kq_tables == {}
    assert m.v_proj._kq_tables == {}

    # Slot 2 reflects new rank & scale; slots 0 and 1 are untouched.
    with lora_rows.tuple_scope((0.0, 0.0, 1.0), rows=2):
        ref_q2 = m.q_proj.base(x) + 2.0 * ((x @ na2_q.T) @ nb2_q.T)
        ref_v2 = m.v_proj.base(x) + 2.0 * ((x @ na2_v.T) @ nb2_v.T)
        assert mx.allclose(m.q_proj(x), ref_q2, atol=1e-4)
        assert mx.allclose(m.v_proj(x), ref_v2, atol=1e-4)
    with lora_rows.tuple_scope((1.0, 1.0, 0.0), rows=2):
        ref_q0 = m.q_proj.base(x) + 1.0 * ((x @ a0_q.T) @ b0_q.T)
        ref_v1 = m.v_proj.base(x) + 0.5 * ((x @ a1_v.T) @ b1_v.T)
        assert mx.allclose(m.q_proj(x), ref_q0, atol=1e-4)
        assert mx.allclose(m.v_proj(x), ref_v1, atol=1e-4)

    # Also replace slot 0 with smaller rank (2 -> 1) and new alpha/scale.
    na0_q, nb0_q = mx.random.normal((1, 4)), mx.random.normal((6, 1))
    na0_k, nb0_k = mx.random.normal((1, 4)), mx.random.normal((4, 1))
    n0 = modules.replace_lora_slot(
        m, _plan({
            "q_proj": _lm("q_proj", na0_q, nb0_q, 3.0),
            "k_proj": _lm("k_proj", na0_k, nb0_k, 3.0),
        }), slot=0)
    assert n0 == 2
    with lora_rows.tuple_scope((1.0, 0.0, 0.0), rows=2):
        ref_q0_new = m.q_proj.base(x) + 3.0 * ((x @ na0_q.T) @ nb0_q.T)
        ref_k0_new = m.k_proj.base(x) + 3.0 * ((x @ na0_k.T) @ nb0_k.T)
        assert mx.allclose(m.q_proj(x), ref_q0_new, atol=1e-4)
        assert mx.allclose(m.k_proj(x), ref_k0_new, atol=1e-4)


@f32_exact
def test_replace_llama_qk_permute_applies_head_counts():
    mx.random.seed(21)
    in_dims, out_q, out_k, n_head, n_kv = 4, 8, 4, 2, 1
    m = _TwoProj(in_dims, out_q, out_k)
    aq1, bq1 = mx.random.normal((2, in_dims)), mx.random.normal((out_q, 2))
    ak1, bk1 = mx.random.normal((2, in_dims)), mx.random.normal((out_k, 2))
    modules.install_lora_adapter(
        m, _plan({
            "q_proj": _lm("q_proj", aq1, bq1, 1.0, transform="qk_permute"),
            "k_proj": _lm("k_proj", ak1, bk1, 1.0, transform="qk_permute"),
        }, arch="llama"), n_head=n_head, n_head_kv=n_kv, slot=0)

    aq2, bq2 = mx.random.normal((4, in_dims)), mx.random.normal((out_q, 4))
    ak2, bk2 = mx.random.normal((4, in_dims)), mx.random.normal((out_k, 4))
    modules.replace_lora_slot(
        m, _plan({
            "q_proj": _lm("q_proj", aq2, bq2, 0.5, transform="qk_permute"),
            "k_proj": _lm("k_proj", ak2, bk2, 0.5, transform="qk_permute"),
        }, arch="llama"), n_head=n_head, n_head_kv=n_kv, slot=0)

    assert mx.array_equal(m.q_proj.lora_b, qk_permute_wire(bq2, n_head))
    assert mx.array_equal(m.k_proj.lora_b, qk_permute_wire(bk2, n_kv))
    x = mx.random.normal((2, in_dims))
    ref_q = m.q_proj.base(x) + 0.5 * ((x @ aq2.T) @ qk_permute_wire(bq2, n_head).T)
    assert mx.allclose(m.q_proj(x), ref_q, atol=1e-4)


@f32_exact
def test_replace_embedding_lora_rebuilds_lora_bt_on_slot0_and_extra():
    class _EmbModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(12, 6)

    mx.random.seed(33)
    m = _EmbModel()
    a0 = mx.random.normal((12, 2))
    b0 = mx.random.normal((6, 2))
    a1 = mx.random.normal((12, 2))
    b1 = mx.random.normal((6, 2))
    modules.install_lora_adapter(
        m, _plan({"embed_tokens": _lm("embed_tokens", a0, b0, 1.0, embedding=True)}),
        slot=0)
    modules.install_lora_adapter(
        m, _plan({"embed_tokens": _lm("embed_tokens", a1, b1, 0.5, embedding=True)}),
        slot=1)
    assert isinstance(m.embed_tokens, modules.LoRAKQuantEmbedding)
    assert m.embed_tokens.slots == (0, 1)

    # Replace slot 1 with rank 3 and scale 1.5.
    na1 = mx.random.normal((12, 3))
    nb1 = mx.random.normal((6, 3))
    modules.replace_lora_slot(
        m, _plan({"embed_tokens": _lm("embed_tokens", na1, nb1, 1.5, embedding=True)}),
        slot=1)

    ids = mx.array([[1, 4, 9], [0, 3, 11]])
    lora_rows.configure("rows", 2)
    with lora_rows.tuple_scope((0.0, 1.0), rows=2):
        got = m.embed_tokens(ids)
    ref = m.embed_tokens.base(ids) + 1.5 * (na1[ids] @ nb1.T)
    assert mx.allclose(got, ref, atol=1e-4)

    # Replace slot 0 with rank 1 and scale 0.25.
    na0 = mx.random.normal((12, 1))
    nb0 = mx.random.normal((6, 1))
    modules.replace_lora_slot(
        m, _plan({"embed_tokens": _lm("embed_tokens", na0, nb0, 0.25, embedding=True)}),
        slot=0)
    with lora_rows.tuple_scope((1.0, 0.0), rows=2):
        got0 = m.embed_tokens(ids)
    ref0 = m.embed_tokens.base(ids) + 0.25 * (na0[ids] @ nb0.T)
    assert mx.allclose(got0, ref0, atol=1e-4)


@f32_exact
def test_replace_expert_lora_preserves_owner_and_clears_tables():
    class _MoEHolder(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.switch_mlp = glu

    mx.random.seed(44)
    d, inter, experts = 8, 12, 4
    glu = SwitchGLU(d, inter, experts)
    for name in ("gate_proj", "up_proj", "down_proj"):
        leaf = getattr(glu, name)
        leaf.weight = mx.random.normal(leaf.weight.shape) * 0.25
    glu.eval()
    m = _MoEHolder(glu)

    a0 = mx.random.normal((experts, 2, inter))
    b0 = mx.random.normal((experts, d, 2))
    a1 = mx.random.normal((experts, 2, inter))
    b1 = mx.random.normal((experts, d, 2))
    modules.install_lora_adapter(
        m, _plan({"switch_mlp.down_proj": _lm("switch_mlp.down_proj", a0, b0, 1.0, experts=True)}),
        slot=0)
    modules.install_lora_adapter(
        m, _plan({"switch_mlp.down_proj": _lm("switch_mlp.down_proj", a1, b1, 0.5, experts=True)}),
        slot=1)

    lo0 = m.switch_mlp.down_proj._kq_lora
    lo1 = m.switch_mlp.down_proj._kq_lora_extra[0]
    sentinel_owner = lambda: np.arange(experts, dtype=np.int32)  # noqa: E731
    lo1.owner = sentinel_owner

    # Prime cached tables on both stamps.
    x = mx.random.normal((1, 2, d))
    idx = mx.array([[[0, 2], [1, 3]]], dtype=mx.uint32)
    lora_rows.configure("rows", 2)
    with lora_rows.tuple_scope((1.0, 1.0), rows=1):
        _ = m.switch_mlp(x, idx)
    assert lo0._tables and lo1._tables

    # Replace slot 1 with rank 3, scale 2.0, keeping owner intact.
    na1 = mx.random.normal((experts, 3, inter))
    nb1 = mx.random.normal((experts, d, 3))
    modules.replace_lora_slot(
        m, _plan({"switch_mlp.down_proj": _lm("switch_mlp.down_proj", na1, nb1, 2.0, experts=True)}),
        slot=1)
    assert lo1.owner is sentinel_owner
    assert lo1._tables == {}
    assert lo1.a_t.shape == (experts, inter, 3)
    assert lo1.b_t.shape == (experts, 3, d)
    assert lo1.scale == 2.0

    # Verify numerical forward with slot 1 active matches independent reference.
    lo1.owner = None
    with lora_rows.tuple_scope((0.0, 0.0), rows=1):
        y_base = m.switch_mlp(x, idx)
    with lora_rows.tuple_scope((0.0, 1.0), rows=1):
        y_s1 = m.switch_mlp(x, idx)
    xe = mx.expand_dims(x, (-2, -3))
    h = m.switch_mlp.activation(m.switch_mlp.up_proj(xe, idx),
                                m.switch_mlp.gate_proj(xe, idx))
    # Compute reference delta per token and routed expert.
    ref_delta = np.zeros(y_base.shape, dtype=np.float32)
    hn = np.array(h.astype(mx.float32))
    an, bn, idn = np.array(na1), np.array(nb1), np.array(idx)
    for li in range(2):
        for ki in range(2):
            e = int(idn[0, li, ki])
            ref_delta[0, li, ki] = 2.0 * ((hn[0, li, ki, 0] @ an[e].T) @ bn[e].T)
    assert mx.allclose(y_s1 - y_base, mx.array(ref_delta), atol=1e-4)


def test_target_mismatch_raises_and_leaves_weights_untouched():
    mx.random.seed(55)
    m = _TwoProj(4, 4, 4)
    a0, b0 = mx.random.normal((2, 4)), mx.random.normal((4, 2))
    modules.install_lora_adapter(
        m, _plan({"q_proj": _lm("q_proj", a0, b0, 1.0)}), slot=0)
    before_a = np.array(m.q_proj.lora_a)

    # Adding k_proj fails with AdapterTargetMismatchError.
    with pytest.raises(modules.AdapterTargetMismatchError, match="POST /unload"):
        modules.replace_lora_slot(
            m, _plan({
                "q_proj": _lm("q_proj", mx.ones((2, 4)), mx.ones((4, 2)), 1.0),
                "k_proj": _lm("k_proj", mx.ones((2, 4)), mx.ones((4, 2)), 1.0),
            }), slot=0)
    assert np.array_equal(np.array(m.q_proj.lora_a), before_a)

    # Removing q_proj (replacing with k_proj only) also fails.
    with pytest.raises(modules.AdapterTargetMismatchError, match="POST /unload"):
        modules.replace_lora_slot(
            m, _plan({
                "k_proj": _lm("k_proj", mx.ones((2, 4)), mx.ones((4, 2)), 1.0),
            }), slot=0)
    assert np.array_equal(np.array(m.q_proj.lora_a), before_a)


def test_corrupt_gguf_file_refused_before_touching_weights(tmp_path):
    mx.random.seed(66)
    m = _TwoProj(4, 4, 4)
    a0, b0 = mx.random.normal((2, 4)), mx.random.normal((4, 2))
    modules.install_lora_adapter(
        m, _plan({"q_proj": _lm("q_proj", a0, b0, 1.0)}), slot=0)
    before_a = np.array(m.q_proj.lora_a)

    bad_path = tmp_path / "corrupt.gguf"
    bad_path.write_bytes(b"NOT_A_GGUF_FILE")
    with pytest.raises(Exception):
        plan = adapter.load_lora_adapter(str(bad_path), base_arch="qwen3")
        adapter.replace_gguf_adapter_slot(m, {}, plan, slot=0)
    assert np.array_equal(np.array(m.q_proj.lora_a), before_a)


def test_invalidate_recorded_graphs_never_passes_block_true(monkeypatch):
    """Plain invalidate() / invalidate_verify_compile() across all 5 modules,
    never block=True (which would permanently disable recorded paths)."""
    calls = []

    q4 = types.ModuleType("gmlx.models.qwen4_exp.model")
    q4.invalidate_verify_compile = lambda *a, **kw: calls.append(("qwen4_exp", a, kw))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gmlx.models.qwen4_exp.model", q4)

    rec_names = (
        "gmlx.models.inkling2.records",
        "gmlx.models.hy_v4_flash.records",
        "gmlx.models.deepseek_v41.records",
        "gmlx.models.muse_glimmer.records",
    )
    for name in rec_names:
        mod = types.ModuleType(name)
        mod.invalidate = lambda *a, _n=name, **kw: calls.append((_n, a, kw))  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, mod)

    modules.invalidate_recorded_graphs()

    assert [c[0] for c in calls] == ["qwen4_exp", *rec_names]
    for _name, args, kw in calls:
        assert args == ()
        assert kw == {}


@f32_exact
def test_cvec_reload_preserves_layer_range_and_rotates_salt(tmp_path):
    class _Block(nn.Module):
        def __call__(self, x, mask=None, cache=None):
            return x

    class _Trunk(nn.Module):
        def __init__(self, n_layer=5, d=6):
            super().__init__()
            self.layers = [_Block() for _ in range(n_layer)]
            self.args = SimpleNamespace(num_hidden_layers=n_layer, hidden_size=d)

        def __call__(self, x, cache=None):
            h = x
            for layer in self.layers:
                h = layer(h)
            return h

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Trunk(5, 6)
            self.args = self.model.args

    cv_path = tmp_path / "mood.gguf"
    v1 = {k: np.full((6,), float(k), dtype=np.float32) for k in range(1, 5)}
    save_control_vector(v1, str(cv_path), base_arch="qwen3", n_layer=5)

    model = _Model()
    # Install scoped to layers 2..3 (ignoring layers 1 and 4).
    cv_orig = load_control_vector(
        str(cv_path), base_arch="qwen3", n_layer=5, n_embd=6,
        layer_range=(2, 3))
    state1 = install_control_vectors(
        model, [(cv_orig, 1.0)], base_arch="qwen3", mode="rows", slot_offset=0)
    assert state1.steered_indices == (2, 3)
    assert state1.sources[0][0].layer_range == (2, 3)
    salt1 = lora_rows.row_salt(state1.identities, (1.0,))

    x = mx.zeros((1, 1, 6), dtype=mx.float32)
    lora_rows.configure("rows", 1)
    with lora_rows.tuple_scope((1.0,), rows=1):
        out1 = model.model(x)
    # Layers 2 and 3 sum to 2 + 3 = 5.
    assert mx.allclose(out1, mx.full((1, 1, 6), 5.0), atol=1e-5)

    # Rewrite file with new values across all layers 1..4; reload must keep (2, 3).
    v2 = {k: np.full((6,), float(k) * 10.0, dtype=np.float32) for k in range(1, 5)}
    save_control_vector(v2, str(cv_path), base_arch="qwen3", n_layer=5)

    orig_lr = cvec_state(model).sources[0][0].layer_range
    cv_new = load_control_vector(
        str(cv_path), base_arch="qwen3", n_layer=5, n_embd=6,
        layer_range=orig_lr)
    state2 = install_control_vectors(
        model, [(cv_new, 1.0)], base_arch="qwen3", mode="rows", slot_offset=0)
    assert state2.steered_indices == (2, 3)
    assert state2.sources[0][0].layer_range == (2, 3)
    salt2 = lora_rows.row_salt(state2.identities, (1.0,))
    assert salt2 != salt1

    with lora_rows.tuple_scope((1.0,), rows=1):
        out2 = model.model(x)
    # Layers 2 and 3 sum to 20 + 30 = 50 (not 10+20+30+40=100).
    assert mx.allclose(out2, mx.full((1, 1, 6), 50.0), atol=1e-5)


def test_prepare_lora_slot_shape_guards_and_prebuilt_no_eval(monkeypatch):
    """Embedding rank mismatch and non-3D expert tensors raise ValueError
    cleanly before swapaxes; apply_prepared_lora_slot passes prebuilt=True
    to LoRAKQuantLinear.replace_slot so the fenced swap skips mx.eval."""
    class _EmbModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(12, 6)

    em = _EmbModel()
    modules.install_lora_adapter(
        em, _plan({"embed_tokens": _lm(
            "embed_tokens", mx.zeros((12, 2)), mx.zeros((6, 2)), 1.0,
            embedding=True)}), slot=0)
    with pytest.raises(ValueError, match="mismatched ranks"):
        modules.prepare_lora_slot(
            em, _plan({"embed_tokens": _lm(
                "embed_tokens", mx.zeros((12, 2)), mx.zeros((6, 3)), 1.0,
                embedding=True)}), slot=0)

    class _MoEHolder(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.switch_mlp = glu

    glu = SwitchGLU(8, 12, 4)
    mh = _MoEHolder(glu)
    modules.install_lora_adapter(
        mh, _plan({"switch_mlp.down_proj": _lm(
            "switch_mlp.down_proj", mx.zeros((4, 2, 12)), mx.zeros((4, 8, 2)),
            1.0, experts=True)}), slot=0)
    bad_lm = adapter.LoraModule(
        module_path="switch_mlp.down_proj", a=mx.zeros((2, 12)),
        b=mx.zeros((8, 2)), rank=2, scale=1.0, experts=True)
    with pytest.raises(ValueError, match="expected 3D tensors"):
        modules.prepare_lora_slot(
            mh, _plan({"switch_mlp.down_proj": bad_lm}), slot=0)

    # Prepared linear swap runs with zero mx.eval calls on-fence.
    m = _TwoProj(4, 4, 4)
    modules.install_lora_adapter(
        m, _plan({"q_proj": _lm("q_proj", mx.zeros((2, 4)), mx.zeros((4, 2)), 1.0)}),
        slot=0)
    prep = modules.prepare_lora_slot(
        m, _plan({"q_proj": _lm("q_proj", mx.ones((3, 4)), mx.ones((4, 3)), 0.5)}),
        slot=0)
    eval_calls = []
    monkeypatch.setattr(mx, "eval", lambda *a, **kw: eval_calls.append(a))
    modules.apply_prepared_lora_slot(prep, invalidate=False)
    assert eval_calls == []
    assert m.q_proj.lora_a.shape == (3, 4)
