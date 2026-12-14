"""layer_capture and block_outputs on minted models of the shapes the hook
must handle: plain layers, tuple returns, a fused subclass that calls its
base through super() and hands the next layer its output, and a wide
hyper-connection residual. Each forward stops after the trunk."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx.models.vlm_text_only import TextOnlyModel
from gmlx.tune.capture import block_outputs, capture_layers, layer_capture

_D, _VOCAB = 16, 32
_IDS = [3, 1, 4, 1, 5, 9, 2]


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def _weight(seed: int) -> mx.array:
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal((_D, _D)).astype(np.float32) * 0.2)


class _Block(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        self.w = _weight(seed)

    def __call__(self, x, mask=None, cache=None):
        return x + mx.tanh(x @ self.w)


class _TupleBlock(_Block):
    def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=0):
        h = super().__call__(x)
        return h, (h * 2, h * 3), offset + x.shape[1]


class _Fused(_Block):
    """Calls its base through super(), and reuses what the previous fused
    layer handed it only when the handed array is its very input."""

    def __call__(self, x, mask=None, cache=None):
        ho = self.__dict__.pop("_handoff", None)
        if ho is not None and ho[0] is x:
            self.__dict__["_hits"].append(1)
        out = super().__call__(x)
        nxt = self.__dict__.get("_next")
        if nxt is not None:
            nxt.__dict__["_handoff"] = (out, None)
        return out


class _Wide(_Block):
    """A layer on the [B, T, streams, D] residual of a hyper-connection
    model."""

    def __call__(self, x, mask=None, cache=None):
        mix = mx.arange(1, x.shape[2] + 1, dtype=mx.float32)[None, None, :, None]
        return x + mx.tanh(x @ self.w) * mix


class _Trunk(nn.Module):
    def __init__(self, layers, streams: int = 0, run: int | None = None):
        super().__init__()
        rng = np.random.default_rng(7)
        self.embed = mx.array(rng.standard_normal((_VOCAB, _D)).astype(np.float32))
        self.layers = layers
        self.streams = streams
        self.run = len(layers) if run is None else run
        self.seen: list = []

    def __call__(self, inputs, cache=None, keep_last=0):
        self.seen.append(keep_last)
        h = self.embed[inputs]
        if self.streams:
            h = mx.broadcast_to(h[:, :, None, :], (*h.shape[:2], self.streams, _D))
        for layer in self.layers[:self.run]:
            out = layer(h)
            if isinstance(out, tuple):
                assert len(out) == 3
                out = out[0]
            h = out
        return h


class _LM(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.model = trunk

    def __call__(self, inputs, cache=None):
        self.model(inputs, cache=cache)
        raise AssertionError("the head ran")

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [None] * len(self.layers)


class _Nested(nn.Module):
    """The qwen3.5 shape: the text model sits under ``language_model``."""

    def __init__(self, trunk):
        super().__init__()
        self.language_model = _LM(trunk)

    def __call__(self, inputs, cache=None):
        return self.language_model(inputs, cache=cache)

    @property
    def layers(self):
        return self.language_model.layers

    def make_cache(self):
        return self.language_model.make_cache()


def _wrap(trunk, nested=False):
    inner = _Nested(trunk) if nested else _LM(trunk)
    return TextOnlyModel(inner, config={"model_type": "toy"})


def _reference(trunk, positions: int) -> np.ndarray:
    """Each layer's output, the streams averaged, over the last
    ``positions`` columns, from a plain loop with no hook."""
    h = trunk.embed[mx.array([_IDS])]
    if trunk.streams:
        h = mx.broadcast_to(h[:, :, None, :], (*h.shape[:2], trunk.streams, _D))
    rows = []
    for layer in trunk.layers[:trunk.run]:
        out = layer(h)
        h = out[0] if isinstance(out, tuple) else out
        a = np.array(h, dtype=np.float32)
        if a.ndim == 4:
            a = a.mean(axis=2)
        rows.append(a[0, -positions:].mean(axis=0))
    return np.stack(rows)


def _capture(model, positions: int, n_layer=None) -> np.ndarray:
    layers = capture_layers(model, n_layer)
    with layer_capture(layers, positions) as rec:
        out = block_outputs(model, _IDS, rec)
    return np.array(out)


@pytest.mark.parametrize("positions, nested", [(1, False), (3, False), (50, False), (2, True)])
def test_plain_layers_match_the_loop_and_skip_the_head(positions, nested):
    trunk = _Trunk([_Block(i) for i in range(3)])
    got = _capture(_wrap(trunk, nested), positions)
    assert got.shape == (3, _D)
    np.testing.assert_allclose(got, _reference(trunk, positions), rtol=1e-5, atol=1e-6)
    # Every layer runs every column.
    assert trunk.seen == [None]


def test_tuple_returns_record_the_hidden_state():
    trunk = _Trunk([_TupleBlock(i) for i in range(3)])
    got = _capture(_wrap(trunk), 2)
    np.testing.assert_allclose(got, _reference(trunk, 2), rtol=1e-5, atol=1e-6)


def test_fused_layers_record_once_and_keep_the_handoff():
    hits: list = []
    kinds = [_Fused, _Fused, _Block, _Fused, _Fused]
    layers = [k(i) for i, k in enumerate(kinds)]
    for a, b in zip(layers, layers[1:]):
        if isinstance(a, _Fused):
            a.__dict__["_hits"] = hits
            if isinstance(b, _Fused):
                a.__dict__["_next"] = b
    layers[-1].__dict__["_hits"] = hits
    trunk = _Trunk(layers)
    want = _reference(trunk, 2)
    assert len(hits) == 2
    hits.clear()
    fused_call, block_call = _Fused.__call__, _Block.__call__
    got = _capture(_wrap(trunk), 2)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    # The wrapper hands back the layer's own array, so each reuse still fires.
    assert len(hits) == 2
    assert _Fused.__call__ is fused_call and _Block.__call__ is block_call


def test_inherited_call_is_restored_as_inherited():
    class _Plain(_Block):
        pass

    trunk = _Trunk([_Plain(0), _Plain(1)])
    _capture(_wrap(trunk), 1)
    assert "__call__" not in _Plain.__dict__


def test_streams_are_averaged():
    trunk = _Trunk([_Wide(i) for i in range(2)], streams=4)
    got = _capture(_wrap(trunk), 2)
    np.testing.assert_allclose(got, _reference(trunk, 2), rtol=1e-5, atol=1e-6)


def test_trailing_layers_past_the_trunk_are_left_out():
    # Two blocks after the trunk's layers, as an MTP or nextn block sits.
    trunk = _Trunk([_Block(i) for i in range(5)], run=3)
    got = _capture(_wrap(trunk), 1, n_layer=3)
    np.testing.assert_allclose(got, _reference(trunk, 1), rtol=1e-5, atol=1e-6)


def test_a_layer_that_never_ran_is_an_error():
    trunk = _Trunk([_Block(i) for i in range(3)], run=2)
    with pytest.raises(RuntimeError, match=r"layers \[2\] ran \[0\] times"):
        _capture(_wrap(trunk), 1)


def test_layers_run_plain_outside_the_block():
    layer = _Block(0)
    trunk = _Trunk([layer])
    model = _wrap(trunk)
    with layer_capture(capture_layers(model), 1):
        pass
    assert "_gmlx_capture_idx" not in layer.__dict__
    x = mx.ones((1, 2, _D))
    np.testing.assert_allclose(np.array(layer(x)), np.array(x + mx.tanh(x @ layer.w)))


def _expand(x, residual, post, comb):
    """A stand-in for the hyper-connection expand of a carry."""
    return residual * comb + x[:, :, None, :] * post


class _Carry(_Block):
    """A deepseek-v4 layer in carry mode on its short-step route: it hands
    back the residual before its last expand, with that expand pending.
    The next layer, or the trunk after the last one, applies it."""

    def __call__(self, h, carry=None):
        if carry is not None:
            h = _expand(*carry)
        h = h + mx.tanh(h @ self.w)
        x = mx.tanh(h.mean(axis=2) @ self.w)
        s = h.shape[2]
        post = mx.arange(1, s + 1, dtype=mx.float32)[None, None, :, None]
        comb = mx.full((1, 1, s, 1), 0.5)
        return h, (x, h, post, comb)


class _CarryTrunk(_Trunk):
    def __call__(self, inputs, cache=None, keep_last=0):
        h = mx.broadcast_to(self.embed[inputs][:, :, None, :],
                            (1, inputs.shape[1], self.streams, _D))
        carry = None
        for layer in self.layers:
            h, carry = layer(h, carry=carry)
        return _expand(*carry)


def test_a_pending_expand_is_recorded_expanded(monkeypatch):
    from gmlx.models.deepseek_v4 import hyper_connection

    monkeypatch.setattr(hyper_connection, "hc_expand_m1", _expand)
    trunk = _CarryTrunk([_Carry(i) for i in range(3)], streams=4)
    h = mx.broadcast_to(trunk.embed[mx.array([_IDS])][:, :, None, :], (1, len(_IDS), 4, _D))
    want, carry = [], None
    for layer in trunk.layers:
        h, carry = layer(h, carry=carry)
        want.append(np.array(_expand(*carry)).mean(axis=2)[0, -2:].mean(axis=0))
    got = _capture(_wrap(trunk), 2)
    np.testing.assert_allclose(got, np.stack(want), rtol=1e-5, atol=1e-6)


class _AltUp(_Block):
    """A gemma-3n layer: the AltUp streams lead, ``[streams, B, T, D]``."""

    def __call__(self, x, mask=None, cache=None):
        mix = mx.arange(1, x.shape[0] + 1, dtype=mx.float32)[:, None, None, None]
        return x + mx.tanh(x @ self.w) * mix


class _AltUpTrunk(_Trunk):
    def __call__(self, inputs, cache=None, keep_last=0):
        h = self.embed[inputs]
        h = mx.stack([h * (i + 1) for i in range(self.streams)])
        for layer in self.layers:
            h = layer(h)
        return h


def test_altup_streams_record_the_active_stream():
    trunk = _AltUpTrunk([_AltUp(i) for i in range(2)], streams=4)
    h = mx.stack([trunk.embed[mx.array([_IDS])] * (i + 1) for i in range(4)])
    want = []
    for layer in trunk.layers:
        h = layer(h)
        want.append(np.array(h)[0, 0, -2:].mean(axis=0))
    got = _capture(_wrap(trunk), 2)
    np.testing.assert_allclose(got, np.stack(want), rtol=1e-5, atol=1e-6)


class _Transposed(_Block):
    def __call__(self, x, mask=None, cache=None):
        return x.swapaxes(1, 2)


def test_an_unknown_layout_is_an_error():
    trunk = _Trunk([_Transposed(0)])
    with pytest.raises(RuntimeError, match=r"shape \(1, 16, 7\) for a 7-token"):
        _capture(_wrap(trunk), 1)


class _Cache:
    def __init__(self):
        self.state = mx.zeros((1,))


class _ChunkLM(_LM):
    def make_cache(self):
        return [_Cache() for _ in self.layers]


class _WidthTrunk(_Trunk):
    def __call__(self, inputs, cache=None, keep_last=0):
        self.seen.append(inputs.shape[1])
        return super().__call__(inputs, cache=cache, keep_last=keep_last)


@pytest.mark.parametrize("positions, step, widths", [
    (2, 3, [3, 1, 3]),      # the last chunk is a full step
    (5, 3, [2, 5]),         # and holds every averaged position
    (2, 7, [7]),
    (2, None, [7]),
])
def test_a_long_prompt_runs_in_chunks(positions, step, widths):
    trunk = _WidthTrunk([_Block(i) for i in range(3)])
    model = TextOnlyModel(_ChunkLM(trunk), config={"model_type": "toy"})
    layers = capture_layers(model)
    with layer_capture(layers, positions) as rec:
        got = np.array(block_outputs(model, _IDS, rec, step=step))
    assert [w for w in trunk.seen if w is not None] == widths
    np.testing.assert_allclose(got, _reference(trunk, positions), rtol=1e-5, atol=1e-6)


class _LinearBlock(nn.Module):
    def __init__(self, seed: int, *, scaled: bool = False, flat: bool = False):
        super().__init__()
        self.proj = _ScaledLinear(seed) if scaled else _PlainLinear(seed)
        self.flat = flat

    def __call__(self, x, mask=None, cache=None):
        if self.flat:
            b, t, d = x.shape
            y = self.proj(x.reshape(b * t, d)).reshape(b, t, d)
        else:
            y = self.proj(x)
        return x + y


class _PlainLinear(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        self.w = _weight(seed)

    def __call__(self, x):
        return x @ self.w


class _ScaledLinear(_PlainLinear):
    """Calls its base through super() and scales the result, as OutScaled* does."""

    def __call__(self, x):
        return super().__call__(x) * 0.5


def test_site_capture_chunks_reentrancy_and_flat_layout():
    from gmlx.tune.capture import site_capture

    b0 = _LinearBlock(0, scaled=False)
    b1 = _LinearBlock(1, scaled=True)
    b2 = _LinearBlock(2, flat=True)
    trunk = _WidthTrunk([b0, b1, b2])
    model = TextOnlyModel(_ChunkLM(trunk), config={"model_type": "toy"})
    sites = {"blk.0.p": b0.proj, "blk.1.p": b1.proj, "blk.2.p": b2.proj}

    with layer_capture(capture_layers(model), 2) as rec, site_capture(sites, 2, model=model) as srec:
        block_outputs(model, _IDS, rec, step=None)
        whole = {k: (np.array(x), np.array(y)) for k, (x, y) in srec.rows.items()}
        block_outputs(model, _IDS, rec, step=3)
        chunked = {k: (np.array(x), np.array(y)) for k, (x, y) in srec.rows.items()}

    for name in sites:
        np.testing.assert_allclose(chunked[name][0], whole[name][0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(chunked[name][1], whole[name][1], rtol=1e-5, atol=1e-6)
    # Scaled linear recorded the outer scaled output, not the inner unscaled one.
    np.testing.assert_allclose(
        whole["blk.1.p"][1],
        whole["blk.1.p"][0] @ np.array(b1.proj.w) * 0.5,
        rtol=1e-5, atol=1e-6)


class _FakeFusedMoe(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        self.shared_expert = _LinearBlock(seed)

    def _kq_fold_projs(self):
        return True

    def __call__(self, x, mask=None, cache=None):
        if getattr(self, "_kq_shexp_fold", True):
            # Folded path bypasses shared_expert.proj.__call__.
            return x + x @ self.shared_expert.proj.w
        return self.shared_expert(x)


def test_site_capture_disables_and_restores_shexp_fold():
    from gmlx.tune.capture import site_capture

    moe = _FakeFusedMoe(4)
    trunk = _Trunk([moe])
    model = _wrap(trunk)
    sites = {"blk.0.ffn_down_shexp": moe.shared_expert.proj}
    assert "_kq_shexp_fold" not in moe.__dict__
    with layer_capture(capture_layers(model), 1) as rec, site_capture(sites, 1, model=model) as srec:
        assert moe._kq_shexp_fold is False
        block_outputs(model, _IDS, rec)
        x, y = srec.rows["blk.0.ffn_down_shexp"]
        np.testing.assert_allclose(np.array(y), np.array(x) @ np.array(moe.shared_expert.proj.w),
                                   rtol=1e-5, atol=1e-6)
    assert "_kq_shexp_fold" not in moe.__dict__


def test_site_capture_fails_when_site_runs_zero_or_twice():
    from gmlx.tune.capture import site_capture

    b0, b1 = _LinearBlock(0), _LinearBlock(1)
    trunk = _Trunk([b0, b1], run=1)
    model = _wrap(trunk)
    with layer_capture(capture_layers(model, 1), 1) as rec, \
            site_capture({"blk.1.p": b1.proj}, 1, model=model):
        with pytest.raises(RuntimeError, match=r"blk\.1\.p \(0x\)"):
            block_outputs(model, _IDS, rec)

    # Site called twice within one layer forward.
    class _DoubleCallBlock(nn.Module):
        def __init__(self, proj):
            super().__init__()
            self.proj = proj

        def __call__(self, x, mask=None, cache=None):
            return x + self.proj(x) + self.proj(x)

    trunk2 = _Trunk([_DoubleCallBlock(b0.proj)])
    model2 = _wrap(trunk2)
    with layer_capture(capture_layers(model2), 1) as rec, \
            site_capture({"blk.0.p": b0.proj}, 1, model=model2):
        with pytest.raises(RuntimeError, match=r"blk\.0\.p \(2x\)"):
            block_outputs(model2, _IDS, rec)


def test_site_capture_disables_other_fusions_and_refuses_duplicates():
    from gmlx.tune.capture import site_capture

    class _FakeFusedOwner(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_expert = _LinearBlock(2)
            self.q_proj = _PlainLinear(3)
            self.in_proj_b = _PlainLinear(4)
            self.in_proj_qkv = _PlainLinear(7)
            self.wq_a = _PlainLinear(5)
            self._qa_kv_fused = _PlainLinear(6)
            object.__setattr__(self, "_kq_shexp_mod", self.shared_expert)
            object.__setattr__(self, "_kq_qkv_off", False)
            object.__setattr__(self, "_gdn_ba_weight", mx.zeros((2, 2)))
            object.__setattr__(self, "_qkvz_rows", mx.zeros((2, 2)))

    owner = _FakeFusedOwner()
    model = _wrap(_Trunk([owner]))
    sites = {
        "blk.0.shexp": owner.shared_expert.proj,
        "blk.0.q": owner.q_proj,
        "blk.0.b": owner.in_proj_b,
        "blk.0.qkv": owner.in_proj_qkv,
        "blk.0.qa": owner.wq_a,
    }
    fused_child = owner["_qa_kv_fused"]
    with site_capture(sites, 1, model=model):
        assert owner._kq_shexp_mod is None
        assert owner._kq_qkv_off is True
        assert owner._gdn_ba_weight is None
        assert owner._qkvz_rows is None
        assert owner._qa_kv_fused is None
    assert owner._kq_shexp_mod is owner.shared_expert
    assert owner._kq_qkv_off is False
    assert owner._gdn_ba_weight is not None
    assert owner._qkvz_rows is not None
    assert owner._qa_kv_fused is fused_child
    assert owner["_qa_kv_fused"] is fused_child

    with pytest.raises(ValueError, match="duplicate site module"):
        with site_capture({"a": owner.q_proj, "b": owner.q_proj}, 1, model=model):
            pass


class _ToySwitchMoeBlock(nn.Module):
    def __init__(self, num_experts: int = 6, top_k: int = 2, hidden: int = 12):
        super().__init__()
        from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

        self.router = nn.Linear(_D, num_experts, bias=False)
        self.switch_mlp = SwitchGLU(_D, hidden, num_experts)
        self.top_k = top_k

    def __call__(self, x, mask=None, cache=None):
        logits = self.router(x)
        inds = mx.argpartition(logits, kth=-self.top_k, axis=-1)[..., -self.top_k:]
        scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1)
        y = self.switch_mlp(x, inds)
        return x + (y * scores[..., None]).sum(axis=-2)


def test_expert_site_capture_records_exact_routed_pairs_chunks_and_lora():
    from gmlx import lora_rows
    from gmlx.load.modules import ExpertLoRA, _make_lora_switch_glu
    from gmlx.tune.capture import ExpertSite, site_capture

    mx.random.seed(11)
    moe = _ToySwitchMoeBlock(num_experts=6, top_k=2, hidden=12)
    mx.eval(moe.parameters())
    trunk = _WidthTrunk([moe])
    model = TextOnlyModel(_ChunkLM(trunk), config={"model_type": "toy"})
    w_down = np.array(moe.switch_mlp.down_proj.weight, dtype=np.float64)
    es = ExpertSite(moe.switch_mlp, moe.switch_mlp.down_proj, 6)
    sites = {"blk.0.ffn_down_exps": es}

    # Baseline forward without site capture matches capture output bit-for-bit.
    with layer_capture(capture_layers(model), 2) as rec:
        base_out = np.array(block_outputs(model, _IDS, rec, step=None))

    with layer_capture(capture_layers(model), 2) as rec, site_capture(sites, 2, model=model) as srec:
        got_whole = np.array(block_outputs(model, _IDS, rec, step=None))
        hx, hy, eids = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])
        block_outputs(model, _IDS, rec, step=3)
        hx_c, hy_c, eids_c = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])
        # Short prompt (< positions) left-pads with -1 sentinel and zeros.
        block_outputs(model, _IDS[:1], rec, step=None)
        hx_s, hy_s, eids_s = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])

    np.testing.assert_allclose(got_whole, base_out, rtol=1e-5, atol=1e-6)
    assert hx.shape == (4, 12) and hy.shape == (4, _D) and eids.shape == (4,)
    np.testing.assert_array_equal(eids_c, eids)
    np.testing.assert_allclose(hx_c, hx, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(hy_c, hy, rtol=1e-5, atol=1e-6)
    for j in range(4):
        e = int(eids[j])
        assert 0 <= e < 6
        np.testing.assert_allclose(
            hy[j], hx[j].astype(np.float64) @ w_down[e].T, rtol=1e-5, atol=1e-5)
    assert list(eids_s[:2]) == [-1, -1]
    assert np.all(hx_s[:2] == 0) and np.all(hy_s[:2] == 0)
    for j in (2, 3):
        e = int(eids_s[j])
        np.testing.assert_allclose(
            hy_s[j], hx_s[j].astype(np.float64) @ w_down[e].T, rtol=1e-5, atol=1e-5)

    # With an ExpertLoRA installed, captured outputs include the adapter delta.
    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((6, 2, 12)).astype(np.float32) * 0.2
    b_np = rng.standard_normal((6, _D, 2)).astype(np.float32) * 0.2
    a_t = mx.array(np.swapaxes(a_np, 1, 2))
    b_t = mx.array(np.swapaxes(b_np, 1, 2))
    mx.eval(a_t, b_t)
    object.__setattr__(moe.switch_mlp.down_proj, "_kq_lora", ExpertLoRA(a_t, b_t, 0.5, 0))
    object.__setattr__(moe.switch_mlp.down_proj, "_kq_lora_extra", [])
    moe.switch_mlp.__class__ = _make_lora_switch_glu(type(moe.switch_mlp))
    reg = lora_rows.UidRegistry()
    reg.register(0, (0.5,))
    lora_rows.configure("rows", 1)
    try:
        with lora_rows.bind(reg), lora_rows.published([0]), \
                layer_capture(capture_layers(model), 1) as rec, \
                site_capture(sites, 1, model=model) as srec:
            block_outputs(model, _IDS, rec, step=None)
            hx_l, hy_l, eids_l = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])
    finally:
        lora_rows.configure("static", 1)
    for j in range(2):
        e = int(eids_l[j])
        w_eff = w_down[e] + 0.5 * 0.5 * (b_np[e].astype(np.float64) @ a_np[e].astype(np.float64))
        np.testing.assert_allclose(
            hy_l[j], hx_l[j].astype(np.float64) @ w_eff.T, rtol=1e-4, atol=1e-4)


def test_expert_site_capture_disables_and_restores_moe_bypasses():
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
    from gmlx.tune.capture import ExpertSite, site_capture

    class _FakeFusedSwitchOwner(nn.Module):
        def __init__(self):
            super().__init__()
            self.switch_mlp = SwitchGLU(_D, 12, 4)
            object.__setattr__(self.switch_mlp, "_kq_shexp_mod", _PlainLinear(1))

        def _kq_fold_projs(self):
            return True

    owner = _FakeFusedSwitchOwner()
    model = _wrap(_Trunk([owner]))
    es = ExpertSite(owner.switch_mlp, owner.switch_mlp.down_proj, 4)
    shexp_ref = owner.switch_mlp._kq_shexp_mod
    assert "_kq_shexp_fold" not in owner.__dict__
    with site_capture({"blk.0.ffn_down_exps": es}, 1, model=model):
        assert owner._kq_shexp_fold is False
        assert owner.switch_mlp._kq_shexp_mod is None
        assert owner.switch_mlp.down_proj.__dict__.get("_gmlx_site_name") == "blk.0.ffn_down_exps"
    assert "_kq_shexp_fold" not in owner.__dict__
    assert owner.switch_mlp._kq_shexp_mod is shexp_ref
    assert "_gmlx_site_name" not in owner.switch_mlp.down_proj.__dict__


def test_layer_capture_resolves_pending_combine_without_altering_return():
    from typing import NamedTuple

    class _FakePending(NamedTuple):
        h: mx.array
        out: mx.array
        inject: mx.array

        def resolve(self) -> mx.array:
            return self.h + self.out[:, :, None, :] * self.inject[..., None]

    seen = []

    class _PendingLayer(nn.Module):
        def __call__(self, x, mask=None, cache=None):
            h = mx.stack([x, x * 2.0], axis=2)
            out = mx.ones_like(x) * 3.0
            inject = mx.full((x.shape[0], x.shape[1], 2), 0.5, dtype=x.dtype)
            return _FakePending(h, out, inject)

    class _ConsumerLayer(nn.Module):
        def __call__(self, x, mask=None, cache=None):
            seen.append(isinstance(x, _FakePending))
            return x.resolve() if isinstance(x, _FakePending) else x

    class _PendingTrunk(nn.Module):
        def __init__(self, layers):
            super().__init__()
            rng = np.random.default_rng(7)
            self.embed = mx.array(rng.standard_normal((_VOCAB, _D)).astype(np.float32))
            self.layers = layers

        def __call__(self, inputs, cache=None, keep_last=0):
            h = self.embed[inputs]
            for layer in self.layers:
                h = layer(h)
            return h

    trunk = _PendingTrunk([_PendingLayer(), _ConsumerLayer()])
    model = _wrap(trunk)
    with layer_capture(capture_layers(model), 1) as rec:
        got = np.array(block_outputs(model, _IDS, rec))
    assert seen == [True]
    # Layer 0's resolved output equals Layer 1's output, not the pre-combine h.
    np.testing.assert_allclose(got[0], got[1], rtol=1e-5, atol=1e-6)
    x_last = np.array(trunk.embed[_IDS[-1]])
    want = (x_last + x_last * 2.0) * 0.5 + 1.5
    np.testing.assert_allclose(got[0], want, rtol=1e-5, atol=1e-5)


def test_qwen4_exp_hc_and_indexer_sites_bypass_fused_weight_reads():
    import os

    from helpers import _real_apple_gpu

    from gmlx.models.qwen4_exp.model import (
        HyperConnection,
        _indexer_proj,
        _indexer_proj_rows,
        _layer_has_lora,
    )
    from gmlx.tune.capture import site_capture

    prev_dev = mx.default_device()
    if not os.environ.get("KQUANT_FORCE_CPU") and _real_apple_gpu():
        mx.set_default_device(mx.gpu)
    try:
        mx.random.seed(23)
        hc = HyperConnection(hidden=64, hc=4, lowrank=32, eps=1e-6)
        hc.norm.weight = hc.norm.weight.astype(mx.bfloat16)
        hc.down.weight = hc.down.weight.astype(mx.bfloat16)
        hc.up.weight = hc.up.weight.astype(mx.bfloat16)
        idx_lin = nn.Linear(64, 16, bias=False)
        idx_lin.weight = idx_lin.weight.astype(mx.bfloat16)
        hc.eval()
        idx_lin.eval()
        mx.eval(hc.parameters(), idx_lin.parameters())

        h = mx.random.normal((1, 4, 4, 64), dtype=mx.float32)
        x_idx = mx.random.normal((1, 4, 64), dtype=mx.bfloat16)
        x_row = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
        out_prev = mx.random.normal((1, 4, 64), dtype=mx.float32)
        inj_prev = mx.ones((1, 4, 4), dtype=mx.float32)
        mx.eval(h, x_idx, x_row, out_prev, inj_prev)

        class _Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.hc = hc
                self.idx = idx_lin

        holder = _Holder()
        assert not _layer_has_lora(holder)

        sites = {
            "blk.0.hc_down": hc.down,
            "blk.0.hc_up": hc.up,
            "blk.0.hc_inject": hc.inject,
            "blk.0.idx_q": idx_lin,
        }
        with site_capture(sites, 2, model=holder) as srec:
            assert _layer_has_lora(holder)
            assert not hc.kq_foldable()
            assert hc.fold_kq(h, out_prev, inj_prev) is None
            assert hc.fold_prefill(h.astype(mx.bfloat16), out_prev.astype(mx.bfloat16), inj_prev) is None
            assert _indexer_proj_rows(idx_lin, x_row) is None
            srec.begin(4)
            hc(h)
            _indexer_proj(idx_lin, x_idx)
            rows = srec.finish()
            mx.eval(*[a for pair in rows.values() for a in pair])

        for name, lin in sites.items():
            x_cap, y_cap = (np.array(a, dtype=np.float64) for a in rows[name])
            w = np.array(lin.weight.astype(mx.float32), dtype=np.float64)
            rel = np.linalg.norm(x_cap @ w.T - y_cap) / (np.linalg.norm(y_cap) + 1e-12)
            assert rel < 1e-2, f"{name}: rel err {rel:.2e}"
        assert not _layer_has_lora(holder)
    finally:
        mx.set_default_device(prev_dev)


def test_streamed_expert_capture_cpu_stream_half_and_remapped(monkeypatch):
    """Streamed _CPUOffload SwitchGLU on the CPU stream: float32 remapped
    stacks with zeroed placeholders, BF16 stacks through _switch_glu_cpu
    (including bias), and exact restoration of all temporary hooks."""
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
    from gmlx.stream import expert_streaming, stack_unmap
    from gmlx.tune.capture import ExpertSite, site_capture

    mx.random.seed(31)
    b_f32 = _ToySwitchMoeBlock(num_experts=6, top_k=2, hidden=12)
    b_bf16 = _ToySwitchMoeBlock(num_experts=6, top_k=2, hidden=12)
    b_bf16.switch_mlp = SwitchGLU(_D, 12, 6, bias=True)
    for proj in (b_bf16.switch_mlp.gate_proj, b_bf16.switch_mlp.up_proj,
                 b_bf16.switch_mlp.down_proj):
        proj.weight = proj.weight.astype(mx.bfloat16)
        proj.bias = proj.bias.astype(mx.bfloat16)
    mx.eval(b_f32.parameters(), b_bf16.parameters())

    true_f32 = {
        "gate": mx.array(b_f32.switch_mlp.gate_proj.weight),
        "up": mx.array(b_f32.switch_mlp.up_proj.weight),
        "down": mx.array(b_f32.switch_mlp.down_proj.weight),
    }
    w_down_f32 = np.array(true_f32["down"], dtype=np.float64)
    w_down_bf16 = np.array(b_bf16.switch_mlp.down_proj.weight.astype(mx.float32),
                           dtype=np.float64)
    b_down_bf16 = np.array(b_bf16.switch_mlp.down_proj.bias.astype(mx.float32),
                           dtype=np.float64)

    trunk = _Trunk([b_f32, b_bf16])
    model = _wrap(trunk)
    n_wrapped, _ = expert_streaming.install_expert_streaming(
        trunk, force_stream=True, feeder_prefill=False, feeder_decode=False)
    assert n_wrapped == 2

    # Unmap layer 0 stacks to zero placeholders and supply true weights only
    # inside stacks_remapped, proving capture never reads placeholders.
    sw0 = b_f32.switch_mlp
    sw1 = b_bf16.switch_mlp
    for attr in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(sw0, attr)
        proj.weight = stack_unmap.placeholder(proj.weight)
    fake_files = {"gate": ("f", "g", tuple(true_f32["gate"].shape), None),
                  "up": ("f", "u", tuple(true_f32["up"].shape), None),
                  "down": ("f", "d", tuple(true_f32["down"].shape), None)}
    object.__setattr__(sw0, stack_unmap.STAMP, fake_files)
    remap_calls = 0

    def _fake_remap(files, skips=None):
        nonlocal remap_calls
        assert files is fake_files
        remap_calls += 1
        return {k: mx.array(v) for k, v in true_f32.items()}

    monkeypatch.setattr(stack_unmap, "_remap", _fake_remap)

    orig_offload_call = type(sw0).__call__
    orig_base_call = SwitchGLU.__call__
    orig_unsorted = expert_streaming._glu_unsorted_call
    orig_cpu_glu = expert_streaming._switch_glu_cpu

    sites = {
        "blk.0.ffn_down_exps": ExpertSite(sw0, sw0.down_proj, 6),
        "blk.1.ffn_down_exps": ExpertSite(sw1, sw1.down_proj, 6),
    }
    with layer_capture(capture_layers(model), 2) as rec, \
            site_capture(sites, 2, model=model) as srec:
        block_outputs(model, _IDS, rec)
        hx0, hy0, e0 = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])
        hx1, hy1, e1 = (np.array(a) for a in srec.expert_rows["blk.1.ffn_down_exps"])

    assert remap_calls == 1
    # Placeholders stayed zeroed and every hook restored identically.
    assert float(mx.abs(sw0.down_proj.weight).max()) == 0.0
    assert type(sw0).__call__ is orig_offload_call
    assert SwitchGLU.__call__ is orig_base_call
    assert expert_streaming._glu_unsorted_call is orig_unsorted
    assert expert_streaming._switch_glu_cpu is orig_cpu_glu

    assert hx0.shape == (4, 12) and hy0.shape == (4, _D) and e0.shape == (4,)
    assert hx1.shape == (4, 12) and hy1.shape == (4, _D) and e1.shape == (4,)
    for j in range(4):
        idx0 = int(e0[j])
        assert 0 <= idx0 < 6
        np.testing.assert_allclose(
            hy0[j], hx0[j].astype(np.float64) @ w_down_f32[idx0].T,
            rtol=1e-5, atol=1e-5)
        idx1 = int(e1[j])
        assert 0 <= idx1 < 6
        want1 = hx1[j].astype(np.float64) @ w_down_bf16[idx1].T + b_down_bf16[idx1]
        np.testing.assert_allclose(hy1[j], want1, rtol=1e-4, atol=1e-4)


def test_streamed_expert_capture_mixed_half_and_quantized_stacks():
    """A streamed SwitchGLU with BF16 gate/up stacks beside a K-quant down
    stack, at BF16 activations, under site capture: the forward runs where
    the CPU scope's float32-only gather_mm failed, gives the block outputs
    of the forward with no capture, captures the down stack's rows, and
    every hook comes back."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
    from gmlx.stream import expert_streaming
    from gmlx.tune.capture import ExpertSite, site_capture

    mx.random.seed(37)
    block = _ToySwitchMoeBlock(num_experts=6, top_k=2, hidden=64)
    sw = block.switch_mlp
    for proj in (sw.gate_proj, sw.up_proj):
        proj.weight = proj.weight.astype(mx.bfloat16)
    down = KQuantSwitchLinear(6, _D, 64, False, "q8_0")
    w = kq.quantize(mx.random.normal((6 * _D, 64)) * 0.1, "q8_0")[0]
    down.weight = w.reshape(6, _D, w.shape[-1])
    sw.down_proj = down
    trunk = _Trunk([block])
    trunk.embed = trunk.embed.astype(mx.bfloat16)
    mx.eval(block.parameters(), trunk.embed)
    model = _wrap(trunk)
    n_wrapped, _ = expert_streaming.install_expert_streaming(
        trunk, force_stream=True, feeder_prefill=False, feeder_decode=False)
    assert n_wrapped == 1

    with layer_capture(capture_layers(model), 2) as rec:
        want = block_outputs(model, _IDS, rec)
    orig_base_call = SwitchGLU.__call__
    orig_mixed = expert_streaming._mixed_body_cpu
    sites = {"blk.0.ffn_down_exps": ExpertSite(sw, sw.down_proj, 6)}
    with layer_capture(capture_layers(model), 2) as rec, \
            site_capture(sites, 2, model=model) as srec:
        got = block_outputs(model, _IDS, rec)
        hx, hy, e = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])

    assert mx.array_equal(got, want)
    assert SwitchGLU.__call__ is orig_base_call
    assert expert_streaming._mixed_body_cpu is orig_mixed
    assert hx.shape == (4, 64) and hy.shape == (4, _D) and e.shape == (4,)
    for j in range(4):
        idx = int(e[j])
        assert 0 <= idx < 6
        y = kq.quantized_matmul(mx.array(hx[j:j + 1]).astype(mx.bfloat16),
                                down.weight[idx], down["scales"], "q8_0",
                                transpose=True)
        np.testing.assert_allclose(hy[j], np.array(y.astype(mx.float32))[0],
                                   rtol=1e-2, atol=1e-2)


def test_streamed_expert_capture_ring_arena_split_lora_and_restore():
    """Streamed _CPUOffload on Metal GPU across prefill ring (full and partial,
    with slot overwrite immediately after swap exit), decode arena with
    non-identity slot_owner remapping, multi-piece arena token splits,
    _glu_unsorted_call, ExpertLoRA with lo.owner, shed suppression, and full
    zero-overhead restoration."""
    import contextlib
    import os

    from helpers import _real_apple_gpu

    from gmlx import lora_rows
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
    from gmlx.load.modules import ExpertLoRA, _make_lora_switch_glu
    from gmlx.stream import expert_streaming, stack_unmap
    from gmlx.stream.feeder_common import slot_view, swapped_weights
    from gmlx.tune.capture import ExpertSite, site_capture
    import mlx_kquant as kq

    if os.environ.get("KQUANT_FORCE_CPU") or not _real_apple_gpu():
        pytest.skip("Metal GPU required for ring and arena streaming paths")

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.random.seed(41)
        n_exp, top_k, hid = 6, 2, 12
        b0 = _ToySwitchMoeBlock(num_experts=n_exp, top_k=top_k, hidden=hid)
        b1 = _ToySwitchMoeBlock(num_experts=n_exp, top_k=top_k, hidden=hid)
        b2 = _ToySwitchMoeBlock(num_experts=n_exp, top_k=top_k, hidden=hid)
        blocks = (b0, b1, b2)
        mx.eval(*(b.parameters() for b in blocks))
        trunk = _Trunk(list(blocks))
        model = _wrap(trunk)

        true_w = [
            {
                "gate": np.array(b.switch_mlp.gate_proj.weight, dtype=np.float32),
                "up": np.array(b.switch_mlp.up_proj.weight, dtype=np.float32),
                "down": np.array(b.switch_mlp.down_proj.weight, dtype=np.float32),
            }
            for b in blocks
        ]

        # Capture resident baseline before installing streaming.
        res_sites = {
            f"blk.{i}.ffn_down_exps": ExpertSite(b.switch_mlp, b.switch_mlp.down_proj, n_exp)
            for i, b in enumerate(blocks)
        }
        with layer_capture(capture_layers(model), 5) as rec, \
                site_capture(res_sites, 5, model=model) as srec:
            base_out = np.array(block_outputs(model, _IDS, rec))
            base_exp = {
                k: tuple(np.array(a) for a in v)
                for k, v in srec.expert_rows.items()
            }

        # Install real _CPUOffload wrappers and replace weights with zero
        # placeholders so any read outside a feeder swap fails immediately.
        n_wrapped, _ = expert_streaming.install_expert_streaming(
            trunk, force_stream=True, feeder_prefill=False, feeder_decode=False)
        assert n_wrapped == 3
        for b in blocks:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(b.switch_mlp, attr)
                proj.weight = stack_unmap.placeholder(proj.weight)

        # 1) Prefill ring feeder: 2 shared kq.arena_alloc parity slots across
        # 3 layers so layer 2 overwrites layer 0's Metal buffer in place.
        class _FakePrefillFeeder:
            def __init__(self, mods, weights):
                self._mods = mods
                self._weights = weights
                self._slots = [
                    {k: kq.arena_alloc([arr.nbytes]) for k, arr in weights[0].items()}
                    for _ in range(2)
                ]
                self._views = [
                    {
                        k: slot_view(self._slots[s][k][0], arr.nbytes, arr.shape, mx.float32)
                        for k, arr in weights[0].items()
                    }
                    for s in range(2)
                ]
                self.partial_calls = 0
                self.full_calls = 0

            def covers(self, li):
                return li in self._mods

            def ring_live(self):
                return True

            def staged_ahead(self, li):
                return True

            @contextlib.contextmanager
            def _run(self, li, only_ids=None):
                mod = self._mods[li]
                parity = li % 2
                entry = {k: (mod,) for k in ("gate", "up", "down")}
                for k, arr in self._weights[li].items():
                    buf = np.full_like(arr, 999.0) if only_ids is not None else arr
                    if only_ids is not None:
                        for e in only_ids:
                            buf[e] = arr[e]
                    self._slots[parity][k][1][:] = np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
                with swapped_weights(entry, self._views[parity]):
                    yield

            @contextlib.contextmanager
            def prefill_partial_call(self, module, li, ids, routing=None):
                self.partial_calls += 1
                with self._run(li, only_ids=ids):
                    yield

            @contextlib.contextmanager
            def prefill_call(self, module, li, ids=None):
                self.full_calls += 1
                with self._run(li, only_ids=None):
                    yield

        fdr = _FakePrefillFeeder({i: b.switch_mlp for i, b in enumerate(blocks)}, true_w)
        for li, b in enumerate(blocks):
            object.__setattr__(b.switch_mlp, "_kq_feeder", fdr)
            object.__setattr__(b.switch_mlp, "_kq_li", li)

        # Prompt in [_STREAM_PREFETCH_MIN_TOKENS, _arena_stage_max_tokens]
        # triggers prefill_partial_call; wider than _arena_stage_max_tokens
        # triggers full prefill_call. Both share 2 parity slots across 3 layers
        # so layer 2 overwrites layer 0's buffer in place before block_outputs ends.
        n_partial = expert_streaming._STREAM_PREFETCH_MIN_TOKENS
        ids_partial = (_IDS * (n_partial // len(_IDS) + 1))[:n_partial]
        with layer_capture(capture_layers(model), 3) as rec, \
                site_capture(res_sites, 3, model=model) as srec:
            block_outputs(model, ids_partial, rec)
            ring_partial = {
                k: tuple(np.array(a) for a in v)
                for k, v in srec.expert_rows.items()
            }
        assert fdr.partial_calls == 3
        for li in range(3):
            hx, hy, eids = ring_partial[f"blk.{li}.ffn_down_exps"]
            w_d = true_w[li]["down"].astype(np.float64)
            for j in range(hx.shape[0]):
                e = int(eids[j])
                assert 0 <= e < n_exp
                np.testing.assert_allclose(
                    hy[j], hx[j].astype(np.float64) @ w_d[e].T, rtol=1e-4, atol=1e-4)

        n_full = expert_streaming._arena_stage_max_tokens() + 1
        ids_full = (_IDS * (n_full // len(_IDS) + 1))[:n_full]
        with layer_capture(capture_layers(model), 2) as rec, \
                site_capture(res_sites, 2, model=model) as srec:
            block_outputs(model, ids_full, rec)
            ring_full = {
                k: tuple(np.array(a) for a in v)
                for k, v in srec.expert_rows.items()
            }
        assert fdr.full_calls == 3
        for li in range(3):
            hx, hy, eids = ring_full[f"blk.{li}.ffn_down_exps"]
            w_d = true_w[li]["down"].astype(np.float64)
            for j in range(hx.shape[0]):
                e = int(eids[j])
                assert 0 <= e < n_exp
                np.testing.assert_allclose(
                    hy[j], hx[j].astype(np.float64) @ w_d[e].T, rtol=1e-4, atol=1e-4)

        # 2) Decode arena feeder: small 4-slot arena backed by one mutable
        # kq.arena_alloc buffer per layer forces token splits on a 7-token
        # prompt, overwrites the same Metal buffer in place on every split
        # piece, and uses reversed non-identity slot_owner mapping.
        class _FakeDecodeFeeder:
            def __init__(self, mods, weights, n_slots=4):
                self._mods = mods
                self._weights = weights
                self._n_slots = n_slots
                self._owner = {li: np.full(n_slots, -1, dtype=np.int32) for li in mods}
                self._bufs = {}
                self._views = {}
                self.zero_expert = None
                for li in mods:
                    self._bufs[li] = {}
                    self._views[li] = {}
                    for k, arr in weights[li].items():
                        shp = (n_slots,) + arr.shape[1:]
                        nb = int(np.prod(shp)) * 4
                        a, mv = kq.arena_alloc([nb])
                        self._bufs[li][k] = (a, mv)
                        self._views[li][k] = slot_view(a, nb, shp, mx.float32)
                self.stages = 0
                self.layer_stages = {li: 0 for li in mods}

            def covers(self, li):
                return li in self._mods

            def forward_start(self, li):
                pass

            def ensure_wired(self):
                pass

            def repay_at(self, li, ids, ring_ok=False):
                return False

            def can_stage_smaller(self, li):
                return True

            def note_split_rule(self, split, ahead):
                pass

            def wedged_at(self, li):
                return False

            def stage(self, li, ids):
                uniq = np.unique(ids).tolist()
                if len(uniq) > self._n_slots:
                    return None
                # Place experts in reversed arena slots so slot != expert id.
                own = np.full(self._n_slots, -1, dtype=np.int32)
                e2s = {}
                for pos, e in enumerate(uniq):
                    slot = self._n_slots - 1 - pos
                    own[slot] = -3 if self.zero_expert == int(e) else int(e)
                    e2s[int(e)] = slot
                self._owner[li] = own
                for k, arr in self._weights[li].items():
                    buf = np.full((self._n_slots,) + arr.shape[1:], 777.0, dtype=np.float32)
                    for e, s in e2s.items():
                        buf[s] = 0.0 if self.zero_expert == int(e) else arr[e]
                    self._bufs[li][k][1][:] = np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
                self.stages += 1
                self.layer_stages[li] += 1
                mapped = np.vectorize(e2s.__getitem__, otypes=[np.int32])(ids)
                return mapped

            @contextlib.contextmanager
            def swapped(self, li):
                mod = self._mods[li]
                entry = {k: (mod,) for k in ("gate", "up", "down")}
                with swapped_weights(entry, self._views[li],
                                     slot_owner=lambda: self._owner[li]):
                    yield
                # Clobber owner table after swap exit to verify capture read it in-scope.
                self._owner[li] = np.full(self._n_slots, -1, dtype=np.int32)

        # Detach prefill feeder so arena + split handles the 7-token prompt.
        dfr = _FakeDecodeFeeder({i: b.switch_mlp for i, b in enumerate(blocks)}, true_w, n_slots=3)
        for li, b in enumerate(blocks):
            object.__setattr__(b.switch_mlp, "_kq_feeder", None)
            object.__setattr__(b.switch_mlp, "_kq_decode_feeder", dfr)
            object.__setattr__(b.switch_mlp, "_kq_miss_shed", 0.5)
            object.__setattr__(b.switch_mlp, "_kq_layer_shed", 1.0)
            object.__setattr__(b.switch_mlp, "_kq_gpu_token", object())
            object.__setattr__(b.switch_mlp, "_kq_lookahead", object())

        saved_shed = [
            (
                b.switch_mlp._kq_miss_shed,
                b.switch_mlp._kq_layer_shed,
                b.switch_mlp._kq_gpu_token,
                b.switch_mlp._kq_lookahead,
            )
            for b in blocks
        ]
        orig_offload_call = type(b0.switch_mlp).__call__
        orig_base_call = SwitchGLU.__call__
        orig_swapped = _FakeDecodeFeeder.swapped
        orig_unsorted = expert_streaming._glu_unsorted_call
        orig_cpu_glu = expert_streaming._switch_glu_cpu

        # positions=5 spans across the [0:3] and [3:7] arena split boundary.
        with layer_capture(capture_layers(model), 5) as rec, \
                site_capture(res_sites, 5, model=model) as srec:
            for b in blocks:
                assert b.switch_mlp._kq_miss_shed is None
                assert b.switch_mlp._kq_layer_shed is None
                assert b.switch_mlp._kq_gpu_token is None
                assert b.switch_mlp._kq_lookahead is None
            got_out = np.array(block_outputs(model, _IDS, rec))
            arena_exp = {
                k: tuple(np.array(a) for a in v)
                for k, v in srec.expert_rows.items()
            }
            assert srec.calls == {f"blk.{i}.ffn_down_exps": 1 for i in range(3)}
            assert all(c >= 2 for c in dfr.layer_stages.values())
            # Short 1-token prompt left-pads leading slots with -1 and zeros.
            block_outputs(model, _IDS[:1], rec)
            short_exp = {
                k: tuple(np.array(a) for a in v)
                for k, v in srec.expert_rows.items()
            }

        # Exact match against resident baseline (real expert ids, not arena slots!).
        np.testing.assert_allclose(got_out, base_out, rtol=1e-4, atol=1e-4)
        for k in res_sites:
            hx, hy, eids = arena_exp[k]
            bx, by, beids = base_exp[k]
            np.testing.assert_array_equal(eids, beids)
            np.testing.assert_allclose(hx, bx, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(hy, by, rtol=1e-4, atol=1e-4)
            shx, shy, seids = short_exp[k]
            assert list(seids[:8]) == [-1] * 8
            assert np.all(shx[:8] == 0) and np.all(shy[:8] == 0)

        # Verify zero-overhead restoration of every class, module hook, and shed attr.
        assert type(b0.switch_mlp).__call__ is orig_offload_call
        assert SwitchGLU.__call__ is orig_base_call
        assert _FakeDecodeFeeder.swapped is orig_swapped
        assert expert_streaming._glu_unsorted_call is orig_unsorted
        assert expert_streaming._switch_glu_cpu is orig_cpu_glu
        for b, (ms, ls, gt, la) in zip(blocks, saved_shed):
            assert b.switch_mlp._kq_miss_shed == ms
            assert b.switch_mlp._kq_layer_shed == ls
            assert b.switch_mlp._kq_gpu_token is gt
            assert b.switch_mlp._kq_lookahead is la

        # Verify strict round-trip restoration when _glu_unsorted_call starts as None.
        expert_streaming._glu_unsorted_call = None
        try:
            with site_capture({"blk.0.ffn_down_exps": res_sites["blk.0.ffn_down_exps"]},
                              1, model=model):
                assert expert_streaming._glu_unsorted_call is not None
            assert expert_streaming._glu_unsorted_call is None
        finally:
            expert_streaming._glu_unsorted_call = orig_unsorted

        # 3) Multi-adapter ExpertLoRA (_kq_lora + _kq_lora_extra) and negative
        # zeroed-slot sentinel (-3 -> -1) on streamed arena container.
        rng = np.random.default_rng(13)
        a_np = rng.standard_normal((n_exp, 2, hid)).astype(np.float32) * 0.25
        b_np = rng.standard_normal((n_exp, _D, 2)).astype(np.float32) * 0.25
        a2_np = rng.standard_normal((n_exp, 2, hid)).astype(np.float32) * 0.15
        b2_np = rng.standard_normal((n_exp, _D, 2)).astype(np.float32) * 0.15
        a_t, b_t = mx.array(np.swapaxes(a_np, 1, 2)), mx.array(np.swapaxes(b_np, 1, 2))
        a2_t, b2_t = mx.array(np.swapaxes(a2_np, 1, 2)), mx.array(np.swapaxes(b2_np, 1, 2))
        mx.eval(a_t, b_t, a2_t, b2_t)
        lora_cls = _make_lora_switch_glu(SwitchGLU)
        b0.switch_mlp.__class__ = lora_cls
        object.__setattr__(b0.switch_mlp.down_proj, "_kq_lora", ExpertLoRA(a_t, b_t, 0.5, 0))
        object.__setattr__(b0.switch_mlp.down_proj, "_kq_lora_extra", [ExpertLoRA(a2_t, b2_t, 0.25, 1)])
        # Re-wrap layer 0 with _CPUOffload over _LoRASwitchGLU.
        expert_streaming.install_expert_streaming(
            trunk, n_layers=1, force_stream=True,
            feeder_prefill=False, feeder_decode=False)
        object.__setattr__(b0.switch_mlp, "_kq_decode_feeder", dfr)
        object.__setattr__(b0.switch_mlp, "_kq_li", 0)
        zeroed_e = int(base_exp["blk.0.ffn_down_exps"][2][-1])
        dfr.zero_expert = zeroed_e
        reg = lora_rows.UidRegistry()
        reg.register(0, (0.5, 0.4))
        lora_rows.configure("rows", 2)
        try:
            with lora_rows.bind(reg), lora_rows.published([0]), \
                    layer_capture(capture_layers(model), 5) as rec, \
                    site_capture({"blk.0.ffn_down_exps": res_sites["blk.0.ffn_down_exps"]},
                                 5, model=model) as srec:
                block_outputs(model, _IDS, rec)
                hx_l, hy_l, eids_l = (np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"])
        finally:
            dfr.zero_expert = None
            lora_rows.configure("static", 1)

        w_d0 = true_w[0]["down"].astype(np.float64)
        assert int(np.sum(eids_l == -1)) >= 1
        assert not np.any(eids_l < -1)
        for j in range(10):
            e = int(eids_l[j])
            if e == -1:
                # Zeroed slot (-3 owner) normalizes to -1 and masks both base and LoRA deltas.
                np.testing.assert_allclose(hy_l[j], 0.0, rtol=0, atol=1e-6)
                continue
            assert 0 <= e < n_exp
            w_eff = (
                w_d0[e]
                + 0.5 * 0.5 * (b_np[e].astype(np.float64) @ a_np[e].astype(np.float64))
                + 0.25 * 0.4 * (b2_np[e].astype(np.float64) @ a2_np[e].astype(np.float64))
            )
            np.testing.assert_allclose(
                hy_l[j], hx_l[j].astype(np.float64) @ w_eff.T, rtol=1e-4, atol=1e-4)
        # Placeholders stayed untouched throughout all streaming modes.
        for b in blocks:
            assert float(mx.abs(b.switch_mlp.down_proj.weight).max()) == 0.0
    finally:
        mx.set_default_device(prev_dev)


def test_streamed_expert_capture_fused_kquant_with_scores_and_cpu():
    """Streamed _CPUOffload(_FusedKQuantSwitchGLU) with q8_0 KQuantSwitchLinear
    weights, routing scores mix seam, bfloat16 activations, reversed arena
    slot_owner + splits on Metal GPU, and CPU-stream KQuant + ExpertLoRA."""
    import contextlib
    import os

    from helpers import _real_apple_gpu
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx import lora_rows
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
    from gmlx.load import modules
    from gmlx.load.modules import ExpertLoRA, _make_lora_switch_glu
    from gmlx.stream import expert_streaming, stack_unmap
    from gmlx.stream.feeder_common import slot_view, swapped_weights
    from gmlx.tune.capture import ExpertSite, site_capture

    if os.environ.get("KQUANT_FORCE_CPU") or not _real_apple_gpu():
        pytest.skip("Metal GPU required for fused K-quant MoE streaming test")

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        dim, inter, n_exp, top_k = 64, 64, 6, 2

        class _KqMoeBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = nn.Linear(dim, n_exp, bias=False)
                glu = SwitchGLU(dim, inter, n_exp)
                for i, (attr, (o, k)) in enumerate((
                    ("gate_proj", (inter, dim)),
                    ("up_proj", (inter, dim)),
                    ("down_proj", (dim, inter)),
                )):
                    p = KQuantSwitchLinear(n_exp, o, k, False, "q8_0")
                    mx.random.seed(60 + i)
                    w = kq.quantize(mx.random.normal((n_exp * o, k)) * 0.05, "q8_0")[0]
                    p.weight = w.reshape(n_exp, o, w.shape[-1])
                    mx.eval(p.weight)
                    setattr(glu, attr, p)
                self.switch_mlp = glu

            def __call__(self, x, mask=None, cache=None):
                logits = self.router(x)
                inds = mx.argpartition(logits, kth=-top_k, axis=-1)[..., -top_k:]
                scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1)
                y = self.switch_mlp(x, inds, scores)
                if y.ndim == x.ndim + 1:
                    y = (y * scores[..., None]).sum(axis=-2)
                return x + y

        class _KqTrunk(nn.Module):
            def __init__(self, layer):
                super().__init__()
                mx.random.seed(65)
                self.embed = mx.random.normal((_VOCAB, dim), dtype=mx.bfloat16) * 0.2
                self.layers = [layer]

            def __call__(self, inputs, cache=None, keep_last=0):
                h = self.embed[inputs]
                for layer in self.layers:
                    h = layer(h)
                return h

        mx.random.seed(59)
        blk = _KqMoeBlock()
        blk.router.weight = blk.router.weight.astype(mx.bfloat16)
        blk.eval()
        mx.eval(blk.parameters())
        trunk = _KqTrunk(blk)
        model = _wrap(trunk)
        if modules.install_fused_moe_glu(trunk) != 1:
            pytest.skip("fused MoE glu not installable in this build")

        sw = blk.switch_mlp
        raw_w = {
            "gate": np.array(sw.gate_proj.weight, dtype=np.uint8),
            "up": np.array(sw.up_proj.weight, dtype=np.uint8),
            "down": np.array(sw.down_proj.weight, dtype=np.uint8),
        }
        w_down_f64 = np.stack([
            np.array(kq.dequantize(
                sw.down_proj.weight[e], sw.down_proj.scales, "q8_0", mx.float32),
                dtype=np.float64)
            for e in range(n_exp)
        ])

        es = ExpertSite(sw, sw.down_proj, n_exp)
        sites = {"blk.0.ffn_down_exps": es}
        with layer_capture(capture_layers(model), 3) as rec, \
                site_capture(sites, 3, model=model) as srec:
            base_out = np.array(block_outputs(model, _IDS, rec))
            base_hx, base_hy, base_e = (
                np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"]
            )

        n_wrapped, _ = expert_streaming.install_expert_streaming(
            trunk, force_stream=True, feeder_prefill=False, feeder_decode=False)
        assert n_wrapped == 1

        # 1) Pure CPU-stream K-quant + bfloat16 activations + ExpertLoRA.
        rng = np.random.default_rng(71)
        a_np = rng.standard_normal((n_exp, 2, inter)).astype(np.float32) * 0.2
        b_np = rng.standard_normal((n_exp, dim, 2)).astype(np.float32) * 0.2
        a_t = mx.array(np.swapaxes(a_np, 1, 2))
        b_t = mx.array(np.swapaxes(b_np, 1, 2))
        mx.eval(a_t, b_t)
        base_fused_cls = vars(type(sw))["_kq_offload_base"]
        lora_cls = _make_lora_switch_glu(base_fused_cls)
        sw.__class__ = lora_cls
        object.__setattr__(sw.down_proj, "_kq_lora", ExpertLoRA(a_t, b_t, 0.5, 0))
        object.__setattr__(sw.down_proj, "_kq_lora_extra", [])
        expert_streaming.install_expert_streaming(
            trunk, force_stream=True, feeder_prefill=False, feeder_decode=False)

        reg = lora_rows.UidRegistry()
        reg.register(0, (0.5,))
        lora_rows.configure("rows", 1)
        try:
            with lora_rows.bind(reg), lora_rows.published([0]), \
                    layer_capture(capture_layers(model), 2) as rec, \
                    site_capture(sites, 2, model=model) as srec:
                block_outputs(model, _IDS, rec)
                hx_c, hy_c, e_c = (
                    np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"]
                )
        finally:
            lora_rows.configure("static", 1)
            del sw.down_proj.__dict__["_kq_lora"]
            del sw.down_proj.__dict__["_kq_lora_extra"]

        for j in range(4):
            e = int(e_c[j])
            assert 0 <= e < n_exp
            w_eff = w_down_f64[e] + 0.5 * 0.5 * (b_np[e].astype(np.float64) @ a_np[e].astype(np.float64))
            want = hx_c[j].astype(np.float64) @ w_eff.T
            rel = np.linalg.norm(hy_c[j] - want) / (np.linalg.norm(want) + 1e-12)
            assert rel < 2e-2, f"cpu kq lora slot {j}: rel err {rel:.2e}"

        # 2) GPU arena + scores mix seam + reversed slot_owner + splits + placeholders.
        sw.__class__ = base_fused_cls
        expert_streaming.install_expert_streaming(
            trunk, force_stream=True, feeder_prefill=False, feeder_decode=False)
        for attr in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(sw, attr)
            proj.weight = stack_unmap.placeholder(proj.weight)

        class _KqArena:
            def __init__(self, mod, weights, n_slots=4):
                self._mod = mod
                self._weights = weights
                self._n_slots = n_slots
                self._owner = {0: np.full(n_slots, -1, dtype=np.int32)}
                self._bufs = {}
                self._views = {}
                for k, arr in weights.items():
                    shp = (n_slots,) + arr.shape[1:]
                    nb = int(np.prod(shp))
                    a, mv = kq.arena_alloc([nb])
                    self._bufs[k] = (a, mv)
                    self._views[k] = slot_view(a, nb, shp, mx.uint8)
                self.stages = 0

            def covers(self, li):
                return li == 0

            def forward_start(self, li):
                pass

            def ensure_wired(self):
                pass

            def repay_at(self, li, ids, ring_ok=False):
                return False

            def can_stage_smaller(self, li):
                return True

            def note_split_rule(self, split, ahead):
                pass

            def wedged_at(self, li):
                return False

            def stage(self, li, ids):
                uniq = np.unique(ids).tolist()
                if len(uniq) > self._n_slots:
                    return None
                own = np.full(self._n_slots, -1, dtype=np.int32)
                e2s = {}
                for pos, e in enumerate(uniq):
                    slot = self._n_slots - 1 - pos
                    own[slot] = int(e)
                    e2s[int(e)] = slot
                self._owner[0] = own
                for k, arr in self._weights.items():
                    buf = np.zeros((self._n_slots,) + arr.shape[1:], dtype=np.uint8)
                    for e, s in e2s.items():
                        buf[s] = arr[e]
                    self._bufs[k][1][:] = np.ascontiguousarray(buf).reshape(-1)
                self.stages += 1
                return np.vectorize(e2s.__getitem__, otypes=[np.int32])(ids)

            @contextlib.contextmanager
            def swapped(self, li):
                entry = {k: (self._mod,) for k in ("gate", "up", "down")}
                with swapped_weights(entry, self._views, slot_owner=lambda: self._owner[0]):
                    yield
                self._owner[0] = np.full(self._n_slots, -1, dtype=np.int32)

        arena = _KqArena(sw, raw_w, n_slots=3)
        object.__setattr__(sw, "_kq_decode_feeder", arena)
        object.__setattr__(sw, "_kq_li", 0)
        with layer_capture(capture_layers(model), 3) as rec, \
                site_capture(sites, 3, model=model) as srec:
            got_out = np.array(block_outputs(model, _IDS, rec))
            hx_a, hy_a, e_a = (
                np.array(a) for a in srec.expert_rows["blk.0.ffn_down_exps"]
            )

        assert arena.stages > 1
        np.testing.assert_allclose(got_out, base_out, rtol=2e-2, atol=2e-2)
        np.testing.assert_array_equal(e_a, base_e)
        np.testing.assert_allclose(hx_a, base_hx, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(hy_a, base_hy, rtol=2e-2, atol=2e-2)
        assert float(mx.abs(sw.down_proj.weight).max()) == 0.0
    finally:
        mx.set_default_device(prev_dev)
