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
