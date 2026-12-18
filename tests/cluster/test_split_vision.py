"""A split model with an mmproj keeps its tower and projector on the
coordinator, and an image turn gives the whole model's logits bit for bit:
the prefill with the image and the decode after it.

The Qwen3-VL and Pixtral pairs go through the serve pool: the decision,
the pricing from the two headers, the follower's real segment load from
the container config its LOAD carries, and the coordinator's VLM load of
its own segment. The follower has no copy of the mmproj. The MiniMax M3
container runs its tower in memory. Qwen3-Omni, Kimi K2.5 and Llava have
no tiny tower here, so they split at the language model's boundary, given
the embeddings and the positions an image builds, and for Qwen3-Omni an
audio clip too. CPU only: the link is
loopback and every GGUF is minted for the test."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

import mlx.core as mx
from mlx.utils import tree_flatten

from gmlx.cluster import coordinator, hop, vision
from gmlx.cluster import host as host_mod
from gmlx.cluster.contract import HopWire
from gmlx.cluster.errors import ClusterRemoteError, Status
from gmlx.cluster.host import Hosting, SegmentSpec
from gmlx.cluster.placement import KIND_SPLIT, Placement, Plan, price_for
from gmlx.cluster.segment import Segment
from gmlx.config import ModelClusterCfg
from gmlx.load.vlm import load_vlm_model
from split_macs import Mac, Spec, pair_both, segments, wont_fit
from test_loader_api import _keep_vlm_render_bindings, _mint_tiny_image, _mint_tiny_pixtral
from test_qwen3vl import _MARKERS, _mint_tiny_qwen3vl_pair, _tower_inputs
from test_residency import make_pool

pytestmark = pytest.mark.host_gb(64)

IDENT = "ab" * 32


def _same(want, got, what):
    assert len(want) == len(got), what
    for i, (u, v) in enumerate(zip(want, got)):
        assert u.dtype == v.dtype and u.shape == v.shape and mx.array_equal(u, v), \
            f"{what} step {i}"


def _whole_caches(container, kind):
    """The caches of an unsplit container: the kind its split makes."""
    owner = vision.owner_of(container, kind)
    adapter = vision.vision_adapter(kind, {})
    return adapter.make_cache(owner, 0, adapter.spec(adapter.trunk_of(owner)).n_layers)


# Through the serve pool, from minted GGUF pairs.

def _qwen3vl(tmp_path):
    """A four-layer pair whose first two layers take the deepstack
    features, and its image turn."""
    text = str(tmp_path / "models" / "tiny-vl.gguf")
    mmproj = str(tmp_path / "coordinator-only" / "mmproj-tiny-vl.gguf")
    for p in (text, mmproj):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    _mint_tiny_qwen3vl_pair(text, mmproj, "bf16", layers=4)
    pixels, grid = _tower_inputs()
    pad = _MARKERS.index("<|image_pad|>")
    # 4 x 6 patches merge to 2 x 3 tokens: the three position axes differ.
    ids = mx.array([[1, _MARKERS.index("<|vision_start|>")] + [pad] * 6
                    + [_MARKERS.index("<|vision_end|>"), 10, 11]])

    def turn(model, caches, _processor):
        out = [model(ids, pixels, image_grid_thw=grid, cache=caches).logits]
        for t in (12, 13):
            out.append(model(mx.array([[t]]), cache=caches).logits)
        mx.eval(out)
        return out
    return text, mmproj, vision.QWEN3_VL, 2, turn


def _pixtral(tmp_path):
    from PIL import Image

    text = str(tmp_path / "models" / "tiny-pixtral.gguf")
    mmproj = str(tmp_path / "coordinator-only" / "mmproj-tiny-pixtral.gguf")
    image = str(tmp_path / "i.png")
    for p in (text, mmproj):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    _mint_tiny_pixtral(text, mmproj)
    _mint_tiny_image(image)

    def turn(model, caches, processor):
        inputs = processor(text="[IMG]He", images=[Image.open(image)])
        ids = mx.array(inputs["input_ids"])
        out = [model(ids, pixel_values=mx.array(inputs["pixel_values"]), mask=None,
                     image_sizes=inputs["image_sizes"], cache=caches).logits]
        for t in (12, 13):
            out.append(model(mx.array([[t]]), None, None, cache=caches).logits)
        mx.eval(out)
        return out
    return text, mmproj, vision.PIXTRAL, 1, turn


@pytest.fixture
def vl_macs(make_node, tmp_path, monkeypatch):
    """``(alpha, beta)`` over ``models/``; only alpha sees the mmproj."""
    _keep_vlm_render_bindings(monkeypatch)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = str(tmp_path / "models")
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    wont_fit(monkeypatch, alpha)
    yield SimpleNamespace(alpha=alpha, beta=beta)
    alpha.close()
    beta.close()


# An explicit mmproj under a pinned cut, which before kept the model on
# one Mac, and an mmproj its folder paired under auto, which kept it there
# too: both split with their vision.
CASES = [pytest.param(False, True, id="explicit-pinned"),
         pytest.param(True, False, id="paired-auto")]


@pytest.mark.parametrize("paired,pinned", CASES)
@pytest.mark.parametrize("pair", [_qwen3vl, _pixtral], ids=["qwen3_vl", "pixtral"])
def test_a_split_with_its_mmproj_runs_an_image_turn_as_the_whole_model(
        vl_macs, tmp_path, pair, paired, pinned):
    m = vl_macs
    text, mmproj, kind, least, turn = pair(tmp_path)
    vis = vision.vision_split(text, mmproj)
    assert vis is not None and vis.model_type == kind
    model_type, spec = vision.spec_of(vis)
    assert model_type == kind and spec.cuts[0] == least

    pin = ModelClusterCfg(cuts=(least,)) if pinned else None
    entry = m.alpha.acquire(text, Spec(cluster=pin, mmproj=mmproj, mmproj_paired=paired))
    split = entry.split
    assert split is not None and len(split.plan.cuts) == 1
    cut = split.plan.cuts[0]
    assert cut >= least and (cut == least or not pinned)
    load = m.alpha.loads[-1]
    assert load.split.vision.mmproj == mmproj and not load.split.drop_vision
    # The coordinator holds the tower and the first layers, under the
    # language model the split runs.
    container = load.model
    assert split.owner is vision.owner_of(container, kind)
    assert "vision_tower" in dict(container.children())
    (seg,) = segments(m.beta)
    host = seg.segment
    assert (host.spec.start, host.spec.end, host.spec.kind) == (cut, spec.n_layers, kind)
    # The follower holds its layers of the language model and nothing else.
    names = [k for k, _ in tree_flatten(host.model.parameters())]
    assert names and all(k.startswith("model.layers.") for k in names)
    assert {int(k.split(".")[2]) for k in names} == set(range(cut, spec.n_layers))

    whole, _, processor = load_vlm_model(text, mmproj)
    want = turn(whole, _whole_caches(whole, kind), processor)
    got = turn(container, split.owner.make_cache(), processor)
    _same(want, got, kind)


def test_the_carried_config_is_the_one_a_load_builds(tmp_path, monkeypatch):
    """The config a LOAD carries, from the two headers, is the config the
    load of the pair synthesizes: every Mac builds the same model."""
    _keep_vlm_render_bindings(monkeypatch)
    text, mmproj, *_ = _qwen3vl(tmp_path)
    vis = vision.vision_split(text, mmproj)
    _model, config, _processor = load_vlm_model(text, mmproj)
    assert vis.config == json.loads(json.dumps(config))


def test_a_pair_no_split_covers_keeps_the_old_rules(tmp_path):
    """An mmproj of another family is no vision split: its pair resolves
    to no covered type, and the decision keeps it on one Mac as before."""
    from gmlx.cluster.prepare import kept_here

    text = str(tmp_path / "t.gguf")
    from test_loader_api import _mint_tiny_llama

    _mint_tiny_llama(text, layers=4)
    empty = tmp_path / "mmproj-empty.gguf"
    empty.write_bytes(b"")
    assert vision.vision_split(text, str(empty)) is None
    spec = SimpleNamespace(mmproj=str(empty), mmproj_paired=False)
    assert kept_here(spec, {}, "auto", text) == ("mmproj", False)
    spec.mmproj_paired = True
    assert kept_here(spec, {}, "always", text) == (None, True)


def test_the_coordinator_prices_the_mmproj_beside_its_head(tmp_path):
    text, mmproj, *_ = _qwen3vl(tmp_path)
    vis = vision.vision_split(text, mmproj)
    plain, with_vision = price_for(text), price_for(text, vision=vis)
    assert with_vision.facts["mmproj"] == os.path.basename(mmproj)
    assert with_vision.costs.head_bytes == plain.costs.head_bytes + vision.mmproj_bytes(mmproj)
    assert with_vision.costs.weights == plain.costs.weights
    assert with_vision.costs.kv == plain.costs.kv
    # A hop carries the language model's hidden state, as the text
    # model's does, and sends a token's three positions at int32.
    assert plain.costs.hop.each > 0
    assert with_vision.costs.hop == HopWire(each=plain.costs.hop.each, out_each=3 * 4)
    # The deepstack layers stay on the coordinator.
    assert with_vision.spec.cuts == (2, 3) and plain.spec.cuts == (1, 2, 3)


def test_each_hop_of_a_qwen3_vl_split_carries_per_token_what_its_plan_prices(vl_macs, tmp_path):
    """An image turn's prefill, then two decode tokens: each hop of the
    prefill is sent and sends back, per token, what the plan prices for
    its layers, the hidden state at the activation dtype both ways and
    the three positions at int32 out, and nothing per frame. A decode
    token is sent with one position; the plan prices a decode hop at its
    round trip alone."""
    from gmlx.load.dtypes import activation_dtype

    m = vl_macs
    text, mmproj, kind, least, turn = _qwen3vl(tmp_path)
    vis = vision.vision_split(text, mmproj)
    _kind, spec = vision.spec_of(vis)
    width = vis.config["text_config"]["hidden_size"]
    assert spec.hop == HopWire(each=width * activation_dtype(kind).size, out_each=3 * 4)
    entry = m.alpha.acquire(text, Spec(cluster=ModelClusterCfg(cuts=(least,)), mmproj=mmproj))
    split = entry.split
    assert split is not None and split.hops
    turn(m.alpha.loads[-1].model, split.owner.make_cache(), None)
    for h in split.hops:
        stage = h.ledger.summary()
        priced = (spec.hop.sent(h.start, h.end), spec.hop.returned(h.start, h.end))
        prefill, decode = stage["prefill"], stage["decode"]
        tokens = prefill["tokens"]["p50"]
        got = (prefill["bytes_out"]["p50"], prefill["bytes_in"]["p50"])
        assert tokens > 1 and got == (tokens * priced[0], tokens * priced[1]), (h.start, h.end)
        assert decode["tokens"]["p50"] == 1
        one = (priced[0] - 2 * 4, priced[1])
        assert (decode["bytes_out"]["p50"], decode["bytes_in"]["p50"]) == one


def test_qwen3_vl_positions_go_to_a_follower_as_int32_and_stay_on_the_coordinator():
    """The positions a turn built go to each follower as int32, the
    coordinator keeps its own for every later hop, and a reply that sends
    them back is a protocol error."""
    from gmlx.cluster.errors import ClusterProtocolError

    ad = vision.vision_adapter(vision.QWEN3_VL, {})
    pos = mx.arange(3 * 5, dtype=mx.int64).reshape(3, 1, 5)
    h, carry = ad.begin(None, None, None, {"inputs_embeds": mx.zeros((1, 5, 8)),
                                            "position_ids": pos})
    sent = carry[vision.POSITIONS]
    assert sent.dtype == mx.int32 and sent.tolist() == pos.tolist()
    assert ad.merge_carry(None, carry, {}, 2, 4) == {vision.POSITIONS: sent}
    with pytest.raises(ClusterProtocolError, match="positions"):
        ad.merge_carry(None, carry, {vision.POSITIONS: sent}, 2, 4)


def test_the_first_hop_of_an_image_prefill_times_no_tower_op(vl_macs, tmp_path, monkeypatch):
    """The first hop's local time, which the profile learns as the
    coordinator's layers, is the evaluation of the hidden state and carry
    it sends. At a Pixtral image turn's prefill their graph holds the
    coordinator's layers and no op of the tower, which ran before them."""
    m = vl_macs
    text, mmproj, _kind, least, turn = _pixtral(tmp_path)
    graphs: list = []
    real = hop.Hop.run

    def run(self, h, carry, cache, *, carry_roles=(), phase=None):
        if phase == "prefill" and not graphs:
            path = str(tmp_path / "first-hop.dot")
            mx.export_to_dot(path, h, *carry.values())
            with open(path) as f:
                graphs.append(f.read())
        return real(self, h, carry, cache, carry_roles=carry_roles, phase=phase)

    monkeypatch.setattr(hop.Hop, "run", run)
    entry = m.alpha.acquire(text, Spec(cluster=ModelClusterCfg(cuts=(least,)), mmproj=mmproj))
    split = entry.split
    assert split is not None and split.embeds_first
    _whole, _config, processor = load_vlm_model(text, mmproj)
    turn(m.alpha.loads[-1].model, split.owner.make_cache(), processor)
    (graph,) = graphs
    # Layer 0's attention, by the fused kernel or the fallback's softmax,
    # and no patch embedding.
    assert "ScaledDotProductAttention" in graph or "Softmax" in graph
    assert "Convolution" not in graph


# In memory, at the language model's boundary.

def _float32(model):
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


def _minimax():
    from test_minimax_m3_vision import _container

    model = _float32(_container(seed=4))
    gh, gw = 4, 6
    pixels = mx.random.normal((gh * gw, 3 * 2 * 14 * 14), key=mx.random.key(5))
    grid = np.array([[1, gh, gw]])
    text = mx.random.randint(0, 80, (1, 64), key=mx.random.key(6)).tolist()[0]
    # 64 tokens: the sparse attention selects key blocks, as it does in
    # its own container test.
    ids = mx.array([text[:20] + [92] + [90] * 6 + [93] + text[28:]])

    def turn(m, caches):
        out = [m(ids, pixels, cache=caches, image_grid_thw=grid).logits]
        for t in (12, 13):
            out.append(m(mx.array([[t]]), None, cache=caches).logits)
        return out
    return {"model_type": vision.MINIMAX_M3}, model, turn


def _omni_model():
    from gmlx.load.vlm import build_vlm_model, synthesize_vlm_config
    from test_vlm_text_rope import _omni_pair

    meta, shapes, mm = _omni_pair()
    meta["qwen3vlmoe.block_count"] = 3
    config = json.loads(json.dumps(synthesize_vlm_config(vision.QWEN3_OMNI, meta,
                                                         dict(shapes), mm)))
    mx.random.seed(11)
    model, _ = build_vlm_model(json.loads(json.dumps(config)))
    return config, _float32(model), config["thinker_config"]["text_config"]["hidden_size"]


def _omni_turn(emb, pos, nxt):
    def turn(m, caches):
        lm = vision.owner_of(m, vision.QWEN3_OMNI)
        out = [lm(mx.array([[1] * emb.shape[1]]), inputs_embeds=emb, cache=caches,
                  position_ids=pos).logits]
        for i, tok in enumerate((12, 13)):
            p = mx.full((3, 1, 1), nxt + i, mx.int32)
            out.append(lm(mx.array([[tok]]), cache=caches, position_ids=p).logits)
        return out
    return turn


def _omni():
    config, model, hid = _omni_model()
    emb = mx.random.normal((1, 9, hid), key=mx.random.key(12))
    # An image of 2 x 3 merged tokens after three text tokens.
    t = [0, 1, 2, 3, 3, 3, 3, 3, 3]
    h = [0, 1, 2, 3, 3, 3, 4, 4, 4]
    w = [0, 1, 2, 3, 4, 5, 3, 4, 5]
    return config, model, _omni_turn(emb, mx.array([[t], [h], [w]], mx.int32), 6)


def _omni_audio():
    """An audio clip of six tokens after three text tokens: the audio tower's
    embeddings take one position each, the same on the three axes, and
    feed no deepstack layer."""
    config, model, hid = _omni_model()
    emb = mx.random.normal((1, 9, hid), key=mx.random.key(16))
    pos = mx.broadcast_to(mx.arange(9, dtype=mx.int32)[None, None], (3, 1, 9))
    return config, model, _omni_turn(emb, pos, 9)


def _kimi():
    from gmlx._vendor.mlx_vlm.models.kimi_k25.config import TextConfig
    from gmlx._vendor.mlx_vlm.models.kimi_k25.language import LanguageModel

    mx.random.seed(13)
    lm = _float32(LanguageModel(TextConfig(
        model_type="deepseek_v3", vocab_size=64, hidden_size=32, intermediate_size=64,
        moe_intermediate_size=16, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=4, n_shared_experts=1, n_routed_experts=4, kv_lora_rank=16,
        q_lora_rank=16, qk_rope_head_dim=4, v_head_dim=8, qk_nope_head_dim=8, n_group=1,
        topk_group=1, num_experts_per_tok=2, first_k_dense_replace=1,
        max_position_embeddings=128)))
    return {"model_type": vision.KIMI_K25}, SimpleNamespace(language_model=lm), \
        _embeds_turn(32)


def _llava():
    from gmlx._vendor.mlx_vlm.models.llava.config import TextConfig
    from gmlx._vendor.mlx_vlm.models.llava.language import LanguageModel

    mx.random.seed(14)
    lm = _float32(LanguageModel(TextConfig(
        model_type="llama", hidden_size=32, num_hidden_layers=4, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=128)))
    return {"model_type": vision.LLAVA}, SimpleNamespace(language_model=lm), \
        _embeds_turn(32)


def _embeds_turn(hid):
    emb = mx.random.normal((1, 9, hid), key=mx.random.key(15))

    def turn(m, caches):
        lm = m.language_model
        out = [lm(mx.array([[1] * 9]), inputs_embeds=emb, cache=caches).logits]
        for tok in (12, 13):
            out.append(lm(mx.array([[tok]]), cache=caches).logits)
        return out
    return turn


# Qwen3-Omni's audio has no tiny tower here: its turn gives the language
# model the embeddings and the positions an audio clip builds.
_IN_MEMORY = {vision.MINIMAX_M3: _minimax, vision.QWEN3_OMNI: _omni,
              "qwen3_omni_moe-audio": _omni_audio, vision.KIMI_K25: _kimi,
              vision.LLAVA: _llava}


def _copy(make):
    """A second model of ``make`` with the first one's weights."""
    _config, ref, _turn = make()
    _config, twin, _turn = make()
    twin_lm = getattr(twin, "language_model", None)
    if isinstance(twin, SimpleNamespace):
        twin_lm.load_weights(tree_flatten(ref.language_model.parameters()))
    else:
        twin.load_weights(tree_flatten(ref.parameters()))
    mx.eval(twin.parameters() if not isinstance(twin, SimpleNamespace)
            else twin_lm.parameters())
    return ref, twin


@pytest.mark.parametrize("case", sorted(_IN_MEMORY))
def test_a_language_model_split_at_its_boundary_runs_as_the_whole_model(
        nodes, monkeypatch, case):
    make = _IN_MEMORY[case]
    config, ref, turn = make()
    kind = config["model_type"]
    adapter = vision.vision_adapter(kind, config)
    owner = vision.owner_of(ref, kind)
    adapter.check(owner)
    n = adapter.spec(adapter.trunk_of(owner)).n_layers
    cut = adapter.spec(adapter.trunk_of(owner)).cuts[0]
    _ref, head = _copy(make)
    _ref, tail = _copy(make)
    adapter.prune(vision.owner_of(head, kind), Segment(0, cut, n))
    adapter.prune(vision.owner_of(tail, kind), Segment(cut, n, n))
    carried = {"model_type": kind, "config": config}

    def spec(path, identity, start, end, kv, *, vlm=None, rope=None, tables=None, dtype=None):
        assert vlm == carried and rope is None
        return SegmentSpec(path=path, identity=identity, segment=Segment(start, end, n),
                           model_type=kind, weight_bytes=1 << 20, kv_bytes=kv, vlm=vlm,
                           tables=tables, dtype=dtype,
                           loader=lambda s: (vision.owner_of(tail, kind), adapter))
    monkeypatch.setattr(host_mod, "_spec", spec)
    a, b = nodes
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: "/nonexistent/fake.gguf")
    link = a.link_to(b)
    try:
        h = hop.load(link, identity=IDENT, file="fake.gguf", start=cut, end=n,
                     kv_bytes=1 << 20, vlm=carried)
        plan = Plan(KIND_SPLIT, (Placement("alpha", 0, cut, 1, 1000, 1, 1),
                                 Placement("beta", cut, n, 1, 1000, 1, 1)),
                    ctx=128, width=1, fits=True)
        split = coordinator.install(vision.owner_of(head, kind), adapter, plan, [h])
        want = turn(ref, adapter.make_cache(owner, 0, n))
        got = turn(head, split.owner.make_cache())
        mx.eval(want, got)
        _same(want, got, kind)
    finally:
        link.bye()
        b.settle()
        pool.clear()
        hosting.close()


# The LOAD's vlm field.

@pytest.fixture
def follower(nodes):
    a, b = nodes
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: "/nonexistent/fake.gguf")
    link = a.link_to(b)
    yield link
    link.bye()
    b.settle()
    pool.clear()
    hosting.close()


@pytest.mark.parametrize("vlm,status", [
    ({"model_type": "gemma4", "config": {"model_type": "gemma4"}}, Status.E_REFUSED),
    ({"model_type": vision.QWEN3_VL, "config": {"model_type": "pixtral"}}, Status.E_PROTO),
    ({"model_type": vision.QWEN3_VL}, Status.E_PROTO),
], ids=["uncovered", "another-config", "no-config"])
def test_a_load_whose_vlm_no_split_covers_is_refused(follower, vlm, status):
    with pytest.raises(ClusterRemoteError) as e:
        hop.load(follower, identity=IDENT, file="fake.gguf", start=1, end=2,
                 kv_bytes=1 << 20, vlm=vlm)
    assert e.value.status == status


# Low: load_vlm_segment copies _kq_weights_key / _kq_resident_arrays and
# rebinds _kq_store_src weakrefs onto the returned language-model owner.

def test_load_vlm_segment_transfers_weights_key_and_expert_store_weakref(monkeypatch):
    import gc
    import weakref
    from types import SimpleNamespace

    import mlx.nn as nn

    from gmlx.cluster import segment as seg_mod, vision as vis_mod
    from gmlx.gen import prefill_decay as pd
    from gmlx.load import loader as loader_mod, populate as pop_mod, vlm

    class _Block(nn.Module):
        pass

    class _Lang(nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = _Block()

    class _VlmContainer(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _Lang()

    box = [_VlmContainer()]
    lang_owner = box[0].language_model
    block = lang_owner.blk
    resident_seen: list = []

    monkeypatch.setattr(vlm, "preflight", lambda path: SimpleNamespace(arch="qwen3", shards=[path]))
    monkeypatch.setattr(pop_mod, "maybe_populate_for_load", lambda *a, **k: None)
    monkeypatch.setattr(pop_mod, "wait_for", lambda *a, **k: None)
    monkeypatch.setattr(seg_mod, "wire_skip", lambda shards, seg: set())
    monkeypatch.setattr(vlm, "load_gguf_wire_bytes",
                        lambda *a, **k: ({}, {}, "qwen3", {"qwen3.attention.head_count": 4,
                                                           "qwen3.attention.head_count_kv": 2}, {}))
    monkeypatch.setattr(loader_mod, "merge_indexer_sidecar", lambda *a, **k: None)
    monkeypatch.setattr(loader_mod, "segment_source_key", lambda *a, **k: "seg-weights-key")
    monkeypatch.setattr(vlm, "coalesce_split_experts", lambda a, km: (a, km, 0))
    monkeypatch.setattr(vlm, "remap_arrays", lambda *a, **k: ({}, {}, {}))
    monkeypatch.setattr(vlm, "build_vlm_model", lambda cfg: (box.pop(), {"text_config": {}}))
    monkeypatch.setattr(vis_mod, "lm_path", lambda mt: "language_model.")
    monkeypatch.setattr(vis_mod, "prune_towers", lambda m, mt: None)
    monkeypatch.setattr(
        vis_mod, "segment_owner",
        lambda m, mt, cfg, seg: (lang_owner, SimpleNamespace(prune=lambda o, s: None)),
    )
    monkeypatch.setattr(vlm, "require_tiled_gdn", lambda *a, **k: None)
    monkeypatch.setattr(vlm, "scale_text_rope", lambda *a, **k: None)
    monkeypatch.setattr(vlm, "load_table_sources", lambda *a, **k: None)
    monkeypatch.setattr(vlm, "hadamard_targets_for", lambda *a, **k: None)
    monkeypatch.setattr(vlm, "install_view_rebinds", lambda *a, **k: None)
    monkeypatch.setattr(vlm, "materialize_module_arrays", lambda *a, **k: None)
    monkeypatch.setattr(vlm, "collect_after_load", lambda *a, **k: None)
    monkeypatch.setattr(pd, "note_resident_model", lambda m: resident_seen.append(m))

    def fake_install_and_load(model, *a, **k):
        object.__setattr__(model, "_kq_weights_key", "seg-weights-key")
        object.__setattr__(model, "_kq_resident_arrays", ["arr0"])
        object.__setattr__(block, "_kq_store_src", (("fake.gguf",), 0, weakref.ref(model)))

    monkeypatch.setattr(vlm, "_install_and_load", fake_install_and_load)
    seg = SimpleNamespace(start=1, end=2, n_layers=4, holds=[])
    owner, _ = vlm.load_vlm_segment("/fake.gguf", {"model_type": "qwen3_vl"}, seg)
    assert owner is lang_owner
    assert resident_seen == [lang_owner]
    assert getattr(owner, "_kq_weights_key", None) == "seg-weights-key"
    assert getattr(owner, "_kq_resident_arrays", None) == ["arr0"]
    gc.collect()
    src = block.__dict__["_kq_store_src"]
    assert src[2]() is owner
