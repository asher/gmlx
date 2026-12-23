"""The rules around a split that keeps an mmproj's vision: the plan
prices the pair as its build does; a pair whose vision does not split is
never refused where its text model split before, under ``cluster:
always`` or a pin, and under auto a failure to build its config keeps
it on one Mac; a follower refuses a carried config this copy of the GGUF
does not make; and a follower loads a Llava segment from the config a
LOAD carries. CPU only: the link is loopback and every GGUF is minted
for the test."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import pytest

import mlx.core as mx
from mlx.utils import tree_flatten

from gmlx.cache.kv_cache import make_prompt_cache
from gmlx.cluster import cli, coordinator, hop, placement, routes, vision
from gmlx.cluster.errors import ClusterRefusal, ClusterRemoteError, Status
from gmlx.cluster.host import Hosting
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.placement import KIND_SPLIT, Pins, Placement, Plan
from gmlx.cluster.segment import Segment
from gmlx.config import ClusterCfg, ModelClusterCfg
from gmlx.load.loader import load_model
from gmlx.load.rope_scaling import RopeOverride
from gmlx.load.vlm import load_vlm_segment
from gmlx.serve import capacity
from gmlx.serve.residency_types import SEGMENT_KIND
from split_macs import Mac, Spec, drive, pair_both, wont_fit
from test_loader_api import (_keep_vlm_render_bindings, _mint_header_only_mmproj,
                             _mint_tiny_llama)
from test_residency import GB, make_pool
from test_split_vision import _qwen3vl, _same

pytestmark = pytest.mark.host_gb(64)

YARN = RopeOverride(rope_scaling="yarn", rope_scale=4.0)
CCFG = ClusterCfg(name="alpha")


# The plan.

@pytest.fixture
def home(tmp_path, monkeypatch):
    """This Mac is alpha, with beta paired and up, and room on both."""
    from gmlx.cluster import identity, pairing

    home = pairing.ClusterHome(tmp_path / "cluster")
    monkeypatch.setattr(identity, "default_name", lambda: "alpha")
    home.add_peer(pairing.PeerRecord(node_id="n-beta", name="beta", key="00",
                                     host="127.0.0.1", port=1))

    def peer_state(peer, home, ccfg, mine):
        return {"name": peer.name, "node_id": peer.node_id, "host": peer.host,
                "port": peer.port, "up": True, "detail": "", "offer_bytes": 100 * GB,
                "ram": 128 << 30}
    monkeypatch.setattr(cli, "_peer_state", peer_state)
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 10**9)
    return home


def _rm(mmproj, paired, rope=None, cluster=None):
    return SimpleNamespace(cluster=cluster, mmproj=mmproj, mmproj_paired=paired,
                           rope_scaling=rope)


def test_the_plan_prices_a_pair_as_its_build_does(tmp_path, home):
    """The vision's cuts and the mmproj beside the head, and the context
    the rope options give."""
    text, mmproj, *_ = _qwen3vl(tmp_path)
    doc = cli.plan_doc("vl", text, _rm(mmproj, True, YARN), CCFG, home,
                       nodes=["alpha", "beta"])
    assert doc["cuts"] == [2, 3] and doc["mmproj"] == os.path.basename(mmproj)
    assert doc["plan"]["kind"] == KIND_SPLIT and doc["plan"]["cuts"][0] >= 2
    trained = capacity.trained_context_length(text)
    assert doc["plan"]["ctx"] == capacity.effective_context_length(text, YARN) == 4 * trained
    assert doc["skipped"] == []


@pytest.mark.parametrize("paired", [True, False], ids=["paired", "explicit"])
def test_the_plan_of_a_pin_under_the_deepstack_layers(tmp_path, home, paired):
    """A pin is cluster: always. With an mmproj its folder paired, the
    plan splits without it, as the build does; with one the user named,
    it names why no split is made."""
    text, mmproj, *_ = _qwen3vl(tmp_path)
    doc = cli.plan_doc("vl", text, _rm(mmproj, paired), CCFG, home, nodes=["alpha", "beta"],
                       cuts=[1])
    if paired:
        assert doc["plan"]["kind"] == KIND_SPLIT and doc["plan"]["cuts"] == [1]
        assert "mmproj" not in doc and doc["cuts"] == [1, 2, 3]
        (line,) = doc["skipped"]
        assert line.startswith(f"it does not split with the vision of "
                               f"{os.path.basename(mmproj)} (")
        assert line.endswith("); cluster: always splits it without its mmproj")
    else:
        assert doc["plan"]["kind"] == "local"
        assert any(r.startswith("the pinned cuts: ") for r in doc["plan"]["reasons"])


# The build: never stricter than the text split it made before.

@pytest.fixture
def vl_macs(make_node, tmp_path, monkeypatch):
    """``(alpha, beta)`` over ``models/``; only alpha sees the mmproj, and
    the whole model never fits alpha."""
    _keep_vlm_render_bindings(monkeypatch)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = str(tmp_path / "models")
    os.makedirs(folder, exist_ok=True)
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    wont_fit(monkeypatch, alpha)
    yield SimpleNamespace(alpha=alpha, beta=beta)
    alpha.close()
    beta.close()


def _without_vision(m, text, mmproj, caplog, why):
    """alpha's split left out the mmproj, with one line naming ``why``."""
    load = m.alpha.loads[-1]
    assert load.split.drop_vision and load.split.vision is None
    assert load.split.mmproj is None
    line = next(r.getMessage() for r in caplog.records
                if "splits it without its mmproj" in r.getMessage())
    assert line.startswith(f"cluster: {os.path.basename(text)} does not split with the "
                           f"vision of {os.path.basename(mmproj)} (")
    assert why in line


@pytest.mark.parametrize("paired", [True, False], ids=["paired", "explicit"])
def test_under_always_a_pin_under_the_deepstack_layers_splits_the_text_model(
        vl_macs, tmp_path, caplog, paired):
    m = vl_macs
    caplog.set_level(logging.INFO)
    text, mmproj, *_ = _qwen3vl(tmp_path)
    spec = Spec(cluster=ModelClusterCfg(split="always", cuts=(1,)), mmproj=mmproj,
                mmproj_paired=paired)
    if not paired:
        with pytest.raises(ClusterRefusal, match=r"^cluster: always cannot split "
                           r"tiny-vl\.gguf: .*the pinned cuts: "):
            m.alpha.acquire(text, spec)
        return
    entry = m.alpha.acquire(text, spec)
    assert entry.split is not None and entry.split.plan.cuts == (1,)
    _without_vision(m, text, mmproj, caplog, "the pinned cuts: ")
    split = entry.split
    whole, _, _ = load_model(text)
    _same(drive(whole, make_prompt_cache(whole)),
          drive(split.owner, split.owner.make_cache()), "qwen3")


def _boom(*_a, **_k):
    return 1 // 0


@pytest.mark.parametrize("where", ["_config", "spec_of"])
@pytest.mark.parametrize("policy,paired", [("auto", False), ("auto", True),
                                           ("always", True)],
                         ids=["auto-explicit", "auto-paired", "always-paired"])
def test_a_pair_whose_split_fails_to_build_loads_as_before(vl_macs, tmp_path, monkeypatch,
                                                           caplog, where, policy, paired):
    """Any failure in the config or the spec of the vision's split: under
    auto the model loads on one Mac with one line; under always, a pair
    its folder paired splits its text model."""
    m = vl_macs
    caplog.set_level(logging.INFO)
    text, mmproj, *_ = _qwen3vl(tmp_path)
    monkeypatch.setattr(vision, where, _boom)
    spec = Spec(cluster=ModelClusterCfg(split=policy), mmproj=mmproj, mmproj_paired=paired)
    entry = m.alpha.acquire(text, spec)
    why = "by zero"
    if policy == "auto":
        assert entry.split is None and m.alpha.loads[-1].split is None
        line = next(r.getMessage() for r in caplog.records
                    if r.getMessage().startswith("cluster: tiny-vl.gguf is not split ("))
        assert why in line and line.endswith("; it loads as it does without a cluster")
    else:
        assert entry.split is not None
        _without_vision(m, text, mmproj, caplog, why)


@pytest.mark.parametrize("paired", [True, False], ids=["paired", "explicit"])
def test_a_pin_route_takes_a_pin_under_the_deepstack_layers_as_a_build_does(
        tmp_path, monkeypatch, paired):
    import gmlx.config

    from gmlx.cluster.cli import PinError

    monkeypatch.setattr(gmlx.config, "env_for", lambda rm: {})
    text, mmproj, *_ = _qwen3vl(tmp_path)
    rm = _rm(mmproj, paired)
    if paired:
        routes._check_pin("vl", text, rm, Pins((), (1,)))
    else:
        with pytest.raises(PinError, match="^cuts: "):
            routes._check_pin("vl", text, rm, Pins((), (1,)))
    routes._check_pin("vl", text, rm, Pins((), (2,)))


def test_a_pin_route_builds_the_vision_under_the_rope_options(tmp_path, monkeypatch):
    """A pin builds the split's vision config under the model's rope
    options, as the split's make does, so options its architecture does
    not take are refused at pin time, not at the load after it."""
    import gmlx.config
    from gmlx.load import rope_scaling as rs

    monkeypatch.setattr(gmlx.config, "env_for", lambda rm: {})
    text, mmproj, *_ = _qwen3vl(tmp_path)
    routes._check_pin("vl", text, _rm(mmproj, False, YARN), Pins((), (2,)))
    monkeypatch.setattr(rs, "WIRED_ARCHES", rs.WIRED_ARCHES - {"qwen3vl"})
    with pytest.raises(routes.Refused, match="^a pin cannot split vl: the config of .* "
                       "cannot be built: the rope scaling options are not supported for "
                       "the qwen3vl architecture"):
        routes._check_pin("vl", text, _rm(mmproj, False, YARN), Pins((), (2,)))
    routes._check_pin("vl", text, _rm(mmproj, False), Pins((), (2,)))


# The follower.

@pytest.fixture
def vl_follower(nodes, tmp_path, monkeypatch):
    """A link to beta, which holds the tiny Qwen3-VL text GGUF, its pool,
    and the pair's split."""
    _keep_vlm_render_bindings(monkeypatch)
    text, mmproj, *_ = _qwen3vl(tmp_path)
    a, b = nodes
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: text)
    link = a.link_to(b)
    yield SimpleNamespace(link=link, pool=pool, text=text,
                          vision=vision.vision_split(text, mmproj))
    link.bye()
    b.settle()
    pool.clear()
    hosting.close()


def _carried(config, which):
    import copy

    c = copy.deepcopy(config)
    t = c["text_config"]
    if which == "heads-0":
        t["num_attention_heads"] = 0
    elif which == "layers-6":
        t["num_hidden_layers"] = 6
    elif which == "hidden-x2":
        t["hidden_size"] *= 2
    elif which == "hidden-str":
        t["hidden_size"] = "wide"
    elif which == "text-none":
        c["text_config"] = None
    elif which == "deepstack-3":
        c["vision_config"]["deepstack_visual_indexes"] = [0, 0, 0]
    elif which == "head-dim-x2":
        t["head_dim"] *= 2
    elif which == "theta-x2":
        t["rope_theta"] *= 2
    elif which == "mrope-moved":
        m = t["rope_scaling"]["mrope_section"]
        t["rope_scaling"]["mrope_section"] = [m[0] + 1, m[1] - 1, *m[2:]]
    elif which == "mrope-str":
        t["rope_scaling"]["mrope_section"] = "wide"
    return c


@pytest.mark.parametrize("which,match", [
    ("heads-0", "has num_attention_heads 0, and this Mac's copy of the GGUF has 4"),
    ("layers-6", "has num_hidden_layers 6, and this Mac's copy of the GGUF has 4"),
    ("hidden-x2", "has hidden_size"),
    ("hidden-str", "has hidden_size 'wide'"),
    ("text-none", "has no text config"),
    # Three deepstack layers stay on the coordinator: 2 is no cut.
    ("deepstack-3", "layers 2-4 are no segment of this model: its cuts are 3"),
    ("head-dim-x2", "has head_dim 32, and this Mac's copy of the GGUF has 16"),
    ("theta-x2", "has rope_theta"),
    ("mrope-moved", "has mrope_section"),
    ("mrope-str", "has mrope_section 'wide'"),
])
def test_a_follower_refuses_a_carried_config_its_copy_does_not_make(vl_follower, which,
                                                                    match):
    f = vl_follower
    vlm = {"model_type": vision.QWEN3_VL, "config": _carried(f.vision.config, which)}
    with pytest.raises(ClusterRemoteError, match=match) as e:
        hop.load(f.link, identity=gguf_identity(f.text), file=os.path.basename(f.text),
                 start=2, end=4, kv_bytes=1 << 20, vlm=vlm)
    assert e.value.status == Status.E_REFUSED


def test_a_follower_loads_a_llava_segment_from_the_config_its_load_carries(
        nodes, tmp_path, monkeypatch):
    """A Llava pair from its headers: the follower builds the container
    from the config the LOAD carries, prunes its towers and holds only its
    layers, and the split runs as the whole language model."""
    _keep_vlm_render_bindings(monkeypatch)
    text = str(tmp_path / "models" / "tiny-llava.gguf")
    mmproj = str(tmp_path / "coordinator-only" / "mmproj-tiny-llava.gguf")
    for p in (text, mmproj):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    _mint_tiny_llama(text, q8_0=True, untied=True, layers=4)
    _mint_header_only_mmproj(mmproj, **{
        "clip.has_llava_projector": 1, "clip.vision.block_count": 1,
        "clip.vision.embedding_length": 32, "clip.vision.feed_forward_length": 64,
        "clip.vision.attention.head_count": 4, "clip.vision.image_size": 28,
        "clip.vision.patch_size": 14})
    vis = vision.vision_split(text, mmproj)
    assert vis is not None and vis.model_type == vision.LLAVA
    _kind, spec = vision.spec_of(vis)
    n, cut = spec.n_layers, 2
    pruned = []
    real_prune = vision.prune_towers

    def prune(container, model_type):
        pruned.append(model_type)
        real_prune(container, model_type)
    monkeypatch.setattr(vision, "prune_towers", prune)

    a, b = nodes
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: text)
    link = a.link_to(b)
    try:
        h = hop.load(link, identity=gguf_identity(text), file=os.path.basename(text),
                     start=cut, end=n, kv_bytes=1 << 20, vlm=vis.load_meta())
        assert pruned == [vision.LLAVA]
        (seg,) = [e.segment for e in pool._entries.values() if e.kind == SEGMENT_KIND]
        assert (seg.spec.start, seg.spec.end, seg.spec.kind) == (cut, n, vision.LLAVA)
        names = [k for k, _ in tree_flatten(seg.model.parameters())]
        assert names and {int(k.split(".")[2]) for k in names} == set(range(cut, n))

        head, adapter = load_vlm_segment(text, vis.config, Segment.of(spec, 0, cut))
        whole, _ = load_vlm_segment(text, vis.config, Segment.of(spec, 0, n))
        plan = Plan(KIND_SPLIT, (Placement("alpha", 0, cut, 1, 1000, 1, 1),
                                 Placement("beta", cut, n, 1, 1000, 1, 1)),
                    ctx=128, width=1, fits=True)
        split = coordinator.install(head, adapter, plan, [h])
        hid = vis.config["text_config"]["hidden_size"]
        emb = mx.random.normal((1, 9, hid), key=mx.random.key(17))

        def turn(lm, caches):
            out = [lm(mx.array([[1] * 9]), inputs_embeds=emb, cache=caches).logits]
            for tok in (12, 13):
                out.append(lm(mx.array([[tok]]), cache=caches).logits)
            mx.eval(out)
            return out
        _same(turn(whole, adapter.make_cache(whole, 0, n)),
              turn(split.owner, split.owner.make_cache()), vision.LLAVA)
    finally:
        link.bye()
        b.settle()
        pool.clear()
        hosting.close()
