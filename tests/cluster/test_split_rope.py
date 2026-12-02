"""A model loaded under rope options (a config's ``rope_scaling:``) and
split runs as the whole model under the same options: the options reach
the config of the split's vision, each remote segment's LOAD and the
price of the split's KV. A follower refuses options it cannot apply as an
unsplit load does. CPU only: the link is loopback and every GGUF is
minted for the test."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cache.kv_cache import make_prompt_cache
from gmlx.cluster import hop, vision
from gmlx.cluster.errors import ClusterRemoteError, Status
from gmlx.cluster.host import Hosting
from gmlx.cluster.identity import gguf_identity
from gmlx.config import ModelClusterCfg
from gmlx.load import rope_scaling as rs
from gmlx.load.loader import load_model
from gmlx.load.rope_scaling import RopeOverride
from gmlx.load.vlm import load_vlm_model
from gmlx.serve import capacity
from split_macs import Mac, Spec, drive, pair_both, segments, wont_fit
from test_loader_api import _keep_vlm_render_bindings, _mint_tiny_llama
from test_residency import make_pool
from test_split_vision import _qwen3vl, _same, _whole_caches

pytestmark = pytest.mark.host_gb(64)

LINEAR = RopeOverride(rope_scaling="linear", rope_scale=4.0)
# LINEAR as a LOAD carries it.
LINEAR_BLOCK = {"type": "linear", "factor": 4.0}
YARN = RopeOverride(rope_scaling="yarn", rope_scale=4.0)
PINNED = ModelClusterCfg(cuts=(2,))
# Options of each kind a split must run as the whole model does: a scale,
# YaRN by its factor and with its own options, and a base or a frequency
# scale alone.
OPTIONS = {
    "linear": LINEAR,
    "yarn": YARN,
    "yarn options": RopeOverride(rope_scaling="yarn", rope_scale=4.0, yarn_orig_ctx=64,
                                 yarn_beta_fast=16.0, yarn_ext_factor=0.5),
    "freq base": RopeOverride(rope_freq_base=123456.0),
    "freq scale": RopeOverride(rope_freq_scale=0.3),
}


@pytest.fixture
def llama(tmp_path):
    path = tmp_path / "models" / "tiny.gguf"
    path.parent.mkdir(exist_ok=True)
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path)


@pytest.fixture
def macs(make_node, tmp_path, monkeypatch):
    """``(alpha, beta)`` over ``models/``; the whole model never fits
    alpha."""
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


@pytest.mark.parametrize("name", list(OPTIONS))
def test_a_text_split_under_rope_options_runs_as_the_whole_model_under_them(macs, tmp_path,
                                                                            name):
    """The text model of the Qwen3-VL pair, split with no mmproj: its tiny
    weights attend enough for the options to change its logits, where the
    tiny llama's do not."""
    options = OPTIONS[name]
    text, *_ = _qwen3vl(tmp_path)
    entry = macs.alpha.acquire(text, Spec(cluster=PINNED, rope_scaling=options))
    split = entry.split
    assert split is not None and split.plan.cuts == (2,)
    assert macs.alpha.loads[-1].split.vision is None
    whole, _, _ = load_model(text, rope_override=options)
    plain, _, _ = load_model(text)
    want = drive(whole, make_prompt_cache(whole))
    # The options change the model, and both Macs of the split take them.
    assert not mx.array_equal(want[0], drive(plain, make_prompt_cache(plain))[0])
    _same(want, drive(split.owner, split.owner.make_cache()), "qwen3")
    (seg,) = segments(macs.beta)
    assert seg.segment.spec.override == options and seg.segment.spec.kind is None


@pytest.mark.parametrize("name", list(OPTIONS))
def test_a_vision_split_under_rope_options_runs_an_image_turn_as_the_whole_model(
        macs, tmp_path, name):
    options = OPTIONS[name]
    text, mmproj, kind, _least, turn = _qwen3vl(tmp_path)
    entry = macs.alpha.acquire(text, Spec(mmproj=mmproj, mmproj_paired=True,
                                          rope_scaling=options))
    split = entry.split
    assert split is not None
    whole, _, processor = load_vlm_model(text, mmproj, rope_override=options)
    want = turn(whole, _whole_caches(whole, kind), processor)
    _same(want, turn(macs.alpha.loads[-1].model, split.owner.make_cache(), processor), kind)
    # The config every Mac builds the language model from rotates as the
    # options give.
    carried = macs.alpha.loads[-1].split.vision.config
    assert rs.from_config(vision.text_config_of(carried)).identity() == \
        rs.resolve_file(text, options).identity()


def test_a_split_prices_its_kv_at_the_context_its_rope_options_give(macs, llama):
    """A YaRN factor set by the options extends the context, as an unsplit
    load's price reads it."""
    entry = macs.alpha.acquire(llama, Spec(cluster=PINNED, rope_scaling=YARN))
    trained = capacity.trained_context_length(llama)
    assert entry.split.plan.ctx == capacity.effective_context_length(llama, YARN) \
        == 4 * trained


@pytest.fixture
def follower(nodes, llama):
    """A link to beta, which holds the tiny model, and beta's pool."""
    a, b = nodes
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: llama)
    links = []

    def link():
        links.append(a.link_to(b))
        return links[-1]
    yield SimpleNamespace(link=link, pool=pool, path=llama, identity=gguf_identity(llama))
    for ln in links:
        ln.bye()
    b.settle()
    pool.clear()
    hosting.close()


def _hosts(pool):
    from gmlx.serve.residency_types import SEGMENT_KIND

    return [e.segment for e in pool._entries.values() if e.kind == SEGMENT_KIND]


def test_layers_under_other_rope_options_are_another_segment(follower):
    f = follower
    hop.load(f.link(), identity=f.identity, file="tiny.gguf", start=2, end=4,
             kv_bytes=1 << 20)
    assert hop.rope_block(LINEAR) == LINEAR_BLOCK
    hop.load(f.link(), identity=f.identity, file="tiny.gguf", start=2, end=4,
             kv_bytes=1 << 20, rope=LINEAR_BLOCK)
    hosts = _hosts(f.pool)
    assert len(hosts) == 2 and {h.spec.override for h in hosts} == {None, LINEAR}


@pytest.mark.parametrize("rope,unwired,match", [
    ({"factor": 4.0, "kind": "linear"}, False, "unknown key 'kind'"),
    (LINEAR_BLOCK, True, "not supported for the llama architecture"),
], ids=["unknown-key", "unwired-arch"])
def test_a_follower_refuses_rope_options_it_cannot_apply(follower, monkeypatch, rope,
                                                         unwired, match):
    if unwired:
        monkeypatch.setattr(rs, "WIRED_ARCHES", rs.WIRED_ARCHES - {"llama"})
    with pytest.raises(ClusterRemoteError, match=match) as e:
        hop.load(follower.link(), identity=follower.identity, file="tiny.gguf", start=2,
                 end=4, kv_bytes=1 << 20, rope=rope)
    assert e.value.status == Status.E_REFUSED
    assert _hosts(follower.pool) == []


def test_a_follower_refuses_a_carried_config_that_rotates_other_than_the_options(
        nodes, tmp_path, monkeypatch):
    """A config made without the options, carried with them: the follower
    would rotate as the config says, so it refuses."""
    _keep_vlm_render_bindings(monkeypatch)
    text, mmproj, *_ = _qwen3vl(tmp_path)
    plain = vision.vision_split(text, mmproj)
    a, b = nodes
    _, pool, _ = make_pool(64, {})
    hosting = Hosting(b.listener, pool, lambda ident, name: text)
    link = a.link_to(b)
    try:
        with pytest.raises(ClusterRemoteError, match="rotates as none") as e:
            hop.load(link, identity=gguf_identity(text), file=os.path.basename(text),
                     start=2, end=4, kv_bytes=1 << 20, vlm=plain.load_meta(),
                     rope=LINEAR_BLOCK)
        assert e.value.status == Status.E_REFUSED
    finally:
        link.bye()
        b.settle()
        pool.clear()
        hosting.close()
