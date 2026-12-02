"""Each link priced on its own: a peer's transport from the cluster
settings, its link's round trip and rate read by that transport from the
profile and the bench, and a prefill chunk's hidden state charged at the
link's rate. CPU only."""
from __future__ import annotations

import dataclasses

import pytest

from gmlx import config as gcfg
from gmlx.cluster import bench, placement, profile, transport
from gmlx.cluster.contract import ClusterSpec
from gmlx.cluster.placement import LayerCosts, Offer, Profile, plan_split
from gmlx.config import ConfigError, _parse_cluster
from gmlx.load.headerscan import scan_gguf
from test_loader_api import _mint_tiny_llama

GB = 10**9
COSTS = LayerCosts(weights=(GB,) * 8, kv=((),) * 8, hop_bytes=8192)
SPEC = ClusterSpec(n_layers=8, cuts=tuple(range(1, 8)))
# Either peer holds the whole model: the thin coordinator's other Mac.
OFFERS = [Offer("alpha", int(2.5 * GB), local=True), Offer("beta", 9 * GB),
          Offer("gamma", 9 * GB)]
NAMES = ("alpha", "beta", "gamma")


def _plan(costs=COSTS, timed=None, **kw):
    return plan_split(costs, SPEC, OFFERS, ctx=1, profile=timed, **kw)


def test_a_peer_takes_its_own_transport_over_the_cluster_blocks(monkeypatch):
    assert set(gcfg.CLUSTER_TRANSPORTS) == set(transport.KINDS)
    assert _parse_cluster({"peers": {"studio": {"transport": "TCP"}}}).peers == {
        "studio": {"transport": "tcp"}}
    monkeypatch.setattr(gcfg, "CLUSTER_TRANSPORTS", ("tcp", "slow"))
    ccfg = _parse_cluster({"peers": {"studio": {"transport": "slow"}, "mini": {}}})
    assert [ccfg.transport_for(n) for n in ("studio", "mini", "other")] == ["slow", "tcp", "tcp"]
    for bad, why in (({"peers": ["studio"]}, "cluster.peers: expected a mapping"),
                     ({"peers": {"Studio Mac": {}}}, "is not a Mac's name"),
                     ({"peers": {"studio": "slow"}}, "cluster.peers.studio: expected a mapping"),
                     ({"peers": {"studio": {"transport": "rdma"}}},
                      "cluster.peers.studio.transport: 'rdma' is not available"),
                     ({"peers": {"studio": {"via": "tcp"}}}, "cluster.peers.studio: unknown key via")):
        with pytest.raises(ConfigError, match=why):
            _parse_cluster(bad)


def test_a_prefill_chunk_charges_each_hop_at_its_links_rate():
    """Either peer runs a layer as fast. beta's link answers sooner;
    gamma's carries a chunk four times as fast."""
    timed = Profile(layer_s=dict.fromkeys(NAMES, 2e-3), prefill_s=dict.fromkeys(NAMES, 1e-5),
                    hop_s={"beta": 2e-4, "gamma": 3e-4},
                    link_bytes_per_s={"beta": 1e9, "gamma": 4e9})
    decode, prefill = _plan(timed=timed, objective="decode"), _plan(timed=timed,
                                                                    objective="prefill")
    assert (decode.nodes, prefill.nodes) == (("alpha", "beta"), ("alpha", "gamma"))
    # A decode token pays the round trip; a 2048-token chunk the hidden
    # state out and back too.
    assert decode.est_token_s == pytest.approx(8 * 2e-3 + 2e-4)
    assert prefill.est_prefill_s == pytest.approx(8 * 2048 * 1e-5 + 3e-4
                                                  + 2 * 8192 * 2048 / 4e9)
    assert not any("link rate" in r for r in (*decode.reasons, *prefill.reasons))
    # Without the hidden state's size or a link's rate, only the round trip
    # counts, and the plan says which hops have no rate.
    bare = _plan(dataclasses.replace(COSTS, hop_bytes=0), timed, objective="prefill")
    assert bare.nodes == ("alpha", "beta")
    assert not any("link rate" in r for r in bare.reasons)
    got = _plan(timed=dataclasses.replace(timed, link_bytes_per_s={"gamma": 4e9}),
                objective="prefill")
    assert got.nodes == ("alpha", "beta")
    assert got.est_prefill_s == pytest.approx(8 * 2048 * 1e-5 + 2e-4)
    assert got.reasons[-1] == ("the profile has no link rate for beta, so a prefill "
                               "chunk's hop there costs only its round trip")


def test_the_planner_reads_each_peers_link_on_its_transport():
    doc = {"nodes": {n: {"decode_layer_s": 2e-3} for n in (*NAMES, "delta")},
           "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 1e9},
                              "slow": {"rtt_s": 5e-3, "bytes_per_s": 1e8}},
                     "gamma": {"tcp": {"rtt_s": 4e-4, "bytes_per_s": 3e9}}}}
    offers = [Offer(n, GB, local=n == "alpha") for n in (*NAMES, "delta")]
    # delta, timed on no link, takes the median of the others on tcp.
    plain = profile.planner_profile(doc, offers)
    assert plain.hop_s == pytest.approx({"beta": 2e-4, "gamma": 4e-4, "delta": 3e-4})
    assert plain.link_bytes_per_s == {"beta": 1e9, "gamma": 3e9, "delta": 2e9}
    slow = profile.planner_profile(doc, offers,
                                   transport_for=lambda n: "slow" if n == "beta" else "tcp")
    assert slow.hop_s == {"beta": 5e-3, "gamma": 4e-4, "delta": 4e-4}
    assert slow.link_bytes_per_s == {"beta": 1e8, "gamma": 3e9, "delta": 3e9}
    # A transport no peer's link was timed on gives no hop time.
    other = profile.planner_profile(doc, offers,
                                    transport_for=lambda n: "slow" if n == "gamma" else "tcp")
    assert other.hop_s == {"beta": 2e-4, "delta": 2e-4}


def test_a_hop_carries_the_hidden_width_times_its_streams(tmp_path):
    assert placement._hop_bytes({"hidden_size": 4096}) == 8192
    assert placement._hop_bytes({"hidden_size": 4096, "hc_mult": 4}) == 4 * 8192
    assert placement._hop_bytes({"text_config": {"hidden_size": 2048},
                                 "hidden_size": 99}) == 4096
    assert placement._hop_bytes({}) == placement._hop_bytes({"hidden_size": True}) == 0
    path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(path, layers=4)
    width = scan_gguf(path).kv["llama.embedding_length"]
    assert placement.price_for(path, ctx=64).costs.hop_bytes == 2 * width


def test_the_bench_keeps_each_links_times_under_its_transport():
    class Api:
        def get(self, path):
            return {"peers": [{"name": "beta", "up": True, "rtt_ms": 0.7, "transport": "slow"},
                              {"name": "gamma", "up": True, "rtt_ms": 0.3}]}
    links = bench.measure_links(Api(), 1)
    assert (links["beta"]["transport"], links["gamma"]["transport"]) == ("slow", "tcp")
    doc = {"meta": {"node": "alpha", "node_id": "n1", "links": links, "best": {}},
           "models": [{"file": "tiny.gguf", "model_type": "llama", "n_layers": 4}],
           "results": {"a": {"measured": {"nodes": {}, "links": {"beta": {"slow": {
               "rtt_s": 5e-4, "bytes_per_s": 2e9, "samples": 3}}}}}}}
    # beta's served times under its transport; gamma's ping under tcp.
    assert bench.profile_doc(doc)["links"] == {
        "beta": {"slow": {"rtt_s": 5e-4, "bytes_per_s": 2e9, "samples": 3}},
        "gamma": {"tcp": {"rtt_s": 3e-4, "bytes_per_s": None, "samples": 0}}}
