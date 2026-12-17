"""Each link priced on its own: a peer's transport from the cluster
settings, its link's round trip and rate read by that transport from the
profile and the bench, a peer without a rate priced at the median of the
rated ones on its transport, and what a prefill chunk crosses each hop as
charged at the link's rate. CPU only."""
from __future__ import annotations

import dataclasses
import json

import pytest

from gmlx import config as gcfg
from gmlx.cluster import bench, placement, profile, transport
from gmlx.cluster.contract import ClusterSpec, HopWire
from gmlx.cluster.placement import LayerCosts, Offer, Profile, plan_split
from gmlx.config import ConfigError, _parse_cluster
from gmlx.load.headerscan import scan_gguf
from test_loader_api import _mint_tiny_llama

GB = 10**9
COSTS = LayerCosts(weights=(GB,) * 8, kv=((),) * 8, hop=HopWire(each=8192))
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
    # Balanced weighs the chunk's crossing too.
    assert _plan(timed=timed, objective="balanced").nodes == ("alpha", "gamma")
    # A decode token pays the round trip; a 2048-token chunk the hidden
    # state out and back too.
    assert decode.est_token_s == pytest.approx(8 * 2e-3 + 2e-4)
    assert prefill.est_prefill_s == pytest.approx(8 * 2048 * 1e-5 + 3e-4
                                                  + 2 * 8192 * 2048 / 4e9)
    assert not any("link rate" in r for r in (*decode.reasons, *prefill.reasons))
    # Without what a hop carries, only the round trip counts.
    bare = _plan(dataclasses.replace(COSTS, hop=HopWire()), timed, objective="prefill")
    assert bare.nodes == ("alpha", "beta")
    assert not any("link rate" in r for r in bare.reasons)
    # Nor does a missing rate, so no reason names it.
    bare = _plan(dataclasses.replace(COSTS, hop=HopWire()),
                 dataclasses.replace(timed, link_bytes_per_s={}), objective="prefill")
    assert not any("link rate" in r for r in bare.reasons)
    # A peer with a round trip and no rate takes the median of the rated
    # peers on its transport; with none there, the plan says it has no
    # rate and charges only the round trip.
    got = _plan(timed=dataclasses.replace(timed, link_bytes_per_s={"gamma": 4e9}),
                objective="prefill")
    assert got.nodes == ("alpha", "beta")
    assert got.est_prefill_s == pytest.approx(8 * 2048 * 1e-5 + 2e-4 + 2 * 8192 * 2048 / 4e9)
    assert not any("link rate" in r for r in got.reasons)
    for rates, via in (({"gamma": 4e9}, {"beta": "slow"}), ({}, {})):
        got = _plan(timed=dataclasses.replace(timed, link_bytes_per_s=rates, transport=via),
                    objective="prefill")
        assert got.nodes == ("alpha", "beta")
        assert got.est_prefill_s == pytest.approx(8 * 2048 * 1e-5 + 2e-4)
        assert got.reasons[-1] == ("the profile has no link rate for beta, so a prefill "
                                   "chunk's hop there costs only its round trip")


def test_a_peer_without_a_rate_does_not_take_the_prefill_for_free():
    """beta answers sooner, gamma later, and only beta's link is rated:
    gamma is priced at beta's rate, so the plan is the one both rated
    give."""
    timed = Profile(layer_s=dict.fromkeys(NAMES, 2e-3), prefill_s=dict.fromkeys(NAMES, 1e-5),
                    hop_s={"beta": 2e-4, "gamma": 3e-4})
    plans = [_plan(timed=dataclasses.replace(timed, link_bytes_per_s=r), objective="prefill")
             for r in ({"beta": 1e9}, {"beta": 1e9, "gamma": 1e9})]
    assert plans[0].nodes == plans[1].nodes == ("alpha", "beta")
    assert plans[0].est_prefill_s == pytest.approx(plans[1].est_prefill_s)
    assert not any("link rate" in r for r in plans[0].reasons)
    # The median of three rated peers, for a fourth.
    four = Profile(layer_s=dict.fromkeys("abcde", 2e-3), hop_s=dict.fromkeys("bcde", 2e-4),
                   link_bytes_per_s={"b": 1e9, "c": 2e9, "d": 6e9})
    assert four.rates() == {"b": 1e9, "c": 2e9, "d": 6e9, "e": 2e9}


@pytest.mark.parametrize("rate", [0.5, 1e-300, 5e-324, 0, -1, None, "fast", True, 1e14])
def test_a_profiles_link_rate_under_one_byte_a_second_is_none(tmp_path, rate):
    """A hand-edited rate the planner cannot price is dropped at load, as
    any other bad value: the peer is priced at the median of the rated
    peers on its transport, and every plan's estimate is finite."""
    import math
    from types import SimpleNamespace

    home = SimpleNamespace(path=str(tmp_path))
    ident = "ab" * 32
    path = profile.path_for(home, ident)
    path.parent.mkdir(parents=True)
    nodes = {n: {"decode_layer_s": 2e-3, "prefill_layer_s": 1e-5, "decode_samples": 8,
                 "prefill_samples": 8} for n in NAMES}
    links = {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": rate, "samples": 8}},
             "gamma": {"tcp": {"rtt_s": 3e-4, "bytes_per_s": 1e9, "samples": 8}}}
    path.write_text(json.dumps({"version": profile.VERSION, "identity": ident, "nodes": nodes,
                                "links": links}))
    doc = profile.load(home, ident)
    assert doc["links"]["beta"]["tcp"]["bytes_per_s"] is None
    timed = profile.planner_profile(doc, OFFERS)
    assert timed.rates() == {"beta": 1e9, "gamma": 1e9}
    for objective in ("prefill", "balanced", "decode"):
        p = _plan(timed=timed, objective=objective)
        assert math.isfinite(p.est_prefill_s) and math.isfinite(p.est_token_s)
    # A rate of 1 is kept; so is one made by hand under 1, read as none.
    assert profile._num(1.0, 1e13, least=1.0) == 1.0
    hand = Profile(layer_s=dict.fromkeys(NAMES, 2e-3), prefill_s=dict.fromkeys(NAMES, 1e-5),
                   hop_s={"beta": 2e-4, "gamma": 3e-4},
                   link_bytes_per_s={"beta": 1e-300, "gamma": float("inf")})
    assert hand.rates() == {}
    assert math.isfinite(_plan(timed=hand, objective="prefill").est_prefill_s)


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
    # A peer timed on its transport without a rate there takes no rate
    # from another transport's peers.
    doc["links"]["beta"]["slow"]["bytes_per_s"] = None
    slow = profile.planner_profile(doc, offers,
                                   transport_for=lambda n: "slow" if n == "beta" else "tcp")
    assert slow.transport == {"beta": "slow"}
    assert slow.rates() == {"gamma": 3e9, "delta": 3e9}


@pytest.mark.parametrize("choice,size", [("bfloat16", 2), ("float32", 4)])
def test_a_gguf_is_priced_at_its_adapters_hop_at_this_macs_activation_dtype(
        tmp_path, monkeypatch, choice, size):
    from gmlx.load import dtypes

    monkeypatch.setenv(dtypes.ENV_VAR, choice)
    path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(path, layers=4)
    width = scan_gguf(path).kv["llama.embedding_length"]
    assert dtypes.activation_dtype("llama").size == size
    want = HopWire(each=width * size)
    assert placement.model_spec(path)[1].hop == want
    assert placement.price_for(path, ctx=64).costs.hop == want


# Gemma 4 and Kimi-K3 shaped: per-layer inputs of 8 values, and a bank
# entry made by layers 0, 3 and 6.
GEMMA = HopWire(each=64, out_layer=(16,) * 8)
BANK = tuple(64 if i % 3 == 0 else 0 for i in range(8))
KIMI = HopWire(each=64, out_before=BANK, back_layer=BANK)
# Qwen3-VL shaped: three positions sent with each token, none sent back.
VL = HopWire(each=64, out_each=12)
# Hy4-Flash shaped: row ids and a flag out with each token, and a planned
# prefill chunk's next row ids, one token's for each planned token.
FLASH = HopWire(each=64, out_each=9, out_planned=8)


@pytest.mark.parametrize("wire,cuts", [(GEMMA, (2, 5)), (GEMMA, (1,)), (KIMI, (2, 5)),
                                       (KIMI, (2, 4)), (KIMI, (2, 6)), (KIMI, (1,)),
                                       (VL, (2, 5)), (FLASH, (2, 5))])
def test_each_hop_is_charged_for_what_its_layers_carry(wire, cuts):
    """The cuts pinned over three Macs of one link rate: each hop pays its
    round trip and what a chunk crosses it as at the rate."""
    costs = dataclasses.replace(COSTS, hop=wire)
    timed = Profile(layer_s=dict.fromkeys(NAMES, 2e-3), prefill_s=dict.fromkeys(NAMES, 1e-5),
                    hop_s={"beta": 2e-4, "gamma": 3e-4},
                    link_bytes_per_s={"beta": 1e9, "gamma": 1e9})
    nodes = ("alpha", "beta", "gamma")[:len(cuts) + 1]
    plan = _plan(costs, timed, objective="prefill",
                 pins=placement.Pins(nodes=nodes, cuts=cuts))
    assert plan.cuts == cuts and plan.fits
    bounds = list(zip(cuts, (*cuts[1:], 8)))
    hops = sum(timed.hop_s[n] + ((wire.sent(a, b) + wire.returned(a, b)) * 2048
                                 + wire.sent_planned(2048, 2048)) / 1e9
               for n, (a, b) in zip(nodes[1:], bounds))
    assert plan.est_prefill_s == pytest.approx(8 * 2048 * 1e-5 + hops)
    # A decode token is never told a plan.
    decode = _plan(costs, timed, objective="decode",
                   pins=placement.Pins(nodes=nodes, cuts=cuts))
    assert decode.est_token_s == pytest.approx(8 * 2e-3 + sum(timed.hop_s[n]
                                                              for n in nodes[1:]))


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
