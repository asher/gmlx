"""What a split's times choose its cuts for: the least decode token time,
the least prefill chunk time, or their weighted sum; a profile without
prefill times planning for decode; a Mac without neural accelerators
taking less of the prefill; the settings that choose. CPU only."""
from __future__ import annotations

import pytest

from gmlx.cluster import placement, prior, profile
from gmlx.cluster.contract import ClusterSpec
from gmlx.cluster.placement import LayerCosts, Offer, Profile, plan_split
from gmlx.config import ClusterCfg, ConfigError, ModelClusterCfg, _normalize_model_cluster, \
    _parse_cluster

GB = 10**9
COSTS = LayerCosts(weights=(GB,) * 8, kv=((),) * 8, step_bytes=(GB,) * 8,
                   step_params=(2 * GB,) * 8)
SPEC = ClusterSpec(n_layers=8, cuts=tuple(range(1, 8)))
# Each Mac holds six of the eight layers: a split of two, cut 2 to 6.
OFFERS = [Offer("alpha", int(6.5 * GB), local=True), Offer("beta", int(6.5 * GB))]
# alpha decodes twice as fast as beta; beta prefills four times as fast.
TIMED = Profile(layer_s={"alpha": 2e-3, "beta": 4e-3}, prefill_s={"alpha": 4e-5, "beta": 1e-5})


def _plan(profile=TIMED, offers=OFFERS, **kw):
    return plan_split(COSTS, SPEC, offers, ctx=1, profile=profile, **kw)


def test_decode_and_prefill_times_choose_their_own_cuts():
    decode, prefill = _plan(objective="decode"), _plan(objective="prefill")
    assert decode.cuts == (6,) and prefill.cuts == (2,)
    assert decode.est_token_s == pytest.approx(6 * 2e-3 + 2 * 4e-3)
    # A prefill chunk of the server's step through every layer.
    assert decode.est_prefill_s == pytest.approx(2048 * (6 * 4e-5 + 2 * 1e-5))
    assert prefill.est_prefill_s == pytest.approx(2048 * (2 * 4e-5 + 6 * 1e-5))
    assert any("least estimated prefill time per 2048-token chunk" in r
               for r in prefill.reasons)
    assert (decode.objective, prefill.to_json()["objective"]) == ("decode", "prefill")
    # A smaller chunk prices the same cuts, each chunk faster.
    small = _plan(objective="prefill", chunk=512)
    assert small.cuts == (2,) and small.est_prefill_s == pytest.approx(prefill.est_prefill_s / 4)


def test_balanced_weighs_each_time_over_its_time_on_this_mac_alone():
    # A layer costs alpha 1/8 of each; beta 2/8 of decode and 1/32 of
    # prefill: alpha is cheaper at weight 1/2, beta past weight 4/7.
    assert _plan().cuts == (6,)
    assert _plan(prefill_weight=0.9).cuts == (2,)
    assert _plan(prefill_weight=0.0).cuts == _plan(objective="decode").cuts
    assert _plan(prefill_weight=1.0).cuts == _plan(objective="prefill").cuts
    assert any("weighted 0.1 and 0.9" in r for r in _plan(prefill_weight=0.9).reasons)


def test_balanced_charges_each_hop_in_both_phases():
    # Either peer holds the whole model and runs a layer as fast: the
    # thin coordinator's other Mac is the one of the shorter round trip.
    offers = [Offer("alpha", int(2.5 * GB), local=True), Offer("beta", 9 * GB),
              Offer("gamma", 9 * GB)]
    timed = Profile(layer_s=dict.fromkeys(("alpha", "beta", "gamma"), 2e-3),
                    prefill_s=dict.fromkeys(("alpha", "beta", "gamma"), 1e-5),
                    hop_s={"beta": 5e-4, "gamma": 2e-4})
    plan = _plan(timed, offers)
    assert (plan.nodes, plan.thin, plan.objective) == (("alpha", "gamma"), True, "balanced")


def test_a_profile_without_prefill_times_plans_for_decode():
    decode_only = Profile(layer_s=TIMED.layer_s, prefill_s={"alpha": 4e-5})
    plan = _plan(decode_only, objective="prefill")
    assert plan.cuts == (6,) and plan.objective == "decode" and plan.est_prefill_s is None
    assert any("no prefill time for every Mac, so the cuts are chosen for decode, not "
               "prefill" in r for r in plan.reasons)


def test_a_profile_fills_prefill_times_only_from_measured_ones():
    """A phase the profile times for no Mac stays untimed, so the plan is
    for decode; one it times for some Macs fills the rest from their
    chips, scaled by the timed ones."""
    offers = [Offer("alpha", int(6.5 * GB), local=True, chip="Apple M4 Max"),
              Offer("beta", int(6.5 * GB), chip="Apple M5 Pro")]
    est = prior.layer_times(offers, COSTS)
    doc = {"nodes": {"alpha": {"decode_layer_s": 2e-3}, "beta": {"decode_layer_s": 4e-3}},
           "links": {}}
    got = profile.planner_profile(doc, offers, COSTS)
    assert (got.prefill_s, got.source) == ({}, "profile")
    assert _plan(got, offers).objective == "decode"
    doc["nodes"]["alpha"]["prefill_layer_s"] = 3 * est["alpha"][1]
    got = profile.planner_profile(doc, offers, COSTS)
    assert got.prefill_s == pytest.approx({"alpha": 3 * est["alpha"][1],
                                           "beta": 3 * est["beta"][1]})
    assert got.source == "profile and the chip estimates"
    assert _plan(got, offers).objective == "balanced"


def test_a_mac_without_neural_accelerators_takes_less_of_the_prefill():
    """An M4 Max reads memory faster than an M5 Pro, which computes
    faster: from their chips alone the M4 Max coordinating keeps the most
    layers for decode and the fewest for prefill."""
    offers = [Offer("alpha", int(6.5 * GB), local=True, chip="Apple M4 Max"),
              Offer("beta", int(6.5 * GB), chip="Apple M5 Pro")]
    chips = profile.planner_profile(None, offers, COSTS)
    assert set(chips.prefill_s) == {"alpha", "beta"}
    assert _plan(chips, offers, objective="decode").cuts == (6,)
    assert _plan(chips, offers, objective="prefill").cuts == (2,)


def test_an_objective_or_weight_out_of_range_is_refused():
    with pytest.raises(ValueError, match="objective 'fast' is not one of"):
        _plan(objective="fast")
    with pytest.raises(ValueError, match="prefill weight 1.5 is not between 0 and 1"):
        _plan(prefill_weight=1.5)


def test_the_settings_choose_the_objective_a_model_over_the_cluster_block(monkeypatch):
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    ccfg = _parse_cluster({"optimize": "prefill", "prefill_weight": 0.25})
    assert (ccfg.optimize, ccfg.prefill_weight) == ("prefill", 0.25)
    assert (ClusterCfg().optimize, ClusterCfg().prefill_weight) == ("balanced", 0.5)
    model = _normalize_model_cluster({"optimize": "Decode", "prefill_weight": 1})
    assert model == ModelClusterCfg(optimize="decode", prefill_weight=1.0)
    assert placement.objective_of(model, ccfg) == {"objective": "decode",
                                                   "prefill_weight": 1.0, "chunk": 2048}
    assert placement.objective_of(None, ccfg, {"PREFILL_STEP_SIZE": "512"}) == {
        "objective": "prefill", "prefill_weight": 0.25, "chunk": 512}
    monkeypatch.setenv("PREFILL_STEP_SIZE", "1024")
    assert placement.objective_of(ModelClusterCfg(split="always"), ClusterCfg())["chunk"] == 1024
    for bad, why in (({"optimize": "fast"}, "cluster.optimize: expected balanced, decode, "
                      "prefill"),
                     ({"prefill_weight": 2}, "cluster.prefill_weight: expected a number from "
                      "0 to 1"),
                     ({"prefill_weight": True}, "cluster.prefill_weight")):
        with pytest.raises(ConfigError, match=why):
            _parse_cluster(bad)
    with pytest.raises(ConfigError, match="model.cluster.optimize"):
        _normalize_model_cluster({"optimize": "fast"})
