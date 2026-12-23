"""What a split's times choose its cuts for: the least decode token time,
the least prefill chunk time, or their weighted sum; a profile without
prefill times planning for decode; a Mac without neural accelerators
taking less of the prefill; a prefill chunk priced from a fixed part and
a part per token, fit over the stages a split measured; the settings
that choose, and the chunk a plan outside the server reads from the
config. CPU only."""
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


def _split_of_stages(cut: int, stages):
    """A split of the eight layers over alpha and beta at ``cut`` whose
    hop recorded ``stages``: ``(phase, tokens, alpha's and beta's seconds
    per layer)``."""
    from types import SimpleNamespace

    from gmlx.cluster import ledger as L

    led = L.HopLedger("beta", cut, 8)
    for phase, tokens, a, b in stages:
        led.record(phase, L.Stage(local_us=a * cut * 1e6, serialize_us=0, rtt_us=0,
                                  follower_queue_us=0, follower_compute_us=b * (8 - cut) * 1e6,
                                  wire_us=0, deserialize_us=0, bytes_out=0, bytes_in=0,
                                  tokens=tokens))
    hop = SimpleNamespace(ledger=led, peer="beta", start=cut, end=8)
    return SimpleNamespace(
        hops=[hop],
        plan=SimpleNamespace(nodes=("alpha", "beta"),
                             coordinator=SimpleNamespace(node="alpha", start=0, end=cut)),
        head_layers=0.0,
    )


# A prefill stage costs alpha far more than beta whatever its tokens, and
# far less per token: per 2048-token chunk alpha is the faster.
FIXED = {"alpha": 2e-3, "beta": 1e-5}
PER = {"alpha": 1e-6, "beta": 3e-6}


def _prefill_stages(tokens, slow: float = 1.0):
    return [("prefill", t, slow * (FIXED["alpha"] + PER["alpha"] * t),
             slow * (FIXED["beta"] + PER["beta"] * t)) for t in tokens]


# A split's first prefill runs cold, and no profile reads it.
COLD = _prefill_stages((2048,), slow=50.0)


def test_a_prefill_chunk_is_priced_from_a_line_fit_over_short_and_long_stages():
    # Mostly short prompts: per token alone, alpha's fixed cost would read
    # as the slower prefill.
    stages = COLD + [("decode", 1, 2e-3, 2e-3)] * 3 + _prefill_stages(
        (16, 24, 32, 32, 48, 64, 64, 2048))
    got = profile.measure(_split_of_stages(4, stages))
    for name in ("alpha", "beta"):
        n = got["nodes"][name]
        assert n["prefill_fixed_s"] == pytest.approx(FIXED[name])
        assert n["prefill_layer_s"] == pytest.approx(PER[name])
        assert (n["prefill_samples"], n["prefill_median_tokens"]) == (8, 40)
        assert n["prefill_median_s"] == pytest.approx(FIXED[name] + PER[name] * 40)
    doc = {"nodes": {}, "links": {}}
    assert profile.merge(doc, got, ids={}, chips={}, keep=64)
    measured = profile.planner_profile(doc, OFFERS, COSTS, 2048)
    true = Profile(layer_s={"alpha": 2e-3, "beta": 2e-3}, prefill_s=PER, prefill_fixed_s=FIXED)
    plan = _plan(measured, objective="prefill")
    assert plan.cuts == _plan(true, objective="prefill").cuts == (6,)
    chunk = {n: FIXED[n] + 2048 * PER[n] for n in FIXED}
    assert plan.est_prefill_s == pytest.approx(6 * chunk["alpha"] + 2 * chunk["beta"])
    # Too narrow a token range reads the median stage rate, and so do two
    # stages.
    narrow = profile.measure(_split_of_stages(4, COLD + _prefill_stages((32, 48, 64, 100))))
    a = narrow["nodes"]["alpha"]
    assert a["prefill_fixed_s"] is None
    assert a["prefill_layer_s"] == pytest.approx(
        PER["alpha"] + FIXED["alpha"] * (1 / 48 + 1 / 64) / 2)
    two = [(x, FIXED["alpha"] + PER["alpha"] * x) for x in (64, 2048)]
    assert profile.prefill_fit(two) == (None, pytest.approx(
        PER["alpha"] + FIXED["alpha"] * (1 / 64 + 1 / 2048) / 2))
    # So does a line with a term below 0.
    for line in ((-1e-4, 1e-6), (1e-3, -1e-7)):
        pts = [(x, line[0] + line[1] * x) for x in (200, 400, 800, 1600)]
        assert profile.prefill_fit(pts) == (None, pytest.approx(
            line[1] + line[0] * (1 / 400 + 1 / 800) / 2))


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("slow", ["shortest", "longest"])
@pytest.mark.parametrize("factor", [2, 5, 20])
def test_one_slow_stage_of_a_few_moves_the_chunk_price_no_further_than_the_others(
        n, slow, factor):
    """Three to five stages, the shortest or the longest ``factor`` times
    slower: the price of a 2048-token chunk stays within the other stages'
    rates, and five stages read the line."""
    fixed, per = 5e-5, 1e-6
    xs = {3: (250, 900, 2048), 4: (250, 700, 1200, 2048),
          5: (250, 700, 900, 1500, 2048)}[n]
    # Three stages already read the line.
    assert profile.prefill_fit((x, fixed + per * x) for x in xs) == (
        pytest.approx(fixed), pytest.approx(per))
    at = 0 if slow == "shortest" else n - 1
    ys = [(fixed + per * x) * (factor if i == at else 1) for i, x in enumerate(xs)]
    f, p = profile.prefill_fit(zip(xs, ys))
    got, true = (f or 0.0) + p * 2048, fixed + per * 2048
    most = max(y / x for i, (x, y) in enumerate(zip(xs, ys)) if i != at) * 2048
    assert 0.9 * true <= got <= most, (got / true, most / true)
    if n == 5:
        assert got == pytest.approx(true)


def test_a_node_row_counts_the_stages_its_prefill_fit_read():
    """More stages than the fit reads: the row counts the last FIT_MOST,
    so folding it weighs the fit by them."""
    many = profile.FIT_MOST + 44
    stages = COLD + _prefill_stages([256, 512, 1024, 2048] * (many // 4))
    got = profile.measure(_split_of_stages(4, stages))
    assert got["nodes"]["alpha"]["prefill_samples"] == profile.FIT_MOST
    doc = {"nodes": {"alpha": profile.node_entry(decode_layer_s=2e-3, prefill_layer_s=PER[
        "alpha"] * 3, prefill_fixed_s=0.0, prefill_samples=profile.FIT_MOST)}, "links": {}}
    assert profile.merge(doc, got, ids={}, chips={}, keep=4 * profile.FIT_MOST)
    a = doc["nodes"]["alpha"]
    assert a["prefill_samples"] == 2 * profile.FIT_MOST
    assert a["prefill_layer_s"] == pytest.approx(2 * PER["alpha"])


@pytest.mark.parametrize("factor", [2, 5, 20])
def test_one_slow_stage_in_ten_moves_the_chunk_price_under_ten_percent(factor):
    """A chat session's prefills, a long first prompt then shorter turns,
    and a bench's four lengths three times: one stage, first or in the
    middle, runs ``factor`` times slower."""
    true = FIXED["alpha"] + PER["alpha"] * 2048
    for xs in ([1800, 2048, 2048, 1500, 400, 900, 2048, 250, 700, 1200],
               [256, 512, 1024, 2048] * 3):
        for slow in (0, len(xs) // 2):
            ys = [FIXED["alpha"] + PER["alpha"] * x for x in xs]
            ys[slow] *= factor
            fixed, per = profile.prefill_fit(zip(xs, ys))
            assert abs((fixed + per * 2048) / true - 1) < 0.10, (xs[slow], factor)
    # The cold first stage of a split and one slow stage after it.
    stages = COLD + _prefill_stages((1800, 2048, 2048, 1500)) + _prefill_stages(
        (400,), slow=factor) + _prefill_stages((900, 2048, 250, 700, 1200))
    a = profile.measure(_split_of_stages(4, stages))["nodes"]["alpha"]
    assert abs((a["prefill_fixed_s"] + a["prefill_layer_s"] * 2048) / true - 1) < 0.10


def test_a_profile_saved_without_the_fixed_part_loads_and_plans(tmp_path):
    from gmlx.cluster.pairing import ClusterHome

    home, ident = ClusterHome(tmp_path / "c"), "ab" * 32
    old = {name: {"node_id": None, "chip": None, "decode_layer_s": TIMED.layer_s[name],
                  "prefill_layer_s": TIMED.prefill_s[name], "decode_samples": 3,
                  "prefill_samples": 3} for name in ("alpha", "beta")}
    profile.save(home, ident, {"file": "tiny.gguf", "model_type": "llama", "n_layers": 8,
                               "updated": 1.5, "source": "served", "best": {}, "nodes": old,
                               "links": {}})
    doc = profile.load(home, ident)
    assert doc["nodes"]["alpha"]["prefill_fixed_s"] is None
    got = profile.planner_profile(doc, OFFERS, COSTS, 2048)
    assert got.prefill_fixed_s == {"alpha": 0.0, "beta": 0.0}
    plan = _plan(got, objective="prefill")
    assert plan.cuts == (2,)
    assert plan.est_prefill_s == pytest.approx(2048 * (2 * 4e-5 + 6 * 1e-5))
    # A calibrated 2-param fit replaces an unfitted (prefill_fixed_s=None) fallback
    # instead of diluting it at fixed=0.0.
    new = {"nodes": {"alpha": profile.node_entry(prefill_layer_s=4e-5, prefill_fixed_s=1e-3,
                                                 prefill_samples=1)}, "links": {}}
    assert profile.merge(doc, new, ids={}, chips={}, keep=64)
    assert doc["nodes"]["alpha"]["prefill_fixed_s"] == pytest.approx(1e-3)
    assert doc["nodes"]["alpha"]["prefill_samples"] == 1


def test_the_chip_estimates_scale_by_a_measured_chunk_with_its_fixed_part():
    offers = [Offer("alpha", int(6.5 * GB), local=True, chip="Apple M4 Max"),
              Offer("beta", int(6.5 * GB), chip="Apple M5 Pro")]
    est = prior.layer_times(offers, COSTS)
    doc = {"nodes": {"alpha": profile.node_entry(decode_layer_s=2e-3,
                                                 prefill_layer_s=est["alpha"][1],
                                                 prefill_fixed_s=512 * est["alpha"][1])},
           "links": {}}
    # A 512-token chunk of alpha takes twice its estimate, a 2048-token
    # one a quarter more; beta is filled at the same ratio.
    for chunk, ratio in ((512, 2.0), (2048, 1.25)):
        got = profile.planner_profile(doc, offers, COSTS, chunk)
        assert got.prefill_s["beta"] == pytest.approx(ratio * est["beta"][1])
        assert got.prefill_fixed_s == {"alpha": 512 * est["alpha"][1]}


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
    # A step of digits int() does not read is passed over as any malformed one.
    for odd in ("\u00b2", "\u0661\u0662"):
        assert placement.objective_of(None, ccfg, {"PREFILL_STEP_SIZE": odd})["chunk"] == 1024
    for bad, why in (({"optimize": "fast"}, "cluster.optimize: expected balanced, decode, "
                      "prefill"),
                     ({"prefill_weight": 2}, "cluster.prefill_weight: expected a number from "
                      "0 to 1"),
                     ({"prefill_weight": True}, "cluster.prefill_weight")):
        with pytest.raises(ConfigError, match=why):
            _parse_cluster(bad)
    with pytest.raises(ConfigError, match="model.cluster.optimize"):
        _normalize_model_cluster({"optimize": "fast"})


# M15: Unfitted short-span fallback (prefill_fixed_s is None) must not dilute
# a calibrated 2-param (prefill_fixed_s, prefill_layer_s) line in merge().

def test_merge_preserves_calibrated_prefill_line_against_unfitted_short_span():
    doc = {
        "nodes": {
            "alpha": profile.node_entry(
                decode_layer_s=2e-3, decode_samples=4,
                prefill_fixed_s=1e-3, prefill_layer_s=1e-5, prefill_samples=4,
            ),
        },
        "links": {},
    }
    unfitted = {
        "nodes": {
            "alpha": profile.node_entry(
                decode_layer_s=2e-3, decode_samples=4,
                prefill_fixed_s=None, prefill_layer_s=8e-5, prefill_samples=20,
            ),
        },
        "links": {},
    }
    assert profile.merge(doc, unfitted, ids={}, chips={}, keep=64)
    a = doc["nodes"]["alpha"]
    assert a["prefill_fixed_s"] == pytest.approx(1e-3)
    assert a["prefill_layer_s"] == pytest.approx(1e-5)
    assert a["prefill_samples"] == 4

    # Reverse order: an unfitted short-span profile followed by a calibrated
    # 2-param fit must replace the fallback instead of folding it at fixed=0.0.
    rev = {
        "nodes": {
            "alpha": profile.node_entry(
                decode_layer_s=2e-3, decode_samples=4,
                prefill_fixed_s=None, prefill_layer_s=8e-5, prefill_samples=20,
            ),
        },
        "links": {},
    }
    calibrated = {
        "nodes": {
            "alpha": profile.node_entry(
                decode_layer_s=2e-3, decode_samples=4,
                prefill_fixed_s=1e-3, prefill_layer_s=1e-5, prefill_samples=4,
            ),
        },
        "links": {},
    }
    assert profile.merge(rev, calibrated, ids={}, chips={}, keep=64)
    ar = rev["nodes"]["alpha"]
    assert ar["prefill_fixed_s"] == pytest.approx(1e-3)
    assert ar["prefill_layer_s"] == pytest.approx(1e-5)
    assert ar["prefill_samples"] == 4
