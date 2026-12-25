"""Placement: which Mac holds which layers. The planner is pure over its
inputs, so most cases use synthetic costs and offers; a tiny GGUF covers
the pricing from a header and `gmlx cluster plan`."""
from __future__ import annotations

import json
import random

import pytest

from gmlx.cluster import cli, placement, segment
from gmlx.cluster.contract import ClusterSpec
from gmlx.cluster.placement import LayerCosts, Offer, Pins, Placement, Plan, Profile, \
    plan_split

GB = 10**9


def _costs(n=60, layer=3 * GB, head=2 * GB, kv_per_token=1000, **kw) -> LayerCosts:
    return LayerCosts(weights=(layer,) * n, kv=(((None, float(kv_per_token)),),) * n,
                      head_bytes=head, **kw)


def _spec(n=60, cuts=None) -> ClusterSpec:
    return ClusterSpec(n_layers=n, cuts=tuple(range(1, n)) if cuts is None else tuple(cuts))


def _plan(offers, costs=None, spec=None, **kw):
    kw.setdefault("ctx", 1000)
    return plan_split(costs or _costs(), spec or _spec(), offers, **kw)


def _me(gb):
    return Offer("alpha", int(gb * GB), local=True)


def _peer(name, gb, **kw):
    return Offer(name, int(gb * GB), **kw)


def _covers(plan, n):
    p = plan.placements
    assert p[0].start == 0 and p[-1].end == n
    assert all(x.end == y.start for x, y in zip(p, p[1:]))
    assert all(x.fits for x in p)


# The preference order.

def test_a_model_that_fits_this_mac_is_not_split():
    plan = _plan([_me(300), _peer("beta", 500)])
    assert plan.kind == "local" and plan.fits and plan.nodes == ("alpha",)
    assert plan.placements[0].need_bytes == 182 * GB + 60 * 1000 * 1000
    assert plan.reasons[0].startswith("fits this Mac at 1000 tokens x 1")
    never = _plan([_me(100), _peer("beta", 500)], policy="never")
    assert never.kind == "local" and not never.fits
    always = _plan([_me(300), _peer("beta", 120)], policy="always")
    assert always.kind == "split" and always.reasons[0].startswith("split: always")


def test_one_mac_that_fits_the_whole_model_gets_a_thin_coordinator():
    plan = _plan([_me(100), _peer("beta", 120), _peer("gamma", 250)])
    assert plan.kind == "split" and plan.thin and plan.nodes == ("alpha", "gamma")
    assert plan.cuts == (1,) and plan.placements[0].weight_bytes == 5 * GB
    assert "gamma fits the whole model: a thin coordinator" in plan.reasons[-1]
    # Two that fit: the name breaks the tie, a profile overrules it.
    both = [_me(100), _peer("delta", 250), _peer("gamma", 250)]
    assert _plan(both).nodes == ("alpha", "delta")
    fast = Profile(layer_s={"alpha": 2e-3, "delta": 3e-3, "gamma": 1e-3})
    assert _plan(both, profile=fast).nodes == ("alpha", "gamma")
    # The coordinator needs room for its first layer and the head.
    assert not _plan([_me(4), _peer("gamma", 250)]).thin


def _most_here(plan, room_gb):
    """As many layers on this Mac as its room holds; one more would not fit."""
    first = plan.cuts[0]
    assert plan.placements[0].fits
    assert (first + 1) * 3 * GB + 2 * GB + (first + 1) * 10**6 > room_gb * GB
    return first


def test_a_faster_coordinator_beats_the_thin_coordinator():
    # gamma holds the whole model, and the profile times this Mac faster:
    # the times decide, not the thin coordinator.
    offers = [_me(100), _peer("gamma", 250)]
    fast_here = Profile(layer_s={"alpha": 1e-3, "gamma": 2e-3}, hop_s={"gamma": 5e-4})
    plan = _plan(offers, profile=fast_here)
    assert plan.kind == "split" and not plan.thin and plan.nodes == ("alpha", "gamma")
    first = _most_here(plan, 100)
    assert first > 1
    thin_s = 1 * 1e-3 + 59 * 2e-3 + 5e-4
    assert plan.est_token_s == pytest.approx(first * 1e-3 + (60 - first) * 2e-3 + 5e-4)
    assert plan.est_token_s < thin_s
    assert not any("thin coordinator" in r for r in plan.reasons)


def test_optimize_prefill_gives_a_faster_coordinator_its_room():
    # Decode favors gamma and prefill favors this Mac.
    offers = [_me(100), _peer("gamma", 250)]
    prof = Profile(layer_s={"alpha": 2e-3, "gamma": 1e-3},
                   prefill_s={"alpha": 1e-5, "gamma": 4e-5}, hop_s={"gamma": 5e-4})
    prefill = _plan(offers, profile=prof, objective="prefill")
    assert prefill.objective == "prefill" and not prefill.thin
    assert _most_here(prefill, 100) > 1
    decode = _plan(offers, profile=prof, objective="decode")
    assert decode.thin and decode.cuts == (1,)


def test_a_faster_peer_still_gets_the_thin_cut_from_the_times():
    offers = [_me(100), _peer("gamma", 250)]
    fast_peer = Profile(layer_s={"alpha": 2e-3, "gamma": 1e-3}, hop_s={"gamma": 5e-4})
    plan = _plan(offers, profile=fast_peer)
    assert plan.thin and plan.nodes == ("alpha", "gamma") and plan.cuts == (1,)
    assert plan.est_token_s == pytest.approx(1 * 2e-3 + 59 * 1e-3 + 5e-4)
    assert any("least estimated token time from the profile, then the most layers" in r
               for r in plan.reasons)
    assert "gamma fits the whole model: a thin coordinator" in plan.reasons[-1]


def test_the_thin_coordinator_breaks_a_tie_of_the_times():
    offers = [_me(100), _peer("gamma", 250)]
    # One chip, no profile: nothing ranks the cuts.
    plain = _plan(offers)
    assert plain.thin and plain.cuts == (1,) and plain.est_token_s is None
    assert "no profile covers these Macs: a thin coordinator" in plain.reasons
    # A profile that times both Macs the same ties every cut.
    same = Profile(layer_s={"alpha": 1e-3, "gamma": 1e-3}, hop_s={"gamma": 5e-4})
    tied = _plan(offers, profile=same)
    assert tied.thin and tied.cuts == (1,)
    assert any("which does not tell them apart: a thin coordinator" in r
               for r in tied.reasons)
    # Pinned nodes keep the tie-break; pinned cuts are never thin.
    assert _plan(offers, pins=Pins(("alpha", "gamma"), ())).thin
    assert not _plan(offers, pins=Pins((), (1,))).thin


def test_a_fast_pair_beats_a_slow_mac_that_holds_the_whole_model():
    # gamma holds the model whole and is slow; beta needs this Mac's help
    # and is as fast as it.
    offers = [_me(100), _peer("beta", 120), _peer("gamma", 250)]
    prof = Profile(layer_s={"alpha": 1e-3, "beta": 1e-3, "gamma": 4e-3},
                   hop_s={"beta": 5e-4, "gamma": 5e-4})
    plan = _plan(offers, profile=prof)
    assert plan.kind == "split" and not plan.thin and plan.nodes == ("alpha", "beta")
    _covers(plan, 60)
    assert plan.est_token_s == pytest.approx(60 * 1e-3 + 5e-4)


@pytest.mark.parametrize("coord, peer", [(100, 220), (220, 100)], ids=["128-256", "256-128"])
def test_unequal_macs_put_the_most_layers_on_the_coordinator(coord, peer):
    costs = _costs(n=80, layer=3 * GB)          # 242 GB: neither Mac holds it whole
    plan = _plan([_me(coord), _peer("studio", peer)], costs=costs, spec=_spec(80))
    assert plan.kind == "split" and not plan.thin and plan.nodes == ("alpha", "studio")
    _covers(plan, 80)
    first = plan.cuts[0]
    # As many layers as fit here; one more would not.
    assert plan.placements[0].need_bytes <= coord * GB
    assert (first + 1) * 3 * GB + 2 * GB + (first + 1) * 10**6 > coord * GB
    assert "the most layers on this Mac" in plan.reasons[-1]


def test_four_macs_when_three_cannot_hold_it():
    costs = _costs(n=100, layer=5 * GB)         # 502 GB
    offers = [_me(110), _peer("d", 140), _peer("b", 140), _peer("c", 140)]
    plan = _plan(offers, costs=costs, spec=_spec(100))
    assert plan.kind == "split" and len(plan.nodes) == 4 and plan.nodes[0] == "alpha"
    _covers(plan, 100)
    assert plan.nodes == ("alpha", "b", "c", "d")
    assert "the fewest Macs that hold it: 4" in plan.reasons
    # A fifth Mac with room for half does not add a hop: three suffice.
    plan = _plan(offers + [_peer("e", 300)], costs=costs, spec=_spec(100))
    assert len(plan.nodes) == 3 and "the fewest Macs that hold it: 3" in plan.reasons


def test_the_cuts_are_legal_ones():
    spec = _spec(60, cuts=range(4, 60, 4))
    plan = _plan([_me(100), _peer("beta", 120)], spec=spec)
    assert set(plan.cuts) <= set(spec.cuts)
    _covers(plan, 60)
    none = _plan([_me(100), _peer("beta", 120)], spec=_spec(60, cuts=()))
    assert none.kind == "local" and "no legal cut" in none.reasons[-1]


def test_nothing_fits_stays_local_and_says_why():
    plan = _plan([_me(50), _peer("beta", 50)])
    assert plan.kind == "local" and not plan.fits
    assert "no split over the paired Macs holds the weights" in plan.reasons[-1]
    assert "GMLX_OVERCOMMIT=1" in plan.reasons[-1]
    assert "alpha 50.0 GB" in plan.reasons[-1] and "beta 50.0 GB" in plan.reasons[-1]
    alone = _plan([_me(50)])
    assert alone.kind == "local" and alone.reasons[-1] == "no paired Mac offers room"


# KV and width.

def test_kv_is_priced_at_the_context_and_width():
    costs = _costs(kv_per_token=2 * 10**6)      # 2 MB per token per layer
    short = _plan([_me(200), _peer("beta", 300)], costs=costs, ctx=100)
    assert short.kind == "local"
    long = _plan([_me(200), _peer("beta", 300)], costs=costs, ctx=1000)
    assert long.kind == "local" and long.fits and long.fit_ctx < 1000
    long_split = _plan([_me(200), _peer("beta", 300)], costs=costs, ctx=1000,
                       policy="always")
    assert long_split.kind == "split"         # 182 GB + 120 GB of KV
    one, three = (_plan([_me(400)], costs=costs, ctx=100, width=w) for w in (1, 3))
    assert three.placements[0].kv_bytes == 3 * one.placements[0].kv_bytes == 36 * GB
    sliding = LayerCosts(weights=(3 * GB,) * 60, kv=(((16, 2e6),),) * 60, head_bytes=2 * GB)
    assert _plan([_me(200)], costs=sliding, ctx=10**6).placements[0].kv_bytes == 60 * 16 * 2 * 10**6


def test_overhead_and_spread_kv_are_charged_to_every_node():
    costs = _costs(overhead_bytes=4 * GB, spread_kv=((None, 6e3),), shared_bytes=GB)
    plan = _plan([_me(100), _peer("beta", 150)], costs=costs)
    for p in plan.placements:
        layers = p.end - p.start
        head = 2 * GB if p.start == 0 else 0
        assert p.weight_bytes == layers * 3 * GB + GB + head
        assert p.kv_bytes == layers * 10**6 + int(6e6 * layers / 60)
        assert p.need_bytes == p.weight_bytes + p.kv_bytes + 4 * GB


def test_a_nemotron_h_plan_charges_each_segment_for_the_cache_layers_it_holds():
    """M*-EM*: the MLP and MoE blocks hold no cache, so the four cache
    entries go to layers 0, 1, 4 and 5, and none is spread by layer share."""
    from tiny_families import CONFIGS

    entries = [(None, 1.0), (None, 2.0), (None, 4.0), (None, 8.0)]
    per, spread = placement._per_layer_kv(dict(CONFIGS["nemotron_h"]), entries, 6)
    assert per == (((None, 1.0),), ((None, 2.0),), (), (), ((None, 4.0),), ((None, 8.0),))
    assert spread == ()
    costs = LayerCosts(weights=(GB,) * 6, kv=per, head_bytes=GB, spread_kv=spread)
    plan = _plan([_me(100), _peer("beta", 100)], costs=costs, spec=_spec(6, (1, 4, 5)),
                 policy="always", pins=Pins(("alpha", "beta"), (4,)))
    assert [p.kv_bytes for p in plan.placements] == [3000, 12000]


@pytest.mark.parametrize("layout", ["pattern", "layer_types"])
def test_a_gemma4_plan_prices_each_layer_at_the_cache_it_makes(layout):
    """Gemma 4's full-attention layers hold wider keys (global_head_dim)
    and no window, and its last two layers read the KV of earlier layers
    and make no cache; the adapter runs those in the last segment. A
    config that lists layer_types and one that gives only the
    sliding_window_pattern they come from price alike: the plan charges
    layers 0 to 3 one entry each, at the window and the bytes per token
    of the cache the model fills for that layer, and none to layers 4
    and 5."""
    from types import SimpleNamespace

    import mlx.core as mx
    from tiny_families import CONFIGS, build

    from gmlx.cache import kv_cache
    from gmlx.cluster import contract
    from gmlx.serve.mem_preflight import _lm_config, config_geometry, kv_layer_costs

    cfg = dict(CONFIGS["gemma4_text"])
    if layout == "layer_types":
        p = cfg["sliding_window_pattern"]
        cfg["layer_types"] = ["full_attention" if (i + 1) % p == 0 else "sliding_attention"
                              for i in range(cfg["num_hidden_layers"])]
    else:
        assert "layer_types" not in cfg
    model = SimpleNamespace(config=cfg)
    costs = kv_layer_costs(model, geometry=config_geometry(_lm_config(model)))
    per, spread = placement._per_layer_kv(cfg, costs, 6)
    assert spread == ()
    assert [len(p) for p in per] == [1, 1, 1, 1, 0, 0]
    ref = build("gemma4_text")
    adapter = contract.adapter_for("gemma4_text")
    trunk = adapter.trunk_of(ref)
    assert [adapter.cache_count(trunk, i, i + 1) for i in range(6)] == [1, 1, 1, 1, 0, 0]
    caches = kv_cache.make_prompt_cache(ref)
    mx.eval(ref(mx.array([[5, 9, 30, 41, 7, 60, 12]]), cache=caches))
    made = []
    for c in caches:
        k, v = c.state[0], c.state[1]
        # (window, bytes per token at fp16, as the pricing counts them)
        made.append((getattr(c, "max_size", None),
                     2 * (k.shape[1] * k.shape[3] + v.shape[1] * v.shape[3])))
    assert made[2] == (None, 2 * made[0][1])
    assert [e for (e,) in per[:4]] == made


# Pins, profiles and determinism.

def test_pins_fix_the_macs_and_the_cuts():
    offers = [_me(100), _peer("beta", 250), _peer("gamma", 250)]
    plan = _plan(offers, pins=Pins(("alpha", "gamma"), (30,)))
    assert plan.nodes == ("alpha", "gamma") and plan.cuts == (30,) and plan.fits
    assert not plan.thin and "nodes pinned: alpha, gamma" in plan.reasons
    by_cut = _plan(offers, pins=Pins((), (20, 40)))
    assert by_cut.cuts == (20, 40) and by_cut.nodes == ("alpha", "beta", "gamma")
    too_big = _plan(offers, pins=Pins(("alpha", "beta"), (50,)))
    assert too_big.kind == "split" and not too_big.fits
    assert "the pinned plan does not fit: alpha needs" in too_big.reasons[-1]
    for pins, why in ((Pins(("beta", "gamma"), ()), "do not include this Mac, alpha"),
                      (Pins(("alpha", "zeta"), ()), "pinned zeta offers no room"),
                      (Pins((), (0,)), "not a legal cut"),
                      (Pins(("alpha", "beta"), (10, 20)), "2 pinned nodes take 1 cuts")):
        refused = _plan(offers, pins=pins)
        assert refused.kind == "local" and why in refused.reasons[-1], why
    reversed_pin = _plan(offers, pins=Pins(("beta", "alpha"), ()))
    assert reversed_pin.kind == "split" and reversed_pin.coordinator_index == 1
    assert reversed_pin.nodes == ("beta", "alpha")


def test_a_profile_puts_more_layers_on_the_faster_mac():
    costs = _costs(n=80)
    offers = [_me(150), _peer("studio", 200)]
    plain = _plan(offers, costs=costs, spec=_spec(80))
    fast = Profile(layer_s={"alpha": 4e-3, "studio": 1e-3}, hop_s={"studio": 5e-4})
    timed = _plan(offers, costs=costs, spec=_spec(80), profile=fast)
    assert timed.cuts[0] < plain.cuts[0]
    _covers(timed, 80)
    # Every layer the studio can hold goes there.
    studio = timed.placements[1]
    assert studio.need_bytes + 3 * GB + 10**6 > studio.room_bytes
    layers_here = timed.cuts[0]
    assert timed.est_token_s == pytest.approx(layers_here * 4e-3 + (80 - layers_here) * 1e-3 + 5e-4)
    assert any("least estimated token time" in r for r in timed.reasons)
    # A profile that misses a Mac ranks as no profile.
    partial = Profile(layer_s={"alpha": 4e-3})
    assert _plan(offers, costs=costs, spec=_spec(80), profile=partial).cuts == plain.cuts


def test_the_same_inputs_give_the_same_plan():
    costs = _costs(n=100, layer=5 * GB)
    offers = [_me(110), _peer("d", 140), _peer("b", 140), _peer("c", 140), _peer("e", 90)]
    want = _plan(offers, costs=costs, spec=_spec(100))
    rng = random.Random(3)
    for _ in range(5):
        shuffled = offers[:]
        rng.shuffle(shuffled)
        assert _plan(shuffled, costs=costs, spec=_spec(100)) == want


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="exactly one offer"):
        _plan([_peer("beta", 100)])
    with pytest.raises(ValueError, match="same name"):
        _plan([_me(10), _peer("alpha", 100)])
    with pytest.raises(ValueError, match="not one of"):
        _plan([_me(10)], policy="sometimes")
    with pytest.raises(ValueError, match="costs for 60 layers"):
        _plan([_me(10)], spec=_spec(61))


def test_a_peer_offer_is_quoted_or_estimated_from_its_ram():
    assert placement.peer_offer("beta", {"offer_bytes": 5 * GB, "ram": 128 << 30}) == \
        Offer("beta", 5 * GB)
    est = placement.peer_offer("beta", {"offer_bytes": None, "ram": 128 << 30})
    assert est.estimated and 0 < est.room_bytes < 128 << 30
    assert placement.peer_offer("beta", {"offer_bytes": None, "ram": None}) is None
    plan = _plan([_me(100), Offer("beta", 250 * GB, estimated=True)])
    assert "beta's room is estimated from its RAM" in " ".join(plan.reasons)
    assert plan.placements[1].estimated


@pytest.mark.parametrize("stat", [
    {"offer_bytes": "64GB"}, {"offer_bytes": [1]}, {"offer_bytes": True},
    {"offer_bytes": -5}, {"offer_bytes": 10**400}, {"offer_bytes": float("nan")},
    {"ram": "abc"}, {"ram": {"gb": 64}}, {"ram": 10**400},
])
def test_a_peer_offer_that_is_not_a_byte_count_is_refused(stat):
    """A peer's room or RAM the planner cannot price raises ValueError,
    which leaves that Mac out, never a TypeError or OverflowError."""
    with pytest.raises(ValueError, match="is not a byte count"):
        placement.peer_offer("beta", stat)


def test_the_pruned_search_plans_as_every_order_would():
    """Over random Macs, cuts, pins and profiles, the pruned search gives
    the plan a walk of every order of every subset of the Macs gives."""
    import itertools

    rng = random.Random(11)
    every = lambda pr, me, peers, r, *a, coord_idx=0, **kw: (  # noqa: E731
        (*p[:coord_idx], me, *p[coord_idx:]) for p in itertools.permutations(peers, r))
    pruned = placement._orders
    for _ in range(150):
        n = rng.randint(4, 24)
        cuts = tuple(sorted(rng.sample(range(1, n), rng.randint(1, min(n - 1, 7)))))
        costs = LayerCosts(weights=tuple(rng.randint(1, 5) * GB for _ in range(n)),
                           kv=(((None, float(rng.randint(0, 3000))),),) * n,
                           head_bytes=rng.randint(0, 3) * GB,
                           shared_bytes=rng.randint(0, 2) * GB,
                           overhead_bytes=rng.randint(0, 2) * GB, spread_kv=((None, 77.0),))
        total = sum(costs.weights)
        peers = [_peer(f"p{i}", rng.choice([total / 6, total / 4, total / 3, total / 2,
                                            total]) / GB)
                 for i in range(rng.randint(1, 5))]
        me = _me(rng.choice([total / 5, total / 3, total / 2]) / GB)
        names = ["alpha"] + [p.name for p in peers]
        prof = (Profile(layer_s={x: rng.choice([1e-3, 2e-3]) for x in names},
                        hop_s={x: rng.choice([1e-4, 2e-4]) for x in names[1:]})
                if rng.random() < 0.5 else None)
        pins = Pins((), cuts[:rng.randint(1, min(len(cuts), 3))]) if rng.random() < 0.2 \
            else None
        kw = dict(ctx=rng.choice([100, 1000]), policy=rng.choice(["auto", "always"]),
                  profile=prof, pins=pins, objective="decode")
        spec = ClusterSpec(n_layers=n, cuts=cuts)
        got = plan_split(costs, spec, [me, *peers], **kw)
        placement._orders = every
        try:
            assert got == plan_split(costs, spec, [me, *peers], **kw)
        finally:
            placement._orders = pruned


def test_many_paired_macs_plan_in_a_bounded_search(monkeypatch):
    """Twelve Macs of one room are one Mac to the search; twelve of
    distinct rooms that no small split holds stop at the search's limit,
    and the plan says so."""
    calls = [0]
    real = placement._best_cuts

    def counted(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(placement, "_best_cuts", counted)
    costs = _costs(n=60, layer=GB, head=GB)
    same = [_me(5), *(_peer(f"p{i:02d}", 7) for i in range(12))]
    plan = _plan(same, costs=costs)
    assert plan.kind == "split" and plan.fits and calls[0] < 50
    assert plan.nodes == ("alpha", *(f"p{i:02d}" for i in range(len(plan.nodes) - 1)))
    calls[0] = 0
    monkeypatch.setattr(placement, "MAX_ORDERS", 300)
    distinct = [_me(5), *(_peer(f"p{i:02d}", 3 + i) for i in range(12))]
    plan = _plan(distinct, costs=costs)
    # Each order is searched timed, then untimed as no profile covers it.
    assert plan.kind == "split" and plan.fits and calls[0] <= 2 * 300
    assert "the search stopped at 300 orders of the paired Macs" in " ".join(plan.reasons)
    none_holds = [_me(5), *(_peer(f"p{i:02d}", 2 + i / 10) for i in range(12))]
    calls[0] = 0
    plan = _plan(none_holds, costs=costs)
    assert plan.kind == "local" and calls[0] == 0


def _counted_fits(monkeypatch):
    calls = [0]
    real = placement._Pricer.fits

    def counted(self, *a):
        calls[0] += 1
        return real(self, *a)

    monkeypatch.setattr(placement._Pricer, "fits", counted)
    return calls


def test_a_split_that_needs_every_mac_of_distinct_rooms_plans_in_a_bounded_search(
        monkeypatch):
    """Each Mac holds one legal range and the model needs all eleven: a
    split over fewer is ruled out from the ranges the Macs hold, not by
    walking every order of them."""
    calls = _counted_fits(monkeypatch)
    n = 10
    costs = LayerCosts(weights=(GB,) * (2 * n + 2), kv=(((None, 0.0),),) * (2 * n + 2),
                       head_bytes=0)
    spec = ClusterSpec(n_layers=2 * n + 2, cuts=tuple(range(2, 2 * n + 2, 2)))
    peers = [_peer(f"p{i:02d}", 2.1 + i * 1.65 / (n - 1)) for i in range(n)]
    monkeypatch.setattr(placement, "MAX_ORDERS", 20)
    plan = plan_split(costs, spec, [_me(2.5), *peers], ctx=10)
    assert plan.kind == "split" and plan.fits and len(plan.nodes) == n + 1
    assert calls[0] < 20000


def test_a_search_that_finds_no_order_stops_at_its_step_limit(monkeypatch):
    """Ten light ranges any Mac holds, then one heavy range for each of
    ten Macs that hold one at most: no order of fewer Macs than all holds
    it, the ranges each Mac holds do not show that, and the walk stops
    at its step limit for each count of Macs, saying so. Without the Mac
    that makes all of them hold it, the stopped search says it found
    nothing, not that the plan is the best of those."""
    calls = _counted_fits(monkeypatch)
    n = 10
    w = (GB,) * 2 + (GB // 20,) * 20 + (GB,) * (2 * n)
    costs = LayerCosts(weights=w, kv=(((None, 0.0),),) * len(w), head_bytes=0)
    spec = ClusterSpec(n_layers=len(w), cuts=tuple(range(2, len(w), 2)))
    peers = [_peer(f"p{i:02d}", 2.1 + i * 0.8 / (n - 1)) for i in range(n)]
    monkeypatch.setattr(placement, "MAX_ORDERS", 20)
    monkeypatch.setattr(placement, "MAX_STEPS", 300)
    plan = plan_split(costs, spec, [_me(2.5), *peers], ctx=10)
    said = " ".join(plan.reasons)
    assert "and at 300 partial orders for a split over" in said
    assert "the plan is the best of those" in said
    assert calls[0] < 60000
    plan = plan_split(costs, spec, [_me(2.5), *peers[1:]], ctx=10)
    said = " ".join(plan.reasons)
    assert plan.kind == "local" and not plan.fits
    assert "300 partial orders for a split over 9, 10 Macs: none of those holds it" in said
    assert "best of those" not in said


def test_pinned_cuts_over_many_macs_of_distinct_rooms_find_the_one_order_that_fits():
    """Cuts pinned and the Macs not, over fourteen paired Macs of distinct
    rooms: the walk gives each Mac only its pinned range, so orders the
    pins refuse never use up the search, and the one order that fits is
    found."""
    n = 60
    costs = LayerCosts(weights=(GB,) * n, kv=(((None, 0.0),),) * n, head_bytes=0)
    spec = ClusterSpec(n_layers=n, cuts=tuple(range(1, n)))
    big = [_peer("r1", 30), _peer("r2", 29), _peer("r3", 28), _peer("r4", 10.5)]
    small = [_peer(f"s{i:02d}", 8 + i * 0.19) for i in range(10)]
    for policy in ("auto", "always"):
        plan = plan_split(costs, spec, [_me(5.5), *big, *small], ctx=10, policy=policy,
                          pins=Pins((), (5, 15, 27, 41)))
        assert plan.kind == "split" and plan.fits
        assert plan.nodes == ("alpha", "r4", "r1", "r2", "r3")
        assert "search stopped" not in " ".join(plan.reasons)


def test_pinned_cuts_are_never_said_to_be_chosen_from_the_profile():
    offers = [_me(150), _peer("beta", 250), _peer("gamma", 250)]
    fast = Profile(layer_s={"alpha": 2e-3, "beta": 3e-3, "gamma": 1e-3},
                   hop_s={"beta": 1e-4, "gamma": 1e-4})
    both = _plan(offers, pins=Pins(("alpha", "beta"), (40,)), profile=fast)
    assert both.cuts == (40,) and both.fits and both.est_token_s is not None
    said = " ".join(both.reasons)
    assert "cuts pinned: 40" in said and "chosen" not in said and "fewest Macs" not in said
    assert "does not time" not in said
    cuts_only = _plan(offers, pins=Pins((), (40,)), profile=fast)
    assert cuts_only.nodes == ("gamma", "alpha") and cuts_only.coordinator_index == 1
    said = " ".join(cuts_only.reasons)
    assert "the Macs chosen for the least estimated token time from the profile" in said
    assert "cuts chosen" not in said and "fewest Macs" not in said


def test_a_split_always_has_this_mac_at_layer_0_and_another_mac():
    here = Placement("alpha", 0, 60, 1, 1, 2, 10)
    there = Placement("beta", 30, 60, 1, 1, 2, 10)
    Plan("split", (Placement("alpha", 0, 30, 1, 1, 2, 10), there), 1000, 1, True)
    for placements in ((here,), (there, here)):
        with pytest.raises(ValueError, match="layers from 0 on at least two Macs"):
            Plan("split", placements, 1000, 1, True)
    assert Plan("local", (here,), 1000, 1, True).nodes == ("alpha",)


def test_one_pinned_node_is_refused():
    with pytest.raises(ValueError, match="only alpha"):
        _plan([_me(10), _peer("beta", 500)], pins=Pins(("alpha",)))
    with pytest.raises(ValueError, match="only alpha"):
        _plan([_me(10)], pins=Pins(("alpha",)), policy="never")


# From a GGUF.

@pytest.fixture(scope="module")
def llama(tmp_path_factory):
    from test_loader_api import _mint_tiny_llama

    path = str(tmp_path_factory.mktemp("plan") / "llama.gguf")
    _mint_tiny_llama(path, untied=True, layers=4)
    return path


@pytest.fixture(scope="module")
def llama_mtp(tmp_path_factory):
    """Four trunk layers and one MTP block, ``blk.4``, past them."""
    from test_loader_api import _mint_tiny_llama

    path = str(tmp_path_factory.mktemp("plan") / "llama-mtp.gguf")
    _mint_tiny_llama(path, untied=True, layers=5, nextn=1)
    return path


def test_each_mac_is_priced_for_what_it_loads_and_an_mtp_block_for_none(llama_mtp):
    """A segment reads no block past the trunk, so a split model runs
    without its MTP head, and no Mac pays for it."""
    from gmlx.load.headerscan import scan_gguf

    _model_type, spec = placement.model_spec(llama_mtp)
    assert spec.n_layers == 4
    costs = placement.layer_costs_of(llama_mtp, spec, ctx=64)
    tensors = scan_gguf(llama_mtp, array_limit=0).tensors
    mtp = {t.name for t in tensors if segment.block_of(t.name) == 4}
    assert mtp
    pr = placement._Pricer(costs, 64, 1, None)
    for cuts in ((2,), (1, 3)):
        for seg in segment.split(spec, cuts):
            reads = sum(t.nbytes for t in tensors if seg.holds(t.name))
            assert pr.weights(seg.start, seg.end, seg.on_coordinator) == reads
            assert mtp <= set(segment.wire_skip([llama_mtp], seg))


def test_a_gguf_is_priced_from_its_header(llama):
    from gmlx.load.headerscan import scan_gguf

    model_type, spec = placement.model_spec(llama)
    assert model_type == "llama" and spec.n_layers == 4 and spec.cuts == (1, 2, 3)
    costs = placement.layer_costs_of(llama, spec, ctx=64)
    tensors = scan_gguf(llama, array_limit=0).tensors
    assert sum(costs.weights) + costs.head_bytes + costs.shared_bytes == \
        sum(t.nbytes for t in tensors)
    for i in range(4):
        assert costs.weights[i] == sum(t.nbytes for t in tensors if segment.block_of(t.name) == i)
    assert all(len(kv) == 1 for kv in costs.kv) and costs.spread_kv == ()

    plan, facts = placement.plan_for(llama, [_me(100)], ctx=64)
    assert plan.kind == "local" and plan.fits and facts["cuts"] == [1, 2, 3]
    need = plan.placements[0].need_bytes
    tight = Offer("alpha", need - 1, local=True)
    # Weights alone still fit alpha, so auto keeps it local and reports fit_ctx;
    # policy="always" splits it.
    kept, _ = placement.plan_for(llama, [tight, _peer("beta", 100)], ctx=64)
    assert kept.kind == "local" and kept.fits
    split_plan, _ = placement.plan_for(llama, [tight, _peer("beta", 100)], ctx=64,
                                       policy="always")
    assert split_plan.kind == "split" and split_plan.nodes == ("alpha", "beta")


LAYER, EDGE, TABLE = 32 * 32 * 4, 8 * 32 * 4, 256 * 32


@pytest.fixture
def engram_gguf(tmp_path):
    """A Hy4-flash header: four layers, the embedding and head, and an
    engram table."""
    gguf = pytest.importorskip("gguf")
    import numpy as np

    path = str(tmp_path / "engram.gguf")
    w = gguf.GGUFWriter(path, "hy_v4_flash")
    for i in range(4):
        w.add_tensor(f"blk.{i}.ffn_up.weight", np.zeros((32, 32), np.float32))
    w.add_tensor("token_embd.weight", np.zeros((8, 32), np.float32))
    w.add_tensor("output.weight", np.zeros((8, 32), np.float32))
    w.add_tensor("per_layer_token_embd.weight", np.zeros((256, 32), np.int8),
                 raw_dtype=gguf.GGMLQuantizationType.I8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_an_engram_table_a_segment_reads_from_the_file_is_held_by_no_mac(engram_gguf,
                                                                        monkeypatch):
    """A load reads its engram table from the file when the rest of what it
    holds is under its stream budget. The planner prices each range as such
    a load (a range that fits its Mac is under that budget), and a
    segment's load and its Mac's LOAD gate apply the rule to the segment,
    not to the whole file."""
    import gmlx.device as device
    import gmlx.stream.table_stream as ts
    from gmlx.load import wire
    from gmlx.stream.table_pread import deferred_tables

    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(placement, "_per_layer_kv", lambda cfg, costs, n: (((),) * n, ()))
    spec = _spec(4, (2, 3))

    def priced():
        return placement.layer_costs_of(engram_gguf, spec, ctx=64,
                                        priced=({}, None, None, False))

    costs = priced()
    assert (costs.weights, costs.head_bytes, costs.shared_bytes) == ((LAYER,) * 4, 2 * EDGE, 0)
    pr = placement._Pricer(costs, 64, 1, None)
    assert (pr.weights(0, 2, True), pr.weights(2, 4, False)) == (2 * LAYER + 2 * EDGE, 2 * LAYER)

    follower = segment.Segment.of(spec, 2, 4)
    skip = segment.wire_skip([engram_gguf], follower)
    # The follower's rest fits the budget, the whole file's does not.
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: 2 * LAYER)
    assert deferred_tables([engram_gguf], "hy_v4_flash") == {}
    assert wire._deferred_table_names([engram_gguf], "hy_v4_flash", skip) == \
        ["per_layer_token_embd.weight"]
    assert segment.held_bytes([engram_gguf], follower) == 2 * LAYER
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: 2 * LAYER - 1)
    assert wire._deferred_table_names([engram_gguf], "hy_v4_flash", skip) == []
    assert segment.held_bytes([engram_gguf], follower) == 2 * LAYER + TABLE
    # GMLX_STREAM_PLE=0 keeps the table resident, on every Mac.
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    assert priced().shared_bytes == TABLE


def test_an_f8_engram_table_a_whole_load_holds_is_read_from_the_file_by_a_segment(
        tmp_path, monkeypatch):
    """A whole Hy4-flash load that fits holds its F8_E4M3 engram table as
    its bytes. A segment's load reads it from the file, even one cleared
    to hold tables, and the planner prices it held by no Mac."""
    import gmlx.device as device
    import gmlx.stream.table_stream as ts
    from gmlx.stream.table_pread import deferred_tables, load_table_sources, ram_tables
    from helpers import mint_type43_gguf

    name, rows, dims, layer = "per_layer_token_embd.weight", 64, 96, 4 * 42
    path = str(tmp_path / "hy.gguf")
    mint_type43_gguf(path, [*[(f"blk.{i}.ffn_up.weight", (1024,), "STQ1_0", None)
                              for i in range(4)],
                            (name, (dims, rows), "F8_E4M3", None)], arch="hy_v4_flash")
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: 1 << 40)
    monkeypatch.setattr(placement, "_per_layer_kv", lambda cfg, costs, n: (((),) * n, ()))
    spec = _spec(4, (2, 3))
    kw = dict(budget=1 << 40, latched=False)
    assert (deferred_tables([path], "hy_v4_flash", **kw),
            list(ram_tables([path], "hy_v4_flash", **kw))) == ({}, [name])

    follower = segment.Segment.of(spec, 2, 4)
    assert list(deferred_tables([path], "hy_v4_flash", holds=follower.holds, **kw)) == [name]
    assert ram_tables([path], "hy_v4_flash", holds=follower.holds, **kw) == {}
    src = load_table_sources([path], "hy_v4_flash", hold=True, holds=follower.holds)
    assert list(src) == [name] and not src[name].in_ram
    assert segment.held_bytes([path], follower) == 2 * layer
    costs = placement.layer_costs_of(path, spec, ctx=64, priced=({}, None, None, False))
    assert (costs.weights, costs.shared_bytes) == ((layer,) * 4, 0)
    # A model set to keep its tables in memory holds it on every Mac: the
    # follower that LOAD tells so prices it as the planner does.
    memory = {"GMLX_STREAM_PLE": "memory"}
    assert placement.layer_costs_of(path, spec, ctx=64, env=memory,
                                    priced=({}, None, None, False)).shared_bytes == rows * dims
    assert segment.held_bytes([path], follower, env=memory) == 2 * layer + rows * dims
    assert segment.held_bytes([path], follower) == 2 * layer


def test_a_model_type_that_is_not_split_plans_local(llama, monkeypatch):
    import gmlx.cluster.contract as contract

    monkeypatch.setattr(contract, "registered", lambda: {})
    plan, facts = placement.plan_for(llama, [_me(0.000001), _peer("beta", 100)], ctx=64)
    assert plan.kind == "local" and not plan.fits and facts["cuts"] == []
    assert plan.reasons == ("llama is not split: no cluster adapter for this model type",)


# gmlx cluster plan.

@pytest.fixture
def paired(tmp_path, monkeypatch):
    """This Mac is alpha, with beta paired; beta answers STAT with a room."""
    from gmlx.cluster import identity, pairing

    home = pairing.ClusterHome(tmp_path / "cluster")
    monkeypatch.setattr(pairing, "default_home", lambda: home.path)
    monkeypatch.setattr(identity, "default_name", lambda: "alpha")
    home.add_peer(pairing.PeerRecord(node_id="n-beta", name="beta", key="00",
                                     host="127.0.0.1", port=1))
    rooms = {"beta": 100 * GB}

    def peer_state(peer, home, ccfg, mine):
        up = peer.name in rooms
        return {"name": peer.name, "node_id": peer.node_id, "host": peer.host,
                "port": peer.port, "up": up, "detail": "" if up else "refused",
                "offer_bytes": rooms.get(peer.name), "ram": 128 << 30}

    monkeypatch.setattr(cli, "_peer_state", peer_state)
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text(json.dumps({"cluster": {"name": "alpha"}}))
    return str(cfg), rooms


def test_cluster_plan_prints_the_split_and_why(llama, paired, monkeypatch, capsys):
    cfg, _rooms = paired
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 1)
    assert cli.cmd_cluster(["plan", llama, "--ctx", "64", "--json", "--config", cfg]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["model_type"] == "llama" and doc["n_layers"] == 4 and doc["policy"] == "auto"
    assert doc["plan"]["kind"] == "local" and not doc["plan"]["fits"]
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 10**9)
    assert cli.cmd_cluster(["plan", llama, "--ctx", "64", "--nodes", "alpha,beta",
                            "--cuts", "2", "--config", cfg]) == 0
    out = capsys.readouterr().out
    assert "plan at 64 tokens x 1: split over 2 Macs" in out
    assert out.count("\n  alpha ") == 1 and "layers 0-1" in out and "layers 2-3" in out
    assert "  - split: always splits it" in out and "  - cuts pinned: 2" in out


def test_cluster_plan_prices_the_configs_prefill_step(llama, paired, monkeypatch, capsys,
                                                     tmp_path):
    # As a server's start does: the config's step over the process's.
    cfg, _rooms = paired
    monkeypatch.setenv("PREFILL_STEP_SIZE", "1024")
    stepped = tmp_path / "stepped.yaml"
    stepped.write_text(json.dumps({"cluster": {"name": "alpha"},
                                   "server": {"prefill_step_size": 4096}}))
    for path, chunk in ((stepped, 4096), (cfg, 1024)):
        assert cli.cmd_cluster(["plan", llama, "--json", "--config", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["plan"]["chunk"] == chunk


def test_cluster_plan_leaves_out_a_mac_that_is_down(llama, paired, monkeypatch, capsys):
    cfg, rooms = paired
    rooms.clear()
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 1)
    assert cli.cmd_cluster(["plan", llama, "--json", "--config", cfg]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["skipped"] == ["beta is left out: down (refused)"]
    assert doc["plan"]["reasons"][-1] == "no paired Mac offers room"


def test_cluster_plan_leaves_out_a_mac_whose_stat_it_cannot_price(llama, paired, monkeypatch,
                                                                  capsys):
    cfg, rooms = paired
    rooms["beta"] = 10**400
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 1)
    assert cli.cmd_cluster(["plan", llama, "--json", "--config", cfg]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["skipped"] == ["beta is left out: its STAT reply: its offer_bytes is not a "
                              "byte count"]


def test_cluster_plan_prices_a_model_in_its_env_window(llama, paired, monkeypatch, capsys,
                                                       tmp_path):
    """As the server's split prices it: the model's load keys and tables
    key, not the process's environment."""
    cfg, _rooms = paired
    monkeypatch.setenv("MAX_KV_SIZE", "")
    named = tmp_path / "named.yaml"
    named.write_text(json.dumps({"cluster": {"name": "alpha"},
                                 "models": {"tiny": {"path": llama, "tables": "memory",
                                                     "overrides": {
                                                         "load": {"max_kv_size": 64}}}}}))
    seen: list = []
    real = placement.price_for

    def price_for(*a, **k):
        seen.append(k.get("env"))
        return real(*a, **k)

    monkeypatch.setattr(placement, "price_for", price_for)
    assert cli.cmd_cluster(["plan", "tiny", "--json", "--config", str(named)]) == 0
    capsys.readouterr()
    env = seen[-1]
    assert env["MAX_KV_SIZE"] == "64" and env["GMLX_STREAM_PLE"] == "memory"
    assert env["APC_DISK_PATH"] == ""
    assert cli.cmd_cluster(["plan", llama, "--json", "--config", cfg]) == 0
    bare_env = seen[-1]
    assert bare_env["APC_DISK_PATH"] == "" and bare_env["KV_BITS"] == ""
    assert bare_env["MAX_KV_SIZE"] == "" and "GMLX_STREAM_PLE" not in bare_env


@pytest.mark.parametrize("argv, err", [
    (["--cuts", "3,2"], "must be positive and rise"),
    (["--nodes", "alpha,Beta"], "is not a node name"),
    (["--nodes", "beta,gamma"], "must be among the pinned nodes"),
    (["--nodes", "alpha,zeta"], "zeta is not a paired Mac"),
    (["--nodes", "alpha,beta", "--cuts", "1,2"], "2 nodes take 1 cut"),
    (["--nodes", "alpha"], "at least one paired Mac, got only alpha; name two or more"),
    (["--nodes", "alpha", "--cuts", "2"], "at least one paired Mac"),
])
def test_cluster_plan_refuses_bad_flags(llama, paired, capsys, argv, err):
    cfg, _rooms = paired
    assert cli.cmd_cluster(["plan", llama, *argv, "--config", cfg]) == 2
    assert err in capsys.readouterr().err


def test_cluster_plan_names_a_model_it_cannot_find(paired, capsys):
    cfg, _rooms = paired
    assert cli.cmd_cluster(["plan", "nothing-here", "--config", cfg]) == 1
    assert "neither a GGUF nor a model of the config" in capsys.readouterr().err


# M19: Validate ctx >= 1 in plan_split / layer_costs_of / price_for / _cmd_plan,
# reject duplicate pins.nodes, and fall back to text_config.num_hidden_layers
# on ClusterRefusal in price_for.

def test_placement_rejects_non_positive_ctx_duplicate_pins_and_reads_nested_layers(
        monkeypatch, tmp_path, capsys):
    from gmlx.cluster.errors import ClusterRefusal
    from gmlx.serve import capacity

    with pytest.raises(ValueError, match="ctx must be >= 1"):
        _plan([_me(100), _peer("beta", 200)], ctx=0)
    with pytest.raises(ValueError, match="ctx must be >= 1"):
        _plan([_me(100), _peer("beta", 200)], ctx=-512)
    with pytest.raises(ValueError, match="ctx must be >= 1"):
        placement.layer_costs_of("/fake.gguf", _spec(4), ctx=0)
    with pytest.raises(ValueError, match="ctx must be >= 1"):
        placement.price_for("/fake.gguf", ctx=0)

    # Duplicate pins.nodes refused as local plan rather than double-spending peer room.
    dup = _plan([_me(100), _peer("beta", 120)], policy="always",
                pins=Pins(nodes=("alpha", "beta", "beta")))
    assert dup.kind == "local" and any("more than once" in r for r in dup.reasons)

    # Nested text_config.num_hidden_layers fallback on ClusterRefusal.
    nested_cfg = {"model_type": "gemma3n", "text_config": {"num_hidden_layers": 6}}
    monkeypatch.setattr(capacity, "boot_costs",
                        lambda p, env=None: (nested_cfg, (), 4, True))
    monkeypatch.setattr(placement, "model_spec",
                        lambda p, cfg: (_ for _ in ()).throw(ClusterRefusal("unsupported")))
    monkeypatch.setattr(placement, "layer_costs_of",
                        lambda p, spec, **kw: _costs(spec.n_layers))
    priced = placement.price_for("/nested.gguf", ctx=512)
    assert priced.refusal == "unsupported" and priced.spec.n_layers == 6

    # _cmd_plan rejects --ctx 0 and --width 0 with exit code 2.
    assert cli.cmd_cluster(["plan", "/fake.gguf", "--ctx", "0"]) == 2
    assert "--ctx" in capsys.readouterr().err
    assert cli.cmd_cluster(["plan", "/fake.gguf", "--width", "0"]) == 2
    assert "--width" in capsys.readouterr().err


def test_transient_overhead_scales_with_rows_handles_list_heads_and_peer_nax(monkeypatch):
    """capacity._transient_bytes scales dense fallback by rows, boot_costs
    reads list num_attention_heads, and placement prices non-NAX peers at
    unfused head_dim=256 rather than coordinator NAX."""
    from gmlx.gen import prefill_decay as pd
    from gmlx.serve import capacity

    # 1. Dense unfused fallback scales with rows when requested by placement.
    t1 = capacity._transient_bytes(8, 1024, decl=None, kv_fp16=True, rows=1,
                                   scale_dense_rows=True)
    t4 = capacity._transient_bytes(8, 1024, decl=None, kv_fp16=True, rows=4,
                                   scale_dense_rows=True)
    assert t4 == pytest.approx(4 * t1)

    # 2. NAX and non-NAX peers at head_dim=256 price symmetrically in both
    # directions (M5 coordinator pricing M4 peer, and M4 coordinator pricing M5 peer).
    decl256 = pd.TransientDeclaration(head_dim=256)
    monkeypatch.setattr(pd, "_mlx_version", lambda: (0, 32, 5))
    monkeypatch.setattr(pd, "_nax_available", lambda: True)
    fused_256 = capacity._transient_bytes(16, 4096, decl=decl256, kv_fp16=True, rows=1, nax=True)
    unfused_256 = capacity._transient_bytes(16, 4096, decl=decl256, kv_fp16=True, rows=1, nax=False)
    assert unfused_256 > fused_256
    monkeypatch.setattr(pd, "_nax_available", lambda: False)
    fused_from_m4 = capacity._transient_bytes(
        16, 4096, decl=decl256, kv_fp16=True, rows=1, nax=True
    )
    unfused_from_m4 = capacity._transient_bytes(
        16, 4096, decl=decl256, kv_fp16=True, rows=1, nax=False
    )
    assert fused_from_m4 == pytest.approx(fused_256)
    assert unfused_from_m4 == pytest.approx(unfused_256)
    assert placement._chip_nax("Apple M5 Max") is True
    assert placement._chip_nax("Apple M4 Ultra") is False
    assert placement._chip_nax("") is None

    # 3. boot_costs preserves list num_attention_heads via max().
    list_cfg = {
        "model_type": "llama",
        "num_hidden_layers": 2,
        "num_attention_heads": [8, 16],
        "num_key_value_heads": 4,
        "head_dim": 64,
        "hidden_size": 1024,
    }
    monkeypatch.setattr("gmlx.commands.tool_preflight._shards", lambda p: [p])
    monkeypatch.setattr("gmlx.commands.tool_preflight._synth_config", lambda p: list_cfg)
    priced = capacity.boot_costs("/list_heads.gguf")
    assert priced is not None and priced[2] == 16


def test_plan_split_orders_respect_per_peer_overhead_and_prefill_only_profile():
    """_orders must key equivalence, peer filtering, and branch pruning on
    each peer's overhead_for(offer), and prefill-only profiles must stay
    uncontaminated by uncalibrated decode estimates and drive objective='prefill'."""
    from gmlx.cluster import profile as prof_mod
    from gmlx.cluster.segment import ClusterSpec

    gb = 1 << 30
    spec = ClusterSpec(4, (1, 2, 3))
    # 4 layers x 5 GB, legal cuts (1, 2, 3), coordinator overhead = 15 GB.
    # Peer a_m4 has equal room (25 GB) to b_m5 but higher overhead (15 GB vs 2 GB).
    # Without per-peer overhead in _orders, a_m4 (sorting first by name) would
    # collapse b_m5 into the same group and cause plan_split to fail.
    overheads = {"alpha": 15 * gb, "a_m4": 15 * gb, "b_m5": 2 * gb, "mini": 2 * gb}
    costs = placement.LayerCosts(
        weights=(5 * gb,) * 4,
        kv=((),) * 4,
        head_bytes=0,
        shared_bytes=0,
        extra_bytes=0,
        overhead_bytes=15 * gb,
        overhead_for=lambda o: overheads[o.name],
    )
    offers_het = [
        placement.Offer("alpha", 25 * gb, local=True, chip="Apple M4 Max"),
        placement.Offer("a_m4", 25 * gb, chip="Apple M4 Max"),
        placement.Offer("b_m5", 25 * gb, chip="Apple M5 Max"),
    ]
    # Weights alone fit alpha (20 GB <= 25 GB), so auto keeps it local;
    # policy="always" tests peer ordering with per-peer overhead.
    plan_het = placement.plan_split(costs, spec, offers_het, ctx=1024, width=1,
                                    policy="always")
    assert plan_het.kind == "split"
    assert plan_het.nodes == ("alpha", "b_m5")

    # Smaller-RAM peer whose overhead_for(mini) < coordinator overhead_bytes:
    # mini has 18 GB room and 2 GB overhead -> fits 2 layers (10 GB + 2 GB <= 18 GB),
    # whereas scalar coordinator overhead (15 GB) would falsely filter mini out
    # (18 GB < 5 GB + 15 GB).
    offers_small = [
        placement.Offer("alpha", 26 * gb, local=True, chip="Apple M5 Max"),
        placement.Offer("mini", 18 * gb, chip="Apple M5"),
    ]
    plan_small = placement.plan_split(costs, spec, offers_small, ctx=1024, width=1,
                                      policy="always")
    assert plan_small.kind == "split"
    assert plan_small.nodes == ("alpha", "mini")

    # Prefill-only profile: planner_profile(..., costs=costs) must NOT inject
    # uncalibrated decode layer_s, and plan_split(..., objective='prefill') must
    # honor prefill_s (placing 3 layers on the 10x faster b_m5).
    prefill_doc = {
        "nodes": {
            "alpha": prof_mod.node_entry(prefill_layer_s=1e-2, prefill_fixed_s=0.0,
                                         prefill_samples=4),
            "b_m5": prof_mod.node_entry(prefill_layer_s=1e-3, prefill_fixed_s=0.0,
                                        prefill_samples=4),
        },
        "links": {"b_m5": {"tcp": {"rtt_s": 1e-4, "bytes_per_s": 10e9, "samples": 4}}},
    }
    offers_pref = [
        placement.Offer("alpha", 40 * gb, local=True, chip="Apple M4 Max", gpu_cores=40),
        placement.Offer("b_m5", 40 * gb, chip="Apple M5 Max", gpu_cores=40),
    ]
    p_with_costs = prof_mod.planner_profile(prefill_doc, offers_pref, costs=costs)
    assert p_with_costs is not None
    assert p_with_costs.layer_s == {}
    assert set(p_with_costs.prefill_s) == {"alpha", "b_m5"}
    plan_pref = placement.plan_split(
        costs, spec, offers_pref, ctx=1024, width=1, policy="always",
        profile=p_with_costs, objective="prefill",
    )
    assert plan_pref.kind == "split"
    assert plan_pref.cuts == (1,)


def test_node_overhead_uses_peer_ram_working_set_cap(monkeypatch):
    """_node_overhead derives peer_cap from Offer.ram_bytes working set rather
    than remaining room_bytes, so busy large-RAM peers are not underpriced."""
    from types import SimpleNamespace

    from gmlx.serve import capacity

    seen_caps: list = []

    def spy_transient(heads, depth, *, decl=None, kv_fp16=False, rows=1,
                      cap=None, nax=None, scale_dense_rows=False,
                      hold_at_cap=True):
        seen_caps.append(cap)
        return 1024.0

    monkeypatch.setattr(capacity, "_transient_bytes", spy_transient)
    monkeypatch.setattr("gmlx.load.headerscan.scan_gguf", lambda _p, array_limit=0: SimpleNamespace(
        kv={"general.architecture": "llama"},
        tensors=[SimpleNamespace(name="blk.0.attn_q.weight", nbytes=1024,
                                 shape=(8, 8))],
    ))
    monkeypatch.setattr("gmlx.commands.tool_preflight._shards", lambda p: [p])
    monkeypatch.setattr("gmlx.stream.table_pread.deferred_tables", lambda *a, **k: {})
    spec = ClusterSpec(n_layers=1, cuts=())
    priced = ({"model_type": "llama", "num_hidden_layers": 1,
               "num_attention_heads": 8}, [(None, 1024.0)], 8, True)
    costs = placement.layer_costs_of("/m.gguf", spec, ctx=4096, width=1, priced=priced)
    assert costs.overhead_for is not None
    # Busy 128 GiB peer offering only 20 GiB remaining room:
    offer = placement.peer_offer("studio", {"offer_bytes": 20 << 30,
                                            "ram": 128 << 30,
                                            "chip": "Apple M4 Max"})
    assert offer is not None and offer.ram_bytes == (128 << 30)
    seen_caps.clear()
    costs.overhead_for(offer)
    from gmlx.memory.ceiling import working_set_for_ram
    want_cap = max(2e9, 0.05 * working_set_for_ram(float(128 << 30)))
    assert seen_caps == [pytest.approx(want_cap)]
