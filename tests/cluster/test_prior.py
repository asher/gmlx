"""The chip estimates a split plans from before a profile measures its
Macs: each chip's rates, a slower Mac's smaller share, Macs of one chip
planned as before and a binned one taking less, a chip the estimates do
not know, pins and ``never`` over the estimates, a profile's gaps filled
from the chips, and what a decode step reads of a GGUF. CPU only."""
from __future__ import annotations

import subprocess

import pytest

from gmlx.cluster import identity, placement, prior, profile
from gmlx.cluster.contract import ClusterSpec
from gmlx.cluster.placement import LayerCosts, Offer, Pins, plan_split

GB = 10**9


def _costs(n=8) -> LayerCosts:
    return LayerCosts(weights=(GB,) * n, kv=((),) * n, step_bytes=(GB,) * n,
                      step_params=(2 * GB,) * n)


def _spec(n=8) -> ClusterSpec:
    return ClusterSpec(n_layers=n, cuts=tuple(range(1, n)))


def _plan(offers, costs=None, **kw):
    costs = costs or _costs()
    kw.setdefault("profile", profile.planner_profile(None, offers, costs))
    return plan_split(costs, _spec(costs.n_layers), offers, ctx=1, **kw)


def _mac(name, chip, gb=6.5, cores=0, local=False):
    return Offer(name, int(gb * GB), local=local, chip=chip, gpu_cores=cores)


def test_a_chip_names_its_bandwidth_and_gpu_rate():
    m1 = prior.rates("Apple M1")
    assert m1 == prior.Rates(68.25e9, pytest.approx(8 * 0.33e12))
    # The cores a Mac reports are its rate; from M3 on a Max of fewer
    # cores than the full part has less bandwidth, before it the same:
    # the published figure where the table has one, else in proportion.
    assert prior.rates("Apple M3 Pro", 14).ops_per_s == pytest.approx(14 * 0.41e12)
    assert prior.rates("Apple M3 Pro", 14).bytes_per_s == 150e9
    assert prior.rates("Apple M4 Max", 32).bytes_per_s == 410e9
    assert prior.rates("Apple M3 Max", 30).bytes_per_s == 300e9
    assert prior.rates("Apple M5 Max", 32).bytes_per_s == pytest.approx(614e9 * 32 / 40)
    assert prior.rates("Apple M2 Max", 30).bytes_per_s == 400e9
    # From M5 on the GPU cores carry neural accelerators.
    m4, m5 = prior.rates("Apple M4 Pro", 20), prior.rates("Apple M5 Pro", 20)
    assert m5.ops_per_s / m4.ops_per_s == pytest.approx(0.45 * prior.NAX_GAIN / 0.43)
    # A later generation reads as the latest one the table holds.
    assert prior.rates("Apple M7 Ultra") == prior.rates("Apple M5 Ultra")
    for chip in ("Intel(R) Core(TM) i9", "unknown", "", None, "Apple M0"):
        assert prior.rates(chip) is None
    # A layer's decode time is its step bytes over the bandwidth; its
    # prefill time per token two operations per parameter over the GPU.
    got = prior.layer_times([_mac("alpha", "Apple M1", local=True)], _costs())
    assert got == {"alpha": (pytest.approx(GB / 68.25e9),
                             pytest.approx(2 * 2 * GB / (8 * 0.33e12)))}


def test_a_slower_mac_gets_the_smaller_share_before_any_profile():
    # Each Mac holds six of the eight layers: a split of two, cut 2 to 6.
    slow_here = [_mac("alpha", "Apple M1", local=True), _mac("beta", "Apple M5 Max")]
    plain = _plan(slow_here, profile=None)
    assert plain.cuts == (6,) and plain.est_token_s is None
    timed = _plan(slow_here)
    assert timed.cuts == (2,)
    d = prior.layer_times(slow_here, _costs())
    assert timed.est_token_s == pytest.approx(2 * d["alpha"][0] + 6 * d["beta"][0])
    assert any("from the chip estimates" in r for r in timed.reasons)
    # The faster Mac coordinating keeps the most layers, as without them.
    fast_here = [_mac("alpha", "Apple M5 Max", local=True), _mac("beta", "Apple M1")]
    assert _plan(fast_here).cuts == (6,)


def test_a_faster_peer_is_the_thin_coordinators_other_mac():
    # Either peer holds the whole model: by name beta, by chip gamma.
    offers = [_mac("alpha", "Apple M4", local=True), _mac("beta", "Apple M1", gb=9),
              _mac("gamma", "Apple M4 Max", gb=9)]
    assert _plan(offers, profile=None).nodes == ("alpha", "beta")
    assert _plan(offers).nodes == ("alpha", "gamma")


def test_macs_of_one_chip_plan_as_without_estimates():
    same = [_mac("alpha", "Apple M2 Pro", local=True), _mac("beta", "Apple M2 Pro")]
    assert profile.planner_profile(None, same, _costs()) is None
    # A Mac whose count is missing reads as the full part, so it ties with
    # its twin that reports the full part's cores.
    twins = [_mac("alpha", "Apple M3 Max", cores=40, local=True),
             _mac("beta", "Apple M3 Max", cores=0)]
    assert profile.planner_profile(None, twins, _costs()) is None
    assert _plan(twins).cuts == _plan(twins, profile=None).cuts == (6,)


def test_a_binned_mac_of_one_chip_name_gets_the_smaller_share():
    for chip, cores in (("Apple M3 Max", 30), ("Apple M4 Max", 32)):
        binned = [_mac("alpha", chip, cores=cores, local=True), _mac("beta", chip, cores=40)]
        assert _plan(binned, profile=None).cuts == (6,)
        assert _plan(binned).cuts == (2,), chip


def test_a_mac_of_a_chip_the_estimates_do_not_know_leaves_them_out():
    offers = [_mac("alpha", "Apple M1", local=True), _mac("beta", "")]
    assert profile.planner_profile(None, offers, _costs()) is None
    assert _plan(offers).cuts == (6,)


def test_a_split_order_the_profile_does_not_time_leaves_every_order_untimed():
    # No Mac holds the whole model. The profile times alpha and gamma,
    # gamma very slow; nothing times beta, whose chip is unknown.
    offers = [_mac("alpha", "Apple M1", local=True), _mac("beta", ""),
              _mac("gamma", "Apple M1")]
    doc = {"nodes": {"alpha": profile.node_entry(decode_layer_s=4e-3),
                     "gamma": profile.node_entry(decode_layer_s=1.0)}, "links": {}}
    got = profile.planner_profile(doc, offers, _costs())
    assert set(got.layer_s) == {"alpha", "gamma"}
    plain, timed = _plan(offers, profile=None), _plan(offers, profile=got)
    assert (timed.nodes, timed.cuts) == (plain.nodes, plain.cuts) == (("alpha", "beta"), (6,))
    assert timed.est_token_s is None and timed.est_prefill_s is None
    assert any("does not time every Mac" in r for r in timed.reasons), timed.reasons
    # The order taken is one the profile times, yet the times ranked
    # nothing, so the plan shows no estimate.
    doc["nodes"]["beta"] = doc["nodes"].pop("gamma")
    offers = [_mac("alpha", "Apple M1", local=True), _mac("beta", "Apple M1"),
              _mac("gamma", "")]
    timed = _plan(offers, profile=profile.planner_profile(doc, offers, _costs()))
    assert (timed.nodes, timed.cuts) == (("alpha", "beta"), (6,))
    assert timed.est_token_s is None and timed.est_prefill_s is None


def test_pins_and_never_win_over_the_estimates():
    offers = [_mac("alpha", "Apple M1", local=True), _mac("beta", "Apple M5 Max")]
    assert _plan(offers, pins=Pins(cuts=(5,))).cuts == (5,)
    assert _plan(offers, policy="never").kind == "local"
    three = [*offers, _mac("gamma", "Apple M5 Ultra")]
    assert _plan(three, pins=Pins(nodes=("alpha", "beta"))).nodes == ("alpha", "beta")
    assert _plan(three).nodes == ("alpha", "gamma")


def test_a_profile_fills_the_macs_it_does_not_cover_from_their_chips():
    offers = [_mac("alpha", "Apple M1", local=True), _mac("beta", "Apple M1"),
              _mac("gamma", "Apple M5 Max")]
    d = prior.layer_times(offers, _costs())
    doc = {"nodes": {"alpha": profile.node_entry(decode_layer_s=d["alpha"][0] * 2),
                     "beta": profile.node_entry(decode_layer_s=d["beta"][0] * 4)},
           "links": {"beta": {"tcp": {"rtt_s": 3e-4}}}}
    got = profile.planner_profile(doc, offers, _costs())
    # gamma runs as the measured Macs do against their estimates: three
    # times its own, the median of two and four, over the median hop.
    assert got.layer_s["gamma"] == pytest.approx(d["gamma"][0] * 3)
    assert got.hop_s == {"beta": 3e-4, "gamma": 3e-4}
    assert got.source == "profile and the chip estimates"
    # Without the costs, the profile alone, as before.
    assert profile.planner_profile(doc, offers) == placement.Profile(
        layer_s={"alpha": d["alpha"][0] * 2, "beta": d["beta"][0] * 4}, hop_s={"beta": 3e-4})


def test_a_mac_reports_its_gpu_cores_and_a_peer_offer_carries_its_chip(monkeypatch):
    out = subprocess.CompletedProcess([], 0, '  | "gpu-core-count" = 40\n  | "x" = 1\n', "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: out)
    assert identity.read_gpu_cores() == 40

    def broken(*a, **k):
        raise OSError("no ioreg")
    monkeypatch.setattr(subprocess, "run", broken)
    assert identity.read_gpu_cores() == 0
    stat = {"offer_bytes": GB, "chip": "Apple M5 Max", "gpu_cores": 40}
    assert placement.peer_offer("beta", stat) == Offer("beta", GB, chip="Apple M5 Max",
                                                       gpu_cores=40)
    odd = placement.peer_offer("beta", {"offer_bytes": GB, "chip": 5, "gpu_cores": "40"})
    assert (odd.chip, odd.gpu_cores) == ("", 0)


@pytest.fixture
def moe_gguf(tmp_path):
    """Two layers, each an attention projection and eight routed experts,
    and a head tied to the embedding."""
    gguf = pytest.importorskip("gguf")
    import numpy as np

    path = str(tmp_path / "moe.gguf")
    w = gguf.GGUFWriter(path, "qwen3moe")
    for i in range(2):
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((32, 32), np.float32))
        w.add_tensor(f"blk.{i}.ffn_up_exps.weight", np.zeros((8, 16, 32), np.float32))
    w.add_tensor("token_embd.weight", np.zeros((64, 32), np.float32))
    w.add_tensor("output_norm.weight", np.zeros((32,), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_a_decode_step_reads_the_experts_a_token_picks_and_the_head(moe_gguf, monkeypatch):
    monkeypatch.setattr(placement, "_per_layer_kv", lambda cfg, costs, n: (((),) * n, ()))
    spec = ClusterSpec(n_layers=2, cuts=(1,))
    attn, experts, embed = 32 * 32 * 4, 8 * 16 * 32 * 4, 64 * 32 * 4

    def costs(cfg):
        return placement.layer_costs_of(moe_gguf, spec, ctx=8, priced=(cfg, None, None, False))

    # Two of eight experts a token: a quarter of their bytes.
    got = costs({"num_experts_per_tok": 2})
    assert got.weights == (attn + experts,) * 2
    assert got.step_bytes == (attn + experts // 4,) * 2
    assert got.step_params == ((attn + experts // 4) // 4,) * 2
    # The head is tied: a step reads the embedding.
    assert got.head_step_bytes == embed
    assert costs({"text_config": {"num_experts_per_tok": 2}}).step_bytes == got.step_bytes
    # A config that names no top-k reads every expert.
    assert costs({}).step_bytes == got.weights


def test_stat_names_the_gpu_cores_beside_the_chip(nodes):
    a, b = nodes
    link = a.link_to(b)
    try:
        meta = link.stat().meta
    finally:
        link.bye()
    assert (meta["chip"], meta["gpu_cores"]) == ("Apple M1", 8)


# What a chip name, a core count or a failure can do to the estimates.

_REAL_CHIP, _REAL_CORES, _REAL_WARM = identity.chip, identity.gpu_cores, identity.warm


def test_only_a_whole_chip_name_reads_as_a_chip():
    for chip in ("Apple M5 Maxi", "Apple M5 Max (x)", "Apple M" + "9" * 5000, "Apple M123",
                 "Apple M0", "Apple M5  Max", "Intel M5", "", None, 5):
        assert prior.rates(chip) is None, chip
    assert prior.rates(" Apple M5 Max\n") == prior.rates("Apple M5 Max")
    assert prior.rates("Apple M15 Ultra") == prior.rates("Apple M5 Ultra")
    # A core count no Mac has reads as the full part's.
    for cores in (10**400, 10**6, 513, -4, True, "40"):
        assert prior.rates("Apple M5 Max", cores) == prior.rates("Apple M5 Max"), cores


def test_estimates_that_fail_are_left_out_with_one_line(monkeypatch, caplog):
    import logging

    def broken(offers, costs):
        raise OverflowError("int too large to convert to float")
    monkeypatch.setattr(prior, "layer_times", broken)
    caplog.set_level(logging.WARNING, logger=profile.__name__)
    offers = [_mac("alpha", "Apple M1", local=True), _mac("beta", "Apple M5 Max")]
    for _ in range(2):
        assert profile.planner_profile(None, offers, _costs()) is None
        assert _plan(offers).cuts == (6,)
    lines = [r.getMessage() for r in caplog.records if "chip estimates failed" in r.getMessage()]
    assert len(lines) == 1 and "int too large" in lines[0], lines


def test_the_core_count_is_read_at_start_and_a_failed_read_is_not_kept(monkeypatch,
                                                                         make_node):
    import threading

    reads = []
    answers = iter([0, 40])
    monkeypatch.setattr(identity, "read_gpu_cores", lambda: reads.append(1) or next(answers))
    monkeypatch.setattr(identity, "_sysctl", lambda name: "Apple M4 Max")
    monkeypatch.setattr(identity, "_HW", {})
    monkeypatch.setattr(identity, "_WARMED", threading.Event())
    # A read that fails at start is not kept, and the STAT and load paths
    # do not read again.
    _REAL_WARM()
    assert (_REAL_CORES(), _REAL_CHIP(), len(reads)) == (0, "Apple M4 Max", 1)
    # The next start reads it, and from then on it is kept.
    _REAL_WARM()
    assert (_REAL_CORES(), _REAL_CORES(), len(reads)) == (40, 40, 2)
    # A listener's start is that read.
    calls = []
    monkeypatch.setattr(identity, "warm", lambda: calls.append(1))
    make_node("alpha").listen()
    assert calls == [1]


def test_an_ioreg_answer_that_does_not_decode_or_is_absurd_is_no_count(monkeypatch):
    def undecodable(*a, **k):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    monkeypatch.setattr(subprocess, "run", undecodable)
    assert identity.read_gpu_cores() == 0
    assert identity._sysctl("machdep.cpu.brand_string") == ""
    out = subprocess.CompletedProcess([], 0, '  | "gpu-core-count" = 99999\n', "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: out)
    assert identity.read_gpu_cores() == 0
