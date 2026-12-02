"""Saved profiles of split models: a file per GGUF that round-trips and
diffs line by line, no profile from a file that is missing, unreadable,
of another version or for another file, the planner's reading of the
Macs it covers, and the times a split's ledgers measure. CPU only: the
Macs listen on loopback and the GGUF is minted for the test."""
from __future__ import annotations

import json
import logging
import os

import pytest

from gmlx.cluster import cli, profile
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.pairing import ClusterHome
from gmlx.cluster.placement import Offer, Profile
from gmlx.config import ClusterCfg, ModelClusterCfg
from gmlx.load.headerscan import scan_gguf
from split_macs import Mac, Spec, drive, pair_both
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

IDENT = "ab" * 32
ALWAYS = Spec(cluster=ModelClusterCfg(split="always"))


def _doc(**nodes) -> dict:
    return {"file": "tiny.gguf", "model_type": "llama", "n_layers": 4, "updated": 1.5,
            "source": "bench", "best": {},
            "nodes": {n: profile.node_entry(**kw) for n, kw in nodes.items()},
            "links": {}}


def test_a_profile_round_trips_and_diffs_line_by_line(tmp_path):
    home = ClusterHome(tmp_path / "c")
    doc = _doc(alpha={"node_id": "n1", "chip": "Apple M5 Max", "decode_layer_s": 2e-3,
                      "prefill_layer_s": 4e-5, "decode_samples": 9, "prefill_samples": 2})
    doc["links"] = {"beta": {"tcp": {"rtt_s": 1e-4, "bytes_per_s": 2e9, "samples": 9}}}
    path = profile.save(home, IDENT, doc)
    assert path == tmp_path / "c" / "profiles" / f"{IDENT}.json"
    text = path.read_text()
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"
    got = profile.load(home, IDENT)
    assert got == {**doc, "version": profile.VERSION, "identity": IDENT}
    # Saved again over itself, it is the same file.
    profile.save(home, IDENT, got)
    assert path.read_text() == text


def test_a_missing_unreadable_or_foreign_profile_is_no_profile(tmp_path, caplog):
    home = ClusterHome(tmp_path / "c")
    assert profile.load(home, IDENT) is None
    assert profile.load(home, None) is None
    assert profile.path_for(home, "../../etc/x") is None
    with pytest.raises(ValueError, match="not a GGUF identity"):
        profile.save(home, "not-hex", _doc())
    path = profile.save(home, IDENT, _doc())
    caplog.set_level(logging.WARNING, logger=profile.__name__)
    for body, why in (("{not json", "cannot be read"),
                      (json.dumps({"version": 99, "identity": IDENT}), "not of version"),
                      (json.dumps({"version": profile.VERSION, "identity": "cd" * 32}),
                       "for another file")):
        caplog.clear()
        path.write_text(body)
        assert profile.load(home, IDENT) is None
        assert profile.load(home, IDENT) is None
        lines = [r.getMessage() for r in caplog.records if r.name == profile.__name__]
        assert len(lines) == 1 and why in lines[0], lines
    # Fields of the wrong kind are dropped, the rest kept.
    raw = _doc(alpha={"decode_layer_s": 2e-3})
    raw["nodes"]["alpha"].update(prefill_layer_s=-1.0, decode_samples="9")
    raw["nodes"]["beta"] = "fast"
    raw["links"] = {"beta": {"tcp": {"rtt_s": float("nan"), "bytes_per_s": 3e9}}}
    path.write_text(json.dumps({**raw, "version": profile.VERSION, "identity": IDENT}))
    got = profile.load(home, IDENT)
    assert got["nodes"] == {"alpha": profile.node_entry(decode_layer_s=2e-3)}
    assert got["links"] == {"beta": {"tcp": {"rtt_s": None, "bytes_per_s": 3e9, "samples": 0}}}


def test_the_planner_reads_the_macs_a_profile_covers():
    doc = _doc(alpha={"node_id": "n1", "decode_layer_s": 4e-3},
               beta={"node_id": "n2", "decode_layer_s": 1e-3},
               gamma={"node_id": "n3"})
    doc["links"] = {"beta": {"tcp": {"rtt_s": 5e-4}}, "alpha": {"tcp": {"rtt_s": 9.0}}}
    me = Offer("alpha", 10, local=True, node_id="n1")
    beta = Offer("beta", 10, node_id="n2")
    assert profile.planner_profile(doc, [me, beta]) == Profile(
        layer_s={"alpha": 4e-3, "beta": 1e-3}, hop_s={"beta": 5e-4})
    # Another Mac under beta's name is not covered; one that names no node
    # id is.
    other = Offer("beta", 10, node_id="n9")
    assert profile.planner_profile(doc, [me, other]) == Profile(layer_s={"alpha": 4e-3})
    assert profile.planner_profile(doc, [me, Offer("beta", 10)]).layer_s["beta"] == 1e-3
    # A Mac with no decode time is not covered either.
    assert "gamma" not in profile.planner_profile(
        doc, [me, Offer("gamma", 10, node_id="n3")]).layer_s
    assert profile.planner_profile(None, [me, beta]) is None
    assert profile.planner_profile(doc, [Offer("alpha", 10, local=True, node_id="n7")]) is None


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("profile") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture
def macs(make_node, gguf):
    """alpha, beta and gamma, each pair of alpha and another paired, each
    with a copy of the file: either peer holds the whole model."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    pair_both(a, b)
    pair_both(a, c)
    folder = os.path.dirname(gguf[0])
    out = [Mac(n, [folder]) for n in (a, b, c)]
    yield out
    for mac in out:
        mac.close()


def _save(macs, gguf, *, gamma_id=None):
    """beta runs a layer a little faster than alpha, gamma four times as
    fast."""
    alpha, beta, gamma = macs
    doc = _doc(alpha={"node_id": alpha.node.home.node_id(), "decode_layer_s": 4e-3},
               beta={"node_id": beta.node.home.node_id(), "decode_layer_s": 3e-3},
               gamma={"node_id": gamma_id or gamma.node.home.node_id(),
                      "decode_layer_s": 1e-3})
    doc["links"] = {"beta": {"tcp": {"rtt_s": 2e-4}}, "gamma": {"tcp": {"rtt_s": 5e-4}}}
    return profile.save(alpha.node.home, gguf[1], doc)


def test_a_split_plans_from_the_saved_profile_of_its_file(macs, gguf):
    alpha = macs[0]
    first = alpha.acquire(gguf[0], ALWAYS)
    plain = first.split.plan
    # Either peer holds the whole model: a thin coordinator, by name.
    assert plain.nodes == ("alpha", "beta") and plain.cuts == (1,)
    assert plain.est_token_s is None
    assert alpha.pool.evict(gguf[0]) and first.gone.wait(60)
    _save(macs, gguf)
    timed = alpha.acquire(gguf[0], ALWAYS).split.plan
    assert timed.nodes == ("alpha", "gamma") and timed.cuts == (1,)
    assert timed.est_token_s == pytest.approx(1 * 4e-3 + 3 * 1e-3 + 5e-4)


def test_a_profile_of_another_mac_under_a_peers_name_is_not_read(macs, gguf):
    _save(macs, gguf, gamma_id="ff" * 16)
    plan = macs[0].acquire(gguf[0], ALWAYS).split.plan
    assert plan.nodes == ("alpha", "beta")
    assert plan.est_token_s == pytest.approx(4e-3 + 3 * 3e-3 + 2e-4)


def test_gmlx_cluster_plan_reads_and_names_the_profile(macs, gguf):
    alpha = macs[0]
    ccfg = ClusterCfg(name="alpha", port=alpha.node.listener.port)
    always = ModelClusterCfg(split="always")
    doc = cli.plan_doc("tiny", gguf[0], always, ccfg, alpha.node.home)
    assert doc["identity"] == gguf[1] and doc["profile"] is None
    assert doc["plan"]["nodes"] == ["alpha", "beta"]
    path = _save(macs, gguf)
    doc = cli.plan_doc("tiny", gguf[0], always, ccfg, alpha.node.home)
    assert doc["profile"] == str(path) and doc["plan"]["nodes"] == ["alpha", "gamma"]
    assert doc["plan"]["est_token_s"] == pytest.approx(4e-3 + 3e-3 + 5e-4)


def test_a_split_measures_each_macs_layer_times_and_its_link(macs, gguf):
    alpha = macs[0]
    entry = alpha.acquire(gguf[0], Spec(cluster=ModelClusterCfg(split="always",
                                                                nodes=("alpha", "beta"),
                                                                cuts=(1,))))
    split = entry.split
    drive(split.owner, split.owner.make_cache())
    got = profile.measure(split)
    assert set(got["nodes"]) == {"alpha", "beta"} and set(got["links"]) == {"beta"}
    (hop,) = split.hops
    # alpha's decode step also reads the head, output.weight, in layer 0's
    # bytes.
    tensors = {t.name: t.nbytes for t in scan_gguf(gguf[0], array_limit=0).tensors}
    head = tensors["output.weight"] / sum(n for k, n in tensors.items()
                                          if k.startswith("blk.0."))
    assert split.head_layers == pytest.approx(head) and head > 0
    for name, pick, layers, extra in (("alpha", "local_us", 1, head),
                                      ("beta", "follower_compute_us", 3, 0)):
        n = got["nodes"][name]
        assert (n["decode_samples"], n["prefill_samples"]) == (2, 1)
        dec = sorted(getattr(s, pick) for s in hop.ledger.stages("decode"))
        assert n["decode_layer_s"] == pytest.approx((dec[0] + dec[1]) / 2 / (layers + extra)
                                                    / 1e6)
        (pre,) = hop.ledger.stages("prefill")
        # The prompt's seven tokens went through each layer.
        assert pre.tokens == 7
        assert n["prefill_layer_s"] == pytest.approx(getattr(pre, pick) / layers / 7 / 1e6)
    link = got["links"]["beta"]["tcp"]
    wires = sorted(s.wire_us for s in hop.ledger.stages("decode"))
    assert link["rtt_s"] == pytest.approx((wires[0] + wires[1]) / 2 / 1e6)
    assert link["samples"] == 2


# Learning from served traffic.

PINNED = Spec(cluster=ModelClusterCfg(split="always", nodes=("alpha", "beta"), cuts=(1,)))


def _close(mac, path, entry) -> None:
    """Evict ``path`` and wait for its split's close, which learns."""
    from gmlx.serve.residency_teardown import wait_split_closes

    assert mac.pool.evict(path) and entry.gone.wait(60)
    assert wait_split_closes(60)


def test_a_split_learns_its_times_when_it_closes_and_the_next_load_plans_from_them(
        macs, gguf):
    alpha, beta, _gamma = macs
    entry = alpha.acquire(gguf[0], PINNED)
    split = entry.split
    drive(split.owner, split.owner.make_cache())
    got = profile.measure(split)
    _close(alpha, gguf[0], entry)
    doc = profile.load(alpha.node.home, gguf[1])
    assert doc["source"] == "served" and doc["file"] == "tiny.gguf" and doc["n_layers"] == 4
    ids = {"alpha": alpha.node.home.node_id(), "beta": beta.node.home.node_id()}
    for name in ("alpha", "beta"):
        assert doc["nodes"][name] == {**got["nodes"][name], "node_id": ids[name],
                                      "chip": "Apple M1"}
    assert doc["links"] == got["links"]
    # The next load reads it: every Mac has a time, gamma's from its chip.
    plan = alpha.acquire(gguf[0], ALWAYS).split.plan
    assert plan.est_token_s is not None


def test_a_split_that_ran_nothing_learns_nothing(macs, gguf):
    alpha = macs[0]
    _close(alpha, gguf[0], alpha.acquire(gguf[0], PINNED))
    assert profile.load(alpha.node.home, gguf[1]) is None


def test_a_profile_that_cannot_be_written_leaves_the_close_as_it_was(macs, gguf,
                                                                    monkeypatch, caplog):
    from split_macs import segments

    alpha, beta, _gamma = macs

    def refuse(*a, **k):
        raise OSError("read-only")
    monkeypatch.setattr(profile, "save", refuse)
    caplog.set_level(logging.WARNING, logger="gmlx.cluster.prepare")
    for _ in range(2):
        entry = alpha.acquire(gguf[0], PINNED)
        drive(entry.split.owner, entry.split.owner.make_cache())
        _close(alpha, gguf[0], entry)
        # The follower freed its layers, as an UNLOAD asks.
        beta.node.settle()
        assert segments(beta) == []
    lines = [r.getMessage() for r in caplog.records if "read-only" in r.getMessage()]
    assert len(lines) == 1 and "tiny.gguf" in lines[0], lines


def test_learning_folds_new_times_into_the_saved_ones():
    keep = 8
    doc = {"nodes": {"alpha": profile.node_entry(node_id="n1", decode_layer_s=4e-3,
                                                 decode_samples=3),
                     "beta": profile.node_entry(node_id="n2", decode_layer_s=9e-3,
                                                decode_samples=5),
                     "gamma": profile.node_entry(node_id="n3", decode_layer_s=1e-3,
                                                 decode_samples=500)},
           "links": {"beta": {"tcp": {"rtt_s": 4e-4, "bytes_per_s": 1e9, "samples": 2}}}}
    got = {"nodes": {"alpha": profile.node_entry(decode_layer_s=1e-3, decode_samples=1,
                                                 prefill_layer_s=2e-5, prefill_samples=2),
                     "beta": profile.node_entry(decode_layer_s=2e-3, decode_samples=4),
                     "gamma": profile.node_entry(decode_layer_s=3e-3, decode_samples=8),
                     "delta": profile.node_entry()},
           "links": {"beta": {"tcp": {"rtt_s": 1e-4, "bytes_per_s": None, "samples": 2}}}}
    ids = {"alpha": "n1", "beta": "n9", "gamma": "n3", "delta": "n4"}
    assert profile.merge(doc, got, ids=ids, chips={"alpha": "Apple M2"}, keep=keep)
    a = doc["nodes"]["alpha"]
    assert a["decode_layer_s"] == pytest.approx((3 * 4e-3 + 1e-3) / 4)
    assert (a["decode_samples"], a["prefill_layer_s"], a["prefill_samples"]) == (4, 2e-5, 2)
    assert (a["node_id"], a["chip"]) == ("n1", "Apple M2")
    # Another Mac under beta's name starts over.
    assert doc["nodes"]["beta"] == profile.node_entry(node_id="n9", decode_layer_s=2e-3,
                                                      decode_samples=4)
    # The saved times weigh at most ``keep`` stages.
    g = doc["nodes"]["gamma"]
    assert g["decode_layer_s"] == pytest.approx((8 * 1e-3 + 8 * 3e-3) / 16)
    assert g["decode_samples"] == keep
    # A Mac with no stage measured is not written.
    assert "delta" not in doc["nodes"]
    assert doc["links"]["beta"]["tcp"] == {"rtt_s": pytest.approx(2.5e-4),
                                           "bytes_per_s": 1e9, "samples": 4}
    assert not profile.merge(doc, {"nodes": {"delta": profile.node_entry()}, "links": {}},
                             ids=ids, chips={}, keep=keep)


def test_a_split_plans_over_the_chips_its_macs_report(macs, gguf):
    """Either peer holds the whole model; gamma reports a faster chip, so
    the thin coordinator's other Mac is gamma, not beta by name."""
    alpha, _beta, gamma = macs
    host = gamma.node.listener
    stock = host.stat_provider

    def faster():
        extra, stats = stock()
        return {**extra, "chip": "Apple M5 Max", "gpu_cores": 40}, stats
    host.stat_provider = faster
    plan = alpha.acquire(gguf[0], ALWAYS).split.plan
    assert plan.nodes == ("alpha", "gamma") and plan.est_token_s is not None
    # `gmlx cluster plan` reads the same chips.
    doc = cli.plan_doc("tiny", gguf[0], ModelClusterCfg(split="always"),
                       ClusterCfg(name="alpha", port=alpha.node.listener.port), alpha.node.home)
    assert doc["plan"]["nodes"] == ["alpha", "gamma"] and doc["profile"] is None
    assert [r["gpu_cores"] for r in doc["peers"]] == [8, 40]


def test_a_models_optimize_setting_chooses_what_its_cuts_favor(macs, gguf, monkeypatch):
    """beta prefills fastest and gamma decodes fastest; either holds the
    whole model, so the setting picks the thin coordinator's other Mac."""
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    alpha, beta, gamma = macs
    doc = _doc(alpha={"node_id": alpha.node.home.node_id(), "decode_layer_s": 4e-3,
                      "prefill_layer_s": 4e-5},
               beta={"node_id": beta.node.home.node_id(), "decode_layer_s": 3e-3,
                     "prefill_layer_s": 1e-5},
               gamma={"node_id": gamma.node.home.node_id(), "decode_layer_s": 1e-3,
                      "prefill_layer_s": 8e-5})
    doc["links"] = {"beta": {"tcp": {"rtt_s": 2e-4}}, "gamma": {"tcp": {"rtt_s": 5e-4}}}
    profile.save(alpha.node.home, gguf[1], doc)
    for optimize, peer in (("decode", "gamma"), ("prefill", "beta")):
        entry = alpha.acquire(gguf[0], Spec(cluster=ModelClusterCfg(split="always",
                                                                    optimize=optimize)))
        plan = entry.split.plan
        assert (plan.nodes, plan.objective) == (("alpha", peer), optimize)
        assert plan.est_prefill_s == pytest.approx(
            2048 * (4e-5 + 3 * doc["nodes"][peer]["prefill_layer_s"])
            + doc["links"][peer]["tcp"]["rtt_s"])
        _close(alpha, gguf[0], entry)
    # The cluster block's setting, in `gmlx cluster plan` too.
    ccfg = ClusterCfg(name="alpha", port=alpha.node.listener.port, optimize="prefill")
    got = cli.plan_doc("tiny", gguf[0], ModelClusterCfg(split="always"), ccfg, alpha.node.home)
    assert got["plan"]["nodes"] == ["alpha", "beta"] and got["plan"]["objective"] == "prefill"
