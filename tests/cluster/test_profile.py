"""Saved profiles of split models: a file per GGUF that round-trips and
diffs line by line, no profile from a file that is missing, unreadable,
of another version or for another file, the planner's reading of the
Macs it covers, and the times a split's ledgers measure. CPU only: the
Macs listen on loopback and the GGUF is minted for the test."""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import statistics

import pytest

from gmlx import config as gcfg
from gmlx.cluster import cli, profile, transport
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
                      (json.dumps({"version": True, "identity": IDENT}), "not of version"),
                      (json.dumps({"version": 1.0, "identity": IDENT}), "not of version"),
                      (json.dumps({"version": profile.VERSION, "identity": "cd" * 32}),
                       "for another file"),
                      # Past the JSON reader's depth.
                      ("[" * 200000 + "]" * 200000, "cannot be read")):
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
    doc = cli.plan_doc("tiny", gguf[0], ALWAYS, ccfg, alpha.node.home)
    assert doc["identity"] == gguf[1] and doc["profile"] is None
    assert doc["plan"]["nodes"] == ["alpha", "beta"]
    path = _save(macs, gguf)
    doc = cli.plan_doc("tiny", gguf[0], ALWAYS, ccfg, alpha.node.home)
    assert doc["profile"] == str(path) and doc["plan"]["nodes"] == ["alpha", "gamma"]
    assert doc["plan"]["est_token_s"] == pytest.approx(4e-3 + 3e-3 + 5e-4)


def test_a_split_measures_each_macs_layer_times_and_its_link(macs, gguf):
    alpha = macs[0]
    entry = alpha.acquire(gguf[0], Spec(cluster=ModelClusterCfg(split="always",
                                                                nodes=("alpha", "beta"),
                                                                cuts=(1,))))
    split = entry.split
    for _ in range(2):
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
        # The split's first prefill stage runs cold and is left out.
        assert (n["decode_samples"], n["prefill_samples"]) == (4, 1)
        dec = [getattr(s, pick) for s in hop.ledger.stages("decode")]
        assert n["decode_layer_s"] == pytest.approx(statistics.median(dec) / (layers + extra)
                                                    / 1e6)
        _cold, pre = hop.ledger.stages("prefill")
        # The prompt's seven tokens went through each layer.
        assert pre.tokens == 7
        assert n["prefill_layer_s"] == pytest.approx(getattr(pre, pick) / layers / 7 / 1e6)
    link = got["links"]["beta"]["tcp"]
    wires = [s.wire_us for s in hop.ledger.stages("decode")]
    assert link["rtt_s"] == pytest.approx(statistics.median(wires) / 1e6)
    assert link["samples"] == 4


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
        measured = {k: v for k, v in got["nodes"][name].items()
                    if k not in ("prefill_median_tokens", "prefill_median_s")}
        assert doc["nodes"][name] == {**measured, "node_id": ids[name], "chip": "Apple M1"}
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
           "links": {"beta": {"tcp": {"rtt_s": 4e-4, "bytes_per_s": 1e9, "samples": 2}},
                     "gamma": {"tcp": {"rtt_s": 4e-4, "bytes_per_s": 1e9, "samples": 2}}}}
    got = {"nodes": {"alpha": profile.node_entry(decode_layer_s=1e-3, decode_samples=1,
                                                 prefill_layer_s=2e-5, prefill_samples=2),
                     "beta": profile.node_entry(decode_layer_s=2e-3, decode_samples=4),
                     "gamma": profile.node_entry(decode_layer_s=3e-3, decode_samples=8),
                     "delta": profile.node_entry()},
           "links": {"beta": {"tcp": {"rtt_s": 1e-4, "bytes_per_s": None, "samples": 2}},
                     "gamma": {"tcp": {"rtt_s": 1e-4, "bytes_per_s": None, "samples": 2}}}}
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
    assert doc["links"]["gamma"]["tcp"] == {"rtt_s": pytest.approx(2.5e-4),
                                            "bytes_per_s": 1e9, "samples": 4}
    # beta's link was another Mac's: it starts over too.
    assert doc["links"]["beta"]["tcp"] == {"rtt_s": 1e-4, "bytes_per_s": None, "samples": 2}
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
    doc = cli.plan_doc("tiny", gguf[0], ALWAYS,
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
    got = cli.plan_doc("tiny", gguf[0], ALWAYS, ccfg, alpha.node.home)
    assert got["plan"]["nodes"] == ["alpha", "beta"] and got["plan"]["objective"] == "prefill"


def test_a_make_and_the_plan_command_price_the_profile_at_the_plans_chunk(macs, gguf,
                                                                          monkeypatch):
    import functools

    alpha = macs[0]
    seen = []
    real = profile.planner_profile

    @functools.wraps(real)
    def spy(doc, offers, costs=None, chunk=None, **kw):
        seen.append(chunk)
        return real(doc, offers, costs, chunk, **kw)

    monkeypatch.setattr(profile, "planner_profile", spy)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "512")
    entry = alpha.acquire(gguf[0], ALWAYS)
    assert entry.split.plan.chunk == 512 and seen and set(seen) == {512}
    _close(alpha, gguf[0], entry)
    got = cli.plan_doc("tiny", gguf[0], ALWAYS,
                       ClusterCfg(name="alpha", port=alpha.node.listener.port), alpha.node.home,
                       step=4096)
    assert got["plan"]["chunk"] == 4096 and seen[-1] == 4096


# What no profile may do: fail a load, or rank Macs it does not time.

def test_an_unreadable_profiles_folder_is_no_profile_said_once(tmp_path, caplog, macs, gguf):
    home = ClusterHome(tmp_path / "c")
    profile.save(home, IDENT, _doc())
    caplog.set_level(logging.WARNING, logger=profile.__name__)
    folder = tmp_path / "c" / "profiles"
    os.chmod(folder, 0)
    try:
        assert profile.load(home, IDENT) is None
        assert profile.load(home, "cd" * 32) is None
    finally:
        os.chmod(folder, 0o755)
    lines = [r.getMessage() for r in caplog.records if r.name == profile.__name__]
    assert len(lines) == 1 and "cannot be read" in lines[0], lines
    # A load plans as without it.
    alpha = macs[0]
    profile.save(alpha.node.home, gguf[1], _doc())
    mine = alpha.node.home.path / "profiles"
    os.chmod(mine, 0)
    try:
        plan = alpha.acquire(gguf[0], ALWAYS).split.plan
    finally:
        os.chmod(mine, 0o755)
    assert plan.nodes == ("alpha", "beta")


def test_a_time_past_any_mac_is_dropped_and_never_fails_a_load(macs, gguf, tmp_path):
    alpha, beta, _gamma = macs
    home = ClusterHome(tmp_path / "c")
    doc = _doc(alpha={"decode_layer_s": 61.0, "prefill_layer_s": 1e300},
               beta={"decode_layer_s": 2e-3})
    doc["links"] = {"beta": {"tcp": {"rtt_s": 1e300, "bytes_per_s": 1e14}}}
    profile.save(home, IDENT, doc)
    got = profile.load(home, IDENT)
    assert got["nodes"]["alpha"] == profile.node_entry()
    assert got["nodes"]["beta"]["decode_layer_s"] == 2e-3
    assert got["links"]["beta"]["tcp"] == {"rtt_s": None, "bytes_per_s": None, "samples": 0}
    # An integer of any length, past what a float holds.
    huge = "1" + "0" * 400
    profile.save(home, IDENT, _doc(alpha={"decode_layer_s": 2e-3, "prefill_layer_s": 7}))
    path = profile.path_for(home, IDENT)
    path.write_text(path.read_text().replace('"prefill_layer_s": 7', f'"prefill_layer_s": {huge}'))
    got = profile.load(home, IDENT)["nodes"]["alpha"]
    assert (got["decode_layer_s"], got["prefill_layer_s"]) == (2e-3, None)
    doc = _doc(alpha={"node_id": alpha.node.home.node_id(), "decode_layer_s": 4e-3},
               beta={"node_id": beta.node.home.node_id(), "decode_layer_s": 1e300})
    profile.save(alpha.node.home, gguf[1], doc)
    assert alpha.acquire(gguf[0], ALWAYS).split.plan.kind == "split"


def test_a_profile_that_times_some_macs_plans_as_without_one(macs, gguf):
    """The profile covers alpha and gamma and says gamma is very slow;
    beta, which fits as well, has no time, so no order is ranked by
    times."""
    alpha, beta, gamma = macs
    first = alpha.acquire(gguf[0], ALWAYS)
    plain = first.split.plan
    assert alpha.pool.evict(gguf[0]) and first.gone.wait(60)
    doc = _doc(alpha={"node_id": alpha.node.home.node_id(), "decode_layer_s": 4e-3},
               gamma={"node_id": gamma.node.home.node_id(), "decode_layer_s": 1.0})
    path = profile.save(alpha.node.home, gguf[1], doc)
    # beta reports no chip, so no estimate fills its time.
    host = beta.node.listener
    stock = host.stat_provider
    host.stat_provider = lambda: ({**stock()[0], "chip": ""}, stock()[1])
    timed = alpha.acquire(gguf[0], ALWAYS).split.plan
    assert (timed.nodes, timed.cuts) == (plain.nodes, plain.cuts) == (("alpha", "beta"), (1,))
    assert timed.est_token_s is None
    assert any("does not time every Mac" in r for r in timed.reasons), timed.reasons
    doc = cli.plan_doc("tiny", gguf[0], ALWAYS,
                       ClusterCfg(name="alpha", port=alpha.node.listener.port), alpha.node.home)
    assert doc["profile"] == str(path)
    assert doc["profile_unused"] == "it does not time every Mac a split here could use"


def test_the_plan_says_when_a_saved_profile_is_not_used(macs, gguf, capsys):
    alpha = macs[0]
    ccfg = ClusterCfg(name="alpha", port=alpha.node.listener.port)
    path = _save(macs, gguf, gamma_id="ff" * 16)
    doc = cli.plan_doc("tiny", gguf[0], ALWAYS, ccfg,
                       alpha.node.home)
    assert doc["profile_unused"] is None and doc["plan"]["est_token_s"] is not None
    # Every node id another's: the profile times none of these Macs.
    profile.save(alpha.node.home, gguf[1], _doc(alpha={"node_id": "ee" * 16,
                                                       "decode_layer_s": 4e-3}))
    doc = cli.plan_doc("tiny", gguf[0], ALWAYS, ccfg,
                       alpha.node.home)
    assert doc["profile"] == str(path)
    assert doc["profile_unused"] == "it times none of these Macs by their node ids"
    cli._print_plan(doc)
    assert f"profile {path} (not used: it times none" in capsys.readouterr().out
    _save(macs, gguf)
    doc = cli.plan_doc("tiny", gguf[0], None, ccfg, alpha.node.home)
    assert doc["plan"]["kind"] == "local"
    assert doc["profile_unused"] == "the model stays on this Mac"


def test_the_plan_reads_a_files_identity_once_while_it_is_unchanged(macs, gguf, monkeypatch):
    from gmlx.cluster import identity

    reads = []
    real = identity.gguf_identity
    monkeypatch.setattr(identity, "_KNOWN", {})
    monkeypatch.setattr(identity, "gguf_identity", lambda p: reads.append(p) or real(p))
    ccfg = ClusterCfg(name="alpha", port=macs[0].node.listener.port)
    for _ in range(3):
        doc = cli.plan_doc("tiny", gguf[0], None, ccfg, macs[0].node.home)
        assert doc["identity"] == gguf[1]
    assert len(reads) == 1


def _split_gguf_of_links(tmp_path):
    """A two-shard GGUF whose shards are links into a store of blobs, as a
    Hugging Face cache holds one: the first shard's path, and the blobs."""
    import numpy as np
    from gguf import GGUFWriter

    blobs, snap = tmp_path / "blobs", tmp_path / "snapshots" / "rev"
    blobs.mkdir()
    snap.mkdir(parents=True)
    for i in (1, 2):
        w = GGUFWriter(str(blobs / f"etag{i}"), "llama")
        w.add_uint32("llama.block_count", 1)
        w.add_tensor(f"t{i}", np.full((4, 4), float(i), dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        (snap / f"m-0000{i}-of-00002.gguf").symlink_to(blobs / f"etag{i}")
    return str(snap / "m-00001-of-00002.gguf"), blobs


def test_a_split_gguf_of_links_has_the_identity_of_its_shards(tmp_path, monkeypatch):
    """Its shards are found by name beside the path the config gives, so
    the plan, the make and a follower's lookup read one identity."""
    from gmlx.cluster import identity
    from gmlx.cluster.host import resolve_in

    monkeypatch.setattr(identity, "_KNOWN", {})
    first, _blobs = _split_gguf_of_links(tmp_path)
    got = identity.file_identity(first)
    assert got == identity.gguf_identity(first) != identity.gguf_identity(
        os.path.realpath(first))
    assert resolve_in([os.path.dirname(first)])(got, os.path.basename(first)) == first


def test_a_rewritten_later_shard_changes_the_identity(tmp_path, monkeypatch):
    """The second shard rewritten in place at its size, its modification
    time put back."""
    from gmlx.cluster import identity

    monkeypatch.setattr(identity, "_KNOWN", {})
    first, blobs = _split_gguf_of_links(tmp_path)
    before = identity.file_identity(first)
    second = blobs / "etag2"
    st = second.stat()
    body = bytearray(second.read_bytes())
    body[-4:] = b"\x00\x00\x10\x41"
    with open(second, "r+b") as f:
        f.write(body)
    os.utime(second, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (second.stat().st_size, second.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)
    assert identity.file_identity(first) == identity.gguf_identity(first) != before


def test_a_profile_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    home = ClusterHome(tmp_path / "c")
    path = profile.save(home, IDENT, _doc(alpha={"decode_layer_s": 2e-3}))
    before = path.read_text()
    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd) or real_fsync(fd))
    profile.save(home, IDENT, _doc(alpha={"decode_layer_s": 3e-3}))
    assert synced

    def refuse(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        profile.save(home, IDENT, _doc(alpha={"decode_layer_s": 9e-3}))
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]
    assert path.read_text() != before and "0.003" in path.read_text()
    # A save killed before its rename leaves its temp file; the next save
    # removes it, and leaves one of a save still running.
    monkeypatch.undo()
    dead = path.with_name(f".{path.name}.4194305.7")
    live = path.with_name(f".{path.name}.{os.getppid()}.7")
    dead.write_text("{")
    live.write_text("{")
    profile.save(home, IDENT, _doc(alpha={"decode_layer_s": 4e-3}))
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, live.name])


def test_a_peers_chip_is_kept_short_and_printable(macs, gguf, tmp_path):
    from gmlx.cluster.identity import peer_text
    from gmlx.cluster.placement import peer_offer

    raw = "Apple M1\n\x1b[31m" + "x" * 20000
    assert peer_offer("beta", {"offer_bytes": 1, "chip": raw}).chip == peer_text(raw)
    for cores, kept in ((10**400, 0), (10**6, 0), (513, 0), (True, 0), (512, 512), (40, 40)):
        assert peer_offer("beta", {"offer_bytes": 1, "gpu_cores": cores}).gpu_cores == kept
    # A chip saved long or with escapes reads back shown.
    home = ClusterHome(tmp_path / "c")
    profile.save(home, IDENT, _doc(beta={"chip": raw, "decode_layer_s": 2e-3}))
    chip = profile.load(home, IDENT)["nodes"]["beta"]["chip"]
    assert chip == peer_text(raw) and len(chip) <= 200 and chip.isprintable()
    # A peer that says so plans and learns as a short chip.
    alpha, beta, _gamma = macs
    host = beta.node.listener
    stock = host.stat_provider
    host.stat_provider = lambda: ({**stock()[0], "chip": raw, "gpu_cores": 10**400},
                                  stock()[1])
    entry = alpha.acquire(gguf[0], PINNED)
    drive(entry.split.owner, entry.split.owner.make_cache())
    _close(alpha, gguf[0], entry)
    saved = profile.load(alpha.node.home, gguf[1])
    assert saved["nodes"]["beta"]["chip"] == peer_text(raw)


def test_learning_is_off_with_cluster_learn_false(macs, gguf, monkeypatch):
    alpha = macs[0]
    monkeypatch.setattr(alpha.splits, "ccfg",
                        ClusterCfg(name="alpha", port=alpha.node.listener.port, learn=False))
    entry = alpha.acquire(gguf[0], PINNED)
    drive(entry.split.owner, entry.split.owner.make_cache())
    _close(alpha, gguf[0], entry)
    assert profile.load(alpha.node.home, gguf[1]) is None


def test_a_failure_while_learning_leaves_the_close_as_it_was(macs, gguf, monkeypatch,
                                                            caplog):
    from split_macs import segments

    alpha, beta, _gamma = macs
    caplog.set_level(logging.WARNING, logger="gmlx.cluster.prepare")

    def broken(*a, **k):
        raise KeyError("a peer record")
    for where, name in ((profile, "measure"), (alpha.node.home, "find")):
        with monkeypatch.context() as m:
            m.setattr(where, name, broken)
            entry = alpha.acquire(gguf[0], PINNED)
            drive(entry.split.owner, entry.split.owner.make_cache())
            _close(alpha, gguf[0], entry)
        beta.node.settle()
        assert segments(beta) == []
    lines = [r.getMessage() for r in caplog.records if "a peer record" in r.getMessage()]
    assert len(lines) == 1 and "tiny.gguf" in lines[0], lines
    assert profile.load(alpha.node.home, gguf[1]) is None


def test_a_links_rate_is_the_prefill_bytes_over_the_wire_time_past_its_round_trip():
    from gmlx.cluster import ledger as L
    from gmlx.cluster.protocol import Stats

    def stage(wire_us: int, nbytes: int):
        # The follower holds each request 1 us; the rest of the round trip
        # is the wire's.
        return L.stage_of(t0_ns=0, t_eval_ns=0, t_ser_ns=0, t_sent_ns=0,
                          t_reply_ns=(wire_us + 1) * 1000, t_done_ns=(wire_us + 1) * 1000,
                          bytes_out=nbytes // 2, bytes_in=nbytes // 2,
                          stats=Stats(t_recv_ns=0, t_send_ns=1000, queue_ns=0, compute_ns=0),
                          tokens=1)

    led = L.HopLedger("beta", 1, 2)
    # The split's first prefill stage runs cold and is left out.
    led.record("prefill", stage(9000, 10**6))
    for wire in (90, 100, 110):
        led.record("decode", stage(wire, 64))
    led.record("prefill", stage(1100, 10**6))
    got = profile._link_times(led)
    assert got["rtt_s"] == pytest.approx(100e-6) and got["samples"] == 3
    # A megabyte over the millisecond past the 100 us round trip.
    assert got["bytes_per_s"] == pytest.approx(1e9)


class _Slow(transport.TcpTransport):
    """TCP under another transport's name, noting the ports it reaches."""
    name = "slow"
    reached: list = []

    def connect(self, host, port, **kw):
        _Slow.reached.append(port)
        return super().connect(host, port, **kw)


@pytest.fixture
def slow(monkeypatch):
    """A second transport the settings may name, and beta's setting of it."""
    monkeypatch.setattr(gcfg, "CLUSTER_TRANSPORTS", ("tcp", "slow"))
    monkeypatch.setitem(transport.KINDS, "slow", _Slow)
    monkeypatch.setattr(_Slow, "reached", [])
    return {"beta": {"transport": "slow"}}


def test_a_peer_is_reached_and_learned_by_the_transport_its_settings_name(macs, gguf, slow):
    alpha, beta, _gamma = macs
    alpha.splits.ccfg = dataclasses.replace(alpha.splits.ccfg, peers=slow)
    entry = alpha.acquire(gguf[0], PINNED)
    split = entry.split
    assert [h.transport for h in split.hops] == ["slow"]
    assert set(_Slow.reached) == {beta.node.listener.port}
    drive(split.owner, split.owner.make_cache())
    _close(alpha, gguf[0], entry)
    assert set(profile.load(alpha.node.home, gguf[1])["links"]["beta"]) == {"slow"}
    # gmlx cluster status reaches beta the same way and names it.
    _Slow.reached.clear()
    ccfg = ClusterCfg(name="alpha", port=alpha.node.listener.port, peers=slow)
    rows = cli.status_doc(ccfg, alpha.node.home)["peers"]
    assert {r["name"]: (r["up"], r["transport"]) for r in rows} == {
        "beta": (True, "slow"), "gamma": (True, "tcp")}
    assert _Slow.reached == [beta.node.listener.port]
    rows = cli.status_doc(ccfg, alpha.node.home, check=False)["peers"]
    assert {r["name"]: r["transport"] for r in rows} == {"beta": "slow", "gamma": "tcp"}


def test_a_split_and_gmlx_cluster_plan_price_each_peer_on_its_transport(macs, gguf, slow):
    """beta and gamma run a layer as fast; beta's tcp link answers sooner
    than gamma's, its slow one later."""
    alpha, beta, gamma = macs
    doc = _doc(alpha={"node_id": alpha.node.home.node_id(), "decode_layer_s": 4e-3},
               beta={"node_id": beta.node.home.node_id(), "decode_layer_s": 1e-3},
               gamma={"node_id": gamma.node.home.node_id(), "decode_layer_s": 1e-3})
    doc["links"] = {"beta": {"tcp": {"rtt_s": 1e-4}, "slow": {"rtt_s": 9e-3}},
                    "gamma": {"tcp": {"rtt_s": 5e-4}}}
    profile.save(alpha.node.home, gguf[1], doc)
    ccfg = ClusterCfg(name="alpha", port=alpha.node.listener.port)
    for peers, peer in (({}, "beta"), (slow, "gamma")):
        alpha.splits.ccfg = dataclasses.replace(alpha.splits.ccfg, peers=peers)
        entry = alpha.acquire(gguf[0], ALWAYS)
        assert entry.split.plan.nodes == ("alpha", peer)
        _close(alpha, gguf[0], entry)
        got = cli.plan_doc("tiny", gguf[0], ALWAYS,
                           dataclasses.replace(ccfg, peers=peers), alpha.node.home)
        assert got["plan"]["nodes"] == ["alpha", peer]


# H15: Tiny tail remainder chunks alongside large prefill chunks do not skew
# prefill_median_tokens or link bandwidth estimates, while multi-step sweeps
# retain their full span for prefill_fit.

def test_prefill_stages_drops_tiny_tail_remainders_preserving_fit_and_link_rate():
    from gmlx.cluster import ledger as L
    from gmlx.cluster.protocol import Stats

    def mk(tokens: int, compute_us: int, wire_us: int, nbytes: int):
        return L.stage_of(
            t0_ns=0, t_eval_ns=0, t_ser_ns=0, t_sent_ns=0,
            t_reply_ns=(wire_us + compute_us) * 1000,
            t_done_ns=(wire_us + compute_us) * 1000,
            bytes_out=nbytes // 2, bytes_in=nbytes // 2,
            stats=Stats(t_recv_ns=0, t_send_ns=compute_us * 1000,
                        queue_ns=0, compute_ns=compute_us * 1000),
            tokens=tokens,
        )

    led = L.HopLedger("beta", 1, 2)
    led.record("prefill", mk(2048, 50_000, 9000, 2_000_000))  # cold stage
    for wire in (90, 100, 110):
        led.record("decode", mk(1, 1000, wire, 64))
    for rem in (3, 5, 2):
        led.record("prefill", mk(2048, 20_000, 1100, 1_000_000))
        led.record("prefill", mk(rem, 1_000, 105, 500))
    nt = profile._node_times(led, lambda s: s.follower_compute_us, layers=1)
    assert nt["prefill_median_tokens"] == 2048
    assert nt["prefill_samples"] == 3
    lt = profile._link_times(led)
    assert lt["bytes_per_s"] == pytest.approx(1e9)

    # Multi-step sweep (256..2048) keeps all 4 points so 2-param prefill_fit succeeds.
    led2 = L.HopLedger("beta", 1, 2)
    led2.record("prefill", mk(256, 99_000, 200, 100_000))  # cold
    for toks in (256, 512, 1024, 2048):
        led2.record("prefill", mk(toks, 1000 + 10 * toks, 200, toks * 512))
    nt2 = profile._node_times(led2, lambda s: s.follower_compute_us, layers=1)
    assert nt2["prefill_samples"] == 4
    assert nt2["prefill_fixed_s"] == pytest.approx(1e-3)
    assert nt2["prefill_layer_s"] == pytest.approx(10e-6)



# M16 & M17: Link rate_samples is tracked separately from decode samples,
# outliers are filtered before folding in merge(), load() enforces O_NOFOLLOW
# and size caps, and save() uses 0o600 temp files under home.locked().

def test_link_rate_samples_weighted_separately_and_outliers_filtered():
    doc = {
        "nodes": {"alpha": profile.node_entry(decode_layer_s=2e-3, decode_samples=10)},
        "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 4e9,
                                   "samples": 10, "rate_samples": 10}}},
    }
    # 500 decode tokens with only 1 noisy prefill rate sample must weight rate by 1, not 500;
    # out-of-range decode/link outliers must be ignored without wiping valid entries.
    got = {
        "nodes": {"alpha": profile.node_entry(decode_layer_s=999.0, decode_samples=5)},
        "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 1e9,
                                   "samples": 500, "rate_samples": 1}}},
    }
    assert profile.merge(doc, got, ids={}, chips={}, keep=64)
    assert doc["nodes"]["alpha"]["decode_layer_s"] == pytest.approx(2e-3)
    link = doc["links"]["beta"]["tcp"]
    # (10 * 4e9 + 1 * 1e9) / 11, NOT dominated by 500 decode samples.
    assert link["bytes_per_s"] == pytest.approx((10 * 4e9 + 1e9) / 11)
    assert link["rate_samples"] == 11

    # Outlier rate (> _MOST_RATE) must not overwrite a valid saved rate.
    bad = {"nodes": {}, "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 1e18,
                                                   "samples": 5, "rate_samples": 5}}}}
    assert profile.merge(doc, bad, ids={}, chips={}, keep=64)
    assert doc["links"]["beta"]["tcp"]["bytes_per_s"] == pytest.approx((10 * 4e9 + 1e9) / 11)


def test_profile_load_refuses_symlinks_and_oversized_files_and_save_is_private(tmp_path):
    home = ClusterHome(tmp_path / "c")
    path = profile.save(home, IDENT, _doc(alpha={"decode_layer_s": 2e-3, "decode_samples": 2}))
    assert (path.stat().st_mode & 0o777) == 0o600

    # Symlink profile is refused (O_NOFOLLOW / lstat).
    target = tmp_path / "other.json"
    target.write_text(path.read_text())
    path.unlink()
    path.symlink_to(target)
    assert profile.load(home, IDENT) is None

    # Oversized profile (> PROFILE_FILE_MAX) is refused.
    path.unlink()
    path.write_bytes(b" " * (profile.PROFILE_FILE_MAX + 16))
    assert profile.load(home, IDENT) is None


# profile.merge does not set changed=True when no valid measurement folds,
# and _clean_node / bench.profile_doc drop orphan prefill_fixed_s when
# prefill_layer_s is absent or invalid.

def test_profile_merge_ignores_unfolded_nodes_and_drops_orphan_prefill_fixed():
    from gmlx.cluster import bench as B

    doc = {
        "source": "bench",
        "nodes": {
            "alpha": profile.node_entry(
                decode_layer_s=2e-3, decode_samples=4,
                prefill_layer_s=1e-4, prefill_fixed_s=5e-4, prefill_samples=4,
            ),
        },
        "links": {},
    }
    # Invalid decode outlier + unfitted short-span prefill against calibrated fixed:
    # neither measurement folds, so merge must return False and keep source="bench".
    got = {
        "nodes": {
            "alpha": profile.node_entry(
                decode_layer_s=999.0, decode_samples=2,
                prefill_layer_s=2e-4, prefill_fixed_s=None, prefill_samples=2,
            ),
        },
        "links": {},
    }
    assert profile.merge(doc, got, ids={}, chips={}, keep=64) is False
    assert doc["source"] == "bench"

    # _clean_node drops orphan prefill_fixed_s when prefill_layer_s is invalid.
    cleaned = profile._clean_node({
        "decode_layer_s": 2e-3, "decode_samples": 1,
        "prefill_layer_s": 999.0, "prefill_fixed_s": 1e-3, "prefill_samples": 1,
    })
    assert cleaned is not None
    assert cleaned["prefill_layer_s"] is None
    assert cleaned["prefill_fixed_s"] is None

    # bench.profile_doc also drops orphan prefill_fixed_s when prefill_layer_s is rejected.
    bench_doc = {
        "meta": {"node": "alpha", "node_id": "a" * 32, "links": {}, "best": {}},
        "models": [{"file": "tiny.gguf", "model_type": "llama", "n_layers": 4}],
        "results": {
            "2": {
                "measured": {
                    "nodes": {
                        "alpha": {
                            "decode_layer_s": 2e-3, "decode_samples": 2,
                            "prefill_samples": 2,
                            "prefill_median_tokens": 1, "prefill_median_s": 999.0,
                        },
                    },
                    "links": {},
                },
            },
        },
    }
    pdoc = B.profile_doc(bench_doc, chip="Apple M3")
    assert pdoc["nodes"]["alpha"]["prefill_layer_s"] is None
    assert pdoc["nodes"]["alpha"]["prefill_fixed_s"] is None


def test_profile_merge_rate_samples_node_id_reset_prefill_only_and_bench_pin(tmp_path):
    """merge() does not inflate rate_samples from decode samples and resets
    links on node_id change even without node timings; planner_profile()
    retains prefill/link data when decode_layer_s is None; Splits.pin(bench=True)
    suppresses served learning even if learn=False is omitted."""
    from gmlx.cluster.placement import Pins
    from gmlx.cluster.prepare import Splits
    from gmlx.config import ClusterCfg

    # 1. Old link entry without rate_samples weights as 1, not old["samples"] (500).
    doc = {
        "nodes": {"beta": {**profile.node_entry(decode_layer_s=2e-3, decode_samples=10),
                           "node_id": "1" * 32}},
        "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 4e9, "samples": 500}}},
    }
    got = {
        "nodes": {},
        "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 2e9,
                                   "samples": 1, "rate_samples": 1}}},
    }
    assert profile.merge(doc, got, ids={"beta": "1" * 32}, chips={}, keep=64) is True
    assert doc["links"]["beta"]["tcp"]["bytes_per_s"] == pytest.approx(3e9)
    assert doc["links"]["beta"]["tcp"]["rate_samples"] == 2

    # 2. node_id change resets links[beta] even when got["nodes"] is empty.
    got_new_mac = {
        "nodes": {},
        "links": {"beta": {"tcp": {"rtt_s": 5e-4, "bytes_per_s": 1e9,
                                   "samples": 2, "rate_samples": 2}}},
    }
    assert profile.merge(doc, got_new_mac, ids={"beta": "2" * 32}, chips={}, keep=64) is True
    assert doc["links"]["beta"]["tcp"]["rtt_s"] == pytest.approx(5e-4)
    assert doc["links"]["beta"]["tcp"]["samples"] == 2
    assert "beta" not in doc["nodes"]

    # 3. planner_profile() preserves prefill_s and link data when decode_layer_s is None.
    prefill_only = {
        "nodes": {
            "alpha": profile.node_entry(prefill_layer_s=1e-4, prefill_fixed_s=1e-3,
                                        prefill_samples=4),
            "beta": profile.node_entry(prefill_layer_s=2e-4, prefill_fixed_s=1e-3,
                                       prefill_samples=4),
        },
        "links": {"beta": {"tcp": {"rtt_s": 3e-4, "bytes_per_s": 5e9, "samples": 4}}},
    }
    offers = [Offer("alpha", 100, local=True), Offer("beta", 100)]
    p = profile.planner_profile(prefill_only, offers)
    assert p is not None
    assert p.prefill_s == {"alpha": pytest.approx(1e-4), "beta": pytest.approx(2e-4)}
    assert p.hop_s == {"beta": pytest.approx(3e-4)}
    assert p.link_bytes_per_s == {"beta": pytest.approx(5e9)}

    # 4. Splits.pin(..., bench=True) disables learning even without learn=False.
    home = ClusterHome(tmp_path / "home")
    splits = Splits(home, ClusterCfg(name="alpha"), name="alpha")
    splits.pin("/tmp/model.gguf", Pins(nodes=("alpha", "beta"), cuts=(2,)), bench=True)
    pins, learn = splits.pin_state("/tmp/model.gguf")
    assert pins is not None and learn is False
    assert splits.bench_pinned("/tmp/model.gguf") is True

    # 5. Splits.learn resolves peer node_ids for peers appearing only in got['links'].
    from gmlx.cluster.pairing import PeerRecord
    from types import SimpleNamespace

    home.add_peer(PeerRecord(node_id="b" * 32, name="beta", key="11" * 32,
                             host="127.0.0.1", port=8790))
    seen_ids: list[dict] = []
    real_measure = profile.measure
    real_learn = profile.learn
    try:
        profile.measure = lambda _split: {
            "nodes": {},
            "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 4e9, "samples": 2}}},
        }
        profile.learn = lambda h, ident, got, *, ids, chips, facts, keep: seen_ids.append(dict(ids))
        prep = SimpleNamespace(
            learn=True, identity="ab" * 32, offers=[],
            priced=SimpleNamespace(facts={"path": "/m.gguf", "model_type": "llama", "n_layers": 4}),
            model_path="/m.gguf",
        )
        splits.learn(prep, object())
    finally:
        profile.measure = real_measure
        profile.learn = real_learn
    assert seen_ids == [{"alpha": splits.node_id, "beta": "b" * 32}]
