"""The split decision of a cold load, in order: a model that fits loads
here; an explicit ``stream:`` streams; a model that does not fit splits
over the paired Macs that are up, ahead of the expert streaming it would
take; and with no split to make it loads as today, with a line saying why.
The splits are real: the follower loads its segment over a link, and the
split model's logits equal the whole model's. CPU only: the link is
loopback and the GGUF is minted for the test."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cluster.errors import ClusterRefusal
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.placement import local_kv_costs, price_for
from gmlx.config import ModelClusterCfg
from gmlx.serve import capacity
from split_macs import Mac, Spec, drive, pair_both, segments, whole_logits
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
SHORT = "the measured room is 3.0 GB short"


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("split") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture
def macs(make_node, gguf):
    """``(alpha, beta)``: alpha coordinates, beta holds a copy of the file."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    yield SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0])
    alpha.close()
    beta.close()


@pytest.fixture
def short(monkeypatch):
    """The whole model does not fit this Mac, as the build's gate measures
    it; whatever loads after the decision passes the gate."""
    from gmlx.serve import residency_build

    monkeypatch.setattr(residency_build._ChatBuild, "_short_text",
                        lambda self, gate_bytes, model_path: SHORT)


def _split_runs_whole(m, entry):
    split = entry.split
    got = drive(split.owner, split.owner.make_cache())
    for g, w in zip(got, whole_logits(m.path)):
        assert mx.array_equal(g, w)


def test_a_model_that_fits_loads_here_and_asks_no_mac(macs):
    m = macs
    entry = m.alpha.acquire(m.path, Spec())
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert segments(m.beta) == []


def test_a_model_that_does_not_fit_splits_over_the_paired_mac(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    split = entry.split
    assert split is not None and split.plan.cuts == (2,) and split.plan.nodes == ("alpha", "beta")
    (seg,) = segments(m.beta)
    assert (seg.segment.spec.start, seg.segment.spec.end) == (2, 4)
    assert "cluster: tiny.gguf is split over alpha, beta, cut at layer 2" in caplog.text
    # Its capacity table prices the KV of this Mac's two layers alone.
    whole = price_for(m.path).costs
    assert capacity.boot_kv_costs(m.path) == local_kv_costs(whole, 2)
    assert sum(b for _, b in local_kv_costs(whole, 2)) < sum(
        b for _, b in local_kv_costs(whole, 4))
    _split_runs_whole(m, entry)


def test_an_explicit_stream_setting_streams_as_today(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED, stream="experts"))
    assert entry.split is None and m.alpha.loads[-1].spec.stream == "experts"
    assert segments(m.beta) == []
    assert ("cluster: tiny.gguf stays on this Mac if it does not fit: stream: experts "
            "keeps it on one Mac") in caplog.text


# What the keep check finds for a MoE whose experts do not fit in memory:
# the load streams them, as a run does.
NO_ROOM = SimpleNamespace(fits=False, reason="the experts do not fit", unwired_bytes=None,
                          table_bytes=0, mtp_off=False, settle_bytes=0)


@pytest.fixture
def streams(macs, monkeypatch):
    """The keep check of alpha's build finds the experts do not fit; the
    latches that would stream them, in order (a call with no reason
    clears the latch)."""
    from gmlx.stream import table_stream

    calls: list = []
    monkeypatch.setattr(macs.alpha.pool, "_keep_check", lambda *a, **k: (NO_ROOM, 0, 0))
    monkeypatch.setattr(table_stream, "stream_experts_for_memory",
                        lambda path, why=None: why and calls.append((path, why)))
    return calls


def test_the_split_comes_ahead_of_streaming_the_experts(macs, streams, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None and streams == []
    assert "cluster: tiny.gguf is split over alpha, beta" in caplog.text
    _split_runs_whole(m, entry)


@pytest.mark.parametrize("why", ["down", "no copy", "kv bits"])
def test_with_no_split_to_make_the_experts_stream_as_today_and_a_line_says_why(
        macs, streams, why, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    env = None
    if why == "down":
        m.beta.node.listener.stop()
    elif why == "no copy":
        m.beta.hosting.resolve = lambda identity, name: None
    else:
        env = {"KV_BITS": "8"}
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED), env=env)
    assert entry.split is None and segments(m.beta) == []
    assert streams == [(m.path, "the experts do not fit")]
    if why == "kv bits":
        assert ("cluster: tiny.gguf stays on this Mac if it does not fit: kv_bits keeps "
                "it on one Mac") in caplog.text
        return
    said = {"down": "beta is left out: down (", "no copy": "beta is left out: E_NOT_FOUND: "
            "beta: no copy of tiny.gguf with that identity on this Mac"}[why]
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("cluster: tiny.gguf is not split ("))
    assert said in line and line.endswith("; it loads as it does without a cluster"), line


def test_the_automatic_drafter_is_dropped_and_the_model_splits(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED, speculative=True,
                                         speculative_auto=True))
    assert entry.split is not None
    assert m.alpha.loads[-1].env["MLX_VLM_GGUF_SPECULATIVE"] == "0"
    assert f"[mtp] {m.path}: the automatic drafter is left out of the split" in caplog.text


def test_an_explicit_drafter_keeps_the_model_on_one_mac(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED, speculative=True))
    assert entry.split is None and segments(m.beta) == []
    assert ("cluster: tiny.gguf stays on this Mac if it does not fit: speculative: true "
            "keeps it on one Mac") in caplog.text


@pytest.fixture
def mmproj(tmp_path):
    path = tmp_path / "mmproj-tiny.gguf"
    path.write_bytes(b"")
    return str(path)


def test_a_paired_mmproj_keeps_the_model_on_one_mac_under_auto(macs, short, mmproj,
                                                                 caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED, mmproj=mmproj, mmproj_paired=True))
    assert entry.split is None and segments(m.beta) == []
    assert ("cluster: tiny.gguf stays on this Mac if it does not fit: an mmproj paired "
            "from its folder (set pair_mmproj: false, or cluster: always to split it "
            "without vision) keeps it on one Mac") in caplog.text


def test_a_paired_mmproj_is_left_out_under_always_and_the_model_splits(macs, mmproj,
                                                                        caplog):
    m = macs
    caplog.set_level(logging.INFO)
    always = ModelClusterCfg(split="always", cuts=(2,))
    entry = m.alpha.acquire(m.path, Spec(cluster=always, mmproj=mmproj, mmproj_paired=True))
    assert entry.split is not None and m.alpha.loads[-1].spec.mmproj is None
    assert ("cluster: tiny.gguf splits without vision: cluster: always leaves out the "
            "mmproj its folder paired") in caplog.text
    _split_runs_whole(m, entry)


def test_one_peer_that_fits_the_whole_model_gives_a_thin_coordinator(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec())
    plan = entry.split.plan
    assert plan.thin and plan.nodes == ("alpha", "beta")
    (seg,) = segments(m.beta)
    assert seg.segment.spec.end == 4 and plan.cuts == (seg.segment.spec.start,)
    assert ("cluster: tiny.gguf fits beta whole; a request sent to beta loads it there "
            "with no hops, once requests on this split finish") in caplog.text
    _split_runs_whole(m, entry)


def test_a_split_models_prefix_cache_keeps_no_disk_tier(macs, short, tmp_path, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED),
                            env={"APC_DISK_PATH": str(tmp_path / "apc")})
    assert entry.split is not None and m.alpha.loads[-1].env["APC_DISK_PATH"] == ""
    assert ("cluster: the prefix cache of split tiny.gguf keeps no disk tier: its shards "
            "carry no split") in caplog.text


def test_under_always_a_split_that_cannot_be_made_is_refused(macs, caplog):
    m = macs
    m.beta.node.listener.stop()
    with pytest.raises(ClusterRefusal, match=r"^cluster: always cannot split tiny.gguf: "
                       r"beta is left out: down \("):
        m.alpha.acquire(m.path, Spec(cluster=ModelClusterCfg(split="always")))
    assert m.alpha.loads == []
