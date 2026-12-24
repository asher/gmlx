"""The split decision of a cold load, in order: a model that fits loads
here; an explicit ``stream:`` streams; a model over this Mac's working
budget, dense or MoE, splits over the paired Macs that are up before any
drain or eviction, and a MoE short of the room free now ahead of the
expert streaming it would take; a dense model short only of the room
free now defers or reclaims as it does without a cluster; and with no
split to make it loads as today, with a line saying why. The splits are
real: the follower loads its segment over a link, and the split model's
logits equal the whole model's. CPU only: the link is loopback and the
GGUF is minted for the test."""
from __future__ import annotations

from gmlx.memory import ceiling as _mem_ceiling
from gmlx.memory import policy as _mem_policy
import dataclasses
import logging
import os
import shlex
import threading
import time
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cluster.errors import ClusterRefusal
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.placement import local_kv_costs, price_for
from gmlx.config import ModelClusterCfg
from gmlx.serve import capacity
from gmlx.serve.residency_types import _DrainWait, building_split
from split_macs import WONT, Mac, Spec, drive, pair_both, segments, whole_logits, wont_fit
from test_loader_api import _mint_tiny_llama
from test_residency import GB

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))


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
def short(macs, monkeypatch):
    """The whole model can never fit alpha, as its check before any drain
    or eviction finds; whatever loads after the decision passes the
    gate."""
    wont_fit(monkeypatch, macs.alpha)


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
            "beta: no copy of tiny.gguf with that identity on this Mac; copy it there with "
            f"`gmlx cluster push {shlex.quote(m.path)} --to beta`"}[why]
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


def test_a_lever_set_in_the_models_env_window_reaches_the_loads_settings(
        macs, short, monkeypatch):
    """A value-changing setting the model's own env names, and the shell
    does not, is what the coordinator's LOAD carries: a follower whose
    process runs without it refuses the load rather than compute apart."""
    from gmlx.cluster import hop
    from gmlx.upstream import sparse_sdpa

    m = macs
    monkeypatch.setattr(sparse_sdpa, "_installed", False)
    for key in ("GMLX_SPARSE_ATTN", "GMLX_SPARSE_K", "GMLX_SPARSE_MIN_S"):
        monkeypatch.delenv(key, raising=False)
    sent: list = []
    real = hop.load

    def load(link, **kw):
        sent.append(kw.get("settings"))
        return real(link, **kw)
    monkeypatch.setattr(hop, "load", load)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED),
                            env={"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_K": "512"})
    # The budget is read at each call from the process, outside the window.
    assert sent and sent[0] == {"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_K": "2048",
                                "GMLX_SPARSE_MIN_S": "8192"}
    assert entry.split is None and segments(m.beta) == []


def test_an_auto_entry_with_no_drafter_to_find_splits_with_no_drafter_line(
        macs, short, monkeypatch, caplog):
    """An auto DeepSeek-V4 drafts only with a companion drafter, and none
    is beside this one: whole, it would load plain, so its split leaves no
    drafter out and says nothing of one. The tiny llama stands in for it,
    its header answering deepseek_v4."""
    from gmlx.load import discovery

    m = macs
    real = discovery.header_model_type
    monkeypatch.setattr(discovery, "header_model_type",
                        lambda p: "deepseek_v4" if p == m.path else real(p))
    assert discovery.companion_drafter("deepseek_v4", m.path) is None
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED, speculative=True,
                                         speculative_auto=True))
    assert entry.split is not None
    assert m.alpha.loads[-1].env["MLX_VLM_GGUF_SPECULATIVE"] == "0"
    assert "drafter is left out of the split" not in caplog.text


def test_an_explicit_drafter_keeps_the_model_on_one_mac(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED, speculative=True))
    assert entry.split is None and segments(m.beta) == []
    assert ("cluster: tiny.gguf stays on this Mac if it does not fit: speculative: true "
            "keeps it on one Mac") in caplog.text


@pytest.mark.parametrize("split", ["auto", "always"])
def test_a_decision_model_stays_on_one_mac(macs, short, tmp_path, caplog, split):
    """A d1 decision model's forward runs every layer itself, outside the
    trunk a split installs: under auto it loads here with one line saying
    why, under always its load is refused with the reason."""
    from tests.lfm3_header import write_lfm3_header

    m = macs
    caplog.set_level(logging.INFO)
    path = write_lfm3_header(tmp_path / "d1.gguf", templates=("systemone",), causal=False,
                             decision="lfm3-d1")
    why = "a decision model runs its decision forward on one Mac"
    spec = Spec(cluster=ModelClusterCfg(split=split))
    if split == "always":
        with pytest.raises(ClusterRefusal, match=f"^cluster: always cannot split d1.gguf: {why}$"):
            m.alpha.acquire(path, spec)
        assert m.alpha.loads == []
        return
    entry = m.alpha.acquire(path, spec)
    assert entry.split is None and segments(m.beta) == [] and m.alpha.loads[-1].path == path
    lines = [r.getMessage() for r in caplog.records if "is not split" in r.getMessage()]
    assert lines == [f"cluster: d1.gguf is not split ({why}); it loads as it does without a "
                     "cluster"]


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


# A model over the working budget, and one short of room right now.

# 1000 GiB of weights over a working budget of 64 GiB, in GB.
WONT_HERE = "its weights, 1073.7 GB, exceed this Mac's working budget of 68.7 GB"
# The same of a MoE, whose experts in memory are most of them.
WONT_MOE = "its resident set, 1073.7 GB, exceeds this Mac's working budget of 68.7 GB"


def test_the_static_check_names_a_model_over_the_working_budget(macs, monkeypatch):
    """The check before any drain or eviction: a GGUF whose weights exceed
    the working budget, which the gate refuses whatever is resident, and
    a MoE whose resident set with its experts in memory does, which would
    stream them. A model within it, an explicit stream and the overcommit
    switch leave the decision to the build."""
    pool, path = macs.alpha.pool, macs.path
    experts = [0]
    monkeypatch.setattr(_mem_ceiling, "working_budget_bytes", lambda: 64 * GB)
    monkeypatch.setattr(capacity, "streamed_expert_bytes", lambda *a, **k: experts[0])
    assert pool._wont_fit(path, 1000 * GB, None, Spec()) == WONT_HERE
    assert pool._wont_fit(path, 32 * GB, None, Spec()) is None
    assert pool._wont_fit(path, 1000 * GB, None, Spec(stream="experts")) is None
    assert pool._wont_fit("/models/big", 1000 * GB, None, Spec()) is None
    experts[0] = 900 * GB
    assert pool._wont_fit(path, 1000 * GB, None, Spec()) == WONT_MOE
    assert pool._wont_fit(path, 32 * GB, None, Spec()) is None
    experts[0] = 0
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    assert pool._wont_fit(path, 1000 * GB, None, Spec()) is None


def test_a_table_held_by_the_arch_s_rule_comes_off_the_static_check_once(macs, monkeypatch):
    """A table the arch holds when the model fits, which the table step
    reads from the file, comes off the weights the static check reads
    once: weights over the budget without it still name the budget."""
    pool, path = macs.alpha.pool, macs.path
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(_mem_ceiling, "working_budget_bytes", lambda: 64 * GB)
    monkeypatch.setattr(capacity, "streamed_expert_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(capacity, "streamed_table_bytes", lambda *a, **k: 100 * GB)
    monkeypatch.setattr(capacity, "deferred_table_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(capacity, "reclaimable_table_bytes", lambda *a, **k: 100 * GB)
    assert pool._wont_fit(path, 200 * GB, None, Spec()) == (
        "its weights, 107.4 GB, exceed this Mac's working budget of 68.7 GB")
    assert pool._wont_fit(path, 160 * GB, None, Spec()) is None


@pytest.fixture
def other(tmp_path_factory):
    """Another model, of two layers, to sit idle in alpha's pool."""
    path = tmp_path_factory.mktemp("other") / "other.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=2)
    return str(path)


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_a_model_over_the_working_budget_splits_before_any_eviction(
        macs, other, monkeypatch, caplog, kind):
    """Its whole footprint would evict every idle model here and still be
    refused, or for a MoE stream its experts: the split is decided first,
    and the eviction then makes room for this Mac's layers alone, which
    the idle model leaves."""
    m = macs
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(_mem_ceiling, "working_budget_bytes", lambda: 64 * GB)
    if kind == "moe":
        monkeypatch.setattr(capacity, "streamed_expert_bytes",
                            lambda p, *a, **k: 900 * GB if p == m.path else 0)
    idle = m.alpha.acquire(other, Spec())
    assert idle.split is None
    m.alpha.footprints[m.path] = 1000
    seen: list = []
    real = m.alpha.splits.make

    def make(prep, short, *room):
        seen.append((short, m.alpha.pool._in_pool(idle)))
        return real(prep, short, *room)

    monkeypatch.setattr(m.alpha.splits, "make", make)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None and entry.split.plan.cuts == (2,)
    assert seen == [(WONT_HERE if kind == "dense" else WONT_MOE, True)]
    assert m.alpha.pool._in_pool(idle) and not idle.gone.is_set()
    assert "cluster: tiny.gguf is split over alpha, beta, cut at layer 2" in caplog.text
    _split_runs_whole(m, entry)


@pytest.fixture
def room(monkeypatch):
    """The measured gate defers alpha's whole build (LoadDeferred, 3 GB
    short) while ``room['short']``; a ready split's build always passes.
    Short right now, not too big for this Mac."""
    state = {"short": True}

    def gate(weight_bytes, model_id, **kw):
        prep = building_split.get()
        # Alpha's own build only: beta's segment loads run on their own
        # threads in this process and see a gate with room.
        own = not threading.current_thread().name.startswith("gmlx-segment-load")
        if own and state["short"] and not (prep is not None and prep.ready):
            e = capacity.LoadDeferred("model load deferred: resident models are "
                                      "pinned or busy. Retry when a slot frees")
            e.short_bytes = 3e9
            raise e

    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    return state


def test_a_dense_model_short_of_room_right_now_defers_as_without_a_cluster(macs, room):
    m = macs
    with pytest.raises(capacity.LoadDeferred):
        m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert segments(m.beta) == [] and m.alpha.loads == []
    room["short"] = False                  # the room frees, as for the retry
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert segments(m.beta) == []


def test_the_pools_reclaim_covers_a_short_gate_before_any_split(macs, room, monkeypatch):
    """The gate's drain step finds peer bytes that cover the shortfall and
    takes them, so the next measure passes and the model loads whole."""
    m = macs
    reclaimed: list = []
    made: list = []

    def drain(short, why, *, retried=True):
        reclaimed.append(short)
        room["short"] = False
        raise _DrainWait([], taken=int(short))

    monkeypatch.setattr(m.alpha.pool, "_drain_measured", drain)
    real = m.alpha.splits.make
    monkeypatch.setattr(m.alpha.splits, "make",
                        lambda prep, short, *room: (made.append(short),
                                                    real(prep, short, *room))[1])
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and reclaimed == [3_000_000_000] and made == []
    assert segments(m.beta) == []


@pytest.mark.parametrize("why", ["none paired", "backed off"])
def test_with_no_mac_up_a_model_over_the_budget_is_refused_as_today_with_one_line(
        make_node, gguf, monkeypatch, caplog, why):
    """No Mac up as far as this Mac knows with no network: the model is
    neither priced nor claimed, one line says why, and the load ends as
    it does without a cluster."""
    from gmlx.cluster import placement

    folder = os.path.dirname(gguf[0])
    a = make_node("alpha")
    if why == "none paired":
        a.listen()
        alpha = Mac(a, [folder], footprints={gguf[0]: 1000})
        beta = None
    else:
        b = make_node("beta")
        pair_both(a, b)
        alpha = Mac(a, [folder], footprints={gguf[0]: 1000})
        beta = Mac(b, [folder])
        alpha.splits._down["beta"] = (time.monotonic() + 600, "the connection was refused",
                                      1.0)
    try:
        monkeypatch.setattr(_mem_ceiling, "working_budget_bytes", lambda: 64 * GB)
        priced: list = []
        real = placement.price_for
        monkeypatch.setattr(placement, "price_for",
                            lambda *a, **k: (priced.append(a), real(*a, **k))[1])
        alpha.pool.splits = None
        with pytest.raises(Exception) as today:
            alpha.acquire(gguf[0], Spec())
        alpha.pool.splits = alpha.splits
        caplog.set_level(logging.INFO)
        with pytest.raises(type(today.value)) as got:
            alpha.acquire(gguf[0], Spec())
        assert str(got.value) == str(today.value)
        assert priced == [] and alpha.splits._claims == {}
        lines = [r.getMessage() for r in caplog.records if "is not split" in r.getMessage()]
        said = ("no Mac is paired" if why == "none paired"
                else "beta is left out: down (the connection was refused), tried again in ")
        assert len(lines) == 1 and lines[0].startswith(f"cluster: tiny.gguf is not split ({said}")
        assert lines[0].endswith("; it loads as it does without a cluster")
    finally:
        alpha.close()
        if beta is not None:
            beta.close()


def test_a_mac_whose_load_fails_any_way_is_left_out(macs, short, monkeypatch, caplog):
    """A load that raises on a Mac's link, whatever the error, leaves that
    Mac out of the plan, as a refusal does."""
    from gmlx.cluster import hop

    m = macs
    caplog.set_level(logging.INFO)

    def fails(*a, **k):
        raise RuntimeError("the reply could not be read")

    monkeypatch.setattr(hop, "load", fails)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and m.alpha.loads[-1].split is None
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("cluster: tiny.gguf is not split ("))
    assert "beta is left out: the reply could not be read" in line, line


def test_a_split_carries_the_coordinators_settings_in_each_load(macs, short, monkeypatch):
    """For a family whose forward a process setting changes, each LOAD
    carries the coordinator's value, which the follower checks against its
    own: alike, the model splits."""
    from gmlx.cluster import contract

    m = macs
    monkeypatch.setattr(contract.adapter_for("llama"), "settings",
                        lambda env=None: {"GMLX_TEST_SETTING": "1"})
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None and entry.split.plan.nodes == ("alpha", "beta")
    _split_runs_whole(m, entry)


def test_the_make_of_a_split_spends_none_of_the_loads_deadline(macs, streams, monkeypatch):
    """A MoE whose keep check fails makes its split between two builds:
    the second build's waits get the deadline the make left them."""
    from gmlx.serve import residency_pool

    m = macs
    pool = m.alpha.pool
    skew = [0.0]
    clock = residency_pool.time.monotonic
    monkeypatch.setattr(residency_pool, "time",
                        SimpleNamespace(monotonic=lambda: clock() + skew[0]))
    ends: list = []
    cold = pool._cold_load

    def cold_load(*a, **k):
        ends.append(pool._scope_end())
        return cold(*a, **k)

    monkeypatch.setattr(pool, "_cold_load", cold_load)
    real = m.alpha.splits.make

    def make(prep, short, *room):
        skew[0] += 100.0                    # the make took 100 s
        return real(prep, short, *room)

    monkeypatch.setattr(m.alpha.splits, "make", make)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None and streams == [] and len(ends) == 2
    assert ends[1] - ends[0] >= 100.0


@pytest.mark.parametrize("key", ["KV_BITS", "KV_QUANT_SCHEME"])
def test_a_kv_setting_the_server_inherited_keeps_the_model_here(macs, streams, monkeypatch,
                                                                caplog, key):
    """KV_BITS or KV_QUANT_SCHEME exported to the server and in no model
    key: the build reads it from the process env, so it keeps the model on
    one Mac as the key does, where a split would pack this Mac's caches
    and not the follower's."""
    m = macs
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(key, "8" if key == "KV_BITS" else "kvarn")
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and segments(m.beta) == []
    assert (f"cluster: tiny.gguf stays on this Mac if it does not fit: {key} in the "
            "server's environment keeps it on one Mac") in caplog.text


def test_a_kv_setting_the_model_turns_off_lets_an_inherited_one_split(macs, short,
                                                                      monkeypatch):
    """The window's own empty KV_BITS wins over the one the server
    inherited, as it does in the build."""
    m = macs
    monkeypatch.setenv("KV_BITS", "8")
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED), env={"KV_BITS": ""})
    assert entry.split is not None


def test_a_kv_key_another_models_window_set_does_not_keep_this_one_here(macs, short,
                                                                      monkeypatch):
    """Another model's build window has KV_BITS in os.environ while this
    load prepares its split, before any lock: the split reads the server's
    own env, which has none, and splits."""
    import gmlx.cluster

    m = macs
    monkeypatch.delenv("KV_BITS", raising=False)
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.setattr(gmlx.cluster, "_server_env", None)
    gmlx.cluster.note_server_env()
    monkeypatch.setenv("KV_BITS", "8")              # the sibling's window
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None


def test_a_kv_key_the_server_inherited_keeps_the_model_here_with_a_window_open(
        macs, streams, monkeypatch):
    """A KV_QUANT_SCHEME noted as the server's keeps the model here though
    another model's window has turned it off in os.environ."""
    import gmlx.cluster

    m = macs
    monkeypatch.delenv("KV_BITS", raising=False)
    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.setattr(gmlx.cluster, "_server_env", None)
    gmlx.cluster.note_server_env()
    monkeypatch.delenv("KV_QUANT_SCHEME")            # the sibling's window
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and segments(m.beta) == []


def test_with_no_mac_up_a_moe_streams_its_experts_unpriced_with_one_line(
        macs, streams, monkeypatch, caplog):
    """beta is in its back-off: the build that would stream the experts
    raises no NeedsPeers, and the model is neither priced nor tried."""
    from gmlx.cluster import placement

    m = macs
    caplog.set_level(logging.INFO)
    m.alpha.splits._down["beta"] = (time.monotonic() + 600, "the connection was refused", 1.0)
    priced: list = []
    real = placement.price_for
    monkeypatch.setattr(placement, "price_for",
                        lambda *a, **k: (priced.append(a), real(*a, **k))[1])
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and segments(m.beta) == []
    assert streams == [(m.path, "the experts do not fit")] and priced == []
    lines = [r.getMessage() for r in caplog.records if "is not split" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "beta is left out: down (the connection was refused), tried again in " in lines[0]


# A Mac set to cluster.coordinate: never.

def _never(mac):
    mac.splits.ccfg = dataclasses.replace(mac.splits.ccfg, coordinate="never")
    mac.hosting.coordinate = "never"


NEVER = ("this Mac does not coordinate a split (cluster.coordinate: never): send its "
         "requests to beta, which coordinates splits; it loads here as it does without a "
         "cluster")


def test_a_mac_that_never_coordinates_loads_the_model_whole_and_names_the_mac_that_does(
        macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    _never(m.alpha)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert segments(m.beta) == []
    assert (f"cluster: tiny.gguf does not fit this Mac ({WONT}), and {NEVER}"
            in caplog.text)


def test_a_mac_that_never_coordinates_takes_no_split_under_always(macs, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    _never(m.alpha)
    entry = m.alpha.acquire(m.path, Spec(cluster=ModelClusterCfg(split="always")))
    assert entry.split is None and segments(m.beta) == []
    assert f"cluster: tiny.gguf is cluster: always, and {NEVER}" in caplog.text


def test_a_mac_that_never_coordinates_refuses_no_always_load_a_setting_keeps_whole(macs):
    m = macs
    always = Spec(cluster=ModelClusterCfg(split="always"), speculative=True)
    with pytest.raises(ClusterRefusal, match="speculative: true keeps it on one Mac"):
        m.alpha.acquire(m.path, always)
    _never(m.alpha)
    entry = m.alpha.acquire(m.path, always)
    assert entry.split is None and segments(m.beta) == []


def test_with_every_mac_set_to_never_the_line_names_none(macs, short, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    _never(m.alpha)
    _never(m.beta)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None
    assert ("(cluster.coordinate: never): no paired Mac that is up coordinates a split; "
            "it loads here as it does without a cluster") in caplog.text


def test_a_mac_that_never_coordinates_still_holds_layers_for_one_that_does(macs, short):
    m = macs
    _never(m.beta)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None and entry.split.plan.nodes == ("alpha", "beta")
    (seg,) = segments(m.beta)
    assert (seg.segment.spec.start, seg.segment.spec.end) == (2, 4)
    _split_runs_whole(m, entry)


def _short_now(macs, monkeypatch, room: int):
    """Alpha's keep check finds the experts do not fit the memory free
    now, with ``room`` bytes found for the model; the latches that would
    stream them, in order."""
    from gmlx.cluster import placement
    from gmlx.stream import table_stream

    keep = SimpleNamespace(fits=False, reason="unwired", unwired_bytes=room + 5 * GB,
                           keep_bytes=6 * GB, cap_bytes=None, room_bytes=6 * GB,
                           table_bytes=0, mtp_off=False, settle_bytes=0)
    monkeypatch.setattr(macs.alpha.pool, "_keep_check",
                        lambda *a, **k: (keep, SimpleNamespace(bytes=GB), 0))
    # This Mac with nothing else loaded would hold the whole model.
    monkeypatch.setattr(
        placement, "local_room_bytes",
        lambda budget=None: 100 * GB if budget is None else min(100 * GB, budget),
    )
    calls: list = []
    monkeypatch.setattr(table_stream, "stream_experts_for_memory",
                        lambda path, why=None: why and calls.append((path, why)))
    return calls


def _room_for_layers(path, layers: int) -> int:
    """The least room that holds layers [0, layers) here with the head,
    as the split prices them."""
    from gmlx.cluster import placement

    priced = price_for(path, env={"APC_DISK_PATH": ""})
    pr = placement._Pricer(priced.costs, priced.ctx, priced.width, None)
    return pr.place(placement.Offer("alpha", 0, local=True), 0, layers, True).need_bytes


def test_a_split_for_the_memory_free_now_keeps_here_only_what_the_measure_found(
        macs, monkeypatch):
    """Short of the memory free now, this Mac offers the room its keep
    check found, not that of a Mac with nothing else loaded: the plan
    keeps one layer here, where the empty-Mac room would keep three."""
    m = macs
    room = _room_for_layers(m.path, 1)
    streams = _short_now(m, monkeypatch, room)
    entry = m.alpha.acquire(m.path, Spec())
    split = entry.split
    assert split is not None and streams == [] and split.plan.cuts == (1,)
    assert split.plan.placements[0].room_bytes == room
    _split_runs_whole(m, entry)


def test_a_split_whose_share_the_gate_still_defers_streams_as_without_a_cluster(
        macs, monkeypatch, caplog):
    """A split made for the memory free now whose own gate defers this
    Mac's share unloads its hops and loads the model with its experts
    streamed, as it loads with no Mac paired, never a deferral."""
    m = macs
    caplog.set_level(logging.INFO)
    streams = _short_now(m, monkeypatch, _room_for_layers(m.path, 1))

    def gate(weight_bytes, model_id, **kw):
        prep = building_split.get()
        own = not threading.current_thread().name.startswith("gmlx-segment-load")
        if own and prep is not None and prep.ready:
            e = capacity.LoadDeferred("model load deferred: resident models are "
                                      "pinned or busy. Retry when a slot frees")
            e.short_bytes = 3e9
            raise e

    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    entry = m.alpha.acquire(m.path, Spec())
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert streams == [(m.path, "unwired")] and segments(m.beta) == []
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("cluster: tiny.gguf is not split: "))
    assert "this Mac's share of the split is short of the memory free now" in line
    assert line.endswith("; it loads as it does without a cluster")
    assert "model load deferred" not in [r.getMessage()[:19] for r in caplog.records]


def test_a_retried_load_after_a_fall_back_loads_no_segment_on_the_peer_again(
        macs, monkeypatch, caplog):
    """A fall back whose whole load defers too answers the request 503. A
    retry within FALL_BACK_HOLD_S defers as without a cluster and loads
    no segment on the peer and goes to the whole load at once, with no
    make of the split; after it, the split is tried again. While the
    whole load runs, the held retry's too, a peer's LOAD of the file,
    even from a lower node id, is told this Mac loads it whole."""
    from gmlx.cluster import prepare

    m = macs
    caplog.set_level(logging.INFO)
    streams = _short_now(m, monkeypatch, _room_for_layers(m.path, 1))
    makes: list = []
    real_make = m.alpha.splits.make
    monkeypatch.setattr(m.alpha.splits, "make",
                        lambda *a, **k: makes.append(1) or real_make(*a, **k))
    answers: list = []

    def gate(weight_bytes, model_id, **kw):
        prep = building_split.get()
        if threading.current_thread().name.startswith("gmlx-segment-load") or prep is None:
            return
        if not prep.ready:
            answers.append(prep.splits.answer_load(prep.identity, "tiny.gguf", "0" * 32,
                                                   "beta"))
        e = capacity.LoadDeferred("model load deferred: resident models are "
                                  "pinned or busy. Retry when a slot frees")
        e.short_bytes = 3e9
        raise e

    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    loads: list = []
    real_load = m.alpha.splits._load
    monkeypatch.setattr(m.alpha.splits, "_load",
                        lambda *a: loads.append(1) or real_load(*a))
    now = [1000.0]
    monkeypatch.setattr(m.alpha.splits, "_clock", lambda: now[0])
    for i in range(2):
        with pytest.raises(capacity.LoadDeferred):
            m.alpha.acquire(m.path, Spec())
        assert len(loads) == 1 and segments(m.beta) == []
        assert answers[-1] == ("loads tiny.gguf whole", {}), i
        assert len(makes) == 1 and len(streams) == i + 1, i
    assert "its last split fell back to a whole load" in caplog.text
    assert not m.alpha.splits.building(gguf_identity(m.path))
    now[0] += prepare.FALL_BACK_HOLD_S
    with pytest.raises(capacity.LoadDeferred):
        m.alpha.acquire(m.path, Spec())
    assert len(loads) == 2 and segments(m.beta) == []


@pytest.mark.parametrize("moe", [True, False])
def test_a_moe_over_the_budget_whose_share_the_gate_defers_streams_as_without_a_cluster(
        macs, short, monkeypatch, caplog, moe):
    """A MoE split made because its resident set exceeds the working
    budget, whose own gate defers this Mac's share, unloads its hops and
    loads with its experts streamed, as with no Mac paired. A dense model
    so split defers, as a load over the budget never streams."""
    from gmlx.stream import table_stream

    m = macs
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(capacity, "streamed_expert_bytes", lambda path: GB if moe else 0)
    monkeypatch.setattr(m.alpha.pool, "_keep_check", lambda *a, **k: (NO_ROOM, 0, 0))
    streams: list = []
    monkeypatch.setattr(table_stream, "stream_experts_for_memory",
                        lambda path, why=None: why and streams.append((path, why)))

    def gate(weight_bytes, model_id, **kw):
        prep = building_split.get()
        own = not threading.current_thread().name.startswith("gmlx-segment-load")
        if own and prep is not None and prep.ready:
            e = capacity.LoadDeferred("model load deferred: resident models are "
                                      "pinned or busy. Retry when a slot frees")
            e.short_bytes = 3e9
            raise e

    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    if not moe:
        with pytest.raises(capacity.LoadDeferred):
            m.alpha.acquire(m.path, Spec(cluster=PINNED))
        assert streams == []
        return
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert streams == [(m.path, NO_ROOM.reason)] and segments(m.beta) == []
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("cluster: tiny.gguf is not split: "))
    assert line.endswith("; it loads as it does without a cluster")


@pytest.mark.parametrize("stat", [{"offer_bytes": "64GB"}, {"offer_bytes": None, "ram": "x"},
                                  {"offer_bytes": 10**400}])
def test_a_peer_whose_stat_cannot_be_priced_is_left_out_and_its_link_closed(
        macs, short, monkeypatch, caplog, stat):
    from gmlx.cluster import link as cluster_link

    m = macs
    caplog.set_level(logging.INFO)
    links: list = []

    def odd_stat(self):
        links.append(self)
        return SimpleNamespace(meta=dict(stat))

    monkeypatch.setattr(cluster_link.Link, "stat", odd_stat)
    entry = m.alpha.acquire(m.path, Spec())
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert links and all(link.closed for link in links)
    assert segments(m.beta) == []
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("cluster: tiny.gguf is not split ("))
    assert "beta is left out: its STAT reply: its " in line and "is not a byte count" in line


def test_a_peer_of_this_macs_own_name_declines_the_split_and_the_load_goes_on(
        macs, short, caplog):
    """This Mac's name changed to the one a paired Mac is stored under: the
    planner cannot tell the two apart, and the split is declined with its
    line, as for any split that cannot be made."""
    m = macs
    caplog.set_level(logging.INFO)
    m.alpha.splits.name = "beta"
    entry = m.alpha.acquire(m.path, Spec())
    assert entry.split is None and m.alpha.loads[-1].split is None
    assert segments(m.beta) == []
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("cluster: tiny.gguf is not split ("))
    assert "the plan cannot be made: two offers carry the same name" in line


def test_the_fall_back_hold_keeps_only_the_files_inside_it(macs, monkeypatch):
    """An entry of the hold goes once it lapses, at the next fall back or
    look, so the map holds only the files that fell back within it."""
    from gmlx.cluster import prepare

    splits = macs.alpha.splits
    now = [1000.0]
    monkeypatch.setattr(splits, "_clock", lambda: now[0])

    def fell_back(i):
        p = prepare.Prepared(splits, f"/m/model-{i}.gguf", "auto", None)
        p.identity = f"{i:064x}"
        splits._begin(p)
        p.fall_back("3.0 GB short")
        p.close()
    for i in range(5):
        fell_back(i)
    assert len(splits._held) == 5
    now[0] += prepare.FALL_BACK_HOLD_S
    fell_back(5)
    assert list(splits._held) == [f"{5:064x}"]
    now[0] += prepare.FALL_BACK_HOLD_S
    assert not splits.held_back(prepare.Prepared(splits, macs.path, "auto", None))
    assert splits._held == {}


# H5: spawn_preload_warm waits until prepare_cluster's lifespan attaches
# pool.splits before loading a preloaded/pinned cluster: always model.

def test_preload_warm_waits_for_cluster_lifespan_before_loading(monkeypatch):
    import asyncio
    import contextlib
    import importlib

    from gmlx.serve.patches import cluster as cp
    from gmlx.serve.patches import routes

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    orig_lifespan = app.router.lifespan_context
    pool = SimpleNamespace(splits=None)
    monkeypatch.setattr(
        importlib.import_module("gmlx._vendor.mlx_vlm.server"),
        "_kq_residency_pool", pool, raising=False,
    )
    started = threading.Event()
    proceed = threading.Event()
    loaded = threading.Event()
    seen: list = []

    def fake_start(cfg, *, live=None):
        started.set()
        assert proceed.wait(30)
        pool.splits = SimpleNamespace(ready=True)

    monkeypatch.setattr(cp, "_enabled", lambda cfg: True)
    monkeypatch.setattr(cp, "_start", fake_start)
    monkeypatch.setattr(cp, "stop_cluster", lambda: None)
    monkeypatch.setattr(cp, "_NODE", None)
    monkeypatch.setattr(cp, "_CFG", None)
    monkeypatch.setattr(cp, "_FOLLOW", None)
    monkeypatch.setattr(routes, "_warm_context_lengths", lambda: None)
    monkeypatch.setattr(
        routes, "_load_resident",
        lambda mid, images=True: (seen.append((mid, pool.splits)), loaded.set()) and None,
    )

    @contextlib.asynccontextmanager
    async def noop_lifespan(a):
        yield

    app.router.lifespan_context = noop_lifespan
    cfg = SimpleNamespace(cluster=SimpleNamespace(enabled=True))
    t = None
    try:
        cp.prepare_cluster(cfg)
        t = routes.spawn_preload_warm("pinned-always", retain=False)

        async def run_lifespan():
            async with app.router.lifespan_context(app):
                assert loaded.wait(30)

        async def drive():
            task = asyncio.create_task(run_lifespan())
            await asyncio.to_thread(started.wait, 30)
            # Preload must still be waiting while cluster startup has not finished.
            assert seen == [] and pool.splits is None
            proceed.set()
            await task

        asyncio.run(drive())
        t.join(30)
        assert not t.is_alive()
        assert len(seen) == 1 and seen[0][0] == "pinned-always" and seen[0][1] is pool.splits
    finally:
        proceed.set()
        cp._READY.set()
        if t is not None and t.is_alive():
            t.join(30)
        app.router.lifespan_context = orig_lifespan


# H7: Split coordinator latches allow_table_hold for tables: memory after _gate
# and _clear_table_step clears any stale guard_resident_wire latch.

def test_split_coordinator_latches_table_hold_for_memory_and_clears_guarded_wire(
        macs, short, monkeypatch):
    from gmlx.serve import residency_build as rb
    from gmlx.stream import table_stream as ts

    m = macs
    ts.guard_resident_wire(m.path, True)
    assert ts.resident_wire_guarded(m.path) is True
    seen: list = []
    real_load_chat = m.alpha.pool._load_chat

    def spy_load_chat(cache_key, model_path, *args, **kwargs):
        seen.append((ts.table_hold_allowed(model_path),
                     ts.resident_wire_guarded(model_path)))
        return real_load_chat(cache_key, model_path, *args, **kwargs)

    monkeypatch.setattr(m.alpha.pool, "_load_chat", spy_load_chat)
    try:
        entry = m.alpha.acquire(
            m.path, Spec(), env={"GMLX_STREAM_PLE": "memory"})
        assert entry.split is not None
        assert seen == [(True, False)]
        assert ts.table_hold_allowed(m.path) is False
        assert ts.resident_wire_guarded(m.path) is False
    finally:
        rb._clear_table_step(m.path)


def test_concurrent_cold_split_acquires_coalesce_on_cache_key(macs, short, monkeypatch):
    m = macs
    entered = threading.Event()
    release = threading.Event()
    calls: list[int] = []
    real_make = m.alpha.splits.make

    def slow_make(prep, *a, **kw):
        calls.append(1)
        entered.set()
        assert release.wait(30)
        return real_make(prep, *a, **kw)

    monkeypatch.setattr(m.alpha.splits, "make", slow_make)
    results: list = [None, None]
    errors: list[BaseException] = []

    def worker(idx: int):
        try:
            results[idx] = m.alpha.acquire(m.path, Spec())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start()
    assert entered.wait(30)
    # Hook the in-flight cold Event so we know deterministically when t2 waits on it.
    t2_waiting = threading.Event()
    with m.alpha.pool._lock:
        (cold_ev,) = m.alpha.pool._cold_events.values()
    real_wait = cold_ev.wait

    def spy_wait(*a, **k):
        t2_waiting.set()
        return real_wait(*a, **k)

    cold_ev.wait = spy_wait
    t2.start()
    assert t2_waiting.wait(30)
    release.set()
    t1.join(30)
    t2.join(30)
    assert not errors
    assert len(calls) == 1
    assert results[0] is not None and results[0] is results[1]
    assert results[0].split is not None


def test_splits_load_prioritizes_e_coordinator_over_lower_index_peer_error(monkeypatch):
    from gmlx.cluster import hop as hop_mod
    from gmlx.cluster import prepare
    from gmlx.cluster.errors import ClusterRemoteError, Status

    err_room = ClusterRemoteError(Status.E_NO_ROOM, "full", peer="peer1")
    err_coord = ClusterRemoteError(Status.E_COORDINATOR, "already split", peer="peer2")

    def fake_load(link, **kw):
        raise err_room if link.peer == "peer1" else err_coord

    monkeypatch.setattr(hop_mod, "load", fake_load)
    monkeypatch.setattr(hop_mod, "msa_block", lambda path, env=None: None)
    monkeypatch.setattr(hop_mod, "dtype_block", lambda mt, env=None: "float16")
    prep = SimpleNamespace(
        model_path="/fake/tiny.gguf",
        identity="a" * 64,
        vision=None,
        priced=SimpleNamespace(facts={"model_type": "llama"}),
        env={},
        rope=None,
        hops=None,
    )
    remotes = (
        SimpleNamespace(node="peer1", start=2, end=3, kv_bytes=1 << 20),
        SimpleNamespace(node="peer2", start=3, end=4, kv_bytes=1 << 20),
    )
    plan = SimpleNamespace(
        placements=[
            SimpleNamespace(node="alpha", start=0, end=2, kv_bytes=1 << 20),
            *remotes,
        ],
        remote_placements=remotes,
    )
    links = {
        "peer1": SimpleNamespace(peer="peer1", bye=lambda: None),
        "peer2": SimpleNamespace(peer="peer2", bye=lambda: None),
    }
    splits = object.__new__(prepare.Splits)
    got = splits._load(prep, plan, links)
    assert got == ("peer2", err_coord)


def test_local_offer_bytes_respects_budget_and_pinned_busy_models(monkeypatch):
    from gmlx.cluster import placement
    from gmlx.serve.residency_types import SEGMENT_KIND
    from test_residency import GB, make_pool

    monkeypatch.setattr(
        placement, "local_room_bytes",
        lambda budget=None: 100 * GB if budget is None else min(100 * GB, budget),
    )
    _, pool, _ = make_pool(40, {
        "/pinned.gguf": 15, "/idle.gguf": 10, "/seg.gguf": 8, "/m.gguf": 15,
    })
    e_pinned = pool._new_entry(("p", "/pinned.gguf"), "/pinned.gguf", 15 * GB, None)
    e_pinned.pinned = True
    e_idle = pool._new_entry(("i", "/idle.gguf"), "/idle.gguf", 10 * GB, None)
    e_seg = pool._new_entry(
        ("/seg.gguf", None, SEGMENT_KIND, 0, 2, "fp16"), "/seg.gguf", 8 * GB, None,
        kind=SEGMENT_KIND, segment=object(),
    )
    e_seg.busy = 1
    with pool._lock:
        pool._entries[e_pinned.cache_key] = e_pinned
        pool._entries[e_idle.cache_key] = e_idle
        pool._entries[e_seg.cache_key] = e_seg
    # Budget 40 GB minus 15 GB pinned = 25 GB; idle local and peer segment are evictable/drainable.
    assert pool.local_offer_bytes() == 25 * GB
    e_idle.busy = 1
    assert pool.local_offer_bytes() == 15 * GB
    # Unbudgeted pool falls back to local_room_bytes() minus non-evictables.
    pool._budget = 0
    assert pool.local_offer_bytes() == 75 * GB

    # Wire check: pool.acquire -> _acquire_cold -> prep.offer_room = pool.local_offer_bytes()
    # -> Splits.make -> Splits._plan_and_load must pass 25 GB as offers[0].room_bytes (not 100 GB).
    from gmlx.cluster import identity as id_mod
    from gmlx.cluster import prepare
    from gmlx.cluster import profile as prof_mod
    from gmlx.config import ClusterCfg, ModelClusterCfg

    pool._budget = 40 * GB
    e_idle.busy = 0
    assert pool.local_offer_bytes() == 25 * GB
    seen_offers: list = []

    class _FakeSplits(prepare.Splits):
        def __init__(self):
            self.ccfg = ClusterCfg(name="alpha", port=8790)
            self.name = "alpha"
            self.node_id = "a" * 32
            self.home = SimpleNamespace()
            self._lock = threading.Lock()
            self._claims = {}
            self._held = {}
            self._said = set()

        def _up(self, pins, skipped):
            return [SimpleNamespace(name="beta", node_id="b" * 32)]

        def _reach(self, peer, skipped):
            return (
                SimpleNamespace(bye=lambda: None),
                placement.Offer("beta", 60 * GB, local=False, node_id="b" * 32),
                {},
            )

        def _price_and_load(self, p, short, skipped):
            return self._plan_and_load(p, short, skipped)

        def _load(self, prep, plan, links):
            return None

        def _not_split(self, p):
            pass

    fake_splits = _FakeSplits()
    monkeypatch.setattr(prof_mod, "load", lambda *a, **k: None)
    monkeypatch.setattr(prof_mod, "planner_profile", lambda *a, **k: None)
    monkeypatch.setattr(id_mod, "file_identity", lambda p: "1" * 64)

    def spy_plan_priced(priced, offers, **kw):
        seen_offers.append([o.room_bytes for o in offers])
        return SimpleNamespace(kind=placement.KIND_LOCAL, fits=True, placements=(),
                               reasons=())

    monkeypatch.setattr(placement, "plan_priced", spy_plan_priced)
    prep = prepare.Prepared(
        splits=fake_splits, model_path="/m.gguf", identity="1" * 64,
        policy="always", pins=None,
        priced=SimpleNamespace(costs=(), spec=None, facts={"model_type": "llama"}),
        plan=None,
    )
    monkeypatch.setattr(fake_splits, "prepare", lambda *a, **k: prep)
    pool.splits = fake_splits
    entry = pool.acquire(
        "/m.gguf", None, "auto",
        build_spec=SimpleNamespace(cluster=ModelClusterCfg(split="always")),
    )
    try:
        assert prep.offer_room == 25 * GB
        assert seen_offers and seen_offers[0][0] == 25 * GB
    finally:
        pool.release(entry)


def test_coalesced_cold_waiter_waits_for_slow_load_and_bounds_only_drain_time(monkeypatch):
    from gmlx.serve import residency_pool as rp_mod
    from gmlx.serve import residency_segment as rs_mod
    from test_residency import make_pool

    _, pool, _ = make_pool(40, {"/slow.gguf": 10})

    # R1: A second request waits for an in-flight slow load with no 120 s load
    # timeout (even when drain_wait_s is 0), returning the loaded entry once
    # the first load completes.
    pool.drain_wait_s = 0.0
    cache_key = ("/slow.gguf", None, "auto")
    ev = rp_mod._ColdWait()
    waiting = threading.Event()
    real_wait = ev.wait

    def spy_wait(timeout=None):
        assert timeout is None
        waiting.set()
        return real_wait(timeout)

    ev.wait = spy_wait
    with pool._lock:
        pool._cold_events[cache_key] = ev
    got_box: list = []
    err_box: list = []

    def run_waiter():
        try:
            got_box.append(pool.acquire("/slow.gguf", None, "auto"))
        except BaseException as exc:  # noqa: BLE001
            err_box.append(exc)

    t = threading.Thread(target=run_waiter)
    t.start()
    try:
        assert waiting.wait(10)
        loaded = pool._new_entry(cache_key, "/slow.gguf", 10, None)
        with pool._lock:
            pool._entries[cache_key] = loaded
            pool._cold_events.pop(cache_key, None)
            pool._publish()
        ev.set()
        t.join(10)
        assert not t.is_alive() and not err_box and got_box == [loaded]
    finally:
        with pool._lock:
            pool._cold_events.pop(cache_key, None)
        ev.set()
        for e in got_box:
            pool.release(e)
    pool.evict("/slow.gguf")

    # M2 + R1: Verify drain-time accounting with deterministic monotonic clock.
    pool.drain_wait_s = 120.0
    now = [1000.0]
    monkeypatch.setattr(rp_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(rs_mod.time, "monotonic", lambda: now[0])

    seen_during_make: list = []
    seen_during_cold: list = []
    fake_prep = SimpleNamespace(
        tried=False, policy="always", ready=False, offer_room=None,
        gave_way_to=None,
        splits=SimpleNamespace(
            make=lambda p, short: seen_during_make.append(pool._scope_end())
        ),
        close=lambda: None,
    )
    monkeypatch.setattr(pool, "_prepare_split", lambda *a, **k: fake_prep)
    real_cold_load = pool._cold_load

    def spy_cold_load(*a, **k):
        seen_during_cold.append(pool._scope_end())
        return real_cold_load(*a, **k)

    monkeypatch.setattr(pool, "_cold_load", spy_cold_load)

    # Case A: First load takes 180 s with 0 s drain and fails -> waiter keeps
    # the full 120 s drain budget (weight/make time is never billed as drain).
    ev_slow_fail = rp_mod._ColdWait()

    def slow_fail_no_drain(timeout=None):
        assert timeout is None
        now[0] += 180.0
        with pool._lock:
            pool._cold_events.pop(cache_key, None)
        return True

    ev_slow_fail.wait = slow_fail_no_drain
    with pool._lock:
        pool._cold_events[cache_key] = ev_slow_fail
    entry_a = pool.acquire("/slow.gguf", None, "auto")
    try:
        assert seen_during_make == [None]
        assert seen_during_cold == [1300.0]   # now (1180) + 120 s full drain budget
    finally:
        pool.release(entry_a)
    pool.evict("/slow.gguf")

    # Case B: Waiter arrives AFTER a prior 50 s drain already finished (during
    # subsequent 60 s weight load) and first load fails -> delta is 0 s, so
    # waiter still keeps its full 120 s drain budget.
    seen_during_make.clear()
    seen_during_cold.clear()
    ev_post_drain = rp_mod._ColdWait([(50.0, None)])

    def fail_after_weight_load(timeout=None):
        now[0] += 60.0
        with pool._lock:
            pool._cold_events.pop(cache_key, None)
        return True

    ev_post_drain.wait = fail_after_weight_load
    with pool._lock:
        pool._cold_events[cache_key] = ev_post_drain
    entry_b = pool.acquire("/slow.gguf", None, "auto")
    try:
        assert seen_during_cold == [1360.0]   # now (1240) + 120 s full drain budget
    finally:
        pool.release(entry_b)
    pool.evict("/slow.gguf")

    # Case C: End-to-end M2 path through real _wait_gone inside _deadline_scope:
    # first load spends 120 s in _wait_gone and fails; coalesced waiter inherits
    # that 120 s drain wait and enters _cold_load with 0 s remaining drain budget.
    seen_during_make.clear()
    seen_during_cold.clear()
    t1_in_drain = threading.Event()
    t2_waiting = threading.Event()

    class _SlowGone:
        def wait(self, timeout=None):
            t1_in_drain.set()
            assert t2_waiting.wait(10)
            now[0] += float(timeout or 0.0)
            return False

    call_num = [0]

    def drain_then_fail_first(*a, **k):
        call_num[0] += 1
        seen_during_cold.append(pool._scope_end())
        if call_num[0] == 1:
            pool._wait_gone([SimpleNamespace(gone=_SlowGone())], "slow.gguf", "seg")
            raise RuntimeError("busy after drain")
        return real_cold_load(*a, **k)

    monkeypatch.setattr(pool, "_cold_load", drain_then_fail_first)
    t1_err: list = []
    t2_res: list = []
    t2_err: list = []

    def run_t1():
        try:
            pool.acquire("/slow.gguf", None, "auto")
        except RuntimeError as exc:
            t1_err.append(exc)

    def run_t2():
        try:
            t2_res.append(pool.acquire("/slow.gguf", None, "auto"))
        except BaseException as exc:  # noqa: BLE001
            t2_err.append(exc)

    th1 = threading.Thread(target=run_t1)
    th2 = threading.Thread(target=run_t2)
    th1.start()
    try:
        assert t1_in_drain.wait(10)
        with pool._lock:
            (live_ev,) = pool._cold_events.values()
        real_live_wait = live_ev.wait

        def spy_live_wait(timeout=None):
            assert timeout is None
            t2_waiting.set()
            return real_live_wait(timeout)

        live_ev.wait = spy_live_wait
        th2.start()
        th1.join(10)
        th2.join(10)
        assert not th1.is_alive() and not th2.is_alive()
        assert len(t1_err) == 1 and not t2_err and len(t2_res) == 1
        # T1 started at 1240 (deadline 1360) and spent 120 s in _wait_gone;
        # T2 enters _cold_load at 1360 with 0 s left (deadline == 1360).
        assert seen_during_make == [None, None]
        assert seen_during_cold == [1360.0, 1360.0]
    finally:
        t2_waiting.set()
        th1.join(10)
        th2.join(10)
        for e in t2_res:
            pool.release(e)
    pool.evict("/slow.gguf")

    # Case D: _shed_settled also records elapsed wait into _deadline_scope's spent box.
    own_drain: list[tuple[float, float | None]] = [(0.0, None)]
    shed_calls = [0]
    monkeypatch.setattr(pool, "shed_segment_bytes",
                        lambda: 1024 if shed_calls[0] == 0 else 0)
    monkeypatch.setattr(pool, "_shed_stale_in", lambda _now: 120.0)

    def fake_idle_wait(timeout=None):
        shed_calls[0] += 1
        now[0] += 35.0
        return True

    monkeypatch.setattr(pool._idle, "wait", fake_idle_wait)
    with pool._deadline_scope(spent=own_drain):
        pool._shed_settled()
    assert own_drain[0] == (35.0, None)

    # Case E: Mid-drain arrival followed by non-drain load time charges the
    # waiter only the drain slice that elapsed after it arrived (never pre-arrival
    # drain or post-drain weight-load time).
    seen_during_cold.clear()
    now[0] = 2000.0
    t1_mid = threading.Event()
    t2_mid_waiting = threading.Event()

    class _MidDrainGone:
        def wait(self, timeout=None):
            now[0] += 110.0  # 110 s of drain elapses BEFORE T2 arrives
            t1_mid.set()
            assert t2_mid_waiting.wait(10)
            now[0] += 10.0   # 10 s of drain elapses AFTER T2 arrives (total 120 s)
            return False

    mid_call = [0]

    def mid_drain_then_slow_fail(*a, **k):
        mid_call[0] += 1
        seen_during_cold.append(pool._scope_end())
        if mid_call[0] == 1:
            pool._wait_gone([SimpleNamespace(gone=_MidDrainGone())], "slow.gguf", "seg")
            now[0] += 110.0  # 110 s of non-drain load work before failure
            raise RuntimeError("failed after slow load")
        return real_cold_load(*a, **k)

    monkeypatch.setattr(pool, "_cold_load", mid_drain_then_slow_fail)
    e_t1_err: list = []
    e_t2_res: list = []
    e_t2_err: list = []

    def run_e1():
        try:
            pool.acquire("/slow.gguf", None, "auto")
        except RuntimeError as exc:
            e_t1_err.append(exc)

    def run_e2():
        try:
            e_t2_res.append(pool.acquire("/slow.gguf", None, "auto"))
        except BaseException as exc:  # noqa: BLE001
            e_t2_err.append(exc)

    eh1 = threading.Thread(target=run_e1)
    eh2 = threading.Thread(target=run_e2)
    eh1.start()
    try:
        assert t1_mid.wait(10)
        with pool._lock:
            (live_ev2,) = pool._cold_events.values()
        real_live_wait2 = live_ev2.wait

        def spy_live_wait2(timeout=None):
            assert timeout is None
            t2_mid_waiting.set()
            return real_live_wait2(timeout)

        live_ev2.wait = spy_live_wait2
        eh2.start()
        eh1.join(10)
        eh2.join(10)
        assert not eh1.is_alive() and not eh2.is_alive()
        assert len(e_t1_err) == 1 and not e_t2_err and len(e_t2_res) == 1
        # T1 started at 2000 (deadline 2120); T2 arrived at 2110, saw 10 s of
        # drain + 110 s of non-drain load until 2230 -> T2 keeps 110 s (2340).
        assert seen_during_cold == [2120.0, 2340.0]
    finally:
        t2_mid_waiting.set()
        eh1.join(10)
        eh2.join(10)
        for e in e_t2_res:
            pool.release(e)

