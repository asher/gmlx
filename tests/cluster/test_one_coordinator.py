"""One coordinator per model, by the file's identity: a Mac that
coordinates a split of a file or serves it whole, from any copy under any
name, answers a peer's LOAD of it E_COORDINATOR. Of two Macs making a
split of it at once, the lower node id answers E_COORDINATOR, and the
higher answers the lower's LOAD and gives way, also once the whole load
it made on giving way ended. The Mac that does not coordinate loads the
model as it does without a cluster and names the one that does, and
never refuses the request. A make that ends, refused or
not, leaves no claim. A Mac whose split has started to build is tested
across two processes (test_two_process.py): a build publishes its split
to the engine's thread through a process global, which two pools in one
process share. CPU only: the link is loopback and the GGUF is minted for
the test."""
from __future__ import annotations

import logging
import os
import shutil
import threading
from types import SimpleNamespace

import pytest

from gmlx.cluster.errors import ClusterRefusal
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.prepare import Prepared
from gmlx.config import ModelClusterCfg
from split_macs import Mac, Spec, pair_both, segments, wont_fit
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
ALWAYS = ModelClusterCfg(split="always", cuts=(2,))
TODAY = "; this Mac loads tiny.gguf as it does without a cluster"


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("coordinator") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture
def macs(make_node, gguf):
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    yield SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0])
    alpha.close()
    beta.close()


def _loaded_as_today(mac, entry, caplog, line):
    assert entry.split is None and mac.loads[-1].split is None
    assert line in caplog.text


@pytest.mark.parametrize("policy", [None, "always"])
def test_a_second_coordinator_is_answered_e_coordinator_and_loads_as_today(
        macs, monkeypatch, caplog, policy):
    m = macs
    caplog.set_level(logging.INFO)
    wont_fit(monkeypatch, m.alpha, m.beta)
    first = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert first.split is not None
    entry = m.beta.acquire(m.path, Spec(cluster=ModelClusterCfg(split=policy, cuts=(2,))))
    _loaded_as_today(m.beta, entry, caplog, "cluster: alpha coordinates a split of tiny.gguf; "
                     "this Mac loads tiny.gguf as it does without a cluster")
    assert segments(m.alpha) == [] and len(segments(m.beta)) == 1


@pytest.mark.parametrize("starts", ["alpha", "beta"])
def test_of_two_macs_that_start_at_once_the_lower_node_id_coordinates(
        macs, gguf, monkeypatch, caplog, starts):
    """While one Mac makes a split of the file, the other's LOAD of it
    meets that claim: the Mac of the lower node id is answered as the
    coordinator, and the higher one answers the lower one's LOAD and its
    make gives way, so of the two orders exactly one makes the split."""
    m = macs
    caplog.set_level(logging.INFO)
    me, other = (m.alpha, m.beta) if starts == "alpha" else (m.beta, m.alpha)
    wont_fit(monkeypatch, me)
    claim = Prepared(other.splits, m.path, "auto", None, identity=gguf[1])
    other.splits._begin(claim)
    try:
        entry = me.acquire(m.path, Spec(cluster=PINNED))
    finally:
        other.splits._end(claim)
    assert not other.splits.building(gguf[1])
    if other.splits.node_id < me.splits.node_id:
        _loaded_as_today(me, entry, caplog, f"cluster: {other.node.name} is making a split "
                         f"of tiny.gguf{TODAY}")
        assert segments(other) == [] and claim.yielded is None
    else:
        assert entry.split is not None and len(segments(other)) == 1
        assert claim.yielded == me.node.name


def test_a_request_sent_to_a_thin_coordinators_peer_loads_the_model_whole_there(
        macs, monkeypatch, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    wont_fit(monkeypatch, m.alpha)
    assert m.alpha.acquire(m.path, Spec()).split.plan.thin
    entry = m.beta.acquire(m.path, Spec())
    assert entry.split is None and m.beta.loads[-1].split is None
    assert segments(m.alpha) == []


def test_a_mac_that_serves_the_model_whole_is_named_and_this_mac_loads_it_as_today(
        macs, monkeypatch, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    assert m.beta.acquire(m.path, Spec()).split is None
    wont_fit(monkeypatch, m.alpha)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    _loaded_as_today(m.alpha, entry, caplog, "cluster: beta serves tiny.gguf whole; this "
                     "Mac loads tiny.gguf as it does without a cluster")
    assert segments(m.beta) == []


def _ordered(m):
    """``(lo, hi)``: the Macs of the lower and the higher node id."""
    return tuple(sorted([m.alpha, m.beta], key=lambda x: x.splits.node_id))


def test_a_refused_always_load_leaves_no_claim_to_turn_a_peer_away(macs, gguf,
                                                                    monkeypatch, caplog):
    """The Mac of the lower node id is refused under always, twice: its
    make ends its claim each time, so the other Mac's split of the file
    is answered and made."""
    m = macs
    caplog.set_level(logging.INFO)
    lo, hi = _ordered(m)
    keep = hi.hosting.resolve
    hi.hosting.resolve = lambda identity, name: None
    for _ in range(2):
        with pytest.raises(ClusterRefusal):
            lo.acquire(m.path, Spec(cluster=ALWAYS))
    assert not lo.splits.building(gguf[1])
    hi.hosting.resolve = keep
    wont_fit(monkeypatch, hi)
    entry = hi.acquire(m.path, Spec(cluster=PINNED))
    assert entry.split is not None and len(segments(lo)) == 1
    assert "is making a split" not in caplog.text


@pytest.mark.parametrize("copy", ["same name", "another name"])
def test_a_mac_that_serves_another_copy_whole_is_named(make_node, gguf, tmp_path,
                                                       monkeypatch, caplog, copy):
    """alpha serves the file whole from one copy, and finds another for
    beta's LOAD: a copy of the same name in a folder looked in first, or
    the configured one while it serves a copy under another name. The
    identity is the same, so alpha is named, and holds no segment."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    other = tmp_path / "copy"
    other.mkdir()
    name = "tiny.gguf" if copy == "same name" else "renamed.gguf"
    shutil.copyfile(gguf[0], other / name)
    served = gguf[0] if copy == "same name" else str(other / name)
    alpha, beta = Mac(a, [str(other), folder]), Mac(b, [folder])
    try:
        caplog.set_level(logging.INFO)
        assert alpha.acquire(served, Spec()).split is None
        wont_fit(monkeypatch, beta)
        entry = beta.acquire(gguf[0], Spec(cluster=PINNED))
        _loaded_as_today(beta, entry, caplog, f"cluster: alpha serves tiny.gguf whole{TODAY}")
        assert segments(alpha) == []
    finally:
        alpha.close()
        beta.close()


def _hold_after_make(mac, monkeypatch):
    """Hold ``mac``'s load once its make returns, its hops loaded and its
    claim held, until ``go`` is set."""
    made, go = threading.Event(), threading.Event()
    real = mac.pool._split_incoming

    def held(prep):
        made.set()
        assert go.wait(60)
        return real(prep)

    monkeypatch.setattr(mac.pool, "_split_incoming", held)
    return made, go


def _in_thread(fn):
    box: dict = {}

    def run():
        try:
            box["entry"] = fn()
        except BaseException as e:  # noqa: BLE001 - the test reads it
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


@pytest.mark.parametrize("first", ["higher", "lower"])
def test_of_two_macs_making_the_split_at_once_the_lower_node_id_coordinates(
        macs, monkeypatch, caplog, first):
    """One Mac's make has returned, its hops loaded on the other, when the
    other starts its own. The higher node id gives way, whichever started
    first: it unloads its hops and loads the model as it does without a
    cluster, naming the lower."""
    m = macs
    caplog.set_level(logging.INFO)
    lo, hi = _ordered(m)
    wont_fit(monkeypatch, lo, hi)
    early, late = (hi, lo) if first == "higher" else (lo, hi)
    made, go = _hold_after_make(early, monkeypatch)
    t, box = _in_thread(lambda: early.acquire(m.path, Spec(cluster=PINNED)))
    assert made.wait(60)
    try:
        other = late.acquire(m.path, Spec(cluster=PINNED))
    finally:
        go.set()
        t.join(60)
    assert "error" not in box, box.get("error")
    got = {early.node.name: box["entry"], late.node.name: other}
    assert got[lo.node.name].split is not None and got[hi.node.name].split is None
    _loaded_as_today(hi, got[hi.node.name], caplog,
                     f"cluster: {lo.node.name} is making a split of tiny.gguf{TODAY}")
    assert len(segments(hi)) == 1


def test_two_macs_that_preload_the_model_at_once_make_one_split(macs, monkeypatch):
    """Both Macs load the model at their start, at the same time: exactly
    one coordinates a split of it, and the other loads it whole."""
    m = macs
    wont_fit(monkeypatch, m.alpha, m.beta)
    gate = threading.Barrier(2)

    def load(mac):
        gate.wait(60)
        return mac.acquire(m.path, Spec(cluster=PINNED))

    runs = [_in_thread(lambda mac=mac: load(mac)) for mac in (m.alpha, m.beta)]
    for t, _box in runs:
        t.join(120)
    for _t, box in runs:
        assert "error" not in box, box.get("error")
    split = [box["entry"].split is not None for _t, box in runs]
    assert sorted(split) == [False, True]


def test_a_mac_that_gave_way_and_loaded_whole_answers_the_coordinators_late_load(
        macs, monkeypatch, caplog):
    """The lower node id's LOAD reaches the higher Mac only after that Mac
    took "is making a split" from it and its whole load ended: the whole
    entry it loaded on giving way does not turn the coordinator away, so
    the lower node id makes the split."""
    _gave_way_late(macs, monkeypatch, caplog)


def _gave_way_late(m, monkeypatch, caplog):
    """The race above: ``(lo, hi, hi's whole entry)``."""
    caplog.set_level(logging.INFO)
    lo, hi = _ordered(m)
    wont_fit(monkeypatch, lo, hi)
    held, go = threading.Event(), threading.Event()
    real = hi.hosting._coordinates

    def late(*a, **k):
        if not held.is_set():
            held.set()
            assert go.wait(60)
        return real(*a, **k)

    monkeypatch.setattr(hi.hosting, "_coordinates", late)
    t, box = _in_thread(lambda: lo.acquire(m.path, Spec(cluster=PINNED)))
    assert held.wait(60)
    try:
        whole = hi.acquire(m.path, Spec(cluster=PINNED))
    finally:
        go.set()
        t.join(60)
    assert "error" not in box, box.get("error")
    _loaded_as_today(hi, whole, caplog,
                     f"cluster: {lo.node.name} is making a split of tiny.gguf{TODAY}")
    assert box["entry"].split is not None and len(segments(hi)) == 1
    return lo, hi, whole


def test_a_third_macs_load_meets_the_whole_entry_made_on_giving_way(make_node, gguf,
                                                                    monkeypatch, caplog):
    """The whole entry a Mac loaded on giving way lets only the Mac it gave
    way to through: a third Mac's LOAD of the file is answered that it
    serves it whole, so the third loads it as it does without a cluster."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    m = SimpleNamespace(alpha=Mac(a, [folder]), beta=Mac(b, [folder]), path=gguf[0])
    gamma = None
    try:
        lo, hi, whole = _gave_way_late(m, monkeypatch, caplog)
        assert whole.gave_way_to == lo.splits.node_id
        c = make_node("gamma")
        pair_both(c, hi.node)
        gamma = Mac(c, [folder])
        wont_fit(monkeypatch, gamma)
        entry = gamma.acquire(m.path, Spec(cluster=PINNED))
        _loaded_as_today(gamma, entry, caplog, f"cluster: {hi.node.name} serves tiny.gguf "
                         f"whole{TODAY}")
        assert len(segments(hi)) == 1
    finally:
        for mac in (gamma, m.alpha, m.beta):
            if mac is not None:
                mac.close()


def test_the_whole_entry_a_make_gave_way_to_lets_the_coordinators_next_split_through(
        macs, monkeypatch, caplog):
    """The higher node id's make has its hops on the lower when the lower's
    LOAD reaches it: it gives way and loads the model whole. The lower's
    split later unloads, and its next load meets that whole entry, which
    lets it through, so it splits again."""
    from gmlx.serve.residency_teardown import wait_split_closes

    m = macs
    caplog.set_level(logging.INFO)
    lo, hi = _ordered(m)
    wont_fit(monkeypatch, lo, hi)
    made, go = _hold_after_make(hi, monkeypatch)
    t, box = _in_thread(lambda: hi.acquire(m.path, Spec(cluster=PINNED)))
    assert made.wait(60)
    try:
        first = lo.acquire(m.path, Spec(cluster=PINNED))
    finally:
        go.set()
        t.join(60)
    assert "error" not in box, box.get("error")
    whole = box["entry"]
    assert whole.split is None and whole.gave_way_to == lo.splits.node_id
    assert first.split is not None
    assert lo.pool.evict(m.path) and first.gone.wait(60)
    assert wait_split_closes(60)
    again = lo.acquire(m.path, Spec(cluster=PINNED))
    assert again.split is not None and len(segments(hi)) == 1


def _mint_split_of_links(root, monkeypatch) -> str:
    """The tiny model in three shards, as a Hugging Face cache holds them:
    links by shard name in a snapshot folder into blobs named by etag.
    The first shard's path."""
    import test_loader_api as minter

    real = minter.GGUFWriter
    out = root / "out"
    out.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(minter, "GGUFWriter",
                   lambda path, arch, **kw: real(path, arch, split_max_tensors=16, **kw))
        _mint_tiny_llama(str(out / "tiny.gguf"), q8_0=True, untied=True, layers=4)
    shards = sorted(os.listdir(out))
    assert len(shards) > 1, shards
    blobs, snap = root / "blobs", root / "snapshots" / "rev"
    blobs.mkdir()
    snap.mkdir(parents=True)
    for i, name in enumerate(shards):
        os.replace(out / name, blobs / f"etag{i}")
        (snap / name).symlink_to(blobs / f"etag{i}")
    return str(snap / shards[0])


def test_a_mac_that_serves_a_split_gguf_of_links_whole_is_named_for_another_copy(
        make_node, tmp_path, monkeypatch, caplog):
    """alpha serves a split GGUF whole from a snapshot folder of links, and
    finds another copy of it for beta's LOAD: the identity is read from
    the shards beside the path it serves, not from its first link's
    target, so alpha is named."""
    from gmlx.cluster.identity import file_identity

    served = _mint_split_of_links(tmp_path, monkeypatch)
    folder = os.path.dirname(served)
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in os.listdir(folder):
        shutil.copyfile(os.path.join(folder, name), copy / name)
    name = os.path.basename(served)
    assert file_identity(served) == file_identity(str(copy / name)) != file_identity(
        os.path.realpath(served))
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    alpha, beta = Mac(a, [str(copy), folder]), Mac(b, [str(copy)])
    try:
        caplog.set_level(logging.INFO)
        assert alpha.acquire(served, Spec()).split is None
        wont_fit(monkeypatch, beta)
        entry = beta.acquire(str(copy / name), Spec(cluster=PINNED))
        _loaded_as_today(beta, entry, caplog, f"cluster: alpha serves {name} whole; this Mac "
                         f"loads {name} as it does without a cluster")
        assert segments(alpha) == []
    finally:
        alpha.close()
        beta.close()
