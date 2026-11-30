"""One coordinator per model: a Mac that coordinates a split of a file,
serves it whole, or is making a split of it with the lower node id answers
a peer's LOAD of it E_COORDINATOR. The peer then loads the model as it
does without a cluster and names that Mac, and never refuses the request.
CPU only: the link is loopback and the GGUF is minted for the test."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import pytest

from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.prepare import Prepared
from gmlx.config import ModelClusterCfg
from split_macs import Mac, Spec, pair_both, segments
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
SHORT = "the measured room is 3.0 GB short"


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


def _short(monkeypatch, *macs):
    """The whole model does not fit these Macs, as the build measures it."""
    for mac in macs:
        monkeypatch.setattr(mac.pool, "_short_text", lambda gate_bytes, model_path: SHORT)


def _loaded_as_today(mac, entry, caplog, line):
    assert entry.split is None and mac.loads[-1].split is None
    assert line in caplog.text


@pytest.mark.parametrize("policy", [None, "always"])
def test_a_second_coordinator_is_answered_e_coordinator_and_loads_as_today(
        macs, monkeypatch, caplog, policy):
    m = macs
    caplog.set_level(logging.INFO)
    _short(monkeypatch, m.alpha, m.beta)
    first = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    assert first.split is not None
    entry = m.beta.acquire(m.path, Spec(cluster=ModelClusterCfg(split=policy, cuts=(2,))))
    _loaded_as_today(m.beta, entry, caplog, "cluster: alpha coordinates a split of tiny.gguf; "
                     "this Mac loads tiny.gguf as it does without a cluster")
    assert segments(m.alpha) == [] and len(segments(m.beta)) == 1


@pytest.mark.parametrize("starts", ["alpha", "beta"])
def test_of_two_macs_that_start_at_once_the_lower_node_id_coordinates(
        macs, monkeypatch, caplog, starts):
    """While one Mac makes a split of the file, the other's LOAD of it
    meets that claim: the Mac of the lower node id is answered as the
    coordinator, so of the two orders exactly one makes the split."""
    m = macs
    caplog.set_level(logging.INFO)
    me, other = (m.alpha, m.beta) if starts == "alpha" else (m.beta, m.alpha)
    _short(monkeypatch, me)
    claim = Prepared(other.splits, m.path, "auto", None)
    other.splits._begin(claim)
    try:
        entry = me.acquire(m.path, Spec(cluster=PINNED))
    finally:
        other.splits._end(claim)
    assert not other.splits.building(m.path)
    if other.splits.node_id < me.splits.node_id:
        _loaded_as_today(me, entry, caplog, f"cluster: {other.node.name} is making a split "
                         "of tiny.gguf; this Mac loads tiny.gguf as it does without a "
                         "cluster")
        assert segments(other) == []
    else:
        assert entry.split is not None and len(segments(other)) == 1


def test_a_request_sent_to_a_thin_coordinators_peer_loads_the_model_whole_there(
        macs, monkeypatch, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    _short(monkeypatch, m.alpha)
    assert m.alpha.acquire(m.path, Spec()).split.plan.thin
    entry = m.beta.acquire(m.path, Spec())
    assert entry.split is None and m.beta.loads[-1].split is None
    assert segments(m.alpha) == []


def test_a_mac_that_serves_the_model_whole_is_named_and_this_mac_loads_it_as_today(
        macs, monkeypatch, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    assert m.beta.acquire(m.path, Spec()).split is None
    _short(monkeypatch, m.alpha)
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED))
    _loaded_as_today(m.alpha, entry, caplog, "cluster: beta serves tiny.gguf whole; this "
                     "Mac loads tiny.gguf as it does without a cluster")
    assert segments(m.beta) == []
