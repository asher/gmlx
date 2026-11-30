"""A split model that fails: a hop that breaks takes the entry out, and the
next request plans the split again; a follower out of memory running its
layers fails the tick as a command buffer that ran out of memory, so the
engine's memory ladder takes it and the split stands; and a split's
teardown sends its UNLOADs off the build lock. CPU only: the link is
loopback and the GGUF is minted for the test."""
from __future__ import annotations

import logging
import os
import threading
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cluster.errors import (ClusterLinkError, ClusterMemoryError, ClusterRemoteError,
                                 Status, remote_error)
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.protocol import Op
from gmlx.config import ModelClusterCfg
from gmlx.serve import tick_guard as tg
from gmlx.serve.capacity import DrainDeferred
from split_macs import Mac, Spec, drive, pair_both, segments, whole_logits
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
SHORT = "the measured room is 3.0 GB short"


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("failures") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture
def split(make_node, gguf, monkeypatch):
    """alpha's split of the tiny model over beta, which does not fit alpha."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    monkeypatch.setattr(alpha.pool, "_short_text", lambda gate_bytes, model_path: SHORT)
    entry = alpha.acquire(gguf[0], Spec(cluster=PINNED))
    assert entry.split is not None
    yield SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0], entry=entry)
    alpha.close()
    beta.close()


def test_a_broken_split_is_torn_down_and_planned_again_at_the_next_request(split, caplog):
    s = split
    caplog.set_level(logging.INFO)
    old = s.entry.split
    lst = s.beta.node.listener
    with lst._conns_lock:
        conns = list(lst._conns)
    for conn in conns:
        conn.close()
    with pytest.raises((ClusterLinkError, ClusterRemoteError)):
        drive(old.owner, old.owner.make_cache())
    assert old.broken.startswith("beta: ")
    with pytest.raises(DrainDeferred):
        s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec(cluster=PINNED))
    assert s.entry.gone.wait(60)
    assert (f"cluster: tiny.gguf is torn down and planned again at the next request: "
            f"{old.broken}") in caplog.text
    again = s.alpha.acquire(s.path, Spec(cluster=PINNED))
    assert again is not s.entry and again.split is not None and again.split is not old
    got = drive(again.split.owner, again.split.owner.make_cache())
    for g, w in zip(got, whole_logits(s.path)):
        assert mx.array_equal(g, w)


def test_an_idle_broken_split_is_reaped_pinned_or_not(split, caplog):
    s = split
    caplog.set_level(logging.INFO)
    s.alpha.pool._in_flight_fn = lambda: 0
    s.entry.pinned = True
    s.entry.split.hops[0].broken = "beta: the connection closed"
    assert s.alpha.pool.reap_idle() == [s.path] and s.entry.gone.wait(60)
    assert s.path not in {e.model_path for e in s.alpha.pool._entries.values()}
    assert ("cluster: tiny.gguf is torn down idle and planned again at the next request: "
            "beta: the connection closed") in caplog.text


def test_a_follower_out_of_memory_fails_the_tick_as_a_spoiled_command_buffer(
        split, monkeypatch):
    """The follower's FORWARD runs out of memory: the coordinator's forward
    raises ClusterMemoryError, which the tick guard reads as a command
    buffer that ran out of memory (the local layers ran, so the tick's
    caches are spoiled), and the hop stays whole."""
    s = split
    (seg,) = segments(s.beta)
    host = seg.segment

    def out_of_memory(handle, tensors, keep):
        raise RuntimeError("[metal::malloc] Attempting to allocate 103918075904 bytes")
    monkeypatch.setattr(host, "_forward", out_of_memory)
    model = s.entry.split.owner
    with pytest.raises(ClusterMemoryError) as got:
        drive(model, model.make_cache())
    e = got.value
    assert e.status == Status.E_MEMORY and e.message.startswith("beta: FORWARD: ")
    assert isinstance(e, RuntimeError)
    assert tg.is_memory_error(e) and tg.is_command_buffer_failure(e)
    assert not tg.is_gpu_fault(e) and not tg.is_allocator_refusal(e)
    assert s.entry.split.broken is None


@pytest.mark.parametrize("status", [Status.E_NO_ROOM, Status.E_INTERNAL, Status.E_EVICTED])
def test_a_follower_answer_other_than_out_of_memory_is_no_memory_error(status):
    e = remote_error(status, "beta: no", peer="beta")
    assert type(e) is ClusterRemoteError
    assert not tg.is_memory_error(e) and not tg.is_command_buffer_failure(e)


def test_a_split_teardown_sends_its_unloads_off_the_build_lock(split):
    """beta holds its UNLOAD's reply: alpha's eviction of the split model,
    which runs under its build lock, ends before that reply comes."""
    s = split
    arrived, release, done = threading.Event(), threading.Event(), threading.Event()
    serve = s.beta.hosting._serve

    def held(sess, req):
        arrived.set()
        assert release.wait(60)
        return serve(sess, req)
    s.beta.node.listener.handle(Op.UNLOAD, held)
    old = s.entry.split
    evict = threading.Thread(target=lambda: s.alpha.pool.evict(s.path) and done.set())
    evict.start()
    try:
        assert arrived.wait(30)
        assert done.wait(30) and s.entry.gone.is_set()
        assert old.closed and not old.hops[0].link.closed
    finally:
        release.set()
        evict.join(30)
    closer = [t for t in threading.enumerate() if t.name == "gmlx-split-close"]
    for t in closer:
        t.join(30)
    assert old.hops[0].link.closed
