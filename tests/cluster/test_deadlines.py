"""The deadlines a split's coordinator keeps beside the link's own per-op
deadlines (test_link.py): a paired Mac that cannot be reached is left out
at once and tried again only after a back-off that doubles from 1 s to
30 s, and two Macs that each coordinate a model on the other both build,
as neither waits for the other while it holds its build lock. CPU only:
the links are loopback and the GGUFs are minted for the test."""
from __future__ import annotations

import math
import os
import threading
from types import SimpleNamespace

import pytest

from gmlx.cluster.prepare import BACKOFF_MAX_S, BACKOFF_S
from gmlx.config import ModelClusterCfg
from split_macs import Mac, Spec, pair_both, segments
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)


@pytest.fixture(scope="module")
def ggufs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("deadlines")
    out = []
    # Two models, not two copies of one: a split is claimed by the file's
    # identity, and a copy's would match.
    for name, extra in (("tiny.gguf", ()), ("other.gguf", ("<x>",))):
        path = str(folder / name)
        _mint_tiny_llama(path, q8_0=True, untied=True, layers=4, extra_tokens=extra)
        out.append(path)
    return out


@pytest.fixture
def macs(make_node, ggufs):
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(ggufs[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    yield SimpleNamespace(alpha=alpha, beta=beta, paths=ggufs)
    alpha.close()
    beta.close()


def test_a_down_peer_is_left_out_at_once_and_tried_again_after_a_doubling_back_off(
        macs):
    m = macs
    splits = m.alpha.splits
    now = [100.0]
    splits._clock = lambda: now[0]
    tries: list = []
    connect = splits.transport.connect
    splits.transport.connect = lambda *a, **k: tries.append(now[0]) or connect(*a, **k)
    peer = m.alpha.node.home.find("beta")
    m.beta.node.listener.stop()

    backs, t = [], now[0]
    for _ in range(7):
        now[0] = t
        skipped: list = []
        assert [p.name for p in splits._up(None, skipped)] == ["beta"] and skipped == []
        assert splits._reach(peer, skipped) is None
        assert skipped[0].startswith("beta is left out: down (")
        back = splits._down["beta"][2]
        backs.append(back)
        # Inside the back-off the Mac is left out with no connect, saying
        # when it is tried again.
        now[0] = t + back / 2
        skipped = []
        assert splits._up(None, skipped) == []
        assert skipped == [f"beta is left out: down ({splits._down['beta'][1]}), tried "
                           f"again in {math.ceil(back / 2)} s"]
        t += back
    assert backs == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert BACKOFF_S == 1.0 and BACKOFF_MAX_S == 30.0
    assert len(tries) == 7

    # Up again, at its address, once its back-off has run: reached, and
    # no longer left out.
    lst = m.beta.node.listen()
    m.alpha.node.home.update_address(peer.node_id, "127.0.0.1", lst.port)
    now[0] = t
    got = splits._reach(m.alpha.node.home.find("beta"), [])
    assert got is not None and "beta" not in splits._down
    got[0].bye()


def test_two_macs_that_each_coordinate_a_model_on_the_other_both_build(macs):
    """Each Mac's LOADs reach the other while that Mac makes its own split:
    neither holds its build lock while it waits, so each follower builds
    its segment under a build lock that is free."""
    m = macs
    always = Spec(cluster=ModelClusterCfg(split="always", cuts=(2,)))
    both = threading.Barrier(2, timeout=60)
    for mac in (m.alpha, m.beta):
        load = mac.splits._load

        def met(prep, plan, links, _load=load):
            both.wait()
            return _load(prep, plan, links)
        mac.splits._load = met
    got: dict = {}

    def run(mac, path):
        try:
            got[mac.node.name] = mac.acquire(path, always)
        except BaseException as e:  # noqa: BLE001 - to the assert
            got[mac.node.name] = e
    threads = [threading.Thread(target=run, args=(m.alpha, m.paths[0])),
               threading.Thread(target=run, args=(m.beta, m.paths[1]))]
    for th in threads:
        th.start()
    for th in threads:
        th.join(120)
        assert not th.is_alive()
    assert got["alpha"].split is not None and got["beta"].split is not None
    assert [s.model_path for s in segments(m.beta)] == [m.paths[0]]
    assert [s.model_path for s in segments(m.alpha)] == [m.paths[1]]


# Low: an expired peer back-off older than BACKOFF_MAX_S resets to BACKOFF_S
# so an isolated failure much later does not jump straight to BACKOFF_MAX_S.

def test_stale_peer_backoff_resets_after_long_idle(macs):
    m = macs
    splits = m.alpha.splits
    now = [100.0]
    splits._clock = lambda: now[0]
    peer = m.alpha.node.home.find("beta")
    m.beta.node.listener.stop()

    # Seed a maxed-out back-off that expired hours ago.
    splits._down["beta"] = (now[0] + BACKOFF_MAX_S, "down", BACKOFF_MAX_S)
    now[0] += BACKOFF_MAX_S + BACKOFF_MAX_S + 3600.0
    skipped: list = []
    assert [p.name for p in splits._up(None, skipped)] == ["beta"]
    assert "beta" not in splits._down
    assert splits._reach(peer, skipped) is None
    assert splits._down["beta"][2] == BACKOFF_S
