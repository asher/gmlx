"""A pairing that changes while links are open, and the links one paired
Mac may hold. Every listener binds loopback on port 0."""
from __future__ import annotations

import time

import pytest

from gmlx.cluster import listener as listener_mod
from gmlx.cluster import pairing
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status


def _until(cond, what: str, limit_s: float = 10.0) -> None:
    end = time.monotonic() + limit_s
    while not cond():
        if time.monotonic() > end:
            raise AssertionError(f"{what} did not happen in {limit_s:g} s")
        time.sleep(0.02)


def test_a_mac_removed_on_the_listening_side_loses_every_link_with_no_restart(nodes):
    """beta removes alpha while two of alpha's links are open: the next
    request on one is refused E_AUTH, and the idle one is hung up."""
    a, b = nodes
    busy, idle = a.link_to(b), a.link_to(b)
    assert busy.ping() >= 0 and idle.ping() >= 0
    assert b.home.remove_peer("alpha") is not None
    with pytest.raises(ClusterRemoteError) as e:
        busy.ping()
    assert e.value.status == Status.E_AUTH
    assert "beta no longer pairs with this Mac: alpha was removed from the pairing " \
           "store" in str(e.value)
    assert busy.closed
    _until(idle.ended, "the idle link's end")
    b.settle()
    assert not b.listener._sessions


def test_a_mac_paired_again_with_a_new_key_loses_the_links_of_the_old_one(nodes):
    a, b = nodes
    link = a.link_to(b)
    assert link.ping() >= 0
    rec = b.home.find("alpha")
    rec.key = "11" * 32
    b.home.add_peer(rec)
    with pytest.raises(ClusterRemoteError) as e:
        link.ping()
    assert e.value.status == Status.E_AUTH
    assert "paired again with a new key" in str(e.value)


def test_a_store_change_that_keeps_the_pairing_keeps_the_link(nodes):
    """An address update rewrites peers.json; the key is the same, so the
    link stays."""
    a, b = nodes
    link = a.link_to(b)
    assert link.ping() >= 0
    b.home.update_address(a.home.node_id(), "192.0.2.9", 9)
    for _ in range(3):
        assert link.ping() >= 0
    link.bye()


def test_a_mac_removed_on_the_dialing_side_closes_its_link_at_the_next_look(nodes):
    """alpha removes beta: the link alpha holds reads as ended, as a
    split's check of its hops reads it, and a request on it fails as on a
    closed link."""
    a, b = nodes
    link, other = a.link_to(b), a.link_to(b)
    assert link.ping() >= 0
    assert a.home.remove_peer("beta") is not None
    assert link.ended()
    assert "beta was removed from the pairing store" in link.close_reason
    with pytest.raises(ClusterLinkError, match="the link is closed: beta was removed"):
        link.ping()
    with pytest.raises(ClusterLinkError, match="pair the two Macs again"):
        other.ping()


def test_one_paired_mac_holds_at_most_the_cap_of_links(nodes, monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "SESSIONS_PER_PEER", 2)
    links = [a.link_to(b), a.link_to(b)]
    with pytest.raises(ClusterRemoteError) as e:
        a.link_to(b)
    assert e.value.status == Status.E_BUSY
    assert "beta already holds 2 links from alpha, the most one Mac may hold" in str(e.value)
    assert all(link.ping() >= 0 for link in links)
    links.pop().bye()
    _until(lambda: len(b.listener._sessions) == 1, "the closed link's end")
    links.append(a.link_to(b))
    assert links[-1].ping() >= 0
    for link in links:
        link.bye()
    b.settle()


def test_a_peer_record_keeps_its_key_out_of_its_repr():
    rec = pairing.PeerRecord(node_id="a" * 32, name="studio", key="ab" * 32)
    assert "ab" * 32 not in repr(rec) and "studio" in repr(rec)
