"""Where the cluster port listens, a taken port, and the frames the
listener refuses before AUTH. Every listener binds loopback on port 0."""
from __future__ import annotations

import logging

import numpy as np
import pytest

from gmlx.cluster import discovery
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.link import Link
from gmlx.cluster.listener import LOOPBACK, Listener, bind_addresses
from gmlx.cluster.transport import TcpTransport

_BRIDGE = discovery.InterfaceAddrs(True, ("169.254.1.2",), ("fe80::1%bridge0",))
_WIFI = discovery.InterfaceAddrs(True, ("192.168.1.5",), ("fe80::9%en0",))


def _addrs_of(dev):
    return {"bridge0": _BRIDGE, "en0": _WIFI}.get(dev, discovery.InterfaceAddrs(False, (), ()))


def test_thunderbolt_binds_the_bridge_and_loopback_only():
    got = bind_addresses("thunderbolt", bridge="bridge0", addrs_of=_addrs_of)
    assert got == ["169.254.1.2", "fe80::1%bridge0", LOOPBACK]


def test_no_bridge_binds_loopback_only(monkeypatch):
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: None)
    assert bind_addresses("thunderbolt", addrs_of=_addrs_of) == [LOOPBACK]
    assert bind_addresses("loopback", addrs_of=_addrs_of) == [LOOPBACK]


def test_a_named_interface_or_address_binds_itself_and_loopback():
    assert bind_addresses("en0", addrs_of=_addrs_of) == ["192.168.1.5", "fe80::9%en0",
                                                         LOOPBACK]
    assert bind_addresses("10.0.0.7", addrs_of=_addrs_of) == ["10.0.0.7", LOOPBACK]
    assert bind_addresses("127.0.0.1", addrs_of=_addrs_of) == [LOOPBACK]


def test_no_setting_binds_a_wildcard():
    for bind in ("thunderbolt", "loopback", "en0", "bridge0"):
        got = bind_addresses(bind, bridge="bridge0", addrs_of=_addrs_of)
        assert not {"0.0.0.0", "::"} & set(got)


def test_a_taken_port_logs_once_and_turns_the_cluster_off(make_node, caplog):
    first = make_node("alpha").listen()
    second = Listener(make_node("beta").home, name="beta", port=first.port,
                      addresses=[LOOPBACK])
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        assert second.start() is False
    lines = [r for r in caplog.records if "in use" in r.getMessage()]
    assert len(lines) == 1 and "the cluster is off" in lines[0].getMessage()
    assert not second.active and second.addresses == []
    assert first.active and first.addresses == [LOOPBACK]


def test_a_listener_restarts_on_the_port_it_released(make_node):
    node = make_node("alpha")
    lst = node.listen()
    port = lst.port
    lst.stop()
    again = Listener(node.home, name="alpha", port=port, addresses=[LOOPBACK])
    try:
        assert again.start()
    finally:
        again.stop()


def _raw_link(port):
    return Link(TcpTransport().connect(LOOPBACK, port), peer="test")


def test_the_first_frame_must_be_hello(make_node):
    lst = make_node("beta").listen()
    link = _raw_link(lst.port)
    with pytest.raises(ClusterRemoteError) as e:
        link.request(P.Op.PING, preauth=True)
    assert e.value.status == Status.E_PROTO and link.closed


def test_a_handshake_frame_with_tensors_is_dropped(make_node):
    lst = make_node("beta").listen()
    link = _raw_link(lst.port)
    with pytest.raises(ClusterLinkError):
        link.request(P.Op.HELLO, meta={"node_id": "x", "nonce": "y"}, preauth=True,
                     tensors=[P.Tensor.from_numpy(np.zeros(4, np.uint8))])
    assert link.closed
