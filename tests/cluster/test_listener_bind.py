"""Where the cluster port listens, a taken port, the accept loop, and the
frames the listener refuses from a peer, before AUTH and after. Every
listener binds loopback on port 0."""
from __future__ import annotations

import errno
import fcntl
import logging
import resource
import secrets
import socket
import sys
import threading

import numpy as np
import pytest

from gmlx.cluster import discovery, identity, pairing
from gmlx.cluster import listener as listener_mod
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.link import Link
from gmlx.cluster.listener import LOOPBACK, PREAUTH_MAX, PREAUTH_PER_SOURCE, Listener, \
    bind_addresses, bind_targets
from gmlx.cluster.transport import IP_BOUND_IF, IPV6_BOUND_IF, ServerSocket, \
    TcpServerSocket, TcpTransport, Transport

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


def test_an_interface_s_sockets_are_bound_to_it():
    assert bind_targets("thunderbolt", bridge="bridge0", addrs_of=_addrs_of) == [
        ("169.254.1.2", "bridge0"), ("fe80::1%bridge0", "bridge0"), (LOOPBACK, None)]
    assert bind_targets("en0", addrs_of=_addrs_of)[0] == ("192.168.1.5", "en0")
    assert bind_targets("10.0.0.7", addrs_of=_addrs_of) == [("10.0.0.7", None),
                                                            (LOOPBACK, None)]


_WILDCARDS = ("0.0.0.0", "::", "[::]", "::0", "0:0:0:0:0:0:0:0", "::%en0", "0", "0.0",
              "0x0", "", " ", "*", "any")


def test_no_setting_binds_a_wildcard():
    for bind in ("thunderbolt", "loopback", "en0", "bridge0"):
        got = bind_addresses(bind, bridge="bridge0", addrs_of=_addrs_of)
        assert not {"0.0.0.0", "::"} & set(got)
    for bind in _WILDCARDS:
        with pytest.raises(ValueError, match="every network of this Mac; use thunderbolt"):
            bind_addresses(bind, bridge="bridge0", addrs_of=_addrs_of)


def test_a_listener_told_to_bind_a_wildcard_stays_off(make_node, caplog):
    lst = Listener(make_node("alpha").home, name="alpha", port=0, bind="0.0.0.0")
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        assert lst.start() is False
    assert not lst.active and lst.addresses == [] and "every network" in lst.refusal
    assert len(caplog.records) == 1


@pytest.mark.parametrize("host", ["0.0.0.0", "::", ""])
def test_a_listener_given_a_wildcard_address_stays_off(make_node, host):
    lst = Listener(make_node("alpha").home, name="alpha", port=0, addresses=[LOOPBACK, host])
    assert lst.start() is False
    assert not lst.active and lst.addresses == [] and "every network" in lst.refusal


@pytest.mark.skipif(sys.platform != "darwin", reason="IP_BOUND_IF is a macOS option")
@pytest.mark.parametrize("host, level, opt", [
    (LOOPBACK, socket.IPPROTO_IP, IP_BOUND_IF), ("::1", socket.IPPROTO_IPV6, IPV6_BOUND_IF)])
def test_a_socket_on_an_interface_is_bound_to_it(host, level, opt):
    server = TcpTransport().listen(host, 0, interface="lo0")
    try:
        assert server._sock.getsockopt(level, opt) == socket.if_nametoindex("lo0")
        conn = TcpTransport().connect(host, server.address[1])
        got = server.accept(threading.Event())
        assert got is not None
        got.close()
        conn.close()
    finally:
        server.close()


def test_accept_takes_a_descriptor_past_1023():
    """The accept wait is a selector, not select(), which refuses a
    descriptor number of FD_SETSIZE or more."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 2048
    if soft < want and hard != resource.RLIM_INFINITY and hard < want:
        pytest.skip(f"the descriptor limit is {hard}")
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    raw = socket.create_server((LOOPBACK, 0))
    try:
        high = socket.socket(fileno=fcntl.fcntl(raw.fileno(), fcntl.F_DUPFD, 1500))
        raw.close()
        assert high.fileno() >= 1500
        server = TcpServerSocket(high)
        client = TcpTransport().connect(LOOPBACK, server.address[1])
        got = server.accept(threading.Event())
        assert got is not None
        got.close()
        client.close()
        server.close()
    finally:
        raw.close()
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


class _BrokenSocket(ServerSocket):
    address = (LOOPBACK, 4321)

    def accept(self, stop):
        raise OSError(errno.EBADF, "Bad file descriptor")

    def close(self):
        pass


class _BrokenTransport(Transport):
    def connect(self, host, port, *, timeout=3.0):
        raise NotImplementedError

    def listen(self, host, port, *, interface=None):
        return _BrokenSocket()


def test_an_accept_loop_that_fails_logs_and_turns_the_listener_off(make_node, caplog):
    lst = Listener(make_node("alpha").home, name="alpha", port=4321,
                   transport=_BrokenTransport(), addresses=[LOOPBACK])
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        assert lst.start()
        for t in lst._threads:
            t.join(30)
    assert not lst.active and "Bad file descriptor" in lst.refusal
    (rec,) = caplog.records
    assert "stopped listening" in rec.getMessage() and rec.exc_info is None
    lst.stop()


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


class _IdleSocket(ServerSocket):
    def __init__(self, host, port):
        self._address = (host, port)

    @property
    def address(self):
        return self._address

    def accept(self, stop):
        stop.wait()
        return None

    def close(self):
        pass


class _TakenPort(Transport):
    """A port held by another process until ``free``; records each listen."""

    def __init__(self):
        self.free = False
        self.listens = []

    def connect(self, host, port, *, timeout=3.0):
        raise NotImplementedError

    def listen(self, host, port, *, interface=None):
        self.listens.append(host)
        if not self.free:
            raise OSError(errno.EADDRINUSE, "Address already in use")
        return _IdleSocket(host, port)


@pytest.mark.parametrize("came_up", [True, False])
def test_a_retried_start_binds_a_bridge_that_came_up_since_its_lookup(make_node,
                                                                     monkeypatch, came_up):
    """A retry binds the addresses an earlier start looked up; once they
    bind, one more lookup finds a bridge that came up since, and the
    listener binds that too."""
    bridge, lookups = [None], []

    def thunderbolt_bridge():
        lookups.append(bridge[0])
        return bridge[0]
    monkeypatch.setattr(discovery, "thunderbolt_bridge", thunderbolt_bridge)
    monkeypatch.setattr(discovery, "interface_addrs", _addrs_of)
    port = _TakenPort()
    lst = Listener(make_node("alpha").home, name="alpha", port=4321, transport=port)
    assert lst.start() is False and port.listens == [LOOPBACK]
    port.free = True
    if came_up:
        bridge[0] = "bridge0"
    try:
        assert lst.start(retry=True)
        assert len(lookups) == 2
        if came_up:
            assert lst.addresses == ["169.254.1.2", "fe80::1%bridge0", LOOPBACK]
            assert port.listens == [LOOPBACK, LOOPBACK, "169.254.1.2", "fe80::1%bridge0",
                                    LOOPBACK]
        else:
            assert lst.addresses == [LOOPBACK] and port.listens == [LOOPBACK, LOOPBACK]
    finally:
        lst.stop()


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


def test_the_hello_reply_names_the_node_and_nothing_more(nodes):
    a, b = nodes
    rogue = _Raw(b.listener.port)
    try:
        rogue.send(_frame(P.Op.HELLO, _hello(a)))
        reply = rogue.frame()
        assert reply.status == Status.OK
        assert set(reply.meta) == {"proto", "node_id", "name", "port", "nonce"}
    finally:
        rogue.close()
    b.settle()


# A peer's malformed input: one log line per connection, never a traceback,
# and the listener goes on serving.

def _frame(op, meta: dict | None = None, *, raw_meta: bytes | None = None, seq: int = 1):
    if raw_meta is None:
        return P.to_bytes(P.Frame(op=op, seq=seq, meta=meta))
    flags = P.Flag.HAS_META if raw_meta else 0
    return P.HEADER.pack(P.MAGIC, P.PROTO, int(op), int(flags), 0, seq, 0, 0, 0,
                         len(raw_meta), 0, 0) + raw_meta


def _hello(node, **over) -> dict:
    return {**identity.hello_fields(node.mine()), "nonce": pairing.new_nonce(),
            "purpose": "link", **over}


class _Raw:
    """A client that writes bytes to the listener and reads its frames."""

    def __init__(self, port):
        self.s = socket.create_connection((LOOPBACK, port), timeout=30)

    def send(self, raw: bytes) -> None:
        self.s.sendall(raw)

    def _take(self, n):
        buf = bytearray()
        while len(buf) < n:
            k = self.s.recv(n - len(buf))
            if not k:
                raise ConnectionResetError("the listener hung up")
            buf += k
        return buf

    def frame(self) -> P.Frame:
        return P.read_frame(self._take)

    def wait_closed(self) -> None:
        try:
            while self.s.recv(65536):
                pass
        except ConnectionResetError:
            pass

    def close(self) -> None:
        self.s.close()


def _hello_then_auth(a, auth_meta):
    """HELLO as ``a``, then one AUTH with ``auth_meta``."""
    def run(rogue):
        rogue.send(_frame(P.Op.HELLO, _hello(a)))
        assert rogue.frame().status == Status.OK
        rogue.send(_frame(P.Op.AUTH, auth_meta, seq=2))
    return run


def _proved_then(a, b, node_meta):
    """The whole handshake as ``a``, with ``node_meta`` as its second AUTH."""
    def run(rogue):
        mine = _hello(a)
        rogue.send(_frame(P.Op.HELLO, mine))
        reply = rogue.frame()
        key = a.home.find("beta").key_bytes()
        mac = pairing.proof(key, "client", mine["nonce"], reply.meta["nonce"],
                            mine["node_id"], reply.meta["node_id"])
        rogue.send(_frame(P.Op.AUTH, {"mac": mac}, seq=2))
        assert rogue.frame().status == Status.OK
        rogue.send(_frame(P.Op.AUTH, node_meta, seq=3))
    return run


def _sends(raw_of):
    return lambda a, b: (lambda rogue: rogue.send(raw_of(a)))


_PREAUTH_INPUTS = {
    "json nested 30000 deep": _sends(
        lambda a: _frame(P.Op.HELLO, raw_meta=b"[" * 30000 + b"]" * 30000)),
    "meta that is not UTF-8": _sends(
        lambda a: _frame(P.Op.HELLO, raw_meta=b'{"name": "\xff"}')),
    "a NaN": _sends(lambda a: _frame(P.Op.HELLO, raw_meta=b'{"proto": NaN}')),
    "a lone surrogate nonce": _sends(lambda a: _frame(P.Op.HELLO, _hello(a, nonce="\ud800"))),
    "a lone surrogate node id": _sends(
        lambda a: _frame(P.Op.HELLO, _hello(a, node_id="\udfff"))),
    "a node id of another form": _sends(
        lambda a: _frame(P.Op.HELLO, _hello(a, node_id="a/../b"))),
    "a name that is a list": _sends(
        lambda a: _frame(P.Op.HELLO, _hello(a, node_id="c" * 32, name=[[["x"]]]))),
    "a protocol that is a string": _sends(lambda a: _frame(P.Op.HELLO, _hello(a, proto="1"))),
    "a non-ASCII mac": lambda a, b: _hello_then_auth(a, {"mac": "\u00e9" * 64}),
    "a short mac": lambda a, b: _hello_then_auth(a, {"mac": "ab"}),
    "a mac that is a number": lambda a, b: _hello_then_auth(a, {"mac": 5}),
    "no node fields": lambda a, b: _proved_then(a, b, {"node": "x"}),
    "node fields of the wrong types": lambda a, b: _proved_then(
        a, b, {"node": {"gmlx": [1], "ram": "lots", "chip": {"a": 1}}}),
    # Control characters in a peer's text never reach the log as such.
    "a name with a forged line": _sends(lambda a: _frame(
        P.Op.HELLO, _hello(a, node_id="d" * 32, name="x\nWARNING forged line"))),
    "a protocol with an escape": _sends(
        lambda a: _frame(P.Op.HELLO, _hello(a, proto="1\x1b[31mred"))),
    "a name with a carriage return": _sends(
        lambda a: _frame(P.Op.HELLO, _hello(a, name="a\rb", proto=P.PROTO + 1))),
    "node fields with a newline": lambda a, b: _proved_then(
        a, b, {"node": {**identity.node_fields(a.mine()), "gmlx": "1\nWARNING forged"}}),
}


@pytest.mark.parametrize("name", list(_PREAUTH_INPUTS))
def test_malformed_handshake_input_logs_one_line(nodes, caplog, name):
    a, b = nodes
    rogue = _Raw(b.listener.port)
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        try:
            _PREAUTH_INPUTS[name](a, b)(rogue)
            rogue.wait_closed()
        finally:
            rogue.close()
        b.settle()
    (rec,) = [r for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert rec.levelno == logging.WARNING and rec.exc_info is None
    assert rec.getMessage().isprintable()
    link = a.link_to(b)
    assert link.ping() >= 0
    link.bye()


def _post_auth_head(op, *, meta_len=0, n_tensors=0, payload_len=0) -> bytes:
    flags = P.Flag.HAS_META if meta_len else 0
    return P.HEADER.pack(P.MAGIC, P.PROTO, int(op), int(flags), n_tensors, 50, 0, 0, 0,
                         meta_len, 0, payload_len)


_SESSION_INPUTS = {
    "meta past the limit": _post_auth_head(P.Op.STAT, meta_len=P.META_MAX + 1),
    "tensors on LOAD": _post_auth_head(P.Op.LOAD, n_tensors=1, payload_len=4),
    # Past every Python's json depth, inside META_MAX.
    "json nested past the parser": _frame(P.Op.STAT,
                                          raw_meta=b"[" * 1_000_000 + b"]" * 1_000_000,
                                          seq=50),
    "a reply where a request belongs": _frame(P.Op.PING | P.REPLY, {}, seq=50),
    "bad magic": b"HTTP/1.1 200 OK\r\n" + b"\0" * 64,
}


@pytest.mark.parametrize("name", list(_SESSION_INPUTS))
def test_malformed_input_after_auth_logs_one_line(nodes, caplog, name):
    a, b = nodes
    link = a.link_to(b)
    assert link.ping() >= 0
    sock = link.conn._sock
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        sock.sendall(_SESSION_INPUTS[name])
        sock.settimeout(30)
        try:
            while sock.recv(65536):
                pass
        except ConnectionResetError:
            pass
        b.settle()
    link.close()
    (rec,) = [r for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert rec.exc_info is None and "\n" not in rec.getMessage()
    again = a.link_to(b)
    assert again.ping() >= 0
    again.bye()


def _hold(port, n):
    return [_Raw(port) for _ in range(n)]


def _is_open(raw) -> bool:
    """True while the listener holds ``raw`` open; it has sent nothing."""
    raw.s.setblocking(False)
    try:
        raw.s.recv(1)
    except BlockingIOError:
        return True
    finally:
        raw.s.settimeout(30)
    return False


def _drop_lines(records):
    return [r.getMessage() for r in records if "waiting in the handshake" in r.getMessage()]


def test_idle_sockets_from_one_address_never_hold_the_port(nodes, caplog, monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        held = _hold(b.listener.port, PREAUTH_MAX)
        link = a.link_to(b)
        assert link.ping() >= 0
        link.bye()
        for r in held[:PREAUTH_MAX - PREAUTH_PER_SOURCE]:
            r.wait_closed()
        for r in held:
            r.close()
        b.settle()
    (line,) = _drop_lines(caplog.records)
    assert line.startswith("cluster: closed 1 connection waiting in the handshake")
    # A closed connection logs nothing of its own; the one still waiting
    # when the test hung up does.
    assert len([r for r in caplog.records if "dropped a connection" in r.getMessage()]) == 1
    assert not b.listener._evicted and not b.listener._preauth


def test_a_full_handshake_table_closes_its_oldest(nodes, monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    monkeypatch.setattr(listener_mod, "PREAUTH_PER_SOURCE", PREAUTH_MAX)
    held = _hold(b.listener.port, PREAUTH_MAX + 1)
    try:
        held[0].wait_closed()
        assert all(_is_open(r) for r in held[1:])
        link = a.link_to(b)
        assert link.ping() >= 0
        link.bye()
        held[1].wait_closed()
    finally:
        for r in held:
            r.close()
    b.settle()


def test_handshake_closes_log_one_line_per_interval_with_a_count(nodes, caplog,
                                                                 monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    now = [1000.0]
    b.listener.clock = lambda: now[0]
    port = b.listener.port
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        held = _hold(port, PREAUTH_PER_SOURCE)
        for i in range(3):
            held.append(_Raw(port))
            held[i].wait_closed()
        now[0] += listener_mod.DROP_LOG_EVERY_S
        held.append(_Raw(port))
        held[3].wait_closed()
        for r in held:
            r.close()
        b.settle()
    lines = _drop_lines(caplog.records)
    assert [ln.split(" waiting")[0] for ln in lines] == [
        "cluster: closed 1 connection", "cluster: closed 3 connections"]
    assert all(ln.isprintable() for ln in lines)


def test_a_connection_with_no_thread_to_serve_it_costs_no_one_their_slot(nodes, caplog,
                                                                         monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    lst = b.listener
    real = lst._start_thread
    starts = []

    def third_fails(t):
        starts.append(t)
        if len(starts) == PREAUTH_PER_SOURCE + 1:
            raise RuntimeError("can't start new thread")
        real(t)
    monkeypatch.setattr(lst, "_start_thread", third_fails)
    b.settle()
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        held = _hold(lst.port, PREAUTH_PER_SOURCE)
        raw = _Raw(lst.port)
        raw.wait_closed()
        raw.close()
    (line,) = _drop_lines(caplog.records)
    assert "no thread to serve it" in line
    assert all(_is_open(r) for r in held)
    with lst._conns_lock:
        assert len(lst._preauth) == PREAUTH_PER_SOURCE and len(lst._conns) == PREAUTH_PER_SOURCE
    for r in held:
        r.close()
    b.settle()
    link = a.link_to(b)
    assert link.ping() >= 0
    link.bye()


def _waiting_for_auth(a, port) -> _Raw:
    """A socket that has sent HELLO as ``a`` and read the reply, so the
    listener waits on it for AUTH."""
    r = _Raw(port)
    r.send(_frame(P.Op.HELLO, _hello(a)))
    assert r.frame().status == Status.OK
    return r


def test_a_socket_that_has_sent_nothing_goes_before_one_in_the_handshake(nodes,
                                                                         monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    port = b.listener.port
    busy = _waiting_for_auth(a, port)
    idle = _Raw(port)
    new = _Raw(port)
    try:
        idle.wait_closed()
        assert _is_open(busy) and _is_open(new)
    finally:
        for r in (busy, idle, new):
            r.close()
    b.settle()


def _until(cond, what: str, limit_s: float = 10.0) -> None:
    import time

    end = time.monotonic() + limit_s
    while not cond():
        if time.monotonic() > end:
            raise AssertionError(f"{what} did not happen in {limit_s:g} s")
        time.sleep(0.02)


def test_sockets_that_sent_bytes_never_close_a_paired_macs_answered_handshake(nodes,
                                                                             monkeypatch):
    """A paired Mac has its HELLO answered; two sockets from its address
    that each send a byte do not close it, and it goes on to prove its
    key."""
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    lst, port = b.listener, b.listener.port
    paired = _Raw(port)
    mine = _hello(a)
    paired.send(_frame(P.Op.HELLO, mine))
    reply = paired.frame()
    assert reply.status == Status.OK
    noisy = _Raw(port)
    noisy.send(b"G")

    def read_by_listener():
        with lst._conns_lock:
            return sum(1 for c in lst._preauth if c.bytes_in) == 2
    _until(read_by_listener, "the listener's read of the byte")
    late = _Raw(port)
    try:
        noisy.wait_closed()
        key = a.home.find("beta").key_bytes()
        paired.send(_frame(P.Op.AUTH, {"mac": pairing.proof(
            key, "client", mine["nonce"], reply.meta["nonce"], mine["node_id"],
            reply.meta["node_id"])}, seq=2))
        assert paired.frame().status == Status.OK
        assert _is_open(late)
    finally:
        for r in (paired, noisy, late):
            r.close()
    b.settle()


def test_a_new_socket_is_closed_when_every_one_its_cap_counts_was_answered(nodes,
                                                                          monkeypatch):
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    port = b.listener.port
    answered = [_waiting_for_auth(a, port) for _ in range(PREAUTH_PER_SOURCE)]
    new = _Raw(port)
    try:
        new.wait_closed()
        assert all(_is_open(r) for r in answered)
    finally:
        for r in (*answered, new):
            r.close()
    b.settle()


def test_one_node_id_cannot_hold_every_answered_slot(nodes, monkeypatch):
    """A node id is no secret: a party naming a paired Mac's id from
    several addresses gets its HELLOs answered, yet only the newest
    PREAUTH_PER_SOURCE of them are kept from being closed, so a new
    connection still finds room."""
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    monkeypatch.setattr(listener_mod, "PREAUTH_MAX", PREAUTH_PER_SOURCE + 1)
    n = iter(range(1000))
    monkeypatch.setattr(listener_mod, "_host_of", lambda peer: f"10.0.0.{next(n)}")
    port = b.listener.port
    answered = [_waiting_for_auth(a, port) for _ in range(PREAUTH_PER_SOURCE + 1)]
    new = _Raw(port)
    try:
        answered[0].wait_closed()
        assert all(_is_open(r) for r in (*answered[1:], new))
    finally:
        for r in (*answered, new):
            r.close()
    b.settle()


def _answered_from_many_addresses(a, b, monkeypatch, hello) -> list:
    """PREAUTH_MAX sockets, each from its own address, whose HELLO (made by
    ``hello``) the listener answered, so each waits for AUTH."""
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    n = iter(range(1000))
    monkeypatch.setattr(listener_mod, "_host_of", lambda peer: f"10.0.0.{next(n)}")
    out = []
    for _ in range(PREAUTH_MAX):
        r = _Raw(b.listener.port)
        out.append(r)
        r.send(_frame(P.Op.HELLO, hello()))
        assert r.frame().status == Status.OK
    return out


def _a_new_socket_finds_room(b, answered) -> None:
    new = _Raw(b.listener.port)
    try:
        answered[0].wait_closed()
        assert all(_is_open(r) for r in (*answered[1:], new))
    finally:
        for r in (*answered, new):
            r.close()
    b.settle()


def test_pairing_hellos_from_many_addresses_cannot_hold_every_slot(nodes, monkeypatch):
    """A pairing HELLO names a node id it makes up. While a pairing waits,
    a party sending one from each of many addresses gets each answered,
    yet a new connection, as the real joiner's, still finds room."""
    a, b = nodes
    monkeypatch.setattr(b.listener, "_pairing_keys", lambda: [(b"k" * 32, None, False)])
    answered = _answered_from_many_addresses(
        a, b, monkeypatch,
        lambda: _hello(a, node_id=secrets.token_hex(16), purpose="pair"))
    _a_new_socket_finds_room(b, answered)


def test_paired_ids_named_from_many_addresses_cannot_hold_every_slot(nodes, monkeypatch):
    """In a cluster of many Macs a party can name a different paired id
    from each address. However many ids it names, a new connection still
    finds room."""
    a, b = nodes
    peer = b.home.find_id(a.mine()["node_id"])
    monkeypatch.setattr(b.home, "find_id", lambda node_id: peer)
    answered = _answered_from_many_addresses(
        a, b, monkeypatch, lambda: _hello(a, node_id=secrets.token_hex(16)))
    _a_new_socket_finds_room(b, answered)


def test_a_proved_link_survives_new_sockets_from_its_address(nodes, monkeypatch):
    """Once its proof verifies, a connection leaves the handshake table:
    two sockets from its address that reach the listener before its
    handshake ends close nothing."""
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    real = identity.version_refusal
    late = []

    def check(mine, theirs, **kw):
        if mine.get("name") == "beta" and not late:
            late.extend(_waiting_for_auth(a, b.listener.port) for _ in range(2))
        return real(mine, theirs, **kw)
    monkeypatch.setattr(identity, "version_refusal", check)
    try:
        link = a.link_to(b)
        assert link.ping() >= 0
        link.bye()
        assert len(late) == 2 and all(_is_open(r) for r in late)
    finally:
        for r in late:
            r.close()
    b.settle()
    assert not b.listener._evicted


def test_refusals_before_a_proof_log_one_line_per_interval_with_a_count(nodes, caplog):
    """A party that never paired, repeating HELLO with random node ids,
    gets each refusal and grows the log by one line an interval; the
    next line counts the ones left out. A paired Mac's link still opens."""
    a, b = nodes
    now = [1000.0]
    b.listener.clock = lambda: now[0]

    def refused_hello():
        rogue = _Raw(b.listener.port)
        try:
            rogue.send(_frame(P.Op.HELLO, _hello(a, node_id=secrets.token_hex(16))))
            assert rogue.frame().status == Status.E_AUTH
            rogue.wait_closed()
        finally:
            rogue.close()
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        for _ in range(5):
            refused_hello()
        b.settle()
        now[0] += listener_mod.DROP_LOG_EVERY_S
        refused_hello()
        b.settle()
    lines = [r.getMessage() for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert len(lines) == 2 and all(ln.startswith("cluster: refused ") for ln in lines)
    assert "other handshake" not in lines[0]
    assert "; 4 other handshakes refused or broken before a proof since the last such " \
           "line went unlogged" in lines[1]
    link = a.link_to(b)
    assert link.ping() >= 0
    link.bye()


def test_a_handshake_broken_after_the_proof_always_logs_its_line(nodes, caplog):
    """A paired Mac whose connection breaks after it proved the key logs
    its line though a refusal before a proof just used the interval's."""
    a, b = nodes
    b.listener.clock = lambda: 1000.0
    rogue = _Raw(b.listener.port)
    try:
        rogue.send(_frame(P.Op.HELLO, _hello(a, node_id=secrets.token_hex(16))))
        assert rogue.frame().status == Status.E_AUTH
        rogue.wait_closed()
    finally:
        rogue.close()
    proved = _Raw(b.listener.port)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        try:
            mine = _hello(a)
            proved.send(_frame(P.Op.HELLO, mine))
            reply = proved.frame()
            key = a.home.find("beta").key_bytes()
            mac = pairing.proof(key, "client", mine["nonce"], reply.meta["nonce"],
                                mine["node_id"], reply.meta["node_id"])
            proved.send(_frame(P.Op.AUTH, {"mac": mac}, seq=2))
            assert proved.frame().status == Status.OK
        finally:
            proved.close()
        b.settle()
    lines = [r.getMessage() for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert any("in the handshake after it proved the key" in ln for ln in lines), lines


# H1: Pre-auth eviction race must not raise KeyError or kill the listener.

def test_saturated_source_fast_exit_keeps_listener_active_and_evicted_clean(nodes, monkeypatch):
    """When two _hello_ok connections exist from one source, a third connection
    that closes immediately (or a direct _make_room after conn left _preauth)
    never raises KeyError, never kills the listener, and leaves _evicted clean."""
    a, b = nodes
    monkeypatch.setattr(listener_mod, "CONTROL_TIMEOUT_S", 60.0)
    lst, port = b.listener, b.listener.port
    answered = [_waiting_for_auth(a, port) for _ in range(PREAUTH_PER_SOURCE)]
    try:
        # Direct guard: _make_room on a connection already removed from _preauth returns None.
        ghost = type("Ghost", (), {"peer": "127.0.0.1:9999", "bytes_in": 0})()
        with lst._conns_lock:
            assert lst._make_room(ghost, "127.0.0.1") is None
            assert ghost not in lst._evicted

        # Real saturated-source rejection on the wire: immediate drop without KeyError.
        for _ in range(5):
            r = _Raw(port)
            r.wait_closed()
            r.close()
        assert lst.active
        assert all(_is_open(r) for r in answered)
        with lst._conns_lock:
            assert not lst._evicted
    finally:
        for r in answered:
            r.close()
    b.settle()
    assert lst.active
    link = a.link_to(b)
    assert link.ping() >= 0
    link.bye()


# M3, M5, M6: Oversize frames check _unpaired(), bracketed IPv6 in bind_targets
# stays an address instead of degrading to loopback, and PairingError from
# self.mine() in _handshake refuses E_AUTH via _refuse_logged without traceback.

def test_bind_targets_normalizes_bracketed_ipv6_addresses():
    assert listener_mod.bind_targets("[::1]") == [("::1", None), ("127.0.0.1", None)]
    assert listener_mod.bind_targets(" [fe80::1%bridge0] ") == [
        ("fe80::1%bridge0", None), ("127.0.0.1", None),
    ]


def test_oversize_frame_revokes_unpaired_session_and_mine_error_refuses_cleanly(
        nodes, monkeypatch, caplog):
    import logging

    a, b = nodes
    # M3: After removing alpha from beta, an oversize frame must revoke with E_AUTH.
    link = a.link_to(b)
    assert link.ping() >= 0
    assert b.home.remove_peer("alpha") is not None
    with b.listener._conns_lock:
        for conn in b.listener._conns:
            conn.payload_room = lambda: 1024
    big = P.Tensor.from_numpy(__import__("numpy").zeros(4096, dtype="uint8"))
    with pytest.raises(ClusterRemoteError) as err:
        link.request(P.Op.FORWARD, tensors=[big])
    assert err.value.status == Status.E_AUTH
    link.close("done")
    b.settle()

    # M6: PairingError in self.mine() refuses E_AUTH without logging a traceback.
    def bad_mine():
        raise pairing.PairingError("corrupt node.json")

    monkeypatch.setattr(b.listener, "mine", bad_mine)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        r = _Raw(b.listener.port)
        try:
            r.send(_frame(P.Op.HELLO, {**a.mine(), "nonce": pairing.new_nonce()}))
            rep = r.frame()
            assert rep.status == Status.E_AUTH
        finally:
            r.close()
    b.settle()
    assert not [rec for rec in caplog.records if rec.exc_info]


# L3, L4, L5: Listener.start closes bound sockets on failure; ClusterHome
# replace_peer captures old atomically and hold_port/release_port lock;
# Listener._next_epoch skips epochs held by active sessions.

def test_listener_start_closes_sockets_on_error_and_next_epoch_skips_active(tmp_path):
    from types import SimpleNamespace

    home = pairing.ClusterHome(tmp_path / "cluster")
    lst = listener_mod.Listener(home, name="alpha", port=0, addresses=[LOOPBACK])

    def boom():
        raise RuntimeError("on_bound failed")

    with pytest.raises(RuntimeError, match="on_bound failed"):
        lst.start(on_bound=boom)
    assert lst._sockets == []
    assert not lst.active

    # L5: _next_epoch must skip epochs held in self._sessions.
    lst._epoch = 0xFFFE
    lst._sessions = {object(): SimpleNamespace(epoch=0xFFFF), object(): SimpleNamespace(epoch=1)}
    assert lst._next_epoch() == 2


def test_pairing_replace_peer_returns_old_and_port_hold_locks(tmp_path, monkeypatch):
    import contextlib
    import time

    home = pairing.ClusterHome(tmp_path / "cluster")
    first = pairing.PeerRecord(node_id="b" * 32, name="beta", key="11" * 32)
    second = pairing.PeerRecord(node_id="b" * 32, name="beta", key="22" * 32)
    stored1, old1 = home.replace_peer(first)
    assert stored1.key == first.key and old1 is None
    stored2, old2 = home.replace_peer(second)
    assert stored2.key == second.key and old2 is not None and old2.key == first.key

    locks = []
    real_locked = home.locked

    @contextlib.contextmanager
    def spy_locked():
        locks.append("enter")
        with real_locked():
            yield

    monkeypatch.setattr(home, "locked", spy_locked)
    home.hold_port(8790, time.time() + 60)
    home.release_port(8790)
    assert len(locks) == 2


def test_wildcard_refusal_and_tcp_listen_reject_none_any_and_unspecified_dns(monkeypatch):
    from gmlx.cluster import discovery, transport as tr

    assert discovery.wildcard_refusal(None) is not None
    assert discovery.wildcard_refusal("ANY") is not None
    assert discovery.wildcard_refusal("Any") is not None
    assert discovery.wildcard_refusal("::ffff:0.0.0.0") is not None
    assert discovery.wildcard_refusal("[::ffff:0.0.0.0]") is not None
    assert discovery.wildcard_refusal("127.0.0.1") is None

    with pytest.raises(ValueError, match="unspecified"):
        tr.TcpTransport().listen(None, 0)
    with pytest.raises(ValueError, match="unspecified"):
        tr.TcpTransport().listen("::ffff:0.0.0.0", 0)

    monkeypatch.setattr(
        tr, "_addrinfo",
        lambda host, port, passive=False: (
            socket.AF_INET, socket.SOCK_STREAM, 0, "", ("0.0.0.0", port)
        ),
    )
    with pytest.raises(ValueError, match="unspecified"):
        tr.TcpTransport().listen("wildcard.example", 0)
