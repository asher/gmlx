"""The link between two paired nodes over loopback: the handshake, its
refusals, the request lock, CONTINUE frames and the deadlines. The
deadline arithmetic runs on synthetic times. CPU only."""
from __future__ import annotations

import errno
import gc
import logging
import os
import mmap
import queue
import socket
import sys
import threading
import time
import tracemalloc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from gmlx.cluster import identity, pairing
from gmlx.cluster import protocol as P
from gmlx.cluster import listener as listener_mod
from gmlx.cluster import transport
from gmlx.cluster.errors import ClusterFrameTooLarge, ClusterLinkError, ClusterProtocolError, \
    ClusterRemoteError, Status
from gmlx.cluster.link import Deadline, Link, Timeouts, _Clock, deadline_for, open_link, \
    pair_with
from gmlx.cluster.listener import LOOPBACK
from gmlx.cluster.protocol import Flag, Op
from gmlx.cluster.transport import Conn, TcpConn, TcpTransport, Transport


def test_a_paired_link_answers_ping_and_stat(nodes):
    a, b = nodes
    link = a.link_to(b)
    try:
        assert link.ping() >= 0
        stat = link.stat().meta
        assert stat["name"] == "beta" and stat["node_id"] == b.home.node_id()
        assert stat["models"] == [] and stat["segments"] == []
        assert link.remote["node_id"] == b.home.node_id()
        assert link.epoch >= 1
    finally:
        link.bye()
    assert link.closed


def test_a_links_end_hooks_run_while_its_connection_is_still_counted(nodes):
    """A stop, or a wait for every connection, waits for the end hooks of
    the links that ended too: the connection leaves the listener's tables
    after its hooks."""
    a, b = nodes
    entered, gate = threading.Event(), threading.Event()

    def ender(s):
        entered.set()
        gate.wait(30)
    b.listener.on_session_end(ender)
    link = a.link_to(b)
    link.ping()
    link.bye()
    try:
        assert entered.wait(30)
        with b.listener._conns_lock:
            threads = list(b.listener._conns.values())
        assert len(threads) == 1 and threads[0].is_alive()
    finally:
        gate.set()
    b.settle()
    with b.listener._conns_lock:
        assert not b.listener._conns


def test_requests_from_two_threads_each_get_their_own_reply(nodes):
    a, b = nodes
    b.listener.handle(Op.LEDGER, lambda s, req: req.reply(meta={"i": req.meta["i"]}))
    link = a.link_to(b)
    bad = []

    def run(base):
        for i in range(base, base + 40):
            if link.request(Op.LEDGER, meta={"i": i}).meta["i"] != i:
                bad.append(i)
    threads = [threading.Thread(target=run, args=(k * 1000,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    link.bye()
    assert bad == []


def test_continue_frames_reach_the_caller_and_keep_the_request(nodes):
    a, b = nodes

    def slow_load(s, req):
        for n in (10, 20, 30):
            s.conn.send(P.continue_frame(req, P.STATE_LOADING, n), deadline=None)
        return req.reply(meta={"done": True})
    b.listener.handle(Op.LOAD, slow_load)
    seen = []
    link = a.link_to(b)
    reply = link.request(Op.LOAD, on_continue=lambda st, n: seen.append((st, n)))
    link.bye()
    assert reply.meta == {"done": True}
    assert seen == [("loading", 10), ("loading", 20), ("loading", 30)]


def test_a_missed_deadline_raises_and_closes_the_link(nodes):
    a, b = nodes
    release = threading.Event()
    b.listener.handle(Op.FORWARD, lambda s, req: (release.wait(30), req.reply())[1])
    link = a.link_to(b)
    try:
        with pytest.raises(ClusterLinkError, match="FORWARD"):
            link.request(Op.FORWARD, deadline=Deadline.fixed(0.2))
        assert link.closed
        with pytest.raises(ClusterLinkError, match="closed"):
            link.ping()
    finally:
        release.set()


def test_a_remote_status_raises_and_only_closing_ones_close(nodes):
    a, b = nodes
    b.listener.handle(Op.UNLOAD, lambda s, req: req.reply(
        status=Status(req.meta["status"]), meta={"error": "no"}))
    link = a.link_to(b)
    with pytest.raises(ClusterRemoteError) as e:
        link.request(Op.UNLOAD, meta={"status": int(Status.E_BUSY)})
    assert e.value.status == Status.E_BUSY and not link.closed
    with pytest.raises(ClusterRemoteError) as e:
        link.request(Op.UNLOAD, meta={"status": int(Status.E_EVICTED)})
    assert e.value.status == Status.E_EVICTED and link.closed


def test_draining_on_a_reply_marks_the_link(nodes):
    a, b = nodes
    b.listener.handle(Op.LEDGER, lambda s, req: req.reply(flags=Flag.DRAINING))
    link = a.link_to(b)
    link.request(Op.LEDGER)
    assert link.draining
    link.ping()
    assert link.draining
    link.bye()


def test_queued_frees_go_out_ahead_of_the_next_request(nodes):
    a, b = nodes
    freed = []
    b.listener.handle(Op.CACHE_FREE, lambda s, req: freed.append(req.handle))
    b.listener.handle(Op.LEDGER, lambda s, req: req.reply(meta={"freed": list(freed)}))
    link = a.link_to(b)
    link.queue_free(P.make_handle(1, 5))
    link.queue_free(P.make_handle(1, 6))
    assert link.pending_frees() == 2
    reply = link.request(Op.LEDGER)
    link.bye()
    assert reply.meta["freed"] == [P.make_handle(1, 5), P.make_handle(1, 6)]


def test_an_op_nobody_serves_is_refused_and_the_link_stays(nodes):
    a, b = nodes
    link = a.link_to(b)
    with pytest.raises(ClusterRemoteError, match="not served"):
        link.request(Op.CACHE_TRIM)
    assert link.ping() >= 0
    link.bye()


def test_a_wrong_key_is_refused_at_auth(nodes):
    a, b = nodes
    rec = a.home.find("beta")
    rec.key = "11" * 32
    a.home.add_peer(rec)
    with pytest.raises(ClusterRemoteError, match="key does not match") as e:
        a.link_to(b)
    assert e.value.status == Status.E_AUTH


def test_an_unpaired_node_is_refused(nodes, make_node):
    a, b = nodes
    c = make_node("gamma")
    c.home.add_peer(a.home.find("beta"))       # a stolen record, not a pairing
    with pytest.raises(ClusterRemoteError, match="not paired") as e:
        c.link_to(b)
    assert e.value.status == Status.E_AUTH


def test_another_node_at_the_address_is_refused(nodes):
    a, b = nodes
    rec = a.home.remove_peer(b.home.node_id())
    rec.node_id = "f" * 32
    a.home.add_peer(rec)
    with pytest.raises(ClusterRemoteError, match="not the paired"):
        a.link_to(b)


@pytest.mark.parametrize("field, status", [("gmlx", Status.E_VERSION),
                                           ("kq", Status.E_VERSION),
                                           ("source", Status.E_SKEW)])
def test_unequal_versions_and_source_are_refused(nodes, monkeypatch, field, status):
    a, b = nodes
    real = a.mine

    monkeypatch.setattr(a, "mine", lambda port=0: {**real(port), field: "other"})
    with pytest.raises(ClusterRemoteError) as e:
        a.link_to(b)
    assert e.value.status == status
    assert "alpha" in e.value.message and "beta" in e.value.message


def test_skew_links_when_allowed(nodes, monkeypatch):
    a, b = nodes
    real = a.mine
    monkeypatch.setattr(a, "mine", lambda port=0: {**real(port), "source": "other"})
    monkeypatch.setenv("GMLX_CLUSTER_ALLOW_SKEW", "1")
    link = a.link_to(b)
    assert link.ping() >= 0
    link.bye()


class _ScriptConn(Conn):
    """A connection that answers each send with the next scripted frame."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self._closed = False

    def send(self, frame, *, deadline):
        self.sent.append(frame)

    def recv(self, *, deadline, preauth=False):
        make = self.replies.pop(0)
        return make(self.sent[-1])

    def close(self):
        self._closed = True

    @property
    def closed(self):
        return self._closed


def test_a_reply_out_of_order_closes_the_link():
    conn = _ScriptConn([lambda req: P.Frame(op=req.op | P.REPLY, seq=req.seq + 1)])
    link = Link(conn, peer="beta")
    with pytest.raises(ClusterProtocolError, match="seq"):
        link.request(Op.PING)
    assert link.closed


def test_a_reply_to_another_op_closes_the_link():
    conn = _ScriptConn([lambda req: P.Frame(op=Op.STAT | P.REPLY, seq=req.seq)])
    link = Link(conn, peer="beta")
    with pytest.raises(ClusterProtocolError, match="STAT reply"):
        link.request(Op.PING)
    assert link.closed


# The deadline table, on synthetic times.

def _clock(op, **t) -> _Clock:
    return _Clock(deadline_for(op, Timeouts(**t)), 0.0)


def test_control_ops_get_five_seconds():
    for op in (Op.HELLO, Op.AUTH, Op.PING, Op.STAT, Op.BYE):
        assert _clock(op).due() == 5.0


def test_cache_ops_get_timeout_s():
    assert _clock(Op.CACHE_EXTEND, timeout_s=60).due() == 60.0


def test_a_load_lives_while_its_count_advances():
    c = _clock(Op.LOAD, timeout_s=60, load_queue_timeout_s=600)
    for i, t in enumerate(range(50, 1000, 50)):
        c.on_continue(P.STATE_LOADING, (i + 1) * 100, float(t))
        assert c.due() == t + 60


def test_a_load_whose_count_stalls_fails_at_timeout_s():
    c = _clock(Op.LOAD, timeout_s=60)
    c.on_continue(P.STATE_LOADING, 100, 30.0)
    c.on_continue(P.STATE_LOADING, 100, 60.0)
    c.on_continue(P.STATE_LOADING, 100, 85.0)
    assert c.due() == 90.0
    assert "no progress in 60 s" in c.why(90.0)


def test_a_queued_load_outlives_timeout_s_and_fails_at_the_queue_limit():
    c = _clock(Op.LOAD, timeout_s=60, load_queue_timeout_s=600)
    t = 10.0
    c.on_continue(P.STATE_QUEUED, 0, t)
    while t < 590:
        t += 50
        c.on_continue(P.STATE_QUEUED, 0, t)
        assert c.due() == min(t + 60, 610.0)
    assert "queued" in c.why(610.0)
    c.on_continue(P.STATE_LOADING, 0, 615.0)     # the first loading frame is progress
    assert c.due() == 675.0


def test_a_forward_fails_at_its_total_cap():
    c = _clock(Op.FORWARD, timeout_s=60, forward_timeout_s=300)
    for t in range(40, 300, 40):
        c.on_continue(P.STATE_RUNNING, t, float(t))
    assert c.due() == 300.0
    assert "no reply in 300 s" in c.why(300.0)


def test_two_states_in_turn_are_no_progress():
    """Progress is a count above every one before or a state not seen in
    the request; flipping between two states, or a count that falls and
    climbs back, keeps nothing alive."""
    c = _clock(Op.LOAD, timeout_s=60)
    c.on_continue(P.STATE_LOADING, 100, 10.0)
    c.on_continue(P.STATE_WRITING, 100, 20.0)
    for t, state, n in ((30.0, P.STATE_LOADING, 50), (40.0, P.STATE_WRITING, 100),
                        (50.0, P.STATE_LOADING, 80), (60.0, P.STATE_WRITING, 100),
                        (70.0, P.STATE_LOADING, 100)):
        c.on_continue(state, n, t)
    assert c.due() == 80.0
    assert "no progress in 60 s" in c.why(80.0)
    c.on_continue(P.STATE_RUNNING, 100, 75.0)    # a state not seen before
    assert c.due() == 135.0


def test_the_queue_limit_sums_every_spell_in_the_queue():
    c = _clock(Op.LOAD, timeout_s=60, load_queue_timeout_s=600)
    c.on_continue(P.STATE_QUEUED, 0, 0.0)
    c.on_continue(P.STATE_QUEUED, 0, 50.0)
    c.on_continue(P.STATE_LOADING, 10, 100.0)    # 100 s queued so far
    c.on_continue(P.STATE_LOADING, 20, 150.0)
    c.on_continue(P.STATE_QUEUED, 20, 160.0)     # 500 s of queue left
    for t in range(200, 700, 50):
        c.on_continue(P.STATE_QUEUED, 20, float(t))
        assert c.due() == min(t + 60.0, 660.0)
    assert "queued" in c.why(660.0)


def test_a_load_fails_at_its_total_cap_however_it_progresses():
    assert _clock(Op.FILE_DATA).d.total_s == 3600.0
    c = _clock(Op.LOAD, timeout_s=60, load_timeout_s=1000)
    for i, t in enumerate(range(50, 1000, 50)):
        c.on_continue(P.STATE_LOADING, (i + 1) * 100, float(t))
    assert c.due() == 1000.0
    assert "no reply in 1000 s" in c.why(1000.0)


def test_a_continue_with_a_huge_bad_state_keeps_the_errors_short():
    conn = _ScriptConn([lambda req: P.Frame(op=req.op | P.REPLY, seq=req.seq,
                                            flags=Flag.CONTINUE,
                                            meta={"state": "z" * (3 << 20), "bytes": 1})])
    link = Link(conn, peer="beta")
    with pytest.raises(ClusterProtocolError) as e:
        link.request(Op.FORWARD)
    assert link.closed and len(str(e.value)) < 400 and len(link.close_reason) < 400
    with pytest.raises(ClusterLinkError) as again:
        link.request(Op.PING)
    assert len(str(again.value)) < 500


def test_a_malformed_continue_closes_the_link():
    conn = _ScriptConn([lambda req: P.Frame(op=req.op | P.REPLY, seq=req.seq,
                                            flags=Flag.CONTINUE,
                                            meta={"state": "napping", "bytes": 1})])
    link = Link(conn, peer="beta")
    with pytest.raises(ClusterProtocolError, match="CONTINUE"):
        link.request(Op.LOAD)
    assert link.closed


def test_a_caller_that_gives_up_on_a_continue_closes_the_link():
    conn = _ScriptConn([lambda req: P.continue_frame(req, P.STATE_LOADING, 1)])
    link = Link(conn, peer="beta")

    def give_up(state, nbytes):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        link.request(Op.LOAD, on_continue=give_up)
    assert link.closed and "abandoned" in link.close_reason


class _OneConn(Transport):
    """A transport whose connect hands out one scripted connection."""

    def __init__(self, conn):
        self.conn = conn
        self.calls = 0

    def connect(self, host, port, *, timeout=3.0):
        self.calls += 1
        return self.conn

    def listen(self, host, port, *, interface=None):
        raise NotImplementedError


def _peer(key="00" * 32):
    return pairing.PeerRecord(node_id="b" * 32, name="beta", key=key)


def _mine():
    return {**identity.node_info("a" * 32, "alpha"), "port": 0}


def test_a_hello_refused_with_a_status_that_keeps_links_closes_the_socket():
    conn = _ScriptConn([lambda req: req.reply(status=Status.E_BUSY,
                                              meta={"error": "draining"})])
    with pytest.raises(ClusterRemoteError) as e:
        open_link(_OneConn(conn), "h", 1, peer=_peer(), mine=_mine())
    assert e.value.status == Status.E_BUSY and conn.closed
    (hello,) = conn.sent
    # Before AUTH a node names itself and nothing more.
    assert set(hello.meta) == {"proto", "node_id", "name", "port", "nonce", "purpose"}


@pytest.mark.parametrize("key", ["zz", 1234, None])
def test_a_damaged_stored_key_fails_before_connecting(key):
    """A key that is not hex text, as a hand edit of peers.json leaves it,
    is a damaged key, never a TypeError."""
    t = _OneConn(_ScriptConn([]))
    with pytest.raises(ClusterLinkError, match="damaged.*gmlx cluster remove beta"):
        open_link(t, "h", 1, peer=_peer(key=key), mine=_mine())
    assert t.calls == 0


def test_versions_are_checked_only_after_auth(nodes, make_node, monkeypatch):
    """An unpaired node learns nothing about this one: it is refused at AUTH
    whatever its versions are."""
    a, b = nodes
    c = make_node("gamma")
    c.home.add_peer(a.home.find("beta"))
    real = c.mine
    monkeypatch.setattr(c, "mine", lambda port=0: {**real(port), "gmlx": "other"})
    with pytest.raises(ClusterRemoteError) as e:
        c.link_to(b)
    assert e.value.status == Status.E_AUTH


# The transport's limits, over a socket pair.

def _socket_pair():
    mine, theirs = socket.socketpair()
    return TcpConn(mine, "beta"), theirs


def test_dialed_and_accepted_sockets_find_a_vanished_peer_in_seconds():
    """A follower waits for a request with no deadline, so keepalive is
    what ends a session whose coordinator lost power or its cable; the
    system default probes first after two hours."""
    server = TcpTransport().listen("127.0.0.1", 0)
    got: list = []
    t = threading.Thread(target=lambda: got.append(server.accept(threading.Event())),
                         daemon=True)
    t.start()
    dialed = TcpTransport().connect(*server.address)
    t.join(30)
    accepted = got[0]
    try:
        names = {"TCP_KEEPINTVL": transport.KEEP_INTERVAL_S,
                 "TCP_KEEPCNT": transport.KEEP_COUNT,
                 ("TCP_KEEPALIVE" if sys.platform == "darwin" else "TCP_KEEPIDLE"):
                     transport.KEEP_IDLE_S}
        for conn in (dialed, accepted):
            sock = conn._sock
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
            for name, want in names.items():
                if hasattr(socket, name):
                    assert sock.getsockopt(socket.IPPROTO_TCP, getattr(socket, name)) == want
        assert len(transport._KEEP_OPTS) == 3 or sys.platform not in ("darwin", "linux")
        detect = transport.KEEP_IDLE_S + transport.KEEP_COUNT * transport.KEEP_INTERVAL_S
        assert detect <= 45
    finally:
        dialed.close()
        accepted.close()
        server.close()


def test_a_wait_settimeout_refuses_closes_the_connection():
    conn, other = _socket_pair()
    try:
        with pytest.raises(ClusterLinkError, match="cannot send"):
            conn.send(P.Frame(op=Op.PING, seq=1), deadline=None, stall_s=float("inf"))
        assert conn.closed
    finally:
        other.close()


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0.0, -1.0])
def test_timeouts_take_only_finite_waits_above_zero(bad):
    for key in ("timeout_s", "forward_timeout_s", "load_queue_timeout_s", "load_timeout_s"):
        with pytest.raises(ValueError, match=key):
            Timeouts(**{key: bad})


def test_a_frame_that_stops_midway_fails_at_the_stall_limit():
    conn, other = _socket_pair()
    try:
        other.sendall(P.to_bytes(P.Frame(op=Op.PING, seq=1))[:10])
        with pytest.raises(ClusterLinkError, match="no byte for 0.1 s inside a frame"):
            conn.recv(deadline=None, stall_s=0.1)
        assert conn.closed
    finally:
        other.close()


def test_the_wait_for_a_first_byte_takes_no_stall_limit():
    conn, other = _socket_pair()
    try:
        with pytest.raises(ClusterLinkError, match="no frame before the deadline"):
            conn.recv(deadline=time.monotonic() + 0.5, stall_s=0.05)
    finally:
        other.close()


class _SilentPeerSocket:
    """A socket whose kernel gave up on the peer: keepalive probes or
    resent bytes went unanswered (ETIMEDOUT)."""

    def __init__(self, first: int = 0):
        self.first = first

    def settimeout(self, value):
        pass

    def recv_into(self, buf, n):
        if self.first:
            k, self.first = self.first, 0
            buf[:k] = P.to_bytes(P.Frame(op=Op.PING, seq=1))[:k]
            return k
        raise TimeoutError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))

    def sendmsg(self, bufs):
        raise TimeoutError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))

    def shutdown(self, how):
        pass

    def close(self):
        pass


@pytest.mark.parametrize("first", [0, 10])
def test_a_peer_that_stops_answering_reads_as_gone_not_as_a_deadline(first):
    """A session with no deadline that keepalive ends says the peer
    stopped answering, before a frame and inside one."""
    conn = TcpConn(_SilentPeerSocket(first), "beta")
    with pytest.raises(ClusterLinkError, match="the peer stopped answering") as err:
        conn.recv(deadline=None, stall_s=5.0)
    assert "deadline" not in str(err.value) and "no byte" not in str(err.value)
    assert conn.closed
    conn = TcpConn(_SilentPeerSocket(), "beta")
    with pytest.raises(ClusterLinkError, match="the peer stopped answering"):
        conn.send(P.Frame(op=Op.PING, seq=1), deadline=None)


def test_a_send_the_peer_stops_reading_fails_at_the_stall_limit():
    conn, other = _socket_pair()
    big = P.Frame(op=Op.FORWARD, tensors=[P.Tensor.from_numpy(np.zeros(16 << 20, np.uint8))])
    try:
        with pytest.raises(ClusterLinkError, match="timed out sending"):
            conn.send(big, deadline=None, stall_s=0.1)
        assert conn.closed
    finally:
        other.close()


def _forward_head(nbytes: int, flags: int = 0) -> bytes:
    """A FORWARD header and descriptor that claim one uint8 tensor of
    ``nbytes``."""
    head = P.HEADER.pack(P.MAGIC, P.PROTO, int(Op.FORWARD), int(flags), 1, 1, 0, 0, 0, 0, 0,
                         nbytes)
    return head + P.DESC.pack(int(P.Dtype.UINT8), 1, 0, nbytes, 0, 0, 0, 0, 0, 0)


def test_a_payload_past_free_memory_closes_the_connection():
    conn, other = _socket_pair()
    conn.payload_room = lambda: 1 << 20
    try:
        other.sendall(_forward_head(2 << 20))
        with pytest.raises(ClusterLinkError, match="memory that are free"):
            conn.recv(deadline=None)
        assert conn.closed
    finally:
        other.close()


def _send_beside(sock, data: bytes) -> threading.Thread:
    """Write ``data`` to ``sock`` from a thread, so a frame larger than the
    socket buffer can arrive while the test reads it."""
    t = threading.Thread(target=sock.sendall, args=(data,), daemon=True)
    t.start()
    return t


def test_a_payload_past_free_memory_is_drained_when_asked_and_the_link_stays():
    conn, other = _socket_pair()
    conn.payload_room = lambda: 1 << 20
    big = P.Frame(op=Op.FORWARD, seq=1, meta={"k": "v"},
                  tensors=[P.Tensor.from_numpy(np.ones(2 << 20, np.uint8))])
    sender = _send_beside(other, P.to_bytes(big) + P.to_bytes(P.Frame(op=Op.PING, seq=2)))
    try:
        with pytest.raises(ClusterFrameTooLarge, match="memory that are free") as e:
            conn.recv(deadline=None, stall_s=30, drain_oversize=True)
        assert e.value.header.seq == 1 and not conn.closed
        nxt = conn.recv(deadline=None, stall_s=30)
        assert (nxt.op, nxt.seq) == (Op.PING, 2)
        sender.join(30)
    finally:
        conn.close()
        other.close()


def test_a_large_frame_lands_whole_in_one_mapping():
    conn, other = _socket_pair()
    conn.payload_room = lambda: 1 << 30
    data = np.random.default_rng(7).integers(0, 256, 3 << 20, dtype=np.uint8)
    small = np.arange(16, dtype=np.uint8)
    sent = P.Frame(op=Op.FORWARD, seq=1, tensors=[P.Tensor.from_numpy(data),
                                                  P.Tensor.from_numpy(small)])
    sender = _send_beside(other, P.to_bytes(sent))
    try:
        got = conn.recv(deadline=None, stall_s=30)
        sender.join(30)
        assert np.array_equal(got.tensors[0].numpy(), data)
        assert np.array_equal(got.tensors[1].numpy(), small)
        assert isinstance(got.tensors[0].data.obj, mmap.mmap)
    finally:
        conn.close()
        other.close()


class _Counted:
    """A socket that records the bytes each send and receive call asks for."""

    def __init__(self, sock):
        self.sock, self.asked = sock, []

    def sendmsg(self, bufs):
        self.asked.append(sum(memoryview(b).nbytes for b in bufs))
        return self.sock.sendmsg(bufs)

    def recv_into(self, buf, n=0):
        self.asked.append(n or len(buf))
        return self.sock.recv_into(buf, n)

    def __getattr__(self, name):
        return getattr(self.sock, name)


def test_no_socket_call_moves_more_than_io_max(monkeypatch):
    monkeypatch.setattr(transport, "IO_MAX", 1000)
    mine, theirs = socket.socketpair()
    rx, tx = _Counted(mine), _Counted(theirs)
    conn, peer = TcpConn(rx, "beta"), TcpConn(tx, "alpha")
    conn.payload_room = lambda: 1 << 30
    data = np.random.default_rng(3).integers(0, 256, 50_000, dtype=np.uint8)
    sent = P.Frame(op=Op.FORWARD, seq=1, meta={"k": "v" * 3000},
                   tensors=[P.Tensor.from_numpy(data)])
    t = threading.Thread(target=peer.send, args=(sent,), kwargs={"deadline": None},
                         daemon=True)
    t.start()
    try:
        got = conn.recv(deadline=None, stall_s=30)
        t.join(30)
        assert np.array_equal(got.tensors[0].numpy(), data) and got.meta == sent.meta
        assert max(rx.asked) <= 1000 and max(tx.asked) <= 1000
    finally:
        conn.close()
        peer.close()


def test_a_claimed_payload_costs_only_the_bytes_that_arrive():
    """A header may claim gigabytes; the buffer of that size is a mapping
    whose pages are committed as bytes arrive, so a peer that sends a few
    and hangs up costs no more."""
    conn, other = _socket_pair()
    conn.payload_room = lambda: 1 << 40
    nbytes = 2 * P.DIM_MAX
    head = P.HEADER.pack(P.MAGIC, P.PROTO, int(Op.FORWARD), 0, 1, 1, 0, 0, 0, 0, 0, nbytes)
    other.sendall(head + P.DESC.pack(int(P.Dtype.UINT8), 2, 0, 2, P.DIM_MAX, 0, 0, 0, 0, 0)
                  + b"x" * 100)
    other.close()
    tracemalloc.start()
    try:
        with pytest.raises(ClusterLinkError, match="closed the connection"):
            conn.recv(deadline=None)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 64 << 20 and conn.closed


def test_a_session_that_stops_midway_through_a_frame_is_closed(nodes, caplog):
    a, b = nodes
    b.listener.timeouts = Timeouts(timeout_s=0.2)
    link = a.link_to(b)
    assert link.ping() >= 0
    sock = link.conn._sock
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        sock.sendall(P.to_bytes(P.Frame(op=Op.PING, seq=99))[:10])
        sock.settimeout(30)
        assert sock.recv(1) == b""              # the listener hung up
        b.settle()
    (rec,) = [r for r in caplog.records if "inside a frame" in r.getMessage()]
    assert rec.exc_info is None
    link.close()


def _echo(session, req):
    return req.reply(tensors=req.tensors)


def test_a_request_past_free_memory_gets_e_memory_and_the_link_stays(nodes, caplog,
                                                                       monkeypatch):
    a, b = nodes
    monkeypatch.setattr(transport, "payload_room", lambda: 1 << 20)
    b.listener.handle(Op.FORWARD, _echo)
    link = a.link_to(b)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        with pytest.raises(ClusterRemoteError, match="memory that are free") as e:
            link.request(Op.FORWARD, tensors=[P.Tensor.from_numpy(np.ones(2 << 20, np.uint8))])
    assert e.value.status == Status.E_MEMORY and not link.closed
    (rec,) = [r for r in caplog.records if "E_MEMORY" in r.getMessage()]
    assert rec.levelno == logging.WARNING
    assert link.ping() >= 0
    small = np.arange(64, dtype=np.uint8)
    got = link.request(Op.FORWARD, tensors=[P.Tensor.from_numpy(small)])
    assert np.array_equal(got.tensors[0].numpy(), small)
    link.bye()


def test_a_drained_payload_that_stops_fails_at_the_stall_limit(nodes, caplog, monkeypatch):
    a, b = nodes
    monkeypatch.setattr(transport, "payload_room", lambda: 1 << 20)
    b.listener.timeouts = Timeouts(timeout_s=0.2)
    link = a.link_to(b)
    sock = link.conn._sock
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        sock.sendall(_forward_head(2 << 20) + b"x" * 100)
        sock.settimeout(30)
        assert sock.recv(1) == b""              # the listener hung up
        b.settle()
    (rec,) = [r for r in caplog.records if "inside a frame" in r.getMessage()]
    assert "no byte for 0.2 s" in rec.getMessage()
    assert not [r for r in caplog.records if "E_MEMORY" in r.getMessage()]
    link.close()


def test_listeners_start_on_random_epochs(make_node):
    starts = {listener_mod.Listener(make_node(f"n{i}").home, name=f"n{i}", port=0,
                                    addresses=[LOOPBACK])._epoch for i in range(4)}
    assert len(starts) > 1


def test_only_a_proved_handshake_takes_an_epoch(nodes, make_node):
    a, b = nodes
    before = b.listener._epoch
    c = make_node("gamma")
    c.home.add_peer(a.home.find("beta"))
    with pytest.raises(ClusterRemoteError, match="not paired"):
        c.link_to(b)
    rec = a.home.find("beta")
    good = rec.key
    rec.key = "11" * 32
    a.home.add_peer(rec)
    with pytest.raises(ClusterRemoteError, match="key does not match"):
        a.link_to(b)
    rec.key = good
    a.home.add_peer(rec)
    b.settle()
    link = a.link_to(b)
    assert link.epoch == before % 0xFFFF + 1
    link.bye()


def test_a_no_reply_request_past_free_memory_closes_the_link(nodes, caplog, monkeypatch):
    """No reply could tell the sender, so the listener closes the link at
    the header and reads none of the payload."""
    a, b = nodes
    monkeypatch.setattr(transport, "payload_room", lambda: 1 << 20)
    link = a.link_to(b)
    sock = link.conn._sock
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        sock.sendall(_forward_head(2 << 20, flags=Flag.NO_REPLY))
        sock.settimeout(30)
        assert sock.recv(1) == b""              # the listener hung up
        b.settle()
    (rec,) = [r for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert rec.levelno == logging.WARNING and "reads no reply" in rec.getMessage()
    link.close()


def _take(sock, n):
    buf = bytearray()
    while len(buf) < n:
        k = sock.recv(n - len(buf))
        assert k, "the link hung up"
        buf += k
    return buf


class _Closes(TcpConn):
    """A connection that records the thread of each close."""

    def __init__(self, *args):
        super().__init__(*args)
        self.closers: list[str] = []

    def close(self):
        self.closers.append(threading.current_thread().name)
        super().close()


def test_closing_a_link_from_another_thread_ends_its_request():
    """A reaper closes a link while a request waits on it: the request
    ends on the hang-up, not at its deadline, with the reaper's reason,
    and the thread inside it closes the socket, so no socket closes under
    a waiting receive."""
    mine, other = socket.socketpair()
    conn = _Closes(mine, "beta")
    link = Link(conn, peer="beta")
    got = []

    def ask():
        try:
            link.request(Op.PING, deadline=Deadline(total_s=600))
        except ClusterLinkError as e:
            got.append(e)
    t = threading.Thread(target=ask, daemon=True, name="asker")
    t.start()
    try:
        assert P.read_frame(lambda n: _take(other, n)).op == Op.PING
        link.close("reaped")
        t.join(30)
        assert not t.is_alive()
        (err,) = got
        assert str(err) == "beta: PING: the link is closed: reaped"
        assert link.closed and link.close_reason == "reaped" and conn._sock.fileno() == -1
        assert conn.closers[0] == "asker"
        with pytest.raises(ClusterLinkError, match="^beta: PING: the link is closed: reaped$"):
            link.request(Op.PING)
    finally:
        other.close()


def test_an_accepted_link_local_address_keeps_its_zone():
    index, name = socket.if_nameindex()[0]
    assert transport.peer_name(("fe80::1", 5, 0, index)) == f"[fe80::1%{name}]:5"
    assert transport.peer_name(("::1", 5, 0, 0)) == "[::1]:5"
    assert transport.peer_name(("127.0.0.1", 5)) == "127.0.0.1:5"


_LO0 = "fe80::1%lo0"


def _lo0_answers() -> bool:
    """Whether a byte sent over lo0's link-local address arrives here;
    macOS may hold link-local traffic back from a process that lacks its
    Local Network permission."""
    try:
        fam, kind, proto, _, addr = socket.getaddrinfo(_LO0, 0, type=socket.SOCK_STREAM)[0]
        srv = socket.socket(fam, kind, proto)
    except OSError:
        return False
    with srv:
        try:
            srv.bind(addr)
            srv.listen()
            srv.settimeout(2)
            with socket.socket(fam, kind, proto) as c:
                c.settimeout(2)
                c.connect(socket.getaddrinfo(_LO0, srv.getsockname()[1],
                                             type=socket.SOCK_STREAM)[0][4])
                s, _ = srv.accept()
                with s:
                    s.settimeout(2)
                    c.sendall(b"x")
                    return s.recv(1) == b"x"
        except OSError:
            return False


@pytest.mark.skipif(sys.platform != "darwin", reason="lo0 has fe80::1 on macOS")
def test_a_peer_that_connected_over_link_local_is_reached_at_that_address(make_node):
    if not _lo0_answers():
        pytest.skip("link-local traffic on lo0 does not reach this process")
    a, b = make_node("alpha"), make_node("beta")
    lst_b = listener_mod.Listener(b.home, name="beta", port=0, addresses=[LOOPBACK, _LO0])
    assert lst_b.start()
    b.listener = lst_b
    a.pair_to(b)
    lst_a = listener_mod.Listener(a.home, name="alpha", port=0, addresses=[_LO0])
    assert lst_a.start()
    a.listener = lst_a
    link = open_link(TcpTransport(), _LO0, lst_b.port, peer=a.home.find("beta"),
                     mine=a.mine(port=lst_a.port))
    link.bye()
    b.settle()
    rec = b.home.find("alpha")
    assert (rec.host, rec.port) == (_LO0, lst_a.port)
    back = open_link(TcpTransport(), rec.host, rec.port, peer=rec, mine=b.mine())
    assert back.ping() >= 0
    back.bye()


class _FreeConn(Conn):
    """A connection that takes NO_REPLY frees; ``hold`` blocks each send
    until it is set."""

    def __init__(self, hold=None):
        self.hold = hold
        self.sending = threading.Event()
        self.sent = threading.Event()
        self.frees: list = []
        self._closed = False

    def send(self, frame, *, deadline):
        self.sending.set()
        if self.hold is not None:
            assert self.hold.wait(60)
        self.frees.append(frame.handle)
        self.sent.set()

    def recv(self, *, deadline, preauth=False):
        raise AssertionError("no request rides this link")

    def close(self):
        self._closed = True

    @property
    def closed(self):
        return self._closed


def test_a_slow_peer_holds_up_only_its_own_links_frees():
    release = threading.Event()
    slow_conn, fast_conn = _FreeConn(hold=release), _FreeConn()
    slow, fast = Link(slow_conn, peer="slow"), Link(fast_conn, peer="fast")
    try:
        slow.queue_free(P.make_handle(1, 5))
        assert slow_conn.sending.wait(30)         # its flush is inside the send
        fast.queue_free(P.make_handle(1, 6))
        assert fast_conn.sent.wait(30) and fast_conn.frees == [P.make_handle(1, 6)]
        assert slow_conn.frees == []
    finally:
        release.set()
    assert slow_conn.sent.wait(30) and slow_conn.frees == [P.make_handle(1, 5)]


class _DeadlineConn(_FreeConn):
    def __init__(self):
        super().__init__()
        self.deadlines: list = []

    def send(self, frame, *, deadline):
        self.deadlines.append((frame.op, deadline))
        super().send(frame, deadline=deadline)


def test_bye_and_the_frees_ahead_of_it_go_out_under_the_control_deadline(monkeypatch):
    from gmlx.cluster import link as link_mod

    monkeypatch.setattr(link_mod, "_FLUSHER", link_mod._FreeFlusher())
    conn = _DeadlineConn()
    link = Link(conn, peer="beta")              # timeout_s is 60 s
    link._frees.append(P.make_handle(1, 5))     # queued, no flusher woken
    monkeypatch.setattr(link_mod, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    link.bye()
    assert conn.deadlines == [(Op.CACHE_FREE, 1000.0 + link_mod.CONTROL_TIMEOUT_S),
                              (Op.BYE, 1000.0 + link_mod.CONTROL_TIMEOUT_S)]


def test_frees_on_a_link_a_request_holds_start_no_thread(monkeypatch):
    """A request may hold a link for minutes; the flusher looks again each
    window without starting a thread that would find the link held."""
    from gmlx.cluster import link as link_mod

    flusher = link_mod._FreeFlusher()
    monkeypatch.setattr(link_mod, "_FLUSHER", flusher)
    monkeypatch.setattr(link_mod, "FREE_FLUSH_S", 0.01)
    started, held = [], threading.Semaphore(0)
    real_flush, real_dispatch = flusher._flush, flusher._dispatch
    flusher._flush = lambda link: (started.append(link), real_flush(link))

    def dispatch(due):
        locked = any(link._lock.locked() for link in due)
        real_dispatch(due)
        if locked:
            held.release()
    flusher._dispatch = dispatch
    conn = _FreeConn()
    link = Link(conn, peer="beta")
    with link._held():
        link.queue_free(P.make_handle(1, 5))
        for _ in range(5):                      # five windows that found it held
            assert held.acquire(timeout=30)
        assert started == [] and conn.frees == []
    assert conn.sent.wait(30) and conn.frees == [P.make_handle(1, 5)]
    assert len(started) == 1


class _WatchedQueue:
    """The flusher's queue, counting each wait for a first link."""

    def __init__(self):
        self.q = queue.SimpleQueue()
        self.idle = threading.Semaphore(0)

    def put(self, item):
        self.q.put(item)

    def get(self, timeout=None):
        if timeout is None:
            self.idle.release()
            return self.q.get()
        return self.q.get(timeout=timeout)


def test_a_closed_link_and_its_hop_are_freed_while_the_flusher_waits(monkeypatch):
    """Once a link's frees are sent and its hop unloaded, neither the frees
    thread waiting on its empty queue nor the closed link keeps the link,
    the hop or its ledger alive."""
    from gmlx.cluster import hop as hop_mod
    from gmlx.cluster import link as link_mod

    flusher = link_mod._FreeFlusher()
    flusher._q = watched = _WatchedQueue()
    monkeypatch.setattr(link_mod, "_FLUSHER", flusher)
    monkeypatch.setattr(link_mod, "FREE_FLUSH_S", 0.05)
    conn = _FreeConn()
    link = Link(conn, peer="beta")
    seg = hop_mod.Hop(link, 1, 2, 4)
    link.on_draining = seg.unload
    assert watched.idle.acquire(timeout=30)
    link.queue_free(P.make_handle(1, 5))
    assert conn.sent.wait(30) and conn.frees == [P.make_handle(1, 5)]
    assert watched.idle.acquire(timeout=30)       # waiting again, the window sent
    for t in threading.enumerate():
        if t.name == "gmlx-cluster-frees-beta":
            t.join(30)
    link.close("evicted")                         # as the follower's eviction does
    seg.unload()
    hop_refs = [weakref.ref(seg), weakref.ref(seg.ledger)]
    del seg
    gc.collect()
    assert link.closed and [r() for r in hop_refs] == [None, None]
    link_ref = weakref.ref(link)
    del link
    gc.collect()
    assert link_ref() is None


def test_a_joiner_refuses_a_mac_that_answers_with_its_own_node_id():
    """A pairing whose other side has this Mac's node id, as a Mac paired
    with itself or one whose node.json was copied, is refused on the
    joining side too, before any proof."""
    conn = _ScriptConn([lambda req: req.reply(meta={
        **identity.hello_fields(_mine()), "nonce": pairing.new_nonce()})])
    with pytest.raises(ClusterRemoteError) as e:
        pair_with(_OneConn(conn), "h", 1, "K7QD2MX9PT", mine=_mine())
    assert e.value.status == Status.E_AUTH
    assert e.value.message.startswith("the other side has the node id of alpha: ")
    assert len(conn.sent) == 1 and conn.closed


# M4: TcpTransport.connect iterates all getaddrinfo results when earlier
# addresses refuse connection (e.g. ::1 refused before 127.0.0.1 on macOS).

def test_tcp_connect_falls_back_across_getaddrinfo_results(monkeypatch):
    import socket as _sock

    from gmlx.cluster import transport as tr

    srv = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    accepted: list = []

    def accept_one():
        c, _ = srv.accept()
        accepted.append(c)

    t = threading.Thread(target=accept_one, daemon=True)
    t.start()
    try:
        # First candidate targets IPv6 loopback on srv's IPv4-only port so it
        # gets an immediate OSError (ECONNREFUSED / EADDRNOTAVAIL) without
        # freeing any port for parallel workers, then falls back to 127.0.0.1.
        infos = [
            (_sock.AF_INET6, _sock.SOCK_STREAM, 0, "", ("::1", port, 0, 0)),
            (_sock.AF_INET, _sock.SOCK_STREAM, 0, "", ("127.0.0.1", port)),
        ]
        monkeypatch.setattr(tr, "_addrinfos", lambda host, p, passive=False: infos)
        conn = tr.TcpTransport().connect("localhost", port, timeout=5.0)
        try:
            assert not conn.closed
        finally:
            conn.close()
        t.join(10)
        assert len(accepted) == 1
    finally:
        for c in accepted:
            c.close()
        srv.close()



# L1: TcpConn.send and recv close the socket on BaseException (KeyboardInterrupt)
# so a later link.bye() cannot write onto a half-framed stream.

def test_tcp_conn_closes_on_keyboard_interrupt_in_send_and_recv():
    from gmlx.cluster.transport import TcpConn

    s1, s2 = socket.socketpair()
    try:
        conn = TcpConn(s1, "beta")

        class _InterruptSock:
            def __init__(self, real):
                self._real = real

            def settimeout(self, t):
                self._real.settimeout(t)

            def sendmsg(self, bufs):
                raise KeyboardInterrupt

            def recv_into(self, buf, n):
                raise KeyboardInterrupt

            def shutdown(self, how):
                self._real.shutdown(how)

            def close(self):
                self._real.close()

        conn._sock = _InterruptSock(s1)
        with pytest.raises(KeyboardInterrupt):
            conn.send(P.Frame(op=Op.PING, seq=1), deadline=None)
        assert conn.closed
    finally:
        s1.close()
        s2.close()

    s3, s4 = socket.socketpair()
    try:
        conn2 = TcpConn(s3, "beta")
        conn2._sock = _InterruptSock(s3)
        with pytest.raises(KeyboardInterrupt):
            conn2.recv(deadline=None)
        assert conn2.closed
    finally:
        s3.close()
        s4.close()


def test_tcp_connect_closes_socket_on_keyboard_interrupt(monkeypatch):
    from gmlx.cluster import transport as tr

    closed: list[bool] = []

    class _FakeSock:
        def settimeout(self, t):
            pass

        def connect(self, addr):
            raise KeyboardInterrupt

        def close(self):
            closed.append(True)

    monkeypatch.setattr(
        tr, "_addrinfos",
        lambda host, p, passive=False: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", p))],
    )
    monkeypatch.setattr(tr.socket, "socket", lambda *a, **k: _FakeSock())
    with pytest.raises(KeyboardInterrupt):
        tr.TcpTransport().connect("127.0.0.1", 8790, timeout=5.0)
    assert closed == [True]


# L2: ClusterProtocolError arriving at or past deadline must remain a
# ClusterProtocolError instead of being wrapped into timed_out=True / ClusterNoAnswer.

def test_link_request_preserves_protocol_error_at_deadline(monkeypatch):
    from gmlx.cluster import link as link_mod
    from gmlx.cluster.errors import ClusterNoAnswer

    class _ProtoAtDeadlineConn(Conn):
        closed = False

        def send(self, frame, *, deadline):
            pass

        def recv(self, *, deadline, preauth=False):
            raise ClusterProtocolError("beta: bad magic", peer="beta")

        def close(self):
            self.closed = True

    ticks = iter([100.0, 200.0, 200.0])
    monkeypatch.setattr(link_mod, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    link = Link(_ProtoAtDeadlineConn(), peer="beta")
    with pytest.raises(ClusterProtocolError) as exc:
        link.request(Op.HELLO, deadline=Deadline.fixed(5.0), preauth=True)
    assert not exc.value.timed_out
    assert not isinstance(exc.value, ClusterNoAnswer)


def test_no_reply_ping_stat_closing_status_payload_allowlist_and_mmap_close(nodes, monkeypatch):
    import mmap as _mmap

    from gmlx.cluster import protocol as proto, transport as tr

    a, b = nodes
    b.listener.handle(Op.CACHE_FREE, lambda s, req: req.reply(status=Status.E_PROTO, meta={"error": "bad"}))
    link = a.link_to(b)
    try:
        # NO_REPLY PING and STAT must not emit replies that desync the next request.
        link.conn.send(P.Frame(op=Op.PING, seq=10, flags=P.Flag.NO_REPLY), deadline=None)
        link.conn.send(P.Frame(op=Op.STAT, seq=11, flags=P.Flag.NO_REPLY), deadline=None)
        rtt = link.ping()
        assert isinstance(rtt, float) and rtt >= 0.0
        # A NO_REPLY op returning a CLOSING status (E_PROTO) must close the server session.
        link.conn.send(P.Frame(op=Op.CACHE_FREE, seq=12, flags=P.Flag.NO_REPLY), deadline=None)
        with pytest.raises(ClusterLinkError):
            link.ping()
    finally:
        link.close()

    # Payload allowlist rejects Op.LEDGER and unknown op with payload, and
    # n_tensors=0 with payload_len>0 raises immediate ClusterProtocolError.
    for bad_op in (Op.LEDGER, 200, Op.FILE_DATA | P.REPLY):
        hdr = proto.Header(bad_op, 0, 1, 1, 0, 0, 0, 0, 0, 16)
        with pytest.raises(ClusterProtocolError, match="carries no tensors"):
            proto.check_limits(hdr, payload_room=lambda: 1)
    hdr_zero = proto.Header(Op.FORWARD, 0, 0, 1, 0, 0, 0, 0, 0, 10 ** 9)
    with pytest.raises(ClusterProtocolError, match="0 tensors"):
        proto.check_limits(hdr_zero, payload_room=lambda: 1)

    # Anonymous mmap is closed on _recv_exact error and after read_frame parses body.
    made_mmaps: list = []
    real_mmap = _mmap.mmap

    def track_mmap(fileno, length):
        m = real_mmap(fileno, length)
        made_mmaps.append(m)
        return m

    monkeypatch.setattr(tr.mmap, "mmap", track_mmap)
    s1, s2 = socket.socketpair()
    try:
        conn = tr.TcpConn(s1, "beta")
        s2.close()
        with pytest.raises(ConnectionResetError):
            conn._recv_exact(tr.RECV_CHUNK + 64, deadline=None, stall_s=None, started=[False])
        assert made_mmaps and made_mmaps[-1].closed
    finally:
        s1.close()

    # read_frame closes an mmap body after parse_body succeeds and on parse_body failure.
    meta_bytes = b'{"k":"' + b"x" * 64 + b'"}'
    hdr_bytes = P.HEADER.pack(
        P.MAGIC, P.PROTO, int(Op.PING), int(P.Flag.HAS_META), 0, 1, 0, 0, 0,
        len(meta_bytes), 0, 0,
    )
    body_map = real_mmap(-1, len(meta_bytes))
    body_map.write(meta_bytes)
    chunks = iter([hdr_bytes, body_map])
    frame = proto.read_frame(lambda n: next(chunks))
    assert frame.meta == {"k": "x" * 64}
    assert body_map.closed

    bad_map = real_mmap(-1, 4)
    bad_map.write(b"{bad")
    hdr_bad = P.HEADER.pack(
        P.MAGIC, P.PROTO, int(Op.PING), int(P.Flag.HAS_META), 0, 2, 0, 0, 0, 4, 0, 0,
    )
    chunks_bad = iter([hdr_bad, bad_map])
    with pytest.raises(ClusterProtocolError):
        proto.read_frame(lambda n: next(chunks_bad))
    assert bad_map.closed


# proto_refusal caps large ints and keeps bool distinct from int;
# Listener bounds AUTH #2 in-flight slots and sends epoch=0 for pairing;
# TcpTransport.connect splits timeout across addrinfos and handles bracketed IPv6.

def test_proto_refusal_auth2_cap_pairing_epoch_and_transport_ipv6(nodes, monkeypatch):
    from gmlx.cluster import listener as lst_mod, localnet, pairing, transport as tr

    a, b = nodes

    # proto_refusal: bool is not formatted as int 1, and huge int is bounded.
    mine = {"proto": P.PROTO, "name": "alpha"}
    status_b, msg_b = identity.proto_refusal(mine, {"proto": True, "name": "beta"})
    assert status_b == Status.E_VERSION and "protocol unknown" in msg_b
    status_h, msg_h = identity.proto_refusal(mine, {"proto": 10**500, "name": "beta"})
    assert status_h == Status.E_VERSION and "out-of-range" in msg_h and len(msg_h) < 250

    # Pairing AUTH #1 reply uses epoch=0 and does not advance listener._epoch.
    epoch_before = b.listener._epoch
    code = pairing.new_code()
    b.listener.expect_pairing(pairing.pair_key(code, b.home.node_id()), time.time() + 60)
    pair_conn = tr.TcpTransport().connect("127.0.0.1", b.listener.port)
    try:
        nonce_c = pairing.new_nonce()
        pair_conn.send(P.Frame(op=Op.HELLO, seq=1, meta={
            **a.mine(), "nonce": nonce_c, "purpose": "pair",
        }), deadline=None)
        hello_r = pair_conn.recv(deadline=None)
        assert hello_r.status == Status.OK
        # Wait: pairing with own node_id is refused only if identical; a != b.
        key = pairing.pair_key(code, hello_r.meta["node_id"])
        pair_conn.send(P.Frame(op=Op.AUTH, seq=2, meta={
            "mac": pairing.proof(key, "client", nonce_c, hello_r.meta["nonce"],
                                 a.mine()["node_id"], hello_r.meta["node_id"]),
        }), deadline=None)
        auth1_r = pair_conn.recv(deadline=None)
        assert auth1_r.status == Status.OK and auth1_r.aux == 0
    finally:
        pair_conn.close()
    b.settle()
    assert b.listener._epoch == epoch_before

    # AUTH #2 waiter counts toward SESSIONS_PER_PEER so a peer cannot park extra
    # connections past SESSIONS_PER_PEER while stalling AUTH #2.
    monkeypatch.setattr(lst_mod, "SESSIONS_PER_PEER", 1)
    peer_rec = a.home.find("beta")
    key_ab = peer_rec.key_bytes()
    stalled = tr.TcpTransport().connect("127.0.0.1", b.listener.port)
    try:
        nc = pairing.new_nonce()
        stalled.send(P.Frame(op=Op.HELLO, seq=1, meta={
            **a.mine(), "nonce": nc, "purpose": "link",
        }), deadline=None)
        hr = stalled.recv(deadline=None)
        stalled.send(P.Frame(op=Op.AUTH, seq=2, meta={
            "mac": pairing.proof(key_ab, "client", nc, hr.meta["nonce"],
                                 a.mine()["node_id"], hr.meta["node_id"]),
        }), deadline=None)
        ar = stalled.recv(deadline=None)
        assert ar.status == Status.OK and ar.aux != 0
        # While stalled holds the single slot waiting on AUTH #2, a second link
        # gets E_BUSY.
        with pytest.raises(ClusterRemoteError) as exc:
            a.link_to(b)
        assert exc.value.status == Status.E_BUSY
    finally:
        stalled.close()
    b.settle()

    # TcpTransport.connect splits timeout across multiple addrinfos so a timeout
    # on addr 0 still leaves budget for addr 1.
    timeouts_seen: list[float] = []

    class _FakeSock:
        def __init__(self, idx):
            self.idx = idx

        def settimeout(self, t):
            timeouts_seen.append(t)

        def connect(self, addr):
            if self.idx == 0:
                raise TimeoutError("v6 syn drop")

        def setsockopt(self, *a):
            pass

        def shutdown(self, how):
            pass

        def close(self):
            pass

    sock_i = [0]
    with monkeypatch.context() as mp:
        mp.setattr(tr, "_addrinfos", lambda h, p: [
            (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", p, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", p)),
        ])
        mp.setattr(
            tr.socket, "socket",
            lambda *a: _FakeSock(sock_i.__setitem__(0, sock_i[0] + 1) or sock_i[0] - 1),
        )
        mp.setattr(tr, "_tune", lambda s: None)
        conn = tr.TcpTransport().connect("dual.local", 8790, timeout=4.0)
        assert len(timeouts_seen) == 2
        assert timeouts_seen[0] <= 2.1 and timeouts_seen[1] > 1.0
        conn.close()

    # Bracketed IPv6/IP literals are normalized in format_addr, _addrinfos, listen and link_local.
    assert tr.format_addr("[::1]", 8790) == "[::1]:8790"
    assert localnet.link_local("[fe80::1%bridge0]") is True
    assert localnet.link_local("[::1]") is False
    srv = tr.TcpTransport().listen("[127.0.0.1]", 0)
    try:
        c2 = tr.TcpTransport().connect("[127.0.0.1]", srv.address[1])
        c2.close()
    finally:
        srv.close()

    # read_frame releases split_payload's memoryviews (parent and already-sliced
    # tensors) on failure so close_payload closes an mmap cleanly without raising
    # BufferError and masking the original error.
    import mmap as _mmap

    from gmlx.cluster import protocol as proto

    pmap = _mmap.mmap(-1, 32)
    pmap.write(b"\x00" * 32)
    encoded_head = P.encode(P.Frame(
        op=Op.FORWARD, seq=1,
        tensors=[
            P.Tensor(P.ROLE_HIDDEN, P.Dtype.FLOAT32, (4,), b"\x00" * 16),
            P.Tensor(P.ROLE_HIDDEN, P.Dtype.FLOAT32, (4,), b"\x00" * 16),
        ],
    ))[0]
    hdr_p = encoded_head[:P.HEADER.size]
    desc = encoded_head[P.HEADER.size:]
    chunks_p = iter([hdr_p, desc, pmap])
    real_tensor = proto.Tensor
    t_calls = [0]

    def fail_second_tensor(*a, **kw):
        t_calls[0] += 1
        if t_calls[0] == 2:
            raise RuntimeError("boom")
        return real_tensor(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(proto, "Tensor", fail_second_tensor)
        with pytest.raises(RuntimeError, match="boom"):
            proto.read_frame(lambda n: next(chunks_p))
    assert pmap.closed

    # ClusterHome.peers() does not cache a transient OSError across identical
    # stat stamps, and unreadable-store errors omit "pair the two Macs again".
    import errno as _errno

    from gmlx.cluster.pairing import PairingError

    real_open = os.open
    fail_once = [True]

    def transient_open(path, flags, *args):
        if fail_once[0] and str(path) == str(a.home.peers_path):
            fail_once[0] = False
            raise OSError(_errno.EMFILE, "too many open files")
        return real_open(path, flags, *args)

    a.home._peers_cache = None
    with monkeypatch.context() as mp:
        mp.setattr(os, "open", transient_open)
        with pytest.raises(PairingError, match="cannot read"):
            a.home.peers()
        # Same stat stamp on peers.json recovers immediately on the next call.
        recovered = a.home.peers()
        assert any(p.name == "beta" for p in recovered)

    link_ro = a.link_to(b)
    try:
        link_ro.watch = SimpleNamespace(gone=lambda: "the pairing store cannot be read")
        msg = link_ro._unpaired()
        assert msg == "the pairing store cannot be read"
        assert "pair the two Macs again" not in msg
    finally:
        link_ro.watch = None
        link_ro.bye()


def test_link_draining_latches_and_fires_once_and_oversize_drain_is_capped(
        make_node, monkeypatch):
    """Link.draining must latch across replies and fire on_draining once;
    Conn.recv(drain_oversize=True) must close links past MAX_DRAIN_BYTES;
    update_address must honor expected_key and keep non-loopback hosts."""
    from gmlx.cluster import pairing, transport

    # 1. Link.draining latches and fires on_draining at most once.
    replies = iter([
        P.Frame(op=Op.PING | P.REPLY, seq=1, flags=Flag.DRAINING),
        P.Frame(op=Op.PING | P.REPLY, seq=2, flags=0),
        P.Frame(op=Op.PING | P.REPLY, seq=3, flags=Flag.DRAINING),
    ])

    class _FakeConn:
        closed = False
        peer = "beta"

        def send(self, frame, deadline=None):
            pass

        def recv(self, deadline=None, preauth=False):
            return next(replies)

        def close(self):
            self.closed = True

        def hang_up(self):
            self.closed = True

    link = Link(_FakeConn(), peer="beta")
    fired: list[int] = []
    link.on_draining = lambda: fired.append(1)
    link.request(Op.PING)
    assert link.draining is True and fired == [1]
    link.request(Op.PING)
    assert link.draining is True and fired == [1]
    link.request(Op.PING)
    assert link.draining is True and fired == [1]

    # 2. Conn.recv(drain_oversize=True) refuses and closes past MAX_DRAIN_BYTES.
    conn, other = _socket_pair()
    conn.payload_room = lambda: 1 << 20
    monkeypatch.setattr(transport, "MAX_DRAIN_BYTES", 2 << 20)
    other.sendall(_forward_head(4 << 20))
    try:
        with pytest.raises(ClusterLinkError, match="drain limit"):
            conn.recv(deadline=None, stall_s=5.0, drain_oversize=True)
        assert conn.closed
    finally:
        conn.close()
        other.close()

    # 3. update_address checks expected_key and preserves non-loopback host.
    a = make_node("alpha")
    rec = pairing.PeerRecord(
        node_id="b" * 32, name="beta", key="11" * 32,
        host="169.254.10.2", port=8790, paired_at=1.0,
    )
    a.home.add_peer(rec)
    a.home.update_address("b" * 32, "127.0.0.1", 8791,
                          expected_key="11" * 32, preserve_non_loopback=True)
    got = a.home.find_id("b" * 32)
    assert got is not None and got.host == "169.254.10.2" and got.port == 8791
    a.home.update_address("b" * 32, "169.254.99.9", 8792,
                          expected_key="22" * 32, preserve_non_loopback=True)
    got2 = a.home.find_id("b" * 32)
    assert got2 is not None and got2.host == "169.254.10.2" and got2.port == 8791
