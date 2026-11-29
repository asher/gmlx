"""One authenticated connection to a peer, and its deadlines.

A :class:`Link` sends one request at a time. Its leaf lock is held from the
first request byte to the last reply byte, and a reply that does not echo
the request's op and ``seq`` closes the link. A request waits under a
:class:`Deadline` chosen by op: control ops have a fixed limit; LOAD and the
file ops stay alive while CONTINUE frames show their byte count moving; a
FORWARD has a hard cap on its total time.

:func:`open_link` connects and runs the handshake: HELLO both ways, version
and source checks on both sides, then AUTH, where each side proves the
pairing key with an HMAC over both nonces.
"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass

from . import pairing, protocol
from .errors import CLOSING, ClusterLinkError, ClusterProtocolError, ClusterRemoteError, Status
from .identity import hello_refusal
from .protocol import Flag, Frame, Op
from .transport import CONNECT_TIMEOUT_S, Conn, Transport

CONTROL_TIMEOUT_S = 5.0
CONTINUE_EVERY_S = 2.0


@dataclass(frozen=True)
class Timeouts:
    """The configurable limits: ``cluster.timeout_s``,
    ``cluster.forward_timeout_s`` and ``cluster.load_queue_timeout_s``."""

    timeout_s: float = 60.0
    forward_timeout_s: float = 300.0
    load_queue_timeout_s: float = 600.0

    @classmethod
    def from_cfg(cls, cfg) -> "Timeouts":
        return cls(float(cfg.timeout_s), float(cfg.forward_timeout_s),
                   float(cfg.load_queue_timeout_s))


@dataclass(frozen=True)
class Deadline:
    """How long a request may wait for its final reply.

    ``total_s`` caps the whole request. ``silence_s`` bounds the gap between
    frames. With ``stall_s`` set, a CONTINUE frame in a working state must
    move its byte count within ``stall_s``; in state ``queued`` a still count
    is fine, and ``queue_s`` caps the time spent queued.
    """

    total_s: float | None = None
    silence_s: float | None = None
    stall_s: float | None = None
    queue_s: float | None = None

    @classmethod
    def fixed(cls, seconds: float) -> "Deadline":
        return cls(total_s=seconds)


_CONTROL_OPS = frozenset({Op.HELLO, Op.AUTH, Op.PING, Op.STAT, Op.BYE})
_PROGRESS_OPS = frozenset({Op.LOAD, Op.FILE_STAT, Op.FILE_DATA, Op.FILE_END})


def deadline_for(op: int, t: Timeouts) -> Deadline:
    """The deadline table of the protocol."""
    op = op & ~protocol.REPLY
    if op in _CONTROL_OPS:
        return Deadline.fixed(CONTROL_TIMEOUT_S)
    if op in _PROGRESS_OPS:
        return Deadline(silence_s=t.timeout_s, stall_s=t.timeout_s,
                        queue_s=t.load_queue_timeout_s)
    if op == Op.FORWARD:
        return Deadline(total_s=t.forward_timeout_s, silence_s=t.timeout_s)
    return Deadline.fixed(t.timeout_s)


class _Clock:
    """The running deadline of one request."""

    def __init__(self, d: Deadline, now: float):
        self.d = d
        self.start = now
        self.last_frame = now
        self.last_progress = now
        self.last_bytes = -1
        self.last_state: str | None = None
        self.queued_since: float | None = None

    def due(self) -> float | None:
        cands = []
        if self.d.total_s is not None:
            cands.append(self.start + self.d.total_s)
        if self.d.silence_s is not None:
            cands.append(self.last_frame + self.d.silence_s)
        if self.d.stall_s is not None and self.queued_since is None:
            cands.append(self.last_progress + self.d.stall_s)
        if self.d.queue_s is not None and self.queued_since is not None:
            cands.append(self.queued_since + self.d.queue_s)
        return min(cands) if cands else None

    def why(self, now: float) -> str:
        if self.d.total_s is not None and now >= self.start + self.d.total_s:
            return f"no reply in {self.d.total_s:g} s"
        if self.queued_since is not None and self.d.queue_s is not None \
                and now >= self.queued_since + self.d.queue_s:
            return f"queued behind the peer's own build for {self.d.queue_s:g} s"
        if self.d.stall_s is not None and self.queued_since is None \
                and now >= self.last_progress + self.d.stall_s:
            return f"no progress in {self.d.stall_s:g} s"
        return "no frame before the deadline"

    def on_continue(self, state: str, nbytes: int, now: float) -> None:
        self.last_frame = now
        if state == protocol.STATE_QUEUED:
            if self.queued_since is None:
                self.queued_since = now
        else:
            if self.queued_since is not None or state != self.last_state \
                    or nbytes > self.last_bytes:
                self.last_progress = now
            self.queued_since = None
            self.last_bytes = max(self.last_bytes, nbytes)
        self.last_state = state


class Link:
    """One connection to one peer. Thread-safe: requests serialize on the
    link's leaf lock."""

    def __init__(self, conn: Conn, *, peer: str, timeouts: Timeouts = Timeouts(),
                 epoch: int = 0, remote: dict | None = None):
        self.conn = conn
        self.peer = peer
        self.timeouts = timeouts
        self.epoch = epoch
        self.remote = dict(remote or {})
        self.draining = False
        self.last_stats: protocol.Stats | None = None
        self.close_reason: str | None = None
        self._lock = threading.Lock()
        self._seq = 0
        self._frees: collections.deque = collections.deque()

    @property
    def closed(self) -> bool:
        return self.conn.closed

    def close(self, reason: str | None = None) -> None:
        if reason and not self.close_reason:
            self.close_reason = reason
        self.conn.close()

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        return self._seq

    def queue_free(self, handle: int) -> None:
        """Queue a CACHE_FREE; it goes out ahead of the next request. Never
        takes the link lock, so a finalizer may call it."""
        self._frees.append(int(handle))

    def pending_frees(self) -> int:
        return len(self._frees)

    def flush_frees(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if self.conn.closed:
            self._frees.clear()
            return
        while self._frees:
            handle = self._frees.popleft()
            self.conn.send(Frame(op=Op.CACHE_FREE, seq=self._next_seq(),
                                 flags=Flag.NO_REPLY, handle=handle),
                           deadline=time.monotonic() + self.timeouts.timeout_s)

    def _check_open(self) -> None:
        if self.conn.closed:
            why = f": {self.close_reason}" if self.close_reason else ""
            raise ClusterLinkError(f"{self.peer}: the link is closed{why}", peer=self.peer)

    def send_no_reply(self, op: int, *, meta: dict | None = None, tensors=(),
                      model: int = 0, handle: int = 0, aux: int = 0) -> None:
        with self._lock:
            self._check_open()
            self._flush_locked()
            self.conn.send(Frame(op=op, seq=self._next_seq(), flags=Flag.NO_REPLY,
                                 model=model, handle=handle, aux=aux, meta=meta,
                                 tensors=list(tensors)),
                           deadline=time.monotonic() + self.timeouts.timeout_s)

    def request(self, op: int, *, meta: dict | None = None, tensors=(), model: int = 0,
                handle: int = 0, aux: int = 0, flags: int = 0,
                deadline: Deadline | None = None, on_continue=None,
                stats: protocol.Stats | None = None, preauth: bool = False) -> Frame:
        """Send a request and return its final reply. A non-zero status
        raises :class:`ClusterRemoteError`; a broken link or a missed
        deadline closes the link and raises :class:`ClusterLinkError`."""
        d = deadline or deadline_for(op, self.timeouts)
        with self._lock:
            self._check_open()
            if not preauth:
                self._flush_locked()
            seq = self._next_seq()
            clock = _Clock(d, time.monotonic())
            self.conn.send(Frame(op=op, seq=seq, flags=flags & ~Flag.NO_REPLY, model=model,
                                 handle=handle, aux=aux, meta=meta, stats=stats,
                                 tensors=list(tensors)), deadline=clock.due())
            while True:
                try:
                    reply = self.conn.recv(deadline=clock.due(), preauth=preauth)
                except ClusterLinkError as e:
                    now = time.monotonic()
                    due = clock.due()
                    if due is not None and now >= due:
                        self.close(clock.why(now))
                        raise ClusterLinkError(
                            f"{self.peer}: {protocol.op_name(op)}: {clock.why(now)}",
                            peer=self.peer) from e
                    self.close(str(e))
                    raise
                if reply.op != (op | protocol.REPLY) or reply.seq != seq:
                    self.close("a reply out of order")
                    raise ClusterProtocolError(
                        f"{self.peer}: expected {protocol.op_name(op | protocol.REPLY)} "
                        f"seq {seq}, got {protocol.op_name(reply.op)} seq {reply.seq}",
                        peer=self.peer)
                self.draining = bool(reply.flags & Flag.DRAINING)
                if reply.flags & Flag.CONTINUE:
                    state, nbytes = protocol.continue_state(reply)
                    clock.on_continue(state, nbytes, time.monotonic())
                    if on_continue is not None:
                        on_continue(state, nbytes)
                    continue
                if reply.stats is not None:
                    self.last_stats = reply.stats
                if reply.status != Status.OK:
                    msg = (reply.meta or {}).get("error", "")
                    if reply.status in CLOSING:
                        self.close(str(msg) or Status(reply.status).name)
                    raise ClusterRemoteError(reply.status, str(msg), peer=self.peer,
                                             meta=reply.meta)
                return reply

    def ping(self) -> float:
        """Round trip of one PING, in seconds."""
        t0 = time.monotonic()
        self.request(Op.PING)
        return time.monotonic() - t0

    def stat(self) -> Frame:
        return self.request(Op.STAT)

    def bye(self) -> None:
        if self.conn.closed:
            return
        try:
            self.send_no_reply(Op.BYE)
        except ClusterLinkError:
            pass
        self.close("closed by this node")


def _hello(conn: Conn, mine: dict, *, peer: str, purpose: str) -> tuple[Link, dict, str]:
    nonce_c = pairing.new_nonce()
    link = Link(conn, peer=peer)
    reply = link.request(Op.HELLO, meta={**mine, "nonce": nonce_c, "purpose": purpose},
                         preauth=True)
    theirs = reply.meta or {}
    refusal = hello_refusal(mine, theirs)
    if refusal is not None:
        link.close(refusal[1])
        raise ClusterRemoteError(refusal[0], refusal[1], peer=peer)
    if not isinstance(theirs.get("nonce"), str) or not isinstance(theirs.get("node_id"), str):
        link.close("a HELLO reply without a nonce or node id")
        raise ClusterProtocolError(f"{peer}: the HELLO reply has no nonce or node id",
                                   peer=peer)
    link.epoch = int(reply.aux) & 0xFFFF
    link.remote = theirs
    return link, theirs, nonce_c


def _auth(link: Link, key: bytes, mine: dict, theirs: dict, nonce_c: str) -> None:
    nonce_s = theirs["nonce"]
    id_c, id_s = mine["node_id"], theirs["node_id"]
    reply = link.request(Op.AUTH, meta={"mac": pairing.proof(key, "client", nonce_c, nonce_s,
                                                             id_c, id_s)},
                         preauth=True)
    if not pairing.verify(key, "server", nonce_c, nonce_s, id_c, id_s,
                          (reply.meta or {}).get("mac")):
        link.close("the peer did not prove the pairing key")
        raise ClusterRemoteError(Status.E_AUTH, "the peer did not prove the pairing key; "
                                 "pair the two Macs again", peer=link.peer)


def open_link(transport: Transport, host: str, port: int, *, peer: pairing.PeerRecord,
              mine: dict, timeouts: Timeouts = Timeouts(),
              connect_timeout: float = CONNECT_TIMEOUT_S) -> Link:
    """Connect to a paired peer and authenticate. ``mine`` is this node's
    :func:`identity.node_info`."""
    conn = transport.connect(host, port, timeout=connect_timeout)
    link, theirs, nonce_c = _hello(conn, mine, peer=peer.name, purpose="link")
    if theirs["node_id"] != peer.node_id:
        link.close("another node answered")
        raise ClusterRemoteError(
            Status.E_AUTH, f"{host}:{port} is node {theirs.get('name')!r}, not the paired "
            f"{peer.name!r}", peer=peer.name)
    _auth(link, peer.key_bytes(), mine, theirs, nonce_c)
    link.timeouts = timeouts
    return link


def pair_with(transport: Transport, host: str, port: int, code: str, *, mine: dict,
              connect_timeout: float = CONNECT_TIMEOUT_S) -> tuple[bytes, dict]:
    """The joining side of a pairing: connect to a Mac that printed ``code``,
    prove the key derived from it, and return ``(peer key, peer HELLO)``.
    The caller stores the peer."""
    conn = transport.connect(host, port, timeout=connect_timeout)
    link, theirs, nonce_c = _hello(conn, mine, peer=f"{host}:{port}", purpose="pair")
    key = pairing.pair_key(code, theirs["node_id"])
    try:
        _auth(link, key, mine, theirs, nonce_c)
    finally:
        link.close("pairing done")
    return pairing.peer_key(key, nonce_c, theirs["nonce"]), theirs
