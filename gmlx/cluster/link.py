"""One authenticated connection to a peer, and its deadlines.

A :class:`Link` sends one request at a time. Its leaf lock is held from the
first request byte to the last reply byte, and a reply that does not echo
the request's op and ``seq`` closes the link. A request waits under a
:class:`Deadline` chosen by op: control ops have a fixed limit; LOAD and the
file ops stay alive while CONTINUE frames show new bytes or a new state, up
to a total cap; a FORWARD has a hard cap on its total time.

:func:`open_link` connects and runs the handshake: HELLO both ways with the
node ids and nonces, then AUTH, where each side proves the pairing key
with an HMAC over both nonces and both node ids. The listener's proof
comes with its versions, source hash, chip and RAM and the link epoch;
the client checks them and sends its own in a second AUTH, which the
listener checks. A node sends nothing about itself beyond its id and
name to a peer that has not proved the key. A link made from a record of
the pairing store looks at the store before each request, one stat, and
closes once its peer is removed or paired again with a new key.

A cache free queued on a link goes out ahead of its next request. One
thread for the process gathers those queued on idle links, and each such
link sends its own within FREE_FLUSH_S on a thread of its own, so an idle
follower does not hold memory freed here and a slow one delays no other.
"""
from __future__ import annotations

import collections
import contextlib
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import identity, pairing, protocol
from .errors import (CLOSING, ClusterLinkError, ClusterNoAnswer, ClusterProtocolError,
                     ClusterRemoteError, Status, remote_error)
from .protocol import Flag, Frame, Op
from .transport import CONNECT_TIMEOUT_S, Conn, Transport, format_addr

CONTROL_TIMEOUT_S = 5.0
CONTINUE_EVERY_S = 2.0
# The longest error text of a peer's reply this node keeps.
ERROR_CHARS = 1000
# A free queued on an idle link goes out within this many seconds, with
# the others queued meanwhile.
FREE_FLUSH_S = 0.5

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Timeouts:
    """The configurable limits: ``cluster.timeout_s``,
    ``cluster.forward_timeout_s``, ``cluster.load_queue_timeout_s`` and
    ``cluster.load_timeout_s``."""

    timeout_s: float = 60.0
    forward_timeout_s: float = 300.0
    load_queue_timeout_s: float = 600.0
    load_timeout_s: float = 3600.0

    def __post_init__(self):
        for name in ("timeout_s", "forward_timeout_s", "load_queue_timeout_s",
                     "load_timeout_s"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"Timeouts.{name} must be a finite number above 0, "
                                 f"got {v!r}")

    @classmethod
    def from_cfg(cls, cfg) -> "Timeouts":
        return cls(float(cfg.timeout_s), float(cfg.forward_timeout_s),
                   float(cfg.load_queue_timeout_s), float(cfg.load_timeout_s))


@dataclass(frozen=True)
class Deadline:
    """How long a request may wait for its final reply.

    ``total_s`` caps the whole request. ``silence_s`` bounds the gap between
    frames. With ``stall_s`` set, a CONTINUE frame in a working state must
    show progress within ``stall_s``: a byte count above any before, or a
    state the request has not been in. In state ``queued`` a still count is
    fine and the stall clock stops, and ``queue_s`` caps the time spent
    queued, summed over every time the request queued.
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
        return Deadline(total_s=t.load_timeout_s, silence_s=t.timeout_s,
                        stall_s=t.timeout_s, queue_s=t.load_queue_timeout_s)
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
        self.seen: set[str] = set()
        self.queued_since: float | None = None
        self.queued_s = 0.0          # queued time before the current spell

    def _queue_due(self) -> float | None:
        if self.d.queue_s is None or self.queued_since is None:
            return None
        return self.queued_since + self.d.queue_s - self.queued_s

    def due(self) -> float | None:
        cands = []
        if self.d.total_s is not None:
            cands.append(self.start + self.d.total_s)
        if self.d.silence_s is not None:
            cands.append(self.last_frame + self.d.silence_s)
        if self.d.stall_s is not None and self.queued_since is None:
            cands.append(self.last_progress + self.d.stall_s)
        queue_due = self._queue_due()
        if queue_due is not None:
            cands.append(queue_due)
        return min(cands) if cands else None

    def why(self, now: float) -> str:
        if self.d.total_s is not None and now >= self.start + self.d.total_s:
            return f"no reply in {self.d.total_s:g} s"
        queue_due = self._queue_due()
        if queue_due is not None and now >= queue_due:
            return f"queued behind the peer's own build for {self.d.queue_s:g} s"
        if self.d.stall_s is not None and self.queued_since is None \
                and now >= self.last_progress + self.d.stall_s:
            return f"no progress in {self.d.stall_s:g} s"
        return "no frame before the deadline"

    def on_continue(self, state: str, nbytes: int, now: float) -> None:
        """Progress is a byte count above every one before, or a state
        the request has not been in. Going back to a state it has been in
        is not, so two states in turn keep nothing alive."""
        self.last_frame = now
        if state == protocol.STATE_QUEUED:
            if self.queued_since is None:
                self.queued_since = now
        else:
            if self.queued_since is not None:
                # The stall clock stood still while the request was queued.
                spell = now - self.queued_since
                self.queued_s += spell
                self.last_progress += spell
                self.queued_since = None
            if nbytes > self.last_bytes or state not in self.seen:
                self.last_progress = now
            self.last_bytes = max(self.last_bytes, nbytes)
        self.seen.add(state)


class _FreeFlusher:
    """The thread that sends the frees queued on idle links. A link wakes
    it with each free it queues, from a finalizer too, as
    ``SimpleQueue.put`` is safe there. It gathers the links that wake it
    for FREE_FLUSH_S, then hands each to a thread of that link's own,
    which sends them unless a request holds the link, so a slow peer holds
    up only its own link's frees; one that a request holds is tried again
    a window later, as that request may be its last. It waits on its
    queue, so it costs nothing while no free waits."""

    def __init__(self):
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the thread once per process; never from a finalizer."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                name="gmlx-cluster-frees")
                self._thread.start()

    def wake(self, link: "Link") -> None:
        self._q.put(link)

    def _run(self) -> None:
        # The window's links live in the calls' frames only, so the wait on
        # an empty queue holds no closed link alive.
        while True:
            self._dispatch(self._gather())

    def _gather(self) -> set:
        due = {self._q.get()}
        end = time.monotonic() + FREE_FLUSH_S
        while (left := end - time.monotonic()) > 0:
            try:
                due.add(self._q.get(timeout=left))
            except queue.Empty:
                break
        return due

    def _dispatch(self, due: set) -> None:
        for link in due:
            if link.closed:
                continue
            if link._flushing or not link._frees:
                # Its own thread sends what is queued, this too.
                continue
            if link._lock.locked():
                # A request holds it: no thread, a look again next window.
                self._q.put(link)
                continue
            link._flushing = True
            try:
                threading.Thread(target=self._flush, args=(link,), daemon=True,
                                 name=f"gmlx-cluster-frees-{link.peer}").start()
            except Exception:  # noqa: BLE001 - the thread keeps going
                link._flushing = False
                self._q.put(link)
                _log.warning("cluster: queued frees to %s wait for a thread", link.peer,
                             exc_info=True)

    def _flush(self, link: "Link") -> None:
        """One link's flush, on a thread of its own. A request that took the
        link meanwhile sends the frees with it, or they wait a window."""
        held = failed = False
        try:
            held = not link.flush_if_idle()
        except Exception:  # noqa: BLE001 - the thread's end
            failed = True
            _log.warning("cluster: queued frees to %s were not sent", link.peer,
                         exc_info=True)
        finally:
            link._flushing = False
            # A request held the link, or frees were queued while this sent
            # the others; after a failure, the next free or request sends.
            if (held or (not failed and link._frees)) and not link.closed:
                self._q.put(link)


_FLUSHER = _FreeFlusher()


class Link:
    """One connection to one peer. Thread-safe: requests serialize on the
    link's leaf lock, and the thread that holds it owns the connection.
    :meth:`close` from another thread hangs the connection up, which ends
    the owner's request, and the connection closes once the owner lets go,
    so no thread closes a socket another is inside.

    A final reply's meta may name ``evicted``: the peer dropped those
    caches of this link to free memory. ``on_evicted(handles)`` takes
    them, on the requesting thread with the link held. A reply that first
    carries DRAINING calls ``on_draining()`` on the requesting thread once
    the link is let go of."""

    def __init__(self, conn: Conn, *, peer: str, timeouts: Timeouts = Timeouts(),
                 epoch: int = 0, remote: dict | None = None):
        self.conn = conn
        self.peer = peer
        self.timeouts = timeouts
        self.epoch = epoch
        self.remote = dict(remote or {})
        self.draining = False
        # The name of the transport it rides, for its hops' link times.
        self.transport = ""
        self.last_stats: protocol.Stats | None = None
        self.close_reason: str | None = None
        self._lock = threading.Lock()
        self._owner: int | None = None   # the thread that holds the lock
        self._hung_up = False
        self._seq = 0
        self._frees: collections.deque = collections.deque()
        self._flushing = False           # a thread of the flusher sends them
        self.on_evicted: Callable[[list], object] | None = None
        self.on_draining: Callable[[], object] | None = None
        self._draining_fired = False
        # The pairing this link proved; a link whose peer is removed or
        # paired again closes at its next request or look.
        self.watch: pairing.PairingWatch | None = None
        _FLUSHER.start()

    @property
    def closed(self) -> bool:
        return self.conn.closed

    def close(self, reason: str | None = None) -> None:
        if reason and not self.close_reason:
            self.close_reason = reason
        if self._owner == threading.get_ident():
            self.conn.close()
            return
        if not self._lock.acquire(blocking=False):
            # Another thread is inside a request: hang up, which ends it,
            # and close once it lets go (it closes too, on its way out).
            self._hung_up = True
            self.conn.hang_up()
            if not self._lock.acquire(timeout=CONTROL_TIMEOUT_S):
                return
        try:
            self.conn.close()
        finally:
            self._lock.release()

    @contextlib.contextmanager
    def _held(self, op: int | None = None):
        """The link lock, with this thread as the connection's owner. A
        link error after another thread closed the link says so, with the
        reason it gave."""
        with self._lock:
            self._owner = threading.get_ident()
            try:
                yield
            except ClusterLinkError as e:
                if not self._hung_up:
                    raise
                raise self._closed_error(op) from e
            finally:
                self._owner = None
                if self._hung_up:
                    self.conn.close()

    def _closed_error(self, op: int | None = None) -> ClusterLinkError:
        what = f"{protocol.op_name(op)}: " if op is not None else ""
        why = f": {self.close_reason}" if self.close_reason else ""
        return ClusterLinkError(f"{self.peer}: {what}the link is closed{why}", peer=self.peer)

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        return self._seq

    def queue_free(self, handle: int) -> None:
        """Queue a CACHE_FREE; it goes out ahead of the next request, or
        within FREE_FLUSH_S while the link is idle. Takes no lock, so a
        finalizer may call it."""
        if self.conn.closed:
            return
        self._frees.append(int(handle))
        _FLUSHER.wake(self)

    def pending_frees(self) -> int:
        return len(self._frees)

    def flush_frees(self) -> None:
        with self._held():
            self._flush_locked()

    def flush_if_idle(self) -> bool:
        """Send the queued frees now unless a request holds the link, which
        is False. A link that breaks on the way closes, as a request's
        does."""
        if not self._frees:
            return True
        if not self._lock.acquire(blocking=False):
            return False
        self._owner = threading.get_ident()
        try:
            self._flush_locked()
        except ClusterLinkError as e:
            self.close(str(e))
        finally:
            self._owner = None
            if self._hung_up:
                self.conn.close()
            self._lock.release()
        return True

    def _flush_locked(self, deadline: float | None = None) -> None:
        """Send the queued frees, each under ``timeout_s``, or all under
        ``deadline`` when one is given."""
        if self.conn.closed:
            self._frees.clear()
            return
        while self._frees:
            handle = self._frees.popleft()
            self.conn.send(Frame(op=Op.CACHE_FREE, seq=self._next_seq(),
                                 flags=Flag.NO_REPLY, handle=handle),
                           deadline=deadline or time.monotonic() + self.timeouts.timeout_s)

    def ended(self) -> bool:
        """Whether the link is closed, or its peer ended the connection
        since the last request, which closes it. Looks only while no
        request holds the link, and is False while one does: that request
        hears of the end itself."""
        if self.conn.closed:
            return True
        if not self._lock.acquire(blocking=False):
            return False
        try:
            unpaired = self._unpaired()
            if unpaired is not None:
                self.close_reason = self.close_reason or unpaired
                self.conn.close()
                return True
            if not self.conn.closed and not self.conn.peer_ended():
                return False
            self.close_reason = self.close_reason or "the peer closed the connection"
            self.conn.close()
            return True
        finally:
            self._lock.release()

    def _unpaired(self) -> str | None:
        """Why the pairing this link proved is gone, or None."""
        why = self.watch.gone() if self.watch is not None else None
        if why is None:
            return None
        if "cannot be read" in why:
            return why
        return f"{why}; pair the two Macs again to use it"

    def _check_open(self) -> None:
        if self.conn.closed or self._hung_up:
            raise self._closed_error()
        unpaired = self._unpaired()
        if unpaired is not None:
            self.close_reason = self.close_reason or unpaired
            self.conn.close()
            raise self._closed_error()

    def send_no_reply(self, op: int, *, meta: dict | None = None, tensors=(),
                      model: int = 0, handle: int = 0, aux: int = 0) -> None:
        """Send a request no reply answers, with the frees queued ahead of
        it, all under the op's deadline (5 s for BYE)."""
        total = deadline_for(op, self.timeouts).total_s or self.timeouts.timeout_s
        with self._held(op):
            self._check_open()
            deadline = time.monotonic() + total
            self._flush_locked(deadline)
            self.conn.send(Frame(op=op, seq=self._next_seq(), flags=Flag.NO_REPLY,
                                 model=model, handle=handle, aux=aux, meta=meta,
                                 tensors=list(tensors)), deadline=deadline)

    def request(self, op: int, *, meta: dict | None = None, tensors=(), model: int = 0,
                handle: int = 0, aux: int = 0, flags: int = 0,
                deadline: Deadline | None = None, on_continue=None,
                stats: protocol.Stats | None = None, preauth: bool = False) -> Frame:
        """Send a request and return its final reply. A non-zero status
        raises :class:`ClusterRemoteError`; a broken link or a missed
        deadline closes the link and raises :class:`ClusterLinkError`."""
        try:
            return self._request(op, meta=meta, tensors=tensors, model=model, handle=handle,
                                 aux=aux, flags=flags, deadline=deadline,
                                 on_continue=on_continue, stats=stats, preauth=preauth)
        finally:
            fire = None
            with self._lock:
                if self.draining and not self._draining_fired and self.on_draining is not None:
                    self._draining_fired = True
                    fire = self.on_draining
            if fire is not None:
                try:
                    fire()
                except Exception:  # noqa: BLE001 - the reply stands
                    _log.warning("cluster: the drain %s reported was not taken", self.peer,
                                 exc_info=True)

    def _request(self, op: int, *, meta, tensors, model: int, handle: int, aux: int,
                 flags: int, deadline, on_continue, stats, preauth: bool) -> Frame:
        d = deadline or deadline_for(op, self.timeouts)
        with self._held(op):
            self._check_open()
            clock = _Clock(d, time.monotonic())
            if not preauth:
                self._flush_locked(deadline=clock.due())
            seq = self._next_seq()
            self.conn.send(Frame(op=op, seq=seq, flags=flags & ~Flag.NO_REPLY, model=model,
                                 handle=handle, aux=aux, meta=meta, stats=stats,
                                 tensors=list(tensors)), deadline=clock.due())
            while True:
                try:
                    reply = self.conn.recv(deadline=clock.due(), preauth=preauth)
                except ClusterLinkError as e:
                    now = time.monotonic()
                    due = clock.due()
                    # Keep a protocol error as such even if it arrived right at deadline.
                    if not isinstance(e, ClusterProtocolError) and due is not None and now >= due:
                        self.close(clock.why(now))
                        raise ClusterLinkError(
                            f"{self.peer}: {protocol.op_name(op)}: {clock.why(now)}",
                            peer=self.peer, timed_out=True) from e
                    self.close(str(e))
                    raise
                if reply.op != (op | protocol.REPLY) or reply.seq != seq:
                    self.close("a reply out of order")
                    raise ClusterProtocolError(
                        f"{self.peer}: expected {protocol.op_name(op | protocol.REPLY)} "
                        f"seq {seq}, got {protocol.op_name(reply.op)} seq {reply.seq}",
                        peer=self.peer)
                if reply.flags & Flag.DRAINING:
                    self.draining = True
                if reply.flags & Flag.CONTINUE:
                    try:
                        state, nbytes = protocol.continue_state(reply)
                    except ClusterProtocolError as e:
                        self.close(str(e))
                        raise ClusterProtocolError(f"{self.peer}: {e}",
                                                   peer=self.peer) from None
                    clock.on_continue(state, nbytes, time.monotonic())
                    if on_continue is not None:
                        try:
                            on_continue(state, nbytes)
                        except BaseException:
                            # The rest of the reply is never read.
                            self.close(f"{protocol.op_name(op)} abandoned by its caller")
                            raise
                    continue
                if reply.stats is not None:
                    self.last_stats = reply.stats
                self._take_evicted(reply)
                if reply.status != Status.OK:
                    # The peer's own words, kept to one printable line.
                    msg = identity.shown((reply.meta or {}).get("error", ""), ERROR_CHARS)
                    if reply.status in CLOSING:
                        self.close(str(msg) or Status(reply.status).name)
                    raise remote_error(reply.status, str(msg), peer=self.peer,
                                       meta=reply.meta)
                return reply

    def _take_evicted(self, reply: Frame) -> None:
        """Hand the handles a final reply names in ``evicted`` to
        ``on_evicted``. A list that is not of handles closes the link."""
        gone = (reply.meta or {}).get("evicted")
        if gone is None:
            return
        if not isinstance(gone, list) or not all(
                isinstance(h, int) and not isinstance(h, bool) and 0 < h < 1 << 64
                for h in gone):
            self.close("a reply's evicted is not a list of handles")
            raise ClusterProtocolError(f"{self.peer}: a reply's evicted is not a list of "
                                       "handles", peer=self.peer)
        if gone and self.on_evicted is not None:
            try:
                self.on_evicted(list(gone))
            except Exception:  # noqa: BLE001 - the reply stands
                _log.warning("cluster: the evicted handles from %s were not taken",
                             self.peer, exc_info=True)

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
    try:
        reply = link.request(Op.HELLO, meta={**identity.hello_fields(mine), "nonce": nonce_c,
                                             "purpose": purpose}, preauth=True)
    except ClusterLinkError as e:
        if e.timed_out:
            raise ClusterNoAnswer(str(e), peer=peer) from e
        raise
    theirs = reply.meta or {}
    refusal = identity.proto_refusal(mine, theirs)
    if refusal is not None:
        link.close(refusal[1])
        raise ClusterRemoteError(refusal[0], refusal[1], peer=peer)
    if not pairing.is_nonce(theirs.get("nonce")) or not pairing.is_node_id(theirs.get("node_id")):
        link.close("a HELLO reply without a nonce or node id")
        raise ClusterProtocolError(f"{peer}: the HELLO reply has no valid nonce or node id",
                                   peer=peer)
    if theirs["node_id"] == mine.get("node_id"):
        why = identity.same_node(mine.get("name") or "this Mac")
        link.close("the same node id")
        raise ClusterRemoteError(Status.E_AUTH, why, peer=peer)
    link.remote = dict(theirs)
    return link, theirs, nonce_c


def _auth(link: Link, key: bytes, mine: dict, theirs: dict, nonce_c: str) -> dict:
    """Prove the key both ways and trade node fields, each side sending its
    own only to a peer that has proved the key. The peer's come with its
    proof; this side checks them, and sends its own only when it takes
    them, so the peer never stores a pairing this side refused. Returns
    the peer's node fields."""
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
    node = identity.peer_node_fields(reply.meta)
    if node is None:
        link.close("no node fields with the proof")
        raise ClusterProtocolError(f"{link.peer}: the peer sent no node fields with its "
                                   "proof", peer=link.peer)
    refusal = identity.version_refusal(mine, {**theirs, **node})
    if refusal is not None:
        link.close(refusal[1])
        raise ClusterRemoteError(refusal[0], refusal[1], peer=link.peer)
    link.epoch = int(reply.aux) & 0xFFFF
    link.request(Op.AUTH, meta={"node": identity.node_fields(mine)}, preauth=True)
    link.remote.update(node)
    return node


def open_link(transport: Transport, host: str, port: int, *, peer: pairing.PeerRecord,
              mine: dict, timeouts: Timeouts = Timeouts(),
              connect_timeout: float = CONNECT_TIMEOUT_S) -> Link:
    """Connect to a paired peer and authenticate. ``mine`` is this node's
    :func:`identity.node_info`. Every failure closes the connection."""
    try:
        key = peer.key_bytes()
    except ValueError:
        raise ClusterLinkError(f"{peer.name}: the stored key is damaged; run `gmlx cluster "
                               f"remove {peer.name}` and pair again", peer=peer.name) from None
    conn = transport.connect(host, port, timeout=connect_timeout)
    try:
        link, theirs, nonce_c = _hello(conn, mine, peer=peer.name, purpose="link")
        if theirs["node_id"] != peer.node_id:
            link.close("another node answered")
            them = identity.peer_text(theirs.get("name"))
            raise ClusterRemoteError(
                Status.E_AUTH, f"{format_addr(host, port)} is node {them!r}, not the paired "
                f"{peer.name!r}", peer=peer.name)
        _auth(link, key, mine, theirs, nonce_c)
    except BaseException:
        conn.close()
        raise
    link.timeouts = timeouts
    link.transport = transport.name
    home = peer.store()
    if home is not None:
        link.watch = pairing.PairingWatch(home, peer)
    return link


def pair_with(transport: Transport, host: str, port: int, code: str, *, mine: dict,
              connect_timeout: float = CONNECT_TIMEOUT_S) -> tuple[bytes, dict]:
    """The joining side of a pairing: connect to a Mac that printed ``code``,
    prove the key derived from it, and return ``(peer key, peer fields)``,
    the fields of its HELLO and of its node. The caller stores the peer."""
    conn = transport.connect(host, port, timeout=connect_timeout)
    try:
        link, theirs, nonce_c = _hello(conn, mine, peer=format_addr(host, port),
                                       purpose="pair")
        key = pairing.pair_key(code, theirs["node_id"])
        node = _auth(link, key, mine, theirs, nonce_c)
    finally:
        conn.close()
    return pairing.peer_key(key, nonce_c, theirs["nonce"]), {**theirs, **node}
