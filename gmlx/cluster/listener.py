"""The cluster port: where paired Macs connect.

The listener binds the addresses ``cluster.bind`` names, and loopback:
by default the Thunderbolt bridge's IPv4 and link-local IPv6 addresses.
It never binds a wildcard address. It binds the link-local address of
another interface, such as Wi-Fi or Ethernet, only when ``cluster.bind``
names that interface; ``fe80::`` there reaches the LAN, and frames after
AUTH carry no MAC. Each socket on an interface is also bound to that
interface (``IP_BOUND_IF``): its replies leave by that interface, so a
handshake that arrives on another one does not complete. The addresses
are read once, at start: an address the bridge gets later is not
listened on until the listener starts again. When the port is taken, as
by a second ``gmlx serve`` on the same Mac, it logs one line and the
process runs with the cluster off.

Every connection starts with HELLO and AUTH (see
:mod:`gmlx.cluster.link`). At most ``PREAUTH_MAX`` connections wait in
the handshake at once, and at most ``PREAUTH_PER_SOURCE`` from one
address. A new connection from an address at its cap closes the oldest
from that address, and one past the total cap the oldest of all, so idle
sockets cannot hold the port. A connection whose HELLO was answered, as
a paired Mac's is, is not closed that way: when all of those a cap
counts have been answered, the new connection is closed instead. One
node id holds at most ``PREAUTH_PER_SOURCE`` such answered connections;
one more answered for that id takes the place of its oldest, which can
then be closed. All pairing HELLOs count as one id, as theirs is made
up, and all ids together hold at most ``PREAUTH_MAX - 1``, so one slot
can always be taken. Those closes log one line at most every
``DROP_LOG_EVERY_S``, with a count. A connection refused or broken
before it proves the key logs one line too, at most every
``DROP_LOG_EVERY_S``, the next one counting those left out, so a party
that never paired cannot fill the log; one refused or broken after its
proof always logs its line. One paired Mac holds at most
``SESSIONS_PER_PEER`` links here; one more is refused with ``E_BUSY``
after its proof. The link epoch starts at a random point in each process
and moves only for a connection that has proved the key.

After AUTH a connection takes PING, STAT and BYE here, and the ops that
later layers register with :meth:`Listener.handle`. Before each request
the session looks at the pairing store (one stat, the record read again
only when the file changed): once its Mac is removed or paired again
with a new key, the request is refused with ``E_AUTH`` and the link
closes, and so does every other link whose pairing is gone. A session
waits for a request with no deadline, and once a frame starts each gap
between its bytes, and each send, is held to ``cluster.timeout_s``. A
request whose payload is larger than the memory of this Mac that is not
wired (:func:`gmlx.cluster.transport.payload_room`) is read into nothing
and answered ``E_MEMORY``, and the link stays open.
"""
from __future__ import annotations

import errno
import ipaddress
import logging
import secrets
import threading
import time
from typing import Callable

from . import discovery, identity, pairing, protocol
from .errors import (CLOSING, ClusterFrameTooLarge, ClusterLinkError, ClusterProtocolError,
                     Status)
from .link import CONTROL_TIMEOUT_S, Timeouts
from .protocol import Flag, Frame, Op
from .transport import Conn, ServerSocket, TcpTransport, Transport

_log = logging.getLogger(__name__)

LOOPBACK = "127.0.0.1"
# Connections in the handshake at once, in all and from one address. A new
# connection past a cap closes the oldest one that cap counts.
PREAUTH_MAX = 8
PREAUTH_PER_SOURCE = 2
# The one node id all answered pairing HELLOs count against: theirs is made up.
_PAIRING = object()
# Links one paired Mac may hold here at once. A split, a status, a plan, a
# bench and a push each take one; a link whose peer vanished ends by TCP
# keepalive in about 30 s.
SESSIONS_PER_PEER = 16
# The most often the listener logs those closes; each line has a count.
DROP_LOG_EVERY_S = 60.0
# How long a retried start binds the addresses an earlier start looked up,
# so a command that retries the port every half second does not run
# networksetup and ifconfig each time.
TARGETS_TTL_S = 30.0
# Why a handed pairing's claim is refused, by what claim_pending says.
_CLAIM_REFUSALS = {"taken": "another Mac took the pairing code first",
                   "expired": "the pairing code expired"}

# (meta, stats) for a STAT reply.
StatProvider = Callable[[], "tuple[dict, protocol.Stats]"]
# handler(session, frame) -> reply frame, or None for a NO_REPLY op.
Handler = Callable[["Session", Frame], "Frame | None"]
# flags(session) -> the flags every reply on the session carries.
ReplyFlags = Callable[["Session"], int]
# meta(session) -> fields for the reply about to go out on the session.
ReplyMeta = Callable[["Session"], dict]


def _norm_bind(bind: str) -> str:
    text = str(bind).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text


def _is_address(text: str) -> bool:
    host = _norm_bind(text)
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    return True


def _host_of(peer: str) -> str:
    """The address of ``host:port`` or ``[host]:port``."""
    return peer.rsplit(":", 1)[0].strip("[]")


def bind_targets(bind: str, *, bridge: str | None = None,
                 addrs_of: Callable[[str], discovery.InterfaceAddrs] | None = None
                 ) -> list[tuple[str, str | None]]:
    """``(address, interface)`` of each socket ``cluster.bind`` names,
    loopback always among them. ``thunderbolt`` is the Thunderbolt bridge's
    IPv4 and link-local IPv6 addresses on the bridge; an interface name is
    that interface's addresses on it; an address is itself, on no one
    interface. Raises ValueError for a wildcard."""
    why = discovery.wildcard_refusal(bind)
    if why is not None:
        raise ValueError(why)
    target = _norm_bind(bind)
    addrs_of = addrs_of or discovery.interface_addrs
    out: list[tuple[str, str | None]] = []
    if target == "loopback":
        pass
    elif target == "thunderbolt":
        dev = bridge if bridge is not None else discovery.thunderbolt_bridge()
        if dev:
            a = addrs_of(dev)
            out += [(h, dev) for h in (*a.ipv4, *a.ipv6_link_local)]
    elif _is_address(target):
        out.append((target, None))
    else:
        a = addrs_of(target)
        out += [(h, target) for h in (*a.ipv4, *a.ipv6_link_local)]
    out.append((LOOPBACK, None))
    seen: dict[str, str | None] = {}
    for host, dev in out:
        seen.setdefault(host, dev)
    return list(seen.items())


def bind_addresses(bind: str, *, bridge: str | None = None,
                   addrs_of: Callable[[str], discovery.InterfaceAddrs] | None = None
                   ) -> list[str]:
    """The addresses of :func:`bind_targets`."""
    return [h for h, _ in bind_targets(bind, bridge=bridge, addrs_of=addrs_of)]


class Session:
    """One accepted connection, after AUTH."""

    def __init__(self, listener: "Listener", conn: Conn, peer: pairing.PeerRecord | None,
                 hello: dict, epoch: int):
        self.listener = listener
        self.conn = conn
        self.peer = peer
        self.hello = hello
        self.epoch = epoch
        self.watch = pairing.PairingWatch(listener.home, peer) if peer is not None else None

    @property
    def name(self) -> str:
        if self.peer:
            return self.peer.name
        return identity.peer_text(self.hello.get("name")) or self.conn.peer


class Listener:
    """The cluster listener of one process.

    ``start`` binds and returns False when the port is taken. ``stop`` closes
    every socket and connection. An accept loop that ends on an error logs
    it and turns the listener off (``active`` False, ``refusal`` says why).
    For a pairing, ``expect_pairing`` holds the key derived from the
    printed code until a peer proves it, or the code expires. The pairings
    other processes wait on in the pending folder are honored too: each is
    claimed before it is stored, and its outcome is written back.
    """

    def __init__(self, home: pairing.ClusterHome, *, name: str, port: int,
                 bind: str = "thunderbolt", transport: Transport | None = None,
                 addresses: list[str] | None = None,
                 stat_provider: StatProvider | None = None,
                 timeouts: Timeouts | None = None,
                 advertise_port: int | None = None):
        self.home = home
        self.name = name
        self.port = port
        self._advertise_port = advertise_port
        self.bind = bind
        self.transport = transport or TcpTransport()
        self._want = addresses
        self.stat_provider = stat_provider
        # The flags every reply on a session carries besides its own: a
        # host sets DRAINING while a segment of the session's drains.
        self.reply_flags: ReplyFlags | None = None
        # Fields for the next reply on a session, called as it goes out: a
        # host names the snapshots it dropped for room.
        self.reply_meta: ReplyMeta | None = None
        self.timeouts = timeouts or Timeouts()
        self.addresses: list[str] = []
        self._bound_non_loopback = False
        self.active = False
        self.refusal: str | None = None
        # The last start found the port held by another process.
        self.port_taken = False
        self._sockets: list[ServerSocket] = []
        self._sockets_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._conns: dict = {}           # Conn -> its thread
        self._conns_lock = threading.Lock()
        self._preauth: dict = {}         # Conn in the handshake -> its address
        # In the handshake and answered HELLO -> the node id it named: no new
        # connection closes one. One node id holds at most PREAUTH_PER_SOURCE,
        # all pairing HELLOs one id (_PAIRING), all ids PREAUTH_MAX - 1.
        self._hello_ok: dict = {}
        # Proved AUTH #1 and waiting on AUTH #2 -> peer node_id (or _PAIRING),
        # counted against SESSIONS_PER_PEER / PREAUTH_PER_SOURCE so AUTH #2
        # cannot park unbounded connections outside both caps.
        self._authing: dict = {}
        self._sessions: dict = {}        # Conn -> its Session, after AUTH
        self._evicted: set = set()       # closed to make room; they log nothing
        self._drops = 0                  # closed since the last line about it
        self._drop_log_at: float | None = None
        # Refused before the proof and not logged, and when the next line may come.
        self._refusals = 0
        self._refusal_log_at: float | None = None
        self.clock = time.monotonic      # of the drop lines; tests swap it
        self._stop = threading.Event()
        # A random start, so a handle from before a restart is not current.
        self._epoch = secrets.randbelow(0xFFFF)
        self._epoch_lock = threading.Lock()
        self._handlers: dict[int, Handler] = {}
        self._enders: list[Callable[[Session], None]] = []
        self._pair_key: bytes | None = None
        self._pair_expires = 0.0
        # Set while a joiner that proved the code of expect_pairing has its
        # pairing stored, so a second one that proved it too is refused;
        # spent once one paired with it, or its pairing could not be taken
        # back, so a late joiner hears another Mac took it; failed once its
        # store failed, which ends the pairing, so a late joiner hears that.
        self._pair_taken = False
        self._pair_spent = False
        self._pair_failed = False
        self._pair_disarmed = False
        self._pair_lock = threading.Lock()
        self._pair_name: str | None = None
        # The outcome of a pairing with the code of expect_pairing, for the
        # command that armed it: set once it is stored, or why the store
        # failed. A handed pairing's outcome goes into its document.
        self.paired = threading.Event()
        self.paired_record: pairing.PeerRecord | None = None
        self.pair_error: str | None = None
        self._mine: dict | None = None
        # (when, what) bind_targets gave the last start.
        self._targets: tuple[float, list[tuple[str, str | None]]] | None = None

    # Setup.

    def mine(self) -> dict:
        if self._mine is None:
            advertised = (self._advertise_port if self._advertise_port is not None
                          else self.port)
            self._mine = {**identity.node_info(self.home.node_id(), self.name),
                          "port": advertised}
        return self._mine

    def handle(self, op: int, fn: Handler) -> None:
        self._handlers[int(op)] = fn

    def on_session_end(self, fn: Callable[[Session], None]) -> None:
        """Call ``fn(session)`` on the session's thread once its connection
        has ended, however it ended."""
        self._enders.append(fn)

    def expect_pairing(self, key: bytes, expires: float, name: str | None = None) -> None:
        with self._pair_lock:
            self._pair_key, self._pair_expires, self._pair_name = key, expires, name
            self._pair_taken = self._pair_spent = self._pair_failed = False
            self._pair_disarmed = False
        self.paired.clear()
        self.paired_record = None
        self.pair_error = None

    def disarm_pairing(self) -> None:
        """Clear the in-memory pairing key and suppress pending-file lookup
        while a pairing is handed to another listener so handback cannot accept
        a joiner before the pending document is withdrawn."""
        with self._pair_lock:
            self._pair_key = None
            self._pair_expires = 0.0
            self._pair_name = None
            self._pair_taken = self._pair_spent = self._pair_failed = False
            self._pair_disarmed = True

    def start(self, *, retry: bool = False, targets_ttl_s: float = TARGETS_TTL_S,
              on_bound: Callable[[], object] | None = None,
              before_accept: Callable[[], object] | None = None) -> bool:
        """Bind and serve. False when the port is taken. A ``retry`` does
        not log that, and binds the addresses the last start looked up
        while they are younger than ``targets_ttl_s``; once those bind, it
        looks them up again and binds afresh if they moved. ``on_bound()``
        runs the moment the port is this listener's, before that second
        lookup, which can take as long as its spawns' timeouts."""
        if self.active:
            return True
        reused = False
        if self._want is not None:
            why = next((w for w in map(discovery.wildcard_refusal, self._want) if w), None)
            if why is not None:
                self.refusal = f"{why}; the cluster is off in this process"
                _log.warning(self.refusal)
                return False
            want: list[tuple[str, str | None]] = [(_norm_bind(h), None) for h in self._want]
        else:
            try:
                want, reused = self._bind_targets(retry, targets_ttl_s)
            except ValueError as e:
                self.refusal = f"{e}; the cluster is off in this process"
                _log.warning(self.refusal)
                return False
        if not self._bind(want, retry):
            return False
        try:
            if on_bound is not None:
                on_bound()
            if reused:
                # The port is ours: one more lookup, so a bridge that came up
                # since the cached one is bound too.
                fresh, _ = self._bind_targets(False)
                if fresh != want:
                    self._close_sockets()
                    if not self._bind(fresh, retry):
                        return False
            # The chip and GPU cores STAT reports, read here, not on its path.
            identity.warm()
            if before_accept is not None:
                before_accept()
            self.active = True
            self._stop.clear()
            for sock in self._sockets:
                t = threading.Thread(target=self._accept_loop, args=(sock,), daemon=True,
                                     name=f"gmlx-cluster-accept-{sock.address[0]}")
                t.start()
                self._threads.append(t)
        except BaseException:
            self.active = False
            self._stop.set()
            self._close_sockets()
            raise
        return True

    def _bind(self, want: list[tuple[str, str | None]], quiet: bool) -> bool:
        """Listen on each of ``want``; False, with every socket closed,
        when the port is taken or nothing binds."""
        port = self.port
        self.port_taken = False
        for host, dev in want:
            try:
                sock = self.transport.listen(host, port, interface=dev)
            except OSError as e:
                if e.errno == errno.EADDRINUSE:
                    self.port_taken = True
                    self.refusal = (f"cluster port {port} is in use on {host}, by another "
                                    "gmlx serve or cluster command; the cluster is off in "
                                    "this process")
                    (_log.debug if quiet else _log.warning)(self.refusal)
                    self._close_sockets()
                    return False
                _log.info("cluster: cannot listen on %s port %s: %s", host, port, e)
                continue
            if port == 0:
                port = sock.address[1]
            self._sockets.append(sock)
            self.addresses.append(host)
            if not discovery.is_loopback_bind(host):
                self._bound_non_loopback = True
        if not self._sockets:
            self.refusal = f"cluster: no address to listen on port {self.port}"
            _log.warning(self.refusal)
            return False
        self.port = port
        if self._mine is not None and self._advertise_port is None:
            self._mine["port"] = port
        return True

    def _bind_targets(self, reuse: bool, ttl_s: float = TARGETS_TTL_S
                      ) -> tuple[list[tuple[str, str | None]], bool]:
        """bind_targets, and whether it is the last lookup's, reused."""
        now = time.monotonic()
        if reuse and self._targets is not None and now - self._targets[0] < ttl_s:
            return self._targets[1], True
        self._targets = (now, bind_targets(self.bind))
        return self._targets[1], False

    def looked_up(self) -> list[tuple[str, str | None]]:
        """``(address, interface)`` of each socket the last start meant to
        bind, as it looked them up; empty before any start."""
        if self._want is not None:
            return [(_norm_bind(h), None) for h in self._want]
        return list(self._targets[1]) if self._targets is not None else []

    def _close_sockets(self) -> None:
        with self._sockets_lock:
            socks = list(self._sockets)
            self._sockets.clear()
            self.addresses.clear()
            self._bound_non_loopback = False
        for s in socks:
            s.close()

    def stop(self, deadline: float | None = None) -> None:
        """Close every socket and connection, and wait for their threads,
        each up to 5 s, and all of them until ``deadline`` (monotonic)
        when given."""
        def wait() -> float:
            if deadline is None:
                return 5.0
            return max(0.0, min(5.0, deadline - time.monotonic()))
        self._stop.set()
        self._close_sockets()
        for t in self._threads:
            t.join(timeout=wait())
        self._threads.clear()
        with self._conns_lock:
            conns = dict(self._conns)
        for c in conns:
            c.hang_up()              # each thread closes its own
        for t in conns.values():
            t.join(timeout=wait())
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    # Connections.

    def _accept_loop(self, sock: ServerSocket) -> None:
        host = sock.address[0]
        why = "the listening socket closed"
        try:
            while not self._stop.is_set():
                conn = sock.accept(self._stop)
                if conn is None:
                    break
                t = threading.Thread(target=self._serve_conn, args=(conn,), daemon=True,
                                     name=f"gmlx-cluster-conn-{conn.peer}")
                src = _host_of(conn.peer)
                reject = False
                start_err = None
                victim = None
                with self._conns_lock:
                    if self._stop.is_set():
                        conn.close()
                        return
                    same = [c for c, s_src in self._preauth.items() if s_src == src]
                    if len(same) >= PREAUTH_PER_SOURCE:
                        reject = not any(c not in self._hello_ok for c in same)
                    elif len(self._preauth) >= PREAUTH_MAX:
                        reject = not any(c not in self._hello_ok for c in self._preauth)
                    if not reject:
                        self._preauth[conn] = src
                        self._conns[conn] = t
                        try:
                            self._start_thread(t)
                        except Exception as e:   # no thread left to serve it
                            self._preauth.pop(conn, None)
                            self._conns.pop(conn, None)
                            start_err = e
                        else:
                            # Room is made while holding _conns_lock so conn cannot
                            # leave _preauth or acquire _hello_ok before eviction runs.
                            victim = self._make_room(conn, src)
                if reject:
                    self._note_drop(f"from {conn.peer}")
                    conn.close()
                    continue
                if start_err is not None:
                    self._note_drop(f"from {conn.peer}, with no thread to serve it ({start_err})")
                    conn.close()
                    continue
                if victim is not None:   # counted first: the hang-up is what a peer sees
                    self._note_drop(f"from {victim.peer}")
                    victim.hang_up()     # its own thread closes it
        except Exception as e:       # an accept error ends this socket, logged below
            why = f"{type(e).__name__}: {e}"
        self._accept_ended(host, why)

    def _start_thread(self, t: threading.Thread) -> None:
        t.start()

    def _make_room(self, new: Conn, src: str):
        """The connection waiting in the handshake that ``new``, from
        ``src``, displaces, taken out of the table, or None. It is chosen
        among those from ``src`` when ``src`` has PREAUTH_PER_SOURCE others
        waiting, else among all when PREAUTH_MAX others wait: the oldest
        that has sent nothing, else the oldest. One marked by ``_protect``,
        as a paired Mac's is once its HELLO is answered, is never chosen:
        when every one of the pool is, ``new`` itself is closed. Called
        under the connections lock."""
        if new not in self._preauth:
            return None
        others = [c for c in self._preauth if c is not new]
        same = [c for c in others if self._preauth[c] == src]
        if len(same) >= PREAUTH_PER_SOURCE:
            pool = same
        elif len(others) >= PREAUTH_MAX:
            pool = others
        else:
            return None
        pool = [c for c in pool if c not in self._hello_ok]
        victim = next((c for c in pool if not c.bytes_in), pool[0]) if pool else new
        del self._preauth[victim]
        self._evicted.add(victim)
        return victim

    def _protect(self, conn: Conn, node_id) -> None:
        """Mark ``conn``, whose HELLO named ``node_id`` and is answered, as
        one no new connection closes. ``node_id`` is ``_PAIRING`` for a
        pairing HELLO, whose id is unknown here, so all of those share one
        count. A node id holds PREAUTH_PER_SOURCE such marks at most, and
        all ids together PREAUTH_MAX - 1; past either the oldest it counts
        loses its mark. An id is no secret and a pairing HELLO's is made
        up, so without these caps a party could hold every handshake slot.
        The newest keeps the mark, so a paired Mac's handshake, sent a
        moment after its HELLO is answered, is not left open by a party
        naming its id earlier. Called under the connections lock."""
        same = [c for c, n in self._hello_ok.items() if n == node_id]
        for c in same[:max(0, len(same) - PREAUTH_PER_SOURCE + 1)]:
            del self._hello_ok[c]
        for c in list(self._hello_ok)[:max(0, len(self._hello_ok) - PREAUTH_MAX + 2)]:
            del self._hello_ok[c]
        self._hello_ok[conn] = node_id

    def _forget(self, conn: Conn) -> None:
        """Take a connection that has ended out of every table."""
        with self._conns_lock:
            self._preauth.pop(conn, None)
            self._hello_ok.pop(conn, None)
            self._authing.pop(conn, None)
            self._sessions.pop(conn, None)
            self._conns.pop(conn, None)
            self._evicted.discard(conn)

    def _note_drop(self, what: str) -> None:
        """Count a connection closed out of the handshake, and log one
        line for them at most every DROP_LOG_EVERY_S."""
        now = self.clock()
        with self._conns_lock:
            self._drops += 1
            if self._drop_log_at is not None and now < self._drop_log_at:
                return
            n, self._drops = self._drops, 0
            self._drop_log_at = now + DROP_LOG_EVERY_S
        _log.warning("cluster: closed %d connection%s waiting in the handshake, the last "
                     "%s: at most %d wait at once and %d from one address, and this line "
                     "comes at most once in %g s", n, "" if n == 1 else "s", what,
                     PREAUTH_MAX, PREAUTH_PER_SOURCE, DROP_LOG_EVERY_S)

    def _note_refusal(self, line: str) -> None:
        """Log ``line``, a connection refused or broken before it proved
        the key, unless such a line came in the last DROP_LOG_EVERY_S;
        then only count it, and the next line says how many."""
        now = self.clock()
        with self._conns_lock:
            if self._refusal_log_at is not None and now < self._refusal_log_at:
                self._refusals += 1
                return
            n, self._refusals = self._refusals, 0
            self._refusal_log_at = now + DROP_LOG_EVERY_S
        if n:
            line += (f"; {n} other handshake{'' if n == 1 else 's'} refused or broken "
                     "before a proof since the last such line went unlogged, as such a "
                     f"line comes at most once in {DROP_LOG_EVERY_S:g} s")
        _log.warning(line)

    def _accept_ended(self, host: str, why: str) -> None:
        """An accept loop ended without ``stop``: log it and turn off."""
        with self._conns_lock:
            if self._stop.is_set() or not self.active:
                return
            self.active = False
        self.refusal = (f"cluster: stopped listening on {host} port {self.port}: {why}; "
                        "the cluster is off in this process")
        _log.warning(self.refusal)
        self._close_sockets()

    def _next_epoch(self) -> int:
        with self._epoch_lock:
            with self._conns_lock:
                used = {s.epoch for s in self._sessions.values()}
            for _ in range(0xFFFF):
                self._epoch = self._epoch % 0xFFFF + 1
                if self._epoch not in used:
                    return self._epoch
            self._epoch = self._epoch % 0xFFFF + 1
            return self._epoch

    def _pairing_keys(self) -> list[tuple[bytes, str | None, bool]]:
        """``(key, name, handed)`` of each pairing a joiner may prove here:
        the code of expect_pairing until it expires, then each one another
        process waits on in the pending folder (``handed``). A code another
        joiner took is offered too, so a late joiner that proves it is told
        so by the claim."""
        out = []
        with self._pair_lock:
            if self._pair_disarmed:
                return []
            own = self._pair_key, self._pair_name, self._pair_expires
        if own[0] is not None and time.time() < own[2]:
            out.append((own[0], own[1], False))
        try:
            handed = self.home.pending_keys()
        except (pairing.PairingError, OSError):
            handed = []
        out += [(k, n, True) for k, n in handed if k != own[0]]
        return out

    def _send(self, conn: Conn, frame: Frame) -> None:
        conn.send(frame, deadline=time.monotonic() + CONTROL_TIMEOUT_S)

    def _refuse(self, conn: Conn, req: Frame, status: Status, message: str) -> None:
        try:
            self._send(conn, req.reply(status=status, meta={"error": message}))
        except ClusterLinkError:
            pass
        conn.close()

    def _serve_conn(self, conn: Conn) -> None:
        session = None
        try:
            try:
                session = self._handshake(conn)
            except ClusterLinkError as e:
                with self._conns_lock:
                    evicted = conn in self._evicted
                    # The proof takes a connection out of the waiting table.
                    proved = not evicted and conn not in self._preauth
                if proved:
                    _log.warning("cluster: dropped a connection from %s in the handshake "
                                 "after it proved the key: %s", conn.peer, e)
                elif not evicted:        # an eviction is counted in its own line
                    self._note_refusal(f"cluster: dropped a connection from {conn.peer} "
                                       f"in the handshake: {e}")
                return
            finally:
                with self._conns_lock:
                    self._preauth.pop(conn, None)
                    self._hello_ok.pop(conn, None)
                    self._authing.pop(conn, None)
            if session is not None:
                self._serve_session(session)
        except ClusterProtocolError as e:
            _log.warning("cluster: closed the link from %s: %s", session.name if session
                         else conn.peer, e)
        except ClusterLinkError as e:
            _log.info("cluster: the link from %s ended: %s", session.name if session
                      else conn.peer, e)
        except Exception:  # a handler bug must not take the listener down
            _log.exception("cluster: connection from %s failed", conn.peer)
        finally:
            # The end hooks run before the connection leaves the tables, so
            # a stop that waits for its thread waits for them too.
            conn.close()
            try:
                if session is not None:
                    self._session_ended(session)
            finally:
                self._forget(conn)

    def _session_ended(self, s: Session) -> None:
        for fn in list(self._enders):
            try:
                fn(s)
            except Exception:  # one hook's bug must not skip the others
                _log.exception("cluster: the end of the link from %s failed", s.name)

    def _refuse_logged(self, conn: Conn, req: Frame, status: Status, message: str,
                       who: str, *, proved: bool = False, logged: str | None = None) -> None:
        """Refuse ``req`` with ``message`` and log ``logged`` (else the
        message): always for a party that ``proved`` the key, else at the
        rate of :meth:`_note_refusal`."""
        line = f"cluster: refused {who}: {logged or message}"
        if proved:
            _log.warning(line)
        else:
            self._note_refusal(line)
        self._refuse(conn, req, status, message)

    def _handshake(self, conn: Conn) -> Session | None:
        due = time.monotonic() + CONTROL_TIMEOUT_S
        hello = conn.recv(deadline=due, preauth=True)
        who = conn.peer
        if hello.op != Op.HELLO:
            self._refuse_logged(conn, hello, Status.E_PROTO, "the first frame must be HELLO",
                                who)
            return None
        theirs = hello.meta or {}
        raw_id, raw_nonce = theirs.get("node_id"), theirs.get("nonce")
        if not pairing.is_node_id(raw_id) or not pairing.is_nonce(raw_nonce):
            self._refuse_logged(conn, hello, Status.E_PROTO,
                                "HELLO carries a node id and a nonce of the issued forms", who)
            return None
        id_c, nonce_c = str(raw_id), str(raw_nonce)
        named = identity.clean_name(identity.peer_text(theirs.get("name")))
        who = f"{named or id_c} ({conn.peer})"
        try:
            mine = self.mine()
        except pairing.PairingError as e:
            self._refuse_logged(conn, hello, Status.E_AUTH,
                                f"the pairing store on {self.name} cannot be read; its "
                                "log says why", who, logged=str(e))
            return None
        if id_c == mine["node_id"]:
            self._refuse_logged(conn, hello, Status.E_AUTH, identity.same_node(
                self.name, other=named or "the Mac that connected"), who)
            return None
        refusal = identity.proto_refusal(mine, theirs)
        if refusal is not None:
            self._refuse_logged(conn, hello, *refusal, who)
            return None
        pairing_req = theirs.get("purpose") == "pair"
        peer = None
        if pairing_req:
            # The joiner's one proof is checked against each code waiting
            # here, so a guess gets one try per waiting code.
            keys = self._pairing_keys()
            if not keys:
                self._refuse_logged(conn, hello, Status.E_AUTH,
                                    f"no pairing is waiting on {self.name}; run `gmlx "
                                    "cluster pair` there first", who)
                return None
        else:
            try:
                peer = self.home.find_id(id_c)
            except pairing.PairingError as e:
                # The party has proved nothing: the store's path and the
                # parser's words stay in this Mac's log.
                self._refuse_logged(conn, hello, Status.E_AUTH,
                                    f"the pairing store on {self.name} cannot be read; its "
                                    "log says why", who, logged=str(e))
                return None
            if peer is None:
                self._refuse_logged(
                    conn, hello, Status.E_AUTH,
                    f"{self.name} is not paired with "
                    f"{identity.peer_text(theirs.get('name')) or id_c!r}; run `gmlx "
                    "cluster pair` on one Mac and `gmlx cluster pair CODE` on the other",
                    who)
                return None
            try:
                keys = [(peer.key_bytes(), None, False)]
            except ValueError:
                self._refuse_logged(conn, hello, Status.E_AUTH,
                                    f"the key {self.name} keeps for {peer.name} is damaged; "
                                    "pair the two Macs again", who)
                return None
        nonce_s = pairing.new_nonce()
        with self._conns_lock:
            if conn in self._preauth:
                self._protect(conn, _PAIRING if pairing_req else id_c)
        self._send(conn, hello.reply(meta={**identity.hello_fields(mine), "nonce": nonce_s}))
        auth = conn.recv(deadline=time.monotonic() + CONTROL_TIMEOUT_S, preauth=True)
        if auth.op != Op.AUTH:
            self._refuse_logged(conn, auth, Status.E_PROTO, "AUTH must follow HELLO", who)
            return None
        id_s = mine["node_id"]
        mac = (auth.meta or {}).get("mac")
        match = next((k for k in keys
                      if pairing.verify(k[0], "client", nonce_c, nonce_s, id_c, id_s, mac)),
                     None)
        if match is None:
            self._refuse_logged(conn, auth, Status.E_AUTH,
                                "the pairing code does not match" if pairing_req
                                else "the peer key does not match; pair the two Macs again",
                                who)
            return None
        key, alias, handed = match
        # The proof is the commit point: from here no new connection can
        # displace this one. Reserve the peer's session slot (or a pairing
        # AUTH #2 slot) before leaving _preauth so AUTH #2 waiters stay bounded.
        cap_hit: tuple[int, bool] | None = None
        with self._conns_lock:
            if conn in self._evicted:
                return None
            self._preauth.pop(conn, None)
            self._hello_ok.pop(conn, None)
            if pairing_req:
                in_pair = sum(1 for nid in self._authing.values() if nid == _PAIRING)
                if in_pair >= PREAUTH_PER_SOURCE:
                    cap_hit = (in_pair, True)
                else:
                    self._authing[conn] = _PAIRING
            else:
                held = (sum(1 for o in self._sessions.values() if o.peer.node_id == id_c)
                        + sum(1 for nid in self._authing.values() if nid == id_c))
                if held >= SESSIONS_PER_PEER:
                    cap_hit = (held, False)
                else:
                    self._authing[conn] = id_c
        if cap_hit is not None:
            held_n, is_pair = cap_hit
            peer_label = peer.name if peer is not None else who
            msg = (f"{self.name} already has {held_n} pairing handshakes in flight"
                   if is_pair else
                   f"{self.name} already holds {held_n} links from {peer_label}, "
                   "the most one Mac may hold; close some there, or wait "
                   "for links that stopped answering to end")
            self._refuse_logged(conn, auth, Status.E_BUSY, msg, who, proved=True)
            return None
        # The peer has proved the key: it gets this Mac's proof, node fields
        # and epoch (0 for pairing, which never opens a session). It checks the
        # fields and, only when it takes them, sends its own, so neither side
        # stores a pairing the other refused.
        epoch = 0 if pairing_req else self._next_epoch()
        self._send(conn, auth.reply(
            meta={"mac": pairing.proof(key, "server", nonce_c, nonce_s, id_c, id_s),
                  "node": identity.node_fields(mine)}, aux=epoch))
        info = conn.recv(deadline=time.monotonic() + CONTROL_TIMEOUT_S, preauth=True)
        node = identity.peer_node_fields(info.meta) if info.op == Op.AUTH else None
        if node is None:
            self._refuse_logged(conn, info, Status.E_PROTO,
                                "a second AUTH with the node fields must follow AUTH", who,
                                proved=True)
            return None
        theirs = {**theirs, **node}
        refusal = identity.version_refusal(mine, theirs)
        if refusal is not None:
            self._refuse_logged(conn, info, *refusal, who, proved=True)
            return None
        if pairing_req:
            self._pair(conn, info, theirs, key, nonce_c, nonce_s, alias, who, handed)
            return None
        assert peer is not None          # a link's HELLO found its record
        session = Session(self, conn, peer, theirs, epoch)
        with self._conns_lock:
            self._authing.pop(conn, None)
            held = sum(1 for o in self._sessions.values() if o.peer.node_id == id_c)
            if held < SESSIONS_PER_PEER:
                self._sessions[conn] = session
        if held >= SESSIONS_PER_PEER:
            self._refuse_logged(conn, info, Status.E_BUSY,
                                f"{self.name} already holds {held} links from {peer.name}, "
                                f"the most one Mac may hold; close some there, or wait "
                                "for links that stopped answering to end", who, proved=True)
            return None
        self._send(conn, info.reply())
        # Where the peer connected from heals its record after its address
        # changes. A HELLO that names no port (status, plan and push listen
        # on none) moves the host and keeps the stored port. Preserve a
        # stored non-loopback host against loopback (e.g. SSH-forwarded)
        # connects when this listener itself binds a non-loopback address.
        port = identity.port_of(theirs.get("port"))
        non_loopback_listener = self._bound_non_loopback
        try:
            self.home.update_address(id_c, _host_of(conn.peer), port,
                                     expected_key=peer.key,
                                     preserve_non_loopback=non_loopback_listener)
        except (pairing.PairingError, OSError):
            pass
        return session

    def _pair(self, conn: Conn, info: Frame, theirs: dict, key: bytes, nonce_c: str,
              nonce_s: str, alias: str | None, who: str, handed: bool) -> None:
        """Store a pairing that passed both checks, then answer OK, so the
        joiner stores it only once this Mac has. A store that fails is
        refused with E_INTERNAL and its reason, and an OK that does not go
        out takes the store back. The code can be proved again only once
        that take-back is written; otherwise the pairing ends with the
        error. The waiting command learns the outcome from ``paired`` and
        ``pair_error``, or, for a pairing ``handed`` over in the pending
        folder, from its document. Either code is claimed first, the
        listener's own under its lock and a handed one in its document, so
        of two joiners that proved one code the second is refused, as is
        one whose code was withdrawn."""
        if handed:
            try:
                why_not = self.home.claim_pending(key)
            except (pairing.PairingError, OSError) as e:
                why = f"{self.name} could not claim the pairing: {e}"
                _log.warning("cluster: refused %s: %s", who, why)
                self._refuse(conn, info, Status.E_INTERNAL, why)
                return
        else:
            why_not = self._claim_own(key)
        if why_not is not None:
            self._refuse_logged(conn, info, Status.E_AUTH, (
                f"{self.name} could not store the pairing with this code; start a new "
                "pairing" if why_not == "failed" else
                _CLAIM_REFUSALS.get(why_not, "the pairing code was withdrawn")), who,
                proved=True)
            return
        try:
            rec, old = self._store_pairing(conn, theirs, key, nonce_c, nonce_s, alias)
        except (pairing.PairingError, OSError) as e:
            why = f"{self.name} could not store the pairing: {e}"
            _log.warning("cluster: refused %s: %s", who, why)
            if handed:
                self._settle(key, {"error": why, "failed": True})
            else:
                self._end_own(key, spent=False, failed=True)
                self.pair_error = why
            self._refuse(conn, info, Status.E_INTERNAL, why)
            return
        try:
            self._send(conn, info.reply())
        except ClusterLinkError:
            left = self._unstore_pairing(rec, old)
            if left is None:
                if handed:
                    self._release(key)
                else:
                    self._end_own(key, spent=False)
            else:
                why = (f"{self.name} stored the pairing, its answer did not reach the other "
                       f"Mac, and it could not take the pairing back: {left}")
                if handed:
                    self._settle(key, {"error": why})
                else:
                    self._end_own(key, spent=True)
                    self.pair_error = why
            raise
        conn.close()
        _log.warning("cluster: paired with %s", rec.name)
        if handed:
            self._settle(key, {"paired": rec.node_id})
        else:
            self._end_own(key, spent=True)
            self.paired_record = rec
            self.paired.set()

    def _claim_own(self, key: bytes) -> str | None:
        """Claim the code of expect_pairing for one joiner, as claim_pending
        does a handed one: None once claimed, else "withdrawn", "failed",
        "taken" or "expired"."""
        with self._pair_lock:
            if self._pair_key != key:
                return "withdrawn"
            if self._pair_failed:
                return "failed"
            if self._pair_taken or self._pair_spent:
                return "taken"
            if time.time() >= self._pair_expires:
                return "expired"
            self._pair_taken = True
        return None

    def _end_own(self, key: bytes, *, spent: bool, failed: bool = False) -> None:
        """Give the claim on the code of expect_pairing back, or with
        ``spent`` retire the code, or with ``failed`` end it as a store
        that failed."""
        with self._pair_lock:
            if self._pair_key == key:
                self._pair_taken = False
                self._pair_spent = self._pair_spent or spent
                self._pair_failed = self._pair_failed or failed

    def _settle(self, key: bytes, outcome: dict) -> None:
        """Write the outcome of a pairing handed over in the pending folder
        into its document, for the command that waits on it."""
        try:
            if not self.home.settle_pending(key, outcome):
                _log.warning("cluster: the document of a pairing handed over by `gmlx "
                             "cluster pair` was gone when it ended (%s)",
                             ", ".join(f"{k} {v}" for k, v in outcome.items()))
        except (pairing.PairingError, OSError) as e:
            _log.warning("cluster: could not tell the waiting `gmlx cluster pair` how its "
                         "pairing ended: %s", e)

    def _release(self, key: bytes) -> None:
        try:
            self.home.release_pending(key)
        except (pairing.PairingError, OSError) as e:
            _log.warning("cluster: could not release the claim on a handed pairing: %s", e)

    def _store_pairing(self, conn: Conn, theirs: dict, key: bytes, nonce_c: str,
                       nonce_s: str, alias: str | None
                       ) -> tuple[pairing.PeerRecord, pairing.PeerRecord | None]:
        """Store the joiner; returns its record and the one it replaced."""
        host = _host_of(conn.peer)
        port = identity.port_of(theirs.get("port"))
        return self.home.replace_peer(pairing.PeerRecord(
            node_id=theirs["node_id"],
            # The name this Mac keeps is a node name a config can pin.
            name=(identity.clean_name(alias or "")
                  or identity.clean_name(identity.peer_text(theirs.get("name")))
                  or "peer"),
            key=pairing.peer_key(key, nonce_c, nonce_s).hex(), host=host, port=port,
            paired_at=time.time()), own=self.name)

    def _unstore_pairing(self, rec: pairing.PeerRecord, old: pairing.PeerRecord | None
                         ) -> str | None:
        """Put the peer store back as it was before ``rec``, while it still
        holds ``rec``. None once that is written; otherwise what this Mac
        keeps instead, which is logged too."""
        try:
            if self.home.revert_peer(rec, old):
                return None
        except (pairing.PairingError, OSError) as e:
            left = (f"this Mac keeps the new key for {rec.name}, which that Mac did not "
                    "store; pair the two Macs again" if old is not None else
                    f"this Mac keeps a pairing with {rec.name} that Mac did not store; run "
                    f"`gmlx cluster remove {rec.name}`")
            _log.warning("cluster: could not take back the pairing with %s (%s); %s",
                         rec.name, e, left)
            return left
        left = (f"the record for {rec.name} changed in the store meanwhile; `gmlx cluster "
                "status` shows what this Mac keeps")
        _log.warning("cluster: did not take back the pairing with %s: %s", rec.name, left)
        return left

    def _flags(self, s: Session) -> int:
        return 0 if self.reply_flags is None else int(self.reply_flags(s))

    def _stamp(self, s: Session, reply: Frame) -> Frame:
        """``reply`` with what every reply on ``s`` carries: the session's
        flags and the host's fields."""
        reply.flags |= self._flags(s)
        extra = None
        if self.reply_meta is not None:
            try:
                extra = self.reply_meta(s, reply)
            except TypeError:
                extra = self.reply_meta(s)
        if extra:
            reply.meta = {**(reply.meta or {}), **extra}
        return reply

    def _serve_session(self, s: Session) -> None:
        conn = s.conn
        stall = self.timeouts.timeout_s
        while not self._stop.is_set() and not conn.closed:
            # Drop the previous request/reply payload before blocking on recv.
            req = reply = None
            try:
                req = conn.recv(deadline=None, stall_s=stall, drain_oversize=True)
            except ClusterFrameTooLarge as big:
                gone = self._unpaired(s)
                if gone is not None:
                    _log.warning("cluster: closed the link from %s: %s", s.name, gone)
                    h = big.header
                    if not (h.flags & Flag.NO_REPLY):
                        msg = (f"{self.name}: {gone}" if "cannot be read" in gone else
                               f"{self.name} no longer pairs with this Mac: {gone}; pair "
                               "the two Macs again")
                        self._refuse(
                            conn,
                            Frame(op=h.op, seq=h.seq, model=h.model, handle=h.handle),
                            Status.E_AUTH,
                            msg,
                        )
                    return
                self._too_large(s, big, stall)
                continue
            if req.is_reply:
                raise ClusterProtocolError(f"{s.name}: a reply where a request belongs")
            op = req.op
            if op == Op.BYE:
                return
            gone = self._unpaired(s)
            if gone is not None:
                _log.warning("cluster: closed the link from %s: %s", s.name, gone)
                if not req.has(Flag.NO_REPLY):
                    msg = (f"{self.name}: {gone}" if "cannot be read" in gone else
                           f"{self.name} no longer pairs with this Mac: {gone}; pair "
                           "the two Macs again")
                    self._refuse(conn, req, Status.E_AUTH, msg)
                return
            if op == Op.PING:
                if not req.has(Flag.NO_REPLY):
                    self._send(conn, self._stamp(s, req.reply()))
                continue
            if op == Op.STAT:
                if not req.has(Flag.NO_REPLY):
                    self._send(conn, self._stamp(s, self._stat_reply(req)))
                continue
            fn = self._handlers.get(op)
            if fn is None:
                if not req.has(Flag.NO_REPLY):
                    self._send(conn, self._stamp(s, req.reply(
                        status=Status.E_REFUSED,
                        meta={"error": f"{protocol.op_name(op)} is not served by "
                                       f"{self.name}"})))
                continue
            reply = fn(s, req)
            if reply is not None:
                if not req.has(Flag.NO_REPLY):
                    conn.send(self._stamp(s, reply), deadline=None, stall_s=stall)
                if reply.status in CLOSING:
                    return               # the other end closes on it too

    def _unpaired(self, s: Session) -> str | None:
        """Why the pairing ``s`` proved is gone, or None. Once one is,
        every other link whose pairing is gone too is hung up, so a
        removed or re-paired Mac keeps no link here past its next request
        on any link."""
        why = s.watch.gone() if s.watch is not None else None
        if why is None:
            return None
        with self._conns_lock:
            others = [o for o in self._sessions.values() if o is not s]
        for o in others:
            theirs = o.watch.gone() if o.watch is not None else None
            if theirs is not None:
                _log.warning("cluster: closed the link from %s: %s", o.name, theirs)
                o.conn.hang_up()
        return why

    def _too_large(self, s: Session, big: ClusterFrameTooLarge, stall: float) -> None:
        """Answer E_MEMORY to a request whose payload this Mac had no room
        for and has read into nothing; the link stays open."""
        h = big.header                   # a request that expects a reply
        _log.warning("cluster: %s sent %s; answered E_MEMORY", s.name, big)
        s.conn.send(self._stamp(s, Frame(op=h.op | protocol.REPLY, seq=h.seq, model=h.model,
                                         status=Status.E_MEMORY, handle=h.handle,
                                         meta={"error": f"{self.name}: {big}"})),
                    deadline=None, stall_s=stall)

    def _stat_reply(self, req: Frame) -> Frame:
        mine = self.mine()
        meta = {"name": self.name, "node_id": mine["node_id"], "chip": mine["chip"],
                "gpu_cores": identity.gpu_cores(), "ram": mine["ram"], "gmlx": mine["gmlx"],
                "offer_bytes": None, "models": [], "segments": []}
        stats = protocol.Stats()
        if self.stat_provider is not None:
            extra, stats = self.stat_provider()
            meta.update(extra)
        return req.reply(meta=meta, stats=stats)
