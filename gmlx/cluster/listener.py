"""The cluster port: where paired Macs connect.

The listener binds the Thunderbolt bridge interface and loopback only. It
never binds a wildcard address or another interface's link-local address:
``fe80::`` on Wi-Fi or Ethernet reaches the LAN, and frames after AUTH
carry no MAC. When the port is taken, as by a second ``gmlx serve`` on the
same Mac, it logs one line and the process runs with the cluster off.

Every connection starts with HELLO and AUTH (see :mod:`gmlx.cluster.link`).
After AUTH a connection takes PING, STAT and BYE here, and the ops that
later layers register with :meth:`Listener.handle`.
"""
from __future__ import annotations

import errno
import ipaddress
import logging
import threading
import time
from typing import Callable

from . import discovery, identity, pairing, protocol
from .errors import ClusterLinkError, ClusterProtocolError, Status
from .link import CONTROL_TIMEOUT_S
from .protocol import Flag, Frame, Op
from .transport import Conn, ServerSocket, TcpTransport, Transport

_log = logging.getLogger(__name__)

LOOPBACK = "127.0.0.1"

# (meta, stats) for a STAT reply.
StatProvider = Callable[[], "tuple[dict, protocol.Stats]"]
# handler(session, frame) -> reply frame, or None for a NO_REPLY op.
Handler = Callable[["Session", Frame], "Frame | None"]


def _is_address(text: str) -> bool:
    try:
        ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    return True


def bind_addresses(bind: str, *, bridge: str | None = None,
                   addrs_of: Callable[[str], discovery.InterfaceAddrs] | None = None
                   ) -> list[str]:
    """The addresses ``cluster.bind`` names, loopback always among them.
    ``thunderbolt`` is the Thunderbolt bridge's IPv4 and link-local IPv6
    addresses; an interface name is that interface's; an address is itself."""
    addrs_of = addrs_of or discovery.interface_addrs
    out: list[str] = []
    if bind == "loopback":
        pass
    elif bind == "thunderbolt":
        dev = bridge if bridge is not None else discovery.thunderbolt_bridge()
        if dev:
            a = addrs_of(dev)
            out += [*a.ipv4, *a.ipv6_link_local]
    elif _is_address(bind):
        out.append(bind)
    else:
        a = addrs_of(bind)
        out += [*a.ipv4, *a.ipv6_link_local]
    out.append(LOOPBACK)
    return list(dict.fromkeys(out))


class Session:
    """One accepted connection, after AUTH."""

    def __init__(self, listener: "Listener", conn: Conn, peer: pairing.PeerRecord | None,
                 hello: dict, epoch: int):
        self.listener = listener
        self.conn = conn
        self.peer = peer
        self.hello = hello
        self.epoch = epoch

    @property
    def name(self) -> str:
        return self.peer.name if self.peer else str(self.hello.get("name") or self.conn.peer)


class Listener:
    """The cluster listener of one process.

    ``start`` binds and returns False when the port is taken. ``stop`` closes
    every socket and connection. For a pairing, ``expect_pairing`` holds the
    key derived from the printed code until a peer proves it, or the code
    expires; a pairing written by another process (``ClusterHome.pending``)
    is honored too.
    """

    def __init__(self, home: pairing.ClusterHome, *, name: str, port: int,
                 bind: str = "thunderbolt", transport: Transport | None = None,
                 addresses: list[str] | None = None,
                 stat_provider: StatProvider | None = None):
        self.home = home
        self.name = name
        self.port = port
        self.bind = bind
        self.transport = transport or TcpTransport()
        self._want = addresses
        self.stat_provider = stat_provider
        self.addresses: list[str] = []
        self.active = False
        self.refusal: str | None = None
        self._sockets: list[ServerSocket] = []
        self._threads: list[threading.Thread] = []
        self._conns: dict = {}           # Conn -> its thread
        self._conns_lock = threading.Lock()
        self._stop = threading.Event()
        self._epoch = 0
        self._handlers: dict[int, Handler] = {}
        self._pair_key: bytes | None = None
        self._pair_expires = 0.0
        self._pair_name: str | None = None
        self.paired = threading.Event()
        self.paired_record: pairing.PeerRecord | None = None
        self._mine: dict | None = None

    # Setup.

    def mine(self) -> dict:
        if self._mine is None:
            self._mine = {**identity.node_info(self.home.node_id(), self.name),
                          "port": self.port}
        return self._mine

    def handle(self, op: int, fn: Handler) -> None:
        self._handlers[int(op)] = fn

    def expect_pairing(self, key: bytes, expires: float, name: str | None = None) -> None:
        self._pair_key, self._pair_expires, self._pair_name = key, expires, name
        self.paired.clear()
        self.paired_record = None

    def start(self) -> bool:
        if self.active:
            return True
        want = self._want if self._want is not None else bind_addresses(self.bind)
        port = self.port
        for host in want:
            try:
                sock = self.transport.listen(host, port)
            except OSError as e:
                if e.errno == errno.EADDRINUSE:
                    self.refusal = (f"cluster port {port} is in use on {host}, by another "
                                    "gmlx serve or cluster command; the cluster is off in "
                                    "this process")
                    _log.warning(self.refusal)
                    self._close_sockets()
                    return False
                _log.info("cluster: cannot listen on %s port %s: %s", host, port, e)
                continue
            if port == 0:
                port = sock.address[1]
            self._sockets.append(sock)
            self.addresses.append(host)
        if not self._sockets:
            self.refusal = f"cluster: no address to listen on port {self.port}"
            _log.warning(self.refusal)
            return False
        self.port = port
        if self._mine is not None:
            self._mine["port"] = port
        self.active = True
        self._stop.clear()
        for sock in self._sockets:
            t = threading.Thread(target=self._accept_loop, args=(sock,), daemon=True,
                                 name=f"gmlx-cluster-accept-{sock.address[0]}")
            t.start()
            self._threads.append(t)
        return True

    def _close_sockets(self) -> None:
        for s in self._sockets:
            s.close()
        self._sockets.clear()
        self.addresses.clear()

    def stop(self) -> None:
        """Close every socket and connection, and wait for their threads."""
        self._stop.set()
        self._close_sockets()
        for t in self._threads:
            t.join(timeout=5)
        self._threads.clear()
        with self._conns_lock:
            conns = dict(self._conns)
        for c in conns:
            c.close()
        for t in conns.values():
            t.join(timeout=5)
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    # Connections.

    def _accept_loop(self, sock: ServerSocket) -> None:
        while not self._stop.is_set():
            conn = sock.accept(self._stop)
            if conn is None:
                return
            t = threading.Thread(target=self._serve_conn, args=(conn,), daemon=True,
                                 name=f"gmlx-cluster-conn-{conn.peer}")
            with self._conns_lock:
                if self._stop.is_set():
                    conn.close()
                    return
                self._conns[conn] = t
            t.start()

    def _next_epoch(self) -> int:
        self._epoch = self._epoch % 0xFFFF + 1
        return self._epoch

    def _pending_pair(self) -> tuple[bytes, str | None] | None:
        if self._pair_key is not None and time.time() < self._pair_expires:
            return self._pair_key, self._pair_name
        try:
            doc = self.home.pending()
        except pairing.PairingError:
            return None
        if doc is None:
            return None
        return bytes.fromhex(doc["key"]), doc.get("name")

    def _send(self, conn: Conn, frame: Frame) -> None:
        conn.send(frame, deadline=time.monotonic() + CONTROL_TIMEOUT_S)

    def _refuse(self, conn: Conn, req: Frame, status: Status, message: str) -> None:
        try:
            self._send(conn, req.reply(status=status, meta={"error": message}))
        except ClusterLinkError:
            pass
        conn.close()

    def _serve_conn(self, conn: Conn) -> None:
        try:
            session = self._handshake(conn)
            if session is not None:
                self._serve_session(session)
        except ClusterLinkError as e:
            _log.debug("cluster: %s", e)
        except Exception:  # a handler bug must not take the listener down
            _log.exception("cluster: connection from %s failed", conn.peer)
        finally:
            conn.close()
            with self._conns_lock:
                self._conns.pop(conn, None)

    def _handshake(self, conn: Conn) -> Session | None:
        due = time.monotonic() + CONTROL_TIMEOUT_S
        hello = conn.recv(deadline=due, preauth=True)
        if hello.op != Op.HELLO:
            self._refuse(conn, hello, Status.E_PROTO, "the first frame must be HELLO")
            return None
        theirs = hello.meta or {}
        mine = self.mine()
        refusal = identity.hello_refusal(mine, theirs)
        if refusal is not None:
            _log.warning("cluster: refused %s: %s", theirs.get("name") or conn.peer,
                         refusal[1])
            self._refuse(conn, hello, *refusal)
            return None
        id_c, nonce_c = theirs.get("node_id"), theirs.get("nonce")
        if not isinstance(id_c, str) or not isinstance(nonce_c, str):
            self._refuse(conn, hello, Status.E_PROTO, "HELLO carries a node id and a nonce")
            return None
        pairing_req = theirs.get("purpose") == "pair"
        peer = None
        if pairing_req:
            pend = self._pending_pair()
            if pend is None:
                self._refuse(conn, hello, Status.E_AUTH,
                             f"no pairing is waiting on {self.name}; run `gmlx cluster pair` "
                             "there first")
                return None
            key, alias = pend
        else:
            try:
                peer = self.home.find(id_c)
            except pairing.PairingError as e:
                self._refuse(conn, hello, Status.E_AUTH, str(e))
                return None
            if peer is None:
                self._refuse(conn, hello, Status.E_AUTH,
                             f"{self.name} is not paired with {theirs.get('name')!r}; run "
                             "`gmlx cluster pair` on one Mac and `gmlx cluster pair CODE` "
                             "on the other")
                return None
            key, alias = peer.key_bytes(), None
        nonce_s = pairing.new_nonce()
        epoch = self._next_epoch()
        self._send(conn, hello.reply(meta={**mine, "nonce": nonce_s}, aux=epoch))
        auth = conn.recv(deadline=time.monotonic() + CONTROL_TIMEOUT_S, preauth=True)
        if auth.op != Op.AUTH:
            self._refuse(conn, auth, Status.E_PROTO, "AUTH must follow HELLO")
            return None
        id_s = mine["node_id"]
        if not pairing.verify(key, "client", nonce_c, nonce_s, id_c, id_s,
                              (auth.meta or {}).get("mac")):
            _log.warning("cluster: %s failed to prove the %s key",
                         theirs.get("name") or conn.peer,
                         "pairing" if pairing_req else "peer")
            self._refuse(conn, auth, Status.E_AUTH,
                         "the pairing code does not match" if pairing_req
                         else "the peer key does not match; pair the two Macs again")
            return None
        self._send(conn, auth.reply(meta={"mac": pairing.proof(key, "server", nonce_c,
                                                               nonce_s, id_c, id_s)}))
        if pairing_req:
            self._store_pairing(conn, theirs, key, nonce_c, nonce_s, alias)
            conn.close()
            return None
        host = conn.peer.rsplit(":", 1)[0].strip("[]")
        if isinstance(theirs.get("port"), int):
            try:
                self.home.update_address(id_c, host, theirs["port"])
            except pairing.PairingError:
                pass
        return Session(self, conn, peer, theirs, epoch)

    def _store_pairing(self, conn: Conn, theirs: dict, key: bytes, nonce_c: str,
                       nonce_s: str, alias: str | None) -> None:
        host = conn.peer.rsplit(":", 1)[0].strip("[]")
        port = theirs.get("port") if isinstance(theirs.get("port"), int) else None
        rec = self.home.add_peer(pairing.PeerRecord(
            node_id=theirs["node_id"],
            name=alias or identity.clean_name(theirs.get("name") or "") or "peer",
            key=pairing.peer_key(key, nonce_c, nonce_s).hex(), host=host, port=port,
            paired_at=time.time()))
        self._pair_key = None
        try:
            if self.home.pending() is not None:
                self.home.clear_pending()
        except pairing.PairingError:
            pass
        self.paired_record = rec
        self.paired.set()
        _log.warning("cluster: paired with %s", rec.name)

    def _serve_session(self, s: Session) -> None:
        conn = s.conn
        while not self._stop.is_set() and not conn.closed:
            req = conn.recv(deadline=None)
            if req.is_reply:
                raise ClusterProtocolError(f"{s.name}: a reply where a request belongs")
            op = req.op
            if op == Op.BYE:
                return
            if op == Op.PING:
                self._send(conn, req.reply())
                continue
            if op == Op.STAT:
                self._send(conn, self._stat_reply(req))
                continue
            fn = self._handlers.get(op)
            if fn is None:
                if not req.has(Flag.NO_REPLY):
                    self._send(conn, req.reply(
                        status=Status.E_REFUSED,
                        meta={"error": f"{protocol.op_name(op)} is not served by "
                                       f"{self.name}"}))
                continue
            reply = fn(s, req)
            if reply is not None and not req.has(Flag.NO_REPLY):
                conn.send(reply, deadline=None)

    def _stat_reply(self, req: Frame) -> Frame:
        mine = self.mine()
        meta = {"name": self.name, "node_id": mine["node_id"], "chip": mine["chip"],
                "ram": mine["ram"], "gmlx": mine["gmlx"], "offer_bytes": None,
                "models": [], "segments": []}
        stats = protocol.Stats()
        if self.stat_provider is not None:
            extra, stats = self.stat_provider()
            meta.update(extra)
        return req.reply(meta=meta, stats=stats)
