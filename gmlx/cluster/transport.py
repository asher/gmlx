"""Moving frames between nodes.

A :class:`Transport` opens connections and listening sockets; a
:class:`Conn` sends and receives whole frames against an absolute deadline
on the monotonic clock. :class:`TcpTransport` frames over TCP with
``TCP_NODELAY``. An RDMA transport keeps its frames on TCP and moves tensor
payloads beside them, behind the same interface.

Every failure to move bytes, a missed deadline included, closes the
connection and raises :class:`ClusterLinkError`, and a frame that does not
parse raises :class:`ClusterProtocolError`. A payload larger than the
memory of this Mac that is not wired (:func:`payload_room`) is refused
from the header: for a request that expects
a reply, a receive that asks for it reads the frame's bytes into nothing
and raises :class:`ClusterFrameTooLarge` with the connection open, and
otherwise the connection closes. A part of a frame larger than
``RECV_CHUNK`` lands in one anonymous mapping of its exact size, whose
pages are committed only as bytes arrive.
"""
from __future__ import annotations

import abc
import errno
import ipaddress
import logging
import mmap
import os
import selectors
import socket
import struct
import sys
import threading
import time

from . import protocol
from .errors import ClusterFrameTooLarge, ClusterLinkError, ClusterProtocolError

_log = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 3.0
# A part of a frame up to this size is read into a bytearray; a larger one
# into an anonymous mapping. A discarded payload is read in pieces of it.
RECV_CHUNK = 1 << 20
# Largest oversize frame payload+body drained to keep a link open; past this
# the link closes instead of reading unbounded bytes from the peer.
MAX_DRAIN_BYTES = 64 << 20
# The most bytes one send or receive call moves: macOS refuses a call of
# more than 2 GiB with EINVAL.
IO_MAX = 1 << 30
# macOS binds a socket to one interface with these (netinet/in.h).
IP_BOUND_IF = getattr(socket, "IP_BOUND_IF", 25)
IPV6_BOUND_IF = getattr(socket, "IPV6_BOUND_IF", 125)
# TCP keepalive on every cluster socket: a peer that vanishes with no FIN
# or RST (power loss, panic, a pulled cable) is found after KEEP_IDLE_S
# idle plus KEEP_COUNT unanswered probes KEEP_INTERVAL_S apart, about 30 s,
# where the macOS defaults take over two hours. That holds when nothing
# this side sent is still unacknowledged; otherwise the kernel retransmits
# instead of probing and its retransmit limit ends the link in minutes.
# A live peer's kernel answers the probes whatever its process is doing.
# Darwin names the idle option TCP_KEEPALIVE, Linux TCP_KEEPIDLE.
KEEP_IDLE_S = 15
KEEP_INTERVAL_S = 5
KEEP_COUNT = 3
_TCP_KEEPIDLE = getattr(socket, "TCP_KEEPALIVE", None) if sys.platform == "darwin" \
    else getattr(socket, "TCP_KEEPIDLE", None)
_KEEP_OPTS = tuple((opt, value) for opt, value in (
    (_TCP_KEEPIDLE, KEEP_IDLE_S),
    (getattr(socket, "TCP_KEEPINTVL", None), KEEP_INTERVAL_S),
    (getattr(socket, "TCP_KEEPCNT", None), KEEP_COUNT)) if opt is not None)
# accept() errors that pass once descriptors or buffers free up.
_ACCEPT_RETRY = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM})


_GONE = "the peer stopped answering (no reply to keepalive probes or resent bytes)"


def _gone(e: BaseException) -> bool:
    """Whether a timeout is the kernel's end of a link to a silent peer
    (ETIMEDOUT), not a settimeout wait that ran out."""
    return getattr(e, "errno", None) == errno.ETIMEDOUT


class Conn(abc.ABC):
    """One connection. ``deadline`` is an absolute time on the monotonic
    clock for the whole frame, None for none. ``stall_s`` bounds each gap
    between bytes once a frame has started: a receive waits for the first
    byte of a frame under ``deadline`` alone. With ``drain_oversize`` a
    receive reads a request past :func:`payload_room` into nothing and
    raises ClusterFrameTooLarge, the connection open; a reply or a
    ``NO_REPLY`` request past it closes the connection, since no reply can
    say so. ``bytes_in`` counts the bytes received."""

    peer: str = ""
    bytes_in: int = 0

    @abc.abstractmethod
    def send(self, frame: protocol.Frame, *, deadline: float | None,
             stall_s: float | None = None) -> None: ...

    @abc.abstractmethod
    def recv(self, *, deadline: float | None, preauth: bool = False,
             stall_s: float | None = None,
             drain_oversize: bool = False) -> protocol.Frame: ...

    @abc.abstractmethod
    def close(self) -> None: ...

    def hang_up(self) -> None:
        """End the connection from a thread that does not own it: the peer
        and a receive in progress see it end, and the owner closes it."""
        self.close()

    def peer_ended(self) -> bool:
        """Whether the peer has ended the connection, looked at with no
        wait: by the owner, between frames. False when it cannot tell."""
        return False

    @property
    @abc.abstractmethod
    def closed(self) -> bool: ...


class ServerSocket(abc.ABC):
    @property
    @abc.abstractmethod
    def address(self) -> tuple[str, int]: ...

    @abc.abstractmethod
    def accept(self, stop: threading.Event) -> Conn | None:
        """The next connection, or None once ``stop`` is set or the socket is
        closed. Raises OSError when the socket can take no more."""

    @abc.abstractmethod
    def close(self) -> None: ...


class Transport(abc.ABC):
    name = ""

    @abc.abstractmethod
    def connect(self, host: str, port: int, *, timeout: float = CONNECT_TIMEOUT_S) -> Conn: ...

    @abc.abstractmethod
    def listen(self, host: str, port: int, *, interface: str | None = None
               ) -> ServerSocket: ...


def _remaining(deadline: float | None, what: str, peer: str) -> float | None:
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise ClusterLinkError(f"{peer}: deadline passed while {what}", peer=peer)
    return left


def _wait_s(deadline: float | None, stall_s: float | None, what: str,
            peer: str) -> float | None:
    left = _remaining(deadline, what, peer)
    if stall_s is None:
        return left
    return stall_s if left is None else min(left, stall_s)


_RECV_LOCK = threading.RLock()
_RECV_RESERVED = 0


class _PayloadLease:
    """Process-wide reservation for one in-flight frame payload past
    ``ROOM_FREE_MAX``, released on receive failure or frame drop."""

    __slots__ = ("_nbytes", "_done")

    def __init__(self, nbytes: int, *, active: bool = False):
        self._nbytes = int(nbytes)
        self._done = not active

    def release(self) -> None:
        global _RECV_RESERVED
        with _RECV_LOCK:
            if self._done:
                return
            self._done = True
            _RECV_RESERVED = max(0, _RECV_RESERVED - self._nbytes)

    def __del__(self) -> None:
        if not self._done:
            self.release()


def _reserve_payload(header: protocol.Header, room_fn) -> _PayloadLease:
    global _RECV_RESERVED
    nbytes = header.payload_len
    raw_room = int(room_fn())
    lease = _PayloadLease(nbytes)
    room: int | None = None
    with _RECV_LOCK:
        avail = raw_room - _RECV_RESERVED
        if nbytes > avail:
            room = max(0, avail)
        else:
            _RECV_RESERVED += nbytes
            lease._done = False
    if room is not None:
        raise ClusterFrameTooLarge(
            f"a {protocol.op_name(header.op)} of {nbytes} payload bytes, past the "
            f"{room} bytes of memory that are free", header=header, room=room)
    return lease


def payload_room() -> int:
    """The most payload bytes one frame may carry into this process: the
    memory of this Mac that is not wired (``kernel_vm.unwired_bytes``, the
    governor's measure), with the landed peer bytes MLX's cache may hold
    read as free while the wired limit is raised, as a read on each frame
    never clears (``memory.landed_wired``); else its free pages off macOS,
    else its RAM."""
    from gmlx.memory import kernel as kernel_vm

    from gmlx.memory import reclaim as memory

    got = kernel_vm.unwired_bytes()
    if got is not None:
        return int(got) + memory.landed_wired()
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        pass
    from .identity import ram_bytes

    return ram_bytes() or 1 << 30


def _batch(bufs: list) -> list:
    """The first pieces of ``bufs`` for one ``sendmsg``: at most 64 of
    them and IO_MAX bytes in all."""
    out, total = [], 0
    for b in bufs[:64]:
        if total >= IO_MAX:
            break
        piece = b[:IO_MAX - total]
        out.append(piece)
        total += piece.nbytes
    return out


class TcpConn(Conn):
    def __init__(self, sock: socket.socket, peer: str):
        self._sock = sock
        self.peer = peer
        self._closed = False
        self._close_lock = threading.Lock()
        # The free-memory bound on a frame's payload; tests swap it.
        self.payload_room = payload_room

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()

    def hang_up(self) -> None:
        # A shutdown, not a close: the descriptor stays this socket's until
        # the owner closes it, so a receive in progress never waits on a
        # connection accepted later under the same number.
        with self._close_lock:
            if self._closed:
                return
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def peer_ended(self) -> bool:
        if self._closed:
            return True
        try:
            # Every send and receive sets its own timeout.
            self._sock.settimeout(0.0)
            return self._sock.recv(1, socket.MSG_PEEK) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _fail(self, message: str, cause: BaseException | None = None):
        self.close()
        err = ClusterLinkError(f"{self.peer}: {message}", peer=self.peer)
        if cause is not None:
            raise err from cause
        raise err

    def send(self, frame: protocol.Frame, *, deadline: float | None,
             stall_s: float | None = None) -> None:
        if self._closed:
            raise ClusterLinkError(f"{self.peer}: the link is closed", peer=self.peer)
        bufs = [memoryview(b).cast("B") for b in protocol.encode(frame)]
        try:
            while bufs:
                self._sock.settimeout(_wait_s(deadline, stall_s, "sending", self.peer))
                n = self._sock.sendmsg(_batch(bufs))
                while n and bufs:
                    if n >= bufs[0].nbytes:
                        n -= bufs[0].nbytes
                        bufs.pop(0)
                    else:
                        bufs[0] = bufs[0][n:]
                        n = 0
        except ClusterLinkError:
            self.close()
            raise
        except TimeoutError as e:
            self._fail(_GONE if _gone(e) else "timed out sending a frame", e)
        except OSError as e:
            self._fail(f"send failed: {e}", e)
        except (OverflowError, ValueError) as e:     # a wait settimeout refuses
            self._fail(f"cannot send under a wait of that length: {e}", e)
        except BaseException:
            # Close on interrupt so a later bye() cannot write onto a half-framed stream.
            self.close()
            raise

    def _recv_some(self, part: memoryview, deadline: float | None,
                   stall_s: float | None, started: list) -> int:
        """Bytes into ``part``, at least one. ``started[0]`` turns true at
        the frame's first byte, and from then on ``stall_s`` applies."""
        self._sock.settimeout(_wait_s(deadline, stall_s if started[0] else None,
                                      "waiting for a reply", self.peer))
        try:
            k = self._sock.recv_into(part, min(len(part), IO_MAX))
        except TimeoutError as e:
            if not _gone(e) and started[0] and stall_s is not None and (
                    deadline is None or time.monotonic() < deadline):
                raise ClusterLinkError(
                    f"{self.peer}: no byte for {stall_s:g} s inside a frame",
                    peer=self.peer) from None
            raise
        if k == 0:
            raise ConnectionResetError("the peer closed the connection")
        started[0] = True
        self.bytes_in += k
        return k

    def _recv_exact(self, n: int, deadline: float | None, stall_s: float | None,
                    started: list):
        """``n`` bytes, in one buffer of exactly ``n``: a bytearray up to
        RECV_CHUNK, else an anonymous mapping whose pages are committed as
        bytes arrive. The header's bounds are checked before a payload is
        asked for, so a header that claims more than the peer sends costs
        at most RECV_CHUNK or the pages of what came."""
        is_mmap = n > RECV_CHUNK
        buf = mmap.mmap(-1, n) if is_mmap else bytearray(n)
        try:
            got = 0
            with memoryview(buf) as view:
                while got < n:
                    with view[got:] as part:
                        got += self._recv_some(part, deadline, stall_s, started)
            return buf
        except BaseException:
            if is_mmap:
                buf.close()
            raise

    def _drain(self, n: int, deadline: float | None, stall_s: float | None,
               started: list) -> None:
        """Read ``n`` bytes into nothing, RECV_CHUNK at a time."""
        scratch = bytearray(min(n, RECV_CHUNK))
        with memoryview(scratch) as view:
            while n > 0:
                with view[:min(n, len(scratch))] as part:
                    n -= self._recv_some(part, deadline, stall_s, started)

    def recv(self, *, deadline: float | None, preauth: bool = False,
             stall_s: float | None = None,
             drain_oversize: bool = False) -> protocol.Frame:
        if self._closed:
            raise ClusterLinkError(f"{self.peer}: the link is closed", peer=self.peer)
        started = [False]
        try:
            try:
                return protocol.read_frame(
                    lambda n: self._recv_exact(n, deadline, stall_s, started),
                    preauth=preauth, payload_room=self.payload_room,
                    reserve_payload=_reserve_payload)
            except ClusterFrameTooLarge as big:
                h = big.header
                if not drain_oversize:
                    raise ClusterLinkError(f"{self.peer}: {big}", peer=self.peer) from None
                if h.op & protocol.REPLY or h.flags & protocol.Flag.NO_REPLY:
                    raise ClusterProtocolError(
                        f"{self.peer}: {big}, and the sender reads no reply that could "
                        "say so", peer=self.peer) from None
                total = h.body_len + h.payload_len
                if total > MAX_DRAIN_BYTES:
                    raise ClusterLinkError(
                        f"{self.peer}: {big}, past the {MAX_DRAIN_BYTES} byte drain limit",
                        peer=self.peer) from None
                drain_deadline = deadline
                if drain_deadline is None:
                    drain_deadline = time.monotonic() + (
                        max(float(stall_s) * 4.0, 1.0) if stall_s is not None else 30.0
                    )
                self._drain(total, drain_deadline, stall_s, started)
                raise
        except ClusterFrameTooLarge:
            raise                       # drained: the connection stays open
        except ClusterLinkError as e:
            self.close()
            if e.peer is None:
                e.peer = self.peer
            raise
        except TimeoutError as e:
            self._fail(_GONE if _gone(e) else "no frame before the deadline", e)
        except OSError as e:
            self._fail(f"receive failed: {e}", e)
        except MemoryError as e:
            self._fail("this Mac has no memory left for the frame", e)
        except (ValueError, TypeError, OverflowError, struct.error, RecursionError) as e:
            # Every parse of the peer's bytes raises ClusterProtocolError;
            # this keeps a missed case a protocol error too.
            self.close()
            raise ClusterProtocolError(f"{self.peer}: a frame that does not parse: {e}",
                                       peer=self.peer) from e
        except BaseException:
            self.close()
            raise


def _tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, value in _KEEP_OPTS:
        sock.setsockopt(socket.IPPROTO_TCP, opt, value)


def _strip_brackets(host: str) -> str:
    if host.startswith("[") and host.endswith("]"):
        return host[1:-1]
    return host


def _addrinfos(host: str, port: int, passive: bool = False):
    host = _strip_brackets(host)
    flags = socket.AI_NUMERICHOST | (socket.AI_PASSIVE if passive else 0)
    try:
        return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=flags)
    except socket.gaierror:
        return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


def _addrinfo(host: str, port: int, passive: bool = False):
    return _addrinfos(host, port, passive=passive)[0]


def format_addr(host: str, port: int) -> str:
    host = _strip_brackets(host)
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def peer_name(addr) -> str:
    """``host:port`` of an address ``accept`` returned. Python leaves an
    IPv6 address's zone out of the host and gives its interface index
    apart; a link-local host gets it back as ``%ifname``, so the address
    still reaches the peer when it is dialed later."""
    host = str(addr[0])
    if len(addr) >= 4 and addr[3] and "%" not in host:
        try:
            host = f"{host}%{socket.if_indextoname(addr[3])}"
        except OSError:
            pass
    return format_addr(host, addr[1])


class TcpServerSocket(ServerSocket):
    """A listening socket that a pipe wakes. Its descriptors close when the
    last thread in :meth:`accept` leaves, never under a running select.
    The wait is a ``selectors`` selector (kqueue on macOS), so a descriptor
    number past 1023 is fine."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._sock.setblocking(False)
        self._address = sock.getsockname()[:2]
        self._wake_r, self._wake_w = os.pipe()
        sel = None
        try:
            sel = selectors.DefaultSelector()
            sel.register(self._sock, selectors.EVENT_READ)
            sel.register(self._wake_r, selectors.EVENT_READ)
        except BaseException:
            if sel is not None:
                sel.close()
            for fd in (self._wake_r, self._wake_w):
                os.close(fd)
            raise
        self._sel = sel
        self._closed = False
        self._released = False
        self._waiting = 0
        self._lock = threading.Lock()

    @property
    def address(self) -> tuple[str, int]:
        return self._address[0], self._address[1]

    def _release(self) -> None:
        if self._released:
            return
        self._released = True
        self._sel.close()
        self._sock.close()
        for fd in (self._wake_r, self._wake_w):
            try:
                os.close(fd)
            except OSError:
                pass

    def accept(self, stop: threading.Event) -> Conn | None:
        """The next connection, or None once ``stop`` is set or the socket
        is closed. Raises OSError when the socket cannot accept any more."""
        with self._lock:
            if self._closed:
                return None
            self._waiting += 1
        try:
            short = False
            while not stop.is_set() and not self._closed:
                ready = {key.fileobj for key, _ in self._sel.select()}
                if self._wake_r in ready or stop.is_set() or self._closed:
                    return None
                try:
                    sock, addr = self._sock.accept()
                except (BlockingIOError, InterruptedError, ConnectionAbortedError):
                    continue
                except OSError as e:
                    if e.errno not in _ACCEPT_RETRY:
                        raise
                    if not short:
                        _log.warning("cluster: cannot accept on %s yet: %s",
                                     self._address[0], e)
                        short = True
                    stop.wait(1.0)
                    continue
                short = False
                try:
                    sock.setblocking(True)
                    _tune(sock)
                except OSError:          # the peer is already gone
                    sock.close()
                    continue
                return TcpConn(sock, peer_name(addr))
            return None
        finally:
            with self._lock:
                self._waiting -= 1
                if self._closed and not self._waiting:
                    self._release()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                os.write(self._wake_w, b"x")
            except OSError:
                pass
            if not self._waiting:
                self._release()


class TcpTransport(Transport):
    name = "tcp"

    def connect(self, host: str, port: int, *, timeout: float = CONNECT_TIMEOUT_S) -> Conn:
        peer = format_addr(host, port)
        try:
            infos = _addrinfos(host, port)
        except OSError as e:
            raise ClusterLinkError(f"{peer}: cannot connect: {e}", peer=peer) from e
        due = time.monotonic() + max(float(timeout), 0.0)
        last_err: OSError | None = None
        timed_out = False
        for idx, (family, kind, proto, _, addr) in enumerate(infos):
            left = due - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            remaining = len(infos) - idx
            # Divide remaining budget across remaining addresses so a silent
            # IPv6 SYN drop leaves time for IPv4 fallback.
            attempt_timeout = left / remaining if remaining > 1 else left
            try:
                sock = socket.socket(family, kind, proto)
            except OSError as e:
                last_err = e
                continue
            try:
                sock.settimeout(attempt_timeout)
                sock.connect(addr)
                _tune(sock)
                return TcpConn(sock, peer)
            except TimeoutError as e:
                sock.close()
                last_err = e
                timed_out = True
            except OSError as e:
                sock.close()
                last_err = e
            except BaseException:
                sock.close()
                raise
        if timed_out:
            raise ClusterLinkError(
                f"{peer}: no answer in {timeout:g} s", peer=peer,
            ) from last_err
        raise ClusterLinkError(
            f"{peer}: cannot connect: {last_err}", peer=peer,
        ) from last_err

    def listen(self, host: str, port: int, *, interface: str | None = None) -> ServerSocket:
        """A listening socket on exactly ``host``, and on macOS bound to
        ``interface`` too: its replies leave by that interface, so a
        handshake that arrives on another one does not complete. Raises
        ``OSError`` (errno EADDRINUSE when the port is taken)."""
        if host is None:
            raise ValueError("cannot listen on an unspecified host (None)")
        family, kind, proto, _, addr = _addrinfo(host, port, passive=True)
        resolved = str(addr[0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(resolved)
            if (getattr(ip, "ipv4_mapped", None) or ip).is_unspecified:
                raise ValueError(f"refusing to listen on unspecified address {addr[0]!r}")
        except ValueError as e:
            if "unspecified" in str(e):
                raise
        sock = socket.socket(family, kind, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            if interface and sys.platform == "darwin":
                index = socket.if_nametoindex(interface)
                if family == socket.AF_INET6:
                    sock.setsockopt(socket.IPPROTO_IPV6, IPV6_BOUND_IF, index)
                else:
                    sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, index)
            sock.bind(addr)
            sock.listen(16)
            return TcpServerSocket(sock)
        except BaseException:
            sock.close()
            raise


# The transports by the names ``cluster.transport`` and a peer's
# ``transport`` setting take (gmlx.config.CLUSTER_TRANSPORTS).
KINDS: dict[str, type[Transport]] = {TcpTransport.name: TcpTransport}
