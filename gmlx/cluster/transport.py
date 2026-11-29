"""Moving frames between nodes.

A :class:`Transport` opens connections and listening sockets; a
:class:`Conn` sends and receives whole frames against an absolute deadline
on the monotonic clock. :class:`TcpTransport` frames over TCP with
``TCP_NODELAY``. An RDMA transport keeps its frames on TCP and moves tensor
payloads beside them, behind the same interface.

Every failure to move bytes, a missed deadline included, closes the
connection and raises :class:`ClusterLinkError`, and a frame that does not
parse raises :class:`ClusterProtocolError`. A receive grows its buffer as
bytes arrive, and a payload larger than this Mac's free memory is refused
from the header.
"""
from __future__ import annotations

import abc
import errno
import logging
import os
import selectors
import socket
import struct
import sys
import threading
import time

from . import protocol
from .errors import ClusterLinkError, ClusterProtocolError

_log = logging.getLogger(__name__)

CONNECT_TIMEOUT_S = 3.0
# A receive buffer starts at this size and doubles as bytes arrive.
RECV_CHUNK = 1 << 20
# macOS binds a socket to one interface with these (netinet/in.h).
IP_BOUND_IF = getattr(socket, "IP_BOUND_IF", 25)
IPV6_BOUND_IF = getattr(socket, "IPV6_BOUND_IF", 125)
# accept() errors that pass once descriptors or buffers free up.
_ACCEPT_RETRY = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM})


class Conn(abc.ABC):
    """One connection. ``deadline`` is an absolute time on the monotonic
    clock for the whole frame, None for none. ``stall_s`` bounds each gap
    between bytes once a frame has started: a receive waits for the first
    byte of a frame under ``deadline`` alone."""

    peer: str = ""

    @abc.abstractmethod
    def send(self, frame: protocol.Frame, *, deadline: float | None,
             stall_s: float | None = None) -> None: ...

    @abc.abstractmethod
    def recv(self, *, deadline: float | None, preauth: bool = False,
             stall_s: float | None = None) -> protocol.Frame: ...

    @abc.abstractmethod
    def close(self) -> None: ...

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


def payload_room() -> int:
    """The most payload bytes one frame may carry into this process: the
    free and inactive memory of this Mac, else its free pages, else its
    RAM."""
    from gmlx.serve import kernel_vm

    got = kernel_vm.available_bytes()
    if got is not None:
        return int(got)
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        pass
    from .identity import ram_bytes

    return ram_bytes() or 1 << 30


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
                n = self._sock.sendmsg(bufs[:64])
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
            self._fail("timed out sending a frame", e)
        except OSError as e:
            self._fail(f"send failed: {e}", e)

    def _recv_exact(self, n: int, deadline: float | None, stall_s: float | None,
                    started: list) -> bytearray:
        """``n`` bytes. The buffer starts at RECV_CHUNK and doubles as the
        bytes arrive, so a header that claims more than the peer sends
        holds at most twice the bytes that came. ``started[0]`` turns true at the
        frame's first byte, and from then on ``stall_s`` applies."""
        buf = bytearray(min(n, RECV_CHUNK))
        got = 0
        while got < n:
            if got == len(buf):
                buf.extend(bytes(min(len(buf), n - len(buf))))
            self._sock.settimeout(_wait_s(deadline, stall_s if started[0] else None,
                                          "waiting for a reply", self.peer))
            try:
                with memoryview(buf) as view, view[got:] as part:
                    k = self._sock.recv_into(part)
            except TimeoutError:
                if started[0] and stall_s is not None and (
                        deadline is None or time.monotonic() < deadline):
                    raise ClusterLinkError(
                        f"{self.peer}: no byte for {stall_s:g} s inside a frame",
                        peer=self.peer) from None
                raise
            if k == 0:
                raise ConnectionResetError("the peer closed the connection")
            started[0] = True
            got += k
        return buf

    def recv(self, *, deadline: float | None, preauth: bool = False,
             stall_s: float | None = None) -> protocol.Frame:
        if self._closed:
            raise ClusterLinkError(f"{self.peer}: the link is closed", peer=self.peer)
        started = [False]
        try:
            return protocol.read_frame(
                lambda n: self._recv_exact(n, deadline, stall_s, started),
                preauth=preauth, payload_room=self.payload_room)
        except ClusterLinkError as e:
            self.close()
            if e.peer is None:
                e.peer = self.peer
            raise
        except TimeoutError as e:
            self._fail("no frame before the deadline", e)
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


def _tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)


def _addrinfo(host: str, port: int, passive: bool = False):
    flags = socket.AI_NUMERICHOST | (socket.AI_PASSIVE if passive else 0)
    try:
        return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=flags)[0]
    except socket.gaierror:
        return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]


def format_addr(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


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
        try:
            self._sel = selectors.DefaultSelector()
            self._sel.register(self._sock, selectors.EVENT_READ)
            self._sel.register(self._wake_r, selectors.EVENT_READ)
        except BaseException:
            for fd in (self._wake_r, self._wake_w):
                os.close(fd)
            raise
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
                return TcpConn(sock, format_addr(addr[0], addr[1]))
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
            family, kind, proto, _, addr = _addrinfo(host, port)
            sock = socket.socket(family, kind, proto)
        except OSError as e:
            raise ClusterLinkError(f"{peer}: cannot connect: {e}", peer=peer) from e
        try:
            sock.settimeout(timeout)
            sock.connect(addr)
            _tune(sock)
        except TimeoutError as e:
            sock.close()
            raise ClusterLinkError(f"{peer}: no answer in {timeout:g} s", peer=peer) from e
        except OSError as e:
            sock.close()
            raise ClusterLinkError(f"{peer}: cannot connect: {e}", peer=peer) from e
        return TcpConn(sock, peer)

    def listen(self, host: str, port: int, *, interface: str | None = None) -> ServerSocket:
        """A listening socket on exactly ``host``, and on macOS bound to
        ``interface`` too, so it takes no packet that arrives on another
        interface. Raises ``OSError`` (errno EADDRINUSE when the port is
        taken)."""
        family, kind, proto, _, addr = _addrinfo(host, port, passive=True)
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
