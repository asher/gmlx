"""Moving frames between nodes.

A :class:`Transport` opens connections and listening sockets; a
:class:`Conn` sends and receives whole frames against an absolute deadline
on the monotonic clock. :class:`TcpTransport` frames over TCP with
``TCP_NODELAY``. An RDMA transport keeps its frames on TCP and moves tensor
payloads beside them, behind the same interface.

Every failure to move bytes, a missed deadline included, closes the
connection and raises :class:`ClusterLinkError`.
"""
from __future__ import annotations

import abc
import os
import select
import socket
import threading
import time

from . import protocol
from .errors import ClusterLinkError

CONNECT_TIMEOUT_S = 3.0


class Conn(abc.ABC):
    peer: str = ""

    @abc.abstractmethod
    def send(self, frame: protocol.Frame, *, deadline: float | None) -> None: ...

    @abc.abstractmethod
    def recv(self, *, deadline: float | None, preauth: bool = False) -> protocol.Frame: ...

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
        closed."""

    @abc.abstractmethod
    def close(self) -> None: ...


class Transport(abc.ABC):
    name = ""

    @abc.abstractmethod
    def connect(self, host: str, port: int, *, timeout: float = CONNECT_TIMEOUT_S) -> Conn: ...

    @abc.abstractmethod
    def listen(self, host: str, port: int) -> ServerSocket: ...


def _remaining(deadline: float | None, what: str, peer: str) -> float | None:
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise ClusterLinkError(f"{peer}: deadline passed while {what}", peer=peer)
    return left


class TcpConn(Conn):
    def __init__(self, sock: socket.socket, peer: str):
        self._sock = sock
        self.peer = peer
        self._closed = False
        self._close_lock = threading.Lock()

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

    def send(self, frame: protocol.Frame, *, deadline: float | None) -> None:
        if self._closed:
            raise ClusterLinkError(f"{self.peer}: the link is closed", peer=self.peer)
        bufs = [memoryview(b).cast("B") for b in protocol.encode(frame)]
        try:
            while bufs:
                self._sock.settimeout(_remaining(deadline, "sending", self.peer))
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

    def _recv_exact(self, n: int, deadline: float | None) -> bytearray:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            self._sock.settimeout(_remaining(deadline, "waiting for a reply", self.peer))
            k = self._sock.recv_into(view[got:], n - got)
            if k == 0:
                raise ConnectionResetError("the peer closed the connection")
            got += k
        return buf

    def recv(self, *, deadline: float | None, preauth: bool = False) -> protocol.Frame:
        if self._closed:
            raise ClusterLinkError(f"{self.peer}: the link is closed", peer=self.peer)
        try:
            return protocol.read_frame(lambda n: self._recv_exact(n, deadline),
                                       preauth=preauth)
        except ClusterLinkError:
            self.close()
            raise
        except TimeoutError as e:
            self._fail("no frame before the deadline", e)
        except OSError as e:
            self._fail(f"receive failed: {e}", e)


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
    last thread in :meth:`accept` leaves, never under a running select."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._sock.setblocking(False)
        self._address = sock.getsockname()[:2]
        self._wake_r, self._wake_w = os.pipe()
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
        self._sock.close()
        for fd in (self._wake_r, self._wake_w):
            try:
                os.close(fd)
            except OSError:
                pass

    def accept(self, stop: threading.Event) -> Conn | None:
        with self._lock:
            if self._closed:
                return None
            self._waiting += 1
        try:
            while not stop.is_set() and not self._closed:
                try:
                    ready, _, _ = select.select([self._sock, self._wake_r], [], [])
                except (OSError, ValueError):
                    return None
                if self._wake_r in ready or stop.is_set() or self._closed:
                    return None
                try:
                    sock, addr = self._sock.accept()
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    return None
                sock.setblocking(True)
                _tune(sock)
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

    def listen(self, host: str, port: int) -> ServerSocket:
        """A listening socket on exactly ``host``. Raises ``OSError`` (errno
        EADDRINUSE when the port is taken)."""
        family, kind, proto, _, addr = _addrinfo(host, port, passive=True)
        sock = socket.socket(family, kind, proto)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind(addr)
            sock.listen(16)
        except OSError:
            sock.close()
            raise
        return TcpServerSocket(sock)
