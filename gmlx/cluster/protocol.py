"""The cluster wire format.

A frame is little-endian: a 48-byte header, ``n_tensors`` descriptors of 32
bytes, a 64-byte stats block when ``HAS_STATS`` is set, UTF-8 JSON meta when
``HAS_META`` is set, then the raw tensor bytes in descriptor order. A reply
carries the request's op with ``REPLY`` set and echoes its ``seq``.

numpy has no bfloat16, so a BF16 tensor travels as its uint16 bits and is
viewed as bfloat16 when it becomes an MLX array.

Every frame a peer sends is bounded before a byte of its body is read:
handshake frames by ``PREAUTH_META_MAX`` and no tensors, later frames by
``META_MAX`` of meta, tensors only on the ops that carry them
(``PAYLOAD_OPS``), and a payload no larger than the receiver's
``payload_room``, its memory that is not wired
(:func:`gmlx.cluster.transport.payload_room`; :class:`ClusterFrameTooLarge`,
which a receiver may answer once it has discarded the frame). Meta is
JSON as :func:`encode` writes it, so NaN, Infinity and a number out of
float range are refused. Anything of a peer's that does not
parse raises :class:`ClusterProtocolError`.

This module reads and writes bytes only; :mod:`gmlx.cluster.transport` moves
them. Nothing here imports MLX at module level.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import Any, Callable, Sequence

import numpy as np

from .errors import ClusterFrameTooLarge, ClusterProtocolError

MAGIC = b"GMXC"
PROTO = 1
REPLY = 0x8000

HEADER = struct.Struct("<4sHHHHIIiQIIQ")
DESC = struct.Struct("<BBH6II")
STATS = struct.Struct("<7Q2I")
assert HEADER.size == 48 and DESC.size == 32 and STATS.size == 64

MAX_NDIM = 6
# Before AUTH a frame is a handshake: JSON meta of this size at most, and no
# tensors.
PREAUTH_META_MAX = 64 << 10
# The JSON meta of any frame after AUTH. Tensors travel as payload, so meta
# stays small.
META_MAX = 4 << 20
# A payload up to this size is taken without reading this Mac's free
# memory: no Mac that runs a model lacks it, and the read costs a few
# microseconds on every decode FORWARD.
ROOM_FREE_MAX = 1 << 20
# A received tensor must become a numpy and an MLX array: MLX holds each
# dim in 32 bits, and an empty tensor's shape, its zero dims read as 1,
# spans at most SHAPE_BYTES_MAX bytes.
DIM_MAX = (1 << 31) - 1
SHAPE_BYTES_MAX = 1 << 48

_SHOWN = 200
_U16 = 0xFFFF
_U32 = 0xFFFFFFFF
_U64 = (1 << 64) - 1
_HANDLE_BITS = 48


class Flag(IntFlag):
    HAS_META = 1
    HAS_STATS = 2
    NO_REPLY = 4
    CONTINUE = 8
    RELAY = 16
    RDMA_PAYLOAD = 32
    DRAINING = 64


class Op(IntEnum):
    HELLO = 1
    AUTH = 2
    PING = 3
    STAT = 4
    BYE = 5
    LOAD = 16
    UNLOAD = 17
    RECLAIM = 18
    CACHE_MAKE = 32
    CACHE_PREPARE = 33
    CACHE_FINALIZE = 34
    CACHE_EXTEND = 35
    CACHE_FILTER = 36
    CACHE_EXTRACT = 37
    CACHE_CLONE = 38
    CACHE_MERGE = 39
    CACHE_RESERVE = 40
    CACHE_TRIM = 41
    CACHE_FREE = 42
    FORWARD = 48
    LEDGER = 56
    FILE_STAT = 64
    FILE_DATA = 65
    FILE_END = 66


# Only these opcodes may carry tensors / payload bytes (allowlist so new or
# unknown ops such as Op.LEDGER cannot allocate payloads before dispatch).
PAYLOAD_OPS = frozenset({Op.FORWARD, Op.FORWARD | REPLY, Op.FILE_DATA})


def op_name(op: int) -> str:
    base = op & ~REPLY
    try:
        name = Op(base).name
    except ValueError:
        name = f"op {base}"
    return f"{name} reply" if op & REPLY else name


# Tensor roles. A carry value takes ROLE_CARRY plus its index in the
# adapter's ``carry_roles``.
ROLE_DATA = 0
ROLE_HIDDEN = 1
ROLE_POSITIONS = 2
ROLE_TOKENS = 3
ROLE_MASK = 4
ROLE_FILE = 5
ROLE_CARRY = 0x100

# What a follower is doing while a CONTINUE frame keeps a request alive.
STATE_QUEUED = "queued"      # waiting on a build of the follower's own
STATE_LOADING = "loading"
STATE_WRITING = "writing"
STATE_RUNNING = "running"
CONTINUE_STATES = (STATE_QUEUED, STATE_LOADING, STATE_WRITING, STATE_RUNNING)


class Dtype(IntEnum):
    BOOL = 1
    UINT8 = 2
    UINT16 = 3
    UINT32 = 4
    UINT64 = 5
    INT8 = 6
    INT16 = 7
    INT32 = 8
    INT64 = 9
    FLOAT16 = 10
    FLOAT32 = 11
    BFLOAT16 = 12
    FLOAT64 = 13


_NP = {
    Dtype.BOOL: np.dtype(np.bool_), Dtype.UINT8: np.dtype(np.uint8),
    Dtype.UINT16: np.dtype("<u2"), Dtype.UINT32: np.dtype("<u4"),
    Dtype.UINT64: np.dtype("<u8"), Dtype.INT8: np.dtype(np.int8),
    Dtype.INT16: np.dtype("<i2"), Dtype.INT32: np.dtype("<i4"),
    Dtype.INT64: np.dtype("<i8"), Dtype.FLOAT16: np.dtype("<f2"),
    Dtype.FLOAT32: np.dtype("<f4"), Dtype.BFLOAT16: np.dtype("<u2"),
    Dtype.FLOAT64: np.dtype("<f8"),
}
_FROM_NP = {(v.kind, v.itemsize): k for k, v in _NP.items() if k != Dtype.BFLOAT16}


def make_handle(epoch: int, ident: int) -> int:
    """A cache handle: the link epoch in the high 16 bits."""
    return ((epoch & _U16) << _HANDLE_BITS) | (ident & ((1 << _HANDLE_BITS) - 1))


def handle_epoch(handle: int) -> int:
    return (handle >> _HANDLE_BITS) & _U16


@dataclass
class Tensor:
    """One tensor of a frame: its role, wire dtype, shape and raw bytes."""

    role: int
    dtype: int
    shape: tuple
    data: Any = b""      # bytes, bytearray or memoryview

    @property
    def nbytes(self) -> int:
        return nbytes_of(self.dtype, self.shape)

    def numpy(self) -> np.ndarray:
        """The tensor as a numpy array over its bytes; BF16 as uint16 bits."""
        dt = _NP[Dtype(self.dtype)]
        n = int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1
        return np.frombuffer(self.data, dtype=dt, count=n).reshape(self.shape)

    def to_mx(self):
        import mlx.core as mx

        a = mx.array(self.numpy())
        return a.view(mx.bfloat16) if self.dtype == Dtype.BFLOAT16 else a

    @classmethod
    def from_numpy(cls, a, role: int = ROLE_DATA, *, bfloat16: bool = False) -> "Tensor":
        a = np.asarray(a)
        if not a.flags.c_contiguous:     # ascontiguousarray would make a 0-d array 1-d
            a = a.copy(order="C")
        if bfloat16:
            if a.dtype != np.uint16:
                raise ValueError(f"a bfloat16 tensor travels as uint16 bits, got {a.dtype}")
            code = Dtype.BFLOAT16
        else:
            code = _FROM_NP.get((a.dtype.kind, a.dtype.itemsize))
            if code is None:
                raise ValueError(f"dtype {a.dtype} has no wire code")
            if a.dtype.byteorder == ">":
                a = a.astype(a.dtype.newbyteorder("<"))
        _check_shape(a.shape)
        return cls(role, int(code), tuple(int(d) for d in a.shape),
                   a.reshape(-1).view(np.uint8).data)

    @classmethod
    def from_mx(cls, a, role: int = ROLE_DATA) -> "Tensor":
        import mlx.core as mx

        bf16 = a.dtype == mx.bfloat16
        if bf16:
            a = a.view(mx.uint16)
        return cls.from_numpy(np.asarray(a), role, bfloat16=bf16)


def nbytes_of(dtype: int, shape: Sequence[int]) -> int:
    try:
        item = _NP[Dtype(dtype)].itemsize
    except ValueError:
        raise ClusterProtocolError(f"unknown tensor dtype code {dtype}") from None
    n = 1
    for d in shape:
        n *= int(d)
    return n * item


def _check_shape(shape) -> None:
    if len(shape) > MAX_NDIM:
        raise ValueError(f"a wire tensor has at most {MAX_NDIM} dims, got {len(shape)}")
    for d in shape:
        if not 0 <= int(d) <= _U32:
            raise ValueError(f"tensor dim {d} does not fit a u32")


@dataclass
class Stats:
    """The stats block. Times are the node's monotonic clock in ns; only
    durations compare across nodes."""

    t_recv_ns: int = 0
    t_send_ns: int = 0
    compute_ns: int = 0
    queue_ns: int = 0
    headroom_bytes: int = 0
    cache_bytes: int = 0
    wired_bytes: int = 0
    tokens: int = 0
    rows: int = 0

    def pack(self) -> bytes:
        vals = (self.t_recv_ns, self.t_send_ns, self.compute_ns, self.queue_ns,
                self.headroom_bytes, self.cache_bytes, self.wired_bytes)
        return STATS.pack(*(_clamp(v, _U64) for v in vals),
                          _clamp(self.tokens, _U32), _clamp(self.rows, _U32))

    @classmethod
    def unpack(cls, buf) -> "Stats":
        return cls(*STATS.unpack(bytes(buf)))


def _clamp(v, hi: int) -> int:
    return min(max(int(v), 0), hi)


@dataclass
class Frame:
    op: int
    seq: int = 0
    flags: int = 0
    model: int = 0
    status: int = 0
    handle: int = 0
    aux: int = 0
    meta: dict | None = None
    stats: Stats | None = None
    tensors: list = field(default_factory=list)

    @property
    def is_reply(self) -> bool:
        return bool(self.op & REPLY)

    @property
    def base_op(self) -> int:
        return self.op & ~REPLY

    def has(self, flag: int) -> bool:
        return bool(self.flags & flag)

    def reply(self, *, status: int = 0, flags: int = 0, meta: dict | None = None,
              stats: Stats | None = None, tensors=(), handle: int | None = None,
              aux: int = 0) -> "Frame":
        """A reply to this frame: same op with REPLY set, same seq and model."""
        return Frame(op=self.base_op | REPLY, seq=self.seq, flags=flags,
                     model=self.model, status=int(status),
                     handle=self.handle if handle is None else handle, aux=aux,
                     meta=meta, stats=stats, tensors=list(tensors))


def continue_frame(request: Frame, state: str, nbytes: int, *, flags: int = 0) -> Frame:
    """A keep-alive reply: the follower is in ``state`` and has moved
    ``nbytes`` so far."""
    if state not in CONTINUE_STATES:
        raise ValueError(f"unknown CONTINUE state {state!r}")
    return request.reply(flags=flags | Flag.CONTINUE,
                         meta={"state": state, "bytes": int(nbytes)})


def continue_state(frame: Frame) -> tuple[str, int]:
    meta = frame.meta or {}
    state = meta.get("state")
    nbytes = meta.get("bytes")
    if state not in CONTINUE_STATES or not isinstance(nbytes, int) \
            or isinstance(nbytes, bool) or not 0 <= nbytes <= _U64:
        # The peer's values, cut: a meta may hold megabytes.
        raise ClusterProtocolError(
            f"a CONTINUE frame carries a state and a byte count, got state "
            f"{repr(state)[:_SHOWN]} and a byte count of type {type(nbytes).__name__}")
    return state, nbytes


def encode(frame: Frame) -> list:
    """The frame as a list of buffers to send in order: one block with the
    header, descriptors, stats and meta, then each tensor's bytes."""
    meta = b""
    flags = int(frame.flags) & ~(Flag.HAS_META | Flag.HAS_STATS)
    if frame.meta is not None:
        if not isinstance(frame.meta, dict):
            raise TypeError("frame meta must be a dict")
        meta = json.dumps(frame.meta, separators=(",", ":"), allow_nan=False).encode()
        if len(meta) > META_MAX:
            raise ValueError(f"frame meta is {len(meta)} bytes, and a frame carries at "
                             f"most {META_MAX}")
        flags |= Flag.HAS_META
    if frame.stats is not None:
        flags |= Flag.HAS_STATS
    if len(frame.tensors) > _U16:
        raise ValueError(f"a frame carries at most {_U16} tensors")
    descs = []
    bufs = []
    payload = 0
    for t in frame.tensors:
        shape = tuple(int(d) for d in t.shape)
        _check_shape(shape)
        n = nbytes_of(t.dtype, shape)
        view = memoryview(t.data).cast("B") if n else memoryview(b"")
        if view.nbytes != n:
            raise ValueError(f"tensor of shape {shape} and dtype {t.dtype} needs {n} "
                             f"bytes, got {view.nbytes}")
        dims = shape + (0,) * (MAX_NDIM - len(shape))
        descs.append(DESC.pack(int(t.dtype), len(shape), int(t.role) & _U16, *dims, 0))
        bufs.append(view)
        payload += n
    head = HEADER.pack(MAGIC, PROTO, int(frame.op) & _U16, flags & _U16,
                       len(frame.tensors), int(frame.seq) & _U32,
                       int(frame.model) & _U32, int(frame.status),
                       int(frame.handle) & _U64, len(meta), int(frame.aux) & _U32,
                       payload)
    block = b"".join([head, *descs, frame.stats.pack() if frame.stats else b"", meta])
    return [block, *[b for b in bufs if b.nbytes]]


@dataclass(frozen=True)
class Header:
    op: int
    flags: int
    n_tensors: int
    seq: int
    model: int
    status: int
    handle: int
    meta_len: int
    aux: int
    payload_len: int

    @property
    def body_len(self) -> int:
        """Bytes between the header and the payload."""
        return (self.n_tensors * DESC.size
                + (STATS.size if self.flags & Flag.HAS_STATS else 0) + self.meta_len)


def parse_header(buf) -> Header:
    if len(buf) != HEADER.size:
        raise ClusterProtocolError(f"a frame header is {HEADER.size} bytes, got {len(buf)}")
    (magic, proto, op, flags, n, seq, model, status, handle, meta_len, aux,
     payload_len) = HEADER.unpack(bytes(buf))
    if magic != MAGIC:
        raise ClusterProtocolError(f"bad frame magic {magic!r}; the peer is not a gmlx node")
    if proto != PROTO:
        raise ClusterProtocolError(
            f"cluster protocol {proto} from the peer, this node speaks {PROTO}")
    if bool(flags & Flag.HAS_META) != bool(meta_len):
        raise ClusterProtocolError("HAS_META and meta_len disagree")
    return Header(op, flags, n, seq, model, status, handle, meta_len, aux, payload_len)


def _check_makeable(dtype: int, shape: tuple, n: int) -> None:
    """Refuse a descriptor no array can take. Only an empty tensor or one
    past DIM_MAX bytes can break the bounds, so a parse checks only those."""
    if any(d > DIM_MAX for d in shape):
        raise ClusterProtocolError(f"a tensor of shape {shape} has a dim past {DIM_MAX}")
    if not n and nbytes_of(dtype, [d or 1 for d in shape]) > SHAPE_BYTES_MAX:
        raise ClusterProtocolError(f"an empty tensor of shape {shape} spans too many "
                                   "elements")


def parse_body(header: Header, body) -> tuple[list, Stats | None, dict | None]:
    """Descriptors, stats and meta from the bytes after the header. Raises
    when the descriptors do not add up to ``payload_len``."""
    if len(body) != header.body_len:
        raise ClusterProtocolError(
            f"frame body is {header.body_len} bytes, got {len(body)}")
    with memoryview(body) as mv:
        descs = []
        total = 0
        off = 0
        for _ in range(header.n_tensors):
            dtype, ndim, role, *rest = DESC.unpack(mv[off:off + DESC.size])
            off += DESC.size
            dims = rest[:MAX_NDIM]
            if ndim > MAX_NDIM:
                raise ClusterProtocolError(f"a tensor descriptor has {ndim} dims")
            if any(dims[ndim:]):
                raise ClusterProtocolError("a tensor descriptor sets dims past its ndim")
            shape = tuple(dims[:ndim])
            n = nbytes_of(dtype, shape)
            if not n or n > DIM_MAX:
                _check_makeable(dtype, shape, n)
            total += n
            descs.append((role, dtype, shape, n))
        if total != header.payload_len:
            raise ClusterProtocolError(
                f"tensor descriptors need {total} payload bytes, the header says "
                f"{header.payload_len}")
        stats = None
        if header.flags & Flag.HAS_STATS:
            stats = Stats.unpack(mv[off:off + STATS.size])
            off += STATS.size
        meta = None
        if header.meta_len:
            try:
                meta = json.loads(bytes(mv[off:off + header.meta_len]).decode("utf-8"),
                                  parse_float=_finite, parse_constant=_no_constant)
            except RecursionError:
                raise ClusterProtocolError("frame meta nests too deep") from None
            except (ValueError, MemoryError) as e:     # UnicodeDecodeError is a ValueError
                raise ClusterProtocolError(f"frame meta is not JSON: {e}") from None
            if not isinstance(meta, dict):
                raise ClusterProtocolError("frame meta must be a JSON object")
        return descs, stats, meta


def _finite(text: str) -> float:
    x = float(text)
    if not math.isfinite(x):
        raise ValueError(f"{text[:20]} is out of range")
    return x


def _no_constant(text: str):
    raise ValueError(f"{text} is not a JSON number")


def split_payload(descs: list, payload) -> list:
    out = []
    mv = memoryview(payload)
    view: memoryview | None = None
    try:
        off = 0
        for role, dtype, shape, n in descs:
            view = mv[off:off + n]
            out.append(Tensor(role, dtype, shape, view))
            view = None
            off += n
        return out
    except BaseException:
        if view is not None:
            view.release()
        for t in out:
            if isinstance(t.data, memoryview):
                t.data.release()
        raise
    finally:
        mv.release()


def build(header: Header, descs: list, stats, meta, payload) -> Frame:
    tensors = split_payload(descs, payload)
    try:
        return Frame(op=header.op, seq=header.seq, flags=header.flags, model=header.model,
                     status=header.status, handle=header.handle, aux=header.aux,
                     meta=meta, stats=stats, tensors=tensors)
    except BaseException:
        for t in tensors:
            if isinstance(t.data, memoryview):
                t.data.release()
        raise


def check_limits(header: Header, *, preauth: bool = False,
                 payload_room: Callable[[], int] | None = None) -> None:
    """Refuse a frame past this node's limits, from its header alone.
    ``payload_room()`` is the most payload bytes the receiver can hold,
    read for a payload past ``ROOM_FREE_MAX``; a frame past it raises
    ClusterFrameTooLarge, every other breach ClusterProtocolError."""
    if preauth:
        if header.n_tensors or header.payload_len or header.meta_len > PREAUTH_META_MAX:
            raise ClusterProtocolError(
                "a handshake frame carries JSON meta only, of at most "
                f"{PREAUTH_META_MAX} bytes")
        return
    if header.meta_len > META_MAX:
        raise ClusterProtocolError(
            f"frame meta of {header.meta_len} bytes, past the {META_MAX}-byte limit")
    if (header.n_tensors or header.payload_len) and header.op not in PAYLOAD_OPS:
        raise ClusterProtocolError(f"{op_name(header.op)} carries no tensors")
    if header.payload_len and not header.n_tensors:
        raise ClusterProtocolError(
            f"{op_name(header.op)} claims {header.payload_len} payload bytes with 0 tensors")
    if header.payload_len > ROOM_FREE_MAX and payload_room is not None:
        room = int(payload_room())
        if header.payload_len > room:
            raise ClusterFrameTooLarge(
                f"a {op_name(header.op)} of {header.payload_len} payload bytes, past the "
                f"{room} bytes of memory that are free", header=header, room=room)


def read_frame(recv_exact: Callable[[int], Any], *, preauth: bool = False,
               payload_room: Callable[[], int] | None = None,
               reserve_payload: Callable[[Header, Callable[[], int]], Any] | None = None
               ) -> Frame:
    """Read one frame through ``recv_exact(n)``, which returns exactly ``n``
    bytes or raises. ``preauth`` holds a handshake frame to its limits, and
    ``payload_room`` bounds the payload (see :func:`check_limits`). With
    ``reserve_payload``, payloads past ``ROOM_FREE_MAX`` are atomically
    checked and leased until receive fails or the returned frame is dropped."""
    header = parse_header(recv_exact(HEADER.size))
    lease = None
    if (not preauth and header.payload_len > ROOM_FREE_MAX
            and payload_room is not None and reserve_payload is not None):
        # Validate non-room limits before reserving bytes.
        check_limits(header, preauth=preauth, payload_room=None)
        lease = reserve_payload(header, payload_room)
    else:
        check_limits(header, preauth=preauth, payload_room=payload_room)
    released_on_err = False
    try:
        body = recv_exact(header.body_len) if header.body_len else b""
        try:
            descs, stats, meta = parse_body(header, body)
        finally:
            close_body = getattr(body, "close", None)
            if callable(close_body):
                close_body()
        payload = recv_exact(header.payload_len) if header.payload_len else b""
        try:
            # On success, Frame.tensors hold memoryview slices into payload (an
            # anonymous mmap past RECV_CHUNK), so closing payload here would raise
            # BufferError; it unmaps once the returned Frame is released.
            frame = build(header, descs, stats, meta, payload)
        except BaseException:
            close_payload = getattr(payload, "close", None)
            if callable(close_payload):
                close_payload()
            raise
    except BaseException:
        released_on_err = True
        if lease is not None:
            lease.release()
        raise
    if lease is not None and not released_on_err:
        frame._payload_lease = lease  # type: ignore[attr-defined]
    return frame


def decode(data) -> Frame:
    """One whole frame from a buffer, for tests and loopback paths."""
    mv = memoryview(data)
    pos = 0

    def take(n: int):
        nonlocal pos
        if pos + n > len(mv):
            raise ClusterProtocolError("frame is truncated")
        out = mv[pos:pos + n]
        pos += n
        return out

    frame = read_frame(take)
    if pos != len(mv):
        raise ClusterProtocolError(f"{len(mv) - pos} bytes after the frame")
    return frame


def to_bytes(frame: Frame) -> bytes:
    return b"".join(bytes(b) for b in encode(frame))
