"""Fast GGUF metadata scan.

mmap + skip-parse of the KV block and tensor infos: every GGUF value is
length-prefixed, so large arrays (tokenizer vocab/merges) are seeked past
instead of materialized. Multi-GB files scan in milliseconds where gguf-py's
``GGUFReader`` spends seconds building per-element views. Tensor data is
never touched; the tensor table also yields the expected file size, which
catches truncated downloads without reading a single weight.

A header is not trusted: what a scan walks and holds is bounded by the
file whatever its counts and lengths claim (``_Header``), and one that
runs past the end raises ``HeaderEnds``.

KVs come back as a plain dict, the shape the ``gguf_meta`` readers and
``discovery._classify_meta`` already accept.
"""

from __future__ import annotations

import contextlib
import contextvars
import mmap
import os
import struct
import threading
from dataclasses import dataclass

_MAGIC = b"GGUF"
_DEFAULT_ALIGNMENT = 32

# GGML type ids newer than the installed gguf-py: id -> (name, (block, type_size)).
# Id 43 has three owners; resolve it with type_43_format, not from this table.
QUANT_TYPE_FALLBACK = {
    42: ("Q2_0", (64, 18)),       # llama.cpp GGML_TYPE_Q2_0
    43: ("STQ1_0", (256, 42)),    # llama.cpp PR #22836
    # STQ1_0 in the Hy4 llama.cpp tree, where F8_E4M3 takes 43.
    44: ("STQ1_0", (256, 42)),
    # PrismML/llama.cpp (branch prism, no upstream PR): PQ2_0 is commit
    # 8bbb28b76, PTQ1_0 is e19819227. Private ids; they may move.
    142: ("PQ2_0", (128, 34)),
    143: ("PTQ1_0", (128, 28)),
}

# Three unmerged llama.cpp formats use type id 43: STQ1_0 (PR #22836, ternary
# weights), MXFP8 (PR #30817, gather-only lookup tables, one E8M0 scale
# byte and 32 E4M3 bytes per block) and F8_E4M3 (the hy_v4_flash patch,
# gather-only lookup tables, one E4M3 byte per value with no scale). The
# bytes a tensor spans in the file tell them apart: STQ1_0 is 6.1x smaller
# than the other two, and F8_E4M3 is read only at its exact size, because
# an MXFP8 table is 1/32 larger.
TYPE_43 = 43
TYPE_43_FORMATS = {"STQ1_0": (256, 42), "MXFP8": (32, 33), "F8_E4M3": (1, 1)}
# Bytes past an STQ1_0 tensor at the end of a file that still read as
# STQ1_0; a longer span short of MXFP8 is a cut MXFP8 table.
TYPE_43_END_SLACK = 1 << 20

# Block geometry by type name, for the types gguf-py does not know.
FALLBACK_SIZES_BY_NAME = {
    **{name: geom for name, geom in QUANT_TYPE_FALLBACK.values()},
    **TYPE_43_FORMATS,
}


def type_43_format(n_elems: int, span: int | None, alignment: int, *,
                   at_end: bool = False) -> str:
    """The format of a type-43 tensor of ``n_elems`` values whose data spans
    ``span`` bytes: up to the next tensor, or to the end of the file when
    ``at_end``. A span that is unknown (a header prefix with no file size)
    reads as STQ1_0, the older owner; the local scan decides again.

    MXFP8 is read when it fits in the span and STQ1_0 when it does not,
    as mlx-kquant reads them. F8_E4M3 is read when the span is its exact
    size, up to the alignment padding. At the end of the file a span short
    of MXFP8 but more than TYPE_43_END_SLACK past STQ1_0 is a cut MXFP8
    table, which the size check flags."""
    if span is None:
        return "STQ1_0"
    sizes = {name: n_elems // block * tsize
             for name, (block, tsize) in TYPE_43_FORMATS.items()}
    can = {name for name, (block, _) in TYPE_43_FORMATS.items()
           if n_elems % block == 0}
    stq, mx, f8 = sizes["STQ1_0"], sizes["MXFP8"], sizes["F8_E4M3"]
    slack = max(alignment, TYPE_43_END_SLACK)
    if "MXFP8" in can and span >= mx:
        return "MXFP8"
    if f8 <= span < f8 + alignment:
        return "F8_E4M3"
    if "MXFP8" in can and at_end and (
            "STQ1_0" not in can or span >= stq + slack):
        return "MXFP8"
    if "STQ1_0" in can and (span >= stq or at_end):
        return "STQ1_0"
    raise ValueError(
        f"type-43 tensor of {n_elems} values spans {span} bytes, which is "
        f"neither STQ1_0 ({stq} bytes) nor MXFP8 ({mx} bytes) nor "
        f"F8_E4M3 ({f8} bytes)")


def type_43_spans(entries, data_end: int | None) -> dict[int, tuple[int | None, bool]]:
    """``{index: (span, at_end)}`` for the type-43 entries of a tensor table.
    ``entries`` is ``[(ggml_type, data_offset), ...]`` in file order and
    ``data_end`` the data section's length, or None when unknown."""
    order = sorted(range(len(entries)), key=lambda i: entries[i][1])
    out: dict[int, tuple[int | None, bool]] = {}
    for pos, i in enumerate(order):
        if entries[i][0] != TYPE_43:
            continue
        if pos + 1 < len(order):
            out[i] = (entries[order[pos + 1]][1] - entries[i][1], False)
        else:
            out[i] = (None if not data_end else data_end - entries[i][1], True)
    return out

# GGUF metadata value types -> struct code (fixed-size scalars only).
_SCALAR = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
}
_STRING = 8
_ARRAY = 9
_U64 = struct.Struct("<Q")
_TENSOR_TAIL = struct.Struct("<IQ")

# What a scan walks and holds stays bounded by the file, whatever its
# header claims. A count or a length whose smallest encoding runs past
# the bytes left is refused before any walk; an array over the limit is
# walked without a list; and arrays nest at most _MAX_DEPTH deep (real
# GGUFs hold no array inside another). Every key, value and tensor entry
# a scan builds is charged before it is built (_Header.hold), and the
# charges are priced against the memory free when it holds them: the
# free, purgeable and file-backed pages the kernel hands back without
# swapping anyone, less _RESERVE for the rest of the process. A scan that
# holds less than _UNPRICED reads no figure and is never refused, so a
# real header reads as it always did, on a Mac whose memory free is short
# too: a real header's keys and tensor table are charged under 2 MiB, and a
# whole 262k-token vocabulary about 120 MiB, under half of it.
_LIMIT = 2048
_MAX_DEPTH = 4
# The most dims a tensor entry may claim: GGML has 4 (GGML_MAX_DIMS), and
# the product of many huge dims takes time that grows with their square.
_MAX_DIMS = 8
_UNPRICED = 256 << 20
_RESERVE = 1 << 30
# The charges, in bytes: the most the objects take at once, measured with
# tracemalloc on CPython 3.12 (tests/load/test_headerscan.py measures them
# again). A string of n UTF-8 bytes keeps _STR + 4n (four bytes a character
# at worst) and holds 3n + _DECODE more while it decodes (the bytes copy
# and the wider buffers of the decode). A list or a tuple takes _LIST and
# 8 a slot; a dict entry _ENTRY with its table's growth; a scalar read in
# an array _ELEMENT (its object and the slots of the tuple read and of the
# list); an array walked, not read, _SKIPPED; a tensor entry _TENSOR, _DIM
# a dimension and its name, with what the type-43 sizing holds beside it;
# and the scan's own objects _BASE.
_STR = 64
_DECODE = 256
_LIST = 64
_ENTRY = 72
_ELEMENT = {"B": 16, "?": 16, "b": 48, "H": 48, "h": 48, "I": 48, "i": 48,
            "Q": 52, "q": 52, "f": 40, "d": 40}
_SKIPPED = 128
_TENSOR = 512
_DIM = 96
_BASE = 16384
# The smallest encodings: a key/value pair (an empty key and a u8), a
# tensor entry (an empty name and no dims), a string and an array.
_LEAST_KV = 8 + 4 + 1
_LEAST_TENSOR = 8 + 4 + 4 + 8
_LEAST = {_STRING: 8, _ARRAY: 12}


class HeaderEnds(struct.error, ValueError):
    """A count or a length of the header runs past the end of the bytes
    read: a file cut inside its header, or a header that lies. Both a
    ``struct.error``, as a read past the end raised before, and the
    ``ValueError`` of a bad header."""


@dataclass(frozen=True)
class TensorMeta:
    name: str
    shape: tuple[int, ...]
    type_name: str
    offset: int          # relative to the data section
    nbytes: int


@dataclass(frozen=True)
class HeaderScan:
    path: str
    version: int
    kv: dict
    skipped: dict        # key -> element count, for arrays over the limit
    tensors: list[TensorMeta]
    n_tensors: int
    data_offset: int
    expected_size: int   # data_offset + end of last tensor; 0 without tensors
    size: int            # actual file size
    truncated: bool


def _free_memory() -> int | None:
    """The memory the kernel hands back without swapping anyone, or None
    when it cannot be read."""
    try:
        from gmlx.stream.budget import reclaimable_ram_bytes

        return reclaimable_ram_bytes()
    except Exception:  # noqa: BLE001 - no figure, no price
        return None


def _mib(n: int, up: bool) -> str:
    """``n`` bytes in MiB, rounded up when ``up`` and down otherwise."""
    tenths = -(-n * 10 // (1 << 20)) if up else n * 10 // (1 << 20)
    return f"{tenths / 10:.1f} MiB"


class _Held:
    """The bytes the scans of one operation hold so far, the headers they
    read, and what they may hold: _UNPRICED until they read the memory
    free, then _UNPRICED and the memory free less _RESERVE ((held, free)
    at the reading in ``priced``)."""

    def __init__(self):
        self.held = 0
        self.headers = 0
        self.room = _UNPRICED
        self.priced: tuple[int, int] | None = None


# Set while the scans of one operation, whose results are held together,
# count into one _Held (``held_together``).
_TOGETHER: contextvars.ContextVar[_Held | None] = contextvars.ContextVar(
    "gmlx_headerscan_together", default=None)


@contextlib.contextmanager
def held_together():
    """The scans run in this block, on this thread, count what they hold
    into one total, as the results of an operation that keeps them all,
    the shards of one model: they share the floor any scan may hold
    unpriced, and what they hold past it is priced once against the
    memory free."""
    if _TOGETHER.get() is not None:
        yield
        return
    token = _TOGETHER.set(_Held())
    try:
        yield
    finally:
        _TOGETHER.reset(token)


class _Header:
    """The bytes of one header, ``whole`` when they are the whole file, and
    what its scan holds (``count``): its own, or that of the scans held
    together with it."""

    def __init__(self, buf, path: str, whole: bool):
        self.buf, self.path, self.whole = buf, path, whole
        self.end = len(buf)
        self.count = _TOGETHER.get() or _Held()
        self.count.headers += 1

    @property
    def held(self) -> int:
        return self.count.held

    @property
    def priced(self) -> tuple[int, int] | None:
        return self.count.priced

    def need(self, off: int, n: int, what: str) -> None:
        if n > self.end - off:
            where = "the file" if self.whole else "the header bytes read"
            raise HeaderEnds(f"{self.path}: {what} at byte {off} needs {n} bytes, past "
                             f"the end of {where}")

    def hold(self, n: int) -> None:
        """Count ``n`` more bytes held. The first time the scan, with the
        scans held together with it, holds past _UNPRICED, read the memory
        free, once: they may hold _UNPRICED in all, and what they hold past
        that must fit in the memory free less _RESERVE, however they came
        to hold it. No figure, no price."""
        c = self.count
        before = c.held
        c.held += n
        if c.held <= c.room:
            return
        if c.priced is None:
            free = _free_memory()
            if free is None:
                c.room = float("inf")
                return
            c.priced = (before, free)
            c.room = max(before, _UNPRICED) + free - _RESERVE
            if c.held <= c.room:
                return
        free = c.priced[1]
        floor = c.room - free + _RESERVE
        what, whose = ("the header needs", "its") if c.headers == 1 else (
            f"the header and the {c.headers - 1} read before it need", "their")
        raise ValueError(
            f"{self.path}: {what} at least {_mib(c.held, True)} of memory for {whose} keys, "
            f"values and tensor entries, {_mib(floor, False)} that any scan may hold and "
            f"{_mib(c.held - floor, True)} past it, and {_mib(free, False)} is free, "
            f"{_mib(_RESERVE, False)} of which stays free")

    def unpack(self, fmt: str, off: int, what: str) -> tuple:
        self.need(off, struct.calcsize(fmt), what)
        return struct.unpack_from(fmt, self.buf, off)

    def string(self, off: int, what: str) -> tuple[str, int]:
        (n,) = self.unpack("<Q", off, what)
        off += 8
        self.need(off, n, what)
        passing = 3 * n + _DECODE
        self.hold(_STR + 4 * n + passing)
        s = self.buf[off:off + n].decode("utf-8", errors="replace")
        self.count.held -= passing
        return s, off + n

    def skip_strings(self, off: int, count: int) -> int:
        """The offset past ``count`` strings at ``off``. The lengths are
        walked unchecked, and the walk then checked against the bytes
        left once: the array's count bounds it by the file already."""
        unpack, buf, start = _U64.unpack_from, self.buf, off
        try:
            for _ in range(count):
                off += 8 + unpack(buf, off)[0]
        except (struct.error, OverflowError):
            off = self.end + 1
        if off > self.end:
            where = "the file" if self.whole else "the header bytes read"
            raise HeaderEnds(f"{self.path}: the {count} strings of an array at byte {start} run "
                             f"past the end of {where}")
        return off

    def strings(self, off: int, count: int) -> tuple[list, int]:
        """``count`` strings at ``off`` read whole, charged as one before
        any is built."""
        end = self.skip_strings(off, count)
        text = end - off - 8 * count
        passing = 3 * text + _DECODE
        self.hold(_LIST + count * (8 + _STR) + 4 * text + passing)
        unpack, buf = _U64.unpack_from, self.buf
        vals = [None] * count
        for i in range(count):
            a = off + 8
            off = a + unpack(buf, off)[0]
            vals[i] = buf[a:off].decode("utf-8", errors="replace")
        self.count.held -= passing
        return vals, off

    def array(self, off: int, depth: int) -> tuple[int, int, int]:
        """``(etype, count, offset)`` of the array at ``off``, the
        ``depth``-th one deep, its count checked against the bytes left."""
        if depth > _MAX_DEPTH:
            raise ValueError(f"{self.path}: arrays nest more than {_MAX_DEPTH} deep at byte {off}")
        etype, count = self.unpack("<IQ", off, "an array")
        off += 12
        code = _SCALAR.get(etype)
        least = struct.calcsize(code) if code is not None else _LEAST.get(etype)
        if least is None and count:
            raise ValueError(f"unknown GGUF value type {etype}")
        self.need(off, count * (least or 0), f"an array of {count} values")
        return etype, count, off

    def value(self, off: int, vtype: int, limit: int, depth: int = 0):
        """``(value, new_offset)``. An array longer than ``limit`` is
        walked, not read, and returns its element count as ``_Skipped``."""
        code = _SCALAR.get(vtype)
        if code is not None:
            self.hold(_LIST + _ELEMENT[code])
            (v,) = self.unpack("<" + code, off, "a value")
            return v, off + struct.calcsize(code)
        if vtype == _STRING:
            return self.string(off, "a string")
        if vtype != _ARRAY:
            raise ValueError(f"unknown GGUF value type {vtype}")
        etype, count, off = self.array(off, depth + 1)
        if count > limit:
            self.hold(_SKIPPED)
            return _Skipped(count), self.skip(off, etype, count, depth + 1)
        ecode = _SCALAR.get(etype)
        if ecode is not None:
            self.hold(2 * _LIST + count * _ELEMENT[ecode])
            vals = list(struct.unpack_from(f"<{count}{ecode}", self.buf, off))
            return vals, off + count * struct.calcsize(ecode)
        if etype == _STRING:
            return self.strings(off, count)
        self.hold(_LIST + 8 * count)
        vals = [None] * count
        for i in range(count):
            vals[i], off = self.value(off, etype, limit, depth + 1)
        return vals, off

    def skip(self, off: int, etype: int, count: int, depth: int) -> int:
        """The offset past ``count`` elements of type ``etype`` at ``off``,
        inside an array ``depth`` deep: fixed-size ones by seek, the others
        one by one, holding nothing."""
        code = _SCALAR.get(etype)
        if code is not None:
            return off + count * struct.calcsize(code)
        if etype == _STRING:
            return self.skip_strings(off, count)
        for _ in range(count):
            inner, n, off = self.array(off, depth + 1)
            off = self.skip(off, inner, n, depth + 1)
        return off

    def tensor(self, off: int) -> tuple[tuple, int]:
        """The ``(name, dims, ggml_type, data_offset)`` of the tensor entry
        at ``off``, charged before it is built, and the offset past it."""
        buf = self.buf
        (n,) = self.unpack("<Q", off, "a tensor entry")
        a = off + 8
        off = a + n
        self.need(a, n + 4, "a tensor name")
        (n_dims,) = struct.unpack_from("<I", buf, off)
        if n_dims > _MAX_DIMS:
            raise ValueError(f"{self.path}: the tensor entry at byte {off} claims {n_dims} "
                             f"dims, more than {_MAX_DIMS}")
        off += 4
        self.need(off, 8 * n_dims + 12, "a tensor shape")
        passing = 3 * n + _DECODE
        self.hold(_TENSOR + _STR + 4 * n + _DIM * n_dims + passing)
        name = buf[a:a + n].decode("utf-8", errors="replace")
        self.count.held -= passing
        dims = struct.unpack_from(f"<{n_dims}Q", buf, off)
        off += 8 * n_dims
        ttype, toff = _TENSOR_TAIL.unpack_from(buf, off)
        return (name, dims, ttype, toff), off + 12


class _Skipped(int):
    """Element count of an array that was seeked past, not read."""


# The scans of the open ``scan_memo`` on each thread, by path:
# (scan, include_tensors, array_limit).
_MEMO = threading.local()


@contextlib.contextmanager
def scan_memo():
    """Inside, on the calling thread, each file's header is parsed once: a
    later ``scan_gguf`` of it gets the first parse when that one read as
    much (the tensor table, arrays up to the same limit)."""
    outer = getattr(_MEMO, "scans", None)
    if outer is None:
        _MEMO.scans = {}
    try:
        yield
    finally:
        if outer is None:
            _MEMO.scans = None


def scan_gguf(path: str, *, include_tensors: bool = True,
              array_limit: int = _LIMIT,
              kv_until: str | None = None) -> HeaderScan:
    """Parse a GGUF's KV block (and optionally tensor infos) without touching
    tensor data. Raises ``ValueError`` on a malformed header, and
    ``HeaderEnds``, a ``ValueError`` too, when it runs past the end of the
    file. ``kv_until`` stops at that key: the KVs up to it, no tensors, no
    parse of the rest (``general.architecture``, which a GGUF writes
    first)."""
    memo = getattr(_MEMO, "scans", None)
    if memo is not None:
        got = memo.get(path)
        if (got is not None and (got[1] or not include_tensors)
                and got[2] >= array_limit):
            return got[0]
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        buf = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        try:
            scan = _scan(buf, path, size, include_tensors, array_limit,
                         kv_until, whole=True)
        finally:
            buf.close()
    if memo is not None and kv_until is None:
        memo[path] = (scan, include_tensors, array_limit)
    return scan


def scan_shards(paths: list[str], *, array_limit: int = _LIMIT) -> list[HeaderScan]:
    """The scans of a split model's shards, tensors included: the first
    shard, which holds the model's keys, read with ``array_limit``, and
    the others for their tensor tables, every array skipped. A whole
    vocabulary is then read once, not once a shard. The scans are held
    together (``held_together``)."""
    with held_together():
        return [scan_gguf(p, array_limit=array_limit if i == 0 else 0)
                for i, p in enumerate(paths)]


def scan_bytes(buf: bytes, path: str, size: int, *,
               array_limit: int = _LIMIT) -> HeaderScan:
    """Parse a header prefix already in memory (a remote range read).
    ``size`` is the whole file's size when known, else 0. Raises
    ``ValueError`` on a malformed header and ``HeaderEnds`` (a
    ``struct.error``) when the prefix ends before the tensor table does."""
    return _scan(buf, path, size, True, array_limit, whole=bool(size) and len(buf) >= size)


def _scan(buf, path, size, include_tensors, limit,
          until=None, *, whole: bool) -> HeaderScan:
    if buf[:4] != _MAGIC:
        raise ValueError(f"{path}: not a GGUF (bad magic)")
    h = _Header(buf, path, whole)
    version, n_tensors, n_kv = h.unpack("<IQQ", 4, "the header")
    if version < 2:
        raise ValueError(f"{path}: GGUF v{version} not supported")
    off = 24

    h.hold(_BASE)
    kv: dict = {}
    skipped: dict = {}
    if until is None:
        # A scan to a key reads no further, and each read checks its end.
        h.need(off, n_kv * _LEAST_KV, f"{n_kv} keys")
    for _ in range(n_kv):
        key, off = h.string(off, "a key")
        (vtype,) = h.unpack("<I", off, "a value type")
        h.hold(_ENTRY)
        v, off = h.value(off + 4, vtype, limit)
        if isinstance(v, _Skipped):
            skipped[key] = int(v)
        else:
            kv[key] = v
        if key == until:
            include_tensors = False
            break

    tensors: list[TensorMeta] = []
    expected = 0
    alignment = int(kv.get("general.alignment") or _DEFAULT_ALIGNMENT)
    if include_tensors:
        from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
        h.need(off, n_tensors * _LEAST_TENSOR, f"{n_tensors} tensor entries")
        h.hold(2 * (_LIST + 8 * n_tensors))
        raw: list = [None] * n_tensors
        for i in range(n_tensors):
            raw[i], off = h.tensor(off)
        tensors = [None] * n_tensors  # type: ignore[list-item]
        data_offset = (off + alignment - 1) // alignment * alignment
        spans = type_43_spans([(r[2], r[3]) for r in raw],
                              size - data_offset if size else None)
        for i, (name, dims, ttype, toff) in enumerate(raw):
            n_elems = 1
            for d in dims:
                n_elems *= d
            if ttype == TYPE_43:
                span, at_end = spans[i]
                try:
                    tname = type_43_format(n_elems, span, alignment,
                                           at_end=at_end)
                except ValueError as e:
                    raise ValueError(f"{path}: {name}: {e}") from None
                block, tsize = TYPE_43_FORMATS[tname]
            else:
                try:
                    qt = GGMLQuantizationType(ttype)
                    block, tsize = GGML_QUANT_SIZES[qt]
                    tname = qt.name
                except (ValueError, KeyError):
                    if ttype not in QUANT_TYPE_FALLBACK:
                        raise ValueError(
                            f"{path}: unknown ggml tensor type {ttype}")
                    tname, (block, tsize) = QUANT_TYPE_FALLBACK[ttype]
            nbytes = n_elems // block * tsize
            tensors[i] = TensorMeta(name, tuple(int(d) for d in dims), tname, toff, nbytes)
        if tensors:
            expected = data_offset + max(t.offset + t.nbytes for t in tensors)
    else:
        data_offset = 0
        n_tensors = int(n_tensors)

    return HeaderScan(path=path, version=version, kv=kv, skipped=skipped,
                      tensors=tensors, n_tensors=int(n_tensors),
                      data_offset=data_offset, expected_size=expected,
                      size=size, truncated=bool(expected and size < expected))
