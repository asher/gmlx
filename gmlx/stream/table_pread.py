"""File-backed row gather for a lookup table no MLX array can hold.

A tensor larger than the device max buffer length has no MTLBuffer, so
neither a zero-copy view nor a copy of it exists: ``kq.load_gguf`` fails
on the whole file. DeepSeek-V4.1's fp8 engram tables are 101 GB each and
pass that ceiling on a 128 GB box (the same tables are 32 GB at Q2_K and
stay under it). The loader leaves such a tensor out of the wire load
through ``kq.load_gguf(skip=...)`` and the table module reads its rows
from the GGUF instead, which is what the reference runtime does too.

The rows a step needs are tiny next to the table: 24 rows of 264 bytes
per token per engram table. Rows stored in a GGUF quant decode through
``kq.dequantize``, float rows by their bytes' dtype. MXFP8 rows (one E8M0 scale byte, then 32 E4M3 values,
per block) and F8_E4M3 rows (one E4M3 byte per value) decode through the
engram codec's lookup tables, so reading them needs no kquant codec. Reads bypass the page cache and round out to
page boundaries, per the ``decode_feeder`` rules, since a 264-byte row
is never page-aligned and an unaligned F_NOCACHE read can wedge in the
kernel. The cost is one host sync per gather, to read the row ids.

With an mlx-kquant that has ``file_rows``, a byte-row table reads through
it instead: the same reads as a node on the table stream, which start
when the row ids are ready, so a decode loop builds its next step while
the GPU runs. ``GMLX_TABLE_LAZY=0`` keeps the host read.

An MXFP8 table is read the same way at any size when mlx-kquant has no
mxfp8 codec to hold it as an array, and an F8_E4M3 table is unless the
load holds it in memory: on an arch that holds its tables when they fit,
or for a model set to ``tables: memory`` (``table_stream.holds_tables``),
a load whose whole fits the budget reads the table's bytes once into one
array, and the rows a step needs are a gather on the GPU, decoded as a
row read from the file is (``load_table_sources``,
``install_deferred_tables``).

``GMLX_TABLE_MAX_BUFFER`` overrides the ceiling (bytes), for tests.
``GMLX_TABLE_PREAD_WORKERS`` sets the reader thread count.
"""
from __future__ import annotations

import fcntl
import mmap
import os
import threading
import time
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from gmlx.device import metal_value

from .feeder_common import read_range_aligned


def max_buffer_bytes() -> int | None:
    """The largest tensor the Metal device can hold in one array, whatever
    the default device is, or None when the limit is unknown (no Metal
    device: a CPU-only build)."""
    env = os.environ.get("GMLX_TABLE_MAX_BUFFER", "")
    if env:
        return int(env)
    try:
        return int(metal_value("max_buffer_length"))
    except Exception:
        return None


@dataclass
class TableSource:
    """One table's rows, addressed in the GGUF file."""
    path: str
    offset: int          # absolute byte offset of row 0
    rows: int
    row_bytes: int
    # The kquant codec of the rows, or None for raw bytes the table module
    # decodes itself.
    codec: str | None = None
    dims: int = 0        # values per row, when codec is set
    out_dtype: mx.Dtype = mx.bfloat16
    _fd: int | None = field(default=None, repr=False)
    _pool: ThreadPoolExecutor | None = field(default=None, repr=False)
    _ahead: ThreadPoolExecutor | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _size: int = field(default=0, repr=False)
    _workers: int = field(default=0, repr=False)
    # Reads between _ready() and _release(). The last one out closes the
    # fd of a closed source, so no pread reads a closed or reused fd.
    _users: int = field(default=0, repr=False)
    _closed: bool = field(default=False, repr=False)
    # Gather cost, so a run can price the tier against its own wall.
    gathers: int = field(default=0, repr=False)
    gathered_rows: int = field(default=0, repr=False)
    gather_seconds: float = field(default=0.0, repr=False)
    # Rows a call took from the read started a chunk ahead of it.
    ahead_rows: int = field(default=0, repr=False)
    # The load holds the table in memory as these bytes instead.
    in_ram: bool = False
    # The load would hold it, but no check of the live memory ran first.
    unchecked: bool = False

    @property
    def nbytes(self) -> int:
        return self.rows * self.row_bytes

    def _ready(self) -> tuple[int, ThreadPoolExecutor, ThreadPoolExecutor]:
        """The fd and the two pools, opened on first use. Every call is
        paired with ``_release``."""
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    f"table source {os.path.basename(self.path)} is closed")
            if self._fd is None:
                fd = os.open(self.path, os.O_RDONLY)
                if hasattr(fcntl, "F_NOCACHE"):
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                self._fd = fd
                self._size = os.fstat(fd).st_size
            if self._pool is None or self._ahead is None:
                self._workers = max(
                    1, int(os.environ.get("GMLX_TABLE_PREAD_WORKERS", "32")))
                self._pool = ThreadPoolExecutor(
                    self._workers, thread_name_prefix="gmlx-table")
                # One thread runs a whole read() ahead of the forward; it
                # must not sit in the row pool, whose workers it joins.
                self._ahead = ThreadPoolExecutor(
                    1, thread_name_prefix="gmlx-table-ahead")
            self._users += 1
            return self._fd, self._pool, self._ahead

    def _release(self) -> None:
        with self._lock:
            self._users -= 1
            fd = None
            if self._closed and not self._users:
                fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)

    def read_ahead(self, ids: np.ndarray):
        """``read(ids)`` on its own thread; a Future of the rows."""
        _, _, ahead = self._ready()
        try:
            return ahead.submit(self.read, ids)
        finally:
            self._release()

    def read(self, ids: np.ndarray) -> np.ndarray:
        """Rows ``ids`` as raw bytes, shape ``[len(ids), row_bytes]``."""
        fd, pool, _ = self._ready()
        try:
            return self._read(fd, pool, ids)
        finally:
            self._release()

    def _read(self, fd: int, pool: ThreadPoolExecutor,
              ids: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        uniq, inv = np.unique(ids, return_inverse=True)
        if uniq.size and (uniq[0] < 0 or uniq[-1] >= self.rows):
            raise IndexError(
                f"table row id out of range: [{uniq[0]}, {uniq[-1]}] "
                f"vs {self.rows} rows in {os.path.basename(self.path)}")
        out = np.empty((uniq.size, self.row_bytes), dtype=np.uint8)
        rb, base, size = self.row_bytes, self.offset, self._size
        mv = memoryview(out.reshape(-1))

        def fill(lo: int, hi: int) -> None:
            for j in range(lo, hi):
                read_range_aligned(
                    fd, mv[j * rb:(j + 1) * rb],
                    base + int(uniq[j]) * rb, size)

        span = max(1, -(-uniq.size // self._workers))
        cuts = [(lo, min(lo + span, uniq.size))
                for lo in range(0, uniq.size, span)]
        if len(cuts) > 1:
            futs = []
            try:
                for lo, hi in cuts:
                    futs.append(pool.submit(fill, lo, hi))
            finally:
                # A close can refuse the next submit. The fd stays open
                # until the reads already queued end. wait() never
                # returns on a fill the close cancelled, so each fill
                # is joined through its own future.
                for f in futs:
                    try:
                        f.exception()
                    except CancelledError:
                        pass
            for f in futs:
                f.result()
        elif cuts:
            fill(*cuts[0])
        self.gathers += 1
        self.gathered_rows += int(uniq.size)
        self.gather_seconds += time.perf_counter() - t0
        return out[inv]

    def close(self, wait: bool = True) -> None:
        """Stop the pools and close the fd. Later reads raise. A queued
        read-ahead is cancelled. The fd closes when the last read in
        flight ends. ``wait=False`` is the finalizer's form: a collection
        that runs on a reader thread cannot join that thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pools = (self._ahead, self._pool)
            self._ahead = self._pool = None
            fd = None
            if not self._users:
                fd, self._fd = self._fd, None
        # Outside the lock: a running read-ahead takes it in _ready().
        for pool in pools:
            if pool is not None:
                pool.shutdown(wait=wait, cancel_futures=True)
        if fd is not None:
            os.close(fd)


def _table_sources(shards: list[str], arch: str | None, cap: int | None,
                   scans: dict | None = None,
                   ) -> tuple[dict[str, TableSource], set]:
    """Every streamable table of ``arch`` in ``shards`` as wire name ->
    source, and the names no array can hold: past the device ceiling,
    or MXFP8 when mlx-kquant cannot hold it. ``scans`` holds headers
    already read, by shard."""
    from .table_stream import streamable_table_names

    pattern = streamable_table_names(arch)
    if pattern is None:
        return {}, set()
    cap = max_buffer_bytes() if cap is None else cap
    from gmlx.load.headerscan import scan_gguf

    out: dict[str, TableSource] = {}
    held: set = set()
    for shard in shards:
        h = (scans or {}).get(shard) or scan_gguf(shard, array_limit=0)
        for t in h.tensors:
            if not pattern.fullmatch(t.name):
                continue
            rows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
            codec = _row_codec(t.type_name)
            out[t.name] = TableSource(
                path=shard, offset=h.data_offset + t.offset, rows=rows,
                row_bytes=t.nbytes // rows, codec=codec,
                dims=int(t.shape[0]) if codec else 0)
            if no_array_holds(t.nbytes, t.type_name, cap):
                held.add(t.name)
    return out, held


def _ram_candidate(arch: str | None, src: TableSource,
                   cap: int | None, env=None) -> bool:
    """Whether a load can hold ``src``, a table no kquant array holds, as
    one array of its file bytes: an F8_E4M3 table (each byte one value,
    decoded after the gather) under the device buffer ceiling, on an arch
    that holds its tables when they fit or for a model set to
    ``tables: memory`` (``table_stream.holds_tables``)."""
    from .table_stream import holds_tables

    return (holds_tables(arch, env) and src.codec == "f8_e4m3"
            and (cap is None or src.nbytes <= cap))


def no_array_holds(nbytes: int, type_name: str, cap: int | None) -> bool:
    """Whether no array can hold a table of ``nbytes`` in GGUF type
    ``type_name``: past the device ceiling ``cap``, or MXFP8 when
    mlx-kquant cannot hold it."""
    return ((cap is not None and nbytes > cap)
            or type_name == "F8_E4M3"
            or (type_name == "MXFP8" and not _kq_has("mxfp8")))


def oversize_tables(shards: list[str], arch: str | None,
                    cap: int | None = None) -> dict[str, TableSource]:
    """Streamable tables of ``arch`` in ``shards`` that no array can hold,
    as wire name -> source: those past the device ceiling, and MXFP8
    ones when mlx-kquant cannot hold them."""
    sources, held = _table_sources(shards, arch, cap)
    return {n: s for n, s in sources.items() if n in held}


def deferred_tables(shards: list[str], arch: str | None,
                    cap: int | None = None, *, budget: int | None = None,
                    latched: bool | None = None, env=None,
                    hold: bool = True, holds=None) -> dict[str, TableSource]:
    """Streamable tables of ``arch`` in ``shards`` that a load reads from
    the file, as wire name -> source: the oversize ones, and, on an arch
    that reads its tables ahead (``table_stream.tables_read_ahead``), all
    of them when the text tensors fit the stream budget without them, or the check before the load latched the step for the memory
    free now (``table_stream.unflagged_tables_stream``), so that the
    model loads with its experts resident. Under a stream flag
    (``latched``, read from the latch when None) the install's ladder
    streams the tables instead. ``hold`` False reads from the file the
    tables a load would hold as their bytes (``ram_tables``): a load no
    check before it cleared for the hold. ``budget`` defaults to the
    device stream budget. ``holds``, a test on tensor names, is a load of
    part of the file (a split model's segment): its tables and the bytes
    it reads stand for the file's, and no arch's hold rule applies to it
    (``table_stream.holds_tables``), so it reads them from the file
    whenever the rest of it fits, as the planner prices each range; a
    model set to ``tables: memory`` still holds them. A function of the
    files, the build and the budget: the wire load calls it for the skip
    list, the model install for the sources."""
    from .table_stream import latched as table_latch
    from .table_stream import tables_read_ahead, unflagged_tables_stream

    if cap is None:
        cap = max_buffer_bytes()
    sources, held = _table_sources(shards, arch, cap)
    if holds is not None:
        sources = {n: s for n, s in sources.items() if holds(n)}
        held &= sources.keys()
    if not sources:
        return {}
    if latched is None:
        latched = table_latch()
    # The arch whose hold rule the load follows: none for a segment.
    rule = arch if holds is None else None
    # The tables the load may hold as their bytes, when nothing reads them
    # from the file: a stream flag leaves them to the file, as before.
    ram = (set() if latched or not hold else
           {n for n in held if _ram_candidate(rule, sources[n], cap, env)})
    if (not latched and len(held) - len(ram) < len(sources)
            and tables_read_ahead(arch)):
        if budget is None:
            from gmlx.device import stream_budget_bytes

            budget = stream_budget_bytes()
        from gmlx.load.discovery import text_tensor_bytes

        if holds is None:
            text = text_tensor_bytes(shards[0]) if shards else None
        else:
            text = _held_bytes(shards, holds)
        tbytes = sum(s.nbytes for s in sources.values())
        if text and unflagged_tables_stream(shards[0], text, tbytes, budget,
                                            env, rule):
            return sources
        if budget is None or not text or text > budget:
            # A load over the budget whole reads them from the file.
            ram = set()
    return {n: s for n, s in sources.items() if n in held and n not in ram}


def ram_tables(shards: list[str], arch: str | None, cap: int | None = None,
               *, budget: int | None = None, latched: bool | None = None,
               env=None, hold: bool = True,
               holds=None) -> dict[str, TableSource]:
    """Streamable tables of ``arch`` in ``shards`` that a load holds in
    memory as their file bytes, as wire name -> source: the F8_E4M3
    tables of an arch that holds its tables when they fit, or of a model
    set to ``tables: memory``, which no kquant array holds and
    ``deferred_tables`` leaves out. Arguments as ``deferred_tables``."""
    if cap is None:
        cap = max_buffer_bytes()
    sources, held = _table_sources(shards, arch, cap)
    if holds is not None:
        sources = {n: s for n, s in sources.items() if holds(n)}
        held &= sources.keys()
    if not held or not hold:
        return {}
    deferred = deferred_tables(shards, arch, cap, budget=budget,
                               latched=latched, env=env, holds=holds)
    return {n: s for n, s in sources.items()
            if n in held and n not in deferred}


def load_table_sources(shards: list[str], arch: str | None,
                       cap: int | None = None, *, env=None,
                       latched: bool | None = None, hold: bool | None = None,
                       holds=None) -> dict[str, TableSource]:
    """The tables the wire load of ``shards`` skips, as wire name ->
    source: those it reads from the file (``deferred_tables``) and those
    it holds as their bytes (``ram_tables``, flagged ``in_ram``). The
    model install takes both (``install_deferred_tables``). It holds one
    only when the check before the load judged the live memory and
    passed with it (``table_stream.allow_table_hold``, read when ``hold``
    is None); without that check the table is read from the file."""
    from .table_stream import table_hold_allowed

    if hold is None:
        hold = bool(shards) and table_hold_allowed(shards[0])
    kw = dict(env=env, latched=latched, hold=hold, holds=holds)
    out = dict(deferred_tables(shards, arch, cap, **kw))
    for name, src in ram_tables(shards, arch, cap, **kw).items():
        src.in_ram = True
        out[name] = src
    if not hold:
        for name in ram_tables(shards, arch, cap, env=env, latched=latched,
                               holds=holds):
            if name in out:
                out[name].unchecked = True
    return out


def _held_bytes(shards: list[str], holds) -> int:
    """Bytes of the tensors of ``shards`` whose names pass ``holds``."""
    from gmlx.load.headerscan import scan_gguf

    return sum(int(t.nbytes) for shard in shards
               for t in scan_gguf(shard, array_limit=0).tensors if holds(t.name))


def oversize_names(path: str, cap: int | None = None) -> list[str]:
    """Every tensor in ``path`` past the device ceiling, whatever its role.
    No array can hold one, so a load of the file must skip it."""
    cap = max_buffer_bytes() if cap is None else cap
    if cap is None:
        return []
    from gmlx.load.headerscan import scan_gguf

    return [t.name for t in scan_gguf(path, array_limit=0).tensors
            if t.nbytes > cap]


def _row_codec(type_name: str) -> str | None:
    """The codec of a table stored as GGML type ``type_name``: None for raw
    bytes (I8 / U8, decoded by the table module), else the lowercase type
    name, which is the kquant codec name."""
    name = type_name.lower()
    return None if name in ("i8", "u8") else name


def _check_codec(name: str, src: TableSource) -> None:
    if (src.codec is None or src.codec in ("mxfp8", "f8_e4m3")
            or src.codec in _FLOAT_ROWS):
        return
    if not _kq_has(src.codec):
        raise RuntimeError(
            f"{name}: reading {src.codec} table rows from the file needs "
            f"an mlx-kquant build with a {src.codec} codec")


def _kq_has(codec: str) -> bool:
    import mlx_kquant as kq

    return codec in set(kq.codecs())


_FLOAT_ROWS = {"f32": mx.float32, "f16": mx.float16, "bf16": mx.bfloat16}

_MXFP8_LUTS: tuple | None = None
_E4M3_LUT: mx.array | None = None


def _decode_mxfp8(raw: mx.array, dims: int) -> mx.array:
    global _MXFP8_LUTS
    if _MXFP8_LUTS is None:
        from gmlx.models.deepseek_v41.engram_codec import tables

        _MXFP8_LUTS = tuple(mx.array(t) for t in tables())
    values, scales = _MXFP8_LUTS
    # Metal flushes subnormals, so a block at the bottom of the scale range
    # (codes 0 and 1, values under 2^-126) decodes to zero on the GPU.
    blocks = raw.reshape(*raw.shape[:-1], dims // 32, 33).astype(mx.int32)
    out = values[blocks[..., 1:]] * scales[blocks[..., :1]]
    return out.reshape(*raw.shape[:-1], dims)


def _decode_f8_e4m3(raw: mx.array) -> mx.array:
    global _E4M3_LUT
    if _E4M3_LUT is None:
        from gmlx.models.deepseek_v41.engram_codec import tables

        _E4M3_LUT = mx.array(tables()[0])
    return _E4M3_LUT[raw.astype(mx.int32)]


def _decode_rows(raw: mx.array, src: TableSource) -> mx.array:
    """``[..., row_bytes]`` uint8 rows to ``[..., dims]`` values. K-quant
    scales live in the row bytes; the scales input is the same 1-byte
    placeholder ``KQuantEmbedding`` passes."""
    if src.codec == "mxfp8":
        out = _decode_mxfp8(raw, src.dims)
    elif src.codec == "f8_e4m3":
        out = _decode_f8_e4m3(raw)
    elif src.codec in _FLOAT_ROWS:
        out = raw.view(_FLOAT_ROWS[src.codec])
    else:
        import mlx_kquant as kq

        out = kq.dequantize(raw.reshape(-1, src.row_bytes),
                            mx.zeros((1,), dtype=mx.uint8), src.codec)
    return out.reshape(*raw.shape[:-1], src.dims).astype(src.out_dtype)


def _lazy_rows(src: TableSource) -> bool:
    """Whether ``src`` reads through ``kq.file_rows``: the op is there,
    and the rows decode without a codec input the load skipped."""
    import mlx_kquant as kq
    from gmlx.envflags import env_bool

    return (hasattr(kq, "file_rows") and env_bool("GMLX_TABLE_LAZY", True)
            and (src.codec is None or src.codec in ("mxfp8", "f8_e4m3")
                 or src.codec in _FLOAT_ROWS or _kq_has(src.codec)))


# kq.file_rows returns zeros for a row it cannot read and counts it; the
# count as of the last check.
_FAILURES_SEEN = 0


def _check_lazy_reads(src: TableSource) -> None:
    global _FAILURES_SEEN
    import mlx_kquant as kq

    n = kq.file_rows_failures()
    if n != _FAILURES_SEEN:
        bad, _FAILURES_SEEN = n - _FAILURES_SEEN, n
        raise OSError(
            f"{bad} table rows could not be read from "
            f"{os.path.basename(src.path)} (row id out of range or a "
            "failed read); the output since the last check is not valid")


_PREAD_CACHE: dict[type, type] = {}


def _pread_class(cls):
    """Per-instance ``__class__`` swap target: the row gather reads the
    GGUF instead of indexing a ``weight`` array, which this table has
    none of. Counts as streamed, since nothing of it is ever wired."""
    sub = _PREAD_CACHE.get(cls)
    if sub is not None:
        return sub

    class _TablePread(cls):
        _kq_table_streamed = True

        def prefetch(self, x) -> None:
            """Start the gather for ``x`` now; the ``__call__`` with the
            same ids joins it instead of reading. The ids depend only on
            the input tokens, so a forward can issue every table's read
            before its first layer runs."""
            src = self._kq_table_source
            if _lazy_rows(src):
                return
            mx.eval(x)
            ids = np.asarray(x, dtype=np.int64).reshape(-1)
            self._kq_ahead = (ids, src.read_ahead(ids))

        def _lazy_read(self, x):
            """The raw rows of ``x``, a ``kq.file_rows`` node."""
            import mlx_kquant as kq

            from .table_stream import arm_rows_cache, table_stream

            src = self._kq_table_source
            # A failed read shows up one call late: the reads of this
            # call have not run yet.
            _check_lazy_reads(src)
            if src._closed:
                raise RuntimeError(
                    f"table source {os.path.basename(src.path)} is closed")
            arm_rows_cache(self)
            out = kq.file_rows(x, src.path, src.offset, src.row_bytes,
                               src.rows, stream=table_stream())
            src.gathers += 1
            src.gathered_rows += int(x.size)
            return out

        def _lazy_decode(self, raw):
            src = self._kq_table_source
            if src.codec is not None:
                return _decode_rows(raw, src)
            if hasattr(self, "kquant_type"):
                raise NotImplementedError(
                    f"{self.kquant_type} table past the device buffer "
                    "ceiling: the file-backed gather handles raw-byte "
                    "rows only")
            decode = getattr(self, "decode_gathered", None)
            return raw if decode is None else decode(raw)

        def rows_by_slot(self, x):
            """The rows of ``x`` [B, L, slots, cols] as one read per slot,
            a list in slot order of [B, L, cols, dims], or None when the
            rows are not read lazily.

            For a model that reads slot by slot, layers apart. Each read
            is started here, so the reads run one after another from the
            moment the ids exist, under the layers ahead of their
            readers, and a reader waits for its own slot only. Left to
            the evaluation of the model's graph, a read is issued when
            the encoder reaches its reader, and the GPU idles through
            it."""
            src = self._kq_table_source
            if not _lazy_rows(src):
                return None
            raws = self._held_rows(x)
            if raws is None:
                raws = self._start_slots(x)
            return [self._lazy_decode(raw)[:, :, 0] for raw in raws]

        def _start_slots(self, x):
            """One read per slot of ``x``, each started, as raw rows."""
            from .table_stream import table_stream

            # Split on the table's stream: the ids cross from the GPU once.
            parts = mx.split(x, x.shape[2], axis=2, stream=table_stream())
            raws = []
            for part in parts:
                raw = self._lazy_read(part)
                # One evaluation per slot: its readers wait on it alone.
                mx.async_eval(raw)
                raws.append(raw)
            return raws

        def hold_ahead(self, x) -> None:
            """Start the reads of ``x`` [B, L, slots, cols], the rows of
            a call still to come, and hold them for the ``rows_by_slot``
            whose ids open ``x``. Called after the reads of the call in
            hand, which run first. One set is held, and the next
            ``rows_by_slot`` takes or drops it."""
            if _lazy_rows(self._kq_table_source):
                object.__setattr__(
                    self, "_kq_rows_ahead", (x, self._start_slots(x)))

        def _held_rows(self, x):
            """The raw rows held for ``x``, by slot, or None when none
            are held or they are the rows of other ids."""
            held = self.__dict__.pop("_kq_rows_ahead", None)
            if held is None:
                return None
            ids, raws = held
            n = x.shape[1]
            if (x.ndim != ids.ndim or x.dtype != ids.dtype
                    or x.shape[0] != ids.shape[0] or n > ids.shape[1]
                    or x.shape[2:] != ids.shape[2:]):
                return None
            whole = n == ids.shape[1]
            if not mx.array_equal(x, ids if whole else ids[:, :n]).item():
                return None
            self._kq_table_source.ahead_rows += int(x.size)
            return raws if whole else [raw[:, :n] for raw in raws]

        def __call__(self, x):
            src = self._kq_table_source
            if _lazy_rows(src):
                return self._lazy_decode(self._lazy_read(x))
            mx.eval(x)
            ids = np.asarray(x, dtype=np.int64).reshape(-1)
            ahead = getattr(self, "_kq_ahead", None)
            if ahead is not None:
                self._kq_ahead = None
                if ahead[0].shape == ids.shape and np.array_equal(ahead[0], ids):
                    rows = ahead[1].result()
                else:
                    ahead[1].result()  # a stale read still owns the pool
                    rows = src.read(ids)
            else:
                rows = src.read(ids)
            out = mx.array(rows).reshape(*x.shape, src.row_bytes)
            if src.codec is not None:
                return _decode_rows(out, src)
            if hasattr(self, "kquant_type"):
                # A skipped tensor brings no <name>.scales, so the module
                # holds only its own placeholder. Fail rather than
                # dequantize against it.
                raise NotImplementedError(
                    f"{self.kquant_type} table past the device buffer "
                    "ceiling: the file-backed gather handles raw-byte "
                    "rows only")
            decode = getattr(self, "decode_gathered", None)
            return out if decode is None else decode(out)

        def as_linear(self, x):
            raise RuntimeError(
                "as_linear on a file-backed table would read the whole "
                "table per call; such a table cannot back a tied lm_head")

        def _extra_repr(self):
            src = self._kq_table_source
            kind = f" {src.codec}" if src.codec else ""
            return f"{src.rows}, file-backed{kind} rows of {src.row_bytes} B"

    _TablePread.__name__ = cls.__name__ + "_TablePread"
    _PREAD_CACHE[cls] = _TablePread
    return _TablePread


def gather_stats(model) -> dict:
    """Row-gather totals over every file-backed table on ``model``:
    reads, rows read, and of those the rows a call found read a chunk
    ahead. The tables run one after another in a forward, so the walls
    add up."""
    from .table_stream import streamable_tables_for

    out = {"tables": 0, "gathers": 0, "rows": 0, "ahead": 0, "seconds": 0.0}
    for _, mod in streamable_tables_for(model):
        src = getattr(mod, "_kq_table_source", None)
        if src is None:
            continue
        out["tables"] += 1
        out["gathers"] += src.gathers
        out["rows"] += src.gathered_rows
        out["ahead"] += src.ahead_rows
        out["seconds"] += src.gather_seconds
    return out


# Reader threads and the read size of a table held in memory.
_HOLD_READERS = 16
_HOLD_CHUNK = 256 << 20


_UNFILLED: list = []


def _unfilled(rows: int, width: int) -> mx.array:
    """A uint8 [rows, width] array whose bytes nothing writes first, for
    reads that fill it. On the GPU a kernel that writes nothing allocates
    it; zeros would write the whole table once more before the reads."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return mx.zeros((rows, width), dtype=mx.uint8)
    if not _UNFILLED:
        _UNFILLED.append(mx.fast.metal_kernel(
            name="gmlx_table_unfilled", input_names=[],
            output_names=["out"], source=""))
    (out,) = _UNFILLED[0](inputs=[], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                          output_shapes=[(rows, width)],
                          output_dtypes=[mx.uint8], init_value=None)
    return out


def _read_in_ram(src: TableSource) -> mx.array:
    """``src``'s bytes as one uint8 array [rows, row_bytes], read by
    parallel F_NOCACHE preads straight into the array's buffer. A few
    spare rows ahead of the table put it at its file page phase when a
    whole row count can, so the reads take the kernel's direct path and
    none goes through the page cache. The buffer is rows by row_bytes
    because an MLX dimension stops at 2**31 and a table can pass that."""
    from concurrent.futures import ThreadPoolExecutor
    from math import gcd

    from .feeder_common import read_range_aligned

    page, rb = mmap.PAGESIZE, src.row_bytes
    spare = page // gcd(rb, page)
    cap = max_buffer_bytes()
    if cap is not None and src.nbytes + spare * rb > cap:
        spare = 0
    buf = _unfilled(src.rows + spare, rb)
    mx.eval(buf)
    host = np.array(buf, copy=False).reshape(-1)
    base = host.ctypes.data
    lead = next((k for k in range(spare)
                 if (base + k * rb - src.offset) % page == 0), 0)
    view = memoryview(host[lead * rb:lead * rb + src.nbytes])
    fd = os.open(src.path, os.O_RDONLY)
    try:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        size = os.fstat(fd).st_size

        def fill(lo: int) -> None:
            hi = min(lo + _HOLD_CHUNK, src.nbytes)
            read_range_aligned(fd, view[lo:hi], src.offset + lo, size)

        with ThreadPoolExecutor(_HOLD_READERS,
                                thread_name_prefix="gmlx-table-hold") as ex:
            list(ex.map(fill, range(0, src.nbytes, _HOLD_CHUNK)))
    finally:
        os.close(fd)
    weight = buf[lead:lead + src.rows]
    mx.eval(weight)
    return weight


_IN_RAM_CACHE: dict[type, type] = {}


def _in_ram_class(cls):
    """Per-instance ``__class__`` swap target for a table held as its
    file bytes: the gather indexes ``weight`` (uint8 rows) on the GPU and
    decodes the rows as a read from the file does."""
    sub = _IN_RAM_CACHE.get(cls)
    if sub is not None:
        return sub
    from .table_hold import reading

    class _TableInRam(cls):
        _kq_table_in_ram = True

        def __call__(self, x):
            # Until the worker's next step boundary, a graph reads it.
            reading()
            return _decode_rows(self.weight[x], self._kq_table_rows)

        def as_linear(self, x):
            raise RuntimeError(
                "as_linear on a table held as its file bytes; such a table "
                "cannot back a tied lm_head")

        def _extra_repr(self):
            src = self._kq_table_rows
            return (f"{src.rows}, {src.codec} rows of {src.row_bytes} B "
                    "held in memory")

    _TableInRam.__name__ = cls.__name__ + "_TableInRam"
    _IN_RAM_CACHE[cls] = _TableInRam
    return _TableInRam


def held_table_params(model) -> set[str]:
    """Parameter names of the tables ``install_deferred_tables`` holds in
    memory: their bytes came from the file, so no tensor of the load
    fills them."""
    return {f"{name}.weight" for name, mod in model.named_modules()
            if getattr(mod, "_kq_table_in_ram", False)}


def prepare_drop(model):
    """What ``drop_held_tables`` maps and reads ahead for ``model``, made
    off its worker (``table_stream.prepare_gathered_drop``), or None. A
    table held as its file bytes needs none."""
    from .table_stream import prepare_gathered_drop

    return prepare_gathered_drop(model)


def drop_held_tables(model, prepared=None) -> int:
    """Read every table ``install_deferred_tables`` holds in memory from
    the file instead, and free its bytes: a load whose resident wire
    stopped streams its experts, and the memory the wire found short
    holds no table either. The per-layer tables a load holds by its
    arch's rule go too (``table_stream.drop_gathered_tables``), through
    the maps ``prepare_drop`` made for them (``prepared``). Returns the
    bytes dropped."""
    from .table_stream import drop_gathered_tables, streamable_tables_for

    gathered = dropped = drop_gathered_tables(model, prepared=prepared)
    # The arrays of the file's bytes, held until the holder is told: a
    # shed that watches the drops finds it gone once they leave memory
    # (``table_hold.watch_drops``).
    held = []
    for _, mod in streamable_tables_for(model, include_in_ram=True):
        if not getattr(mod, "_kq_table_in_ram", False):
            continue
        src = mod._kq_table_rows
        base = type(mod).__bases__[0]
        held.append(mod["weight"])
        del mod["weight"]
        src.in_ram = False
        mod._kq_table_source = src
        mod.__class__ = _pread_class(base)
        weakref.finalize(mod, src.close, False)
        dropped += src.nbytes
    going = None
    if dropped:
        from . import table_hold

        going = table_hold.letting_go(model)
    try:
        if dropped:
            table_hold.released(model)
        held.clear()
    finally:
        if dropped:
            table_hold.let_go(going)
    if dropped > gathered:
        # An array of the file's bytes goes to MLX's cache when freed.
        mx.clear_cache()
    return dropped


def install_lines(sources: dict[str, TableSource],
                  attached: list[str], env=None) -> list[str]:
    """The load's lines for the tables ``install_deferred_tables``
    attached: those read from the file, and those held in memory. For a
    model set to ``tables: memory`` that reads one from the file, a line
    that says why."""
    from .table_stream import stream_ple_env

    lines = []
    for in_ram, what in ((False, "read from the GGUF"),
                         (True, "held in memory")):
        names = [n for n in attached if sources[n].in_ram == in_ram]
        if names:
            gb = sum(sources[n].nbytes for n in names) / 1e9
            lines.append(f"[install] {len(names)} table(s) {what}, "
                         f"{gb:.1f} GB: {', '.join(names)}")
    kept = [sources[n] for n in attached if not sources[n].in_ram]
    if kept and stream_ple_env(env) == "memory":
        lines.append("[install] tables: memory reads "
                     f"{', '.join(n for n in attached if not sources[n].in_ram)}"
                     f" from the file: {_why_from_file(kept)}")
    return lines


def _why_from_file(srcs: list[TableSource]) -> str:
    """Why a load set to ``tables: memory`` reads ``srcs`` from the file."""
    from .table_stream import latched

    if latched():
        return "a stream placement reads the tables from the file"
    if any(s.unchecked for s in srcs):
        return "no check of the live memory ran before this load"
    cap = max_buffer_bytes()
    if cap is not None and any(s.nbytes > cap for s in srcs):
        return (f"past {cap / 1e9:.1f} GB, the largest buffer this Mac "
                "holds")
    if any(s.codec != "f8_e4m3" and no_array_holds(s.nbytes,
                                                    s.codec.upper(), cap)
           for s in srcs if s.codec):
        return "this mlx-kquant holds no array of its codec"
    return "the model does not fit in memory with it"


def install_deferred_tables(model, sources: dict[str, TableSource]) -> list[str]:
    """Attach file sources to the tables the wire load skipped, and drop
    their placeholder ``weight``, or, for a source the load holds in
    memory (``in_ram``), read its bytes into ``weight`` and gather from
    that. Returns the wire names installed this call; a source with no
    module on ``model`` raises, because the table would otherwise answer
    from an uninitialized array."""
    if not sources:
        return []
    from .table_stream import STREAMABLE_TABLES, streamable_tables_for

    spec = STREAMABLE_TABLES.get(getattr(model, "model_type", None))
    cache_bytes = spec.file_rows_cache_bytes if spec is not None else 0
    done: list[str] = []
    already: set[str] = set()
    for tier, mod in streamable_tables_for(model, include_in_ram=True):
        src = sources.get(tier.gguf_name)
        if src is None:
            continue
        if (getattr(mod, "_kq_table_source", None) is not None
                or getattr(mod, "_kq_table_in_ram", False)):
            already.add(tier.gguf_name)
            continue
        w = getattr(mod, "weight", None)
        want = src.dims if src.codec else src.row_bytes
        if w is not None and int(w.shape[-1]) != want:
            raise ValueError(
                f"{tier.gguf_name}: model row width {w.shape[-1]} != file "
                f"{want}")
        rows = int(np.prod(w.shape[:-1])) if w is not None else src.rows
        if rows != src.rows:
            raise ValueError(
                f"{tier.gguf_name}: model rows {rows} != file {src.rows}")
        _check_codec(tier.gguf_name, src)
        if src.codec is not None:
            from gmlx.load.dtypes import activation_dtype

            src.out_dtype = activation_dtype(getattr(model, "model_type", None))
        if src.in_ram:
            mod.weight = _read_in_ram(src)
            mod._kq_table_rows = src
            mod.__class__ = _in_ram_class(mod.__class__)
            done.append(tier.gguf_name)
            continue
        mod._kq_table_source = src
        if cache_bytes:
            mod._kq_rows_cache = cache_bytes
        if w is not None:
            del mod["weight"]
        mod.__class__ = _pread_class(mod.__class__)
        # The fd and the reader pool outlive every reference but the
        # module's; a server that releases models would leak both.
        weakref.finalize(mod, src.close, False)
        done.append(tier.gguf_name)
    missed = sorted(set(sources) - set(done) - already)
    if missed:
        raise ValueError(
            f"{len(missed)} oversize tables have no module to attach to: "
            f"{missed}")
    held = sum(sources[n].nbytes for n in done if sources[n].in_ram)
    if held:
        from .table_stream import stream_ple_env

        # Held by the arch's rule, the bytes are reclaimable; a model set
        # to ``tables: memory`` pins them.
        if stream_ple_env() != "memory":
            from .table_hold import hold

            hold(model, held)
    return done
