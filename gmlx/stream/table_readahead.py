"""Read a streamed lookup table's pages ahead of the prefill.

A table its load maps outside MLX's tracker, such as Qwen3.8-Flash-Next's
per-layer embedding table, is never wired: the gather on the table stream
reads its rows through page faults, one at a time, and a cold page stalls
the chunk for a disk read. The rows a token reads are a hash of its token
history, known before its chunk runs. Just before each prefill chunk's
forward (``read_ahead``, from the stock prompt step and the MTP prefill
body) the read-ahead hashes the chunk's rows on the host, asks the kernel
which of their pages are resident (``mincore``, one call per page) and
reads the rest into the page cache on worker threads (``pread``), in the
order the tokens read them, while the chunk's own gather runs. The rows
of the two chunks after it follow, so later chunks find their pages read.

The gather still takes one page fault a row for a page that is in the
page cache but not yet in the model's mapping, on its one thread. So the
workers do not ask page by page: each touches its pages through the
read-ahead's own mapping in one numpy gather (a page not resident is read
there, one page a fault), then through the model's mapping
(``attach_table_readahead`` passes its bytes), which leaves the gather no
fault to take. ``GMLX_TABLE_READAHEAD_COUNT=1`` (``count_cold`` on a
read-ahead) runs the page by page pass instead, which counts the pages
it read and leaves the model's mapping alone.

It reads the prompts a prompt batch keeps whole: in its cache metadata
on a server with a prompt cache, and as it was built from them on one
without.
``GMLX_TABLE_READAHEAD=0`` turns it off and
``GMLX_TABLE_READAHEAD_WORKERS`` sets the reader count (16). A read-ahead
that a held table's drop builds (``table_hold``) reads on 2 of them while
a model load runs (``table_hold.loading``), and on all of them once no
load runs. The model's streaming owner holds it
(``installs.STREAM_ATTRS``), so a release closes it with the other
helpers.

A prompt reads rows no earlier prompt read, so a table that is not in
the page cache slows every new prompt until it is. When the experts stay
in memory, the first prefill chunk also starts one thread that reads the
whole table into the page cache, in file order (``warm``). It stops at
the first block that would take free memory under the governor's kernel
floor (4 GiB at least), so it never makes the kernel compress another app
for it; the rows it did not reach are read ahead as before.
``GMLX_TABLE_WARM=0`` turns it off.

A table read from its file without the page cache (``table_pread``) is
read ahead by rows instead: a prefill loop names the tokens of its next
chunk (``plan_rows_ahead``), and the model starts their reads behind the
chunk in hand and holds the rows (``table_rows_ahead``). The same switch
turns it off.
"""
from __future__ import annotations

import ctypes
import logging
import os
import queue
import threading
import time
import weakref

import numpy as np

from gmlx.envflags import env_bool, env_int

_log = logging.getLogger(__name__)

# On the streaming owner and on the table module it reads for.
_ATTR = "_kq_table_readahead"
_UPTO = "_gmlx_table_readahead_upto"
_PROT_READ = 0x1
_MAP_SHARED = 0x0001
_MADV_RANDOM = 1
# Pages a worker touches between two looks at the close flag.
_TOUCH_STEP = 1024


# One read of the warm, and the least free memory it leaves: the
# governor's floor can be read as 0.
_WARM_BLOCK = 8 << 20
_WARM_FLOOR = 4 << 30
# Pages per mincore span (16384 * 16 KiB = 256 MiB) and minimum sampling period.
_RESIDENT_SPAN_PAGES = 16384
_SAMPLE_PERIOD_S = 10.0
_SAMPLE_LOCK = threading.RLock()
_LIVE: weakref.WeakSet["TableReadAhead"] = weakref.WeakSet()
_LIVE_GEN = 0
_SAMPLE: dict = {"bytes": None, "at": None, "busy": False}


def readahead_enabled() -> bool:
    return env_bool("GMLX_TABLE_READAHEAD", True)


def _free_bytes() -> int | None:
    """Free memory now, file cache not counted."""
    try:
        from gmlx.memory.kernel import _sysctl_count

        n = _sysctl_count("vm.page_free_count")
    except Exception:
        return None
    return None if n is None else int(n) * os.sysconf("SC_PAGE_SIZE")


def _warm_floor() -> int:
    try:
        from .budget import kernel_floor_bytes

        return max(_WARM_FLOOR, int(kernel_floor_bytes()))
    except Exception:
        return _WARM_FLOOR


def _workers() -> int:
    return max(1, env_int("GMLX_TABLE_READAHEAD_WORKERS", 16))


# The readers of a read-ahead a drop built while a model load runs.
_LOAD_READERS = 2


class TableReadAhead:
    """Reads the pages of one table's rows into the page cache.

    ``hasher`` maps ``[B, context_len + T]`` token ids, history first, to
    their ``[B, T, heads]`` rows (``PLEHostHash``). ``submit`` takes spans
    ``(tokens, start, end)``: the rows of ``tokens[start:end]``, with the
    tokens before ``start`` as their history. One coordinator thread
    hashes each submission and maps its rows to pages; the workers touch
    them, page ``k`` of a submission on worker ``k % workers``.
    ``table_bytes`` is the table as the model maps it, a uint8 array
    whose first byte is the file's byte ``offset``: the workers touch
    their pages through it too. ``for_drop``: a held table's drop built
    it, and it reads on fewer workers while a model load runs
    (``readers``).
    """

    def __init__(self, path: str, offset: int, rows: int, row_bytes: int,
                 hasher, workers: int | None = None, table_bytes=None,
                 for_drop: bool = False):
        from .feeder_common import DaemonPool

        self.path = path
        self.offset = int(offset)
        self.rows = int(rows)
        self.row_bytes = int(row_bytes)
        self.hasher = hasher
        self.page = os.sysconf("SC_PAGE_SIZE")
        # An own handle: argtypes set here stay off the shared one.
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_int64]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.c_void_p]
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.c_int]
        self._libc = libc
        fd = os.open(path, os.O_RDONLY)
        size = os.fstat(fd).st_size
        addr = libc.mmap(None, size, _PROT_READ, _MAP_SHARED, fd, 0)
        if not addr or addr == ctypes.c_void_p(-1).value:
            os.close(fd)
            raise OSError(ctypes.get_errno(), f"mmap of {path} failed")
        self._fd, self._size, self._addr = fd, size, addr
        # A fault on this mapping reads its own page and no neighbors.
        libc.madvise(addr, size, _MADV_RANDOM)
        self._bytes = np.ctypeslib.as_array(
            (ctypes.c_ubyte * size).from_address(addr))
        self._table_bytes = table_bytes
        self.count_cold = env_bool("GMLX_TABLE_READAHEAD_COUNT", False)
        # Workers inside a touch; close unmaps only once there are none.
        self._touching = 0
        self.workers = int(workers or _workers())
        self.for_drop = bool(for_drop)
        self._pool = DaemonPool(self.workers, name="gmlx-table-ahead")
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._closed = False
        # Held across a submit's queueing, the hand-off to the pool and
        # close's shutdown of it, so no job is queued behind the stop and
        # no read is handed to a pool that is shut down.
        self._lock = threading.Lock()
        self._map_lock = threading.Lock()
        self._idle = threading.Condition()
        self._pending = 0
        self.stats = {"submits": 0, "tokens": 0, "pages": 0, "cold": 0,
                      "seconds": 0.0}
        # Set by the attach when the experts stay in memory: the first
        # prefill chunk then starts the warm.
        self.warm_ok = False
        self._warm_thread = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="gmlx-table-ahead-hash")
        self._thread.start()
        with _SAMPLE_LOCK:
            global _LIVE_GEN
            _LIVE.add(self)
            _LIVE_GEN += 1

    def submit(self, spans) -> None:
        """Queue ``spans``, each ``(tokens, start, end)``. Returns at
        once."""
        if not spans:
            return
        with self._lock:
            # Under close's lock, so a job queued is ahead of its stop.
            if self._closed:
                return
            with self._idle:
                self._pending += 1
            self._jobs.put(list(spans))

    def readers(self) -> int:
        """The workers a submission's pages are split over now: all of
        them, or for a read-ahead a drop built, ``_LOAD_READERS`` while a
        model load runs (``table_hold.loading``)."""
        if self.for_drop:
            from .table_hold import load_running

            if load_running():
                return min(self.workers, _LOAD_READERS)
        return self.workers

    def wait(self, timeout: float | None = None) -> bool:
        """Block until every submission so far is read. False on timeout."""
        with self._idle:
            return self._idle.wait_for(lambda: self._pending == 0, timeout)

    def pages_of(self, rows: np.ndarray) -> np.ndarray:
        """File pages ``rows`` read, unique, in first-read order."""
        start = (self.offset
                 + rows.reshape(-1).astype(np.int64) * self.row_bytes)
        both = np.stack([start // self.page,
                         (start + self.row_bytes - 1) // self.page],
                        axis=1).reshape(-1)
        _, first = np.unique(both, return_index=True)
        return both[np.sort(first)]

    def _rows_of(self, spans) -> np.ndarray:
        h = self.hasher
        ctx, eos = h.context_len, h.eos_token_id
        out = []
        for tokens, start, end in spans:
            lo = start - ctx
            if lo >= 0:
                hist = np.asarray(tokens[lo:end], dtype=np.int64)
            else:
                hist = np.concatenate(
                    [np.full(-lo, eos, np.int64),
                     np.asarray(tokens[:end], dtype=np.int64)])
            rows = h(hist[None])[0]
            out.append(rows[(rows >= 0) & (rows < self.rows)])
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def _run(self) -> None:
        while True:
            spans = self._jobs.get()
            if spans is None:
                return
            t0 = time.perf_counter()
            try:
                if self._closed:
                    continue    # dropped; finally still counts it done
                pages = self.pages_of(self._rows_of(spans))
                n = len(pages)
                w = self.readers()
                with self._lock:
                    # A closed read-ahead drops the job: its pool is shut
                    # down, and work handed to it would never run.
                    if self._closed:
                        continue
                    futs = [self._pool.submit(self._read, pages[k::w])
                            for k in range(min(w, n))]
                cold = 0
                for f in futs:
                    try:
                        cold += f.result()
                    except Exception:
                        _log.debug("table read-ahead read failed",
                                   exc_info=True)
                self.stats["submits"] += 1
                self.stats["tokens"] += sum(e - s for _, s, e in spans)
                self.stats["pages"] += n
                self.stats["cold"] += cold
                self.stats["seconds"] += time.perf_counter() - t0
            except Exception:
                _log.debug("table read-ahead failed", exc_info=True)
            finally:
                with self._idle:
                    self._pending -= 1
                    self._idle.notify_all()

    def _resident(self, off: int, vec) -> bool:
        return (self._libc.mincore(self._addr + off, self.page,
                                   ctypes.byref(vec)) == 0
                and bool(vec.value & 1))

    def _pread(self, off: int, buf) -> None:
        os.preadv(self._fd, [buf], off)

    def _read(self, pages) -> int:
        """Bring ``pages`` into the page cache and into the model's
        mapping. Returns how many were cold when counting them."""
        if self.count_cold:
            return self._read_counted(pages)
        with self._idle:
            if self._closed:
                return 0
            self._touching += 1
        try:
            offs = np.asarray(pages, dtype=np.int64) * self.page
            table = self._table_bytes
            for i in range(0, len(offs), _TOUCH_STEP):
                if self._closed:
                    break
                part = offs[i:i + _TOUCH_STEP]
                np.take(self._bytes, part)
                if table is not None:
                    np.take(table, np.clip(part - self.offset, 0,
                                           table.size - 1))
        finally:
            with self._idle:
                self._touching -= 1
                self._idle.notify_all()
        return 0

    def _read_counted(self, pages) -> int:
        vec = ctypes.c_ubyte()
        buf = bytearray(self.page)
        cold = 0
        try:
            for p in pages:
                if self._closed:
                    break
                off = int(p) * self.page
                if self._resident(off, vec):
                    continue
                self._pread(off, buf)
                cold += 1
        except OSError:
            pass
        return cold

    def warm(self) -> bool:
        """Start the read of the whole table into the page cache, once.
        Returns whether this call started it."""
        if (not self.warm_ok or self._warm_thread is not None
                or not env_bool("GMLX_TABLE_WARM", True)):
            return False
        with self._lock:
            if self._closed or self._warm_thread is not None:
                return False
            self._warm_thread = threading.Thread(
                target=self._warm_run, daemon=True, name="gmlx-table-warm")
            self._warm_thread.start()
        return True

    def _block_resident(self, off: int, n: int, vec) -> bool:
        """Whether every page of the ``n`` bytes at page-aligned ``off``
        is in the page cache."""
        return (self._libc.mincore(self._addr + off, n, vec) == 0
                and all(b & 1 for b in vec[:-(-n // self.page)]))

    def _warm_run(self) -> None:
        """Read the table in file order, a block at a time, skipping the
        blocks that are in the page cache. Ends at the table's end, at a
        close, or at the first block that would take free memory under
        the floor."""
        with self._idle:
            if self._closed:
                return
            self._touching += 1
        t0 = time.perf_counter()
        lo = self.offset // self.page * self.page
        end = self.offset + self.rows * self.row_bytes
        read, why = 0, "done"
        try:
            floor = _warm_floor()
            buf = bytearray(_WARM_BLOCK)
            vec = (ctypes.c_ubyte * (_WARM_BLOCK // self.page + 1))()
            off = lo
            while off < end:
                if self._closed:
                    why = "closed"
                    break
                n = min(_WARM_BLOCK, end - off)
                if self._block_resident(off, n, vec):
                    off += n
                    continue
                free = _free_bytes()
                if free is None:
                    why = "free memory not readable"
                    break
                if free < n + floor:
                    why = "free memory at the floor"
                    break
                got = os.preadv(self._fd, [memoryview(buf)[:n]], off)
                if got <= 0:
                    why = "short read"
                    break
                read += got
                off += got
        except OSError as exc:
            why = str(exc)
        finally:
            self.stats["warm_bytes"] = read
            self.stats["warm_seconds"] = time.perf_counter() - t0
            self.stats["warm_end"] = why
            with self._idle:
                self._touching -= 1
                self._idle.notify_all()
        _log.info("table warm of %s: read %.1f of %.1f GiB in %.1f s (%s)",
                  os.path.basename(self.path), read / 2**30,
                  (end - lo) / 2**30, self.stats["warm_seconds"], why)

    def resident_bytes(self) -> int | None:
        """Bytes of the table resident in the OS file cache via chunked mincore."""
        lo = self.offset // self.page * self.page
        hi = min(self._size, self.offset + self.rows * self.row_bytes)
        span = _RESIDENT_SPAN_PAGES * self.page
        pages = 0
        for off in range(lo, hi, span):
            n = min(span, hi - off)
            vec = (ctypes.c_ubyte * -(-n // self.page))()
            with self._map_lock:
                if self._closed:
                    return None
                if self._libc.mincore(self._addr + off, n, vec) != 0:
                    return None
            pages += int((np.frombuffer(vec, dtype=np.uint8) & 1).sum())
        return pages * self.page

    def close(self) -> None:
        """Stop the threads, unmap, close. Idempotent. The coordinator
        drops what is still queued and exits. A worker inside a touch
        reads the mapping itself, so close waits for those (each looks at
        the flag every ``_TOUCH_STEP`` pages) and leaves the file mapped
        if one does not come back. A counting worker still on a page may
        call ``mincore`` on the unmapped range or ``pread`` a closed
        descriptor, or one reused since, both reads whose errors it
        catches."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pool.shutdown(wait=False, cancel_futures=True)
        self._jobs.put(None)
        self._thread.join(timeout=1.0)
        with self._idle:
            clear = self._idle.wait_for(lambda: self._touching == 0, 5.0)
        self._table_bytes = None
        with _SAMPLE_LOCK:
            global _LIVE_GEN
            _LIVE.discard(self)
            _LIVE_GEN += 1
            if not _LIVE:
                _SAMPLE.update(bytes=None, at=None)
        if not clear:
            _log.warning("table read-ahead: a reader is still on %s; its "
                         "mapping stays", os.path.basename(self.path))
            return
        self._bytes = None
        with self._map_lock:
            self._libc.munmap(self._addr, self._size)
        os.close(self._fd)


def _sample_resident() -> None:
    """Take one residency sample of every open read-ahead's table."""
    total: int | None = None
    gen: int | None = None
    try:
        with _SAMPLE_LOCK:
            gen = _LIVE_GEN
            live = list(_LIVE)
        for ra in live:
            n = ra.resident_bytes()
            if n is not None:
                total = n if total is None else total + n
    except Exception:
        _log.debug("table residency sample failed", exc_info=True)
    finally:
        with _SAMPLE_LOCK:
            if _LIVE and gen == _LIVE_GEN:
                _SAMPLE.update(bytes=total, at=time.monotonic(), busy=False)
            else:
                _SAMPLE.update(bytes=None, at=None, busy=False)


def table_cache_bytes() -> int | None:
    """Last sampled file-cache residency of streamed lookup tables.

    Starts a one-shot background thread at most once per _SAMPLE_PERIOD_S
    so /v1/metrics never blocks on mincore. None with no live table read-ahead
    or until the first sample completes.
    """
    with _SAMPLE_LOCK:
        if not _LIVE:
            _SAMPLE.update(bytes=None, at=None)
            return None
        at = _SAMPLE["at"]
        due = not _SAMPLE["busy"] and (
            at is None or time.monotonic() - at >= _SAMPLE_PERIOD_S
        )
        if due:
            _SAMPLE["busy"] = True
        last = _SAMPLE["bytes"]
    if due:
        try:
            threading.Thread(
                target=_sample_resident,
                daemon=True,
                name="gmlx-table-resident",
            ).start()
        except Exception:
            with _SAMPLE_LOCK:
                _SAMPLE["busy"] = False
    return last


def readahead_of(model):
    """The read-ahead attached to ``model`` or a module along its wrapper
    chain (``installs.wrapper_chain``), or None."""
    from .installs import wrapper_chain

    for m in wrapper_chain(model):
        ra = getattr(m, _ATTR, None)
        if ra is not None:
            return ra
    return None


def plan_spans(batch, n: int) -> list:
    """What a prompt batch reads from the chunk of ``n`` columns it is
    about to run, as submissions for ``submit``: the chunk's own tokens
    first, then two steps past it. Each row whose prompt its cache
    metadata holds plans from its next token, or from where its last plan
    ended. A batch with no metadata that starts from no cache (a server
    with the prompt cache off) plans from the prompts it was built with.
    A row's next token is its prompt length less the real columns still to
    run: the last ones of a left-padded row, the rest of its suffix on a
    right-padded one. A prefix the prompt cache restored is never read."""
    meta = getattr(batch, "_apc_meta", None) or ()
    if not meta:
        meta = getattr(batch, "_cold_prompt_ids", None) or ()
    if not meta:
        return []
    embeds = getattr(batch, "_inputs_embeds", None)
    ids = embeds if embeds is not None else batch._input_ids
    left = int(ids.shape[1])
    done = int(batch._processed_prompt_columns)
    step = max(int(n), int(getattr(batch, "prefill_step_size", 0) or 0))
    right = getattr(batch, "_right_pad_per_row", None) is not None
    suffix = list(getattr(batch, "_suffix_lens", None) or ())
    upto = batch.__dict__.setdefault(_UPTO, {})
    now, ahead = [], []
    for i, m in enumerate(meta):
        full = m.get("full_input_ids") if isinstance(m, dict) else m
        if full is None or i >= len(suffix):
            continue
        s = int(suffix[i])
        rest = max(0, s - done) if right else min(left, s)
        nxt = len(full) - rest
        start = max(upto.get(i, nxt), nxt)
        mid = min(len(full), nxt + int(n))
        end = min(len(full), mid + 2 * step)
        if mid > start:
            now.append((full, start, mid))
        if end > max(start, mid):
            ahead.append((full, max(start, mid), end))
        upto[i] = max(start, end)
    return [spans for spans in (now, ahead) if spans]


def plan_rows_ahead(model, ids, n: int, step: int | None = None, *,
                    keep: int = 1) -> None:
    """Name the prefill chunk after the one about to run to a model that
    holds table rows ahead (``table_rows_ahead`` on a module along its
    wrapper chain). ``ids`` [B, W] are the token ids still to run, the
    chunk of ``n`` columns first; the last ``keep`` columns are no prefill
    chunk's (the token a generate loop keeps for its first step). The
    model's next call starts the reads of up to ``step`` tokens past its
    own. Every prefill loop calls this before a chunk's forward. Nothing
    when no module takes a plan, and a plan that fails is dropped: the
    chunk then reads its own rows."""
    if ids is None or not readahead_enabled():
        return
    from .installs import wrapper_chain

    try:
        if len(ids.shape) != 2:
            return
        rest = int(ids.shape[1]) - int(n) - int(keep)
        if rest < 1:
            return
        for m in wrapper_chain(model):
            plan = getattr(m, "table_rows_ahead", None)
            if callable(plan):
                take = min(rest, max(int(n), int(step or 0)))
                plan(ids[:, n:n + take], int(n))
                return
    except Exception:
        _log.debug("table row plan failed", exc_info=True)


def read_ahead(batch, n: int) -> None:
    """Queue what a prompt batch reads in the chunk of ``n`` columns it is
    about to run, and in the two steps after it, on its model's read-ahead.
    Called just before the chunk's forward, whose table gather reads the
    chunk's rows. Nothing when the model has none."""
    model = getattr(batch, "model", None)
    plan_rows_ahead(model, getattr(batch, "_input_ids", None), n,
                    getattr(batch, "prefill_step_size", None))
    ra = readahead_of(model)
    if ra is None:
        return
    try:
        for spans in plan_spans(batch, n):
            ra.submit(spans)
        warm = getattr(ra, "warm", None)
        if warm is not None:
            warm()
    except Exception:
        _log.debug("table read-ahead plan failed", exc_info=True)


def _mapped_bytes(mod, src, weight=None):
    """The table of ``mod`` as the model maps it, or ``weight`` when
    given, a flat uint8 view, or None when it is not the file's bytes one
    to one."""
    try:
        if weight is None and "weight" in mod:
            weight = mod["weight"]
        if weight is None or weight.nbytes != src.rows * src.row_bytes:
            return None
        view = np.asarray(weight)
        if view.flags.owndata or view.base is None:
            return None     # a copy, not the mapping
        return view.reshape(-1).view(np.uint8)
    except Exception:
        _log.debug("table read-ahead: no view of the mapped table",
                   exc_info=True)
        return None


def table_readahead_ahead(host, mod, gguf_path: str | None, weight,
                          sources: dict):
    """The read-ahead ``attach_table_readahead`` would attach to ``mod``,
    a table of ``host`` that a drop maps again as ``weight``, made now,
    off the worker that steps the model, or None when it would attach
    none. The drop hands it to the attach (``ready``)."""
    if not readahead_enabled() or not gguf_path:
        return None
    from .table_stream import STREAMABLE_TABLES, streamable_tables_for

    hashes = getattr(host, "table_row_hashes", None)
    spec = STREAMABLE_TABLES.get(getattr(host, "model_type", None))
    if not callable(hashes) or spec is None:
        return None
    tier = next((t for t, m in streamable_tables_for(host) if m is mod),
                None)
    hasher = None if tier is None else hashes().get(tier.param_path)
    src = None if tier is None else sources.get(tier.gguf_name)
    if hasher is None or src is None:
        return None
    return TableReadAhead(src.path, src.offset, src.rows, src.row_bytes,
                          hasher, table_bytes=_mapped_bytes(mod, src, weight),
                          for_drop=True)


def attach_table_readahead(model, gguf_path: str | None, *,
                           warm: bool = False,
                           sources: dict | None = None,
                           ready: dict | None = None,
                           for_drop: bool = False) -> bool:
    """Attach a read-ahead to the streamed table of ``model`` its load
    mapped untracked, whose model hashes its rows on the host
    (``table_row_hashes``), and hang it on ``model``, the streaming
    owner. ``warm`` lets its first prefill chunk start the read of the
    whole table (a load that keeps its experts in memory). ``sources``
    (``table_pread._table_sources``) spares the header read. ``ready``:
    by ``id`` of a table, its read-ahead made already
    (``table_readahead_ahead``); the attach takes it out. ``for_drop``:
    a held table's drop attaches it (``TableReadAhead``). Returns whether
    it attached one. Idempotent."""
    if (not readahead_enabled() or not gguf_path
            or getattr(model, _ATTR, None) is not None):
        return False
    from gmlx.load import loadlog
    from gmlx.load.preflight import find_split_shards

    from .table_pread import _table_sources
    from .table_stream import (STREAMABLE_TABLES, _table_hosts,
                               streamable_tables_for)

    for host in _table_hosts(model):
        hashes = getattr(host, "table_row_hashes", None)
        spec = STREAMABLE_TABLES.get(getattr(host, "model_type", None))
        if not callable(hashes) or spec is None:
            continue
        tables = [(tier, mod) for tier, mod in streamable_tables_for(host)
                  if getattr(mod, "_kq_table_untracked", False)
                  and getattr(mod, "_kq_table_streamed", False)]
        if not tables:
            continue
        hashers = hashes()
        if sources is None:
            shards = find_split_shards(gguf_path) or [gguf_path]
            sources, _ = _table_sources(shards, spec.arch, None)
        for tier, mod in tables:
            hasher = hashers.get(tier.param_path)
            src = sources.get(tier.gguf_name)
            if hasher is None or src is None:
                continue
            try:
                ra = None if ready is None else ready.pop(id(mod), None)
                if ra is None:
                    ra = TableReadAhead(src.path, src.offset, src.rows,
                                        src.row_bytes, hasher,
                                        table_bytes=_mapped_bytes(mod, src),
                                        for_drop=for_drop)
            except OSError as exc:
                loadlog.warn(f"[stream] {spec.label} not read ahead: {exc}")
                return False
            ra.warm_ok = bool(warm)
            weakref.finalize(mod, ra.close)
            object.__setattr__(mod, _ATTR, ra)
            object.__setattr__(model, _ATTR, ra)
            loadlog.info(f"[stream] {spec.label} read ahead of each "
                         f"prefill chunk ({ra.workers} readers)")
            return True
    return False
