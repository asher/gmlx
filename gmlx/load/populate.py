"""Background page-cache populate for in-budget GGUF loads.

On a cold cache the first prefill demand-faults the weight mmap in fault
order, interleaved with GPU work; streaming the file in with sequential
preads instead lets the rest of load and the first request proceed against
a warming cache. This module is a dependency leaf (no mlx import at module
scope) so the kickoff can run before the heavy loader import wall.

Measured shape of the problem (29 GB A3B, M3 Max, cold cache):
- the stream takes ~4.1 s at 7 GB/s; any foreground work needing disk
  meanwhile (the CLI's import wall, thousands of small reads) is starved
  at the device (1.1 s -> 5.2 s measured; not GIL, not queue depth), so a
  fresh CLI cold run is bandwidth-serialized around ~9 s no matter how
  the phases are ordered - populate is not started before the loader
  imports (measured wash-to-harmful).
- in a warm process (the served case: imports paid, model cold), starting
  the stream at preflight and *waiting* for it before prefill beats racing
  prefill's scattered wiring faults against it by ~12% (7.8 vs 8.9 s to
  first token): the race collapses SSD throughput for both. Readers hand
  out chunks from one file-order frontier, and GGUF tensor order ~=
  forward-pass order, so the wait releases once the un-read tail is small
  enough to finish streaming under prefill's compute.

Models over the wired budget stream their experts from disk and must never
be populated: reading the whole file evicts its own head and fights the
decode arena for RAM. ``maybe_populate_for_load`` applies the same
0.9x-working-set rule the loader's residency warm uses, on file bytes
(>= param bytes, so strictly more conservative).

``GMLX_RESIDENCY_WARM=0`` disables populate along with the GPU touch;
``GMLX_POPULATE_EARLY=0`` restores the old phase-7 kickoff point;
``GMLX_POPULATE_WAIT=0`` restores the prefill/stream race; a chunked
resident wire still waits (``finish_all``).
"""

from __future__ import annotations

import os
import threading
import time

from gmlx.envflags import env_bool, env_float

_POPULATE_CHUNK = 32 << 20
_POPULATE_WORKERS = 8
_POPULATE_SKIP_RESIDENT = 0.95
# Kept tensors closer than this read as one run: the gap is alignment
# padding or a small tensor between them.
_KEEP_GAP = 64 << 10


class _Stream:
    """One populate of a file: a shared file-order chunk frontier that
    steps over the ``skip`` byte ranges (sorted, absolute, disjoint) and
    reads the rest, ``wants``. Each listener ``(fn, ranges)`` is called
    with the bytes of every run a reader reads, or with those of the run
    inside ``ranges`` when it names some."""

    def __init__(self, path: str, size: int,
                 skip: list[tuple[int, int]] | None = None, listeners=()):
        self.path = path
        self.size = size
        self.skip = skip or []
        self.want = size - sum(min(b, size) - min(a, size) for a, b in self.skip)
        self.wants = _complement(_merge(self.skip), size)
        self.next = 0        # first unclaimed byte (frontier)
        self.done = 0        # bytes actually read
        self.threads: list[threading.Thread] = []
        self.listeners: list = list(listeners)
        self._active = 0     # reader threads still running
        self._eof = False

    def live(self) -> bool:
        return (not self._eof and self._active > 0
                and any(t.is_alive() for t in self.threads))

    def covers(self, wants) -> bool:
        """Whether the stream reads every byte of ``wants``."""
        return all(any(a <= x and y <= b for a, b in self.wants) for x, y in wants)

    def listen(self, fn, wants) -> None:
        """Count ``fn`` in once, with the bytes of ``wants`` the stream
        reads. Call under ``_lock``."""
        if not any(f == fn for f, _ in self.listeners):
            self.listeners.append((fn, None if wants == self.wants else list(wants)))

    def claim(self) -> tuple[int, int] | None:
        """The next run to read, ``(offset, length)``, or None at the end.
        Call under ``_lock``."""
        off = self.next
        moved = True
        while moved:
            moved = False
            for a, b in self.skip:
                if a <= off < b:
                    off, moved = b, True
        if off >= self.size:
            self.next = off
            return None
        end = min(off + _POPULATE_CHUNK, self.size)
        for a, _ in self.skip:
            if off < a < end:
                end = a
        self.next = end
        return off, end - off


# By real path and the byte ranges the stream reads.
_streams: dict[tuple, _Stream] = {}
_lock = threading.Lock()


def _streams_of(path: str) -> list[_Stream]:
    """The streams of ``path``'s file, live or finished. Call under
    ``_lock``."""
    key = os.path.realpath(path)
    return [st for (p, _), st in _streams.items() if p == key]


def _overlap(lo: int, hi: int, ranges) -> int:
    """The bytes of ``[lo, hi)`` inside ``ranges``."""
    return sum(max(0, min(hi, b) - max(lo, a)) for a, b in ranges)


def resident_fraction(path: str, samples: int = 512,
                      ranges: list[tuple[int, int]] | None = None) -> float | None:
    """Sampled page-cache residency of a file via mincore (macOS reports
    UBC residency for an untouched PROT_READ mapping). None on any failure.
    Costs ~1 ms: one mmap + `samples` strided mincore calls, no page touches.
    With ``ranges`` (absolute byte ranges), only their pages are sampled.
    """
    import ctypes
    import ctypes.util
    import mmap as _mmap

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int64,
        ]
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return None
        pg = _mmap.PAGESIZE
        npages = (size + pg - 1) // pg
        prot_read, map_shared = 1, 1
        addr = libc.mmap(None, size, prot_read, map_shared, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            return None
        try:
            if ranges is None:
                spans = [(0, npages)]
            else:
                spans = [(a // pg, min(npages, (b + pg - 1) // pg)) for a, b in ranges]
            count = sum(max(0, y - x) for x, y in spans)
            if count == 0:
                return None
            step = max(1, count // samples)
            vec = ctypes.create_string_buffer(1)
            hit = tot = 0
            due = 0                     # pages into the next span before a sample
            for x, y in spans:
                p = x + due
                while p < y:
                    if libc.mincore(
                        ctypes.c_void_p(addr + p * pg), ctypes.c_size_t(pg), vec
                    ) != 0:
                        return None
                    hit += vec.raw[0] & 1
                    tot += 1
                    p += step
                due = max(0, p - y)
            return hit / tot
        finally:
            libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    except Exception:
        return None
    finally:
        os.close(fd)


def _reader(st: _Stream) -> None:
    fd = None
    try:
        fd = os.open(st.path, os.O_RDONLY)
        buf = bytearray(_POPULATE_CHUNK)
        mv = memoryview(buf)
        while True:
            with _lock:
                run = st.claim()
                if run is None:
                    st._eof = True
            if run is None:
                return
            off, n = run
            r = os.preadv(fd, [mv[:n]], off)
            if r <= 0:
                return
            with _lock:
                st.done += r
                listeners = list(st.listeners)
            for fn, ranges in listeners:
                n = r if ranges is None else _overlap(off, off + r, ranges)
                if n <= 0:
                    continue
                try:
                    fn(n)
                except Exception:  # noqa: S110 - a listener never stops the read
                    pass
    except OSError:
        pass
    finally:
        if fd is not None:
            os.close(fd)
        with _lock:
            st._active = max(0, st._active - 1)
            if st._active == 0:
                # Drop listener closures and finished Thread objects once all
                # readers exit so completed streams do not pin caller state.
                st._eof = True
                st.listeners.clear()
                st.threads.clear()


def start_populate(paths: list[str], log=print, *, keep=None,
                   on_read=None) -> None:
    """Stream GGUF shard(s) into the page cache on daemon reader threads.

    Readers claim 32 MB runs off one file-order frontier per shard, so
    coverage always grows front-to-back (~forward-pass order). A kick
    joins a live stream of the file that reads all it wants (the phase-7
    residency-warm re-kick joins the preflight kick's stream, and a load
    of some tensors joins a stream of the whole file), and starts its own
    otherwise; a finished one is retriable, so a
    later load in the same process re-streams a file whose pages were
    evicted in between (served: TTL unload, neighbor loads evict, then a
    re-request). Already-resident shards are skipped (a warm re-read is a
    pointless pass of buffer copies; this also covers a just-finished
    stream). The byte ranges of tables the load streams are never read
    (``_streamed_tables``). Guaranteed reads, unlike F_RDADVISE; daemon
    threads own the fds. Registry insert and thread start share one lock
    hold so a concurrent kick or wait never sees a stream without live
    readers.

    ``keep(name)``, when given, limits the read to the tensors it selects
    (a segment of a split model reads its own layers), and the residency
    test samples only their pages. ``on_read(nbytes)`` is called from the
    readers with the bytes they read of what this kick wants, also when
    it joins a live stream.
    """
    started = 0
    skipped = 0
    tables = _streamed_tables(paths, keep=keep)
    for key, ranges in _stored_stacks(paths).items():
        tables[key] = sorted(tables.get(key, []) + ranges)
    kept = None
    if keep is not None:
        kept = kept_ranges(paths, keep)
        if kept is None:
            return
    listeners = () if on_read is None else (on_read,)
    with _lock:
        for path in paths:
            key = os.path.realpath(path)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            skip = list(tables.get(key, []))
            ranges = None
            if kept is not None:
                ranges = kept.get(key, [])
                skip += _complement(ranges, size)
            skip = _merge(skip)
            wants = _complement(skip, size)
            live = next((st for st in _streams_of(path)
                         if st.live() and st.covers(wants)), None)
            if live is not None:
                for fn in listeners:
                    live.listen(fn, wants)
                continue
            st = _Stream(path, size, skip)
            for fn in listeners:
                st.listen(fn, wants)
            if st.want <= 0:
                skipped += st.size
                continue
            resident = (resident_fraction(path) if ranges is None
                        else resident_fraction(path, ranges=wants))
            if (resident or 0.0) >= _POPULATE_SKIP_RESIDENT:
                continue
            skipped += st.size - st.want
            candidates = [
                threading.Thread(target=_reader, args=(st,),
                                 name="gmlx-populate", daemon=True)
                for _ in range(_POPULATE_WORKERS)
            ]
            st.threads = []
            st._active = 0
            # Prune dead stream entries if the registry grows large.
            if len(_streams) >= 64:
                for sk in [k for k, v in _streams.items() if not v.live()]:
                    del _streams[sk]
            skey = (key, tuple(st.wants))
            _streams[skey] = st
            for t in candidates:
                st._active += 1
                st.threads.append(t)
                try:
                    t.start()
                except BaseException:
                    st._active = max(0, st._active - 1)
                    st.threads.pop()
                    if st._active == 0:
                        st._eof = True
                        st.listeners.clear()
                        if _streams.get(skey) is st:
                            del _streams[skey]
                    raise
            started += 1
    if started:
        what = ("the tensors this load does not read" if kept is not None
                else "streamed tables")
        left = (f"; {skipped / 1e9:.1f} GB of {what} left out"
                if skipped else "")
        log(f"[load_weights] page-cache populate started ({started} file(s), "
            f"{_POPULATE_WORKERS} readers{left})")


def kept_ranges(paths: list[str], keep) -> dict[str, list[tuple[int, int]]] | None:
    """The absolute byte ranges, by real path, of the tensors of ``paths``
    that ``keep(name)`` selects, from the headers alone. Tensors closer
    than ``_KEEP_GAP`` share a range. None when a header cannot be read."""
    try:
        from gmlx.load.headerscan import scan_gguf

        out: dict[str, list[tuple[int, int]]] = {}
        for path in paths:
            h = scan_gguf(path, array_limit=0)
            runs = [(h.data_offset + t.offset, h.data_offset + t.offset + t.nbytes)
                    for t in h.tensors if keep(t.name)]
            out[os.path.realpath(path)] = _merge(runs, gap=_KEEP_GAP)
        return out
    except Exception:
        return None


def _merge(ranges, gap: int = 0) -> list[tuple[int, int]]:
    """``ranges`` sorted and joined where they overlap or lie within
    ``gap`` bytes of each other."""
    out: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _complement(ranges, size: int) -> list[tuple[int, int]]:
    """The byte ranges of ``[0, size)`` outside the sorted, disjoint
    ``ranges``."""
    out, at = [], 0
    for a, b in ranges:
        if a > at:
            out.append((at, min(a, size)))
        at = max(at, b)
    if at < size:
        out.append((at, size))
    return [(a, b) for a, b in out if b > a]


def _streamed_tables(paths: list[str], keep=None) -> dict[str, list[tuple[int, int]]]:
    """The streamed tables' byte ranges in ``paths``, by real path
    (``table_stream.streamed_table_ranges`` at the budget this module's
    gate uses). Empty when the headers cannot be read: the populate is
    a speedup, so it then reads whole files as before."""
    try:
        from gmlx.device import stream_budget_bytes
        from gmlx.stream.table_stream import streamed_table_ranges

        budget = stream_budget_bytes()
        if budget is None:
            return {}
        ranges = (streamed_table_ranges(list(paths), budget) if keep is None
                  else streamed_table_ranges(list(paths), budget, keep=keep))
    except Exception:
        return {}
    return {os.path.realpath(p): r for p, r in ranges.items()}


def _stored_stacks(paths: list[str]) -> dict[str, list[tuple[int, int]]]:
    """The byte ranges of the expert stacks a full expert store reads from
    the file past the page cache (``expert_store.stored_file_ranges``);
    empty with the lever off."""
    try:
        from .expert_store import stored_file_ranges

        return stored_file_ranges(list(paths))
    except Exception:
        return {}


def wait_for(paths: list[str], log=print) -> None:
    """Block until in-flight populates of ``paths`` are nearly done.

    The first prefill's GPU-wiring faults are scattered reads; racing them
    against the stream collapses SSD throughput for both (measured: cold
    TTFT lands at the fully-sequential floor, as if there were no overlap).
    The file must be read once either way, so waiting is never slower. The
    release happens when the un-read tail drops below a fraction of the
    file (default 0.25): coverage grows in file order = forward order, so
    prefill starting at layer 0 trails the frontier and the tail finishes
    streaming under prefill's compute. No-op when nothing is in flight
    (warm loads, streaming models). GMLX_POPULATE_WAIT=0 disables,
    GMLX_POPULATE_WAIT_TAIL overrides the release fraction (0 = wait
    for every byte).
    """
    if not env_bool("GMLX_POPULATE_WAIT", True):
        return
    with _lock:
        pending = [st for p in paths for st in _streams_of(p)]
    _wait(pending, env_float("GMLX_POPULATE_WAIT_TAIL", 0.25), log)


def finish_all(log=print) -> None:
    """Block until every in-flight populate has read its whole file. A
    chunked resident wire runs this first: the readers fill the page cache
    the wire's guard reads, and the wire reads the same pages anyway.
    GMLX_POPULATE_WAIT=0 does not skip it."""
    with _lock:
        pending = list(_streams.values())
    _wait(pending, 0.0, log)


def _wait(pending: list[_Stream], tail: float, log) -> None:
    t0 = time.perf_counter()
    waited = False
    # A reader wedged on a dying disk/network volume would spin this loop
    # forever. Bail (log, don't raise: the barrier is perf-only and the daemon
    # readers keep streaming) once the unread tail makes no forward progress for
    # this long - not on a fixed wall-clock, so a merely-slow large load on slow
    # media is never aborted. <=0 disables the timeout (wait indefinitely).
    stall_s = env_float("GMLX_POPULATE_STALL_S", 60.0)
    for st in pending:
        last_remaining = None
        last_progress = time.perf_counter()
        while True:
            with _lock:
                alive = any(t.is_alive() for t in st.threads)
                remaining = st.want - st.done
            if not alive or remaining <= tail * st.want:
                break
            now = time.perf_counter()
            if last_remaining is None or remaining < last_remaining:
                last_remaining, last_progress = remaining, now
            elif stall_s > 0 and now - last_progress > stall_s:
                log(f"[load_weights] populate stalled ({remaining / 1e9:.1f}GB "
                    f"unread, no progress for {stall_s:.0f}s); continuing")
                break
            waited = True
            time.sleep(0.05)
    if waited:
        log(f"[load_weights] waited {time.perf_counter() - t0:.1f}s for "
            f"page-cache populate")


def maybe_populate_for_load(paths: list[str], log=print, *, keep=None,
                            on_read=None) -> None:
    """Kick off populate for an in-budget load; no-op for streaming models.
    With ``keep``, the bytes of the tensors it selects are the ones the
    budget weighs and the ones read (``start_populate``)."""
    if os.environ.get("GMLX_RESIDENCY_WARM", "") == "0":
        return
    if not env_bool("GMLX_POPULATE_EARLY", True):
        return
    try:
        if keep is None:
            total = sum(os.path.getsize(p) for p in paths)
        else:
            kept = kept_ranges(paths, keep)
            if kept is None:
                return
            total = sum(b - a for runs in kept.values() for a, b in runs)
        from gmlx.device import stream_budget_bytes

        budget = stream_budget_bytes()
        if budget is None:
            return
    except Exception:
        return
    if not paths or total > budget:
        return
    start_populate(paths, log=log, keep=keep, on_read=on_read)
