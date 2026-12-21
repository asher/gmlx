"""The stage ledger of a split model: where the time of each hop goes.

Each :meth:`gmlx.cluster.hop.Hop.run` records one :class:`Stage`, its
times in microseconds on this Mac's monotonic clock and the follower's:

- ``local_us``: evaluating the hidden state and the carry before the hop,
  which runs the layers of this Mac that come before it;
- ``serialize_us``: making the FORWARD's tensors of them;
- ``rtt_us``: from the FORWARD's send to its final reply (a request's
  first forward makes its caches on the follower first, a cache op of its
  own that no stage counts);
- ``follower_queue_us`` and ``follower_compute_us``: the forward's wait
  for the segment's thread on the follower, and its run there, from the
  reply's stats block;
- ``wire_us``: the round trip less the follower's time from the request's
  receipt to the reply's send, so the frames' writing, reading and trip
  on the link both ways;
- ``deserialize_us``: making arrays of the reply's tensors;
- ``bytes_out`` and ``bytes_in``: the tensor bytes sent and received;
- ``tokens``: the rows of the hidden state sent, the tokens of every
  request in the forward.

A :class:`HopLedger` keeps the last ``KEEP`` stages of each phase
(``prefill`` and ``decode``) and gives their count, p50 and p95, and the
number of each phase's first stage. Each
stage takes the next number of one count over the process (:func:`seq`),
so a reader can take only the stages recorded after a number it read
before. With ``GMLX_CLUSTER_LOG`` set to a file path, every stage is also
appended to that file as a CSV row; a file whose header is another's is
left alone and the rows go to a new file beside it.
"""
from __future__ import annotations

import csv
import errno
import logging
import math
import os
import stat
import threading
import time
from collections import deque
from dataclasses import astuple, dataclass, fields

_log = logging.getLogger(__name__)

ENV_LOG = "GMLX_CLUSTER_LOG"

PHASES = ("prefill", "decode")

# The stages kept per hop and phase for the percentiles.
KEEP = 1024

__all__ = ["ENV_LOG", "FIELDS", "KEEP", "PHASES", "HopLedger", "Stage", "percentile", "seq",
           "stage_of"]

# The number of the last stage recorded in this process, over every hop.
_SEQ_LOCK = threading.Lock()
_SEQ = [0]


def seq() -> int:
    """The number of the last stage recorded in this process; 0 before
    any."""
    with _SEQ_LOCK:
        return _SEQ[0]


def _next_seq() -> int:
    with _SEQ_LOCK:
        _SEQ[0] += 1
        return _SEQ[0]


@dataclass(frozen=True)
class Stage:
    """One hop's share of one forward."""

    local_us: float
    serialize_us: float
    rtt_us: float
    follower_queue_us: float
    follower_compute_us: float
    wire_us: float
    deserialize_us: float
    bytes_out: int
    bytes_in: int
    tokens: int = 0


FIELDS = tuple(f.name for f in fields(Stage))


def stage_of(*, t0_ns: int, t_eval_ns: int, t_ser_ns: int, t_sent_ns: int, t_reply_ns: int,
             t_done_ns: int, stats, bytes_out: int, bytes_in: int, tokens: int = 0) -> Stage:
    """The stage of one hop from this Mac's clock at its start (``t0_ns``),
    after the evaluation, after the tensors are made, at the send, at the
    reply and at the end, the reply's stats block (None when the follower
    sent none), and the rows of the hidden state sent."""
    rtt_ns = t_reply_ns - t_sent_ns
    if stats is not None:
        there_ns = max(0, int(stats.t_send_ns) - int(stats.t_recv_ns))
        queue_ns, compute_ns = int(stats.queue_ns), int(stats.compute_ns)
    else:
        there_ns = queue_ns = compute_ns = 0
    return Stage(local_us=(t_eval_ns - t0_ns) / 1e3,
                 serialize_us=(t_ser_ns - t_eval_ns) / 1e3,
                 rtt_us=rtt_ns / 1e3,
                 follower_queue_us=queue_ns / 1e3,
                 follower_compute_us=compute_ns / 1e3,
                 wire_us=max(0, rtt_ns - there_ns) / 1e3,
                 deserialize_us=(t_done_ns - t_reply_ns) / 1e3,
                 bytes_out=int(bytes_out), bytes_in=int(bytes_in), tokens=int(tokens))


def percentile(values, q: float) -> float | None:
    """The nearest-rank ``q`` percentile (0 to 100) of ``values``, or None
    for none."""
    vals = sorted(values)
    if not vals:
        return None
    rank = max(1, math.ceil(q / 100 * len(vals)))
    return vals[rank - 1]


class HopLedger:
    """The stages of one hop: layers ``[start, end)`` of ``model`` on
    ``peer``."""

    def __init__(self, peer: str, start: int, end: int, *, model: str = "", keep: int = KEEP):
        self.peer = peer
        self.start, self.end = int(start), int(end)
        self.model = model
        self._lock = threading.Lock()
        # Each phase's kept stages as (number, stage), oldest first.
        self._stages = {p: deque(maxlen=int(keep)) for p in PHASES}
        self._counts = dict.fromkeys(PHASES, 0)
        # The number of each phase's first stage.
        self._first = dict.fromkeys(PHASES, 0)

    def record(self, phase: str, stage: Stage) -> None:
        phase = phase if phase in PHASES else "decode"
        with self._lock:
            n = _next_seq()
            self._stages[phase].append((n, stage))
            self._counts[phase] += 1
            self._first[phase] = self._first[phase] or n
        _SINK.write(self, phase, stage)

    def first(self, phase: str) -> int:
        """The number of the first stage of ``phase`` this hop recorded;
        0 before any."""
        with self._lock:
            return self._first.get(phase, 0)

    def stages(self, phase: str, since: int = 0) -> list:
        """The kept stages of ``phase`` recorded after stage number
        ``since``, oldest first."""
        with self._lock:
            return [s for n, s in self._stages.get(phase, ()) if n > since]

    def summary(self, since: int = 0) -> dict:
        """Per phase: ``count`` (every stage recorded, or with ``since``
        the kept ones after it), ``kept`` (the stages the percentiles read)
        and each field's ``p50`` and ``p95``."""
        with self._lock:
            kept = {p: [s for n, s in rows if n > since] for p, rows in self._stages.items()}
            counts = dict(self._counts) if not since else {p: len(r) for p, r in kept.items()}
        out: dict = {}
        for phase in PHASES:
            rows = kept[phase]
            view: dict = {"count": counts[phase], "kept": len(rows)}
            # One tuple per row, then a column per field.
            cols = list(zip(*map(astuple, rows))) or [()] * len(FIELDS)
            for name, col in zip(FIELDS, cols):
                view[name] = {"p50": percentile(col, 50), "p95": percentile(col, 95)}
            out[phase] = view
        return out


class _Sink:
    """The CSV file of ``GMLX_CLUSTER_LOG``, opened at the first stage and
    again when the variable names another file. A file that cannot be
    written is logged once and left alone until the variable changes."""

    HEADER = ("time", "model", "peer", "start", "end", "phase", *FIELDS)

    def __init__(self):
        self._lock = threading.Lock()
        self._path: str | None = None
        self._file = None
        self._writer = None
        self._failed: str | None = None

    def write(self, ledger: HopLedger, phase: str, stage: Stage) -> None:
        path = os.environ.get(ENV_LOG, "").strip()
        if not path:
            if self._file is not None:
                with self._lock:
                    self._close_locked()
            return
        with self._lock:
            if path == self._failed:
                return
            try:
                if path != self._path:
                    self._open_locked(path)
                self._writer.writerow((f"{time.time():.6f}", _csv_cell(ledger.model),
                                       _csv_cell(ledger.peer),
                                       ledger.start, ledger.end, phase, *astuple(stage)))
                self._file.flush()
            except OSError as e:
                self._close_locked()
                self._failed = path
                _log.warning("cluster: %s=%s cannot be written, so the stage ledger is not "
                             "logged there: %s", ENV_LOG, path, e)

    def _open_locked(self, path: str) -> None:
        self._close_locked()
        target, fd, new = _open_own_file(path, self.HEADER)
        try:
            f = os.fdopen(fd, "a", newline="", encoding="utf-8")
            fd = -1
            self._file = f
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        self._writer = csv.writer(self._file)
        self._path = path
        self._failed = None
        if new:
            self._writer.writerow(self.HEADER)

    def _close_locked(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
        self._file = self._writer = self._path = None


def _csv_cell(value: str) -> str:
    """Prefix spreadsheet formula trigger characters so a model or peer name
    cannot execute as a formula when the CSV is opened in a spreadsheet."""
    if not isinstance(value, str) or not value:
        return value
    if value[0] in ("\t", "\r", "\n"):
        return "'" + value
    stripped = value.lstrip(" \t\r\n")
    if not stripped:
        return value
    if stripped[0] == "-" and value[0] == "-":
        try:
            float(value)
        except ValueError:
            return "'" + value
        return value
    if stripped[0] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def _open_own_file(path: str, header: tuple) -> tuple[str, int, bool]:
    """Open ``path`` (or ``path.1``, ``path.2``, ...) without following
    symlinks, verifying on the same fd that it is a regular file that is
    empty or starts with ``header``."""
    want = ",".join(header)
    candidate, n = path, 0
    rw_flags = (os.O_RDWR | os.O_CREAT | os.O_APPEND
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0) | os.O_CLOEXEC)
    ro_flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0) | os.O_CLOEXEC)
    while True:
        try:
            fd = os.open(candidate, rw_flags, 0o600)
        except PermissionError:
            # Rotate past a read-only file owned with another header instead
            # of failing outright; re-raise if unreadable or same header.
            ro_fd = os.open(candidate, ro_flags)
            try:
                st = os.fstat(ro_fd)
                if not stat.S_ISREG(st.st_mode):
                    raise OSError(errno.EINVAL, "not a regular file", candidate) from None
                raw = os.pread(ro_fd, len(want) + 2, 0) if st.st_size > 0 else b""
                first = raw.decode("utf-8", errors="replace").split("\n", 1)[0].rstrip("\r")
            finally:
                os.close(ro_fd)
            if st.st_size == 0 or first == want:
                raise
            n += 1
            candidate = f"{path}.{n}"
            continue
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(errno.EINVAL, "not a regular file", candidate)
            if st.st_size == 0:
                return candidate, fd, True
            raw = os.pread(fd, len(want) + 2, 0)
            first = raw.decode("utf-8", errors="replace").split("\n", 1)[0].rstrip("\r")
            if first == want:
                return candidate, fd, False
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        n += 1
        candidate = f"{path}.{n}"


def _own_file(path: str, header: tuple) -> str:
    """``path``, unless it holds rows under another header: then the first
    of ``path.1``, ``path.2`` and so on that is empty or has this one."""
    want = ",".join(header)
    candidate, n = path, 0
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0) | os.O_CLOEXEC)
    while True:
        try:
            fd = os.open(candidate, flags)
        except FileNotFoundError:
            return candidate
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(errno.EINVAL, "not a regular file", candidate)
            if st.st_size == 0:
                return candidate
            raw = os.pread(fd, len(want) + 2, 0)
            first = raw.decode("utf-8", errors="replace").split("\n", 1)[0].rstrip("\r")
        finally:
            os.close(fd)
        if first == want:
            return candidate
        n += 1
        candidate = f"{path}.{n}"


_SINK = _Sink()
