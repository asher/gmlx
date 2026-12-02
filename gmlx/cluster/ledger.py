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
(``prefill`` and ``decode``) and gives their count, p50 and p95. With
``GMLX_CLUSTER_LOG`` set to a file path, every stage is also appended to
that file as a CSV row.
"""
from __future__ import annotations

import csv
import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import astuple, dataclass, fields

_log = logging.getLogger(__name__)

ENV_LOG = "GMLX_CLUSTER_LOG"

PHASES = ("prefill", "decode")

# The stages kept per hop and phase for the percentiles.
KEEP = 1024

__all__ = ["ENV_LOG", "FIELDS", "KEEP", "PHASES", "HopLedger", "Stage", "percentile",
           "stage_of"]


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
        self._stages = {p: deque(maxlen=int(keep)) for p in PHASES}
        self._counts = dict.fromkeys(PHASES, 0)

    def record(self, phase: str, stage: Stage) -> None:
        phase = phase if phase in PHASES else "decode"
        with self._lock:
            self._stages[phase].append(stage)
            self._counts[phase] += 1
        _SINK.write(self, phase, stage)

    def stages(self, phase: str) -> list:
        """The kept stages of ``phase``, oldest first."""
        with self._lock:
            return list(self._stages.get(phase, ()))

    def summary(self) -> dict:
        """Per phase: ``count`` (every stage recorded), ``kept`` (the last
        stages the percentiles read) and each field's ``p50`` and ``p95``."""
        with self._lock:
            kept = {p: list(s) for p, s in self._stages.items()}
            counts = dict(self._counts)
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
                self._writer.writerow((f"{time.time():.6f}", ledger.model, ledger.peer,
                                       ledger.start, ledger.end, phase, *astuple(stage)))
                self._file.flush()
            except OSError as e:
                self._close_locked()
                self._failed = path
                _log.warning("cluster: %s=%s cannot be written, so the stage ledger is not "
                             "logged there: %s", ENV_LOG, path, e)

    def _open_locked(self, path: str) -> None:
        self._close_locked()
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self._file = open(path, "a", newline="", encoding="utf-8")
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


_SINK = _Sink()
