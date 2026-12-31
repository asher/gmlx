"""The follower's end of a split model.

Each segment another Mac places here is an entry of this Mac's residency
pool (``SEGMENT_KIND``) with a :class:`SegmentHost`: one thread that
loads the segment's layers, holds their real per-layer caches under
handles, runs the segment's ops in the order they arrive, and tears it
all down. Each op sets that thread's own command buffer caps for the
phase it names; while a row is in flight on it, a segment in decode is
a decode beside this Mac's own prefills, as a local decode is, and with
none in flight it idles. :class:`Hosting` serves LOAD, UNLOAD, the cache
ops and FORWARD on a listener, and the segment fields of STAT. A thread
that ends on an error stops its host: each op queued on it fails
SegmentGone, as every later one does, and the pool takes the segment
out, so the next LOAD builds it afresh. A FORWARD runs the segment's
layers on the hidden state it carries, against the request's caches,
and its reply carries the hidden state back with this Mac's headroom
(``gmlx.memory.reclaim.node_memory_report``).

A segment is busy while its links hold live request caches, and the pool
evicts no busy entry. Every handle counts but a prefix-cache snapshot and
a copy of one that is not reserved, which counts once it is reserved or
run on. The prefix cache stores an entry as a snapshot, restores one as a
copy reserved in the same CLONE, and runs on a stored entry never, so a
segment that holds only prefix entries is idle, and goes before this
Mac's own idle models.

Those snapshots are the peer snapshots of the segment's pool entry: each
is counted before its clone, and a CLONE that has no room for one, even
once the oldest peer snapshots are taken, answers E_NO_ROOM. A restore
counts as a request's cache from its clone and takes none. The pool and
the memory governor take them oldest first; the segment's thread drops
each, and the replies on the link that made it name it in ``evicted``
from then on, STAT's too.

On a dropped connection the link's caches are freed, and the segment's
layers stay loaded for SEGMENT_KEEP_S, so a link that comes back skips
the reload. The last link's UNLOAD unloads it once no build of this
Mac's holds the build lock. A segment that stops while links hold it,
evicted, drained or ended on an error, hangs those links up, so each
coordinator sees its link end before its next request; an op that
reaches the stopped segment first is answered E_EVICTED, which closes
the link.

A load of this Mac's own that needs a busy segment's room drains it
(``gmlx.serve.residency_segment``): every reply on its links carries
DRAINING, a LOAD of its range is refused E_NO_ROOM, and it is torn down
the moment its last live cache goes.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import itertools
import logging
import math
import os
import queue
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from . import protocol
from .errors import ClusterLinkError, ClusterRefusal, Status
from .link import CONTINUE_EVERY_S
from gmlx.memory.reclaim import ANY
from .protocol import Flag, Frame, Op
from .segment import Segment

_log = logging.getLogger(__name__)

# How long a segment's layers stay loaded once no link holds it.
SEGMENT_KEEP_S = 300.0
# Follower caps on batch rows, held handles and eviction notices per reply.
MAX_BATCH_ROWS = 4096
MAX_HANDLES_PER_SEGMENT = 4096
MAX_HANDLES_PER_LINK = 4096
MAX_EVICTED_PER_REPLY = 1024

_HEX64 = re.compile(r"[0-9a-f]{64}")

_CACHE_OPS = (Op.CACHE_MAKE, Op.CACHE_PREPARE, Op.CACHE_FINALIZE, Op.CACHE_EXTEND,
              Op.CACHE_FILTER, Op.CACHE_EXTRACT, Op.CACHE_CLONE, Op.CACHE_MERGE,
              Op.CACHE_RESERVE, Op.CACHE_TRIM, Op.CACHE_FREE)
# Ops that make a cache, and the handles each names.
_MAKES = frozenset({Op.CACHE_MAKE, Op.CACHE_EXTRACT, Op.CACHE_CLONE, Op.CACHE_MERGE})
_ONE = frozenset({Op.CACHE_PREPARE, Op.CACHE_FINALIZE, Op.CACHE_FILTER, Op.CACHE_EXTRACT,
                  Op.CACHE_CLONE, Op.CACHE_RESERVE, Op.CACHE_TRIM, Op.CACHE_FREE})
# Ops that mutate their first handle in place and must refuse prefix snapshots.
_MUTATES = frozenset({Op.CACHE_PREPARE, Op.CACHE_FINALIZE, Op.CACHE_EXTEND,
                      Op.CACHE_FILTER, Op.CACHE_RESERVE})


class SegmentGone(Exception):
    """The segment's host has stopped: it was evicted or unloaded."""


class SegmentOpError(Exception):
    """An op the segment refuses, with the status of its reply."""

    def __init__(self, status: Status, message: str, meta: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.meta = dict(meta or {})


@dataclass
class Progress:
    """Where a segment's load stands, for its LOAD's CONTINUE frames:
    ``queued`` until its build starts, then ``loading`` with the bytes of
    its tensors read so far. The page-cache populate's readers count
    them (``add``) as they read, so the count rises while the loader
    works and stops when the load hangs. ``last_read`` is the monotonic
    time of the last count, None before the first."""

    state: str = protocol.STATE_QUEUED
    nbytes: int = 0
    last_read: float | None = field(default=None, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False,
                                  compare=False)

    def add(self, nbytes: int) -> None:
        with self._lock:
            self.nbytes += int(nbytes)
            self.last_read = time.monotonic()


@dataclass
class SegmentSpec:
    """A segment a LOAD asks for: ``segment`` of the GGUF at ``path``, of
    identity ``identity``, whose layers read ``weight_bytes``, and the
    ``kv_bytes`` of KV room the LOAD names. The pool prices it at the two
    summed. ``loader(spec)`` returns ``(model, adapter)``; None reads the
    GGUF. ``vlm``, the LOAD's (``gmlx.cluster.vision``), makes the layers
    those of a container's language model, built from its config.
    ``rope``, the LOAD's rope options (``gmlx.cluster.hop.rope_block``),
    rotates them as an unsplit load under those options does. ``tables``,
    the LOAD's table setting (``gmlx.cluster.hop.tables_block``), is the
    one the load prices and follows; None follows this Mac's own. ``msa``,
    the LOAD's (``gmlx.cluster.hop.msa_block``), is how the layers run
    their sparse attention."""

    path: str
    identity: str
    segment: Segment
    model_type: str
    weight_bytes: int
    kv_bytes: int
    progress: Progress = field(default_factory=Progress)
    loader: Callable[["SegmentSpec"], tuple] | None = None
    vlm: dict | None = None
    rope: dict | None = None
    tables: str | None = None
    msa: dict | None = None
    dtype: str | None = None
    # The KV cost entries of the segment's layers, ``(window, bytes per
    # token)`` as ``capacity.boot_costs`` prices them, or None when its
    # header gave none.
    kv_rates: tuple | None = None

    @property
    def env(self) -> dict | None:
        """The env window the load runs under: table setting and activation dtype.
        Resolves ``tables=None`` against ``SHELL_STREAM_PLE`` so concurrent
        chat-build ``os.environ`` mutations never leak into follower pricing or
        loads."""
        from gmlx.config import SHELL_STREAM_PLE

        out: dict = {
            "GMLX_STREAM_PLE": (self.tables if self.tables is not None
                                else (SHELL_STREAM_PLE or "")),
        }
        if self.dtype is not None:
            out["GMLX_ACTIVATION_DTYPE"] = self.dtype
        return out

    @property
    def kind(self) -> str | None:
        """The container type of a VLM's layers, None for a text model's."""
        return None if self.vlm is None else self.vlm["model_type"]

    @property
    def override(self):
        """The rope options as a RopeOverride, or None."""
        return _override(self.rope)

    @property
    def variant(self) -> str | None:
        """A key of the carried config and rope options, or None with
        neither: layers built from another config, rotated under other
        options or holding their tables otherwise are another model."""
        return _variant(self.vlm, self.rope, self.tables, self.dtype)

    @property
    def pool_key(self) -> tuple:
        """The pool key of these layers past the path: the range, the
        container type and the variant where set, then the GGUF's identity
        and the indexer sidecar they run with. Layers of another file at
        the same path, one replaced since they loaded, are another entry."""
        key = (self.start, self.end) + (() if self.kind is None else (self.kind,)) \
            + (() if self.variant is None else (self.variant,)) + (self.identity,)
        if self.msa is not None:
            key += ((self.msa["dense"], self.msa["sidecar"]),)
        return key

    @property
    def start(self) -> int:
        return self.segment.start

    @property
    def end(self) -> int:
        return self.segment.end


@dataclass
class _Held:
    """The caches under one handle, one per layer, and what they hold:
    ``rows`` is the batch's row count, which FILTER and EXTRACT index."""

    caches: list
    batch: bool = False
    live: bool = True            # counts toward the segment's busy
    snapshot: bool = False
    nbytes: int = 0
    rows: int = 1


class _Job:
    __slots__ = ("fn", "phase", "done", "result", "error", "posted", "queued_ns",
                 "started_ns", "ended_ns")

    def __init__(self, fn, phase, posted: bool = False):
        self.fn = fn
        self.phase = phase
        self.posted = posted
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.queued_ns = time.monotonic_ns()
        self.started_ns = self.ended_ns = 0


class _SegmentThreads:
    """Every segment's thread, stopped at the process's exit before the
    interpreter finalizes (``gmlx.serve.exit_join``), as a generation
    worker is: the thread runs the model's layers, compiled ones among
    them. All of them are told to end before the exit joins any worker,
    then joined until one deadline; a thread still running then, in a
    forward that outlasts the wait, is named, and the process ends before
    finalizing. A segment whose layers load counts as a worker still
    loading: it is not waited for, and the others are."""

    def __init__(self):
        self._hosts: weakref.WeakSet = weakref.WeakSet()
        self._lock = threading.Lock()

    def add(self, host: "SegmentHost") -> None:
        from gmlx.serve import exit_join

        with self._lock:
            self._hosts.add(host)
            if not exit_join.stops_at_exit(self.stop):
                exit_join.stop_at_exit(self.stop, self.loading, tell=self.tell, some=True)

    def loading(self) -> bool:
        return any(h._loading for h in list(self._hosts))

    def _others(self) -> list:
        return [h for h in list(self._hosts) if h._thread is not threading.current_thread()]

    def tell(self) -> None:
        for h in self._others():
            h._end_at_exit()

    def stop(self, timeout: float) -> bool:
        hosts = self._others()
        for h in hosts:
            h._end_at_exit()
        end = time.monotonic() + timeout
        left, loading = [], []
        for h in hosts:
            if h._loading:
                loading.append(h)
                continue
            h._thread.join(max(0.0, end - time.monotonic()))
            if h._thread.is_alive():
                left.append(h)
        for h in left:
            _log.warning("cluster: the thread of layers %d-%d of %s still runs at exit",
                         h.spec.start, h.spec.end, os.path.basename(h.spec.path))
        for h in loading:
            if h._thread.is_alive():
                left.append(h)
                _log.warning("cluster: layers %d-%d of %s still load at exit",
                             h.spec.start, h.spec.end, os.path.basename(h.spec.path))
        return not left


_AT_EXIT = _SegmentThreads()


class SegmentHost:
    """One segment's thread: its load, its ops in the order they arrive,
    and its teardown. ``held`` is touched on that thread only; ``live``,
    ``handles`` and ``cache_bytes`` are as of its last op, for STAT.
    ``links`` counts the links that hold it, under the pool's lock.
    ``count_rows(delta)`` takes each change of ``live``.

    ``snapshot_room``, which the pool sets, counts the peer snapshots, and
    ``priced`` holds the bytes it counts for each, on the segment's thread
    only. ``on_evicted(handles)`` takes the snapshots dropped for room.
    ``on_died()``, which the pool sets, runs on the segment's thread once
    the thread has ended on an error and failed the ops queued on it.
    ``on_stopped()``, which the hosting sets, runs there once the thread
    has ended for any reason, before the layers drop; at exit, once the ops
    queued on it failed."""

    def __init__(self, spec: SegmentSpec):
        self.spec = spec
        self.model: Any = None
        self.adapter: Any = None
        # (width, streams) of the hidden state, from the model's config.
        self.dims: tuple[int, int | None] | None = None
        self.kv_width = 0
        # Whether a prompt batch over the segment's caches must hold one
        # row, from its load; the LOAD's reply carries it.
        self.one_row_prefill = False
        self.held: dict[int, _Held] = {}
        self.live = 0
        self.handles = 0
        self.cache_bytes = 0
        # The bytes of the caches that count as a request's (``live``).
        self.live_bytes = 0
        # This Mac's headroom as its reports give it, or None.
        self.headroom: Callable[[], Any] = _headroom
        self.links = 0
        self.count_rows: Callable[[int], Any] | None = None
        self.snapshot_room: Any = None
        self.priced: dict[int, int] = {}
        self.on_evicted: Callable[[list], Any] | None = None
        self.on_died: Callable[[], Any] | None = None
        self.on_stopped: Callable[[], Any] | None = None
        self.stopped = False
        # Set once the teardown has let go of the caches and layers and
        # cleared MLX's cache: a take of the pool counts them until then.
        self.dropped = False
        # Set when the thread ended on an error rather than at a stop.
        self.died = False
        # Set while the thread loads the layers, and once the process's
        # exit stops it.
        self._loading = False
        self._exiting = False
        self._spec_cache = None
        self._needs_row_keys: bool | None = None
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        name = os.path.basename(spec.path)
        self._thread = threading.Thread(
            target=self._run, daemon=True,
            name=f"gmlx-segment-{name}-{spec.start}-{spec.end}")
        self._thread.start()
        _AT_EXIT.add(self)

    # The thread.

    def call(self, fn: Callable[[], Any], *, phase: str | None = None) -> Any:
        """Run ``fn()`` on the segment's thread, once it has set its caps
        for ``phase`` (``prefill`` or ``decode``; ``load`` drops them), and
        return what it returns or raise what it raised. Raises SegmentGone
        once the host has stopped."""
        return self.run(fn, phase=phase).result

    def run(self, fn: Callable[[], Any], *, phase: str | None = None,
            tick: Callable[[], Any] | None = None) -> _Job:
        """:meth:`call`, returning the finished job with its times. While
        it waits, ``tick()`` runs every CONTINUE_EVERY_S; one that raises
        ends the wait once the job has finished, with what it raised."""
        job = _Job(fn, phase)
        with self._lock:
            if self.stopped:
                raise SegmentGone(f"the segment {self.spec.start}-{self.spec.end} is gone")
            self._jobs.put(job)
        if tick is None:
            job.done.wait()
        else:
            try:
                while not job.done.wait(CONTINUE_EVERY_S):
                    tick()
            except BaseException:
                job.done.wait()
                raise
        if job.error is not None:
            # Break both job <-> traceback and call-frame <-> err cycles so
            # freed caches drop immediately instead of waiting for cyclic GC.
            err, job.error = job.error, None
            job = None
            try:
                raise err
            finally:
                err = None
        return job

    def post(self, fn: Callable[[], Any]) -> bool:
        """Queue ``fn()`` on the segment's thread and return at once; what
        it raises is logged. False, with nothing queued, once the host has
        stopped."""
        job = _Job(fn, None, posted=True)
        with self._lock:
            if self.stopped:
                return False
            self._jobs.put(job)
        return True

    def _run(self) -> None:
        from gmlx.serve import cb_phase

        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    return
                job.started_ns = time.monotonic_ns()
                try:
                    if job.phase in ("prefill", "decode"):
                        cb_phase.flip(job.phase, self.model)
                    elif job.phase == "load":
                        cb_phase.clear_thread()
                    job.result = job.fn()
                except BaseException as e:  # noqa: BLE001 - to the caller
                    if job.posted:
                        _log.warning("cluster: a job of layers %d-%d failed",
                                     self.spec.start, self.spec.end, exc_info=e)
                        job.error = None
                    else:
                        job.error = e
                finally:
                    try:
                        if not self.live:
                            # No row of another Mac's request is in flight
                            # here: the segment leaves its decode phase, as
                            # an engine with none does, and a prefill beside
                            # it goes back to its own caps.
                            cb_phase.idle()
                    finally:
                        job.fn = None
                        job.ended_ns = time.monotonic_ns()
                        job.done.set()
                        job = None
        except Exception:  # noqa: BLE001 - logged; the host stops
            self.died = True
            _log.exception("cluster: the thread of layers %d-%d of %s ended on an error, "
                           "so this Mac drops them", self.spec.start, self.spec.end,
                           os.path.basename(self.spec.path))
        finally:
            # After a stop, or a raise out of the loop: no op queues from
            # here, and each one queued fails rather than wait on a thread
            # that has ended.
            with self._lock:
                self.stopped = True
                on_stopped = self.on_stopped
            # The links hang up before the drop's collection, so a
            # coordinator sees them end that much sooner (a LOAD the
            # hang-up prompts takes a dead segment out itself); at exit,
            # with no collection, at the end.
            early = not self._exiting
            try:
                if early and on_stopped is not None:
                    on_stopped()
            finally:
                try:
                    self._drop()
                    cb_phase.clear_thread()
                finally:
                    try:
                        self._fail_queued()
                    finally:
                        try:
                            # The pool takes the dead segment out, so the
                            # next LOAD builds it afresh.
                            if self.died and self.on_died is not None:
                                self.on_died()
                        finally:
                            if not early and on_stopped is not None:
                                on_stopped()

    def _fail_queued(self) -> None:
        gone = SegmentGone(f"the segment {self.spec.start}-{self.spec.end} is gone")
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                return
            if job is not None:
                job.error = gone
                job.ended_ns = time.monotonic_ns()
                job.done.set()

    def stop(self) -> None:
        """Take no more ops, finish the queued ones, then drop the caches
        and the layers on the segment's thread, and wait for that."""
        with self._lock:
            if not self.stopped:
                self.stopped = True
                self._jobs.put(None)
        if threading.current_thread() is not self._thread:
            self._thread.join()

    def _end_at_exit(self) -> None:
        """Take no more ops and end the thread once the queued ones ran,
        without the collection and the cache clear a teardown makes: the
        process ends."""
        with self._lock:
            self._exiting = True
            if not self.stopped:
                self.stopped = True
                self._jobs.put(None)

    def _drop(self) -> None:
        self.held.clear()
        self.priced.clear()
        self.model = self.adapter = self._spec_cache = None
        self.live = self.handles = 0
        try:
            if not self._exiting:
                _synchronize()
                gc.collect()
                _clear_cache()
        finally:
            self.dropped = True
            self.cache_bytes = 0

    # The load.

    def load(self, owner: object | None = None) -> None:
        self.call(lambda: self._load(owner), phase="load")

    def _load(self, owner: object | None = None) -> None:
        from gmlx.envflags import thread_env
        from gmlx.gen.prefill_decay import set_thread_untracked_weights_owner
        from gmlx.memory.peaks import gpu_work_scope
        from gmlx.stream.table_stream import segment_table_context

        self._loading = True
        if owner is not None:
            set_thread_untracked_weights_owner(owner)
        try:
            with (thread_env(self.spec.env),
                  segment_table_context(self.spec.path, self.spec.tables),
                  gpu_work_scope(self, "segment_load")):
                self._load_layers()
        finally:
            if owner is not None:
                set_thread_untracked_weights_owner(None)
            self._loading = False

    def _load_layers(self) -> None:
        model, adapter = self._build()
        # The hidden state every FORWARD is checked against, read here so a
        # model whose config gives none is refused at its LOAD.
        self.dims = adapter.hidden_dims(model)
        self.kv_width = _kv_width(adapter, model)
        self.one_row_prefill = _prefills_one_row(adapter, model, self.spec)
        self.model, self.adapter = model, adapter

    def _build(self):
        spec = self.spec
        spec.progress.state = protocol.STATE_LOADING
        if spec.loader is not None:
            return spec.loader(spec)
        from gmlx.load.loader import load_model

        from .contract import adapter_for

        t0 = time.monotonic()
        if spec.vlm is not None:
            from gmlx.load.vlm import load_vlm_segment

            model, adapter = load_vlm_segment(
                spec.path, spec.vlm.get("build", spec.vlm["config"]), spec.segment,
                on_read=spec.progress.add)
            _log.info("cluster: layers %d-%d of the %s language model of %s loaded in %.2f s",
                      spec.start, spec.end, spec.kind, os.path.basename(spec.path),
                      time.monotonic() - t0)
            return model, adapter
        model, config, _tok = load_model(spec.path, segment=spec.segment,
                                         on_read=spec.progress.add,
                                         rope_override=spec.override)
        # The LOAD's CONTINUE frames show no progress while the count
        # stands still, so the time it stood still at the end is logged.
        now = time.monotonic()
        last = spec.progress.last_read
        _log.info("cluster: layers %d-%d of %s loaded in %.2f s; the populate counted %d "
                  "tensor bytes, and the count stood still for the last %.2f s",
                  spec.start, spec.end, os.path.basename(spec.path), now - t0,
                  spec.progress.nbytes, now - (t0 if last is None or last < t0 else last))
        adapter = adapter_for(str(config.get("model_type") or spec.model_type))
        if adapter is None:
            raise ClusterRefusal(f"{spec.model_type} is not split")
        return model, adapter

    # The ops, each on the segment's thread.

    def op(self, op: int, handles: list[int], meta: dict, new: int | None) -> dict:
        """Apply one cache op to the held caches; returns the reply's meta.
        The change in live caches goes to ``count_rows``, and the change in
        the peer snapshots to the pool."""
        from gmlx.memory.peaks import gpu_work_scope

        before = self.live
        try:
            op_enum = Op(op)
            scope = (
                contextlib.nullcontext()
                if op_enum in (Op.CACHE_FREE, Op.CACHE_TRIM)
                else gpu_work_scope(self, "segment_cache")
            )
            with scope:
                return self._apply(op_enum, handles, meta, new)
        finally:
            if op != Op.CACHE_FREE:
                for h in handles:
                    held = self.held.get(h)
                    if held is not None:
                        held.nbytes = _nbytes(held.caches)
                if new is not None:
                    held = self.held.get(new)
                    if held is not None:
                        held.nbytes = _nbytes(held.caches)
            self._recount()
            self._reprice(handles if new is None else [*handles, new], new,
                          handles if op == Op.CACHE_CLONE else ())
            if self.live != before and self.count_rows is not None:
                self.count_rows(self.live - before)
            if before > 0 and self.live == 0:
                _clear_idle_cache()

    def forward(self, handle: int, tensors: list, keep: int = 0) -> tuple[list, dict]:
        """Run the segment's layers on the hidden state and carry of
        ``tensors`` (wire tensors) against the caches under ``handle``, or
        no caches for 0, which the run makes a request's cache. Returns the
        hidden state, its last ``keep`` columns for a non-zero ``keep``,
        and the carry as wire tensors, and the reply's meta."""
        from gmlx.memory.peaks import gpu_work_scope

        before = self.live
        counted = False
        try:
            with gpu_work_scope(self, "segment_forward"):
                res = self._forward(handle, tensors, keep)
            counted = True
            return res
        finally:
            if handle and not counted:
                held = self.held.get(handle)
                if held is not None:
                    held.nbytes = _nbytes(held.caches)
            self._recount()
            if handle:
                self._reprice([handle])
            if self.live != before and self.count_rows is not None:
                self.count_rows(self.live - before)
            if before > 0 and self.live == 0:
                _clear_idle_cache()

    def _forward(self, handle: int, tensors: list, keep: int) -> tuple[list, dict]:
        import mlx.core as mx

        trunk = self.adapter.trunk_of(self.model)
        spec = self._cluster_spec(trunk)
        held = None
        if handle:
            held = self.held.get(handle)
            if held is None:
                raise SegmentOpError(Status.E_NOT_FOUND, f"no cache {handle:#x} on this segment")
            if held.snapshot:
                raise SegmentOpError(Status.E_REFUSED,
                                     "a prefix snapshot cannot be mutated in place")
        h, carry = _forward_inputs(tensors, spec, self._carry_ranges(trunk, tensors, held, spec))
        _check_hidden(h, spec, self.dims)
        rows = int(h.shape[0])
        if rows > MAX_BATCH_ROWS:
            raise SegmentOpError(Status.E_REFUSED, (
                f"a hidden state of {rows} rows exceeds the {MAX_BATCH_ROWS} limit"))
        if held is not None:
            if rows != held.rows:
                raise SegmentOpError(Status.E_PROTO, (
                    f"a hidden state of {rows} rows for a cache of {held.rows}"))
            grow = self._grow_for(held, int(h.shape[1]))
            promote = 0 if held.live else held.nbytes
            self._admit(grow, "a FORWARD", promote=promote, keep=handle)
        caches = held.caches if held is not None else None
        start, end = self.spec.start, self.spec.end
        aux = self.adapter.local_aux(trunk, h, caches, start, end, carry)
        if held is not None:
            # Mark live right before layers() mutates caches in place so an
            # error in local_aux leaves it non-live while a mid-forward error
            # cannot leave a partially mutated cache marked non-live.
            held.live = True
        h, carry = self.adapter.layers(trunk, h, caches, start, end, aux, carry)
        if keep:
            h = h[:, -keep:]
        mx.eval(h, *carry.values())
        meta: dict = {}
        if held is not None:
            _eval(held.caches)
            held.nbytes = _nbytes(held.caches)
            meta = _reply(held.caches, held.nbytes)
        out = [protocol.Tensor.from_mx(h, protocol.ROLE_HIDDEN)]
        for i, role in enumerate(spec.carry_roles):
            if role in carry:
                out.append(protocol.Tensor.from_mx(carry[role], protocol.ROLE_CARRY + i))
        return out, meta

    def _carry_ranges(self, trunk, tensors: list, held: "_Held | None",
                      spec=None) -> dict:
        """The range of each integer carry role for a FORWARD of the wire
        ``tensors`` over ``held`` (``gmlx.cluster.hop.carry_ranges``): its
        caches hold at most their tokens and the hidden state's columns,
        and row-batched caches bound each row by its own length when the
        adapter reads per-row bounds."""
        if spec is not None and not spec.carry_roles:
            return {}
        from .hop import carry_ranges, needs_row_keys

        hidden = next((t for t in tensors if t.role == protocol.ROLE_HIDDEN), None)
        shape = tuple(hidden.shape) if hidden is not None else ()
        rows, cols = (int(shape[0]), int(shape[1])) if len(shape) > 1 else (1, 0)
        keys = cols + (_size(held.caches) if held is not None else 0)
        needs = getattr(self, "_needs_row_keys", None)
        if needs is None:
            needs = self._needs_row_keys = needs_row_keys(self.adapter)
        row_sizes = (_row_sizes(held.caches, rows)
                     if (held is not None and needs) else None)
        row_keys = tuple(s + cols for s in row_sizes) if row_sizes is not None else None
        return carry_ranges(self.adapter, trunk, rows=rows, cols=cols, keys=keys,
                            batch=bool(held is not None and held.batch and rows > 1),
                            row_keys=row_keys)

    def _cluster_spec(self, trunk):
        spec = getattr(self, "_spec_cache", None)
        if spec is None:
            spec = self._spec_cache = self.adapter.spec(trunk)
        return spec

    def free(self, handles) -> None:
        """Drop ``handles``, as a link's end does."""
        before = self.live
        for h in handles:
            self.held.pop(h, None)
        self._recount()
        self._reprice(handles)
        if self.live != before and self.count_rows is not None:
            self.count_rows(self.live - before)
        if before > 0 and self.live == 0:
            _clear_idle_cache()

    # The peer snapshots.

    def _reprice(self, names, new: int | None = None, used=()) -> None:
        """Tell the pool what changed among the snapshots ``names``: the
        bytes of a clone that landed, or that one was freed or runs as a
        request's cache. ``used`` were cloned from."""
        if self.snapshot_room is None:
            return
        sizes: dict = {}
        for h in names:
            n = self.priced.get(h)
            if n is None:
                continue
            held = self.held.get(h)
            if held is None or held.live:
                sizes[h] = None
                del self.priced[h]
            elif h == new or held.nbytes != n:
                sizes[h] = self.priced[h] = held.nbytes
        used = [h for h in used if h in self.priced]
        if sizes or used:
            self.snapshot_room.changed(sizes, used)

    def _drop_taken(self, taken: list) -> None:
        by_host: dict = {}
        for host, h, n in taken:
            by_host.setdefault(host, []).append((h, n))
        mine = by_host.pop(self, [])
        for host, victims in by_host.items():
            host.drop_snapshots(victims)
        if mine:
            self._drop_snapshots(mine)

    def _book(self, new: int, nbytes: int, source: int, *, min_self: int = 0) -> None:
        """Count a clone that runs as no request's cache yet with the pool
        before it is made, dropping the snapshots taken for its room.
        E_NO_ROOM when the oldest peer snapshots cannot make it."""
        from gmlx.serve.residency_types import SegmentNoRoom

        if self.snapshot_room is None:
            return
        try:
            taken = (self.snapshot_room.book(new, nbytes, source, min_self=min_self)
                     if min_self else self.snapshot_room.book(new, nbytes, source))
        except SegmentNoRoom as e:
            raise SegmentOpError(Status.E_NO_ROOM, str(e)) from None
        self.priced[new] = nbytes
        self._drop_taken(taken)

    def drop_snapshots(self, victims: list) -> None:
        """Drop the snapshots ``[(handle, nbytes)]`` the pool took, on the
        segment's thread. Once the host has stopped, its teardown dropped
        them."""
        if not self.post(lambda: self._drop_snapshots(victims)):
            if self.snapshot_room is not None:
                self.snapshot_room.dropped([h for h, _n in victims])

    def _drop_snapshots(self, victims: list) -> None:
        """On the segment's thread: drop each of ``victims`` that is still
        no request's cache, and name those dropped to ``on_evicted``. The
        pool stops reading them as coming free before their caches are let
        go and counts them back after, each in a short hold of its lock;
        the caches are let go with no lock held. MLX's cache is not cleared
        here: the next measure that reads it as used clears it once
        (``gmlx.memory.reclaim.clear_if_dirty``)."""
        room = self.snapshot_room
        handles = [h for h, _n in victims]
        if room is not None:
            room.freeing(handles)
        promoted = {
            h for h, _n in victims
            if h in self.held and self.held[h].live
        }
        gone: list[int] = []
        try:
            gone = self._unhold(victims)
        finally:
            if room is not None:
                room.dropped(
                    handles,
                    freed=[h for h in handles if h not in promoted],
                )
        if gone and self.on_evicted is not None:
            self.on_evicted(gone)

    def _unhold(self, victims: list) -> list[int]:
        """Let go of each of ``victims`` that is still no request's cache;
        returns their handles. No reference to their caches outlives it."""
        gone = []
        for h, _n in victims:
            held = self.held.get(h)
            self.priced.pop(h, None)
            if held is not None and not held.live:
                del self.held[h]
                gone.append(h)
        self._recount()
        return gone

    def _recount(self) -> None:
        self.live = sum(1 for h in self.held.values() if h.live)
        self.handles = len(self.held)
        self.cache_bytes = sum(h.nbytes for h in self.held.values())
        self.live_bytes = sum(h.nbytes for h in self.held.values() if h.live)

    # The room of the request caches.

    def _admit(self, nbytes: int, what: str, *, promote: int = 0,
               keep=None) -> None:
        """Refuse, E_NO_ROOM, ``what``, which allocates about ``nbytes`` of new
        memory (and promotes ``promote`` already-resident bytes from non-live
        to live), past both the KV room its LOAD booked and live headroom.
        Already-resident non-live caches are excluded from ``headroom()`` once,
        so only ``nbytes`` is checked against live headroom while
        ``nbytes + promote`` is checked against booked ``kv_bytes``. When
        short of live headroom, oldest evictable prefix snapshots are dropped
        before refusing."""
        if nbytes <= 0 and promote <= 0:
            return
        left = self.spec.kv_bytes - self.live_bytes
        if nbytes + promote <= left:
            return
        room = self.headroom()
        if room is None:
            from .identity import ram_bytes

            room = ram_bytes() - self.cache_bytes
        if nbytes <= int(room):
            return
        # Step a order: clear MLX's buffer cache first, then drop peer
        # snapshots (preserving keep) before touching audio_rows or decode arena.
        _clear_cache()
        room_after = self.headroom()
        if room_after is not None:
            room = room_after
            if nbytes <= int(room):
                return
        pending_now = 0
        sr = getattr(self, "snapshot_room", None)
        take_fn = getattr(sr, "take", None)
        if callable(take_fn):
            coming_fn = getattr(sr, "coming", None)
            if callable(coming_fn):
                owner = object()
                taken = take_fn(nbytes - int(room), keep, owner=owner)
            else:
                owner = None
                taken = take_fn(nbytes - int(room), keep)
            if isinstance(taken, list) and taken:
                from gmlx.memory import reclaim as cluster_memory

                def _pending() -> int:
                    if not callable(coming_fn):
                        return 0
                    got = coming_fn(owner)
                    return int(got) if isinstance(got, (int, float)) else 0

                self._drop_taken(taken)
                seen = cluster_memory.peer_landings()
                _clear_cache()
                room = self.headroom()
                if room is None:
                    from .identity import ram_bytes

                    room = ram_bytes() - self.cache_bytes
                    if nbytes <= int(room):
                        return
                else:
                    pending_now = _pending()
                    if nbytes <= int(room) + pending_now:
                        return
                    if cluster_memory.peer_landings() != seen:
                        _clear_cache()
                        room = self.headroom()
                        if room is None:
                            from .identity import ram_bytes

                            room = ram_bytes() - self.cache_bytes
                            if nbytes <= int(room):
                                return
                        else:
                            pending_now = _pending()
                            if nbytes <= int(room) + pending_now:
                                return
        # Still short after peer snapshots: escalate to remaining off-engine
        # Step a participants (audio_rows only; never DecodeFeeder arena off
        # the engine thread, and never arm the 2 GiB cap on a follower).
        try:
            from gmlx.memory import reclaim as _mem_reclaim

            _mem_reclaim.run_step_a(
                int(max(64e6, nbytes - (int(room) + pending_now))),
                include_arena=False,
                include_peer_snapshots=False,
                set_cache_cap=False,
            )
            room_after = self.headroom()
            if room_after is not None:
                room = room_after
                if nbytes <= int(room) + pending_now:
                    return
        except Exception:
            _log.debug("cluster: follower Step a failed before E_NO_ROOM", exc_info=True)
        avail = max(left - promote, int(room), 0)
        need = max(nbytes, promote)
        raise SegmentOpError(Status.E_NO_ROOM, (
            f"{what} would grow the caches of layers {self.spec.start}-{self.spec.end} by "
            f"{need / 1e9:.2f} GB, past the {avail / 1e9:.2f} GB this Mac has for them"))

    def _forward_transient(self, h, held: "_Held | None") -> int:
        """Estimated prefill transient bytes (hidden activation + attention
        scores) for a FORWARD on ``h``, using the model's resolved score
        profile (and declared transient on stateless forwards) so sparse and
        fused models match prefill_decay instead of pricing at full heads."""
        rows, cols = int(h.shape[0]), int(h.shape[1])
        if cols <= 1:
            return 0
        from gmlx.serve.mem_preflight import FixedRows

        if (self.spec.kv_rates is not None
                and not any(not isinstance(win, FixedRows)
                            for win, _ in self.spec.kv_rates)):
            # State-only or MLP-only segment: no attention score transient.
            return int(h.nbytes)
        from gmlx.device import cpu_default_device
        from gmlx.envflags import env_bool
        from gmlx.gen.prefill_decay import (_live_rows, fused_mask_bytes,
                                            fused_min_rows,
                                            resolve_score_profile, score_heads,
                                            transient_declaration, widest_heads)

        depth = _size(held.caches) if held is not None else 0
        heads = None
        for obj in (self.model, getattr(self.model, "model", None)):
            for attr in ("args", "config"):
                cfg = getattr(obj, attr, None)
                if cfg is not None:
                    n = widest_heads(getattr(cfg, "num_attention_heads", None))
                    if n:
                        heads = int(n)
                        break
            if heads:
                break
        if not heads:
            heads = score_heads(self.model)
        profile = resolve_score_profile(
            self.model, held.caches if held is not None else None)
        if (profile is None and held is None
                and env_bool("GMLX_PREFILL_SCORE_PROFILE", True)):
            decl = transient_declaration(self.model)
            if decl is not None:
                if decl.profile is not None and rows == 1:
                    profile = decl.profile
                elif decl.head_dim and not cpu_default_device():
                    min_step = fused_min_rows(decl.head_dim)
                    if min_step and cols >= min_step:
                        mask = fused_mask_bytes(rows if rows > 1 else 0)
                        return max(int(h.nbytes), mask * cols * (depth + cols))
        if profile is not None:
            if profile.fixed_bytes:
                scores = int(profile.fixed_bytes) * rows
            elif profile.fused_min_step and cols >= profile.fused_min_step:
                scores = int(profile.fused_mask_bytes) * cols * (depth + cols)
            else:
                live = _live_rows(cols, profile.rows)
                scores = (
                    rows * int(profile.heads) * live * (depth + cols)
                    * int(profile.bytes_per_elem)
                    // max(1, int(profile.depth_divisor))
                )
        else:
            scores = rows * heads * cols * (depth + cols) * 2
        return max(int(h.nbytes), scores)

    def _kv_for(self, tokens: int, held: "_Held | None" = None) -> int:
        """The KV bytes one row of ``tokens`` tokens takes in the
        segment's layers, by ``SegmentSpec.kv_rates``; without them, at the
        bytes a token of a row of ``held`` holds now, or before it holds
        any, at :meth:`_unmeasured_rate`. A cache allocates in steps and
        holds fixed buffers, so after a short first chunk its bytes a
        token can be many times the real cost: the measured rate is never
        taken above :meth:`_unmeasured_rate`."""
        if tokens <= 0:
            return 0
        rates = self.spec.kv_rates
        if rates:
            from gmlx.serve.mem_preflight import span_tokens

            return int(sum(bpt * span_tokens(win, tokens) for win, bpt in rates))
        width = self._unmeasured_rate()
        size = _size(held.caches) if held is not None else 0
        if not size or held is None or not held.nbytes:
            return tokens * width
        measured = -(-held.nbytes * tokens // (size * max(1, held.rows)))
        return min(measured, tokens * width) if width > 0 else measured

    def _unmeasured_rate(self) -> int:
        """The KV bytes per token a row takes in the segment's layers when
        neither the header nor a cache prices it: a float16 key and value
        of the model's width in each layer, as full attention holds them,
        or of its KV heads where those are wider than the hidden state."""
        width = max(self.dims[0] if self.dims else 0, self.kv_width)
        return 4 * int(width or 0) * max(0, self.spec.end - self.spec.start)

    def _grow_for(self, held: "_Held", cols: int) -> int:
        """The bytes a FORWARD of ``cols`` tokens adds to ``held``: by
        ``SegmentSpec.kv_rates``, each entry's rows at the cache's tokens
        plus ``cols`` less its rows now, accounting for 256-token KVCache
        step crossings. A full window, a slab with room and a fixed buffer
        already made add nothing. Without rates, as :meth:`_kv_for` prices
        them."""
        if cols <= 0:
            return 0
        rates = self.spec.kv_rates
        if not rates:
            return held.rows * self._kv_for(cols, held)
        from gmlx.cache.kv_append import grid_capacity
        from gmlx.serve.mem_preflight import FixedRows, StepTokens, span_tokens
        from gmlx.memory.policy import _STEP_BLOCK

        size = _size(held.caches)
        made = held.nbytes > 0
        grow = 0.0
        for win, bpt in rates:
            if isinstance(win, FixedRows):
                if not made:
                    grow += bpt * int(win)
                continue
            delta = span_tokens(win, size + cols) - span_tokens(win, size)
            if not isinstance(win, StepTokens):
                if win is None:
                    before_step = grid_capacity(size, _STEP_BLOCK) if size > 0 else 0
                    after_step = grid_capacity(size + cols, _STEP_BLOCK)
                else:
                    before_step = (-(-size // _STEP_BLOCK) * _STEP_BLOCK
                                   if size > 0 else 0)
                    after_step = -(-(size + cols) // _STEP_BLOCK) * _STEP_BLOCK
                    w_cap = -(-max(int(win), 1) // _STEP_BLOCK) * _STEP_BLOCK
                    before_step = min(before_step, w_cap)
                    after_step = min(after_step, w_cap)
                delta = max(delta, after_step - before_step)
            grow += bpt * delta
        return held.rows * int(grow)

    def _admit_op(self, op: Op, hs: list, meta: dict, *,
                  keep=None) -> None:
        """:meth:`_admit` of what ``op`` on the caches ``hs`` allocates in
        memory before it runs: a reserve's growth, a live copy or row extract,
        or a copying join or merge. Zero-copy row-batch joins add nothing;
        already-resident non-live caches pass as ``promote`` so headroom is
        not charged twice."""
        def per_row(h):
            return h.nbytes // max(1, h.rows)

        grow = 0
        promote = 0
        if op == Op.CACHE_MAKE and meta.get("batch"):
            pads = _counts(meta.get("left_padding") or [0], "left_padding")
            if len(pads) > MAX_BATCH_ROWS:
                raise SegmentOpError(Status.E_REFUSED, (
                    f"left_padding names {len(pads)} rows, past the {MAX_BATCH_ROWS} limit"))
        elif op == Op.CACHE_RESERVE:
            t = hs[0]
            tokens = _int(meta, "tokens")
            if tokens >= (1 << 63):
                raise SegmentOpError(Status.E_PROTO, "tokens exceeds 63-bit range")
            want = t.rows * self._kv_for(tokens, t)
            grow = max(0, want - t.nbytes)
            promote = 0 if t.live else t.nbytes
        elif op in (Op.CACHE_PREPARE, Op.CACHE_FINALIZE, Op.CACHE_FILTER):
            if not hs[0].live:
                promote = hs[0].nbytes
        elif op == Op.CACHE_CLONE:
            src = hs[0]
            if "reserve" in meta:
                reserve = _int(meta, "reserve")
                if reserve >= (1 << 63):
                    raise SegmentOpError(Status.E_PROTO, "reserve exceeds 63-bit range")
                grow = max(per_row(src) if "row" in meta else src.nbytes,
                           self._kv_for(reserve, src))
            elif not (meta.get("snapshot") or src.snapshot) and src.live:
                grow = src.nbytes
        elif op == Op.CACHE_EXTRACT:
            grow = per_row(hs[0])
        elif op == Op.CACHE_EXTEND and len(hs) == 2:
            a, b = hs
            grow = _join_copy_bytes([a, b], replace_first=True, prefix_lens=False)
            promote = 0 if a.live else a.nbytes
        elif op == Op.CACHE_MERGE and hs:
            grow = _join_copy_bytes(hs, replace_first=False,
                                    prefix_lens=meta.get("prefix_lens") is not None)
        self._admit(grow, protocol.op_name(op), promote=promote, keep=keep)

    def _apply(self, op: Op, handles: list[int], meta: dict, new: int | None) -> dict:
        if op == Op.CACHE_FREE:
            for h in handles:
                self.held.pop(h, None)
            return {}
        hs = []
        for h in handles:
            held = self.held.get(h)
            if held is None:
                raise SegmentOpError(Status.E_NOT_FOUND, f"no cache {h:#x} on this segment")
            hs.append(held)
        if (op in _MUTATES or op == Op.CACHE_MERGE) and any(h.snapshot for h in hs):
            raise SegmentOpError(Status.E_REFUSED,
                                 "a prefix snapshot cannot be mutated in place or merged")
        is_snapshot = op == Op.CACHE_CLONE and bool(meta.get("snapshot"))
        if op in _MAKES and not is_snapshot and len(self.held) >= MAX_HANDLES_PER_SEGMENT:
            raise SegmentOpError(Status.E_NO_ROOM, (
                f"layers {self.spec.start}-{self.spec.end} already hold "
                f"{MAX_HANDLES_PER_SEGMENT} caches"))
        if op == Op.CACHE_EXTEND:
            if handles[0] == handles[1]:
                raise SegmentOpError(Status.E_PROTO, "CACHE_EXTEND takes two distinct caches")
            if not hs[1].live:
                raise SegmentOpError(Status.E_REFUSED,
                                     "CACHE_EXTEND requires a live source cache")
            if hs[0].rows + hs[1].rows > MAX_BATCH_ROWS:
                raise SegmentOpError(Status.E_REFUSED, (
                    f"CACHE_EXTEND would hold {hs[0].rows + hs[1].rows} rows, past the "
                    f"{MAX_BATCH_ROWS} limit"))
        elif op == Op.CACHE_MERGE:
            if len(set(handles)) != len(handles):
                raise SegmentOpError(Status.E_PROTO, "CACHE_MERGE takes distinct caches")
            if any(not h.live for h in hs):
                raise SegmentOpError(Status.E_REFUSED, "CACHE_MERGE requires live caches")
            if len(hs) > MAX_BATCH_ROWS:
                raise SegmentOpError(Status.E_REFUSED, (
                    f"CACHE_MERGE names {len(hs)} caches, past the {MAX_BATCH_ROWS} limit"))
        self._admit_op(op, hs, meta, keep=frozenset(handles) if handles else None)
        if op == Op.CACHE_MAKE:
            stamp = _cascade_of(meta)
            held = self._make(meta)
            return self._made(new, held, stamp=stamp, has_stamp=True)
        if op == Op.CACHE_TRIM:
            raise SegmentOpError(Status.E_REFUSED, "a remote segment's cache is not trimmed")
        target = hs[0]
        if op in (Op.CACHE_PREPARE, Op.CACHE_FINALIZE):
            self._each(target, op, meta, handle=handles[0])
        elif op == Op.CACHE_EXTEND:
            stamp = _cascade_of(meta)
            self._extend(target, hs[1], handle=handles[0])
            _restamp(target, stamp)
        elif op == Op.CACHE_FILTER:
            stamp = _cascade_of(meta)
            if "rows" in meta or stamp is _NO_STAMP:
                self._filter(target, meta, handle=handles[0])
            _restamp(target, stamp)
        elif op == Op.CACHE_EXTRACT:
            row = _row(meta.get("row"), "row", target)
            caches = [_extract(c, row) for c in target.caches]
            _eval(caches)
            return self._made(new, _Held(caches))
        elif op == Op.CACHE_CLONE:
            reserve = _int(meta, "reserve") if "reserve" in meta else None
            if "row" in meta:
                # A snapshot of one row, cloned from views of it: one copy.
                if meta.get("snapshot") is not True or reserve is not None:
                    raise SegmentOpError(Status.E_PROTO, "a row is cloned only as a snapshot")
                row = _row(meta.get("row"), "row", target)
                target = _Held([_extract(c, row, lazy=True) for c in target.caches])
            return self._made(new, self._clone(target, bool(meta.get("snapshot")), new,
                                               handles[0], reserve))
        elif op == Op.CACHE_MERGE:
            return self._made(new, self._merge(hs, meta))
        elif op == Op.CACHE_RESERVE:
            self._reserve(target, _int(meta, "tokens"))
        target.nbytes = _nbytes(target.caches)
        return _reply(target.caches, target.nbytes)

    def _made(self, new: int | None, held: _Held, *, stamp=None,
              has_stamp: bool = False) -> dict:
        assert new is not None
        # Unstamped until the coordinator's stand-in sends its stamp.
        _restamp(held, stamp if (has_stamp and stamp is not _NO_STAMP) else None)
        held.nbytes = _nbytes(held.caches)
        meta = _reply(held.caches, held.nbytes)
        self.held[new] = held
        return {"handle": new, **meta}

    def _make(self, meta: dict) -> _Held:
        from types import SimpleNamespace

        pads = None
        if meta.get("batch"):
            pads = _counts(meta.get("left_padding") or [0], "left_padding")
            if len(pads) > MAX_BATCH_ROWS:
                raise SegmentOpError(Status.E_REFUSED, (
                    f"left_padding names {len(pads)} rows, past the {MAX_BATCH_ROWS} limit"))
        layers = self.adapter.make_cache(self.model, self.spec.start, self.spec.end)
        if pads is None:
            return _Held(layers)
        from gmlx._vendor.mlx_vlm.generate import ar

        return _Held(ar._make_cache(SimpleNamespace(make_cache=lambda: layers), pads),
                     batch=True, rows=len(pads))

    def _each(self, target: _Held, op: Op, meta: dict, *,
              handle: int | None = None) -> None:
        """PREPARE or FINALIZE on every layer, as the engine runs each on
        its own caches; refused, with nothing changed, when a layer has
        none."""
        name = "prepare" if op == Op.CACHE_PREPARE else "finalize"
        fns = [getattr(c, name, None) for c in target.caches]
        if not all(callable(f) for f in fns):
            raise SegmentOpError(Status.E_REFUSED, f"a layer's cache has no {name}()")
        kw = {k: _counts(meta[k], k, target.rows)
              for k in ("left_padding", "lengths", "right_padding")
              if name == "prepare" and meta.get(k) is not None}
        target.live = True
        try:
            for f in fns:
                f(**kw)
            _eval(target.caches)
        except BaseException:
            if handle is not None:
                self.held.pop(handle, None)
            raise

    def _extend(self, a: _Held, b: _Held, *, handle: int | None = None) -> None:
        from gmlx._vendor.mlx_vlm.generate import ar

        a.live = True
        try:
            a.caches = list(ar._extend_cache(a.caches, b.caches))
        except BaseException:
            if handle is not None:
                self.held.pop(handle, None)
            raise
        a.batch = True
        a.rows += b.rows

    def _filter(self, target: _Held, meta: dict, *, handle: int | None = None) -> None:
        import mlx.core as mx

        if not target.batch:
            raise SegmentOpError(Status.E_REFUSED, "filter takes a batch cache")
        rows = _ints(meta.get("rows") or [])
        if not rows:
            raise SegmentOpError(Status.E_REFUSED, "a filter keeps at least one row")
        if len(rows) > target.rows:
            raise SegmentOpError(Status.E_PROTO, (
                f"rows names {len(rows)} indices for a cache of {target.rows}"))
        seen: set[int] = set()
        for r in rows:
            _row(r, "rows", target)
            if r in seen:
                raise SegmentOpError(Status.E_PROTO, f"rows names row {r} more than once")
            seen.add(r)
        fns = [getattr(c, "filter", None) for c in target.caches]
        if not all(callable(f) for f in fns):
            raise SegmentOpError(Status.E_REFUSED, "a layer's cache has no filter()")
        keep = mx.array(rows, mx.int32)
        target.live = True
        try:
            for f in fns:
                f(keep)
            _eval(target.caches)
        except BaseException:
            if handle is not None:
                self.held.pop(handle, None)
            raise
        target.rows = len(rows)

    def _clone(self, src: _Held, snapshot: bool, new: int | None = None,
               source: int = 0, reserve: int | None = None) -> _Held:
        """A snapshot, or a copy. A copy with ``reserve`` is a prefix
        restore: the prefix cache's clone with room for that many tokens,
        a request's cache from its clone, so it counts as one and takes no
        snapshot's room. Any other copy of a snapshot, a prefix entry or a
        restored row counts once it is reserved or run on; of any other
        cache, it counts as its source does. One that counts as no
        request's cache yet is a peer snapshot, counted with the pool
        first, once the clone helper is known to take the source: a prefix
        clone at the bytes it holds once made (``_clone_bytes``), a copy at
        its source's."""
        keep = snapshot or src.snapshot or reserve is not None
        if snapshot and reserve is not None:
            raise SegmentOpError(Status.E_PROTO, "a snapshot is not reserved")
        if keep and ((src.batch and src.rows > 1) or not _clonable(src.caches)):
            # Refused before its room is made: the helper takes one row.
            raise SegmentOpError(Status.E_REFUSED, "the prefix cache's clone refuses this cache")
        will_book = new is not None and reserve is None and (keep or not src.live)
        need_self = max(0, len(self.held) + 1 - MAX_HANDLES_PER_SEGMENT) if new is not None else 0
        if need_self > 0 and not will_book:
            raise SegmentOpError(Status.E_NO_ROOM, (
                f"layers {self.spec.start}-{self.spec.end} already hold "
                f"{MAX_HANDLES_PER_SEGMENT} caches"))
        if new is not None and will_book:
            if need_self > 0 and self.handles <= self.live:
                raise SegmentOpError(Status.E_NO_ROOM, (
                    f"layers {self.spec.start}-{self.spec.end} already hold "
                    f"{MAX_HANDLES_PER_SEGMENT} caches"))
            self._book(new, _clone_bytes(src.caches) if keep else _nbytes(src.caches),
                       source, min_self=need_self)
        if new is not None and len(self.held) >= MAX_HANDLES_PER_SEGMENT:
            raise SegmentOpError(Status.E_NO_ROOM, (
                f"layers {self.spec.start}-{self.spec.end} already hold "
                f"{MAX_HANDLES_PER_SEGMENT} caches"))
        if keep:
            from gmlx._vendor.mlx_vlm.apc import _clone_prompt_cache_for_apc

            caches = _clone_prompt_cache_for_apc(src.caches, min_capacity_tokens=reserve)
            if caches is None:
                raise SegmentOpError(Status.E_REFUSED,
                                     "the prefix cache's clone refuses this cache")
            return _Held(list(caches), live=reserve is not None, snapshot=snapshot,
                         rows=src.rows)
        _prepare_clone(src.caches)
        return _Held(copy.deepcopy(src.caches), batch=src.batch, live=src.live,
                     rows=src.rows)

    def _merge(self, hs: list[_Held], meta: dict) -> _Held:
        from gmlx._vendor.mlx_vlm.apc_adapters import merge_cache_entries

        lens = meta.get("prefix_lens")
        if lens is not None:
            lens = _counts(lens, "prefix_lens", len(hs), "caches", "lengths")
        if any(h.rows != 1 for h in hs):
            raise SegmentOpError(Status.E_PROTO, "CACHE_MERGE takes single-row caches")
        if len({h.batch for h in hs}) > 1:
            raise SegmentOpError(Status.E_PROTO,
                                 "CACHE_MERGE cannot mix batched and unbatched caches")
        out = []
        for i in range(len(hs[0].caches)):
            entries = [h.caches[i] for h in hs]
            if lens is not None:
                merged = merge_cache_entries(entries, _ints(lens))
            else:
                fn = getattr(type(entries[0]), "merge", None)
                merged = fn(entries) if callable(fn) else None
            if merged is None:
                raise SegmentOpError(Status.E_REFUSED,
                                     f"a layer's {type(entries[0]).__name__} does not merge")
            out.append(merged)
        _eval(out)
        return _Held(out, batch=True, rows=sum(h.rows for h in hs))

    def _reserve(self, target: _Held, tokens: int) -> None:
        import mlx.core as mx

        from gmlx._vendor.mlx_vlm.apc_adapters import reserve_checkpoint_capacity

        targets: list = []
        target.live = True
        for c in target.caches:
            reserve_checkpoint_capacity(c, min_capacity_tokens=tokens, eval_targets=targets)
        if targets:
            mx.eval(targets)


def _headroom() -> int | None:
    """This Mac's measured headroom for follower admission, or None."""
    from gmlx.memory.ceiling import macos_headroom_bytes
    from gmlx.memory.reclaim import landed_in_cache

    head = macos_headroom_bytes()
    if head is None:
        return None
    return int(head) + int(landed_in_cache())


_FP16_KV_ENV = {
    "KV_BITS": "",
    "KV_QUANT_SCHEME": "",
    "MAX_KV_SIZE": "",
    "MLX_VLM_GGUF_SPECULATIVE": "0",
}


def _kv_rates(path: str, seg: Segment) -> tuple | None:
    """The KV cost entries of layers ``seg`` of the GGUF at ``path``, as
    the plan prices them (``placement._per_layer_kv``), with their share of
    the entries no one layer owns; None when its header gives none. Always
    priced fp16 regardless of ambient shell env or concurrent build windows."""
    from gmlx.serve import capacity

    from .placement import _per_layer_kv

    try:
        priced = capacity.boot_costs(path, env=_FP16_KV_ENV)
        if priced is None:
            return None
        cfg, costs, _heads, _fp16 = priced
        per, spread = _per_layer_kv(cfg, costs, seg.n_layers)
    except Exception:  # noqa: BLE001 - priced from the caches instead
        _log.debug("cluster: no KV costs for layers %d-%d of %s", seg.start, seg.end,
                   os.path.basename(path), exc_info=True)
        return None
    share = (seg.end - seg.start) / max(1, seg.n_layers)
    shared: list[Any] = list(spread)
    return tuple(e for layer in per[seg.start:seg.end] for e in layer) + tuple(
        (e[0], e[1] * share) for e in shared)


def _synchronize() -> None:
    """Wait for in-flight Metal work to finish before releasing buffers."""
    try:
        import mlx.core as mx

        mx.synchronize()
    except Exception:  # noqa: S110 - teardown sync is advisory
        pass


def _clear_idle_cache() -> None:
    """Clear dirty landed buffers when a follower segment goes idle under
    the wired cap so repeated snapshot evictions do not saturate the cache."""
    try:
        from gmlx.memory import ceiling as mem_ceiling
        from gmlx.memory import reclaim as cluster_memory

        cluster_memory.clear_if_dirty(mem_ceiling.cap_applies)
    except Exception:  # noqa: S110 - cache release is advisory
        pass


def _clear_cache() -> None:
    """Return MLX's cached buffers to the system; advisory."""
    try:
        import mlx.core as mx

        mx.clear_cache()
        from gmlx.memory import reclaim as cluster_memory

        cluster_memory.note_cache_cleared()
    except Exception:  # noqa: S110 - cache release is advisory
        pass


# The meta of a cache op that carries no ``cascade``.
_NO_STAMP = object()


def _cascade_of(meta: dict):
    """The shared prefix length a cache op's ``cascade`` names for its
    caches (``gmlx.upstream.cascade_sdpa``), None to clear the stamp, or
    _NO_STAMP when the op carries none. Read before the op runs."""
    if "cascade" not in meta:
        return _NO_STAMP
    p = meta["cascade"]
    if p is None:
        return None
    from .cache import CASCADE_MAX_P

    if not isinstance(p, int) or isinstance(p, bool) or not 0 < p <= CASCADE_MAX_P:
        raise SegmentOpError(Status.E_PROTO, f"cascade names {p!r:.40}, not a prefix length")
    return p


def _restamp(held: _Held, p) -> None:
    """Stamp each layer's cache with the prefix length ``p`` the
    coordinator's caches share, as the engine stamps a whole model's, or
    clear it for None. The row entries are empty: the coordinator keeps the
    token bytes and sends the stamp each change leaves, so a change made
    here alone only ever drops it. The coordinator sends only a length that
    meets its own GMLX_CASCADE_MIN_P, so the stamp claims with no threshold
    of this Mac's ("min_p" 0), and claims at the SDPA seams even when this
    Mac's GMLX_CASCADE_SDPA is off: the coordinator's flag decides."""
    if p is _NO_STAMP:
        return
    if p is not None:
        from gmlx.upstream.cascade_sdpa import install_cascade_sdpa

        install_cascade_sdpa(follower=True)
    stamp = None if p is None else {"P": p, "tok": (b"",) * held.rows, "min_p": 0}
    for c in held.caches:
        if stamp is None:
            d = getattr(c, "__dict__", None)
            if d is not None:
                d.pop("_gmlx_cascade", None)
            continue
        try:
            c._gmlx_cascade = dict(stamp)
        except (AttributeError, TypeError):
            continue


def _clonable(caches) -> bool:
    """Whether the prefix cache's clone helper takes every layer of
    ``caches``, as far as its caps tell before the clone: the exact
    store's test."""
    from gmlx._vendor.mlx_vlm.apc_adapters import apc_exact_eligible

    return all(apc_exact_eligible(c) for c in caches)


def _prefills_one_row(adapter, model, spec) -> bool:
    """The serve gate's question on the segment's own caches, made as a
    CACHE_MAKE makes them: whether a prompt batch over them must hold one
    row. Caches that cannot be made answer False, as the gate's walk of a
    whole model does; their CACHE_MAKE fails as before."""
    from gmlx.cache.apc_pooling import prefills_one_row

    try:
        return prefills_one_row(adapter.make_cache(model, spec.start, spec.end))
    except Exception:  # noqa: BLE001 - the CACHE_MAKE reports the failure
        _log.debug("cluster: layers %d-%d make no caches at the load",
                   spec.start, spec.end, exc_info=True)
        return False


_FLOATS = (protocol.Dtype.FLOAT16, protocol.Dtype.FLOAT32, protocol.Dtype.BFLOAT16)
# A carry holds floats, token ids, key picks or a mask.
_CARRY = _FLOATS + (protocol.Dtype.INT32, protocol.Dtype.INT64, protocol.Dtype.UINT32,
                    protocol.Dtype.BOOL)


def _forward_inputs(tensors: list, spec, ranges: dict | None = None) -> tuple[Any, dict]:
    """The hidden state and the carry a FORWARD's tensors hold, as MLX
    arrays: one hidden state, and at most one tensor per carry role, each
    integer one inside its role's range of ``ranges``
    (``gmlx.cluster.hop.carry_problem``)."""
    from .hop import carry_problem

    hidden = [t for t in tensors if t.role == protocol.ROLE_HIDDEN]
    if len(hidden) != 1:
        raise SegmentOpError(Status.E_PROTO, f"a FORWARD carries one hidden state, "
                                             f"got {len(hidden)}")
    carry: dict = {}
    for t in tensors:
        if t.role == protocol.ROLE_HIDDEN:
            continue
        i = t.role - protocol.ROLE_CARRY
        if not 0 <= i < len(spec.carry_roles) or spec.carry_roles[i] in carry:
            raise SegmentOpError(Status.E_PROTO, f"a FORWARD tensor of role {t.role:#x}, "
                                                 "which this segment does not take")
        if t.dtype not in _CARRY:
            raise SegmentOpError(Status.E_PROTO, "a carry tensor is a float, an integer "
                                                 "or a bool")
        if ranges is not None:
            why = carry_problem(spec.carry_roles[i], t, ranges.get(spec.carry_roles[i]))
            if why is not None:
                raise SegmentOpError(Status.E_PROTO, f"a FORWARD's {why}")
        carry[spec.carry_roles[i]] = t.to_mx()
    if hidden[0].dtype not in _FLOATS:
        raise SegmentOpError(Status.E_PROTO, "the hidden state is a float")
    return hidden[0].to_mx(), carry


def _check_hidden(h, spec, dims) -> None:
    """A hidden state of the trunk's rank, with rows and columns, and of
    ``dims``, the model's width and a wide trunk's streams."""
    width, streams = dims
    if h.ndim != spec.hidden_rank or 0 in h.shape[:2] or h.shape[-1] != width or (
            streams is not None and h.shape[2] != streams):
        want = f"rank {spec.hidden_rank}, width {width}"
        want += f", {streams} streams" if streams is not None else ""
        raise SegmentOpError(Status.E_PROTO, f"a hidden state of shape {tuple(h.shape)}; "
                                             f"this segment takes {want}")


def _extract(cache, row: int, *, lazy: bool = False):
    """Row ``row`` of one layer, as a prefix snapshot takes it: a single-row
    layer with no extract of its own gives a copy of itself. With ``lazy``
    nothing is copied: a view of the row, or the layer itself, for a clone
    to copy once."""
    from gmlx.cache.snapshot import _clone_row_faithful, _row_view, extracts_rows

    if extracts_rows(cache):
        return ((lazy and _row_view(cache)) or cache.extract)(row)
    if row != 0:
        raise SegmentOpError(Status.E_PROTO, f"row {row} of a layer that holds one row")
    if lazy:
        return cache
    cloned = _clone_row_faithful(cache)
    if cloned is None:
        raise SegmentOpError(Status.E_REFUSED, "the layer's cache could not be extracted")
    return cloned


def _eval(caches) -> None:
    from gmlx.cache.kv_append import eval_cache

    for c in caches:
        eval_cache(c)


def _prepare_clone(caches) -> None:
    """Drop in-place ownership and unpool mutable slot buffers before
    aliasing cache arrays through deepcopy."""
    from gmlx.cache.kv_append import eval_cache, release, release_ring

    for c in caches:
        if c is None:
            continue
        if isinstance(c, (tuple, list)):
            _prepare_clone(c)
            continue
        release_ring(c)
        if hasattr(c, "__dict__"):
            release(c)
        if getattr(c, "_tail_own", None) is not None:
            c._tail_own = None
        if getattr(c, "_slots", None) is not None and callable(getattr(c, "_unpool", None)):
            c._unpool()
            eval_cache(c)
        subs = getattr(c, "caches", None)
        if isinstance(subs, (tuple, list)):
            _prepare_clone(subs)
        if getattr(c, "holds_row_caches", False):
            _prepare_clone(c.rows)


def _nbytes(caches) -> int:
    from gmlx.cache.kv_cache import cache_nbytes

    return int(cache_nbytes(list(caches)))


def _row_join_layer(c) -> bool:
    """True when joining rows on layer cache ``c`` stores references without
    copying or padding row buffers (RowBatchCache / BatchQSAKVCache and their
    single-row counterparts)."""
    if getattr(c, "holds_row_caches", False):
        return True
    if getattr(c, "row_batch_merge", False) and not getattr(c, "dense_lift", False):
        return True
    subs = getattr(c, "caches", None)
    if subs and callable(getattr(subs[0], "merge_entries", None)):
        return True
    return False


def _join_copy_bytes(hs: list[_Held], *, replace_first: bool,
                     prefix_lens: bool) -> int:
    """New allocation bytes for CACHE_EXTEND (``replace_first=True``) or
    CACHE_MERGE (``replace_first=False``). Zero-copy row-batch layers add no
    allocation when ``prefix_lens`` is absent."""
    if not hs:
        return 0
    total_rows = sum(h.rows for h in hs)
    if prefix_lens:
        return max(h.nbytes // max(1, h.rows) for h in hs) * total_rows
    first = hs[0].caches
    n_layers = len(first)
    if n_layers == 0 or not all(len(h.caches) == n_layers for h in hs):
        padded = max(h.nbytes // max(1, h.rows) for h in hs) * total_rows
        return max(0, padded - hs[0].nbytes) if replace_first else padded
    flags = [all(_row_join_layer(h.caches[i]) for h in hs) for i in range(n_layers)]
    if all(flags):
        return 0
    if not any(flags):
        padded = max(h.nbytes // max(1, h.rows) for h in hs) * total_rows
        return max(0, padded - hs[0].nbytes) if replace_first else padded
    total = 0
    for i, no_copy in enumerate(flags):
        if no_copy:
            continue
        layer_ns = [_nbytes([h.caches[i]]) for h in hs]
        padded = max(n // max(1, h.rows) for n, h in zip(layer_ns, hs)) * total_rows
        total += max(0, padded - layer_ns[0]) if replace_first else padded
    return total


def _clone_bytes(caches) -> int:
    """What the prefix cache's clone of ``caches`` holds once made, with
    no reserve: per layer, the bytes of the arrays the clone helper copies
    (``_copied_bytes``), read from their shapes with nothing evaluated. A
    layer whose copy cannot be read that way counts at its source's
    bytes."""
    total = 0
    for c in caches:
        try:
            n = _copied_bytes(c)
        except Exception:
            n = None
        total += _nbytes([c]) if n is None else n
    return total


def _slice_axis2_bytes(tree, n_tokens: int) -> int:
    """Bytes of MLX arrays in ``tree`` sliced to ``n_tokens`` along axis 2,
    computed from shapes without slicing or allocating."""
    import mlx.core as mx

    if tree is None:
        return 0
    if isinstance(tree, mx.array):
        if tree.ndim >= 3 and tree.shape[2] > 0:
            keep = max(0, min(int(n_tokens), int(tree.shape[2])))
            return (int(tree.nbytes) // int(tree.shape[2])) * keep
        return int(tree.nbytes)
    if isinstance(tree, (list, tuple)):
        return sum(_slice_axis2_bytes(v, n_tokens) for v in tree)
    return 0


def _quantized_deq_bytes(c, n_tokens: int) -> int | None:
    """Float bytes a uniform-quantized cache would dequantize to for ``n_tokens``,
    computed from packed shapes without calling ``dequantize_for_apc()``."""
    bits = getattr(c, "bits", None)
    if not isinstance(bits, int) or bits <= 0 or 32 % bits != 0:
        return None
    pack = 32 // bits
    total = 0
    for side in (getattr(c, "keys", None), getattr(c, "values", None)):
        if not isinstance(side, (tuple, list)) or len(side) < 2:
            return None
        q, scales = side[0], side[1]
        if q is None or scales is None or q.ndim < 4:
            return None
        toks = max(0, min(int(n_tokens), int(q.shape[2])))
        elems = int(q.shape[0]) * int(q.shape[1]) * toks * int(q.shape[3]) * pack
        total += elems * int(scales.dtype.size)
    return total


def _copied_bytes(c) -> int | None:
    """The bytes ``apc_adapters.clone_cache_entry`` copies for layer
    ``c``, computed from shapes and metadata with no allocations or side
    effects (no ``extract(0)``, ``prefix_cache_snapshot()``, or
    ``dequantize_for_apc()`` before ``_book()`` runs). None falls back to
    source bytes in ``_clone_bytes``."""
    from gmlx.cache import kv_cache as kc

    if callable(getattr(c, "extract", None)) and callable(
            getattr(c, "is_single_row", None)):
        if not c.is_single_row():
            return None
        if c.empty():
            return 0
        if getattr(c, "holds_row_caches", False):
            rows = getattr(c, "rows", None)
            return _copied_bytes(rows[0]) if rows else 0
        if isinstance(c, kc.BatchKVCache) and (
                type(c).extract is kc.BatchKVCache.extract):
            pad = int(kc.host_row(c, "left_padding")[0])
            end = c._idx if c._row_ends is None else c._row_ends[0]
            end_i = int(end) if isinstance(end, (int, float)) else 0
            toks = max(0, end_i - pad)
            return _slice_axis2_bytes(c.keys, toks) + _slice_axis2_bytes(c.values, toks)
        if isinstance(c, kc.BatchRotatingKVCache) and (
                type(c).extract is kc.BatchRotatingKVCache.extract):
            pad = max(0, kc.host_row(c, "left_padding")[0])
            end = c.max_size if c.rotated else c._idx
            end_i = int(end) if isinstance(end, (int, float)) else 0
            toks = max(0, end_i - pad)
            return _slice_axis2_bytes(c.keys, toks) + _slice_axis2_bytes(c.values, toks)
        if isinstance(c, kc.BatchQuantizedKVCache) and (
                type(c).extract is kc.BatchQuantizedKVCache.extract):
            pad = int(kc.host_row(c, "left_padding")[0])
            end = c._idx
            end_i = int(end) if isinstance(end, (int, float)) else 0
            toks = max(0, end_i - pad)
            return _slice_axis2_bytes(c.keys, toks) + _slice_axis2_bytes(c.values, toks)
        return None
    if isinstance(c, (kc.CacheList, tuple)):
        parts = [_copied_bytes(s) for s in (c.caches if isinstance(c, kc.CacheList) else c)]
        if any(p is None for p in parts):
            return None
        return sum(p for p in parts if p is not None)
    if isinstance(c, kc.ArraysCache) and (
            type(c).prefix_cache_snapshot is kc.ArraysCache.prefix_cache_snapshot):
        if c._slots is not None and c._pool is not None:
            rows = len(c._slots)
            total = 0
            for p in c._pool:
                if p is not None and p.shape[0] > 0:
                    total += (int(p.nbytes) // int(p.shape[0])) * rows
            if len(c.cache) > len(c._pool):
                total += _array_bytes(c.cache[len(c._pool):])
        else:
            total = _array_bytes(c.cache)
        return total + _array_bytes(c.left_padding) + _array_bytes(c.lengths)
    if isinstance(c, kc.BufferedRotatingKVCache) and (
            type(c).prefix_cache_snapshot in (
                kc.BufferedRotatingKVCache.prefix_cache_snapshot,
                kc.RotatingKVCache.prefix_cache_snapshot,
            )
            and int(getattr(c, "keep", 0) or 0) == 0):
        if int(getattr(c, "offset", 0) or 0) <= 0 or int(getattr(c, "_idx", 0) or 0) <= 0:
            return 0
        return _slice_axis2_bytes(c.keys, c._idx) + _slice_axis2_bytes(c.values, c._idx)
    if isinstance(c, kc.RotatingKVCache) and (
            type(c).prefix_cache_snapshot in (
                kc.BufferedRotatingKVCache.prefix_cache_snapshot,
                kc.RotatingKVCache.prefix_cache_snapshot,
            )):
        return _array_bytes((c.keys, c.values))
    if isinstance(c, kc.ChunkedKVCache) and (
            type(c).prefix_cache_snapshot is kc.ChunkedKVCache.prefix_cache_snapshot):
        return _array_bytes((c.keys, c.values))
    if isinstance(c, kc.QuantizedKVCache) and (
            type(c).prefix_cache_snapshot is kc.QuantizedKVCache.prefix_cache_snapshot):
        return _slice_axis2_bytes(c.keys, c.offset) + _slice_axis2_bytes(c.values, c.offset)
    if isinstance(c, kc.KVCache) and (
            type(c).prefix_cache_snapshot is kc.KVCache.prefix_cache_snapshot):
        total = _slice_axis2_bytes(c.keys, c.offset) + _slice_axis2_bytes(c.values, c.offset)
        ik = getattr(c, "ik", None)
        if ik is not None:
            total += _slice_axis2_bytes(ik, c.offset)
        return total
    if isinstance(c, kc.PoolingCache) and (
            type(c).prefix_cache_snapshot is kc.PoolingCache.prefix_cache_snapshot):
        return _array_bytes((c.buf_kv, c.buf_gate, c.pooled))
    if callable(getattr(c, "dequantize_for_apc", None)):
        n_toks = int(getattr(c, "offset", getattr(c, "_idx", 0)) or 0)
        return _quantized_deq_bytes(c, n_toks)
    return None


def _array_bytes(tree) -> int:
    """The bytes of each MLX array in ``tree``, once per place it sits, as
    the clone copies each."""
    import mlx.core as mx

    if isinstance(tree, mx.array):
        return int(tree.nbytes)
    if isinstance(tree, dict):
        return sum(_array_bytes(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(_array_bytes(v) for v in tree)
    return 0


def _reply(caches, nbytes: int) -> dict:
    """What a reply says of a cache: its tokens, its bytes, and whether it
    holds no state. A recurrent layer holds state and no tokens, so a
    segment of recurrent layers only cannot say it by its size."""
    size = _size(caches)
    return {"size": size, "bytes": nbytes,
            "empty": size == 0 and not any(_recurrent_state(c) for c in caches)}


def _recurrent_state(c) -> bool:
    from gmlx.cache.kv_cache import ArraysCache, CacheList

    if isinstance(c, CacheList):
        return any(_recurrent_state(x) for x in c.caches)
    return isinstance(c, ArraysCache) and not c.empty()


def _size(caches) -> int:
    """The tokens a cache holds: its longest layer's."""
    n = 0
    for c in caches:
        fn = getattr(c, "size", None)
        if callable(fn):
            got: Any = fn()
            try:
                n = max(n, int(got))
            except (TypeError, ValueError):
                pass
    return n


def _row_sizes(caches, rows: int) -> tuple[int, ...] | None:
    """Per-row token counts for a RowBatchCache stack, or None for single-row
    or non-row-batched caches. Takes the minimum across layers per row so
    indices cannot run past the shortest layer's KV buffer."""
    if rows <= 0 or not caches:
        return None
    out: list[int] | None = None
    for c in caches:
        row_list = getattr(c, "rows", None)
        if not isinstance(row_list, (list, tuple)) or len(row_list) != rows:
            continue
        cur: list[int] = []
        for r in row_list:
            fn = getattr(r, "size", None)
            if not callable(fn):
                cur = []
                break
            got: Any = fn()
            try:
                cur.append(max(0, int(got)))
            except (TypeError, ValueError):
                cur = []
                break
        if len(cur) == rows:
            out = cur if out is None else [min(a, b) for a, b in zip(out, cur)]
    return tuple(out) if out is not None else None


def _ints(v) -> list[int]:
    if not isinstance(v, list) or not all(isinstance(x, int) and not isinstance(x, bool)
                                         for x in v):
        raise SegmentOpError(Status.E_PROTO, f"expected a list of integers, got {v!r:.80}")
    return list(v)


def _kv_width(adapter, model) -> int:
    """The values a token's key holds in a layer, KV heads times head
    width, from the model's config; 0 when the config does not give them."""
    from .contract import _config_value

    try:
        trunk = adapter.trunk_of(model)
    except Exception:
        trunk = model

    def num(name):
        v = _config_value(trunk, model, name)
        if isinstance(v, (list, tuple)):
            vals = [x for x in v if isinstance(x, int) and not isinstance(x, bool) and x > 0]
            return max(vals) if vals else 0
        return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0

    heads = num("num_key_value_heads") or num("num_attention_heads")
    dim = num("head_dim")
    if not dim and num("num_attention_heads"):
        dim = num("hidden_size") // num("num_attention_heads")
    return heads * dim


def _counts(v, key: str, n: int | None = None, of: str = "rows",
            each: str = "values") -> list[int]:
    """``v``, the meta ``key`` names, as token counts: integers from 0 to
    below ``2**31``, one for each of ``n`` ``of`` when ``n`` is given."""
    out = _ints(v)
    if not out or (n is not None and len(out) != n):
        raise SegmentOpError(Status.E_PROTO, (
            f"{key} names {len(out)} {each}" + (f" for {n} {of}" if n is not None else "")))
    if any(not 0 <= x < 1 << 31 for x in out):
        raise SegmentOpError(Status.E_PROTO, f"{key} holds a value outside 0 to 2**31 - 1")
    return out


def _int(meta: dict, key: str) -> int:
    v = meta.get(key)
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise SegmentOpError(Status.E_PROTO, f"{key} must be an integer of at least 0")
    return v


def _row(v, key: str, held: _Held) -> int:
    """``v``, the meta ``key`` names, as a row of ``held``'s batch."""
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < held.rows:
        raise SegmentOpError(Status.E_PROTO, f"{key} names {v!r:.40}, not a row of the "
                                             f"cache's {held.rows}")
    return v


def _phase(meta: dict) -> str | None:
    """The phase an op's meta names, ``prefill`` or ``decode``, else None:
    a peer never sets the thread's ``load`` phase."""
    phase = meta.get("phase")
    return phase if phase in ("prefill", "decode") else None


def _file_size(path: str) -> int | None:
    """The bytes of the file at ``path``, or None when it cannot be read."""
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def resolve_in(dirs: "Iterable[str] | Callable[[], Iterable[str]]"
               ) -> Callable[[str, str], str | None]:
    """A resolver for :class:`Hosting`: the file named ``name`` in one of
    ``dirs`` whose identity is ``identity``, or None. ``dirs`` is a list,
    or a call that gives the folders at each lookup. A name with a path
    in it is never looked up."""
    from .identity import file_identity

    def resolve(identity: str, name: str) -> str | None:
        if not name or os.path.basename(name) != name or name in (".", ".."):
            return None
        for d in (dirs() if callable(dirs) else dirs):
            path = os.path.join(str(d), name)
            if os.path.isfile(path) and file_identity(path) == identity:
                return path
        return None
    return resolve


@dataclass
class _Link:
    """What one connection holds: the segments it loaded, by model id, and
    each cache handle it made, with its segment's id. Touched on that
    connection's thread only, but ``evicted``, the handles of its
    snapshots dropped for room that no reply has named yet, which is
    under the hosting's lock."""

    models: dict = field(default_factory=dict)
    handles: dict = field(default_factory=dict)
    next_model: int = 1
    evicted: list = field(default_factory=list)


class PeerSnapshots:
    """The memory owner's store of the peer snapshots in ``pool``
    (``gmlx.memory.reclaim.SnapshotStore``). Each segment's thread drops
    the ones it takes, so their bytes come back pending."""

    def __init__(self, pool):
        self.pool = pool

    def nbytes(self) -> int:
        return self.pool.snapshot_bytes()

    def pending(self, owner=ANY) -> int:
        return self.pool.snapshot_pending(owner)

    def evict(self, want: int, owner=None) -> tuple[int, int]:
        return 0, self.pool.evict_snapshots(want, owner)


class Hosting:
    """The segments other Macs place here, served on ``listener``: LOAD,
    UNLOAD, the cache ops, FORWARD and the segment fields of STAT.
    ``pool`` is this Mac's residency pool, and
    ``resolve(identity, name)`` the path of this Mac's copy of the GGUF a
    LOAD names, or None. It installs the governor's store of the peer
    snapshots until :meth:`close`."""

    def __init__(self, listener, pool, resolve: Callable[[str, str], str | None], *,
                 keep_s: float = SEGMENT_KEEP_S, coordinate: str = "auto",
                 reserve_bytes: int | None = None):
        from gmlx.memory.limits import track_wired_limit

        from gmlx.memory.reclaim import set_snapshot_store

        # The readers of the landed peer bytes ask whether MLX's wired
        # limit is raised (memory.landed_wired).
        track_wired_limit()
        self.listener = listener
        self.pool = pool
        self.resolve = resolve
        self.keep_s = float(keep_s)
        # This Mac's cluster.coordinate, which its STAT reply names.
        self.coordinate = coordinate
        self._set_reserve = reserve_bytes is not None
        if reserve_bytes is not None and hasattr(pool, "cluster_reserve_bytes"):
            pool.cluster_reserve_bytes = max(0, int(reserve_bytes))
        self._links: dict = {}
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        for op in (Op.LOAD, Op.UNLOAD, Op.RECLAIM, Op.FORWARD, *_CACHE_OPS):
            listener.handle(op, self._serve)
        listener.on_session_end(self._end)
        listener.stat_provider = self.stat
        listener.reply_flags = self._reply_flags
        listener.reply_meta = self._reply_meta
        self.snapshots = PeerSnapshots(pool)
        set_snapshot_store(self.snapshots)

    def close(self, deadline: float | None = None) -> None:
        """Once the listener has stopped, so no link holds a segment: unload
        every segment hosted here, which no peer can reach any more, then
        take this hosting's store of the peer snapshots back out of the
        governor, if it is still the one installed. The governor then
        counts no peer bytes here, neither idle segments nor snapshots. A
        segment that stays (one a link still holds) leaves with its idle
        time. With ``deadline`` (monotonic), as at the server's stop, the
        unloads run on threads of their own, waited for until then: one
        that waits for the build lock behind a load is left to it, and the
        process's exit stops each segment's thread (``SegmentHost``)."""
        from gmlx.serve.residency_types import SEGMENT_KIND

        from gmlx.memory import reclaim as memory

        try:
            held = [e for e in list(self.pool.figures.entries)
                    if e.kind == SEGMENT_KIND and e.segment is not None]
            if deadline is None:
                for e in held:
                    self._unload_segment(e)
            else:
                threads = [threading.Thread(
                    target=self._unload_segment, args=(e,), daemon=True,
                    name=f"gmlx-segment-unload-{e.segment.spec.start}-"
                         f"{e.segment.spec.end}") for e in held]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(max(0.0, deadline - time.monotonic()))
        finally:
            if memory.snapshot_store() is self.snapshots:
                memory.set_snapshot_store(None)
                if self._set_reserve and hasattr(self.pool, "cluster_reserve_bytes"):
                    self.pool.cluster_reserve_bytes = 0

    # Dispatch.

    def _serve(self, s, req: Frame) -> Frame | None:
        try:
            if req.op == Op.LOAD:
                return self._load(s, req)
            if req.op == Op.UNLOAD:
                return self._unload(s, req)
            if req.op == Op.RECLAIM:
                return self._reclaim(s, req)
            if req.op == Op.FORWARD:
                return self._forward(s, req)
            return self._cache(s, req)
        except SegmentOpError as e:
            return req.reply(status=e.status,
                             meta={**e.meta, "error": f"{self.listener.name}: {e.message}"})

    def _reclaim(self, s, req: Frame) -> Frame:
        """Follower reclaim handler running on the link/listener worker thread.

        Never blocks behind a busy SegmentHost forward thread and never sheds
        the caller's own segment (identified by ``req.model``).
        """
        from gmlx.memory import ceiling as _mem_ceiling
        from gmlx.memory import policy as _mem_policy
        from .identity import ram_bytes as _ram_bytes
        from .placement import MAX_PEER_BYTES

        link = self._link(s)
        with self._lock:
            entry = link.models.get(req.model)
        if entry is None:
            raise SegmentOpError(
                Status.E_NOT_FOUND, f"no segment {req.model} on this link"
            )
        meta = req.meta if isinstance(req.meta, dict) else {}
        want = meta.get("want_bytes")
        limit = int(
            _mem_ceiling.macos_gpu_limit_bytes()
            or _ram_bytes()
            or MAX_PEER_BYTES
        )
        if (
            isinstance(want, bool)
            or not isinstance(want, int)
            or want <= 0
            or want > max(1, limit)
        ):
            raise SegmentOpError(
                Status.E_PROTO,
                f"RECLAIM want_bytes must be an int in 1..{limit}",
            )
        stages = meta.get("stages")
        if (
            not isinstance(stages, list)
            or not stages
            or any(
                not isinstance(st, str) or st not in ("c", "d")
                for st in stages
            )
        ):
            raise SegmentOpError(
                Status.E_PROTO,
                "RECLAIM stages must be a non-empty subset of ['c', 'd']",
            )
        result = _mem_policy.follower_reclaim(
            want, stages, exclude_entry=entry
        )
        return req.reply(meta=result)

    def _reply_flags(self, s) -> int:
        """DRAINING while a segment the link of ``s`` loaded drains for a
        load of this Mac's own, until its teardown ends."""
        with self._lock:
            link = self._links.get(s)
            entries = tuple(link.models.values()) if link is not None else ()
        if any(e.draining and not e.gone.is_set() for e in entries):
            return Flag.DRAINING
        return 0

    def _link(self, s) -> _Link:
        with self._lock:
            link = self._links.get(s)
            if link is None:
                link = self._links[s] = _Link()
            return link

    def _evicted(self, handles: list) -> None:
        """A segment's thread dropped the snapshots ``handles`` for room:
        the link that made each hears so on its next reply."""
        with self._lock:
            for s, link in self._links.items():
                mine = [h for h in handles if handle_ok(h, s.epoch)]
                link.evicted.extend(mine)

    def _reply_meta(self, s, reply: Frame | None = None) -> dict:
        """``evicted``: the snapshots of the link of ``s`` dropped since its
        last reply, which leave the link's handles. Called on the
        connection's thread as the reply goes out. If ``reply`` names a newly
        created handle that was already evicted before the reply went out,
        prioritize it ahead of truncation at ``MAX_EVICTED_PER_REPLY``."""
        priority = None
        if reply is not None and isinstance(reply.meta, dict):
            h = reply.meta.get("handle")
            if isinstance(h, int) and not isinstance(h, bool):
                priority = h
        with self._lock:
            link = self._links.get(s)
            if link is None or not link.evicted:
                return {}
            if priority is not None and priority in link.evicted:
                link.evicted.remove(priority)
                link.evicted.insert(0, priority)
            gone = link.evicted[:MAX_EVICTED_PER_REPLY]
            del link.evicted[:MAX_EVICTED_PER_REPLY]
        for h in gone:
            link.handles.pop(h, None)
        return {"evicted": gone}

    # LOAD and UNLOAD.

    def _load(self, s, req: Frame) -> Frame:
        identity, name, start, end, kv_bytes, settings = _load_meta(req.meta or {})
        _check_kv_bytes(kv_bytes)
        vlm = _vlm_meta(req.meta or {})
        rope = _rope_meta(req.meta or {})
        msa = _msa_meta(req.meta or {})
        tables = _tables_meta(req.meta or {})
        dtype = _dtype_meta(req.meta or {})
        kind = None if vlm is None else vlm["model_type"]
        def _msa_key(msa):
            return None if msa is None else (msa["dense"], msa["sidecar"])

        want = (identity, start, end, kind, _variant(vlm, rope, tables, dtype),
                _msa_key(msa))
        link = self._link(s)
        with self._lock:
            existing = list(link.models.items())
        for mid, entry in existing:
            spec = entry.segment.spec
            if (spec.identity, spec.start, spec.end, spec.kind, spec.variant,
                    _msa_key(spec.msa)) != want:
                if entry.segment.stopped:
                    with self._lock:
                        link.models.pop(mid, None)
                    self._leave(link, mid, entry)
                    continue
                # A session's end frees every segment of its link: one link
                # carries one split model's range and segment configuration.
                same_range = (spec.identity, spec.start, spec.end) == (identity, start, end)
                what = ("a link carries one segment configuration"
                        if same_range else "a link carries one range")
                raise SegmentOpError(Status.E_PROTO, (
                    f"this link holds layers {spec.start}-{spec.end} of "
                    f"{os.path.basename(spec.path)}; {what}"))
            if entry.segment.stopped:
                with self._lock:
                    link.models.pop(mid, None)
                self._leave(link, mid, entry)
                continue
            if entry.draining:
                raise SegmentOpError(Status.E_NO_ROOM, (
                    f"layers {spec.start}-{spec.end} of "
                    f"{os.path.basename(spec.path)} on this Mac are draining "
                    "for a load of its own"))
            _check_msa(spec.path, name, msa)
            _check_settings(settings, spec.model_type, vlm=vlm)
            if kv_bytes != spec.kv_bytes and hasattr(self.pool, "segment_kv_bytes"):
                from gmlx.serve.residency_types import SegmentNoRoom

                try:
                    self.pool.segment_kv_bytes(entry, kv_bytes)
                except SegmentNoRoom as e:
                    raise SegmentOpError(Status.E_NO_ROOM, str(e)) from None
            return self._loaded(req, mid, entry.segment)
        path = self.resolve(identity, name)
        if path is None:
            raise SegmentOpError(Status.E_NOT_FOUND,
                                 f"no copy of {name} with that identity on this Mac")
        coordinates = self._coordinates(s, identity, path)
        if coordinates is not None:
            raise SegmentOpError(Status.E_COORDINATOR, *coordinates)
        _check_msa(path, name, msa)
        spec = _spec(path, identity, start, end, kv_bytes, vlm=vlm, rope=rope,
                     tables=tables, dtype=dtype)
        spec.msa = msa
        _check_settings(settings, spec.model_type, vlm=vlm)
        entry = self._acquire(s, req, spec)
        linked = False
        attaching = (self.pool.segment_attaching(entry, acquired=True)
                     if hasattr(self.pool, "segment_attaching")
                     else contextlib.nullcontext())
        try:
            with attaching:
                host = entry.segment
                if kv_bytes != host.spec.kv_bytes and hasattr(self.pool, "segment_kv_bytes"):
                    from gmlx.serve.residency_types import SegmentNoRoom

                    try:
                        self.pool.segment_kv_bytes(entry, kv_bytes)
                    except SegmentNoRoom as e:
                        raise SegmentOpError(Status.E_NO_ROOM, str(e)) from None
                with self._lock:
                    with host._lock:
                        if host.stopped:
                            raise SegmentOpError(Status.E_EVICTED,
                                                 "the segment was evicted from this Mac")
                        host.count_rows = lambda d, e=entry: self.pool.segment_rows(e, d)
                        host.on_evicted = self._evicted
                        host.on_stopped = lambda e=entry: self._gone(e)
                    mid = link.next_model
                    link.next_model += 1
                    link.models[mid] = entry
                self.pool.segment_link(entry, 1, self.keep_s)
                linked = True
        finally:
            if not linked:
                self.pool.segment_link(entry, 0, self.keep_s)
            self.pool.release(entry)
        return self._loaded(req, mid, entry.segment)

    def _coordinates(self, s, identity: str, path: str) -> tuple[str, dict] | None:
        """Why this Mac answers a LOAD of the GGUF of ``identity``, here at
        ``path``, from the peer of ``s`` E_COORDINATOR, with the reply's
        meta, or None: it coordinates a split of that GGUF or serves it
        whole, from any path and under any name, or it claims it for a
        split of its own (``Splits.answer_load``), so of two Macs that
        start at once the lower node id coordinates. A whole load made on
        giving way to the peer (``gave_way_to``) does not turn it away."""
        from gmlx.serve.residency_types import _WORKER_KINDS, SEGMENT_KIND

        from .identity import file_identity

        hello = s.hello or {}
        node = s.peer.node_id if s.peer is not None else hello.get("node_id")
        peer = s.peer.name if s.peer is not None else hello.get("name")
        name = os.path.basename(path)
        real = os.path.realpath(path)
        size = _file_size(real)
        for e in list(self.pool.figures.entries):
            if e.kind in _WORKER_KINDS or e.kind == SEGMENT_KIND or e.draining:
                continue
            if e.split is None and node and e.gave_way_to == str(node):
                continue
            theirs = os.path.realpath(str(e.model_path))
            if theirs != real and (_file_size(theirs) != size
                                   or file_identity(str(e.model_path)) != identity):
                continue
            return (f"coordinates a split of {name}" if e.split is not None
                    else f"serves {name} whole"), {}
        splits = getattr(self.pool, "splits", None)
        if splits is None:
            return None
        return splits.answer_load(identity, name, node, peer)

    @staticmethod
    def _loaded(req: Frame, mid: int, host: SegmentHost) -> Frame:
        # one_row_prefill: the serve gate's question on this segment's
        # caches, which the coordinator's stand-ins answer with.
        spec = host.spec
        reply = req.reply(meta={"model": mid, "start": spec.start, "end": spec.end,
                                "weight_bytes": spec.weight_bytes,
                                "kv_bytes": spec.kv_bytes,
                                "one_row_prefill": bool(host.one_row_prefill)})
        reply.model = mid
        return reply

    def _acquire(self, s, req: Frame, spec: SegmentSpec):
        """The pool's entry for ``spec``, built on a thread of its own while
        this one sends a CONTINUE every CONTINUE_EVERY_S. A load that
        lands after the link dropped is left to the pool's idle TTL."""
        from gmlx.serve.residency_types import SEGMENT_KIND

        done = threading.Event()
        box: dict = {}
        use_attaching = hasattr(self.pool, "segment_attaching")

        def run() -> None:
            try:
                kw: dict = {"cache_key_extra": spec.pool_key, "build_spec": spec}
                if use_attaching:
                    kw["attaching"] = True
                box["entry"] = self.pool.acquire(
                    spec.path, None, SEGMENT_KIND, **kw)
            except BaseException as e:  # noqa: BLE001 - to the LOAD
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=run, daemon=True,
                         name=f"gmlx-segment-load-{spec.start}-{spec.end}").start()
        stall = self.listener.timeouts.timeout_s
        try:
            if req.has(Flag.NO_REPLY):
                done.wait()
            else:
                while not done.wait(CONTINUE_EVERY_S):
                    s.conn.send(protocol.continue_frame(req, spec.progress.state,
                                                        spec.progress.nbytes,
                                                        flags=self._reply_flags(s)),
                                deadline=None, stall_s=stall)
        except BaseException:
            done.wait()
            entry = box.get("entry")
            if entry is not None:
                if use_attaching:
                    with self.pool.segment_attaching(entry, acquired=True):
                        pass
                self.pool.segment_link(entry, 0, self.keep_s)
                self.pool.release(entry)
            raise
        error = box.get("error")
        if error is not None:
            raise _refusal(error, spec) from error
        return box["entry"]

    def _unload(self, s, req: Frame) -> Frame:
        link = self._link(s)
        with self._lock:
            entry = link.models.pop(req.model, None)
        if entry is None:
            raise SegmentOpError(Status.E_NOT_FOUND, f"no segment {req.model} on this link")
        self._leave(link, req.model, entry)
        # The teardown waits for the build lock: off this thread, so the
        # reply never waits behind a load of this Mac's own.
        threading.Thread(target=self._unload_segment, args=(entry,), daemon=True,
                         name=f"gmlx-segment-unload-{entry.segment.spec.start}-"
                              f"{entry.segment.spec.end}").start()
        return req.reply()

    def _unload_segment(self, entry) -> None:
        """The pool's unload of ``entry``, on a thread of its own. A
        teardown that fails logged its traceback; this adds one line."""
        try:
            self.pool.unload_segment(entry)
        except Exception as e:  # noqa: BLE001 - the thread's end
            spec = entry.segment.spec
            _log.warning("cluster: the unload of layers %d-%d of %s failed: %s",
                         spec.start, spec.end, os.path.basename(spec.path), e)

    def _leave(self, link: _Link, mid: int, entry) -> None:
        """Free the caches ``link`` made on segment ``mid`` and let go of
        it."""
        mine = [h for h, m in link.handles.items() if m == mid]
        for h in mine:
            del link.handles[h]
        host = entry.segment
        try:
            host.call(lambda: host.free(mine))
        except SegmentGone:
            pass
        self.pool.segment_link(entry, -1, self.keep_s)

    def _gone(self, entry) -> None:
        """The segment of ``entry`` stopped, evicted or drained for a load
        of this Mac's own or ended on an error: hang up each link that
        still holds it, so its coordinator sees the link end before its
        next request, not at a failed op of it. Runs on the segment's
        thread; each connection's own thread then ends its session."""
        with self._lock:
            held = [s for s, link in self._links.items()
                    if any(e is entry for e in link.models.values())]
        for s in held:
            try:
                s.conn.hang_up()
            except Exception:  # noqa: BLE001 - the link ends at its next op
                _log.debug("cluster: a link of a stopped segment did not hang up",
                           exc_info=True)

    def _end(self, s) -> None:
        """A connection ended: free its caches. Its segments stay loaded
        for ``keep_s`` once no link holds them."""
        with self._lock:
            link = self._links.pop(s, None)
            models = list(link.models.items()) if link is not None else []
            if link is not None:
                link.models.clear()
        if link is None:
            return
        for mid, entry in models:
            self._leave(link, mid, entry)

    # The cache ops.

    def _cache(self, s, req: Frame) -> Frame | None:
        op = Op(req.op)
        meta = req.meta or {}
        link = self._link(s)
        handles = _handles(req, meta)
        if op == Op.CACHE_FREE:
            if not req.has(Flag.NO_REPLY):
                raise SegmentOpError(Status.E_PROTO, "CACHE_FREE is sent NO_REPLY")
            by_host: dict = {}
            with self._lock:
                for h in handles:
                    mid = link.handles.pop(h, None)
                    entry = link.models.get(mid) if mid is not None else None
                    if entry is not None and handle_ok(h, s.epoch):
                        by_host.setdefault(entry.segment, []).append(h)
            for host, batch in by_host.items():
                try:
                    host.call(lambda batch=batch, host=host: host.op(op, batch, {}, None))
                except SegmentGone:
                    pass
            return None
        if op == Op.CACHE_MAKE and handles:
            raise SegmentOpError(Status.E_PROTO, "CACHE_MAKE names no handle")
        if (op in _ONE and len(handles) != 1) or (op == Op.CACHE_EXTEND and len(handles) != 2) \
                or (op == Op.CACHE_MERGE and not handles):
            raise SegmentOpError(Status.E_PROTO,
                                 f"{protocol.op_name(op)} names {len(handles)} handles")
        for h in handles:
            if not handle_ok(h, s.epoch):
                raise SegmentOpError(Status.E_STALE, f"cache {h:#x} is of an earlier link")
        mids = {link.handles.get(h) for h in handles}
        if None in mids or len(mids) > 1 or (req.model and mids and req.model not in mids):
            raise SegmentOpError(Status.E_NOT_FOUND, "no such cache on this link")
        mid = req.model or (mids.pop() if mids else 0)
        with self._lock:
            entry = link.models.get(mid)
        if entry is None:
            raise SegmentOpError(Status.E_NOT_FOUND, f"no segment {mid} on this link")
        host = entry.segment
        if host.stopped:
            raise SegmentOpError(Status.E_EVICTED, "the segment was evicted from this Mac")
        is_snapshot = op == Op.CACHE_CLONE and bool(meta.get("snapshot"))
        if op in _MAKES and len(link.handles) >= MAX_HANDLES_PER_LINK:
            with self._lock:
                evicted = set(link.evicted)
            active = sum(1 for h in link.handles if h not in evicted)
            if active >= MAX_HANDLES_PER_LINK and not (is_snapshot and host.handles > host.live):
                raise SegmentOpError(Status.E_NO_ROOM,
                                     f"this link already holds {MAX_HANDLES_PER_LINK} caches")
        new = protocol.make_handle(s.epoch, self._next_id()) if op in _MAKES else None
        # An op that may leave a live cache holds the segment until its
        # count lands, so no evictor takes it in between.
        hold = not (op == Op.CACHE_CLONE and meta.get("snapshot")) and op != Op.CACHE_TRIM
        if hold and not self.pool.segment_rows(entry, 1):
            raise SegmentOpError(Status.E_EVICTED, "the segment was evicted from this Mac")
        try:
            out = host.call(lambda: host.op(op, handles, meta, new), phase=_phase(meta))
        except SegmentGone:
            raise SegmentOpError(Status.E_EVICTED,
                                 "the segment was evicted from this Mac") from None
        except SegmentOpError:
            raise
        except Exception as e:
            raise _op_failure(op, e) from e
        finally:
            if hold:
                self.pool.segment_rows(entry, -1)
        if new is not None:
            link.handles[new] = mid
        if isinstance(out, dict):
            hb = _headroom()
            extra = {
                "live_bytes": host.live_bytes,
                "snapshots_ready_bytes": self._snapshot_bytes(),
            }
            if hb is not None and "headroom_bytes" not in out:
                extra["headroom_bytes"] = hb
            out = {**out, **extra}
        return req.reply(meta=out, handle=new if new is not None else req.handle)

    def _snapshot_bytes(self) -> int:
        fn = getattr(self.pool, "snapshot_bytes", None)
        if not callable(fn):
            return 0
        try:
            got = fn()
            return max(0, int(got)) if isinstance(got, (int, float)) else 0
        except Exception:  # noqa: BLE001 - advisory reply field
            return 0

    # FORWARD.

    def _forward(self, s, req: Frame) -> Frame:
        """Run the segment the request's model names on its hidden state,
        against the cache its handle names (none for 0), on the segment's
        thread. A forward that runs past CONTINUE_EVERY_S sends CONTINUE
        frames in state ``running``. The reply carries the hidden state,
        the carry, the cache's ``size`` and ``bytes``, this Mac's memory
        report and the run's times."""
        from gmlx.memory.reclaim import node_memory_report

        t_recv = time.monotonic_ns()
        link = self._link(s)
        with self._lock:
            entry = link.models.get(req.model)
        if entry is None:
            raise SegmentOpError(Status.E_NOT_FOUND, f"no segment {req.model} on this link")
        host = entry.segment
        if host.stopped:
            raise SegmentOpError(Status.E_EVICTED, "the segment was evicted from this Mac")
        handle = int(req.handle)
        if handle:
            if not handle_ok(handle, s.epoch):
                raise SegmentOpError(Status.E_STALE, f"cache {handle:#x} is of an earlier link")
            if link.handles.get(handle) != req.model:
                raise SegmentOpError(Status.E_NOT_FOUND, "no such cache on this link")
        phase = _phase(req.meta or {})
        stall = self.listener.timeouts.timeout_s

        def tick() -> None:
            s.conn.send(protocol.continue_frame(req, protocol.STATE_RUNNING, 0,
                                                flags=self._reply_flags(s)),
                        deadline=None, stall_s=stall)
        if not self.pool.segment_rows(entry, 1):
            raise SegmentOpError(Status.E_EVICTED, "the segment was evicted from this Mac")
        try:
            job = host.run(lambda: host.forward(handle, req.tensors, int(req.aux)),
                           phase=phase, tick=None if req.has(Flag.NO_REPLY) else tick)
        except SegmentGone:
            raise SegmentOpError(Status.E_EVICTED,
                                 "the segment was evicted from this Mac") from None
        except (SegmentOpError, ClusterLinkError):
            # A link that drops mid-forward, or a ClusterProtocolError raised by
            # an adapter's carry checks, ends its session and logs one line.
            raise
        except Exception as e:
            raise _op_failure(Op.FORWARD, e) from e
        finally:
            self.pool.segment_rows(entry, -1)
        out, meta = job.result
        report = node_memory_report()
        meta = {**meta, "headroom_bytes": report["headroom_bytes"],
                "live_bytes": host.live_bytes,
                "snapshots_ready_bytes": self._snapshot_bytes()}
        hidden = out[0]
        stats = protocol.Stats(
            t_recv_ns=t_recv, compute_ns=job.ended_ns - job.started_ns,
            queue_ns=job.started_ns - job.queued_ns,
            headroom_bytes=max(0, int(report["headroom_bytes"] or 0)),
            cache_bytes=host.cache_bytes, wired_bytes=max(0, int(report["wired_bytes"] or 0)),
            tokens=hidden.shape[1] if len(hidden.shape) > 1 else 0,
            rows=hidden.shape[0] if hidden.shape else 0)
        stats.t_send_ns = time.monotonic_ns()
        return req.reply(meta=meta, stats=stats, tensors=out)

    def _next_id(self) -> int:
        with self._lock:
            return next(self._ids)

    # STAT.

    def stat(self) -> tuple[dict, protocol.Stats]:
        """The segments this Mac holds for others, and their KV bytes in
        the stats block, and whether this Mac coordinates splits
        (``coordinate``). A segment's caches are as of its last op; its
        links and whether it drains are as they are now."""
        from gmlx.serve.residency_types import SEGMENT_KIND

        segments = []
        for e in self.pool.figures.entries:
            host = e.segment
            if e.kind != SEGMENT_KIND or host is None:
                continue
            spec = host.spec
            segments.append({
                "identity": spec.identity, "file": os.path.basename(spec.path),
                "start": spec.start, "end": spec.end,
                "weight_bytes": spec.weight_bytes, "kv_bytes": spec.kv_bytes,
                "cache_bytes": host.cache_bytes, "handles": host.handles,
                "live": host.live, "links": host.links, "draining": bool(e.draining)})
        offer_fn = getattr(self.pool, "peer_offer_bytes", None)
        offer_bytes = offer_fn() if callable(offer_fn) else None
        return ({"segments": segments, "coordinate": self.coordinate,
                 "offer_bytes": offer_bytes},
                protocol.Stats(cache_bytes=sum(s["cache_bytes"] for s in segments)))


def handle_ok(handle: int, epoch: int) -> bool:
    """Whether ``handle`` was made on the link of ``epoch``."""
    return protocol.handle_epoch(handle) == epoch & 0xFFFF


def _handles(req: Frame, meta: dict) -> list[int]:
    """The handles an op names: meta ``handles``, else the header's."""
    hs = meta.get("handles")
    if hs is None:
        return [req.handle] if req.handle else []
    out = _ints(hs)
    if any(h <= 0 or h >= 1 << 64 for h in out):
        raise SegmentOpError(Status.E_PROTO, "a handle is a positive 64-bit integer")
    return out


def _load_meta(meta: dict) -> tuple[str, str, int, int, int, dict]:
    identity, name = meta.get("identity"), meta.get("file")
    if not isinstance(identity, str) or not _HEX64.fullmatch(identity):
        raise SegmentOpError(Status.E_PROTO, "LOAD names the identity of a GGUF")
    if not isinstance(name, str) or not name:
        raise SegmentOpError(Status.E_PROTO, "LOAD names a file")
    settings = meta.get("settings", {})
    if not isinstance(settings, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in settings.items()):
        raise SegmentOpError(Status.E_PROTO, "LOAD's settings map names to strings")
    start, end, kv = _int(meta, "start"), _int(meta, "end"), _int(meta, "kv_bytes")
    return identity, name, start, end, kv, settings


def _check_kv_bytes(kv_bytes: int) -> None:
    """Refuse, E_NO_ROOM, a LOAD that names more KV room than this Mac has
    memory: no plan fits it, and the pool would book it where it has no
    byte budget."""
    from .identity import ram_bytes

    ram = ram_bytes()
    if ram and kv_bytes > ram:
        shown = (f"{kv_bytes / 1e9:.1f} GB" if kv_bytes.bit_length() <= 63
                 else "more than 2^63 bytes")
        raise SegmentOpError(Status.E_NO_ROOM, (
            f"the LOAD names {shown} of KV room, more than this Mac's "
            f"{ram / 1e9:.1f} GB of memory"))


def _check_settings(theirs: dict, model_type: str, vlm: dict | None = None) -> None:
    """Refuse a LOAD whose coordinator's settings for ``model_type`` differ
    from this Mac's own, naming both."""
    from .contract import adapter_for

    if vlm is not None:
        from .vision import vision_adapter

        adapter = vision_adapter(vlm["model_type"], vlm["config"])
    else:
        adapter = adapter_for(model_type)
    mine = adapter.settings() if adapter is not None else {}
    for k in sorted(set(mine) | set(theirs)):
        if mine.get(k) != theirs.get(k):
            raise SegmentOpError(Status.E_REFUSED, (
                f"{k} is {theirs.get(k, 'unset')} on the coordinator and "
                f"{mine.get(k, 'unset')} on this Mac"))


def _vlm_meta(meta: dict) -> dict | None:
    """A LOAD's ``vlm``: the container type, which a split covers, and its
    config, or None for a text model's layers."""
    from .vision import COVERED

    vlm = meta.get("vlm")
    if vlm is None:
        return None
    kind = vlm.get("model_type") if isinstance(vlm, dict) else None
    config = vlm.get("config") if isinstance(vlm, dict) else None
    if not isinstance(kind, str) or not isinstance(config, dict) \
            or config.get("model_type") != kind:
        raise SegmentOpError(Status.E_PROTO, "a LOAD's vlm names a model type and its config")
    if kind not in COVERED:
        raise SegmentOpError(Status.E_REFUSED, f"a {kind} model is not split with its mmproj")
    return {"model_type": kind, "config": config}


def _rope_meta(meta: dict) -> dict | None:
    """A LOAD's ``rope``: the rope options of the load, in the keys of a
    config's ``rope_scaling`` block, or None. Options that are not valid
    ones are refused."""
    rope = meta.get("rope")
    if rope is None:
        return None
    if not isinstance(rope, dict) or not rope:
        raise SegmentOpError(Status.E_PROTO, "a LOAD's rope is a mapping of rope options")
    try:
        _override(rope)
    except (TypeError, ValueError) as e:
        raise SegmentOpError(Status.E_REFUSED, f"the LOAD's rope options: {e}") from None
    return dict(rope)


def _msa_meta(meta: dict) -> dict | None:
    """A LOAD's ``msa`` (``hop.msa_block``): how the coordinator's load
    runs the sparse attention of a model whose indexer may come from a
    sidecar, or None."""
    msa = meta.get("msa")
    if msa is None:
        return None
    if not (isinstance(msa, dict) and set(msa) == {"dense", "sidecar", "file"}
            and isinstance(msa["dense"], bool)
            and (msa["sidecar"] is None or (isinstance(msa["sidecar"], str)
                                            and _HEX64.fullmatch(msa["sidecar"])))
            and (msa["file"] is None) == (msa["sidecar"] is None)
            and (msa["file"] is None or isinstance(msa["file"], str))):
        raise SegmentOpError(Status.E_PROTO, (
            "a LOAD's msa names whether its attention runs dense and the identity and file "
            "name of its indexer sidecar"))
    return dict(msa)


def _tables_meta(meta: dict) -> str | None:
    """A LOAD's ``tables`` (``hop.tables_block``): the table setting the
    coordinator priced the layers under, or None."""
    from .hop import TABLE_SETTINGS

    tables = meta.get("tables")
    if tables is None:
        return None
    if tables not in TABLE_SETTINGS:
        raise SegmentOpError(Status.E_PROTO, (
            f"a LOAD's tables is one of {', '.join(map(repr, TABLE_SETTINGS))}, "
            f"not {tables!r}"))
    return tables


def _dtype_meta(meta: dict) -> str | None:
    """A LOAD's ``dtype`` (``hop.dtype_block``): the coordinator's concrete
    activation dtype, or None."""
    from .hop import ACTIVATION_DTYPES

    dtype = meta.get("dtype")
    if dtype is None:
        return None
    if dtype not in ACTIVATION_DTYPES:
        raise SegmentOpError(Status.E_PROTO, (
            f"a LOAD's dtype is one of {', '.join(map(repr, ACTIVATION_DTYPES))}, "
            f"not {dtype!r}"))
    return dtype


def _msa_words(msa: dict | None) -> str:
    if msa is None:
        return "no MSA settings"
    if msa["dense"]:
        return "dense attention (GMLX_MSA_DISABLE=1)"
    if msa["sidecar"] is None:
        return "no indexer sidecar"
    return f"the indexer sidecar {msa['file']} ({msa['sidecar'][:12]})"


def _check_msa(path: str, name: str, theirs: dict | None) -> None:
    """Refuse a LOAD whose coordinator runs the sparse attention of the
    model other than a load of this Mac's copy at ``path`` would: another
    indexer sidecar, or none, or dense where this one is not. Each Mac
    merges the sidecar it finds beside its own copy, under its own
    GMLX_INDEXER_SIDECAR and GMLX_MSA_DISABLE, and one split must run one
    attention on every Mac. The sidecar goes by its identity: each Mac
    may name its copy as it likes, and the names show only in the
    refusal. A LOAD with no ``msa`` reads nothing here."""
    from .hop import msa_block

    if theirs is None:
        # Linked Macs run the same gmlx source (identity.version_refusal),
        # whose coordinator sends msa for each architecture that may take
        # a sidecar, and the identity is of the same GGUF: this copy takes
        # none either.
        return
    try:
        mine = msa_block(path)
    except (OSError, ValueError) as e:
        raise SegmentOpError(Status.E_REFUSED, (
            f"the indexer sidecar of {name} on this Mac: {e}")) from None

    def runs(msa: dict | None):
        return None if msa is None else (msa["dense"], msa["sidecar"])

    if runs(mine) != runs(theirs):
        raise SegmentOpError(Status.E_REFUSED, (
            f"the coordinator runs {name} with {_msa_words(theirs)}, and this Mac would run "
            f"it with {_msa_words(mine)}: give both the same indexer sidecar beside the model "
            "and the same GMLX_INDEXER_SIDECAR and GMLX_MSA_DISABLE"))


def _override(rope: dict | None):
    from gmlx.load.rope_scaling import RopeOverride

    return None if rope is None else RopeOverride.from_config(rope)


def _variant(vlm: dict | None, rope: dict | None, tables: str | None = None,
             dtype: str | None = None) -> str | None:
    if vlm is None and rope is None and tables is None and dtype is None:
        return None
    import hashlib
    import json

    doc = {"vlm": vlm and vlm["config"], "rope": rope}
    if tables is not None:
        doc["tables"] = tables
    if dtype is not None:
        doc["dtype"] = dtype
    text = json.dumps(doc, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# The text config's fields that fix the shapes and the rotation of a
# language model's layers, which a carried config and this Mac's copy of
# the GGUF agree on. The rope options are checked apart.
_GEOMETRY = ("hidden_size", "num_hidden_layers", "num_attention_heads",
             "num_key_value_heads", "vocab_size", "head_dim", "rope_theta")
_STRUCTURAL = ("rms_norm_eps", "tie_word_embeddings", "attention_bias",
               "layer_types", "sliding_window", "intermediate_size",
               "moe_intermediate_size", "num_experts")
_FLOAT_KEYS = frozenset({"rope_theta", "rms_norm_eps"})


def _same_config_value(key: str, theirs, mine) -> bool:
    if theirs is None:
        return False
    if key in _FLOAT_KEYS:
        if isinstance(theirs, bool) or not isinstance(theirs, (int, float)):
            return False
        return math.isclose(float(theirs), float(mine), rel_tol=1e-9, abs_tol=0.0)
    if isinstance(mine, bool):
        return isinstance(theirs, bool) and theirs is mine
    if isinstance(theirs, bool):
        return False
    return theirs == mine


def _mrope_section(text: dict):
    """The M-RoPE axis widths a text config carries, where its family
    keeps them, or None."""
    for holder in (text, text.get("rope_scaling"), text.get("rope_parameters")):
        if isinstance(holder, dict) and holder.get("mrope_section") is not None:
            return holder["mrope_section"]
    return None


def _own_mrope(path: str, model_type: str) -> list | None:
    """The M-RoPE axis widths a ``model_type`` config built from this Mac's
    copy of the GGUF carries, from its header's ``rope.dimension_sections``
    as the loader reads them: Qwen3-VL takes the first three, others drop
    the unused axes. None when the header has none."""
    from gmlx.commands.tool_preflight import _shards
    from gmlx.load.headerscan import scan_gguf

    from .vision import QWEN3_VL

    kv = scan_gguf(_shards(path)[0], include_tensors=False).kv
    sections = kv.get(f"{kv.get('general.architecture') or ''}.rope.dimension_sections")
    if sections is None:
        return None
    sections = [int(s) for s in sections]
    return sections[:3] if model_type == QWEN3_VL else [s for s in sections if s > 0]


def _check_carried(path: str, vlm: dict, rope: dict | None) -> None:
    """Refuse a carried config whose text config this Mac's copy of the
    GGUF does not make: another geometry, head width, rope base or M-RoPE
    axes, or another rope than the LOAD's options give here."""
    from gmlx.commands.tool_preflight import _synth_config
    from gmlx.load import rope_scaling as rs

    from .vision import covered, text_config_of

    text = text_config_of(vlm["config"])
    if not isinstance(text, dict):
        raise ValueError(f"the {vlm['model_type']} config of the LOAD has no text config")
    own = _synth_config(path)
    if not isinstance(own, dict) or not own:
        raise ValueError(f"this Mac's copy of the GGUF has no config to verify "
                         f"{vlm['model_type']}")
    own_type = own.get("model_type")
    if not covered(vlm["model_type"], own_type):
        raise ValueError(f"the {vlm['model_type']} config of the LOAD does not match "
                         f"this Mac's {own_type!r} GGUF")
    if own.get("num_hidden_layers") is None:
        raise ValueError(f"this Mac's copy of the GGUF has no num_hidden_layers to verify "
                         f"{vlm['model_type']}")
    for key in (*_GEOMETRY, *_STRUCTURAL):
        theirs, mine = text.get(key), own.get(key)
        if mine is not None and not _same_config_value(key, theirs, mine):
            raise ValueError(f"the {vlm['model_type']} config of the LOAD has {key} "
                             f"{theirs!r}, and this Mac's copy of the GGUF has {mine!r}")
    theirs = _mrope_section(text)
    mine = _own_mrope(path, vlm["model_type"])
    if mine is not None:
        try:
            same = theirs is not None and [int(s) for s in theirs] == mine
        except (TypeError, ValueError):
            same = False
        if not same:
            raise ValueError(f"the {vlm['model_type']} config of the LOAD has mrope_section "
                             f"{theirs!r}, and this Mac's copy of the GGUF has {mine!r}")
    want = rs.resolve_file(path, _override(rope)).identity()
    if rs.from_config(text).identity() != want:
        raise ValueError(f"the {vlm['model_type']} config of the LOAD rotates as "
                         f"{rs.from_config(text).describe()}, and its rope options give "
                         f"{rs.resolve_file(path, _override(rope)).describe()} here")


# The keys of a tower's config that count its layers.
_TOWER_LAYERS = ("depth", "num_hidden_layers", "encoder_layers", "num_layers")
# Tower sub-dicts and their layer-count keys per covered VLM container type,
# pinned to 1 even when omitted so defaults never build full towers pre-gate.
_TOWER_PINS: dict[str, tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]] = {
    "qwen3_vl": ((("vision_config",), ("depth",)),),
    "qwen3_omni_moe": (
        (("thinker_config", "vision_config"), ("depth",)),
        (("thinker_config", "audio_config"), ("encoder_layers", "num_hidden_layers")),
    ),
    "kimi_k25": ((("vision_config",), ("depth", "num_hidden_layers")),),
    "pixtral": ((("vision_config",), ("num_hidden_layers",)),),
    "llava": ((("vision_config",), ("num_hidden_layers",)),),
    "minimax_m3_vision": ((("vision_config",), ("num_hidden_layers",)),),
}


def _follower_config(model_type: str, config: dict) -> dict:
    """The container config a follower builds its layers from: the
    carried ``config`` with each layer count outside its text config cut
    to one, and no audio output. A follower prunes every tower before its
    weights load, so this builds the same language model, and a tower
    depth the coordinator names costs no build here. The deepstack layers,
    which a tower's config names and the coordinator holds, are kept."""
    from .vision import QWEN3_OMNI, _deepstack_count, text_config_of

    out = copy.deepcopy(config)
    text = text_config_of(out)

    def cut(node) -> None:
        if node is text:
            return
        if isinstance(node, dict):
            for k in _TOWER_LAYERS:
                v = node.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v > 1:
                    node[k] = 1
            for v in node.values():
                cut(v)
        elif isinstance(node, list):
            for v in node:
                cut(v)
    cut(out)
    for path_keys, layer_keys in _TOWER_PINS.get(model_type, ()):
        cur = out
        for pkey in path_keys:
            nxt = cur.get(pkey)
            if nxt is None:
                nxt = {}
                cur[pkey] = nxt
            elif not isinstance(nxt, dict):
                raise ValueError(f"the {model_type} config of the LOAD has non-mapping {pkey}")
            cur = nxt
        for lkey in layer_keys:
            cur[lkey] = 1
    if model_type == QWEN3_OMNI:
        out["enable_audio_output"] = False
        thinker = out.get("thinker_config")
        if not isinstance(thinker, dict):
            raise ValueError(f"the {model_type} config of the LOAD has non-mapping thinker_config")
        # AudioModel eagerly allocates a NumPy (max_source_positions, d_model)
        # sinusoid table on construction, before the residency gate runs. The
        # follower drops the audio tower right after build_vlm_model, so replace
        # audio_config with a fixed tiny dummy (even d_model >= 4 to avoid
        # zero division in SinusoidsPositionEmbedding).
        thinker["audio_config"] = {
            "model_type": "qwen3_omni_moe_audio_encoder",
            "d_model": 4,
            "encoder_layers": 1,
            "encoder_attention_heads": 1,
            "encoder_ffn_dim": 4,
            "num_hidden_layers": 1,
            "num_mel_bins": 8,
            "output_dim": 4,
            "downsample_hidden_size": 4,
            "activation_function": "gelu",
            "conv_chunksize": 4,
            "n_window": 2,
            "n_window_infer": 4,
            "max_source_positions": 4,
        }
        # ModelConfig.from_dict still parses talker_config and code2wav_config
        # when enable_audio_output is False, and TalkerConfig's TextConfig has
        # 15 required fields. Supply a tiny dummy from the verified thinker text
        # config so ModelConfig parses cleanly while Model.__init__ skips
        # instantiating talker and code2wav.
        out["talker_config"] = (
            {
                "text_config": copy.deepcopy(text),
                "num_code_groups": 1,
                "code_predictor_config": {
                    "num_hidden_layers": 1,
                    "num_code_groups": 1,
                    "layer_types": ["full_attention"],
                },
            }
            if isinstance(text, dict) else {}
        )
        out["code2wav_config"] = {}
    elif "enable_audio_output" in out:
        out["enable_audio_output"] = False
    layers = text.get("num_hidden_layers") if isinstance(text, dict) else None
    deep = _deepstack_count((out.get("thinker_config") or {}) if model_type == QWEN3_OMNI
                            else out)
    if isinstance(layers, int) and deep >= layers:
        raise ValueError(f"the {model_type} config of the LOAD names {deep} deepstack "
                         f"layers for a language model of {layers}")
    return out


def _spec(path: str, identity: str, start: int, end: int, kv_bytes: int, *,
          vlm: dict | None = None, rope: dict | None = None,
          tables: str | None = None, dtype: str | None = None) -> SegmentSpec:
    """The spec of layers ``[start, end)`` of the GGUF at ``path``, from its
    headers, or with ``vlm`` of the language model its config builds, under
    the rope options ``rope``. A range that is no segment of it, layer 0
    on a ``coordinator_first_only`` model, a carried config this
    copy of the GGUF does not make, and options its architecture does not
    take are refused. ``tables`` is the table setting the layers are
    priced under, None this Mac's own."""
    from gmlx.commands.tool_preflight import _shards
    from gmlx.load import rope_scaling as rs

    from .placement import model_spec
    from .segment import _ranges, held_bytes

    try:
        if rope is not None:
            rs.require_wired(_arch(path), _override(rope))
        if vlm is not None:
            from .vision import VisionSplit, spec_of

            try:
                _check_carried(path, vlm, rope)
                vlm = {**vlm, "build": _follower_config(vlm["model_type"], vlm["config"])}
                model_type, cspec = spec_of(VisionSplit("", vlm["model_type"], vlm["build"]))
            except (ClusterRefusal, ValueError):
                raise
            except Exception as e:  # noqa: BLE001 - a config that does not build
                raise ValueError(f"the {vlm['model_type']} config of the LOAD does not "
                                 f"build: {e!r}") from None
        else:
            model_type, cspec = model_spec(path)
        seg = Segment.of(cspec, start, end, coordinator=False)
        if seg.start == 0 and cspec.coordinator_first_only:
            raise SegmentOpError(
                Status.E_REFUSED,
                cspec.coordinator_reason or "layer 0 stays on the coordinator",
            )
        # A range that starts or ends inside the layers a split keeps
        # together, a VLM's deepstack layers among them, is no segment.
        if (start != 0 and start not in cspec.cuts) or (
                end != cspec.n_layers and end not in cspec.cuts):
            raise ValueError(f"layers {start}-{end} are no segment of this model: its "
                             f"cuts are {_ranges(cspec.cuts)}")
    except (ClusterRefusal, ValueError, NotImplementedError) as e:
        raise SegmentOpError(Status.E_REFUSED, str(e)) from None
    spec = SegmentSpec(path=path, identity=identity, segment=seg, model_type=model_type,
                       weight_bytes=0, kv_bytes=kv_bytes, vlm=vlm, rope=rope,
                       tables=tables, dtype=dtype)
    spec.weight_bytes = held_bytes(_shards(path), seg, env=spec.env)
    spec.kv_rates = _kv_rates(path, seg)
    return spec


def _arch(path: str) -> str:
    """The architecture the header of the GGUF at ``path`` names."""
    from gmlx.commands.tool_preflight import _shards
    from gmlx.load.headerscan import scan_gguf

    return str(scan_gguf(_shards(path)[0], include_tensors=False).kv.get(
        "general.architecture") or "")


def _refusal(error: BaseException, spec: SegmentSpec) -> SegmentOpError:
    """A failed LOAD's answer: E_NO_ROOM for a segment this Mac has no room
    for, E_REFUSED for one it does not split, else E_INTERNAL."""
    from gmlx.memory.policy import LoadDeferred
    from gmlx.serve.residency_types import SegmentNoRoom

    what = f"layers {spec.start}-{spec.end} of {os.path.basename(spec.path)}"
    if isinstance(error, (SegmentNoRoom, LoadDeferred)):
        return SegmentOpError(Status.E_NO_ROOM, f"{what}: {error}")
    if isinstance(error, (ClusterRefusal, NotImplementedError)):
        return SegmentOpError(Status.E_REFUSED, f"{what}: {error}")
    _log.warning("cluster: the load of %s failed", what, exc_info=error)
    return SegmentOpError(Status.E_INTERNAL, f"{what} did not load: {error}")


def _op_failure(op: Op, e: Exception) -> SegmentOpError:
    """A failed op's answer: E_MEMORY when this Mac ran out of memory, else
    E_INTERNAL, whose meta says ``command_buffer`` when a command buffer
    failed, so the coordinator treats it as a fault of its own step."""
    from gmlx.serve.tick_guard import is_command_buffer_failure, is_memory_error

    if is_memory_error(e):
        return SegmentOpError(Status.E_MEMORY, f"{protocol.op_name(op)}: {e}")
    _log.warning("cluster: %s failed", protocol.op_name(op), exc_info=e)
    meta = {"command_buffer": True} if is_command_buffer_failure(e) else None
    return SegmentOpError(Status.E_INTERNAL, f"{protocol.op_name(op)} failed: {e}", meta)
