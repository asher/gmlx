"""Run a job on a model's engine thread.

mlx-vlm serves each model from one engine thread. A job rides that
thread's request queue: ``run_on_engine`` queues a request whose inputs
carry the job.

On a diffusion model, which takes requests one at a time, the wrapped
``_generate_diffusion`` runs the job in place of a generation. The job owns
the model for its duration, and chat requests queue behind it.

On an autoregressive model the job is a step generator that yields after
each forward. The wrapped ``_collect_pending_requests``, which the batch
loop calls between decode steps, takes the job out of the queue and runs
one step per call, so chat keeps decoding while a job runs. The job must
leave the engine as it found it: it never drains cancellations, never
touches the stop tokens and never reseeds the RNG. Each step runs under
the wired limit, the model's prefill command-buffer caps and a text row's
rope position state, and puts the chat rope state back after. An engine cancel for the
job's uid never reaches it, since the batch loop drains that uid and
finds no row; the job's stop event is its only cancel.

The caller waits for the engine to dequeue the job with no deadline, as
chat waits for its generation context. The deadline starts at dequeue and
bounds the job itself. A missed deadline sets the job's stop event, which
the job polls, and raises ``JobTimeout``."""

from __future__ import annotations

import contextlib
import importlib
import itertools
import logging
import queue
import threading
import time
from typing import Any, Callable, Optional

import mlx.core as mx
from gmlx._vendor.mlx_vlm.server import generation as _generation

from gmlx.systemone.reads import Cancelled
from gmlx.upstream.patching import wrapped_with

_JOB_KEY = "_kq_engine_job"
_STEP_JOB_KEY = "_kq_engine_step_job"
_IDLE_JOB_KEY = "_kq_engine_idle_job"
_INSTALLED_FLAG = "_kq_engine_jobs"
_JOBS_ATTR = "_kq_step_jobs"
_IDLE_JOBS_ATTR = "_kq_idle_jobs"
_IDLE_POLL_SLICE_S = 0.25
_DIFFUSION_ATTR = "_kq_engine_is_diffusion"
_ROPE_STATE = ("_position_ids", "_rope_deltas")
_job_ids = itertools.count(1)

_log = logging.getLogger(__name__)


class JobCancelled(Cancelled):
    """The job's stop event was set, or the engine cancelled its uid."""


class JobTimeout(Exception):
    """The job did not finish within its deadline."""


class _JobResult:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class _JobError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException):
        self.exc = exc


class _IdleJob:
    """One-shot callback executed on the engine thread only when active is
    empty and no step jobs are running."""

    __slots__ = ("fn", "rqueue", "lock", "cancelled", "started")

    def __init__(self, fn: Callable[[], Any], rqueue: queue.Queue):
        self.fn = fn
        self.rqueue = rqueue
        self.lock = threading.Lock()
        self.cancelled = False
        self.started = False


def has_live_engine(rg) -> bool:
    """True when ``rg`` has a running engine worker thread with a request
    queue."""
    if rg is None:
        return False
    thread = getattr(rg, "_thread", None)
    reqs = getattr(rg, "requests", None)
    if (thread is None or reqs is None
            or not callable(getattr(thread, "is_alive", None))):
        return False
    return bool(thread.is_alive()) and not bool(getattr(rg, "_stop", False))


def _is_idle_job(item) -> bool:
    raw = getattr(item, "raw_inputs", None)
    return isinstance(raw, dict) and _IDLE_JOB_KEY in raw


def _take_queued_idle(rg) -> list:
    """Pop idle-barrier jobs from ``rg.requests`` without waiting for batch
    capacity."""
    q = rg.requests
    with q.mutex:
        found = [x for x in q.queue if _is_idle_job(x)]
        for x in found:
            q.queue.remove(x)
    return found


def _run_idle_jobs(idle_jobs: list) -> None:
    """Run queued idle-barrier jobs on the engine thread when quiescent."""
    while idle_jobs:
        req = idle_jobs.pop(0)
        ij: _IdleJob = req.raw_inputs[_IDLE_JOB_KEY]
        with ij.lock:
            if ij.cancelled:
                continue
            ij.started = True
        try:
            value = ij.fn()
        except BaseException as exc:  # noqa: BLE001 - forwarded to caller
            ij.rqueue.put(_JobError(exc))
        else:
            ij.rqueue.put(_JobResult(value))


def _fail_idle_jobs(idle_jobs: list, exc: BaseException) -> None:
    while idle_jobs:
        req = idle_jobs.pop(0)
        ij: _IdleJob = req.raw_inputs[_IDLE_JOB_KEY]
        with ij.lock:
            if ij.cancelled:
                continue
        ij.rqueue.put(_JobError(exc))


def _unwrap_idle_item(item, what: str) -> tuple[bool, Any]:
    """Unwrap one queue item from ``run_when_idle``. Returns ``(False, None)``
    for ``GenerationContext`` handshakes (e.g. ``_run_diffusion``) so the
    caller keeps reading until the job result arrives."""
    if isinstance(item, _generation.GenerationContext):
        return False, None
    if isinstance(item, _JobError):
        raise item.exc
    if isinstance(item, BaseException):
        raise item
    if isinstance(item, _JobResult):
        return True, item.value
    raise RuntimeError(f"{what} ended without a result")


def _drain_idle_queue_nowait(rqueue: queue.Queue, what: str) -> tuple[bool, Any]:
    while True:
        try:
            item = rqueue.get_nowait()
        except queue.Empty:
            return False, None
        done, val = _unwrap_idle_item(item, what)
        if done:
            return True, val


def run_when_idle(rg, fn: Callable[[], Any], *, timeout_s: float,
                  what: str = "adapter reload") -> Any:
    """Run ``fn()`` on ``rg``'s engine thread between steps once zero active
    rows and zero step jobs remain, bounded by ``timeout_s``.

    Raises :class:`JobTimeout` if the engine does not become idle before the
    deadline, guaranteeing that ``fn`` will never run after timeout, or
    :class:`RuntimeError` promptly if the engine thread stops before completing
    the job.
    """
    thread = getattr(rg, "_thread", None)
    if threading.current_thread() is thread:
        return fn()
    if isinstance(rg, _generation.ResponseGenerator):
        install_engine_jobs()
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    ready = getattr(rg, "_ready", None)
    if ready is not None and not ready.is_set():
        while not ready.is_set():
            left = deadline - time.monotonic()
            if thread is not None and not thread.is_alive():
                raise RuntimeError("the model engine stopped")
            if left <= 0.0:
                raise JobTimeout(f"{what} did not finish within {timeout_s:g} s")
            ready.wait(timeout=min(left, _IDLE_POLL_SLICE_S))
        load_err = getattr(rg, "_load_error", None)
        if load_err is not None:
            raise load_err
    rqueue: queue.Queue = queue.Queue()
    ij = _IdleJob(fn, rqueue)
    request = _generation.QueuedGenerationRequest(
        rqueue=rqueue,
        raw_inputs={_IDLE_JOB_KEY: ij},
        prompt_tokens=0,
        args=_generation.GenerationArguments(max_tokens=1),
        request_id=f"idle-job-{next(_job_ids)}",
    )
    rg.requests.put(request)
    while True:
        left = deadline - time.monotonic()
        wait_s = min(max(0.0, left), _IDLE_POLL_SLICE_S)
        try:
            item = rqueue.get(timeout=wait_s)
        except queue.Empty:
            if thread is not None and not thread.is_alive():
                done, val = _drain_idle_queue_nowait(rqueue, what)
                if done:
                    return val
                with ij.lock:
                    if not ij.started:
                        ij.cancelled = True
                raise RuntimeError("the model engine stopped") from None
            if time.monotonic() >= deadline:
                with ij.lock:
                    if not ij.started:
                        ij.cancelled = True
                        raise JobTimeout(
                            f"{what} did not finish within {timeout_s:g} s"
                        ) from None
                # The callback already started on the engine thread; wait for it
                # to finish so locks and fences are not dropped mid-swap.
                while True:
                    try:
                        item = rqueue.get(timeout=_IDLE_POLL_SLICE_S)
                    except queue.Empty:
                        if thread is not None and not thread.is_alive():
                            done, val = _drain_idle_queue_nowait(rqueue, what)
                            if done:
                                return val
                            raise RuntimeError(
                                "the model engine stopped") from None
                        continue
                    done, val = _unwrap_idle_item(item, what)
                    if done:
                        return val
            continue
        done, val = _unwrap_idle_item(item, what)
        if done:
            return val


def run_on_engine(rg, job: Callable[[Any, Callable[[], bool]], Any], *,
                  request_id: str, prompt_tokens: int,
                  stop: threading.Event, timeout_s: Optional[float],
                  stepwise: bool = False, what: str = "the decision") -> Any:
    """Run ``job(response_generator, should_stop)`` on ``rg``'s engine
    thread and return its value. With ``stepwise`` the job returns a
    generator for an autoregressive model's engine, and its return value
    is the result. An exception from the job is raised here as itself.
    ``timeout_s`` of ``None`` waits for the job forever. ``what`` names
    the job in its timeout and cancel messages."""
    rg.wait_until_ready()
    rqueue: queue.Queue = queue.Queue()
    request = _generation.QueuedGenerationRequest(
        rqueue=rqueue,
        raw_inputs={_STEP_JOB_KEY if stepwise else _JOB_KEY: (job, stop, what)},
        prompt_tokens=int(prompt_tokens),
        args=_generation.GenerationArguments(max_tokens=1),
        request_id=request_id,
    )
    rg.requests.put(request)
    ctx = rqueue.get()
    if isinstance(ctx, BaseException):
        raise ctx
    try:
        item = rqueue.get(timeout=timeout_s)
    except queue.Empty:
        stop.set()
        raise JobTimeout(
            f"{what} did not finish within {timeout_s:g} s") from None
    if isinstance(item, _JobError):
        raise item.exc
    if isinstance(item, BaseException):
        raise item
    if isinstance(item, _JobResult):
        return item.value
    raise RuntimeError("the engine job ended without a result")


def install_engine_jobs() -> None:
    """Wrap ``ResponseGenerator._generate_diffusion`` so a queued job runs in
    place of a generation, and ``_collect_pending_requests`` so a step job
    runs between batch steps. Idempotent."""
    _install_diffusion_jobs()
    _install_step_jobs()


def _install_diffusion_jobs() -> None:
    cls = _generation.ResponseGenerator
    original = cls._generate_diffusion
    if wrapped_with(original, _INSTALLED_FLAG):
        return

    def _generate_diffusion(self, uid, rqueue, raw_inputs, args, cancelled,
                            log_state=None, apc_semantic_hash=None):
        if isinstance(raw_inputs, dict) and _IDLE_JOB_KEY in raw_inputs:
            ij: _IdleJob = raw_inputs[_IDLE_JOB_KEY]
            with ij.lock:
                if ij.cancelled:
                    return None
                ij.started = True
            try:
                value = ij.fn()
            except BaseException as e:  # noqa: BLE001 - forwarded to caller
                ij.rqueue.put(_JobError(e))
            else:
                ij.rqueue.put(_JobResult(value))
            return None
        entry = raw_inputs.get(_JOB_KEY) if isinstance(raw_inputs, dict) else None
        if entry is None:
            return original(self, uid, rqueue, raw_inputs, args, cancelled,
                            log_state, apc_semantic_hash=apc_semantic_hash)
        job, stop, _ = entry

        def should_stop() -> bool:
            if stop.is_set():
                return True
            cancelled.update(self._drain_cancellations())
            if uid in cancelled:
                cancelled.discard(uid)
                return True
            return False

        if stop.is_set():
            rqueue.put(_JobError(JobCancelled("cancelled before the job ran")))
            return None
        try:
            value = job(self, should_stop)
        except Cancelled as e:
            rqueue.put(_JobError(e if isinstance(e, JobCancelled)
                                 else JobCancelled(str(e))))
        except Exception as e:  # noqa: BLE001 - forwarded to the waiting caller
            rqueue.put(_JobError(e))
        else:
            rqueue.put(_JobResult(value))
        return None

    _generate_diffusion.__dict__[_INSTALLED_FLAG] = True
    _generate_diffusion.__wrapped__ = original  # type: ignore[attr-defined]
    cls._generate_diffusion = _generate_diffusion


class _StepJob:
    __slots__ = ("step", "stop", "rqueue", "what")

    def __init__(self, step, stop: threading.Event, rqueue, what: str):
        self.step = step
        self.stop = stop
        self.rqueue = rqueue
        self.what = what


def _is_step_job(item) -> bool:
    raw = getattr(item, "raw_inputs", None)
    return isinstance(raw, dict) and _STEP_JOB_KEY in raw


def _take_queued(rg) -> list:
    """Step jobs still in the request queue. The batch loop reads nothing
    from the queue while its batch is full, and a job must not wait for a
    free row."""
    q = rg.requests
    with q.mutex:
        found = [x for x in q.queue if _is_step_job(x)]
        for x in found:
            q.queue.remove(x)
    return found


def _rope_holders(model) -> list:
    return [h for h in (model, getattr(model, "language_model", None))
            if h is not None]


def seed_text_rope(model) -> None:
    """Put the rope state of a text row on ``model``: no stored positions
    and zero int32 deltas, on each holder that has the field. A forward
    then numbers its chunk from the cache offset."""
    for holder in _rope_holders(model):
        if hasattr(holder, "_position_ids"):
            holder._position_ids = None
        if hasattr(holder, "_rope_deltas"):
            holder._rope_deltas = mx.zeros((1, 1), dtype=mx.int32)


@contextlib.contextmanager
def _step_scope(model):
    """One job step: the wired limit, the model's prefill command-buffer
    caps, and the rope position state of a text row. A step starts with no
    stored positions and zero deltas, the state a text forward leaves, so
    each chunk is numbered from its cache offset; the chat state is put
    back afterwards."""
    from gmlx.serve import cb_phase

    saved = [(h, name, getattr(h, name)) for h in _rope_holders(model)
             for name in _ROPE_STATE if hasattr(h, name)]
    seed_text_rope(model)
    before = cb_phase.snapshot()
    cb_phase.flip("prefill", model)
    wired: Any = contextlib.nullcontext()
    if model is not None and mx.default_device() == mx.gpu and mx.metal.is_available():
        wired = importlib.import_module("gmlx._vendor.mlx_lm.generate").wired_limit(model)
    try:
        with wired:
            yield
    finally:
        for holder, name, value in saved:
            setattr(holder, name, value)
        cb_phase.restore(before)


def _start(rg, request) -> Optional[_StepJob]:
    job, stop, what = request.raw_inputs[_STEP_JOB_KEY]
    rqueue = request.rqueue
    rg._log_prefill_started(request, backend="decision")
    # A negative uid never names a batch row.
    rqueue.put(_generation.GenerationContext(
        uid=-next(_job_ids), prompt_tokens=request.prompt_tokens))
    if stop.is_set():
        rqueue.put(_JobError(JobCancelled("cancelled before the job ran")))
        return None
    try:
        return _StepJob(job(rg, stop.is_set), stop, rqueue, what)
    except Exception as e:  # noqa: BLE001 - forwarded to the waiting caller
        rqueue.put(_JobError(e))
        return None


def _advance(rg, run: _StepJob) -> bool:
    """Run one step of ``run``. True when the job has finished."""
    try:
        if run.stop.is_set():
            run.step.close()
            raise JobCancelled(f"{run.what} was cancelled")
        with _step_scope(getattr(rg, "model", None)):
            next(run.step)
        return False
    except StopIteration as done:
        run.rqueue.put(_JobResult(done.value))
    except Cancelled as e:
        run.rqueue.put(_JobError(e if isinstance(e, JobCancelled)
                                 else JobCancelled(str(e))))
    except Exception as e:  # noqa: BLE001 - forwarded to the waiting caller
        _reclaim_after(e)
        run.rqueue.put(_JobError(e))
    return True


def _reclaim_after(e: BaseException) -> None:
    """A step hit a memory error: drain the engine and free the
    allocator's cache, as the tick guard does after a failed tick, so the
    next tick does not meet the same pressure."""
    from gmlx.eval_guard import drain_for
    from gmlx.serve.tick_guard import is_memory_error

    if not is_memory_error(e):
        return
    try:
        drain_for("engine-job")
        mx.clear_cache()
    except Exception:  # noqa: BLE001 - the caller still gets the first error
        _log.warning("engine job: reclaim after a memory error failed",
                     exc_info=True)


def _install_step_jobs() -> None:
    cls = _generation.ResponseGenerator
    original = cls._collect_pending_requests
    if wrapped_with(original, _INSTALLED_FLAG):
        return
    from gmlx.gen.diffusion import is_diffusion_model

    def _collect_pending_requests(self, *, active: bool, capacity=None,
                                  idle_timeout: float = 0.1, coalesce_s: float = 0.0):
        diffusion = self.__dict__.get(_DIFFUSION_ATTR)
        if diffusion is None:
            diffusion = is_diffusion_model(getattr(self, "model", None))
            self.__dict__[_DIFFUSION_ATTR] = diffusion
        if diffusion:
            return original(self, active=active, capacity=capacity,
                            idle_timeout=idle_timeout, coalesce_s=coalesce_s)
        jobs: list = self.__dict__.setdefault(_JOBS_ATTR, [])
        idle_jobs: list = self.__dict__.setdefault(_IDLE_JOBS_ATTR, [])
        arrived = _take_queued(self)
        idle_jobs.extend(_take_queued_idle(self))
        idle_jobs[:] = [req for req in idle_jobs
                        if not req.raw_inputs[_IDLE_JOB_KEY].cancelled]
        if jobs:
            run = jobs.pop(0)
            if not _advance(self, run):
                jobs.append(run)
        pending, should_stop = original(
            self, active=active or bool(jobs) or bool(arrived) or bool(idle_jobs),
            capacity=capacity, idle_timeout=idle_timeout, coalesce_s=coalesce_s)
        arrived += [x for x in pending if _is_step_job(x)]
        idle_jobs.extend(x for x in pending if _is_idle_job(x))
        pending = [x for x in pending
                   if not _is_step_job(x) and not _is_idle_job(x)]
        for request in arrived:
            run = _start(self, request)
            if run is not None:
                jobs.append(run)
        if self._stop:
            if jobs:
                for run in jobs:
                    run.step.close()
                    run.rqueue.put(_JobError(RuntimeError("the model engine stopped")))
                jobs.clear()
            idle_jobs.extend(_take_queued_idle(self))
            if idle_jobs:
                _fail_idle_jobs(idle_jobs, RuntimeError("the model engine stopped"))
        elif idle_jobs and not active and not jobs and not pending:
            _run_idle_jobs(idle_jobs)
        return pending, should_stop

    _collect_pending_requests.__dict__[_INSTALLED_FLAG] = True
    _collect_pending_requests.__wrapped__ = original  # type: ignore[attr-defined]
    cls._collect_pending_requests = _collect_pending_requests
