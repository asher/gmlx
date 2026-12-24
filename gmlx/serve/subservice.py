"""Shared scaffolding for the server's aux sub-services (embeddings, rerank,
STT, TTS): the single-worker executor that owns a service's Metal stream, the
4xx request-error shape the routes map to JSON errors, the GGUF model-holder
cache, and the wizard preset lookup. Each service module keeps its own forward
pass and request/response shape; only the plumbing lives here."""

from __future__ import annotations

import concurrent.futures
import contextlib
import os
import queue
import sys
import threading


class ServerExiting(RuntimeError):
    """A worker job refused because the server has stopped serving or its
    exit hook has started."""


_SERVING_ENDED = False


def serving_ended() -> bool:
    """Whether the server has stopped serving. Python ends its thread pools
    before running exit hooks, so from here workers take no new jobs."""
    return _SERVING_ENDED


def end_serving() -> None:
    """Record that the server has stopped serving, once uvicorn returns."""
    global _SERVING_ENDED
    _SERVING_ENDED = True


@contextlib.contextmanager
def media_job():
    """The state a served image or video job runs in on its worker: the
    fine command-buffer caps (``cb_phase.hold``) and the wired limit held
    at 0 (``wired_limit_held``), whatever a chat engine beside it asks
    for. After a chat turn the engine's generator keeps the decode caps
    and the working set as the wired limit, under which a MiniMax-H3-Image
    edit's encode held 43 GB more and everything the job loaded wired.
    Every image and video measurement ran in this state."""
    from gmlx.stream.wired_limit import wired_limit_held

    from .cb_phase import hold

    with hold(), wired_limit_held():
        yield


class SingleWorker:
    """Lazily-created single-thread executor owning all of one sub-service's
    model work (the load and every forward). MLX streams are per-thread:
    running a forward from Starlette's threadpool on a model loaded elsewhere
    raises "There is no Stream(gpu, N) in current thread" and aborts the
    process. ``max_workers=1`` also serializes the service's Metal jobs (one
    at a time, still interleaving with LLM batch decode). Created lazily so
    importing the service module stays side-effect free. ``scope``, a
    callable that gives a context manager, wraps each job the worker runs,
    a :meth:`reserved` block's whole span among them."""

    def __init__(self, thread_name_prefix: str, scope=None):
        self._prefix = thread_name_prefix
        self._scope = scope
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        # The calling thread's hold of the worker, set in ``reserved``.
        self._held = threading.local()

    def get(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._executor is None:
            with self._lock:
                if self._executor is None:
                    self._executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix=self._prefix)
        return self._executor

    def submit(self, fn, /, *args, **kwargs) -> concurrent.futures.Future:
        def scoped():
            from gmlx.memory import peaks as _peaks

            with _peaks.gpu_work_scope(self, self._prefix):
                if self._scope is None:
                    return fn(*args, **kwargs)
                with self._scope():
                    return fn(*args, **kwargs)

        return self._queue(scoped)

    def _queue(self, fn, /, *args, **kwargs) -> concurrent.futures.Future:
        from . import exit_join

        if serving_ended() or exit_join.exiting():
            raise ServerExiting(
                "the server is exiting, its workers take no job now"
            )
        try:
            return self.get().submit(fn, *args, **kwargs)
        except RuntimeError:
            if serving_ended() or exit_join.exiting():
                raise ServerExiting(
                    "the server is exiting, its workers take no job now"
                ) from None
            raise

    def on_thread(self) -> bool:
        """True on the worker's own thread."""
        return threading.current_thread().name.startswith(self._prefix)

    @contextlib.contextmanager
    def reserved(self):
        """Hold the worker for the calling thread: wait here, before the
        caller takes any lock, for the jobs queued ahead to finish, then
        keep the worker idle until the block ends. :meth:`run` called
        inside the block runs on it at once. So a pool build that loads or
        releases a pipeline never waits on the worker's queue while it
        holds the pool's build lock. Nested blocks share the outer hold,
        and on the worker itself there is nothing to hold."""
        if getattr(self._held, "run", None) is not None or self.on_thread():
            yield
            return
        started = threading.Event()
        jobs: queue.SimpleQueue = queue.SimpleQueue()

        def hold():
            started.set()
            while True:
                item = jobs.get()
                if item is None:
                    return
                fn, args, fut = item
                try:
                    fut.set_result(fn(*args))
                except BaseException as e:  # noqa: BLE001 - to the caller
                    fut.set_exception(e)

        outer = self.submit(hold)
        started.wait()

        def run(fn, *args):
            fut: concurrent.futures.Future = concurrent.futures.Future()
            jobs.put((fn, args, fut))
            return fut.result()

        self._held.run = run
        try:
            yield
        finally:
            self._held.run = None
            jobs.put(None)
            outer.result()

    def held(self) -> bool:
        """True when the calling thread holds the worker (a
        :meth:`reserved` block) or is the worker itself, so a job from it
        runs at once instead of queueing."""
        return getattr(self._held, "run", None) is not None or \
            self.on_thread()

    def run(self, fn, /, *args):
        """``fn`` on the worker and its result: inline on the worker
        itself, in the caller's hold, else queued and waited for."""
        if self.on_thread():
            return fn(*args)
        run = getattr(self._held, "run", None)
        if run is not None:
            return run(fn, *args)
        return self.submit(fn, *args).result()


class SubserviceRequestError(Exception):
    """A client-side problem with a sub-service request (HTTP 4xx)."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class GGUFModelHolder:
    """Process-wide single-model cache for a GGUF-backed sub-service: loads via
    the runtime's own :func:`gmlx.load.loader.load_model` (an mlx-lm ``Model``
    with K-quant leaves) and keeps it **separate** from the chat residency pool -
    a RAG re-index must not evict the chat model, nor the reverse. Reload only
    on a path change. Subclass per service: the class attributes hold the state,
    so each subclass caches independently."""

    model = None
    tokenizer = None
    model_path = None

    @classmethod
    def get(cls, model_path: str):
        if cls.model is None or model_path != cls.model_path:
            from gmlx.load.loader import load_model
            model, _config, tokenizer = load_model(model_path, verbose=False)
            cls.model, cls.tokenizer = model, tokenizer
            cls.model_path = model_path
        return cls.model, cls.tokenizer


def preset_for(alias, presets):
    """The preset dict whose ``alias`` matches (trimmed, lowercased), or None."""
    a = (alias or "").strip().lower()
    for p in presets:
        if p["alias"] == a:
            return p
    return None


def resolve_alias_or_path(value, *, aliases: dict, default_alias: str,
                          default_names: tuple) -> str:
    """Normalize a configured sub-service model value: ``True`` or a default
    name -> the default alias's repo, a known alias -> its repo, an existing
    local directory -> its abspath, anything else -> returned as-is (an HF
    repo id, or a path that fails loudly at load)."""
    if value is True:
        return aliases[default_alias]
    v = str(value).strip()
    low = v.lower()
    if low in default_names:
        return aliases[default_alias]
    if low in aliases:
        return aliases[low]
    expanded = os.path.expanduser(v)
    if os.path.isdir(expanded):
        return os.path.abspath(expanded)
    return v


def service_display(value) -> str:
    """How a service's configured model is shown to clients: portable refs
    (aliases, repo ids, ``hf:``) pass through, and a filesystem path shrinks
    to its basename, so no answer reveals the Mac's folder layout."""
    v = str(value)
    if v.startswith("model:"):            # a served chat model's id
        return v[len("model:"):]
    if v.startswith("hf:"):
        return v
    if v.startswith(("/", "~")) or (os.sep in v and v.endswith(".gguf")):
        return os.path.basename(os.path.expanduser(v).rstrip(os.sep)) or v
    return v


def effective_model(requested: str, configured: str, *, accepted_names,
                    resolver, error_cls, kind: str, hint: str) -> str:
    """Map a request's ``model`` field onto the service's configured model.

    The conventional OpenAI names in ``accepted_names`` and anything
    ``resolver`` maps to the configured repo are accepted; anything else is
    rejected with a 400 - clients must not be able to make the server pull
    arbitrary HF repos."""
    from gmlx.config import ConfigError

    req = (requested or "").strip()
    if req.lower() in accepted_names or req == configured:
        return configured
    try:
        resolved = resolver(req)
    except ConfigError:
        # A name that doesn't resolve locally is still just "not this
        # server's model" to the client - a 400, never a 500.
        resolved = None
    if resolved == configured:
        return configured
    raise error_cls(
        400,
        f"model {req!r} is not the {kind} model this server is configured "
        f"with ({service_display(configured)!r}); send model='{hint}' (or omit it)")


def prewarm(worker: SingleWorker, loader, label: str, *,
            missing_hint: str | None = None) -> concurrent.futures.Future:
    """Background-load a sub-service's configured model at server startup.

    Moves the cold HF download + load off the first request onto the service's
    dedicated worker thread - the kernels' stream affinity requires the thread
    that loads to be the thread that later serves, and the single worker makes
    a request that races the warm wait on this load instead of starting a
    second one. Best-effort: failures are logged and the model just loads
    lazily on first request. Returns the submitted Future (callers may ignore
    it; tests wait on it)."""
    def _run():
        try:
            loader()
        except FileNotFoundError as exc:
            # A retry can't fix a missing file - don't promise one.
            print(f"[server] {label} model is missing on disk ({exc})"
                  + (f"; {missing_hint}" if missing_hint else ""),
                  file=sys.stderr)
        except SubserviceRequestError as exc:
            # The model cannot load; requests get this reason, not a retry.
            print(f"[server] {label}: {exc}", file=sys.stderr)
        except Exception as exc:          # noqa: BLE001 - best-effort warm
            print(f"[server] {label} prewarm failed ({exc}); "
                  f"will load on first request", file=sys.stderr)

    return worker.submit(_run)


def release(worker: SingleWorker, *holders) -> concurrent.futures.Future:
    """Drop the models that ``holders`` cache, on the service's worker, so
    the drop runs after the requests queued before it. A reload calls it
    for a service that it turns off or moves to another model."""
    def _run():
        for holder in holders:
            for name in ("model", "tokenizer", "model_path"):
                if hasattr(holder, name):
                    setattr(holder, name, None)
        import mlx.core as mx
        mx.clear_cache()

    return worker.submit(_run)


def run_on_worker(worker: SingleWorker, job, *, error_cls, what: str):
    """Run ``job`` on the service's worker and unwrap the result: 4xx request
    errors, ``FileNotFoundError`` (the endpoint's 404), and ``ServerExiting``
    pass through; anything else surfaces as the route's 500."""
    try:
        return worker.submit(job).result()
    except (error_cls, FileNotFoundError, ServerExiting):
        raise
    except Exception as exc:
        raise RuntimeError(f"{what} failed: {exc}") from exc
