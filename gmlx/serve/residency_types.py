"""The residency pool's data: entries, ledgers, figures, kinds and refusals."""

from __future__ import annotations

import logging
import os
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# One logger for every residency module.
_log = logging.getLogger("gmlx.serve.residency")


# Scratch target for an in-flight stock load/teardown, isolated to the building
# context so it never leaks into concurrent resident-model requests.
_build_scratch: ContextVar["_Scratch | None"] = ContextVar(
    "_kq_build_scratch", default=None
)


class _Scratch:
    """Mutable stand-in for the three pooled runtime fields during a stock
    load or teardown. Empty ``model_cache`` makes stock ``get_cached_model``
    take the cache-miss path (no spurious unload of a resident model)."""

    __slots__ = ("response_generator", "model_cache", "apc_manager")

    def __init__(self):
        self.response_generator: Any = None
        # A dict, or the ModelCacheRegistry stock load turns it into.
        self.model_cache: Any = {}
        self.apc_manager: Any = None


class ModelBusyError(RuntimeError):
    """An explicit unload targeted a model with in-flight requests."""

    def __init__(self, model_path, in_flight: int):
        self.model_path = model_path
        self.in_flight = in_flight
        super().__init__(
            f"{model_path} has {in_flight} in-flight request(s)")


class ReloadTimeoutError(ModelBusyError):
    """An adapter reload timed out waiting for in-flight requests, another
    model load/unload, or an active generation step."""

    def __init__(self, model_path, in_flight: int, timeout_s: float,
                 *, reason: str | None = None):
        self.timeout_s = float(timeout_s)
        self.reason = reason
        super().__init__(model_path, in_flight)
        if reason:
            self.args = (f"{model_path}: {reason}",)
        else:
            self.args = (
                f"{model_path} still has {in_flight} in-flight request(s) "
                f"after {self.timeout_s:g}s",)


class ClusterSplitReloadError(RuntimeError):
    """In-place adapter reload was requested on a cluster-split model."""


def profile_label(cache_key: tuple) -> str:
    """A short, stable name for what distinguishes one resident entry
    from another on the same GGUF: the adapter's basename and/or a hash
    of the load signature (kv bits, mmproj, drafter ...), ``default``
    when neither applies. Unique per entry (the pool is keyed on
    ``cache_key``) and unchanged for the entry's lifetime and across
    reloads of the same config - a metrics label, unlike ``seq``, which
    is the LRU clock and re-stamps on every acquire. Every key component
    but the path contributes: adapter, model kind (when not ``auto``),
    load-signature extras."""
    import hashlib

    parts = []
    adapter = cache_key[1] if len(cache_key) > 1 else None
    if adapter:
        parts.append(os.path.basename(str(adapter)))
    # model_kind is part of the key too: an --embeddings / --rerank / audio
    # route pointed at a GGUF that also serves chat is a second entry with
    # the same adapter and extras. Only ``auto`` (what gmlx's own loads
    # pass) collapses into ``default``; upstream's ``text_generation`` is a
    # different key and labels itself, so the label stays unique even if
    # the stock lifespan preload ever fires alongside ours.
    kind = cache_key[2] if len(cache_key) > 2 else None
    if kind and str(kind) != "auto":
        parts.append(str(kind))
    extras = tuple(cache_key[3:])
    if extras:
        parts.append(hashlib.blake2b(repr(extras).encode(),
                                     digest_size=4).hexdigest())
    return "+".join(parts) or "default"


# The cache-key kind of an image model entry. mlx-vlm's own
# ``get_cached_model`` kinds ``image_generation`` and ``image_edit`` load
# its safetensors pipelines; no gmlx route passes either one.
IMAGE_KIND = "gmlx_image"


# The cache-key kind of a video model entry. Its pipeline runs on the
# video worker, so both kinds are worker entries, each on its own worker.
VIDEO_KIND = "gmlx_video"


_WORKER_KINDS = frozenset({IMAGE_KIND, VIDEO_KIND})


# The cache-key kind of a segment another Mac placed here: some layers of
# a split model, on a thread of its own, priced and evicted by this pool.
# It is no worker kind, and no model this Mac serves.
SEGMENT_KIND = "gmlx_segment"


# The workers in the order a thread that holds both takes them.
_WORKER_ORDER = (IMAGE_KIND, VIDEO_KIND)


_WORKER_NAMES = {IMAGE_KIND: "image-worker", VIDEO_KIND: "video-worker"}


_WORKER_WORDS = {IMAGE_KIND: "image", VIDEO_KIND: "video"}


_STOCK_IMAGE_KINDS = frozenset({"image_generation", "image_edit"})


class SegmentNoRoom(RuntimeError):
    """A segment's load that does not fit: the idle entries cannot make its
    room, or the load gate refused. Nothing was evicted for it when the
    room check refused."""


# The split a cold load of a chat model may take (gmlx.cluster.prepare),
# read by its build on the acquiring thread.
building_split: ContextVar[Any] = ContextVar("gmlx_building_split", default=None)

# Set on the thread that loads a split model whole once it fits, to the
# re-home it runs (``residency_rehome._Run``): the split entry it closed,
# the split's remote segments it keeps loaded, and whether that split
# forms again.
rehoming: ContextVar[Any] = ContextVar("gmlx_rehoming", default=None)


def rehoming_load() -> bool:
    """Whether this thread runs a re-home's load, the whole model's or its
    split's formed again: either takes room from nothing."""
    return rehoming.get() is not None


def rehoming_whole() -> bool:
    """Whether this thread runs a re-home's whole load: where it would
    take room, split or stream the experts, it raises NeedsPeers instead,
    and the split forms again from the segments kept loaded."""
    run = rehoming.get()
    return run is not None and not run.forming

# Set where the caller waits for a draining entry itself, on a thread of
# its own: an acquire that meets one raises _Drained to it.
drained_raises: ContextVar[bool] = ContextVar("gmlx_drained_raises",
                                              default=False)


def _resolve_future(fut) -> None:
    if not fut.done():
        fut.set_result(None)


class _ReloadGate:
    """Completion handle for an in-place adapter reload.

    Supports both blocking ``wait()`` and zero-thread ``await wait_async()``
    so concurrent warmed requests wait on the event loop without holding
    threadpool slots.
    """

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._waiters: list[tuple[Any, Any]] = []

    def is_set(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._ev.wait(timeout)

    def set(self) -> None:
        with self._lock:
            self._ev.set()
            waiters = self._waiters
            self._waiters = []
        for loop, fut in waiters:
            try:
                loop.call_soon_threadsafe(_resolve_future, fut)
            except RuntimeError:  # noqa: S110 - loop already closed
                pass

    async def wait_async(self) -> None:
        import asyncio

        if self._ev.is_set():
            return
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self._lock:
            if self._ev.is_set():
                return
            self._waiters.append((loop, fut))
        try:
            await fut
        finally:
            with self._lock:
                try:
                    self._waiters.remove((loop, fut))
                except ValueError:
                    pass


class _Reloading(Exception):
    """An acquire met an in-place adapter reload on its entry: the warm-up
    waits on ``done`` off the threadpool and retries; any other unheld caller
    gets a retryable 503."""

    def __init__(self, done: _ReloadGate):
        super().__init__("the model's adapters are reloading")
        self.done = done


class _Drained(Exception):
    """An acquire met a draining entry for its key: it waits on ``gone``
    with no lock held and tries again. ``why`` names a split's broken hop,
    else the entry drains for a follower's load of its own."""

    def __init__(self, gone: threading.Event, why: str | None = None):
        super().__init__("the entry is draining")
        self.gone = gone
        self.why = why


class _Rehoming(Exception):
    """An acquire met a re-home of its key running on another thread: it
    waits on ``done`` with no lock held and tries again."""

    def __init__(self, done: threading.Event):
        super().__init__("the model is re-homing")
        self.done = done


class _DrainWait(Exception):
    """A measure of a load of this Mac's own found the room that peer
    snapshots and busy segments hold: the snapshots ``taken`` are coming
    free and the segments ``drain`` are draining. The load leaves the
    build lock and its worker reservation, waits for them with no lock
    held, holding its room, and measures again."""

    def __init__(self, drain: list, taken: int = 0):
        super().__init__("waiting for peer bytes to come free")
        self.drain = drain
        self.taken = taken


class LoraRefused(Exception):
    """LoRA bytes a turn or a route cannot grant: ``status`` 413 when no
    unload makes room, 503 when one can, with ``retry_after`` seconds.
    ``transient`` marks a 503 that ends by itself, as models in use
    finish, a load lands or a worker frees; one that needs an act, as an
    unload or other apps closed, is not."""

    def __init__(self, status: int, message: str,
                 retry_after: int | None = None, transient: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after
        self.transient = transient


def gb(n: float, up: bool) -> str:
    """``n`` bytes in decimal GB to one decimal, rounded up or down."""
    import math

    x = max(0.0, float(n)) / 1e9 * 10
    return f"{(math.ceil(x) if up else math.floor(x)) / 10:.1f}"


class _Store:
    """The step routes' upload store as the owner of a turn. It keeps no
    ledger: the store counts its own bytes."""

    lora = None

    def __repr__(self) -> str:
        return "uploads"


STORE = _Store()


class _Ledger:
    """The LoRA bytes of an image or video entry past its footprint: the
    request keys its caches hold (``keys``), the excess of its own keys
    over the footprint's own term, and the bytes its job booked at its
    turn and has not allocated yet. Set from the caches on the worker,
    under the pool's lock."""

    __slots__ = ("keys", "own_term", "own", "excess", "pending", "base")

    def __init__(self, own_term: int = 0):
        self.keys: dict = {}
        self.own_term = int(own_term)
        self.own = 0
        self.excess = 0
        self.pending = 0
        # What the ledger held when the job booked ``pending``.
        self.base = 0

    @property
    def held(self) -> int:
        return sum(self.keys.values()) + self.excess

    def set(self, figures) -> None:
        keys, own = figures
        self.keys = {k: int(n) for k, n in keys.items()}
        self.own = int(own)
        self.excess = max(0, self.own - self.own_term)


@dataclass(frozen=True)
class _Figures:
    """What the pool holds, as of the last ``_lock`` hold that changed it.
    Routes and uploads read it with no lock."""
    budget: int = 0
    entries: tuple = ()
    held: tuple = ()            # each entry's ledger bytes, as ``entries``
    footprints: int = 0
    lora: int = 0               # the ledgers and their pending bytes
    building: int = 0
    tearing: int = 0            # the victims whose teardown runs
    incoming: int = 0           # the upload bodies admitted, not put
    snapshots: int = 0          # the segments' peer snapshots
    snapshots_ready: int = 0    # those whose clone landed, which go first
    entry_snapshots: tuple = () # each entry's snapshot_bytes, aligned with ``entries``
    takes: tuple = ()           # pending snapshot/segment takes, aligned with ``entry_snapshots``

    @property
    def resident(self) -> int:
        return (self.footprints + self.lora + self.building + self.tearing
                + self.snapshots)


@dataclass
class _Entry:
    cache_key: tuple
    model_path: str
    # A chat entry's stock load state; an image entry has none of the three.
    model_cache: Any = None     # dict or ModelCacheRegistry (see _Scratch)
    response_generator: Any = None
    apc_manager: Any = None
    pinned: bool = False
    seq: int = 0
    footprint: int = 0          # resident weight bytes (file size; a streaming
                                # entry: every-token weights + decode arena)
    ttl: float | None = None  # idle auto-unload seconds (None/0 => never)
    last_access: float = 0.0    # monotonic time of the last acquire/touch
    busy: int = 0               # in-flight refcount; busy entries are never LRU-evicted
    retained: int = 0           # of ``busy``: process-lifetime holds (preload), not requests
    reload_pin: int = 0         # of ``busy``: active in-place adapter reload pin
    loaded_as: str | None = None  # the configured ``id[@profile]`` whose request built it
    kv_policy: Any = None       # ServeKvPolicy (None when kv-bits is off)
    kind: str = "chat"          # "chat", IMAGE_KIND, VIDEO_KIND or SEGMENT_KIND
    pipeline: Any = None        # an image or video entry's served pipeline
    priced_up: bool = False     # the install streamed less than predicted
    lora: _Ledger | None = None  # an image or video entry's LoRA bytes
    tearing: int = 0            # counted until its teardown or release ends
    segment: Any = None         # a segment entry's SegmentHost
    # A split model's Split (gmlx.cluster.coordinator): its layers on the
    # followers, whose bytes are theirs to price.
    split: Any = None
    # A whole load made on giving way to the Mac of this node id, which
    # makes the split: that Mac's LOAD of the file is not turned away.
    gave_way_to: str | None = None
    # A split model's acquire, which loads it whole once it fits
    # (``_Rebuild``).
    rebuild: Any = None
    # A segment's prefix-cache bytes held for its peer: snapshots and the
    # prefix entries cloned from them, until each runs as a request's
    # cache, which its KV room prices.
    snapshot_bytes: int = 0
    # Links currently attaching to this segment between acquire and segment_link.
    attaching: int = 0
    # Being freed: a segment for a load of this Mac's, or a split entry
    # whose follower drains its segment. An acquire never returns one.
    draining: bool = False
    # Set once the entry's teardown has ended, however it ended. An image
    # or video entry's ends as its pipeline is handed to its release,
    # which may run after.
    gone: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self):
        if self.model_cache is None:
            self.model_cache = {}

    @property
    def is_image(self) -> bool:
        """Whether the entry is a pipeline on a worker: an image model on
        the image worker or a video model on the video worker."""
        return self.kind in _WORKER_KINDS

    @property
    def is_chat(self) -> bool:
        """Whether the entry is a model this Mac serves chat on: neither a
        worker's pipeline nor a segment another Mac placed here."""
        return self.kind == "chat"


def _owner_kind(owner) -> str:
    """The worker kind of a turn's owner: the upload store's is the image
    worker's, where its store turn runs."""
    kind = getattr(owner, "kind", None)
    return kind if kind in _WORKER_KINDS else IMAGE_KIND


def _victim_order(e) -> tuple:
    """The order idle entries are taken in, by every evictor and its
    forecast: segments other Macs placed here first, then the least
    recently used."""
    return (e.kind != SEGMENT_KIND, e.seq)


def _mine(e, kind: str) -> bool:
    """Whether a turn on the worker of ``kind`` may shed or evict entry
    ``e``: a chat entry, or one of its own worker."""
    return not e.is_image or e.kind == kind
