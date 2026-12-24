"""The coordinator's end of one remote segment: its link, its cache ops and
the forward across its cut.

A :class:`Hop` is the ``SegmentRef`` that the stand-ins of its segment
(``gmlx.cluster.cache``) send their cache ops through, and :meth:`Hop.run`
is the step of a split model's forward from one segment to the next. It
evaluates the hidden state and the carry, sends them in one FORWARD with the
handle of the request's caches on the follower, and returns what the
follower's layers made of them. The follower makes those caches on a
stand-in's first op, so a forward with fresh caches costs one CACHE_MAKE
before it.

Each reply may name in ``evicted`` the prefix snapshots the follower dropped
for room. The link's ``on_evicted`` is the hop's: it marks the stand-ins
that hold them (``mark_evicted``), and drops at once, from each prefix cache
that stored a cache of this segment (:meth:`Hop.watch_prefix_cache`), the
entries that hold one, so no lookup picks an entry it can no longer
restore.

A link error, or a reply after which the follower closes the link, leaves
the hop ``broken`` with the reason. So does a FORWARD or a cache op on a
request's cache that the follower answers with no such segment or cache, as
the two Macs then disagree on what the split holds: the follower drops a
request's cache only when its link ends or the segment goes, and each of
those closes the link. Only a prefix-cache copy, reserve or merge may name
a handle it dropped for room before a reply said so, which the stand-in
takes as a prefix miss. A broken split is torn down and planned again.

Each FORWARD's reply carries the follower's headroom and the bytes of the
segment's caches there, which the memory hooks and the metrics read. Each
forward records its stages in the hop's ledger (``gmlx.cluster.ledger``).
"""
from __future__ import annotations

import logging
import os
import threading
import time
import weakref
from typing import NamedTuple

from . import protocol
from .ledger import HopLedger, stage_of
from .cache import SegmentRef, drop_evicted_prefix_entries, mark_evicted
from .errors import CLOSING, ClusterLinkError, ClusterProtocolError, ClusterRemoteError, Status
from .placement import MAX_PEER_BYTES
from .protocol import Op

_log = logging.getLogger(__name__)

# A FORWARD, or a cache op on a request's cache, answered with one of these
# leaves the split broken.
_DISAGREE = frozenset({Status.E_NOT_FOUND, Status.E_STALE})
_FLOATS = (protocol.Dtype.FLOAT16, protocol.Dtype.FLOAT32, protocol.Dtype.BFLOAT16)
# A carry holds floats, token ids, key picks or a mask.
_INTS = (protocol.Dtype.INT32, protocol.Dtype.INT64, protocol.Dtype.UINT32)
_CARRY = _FLOATS + _INTS + (protocol.Dtype.BOOL,)
_I32 = 1 << 31


class CarryRange(NamedTuple):
    """The values an integer carry role may hold: from ``lo`` to below
    ``hi``, or with ``hi`` a tuple, below ``hi[i]`` at index ``i`` of axis
    2. ``shapes`` are the shapes it may have, None in a place for any
    size there; None for any shape. A row (axis 0) all ``blank`` reads
    as no row and is left out. ``row_hi``, when set, bounds each row ``i``
    along axis 0 below ``row_hi[i]``."""

    lo: int
    hi: int | tuple
    shapes: tuple | None = None
    blank: int | None = None
    row_hi: tuple[int, ...] | None = None


def _accepts_row_keys(fn) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "row_keys" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def needs_row_keys(adapter) -> bool:
    """Whether ``adapter.carry_ranges`` inspects per-row cache lengths."""
    declare = getattr(adapter, "carry_ranges", None)
    return callable(declare) and _accepts_row_keys(declare)


def carry_ranges(adapter, trunk, *, rows: int, cols: int, keys: int,
                 batch: bool,
                 row_keys: tuple[int, ...] | None = None) -> dict:
    """The range of each integer carry role of ``adapter``'s trunk, for a
    hop of ``rows`` rows and ``cols`` columns over caches that hold at
    most ``keys`` keys once it has written (``batch`` when they hold a row
    each): what the family declares (``carry_ranges``), and the three-axis
    positions of a vision split, which only rotate."""
    from .vision import POSITIONS

    out = {POSITIONS: CarryRange(-_I32, _I32, ((3, rows, cols), (rows, cols)))}
    declare = getattr(adapter, "carry_ranges", None)
    if callable(declare):
        kw: dict = {"rows": rows, "cols": cols, "keys": keys, "batch": batch}
        if row_keys is not None and _accepts_row_keys(declare):
            kw["row_keys"] = row_keys
        out.update(declare(trunk, **kw))
    return out


def carry_problem(role: str, t, rng: CarryRange | None) -> str | None:
    """Why the wire tensor ``t`` of carry ``role`` is outside ``rng``, or
    None. An integer tensor of a role that declares no range, and a float
    or bool one of a role that does, are refused. Reads the wire bytes,
    with at most one pass for each bound."""
    import numpy as np

    if t.dtype not in _INTS:
        return None if rng is None else f"the carry {role} is an integer tensor"
    if rng is None:
        return f"the carry {role} takes no integer tensor"
    shape = tuple(t.shape)
    if rng.shapes is not None and not any(
            len(s) == len(shape) and all(w is None or w == d for w, d in zip(s, shape))
            for s in rng.shapes):
        return f"the carry {role} has shape {shape}"
    a = t.numpy()
    if a.size == 0:
        return None
    if rng.row_hi is not None:
        if a.ndim < 2 or a.shape[0] != len(rng.row_hi):
            return f"the carry {role} has shape {shape}"
        blank = (np.array(rng.blank).astype(a.dtype)
                 if rng.blank is not None else None)
        for i, bound in enumerate(rng.row_hi):
            row = a[i]
            if blank is not None and bool(np.all(row == blank)):
                continue
            if int(row.min()) < rng.lo or int(row.max()) >= bound:
                return (f"the carry {role} row {i} holds a value outside "
                        f"{rng.lo} to {bound - 1}")
        return None
    if rng.blank is not None and a.ndim > 1:
        flat = a.reshape(a.shape[0], -1)
        blank = np.array(rng.blank).astype(a.dtype)
        a = flat[~np.all(flat == blank, axis=1)]
        if a.size == 0:
            return None
    hi = rng.hi
    if isinstance(hi, tuple):
        if a.ndim < 3 or a.shape[2] != len(hi):
            return f"the carry {role} has shape {shape}"
        hi = np.asarray(hi, dtype=np.int64).reshape((1, 1, -1) + (1,) * (a.ndim - 3))
        over = bool(np.any(a.astype(np.int64, copy=False) >= hi))
    else:
        over = int(a.max()) >= hi
    if over or int(a.min()) < rng.lo:
        top = rng.hi if not isinstance(rng.hi, tuple) else max(rng.hi)
        return f"the carry {role} holds a value outside {rng.lo} to {top - 1}"
    return None


def rope_block(override) -> dict | None:
    """The rope options of a load (a RopeOverride) as a LOAD carries them,
    in the keys of a config's ``rope_scaling`` block, or None for none."""
    if override is None or override.is_empty():
        return None
    from gmlx.load.rope_scaling import RopeOverride

    out = {key: getattr(override, name) for key, name in RopeOverride._CONFIG_KEYS.items()
           if getattr(override, name) is not None}
    return out or None


def msa_block(path: str, env=None) -> dict | None:
    """How a load of the GGUF at ``path`` on this Mac runs the MSA sparse
    attention of an architecture whose indexer may come from a sidecar
    GGUF (``gmlx.load.loader.indexer_sidecar``), as a LOAD carries it:
    ``dense`` when GMLX_MSA_DISABLE turns it off, and the identity and the
    file name of the sidecar the load merges, which GMLX_INDEXER_SIDECAR
    may name, None for none. Both are read from ``env``, the model's env
    window, before os.environ, as the load reads them inside it. None for
    any other architecture. Raises what the search for the sidecar
    raises."""
    from gmlx.commands.tool_preflight import _shards
    from gmlx.envflags import env_value
    from gmlx.load import loader
    from gmlx.load.headerscan import scan_gguf, scan_shards

    from .identity import gguf_identity

    shards = _shards(path)
    arch = scan_gguf(shards[0], include_tensors=False, array_limit=0).kv.get(
        "general.architecture")
    if arch not in loader._INDEXER_SIDECAR_ARCHS:
        return None
    names = [t.name for s in scan_shards(shards, array_limit=0) for t in s.tensors]
    side = loader.indexer_sidecar(path, arch, names, env=env)
    return {"dense": (env_value("GMLX_MSA_DISABLE", env) or "") == "1",
            "sidecar": gguf_identity(side) if side else None,
            "file": os.path.basename(side) if side else None}


# The table settings a LOAD carries (``table_stream.stream_ple_env``):
# automatic, the tables in memory, from the file, and resident.
TABLE_SETTINGS = ("", "memory", "1", "0")
# Concrete activation dtypes a LOAD carries (``gmlx.load.dtypes``).
ACTIVATION_DTYPES = ("bfloat16", "float16", "float32")


def dtype_block(model_type: str | None = None, env=None) -> str:
    """The concrete activation dtype a load under ``env`` uses, as a LOAD
    carries it: ``bfloat16``, ``float16`` or ``float32``."""
    from gmlx.envflags import env_value
    from gmlx.load import dtypes

    raw = (env_value(dtypes.ENV_VAR, env) or dtypes.DEFAULT).strip().lower()
    if raw == "auto" or raw not in dtypes.CHOICES:
        name = "bfloat16" if dtypes.has_native_bfloat16() else "float16"
    else:
        name = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}.get(raw, raw)
    if name == "float16" and model_type in dtypes.NO_FLOAT16_MODEL_TYPES:
        return "float32"
    return name


def tables_block(env) -> str:
    """The table setting a load under the env window ``env`` follows, as a
    LOAD carries it: the model's ``tables`` key, else the shell's
    GMLX_STREAM_PLE. A value the loader reads as automatic is ``""``."""
    from gmlx.stream.table_stream import stream_ple_env

    value = stream_ple_env(env)
    return value if value in TABLE_SETTINGS else ""


def load(link, *, identity: str, file: str, start: int, end: int, kv_bytes: int,
         settings: dict | None = None, on_continue=None, vlm: dict | None = None,
         rope: dict | None = None, msa: dict | None = None,
         tables: str | None = None, dtype: str | None = None) -> "Hop":
    """Load layers ``[start, end)`` of the GGUF of ``identity``, which the
    follower finds by its basename ``file``, on ``link``'s follower with
    ``kv_bytes`` of KV room, and return its hop. ``settings`` are the
    family's settings here (``SegmentAdapter.settings``), which the
    follower's own must match. ``vlm``
    (``gmlx.cluster.vision.VisionSplit.load_meta``) names the container
    whose language model the layers belong to, and its config. ``rope``
    (:func:`rope_block`) is the load's rope options, which the follower
    applies as an unsplit load does. ``msa`` (:func:`msa_block`) is how the
    coordinator's load runs its sparse attention, which the follower's
    must run alike. ``tables`` (:func:`tables_block`) is the model's table
    setting, which the follower's load prices and follows. The hop keeps
    the reply's ``one_row_prefill``, the
    follower's answer for its caches. Raises what the LOAD raises; a
    reply for another range closes the link."""
    req = {"identity": identity, "file": file, "start": int(start), "end": int(end),
           "kv_bytes": int(kv_bytes)}
    if settings:
        req["settings"] = {str(k): str(v) for k, v in settings.items()}
    if vlm is not None:
        req["vlm"] = vlm
    if rope is not None:
        req["rope"] = rope
    if msa is not None:
        req["msa"] = msa
    if tables is not None:
        req["tables"] = tables
    if dtype is not None:
        req["dtype"] = dtype
    reply = link.request(Op.LOAD, meta=req, on_continue=on_continue)
    meta = reply.meta or {}
    if not reply.model or (meta.get("start"), meta.get("end")) != (int(start), int(end)):
        link.close("a LOAD reply for another range")
        raise ClusterProtocolError(f"{link.peer}: LOAD of layers {start}-{end} was answered "
                                   f"for {meta.get('start')}-{meta.get('end')}", peer=link.peer)
    return Hop(link, reply.model, start, end, file=file,
               one_row_prefill=meta.get("one_row_prefill") is True)


def _tokens(h) -> int:
    """The tokens a hidden state carries: its batch rows times its
    columns. A wide-residual family's streams (a fourth axis) are one
    token's."""
    if h.ndim >= 3:
        return int(h.shape[0]) * int(h.shape[1])
    return int(h.shape[0]) if h.ndim == 2 else 0


def _prefix_op(op: int, meta: dict) -> bool:
    """An op of the prefix cache, which may name a snapshot the follower
    dropped for room: a snapshot or a reserved copy, a reserve, a merge."""
    if op == Op.CACHE_CLONE:
        return bool(meta.get("snapshot")) or "reserve" in meta
    return op in (Op.CACHE_RESERVE, Op.CACHE_MERGE)


def _headroom(v) -> int | None:
    """A follower's reported headroom as bytes, which a Mac short of
    memory reports below zero, or None for anything that is not a whole
    number within MAX_PEER_BYTES of zero."""
    if isinstance(v, bool) or not isinstance(v, int) or not -MAX_PEER_BYTES <= v <= MAX_PEER_BYTES:
        return None
    return v


class Hop(SegmentRef):
    """Layers ``[start, end)`` loaded as segment ``model_id`` on the
    follower at the other end of ``link``. One hop owns its link: no other
    segment's ops ride it."""

    def __init__(self, link, model_id: int, start: int, end: int, *, file: str = "",
                 one_row_prefill: bool = False):
        self.link = link
        self.model_id = int(model_id)
        self.start, self.end = int(start), int(end)
        self.peer = link.peer
        self.one_row_prefill = bool(one_row_prefill)
        self.ledger = HopLedger(str(self.peer), self.start, self.end,
                                model=os.path.basename(file))
        # From the last FORWARD's reply: the follower's headroom, None until
        # one reported it, and the bytes of the segment's caches there.
        self.headroom_bytes: int | None = None
        self.snapshots_ready_bytes = 0
        self.cache_bytes = 0
        self.live_bytes = 0
        self.broken: str | None = None
        self._watched: weakref.WeakSet = weakref.WeakSet()
        self._watch_lock = threading.Lock()
        link.on_evicted = self._evicted

    @property
    def transport(self) -> str:
        """The name of the transport its link rides."""
        return getattr(self.link, "transport", "")

    @property
    def draining(self) -> bool:
        """The follower drains the segment for a load of its own."""
        return bool(self.link.draining)

    # The cache ops of the stand-ins.

    def _note_memory(self, reply_meta: dict, *, reset_absent: bool = False) -> None:
        live = reply_meta.get("live_bytes")
        if (isinstance(live, int) and not isinstance(live, bool)
                and 0 <= live <= MAX_PEER_BYTES):
            self.live_bytes = live
        if reset_absent or "headroom_bytes" in reply_meta:
            hb = _headroom(reply_meta.get("headroom_bytes"))
            if reset_absent or hb is not None:
                self.headroom_bytes = hb
        if reset_absent or "snapshots_ready_bytes" in reply_meta:
            sb = reply_meta.get("snapshots_ready_bytes")
            if (isinstance(sb, int) and not isinstance(sb, bool)
                    and 0 <= sb <= MAX_PEER_BYTES):
                self.snapshots_ready_bytes = sb
            elif reset_absent:
                self.snapshots_ready_bytes = 0

    def cache_op(self, op: int, handles=(), meta: dict | None = None) -> dict:
        meta = dict(meta or {})
        if handles:
            meta["handles"] = [int(h) for h in handles]
        try:
            reply_meta = self.link.request(op, model=self.model_id, meta=meta).meta or {}
        except (ClusterLinkError, ClusterRemoteError) as e:
            self._failed(e, request=not _prefix_op(op, meta))
            raise
        self._note_memory(reply_meta)
        return reply_meta

    def clone_evictable(self, handle: int) -> dict:
        """Clone a snapshot or non-live handle without breaking the split if
        the follower evicted it for room or declined the clone."""
        from .cache import ClusterCacheMiss

        meta = {"handles": [int(handle)], "snapshot": False}
        try:
            reply_meta = self.link.request(
                Op.CACHE_CLONE, model=self.model_id, meta=meta
            ).meta or {}
        except ClusterRemoteError as e:
            if e.status in (Status.E_NOT_FOUND, Status.E_STALE,
                            Status.E_NO_ROOM, Status.E_REFUSED,
                            Status.E_MEMORY):
                raise ClusterCacheMiss(
                    f"the follower declined the copy or no longer holds its "
                    f"source ({Status(e.status).name})"
                ) from e
            self._failed(e, request=True)
            raise
        except ClusterLinkError as e:
            self._failed(e, request=True)
            raise
        self._note_memory(reply_meta)
        return reply_meta

    def queue_free(self, handle: int) -> None:
        self.link.queue_free(handle)

    def reclaim(self, want_bytes: int, stages, *, reason: str = "") -> dict:
        """Ask this follower to reclaim ``want_bytes`` via ``stages`` (subset
        of ``['c', 'd']``) after the coordinator has shrunk the chunk.

        If the peer does not advertise ``reclaim`` in its post-AUTH node
        fields or answers ``E_PROTO``, returns zero freed without dropping
        the link so mixed-version skew falls back cleanly.
        """
        from gmlx.memory import reclaim as _mem_reclaim

        want = max(0, int(want_bytes))
        stage_list = [s for s in stages if s in ("c", "d")]
        if want <= 0 or not stage_list:
            return {"freed_bytes": 0, "pending_bytes": 0, "supported": True}
        remote = getattr(self.link, "remote", None) or {}
        if remote.get("reclaim") is not True:
            return {"freed_bytes": 0, "pending_bytes": 0, "supported": False}
        remote_ram = remote.get("ram")
        if (
            isinstance(remote_ram, int)
            and not isinstance(remote_ram, bool)
            and remote_ram > 0
        ):
            want = min(want, remote_ram)
        meta = {"want_bytes": want, "stages": stage_list, "reason": str(reason)}
        try:
            reply_meta = (
                self.link.request(Op.RECLAIM, model=self.model_id, meta=meta).meta
                or {}
            )
        except ClusterRemoteError as e:
            if e.status == Status.E_PROTO:
                return {"freed_bytes": 0, "pending_bytes": 0, "supported": False}
            _mem_reclaim.note_peer_reclaim_request(0, failed=True)
            return {"freed_bytes": 0, "pending_bytes": 0, "failed": True}
        except ClusterLinkError:
            _mem_reclaim.note_peer_reclaim_request(0, failed=True)
            return {"freed_bytes": 0, "pending_bytes": 0, "failed": True}
        self._note_memory(reply_meta)
        freed = int(reply_meta.get("freed_bytes", 0) or 0)
        pending = int(reply_meta.get("pending_bytes", 0) or 0)
        _mem_reclaim.note_peer_reclaim_request(freed + pending)
        return {
            "freed_bytes": freed,
            "pending_bytes": pending,
            "supported": True,
            **reply_meta,
        }

    # The forward.

    def run(self, h, carry: dict, cache, *, carry_roles=(), phase: str | None = None,
            row_keys=None):
        """Run the segment's layers on ``h`` and ``carry`` against ``cache``,
        the request's stand-in for this segment, or no caches for None.
        Returns the hidden state, every column of it, and the carry.
        ``phase`` (``prefill`` or ``decode``) sets the follower's command
        buffer caps for the run."""
        import mlx.core as mx

        t0 = time.perf_counter_ns()
        mx.eval(h, *carry.values())
        t_eval = time.perf_counter_ns()
        tensors = [protocol.Tensor.from_mx(h, protocol.ROLE_HIDDEN)]
        for i, role in enumerate(carry_roles):
            if role in carry:
                tensors.append(protocol.Tensor.from_mx(carry[role], protocol.ROLE_CARRY + i))
        t_ser = time.perf_counter_ns()
        try:
            handle = cache.ensure() if cache is not None else 0
            t_sent = time.perf_counter_ns()
            reply = self.link.request(Op.FORWARD, model=self.model_id, handle=handle,
                                      tensors=tensors,
                                      meta={"phase": phase} if phase else None)
        except (ClusterLinkError, ClusterRemoteError) as e:
            self._failed(e, request=True)
            raise
        t_reply = time.perf_counter_ns()
        out, out_carry = self._outputs(reply, h, carry_roles, cache, row_keys=row_keys)
        self.ledger.record(phase or "decode", stage_of(
            t0_ns=t0, t_eval_ns=t_eval, t_ser_ns=t_ser, t_sent_ns=t_sent, t_reply_ns=t_reply,
            t_done_ns=time.perf_counter_ns(), stats=reply.stats,
            bytes_out=sum(t.nbytes for t in tensors),
            bytes_in=sum(t.nbytes for t in reply.tensors),
            tokens=_tokens(h)))
        meta = reply.meta or {}
        if cache is not None:
            cache._note(meta)
            cache._evictable = False
        self._note_memory(meta, reset_absent=True)
        if reply.stats is not None:
            self.cache_bytes = int(reply.stats.cache_bytes)
        live = meta.get("live_bytes")
        if not (isinstance(live, int) and not isinstance(live, bool)
                and 0 <= live <= MAX_PEER_BYTES) and reply.stats is not None:
            self.live_bytes = int(reply.stats.cache_bytes)
        return out, out_carry

    def _outputs(self, reply, h, carry_roles, cache=None, *, row_keys=None):
        """The hidden state and carry of a FORWARD's reply: one hidden state
        of the sent shape and the carry roles of the segment, each integer
        one in the range its family declares (``carry_ranges``) for the
        split model that runs on this thread. Anything else closes the
        link."""
        want = tuple(h.shape)
        meta = reply.meta or {}
        if cache is not None:
            cols = int(h.shape[1]) if h.ndim > 1 else 0
            max_keys = int(cache.size()) + cols
            size = meta.get("size")
            if isinstance(size, int) and not isinstance(size, bool) and size > max_keys:
                raise self.bad_reply(
                    f"a FORWARD reply reports cache size {size}, past {max_keys}"
                )
        ranges = self._ranges(h, cache, meta, row_keys=row_keys)
        hidden = [t for t in reply.tensors if t.role == protocol.ROLE_HIDDEN]
        bad = None
        if len(hidden) != 1 or tuple(hidden[0].shape) != want or hidden[0].dtype not in _FLOATS:
            got = [tuple(t.shape) for t in hidden]
            bad = f"a FORWARD reply's hidden state is {got}, not one float of shape {want}"
        carry: dict = {}
        for t in reply.tensors:
            if bad is not None or t.role == protocol.ROLE_HIDDEN:
                continue
            i = t.role - protocol.ROLE_CARRY
            if not 0 <= i < len(carry_roles) or carry_roles[i] in carry or t.dtype not in _CARRY:
                bad = f"a FORWARD reply's tensor of role {t.role:#x} is no carry of the segment"
                continue
            why = None if ranges is None else carry_problem(carry_roles[i], t,
                                                            ranges.get(carry_roles[i]))
            if why is not None:
                bad = f"a FORWARD reply's carry is out of range: {why}"
                continue
            carry[carry_roles[i]] = t.to_mx()
        if bad is not None:
            raise self.bad_reply(bad)
        return hidden[0].to_mx(), carry

    def _ranges(self, h, cache, meta: dict, *, row_keys=None) -> dict | None:
        """The carry ranges of the split model whose forward runs on this
        thread (``memory.bound``), for a hop of ``h`` over the stand-in
        ``cache``, bounded by ``cache.size() + cols`` (never widened by an
        untrusted ``meta['size']``); None outside one. Its rows may be a
        batch's whatever the stand-in says, as a prefix merge makes one."""
        from gmlx.memory.reclaim import bound_split

        split = bound_split()
        if split is None or self not in getattr(split, "hops", ()):
            return None
        rows, cols = (int(h.shape[0]), int(h.shape[1])) if h.ndim > 1 else (1, 0)
        held = int(cache.size()) if cache is not None else 0
        keys = held + cols
        return carry_ranges(split.adapter, split.adapter.trunk_of(split.owner), rows=rows,
                            cols=cols, keys=keys, batch=rows > 1, row_keys=row_keys)

    def bad_reply(self, why: str) -> ClusterProtocolError:
        """Close the link over a reply that is not what the segment makes,
        and return the error to raise."""
        self.link.close(why)
        self.broken = self.broken or f"{self.peer}: {why}"
        return ClusterProtocolError(f"{self.peer}: {why}", peer=self.peer)

    def check_link(self) -> str | None:
        """``broken``, after a look at the link while no op holds it: one
        the follower closed since the last op, as it does when it evicts
        the segment or stops, breaks the hop."""
        if self.broken is None and self.link.ended():
            why = self.link.close_reason
            self.broken = f"{self.peer}: the link is closed" + (f": {why}" if why else "")
        return self.broken

    def _failed(self, e: Exception, *, request: bool = False) -> None:
        """``request``: the op ran on a request's cache, which the follower
        holds while the split stands."""
        if isinstance(e, ClusterRemoteError) and not (
                e.status in CLOSING or (request and e.status in _DISAGREE)):
            return
        if self.broken is None:
            self.broken = self._reason(e)

    def _reason(self, e: Exception) -> str:
        """Why the hop broke, led by the Mac's name, once. A transport
        error names the socket's address, a deadline the Mac, and a
        follower's answer may carry its own name after the status."""
        own = f"{self.peer}: "
        if isinstance(e, ClusterRemoteError):
            try:
                name = Status(e.status).name
            except ValueError:
                name = f"status {e.status}"
            said = e.message[len(own):] if e.message.startswith(own) else e.message
            return f"{own}{name}: {said}" if said else f"{own}{name}"
        text = str(e)
        return text if text.startswith(own) else f"{own}{text}"

    # Snapshots the follower dropped.

    def watch_prefix_cache(self, manager) -> None:
        """``manager`` stored a cache of this segment: the entries of it
        that hold a snapshot the follower drops are dropped as the drop is
        named."""
        with self._watch_lock:
            self._watched.add(manager)

    def _evicted(self, handles: list) -> None:
        """The link's ``on_evicted``, on the requesting thread with the link
        held. No prefix cache sends an op while it holds its lock, so taking
        that lock here waits on no link."""
        if not mark_evicted(self, handles):
            return
        with self._watch_lock:
            managers = list(self._watched)
        for manager in managers:
            n = drop_evicted_prefix_entries(manager, self)
            if n:
                _log.info("cluster: %s dropped %d prefix entr%s of layers %d-%d for room",
                          self.peer, n, "y" if n == 1 else "ies", self.start, self.end)

    # The end.

    def unload(self) -> None:
        """Send UNLOAD and close the link. A link already closed is left as
        it is; the follower freed its caches when it closed."""
        try:
            if not self.link.closed:
                self.link.request(Op.UNLOAD, model=self.model_id)
        except (ClusterLinkError, ClusterRemoteError) as e:
            _log.info("cluster: the unload of layers %d-%d on %s failed: %s",
                      self.start, self.end, self.peer, e)
        finally:
            self.link.bye()
            # A closed link may outlive the split; it keeps no hop alive.
            self.link.on_evicted = self.link.on_draining = None
