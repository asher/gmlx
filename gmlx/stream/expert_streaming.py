"""MoE expert streaming: CPU offload install, GPU residency, prefill step."""
from __future__ import annotations

import functools
import math
import os
import random
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx_kquant as kq
import numpy as np
from mlx.utils import tree_flatten

from gmlx.device import metal_info, metal_value, stream_budget_bytes
from gmlx.envflags import env_bool, env_int
from gmlx.gen.prefill_decay import credit_streamed, end_build_credit
from gmlx.load import loadlog
from gmlx.load.loader import (
    _PHASE,
    _STREAM_GPU_TOKENS_DEFAULT,
    _STREAM_PREFETCH_MIN_TOKENS,
    _STREAMING_PREFILL_STEP,
    _STREAMING_PREFILL_STEP_BY_MODEL_TYPE,
    _arena_row_kernels,
    _arena_split_max_tokens,
    _arena_stage_max_tokens,
    _kq_expert_gpu_ok,
    _lookahead_default,
    _phase_token,
    _resolve_feeder_defaults,
    _split_beats_ring,
    _stream_gpu_tokens,
    _switch_num_experts,
    moe_streaming_active,
)
from gmlx.upstream.patching import root

from .budget import (_decode_arena_bytes, _prefill_ring_reason,
                     _ram_floor_bytes, arena_ceiling_bytes,
                     outside_ceiling_bytes, pool_override)
from .budget import pool_bytes as _priced_pool_bytes
from .stack_unmap import STAMP as _STACKS_STAMP
from .stack_unmap import stacks_remapped, unmap_stacks
from gmlx.memory.limits import (_neutralize_wired_limit_sweep,
                          configure_cpu_device)


def _ph_li(ph, li, key, dt):
    """Per-layer phase sums (GMLX_DECODE_PHASE_LAYERS=1 prints them)."""
    d = ph.setdefault("by_li", {}).setdefault(li, {})
    d[key] = d.get(key, 0.0) + dt


def _la_observe(ph, li, la_sync):
    """Score a layer's actual routing (rank gate, probe), timed into the la
    bucket. Host only, so it can run beside the layer's gather."""
    if ph is None:
        la_sync.observe()
        return
    t = time.perf_counter()
    la_sync.observe()
    dt = time.perf_counter() - t
    ph["la"] += dt
    _ph_li(ph, li, "la", dt)


# Submit a staged layer's expert gather as soon as it is built, so the GPU
# runs it while the host builds the next layer's graph. The next layer's
# router eval is still the fence that orders it before any slot overwrite.
_ASYNC_GATHER = env_bool("GMLX_DECODE_ASYNC_GATHER", True)

# SwitchGLU sorts a call from this many routed rows, and kq picks the
# kernel of a sorted call by the expert count.
_SORTED_ROWS = 64


# MoE expert CPU offload (hybrid GPU+CPU inference)
#
# On unified memory the GPU constraint is the wired limit, not a separate
# VRAM pool: Metal-resident buffers must be wired, while CPU-consumed mmap
# pages ride the page cache (evictable, can exceed RAM). For fine-grained MoE
# the routed expert stacks are ~90-95% of the bytes but each expert is read
# with probability top_k/n_experts per token, while the every-token layers
# (attention, norms, routers, shared experts, embeddings, KV cache) are read
# every token.
# Running the SwitchGLU expert containers on the CPU stream therefore keeps
# those hot layers + KV on GPU while the expert wire bytes stay file-backed in
# the page cache when the GPU is idle, and the kquant gather op executes on
# its threaded CPU path. MLX's cross-stream dependency tracking handles the
# GPU->CPU->GPU handoff inside each MoE layer (zero-copy - same pages).
#
# Residency (measured): Metal wires only what GPU work references or what
# sits in MLX's residency set - unreferenced file-backed buffers stay
# evictable page cache even under full memory pressure. The one hazard is
# mlx-lm's generation-time wired-limit bump (see
# _neutralize_wired_limit_sweep): MLX services a raised wired limit by
# sweeping every live buffer into the residency set, offloaded experts
# included. Models larger than the wired budget therefore run in streaming
# mode: the sweep is neutralized and GPU prefill routing is forced off, so
# the GPU never references (and never wires) expert bytes, and the page
# cache streams them from disk.
#
# Prefill staging: at decode each expert sees ~top_k/n_experts of one token,
# but a prefill chunk makes every expert hot with tens of rows each - a GEMM
# workload where the CPU (~1.5 TFLOP/s) is the wrong device. Calls with at
# least GMLX_STREAM_GPU_TOKENS tokens therefore run on the default (GPU)
# stream against the same zero-copy buffers - no copies, no staging; the
# driver wires the touched expert bytes for the duration of the work and
# releases them when the GPU goes idle. Threshold 0 disables GPU routing
# (pure CPU experts, the conservative choice when the model is far larger
# than RAM and prefill-wiring every expert is undesirable).
#
# Cost model (measured): offloaded decode pays a per-layer surcharge of
# genuine CPU dot compute plus per-layer stream fences and CPU-pool
# wake-from-idle (3 wakes per layer, one per gather; the wake cost grows
# when the pool sits idle between layers while the GPU runs the
# every-token layers).
# Routing every call to the GPU stream instead (GMLX_STREAM_GPU_TOKENS=1,
# no CPU hop) runs ~3.7x faster on a fits-in-RAM MoE, so in-RAM the CPU
# offload is for the over-budget regime, not the fast path.

_CPU_OFFLOAD_CLASS_CACHE: dict = {}


def configure_stream_cpu(
    model,
    gguf_path: str | None = None,
    feeder_prefill: bool | None = None,
    feeder_decode: bool | None = None,
    fast_disk: str | None = None,
    prefill_step: int | None = None,
):
    """Whole-model CPU streaming (``--stream-cpu``): run the model on the CPU
    device with the streaming-expert machinery always engaged.

    ``--stream-cpu`` is an explicit opt-in into the CPU/over-RAM path, so it
    forces streaming (``force_stream=True``) regardless of model size - experts
    run on the CPU stream whether or not the model fits the wired budget (a
    fits-in-RAM model is then served from the page cache rather than faulting
    from disk; for the faster all-GPU path on a model that fits, omit
    ``--stream-cpu``). gmlx reads the Metal device's budget through
    ``gmlx.device`` whatever the default device is. ``mx.device_info()``
    then answers with the Metal device's info too, for mlx-vlm's own reads
    of it (the APC working set), which would otherwise see the CPU's.
    Returns ``(n_wrapped, offloaded_bytes)``.
    """
    from gmlx.device import has_working_set

    try:
        gpu_info = metal_info()
    except Exception:
        gpu_info = None
    configure_cpu_device()
    if has_working_set(gpu_info):
        mx.device_info = lambda: gpu_info
    return install_expert_streaming(
        model,
        gguf_path=gguf_path,
        force_stream=True,
        feeder_prefill=feeder_prefill,
        feeder_decode=feeder_decode,
        fast_disk=fast_disk,
        prefill_step=prefill_step,
    )


def install_unflagged_tables(model, gguf_path: str | None, *,
                             feeder_prefill: bool | None = None,
                             feeder_decode: bool | None = None,
                             fast_disk: str | None = None,
                             prefill_step: int | None = None,
                             stats_verbose: bool | None = None) -> bool:
    """The install of a load with no stream placement that fits the
    budget, or the memory free now, without its tables, on an arch
    that gathers them per layer (``capacity.gathered_table_bytes``). Its
    own ladder serves the tables
    from the file on the CPU stream and keeps the experts in memory when
    the memory free now holds them; else the experts stream, with the
    stream line. Any other MoE the check before the load kept in memory
    (``table_stream.guard_resident_wire``) wires in chunks here
    (``_wire_plain_resident``), and its experts stream if the wire stops.
    A load the serve check found short
    (``table_stream.stream_experts_for_memory``) streams its experts
    without the wire. Call it after the load, before any GPU work on the model and before
    a sticky wire. True when it installed. False, with nothing changed,
    on any other load or on a model installed already.

    A load the check before it cleared to hold its per-layer tables
    (``table_stream.hold_gathered_tables``) wires them with the rest, and
    registers them as reclaimable (``table_hold.hold``). When that wire
    stops, the tables are read from the file and the rest is judged and
    wired as on a load that reads them from the file from the start."""
    if not gguf_path or hasattr(model, "_kq_streaming"):
        return False
    from gmlx.serve.capacity import gathered_table_bytes
    from gmlx.stream.table_stream import (drop_gathered_tables,
                                          experts_stream_for_memory,
                                          guard_resident_wire,
                                          guarded_wire_keep,
                                          hold_gathered_tables,
                                          resident_wire_guarded,
                                          stream_experts_for_memory)

    guarded = resident_wire_guarded(gguf_path)
    keep = guarded_wire_keep(gguf_path)
    guard_resident_wire(gguf_path, False)
    fallback = experts_stream_for_memory(gguf_path)
    stream_experts_for_memory(gguf_path)
    if not fallback and not gathered_table_bytes(gguf_path):
        held = hold_gathered_tables(model, gguf_path)
        if not guarded or _wire_plain_resident(model, gguf_path,
                                               prefill_step=prefill_step,
                                               keep=keep):
            if held:
                from gmlx.stream.table_hold import hold
                from gmlx.stream.table_stream import table_row_record

                # Read from the file by a load that cannot hold it: it
                # gives way first, before the memory settles.
                hold(model, held, record=table_row_record(model),
                     early=True)
            return False
        if held and drop_gathered_tables(model, alone=False):
            loadlog.warn(f"[stream] the wire stopped: the tables held in "
                         f"memory, {held / 1e9:.1f} GB, are read from the "
                         "file, and the rest is judged again without them")
        else:
            fallback = "unwired"
        # The memory the wire found short holds no table either: the
        # tables held as their bytes are read from the file, as a
        # streamed load reads them.
        from gmlx.stream.table_pread import drop_held_tables

        dropped = drop_held_tables(model)
        if dropped:
            loadlog.warn(f"[stream] the wire stopped: the tables held in "
                         f"memory, {dropped / 1e9:.1f} GB, are read from "
                         "the file")
    install_expert_streaming(
        model, gguf_path=gguf_path, feeder_prefill=feeder_prefill,
        feeder_decode=feeder_decode, fast_disk=fast_disk,
        prefill_step=prefill_step, stats_verbose=stats_verbose,
        force_stream=bool(fallback), fallback=fallback,
        wire_keep=keep if guarded else (None, 0))
    return True


# The chunked wire's wait under a chunk's line: a rise of unwired memory
# smaller than _WIRE_MIN_RISE does not count, the wait stops once unwired
# memory has not risen for _WIRE_STALL_S, and the waits of one wire add
# up to at most _WIRE_WAIT_S.
_WIRE_STALL_S = 1.0
_WIRE_MIN_RISE = 256 << 20
_WIRE_WAIT_S = 10.0


class _ChunkGuard:
    """Before each chunk of a resident wire: True once unwired RAM, read
    live (``budget.unwired_cleared``: a load's read, which clears MLX's
    cache once after a landing of peer bytes), covers ``keep`` plus the
    chunk.
    With the pre-load check's keep, that check runs again before each
    chunk: each chunk takes its bytes out of unwired RAM, so a wire the
    check passed goes through, unless another process wires more or the
    wire costs more than its estimate. A chunk past the free and
    file-backed pages has the kernel compress other apps' memory for it.
    Short of the line, it waits while unwired memory rises, and stops on
    a stall or once the wire has waited ``wait_s`` in all. ``last``,
    ``line`` and ``pending`` keep the final reading, the line it was
    judged on and the chunk's bytes."""

    def __init__(self, keep: float, *, stall_s: float | None = None,
                 wait_s: float | None = None,
                 min_rise: int | None = None, step_s: float = 0.05):
        self.keep = int(keep)
        self.stall_s = _WIRE_STALL_S if stall_s is None else stall_s
        self.wait_s = _WIRE_WAIT_S if wait_s is None else wait_s
        self.min_rise = _WIRE_MIN_RISE if min_rise is None else min_rise
        self.step_s = step_s
        self.waited = 0.0
        self.last: int | None = None
        self.line = 0
        self.pending = 0

    def __call__(self, nbytes: int) -> bool:
        from gmlx.stream import budget

        self.pending = int(nbytes)
        self.line = self.keep + self.pending
        start = since = time.monotonic()
        best = None
        try:
            while True:
                self.last = budget.unwired_cleared()
                if self.last is None or self.last >= self.line:
                    return True
                now = time.monotonic()
                if best is None or self.last >= best + self.min_rise:
                    best, since = self.last, now
                elif now - since >= self.stall_s:
                    return False
                if self.waited + now - start >= self.wait_s:
                    return False
                time.sleep(self.step_s)
        finally:
            self.waited += time.monotonic() - start


def _install_gpu_residency(model, moe_modules, *,
                           skip_ids=frozenset(),
                           include_expert_stacks: bool = False,
                           room: int | None = None,
                           chunk_bytes: int | None = None,
                           guard=None, say: bool = True) -> bool:
    """Wire every non-expert weight buffer into the Metal residency set,
    so command buffers stop re-wiring the every-token weights' pages on
    every use (the
    per-use wiring is what an unswept streaming install pays instead of
    the neutralized wire-everything sweep).

    ``skip_ids``: arrays that must NOT be inserted - streamed lookup
    tables (a residency insert wires the buffer as surely as a GPU op).
    ``include_expert_stacks``: table-only streaming keeps the experts
    resident, so the GB-scale-stack belt is lifted and they are wired
    with everything else.

    ``room``: bytes of the working set the arena, the ring and other live
    installs have not taken. This runs last, so it is the one step that
    can push their sum past the set; a residency set larger than the
    working set cannot be honored, buys nothing, and has been seen to
    panic the kernel (IOGPUGroupMemory). The room is an estimate - the
    arena is charged from its computed size, before the decode feeder
    exists, so a run that builds no feeder caps tighter than it needs to.
    That costs speed, never correctness, which is why this clamps instead
    of raising.

    ``chunk_bytes`` commits the set that many bytes at a time, each
    commit once ``guard`` passes on its bytes, the first and the last
    partial one too. A refusal stops the wire before that commit, leaves
    every array it inserted in ``model._kq_resident_arrays`` and returns
    False (the caller unwires them). True otherwise. An exception or an
    interrupt takes them back out of the set. ``say=False`` leaves out
    the line of the set it wired."""
    import mlx_kquant as kq

    if not getattr(kq, "residency_insert", None):
        print("[stream] gpu-resident weights unavailable "
              "(mlx-kquant lacks residency ops)")
        return True
    skip = set(skip_ids)
    for mods in moe_modules.values():
        for m in mods:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                w = getattr(getattr(m, attr, None), "weight", None)
                if w is not None:
                    skip.add(id(w))
    inserted = []
    # A plain attribute: in the module tree, the list would count every
    # array it holds a second time in the model's size.
    object.__setattr__(model, "_kq_resident_arrays", inserted)
    nbytes = 0
    pending = 0
    left_out = left_out_bytes = 0
    # A full expert store's planes stand where the mapped stacks did: they
    # are wired with the stacks' share of the set.
    planes = []
    if include_expert_stacks:
        from gmlx.load import expert_store

        planes = expert_store.planes(model)
    plane_ids = {id(a) for a in planes}
    try:
        for a in [a for _, a in tree_flatten(model.parameters())] + planes:
            if id(a) in skip:
                continue
            if (not include_expert_stacks and id(a) not in plane_ids
                    and a.ndim == 3 and a.nbytes > (1 << 30)):
                continue  # belt: any GB-scale stack is an expert container
            if room is not None and nbytes + a.nbytes > room:
                left_out += 1
                left_out_bytes += a.nbytes
                continue
            if kq.residency_insert(a):
                inserted.append(a)
                nbytes += a.nbytes
                pending += a.nbytes
            if chunk_bytes and pending >= chunk_bytes:
                if guard is not None and not guard(pending):
                    return False
                kq.residency_commit()
                pending = 0
        if guard is not None and pending and not guard(pending):
            return False
        if pending or not chunk_bytes:
            kq.residency_commit()
    except BaseException:
        _unwire(model)
        raise
    if not say:
        return True
    n = len(inserted)
    print(f"[stream] gpu-resident weights: {n} buffers "
          f"({nbytes / 1e9:.1f} GB) in the Metal residency set "
          "(GMLX_GPU_RESIDENT=0 disables)")
    if left_out:
        print(f"[stream] gpu-resident weights: {left_out} buffers "
              f"({left_out_bytes / 1e9:.1f} GB) left out, since the working set "
              f"has {room / 1e9:.1f} GB free of it")
    return True


def _unwire(model) -> int:
    """Take the arrays a wire inserted back out of the residency set; the
    uncommitted ones of a stopped wire never wire. The kernel unwires the rest
    lazily, and can keep part of them wired until the process exits.
    Returns the bytes taken out."""
    import mlx_kquant as kq

    arrays = getattr(model, "_kq_resident_arrays", None) or []
    for a in arrays:
        kq.residency_erase(a)
    if arrays:
        kq.residency_commit()
    object.__setattr__(model, "_kq_resident_arrays", [])
    return sum(a.nbytes for a in arrays)


def _resident_set(model, total_bytes: int, table_offloaded: int):
    """``(bytes, skip ids)`` of the set the table-only install wires: the
    model's arrays but the streamed tables, with a full expert store's
    planes in place of the placeholders that stand for its stacks. The
    planes are MLX memory not wired yet, which the unwired count still
    holds, so the fit counts them as the wire inserts them."""
    from gmlx.load import expert_store

    stored_bytes, stored_ids = expert_store.held(model)
    plane_bytes = sum(a.nbytes for a in expert_store.planes(model))
    return (total_bytes - table_offloaded - stored_bytes + plane_bytes,
            stored_ids)


def _wire_resident_experts(model, gguf_path, wire_bytes: int, *,
                           budget, prefill_step, skip_ids,
                           keep=(None, 0)) -> bool:
    """The table-only install's resident set (every-token weights and the
    experts) judged against live memory, then wired in chunks, each once
    unwired memory covers it beside the check's keep (``_ChunkGuard``;
    the kernel floor under GMLX_OVERCOMMIT=1). ``keep`` is the KV room
    and extra bytes the check before the load kept
    (``table_stream.guarded_wire_keep``); with no room it is priced here.
    False when it does not fit or the wire stopped, with the line saying
    why; a stopped wire leaves the residency set (``_unwire``). The
    install then streams the experts."""
    from gmlx.stream import budget as bmod

    depth = bmod.wire_room_depth()
    room, extra = keep
    if room is None:
        room = bmod.kv_room_bytes(gguf_path, step=prefill_step, depth=depth,
                                  resident=True)
    check = bmod.check_resident_wire(wire_bytes,
                                     room_bytes=room.bytes + extra,
                                     budget=budget)
    if not check.fits:
        loadlog.warn(f"[stream] {check.line(room, depth)}")
        return False
    if not env_bool("GMLX_GPU_RESIDENT", True):
        return True
    return _chunked_wire(model, check, room=room, depth=depth,
                         skip_ids=skip_ids)


def _chunked_wire(model, check, *, room, depth, skip_ids=frozenset(),
                  say: bool = True) -> bool:
    """Wire the model's weights but ``skip_ids`` in chunks, each once
    unwired memory covers it beside ``check``'s keep (``_ChunkGuard``;
    the kernel floor under GMLX_OVERCOMMIT=1), the set clamped to the
    check's budget. A set no larger than ``WIRE_EXEMPT_BYTES`` has no
    guard. False when the wire stopped, with the line saying why and
    the set taken back out (``_unwire``). A guarded wire waits for the
    load's page-cache populate to finish first."""
    from gmlx.load.populate import finish_all
    from gmlx.stream import budget as bmod

    guard = None
    if check.wire_bytes > bmod.WIRE_EXEMPT_BYTES:
        guard = _ChunkGuard(bmod.kernel_floor_bytes() if bmod.overcommit()
                            else check.keep_bytes)
        finish_all(log=loadlog.info)
    if (_install_gpu_residency(model, {}, skip_ids=skip_ids,
                               include_expert_stacks=True,
                               room=check.budget_bytes,
                               chunk_bytes=bmod.wire_chunk_bytes(),
                               guard=guard, say=say) is not False
            or guard is None):
        return True
    # The chunk the guard refused was inserted, never committed.
    wired = _unwire(model) - guard.pending
    loadlog.warn("[stream] " + check.stop_line(
        wired=wired, unwired=guard.last or 0, need=guard.line,
        room=room, depth=depth))
    return False


def _wire_plain_resident(model, gguf_path, *, prefill_step,
                         keep=(None, 0)) -> bool:
    """The chunked wire of a plain MoE load that the check before the
    load kept in memory (``table_stream.guard_resident_wire``), the
    table-only install's wire for the whole model (``_chunked_wire``).
    The wire leaves the pages in the page cache and hands the set back
    to MLX's own residency, which wires it at the first generation.
    That check judged the whole set, and only the chunk guard judges
    it here: the load leaves the weights in the page cache, so a second
    check would read about the same memory. ``keep`` is the KV room and
    extra bytes that check kept (``table_stream.guarded_wire_keep``);
    with no room it is priced here. False when the wire stopped; the
    experts then stream. GMLX_GPU_RESIDENT=0 skips the wire."""
    import mlx_kquant as kq

    from gmlx.device import cpu_default_device
    from gmlx.stream import budget as bmod

    if (cpu_default_device() or not mx.metal.is_available()
            or not getattr(kq, "residency_insert", None)
            or not env_bool("GMLX_GPU_RESIDENT", True)):
        # The warm touch skipped a guarded load's arrays, and with them
        # its populate wait: the first prefill must not race the readers.
        from gmlx.load.populate import finish_all

        finish_all(log=loadlog.info)
        return True
    total = sum(a.nbytes for _, a in tree_flatten(model.parameters()))
    depth = bmod.wire_room_depth()
    room, extra = keep
    if room is None:
        room = bmod.kv_room_bytes(gguf_path, step=prefill_step, depth=depth,
                                  resident=True)
    check = bmod.WireCheck(total, None,
                           bmod.wire_keep_bytes(room.bytes + extra),
                           stream_budget_bytes(), ram_bytes=bmod.ram_bytes())
    if not _chunked_wire(model, check, room=room, depth=depth, say=False):
        return False
    _unwire(model)
    return True


def _physical_ram() -> int:
    ram = int((metal_info() or {}).get("memory_size", 0)) if mx.metal.is_available() else 0
    if not ram:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return ram


def _set_allocator_limits(tracked_bytes: int, pool_bytes: int | None = None) -> None:
    """MLX's allocator counts the file-backed weights as active memory,
    which on a streamed model sits past its default memory limit, so each
    eval waited for the GPU work in flight to finish. Raise the memory
    limit past the tracked bytes and let the cache limit bound the pool.
    MLX caps the gc limit at 0.95 of the working set whatever the memory
    limit, so a cache miss under pressure still releases the pool. The
    pool is the one the KV room prices (``pool_bytes``,
    ``budget.pool_bytes``): it fills to its limit under prefill, and the
    live activations sit on top of it, so the room holds both. Without a
    room it is budget.pool_bytes(0), 4 GiB. GMLX_STREAM_ALLOC_LIMITS=0
    keeps the defaults; GMLX_STREAM_CACHE_GB sizes the pool, read once,
    by budget.pool_override, for the room and this limit alike."""
    if not env_bool("GMLX_STREAM_ALLOC_LIMITS", True) or not mx.metal.is_available():
        return
    limit = int(tracked_bytes + 2 * _physical_ram())
    cache = _priced_pool_bytes(0) if pool_bytes is None else int(pool_bytes)
    raw = os.environ.get("GMLX_STREAM_CACHE_GB", "")
    if raw and pool_override() is None:
        how = f"GMLX_STREAM_CACHE_GB={raw} is not a number of GB, ignored"
    elif raw:
        how = "GMLX_STREAM_CACHE_GB"
    elif pool_bytes is not None:
        how = "priced in the KV room; GMLX_STREAM_CACHE_GB overrides"
    else:
        how = "GMLX_STREAM_CACHE_GB sizes it"
    from gmlx.memory import limits as _limits

    with _limits.LIMIT_LOCK:
        _limits.hold_memory_limit(
            "expert_streaming", limit, how="raise", holder="expert_streaming"
        )
        _limits.hold_cache_limit(
            "expert_streaming", cache, how="set", holder="expert_streaming"
        )
    loadlog.info(
        f"[stream] allocator: memory limit {limit / 1e9:.0f} GB, past the "
        f"tracked file-backed bytes; buffer cache {cache / 1e9:.1f} GB "
        f"({how}, GMLX_STREAM_ALLOC_LIMITS=0 keeps the MLX defaults)"
    )


_NO_EXPERT_LOGGED: set = set()
_UNSHED_NOTED = False


def _note_unshed() -> None:
    global _UNSHED_NOTED
    if not _UNSHED_NOTED:
        _UNSHED_NOTED = True
        print("[stream] --moe-layer-shed: layers that cannot keep their "
              "top expert run in full")


# The CPU forwards below pass this stream to every op. A ``with
# mx.stream(mx.cpu)`` scope would set MLX's default device, which is one
# for the whole process: while it is held, ops another thread builds with
# no stream named, a GPU engine's among them, run on the CPU too.
_CPU = mx.cpu


@partial(mx.compile, shapeless=True)
def _swiglu_on_cpu(gate, x):
    """mlx-lm's ``swiglu``, ``nn.silu(gate) * x``, compiled to the CPU
    kernel the CPU default device compiles it to: the same bits."""
    return mx.multiply(mx.multiply(gate, mx.sigmoid(gate, stream=_CPU), stream=_CPU),
                       x, stream=_CPU)


@partial(mx.compile, shapeless=True)
def _gelu_on_cpu(x):
    """``nn.gelu`` on the CPU stream, as ``_swiglu_on_cpu``."""
    erf = mx.erf(mx.divide(x, math.sqrt(2), stream=_CPU), stream=_CPU)
    return mx.divide(mx.multiply(x, mx.add(1, erf, stream=_CPU), stream=_CPU), 2,
                     stream=_CPU)


@partial(mx.compile, shapeless=True)
def _relu2_on_cpu(x):
    """``nn.relu2`` on the CPU stream, as ``_swiglu_on_cpu``."""
    return mx.square(mx.maximum(x, 0, stream=_CPU), stream=_CPU)


# The activations of the streamed MoE families below, each traced op on the
# CPU stream, compiled where the model's own form is and as it is, so the
# CPU kernel and its bits are the ones the CPU default device gave.


def _gelu_approx_ops(x):
    """``nn.gelu_approx``'s ops on the CPU stream."""
    t = mx.clip(x, -10, 10, stream=_CPU)
    cube = mx.multiply(0.044715, mx.power(t, 3, stream=_CPU), stream=_CPU)
    inner = mx.multiply(math.sqrt(2 / math.pi), mx.add(t, cube, stream=_CPU),
                        stream=_CPU)
    u = mx.add(1, mx.tanh(inner, stream=_CPU), stream=_CPU)
    v = mx.stop_gradient(u, stream=_CPU)
    return mx.add(
        mx.multiply(mx.multiply(0.5, x, stream=_CPU), v, stream=_CPU),
        mx.multiply(mx.multiply(0.5, t, stream=_CPU),
                    mx.subtract(u, v, stream=_CPU), stream=_CPU),
        stream=_CPU)


_gelu_approx_on_cpu = partial(mx.compile, shapeless=True)(_gelu_approx_ops)


@partial(mx.compile, shapeless=True)
def _gelu_fast_on_cpu(x):
    """``nn.gelu_fast_approx`` on the CPU stream."""
    return mx.multiply(x, mx.sigmoid(mx.multiply(1.702, x, stream=_CPU), stream=_CPU),
                       stream=_CPU)


@partial(mx.compile, shapeless=True)
def _geglu_on_cpu(gate, x):
    """gemma4's ``geglu``: ``nn.gelu_approx(gate) * x``."""
    return mx.multiply(_gelu_approx_ops(gate), x, stream=_CPU)


@mx.compile
def _limited_swiglu_on_cpu(gate, up, limit):
    """deepseek-v4's ``_limited_swiglu`` (LimitedSwiGLU)."""
    if limit and limit > 0:
        gate = mx.minimum(gate, limit, stream=_CPU)
        up = mx.clip(up, -limit, limit, stream=_CPU)
    silu = mx.multiply(gate, mx.sigmoid(gate, stream=_CPU), stream=_CPU)
    return mx.multiply(silu, up, stream=_CPU)


def _swiglu_oai_on_cpu(x_gate, x_up, alpha, limit):
    """minimax-m3's ``swiglu_oai`` (SwiGLUOAI), uncompiled as it is."""
    gate = mx.minimum(x_gate, limit, stream=_CPU)
    up = mx.clip(x_up, -limit, limit, stream=_CPU)
    sig = mx.sigmoid(mx.multiply(gate, alpha, stream=_CPU), stream=_CPU)
    return mx.multiply(mx.add(up, 1.0, stream=_CPU),
                       mx.multiply(gate, sig, stream=_CPU), stream=_CPU)


@partial(mx.compile, shapeless=True)
def _situ_on_cpu(gate, up, beta, lb):
    """kimi-k3's ``_situ`` (SituActivation)."""
    a = mx.multiply(
        mx.multiply(beta, mx.tanh(mx.divide(gate, beta, stream=_CPU), stream=_CPU),
                    stream=_CPU),
        mx.sigmoid(gate, stream=_CPU), stream=_CPU)
    if lb > 0.0:
        up = mx.multiply(lb, mx.tanh(mx.divide(up, lb, stream=_CPU), stream=_CPU),
                         stream=_CPU)
    return mx.multiply(a, up, stream=_CPU)


@partial(mx.compile, shapeless=True)
def _oai_swiglu_on_cpu(x_linear, x_glu, alpha: float = 1.702, limit: float = 7.0):
    """gpt-oss's ``swiglu`` (its SwiGLU module)."""
    x_glu = mx.clip(x_glu, a_min=None, a_max=limit, stream=_CPU)
    x_linear = mx.clip(x_linear, a_min=-limit, a_max=limit, stream=_CPU)
    sig = mx.sigmoid(mx.multiply(alpha, x_glu, stream=_CPU), stream=_CPU)
    out_glu = mx.multiply(x_glu, sig, stream=_CPU)
    return mx.multiply(out_glu, mx.add(x_linear, 1, stream=_CPU), stream=_CPU)


def _limited(act):
    return lambda x, gate: _limited_swiglu_on_cpu(gate, x, act.limit)


def _geglu(act):
    return lambda x, gate: _geglu_on_cpu(gate, x)


def _oai_swiglu(act):
    return lambda x, gate: _oai_swiglu_on_cpu(x, gate)


# The GLU activation classes with a form above, by module and name, which
# names the module code each form copies.
_GLU_FORMS = {
    ("gmlx.models.deepseek_v4.model", "LimitedSwiGLU"): _limited,
    ("gmlx._vendor.mlx_vlm.models.deepseek_v4.language", "LimitedSwiGLU"): _limited,
    ("gmlx.models.minimax_m3", "SwiGLUOAI"):
        lambda act: lambda x_up, x_gate: _swiglu_oai_on_cpu(
            x_gate, x_up, act.alpha, act.limit),
    ("gmlx.models.gemma4.language", "GeGLU"): _geglu,
    ("gmlx._vendor.mlx_vlm.models.gemma4_text.language", "GeGLU"): _geglu,
    ("gmlx.models.kimi_k3", "SituActivation"):
        lambda act: lambda x_up, x_gate: _situ_on_cpu(
            x_gate, x_up, act._beta, act._lb),
    ("gmlx._vendor.mlx_lm.models.gpt_oss", "SwiGLU"): _oai_swiglu,
    ("gmlx._vendor.mlx_vlm.models.gpt_oss.language", "SwiGLU"): _oai_swiglu,
}


@functools.cache
def _cpu_kinds():
    """The module types and forwards the CPU forwards below have a form of:
    (SwiGLU types, KQuantSwitchLinear, affine quantized types,
    (NativeFPSwitchLinear, the planar int8 KQuantInt8SwitchLinear),
    SwitchLinear types, mlx-lm SwitchGLU forward,
    mlx-vlm SwitchGLU forward, SwitchMLP forwards, the widest mlx-vlm
    per-position decode)."""
    from mlx_kquant.nn import KQuantSwitchLinear

    from gmlx.load.modules import NativeFPSwitchLinear, switch_cpu_kinds
    from gmlx.load.planar_int8 import KQuantInt8SwitchLinear

    swiglu, affine, *rest = switch_cpu_kinds()
    return (swiglu, KQuantSwitchLinear, affine,
            (NativeFPSwitchLinear, KQuantInt8SwitchLinear), *rest)


def _in_cpu_scope(fn, *args, **kwargs):
    """``fn(*args, **kwargs)`` under the CPU default device."""
    # Module code with no CPU-stream form here names no stream on its ops:
    # the scope moves the default device of the whole process while it
    # builds them.
    with mx.stream(mx.cpu):
        return fn(*args, **kwargs)


def _swiglu_call(x, gate):
    return _swiglu_on_cpu(gate, x)


def _cpu_activation(act, glu: bool):
    """The CPU-stream form of an expert stack's activation module, called
    as the module is. An activation with no such form here runs as itself,
    under the CPU default device."""
    kind = type(act)
    if glu:
        if kind in _cpu_kinds()[0]:
            return _swiglu_call
        form = _GLU_FORMS.get((kind.__module__, kind.__name__))
        if form is not None:
            return form(act)
    elif kind is nn.ReLU2:
        return _relu2_on_cpu
    elif kind is nn.GELU:
        approx = getattr(act, "_approx", None)
        if approx == "none":
            return _gelu_on_cpu
        if approx in ("precise", "tanh"):
            return _gelu_approx_on_cpu
        if approx == "fast":
            return _gelu_fast_on_cpu
    return partial(_in_cpu_scope, act)


def _take_rows(a, ids):
    return mx.take(a, ids, axis=0, stream=_CPU)


def _switch_mlp_cpu(module, x, indices, act):
    """A SwitchMLP forward on the CPU stream for a BF16/F16 stack. MLX's
    CPU gather_mm is float32-only, and an unquantized stack has no
    kquant kernel to route through, so take the routed experts' slices
    from the (file-backed) stacks, upcast just those, and gather over
    local slice ids. Output in x's dtype."""
    ids, indices = _valid_expert_ids(module, indices)
    uniq, local = np.unique(ids, return_inverse=True)
    sel = mx.array(uniq.astype(np.uint32))
    local = mx.array(local.reshape(ids.shape).astype(np.uint32))
    h = mx.expand_dims(x, (-2, -3), stream=_CPU).astype(mx.float32, stream=_CPU)
    for i, lin in enumerate((module.fc1, module.fc2)):
        w = _take_rows(lin["weight"], sel).astype(mx.float32, stream=_CPU)
        h = mx.gather_mm(h, mx.swapaxes(w, -1, -2, stream=_CPU), rhs_indices=local,
                         stream=_CPU)
        if "bias" in lin:
            b = _take_rows(lin["bias"], sel).astype(mx.float32, stream=_CPU)
            h = mx.add(h, mx.expand_dims(_take_rows(b, local), -2, stream=_CPU),
                       stream=_CPU)
        if i == 0:
            h = act(h)
    return mx.squeeze(h, -2, stream=_CPU).astype(x.dtype, stream=_CPU)


def _half_leaf(p) -> bool:
    """Whether an expert stack is an unquantized BF16/F16 SwitchLinear."""
    return (type(p) in _cpu_kinds()[4]
            and p.weight.dtype in (mx.bfloat16, mx.float16))


# The keys of an expert container's stacks: SwitchGLU's, then SwitchMLP's.
_STACK_KEYS = ("gate_proj", "up_proj", "down_proj", "fc1", "fc2")


def _half_state(module) -> int:
    """How many of an expert container's stacks are BF16/F16 SwitchLinear:
    0 none, 1 some, 2 all. Read once into the container; setting one of
    its stacks (``_CPUOffload.__setitem__``) drops it."""
    state = module.__dict__.get("_kq_half")
    if state is None:
        projs = [module[k] for k in _STACK_KEYS if k in module]
        n = sum(map(_half_leaf, projs))
        state = 2 if n == len(projs) else int(n > 0)
        module.__dict__["_kq_half"] = state
    return state


def _switch_glu_cpu(module, x, indices, act, lora=False):
    """A stock SwitchGLU forward on the CPU stream for BF16/F16 stacks,
    as ``_switch_mlp_cpu``: the routed experts' slices upcast and the
    gathers over local slice ids. Output in x's dtype. With ``lora``, the
    delta of the expert LoRA stamps on the down stack added at float32."""
    ids, indices = _valid_expert_ids(module, indices)
    uniq, local = np.unique(ids, return_inverse=True)
    sel = mx.array(uniq.astype(np.uint32))
    local = mx.array(local.reshape(ids.shape).astype(np.uint32))
    h = mx.expand_dims(x, (-2, -3), stream=_CPU).astype(mx.float32, stream=_CPU)

    def lin(p, v):
        w = _take_rows(p["weight"], sel).astype(mx.float32, stream=_CPU)
        y = mx.gather_mm(v, mx.swapaxes(w, -1, -2, stream=_CPU), rhs_indices=local,
                         stream=_CPU)
        if "bias" in p:
            b = _take_rows(p["bias"], sel).astype(mx.float32, stream=_CPU)
            y = mx.add(y, mx.expand_dims(_take_rows(b, local), -2, stream=_CPU),
                       stream=_CPU)
        return y

    h = act(lin(module.up_proj, h), lin(module.gate_proj, h))
    y = lin(module.down_proj, h)
    if lora:
        from gmlx.load.modules import expert_lora_delta

        d = expert_lora_delta(module.down_proj, h, indices, indices, stream=_CPU)
        y = mx.add(y, d.reshape(y.shape, stream=_CPU), stream=_CPU)
    return mx.squeeze(y, -2, stream=_CPU).astype(x.dtype, stream=_CPU)


def _kq_segment_loop(p, x, indices) -> bool:
    """Whether a sorted KQuantSwitchLinear call takes its loop of one
    matmul per expert segment under the CPU default device: its segment
    arm there starts at KQ_SWITCH_GEMM_MIN_ROWS rows when that is set,
    else at 512, and yields to gather_qmm where the layer prefers that."""
    rows = indices.size
    if not (indices.ndim == 1 and x.ndim == 3 and x.shape[0] == rows
            and x.shape[1] == 1):
        return False
    pinned = os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS")
    if pinned:
        arm = int(pinned) > 0 and rows >= int(pinned)
    else:
        arm = rows >= 512
    return arm and not p._nax_gather_preferred(rows, x.shape[-1])


def _kq_segments_cpu(p, x, indices):
    """KQuantSwitchLinear's segment loop on the CPU stream: the rows of
    each expert, in sorted order, through that expert's matmul."""
    w, s, codec, out_scale = p["weight"], p["scales"], p.kquant_type, p.get("out_scale")
    xf = mx.reshape(x, (indices.size, x.shape[-1]), stream=_CPU)
    counts = np.bincount(np.array(indices), minlength=w.shape[0])
    experts = np.flatnonzero(counts)
    cuts = np.cumsum(counts[experts])[:-1].tolist()
    parts = mx.split(xf, cuts, axis=0, stream=_CPU) if cuts else [xf]
    outs = []
    for e, part in zip(experts.tolist(), parts):
        os_e = out_scale
        if out_scale is not None and out_scale.ndim != 1:
            os_e = mx.take(out_scale, e, axis=0, stream=_CPU)
        outs.append(kq.quantized_matmul(part, mx.take(w, e, axis=0, stream=_CPU), s,
                                        codec, transpose=True, out_scale=os_e,
                                        stream=_CPU))
    y = mx.concatenate(outs, stream=_CPU) if len(outs) > 1 else outs[0]
    return mx.expand_dims(y, 1, stream=_CPU)


def _switch_proj_cpu(p, x, indices, sort=False):
    """An expert projection's gather on the CPU stream, the op its own
    forward runs off the GPU, sorted or not. A projection type with no
    such form here (a wrapped or adapted one) runs as itself, under the
    CPU default device."""
    _, kq_lin, affine, native, plain, *_ = _cpu_kinds()
    kind = type(p)
    # An expert LoRA stamp (_kq_lora) is no part of the leaf's own call: the
    # container adds its delta.
    if kind is kq_lin:
        if sort and _kq_segment_loop(p, x, indices):
            y = _kq_segments_cpu(p, x, indices)
        else:
            y = kq.gather_qmm(x, p["weight"], p["scales"], p.kquant_type,
                              rhs_indices=indices, transpose=True, sorted_indices=sort,
                              out_scale=p.get("out_scale"), stream=_CPU)
    elif kind in affine:
        y = mx.gather_qmm(x, p["weight"], p["scales"], p.get("biases"),
                          rhs_indices=indices, transpose=True, group_size=p.group_size,
                          bits=p.bits, mode=p.mode, sorted_indices=sort, stream=_CPU)
    elif kind is native[0]:
        y = mx.gather_qmm(x, p["weight"], p["scales"], rhs_indices=indices,
                          transpose=True, group_size=p.group_size, bits=p.bits,
                          mode=p.mode, sorted_indices=sort, stream=_CPU)
    elif kind is native[1]:
        y = _planar_int8_cpu(p, x, indices)
        if y is None:
            return _in_cpu_scope(p, x, indices, sorted_indices=sort)
    elif kind in plain and p.weight.dtype == mx.float32:
        y = mx.gather_mm(x, mx.swapaxes(p["weight"], -1, -2, stream=_CPU),
                         rhs_indices=indices, sorted_indices=sort, stream=_CPU)
    elif kind in plain and p.weight.dtype in (mx.bfloat16, mx.float16):
        return _half_proj_cpu(p, x, indices, sort)
    else:
        return _in_cpu_scope(p, x, indices, sorted_indices=sort)
    if "bias" in p:
        y = mx.add(y, mx.expand_dims(_take_rows(p["bias"], indices), -2, stream=_CPU),
                   stream=_CPU)
    return y


def _half_proj_cpu(p, x, indices, sort):
    """A BF16/F16 stack's gather on the CPU stream, beside quantized stacks
    of the same expert forward: as ``_switch_glu_cpu``'s projections, the
    routed experts' slices upcast and gathered over local slice ids, which
    keep a sorted call sorted. Output in the dtype the stack's own forward
    gives, x's, the weight's and the bias's promoted."""
    w = p["weight"]
    uniq, local = np.unique(np.array(indices), return_inverse=True)
    sel = mx.array(uniq.astype(np.uint32))
    local = mx.array(local.reshape(indices.shape).astype(np.uint32))
    ws = _take_rows(w, sel).astype(mx.float32, stream=_CPU)
    y = mx.gather_mm(x.astype(mx.float32, stream=_CPU),
                     mx.swapaxes(ws, -1, -2, stream=_CPU), rhs_indices=local,
                     sorted_indices=sort, stream=_CPU)
    # MLX promotes BF16 with F16, and either with float32, to float32.
    out = x.dtype if x.dtype == w.dtype else mx.float32
    if "bias" in p:
        bias = p["bias"]
        out = out if bias.dtype == out else mx.float32
        b = _take_rows(bias, sel).astype(mx.float32, stream=_CPU)
        y = mx.add(y, mx.expand_dims(_take_rows(b, local), -2, stream=_CPU),
                   stream=_CPU)
    return y.astype(out, stream=_CPU)


def _planar_int8_cpu(p, x, indices):
    """KQuantInt8SwitchLinear's gather off the GPU: the routed experts'
    rows dequantized and one matmul a row, on the CPU stream. None for a
    call with no rows."""
    w, qs = p["weight"], p["qscale"]
    _, n, k = w.shape
    lead = indices.shape
    flat = indices.reshape(-1, stream=_CPU)
    rows = int(flat.shape[0])
    if rows == 0:
        return None
    if x.ndim >= 2 and x.shape[-2] == 1:
        xb = mx.broadcast_to(x, (*lead, 1, k), stream=_CPU).reshape(rows, k,
                                                                    stream=_CPU)
    else:
        xb = x.reshape(rows, k, stream=_CPU)
    ws = kq.planar_int8_dequantize(_take_rows(w, flat), _take_rows(qs, flat),
                                   dtype=xb.dtype, stream=_CPU)
    y = mx.matmul(mx.expand_dims(xb, 1, stream=_CPU),
                  mx.swapaxes(ws, -1, -2, stream=_CPU), stream=_CPU)
    return mx.squeeze(y, -2, stream=_CPU).reshape(*lead, 1, n, stream=_CPU)


def _sort_cpu(h, indices):
    """mlx-lm's _gather_sort on the CPU stream: the rows of ``h`` sorted by
    expert, the sorted ids, the inverse order and the order."""
    k = indices.shape[-1]
    # The array methods: mx.flatten costs some 10 us more a call.
    flat = indices.flatten(stream=_CPU)
    order = mx.argsort(flat, stream=_CPU)
    inv = mx.argsort(order, stream=_CPU)
    rows = mx.take(h.flatten(0, -3, stream=_CPU),
                   mx.floor_divide(order, k, stream=_CPU), axis=0, stream=_CPU)
    return rows, mx.take(flat, order, axis=0, stream=_CPU), inv, order


def _unsort_cpu(y, inv, indices):
    return mx.unflatten(mx.take(y, inv, axis=0, stream=_CPU), 0, indices.shape,
                        stream=_CPU)


def _mix_cpu(y, scores):
    """The routed sum over the expert axis, weighted by ``scores``."""
    w = mx.expand_dims(scores, -1, stream=_CPU).astype(y.dtype, stream=_CPU)
    return mx.sum(mx.multiply(y, w, stream=_CPU), -2, stream=_CPU)


def _lora_glu_cpu(module, x, indices, base, args, mlp_types):
    """gmlx's expert LoRA SwitchGLU forward (``_LoRASwitchGLU``) on the CPU
    stream as it runs off the GPU: with no adapter slot on, its base's
    forward; else the stock branch, its sort and the adapters' delta on
    the down projection, or on BF16/F16 stacks the upcast forward and
    the delta; then its score mix. Expert site capture wraps this."""
    import gmlx.lora_rows as lora_rows
    from gmlx.load.modules import expert_lora_delta, stock_glu_calls

    down = module.down_proj
    lo = down.__dict__.get("_kq_lora")
    extra = down.__dict__.get("_kq_lora_extra") or ()
    stamps = (lo,) + tuple(extra) if lo is not None else ()
    scores = args[0] if args else None
    on = any(not lora_rows.slot_off(e.slot) for e in stamps)
    stock = root(base._kq_lora_base.__call__) in map(root, stock_glu_calls())
    if not on:
        fused = hasattr(module, "_fused_ok")
        return _stock_cpu_forward(module, base._kq_lora_base, x, indices,
                                  args if fused else (), {}, mlp_types, stock)
    act = _cpu_activation(module.activation, glu=True)
    half = _half_state(module)
    if half == 2:
        # MLX's CPU gather_mm is float32-only: the stock branch has no CPU
        # form on BF16/F16 stacks, so the upcast one adds the delta.
        y = _switch_glu_cpu(module, x, indices, act, lora=True)
        if scores is not None and y.ndim == scores.ndim + 1:
            y = _mix_cpu(y, scores)
        return y
    if half:
        _, indices = _valid_expert_ids(module, indices)
    h = mx.expand_dims(x, (-2, -3), stream=_CPU)
    sort = (indices.size >= 64
            and not module.__dict__.get("_kq_arena_rows", False))
    idx, inv, order = indices, None, None
    if sort:
        h, idx, inv, order = _sort_cpu(h, indices)
    up = _switch_proj_cpu(module.up_proj, h, idx, sort)
    gate = _switch_proj_cpu(module.gate_proj, h, idx, sort)
    h = act(up, gate)
    y = _switch_proj_cpu(down, h, idx, sort)
    d = expert_lora_delta(down, h, idx, indices, order, stream=_CPU)
    y = mx.add(y, d.reshape(y.shape, stream=_CPU).astype(y.dtype, stream=_CPU),
               stream=_CPU)
    if sort:
        y = _unsort_cpu(y, inv, indices)
    y = mx.squeeze(y, -2, stream=_CPU)
    if scores is not None and y.ndim == scores.ndim + 1:
        y = _mix_cpu(y, scores)
    return y


def _expert_body_cpu(projs, act, x, indices, sort):
    """mlx-lm's SwitchGLU (up, gate, down) or SwitchMLP (fc1, fc2) body on
    the CPU stream. With ``sort``, the rows sorted by expert as its
    _gather_sort sorts them: the sorted result [pairs, 1, N] and the
    inverse order. Else the result [..., k, 1, N] and None."""
    h = mx.expand_dims(x, (-2, -3), stream=_CPU)
    idx, inv = indices, None
    if sort:
        h, idx, inv, _ = _sort_cpu(h, indices)
    if len(projs) == 2:
        y = _switch_proj_cpu(projs[0], h, idx, sort)
        y = _switch_proj_cpu(projs[1], act(y), idx, sort)
    else:
        up = _switch_proj_cpu(projs[0], h, idx, sort)
        gate = _switch_proj_cpu(projs[1], h, idx, sort)
        y = _switch_proj_cpu(projs[2], act(up, gate), idx, sort)
    return y, inv


def _mixed_body_cpu(module, x, indices, act, per_position):
    """mlx-lm's SwitchGLU or SwitchMLP body on the CPU stream for stacks of
    which some are BF16/F16 (``_half_proj_cpu``) and some quantized, with
    mlx-vlm's per-position decode its body a position at a time (its
    tokenwise route there). Expert site capture wraps this."""
    if "fc1" in module:
        projs = (module.fc1, module.fc2)
    else:
        projs = (module.up_proj, module.gate_proj, module.down_proj)
    # The host ids the upcast stacks take their slices by.
    _, indices = _valid_expert_ids(module, indices)
    if per_position:
        t = x.shape[1]
        xs = mx.split(x, t, axis=1, stream=_CPU)
        ids = mx.split(indices, t, axis=1, stream=_CPU)
    else:
        xs, ids = (x,), (indices,)
    ys = []
    for xi, ii in zip(xs, ids):
        if per_position:
            xi = mx.contiguous(xi, stream=_CPU)
            ii = mx.contiguous(ii, stream=_CPU)
        y, inv = _expert_body_cpu(projs, act, xi, ii, ii.size >= 64)
        if inv is not None:
            y = _unsort_cpu(y, inv, ii)
        ys.append(mx.squeeze(y, -2, stream=_CPU))
    return mx.concatenate(ys, axis=1, stream=_CPU) if per_position else ys[0]


def _glu_body(f, lm_glu, vlm_glu) -> bool:
    """Whether the unwrapped forward ``f`` is a SwitchGLU body, which the
    CPU forms of BF16/F16 stacks reproduce."""
    return f is lm_glu or f is vlm_glu or getattr(f, "_kq_glu_body_on_cpu", False)


def _stock_cpu_forward(module, base, x, indices, args, kwargs, mlp_types,
                       stock_body):
    """The forward that ``base.__call__`` runs off the GPU, built on the
    CPU stream op by op, or None where this has no form of it: then the
    caller runs it under the CPU default device. Covered: the BF16/F16
    stacks of ``_switch_mlp_cpu`` and ``_switch_glu_cpu``, mlx-lm's
    SwitchGLU and SwitchMLP bodies, a BF16/F16 stack in them beside
    quantized ones (``_half_proj_cpu``), mlx-vlm's off its per-position
    decode or, with a BF16/F16 stack, in it,
    the fused kquant SwitchGLU, whose forward off the GPU is that body
    with its score mix, sorted or not, the forwards that are that body
    there (``_kq_glu_body_on_cpu``: the fused native-FP and planar int8
    SwitchGLUs, the load's block-routed mlx-vlm one), and gmlx's expert
    LoRA SwitchGLU."""
    *_, lm_glu, vlm_glu, stock_mlps, vlm_block = _cpu_kinds()
    call = base.__call__
    half = module.__dict__.get("_kq_half")
    if half is None:
        half = _half_state(module)
    if half:
        mlp = isinstance(module, mlp_types)
        if half == 2 and mlp:
            return _switch_mlp_cpu(module, x, indices,
                                   _cpu_activation(module.activation, glu=False))
        # The body under any wrap (a capture's, which hooks these helpers)
        # and in training: under the CPU default device the BF16/F16
        # stacks would run into MLX's float32-only CPU gather_mm.
        if half == 2 and (stock_body or not (args or kwargs) and _glu_body(
                root(call), lm_glu, vlm_glu)):
            return _switch_glu_cpu(module, x, indices,
                                   _cpu_activation(module.activation, glu=True))
        if half == 1 and not (args or kwargs):
            f = root(call)
            if (f in stock_mlps if mlp else _glu_body(f, lm_glu, vlm_glu)):
                per_position = (f is vlm_glu and not module.training
                                and x.ndim == 3 and 1 < x.shape[1] <= vlm_block)
                return _mixed_body_cpu(
                    module, x, indices,
                    _cpu_activation(module.activation, glu=not mlp), per_position)
    if kwargs or module.training:
        return None
    if hasattr(call, "_gmlx_orig") or hasattr(call, "__wrapped__"):
        # A wrapped forward (a capture tool's) runs as itself, but for
        # the expert LoRA forward, whose CPU form capture hooks.
        if len(args) > 1 or not getattr(root(call), "_kq_lora_forward", False):
            return None
        return _lora_glu_cpu(module, x, indices, base, args, mlp_types)
    sort = indices.size >= 64
    fused = False
    if isinstance(module, mlp_types):
        if args or call not in stock_mlps:
            return None
        projs = (module.fc1, module.fc2)
    elif getattr(call, "_kq_lora_forward", False):
        if len(args) > 1:
            return None
        return _lora_glu_cpu(module, x, indices, base, args, mlp_types)
    else:
        fused = getattr(call, "_kq_stock_on_cpu", False)
        if fused:
            if len(args) > 1 or module.__dict__.get("_kq_wide_store") is not None:
                return None
            stamps = module.__dict__
            if (stamps.get("_kq_gate_up") is not None
                    or stamps.get("_kq_gate_up_pending", False)):
                return None
            # The arena's multi-token calls run unsorted at every width.
            sort = sort and not stamps.get("_kq_arena_rows", False)
        elif args or (call not in (lm_glu, vlm_glu)
                      and not getattr(call, "_kq_glu_body_on_cpu", False)):
            return None
        elif call is vlm_glu and x.ndim == 3 and 1 < x.shape[1] <= vlm_block:
            return None             # mlx-vlm's per-position decode
        projs = (module.up_proj, module.gate_proj, module.down_proj)
    act = _cpu_activation(module.activation, glu=len(projs) == 3)
    y, inv = _expert_body_cpu(projs, act, x, indices, sort)
    scores = args[0] if args else None
    if inv is not None:
        if fused and scores is not None and module._kq_mix_prefill_ok(indices, scores):
            # The fused forward's sorted mix: the unsort and the score sum
            # as one kernel.
            k, rows = indices.shape[-1], y.shape[0]
            y = kq.gather_mix(mx.reshape(y, (rows, -1), stream=_CPU), inv,
                              mx.reshape(scores, (rows // k, k), stream=_CPU),
                              stream=_CPU)
            return mx.reshape(y, (*indices.shape[:-1], -1), stream=_CPU)
        y = _unsort_cpu(y, inv, indices)
    y = mx.squeeze(y, -2, stream=_CPU)
    if scores is not None and y.ndim == scores.ndim + 1:
        if getattr(module, "_kq_shexp_mod", None) is not None:
            return y
        y = _mix_cpu(y, scores)
    return y


# Bound to gmlx.load.modules.glu_unsorted_call on install_expert_streaming so
# the arena unsorted path resolves at module scope without adding hot-path work.
_glu_unsorted_call = None


def _valid_expert_ids(module, indices):
    """Router ids as a host array, with out-of-range entries replaced in
    both the host copy and the device array. The kq router kernel wrote
    0xffffffff for a row whose logits were all NaN (fixed in mlx-kquant 0.4.11,
    kept here for older builds), and the host slot tables and the gather
    kernels index by expert id. Such a row routes to experts 0..k-1,
    which is what argpartition picks on a NaN row."""
    ids = np.array(indices)
    n = _switch_num_experts(module)
    if not n or ids.size == 0:
        return ids, indices
    bad = ids >= n
    if not bad.any():
        return ids, indices
    li = getattr(module, "_kq_li", None)
    if li not in _NO_EXPERT_LOGGED:
        _NO_EXPERT_LOGGED.add(li)
        rows = int(bad.reshape(-1, ids.shape[-1]).any(axis=-1).sum())
        print(f"[stream] layer {li}: router found no expert for {rows} token(s)"
              f" at width {ids.size // ids.shape[-1]} (NaN logits); routing"
              f" them to experts 0..{ids.shape[-1] - 1}", file=sys.stderr)
    fallback = np.broadcast_to(np.arange(ids.shape[-1], dtype=ids.dtype), ids.shape)
    ids = np.where(bad, fallback, ids)
    return ids, mx.array(ids)


def _release_unmapped_credit(model, freed: float) -> None:
    """Take the freed bytes of unmapped expert stacks back out of the
    experts' headroom credit. In the tracked regime the stacks were
    credited while the tracker counted them; once unmapped it no longer
    does, and a credit left in place would read them free twice."""
    if freed > 0:
        from gmlx.gen.prefill_decay import release_streamed_tracked_bytes

        release_streamed_tracked_bytes(
            freed, getattr(model, "_kq_weights_key", None), "experts")


def expert_adapter_bytes(layers) -> int:
    """The resident bytes of the expert adapters stamped in ``layers``. Their
    tables sit outside the parameter tree, so the weight total misses them,
    and they stay in memory beside the arena."""
    from gmlx.load.adapter import adapter_resident_bytes

    from .feeder_common import _expert_loras

    stamps = {id(lo): lo for layer in layers for m in layer.modules()
              for lo in _expert_loras(getattr(m, "down_proj", None))}
    return adapter_resident_bytes(sum(lo.nbytes for lo in stamps.values()))


def install_expert_streaming(
    model,
    n_layers: int | None = None,
    gguf_path: str | None = None,
    force_stream: bool = False,
    feeder_prefill: bool | None = None,
    feeder_decode: bool | None = None,
    stats_verbose: bool | None = None,
    fast_disk: str | None = None,
    explicit: bool = False,
    prefill_step: int | None = None,
    fallback: str = "",
    wire_keep: tuple = (None, 0),
):
    """Run routed-expert stacks (SwitchGLU) on the CPU stream.

    Wraps each ``SwitchGLU`` in the first ``n_layers`` decoder layers (all
    layers when None) so its forward - the expert gather matmuls - executes
    on the CPU stream at decode shapes, and on the default (GPU)
    stream for prefill-sized calls (see the staging note above). Per-instance
    ``__class__`` swap; routers, shared experts, attention, and the KV cache
    stay on the default (GPU) stream. Returns ``(n_wrapped, offloaded_bytes)``.

    ``gguf_path`` (the loaded checkpoint) enables sequential expert prefetch
    for streaming-mode models - see ``gmlx.stream.prefetch``. Without it,
    over-budget prefill demand-faults expert bytes at random-read bandwidth.

    ``explicit`` is ``--stream-experts`` or ``stream: experts``: the
    experts stream as with ``force_stream``, whatever the model's size.

    ``prefill_step`` is the requested prefill chunk width
    (``--prefill-step-size``), which the KV room prices.

    ``fallback`` is the leg of the run's check before the load that
    streamed the experts with no flag asked (``WireCheck.reason``:
    ``budget`` or ``unwired``), so the lines name it, not a flag.

    ``wire_keep`` is what that check kept beside a table-only plan's
    resident set (``_wire_resident_experts``).
    """
    from gmlx.load.modules import (
        glu_unsorted_call,
        stock_glu_calls,
        switch_layer_types,
        switch_mlp_types,
    )

    global _glu_unsorted_call
    if _glu_unsorted_call is None:
        _glu_unsorted_call = glu_unsorted_call

    _, glu_types = switch_layer_types()
    # SwitchMLP (fc1/fc2, no gate) stacks stream too; the wrapper below
    # aliases fc1/fc2 as up_proj/down_proj for the feeders.
    mlp_types = switch_mlp_types()
    glu_types = tuple(glu_types) + tuple(mlp_types)

    layers = getattr(model, "layers", None)
    if layers is None:
        layers = model.model.layers

    # Streaming mode: neutralize the generation-time residency sweep (which
    # would otherwise wire the whole model - see _neutralize_wired_limit_sweep)
    # and run every expert call on the CPU stream or the decode arena.
    # Engaged when the model is over the wired budget (it must stream) or
    # when streaming is forced: --stream-cpu passes force_stream, and
    # --stream-experts and `stream: experts` pass explicit, which forces it
    # on every model. Without either (a load the header plan streams the
    # tables of, the distill teacher's auto path, a direct call), a model
    # under budget routes every expert call to the GPU stream
    # (GMLX_STREAM_GPU_TOKENS), the fast path in-RAM.
    params = getattr(model, "parameters", None)
    total_bytes = sum(a.nbytes for _, a in tree_flatten(params())) if params else 0
    budget = stream_budget_bytes()
    from gmlx.stream.table_stream import file_table_bytes

    # A table read from the file has no array, but the ladder runs on the
    # text bytes, as the header prediction (predicted_stream_bytes) does:
    # a model that fits the budget without its tables keeps its experts
    # resident however its tables were loaded.
    file_tables = file_table_bytes(model)
    ladder_bytes = total_bytes + file_tables
    over_budget = budget is not None and ladder_bytes > budget
    if explicit:
        force_stream = True

    # Streamed lookup tables (docs/internals/streaming-measurements.md): archs with a
    # declared streamable lookup table (e.g. qwen4exp's 26.8 GiB PLE
    # n-gram table) stream it instead of the experts when the resident set
    # fits the budget without it - table gathers touch ~1.4 KB/token
    # against the experts' every-MoE-layer surcharge. The table wrap runs
    # its row gather on a dedicated CPU stream so the buffer is never a
    # GPU-stream input (a single GPU reference would wire all of it).
    # When the post-table estimate is still over budget, the experts
    # stream too (compose). --stream-cpu streams the experts whatever the
    # model size, so it always composes: leaving 60 GiB of deepseek41
    # engram tables resident is the case the flag exists to avoid.
    table_offloaded = 0
    from gmlx.stream.table_stream import (
        install_table_streaming,
        stream_plan,
        table_bytes,
        tables_for_memory,
    )

    # One rule with the serve build's header prediction (stream_plan):
    # over budget even post-table streams both (compose); --stream-cpu and
    # a forced stream always compose; GMLX_STREAM_PLE_COMPOSE=0 keeps the
    # table resident.
    tables = table_bytes(model) + file_tables
    # A table-only step the check before the load latched for the memory
    # free now selects the tables as the budget step does.
    plan = stream_plan(ladder_bytes, tables, budget,
                       force_stream=force_stream,
                       latched=tables_for_memory(gguf_path))
    compose = plan.tables and plan.experts
    table_only = plan.tables and not plan.experts
    if plan.table_kept and table_bytes(model):
        print(
            "[stream] table stays resident "
            "(GMLX_STREAM_PLE_COMPOSE=0); experts stream"
        )
    if plan.tables:
        table_offloaded, table_names = install_table_streaming(model)
    # A table-only plan keeps the experts resident: judge that set against
    # live memory and wire it now, before anything is built on the plan,
    # so a set that does not fit streams the experts instead (compose).
    early_wired = False
    fell_back = fallback == "unwired"
    if table_only:
        from gmlx.stream.table_stream import streamed_table_array_ids

        wire_bytes, stored_ids = _resident_set(model, total_bytes,
                                               table_offloaded)
        early_wired = _wire_resident_experts(
            model, gguf_path, wire_bytes,
            budget=budget, prefill_step=prefill_step,
            skip_ids=frozenset(streamed_table_array_ids(model)) | stored_ids,
            keep=wire_keep)
        if not early_wired:
            table_only = False
            compose = bool(plan.tables)
            force_stream = fell_back = True
    if force_stream or (over_budget and not table_only):
        # A full expert store cannot serve streamed experts: the stacks go
        # back on the blocks, mapped, and the load streams them as it would
        # with the lever off. Before the registration below is read: the
        # stacks mapped again join it.
        from gmlx.load import expert_store

        expert_store.release(model, "this load streams its experts")
    # The weights' untracked registration before any deduct: the table and
    # expert credits both split total into tracked and untracked from it.
    # Read after the table deduct, a compose install sees the table as
    # tracked and credits it a second time through the experts.
    from gmlx.gen.prefill_decay import untracked_weight_bytes_for

    # Each streamed share is credited out of the tracked bytes and deducted
    # from the untracked registration for the rest, so a mixed regime
    # (casts or repacks tracked, views untracked) frees each byte once.
    untracked0 = untracked_weight_bytes_for(
        getattr(model, "_kq_weights_key", None))
    # A table its load mapped outside MLX's tracker is in neither the
    # active bytes nor the untracked registration: it is neither tracked
    # weight nor credited. Credited, it would read as reclaimable memory
    # the tracker never held and lift the headroom by its size.
    from gmlx.stream.table_stream import untracked_table_bytes

    table_untracked = untracked_table_bytes(model)
    tracked_total = max(0.0, total_bytes - table_untracked - untracked0)
    table_tracked = max(0, table_offloaded - table_untracked)
    table_credit = 0.0
    if table_offloaded and compose:
        loadlog.info(
            f"[stream] compose: streamable table "
            f"{'+'.join(table_names)} "
            f"({table_offloaded / 2**30:.1f} GiB) on the CPU stream "
            "AND experts streamed"
        )
        table_credit = credit_streamed(
            getattr(model, "_kq_weights_key", None), table_tracked,
            tracked_total, "table")
    elif table_only:
        # The selection test admits the table only when the remainder
        # clears the budget (or streaming is forced on a fits model),
        # so experts are resident from here on.
        over_budget = False
        base = ("" if budget is None
                else f" of {budget / 2**30:.1f} GiB budget")
        where = ("stays file-backed on the CPU stream" if table_offloaded
                 else "is read from the file")
        loadlog.info(
            f"[stream] streamable table {'+'.join(table_names)} "
            f"({(table_offloaded + file_tables) / 2**30:.1f} GiB) "
            f"{where}; experts resident (post-deduction "
            f"{(total_bytes - table_offloaded) / 2**30:.1f} GiB{base})"
        )
        table_credit = credit_streamed(
            getattr(model, "_kq_weights_key", None), table_tracked,
            tracked_total, "table")
        # The experts stay resident, so this was the last streamed share.
        end_build_credit(getattr(model, "_kq_weights_key", None))
    streaming = force_stream or over_budget
    if plan.tables:
        from gmlx.stream.table_readahead import attach_table_readahead

        # With the experts in memory the page cache has no other reader,
        # so the whole table may be read into it.
        attach_table_readahead(model, gguf_path, warm=not streaming)

    # the verdict itself: a CPU-only expert codec marks its modules the way
    # streaming does, so a module scan cannot tell the two apart
    model._kq_streaming = bool(streaming)
    prefetcher = None
    cast_dead_bytes = 0
    held_wired = 0
    if streaming:
        _neutralize_wired_limit_sweep()
        # Reclaim the wired bytes of released streaming models (feeder and
        # MoE modules reference each other, so unwiring waits for a
        # collection), then charge what is still held against this weight
        # pin. Wired pages are invisible to jetsam, so two pins that each
        # size against the whole machine wire it solid. The arena needs no
        # charge; see _decode_arena_bytes.
        from gmlx.stream import installs as _installs

        freed = _installs.reclaim_dead()
        held_wired = _installs.live_wired_bytes()
        if freed:
            loadlog.info(
                f"[stream] reclaimed {freed / 1e9:.1f} GB wired from a "
                "released streaming model")
        if held_wired:
            print(
                f"[stream] another live streaming install holds "
                f"{held_wired / 1e9:.1f} GB wired; this model sizes against "
                "what is left (release the other model first for the full "
                "budget)")
        from gmlx.stream.prefetch import maybe_make_prefetcher

        prefetcher = maybe_make_prefetcher(gguf_path)
        if prefetcher is not None:
            object.__setattr__(model, "_kq_prefetcher", prefetcher)
        # Wire the every-token weights before the decode feeder sizes its
        # arena: pinned every-token pages come out of the same wired budget.
        from gmlx.stream.pin_weights import maybe_pin_weights, pin_exclusions

        # Declared streamable components never enter the pin set, streamed
        # or resident, and neither do wire tensors the runtime reads from
        # its own copy (casts, row-fused pairs).
        pin_exclude, cast_dead_bytes = pin_exclusions(model, gguf_path)
        weights_pin = maybe_pin_weights(
            gguf_path, exclude_names=pin_exclude, reserved_bytes=held_wired)
        if weights_pin is not None:
            object.__setattr__(model, "_kq_weights_pin", weights_pin)
            _installs.record(model, weights_pin.pinned_bytes)

    def _wrapped_class(cls):
        sub = _CPU_OFFLOAD_CLASS_CACHE.get(cls)
        if sub is None:
            # A fused base consumes routing scores itself (mix seam); a
            # stock base (an activation the installed kq cannot fuse)
            # takes (x, indices) only. The wrapper still
            # advertises _kq_scores_sink so blocks hand scores over for
            # miss-shed; it strips them before forwarding and applies
            # the shed mix python-side.
            _fwd_scores = bool(getattr(cls, "_kq_mix_scores", False))
            # A base whose forward is the stock SwitchGLU body sorts wide
            # calls, and the sorted gathers pick a kernel by the arena's
            # slot count. Its multi-token arena calls run unsorted instead.
            _stock_body = cls.__call__ in stock_glu_calls()

            class _CPUOffload(cls):
                _kq_scores_sink = True
                # The class whose forward this one wraps.
                _kq_offload_base = cls

                def __setitem__(self, key, value):
                    # A stack swapped in (an adapter's, a re-publish's)
                    # drops the read of which stacks are BF16/F16.
                    super().__setitem__(key, value)
                    if key in _STACK_KEYS:
                        self.__dict__.pop("_kq_half", None)

                def _kq_plain_call(self, n_tokens: int) -> bool:
                    """Whether a call of ``n_tokens`` does nothing here but
                    the base's forward on the default stream: the experts
                    are in memory, the width runs on the GPU, and nothing
                    is staged, counted or mapped back for it. The base may
                    then run a form of its forward that does not pass
                    through ``__call__``."""
                    if (getattr(self, "_kq_cpu_only", False)
                            or _PHASE is not None
                            or getattr(self, "_kq_prefetcher", None) is not None
                            or getattr(self, "_kq_feeder", None) is not None
                            or getattr(self, "_kq_decode_feeder", None)
                            is not None
                            or getattr(self, _STACKS_STAMP, None) is not None):
                        return False
                    gpu_tokens = _stream_gpu_tokens(getattr(
                        self, "_kq_gpu_tokens_default",
                        _STREAM_GPU_TOKENS_DEFAULT))
                    return 0 < gpu_tokens <= n_tokens

                def __call__(self, x, indices, *args, **kwargs):
                    # Extra args pass through untouched (e.g. deepseek-v4
                    # hands the fused SwitchGLU its routing scores). A base
                    # without the mix seam takes (x, indices) only: keep the
                    # scores for the miss-shed hook and strip them from what
                    # gets forwarded.
                    scores_arg = args[0] if args else None
                    # A block that norms each expert output before its own
                    # sum (muse-spark) hands scores over for miss-shed only:
                    # they are never forwarded, and a shed call returns
                    # per-expert outputs with zeros at the shed experts.
                    unmixed = getattr(self, "_kq_scores_unmixed", False)
                    fwd = _fwd_scores and not unmixed
                    if args and not fwd:
                        args = args[1:]
                    # Threshold read per call (cheap; once per MoE layer per
                    # forward) so env changes A/B without a reload. Streaming
                    # mode pins everything to CPU: a GPU expert call would
                    # wire the buffers it references, which an over-budget
                    # model cannot afford.
                    cpu_only = getattr(self, "_kq_cpu_only", False)
                    gpu_tokens = _stream_gpu_tokens(
                        getattr(
                            self, "_kq_gpu_tokens_default", _STREAM_GPU_TOKENS_DEFAULT
                        )
                    )
                    n_tokens = indices.size // indices.shape[-1]
                    in_split = getattr(self, "_kq_in_split", False)
                    pf = getattr(self, "_kq_prefetcher", None)
                    fdr = getattr(self, "_kq_feeder", None)
                    dfr = getattr(self, "_kq_decode_feeder", None)
                    small = n_tokens <= _arena_stage_max_tokens()
                    if dfr is not None and n_tokens > 1 and not in_split:
                        dfr.forward_start(self._kq_li)
                    la = getattr(self, "_kq_lookahead", None)
                    la_pred = None
                    la_sync = None
                    routed_ids = None
                    ph = _PHASE
                    if ph is not None:
                        _phase_token(
                            ph, getattr(self, "_kq_li", None), n_tokens)
                        if n_tokens != 1:
                            ph = None
                    lsp = getattr(self, "_kq_layer_shed", None)
                    shed_top1 = False
                    # Decode only: a one-token leaf of an arena token split
                    # is prefill or verify work, and a shed leaf's
                    # per-expert zeros cannot join a clean leaf's mixed
                    # output.
                    if (lsp is not None and cpu_only and n_tokens == 1
                            and not in_split):
                        rng = getattr(self, "_kq_shed_rng", None)
                        if rng is None:
                            # per-layer seed: reproducible shed pattern
                            rng = random.Random(
                                0x5EED ^ (getattr(self, "_kq_li", 0) or 0))
                            object.__setattr__(self, "_kq_shed_rng", rng)
                        if rng.random() < lsp:
                            # A layer with no shared expert or dense MLP
                            # keeps its top-scored expert from the arena:
                            # with nothing routed it would add nothing.
                            # Where it cannot, it runs in full.
                            top1 = getattr(self, "_kq_shed_keeps_top1", False)
                            shed_top1 = (
                                top1
                                and scores_arg is not None
                                and dfr is not None
                                and dfr.covers(self._kq_li))
                            if shed_top1 or not top1:
                                if dfr is not None:
                                    dfr._layer_shed_n += 1
                            else:
                                _note_unshed()
                            if not top1:
                                # Skip the routed path entirely (gather,
                                # stage and this layer's eval fence). The
                                # unmixed zeros return makes the block mix
                                # nothing, and the layer keeps its shared
                                # expert or dense MLP.
                                return mx.zeros(
                                    (*x.shape[:-1], indices.shape[-1],
                                     x.shape[-1]), dtype=x.dtype)
                    gt = getattr(self, "_kq_gpu_token", None)
                    gt_live = (
                        gt is not None
                        and gt._route_shed is not None
                        and cpu_only
                        and n_tokens == 1
                        and not in_split
                        and dfr is not None
                        and dfr.covers(self._kq_li)
                    )
                    if gt_live:
                        dfr.ensure_wired()
                        # Token tick for EVERY covered decode layer, stage
                        # path included: boundary detection and the
                        # adaptive hot-set refresh live here.
                        gt.on_layer_entry(
                            self._kq_li, getattr(self, "_kq_miss_shed", None))
                    if (
                        gt_live
                        and scores_arg is not None
                        and not unmixed
                        and not shed_top1
                        and not dfr.wedged_at(self._kq_li)
                        and dfr.at_target(self._kq_li)
                        and gt.layer_autonomous(self._kq_li)
                    ):
                        # GPU-autonomous layer (gpu-dispatch Tier 2): no
                        # per-layer eval. route_shed remaps ids to arena
                        # slots and sheds non-resident experts on the GPU;
                        # the graph flushes at the next stage-path layer's
                        # eval or the logits, and the host consumes the
                        # recorded misses at the token boundary
                        # (popularity + prestage + fresh slot tables) - see
                        # gpu_token.py for the fence argument. In adaptive
                        # mode only layers with a measured hit rate above
                        # GMLX_AUTO_HOT_HIT run here, so the shed cost per
                        # layer is near zero.
                        tbl = gt.table(self._kq_li)
                        self._kq_cpu_only = False
                        try:
                            with dfr.swapped(self._kq_li):
                                with mx.stream(mx.gpu):
                                    sc_f32 = scores_arg.astype(mx.float32)
                                    slots, mix, m_ids, m_sc = (
                                        gt._route_shed(
                                            indices.astype(mx.uint32),
                                            sc_f32, tbl))
                                    mix_c = mix.astype(x.dtype)
                                    if fwd:
                                        y = super().__call__(
                                            x, slots, mix_c,
                                            *args[1:], **kwargs)
                                    else:
                                        y = super().__call__(
                                            x, slots, *args, **kwargs)
                                        if y.ndim == x.ndim + 1:
                                            y = (y * mix_c[..., None]).sum(
                                                axis=-2)
                                    gt.record(
                                        self._kq_li, indices, sc_f32,
                                        m_ids, m_sc, y)
                            return y
                        finally:
                            self._kq_cpu_only = True
                    if (la is not None and cpu_only and n_tokens == 1
                            and not in_split):
                        # Decode only: prefill prestage would fault the
                        # cold arena while the ring holds the wired budget.
                        # Lookahead: run the NEXT MoE layer's router on this
                        # layer's input and evaluate it together with the
                        # router read below (one sync either way). The
                        # prediction feeds nothing downstream - it only
                        # records recall (probe) or drives prestage reads.
                        # Latent-MoE blocks (kimi-k3) hand the full-width
                        # router input over out of band; x here is the
                        # expert container's latent-width input.
                        x_la = getattr(self, "_kq_la_input", None)
                        if x_la is None:
                            x_la = x
                        if ph is not None:
                            t_la = time.perf_counter()
                            la_sync = la.sync(x_la, indices)
                            la_pred = la_sync.predictions()
                            _dt = time.perf_counter() - t_la
                            ph["la"] += _dt
                            _ph_li(ph, self._kq_li, "la", _dt)
                        else:
                            la_sync = la.sync(x_la, indices)
                            la_pred = la_sync.predictions()
                    arena = (
                        dfr is not None
                        and cpu_only
                        and small
                        and dfr.covers(self._kq_li)
                    )
                    if la_sync is not None and not arena:
                        _la_observe(ph, self._kq_li, la_sync)
                        la_sync = None
                    if arena:
                        # Decode feeder: the routed experts are served from
                        # this layer's wired GPU arena; misses are pread from
                        # the GGUF into evicted slots first. Small prefill
                        # chunks take this path too when their routed set
                        # fits - the arena persists across requests, which is
                        # what makes repeat short-prompt TTFT cheap. The eval
                        # is both the router read and the arena-overwrite
                        # safety fence (see decode_feeder.py). ``stage``
                        # returns None when the call routes to more distinct
                        # experts than the arena has slots - fall through.
                        t0 = time.perf_counter() if ph is not None else 0.0
                        if not in_split and n_tokens == 1:
                            # A one-token piece of a split is prefill work:
                            # wiring here would release the prefill ring
                            # in the middle of a pass.
                            dfr.ensure_wired()
                        if ph is not None:
                            ph["ev_wire"] = ph.get("ev_wire", 0.0) + (
                                time.perf_counter() - t0)
                        # Miss-shed is decode-only: a single-token leaf of an
                        # arena token split is prefill work, and a shedding
                        # leaf would return a mixed rank-3 output next to a
                        # clean leaf's per-expert rank-4 - the reassembly
                        # concatenate cannot take both.
                        ms = (None if in_split
                              else getattr(self, "_kq_miss_shed", None))
                        sc_f32 = None
                        if ((ms is not None or shed_top1)
                                and scores_arg is not None
                                and n_tokens == 1):
                            # Shed reads the scores host-side; fold them into
                            # the router eval so the hook adds a small D2H
                            # copy, not a second per-layer graph flush.
                            sc_f32 = scores_arg.astype(mx.float32)
                            mx.eval(indices, sc_f32)
                        else:
                            mx.eval(indices)
                        if ph is not None:
                            t1 = time.perf_counter()
                            ph["ev"] += t1 - t0
                            _ph_li(ph, self._kq_li, "ev", t1 - t0)
                            wait0 = getattr(dfr, "_t_demand", 0.0)
                            settle0 = getattr(dfr, "_t_settle", 0.0)
                            ph.setdefault("miss_hist", []).append(
                                (self._kq_li, dfr._lookups - dfr._hits))
                        ids, indices = _valid_expert_ids(self, indices)
                        if (not in_split and n_tokens > 1
                                and dfr.repay_at(
                                    self._kq_li, ids,
                                    ring_ok=fdr is not None
                                    and fdr.covers(self._kq_li)
                                    and n_tokens
                                    >= _STREAM_PREFETCH_MIN_TOKENS)):
                            # A wider call wires the arena or repays a
                            # ring lend at the forward's first layer.
                            dfr.ensure_wired()
                        routed_ids = ids
                        shed_args = None
                        shed_mix = None
                        shed_pos = None
                        if sc_f32 is not None:
                            sc = np.asarray(sc_f32).reshape(-1)
                            if shed_top1:
                                keep = np.arange(sc.size) == int(
                                    np.argmax(sc))
                            else:
                                keep = dfr.shed_misses(
                                    self._kq_li, ids.reshape(-1), sc, ms)
                            if keep is not None:
                                # Arena-path only: the overflow fallback
                                # below keeps the original routed set.
                                kept = ids.reshape(-1)[keep]
                                shp = ids.shape[:-1] + (kept.size,)
                                ids = np.ascontiguousarray(kept.reshape(shp))
                                scn = sc[keep]
                                # survivors keep the token's full mass
                                scn = scn * (sc.sum() / max(scn.sum(), 1e-20))
                                sc_mx = mx.array(scn.reshape(shp)).astype(
                                    scores_arg.dtype)
                                if fwd:
                                    shed_args = (sc_mx,) + args[1:]
                                elif unmixed:
                                    # Row j of the return reads kept output
                                    # pos[j], or the zero row past the end.
                                    pos = np.full(keep.size, kept.size)
                                    pos[keep] = np.arange(kept.size)
                                    shed_pos = mx.array(pos)
                                else:
                                    # Stock base returns per-expert outputs;
                                    # the block's weights still cover the
                                    # full routed set, so mix the shed
                                    # survivors here instead.
                                    shed_mix = sc_mx
                        slots = dfr.stage(self._kq_li, ids)
                        if ph is not None:
                            t2 = time.perf_counter()
                            w = getattr(dfr, "_t_demand", 0.0) - wait0
                            st = getattr(dfr, "_t_settle", 0.0) - settle0
                            book = (t2 - t1) - w - st
                            ph["stage_wait"] += w
                            ph["stage_settle"] += st
                            ph["stage_book"] += book
                            _ph_li(ph, self._kq_li, "stage_wait", w)
                            _ph_li(ph, self._kq_li, "stage_settle", st)
                            _ph_li(ph, self._kq_li, "stage_book", book)
                        if la_pred:
                            # This layer's demand misses have joined
                            # (stage returned); the predicted layers'
                            # misses now read in the background while this
                            # layer's gather and the next layers' every-token
                            # work compute - speculation never competes with
                            # demand traffic for the SSD.
                            la_keep = (
                                ms if getattr(
                                    self, "_kq_prestage_keepers", False)
                                else None)
                            for _dst, (_ids, _sc) in la_pred.items():
                                if la_keep is not None:
                                    dfr.prestage(
                                        _dst, _ids, keep_mass=la_keep,
                                        pred_scores=_sc)
                                else:
                                    dfr.prestage(_dst, _ids)
                            if ph is not None:
                                ph["prestage"] += time.perf_counter() - t2
                        if slots is None and la_sync is not None:
                            _la_observe(ph, self._kq_li, la_sync)
                            la_sync = None
                        if slots is not None:
                            # arena call: weights are wired GPU views for
                            # this scope, so lift the streaming CPU pin
                            # and let the fused kq kernels run
                            if shed_args is not None:
                                args = shed_args
                            # A sorted call's kernel depends on the expert
                            # count, which here is the arena's slot count.
                            # Narrower calls, such as verify batches, are
                            # never sorted. One the arena splits still runs
                            # per-row pieces, and one it serves whole keeps
                            # the width-picked kernels.
                            rows = _arena_row_kernels() and (
                                in_split
                                or n_tokens > 1
                                and n_tokens * indices.shape[-1]
                                >= _SORTED_ROWS)
                            self._kq_cpu_only = False
                            if rows:
                                object.__setattr__(
                                    self, "_kq_arena_rows", True)
                            try:
                                t3 = (time.perf_counter()
                                      if ph is not None else 0.0)
                                with dfr.swapped(self._kq_li):
                                    with mx.stream(mx.gpu):
                                        if (rows and _stock_body
                                                and not args and not kwargs):
                                            y = _glu_unsorted_call(
                                                self, x, mx.array(slots))
                                        else:
                                            y = super().__call__(
                                                x, mx.array(slots),
                                                *args, **kwargs)
                                        if (shed_mix is not None
                                                and y.ndim == x.ndim + 1):
                                            y = (y * shed_mix[..., None]).sum(
                                                axis=-2)
                                        if shed_pos is not None:
                                            pad = mx.zeros(
                                                (*y.shape[:-2], 1,
                                                 y.shape[-1]), dtype=y.dtype)
                                            y = mx.take(
                                                mx.concatenate(
                                                    [y, pad], axis=-2),
                                                shed_pos, axis=-2)
                                        if _ASYNC_GATHER and n_tokens == 1:
                                            mx.async_eval(y)
                                if ph is not None:
                                    ph["build"] += time.perf_counter() - t3
                            finally:
                                self._kq_cpu_only = True
                                if rows:
                                    object.__setattr__(
                                        self, "_kq_arena_rows", False)
                            if la_sync is not None:
                                # The gather is in flight: the routing is
                                # scored beside it.
                                _la_observe(ph, self._kq_li, la_sync)
                            return y
                    split = (
                        dfr is not None
                        and cpu_only
                        and 1 < n_tokens <= _arena_split_max_tokens()
                        and not kwargs
                        and dfr.covers(self._kq_li)
                        and dfr.can_stage_smaller(self._kq_li)
                    )
                    if (
                        split
                        and not in_split
                        and fdr is not None
                        and n_tokens >= _STREAM_PREFETCH_MIN_TOKENS
                        and fdr.covers(self._kq_li)
                        and (not small or fdr.ring_live())
                    ):
                        # The prefill ring can serve this call too. Split
                        # only when the routed union is a small share of
                        # the layer (see _arena_split_max_share). A small
                        # call takes the ring only while the ring holds its
                        # slots. A rebuild after decode takes arena room.
                        ahead = fdr.staged_ahead(self._kq_li)
                        if ahead:
                            # The ring is already reading the whole layer.
                            split = False
                        else:
                            if routed_ids is None:
                                mx.eval(indices)
                                routed_ids, indices = _valid_expert_ids(
                                    self, indices)
                            split = _split_beats_ring(
                                int(np.unique(routed_ids).size),
                                _switch_num_experts(self))
                        dfr.note_split_rule(split, ahead)
                    if split:
                        # The chunk routes more distinct experts than the
                        # arena has slots (stage refused above, or the chunk
                        # is over the stage-size gate and was never tried).
                        # Halve along the token axis and recurse: pieces
                        # whose routed union fits are served from the wired
                        # arena's read pool, so a turn-transition prefill or
                        # a wide verify batch never drops to the CPU
                        # page-cache gather. Bottoms out at n_tokens == 1,
                        # which always takes a non-split path.
                        ax = x.ndim - 2
                        orig = ((scores_arg,) + args
                                if scores_arg is not None and not fwd
                                else args)
                        sliceable = (
                            x.shape[ax] == n_tokens
                            and indices.ndim == x.ndim
                            and all(
                                isinstance(a, mx.array)
                                and a.ndim == x.ndim
                                and a.shape[ax] == n_tokens
                                for a in orig)
                        )
                        if sliceable:
                            half = n_tokens // 2
                            parts = []
                            object.__setattr__(
                                self, "_kq_in_split", True)
                            try:
                                for sl in (slice(0, half),
                                           slice(half, n_tokens)):
                                    t = tuple(
                                        [slice(None)] * ax + [sl])
                                    parts.append(self.__call__(
                                        x[t], indices[t],
                                        *[a[t] for a in orig]))
                                    # The pieces share one precomputed
                                    # routing. Thus the stage-time eval of a
                                    # later piece's indices does not wait for
                                    # an earlier piece's gather. Staging
                                    # could overwrite (or resize away) arena
                                    # slots that the unexecuted gather
                                    # references. Execute each piece before
                                    # the next piece stages.
                                    mx.eval(parts[-1])
                            finally:
                                object.__setattr__(
                                    self, "_kq_in_split", in_split)
                            return mx.concatenate(parts, axis=ax)
                    wedged = dfr is not None and dfr.wedged_at(self._kq_li)
                    if wedged and dfr.has_dead(self._kq_li):
                        # A wedged read poisoned part of this layer's file
                        # range: no fallback below (mmap gather, advisory
                        # prefetch, prefill staging) may touch a dead
                        # expert's bytes - rewrite the routing ids first.
                        mx.eval(indices)
                        indices = mx.array(dfr.redirect_dead(
                            self._kq_li, _valid_expert_ids(self, indices)[0]))
                    if (
                        fdr is not None
                        and not wedged
                        and small
                        and n_tokens >= _STREAM_PREFETCH_MIN_TOKENS
                        and fdr.covers(self._kq_li)
                    ):
                        # Router-aware partial staging: a short chunk routes
                        # to a fraction of the experts, so stage only those
                        # slices into the ring slot instead of the whole
                        # layer (see feeder.prefill_partial_call).
                        mx.eval(indices)
                        ids, indices = _valid_expert_ids(self, indices)
                        ids = np.unique(ids).tolist()
                        with fdr.prefill_partial_call(
                                self, self._kq_li, ids, routing=indices):
                            with mx.stream(mx.gpu):
                                return super().__call__(
                                    x, indices, *args, **kwargs)
                    if (
                        fdr is not None
                        and not wedged
                        and n_tokens >= _STREAM_PREFETCH_MIN_TOKENS
                        and fdr.covers(self._kq_li)
                    ):
                        # Feeder prefill: this layer's expert stacks are
                        # staged straight from the GGUF into GPU-visible
                        # ring slots and the GEMM runs on the GPU stream
                        # from the slot - the page cache never sees the
                        # bytes. The eval is the ring protocol's slot-free
                        # proof (previous layer's compute has finished);
                        # see feeder.py. Wedged layers skip this (and the
                        # whole-layer advisory below): both sweep the full
                        # expert range, poisoned bytes included.
                        mx.eval(x)
                        with fdr.prefill_call(self, self._kq_li, ids=indices):
                            with mx.stream(mx.gpu):
                                return super().__call__(
                                    x, indices, *args, **kwargs)
                    if (
                        pf is not None
                        and not wedged
                        and pf.enabled
                        and n_tokens >= _STREAM_PREFETCH_MIN_TOKENS
                    ):
                        # Streaming prefill: materialize the lazy graph up to
                        # this layer so the advisory window advances at
                        # execution pace. Build-time would fire every layer's
                        # advisory at once, and an over-RAM advisory storm
                        # evicts its own earlier reads.
                        mx.eval(x)
                        pf.on_layer(self._kq_li)
                    elif (
                        pf is not None
                        and pf.enabled
                        and cpu_only
                        and env_bool("GMLX_DECODE_PREFETCH", True)
                    ):
                        # Streaming decode: the router's top-k is tiny and
                        # the gather needs it anyway - evaluate it now and
                        # pull the selected experts' slices into the page
                        # cache at queue depth (on_decode) instead of
                        # demand-faulting 16 KB clusters from inside the
                        # gemv. GMLX_DECODE_PREFETCH=0 disables.
                        mx.eval(indices)
                        ids, indices = _valid_expert_ids(self, indices)
                        pf.on_decode(self._kq_li, np.unique(ids).tolist())
                    # No feeder path: the stack's own file view, mapped
                    # back for this call where the install dropped it.
                    with stacks_remapped(self):
                        if (gpu_tokens > 0 and n_tokens >= gpu_tokens
                                and not cpu_only):
                            # Prefill regime: GEMM on the GPU stream, same
                            # zero-copy buffers.
                            return super().__call__(
                                x, indices, *args, **kwargs)
                        y = _stock_cpu_forward(self, cls, x, indices, args,
                                               kwargs, mlp_types, _stock_body)
                        if y is not None:
                            return y
                        # A wrapped or adapted forward names no stream:
                        # the CPU default device, for the whole process.
                        with mx.stream(mx.cpu):
                            return super().__call__(
                                x, indices, *args, **kwargs)

            if issubclass(cls, mlp_types):
                # The feeders, residency skip and expert-count helpers
                # address stacks as <kind>_proj. A SwitchMLP's fc1 is the
                # GGUF ffn_up_exps stack and fc2 is ffn_down_exps.
                _CPUOffload.up_proj = property(lambda self: self.fc1)
                _CPUOffload.down_proj = property(lambda self: self.fc2)
            _CPUOffload.__name__ = cls.__name__ + "_CPUOffload"
            _CPU_OFFLOAD_CLASS_CACHE[cls] = sub = _CPUOffload
        return sub

    n_wrapped = 0
    offloaded = 0
    n_cpu_only_codec = 0
    moe_modules: dict[int, list] = {}
    for li, layer in enumerate(layers):
        if n_layers is not None and li >= n_layers:
            break
        for m in layer.modules():
            if not isinstance(m, glu_types):
                continue
            if m.__class__ in _CPU_OFFLOAD_CLASS_CACHE.values():
                continue  # already wrapped (idempotent)
            gpu_ok = _kq_expert_gpu_ok(m)
            if not gpu_ok:
                n_cpu_only_codec += 1
            m.__class__ = _wrapped_class(m.__class__)
            if streaming:
                m._kq_cpu_only = True
                object.__setattr__(m, "_kq_li", li)
                # A streamed stack is read from its slot per call; a
                # resident gate+up concat copy would defeat that.
                object.__setattr__(m, "_kq_gate_up_pending", False)
                if gpu_ok:
                    moe_modules.setdefault(li, []).append(m)
                if prefetcher is not None:
                    object.__setattr__(m, "_kq_prefetcher", prefetcher)
            elif gpu_ok:
                # All-GPU auto-policy: in-RAM, the residency sweep wires the
                # whole model regardless of where expert calls run, so the
                # CPU hop has no memory benefit and a large decode cost
                # (measured ~4-5x). Route every call to the GPU stream; an
                # explicit GMLX_STREAM_GPU_TOKENS (e.g. 0) overrides.
                object.__setattr__(m, "_kq_gpu_tokens_default", 1)
            else:
                m._kq_cpu_only = True
            offloaded += sum(a.nbytes for _, a in tree_flatten(m.parameters()))
            n_wrapped += 1
    if streaming and offloaded:
        # Keyed on streaming, not over_budget: a forced stream of a model
        # that fits holds its experts in the arena and the page cache too.
        # Streamed expert bytes are page cache, never wired, and must not
        # tax headroom_bytes() or the admission gate and request preflight
        # starve every request. Which side of the accounting they sit on
        # depends on how the load materialized them: registered untracked
        # (zero-copy walk, small tracked delta) they need deducting; but a
        # load whose arrays landed allocator-tracked (untracked registered
        # ~0) has them inside mx.get_active_memory instead, and headroom
        # needs the add-back credit. tracked = total - untracked splits
        # the two regimes; the credit is clamped to the expert share.
        # Same 0.9 x working-set budget test as _warm_touch_pass.
        credit = credit_streamed(
            getattr(model, "_kq_weights_key", None), offloaded,
            tracked_total, "experts",
            prior=table_credit)
        if credit > 0:
            print(
                f"[stream] headroom credits {credit / 1e9:.1f} GB of "
                "allocator-tracked expert bytes as reclaimable page cache"
            )
    # The last accounting step: the build credit covered what the install
    # had not accounted yet, the experts above all, and now ends.
    end_build_credit(getattr(model, "_kq_weights_key", None))
    if n_cpu_only_codec:
        print(
            f"[stream] {n_cpu_only_codec} expert stacks use a CPU-only codec "
            "(no Metal matmul kernels yet): feeder/arena staging and GPU "
            "prefill routing off - every expert call runs on the CPU stream"
        )
    # Non-expert weights + KV run on the default device: CPU for --stream-cpu
    # (configure_stream_cpu sets the default to CPU before this call), GPU for
    # --stream-experts.
    base_dev = "CPU" if "cpu" in str(mx.default_device()).lower() else "GPU"
    if streaming:
        size = f"model {total_bytes / 1e9:.0f} GB"
        if fell_back:
            head = f"{size}, its experts do not fit the memory free now"
        elif fallback:
            head = f"{size}, its experts do not fit the memory budget"
        elif explicit and (budget is None or ladder_bytes - tables <= budget):
            # Over the budget only by tables that a load without the flag
            # reads from the file, or not over it at all.
            head = (f"{size}, streaming forced by --stream-experts or "
                    "stream: experts")
        elif over_budget:
            head = f"{size} > ~{budget / 1e9:.0f} GB wired budget"
        else:
            head = f"{size}, streaming forced"
        loadlog.info(
            f"[stream] streaming: {head} - {n_wrapped} MoE layers' experts "
            f"({offloaded / 1e9:.1f} GB) stay file-backed; rest of the model "
            f"+ KV on {base_dev}"
        )
    feeder_prefill, feeder_decode = _resolve_feeder_defaults(
        feeder_prefill, feeder_decode
    )
    feeder = None
    dfeeder = None
    room = arena = None
    host_bytes = 0
    lora_bytes = 0
    arena_kw: dict = {}
    if streaming and prefetcher is not None and moe_modules:
        from gmlx.stream.budget import host_overhead_bytes, kv_room_bytes
        from gmlx.stream.table_stream import streamed_table_bytes

        pin = getattr(model, "_kq_weights_pin", None)
        lora_bytes = expert_adapter_bytes(layers)
        room = kv_room_bytes(gguf_path, step=prefill_step)
        host_bytes = host_overhead_bytes(_physical_ram())
        arena_kw = dict(
            room_bytes=room.bytes,
            host_bytes=host_bytes,
            pinned_bytes=getattr(pin, "pinned_bytes", 0),
            streamable_bytes=streamed_table_bytes(model),
            cast_dead_bytes=cast_dead_bytes,
            # A flag on a model that fits once its tables stream: an arena
            # of every expert would be the resident load it asks to avoid.
            forced=explicit and (budget is None
                                 or ladder_bytes - tables <= budget))
    ring = 0
    ring_share = 0
    held = None
    # The user's arena keeps the whole ring apart, as the serve footprint
    # prices it. It is sized once, when it is known whether the ring is built.
    env_arena = bool(arena_kw and feeder_prefill
                     and os.environ.get("GMLX_DECODE_ARENA_GB"))
    avail0 = None
    if arena_kw and feeder_prefill:
        from gmlx.stream.budget import unwired_cleared
        from gmlx.stream.prefill_feeder import ring_bytes

        # Sized before the ring exists: its slots are wired at
        # construction, and a live RAM snapshot taken after would charge
        # them twice.
        ring = ring_bytes(prefetcher.offsets)
        if env_arena:
            avail0 = unwired_cleared()
        else:
            held = _decode_arena_bytes(
                total_bytes + lora_bytes, prefetcher.offsets, budget, ring_bytes=ring,
                **arena_kw)
    if arena_kw and not env_arena:
        arena = _decode_arena_bytes(
            total_bytes + lora_bytes, prefetcher.offsets, budget, **arena_kw)
    if (
        streaming
        and prefetcher is not None
        and moe_modules
        and feeder_prefill
    ):
        from gmlx.stream.prefill_feeder import maybe_make_prefill_feeder

        # No working-set budget (the CPU device): the ring is not judged.
        reason = _prefill_ring_reason(
            prefetcher.offsets, arena if budget is not None else None)
        if reason:
            print(f"[stream] feeder prefill unavailable ({reason}); "
                  "falling back to page-cache prefetch")
        else:
            feeder = maybe_make_prefill_feeder(
                prefetcher.offsets, moe_modules)
        if feeder is not None and held is not None:
            from gmlx.stream.budget import ring_share_bytes

            # The arena holds the ring's room while decoding and lends
            # whole layers back for each prefill pass that builds the ring
            # (DecodeFeeder._lend_ring_share). Without a share the ring
            # keeps its room for the process lifetime.
            ring_share = ring_share_bytes(arena, held, ring)
            if not ring_share:
                arena = held
        if feeder is None:
            ring = 0
        if env_arena:
            arena = _decode_arena_bytes(
                total_bytes + lora_bytes, prefetcher.offsets, budget, ring_bytes=ring,
                avail_bytes=avail0, **arena_kw)
        if feeder is not None:
            n_cov = sum(feeder.covers(li) for li in moe_modules)
            for li, mods in moe_modules.items():
                if feeder.covers(li):
                    for m in mods:
                        object.__setattr__(m, "_kq_feeder", feeder)
            object.__setattr__(model, "_kq_feeder", feeder)
            cov = (
                "" if n_cov == len(moe_modules)
                else f" on {n_cov}/{len(moe_modules)} layers"
            )
            loadlog.info(
                "[stream] feeder prefill: expert stacks staged straight "
                f"from GGUF through {feeder.n_slots} x "
                f"{feeder.slot_bytes / 1e9:.1f} GB GPU-visible ring "
                f"slots{cov} (--no-prefill-feeder disables)"
            )
    if (
        streaming
        and prefetcher is not None
        and moe_modules
        and feeder_decode
    ):
        from gmlx.stream.decode_feeder import maybe_make_decode_feeder

        from gmlx.stream.budget import ceiling_bytes

        # The arena's budget leaves the ring's room out, or holds it as
        # ring_share and lends it back at each prefill, so the two never
        # sum past the ceiling; the proportional lend (DecodeFeeder
        # .lend_for_ring) stays as the fallback for a box whose free RAM
        # is gone when a later prefill rebuilds the ring.
        dfeeder = maybe_make_decode_feeder(
            prefetcher.offsets, moe_modules, arena, stats_verbose,
            fast_disk=fast_disk, ring_share=ring_share)
        if dfeeder is not None:
            dfeeder._room_bytes = room.bytes
            ram_now = _physical_ram()
            dfeeder._floor_bytes = _ram_floor_bytes(ram_now)
            dfeeder._host_bytes = host_bytes
            if budget is not None:
                dfeeder._outside_bytes = outside_ceiling_bytes(
                    ram_now, arena_ceiling_bytes(budget, ram_now), host_bytes)
            n_cov = sum(dfeeder.covers(li) for li in moe_modules)
            for li, mods in moe_modules.items():
                if dfeeder.covers(li):
                    for m in mods:
                        object.__setattr__(m, "_kq_decode_feeder", dfeeder)
            object.__setattr__(model, "_kq_decode_feeder", dfeeder)
            # Committed from here, not from the first decode: the arena
            # wires itself the moment this model decodes, and a second
            # install that sized against the unwired window would find the
            # memory gone before it ever ran.
            _installs.record(model, dfeeder.nominal_bytes)
            _installs.record_arena(dfeeder)
            if feeder is not None:
                # The first decode call frees the ring (DecodeFeeder
                # .ensure_wired). A later prefill pass rebuilds it in its
                # own room; the rebuild asks the arena to lend only when
                # the box has lost that room.
                dfeeder._release_ring = feeder.release_slots
                feeder._lend_hook = dfeeder.lend_for_ring
                feeder._seed_hook = dfeeder.seed_from_ring
                feeder._arena_hook = dfeeder.arena_sources
            wired = (
                "fully wired at first decode"
                if dfeeder._mlock_deferred
                else f"{dfeeder.locked_bytes / 1e9:.1f} GB wired"
            )
            cov = (
                "" if n_cov == len(moe_modules)
                else f" on {n_cov}/{len(moe_modules)} layers"
            )
            loadlog.info(
                f"[stream] decode feeder: {dfeeder.nominal_bytes / 1e9:.1f} GB "
                f"popularity-managed expert arena ({wired}){cov} "
                "(--no-decode-feeder disables, GMLX_DECODE_ARENA_GB sizes)"
            )
            expert_bytes = sum(
                r[2] for rs in prefetcher.offsets.values() for r in rs)
            room_how = (
                f"{room.depth} tokens x {room.width}: kv "
                f"{room.kv_bytes / 1e9:.1f} + prefill scores "
                f"{room.transient_bytes / 1e9:.1f} + chunk "
                f"{room.activation_bytes / 1e9:.1f} + pool "
                f"{room.pool_bytes / 1e9:.1f} + reserve "
                f"{room.reserve_bytes / 1e9:.1f}"
                if room.priced else "flat GMLX_DECODE_KV_RESERVE_GB")
            # Always visible, like the pin line: the one line a memory
            # report needs.
            try:
                ram_b = int(metal_value("memory_size"))
            except Exception:
                ram_b = None
            # The ceiling the arena was sized under.
            ceiling = (arena_ceiling_bytes(budget, ram_b)
                       if budget is not None else ceiling_bytes())
            floor = _ram_floor_bytes(ram_b)
            past = (outside_ceiling_bytes(ram_b, float(ceiling), host_bytes)
                    if ram_b and ceiling else floor)
            # Streamed tables are page-cache citizens like the experts, so
            # they are out of the every-token term the arena is sized
            # against (arena_kw carries the same figure).
            tbytes = int(arena_kw.get("streamable_bytes", 0))
            every = total_bytes + lora_bytes - expert_bytes - tbytes
            tables = f"tables {tbytes / 1e9:.1f} off-disk, " if tbytes else ""
            lora = (f" (adapter tables {lora_bytes / 1e9:.1f})"
                    if lora_bytes else "")
            print(
                f"[stream] memory budget: ceiling {ceiling / 1e9:.1f} GB = "
                f"every-token {every / 1e9:.1f}{lora} + "
                f"arena {dfeeder.nominal_bytes / 1e9:.1f} + ring "
                f"{(ring - ring_share) / 1e9:.1f}"
                + (f" ({ring_share / 1e9:.1f} more lent from the arena at "
                   "each prefill)" if ring_share else "")
                + f" + kv room {room.bytes / 1e9:.1f} "
                f"({room_how}) + floor and host past RAM outside it "
                f"{past / 1e9:.1f} (floor {floor / 1e9:.1f}, host "
                f"{host_bytes / 1e9:.1f}: process and resident page cache; "
                f"reclaimable RAM pays both); {tables}"
                "GMLX_STREAM_KV_CTX sizes the room"
            )
            rate = getattr(dfeeder, "_probe_bps", 0.0)
            measured = (
                f"drive reads {rate / 1e9:.1f} GB/s"
                if rate else "fast-disk recipe forced")
            if dfeeder._fast_disk:
                loadlog.info(
                    f"[stream] decode feeder: {measured} - prefetch takes the"
                    " bandwidth (predictions evict by popularity, the barrier"
                    " joins only what the call routes to, prestage reads at"
                    " normal disk priority; --stream-fast-disk off restores"
                    " the conservative recipe)"
                )
            elif rate:
                loadlog.info(
                    f"[stream] decode feeder: {measured} - demand misses have"
                    " the bandwidth, prefetch stays out of their way"
                    " (--stream-fast-disk on overrides,"
                    " GMLX_DECODE_FAST_DISK_GBPS sets the bar)"
                )
    if (streaming or table_only) and not early_wired and env_bool(
            "GMLX_GPU_RESIDENT", True):
        tskip = frozenset()
        if table_offloaded:
            from gmlx.stream.table_stream import streamed_table_array_ids

            tskip = streamed_table_array_ids(model)
        # The pin is not a term here: it mlocks the same every-token
        # arrays this inserts, and the arena already priced them (it is
        # sized under ceiling - non_expert - room - ring, less the host
        # margins past the RAM outside the ceiling), so subtracting both
        # would leave the unpinned remainder and disable the residency
        # set rather than cap it.
        _install_gpu_residency(
            model, moe_modules, skip_ids=tskip,
            include_expert_stacks=table_only and not streaming,
            room=(None if budget is None
                  else max(0, budget - held_wired - int(arena or 0)
                           - (ring - ring_share))))
    if (
        streaming and feeder is not None and dfeeder is not None
        and env_bool("GMLX_STREAM_UNMAP_STACKS", True)
    ):
        # Both feeders read a covered layer's stacks from the file; the
        # module's no-copy views only keep the mapping, and the driver's
        # per-command-buffer work grows with the mapped total past RAM.
        active0 = mx.get_active_memory()
        n_un, b_un = unmap_stacks({
            li: e for li, e in feeder._layers.items() if dfeeder.covers(li)})
        if n_un:
            freed = active0 - mx.get_active_memory()
            _release_unmapped_credit(model, freed)
            loadlog.info(
                f"[stream] expert stacks unmapped from the GPU on {n_un} "
                f"layers ({b_un / 1e9:.1f} GB, {freed / 1e9:.1f} GB of "
                "buffers freed): the feeders read them from the file "
                "(GMLX_STREAM_UNMAP_STACKS=0 keeps the views)"
            )
    if streaming and dfeeder is not None:
        import gmlx.stream.gpu_token as gpu_token

        if gpu_token.autonomous_enabled():
            if gpu_token.route_shed_op() is None:
                print(
                    "[stream] gpu-autonomous: requested but the installed "
                    "mlx_kquant has no route_shed op; falling back to "
                    "per-layer staging"
                )
            else:
                gt = gpu_token.GpuTokenState(dfeeder)
                gpu_token.register_exit_stats(gt)
                for li, mods in moe_modules.items():
                    if dfeeder.covers(li):
                        for m in mods:
                            object.__setattr__(m, "_kq_gpu_token", gt)
                object.__setattr__(model, "_kq_gpu_token", gt)
                mode_note = (
                    "all covered layers syncless (shed-heavy diagnostic)"
                    if gpu_token.autonomous_mode() == "all"
                    else "adaptive: layers above GMLX_AUTO_HOT_HIT go "
                    "syncless, the rest keep per-layer staging"
                )
                loadlog.info(
                    "[stream] gpu-autonomous token: route_shed remaps + "
                    f"sheds on GPU; {mode_note}; misses prestage at "
                    "token boundaries (GMLX_GPU_AUTONOMOUS=1|all)"
                )
    if streaming and dfeeder is not None and env_bool(
            "GMLX_GPU_KEEPWARM", True):
        import gmlx.stream.keepwarm as keepwarm

        keepwarm.start()
        loadlog.info(
            "[stream] gpu keep-warm: background heartbeat holds GPU "
            "clocks between per-layer decode bursts, parked while no "
            "decode is running (lossless, costs power only during "
            "decode; GMLX_GPU_KEEPWARM=0 disables)"
        )
    la_probe = env_bool("GMLX_DECODE_LOOKAHEAD_PROBE", False)
    # Lookahead's replica router folds into the per-layer sync; whether its
    # stall savings cover that tax is a per-family measurement. On
    # glm_moe_dsa (GLM-5.2, 75 layers, top-8) it measured net negative
    # (~40ms/tok sync for ~18ms of stalls), so those families default off.
    # An explicit GMLX_DECODE_LOOKAHEAD always wins.
    la_default = _lookahead_default(model)
    la_prefetch = (
        env_bool("GMLX_DECODE_LOOKAHEAD", la_default) and dfeeder is not None)
    if (streaming and dfeeder is not None and not la_default
            and "GMLX_DECODE_LOOKAHEAD" not in os.environ):
        loadlog.info(
            "[stream] lookahead prestage: off by family default (replica-"
            "router sync tax measured above its stall savings; "
            "GMLX_DECODE_LOOKAHEAD=1 enables)"
        )
    if streaming and (la_probe or la_prefetch):
        from gmlx.stream.lookahead import install_lookahead

        n_la = install_lookahead(
            model, layers, probe=la_probe, prefetch=la_prefetch,
            stats_verbose=stats_verbose,
        )
        la_depth = max(1, min(3, env_int("GMLX_DECODE_LOOKAHEAD_DEPTH", 1)))
        la_what = (
            "next-layer router predictions"
            if la_depth == 1
            else f"router predictions {la_depth} layers deep"
        )
        if n_la and la_prefetch:
            loadlog.info(
                f"[stream] lookahead prestage: {la_what} pre-read arena "
                f"misses on {n_la} MoE layer pairs (lossless; "
                "GMLX_DECODE_LOOKAHEAD=0 disables)"
            )
        if n_la and la_probe:
            loadlog.info(
                f"[stream] lookahead probe: recording {la_what} recall "
                f"on {n_la} MoE layer pairs (lossless; table at exit)"
            )
    if streaming:
        _set_allocator_limits(
            total_bytes, room.pool_bytes if room is not None else None)
        # The context line printed above and the feeder lines cover the
        # normal story; what remains is the fallback mechanics for
        # whatever the feeders don't handle.
        mechanics = []
        if dfeeder is None:
            mechanics.append(
                "decode streams expert bytes from disk through the page "
                "cache (disk-bound)"
                if over_budget
                else "decode reads experts through the page cache on the "
                "CPU stream"
            )
        if feeder is None:
            mechanics.append(
                "prefill uses sequential page-cache prefetch"
                if prefetcher is not None
                else "prefill demand-faults (no gguf_path)"
            )
        if mechanics:
            loadlog.info(f"[stream] {'; '.join(mechanics)}")
        if not (over_budget or fell_back or fallback):
            b = f"~{budget / 1e9:.0f} GB" if budget else "unknown"
            flag = ("--stream-cpu (stream: cpu)" if base_dev == "CPU"
                    else "--stream-experts (stream: experts)")
            print(
                f"[stream] {flag} streams experts even though the "
                f"{total_bytes / 1e9:.0f} GB model fits the wired budget "
                f"({b}); without it, a model that fits takes the faster "
                "all-GPU path"
            )
    else:
        gpu_tokens = _stream_gpu_tokens(1)
        if gpu_tokens == 1:
            staging = (
                "model fits the wired budget - decode auto-routed to the "
                "GPU stream (GMLX_STREAM_GPU_TOKENS=0 forces CPU decode)"
            )
        elif gpu_tokens > 0:
            staging = f"prefill calls >={gpu_tokens} tokens routed to GPU"
        else:
            staging = "GPU prefill routing disabled"
        if table_only:
            # Table-only mode: the experts are GPU-resident and wired (the
            # streamed table made room); "file-backed" would be wrong.
            loadlog.info(
                f"[stream] routed experts resident on GPU across "
                f"{n_wrapped} layers ({offloaded / 1e9:.1f} GB wired; "
                f"{staging})"
            )
        else:
            loadlog.info(
                f"[stream] routed experts -> CPU stream on {n_wrapped} "
                f"layers ({offloaded / 1e9:.1f} GB stays file-backed; rest "
                f"of the model + KV on {base_dev}; {staging})"
            )
    if table_untracked:
        from gmlx.stream.table_stream import untracked_table_gguf_names
        from gmlx.memory.limits import note_untracked_tables

        note_untracked_tables(untracked_table_gguf_names(model),
                              table_untracked)
    # The coarse caps of the CLI's streaming lift hold the load only.
    from gmlx.serve.cb_phase import end_lift

    end_lift()
    return n_wrapped, offloaded


_WALK_ATTR = "_kq_streamed_walk"


def experts_streamed(model) -> bool:
    """True when the install streams this model's experts from the drive.
    Reads the install's verdict on the model or a module it wraps, since a
    CPU-only expert codec marks its modules the way streaming does. A
    model with no verdict is walked once and the answer kept on it: the
    walk visits every module of every layer, and the serve path asks at
    each request. A verdict the install sets later still wins."""
    from .installs import wrapper_chain

    chain = list(wrapper_chain(model))
    for m in chain:
        flag = getattr(m, "_kq_streaming", None)
        if flag is not None:
            return bool(flag)
    if not chain:
        return False
    walked = getattr(chain[0], _WALK_ATTR, None)
    if walked is None:
        walked = any(moe_streaming_active(m) for m in chain)
        try:
            object.__setattr__(chain[0], _WALK_ATTR, walked)
        except (AttributeError, TypeError):
            pass
    return walked


def _resolve_prefill_step(model, requested: int | None) -> tuple[int | None, bool]:
    """Pick the prefill chunk width: an explicit request always wins; a
    streaming-mode model defaults to ``_STREAMING_PREFILL_STEP``, or to its
    model_type's narrower entry; everything else keeps mlx-lm's own
    default. Returns ``(step_or_none, defaulted)``."""
    if requested is not None or not experts_streamed(model):
        return requested, False
    mt = getattr(model, "model_type", None) or getattr(
        getattr(model, "args", None), "model_type", None)
    return _STREAMING_PREFILL_STEP_BY_MODEL_TYPE.get(
        mt, _STREAMING_PREFILL_STEP), True


def merge_prefill_tail(step: int | None, n_tokens: int) -> int | None:
    """Widen the chunk so a short last chunk folds into the ones before it.
    A streamed prefill stages every expert once per chunk, so a 33-token
    tail costs about what a 1000-token chunk does. Only a tail under
    ``step / 8`` merges, so no chunk grows past 9/8 of ``step``.
    ``n_tokens`` is what the loop chunks: the prompt less its last token,
    or the whole prompt when the last chunk takes the last token too.
    GMLX_STREAM_PREFILL_TAIL_MERGE=0 keeps the step."""
    if (not step or n_tokens <= step
            or not env_bool("GMLX_STREAM_PREFILL_TAIL_MERGE", True)):
        return step
    n_full, tail = divmod(n_tokens, step)
    if tail == 0 or tail > step // 8:
        return step
    return -(-n_tokens // n_full)


def install_moe_experts_override(model, k: int) -> int:
    """Experiment, lossy: route every token to ``k`` experts instead of the
    trained top-k, on MoE blocks whose experts ``install_expert_streaming``
    wrapped (and only those - the knob exists to probe how router fan-out
    shapes offloaded prefill/decode traffic, not as a general sampler).

    The override rewrites the router's own top-k attribute (``top_k`` /
    ``num_experts_per_tok`` on the block, and on a DeepSeek-style gate
    submodule when present - named ``gate``, or ``router`` on hy_v3), so
    expert selection and the arch's weight renormalization run unchanged
    at the new k. Outputs differ from the trained model by design; parity
    gates will fail. Returns the number of MoE blocks overridden; raises
    on k < 1 or k > the expert count.
    """
    if k < 1:
        raise ValueError(f"MoE top-k override must be >= 1, got {k}")
    layers = getattr(model, "layers", None)
    if layers is None:
        layers = model.model.layers
    overridden = 0
    trained_k = None
    for layer in layers:
        for owner in layer.modules():
            glu = None
            for child in owner.children().values():
                candidates = child if isinstance(child, (list, tuple)) else [child]
                for c in candidates:
                    if type(c).__name__.endswith("_CPUOffload"):
                        glu = c
                        break
                if glu is not None:
                    break
            if glu is None:
                continue
            n_experts = _switch_num_experts(glu)
            if n_experts and k > n_experts:
                raise ValueError(
                    f"MoE top-k override {k} exceeds the {n_experts}-expert "
                    "stack on an offloaded layer"
                )
            hit = False
            for target in (
                owner,
                getattr(owner, "gate", None),
                getattr(owner, "router", None),
            ):
                if target is None:
                    continue
                for attr in ("top_k", "num_experts_per_tok"):
                    current = getattr(target, attr, None)
                    if isinstance(current, int):
                        if trained_k is None:
                            trained_k = current
                        setattr(target, attr, k)
                        hit = True
            if hit:
                overridden += 1
    if overridden:
        print(
            f"[stream] MoE top-k override: {trained_k}->{k} experts/token "
            f"on {overridden} offloaded MoE layers (lossy - outputs differ "
            "from the trained router)"
        )
    else:
        print(
            "[stream] MoE top-k override found no offloaded MoE block "
            "with a router top-k attribute - no effect"
        )
    return overridden
