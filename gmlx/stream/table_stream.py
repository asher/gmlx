"""Streamable lookup-table components (PLE tables and kin).

Some archs carry a large embedding-style lookup table whose streaming
economics beat the routed experts': the qwen4exp PLE n-gram table is
26.8 GiB resident but a decode step gathers 16 rows (~1.4 KB). When a
model is over the wired budget, offloading such a table first can bring
the rest of the model (experts included) back under budget, so the
selection ladder in ``install_expert_streaming`` consults this module
before deciding to stream experts.

The hard constraint: Metal residency is per buffer, so any GPU-stream op
that references the table wires all of it. A streamed table must never
be a GPU-stream input; the row gather runs on a dedicated CPU stream
(not the default CPU stream, which offloaded experts occupy in compose
mode) and only the gathered rows - a fresh, small buffer - cross back to
the GPU for dequantization.

This module is the single source of truth for what is streamable on an
arch: ``every_token_ranges`` (pin_weights), the load-time GPU warm touch
and the page-cache populate all exclude declared components through it,
so a streamed table can be neither mlocked, GPU-touched nor read whole
by the load path.

``GMLX_STREAM_PLE``: unset = automatic (stream the table when the rest
of the model fits the budget without it, or the model is over budget); ``0`` = never stream the table; ``1`` = force table
streaming even on a fits-in-RAM model (the overhead A/B). It also takes
the words of a model's ``tables:`` key (``auto``, ``memory``, ``disk``),
which reaches a serve build in its env window and ``run`` and ``chat``
in the process env: ``disk`` is ``1``, ``auto`` is unset, and ``memory``
holds the tables whenever the whole load fits (``holds_tables``), else
reads them from the file as ``auto`` does. ``--stream-cpu``
forces it too, because that mode streams the experts whatever the model
size. When the model is still over budget without the tables, the
experts stream as well (compose); ``GMLX_STREAM_PLE_COMPOSE=0`` keeps
the tables resident and streams only the experts.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from typing import Any, Callable, NamedTuple, Union

import mlx.core as mx

_log = logging.getLogger(__name__)


class StreamableTable(NamedTuple):
    """One streamable lookup-table component of an arch."""
    param_path: str   # dotted module path on the loaded model, e.g. "model.ple_embed"
    gguf_name: str    # wire tensor name, e.g. "per_layer_token_embd.weight"


# Fixed tiers, or a callable for an arch whose tables sit on a variable
# set of layers (deepseek41 reads its engram layer ids from the config).
TableTiers = Union[
    tuple[StreamableTable, ...], Callable[[Any], "tuple[StreamableTable, ...]"]
]


class ArchTables(NamedTuple):
    """An arch's streamable tables, addressed two ways.

    ``tiers`` needs a loaded model; ``name_pattern`` matches the wire
    names and serves the header-only pricing paths (the fit planner, the
    preload gate, the residency footprint), which never hold one.
    """
    arch: str            # GGUF general.architecture
    name_pattern: str    # full-match regex over wire tensor names
    tiers: TableTiers    # ordered, cheapest-to-stream first
    # The model issues every table read before its first layer runs
    # (``prefetch``), so a table read from the file costs a load without
    # a stream flag no decode time: such a load reads it from the file
    # when the rest of the model fits the budget without it.
    reads_ahead: bool = False
    # What the load's stream line calls the tables.
    label: str = "lookup tables"
    # Bytes of rows a table keeps from its reads from the file (mlx-kquant
    # KQ_FILE_ROWS_CACHE_BYTES), when the user set neither cache variable.
    file_rows_cache_bytes: int = 0
    # A row read from the file still costs a step its wait on the read
    # (hy_v4_flash: 0.5 ms a decode token, a fifth of a prefill chunk;
    # qwen4exp: 2 to 6% of a decode step or speculative round), so
    # the load holds the tables in memory whenever the whole of it fits
    # the budget, and reads them from the file only when it is over
    # (``tables_bring_under``), a stream flag or GMLX_STREAM_PLE=1 asks,
    # or the check before the load finds the memory free now short of
    # them (``table_pread.deferred_tables``).
    holds_when_fits: bool = False


def _deepseek_v41_tiers(model, prefix: str = "") -> tuple[StreamableTable, ...]:
    """One engram table per engram layer, or one table they all share."""
    root = _resolve(model, prefix.rstrip(".")) if prefix else model
    inner = getattr(root, "model", root)
    if getattr(inner, "engram_embed", None) is not None:
        return (StreamableTable(f"{prefix}model.engram_embed",
                                "per_layer_token_embd.weight"),)
    layers = getattr(inner, "layers", None) or ()
    return tuple(
        StreamableTable(f"{prefix}model.layers.{i}.engram.embed",
                        f"blk.{i}.engram_embd.weight")
        for i, layer in enumerate(layers)
        if getattr(layer, "engram", None) is not None
    )


def _deepseek_v41_vl_tiers(model) -> tuple[StreamableTable, ...]:
    """The same tables, under the VLM container's text tower."""
    return _deepseek_v41_tiers(model, "language_model.")


_DEEPSEEK_V41_TABLES = r"blk\.\d+\.engram_embd\.weight|per_layer_token_embd\.weight"

# model_type -> tables, cheapest-to-stream first; implemented archs only
# (embed_tokens is the next candidate, not wired yet).
STREAMABLE_TABLES: dict[str, ArchTables] = {
    "qwen4_exp": ArchTables(
        arch="qwen4exp",
        name_pattern=r"per_layer_token_embd\.weight",
        tiers=(StreamableTable("model.ple_embed",
                               "per_layer_token_embd.weight"),),
        label="per-layer embedding table",
        file_rows_cache_bytes=256 << 20,
        holds_when_fits=True,
    ),
    "deepseek_v41": ArchTables(
        arch="deepseek41",
        name_pattern=_DEEPSEEK_V41_TABLES,
        tiers=_deepseek_v41_tiers,
        reads_ahead=True,
        label="engram tables",
        file_rows_cache_bytes=256 << 20,
    ),
    # One shared engram table, at the same module path as deepseek_v41's.
    "hy_v4_flash": ArchTables(
        arch="hy_v4_flash",
        name_pattern=r"per_layer_token_embd\.weight",
        tiers=_deepseek_v41_tiers,
        reads_ahead=True,
        label="engram table",
        holds_when_fits=True,
    ),
    "deepseek_v41_vl": ArchTables(
        arch="deepseek41",
        name_pattern=_DEEPSEEK_V41_TABLES,
        tiers=_deepseek_v41_vl_tiers,
        reads_ahead=True,
        label="engram tables",
        file_rows_cache_bytes=256 << 20,
    ),
    "hy_v4_flash_vl": ArchTables(
        arch="hy_v4_flash",
        name_pattern=r"per_layer_token_embd\.weight",
        tiers=_deepseek_v41_vl_tiers,
        reads_ahead=True,
        label="engram table",
        holds_when_fits=True,
    ),
}

_NAME_RE_CACHE: dict[str, re.Pattern] = {}


def tables_read_ahead(arch: str | None) -> bool:
    """Whether ``arch`` (GGUF general.architecture) reads its tables
    ahead of its layers, so a table can serve from the file without a
    stream flag (``ArchTables.reads_ahead``)."""
    return any(spec.arch == arch and spec.reads_ahead
               for spec in STREAMABLE_TABLES.values())


def tables_held_when_fit(arch: str | None) -> bool:
    """Whether ``arch`` (GGUF general.architecture) holds its tables in
    memory whenever the whole load fits the budget
    (``ArchTables.holds_when_fits``)."""
    return bool(arch) and any(spec.arch == arch and spec.holds_when_fits
                              for spec in STREAMABLE_TABLES.values())


def holds_tables(arch: str | None, env=None) -> bool:
    """Whether a load of ``arch`` holds its tables in memory whenever the
    whole of it fits the budget: the arch's own rule
    (``tables_held_when_fit``), or the model's ``tables: memory``."""
    return tables_held_when_fit(arch) or stream_ple_env(env) == "memory"


def table_label(arch: str | None) -> str:
    """What a stream line calls ``arch``'s streamable tables."""
    return next((spec.label for spec in STREAMABLE_TABLES.values()
                 if spec.arch == arch), "lookup tables")


def streamable_table_names(arch: str | None) -> re.Pattern | None:
    """Wire names of ``arch``'s streamable tables, or None when it has
    none. The name-level half of the registry: header-only callers price
    a match as streamed, not as an every-token weight."""
    if not arch:
        return None
    hit = _NAME_RE_CACHE.get(arch)
    if hit is not None:
        return hit
    for spec in STREAMABLE_TABLES.values():
        if spec.arch == arch:
            hit = re.compile(spec.name_pattern)
            _NAME_RE_CACHE[arch] = hit
            return hit
    return None


def _resolve(model, path: str):
    obj = model
    for part in path.split("."):
        if part.isdigit():
            try:
                obj = obj[int(part)]
            except (IndexError, KeyError, TypeError):
                return None
        else:
            obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def resident_table_bytes(mod) -> int:
    """Bytes of ``mod``'s table that live in an array. A table past the
    device buffer ceiling is read from the GGUF and has no array, so it
    weighs nothing here. Its file size is on ``_kq_table_source``."""
    w = getattr(mod, "weight", None)
    return 0 if w is None else int(w.nbytes)


def streamable_tables_for(model, include_in_ram: bool = False
                          ) -> list[tuple[StreamableTable, object]]:
    """The declared streamable tables present on ``model`` (missing paths
    are skipped: e.g. a build without the optional table). A table held
    in memory as its file bytes counts only with ``include_in_ram``."""
    spec = STREAMABLE_TABLES.get(getattr(model, "model_type", None))
    if spec is None:
        return []
    tiers = spec.tiers(model) if callable(spec.tiers) else spec.tiers
    out = []
    for tier in tiers:
        mod = _resolve(model, tier.param_path)
        if mod is None or (getattr(mod, "_kq_table_in_ram", False)
                           and not include_in_ram):
            # A table held in memory as its file bytes
            # (``table_pread.install_deferred_tables``) is a weight like
            # any other: no ladder streams it.
            continue
        if (getattr(mod, "weight", None) is not None
                or getattr(mod, "_kq_table_source", None) is not None):
            out.append((tier, mod))
    return out


def table_bytes(model) -> int:
    """Total bytes of the declared streamable tables on ``model``.

    Array bytes only. Both callers subtract this from a total that sums
    live parameter arrays, and a figure subtracted from a total may only
    count what that total counts: ``expert_streaming`` goes negative and
    picks the wrong tier otherwise, ``budget._decode_arena_bytes`` clamps
    at 0 and silently zeroes the arena. ``plan.ModelPlan`` subtracts a
    table figure too, but from a header-derived total that does count the
    file bytes, so that one is right to count them."""
    return sum(resident_table_bytes(m) for _, m in streamable_tables_for(model))


def file_table_bytes(model) -> int:
    """Bytes of the declared tables on ``model`` that are read from the
    GGUF (``table_pread``): in no array, so in no parameter total, but in
    the text bytes the header prices."""
    return sum(src.nbytes for _, m in streamable_tables_for(model)
               for src in [getattr(m, "_kq_table_source", None)]
               if src is not None)


def streamed_table_bytes(model) -> int:
    """Bytes of tables actually streamed. A declared table left resident
    (fallback) is wired like any other weight and must stay charged in
    wired-budget accounting."""
    return sum(resident_table_bytes(m) for _, m in streamable_tables_for(model)
               if getattr(m, "_kq_table_streamed", False))


# The words of a model's ``tables:`` key (config.TABLE_PLACES) that
# GMLX_STREAM_PLE spells otherwise.
_PLACE_VALUES = {"auto": "", "disk": "1"}


def stream_ple_env(env=None) -> str:
    """GMLX_STREAM_PLE under ``env``: ``""`` (automatic), ``"0"``, ``"1"``
    or ``"memory"``. A ``tables:`` word reads as its value: ``disk`` as
    ``1``, ``auto`` as unset."""
    from gmlx.envflags import env_value

    if env is not None and "GMLX_STREAM_PLE" in env:
        raw = env["GMLX_STREAM_PLE"]
    elif (tl := getattr(_THREAD_STATE, "tables", None)) is not None:
        raw = tl
    else:
        raw = env_value("GMLX_STREAM_PLE", env)
    raw = (raw or "").strip().lower()
    return _PLACE_VALUES.get(raw, raw)


_FORCED = False
_THREAD_STATE = threading.local()


@contextlib.contextmanager
def segment_table_context(path: str | None = None, tables: str | None = None):
    """Per-thread table state for a follower segment load or pricing:
    isolates forced, for-memory, hold-allowed, guarded-wire, expert-memory,
    install-follows and untracked-table state from concurrent local builds,
    and resolves the hold flag from ``tables`` (falling back to
    ``SHELL_STREAM_PLE`` when None)."""
    from gmlx.config import SHELL_STREAM_PLE

    prev_forced = getattr(_THREAD_STATE, "forced", None)
    prev_mem = getattr(_THREAD_STATE, "for_memory", None)
    prev_hold = getattr(_THREAD_STATE, "hold_allowed", None)
    prev_guarded = getattr(_THREAD_STATE, "guarded", None)
    prev_experts = getattr(_THREAD_STATE, "experts_for_memory", None)
    prev_install = getattr(_THREAD_STATE, "install_follows", None)
    prev_untracked = getattr(_THREAD_STATE, "untracked", None)
    prev_tables = getattr(_THREAD_STATE, "tables", None)
    raw = tables if tables is not None else (SHELL_STREAM_PLE or "")
    effective = raw.strip().lower()
    _THREAD_STATE.forced = False
    _THREAD_STATE.for_memory = False
    _THREAD_STATE.tables = effective if tables is not None else None
    _THREAD_STATE.hold_allowed = (_PLACE_VALUES.get(effective, effective) == "memory")
    _THREAD_STATE.guarded = {}
    _THREAD_STATE.experts_for_memory = {}
    _THREAD_STATE.install_follows = set()
    _THREAD_STATE.untracked = {}
    try:
        yield
    finally:
        _THREAD_STATE.forced = prev_forced
        _THREAD_STATE.for_memory = prev_mem
        _THREAD_STATE.hold_allowed = prev_hold
        _THREAD_STATE.guarded = prev_guarded
        _THREAD_STATE.experts_for_memory = prev_experts
        _THREAD_STATE.install_follows = prev_install
        _THREAD_STATE.untracked = prev_untracked
        _THREAD_STATE.tables = prev_tables


def force_table_stream(on: bool = True) -> None:
    """Latch ``--stream-cpu`` or ``--stream-experts`` before the weights
    load. The load-time warm touch runs before ``install_expert_streaming``,
    so it cannot see the flag the placement call carries; without the latch
    it would GPU-touch the tables and expert stacks the placement then
    streams."""
    global _FORCED
    _FORCED = bool(on)


# Real paths of the GGUFs whose next load streams its tables because the
# memory free now holds the model only without them.
_FOR_MEMORY: set[str] = set()


def _key(path: str) -> str:
    return os.path.realpath(os.path.expanduser(path))


def stream_tables_for_memory(path: str, on: bool = True) -> None:
    """Latch the table-only step for the loads of ``path``: the check
    before the load found the model short of the memory free now, and
    within it with its tables read from the file. The tables then stream
    and the experts stay in memory if they fit, as for a model its
    tables bring under the budget. Each load of the path sets or clears
    it before the weights load."""
    (_FOR_MEMORY.add if on else _FOR_MEMORY.discard)(_key(path))


def tables_for_memory(path: str | None) -> bool:
    """Whether the check before the load latched the table-only step for
    ``path`` (``stream_tables_for_memory``)."""
    tl = getattr(_THREAD_STATE, "for_memory", None)
    if tl is not None:
        return bool(tl)
    if not path:
        return False
    return _key(path) in _FOR_MEMORY


# Real paths of the GGUFs whose next load may hold its tables in memory
# as their bytes: the check before the load ran and passed with them.
_HOLD_ALLOWED: set[str] = set()


def allow_table_hold(path: str, on: bool = True) -> None:
    """Latch, for the loads of ``path``, that the check before the load
    (a run's, or a serve build's) judged the live memory and passed with
    the tables it holds. A load holds a table by its arch's rule only
    under it (``table_pread.load_table_sources``, ``rule_arch``); a load
    no such check ran before, as ``gmlx kld`` or ``train``, reads the
    table from the file. Each check sets or clears it before the weights
    load."""
    (_HOLD_ALLOWED.add if on else _HOLD_ALLOWED.discard)(_key(path))


def table_hold_allowed(path: str | None) -> bool:
    """Whether the check before the load latched the hold for ``path``
    (``allow_table_hold``)."""
    tl = getattr(_THREAD_STATE, "hold_allowed", None)
    if tl is not None:
        return bool(tl)
    if not path:
        return False
    return _key(path) in _HOLD_ALLOWED


def rule_arch(arch: str | None, path: str | None,
              hold: bool | None = None) -> str | None:
    """The arch whose table rule a load of ``path`` follows. An arch that
    gathers its tables per layer follows its own rule only on a load the
    check before it cleared to hold them (``hold``, read from
    ``table_hold_allowed`` when None); any other load of it follows no
    arch's rule (None) and reads them from the file whenever the rest of
    it fits. An arch that reads its tables ahead keeps its rule: its
    loader reads the latch itself (``table_pread.load_table_sources``)."""
    if tables_read_ahead(arch):
        return arch
    if hold is None:
        hold = table_hold_allowed(path)
    return arch if hold else None


# Real paths of the GGUFs whose next load its install wires in chunks,
# with the KV room and the other bytes the check before the load kept.
_GUARDED: dict[str, tuple] = {}


def _guarded_map() -> dict[str, tuple]:
    tl = getattr(_THREAD_STATE, "guarded", None)
    return tl if tl is not None else _GUARDED


def guard_resident_wire(path: str, on: bool = True, room=None,
                        extra: int = 0) -> None:
    """Latch the chunked wire for the loads of ``path``: a MoE that the
    check before the load keeps in memory, whose install wires it in
    chunks under the chunk guard
    (``expert_streaming.install_unflagged_tables``). The warm touch then
    leaves its weights alone, since a touch wires them in one burst
    before the guard reads memory. ``room`` (``budget.KvRoom``) and
    ``extra`` bytes are what that check kept beside the set, and the
    guard keeps the same; with no ``room`` the install prices it again.
    Each load of the path sets or clears it before the weights load, and
    the install clears it."""
    target = _guarded_map()
    if on:
        target[_key(path)] = (room, int(extra))
    else:
        target.pop(_key(path), None)


def guarded_wire_keep(path: str | None) -> tuple:
    """``(room, extra)`` latched for ``path`` (``guard_resident_wire``),
    else ``(None, 0)``."""
    return _guarded_map().get(_key(path), (None, 0)) if path else (None, 0)


def resident_wire_guarded(path: str | None) -> bool:
    """Whether the next load of ``path`` wires in chunks at its install
    (``guard_resident_wire``)."""
    return bool(path) and _key(path) in _guarded_map()


# Real paths of the GGUFs whose next load streams its experts for want of
# memory, with the leg of the check that found them short.
_EXPERTS_FOR_MEMORY: dict[str, str] = {}


def _experts_for_memory_map() -> dict[str, str]:
    tl = getattr(_THREAD_STATE, "experts_for_memory", None)
    return tl if tl is not None else _EXPERTS_FOR_MEMORY


def stream_experts_for_memory(path: str, reason: str = "") -> None:
    """Latch the next load of ``path`` with no stream placement to stream
    its experts: the serve check before the load found them short of the
    memory free now or past the budget (``reason``: ``WireCheck.reason``).
    Its install streams them without trying the wire
    (``expert_streaming.install_unflagged_tables``), as a run streams them
    with the check's line. An empty ``reason`` clears it; the install
    clears it too."""
    target = _experts_for_memory_map()
    if reason:
        target[_key(path)] = reason
    else:
        target.pop(_key(path), None)


def experts_stream_for_memory(path: str | None) -> str:
    """The leg ``stream_experts_for_memory`` latched for ``path``, or
    empty."""
    return _experts_for_memory_map().get(_key(path), "") if path else ""


def unflagged_tables_stream(path: str | None, total_bytes: int, tbytes: int,
                            budget: int | None, env=None,
                            arch: str | None = None) -> bool:
    """The table-only step of a load of ``path`` with no stream flag: the
    rest of the model fits ``budget`` without its tables
    (``tables_bring_under``, by ``arch``'s rule), or the check before the
    load latched the step for the memory free now
    (``tables_for_memory``). ``GMLX_STREAM_PLE=1`` forces the step and
    ``GMLX_STREAM_PLE=0`` keeps the tables resident."""
    ple = stream_ple_env(env)
    if ple == "0" or not tbytes:
        return False
    return (ple == "1" or tables_for_memory(path)
            or tables_bring_under(total_bytes, tbytes, budget, env, arch))


def table_stream_selected(model, total_bytes: int, budget: int | None,
                          force_stream: bool = False,
                          hold: bool = False) -> bool:
    """The selection ladder's step-1 test, shared by the loader and the
    load-time warm touch so both see the same decision: stream the
    declared tables iff forced (``GMLX_STREAM_PLE=1``, or ``--stream-cpu``,
    which streams the experts whatever the model size), the rest of the
    model fits the budget without them, or the model is over budget. When
    the rest fits, the experts go resident (table-only); otherwise the
    experts stream too (compose; ``GMLX_STREAM_PLE_COMPOSE=0`` keeps the
    table resident instead). ``hold``: the check before the load cleared
    the tables' hold (``rule_arch``)."""
    spec = STREAMABLE_TABLES.get(getattr(model, "model_type", None))
    arch = spec.arch if spec is not None else None
    return _selected(table_bytes(model), total_bytes, budget, force_stream,
                     arch=rule_arch(arch, None, hold))


def tables_bring_under(total_bytes: int, tbytes: int, budget: int | None,
                       env=None, arch: str | None = None) -> bool:
    """The ladder's table-only step: a load whose declared tables leave
    the rest of it under ``budget``, whether or not the whole load is
    over. The tables then serve from disk and the experts stay resident,
    since a load that fits whole only just would lose its experts to a
    short wire. An ``arch`` that holds its tables when they fit, or a
    model set to ``tables: memory`` (``holds_tables``), takes the step
    only when the whole load is over ``budget``: a row read from the
    file still costs each step its wait. ``GMLX_STREAM_PLE=0`` keeps the
    tables resident."""
    if stream_ple_env(env) == "0" or not tbytes or budget is None:
        return False
    if holds_tables(arch, env) and total_bytes <= budget:
        return False
    return total_bytes - tbytes <= budget


def _selected(tbytes: int, total_bytes: int, budget: int | None,
              force_stream: bool, env=None, arch: str | None = None) -> bool:
    from gmlx.envflags import env_bool

    ple = stream_ple_env(env)
    if ple == "0":
        return False
    if not tbytes:
        return False
    if ple == "1" or force_stream or _is_forced():
        return True
    if tables_bring_under(total_bytes, tbytes, budget, env, arch):
        return True
    if budget is None or total_bytes <= budget:
        return False
    return env_bool("GMLX_STREAM_PLE_COMPOSE", True, env)


def _is_forced() -> bool:
    tl = getattr(_THREAD_STATE, "forced", None)
    if tl is not None:
        return bool(tl)
    return _FORCED


def latched() -> bool:
    """Whether a stream flag latched table streaming for the next load."""
    return _is_forced()


# Real paths of the GGUFs whose loads the caller follows with the table
# stream's install (table_install_follows).
_INSTALL_FOLLOWS: set[str] = set()


def _install_follows_set() -> set[str]:
    tl = getattr(_THREAD_STATE, "install_follows", None)
    return tl if tl is not None else _INSTALL_FOLLOWS


def table_install_follows(path: str | None, on: bool = True) -> None:
    """Declare that the caller installs the table stream on the model it
    loads from ``path`` (the serve build, and ``gmlx run``, ``chat``,
    ``capture`` and ``kld`` through their placement), before the load;
    ``on=False`` ends the declaration. Only such a load maps a table
    outside MLX's tracker (``tables_load_untracked``): any other caller
    would gather the whole table on the GPU, made resident by every
    command buffer that reads it with nothing counting it, so its table
    loads MLX-tracked."""
    if path:
        target = _install_follows_set()
        (target.add if on else target.discard)(_key(path))


def install_follows(path: str | None) -> bool:
    """Whether the caller declared the table stream's install on the
    model it loads from ``path`` (``table_install_follows``)."""
    return bool(path) and _key(path) in _install_follows_set()


def untracked_tables_supported() -> bool:
    """Whether the installed mlx-kquant maps a tensor outside MLX's
    tracker (``load_gguf(untracked=...)``)."""
    import mlx_kquant as kq

    return "untracked" in (getattr(kq.load_gguf, "__doc__", None) or "")


def tables_stream_for_sure(path: str | None, env=None,
                           forced: bool = False,
                           latched: bool | None = None) -> bool:
    """Whether a load of ``path`` streams every streamable table it maps,
    decided before the load: a stream placement streams them (``forced``,
    or the flag ``force_table_stream`` latched), the check before the load
    latched the table-only step (``stream_tables_for_memory``), or the
    rest of the model fits the stream budget without them
    (``capacity.gathered_table_bytes``). ``GMLX_STREAM_PLE=0`` keeps the
    tables resident and ``GMLX_STREAM_PLE_COMPOSE=0`` can, so under
    either nothing is sure. Such a load maps the tables outside MLX's
    tracker (``untracked_table_names``). ``latched`` stands for the
    flag's latch, read when None."""
    from gmlx.envflags import env_bool

    if (not path or stream_ple_env(env) == "0"
            or not env_bool("GMLX_STREAM_PLE_COMPOSE", True, env)):
        return False
    if latched is None:
        latched = _is_forced()
    if forced or latched or tables_for_memory(path):
        return True
    from gmlx.serve.capacity import gathered_table_bytes

    return gathered_table_bytes(path, env=env) > 0


# GGUF types of a float table the loader casts to the activation dtype.
_CAST_TYPES = frozenset({"F32", "F16"})


def _native_fp_codecs(path: str | None) -> set[str]:
    """The native-fp codecs (mxfp4, nvfp4) any tensor of ``path`` holds:
    the loader packs all of them or none."""
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.native_fp import NATIVE_FP_CODECS
    from gmlx.load.preflight import find_split_shards

    out: set[str] = set()
    for shard in find_split_shards(str(path)) if path else ():
        out |= {t.type_name.lower() for t in
                scan_gguf(shard, array_limit=0).tensors
                if t.type_name.lower() in NATIVE_FP_CODECS}
    return out


def table_load_copies(type_name: str, path: str | None = None,
                      env=None) -> bool:
    """Whether the load of ``path`` writes a table stored as GGUF
    ``type_name`` into a buffer of its own, so no view of the file holds
    it: an F32 or F16 table the loader casts, or an MXFP4 or NVFP4 table
    the packed native-fp mode repacks (``GMLX_NATIVE_FP=packed``, or auto
    on an mlx-kquant without one of the model's native-fp codecs). Such
    a table loads MLX-tracked."""
    name = str(type_name).upper()
    if name in _CAST_TYPES:
        return True
    from gmlx.envflags import env_value
    from gmlx.load.native_fp import NATIVE_FP_CODECS

    codec = name.lower()
    if codec not in NATIVE_FP_CODECS:
        return False
    mode = (env_value("GMLX_NATIVE_FP", env) or "auto").strip().lower()
    if mode == "packed":
        return True
    if mode == "wire":
        return False
    import mlx_kquant as kq

    return not ({codec} | _native_fp_codecs(path)) <= set(kq.codecs())


def _mapped_tables(path: str | None, env=None, forced: bool = False) -> list:
    """Header records of the streamable tables a load of ``path`` maps:
    those it neither reads from the file nor holds as their bytes
    (``table_pread.load_table_sources``), under a stream placement when
    ``forced``, else the one latched. Empty when the header cannot be
    read or the arch declares none."""
    try:
        from gmlx.load.headerscan import scan_gguf
        from gmlx.load.preflight import find_split_shards

        from .table_pread import load_table_sources

        shards = find_split_shards(str(path)) if path else []
        if not shards:
            return []
        arch = scan_gguf(shards[0], include_tensors=False,
                         array_limit=0).kv.get("general.architecture")
        pattern = streamable_table_names(arch)
        if pattern is None:
            return []
        skip = set(load_table_sources(shards, arch, env=env,
                                      latched=True if forced else None))
        return [t for s in shards for t in scan_gguf(s, array_limit=0).tensors
                if pattern.fullmatch(t.name) and t.name not in skip]
    except Exception:
        return []


def copied_table_bytes(path: str | None, env=None) -> int:
    """Bytes of the streamable tables a load of ``path`` maps MLX-tracked
    because it writes one of them into a buffer of its own
    (``table_load_copies``): every table it maps then, else 0."""
    mapped = _mapped_tables(path, env)
    if any(table_load_copies(t.type_name, path, env) for t in mapped):
        return sum(int(t.nbytes) for t in mapped)
    return 0


def _maps_untracked(path: str | None, env, forced: bool) -> bool:
    """A load of ``path`` whose caller installs the table stream maps a
    streamable table outside MLX's tracker: mlx-kquant can, the load
    streams its tables for sure (``forced``: a stream placement) and maps
    at least one, and it writes none into a buffer of its own
    (``table_load_copies``)."""
    if not (untracked_tables_supported()
            and tables_stream_for_sure(path, env, forced)):
        return False
    mapped = _mapped_tables(path, env, forced)
    return bool(mapped) and not any(
        table_load_copies(t.type_name, path, env) for t in mapped)


def predicts_untracked(path: str | None, stream=None, env=None) -> bool:
    """Whether a load of ``path`` under the stream placement ``stream``
    (None, ``"experts"`` or ``"cpu"``), by a caller that installs the
    table stream, maps a streamable table outside MLX's tracker: the
    prediction a process decides the wired cap on before its first load
    (``capacity.decide_cap``). False when the header cannot be read."""
    try:
        return _maps_untracked(path, env, stream in ("cpu", "experts"))
    except Exception:
        return False


def tables_load_untracked(path: str | None, env=None) -> bool:
    """Whether a load of ``path`` maps a streamable table outside MLX's
    tracker, decided before the load as the wire load decides per shard
    (``untracked_table_names``): the process is under the wired cap
    (``capacity.cap_applies``), the caller installs the table stream on
    the model (``table_install_follows``), and the load maps one
    (``predicts_untracked``, its placement latched by
    ``force_table_stream``). The load can still fall back to tracked
    buffers; its install then pins the wired limit."""
    from gmlx.serve.capacity import cap_applies

    return (cap_applies() and install_follows(path)
            and _maps_untracked(path, env, False))


def untracked_table_names(path: str | None, shard: str, arch: str | None,
                          skip=(), env=None) -> list[str]:
    """Wire names of the streamable tables in ``shard`` that a load of
    ``path`` maps outside MLX's tracker: when the caller installs the
    table stream on the model (``table_install_follows``), those it
    streams for sure (``tables_stream_for_sure``), less the ones it reads
    from the file (``skip``). MLX never counts or wires such a buffer, so
    its install leaves the wired limit free. Empty in a process not under
    the wired cap (``capacity.cap_applies``), for any other load, and for
    one that writes any table it maps into a buffer of its own
    (``table_load_copies``): every table of that load loads tracked, as
    ``tables_load_untracked`` predicts."""
    from gmlx.serve.capacity import cap_applies

    pattern = streamable_table_names(arch)
    if (pattern is None or not cap_applies() or not install_follows(path)
            or not tables_stream_for_sure(path, env)
            or any(table_load_copies(t.type_name, path, env)
                   for t in _mapped_tables(path, env))):
        return []
    from gmlx.load.headerscan import scan_gguf

    skipped = set(skip or ())
    return sorted(t.name for t in scan_gguf(shard, array_limit=0).tensors
                  if pattern.fullmatch(t.name) and t.name not in skipped)


# Real shard path -> the streamable tables its last load mapped outside
# MLX's tracker.
_UNTRACKED: dict[str, frozenset] = {}


def _untracked_map() -> dict[str, frozenset]:
    tl = getattr(_THREAD_STATE, "untracked", None)
    return tl if tl is not None else _UNTRACKED


def note_untracked_load(shard: str, names) -> None:
    """Record the tables the last load of ``shard`` mapped untracked:
    none after a load that fell back to tracked buffers."""
    target = _untracked_map()
    if names:
        target[_key(shard)] = frozenset(names)
    else:
        target.pop(_key(shard), None)


def _table_hosts(model) -> list:
    """``model`` and its text model, where a VLM keeps the tables."""
    text = getattr(model, "language_model", None)
    return [model] if text is None or text is model else [model, text]


def mark_untracked_tables(model, paths) -> int:
    """Flag each streamable table of ``model`` that the load of ``paths``
    (its GGUF files) mapped outside MLX's tracker
    (``_kq_table_untracked``), for its install and accounting. Returns
    their bytes: MLX never counts nor wires them, so they belong in no
    budget."""
    target = _untracked_map()
    names: set[str] = set()
    for p in paths or ():
        names |= target.get(_key(p), frozenset())
    total = 0
    seen: set[int] = set()
    for host in _table_hosts(model):
        for tier, mod in streamable_tables_for(host):
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            flag = (tier.gguf_name in names
                    and getattr(mod, "weight", None) is not None)
            mod._kq_table_untracked = flag
            if flag:
                total += resident_table_bytes(mod)
    return total


def _untracked_tables(model):
    seen: set[int] = set()
    for host in _table_hosts(model):
        for tier, mod in streamable_tables_for(host):
            if id(mod) not in seen and getattr(mod, "_kq_table_untracked",
                                                False):
                seen.add(id(mod))
                yield tier, mod


def untracked_table_bytes(model) -> int:
    """Array bytes of the tables on ``model`` its load mapped outside
    MLX's tracker (``mark_untracked_tables``)."""
    return sum(resident_table_bytes(m) for _, m in _untracked_tables(model))


def untracked_table_gguf_names(model) -> list[str]:
    """GGUF names of the tables on ``model`` its load mapped outside MLX's
    tracker (``mark_untracked_tables``)."""
    return [tier.gguf_name for tier, _ in _untracked_tables(model)]


def untracked_table_array_ids(model) -> set[int]:
    """``id()``s of the table arrays ``model``'s load mapped outside MLX's
    tracker: a GPU touch would page them in for nothing."""
    return {id(m.weight) for _, m in _untracked_tables(model)}


def streamed_table_ranges(shards: list[str], budget: int | None,
                          env=None, keep=None) -> dict[str, list[tuple[int, int]]]:
    """Absolute byte ranges, by shard path, of the streamable tables a
    load of ``shards`` keeps out of memory, from the headers alone: all of
    them when the warm touch's test selects them (``_selected`` on header
    bytes, ``budget`` as the touch uses it), else those the load reads
    from the file itself (``table_pread.load_table_sources``: the rows it
    reads, and the tables it holds as their bytes). The page-cache
    populate leaves these bytes unread, since the model reads a few rows
    of them a token or the load reads them once, past the page cache.
    ``keep``, when given, restricts pricing to the tensors a segment loads."""
    from gmlx.load.headerscan import scan_gguf

    from .table_pread import load_table_sources

    if not shards:
        return {}
    scans = [scan_gguf(s, array_limit=0) for s in shards]
    arch = scans[0].kv.get("general.architecture")
    pattern = streamable_table_names(arch)
    if pattern is None:
        return {}
    tables = [(h.path, t.name, h.data_offset + t.offset, t.nbytes)
              for h in scans for t in h.tensors
              if pattern.fullmatch(t.name) and (keep is None or keep(t.name))]
    if not tables:
        return {}
    total = sum(t.nbytes for h in scans for t in h.tensors
                if keep is None or keep(t.name))
    tbytes = sum(n for *_, n in tables)
    latch = any(tables_for_memory(p) for p in shards)
    hold = any(table_hold_allowed(p) for p in shards)
    # A segment load (keep is not None) disables arch hold rules, matching
    # deferred_tables so populate skips the tables the segment streams.
    rule = None if keep is not None else rule_arch(arch, None, hold)
    if _selected(tbytes, total, budget, latch, env, rule):
        selected = {name for _, name, _, _ in tables}
    else:
        # The tables a load holds as their file bytes it reads itself.
        selected = set(load_table_sources(shards, arch, env=env, holds=keep))
    out: dict[str, list[tuple[int, int]]] = {}
    for path, name, off, n in tables:
        if name in selected:
            out.setdefault(path, []).append((off, off + n))
    return {p: sorted(r) for p, r in out.items()}


class StreamPlan(NamedTuple):
    """What an install streams: the tables, the experts, and whether a
    selected table stays resident under GMLX_STREAM_PLE_COMPOSE=0."""
    tables: bool
    experts: bool
    table_kept: bool = False


def stream_plan(total_bytes: int, tbytes: int, budget: int | None, *,
                force_stream: bool = False, explicit: bool = False,
                latched: bool = False, env=None) -> StreamPlan:
    """The selection ladder, from byte counts alone: the installer runs it
    on the loaded model, and a serve build on the GGUF header before the
    load, so the build prices what the install will stream. ``explicit``
    (``stream: experts``) forces the experts to stream; ``latched``
    stands for the :func:`force_table_stream` latch a build sets later.
    ``env`` is a model's own env window, read over ``os.environ``: the
    install runs inside it, and the header prediction before it."""
    from gmlx.envflags import env_bool

    over = budget is not None and total_bytes > budget
    force = force_stream or explicit
    if not _selected(tbytes, total_bytes, budget, force or latched, env):
        return StreamPlan(False, force or over)
    if force or (budget is not None and total_bytes - tbytes > budget):
        if env_bool("GMLX_STREAM_PLE_COMPOSE", True, env):
            return StreamPlan(True, True)
        return StreamPlan(False, True, table_kept=True)
    return StreamPlan(True, False)


_TABLE_STREAMS = threading.local()


def table_stream() -> mx.Stream:
    """The dedicated CPU stream table gathers run on. Not the default CPU
    stream: offloaded experts queue there in compose mode, and a shared
    stream would park the layer-1 table gather behind expert work.

    One per thread: an MLX stream is its thread's (mlx 0.32), and a
    gather on another thread's stream fails or never runs. A serve model
    reads its table on its generation worker, which a reload replaces."""
    s = getattr(_TABLE_STREAMS, "stream", None)
    if s is None:
        # Materialize the device default first: a stream created before it
        # lands at index 0 and becomes the default (mlx 0.32.1).
        default = mx.default_stream(mx.cpu)
        s = mx.new_stream(mx.cpu)
        if s == default:  # belt against the index-0 surprise
            s = mx.new_stream(mx.cpu)
        _TABLE_STREAMS.stream = s
    return s


_WRAP_CACHE: dict[tuple[type, bool], type] = {}

# A decode step or a speculative verify gathers tens of rows, nearly all
# on pages the page cache does not hold, and the gather over the mapped
# table faults them in one at a time on the table stream while the GPU
# waits for the rows. Gathers of at most GMLX_TABLE_FILE_ROWS rows (512;
# 0 turns it off) of a table with a read-ahead attached, which knows its
# place in the file, read their rows with mlx-kquant's file_rows instead:
# the same bytes by parallel reads, a node on the same stream.
_FILE_ROWS_MAX: int | None = None
_FILE_ROWS_FAILED = 0
_ROWS_CACHE_SET = False
# The environment mlx-kquant reads its row cache bound from.
_KQ_ENV = os.environ


def _file_rows_max(kq) -> int:
    """The most rows a gather reads from the file (GMLX_TABLE_FILE_ROWS),
    0 when none does."""
    global _FILE_ROWS_MAX, _FILE_ROWS_FAILED
    if _FILE_ROWS_MAX is None:
        from gmlx.envflags import env_int

        _FILE_ROWS_MAX = (max(0, env_int("GMLX_TABLE_FILE_ROWS", 512))
                          if hasattr(kq, "file_rows") else 0)
        if _FILE_ROWS_MAX:
            # Failures counted before the first gather here belong to
            # another reader of the same counter.
            _FILE_ROWS_FAILED = kq.file_rows_failures()
    return _FILE_ROWS_MAX


_ROW_CACHE_VARS = ("KQ_FILE_ROWS_CACHE", "KQ_FILE_ROWS_CACHE_BYTES")


def _open_readahead(mod):
    """The read-ahead of ``mod``'s table, or None when it has none open."""
    ra = getattr(mod, "_kq_table_readahead", None)
    return None if ra is None or getattr(ra, "_closed", True) else ra


def arm_rows_cache(mod) -> None:
    """Set ``KQ_FILE_ROWS_CACHE_BYTES`` from ``mod``'s arch default before
    mlx-kquant's first row read, which reads it once."""
    global _ROWS_CACHE_SET
    want = getattr(mod, "_kq_rows_cache", 0)
    if want and not _ROWS_CACHE_SET:
        _ROWS_CACHE_SET = True
        if not set(_ROW_CACHE_VARS) & _KQ_ENV.keys():
            _KQ_ENV["KQ_FILE_ROWS_CACHE_BYTES"] = str(want)


def _read_rows(mod, ra, x, kq):
    """``kq.file_rows`` of the rows of ``x`` from ``ra``'s table, with the
    row cache bound the table asks for set before mlx-kquant's first row
    read, which reads it once."""
    arm_rows_cache(mod)
    return kq.file_rows(x, ra.path, ra.offset, ra.row_bytes, ra.rows,
                        stream=table_stream())


def _row_cache_slots(mod, row_bytes: int) -> int:
    """The rows mlx-kquant's row cache keeps of ``mod``'s table, whose
    rows are ``row_bytes``, as ``_read_rows`` sets its bound: 0 when it
    keeps none."""
    def num(name: str) -> int:
        try:
            return max(0, int(_KQ_ENV.get(name) or 0))
        except ValueError:
            return 0

    if set(_ROW_CACHE_VARS) & _KQ_ENV.keys():
        nbytes = num("KQ_FILE_ROWS_CACHE_BYTES")
        return (nbytes // (row_bytes + 8) if nbytes
                else num("KQ_FILE_ROWS_CACHE"))
    return int(getattr(mod, "_kq_rows_cache", 0) or 0) // (row_bytes + 8)


def _file_rows(mod, x, kq):
    """The rows of ``x`` read from the table's file, or None for the
    gather over the mapped table."""
    global _FILE_ROWS_FAILED
    if not _file_rows_max(kq) or x.size > _FILE_ROWS_MAX:
        return None
    ra = _open_readahead(mod)
    if ra is None:
        return None
    # A row file_rows cannot read comes back as zeros and is counted; the
    # count moves one call late, since this call's reads have not run.
    n = kq.file_rows_failures()
    if n != _FILE_ROWS_FAILED:
        bad, _FILE_ROWS_FAILED = n - _FILE_ROWS_FAILED, n
        raise OSError(
            f"{bad} table rows could not be read from "
            f"{os.path.basename(ra.path)}; the output since the last "
            "check is not valid")
    return _read_rows(mod, ra, x, kq)


def _wrapped_class(cls, kquant: bool):
    """Per-instance ``__class__`` swap target (same pattern as the expert
    CPU offload): the row gather - the only op that touches the table
    buffer - runs on the dedicated CPU stream; dequantization consumes the
    gathered rows (a fresh small buffer) on the default stream. The base is
    ``mlx_kquant.nn.KQuantEmbedding`` for kquant tables, or a plain
    ``nn.Embedding`` for native-fp loads; both expose ``weight`` and their
    forward is a row gather."""
    sub = _WRAP_CACHE.get((cls, kquant))
    if sub is not None:
        return sub

    # Per-op ``stream=`` only: ``with mx.stream(...)`` permanently rebinds
    # the CPU device default (mlx 0.32.1).
    if kquant:

        class _TableStream(cls):
            _kq_table_streamed = True

            def kq_gather_rows(self, x):
                """The rows of ``x`` as the table holds them, read on the
                table stream: the part of the forward a caller may submit
                ahead of the rest (``kq_decode_rows``)."""
                import mlx_kquant as kq

                gathered = _file_rows(self, x, kq)
                if gathered is None:
                    gathered = mx.take(
                        self["weight"], x, axis=0, stream=table_stream())
                return gathered

            def __call__(self, x):
                return self.kq_decode_rows(self.kq_gather_rows(x))

            def kq_decode_rows(self, gathered):
                """The forward from the gathered rows on, on the default
                stream."""
                import mlx_kquant as kq

                flat = gathered.reshape(-1, gathered.shape[-1])
                # As in KQuantEmbedding: a gather-only codec (mxfp8) can
                # pass the float16 range, so it decodes to the output dtype.
                dt = (None if kq.codec_has_matmul(self.kquant_type)
                      else self.out_dtype)
                deq = kq.dequantize(flat, self["scales"], self.kquant_type,
                                    dtype=dt)
                return deq.reshape(
                    *gathered.shape[:-1], self.dims).astype(self.out_dtype)

            def as_linear(self, x):
                raise RuntimeError(
                    "as_linear on a streamed table would run a GPU matmul "
                    "over the whole table buffer and wire it; a streamed "
                    "table cannot back a tied lm_head"
                )

    else:

        class _TableStream(cls):
            _kq_table_streamed = True

            def kq_gather_rows(self, x):
                """As on a kquant table: the read on the table stream."""
                return mx.take(self.weight, x, axis=0, stream=table_stream())

            def __call__(self, x):
                return self.kq_decode_rows(self.kq_gather_rows(x))

            def kq_decode_rows(self, out):
                # A table whose rows are a byte blob decodes off the table
                # buffer, on the default stream.
                decode = getattr(self, "decode_gathered", None)
                return out if decode is None else decode(out)

            def as_linear(self, x):
                raise RuntimeError(
                    "as_linear on a streamed table would run a GPU matmul "
                    "over the whole table buffer and wire it"
                )

    _TableStream.__name__ = cls.__name__ + "_TableStream"
    _WRAP_CACHE[(cls, kquant)] = _TableStream
    return _TableStream


def install_table_streaming(model) -> tuple[int, list[str]]:
    """Wrap the declared streamable tables for CPU-stream gathers and,
    when any of them is an MLX-tracked buffer, neutralize the wired-limit
    sweep. Returns ``(offloaded_bytes, gguf_names)``; the caller (the
    loader's selection ladder) owns the residency deduction and the
    decision log line. Idempotent."""
    from gmlx.stream.wired_limit import _neutralize_wired_limit_sweep

    offloaded = tracked = 0
    names: list[str] = []
    spec = STREAMABLE_TABLES.get(getattr(model, "model_type", None))
    for tier, mod in streamable_tables_for(model):
        if getattr(mod, "_hadamard", None) is not None:
            raise NotImplementedError(
                f"{tier.gguf_name}: table streaming re-implements the gather "
                f"and would drop the Hadamard un-rotation of its rows")
        if not getattr(mod, "_kq_table_streamed", False):
            mod.__class__ = _wrapped_class(
                mod.__class__, hasattr(mod, "kquant_type"))
            mod._kq_rows_cache = spec.file_rows_cache_bytes
        offloaded += resident_table_bytes(mod)
        if not getattr(mod, "_kq_table_untracked", False):
            tracked += resident_table_bytes(mod)
        names.append(tier.gguf_name)
    # A raised limit would wire a tracked table whole. A table its load
    # mapped untracked is in no residency set, so the limit stays free.
    if tracked:
        _neutralize_wired_limit_sweep()
    return offloaded, names


class _HeldTable:
    """Where a table held by its arch's rule sits: the model's GGUF, the
    shard that holds the table, and its wire name. Read from the headers
    at the hold, so the drop reads none: the shard's other tensors, which
    its map skips, and the tables' sources, which the read-ahead reads."""

    __slots__ = ("path", "shard", "name", "skip", "sources")

    def __init__(self, path: str, shard: str, name: str,
                 skip: list | None = None, sources: dict | None = None):
        self.path, self.shard, self.name = path, shard, name
        self.skip, self.sources = skip, sources


def hold_gathered_tables(model, gguf_path: str | None) -> int:
    """Mark the per-layer tables of ``model`` that its load holds in
    memory by its arch's rule (``capacity.gathered_hold_bytes``): a load
    the check before it cleared to hold them
    (``table_hold_allowed``), where any other load reads them from the
    file. ``drop_gathered_tables`` reads them from the file later.
    Returns their bytes, 0 for any other load."""
    from gmlx.serve.capacity import gathered_hold_bytes

    specs = [STREAMABLE_TABLES.get(getattr(h, "model_type", None))
             for h in _table_hosts(model)]
    if (not gguf_path or not table_hold_allowed(gguf_path)
            or not any(s is not None and s.holds_when_fits
                       and not s.reads_ahead for s in specs)
            or not gathered_hold_bytes(gguf_path)):
        return 0
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.preflight import find_split_shards

    from .table_pread import _table_sources

    where: dict[str, str] = {}
    names: dict[str, list] = {}
    sources: dict = {}
    held = 0
    for host in _table_hosts(model):
        spec = STREAMABLE_TABLES.get(getattr(host, "model_type", None))
        for tier, mod in streamable_tables_for(host):
            if (getattr(mod, "_kq_table_streamed", False)
                    or getattr(mod, "_kq_table_held", None) is not None
                    or getattr(mod, "weight", None) is None):
                continue
            if not where and spec is not None:
                pattern = re.compile(spec.name_pattern)
                shards = find_split_shards(gguf_path) or [gguf_path]
                scans = {s: scan_gguf(s, array_limit=0) for s in shards}
                for s, h in scans.items():
                    names[s] = [t.name for t in h.tensors]
                    where.update((n, s) for n in names[s]
                                 if pattern.fullmatch(n))
                sources = _table_sources(shards, spec.arch, None, scans)[0]
            shard = where.get(tier.gguf_name)
            if shard is None:
                continue
            skip = [n for n in names[shard] if n != tier.gguf_name]
            object.__setattr__(mod, "_kq_table_held", _HeldTable(
                gguf_path, shard, tier.gguf_name, skip, sources))
            held += resident_table_bytes(mod)
    return held


def _map_untracked(held: _HeldTable, old):
    """``held``'s table mapped again outside MLX's tracker, as the wire
    load of a table that streams for sure maps it, or None: the process
    is not under the wired cap (``capacity.cap_applies``), mlx-kquant
    cannot map it so, or the map differs from ``old``."""
    from gmlx.serve.capacity import cap_applies

    if not (cap_applies() and untracked_tables_supported()):
        return None
    import mlx_kquant as kq

    from gmlx.load.headerscan import scan_gguf

    try:
        skip = held.skip
        if skip is None:
            skip = [t.name for t in
                    scan_gguf(held.shard, array_limit=0).tensors
                    if t.name != held.name]
        new = kq.load_gguf(held.shard, True, skip,
                           untracked=[held.name])[0].get(held.name)
    except Exception:
        _log.warning("[tables] %s does not map outside MLX's tracker; it "
                     "stays tracked", held.name, exc_info=True)
        return None
    if new is None or new.shape != old.shape or new.dtype != old.dtype:
        return None
    return new


def _erase_resident(model, arr) -> None:
    """Take ``arr`` out of the residency set a wire on ``model`` left it
    in (``expert_streaming._install_gpu_residency``)."""
    from .installs import wrapper_chain

    for cur in wrapper_chain(model):
        arrays = getattr(cur, "_kq_resident_arrays", None)
        if not arrays or not any(a is arr for a in arrays):
            continue
        import mlx_kquant as kq

        kq.residency_erase(arr)
        kq.residency_commit()
        arrays[:] = [a for a in arrays if a is not arr]


class PreparedDrop:
    """What a drop of ``model``'s held tables maps and reads ahead, made
    before it by ``prepare_gathered_drop`` off the worker that steps the
    model: by ``id`` of each table, its map outside MLX's tracker
    (``maps``) and its read-ahead (``aheads``). The drop takes them;
    ``close`` lets go of the read-aheads it did not take."""

    def __init__(self):
        self.maps: dict = {}
        self.aheads: dict = {}

    def close(self) -> None:
        aheads, self.aheads = self.aheads, {}
        self.maps = {}
        for ra in aheads.values():
            try:
                ra.close()
            except Exception:
                _log.debug("[tables] a read-ahead made for a drop did not "
                           "close", exc_info=True)


def prepare_gathered_drop(model) -> PreparedDrop | None:
    """Map the tables ``hold_gathered_tables`` marked on ``model`` outside
    MLX's tracker, as ``drop_gathered_tables`` does, and make their
    read-aheads, on the calling thread: a reclaim's, while the model's
    worker steps on with the held map. The drop then only swaps them in,
    so a request on that worker waits for no map, no thread start and no
    lock the load beside it holds. Each map is evaluated here, so the
    worker gets no array of this thread's stream. None when there is
    none to make."""
    from gmlx.eval_guard import guard
    from .table_readahead import table_readahead_ahead

    out = PreparedDrop()
    try:
        for host in _table_hosts(model):
            for _, mod in streamable_tables_for(host):
                held = getattr(mod, "_kq_table_held", None)
                if held is None:
                    continue
                new = _map_untracked(held, mod["weight"])
                if new is None:
                    continue
                # An MLX stream belongs to its thread: unevaluated, the
                # map would reach the worker on this thread's stream, and
                # every gather there would raise.
                guard.eval(new, site="table-drop-map", owner="scratch")
                out.maps[id(mod)] = new
                ra = table_readahead_ahead(host, mod, held.path, new,
                                           held.sources or {})
                if ra is not None:
                    out.aheads[id(mod)] = ra
    except BaseException:
        out.close()
        raise
    if not out.maps:
        return None
    return out


class DropError(RuntimeError):
    """A drop that raised after some of its tables left memory: ``freed``
    of their bytes, read from the file from then on."""

    def __init__(self, freed: int):
        super().__init__(f"a table drop raised after {freed} bytes of its "
                         "tables left memory")
        self.freed = int(freed)


def drop_gathered_tables(model, alone: bool = True,
                         prepared: PreparedDrop | None = None) -> int:
    """Read the tables ``hold_gathered_tables`` marked on ``model`` from
    the file from now on, as a load that streams them reads them, and let
    go of the memory they held. In a process under the wired cap each
    maps again outside MLX's tracker, with its rows read ahead
    (``table_readahead``), and the held map is freed. Elsewhere, or when
    that map fails, the held map stays MLX-tracked, its bytes are
    credited as streamed, and the wired limit is pinned, as for any
    tracked table that streams. ``alone`` False leaves the read-ahead and
    the credit to the install that follows
    (``expert_streaming.install_expert_streaming``). ``prepared``: the
    maps and read-aheads ``prepare_gathered_drop`` made for it already,
    which it takes. Returns the bytes dropped. One that raises once a
    table's memory went raises ``DropError`` with those bytes."""
    freed = [0]
    try:
        return _drop_gathered(model, alone, prepared, freed)
    except Exception as exc:
        if freed[0]:
            raise DropError(freed[0]) from exc
        raise


def held_table_arrays(model, every: bool = False) -> list:
    """The arrays that hold the bytes of the tables ``model`` holds in
    memory: the maps of its per-layer tables (``drop_gathered_tables``)
    and its arrays of the file's bytes (``table_pread.drop_held_tables``).
    A drop that keeps them until its steps are done sets the moment their
    bytes leave memory. ``every``: the weight of each table, held or
    not."""
    out, seen = [], set()
    for host in [model] + _table_hosts(model):
        for _, mod in streamable_tables_for(host, include_in_ram=True):
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            if (not every
                    and getattr(mod, "_kq_table_held", None) is None
                    and not getattr(mod, "_kq_table_in_ram", False)):
                continue
            w = mod.get("weight") if isinstance(mod, dict) else None
            if isinstance(w, mx.array):
                out.append(w)
    return out


# Rows a model keeps between two forwards, which may still be a graph
# that reads its table: Qwen4's verify rows (``_kept_rows``), those of each
# verify built ahead (``_built_rows``), of which the caller takes one up in
# a later step, and the rows read ahead for its next step (``_rows_ahead``).
_ROW_KEEPERS = ("_kept_rows", "_built_rows", "_rows_ahead")


def _eval_kept_rows(host) -> None:
    """Evaluate the rows ``host``'s modules keep between forwards
    (``_ROW_KEEPERS``). A verify built ahead (GMLX_SPEC_VERIFY_PREBUILT)
    keeps its rows unevaluated: built before a drop, they read the held
    map and would keep it in memory until a later forward evaluated or
    replaced them."""
    rows = []
    for m in host.modules():
        for k in _ROW_KEEPERS:
            v = vars(m).get(k)
            for x in (v if isinstance(v, (tuple, list)) else (v,)):
                if isinstance(x, mx.array):
                    rows.append(x)
    if rows:
        mx.eval(rows)


def _drop_gathered(model, alone, prepared, freed) -> int:
    """``drop_gathered_tables``; adds to ``freed[0]`` the bytes of each
    table whose memory went."""
    dropped = tracked = 0
    path = sources = None
    untracked = False
    for host in _table_hosts(model):
        here = 0
        if any(getattr(mod, "_kq_table_held", None) is not None
               for _, mod in streamable_tables_for(host)):
            _eval_kept_rows(host)
        for _, mod in streamable_tables_for(host):
            held = getattr(mod, "_kq_table_held", None)
            if held is None:
                continue
            path, sources = held.path, held.sources
            old = mod["weight"]
            new = (None if prepared is None
                   else prepared.maps.pop(id(mod), None))
            if new is None:
                new = _map_untracked(held, old)
            if new is None:
                tracked += int(old.nbytes)
            else:
                _erase_resident(model, old)
                mod.weight = new
                mod._kq_table_untracked = True
                untracked = True
                freed[0] += int(old.nbytes)
            # Held until here: a drop that raises before leaves it so.
            object.__setattr__(mod, "_kq_table_held", None)
            here += int(old.nbytes)
            del old
        if here:
            install_table_streaming(host)
            dropped += here
    if not dropped:
        return 0
    if tracked and alone:
        _credit_tracked_drop(model, tracked)
    # No clear of MLX's cache: the held map is none of its buffers, and
    # between two prefill chunks a clear here would only free the chunk's
    # scratch, which the next chunk frees while the GPU runs.
    if untracked and alone:
        from .table_readahead import attach_table_readahead

        # No warm: the held map kept the table's pages in the page cache,
        # and a walk of them would only take the worker's time.
        attach_table_readahead(model, path, warm=False, sources=sources,
                               ready=None if prepared is None
                               else prepared.aheads, for_drop=True)
    return dropped


def table_row_record(model):
    """``(context, fill)`` of the row hash of the per-layer tables of
    ``model`` (``table_row_hashes``): the tokens of history before a
    token that its rows hash, and the id that fills a history the prompt
    is too short for. None when it has none: its rows, read from the
    file, go through no row cache."""
    for host in _table_hosts(model):
        hashes = getattr(host, "table_row_hashes", None)
        if not callable(hashes):
            continue
        try:
            hashers = list(hashes().values())
        except Exception:
            return None
        if hashers:
            return (max(int(h.context_len) for h in hashers),
                    int(hashers[0].eos_token_id))
    return None


def _replayed_rows(model, records) -> list:
    """(weak reference to the table module, int32 rows) of each table of
    ``model`` that streams with a read-ahead through a row cache: the rows
    a decode of ``records`` reads from it, each once, in the order of its
    newest read, and no more than the cache keeps, the newest."""
    import weakref

    import numpy as np

    out = []
    for host in _table_hosts(model):
        hashes = getattr(host, "table_row_hashes", None)
        if not callable(hashes):
            continue
        hashers = hashes()
        for tier, mod in streamable_tables_for(host):
            ra = getattr(mod, "_kq_table_readahead", None)
            hasher = hashers.get(tier.param_path)
            if (ra is None or hasher is None
                    or not getattr(mod, "_kq_table_streamed", False)):
                continue
            slots = _row_cache_slots(mod, ra.row_bytes)
            if not slots:
                continue
            rows = np.concatenate([
                hasher(np.asarray(r, dtype=np.int64)[None])[0].reshape(-1)
                for r in records])
            rows = rows[(rows >= 0) & (rows < ra.rows)]
            _, last = np.unique(rows[::-1], return_index=True)
            rows = rows[np.sort(rows.size - 1 - last)][-slots:]
            out.append((weakref.ref(mod), rows.astype(np.int32)))
    return out


def replay_table_rows(model, records):
    """The reads of the rows a decode of ``records`` reads from each table
    of ``model`` that streams with a read-ahead, through the reads of
    ``_file_rows``, so mlx-kquant's row cache holds them as it would had
    the decode read the table from the file. ``records``: token id
    arrays, each the history its first row hashes, then the tokens its
    steps read (``table_hold.row_record``). Oldest first, so a row read
    again later keeps its slot, as in the decode. A generator that yields
    after it hashes the records and after each read of at most
    ``_FILE_ROWS_MAX`` rows; it holds the model and the tables only
    weakly. It stops at a row read that failed, and counts as reported
    only the failures of its own reads: a decode's next read reports the
    others (``_file_rows``)."""
    import weakref

    ref = weakref.ref(model)

    def run():
        # The hash runs at the first read, on the idle worker, not in
        # the drop between two steps of a request.
        model = ref()
        if model is None:
            return
        tables = _replayed_rows(model, records)
        del model
        yield
        yield from _replay(tables)

    return run()


def _replay(tables):
    global _FILE_ROWS_FAILED
    import mlx_kquant as kq

    step = _file_rows_max(kq)
    for ref, rows in tables if step else ():
        for i in range(0, rows.size, step):
            mod = ref()
            ra = None if mod is None else _open_readahead(mod)
            if ra is None or kq.file_rows_failures() != _FILE_ROWS_FAILED:
                # A decode's failed reads stay for its next read to report.
                return
            got = _read_rows(mod, ra, mx.array(rows[i:i + step]), kq)
            del mod, ra
            mx.eval(got)
            n = kq.file_rows_failures()
            if n != _FILE_ROWS_FAILED:
                # A failed row comes back as zeros: as many of the new
                # failures are this read's own.
                own = int(mx.sum(mx.all(got == 0, axis=-1)).item())
                _FILE_ROWS_FAILED += min(own, n - _FILE_ROWS_FAILED)
                _log.debug("[tables] %d rows of the held rows' reads "
                           "failed; the reads stop", own)
                return
            del got
            yield


def _credit_tracked_drop(model, nbytes: int) -> None:
    """Credit ``nbytes`` of tables that stream from an MLX-tracked map
    as the install of such a table does
    (``expert_streaming.install_expert_streaming``): the pager reclaims
    their pages, so the memory accounting reads them as room. The drop
    runs while another model may build: its build credit stays."""
    from mlx.utils import tree_flatten

    from gmlx.gen.prefill_decay import (credit_streamed, end_build_credit,
                                        untracked_weight_bytes_for)

    key = getattr(model, "_kq_weights_key", None)
    total = sum(a.nbytes for _, a in tree_flatten(model.parameters()))
    tracked_total = max(0.0, total - untracked_table_bytes(model)
                        - untracked_weight_bytes_for(key))
    credit_streamed(key, nbytes, tracked_total, "table", window=False)
    end_build_credit(key, window=False)


def table_streaming_active(model) -> bool:
    return any(getattr(m, "_kq_table_streamed", False)
               for _, m in streamable_tables_for(model))


def streamed_table_array_ids(model) -> set[int]:
    """``id()``s of the arrays belonging to tables actually streamed on
    ``model`` - the exclusion set for the explicit Metal residency install
    (a residency insert would wire the buffer as surely as a GPU op)."""
    out: set[int] = set()
    for _, mod in streamable_tables_for(model):
        if not getattr(mod, "_kq_table_streamed", False):
            continue
        for attr in ("weight", "scales"):
            a = getattr(mod, attr, None)
            if a is not None:
                out.add(id(a))
    return out


def warm_touch_exclusions(model, total_bytes: int, budget: int | None,
                          paths: list[str] | None = None) -> set[int]:
    """``id()``s of arrays the load-time GPU warm touch must skip: the
    declared tables, whenever the selection ladder will stream them, the
    expert stacks under a stream flag latch, and every array of a load
    its install wires in chunks (``guard_resident_wire``). The warm touch
    runs before ``install_expert_streaming``, so this re-runs the same
    ladder test; without it, a fits-in-RAM load under
    ``GMLX_STREAM_PLE=1`` or a stream flag would GPU-touch the table and
    the experts and wire them before streaming ever installs. ``paths``
    are the load's GGUF files, for the latches set per path."""
    if any(resident_wire_guarded(p) for p in paths or ()):
        from mlx.utils import tree_flatten

        return {id(a) for _, a in tree_flatten(model.parameters())}
    out: set[int] = set()
    latched = any(tables_for_memory(p) for p in paths or ())
    hold = any(table_hold_allowed(p) for p in paths or ())
    if table_stream_selected(model, total_bytes, budget, force_stream=latched,
                             hold=hold):
        for _, mod in streamable_tables_for(model):
            for attr in ("weight", "scales"):
                a = getattr(mod, attr, None)
                if a is not None:
                    out.add(id(a))
    modules = getattr(model, "modules", None)
    if _is_forced() and callable(modules):
        from mlx.utils import tree_flatten

        from gmlx.load.modules import switch_layer_types

        _, glu_types = switch_layer_types()
        for mod in modules():
            if isinstance(mod, glu_types):
                out.update(id(a) for _, a in tree_flatten(mod.parameters()))
    return out
