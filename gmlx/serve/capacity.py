"""Boot capacity derivation: one accounting for what fits (U4).

At model build time the serve path derives a capacity table from the
same admit-side cost model requests are priced with (kv_layer_costs
windows and MLA latents included, the prefill score transient, the
admission reserve) against the working budget WS x (1 - M):

- max context at width 1, max width at representative depths, and the
  depth-width frontier across widths;
- the two non-byte ceilings: max_buffer_length (a single cache tensor
  or transient larger than it can never allocate, regardless of free
  bytes) and the Metal resource (buffer-count) limit, surfaced with
  the byte numbers;
- a boot refusal with the numbers for a configuration that cannot fit
  at width 1, instead of the box's biggest allocation aborting the
  process. GMLX_OVERCOMMIT=1 disables the refusal and the derived
  ceilings, keeps the trace, and logs that it is armed (the over-RAM
  decode program runs there deliberately).

The table is the shared base the split accountings derive from: the
residency weight budget and the cache auto-policy read working-set
bytes from here, memfit's share bars live here, decode concurrency is
min(GMLX_DECODE_BATCH, frontier width) and the queue cap follows it,
and /v1/metrics surfaces the table. Model load and swap take the same
headroom check a request takes (residency's build gate): a load that
does not fit refuses with numbers.

The derivation is header-based (headerscan + config synthesis via
tool_preflight), so it prices GGUF-served models; an HF fall-through
load logs that no table is available and keeps stock behavior.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
import weakref
from collections import deque
from typing import Callable, NoReturn, TypeAlias
from types import SimpleNamespace

_log = logging.getLogger(__name__)

GB = 1e9

# memfit's share bars, moved here so the user-facing accounting and the
# boot accounting read one source (values preserved).
TIGHT_SHARE = 0.65   # above this share of RAM, KV headroom gets scarce
OVER_SHARE = 0.85    # above this, the GPU path can't hold weights+cache

_WIDTHS = (1, 2, 4, 8, 16, 32)
_DEPTHS = (4096, 16384, 65536)
_FRONTIER_MIN_CTX = 4096

_TABLE: dict | None = None
# GGUF path -> per-layer KV cost entries of the boot table, kept out of
# the table /v1/metrics dumps; stamped on the model at build.
_BOOT_KV_COSTS: dict = {}
# id(model) -> weak ref to a model warned about as unstamped.
_UNSTAMPED_WARNED: dict = {}


def overcommit() -> bool:
    return os.environ.get("GMLX_OVERCOMMIT", "0") == "1"


RAISED_OUTSIDE_MIN_BYTES = 32e9


def wired_limit_mb() -> int:
    """macOS ``iogpu.wired_limit_mb`` sysctl (0 at default or off Darwin)."""
    import ctypes
    import sys

    if sys.platform != "darwin":
        return 0
    try:
        libc = ctypes.CDLL(None)
        val = ctypes.c_uint64(0)
        size = ctypes.c_size_t(ctypes.sizeof(val))
        rc = libc.sysctlbyname(
            b"iogpu.wired_limit_mb",
            ctypes.byref(val),
            ctypes.byref(size),
            None,
            0,
        )
        if rc != 0:
            return 0
        if size.value == 4:
            return int(ctypes.c_uint32.from_buffer(val).value)
        return int(val.value)
    except Exception:
        return 0


def _explicit_margin() -> float | None:
    if "GMLX_GOV_MARGIN" not in os.environ:
        return None
    raw = os.environ.get("GMLX_GOV_MARGIN", "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return 0.05


def tight_raised_limit(ws: float | None = None, mem: float | None = None,
                       wired_mb: int | None = None, *,
                       hypothetical: bool = False) -> bool:
    """Whether a raised GPU wired limit leaves under 32 GB of RAM outside it.

    At the macOS default (``iogpu.wired_limit_mb == 0``), or when a raised
    limit leaves at least 32 GB of RAM outside it, the ceiling is the limit
    itself with no extra percentage held back. Callers pricing an arbitrary
    box (``stream.plan.ceiling_for``) pass ``hypothetical=True`` so a ``ws``
    above Apple's default ratio counts as raised.
    """
    from gmlx.device import metal_value

    if mem is None:
        try:
            mem = float(metal_value("memory_size"))
        except Exception:
            mem = None
    if hypothetical:
        if ws is None or mem is None or mem <= 0:
            return False
        if ws <= working_set_for_ram(mem) * 1.01:
            return False
        return (mem - ws) < RAISED_OUTSIDE_MIN_BYTES
    if wired_mb is None:
        wired_mb = wired_limit_mb()
    if wired_mb <= 0:
        return False
    if mem is None or mem <= 0:
        return True
    limit_bytes = float(wired_mb) * (1 << 20)
    if ws is not None:
        limit_bytes = max(limit_bytes, float(ws))
    return (mem - limit_bytes) < RAISED_OUTSIDE_MIN_BYTES


def margin(ws: float | None = None, mem: float | None = None,
           wired_mb: int | None = None, *,
           hypothetical: bool = False) -> float:
    """Margin fraction taken off the GPU working set.

    Explicit ``GMLX_GOV_MARGIN`` always wins. Otherwise returns 0.0 at the
    default macOS limit or when a raised limit leaves at least 32 GB of RAM
    outside, and 0.05 when a raised limit leaves less than 32 GB outside.
    """
    explicit = _explicit_margin()
    if explicit is not None:
        return explicit
    return 0.05 if tight_raised_limit(
        ws, mem, wired_mb, hypothetical=hypothetical) else 0.0


def working_set_bytes() -> float | None:
    from gmlx.device import metal_value

    try:
        ws = float(metal_value("max_recommended_working_set_size"))
    except Exception:
        return None
    return ws if ws > 0 else None


def reserve_bytes(mem_size: float) -> float:
    """Bytes left to the kernel and every other process on the box
    (GMLX_GOV_RESERVE_GB, default max(2 GB, 10% of RAM))."""
    default = max(2e9, 0.10 * mem_size)
    try:
        return float(os.environ.get("GMLX_GOV_RESERVE_GB",
                                    str(default / 1e9))) * 1e9
    except ValueError:
        return default


def ceiling_bytes(ws: float, m: float | None = None,
                  outside: float = 0.0) -> float:
    """The one ceiling on tracked bytes: Metal's recommended working
    set less the margin (0 at default macOS limit or with >= 32 GB outside
    a raised limit, 5% when a raised limit leaves less than 32 GB outside,
    or ``GMLX_GOV_MARGIN`` when set), never closer to physical RAM than
    the reserve plus ``outside``, the memory wired outside this process."""
    from gmlx.device import metal_value

    try:
        mem = float(metal_value("memory_size"))
    except Exception:
        mem = None
    eff_m = margin(ws, mem, wired_mb=wired_limit_mb()) if m is None else m
    cap = ws * (1.0 - eff_m)
    if mem is None:
        return cap
    return min(cap, mem - reserve_bytes(mem) - outside)


# The kernel's wired bytes before this process wired any of its own, read
# once per process (note_outside_wired); None until then.
_OUTSIDE_WIRED: float | None = None


def note_outside_wired() -> float:
    """Read the memory wired outside this process, once: the kernel's
    wired page count, taken by ``decide_cap`` in a process it puts under
    the wired cap, before its first load wires anything (MLX wires
    nothing until a wired limit is set). Later calls return the first
    reading. 0 when the counters cannot be read."""
    global _OUTSIDE_WIRED
    if _OUTSIDE_WIRED is None:
        from . import kernel_vm

        snap = kernel_vm.snapshot()
        _OUTSIDE_WIRED = float(snap["wired"]) if snap else 0.0
    return _OUTSIDE_WIRED


def outside_wired_bytes() -> float:
    """The reading ``note_outside_wired`` took, 0 before it ran."""
    return _OUTSIDE_WIRED or 0.0


# The memory wired outside this process as the governor's tick last priced
# it live, the kernel wired count of the last reading, the most this
# process held wired since that count, and the readings of the counts
# within the window (note_live_outside_wired); None and empty until the
# first read. No lock: every caller and the governor tick run on the
# generation thread.
_OUTSIDE_LIVE: float | None = None
_WIRED_SEEN: float | None = None
_OWN_PEAK: float | None = None
# (_now(), reading) of each new count, oldest first.
_LIVE_READS: deque = deque()
# How long a rise in the live reading holds before the cap prices it:
# longer than the driver takes to release a buffer the process freed.
_LIVE_WINDOW_S = 1.0
_now = time.monotonic


def note_live_outside_wired(wired: float, own: float) -> None:
    """Book the memory wired outside this process, read live: the kernel's
    wired bytes ``wired`` less what the process holds wired
    (``prefill_decay.own_wired_bytes``, passed as ``own``). The governor's
    tick calls it in a process under the wired cap, with one
    host_statistics64 read and no device sync. To a process outside the
    platform, that call returns a fresh count about once a second and a
    cached reply in between, so a count equal to the last one is a stale
    read: it adds no reading and keeps the most the process held. A new
    count is read against the most the process held since the last one,
    at the ticks and just before each clear of MLX's cache
    (``note_own_before_clear``), so its own frees never read as memory
    wired outside it.

    The driver also releases a buffer the process freed a few hundred ms
    after the process stops counting it, and a new count that lands
    before the driver has finished holds that buffer as if it were wired
    outside. The reading priced is the least of the readings in force
    over the last ``_LIVE_WINDOW_S`` (W): a fall prices at once, and a
    rise, such a release among them, prices once the reading has held
    for W. A rise counts as held when no lower reading is left in the
    window, so a count read W after the last lower one prices as it is.

    Two limits follow, each bounded. A low reading prices until W after
    the next new count, up to D + W after it was read, where D is the gap
    to that count: about a second between dense ticks, 1.5 to 2.5 s in a
    deep prefill and longer on an idle server. The cap stays bounded by
    max(startup, live) through it (``priced_outside_wired_bytes``). And
    when the process frees what it held and the driver releases it
    before the next new count, that count reads short of the memory
    wired outside by up to the free. The window holds that under-read W
    longer than the count alone would, with the startup reading as its
    floor."""
    global _OUTSIDE_LIVE, _WIRED_SEEN, _OWN_PEAK
    now = _now()
    peak = own if _OWN_PEAK is None else max(_OWN_PEAK, own)
    if wired == _WIRED_SEEN:
        _OWN_PEAK = peak
    else:
        _WIRED_SEEN = wired
        _OWN_PEAK = own
        _LIVE_READS.append((now, max(0.0, float(wired) - float(peak))))
    # Keep the newest reading at least the window old, and each later one.
    while (len(_LIVE_READS) > 1
           and _LIVE_READS[1][0] <= now - _LIVE_WINDOW_S):
        _LIVE_READS.popleft()
    if _LIVE_READS:
        _OUTSIDE_LIVE = min(v for _, v in _LIVE_READS)


def note_own_held(own: float) -> None:
    """Raise the most this process held since the last kernel count to
    ``own``, read off the governor's tick."""
    global _OWN_PEAK
    _OWN_PEAK = own if _OWN_PEAK is None else max(_OWN_PEAK, own)


def note_own_before_clear() -> None:
    """Book what this process holds just before the generation thread
    clears MLX's cache: the most it held through the chunk or step,
    whose transients sit in the cache until the clear. The tick after
    the clear reads a count from the driver's release lag, or one cached
    from mid-chunk, and prices it against at least that
    (``note_live_outside_wired``). Nothing outside the wired cap."""
    if not cap_applies():
        return
    from gmlx.gen.prefill_decay import own_wired_bytes

    own = own_wired_bytes()
    if own is not None:
        note_own_held(own)


def priced_outside_wired_bytes() -> float:
    """The memory wired outside this process that the wired cap is priced
    from: the startup reading (``note_outside_wired``), or the governor's
    live one (``note_live_outside_wired``) while it is higher. A rise
    outside lowers the cap; a fall lifts it back no further than the
    startup figure."""
    start = outside_wired_bytes()
    live = _OUTSIDE_LIVE
    return start if live is None else max(start, live)


# Whether this process plans and limits under the wired cap, decided once
# before its first load (decide_cap); None until then.
_CAP: bool | None = None


def decide_cap(loads, env=None, announce: bool = False) -> bool:
    """Decide once, before the process loads anything, whether it plans
    and limits under the wired cap for its whole life: when the load of
    any of ``loads``, (path, stream placement) pairs, is predicted to map
    a streamable table outside MLX's tracker
    (``table_stream.predicts_untracked``). A load may carry its own env
    window as a third item, else ``env`` prices it. Serve passes its
    configured models at start; a command passes its one model. The cap
    then goes in at once (``stream.wired_limit.install_wired_cap``),
    after the memory wired outside the process is read. Later calls keep
    the first decision, so a model it did not predict maps its table
    tracked."""
    global _CAP
    if _CAP is None:
        from gmlx.stream.table_stream import predicts_untracked

        _CAP = any(predicts_untracked(load[0], load[1],
                                      load[2] if len(load) > 2 else env)
                   for load in loads)
        if _CAP:
            from gmlx.stream.wired_limit import install_wired_cap

            note_outside_wired()
            install_wired_cap(announce=announce)
    return _CAP


def cap_applies() -> bool:
    """Whether this process plans and limits under the wired cap
    (``decide_cap``). Every other process plans under ``ceiling_bytes``
    and keeps MLX's own memory limit."""
    return bool(_CAP)


def wired_cap_bytes(ws: float | None = None,
                    m: float | None = None) -> float | None:
    """The ceiling this process plans under. In a process under the wired
    cap ``decide_cap`` decided (``cap_applies``), the cap: the lower of
    the working set less the margin and the RAM less the reserve and the
    memory wired outside the process (``ceiling_bytes``), read before its
    first load and live on the governor's tick, whichever is higher
    (``priced_outside_wired_bytes``), so the cap never rises past its
    startup figure. The governor plans under it, and
    ``stream.wired_limit.install_wired_cap`` clamps ``mx.set_wired_limit``
    to it and sets the MLX memory limit to it, so the buffer cache yields
    there instead of taking a fixed share. The memory limit is set once,
    at the startup figure: while memory wired outside holds the cap below
    it, the buffer cache can fill past the cap until a governor tick reads
    yellow and its throttle sets the limit from the live cap. In any
    other process, ``ceiling_bytes``. None when the device cannot be
    read."""
    if ws is None:
        ws = working_set_bytes()
    if ws is None:
        return None
    if not cap_applies():
        return ceiling_bytes(ws, m)
    return max(0.0, ceiling_bytes(ws, m, priced_outside_wired_bytes()))


def working_budget_bytes() -> float | None:
    """The serve working budget: ``wired_cap_bytes``."""
    return wired_cap_bytes()


def working_set_for_ram(ram: float) -> float:
    """Metal's recommended working set on a Mac with ``ram`` bytes of RAM,
    as the planner assumes it without Metal: 2/3 of the RAM, and 3/4 from
    64 GB."""
    return ram * (3 / 4 if ram >= 64 << 30 else 2 / 3)


def ram_budget_bytes(ram: float) -> float:
    """The working budget of a Mac with ``ram`` bytes of RAM: its working
    set less the margin, and never closer to the RAM than the reserve."""
    ws = working_set_for_ram(ram)
    return min(ws * (1.0 - margin(ws, ram, wired_mb=0)),
               ram - reserve_bytes(ram))


def classify_weight_share(size_bytes: int, ram_bytes: int) -> str:
    """memfit's fit classes, derived here: fits / tight / over
    (boundaries inclusive on the safe side, matching memfit)."""
    share = size_bytes / ram_bytes if ram_bytes else 0.0
    if share <= TIGHT_SHARE:
        return "fits"
    if share <= OVER_SHARE:
        return "tight"
    return "over"


def get_table() -> dict | None:
    return _TABLE


def frontier_width(min_ctx: int = _FRONTIER_MIN_CTX) -> int | None:
    """Widest decode batch whose max context still reaches ``min_ctx``,
    from the installed table; None without one (or with overcommit
    armed, which disables derived ceilings)."""
    t = _TABLE
    if t is None or overcommit():
        return None
    best = None
    for w in _WIDTHS:
        if t["max_ctx"].get(w, 0) >= min_ctx:
            best = w
    return best


def _transient_bytes(heads: int | None, depth: int, *, decl=None,
                     kv_fp16: bool = False, rows: int = 1,
                     cap: float | None = None,
                     nax: bool | None = None,
                     scale_dense_rows: bool = False,
                     hold_at_cap: bool = True) -> float:
    """The prefill score transient at ``depth`` for ``rows`` prompts that
    prefill together: the declared fused price when the model type has
    one that applies (``decl``, ``kv_fp16``), else the capped dense price
    from ``prefill_decay._transient_price``. Only cluster placement passes
    ``scale_dense_rows=True`` so single-Mac boot tables keep full decode
    width. ``hold_at_cap`` keeps the price at the cap once reached so
    binary searches stay monotonic; callers comparing against runtime
    pass ``hold_at_cap=False``. Optional ``cap`` and ``nax`` override this
    Mac's body cap and NAX check when pricing a peer node."""
    from gmlx.commands.tool_preflight import _SCORE_CHUNK
    from gmlx.gen.prefill_decay import (_transient_price,
                                        declared_transient_bytes)

    if not heads:
        return 0.0
    kw: dict = {"hold_at_cap": hold_at_cap}
    if nax is not None:
        kw["nax"] = nax
    declared = declared_transient_bytes(
        decl, heads, kv_fp16, depth, rows, cap, _SCORE_CHUNK, **kw)
    if declared is not None:
        return declared
    if depth <= 0:
        return 0.0
    factor = max(1, int(rows)) if scale_dense_rows else 1
    return (_transient_price(None, int(depth), int(heads), _SCORE_CHUNK,
                             cap=cap, hold_at_cap=hold_at_cap) * factor)


def _kvarn_boot_pricing(geometry, e, raw, cfg, mtp):
    """kvarn arm of _boot_pricing: record cost on the growing KV entries
    the carve-out takes plus each one's fixed fp16 rows, priced as
    admission prices them. Batched MTP keeps its records when the
    installed mlx-kquant takes per-row ends (0.4.9 or later); on an older
    build the batched rows run fp16, so the per-entry price stays fp16
    and the B=1 stack's rows and one slab per taken entry ride on top.
    None (fp16) when the ops are absent, the widths are malformed, or the
    header shape is one kvarn declines (MLA, head_dim outside
    128/256/512)."""
    from types import SimpleNamespace

    try:
        from gmlx.cache.kv_cache import should_quantize_kv_layer
        from gmlx.cache.kv_policy import (FP16_BPE, kvarn_bytes_per_element,
                                          kvarn_fixed_tokens,
                                          kvarn_step_tokens)
        from gmlx.cache.kvarn_cache import (KVARN_BITS, KVARN_DEFAULT_TAIL,
                                            kvarn_unsupported, kvarn_widths)
        from gmlx.cache.kvarn_sdpa import kvarn_row_ends_ok

        text = (cfg or {}).get("text_config") or cfg or {}
        shim = SimpleNamespace(args=SimpleNamespace(**text))
        if kvarn_unsupported(shim):
            return None
        k, v = kvarn_widths(int(float(raw)) if raw else None)
        tail = int(e.get("KV_TAIL_TOKENS") or KVARN_DEFAULT_TAIL)
        mtp = mtp and not kvarn_row_ends_ok()
    except Exception:
        return None
    if k not in KVARN_BITS or v not in KVARN_BITS or tail < 0:
        return None
    record = kvarn_bytes_per_element(k, v)
    rows = kvarn_fixed_tokens(tail)
    step = kvarn_step_tokens()
    n = len(geometry)
    bpe, regions, steps = [], [], []
    for i, g in enumerate(geometry):
        if not (g.attn and g.window is None and should_quantize_kv_layer(i, n)):
            bpe.append(FP16_BPE)
            regions.append(())
            steps.append(0)
        elif mtp:
            bpe.append(FP16_BPE)
            regions.append(((step, record), (rows, FP16_BPE)))
            steps.append(0)
        else:
            bpe.append(record)
            regions.append(((rows, FP16_BPE),))
            steps.append(step)
    return bpe, regions, steps


def _boot_pricing(geometry, env, model_id, cfg=None):
    """``(bpe, regions, steps)`` vectors for the boot table, one entry per
    geometry entry, under the model's env window: the batched-mode
    carve-out request admission prices with (growing KV entries pack
    except the last of a deep stack; windows and state stay fp16). All
    None means uniform fp16: kv quantization off or declined (MTP
    batched, max_kv_size, an attention that cannot read a packed cache,
    malformed values, a shape kvarn cannot take)."""
    e = {**os.environ, **(env or {})}
    if e.get("MAX_KV_SIZE"):
        return None, None, None
    raw = e.get("KV_BITS")
    mtp = e.get("MLX_VLM_GGUF_SPECULATIVE") == "1"
    scheme = (e.get("KV_QUANT_SCHEME") or "").strip().lower()
    if scheme in ("", "auto"):
        scheme = _auto_boot_scheme(geometry, e, raw, cfg, mtp, model_id)
    if scheme == "kvarn":
        return _kvarn_boot_pricing(geometry, e, raw, cfg, mtp) or (None,) * 3
    if mtp or not raw or _header_attention_decline(cfg):
        return None, None, None
    return _affine_bpe_vector(geometry, e, raw), None, None


# The header twin of kv_policy.attention_kv_decline, which needs the built
# attention modules: gpt-oss and flint attention have sinks, and an MLA
# attention reads its latent cache directly unless its module reads a
# packed one.
_SINKS_MODEL_TYPES = ("gpt_oss", "flint")
_MLA_READS_PACKED = ("glm5_next",)


def _header_attention_decline(cfg) -> bool:
    text = (cfg or {}).get("text_config") or cfg or {}
    mt = text.get("model_type")
    if mt in _SINKS_MODEL_TYPES:
        return True
    return bool(text.get("kv_lora_rank")) and mt not in _MLA_READS_PACKED


def _auto_boot_scheme(geometry, e, raw, cfg, mtp, model_id):
    """What auto picks from the header alone, as the load will. Checks
    that need the built model (a spec target that reads K/V back) are
    left to the load; its policy prices admission from then on."""
    if not raw:
        return "uniform"
    from types import SimpleNamespace

    from gmlx.cache.kv_policy import auto_kv_scheme
    from gmlx.cache.kvarn_cache import kvarn_unsupported

    kinds = set()
    for g in geometry:
        if g.attn:
            kinds.add("kv" if g.window is None else "window")
        if not g.attn or g.state:
            kinds.add("state")
    try:
        text = (cfg or {}).get("text_config") or cfg or {}
        shim = SimpleNamespace(args=SimpleNamespace(**text))

        def _int(name):
            v = (e.get(name) or "").strip()
            return int(v) if v else None

        scheme, _ = auto_kv_scheme(
            None, kv_bits=float(raw), kinds=kinds, mtp=mtp,
            kv_group_size=_int("KV_GROUP_SIZE"),
            quantized_kv_start=_int("QUANTIZED_KV_START"),
            kv_tail_tokens=_int("KV_TAIL_TOKENS"),
            kvarn_reason=kvarn_unsupported(shim) or "")
    except Exception:
        return "uniform"
    return scheme


def _affine_bpe_vector(geometry, e, raw):
    try:
        fb = float(raw)
        group = int(e.get("KV_GROUP_SIZE") or 64)
        from gmlx.cache.kv_cache import should_quantize_kv_layer
        from gmlx.cache.kv_policy import (FP16_BPE, VALID_BITS, VALID_GROUPS,
                                          packed_bytes_per_element)
    except Exception:
        return None
    if fb != int(fb) or int(fb) not in VALID_BITS or group not in VALID_GROUPS:
        return None
    packed = packed_bytes_per_element(int(fb), group)
    n = len(geometry)
    return [packed if g.attn and g.window is None
            and should_quantize_kv_layer(i, n) else FP16_BPE
            for i, g in enumerate(geometry)]


def derive_table(gguf_path: str, weight_bytes: float | None = None,
                 env: dict | None = None, kv_costs=None) -> dict | None:
    """The capacity table for serving ``gguf_path`` on this box, or None
    when the header or the device cannot be read (callers keep stock
    behavior then). ``env`` is the model's residency env window; its kv
    params reprice the quantized layers. ``kv_costs`` replaces the
    header's KV cost entries: a split model's coordinator holds the KV of
    its own layers alone."""
    from gmlx.device import metal_info

    from .mem_preflight import prompt_kv_bytes, span_tokens
    from .memory import admit_reserve_bytes
    from gmlx.commands.tool_preflight import _shards

    try:
        shards = _shards(gguf_path)
        weights = (float(weight_bytes) if weight_bytes else
                   float(sum(os.path.getsize(p) for p in shards)))
        priced = boot_costs(gguf_path, env)
        ws = working_set_bytes()
        if not (priced and ws):
            return None
        cfg, costs, heads, kv_fp16 = priced
        if kv_costs is not None:
            costs = [(w, float(bpt)) for w, bpt in kv_costs]
        from gmlx.gen.prefill_decay import transient_declaration

        decl = transient_declaration(cfg)
        info = metal_info() or {}
        max_buffer = float(info.get("max_buffer_length", 0) or 0)
        resource_limit = int(info.get("resource_limit", 0) or 0)
    except Exception:
        _log.debug("capacity derivation skipped", exc_info=True)
        return None

    budget = wired_cap_bytes(ws) or 0.0
    reserve = admit_reserve_bytes(ws)

    def fits(w: int, d: int) -> bool:
        kv = prompt_kv_bytes(costs, d)
        tr = _transient_bytes(heads, d, decl=decl, kv_fp16=kv_fp16, rows=w)
        if weights + w * kv + tr + reserve > budget:
            return False
        if max_buffer > 0:
            if tr > max_buffer:
                return False
            for window, bpt in costs:
                span = span_tokens(window, d)
                if w * bpt * span > max_buffer:
                    return False
        return True

    def max_ctx(w: int) -> int:
        lo, hi = 0, 1 << 22
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(w, mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    ctx_by_width = {w: max_ctx(w) for w in _WIDTHS}
    width_at_depth = {}
    for d in _DEPTHS:
        best = 0
        for w in _WIDTHS:
            if ctx_by_width[w] >= d:
                best = w
        width_at_depth[d] = best

    trained = cfg.get("max_position_embeddings")
    return {
        "path": gguf_path,
        "weight_bytes": int(weights),
        "working_set_bytes": int(ws),
        "margin": margin(),
        "budget_bytes": int(budget),
        "reserve_bytes": int(reserve),
        "max_buffer_length": int(max_buffer),
        "resource_limit": resource_limit,
        "trained_ctx": trained if isinstance(trained, int) else None,
        "max_ctx": ctx_by_width,
        "max_width_at_depth": width_at_depth,
        "kv_costs": [(w, float(bpt)) for w, bpt in costs],
        "overcommit": overcommit(),
    }


def boot_costs(gguf_path: str | None, env: dict | None = None, *,
               scans=None):
    """``(config, kv_layer_costs, attention heads, kv_fp16)`` priced from
    the GGUF header under the model's env window, or None when the header
    cannot be read. ``kv_fp16`` is true when no layer's KV is quantized
    under that window. The one cost model the boot table, the streaming
    KV room, the seeded admission rates and the streaming planner share.
    ``scans`` supplies the header scans (a remote header) in place of the
    path."""
    from .mem_preflight import (_get, _lm_config, config_geometry,
                                kv_layer_costs)
    from gmlx.commands.tool_preflight import (_shards, _synth_config,
                                              synth_config_from_scans)

    try:
        if scans is not None:
            cfg = synth_config_from_scans(scans)
            gguf_path = gguf_path or scans[0].path
        elif gguf_path is not None:
            cfg = _synth_config(_shards(gguf_path)[0])
        else:
            return None
        model = SimpleNamespace(config=cfg)
        geometry = config_geometry(_lm_config(model)) if cfg else None
        costs = None
        kv_fp16 = True
        if geometry:
            bpe, regions, steps = _boot_pricing(geometry, env, gguf_path, cfg)
            kv_fp16 = bpe is None and regions is None and steps is None
            costs = kv_layer_costs(
                model, per_layer_bpe=bpe, per_layer_regions=regions,
                per_layer_steps=steps, geometry=geometry)
    except Exception:
        return None
    if not (cfg and costs):
        return None
    heads = _get(_lm_config(model), "num_attention_heads")
    if isinstance(heads, (list, tuple)):
        heads = max(
            (int(h) for h in heads
             if isinstance(h, int) and not isinstance(h, bool) and h > 0),
            default=None,
        )
    else:
        heads = (heads if isinstance(heads, int) and not isinstance(heads, bool)
                 and heads > 0 else None)
    return cfg, costs, heads, kv_fp16


def boot_kv_costs(gguf_path: str) -> list:
    """The per-layer KV cost entries the boot table priced for a path."""
    return list(_BOOT_KV_COSTS.get(gguf_path) or [])


def boot_kv_rates(model) -> dict:
    """Admission rates for a model with no measured batch yet, one
    synthetic kind per KV window, from the costs residency stamped on
    the model at build (``_kq_boot_kv_costs``). Empty when unstamped;
    live measurements replace them at the first ``update_kv_rates``."""
    if model is None:
        return {}
    from gmlx.stream.installs import wrapper_chain

    costs = None
    for cur in wrapper_chain(model):
        costs = getattr(cur, "_kq_boot_kv_costs", None)
        if costs:
            break
    if not costs:
        key = id(model)
        seen = _UNSTAMPED_WARNED.get(key)
        if seen is None or seen() is not model:
            try:
                _UNSTAMPED_WARNED[key] = weakref.ref(
                    model, lambda _, key=key: _UNSTAMPED_WARNED.pop(key, None))
            except TypeError:
                _UNSTAMPED_WARNED[key] = lambda: model   # a stand-in model
            _log.warning("[capacity] no boot KV costs stamped on %s; "
                         "admission projects only after the first batch",
                         type(model).__name__)
        return {}
    out: dict = {}
    for window, bpt in costs:
        k = out.setdefault(f"_boot:{window}", {"rate": 0.0, "window": window})
        k["rate"] += float(bpt)
    return out


def _log_table(t: dict) -> None:
    ctx = ", ".join(f"w{w}={t['max_ctx'][w]}" for w in _WIDTHS)
    _log.info(
        "[capacity] weights %.1f GB, budget %.1f GB (WS %.1f GB, margin "
        "%.2f), reserve %.1f GB, max single buffer %.1f GB, resource "
        "limit %d; max context by width: %s; trained %s",
        t["weight_bytes"] / GB, t["budget_bytes"] / GB,
        t["working_set_bytes"] / GB, t["margin"], t["reserve_bytes"] / GB,
        t["max_buffer_length"] / GB, t["resource_limit"], ctx,
        t["trained_ctx"])


def streamed_expert_bytes(gguf_path: str) -> int:
    """A-priori bytes of the routed-expert stacks (the tensors
    ``stream: experts`` serves from disk instead of wiring), summed from
    the GGUF header's tensor records without touching data. 0 when the
    header cannot be read; the caller then gates on the full size.

    Read through ``headerscan``, not gguf-py's ``GGUFReader``: the latter
    raises on any ggml type newer than the installed gguf-py (STQ1_0 is
    type 43), so this returned 0 and the preload gate judged a streaming
    serve against the model's full on-disk size - refusing exactly the
    over-RAM serving the mode exists for. The name test is
    ``prefetch._EXPS_RE``, the expression the streaming tier itself
    selects on, so the two cannot drift."""
    try:
        from gmlx.load.headerscan import scan_gguf
        from gmlx.load.preflight import find_split_shards
        from gmlx.stream.prefetch import _EXPS_RE

        total = 0
        for shard in find_split_shards(gguf_path):
            for t in scan_gguf(shard).tensors:
                if _EXPS_RE.fullmatch(t.name):
                    total += int(t.nbytes)
        return total
    except Exception:
        return 0


def streamed_table_bytes(gguf_path: str) -> int:
    """A-priori bytes of the arch's declared streamable lookup tables
    (deepseek41's two engram n-gram tables are 60 GiB of the file). Like
    the routed experts, they serve from disk and never enter the resident
    set, so the preload gate and the residency footprint must discount
    them. 0 when the header cannot be read or the arch declares none.

    The name test comes from ``table_stream.streamable_table_names``, the
    same registry the runtime wrap selects on, so the two cannot drift."""
    try:
        from gmlx.load.headerscan import scan_gguf
        from gmlx.load.preflight import find_split_shards
        from gmlx.stream.table_stream import streamable_table_names

        shards = find_split_shards(gguf_path)
        if not shards:
            return 0
        arch = scan_gguf(shards[0]).kv.get("general.architecture")
        names = streamable_table_names(arch)
        if names is None:
            return 0
        total = 0
        for shard in shards:
            for t in scan_gguf(shard).tensors:
                if names.fullmatch(t.name):
                    total += int(t.nbytes)
        return total
    except Exception:
        return 0


def _table_shards(gguf_path: str) -> tuple[list[str], str | None]:
    """The shards of ``gguf_path`` and its GGUF architecture, read with
    no parse of the header past it."""
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.preflight import find_split_shards

    shards = find_split_shards(gguf_path)
    if not shards:
        return [], None
    arch = scan_gguf(shards[0], include_tensors=False, array_limit=0,
                     kv_until="general.architecture"
                     ).kv.get("general.architecture")
    return shards, arch


def deferred_table_bytes(gguf_path: str, budget: int | None = None,
                         env=None) -> int:
    """Bytes of the arch's streamable tables a load without a stream flag
    serves from the file instead of holding. All of them when the text
    tensors fit the stream budget without them (``budget``, the
    device's when None), or the check before the load latched the step
    for the memory free now (``table_stream.unflagged_tables_stream``),
    on any arch that declares tables. An arch that holds its tables when
    they fit is read by its own rule whatever the latch
    (``table_stream.allow_table_hold``) says: its tables count here only
    when the whole is over the budget, and the footprints take off those
    a load may hold as room (``reclaimable_table_bytes``). On an arch
    that reads its tables ahead (``table_stream.tables_read_ahead``),
    also those no array can hold. The figure discovery, the run
    preflight and the serve footprint take off the file bytes of a model
    they would load resident. ``table_pread.deferred_tables`` is the
    loader's side of the rule for an arch that reads ahead, and
    ``gathered_table_bytes`` the install's for one that gathers per
    layer. 0 when the header cannot be read."""
    try:
        from gmlx.stream.table_pread import deferred_tables
        from gmlx.stream.table_stream import tables_read_ahead

        shards, arch = _table_shards(gguf_path)
        if not shards:
            return 0
        if not tables_read_ahead(arch):
            return gathered_table_bytes(gguf_path, budget, env, hold=True)
        sources = deferred_tables(shards, arch, budget=budget,
                                  latched=False, env=env)
        return sum(s.nbytes for s in sources.values())
    except Exception:
        return 0


def gathered_table_bytes(gguf_path: str, budget: int | None = None,
                         env=None, hold: bool | None = None) -> int:
    """Bytes of the streamable tables a load without a stream flag serves
    from the file on the CPU stream, on an arch that gathers its tables
    per layer (not ``table_stream.tables_read_ahead``): all of them when
    the text tensors fit the stream budget without them (``budget``
    the device's when None), or the step is latched for the memory free
    now (``table_stream.unflagged_tables_stream``). An arch that holds
    its tables when they fit keeps them on a load the check before it
    cleared (``hold``, read from ``table_stream.table_hold_allowed``
    when None) while the whole fits. Such a load maps the table, and its
    install (``expert_streaming.install_unflagged_tables``) wraps it
    before any GPU work, so the experts stay in memory. 0 otherwise, or
    when the header cannot be read."""
    try:
        from gmlx.device import stream_budget_bytes
        from gmlx.load.discovery import text_tensor_bytes
        from gmlx.stream.table_stream import (rule_arch, tables_read_ahead,
                                              unflagged_tables_stream)

        shards, arch = _table_shards(gguf_path)
        if not shards or tables_read_ahead(arch):
            return 0
        tables = streamed_table_bytes(gguf_path)
        if not tables:
            return 0
        text = text_tensor_bytes(gguf_path)
        if budget is None:
            budget = stream_budget_bytes()
        if text and unflagged_tables_stream(
                gguf_path, text, tables, budget, env,
                rule_arch(arch, gguf_path, hold)):
            return tables
        return 0
    except Exception:
        return 0


# The header figures of the GGUFs the hold rule read, by path, size and
# modification time: a load prices its tables several times.
_HOLD_HEADERS: dict[tuple, tuple] = {}


def _hold_header(gguf_path: str) -> tuple:
    """(arch, streamable table bytes, text tensor bytes, table ranges) of
    ``gguf_path`` for the hold rule, read once a version of the file: the
    arch alone (``_table_shards``), and on an arch that holds its tables
    each shard's header parsed once (``headerscan.scan_memo``).
    The ranges are ``(shard, offset, bytes)`` of each table. (None, 0, 0,
    ()) on an arch that holds no per-layer tables when it fits. A read
    that finds no figure is not kept, so the next one reads the header
    again."""
    from gmlx.load.discovery import text_tensor_bytes
    from gmlx.load.headerscan import scan_gguf, scan_memo
    from gmlx.stream.table_stream import (tables_held_when_fit,
                                          tables_read_ahead)

    try:
        st = os.stat(gguf_path)
        key = (gguf_path, st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    got = _HOLD_HEADERS.get(key) if key is not None else None
    if got is None:
        # The arch alone first: an arch that holds no tables parses no
        # header here.
        shards, arch = _table_shards(gguf_path)
        got = (None, 0, 0, ())
        if (shards and tables_held_when_fit(arch)
                and not tables_read_ahead(arch)):
            with scan_memo():
                # The whole first header, so the figures' reads of it
                # parse it once.
                with contextlib.suppress(Exception):
                    scan_gguf(shards[0])
                got = (arch, streamed_table_bytes(gguf_path),
                       text_tensor_bytes(gguf_path) or 0,
                       _table_ranges(shards, arch))
        if key is not None and (got[0] is None or all(got[1:])):
            if len(_HOLD_HEADERS) > 256:
                _HOLD_HEADERS.clear()
            _HOLD_HEADERS[key] = got
    return got


def _table_ranges(shards: list[str], arch: str) -> tuple:
    """``(shard, offset, bytes)`` of each streamable table of ``arch`` in
    ``shards``, () when the headers cannot be read."""
    try:
        from gmlx.stream.table_pread import _table_sources

        sources, _ = _table_sources(shards, arch, None)
        return tuple((s.path, int(s.offset), int(s.nbytes))
                     for s in sources.values())
    except Exception:
        return ()


# Pages of a table the page cache check samples (``table_pages_cached``).
_CACHE_SAMPLES = 1024


def table_pages_cached(gguf_path: str) -> bool:
    """Whether the page cache holds the per-layer tables of ``gguf_path``
    that its arch holds when it fits (``gathered_hold_bytes``): every page
    of ``_CACHE_SAMPLES`` spread over them. A load that holds them reads
    them whole before its first token, seconds from the disk, where a
    load that reads them from the file starts at once and its read-ahead
    fills the cache in the background. True for any other arch; False
    when the check cannot run."""
    try:
        arch, _tables, _text, ranges = _hold_header(gguf_path)
        if not arch:
            return True
        return bool(ranges) and all(_range_cached(*r) for r in ranges)
    except Exception:
        return False


def _range_cached(path: str, offset: int, nbytes: int) -> bool:
    """Every sampled page of ``nbytes`` at ``offset`` of ``path`` is in the
    page cache (mincore over a map that reads nothing)."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                             ctypes.c_void_p]
    page = os.sysconf("SC_PAGE_SIZE")
    start = offset // page * page
    span = offset + nbytes - start
    if nbytes <= 0:
        return True
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, span, 0x1, 0x0001, fd, start)
        if not addr or addr == ctypes.c_void_p(-1).value:
            return False
        try:
            pages = -(-span // page)
            n = min(_CACHE_SAMPLES, pages)
            vec = ctypes.c_ubyte(0)
            for i in range(n):
                k = i * pages // n
                if libc.mincore(addr + k * page, page,
                                ctypes.byref(vec)) != 0:
                    return False
                if not vec.value & 1:
                    return False
            return True
        finally:
            libc.munmap(addr, span)
    finally:
        os.close(fd)


def gathered_hold_bytes(gguf_path: str, budget: int | None = None,
                        env=None) -> int:
    """Bytes of the per-layer tables a load the check before it cleared
    holds in memory by its arch's rule, where a load no check cleared
    reads them from the file (``gathered_table_bytes``). A reclaim can
    drop them (``table_hold``). 0 for a model set to ``tables: memory``,
    which pins them, and under GMLX_STREAM_PLE=0 or 1. Reads the header
    once a version of the file (``_hold_header``)."""
    try:
        from gmlx.device import stream_budget_bytes
        from gmlx.stream.table_stream import unflagged_tables_stream

        arch, tables, text, _ = _hold_header(gguf_path)
        if not (arch and tables and text):
            return 0
        if budget is None:
            budget = stream_budget_bytes()
        streams = unflagged_tables_stream(gguf_path, text, tables, budget,
                                          env, None)
        held = not unflagged_tables_stream(gguf_path, text, tables, budget,
                                           env, arch)
        return tables if streams and held else 0
    except Exception:
        return 0


def table_label(gguf_path: str) -> str:
    """What a stream line calls the streamable tables of the GGUF at
    ``gguf_path`` (``table_stream.table_label``)."""
    from gmlx.stream.table_stream import table_label as label

    try:
        return label(_table_shards(gguf_path)[1])
    except Exception:
        return label(None)


def held_table_bytes(gguf_path: str) -> int:
    """Bytes of the arch's streamable tables no array can hold, which a
    build under a stream flag reads from the file and never maps. 0 when
    the header cannot be read."""
    try:
        from gmlx.stream.table_pread import deferred_tables

        shards, arch = _table_shards(gguf_path)
        if not shards:
            return 0
        sources = deferred_tables(shards, arch, latched=True)
        return sum(s.nbytes for s in sources.values())
    except Exception:
        return 0


def pread_table_bytes(gguf_path: str, latched: bool = False,
                      env=None) -> int:
    """Bytes of the arch's streamable tables a load of ``gguf_path`` reads
    from the file instead of mapping (``table_pread.deferred_tables``):
    oversize or unmappable tables not held in RAM, and on an unflagged load
    of a read-ahead arch every table deferred to pread. Never reads the
    stream latch. 0 when the header cannot be read."""
    try:
        from gmlx.stream.table_pread import deferred_tables

        shards, arch = _table_shards(gguf_path)
        if not shards:
            return 0
        sources = deferred_tables(shards, arch, latched=latched, env=env)
        return sum(s.nbytes for s in sources.values())
    except Exception:
        return 0


def ram_table_bytes(gguf_path: str, latched: bool = False,
                    env=None) -> int:
    """Bytes of the arch's streamable tables a load of ``gguf_path``
    without a stream flag holds in memory as their file bytes
    (``table_pread.ram_tables``): tables ``held_table_bytes`` counts, since
    a stream flag reads them from the file (``latched``: 0). A figure of
    the file, the caller's placement and the model's table env ``env``
    (None reads os.environ), never of the stream flag the last build
    latched. 0 when the header cannot be read."""
    try:
        from gmlx.stream.table_pread import ram_tables

        shards, arch = _table_shards(gguf_path)
        if not shards:
            return 0
        return sum(s.nbytes for s in
                   ram_tables(shards, arch, latched=latched,
                              env=env).values())
    except Exception:
        return 0


def reclaimable_table_bytes(gguf_path: str, latched: bool = False,
                            env=None, gathered: bool = True) -> int:
    """Bytes of the tables a load holds by its arch's rule, which a
    reclaim can drop (``table_hold``): ``ram_table_bytes``, and, unless
    ``gathered`` is False, the per-layer tables of
    ``gathered_hold_bytes``. Every sizing prices
    them as the room they are when the table is read from the file. A
    model set to ``tables: memory`` pins its tables, and a stream flag
    (``latched``) reads them from the file: 0."""
    from gmlx.stream.table_stream import stream_ple_env

    if stream_ple_env(env) == "memory":
        return 0
    held = (gathered_hold_bytes(gguf_path, env=env)
            if gathered and not latched else 0)
    return held + ram_table_bytes(gguf_path, latched=latched, env=env)


def streamed_off_disk_bytes(gguf_path: str) -> int:
    """Everything a ``stream: experts`` build serves from disk: the routed
    experts plus the arch's streamable tables."""
    return streamed_expert_bytes(gguf_path) + streamed_table_bytes(gguf_path)


def predicted_stream_bytes(gguf_path: str, env=None) -> tuple[int, int]:
    """``(table bytes, expert bytes)`` a ``stream: experts`` build will
    stream, from the header: the installer's ladder (``stream_plan``) on
    the text tensor bytes, the declared tables and the routed experts.
    The experts always stream, and the tables with them unless
    GMLX_STREAM_PLE=0 or GMLX_STREAM_PLE_COMPOSE=0 keeps them. Without
    the text tensor bytes, both. ``env`` is the model's env window,
    which the install reads."""
    from gmlx.device import stream_budget_bytes
    from gmlx.load.discovery import text_tensor_bytes
    from gmlx.stream.table_stream import stream_plan

    experts = streamed_expert_bytes(gguf_path)
    table = streamed_table_bytes(gguf_path)
    total = text_tensor_bytes(gguf_path)
    if total is None:
        return table, experts
    # A stream: experts build latches the table stream before its load.
    plan = stream_plan(total, table, stream_budget_bytes(), explicit=True,
                       latched=True, env=env)
    return (table if plan.tables else 0), (experts if plan.experts else 0)


def preload_gate_bytes(footprint: int, stream, expert_bytes: int) -> int:
    """Resident bytes the preload gate should judge. ``stream: experts``
    never wires the routed-expert stacks (they decode through the disk
    arena), so gating such a model on its full on-disk size refuses
    exactly the over-RAM serving the mode exists for; ``stream: cpu``
    still occupies unified RAM, so it gets no discount."""
    if stream == "experts" and expert_bytes > 0:
        return max(0, int(footprint) - int(expert_bytes))
    return int(footprint)


class LoadDeferred(RuntimeError):
    """The load gate's retryable refusal: the weights would fit this box,
    but not next to what is resident and pinned or busy right now. A
    ``RuntimeError`` so every existing handler still sees a load failure;
    the chat pre-warm turns it into a typed 503 with ``Retry-After``.
    ``short_bytes`` is what the measured room was short by, where a
    measure refused."""

    short_bytes: float | None = None


class DrainDeferred(LoadDeferred):
    """A request's resolve on the event loop met its model draining for a
    load on another Mac it is split across. Its 503 takes the floor
    ``Retry-After``: the readiness read would hold the loop."""


# Bytes already let go of and not yet freed, which a measure reads as
# free: a number, or a callable the measure reads after its memory read.
Freeing: TypeAlias = "float | Callable[[], float]"


def freeing_now(freeing) -> float:
    """``freeing``, a number or a callable read now, as bytes. A measure
    reads it after it reads memory: bytes that free in between are no
    longer in it, so no byte reads as free twice."""
    v = freeing() if callable(freeing) else freeing
    return max(0.0, float(v or 0.0))


def over_budget(weight_bytes: float) -> float | None:
    """The working budget ``weight_bytes`` exceed, which the load gate
    refuses outright whatever is resident, or None: they fit it, it
    cannot be read, or GMLX_OVERCOMMIT=1 skips the gate."""
    if overcommit() or weight_bytes <= 0:
        return None
    budget = working_budget_bytes()
    if budget is None or weight_bytes <= budget:
        return None
    return float(budget)


def preload_gate(weight_bytes: float, model_id: str, *,
                 streaming: bool = False, image: bool = False,
                 reserved_bytes: float = 0.0,
                 reserved_ram_bytes: float = 0.0,
                 ram_floor_bytes: float = 0.0,
                 quiet: bool = False,
                 freeing_bytes: Freeing = 0.0, ask: bool = False,
                 reclaim: bool = True) -> None:
    """The same headroom check a request takes, at model load and swap:
    a build whose weights cannot fit the measured free working set (the
    pool has already evicted what it may) refuses with numbers instead
    of aborting the box's biggest allocation. GMLX_OVERCOMMIT=1 skips.
    ``streaming`` names the bytes as the every-token weights: the routed
    experts are already discounted, so a smaller quant of the rest is
    the fix, not streaming. ``reserved_bytes`` is room a resident
    streamed model keeps under the ceiling but has not filled (its
    prefill ring, its KV room, and the host margins its ceiling leg
    charged); the measure reads it as free, the load may not take it.
    ``reserved_ram_bytes`` is the same model's room and host overhead in
    RAM and ``ram_floor_bytes`` the host floor its arena leaves free; the
    kernel gate holds both back from the memory not wired.
    ``image`` names the bytes as an image model's weights and the memory
    of one image at its default size. ``quiet`` defers without the log
    line, for a caller that asks whether a build fits. ``freeing_bytes``
    are bytes already let go of and not yet freed, which both measures
    read as free, after each memory read (``freeing_now``). ``ask``
    measures for a question before a load, which changes nothing: the
    kept buffers and the memory the residency keep-alive holds read as
    held, and the memory not wired is read once, with no wait for it to
    settle. ``reclaim`` False drops no table another model holds in
    memory: the load defers where it would drop one, and a question
    reads those tables as held."""
    if overcommit() or weight_bytes <= 0:
        return
    if image:
        what = "weights and one image at its default size"
        fix = ("set a smaller defaults.size or encoder_release: always, "
               "or pick a smaller quant of the DiT.")
    elif streaming:
        what = "every-token weights"
        fix = ("The routed experts already stream from disk; pick a quant "
               "with smaller every-token tensors (docs/streaming.md).")
    else:
        what = "weights"
        fix = "for MoE models --stream-experts serves the experts from disk."
    from gmlx.gen.prefill_decay import headroom_bytes

    from .idle_release import before_load_gate
    from .residency_keepalive import yield_for_load

    if not ask:
        # Buffers GMLX_SPEC_KEEP_BUFFERS holds read as used below; the
        # load is measured without them, as it is with the lever off.
        before_load_gate()
        # The memory the residency keep-alive holds wired reads as used
        # by the kernel gate; the load waits until it has lapsed.
        yield_for_load()
    engaged = cap_applies()
    budget = working_budget_bytes()
    ws = working_set_bytes()

    def measure():
        head = headroom_bytes()
        if head is not None:
            head += freeing_now(freeing_bytes)
        if (not engaged and head is not None and budget is not None
                and ws is not None):
            # headroom_bytes() is measured against Metal's full
            # recommended working set; a load is judged against the serve
            # ceiling (margin and kernel reserve, ceiling_bytes), the same
            # ceiling the boot table and request admission use. Judged
            # raw, the gate admitted an 86.7 GB load next to a pinned
            # 31.5 GB resident (118 GB on a 112 GB wire limit) and Metal
            # OOM'd in the mmap warm (2026-08-25). Under the wired cap,
            # the headroom is measured against the cap.
            head -= max(0.0, ws - budget)
        if head is not None and reserved_bytes > 0:
            head -= reserved_bytes
        return head

    from gmlx.stream.table_hold import (Held, await_dropping, dropping,
                                        reclaim_held_tables,
                                        reclaimable_bytes)

    head = measure()
    if head is not None and weight_bytes > head and dropping():
        # A table a reclaim asked for without waiting is still in memory
        # until its worker's next step: the load short of it waits, and a
        # question reads it as freed.
        if ask:
            head += dropping()
        else:
            await_dropping()
            head = measure()
    kept = (f" less the {reserved_bytes / GB:.1f} GB ring and KV room a "
            "resident streamed model keeps"
            if reserved_bytes > 0 else "")
    # The refusal over_budget names, whatever is resident.
    if budget is not None and weight_bytes > budget:
        lower = (", or RAM less the reserve and the memory wired outside "
                 "the server when lower" if engaged else "")
        m = margin(ws)
        limit_desc = (f"working set x {1 - m:.2f}{lower}" if m > 0
                      else f"working set{lower}")
        raise RuntimeError(
            f"model does not fit: {model_id} {what} "
            f"{weight_bytes / GB:.1f} GB exceed this box's working "
            f"budget {budget / GB:.1f} GB ({limit_desc}). GMLX_OVERCOMMIT=1 "
            f"overrides; {fix}")
    if head is not None and weight_bytes > head:
        _defer(
            f"model load deferred: {model_id} {what} "
            f"{weight_bytes / GB:.1f} GB exceed the measured free "
            f"working set {head / GB:.1f} GB{kept} (resident models are "
            f"pinned or busy). Retry when a slot frees, or "
            f"GMLX_OVERCOMMIT=1 overrides.", quiet=quiet,
            short=weight_bytes - head)
    if ask:
        if not reclaim and head is not None:
            # The headroom counts the held tables as room, which a load
            # that drops none never gets: the question reads them as
            # held, as that load's check below does.
            held = reclaimable_bytes()
            if held and weight_bytes > head - held:
                _defer(f"model load deferred: {model_id} {what} "
                       f"{weight_bytes / GB:.1f} GB need room a lookup "
                       "table another model holds in memory takes.",
                       quiet=quiet, short=weight_bytes - (head - held))
        # A question takes nothing and waits for nothing: the tables a
        # reclaim would drop, and those it asked for, read as freed, as
        # the load drops them before it judges the memory not wired.
        _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                     ram_floor_bytes, streaming=streaming, quiet=quiet,
                     freeing_bytes=lambda: (freeing_now(freeing_bytes)
                                            + (reclaimable_bytes()
                                               if reclaim else 0)
                                            + dropping()),
                     settle=False)
        return
    # The headroom counts the tables held in memory as room: the load
    # takes it only once they are dropped. One that left since the read
    # is freed room.
    tables = Held()
    held = tables.nbytes
    if held and head is not None and weight_bytes > head - held:
        want = int(weight_bytes - (head - held))
        if reclaim and tables.freed() < want:
            reclaim_held_tables(want - tables.freed())
        if tables.freed() < want:
            _defer(f"model load deferred: {model_id} {what} "
                   f"{weight_bytes / GB:.1f} GB wait for a lookup table "
                   "another model holds in memory to be dropped. Retry "
                   "shortly.", quiet=quiet)
    if Held(early=True).nbytes or dropping(early=True):
        # Beside tables a load that cannot hold them reads from the file
        # (``table_hold.hold``, early), the memory is judged first as it
        # is now: a load they leave short has them dropped before any
        # wait for memory to settle, and is judged as beside such a load.
        try:
            _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                         ram_floor_bytes, streaming=streaming, quiet=True,
                         freeing_bytes=freeing_bytes, settle=False)
            return
        except LoadDeferred:
            if reclaim:
                reclaim_held_tables(reclaimable_bytes(early=True),
                                    early=True)
            await_dropping(early=True)
    tables = Held()
    try:
        _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                     ram_floor_bytes, streaming=streaming,
                     quiet=quiet or (reclaim and bool(tables.nbytes)),
                     freeing_bytes=freeing_bytes)
    except LoadDeferred:
        # The memory not wired holds the tables: drop them, and judge
        # again.
        if not ((reclaim and reclaim_held_tables(reclaimable_bytes()))
                or tables.freed()):
            raise
        _kernel_gate(weight_bytes, model_id, reserved_ram_bytes,
                     ram_floor_bytes, streaming=streaming, quiet=quiet,
                     freeing_bytes=freeing_bytes)


_DEFER_WARN_S = 10.0
_defer_warned_at = 0.0


def _defer(msg: str, *, quiet: bool = False,
           short: float | None = None) -> NoReturn:
    """Log and raise a LoadDeferred. The 503 body reaches only the client,
    so without this line a refusing gate leaves no server-side trace at
    all (2026-08-26: two bench arms deferred for their whole 240 s startup
    window with an empty log). Rate-limited so a client retry loop cannot
    flood. ``quiet`` raises without the line; ``short`` is the measured
    room's shortfall (``LoadDeferred.short_bytes``)."""
    err = LoadDeferred(msg)
    err.short_bytes = short
    if not quiet:
        say_deferred(err)
    raise err


def say_deferred(err: LoadDeferred) -> None:
    """The line of a deferral raised quiet, for a caller that logs only
    the last of several reads; rate limited with every other."""
    global _defer_warned_at
    import time

    now = time.monotonic()
    if now - _defer_warned_at >= _DEFER_WARN_S:
        _defer_warned_at = now
        _log.warning("[capacity] %s", err)


_SETTLE_S = 3.0          # how long a short load waits for memory on its way
_SETTLE_STEP_S = 0.25
_SETTLE_RISE = 256 * 1024 * 1024   # a sample must gain this much to count as rising


def _settle_unwired(sample, free, need: float):
    """Re-sample the memory not wired while it is still rising, for at
    most ``_SETTLE_S``. The kernel unwires a torn-down model's pages
    asynchronously: a request that arrives right after an unload (a
    reload, or the switch that caused the eviction) would otherwise read
    the pre-release number and be deferred for memory that lands a moment
    later (2026-08-25: a 104 GB reload deferred straight after its own
    unload). Two consecutive samples that do not rise, or ``need``
    reached, end the wait; the caller re-judges the returned reading."""
    import time

    deadline = time.monotonic() + _SETTLE_S
    flat = 0
    while free is not None and free < need and time.monotonic() < deadline:
        time.sleep(_SETTLE_STEP_S)
        new = sample()
        if new is None:
            return free
        if new < free + _SETTLE_RISE:
            flat += 1
            if flat >= 2:
                return max(free, new)
        else:
            flat = 0
        free = max(free, new)
    return free


def _kernel_gate(weight_bytes: float, model_id: str,
                 reserved_bytes: float = 0.0,
                 floor_bytes: float = 0.0, *,
                 streaming: bool = False, quiet: bool = False,
                 freeing_bytes: Freeing = 0.0, settle: bool = True) -> None:
    """The kernel's side of the same question: MLX accounting cannot see
    other processes' pages (2026-08-25: another process's wired memory
    let an 81 GB load through and Metal OOM'd). The weights wire once
    they run, so a load that would leave less than the governor's kernel
    floor unwired is deferred, not started. Reads the armed floor (0
    without a governor: CLI paths, tests) and the memory not wired
    (``kernel_vm.unwired_bytes``): other apps' memory counts, since the
    kernel compresses or swaps it, and so do the model's own cached
    pages, once. ``reserved_bytes`` is the RAM a resident streamed model
    keeps (``preload_gate``), held back too, and ``floor_bytes`` the host
    floor its arena leaves free. Both floors are free RAM kept for the
    system, so the larger one applies. ``streaming`` marks a load whose
    every-token weights are mlocked. ``freeing_bytes`` read as unwired,
    after each sample. Each sample clears MLX's cache first when a take of
    peer bytes landed since the last clear, cap or not: while a generation
    holds MLX's wired limit raised, the cache reads as wired
    (``gmlx.cluster.memory.clear_if_dirty``). ``settle`` False judges the
    memory once, without waiting for it to rise (``_settle_unwired``)."""
    try:
        from gmlx.cluster import memory as cluster_memory

        from .governor import armed_kernel_floor_bytes
        from .kernel_vm import unwired_bytes

        floor = max(float(armed_kernel_floor_bytes() or 0.0),
                    float(floor_bytes))
        if floor <= 0 and reserved_bytes <= 0:
            return
        def sample():
            cluster_memory.clear_if_dirty()
            v = unwired_bytes()
            return None if v is None else v + freeing_now(freeing_bytes)
        free = sample()
    except Exception:
        return
    need = float(weight_bytes)
    hold = floor + max(0.0, float(reserved_bytes))
    if need <= 0 or free is None or need <= free - hold:
        return
    if settle:
        free = _settle_unwired(sample, free, need + hold)
    if free is None or need <= free - hold:
        return
    kept = (f" and the {reserved_bytes / GB:.1f} GB of KV room, ring and "
            "host overhead a resident streamed model keeps"
            if reserved_bytes > 0 else "")
    what = "every-token weights" if streaming else "weights"
    _defer(
        f"model load deferred: {model_id} {what} {weight_bytes / GB:.1f} GB "
        f"exceed the {free / GB:.1f} GB of memory not wired less the "
        f"{floor / GB:.1f} GB floor{kept} (other processes hold the rest "
        f"wired). Retry when memory frees, or GMLX_OVERCOMMIT=1 "
        f"overrides.", quiet=quiet, short=need - (free - hold))


def install_boot_table(gguf_path: str, weight_bytes: float | None,
                       model_id: str, env: dict | None = None,
                       kv_costs=None) -> dict | None:
    """Derive, log, install, and gate the capacity table after a build.
    Raises with the numbers when the configuration cannot fit at width
    1 (unless GMLX_OVERCOMMIT=1, which logs that it is armed).
    ``kv_costs`` as for :func:`derive_table`."""
    global _TABLE
    t = derive_table(gguf_path, weight_bytes, env=env, kv_costs=kv_costs)
    if t is None:
        _log.info("[capacity] no table for %s (header or device "
                  "unreadable); stock behavior kept", model_id)
        return None
    _BOOT_KV_COSTS[gguf_path] = list(t.pop("kv_costs", None) or [])
    _log_table(t)
    if t["overcommit"]:
        _TABLE = t
        _log.warning("[capacity] GMLX_OVERCOMMIT=1 armed: boot refusal "
                     "and derived ceilings disabled")
        return t
    if t["max_ctx"].get(1, 0) <= 0:
        # The previous table stays installed: a refused table would
        # price admission at zero context.
        raise RuntimeError(
            f"model cannot fit at width 1: {model_id} weights "
            f"{t['weight_bytes'] / GB:.1f} GB + reserve "
            f"{t['reserve_bytes'] / GB:.1f} GB leave no context inside "
            f"the {t['budget_bytes'] / GB:.1f} GB working budget "
            f"(working set {t['working_set_bytes'] / GB:.1f} GB, margin "
            f"{t['margin']:.2f}). GMLX_OVERCOMMIT=1 overrides; for MoE "
            f"models --stream-experts serves the experts from disk.")
    _TABLE = t
    return t


def clear_table() -> None:
    global _TABLE
    _TABLE = None
    _BOOT_KV_COSTS.clear()
    _UNSTAMPED_WARNED.clear()


# GGUF path -> (mtime, trained context) for /v1/models; a header scan per
# configured model per listing would otherwise be 50 mmaps a call.
_CTX_CACHE: dict = {}


def trained_context_length(gguf_path) -> int | None:
    """The GGUF's trained context (``<arch>.context_length``), or None
    when the header cannot be read. Cached by path + mtime."""
    if not gguf_path:
        return None
    try:
        mtime = os.path.getmtime(gguf_path)
    except OSError:
        return None
    hit = _CTX_CACHE.get(gguf_path)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    value = None
    try:
        from gmlx.load.headerscan import scan_gguf

        kv = scan_gguf(gguf_path, include_tensors=False).kv
        arch = kv.get("general.architecture")
        raw = kv.get(f"{arch}.context_length") if arch else None
        if raw is None:
            raw = next((v for k, v in kv.items()
                        if k.endswith(".context_length")), None)
        if isinstance(raw, (int, float)) and int(raw) > 0:
            value = int(raw)
            from gmlx.load.config_synth import trained_context_cap

            cap = trained_context_cap(kv)
            if cap:
                value = min(value, cap)
    except Exception:
        _log.debug("context_length scan failed for %s", gguf_path, exc_info=True)
    _CTX_CACHE[gguf_path] = (mtime, value)
    return value


def effective_context_length(gguf_path, rope_override=None) -> int | None:
    """The context the model runs at: the trained context, or with rope
    options (a RopeOverride) the context they extend it to
    (``rope_scaling.effective_context``). Cached by path, options and
    mtime."""
    if rope_override is None:
        return trained_context_length(gguf_path)
    try:
        mtime = os.path.getmtime(gguf_path)
    except OSError:
        return None
    key = (gguf_path, rope_override)
    hit = _CTX_CACHE.get(key)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    trained = trained_context_length(gguf_path)
    value = trained
    try:
        from gmlx.load import rope_scaling
        from gmlx.load.headerscan import scan_gguf

        kv = scan_gguf(gguf_path, include_tensors=False).kv
        arch = kv.get("general.architecture")
        if arch and trained:
            scaling = rope_scaling.resolve(kv, arch, rope_override,
                                           n_ctx_train=trained)
            value = rope_scaling.effective_context(trained, scaling)
    except Exception:
        _log.debug("rope scaling read failed for %s", gguf_path, exc_info=True)
    _CTX_CACHE[key] = (mtime, value)
    return value


def max_context_at_width_1(gguf_path) -> int | None:
    """What the installed capacity table says fits at width 1 - only for
    the model it was derived from (the boot model); None otherwise, or
    with overcommit armed."""
    t = _TABLE
    if t is None or overcommit() or not gguf_path:
        return None
    if str(t.get("path")) != str(gguf_path):
        return None
    v = t["max_ctx"].get(1)
    return int(v) if isinstance(v, int) and v > 0 else None
