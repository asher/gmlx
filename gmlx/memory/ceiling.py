"""Memory ceilings, wired cap state, cache policy, and weight registries.

Single owner for the GPU working set limit, ceiling calculation, startup
and live outside-wired accounting, wired cap regime decision, MLX buffer
cache sizing, and zero-copy/streamed weight accounting.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque

from . import kernel as _kernel

_log = logging.getLogger(__name__)

GB = 1e9
GIB = 1 << 30

TIGHT_SHARE = 0.65
OVER_SHARE = 0.85

RAISED_OUTSIDE_MIN_BYTES = 32e9

_AUTO_PRESSURE = 0.6
_AUTO_SLACK_FRACTION = 0.25
_AUTO_SLACK_SHARE = 0.05
_AUTO_FLOOR = 4 * GIB
_AUTO_CEIL = 12 * GIB
_UNLIMITED_WORDS = ("off", "none", "unlimited")


def overcommit() -> bool:
    return os.environ.get("GMLX_OVERCOMMIT", "0") == "1"


def wired_limit_mb() -> int:
    """macOS iogpu.wired_limit_mb sysctl (0 at default or off Darwin)."""
    return _kernel.wired_limit_mb()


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


def working_set_for_ram(ram: float) -> float:
    """Assumed Metal working set without Metal: 2/3 of RAM, 3/4 from 64 GiB."""
    return ram * (3 / 4 if ram >= 64 << 30 else 2 / 3)


def tight_raised_limit(
    ws: float | None = None,
    mem: float | None = None,
    wired_mb: int | None = None,
    *,
    hypothetical: bool = False,
) -> bool:
    """Whether a raised GPU wired limit leaves under 32 GB of RAM outside it."""
    if mem is None:
        mem = _kernel.ram_bytes()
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


def margin(
    ws: float | None = None,
    mem: float | None = None,
    wired_mb: int | None = None,
    *,
    hypothetical: bool = False,
) -> float:
    """Margin fraction taken off the GPU working set."""
    explicit = _explicit_margin()
    if explicit is not None:
        return explicit
    return 0.05 if tight_raised_limit(ws, mem, wired_mb, hypothetical=hypothetical) else 0.0


def working_set_bytes() -> float | None:
    """Metal's max_recommended_working_set_size in bytes, or None."""
    from gmlx.device import metal_value

    try:
        ws = float(metal_value("max_recommended_working_set_size"))
    except Exception:
        return None
    return ws if ws > 0 else None


def macos_gpu_limit_bytes() -> float | None:
    """Canonical alias for the macOS GPU working set limit."""
    return working_set_bytes()


def stream_budget_for(ws_bytes: float) -> int:
    """Weight bytes a model may hold resident on a box with this working set."""
    return int(0.9 * ws_bytes)


def stream_budget_bytes() -> int | None:
    """0.9 of the Metal working set, or None without Metal."""
    ws = working_set_bytes()
    return None if ws is None else stream_budget_for(ws)


_SERVER_RESERVE_GB: float = 0.0
_RESERVE_ENV_WARNED: bool = False


def set_server_reserve_gb(gb: float | None) -> float:
    """Configure optional server.reserve_gb (decimal GB, 0.0 = off)."""
    global _SERVER_RESERVE_GB
    val = 0.0 if gb is None else max(0.0, float(gb))
    _SERVER_RESERVE_GB = val
    return val


def server_reserve_bytes() -> float:
    """Configured optional server.reserve_gb in bytes (decimal GB, 1e9)."""
    return max(0.0, _SERVER_RESERVE_GB) * GB


def reserve_bytes(mem_size: float) -> float:
    """Optional RAM reserve in bytes (server.reserve_gb, default 0.0).

    GMLX_GOV_RESERVE_GB still acts as a deprecated override with a one-time
    warning until removed in cleanup.
    """
    global _RESERVE_ENV_WARNED
    del mem_size
    raw = os.environ.get("GMLX_GOV_RESERVE_GB")
    if raw is not None and raw.strip() != "":
        if not _RESERVE_ENV_WARNED:
            _RESERVE_ENV_WARNED = True
            _log.warning(
                "GMLX_GOV_RESERVE_GB is deprecated; set server.reserve_gb in gmlx.yaml"
            )
        try:
            return max(0.0, float(raw) * GB)
        except ValueError:
            return server_reserve_bytes()
    return server_reserve_bytes()


def ceiling_terms(
    ws: float, m: float | None = None, outside: float = 0.0
) -> tuple[float, float | None, float]:
    """Return (working_set_term, ram_term_or_None, effective_margin)."""
    mem = _kernel.ram_bytes()
    eff_m = margin(ws, mem, wired_mb=wired_limit_mb()) if m is None else m
    by_ws = ws * (1.0 - eff_m)
    if mem is None:
        return by_ws, None, eff_m
    return by_ws, mem - reserve_bytes(mem) - outside, eff_m


def ceiling_bytes(ws: float, m: float | None = None, outside: float = 0.0) -> float:
    """Lower of working set less margin and RAM less reserve and outside wired."""
    by_ws, by_ram, _ = ceiling_terms(ws, m, outside)
    if by_ram is None:
        return by_ws
    return min(by_ws, by_ram)


# ---- startup and live outside_wired -----------------------------------------

_OUTSIDE_WIRED: float | None = None


def note_outside_wired() -> float:
    """Read system wired bytes once before the first load wires anything."""
    global _OUTSIDE_WIRED
    if _OUTSIDE_WIRED is None:
        snap = _kernel.snapshot()
        _OUTSIDE_WIRED = float(snap["wired"]) if snap else 0.0
    return _OUTSIDE_WIRED


def outside_wired_bytes() -> float:
    """Startup outside-wired reading, or 0.0 before note_outside_wired ran."""
    return _OUTSIDE_WIRED or 0.0


def outside_wired_raw() -> float | None:
    """Startup outside-wired reading, or None if not yet recorded."""
    return _OUTSIDE_WIRED


_OUTSIDE_LIVE: float | None = None
_WIRED_SEEN: float | None = None
_OWN_PEAK: float | None = None
_LIVE_READS: deque = deque()
_LIVE_WINDOW_S = 1.0
_now = time.monotonic


def note_live_outside_wired(wired: float, own: float) -> None:
    """Retired: outside-wired memory is priced once at startup only."""
    del wired, own


def note_own_held(own: float) -> None:
    """Retired: outside-wired memory is priced once at startup only."""
    del own


def note_own_before_clear() -> None:
    """Retired: outside-wired memory is priced once at startup only."""


def priced_outside_wired_bytes() -> float:
    """Startup outside-wired reading (scoped to cap_applies() callers)."""
    return outside_wired_bytes()


# ---- wired cap decision -----------------------------------------------------

_CAP: bool | None = None


def decide_cap(loads, env=None, announce: bool = False) -> bool:
    """Decide once before the first load whether the wired cap applies."""
    global _CAP
    if _CAP is None:
        from gmlx.stream.table_stream import predicts_untracked

        _CAP = any(
            predicts_untracked(
                load[0], load[1], load[2] if len(load) > 2 else env
            )
            for load in loads
        )
        if _CAP:
            from . import limits as _limits

            note_outside_wired()
            _limits.install_wired_cap(announce=announce)
    return _CAP


def cap_applies() -> bool:
    """Whether this process plans and limits under the wired cap."""
    return bool(_CAP)


def wired_cap_bytes(
    ws: float | None = None, m: float | None = None
) -> float | None:
    """Ceiling this process plans under (with outside_wired when capped)."""
    if ws is None:
        ws = working_set_bytes()
    if ws is None:
        return None
    if not cap_applies():
        return ceiling_bytes(ws, m)
    return max(0.0, ceiling_bytes(ws, m, priced_outside_wired_bytes()))


def working_budget_bytes() -> float | None:
    """The serve working budget: wired_cap_bytes."""
    return wired_cap_bytes()


def ram_budget_bytes(ram: float) -> float:
    """Working budget for a box with this physical RAM size."""
    ws = working_set_for_ram(ram)
    return min(ws * (1.0 - margin(ws, ram, wired_mb=0)), ram - reserve_bytes(ram))


def classify_weight_share(size_bytes: int, ram_bytes: int) -> str:
    """Weight share fit class: fits, tight, or over."""
    share = size_bytes / ram_bytes if ram_bytes else 0.0
    if share <= TIGHT_SHARE:
        return "fits"
    if share <= OVER_SHARE:
        return "tight"
    return "over"


def ceiling_in_force() -> dict | None:
    """Current ceiling, governing term, GPU limit, and reserve for metrics."""
    ws = working_set_bytes()
    cap = wired_cap_bytes(ws)
    if ws is None or cap is None:
        return None
    outside = priced_outside_wired_bytes() if cap_applies() else 0.0
    by_ws, by_ram, eff_m = ceiling_terms(ws, None, outside)
    mem = _kernel.ram_bytes()
    reserve = None if mem is None else int(reserve_bytes(mem))
    if by_ram is not None and by_ram < by_ws:
        term = "ram_reserve"
    elif eff_m == 0.0:
        term = "macos_gpu_limit"
    else:
        term = "working_set"
    return {
        "ceiling_bytes": int(cap),
        "ceiling_term": term,
        "macos_gpu_limit_bytes": int(ws),
        "reserve_bytes": reserve,
    }


# ---- buffer cache limit policy ----------------------------------------------

_NOTED_CACHE_LIMIT: float | None = None


def note_cache_limit(nbytes: float | None) -> None:
    """Record the configured MLX buffer cache limit in bytes (None clears)."""
    global _NOTED_CACHE_LIMIT
    _NOTED_CACHE_LIMIT = None if nbytes is None else float(nbytes)


def noted_cache_limit() -> float | None:
    """Configured MLX buffer cache limit recorded via note_cache_limit."""
    return _NOTED_CACHE_LIMIT


def model_weight_bytes(
    path: str, stream: str | None = None, env=None, held_room: bool = True
) -> int:
    """On-disk bytes of a GGUF that its load under stream and env can wire."""
    if not path or str(path).startswith("hf:"):
        return 0
    try:
        from gmlx.load.preflight import find_split_shards

        total = sum(os.path.getsize(p) for p in find_split_shards(str(path)))
    except Exception:
        return 0
    from gmlx.serve.capacity import (
        gathered_hold_bytes,
        pread_table_bytes,
        reclaimable_table_bytes,
        streamed_table_bytes,
    )
    from gmlx.stream.table_stream import (
        copied_table_bytes,
        tables_stream_for_sure,
        untracked_tables_supported,
    )

    forced = stream in ("cpu", "experts")
    try:
        if (
            cap_applies()
            and untracked_tables_supported()
            and (
                tables_stream_for_sure(str(path), env, forced=forced, latched=False)
                or (held_room and gathered_hold_bytes(str(path), env=env))
            )
        ):
            total -= streamed_table_bytes(str(path)) - copied_table_bytes(
                str(path), env
            )
        else:
            total -= pread_table_bytes(str(path), latched=forced, env=env) + (
                reclaimable_table_bytes(
                    str(path), latched=forced, env=env, gathered=False
                )
                if held_room
                else 0
            )
    except Exception:
        _log.debug(
            "untracked table bytes unread; the whole file counts", exc_info=True
        )
    return max(0, total)


def auto_cache_limit_bytes(ws_bytes: float, weight_bytes: float) -> int | None:
    """Auto buffer cache limit in bytes, or None when working set is unknown."""
    if ws_bytes <= 0:
        return None
    if weight_bytes > _AUTO_PRESSURE * ws_bytes:
        raw = _AUTO_SLACK_FRACTION * (ws_bytes - weight_bytes)
    else:
        raw = _AUTO_SLACK_SHARE * ws_bytes
    return int(min(max(raw, _AUTO_FLOOR), _AUTO_CEIL))


def _parse_explicit(raw: str) -> tuple[bool, int | None]:
    """Return (handled, bytes_or_None). None with handled=True means unlimited."""
    raw = raw.strip().lower()
    if not raw:
        return False, None
    if raw in _UNLIMITED_WORDS:
        return True, None
    try:
        gb = float(raw)
    except ValueError:
        return False, None
    if gb < 0:
        return True, None
    return True, int(gb * GIB)


def _placed_weight_bytes(entry) -> int:
    if not isinstance(entry, tuple):
        return model_weight_bytes(entry)
    return model_weight_bytes(*entry)


def resolve_cache_limit(cfg_gb, model_paths, ws_bytes) -> tuple[int | None, str]:
    """Resolve (cache_limit_bytes_or_None, source_label)."""
    handled, val = _parse_explicit(os.environ.get("GMLX_CACHE_LIMIT_GB", ""))
    if handled:
        return val, "env"
    if cfg_gb is not None:
        if float(cfg_gb) < 0:
            return None, "config"
        return int(float(cfg_gb) * GIB), "config"
    weights = max((_placed_weight_bytes(p) for p in model_paths), default=0)
    auto = auto_cache_limit_bytes(ws_bytes, weights)
    if auto is not None:
        return auto, (
            f"auto: weights {weights / GIB:.1f} GiB of "
            f"{ws_bytes / GIB:.1f} GiB working set"
        )
    return None, "unlimited (working set unknown)"


def apply_cache_limit(cfg) -> None:
    """Resolve and apply the server's base MLX cache limit at startup."""
    from gmlx.config import table_env

    from . import limits as _limits

    ws = working_set_bytes() or 0.0
    paths = [
        (str(mc.path), getattr(mc, "stream", None), table_env(mc))
        for mc in getattr(cfg, "models", {}).values()
    ]
    limit, source = resolve_cache_limit(
        getattr(cfg, "cache_limit_gb", None), paths, ws
    )
    if limit is None:
        if source != "unlimited":
            print(f"[serve] MLX cache limit: unlimited ({source})")
        return
    _limits.hold_cache_limit("startup", limit, how="set", holder="startup")
    note_cache_limit(limit)
    print(f"[serve] MLX cache limit: {limit / GIB:.1f} GiB ({source})")


def apply_local_cache_limit(
    model_paths, verbose: bool = False, stream: str | None = None
) -> None:
    """Apply the serve cache limit policy for local verbs (run, chat)."""
    from . import limits as _limits

    ws = working_set_bytes() or 0.0
    paths = [(str(p), stream, None, False) for p in model_paths if p]
    limit, source = resolve_cache_limit(None, paths, ws)
    if limit is None:
        return
    _limits.hold_cache_limit("local_cache", limit, how="set", holder="local_cache")
    note_cache_limit(limit)
    if verbose:
        print(f"[cache] MLX cache limit: {limit / GIB:.1f} GiB ({source})")


# ---- weight registries and headroom -----------------------------------------

_UNTRACKED_WEIGHTS: dict[object, float] = {}
_UNTRACKED_OWNERS: dict[object, set] = {}
_TRACKED_WEIGHTS: dict[object, dict[object, float]] = {}
_STREAMED_TRACKED: dict[object, dict[str, float]] = {}
_STREAMED_CAP: dict[object, float] = {}
_BUILD_CREDIT: dict[object, tuple[float, float]] = {}
_UNTRACKED_LOCK = threading.Lock()
_WEIGHTS_OWNER: object | None = None
_THREAD_WEIGHTS_OWNER = threading.local()


def set_untracked_weights_owner(owner: object | None) -> None:
    """Open or close the process-wide untracked-weights ownership window."""
    global _WEIGHTS_OWNER
    _WEIGHTS_OWNER = owner


def set_thread_untracked_weights_owner(owner: object | None) -> None:
    """Open or close a thread-local untracked-weights ownership window."""
    _THREAD_WEIGHTS_OWNER.owner = owner


def thread_untracked_weights_owner() -> object | None:
    """Current thread-local weights owner, without falling back to global."""
    return getattr(_THREAD_WEIGHTS_OWNER, "owner", None)


def untracked_weights_owner() -> object | None:
    """Active weights owner (thread-local first, then global)."""
    own = getattr(_THREAD_WEIGHTS_OWNER, "owner", None)
    return own if own is not None else _WEIGHTS_OWNER


def note_untracked_weights(
    nbytes: float, key: object = None, tracked: float = 0.0
) -> None:
    """Register zero-copy mmap weight bytes and optional MLX-tracked weight bytes."""
    if key is None:
        return
    owner = untracked_weights_owner()
    with _UNTRACKED_LOCK:
        _UNTRACKED_WEIGHTS.setdefault(key, float(nbytes))
        if owner is not None:
            _UNTRACKED_OWNERS.setdefault(key, set()).add(owner)
        if tracked > 0:
            _TRACKED_WEIGHTS.setdefault(key, {})[owner] = float(tracked)


def forget_untracked_weights(owner: object) -> None:
    """Drop owner attributions; remove a key once its last owner leaves."""
    with _UNTRACKED_LOCK:
        _BUILD_CREDIT.pop(owner, None)
        for key in [k for k, o in _UNTRACKED_OWNERS.items() if owner in o]:
            owners = _UNTRACKED_OWNERS[key]
            owners.discard(owner)
            by = _TRACKED_WEIGHTS.get(key)
            if by is not None:
                by.pop(owner, None)
            if not owners:
                del _UNTRACKED_OWNERS[key]
                _UNTRACKED_WEIGHTS.pop(key, None)
                _TRACKED_WEIGHTS.pop(key, None)
                _STREAMED_TRACKED.pop(key, None)
                _STREAMED_CAP.pop(key, None)


def _deduct_locked(nbytes: float, key: object) -> None:
    if nbytes > 0 and key in _UNTRACKED_WEIGHTS:
        _UNTRACKED_WEIGHTS[key] = max(0.0, _UNTRACKED_WEIGHTS[key] - float(nbytes))


def deduct_untracked_weights(nbytes: float, key: object) -> None:
    """Shrink key's untracked weight registration by nbytes and close build credit."""
    if key is None:
        return
    with _UNTRACKED_LOCK:
        _end_build_credit_locked(key)
        _deduct_locked(nbytes, key)


def add_untracked_weights(nbytes: float, key: object) -> None:
    """Grow an existing key's untracked weight registration by nbytes."""
    if key is None or nbytes <= 0:
        return
    with _UNTRACKED_LOCK:
        if key in _UNTRACKED_WEIGHTS:
            _UNTRACKED_WEIGHTS[key] += float(nbytes)


def tracked_weight_bytes() -> float:
    """Loaded model weights tracked by MLX's active memory counter."""
    with _UNTRACKED_LOCK:
        return float(
            sum(sum(by.values()) for by in _TRACKED_WEIGHTS.values())
        )


def add_tracked_weight_bytes(
    nbytes: float, key: object, owner: object | None = None
) -> None:
    """Add MLX-tracked weight bytes created after initial load."""
    if key is None or nbytes <= 0:
        return
    if owner is None:
        owner = untracked_weights_owner()
    with _UNTRACKED_LOCK:
        by = _TRACKED_WEIGHTS.get(key)
        if by is not None and owner in by:
            by[owner] += float(nbytes)


def release_tracked_weight_bytes(
    nbytes: float, key: object, owner: object | None = None
) -> None:
    """Subtract MLX-tracked weight bytes freed after initial load."""
    if key is None or nbytes <= 0:
        return
    if owner is None:
        owner = untracked_weights_owner()
    with _UNTRACKED_LOCK:
        by = _TRACKED_WEIGHTS.get(key)
        if by is not None and owner in by:
            by[owner] = max(0.0, by[owner] - float(nbytes))


def untracked_weight_bytes() -> float:
    with _UNTRACKED_LOCK:
        return sum(_UNTRACKED_WEIGHTS.values())


def untracked_weight_bytes_excluding(owners) -> float:
    """Total untracked weight bytes excluding keys owned solely by owners."""
    owner_set = set(owners) if owners else set()
    if not owner_set:
        return untracked_weight_bytes()
    with _UNTRACKED_LOCK:
        total = 0.0
        for key, n in _UNTRACKED_WEIGHTS.items():
            ks = _UNTRACKED_OWNERS.get(key)
            if ks and ks <= owner_set:
                continue
            total += n
        return total


def untracked_weight_bytes_for(key: object) -> float:
    with _UNTRACKED_LOCK:
        return _UNTRACKED_WEIGHTS.get(key, 0.0)


def untracked_weight_bytes_of(owner: object) -> tuple[float, float]:
    """Return (sole_bytes, held_bytes) for owner."""
    return untracked_weight_bytes_of_owners((owner,))


def untracked_weight_bytes_of_owners(owners) -> tuple[float, float]:
    """Return (sole_bytes, held_bytes) across owners."""
    owner_set = set(owners)
    if not owner_set:
        return 0.0, 0.0
    sole = held = 0.0
    with _UNTRACKED_LOCK:
        for key, ks in _UNTRACKED_OWNERS.items():
            if ks & owner_set:
                n = _UNTRACKED_WEIGHTS.get(key, 0.0)
                held += n
                if ks <= owner_set:
                    sole += n
    return sole, held


def untracked_sheddable_groups(owners) -> list[tuple[frozenset, float]]:
    """Connected owner groups inside owners sharing untracked weight keys."""
    owner_set = set(owners)
    if len(owner_set) < 2:
        return []
    shared_keys: list[tuple[frozenset, float]] = []
    with _UNTRACKED_LOCK:
        for key, ks in _UNTRACKED_OWNERS.items():
            if len(ks) > 1 and ks <= owner_set:
                n = _UNTRACKED_WEIGHTS.get(key, 0.0)
                if n > 0:
                    shared_keys.append((frozenset(ks), float(n)))
    if not shared_keys:
        return []
    groups: list[tuple[set, float]] = []
    for ks, n in shared_keys:
        merged_owners = set(ks)
        merged_bytes = n
        keep: list[tuple[set, float]] = []
        for g_owners, g_bytes in groups:
            if g_owners & merged_owners:
                merged_owners |= g_owners
                merged_bytes += g_bytes
            else:
                keep.append((g_owners, g_bytes))
        keep.append((merged_owners, merged_bytes))
        groups = keep
    return [(frozenset(g), b) for g, b in groups]


def _note_streamed_locked(
    nbytes: float,
    key: object,
    source: str,
    cap: float | None,
    window: bool = True,
) -> None:
    _STREAMED_TRACKED.setdefault(key, {}).setdefault(source, float(nbytes))
    if cap is not None:
        _STREAMED_CAP[key] = max(_STREAMED_CAP.get(key, 0.0), float(cap))
    owner = untracked_weights_owner()
    if window and owner is not None:
        _UNTRACKED_OWNERS.setdefault(key, set()).add(owner)


def note_streamed_tracked_bytes(
    nbytes: float,
    key: object = None,
    source: str = "experts",
    cap: float | None = None,
) -> None:
    """Credit source's streamed bytes for key and end key's build credit."""
    if key is None or nbytes <= 0:
        return
    with _UNTRACKED_LOCK:
        _note_streamed_locked(nbytes, key, source, cap)
        _end_build_credit_locked(key)


def credit_streamed(
    key: object,
    nbytes: float,
    tracked: float,
    source: str,
    prior: float = 0.0,
    window: bool = True,
) -> float:
    """Account nbytes of streamed source across tracked and untracked registries."""
    credit = min(float(nbytes), max(0.0, float(tracked) - prior))
    with _UNTRACKED_LOCK:
        if key is not None:
            if credit > 0:
                _note_streamed_locked(credit, key, source, tracked, window)
            _deduct_locked(float(nbytes) - credit, key)
        for owner in _build_owners_locked(key, window):
            active0, cap = _BUILD_CREDIT[owner]
            _BUILD_CREDIT[owner] = (active0, max(0.0, cap - float(nbytes)))
    return credit


def end_build_credit(key: object, window: bool = True) -> None:
    """Close open build credit for key's owners and optionally the open window."""
    with _UNTRACKED_LOCK:
        _end_build_credit_locked(key, window)


def release_streamed_tracked_bytes(
    nbytes: float, key: object, source: str = "experts"
) -> None:
    """Reduce streamed tracked credit and cap when MLX drops tracked buffers."""
    if nbytes <= 0:
        return
    with _UNTRACKED_LOCK:
        if key is None:
            _end_build_credit_locked(None)
            return
        if key in _STREAMED_CAP:
            _STREAMED_CAP[key] = max(0.0, _STREAMED_CAP[key] - float(nbytes))
        sources = _STREAMED_TRACKED.get(key)
        if sources and source in sources:
            sources[source] -= min(float(nbytes), sources[source])
        by = _TRACKED_WEIGHTS.get(key)
        if by:
            left = float(nbytes)
            owner = untracked_weights_owner()
            for o in sorted(by, key=lambda item: item is not owner):
                took = min(left, by[o])
                by[o] -= took
                left -= took
                if left <= 0:
                    break


def note_build_credit(owner: object, streamed_bytes: float) -> None:
    if owner is None or streamed_bytes <= 0:
        return
    try:
        import mlx.core as mx

        active = float(mx.get_active_memory())
    except Exception:
        return
    with _UNTRACKED_LOCK:
        _BUILD_CREDIT[owner] = (active, float(streamed_bytes))


def add_build_credit(
    owner: object, nbytes: float, active0: float | None = None
) -> None:
    if owner is None or nbytes <= 0:
        return
    if active0 is None:
        try:
            import mlx.core as mx

            active0 = float(mx.get_active_memory())
        except Exception:
            return
    with _UNTRACKED_LOCK:
        start, cap = _BUILD_CREDIT.get(owner, (float(active0), 0.0))
        _BUILD_CREDIT[owner] = (start, cap + float(nbytes))


def _build_owners_locked(key: object, window: bool = True) -> list:
    owners: set[object] = set(_UNTRACKED_OWNERS.get(key, ()))
    owner = untracked_weights_owner()
    if window and owner is not None:
        owners.add(owner)
    return [o for o in owners if o in _BUILD_CREDIT]


def _end_build_credit_locked(key: object, window: bool = True) -> None:
    for owner in _build_owners_locked(key, window):
        _BUILD_CREDIT.pop(owner, None)


def _build_credit_locked(active: float) -> float:
    total = 0.0
    for owner, (active0, cap) in _BUILD_CREDIT.items():
        untracked = sum(
            _UNTRACKED_WEIGHTS.get(k, 0.0)
            for k, o in _UNTRACKED_OWNERS.items()
            if owner in o
        )
        total += min(cap, max(0.0, active - active0) + untracked)
    return total


def build_credit_bytes() -> float:
    try:
        import mlx.core as mx

        active = float(mx.get_active_memory())
    except Exception:
        return 0.0
    with _UNTRACKED_LOCK:
        return _build_credit_locked(active)


def streamed_tracked_bytes() -> float:
    with _UNTRACKED_LOCK:
        total = 0.0
        for key, sources in _STREAMED_TRACKED.items():
            s = sum(sources.values())
            cap = _STREAMED_CAP.get(key)
            total += s if cap is None else min(s, cap)
        return total


def own_wired_bytes() -> float | None:
    """Bytes this process plans as wired: active + cache + untracked - streamed."""
    try:
        import mlx.core as mx

        active = float(mx.get_active_memory())
        cache = float(mx.get_cache_memory())
    except Exception:
        return None
    return active + cache + untracked_weight_bytes() - streamed_tracked_bytes()


def macos_headroom_bytes(m: float | None = None) -> float | None:
    """Measured free room under the macOS GPU limit (or startup wired cap).

    Unlike legacy ``headroom_bytes()``, held tables (``table_hold``) and open
    build credit are NOT added back as free room: held tables count as in-use
    memory until Step c actually drops them.

    - ``m=None`` (default): honors ``margin()`` (0 on default limits; tight
      raised-limit margin or explicit ``GMLX_GOV_MARGIN`` when set) for chunk
      sizing and reclaim escalation.
    - ``m=0.0``: true free room under the real macOS GPU limit (used before
      pausing or failing a request).
    """
    import mlx.core as mx

    try:
        if cap_applies():
            base = wired_cap_bytes(m=m)
        else:
            ws = macos_gpu_limit_bytes()
            base = None if ws is None else ceiling_bytes(ws, m=m)
        cache = float(mx.get_cache_memory())
        active = float(mx.get_active_memory())
    except Exception:
        return None
    if base is None:
        return None
    return (
        base
        - untracked_weight_bytes()
        + streamed_tracked_bytes()
        - active
        - cache
    )


def headroom_bytes(m: float | None = None) -> float | None:
    """Estimated live free working set."""
    import mlx.core as mx

    try:
        if cap_applies():
            base = wired_cap_bytes(m=m)
            cache = float(mx.get_cache_memory())
        else:
            base = working_set_bytes()
            cache = 0.0
        active = float(mx.get_active_memory())
    except Exception:
        return None
    if base is None:
        return None
    with _UNTRACKED_LOCK:
        build = _build_credit_locked(active)
    from gmlx.stream.table_hold import reclaimable_bytes as _table_reclaimable

    return (
        base
        - untracked_weight_bytes()
        + streamed_tracked_bytes()
        + _table_reclaimable()
        + build
        - active
        - cache
    )


def split_headroom_bytes(m: float | None = None) -> float | None:
    """Minimum of local headroom_bytes and any bound split followers' headroom."""
    from gmlx.memory.reclaim import floor as cluster_floor

    return cluster_floor(headroom_bytes() if m is None else headroom_bytes(m))
