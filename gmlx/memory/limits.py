"""Sole owner of MLX's wired, memory, and buffer-cache process limits.

Every owned gmlx call to ``mx.set_wired_limit``, ``mx.set_memory_limit``,
and ``mx.set_cache_limit`` goes through this module. A single front door
installed on ``mx.set_wired_limit`` intercepts vendored and third-party
callers (such as mlx-vlm and mlx-audio) so pins, zero holds, caps, and
overlapping raises all resolve consistently.

Resolution rules:
- wired_limit:
  1. Any permanent pin (``pin_wired``) or active zero hold
     (``wired_limit_held``) forces 0.
  2. Otherwise take max(active keyed raise holds, outside asks) and clamp
     to ``ceiling.wired_cap_bytes()`` when ``install_wired_cap`` is active.
  3. With no holds and no outside asks, restore 0.
- memory_limit:
  Plain ``set`` holds (or an external write detected via
  ``mx.get_memory_limit()``) set the baseline (newest wins). Active ``raise``
  holds raise the baseline via max(baseline, active raises), and active
  ``cap`` / ``lower`` holds cap the result via min(result, active caps).
  Releasing a holder recomputes from remaining holds or restores MLX's
  default limit when none remain.
- cache_limit:
  Resolved limit is min(newest base ``set`` hold or MLX base, all active
  ``lower`` holds), where 0 is a valid minimum. Releasing any holder
  recomputes the minimum over remaining holds.
"""

from __future__ import annotations

import _thread
import contextlib
import importlib
import logging
import os
import sys
import threading

import mlx.core as mx

from gmlx.upstream.patching import link, under, wrapped_with

from . import ceiling as _ceiling

_log = logging.getLogger(__name__)


class _GivenBack(_thread.RLock):
    """Reentrant lock that releases if CPython 3.14 raises an interrupt in __enter__."""

    def __enter__(self):
        try:
            return self.acquire()
        except BaseException:
            try:
                self.release()
            except RuntimeError:
                pass
            raise


def _lock():
    return threading.RLock() if sys.version_info < (3, 14) else _GivenBack()


LIMIT_LOCK = _lock()
_HOLD_LOCK = _lock()

_FRONT_DOOR = "_kq_limits_front_door"
_TRACKED_FLAG = "_kq_tracked"
_OUTSIDE = object()

# ---- wired limit state (under _HOLD_LOCK) -----------------------------------

_PINNED = False
_CAPPED = False
_HOLDS = 0
_CLAMP_LOGGED = False
_ANNOUNCE = False

# Keyed raise holds: list of (key, holder_name, limit_bytes), oldest first.
_WIRED_RAISES: list[tuple[object, str, int]] = []
# Outside calls through the front door: thread_id -> list of (prev, asked, holder).
_OUTSIDE_STACKS: dict[int, list[tuple[int, int, str]]] = {}
# Last wired limit sent to MLX and its holder name.
_LIMIT_NOW = 0
_WIRED_HOLDER_NOW: str | None = None
# Base wired limit observed from MLX before gmlx raised it (restored when all
# raises release unless pinned).
_WIRED_BASE = 0
# Pending un-held target recorded while a zero hold is active (for view/tests).
_WANT = 0
_WANT_BY: str | None = None
# Guard against re-entry through an older front door wrapped by a test spy.
_WIRED_APPLYING = False


def _say(msg: str) -> None:
    if _ANNOUNCE:
        print(msg)
    else:
        from gmlx.load import loadlog

        loadlog.info(msg)


def _wired_down():
    """Return the underlying MLX wired-limit setter beneath our front door."""
    return under(mx.set_wired_limit, _FRONT_DOOR)


def _compute_wired_target() -> tuple[int, str | None, int, str | None]:
    """Return (effective_limit, effective_holder, raw_asked, raw_holder)."""
    best_raw = 0
    best_holder: str | None = None
    for _key, holder, val in _WIRED_RAISES:
        if val >= best_raw and val > 0:
            best_raw = val
            best_holder = holder
    for stack in _OUTSIDE_STACKS.values():
        if stack:
            _prev, val, holder = stack[-1]
            if val >= best_raw and val > 0:
                best_raw = val
                best_holder = holder
    if _PINNED:
        return 0, "pin", best_raw, best_holder
    if _HOLDS > 0:
        return 0, "hold", best_raw, best_holder
    if _WIRED_BASE > best_raw:
        eff = _WIRED_BASE
        eff_holder = None
    else:
        eff = best_raw
        eff_holder = best_holder if eff > 0 else None
    if _CAPPED and eff > 0:
        cap = _ceiling.wired_cap_bytes()
        if cap is not None and eff > int(cap):
            global _CLAMP_LOGGED
            if not _CLAMP_LOGGED:
                _CLAMP_LOGGED = True
                _say(
                    f"[memory] wired limit {eff / 1e9:.1f} GB asked, "
                    f"set to the wired cap {cap / 1e9:.1f} GB"
                )
            eff = max(0, int(cap))
            if eff == 0:
                eff_holder = None
    return eff, eff_holder, best_raw, best_holder


def _apply_wired_locked(down=None, *, force: bool = False) -> int:
    """Apply resolved wired limit to MLX under _HOLD_LOCK. Returns previous limit."""
    global _LIMIT_NOW, _WIRED_HOLDER_NOW, _WANT, _WANT_BY, _WIRED_APPLYING
    eff, eff_holder, raw, raw_holder = _compute_wired_target()
    _WANT = raw
    _WANT_BY = raw_holder
    prev = _LIMIT_NOW
    if not force and eff == _LIMIT_NOW:
        _WIRED_HOLDER_NOW = eff_holder
        return prev
    fn = _wired_down() if down is None else down
    _WIRED_APPLYING = True
    try:
        mlx_prev = fn(eff)
    finally:
        _WIRED_APPLYING = False
    _LIMIT_NOW = eff
    _WIRED_HOLDER_NOW = eff_holder
    try:
        return int(mlx_prev or 0)
    except (TypeError, ValueError):
        return prev


def _pop_outside_match_locked(value: int, tid: int) -> bool:
    """Match an outside put-back of ``value`` against an open raise stack."""
    stack = _OUTSIDE_STACKS.get(tid)
    if stack:
        if value == 0:
            _OUTSIDE_STACKS.pop(tid, None)
            return True
        for i in range(len(stack) - 1, -1, -1):
            if stack[i][0] == value:
                del stack[i]
                if not stack:
                    _OUTSIDE_STACKS.pop(tid, None)
                return True
    # Cross-thread put-back (e.g. generator collected on another thread):
    # only match live threads when lowering to 0, or match finished threads
    # whose stack entries can only be put back cross-thread. Never pop another
    # live thread's non-zero entry on an entering thread's raise ask.
    if not _OUTSIDE_STACKS:
        return False
    live_tids = None if value == 0 else {t.ident for t in threading.enumerate()}
    for other_tid, ostack in list(_OUTSIDE_STACKS.items()):
        if other_tid == tid:
            continue
        if live_tids is not None and other_tid in live_tids:
            continue
        for i in range(len(ostack) - 1, -1, -1):
            if ostack[i][0] == value:
                del ostack[i]
                if not ostack:
                    _OUTSIDE_STACKS.pop(other_tid, None)
                return True
    return False


def _outside_wired_ask(limit, down) -> int:
    """Front door for external/vendored calls to ``mx.set_wired_limit``."""
    global _WIRED_BASE
    try:
        value = max(0, int(limit))
    except (TypeError, ValueError):
        value = 0
    tid = threading.get_ident()
    with _HOLD_LOCK:
        if _WIRED_APPLYING:
            return down(limit)
        if _PINNED:
            return 0
        # Value returned to the caller matches what the caller believes stood
        # before its ask (effective limit, or raw pending target during hold).
        prev_for_caller = _WANT if _HOLDS > 0 else _LIMIT_NOW
        matched = _pop_outside_match_locked(value, tid)
        if not matched and value > 0:
            _OUTSIDE_STACKS.setdefault(tid, []).append(
                (prev_for_caller, value, "external")
            )
        if value == 0 and not _OUTSIDE_STACKS and not _WIRED_RAISES:
            _WIRED_BASE = 0
        _apply_wired_locked(down=down)
        return prev_for_caller


def cover_outside_asks() -> None:
    """Install the single front door on ``mx.set_wired_limit``. Idempotent."""
    with _HOLD_LOCK:
        cur = mx.set_wired_limit
        if wrapped_with(cur, _FRONT_DOOR):
            return

        def set_wired_limit(limit, *_a, **_k):
            return _outside_wired_ask(limit, cur)

        door = link(set_wired_limit, cur, _FRONT_DOOR)
        door.__dict__[_TRACKED_FLAG] = True
        if _PINNED:
            door.__dict__["_kq_no_sweep"] = True
        if _CAPPED:
            door.__dict__["_kq_wired_cap"] = True
        mx.set_wired_limit = door


def track_wired_limit() -> None:
    """Compat entry point installing the wired-limit front door."""
    cover_outside_asks()


def wired_limit_raised() -> bool:
    """Whether MLX currently holds a wired limit above 0."""
    return _LIMIT_NOW > 0 and not _HOLDS and not _PINNED


def wired_pinned() -> bool:
    """Whether the wired limit is permanently pinned at 0."""
    return _PINNED


def wired_capped() -> bool:
    """Whether the wired cap clamp is active."""
    return _CAPPED


def hold_wired_limit(key: object, limit: int, holder: str | None = None) -> int:
    """Add or update a keyed raise hold on the wired limit.

    Returns the previous wired limit in force (or 0 when pinned).
    """
    global _WIRED_BASE
    value = max(0, int(limit))
    label = str(key) if holder is None else holder
    cover_outside_asks()
    with _HOLD_LOCK:
        if _PINNED:
            return 0
        was_idle = not _WIRED_RAISES and not _OUTSIDE_STACKS and _HOLDS == 0
        prev_before = _WANT if _HOLDS > 0 else _LIMIT_NOW
        old = list(_WIRED_RAISES)
        _WIRED_RAISES[:] = [entry for entry in _WIRED_RAISES if entry[0] != key]
        if value > 0:
            _WIRED_RAISES.append((key, label, value))
        try:
            mlx_prev = _apply_wired_locked(force=was_idle and value > 0)
            if was_idle and mlx_prev > 0 and _WIRED_BASE == 0:
                _WIRED_BASE = mlx_prev
                if mlx_prev > _LIMIT_NOW:
                    _apply_wired_locked()
        except BaseException:
            _WIRED_RAISES[:] = old
            with contextlib.suppress(Exception):
                _apply_wired_locked()
            raise
        return mlx_prev if was_idle else prev_before


def release_wired_limit(key: object) -> bool:
    """Release a keyed raise hold on the wired limit."""
    cover_outside_asks()
    with _HOLD_LOCK:
        before = len(_WIRED_RAISES)
        _WIRED_RAISES[:] = [entry for entry in _WIRED_RAISES if entry[0] != key]
        if len(_WIRED_RAISES) == before:
            return False
        _apply_wired_locked()
        return True


@contextlib.contextmanager
def wired_limit_raise(limit: int, holder: str = "generation"):
    """Context manager raising the wired limit under a unique key."""
    key = object()
    hold_wired_limit(key, limit, holder=holder)
    try:
        yield
    finally:
        release_wired_limit(key)


@contextlib.contextmanager
def cpu_wired_limit(streams=None):
    """Wired limit context on CPU device: no limit, exit synchronize only."""
    try:
        yield
    finally:
        if streams is not None:
            for s in streams:
                mx.synchronize(s)
        else:
            mx.synchronize()


@contextlib.contextmanager
def wired_limit_held():
    """Hold the MLX wired limit at 0 for the block, then restore resolved limit."""
    global _HOLDS, _WANT, _WANT_BY, _WIRED_HOLDER_NOW
    cover_outside_asks()
    started = False
    with _HOLD_LOCK:
        if not _PINNED:
            if _HOLDS == 0:
                try:
                    _HOLDS = 1
                    started = True
                    prev = _apply_wired_locked(force=True)
                    if prev > 0 and not _WIRED_RAISES and not _OUTSIDE_STACKS:
                        _OUTSIDE_STACKS.setdefault(
                            threading.get_ident(), []
                        ).append((0, prev, "external"))
                        _WANT = prev
                        _WANT_BY = "external"
                except Exception:
                    _HOLDS = 0
                    started = False
                except BaseException:
                    _HOLDS = 0
                    started = False
                    with contextlib.suppress(Exception):
                        _apply_wired_locked(force=True)
                    raise
            else:
                _HOLDS += 1
                started = True
    if not started:
        yield
        return
    try:
        yield
    finally:
        with _HOLD_LOCK:
            if _HOLDS > 0:
                _HOLDS -= 1
            if _HOLDS == 0 and not _PINNED:
                try:
                    _apply_wired_locked(force=True)
                except BaseException:
                    _WIRED_HOLDER_NOW = None
                    raise


def install_wired_cap(announce: bool = False) -> None:
    """Clamp wired limit asks to wired_cap_bytes and hold memory limit at cap."""
    global _ANNOUNCE, _CAPPED
    if announce:
        _ANNOUNCE = True
    cover_outside_asks()
    with _HOLD_LOCK:
        if _CAPPED or _PINNED:
            return
        cap = _ceiling.wired_cap_bytes()
        if cap is None:
            return
        _CAPPED = True
        mx.set_wired_limit.__dict__["_kq_wired_cap"] = True
        if _LIMIT_NOW > 0:
            _apply_wired_locked()
    _limit_memory_to_cap(cap)


def _limit_memory_to_cap(cap: float) -> None:
    if _PINNED:
        return
    ws = _ceiling.working_set_bytes() or 0.0
    why = (
        f"working set {ws / 1e9:.1f} GB, or "
        f"RAM less the reserve and the "
        f"{_ceiling.priced_outside_wired_bytes() / 1e9:.1f} GB wired outside "
        f"the server, whichever is lower"
    )
    if cap <= 0:
        print(
            f"[memory] warning: wired cap 0 GB ({why}): the MLX memory "
            "limit stays at its default",
            file=sys.stderr,
        )
        return
    try:
        prev = hold("memory", "wired_cap", int(cap), "cap", holder="wired_cap")
    except Exception:
        _log.warning(
            "[memory] set_memory_limit failed; the MLX memory "
            "limit stays at its default",
            exc_info=True,
        )
        return
    if _PINNED:
        release("memory", "wired_cap")
        return
    _say(
        f"[memory] wired cap {cap / 1e9:.1f} GB ({why}): "
        f"mx.set_wired_limit clamped to it, MLX memory limit "
        f"{int(cap) / 1e9:.1f} GB (was {prev / 1e9:.1f} GB)"
    )


def _restore_mlx_memory_limit() -> None:
    """Release the wired_cap memory-limit hold."""
    release("memory", "wired_cap")


def note_untracked_tables(names, nbytes: float) -> None:
    """Log the wired and memory limits left after an untracked-table load."""
    from gmlx.load import loadlog

    try:
        limit = f"{int(mx.get_memory_limit()) / 1e9:.1f} GB"
    except Exception:
        limit = "unread"
    if _PINNED:
        wired = "the wired limit is pinned at 0"
    elif _CAPPED:
        cap = _ceiling.wired_cap_bytes() or 0.0
        wired = f"mx.set_wired_limit clamped to the wired cap {cap / 1e9:.1f} GB"
    else:
        wired = "mx.set_wired_limit unclamped"
    loadlog.note(
        f"[memory] {', '.join(names)} untracked, "
        f"{nbytes / 1e9:.1f} GB: {wired}, MLX memory limit {limit}"
    )


def pin_wired() -> bool:
    """Permanently pin the wired limit at 0 for streaming models.

    Returns True when this call installed the pin, False if already pinned.
    """
    global _PINNED, _LIMIT_NOW, _WIRED_HOLDER_NOW, _WIRED_BASE, _WIRED_APPLYING
    cover_outside_asks()
    prev = 0
    with _HOLD_LOCK:
        if _PINNED:
            return False
        _PINNED = True
        _WIRED_BASE = 0
        mx.set_wired_limit.__dict__["_kq_no_sweep"] = True
        if _HOLDS > 0 and _LIMIT_NOW == 0:
            prev = 0
        else:
            _WIRED_APPLYING = True
            try:
                prev = int(_wired_down()(0) or 0)
            except Exception:
                prev = _LIMIT_NOW
            finally:
                _WIRED_APPLYING = False
        _LIMIT_NOW = 0
        _WIRED_HOLDER_NOW = "pin"
    if prev:
        print(
            f"[stream] wired limit lowered from {prev / 1e9:.1f} GB to 0: "
            "a raised limit wires every live buffer, zero-copy views included"
        )
    _restore_mlx_memory_limit()

    @contextlib.contextmanager
    def _quiet_wired_limit(model, streams=None):
        try:
            yield
        finally:
            if streams is not None:
                for s in streams:
                    mx.synchronize(s)
            else:
                mx.synchronize()

    _quiet_wired_limit._kq_no_sweep = True
    for mod_name in ("gmlx._vendor.mlx_lm.generate", "gmlx._vendor.mlx_lm.utils"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "wired_limit"):
            mod.wired_limit = _quiet_wired_limit
    return True


def _neutralize_wired_limit_sweep() -> None:
    """Compat alias for pin_wired()."""
    pin_wired()


def install_wired_limit_warn_once() -> None:
    """Replace mlx-lm's wired_limit context with a warn-once keyed raise."""
    from mlx.utils import tree_reduce

    from gmlx.device import cpu_default_device

    state = {"warned": False}

    @contextlib.contextmanager
    def _warn_once_wired_limit(model, streams=None):
        if not mx.metal.is_available():
            yield
            return
        if cpu_default_device():
            with cpu_wired_limit(streams):
                yield
            return
        model_bytes = tree_reduce(
            lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
            model,
            0,
        )
        max_rec = _ceiling.working_set_bytes()
        if max_rec is None:
            yield
            return
        max_rec_size = int(max_rec)
        if model_bytes > 0.9 * max_rec_size and not state["warned"]:
            state["warned"] = True
            model_mb = model_bytes // 2**20
            max_rec_mb = max_rec_size // 2**20
            print(
                f"[WARNING] Generating with a model that requires {model_mb} "
                f"MB which is close to the maximum recommended size of "
                f"{max_rec_mb} MB. This can be slow. See the documentation "
                "for possible work-arounds: "
                "https://github.com/ml-explore/mlx-lm/tree/main#large-models"
            )
        key = object()
        hold_wired_limit(key, max_rec_size, holder="generation")
        try:
            yield
        finally:
            try:
                if streams is not None:
                    for s in streams:
                        mx.synchronize(s)
                else:
                    mx.synchronize()
            finally:
                release_wired_limit(key)

    _warn_once_wired_limit._kq_warn_once = True
    for mod_name in ("gmlx._vendor.mlx_lm.generate", "gmlx._vendor.mlx_lm.utils"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "wired_limit", None)
        if fn is None or wrapped_with(fn, "_kq_no_sweep") or wrapped_with(
            fn, "_kq_warn_once"
        ):
            continue
        mod.wired_limit = _warn_once_wired_limit


def configure_cpu_device() -> None:
    """Switch MLX default device to CPU and no-op mlx-lm's wired_limit."""
    mx.set_default_device(mx.cpu)
    os.environ.setdefault("GMLX_FUSED_GDN", "0")

    @contextlib.contextmanager
    def _wired_noop(model, streams=None):
        yield

    _wired_noop._kq_no_sweep = True
    for mod_name in ("gmlx._vendor.mlx_lm.generate", "gmlx._vendor.mlx_lm.utils"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "wired_limit"):
            mod.wired_limit = _wired_noop
    print("[device] cpu (mmap-streamed weights; fused-GDN Metal patch off)")


# ---- memory and cache limit holds (under LIMIT_LOCK) ------------------------

# kind -> list of (key, holder, how, limit_bytes), oldest first.
_HELD: dict[str, list[tuple[object, str | None, str, int]]] = {
    "memory": [],
    "cache": [],
}
# kind -> MLX's original limit before the first hold (None until observed).
_BASE: dict[str, int | None] = {"memory": None, "cache": None}
# kind -> last value this module gave MLX (None when no hold is applied).
_GIVEN: dict[str, int | None] = {"memory": None, "cache": None}
# kind -> holder name of the limit currently in force (None when MLX base).
_HOLDER_NOW: dict[str, str | None] = {"memory": None, "cache": None}
# kind -> 0 idle, 1 settling, 2 re-entered during MLX call (must re-resolve).
_SETTLING: dict[str, int] = {"memory": 0, "cache": 0}


def _mlx_setter(kind: str):
    return mx.set_memory_limit if kind == "memory" else mx.set_cache_limit


def _resolve_memory_locked() -> tuple[int | None, str | None]:
    """Raise-vs-cap resolution for memory_limit.

    Newest 'set' hold (or MLX base) establishes the baseline; active 'raise'
    holds raise it to max(baseline, raises); active 'cap'/'lower' holds cap
    the result to min(value, caps).
    """
    entries = _HELD["memory"]
    if not entries:
        return _BASE["memory"], None
    val: int | None = _BASE["memory"]
    holder_out: str | None = None
    for _key, holder, how, limit in entries:
        if how == "set":
            val = limit
            holder_out = holder
    for _key, holder, how, limit in entries:
        if how == "raise":
            if val is None or limit > val:
                val = limit
                holder_out = holder
    for _key, holder, how, limit in entries:
        if how in ("cap", "lower"):
            if val is None or limit < val:
                val = limit
                holder_out = holder
    return val, holder_out


def _resolve_cache_locked() -> tuple[int | None, str | None]:
    """Cache limit: min(newest base 'set' hold or MLX base, all active 'lower' holds)."""
    entries = _HELD["cache"]
    if not entries:
        return _BASE["cache"], None
    best_val: int | None = _BASE["cache"]
    best_holder: str | None = None
    # Newest "set" hold establishes the base limit.
    for _key, holder, how, limit in entries:
        if how == "set":
            best_val = limit
            best_holder = holder
    # Every active "lower" hold caps the resolved limit to its minimum.
    for _key, holder, how, limit in entries:
        if how == "lower":
            if best_val is None or limit < best_val:
                best_val = limit
                best_holder = holder
    return best_val, best_holder


def _resolve_locked(kind: str) -> tuple[int | None, str | None]:
    if kind == "memory":
        return _resolve_memory_locked()
    return _resolve_cache_locked()


def _detect_external_memory_write_locked() -> None:
    """Detect if external code changed mx.get_memory_limit() outside limits.py."""
    if _SETTLING["memory"] > 0:
        return
    given = _GIVEN["memory"]
    try:
        cur = int(mx.get_memory_limit())
    except Exception:
        return
    if given is None:
        if _BASE["memory"] is not None and cur != _BASE["memory"]:
            _BASE["memory"] = cur
        return
    if cur != given:
        # External code wrote a new memory limit on top of our holds.
        _HELD["memory"][:] = [e for e in _HELD["memory"] if e[0] is not _OUTSIDE]
        _HELD["memory"].append((_OUTSIDE, None, "set", cur))
        _GIVEN["memory"] = cur
        _HOLDER_NOW["memory"] = None


def _apply_kind_locked(
    kind: str, *, force: bool = False, from_idle: bool = False
) -> int:
    """Apply resolved limit for memory or cache under LIMIT_LOCK.

    Handles re-entrant release/hold calls triggered by GC inside MLX's setter.
    Returns the previous limit reported by MLX (or current known limit).
    """
    if _SETTLING[kind] > 0:
        _SETTLING[kind] = 2
        return int(_GIVEN[kind] or _BASE[kind] or 0)
    setter = _mlx_setter(kind)
    prev_out = int(_GIVEN[kind] or _BASE[kind] or 0)
    first_call = True
    _SETTLING[kind] = 1
    try:
        while True:
            _SETTLING[kind] = 1
            target, holder = _resolve_locked(kind)
            if target is None:
                _HOLDER_NOW[kind] = None
                if not _HELD[kind]:
                    _GIVEN[kind] = None
                return prev_out
            if _BASE[kind] is None and kind == "memory":
                with contextlib.suppress(Exception):
                    _BASE["memory"] = int(mx.get_memory_limit())
            if not force and _GIVEN[kind] == target and _BASE[kind] is not None:
                _HOLDER_NOW[kind] = holder
                if not _HELD[kind]:
                    _GIVEN[kind] = None
                if _SETTLING[kind] == 1:
                    return prev_out
                continue
            force = False
            was_from_idle, from_idle = from_idle, False
            raw_prev = setter(int(target))
            prev = int(raw_prev) if raw_prev is not None else prev_out
            if first_call:
                prev_out = prev
                first_call = False
            if raw_prev is not None:
                if _BASE[kind] is None or (
                    kind == "cache"
                    and was_from_idle
                    and prev != _BASE["cache"]
                ):
                    _BASE[kind] = prev
                    # Re-evaluate cache 'lower' holds against the newly learned base:
                    # a lower hold above MLX's own base must not raise it.
                    if kind == "cache" and prev < target:
                        re_target, re_holder = _resolve_locked(kind)
                        if re_target is not None and re_target != target:
                            setter(int(re_target))
                            target, holder = re_target, re_holder
                elif (
                    kind == "cache"
                    and _GIVEN["cache"] is not None
                    and prev != _GIVEN["cache"]
                ):
                    # External code modified cache limit between our calls: preserve
                    # it as an outside base hold and re-resolve against active lowers.
                    _HELD["cache"][:] = [
                        e for e in _HELD["cache"] if e[0] is not _OUTSIDE
                    ]
                    _HELD["cache"].append((_OUTSIDE, None, "set", prev))
                    _GIVEN["cache"] = target
                    re_target, re_holder = _resolve_locked("cache")
                    if re_target is not None and re_target != target:
                        setter(int(re_target))
                        target, holder = re_target, re_holder
            _GIVEN[kind] = None if not _HELD[kind] else int(target)
            _HOLDER_NOW[kind] = holder
            if _SETTLING[kind] == 1:
                return prev_out
    finally:
        _SETTLING[kind] = 0


def hold(
    kind: str,
    key: object,
    limit: int,
    how: str = "set",
    *,
    holder: str | None = None,
) -> int:
    """Register or update a hold on ``memory`` or ``cache`` limit."""
    if kind not in ("memory", "cache"):
        raise ValueError(f"unsupported limit kind: {kind!r}")
    if how not in ("set", "lower", "cap", "raise"):
        raise ValueError(f"unsupported hold mode: {how!r}")
    if limit is None or isinstance(limit, bool):
        raise TypeError(f"limit must be an int, got {type(limit).__name__}")
    val = max(0, int(limit))
    label = str(key) if holder is None else holder
    with LIMIT_LOCK:
        if kind == "memory":
            _detect_external_memory_write_locked()
        old_held = list(_HELD[kind])
        from_idle = not old_held
        had_idx = next((i for i, e in enumerate(old_held) if e[0] == key), None)
        _HELD[kind][:] = [e for e in _HELD[kind] if e[0] != key]
        _HELD[kind].append((key, label, how, val))
        try:
            return _apply_kind_locked(kind, from_idle=from_idle)
        except BaseException:
            # Roll back only this key's change at its original relative slot,
            # preserving any release or addition that ran in a re-entrant callback.
            _HELD[kind][:] = [e for e in _HELD[kind] if e[0] != key]
            if had_idx is not None:
                before_keys = {e[0] for e in old_held[:had_idx]}
                slot = next(
                    (i for i, e in enumerate(_HELD[kind]) if e[0] not in before_keys),
                    len(_HELD[kind]),
                )
                _HELD[kind].insert(slot, old_held[had_idx])
            _GIVEN[kind] = None
            with contextlib.suppress(Exception):
                _apply_kind_locked(kind, force=True)
            raise


def release(kind: str, key: object) -> bool:
    """Release a hold on ``memory`` or ``cache`` limit and re-resolve."""
    if kind not in ("memory", "cache"):
        raise ValueError(f"unsupported limit kind: {kind!r}")
    with LIMIT_LOCK:
        if kind == "memory":
            _detect_external_memory_write_locked()
        before = len(_HELD[kind])
        _HELD[kind][:] = [e for e in _HELD[kind] if e[0] != key]
        if len(_HELD[kind]) == before:
            return False
        _apply_kind_locked(kind)
        return True


def update_if_top(kind: str, key: object, limit: int) -> bool:
    """Update a hold's limit only if it is still the active top hold (e.g. rearm)."""
    if kind not in ("memory", "cache"):
        raise ValueError(f"unsupported limit kind: {kind!r}")
    val = max(0, int(limit))
    with LIMIT_LOCK:
        if kind == "memory":
            _detect_external_memory_write_locked()
        entries = _HELD[kind]
        if not entries or entries[-1][0] != key:
            return False
        k, label, how, _old = entries[-1]
        entries[-1] = (k, label, how, val)
        _apply_kind_locked(kind)
        return True


def holds(kind: str, key: object) -> bool:
    """Whether ``key`` currently holds a limit entry of ``kind``."""
    if kind == "wired":
        with _HOLD_LOCK:
            return any(e[0] == key for e in _WIRED_RAISES)
    with LIMIT_LOCK:
        return any(e[0] == key for e in _HELD[kind])


def hold_cache_limit(
    key: object, limit: int, how: str = "set", *, holder: str | None = None
) -> int:
    return hold("cache", key, limit, how, holder=holder)


def release_cache_limit(key: object) -> bool:
    return release("cache", key)


def hold_memory_limit(
    key: object, limit: int, how: str = "set", *, holder: str | None = None
) -> int:
    return hold("memory", key, limit, how, holder=holder)


def release_memory_limit(key: object) -> bool:
    return release("memory", key)


def cache_limit() -> int | None:
    """Current cache limit managed by gmlx, or None while MLX default stands."""
    with LIMIT_LOCK:
        if _HOLDER_NOW["cache"] is None:
            return None
        return _GIVEN["cache"]


def own_limit(kind: str) -> int | None:
    """Recorded MLX base limit for ``memory`` or ``cache``, or None."""
    with LIMIT_LOCK:
        return _BASE[kind]


@contextlib.contextmanager
def cache_limit_scope(limit: int, how: str = "lower", *, holder: str = "scope"):
    """Context manager holding a cache limit and releasing it on exit."""
    key = object()
    hold("cache", key, limit, how, holder=holder)
    try:
        yield
    finally:
        release("cache", key)


@contextlib.contextmanager
def bounded_cache(limit: int | None = None, *, holder: str = "image_job"):
    """Lower MLX's cache limit for a block (e.g. image/video job) without clobbering others."""
    bound = (2 << 30) if limit is None else int(limit)
    key = object()
    hold("cache", key, bound, "lower", holder=holder)
    try:
        yield
    finally:
        try:
            mx.synchronize()
        finally:
            release("cache", key)


class cache_release_gate:
    """Pre-armed cache gate pinning cache limit at current fill during frees."""

    def __init__(self, stream=None):
        self._stream = stream
        self._key = None

    def __enter__(self):
        key = object()
        hold(
            "cache",
            key,
            int(mx.get_cache_memory()),
            "lower",
            holder="cache_release_gate",
        )
        self._key = key
        return self

    def __exit__(self, *exc):
        try:
            if self._stream is not None:
                mx.synchronize(self._stream)
            else:
                mx.synchronize()
        finally:
            if self._key is not None:
                release("cache", self._key)
                self._key = None
        return False


def limits_snapshot() -> dict:
    """Snapshot of wired, memory, and cache limits in force for /v1/metrics."""
    with _HOLD_LOCK:
        wired_bytes = int(_LIMIT_NOW)
        wired_holder = _WIRED_HOLDER_NOW
    with LIMIT_LOCK:
        try:
            mem_bytes: int | None = int(mx.get_memory_limit())
        except Exception:
            mem_bytes = _GIVEN["memory"]
        mem_holder = _HOLDER_NOW["memory"]
        if _GIVEN["memory"] is not None and mem_bytes != _GIVEN["memory"]:
            mem_holder = None
        cache_holder = _HOLDER_NOW["cache"]
        cache_bytes = _GIVEN["cache"] if cache_holder is not None else None
    return {
        "wired_bytes": wired_bytes,
        "wired_holder": wired_holder,
        "memory_bytes": mem_bytes,
        "memory_holder": mem_holder,
        "cache_bytes": cache_bytes,
        "cache_holder": cache_holder,
    }


def limits_view() -> dict:
    """Alias for limits_snapshot()."""
    return limits_snapshot()


def wired_state() -> dict:
    """Detailed wired-limit state for diagnostics and tests."""
    with _HOLD_LOCK:
        return {
            "bytes": int(_LIMIT_NOW),
            "holder": _WIRED_HOLDER_NOW,
            "pinned": _PINNED,
            "capped": _CAPPED,
            "holds": _HOLDS,
            "asked_bytes": _WANT if _HOLDS > 0 else None,
        }


cover_outside_asks()
