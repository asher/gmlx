"""Saved profiles of split models: how fast each Mac runs a model's layers
and how fast each link carries a hop.

A profile is one JSON file per GGUF, ``profiles/<identity>.json`` in the
cluster's folder (``$XDG_DATA_HOME/gmlx/cluster``), so a renamed or moved
file keeps its profile. Each split this Mac coordinates folds the times
its ledgers measured into it when it closes (:func:`learn`), and
``gmlx cluster bench --save-profile`` writes it whole. Its fields:

- ``version``, ``identity``, ``file``, ``model_type``, ``n_layers``,
  ``updated`` (seconds since the epoch) and ``source``;
- ``nodes``: by Mac name, its ``node_id`` and ``chip``, and per phase
  ``decode_layer_s`` (seconds per layer per decode step),
  ``prefill_layer_s`` (seconds per layer per prefill token),
  ``prefill_fixed_s`` (seconds per layer per prefill stage, whatever its
  tokens; absent reads as 0) and the stages each was measured from
  (``decode_samples``, ``prefill_samples``);
- ``links``: by Mac name and transport, ``rtt_s`` (a small frame's round
  trip on the wire), ``bytes_per_s`` (the rate of a large one) and
  ``samples``;
- ``best``: the arms of the last bench that ran best, for the record.

The planner reads the times of the Macs it plans over
(:func:`planner_profile`). A profile that is missing, unreadable, of
another version or for another file is no profile, and a Mac whose node
id differs from the one the profile names is not covered by it. A Mac the
profile does not cover takes its chip's estimate (:mod:`gmlx.cluster.prior`),
scaled by how the measured Macs ran against theirs; with no profile the
chips' estimates alone order Macs of different chips. A Mac of a chip
the estimates do not know leaves the plan as without either, never
refused.

:func:`measure` reads the times of a split from its hops' stage ledgers:
a follower's from the compute time its replies report, this Mac's from
the time before its first hop, which holds its layers, the embedding and,
in decode, the last step's head, taken out by its bytes
(:func:`head_layers`). The split's first prefill stage, which runs cold,
is left out.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import secrets
import stat
import statistics
import threading
import time
from pathlib import Path

_log = logging.getLogger(__name__)

VERSION = 1
TRANSPORT = "tcp"
_IDENTITY = re.compile(r"[0-9a-f]{64}")
_NODE_TIMES = ("decode_layer_s", "prefill_layer_s")
_NODE_COUNTS = ("decode_samples", "prefill_samples")
_FIXED = "prefill_fixed_s"
_LINK_TIMES = ("rtt_s", "bytes_per_s")

__all__ = ["TRANSPORT", "VERSION", "head_layers", "learn", "load", "measure", "merge",
           "path_for", "planner_profile", "save", "save_bench"]

# The files a warning was logged for, by (path, mtime), so a bad file is
# named once per change.
_SAID: set = set()
_SAID_LOCK = threading.Lock()
# One learn at a time reads, folds and writes a profile.
_LEARN_LOCK = threading.Lock()
_LOCK_STATE = threading.local()


@contextlib.contextmanager
def _profile_lock(home):
    """Hold both the in-process lock and cross-process ``home.locked()``
    reentrantly per thread so ``learn()`` can call ``save()`` under one lock."""
    held = getattr(_LOCK_STATE, "homes", None)
    if held is None:
        held = _LOCK_STATE.homes = []
    if any(h is home for h in held):
        yield
        return
    with _LEARN_LOCK, _home_lock(home):
        held.append(home)
        try:
            yield
        finally:
            held.pop()


def path_for(home, identity: str) -> Path | None:
    """The profile file of the GGUF of ``identity``, or None for a value
    that is not an identity."""
    if not isinstance(identity, str) or not _IDENTITY.fullmatch(identity):
        return None
    return Path(home.path) / "profiles" / f"{identity}.json"


# The most a saved time (seconds) or rate (bytes per second) may be, and
# the least a rate may be; a value past them is no value.
_MOST_S = 60.0
_MOST_RATE = 1e13
_LEAST_RATE = 1.0
PROFILE_FILE_MAX = 4 << 20
_MIN_LINK_EXTRA_US = 10.0
_MIN_LINK_BYTES = 1024


def _num(v, most: float = _MOST_S, *, zero: bool = False, least: float = 0.0) -> float | None:
    """A time or a rate: a finite number above 0 (or 0 with ``zero``), at
    least ``least`` and at most ``most``, else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:
        return None
    return v if (math.isfinite(v) and (0 < v or zero and v == 0) and least <= v <= most) \
        else None


def _count(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _text(v) -> str | None:
    return v if isinstance(v, str) else None


def _clean_node(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    from .identity import peer_text

    chip = _text(raw.get("chip"))
    out: dict = {"node_id": _text(raw.get("node_id")),
                 "chip": (peer_text(chip) or None) if chip is not None else None}
    for k in _NODE_TIMES:
        out[k] = _num(raw.get(k))
    # Do not retain an orphan prefill_fixed_s when prefill_layer_s is absent or invalid.
    out[_FIXED] = (_num(raw.get(_FIXED), zero=True)
                   if out["prefill_layer_s"] is not None else None)
    for k in _NODE_COUNTS:
        out[k] = _count(raw.get(k))
    return out


def _clean_link(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out: dict = {"rtt_s": _num(raw.get("rtt_s")),
                 "bytes_per_s": _num(raw.get("bytes_per_s"), _MOST_RATE, least=_LEAST_RATE)}
    out["samples"] = _count(raw.get("samples"))
    rs = _count(raw.get("rate_samples"))
    if rs > 0:
        out["rate_samples"] = rs
    return out


def _read_profile_bytes(path: Path, cap: int = PROFILE_FILE_MAX) -> bytes | None:
    """Read a regular non-symlink profile file up to ``cap`` bytes without
    blocking on FIFOs."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        if st.st_size > cap:
            raise ValueError(f"{path} exceeds the {cap} byte profile limit")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, cap - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                raise ValueError(f"{path} exceeds the {cap} byte profile limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _say_once(path: Path, line: str) -> None:
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        key = (str(path), None)
    with _SAID_LOCK:
        if key in _SAID:
            return
        _SAID.add(key)
    _log.warning(line)


def load(home, identity: str | None) -> dict | None:
    """The profile of the GGUF of ``identity``, with every field it holds
    that is not of its kind dropped, or None: none saved, or one that is
    unreadable, of another version or for another file, which is logged
    once and planned as none."""
    path = path_for(home, identity) if identity else None
    if path is None:
        return None
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        # A folder that cannot be read: no profile, said once per folder.
        _say_once(path.parent, f"cluster: the profiles in {path.parent} cannot be read, so "
                               f"the plan is made without them: {e}")
        return None
    if not stat.S_ISREG(st.st_mode):
        _say_once(path, f"cluster: the profile {path} is not a regular file, so the plan is "
                        "made without it")
        return None
    try:
        raw_bytes = _read_profile_bytes(path)
        if raw_bytes is None:
            return None
        return _parsed(path, identity, json.loads(raw_bytes.decode("utf-8")))
    except Exception as e:  # noqa: BLE001 - any file the reader cannot take is none
        _say_once(path, f"cluster: the profile {path} cannot be read, so the plan is made "
                        f"without it: {e}")
        return None


def _parsed(path: Path, identity: str, raw) -> dict | None:
    """The profile ``raw`` read from ``path``, as :func:`load` gives it."""
    version = raw.get("version") if isinstance(raw, dict) else None
    if type(version) is not int or version != VERSION:
        _say_once(path, f"cluster: the profile {path} is not of version {VERSION}, so the "
                        "plan is made without it")
        return None
    if raw.get("identity") != identity:
        _say_once(path, f"cluster: the profile {path} is for another file, so the plan is "
                        "made without it")
        return None
    nodes = raw.get("nodes") if isinstance(raw.get("nodes"), dict) else {}
    links = raw.get("links") if isinstance(raw.get("links"), dict) else {}
    out = {k: raw.get(k) for k in ("version", "identity", "file", "model_type", "n_layers",
                                   "updated", "source", "best")}
    out["nodes"] = {str(n): c for n, c in ((n, _clean_node(v)) for n, v in nodes.items())
                    if c is not None}
    out["links"] = {}
    for name, by_transport in links.items():
        if isinstance(by_transport, dict):
            got = {str(t): c for t, c in ((t, _clean_link(v)) for t, v in by_transport.items())
                   if c is not None}
            if got:
                out["links"][str(name)] = got
    return out


def _home_lock(home):
    lock = getattr(home, "locked", None)
    return lock() if callable(lock) else contextlib.nullcontext()


def _save_unlocked(home, identity: str, doc: dict) -> Path:
    path = path_for(home, identity)
    if path is None:
        raise ValueError(f"{identity!r} is not a GGUF identity")
    path.parent.mkdir(parents=True, exist_ok=True)
    _sweep(path)
    body = {**doc, "version": VERSION, "identity": identity}
    payload = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        try:
            view = memoryview(payload)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    return path


def save(home, identity: str, doc: dict) -> Path:
    """Write ``doc`` as the profile of the GGUF of ``identity``, whole and
    at once, keys sorted so two profiles diff line by line. Raises
    ValueError for a value that is not an identity, OSError when the file
    cannot be written."""
    if path_for(home, identity) is None:
        raise ValueError(f"{identity!r} is not a GGUF identity")
    with _profile_lock(home):
        return _save_unlocked(home, identity, doc)


def _sweep(path: Path) -> None:
    """Remove the temp files of ``path`` that a save by a process no longer
    running left, killed before its rename."""
    for tmp in path.parent.glob(f".{path.name}.*.*"):
        pid = tmp.name[len(path.name) + 2:].split(".")[0]
        if not pid.isascii() or not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            os.kill(int(pid), 0)
            continue
        except ProcessLookupError:
            pass
        except (OSError, OverflowError):
            continue
        try:
            tmp.unlink()
        except OSError:
            pass


def node_entry(*, node_id=None, chip=None, decode_layer_s=None, prefill_layer_s=None,
               prefill_fixed_s=None, decode_samples=0, prefill_samples=0) -> dict:
    """One Mac's entry of ``nodes``."""
    return {"node_id": node_id, "chip": chip, "decode_layer_s": decode_layer_s,
            "prefill_layer_s": prefill_layer_s, _FIXED: prefill_fixed_s,
            "decode_samples": int(decode_samples), "prefill_samples": int(prefill_samples)}


# What a split's stage ledgers say.

def _median(values) -> float | None:
    vals = [v for v in values if v is not None and v > 0]
    return statistics.median(vals) if vals else None


# A prefill fit needs this many stages, the largest of at least this many
# times the smallest's tokens; else it reads the median stage rate. It
# reads at most the last FIT_MOST of them.
FIT_STAGES = 3
FIT_SPAN = 4.0
FIT_MOST = 256


def prefill_fit(points) -> tuple:
    """``(fixed, per_token)`` seconds of a prefill stage from ``(tokens,
    seconds)`` points, the last ``FIT_MOST`` of them: the Theil-Sen line
    ``fixed + per_token * tokens`` (the median slope over pairs of points,
    then the median intercept), so a few slow stages do not move it. Too
    few points or too narrow a token range, or a line with a term below 0,
    takes fixed None and the median stage rate (each stage's seconds over its
    tokens), which one slow stage of three moves no further than the
    others' rates. ``(None, None)`` without points."""
    pts = [(float(x), float(y)) for x, y in points if x > 0 and y > 0][-FIT_MOST:]
    if not pts:
        return None, None
    xs = [x for x, _ in pts]
    rate = statistics.median(y / x for x, y in pts)
    if len(pts) < FIT_STAGES or max(xs) < FIT_SPAN * min(xs):
        return None, rate
    per = statistics.median((y2 - y1) / (x2 - x1) for i, (x1, y1) in enumerate(pts)
                            for x2, y2 in pts[i + 1:] if x2 != x1)
    fixed = statistics.median(y - per * x for x, y in pts)
    if per <= 0 or fixed < 0:
        return None, rate
    return fixed, per


def _prefill_stages(ledger, since: int) -> list:
    """The prefill stages recorded after stage number ``since``, without
    the split's first, which runs cold, and without tiny tail remainder
    chunks left when a prompt slightly exceeds prefill_step_size."""
    stages = ledger.stages("prefill", max(int(since), ledger.first("prefill")))
    if len(stages) < 2:
        return stages
    hi = max(s.tokens for s in stages)
    if hi >= 64:
        kept = [s for s in stages if s.tokens >= 16]
        if kept:
            return kept
    return stages


def _node_times(ledger, pick, layers: int, head: float = 0.0, since: int = 0) -> dict:
    """Seconds per layer per decode step, and per prefill stage as a fixed
    part and a part per token (:func:`prefill_fit`), of the layers whose
    time ``pick`` reads from each stage recorded after stage number
    ``since``; a decode step's time also holds ``head`` layers' worth of
    the head. ``prefill_median_tokens`` and ``prefill_median_s`` are the
    prefill stages' median tokens and median seconds per layer."""
    layers = max(1, int(layers))
    dec = [pick(s) / (layers + head) / 1e6 for s in ledger.stages("decode", since)
           if pick(s) > 0]
    pre = [(s.tokens, pick(s) / layers / 1e6) for s in _prefill_stages(ledger, since)
           if pick(s) > 0 and s.tokens > 0]
    fixed, per = prefill_fit(pre)
    # The stages the fit read, so a fold weighs it by them.
    out = node_entry(decode_layer_s=_median(dec), prefill_layer_s=per, prefill_fixed_s=fixed,
                     decode_samples=len(dec), prefill_samples=min(len(pre), FIT_MOST))
    out["prefill_median_tokens"] = _median(x for x, _ in pre)
    out["prefill_median_s"] = _median(y for _, y in pre)
    return out


def _link_times(ledger, since: int = 0) -> dict:
    """The decode stages' wire time as the round trip, and the prefill
    stages' bytes over their wire time past it as the rate, of the stages
    recorded after stage number ``since`` (the split's first prefill
    stage left out)."""
    decode = ledger.stages("decode", since)
    rtt_us = _median(s.wire_us for s in decode)
    rates = []
    if rtt_us is not None:
        for s in _prefill_stages(ledger, since):
            extra = s.wire_us - rtt_us
            total_bytes = s.bytes_out + s.bytes_in
            if extra >= _MIN_LINK_EXTRA_US and total_bytes >= _MIN_LINK_BYTES:
                rate = _num(total_bytes / (extra / 1e6), _MOST_RATE, least=_LEAST_RATE)
                if rate is not None:
                    rates.append(rate)
    out = {"rtt_s": None if rtt_us is None else _num(rtt_us / 1e6),
           "bytes_per_s": _median(rates), "samples": len(decode)}
    if rates:
        out["rate_samples"] = len(rates)
    return out


def head_layers(costs, start_or_end: int, end: int | None = None) -> float:
    """What a decode step reads of the head, in layers of ``[start, end)``
    (or ``[0, end)`` when called with one index): its bytes over their mean
    step bytes (``LayerCosts.step_bytes``). 0 when the costs do not say."""
    if end is None:
        a, b = 0, max(0, int(start_or_end))
    else:
        a, b = max(0, int(start_or_end)), max(0, int(end))
    step = tuple(getattr(costs, "step_bytes", ()) or ())[a:b]
    head = getattr(costs, "head_step_bytes", 0) or 0
    mean = sum(step) / len(step) if step else 0.0
    return float(head) / mean if mean > 0 and head > 0 else 0.0


def measure(split, since: int = 0) -> dict:
    """``{"nodes": ..., "links": ...}`` of a split as its hops' stage
    ledgers hold them, in the profile's form, without node ids: the stages
    recorded after stage number ``since``, without the split's first
    prefill stage, which runs cold. This Mac's decode time takes out the
    head by ``split.head_layers``, set when the split was installed."""
    hops = list(split.hops)
    nodes: dict = {}
    links: dict = {}
    if hops:
        coord = split.plan.coordinator
        coord_layers = coord.end - coord.start
        head = float(getattr(split, "head_layers", 0.0) or 0.0)
        local_ledger = getattr(split, "local_ledger", None)
        if local_ledger is not None:
            # local_ledger brackets only local_aux, layers and merge_carry;
            # it never includes end or lm_head.
            nodes[coord.node] = _node_times(local_ledger, lambda s: s.local_us,
                                            coord_layers, 0.0, since)
        else:
            nodes[coord.node] = _node_times(hops[0].ledger, lambda s: s.local_us,
                                            coord_layers, head, since)
    for hop in hops:
        peer = str(hop.peer)
        nodes[peer] = _node_times(hop.ledger, lambda s: s.follower_compute_us,
                                  hop.end - hop.start, since=since)
        links[peer] = {getattr(hop, "transport", "") or TRANSPORT: _link_times(hop.ledger,
                                                                                since)}
    return {"nodes": nodes, "links": links}


# Learning from served traffic.

def _fold(old, old_n: int, new, new_n: int, keep: int):
    """``(time, samples)``: ``new`` measured from ``new_n`` stages folded
    into ``old``, which weighs at most ``keep`` stages, so the profile
    follows what the Macs do now."""
    if new is None or new_n <= 0:
        return old, old_n
    if old is None:
        return new, min(new_n, keep)
    w = min(old_n, keep)
    return (old * w + new * new_n) / (w + new_n), min(w + new_n, keep)


def merge(doc: dict, got: dict, *, ids: dict, chips: dict, keep: int) -> bool:
    """Fold the times of :func:`measure` into the profile ``doc`` in
    place: by Mac name, each with its node id from ``ids`` and its chip
    from ``chips``. A Mac whose saved node id is another's starts over.
    True when ``got`` held a measured stage."""
    nodes = doc.setdefault("nodes", {})
    links = doc.setdefault("links", {})
    changed = False
    # Reset stale node and link timings whenever a Mac's node_id changed,
    # even if got carries only link measurements or skips node timings.
    reset_names: set[str] = set()
    for name in set(got.get("nodes", {})) | set(got.get("links", {})):
        nid = ids.get(name) or None
        old = nodes.get(name)
        if old and old.get("node_id") and nid and old["node_id"] != nid:
            reset_names.add(name)
            nodes.pop(name, None)
            links.pop(name, None)
            changed = True
    for name, new in got.get("nodes", {}).items():
        if not (new.get("decode_samples") or new.get("prefill_samples")):
            continue
        nid = ids.get(name) or None
        old = nodes.get(name) or node_entry()
        reset = name in reset_names or bool(
            old.get("node_id") and nid and old["node_id"] != nid
        )
        base = node_entry() if reset else old
        dec_new = _num(new.get("decode_layer_s"))
        dec_n = _count(new.get("decode_samples")) if dec_new is not None else 0
        pre_new = _num(new.get("prefill_layer_s"))
        pre_n = _count(new.get("prefill_samples")) if pre_new is not None else 0
        fix_new = _num(new.get(_FIXED), zero=True) if pre_new is not None else None
        old_fix = (_num(base.get(_FIXED), zero=True)
                   if base.get("prefill_layer_s") is not None else None)
        dec_ok = dec_new is not None and dec_n > 0
        pre_ok = (pre_new is not None and pre_n > 0
                  and not (old_fix is not None and fix_new is None))
        # Only fold and mark changed when at least one valid measurement applies,
        # so invalid or skipped readings do not clobber source="bench".
        if not dec_ok and not pre_ok:
            continue
        if reset:
            # Another Mac under this name: its times and links start over.
            links.pop(name, None)
        out = dict(base, node_id=nid or base.get("node_id"),
                   chip=chips.get(name) or base.get("chip"))
        if dec_ok:
            out["decode_layer_s"], out["decode_samples"] = _fold(
                base.get("decode_layer_s"), _count(base.get("decode_samples")),
                dec_new, dec_n, keep)
        # Do not dilute a calibrated 2-param (fixed, per) line with an unfitted
        # short-span fallback (prefill_fixed_s is None), and when a calibrated
        # fit arrives after an unfitted fallback replace it instead of folding
        # the old fallback at fixed=0.0.
        if pre_ok:
            if old_fix is None and fix_new is not None:
                out[_FIXED] = fix_new
                out["prefill_layer_s"] = pre_new
                out["prefill_samples"] = min(pre_n, keep)
            else:
                if fix_new is not None:
                    out[_FIXED], _ = _fold(old_fix, _count(base.get("prefill_samples")),
                                           fix_new, pre_n, keep)
                else:
                    out[_FIXED] = None
                out["prefill_layer_s"], out["prefill_samples"] = _fold(
                    base.get("prefill_layer_s"), _count(base.get("prefill_samples")),
                    pre_new, pre_n, keep)
        nodes[name] = out
        changed = True
    for name, by_transport in got.get("links", {}).items():
        for transport, new in by_transport.items():
            rtt_new = _num(new.get("rtt_s"))
            n = _count(new.get("samples"))
            if rtt_new is None or n <= 0:
                continue
            old = links.setdefault(name, {}).get(transport) or {}
            had = _count(old.get("samples"))
            rtt, count = _fold(old.get("rtt_s"), had, rtt_new, n, keep)
            rate_new = _num(new.get("bytes_per_s"), _MOST_RATE, least=_LEAST_RATE)
            old_rate = _num(old.get("bytes_per_s"), _MOST_RATE, least=_LEAST_RATE)
            old_rn = _count(old.get("rate_samples"))
            if old_rn == 0 and old_rate is not None:
                old_rn = 1
            new_rn = _count(new.get("rate_samples"))
            if new_rn == 0 and rate_new is not None:
                new_rn = 1
            rate, rcount = _fold(old_rate, old_rn, rate_new, new_rn, keep)
            entry = {"rtt_s": rtt, "bytes_per_s": rate, "samples": count}
            if rcount > 0 and (_count(old.get("rate_samples")) > 0
                               or _count(new.get("rate_samples")) > 0):
                entry["rate_samples"] = rcount
            links[name][transport] = entry
            changed = True
    return changed


def learn(home, identity: str, got: dict, *, ids: dict, chips: dict, facts: dict,
          keep: int) -> Path | None:
    """Fold a split's measured times into the saved profile of the GGUF of
    ``identity`` (:func:`merge`), one that cannot be read starting over,
    and write it. None when nothing was measured. Raises OSError when the
    file cannot be written."""
    with _profile_lock(home):
        doc = load(home, identity) or {"best": {}}
        if not merge(doc, got, ids=ids, chips=chips, keep=keep):
            return None
        doc.update(file=os.path.basename(str(facts.get("path") or "")) or None,
                   model_type=facts.get("model_type"), n_layers=facts.get("n_layers"),
                   updated=stamp(), source="served")
        return save(home, identity, doc)


def save_bench(home, identity: str, pdoc: dict, *,
               peer_ids: dict | None = None) -> Path:
    """Save a bench profile ``pdoc`` under ``_profile_lock``, merging its
    measured nodes and links into any existing profile so untouched peers in
    a multi-Mac cluster are preserved. Ping-only placeholders (``samples == 0``
    and ``bytes_per_s is None``) never overwrite measured link entries, partial
    node updates preserve existing non-None phase metrics when ``node_id``
    matches, and ``peer_ids`` drops stale data for re-paired untouched peers."""
    with _profile_lock(home):
        existing = load(home, identity)
        if existing is None:
            return save(home, identity, pdoc)
        nodes = dict(existing.get("nodes") or {})
        links = {n: dict(by) for n, by in (existing.get("links") or {}).items()
                 if isinstance(by, dict)}
        for name, new_id in (peer_ids or {}).items():
            if not new_id:
                continue
            old = nodes.get(name)
            old_id = old.get("node_id") if isinstance(old, dict) else None
            if old_id and old_id != new_id:
                nodes.pop(name, None)
                links.pop(name, None)
        for name, entry in (pdoc.get("nodes") or {}).items():
            if not isinstance(entry, dict):
                continue
            old = nodes.get(name)
            old_id = old.get("node_id") if isinstance(old, dict) else None
            new_id = entry.get("node_id")
            if old_id and new_id and old_id != new_id:
                links.pop(name, None)
                nodes[name] = dict(entry)
                continue
            if isinstance(old, dict):
                merged_node = dict(old)
                if new_id:
                    merged_node["node_id"] = new_id
                if entry.get("chip"):
                    merged_node["chip"] = entry["chip"]
                if entry.get("decode_layer_s") is not None:
                    merged_node["decode_layer_s"] = entry["decode_layer_s"]
                    merged_node["decode_samples"] = entry.get("decode_samples") or 0
                if entry.get("prefill_layer_s") is not None:
                    new_fix = entry.get("prefill_fixed_s")
                    old_fix = (merged_node.get("prefill_fixed_s")
                               if merged_node.get("prefill_layer_s") is not None
                               else None)
                    if not (old_fix is not None and new_fix is None):
                        merged_node["prefill_layer_s"] = entry["prefill_layer_s"]
                        merged_node["prefill_fixed_s"] = new_fix
                        merged_node["prefill_samples"] = entry.get("prefill_samples") or 0
                nodes[name] = merged_node
            else:
                nodes[name] = dict(entry)
        for name, by in (pdoc.get("links") or {}).items():
            if not isinstance(by, dict):
                continue
            cur = links.setdefault(name, {})
            for via, row in by.items():
                if not isinstance(row, dict):
                    continue
                old_row = cur.get(via)
                new_measured = ((row.get("samples") or 0) > 0
                                or row.get("bytes_per_s") is not None)
                old_measured = (isinstance(old_row, dict)
                                and ((old_row.get("samples") or 0) > 0
                                     or old_row.get("bytes_per_s") is not None))
                if not new_measured and old_measured:
                    continue
                if isinstance(old_row, dict) and old_measured and new_measured:
                    merged_link = dict(row)
                    if (merged_link.get("bytes_per_s") is None
                            and old_row.get("bytes_per_s") is not None):
                        merged_link["bytes_per_s"] = old_row["bytes_per_s"]
                        if ("rate_samples" in old_row
                                and "rate_samples" not in merged_link):
                            merged_link["rate_samples"] = old_row["rate_samples"]
                    if (merged_link.get("rtt_s") is None
                            and old_row.get("rtt_s") is not None):
                        merged_link["rtt_s"] = old_row["rtt_s"]
                    cur[via] = merged_link
                else:
                    cur[via] = dict(row)
        merged = {
            **existing,
            **pdoc,
            "nodes": nodes,
            "links": links,
        }
        return save(home, identity, merged)


# What the planner reads.

def _covers(entry: dict | None, offer) -> bool:
    """Whether a profile's entry for a Mac of the offer's name is that Mac:
    the same node id, or one side names none."""
    if entry is None:
        return False
    theirs = entry.get("node_id")
    return not theirs or not offer.node_id or theirs == offer.node_id


def planner_profile(doc: dict | None, offers, costs=None, chunk: int | None = None,
                    transport_for=None):
    """The planner's :class:`gmlx.cluster.placement.Profile` of the Macs
    of ``offers``: each Mac the saved profile ``doc`` covers by its decode
    and prefill layer times, and each covered peer's link on its transport
    (``transport_for(name)``, else tcp) by its round trip, as its hop, and
    its rate. With ``costs`` (the model's LayerCosts), a phase the profile
    times for some Macs fills the rest from their chips' estimates
    (:func:`gmlx.cluster.prior.layer_times`) times the median of the timed
    Macs' measured over estimated time, a prefill time priced as one
    ``chunk``-token chunk (the planner's default chunk when None). A phase
    it times for no Mac stays untimed, since nothing scales its estimates
    to the measured ones. With no Mac covered, the estimates alone are
    read, and only when two Macs' estimates differ. Estimates that fail to
    compute are left out, with one line. A peer with a time and no link of
    its own on its transport takes the median round trip and rate of the
    peers measured on that transport, and one with a round trip and no
    rate the median rate (``Profile.rates``). None when neither gives a
    time."""
    from . import prior
    from .placement import CHUNK, Profile

    offers = list(offers)
    chunk = max(1, int(chunk or CHUNK))
    via = transport_for or (lambda name: TRANSPORT)
    layer_s: dict = {}
    prefill_s: dict = {}
    fixed_s: dict = {}
    hop_s: dict = {}
    rate: dict = {}
    for o in offers if doc else ():
        entry = doc["nodes"].get(o.name)
        if not _covers(entry, o):
            continue
        if entry.get("decode_layer_s") is not None:
            layer_s[o.name] = entry["decode_layer_s"]
        if entry.get("prefill_layer_s") is not None:
            prefill_s[o.name] = entry["prefill_layer_s"]
            fixed_s[o.name] = entry.get(_FIXED) or 0.0
        link = (doc["links"].get(o.name) or {}).get(via(o.name)) or {}
        if not o.local and link.get("rtt_s") is not None:
            hop_s[o.name] = link["rtt_s"]
            if link.get("bytes_per_s"):
                rate[o.name] = link["bytes_per_s"]
    source = "profile"
    covered = set(layer_s) | set(prefill_s)
    est = None
    if costs is not None:
        try:
            est = prior.layer_times(offers, costs)
        except Exception as e:  # noqa: BLE001 - the plan is made without them
            _say_prior(e)
    if est is not None and (covered or len({est[o.name] for o in offers}) > 1):
        filled = False
        for i, got in enumerate((layer_s, prefill_s)):
            if covered and not got:
                continue
            # A prefill time is a chunk's: its fixed part and its tokens.
            scale = statistics.median(
                (got[n] + (fixed_s[n] / chunk if i else 0.0)) / est[n][i]
                for n in got) if got else 1.0
            for o in offers:
                if o.name not in got:
                    got[o.name] = est[o.name][i] * scale
                    filled = True
        if filled:
            source = "profile and the chip estimates" if covered else "chip estimates"
    # A peer with a time and no link of its own on its transport takes the
    # median of the peers measured on it.
    measured = {o.name: via(o.name) for o in offers if o.name in hop_s}
    for o in offers:
        if o.local or (o.name not in layer_s and o.name not in prefill_s) or o.name in hop_s:
            continue
        same = [n for n, t in measured.items() if t == via(o.name)]
        if same:
            hop_s[o.name] = statistics.median(hop_s[n] for n in same)
            rates = [rate[n] for n in same if n in rate]
            if rates:
                rate[o.name] = statistics.median(rates)
    return Profile(layer_s=layer_s, hop_s=hop_s, source=source, prefill_s=prefill_s,
                   prefill_fixed_s=fixed_s, link_bytes_per_s=rate,
                   transport={o.name: via(o.name) for o in offers
                              if not o.local and via(o.name) != TRANSPORT}
                   ) if (layer_s or prefill_s) else None


_PRIOR_SAID: set = set()


def _say_prior(e: Exception) -> None:
    from .identity import shown

    line = ("cluster: the chip estimates failed, so the plan is made without them: "
            + shown(repr(e)))
    with _SAID_LOCK:
        if line in _PRIOR_SAID:
            return
        _PRIOR_SAID.add(line)
    _log.warning(line)


def stamp() -> float:
    return round(time.time(), 3)
