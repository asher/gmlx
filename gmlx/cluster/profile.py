"""Saved profiles of split models: how fast each Mac runs a model's layers
and how fast each link carries a hop.

A profile is one JSON file per GGUF, ``profiles/<identity>.json`` in the
cluster's folder (``$XDG_DATA_HOME/gmlx/cluster``), so a renamed or moved
file keeps its profile. ``gmlx cluster bench --save-profile`` writes it.
Its fields:

- ``version``, ``identity``, ``file``, ``model_type``, ``n_layers``,
  ``updated`` (seconds since the epoch) and ``source``;
- ``nodes``: by Mac name, its ``node_id`` and ``chip``, and per phase
  ``decode_layer_s`` (seconds per layer per decode step),
  ``prefill_layer_s`` (seconds per layer per prefill token) and the
  stages each was measured from (``decode_samples``,
  ``prefill_samples``);
- ``links``: by Mac name and transport, ``rtt_s`` (a small frame's round
  trip on the wire), ``bytes_per_s`` (the rate of a large one) and
  ``samples``;
- ``best``: the arms of the last bench that ran best, for the record.

The planner reads the times of the Macs it plans over
(:func:`planner_profile`). A profile that is missing, unreadable, of
another version or for another file is no profile, and a Mac whose node
id differs from the one the profile names is not covered by it: the plan
is made as without one, never refused.

:func:`measure` reads the times of a split from its hops' stage ledgers:
a follower's from the compute time its replies report, this Mac's from
the time before its first hop, which holds its layers, the embedding and,
in decode, whatever of the last step's head was still running.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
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
_LINK_TIMES = ("rtt_s", "bytes_per_s")

__all__ = ["TRANSPORT", "VERSION", "load", "measure", "path_for", "planner_profile", "save"]

# The files a warning was logged for, by (path, mtime), so a bad file is
# named once per change.
_SAID: set = set()
_SAID_LOCK = threading.Lock()


def path_for(home, identity: str) -> Path | None:
    """The profile file of the GGUF of ``identity``, or None for a value
    that is not an identity."""
    if not isinstance(identity, str) or not _IDENTITY.fullmatch(identity):
        return None
    return Path(home.path) / "profiles" / f"{identity}.json"


def _num(v) -> float | None:
    """A time or a rate: a finite number above 0, else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) and v > 0 else None


def _count(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _text(v) -> str | None:
    return v if isinstance(v, str) else None


def _clean_node(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out: dict = {"node_id": _text(raw.get("node_id")), "chip": _text(raw.get("chip"))}
    for k in _NODE_TIMES:
        out[k] = _num(raw.get(k))
    for k in _NODE_COUNTS:
        out[k] = _count(raw.get(k))
    return out


def _clean_link(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out: dict = {k: _num(raw.get(k)) for k in _LINK_TIMES}
    out["samples"] = _count(raw.get("samples"))
    return out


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
    if path is None or not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        _say_once(path, f"cluster: the profile {path} cannot be read, so the plan is made "
                        f"without it: {e}")
        return None
    if not isinstance(raw, dict) or raw.get("version") != VERSION:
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


def save(home, identity: str, doc: dict) -> Path:
    """Write ``doc`` as the profile of the GGUF of ``identity``, whole and
    at once, keys sorted so two profiles diff line by line. Raises
    ValueError for a value that is not an identity, OSError when the file
    cannot be written."""
    path = path_for(home, identity)
    if path is None:
        raise ValueError(f"{identity!r} is not a GGUF identity")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {**doc, "version": VERSION, "identity": identity}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def node_entry(*, node_id=None, chip=None, decode_layer_s=None, prefill_layer_s=None,
               decode_samples=0, prefill_samples=0) -> dict:
    """One Mac's entry of ``nodes``."""
    return {"node_id": node_id, "chip": chip, "decode_layer_s": decode_layer_s,
            "prefill_layer_s": prefill_layer_s, "decode_samples": int(decode_samples),
            "prefill_samples": int(prefill_samples)}


# What a split's stage ledgers say.

def _median(values) -> float | None:
    vals = [v for v in values if v is not None and v > 0]
    return statistics.median(vals) if vals else None


def _node_times(ledger, pick, layers: int) -> dict:
    """Seconds per layer per decode step and per prefill token of the
    layers whose time ``pick`` reads from each stage."""
    layers = max(1, int(layers))
    dec = [pick(s) / layers / 1e6 for s in ledger.stages("decode") if pick(s) > 0]
    pre = [pick(s) / layers / s.tokens / 1e6 for s in ledger.stages("prefill")
           if pick(s) > 0 and s.tokens > 0]
    return node_entry(decode_layer_s=_median(dec), prefill_layer_s=_median(pre),
                      decode_samples=len(dec), prefill_samples=len(pre))


def _link_times(ledger) -> dict:
    """The decode stages' wire time as the round trip, and the prefill
    stages' bytes over their wire time past it as the rate."""
    rtt_us = _median(s.wire_us for s in ledger.stages("decode"))
    rates = []
    if rtt_us is not None:
        for s in ledger.stages("prefill"):
            extra = s.wire_us - rtt_us
            if extra > 0 and s.bytes_out + s.bytes_in > 0:
                rates.append((s.bytes_out + s.bytes_in) / (extra / 1e6))
    return {"rtt_s": None if rtt_us is None else rtt_us / 1e6, "bytes_per_s": _median(rates),
            "samples": len(ledger.stages("decode"))}


def measure(split) -> dict:
    """``{"nodes": ..., "links": ...}`` of a split as its hops' stage
    ledgers hold them, in the profile's form, without node ids."""
    hops = list(split.hops)
    nodes: dict = {}
    links: dict = {}
    if hops:
        first = hops[0]
        nodes[split.plan.nodes[0]] = _node_times(first.ledger, lambda s: s.local_us, first.start)
    for hop in hops:
        peer = str(hop.peer)
        nodes[peer] = _node_times(hop.ledger, lambda s: s.follower_compute_us,
                                  hop.end - hop.start)
        links[peer] = {getattr(hop, "transport", TRANSPORT): _link_times(hop.ledger)}
    return {"nodes": nodes, "links": links}


# What the planner reads.

def _covers(entry: dict | None, offer) -> bool:
    """Whether a profile's entry for a Mac of the offer's name is that Mac:
    the same node id, or one side names none."""
    if entry is None:
        return False
    theirs = entry.get("node_id")
    return not theirs or not offer.node_id or theirs == offer.node_id


def planner_profile(doc: dict | None, offers):
    """The planner's :class:`gmlx.cluster.placement.Profile` of the Macs
    of ``offers`` from a saved profile: each covered Mac's decode layer
    time, and its link's round trip as its hop. None without a profile or
    a Mac it covers."""
    from .placement import Profile

    if not doc:
        return None
    layer_s: dict = {}
    hop_s: dict = {}
    for o in offers:
        entry = doc["nodes"].get(o.name)
        if not _covers(entry, o) or entry.get("decode_layer_s") is None:
            continue
        layer_s[o.name] = entry["decode_layer_s"]
        link = (doc["links"].get(o.name) or {}).get(TRANSPORT) or {}
        if not o.local and link.get("rtt_s") is not None:
            hop_s[o.name] = link["rtt_s"]
    return Profile(layer_s=layer_s, hop_s=hop_s) if layer_s else None


def stamp() -> float:
    return round(time.time(), 3)
