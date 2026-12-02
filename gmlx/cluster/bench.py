"""``gmlx cluster bench``: measure a split model on a running server.

The bench is a client of the server on this Mac. It reads each paired
Mac's round trip from ``repeat`` checks of ``GET /v1/cluster?check=1``,
then runs each arm of its sweep: it pins the arm's Macs and cuts
(``POST /v1/cluster/pin``), which reloads the model so at its next
request, sends one warm request and ``repeat`` timed ones to
``/v1/completions``, and reads the split's stage ledger
(``GET /v1/cluster/ledger``): each Mac's layer times and each link's rate.
At the end it puts back the pin the model had, or drops its own.

- ``--sweep cuts`` runs one arm per cut list of ``--cuts``, or, without
  it, the planner's cut and up to ``AUTO_ARMS`` legal cuts that fit, over
  this Mac and one paired Mac.
- ``--sweep prefill-step`` runs one arm per prompt length of ``--steps``
  at one placement. A prompt no longer than the server's
  ``prefill_step_size`` is one prefill chunk, so each arm measures a chunk
  of that size.

Each prompt starts with a fresh nonce, so no prefix cache holds it. The
JSON has the top level of ``bench/serve-bench.py``: ``meta``, ``config``,
``models`` and ``results`` (one entry per arm). ``--save-profile`` writes
the measured times as the model's profile (``gmlx.cluster.profile``),
which the planner reads at the next load.
"""
from __future__ import annotations

import json
import os
import statistics
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass

SWEEPS = ("cuts", "prefill-step")
DEFAULT_STEPS = (256, 512, 1024, 2048)
# The arms a cut sweep with no --cuts runs at most, and the legal cuts it
# checks for them.
AUTO_ARMS = 5
AUTO_TRIES = 9

__all__ = ["AUTO_ARMS", "DEFAULT_STEPS", "SWEEPS", "Api", "Arm", "BenchError", "bench",
           "profile_doc", "request_row", "spread"]


class BenchError(RuntimeError):
    """A bench that cannot run, and why."""


def _said(e: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(e.read() or b"{}")
        return str(body["error"]["message"])
    except (OSError, ValueError, KeyError, TypeError):
        return e.reason if isinstance(e.reason, str) else str(e)


class Api:
    """JSON over HTTP to the gmlx server at ``root``, with its API key."""

    def __init__(self, root: str, key: str | None = None, *, timeout: float = 600.0,
                 clock=time.perf_counter):
        self.root = root.rstrip("/")
        self.key = key
        self.timeout = float(timeout)
        self.clock = clock

    def _open(self, method: str, path: str, body=None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.root + path, data=data, headers=headers,
                                     method=method)
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310
        except urllib.error.HTTPError as e:
            raise BenchError(f"{method} {path}: HTTP {e.code}: {_said(e)}") from None
        except (urllib.error.URLError, OSError) as e:
            raise BenchError(f"no gmlx server answers at {self.root} "
                             f"({getattr(e, 'reason', e)})") from None

    def get(self, path: str) -> dict:
        with self._open("GET", path) as r:
            return json.loads(r.read())

    def post(self, path: str, body: dict) -> dict:
        with self._open("POST", path, body) as r:
            return json.loads(r.read())

    def complete(self, model: str, prompt: str, max_tokens: int) -> dict:
        """One streamed completion at temperature 0, timed: see
        :func:`request_row`."""
        body = {"model": model, "prompt": prompt, "max_tokens": int(max_tokens),
                "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}}
        t0 = self.clock()
        first = last = None
        pieces = 0
        usage: dict = {}
        with self._open("POST", "/v1/completions", body) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                if any(isinstance(c, dict) and c.get("text") for c in obj.get("choices") or ()):
                    now = self.clock()
                    first = now if first is None else first
                    last = now
                    pieces += 1
        end = self.clock()
        return request_row(ttft_s=None if first is None else first - t0,
                           decode_s=None if first is None else last - first, wall_s=end - t0,
                           prompt_tokens=usage.get("prompt_tokens"),
                           completion_tokens=usage.get("completion_tokens") or pieces)


def request_row(*, ttft_s, decode_s, wall_s, prompt_tokens, completion_tokens) -> dict:
    """One request's times and tokens, and its prefill and decode rates:
    the prompt over the time to the first token, and the tokens after the
    first over the time after it."""
    n = int(completion_tokens or 0)
    return {"ttft_s": ttft_s, "decode_s": decode_s, "wall_s": wall_s,
            "prompt_tokens": prompt_tokens, "completion_tokens": n,
            "prefill_tok_s": (prompt_tokens / ttft_s if prompt_tokens and ttft_s else None),
            "decode_tok_s": ((n - 1) / decode_s if n > 1 and decode_s else None)}


def spread(values) -> dict:
    """The median, least, most and count of the values that are not None."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals),
            "n": len(vals)}


def prompt_of(tokens: int) -> str:
    """About ``tokens`` tokens of text after a nonce, so no prefix cache
    holds it."""
    return f"{uuid.uuid4().hex[:12]} " + " ".join(["the"] * max(1, int(tokens) - 8))


@dataclass(frozen=True)
class Arm:
    """One placement and prompt length. ``pin``: pin the placement before
    the arm runs, which the arms of a step sweep after the first skip."""

    key: str
    nodes: tuple = ()
    cuts: tuple = ()
    prompt_tokens: int = 512
    pin: bool = True


def _key(nodes, cuts) -> str:
    return f"{','.join(nodes)}|{','.join(str(c) for c in cuts)}"


def measure_links(api, repeat: int) -> dict:
    """Each paired Mac's state and round trip, from ``repeat`` checks of
    the server's cluster status."""
    rows: dict = {}
    rtts: dict = {}
    for _ in range(max(1, int(repeat))):
        for p in api.get("/v1/cluster?check=1").get("peers") or ():
            rows[p["name"]] = p
            if p.get("up") and isinstance(p.get("rtt_ms"), (int, float)):
                rtts.setdefault(p["name"], []).append(p["rtt_ms"] / 1e3)
    return {name: {"up": name in rtts, "node_id": row.get("node_id"), "chip": row.get("chip"),
                   "detail": row.get("detail") or "", "rtt_s": spread(rtts.get(name, ()))}
            for name, row in sorted(rows.items())}


def _plan(api, model: str, nodes=(), cuts=()) -> dict:
    body: dict = {"model": model}
    if nodes:
        body["nodes"] = list(nodes)
    if cuts:
        body["cuts"] = list(cuts)
    return api.post("/v1/cluster/plan", body)


def _pair(base: dict, me: str, links: dict) -> tuple:
    """The Macs of a two-Mac sweep: the planner's, or this Mac and the
    first paired Mac that is up."""
    plan = base["plan"]
    if plan["kind"] == "split" and len(plan["nodes"]) == 2:
        return tuple(plan["nodes"])
    if plan["kind"] == "split":
        return ()
    up = [n for n, row in links.items() if row["up"]]
    if not up:
        raise BenchError("no paired Mac is up; `gmlx cluster status` says why")
    return (me, up[0])


def _spaced(legal, k: int) -> list:
    legal = list(legal)
    if len(legal) <= k:
        return legal
    return sorted({legal[round(i * (len(legal) - 1) / (k - 1))] for i in range(k)})


def plan_arms(api, model: str, base: dict, me: str, links: dict, *, sweep: str, cuts=(),
              steps=(), prompt_tokens: int = 512) -> tuple[list, list]:
    """The arms of the sweep, and the cut lists left out with why."""
    skipped: list = []
    if sweep == "prefill-step":
        if cuts:
            doc = _plan(api, model, cuts=cuts[0])
        elif base["plan"]["kind"] == "split":
            doc = base
        else:
            doc = _plan(api, model, nodes=_pair(base, me, links))
        plan = doc["plan"]
        if plan["kind"] != "split" or not plan["fits"]:
            raise BenchError("no split of the model fits: " + "; ".join(plan["reasons"][-1:]))
        nodes, at = tuple(plan["nodes"]), tuple(plan["cuts"])
        return [Arm(f"step={s}", nodes, at, int(s), pin=i == 0)
                for i, s in enumerate(steps or DEFAULT_STEPS)], skipped
    nodes: tuple = ()
    if cuts:
        cands = [tuple(c) for c in cuts]
    else:
        nodes = _pair(base, me, links)
        if not nodes:
            plan = base["plan"]
            skipped.append({"cuts": list(plan["cuts"]), "why": "the planner's split is over "
                            "more than two Macs; pass --cuts to sweep it"})
            cands = [tuple(plan["cuts"])]
            nodes = tuple(plan["nodes"])
        else:
            own = _plan(api, model, nodes=nodes)["plan"]
            first = [tuple(own["cuts"])] if own["kind"] == "split" and own["fits"] else []
            cands = first + [(c,) for c in _spaced(base.get("cuts") or (), AUTO_TRIES)]
    arms: list = []
    seen: set = set()
    for c in cands:
        try:
            plan = _plan(api, model, nodes=nodes, cuts=c)["plan"]
        except BenchError as e:
            skipped.append({"cuts": list(c), "why": str(e)})
            continue
        if plan["kind"] != "split" or not plan["fits"]:
            skipped.append({"cuts": list(c), "why": "; ".join(plan["reasons"][-1:])})
            continue
        key = _key(plan["nodes"], plan["cuts"])
        if key in seen:
            continue
        seen.add(key)
        arms.append(Arm(key, tuple(plan["nodes"]), tuple(plan["cuts"]), int(prompt_tokens)))
        if not cuts and len(arms) >= AUTO_ARMS:
            break
    return arms, skipped


def _split_of(ledger: dict, file: str) -> dict | None:
    return next((s for s in ledger.get("splits") or () if s.get("file") == file), None)


def run_arm(api, model: str, file: str, arm: Arm, *, max_tokens: int, repeat: int) -> dict:
    """Pin the arm's placement, load the model at it with a warm request,
    time ``repeat`` requests and read the split's ledger."""
    if arm.pin:
        pinned = api.post("/v1/cluster/pin", {"model": model, "nodes": list(arm.nodes),
                                              "cuts": list(arm.cuts)})
        if pinned.get("busy"):
            raise BenchError(f"{model} is in use by other requests, so the pin applies only "
                             "once it unloads; run the bench while nothing else uses it")
    warm = api.complete(model, prompt_of(arm.prompt_tokens), max_tokens)
    rows = [api.complete(model, prompt_of(arm.prompt_tokens), max_tokens)
            for _ in range(max(1, int(repeat)))]
    out: dict = {"nodes": list(arm.nodes), "cuts": list(arm.cuts),
                 "prompt_tokens": arm.prompt_tokens, "warm": warm, "requests": rows}
    for k in ("ttft_s", "prefill_tok_s", "decode_tok_s"):
        out[k] = spread(r[k] for r in rows)
    split = _split_of(api.get("/v1/cluster/ledger"), file)
    if split is None:
        out["error"] = f"{model} is not split on the server"
        return out
    out["placed"] = {"nodes": split["nodes"], "cuts": split["cuts"]}
    if (tuple(split["nodes"]), tuple(split["cuts"])) != (arm.nodes, arm.cuts):
        out["error"] = (f"{model} is split over {', '.join(split['nodes'])} at "
                        f"{split['cuts']}, not at the arm's placement")
    out["hops"] = split.get("hops") or []
    out["measured"] = split.get("measured") or {"nodes": {}, "links": {}}
    return out


def best_of(results: dict) -> dict:
    """The arms with the most decode and prefill tokens per second."""
    ok = {k: r for k, r in results.items() if "error" not in r}
    out: dict = {}
    for field, name in (("decode_tok_s", "decode"), ("prefill_tok_s", "prefill")):
        scored = [(r[field]["median"], k) for k, r in ok.items() if r[field]["median"]]
        if not scored:
            continue
        _rate, key = max(scored)
        r = ok[key]
        out[name] = {"arm": key, "nodes": r["nodes"], "cuts": r["cuts"],
                     "prompt_tokens": r["prompt_tokens"], field: r[field]["median"]}
    return out


def bench(api, model: str, *, sweep: str = "cuts", cuts=(), steps=(), prompt_tokens: int = 512,
          max_tokens: int = 64, repeat: int = 3, log=None) -> dict:
    """Run the sweep on the server ``api`` reaches and return its document:
    ``meta``, ``config``, ``models`` and ``results``. Raises BenchError
    when it cannot run."""
    from gmlx import __version__

    if sweep not in SWEEPS:
        raise BenchError(f"--sweep: {sweep!r} is not one of {', '.join(SWEEPS)}")
    say = log or (lambda line: None)
    status = api.get("/v1/cluster")
    if not status.get("enabled"):
        raise BenchError(f"the cluster is off on the server: {status.get('reason')}")
    me = status["name"]
    base = _plan(api, model)
    file = os.path.basename(base["path"])
    before = next(({"nodes": p["nodes"], "cuts": p["cuts"]} for p in status.get("pins") or ()
                   if p.get("file") == file), None)
    say(f"links: {repeat} checks of each paired Mac")
    links = measure_links(api, repeat)
    arms, skipped = plan_arms(api, model, base, me, links, sweep=sweep, cuts=cuts, steps=steps,
                              prompt_tokens=prompt_tokens)
    if not arms:
        raise BenchError("no arm of the sweep fits: " +
                         "; ".join(f"{s['cuts']}: {s['why']}" for s in skipped))
    results: dict = {}
    try:
        for arm in arms:
            say(f"arm {arm.key}: {arm.prompt_tokens} prompt tokens, {repeat} requests")
            results[arm.key] = run_arm(api, model, file, arm, max_tokens=max_tokens,
                                       repeat=repeat)
    finally:
        api.post("/v1/cluster/pin", {"model": model, **(before or {})})
    meta = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "partial": False,
            "gmlx": __version__, "url": getattr(api, "root", None), "node": me,
            "node_id": status.get("node_id"), "links": links, "skipped": skipped,
            "pin_restored": before, "best": best_of(results), "profile": None}
    config = {"model": model, "sweep": sweep, "cuts": [list(c) for c in cuts],
              "steps": [a.prompt_tokens for a in arms] if sweep == "prefill-step" else [],
              "prompt_tokens": prompt_tokens, "max_tokens": max_tokens, "repeat": repeat,
              "split": base.get("policy")}
    models = [{"name": model, "file": file, "path": base["path"],
               "identity": base.get("identity"), "model_type": base.get("model_type"),
               "n_layers": base.get("n_layers"), "cuts": base.get("cuts")}]
    return {"meta": meta, "config": config, "models": models, "results": results}


def profile_doc(doc: dict, *, chip: str | None = None) -> dict:
    """The profile a bench document measured: each Mac's layer times, the
    median over the arms, and each link's round trip and rate. ``chip``
    names this Mac's chip."""
    from .profile import TRANSPORT, node_entry, stamp

    meta, (model,) = doc["meta"], doc["models"]
    arms = [r for r in doc["results"].values() if "error" not in r and r.get("measured")]
    per_node: dict = {}
    per_link: dict = {}
    for r in arms:
        for name, n in r["measured"].get("nodes", {}).items():
            per_node.setdefault(name, []).append(n)
        for name, by in r["measured"].get("links", {}).items():
            per_link.setdefault(name, []).append(by.get(TRANSPORT) or {})
    nodes: dict = {}
    for name, rows in sorted(per_node.items()):
        row = meta["links"].get(name) or {}
        mine = name == meta["node"]
        nodes[name] = node_entry(
            node_id=meta.get("node_id") if mine else row.get("node_id"),
            chip=chip if mine else row.get("chip"),
            decode_layer_s=spread(n.get("decode_layer_s") for n in rows)["median"],
            prefill_layer_s=spread(n.get("prefill_layer_s") for n in rows)["median"],
            decode_samples=sum(n.get("decode_samples") or 0 for n in rows),
            prefill_samples=sum(n.get("prefill_samples") or 0 for n in rows))
    links: dict = {}
    for name in sorted(set(per_link) | {n for n, r in meta["links"].items() if r["up"]}):
        rows = per_link.get(name, [])
        rtt = spread(x.get("rtt_s") for x in rows)["median"]
        links[name] = {TRANSPORT: {
            "rtt_s": rtt if rtt is not None else meta["links"].get(name, {}).get(
                "rtt_s", {}).get("median"),
            "bytes_per_s": spread(x.get("bytes_per_s") for x in rows)["median"],
            "samples": sum(x.get("samples") or 0 for x in rows)}}
    return {"file": model["file"], "model_type": model["model_type"],
            "n_layers": model["n_layers"], "updated": stamp(), "source": "bench",
            "nodes": nodes, "links": links, "best": meta["best"]}
