"""``gmlx cluster bench``: measure a split model on a running server.

The bench is a client of the server on this Mac. It reads each paired
Mac's round trip from ``repeat`` checks of ``GET /v1/cluster?check=1``,
then runs each arm of its sweep: it pins the arm's Macs and cuts
(``POST /v1/cluster/pin``, with the pin it set last as ``expect``,
``learn`` false and ``bench`` true), which unloads the model so its next
request loads it there, sends one warm request and ``repeat`` timed ones
to ``/v1/completions``, and reads the split's stage ledger
(``GET /v1/cluster/ledger``) from the stage number it read after the
warm request: each Mac's layer times and each link's rate. A pin
answered busy is sent again until the model unloads, for at most
``restore_wait`` seconds. At the end it puts back the file's pin from
before, unless another client changed the pin meanwhile, and says how
that went in ``meta.restore``. A pin whose answer never came (a client
timeout, Ctrl-C) is settled from the plan route's ``pin``: the pin sent
counts as set, the one the bench set before as not set, and any other as
another client's. A bench does not start while the file's pin is another
bench's arm.

- ``--sweep cuts`` runs one arm per cut list of ``--cuts``, or, without
  it, the planner's cut and up to ``AUTO_ARMS`` more that fit, spread over
  the legal cuts that fit, over this Mac and one paired Mac.
- ``--sweep prefill-step`` runs one arm per prompt length of ``--steps``
  at one placement. A prompt no longer than the server's
  ``prefill_step_size`` is one prefill chunk, so each arm measures a chunk
  of that size; the bench says when a length is above the step the plan
  route reports, since a chunk above it needs a server started with a
  larger step.

Each prompt starts with a fresh nonce, so no prefix cache holds it. A
request whose stream reports an error, breaks off or times out is kept
with its error and left out of the medians. The JSON has the top level of
``bench/serve-bench.py``: ``meta``, ``config``, ``models`` and ``results``
(one entry per arm). ``--save-profile`` writes the measured times as the
model's profile (``gmlx.cluster.profile``), which the planner reads at the
next load: each Mac's prefill time is the line fit over the arms' median
stages (``profile.prefill_fit``), a fixed part and a part per token.
"""
from __future__ import annotations

import http.client
import json
import os
import shlex
import statistics
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass

SWEEPS = ("cuts", "prefill-step")
DEFAULT_STEPS = (256, 512, 1024, 2048)
# The arms a cut sweep with no --cuts runs besides the planner's cut, and
# the legal cuts it checks when the planner's cut does not fit.
AUTO_ARMS = 5
AUTO_TRIES = 9
# Seconds a pin answered busy is sent again until the model unloads.
RESTORE_WAIT_S = 120.0
_RETRY_S = 0.25

__all__ = ["AUTO_ARMS", "DEFAULT_STEPS", "RESTORE_WAIT_S", "SWEEPS", "Api", "ApiError", "Arm",
           "BenchError", "RequestError", "bench", "profile_doc", "request_row", "spread"]


class BenchError(RuntimeError):
    """A bench that cannot run, and why."""


class ApiError(BenchError):
    """An HTTP error answer: its status and its JSON body."""

    def __init__(self, message: str, status: int, body: dict | None = None):
        super().__init__(message)
        self.status = int(status)
        self.body = body if isinstance(body, dict) else {}


class TimedOut(BenchError):
    """A request the server did not answer within the client's timeout."""


class RequestError(BenchError):
    """One timed request that failed: its stream reported an error, broke
    off or timed out. The arm keeps it and goes on."""


def _said(e: urllib.error.HTTPError) -> tuple[str, dict]:
    try:
        body = json.loads(e.read() or b"{}")
        return str(body["error"]["message"]), body
    except (OSError, ValueError, KeyError, TypeError):
        return (e.reason if isinstance(e.reason, str) else str(e)), {}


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
            message, doc = _said(e)
            raise ApiError(f"{method} {path}: HTTP {e.code}: {message}", e.code, doc) from None
        except TimeoutError:
            raise TimedOut(f"{method} {path}: no answer in {self.timeout:g} s") from None
        except (urllib.error.URLError, OSError) as e:
            why = getattr(e, "reason", e)
            if isinstance(why, TimeoutError):
                raise TimedOut(f"{method} {path}: no answer in {self.timeout:g} s") from None
            raise BenchError(f"no gmlx server answers at {self.root} ({why})") from None

    def _json(self, method: str, path: str, body=None) -> dict:
        try:
            with self._open(method, path, body) as r:
                doc = json.loads(r.read())
        except TimeoutError:
            raise TimedOut(f"{method} {path}: no answer in {self.timeout:g} s") from None
        except (http.client.HTTPException, OSError, ValueError) as e:
            raise BenchError(f"{method} {path}: the answer broke off ({e!r})") from None
        if not isinstance(doc, dict):
            raise BenchError(f"{method} {path}: the answer is not a JSON object")
        return doc

    def get(self, path: str) -> dict:
        return self._json("GET", path)

    def post(self, path: str, body: dict) -> dict:
        return self._json("POST", path, body)

    def complete(self, model: str, prompt: str, max_tokens: int) -> dict:
        """One streamed completion at temperature 0, timed: see
        :func:`request_row`. RequestError for a stream that reports an
        error, sends a line that is not JSON, ends before ``[DONE]`` or
        times out."""
        body = {"model": model, "prompt": prompt, "max_tokens": int(max_tokens),
                "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}}
        t0 = self.clock()
        first = last = None
        pieces = 0
        usage: dict = {}
        done = False
        try:
            r = self._open("POST", "/v1/completions", body)
        except ApiError as e:
            if e.status < 500:
                raise
            raise RequestError(str(e)) from None
        except TimedOut as e:
            raise RequestError(str(e)) from None
        try:
            with r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        raise RequestError(f"the stream sent a line that is not JSON: "
                                           f"{data[:80]!r}") from None
                    if not isinstance(obj, dict):
                        raise RequestError(f"the stream sent {data[:80]!r}")
                    if obj.get("error") is not None:
                        err = obj["error"]
                        msg = err.get("message") if isinstance(err, dict) else err
                        raise RequestError(f"the stream reported an error: {msg}")
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    if any(isinstance(c, dict) and c.get("text")
                           for c in obj.get("choices") or ()):
                        now = self.clock()
                        first = now if first is None else first
                        last = now
                        pieces += 1
        except TimeoutError:
            raise RequestError(f"the stream sent nothing for {self.timeout:g} s") from None
        except (http.client.HTTPException, OSError) as e:
            raise RequestError(f"the stream broke off: {e!r}") from None
        if not done:
            raise RequestError("the stream ended before [DONE]")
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


def _rows_ok(rows) -> list:
    return [r for r in rows if "error" not in r]


def spread(values) -> dict:
    """The median, least, most and count of the values that are not None."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals),
            "n": len(vals)}


def prompt_of(tokens: int) -> str:
    """About ``tokens`` tokens of text after a nonce, so no prefix cache
    holds it, leaving margin for BOS and nonce tokenization."""
    return f"{uuid.uuid4().hex[:12]} " + " ".join(["the"] * max(1, int(tokens) - 16))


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
    """Each paired Mac's state, transport and round trip, from ``repeat``
    checks of the server's cluster status."""
    from .profile import TRANSPORT

    rows: dict = {}
    rtts: dict = {}
    for _ in range(max(1, int(repeat))):
        for p in api.get("/v1/cluster?check=1").get("peers") or ():
            rows[p["name"]] = p
            if p.get("up") and isinstance(p.get("rtt_ms"), (int, float)):
                rtts.setdefault(p["name"], []).append(p["rtt_ms"] / 1e3)
    return {name: {"up": name in rtts, "node_id": row.get("node_id"), "chip": row.get("chip"),
                   "transport": row.get("transport") or TRANSPORT,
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


def _fitting(api, model: str, nodes, legal, at: int) -> list:
    """The legal cuts of a two-Mac split over ``nodes`` that fit, from
    ``legal[at]``, which fits: a run of the legal cuts, since the more
    layers ``nodes[0]`` holds, the fewer ``nodes[1]`` does. Found by bisection,
    with one plan per probe."""
    def fits(i: int) -> bool:
        try:
            plan = _plan(api, model, nodes=nodes, cuts=(legal[i],))["plan"]
        except ApiError:
            return False
        return plan["kind"] == "split" and bool(plan["fits"])

    lo, hi = 0, at
    while lo < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid + 1
    first = lo
    lo, hi = at, len(legal) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return list(legal[first:lo + 1])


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
            legal = list(base.get("cuts") or ())
            own = _plan(api, model, nodes=nodes)["plan"]
            if own["kind"] == "split" and own["fits"] and len(own["cuts"]) == 1 \
                    and own["cuts"][0] in legal:
                c0 = own["cuts"][0]
                rest = [c for c in _fitting(api, model, nodes, legal, legal.index(c0))
                        if c != c0]
                cands = [(c0,)] + [(c,) for c in _spaced(rest, AUTO_ARMS)]
            else:
                cands = [(c,) for c in _spaced(legal, AUTO_TRIES)]
    arms: list = []
    seen: set = set()
    for c in cands:
        try:
            plan = _plan(api, model, nodes=nodes, cuts=c)["plan"]
        except ApiError as e:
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
        if not cuts and len(arms) > AUTO_ARMS:
            break
    return arms, skipped


def _split_of(ledger: dict, model: str, file: str) -> dict | None:
    splits = list(ledger.get("splits") or ())
    return next((s for s in splits if s.get("model") == model),
                next((s for s in splits if s.get("file") == file), None))


def _pin_of(pin) -> dict | None:
    """A pin's placement fields (``nodes`` and ``cuts``) without ``learn``
    and ``bench``; see :func:`_pin_state` for the full state."""
    if not isinstance(pin, dict):
        return None
    return {"nodes": list(pin.get("nodes") or ()), "cuts": list(pin.get("cuts") or ())}


def _pin_state(pin, extra: dict | None = None) -> dict | None:
    """Full pin state including ``learn`` and ``bench`` so settle() and
    _restore distinguish a bench arm from an identically placed user pin."""
    if not isinstance(pin, dict):
        return None
    ex = extra or {}
    learn = pin["learn"] if "learn" in pin else ex.get("learn", True)
    bench = pin["bench"] if "bench" in pin else ex.get("bench", False)
    return {
        "nodes": list(pin.get("nodes") or ()),
        "cuts": list(pin.get("cuts") or ()),
        "learn": bool(learn),
        "bench": bool(bench),
    }


def _pin_text(pin) -> str:
    if not pin:
        return "no pin"
    return f"nodes {pin.get('nodes') or []} and cuts {pin.get('cuts') or []}"


class _Pinner:
    """The pins the bench sets, each sent with the pin it set last as
    ``expect``; ``last`` is that pin, and ``moved`` whether the bench set
    any. A pin whose answer never came is ``unsure`` until :meth:`settle`
    reads the server's pin."""

    def __init__(self, api, model: str, before, *, wait: float, say):
        self.api, self.model = api, model
        self.last = _pin_of(before)
        self.last_state = _pin_state(before)
        self.moved = False
        self.unsure = False
        self.changed = False
        self.sent = None
        self.sent_state = None
        self.wait = float(wait)
        self.say = say

    def body(self, pin, extra=None) -> dict:
        expect = self.last_state if self.last_state is not None else self.last
        return {"model": self.model, **(pin or {}), **(extra or {}), "expect": expect}

    def _post(self, pin, extra) -> dict:
        try:
            got = self.api.post("/v1/cluster/pin", self.body(pin, extra))
        except ApiError:
            raise
        except BaseException:
            # No answer came, so the server may hold the pin or not.
            self.unsure = True
            self.sent = _pin_of(pin)
            self.sent_state = _pin_state(pin, extra)
            raise
        self.unsure = False
        return got

    def send(self, pin, extra=None, *, deadline: float | None = None) -> dict:
        """Set ``pin`` and send it again while the model is busy, for at
        most ``wait`` seconds (or until ``deadline`` when given). ApiError 409
        with the server's pin when another client changed it."""
        until = time.monotonic() + self.wait if deadline is None else deadline
        got = self._post(pin, extra)
        raw_pin = got.get("pin")
        self.last = _pin_of(raw_pin)
        self.last_state = _pin_state(raw_pin, extra)
        self.moved = True
        while got.get("busy") and time.monotonic() < until:
            time.sleep(_RETRY_S)
            got = self._post(pin, extra)
        return got

    def settle(self) -> str | None:
        """After a pin whose answer never came, read the server's pin from
        the plan route: the pin sent (including learn/bench flags) counts as
        set, the pin set last means it was not. Anything else is another
        client's, whose text it returns; else None."""
        if not self.unsure:
            return None
        raw = _plan(self.api, self.model).get("pin")
        now = _pin_of(raw)
        now_state = _pin_state(raw)
        self.unsure = False
        if now_state == self.sent_state:
            self.moved = self.moved or now_state != self.last_state
            self.last, self.last_state = now, now_state
            return None
        if now_state == self.last_state:
            return None
        self.changed = True
        return _pin_text(now)


def _changed(e: ApiError) -> str | None:
    """The server's pin text when ``e`` refused a pin another client
    changed, else None."""
    if e.status != 409 or "pin" not in e.body:
        return None
    return _pin_text(e.body.get("pin"))


def _restore_command(api, model: str, before) -> str:
    body = json.dumps({"model": model, **(before or {})})
    key = ' -H "Authorization: Bearer $GMLX_API_KEY"' if getattr(api, "key", None) else ""
    return (f"curl -X POST{key} -H 'Content-Type: application/json' -d {shlex.quote(body)} "
            f"{getattr(api, 'root', '')}/v1/cluster/pin")


def _restore(pinner: _Pinner, before, say) -> str:
    """Put back the pin from before the bench: ``done``; ``changed`` when
    another client changed the pin, which is left; ``busy`` when the model
    stayed in use past the wait, with a line that gives the command to
    send once its requests end. A pin whose answer never came is settled
    first (:meth:`_Pinner.settle`), and so is the restore's own."""
    model, api = pinner.model, pinner.api

    def changed(now: str) -> str:
        pinner.changed = True
        say(f"the pin of {model} was changed while the bench ran ({now}); it is left as it is")
        return "changed"

    if pinner.changed:
        say(f"the pin of {model} was changed while the bench ran; it is left as it is")
        return "changed"
    try:
        now = pinner.settle()
    except KeyboardInterrupt:
        say(f"the pin of {model} may not be put back; to put it back: "
            f"{_restore_command(api, model, before)}")
        raise
    except BenchError:
        say(f"the pin of {model} was not put back; to put it back: "
            f"{_restore_command(api, model, before)}")
        raise
    if now is not None:
        return changed(now)
    if not pinner.moved:
        return "done"
    deadline = time.monotonic() + pinner.wait
    try:
        got = pinner.send(before, deadline=deadline)
    except ApiError as e:
        now = _changed(e)
        if now is None:
            raise
        return changed(now)
    except KeyboardInterrupt:
        say(f"the pin of {model} may not be put back; to put it back: "
            f"{_restore_command(api, model, before)}")
        raise
    except BenchError:
        if not pinner.unsure:
            say(f"the pin of {model} was not put back; to put it back: "
                f"{_restore_command(api, model, before)}")
            raise
        try:
            now = pinner.settle()
        except KeyboardInterrupt:
            say(f"the pin of {model} may not be put back; to put it back: "
                f"{_restore_command(api, model, before)}")
            raise
        except BenchError:
            say(f"the pin of {model} was not put back; to put it back: "
                f"{_restore_command(api, model, before)}")
            raise
        if now is not None:
            return changed(now)
        if pinner.last_state != _pin_state(before):
            say(f"the pin of {model} was not put back; to put it back: "
                f"{_restore_command(api, model, before)}")
            raise
        try:
            got = pinner.send(before, deadline=deadline)
        except ApiError as e:
            now = _changed(e)
            if now is None:
                raise
            return changed(now)
        except KeyboardInterrupt:
            say(f"the pin of {model} was put back, but its busy state could not be confirmed; "
                f"if it stays in use, run: {_restore_command(api, model, before)}")
            raise
        except BenchError:
            say(f"the pin of {model} was put back, but its busy state could not be confirmed; "
                f"if it stays in use, run: {_restore_command(api, model, before)}")
            raise
    if got.get("busy"):
        say(f"{model} is still in use, so it keeps the bench's placement until it unloads; "
            f"once its requests end, put the pin back with: "
            f"{_restore_command(api, model, before)}")
        return "busy"
    return "done"


def _quiet_seq(api, *, tries: int = 20) -> int:
    """The ledger's last stage number once it stops moving, so stages of
    the request before land below it."""
    last = int(api.get("/v1/cluster/ledger").get("seq") or 0)
    for _ in range(tries):
        time.sleep(_RETRY_S)
        now = int(api.get("/v1/cluster/ledger").get("seq") or 0)
        if now == last:
            break
        last = now
    return last


def _request(api, model: str, prompt: str, max_tokens: int, say) -> dict:
    try:
        return api.complete(model, prompt, max_tokens)
    except RequestError as e:
        say(f"a request failed: {e}")
        return {"error": str(e)}


def run_arm(api, model: str, file: str, arm: Arm, *, max_tokens: int, repeat: int,
            pinner: _Pinner | None = None, say=None) -> dict:
    """Pin the arm's placement, load the model at it with a warm request,
    time ``repeat`` requests and read the split's ledger from the stage
    after the warm request."""
    say = say or (lambda line: None)
    if arm.pin:
        if pinner is None:
            pinner = _Pinner(api, model, None, wait=RESTORE_WAIT_S, say=say)
        pin = {"nodes": list(arm.nodes), "cuts": list(arm.cuts)}
        extra = {"learn": False, "bench": True}
        want_state = _pin_state(pin, extra)
        deadline = time.monotonic() + pinner.wait
        try:
            got = pinner.send(pin, extra, deadline=deadline)
        except ApiError as e:
            now = _changed(e)
            if now is None:
                raise
            pinner.changed = True
            raise BenchError(f"the pin of {model} was changed while the bench ran ({now}); "
                             "the bench stops") from None
        except BenchError:
            # No answer came: the server's pin says whether it was set.
            if not pinner.unsure:
                raise
            now = pinner.settle()
            if now is not None:
                raise BenchError(f"the pin of {model} was changed while the bench ran "
                                 f"({now}); the bench stops") from None
            if pinner.last_state != want_state:
                raise
            # Re-confirm with an idempotent pin POST so busy: True is not
            # dropped when the lost reply was a busy retry, sharing the
            # original wait deadline.
            try:
                got = pinner.send(pin, extra, deadline=deadline)
            except ApiError as e:
                now = _changed(e)
                if now is None:
                    raise
                pinner.changed = True
                raise BenchError(f"the pin of {model} was changed while the bench ran "
                                 f"({now}); the bench stops") from None
        if got.get("busy"):
            raise BenchError(f"{model} stayed in use by other requests, so the arm's pin "
                             "could not load it; run the bench while nothing else uses it")
    warm = _request(api, model, prompt_of(arm.prompt_tokens), max_tokens, say)
    if "error" in warm:
        warm = _request(api, model, prompt_of(arm.prompt_tokens), max_tokens, say)
    if "error" in warm:
        out = {"nodes": list(arm.nodes), "cuts": list(arm.cuts),
               "prompt_tokens": arm.prompt_tokens, "warm": warm, "requests": [],
               "failed": 0, "since": _quiet_seq(api),
               "error": f"warm request failed: {warm['error']}"}
        for k in ("ttft_s", "prefill_tok_s", "decode_tok_s", "completion_tokens"):
            out[k] = spread(())
        return out
    since = _quiet_seq(api)
    rows = [_request(api, model, prompt_of(arm.prompt_tokens), max_tokens, say)
            for _ in range(max(1, int(repeat)))]
    ok = _rows_ok(rows)
    out: dict = {"nodes": list(arm.nodes), "cuts": list(arm.cuts),
                 "prompt_tokens": arm.prompt_tokens, "warm": warm, "requests": rows,
                 "failed": len(rows) - len(ok), "since": since}
    for k in ("ttft_s", "prefill_tok_s", "decode_tok_s", "completion_tokens"):
        out[k] = spread(r[k] for r in ok)
    split = _split_of(api.get(f"/v1/cluster/ledger?since={since}"), model, file)
    if split is None:
        out["error"] = f"{model} is not split on the server"
        return out
    out["placed"] = {"nodes": split["nodes"], "cuts": split["cuts"]}
    if (tuple(split["nodes"]), tuple(split["cuts"])) != (arm.nodes, arm.cuts):
        out["error"] = (f"{model} is split over {', '.join(split['nodes'])} at "
                        f"{split['cuts']}, not at the arm's placement")
    elif not ok:
        out["error"] = "every timed request failed"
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
          max_tokens: int = 64, repeat: int = 3, restore_wait: float = RESTORE_WAIT_S,
          log=None) -> dict:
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
    # The pin of this very file, as the plan route reads it.
    before = base.get("pin") or None
    if isinstance(before, dict) and before.get("bench"):
        raise BenchError(f"another bench is running on {model} (its arm's pin is "
                         f"{_pin_text(before)}); run this one once it ends, or if none runs, "
                         f"drop the pin with: {_restore_command(api, model, None)}")
    say(f"links: {repeat} checks of each paired Mac")
    links = measure_links(api, repeat)
    arms, skipped = plan_arms(api, model, base, me, links, sweep=sweep, cuts=cuts, steps=steps,
                              prompt_tokens=prompt_tokens)
    if not arms:
        raise BenchError("no arm of the sweep fits: " +
                         "; ".join(f"{s['cuts']}: {s['why']}" for s in skipped))
    step = base["plan"].get("chunk")
    over = [a.prompt_tokens for a in arms if sweep == "prefill-step" and isinstance(step, int)
            and not isinstance(step, bool) and a.prompt_tokens > step > 0]
    if over:
        say(f"the server's prefill step is {step} tokens, so prompts of "
            f"{', '.join(map(str, over))} tokens run as more than one chunk; a server started "
            "with a larger server.prefill_step_size measures larger chunks")
    pinner = _Pinner(api, model, before, wait=restore_wait, say=say)
    results: dict = {}
    restored = None
    try:
        for arm in arms:
            say(f"arm {arm.key}: {arm.prompt_tokens} prompt tokens, {repeat} requests")
            results[arm.key] = run_arm(api, model, file, arm, max_tokens=max_tokens,
                                       repeat=repeat, pinner=pinner, say=say)
    finally:
        if pinner.moved or pinner.unsure:
            restored = _restore(pinner, before, say)
    meta = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "partial": False,
            "gmlx": __version__, "url": getattr(api, "root", None), "node": me,
            "node_id": status.get("node_id"), "links": links, "skipped": skipped,
            "pin_restored": before, "restore": restored or "done",
            "best": best_of(results), "profile": None}
    config = {"model": model, "sweep": sweep, "cuts": [list(c) for c in cuts],
              "steps": [a.prompt_tokens for a in arms] if sweep == "prefill-step" else [],
              "prompt_tokens": prompt_tokens, "max_tokens": max_tokens, "repeat": repeat,
              "split": base.get("policy"), "prefill_step": step}
    models = [{"name": model, "file": file, "path": base["path"],
               "identity": base.get("identity"), "model_type": base.get("model_type"),
               "n_layers": base.get("n_layers"), "cuts": base.get("cuts")}]
    return {"meta": meta, "config": config, "models": models, "results": results}


def _prefill_points(rows) -> list:
    """Each arm's ``(tokens, seconds)`` prefill point of one Mac: its
    stages' median tokens and median seconds per layer, so a slow stage
    does not move it."""
    out = []
    for n in rows:
        x, y = n.get("prefill_median_tokens"), n.get("prefill_median_s")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
               for v in (x, y)):
            out.append((x, y))
    return out


def profile_doc(doc: dict, *, chip: str | None = None) -> dict:
    """The profile a bench document measured: each Mac's decode layer
    time, the median over the arms; its prefill time, the line fit over
    each arm's median stage (``profile.prefill_fit``); and each link's
    round trip and rate by its transport. ``chip`` names this Mac's chip."""
    from .profile import (_LEAST_RATE, _MOST_RATE, TRANSPORT, _num, node_entry,
                          prefill_fit, stamp)

    meta, (model,) = doc["meta"], doc["models"]
    arms = [r for r in doc["results"].values() if "error" not in r and r.get("measured")]
    per_node: dict = {}
    per_link: dict = {}
    for r in arms:
        for name, n in r["measured"].get("nodes", {}).items():
            per_node.setdefault(name, []).append(n)
        for name, by in r["measured"].get("links", {}).items():
            for via, row in by.items():
                per_link.setdefault((name, via), []).append(row or {})
    nodes: dict = {}
    for name, rows in sorted(per_node.items()):
        row = meta["links"].get(name) or {}
        mine = name == meta["node"]
        fixed, per = prefill_fit(_prefill_points(rows))
        per = _num(per)
        fixed = _num(fixed, zero=True) if per is not None else None
        dec = _num(spread(_num(n.get("decode_layer_s")) for n in rows)["median"])
        nodes[name] = node_entry(
            node_id=meta.get("node_id") if mine else row.get("node_id"),
            chip=chip if mine else row.get("chip"),
            decode_layer_s=dec,
            prefill_layer_s=per, prefill_fixed_s=fixed,
            decode_samples=sum(n.get("decode_samples") or 0 for n in rows),
            prefill_samples=sum(n.get("prefill_samples") or 0 for n in rows))
    links: dict = {}
    pinged = {(n, r.get("transport") or TRANSPORT): r for n, r in meta["links"].items()
              if r["up"]}
    for name, via in sorted(set(per_link) | set(pinged)):
        rows = per_link.get((name, via), [])
        rtt = spread(_num(x.get("rtt_s")) for x in rows)["median"]
        if rtt is None:
            rtt = _num(pinged.get((name, via), {}).get("rtt_s", {}).get("median"))
        bps = spread(_num(x.get("bytes_per_s"), _MOST_RATE, least=_LEAST_RATE)
                     for x in rows)["median"]
        entry = {"rtt_s": rtt, "bytes_per_s": bps,
                 "samples": sum(x.get("samples") or 0 for x in rows)}
        rs = sum(x.get("rate_samples") or 0 for x in rows)
        if rs > 0:
            entry["rate_samples"] = rs
        links.setdefault(name, {})[via] = entry
    return {"file": model["file"], "model_type": model["model_type"],
            "n_layers": model["n_layers"], "updated": stamp(), "source": "bench",
            "nodes": nodes, "links": links, "best": meta["best"]}
