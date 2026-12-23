"""The cluster's routes on a serving Mac, behind the server's API key as
every route but ``/health`` is:

- ``GET /v1/cluster``: this Mac's cluster settings, its Thunderbolt Bridge,
  its paired Macs (reached for their state with ``?check=1``), the splits
  it coordinates, the segments it holds for other Macs, the Macs it leaves
  out for now and the pins set at run time. With the cluster off in this
  process, ``enabled`` is false and ``reason`` says why. A server with
  no API key answers ``?check=1`` with 403 to a browser page of another
  site (``Sec-Fetch-Site: cross-site``), as an image tag would send it.
- ``POST /v1/cluster/plan``: the plan of a configured model, as
  ``gmlx cluster plan --json`` prints it. The body names ``model`` and may
  set ``ctx``, ``width``, ``nodes`` and ``cuts``; with neither of the last
  two, a pin set at run time plans as the next load runs (``pinned``).
  ``pin`` is the file's pin set at run time, or null.
- ``POST /v1/cluster/pin``: fix the Macs, the cuts or both of a configured
  model's next loads, which then split as under ``cluster: always``, and
  unload the model so the next request loads it so. A body with no
  ``nodes`` and no ``cuts`` drops the pin. A pin every load would refuse
  is refused before anything changes: 400 for cuts the model does not
  take, 409 for a model that a setting or its type keeps on one Mac.
  ``expect``, the pin the caller takes to be the file's now (null for
  none), makes the change only if it is: else 409 with the pin it has.
  ``learn: false`` keeps the splits made at the pin from saving what they
  measure (``gmlx.cluster.profile``); ``bench: true`` marks a bench arm's
  pin, which a pin shows.
- ``GET /v1/cluster/ledger``: the stage ledger of each hop of each split
  (``gmlx.cluster.ledger``), and each split's Mac layer times and link
  rates as a profile holds them (``measured``, ``gmlx.cluster.profile``).
  ``seq`` is the number of the last stage recorded; with ``?since=N`` the
  summaries and ``measured`` read only the stages after stage N.

The ``cluster`` section of ``/v1/metrics`` is :func:`node_view`, present
while the cluster runs.
"""
# No ``from __future__ import annotations``: FastAPI reads each route's
# ``Request`` annotation, imported where the routes are made.
import asyncio
import importlib
import logging
import os
import threading

_log = logging.getLogger(__name__)

_APP = "gmlx._vendor.mlx_vlm.server.app"
_FLAG = "_gmlx_cluster_route"
# Held from a pin's check of ``expect`` until it is stored.
_PIN_LOCK = threading.Lock()

__all__ = ["install", "ledger_view", "node_view", "split_view"]


def _state():
    from gmlx.serve.patches import cluster as serve_cluster

    return serve_cluster.state()


def _entries(node) -> list:
    pool = node.pool
    if pool is None:
        return []
    return [e for e in pool.figures.entries if getattr(e, "split", None) is not None]


def _hop_view(hop, *, ledger: bool) -> dict:
    view = {"peer": str(hop.peer), "start": hop.start, "end": hop.end,
            "headroom_bytes": hop.headroom_bytes, "cache_bytes": int(hop.cache_bytes),
            "broken": hop.broken, "draining": bool(hop.draining)}
    if ledger:
        view["ledger"] = hop.ledger.summary()
    return view


def _pin_doc(pins, learn: bool = True, bench: bool = False) -> dict | None:
    if pins is None:
        return None
    doc = {"nodes": list(pins.nodes), "cuts": list(pins.cuts)}
    if not learn:
        doc["learn"] = False
    if bench:
        doc["bench"] = True
    return doc


def split_view(entry, *, ledger: bool = True) -> dict:
    """One split model this Mac coordinates: its Macs and cuts, its state
    and each hop, with the hop's stage ledger when ``ledger``."""
    split = entry.split
    plan = split.plan
    coord = plan.coordinator
    file = os.path.basename(str(entry.model_path))
    return {"model": getattr(entry, "loaded_as", None) or file, "file": file,
            "nodes": list(plan.nodes), "cuts": list(plan.cuts),
            "coordinator": coord.node,
            "coordinator_index": plan.coordinator_index,
            "coordinator_range": [coord.start, coord.end],
            "thin": bool(plan.thin),
            "broken": split.broken, "draining": bool(split.draining or entry.draining),
            "remote_bytes": split.remote_bytes(),
            "hops": [_hop_view(h, ledger=ledger) for h in split.hops]}


def node_view(node) -> dict:
    """The running cluster of this server: where it listens, its splits,
    the segments it holds for other Macs, the Macs it leaves out and the
    pins set at run time. While its port is held by another process, the
    cluster is off: ``enabled`` false, ``reason`` why, and ``waiting``
    whether the server tries the port again."""
    lst, splits = node.listener, node.splits
    reason = node.reason()
    if reason is not None:
        return {"enabled": False, "reason": reason, "name": node.name, "listening": False,
                "port": lst.port, "addresses": [], "waiting": node.off is None}
    view = {"enabled": True, "name": node.name,
            "node_id": splits.node_id if splits is not None else _node_id(node.home),
            "listening": bool(lst.active), "port": lst.port,
            "addresses": list(lst.addresses) if lst.active else []}
    view["splits"] = [split_view(e) for e in _entries(node)]
    view["segments"] = node.hosting.stat()[0]["segments"]
    view["down"] = splits.down_view() if splits is not None else []
    view["pins"] = splits.pins_view() if splits is not None else []
    return view


def _node_id(home) -> str | None:
    """This Mac's node id, or None while the pairing store cannot be read."""
    from .pairing import PairingError

    try:
        return home.node_id()
    except (PairingError, OSError):
        return None


def ledger_view(node, since: int = 0) -> dict:
    """The stage ledger of each hop of each split this Mac coordinates,
    and what it says of each Mac and link, from the stages recorded after
    stage number ``since``; ``seq`` is the number of the last one."""
    from .ledger import seq
    from .profile import measure

    last = seq()
    out = []
    for e in _entries(node):
        view = split_view(e, ledger=False)
        view["hops"] = [{"peer": str(h.peer), "start": h.start, "end": h.end,
                         **h.ledger.summary(since)} for h in e.split.hops]
        view["measured"] = measure(e.split, since)
        out.append(view)
    return {"seq": last, "splits": out}


# The routes.

def _error(status: int, message: str, err_type: str = "invalid_request_error", **extra):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=status,
                        content={"error": {"message": message, "type": err_type}, **extra})


def _authed(request) -> None:
    importlib.import_module(_APP)._require_management_api_key(request)


def _cross_site(request) -> bool:
    """Whether a browser sent ``request`` from a page of another site,
    as an image tag does, to a server with no API key. A server with a
    key has checked it, and a client that is not a browser sends no
    ``Sec-Fetch-Site``."""
    from gmlx.serve.patches import hardening

    # gmlx serve enforces server.api_key via hardening middleware (which sets
    # hardening._AUTH_FLAG on app.state without setting the vendor env key).
    if (getattr(request.app.state, hardening._AUTH_FLAG, False)
            or importlib.import_module(_APP)._server_api_key() is not None):
        return False
    return request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site"


async def _body(request) -> dict:
    """The request's JSON object; ValueError for anything else."""
    import json

    raw = await request.body()
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        raise ValueError("the body is not JSON") from None
    if not isinstance(body, dict):
        raise ValueError("the body is a JSON object")
    return body


_MAX_PLAN_CTX = 1 << 24
_MAX_PLAN_WIDTH = 1 << 16


def _int_or_none(body: dict, key: str, *, hi: int | None = None) -> int | None:
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"{key} is a positive integer, got {v!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{key} is too large (at most {hi})")
    return v


def _pin_fields(body: dict) -> tuple:
    """The body's ``nodes`` and ``cuts``: each a list, comma-separated
    text or absent."""
    from .cli import PinError

    out = []
    for key in ("nodes", "cuts"):
        v = body.get(key)
        if v is not None and not isinstance(v, (str, list)):
            raise PinError(f"{key} is a list, got {v!r}")
        out.append(v)
    return tuple(out)


def _model(body: dict):
    """``(model id, path, resolved model)`` of the body's configured
    ``model``. ValueError for none; LookupError for one the config does
    not serve."""
    from gmlx.serve import bridge_vlm as serving

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model is required: a model id of the config")
    try:
        path, rm = serving.resolve_request_model(model)
    except (KeyError, ValueError) as e:
        raise LookupError(str(e).strip("'\"") or f"no model {model!r}") from None
    if not str(path).lower().endswith(".gguf"):
        raise ValueError(f"{model} is not a GGUF, so it does not split")
    return model, str(path), rm


def _settings(cfg):
    from gmlx.config import ClusterCfg

    return getattr(cfg, "cluster", None) or ClusterCfg()


def status(check: bool) -> dict:
    """``GET /v1/cluster``."""
    from .cli import status_doc
    from .pairing import ClusterHome
    from .push import push_folder

    from gmlx.serve import bridge_vlm as serving
    from gmlx.serve.patches.cluster import STORE_UNREAD

    node, off, cfg = _state()
    ccfg = node.ccfg if node is not None else _settings(cfg)
    home = node.home if node is not None else ClusterHome()
    live_cfg = cfg if cfg is not None else serving.server_config()
    pdir = push_folder(live_cfg) if live_cfg is not None else None
    failed = []

    def on_unread(e) -> None:
        failed.append(e)
        _log_unread(e)

    doc = status_doc(ccfg, home, check=check, push_dir=pdir,
                     unread=STORE_UNREAD, on_unread=on_unread)
    if node is None:
        # A reason the store gave at the last reload yields to what the
        # store says now, so a store that became unreadable says so.
        store = ("no peer is paired", STORE_UNREAD)
        why = doc["reason"] if off in store and doc["reason"] in store else off
        doc.update(enabled=False, reason=why or doc["reason"])
        return doc
    doc.update(node_view(node))
    if not doc["enabled"] and not doc["waiting"]:
        return doc
    # Whatever turned it on, cluster.enabled or a paired peer, a running
    # cluster whose store cannot be read now says so. A node that waits
    # for its port keeps the wait's reason, and the note below, as it
    # binds once the pairing ends and runs until a restart.
    if failed and doc["enabled"]:
        doc["reason"] = STORE_UNREAD_RUNNING
    live = serving.server_config()
    if live is not None and _settings(live).enabled is False:
        doc["note"] = ("cluster.enabled is false in the config; the cluster runs until "
                       "this server restarts")
    return doc


# The reason of a cluster that runs while the store it started from
# cannot be read now.
STORE_UNREAD_RUNNING = ("the cluster runs from the config it started with; the pairing store "
                        "could not be read since, so no paired Mac is listed; the server log "
                        "says why")
_logged_unread: str | None = None


def _log_unread(e) -> None:
    """Log an unreadable pairing store that a status read found, once for
    each error that the last reload did not log already."""
    global _logged_unread
    from gmlx.serve.patches import cluster as patch

    msg = str(e)
    if msg in (_logged_unread, patch._STORE_ERROR):
        return
    _logged_unread = msg
    _log.warning("cluster: the pairing store could not be read: %s", msg)


def plan(body: dict) -> dict:
    """``POST /v1/cluster/plan``."""
    from .cli import plan_doc
    from .pairing import ClusterHome

    node, _off, cfg = _state()
    model, path, rm = _model(body)
    ccfg = node.ccfg if node is not None else _settings(cfg)
    home = node.home if node is not None else ClusterHome()
    nodes, cuts = _pin_fields(body)
    # With neither in the body, a pin set at run time plans as the next
    # load runs.
    splits = node.splits if node is not None else None
    current, learn = splits.pin_state(path) if splits is not None else (None, True)
    pinned = current if nodes is None and cuts is None else None
    if pinned is not None:
        nodes, cuts = list(pinned.nodes), list(pinned.cuts)
    from .cli import explicit_budget_bytes

    pool = node.pool if node is not None else None
    pool_budget = (getattr(pool, "_budget", None)
                   if (pool is not None and getattr(pool, "_explicit_budget", True))
                   else None)
    budget_bytes = int(pool_budget) if pool_budget else explicit_budget_bytes(cfg)
    doc = plan_doc(model, path, rm, ccfg, home,
                   ctx=_int_or_none(body, "ctx", hi=_MAX_PLAN_CTX),
                   width=_int_or_none(body, "width", hi=_MAX_PLAN_WIDTH),
                   nodes=nodes, cuts=cuts, flags=("nodes", "cuts"),
                   step=getattr(cfg, "prefill_step_size", None) if cfg is not None else None,
                   budget_bytes=budget_bytes)
    doc["pinned"] = pinned is not None
    doc["pin"] = _pin_doc(current, learn, splits is not None and splits.bench_pinned(path))
    return doc


class Refused(Exception):
    """A request the cluster's state cannot take (409)."""


class PinChanged(Refused):
    """A pin whose ``expect`` is not the file's pin now (409), which
    ``pin`` holds."""

    def __init__(self, message: str, pin):
        super().__init__(message)
        self.pin = pin


def _expected(body: dict):
    """``(whether the body has expect, the pin it expects, optional (learn, bench))``."""
    from .cli import PinError, plan_pins

    if "expect" not in body:
        return False, None, None
    v = body["expect"]
    if v is None:
        return True, None, None
    if not isinstance(v, dict):
        raise PinError(f"expect is a pin or null, got {v!r}")
    pins, _forced = plan_pins(*_pin_fields(v), None, flags=("expect.nodes", "expect.cuts"))
    flags = None
    if "learn" in v or "bench" in v:
        e_bench = v.get("bench", False)
        if not isinstance(e_bench, bool):
            raise PinError("expect.learn and expect.bench are true or false")
        e_learn = v.get("learn", not e_bench)
        if not isinstance(e_learn, bool):
            raise PinError("expect.learn and expect.bench are true or false")
        flags = (e_learn, e_bench)
    return True, pins, flags


def pin(body: dict) -> dict:
    """``POST /v1/cluster/pin``."""
    from gmlx.serve.residency_types import ModelBusyError

    from .cli import PinError, check_pinned_nodes, plan_pins

    node, off, _cfg = _state()
    if node is None or node.splits is None:
        why = off if node is None else node.reason()
        raise Refused(f"the cluster is off in this process ({why or 'its port is taken'})")
    model, path, rm = _model(body)
    setting = getattr(rm, "cluster", None)
    if node.ccfg.coordinate == "never":
        raise Refused(f"this Mac does not coordinate a split (cluster.coordinate: never), so "
                      f"no pin applies to {model} here")
    if (getattr(setting, "split", None) or node.ccfg.split) == "never":
        raise Refused(f"{model} is cluster: never, so no pin applies to it")
    raw_nodes, raw_cuts = _pin_fields(body)
    pins, _forced = plan_pins(raw_nodes, raw_cuts, None, flags=("nodes", "cuts"))
    if pins is None and (raw_nodes is not None or raw_cuts is not None):
        raise PinError("nodes and cuts cannot both be empty; omit them to drop a pin")
    learn, bench = body.get("learn", True), body.get("bench", False)
    for k, v in (("learn", learn), ("bench", bench)):
        if not isinstance(v, bool):
            raise ValueError(f"{k} is true or false, got {v!r}")
    expects, expected, expected_flags = _expected(body)
    check_pinned_nodes(pins, node.name, node.home.peers())
    if pins is not None:
        _check_pin(model, path, rm, pins, me=node.name)
    effective_learn = learn and not bench
    with _PIN_LOCK:
        now, now_learn = node.splits.pin_state(path)
        now_bench = node.splits.bench_pinned(path)
        if expects and (now != expected or (
                expected_flags is not None and (now_learn, now_bench) != expected_flags)):
            raise PinChanged(f"the pin of {model} is not the one expected: it is "
                             f"{_pin_text(now) if now is not None else 'none'}",
                             _pin_doc(now, now_learn, now_bench))
        node.splits.pin(path, pins, learn=effective_learn, bench=bench)
    busy = False
    evicted = False
    try:
        # The model reloads at the pin, so a POST /v1/keep mark stays.
        evicted = bool(node.pool.evict(path, ignore_retained=True, keep_mark=True))
    except ModelBusyError:
        busy = True
    if evicted:
        from gmlx.serve.patches.routes import _release_preload_holds

        _release_preload_holds(node.pool, path, only_evicted=True)
    _log.info("cluster: %s %s%s", os.path.basename(path),
              f"is pinned to {_pin_text(pins)}" if pins is not None else "has no pin",
              "; it loads so once its requests end and it unloads" if busy else "")
    return {"model": model, "file": os.path.basename(path),
            "pin": _pin_doc(pins, effective_learn, bench),
            "evicted": evicted, "busy": busy}


def _check_coord(spec, pins, me: str | None) -> None:
    """Validate coordinator placement constraints for ``pins`` on ``me``."""
    from .cli import PinError
    from .placement import _coord_ok

    if not me:
        return
    if pins.nodes:
        if me not in pins.nodes:
            return
        coord_idx = pins.nodes.index(me)
        if spec.coordinator_first_only and coord_idx != 0:
            why = spec.coordinator_reason or "this model keeps layer 0 on the coordinator"
            raise PinError(f"nodes: {me} cannot sit at position {coord_idx + 1}: {why}")
        if pins.cuts:
            bnds = list(zip((0, *pins.cuts), (*pins.cuts, spec.n_layers)))
            if coord_idx < len(bnds) and not _coord_ok(
                    spec, bnds[coord_idx][0], bnds[coord_idx][1], coord_idx):
                why = spec.coordinator_reason or "the coordinator needs different layers"
                a, b = bnds[coord_idx]
                span = f"layer {a}" if b - a == 1 else f"layers {a}-{b - 1}"
                raise PinError(f"cuts: {me} cannot hold {span}: {why}")
    elif pins.cuts:
        bnds = list(zip((0, *pins.cuts), (*pins.cuts, spec.n_layers)))
        if not any(_coord_ok(spec, a, b, i) for i, (a, b) in enumerate(bnds)):
            why = spec.coordinator_reason or "no segment satisfies the coordinator constraints"
            raise PinError(f"cuts: no position for {me} satisfies the model: {why}")


def _check_pin(model: str, path: str, rm, pins, *, me: str | None = None) -> None:
    """Refuse, before the pin is stored or the model unloads, a pin that
    every later load would refuse: by the GGUF's layers and the model's
    settings, which do not change while the server runs. PinError (400)
    for cuts that are not legal cuts of the model; Refused (409) for a
    model no split takes, naming what keeps it on one Mac."""
    from gmlx.config import env_for

    from .cli import PinError
    from .errors import ClusterRefusal
    from .placement import model_spec
    from .prepare import kept_here, split_env
    from .segment import split

    why, drop_vision = kept_here(rm, env_for(rm), "always", path)
    if why is not None:
        raise Refused(f"a pin cannot split {model}: {why} keeps it on one Mac; remove that "
                      "setting first")
    mmproj = None if drop_vision else getattr(rm, "mmproj", None)
    spec = None
    if mmproj:
        try:
            spec = _vision_spec(path, str(mmproj), getattr(rm, "rope_scaling", None),
                                split_env(env_for(rm), rm))
        except ClusterRefusal as e:
            # A pin splits as cluster: always does: a model whose mmproj
            # the folder scan paired splits without it when its vision
            # does not split.
            if getattr(rm, "mmproj_paired", False):
                spec = None
            else:
                raise Refused(f"a pin cannot split {model}: {e}") from None
        if spec is not None:
            try:
                if pins.cuts:
                    split(spec, pins.cuts)
                _check_coord(spec, pins, me)
            except (ValueError, PinError) as e:
                if getattr(rm, "mmproj_paired", False):
                    # Check whether the pin is valid for text-only (for example
                    # a cut inside Qwen3-VL deepstack layers or non-first
                    # coordinator); if not, refuse with PinError.
                    try:
                        _mt, text_spec = model_spec(path)
                        if pins.cuts:
                            split(text_spec, pins.cuts)
                        _check_coord(text_spec, pins, me)
                    except (ClusterRefusal, ValueError, PinError):
                        msg = str(e) if isinstance(e, PinError) else f"cuts: {e}"
                        raise PinError(msg) from None
                    spec = text_spec
                else:
                    msg = str(e) if isinstance(e, PinError) else f"cuts: {e}"
                    raise PinError(msg) from None
    if spec is None:
        try:
            _model_type, spec = model_spec(path)
        except ClusterRefusal as e:
            raise Refused(f"a pin cannot split {model}: {e}") from None
    if not spec.cuts:
        raise Refused(f"a pin cannot split {model}: it has no legal cut")
    if pins.cuts:
        try:
            split(spec, pins.cuts)
        except ValueError as e:
            raise PinError(f"cuts: {e}") from None
    _check_coord(spec, pins, me)


def _vision_spec(path: str, mmproj: str, rope=None, env=None):
    """The ClusterSpec of the language model a split of ``path`` with the
    vision of ``mmproj`` runs, its config built under the model's rope
    options ``rope`` and env window ``env`` as a split's make builds it. Raises ClusterRefusal
    when no split keeps that vision or its split cannot be built."""
    from gmlx.load.rope_scaling import override_scope

    from .errors import ClusterError, ClusterRefusal
    from .vision import spec_of, vision_split

    try:
        with override_scope(rope):
            vision = vision_split(path, mmproj, env)
        if vision is None:
            raise ClusterRefusal(f"no split keeps the vision of {os.path.basename(mmproj)}")
        return spec_of(vision)[1]
    except ClusterError:
        raise
    except Exception as e:  # noqa: BLE001 - as a build takes it
        raise ClusterRefusal(f"the config of {os.path.basename(path)} with "
                             f"{os.path.basename(mmproj)} cannot be built: {e}") from None


def _pin_text(pins) -> str:
    parts = []
    if pins.nodes:
        parts.append(", ".join(pins.nodes))
    if pins.cuts:
        parts.append("cut at " + ", ".join(str(c) for c in pins.cuts))
    return "; ".join(parts)


def ledger(since: int = 0) -> dict:
    """``GET /v1/cluster/ledger``."""
    node, off, _cfg = _state()
    if node is None or node.reason() is not None:
        return {"enabled": False, "reason": off if node is None else node.reason(),
                "splits": []}
    return {"enabled": True, **ledger_view(node, since)}


def install(app) -> None:
    """Add the cluster's routes to ``app``. Idempotent."""
    from fastapi import Request

    from .cli import PinError
    from .errors import ClusterError
    from .pairing import PairingError

    def run(fn, *args):
        try:
            return fn(*args)
        except PinError as e:
            return _error(400, str(e))
        except PinChanged as e:
            return _error(409, str(e), "conflict", pin=e.pin)
        except Refused as e:
            return _error(409, str(e), "conflict")
        except LookupError as e:
            return _error(404, str(e), "not_found_error")
        except PairingError as e:
            # The store's path and the parser's words stay in the log,
            # once for each error, so a client that polls fills no log.
            from gmlx.serve.patches.cluster import STORE_UNREAD

            _log_unread(e)
            return _error(500, STORE_UNREAD, "server_error")
        except (ClusterError, ValueError) as e:
            return _error(422 if isinstance(e, ClusterError) else 400, str(e))

    async def cluster_status(request: Request):
        _authed(request)
        check = request.query_params.get("check", "") in ("1", "true", "yes")
        if check and _cross_site(request):
            return _error(403, "?check=1 reaches the paired Macs, and a page of another "
                               "site may not ask for that", "permission_error")
        return await asyncio.to_thread(run, status, check)

    async def cluster_plan(request: Request):
        _authed(request)
        try:
            body = await _body(request)
        except ValueError as e:
            return _error(400, str(e))
        return await asyncio.to_thread(run, plan, body)

    async def cluster_pin(request: Request):
        _authed(request)
        try:
            body = await _body(request)
        except ValueError as e:
            return _error(400, str(e))
        return await asyncio.to_thread(run, pin, body)

    async def cluster_ledger(request: Request):
        _authed(request)
        raw = request.query_params.get("since", "0")
        if not (raw.isascii() and raw.isdigit() and len(raw) <= 19):
            return _error(400, f"since is a stage number, got {raw[:40]!r}")
        # The percentiles sort up to KEEP stages per field, hop and phase.
        return await asyncio.to_thread(run, ledger, int(raw))

    for path, method, fn in (("/v1/cluster", "GET", cluster_status),
                             ("/v1/cluster/plan", "POST", cluster_plan),
                             ("/v1/cluster/pin", "POST", cluster_pin),
                             ("/v1/cluster/ledger", "GET", cluster_ledger)):
        if any(getattr(r, "path", None) == path and method in (getattr(r, "methods", None)
                                                               or ())
               and getattr(getattr(r, "endpoint", None), _FLAG, False)
               for r in app.router.routes):
            continue
        fn.__dict__[_FLAG] = True
        app.add_api_route(path, fn, methods=[method])
