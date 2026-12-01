"""The cluster in a serving process.

With the cluster on (``gmlx.cluster.enabled``: a peer paired, or
``cluster.enabled`` set, and ``GMLX_CLUSTER`` not ``0``), the server's
startup starts this Mac's cluster listener and hosts on it the segments
paired Macs place here (``gmlx.cluster.host.Hosting``), gives the pool
the splits it may make of a model too big for this Mac
(``gmlx.cluster.prepare.Splits``) and ``cluster.drain_wait_s``, and
advertises the listener on the Thunderbolt bridge when
``cluster.discover`` is on. A port another process holds leaves the
cluster off in this one, with one log line. When that process is a
``gmlx cluster pair`` waiting for its code (``ClusterHome.pairing_holds``),
the server tries the port again every ``RETRY_S`` until it binds, for as
long as the pairing holds it; once the pairing ends with the port still
taken, or when another server holds it, the cluster stays off until this
server restarts, so a server that waits never takes the port of one that
restarts. ``gmlx serve --no-cluster`` keeps the cluster
off. The server's shutdown takes the splits back from the pool, so no
new split is made, and closes each split the pool holds, so its followers
free their layers at once; then it stops the advert, then the listener,
which ends every link and frees its caches, then the hosting, which
unloads the segments left.

The cluster's routes (``gmlx.cluster.routes``) and the ``cluster``
section of ``/v1/metrics`` read the node this module keeps.

A segment's GGUF is looked up by its file name in ``cluster.push_dir``,
then each ``server.model_dirs`` entry, then the folder of each configured
model, and taken only when its identity is the one the LOAD names.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import math
import os
import threading

_log = logging.getLogger(__name__)

_SERVER = "gmlx._vendor.mlx_vlm.server"

# Seconds between tries of a cluster port another process holds.
RETRY_S = 5.0

# The node this process runs while the server is up, or None.
_NODE: "ServeNode | None" = None
# Why the cluster is off in this process, while no node runs.
_OFF: str | None = None
# The config the server runs, for the routes.
_CFG = None


class ServeNode:
    """This process's listener, the hosting on it and its advert, and the
    splits the pool makes once the listener runs."""

    def __init__(self, listener, hosting, advert=None, pool=None, splits=None, *,
                 home=None, ccfg=None, name: str = ""):
        self.listener = listener
        self.hosting = hosting
        self.advert = advert
        self.pool = pool
        self.splits = splits
        self.home = home
        self.ccfg = ccfg
        self.name = name or getattr(listener, "name", "")
        # Set once the listener runs.
        self.bound = threading.Event()
        # Why the listener does not run yet, while it waits for its port.
        self.waiting: str | None = None
        # Why the cluster is off in this process for good: its port is
        # held by a process other than a waiting pairing.
        self.off: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._retry: threading.Thread | None = None

    def listening(self) -> None:
        """The listener runs: give the pool its splits, advertise, and say
        where it listens."""
        from gmlx.cluster import discovery
        from gmlx.cluster.prepare import Splits

        ccfg, lst = self.ccfg, self.listener
        with self._lock:
            if self._stop.is_set():
                return
            self.waiting = None
            if self.splits is None:
                self.splits = Splits(self.home, ccfg, name=self.name)
            if self.pool is not None:
                self.pool.splits = self.splits
                self.pool.drain_wait_s = ccfg.drain_wait_s
            if ccfg.discover and ccfg.bind == "thunderbolt":
                bridge = discovery.thunderbolt_bridge()
                if bridge:
                    self.advert = discovery.advertise(
                        self.name, lst.port, bridge, {"node": self.home.node_id(),
                                                      "proto": "1"})
            self.bound.set()
        _log.info("cluster: %s listens on %s port %d and hosts segments for paired Macs",
                  self.name, ", ".join(lst.addresses), lst.port)

    def reason(self) -> str | None:
        """Why the cluster is off in this process, or None once it runs."""
        if self.bound.is_set():
            return None
        return self.off or self.waiting

    def wait_for_port(self, retry_s: float = RETRY_S) -> None:
        """Try the port again every ``retry_s`` on a thread of its own,
        until it binds, the server stops, or no pairing holds the port.
        The retries bind the addresses the first start looked up, so they
        run no lookup of the bridge."""
        def run():
            while not self._stop.wait(retry_s):
                if self.listener.start(retry=True, targets_ttl_s=math.inf):
                    if self._stop.is_set():
                        self.listener.stop()
                        return
                    self.listening()
                    return
                if self.home.pairing_holds(self.listener.port) is None:
                    self._stay_off(f"cluster port {self.listener.port} is still in use once "
                                   "the pairing that held it ended; the cluster is off in "
                                   "this process until this server restarts")
                    return
        self._retry = threading.Thread(target=run, daemon=True, name="gmlx-cluster-port")
        self._retry.start()

    def _stay_off(self, why: str) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            self.waiting, self.off = None, why
        _log.warning(why)

    def stop(self) -> None:
        """Take the splits back from the pool, so no new split is made,
        and close the ones it holds, waiting a bounded time for their
        UNLOADs (each follower frees its layers at once, where a link that
        only drops leaves them there for the follower's keep time); then
        stop the port's retries, the advert, the listener and the hosting.
        Each step runs whatever the one before it raised."""
        from gmlx.serve.residency_teardown import CLOSE_WAIT_S

        with self._lock:
            self._stop.set()
        pool = self.pool
        try:
            if pool is not None and self.splits is not None and \
                    getattr(pool, "splits", None) is self.splits:
                pool.splits = None
            close = getattr(pool, "close_splits", None)
            if callable(close) and not close(CLOSE_WAIT_S):
                _log.warning("cluster: a paired Mac did not answer the unload of its layers "
                             "within %.0f s; it frees them at its keep time", CLOSE_WAIT_S)
        finally:
            self._stop_rest()

    def _stop_rest(self) -> None:
        retry = self._retry
        if retry is not None and retry is not threading.current_thread():
            retry.join(30)
        try:
            if self.advert is not None:
                self.advert.stop()
        finally:
            try:
                self.listener.stop()
            finally:
                self.hosting.close()


def segment_dirs(cfg, model_paths=()) -> list[str]:
    """Where a LOAD's file is looked for, in order, each once."""
    ccfg = cfg.cluster
    out: list[str] = []
    for d in [ccfg.push_dir, *(cfg.model_dirs or ()),
              *(os.path.dirname(p) for p in model_paths if p)]:
        if not d:
            continue
        d = os.path.abspath(os.path.expanduser(os.path.expandvars(str(d))))
        if d not in out:
            out.append(d)
    return out


def start_cluster(cfg, pool, *, model_paths=(), home=None, addresses=None,
                  retry_s: float = RETRY_S) -> ServeNode | None:
    """Start the listener of ``cfg.cluster`` and host segments on it in
    ``pool``. None, with the cluster off in this process, when the cluster
    is off or the listener cannot bind (its line logged). A port another
    process holds gives a node with the cluster off (``ServeNode.reason``):
    one that tries the port again every ``retry_s`` while a waiting
    pairing holds it, else one that stays off. ``addresses`` binds exactly
    those, and ``home`` is the pairing store, for tests."""
    from gmlx import cluster
    from gmlx.cluster.host import Hosting, resolve_in
    from gmlx.cluster.identity import default_name
    from gmlx.cluster.link import Timeouts
    from gmlx.cluster.listener import Listener
    from gmlx.cluster.pairing import ClusterHome

    ccfg = cfg.cluster
    home = home if home is not None else ClusterHome()
    if not cluster.enabled(ccfg, home):
        return None
    name = ccfg.name or default_name()
    lst = Listener(home, name=name, port=ccfg.port, bind=ccfg.bind, addresses=addresses,
                   timeouts=Timeouts.from_cfg(ccfg))
    # Its handlers are in place before the port opens, so no peer meets a
    # listener that serves no segment.
    hosting = Hosting(lst, pool, resolve_in(segment_dirs(cfg, model_paths)))
    node = ServeNode(lst, hosting, pool=pool, home=home, ccfg=ccfg, name=name)
    # Quiet on a taken port, which this function says itself.
    if lst.start(retry=True):
        node.listening()
        return node
    if not lst.port_taken:
        hosting.close()
        return None
    if home.pairing_holds(lst.port) is None:
        # Another server, which may be restarting: waiting would take its
        # port, so the cluster stays off here.
        hosting.close()
        node.off = f"{lst.refusal} until this server restarts"
        _log.warning(node.off)
        return node
    node.waiting = (f"cluster port {lst.port} is held by a `gmlx cluster pair` waiting for "
                    "its code; the cluster is off in this process until the pairing ends")
    _log.warning("%s, and this server tries the port every %g s until then", node.waiting,
                 retry_s)
    node.wait_for_port(retry_s)
    return node


def stop_cluster() -> None:
    """Stop the node the server started, if any."""
    global _NODE
    node, _NODE = _NODE, None
    if node is not None:
        node.stop()


def _start(cfg) -> None:
    global _NODE, _OFF
    from gmlx.serve import bridge_vlm as serving

    pool = getattr(importlib.import_module(_SERVER), "_kq_residency_pool", None)
    if pool is None:
        return
    paths = [rm.path for rm in serving.resolved_models().values()]
    try:
        _NODE = start_cluster(cfg, pool, model_paths=paths)
    except Exception:  # noqa: BLE001 - the server runs without the cluster
        _log.warning("cluster: the listener did not start; the cluster is off in this "
                     "process", exc_info=True)
    if _NODE is None:
        _OFF = "the cluster listener did not start; see the server log"


def off_reason(cfg) -> str:
    """Why the cluster is off with ``cfg``: the environment, the config,
    or no peer paired."""
    from gmlx import cluster

    if cluster.off_by_env():
        return f"{cluster.ENV}=0"
    if getattr(cfg.cluster, "enabled", None) is False:
        return "cluster.enabled is false"
    return "no peer is paired"


def _enabled(cfg) -> bool:
    """Whether the cluster runs in this server (``gmlx.cluster.enabled``):
    the environment, the config and a stat of the pairing store."""
    from gmlx import cluster

    try:
        return cluster.enabled(cfg.cluster)
    except Exception:  # noqa: BLE001 - the server runs without the cluster
        _log.warning("cluster: the pairing store could not be read; the cluster is off "
                     "in this process", exc_info=True)
        return False


def prepare_cluster(cfg, *, off: bool = False) -> None:
    """Start the cluster with the server and stop it with the server. The
    serve path calls this before uvicorn starts; ``off`` is ``serve
    --no-cluster``. Whether the cluster runs is read on the event loop's
    thread first: off, as with no peer paired, the server starts and stops
    as it does without a cluster, with no thread made and no line logged."""
    global _CFG, _OFF
    from gmlx.upstream.patching import link

    app = importlib.import_module(f"{_SERVER}.app").app
    _CFG = cfg
    if off:
        _OFF = "serve --no-cluster"
        return
    original = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_):
        global _OFF
        on = _enabled(cfg)
        if on:
            await asyncio.to_thread(_start, cfg)
        else:
            _OFF = off_reason(cfg)
        try:
            async with original(app_) as state:
                yield state
        finally:
            if on:
                await asyncio.to_thread(stop_cluster)

    # Linked, as the session sockets' lifespan is: each wraps the one
    # below it.
    app.router.lifespan_context = link(lifespan, original)


def node() -> ServeNode | None:
    """The node this server runs, or None."""
    return _NODE


def state() -> tuple:
    """``(node, why the cluster is off, config)`` of this server."""
    return _NODE, _OFF, _CFG
