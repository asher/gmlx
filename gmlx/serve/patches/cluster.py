"""The cluster in a serving process.

With the cluster on (``gmlx.cluster.enabled``: a peer paired, or
``cluster.enabled`` set, and ``GMLX_CLUSTER`` not ``0``), the server's
startup starts this Mac's cluster listener and hosts on it the segments
paired Macs place here (``gmlx.cluster.host.Hosting``), gives the pool
the splits it may make of a model too big for this Mac
(``gmlx.cluster.prepare.Splits``) and ``cluster.drain_wait_s``, and
advertises the listener on the Thunderbolt bridge when
``cluster.discover`` is on. A port another process holds, such as a
second server on this Mac, leaves the cluster off in this one, with one
log line. The server's shutdown stops the advert, then the listener,
which ends every link and frees its caches, then the hosting, which
unloads the segments left, and takes the splits back from the pool, so
no new split is made.

A segment's GGUF is looked up by its file name in ``cluster.push_dir``,
then each ``server.model_dirs`` entry, then the folder of each configured
model, and taken only when its identity is the one the LOAD names.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import os

_log = logging.getLogger(__name__)

_SERVER = "gmlx._vendor.mlx_vlm.server"

# The node this process runs while the server is up, or None.
_NODE: "ServeNode | None" = None


class ServeNode:
    """This process's listener, the hosting on it and its advert."""

    def __init__(self, listener, hosting, advert=None, pool=None, splits=None):
        self.listener = listener
        self.hosting = hosting
        self.advert = advert
        self.pool = pool
        self.splits = splits

    def stop(self) -> None:
        """Stop the advert, the listener, then the hosting, then take the
        splits back from the pool; each step runs whatever the one before
        it raised."""
        try:
            if self.advert is not None:
                self.advert.stop()
        finally:
            try:
                self.listener.stop()
            finally:
                try:
                    self.hosting.close()
                finally:
                    if self.pool is not None and \
                            getattr(self.pool, "splits", None) is self.splits:
                        self.pool.splits = None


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


def start_cluster(cfg, pool, *, model_paths=(), home=None, addresses=None
                  ) -> ServeNode | None:
    """Start the listener of ``cfg.cluster`` and host segments on it in
    ``pool``. None, with the cluster off in this process, when the cluster
    is off or the listener cannot bind (its line logged). ``addresses``
    binds exactly those, and ``home`` is the pairing store, for tests."""
    from gmlx import cluster
    from gmlx.cluster import discovery
    from gmlx.cluster.host import Hosting, resolve_in
    from gmlx.cluster.identity import default_name
    from gmlx.cluster.link import Timeouts
    from gmlx.cluster.listener import Listener
    from gmlx.cluster.pairing import ClusterHome
    from gmlx.cluster.prepare import Splits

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
    if not lst.start():
        hosting.close()
        return None
    splits = Splits(home, ccfg, name=name)
    pool.splits = splits
    pool.drain_wait_s = ccfg.drain_wait_s
    advert = None
    if ccfg.discover and ccfg.bind == "thunderbolt":
        bridge = discovery.thunderbolt_bridge()
        if bridge:
            advert = discovery.advertise(name, lst.port, bridge,
                                         {"node": home.node_id(), "proto": "1"})
    _log.info("cluster: %s listens on %s port %d and hosts segments for paired Macs",
              name, ", ".join(lst.addresses), lst.port)
    return ServeNode(lst, hosting, advert, pool=pool, splits=splits)


def stop_cluster() -> None:
    """Stop the node the server started, if any."""
    global _NODE
    node, _NODE = _NODE, None
    if node is not None:
        node.stop()


def _start(cfg) -> None:
    global _NODE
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


def prepare_cluster(cfg) -> None:
    """Start the cluster with the server and stop it with the server. The
    serve path calls this before uvicorn starts. Whether the cluster runs
    is read on the event loop's thread first: off, as with no peer paired,
    the server starts and stops as it does without a cluster, with no
    thread made and no line logged."""
    from gmlx.upstream.patching import link

    app = importlib.import_module(f"{_SERVER}.app").app
    original = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_):
        on = _enabled(cfg)
        if on:
            await asyncio.to_thread(_start, cfg)
        try:
            async with original(app_) as state:
                yield state
        finally:
            if on:
                await asyncio.to_thread(stop_cluster)

    # Linked, as the session sockets' lifespan is: each wraps the one
    # below it.
    app.router.lifespan_context = link(lifespan, original)
