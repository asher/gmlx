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
off. A server whose cluster is off by its config, for want of a paired
peer or after a start that failed reads the config and the pairing store
again at each reload (SIGHUP or ``POST /v1/reload``) and starts its
cluster once they turn it on, as the pair commands ask it to; it watches
nothing in between. A reload never stops a running cluster. The server's shutdown takes the
splits back from the pool, so no
new split is made, and closes each split the pool holds, so its followers
free their layers at once; then it stops the advert, then the listener,
which ends every link and frees its caches, then the hosting, which
unloads the segments left. All of it ends within ``STOP_S``, and a fifth
of a second more when the advert's shell has to be killed, so the
workers' stops at exit still fit inside gmlx serve stop's 15 s.

The cluster's routes (``gmlx.cluster.routes``) and the ``cluster``
section of ``/v1/metrics`` read the node this module keeps.

A segment's GGUF is looked up by its file name in ``cluster.push_dir``,
then each ``server.model_dirs`` entry, then the folder of each configured
model, of the config as the server's last reload left it, then in those
of its start, and taken only when its identity is the one the LOAD
names. The listener also takes the GGUFs paired Macs push
(``gmlx.cluster.push``), into ``cluster.push_dir``, else the first
``server.model_dirs`` entry.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import math
import os
import sys
import threading
import time

_log = logging.getLogger(__name__)

_SERVER = "gmlx._vendor.mlx_vlm.server"

# Seconds between tries of a cluster port another process holds.
RETRY_S = 5.0
# The longest the cluster's part of the server's stop takes: what the
# workers' joins at exit (``gmlx.serve.exit_join``) leave of gmlx serve
# stop's 15 s before its SIGKILL. The splits' UNLOADs get CLOSE_WAIT_S of
# it.
STOP_S = 3.0

# The node this process runs while the server is up, or None.
_NODE: "ServeNode | None" = None
# Why the cluster is off in this process, while no node runs.
_OFF: str | None = None
# The config the server runs, for the routes.
_CFG = None
# Set while the server runs, between its lifespan's start and stop.
_LIVE = False
# Set while the cluster is off by the config, for want of a paired peer
# or after a start that failed, so a reload reads the config and the
# store again.
_RECHECK = False
# Whether the config the server started with is the one it registered,
# so the cluster follows the config each reload registers.
_FOLLOW = False
# Set during a reload's look, and set again if another look overlaps it,
# which the look then repeats.
_RECHECKING = False
_AGAIN = False
# Why the pairing store could not be read at the last look, or None.
_STORE_ERROR: str | None = None
# What the last reload on this thread said about the gmlx app's Local
# Network keys, in ``note``, for its response (:func:`take_keys_note`).
# Per thread, so a second reload never takes or clears the first one's.
_KEYS_NOTE = threading.local()
# Held by a reload's look and the lifespan's stop. Reentrant so a nested
# reload call on the same thread cannot self-deadlock.
_RECHECK_LOCK = threading.RLock()
# Synchronizes _NODE publication with stop_cluster() so a lifespan shutdown
# cancelling an in-flight to_thread(_start) stops the node instead of leaking it.
_NODE_LOCK = threading.RLock()
_START_GEN = 0
_LIFESPAN_GEN = threading.local()
# Signaled once cluster startup finishes or is skipped; starts set so
# standalone preload calls without prepare_cluster do not block.
_READY = threading.Event()
_READY.set()


def wait_cluster_ready(timeout: float | None = None) -> bool:
    """Wait until server cluster startup has attached ``pool.splits`` or
    determined the cluster is off."""
    return _READY.wait(timeout)

# The reasons the cluster is off that this module gives.
STORE_UNREAD = "the pairing store could not be read; the server log says why"
START_FAILED = "the cluster listener did not start; see the server log"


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
        # Set once the port's retries no longer start or stop the listener.
        self._retries_done = threading.Event()

    def listening(self) -> None:
        """The listener runs: give the pool its splits, advertise, and say
        where it listens. The bridge lookup and the advert run outside the
        node's lock, so a stop meanwhile never waits for them; an advert
        made once the node stopped is stopped here."""
        from gmlx.cluster import discovery
        from gmlx.cluster.prepare import Splits
        from gmlx.cluster.protocol import PROTO

        ccfg, lst = self.ccfg, self.listener
        with self._lock:
            if self._stop.is_set():
                return
            if self.splits is None:
                self.splits = Splits(self.home, ccfg, name=self.name)
            if self.pool is not None:
                pool_lock = getattr(self.pool, "_lock", None)
                ctx = pool_lock if pool_lock is not None else contextlib.nullcontext()
                with ctx:
                    self.pool.splits = self.splits
                    self.pool._splits_closed = False
                    self.pool.drain_wait_s = ccfg.drain_wait_s
            # Clear waiting only once Splits is ready, so a failure here cannot
            # leave reason() returning None while self.splits is still None.
            self.waiting = None
        advert = None
        if ccfg.discover and ccfg.bind == "thunderbolt":
            bridge = discovery.thunderbolt_bridge()
            if bridge:
                advert = discovery.advertise(self.name, lst.port, bridge,
                                             {"node": self.home.node_id(),
                                              "proto": str(PROTO)})
        with self._lock:
            stopped = self._stop.is_set()
            if not stopped:
                self.advert = advert
                self.bound.set()
        if stopped:
            if advert is not None:
                advert.stop()
            return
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
        run no lookup of the bridge before the port is ours."""
        def run():
            try:
                while not self._stop.wait(retry_s):
                    got = self._try_port()
                    if got is False:
                        continue
                    if got is None:
                        self._stay_off(f"cluster port {self.listener.port} is still in use "
                                       "once the pairing that held it ended; the cluster is "
                                       "off in this process until this server restarts")
                        return
                    if self._stop.is_set():
                        self.listener.stop()
                        return
                    self._retries_done.set()
                    self.listening()
                    return
            except Exception as e:  # noqa: BLE001 - keep node state coherent on retry error
                _log.warning("cluster: port retry failed: %s", e)
                with self._lock:
                    if self.pool is not None and self.splits is not None and \
                            getattr(self.pool, "splits", None) is self.splits:
                        self.pool.splits = None
                    self.splits = None
                    self.bound.clear()
                with contextlib.suppress(Exception):
                    self.listener.stop()
                self._stay_off(f"cluster failed while starting its listener ({e}); "
                               "the cluster is off in this process until this server restarts")
            finally:
                self._retries_done.set()
        self._retry = threading.Thread(target=run, daemon=True, name="gmlx-cluster-port")
        self._retry.start()

    def _try_port(self) -> bool | None:
        """Bind the port: True once it binds, False while a pairing still
        holds it, None when it stays taken and no pairing holds it. Before
        None it binds once more, since the pairing may have freed the port
        between the bind and the look at its note."""
        lst = self.listener
        if lst.start(retry=True, targets_ttl_s=math.inf):
            return True
        if self.home.pairing_holds(lst.port) is not None:
            return False
        return True if lst.start(retry=True, targets_ttl_s=math.inf) else None

    def _stay_off(self, why: str) -> None:
        """The cluster stays off in this process: the node says why, and the
        hosting, with its store of peer snapshots, closes as it does when
        the server stops."""
        with self._lock:
            if self._stop.is_set():
                return
            self.waiting, self.off = None, why
        _log.warning(why)
        self.hosting.close()

    def stop(self, *, shutdown: bool = True) -> None:
        """Take the splits back from the pool, so no new split is made,
        and close the ones it holds, waiting up to CLOSE_WAIT_S for their
        UNLOADs (each follower frees its layers at once, where a link that
        only drops leaves them there for the follower's keep time) and
        hanging up the links of those still sending; then stop the port's
        retries, the advert, the listener and the hosting. All of it ends
        within STOP_S, and a fifth of a second more when the advert's shell
        has to be killed: no step waits past that for a thread or the build
        lock. Each step runs whatever the one before it raised. With
        ``shutdown=False`` (failed cluster startup rollback), the pool is
        not marked ``_splits_closed`` so single-Mac models keep serving."""
        from gmlx.serve.residency_teardown import CLOSE_WAIT_S

        deadline = time.monotonic() + STOP_S
        with self._lock:
            self._stop.set()
        pool = self.pool
        try:
            if pool is not None and self.splits is not None and \
                    getattr(pool, "splits", None) is self.splits:
                pool.splits = None
            close = getattr(pool, "close_splits", None)
            if callable(close):
                import inspect

                params = inspect.signature(close).parameters
                has_shutdown = ("shutdown" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                ))
                if has_shutdown:
                    closed = close(CLOSE_WAIT_S, shutdown=shutdown)
                else:
                    closed = close(CLOSE_WAIT_S) if shutdown else True
                if not closed:
                    _log.warning("cluster: a paired Mac did not answer the unload of its layers "
                                 "within %.0f s; it frees them at its keep time", CLOSE_WAIT_S)
        finally:
            self._stop_rest(deadline)

    def _stop_rest(self, deadline: float | None = None) -> None:
        def left(most: float) -> float:
            return most if deadline is None else max(0.0, min(most, deadline -
                                                              time.monotonic()))
        # The listener stops once the port's retries no longer start it;
        # the advert a retry makes after that stops on its own, as does a
        # listener a retry starts once the stop has stopped waiting.
        retry = self._retry
        if retry is not None and retry is not threading.current_thread():
            self._retries_done.wait(left(30))
        try:
            if self.advert is not None:
                self.advert.stop(left(10))
        finally:
            try:
                self.listener.stop(deadline=deadline)
            finally:
                self.hosting.close(deadline=deadline)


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


def _live_dirs(cfg, model_paths=(), live=None):
    """Where a LOAD's file is looked for: :func:`segment_dirs` of the
    config and models the server runs as its last reload left them, then
    those of its start, when ``cfg`` is the config the server registered
    (``live``, see :func:`_live_config`); else the folders of ``cfg`` and
    ``model_paths``."""
    from gmlx.serve import bridge_vlm as serving

    first = segment_dirs(cfg, model_paths)
    live = _live_config(cfg, live)
    if not callable(live):
        return first

    def dirs() -> list[str]:
        paths = [rm.path for rm in serving.resolved_models().values()]
        now = segment_dirs(live(), paths)
        return now + [d for d in first if d not in now]
    return dirs


def _live_config(cfg, live=None):
    """A call that gives the server's config as its last reload left it,
    when ``cfg`` is the config the server registered; else ``cfg``.
    ``live`` says which it is; None looks, which a reload that registers
    another config at the same moment can mislead."""
    from gmlx.serve import bridge_vlm as serving

    if not (serving.server_config() is cfg if live is None else live):
        return cfg
    return lambda: serving.server_config() or cfg


def start_cluster(cfg, pool, *, model_paths=(), home=None, addresses=None,
                  retry_s: float = RETRY_S, live: bool | None = None) -> ServeNode | None:
    """Start the listener of ``cfg.cluster`` and host segments on it in
    ``pool``. None, with the cluster off in this process, when the cluster
    is off or the listener cannot bind (its line logged). A port another
    process holds gives a node with the cluster off (``ServeNode.reason``):
    one that tries the port again every ``retry_s`` while a waiting
    pairing holds it, else one that stays off. ``live`` says whether
    ``cfg`` is the config the server registered (:func:`_live_config`).
    ``addresses`` binds exactly those, and ``home`` is the pairing store,
    for tests."""
    from gmlx import cluster
    from gmlx.cluster.host import Hosting, resolve_in
    from gmlx.cluster.identity import default_name
    from gmlx.cluster.link import Timeouts
    from gmlx.cluster.listener import Listener
    from gmlx.cluster.pairing import ClusterHome
    from gmlx.cluster.push import GB, Receiver, push_folder

    ccfg = cfg.cluster
    home = home if home is not None else ClusterHome()
    if not cluster.enabled(ccfg, home):
        return None
    name = ccfg.name or default_name()
    lst = Listener(home, name=name, port=ccfg.port, bind=ccfg.bind, addresses=addresses,
                   timeouts=Timeouts.from_cfg(ccfg))
    hosting = node = None
    try:
        # Its handlers are in place before the port opens, so no peer meets
        # a listener that serves no segment.
        dirs = _live_dirs(cfg, model_paths, live)
        hosting = Hosting(lst, pool, resolve_in(dirs),
                          coordinate=ccfg.coordinate,
                          reserve_bytes=int(ccfg.reserve_gb * (1 << 30)))
        Receiver(lst, push_folder(cfg), int(ccfg.push_reserve_gb * GB),
                 model_dirs=getattr(cfg, "model_dirs", None) or (),
                 held_dirs=dirs,
                 config=_live_config(cfg, live))
        node = ServeNode(lst, hosting, pool=pool, home=home, ccfg=ccfg, name=name)
        return _bind(node, retry_s)
    except BaseException:
        # Nothing of a start that raised is left to hold the port or the
        # pool at a later start.
        if node is not None:
            node.stop(shutdown=False)
        else:
            lst.stop()
            if hosting is not None:
                hosting.close()
        raise


def _bind(node: ServeNode, retry_s: float) -> ServeNode | None:
    """Bind the listener of ``node``, as :func:`start_cluster` says."""
    lst, hosting, home = node.listener, node.hosting, node.home
    # Quiet on a taken port, which this function says itself.
    if lst.start(retry=True):
        node.listening()
        return node
    if not lst.port_taken:
        hosting.close()
        return None
    if home.pairing_holds(lst.port) is None:
        # Another server, which may be restarting: waiting would take its
        # port, so the cluster stays off here. One more bind first, as a
        # pairing may have freed the port and taken its note back between
        # the bind and the look at the note.
        if lst.start(retry=True, targets_ttl_s=math.inf):
            node.listening()
            return node
        node.off = f"{lst.refusal} until this server restarts"
        _log.warning(node.off)
        hosting.close()
        return node
    node.waiting = (f"cluster port {lst.port} is held by a `gmlx cluster pair` waiting for "
                    "its code; the cluster is off in this process until the pairing ends")
    _log.warning("%s, and this server tries the port every %g s until then", node.waiting,
                 retry_s)
    node.wait_for_port(retry_s)
    return node


def stop_cluster() -> None:
    """Stop the node the server started, if any."""
    global _NODE, _START_GEN
    with _NODE_LOCK:
        _START_GEN += 1
        node, _NODE = _NODE, None
    _READY.set()
    if node is not None:
        node.stop()


def _start(cfg, *, live: bool | None = None) -> None:
    global _NODE, _OFF, _RECHECK
    from gmlx.serve import bridge_vlm as serving

    expected = getattr(_LIFESPAN_GEN, "gen", None)
    with _NODE_LOCK:
        if expected is not None:
            if _START_GEN != expected:
                return
            gen = expected
        else:
            gen = _START_GEN
    pool = getattr(importlib.import_module(_SERVER), "_kq_residency_pool", None)
    if pool is None:
        return
    paths = [rm.path for rm in serving.resolved_models().values()]
    node = None
    try:
        node = start_cluster(cfg, pool, model_paths=paths, live=live)
    except Exception:  # noqa: BLE001 - the server runs without the cluster
        _log.warning("cluster: the listener did not start; the cluster is off in this "
                     "process", exc_info=True)
    stale = False
    with _NODE_LOCK:
        if _START_GEN != gen:
            stale = True
        else:
            _NODE = node
    if stale:
        if node is not None:
            node.stop()
        return
    if node is None:
        with _RECHECK_LOCK:
            _OFF = START_FAILED
            # A later reload tries again.
            _RECHECK = True
        return
    _OFF = None
    if getattr(node, "off", None) is None:
        _ask_local_network(cfg.cluster)


def _start_lifespan(cfg, live: bool | None, gen: int) -> None:
    """Wrapper for lifespan startup that passes ``gen`` via thread-local
    storage so ``_start`` keeps its signature while closing any TOCTOU window
    against ``stop_cluster``."""
    with _NODE_LOCK:
        if _START_GEN != gen:
            return
    _LIFESPAN_GEN.gen = gen
    try:
        _start(cfg, live=live)
    finally:
        _LIFESPAN_GEN.gen = None


def _ask_local_network(ccfg) -> None:
    """Make macOS ask for the Local Network permission of the app this
    server runs under as its cluster starts, so the prompt shows now and
    not at a split's first dial (``gmlx.cluster.localnet``). Nothing for
    a loopback bind or a process that needs no permission."""
    from gmlx.cluster import discovery, localnet

    if discovery.is_loopback_bind(ccfg.bind) or localnet.holder().exempt:
        return
    localnet.raise_prompt()


def off_reason(cfg) -> str:
    """Why the cluster is off with ``cfg``: the environment, the config,
    a pairing store that cannot be read, or no peer paired."""
    from gmlx import cluster

    if cluster.off_by_env():
        return os.environ.get("GMLX_CLUSTER_OFF_REASON", "").strip() or f"{cluster.ENV}=0"
    if getattr(cfg.cluster, "enabled", None) is False:
        return "cluster.enabled is false"
    # The store's path and the parser's words stay in the log: the reason
    # is served at GET /v1/cluster.
    if _STORE_ERROR is not None:
        return STORE_UNREAD
    return "no peer is paired"


def _store_decides(cfg) -> bool:
    """Whether the pairing store decides if the cluster runs: neither the
    environment nor ``cluster.enabled`` does."""
    from gmlx import cluster

    return not cluster.off_by_env() and getattr(cfg.cluster, "enabled", None) is None


def _enabled(cfg) -> bool:
    """Whether the cluster runs in this server (``gmlx.cluster.enabled``):
    the environment, the config and a stat of the pairing store. A store
    that cannot be read keeps the cluster off with one line, which the
    reason repeats."""
    global _STORE_ERROR
    from gmlx import cluster
    from gmlx.cluster.pairing import ClusterHome, PairingError

    _STORE_ERROR = None
    if not _store_decides(cfg):
        return cluster.enabled(cfg.cluster)
    try:
        return bool(ClusterHome().peers())
    except PairingError as e:
        _STORE_ERROR = str(e)
        _log.warning("cluster: the pairing store could not be read: %s; the cluster is "
                     "off in this process", e)
    except Exception:  # noqa: BLE001 - the server runs without the cluster
        _STORE_ERROR = "see the server log"
        _log.warning("cluster: the pairing store could not be read; the cluster is off "
                     "in this process", exc_info=True)
    return False


# Why the gmlx app's missing keys matter, at the server's start and at a
# reload that starts the cluster.
_KEYS_WHY_START = "so macOS may not name gmlx when it asks about the local network"
_KEYS_WHY_RELOAD = f"{_KEYS_WHY_START}, and a reload does not add them"


def _note_app_keys(start_cfg, ccfg, why: str = _KEYS_WHY_RELOAD) -> str | None:
    """For a cluster that runs in this server: the gmlx app takes the
    Local Network keys only from a pairing or a gmlx restart in a terminal
    (lifecycle.refresh_menubar_bundle), never from a start or a reload of
    the server, so say how, and return the advice, where macOS holds the
    gmlx app responsible for this server (``localnet.app_id``; a server
    started in a terminal, or by a menu bar a terminal started, has the
    terminal's) and the app is without them. Nothing where
    :func:`_ask_local_network` asks nothing either. ``start_cfg`` is the
    config the server started with, its host and port the ones it bound,
    so the line names the restart that finds its runfile."""
    from gmlx.cluster import discovery

    if sys.platform != "darwin" or discovery.is_loopback_bind(ccfg.bind):
        return None
    try:
        from gmlx.cluster import localnet
        from gmlx.serve import lifecycle, procname

        if not procname.menubar_bundle_exists() or procname.cluster_keys_in_bundle():
            return None
        if localnet.app_id() != procname.BUNDLE_ID:
            return None
        note = lifecycle.app_keys_missing(
            str(getattr(start_cfg, "host", "127.0.0.1")), int(getattr(start_cfg, "port", 8080)),
            why)
    except Exception:  # noqa: BLE001 - this is advice
        return None
    _log.warning("cluster: %s", note)
    return note


def take_keys_note() -> str | None:
    """What the reload that just ran said about the gmlx app's Local
    Network keys (:func:`_note_app_keys`), once, or None."""
    note, _KEYS_NOTE.note = getattr(_KEYS_NOTE, "note", None), None
    return note


def recheck() -> bool:
    """At a reload of the server, once it has read the changed file: start
    the cluster when it is off by the config, for want of a paired peer
    or after a start that failed, and the config the reload read and the
    pairing store turn it on now, else keep the reason it is off current.
    True when its listener runs; a port another process holds leaves it
    off as at a start. Off for any other reason, or on, it does nothing:
    a reload never stops a running cluster, so turning it off takes a
    restart. The cluster starts from the config the reload left, as a
    restart would; once it runs, later reloads change only the folders a
    LOAD looks in and the config the push receiver reads. Both SIGHUP and
    POST /v1/reload run this on a worker thread (serialized by the server's
    reload lock), so the listener bind, bridge lookup, advert and Local
    Network prompt never execute inside a signal handler or block the event
    loop thread. A concurrent look asks it to look again, so the cluster
    starts at most once."""
    global _RECHECKING, _AGAIN
    with _RECHECK_LOCK:
        if _RECHECKING:
            _AGAIN = True
            return False
        _KEYS_NOTE.note = None
        _RECHECKING = True
        try:
            on = False
            while True:
                _AGAIN = False
                on = _recheck_once() or on
                if not _AGAIN or _NODE is not None:
                    return on
        finally:
            _RECHECKING = False


def _recheck_once() -> bool:
    """One look of :func:`recheck`, its lock held."""
    global _OFF, _RECHECK
    from gmlx.serve import bridge_vlm as serving

    if not (_LIVE and _RECHECK) or _NODE is not None or _CFG is None:
        return False
    registered = serving.server_config()
    cfg = registered or _CFG
    if not _enabled(cfg):
        _OFF = off_reason(cfg)
        return False
    _RECHECK = False
    by_store = _store_decides(cfg)
    if _OFF == START_FAILED:
        _log.info("cluster: the cluster starts again in this process")
    elif not by_store:
        _log.info("cluster: cluster.enabled is true now; the cluster starts in this "
                  "process")
    elif _OFF == "cluster.enabled is false":
        _log.info("cluster: cluster.enabled is no longer false and a peer is paired; the "
                  "cluster starts in this process")
    else:
        _log.info("cluster: a peer is paired now; the cluster starts in this process")
    _start(cfg, live=True if registered is not None else None)
    node = _NODE
    on = node is not None and node.reason() is None
    if on:
        # Only a cluster that runs needs the keys. _CFG holds the host
        # and port this server bound; a reload does not move the socket.
        _KEYS_NOTE.note = _note_app_keys(_CFG, cfg.cluster)
    return on


def prepare_cluster(cfg, *, off: bool = False) -> None:
    """Start the cluster with the server and stop it with the server. The
    serve path calls this before uvicorn starts; ``off`` is ``serve
    --no-cluster``. Whether the cluster runs is read on the event loop's
    thread first: off, as with no peer paired, the server starts and stops
    as it does without a cluster, with no thread made and no line logged."""
    global _CFG, _OFF, _FOLLOW
    from gmlx import cluster
    from gmlx.serve import bridge_vlm as serving
    from gmlx.upstream.patching import link

    app = importlib.import_module(f"{_SERVER}.app").app
    _CFG = cfg
    # Read before uvicorn starts, so a reload in the startup window does
    # not pin the cluster to this config.
    _FOLLOW = serving.server_config() is cfg
    if off:
        _OFF = "serve --no-cluster"
        _READY.set()
        return
    _READY.clear()
    original = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app_):
        global _OFF, _LIVE, _RECHECK
        on = False
        try:
            try:
                on = _enabled(cfg)
                if on:
                    with _NODE_LOCK:
                        start_gen = _START_GEN
                    await asyncio.to_thread(_start_lifespan, cfg, _FOLLOW, start_gen)
                    started = _NODE
                    if started is not None and started.reason() is None:
                        # In the log, where the menu bar's start finds it.
                        await asyncio.to_thread(_note_app_keys, cfg, cfg.cluster, _KEYS_WHY_START)
                else:
                    _OFF = off_reason(cfg)
                    # The environment is read once per process; the config and the
                    # store are read again at each reload.
                    _RECHECK = not cluster.off_by_env()
                _LIVE = True
            finally:
                _READY.set()
            async with original(app_) as state:
                yield state
        finally:
            def _mark_stopping() -> None:
                global _LIVE, _RECHECK
                with _RECHECK_LOCK:
                    _LIVE = _RECHECK = False

            cancelled = False
            try:
                if _RECHECK_LOCK.acquire(blocking=False):
                    try:
                        _LIVE = _RECHECK = False
                    finally:
                        _RECHECK_LOCK.release()
                else:
                    try:
                        await asyncio.to_thread(_mark_stopping)
                    except asyncio.CancelledError:
                        cancelled = True
                        _mark_stopping()
                        raise
            finally:
                # A reload may have started it since, or startup may have been
                # cancelled or raised after _start() created _NODE.
                if on or _NODE is not None:
                    if cancelled:
                        stop_cluster()
                    else:
                        try:
                            await asyncio.to_thread(stop_cluster)
                        except asyncio.CancelledError:
                            stop_cluster()
                            raise

    # Linked, as the session sockets' lifespan is: each wraps the one
    # below it.
    app.router.lifespan_context = link(lifespan, original)


def node() -> ServeNode | None:
    """The node this server runs, or None."""
    return _NODE


def state() -> tuple:
    """``(node, why the cluster is off, config)`` of this server: the
    config as its last reload left it, which the routes read while no
    node runs."""
    from gmlx.serve import bridge_vlm as serving

    return _NODE, _OFF, (serving.server_config() if _FOLLOW else None) or _CFG
