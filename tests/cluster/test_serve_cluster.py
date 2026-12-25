"""The cluster in a serving process: it starts with the server when a peer
is paired, hosts the segments paired Macs place here, and stops with the
server, the segments it hosted unloaded. Off, the server runs as it does
without a cluster; with its port held by a waiting pairing, it runs
without one until the pairing ends, and with it held by another server,
until it restarts. CPU only: the listener binds loopback and never
advertises."""
from __future__ import annotations

import asyncio
import importlib
import logging
import os
import threading
import time
from types import SimpleNamespace

import pytest

from gmlx.cluster import cli, discovery
from gmlx.cluster import listener as listener_mod
from gmlx.memory import reclaim as cm
from gmlx.cluster.protocol import Op
from gmlx.config import ClusterCfg
from gmlx.serve import procname
from gmlx.serve.patches import cluster as sc
from gmlx.serve.residency import SEGMENT_KIND
import test_segment_entry as _entry_tests
from test_loader_api import _mint_tiny_llama
from test_residency import make_pool

pytestmark = pytest.mark.host_gb(64)

gguf = _entry_tests.gguf


@pytest.fixture(autouse=True)
def _module_state(monkeypatch):
    """The node, the reason the cluster is off, the config and the server
    env noted, as they were before the test."""
    import gmlx.cluster

    for name in ("_NODE", "_OFF", "_CFG", "_LIVE", "_RECHECK", "_STORE_ERROR", "_FOLLOW",
                 "_RECHECKING", "_AGAIN", "_KEYS_NOTE"):
        monkeypatch.setattr(sc, name, getattr(sc, name))
    monkeypatch.setattr(gmlx.cluster, "_server_env", gmlx.cluster._server_env)
    # No test reads this Mac's gmlx app.
    monkeypatch.setattr(procname, "menubar_bundle_exists", lambda: False)


def _cfg(tmp_path, **kw):
    ccfg = ClusterCfg(**{"port": 0, "discover": False, "name": "beta", **kw})
    return SimpleNamespace(cluster=ccfg, model_dirs=[str(tmp_path / "models")])


@pytest.fixture
def paired(make_node):
    """``(a, b)``: a paired with b, b's listener stopped so the server's
    own takes its place."""
    a, b = make_node("alpha"), make_node("beta")
    b.listen()
    a.pair_to(b)
    b.listener.stop()
    b.listener = None
    return a, b


def test_the_server_hosts_segments_while_it_runs_and_unloads_them_when_it_stops(
        paired, gguf, tmp_path):
    a, b = paired
    path, ident = gguf
    _, pool, _ = make_pool(64, {})
    node = sc.start_cluster(_cfg(tmp_path, drain_wait_s=45.0), pool, model_paths=[path],
                            home=b.home, addresses=["127.0.0.1"])
    assert node is not None and node.advert is None
    assert cm.snapshot_store() is node.hosting.snapshots
    # The pool makes splits over the paired Macs, and waits drain_wait_s
    # for the segments it drains.
    assert pool.splits is node.splits and pool.splits.name == "beta"
    assert pool._drain_wait_limit() == 45.0
    b.listener = node.listener
    link = a.link_to(b)
    reply = link.request(Op.LOAD, meta={"identity": ident, "file": os.path.basename(path),
                                        "start": 2, "end": 4, "kv_bytes": 1 << 20})
    assert reply.meta["start"] == 2
    (seg,) = [e for e in pool._entries.values() if e.kind == SEGMENT_KIND]
    assert link.stat().meta["segments"][0]["links"] == 1
    node.stop()
    b.listener = None
    assert not node.listener.active
    link.close()
    assert seg.gone.is_set() and not [e for e in pool._entries.values()
                                      if e.kind == SEGMENT_KIND]
    assert cm.snapshot_store() is None and pool.splits is None


def test_off_the_server_runs_without_a_cluster(paired, make_node, tmp_path):
    a, b = paired
    _, pool, _ = make_pool(64, {})
    assert sc.start_cluster(_cfg(tmp_path, enabled=False), pool, home=b.home,
                            addresses=["127.0.0.1"]) is None
    alone = make_node("gamma")
    assert sc.start_cluster(_cfg(tmp_path), pool, home=alone.home,
                            addresses=["127.0.0.1"]) is None      # nothing paired
    assert cm.snapshot_store() is None and pool.splits is None


def _pairing_holds(b):
    """b's listener holds its port as a `gmlx cluster pair` waiting for its
    code does, with its note that it waits there."""
    taken = b.listen()
    b.home.hold_port(taken.port, time.time() + 600)
    return taken


def test_with_its_port_held_by_a_pairing_the_server_waits_and_hosts_once_it_binds(
        paired, tmp_path, caplog):
    a, b = paired
    _, pool, _ = make_pool(64, {})
    taken = _pairing_holds(b)
    caplog.set_level(logging.INFO)
    node = sc.start_cluster(_cfg(tmp_path, port=taken.port), pool, home=b.home,
                            addresses=["127.0.0.1"], retry_s=0.1)
    try:
        assert node is not None and not node.bound.is_set() and node.off is None
        assert pool.splits is None and not node.listener.active
        assert node.reason() == node.waiting == (
            f"cluster port {taken.port} is held by a `gmlx cluster pair` waiting for its "
            "code; the cluster is off in this process until the pairing ends")
        assert (f"{node.waiting}, and this server tries the port every 0.1 s until then"
                in caplog.text)
        # The command stops listening, then takes its note back.
        taken.stop()
        b.listener = None
        b.home.release_port(taken.port)
        assert node.bound.wait(30)
        assert node.reason() is None and pool.splits is node.splits
        assert node.listener.active and node.listener.port == taken.port
    finally:
        node.stop()
    assert pool.splits is None and not node.listener.active


def test_a_server_beside_one_that_restarts_never_takes_its_port(paired, tmp_path, caplog):
    """A second server finds the port taken and stays off, with one line,
    so the first one's restart gets its port back."""
    a, b = paired
    _, pool, _ = make_pool(64, {})
    _, pool2, _ = make_pool(64, {})
    first = sc.start_cluster(_cfg(tmp_path), pool, home=b.home, addresses=["127.0.0.1"])
    port = first.listener.port
    caplog.set_level(logging.INFO)
    second = sc.start_cluster(_cfg(tmp_path, port=port), pool2, home=b.home,
                              addresses=["127.0.0.1"], retry_s=0.1)
    restarted = None
    try:
        assert second._retry is None and not second.bound.is_set()
        assert second.reason() == second.off == (
            f"cluster port {port} is in use on 127.0.0.1, by another gmlx serve or cluster "
            "command; the cluster is off in this process until this server restarts")
        assert [r.getMessage() for r in caplog.records
                if r.name == sc.__name__ and r.levelno >= logging.WARNING] == [second.off]
        first.stop()
        restarted = sc.start_cluster(_cfg(tmp_path, port=port), pool, home=b.home,
                                     addresses=["127.0.0.1"])
        assert restarted.bound.is_set() and restarted.listener.port == port
        assert not second.bound.is_set() and pool2.splits is None
    finally:
        second.stop()
        if restarted is not None:
            restarted.stop()


def test_once_the_pairing_ends_with_the_port_still_taken_the_server_stays_off(
        paired, tmp_path, caplog):
    a, b = paired
    _, pool, _ = make_pool(64, {})
    taken = _pairing_holds(b)
    node = sc.start_cluster(_cfg(tmp_path, port=taken.port), pool, home=b.home,
                            addresses=["127.0.0.1"], retry_s=0.1)
    try:
        assert node.waiting is not None and cm.snapshot_store() is node.hosting.snapshots
        caplog.set_level(logging.INFO)
        # Another process holds the port as the pairing takes its note back.
        b.home.release_port(taken.port)
        node._retry.join(30)
        assert not node._retry.is_alive() and not node.bound.is_set()
        assert node.reason() == node.off == (
            f"cluster port {taken.port} is still in use once the pairing that held it "
            "ended; the cluster is off in this process until this server restarts")
        assert node.waiting is None and node.off in caplog.text
        # The hosting closed, as it does when the server stops.
        assert cm.snapshot_store() is None
    finally:
        node.stop()
        taken.stop()
        b.listener = None


@pytest.mark.parametrize("call", [1, 2], ids=["at start", "on a retry"])
def test_a_pairing_that_ends_between_the_bind_and_the_look_at_its_note_leaves_the_port(
        paired, tmp_path, monkeypatch, call):
    """The pairing frees the port and takes its note back after the
    server's bind failed and before the server reads the note: the server
    binds once more, and runs."""
    _, b = paired
    _, pool, _ = make_pool(64, {})
    taken = _pairing_holds(b)
    real = b.home.pairing_holds
    calls = []

    def holds(port):
        calls.append(port)
        if len(calls) == call:
            taken.stop()
            b.listener = None
            b.home.release_port(port)
        return real(port)
    monkeypatch.setattr(b.home, "pairing_holds", holds)
    node = sc.start_cluster(_cfg(tmp_path, port=taken.port), pool, home=b.home,
                            addresses=["127.0.0.1"], retry_s=0.1)
    try:
        assert node.bound.wait(30) and node.reason() is None and node.off is None
        assert node.listener.port == taken.port and pool.splits is node.splits
        assert len(calls) == call
    finally:
        node.stop()


def test_a_server_that_starts_while_a_pair_retry_looks_up_the_bridge_waits_for_the_port(
        paired, tmp_path, monkeypatch):
    """A handed `gmlx cluster pair` retries the port, binds it, then looks
    up the bridge once more. Its note is there from the bind, so a server
    that starts during that lookup waits for the port, and binds it once
    the command ends."""
    _, b = paired
    _, pool, _ = make_pool(64, {})
    serve = b.listen()                  # the server the command was handed to
    port = serve.port
    lookups, looking, go = [], threading.Event(), threading.Event()

    def targets(bind, **kw):
        lookups.append(bind)
        if len(lookups) == 2:           # the one after the retry's bind
            looking.set()
            go.wait(60)
        return [(listener_mod.LOOPBACK, None)]
    monkeypatch.setattr(listener_mod, "bind_targets", targets)
    cmd = listener_mod.Listener(b.home, name="beta", port=port, bind="loopback")
    expires = time.time() + 600
    assert not cli._bind(cmd, b.home, expires)          # handed
    serve.stop()
    b.listener = None
    done: list = []
    retry = threading.Thread(target=lambda: done.append(
        cli._bind(cmd, b.home, expires, retry=True)))
    retry.start()
    node = None
    try:
        try:
            assert looking.wait(30)
            node = sc.start_cluster(_cfg(tmp_path, port=port), pool, home=b.home,
                                    addresses=["127.0.0.1"], retry_s=0.1)
            assert node.off is None and node.waiting is not None
        finally:
            go.set()
            retry.join(30)
        assert done == [True]
        cmd.stop()
        b.home.release_port(port)
        assert node.bound.wait(30) and node.listener.port == port
    finally:
        if node is not None:
            node.stop()
        cmd.stop()


def test_a_stop_while_the_bound_server_looks_up_its_bridge_never_waits_for_it(
        paired, tmp_path, monkeypatch):
    """The lookup runs outside the node's lock and past the retries' end,
    so a stop meanwhile returns at once, and the advert the lookup leads
    to once the node stopped is stopped there. During the lookup the
    status no longer says the server waits for its port."""
    _, b = paired
    _, pool, _ = make_pool(64, {})
    taken = _pairing_holds(b)
    looking, go = threading.Event(), threading.Event()
    adverts = []

    def bridge():
        looking.set()
        go.wait(60)
        return "bridge0"

    class Advert:
        def __init__(self, *args):
            self.stopped = False
            adverts.append(self)

        def stop(self):
            self.stopped = True
    monkeypatch.setattr(discovery, "thunderbolt_bridge", bridge)
    monkeypatch.setattr(discovery, "advertise", Advert)
    node = sc.start_cluster(_cfg(tmp_path, port=taken.port, discover=True), pool,
                            home=b.home, addresses=["127.0.0.1"], retry_s=0.1)
    try:
        taken.stop()
        b.listener = None
        b.home.release_port(taken.port)
        assert looking.wait(30)
        # The listener runs: the status says so during the lookup.
        assert node.listener.active and node.reason() is None
        stopper = threading.Thread(target=node.stop)
        stopper.start()
        stopper.join(30)
        assert not stopper.is_alive()
    finally:
        go.set()
    node._retry.join(30)
    (advert,) = adverts
    assert advert.stopped and node.advert is None and not node.bound.is_set()
    assert not node.listener.active and pool.splits is None


def test_a_server_that_stops_while_it_waits_for_its_port_never_binds_it(paired, tmp_path):
    a, b = paired
    _, pool, _ = make_pool(64, {})
    taken = _pairing_holds(b)
    node = sc.start_cluster(_cfg(tmp_path, port=taken.port), pool, home=b.home,
                            addresses=["127.0.0.1"], retry_s=0.1)
    node.stop()
    node._retry.join(30)
    assert not node._retry.is_alive()
    taken.stop()
    b.listener = None
    assert not node.bound.is_set() and not node.listener.active and pool.splits is None


def test_serve_no_cluster_keeps_the_cluster_off(monkeypatch):
    started: list = []
    monkeypatch.setattr(sc, "_enabled", lambda cfg: True)
    monkeypatch.setattr(sc, "_start", lambda cfg, **kw: started.append(cfg))
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster("cfg", off=True)
        assert app.router.lifespan_context is original

        async def run():
            async with app.router.lifespan_context(app):
                pass
        asyncio.run(run())
    finally:
        app.router.lifespan_context = original
    assert started == [] and sc.state() == (None, "serve --no-cluster", "cfg")


def test_the_server_notes_its_kv_keys_before_any_model_loads():
    """The preload warm thread and the service loads open build windows
    that set a model's KV keys in os.environ, so the serve path notes the
    keys the server inherited before it starts either."""
    import ast
    import inspect

    from gmlx.serve import server
    src = inspect.getsource(server._serve)
    tree = ast.parse(src.lstrip() if src.startswith(" ") else src)
    lines: dict = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func).rsplit(".", 1)[-1]
            lines[name] = min(lines.get(name, n.lineno), n.lineno)
    assert lines["note_server_env"] < lines["install_server_patches"]
    assert lines["note_server_env"] < lines["spawn_preload_warm"]
    assert lines["note_server_env"] < lines["_serve_uvicorn"]


def test_noted_kv_keys_are_the_ones_set_when_noted(monkeypatch):
    """A window opened after the note changes nothing the split reads."""
    import gmlx.cluster

    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    gmlx.cluster.note_server_env()
    monkeypatch.setenv("KV_BITS", "4")
    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    assert gmlx.cluster.server_env("KV_BITS") == "8"
    assert gmlx.cluster.server_env("KV_QUANT_SCHEME") is None


def test_a_segments_file_is_looked_for_where_this_mac_keeps_models(tmp_path):
    cfg = SimpleNamespace(cluster=ClusterCfg(push_dir="~/pushed"),
                          model_dirs=[str(tmp_path / "a"), str(tmp_path / "a")])
    dirs = sc.segment_dirs(cfg, [str(tmp_path / "b" / "m.gguf"), "", str(tmp_path / "a" / "x")])
    assert dirs == [os.path.expanduser("~/pushed"), str(tmp_path / "a"), str(tmp_path / "b")]


def test_a_loads_file_is_looked_for_where_the_last_reload_keeps_models(tmp_path,
                                                                       monkeypatch):
    """A reload adds a model in a folder the server did not know at its
    start: a LOAD finds the file there, and still in the folders of the
    start."""
    from gmlx.cluster.host import resolve_in
    from gmlx.cluster.identity import file_identity
    from gmlx.serve import bridge_vlm

    old, new = tmp_path / "old", tmp_path / "new" / "org__repo"
    for d in (old, new):
        d.mkdir(parents=True)
    _mint_tiny_llama(str(old / "a.gguf"), q8_0=True)
    started = SimpleNamespace(cluster=ClusterCfg(), model_dirs=[str(old)])
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", started)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    resolve = resolve_in(sc._live_dirs(started))
    _mint_tiny_llama(str(new / "b.gguf"))
    assert file_identity(str(new / "b.gguf")) is not None
    assert resolve(file_identity(str(new / "b.gguf")), "b.gguf") is None
    reloaded = SimpleNamespace(cluster=ClusterCfg(), model_dirs=[str(tmp_path / "x")])
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", reloaded)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS",
                        {"b": SimpleNamespace(path=str(new / "b.gguf"))})
    assert resolve(file_identity(str(new / "b.gguf")), "b.gguf") == str(new / "b.gguf")
    assert resolve(file_identity(str(old / "a.gguf")), "a.gguf") == str(old / "a.gguf")


def test_the_cluster_starts_with_the_server_and_stops_with_it(monkeypatch):
    seen: list = []
    monkeypatch.setattr(sc, "_enabled", lambda cfg: True)
    monkeypatch.setattr(sc, "_start", lambda cfg, **kw: seen.append(("start", cfg)))
    monkeypatch.setattr(sc, "stop_cluster", lambda: seen.append(("stop",)))
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster("cfg")

        async def run():
            async with app.router.lifespan_context(app):
                seen.append(("serving",))
        asyncio.run(run())
    finally:
        app.router.lifespan_context = original
    assert seen == [("start", "cfg"), ("serving",), ("stop",)]


def test_with_no_peer_paired_the_server_starts_and_stops_with_no_thread_and_no_line(
        tmp_path, monkeypatch, caplog):
    """The server's start and stop with no peer paired make the threads the
    server's own lifespan makes, and none more, and log nothing of the
    cluster's."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))     # nothing paired
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context

    def new_threads():
        async def run():
            before = {t.ident for t in threading.enumerate()}
            async with app.router.lifespan_context(app):
                pass
            return sorted(t.name for t in threading.enumerate() if t.ident not in before)
        return asyncio.run(run())
    try:
        main = new_threads()
        sc.prepare_cluster(_cfg(tmp_path))
        with caplog.at_level(logging.DEBUG):
            ours = new_threads()
    finally:
        app.router.lifespan_context = original
    assert ours == main
    assert not [r for r in caplog.records if r.name.startswith(("gmlx.cluster", sc.__name__))]
    assert sc.state()[1] == "no peer is paired"


def _serving(tmp_path, monkeypatch, body, cfg=None):
    """Run the server's lifespan with the cluster's start and stop
    recorded, and ``body(seen)`` while it serves; returns what was seen.
    The config served is the one registered, as in the server."""
    from gmlx.serve import bridge_vlm

    seen: list = []

    def start(cfg_, live=None):
        seen.append("start")
        sc._NODE = SimpleNamespace(stop=lambda: seen.append("stop"), reason=lambda: None)
    monkeypatch.setattr(sc, "_start", start)
    cfg = cfg or _cfg(tmp_path)
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", cfg)
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster(cfg)

        async def run():
            async with app.router.lifespan_context(app):
                body(seen)
        asyncio.run(run())
    finally:
        app.router.lifespan_context = original
    return seen


def _pair_here(tmp_path):
    from gmlx.cluster.pairing import ClusterHome, PeerRecord

    ClusterHome().add_peer(PeerRecord(node_id="b" * 32, name="studio", key="00" * 32))


def test_a_server_started_before_the_first_pairing_starts_its_cluster_at_a_reload(
        tmp_path, monkeypatch):
    """With no peer paired the server starts no cluster and watches nothing;
    a reload once a peer is paired starts it, a second reload does
    nothing more, and the server's stop stops it."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)

    def body(seen):
        assert not sc.recheck() and seen == []
        assert sc.state()[1] == "no peer is paired"
        _pair_here(tmp_path)
        assert sc.recheck() and seen == ["start"]
        assert not sc.recheck() and seen == ["start"]
    assert _serving(tmp_path, monkeypatch, body) == ["start", "stop"]
    assert not sc.recheck()                     # the server stopped


@pytest.mark.parametrize("why, block", [("GMLX_CLUSTER=0", {}),
                                        ("cluster.enabled is false", {"enabled": False})])
def test_a_reload_never_starts_a_cluster_the_environment_or_config_keeps_off(
        tmp_path, monkeypatch, why, block):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    if block:
        monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    else:
        monkeypatch.setenv("GMLX_CLUSTER", "0")

    def body(seen):
        _pair_here(tmp_path)
        assert not sc.recheck()
        assert sc.state()[1] == why
    assert _serving(tmp_path, monkeypatch, body, _cfg(tmp_path, **block)) == []


def test_a_damaged_pairing_store_keeps_the_cluster_off_with_its_reason(tmp_path, monkeypatch,
                                                                       caplog):
    """The server says why in one line and in its state, where it said no
    peer is paired; a reload once the store is fixed starts the cluster."""
    from gmlx.cluster.pairing import ClusterHome

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    home = ClusterHome()
    home.path.mkdir(parents=True)
    home.peers_path.write_text("{ not json")

    def body(seen):
        why = sc.state()[1]
        assert why == "the pairing store could not be read; the server log says why"
        home.peers_path.unlink()
        _pair_here(tmp_path)
        assert sc.recheck()
    with caplog.at_level(logging.WARNING):
        assert _serving(tmp_path, monkeypatch, body) == ["start", "stop"]
    (line,) = [r for r in caplog.records if r.name == sc.__name__]
    assert f"could not be read: {home.peers_path} is not JSON" in line.getMessage()
    assert line.exc_info is None


def test_a_reload_says_when_it_started_the_cluster(monkeypatch):
    from gmlx.serve import bridge_vlm, server

    monkeypatch.setattr(server, "_load_with_discover", lambda path: SimpleNamespace(models={}))
    monkeypatch.setattr(bridge_vlm, "register_resolved_models", lambda cfg: None)
    monkeypatch.setattr(sc, "recheck", lambda: True)
    assert server._make_reload_fn("gmlx.yaml")() == {"models": 0, "cluster": "on"}
    monkeypatch.setattr(sc._KEYS_NOTE, "note", "run gmlx restart --port 8080 in a terminal",
                        raising=False)
    assert server._make_reload_fn("gmlx.yaml")() == {
        "models": 0, "cluster": "on",
        "cluster_note": "run gmlx restart --port 8080 in a terminal"}
    monkeypatch.setattr(sc, "recheck", lambda: False)
    assert server._make_reload_fn("gmlx.yaml")() == {"models": 0}


def test_a_cluster_a_reload_starts_runs_from_the_config_that_reload_read(tmp_path,
                                                                        monkeypatch):
    """The cluster block the reload read decides, and a LOAD then looks in
    the folders of each later reload, as with a cluster the start made."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    started: list = []

    def start(cfg_, live=None):
        started.append((cfg_, sc._live_dirs(cfg_, (), live)))
        sc._NODE = SimpleNamespace(stop=lambda: None, reason=lambda: None)
    monkeypatch.setattr(sc, "_start", start)
    off = _cfg(tmp_path, enabled=False)
    reloaded = _cfg(tmp_path, name="renamed")
    later = SimpleNamespace(cluster=ClusterCfg(), model_dirs=[str(tmp_path / "later")])

    def body(seen):
        _pair_here(tmp_path)
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", off)
        assert not sc.recheck() and sc.state()[1] == "cluster.enabled is false"
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", reloaded)
        assert sc.recheck()
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", later)
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster(_cfg(tmp_path))

        async def run():
            async with app.router.lifespan_context(app):
                body(None)
        asyncio.run(run())
    finally:
        app.router.lifespan_context = original
    ((cfg, dirs),) = started
    assert cfg is reloaded
    assert callable(dirs) and str(tmp_path / "later") in dirs()


def test_a_reload_starts_the_cluster_after_it_reads_the_changed_file(monkeypatch):
    from gmlx.serve import bridge_vlm, server

    order: list = []
    monkeypatch.setattr(server, "_load_with_discover",
                        lambda path: order.append("read") or SimpleNamespace(models={}))
    monkeypatch.setattr(bridge_vlm, "register_resolved_models",
                        lambda cfg: order.append("register"))
    monkeypatch.setattr(sc, "recheck", lambda: order.append("recheck") or False)
    server._make_reload_fn("gmlx.yaml")()
    assert order == ["read", "register", "recheck"]


def test_a_reload_follows_cluster_enabled_both_ways_and_keeps_its_reason_current(
        tmp_path, monkeypatch):
    """A server started with ``cluster.enabled: false`` and a peer paired
    starts its cluster at the reload of a file with the key removed. One
    started with the key unset and no peer serves the reason each reload
    leaves: the key set false, then removed again."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})

    def body(seen):
        assert sc.state()[1] == "cluster.enabled is false"
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path))
        assert sc.recheck() and seen == ["start"]
    _pair_here(tmp_path)
    assert _serving(tmp_path, monkeypatch, body, _cfg(tmp_path, enabled=False)) == [
        "start", "stop"]

    def unpaired(seen):
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, enabled=False))
        assert not sc.recheck() and sc.state()[1] == "cluster.enabled is false"
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path))
        assert not sc.recheck() and sc.state()[1] == "no peer is paired"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data2"))
    assert _serving(tmp_path, monkeypatch, unpaired) == []


@pytest.mark.parametrize("block, line", [
    ({"enabled": True}, "cluster.enabled is true now"),
    ({}, "a peer is paired now")])
def test_a_reload_that_starts_the_cluster_names_what_turned_it_on(tmp_path, monkeypatch,
                                                                  caplog, block, line):
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})

    def body(seen):
        if not block:
            _pair_here(tmp_path)
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, **block))
        assert sc.recheck()
    with caplog.at_level(logging.INFO, logger=sc.__name__):
        _serving(tmp_path, monkeypatch, body)
    (got,) = [r.getMessage() for r in caplog.records if r.name == sc.__name__]
    assert got.startswith(f"cluster: {line}; ")


_APP = procname.BUNDLE_ID
_ON = {"enabled": True}


@pytest.mark.parametrize("block, bundle, keys, app, host, says", [
    (_ON, True, False, _APP, "127.0.0.1", "gmlx restart --port 8123"),
    (_ON, True, False, _APP, "0.0.0.0", "gmlx restart --host 0.0.0.0 --port 8123"),
    (_ON, True, False, _APP, "::", "gmlx restart --host :: --port 8123"),
    (_ON, True, True, _APP, "127.0.0.1", None),
    (_ON, False, False, _APP, "127.0.0.1", None),
    # A peer paired since, where the app still lacks the keys.
    ({}, True, False, _APP, "127.0.0.1", "gmlx restart --port 8123"),
    ({}, True, True, _APP, "127.0.0.1", None),
    # A server in a terminal app, one that needs no permission, and a
    # loopback bind: the app's keys do not matter to it.
    (_ON, True, False, "com.googlecode.iterm2", "127.0.0.1", None),
    (_ON, True, False, None, "127.0.0.1", None),
    ({"enabled": True, "bind": "loopback"}, True, False, _APP, "127.0.0.1", None)])
def test_a_reload_that_starts_the_cluster_says_the_app_lacks_its_keys(
        tmp_path, monkeypatch, caplog, block, bundle, keys, app, host, says):
    """A reload never gives the gmlx app the Local Network keys, so a
    cluster that cluster.enabled or a peer paired since starts at a
    reload, in a server macOS counts as the app's where the app is on
    disk without them, says how to add them, by the restart that finds
    the runfile of the host and port this server bound, in its log and
    the reload's result."""
    from gmlx.cluster import localnet
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    monkeypatch.setattr(sc.sys, "platform", "darwin")
    monkeypatch.setattr(procname, "menubar_bundle_exists", lambda: bundle)
    monkeypatch.setattr(procname, "cluster_keys_in_bundle", lambda: keys)
    monkeypatch.setattr(localnet, "app_id", lambda pid=None: app)
    notes = []

    def body(seen):
        if not block:
            _pair_here(tmp_path)
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, **block))
        assert sc.recheck()
        notes.append(sc.take_keys_note())
        notes.append(sc.take_keys_note())
    start = SimpleNamespace(**vars(_cfg(tmp_path)), host=host, port=8123)
    with caplog.at_level(logging.INFO, logger=sc.__name__):
        _serving(tmp_path, monkeypatch, body, cfg=start)
    lines = [r.getMessage() for r in caplog.records if r.name == sc.__name__
             and "Local Network keys" in r.getMessage()]
    note = (f"the gmlx app has no Local Network keys for the cluster, so macOS may not "
            f"name gmlx when it asks about the local network, and a reload does not add "
            f"them. To add them, run {says} in a terminal")
    assert lines == ([f"cluster: {note}"] if says else [])
    assert notes == [note if says else None, None]


@pytest.mark.parametrize("block, paired, keys, app, says", [
    (_ON, False, False, _APP, True),
    ({}, True, False, _APP, True),
    (_ON, False, True, _APP, False),
    (_ON, False, False, "com.apple.Terminal", False),
    ({}, False, False, _APP, False)])
def test_a_server_whose_cluster_runs_at_its_start_logs_that_the_app_lacks_its_keys(
        tmp_path, monkeypatch, caplog, block, paired, keys, app, says):
    """A start adds no keys to the gmlx app either, so a server whose
    cluster runs from its start, as the app's, logs how to add them once,
    for the menu bar's login start or Start to post. A Mac with no peer
    and cluster.enabled unset runs no cluster and logs nothing."""
    from gmlx.cluster import localnet

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(sc.sys, "platform", "darwin")
    monkeypatch.setattr(procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(procname, "cluster_keys_in_bundle", lambda: keys)
    monkeypatch.setattr(localnet, "app_id", lambda pid=None: app)
    if paired:
        _pair_here(tmp_path)
    start = SimpleNamespace(**vars(_cfg(tmp_path, **block)), host="0.0.0.0", port=8123)
    notes = []
    with caplog.at_level(logging.INFO, logger=sc.__name__):
        seen = _serving(tmp_path, monkeypatch,
                        lambda seen: notes.append(sc.take_keys_note()), cfg=start)
    lines = [r.getMessage() for r in caplog.records if r.name == sc.__name__
             and "Local Network keys" in r.getMessage()]
    note = ("cluster: the gmlx app has no Local Network keys for the cluster, so macOS may "
            "not name gmlx when it asks about the local network. To add them, run gmlx "
            "restart --host 0.0.0.0 --port 8123 in a terminal")
    assert lines == ([note] if says else [])
    assert seen == (["start", "stop"] if block or paired else [])
    assert notes == [None]


def test_a_second_reload_leaves_the_first_reload_s_keys_note(tmp_path, monkeypatch):
    """Two reloads on two threads: the second one's look never clears the
    keys note the first reload has yet to take for its reply."""
    import threading

    from gmlx.cluster import localnet
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    monkeypatch.setattr(sc.sys, "platform", "darwin")
    monkeypatch.setattr(procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(procname, "cluster_keys_in_bundle", lambda: False)
    monkeypatch.setattr(localnet, "app_id", lambda pid=None: _APP)
    notes = []

    def body(seen):
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, **_ON))
        assert sc.recheck()
        second = threading.Thread(target=lambda: notes.append(("second", sc.recheck())))
        second.start()
        second.join()
        notes.append(("first", sc.take_keys_note()))
    _serving(tmp_path, monkeypatch, body,
             cfg=SimpleNamespace(**vars(_cfg(tmp_path)), host="127.0.0.1", port=8123))
    assert notes[0] == ("second", False)
    assert notes[1][0] == "first" and "gmlx restart --port 8123" in notes[1][1]


def test_a_reload_whose_cluster_does_not_start_says_nothing_of_the_app_keys(
        tmp_path, monkeypatch, caplog):
    """A cluster cluster.enabled turns on at a reload whose listener does
    not start (another process holds the port) stays off, so the reload
    gives no keys advice for the menu bar to post."""
    from gmlx.cluster import localnet
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    monkeypatch.setattr(sc.sys, "platform", "darwin")
    monkeypatch.setattr(procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(procname, "cluster_keys_in_bundle", lambda: False)
    monkeypatch.setattr(localnet, "app_id", lambda pid=None: _APP)
    notes = []

    def body(seen):
        def start(cfg_, live=None):
            seen.append("start")
            sc._NODE = None
        monkeypatch.setattr(sc, "_start", start)
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, **_ON))
        assert not sc.recheck() and seen == ["start"]
        notes.append(sc.take_keys_note())
    with caplog.at_level(logging.INFO, logger=sc.__name__):
        _serving(tmp_path, monkeypatch, body)
    assert notes == [None]
    assert not [r for r in caplog.records if "Local Network keys" in r.getMessage()]


def test_a_cluster_a_reload_starts_keeps_live_folders_when_a_second_reload_lands_first(
        tmp_path, monkeypatch):
    """A second reload that registers its config while the first starts
    the cluster leaves a LOAD looking in the folders of the latest
    config, not in those the first read alone."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    first = _cfg(tmp_path)
    second = SimpleNamespace(cluster=ClusterCfg(), model_dirs=[str(tmp_path / "second")])
    got: list = []

    def start_cluster(cfg_, pool, *, model_paths=(), live=None, **kw):
        bridge_vlm._SERVER_CFG = second
        got.append(sc._live_dirs(cfg_, model_paths, live))
        return SimpleNamespace(stop=lambda: None, reason=lambda: None)
    monkeypatch.setattr(sc, "start_cluster", start_cluster)
    monkeypatch.setattr(sc, "_ask_local_network", lambda ccfg: None)
    server = importlib.import_module(sc._SERVER)
    monkeypatch.setattr(server, "_kq_residency_pool", object(), raising=False)
    sc._LIVE, sc._RECHECK, sc._NODE, sc._CFG = True, True, None, _cfg(tmp_path)
    _pair_here(tmp_path)
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", first)
    assert sc.recheck()
    (dirs,) = got
    assert callable(dirs) and str(tmp_path / "second") in dirs()


def test_a_start_that_raises_leaves_nothing_bound_so_a_later_start_binds(
        paired, tmp_path, monkeypatch):
    """A start whose node raises once its listener runs stops that
    listener and its hosting, so the port is free for the start a later
    reload makes."""
    a, b = paired
    _, pool, _ = make_pool(64, {})

    def listening(self):
        raise RuntimeError("no bridge lookup")
    monkeypatch.setattr(sc.ServeNode, "listening", listening)
    made: list = []
    real = listener_mod.Listener

    def spy(*args, **kw):
        made.append(real(*args, **kw))
        return made[-1]
    monkeypatch.setattr(listener_mod, "Listener", spy)
    with pytest.raises(RuntimeError):
        sc.start_cluster(_cfg(tmp_path), pool, home=b.home, addresses=["127.0.0.1"])
    (lst,) = made
    assert not lst.active and not lst.addresses
    assert cm.snapshot_store() is None and pool.splits is None


def _lifespan(monkeypatch, cfg, body):
    """Run the server's lifespan with ``cfg`` registered, and ``body()``
    while it serves."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", cfg)
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster(cfg)

        async def run():
            async with app.router.lifespan_context(app):
                body()
        asyncio.run(run())
    finally:
        app.router.lifespan_context = original


def _starts(monkeypatch, outcomes):
    """``start_cluster`` stubbed: each call takes the next of ``outcomes``,
    "none" for a listener that did not start, "raise" for one that raised,
    "on" for a running node. Returns the configs it was called with."""
    from gmlx.cluster.pairing import ClusterHome
    from gmlx.serve import bridge_vlm

    calls: list = []

    def start_cluster(cfg_, pool, *, model_paths=(), live=None, **kw):
        calls.append(cfg_)
        got = outcomes.pop(0)
        if got == "raise":
            raise OSError("no listener")
        if got == "none":
            return None
        return SimpleNamespace(stop=lambda: None, reason=lambda: None, ccfg=cfg_.cluster,
                               home=ClusterHome())
    monkeypatch.setattr(sc, "start_cluster", start_cluster)
    monkeypatch.setattr(sc, "_ask_local_network", lambda ccfg: None)
    server = importlib.import_module(sc._SERVER)
    monkeypatch.setattr(server, "_kq_residency_pool", object(), raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    return calls


def test_after_a_start_that_failed_a_reload_tries_again_and_keeps_the_reason_current(
        tmp_path, monkeypatch, caplog):
    """A server whose cluster.enabled start failed serves the reason each
    reload leaves, and starts its cluster at a later reload once it can.
    A reload's start that raised is tried again too."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    calls = _starts(monkeypatch, ["none", "on"])

    def body():
        assert sc.state()[1] == sc.START_FAILED
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, enabled=False))
        assert not sc.recheck() and sc.state()[1] == "cluster.enabled is false"
        assert len(calls) == 1
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, enabled=True))
        assert sc.recheck() and len(calls) == 2
    _lifespan(monkeypatch, _cfg(tmp_path, enabled=True), body)

    calls = _starts(monkeypatch, ["raise", "on"])

    def unpaired():
        _pair_here(tmp_path)
        assert not sc.recheck() and sc.state()[1] == sc.START_FAILED
        with caplog.at_level(logging.INFO, logger=sc.__name__):
            assert sc.recheck() and len(calls) == 2
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data2"))
    _lifespan(monkeypatch, _cfg(tmp_path), unpaired)
    assert "cluster: the cluster starts again in this process" in [
        r.getMessage() for r in caplog.records if r.name == sc.__name__]


def test_a_reload_inside_a_reloads_look_starts_the_cluster_once(tmp_path, monkeypatch):
    """A SIGHUP handled inside a reload's look, on the same thread, only
    makes that look run again: the cluster starts once."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    calls = _starts(monkeypatch, ["on", "on"])
    real = sc._enabled
    nested: list = []

    def enabled(cfg):
        got = real(cfg)
        if not nested:
            nested.append(None)
            nested[0] = sc.recheck()
        return got

    def body():
        _pair_here(tmp_path)
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path))
        monkeypatch.setattr(sc, "_enabled", enabled)
        assert sc.recheck()
    _lifespan(monkeypatch, _cfg(tmp_path, enabled=False), body)
    assert nested == [False] and len(calls) == 1


def test_a_reload_inside_a_reloads_look_that_turns_the_cluster_on_starts_it(
        tmp_path, monkeypatch):
    """The look the outer reload makes sees the config the inner one
    registered."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    calls = _starts(monkeypatch, ["on"])
    real = sc._enabled
    nested: list = []

    def enabled(cfg):
        if not nested:
            monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, enabled=True))
            nested.append(None)
            nested[0] = sc.recheck()
        return real(cfg)

    def body():
        monkeypatch.setattr(sc, "_enabled", enabled)
        assert sc.recheck()
    _lifespan(monkeypatch, _cfg(tmp_path, enabled=False), body)
    assert nested == [False] and len(calls) == 1 and calls[0].cluster.enabled is True


def test_a_reload_that_drops_cluster_enabled_false_names_why_the_cluster_starts(
        tmp_path, monkeypatch, caplog):
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    _pair_here(tmp_path)

    def body(seen):
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path))
        assert sc.recheck()
    with caplog.at_level(logging.INFO, logger=sc.__name__):
        _serving(tmp_path, monkeypatch, body, _cfg(tmp_path, enabled=False))
    (got,) = [r.getMessage() for r in caplog.records if r.name == sc.__name__]
    assert got.startswith("cluster: cluster.enabled is no longer false and a peer is "
                          "paired; ")


def test_the_servers_start_follows_a_reload_in_the_startup_window(tmp_path, monkeypatch):
    """A config a reload registers between the serve path's setup and the
    lifespan's start does not pin the folders a LOAD looks in."""
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    started: list = []

    def start(cfg_, live=None):
        started.append(sc._live_dirs(cfg_, (), live))
    monkeypatch.setattr(sc, "_start", start)
    first = _cfg(tmp_path, enabled=True)
    later = SimpleNamespace(cluster=ClusterCfg(), model_dirs=[str(tmp_path / "later")])
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", first)
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster(first)
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", later)

        async def run():
            async with app.router.lifespan_context(app):
                pass
        asyncio.run(run())
    finally:
        app.router.lifespan_context = original
    (dirs,) = started
    assert callable(dirs) and str(tmp_path / "later") in dirs()


def test_while_off_the_status_reads_the_config_the_last_reload_left(tmp_path, monkeypatch):
    """GET /v1/cluster of a server whose cluster is off gives the port,
    name and coordinate of the config the reload left beside its reason."""
    from gmlx.cluster import routes
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: None)
    docs: list = []

    def body(seen):
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG",
                            _cfg(tmp_path, port=9000, name="renamed", coordinate="never"))
        assert not sc.recheck()
        docs.append(routes.status(False))
    _serving(tmp_path, monkeypatch, body, _cfg(tmp_path, enabled=False, port=8790))
    (doc,) = docs
    assert (doc["enabled"], doc["reason"], doc["port"], doc["name"], doc["coordinate"]) == (
        False, "no peer is paired", 9000, "renamed", "never")


def test_a_reload_never_stops_a_running_cluster_and_its_status_says_so(tmp_path, monkeypatch):
    """A reload that sets cluster.enabled false leaves the running cluster
    on, and GET /v1/cluster says it runs until the server restarts."""
    from gmlx.cluster import routes
    from gmlx.serve import bridge_vlm

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: None)
    monkeypatch.setattr(routes, "node_view", lambda node: {"enabled": True})
    calls = _starts(monkeypatch, ["on"])
    docs: list = []

    def body():
        node = sc.node()
        docs.append(routes.status(False))
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", _cfg(tmp_path, enabled=False))
        assert not sc.recheck() and sc.node() is node
        docs.append(routes.status(False))
    _lifespan(monkeypatch, _cfg(tmp_path, enabled=True), body)
    assert len(calls) == 1 and "note" not in docs[0]
    assert docs[1]["enabled"] and docs[1]["note"] == (
        "cluster.enabled is false in the config; the cluster runs until this server "
        "restarts")


def test_lifespan_startup_failure_after_start_stops_cluster(tmp_path, monkeypatch):
    import asyncio
    import importlib

    stopped: list[str] = []
    real_stop = sc.stop_cluster

    def spy_stop():
        stopped.append("stopped")
        return real_stop()

    _starts(monkeypatch, ["on"])
    monkeypatch.setattr(sc, "stop_cluster", spy_stop)
    monkeypatch.setattr(sc, "_note_app_keys", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster(_cfg(tmp_path, enabled=True))

        async def run():
            async with app.router.lifespan_context(app):
                pass

        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(run())
    finally:
        app.router.lifespan_context = original
    assert stopped == ["stopped"]
    assert sc.node() is None


def test_lifespan_cancellation_during_start_stops_inflight_node(tmp_path, monkeypatch):
    import asyncio
    import importlib
    import threading

    entered = threading.Event()
    release = threading.Event()
    node_stopped = threading.Event()
    prompted: list[bool] = []

    class _SlowNode:
        off = None

        def reason(self):
            return None

        def stop(self):
            node_stopped.set()

    def slow_start_cluster(*a, **k):
        entered.set()
        assert release.wait(10)
        return _SlowNode()

    monkeypatch.setattr(importlib.import_module(sc._SERVER), "_kq_residency_pool",
                        object(), raising=False)
    monkeypatch.setattr(sc, "start_cluster", slow_start_cluster)
    monkeypatch.setattr(sc, "_ask_local_network", lambda ccfg: prompted.append(True))
    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app").app
    original = app.router.lifespan_context
    try:
        sc.prepare_cluster(_cfg(tmp_path, enabled=True))

        async def run():
            ctx = app.router.lifespan_context(app)
            task = asyncio.create_task(ctx.__aenter__())
            assert await asyncio.to_thread(entered.wait, 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            assert await asyncio.to_thread(node_stopped.wait, 10)

        asyncio.run(run())
    finally:
        app.router.lifespan_context = original
        sc.stop_cluster()
    assert sc.node() is None
    assert prompted == []
