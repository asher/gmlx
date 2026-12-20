"""The cluster's routes on a serving Mac: behind the API key, off with the
reason, the splits this Mac coordinates and the segments it holds, the
plan of a configured model, a pin that unloads the model so its next
load splits at the pin, the stage ledger, and the cluster section of
/v1/metrics. CPU only: the Macs listen on loopback and the GGUF is minted
for the test."""
from __future__ import annotations

import asyncio
import dataclasses
import importlib
import os
import shutil
from types import SimpleNamespace

import pytest

from gmlx.cluster import discovery
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.ledger import HopLedger
from gmlx.config import ClusterCfg, ModelClusterCfg, build_config
from gmlx.serve import bridge_vlm as serving
from gmlx.serve.patches import _common as sp_common
from gmlx.serve.patches import capacity_routes as sp_capacity
from gmlx.serve.patches import cluster as sc
from gmlx.serve.patches import hardening as sp_hardening
from gmlx.serve.patches import routes as sp_routes
from split_macs import Mac, Spec, drive, pair_both, split_entry
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

_APP = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
_RUNTIME = importlib.import_module("gmlx._vendor.mlx_vlm.server.runtime").runtime
KEY = "sekrit-key"
ALWAYS = ModelClusterCfg(split="always", cuts=(2,))
AUTH = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("routes") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture(scope="module")
def kept(tmp_path_factory, gguf):
    """A second model file, configured as cluster: never."""
    path = tmp_path_factory.mktemp("kept") / "kept.gguf"
    shutil.copyfile(gguf[0], path)
    return str(path)


@pytest.fixture
def client(monkeypatch, tmp_path):
    """A test client of the app with the API key on, the cluster's routes
    and the metrics routes installed; the app as it was afterwards."""
    from fastapi.testclient import TestClient

    app = _APP.app
    routes = sp_common._snapshot_routes(app)
    middleware = list(app.user_middleware)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv(_APP.SERVER_API_KEY_ENV, KEY)
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: None)
    monkeypatch.setattr(_RUNTIME, "metrics", SimpleNamespace(snapshot=lambda: {}),
                        raising=False)
    monkeypatch.setattr(_APP, "_server_runtime_snapshot", lambda: {})
    for name in ("_NODE", "_OFF", "_CFG"):
        monkeypatch.setattr(sc, name, None)
    monkeypatch.setattr(sc, "_FOLLOW", False)
    serving.clear_resolved_models()
    sp_hardening.install_api_key_auth(KEY)
    sp_routes.install_runtime_snapshot_enrichment()
    sp_capacity.install_metrics_prometheus()
    sp_routes.install_cluster_routes()
    sp_routes.install_cluster_routes()         # idempotent
    try:
        yield TestClient(app)
    finally:
        sp_common._restore_routes(app, routes)
        app.user_middleware[:] = middleware
        app.middleware_stack = None
        if hasattr(app.state, sp_hardening._AUTH_FLAG):
            delattr(app.state, sp_hardening._AUTH_FLAG)
        serving.clear_resolved_models()


@pytest.fixture
def served(make_node, gguf, kept, client, monkeypatch):
    """alpha serves the tiny model as ``tiny``, with its cluster running
    and beta paired, holding a copy of the file."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    ccfg = ClusterCfg(name="alpha", port=a.listener.port, discover=False)
    node = sc.ServeNode(a.listener, alpha.hosting, pool=alpha.pool, splits=alpha.splits,
                        home=a.home, ccfg=ccfg, name="alpha")
    cfg = build_config({"models": {"tiny": {"path": gguf[0]},
                                   "kept": {"path": kept, "cluster": "never"},
                                   "streamed": {"path": gguf[0], "stream": "experts"}}})
    serving.register_resolved_models(cfg)
    monkeypatch.setattr(sc, "_NODE", node)
    monkeypatch.setattr(sc, "_CFG", cfg)
    yield SimpleNamespace(client=client, alpha=alpha, beta=beta, node=node, path=gguf[0])
    alpha.close()
    beta.close()


def test_every_route_takes_the_api_key(client):
    for method, path in (("GET", "/v1/cluster"), ("POST", "/v1/cluster/plan"),
                         ("POST", "/v1/cluster/pin"), ("GET", "/v1/cluster/ledger")):
        assert client.request(method, path, json={}).status_code == 401, path


def test_with_the_cluster_off_the_routes_say_why(client, monkeypatch):
    monkeypatch.setattr(sc, "_OFF", "serve --no-cluster")
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert got["enabled"] is False and got["reason"] == "serve --no-cluster"
    assert got["peers"] == [] and got["bridge"] is None
    assert client.get("/v1/cluster/ledger", headers=AUTH).json() == {
        "enabled": False, "reason": "serve --no-cluster", "splits": []}
    r = client.post("/v1/cluster/pin", headers=AUTH, json={"model": "tiny", "cuts": [2]})
    assert r.status_code == 409
    assert r.json()["error"]["message"] == ("the cluster is off in this process "
                                            "(serve --no-cluster)")
    # No cluster section in the metrics while the cluster is off.
    assert "cluster" not in client.get("/v1/metrics", headers=AUTH).json()["server"]


def test_a_pairing_store_that_cannot_be_read_gives_its_reason_not_its_path(
        client, gguf, tmp_path, monkeypatch, caplog):
    """GET /v1/cluster answers with the reason the server gives for an
    unreadable store and lists no paired Mac; a route that needs the
    store answers 500 with that reason. The store's path stays in the
    log, once for a client that asks again."""
    from gmlx.cluster import routes
    from gmlx.cluster.pairing import ClusterHome

    home = ClusterHome()
    home.path.mkdir(parents=True)
    home.peers_path.write_text("{ not json")
    monkeypatch.setattr(sc, "_OFF", sc.STORE_UNREAD)
    monkeypatch.setattr(routes, "_logged_unread", None)
    r = client.get("/v1/cluster", headers=AUTH)
    assert r.status_code == 200
    got = r.json()
    assert (got["enabled"], got["reason"], got["peers"]) == (False, sc.STORE_UNREAD, [])
    serving.register_resolved_models(build_config({"models": {"tiny": {"path": gguf[0]}}}))
    with caplog.at_level("WARNING", logger="gmlx.cluster.routes"):
        for _ in range(2):
            r = client.post("/v1/cluster/plan", headers=AUTH, json={"model": "tiny"})
            assert r.status_code == 500
            assert r.json()["error"]["message"] == sc.STORE_UNREAD
            assert str(tmp_path) not in r.text
    logged = [m for m in caplog.messages if str(home.peers_path) in m]
    assert len(logged) == 1


def test_a_store_that_became_unreadable_since_the_reload_gives_its_reason(
        client, monkeypatch):
    """The reload found no peer; the store has since become unreadable.
    GET /v1/cluster says the store cannot be read, not that no peer is
    paired, and a store that reads again says no peer is paired."""
    from gmlx.cluster.pairing import ClusterHome

    home = ClusterHome()
    home.path.mkdir(parents=True)
    home.peers_path.write_text("{ not json")
    monkeypatch.setattr(sc, "_OFF", "no peer is paired")
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["reason"], got["peers"]) == (False, sc.STORE_UNREAD, [])
    home.peers_path.unlink()
    monkeypatch.setattr(sc, "_OFF", sc.STORE_UNREAD)
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["reason"]) == (False, "no peer is paired")


def test_an_unreadable_node_id_gives_the_store_reason_and_logs_its_path_once(
        client, tmp_path, monkeypatch, caplog):
    """A node.json that is not JSON gives the unreadable store's reason
    and no node id, not a 500; the first read logs the store's path, and
    the next read of the same error logs nothing."""
    from gmlx.cluster import routes
    from gmlx.cluster.pairing import ClusterHome

    home = ClusterHome()
    home.path.mkdir(parents=True)
    home.node_path.write_text("{ not json")
    monkeypatch.setattr(sc, "_OFF", "no peer is paired")
    monkeypatch.setattr(routes, "_logged_unread", None)
    with caplog.at_level("WARNING", logger="gmlx.cluster.routes"):
        r = client.get("/v1/cluster", headers=AUTH)
        assert r.status_code == 200 and str(tmp_path) not in r.text
        got = r.json()
        assert (got["enabled"], got["reason"], got["node_id"], got["peers"]) == (
            False, sc.STORE_UNREAD, None, [])
        client.get("/v1/cluster", headers=AUTH)
    logged = [m for m in caplog.messages if str(home.node_path) in m]
    assert len(logged) == 1


def test_a_running_cluster_whose_store_became_unreadable_says_it_runs(served):
    """A cluster that runs while its store has become unreadable keeps
    enabled true with a reason that says it runs, not the reason of a
    cluster that is off."""
    s = served
    s.node.home.peers_path.write_text("{ not json")
    got = s.client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["peers"]) == (True, [])
    from gmlx.cluster import routes

    assert got["reason"] == routes.STORE_UNREAD_RUNNING


def test_a_cluster_on_by_cluster_enabled_whose_store_became_unreadable_says_so(served):
    """A cluster that cluster.enabled true turned on, whose store has
    become unreadable, says the store could not be read, not only that
    cluster.enabled turned it on."""
    from gmlx.cluster import routes

    s = served
    s.node.ccfg = ClusterCfg(name="alpha", port=s.node.listener.port, enabled=True,
                             discover=False)
    s.node.home.peers_path.write_text("{ not json")
    got = s.client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["peers"]) == (True, [])
    assert got["reason"] == routes.STORE_UNREAD_RUNNING


def test_a_page_of_another_site_cannot_make_a_keyless_server_check_its_peers(client,
                                                                          monkeypatch):
    """An image tag on another site sends ``Sec-Fetch-Site: cross-site``;
    with no API key, ``?check=1`` from it is refused before any peer is
    dialed. A request of the server's own page, a key, or no check is
    served."""
    from gmlx.cluster import routes

    dialed = []
    monkeypatch.setattr(routes, "status", lambda check: dialed.append(check) or {"ok": 1})
    cross = {**AUTH, "Sec-Fetch-Site": "cross-site"}
    assert client.get("/v1/cluster?check=1", headers=cross).status_code == 200
    # server.api_key sets hardening._AUTH_FLAG without setting the vendor env key:
    # authenticated cross-site ?check=1 must still be allowed.
    monkeypatch.setattr(_APP, "_server_api_key", lambda: None)
    assert client.get("/v1/cluster?check=1", headers=cross).status_code == 200
    # Truly keyless server (no hardening auth flag and no vendor env key) refuses cross-site.
    monkeypatch.setattr(_APP.app.state, sp_hardening._AUTH_FLAG, False, raising=False)
    r = client.get("/v1/cluster?check=1", headers=cross)
    assert r.status_code == 403
    assert "a page of another site may not ask for that" in r.json()["error"]["message"]
    assert client.get("/v1/cluster", headers=cross).status_code == 200
    assert client.get("/v1/cluster?check=1", headers={
        **AUTH, "Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert client.get("/v1/cluster?check=1", headers=AUTH).status_code == 200
    assert dialed == [True, True, False, True, True]


def test_while_its_port_is_held_the_routes_say_the_cluster_is_off_and_why(
        client, make_node, monkeypatch):
    a = make_node("alpha")
    lst = SimpleNamespace(port=4321, active=False, addresses=[], name="alpha")
    hosting = SimpleNamespace(stat=lambda: ({"segments": []},))
    node = sc.ServeNode(lst, hosting, home=a.home,
                        ccfg=ClusterCfg(name="alpha", discover=False), name="alpha")
    node.waiting = ("cluster port 4321 is held by a `gmlx cluster pair` waiting for its "
                    "code; the cluster is off in this process until the pairing ends")
    monkeypatch.setattr(sc, "_NODE", node)
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["reason"], got["waiting"]) == (False, node.waiting, True)
    assert got["listening"] is False and got["port"] == 4321
    metrics = client.get("/v1/metrics", headers=AUTH).json()["server"]["cluster"]
    assert (metrics["enabled"], metrics["reason"]) == (False, node.waiting)
    text = client.get("/v1/metrics?format=prometheus", headers=AUTH).text
    assert "gmlx_cluster_enabled 0" in text and "gmlx_cluster_waiting 1" in text
    assert client.get("/v1/cluster/ledger", headers=AUTH).json() == {
        "enabled": False, "reason": node.waiting, "splits": []}
    r = client.post("/v1/cluster/pin", headers=AUTH, json={"model": "tiny", "cuts": [2]})
    assert r.status_code == 409
    assert r.json()["error"]["message"] == f"the cluster is off in this process ({node.waiting})"
    # A reloaded cluster.enabled false is noted while the node waits, as
    # it binds once the pairing ends and runs until a restart.
    monkeypatch.setattr(serving, "_SERVER_CFG",
                        build_config({"cluster": {"enabled": False}}))
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["reason"], got["waiting"]) == (False, node.waiting, True)
    assert "restarts" in got["note"]
    # Off for good: the port was held by another server.
    node.waiting, node.off = None, "the port is held; off until this server restarts"
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert (got["enabled"], got["reason"], got["waiting"]) == (False, node.off, False)
    # A reloaded cluster.enabled false adds no note beside a cluster that is off.
    monkeypatch.setattr(serving, "_SERVER_CFG",
                        build_config({"cluster": {"enabled": False}}))
    got = client.get("/v1/cluster", headers=AUTH).json()
    assert got["enabled"] is False and "note" not in got


def test_the_status_names_the_listener_the_paired_macs_and_each_split(served):
    s = served
    got = s.client.get("/v1/cluster", headers=AUTH).json()
    assert got["enabled"] is True and got["name"] == "alpha"
    assert got["listening"] is True and got["port"] == s.node.listener.port
    assert got["addresses"] == ["127.0.0.1"]
    (peer,) = got["peers"]
    assert peer["name"] == "beta" and peer["detail"] == "not checked"
    assert (got["splits"], got["segments"], got["down"], got["pins"]) == ([], [], [], [])
    checked = s.client.get("/v1/cluster?check=1", headers=AUTH).json()
    assert checked["peers"][0]["up"] is True
    entry = s.alpha.acquire(s.path, Spec(cluster=ALWAYS))
    (split,) = s.client.get("/v1/cluster", headers=AUTH).json()["splits"]
    assert split["file"] == "tiny.gguf" and split["nodes"] == ["alpha", "beta"]
    assert split["cuts"] == [2] and split["broken"] is None
    (hop,) = split["hops"]
    assert (hop["peer"], hop["start"], hop["end"]) == ("beta", 2, 4)
    # No forward has reported the follower's cache bytes yet.
    assert split["remote_bytes"] == entry.split.remote_bytes() == 0
    # beta's own status names the segment it holds for alpha.
    beta_node = sc.ServeNode(s.beta.node.listener, s.beta.hosting, pool=s.beta.pool,
                             splits=s.beta.splits, home=s.beta.node.home,
                             ccfg=ClusterCfg(name="beta"), name="beta")
    from gmlx.cluster.routes import node_view

    (seg,) = node_view(beta_node)["segments"]
    assert (seg["start"], seg["end"]) == (2, 4)


def test_the_plan_route_plans_a_configured_model(served):
    s = served
    r = s.client.post("/v1/cluster/plan", headers=AUTH, json={"model": "tiny", "cuts": [2]})
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["model"] == "tiny" and doc["policy"] == "always" and doc["pinned"] is False
    plan = doc["plan"]
    assert plan["kind"] == "split" and plan["nodes"] == ["alpha", "beta"]
    assert [p["start"] for p in plan["placements"]] == [0, 2]
    for body, status in (({"model": "tiny", "cuts": "x"}, 400),
                         ({"model": "tiny", "cuts": 2}, 400),
                         ({"model": "tiny", "nodes": ["alpha", "gamma"]}, 400),
                         ({"model": "tiny", "ctx": 0}, 400),
                         ({"model": "nope"}, 404),
                         ({}, 400)):
        r = s.client.post("/v1/cluster/plan", headers=AUTH, json=body)
        assert r.status_code == status, (body, r.text)
    assert s.client.post("/v1/cluster/plan", headers=AUTH,
                         content=b"[1]").status_code == 400
    msg = s.client.post("/v1/cluster/plan", headers=AUTH,
                        json={"model": "tiny", "nodes": ["alpha", "gamma"]}).json()
    assert msg["error"]["message"] == "gamma is not a paired Mac"


def test_a_pin_unloads_the_model_and_its_next_load_splits_at_the_pin(served):
    s = served
    first = s.alpha.acquire(s.path, Spec())
    assert first.split is None                      # it fits alpha
    r = s.client.post("/v1/cluster/pin", headers=AUTH,
                      json={"model": "tiny", "nodes": ["alpha", "beta"], "cuts": [2]})
    assert r.status_code == 200, r.text
    assert r.json() == {"model": "tiny", "file": "tiny.gguf",
                        "pin": {"nodes": ["alpha", "beta"], "cuts": [2]},
                        "evicted": True, "busy": False}
    assert first.gone.wait(60)
    assert s.client.get("/v1/cluster", headers=AUTH).json()["pins"] == [
        {"file": "tiny.gguf", "nodes": ["alpha", "beta"], "cuts": [2]}]
    plan = s.client.post("/v1/cluster/plan", headers=AUTH, json={"model": "tiny"}).json()
    assert plan["pinned"] is True and plan["plan"]["kind"] == "split"
    again = s.alpha.acquire(s.path, Spec())
    assert again.split is not None and again.split.plan.cuts == (2,)
    assert split_entry(s.alpha, s.path) is again
    # A pin with neither nodes nor cuts drops it; the split stands until
    # the model unloads.
    r = s.client.post("/v1/cluster/pin", headers=AUTH, json={"model": "tiny"})
    assert r.json()["pin"] is None and r.json()["evicted"] is True
    assert again.gone.wait(60)
    assert s.alpha.acquire(s.path, Spec()).split is None
    # A model that is cluster: never takes no pin.
    r = s.client.post("/v1/cluster/pin", headers=AUTH, json={"model": "kept", "cuts": [2]})
    assert r.status_code == 409 and "cluster: never" in r.json()["error"]["message"]


@pytest.mark.parametrize("body, status, message", [
    ({"model": "tiny", "cuts": [9]}, 400,
     "cuts: cut 9 is not a legal cut of this model (legal: 1-3)"),
    ({"model": "tiny", "nodes": ["alpha", "beta"], "cuts": [4]}, 400,
     "cuts: cut 4 is not a legal cut of this model (legal: 1-3)"),
    ({"model": "streamed", "cuts": [2]}, 409,
     "a pin cannot split streamed: stream: experts keeps it on one Mac; remove that "
     "setting first"),
], ids=["past the layers", "the last layer", "kept by a setting"])
def test_a_pin_every_load_would_refuse_is_refused_and_unloads_nothing(served, body, status,
                                                                      message):
    s = served
    first = s.alpha.acquire(s.path, Spec())
    r = s.client.post("/v1/cluster/pin", headers=AUTH, json=body)
    assert r.status_code == status, r.text
    assert r.json()["error"]["message"] == message
    assert s.client.get("/v1/cluster", headers=AUTH).json()["pins"] == []
    assert not first.gone.is_set()
    assert s.alpha.acquire(s.path, Spec()) is first


def test_a_mac_that_never_coordinates_takes_no_pin_and_says_so_in_its_status(served):
    s = served
    s.node.ccfg = dataclasses.replace(s.node.ccfg, coordinate="never")
    first = s.alpha.acquire(s.path, Spec())
    r = s.client.post("/v1/cluster/pin", headers=AUTH, json={"model": "tiny", "cuts": [2]})
    assert r.status_code == 409
    assert r.json()["error"]["message"] == (
        "this Mac does not coordinate a split (cluster.coordinate: never), so no pin "
        "applies to tiny here")
    assert s.client.get("/v1/cluster", headers=AUTH).json()["pins"] == []
    assert not first.gone.is_set()
    # The paired Mac reads the setting from this Mac's STAT.
    s.alpha.hosting.coordinate = "never"
    got = s.client.get("/v1/cluster?check=1", headers=AUTH).json()
    (row,) = got["peers"]
    assert got["coordinate"] == "never"
    assert row["name"] == "beta" and row["coordinate"] == "auto"
    assert s.beta.hosting.stat()[0]["coordinate"] == "auto"
    assert s.alpha.hosting.stat()[0]["coordinate"] == "never"


def test_a_pin_keeps_the_keep_mark_of_the_model_it_reloads(served):
    s = served
    s.alpha.pool.set_keep(s.path, True)
    first = s.alpha.acquire(s.path, Spec())
    r = s.client.post("/v1/cluster/pin", headers=AUTH, json={"model": "tiny", "cuts": [2]})
    assert r.status_code == 200 and r.json()["evicted"] is True
    assert first.gone.wait(60)
    again = s.alpha.acquire(s.path, Spec())
    assert again.split is not None
    (row,) = [r for r in s.alpha.pool.stats()["resident"] if r["kind"] == "chat"]
    assert row["kept"] is True


def test_a_pin_of_a_model_in_use_waits_for_its_requests(served):
    s = served
    entry = s.alpha.pool.acquire(s.path, None, "auto", build_spec=Spec())
    try:
        r = s.client.post("/v1/cluster/pin", headers=AUTH,
                          json={"model": "tiny", "cuts": [2]})
        assert r.json()["busy"] is True and r.json()["evicted"] is False
        assert not entry.gone.is_set()
    finally:
        s.alpha.pool.release(entry)


def test_the_ledger_and_the_metrics_show_each_hops_stages(served, monkeypatch):
    s = served
    entry = s.alpha.acquire(s.path, Spec(cluster=ALWAYS))
    drive(entry.split.owner, entry.split.owner.make_cache())
    # The ledger route sorts its percentiles off the event loop.
    on_loop = []
    summary = HopLedger.summary

    def spy(self, *a):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return summary(self, *a)

    monkeypatch.setattr(HopLedger, "summary", spy)
    got = s.client.get("/v1/cluster/ledger", headers=AUTH).json()
    assert on_loop == [False]
    (split,) = got["splits"]
    (hop,) = split["hops"]
    assert hop["peer"] == "beta" and hop["prefill"]["count"] == 1
    assert hop["decode"]["count"] == 2 and hop["decode"]["rtt_us"]["p50"] > 0
    # What the stages say of each Mac and the link, as a profile holds it.
    measured = split["measured"]
    assert set(measured["nodes"]) == {"alpha", "beta"}
    assert measured["nodes"]["beta"]["decode_samples"] == 2
    assert measured["links"]["beta"]["tcp"]["rtt_s"] > 0
    metrics = s.client.get("/v1/metrics", headers=AUTH).json()["server"]["cluster"]
    (msplit,) = metrics["splits"]
    assert msplit["hops"][0]["ledger"]["decode"]["count"] == 2
    text = s.client.get("/v1/metrics?format=prometheus", headers=AUTH).text
    assert 'gmlx_cluster_listening 1' in text
    assert any(line.startswith("gmlx_cluster_splits_hops_ledger_decode_count{")
               and line.endswith(" 2") for line in text.splitlines())


def _post(s, path, **body):
    return s.client.post(path, headers=AUTH, json=body)


def test_a_pin_with_expect_changes_only_the_pin_it_expects(served):
    s = served
    first = {"nodes": ["alpha", "beta"], "cuts": [2]}
    assert _post(s, "/v1/cluster/pin", model="tiny", expect=None, **first).status_code == 200
    # The plan route names the file's pin; a client that read it can
    # change it.
    assert _post(s, "/v1/cluster/plan", model="tiny").json()["pin"] == first
    r = _post(s, "/v1/cluster/pin", model="tiny", cuts=[1], expect={"cuts": [3]})
    assert r.status_code == 409, r.text
    assert r.json()["pin"] == first and "not the one expected" in r.json()["error"]["message"]
    assert s.node.splits.pinned(s.path).cuts == (2,)
    r = _post(s, "/v1/cluster/pin", model="tiny", expect=None)
    assert r.status_code == 409 and r.json()["pin"] == first
    r = _post(s, "/v1/cluster/pin", model="tiny", cuts=[1], expect=first)
    assert r.status_code == 200, r.text
    assert s.node.splits.pinned(s.path).cuts == (1,)
    # Without expect, a pin changes whatever pin there is, as before.
    assert _post(s, "/v1/cluster/pin", model="tiny").status_code == 200
    assert s.node.splits.pinned(s.path) is None
    for bad in ({"expect": 3}, {"expect": {"cuts": "x"}}, {"learn": "no"}):
        assert _post(s, "/v1/cluster/pin", model="tiny", cuts=[1], **bad).status_code == 400
    assert s.node.splits.pinned(s.path) is None


def test_a_pin_set_with_learn_false_keeps_its_splits_from_learning(served):
    from gmlx.cluster import profile

    s = served
    home = s.alpha.node.home
    ident = gguf_identity(s.path)
    r = _post(s, "/v1/cluster/pin", model="tiny", cuts=[2], learn=False)
    assert r.status_code == 200, r.text
    assert _post(s, "/v1/cluster/plan", model="tiny").json()["pin"] == {
        "nodes": [], "cuts": [2], "learn": False}
    from gmlx.serve.residency_teardown import wait_split_closes

    entry = s.alpha.acquire(s.path, Spec())
    assert entry.split is not None
    drive(entry.split.owner, entry.split.owner.make_cache())
    assert s.alpha.pool.evict(s.path) and entry.gone.wait(60) and wait_split_closes(60)
    assert profile.load(home, ident) is None
    # A pin set again without it learns.
    assert _post(s, "/v1/cluster/pin", model="tiny", cuts=[2]).status_code == 200
    entry = s.alpha.acquire(s.path, Spec())
    drive(entry.split.owner, entry.split.owner.make_cache())
    assert s.alpha.pool.evict(s.path) and entry.gone.wait(60) and wait_split_closes(60)
    assert profile.load(home, ident) is not None


def test_the_ledger_reads_only_the_stages_after_a_number(served):
    s = served
    entry = s.alpha.acquire(s.path, Spec(cluster=ALWAYS))
    drive(entry.split.owner, entry.split.owner.make_cache())
    first = s.client.get("/v1/cluster/ledger", headers=AUTH).json()
    (hop,) = first["splits"][0]["hops"]
    assert first["seq"] > 0 and hop["decode"]["count"] == 2
    drive(entry.split.owner, entry.split.owner.make_cache())
    after = s.client.get(f"/v1/cluster/ledger?since={first['seq']}", headers=AUTH).json()
    (split,) = after["splits"]
    assert split["hops"][0]["prefill"]["count"] == 1 and split["hops"][0]["decode"]["count"] == 2
    assert split["measured"]["nodes"]["beta"]["decode_samples"] == 2
    assert after["seq"] > first["seq"]
    late = s.client.get(f"/v1/cluster/ledger?since={after['seq']}", headers=AUTH).json()
    assert late["splits"][0]["hops"][0]["decode"]["count"] == 0
    assert late["splits"][0]["measured"]["nodes"]["beta"]["decode_samples"] == 0
    for bad in ("x", "-1", "1.5", "9" * 40):
        r = s.client.get(f"/v1/cluster/ledger?since={bad}", headers=AUTH)
        assert r.status_code == 400, bad


# M28: POST /v1/cluster/plan respects kept_here settings consistently with
# Splits.prepare and POST /v1/cluster/pin.

def test_plan_route_respects_kept_here_for_streamed_model(served):
    s = served
    r = s.client.post("/v1/cluster/plan", headers=AUTH, json={"model": "streamed"})
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["plan"]["kind"] == "local"
    assert any("stream: experts keeps it on one Mac" in line for line in doc["plan"]["reasons"])
    # Pinning forces cluster: always, which must refuse with 422 (ClusterRefusal).
    r_pin = s.client.post("/v1/cluster/plan", headers=AUTH,
                          json={"model": "streamed", "cuts": [2]})
    assert r_pin.status_code == 422, r_pin.text
    assert "stream: experts keeps it on one Mac" in r_pin.json()["error"]["message"]


# POST /v1/cluster/pin echoes learn/bench flags and refuses empty or
# comma-only strings without clearing an existing pin.

def test_pin_route_echoes_flags_and_rejects_empty_csv_strings(served):
    s = served
    ok = _post(s, "/v1/cluster/pin", model="tiny", cuts=[2], learn=False, bench=True)
    assert ok.status_code == 200, ok.text
    assert ok.json()["pin"] == {"nodes": [], "cuts": [2], "learn": False, "bench": True}
    for bad in ({"cuts": ""}, {"cuts": ","}, {"cuts": "1,,2"}, {"nodes": ""}, {"nodes": "a,,b"},
                {"nodes": [], "cuts": []}, {"nodes": []}, {"cuts": []}):
        r = _post(s, "/v1/cluster/pin", model="tiny", **bad)
        assert r.status_code == 400, (bad, r.text)
    # Existing pin must still be intact.
    assert s.node.splits.pinned(s.path) is not None
    assert s.node.splits.pinned(s.path).cuts == (2,)
    assert s.node.splits.bench_pinned(s.path) is True


# OSError from ClusterHome.node_id() converts to PairingError so
# GET /v1/cluster and POST /v1/cluster/plan return clean handled responses.

def test_routes_handle_unwritable_home_node_id_oserror(served, monkeypatch, tmp_path):
    from gmlx.cluster import pairing, routes as cluster_routes
    from gmlx.serve.patches.cluster import STORE_UNREAD

    s = served
    fresh = pairing.ClusterHome(tmp_path / "ro-cluster")
    monkeypatch.setattr(s.node, "home", fresh)
    monkeypatch.setattr(pairing, "_write_private",
                        lambda *a, **k: (_ for _ in ()).throw(PermissionError("read-only")))

    # Running cluster with unwritable store: GET /v1/cluster returns 200 with
    # STORE_UNREAD_RUNNING; POST /v1/cluster/plan returns handled 500 JSON.
    r_status = s.client.get("/v1/cluster", headers=AUTH)
    assert r_status.status_code == 200, r_status.text
    assert r_status.json()["reason"] == cluster_routes.STORE_UNREAD_RUNNING

    r_plan = _post(s, "/v1/cluster/plan", model="tiny")
    assert r_plan.status_code == 500, r_plan.text
    assert r_plan.json()["error"]["message"] == STORE_UNREAD

    # Cluster off (_NODE is None) with unwritable default home: GET /v1/cluster
    # returns 200 with node_id=None and STORE_UNREAD.
    monkeypatch.setattr(sc, "_NODE", None)
    monkeypatch.setattr(pairing, "default_home", lambda: tmp_path / "ro-cluster-2")
    r_off = s.client.get("/v1/cluster", headers=AUTH)
    assert r_off.status_code == 200, r_off.text
    assert r_off.json()["node_id"] is None
    assert r_off.json()["reason"] == STORE_UNREAD


# POST /v1/cluster/plan rejects huge integer ctx/width with HTTP 400
# instead of crashing with OverflowError.

def test_plan_route_bounds_huge_ctx_and_width(served):
    s = served
    for body in ({"model": "tiny", "ctx": 10**400}, {"model": "tiny", "width": 10**400}):
        r = _post(s, "/v1/cluster/plan", **body)
        assert r.status_code == 400, (body, r.text)
        assert "too large" in r.json()["error"]["message"]


def test_status_route_unfinished_pushes_uppercase_gguf_and_paired_invalid_cuts(
        served, monkeypatch, tmp_path):
    """GET /v1/cluster reports unfinished_pushes from push_dir; _model accepts
    uppercase .GGUF; _check_pin still rejects cuts invalid on text-only even
    when mmproj_paired is True."""
    import gmlx.config as gcfg
    from gmlx.cluster import routes as cluster_routes
    from gmlx.cluster.cli import PinError
    from gmlx.cluster.placement import Pins
    from gmlx.cluster.segment import ClusterSpec

    s = served
    pdir = tmp_path / "push_status"
    pdir.mkdir()
    part = pdir / "half.gguf.push.part"
    part.write_bytes(b"123456")
    cfg = build_config({"cluster": {"push_dir": str(pdir)}})
    monkeypatch.setattr(sc, "_CFG", cfg)
    got = s.client.get("/v1/cluster", headers=AUTH).json()
    assert len(got["unfinished_pushes"]) == 1
    assert got["unfinished_pushes"][0]["bytes"] == 6

    # Uppercase .GGUF passes _model validation.
    up = tmp_path / "UPPER.GGUF"
    up.write_bytes(b"x")
    monkeypatch.setattr(serving, "resolve_request_model",
                        lambda mid: (str(up), Spec()))
    assert cluster_routes._model({"model": "upper"})[:2] == ("upper", str(up))

    # Invalid cuts under mmproj_paired=True (cut 99 invalid for both vision and
    # text-only) must raise PinError rather than silently falling back.
    monkeypatch.setattr(gcfg, "env_for", lambda rm: {})
    monkeypatch.setattr(cluster_routes, "_vision_spec",
                        lambda *a, **k: ClusterSpec(4, (2, 3)))
    monkeypatch.setattr("gmlx.cluster.placement.model_spec",
                        lambda path: ("qwen3", ClusterSpec(4, (1, 2, 3))))
    rm_paired = SimpleNamespace(mmproj="/fake/mmproj.gguf", mmproj_paired=True,
                                rope_scaling=None, stream=None, speculative=False,
                                draft_gguf=None, adapter_path=None, asr=False,
                                kv_bits=None, kv_quant_scheme=None)
    with pytest.raises(PinError, match="^cuts: "):
        cluster_routes._check_pin("vl", s.path, rm_paired, Pins((), (99,)))
