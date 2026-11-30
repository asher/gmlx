"""The cluster's routes on a serving Mac: behind the API key, off with the
reason, the splits this Mac coordinates and the segments it holds, the
plan of a configured model, a pin that unloads the model so its next
load splits at the pin, the stage ledger, and the cluster section of
/v1/metrics. CPU only: the Macs listen on loopback and the GGUF is minted
for the test."""
from __future__ import annotations

import importlib
import os
import shutil
from types import SimpleNamespace

import pytest

from gmlx.cluster import discovery
from gmlx.cluster.identity import gguf_identity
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
                                   "kept": {"path": kept, "cluster": "never"}}})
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


def test_the_ledger_and_the_metrics_show_each_hops_stages(served):
    s = served
    entry = s.alpha.acquire(s.path, Spec(cluster=ALWAYS))
    drive(entry.split.owner, entry.split.owner.make_cache())
    got = s.client.get("/v1/cluster/ledger", headers=AUTH).json()
    (split,) = got["splits"]
    (hop,) = split["hops"]
    assert hop["peer"] == "beta" and hop["prefill"]["count"] == 1
    assert hop["decode"]["count"] == 2 and hop["decode"]["rtt_us"]["p50"] > 0
    metrics = s.client.get("/v1/metrics", headers=AUTH).json()["server"]["cluster"]
    (msplit,) = metrics["splits"]
    assert msplit["hops"][0]["ledger"]["decode"]["count"] == 2
    text = s.client.get("/v1/metrics?format=prometheus", headers=AUTH).text
    assert 'gmlx_cluster_listening 1' in text
    assert any(line.startswith("gmlx_cluster_splits_hops_ledger_decode_count{")
               and line.endswith(" 2") for line in text.splitlines())
