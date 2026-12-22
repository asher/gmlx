"""The cluster config keys: defaults, validation, the effect on a model's
load signature, the print-config round trip and when the cluster is on.
CPU only."""
from __future__ import annotations

import pytest

import gmlx.cluster as cluster
from gmlx.cluster import pairing
from gmlx.config import ClusterCfg, ConfigError, ModelClusterCfg, build_config, \
    resolve_model


def _doc(**model):
    return {"models": {"m": {"path": "/abs/m.gguf", **model}}}


def _resolved(doc):
    return resolve_model("m", build_config(doc))


def test_no_cluster_key_leaves_the_load_signature_alone():
    cfg = build_config(_doc())
    assert cfg.cluster == ClusterCfg() and cfg.models["m"].cluster is None
    r = resolve_model("m", cfg)
    assert r.cluster is None
    assert not any(isinstance(p, tuple) and p[:1] == ("cluster",)
                   for p in r.load_signature())


@pytest.mark.parametrize("value", ["auto", {"split": "auto"}, {}])
def test_an_explicit_auto_keeps_the_same_signature(value):
    assert _resolved(_doc(cluster=value)).load_signature() == \
        _resolved(_doc()).load_signature()


@pytest.mark.parametrize("value, want", [
    ("never", ModelClusterCfg(split="never")),
    (False, ModelClusterCfg(split="never")),
    ("always", ModelClusterCfg(split="always")),
    ({"nodes": ["studio", "laptop"], "cuts": [40]},
     ModelClusterCfg(split="auto", nodes=("studio", "laptop"), cuts=(40,))),
    ({"split": "always", "cuts": "40,62", "ctx": 32768, "width": 2},
     ModelClusterCfg(split="always", cuts=(40, 62), ctx=32768, width=2)),
])
def test_a_model_cluster_key_forks_the_signature(value, want):
    r = _resolved(_doc(cluster=value))
    assert r.cluster == want
    assert r.load_signature() != _resolved(_doc()).load_signature()


def test_an_mmproj_resolves_as_paired_only_with_the_mark_a_scan_or_pull_writes():
    """A split under cluster: always drops a paired mmproj and refuses one
    the user named. The scan's or a pull's mark is written with the
    mmproj, so it outlives the write; with no mmproj it means nothing."""
    cfg = build_config(_doc(mmproj="/abs/mmproj.gguf"))
    assert not resolve_model("m", cfg).mmproj_paired
    cfg = build_config(_doc(mmproj="/abs/mmproj.gguf", mmproj_paired=True))
    assert resolve_model("m", cfg).mmproj_paired
    assert not resolve_model("m", build_config(_doc(mmproj_paired=True))).mmproj_paired


@pytest.mark.parametrize("peer", [True, False], ids=["peer", "no-peer"])
def test_print_config_keeps_a_mark_the_file_set_and_the_scan_s_only_beside_a_peer(
        monkeypatch, peer):
    """--print-config prints the config the server runs: a mark the file
    set prints on any Mac; one the scan set in memory prints only beside
    a paired peer, as a write of the entry would."""
    import yaml

    from gmlx.serve import server as srv

    monkeypatch.setattr(srv.discovery, "paired_mark_matters", lambda: peer)
    cfg = build_config({"models": {
        "set": {"path": "/abs/a.gguf", "mmproj": "/abs/a-mm.gguf",
                "mmproj_paired": True},
        "scan": {"path": "/abs/b.gguf", "mmproj": "/abs/b-mm.gguf"}}})
    cfg.models["scan"].mmproj_paired = True
    dumped = yaml.safe_load(srv._dump_cfg_yaml(cfg))["models"]
    assert dumped["set"]["mmproj_paired"] is True
    assert dumped["scan"].get("mmproj_paired", False) is peer
    assert "mmproj_paired_written" not in dumped["set"]
    again = build_config({"models": dumped})
    assert resolve_model("set", again).mmproj_paired


def test_the_server_split_is_every_model_s_default():
    doc = {**_doc(), "cluster": {"split": "never"}}
    assert _resolved(doc).cluster == ModelClusterCfg(split="never")
    doc = {**_doc(cluster="auto"), "cluster": {"split": "never"}}
    assert _resolved(doc).cluster is None


@pytest.mark.parametrize("value, match", [
    (True, "ambiguous"),
    ("sometimes", "not one of"),
    ({"cuts": [40, 30]}, "must rise"),
    ({"cuts": [0]}, "above 0"),
    ({"split": "never", "nodes": ["a"]}, "no effect"),
    ({"nodes": ["a", "b"], "cuts": [10, 20]}, "take 1 cut"),
    ({"nodes": ["a", "a"]}, "named twice"),
    ({"nodes": ["a"]}, "at least one paired Mac"),
    ({"nodes": ["a"], "cuts": []}, "at least one paired Mac"),
    ({"width": 0}, "above 0"),
    ({"layers": 3}, "layers"),
    (5, "expected auto"),
])
def test_a_bad_model_cluster_key_is_refused(value, match):
    with pytest.raises(ConfigError, match=match):
        build_config(_doc(cluster=value))


def test_pins_under_a_server_never_are_refused():
    with pytest.raises(ConfigError, match="cluster.split: never"):
        build_config({**_doc(cluster={"cuts": [10]}), "cluster": {"split": "never"}})


@pytest.mark.parametrize("block, match", [
    ({"name": "Mac Studio"}, "not a node name"),
    ({"name": 123}, "expected a string"),
    ({"name": True}, "expected a string"),
    ({"port": 70000}, "not a TCP port"),
    ({"transport": "rdma"}, "not available"),
    ({"timeout_s": 0}, "above 0"),
    ({"timeout_s": float("inf")}, "finite number above 0"),
    ({"timeout_s": "inf"}, "finite number above 0"),
    ({"timeout_s": float("nan")}, "finite number above 0"),
    ({"forward_timeout_s": float("inf")}, "finite number above 0"),
    ({"drain_wait_s": float("nan")}, "finite number of at least 0"),
    ({"timeout_s": 2}, "cluster.timeout_s: expected more than 2"),
    ({"timeout_s": 1}, "between the progress reports"),
    ({"reserve_gb": -1}, "at least 0"),
    ({"enabled": "yes"}, "true or false"),
    ({"discover": 1}, "true or false"),
    ({"learn": "no"}, "cluster.learn: expected true or false"),
    ({"bind": ""}, "thunderbolt"),
    ({"bind": "0.0.0.0"}, "every network"),
    ({"bind": "::"}, "every network"),
    ({"bind": "[::]"}, "every network"),
    ({"bind": "*"}, "every network"),
    ({"bind": "0"}, "every network"),
    ({"load_timeout_s": 0}, "above 0"),
    ({"coordinate": "always"}, "'always' is not one of auto, never"),
    ({"rehome_idle_s": -1}, "at least 0"),
    ({"prot": 8790}, "prot"),
])
def test_a_bad_cluster_block_is_refused(block, match):
    with pytest.raises(ConfigError, match=match):
        build_config({**_doc(), "cluster": block})


def test_a_timeout_just_past_the_progress_interval_parses():
    assert build_config({**_doc(), "cluster": {"timeout_s": 2.5}}).cluster.timeout_s == 2.5


def test_the_cluster_block_parses():
    cfg = build_config({**_doc(), "cluster": {
        "enabled": True, "name": "studio", "port": 9000, "bind": "loopback",
        "discover": False, "coordinate": "never", "split": "always", "reserve_gb": 4,
        "timeout_s": 30, "forward_timeout_s": 120, "load_queue_timeout_s": 900,
        "drain_wait_s": 0, "load_timeout_s": 7200, "rehome_idle_s": 0,
        "push_dir": "/models", "push_reserve_gb": 50, "learn": False}})
    assert cfg.cluster == ClusterCfg(
        enabled=True, name="studio", port=9000, bind="loopback", discover=False,
        coordinate="never", split="always", reserve_gb=4.0, timeout_s=30.0,
        forward_timeout_s=120.0,
        load_queue_timeout_s=900.0, drain_wait_s=0.0, load_timeout_s=7200.0,
        rehome_idle_s=0.0, push_dir="/models", push_reserve_gb=50.0, learn=False)
    assert ClusterCfg().learn is True


def test_the_load_cap_defaults_to_an_hour():
    assert ClusterCfg().load_timeout_s == 3600.0


def test_the_first_node_is_this_mac():
    """``nodes`` must include this Mac (at any position) once cluster.name
    says which Mac this is."""
    ok = {**_doc(cluster={"nodes": ["studio", "laptop"]}), "cluster": {"name": "studio"}}
    assert _resolved(ok).cluster.nodes == ("studio", "laptop")
    last = {**_doc(cluster={"nodes": ["laptop", "studio"]}), "cluster": {"name": "studio"}}
    assert _resolved(last).cluster.nodes == ("laptop", "studio")
    bad = {**_doc(cluster={"nodes": ["laptop", "other"]}), "cluster": {"name": "studio"}}
    with pytest.raises(ConfigError, match="this Mac, 'studio'"):
        build_config(bad)


def test_cluster_settings_round_trip_through_print_config():
    import yaml

    from gmlx.serve import server as srv

    doc = {"models": {"a": {"path": "/abs/a.gguf"},
                      "b": {"path": "/abs/b.gguf", "cluster": "never"},
                      "c": {"path": "/abs/c.gguf",
                            "cluster": {"nodes": ["studio", "y"], "cuts": [12],
                                        "ctx": 4096}}},
           "cluster": {"name": "studio", "timeout_s": 30}}
    cfg = build_config(doc)
    dumped = yaml.safe_load(srv._dump_cfg_yaml(cfg))
    assert dumped["models"]["a"]["cluster"] == "auto"
    assert dumped["models"]["b"]["cluster"] == "never"
    assert dumped["models"]["c"]["cluster"] == {"nodes": ["studio", "y"], "cuts": [12],
                                                "ctx": 4096, "split": "auto"}
    again = build_config(dumped)
    assert again.cluster == cfg.cluster
    for mid in ("a", "b", "c"):
        assert resolve_model(mid, again).cluster == resolve_model(mid, cfg).cluster


def test_the_cluster_is_on_only_when_a_peer_is_paired(tmp_path, monkeypatch):
    home = pairing.ClusterHome(tmp_path)
    assert not cluster.enabled(ClusterCfg(), home)
    assert cluster.enabled(ClusterCfg(enabled=True), home)
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="00"))
    assert cluster.enabled(ClusterCfg(), home)
    assert not cluster.enabled(ClusterCfg(enabled=False), home)
    monkeypatch.setenv("GMLX_CLUSTER", "0")
    assert not cluster.enabled(ClusterCfg(enabled=True), home)


# M32: _normalize_model_cluster rejects falsy invalid values for nodes/cuts
# instead of coercing them to (), and _cluster_split maps False -> "never".

@pytest.mark.parametrize("value, match", [
    ({"cuts": 0}, "above 0"),
    ({"cuts": False}, "expected a list of layer numbers"),
    ({"cuts": True}, "expected a list of layer numbers"),
    ({"cuts": ""}, "expected a list of layer numbers"),
    ({"nodes": 0}, "expected a list of node names"),
    ({"nodes": False}, "expected a list of node names"),
    ({"nodes": ""}, "expected a list of node names"),
    ({"nodes": ["studio", 0]}, "is not a node name"),
    ({"split": True}, "ambiguous"),
])
def test_falsy_invalid_nodes_and_cuts_are_refused(value, match):
    with pytest.raises(ConfigError, match=match):
        build_config(_doc(cluster=value))


def test_cluster_split_false_maps_to_never():
    assert _resolved(_doc(cluster={"split": False})).cluster == ModelClusterCfg(split="never")
    assert build_config({**_doc(), "cluster": {"split": False}}).cluster.split == "never"
    with pytest.raises(ConfigError, match="ambiguous"):
        build_config({**_doc(), "cluster": {"split": True}})
