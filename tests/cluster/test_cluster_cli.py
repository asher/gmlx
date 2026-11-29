"""`gmlx cluster` and the doctor's cluster check, over loopback between
two nodes in this process. The Thunderbolt bridge is stubbed out, so no
test reads this Mac's network or advertises."""
from __future__ import annotations

import json
import os
import re
import threading

import pytest

from gmlx.cluster import cli, discovery, identity, listener, pairing
from gmlx.cluster.link import pair_with
from gmlx.cluster.transport import TcpTransport
from gmlx.commands.doctor import check_cluster
from gmlx.config import build_config


@pytest.fixture(autouse=True)
def _no_bridge(monkeypatch):
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: None)
    monkeypatch.setattr(identity, "default_name", lambda: "alpha")


def _as(monkeypatch, node):
    """Run the CLI as ``node``: its store is the default one."""
    monkeypatch.setattr(pairing, "default_home", lambda: node.home.path)


def _config(tmp_path, **block) -> str:
    p = tmp_path / "gmlx.yaml"
    p.write_text(json.dumps({"cluster": {"name": "alpha", **block}}))
    return str(p)


def test_help_lists_the_actions(capsys):
    assert cli.cmd_cluster([]) == 0
    out = capsys.readouterr().out
    for act in cli.ACTIONS:
        assert re.search(rf"^  {act}\s", out, re.M)
    assert cli.cmd_cluster(["frob"]) == 2


def test_status_with_no_peer_says_the_cluster_is_off(make_node, monkeypatch, tmp_path,
                                                     capsys):
    _as(monkeypatch, make_node("alpha"))
    assert cli.cmd_cluster(["status", "--json", "--config", _config(tmp_path)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["enabled"] is False and doc["reason"] == "no peer is paired"
    assert doc["peers"] == [] and doc["bridge"] is None and doc["name"] == "alpha"


def test_status_reaches_a_paired_peer(nodes, monkeypatch, tmp_path, capsys):
    a, b = nodes
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status", "--json", "--config", _config(tmp_path)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["enabled"] is True and doc["reason"] == "a peer is paired"
    (row,) = doc["peers"]
    assert row["name"] == "beta" and row["up"] is True
    assert row["chip"] == "Apple M1" and row["ram"] == 8 << 30


def test_status_offline_connects_to_nobody(nodes, monkeypatch, tmp_path, capsys):
    a, b = nodes
    b.listener.stop()
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status", "--offline", "--config", _config(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "beta" in out and "not checked" in out


def test_status_reports_a_peer_that_is_down(nodes, monkeypatch, tmp_path, capsys):
    a, b = nodes
    b.listener.stop()
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status", "--config", _config(tmp_path)]) == 0
    assert re.search(r"beta .* down: ", capsys.readouterr().out)


def test_pair_with_a_code_and_a_host(make_node, monkeypatch, tmp_path, capsys):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), 1e12)
    _as(monkeypatch, a)
    rc = cli.cmd_cluster(["pair", "k7qd-2mx9pt", "--host", "127.0.0.1", "--port",
                          str(lst.port), "--name", "studio", "--config", _config(tmp_path)])
    assert rc == 0
    assert "paired with studio" in capsys.readouterr().out
    assert a.home.find("studio").node_id == b.home.node_id()
    assert lst.paired.wait(10)


def test_pair_with_a_bad_code_says_what_a_code_is(make_node, monkeypatch, tmp_path, capsys):
    _as(monkeypatch, make_node("alpha"))
    assert cli.cmd_cluster(["pair", "nope", "--host", "127.0.0.1", "--config",
                            _config(tmp_path)]) == 2
    assert "10 letters" in capsys.readouterr().err


def test_pair_without_a_bridge_asks_for_the_host(make_node, monkeypatch, tmp_path, capsys):
    _as(monkeypatch, make_node("alpha"))
    assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--config", _config(tmp_path)]) == 1
    assert "--host" in capsys.readouterr().err


def test_pair_waits_for_the_other_mac(make_node, monkeypatch, tmp_path, capsys):
    """`gmlx cluster pair` with no code prints one and stores the Mac that
    proves it. Its listener binds loopback only, since there is no bridge."""
    a, b = make_node("alpha"), make_node("beta")
    started = threading.Event()
    made = []

    class Spy(listener.Listener):
        def start(self):
            ok = super().start()
            made.append(self)
            started.set()
            return ok
    monkeypatch.setattr(listener, "Listener", Spy)
    monkeypatch.setattr(pairing, "new_code", lambda: "K7QD2MX9PT")
    _as(monkeypatch, a)
    rc = []
    t = threading.Thread(target=lambda: rc.append(cli.cmd_cluster(
        ["pair", "--port", "0", "--config", _config(tmp_path)])))
    t.start()
    try:
        assert started.wait(30)
        (lst,) = made
        assert lst.addresses == ["127.0.0.1"]
        pair_with(TcpTransport(), "127.0.0.1", lst.port, "K7QD2MX9PT", mine=b.mine())
    finally:
        t.join(60)
    assert rc == [0]
    out = capsys.readouterr().out
    assert "pairing code: K7QD2MX9PT" in out and "paired with beta" in out
    assert a.home.find("beta").node_id == b.home.node_id()


def test_remove_forgets_a_peer(nodes, monkeypatch, capsys):
    a, _ = nodes
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["remove", "beta"]) == 0
    assert a.home.peers() == []
    assert cli.cmd_cluster(["remove", "beta"]) == 1
    assert "no paired Mac named 'beta' (paired: none)" in capsys.readouterr().err


# The doctor check reads this Mac's records only.

def test_doctor_says_nothing_without_a_cluster(tmp_path):
    assert check_cluster(build_config({}), pairing.ClusterHome(tmp_path)) is None


def test_doctor_fails_a_peer_store_others_can_read(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="00"))
    os.chmod(home.peers_path, 0o644)
    c = check_cluster(build_config({}), home)
    assert c["status"] == "FAIL" and "chmod 600" in c["detail"]


@pytest.mark.parametrize("env, block, paired, status, detail", [
    ("0", {}, True, "PASS", "off (GMLX_CLUSTER=0)"),
    (None, {"enabled": False}, True, "PASS", "off (cluster.enabled)"),
    (None, {"enabled": True}, False, "WARN", "no Mac is paired"),
    (None, {}, True, "WARN", "no Thunderbolt bridge"),
    (None, {"bind": "loopback"}, True, "PASS", "bind loopback"),
])
def test_doctor_cluster_states(tmp_path, monkeypatch, env, block, paired, status, detail):
    if env is not None:
        monkeypatch.setenv("GMLX_CLUSTER", env)
    home = pairing.ClusterHome(tmp_path)
    if paired:
        home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="00"))
    c = check_cluster(build_config({"cluster": block}), home)
    assert c["status"] == status and detail in c["detail"]


def test_doctor_names_the_bridge_addresses(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: "bridge0")
    monkeypatch.setattr(discovery, "interface_addrs", lambda dev: discovery.InterfaceAddrs(
        True, ("169.254.1.2",), ()))
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="00"))
    c = check_cluster(build_config({}), home)
    assert c["status"] == "PASS" and "bridge0 (169.254.1.2)" in c["detail"]
    monkeypatch.setattr(discovery, "interface_addrs", lambda dev: discovery.InterfaceAddrs(
        False, (), ()))
    assert check_cluster(build_config({}), home)["status"] == "WARN"
