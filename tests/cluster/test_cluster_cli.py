"""`gmlx cluster` and the doctor's cluster check, over loopback between
two nodes in this process. The Thunderbolt bridge is stubbed out, so no
test reads this Mac's network or advertises."""
from __future__ import annotations

import errno
import http.client
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import types

import pytest

import gmlx
from gmlx.cluster import cli, discovery, identity, link, listener, localnet, pairing
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterProtocolError, ClusterRemoteError, Status
from gmlx.cluster.link import open_link, pair_with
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


def test_status_leaves_the_port_the_other_mac_keeps_for_this_one(nodes, monkeypatch,
                                                                tmp_path, capsys):
    """A CLI listens on no port: its links name none, so a status run with
    a config of another cluster.port than the server's never points the
    other Mac's record of this one at a port nobody holds."""
    a, b = nodes
    port = a.listen().port
    link = open_link(TcpTransport(), "127.0.0.1", b.listener.port, peer=a.home.find("beta"),
                     mine=a.mine(port))
    link.bye()
    b.settle()
    assert b.home.find("alpha").port == port
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status", "--config", _config(tmp_path, port=8790)]) == 0
    b.settle()
    assert "up" in capsys.readouterr().out
    assert b.home.find("alpha").port == port


def test_a_portless_link_moves_the_host_and_keeps_the_port(nodes):
    """A Mac that only hosts layers never dials: a status, plan or push
    run on it is what heals the other Mac's record after its address
    changes. Its HELLO names no port, so the host moves and the port the
    server listens on stays."""
    a, b = nodes
    port = a.listen().port
    peer_id = a.home.node_id()
    b.home.update_address(peer_id, "192.0.2.7", port)
    link = open_link(TcpTransport(), "127.0.0.1", b.listener.port, peer=a.home.find("beta"),
                     mine=identity.node_info(peer_id, a.name))
    link.bye()
    b.settle()
    rec = b.home.find("alpha")
    assert (rec.host, rec.port) == ("127.0.0.1", port)


def test_a_portless_link_keeps_a_port_saved_while_it_proved(nodes, monkeypatch):
    """The stored port is read under the store's lock: a port the peer's
    server link saves while a portless link is still proving its key is
    kept, never put back to the one read before the proof."""
    a, b = nodes
    port = a.listen().port
    peer_id = a.home.node_id()
    b.home.update_address(peer_id, "192.0.2.7", port + 1)
    find_id = b.home.find_id

    def stale_find_id(node_id):
        rec = find_id(node_id)
        b.home.update_address(peer_id, "192.0.2.7", port)   # the server link reconnects
        return rec
    monkeypatch.setattr(b.home, "find_id", stale_find_id)
    link = open_link(TcpTransport(), "127.0.0.1", b.listener.port, peer=a.home.find("beta"),
                     mine=identity.node_info(peer_id, a.name))
    link.bye()
    b.settle()
    rec = b.home.find("alpha")
    assert (rec.host, rec.port) == ("127.0.0.1", port)


def test_status_prints_an_ipv6_address_in_brackets(make_node, monkeypatch, tmp_path,
                                                   capsys):
    a = make_node("alpha")
    a.home.add_peer(pairing.PeerRecord(node_id="b" * 32, name="beta", key="00" * 32,
                                       host="fe80::1%bridge0", port=8790))
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status", "--offline", "--config", _config(tmp_path)]) == 0
    assert re.search(r"^  beta +\[fe80::1%bridge0\]:8790 +not checked$",
                     capsys.readouterr().out, re.M)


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


@pytest.mark.parametrize("tty", [False, True], ids=["stdin", "prompt"])
def test_pair_reads_the_code_from_stdin_or_a_prompt_for_a_dash(make_node, monkeypatch,
                                                              tmp_path, capsys, tty):
    """`pair -` keeps the code out of the process list: it reads it from a
    prompt that does not echo, or from stdin when that is not a terminal."""
    import getpass
    import io

    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), 1e12)
    _as(monkeypatch, a)
    stdin = io.StringIO("" if tty else "k7qd-2mx9pt\n")
    stdin.isatty = lambda: tty
    monkeypatch.setattr(sys, "stdin", stdin)
    asked = []
    monkeypatch.setattr(getpass, "getpass",
                        lambda prompt: asked.append(prompt) or " K7QD2MX9PT ")
    rc = cli.cmd_cluster(["pair", "-", "--host", "127.0.0.1", "--port", str(lst.port),
                          "--config", _config(tmp_path)])
    assert rc == 0
    assert asked == (["pairing code: "] if tty else [])
    assert a.home.find_id(b.home.node_id()) is not None
    assert lst.paired.wait(10)


def test_pair_with_a_dash_and_no_code_given_pairs_nothing(make_node, monkeypatch, tmp_path,
                                                         capsys):
    import io

    _as(monkeypatch, make_node("alpha"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert cli.cmd_cluster(["pair", "-", "--host", "127.0.0.1", "--config",
                            _config(tmp_path)]) == 2
    assert "no pairing code was given" in capsys.readouterr().err


def test_two_macs_of_one_name_each_keep_the_other_under_another(make_node, monkeypatch,
                                                               tmp_path, capsys):
    """Macs whose node names are equal, as a shared cluster.name gives
    them, never store a peer under their own name, which the split
    planner would refuse as two offers of one name."""
    a, b = make_node("alpha"), make_node("beta")
    b.name = "studio"
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), 1e12)
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--host", "127.0.0.1", "--port",
                            str(lst.port), "--config", _config(tmp_path, name="studio")]) == 0
    assert lst.paired.wait(10)
    assert "paired with studio-2" in capsys.readouterr().out
    assert [p.name for p in a.home.peers()] == ["studio-2"]
    assert [p.name for p in b.home.peers()] == ["studio-2"]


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

    armed = []

    class Spy(listener.Listener):
        def start(self, **kw):
            armed.append(self._pair_key is not None)
            ok = super().start(**kw)
            made.append(self)
            started.set()
            return ok
    monkeypatch.setattr(listener, "Listener", Spy)
    monkeypatch.setattr(pairing, "new_code", lambda: "K7QD2MX9PT")
    # The command notes that it waits on the port, for a server that
    # starts meanwhile, and takes the note back as it stops.
    held = threading.Event()
    hold = pairing.ClusterHome.hold_port

    def note(self, port, expires):
        hold(self, port, expires)
        held.set()
    monkeypatch.setattr(pairing.ClusterHome, "hold_port", note)
    _as(monkeypatch, a)
    rc = []
    t = threading.Thread(target=lambda: rc.append(cli.cmd_cluster(
        ["pair", "--port", "0", "--config", _config(tmp_path)])))
    t.start()
    try:
        assert started.wait(30) and held.wait(30)
        (lst,) = made
        assert lst.addresses == ["127.0.0.1"]
        assert a.home.pairing_holds(lst.port) is not None
        pair_with(TcpTransport(), "127.0.0.1", lst.port, "K7QD2MX9PT", mine=b.mine())
    finally:
        t.join(60)
    assert rc == [0] and armed == [True]
    assert a.home.pairing_holds(lst.port) is None
    assert not a.home.port_hold_file(lst.port).exists()
    out = capsys.readouterr().out
    assert "pairing code: K7QD2MX9PT" in out and "paired with beta" in out
    assert a.home.find("beta").node_id == b.home.node_id()


@pytest.mark.parametrize("opens", [True, False], ids=["opens", "stays shut"])
def test_the_pair_commands_note_is_there_before_its_first_bind(make_node, opens):
    """A server that starts between the command's first bind and its note
    waits for the port. A port that stays shut takes the note back, and
    another command's live note stays. A retry notes the port only once
    it is the command's own, and then its note replaces any other."""
    a = make_node("alpha")
    port = 47123                        # no socket opens on it
    seen, bound = [], []

    class Shut:
        def __init__(self):
            self.port = port

        def start(self, retry=False, on_bound=None):
            seen.append(a.home.pairing_holds(port))
            if opens:
                on_bound()
                bound.append(a.home.pairing_holds(port))
            return opens
    expires = time.time() + 600
    assert cli._bind(Shut(), a.home, expires) is opens
    assert seen == [expires]
    assert (a.home.pairing_holds(port) == expires) is opens
    a.home.port_hold_file(port).write_text(json.dumps(
        {"pid": os.getppid(), "port": port, "expires": expires + 1}))
    assert cli._bind(Shut(), a.home, expires) is opens
    assert seen[-1] == expires + 1      # the other command's note, as it was
    assert a.home.pairing_holds(port) == (expires if opens else expires + 1)
    a.home.port_hold_file(port).unlink()
    assert cli._bind(Shut(), a.home, expires, retry=True) is opens
    assert seen[-1] is None
    assert (a.home.pairing_holds(port) == expires) is opens
    # The retry's note is there once the port is its own, before the start
    # goes on to look up the bridge.
    assert bound == ([expires] * 3 if opens else [])


def test_a_pair_handed_to_a_running_server_says_so_once_and_nothing_on_stderr(tmp_path):
    """`gmlx cluster pair` beside a running server, whose listener holds
    the port: the command hands the server its code and says so in one
    line. Its stderr says nothing of a cluster that is off, which it is
    not."""
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    held.listen(1)                      # the running server's listener
    port = held.getsockname()[1]
    root = os.path.dirname(os.path.dirname(os.path.abspath(gmlx.__file__)))
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "data"), PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH"))
                                          if p))
    env.pop("GMLX_CLUSTER", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "gmlx", "cluster", "pair", "--port", str(port), "--config",
         _config(tmp_path, bind="loopback", discover=False)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    lines: queue.Queue = queue.Queue()

    def read():
        for line in iter(proc.stdout.readline, ""):
            lines.put(line.rstrip("\n"))
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    out = []
    try:
        while not out or not (out[-1] or "").startswith("pairing code:"):
            out.append(lines.get(timeout=60))
            if out[-1] is None:
                break
    finally:
        proc.kill()
        held.close()
    err = proc.stderr.read()
    proc.wait(60)
    assert "the cluster is off" not in err and "is in use" not in err, err
    assert out[0] == (f"Port {port} is in use on this Mac. If gmlx holds it, this pairing "
                      "goes through it. If another program holds it, press Ctrl-C and run "
                      "again with --port."), (out, err)
    assert (out[1] or "").startswith("pairing code: "), (out, err)


def test_a_waiting_pair_that_cannot_store_says_why_in_one_line(make_node, monkeypatch,
                                                                tmp_path, capsys):
    a, b = make_node("alpha"), make_node("beta")
    started = threading.Event()
    made = []

    class Spy(listener.Listener):
        def start(self, **kw):
            ok = super().start(**kw)
            made.append(self)
            started.set()
            return ok

    def full(self, rec, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(listener, "Listener", Spy)
    monkeypatch.setattr(pairing, "new_code", lambda: "K7QD2MX9PT")
    monkeypatch.setattr(pairing.ClusterHome, "add_peer", full)
    _as(monkeypatch, a)
    rc = []
    t = threading.Thread(target=lambda: rc.append(cli.cmd_cluster(
        ["pair", "--port", "0", "--config", _config(tmp_path)])))
    t.start()
    try:
        assert started.wait(30)
        (lst,) = made
        with pytest.raises(ClusterRemoteError, match="could not store the pairing") as e:
            pair_with(TcpTransport(), "127.0.0.1", lst.port, "K7QD2MX9PT", mine=b.mine())
        assert e.value.status == Status.E_INTERNAL
    finally:
        t.join(60)
    assert rc == [1]
    (line,) = capsys.readouterr().err.splitlines()
    assert line == "error: alpha could not store the pairing: [Errno 28] No space left on device"
    assert a.home.peers() == [] and b.home.peers() == []


def _spy_waits(monkeypatch, codes):
    """Patch what `gmlx cluster pair` without a code makes, so a test can
    wait on it: returns two queues, of ``(listener, started)`` for each
    start, retries included, and of each key it hands over in the pending
    folder."""
    starts, handed = queue.Queue(), queue.Queue()

    class Spy(listener.Listener):
        def start(self, **kw):
            ok = super().start(**kw)
            starts.put((self, ok))
            return ok
    real = pairing.ClusterHome.write_pending

    def write_pending(self, key, expires, name=None):
        real(self, key, expires, name=name)
        handed.put(key)
    codes = iter(codes)
    monkeypatch.setattr(listener, "Listener", Spy)
    monkeypatch.setattr(pairing.ClusterHome, "write_pending", write_pending)
    monkeypatch.setattr(pairing, "new_code", lambda: next(codes))
    return starts, handed


def _waiting(tmp_path, *argv, name="alpha"):
    """`gmlx cluster pair` without a code, in a thread: (thread, [rc])."""
    rc = []
    t = threading.Thread(target=lambda: rc.append(cli.cmd_cluster(
        ["pair", *argv, "--config", _config(tmp_path, name=name)])), daemon=True)
    t.start()
    return t, rc


def _no_docs(home) -> bool:
    return not list(home.pending_dir.glob("*.json"))


def _until_started(starts) -> None:
    """Wait for a start that bound the port, past the retries that did not."""
    while not starts.get(timeout=30)[1]:
        pass


class _Bonjour:
    """dns-sd on a bridge that both nodes share, in this process. Each
    instance name holds its registrations in order, as two processes of
    one Mac may register one name."""

    def __init__(self, monkeypatch):
        self.adverts: dict = {}
        bonjour = self

        class Advert:
            def __init__(self, instance, port, txt):
                self.instance, self.row = instance, (port, dict(txt))
                bonjour.adverts.setdefault(instance, []).append(self.row)

            def stop(self, timeout=10.0):
                rows = bonjour.adverts.get(self.instance, [])
                if self.row in rows:
                    rows.remove(self.row)
                if not rows:
                    bonjour.adverts.pop(self.instance, None)
        self.Advert = Advert
        monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: "bridge0")
        monkeypatch.setattr(discovery, "interface_addrs",
                            lambda dev: discovery.InterfaceAddrs(True, (), ()))
        monkeypatch.setattr(discovery, "advertise",
                            lambda inst, port, dev, txt: Advert(inst, port, txt))
        monkeypatch.setattr(discovery, "browse", lambda dev, s=3.0: list(self.adverts))
        monkeypatch.setattr(discovery, "resolve", lambda inst, dev, s=3.0: [
            discovery.Resolved(inst, "alpha.local", port, 15, txt)
            for port, txt in self.adverts.get(inst, [])])
        monkeypatch.setattr(discovery, "addresses", lambda host, dev, s=3.0: [
            discovery.Address(host, "127.0.0.1", 15)])


def test_a_pairing_handed_to_a_running_server_is_found_and_printed(make_node, monkeypatch,
                                                                     tmp_path, capsys):
    """`gmlx cluster pair` beside a server whose listener holds the port
    prints the address and port to pass, and advertises the pairing at the
    server's port, so `gmlx cluster pair CODE` on the other Mac finds it
    with no --host."""
    a, b = make_node("alpha"), make_node("beta")
    bonjour = _Bonjour(monkeypatch)
    monkeypatch.setattr(discovery, "interface_addrs",
                        lambda dev: discovery.InterfaceAddrs(True, ("169.254.7.7",), ()))
    starts, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    _as(monkeypatch, a)
    port = a.listen().port
    # The server's standing advert, under this Mac's name.
    server = bonjour.Advert("alpha", port, {"node": a.home.node_id(), "proto": str(P.PROTO)})
    t, rc = _waiting(tmp_path, "--port", str(port))
    try:
        handed.get(timeout=30)
        deadline = time.monotonic() + 30
        while len(bonjour.adverts) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert bonjour.adverts[cli.pairing_instance("alpha")] == [
            (port, {"node": a.home.node_id(), "pairing": "1", "proto": str(P.PROTO)})]
        _as(monkeypatch, b)
        assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--config",
                                _config(tmp_path, name="beta")]) == 0
    finally:
        t.join(60)
    assert rc == [0] and list(bonjour.adverts) == ["alpha"]
    server.stop()
    out = capsys.readouterr().out
    assert f"If it does not find this Mac, add: --host 169.254.7.7 --port {port}" in out
    assert "paired with alpha" in out and "paired with beta" in out
    assert a.home.find("beta").node_id == b.home.node_id()


def test_a_pairing_advert_name_fits_a_dns_sd_instance_name():
    """A node name of the full 63 characters still advertises a pairing
    handed to its server: dns-sd refuses an instance name over 63 bytes."""
    name = "a" * 63
    assert len(cli.pairing_instance(name).encode()) <= 63
    assert cli.pairing_instance(name).endswith(" (pairing)")
    assert cli.pairing_instance("alpha") == "alpha (pairing)"


def test_the_joiner_takes_a_pairing_registered_under_a_server_name(monkeypatch, capsys):
    """One name may hold a server's advert and a pairing's, in either
    order, as mDNSResponder lists them: the joiner finds the pairing."""
    bonjour = _Bonjour(monkeypatch)
    bonjour.Advert("alpha", 8790, {"node": "a1", "proto": "1"})
    bonjour.Advert("alpha", 8790, {"node": "a1", "pairing": "1", "proto": "1"})
    bonjour.Advert("beta", 8790, {"node": "b1", "proto": "1"})
    assert cli._find_waiting(0) == ("127.0.0.1", 8790)
    bonjour.adverts["alpha"].reverse()
    assert cli._find_waiting(0) == ("127.0.0.1", 8790)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("order", ["first", "second"])
@pytest.mark.parametrize("holder", ["serve", "command"])
def test_two_waiting_pairs_are_each_paired_by_their_own_joiner(make_node, monkeypatch,
                                                                tmp_path, capsys, holder,
                                                                order):
    """Two `gmlx cluster pair` commands wait on one Mac at once, the port
    held by a serve-like listener or by the first command. Each code pairs
    the joiner that proves it, in either order, and each command reports
    only its own."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    starts, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT", "H4RW8NC3JV"])
    _as(monkeypatch, a)
    if holder == "serve":
        port = a.listen().port
        one, rc1 = _waiting(tmp_path, "--port", str(port), "--name", "one")
        handed.get(timeout=30)
    else:
        one, rc1 = _waiting(tmp_path, "--port", "0", "--name", "one")
        lst, ok = starts.get(timeout=30)
        assert ok
        port = lst.port
    two, rc2 = _waiting(tmp_path, "--port", str(port), "--name", "two")
    handed.get(timeout=30)
    joins = [(b, "K7QD2MX9PT"), (c, "H4RW8NC3JV")]
    for node, code in joins if order == "first" else joins[::-1]:
        pair_with(TcpTransport(), "127.0.0.1", port, code, mine=node.mine())
        if holder == "command" and order == "first" and code == "K7QD2MX9PT":
            one.join(60)            # the first command ends, and the second
            _until_started(starts)  # takes the port over
    one.join(60)
    two.join(60)
    assert rc1 == [0] and rc2 == [0]
    out = capsys.readouterr().out
    assert out.count("paired with one") == 1 and out.count("paired with two") == 1
    assert a.home.find("one").node_id == b.home.node_id()
    assert a.home.find("two").node_id == c.home.node_id()
    assert _no_docs(a.home)


def test_a_repairing_handed_to_the_listener_holding_the_port_is_reported(
        nodes, monkeypatch, tmp_path, capsys):
    """A Mac paired before pairs again through the listener that holds the
    port: the waiting command reports it, though its node id is not new."""
    a, b = nodes
    starts, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    _as(monkeypatch, b)
    t, rc = _waiting(tmp_path, "--port", str(b.listener.port), name="beta")
    try:
        handed.get(timeout=30)
        pair_with(TcpTransport(), "127.0.0.1", b.listener.port, "K7QD2MX9PT", mine=a.mine())
    finally:
        t.join(60)
    assert rc == [0]
    assert "paired with alpha" in capsys.readouterr().out
    assert _no_docs(b.home)


def test_a_claimed_code_survives_ctrl_c_and_reports_its_outcome(make_node, monkeypatch,
                                                                tmp_path, capsys):
    """Ctrl-C lands while the listener holding the port stores a pairing
    it has claimed: the command waits for the outcome and prints it."""
    a, b = make_node("alpha"), make_node("beta")
    serve = a.listen()
    _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    claimed, release, settled = threading.Event(), threading.Event(), threading.Event()
    home_cls = pairing.ClusterHome
    real_claim, real_add, real_settle = (home_cls.claim_pending, home_cls.add_peer,
                                         home_cls.settle_pending)

    def claim(self, key):
        ok = real_claim(self, key)
        claimed.set()
        return ok

    def add(self, rec, **kw):
        assert release.wait(30)
        return real_add(self, rec, **kw)

    def settle(self, key, outcome):
        try:
            return real_settle(self, key, outcome)
        finally:
            settled.set()
    joiner = []

    def pause(seconds):
        if not joiner:
            # The first look: a joiner proves the code, and Ctrl-C lands
            # once the listener has claimed it.
            joiner.append(threading.Thread(target=pair_with, args=(
                TcpTransport(), "127.0.0.1", serve.port, "K7QD2MX9PT"),
                kwargs={"mine": b.mine()}, daemon=True))
            joiner[0].start()
            assert claimed.wait(30)
            raise KeyboardInterrupt
        release.set()               # the store goes on only while the command waits
        assert settled.wait(30)
    monkeypatch.setattr(home_cls, "claim_pending", claim)
    monkeypatch.setattr(home_cls, "add_peer", add)
    monkeypatch.setattr(home_cls, "settle_pending", settle)
    monkeypatch.setattr(cli, "_pause", pause)
    _as(monkeypatch, a)
    t, rc = _waiting(tmp_path, "--port", str(serve.port))
    try:
        t.join(60)
    finally:
        release.set()
    joiner[0].join(30)
    assert rc == [0]
    assert "paired with beta" in capsys.readouterr().out
    assert a.home.find("beta").node_id == b.home.node_id()
    assert _no_docs(a.home)


def test_a_waiting_pair_takes_over_the_port_when_its_holder_exits(make_node, monkeypatch,
                                                                  tmp_path, capsys):
    a, b = make_node("alpha"), make_node("beta")
    serve = a.listen()
    port = serve.port
    starts, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    _as(monkeypatch, a)
    t, rc = _waiting(tmp_path, "--port", str(port))
    try:
        assert starts.get(timeout=30)[1] is False
        handed.get(timeout=30)
        serve.stop()
        _until_started(starts)
        pair_with(TcpTransport(), "127.0.0.1", port, "K7QD2MX9PT", mine=b.mine())
    finally:
        t.join(60)
    assert rc == [0]
    out = capsys.readouterr().out
    assert f"Port {port} is free again; this command waits on it now." in out
    assert "paired with beta" in out and _no_docs(a.home)


def test_a_waiting_pair_past_the_cap_is_refused_in_one_line(make_node, monkeypatch, tmp_path,
                                                            capsys):
    a = make_node("alpha")
    serve = a.listen()
    for i in range(pairing.PENDING_MAX):
        a.home.write_pending(bytes([i]) * 32, time.time() + 600)
    _as(monkeypatch, a)
    t, rc = _waiting(tmp_path, "--port", str(serve.port))
    t.join(60)
    assert rc == [1]
    (line,) = capsys.readouterr().err.splitlines()
    assert line == (f"error: cannot hand the pairing to the listener on port {serve.port}: "
                    f"{pairing.PENDING_MAX} pairings already wait on this Mac; finish or "
                    "stop one of them first")


@pytest.mark.parametrize("end", ["ctrl-c", "expiry", "damaged"])
def test_a_handed_code_nobody_proves_ends_in_one_line(make_node, monkeypatch, tmp_path,
                                                      capsys, end):
    """A handed code that no joiner proves: Ctrl-C and expiry take it back,
    and a document that no longer reads says where it is."""
    a = make_node("alpha")
    serve = a.listen()
    _, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    late = [0.0]
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(
        time=lambda: time.time() + late[0], monotonic=time.monotonic))

    def pause(seconds):
        key = handed.get_nowait()
        if end == "ctrl-c":
            raise KeyboardInterrupt
        if end == "expiry":
            late[0] = pairing.PAIR_WINDOW_S + 1
        else:
            a.home.pending_file(key).write_text("{")
    monkeypatch.setattr(cli, "_pause", pause)
    _as(monkeypatch, a)
    rc = cli.cmd_cluster(["pair", "--port", str(serve.port), "--config", _config(tmp_path)])
    line = capsys.readouterr().err.splitlines()[-1]
    if end == "ctrl-c":
        assert rc == 130 and line == "stopped; no Mac was paired"
    elif end == "expiry":
        assert rc == 1
        assert line == "error: the pairing code expired; run `gmlx cluster pair` again"
    else:
        assert rc == 1 and line.startswith(f"error: {a.home.pending_dir}/")
        assert line.endswith("; remove it and pair again")
        assert a.home.pending_keys() == []      # the next look sweeps it
    assert _no_docs(a.home) and a.home.peers() == []


def test_two_joiners_proving_the_waiting_code_at_once_pair_one(make_node, monkeypatch,
                                                                tmp_path, capsys):
    """Both prove the code of the command's own listener and pass both
    checks together: one pairs, the other is told another Mac took the
    code, and the command reports the one that paired."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    starts, _ = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    gate = threading.Barrier(2, timeout=30)
    refused = threading.Event()
    real_check, real_refuse = identity.version_refusal, listener.Listener._refuse_logged
    real_add = pairing.ClusterHome.add_peer

    def check(mine, theirs, **kw):
        if mine.get("name") == "alpha":         # the waiting command's listener
            gate.wait()
        return real_check(mine, theirs, **kw)

    def refuse(self, *args, **kw):
        real_refuse(self, *args, **kw)
        refused.set()

    def add(self, rec, **kw):                   # the store waits for the refusal
        assert refused.wait(30)
        return real_add(self, rec, **kw)
    monkeypatch.setattr(identity, "version_refusal", check)
    monkeypatch.setattr(listener.Listener, "_refuse_logged", refuse)
    monkeypatch.setattr(pairing.ClusterHome, "add_peer", add)
    _as(monkeypatch, a)
    t, rc = _waiting(tmp_path, "--port", "0")
    lst, ok = starts.get(timeout=30)
    assert ok
    said = {}

    def join(node):
        try:
            pair_with(TcpTransport(), "127.0.0.1", lst.port, "K7QD2MX9PT", mine=node.mine())
            said[node.name] = "paired"
        except ClusterRemoteError as e:
            said[node.name] = (e.status, e.message)
    joiners = [threading.Thread(target=join, args=(n,), daemon=True) for n in (b, c)]
    for j in joiners:
        j.start()
    for j in joiners:
        j.join(60)
    t.join(60)
    assert rc == [0]
    (won,) = [n for n, s in said.items() if s == "paired"]
    (lost,) = [s for s in said.values() if s != "paired"]
    assert lost[0] == Status.E_AUTH and "another Mac took the pairing code first" in lost[1]
    out = capsys.readouterr().out
    assert out.count("paired with") == 1 and f"paired with {won}" in out
    assert [p.name for p in a.home.peers()] == [won]


@pytest.mark.parametrize("case", ["kept", "claimed", "swept"])
def test_a_handed_code_gone_after_its_expiry_reads_by_why(make_node, monkeypatch,
                                                         tmp_path, capsys, case):
    """kept: another process lists the folder just after the code expired,
    and the document stays for the command to take back. claimed: a
    listener claims the code after the command's last look and the
    document is removed, as when its outcome fails to write; the command
    says the listener did not say. swept: a listing removed the document
    past the grace; the command says the code expired."""
    a = make_node("alpha")
    serve = a.listen()
    _, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    # How far behind every other process the command's clock runs; its
    # document has expired for them by 1 s, or past the grace.
    behind = pairing.PAIR_WINDOW_S + (pairing.PENDING_GRACE_S + 10 if case == "swept" else 1)
    late = [0.0 if case == "claimed" else -behind]
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(
        time=lambda: time.time() + late[0], monotonic=time.monotonic))
    looks, keys = [], []

    def pause(seconds):
        looks.append(1)
        if len(looks) == 1:                     # before the first look
            keys.append(handed.get_nowait())
            return
        (key,) = keys
        if case == "claimed":
            assert a.home.claim_pending(key) is None
            a.home.pending_file(key).unlink()
            late[0] = pairing.PAIR_WINDOW_S + 1
            return
        assert a.home.pending_keys() == []      # expired: no joiner may prove it
        assert _no_docs(a.home) == (case == "swept")
        late[0] = 0.0
    monkeypatch.setattr(cli, "_pause", pause)
    _as(monkeypatch, a)
    rc = cli.cmd_cluster(["pair", "--port", str(serve.port), "--config", _config(tmp_path)])
    line = capsys.readouterr().err.splitlines()[-1]
    if case == "claimed":
        assert rc == 1 and line == f"error: {cli.GONE}"
    else:
        assert rc == 1 and line == "error: the pairing code expired; run `gmlx cluster pair` again"
    assert len(looks) == 2 and _no_docs(a.home) and a.home.peers() == []


def test_a_claim_whose_listener_never_says_is_reported_at_its_deadline(make_node,
                                                                       monkeypatch,
                                                                       tmp_path, capsys):
    """A listener claims the code and is gone before it writes the
    outcome: once two handshake deadlines have passed since the claim, the
    command reports it at the next look, not at the code's expiry."""
    a = make_node("alpha")
    serve = a.listen()
    _, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    late = [0.0]
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(
        time=lambda: time.time() + late[0], monotonic=time.monotonic))
    looks = []

    def pause(seconds):
        assert not looks, "the command waited on past the claim's deadline"
        looks.append(1)
        assert a.home.claim_pending(handed.get_nowait()) is None
        late[0] = 2 * link.CONTROL_TIMEOUT_S + 1
    monkeypatch.setattr(cli, "_pause", pause)
    _as(monkeypatch, a)
    rc = cli.cmd_cluster(["pair", "--port", str(serve.port), "--config", _config(tmp_path)])
    assert rc == 1 and capsys.readouterr().err.splitlines()[-1] == f"error: {cli.UNSAID}"
    assert a.home.peers() == []


def test_a_waiting_pair_retries_the_port_without_looking_up_the_bridge_each_time(
        make_node, monkeypatch, tmp_path, capsys):
    a = make_node("alpha")
    serve = a.listen()
    starts, _ = _spy_waits(monkeypatch, ["K7QD2MX9PT"])
    lookups = []
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: lookups.append(1))

    def pause(seconds):
        if starts.qsize() > 3:                  # the first start and three retries
            raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_pause", pause)
    _as(monkeypatch, a)
    rc = cli.cmd_cluster(["pair", "--port", str(serve.port), "--config", _config(tmp_path)])
    assert rc == 130 and starts.qsize() == 4
    assert [ok for _, ok in list(starts.queue)] == [False] * 4
    assert len(lookups) == 1


def test_each_state_of_a_handed_pairing_reads_as_its_outcome(make_node, monkeypatch):
    """What the waiting command prints for each state of its document, and
    what it takes back as it stops."""
    a, b = make_node("alpha"), make_node("beta")
    home = a.home
    peer = home.add_peer(pairing.PeerRecord(node_id=b.home.node_id(), name="beta",
                                            key="00" * 32, host="127.0.0.1"))
    key = b"k" * 32
    doc = {"key": key.hex(), "expires": time.time() + 600, "name": None}
    took = {**doc, "claimed": time.time()}
    assert cli._outcome(home, None) == cli.GONE
    assert cli._outcome(home, doc) is None and cli._outcome(home, took) is None
    assert cli._outcome(home, {**took, "paired": peer.node_id}).name == "beta"
    assert cli._outcome(home, {**took, "paired": "f" * 32}) == (
        "the pairing with node ffffffff was stored and its record is gone since")
    assert cli._outcome(home, {**took, "error": "no\nroom"}) == "no\\nroom"
    stale = {**doc, "claimed": time.time() - 2 * link.CONTROL_TIMEOUT_S - 1}
    assert cli._outcome(home, stale) == cli.UNSAID
    # As it stops: an unclaimed code is taken back and nothing paired.
    home.write_pending(key, time.time() + 600)
    assert cli._take_back(home, key, doc) is None and home.read_pending(key) is None
    # A claimed one is waited for, two handshake deadlines on a clock that
    # jumps, and then left for its listener, which may still write; a second
    # Ctrl-C ends that wait.
    home.write_pending(key, time.time() + 600)
    assert home.claim_pending(key) is None
    ticks = iter(range(0, 1000, 4))
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(time=time.time,
                                                           monotonic=lambda: next(ticks)))
    monkeypatch.setattr(cli, "_pause", lambda seconds: None)
    assert cli._take_back(home, key, doc) == cli.UNSAID

    def ctrl_c(seconds):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_pause", ctrl_c)
    assert cli._take_back(home, key, doc) == cli.STILL_STORING
    assert home.settle_pending(key, {"paired": peer.node_id})
    assert cli._take_back(home, key, doc).name == "beta" and home.read_pending(key) is None


@pytest.mark.parametrize("outcome_lost", [False, True])
def test_a_store_that_fails_in_the_listener_holding_the_port_reaches_the_waiting_pair(
        make_node, monkeypatch, tmp_path, capsys, outcome_lost):
    """The listener writes why into the command's document. When the disk
    refuses that too, it removes the document, and the command says where
    the reason is."""
    a, b = make_node("alpha"), make_node("beta")
    serve = a.listen()
    starts, handed = _spy_waits(monkeypatch, ["K7QD2MX9PT"])

    def full(self, rec, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(pairing.ClusterHome, "add_peer", full)
    if outcome_lost:
        real = pairing._write_private

        def write(path, text):
            if '"error"' in text:
                raise OSError(errno.ENOSPC, "No space left on device")
            real(path, text)
        monkeypatch.setattr(pairing, "_write_private", write)
    _as(monkeypatch, a)
    t, rc = _waiting(tmp_path, "--port", str(serve.port))
    try:
        handed.get(timeout=30)
        with pytest.raises(ClusterRemoteError) as e:
            pair_with(TcpTransport(), "127.0.0.1", serve.port, "K7QD2MX9PT", mine=b.mine())
    finally:
        t.join(60)
    why = "alpha could not store the pairing: [Errno 28] No space left on device"
    assert e.value.status == Status.E_INTERNAL and e.value.message == why
    assert rc == [1]
    (line,) = capsys.readouterr().err.splitlines()
    assert line == ("error: the listener that took this pairing did not say how it ended; "
                    "its log says why, and `gmlx cluster status` shows whether it was "
                    "stored" if outcome_lost else f"error: {why}")
    assert a.home.peers() == [] and b.home.peers() == [] and _no_docs(a.home)


@pytest.mark.parametrize("link_local", [True, False])
def test_a_link_local_peer_that_never_answers_gets_the_local_network_hint(
        make_node, monkeypatch, tmp_path, capsys, link_local):
    """What macOS shows when it holds back local traffic: the connection
    opens and HELLO hears nothing back. Loopback stands in for the bridge
    address, with the address check patched."""
    a = make_node("alpha")
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(8)                         # takes connections, never reads
    port = silent.getsockname()[1]
    monkeypatch.setattr(link, "CONTROL_TIMEOUT_S", 1.0)
    monkeypatch.setattr(cli, "_link_local", lambda host: link_local)
    monkeypatch.setattr(localnet, "holder", lambda pid=None: localnet.Holder(app="iTerm2"))
    a.home.add_peer(pairing.PeerRecord(node_id="b" * 32, name="beta", key="00" * 32,
                                       host="127.0.0.1", port=port))
    _as(monkeypatch, a)
    try:
        assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--host", "127.0.0.1", "--port",
                                str(port), "--config", _config(tmp_path)]) == 1
        err = capsys.readouterr().err.splitlines()
        assert cli.cmd_cluster(["status", "--config", _config(tmp_path)]) == 0
        out = capsys.readouterr().out.splitlines()
    finally:
        silent.close()
    hint = [localnet.hint(localnet.Holder(app="iTerm2"))] if link_local else []
    assert err[0] == (f"error: pairing with 127.0.0.1:{port} failed: 127.0.0.1:{port}: "
                      "HELLO: no reply in 1 s")
    assert err[1:] == hint
    (row,) = [ln for ln in out if ln.lstrip().startswith("beta ")]
    assert row.endswith("down: beta: HELLO: no reply in 1 s")
    assert out[out.index(row) + 1:] == hint


def test_the_name_a_mac_is_paired_under_can_be_pinned(make_node, monkeypatch, tmp_path):
    """``--name`` on the waiting side is cleaned to a node name, as on the
    joining side, so a config can pin the Mac by it."""
    a, b = make_node("alpha"), make_node("beta")
    started = threading.Event()
    made = []

    class Spy(listener.Listener):
        def start(self, **kw):
            ok = super().start(**kw)
            made.append(self)
            started.set()
            return ok
    monkeypatch.setattr(listener, "Listener", Spy)
    monkeypatch.setattr(pairing, "new_code", lambda: "K7QD2MX9PT")
    _as(monkeypatch, a)
    rc = []
    t = threading.Thread(target=lambda: rc.append(cli.cmd_cluster(
        ["pair", "--port", "0", "--name", "Studio Mac", "--config", _config(tmp_path)])))
    t.start()
    try:
        assert started.wait(30)
        pair_with(TcpTransport(), "127.0.0.1", made[0].port, "K7QD2MX9PT", mine=b.mine())
    finally:
        t.join(60)
    assert rc == [0]
    (rec,) = a.home.peers()
    assert rec.name == "studio-mac" and rec.node_id == b.home.node_id()
    cfg = build_config({"cluster": {"name": "alpha"}, "models": {"m": {
        "path": "/abs/m.gguf", "cluster": {"nodes": ["alpha", rec.name]}}}})
    assert cfg.models["m"].cluster.nodes == ("alpha", "studio-mac")


@pytest.mark.parametrize("argv", [["--name", "!!!"], ["K7QD2MX9PT", "--host", "127.0.0.1",
                                                      "--name=---"]])
def test_a_name_with_nothing_to_keep_is_refused(make_node, monkeypatch, tmp_path, capsys,
                                                argv):
    _as(monkeypatch, make_node("alpha"))
    assert cli.cmd_cluster(["pair", *argv, "--config", _config(tmp_path)]) == 2
    assert "no letters or digits" in capsys.readouterr().err


# A rogue peer: whatever it sends, a command prints one line.

class _Rogue:
    """A loopback server that answers the frames of one connection with
    scripted replies, then hangs up."""

    def __init__(self, replies):
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.srv.settimeout(30)
        self.port = self.srv.getsockname()[1]
        self.replies = replies
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            s, _ = self.srv.accept()
        except OSError:
            return
        with s:
            s.settimeout(30)

            def take(n):
                buf = bytearray()
                while len(buf) < n:
                    k = s.recv(n - len(buf))
                    if not k:
                        raise ConnectionResetError
                    buf += k
                return buf
            try:
                for make in self.replies:
                    s.sendall(make(P.read_frame(take)))
            except (OSError, ClusterProtocolError):
                pass

    def close(self):
        self.t.join(60)
        self.srv.close()


def _raw_reply(req, meta: bytes) -> bytes:
    return P.HEADER.pack(P.MAGIC, P.PROTO, int(req.op | P.REPLY), int(P.Flag.HAS_META), 0,
                         req.seq, 0, 0, 0, len(meta), 0, 0) + meta


def _hello_reply(**over):
    meta = {"proto": P.PROTO, "node_id": "b" * 32, "name": "beta", "port": 1,
            "nonce": "0" * 64, **over}
    return lambda req: P.to_bytes(req.reply(meta=meta))


_ROGUE = {
    "not a gmlx node": [lambda req: b"HTTP/1.1 400 Bad Request\r\n" + b"\0" * 64],
    "json nested 30000 deep": [lambda req: _raw_reply(req, b"[" * 30000 + b"]" * 30000)],
    "a NaN": [lambda req: _raw_reply(req, b'{"proto": NaN}')],
    "a lone surrogate nonce": [_hello_reply(nonce="\ud800")],
    "a lone surrogate node id": [_hello_reply(node_id="\udfff")],
    "a non-ASCII mac": [_hello_reply(),
                        lambda req: P.to_bytes(req.reply(meta={"mac": "\u00e9" * 64}))],
    "a reply to another request": [lambda req: P.to_bytes(P.Frame(op=P.Op.STAT | P.REPLY,
                                                                  seq=req.seq))],
    # Control characters in a peer's text are printed as escapes.
    "an error with control characters": [lambda req: P.to_bytes(req.reply(
        status=Status.E_AUTH, meta={"error": "a\nb\x1b[31mred"}))],
    "a name with a newline and another protocol": [_hello_reply(name="x\ny",
                                                                proto=P.PROTO + 1)],
}


def _printable(text: str) -> bool:
    return all(ln.isprintable() for ln in text.split("\n"))


@pytest.mark.parametrize("name", list(_ROGUE))
def test_status_against_a_rogue_peer_prints_one_line(make_node, monkeypatch, tmp_path,
                                                     capsys, name):
    a = make_node("alpha")
    rogue = _Rogue(_ROGUE[name])
    a.home.add_peer(pairing.PeerRecord(node_id="b" * 32, name="beta", key="00" * 32,
                                       host="127.0.0.1", port=rogue.port))
    _as(monkeypatch, a)
    try:
        assert cli.cmd_cluster(["status", "--config", _config(tmp_path)]) == 0
    finally:
        rogue.close()
    out, err = capsys.readouterr()
    assert err == "" and _printable(out)
    (line,) = [ln for ln in out.splitlines() if ln.lstrip().startswith("beta ")]
    assert re.search(r"beta .* down: ", line)


@pytest.mark.parametrize("name", list(_ROGUE))
def test_pair_against_a_rogue_peer_prints_one_line(make_node, monkeypatch, tmp_path, capsys,
                                                   name):
    a = make_node("alpha")
    rogue = _Rogue(_ROGUE[name])
    _as(monkeypatch, a)
    try:
        assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--host", "127.0.0.1", "--port",
                                str(rogue.port), "--config", _config(tmp_path)]) == 1
    finally:
        rogue.close()
    out, err = capsys.readouterr()
    assert _printable(err)
    (line,) = err.splitlines()
    assert line.startswith(f"error: pairing with 127.0.0.1:{rogue.port} failed: ")
    assert a.home.peers() == []


_DIRTY = {"chip": "M\x1b[2J9", "gmlx": "1\n2"}


def _proving_rogue(key: bytes, stat: bool, ram: int | None = None) -> "_Rogue":
    """A peer that holds ``key`` and passes the handshake, and whose node
    fields and STAT carry control characters, and ``ram`` if given."""
    seen = {}

    def hello(req):
        seen.update(req.meta)
        return _hello_reply()(req)

    def auth(req):
        mac = pairing.proof(key, "server", seen["nonce"], "0" * 64, seen["node_id"], "b" * 32)
        node = {**identity.node_fields(identity.node_info("b" * 32, "beta")),
                "chip": _DIRTY["chip"], **({} if ram is None else {"ram": ram})}
        return P.to_bytes(req.reply(meta={"mac": mac, "node": node}, aux=1))

    replies = [hello, auth, lambda req: P.to_bytes(req.reply())]
    if stat:
        replies += [lambda req: P.to_bytes(req.reply()),
                    lambda req: P.to_bytes(req.reply(meta={"name": "beta",
                                                           "ram": ram or 8 << 30, **_DIRTY}))]
    return _Rogue(replies)


def test_status_prints_a_peer_s_stat_on_one_printable_line(make_node, monkeypatch,
                                                           tmp_path, capsys):
    a = make_node("alpha")
    rogue = _proving_rogue(bytes(32), stat=True)
    a.home.add_peer(pairing.PeerRecord(node_id="b" * 32, name="beta", key="00" * 32,
                                       host="127.0.0.1", port=rogue.port))
    _as(monkeypatch, a)
    try:
        assert cli.cmd_cluster(["status", "--config", _config(tmp_path)]) == 0
    finally:
        rogue.close()
    out, err = capsys.readouterr()
    assert err == "" and _printable(out)
    (line,) = [ln for ln in out.splitlines() if ln.lstrip().startswith("beta ")]
    assert re.search(r"beta .* up, .*M\\x1b\[2J9.*gmlx 1\\n2$", line)


def test_pair_prints_a_peer_s_node_fields_on_one_printable_line(make_node, monkeypatch,
                                                                tmp_path, capsys):
    a = make_node("alpha")
    code = "K7QD2MX9PT"
    rogue = _proving_rogue(pairing.pair_key(code, "b" * 32), stat=False)
    _as(monkeypatch, a)
    try:
        assert cli.cmd_cluster(["pair", code, "--host", "127.0.0.1", "--port",
                                str(rogue.port), "--config", _config(tmp_path)]) == 0
    finally:
        rogue.close()
    out, err = capsys.readouterr()
    assert err == "" and _printable(out)
    (line,) = out.splitlines()
    assert line.startswith("paired with beta (M\\x1b[2J9, ")
    assert [p.node_id for p in a.home.peers()] == ["b" * 32]


def test_status_and_pair_print_a_ram_past_any_mac_as_unknown(make_node, monkeypatch,
                                                              tmp_path, capsys):
    """A paired peer's RAM too large to be a Mac's prints as unknown RAM,
    never an OverflowError."""
    a = make_node("alpha")
    rogue = _proving_rogue(bytes(32), stat=True, ram=10**400)
    a.home.add_peer(pairing.PeerRecord(node_id="b" * 32, name="beta", key="00" * 32,
                                       host="127.0.0.1", port=rogue.port))
    _as(monkeypatch, a)
    try:
        assert cli.cmd_cluster(["status", "--config", _config(tmp_path)]) == 0
    finally:
        rogue.close()
    out, err = capsys.readouterr()
    (line,) = [ln for ln in out.splitlines() if ln.lstrip().startswith("beta ")]
    assert err == "" and "unknown RAM" in line
    a.home.remove_peer("beta")
    code = "K7QD2MX9PT"
    rogue = _proving_rogue(pairing.pair_key(code, "b" * 32), stat=False, ram=10**400)
    try:
        assert cli.cmd_cluster(["pair", code, "--host", "127.0.0.1", "--port",
                                str(rogue.port), "--config", _config(tmp_path)]) == 0
    finally:
        rogue.close()
    out, err = capsys.readouterr()
    assert err == "" and "unknown RAM" in out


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


def test_only_the_first_pairing_ends_with_the_restart_step(make_node, monkeypatch,
                                                            tmp_path):
    """A server started with no peer paired starts its cluster once
    restarted: the first pairing names the restart, a later one does not."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    after = []
    monkeypatch.setattr(cli, "_after_first_pairing", after.append)
    _as(monkeypatch, a)
    config = _config(tmp_path)
    for node in (b, c):
        lst = node.listen()
        lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", node.home.node_id()), 1e12)
        assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--host", "127.0.0.1", "--port",
                                str(lst.port), "--config", config]) == 0
    assert after == [os.path.abspath(config)]


_TERMINAL_LINE = ("if a gmlx serve runs in a terminal, stop it and start it again so it "
                  "starts its cluster\n")


def test_the_first_pairing_names_each_server_s_restart(monkeypatch, capsys, tmp_path,
                                                       _no_local_server):
    """Each managed server on this Mac whose cluster waits for a paired
    peer, or that does not say, is named with the command that starts its
    cluster: gmlx restart, or for a launchd server the launchctl kickstart
    alone (gmlx restart refuses it). A server whose cluster runs, or is off
    by its config or the environment, is not named. No server is
    signalled or reloaded. A terminal gmlx serve writes no runfile, so one
    line always covers it. The gmlx app is built again with the config's
    cluster.enabled."""
    import json

    from gmlx.serve import lifecycle

    built, signalled, asked = [], [], []
    keyed = tmp_path / "keyed.yaml"
    keyed.write_text(json.dumps({"server": {"api_key": "sk-test"}}))
    states = {8080: {"enabled": False, "reason": "no peer is paired"}, 8081: None,
              8082: {"enabled": True, "reason": None},
              8083: {"enabled": False, "reason": "cluster.enabled is false"},
              8084: {"enabled": False, "reason": "GMLX_CLUSTER=0"},
              8085: {"enabled": False,
                     "reason": "the pairing store could not be read: bad json"}}

    def cluster_of(host, port, api_key=None):
        asked.append((port, api_key))
        return None if states[port] is None else {"url": f"{host}:{port}", **states[port]}

    monkeypatch.setattr(cli, "_cluster_of", cluster_of)
    monkeypatch.setattr(lifecycle, "refresh_menubar_bundle", built.append)
    monkeypatch.setattr(lifecycle, "reload_config", signalled.append)
    monkeypatch.setattr(lifecycle, "reload_over_http", signalled.append)
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (
        [{"host": "127.0.0.1", "port": 8080, "pid": 41, "config_abspath": str(keyed)},
         {"host": "::", "port": 8081, "managed_by": "launchd",
          "label": "com.gmlx.serve.server.x"},
         *({"host": "127.0.0.1", "port": p, "pid": p} for p in (8082, 8083, 8084, 8085))], []))
    config = _config(tmp_path, enabled=True)
    _no_local_server["after"](config)
    out = capsys.readouterr().out
    assert built == [True] and signalled == []
    assert asked == [(8080, "sk-test"), (8081, None), (8082, None), (8083, None),
                     (8084, None), (8085, None)]
    assert out == ("restart the gmlx server at 127.0.0.1:8080 so it starts its cluster: "
                   "gmlx restart --port 8080\n"
                   "restart the gmlx server at [::]:8081 so it starts its cluster: "
                   f"launchctl kickstart -k gui/{os.getuid()}/com.gmlx.serve.server.x\n"
                   "restart the gmlx server at 127.0.0.1:8085 so it starts its cluster: "
                   "gmlx restart --port 8085\n"
                   + _TERMINAL_LINE)
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: ([], []))
    _no_local_server["after"](None)
    assert built == [True, None]
    assert capsys.readouterr().out == _TERMINAL_LINE


def test_a_failed_app_build_still_names_each_server_s_restart(monkeypatch, capsys,
                                                              _no_local_server):
    """The gmlx app build failing past what it catches does not hide the
    servers that need a restart."""
    from gmlx.serve import lifecycle

    def fail(cluster=None, out=None):
        raise ValueError("bad plist")

    monkeypatch.setattr(lifecycle, "refresh_menubar_bundle", fail)
    monkeypatch.setattr(cli, "_cluster_of", lambda host, port, api_key=None: None)
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (
        [{"host": "127.0.0.1", "port": 8080, "pid": 41}], []))
    _no_local_server["after"](None)
    assert capsys.readouterr().out == (
        "restart the gmlx server at 127.0.0.1:8080 so it starts its cluster: "
        "gmlx restart --port 8080\n" + _TERMINAL_LINE)


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", "::", "192.168.1.20"])
def test_the_named_restart_selects_the_server_s_runfile(host):
    """The gmlx restart the first pairing names resolves to the runfile of
    the server it names, whatever address the server is bound to."""
    import shlex

    from gmlx.serve import lifecycle

    words = shlex.split(cli._restart_command(host, 8081))
    assert words[:2] == ["gmlx", "restart"]
    flags = dict(zip(words[2::2], words[3::2]))
    want = lifecycle.auto_target(flags.get("--host"), int(flags["--port"]))
    assert lifecycle.run_path(*want) == lifecycle.run_path(host, 8081)


@pytest.mark.parametrize("server_on", [False, True])
def test_status_names_a_running_server_whose_cluster_is_off(nodes, monkeypatch, tmp_path,
                                                            capsys, _no_local_server,
                                                            server_on):
    """The store says a peer is paired; a server that started before the
    pairing says its cluster is off, and status shows that with the
    restart the pair command names for it, where it said only that the
    cluster is on."""
    from gmlx.serve import lifecycle

    a, b = nodes
    asked = []

    def get_json(url, **kw):
        asked.append(url)
        return {"enabled": server_on, "reason": None if server_on else "no peer is paired"}
    monkeypatch.setattr(cli, "_server_state", _no_local_server["state"])
    monkeypatch.setattr(lifecycle, "auto_target", lambda host, port: ("0.0.0.0", 8080))
    monkeypatch.setattr(lifecycle, "get_json", get_json)
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (
        [{"host": "0.0.0.0", "port": 8080, "pid": 41}], []))
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status"]) == 0
    out = capsys.readouterr().out
    assert asked == ["http://127.0.0.1:8080/v1/cluster"]
    line = ("The server at 127.0.0.1:8080 runs with its cluster off: no peer is paired; "
            "restart it to start its cluster: gmlx restart --host 0.0.0.0 --port 8080")
    assert (line in out.splitlines()) is not server_on


@pytest.mark.parametrize("run, how", [
    ({"host": "127.0.0.1", "port": 8080, "managed_by": "launchd", "label": "com.gmlx.x"},
     f"launchctl kickstart -k gui/{os.getuid()}/com.gmlx.x"),
    (None, None)])
@pytest.mark.parametrize("reason", ["no peer is paired",
                                    "the pairing store could not be read; the server log "
                                    "says why"])
def test_status_names_the_restart_the_pair_command_names(nodes, monkeypatch, capsys,
                                                         _no_local_server, run, how, reason):
    """A headless service is named with its launchctl kickstart and a
    server with no runfile is stopped and started again; a server whose
    pairing store did not read at its start needs the restart too."""
    from gmlx.serve import lifecycle

    a, b = nodes
    monkeypatch.setattr(cli, "_server_state", _no_local_server["state"])
    monkeypatch.setattr(lifecycle, "auto_target", lambda host, port: ("127.0.0.1", 8080))
    monkeypatch.setattr(lifecycle, "get_json", lambda url, **kw: {"enabled": False,
                                                                 "reason": reason})
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: ([run] if run else [], []))
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status"]) == 0
    tail = (f"restart it to start its cluster: {how}" if how
            else "stop it and start it again to start its cluster")
    assert (f"The server at 127.0.0.1:8080 runs with its cluster off: {reason}; "
            f"{tail}") in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("runs, how", [
    ([{"host": "0.0.0.0", "port": 8080, "pid": 41}], "gmlx restart --host 0.0.0.0 --port 8080"),
    ([{"host": "127.0.0.1", "port": "80x", "pid": 40},
      {"host": None, "port": 8080, "pid": 41}], "gmlx restart --port 8080"),
    ([{"host": "localhost", "port": 8080, "pid": 41}],
     "gmlx restart --host localhost --port 8080"),
    ([{"host": "0.0.0.0", "port": 8080, "pid": 40},
      {"host": "localhost", "port": 8080, "pid": 41, "managed_by": "launchd",
       "label": "x.gmlx"}],
     f"launchctl kickstart -k gui/{os.getuid()}/x.gmlx"),
    ([{"host": "::1", "port": 8080, "pid": 40, "managed_by": "launchd", "label": "x.gmlx"},
      {"host": "0.0.0.0", "port": 8080, "pid": 41}],
     "gmlx restart --host 0.0.0.0 --port 8080")])
def test_status_names_the_restart_of_the_runfile_that_answers(nodes, monkeypatch, capsys,
                                                              _no_local_server, runs, how):
    """A server bound to every address or to another loopback name, asked
    at 127.0.0.1, is named with its own --host or service, the loopback
    one first; a hand-edited runfile whose port is not a number is
    passed over, with no traceback. The JSON carries the same restart."""
    from gmlx.serve import lifecycle

    a, b = nodes
    monkeypatch.setattr(cli, "_server_state", _no_local_server["state"])
    monkeypatch.setattr(lifecycle, "auto_target", lambda host, port: ("127.0.0.1", 8080))
    monkeypatch.setattr(lifecycle, "get_json", lambda url, **kw: {
        "enabled": False, "reason": "no peer is paired"})
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (runs, []))
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status"]) == 0
    assert ("The server at 127.0.0.1:8080 runs with its cluster off: no peer is paired; "
            f"restart it to start its cluster: {how}") in capsys.readouterr().out.splitlines()
    assert cli.cmd_cluster(["status", "--json"]) == 0
    server = json.loads(capsys.readouterr().out)["server"]
    assert server == {"url": "127.0.0.1:8080", "enabled": False,
                      "reason": "no peer is paired", "restart": how}


@pytest.mark.parametrize("asked, runs, how", [
    ("::1", [{"host": "127.0.0.1", "port": 8080, "pid": 40, "managed_by": "launchd",
              "label": "x.gmlx"}, {"host": "0.0.0.0", "port": 8080, "pid": 41}],
     cli._STOP_START),
    ("::1", [{"host": "127.0.0.1", "port": 8080, "pid": 40},
             {"host": "localhost", "port": 8080, "pid": 41}],
     "gmlx restart --host localhost --port 8080"),
    ("127.0.0.1", [{"host": "::", "port": 8080, "pid": 40}], cli._STOP_START),
    ("0.0.0.0", [{"host": "::1", "port": 8080, "pid": 40},
                 {"host": "127.0.0.1", "port": 8080, "pid": 41}],
     "gmlx restart --port 8080")])
def test_the_named_restart_never_crosses_address_families(monkeypatch, asked, runs, how):
    """A server bound to one address family never answers a status asked
    in the other, so its runfile is never the one named: with the server
    at [::1]:8080 in a terminal, a service on 127.0.0.1:8080 is not the
    restart status names."""
    from gmlx.serve import lifecycle

    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (runs, []))
    assert cli._restart_for(asked, 8080) == how


@pytest.mark.parametrize("run_host, own, how", [
    ("0.0.0.0", True, "gmlx restart --host 0.0.0.0 --port 8080"),
    ("0.0.0.0", False, cli._STOP_START),
    ("127.0.0.1", True, cli._STOP_START),
    ("::", True, cli._STOP_START)])
def test_a_server_bound_to_every_address_is_named_at_a_lan_address_of_this_mac(
        monkeypatch, run_host, own, how):
    """gmlx cluster status --config FILE, whose server.host is
    192.168.1.5, with a server bound to 0.0.0.0 on that port names that
    server's restart when the address is this Mac's own; another Mac's
    address, a loopback bind or an IPv6 bind is never named."""
    from gmlx.serve import lifecycle

    monkeypatch.setattr(lifecycle, "classify_runs",
                        lambda: ([{"host": run_host, "port": 8080, "pid": 40}], []))
    monkeypatch.setattr(cli, "_own_address", lambda host: own and host == "192.168.1.5")
    assert cli._restart_for("192.168.1.5", 8080) == how


def test_own_address_binds_and_never_looks_up_a_name(monkeypatch):
    """An address is this Mac's when a socket binds to it, in its family;
    a name makes no socket and is not looked up."""
    import socket

    made: list = []

    class Sock:
        def __init__(self, family, kind):
            made.append(family)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def bind(self, addr):
            if addr[0] not in ("127.0.0.1", "fd00::5"):
                raise OSError("Can't assign requested address")

    monkeypatch.setattr(socket, "socket", Sock)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("looked up"))
    assert cli._own_address("127.0.0.1") and cli._own_address("fd00::5")
    assert not cli._own_address("192.0.2.1")
    assert made == [socket.AF_INET, socket.AF_INET6, socket.AF_INET]
    assert not cli._own_address("gmlx-peer.local") and len(made) == 3


@pytest.mark.parametrize("runs, how", [
    (["::", "127.0.0.1"], "gmlx restart --host :: --port 8080"),
    (["127.0.0.1"], cli._STOP_START),
    (["0.0.0.0"], cli._STOP_START),
    (["::1"], "gmlx restart --host ::1 --port 8080")])
def test_a_status_asked_at_every_ipv6_address_reads_and_names_the_ipv6_server(
        monkeypatch, runs, how):
    """A server bound to "::" answers IPv6 alone, so a status asked at
    "::" reads [::1], and names the restart of a server that answers
    there, never one bound to IPv4 alone on the same port."""
    from gmlx.serve import lifecycle

    urls: list = []
    monkeypatch.setattr(lifecycle, "get_json", lambda url, **kw: urls.append(url) or {
        "enabled": False, "reason": "no peer is paired"})
    assert cli._cluster_of("::", 8080)["url"] == "[::1]:8080"
    assert urls == ["http://[::1]:8080/v1/cluster"]
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (
        [{"host": h, "port": 8080, "pid": 40 + i} for i, h in enumerate(runs)], []))
    assert cli._restart_for("::", 8080) == how


@pytest.mark.parametrize("bad", [{"host": 127}, {"host": ["127.0.0.1"]}, {"port": "80x"},
                                 {"port": [8080]}])
def test_a_runfile_a_hand_edit_left_is_passed_over_with_no_traceback(
        monkeypatch, capsys, _no_local_server, bad):
    """status and the first pairing skip a runfile whose host or port does
    not read, and still name the servers whose runfiles do."""
    from gmlx.serve import lifecycle

    runs = [{"host": "127.0.0.1", "port": 8080, "pid": 40, **bad},
            {"host": "0.0.0.0", "port": 8080, "pid": 41}]
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: (runs, []))
    monkeypatch.setattr(lifecycle, "refresh_menubar_bundle", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_cluster_of", lambda host, port, api_key=None: None)
    assert cli._restart_for("127.0.0.1", 8080) == "gmlx restart --host 0.0.0.0 --port 8080"
    _no_local_server["after"](None)
    assert capsys.readouterr().out == (
        "restart the gmlx server at 0.0.0.0:8080 so it starts its cluster: "
        "gmlx restart --host 0.0.0.0 --port 8080\n" + _TERMINAL_LINE)


def test_status_reads_a_reply_nested_too_deep_as_no_server(nodes, monkeypatch, capsys,
                                                           _no_local_server):
    from gmlx.serve import lifecycle

    a, b = nodes
    monkeypatch.setattr(cli, "_server_state", _no_local_server["state"])
    monkeypatch.setattr(lifecycle, "auto_target", lambda host, port: ("127.0.0.1", 8080))
    monkeypatch.setattr(lifecycle, "get_json",
                        lambda url, **kw: json.loads("[" * 200000 + "]" * 200000))
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status"]) == 0
    out = capsys.readouterr().out
    assert "1 paired Mac:" in out and "The server at" not in out


@pytest.mark.parametrize("exc", [http.client.BadStatusLine("SSH-2.0"),
                                 http.client.IncompleteRead(b"x", 10)])
def test_status_reads_a_port_that_answers_with_something_not_http(nodes, monkeypatch, capsys,
                                                                  _no_local_server, exc):
    """Another program on the server's port answers with bytes that are
    not HTTP: status prints the peers and names no server, with no
    traceback."""
    from gmlx.serve import lifecycle

    a, b = nodes

    def get_json(url, **kw):
        raise exc
    monkeypatch.setattr(cli, "_server_state", _no_local_server["state"])
    monkeypatch.setattr(lifecycle, "auto_target", lambda host, port: ("127.0.0.1", 8080))
    monkeypatch.setattr(lifecycle, "get_json", get_json)
    _as(monkeypatch, a)
    assert cli.cmd_cluster(["status"]) == 0
    out = capsys.readouterr().out
    assert "1 paired Mac:" in out and "The server at" not in out


# H17: pair validates --port range (0..65535 without CODE, 1..65535 with CODE),
# rejects empty CODE instead of listening, and fails fast on non-EADDRINUSE
# bind refusal instead of writing a pending file and waiting.

def test_pair_validates_port_and_refuses_non_eaddrinuse_bind_failure(
        make_node, monkeypatch, tmp_path, capsys):
    a = make_node("alpha")
    _as(monkeypatch, a)
    cfg = _config(tmp_path)

    for bad_argv in (
        ["pair", "--port", "70000", "--config", cfg],
        ["pair", "--port", "-1", "--config", cfg],
        ["pair", "K7QD2MX9PT", "--port", "0", "--host", "127.0.0.1", "--config", cfg],
        ["pair", "", "--config", cfg],
    ):
        assert cli.cmd_cluster(bad_argv) == 2
        assert capsys.readouterr().err

    def fail_non_eaddrinuse(self, **kw):
        self.port_taken = False
        self.refusal = "cannot listen on port 1: Permission denied"
        return False

    monkeypatch.setattr(listener.Listener, "start", fail_non_eaddrinuse)
    rc = cli.cmd_cluster(["pair", "--port", "1", "--config", cfg])
    assert rc == 1
    assert "Permission denied" in capsys.readouterr().err
    assert not list((a.home.path / "pending").glob("*")) if (a.home.path / "pending").exists() else True


# H18: _model_arg runs merge_discovered and fill_families so discover:-only
# models work in gmlx cluster plan and push.

def test_model_arg_resolves_discovered_model_and_fills_family(
        make_node, monkeypatch, tmp_path, capsys):
    from test_loader_api import _mint_tiny_llama

    mdir = tmp_path / "models"
    mdir.mkdir()
    gguf_path = mdir / "tiny-q8.gguf"
    _mint_tiny_llama(str(gguf_path), q8_0=True, untied=True, layers=4)
    explicit_path = tmp_path / "explicit-q8.gguf"
    _mint_tiny_llama(str(explicit_path), q8_0=True, untied=True, layers=4)
    cfg_path = tmp_path / "gmlx.yaml"
    cfg_path.write_text(json.dumps({
        "discover": [{"dir": str(mdir)}],
        "models": {"explicit-llama": {"path": str(explicit_path)}},
        "cluster": {"name": "alpha"},
    }))
    a = make_node("alpha")
    _as(monkeypatch, a)
    path, rm = cli._model_arg("tiny-q8", str(cfg_path))
    assert path == str(gguf_path)
    assert rm is not None and rm.path == str(gguf_path)
    # Explicit model without family: gets its family filled by fill_families(cfg).
    path_named, rm_named = cli._model_arg("explicit-llama", str(cfg_path))
    assert path_named == str(explicit_path)
    assert rm_named is not None and rm_named.family == "llama"
    assert cli.cmd_cluster(["plan", "tiny-q8", "--config", str(cfg_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["model"] == "tiny-q8" and doc["path"] == str(gguf_path)



# M28: plan_doc checks kept_here (stream, kv_bits, speculative) under auto and always.

def test_plan_doc_respects_kept_here_settings(make_node, tmp_path):
    from gmlx.cluster.errors import ClusterRefusal
    from gmlx.config import ClusterCfg, build_config, resolve_model
    from test_loader_api import _mint_tiny_llama

    gguf_path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(gguf_path, q8_0=True, untied=True, layers=4)
    a = make_node("alpha")
    ccfg = ClusterCfg(name="alpha")
    for name, extra, want_why in (
        ("streamed", {"stream": "experts"}, "stream: experts"),
        ("kv", {"overrides": {"load": {"kv_bits": 8}}}, "kv_bits"),
        ("spec", {"speculative": True}, "speculative: true"),
    ):
        cfg = build_config({"models": {name: {"path": gguf_path, **extra}}})
        rm = resolve_model(name, cfg)
        doc = cli.plan_doc(name, gguf_path, rm, ccfg, a.home)
        assert doc["plan"]["kind"] == "local"
        assert any(f"{want_why} keeps it on one Mac" in r for r in doc["plan"]["reasons"])
        with pytest.raises(ClusterRefusal, match=want_why):
            cli.plan_doc(name, gguf_path, rm, ccfg, a.home, cuts=[2])


# M29: bench _server maps IPv6 wildcard "::" to "::1" instead of "127.0.0.1".

def test_bench_server_maps_ipv6_wildcard_to_ipv6_loopback():
    from types import SimpleNamespace

    args = SimpleNamespace(api_key=None, url=None, config="/tmp/cfg.yaml")
    cfg = SimpleNamespace(host="::", port=8080, api_key=None)
    root, key = cli._server(args, cfg)
    assert root == "http://[::1]:8080" and key is None
    cfg_v4 = SimpleNamespace(host="0.0.0.0", port=8080, api_key=None)
    assert cli._server(args, cfg_v4)[0] == "http://127.0.0.1:8080"


# M30: push handles ValueError/HeaderEnds on non-GGUF files cleanly, and
# subcommands handle OSError from ClusterHome without tracebacks.

def test_push_catches_non_gguf_value_error_and_subcommands_catch_home_oserror(
        make_node, monkeypatch, tmp_path, capsys):
    from split_macs import pair_both

    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    _as(monkeypatch, a)
    cfg = _config(tmp_path)

    bad_gguf = tmp_path / "not-a-gguf.gguf"
    bad_gguf.write_bytes(b"not a valid gguf header at all")
    rc = cli.cmd_cluster(["push", str(bad_gguf), "--to", "beta", "--config", cfg])
    assert rc == 1
    assert "error:" in capsys.readouterr().err

    monkeypatch.setattr(pairing.ClusterHome, "peers",
                        lambda self: (_ for _ in ()).throw(OSError("permission denied")))
    for argv in (
        ["status", "--offline", "--config", cfg],
        ["remove", "beta"],
        ["push", str(bad_gguf), "--to", "beta", "--config", cfg],
    ):
        assert cli.cmd_cluster(argv) == 1
        assert "permission denied" in capsys.readouterr().err


# L10 (plan_pins empty node name) and L15 (doctor distinguishes cluster.enabled
# false vs unset with no peer paired).

def test_plan_pins_rejects_empty_node_name_and_doctor_distinguishes_off_reason(
        tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gmlx.cluster import localnet
    from gmlx.config import ClusterCfg

    with pytest.raises(cli.PinError, match="is not a node name"):
        cli.plan_pins(["alpha", ""], None, None)

    home = pairing.ClusterHome(tmp_path / "cluster")
    # Unset enabled with another non-default cluster field and no peers paired:
    cfg_unset = SimpleNamespace(cluster=ClusterCfg(port=9999))
    res_unset = check_cluster(cfg_unset, home=home)
    assert res_unset is not None and "no peer is paired" in res_unset["detail"]
    assert "cluster.enabled" not in res_unset["detail"]

    # Explicit enabled=False:
    cfg_off = SimpleNamespace(cluster=ClusterCfg(enabled=False))
    res_off = check_cluster(cfg_off, home=home)
    assert res_off is not None and "off (cluster.enabled)" in res_off["detail"]

    # _ask_local_network treats empty string code ("") as join mode (checking
    # a.host) rather than falling back to ccfg.bind.
    prompted: list[bool] = []
    monkeypatch.setattr(localnet, "holder", lambda: SimpleNamespace(exempt=False))
    monkeypatch.setattr(localnet, "raise_prompt", lambda: prompted.append(True) or True)
    assert cli._ask_local_network(
        SimpleNamespace(code="", host="127.0.0.1"),
        ClusterCfg(bind="192.168.1.5"),
    ) is None
    assert prompted == []
    assert cli._ask_local_network(
        SimpleNamespace(code=None, host="127.0.0.1"),
        ClusterCfg(bind="192.168.1.5"),
    ) is not None
    assert prompted == [True]


# A bare GGUF path in plan_doc applies split_env (fp16 KV) and checks ambient
# KV_BITS in kept_here.

def test_plan_doc_on_bare_gguf_applies_split_env_and_checks_ambient_kv_bits(
        make_node, tmp_path, monkeypatch):
    from gmlx.cluster.errors import ClusterRefusal
    from gmlx.config import ClusterCfg
    from test_loader_api import _mint_tiny_llama

    gguf_path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(gguf_path, q8_0=True, untied=True, layers=4)
    a = make_node("alpha")
    ccfg = ClusterCfg(name="alpha")
    import gmlx.cluster as cluster_mod

    monkeypatch.setattr(cluster_mod, "_server_env", None)
    monkeypatch.setenv("KV_BITS", "4")
    doc = cli.plan_doc(gguf_path, gguf_path, None, ccfg, a.home)
    assert doc["plan"]["kind"] == "local"
    assert any("KV_BITS in the server's environment keeps it on one Mac" in r
               for r in doc["plan"]["reasons"])
    with pytest.raises(ClusterRefusal, match="KV_BITS"):
        cli.plan_doc(gguf_path, gguf_path, None, ccfg, a.home, cuts=[2])


def test_wait_disarms_during_handoff_refuses_none_withdraw_and_cleans_up_on_interrupt(
        make_node, monkeypatch, capsys):
    from types import SimpleNamespace

    from gmlx.cluster import listener as lst_mod
    from gmlx.config import ClusterCfg

    a = make_node("alpha")
    ccfg = ClusterCfg(name="alpha", port=8790, bind="loopback", discover=False)
    monkeypatch.setattr(cli, "_pause", lambda s: None)

    # (a) Handback when withdraw_pending returns None must keep lst disarmed
    # during bind, stop lst, and never re-arm or flip handed=False.
    built_listeners: list = []
    real_listener = lst_mod.Listener

    class _SpyListener(real_listener):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.arm_events: list[str] = []
            built_listeners.append(self)

        def expect_pairing(self, key, expires, name=None):
            self.arm_events.append("arm")
            return super().expect_pairing(key, expires, name=name)

        def disarm_pairing(self):
            self.arm_events.append("disarm")
            return super().disarm_pairing()

    monkeypatch.setattr(lst_mod, "Listener", _SpyListener)
    bind_calls = [0]

    def fake_bind(lst, home, expires, *, retry=False, before_accept=None):
        bind_calls[0] += 1
        if bind_calls[0] == 1:
            lst.port_taken = True
            return False
        # During handback bind, lst MUST still be disarmed and suppress pending_keys().
        assert lst._pair_key is None
        assert lst._pairing_keys() == []
        if before_accept is not None:
            before_accept()
        return True

    monkeypatch.setattr(cli, "_bind", fake_bind)
    monkeypatch.setattr(a.home, "withdraw_pending", lambda key: None)
    rc = cli._wait(SimpleNamespace(name=None, port=None), a.home, ccfg)
    assert rc == 1
    assert built_listeners[-1].arm_events == ["arm", "disarm"]
    assert cli.GONE in capsys.readouterr().err

    # (a2) Real Listener.start(..., before_accept=...) runs withdraw_pending +
    # expect_pairing BEFORE accept threads start, and closes sockets without
    # accepting if before_accept raises _HandbackRefused.
    a_hb = make_node("handback")
    real_lst = lst_mod.Listener(a_hb.home, name="handback", port=0, addresses=["127.0.0.1"])
    hb_key = pairing.pair_key(pairing.new_code(), a_hb.home.node_id())
    a_hb.home.write_pending(hb_key, time.time() + 60)
    real_lst.disarm_pairing()
    assert real_lst._pairing_keys() == []
    with pytest.raises(cli._HandbackRefused):
        real_lst.start(retry=True, before_accept=lambda: (_ for _ in ()).throw(
            cli._HandbackRefused({"claimed": True})))
    assert not real_lst.active and real_lst._sockets == [] and real_lst._threads == []

    armed_before_accept = [False]

    def arm_now():
        assert not real_lst.active and real_lst._threads == []
        d = a_hb.home.withdraw_pending(hb_key)
        assert d is not None and "claimed" not in d
        real_lst.expect_pairing(hb_key, time.time() + 60)
        armed_before_accept[0] = True

    try:
        assert real_lst.start(retry=True, before_accept=arm_now)
        assert armed_before_accept[0] and real_lst._pair_key == hb_key
        assert a_hb.home.read_pending(hb_key) is None
    finally:
        real_lst.stop()

    # (a3) KeyboardInterrupt inside _bind after _claim_handback withdraws pending
    # exits 130 cleanly without emitting GONE ("removed before it finished").
    a_int = make_node("handback-int")
    int_calls = [0]

    def interrupt_after_claim(lst, home, expires, *, retry=False, before_accept=None):
        int_calls[0] += 1
        if int_calls[0] == 1:
            lst.port_taken = True
            return False
        assert before_accept is not None
        before_accept()
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_bind", interrupt_after_claim)
    capsys.readouterr()
    rc_int = cli._wait(SimpleNamespace(name=None, port=None), a_int.home, ccfg)
    err_int = capsys.readouterr().err
    assert rc_int == 130
    assert cli.GONE not in err_int

    # (b) KeyboardInterrupt during _offer_handed (before the wait loop) withdraws
    # the pending document so no live pending code leaks on disk.
    a2 = make_node("beta")
    bind_calls[0] = 0
    monkeypatch.setattr(cli, "_bind", lambda lst, home, expires, *, retry=False,
                        before_accept=None: (
        setattr(lst, "port_taken", True) or False
    ))
    monkeypatch.setattr(cli, "_offer_handed", lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt))
    rc2 = cli._wait(SimpleNamespace(name=None, port=None), a2.home, ccfg)
    assert rc2 == 130
    assert not list((a2.home.path / "pending").glob("*")) if (a2.home.path / "pending").exists() else True

    # (c) lst.pair_error set while stopping is surfaced (exit 1, not 130).
    a3 = make_node("gamma")
    monkeypatch.setattr(cli, "_bind", lambda lst, home, expires, *, retry=False,
                        before_accept=None: True)
    monkeypatch.setattr(cli, "_offer", lambda *args, **kwargs: None)

    def interrupt_and_fail(self, timeout=None):
        self.pair_error = "peers.json write failed"
        raise KeyboardInterrupt

    monkeypatch.setattr(_SpyListener, "stop", lambda self, *args, **kwargs: None)
    real_init = _SpyListener.__init__

    def init_with_err(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self.paired = SimpleNamespace(
            wait=lambda timeout=None: interrupt_and_fail(self, timeout),
            is_set=lambda: False,
            clear=lambda: None,
        )

    monkeypatch.setattr(_SpyListener, "__init__", init_with_err)
    rc3 = cli._wait(SimpleNamespace(name=None, port=None), a3.home, ccfg)
    assert rc3 == 1
    assert "peers.json write failed" in capsys.readouterr().err


# _server and _server_state read api_key from the running server's runfile
# config, and _server does not double-bracket bracketed IPv6 hosts.

def test_bench_server_and_status_read_runfile_api_key_and_strip_ipv6_brackets(
        tmp_path, monkeypatch, _no_local_server):
    from types import SimpleNamespace

    from gmlx.serve import lifecycle

    # Bracketed IPv6 hosts must not be double-bracketed.
    for raw_host in ("[::1]", "[::]"):
        args = SimpleNamespace(api_key=None, url=None, config="/tmp/cfg.yaml")
        cfg = SimpleNamespace(host=raw_host, port=8080, api_key=None)
        root, _ = cli._server(args, cfg)
        assert root == "http://[::1]:8080"

    # Runfile config api_key is picked up by both _server and _server_state.
    cfg_file = tmp_path / "server.yaml"
    cfg_file.write_text("server:\n  api_key: runfile-secret\n")
    run = {"host": "127.0.0.1", "port": 8089, "config": str(cfg_file)}
    monkeypatch.delenv("GMLX_API_KEY", raising=False)
    monkeypatch.setattr(lifecycle, "auto_target", lambda h, p: ("127.0.0.1", 8089))
    monkeypatch.setattr(lifecycle, "classify_runs", lambda: ([run], []))
    monkeypatch.setattr(lifecycle, "run_config_path", lambda r: r.get("config"))

    root, key = cli._server(SimpleNamespace(api_key=None, url=None, config=None), None)
    assert root == "http://127.0.0.1:8089"
    assert key == "runfile-secret"

    seen_keys: list[str | None] = []
    monkeypatch.setattr(
        cli, "_cluster_of",
        lambda host, port, api_key=None: (
            seen_keys.append(api_key)
            or {"url": f"{host}:{port}", "enabled": True, "reason": "a peer is paired"}
        ),
    )
    st = _no_local_server["state"](None, None)
    assert st is not None and st["enabled"] is True
    assert seen_keys == ["runfile-secret"]


# cluster.bind / cluster.push_dir reject non-strings; doctor and serve cluster
# patch recognize all loopback bind forms; bench --out expands ~.

def test_config_rejects_non_string_bind_push_dir_loopback_binds_and_bench_out_tilde(
        tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from gmlx.cluster import bench as B
    from gmlx.config import ClusterCfg, ConfigError
    from gmlx.serve.patches import cluster as sc_patch

    with pytest.raises(ConfigError, match="cluster.bind"):
        build_config({"cluster": {"bind": 123}})
    with pytest.raises(ConfigError, match="cluster.push_dir"):
        build_config({"cluster": {"push_dir": 123}})

    # Loopback detection covers loopback, 127.0.0.1, ::1, [::1], localhost, lo0.
    home = pairing.ClusterHome(tmp_path / "cluster")
    home.add_peer(pairing.PeerRecord(
        node_id="b" * 32, name="beta", key="11" * 32, host="127.0.0.1", port=8790,
        paired_at=1.0,
    ))
    from gmlx.serve import procname

    prompted: list[bool] = []
    monkeypatch.setattr(sc_patch.sys, "platform", "darwin")
    monkeypatch.setattr(procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(procname, "cluster_keys_in_bundle", lambda: False)
    monkeypatch.setattr(localnet, "app_id", lambda pid=None: procname.BUNDLE_ID)
    monkeypatch.setattr(localnet, "holder", lambda: SimpleNamespace(exempt=False, app="Term"))
    monkeypatch.setattr(localnet, "raise_prompt", lambda: prompted.append(True) or True)
    # Non-loopback bind MUST trigger the missing-keys note so loopback returning
    # None below is genuinely exercising the loopback short-circuit.
    assert sc_patch._note_app_keys(SimpleNamespace(host="127.0.0.1", port=8080),
                                   ClusterCfg(bind="192.168.1.5")) is not None
    for b in ("loopback", "127.0.0.1", "::1", "[::1]", "localhost", "lo0"):
        assert discovery.is_loopback_bind(b) is True
        res = check_cluster(SimpleNamespace(cluster=ClusterCfg(bind=b)), home=home)
        assert res is not None and "Local Network" not in res["detail"]
        sc_patch._ask_local_network(ClusterCfg(bind=b))
        assert sc_patch._note_app_keys(SimpleNamespace(host="127.0.0.1", port=8080),
                                       ClusterCfg(bind=b)) is None
    assert prompted == []

    # bench --out expands ~ via os.path.expanduser.
    monkeypatch.setenv("HOME", str(tmp_path))
    doc = {
        "meta": {"node_id": "f" * 32, "node": "alpha", "profile": None,
                 "skipped": [], "best": {}, "restore": "done", "links": {}},
        "models": [{"identity": "ab" * 32, "file": "tiny.gguf", "model_type": "llama",
                    "n_layers": 4}],
        "results": {}, "config": {},
    }
    monkeypatch.setattr(B, "bench", lambda *a, **k: doc)
    rc = cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--out", "~/out-bench.json",
                          "--config", _config(tmp_path)])
    assert rc == 0
    assert (tmp_path / "out-bench.json").exists()


def test_offer_handed_checks_running_server_bound_addresses(monkeypatch, capsys):
    """Pending pairing handoff advertises only addresses the running server is
    actually listening on, and warns instead of advertising a dead bridge IP."""
    from types import SimpleNamespace

    from gmlx.config import ClusterCfg
    from gmlx.serve import lifecycle

    offered: list[tuple] = []
    monkeypatch.setattr(
        cli, "_offer",
        lambda home, ccfg, name, port, addrs, bridge=True: (
            offered.append((name, port, list(addrs), bridge)) or "adv"
        ),
    )
    lst = SimpleNamespace(looked_up=lambda: [("169.254.10.20", "bridge0")])
    ccfg = ClusterCfg()

    # _running_listener_addresses reads GET /v1/cluster from a live local run.
    with monkeypatch.context() as mp:
        mp.setattr(lifecycle, "classify_runs", lambda: ([{"host": "127.0.0.1", "port": 8080}], []))
        mp.setattr(lifecycle, "get_json", lambda url, **kw: {
            "listening": True, "port": 8790, "addresses": ["169.254.10.20"],
        })
        assert cli._running_listener_addresses(8790) == ["169.254.10.20"]
        assert cli._running_listener_addresses(8791) is None

    # Running server bound only to loopback: refuse to advertise dead bridge IP.
    monkeypatch.setattr(cli, "_running_listener_addresses", lambda port: ["127.0.0.1"])
    assert cli._offer_handed(lst, None, ccfg, "alpha", 8790) is None
    assert offered == []
    err = capsys.readouterr().err
    assert "169.254.10.20" in err and "Restart `gmlx serve`" in err

    # Running server bound to the bridge IP: advertise its bound addresses.
    monkeypatch.setattr(cli, "_running_listener_addresses", lambda port: ["169.254.10.20"])
    assert cli._offer_handed(lst, None, ccfg, "alpha", 8790) == "adv"
    assert offered == [(cli.pairing_instance("alpha"), 8790, ["169.254.10.20"], "bridge0")]


def test_cli_url_no_config_key_leak_bench_save_merges_and_plan_respects_never(
        tmp_path, monkeypatch):
    """--url must not send local cfg.api_key; bench --save-profile merges
    nodes/links into existing multi-Mac profiles; plan --nodes/--cuts refuses
    cluster: never models."""
    from types import SimpleNamespace

    from gmlx.cluster import bench as B
    from gmlx.cluster import profile as profiles
    from gmlx.cluster.errors import ClusterRefusal
    from gmlx.config import ClusterCfg, ModelClusterCfg

    # 1. --url does not fall back to local cfg.api_key.
    monkeypatch.delenv("GMLX_API_KEY", raising=False)
    cfg = SimpleNamespace(api_key="local-secret-token")
    root, key = cli._server(SimpleNamespace(api_key=None, url="http://other.example:8080/v1",
                                            config=None), cfg)
    assert root == "http://other.example:8080" and key is None
    root2, key2 = cli._server(SimpleNamespace(api_key="explicit-key",
                                              url="http://other.example:8080", config=None), cfg)
    assert root2 == "http://other.example:8080" and key2 == "explicit-key"

    # 2. --save-profile merges into existing profile preserving untouched peer
    # gamma (even when gamma is pinged in meta["links"] with samples == 0),
    # preserving untouched phases on matching node_id, and dropping re-paired
    # untouched peer delta whose node_id changed.
    assert "save_bench" in profiles.__all__
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    home = pairing.ClusterHome()
    ident = "ef" * 32
    existing = {
        "file": "tiny.gguf", "model_type": "llama", "n_layers": 4,
        "updated": 1.0, "source": "bench", "best": {},
        "nodes": {
            "studio": profiles.node_entry(node_id=home.node_id(), decode_layer_s=2e-3,
                                          decode_samples=3, prefill_layer_s=1e-3,
                                          prefill_fixed_s=5e-4, prefill_samples=6),
            "gamma": profiles.node_entry(node_id="c" * 32, decode_layer_s=5e-3,
                                         decode_samples=4),
            "delta": profiles.node_entry(node_id="d" * 32, decode_layer_s=7e-3,
                                         decode_samples=5),
        },
        "links": {
            "gamma": {"tcp": {"rtt_s": 4e-4, "bytes_per_s": 3e9, "samples": 4,
                              "rate_samples": 4}},
            "delta": {"tcp": {"rtt_s": 6e-4, "bytes_per_s": 2e9, "samples": 5}},
        },
    }
    profiles.save(home, ident, existing)
    bench_doc = {
        "meta": {"node_id": home.node_id(), "node": "studio", "profile": None,
                 "skipped": [], "best": {}, "restore": "done",
                 "links": {
                     "beta": {"up": True, "node_id": "b" * 32, "chip": "Apple M2",
                              "transport": "tcp", "rtt_s": {"median": 3e-4}},
                     "gamma": {"up": True, "node_id": "c" * 32, "chip": "Apple M3",
                               "transport": "tcp", "rtt_s": {"median": 9e-4}},
                     "delta": {"up": True, "node_id": "e" * 32, "chip": "Apple M4",
                               "transport": "tcp", "rtt_s": {"median": 2e-4}},
                 }},
        "models": [{"identity": ident, "file": "tiny.gguf", "model_type": "llama",
                    "n_layers": 4}],
        "results": {
            "2": {
                "nodes": ["studio", "beta"], "cuts": [2], "prompt_tokens": 512,
                "requests": [{"prompt_tokens": 512, "completion_tokens": 8}],
                "failed": 0, "since": 1,
                "ttft_s": B.spread([0.1]), "prefill_tok_s": B.spread([5120.0]),
                "decode_tok_s": B.spread([40.0]), "completion_tokens": B.spread([8]),
                "hops": [],
                "measured": {
                    "nodes": {
                        "studio": {"decode_layer_s": 1.5e-3, "decode_samples": 8},
                        "beta": {"decode_layer_s": 2.5e-3, "decode_samples": 8},
                    },
                    "links": {"beta": {"tcp": {"rtt_s": 2e-4, "bytes_per_s": 4e9, "samples": 8}}},
                },
            },
        },
        "config": {},
    }
    monkeypatch.setattr(B, "bench", lambda *a, **k: bench_doc)
    rc = cli.cmd_cluster(["bench", "tiny", "--url", "http://x", "--save-profile",
                          "--config", _config(tmp_path)])
    assert rc == 0
    saved = profiles.load(home, ident)
    assert set(saved["nodes"]) == {"studio", "beta", "gamma"}
    assert "delta" not in saved["nodes"]
    assert saved["nodes"]["studio"]["decode_layer_s"] == pytest.approx(1.5e-3)
    assert saved["nodes"]["studio"]["prefill_layer_s"] == pytest.approx(1e-3)
    assert saved["nodes"]["studio"]["prefill_fixed_s"] == pytest.approx(5e-4)
    assert saved["nodes"]["studio"]["prefill_samples"] == 6
    assert saved["nodes"]["gamma"]["decode_layer_s"] == pytest.approx(5e-3)
    assert saved["links"]["gamma"]["tcp"]["rtt_s"] == pytest.approx(4e-4)
    assert saved["links"]["gamma"]["tcp"]["bytes_per_s"] == pytest.approx(3e9)
    assert saved["links"]["gamma"]["tcp"]["samples"] == 4
    assert saved["links"]["gamma"]["tcp"]["rate_samples"] == 4
    assert saved["links"]["delta"]["tcp"]["bytes_per_s"] is None
    assert saved["links"]["delta"]["tcp"]["samples"] == 0
    assert saved["nodes"]["beta"]["decode_layer_s"] == pytest.approx(2.5e-3)

    # 3. plan_doc refuses --nodes/--cuts override on cluster: never models.
    rm_never = SimpleNamespace(cluster=ModelClusterCfg(split="never"), rope_scaling=None)
    with pytest.raises(ClusterRefusal, match="cluster: never"):
        cli.plan_doc("kept", str(tmp_path / "k.gguf"), rm_never, ClusterCfg(), home,
                     cuts="2")
    with pytest.raises(ClusterRefusal, match="cluster: never"):
        cli.plan_doc("kept", str(tmp_path / "k.gguf"), None, ClusterCfg(split="never"),
                     home, cuts="2")


def test_offer_handed_treats_ipv6_loopback_as_loopback_and_tailors_warning(
        monkeypatch, capsys):
    """_offer_handed treats ::1 as loopback (not a non-loopback address) and
    tailors its restart warning to ccfg.bind."""
    from types import SimpleNamespace

    from gmlx.config import ClusterCfg

    lst = SimpleNamespace(looked_up=lambda: [("10.0.0.5", None), ("::1", None)])
    monkeypatch.setattr(cli, "_running_listener_addresses", lambda _p: ["::1"])
    got = cli._offer_handed(lst, None, ClusterCfg(bind="en0"), "alpha", 8790)
    assert got is None
    err = capsys.readouterr().err
    assert "configured cluster interface (en0)" in err
    assert "Thunderbolt Bridge" not in err

    # Experimental label appears in status/pair help.
    assert "(experimental)" in cli._ACTION_DESC["status"]
    assert "(experimental)" in cli._ACTION_DESC["pair"]
