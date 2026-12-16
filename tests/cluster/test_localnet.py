"""The macOS Local Network permission: `gmlx cluster pair` makes macOS ask
for it while the user pairs and stays up long enough for the prompt, the
hints and `gmlx doctor` name the app that holds it, and the menu bar
app's Info.plist says why gmlx needs it. No test raises the real prompt:
the sockets and the process table are stand-ins."""
from __future__ import annotations

import ipaddress
import plistlib
import socket
import sys

import pytest

from gmlx.cluster import cli, discovery, localnet
from gmlx.cluster.localnet import Holder
from gmlx.commands.doctor import check_cluster
from gmlx.config import build_config
from test_cluster_cli import _as, _config

# The real prompt, before this directory's conftest stubs it out.
RAISE_PROMPT = localnet.raise_prompt

IFCONFIG = """\
lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384
\tinet 127.0.0.1 netmask 0xff000000
\tinet6 ::1 prefixlen 128
\tinet6 fe80::1%lo0 prefixlen 64 scopeid 0x1
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet6 fe80::1c2d:3e4f:5a6b:7c8d%en0 prefixlen 64 secured scopeid 0xb
\tinet 192.168.1.20 netmask 0xffffff00 broadcast 192.168.1.255
en5: flags=8822<BROADCAST,SMART,SIMPLEX,MULTICAST> mtu 1500
\tinet6 fe80::aa%en5 prefixlen 64 scopeid 0xc
awdl0: flags=8843<UP,BROADCAST,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 10.0.0.1 netmask 0xff000000
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet6 fe80::4f2:11ff:fe22:3344%bridge0 prefixlen 64 scopeid 0x10
\tinet 169.254.7.8 netmask 0xffff0000 broadcast 169.254.255.255
utun0: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1380
\tinet6 fe80::9%utun0 prefixlen 64 scopeid 0x12
"""
SCOPES = {"en0": 11, "bridge0": 16}


def test_the_prompt_is_raised_on_each_interface_that_can_broadcast():
    assert localnet.broadcast_links(IFCONFIG) == ["en0", "bridge0"]


def test_raising_the_prompt_connects_a_udp_socket_and_sends_nothing(monkeypatch):
    """A connect to a random link-local address on each such interface is
    what makes macOS ask (Apple TN3179); nothing is sent."""
    made = []

    class Sock:
        def __init__(self, family, kind):
            assert (family, kind) == (socket.AF_INET6, socket.SOCK_DGRAM)
            self.calls = []
            made.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.calls.append("close")

        def connect(self, addr):
            self.calls.append(addr)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(localnet.subprocess, "run",
                        lambda *a, **k: type("Done", (), {"stdout": IFCONFIG})())
    monkeypatch.setattr(localnet.socket, "if_nametoindex", SCOPES.__getitem__)
    monkeypatch.setattr(localnet.socket, "socket", Sock)
    assert RAISE_PROMPT() is True
    assert len(made) == 4 and all(len(s.calls) == 2 and s.calls[1] == "close" for s in made)
    targets = [s.calls[0] for s in made]
    assert [t[3] for t in targets] == [11, 11, 16, 16]
    for host, port, _flow, _scope in targets:
        addr = ipaddress.IPv6Address(host)
        assert addr.is_link_local and port == localnet.DISCARD_PORT
    assert len({t[0] for t in targets}) == 4


def test_no_interface_that_can_broadcast_raises_no_prompt(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    lo = IFCONFIG.split("en0:")[0]
    monkeypatch.setattr(localnet.subprocess, "run",
                        lambda *a, **k: type("Done", (), {"stdout": lo})())
    assert RAISE_PROMPT() is False


# Who holds the permission.

def _app(root, name, ident, *, inner=None):
    """An app bundle under ``root`` and the path of its executable, or of
    the helper app ``inner`` nested in it."""
    bundle = root / f"{name}.app"
    (bundle / "Contents" / "MacOS").mkdir(parents=True)
    with open(bundle / "Contents" / "Info.plist", "wb") as f:
        plistlib.dump({"CFBundleName": name, "CFBundleIdentifier": ident}, f)
    if inner is None:
        return str(bundle / "Contents" / "MacOS" / name)
    return str(bundle / "Contents" / "Frameworks" / f"{inner}.app" / "Contents" / "MacOS"
               / inner)


@pytest.fixture
def on_mac(monkeypatch):
    """A process not run as root, whose parents are ``chain``, and which
    macOS holds ``responsible`` for."""
    seen = {"chain": [], "responsible": None}
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(localnet.os, "geteuid", lambda: 501)
    monkeypatch.setattr(localnet, "_ancestry", lambda pid: list(seen["chain"]))
    monkeypatch.setattr(localnet, "_responsible", lambda pid: 77 if seen["responsible"] else None)
    monkeypatch.setattr(localnet, "_path", lambda pid: seen["responsible"])
    return seen


def test_the_app_that_runs_the_command_holds_the_permission(tmp_path, on_mac):
    iterm = _app(tmp_path, "iTerm2", "com.googlecode.iterm2")
    on_mac["chain"] = ["/usr/bin/python3", "/bin/zsh", iterm]
    on_mac["responsible"] = iterm
    assert localnet.holder() == Holder(app="iTerm2")


def test_without_the_responsible_process_the_outermost_app_holds_it(tmp_path, on_mac):
    helper = _app(tmp_path, "Visual Studio Code", "com.microsoft.VSCode", inner="Code Helper")
    on_mac["chain"] = ["/usr/bin/python3", "/bin/zsh", helper]
    assert localnet.holder() == Holder(app="Visual Studio Code")


@pytest.mark.parametrize("case,want", [
    ("terminal", Holder(app="Terminal", exempt="runs in Terminal")),
    ("ssh", Holder(exempt="runs over SSH")),
    ("root", Holder(exempt="runs as root")),
])
def test_a_command_that_needs_no_permission_says_why(tmp_path, monkeypatch, on_mac, case,
                                                     want):
    terminal = _app(tmp_path, "Terminal", localnet.TERMINAL_ID)
    on_mac["chain"] = ["/usr/bin/python3", "/bin/zsh", terminal]
    on_mac["responsible"] = terminal
    if case == "ssh":
        on_mac["chain"] = ["/usr/bin/python3", "/bin/zsh", "/usr/sbin/sshd-session",
                           "/usr/sbin/sshd"]
    if case == "root":
        monkeypatch.setattr(localnet.os, "geteuid", lambda: 0)
    assert localnet.holder() == want


def test_the_app_id_names_the_bundle_that_holds_the_permission(tmp_path, monkeypatch,
                                                                on_mac):
    """A server the gmlx app started is held by the app's bundle id; one in
    Terminal or over SSH names that or nothing."""
    app = _app(tmp_path, "gmlx", "org.gmlx.commands.menubar")
    on_mac["chain"] = [app]
    on_mac["responsible"] = app
    assert localnet.app_id() == "org.gmlx.commands.menubar"
    on_mac["responsible"] = None
    assert localnet.app_id() == "org.gmlx.commands.menubar"
    terminal = _app(tmp_path, "Terminal", localnet.TERMINAL_ID)
    on_mac["chain"] = ["/usr/bin/python3", "/bin/zsh", terminal]
    on_mac["responsible"] = terminal
    assert localnet.app_id() == localnet.TERMINAL_ID
    on_mac["chain"] = ["/usr/bin/python3", "/usr/sbin/sshd"]
    assert localnet.app_id() is None
    monkeypatch.setattr(localnet, "_ancestry", lambda pid: 1 / 0)
    assert localnet.app_id() is None


@pytest.mark.parametrize("plist", [b"<?xml version='1.0'?><plist><dict><key>CFBundleName",
                                   b"bplist00\xff\xff", b"\x00\x01"],
                         ids=["truncated-xml", "bad-binary", "garbage"])
def test_a_damaged_info_plist_names_the_app_after_its_folder(tmp_path, on_mac, plist):
    """A malformed Info.plist raises the XML parser's own errors; the app
    is then named after its bundle, and neither the holder nor the
    doctor raises."""
    exe = _app(tmp_path, "Broken", "org.example.broken")
    with open(tmp_path / "Broken.app" / "Contents" / "Info.plist", "wb") as f:
        f.write(plist)
    assert localnet.app_of(exe) == ("Broken", None)
    on_mac["chain"] = ["/usr/bin/python3", exe]
    on_mac["responsible"] = exe
    assert localnet.holder() == Holder(app="Broken")


def test_the_holder_and_the_doctor_never_raise(tmp_path, monkeypatch, on_mac):
    from gmlx.cluster import pairing

    def fail(pid):
        raise RuntimeError("the call failed")

    monkeypatch.setattr(localnet, "_ancestry", fail)
    assert localnet.holder() == Holder()
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: "bridge0")
    monkeypatch.setattr(discovery, "interface_addrs", fail)
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="00"))
    c = check_cluster(build_config({}), home)
    assert (c["status"], c["detail"]) == ("WARN",
                                          "the cluster could not be checked: the call failed")


def test_the_hint_names_the_app_and_where_to_turn_it_on():
    assert localnet.hint(Holder(app="iTerm2")) == (
        "hint: macOS Local Network permission may be off for iTerm2 on this Mac or for the "
        "app that runs gmlx on the other Mac; allow it when macOS asks, or turn it on in "
        "System Settings, Privacy and Security, Local Network")
    assert localnet.hint(Holder(exempt="runs over SSH")) == (
        "hint: macOS Local Network permission may be off for the app that runs gmlx on the "
        "other Mac (System Settings, Privacy and Security, Local Network); this command "
        "runs over SSH and needs none")


def test_the_menu_bar_app_says_why_it_needs_the_local_network():
    from gmlx.serve import procname

    info = plistlib.loads(procname._info_plist(True).encode())
    assert "Macs you pair" in info["NSLocalNetworkUsageDescription"]
    assert info["NSBonjourServices"] == [discovery.SERVICE]


# gmlx cluster pair.

@pytest.fixture
def pairing_cli(make_node, monkeypatch, tmp_path):
    """The pair command as alpha, holding the permission as iTerm2; each
    raised prompt and each pause is recorded, and the pairing itself
    ends with ``rc``."""
    seen = {"prompts": 0, "pauses": [], "rc": 1}

    def raise_prompt():
        seen["prompts"] += 1
        return True
    _as(monkeypatch, make_node("alpha"))
    monkeypatch.setattr(localnet, "raise_prompt", raise_prompt)
    monkeypatch.setattr(localnet, "holder", lambda pid=None: Holder(app="iTerm2"))
    monkeypatch.setattr(cli, "_pause", seen["pauses"].append)
    monkeypatch.setattr(cli, "_join", lambda a, home, ccfg: seen["rc"])
    monkeypatch.setattr(cli, "_wait", lambda a, home, ccfg: seen["rc"])
    seen["config"] = _config(tmp_path)
    return seen


@pytest.mark.parametrize("argv", [[], ["K7QD2MX9PT", "--host", "169.254.7.9"]],
                         ids=["waiting", "joining"])
def test_pairing_raises_the_prompt_and_a_failed_one_stays_up_for_it(pairing_cli, argv):
    s = pairing_cli
    assert cli.cmd_cluster(["pair", *argv, "--config", s["config"]]) == 1
    assert s["prompts"] == 1
    (left,) = s["pauses"]
    assert 0 < left <= localnet.PROMPT_STAY_S
    s["rc"] = 0
    assert cli.cmd_cluster(["pair", *argv, "--config", s["config"]]) == 0
    assert s["prompts"] == 2 and len(s["pauses"]) == 1


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost", "localhost.",
                                  "::ffff:127.0.0.1"])
def test_pairing_over_loopback_raises_no_prompt(pairing_cli, host):
    s = pairing_cli
    assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--host", host, "--config",
                            s["config"]]) == 1
    assert s["prompts"] == 0 and s["pauses"] == []


def test_a_command_that_needs_no_permission_raises_no_prompt(pairing_cli, monkeypatch):
    s = pairing_cli
    monkeypatch.setattr(localnet, "holder", lambda pid=None: Holder(exempt="runs over SSH"))
    assert cli.cmd_cluster(["pair", "--config", s["config"]]) == 1
    assert s["prompts"] == 0 and s["pauses"] == []


def test_no_mac_found_to_pair_with_names_the_permission(make_node, monkeypatch, tmp_path,
                                                         capsys):
    _as(monkeypatch, make_node("alpha"))
    monkeypatch.setattr(localnet, "holder", lambda pid=None: Holder(app="iTerm2"))
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: "bridge0")
    monkeypatch.setattr(discovery, "browse", lambda bridge, seconds: [])
    assert cli.cmd_cluster(["pair", "K7QD2MX9PT", "--config", _config(tmp_path)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0].startswith("error: no Mac waiting to pair was found")
    assert err[1:] == [localnet.hint(Holder(app="iTerm2"))]


# gmlx doctor.

@pytest.mark.parametrize("held,shell", [
    (Holder(app="iTerm2"), "one started from this shell holds it as iTerm2"),
    (Holder(exempt="runs over SSH"), "one started from this shell needs none: it runs over SSH"),
])
def test_doctor_names_the_app_that_holds_the_permission(tmp_path, monkeypatch, held, shell):
    from gmlx.cluster import pairing

    monkeypatch.setattr(localnet, "holder", lambda pid=None: held)
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: "bridge0")
    monkeypatch.setattr(discovery, "interface_addrs", lambda dev: discovery.InterfaceAddrs(
        True, ("169.254.1.2",), ()))
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="00"))
    c = check_cluster(build_config({}), home)
    assert c["status"] == "PASS"
    assert c["detail"].endswith(
        "; Local Network permission: the server of `gmlx service` holds it as gmlx; "
        f"{shell} (System Settings, Privacy and Security, Local Network)")
    loopback = check_cluster(build_config({"cluster": {"bind": "loopback"}}), home)
    assert "Local Network" not in loopback["detail"]


@pytest.mark.parametrize("bind, exempt, raised", [
    ("thunderbolt", None, True), ("en0", None, True), ("loopback", None, False),
    ("thunderbolt", "runs as root", False)])
def test_a_server_raises_the_prompt_as_its_cluster_starts(monkeypatch, bind, exempt, raised):
    """The server of `gmlx service` runs under an app of its own, for which
    a pairing typed into a terminal raises nothing: its cluster's start
    raises the prompt for it."""
    from gmlx.config import ClusterCfg
    from gmlx.serve.patches import cluster as sc

    calls = []
    monkeypatch.setattr(localnet, "holder", lambda: Holder(app="gmlx", exempt=exempt))
    monkeypatch.setattr(localnet, "raise_prompt", lambda: calls.append(1) or True)
    sc._ask_local_network(ClusterCfg(bind=bind))
    assert calls == ([1] if raised else [])


@pytest.mark.parametrize("host, timed_out, said", [
    ("fe80::1%bridge0", True, True), ("169.254.3.4", True, True),
    ("127.0.0.1", True, False), ("fe80::1%bridge0", False, False)])
def test_a_server_names_the_permission_when_a_link_local_mac_never_answers(
        monkeypatch, host, timed_out, said):
    from types import SimpleNamespace

    from gmlx.cluster.errors import ClusterLinkError, ClusterNoAnswer
    from gmlx.cluster.prepare import _unanswered_hint

    monkeypatch.setattr(localnet, "holder", lambda: Holder(app="gmlx"))
    err = ClusterNoAnswer("no reply", peer="beta") if timed_out else \
        ClusterLinkError("refused", peer="beta")
    got = _unanswered_hint(err, SimpleNamespace(host=host))
    assert got == ("; macOS Local Network permission may be off for gmlx on this Mac or "
                   "for the app that runs gmlx on the other Mac (System Settings, Privacy "
                   "and Security, Local Network)" if said else "")
