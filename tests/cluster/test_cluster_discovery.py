"""dns-sd, networksetup and ifconfig output parsing, on canned text, and
the advert's life, with a stand-in for dns-sd. No test runs dns-sd or
advertises."""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from gmlx.cluster import discovery

BROWSE = textwrap.dedent("""\
    Browsing for _gmlx._tcp.local
    DATE: ---Sat 28 Nov 2026---
    13:25:33.451  ...STARTING...
    Timestamp     A/R    Flags  if Domain               Service Type         Instance Name
    13:25:33.453  Add        3  15 local.               _gmlx._tcp.          studio
    13:25:33.453  Add        3  15 local.               _gmlx._tcp.          Mac Studio (2)
    13:25:33.454  Add        2  13 local.               _gmlx._tcp.          laptop
    13:25:34.100  Rmv        0  15 local.               _gmlx._tcp.          studio
    """)

LOOKUP = textwrap.dedent("""\
    Lookup Mac\\032Studio\\032(2)._gmlx._tcp.local
    DATE: ---Sat 28 Nov 2026---
    13:25:40.003  ...STARTING...
    13:25:40.004  Mac\\032Studio\\032(2)._gmlx._tcp.local. can be reached at studio.local.:8790 (interface 15) Flags: 1
     node=4f2a pairing=1 proto=1
    """)

ADDRS = textwrap.dedent("""\
    DATE: ---Sat 28 Nov 2026---
    13:25:43.270  ...STARTING...
    Timestamp     A/R  Flags         IF  Hostname                               Address                                      TTL
    13:25:43.273  Add  40000002      15  studio.local.                          169.254.10.20                                4500
    13:25:43.273  Add  40000002      15  studio.local.                          FE80:0000:0000:0000:1C2B:3D4E:5F60:7A8B%bridge0  4500
    13:25:43.274  Add  40000002      15  studio.local.                          FE80::1%<0>                                  4500
    13:25:43.275  Rmv  40000002      15  studio.local.                          169.254.10.21                                4500
    """)

PORTS = textwrap.dedent("""\

    Hardware Port: Wi-Fi
    Device: en0
    Ethernet Address: 00:00:00:00:00:01

    Hardware Port: Thunderbolt Bridge
    Device: bridge0
    Ethernet Address: 00:00:00:00:00:02
    """)

IFCONFIG = textwrap.dedent("""\
    bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
    \toptions=63<RXCSUM,TXCSUM,TSO4,TSO6>
    \tinet6 fe80::1c2b:3d4e:5f60:7a8b%bridge0 prefixlen 64 scopeid 0xd
    \tinet 169.254.133.86 netmask 0xffff0000 broadcast 169.254.255.255
    \tstatus: active
    """)


def test_browse_keeps_the_instances_still_present():
    rows = discovery.parse_browse(BROWSE)
    assert len(rows) == 4 and rows[-1] == discovery.Browsed("studio", 15, False)
    assert discovery.live_instances(rows) == ["Mac Studio (2)", "laptop"]
    assert discovery.live_instances(rows, interface=13) == ["laptop"]


def test_lookup_reads_host_port_and_txt():
    (r,) = discovery.parse_lookup(LOOKUP)
    assert r == discovery.Resolved("Mac Studio (2)", "studio.local", 8790, 15,
                                   {"node": "4f2a", "pairing": "1", "proto": "1"})


def test_addresses_keep_a_scope_and_drop_an_unnamed_one():
    got = discovery.parse_addresses(ADDRS)
    assert [a.address for a in got] == ["169.254.10.20",
                                        "fe80:0000:0000:0000:1c2b:3d4e:5f60:7a8b%bridge0"]
    assert {a.host for a in got} == {"studio.local"}


@pytest.mark.parametrize("raw, name", [
    ("Mac\\032Studio", "Mac Studio"),
    ("a\\.b", "a.b"),
    ("plain", "plain"),
    ("\\9", "9"),
    ("\\09", "09"),
    ("\\\u00b2", "\u00b2"),
    ("\\\u00b2\u00b2\u00b2", "\u00b2\u00b2\u00b2"),
])
def test_instance_escapes(raw, name):
    assert discovery.unescape(raw) == name


def test_the_bridge_device_comes_from_its_hardware_port():
    assert discovery.parse_hardware_ports(PORTS) == {"Wi-Fi": "en0",
                                                     "Thunderbolt Bridge": "bridge0"}


def test_ifconfig_gives_the_state_and_the_link_local_addresses():
    a = discovery.parse_ifconfig(IFCONFIG, "bridge0")
    assert a.up and a.ipv4 == ("169.254.133.86",)
    assert a.ipv6_link_local == ("fe80::1c2b:3d4e:5f60:7a8b%bridge0",)
    down = discovery.parse_ifconfig(IFCONFIG.replace("UP,", ""), "bridge0")
    assert not down.up


def test_dns_sd_runs_on_one_interface_with_a_time_limit(monkeypatch):
    calls = []

    def fake_run(args, seconds):
        calls.append(args)
        return BROWSE if "-B" in args else LOOKUP
    monkeypatch.setattr(discovery, "_run", fake_run)
    assert discovery.browse("bridge0") == ["Mac Studio (2)", "laptop"]
    (row,) = discovery.resolve("Mac Studio (2)", "bridge0")
    assert row.port == 8790 and row.txt["pairing"] == "1"
    assert calls[0][:2] == ["-i", "bridge0"] and calls[1][:2] == ["-i", "bridge0"]


def test_a_browse_line_reads_whatever_form_its_flags_take():
    line = "13:25:33.453  Add  4000000a  15 local.  _gmlx._tcp.  studio"
    assert discovery.parse_browse(line) == [discovery.Browsed("studio", 15, True)]


def test_dns_sd_output_that_is_not_utf8_reads_with_replacement(tmp_path, monkeypatch):
    """Any device on the bridge picks its own instance name: a byte that
    is not UTF-8 leaves that name unmatched and the others readable."""
    fake = tmp_path / "dns-sd"
    fake.write_bytes(b"#!/bin/sh\nprintf '13:25:33.453  Add  3  15 local.  _gmlx._tcp.  "
                     b"bad\\377name\\n13:25:33.454  Add  3  15 local.  _gmlx._tcp.  "
                     b"studio\\n'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(discovery, "DNS_SD", str(fake))
    assert discovery.browse("bridge0", 1) == ["bad\ufffdname", "studio"]


def _stand_in(tmp_path):
    """A dns-sd that writes its pid and arguments and waits."""
    fake = tmp_path / "dns-sd"
    fake.write_text(f"#!/bin/sh\necho $$ \"$@\" > {tmp_path}/pid\nexec sleep 600\n")
    fake.chmod(0o755)
    return fake


def _pid_of(tmp_path) -> tuple[int, str]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        text = (tmp_path / "pid").read_text() if (tmp_path / "pid").exists() else ""
        if text.endswith("\n"):
            pid, _, args = text.strip().partition(" ")
            return int(pid), args
        time.sleep(0.05)
    raise AssertionError("the stand-in never started")


def _gone(pid: int, seconds: float = 30) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_an_advert_stops_with_its_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "DNS_SD", str(_stand_in(tmp_path)))
    adv = discovery.advertise("studio", 8790, "bridge0", {"pairing": "1", "node": "ab"})
    pid, args = _pid_of(tmp_path)
    assert args == "-i bridge0 -R studio _gmlx._tcp local 8790 node=ab pairing=1"
    adv.stop()
    assert _gone(pid) and adv.proc.returncode is not None


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_an_advert_ends_with_a_process_that_dies_without_its_stop(tmp_path, sig):
    """A `gmlx cluster pair` ended by `kill PID` runs no cleanup: its
    advert still ends, so no stale `pairing=1` stays on the bridge."""
    fake = _stand_in(tmp_path)
    code = ("import sys, time\nfrom gmlx.cluster import discovery\n"
            f"discovery.DNS_SD = {str(fake)!r}\n"
            "a = discovery.advertise('studio', 8790, 'bridge0', {'pairing': '1'})\n"
            "print('up', flush=True)\ntime.sleep(600)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "up"
        pid, _ = _pid_of(tmp_path)
        proc.send_signal(sig)
        proc.wait(30)
        assert _gone(pid), "the advert outlived its process"
    finally:
        proc.kill()
        proc.wait()


def test_a_resolve_returns_a_pairing_listed_after_a_server_advert_of_its_name(monkeypatch):
    lines = LOOKUP.splitlines()
    server = lines[3].replace("Flags: 1", "Flags: 0")
    text = "\n".join([*lines[:3], server, " node=4f2a proto=1", *lines[3:]]) + "\n"
    monkeypatch.setattr(discovery, "_run", lambda args, seconds: text)
    rows = discovery.resolve("Mac Studio (2)", "bridge0")
    assert [r.txt.get("pairing") for r in rows] == [None, "1"]


def test_an_advert_ends_with_a_ctrl_backslash_to_its_terminal(tmp_path):
    """Ctrl-\\ sends SIGQUIT to the terminal's process group: the process
    ends, and its advert with it."""
    fake = _stand_in(tmp_path)
    # A terminal's process has SIGQUIT at its default; a pytest started in
    # the background by a shell that is not interactive has it ignored.
    # Confirm advertise leaves SIG_DFL intact, then exit via os._exit on
    # SIGQUIT so cleanup is skipped without triggering a macOS crash report.
    code = ("import os, signal, sys, time\nsignal.signal(signal.SIGQUIT, signal.SIG_DFL)\n"
            "from gmlx.cluster import discovery\n"
            f"discovery.DNS_SD = {str(fake)!r}\n"
            "a = discovery.advertise('studio', 8790, 'bridge0', {'pairing': '1'})\n"
            "assert signal.getsignal(signal.SIGQUIT) == signal.SIG_DFL\n"
            "signal.signal(signal.SIGQUIT, lambda *_: os._exit(128 + signal.SIGQUIT))\n"
            "print('up', flush=True)\ntime.sleep(600)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                            start_new_session=True)
    pid = gone = None
    try:
        assert proc.stdout.readline().strip() == "up"
        pid, _ = _pid_of(tmp_path)
        os.killpg(proc.pid, signal.SIGQUIT)
        proc.wait(30)
        assert proc.returncode == 128 + signal.SIGQUIT
        gone = _gone(pid)
        assert gone, "the advert outlived its process"
    finally:
        proc.kill()
        proc.wait()
        if pid is not None and not gone:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("budget", [1.0, 0.0])
def test_an_advert_stop_keeps_to_its_time(tmp_path, monkeypatch, budget):
    """A shell that does not end at end of file is ended within the stop's
    time, so a server's stop keeps to its own, and dns-sd ends with it even
    when that time is used up."""
    fake = tmp_path / "dns-sd"
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nexec sleep 600\n")
    fake.chmod(0o755)
    monkeypatch.setattr(discovery, "DNS_SD", str(fake))
    # A shell that ignores the pipe and SIGTERM until killed.
    monkeypatch.setattr(discovery, "_TIED", "trap '' TERM; \"$0\" & exec sleep 600")
    adv = discovery.advertise("studio", 8790, "bridge0", {})
    pid, _ = _pid_of(tmp_path)
    waits, reaps = [], []
    real_ended, real_wait = adv._ended, adv.proc.wait

    def ended(timeout):
        waits.append(timeout)
        return real_ended(timeout)

    def wait(timeout=None):
        reaps.append(timeout)
        return real_wait(timeout)
    adv._ended, adv.proc.wait = ended, wait
    gone = False
    try:
        adv.stop(budget)
        assert adv.proc.returncode is not None
        # Every wait before the SIGKILL is held to the stop's time and the
        # floor after the SIGTERM in all; the reap after it waits on.
        assert reaps == [None]
        assert sum(waits) <= budget + discovery._TERM_FLOOR_S + 1e-9
        gone = _gone(pid)
        assert gone, "dns-sd outlived the stop of its advert"
    finally:
        if not gone:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        adv.proc.kill()
        adv.proc.wait()


def _group_gone(pgid: int, seconds: float = 10) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass    # only processes that ended, not yet reaped by launchd
        time.sleep(0.02)
    return False


def _stop_leaves_nothing(adv) -> bool:
    gone = False
    try:
        adv.stop(0.0)
        gone = _group_gone(adv.proc.pid)
    finally:
        if not gone:
            with contextlib.suppress(OSError):
                os.killpg(adv.proc.pid, signal.SIGKILL)
    return gone


def test_an_advert_stopped_before_its_shell_sets_its_trap_leaves_no_dns_sd(
        tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "DNS_SD", str(_stand_in(tmp_path)))
    late = discovery._TIED.replace("</dev/null & ", "</dev/null & sleep 5; ", 1)
    assert late != discovery._TIED
    monkeypatch.setattr(discovery, "_TIED", late)
    adv = discovery.advertise("studio", 8790, "bridge0", {})
    _pid_of(tmp_path)
    assert _stop_leaves_nothing(adv), "dns-sd outlived the stop of its advert"


def test_an_advert_stopped_right_after_its_start_leaves_no_dns_sd(tmp_path, monkeypatch):
    fake = tmp_path / "dns-sd"
    fake.write_text("#!/bin/sh\nexec sleep 600\n")
    fake.chmod(0o755)
    monkeypatch.setattr(discovery, "DNS_SD", str(fake))
    left = 0
    for _ in range(60):
        adv = discovery.advertise("studio", 8790, "bridge0", {})
        left += not _stop_leaves_nothing(adv)
    assert left == 0, f"{left} of 60 stops left dns-sd running"


def _traced_shell(tmp_path):
    """The advert's shell, traced, over a dns-sd that ends on its own."""
    fake = tmp_path / "dns-sd"
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\n")
    fake.chmod(0o755)
    proc = subprocess.Popen(["/bin/sh", "-xc", discovery._TIED, str(fake)],
                            stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    while "read -r _" not in proc.stderr.readline():
        pass
    pid, _ = _pid_of(tmp_path)
    assert _gone(pid)
    return proc, pid


@pytest.mark.parametrize("how", ["end of file", "SIGTERM"])
def test_an_advert_shell_never_signals_the_pid_of_a_dns_sd_that_ended(tmp_path, how):
    """Once dns-sd ended, its pid may be any process's: the shell names
    it no more."""
    proc, pid = _traced_shell(tmp_path)
    try:
        if how == "SIGTERM":
            proc.send_signal(signal.SIGTERM)
        _, trace = proc.communicate(timeout=30)
    finally:
        proc.kill()
        proc.wait()
    kills = [line for line in trace.splitlines() if "kill " in line]
    assert kills and not [line for line in kills if str(pid) in line]


def test_an_advert_stop_sends_its_sigkill_before_it_reaps_the_shell(tmp_path, monkeypatch):
    """The group id goes free when the shell is reaped, so the SIGKILL
    goes first, even when the SIGTERM ended the shell."""
    monkeypatch.setattr(discovery, "DNS_SD", str(_stand_in(tmp_path)))
    adv = discovery.advertise("studio", 8790, "bridge0", {})
    pid, _ = _pid_of(tmp_path)
    sent, real_killpg = [], os.killpg

    def killpg(pgid, sig):
        sent.append((sig, adv.proc.returncode))
        return real_killpg(pgid, sig)
    monkeypatch.setattr(discovery.os, "killpg", killpg)
    try:
        adv.stop(0.0)
    finally:
        monkeypatch.undo()
        with contextlib.suppress(OSError):
            os.killpg(adv.proc.pid, signal.SIGKILL)
    assert (signal.SIGKILL, None) in sent
    assert all(code is None for _, code in sent)
    assert _gone(pid)


def test_an_advert_stop_ends_the_dns_sd_of_a_shell_that_ended_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "DNS_SD", str(_stand_in(tmp_path)))
    adv = discovery.advertise("studio", 8790, "bridge0", {})
    pid, _ = _pid_of(tmp_path)
    os.kill(adv.proc.pid, signal.SIGKILL)
    gone = False
    try:
        adv.stop(1.0)
        assert adv.proc.returncode is not None
        gone = _gone(pid, 10)
        assert gone, "dns-sd outlived the stop of its advert"
    finally:
        if not gone:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


# M2 & M5: Advertisement.stop() does not signal a reaped PGID on double-stop
# or non-kqueue wait(); interface_addrs rejects flags/whitespace and
# parse_ifconfig scopes addresses to the named interface.

def test_advertisement_stop_does_not_signal_reaped_pid_twice(monkeypatch):
    signals: list = []

    class _FakeProc:
        pid = 424242
        returncode = None

        class stdin:
            @staticmethod
            def close():
                pass

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    adv = object.__new__(discovery.Advertisement)
    adv.proc = _FakeProc()
    adv._stopped = False
    monkeypatch.setattr(discovery.os, "killpg", lambda pgid, sig: signals.append((pgid, sig)))
    monkeypatch.setattr(discovery, "select", type("NoKQ", (), {})())
    # First stop reaps via proc.wait() on non-kqueue; must not call killpg afterward.
    adv.stop(timeout=0.1)
    assert adv.proc.returncode == 0
    assert signals == []
    # Second stop is a no-op.
    adv.stop(timeout=0.1)
    assert signals == []

    # KeyboardInterrupt before proc is reaped must not latch _stopped, so a
    # caller's finally: adv.stop() still stops the process group.
    proc2 = _FakeProc()
    adv2 = object.__new__(discovery.Advertisement)
    adv2.proc = proc2
    adv2._stopped = False
    interrupted = [False]

    def fail_once(timeout):
        if not interrupted[0]:
            interrupted[0] = True
            raise KeyboardInterrupt
        return False

    monkeypatch.setattr(adv2, "_ended", fail_once)
    with pytest.raises(KeyboardInterrupt):
        adv2.stop(timeout=0.1)
    assert adv2._stopped is False and proc2.returncode is None
    adv2.stop(timeout=0.1)
    assert adv2._stopped is True and proc2.returncode == 0
    assert (424242, signal.SIGKILL) in signals


def test_interface_addrs_rejects_flags_and_parse_ifconfig_scopes_to_interface(monkeypatch):
    called: list = []
    monkeypatch.setattr(
        discovery.subprocess, "run",
        lambda *a, **k: called.append(a) or None,
    )
    for bad in ("", " ", "-a", "en0 -a", "--all"):
        got = discovery.interface_addrs(bad)
        assert got == discovery.InterfaceAddrs(False, (), ())
    assert called == []

    multi = (
        "en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n"
        "\tinet 10.0.0.5 netmask 0xffffff00\n"
        "\tinet6 fe80::1%en0 prefixlen 64\n"
        "bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n"
        "\tinet 169.254.1.2 netmask 0xffff0000\n"
        "\tinet6 fe80::2%bridge0 prefixlen 64\n"
    )
    parsed = discovery.parse_ifconfig(multi, "bridge0")
    assert parsed.up is True
    assert parsed.ipv4 == ("169.254.1.2",)
    assert parsed.ipv6_link_local == ("fe80::2%bridge0",)


# parse_addresses drops addresses withdrawn by Rmv records.

def test_parse_addresses_removes_revoked_rmv_entries():
    text = (
        "Timestamp     A/R    Flags  if  Hostname               Address               TTL\n"
        "12:00:00.000  Add        2   6  beta.local.            169.254.1.1           120\n"
        "12:00:00.100  Add        2   6  beta.local.            fe80::1%bridge0       120\n"
        "12:00:00.200  Rmv        0   6  beta.local.            169.254.1.1           0\n"
        "12:00:00.300  Add        2   6  beta.local.            169.254.2.2           120\n"
    )
    assert [a.address for a in discovery.parse_addresses(text)] == [
        "fe80::1%bridge0", "169.254.2.2",
    ]


# unescape decodes \DDD decimal byte escapes as UTF-8 rather than Latin-1.

def test_unescape_decodes_utf8_decimal_escapes():
    assert discovery.unescape(r"Caf\195\169\032Mac\.1") == "Caf\u00e9 Mac.1"
    assert discovery.unescape(r"a\\b") == r"a\b"
    # Out-of-range decimal escape does not raise ValueError.
    assert discovery.unescape(r"x\999y") == r"x\999y"
