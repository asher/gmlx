"""dns-sd, networksetup and ifconfig output parsing, on canned text. No
test runs dns-sd or advertises."""
from __future__ import annotations

import textwrap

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


@pytest.mark.parametrize("raw, name", [("Mac\\032Studio", "Mac Studio"),
                                       ("a\\.b", "a.b"), ("plain", "plain")])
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
    assert discovery.resolve("Mac Studio (2)", "bridge0").port == 8790
    assert calls[0][:2] == ["-i", "bridge0"] and calls[1][:2] == ["-i", "bridge0"]
