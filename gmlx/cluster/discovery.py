"""Finding paired Macs on the Thunderbolt bridge.

Discovery runs ``/usr/bin/dns-sd`` for the ``_gmlx._tcp`` service on the
Thunderbolt bridge interface only, so no dependency is added. dns-sd never
exits on its own, so each call runs it with ``-t`` for a few seconds and
parses what it printed. The parsers are pure functions over that text.

The bridge interface and its addresses come from ``networksetup`` and
``ifconfig``. :func:`wildcard_refusal` keeps ``cluster.bind`` off the
addresses that listen on every network.
"""
from __future__ import annotations

import contextlib
import ipaddress
import os
import re
import select
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field

DNS_SD = "/usr/bin/dns-sd"
NETWORKSETUP = "/usr/sbin/networksetup"
IFCONFIG = "/sbin/ifconfig"
SERVICE = "_gmlx._tcp"
DOMAIN = "local"
BRIDGE_PORT = "Thunderbolt Bridge"


@dataclass(frozen=True)
class Browsed:
    instance: str
    interface: int
    added: bool


@dataclass(frozen=True)
class Resolved:
    instance: str
    host: str
    port: int
    interface: int
    txt: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Address:
    host: str
    address: str
    interface: int


_BROWSE = re.compile(
    r"^\S+\s+(Add|Rmv)\s+\S+\s+(\d+)\s+(\S+)\s+(_[\w-]+\._(?:tcp|udp)\.)\s+(.+?)\s*$")
_LOOKUP = re.compile(
    r"^\S+\s+(.+?)\._[\w-]+\._(?:tcp|udp)\.\S*\s+can be reached at\s+(\S+?):(\d+)"
    r"\s+\(interface (\d+)\)")
_ADDR = re.compile(r"^\S+\s+(Add|Rmv)\s+\S+\s+(\d+)\s+(\S+)\s+(\S+)\s+\d+\s*$")
_ESC = re.compile(r"\\(\d{3}|.)")


def unescape(name: str) -> str:
    """dns-sd prints a service instance with ``\\DDD`` decimal UTF-8 byte
    escapes and ``\\.`` for a literal dot."""
    buf = bytearray()
    pos = 0
    for m in _ESC.finditer(name):
        if m.start() > pos:
            buf.extend(name[pos:m.start()].encode("utf-8"))
        tok = m.group(1)
        if len(tok) == 3 and tok.isascii() and tok.isdigit():
            val = int(tok)
            if val <= 255:
                buf.append(val)
            else:
                buf.extend(m.group(0).encode("utf-8"))
        else:
            buf.extend(tok.encode("utf-8"))
        pos = m.end()
    if pos < len(name):
        buf.extend(name[pos:].encode("utf-8"))
    return buf.decode("utf-8", errors="replace")


def parse_browse(text: str) -> list[Browsed]:
    """Instances from ``dns-sd -B``, in order, adds and removes."""
    out = []
    for line in text.splitlines():
        m = _BROWSE.match(line)
        if m:
            out.append(Browsed(m.group(5), int(m.group(2)), m.group(1) == "Add"))
    return out


def live_instances(rows: list[Browsed], interface: int | None = None) -> list[str]:
    """Instances still present after the adds and removes, on one interface
    when given."""
    seen: dict = {}
    for r in rows:
        if interface is not None and r.interface != interface:
            continue
        key = (r.instance, r.interface)
        if r.added:
            seen[key] = r
        else:
            seen.pop(key, None)
    names = []
    for inst, _ in seen:
        if inst not in names:
            names.append(inst)
    return names


def _txt(line: str) -> dict:
    out = {}
    for tok in line.split():
        k, sep, v = tok.partition("=")
        if sep and k:
            out[k] = v
    return out


def parse_lookup(text: str) -> list[Resolved]:
    """Hosts, ports and TXT records from ``dns-sd -L``. The TXT record is
    the indented line after a ``can be reached at`` line."""
    out = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = _LOOKUP.match(line)
        if not m:
            continue
        txt = {}
        if i + 1 < len(lines) and lines[i + 1].startswith(" "):
            txt = _txt(lines[i + 1])
        out.append(Resolved(unescape(m.group(1)), m.group(2).rstrip("."), int(m.group(3)),
                            int(m.group(4)), txt))
    return out


def parse_addresses(text: str) -> list[Address]:
    """Addresses from ``dns-sd -G v4v6``, applying ``Add`` and ``Rmv``
    records in order so revoked addresses are not returned. An IPv6 address
    keeps its ``%interface`` scope; one with an unnamed scope is dropped."""
    live: dict[tuple[str, str, int], Address] = {}
    for line in text.splitlines():
        m = _ADDR.match(line)
        if not m:
            continue
        addr = m.group(4)
        if "%<" in addr:
            continue
        if ":" in addr:
            host, _, scope = addr.partition("%")
            addr = host.lower() + (f"%{scope}" if scope else "")
        host_name = m.group(3).rstrip(".")
        iface = int(m.group(2))
        key = (host_name, addr, iface)
        if m.group(1) == "Add":
            live[key] = Address(host_name, addr, iface)
        else:
            live.pop(key, None)
    return list(live.values())


def _run(args: list[str], seconds: float) -> str:
    """What dns-sd printed. A name that is not UTF-8, which any device on
    the bridge may advertise, reads with replacement characters."""
    try:
        done = subprocess.run([DNS_SD, "-t", str(max(int(seconds), 1)), *args],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=seconds + 10)
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    return done.stdout


def browse(interface: str, seconds: float = 3.0) -> list[str]:
    """Instance names of ``_gmlx._tcp`` on ``interface``."""
    return [unescape(n) for n in live_instances(parse_browse(
        _run(["-i", interface, "-B", SERVICE, DOMAIN], seconds)))]


def resolve(instance: str, interface: str, seconds: float = 3.0) -> list[Resolved]:
    """Every registration of ``instance`` that ``dns-sd -L`` printed, in
    order. Two processes of one Mac may register one name, each with its
    own TXT record."""
    return parse_lookup(_run(["-i", interface, "-L", instance, SERVICE, DOMAIN], seconds))


def addresses(host: str, interface: str, seconds: float = 3.0) -> list[Address]:
    return parse_addresses(_run(["-i", interface, "-G", "v4v6", host], seconds))


# The shell an advert's dns-sd runs under. It stops dns-sd once its stdin,
# a pipe from this process, reads end of file, as it does when this
# process exits however it exits, so no advert outlives it. The shell
# leads a process group of its own, so a Ctrl-C or Ctrl-\ to the
# terminal's leaves both to this process, and a stop's SIGTERM and
# SIGKILL go to the group, so they reach dns-sd too, even before the
# shell's TERM trap is set. The shell names dns-sd by its job, not its
# pid: once dns-sd ended, the shell signals nothing, so a pid the system
# reused is never hit.
_TIED = ("trap '' INT QUIT; \"$0\" \"$@\" </dev/null & "
         "trap 'kill %1 2>/dev/null; wait %1 2>/dev/null; exit 0' TERM HUP; "
         "read -r _; kill %1 2>/dev/null; wait %1 2>/dev/null")


# The least time a stop gives the shell after its SIGTERM, so its trap can
# stop dns-sd, which then takes its advert down, even when the stop's own
# time is used up.
_TERM_FLOOR_S = 0.2


class Advertisement:
    """A running ``dns-sd -R`` on one interface, which ends with this
    process at the latest. Stop it with :meth:`stop`."""

    def __init__(self, instance: str, port: int, interface: str, txt: dict):
        args = ["-i", interface, "-R", instance, SERVICE, DOMAIN, str(port),
                *(f"{k}={v}" for k, v in sorted(txt.items()))]
        self._stopped = False
        self.proc = subprocess.Popen(["/bin/sh", "-c", _TIED, DNS_SD, *args],
                                     stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)

    def stop(self, timeout: float = 10.0) -> None:
        """Close the pipe, which stops dns-sd, and wait for the shell, at
        most ``timeout`` and a fifth of a second in all: half of the time
        before a SIGTERM to the shell and dns-sd both, and the rest, at
        least a fifth of a second, before a SIGKILL to what is left of
        their group. A dns-sd left by a shell that ended alone gets the
        same signals. The shell is reaped last, so the group id they go to
        is never another process's."""
        if self._stopped or self.proc.returncode is not None:
            self._stopped = True
            return
        try:
            due = time.monotonic() + max(timeout, 0.0)
            with contextlib.suppress(OSError):
                self.proc.stdin.close()
            if self._ended(max(timeout, 0.0) / 2):
                # On non-kqueue platforms _ended() reaps self.proc via wait().
                # Never signal a PGID whose leader has already been reaped.
                if self.proc.returncode is not None:
                    return
                if not self._group_lives():
                    self.proc.wait()
                    return
                self._signal(signal.SIGTERM)
                end = time.monotonic() + max(_TERM_FLOOR_S, due - time.monotonic())
                while self._group_lives() and time.monotonic() < end:
                    time.sleep(0.01)
            else:
                self._signal(signal.SIGTERM)
                self._ended(max(_TERM_FLOOR_S, due - time.monotonic()))
                if self.proc.returncode is not None:
                    return
            # Also once the shell ended: a dns-sd it forked as the SIGTERM went
            # out missed it.
            self._signal(signal.SIGKILL)
            self.proc.wait()
        finally:
            if self.proc.returncode is not None:
                self._stopped = True

    def _signal(self, sig: int) -> None:
        with contextlib.suppress(OSError):
            os.killpg(self.proc.pid, sig)

    def _group_lives(self) -> bool:
        """Whether the shell's group has a process that has not ended. A
        group of only the unreaped shell refuses signals."""
        try:
            os.killpg(self.proc.pid, 0)
        except OSError:
            return False
        return True

    def _ended(self, timeout: float) -> bool:
        """Whether the shell ended within ``timeout``, leaving it unreaped."""
        if self.proc.returncode is not None:
            return True
        if not hasattr(select, "kqueue"):
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                return False
            return True
        kq = select.kqueue()
        try:
            ev = select.kevent(self.proc.pid, select.KQ_FILTER_PROC,
                               select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT)
            return bool(kq.control([ev], 1, max(timeout, 0.0)))
        except OSError:
            return True
        finally:
            kq.close()


def advertise(instance: str, port: int, interface: str, txt: dict) -> Advertisement | None:
    try:
        return Advertisement(instance, port, interface, txt)
    except OSError:
        return None


# The Thunderbolt bridge.

def parse_hardware_ports(text: str) -> dict[str, str]:
    """``networksetup -listallhardwareports`` as hardware port -> device."""
    out = {}
    port = None
    for line in text.splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and port is not None:
            out[port] = line.split(":", 1)[1].strip()
            port = None
    return out


def thunderbolt_bridge() -> str | None:
    """The device of the Thunderbolt Bridge hardware port, such as
    ``bridge0``, or None."""
    try:
        done = subprocess.run([NETWORKSETUP, "-listallhardwareports"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_hardware_ports(done.stdout).get(BRIDGE_PORT)


@dataclass(frozen=True)
class InterfaceAddrs:
    up: bool
    ipv4: tuple
    ipv6_link_local: tuple    # with their %interface scope


def parse_ifconfig(text: str, interface: str) -> InterfaceAddrs:
    """The state and addresses of one interface from ``ifconfig IF``."""
    up = False
    in_iface = False
    v4, v6 = [], []
    for line in text.splitlines():
        if line and not line[0].isspace():
            in_iface = line.startswith(f"{interface}:")
            if in_iface:
                m = re.search(r"flags=\w+<([^>]*)>", line)
                up = bool(m and "UP" in m.group(1).split(",")
                          and "RUNNING" in m.group(1).split(","))
            continue
        if not in_iface:
            continue
        s = line.strip()
        if s.startswith("inet "):
            v4.append(s.split()[1])
        elif s.startswith("inet6 "):
            addr = s.split()[1]
            if addr.lower().startswith("fe80:"):
                if "%" not in addr:
                    addr = f"{addr}%{interface}"
                v6.append(addr.lower().replace(f"%{interface.lower()}", f"%{interface}"))
    return InterfaceAddrs(up, tuple(v4), tuple(v6))


BIND_CHOICES = ("thunderbolt, loopback, an interface name such as en0, or one address "
                "of this Mac")


def is_loopback_bind(host) -> bool:
    """Whether ``host`` (an address, host name, or ``cluster.bind`` value)
    stays on loopback only."""
    if not isinstance(host, str):
        return False
    text = host.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    text = text.split("%", 1)[0].lower()
    if text.rstrip(".") in ("loopback", "localhost", "lo0"):
        return True
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def wildcard_refusal(bind) -> str | None:
    """Why ``cluster.bind`` is refused, or None: an empty or unspecified
    address (``0.0.0.0``, ``::`` and their other spellings) would listen on
    every network of the Mac."""
    if bind is None:
        return (f"cluster.bind: None would listen on every network of this Mac; use "
                f"{BIND_CHOICES}")
    text = str(bind).strip()
    host = text[1:-1] if text.startswith("[") and text.endswith("]") else text
    host = host.split("%", 1)[0].strip()
    wild = host.lower() in ("", "*", "any")
    if not wild:
        try:
            ip = ipaddress.ip_address(host)
            wild = bool((getattr(ip, "ipv4_mapped", None) or ip).is_unspecified)
        except ValueError:
            try:                       # the C forms such as 0, 0.0 and 0x0
                wild = socket.inet_aton(host) == b"\0\0\0\0"
            except OSError:
                wild = False
    if not wild:
        return None
    return (f"cluster.bind: {text!r} would listen on every network of this Mac; use "
            f"{BIND_CHOICES}")


def interface_addrs(interface: str) -> InterfaceAddrs:
    name = str(interface).strip()
    if not name or name.startswith("-") or any(c.isspace() for c in name):
        return InterfaceAddrs(False, (), ())
    try:
        done = subprocess.run([IFCONFIG, name], capture_output=True, text=True,
                              timeout=10)
    except (OSError, subprocess.SubprocessError):
        return InterfaceAddrs(False, (), ())
    if done.returncode != 0:
        return InterfaceAddrs(False, (), ())
    return parse_ifconfig(done.stdout, name)
