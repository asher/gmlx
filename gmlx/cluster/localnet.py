"""macOS Local Network permission for the cluster.

macOS holds back a program's traffic to the local network, the
Thunderbolt Bridge included, until the user allows it for the app that
macOS holds responsible for the program. It asks once, in a prompt, and
keeps the answer in System Settings, Privacy and Security, Local
Network. That app is the terminal app for a command typed into it, and
gmlx for the server that ``gmlx service`` starts at login. Commands run
from Terminal or over SSH, and programs run as root, need none.

:func:`raise_prompt` makes macOS ask while the user pairs, and as a
server's cluster starts, not at a split's first request: it connects a UDP socket to a random link-local
IPv6 address on each interface that can broadcast, which sends no
packet. macOS may not show the prompt for a process that exits at once,
so a pairing command stays up :data:`PROMPT_STAY_S` after it.
:func:`holder` names the app.
"""
from __future__ import annotations

import ctypes
import ipaddress
import os
import plistlib
import random
import re
import socket
import subprocess
import sys
from dataclasses import dataclass

from .discovery import IFCONFIG

SETTINGS = "System Settings, Privacy and Security, Local Network"
# How long a pairing command that raised the prompt stays up before it
# exits. macOS names no number; a few seconds lets the prompt come up.
PROMPT_STAY_S = 5.0
DISCARD_PORT = 9
PS = "/bin/ps"
LIBPROC = "/usr/lib/libproc.dylib"
TERMINAL_ID = "com.apple.Terminal"


@dataclass(frozen=True)
class Holder:
    """The app that holds a process's Local Network permission."""
    app: str | None = None       # its name, None when it could not be told
    exempt: str | None = None    # why the process needs none, else None


def broadcast_links(text: str) -> list[str]:
    """Interfaces in ``ifconfig`` output that are up, can broadcast and
    have an IPv6 link-local address."""
    out: list[str] = []
    name, ok = None, False
    for line in text.splitlines():
        m = re.match(r"^(\S+): flags=\w+<([^>]*)>", line)
        if m:
            flags = m.group(2).split(",")
            name, ok = m.group(1), "UP" in flags and "BROADCAST" in flags
        elif ok and name not in out and line.strip().lower().startswith("inet6 fe80:"):
            out.append(name)
    return out


def prompt_targets(names) -> list[tuple]:
    """Two link-local IPv6 socket addresses with random host parts on each
    named interface, scoped to it, on the discard port."""
    out = []
    for name in names:
        try:
            scope = socket.if_nametoindex(name)
        except OSError:
            continue
        for _ in range(2):
            host = ipaddress.IPv6Address((0xfe80 << 112) | random.getrandbits(64))
            out.append((str(host), DISCARD_PORT, 0, scope))
    return out


def raise_prompt() -> bool:
    """Make macOS show its Local Network prompt for this process's app,
    when it has not asked before. Best effort: every error is ignored.
    True when an address was tried."""
    if sys.platform != "darwin":
        return False
    try:
        done = subprocess.run([IFCONFIG], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    tried = False
    for target in prompt_targets(broadcast_links(done.stdout)):
        tried = True
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as s:
                s.connect(target)
        except OSError:
            pass
    return tried


# Who holds the permission.

def _path(pid: int) -> str | None:
    """The executable of ``pid``, or None."""
    try:
        buf = ctypes.create_string_buffer(4096)
        n = ctypes.CDLL(LIBPROC).proc_pidpath(int(pid), buf, len(buf))
    except (OSError, AttributeError):
        return None
    return buf.value.decode(errors="replace") if n > 0 else None


def _responsible(pid: int) -> int | None:
    """The process macOS holds responsible for ``pid``, by a call it does
    not document, or None when the call is missing or fails."""
    try:
        fn = ctypes.CDLL(None).responsibility_get_pid_responsible_for_pid
    except (OSError, AttributeError):
        return None
    fn.argtypes, fn.restype = [ctypes.c_int], ctypes.c_int
    got = fn(int(pid))
    return got if got > 0 else None


def _parents() -> dict[int, int]:
    """pid -> parent pid of every process, from ``ps``."""
    try:
        done = subprocess.run([PS, "-axo", "pid=,ppid="], capture_output=True, text=True,
                              timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    out = {}
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            out[int(parts[0])] = int(parts[1])
    return out


def _ancestry(pid: int) -> list[str]:
    """The executables of ``pid`` and its parents, nearest first, up to
    launchd and without it."""
    parents = _parents()
    seen: list[int] = []
    while pid > 1 and pid not in seen:
        seen.append(pid)
        pid = parents.get(pid, 0)
    return [p for p in map(_path, seen) if p]


def bundle_of(path: str) -> str | None:
    """The outermost ``.app`` bundle an executable lies in, or None."""
    i = path.find(".app/")
    return path[:i + 4] if i > 0 else None


def app_of(path: str) -> tuple[str, str | None]:
    """(name, bundle id) of the app an executable belongs to: the bundle's
    display name, or the executable's own name outside a bundle, as the
    Local Network list shows it. A bundle whose Info.plist cannot be read
    is named after its folder. Never raises."""
    bundle = bundle_of(path)
    if bundle is None:
        return os.path.basename(path), None
    try:
        with open(os.path.join(bundle, "Contents", "Info.plist"), "rb") as f:
            info = plistlib.load(f)
    except Exception:  # noqa: BLE001 - a damaged plist raises the parser's own errors
        info = {}
    if not isinstance(info, dict):
        info = {}
    name = info.get("CFBundleDisplayName") or info.get("CFBundleName")
    ident = info.get("CFBundleIdentifier")
    return (str(name) if name else os.path.basename(bundle)[:-4],
            str(ident) if ident else None)


def holder(pid: int | None = None) -> Holder:
    """The app that holds the Local Network permission of ``pid`` (this
    process by default), or why the process needs none. A holder that
    cannot be told is ``Holder()``: this never raises."""
    if sys.platform != "darwin":
        return Holder()
    try:
        return _holder(pid)
    except Exception:  # noqa: BLE001 - a hint, never a failure of its command
        return Holder()


def app_id(pid: int | None = None) -> str | None:
    """The bundle id of the app that holds the Local Network permission of
    ``pid`` (this process by default), or None when the process needs none
    or the app cannot be told. Never raises."""
    if sys.platform != "darwin":
        return None
    try:
        exempt, path = _holder_path(pid)
        return None if exempt or path is None else app_of(path)[1]
    except Exception:  # noqa: BLE001 - a hint, never a failure of its command
        return None


def _holder_path(pid: int | None) -> tuple[str | None, str | None]:
    """(why ``pid`` needs no permission, else None; the executable of the
    process macOS holds responsible for it, else None)."""
    pid = os.getpid() if pid is None else pid
    if pid == os.getpid() and os.geteuid() == 0:
        return "runs as root", None
    chain = _ancestry(pid)
    if any(os.path.basename(p).startswith("sshd") for p in chain):
        return "runs over SSH", None
    rpid = _responsible(pid)
    return None, (_path(rpid) if rpid else None) or (chain[-1] if chain else None)


def _holder(pid: int | None) -> Holder:
    exempt, path = _holder_path(pid)
    if exempt:
        return Holder(exempt=exempt)
    if path is None:
        return Holder()
    name, ident = app_of(path)
    if ident == TERMINAL_ID:
        return Holder(app=name, exempt="runs in Terminal")
    return Holder(app=name)


def link_local(host) -> bool:
    """Whether ``host`` is an IPv6 fe80::/10 or IPv4 169.254/16 address."""
    text = str(host).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    try:
        return ipaddress.ip_address(text.split("%", 1)[0]).is_link_local
    except ValueError:
        return False


def server_hint(h: Holder) -> str:
    """The hint a server's line about a link-local Mac that never answered
    ends with, naming the app that holds the server's permission."""
    if h.exempt:
        return ("macOS Local Network permission may be off for the app that runs gmlx on "
                f"the other Mac ({SETTINGS})")
    mine = f"for {h.app}" if h.app else "for the app this server runs under"
    return (f"macOS Local Network permission may be off {mine} on this Mac or for the app "
            f"that runs gmlx on the other Mac ({SETTINGS})")


def hint(h: Holder) -> str:
    """The pair and status hint for a link-local Mac that never answered,
    naming the app that holds this command's permission."""
    other = "for the app that runs gmlx on the other Mac"
    if h.exempt:
        return (f"hint: macOS Local Network permission may be off {other} ({SETTINGS}); "
                f"this command {h.exempt} and needs none")
    mine = f"for {h.app}" if h.app else "for the app this command runs in"
    return (f"hint: macOS Local Network permission may be off {mine} on this Mac or {other}; "
            f"allow it when macOS asks, or turn it on in {SETTINGS}")
