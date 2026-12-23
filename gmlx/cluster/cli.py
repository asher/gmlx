"""``gmlx cluster``: pair Macs, show them, remove them, plan a split,
measure one, and copy a GGUF to one."""
from __future__ import annotations

import argparse
import json
import sys
import time

from gmlx.textfmt import plural_s as _s

ACTIONS = ("status", "pair", "remove", "plan", "bench", "push")
_ACTION_DESC = {
    "status": "show this Mac's cluster settings and its paired Macs (experimental)",
    "pair": "print a pairing code, or pair with the Mac that printed one (experimental)",
    "remove": "forget a paired Mac",
    "plan": "show which layers of a model go to which Mac, and why",
    "bench": "measure a split model on the running server, and save its profile",
    "push": "copy a GGUF to a paired Mac over the cable",
}


def _settings(config: str | None):
    """The cluster block of the config, or its defaults when there is none."""
    from gmlx.config import ClusterCfg, ConfigError, load_cli_config

    try:
        cfg, _path = load_cli_config(config)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    return cfg, (cfg.cluster if cfg is not None else ClusterCfg())


def _config_path(config: str | None) -> str | None:
    """The file :func:`_settings` reads, absolute, or None for none."""
    import os

    from gmlx.config import default_config_paths

    if config:
        return os.path.abspath(os.path.expanduser(config))
    found = next((p for p in default_config_paths() if p.exists()), None)
    return os.path.abspath(found) if found is not None else None


def _name(ccfg) -> str:
    from .identity import default_name

    return ccfg.name or default_name()


def _mine(home, ccfg, *, listens: bool = False) -> dict:
    """This node's fields for a HELLO. Only a command that ``listens``,
    the joining pair command, whose pairing names the port its server
    takes, sends a port: the other Mac records where a peer listens from
    the port a HELLO names, and status, plan and push listen on none."""
    from .identity import node_info

    info = node_info(home.node_id(), _name(ccfg))
    return {**info, "port": ccfg.port} if listens else info


def _gb(n) -> str:
    n = _count(n)
    return f"{n / 2**30:.0f} GB" if n else "unknown RAM"


def _count(v) -> int | None:
    """A byte count from a peer's STAT, or None: past ``MAX_PEER_BYTES``
    no Mac holds it."""
    from .placement import MAX_PEER_BYTES

    ok = isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_PEER_BYTES
    return v if ok else None


def _text(v) -> str | None:
    """A text field of a peer's STAT, on one printable line, or None."""
    from .identity import shown

    return None if v is None else shown(v)


def _local_network_hint() -> str:
    """The hint for a link that connects and then hears nothing back over
    a link-local address, which is what macOS shows when it holds back
    local traffic. It names the app that holds this command's Local
    Network permission."""
    from . import localnet

    return localnet.hint(localnet.holder())


def _loopback(host) -> bool:
    """Whether ``host`` (an address, a host name or a ``cluster.bind``
    value) stays on this Mac."""
    from .discovery import is_loopback_bind

    return is_loopback_bind(str(host))


def _link_local(host: str | None) -> bool:
    """Whether ``host`` is an IPv6 fe80::/10 or IPv4 169.254/16 address."""
    from .localnet import link_local

    return link_local(host)


def _unanswered(e, host: str | None) -> bool:
    """Whether ``e`` is a HELLO that a link-local ``host`` never answered."""
    from .errors import ClusterNoAnswer

    return isinstance(e, ClusterNoAnswer) and _link_local(host)


def _said(e) -> str:
    """An error's text, which may carry a peer's words, on one printable
    line."""
    from .identity import shown
    from .link import ERROR_CHARS

    return shown(e, ERROR_CHARS)


def _node_name(text: str | None, flag: str) -> str | None:
    """``--name`` as a node name, or None when not given. Raises ValueError
    for a name with no letter or digit."""
    from .identity import clean_name

    if text is None:
        return None
    name = clean_name(text)
    if not name:
        raise ValueError(f"{flag}: {text!r} has no letters or digits to make a node name of")
    return name


def _add_config(ap, help: str | None = None) -> None:
    ap.add_argument("--config", default=None, metavar="FILE",
                    help=help or "Config whose cluster block to use (default: the "
                                 "bare-start search path).")


# status

def _peer_state(peer, home, ccfg, mine) -> dict:
    from .errors import ClusterError
    from .link import Timeouts, open_link
    from .transport import KINDS

    via = ccfg.transport_for(peer.name)
    row = {"name": peer.name, "node_id": peer.node_id, "host": peer.host,
           "port": peer.port, "transport": via, "up": False, "detail": ""}
    if not peer.host or not peer.port:
        row["detail"] = "no address on record; pair again"
        return row
    try:
        link = open_link(KINDS[via](), peer.host, peer.port, peer=peer, mine=mine,
                         timeouts=Timeouts.from_cfg(ccfg))
    except ClusterError as e:
        row["detail"] = _said(e)
        if _unanswered(e, peer.host):
            row["hint"] = _local_network_hint()
        return row
    try:
        rtt = link.ping()
        stat = link.stat().meta or {}
        row.update(up=True, rtt_ms=round(rtt * 1e3, 2), chip=_text(stat.get("chip")),
                   gpu_cores=_count(stat.get("gpu_cores")),
                   ram=_count(stat.get("ram")), gmlx=_text(stat.get("gmlx")),
                   offer_bytes=_count(stat.get("offer_bytes")),
                   coordinate=_text(stat.get("coordinate")))
    except ClusterError as e:
        row["detail"] = _said(e)
    finally:
        link.bye()
    return row


def status_doc(ccfg, home, *, check: bool = True, push_dir: str | None = None,
               unread: str | None = None, on_unread=None) -> dict:
    """This Mac's cluster settings, its Thunderbolt Bridge and each paired
    Mac, reached for its state when ``check``, and the part files of the
    pushes to ``push_dir`` that did not finish. Raises PairingError for a
    pairing store (its peers or this Mac's node id) that cannot be read,
    unless ``unread`` is given: then it lists no paired Mac and no node
    id, ``unread`` is the reason where the store decides, and
    ``on_unread``, when given, is called with the error."""
    from . import enabled, off_by_env
    from .discovery import interface_addrs, thunderbolt_bridge
    from .pairing import PairingError
    from .push import unfinished

    try:
        peers = home.peers()
        node_id = home.node_id()
    except (PairingError, OSError) as e:
        if unread is None:
            raise
        if on_unread is not None:
            on_unread(e)
        peers = node_id = None
    bridge = thunderbolt_bridge()
    baddrs = interface_addrs(bridge) if bridge else None
    on = enabled(ccfg, home) if peers is not None or ccfg.enabled is not None else False
    why = ("GMLX_CLUSTER=0" if off_by_env() else
           "cluster.enabled" if ccfg.enabled is not None else
           unread if peers is None else
           "a peer is paired" if peers else "no peer is paired")
    peers = peers or []
    mine = _mine(home, ccfg) if peers and check else None
    rows = [_peer_state(p, home, ccfg, mine) if mine else
            {"name": p.name, "node_id": p.node_id, "host": p.host, "port": p.port,
             "transport": ccfg.transport_for(p.name), "up": None, "detail": "not checked"}
            for p in peers]
    return {"name": _name(ccfg), "node_id": node_id, "enabled": on, "reason": why,
            "port": ccfg.port, "bind": ccfg.bind, "coordinate": ccfg.coordinate,
            "bridge": bridge,
            "bridge_up": bool(baddrs and baddrs.up),
            "bridge_addresses": list((baddrs.ipv4 + baddrs.ipv6_link_local) if baddrs
                                     else ()),
            "peers": rows, "unfinished_pushes": unfinished(push_dir)}


def _server_state(cfg, config: str | None) -> dict | None:
    """``{"url", "enabled", "reason"}`` of the cluster of the gmlx server
    this Mac runs, as its ``GET /v1/cluster`` says, or None when none
    answers there. The server is the config's when ``config`` names one,
    else the one the lifecycle commands pick."""
    from gmlx.serve import lifecycle

    try:
        if cfg is not None and config:
            host, port = cfg.host or "127.0.0.1", int(cfg.port or 8080)
        else:
            host, port = lifecycle.auto_target(None, None)
    except (OSError, ValueError, TypeError):
        return None
    if cfg is not None and config:
        key = getattr(cfg, "api_key", None)
    else:
        key = _run_api_key(host, port) or getattr(cfg, "api_key", None)
    state = _cluster_of(host, port, key)
    if state is not None and _waits_for_peer(state):
        state["restart"] = _restart_for(host, port)
    return state


def _waits_for_peer(state: dict) -> bool:
    """Whether a server whose ``GET /v1/cluster`` said ``state`` runs with
    its cluster off only for want of a pairing it read at its start: no
    peer paired then, or a pairing store it could not read then."""
    reason = str(state.get("reason"))
    return not state["enabled"] and (
        reason == "no peer is paired"
        or reason.startswith("the pairing store could not be read"))


def _restart_how(run: dict | None, host: str, port: int) -> str:
    """The command that restarts the server at ``host``:``port``, whose
    runfile is ``run``: launchctl kickstart for a headless service, else
    gmlx restart."""
    import os

    from gmlx.serve import lifecycle

    if run is not None and run.get("managed_by") == "launchd":
        label = run.get("label") or lifecycle._label(host, port)
        return f"launchctl kickstart -k gui/{os.getuid()}/{label}"
    return _restart_command(host, port)


# How a server with no runfile, as a gmlx serve in a terminal, restarts.
_STOP_START = "stop it and start it again"
_ANY_HOST = ("", "0.0.0.0", "::")
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _families(host: str) -> set:
    """The address families a server bound to ``host`` answers on, as
    asyncio binds it: "::" and "::1" IPv6 alone, "0.0.0.0" and an IPv4
    address IPv4 alone, "" and "localhost" both."""
    if host in ("", "localhost"):
        return {4, 6}
    return {6} if ":" in host else {4}


def _own_address(host: str) -> bool:
    """Whether ``host`` is an IP address of this Mac, as one of its LAN
    addresses: a socket binds to it. A name is not looked up."""
    import ipaddress
    import socket

    try:
        family = (socket.AF_INET6 if ipaddress.ip_address(host).version == 6
                  else socket.AF_INET)
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.bind((host, 0))
    except (ValueError, OSError):
        return False
    return True


def _asked_at(host) -> str:
    """Where a status asked at ``host`` reads the server: "::" at ::1, as
    a server bound to "::" answers IPv6 alone, and every other address of
    every family at 127.0.0.1."""
    if isinstance(host, str) and host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if host == "::":
        return "::1"
    return "127.0.0.1" if host in (None, *_ANY_HOST) else host


def _run_answers(run_host, host: str) -> int:
    """How well a runfile's bind ``run_host`` matches the ``host`` a
    status asked at: 3 the same, 2 another name of this Mac's loopback,
    1 a server bound to every address that answers there or one asked at
    every address, 0 none. A status reads the address :func:`_asked_at`
    gives, a server bound to every address answers at each address of
    this Mac, and a bind of one address family never answers the
    other."""
    run_host = run_host or "127.0.0.1"
    asked = _asked_at(host)
    if not _families(run_host) & _families(asked):
        return 0
    if run_host == host:
        return 3
    if asked not in _LOOPBACK:
        return 1 if run_host in _ANY_HOST and _own_address(asked) else 0
    if run_host in _LOOPBACK:
        return 1 if host in _ANY_HOST else 2
    return 1 if run_host in _ANY_HOST else 0


def _find_run(host: str, port: int) -> tuple[dict, str] | None:
    """The live runfile that best answers at ``host``:``port`` and its
    recorded bind host, or None when no runfile matches."""
    from gmlx.serve import lifecycle

    try:
        live = lifecycle.classify_runs()[0]
    except Exception:  # noqa: BLE001 - this is advice
        live = []
    best, found = 0, None
    for run in live:
        bind = _run_bind(run)
        score = _run_answers(bind[0], host) if bind is not None and bind[1] == port else 0
        if score > best:
            best, found = score, (run, bind[0])
    return found


def _run_api_key(host: str, port: int) -> str | None:
    """The ``api_key`` of the config that started the live server at
    ``host``:``port``, or None when no runfile or key is found."""
    found = _find_run(host, port)
    if found is None:
        return None
    return _config_api_key(_run_config(found[0]))


def _restart_for(host: str, port: int) -> str:
    """How to restart the server at ``host``:``port``, from its runfile;
    one with none, as a gmlx serve in a terminal, is stopped and started
    again (``_STOP_START``)."""
    found = _find_run(host, port)
    if found is None:
        return _STOP_START
    return _restart_how(found[0], found[1], port)


def _run_bind(run) -> tuple[str, int] | None:
    """``(host, port)`` a runfile records, the host 127.0.0.1 when it
    names none, or None for one a hand edit left without a host or port
    that reads."""
    host = run.get("host") or "127.0.0.1"
    if not isinstance(host, str):
        return None
    try:
        port = int(run.get("port") or 0)
    except (TypeError, ValueError):
        return None
    return host, port


def _cluster_of(host, port: int, api_key: str | None = None) -> dict | None:
    """``{"url", "enabled", "reason"}`` from the ``GET /v1/cluster`` of
    the server at ``host``:``port``, or None when it does not answer."""
    import http.client
    import os
    import urllib.error

    from gmlx.serve import lifecycle

    try:
        where = lifecycle.host_port(_asked_at(host), port)
        key = os.environ.get("GMLX_API_KEY") or api_key
        doc = lifecycle.get_json(f"http://{where}/v1/cluster", api_key=key, timeout=5.0)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError,
            TypeError, RecursionError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("enabled"), bool):
        return None
    reason = doc.get("reason")
    out = {"url": where, "enabled": doc["enabled"],
           "reason": _text(reason) if isinstance(reason, str) else None}
    splits = doc.get("splits")
    if isinstance(splits, list) and splits:
        out["splits"] = list(splits)
    return out


def _restart_tail(how: str | None) -> str:
    """The end of the status line of a server whose cluster is off, for
    the restart ``how`` that starts it."""
    if not how:
        return ""
    if how == _STOP_START:
        return f"; {how} to start its cluster"
    return f"; restart it to start its cluster: {how}"


def _cmd_status(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=_ACTION_DESC["status"] + ".")
    _add_config(ap)
    ap.add_argument("--json", action="store_true", help="Print the status as JSON.")
    ap.add_argument("--offline", action="store_true",
                    help="Read this Mac's records only; do not connect to the peers.")
    a = ap.parse_args(argv)
    from .pairing import ClusterHome, PairingError
    from .push import push_folder, size_text
    from .transport import format_addr

    cfg, ccfg = _settings(a.config)
    try:
        doc = status_doc(ccfg, ClusterHome(), check=not a.offline,
                         push_dir=push_folder(cfg) if cfg is not None else None)
    except (PairingError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    on, why, rows, bridge = doc["enabled"], doc["reason"], doc["peers"], doc["bridge"]
    # A server started before the first pairing runs with its cluster off
    # until it restarts: its own state is shown where it differs.
    server = _server_state(cfg, a.config) if on and not a.offline else None
    running_splits = list(server.get("splits") or ()) if (server is not None and server["enabled"]) else []
    if server is not None and server["enabled"]:
        server = None
    if server is not None:
        doc["server"] = server
    if running_splits:
        doc["splits"] = running_splits
    if a.json:
        print(json.dumps(doc, indent=2))
        return 0
    print(f"{doc['name']} ({doc['node_id'][:8]}): cluster {'on' if on else 'off'}, "
          f"{why}; port {ccfg.port}, bind {ccfg.bind}"
          + ("; coordinates no split (cluster.coordinate: never)"
             if ccfg.coordinate == "never" else ""))
    if server is not None:
        print(f"The server at {server['url']} runs with its cluster off: "
              f"{server['reason'] or 'it does not say why'}"
              + _restart_tail(server.get("restart")))
    if bridge:
        addrs = ", ".join(doc["bridge_addresses"]) or "no address"
        print(f"Thunderbolt bridge {bridge}: {'up' if doc['bridge_up'] else 'down'}, {addrs}")
    else:
        print("Thunderbolt bridge: none on this Mac")
    parts = doc["unfinished_pushes"]
    if parts:
        print("Pushes to this Mac that did not finish (a push of the same GGUF resumes "
              "one; remove its part file to give it up):")
        for p in parts:
            print(f"  {p['path']}  {size_text(p['bytes'])}")
    if running_splits:
        print(f"{len(running_splits)} active split{_s(len(running_splits))}:")
        for sp in running_splits:
            name = sp.get("model") or sp.get("file") or "unknown"
            coord = sp.get("coordinator") or doc["name"]
            rng = sp.get("coordinator_range")
            segs: list[tuple[int, str]] = []
            if isinstance(rng, list) and len(rng) == 2:
                span = (f"layer {rng[0]}" if rng[1] - rng[0] == 1
                        else f"layers {rng[0]}-{rng[1] - 1}")
                segs.append((rng[0], f"{coord} {span} (requests)"))
            for h in sp.get("hops") or ():
                if isinstance(h, dict) and "start" in h and "end" in h:
                    span = (f"layer {h['start']}" if h["end"] - h["start"] == 1
                            else f"layers {h['start']}-{h['end'] - 1}")
                    segs.append((h["start"], f"{h.get('peer', '?')} {span}"))
            segs.sort(key=lambda item: item[0])
            detail = ", ".join(text for _s_i, text in segs) if segs else ", ".join(
                sp.get("nodes") or ())
            print(f"  {name}: {detail}")
    if not rows:
        print("No paired Macs. Run `gmlx cluster pair` here and `gmlx cluster pair CODE` "
              "on the other Mac.")
        return 0
    print(f"{len(rows)} paired Mac{_s(len(rows))}:")
    for r in rows:
        where = format_addr(r["host"], r["port"]) if r["host"] else "no address"
        if r["up"]:
            state = (f"up, {r['rtt_ms']:.2f} ms, {r.get('chip') or 'unknown chip'}, "
                     f"{_gb(r.get('ram'))}, gmlx {r.get('gmlx')}"
                     + (", coordinates no split" if r.get("coordinate") == "never" else ""))
        elif r["up"] is None:
            state = r["detail"]
        else:
            state = f"down: {r['detail']}"
        print(f"  {r['name']:<16} {where:<28} {state}")
    hints = [r["hint"] for r in rows if r.get("hint")]
    if hints:
        print(hints[0])
    return 0


# pair

def _find_waiting(seconds: float = 3.0):
    """(host, port) of the Mac waiting to pair on the Thunderbolt bridge, or
    None after printing what to do."""
    from . import discovery

    bridge = discovery.thunderbolt_bridge()
    if not bridge:
        print("error: this Mac has no Thunderbolt bridge; pass --host with the address "
              "`gmlx cluster pair` printed on the other Mac", file=sys.stderr)
        return None
    waiting, nodes = [], set()
    for inst in discovery.browse(bridge, seconds):
        # A name may carry a server's advert beside a pairing's.
        r = next((x for x in discovery.resolve(inst, bridge, seconds)
                  if x.txt.get("pairing") == "1"), None)
        if r is None:
            continue
        # Two adverts of one node, as a stale one beside its rerun, are
        # one Mac.
        node = r.txt.get("node")
        if node and node in nodes:
            continue
        nodes.add(node)
        waiting.append(r)
    if not waiting:
        print("error: no Mac waiting to pair was found on the Thunderbolt bridge; run "
              "`gmlx cluster pair` on the other Mac, or pass --host with the address it "
              "printed", file=sys.stderr)
        print(_local_network_hint(), file=sys.stderr)
        return None
    if len(waiting) > 1:
        names = ", ".join(_text(r.instance) or "" for r in waiting)
        print(f"error: {len(waiting)} Macs are waiting to pair ({names}); pass --host",
              file=sys.stderr)
        return None
    r = waiting[0]
    addrs = discovery.addresses(r.host, bridge, seconds)
    v4 = [x.address for x in addrs if ":" not in x.address]
    v6 = [x.address for x in addrs if ":" in x.address and "%" in x.address]
    if not (v4 or v6):
        print(f"error: {_text(r.instance)} was found but its address did not resolve; pass "
              "--host with the address it printed", file=sys.stderr)
        return None
    return (v4 or v6)[0], r.port


def _join(a, home, ccfg) -> int:
    from .errors import ClusterError
    from .identity import clean_name, peer_text, port_of
    from .link import pair_with
    from .pairing import PairingError, PeerRecord, normalize_code
    from .transport import TcpTransport, format_addr

    try:
        code = normalize_code(a.code)
        alias = _node_name(a.name, "--name")
    except (PairingError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.host:
        host, port = a.host, (ccfg.port if a.port is None else a.port)
    else:
        found = _find_waiting()
        if found is None:
            return 1
        host, port = found
        port = port if a.port is None else a.port
    try:
        key, theirs = pair_with(TcpTransport(), host, port, code,
                                mine=_mine(home, ccfg, listens=True))
    except ClusterError as e:
        print(f"error: pairing with {format_addr(host, port)} failed: {_said(e)}",
              file=sys.stderr)
        if _unanswered(e, host):
            print(_local_network_hint(), file=sys.stderr)
        return 1
    try:
        rec = home.add_peer(PeerRecord(
            node_id=theirs["node_id"],
            name=alias or clean_name(peer_text(theirs.get("name"))) or "peer", key=key.hex(),
            host=host, port=port_of(theirs.get("port")) or ccfg.port, paired_at=time.time()),
            own=_name(ccfg))
    except (PairingError, OSError) as e:
        print(f"error: the other Mac stored the pairing and this one could not ({e}); "
              "fix that, run `gmlx cluster remove` on the other Mac, and pair again",
              file=sys.stderr)
        return 1
    print(f"paired with {rec.name} ({theirs.get('chip') or 'unknown chip'}, "
          f"{_gb(theirs.get('ram'))}) at {format_addr(host, rec.port)}")
    return 0


GONE = ("the listener that took this pairing did not say how it ended; its log says "
        "why, and `gmlx cluster status` shows whether it was stored")
UNSAID = ("the listener that took this pairing did not say how it ended in time; its log "
          "says why, and `gmlx cluster status` shows whether it was stored")
STILL_STORING = ("the listener that took this pairing had not said how it ended when this "
                 "command stopped; `gmlx cluster status` shows whether it was stored")


def _pause(seconds: float) -> None:
    """The wait between two looks at a handed pairing's document."""
    time.sleep(seconds)


def _outcome(home, doc):
    """How a pairing this command handed over stands, from its pending
    document: None while it waits or is being stored, else the stored
    peer record or the text of an error. A listener that claimed it says
    how it ended within two handshake deadlines of the claim, or never."""
    from .link import CONTROL_TIMEOUT_S

    if doc is None:
        return GONE
    if "error" in doc:
        return _said(doc["error"])
    if "paired" not in doc:
        if "claimed" in doc and time.time() >= doc["claimed"] + 2 * CONTROL_TIMEOUT_S:
            return UNSAID
        return None
    rec = home.find_id(str(doc["paired"]))
    return rec if rec is not None else (
        f"the pairing with node {_said(doc['paired'])[:8]} was stored and its record "
        "is gone since")


def _swept(doc, seen) -> bool:
    """Whether a handed pairing's document is gone because a listing swept
    it: it was last seen unclaimed, and the grace after its expiry has
    passed since. Before that a listing keeps it, so a document gone
    sooner was claimed after the last look and removed as its outcome
    failed to write."""
    from .pairing import PENDING_GRACE_S

    return doc is None and "claimed" not in seen \
        and time.time() >= seen["expires"] + PENDING_GRACE_S


def _take_back(home, key: bytes, seen: dict):
    """Withdraw this command's handed pairing as it stops: None when no
    listener had claimed it, else how the pairing ended, waited for when a
    listener has claimed it but not said: up to two handshake deadlines
    from the claim, and never longer than that from now. ``seen`` is the
    document as this command last read it."""
    from .link import CONTROL_TIMEOUT_S

    doc = home.withdraw_pending(key)
    if (doc is not None and "claimed" not in doc) or _swept(doc, seen):
        return None
    due = time.monotonic() + 2 * CONTROL_TIMEOUT_S
    try:
        while True:
            got = _outcome(home, doc)
            if got is not None:
                home.withdraw_pending(key)
                return got
            if time.monotonic() >= due:
                return UNSAID
            _pause(0.5)
            doc = home.read_pending(key)
    except KeyboardInterrupt:
        return STILL_STORING


def _offer(home, ccfg, name: str, port: int, addresses, bridge: str | bool = True):
    """Print where this Mac waits, on ``port`` at ``addresses``, and
    advertise it on the bridge when discovery is on; returns the advert,
    or None. ``bridge`` is the bridge's device when known, else True to
    look it up. A pairing handed to the listener that holds the port is
    offered at that listener's port and the addresses it binds."""
    from . import discovery
    from .protocol import PROTO

    adv = None
    if ccfg.discover and ccfg.bind == "thunderbolt":
        dev = discovery.thunderbolt_bridge() if bridge is True else bridge
        if dev:
            adv = discovery.advertise(name, port, dev,
                                      {"node": home.node_id(), "pairing": "1",
                                       "proto": str(PROTO)})
    addrs = ", ".join(h for h in addresses if not _loopback(h))
    if addrs:
        print(f"If it does not find this Mac, add: --host {addrs.split(', ')[0]} "
              f"--port {port}   (this Mac: {addrs})", flush=True)
    return adv


def _running_listener_addresses(port: int) -> list[str] | None:
    """Actual bound cluster listener addresses of a running local gmlx server
    holding ``port``, from its ``GET /v1/cluster`` endpoint, or None."""
    import http.client
    import os
    import urllib.error

    from gmlx.serve import lifecycle

    try:
        live = lifecycle.classify_runs()[0]
    except Exception:  # noqa: BLE001
        return None
    for run in live:
        bind = _run_bind(run)
        if bind is None:
            continue
        host, http_port = bind
        key = os.environ.get("GMLX_API_KEY") or _config_api_key(_run_config(run))
        try:
            where = lifecycle.host_port(_asked_at(host), http_port)
            doc = lifecycle.get_json(
                f"http://{where}/v1/cluster", api_key=key, timeout=1.0
            )
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError,
                TypeError, RecursionError):
            continue
        if (isinstance(doc, dict) and doc.get("listening") is True
                and doc.get("port") == port and isinstance(doc.get("addresses"), list)):
            return [str(h) for h in doc["addresses"] if isinstance(h, str)]
    return None


def _offer_handed(lst, home, ccfg, name: str, port: int):
    """:func:`_offer` for a pairing handed to the listener that holds
    ``port``: queries the running server's bound addresses when reachable so
    dead bridge addresses are never advertised, and warns if the running
    server started before the bridge came up or rotated."""
    targets = lst.looked_up()
    bridge = next((dev for _, dev in targets if dev), None)
    wanted = [h for h, _ in targets]
    bound = _running_listener_addresses(port)
    if bound is not None:
        wanted_non_lo = [h for h in wanted if not _loopback(h)]
        bound_non_lo = [h for h in bound if not _loopback(h)]
        if ((wanted_non_lo and not (set(wanted_non_lo) <= set(bound_non_lo)))
                or (not wanted_non_lo and bound_non_lo)):
            where = ("the Thunderbolt Bridge" if ccfg.bind == "thunderbolt"
                     else f"the configured cluster interface ({ccfg.bind})")
            want_txt = ", ".join(wanted_non_lo) if wanted_non_lo else "loopback only"
            print(
                f"warning: the running gmlx serve listener on port {port} is bound to "
                f"{', '.join(bound) or 'no address'}, not {want_txt}. "
                f"Restart `gmlx serve` so it listens on {where}.",
                file=sys.stderr, flush=True,
            )
            return None
        return _offer(home, ccfg, pairing_instance(name), port, bound,
                      bridge if bound_non_lo else None)
    return _offer(home, ccfg, pairing_instance(name), port, wanted, bridge)


_PAIRING_SUFFIX = " (pairing)"


def pairing_instance(name: str) -> str:
    """The advert name of a pairing handed to the server that holds the
    port, which advertises under ``name`` itself. A long name is cut so the
    whole fits the 63 bytes of a DNS-SD instance name."""
    room = 63 - len(_PAIRING_SUFFIX)
    head = name.encode("utf-8")[:room].decode("utf-8", "ignore")
    return head + _PAIRING_SUFFIX


def _hold_port(home, port: int, expires: float) -> None:
    """Note that this command listens on ``port`` for its code, so a server
    that starts meanwhile waits for the port rather than run without its
    cluster. A note that cannot be written is skipped, and such a server
    then runs without the cluster, as it does beside another server."""
    from .pairing import PairingError

    try:
        home.hold_port(port, expires)
    except (PairingError, OSError):
        pass


class _HandbackRefused(Exception):
    """Raised from ``before_accept`` when a pending pairing was claimed or
    removed before this listener took the port back."""

    def __init__(self, doc):
        super().__init__()
        self.doc = doc


def _bind(lst, home, expires: float, *, retry: bool = False,
          before_accept=None) -> bool:
    """Open the cluster port with the note of :func:`_hold_port`. The
    first try writes the note before the bind, so a server that starts
    between the two waits for the port rather than run without its
    cluster, and takes the note back when the port stays shut. A
    ``retry``, which a handed pairing makes every half second while a
    running server holds the port, writes the note the moment the port
    is its own (``on_bound``), before the listener looks up the bridge
    once more, so a server that starts meanwhile never waits on a note
    that comes and goes. The note follows the bind on port 0, which
    names the port, and when another command's live note is there; once
    the port is this command's, its note replaces any other. The start
    is quiet on a taken port: a handed pairing says so in its own
    words."""
    noted = [not retry and lst.port != 0 and home.pairing_holds(lst.port) is None]
    if noted[0]:
        _hold_port(home, lst.port, expires)

    def note():
        if not noted[0]:
            _hold_port(home, lst.port, expires)
            noted[0] = True
    started = False
    try:
        kw = {"before_accept": before_accept} if before_accept is not None else {}
        started = lst.start(retry=True, on_bound=note, **kw)
        if started:
            note()
            return True
    except BaseException:
        if started:
            lst.stop()
        if noted[0]:
            home.release_port(lst.port)
        raise
    if noted[0]:
        home.release_port(lst.port)
    return False


def _wait(a, home, ccfg) -> int:
    from .link import Timeouts
    from .listener import Listener
    from .pairing import PAIR_WINDOW_S, PairingError, new_code, pair_key

    try:
        alias = _node_name(a.name, "--name")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    code = new_code()
    expires = time.time() + PAIR_WINDOW_S
    key = pair_key(code, home.node_id())
    name = _name(ccfg)
    port = ccfg.port if a.port is None else a.port
    lst = Listener(home, name=name, port=port, bind=ccfg.bind,
                   advertise_port=ccfg.port,
                   timeouts=Timeouts.from_cfg(ccfg))
    # Armed before the port opens, so the other Mac can never connect
    # ahead of it.
    lst.expect_pairing(key, expires, name=alias)
    adv = None
    handed = False
    pending_written = False
    got = None              # the stored peer record, or the text of an error
    stopped = False
    take_over = True
    seen = {"expires": expires}     # the handed document as last read
    try:
        handed = not _bind(lst, home, expires)
        if handed:
            # Disarm the in-memory key while the code is handed to the other
            # listener so handback cannot pair a second Mac before withdraw.
            lst.disarm_pairing()
            if not lst.port_taken:
                print(f"error: {lst.refusal or f'cannot listen on port {port}'}",
                      file=sys.stderr)
                return 1
            # A running listener on this Mac holds the port; hand it the pairing.
            try:
                home.write_pending(key, expires, name=alias)
            except (PairingError, OSError) as e:
                print(f"error: cannot hand the pairing to the listener on port {port}: {e}",
                      file=sys.stderr)
                return 1
            pending_written = True
            print(f"Port {port} is in use on this Mac. If gmlx holds it, this pairing goes "
                  "through it. If another program holds it, press Ctrl-C and run again "
                  "with --port.")
        elif ccfg.bind == "thunderbolt" and all(_loopback(h) for h in lst.addresses):
            print(
                "warning: no Thunderbolt Bridge address was found; pairing is listening "
                "on loopback only. Connect the Thunderbolt cable before pairing two Macs.",
                flush=True,
            )
        print(f"pairing code: {code}")
        print(f"On the other Mac, run: gmlx cluster pair {code}")
        adv = _offer_handed(lst, home, ccfg, name, port) if handed else \
            _offer(home, ccfg, name, lst.port, lst.addresses)
        print(f"Waiting {PAIR_WINDOW_S / 60:.0f} minutes. Ctrl-C stops.", flush=True)
        while got is None and time.time() < expires:
            if not handed:
                if lst.paired.wait(timeout=0.5):
                    got = lst.paired_record
                elif lst.pair_error:
                    got = lst.pair_error
                continue
            _pause(0.5)
            doc = home.read_pending(key)
            got = None if _swept(doc, seen) else _outcome(home, doc)
            seen = doc if doc is not None else seen
            if got is None and doc is not None and "claimed" not in doc and take_over:
                # Withdraw pending and re-arm lst inside before_accept (after
                # sockets bind, before accept threads start) so no joiner can
                # connect to an unarmed or handed listener during handback.
                armed_in_bind = [False]

                def _claim_handback():
                    nonlocal pending_written
                    d = home.withdraw_pending(key)
                    if d is None or "claimed" in d:
                        raise _HandbackRefused(d)
                    pending_written = False
                    lst.expect_pairing(key, expires, name=alias)
                    armed_in_bind[0] = True

                try:
                    rebound = _bind(lst, home, expires, retry=True,
                                    before_accept=_claim_handback)
                except _HandbackRefused as e:
                    take_over = False
                    doc = e.doc
                    if doc is not None:
                        seen = doc
                    got = None if _swept(doc, seen) else _outcome(home, doc)
                    continue
                if rebound:
                    if not armed_in_bind[0]:
                        # Fallback for test stubs that replace _bind without
                        # invoking before_accept.
                        doc = home.withdraw_pending(key)
                        if doc is None or "claimed" in doc:
                            lst.stop()
                            home.release_port(lst.port)
                            take_over = False
                            if doc is not None:
                                seen = doc
                            got = None if _swept(doc, seen) else _outcome(home, doc)
                            continue
                        lst.expect_pairing(key, expires, name=alias)
                    handed = False
                    pending_written = False
                    print(f"Port {lst.port} is free again; this command waits on it now.")
                    if ccfg.bind == "thunderbolt" and all(_loopback(h) for h in lst.addresses):
                        print(
                            "warning: no Thunderbolt Bridge address was found; pairing is listening "
                            "on loopback only. Connect the Thunderbolt cable before pairing two Macs.",
                            flush=True,
                        )
                    if adv is not None:
                        adv.stop()
                        adv = None
                    adv = _offer(home, ccfg, name, lst.port, lst.addresses)
    except KeyboardInterrupt:
        stopped = True
    except (PairingError, OSError) as e:
        got = str(e)
    finally:
        if adv is not None:
            adv.stop()
        lst.stop()
        # Once the port is free, so a server waiting for it binds it.
        home.release_port(lst.port)
    try:
        if pending_written and got is None:
            got = _take_back(home, key, seen)
        elif pending_written:
            home.withdraw_pending(key)
    except PairingError as e:
        got = got or str(e)
    if got is None and lst.paired.is_set():
        got = lst.paired_record          # it paired as this command stopped
    elif got is None and lst.pair_error:
        got = lst.pair_error
    if isinstance(got, str):
        print(f"error: {got}", file=sys.stderr)
        return 1
    if got is None:
        if stopped:
            print("stopped; no Mac was paired", file=sys.stderr)
            return 130
        print("error: the pairing code expired; run `gmlx cluster pair` again",
              file=sys.stderr)
        return 1
    print(f"paired with {got.name}" + (f" at {got.host}" if got.host else ""))
    return 0


def _cmd_pair(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(
        prog=prog, description="Without CODE, print a pairing code and wait for the other "
                               "Mac. With CODE, pair with the Mac that printed it (experimental).")
    ap.add_argument("code", nargs="?", default=None, metavar="CODE",
                    help="The code `gmlx cluster pair` printed on the other Mac. Give - "
                         "to type it at a prompt, or to read it from stdin, so the "
                         "process list does not show it.")
    ap.add_argument("--host", default=None, metavar="HOST",
                    help="The other Mac's address, when discovery on the Thunderbolt "
                         "bridge does not find it.")
    ap.add_argument("--port", type=int, default=None, metavar="N",
                    help="The cluster port: the other Mac's with CODE, this Mac's without "
                         "(default: cluster.port).")
    ap.add_argument("--name", default=None, metavar="NAME",
                    help="The name this Mac keeps for the other Mac, made a node name: "
                         "lowercase letters, digits and dashes (default: the name it "
                         "reports).")
    _add_config(ap)
    a = ap.parse_args(argv)
    from .pairing import ClusterHome, PairingError

    if a.port is not None:
        lo = 1 if a.code is not None else 0
        if a.port < lo or a.port > 65535:
            print(f"error: --port must be {lo}..65535 (got {a.port}); pass a valid TCP port",
                  file=sys.stderr)
            return 2
    if a.code == "-":
        try:
            a.code = _read_code()
        except KeyboardInterrupt:
            print("stopped; no Mac was paired", file=sys.stderr)
            return 130
        if not a.code:
            print("error: no pairing code was given", file=sys.stderr)
            return 2
    _cfg, ccfg = _settings(a.config)
    home = ClusterHome()
    try:
        first = not home.peers()
    except (PairingError, OSError):
        first = False                   # the pairing reports the store itself
    asked = _ask_local_network(a, ccfg)
    try:
        rc = _join(a, home, ccfg) if a.code is not None else _wait(a, home, ccfg)
    except (PairingError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        rc = 1
    if asked is not None and rc == 1:
        _stay_for_prompt(asked)
    if rc == 0 and first:
        _after_first_pairing(_config_path(a.config))
    return rc


def _read_code() -> str:
    """The pairing code for ``gmlx cluster pair -``: typed at a prompt
    that does not echo it, or the first line of stdin when that is not a
    terminal. Empty when none is given."""
    if sys.stdin is not None and sys.stdin.isatty():
        import getpass

        try:
            return getpass.getpass("pairing code: ").strip()
        except EOFError:
            return ""
    return (sys.stdin.readline() if sys.stdin is not None else "").strip()


def _after_first_pairing(config_path: str | None) -> None:
    """After this Mac's first pairing: give the gmlx app the cluster's
    Local Network keys (``lifecycle.refresh_menubar_bundle``), and name
    the restart each gmlx server running on this Mac needs to start its
    cluster. A server reads the pairing store at its start; one whose
    ``GET /v1/cluster`` says its cluster runs, or is off for a reason
    other than no peer paired, needs none. A ``gmlx serve`` in a
    terminal writes no runfile, so one line always covers it."""
    import contextlib

    from gmlx.serve import lifecycle

    # The pairing is stored; the app build is best effort.
    with contextlib.suppress(Exception):
        lifecycle.refresh_menubar_bundle(lifecycle.cluster_setting(config_path))
    try:
        live = lifecycle.classify_runs()[0]
    except Exception:  # noqa: BLE001 - the pairing is stored; this is advice
        live = []
    for run in live:
        bind = _run_bind(run)
        if bind is None:
            continue
        host, port = bind
        try:
            state = _cluster_of(host, port, _config_api_key(_run_config(run)))
        except Exception:  # noqa: BLE001 - a server that does not say is named
            state = None
        # A store that could not be read at start reads now: pair just wrote it.
        if state is not None and not _waits_for_peer(state):
            continue
        how = _restart_how(run, host, port)
        print(f"restart the gmlx server at {lifecycle.host_port(host, port)} so it starts its "
              f"cluster: {how}")
    print("if a gmlx serve runs in a terminal, stop it and start it again so it starts its "
          "cluster")


def _config_api_key(path) -> str | None:
    """The ``api_key`` of the config at ``path``, or None when there is
    none or it does not read."""
    if not path:
        return None
    try:
        from gmlx.config import load_cli_config

        cfg, _path = load_cli_config(str(path))
    except Exception:  # noqa: BLE001 - a config that does not read sends no key
        return None
    key = getattr(cfg, "api_key", None) if cfg is not None else None
    return key if isinstance(key, str) and key else None


def _run_config(run: dict) -> str | None:
    """The config the server of runfile ``run`` started from, as an
    absolute path, or None when gmlx cannot place it. A relative path is
    never read from this command's own folder."""
    import os

    from gmlx.serve import lifecycle

    path = lifecycle.run_config_path(run)
    return path if path and os.path.isabs(path) else None


def _restart_command(host: str, port: int) -> str:
    """The ``gmlx restart`` that selects the runfile of the server at
    ``host``:``port``: an explicit ``--port`` alone selects 127.0.0.1."""
    import shlex

    if host == "127.0.0.1":
        return f"gmlx restart --port {port}"
    return f"gmlx restart --host {shlex.quote(host)} --port {port}"


def _ask_local_network(a, ccfg) -> float | None:
    """Raise the macOS Local Network prompt for the app this command runs
    in, as the pairing starts, when the pairing goes over the network and
    the app needs the permission. Returns when it was raised, or None."""
    from . import localnet

    target = a.host if a.code is not None else ccfg.bind
    if target is not None and _loopback(target):
        return None
    if localnet.holder().exempt or not localnet.raise_prompt():
        return None
    return time.monotonic()


def _stay_for_prompt(asked: float) -> None:
    """Keep a failed pairing up until :data:`localnet.PROMPT_STAY_S` has
    passed since it raised the prompt: macOS may not show the prompt for
    a process that has exited. A pairing that went through had the
    permission, so it never waits."""
    from .localnet import PROMPT_STAY_S

    left = asked + PROMPT_STAY_S - time.monotonic()
    if left > 0:
        try:
            _pause(left)
        except KeyboardInterrupt:
            pass


# remove

def _cmd_remove(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=_ACTION_DESC["remove"] + ".")
    ap.add_argument("name", metavar="NAME", help="The paired Mac's name or node id.")
    a = ap.parse_args(argv)
    from .pairing import ClusterHome, PairingError

    home = ClusterHome()
    try:
        gone = home.remove_peer(a.name)
        names = [p.name for p in home.peers()]
    except (PairingError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if gone is None:
        listed = ", ".join(names) if names else "none"
        print(f"error: no paired Mac named {a.name!r} (paired: {listed})", file=sys.stderr)
        return 1
    print(f"removed {gone.name}; pair again to use it")
    return 0


# plan

def _model_arg(raw: str, config: str | None):
    """``(path, resolved model)`` of a MODEL argument: a GGUF path, or a
    model id or alias of the config. The resolved model is None for a
    path; ``(None, None)`` when it is neither."""
    import os

    from gmlx.config import load_cli_config, resolve_cli_model
    from gmlx.load.discovery import fill_families, merge_discovered

    p = os.path.expanduser(raw)
    if os.path.isfile(p) or raw.lower().endswith(".gguf") or os.sep in raw:
        return p, None
    cfg, _path = load_cli_config(config)
    if cfg is None:
        return None, None
    if raw.split("@", 1)[0] not in cfg.models and raw not in cfg.aliases:
        merge_discovered(cfg)
    fill_families(cfg)
    rm = resolve_cli_model(raw, cfg)
    if rm is None:
        return None, None
    return rm.path, rm


def _csv_items(text: str, flag: str) -> list[str]:
    """Split a comma-separated string and refuse empty strings or empty
    tokens so an accidental "" or "1,,2" never clears or shifts a pin."""
    items = [t.strip() for t in text.split(",")]
    if not items or any(not t for t in items):
        raise PinError(f"{flag}: expected a comma-separated list with no empty items, "
                       f"got {text!r}")
    return items


class PinError(ValueError):
    """Pinned Macs or cuts that no plan can take."""


def plan_pins(nodes, cuts, setting, *, flags=("--nodes", "--cuts")):
    """``(pins, policy override)`` from ``nodes`` and ``cuts`` (lists, or
    the comma-separated text of the flags), else the model's setting.
    Raises PinError for a malformed pin; ``flags`` name the two in its
    message."""
    from .identity import clean_name
    from .placement import Pins

    fn, fc = flags
    if nodes is None:
        nodes = ()
    elif isinstance(nodes, str):
        nodes = tuple(_csv_items(nodes, fn))
    else:
        nodes = tuple(nodes)
    bad = [n for n in nodes if not isinstance(n, str) or not n or clean_name(n) != n]
    if bad:
        raise PinError(f"{fn}: {bad[0]!r} is not a node name")
    if len(set(nodes)) != len(nodes):
        raise PinError(f"{fn}: a node is named twice in {list(nodes)}")
    if cuts is None:
        raw = []
    elif isinstance(cuts, str):
        raw = _csv_items(cuts, fc)
    else:
        raw = list(cuts)
    try:
        if any(isinstance(c, bool) or isinstance(c, float) for c in raw):
            raise ValueError
        cuts = tuple(int(c) for c in raw)
    except (TypeError, ValueError):
        raise PinError(f"{fc}: expected layer numbers, got {raw!r}") from None
    if any(c <= 0 for c in cuts) or any(b <= a_ for a_, b in zip(cuts, cuts[1:])):
        raise PinError(f"{fc}: layer numbers must be positive and rise, got {list(cuts)}")
    if len(nodes) == 1:
        raise PinError(f"{fn}: a split takes this Mac and at least one paired "
                       f"Mac, got only {nodes[0]}; name two or more, such as "
                       f"{fn} {nodes[0]},PEER, or drop {fn}")
    if nodes and cuts and len(cuts) != len(nodes) - 1:
        raise PinError(f"{len(nodes)} nodes take {len(nodes) - 1} cut"
                       f"{_s(len(nodes) - 1)}, got {list(cuts)}")
    if nodes or cuts:
        return Pins(nodes, cuts), "always"
    return Pins.of(setting), None


def check_pinned_nodes(pins, me: str, peers) -> list:
    """The paired Macs a plan of ``pins`` may use: every paired Mac, or the
    pinned ones. Raises PinError when this Mac is not among the pinned nodes
    or a pinned node is not paired."""
    if pins is None or not pins.nodes:
        return list(peers)
    if me not in pins.nodes:
        raise PinError(f"this Mac, {me}, must be among the pinned nodes: "
                       f"{', '.join(pins.nodes)}")
    paired = {p.name for p in peers}
    unknown = [n for n in pins.nodes if n != me and n not in paired]
    if unknown:
        raise PinError(f"{unknown[0]} is not a paired Mac")
    return [p for p in peers if p.name in pins.nodes]


def _plan_vision(path: str, rm, env=None):
    """The vision a split of the model ``rm`` keeps, as its build makes
    it under its rope options and env window ``env``, or None: no mmproj, or one no split
    covers. Raises ClusterRefusal when the pair's split cannot be built."""
    import os

    from gmlx.load.rope_scaling import override_scope

    from .errors import ClusterError, ClusterRefusal
    from .vision import splits_with, vision_split

    mmproj = getattr(rm, "mmproj", None)
    if not mmproj or not splits_with(path, str(mmproj)):
        return None
    try:
        with override_scope(getattr(rm, "rope_scaling", None)):
            return vision_split(path, str(mmproj), env)
    except ClusterError:
        raise
    except Exception as e:  # noqa: BLE001 - as the build takes it
        raise ClusterRefusal(f"the config of {os.path.basename(path)} with "
                             f"{os.path.basename(str(mmproj))} cannot be built: {e}") from None


def plan_doc(model: str, path: str, rm, ccfg, home, *, ctx=None, width=None,
             nodes=None, cuts=None, flags=("--nodes", "--cuts"), step=None,
             budget_bytes: int | None = None) -> dict:
    """The plan of the GGUF at ``path`` (named ``model``, the config's
    model ``rm`` or None), with its facts, its identity, the saved profile
    it read (``gmlx.cluster.profile``), the state of each paired Mac it
    reached and the Macs it left out. It is priced as the build prices it:
    under the model's rope options, and with the vision of its mmproj when
    a split keeps it, in the model's env window as its split's build
    holds it. ``step`` is the config's ``server.prefill_step_size``
    when planned outside the server. Raises PinError for a malformed pin,
    and ClusterError, PairingError or ValueError when the model cannot be
    planned."""
    import dataclasses
    import os

    from gmlx.config import ResolvedModel, env_for

    from . import placement
    from . import profile as profiles
    from .errors import ClusterRefusal
    from .identity import chip, file_identity, gpu_cores
    from .prepare import kept_here, split_env

    setting = getattr(rm, "cluster", None)
    # Check kept_here against the model's raw env before split_env clears
    # KV_BITS and KV_QUANT_SCHEME for pricing the split's fp16 KV.
    raw_env = env_for(rm) if isinstance(rm, ResolvedModel) else None
    env = split_env(raw_env, rm)
    rope = getattr(rm, "rope_scaling", None)
    pins, forced = plan_pins(nodes, cuts, setting, flags=flags)
    configured = (setting.split if setting is not None and setting.split else ccfg.split)
    if forced and configured == "never":
        raise ClusterRefusal(
            f"{model} is cluster: never, so no pin or split applies to it")
    policy = forced or configured
    keep_why, drop_vision = (kept_here(rm, raw_env, policy, path)
                             if policy != "never" else (None, False))
    if keep_why is not None and policy == "always" and ccfg.coordinate != "never":
        raise ClusterRefusal(
            f"cluster: always cannot split {os.path.basename(path)}: {keep_why} "
            "keeps it on one Mac; remove that setting or set cluster: auto")
    ctx = ctx or (setting.ctx if setting is not None else None)
    width = width or (setting.width if setting is not None else None)
    me = _name(ccfg)
    peers = [] if policy == "never" else check_pinned_nodes(pins, me, home.peers())
    mine = _mine(home, ccfg) if peers else None
    rows = [_peer_state(p, home, ccfg, mine) for p in peers]
    local_room = (placement.local_room_bytes(budget_bytes) if budget_bytes
                  else placement.local_room_bytes())
    offers = [placement.Offer(me, local_room, local=True,
                              node_id=home.node_id(), chip=chip(), gpu_cores=gpu_cores())]
    skipped = []
    for r in rows:
        try:
            offer = (placement.peer_offer(r["name"], r, r.get("node_id") or "") if r["up"]
                     else None)
        except ValueError as e:
            skipped.append(f"{r['name']} is left out: its STAT reply: {e}")
            continue
        if offer is None:
            skipped.append(f"{r['name']} is left out: " +
                           (f"down ({r['detail']})" if not r["up"] else "it reports no RAM"))
        else:
            offers.append(offer)
    if ccfg.coordinate == "never":
        skipped.insert(0, "this Mac does not coordinate a split (cluster.coordinate: never): "
                          "a server here loads the model as it does without a cluster")
    # Under always, an mmproj the folder scan paired whose vision does not
    # split leaves the model split without it, as its build does.
    without = policy == "always" and bool(getattr(rm, "mmproj_paired", False))
    if keep_why is not None:
        vision = None
    elif drop_vision:
        vision = None
        mmproj_name = os.path.basename(str(getattr(rm, "mmproj", "")))
        skipped.append(f"{mmproj_name} does not split with its vision; "
                       "cluster: always splits it without its mmproj")
    else:
        try:
            vision = _plan_vision(path, rm, env)
        except ClusterRefusal as e:
            if not without:
                raise
            vision = None
            skipped.append(f"{e}; cluster: always splits it without its mmproj")
    identity = file_identity(path)
    saved = profiles.load(home, identity)
    objective = placement.objective_of(setting, ccfg, env, step=step)
    plan_policy = "never" if keep_why is not None else policy

    def planned(vision):
        priced = placement.price_for(path, ctx=ctx, width=width, env=env, vision=vision,
                                     rope=rope)
        timed = profiles.planner_profile(saved, offers, priced.costs, objective["chunk"],
                                         transport_for=ccfg.transport_for)
        plan = placement.plan_priced(priced, offers, policy=plan_policy, pins=pins,
                                     profile=timed, **objective)
        if keep_why is not None:
            plan = dataclasses.replace(plan, reasons=(f"{keep_why} keeps it on one Mac",))
        return priced, timed, plan

    priced, timed, plan = planned(vision)
    if vision is not None and without and not (plan.kind == placement.KIND_SPLIT
                                               and plan.fits):
        why = "; ".join(plan.reasons) or "no split fits"
        skipped.append(f"it does not split with the vision of "
                       f"{os.path.basename(vision.mmproj)} ({why}); cluster: always splits "
                       "it without its mmproj")
        priced, timed, plan = planned(None)
    return {"model": model, **priced.facts, "path": path, "identity": identity,
            "profile": str(profiles.path_for(home, identity)) if saved else None,
            "profile_unused": _unused(saved, timed, plan),
            "policy": policy, "plan": plan.to_json(), "peers": rows, "skipped": skipped}


def _unused(saved, timed, plan) -> str | None:
    """Why the plan did not read the saved profile, or None."""
    from .placement import KIND_SPLIT

    if saved is None:
        return None
    if timed is None or timed.source == "chip estimates":
        return "it times none of these Macs by their node ids"
    if plan.kind != KIND_SPLIT:
        return "the model stays on this Mac"
    if plan.est_token_s is None:
        return "it does not time every Mac a split here could use"
    return None


def _print_plan(doc: dict) -> None:
    from .segment import _ranges

    plan = doc["plan"]
    if doc.get("n_layers"):
        legal = _ranges(doc.get("cuts") or ())
        print(f"{doc['path']}: {doc.get('model_type')}, {doc['n_layers']} layers, "
              f"legal cuts {legal}")
    if plan["kind"] == "split":
        head = (f"split over {len(plan['nodes'])} Macs" if plan["fits"] else
                "the pinned split does not fit")
    else:
        head = "stays on this Mac" + ("" if plan["fits"] else ", and does not fit it")
    fit_ctx = plan.get("fit_ctx")
    if fit_ctx is not None and fit_ctx < plan["ctx"]:
        head += f" (fits up to {fit_ctx} tokens)"
    print(f"plan at {plan['ctx']} tokens x {plan['width']}: {head}")
    for p in plan["placements"]:
        span = (f"layer {p['start']}" if p["end"] - p["start"] == 1 else
                f"layers {p['start']}-{p['end'] - 1}")
        room = f"{p['room_bytes'] / 1e9:.1f} GB" + (" (estimated)" if p["room_estimated"] else "")
        role = (" (requests, embed/head)"
                if plan["kind"] == "split" and p.get("coordinator") else "")
        print(f"  {p['node']:<16} {span:<16} weights {p['weight_bytes'] / 1e9:.1f} GB, "
              f"KV {p['kv_bytes'] / 1e9:.1f} GB, needs {p['need_bytes'] / 1e9:.1f} GB "
              f"of {room}{role}")
    if plan["est_token_s"] is not None:
        print(f"estimated token time {plan['est_token_s'] * 1e3:.1f} ms")
    if doc.get("profile"):
        unused = doc.get("profile_unused")
        print(f"profile {doc['profile']}" + (f" (not used: {unused})" if unused else ""))
    print("why:")
    for line in doc["skipped"] + plan["reasons"]:
        print(f"  - {line}")


def explicit_budget_bytes(cfg=None) -> int | None:
    """Explicitly configured residency budget (``server.budget_gb`` or
    ``MLX_VLM_RESIDENT_BUDGET_GB``), or None when unconfigured."""
    import os

    budget_gb = getattr(cfg, "budget_gb", None) if cfg is not None else None
    if budget_gb:
        return int(float(budget_gb) * 1024**3)
    raw = os.environ.get("MLX_VLM_RESIDENT_BUDGET_GB", "").strip()
    if raw:
        try:
            v = float(raw)
            if v > 0:
                return int(v * 1024**3)
        except ValueError:
            pass
    return None


def _cmd_plan(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=_ACTION_DESC["plan"] + ".")
    ap.add_argument("model", metavar="MODEL", help="A GGUF, or a model id of the config.")
    ap.add_argument("--ctx", type=int, default=None, metavar="N",
                    help="Context length to reserve KV for (default: the model's "
                         "cluster.ctx, else its context).")
    ap.add_argument("--width", type=int, default=None, metavar="N",
                    help="Requests at once to reserve KV for (default: the model's "
                         "cluster.width, else 1).")
    ap.add_argument("--nodes", default=None, metavar="A,B",
                    help="Pin the Macs in layer order (this Mac at any position and at "
                         "least one paired Mac), and plan a split even when the model "
                         "fits here.")
    ap.add_argument("--cuts", default=None, metavar="40,62",
                    help="Pin the layer each Mac after the first starts at, and plan a "
                         "split even when the model fits here.")
    ap.add_argument("--json", action="store_true", help="Print the plan as JSON.")
    _add_config(ap)
    a = ap.parse_args(argv)
    import os

    from gmlx.config import ConfigError

    from .errors import ClusterError
    from .pairing import ClusterHome, PairingError

    if a.ctx is not None and a.ctx < 1:
        print(f"error: --ctx must be >= 1 (got {a.ctx}); pass a positive token count",
              file=sys.stderr)
        return 2
    if a.width is not None and a.width < 1:
        print(f"error: --width must be >= 1 (got {a.width}); pass a positive request count",
              file=sys.stderr)
        return 2
    _cfg, ccfg = _settings(a.config)
    try:
        path, rm = _model_arg(a.model, a.config)
        plan_pins(a.nodes, a.cuts, getattr(rm, "cluster", None))
    except (ConfigError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if path is None or not os.path.isfile(path):
        print(f"error: {a.model!r} is neither a GGUF nor a model of the config",
              file=sys.stderr)
        return 1
    budget_bytes = explicit_budget_bytes(_cfg)
    try:
        doc = plan_doc(a.model, path, rm, ccfg, ClusterHome(), ctx=a.ctx,
                       width=a.width, nodes=a.nodes, cuts=a.cuts,
                       step=getattr(_cfg, "prefill_step_size", None),
                       budget_bytes=budget_bytes)
    except PinError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (ClusterError, PairingError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(doc, indent=2))
    else:
        _print_plan(doc)
    return 0


# bench

def _rising(text: str, flag: str) -> tuple:
    """A comma-separated list of positive rising layer or token counts."""
    raw = _csv_items(text, flag)
    try:
        vals = tuple(int(t) for t in raw)
    except ValueError:
        raise PinError(f"{flag}: expected numbers, got {text!r}") from None
    if not vals or any(v <= 0 for v in vals) or any(b <= a for a, b in zip(vals, vals[1:])):
        raise PinError(f"{flag}: expected positive rising numbers, got {text!r}")
    return vals


def _server(a, cfg) -> tuple[str, str | None]:
    """The base URL and API key of the server the bench measures."""
    import os

    key = a.api_key or os.environ.get("GMLX_API_KEY")
    if a.url:
        root = a.url.rstrip("/")
        return (root[:-len("/v1")] if root.endswith("/v1") else root), key
    if cfg is not None and a.config:
        host, port = cfg.host, cfg.port
        key = key or getattr(cfg, "api_key", None)
    else:
        from gmlx.serve import lifecycle

        host, port = lifecycle.auto_target(None, None)
        key = key or _run_api_key(host, port) or getattr(cfg, "api_key", None)
    host = _asked_at(host)
    return f"http://{f'[{host}]' if ':' in host else host}:{port}", key


def _print_bench(doc: dict) -> None:
    rows = [("arm", "TTFT s", "prefill tok/s", "decode tok/s")]
    for key, r in doc["results"].items():
        def med(field, fmt):
            v = r[field]["median"]
            return "-" if v is None else format(v, fmt)
        rows.append((key, med("ttft_s", ".3f"), med("prefill_tok_s", ".1f"),
                     med("decode_tok_s", ".1f")))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    for key, r in doc["results"].items():
        if r.get("error"):
            print(f"{key}: {r['error']}")
        elif r.get("failed"):
            print(f"{key}: {r['failed']} of {len(r['requests'])} requests failed and are "
                  "left out")
    for s in doc["meta"]["skipped"]:
        print(f"left out {s['cuts']}: {s['why']}")
    for name, best in doc["meta"]["best"].items():
        print(f"best {name}: {best['arm']}")
    if doc["meta"]["profile"]:
        print(f"profile {doc['meta']['profile']}")


def _cmd_bench(argv, prog: str) -> int:
    from .bench import DEFAULT_STEPS, RESTORE_WAIT_S, SWEEPS

    ap = argparse.ArgumentParser(
        prog=prog, description=_ACTION_DESC["bench"] + ". Each arm pins a placement and "
        "loads the model there, which may unload other models no request is using.")
    ap.add_argument("model", metavar="MODEL", help="A model id of the running server's config.")
    ap.add_argument("--sweep", choices=SWEEPS, default="cuts",
                    help="cuts: one arm per cut list; prefill-step: one arm per prompt length "
                         "of --steps, at one placement (default: cuts).")
    ap.add_argument("--cuts", action="append", default=None, metavar="LIST",
                    help="The cuts of one arm, such as 40 or 30,60; repeat the flag for more "
                         "arms. Default: the planner's cut and up to 5 more that fit, over "
                         "this Mac and one paired Mac. With --sweep prefill-step, the "
                         "placement each step runs at.")
    ap.add_argument("--steps", default=None, metavar="LIST",
                    help="The prompt tokens of each arm of --sweep prefill-step (default: "
                         f"{','.join(map(str, DEFAULT_STEPS))}). A prompt no longer than the "
                         "server's prefill_step_size is one prefill chunk; measuring chunks "
                         "above it needs a server started with a larger "
                         "server.prefill_step_size.")
    ap.add_argument("--prompt-tokens", type=int, default=512, metavar="N",
                    help="About how many tokens each prompt of a cut sweep has (default: 512).")
    ap.add_argument("--max-tokens", type=int, default=64, metavar="N",
                    help="Most tokens each request generates (default: 64). A request may "
                         "end sooner at the end of its text unless the server runs with "
                         "--ignore-eos; each request's count is in the results.")
    ap.add_argument("--repeat", type=int, default=3, metavar="N",
                    help="Timed requests per arm, and status checks for the round trips "
                         "(default: 3).")
    ap.add_argument("--out", default=None, metavar="FILE",
                    help="Write the results to FILE as JSON.")
    ap.add_argument("--save-profile", action="store_true",
                    help="Save the measured times as the model's profile, which the "
                         "planner reads at its next load.")
    ap.add_argument("--url", default=None, metavar="URL",
                    help="The server's base URL (default: the running server, else the "
                         "config's host and port).")
    ap.add_argument("--api-key", default=None, metavar="KEY",
                    help="The server's API key (default: GMLX_API_KEY, else the config's "
                         "when --url is not set). A key on the command line shows in the "
                         "process list; prefer GMLX_API_KEY.")
    ap.add_argument("--restore-wait", type=float, default=RESTORE_WAIT_S, metavar="S",
                    help="Seconds to send a pin again while the model is still in use, "
                         f"for each arm and to put the old pin back (default: "
                         f"{RESTORE_WAIT_S:g}).")
    _add_config(ap, "Config whose host, port and API key find the server (default: the "
                    "running server, else the bare-start search path).")
    a = ap.parse_args(argv)
    try:
        cuts = tuple(_rising(c, "--cuts") for c in a.cuts or ())
        steps = _rising(a.steps, "--steps") if a.steps is not None else ()
        for flag, v in (("--prompt-tokens", a.prompt_tokens), ("--max-tokens", a.max_tokens),
                        ("--repeat", a.repeat)):
            if v < 1:
                raise PinError(f"{flag}: expected a positive number, got {v}")
        if not 0 <= a.restore_wait < float("inf"):
            raise PinError(f"--restore-wait: expected seconds of 0 or more, got "
                           f"{a.restore_wait:g}")
        if a.sweep == "prefill-step" and len(cuts) > 1:
            raise PinError("--sweep prefill-step runs at one placement: give --cuts once")
    except PinError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    cfg, _ccfg = _settings(a.config)
    from . import profile as profiles
    from .bench import Api, BenchError, bench, profile_doc
    from .identity import chip
    from .pairing import ClusterHome, PairingError

    root, key = _server(a, cfg)
    api = Api(root, key)
    try:
        doc = bench(api, a.model, sweep=a.sweep, cuts=cuts, steps=steps,
                    prompt_tokens=a.prompt_tokens, max_tokens=a.max_tokens, repeat=a.repeat,
                    restore_wait=a.restore_wait, log=lambda line: print(line, file=sys.stderr))
    except KeyboardInterrupt:
        return 130
    except (BenchError, PairingError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    rc = 0 if doc["meta"].get("restore") == "done" else 1
    if a.save_profile:
        try:
            home = ClusterHome()
            identity = doc["models"][0]["identity"]
            if doc["meta"]["node_id"] != home.node_id():
                raise BenchError(f"the server at {root} is another Mac, "
                                 f"{doc['meta']['node']}; run the bench on the Mac that "
                                 "serves to save its profile")
            if not identity:
                raise BenchError("the server could not read the model's file, so its profile "
                                 "has no name to be saved under")
            pdoc = profile_doc(doc, chip=chip())
            nodes_doc = pdoc.get("nodes") or {}
            # planner_profile skips nodes without decode_layer_s, so saving a
            # prefill-only run (for example --max-tokens 1) would invalidate
            # an existing valid profile on disk.
            if not any(isinstance(n, dict) and n.get("decode_layer_s") is not None
                       for n in nodes_doc.values()):
                raise BenchError("no arm succeeded with decode node measurements, so the "
                                 "existing profile was left unchanged")
            peer_ids = {
                name: row["node_id"]
                for name, row in (doc["meta"].get("links") or {}).items()
                if isinstance(row, dict) and row.get("node_id")
            }
            doc["meta"]["profile"] = str(
                profiles.save_bench(home, identity, pdoc, peer_ids=peer_ids)
            )
        except (BenchError, PairingError, OSError, ValueError) as e:
            print(f"error: the profile was not saved: {e}", file=sys.stderr)
            rc = 1
    if a.out:
        import contextlib
        import os
        import secrets

        out_path = os.path.expanduser(a.out)
        parent = os.path.dirname(os.path.abspath(out_path)) or "."
        base = os.path.basename(out_path)
        tmp = os.path.join(parent, f".{base}.{os.getpid()}.{secrets.token_hex(6)}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        created = False
        try:
            payload = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
            fd = os.open(tmp, flags, 0o600)
            created = True
            try:
                view = memoryview(payload)
                while view:
                    n = os.write(fd, view)
                    view = view[n:]
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, out_path)
            created = False
        except OSError as e:
            print(f"error: {out_path} was not written: {e}", file=sys.stderr)
            rc = 1
        finally:
            if created:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
    _print_bench(doc)
    return rc


# push

def push_peer(peers, name: str | None):
    """The paired Mac a push goes to: the one ``name`` names, by name or
    node id, else the only one. Raises ValueError naming the choices."""
    if name is not None:
        peer = next((p for p in peers if name in (p.name, p.node_id)), None)
        if peer is None:
            listed = ", ".join(p.name for p in peers) or "none"
            raise ValueError(f"no paired Mac named {name!r} (paired: {listed})")
        return peer
    if not peers:
        raise ValueError("no Mac is paired; run `gmlx cluster pair` first")
    if len(peers) > 1:
        raise ValueError(f"{len(peers)} Macs are paired ({', '.join(p.name for p in peers)}); "
                         "name one with --to")
    return peers[0]


def _size(n) -> str:
    from .push import size_text

    return size_text(n)


class _Progress:
    """How much a push has sent, on one line of stderr rewritten at most
    once a second; nothing when stderr is no terminal."""

    def __init__(self, name: str):
        self.name = name
        self.tty = sys.stderr.isatty()
        self.last = -1.0
        self.shown = False

    def __call__(self, sent: int, total: int) -> None:
        now = time.monotonic()
        if not self.tty or (now - self.last < 1.0 and sent < total):
            return
        self.last, self.shown = now, True
        print(f"\r{self.name}: {_size(sent)} of {_size(total)} sent", end="",
              file=sys.stderr, flush=True)

    def done(self) -> None:
        if self.shown:
            print(file=sys.stderr)
            self.shown = False


def _cmd_push(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(
        prog=prog, description=_ACTION_DESC["push"] + ". The other Mac takes it while a gmlx "
        "server runs there, into its cluster.push_dir, and a push that stopped resumes.")
    ap.add_argument("model", metavar="MODEL",
                    help="A GGUF, or a model id of the config. A split GGUF sends each shard.")
    ap.add_argument("--to", default=None, metavar="NAME",
                    help="The paired Mac to copy it to (default: the only paired Mac).")
    ap.add_argument("--verify-only", action="store_true",
                    help="Say whether that Mac holds the GGUF, with the same identity, or has "
                         "free space for it, and send nothing.")
    _add_config(ap)
    a = ap.parse_args(argv)
    import os

    from gmlx.config import ConfigError

    from .errors import ClusterError, ClusterRemoteError
    from .identity import shown
    from .link import Timeouts, open_link
    from .pairing import ClusterHome, PairingError
    from .push import send
    from .transport import TcpTransport

    _cfg, ccfg = _settings(a.config)
    try:
        path, _rm = _model_arg(a.model, a.config)
    except (ConfigError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if path is None or not os.path.isfile(path):
        print(f"error: {a.model!r} is neither a GGUF nor a model of the config",
              file=sys.stderr)
        return 1
    home = ClusterHome()
    try:
        peer = push_peer(home.peers(), a.to)
    except (PairingError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not peer.host or not peer.port:
        print(f"error: {peer.name} has no address on record; pair again", file=sys.stderr)
        return 1
    name = os.path.basename(path)
    try:
        mine = _mine(home, ccfg)
    except (PairingError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        link = open_link(TcpTransport(), peer.host, peer.port, peer=peer,
                         mine=mine, timeouts=Timeouts.from_cfg(ccfg))
    except (ClusterError, OSError) as e:
        print(f"error: {_said(e)}", file=sys.stderr)
        if _unanswered(e, peer.host):
            print(_local_network_hint(), file=sys.stderr)
        elif not isinstance(e, ClusterRemoteError):
            print(f"hint: {peer.name} takes a push while a gmlx server runs there with the "
                  "cluster on", file=sys.stderr)
        return 1
    progress = _Progress(name)
    try:
        got = send(link, path, check=a.verify_only, on_progress=progress)
    except KeyboardInterrupt:
        progress.done()
        link.close("interrupted")
        print("interrupted; run the same command again to resume", file=sys.stderr)
        return 130
    except (ClusterError, OSError, ValueError) as e:
        progress.done()
        print(f"error: {_said(e)}", file=sys.stderr)
        return 1
    finally:
        link.bye()
    progress.done()
    resumed = got["resumed"]
    if got["have"]:
        where = ("another of its model folders" if got.get("in") == "models"
                 else "its push folder")
        print(f"{peer.name} holds {name} already, in {where}; nothing was sent")
        return 0
    if a.verify_only:
        print(f"{peer.name} does not hold {name}"
              + (f"; a push resumes {_size(resumed)} in" if resumed else ""))
        need, others, free, reserve = (_count(got.get(k)) for k in
                                       ("need", "others", "free", "reserve"))
        others = others or 0
        if None not in (need, free, reserve) and need + others + reserve > free:
            print(f"{peer.name} has {_size(free)} free in {shown(got.get('folder'))}, short of "
                  f"the {_size(need + others + reserve)} a push needs with "
                  "cluster.push_reserve_gb there"
                  + (f", {_size(others)} of it for the other pushes to that disk"
                     if others else ""))
        return 1
    print(f"sent {name} to {peer.name}: {_size(got['sent'])}"
          + (f", after {_size(resumed)} kept from an earlier push" if resumed else "")
          + f"; it is in the push folder of {peer.name}")
    return 0


HANDLERS = {"status": _cmd_status, "pair": _cmd_pair, "remove": _cmd_remove, "plan": _cmd_plan,
            "bench": _cmd_bench, "push": _cmd_push}


def _print_help(prog: str) -> None:
    lines = [f"usage: {prog} <action> [options]", "",
             "pair Macs on a Thunderbolt cable so one model can run across them.", "",
             "actions:"]
    for act in ACTIONS:
        lines.append(f"  {act:<8} {_ACTION_DESC[act]}")
    lines += ["", f"run `{prog} <action> --help` for an action's options."]
    print("\n".join(lines))


def cmd_cluster(argv: list[str], prog: str = "gmlx cluster") -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        _print_help(prog)
        return 0
    action, rest = argv[0], argv[1:]
    if action not in HANDLERS:
        print(f"error: unknown action {action!r}; one of {', '.join(ACTIONS)}",
              file=sys.stderr)
        return 2
    return HANDLERS[action](rest, prog=f"{prog} {action}")
