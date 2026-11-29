"""``gmlx cluster``: pair Macs, show them, remove them, and plan a split."""
from __future__ import annotations

import argparse
import json
import sys
import time

from gmlx.textfmt import plural_s as _s

ACTIONS = ("status", "pair", "remove")
_ACTION_DESC = {
    "status": "show this Mac's cluster settings and its paired Macs",
    "pair": "print a pairing code, or pair with the Mac that printed one",
    "remove": "forget a paired Mac",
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


def _name(ccfg) -> str:
    from .identity import default_name

    return ccfg.name or default_name()


def _mine(home, ccfg) -> dict:
    from .identity import node_info

    return {**node_info(home.node_id(), _name(ccfg)), "port": ccfg.port}


def _gb(n) -> str:
    return f"{n / 2**30:.0f} GB" if n else "unknown RAM"


def _add_config(ap) -> None:
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Config whose cluster block to use (default: the bare-start "
                         "search path).")


# status

def _peer_state(peer, home, ccfg, mine) -> dict:
    from .errors import ClusterError
    from .link import Timeouts, open_link
    from .transport import TcpTransport

    row = {"name": peer.name, "node_id": peer.node_id, "host": peer.host,
           "port": peer.port, "up": False, "detail": ""}
    if not peer.host or not peer.port:
        row["detail"] = "no address on record; pair again"
        return row
    try:
        link = open_link(TcpTransport(), peer.host, peer.port, peer=peer, mine=mine,
                         timeouts=Timeouts.from_cfg(ccfg))
    except ClusterError as e:
        row["detail"] = str(e)
        return row
    try:
        rtt = link.ping()
        stat = link.stat().meta or {}
        row.update(up=True, rtt_ms=round(rtt * 1e3, 2), chip=stat.get("chip"),
                   ram=stat.get("ram"), gmlx=stat.get("gmlx"),
                   offer_bytes=stat.get("offer_bytes"))
    except ClusterError as e:
        row["detail"] = str(e)
    finally:
        link.bye()
    return row


def _cmd_status(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=_ACTION_DESC["status"] + ".")
    _add_config(ap)
    ap.add_argument("--json", action="store_true", help="Print the status as JSON.")
    ap.add_argument("--offline", action="store_true",
                    help="Read this Mac's records only; do not connect to the peers.")
    a = ap.parse_args(argv)
    from . import enabled, off_by_env
    from .discovery import interface_addrs, thunderbolt_bridge
    from .pairing import ClusterHome, PairingError

    _cfg, ccfg = _settings(a.config)
    home = ClusterHome()
    try:
        peers = home.peers()
    except PairingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    bridge = thunderbolt_bridge()
    baddrs = interface_addrs(bridge) if bridge else None
    on = enabled(ccfg, home)
    why = ("GMLX_CLUSTER=0" if off_by_env() else
           "cluster.enabled" if ccfg.enabled is not None else
           "a peer is paired" if peers else "no peer is paired")
    mine = _mine(home, ccfg) if peers and not a.offline else None
    rows = [_peer_state(p, home, ccfg, mine) if mine else
            {"name": p.name, "node_id": p.node_id, "host": p.host, "port": p.port,
             "up": None, "detail": "not checked"} for p in peers]
    doc = {"name": _name(ccfg), "node_id": home.node_id(), "enabled": on, "reason": why,
           "port": ccfg.port, "bind": ccfg.bind, "bridge": bridge,
           "bridge_up": bool(baddrs and baddrs.up),
           "bridge_addresses": list((baddrs.ipv4 + baddrs.ipv6_link_local) if baddrs else ()),
           "peers": rows}
    if a.json:
        print(json.dumps(doc, indent=2))
        return 0
    print(f"{doc['name']} ({doc['node_id'][:8]}): cluster {'on' if on else 'off'}, "
          f"{why}; port {ccfg.port}, bind {ccfg.bind}")
    if bridge:
        addrs = ", ".join(doc["bridge_addresses"]) or "no address"
        print(f"Thunderbolt bridge {bridge}: {'up' if doc['bridge_up'] else 'down'}, {addrs}")
    else:
        print("Thunderbolt bridge: none on this Mac")
    if not rows:
        print("No paired Macs. Run `gmlx cluster pair` here and `gmlx cluster pair CODE` "
              "on the other Mac.")
        return 0
    print(f"{len(rows)} paired Mac{_s(len(rows))}:")
    for r in rows:
        where = f"{r['host']}:{r['port']}" if r["host"] else "no address"
        if r["up"]:
            state = (f"up, {r['rtt_ms']:.2f} ms, {r.get('chip') or 'unknown chip'}, "
                     f"{_gb(r.get('ram'))}, gmlx {r.get('gmlx')}")
        elif r["up"] is None:
            state = r["detail"]
        else:
            state = f"down: {r['detail']}"
        print(f"  {r['name']:<16} {where:<28} {state}")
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
    waiting = []
    for inst in discovery.browse(bridge, seconds):
        r = discovery.resolve(inst, bridge, seconds)
        if r is not None and r.txt.get("pairing") == "1":
            waiting.append(r)
    if not waiting:
        print("error: no Mac waiting to pair was found on the Thunderbolt bridge; run "
              "`gmlx cluster pair` on the other Mac, or pass --host with the address it "
              "printed", file=sys.stderr)
        return None
    if len(waiting) > 1:
        names = ", ".join(r.instance for r in waiting)
        print(f"error: {len(waiting)} Macs are waiting to pair ({names}); pass --host",
              file=sys.stderr)
        return None
    r = waiting[0]
    addrs = discovery.addresses(r.host, bridge, seconds)
    v4 = [x.address for x in addrs if ":" not in x.address]
    v6 = [x.address for x in addrs if ":" in x.address and "%" in x.address]
    if not (v4 or v6):
        print(f"error: {r.instance} was found but its address did not resolve; pass "
              "--host with the address it printed", file=sys.stderr)
        return None
    return (v4 or v6)[0], r.port


def _join(a, home, ccfg) -> int:
    from .errors import ClusterError
    from .identity import clean_name
    from .link import pair_with
    from .pairing import PairingError, PeerRecord, normalize_code
    from .transport import TcpTransport

    try:
        code = normalize_code(a.code)
    except PairingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.host:
        host, port = a.host, a.port or ccfg.port
    else:
        found = _find_waiting()
        if found is None:
            return 1
        host, port = found
        port = a.port or port
    try:
        key, theirs = pair_with(TcpTransport(), host, port, code, mine=_mine(home, ccfg))
    except ClusterError as e:
        print(f"error: pairing with {host}:{port} failed: {e}", file=sys.stderr)
        return 1
    rec = home.add_peer(PeerRecord(
        node_id=theirs["node_id"],
        name=clean_name(a.name or theirs.get("name") or "") or "peer", key=key.hex(),
        host=host, port=int(theirs.get("port") or port), paired_at=time.time()))
    print(f"paired with {rec.name} ({theirs.get('chip') or 'unknown chip'}, "
          f"{_gb(theirs.get('ram'))}) at {host}:{rec.port}")
    return 0


def _wait(a, home, ccfg) -> int:
    from . import discovery
    from .listener import Listener
    from .pairing import PAIR_WINDOW_S, new_code, pair_key

    code = new_code()
    expires = time.time() + PAIR_WINDOW_S
    key = pair_key(code, home.node_id())
    name = _name(ccfg)
    port = ccfg.port if a.port is None else a.port
    lst = Listener(home, name=name, port=port, bind=ccfg.bind)
    before = {p.node_id for p in home.peers()}
    started = lst.start()
    adv = None
    if started and ccfg.discover:
        bridge = discovery.thunderbolt_bridge() if ccfg.bind == "thunderbolt" else None
        if bridge:
            adv = discovery.advertise(name, lst.port, bridge,
                                      {"node": home.node_id(), "pairing": "1",
                                       "proto": "1"})
    if not started:
        # A running listener on this Mac holds the port; hand it the pairing.
        home.write_pending(key, expires, name=a.name)
    print(f"pairing code: {code}")
    print(f"On the other Mac, run: gmlx cluster pair {code}")
    if started:
        addrs = ", ".join(h for h in lst.addresses if h != "127.0.0.1")
        if addrs:
            print(f"If it does not find this Mac, add: --host {addrs.split(', ')[0]} "
                  f"--port {lst.port}   (this Mac: {addrs})")
    print(f"Waiting {PAIR_WINDOW_S / 60:.0f} minutes. Ctrl-C stops.", flush=True)
    lst.expect_pairing(key, expires, name=a.name)
    rec = None
    try:
        while time.time() < expires:
            if started:
                if lst.paired.wait(timeout=0.5):
                    rec = lst.paired_record
                    break
            else:
                time.sleep(0.5)
                new = [p for p in home.peers() if p.node_id not in before]
                if new:
                    rec = new[-1]
                    break
    except KeyboardInterrupt:
        print("stopped; no Mac was paired", file=sys.stderr)
        return 130
    finally:
        if adv is not None:
            adv.stop()
        lst.stop()
        if not started:
            home.clear_pending()
    if rec is None:
        print("error: the pairing code expired; run `gmlx cluster pair` again",
              file=sys.stderr)
        return 1
    print(f"paired with {rec.name}" + (f" at {rec.host}" if rec.host else ""))
    return 0


def _cmd_pair(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(
        prog=prog, description="Without CODE, print a pairing code and wait for the other "
                               "Mac. With CODE, pair with the Mac that printed it.")
    ap.add_argument("code", nargs="?", default=None, metavar="CODE",
                    help="The code `gmlx cluster pair` printed on the other Mac.")
    ap.add_argument("--host", default=None, metavar="HOST",
                    help="The other Mac's address, when discovery on the Thunderbolt "
                         "bridge does not find it.")
    ap.add_argument("--port", type=int, default=None, metavar="N",
                    help="The cluster port: the other Mac's with CODE, this Mac's without "
                         "(default: cluster.port).")
    ap.add_argument("--name", default=None, metavar="NAME",
                    help="The name this Mac keeps for the other Mac (default: the name it "
                         "reports).")
    _add_config(ap)
    a = ap.parse_args(argv)
    from .pairing import ClusterHome, PairingError

    _cfg, ccfg = _settings(a.config)
    home = ClusterHome()
    try:
        return _join(a, home, ccfg) if a.code else _wait(a, home, ccfg)
    except PairingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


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
    except PairingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if gone is None:
        listed = ", ".join(names) if names else "none"
        print(f"error: no paired Mac named {a.name!r} (paired: {listed})", file=sys.stderr)
        return 1
    print(f"removed {gone.name}; pair again to use it")
    return 0


HANDLERS = {"status": _cmd_status, "pair": _cmd_pair, "remove": _cmd_remove}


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
