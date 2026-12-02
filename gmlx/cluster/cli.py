"""``gmlx cluster``: pair Macs, show them, remove them, plan a split, and
copy a GGUF to one."""
from __future__ import annotations

import argparse
import json
import sys
import time

from gmlx.textfmt import plural_s as _s

ACTIONS = ("status", "pair", "remove", "plan", "push")
_ACTION_DESC = {
    "status": "show this Mac's cluster settings and its paired Macs",
    "pair": "print a pairing code, or pair with the Mac that printed one",
    "remove": "forget a paired Mac",
    "plan": "show which layers of a model go to which Mac, and why",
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


def _name(ccfg) -> str:
    from .identity import default_name

    return ccfg.name or default_name()


def _mine(home, ccfg) -> dict:
    from .identity import node_info

    return {**node_info(home.node_id(), _name(ccfg)), "port": ccfg.port}


def _gb(n) -> str:
    ok = isinstance(n, int) and not isinstance(n, bool) and n > 0
    return f"{n / 2**30:.0f} GB" if ok else "unknown RAM"


def _count(v) -> int | None:
    """A byte count from a peer's STAT, or None."""
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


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
    import ipaddress

    text = str(host).strip()
    text = (text[1:-1] if text.startswith("[") and text.endswith("]") else text)
    text = text.split("%", 1)[0].lower()
    if text.rstrip(".") in ("loopback", "localhost", "lo0"):
        return True
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def _link_local(host: str | None) -> bool:
    """Whether ``host`` is an IPv6 fe80::/10 or IPv4 169.254/16 address."""
    import ipaddress

    try:
        return ipaddress.ip_address(str(host).split("%", 1)[0]).is_link_local
    except ValueError:
        return False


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
        row["detail"] = _said(e)
        if _unanswered(e, peer.host):
            row["hint"] = _local_network_hint()
        return row
    try:
        rtt = link.ping()
        stat = link.stat().meta or {}
        row.update(up=True, rtt_ms=round(rtt * 1e3, 2), chip=_text(stat.get("chip")),
                   ram=_count(stat.get("ram")), gmlx=_text(stat.get("gmlx")),
                   offer_bytes=_count(stat.get("offer_bytes")),
                   coordinate=_text(stat.get("coordinate")))
    except ClusterError as e:
        row["detail"] = _said(e)
    finally:
        link.bye()
    return row


def status_doc(ccfg, home, *, check: bool = True, push_dir: str | None = None) -> dict:
    """This Mac's cluster settings, its Thunderbolt Bridge and each paired
    Mac, reached for its state when ``check``, and the part files of the
    pushes to ``push_dir`` that did not finish. Raises PairingError for a
    pairing store that cannot be read."""
    from . import enabled, off_by_env
    from .discovery import interface_addrs, thunderbolt_bridge
    from .push import unfinished

    peers = home.peers()
    bridge = thunderbolt_bridge()
    baddrs = interface_addrs(bridge) if bridge else None
    on = enabled(ccfg, home)
    why = ("GMLX_CLUSTER=0" if off_by_env() else
           "cluster.enabled" if ccfg.enabled is not None else
           "a peer is paired" if peers else "no peer is paired")
    mine = _mine(home, ccfg) if peers and check else None
    rows = [_peer_state(p, home, ccfg, mine) if mine else
            {"name": p.name, "node_id": p.node_id, "host": p.host, "port": p.port,
             "up": None, "detail": "not checked"} for p in peers]
    return {"name": _name(ccfg), "node_id": home.node_id(), "enabled": on, "reason": why,
            "port": ccfg.port, "bind": ccfg.bind, "coordinate": ccfg.coordinate,
            "bridge": bridge,
            "bridge_up": bool(baddrs and baddrs.up),
            "bridge_addresses": list((baddrs.ipv4 + baddrs.ipv6_link_local) if baddrs
                                     else ()),
            "peers": rows, "unfinished_pushes": unfinished(push_dir)}


def _cmd_status(argv, prog: str) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=_ACTION_DESC["status"] + ".")
    _add_config(ap)
    ap.add_argument("--json", action="store_true", help="Print the status as JSON.")
    ap.add_argument("--offline", action="store_true",
                    help="Read this Mac's records only; do not connect to the peers.")
    a = ap.parse_args(argv)
    from .pairing import ClusterHome, PairingError
    from .push import push_folder, size_text

    cfg, ccfg = _settings(a.config)
    try:
        doc = status_doc(ccfg, ClusterHome(), check=not a.offline,
                         push_dir=push_folder(cfg) if cfg is not None else None)
    except PairingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    on, why, rows, bridge = doc["enabled"], doc["reason"], doc["peers"], doc["bridge"]
    if a.json:
        print(json.dumps(doc, indent=2))
        return 0
    print(f"{doc['name']} ({doc['node_id'][:8]}): cluster {'on' if on else 'off'}, "
          f"{why}; port {ccfg.port}, bind {ccfg.bind}"
          + ("; coordinates no split (cluster.coordinate: never)"
             if ccfg.coordinate == "never" else ""))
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
    if not rows:
        print("No paired Macs. Run `gmlx cluster pair` here and `gmlx cluster pair CODE` "
              "on the other Mac.")
        return 0
    print(f"{len(rows)} paired Mac{_s(len(rows))}:")
    for r in rows:
        where = f"{r['host']}:{r['port']}" if r["host"] else "no address"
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
    waiting = []
    for inst in discovery.browse(bridge, seconds):
        r = discovery.resolve(inst, bridge, seconds)
        if r is not None and r.txt.get("pairing") == "1":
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
    from .transport import TcpTransport

    try:
        code = normalize_code(a.code)
        alias = _node_name(a.name, "--name")
    except (PairingError, ValueError) as e:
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
        print(f"error: pairing with {host}:{port} failed: {_said(e)}", file=sys.stderr)
        if _unanswered(e, host):
            print(_local_network_hint(), file=sys.stderr)
        return 1
    try:
        rec = home.add_peer(PeerRecord(
            node_id=theirs["node_id"],
            name=alias or clean_name(peer_text(theirs.get("name"))) or "peer", key=key.hex(),
            host=host, port=port_of(theirs.get("port")) or port, paired_at=time.time()))
    except (PairingError, OSError) as e:
        print(f"error: the other Mac stored the pairing and this one could not ({e}); "
              "fix that, run `gmlx cluster remove` on the other Mac, and pair again",
              file=sys.stderr)
        return 1
    print(f"paired with {rec.name} ({theirs.get('chip') or 'unknown chip'}, "
          f"{_gb(theirs.get('ram'))}) at {host}:{rec.port}")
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


def _offer(lst, home, ccfg, name: str):
    """Print where this Mac waits, and advertise it on the bridge when
    discovery is on; returns the advert, or None."""
    from . import discovery

    adv = None
    if ccfg.discover:
        bridge = discovery.thunderbolt_bridge() if ccfg.bind == "thunderbolt" else None
        if bridge:
            adv = discovery.advertise(name, lst.port, bridge,
                                      {"node": home.node_id(), "pairing": "1",
                                       "proto": "1"})
    addrs = ", ".join(h for h in lst.addresses if h != "127.0.0.1")
    if addrs:
        print(f"If it does not find this Mac, add: --host {addrs.split(', ')[0]} "
              f"--port {lst.port}   (this Mac: {addrs})", flush=True)
    return adv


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


def _bind(lst, home, expires: float, *, retry: bool = False) -> bool:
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
    if lst.start(retry=True, on_bound=note):
        note()
        return True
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
                   timeouts=Timeouts.from_cfg(ccfg))
    # Armed before the port opens, so the other Mac can never connect
    # ahead of it.
    lst.expect_pairing(key, expires, name=alias)
    handed = not _bind(lst, home, expires)
    if handed:
        # A running listener on this Mac holds the port; hand it the pairing.
        try:
            home.write_pending(key, expires, name=alias)
        except (PairingError, OSError) as e:
            print(f"error: cannot hand the pairing to the listener on port {port}: {e}",
                  file=sys.stderr)
            return 1
        if lst.port_taken:
            print(f"Port {port} is in use on this Mac. If gmlx holds it, this pairing goes "
                  "through it. If another program holds it, press Ctrl-C and run again "
                  "with --port.")
    print(f"pairing code: {code}")
    print(f"On the other Mac, run: gmlx cluster pair {code}")
    adv = None if handed else _offer(lst, home, ccfg, name)
    print(f"Waiting {PAIR_WINDOW_S / 60:.0f} minutes. Ctrl-C stops.", flush=True)
    got = None              # the stored peer record, or the text of an error
    stopped = False
    take_over = True
    seen = {"expires": expires}     # the handed document as last read
    try:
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
            if got is None and doc is not None and "claimed" not in doc and take_over \
                    and _bind(lst, home, expires, retry=True):
                # The listener that held the port is gone: take the code
                # back and wait on the port here, unless a listener has
                # claimed it since.
                doc = home.withdraw_pending(key)
                if doc is not None and "claimed" in doc:
                    lst.stop()
                    home.release_port(lst.port)
                    take_over = False
                    got = _outcome(home, doc)
                    continue
                handed = False
                print(f"Port {lst.port} is free again; this command waits on it now.")
                adv = _offer(lst, home, ccfg, name)
    except KeyboardInterrupt:
        stopped = True
    except PairingError as e:
        got = str(e)
    finally:
        if adv is not None:
            adv.stop()
        lst.stop()
        # Once the port is free, so a server waiting for it binds it.
        home.release_port(lst.port)
    try:
        if handed and got is None:
            got = _take_back(home, key, seen)
        elif handed:
            home.withdraw_pending(key)
    except PairingError as e:
        got = got or str(e)
    if got is None and lst.paired.is_set():
        got = lst.paired_record          # it paired as this command stopped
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
                    help="The name this Mac keeps for the other Mac, made a node name: "
                         "lowercase letters, digits and dashes (default: the name it "
                         "reports).")
    _add_config(ap)
    a = ap.parse_args(argv)
    from .pairing import ClusterHome, PairingError

    _cfg, ccfg = _settings(a.config)
    home = ClusterHome()
    asked = _ask_local_network(a, ccfg)
    try:
        rc = _join(a, home, ccfg) if a.code else _wait(a, home, ccfg)
    except PairingError as e:
        print(f"error: {e}", file=sys.stderr)
        rc = 1
    if asked is not None and rc == 1:
        _stay_for_prompt(asked)
    return rc


def _ask_local_network(a, ccfg) -> float | None:
    """Raise the macOS Local Network prompt for the app this command runs
    in, as the pairing starts, when the pairing goes over the network and
    the app needs the permission. Returns when it was raised, or None."""
    from . import localnet

    target = a.host if a.code else ccfg.bind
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
    except PairingError as e:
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

    p = os.path.expanduser(raw)
    if os.path.exists(p) or raw.lower().endswith(".gguf") or os.sep in raw:
        return p, None
    cfg, _path = load_cli_config(config)
    rm = resolve_cli_model(raw, cfg) if cfg is not None else None
    if rm is None:
        return None, None
    return rm.path, rm


def _csv(text: str | None) -> list[str]:
    return [t.strip() for t in (text or "").split(",") if t.strip()]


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
    nodes = tuple(_csv(nodes) if isinstance(nodes, str) or nodes is None else nodes)
    bad = [n for n in nodes if not isinstance(n, str) or clean_name(n) != n]
    if bad:
        raise PinError(f"{fn}: {bad[0]!r} is not a node name")
    if len(set(nodes)) != len(nodes):
        raise PinError(f"{fn}: a node is named twice in {list(nodes)}")
    raw = _csv(cuts) if isinstance(cuts, str) or cuts is None else list(cuts)
    try:
        if any(isinstance(c, bool) or isinstance(c, float) for c in raw):
            raise ValueError
        cuts = tuple(int(c) for c in raw)
    except (TypeError, ValueError):
        raise PinError(f"{fc}: expected layer numbers, got {raw!r}") from None
    if any(c <= 0 for c in cuts) or any(b <= a_ for a_, b in zip(cuts, cuts[1:])):
        raise PinError(f"{fc}: layer numbers must be positive and rise, got {list(cuts)}")
    if len(nodes) == 1:
        raise PinError(f"{fn}: a split takes this Mac first and at least one paired "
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
    pinned ones. Raises PinError when the first pinned node is not this Mac
    or a pinned node is not paired."""
    if pins is None or not pins.nodes:
        return list(peers)
    if pins.nodes[0] != me:
        raise PinError(f"the first node is this Mac, {me}; got {pins.nodes[0]}")
    paired = {p.name for p in peers}
    unknown = [n for n in pins.nodes[1:] if n not in paired]
    if unknown:
        raise PinError(f"{unknown[0]} is not a paired Mac")
    return [p for p in peers if p.name in pins.nodes]


def _plan_vision(path: str, rm):
    """The vision a split of the model ``rm`` keeps, as its build makes
    it under its rope options, or None: no mmproj, or one no split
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
            return vision_split(path, str(mmproj))
    except ClusterError:
        raise
    except Exception as e:  # noqa: BLE001 - as the build takes it
        raise ClusterRefusal(f"the config of {os.path.basename(path)} with "
                             f"{os.path.basename(str(mmproj))} cannot be built: {e}") from None


def plan_doc(model: str, path: str, rm, ccfg, home, *, ctx=None, width=None,
             nodes=None, cuts=None, flags=("--nodes", "--cuts")) -> dict:
    """The plan of the GGUF at ``path`` (named ``model``, the config's
    model ``rm`` or None), with its facts, the state of each paired Mac it
    reached and the Macs it left out. It is priced as the build prices it:
    under the model's rope options, and with the vision of its mmproj when
    a split keeps it. Raises PinError for a malformed pin, and
    ClusterError, PairingError or ValueError when the model cannot be
    planned."""
    import os

    from . import placement
    from .errors import ClusterRefusal

    setting = getattr(rm, "cluster", None)
    rope = getattr(rm, "rope_scaling", None)
    pins, forced = plan_pins(nodes, cuts, setting, flags=flags)
    policy = forced or (setting.split if setting is not None and setting.split else
                        ccfg.split)
    ctx = ctx or (setting.ctx if setting is not None else None)
    width = width or (setting.width if setting is not None else None)
    me = _name(ccfg)
    peers = check_pinned_nodes(pins, me, home.peers())
    mine = _mine(home, ccfg) if peers else None
    rows = [_peer_state(p, home, ccfg, mine) for p in peers]
    offers = [placement.Offer(me, placement.local_room_bytes(), local=True,
                              node_id=home.node_id())]
    skipped = []
    for r in rows:
        offer = placement.peer_offer(r["name"], r, r.get("node_id") or "") if r["up"] else None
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
    try:
        vision = _plan_vision(path, rm)
    except ClusterRefusal as e:
        if not without:
            raise
        vision = None
        skipped.append(f"{e}; cluster: always splits it without its mmproj")
    plan, facts = placement.plan_for(path, offers, ctx=ctx, width=width, policy=policy,
                                     pins=pins, vision=vision, rope=rope)
    if vision is not None and without and not (plan.kind == placement.KIND_SPLIT
                                               and plan.fits):
        why = "; ".join(plan.reasons) or "no split fits"
        skipped.append(f"it does not split with the vision of "
                       f"{os.path.basename(vision.mmproj)} ({why}); cluster: always splits "
                       "it without its mmproj")
        plan, facts = placement.plan_for(path, offers, ctx=ctx, width=width, policy=policy,
                                         pins=pins, rope=rope)
    return {"model": model, **facts, "path": path, "policy": policy, "plan": plan.to_json(),
            "peers": rows, "skipped": skipped}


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
    print(f"plan at {plan['ctx']} tokens x {plan['width']}: {head}")
    for p in plan["placements"]:
        span = (f"layer {p['start']}" if p["end"] - p["start"] == 1 else
                f"layers {p['start']}-{p['end'] - 1}")
        room = f"{p['room_bytes'] / 1e9:.1f} GB" + (" (estimated)" if p["room_estimated"] else "")
        print(f"  {p['node']:<16} {span:<16} weights {p['weight_bytes'] / 1e9:.1f} GB, "
              f"KV {p['kv_bytes'] / 1e9:.1f} GB, needs {p['need_bytes'] / 1e9:.1f} GB "
              f"of {room}")
    if plan["est_token_s"] is not None:
        print(f"estimated token time {plan['est_token_s'] * 1e3:.1f} ms")
    print("why:")
    for line in doc["skipped"] + plan["reasons"]:
        print(f"  - {line}")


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
                    help="Pin the Macs, this Mac first and at least one paired Mac, and "
                         "plan a split even when the model fits here.")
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
    try:
        doc = plan_doc(a.model, path, rm, ccfg, ClusterHome(), ctx=a.ctx,
                       width=a.width, nodes=a.nodes, cuts=a.cuts)
    except PinError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (ClusterError, PairingError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(doc, indent=2))
    else:
        _print_plan(doc)
    return 0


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
                    help="Say whether that Mac holds the GGUF, with the same identity, and "
                         "send nothing.")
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
    except (PairingError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not peer.host or not peer.port:
        print(f"error: {peer.name} has no address on record; pair again", file=sys.stderr)
        return 1
    name = os.path.basename(path)
    try:
        link = open_link(TcpTransport(), peer.host, peer.port, peer=peer,
                         mine=_mine(home, ccfg), timeouts=Timeouts.from_cfg(ccfg))
    except ClusterError as e:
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
    except (ClusterError, OSError) as e:
        progress.done()
        print(f"error: {_said(e)}", file=sys.stderr)
        return 1
    finally:
        link.bye()
    progress.done()
    resumed = got["resumed"]
    if got["have"]:
        print(f"{peer.name} holds {name} already, at {shown(got['path'])}; nothing was sent")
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
          + f"; it is {shown(got['path'])} there")
    return 0


HANDLERS = {"status": _cmd_status, "pair": _cmd_pair, "remove": _cmd_remove, "plan": _cmd_plan,
            "push": _cmd_push}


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
