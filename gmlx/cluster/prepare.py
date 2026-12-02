"""A split model's preparation on its coordinator, with no lock of the pool
held.

The pool's ``acquire`` asks :meth:`Splits.prepare` for each cold load of a
chat model. It reads only the model's settings: a split that a setting
rules out is None, with one line naming the setting under ``auto`` and a
``ClusterRefusal`` under ``always``. Under ``always`` it then makes the
split at once (:meth:`Splits.make`). Under ``auto`` the build decides,
under the build lock, from the check that would stream the experts or
defer the load: when the model does not fit, it raises
:class:`NeedsPeers`, and the acquire makes the split with no lock held
and builds again. So a follower's LOAD, which may queue behind that
Mac's own build lock, is never awaited under this Mac's.

:meth:`Splits.make` prices the model, reaches each paired Mac that is up
(a Mac that cannot be reached is left out, and tried again only after a
back-off of ``BACKOFF_S`` that doubles at each failure up to
``BACKOFF_MAX_S``), plans over their STAT offers and loads each remote
segment over a link of its own, in parallel. A Mac that answers
``E_NO_ROOM``, has no copy of the file, or drops the link is left out and
the split is planned again without it. A Mac that answers
``E_COORDINATOR`` coordinates or serves the model itself: this Mac takes
the path it takes without a cluster and logs which Mac that is. A split
that cannot be made leaves ``declined`` set, the build takes today's
path, and the line says why; under ``always`` it is a ``ClusterRefusal``.

A pin set at run time (:meth:`Splits.pin`, ``POST /v1/cluster/pin``)
fixes the Macs, the cuts or both of a model's next loads, which then split
as under ``always`` unless the model's setting is ``never``.

One coordinator per model, by the GGUF's identity, wherever the file is
and whatever its name. While a split of a file is being made here, this
Mac holds a claim on it (:meth:`Splits.building`). A peer's LOAD of the
same file (:meth:`Splits.answer_load`) is answered ``E_COORDINATOR`` when
this Mac's node id is the lower; when the peer's is the lower, this Mac
answers the LOAD, and its own make gives way: its build unloads the hops
it placed and loads the model as it does without a cluster, naming the
peer (``SplitYielded``). So of two Macs that start at once the lower node
id coordinates; a whole load made on giving way, either way, does not
turn that Mac's LOAD away (``gave_way_to``). From the start of a split's
build here, every LOAD of the file is answered ``E_COORDINATOR``,
whatever the peer's id, as it is by a Mac that coordinates a split of
the file or serves it whole (``gmlx.cluster.host``).
"""
from __future__ import annotations

import functools
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field

from .errors import (ClusterError, ClusterRefusal, ClusterRemoteError, NeedsPeers,
                     SplitYielded, Status)
from .placement import KIND_SPLIT, Offer, Pins, Plan, Priced

_log = logging.getLogger(__name__)

# How long a Mac that could not be reached is left out of new splits: the
# first time, then doubled at each failure in a row, up to the most.
BACKOFF_S = 1.0
BACKOFF_MAX_S = 30.0


__all__ = ["BACKOFF_MAX_S", "BACKOFF_S", "NeedsPeers", "Prepared", "SplitYielded", "Splits",
           "kept_here", "split_env"]


def split_env(env, spec) -> dict:
    """The env window a split's build loads under: ``env``, the model's,
    with the automatic drafter off and no disk tier for the prefix cache.
    Its price reads the same window."""
    out = dict(env or {})
    if getattr(spec, "speculative_auto", False):
        out["MLX_VLM_GGUF_SPECULATIVE"] = "0"
    out["APC_DISK_PATH"] = ""
    return out


def kept_here(spec, env, policy: str) -> tuple[str | None, bool]:
    """``(setting, drop_vision)``: the setting of ``spec`` that keeps the
    model on one Mac, or None, and whether the split drops an mmproj the
    folder scan paired, which ``always`` does. ``env`` is the build's env
    window."""
    env = env or {}
    if getattr(spec, "stream", None) is not None:
        return f"stream: {spec.stream}", False
    if getattr(spec, "speculative", False) and not getattr(spec, "speculative_auto", False):
        return "speculative: true", False
    effective = getattr(spec, "effective_adapters", None)
    if callable(effective) and effective():
        return "adapters", False
    if env.get("KV_BITS") or env.get("KV_QUANT_SCHEME"):
        return "kv_bits" if env.get("KV_BITS") else "kv_quant_scheme", False
    if getattr(spec, "asr", None):
        return "asr", False
    if getattr(spec, "mmproj", None):
        if not getattr(spec, "mmproj_paired", False):
            return "mmproj", False
        if policy != "always":
            return "an mmproj paired from its folder (set pair_mmproj: false, or cluster: " \
                   "always to split it without vision)", False
        return None, True
    return None, False


@dataclass
class Prepared:
    """One cold load's split: what its settings allow, then, once made, its
    plan and the loaded hop of each remote segment, or why it was
    declined."""

    splits: "Splits"
    model_path: str
    policy: str
    pins: Pins | None
    setting: object = None
    drop_vision: bool = False
    priced: Priced | None = None
    identity: str | None = None
    plan: Plan | None = None
    hops: list = field(default_factory=list)
    declined: str | None = None
    # The Mac that coordinates or serves the model, when one answered so.
    coordinator: str | None = None
    tried: bool = False
    # The env window the build loads under, which the price reads too.
    env: dict | None = None
    # The make's claim on the file (Splits.building), from make to close.
    claimed: bool = False
    # A Mac of a lower node id whose LOAD of the file this Mac answered
    # while it made its own split, which gives way to it.
    yielded: str | None = None
    # The node id of the Mac this make gave way to, by its answer "is
    # making a split" or by answering its LOAD: a whole load made here
    # after it does not turn that Mac's LOAD away.
    gave_way_to: str | None = None
    # The split's build started: every LOAD of the file is answered
    # E_COORDINATOR from here.
    building: bool = False
    # The split the load installed, and whether the pool's entry took it.
    split: object = None
    taken: bool = False
    # The offers the plan was made over.
    offers: list = field(default_factory=list)
    # Whether the split saves what it measured when it closes: false under
    # a pin set with learn false.
    learn: bool = True

    @property
    def ready(self) -> bool:
        return self.plan is not None and bool(self.hops)

    @property
    def local(self):
        """This Mac's placement of the plan."""
        return self.plan.placements[0] if self.plan is not None else None

    def local_kv_costs(self) -> list:
        from .placement import local_kv_costs

        return local_kv_costs(self.priced.costs, self.local.end)

    def segment(self):
        """This Mac's segment of the plan, which its load reads alone."""
        return self.plan.segments(self.priced.spec)[0]

    def start_build(self) -> None:
        """The split's build starts here: from now on every LOAD of the
        file is answered E_COORDINATOR. Raises SplitYielded when this Mac
        answered the LOAD of a Mac of a lower node id first."""
        self.splits._start_build(self)

    def install(self, model):
        """Install the split on ``model``, loaded with :meth:`segment`:
        the ``Split`` the pool's entry keeps."""
        from . import coordinator
        from .contract import adapter_for

        adapter = adapter_for(self.priced.facts["model_type"])
        if adapter is None:
            raise ClusterRefusal(f"{os.path.basename(self.model_path)} has no cluster adapter")
        from .profile import head_layers

        self.split = coordinator.install(model, adapter, self.plan, self.hops)
        self.split.head_layers = head_layers(self.priced.costs, self.local.end)
        self.split.on_close = functools.partial(self.splits.learn, self)
        return self.split

    def give_way(self) -> None:
        """After SplitYielded, with no lock of the pool held: unload the
        hops this make placed and drop its plan, so the build loads the
        model as it does without a cluster, with a line naming the Mac it
        gave way to."""
        name = os.path.basename(self.model_path)
        hops, self.hops, self.plan = self.hops, [], None
        self.coordinator = self.yielded
        self.declined = f"{self.yielded} is making a split of {name}"
        for hop in hops:
            hop.unload()
        _log.warning("cluster: %s; this Mac loads %s as it does without a cluster",
                     self.declined, name)

    def close(self) -> None:
        """Close every hop no pool entry took, an installed split's too,
        and end the make's claim. Called with no lock of the pool held."""
        hops: list = []
        if not self.taken:
            hops, self.hops = self.hops, []
            if self.split is not None:
                self.split.closed = True
        try:
            for hop in hops:
                hop.unload()
        finally:
            self.splits._end(self)


class Splits:
    """This Mac's side of the splits it coordinates: its pairing store, its
    cluster settings and the Macs it left out for a while."""

    def __init__(self, home, ccfg, *, name: str, transport=None, clock=time.monotonic):
        from .link import Timeouts
        from .transport import TcpTransport

        self.home = home
        self.ccfg = ccfg
        self.name = name
        self.node_id = home.node_id()
        self.timeouts = Timeouts.from_cfg(ccfg)
        self.transport = transport if transport is not None else TcpTransport()
        # A transport of each kind the peers' settings name, made once.
        self._transports = {ccfg.transport: self.transport}
        self._clock = clock
        self._lock = threading.Lock()
        # A Mac left out: (until, why, the back-off that set it).
        self._down: dict[str, tuple[float, str, float]] = {}
        # The makes that claim a file, by its identity.
        self._claims: dict[str, list] = {}
        self._said: set = set()
        # Pins set at run time, by the file's real path, the files whose
        # pin keeps its splits from learning, and those a bench pinned.
        self._pins: dict[str, Pins] = {}
        self._quiet: set[str] = set()
        self._benched: set[str] = set()

    # The settings.

    def prepare(self, model_path, spec, env=None) -> Prepared | None:
        """The split a cold load of ``model_path`` under ``spec`` may take,
        or None when its settings keep it on this Mac. Under ``always`` the
        split is made now. Raises ClusterRefusal under ``always`` for a
        setting it cannot split."""
        if not (isinstance(model_path, str) and model_path.endswith(".gguf")):
            return None
        setting = getattr(spec, "cluster", None)
        policy = (getattr(setting, "split", None) or self.ccfg.split or "auto")
        if policy == "never":
            return None
        pinned, learn = self.pin_state(model_path)
        if pinned is not None:
            policy = "always"
        why, drop_vision = kept_here(spec, env, policy)
        if why is not None:
            if policy == "always":
                raise ClusterRefusal(
                    f"cluster: always cannot split {os.path.basename(model_path)}: {why} "
                    "keeps it on one Mac; remove that setting or set cluster: auto")
            self._say_once(model_path, why, f"cluster: {os.path.basename(model_path)} "
                           f"stays on this Mac if it does not fit: {why} keeps it on one Mac")
            return None
        prep = Prepared(self, str(model_path), policy,
                        pinned if pinned is not None else Pins.of(setting), setting,
                        drop_vision=drop_vision, env=split_env(env, spec), learn=learn)
        if policy == "always":
            try:
                self.make(prep, None)
            except BaseException:
                prep.close()
                raise
        return prep

    def _say_once(self, model_path, key, line: str, level: int = logging.INFO) -> None:
        with self._lock:
            if (model_path, key) in self._said:
                return
            self._said.add((model_path, key))
        _log.log(level, line)

    # Pins set at run time.

    def pin(self, model_path, pins: Pins | None, *, learn: bool = True,
            bench: bool = False) -> None:
        """Fix the Macs and cuts of the next loads of ``model_path``, or
        drop its pin for None. With ``learn`` false, the splits made at
        the pin do not save what they measure; ``bench`` marks the pin of
        a bench's arm."""
        key = os.path.realpath(str(model_path))
        with self._lock:
            self._quiet.discard(key)
            self._benched.discard(key)
            if pins is None:
                self._pins.pop(key, None)
                return
            self._pins[key] = pins
            if not learn:
                self._quiet.add(key)
            if bench:
                self._benched.add(key)

    def pinned(self, model_path) -> Pins | None:
        return self.pin_state(model_path)[0]

    def pin_state(self, model_path) -> tuple[Pins | None, bool]:
        """The pin of ``model_path`` set at run time, or None, and whether
        the splits made at it learn."""
        key = os.path.realpath(str(model_path))
        with self._lock:
            return self._pins.get(key), key not in self._quiet

    def bench_pinned(self, model_path) -> bool:
        """Whether the pin of ``model_path`` is a bench arm's."""
        key = os.path.realpath(str(model_path))
        with self._lock:
            return key in self._pins and key in self._benched

    def pins_view(self) -> list:
        """Each pin set at run time: the file's name, its Macs and cuts."""
        with self._lock:
            pins = sorted(self._pins.items())
        return [{"file": os.path.basename(k), "nodes": list(p.nodes), "cuts": list(p.cuts)}
                for k, p in pins]

    def down_view(self) -> list:
        """Each paired Mac left out now: its name, why, and the seconds
        until it is tried again."""
        now = self._clock()
        with self._lock:
            down = sorted(self._down.items())
        return [{"name": n, "why": why, "retry_in_s": round(max(0.0, until - now), 1)}
                for n, (until, why, _back) in down if until > now]

    # Learning from served traffic.

    def learn(self, prep: Prepared, split) -> None:
        """Fold the times ``split``'s ledgers measured into the saved
        profile of its file (``gmlx.cluster.profile.learn``), which the
        next load plans from, unless ``cluster.learn`` is false or the
        split was made at a pin set with learn false. A profile that
        cannot be written is logged once per model."""
        from . import ledger
        from . import profile as profiles

        if not prep.learn or not getattr(self.ccfg, "learn", True):
            return
        try:
            got = profiles.measure(split)
            ids = {self.name: self.node_id}
            for name in got["nodes"]:
                rec = self.home.find(name) if name != self.name else None
                if rec is not None:
                    ids[name] = rec.node_id
            chips = {o.name: o.chip for o in prep.offers if o.chip}
            profiles.learn(self.home, prep.identity, got, ids=ids, chips=chips,
                           facts=prep.priced.facts, keep=ledger.KEEP)
        except Exception as e:  # noqa: BLE001 - the split closes
            self._say_once(prep.model_path, "learn",
                           f"cluster: the profile of {os.path.basename(prep.model_path)} "
                           f"was not saved: {e}", logging.WARNING)

    # One coordinator per model.

    def building(self, identity: str | None) -> bool:
        """Whether a split of the GGUF of ``identity`` is being made or
        built here."""
        with self._lock:
            return bool(identity) and bool(self._claims.get(identity))

    def answer_load(self, identity: str, name: str, theirs,
                    peer: str | None) -> tuple[str, dict] | None:
        """Why this Mac answers a LOAD of the GGUF of ``identity`` from the
        Mac ``peer`` of node id ``theirs`` E_COORDINATOR, from its claims,
        with the reply's meta, or None. A split of it whose build started
        here: always. One being made here: when this Mac's node id is the
        lower, with ``making`` in the meta; else every make of the file
        here gives way to the peer (``SplitYielded``), and the LOAD is
        answered."""
        with self._lock:
            claims = list(self._claims.get(identity, ()))
            if not claims:
                return None
            if any(p.building for p in claims):
                return f"coordinates a split of {name}", {}
            if not theirs or str(theirs) >= self.node_id:
                return f"is making a split of {name}", {"making": True}
            for p in claims:
                if p.yielded is None:
                    p.yielded = peer or "a Mac of a lower node id"
                    p.gave_way_to = str(theirs)
        return None

    def _start_build(self, prep: Prepared) -> None:
        with self._lock:
            if prep.yielded is not None:
                raise SplitYielded(prep.yielded)
            prep.building = True

    def _begin(self, prep: Prepared) -> None:
        with self._lock:
            self._claims.setdefault(prep.identity, []).append(prep)
            prep.claimed = True

    def _end(self, prep: Prepared) -> None:
        with self._lock:
            if not prep.claimed:
                return
            prep.claimed = False
            claims = self._claims.get(prep.identity, [])
            if prep in claims:
                claims.remove(prep)
            if not claims:
                self._claims.pop(prep.identity, None)

    # The split.

    def none_up(self, prep: Prepared) -> bool:
        """Whether no paired Mac is up, as far as this Mac knows with no
        network: none is paired, or each is in its back-off. Then the
        split is not tried, with one line naming why."""
        skipped: list[str] = []
        if self._up(prep.pins, skipped):
            return False
        prep.tried = True
        prep.declined = "; ".join(skipped)
        self._not_split(prep)
        return True

    def make(self, prep: Prepared, short: str | None) -> None:
        """Make the split of ``prep`` with no lock held: plan it over the
        paired Macs that are up and load its remote segments. ``short`` is
        why the whole model does not fit this Mac. Leaves ``prep.plan`` and
        ``prep.hops``, or ``prep.declined``. Raises ClusterRefusal under
        ``always`` for a split that cannot be made, unless another Mac
        coordinates the model. With no paired Mac up it neither prices
        the model nor claims the file."""
        from . import placement
        from .identity import file_identity, gguf_identity

        if prep.tried:
            return
        if self.none_up(prep):
            return
        prep.tried = True
        name = os.path.basename(prep.model_path)
        skipped: list[str] = []
        # Read again only when the file changed; a file that cannot be
        # read raises as it did.
        prep.identity = file_identity(prep.model_path) or gguf_identity(prep.model_path)
        self._begin(prep)
        try:
            if prep.priced is None:
                s = prep.setting
                prep.priced = placement.price_for(prep.model_path, ctx=getattr(s, "ctx", None),
                                                  width=getattr(s, "width", None),
                                                  env=prep.env)
            if prep.priced.refusal is not None:
                prep.declined = prep.priced.refusal
            else:
                self._plan_and_load(prep, short, skipped)
        except ClusterError as e:
            prep.declined = str(e)
        if prep.ready:
            _log.warning("cluster: %s is split over %s, cut at layer%s %s", name,
                         ", ".join(prep.plan.nodes), "" if len(prep.plan.cuts) == 1 else "s",
                         ", ".join(str(c) for c in prep.plan.cuts))
            if prep.plan.thin:
                peer = prep.plan.nodes[1]
                _log.warning("cluster: %s fits %s whole; a request sent to %s loads it there "
                             "with no hops, once requests on this split finish", name, peer,
                             peer)
            return
        if prep.coordinator is not None:
            _log.warning("cluster: %s; this Mac loads %s as it does without a cluster",
                         prep.declined, name)
            return
        prep.declined = "; ".join([*skipped, prep.declined or "no split fits"])
        self._not_split(prep)

    def _not_split(self, prep: Prepared) -> None:
        """The line of a split that cannot be made, or under ``always``
        its ClusterRefusal."""
        name = os.path.basename(prep.model_path)
        if prep.policy == "always":
            raise ClusterRefusal(f"cluster: always cannot split {name}: {prep.declined}")
        _log.warning("cluster: %s is not split (%s); it loads as it does without a cluster",
                     name, prep.declined)

    def _plan_and_load(self, prep: Prepared, short: str | None, skipped: list) -> None:
        from . import placement
        from . import profile as profiles
        from .identity import chip, gpu_cores

        peers = self._up(prep.pins, skipped)
        local = Offer(self.name, placement.local_room_bytes(), local=True, node_id=self.node_id,
                      chip=chip(), gpu_cores=gpu_cores())
        saved = profiles.load(self.home, prep.identity)
        while True:
            links: dict = {}
            offers = [local]
            for peer in peers:
                got = self._reach(peer, skipped)
                if got is not None:
                    links[peer.name], offer = got
                    offers.append(offer)
            objective = placement.objective_of(prep.setting, self.ccfg, prep.env)
            plan = placement.plan_priced(prep.priced, offers, policy=prep.policy,
                                         pins=prep.pins,
                                         profile=profiles.planner_profile(
                                             saved, offers, prep.priced.costs,
                                             objective["chunk"],
                                             transport_for=self.ccfg.transport_for),
                                         short=short, **objective)
            if plan.kind != KIND_SPLIT or not plan.fits:
                _bye(links.values())
                prep.declined = "; ".join(plan.reasons) or "no split fits"
                return
            _bye(link for n, link in links.items() if n not in plan.nodes[1:])
            failed = self._load(prep, plan, links)
            if failed is None:
                prep.plan, prep.offers = plan, offers
                return
            peer, err = failed
            if isinstance(err, ClusterRemoteError) and err.status == Status.E_COORDINATOR:
                own = f"{peer}: "
                said = err.message[len(own):] if err.message.startswith(own) else err.message
                if err.meta.get("making"):
                    prep.gave_way_to = next((str(p.node_id) for p in peers if p.name == peer),
                                            None)
                prep.coordinator = peer
                prep.declined = f"{peer} {said or 'coordinates it'}"
                return
            skipped.append(f"{peer} is left out: {err}")
            peers = [p for p in peers if p.name != peer]

    def _peers(self, pins: Pins | None) -> list:
        """The paired Macs a plan may use: the pinned ones when pinned."""
        peers = list(self.home.peers())
        if pins is not None and pins.nodes:
            peers = [p for p in peers if p.name in pins.nodes[1:]]
        return peers

    def _up(self, pins: Pins | None, skipped: list) -> list:
        """The Macs of :meth:`_peers` that are up as far as this Mac knows,
        with no network: each one in its back-off, or with no address on
        record, is left out with its line in ``skipped``, and with none
        paired the line says so."""
        now = self._clock()
        up: list = []
        for peer in self._peers(pins):
            with self._lock:
                down = self._down.get(peer.name)
            if down is not None and down[0] > now:
                skipped.append(f"{peer.name} is left out: down ({down[1]}), tried again in "
                               f"{math.ceil(down[0] - now)} s")
            elif not peer.host or not peer.port:
                skipped.append(f"{peer.name} is left out: no address on record; pair again")
            else:
                up.append(peer)
        if not up and not skipped:
            skipped.append("no pinned Mac is paired" if pins is not None and pins.nodes
                           else "no Mac is paired")
        return up

    def _transport_for(self, name: str):
        """The transport the cluster settings name for the paired Mac
        ``name``."""
        from .transport import KINDS

        want = self.ccfg.transport_for(name)
        with self._lock:
            got = self._transports.get(want)
            if got is None:
                got = self._transports[want] = KINDS[want]()
        return got

    def _reach(self, peer, skipped: list):
        """``(link, offer)`` of a paired Mac that is up, else None with the
        line saying why in ``skipped``. A Mac that cannot be reached is not
        tried again for its back-off: ``BACKOFF_S``, doubled at each
        failure in a row up to ``BACKOFF_MAX_S``."""
        from .identity import node_info
        from .link import open_link
        from .placement import peer_offer

        with self._lock:
            down = self._down.get(peer.name)
        mine = {**node_info(self.node_id, self.name), "port": self.ccfg.port}
        try:
            link = open_link(self._transport_for(peer.name), peer.host, peer.port, peer=peer,
                             mine=mine, timeouts=self.timeouts)
        except ClusterError as e:
            back = BACKOFF_S if down is None else min(down[2] * 2, BACKOFF_MAX_S)
            with self._lock:
                self._down[peer.name] = (self._clock() + back, str(e), back)
            skipped.append(f"{peer.name} is left out: down ({e})")
            return None
        with self._lock:
            self._down.pop(peer.name, None)
        try:
            stat = link.stat().meta or {}
        except ClusterError as e:
            link.close()
            skipped.append(f"{peer.name} is left out: {e}")
            return None
        offer = peer_offer(peer.name, stat, peer.node_id)
        if offer is None:
            link.bye()
            skipped.append(f"{peer.name} is left out: it reports no RAM")
            return None
        return link, offer

    def _load(self, prep: Prepared, plan: Plan, links: dict):
        """Load each remote placement of ``plan`` on its Mac's link, in
        parallel. None when every one loaded, with the hops on ``prep``;
        else ``(peer, error)`` of the first that failed, with every hop
        that loaded unloaded and every link closed."""
        from .contract import adapter_for
        from .hop import load

        remote = plan.placements[1:]
        out: list = [None] * len(remote)
        errors: list = [None] * len(remote)
        name = os.path.basename(prep.model_path)
        adapter = adapter_for(prep.priced.facts["model_type"])
        settings = adapter.settings() if adapter is not None else {}

        def one(i, p):
            try:
                out[i] = load(links[p.node], identity=prep.identity, file=name,
                              start=p.start, end=p.end, kv_bytes=int(p.kv_bytes),
                              settings=settings)
            except Exception as e:  # noqa: BLE001 - that Mac is left out of the plan
                errors[i] = e
        threads = [threading.Thread(target=one, args=(i, p), daemon=True,
                                    name=f"gmlx-split-load-{p.node}")
                   for i, p in enumerate(remote)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        bad = next((i for i, e in enumerate(errors) if e is not None), None)
        if bad is None:
            prep.hops = list(out)
            return None
        for hop in out:
            if hop is not None:
                hop.unload()
        _bye(links.values())
        return remote[bad].node, errors[bad]


def _bye(links) -> None:
    for link in list(links):
        try:
            link.bye()
        except Exception:  # noqa: BLE001, S110 - a link that will not close is gone
            pass
