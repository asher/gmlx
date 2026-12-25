"""The residency pool's re-home of a split model: once the whole model fits
this Mac again, an idle split closes and the model loads here whole.

A model splits when it does not fit this Mac at its load, which may be
while another process holds memory. Once that memory frees, the split
would stay until the model unloads. On the reaper's tick, with no request
in flight, a split that has had no request for ``cluster.rehome_idle_s``
(0 turns this off) is re-homed when the live config, by any id, still
loads its file under the split's load signature, under ``cluster: auto``,
with no pin set at run time, and the whole model fits now by the checks
its cold load makes, each with the split's own bytes read as freed: the
working budget (``_wont_fit``), the pool's byte budget without evicting
another model, the keep check of a MoE and the measured gate. Those
checks are a question: judged once, with nothing logged, taken or waited
for, and the residency keep-alive left beating. It runs with the build
lock held through the close, so no build of this process lands between
its measure and the close.

The close takes this Mac's share of the split out of the pool and keeps
the peers' segments loaded. The model loads whole at once, on the
reaper's thread, through the acquire that built the split (``rehoming``).
That load takes room from nothing: where it would evict a model, drain a
paired Mac's segment or take its snapshots, split, or stream a MoE's
experts, or where its measure defers or its build fails, the split forms
again with its old plan over the segments kept, and this Mac's share
builds again, taking room from nothing too. Once the whole entry is in
place, the peers' segments unload. When this Mac's share no longer fits
either, the model unloads, with one line naming both, and its next
request loads it. A split that does not form again learns what it
served, as its close does; one formed again learns at its own close,
from the same segments' ledgers.

A request for the model from the close on waits for the re-home to end,
with no lock held, and takes what it leaves: the whole entry, the split
formed again, or, when the model unloaded, its own cold load. A request
for another model does not wait for it.

A question that finds the whole model short, or a re-home that ends
split, doubles that model's wait, counted from the later of its last
request and that try, up to ``REHOME_BACKOFF_MAX_S``. One that ends whole,
or the model's unload, resets it. A re-home is no use of the model: the
entry it loads keeps the split's last access and LRU place, so its TTL
runs on.
"""
from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from typing import Any

from gmlx.cluster.errors import NeedsPeers
from gmlx.memory.policy import _defer
from .residency_footprint import _plain_footprint, text_adapter_bytes
from .residency_teardown import close_split_soon
from .residency_types import (_Entry, _log, _Rehoming, rehoming, rehoming_load,
                              rehoming_whole)

# The longest a model whose re-homes end split waits between tries.
REHOME_BACKOFF_MAX_S = 3600.0
# The misses in a row past which the wait no longer grows.
_MISSES_MAX = 16


@dataclass(frozen=True)
class _Rebuild:
    """The acquire that built a split model, which loads it whole, and its
    split's plan and price (``Prepared.template``), which form it again."""

    adapter_path: Any
    model_kind: str
    extra: tuple
    env: dict | None
    build_spec: Any
    loaded_as: str | None
    prep: Any


class _RehomeCancelled(Exception):
    """Raised when an explicit unload cancels an in-flight re-home."""


class _Run:
    """One re-home, on the thread that runs it (``rehoming``): the split
    entry it closed, the split formed again over the segments it kept
    (``Prepared.again``), whether that split builds now, and the event
    its end sets, which the requests for the model wait on."""

    def __init__(self, entry: _Entry):
        self.entry = entry
        self.kept = None
        self.forming = False
        self.cancelled = False
        self.retained_holds: list = []
        # The split it closed and that split's remote segments, whose
        # ledgers it learns from when the split does not form again.
        self.closed = None
        self.hops: list = []
        self.done = threading.Event()


class _Rehome:
    """Load a split model whole once it fits this Mac."""

    def rehome_idle(self) -> list:
        """Re-home each idle split model that fits this Mac whole now, as
        the module says. Returns the paths whose split it closed. Called
        on the reaper's tick; directly callable in tests."""
        from .subservice import serving_ended

        if serving_ended():
            return []
        splits = self.splits
        if splits is None or not splits.ccfg.rehome_idle_s > 0:
            return []
        in_flight = self._server_in_flight()
        if in_flight is None or in_flight != 0:
            return []
        now = self._time_fn()
        with self._lock:
            idle = [e for e in self._entries.values()
                    if self._rehome_idle(e, now, splits)]
        out = []
        for e in idle:
            spec = self._live_spec(e)
            if (spec is not None and self._rehome_policy(e, spec, splits)
                    and self._rehome(e, splits)):
                out.append(e.model_path)
        return out

    @staticmethod
    def _rehome_wait(n: int, splits) -> float:
        """The wait of a model after ``n`` misses in a row."""
        return min(REHOME_BACKOFF_MAX_S, splits.ccfg.rehome_idle_s * (2 ** n))

    def _rehome_idle(self, entry: _Entry, now: float, splits) -> bool:
        """Under _lock: whether ``entry`` is a split model idle past its
        wait, from the later of its last request and its last miss."""
        split, r = entry.split, entry.rebuild
        if (not entry.is_chat or split is None or r is None or split.broken
                or entry.draining or entry.busy > entry.retained):
            return False
        n, at = self._rehome_misses.get(entry.cache_key, (0, 0.0))
        return now - max(entry.last_access, at) >= self._rehome_wait(n, splits)

    def _live_spec(self, entry: _Entry):
        """The spec the live config gives the id that loaded ``entry``, or
        else any configured id, that loads its file under the entry's load
        signature; None when a reload changed or removed every one, and
        the split stays until it unloads. A pool with no config registered
        keeps the spec the entry loaded with."""
        from . import bridge_vlm

        r = entry.rebuild
        if bridge_vlm.server_config() is None:
            return r.build_spec
        ids = [r.loaded_as] if r.loaded_as else []
        ids += sorted(i for i in bridge_vlm.resolved_models() if i != r.loaded_as)
        for mid in ids:
            try:
                path, spec = bridge_vlm.resolve_request_model(mid)
            except Exception:  # noqa: BLE001, S112 - an id the config no longer resolves
                continue
            if path == entry.model_path and tuple(spec.load_signature()) == tuple(r.extra):
                return spec
        return None

    @staticmethod
    def _rehome_policy(entry: _Entry, spec, splits) -> bool:
        """Whether ``spec`` lets the model load whole: ``auto``, with no
        pin set at run time."""
        setting = getattr(spec, "cluster", None)
        policy = getattr(setting, "split", None) or splits.ccfg.split or "auto"
        return policy == "auto" and splits.pinned(entry.model_path) is None

    def _rehome_fits(self, entry: _Entry) -> bool:
        """Whether the whole model fits this Mac now by the checks its
        cold load makes, with the split's bytes read as freed. A question:
        nothing is logged, taken or waited for, and the keep-alive is not
        yielded."""
        r = entry.rebuild
        path = entry.model_path
        file_bytes, whole = self._price(path, r.model_kind, r.build_spec, r.env)
        if self._wont_fit(path, file_bytes, r.env, r.build_spec) is not None:
            return False
        from gmlx.stream.table_hold import reclaimable_bytes

        from .residency_pool import _table_models

        # Its load drops no table another model holds in memory. A table
        # the split's own share holds is a weight of its share, inside the
        # split's bytes read as freed.
        tables = reclaimable_bytes(but=_table_models(entry))
        with self._lock:
            if self._entries.get(entry.cache_key) is not entry:
                return False
            mine = self._entry_bytes(entry)
            if self._over_capacity(whole, self._resident_bytes() - mine + tables,
                                   len(self._entries) - 1):
                return False
        keep = self._keep_check(path, r.env, r.build_spec, freeing=mine, ask=True)
        if keep is not None and not keep[0].fits:
            return False
        gate = _plain_footprint(path, file_bytes, r.env) + text_adapter_bytes(r.build_spec)
        return self._gate_short(gate, path, freeing=mine, ask=True, reclaim=False) is None

    def _rehome_pending(self, key) -> None:
        """Under _lock, at an acquire's lookup that found no entry of
        ``key``: while a re-home of that key runs on another thread, raise
        _Rehoming, which the acquire waits out with no lock held before it
        looks again. The re-home's own loads pass."""
        done = self._rehomes.get(key)
        if done is None:
            return
        run = rehoming.get()
        if run is not None and run.entry.cache_key == key:
            return
        raise _Rehoming(done)

    def _rehome_over(self, run: _Run) -> None:
        """The re-home ``run`` ends: the requests waiting for it look
        again."""
        key = run.entry.cache_key
        with self._lock:
            if self._rehomes.get(key) is run.done:
                del self._rehomes[key]
            if self._rehome_runs.get(key) is run:
                del self._rehome_runs[key]
        run.done.set()

    def _cancel_rehomes(self, model_path=None, *, skip_keys=()) -> bool:
        """Under _lock: mark any active re-homes (matching ``model_path``,
        or all when None) cancelled so an explicit unload or clear is not
        undone by an in-flight re-home. Re-homes whose key is in ``skip_keys``
        (kept as busy by ``clear``) stay active."""
        hit = False
        for key, run in self._rehome_runs.items():
            if key in skip_keys:
                continue
            if model_path is None or run.entry.model_path == model_path:
                run.cancelled = True
                hit = True
        return hit

    def _rehome_insert_check(self, model_path) -> None:
        """Under _lock: guard re-home cold-load entry and insertion against
        concurrent unload or pin arriving while the re-home ran."""
        run = rehoming.get()
        if run is None:
            return
        if run.cancelled:
            raise _RehomeCancelled("the model was unloaded while re-homing")
        splits = self.splits
        pin = splits.pinned(model_path) if splits is not None else None
        if rehoming_whole():
            if pin is not None:
                raise NeedsPeers("a cluster pin was set while re-homing")
        elif run.forming and run.kept is not None:
            if splits is None:
                raise _RehomeCancelled("the cluster stopped while re-forming")
            if _pin_differs(pin, getattr(run.kept, "plan", None)):
                raise _RehomeCancelled("a new pin was set while re-forming")

    def _rehome_room(self, incoming: int, model_path) -> None:
        """Under _lock, before a cold load takes room: a re-home's load
        (``rehoming_load``) takes it from nothing. A whole load that the
        pool's byte budget or count cap does not fit as it stands, or whose
        model was pinned meanwhile, raises NeedsPeers, and its split forms
        again; an unloaded re-home cancels; this Mac's share of that split
        defers."""
        if not rehoming_load():
            return
        self._rehome_insert_check(model_path)
        if not self._over_capacity(incoming):
            return
        if rehoming_whole():
            raise NeedsPeers("the whole model does not fit beside the models resident here")
        room = self._budget - self._resident_bytes() if self._budget else None
        bound = (f"the {max(0, room) / 1e9:.1f} GB the byte budget leaves beside the models "
                 "resident here" if room is not None and incoming > room
                 else "the model count cap")
        _defer(f"model load deferred: this Mac's share of {os.path.basename(str(model_path))}, "
               f"{incoming / 1e9:.1f} GB, does not fit {bound}", quiet=True,
               short=incoming - room if room is not None and incoming > room else None)

    def _rehome_carry(self, entry: _Entry) -> None:
        """Under _lock, at a cold load's insert: a re-home's own load keeps
        the split's last access and LRU place."""
        run = rehoming.get()
        if run is not None and run.entry.cache_key == entry.cache_key:
            entry.last_access, entry.seq = run.entry.last_access, run.entry.seq

    def _rehome_miss(self, key, splits) -> float:
        """Under _lock: one more re-home in a row of the model of ``key``
        that did not end whole, at the pool's time now. Returns its next
        wait."""
        n = min(self._rehome_misses.get(key, (0, 0.0))[0] + 1, _MISSES_MAX)
        self._rehome_misses[key] = (n, self._time_fn())
        return self._rehome_wait(n, splits)

    @staticmethod
    def _rehome_keep(entry: _Entry, run: _Run) -> list:
        """Under _lock, after ``entry``'s detach: take its split's remote
        segments out of the split, so its teardown unloads none, and return
        them. The split holds the model; ``run`` keeps it, closed, for what
        it learns at the re-home's end (``_rehome_learn``)."""
        split, entry.split = entry.split, None
        hops, split.hops = list(split.hops), []
        split.closed = True
        run.closed, run.hops = split, hops
        return hops

    @staticmethod
    def _rehome_learn(run: _Run) -> None:
        """With no lock held, once the split ``run`` closed does not form
        again: it learns what its segments measured, as its close does
        (``Split.on_close``), unless it was made at a pin set with learn
        false or ``cluster.learn`` is false. A split formed again over
        them learns at its own close, from the same ledgers, so no stage
        is learned twice."""
        split = run.closed
        fn = None if split is None else split.on_close
        if fn is None:
            return
        split.on_close = None
        # Its ledgers, for the measure; the kept Prepared unloads them.
        split.hops = run.hops
        try:
            fn(split)
        except Exception:  # noqa: BLE001 - the re-home ends
            _log.warning("cluster: a split's close hook failed", exc_info=True)
        finally:
            split.hops = []

    def _rehome(self, entry: _Entry, splits) -> bool:
        """Close ``entry``'s split and load the model whole, when it fits.
        Returns whether the split closed."""
        path = entry.model_path
        key = entry.cache_key
        name = os.path.basename(str(path))
        r = entry.rebuild
        run = _Run(entry)
        got = None
        released: list = []
        torn: list = []
        failed_hops: list = []
        # The entry's unload keeps its misses (``_detach``).
        token = rehoming.set(run)
        try:
            with self._teardown_window(released, lambda e: e is entry):
                try:
                    # The question, with the build lock held from its
                    # measure to the close.
                    if not self._rehome_fits(entry):
                        with self._lock:
                            if self._entries.get(key) is not entry:
                                return False
                            wait = self._rehome_miss(key, splits)
                        _log.info("cluster: %s does not fit this Mac whole yet; it stays split, "
                                  "and the next try waits %.0f s idle", name, wait)
                        return False
                    live_spec = self._live_spec(entry)
                    with self._lock:
                        # A request, a pin, or a config reload since the
                        # question keeps the split, with no miss.
                        if (self._entries.get(key) is not entry
                                or entry.busy > entry.retained or entry.draining
                                or self._server_in_flight() != 0
                                or live_spec is None
                                or not self._rehome_policy(entry, live_spec, splits)):
                            return False
                        ttl = entry.ttl
                        run.retained_holds = self._pop_retained_holds(entry)
                        # The detach prices the entry while it is
                        # still split (``_entry_bytes``).
                        self._detach(entry, torn)
                        hops = self._rehome_keep(entry, run)
                        # The split formed again claims the file before
                        # the lock drops, and the requests for the model
                        # wait for the re-home from here.
                        try:
                            run.kept = r.prep.again(hops)
                        except BaseException:
                            failed_hops = list(hops)
                            raise
                        self._rehomes[key] = run.done
                        self._rehome_runs[key] = run
                        self._publish()
                finally:
                    if failed_hops:
                        class _FailedHops:
                            def __init__(self, hs):
                                self.hops = tuple(hs)

                            def close(self) -> None:
                                for hop in self.hops:
                                    try:
                                        hop.unload()
                                    except Exception:  # noqa: BLE001 - close remaining hops
                                        _log.warning(
                                            "cluster: failed hop unload during rehome rollback",
                                            exc_info=True,
                                        )

                        close_split_soon(_FailedHops(failed_hops))
                    self._teardown_all(torn, released)
            _log.warning("cluster: %s fits this Mac whole now: its split is closed and it "
                         "loads here whole", name)
            again = dict(ttl=ttl, cache_key_extra=r.extra, env=r.env,
                         build_spec=r.build_spec, loaded_as=r.loaded_as)
            try:
                got = self.acquire(path, r.adapter_path, r.model_kind, **again)
            except _RehomeCancelled:
                with self._lock:
                    self._rehome_misses.pop(key, None)
                return True
            except Exception as e:  # noqa: BLE001 - any failure forms the split again
                got = self._rehome_again(run, r, again, name, e)
                if got is None:
                    with self._lock:
                        self._rehome_misses.pop(key, None)
                    return True
            with self._lock:
                if (run.retained_holds and not run.cancelled
                        and any(e is got for e in self._entries.values())):
                    self._transfer_retained_holds(run.retained_holds, got)
                    run.retained_holds = []
                if got.split is None:
                    self._rehome_misses.pop(key, None)
                    wait = None
                else:
                    wait = self._rehome_miss(key, splits)
            if wait is None:
                _log.info("cluster: %s is loaded here whole", name)
            else:
                _log.warning("cluster: %s is split again: the whole model did not fit at "
                             "its load; the next try waits %.0f s idle", name, wait)
            return True
        finally:
            rehoming.reset(token)
            try:
                try:
                    # Keep run.kept visible on run during _rehome_learn disk I/O
                    # so a concurrent close_splits() can claim and unload it.
                    with self._lock:
                        should_learn = run.kept is not None and not run.kept.taken
                    if should_learn:
                        self._rehome_learn(run)
                finally:
                    with self._lock:
                        kept = run.kept
                        run.kept = None
                        leftover = list(run.retained_holds)
                        run.retained_holds.clear()
                        for h in leftover:
                            h._pool = None
                            h._entry = None
                    try:
                        if kept is not None and not kept.taken:
                            close_split_soon(kept)
                    finally:
                        try:
                            if leftover:
                                try:
                                    from gmlx.serve.patches.routes import _prune_preload_holds

                                    _prune_preload_holds(leftover)
                                except Exception:  # noqa: BLE001, S110 - standalone pool tests
                                    pass
                        finally:
                            self._rehome_over(run)
            finally:
                # The re-home's own hold, on every exit.
                if got is not None:
                    self.release(got)

    def _rehome_again(self, run: _Run, r: _Rebuild, again: dict, name: str, whole):
        """The whole load failed (``whole``): form the split again with its
        old plan over the segments kept, this Mac's share taking room from
        nothing. Returns its entry, or None, with one line, when this
        Mac's share does not load either and the model unloads."""
        with self._lock:
            if run.cancelled or run.kept is None:
                return None
            kept = run.kept
        share = int(kept.local.weight_bytes)
        broken = next((h.broken or f"{h.peer}: its link closed" for h in kept.hops
                       if h.broken or h.link.closed), None)
        pin = self.splits.pinned(kept.model_path) if self.splits is not None else None
        pin_differs = _pin_differs(pin, getattr(kept, "plan", None))
        why = ("the cluster stopped" if self.splits is None
               else "a new pin was set" if pin_differs
               else f"its segment on {broken}" if broken else None)
        if why is None:
            run.forming = True
            try:
                return self.acquire(kept.model_path, r.adapter_path, r.model_kind, **again)
            except _RehomeCancelled:
                return None
            except Exception as e:  # noqa: BLE001 - the model unloads; its request loads it
                short = getattr(e, "short_bytes", None)
                why = (f"this Mac's share of {_amount(share)} is {_amount(short, up=True)} "
                       "short of the room free now" if short
                       else f"this Mac's share of {_amount(share)} did not load: {e}")
        _log.warning("cluster: %s did not load whole: %s; its split did not form again: %s; "
                     "it unloads, and its next request loads it", name, whole, why)
        return None


def _pin_differs(pin, plan) -> bool:
    """True when ``pin`` constrains nodes or cuts that do not match ``plan``."""
    if pin is None or plan is None:
        return False
    if pin.nodes and tuple(pin.nodes) != tuple(plan.nodes):
        return True
    if pin.cuts and tuple(pin.cuts) != tuple(plan.cuts):
        return True
    return False


def _amount(n: float, *, up: bool = False) -> str:
    """``n`` bytes in GB to one decimal, or in whole MB below 0.1 GB,
    rounded up with ``up``."""
    if n >= 1e8:
        return f"{n / 1e9:.1f} GB"
    mb = n / 1e6
    return f"{math.ceil(mb) if up else round(mb)} MB"
