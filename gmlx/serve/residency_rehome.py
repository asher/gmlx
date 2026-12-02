"""The residency pool's re-home of a split model: once the whole model fits
this Mac again, an idle split closes and the model loads here whole.

A model splits when it does not fit this Mac at its load, which may be
while another process holds memory. Once that memory frees, the split
would stay until the model unloads. On the reaper's tick, with no request
in flight, a split that has had no request for ``cluster.rehome_idle_s``
(0 turns this off) is re-homed when the live config still loads its id
under the split's load signature, under ``cluster: auto``, with no pin set
at run time, and the whole model fits now by the checks its cold load
makes, each with the split's own bytes read as freed: the working budget
(``_wont_fit``), the pool's byte budget without evicting another model,
the keep check of a MoE and the measured gate. Those checks are a
question: judged once, with nothing logged or taken, and the residency
keep-alive left beating. The split closes and the model loads whole at
once, on the reaper's thread, through the acquire that built the split
(``rehoming``). That load takes room from nothing: where it would evict a
model, drain a paired Mac's segment or take its snapshots, or where its
measure defers, the split forms again, so the model stays served. When
the split cannot form again, the load defers, and the model's next
request loads it.

A question that finds the whole model short, or a re-home that ends
split, doubles that model's wait, counted from the later of its last
request and that try, up to ``REHOME_BACKOFF_MAX_S``. One that ends whole,
or the model's unload, resets it. A re-home is no use of the model: the
entry it loads keeps the split's last access and LRU place, so its TTL
runs on.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from gmlx.cluster.errors import NeedsPeers

from .capacity import _defer
from .residency_footprint import _plain_footprint, text_adapter_bytes
from .residency_types import _Entry, _log, building_split, rehoming, rehoming_whole

# The longest a model whose re-homes end split waits between tries.
REHOME_BACKOFF_MAX_S = 3600.0
# The misses in a row past which the wait no longer grows.
_MISSES_MAX = 16


@dataclass(frozen=True)
class _Rebuild:
    """The acquire that built a split model, which loads it whole."""

    adapter_path: Any
    model_kind: str
    extra: tuple
    ttl: float | None
    env: dict | None
    build_spec: Any
    loaded_as: str | None


class _Rehome:
    """Load a split model whole once it fits this Mac."""

    def rehome_idle(self) -> list:
        """Re-home each idle split model that fits this Mac whole now, as
        the module says. Returns the paths whose split it closed. Called
        on the reaper's tick; directly callable in tests."""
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
        """The spec the live config gives the id that loaded ``entry``,
        when it still loads that file under the entry's load signature;
        None when a reload changed or removed it, and the split stays until
        it unloads. A pool with no config registered keeps the spec the
        entry loaded with."""
        from . import bridge_vlm

        r = entry.rebuild
        if bridge_vlm.server_config() is None:
            return r.build_spec
        if not r.loaded_as:
            return None
        try:
            path, spec = bridge_vlm.resolve_request_model(r.loaded_as)
        except Exception:  # noqa: BLE001 - an id the config no longer resolves
            return None
        if path != entry.model_path or tuple(spec.load_signature()) != tuple(r.extra):
            return None
        return spec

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
        nothing is logged or taken, and the keep-alive is not yielded."""
        r = entry.rebuild
        path = entry.model_path
        file_bytes, whole = self._price(path, r.model_kind, r.build_spec, r.env)
        if self._wont_fit(path, file_bytes, r.env, r.build_spec) is not None:
            return False
        with self._lock:
            if self._entries.get(entry.cache_key) is not entry:
                return False
            mine = self._entry_bytes(entry)
            if self._over_capacity(whole, self._resident_bytes() - mine,
                                   len(self._entries) - 1):
                return False
        keep = self._keep_check(path, r.env, r.build_spec, freeing=mine, ask=True)
        if keep is not None and not keep[0].fits:
            return False
        gate = _plain_footprint(path, file_bytes, r.env) + text_adapter_bytes(r.build_spec)
        return self._gate_short(gate, path, freeing=mine, ask=True) is None

    def _rehome_room(self, incoming: int, model_path) -> None:
        """Under _lock, before a cold load takes room: a re-home's whole
        load (``rehoming_whole``) takes it from nothing. One that the
        pool's byte budget or count cap does not fit as it stands makes its
        split again; when the split cannot form again, it defers."""
        if not rehoming_whole() or not self._over_capacity(incoming):
            return
        prep = building_split.get()
        if prep is not None and not prep.tried:
            raise NeedsPeers("the whole model does not fit beside the models resident here")
        _defer(f"model load deferred: {os.path.basename(str(model_path))} does not fit "
               "beside the models resident here, and its split did not form again; a "
               "split model that loads whole once it fits unloads no other model",
               quiet=True)

    def _rehome_carry(self, entry: _Entry) -> None:
        """Under _lock, at a cold load's insert: a re-home's own load keeps
        the split's last access and LRU place."""
        was = rehoming.get()
        if was is not None and was.cache_key == entry.cache_key:
            entry.last_access, entry.seq = was.last_access, was.seq

    def _rehome_miss(self, key, splits) -> float:
        """Under _lock: one more re-home in a row of the model of ``key``
        that did not end whole, at the pool's time now. Returns its next
        wait."""
        n = min(self._rehome_misses.get(key, (0, 0.0))[0] + 1, _MISSES_MAX)
        self._rehome_misses[key] = (n, self._time_fn())
        return self._rehome_wait(n, splits)

    def _rehome(self, entry: _Entry, splits) -> bool:
        """Close ``entry``'s split and load the model whole, when it fits.
        Returns whether the split closed."""
        path = entry.model_path
        key = entry.cache_key
        name = os.path.basename(str(path))
        if not self._rehome_fits(entry):
            with self._lock:
                if self._entries.get(key) is not entry:
                    return False
                wait = self._rehome_miss(key, splits)
            _log.info("cluster: %s does not fit this Mac whole yet; it stays split, and the "
                      "next try waits %.0f s idle", name, wait)
            return False
        r = entry.rebuild
        released: list = []
        torn: list = []
        # The entry's unload keeps its misses (``_detach``).
        token = rehoming.set(entry)
        try:
            with self._teardown_window(released, lambda e: e is entry):
                try:
                    with self._lock:
                        # A request or a pin since the question keeps the
                        # split, with no miss.
                        if (self._entries.get(key) is not entry
                                or entry.busy > entry.retained or entry.draining
                                or self._server_in_flight() != 0
                                or splits.pinned(path) is not None):
                            return False
                        self._detach(entry, torn)
                        self._publish()
                finally:
                    self._teardown_all(torn, released)
            _log.warning("cluster: %s fits this Mac whole now: its split is closed and it "
                         "loads here whole", name)
            try:
                got = self.acquire(path, r.adapter_path, r.model_kind, ttl=r.ttl,
                                   cache_key_extra=r.extra, env=r.env,
                                   build_spec=r.build_spec, loaded_as=r.loaded_as)
            except Exception as e:
                with self._lock:
                    self._rehome_misses.pop(key, None)
                _log.warning("cluster: %s did not load after its split closed (%s); the "
                             "next request loads it", name, e)
                return True
        finally:
            rehoming.reset(token)
        try:
            with self._lock:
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
        finally:
            self.release(got)
        return True
