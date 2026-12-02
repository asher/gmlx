"""The residency pool's re-home of a split model: once the whole model fits
this Mac again, an idle split closes and the model loads here whole.

A model splits when it does not fit this Mac at its load, which may be
while another process holds memory. Once that memory frees, the split
would stay until the model unloads. On the reaper's tick, with no request
in flight, a split that has had no request for ``cluster.rehome_idle_s``
(0 turns this off), under ``cluster: auto`` with no pin set at run time,
is re-homed when the whole model fits now by the checks its cold load
makes, each with the split's own bytes read as freed: the working budget
(``_wont_fit``), the pool's byte budget without evicting another model,
the measured gate and, for a MoE, the keep check. The split closes and the
model loads whole at once, on the reaper's thread, through the acquire
that built the split. A whole load the measure then defers makes the split
again (``rehoming``), so the model stays served. A re-home that ends split
doubles that model's idle wait, up to ``REHOME_BACKOFF_MAX_S``; one that
ends whole resets it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .residency_footprint import _plain_footprint, text_adapter_bytes
from .residency_types import _Entry, _log, rehoming

# The longest a model whose re-homes end split waits between tries.
REHOME_BACKOFF_MAX_S = 3600.0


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
            due = [e for e in self._entries.values()
                   if self._rehome_due(e, now, splits)]
        return [e.model_path for e in due if self._rehome(e, splits)]

    def _rehome_wait(self, model_path, splits) -> float:
        n = self._rehome_misses.get(model_path, 0)
        return min(REHOME_BACKOFF_MAX_S, splits.ccfg.rehome_idle_s * (2 ** n))

    def _rehome_due(self, entry: _Entry, now: float, splits) -> bool:
        """Under _lock: whether ``entry`` is a split model idle past its
        wait, which its settings let load whole."""
        split, r = entry.split, entry.rebuild
        if (not entry.is_chat or split is None or r is None or split.broken
                or entry.draining or entry.busy > entry.retained):
            return False
        if now - entry.last_access < self._rehome_wait(entry.model_path, splits):
            return False
        setting = getattr(r.build_spec, "cluster", None)
        policy = getattr(setting, "split", None) or splits.ccfg.split or "auto"
        return policy == "auto" and splits.pinned(entry.model_path) is None

    def _rehome_fits(self, entry: _Entry) -> bool:
        """Whether the whole model fits this Mac now by the checks its
        cold load makes, with the split's bytes read as freed."""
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
        return self._gate_short(gate, path, freeing=mine) is None

    def _rehome(self, entry: _Entry, splits) -> bool:
        """Close ``entry``'s split and load the model whole, when it fits.
        Returns whether the split closed."""
        if not self._rehome_fits(entry):
            return False
        r = entry.rebuild
        path = entry.model_path
        name = os.path.basename(str(path))
        released: list = []
        torn: list = []
        with self._teardown_window(released, lambda e: e is entry):
            try:
                with self._lock:
                    if (self._entries.get(entry.cache_key) is not entry
                            or entry.busy > entry.retained or entry.draining):
                        return False
                    self._detach(entry, torn)
                    self._publish()
            finally:
                self._teardown_all(torn, released)
        _log.warning("cluster: %s fits this Mac whole now: its split is closed and it "
                     "loads here whole", name)
        token = rehoming.set(True)
        try:
            got = self.acquire(path, r.adapter_path, r.model_kind, ttl=r.ttl,
                               cache_key_extra=r.extra, env=r.env,
                               build_spec=r.build_spec, loaded_as=r.loaded_as)
        except Exception as e:
            _log.warning("cluster: %s did not load after its split closed (%s); the next "
                         "request loads it", name, e)
            return True
        finally:
            rehoming.reset(token)
        try:
            if got.split is None:
                self._rehome_misses.pop(path, None)
                _log.info("cluster: %s is loaded here whole", name)
            else:
                self._rehome_misses[path] = self._rehome_misses.get(path, 0) + 1
                _log.warning("cluster: %s is split again: the whole model did not fit at "
                             "its load; the next try waits %.0f s idle", name,
                             self._rehome_wait(path, splits))
        finally:
            self.release(got)
        return True
