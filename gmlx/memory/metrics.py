"""Builders for the /v1/metrics memory section."""

from __future__ import annotations

import logging
import sys

from . import ceiling as _ceiling
from . import limits as _limits
from . import owners as _owners
from . import policy as _policy

_log = logging.getLogger(__name__)


def governor_stats() -> dict:
    """Live governor statistics snapshot for /v1/metrics and readiness."""
    return _policy.governor_stats()


def readiness_pressure() -> bool:
    """Whether memory pressure makes the server not ready."""
    return governor_stats().get("band") in ("orange", "red")


def memory_view(failed=None) -> dict:
    """Build the /v1/metrics memory section.

    Each part is isolated: a part that raises is omitted and ``failed(name)``
    is called so ``metrics.section_errors_total`` counts it.
    """
    out: dict = {}

    def part(name: str, build) -> None:
        try:
            build()
        except Exception:
            if failed is not None:
                failed(name)
            else:
                _log.debug("memory view: %s unavailable", name, exc_info=True)

    def ceiling() -> None:
        out.update(_ceiling.ceiling_in_force() or {})

    def machine() -> None:
        out["machine"] = _owners.machine_view()

    def owners() -> None:
        out["owners"], out["mlx_unowned_bytes"] = _owners.owners_view()

    def planned() -> None:
        own = _ceiling.own_wired_bytes()
        out["own_wired_planned_bytes"] = None if own is None else int(own)

    def table() -> None:
        mod = sys.modules.get("gmlx.stream.table_readahead")
        out["table_cache_bytes"] = (
            None if mod is None else mod.table_cache_bytes()
        )

    def limits_now() -> None:
        out["limits"] = _limits.limits_snapshot()

    part("memory.ceiling", ceiling)
    part("memory.machine", machine)
    part("memory.owners", owners)
    part("memory.own_wired_planned", planned)
    part("memory.table_cache", table)
    part("memory.limits", limits_now)
    return out
