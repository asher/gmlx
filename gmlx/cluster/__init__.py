"""Clusters: paired Macs on a Thunderbolt cable that split one model's
layers between them, so a model too big for one Mac runs.

A Mac with no peer paired runs exactly as it would without this package.
``docs/cluster.md`` is the guide and ``docs/internals/cluster.md`` the
design notes.
"""
from __future__ import annotations

import os

ENV = "GMLX_CLUSTER"


def off_by_env() -> bool:
    """``GMLX_CLUSTER=0`` turns the cluster off in this process."""
    return os.environ.get(ENV, "").strip().lower() in ("0", "false", "no", "off")


def enabled(cfg, home=None) -> bool:
    """Whether this process runs the cluster: ``cluster.enabled`` when set,
    else on when a peer is paired. ``GMLX_CLUSTER=0`` wins over both."""
    if off_by_env():
        return False
    want = getattr(cfg, "enabled", None)
    if want is not None:
        return bool(want)
    from .pairing import ClusterHome

    return (home or ClusterHome()).has_peers()
