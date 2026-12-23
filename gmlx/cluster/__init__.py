"""Clusters: paired Macs on a Thunderbolt cable that split one model's
layers between them, so a model too big for one Mac runs.

A Mac with no peer paired runs exactly as it would without this package.
``docs/cluster.md`` is the guide and ``docs/internals/cluster.md`` the
design notes.
"""
from __future__ import annotations

import os

ENV = "GMLX_CLUSTER"

# The env keys a split reads as the server inherited them. A build window
# sets a model's keys in os.environ while it is open, so they are read
# once, before the server serves (``note_server_env``).
SERVER_KEYS = ("KV_BITS", "KV_QUANT_SCHEME")
_server_env: dict | None = None


def note_server_env() -> None:
    """Keep the ``SERVER_KEYS`` the server inherited. The serve path calls
    this before any model loads."""
    global _server_env
    _server_env = {k: os.environ[k] for k in SERVER_KEYS if k in os.environ}


def server_env(key: str) -> str | None:
    """``key``, one of ``SERVER_KEYS``, as the server inherited it. Read
    from os.environ when nothing noted it, as in a process that does not
    serve."""
    if _server_env is not None:
        return _server_env.get(key)
    return os.environ.get(key)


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
