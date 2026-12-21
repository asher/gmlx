"""Errors and reply status codes of the cluster protocol.

A reply frame carries a status: 0 is success, anything else names what the
peer refused. :class:`ClusterRemoteError` carries a non-zero status back to
the caller. A broken connection or a missed deadline is a
:class:`ClusterLinkError`, which closes the link. A restore that meets a
prefix snapshot the follower no longer holds is a :class:`ClusterCacheMiss`,
which the prefix cache treats as a miss and never as a link failure.
"""
from __future__ import annotations

from enum import IntEnum


class Status(IntEnum):
    """The ``status`` field of a reply header."""

    OK = 0
    E_PROTO = 1          # malformed frame, unknown op, op out of order
    E_AUTH = 2           # not paired, or the proof did not verify
    E_VERSION = 3        # protocol, gmlx, mlx-kquant or mlx versions differ
    E_SKEW = 4           # same versions, different gmlx source
    E_BUSY = 5           # shutting down or mid-eviction; retry with back-off
    E_MEMORY = 6         # out of memory while running an op
    E_NO_ROOM = 7        # the pool cannot place the load or the snapshot
    E_EVICTED = 8        # the segment was evicted; the link closes
    E_COORDINATOR = 9    # another Mac coordinates this model
    E_NOT_FOUND = 10     # unknown segment, cache handle or file
    E_STALE = 11         # a cache handle from an earlier link epoch
    E_REFUSED = 12       # a feature the segment does not support
    E_INTERNAL = 13      # an unexpected failure on the peer


class ClusterError(Exception):
    """Base of every cluster error."""


class ClusterLinkError(ClusterError):
    """The link to a peer broke: a socket error, a missed deadline, or a
    frame that did not parse. The link is closed when this is raised, and
    the requests that ride it fail."""

    def __init__(self, message: str, *, peer: str | None = None, timed_out: bool = False):
        super().__init__(message)
        self.peer = peer
        # The deadline of a request ran out, as opposed to the link breaking.
        self.timed_out = timed_out


class ClusterNoAnswer(ClusterLinkError):
    """The peer took the connection and sent no reply to HELLO before its
    deadline."""

    def __init__(self, message: str, *, peer: str | None = None):
        super().__init__(message, peer=peer, timed_out=True)


class ClusterProtocolError(ClusterLinkError):
    """A frame broke the wire format: bad magic, an unknown dtype, lengths
    that disagree, or a reply that does not echo its request."""


class ClusterFrameTooLarge(ClusterError):
    """A frame whose payload is larger than the memory this Mac has free,
    refused from its header. A receiver that read the rest and discarded
    it keeps the link and answers the request ``E_MEMORY``; otherwise the
    link closes as for any :class:`ClusterLinkError`. ``header`` is the
    frame's parsed header."""

    def __init__(self, message: str, *, header, room: int):
        super().__init__(message)
        self.header = header
        self.room = int(room)


class ClusterRemoteError(ClusterError):
    """The peer answered with a non-zero status. The link stays open unless
    the status is in ``CLOSING`` (``E_AUTH``, ``E_VERSION``, ``E_SKEW``,
    ``E_PROTO``, ``E_EVICTED``)."""

    def __init__(self, status: int, message: str = "", *, peer: str | None = None,
                 meta: dict | None = None):
        try:
            name = Status(status).name
        except ValueError:
            name = f"status {status}"
        super().__init__(f"{name}: {message}" if message else name)
        self.status = int(status)
        self.message = message
        self.peer = peer
        self.meta = dict(meta or {})


class ClusterMemoryError(ClusterRemoteError, RuntimeError):
    """The peer ran out of memory running the op (``E_MEMORY``). A
    RuntimeError too, so the engine's tick guard takes a FORWARD that met
    it for a command buffer that ran out of memory: the local layers ran,
    so the tick's caches are spoiled and every row requeues."""


class ClusterNoRoomError(ClusterMemoryError):
    """The peer refused the op for lack of room (``E_NO_ROOM``). Subclasses
    ClusterMemoryError (and RuntimeError) so the engine's tick guard contains
    a FORWARD that hit it instead of failing every request on the split."""


class ClusterCommandBufferError(ClusterRemoteError, RuntimeError):
    """A command buffer failed on the peer for a reason other than memory
    while it ran the op (``E_INTERNAL`` with ``command_buffer`` true in
    its meta). A RuntimeError too, so the engine's tick guard takes it as
    it takes a GPU fault on this Mac: the step's outputs and the stores of
    its window are not valid."""


def remote_error(status: int, message: str = "", *, peer: str | None = None,
                 meta: dict | None = None) -> ClusterRemoteError:
    """The error of a peer's answer of ``status``."""
    cls = ClusterRemoteError
    if int(status) == Status.E_MEMORY:
        cls = ClusterMemoryError
    elif int(status) == Status.E_NO_ROOM:
        cls = ClusterNoRoomError
    elif int(status) == Status.E_INTERNAL and (meta or {}).get("command_buffer") is True:
        cls = ClusterCommandBufferError
    return cls(status, message, peer=peer, meta=meta)


class ClusterRefusal(ClusterError):
    """A model that ``cluster: always`` asks to split cannot be split. The
    message names the setting that keeps it on one Mac."""


class ClusterCacheMiss(ClusterError):
    """A prefix-cache restore met a snapshot handle the follower no longer
    holds, evicted or from an earlier link. The caller drops the entry and
    prefills from zero."""


# Statuses after which the follower closes the connection.
CLOSING = frozenset({Status.E_AUTH, Status.E_VERSION, Status.E_SKEW,
                     Status.E_PROTO, Status.E_EVICTED})


class NeedsPeers(Exception):
    """Raised by a build under the build lock: the model does not fit this
    Mac (``short`` says why), so the acquire makes the split with no lock
    held and builds again (``gmlx.cluster.prepare``). Not a ClusterError:
    nothing failed."""

    def __init__(self, short: str, room_bytes: int | None = None):
        super().__init__(short)
        self.short = short
        # When the model is short of the memory free now: the bytes the
        # measure found for it, which cap this Mac's share of the split.
        self.room_bytes = room_bytes


class SplitYielded(Exception):
    """Raised by a split's build when this Mac answered the LOAD of a Mac
    of a lower node id that is making a split of the same model: the
    acquire unloads this Mac's hops with no lock held and loads the model
    as it does without a cluster (``gmlx.cluster.prepare``). Not a
    ClusterError: nothing failed."""

    def __init__(self, coordinator: str):
        super().__init__(coordinator)
        self.coordinator = coordinator


class SplitDeferred(Exception):
    """Raised by the build of a split made for a resident set short of the
    memory free now, when its own gate defers too: the acquire unloads the
    hops with no lock held and loads the model as it does without a
    cluster, its experts streamed (``gmlx.cluster.prepare``). Not a
    ClusterError: nothing failed."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why
