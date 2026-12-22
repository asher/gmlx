"""One node's share of a split model: layers ``[start, end)`` and the
GGUF tensors they read.

A segment reads ``blk.N.*`` for its own layers, plus any block tensor its
adapter names in ``segment_extra_tensors``. The coordinator's segment
(``Segment.on_coordinator``) also reads the embedding and the head. Every tensor outside the blocks that is neither (rope factors and
the like) is read by every segment, since its layers may use it.

``gmlx.load.loader.load_model(..., segment=)`` passes the tensors a
segment does not hold to the wire loader as ``extra_skip``, so they get
no mmap view, and prunes the built model to the segment before its
weights load.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass

from .contract import ClusterSpec

_BLOCK = re.compile(r"^blk\.(\d+)\.")


def block_of(name: str) -> int | None:
    """The layer of GGUF tensor ``name`` (``blk.N.``), or None."""
    m = _BLOCK.match(name)
    return int(m.group(1)) if m else None


def _matches(name: str, patterns) -> bool:
    # A planar INT8 weight's scales (``X.qscale``) go where ``X.weight`` goes.
    if name.endswith(".qscale"):
        name = name[: -len(".qscale")] + ".weight"
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


@dataclass(frozen=True)
class Segment:
    """Layers ``[start, end)`` of an ``n_layers`` trunk, with the tensor
    patterns of its adapter's ClusterSpec."""

    start: int
    end: int
    n_layers: int
    embed_tensors: tuple[str, ...] = ClusterSpec.embed_tensors
    head_tensors: tuple[str, ...] = ClusterSpec.head_tensors
    extra_tensors: tuple[str, ...] = ()
    coordinator: bool | None = None

    def __post_init__(self):
        if not 0 <= self.start < self.end <= self.n_layers:
            raise ValueError(f"segment [{self.start}, {self.end}) is not a range of "
                             f"the {self.n_layers} layers")

    @classmethod
    def of(cls, spec: ClusterSpec, start: int, end: int, *,
           coordinator: bool | None = None) -> "Segment":
        return cls(start, end, spec.n_layers, tuple(spec.embed_tensors),
                   tuple(spec.head_tensors), tuple(spec.segment_extra_tensors),
                   coordinator=coordinator)

    @property
    def on_coordinator(self) -> bool:
        return (self.start == 0) if self.coordinator is None else bool(self.coordinator)

    @property
    def layers(self) -> range:
        return range(self.start, self.end)

    def holds(self, name: str) -> bool:
        """Whether this segment reads GGUF tensor ``name``."""
        b = block_of(name)
        if b is not None:
            return self.start <= b < self.end or _matches(name, self.extra_tensors)
        if _matches(name, self.embed_tensors + self.head_tensors):
            return self.on_coordinator
        return True

    def skip(self, names) -> list[str]:
        """The names of ``names`` this segment does not read, sorted."""
        return sorted(n for n in names if not self.holds(n))


def split(spec: ClusterSpec, cuts, *, coordinator_index: int = 0) -> list[Segment]:
    """The segments of ``spec``'s trunk cut at ``cuts``. Raises ValueError
    for a cut that is not legal for the adapter or out of order."""
    cuts = tuple(int(c) for c in cuts)
    if list(cuts) != sorted(set(cuts)):
        raise ValueError(f"cuts {list(cuts)} must rise")
    bad = [c for c in cuts if c not in spec.cuts]
    if bad:
        raise ValueError(f"cut {bad[0]} is not a legal cut of this model "
                         f"(legal: {_ranges(spec.cuts)})")
    bounds = (0, *cuts, spec.n_layers)
    return [Segment.of(spec, s, e, coordinator=(i == coordinator_index))
            for i, (s, e) in enumerate(zip(bounds, bounds[1:]))]


def _ranges(cuts) -> str:
    """``1-3, 5`` for (1, 2, 3, 5)."""
    out, run = [], []
    for c in cuts:
        if run and c != run[-1] + 1:
            out.append(run)
            run = []
        run.append(c)
    if run:
        out.append(run)
    return ", ".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in out) or "none"


def segment_adapter(model, model_type: str | None, segment: Segment):
    """The adapter that loads ``segment`` of ``model``. Raises
    ClusterRefusal for a model type with none, a trunk the adapter does
    not know, or a layer count other than the one the segment was planned
    for."""
    from .contract import adapter_for, unsupported_reason
    from .errors import ClusterRefusal

    adapter = adapter_for(model_type or "")
    if adapter is None:
        raise ClusterRefusal(f"{model_type} is not split: {unsupported_reason(model_type or '')}")
    adapter.check(model)
    n = adapter.spec(adapter.trunk_of(model)).n_layers
    if n != segment.n_layers:
        raise ClusterRefusal(f"the segment was planned for {segment.n_layers} layers, "
                             f"and this model has {n}")
    return adapter


def wire_skip(shards, segment: Segment) -> list[str]:
    """The tensors of ``shards`` that ``segment`` does not read. Reads
    only the headers."""
    from gmlx.load.headerscan import scan_gguf

    names = [t.name for s in shards for t in scan_gguf(s, array_limit=0).tensors]
    return segment.skip(names)


def held_bytes(shards, segment: Segment, env=None) -> int:
    """The bytes of the tensors of ``shards`` that ``segment``'s load holds:
    those it reads, less the lookup tables it reads from the file, by the
    rule a whole load follows (``table_pread.deferred_tables``) under the
    table setting in ``env`` (None reads os.environ). Reads only the
    headers."""
    from gmlx.envflags import env_value
    from gmlx.load.headerscan import scan_gguf
    from gmlx.stream.table_pread import deferred_tables
    from gmlx.stream.table_stream import segment_table_context

    shards = list(shards)
    scans = [scan_gguf(s, array_limit=0) for s in shards]
    arch = scans[0].kv.get("general.architecture") if scans else None
    tbl = env_value("GMLX_STREAM_PLE", env)
    # Isolate pricing from process-global _FORCED, _FOR_MEMORY and _HOLD_ALLOWED
    # latches set by concurrent local chat builds.
    with segment_table_context(shards[0] if shards else None, tbl):
        unheld = deferred_tables(shards, arch, holds=segment.holds, env=env,
                                 latched=False) if arch else {}
    return sum(int(t.nbytes) for h in scans for t in h.tensors
               if segment.holds(t.name) and t.name not in unheld)
