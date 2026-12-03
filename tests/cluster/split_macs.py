"""Macs that make splits, in one process: each a cluster node listening on
loopback, with a residency pool of fake stock loads, the hosting of the
segments its peers place on it and its side of the splits it makes, the
two paired both ways. A split's build loads this Mac's segment through
the serve bridge, so the entry's model runs the whole split forward; any
other build is a fake whole load. CPU only: the GGUFs are minted for the
test."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from types import SimpleNamespace

import mlx.core as mx

from gmlx.cluster.host import Hosting, resolve_in
from gmlx.cluster.listener import LOOPBACK
from gmlx.cluster.prepare import Splits
from gmlx.config import ClusterCfg, ModelClusterCfg
from gmlx.load.loader import load_model
from gmlx.serve.residency import _ResidencyPool, _RuntimeProxy
from test_residency import GB, _FakeOriginal

PROMPT = [[5, 9, 30, 41, 7, 60, 12]]
# Why a dense model can never fit a Mac, as the pool's static check says.
WONT = "its weights, 1000.0 GB, exceed this Mac's working budget of 64.0 GB"
DECODE = [[[11]], [[19]]]

# The env a build's load runs under, as the stock load reads it.
SEEN_ENV = ("MLX_VLM_GGUF_SPECULATIVE", "APC_DISK_PATH")


@dataclass
class Spec:
    """The fields of a resolved model a split decision reads."""

    cluster: ModelClusterCfg | None = None
    stream: str | None = None
    speculative: bool = False
    speculative_auto: bool = False
    adapters: tuple = ()
    asr: str | None = None
    mmproj: str | None = None
    mmproj_paired: bool = False
    chat_template: str | None = None
    rope_scaling: object = None
    loads: list = field(default_factory=list)

    def effective_adapters(self):
        return self.adapters


class Mac:
    """One node with a pool, its hosting and its splits."""

    def __init__(self, node, dirs, *, budget_gb=64, footprints=None):
        self.node = node
        self.loads: list = []
        self.proxy = _RuntimeProxy(_FakeOriginal())
        # The bytes in GB a whole load of each path holds, 1 by default.
        self.footprints = dict(footprints or {})

        def stock_get(model_path, adapter_path, *, model_kind="auto"):
            from gmlx.serve import bridge_vlm

            split = bridge_vlm.get_build_split()
            spec = bridge_vlm.get_build_spec()
            load = SimpleNamespace(path=model_path, split=split, spec=spec, model=None,
                                   env={k: os.environ.get(k) for k in SEEN_ENV})
            self.loads.append(load)
            # The serve bridge loads a split's mmproj unless the split
            # leaves out the one its folder paired.
            mmproj = (None if split is None or split.drop_vision
                      else getattr(spec, "mmproj", None))
            # The rope options reach the load as the serve bridge passes
            # them.
            rope = getattr(spec, "rope_scaling", None)
            model = (bridge_vlm.load_serveable_model(
                model_path, mmproj_path=mmproj, split=split,
                **({"rope_override": rope} if rope is not None else {}))[0]
                if split is not None else f"M:{model_path}")
            load.model = model
            self.proxy.apc_manager = f"APC:{model_path}"
            self.proxy.response_generator = f"RG:{model_path}"
            self.proxy.model_cache = {"cache_key": (model_path, adapter_path, model_kind),
                                      "model_path": model_path, "model": model}

        self.pool = _ResidencyPool(
            self.proxy, stock_get, lambda: True, int(budget_gb * GB), (),
            footprint_fn=lambda p: int(self.footprints.get(p, 1) * GB))
        self.hosting = Hosting(node.listener, self.pool, resolve_in(list(dirs)))
        self.splits = Splits(node.home, ClusterCfg(name=node.name, port=node.listener.port),
                             name=node.name)
        self.pool.splits = self.splits

    def acquire(self, path, spec=None, **kw):
        """A request's hold of ``path``, released at once."""
        entry = self.pool.acquire(path, None, "auto", build_spec=spec or Spec(), **kw)
        self.pool.release(entry)
        return entry

    def close(self):
        self.pool.splits = None
        for e in list(self.pool._entries.values()):
            if e.split is not None:
                e.split.close()
        self.pool.clear()
        self.hosting.close()


def wont_fit(monkeypatch, *macs):
    """The whole model can never fit these Macs, as the pool's check
    before any drain or eviction finds it (``_wont_fit``); whatever loads
    after the decision passes the gate, a whole load as well."""
    for mac in macs:
        monkeypatch.setattr(mac.pool, "_wont_fit", lambda *a, **k: WONT)


def pair_both(a, b):
    """``a`` and ``b`` listening on loopback, paired, each with the
    other's address on record."""
    for n in (a, b):
        if n.listener is None:
            n.listen()
    a.pair_to(b)
    rec = b.home.find(a.name)
    b.home.update_address(rec.node_id, LOOPBACK, a.listener.port)


def split_entry(mac, path):
    return next(e for e in mac.pool._entries.values()
                if e.model_path == path and e.kind == "chat")


def segments(mac):
    from gmlx.serve.residency_types import SEGMENT_KIND

    return [e for e in mac.pool._entries.values() if e.kind == SEGMENT_KIND]


def drive(model, caches):
    """The logits of a prompt and two decode steps."""
    out = [model(mx.array(PROMPT), cache=caches)]
    mx.eval(out)
    for step in DECODE:
        out.append(model(mx.array(step), cache=caches))
        mx.eval(out[-1])
    return out


def whole_logits(path):
    model, _, _ = load_model(path)
    return drive(model, model.make_cache())
