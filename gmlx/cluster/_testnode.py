"""A cluster node in a process of its own, for tests:

    python -m gmlx.cluster._testnode --home DIR --name NAME --dir FOLDER

It reads the pairing store at ``--home``, listens on loopback at a port
the system picks, and hosts the segments its paired Macs place on it in a
residency pool of ``--budget-gb``, finding their GGUFs in each ``--dir``.
With ``--push-dir`` it takes the GGUFs its paired Macs push, into that
folder, which it looks in first, and keeps ``--push-reserve-gb`` free.
It prints ``port N`` on stdout once it listens, logs to stderr, and runs
until its stdin closes or it is killed. With ``--coordinate`` it makes
splits as well: each line ``load PATH`` on its stdin loads the GGUF at
PATH under ``cluster: always``, cut at each ``--cut``, and prints
``loaded split NODES``, ``loaded whole``, or ``error`` and why. It is no
part of gmlx's interface.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def _no_whole_load(model_path, adapter_path, *, model_kind="auto"):
    raise RuntimeError(f"a test node loads segments only, not {os.path.basename(model_path)}")


def _prod_wire():
    """Install the runtime seams ``gmlx serve`` installs, once per child
    process: the server bridge, a ``_RuntimeProxy`` across every server
    module holding the stock singleton, and stock ``get_cached_model`` /
    ``unload_model_sync``."""
    import importlib

    app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    if not hasattr(_prod_wire, "proxy"):
        from gmlx.serve import bridge_vlm
        from gmlx.serve.residency import _RUNTIME_MODULES, _RuntimeProxy

        real = sys.modules["gmlx._vendor.mlx_vlm.server.runtime"].runtime
        proxy = _RuntimeProxy(real)
        for modname in _RUNTIME_MODULES:
            mod = sys.modules.get(modname)
            if mod is not None and getattr(mod, "runtime", None) is real:
                setattr(mod, "runtime", proxy)
        bridge_vlm.install_gguf_server_bridge()
        _prod_wire.proxy = proxy
        _prod_wire.get = app.get_cached_model
        _prod_wire.unload = app.unload_model_sync
    return _prod_wire


def _serve_load(get_cached_model):
    """The stock load of a node that coordinates: through ``gmlx serve``'s
    real ``get_cached_model`` path."""

    def load(model_path, adapter_path, *, model_kind="auto"):
        get_cached_model(model_path, adapter_path, model_kind=model_kind)

    return load


def _load(pool, path: str, cuts) -> str:
    """One ``load PATH`` line: the model under ``cluster: always``, released
    at once. Returns the reply line."""
    from gmlx.config import ModelClusterCfg, ResolvedModel

    spec = ResolvedModel(id=os.path.basename(path), path=path, sampling={}, load={},
                         cache={}, system=None, speculative=False, mmproj=None,
                         draft_gguf=None, pin=False, ttl_s=None,
                         cluster=ModelClusterCfg(split="always", cuts=tuple(cuts)))
    try:
        entry = pool.acquire(path, None, "auto", build_spec=spec)
    except Exception as e:  # noqa: BLE001 - the test reads the line
        return f"error {e}"
    pool.release(entry)
    if entry.split is None:
        return "loaded whole"
    return f"loaded split {','.join(entry.split.plan.nodes)}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gmlx.cluster._testnode",
                                 description="A cluster node for tests.")
    ap.add_argument("--home", required=True, help="The pairing store's folder.")
    ap.add_argument("--name", required=True, help="This node's name.")
    ap.add_argument("--dir", action="append", default=[], help="A folder of GGUFs.")
    ap.add_argument("--push-dir", default=None,
                    help="Take the GGUFs paired Macs push, into this folder.")
    ap.add_argument("--push-reserve-gb", type=float, default=20.0,
                    help="The free disk space, in GiB, a push must leave.")
    ap.add_argument("--budget-gb", type=float, default=64.0,
                    help="The residency pool's budget, in GiB.")
    ap.add_argument("--read-resident", action="store_true",
                    help="Have the populate read a segment's tensors even when the page "
                         "cache holds them, as it reads a file it does not hold.")
    ap.add_argument("--coordinate", action="store_true",
                    help="Make splits too: load the GGUF each line 'load PATH' on stdin "
                         "names, under cluster: always.")
    ap.add_argument("--cut", type=int, action="append", default=[],
                    help="A layer the splits of --coordinate cut at.")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(name)s %(levelname)s %(message)s")
    import mlx.core as mx

    if os.environ.get("KQUANT_FORCE_CPU"):
        mx.set_default_device(mx.cpu)
    if a.read_resident:
        from gmlx.load import populate

        populate._POPULATE_SKIP_RESIDENT = float("inf")
    from gmlx.cluster.host import Hosting, resolve_in
    from gmlx.cluster.listener import LOOPBACK, Listener
    from gmlx.cluster.pairing import ClusterHome
    from gmlx.serve.residency import _ResidencyPool, _RuntimeProxy

    home = ClusterHome(Path(a.home))
    if a.coordinate:
        wire = _prod_wire()
        proxy, stock_get, unload = wire.proxy, _serve_load(wire.get), wire.unload
    else:
        proxy = _RuntimeProxy(SimpleNamespace(metrics=None))
        stock_get, unload = _no_whole_load, lambda: True
    pool = _ResidencyPool(proxy, stock_get, unload, int(a.budget_gb * (1 << 30)), ())
    lst = Listener(home, name=a.name, port=0, addresses=[LOOPBACK])
    hosting = Hosting(lst, pool, resolve_in([*([a.push_dir] if a.push_dir else []), *a.dir]))
    if a.push_dir:
        from gmlx.cluster.push import GB, Receiver

        Receiver(lst, os.path.abspath(a.push_dir), int(a.push_reserve_gb * GB),
                 model_dirs=a.dir)
    if not lst.start():
        print(f"error: {lst.refusal or 'the listener did not start'}", file=sys.stderr)
        hosting.close()
        return 1
    if a.coordinate:
        from gmlx.cluster.prepare import Splits
        from gmlx.config import ClusterCfg

        pool.splits = Splits(home, ClusterCfg(name=a.name, port=lst.port), name=a.name)
    print(f"port {lst.port}", flush=True)
    try:
        for line in sys.stdin:
            words = line.split()
            if a.coordinate and len(words) == 2 and words[0] == "load":
                print(_load(pool, words[1], a.cut), flush=True)
    finally:
        pool.splits = None
        lst.stop()
        hosting.close()
        pool.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
