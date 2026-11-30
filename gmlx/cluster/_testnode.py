"""A cluster node in a process of its own, for tests:

    python -m gmlx.cluster._testnode --home DIR --name NAME --dir FOLDER

It reads the pairing store at ``--home``, listens on loopback at a port
the system picks, and hosts the segments its paired Macs place on it in a
residency pool of ``--budget-gb``, finding their GGUFs in each ``--dir``.
It prints ``port N`` on stdout once it listens, logs to stderr, and runs
until its stdin closes or it is killed. It is no part of gmlx's interface.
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gmlx.cluster._testnode",
                                 description="A cluster node for tests.")
    ap.add_argument("--home", required=True, help="The pairing store's folder.")
    ap.add_argument("--name", required=True, help="This node's name.")
    ap.add_argument("--dir", action="append", default=[], help="A folder of GGUFs.")
    ap.add_argument("--budget-gb", type=float, default=64.0,
                    help="The residency pool's budget, in GiB.")
    ap.add_argument("--read-resident", action="store_true",
                    help="Have the populate read a segment's tensors even when the page "
                         "cache holds them, as it reads a file it does not hold.")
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
    pool = _ResidencyPool(_RuntimeProxy(SimpleNamespace(metrics=None)), _no_whole_load,
                          lambda: True, int(a.budget_gb * (1 << 30)), ())
    lst = Listener(home, name=a.name, port=0, addresses=[LOOPBACK])
    hosting = Hosting(lst, pool, resolve_in(a.dir))
    if not lst.start():
        print(f"error: {lst.refusal or 'the listener did not start'}", file=sys.stderr)
        hosting.close()
        return 1
    print(f"port {lst.port}", flush=True)
    try:
        sys.stdin.read()
    finally:
        lst.stop()
        hosting.close()
        pool.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
