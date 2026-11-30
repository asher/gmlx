"""A split over a follower in a process of its own: a child node on
loopback (``gmlx.cluster._testnode``) loads its segment of a minted GGUF
from the file, and the split's logits equal the whole model's through
prefill and decode at one row and at three, with a row joined and rows
filtered. Killing the child fails the next forward with a link error well
within the timeout, and breaks the split. The child's load line says how
long the count its LOAD reports stood still at the end of the load, with
the populate and without it. CPU only."""
from __future__ import annotations

import importlib
import os
import re
import select
import subprocess
import sys
import time

import pytest

import mlx.core as mx

import gmlx
from gmlx.cluster.errors import ClusterLinkError
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.link import Timeouts
from gmlx.cluster.listener import LOOPBACK
from gmlx.config import ModelClusterCfg
from gmlx.load.loader import load_model
from split_macs import Mac, Spec, pair_both
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
ALWAYS = ModelClusterCfg(split="always", cuts=(2,))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(gmlx.__file__)))
P1 = [5, 9, 30, 41, 7, 60, 12]
P2 = [3, 8, 22, 17, 50, 2, 33]
P3 = [14, 27, 4, 55, 9]
LOAD_LINE = re.compile(r"cluster: layers 2-4 of tiny\.gguf loaded in ([0-9.]+) s; the populate "
                       r"counted (\d+) tensor bytes, and the count stood still for the last "
                       r"([0-9.]+) s")


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("two") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


def _child(tmp_path, home, folder, warm):
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "child-data"),
               PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH"))
                                          if p))
    env.pop("GMLX_CLUSTER_LOG", None)
    if warm is not None:
        env["GMLX_RESIDENCY_WARM"] = warm
    else:
        env.pop("GMLX_RESIDENCY_WARM", None)
    err = open(tmp_path / "child.log", "wb")
    # The minted file is in the page cache, which the populate skips.
    populate = ["--read-resident"] if warm is None else []
    proc = subprocess.Popen(
        [sys.executable, "-m", "gmlx.cluster._testnode", "--home", str(home.path),
         "--name", "beta", "--dir", folder, *populate],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env)
    err.close()
    ready, _, _ = select.select([proc.stdout], [], [], 120)
    line = proc.stdout.readline().decode() if ready else ""
    if not line.startswith("port "):
        proc.kill()
        proc.wait(30)
        pytest.fail(f"the child node did not start: {line!r}\n"
                    f"{(tmp_path / 'child.log').read_text()[-2000:]}")
    return proc, int(line.split()[1])


def _step(model, toks, caches):
    out = model(mx.array(toks), cache=caches)
    out = getattr(out, "logits", out)
    mx.eval(out)
    return out


def _one_row(model):
    caches = model.make_cache()
    outs = [_step(model, [P1], caches)]
    for tok in (11, 19, 40):
        outs.append(_step(model, [[tok]], caches))
    return outs


def _three_rows(model):
    main = ar._make_cache(model, [0, 2])
    outs = [_step(model, [P1, [0, 0] + P3], main)]
    for toks in ([[11], [19]], [[40], [6]]):
        outs.append(_step(model, toks, main))
    new = ar._make_cache(model, [0])
    outs.append(_step(model, [P2], new))
    main = ar._extend_cache(main, new)
    for toks in ([[7], [8], [9]], [[21], [22], [23]]):
        outs.append(_step(model, toks, main))
    keep = mx.array([0, 2], mx.int32)
    for c in main:
        c.filter(keep)
    for toks in ([[31], [32]], [[41], [42]]):
        outs.append(_step(model, toks, main))
    return outs


def _same(want, got, what):
    assert len(want) == len(got), what
    for i, (u, v) in enumerate(zip(want, got)):
        assert u.shape == v.shape and mx.array_equal(u, v), f"{what} step {i}"


@pytest.mark.parametrize("warm", [None, "0"], ids=["populate", "no-populate"])
def test_a_follower_in_its_own_process_runs_the_split_as_the_whole_model(
        make_node, gguf, tmp_path, warm):
    path = gguf[0]
    folder = os.path.dirname(path)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, folder, warm)
    alpha = None
    try:
        beta = a.home.find("beta")
        a.home.update_address(beta.node_id, LOOPBACK, port)
        alpha = Mac(a, [folder])
        entry = alpha.acquire(path, Spec(cluster=ALWAYS))
        split = entry.split
        assert split is not None and split.plan.nodes == ("alpha", "beta")
        whole, _, _ = load_model(path)
        _same(_one_row(whole), _one_row(split.owner), "one row")
        _same(_three_rows(whole), _three_rows(split.owner), "three rows")
        proc.kill()
        proc.wait(30)
        timeout_s = Timeouts().timeout_s
        t0 = time.monotonic()
        with pytest.raises(ClusterLinkError):
            _one_row(split.owner)
        took = time.monotonic() - t0
        assert took < timeout_s
        assert split.broken is not None and split.broken.startswith("beta: ")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
        proc.stdin.close()
        if alpha is not None:
            alpha.close()
    log = (tmp_path / "child.log").read_text()
    (got,) = LOAD_LINE.findall(log)
    loaded_s, nbytes, still_s = float(got[0]), int(got[1]), float(got[2])
    assert (nbytes > 0) is (warm is None)
    # The LOAD fails once its count stands still for timeout_s.
    assert still_s < timeout_s / 2
    print(f"segment load, {'populate' if warm is None else 'GMLX_RESIDENCY_WARM=0'}: "
          f"{loaded_s:.2f} s, {nbytes} bytes counted, still for the last {still_s:.2f} s; "
          f"the forward after the kill failed in {took:.2f} s")
