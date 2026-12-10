"""A Qwen4 load widens MLX's eval tape before the process's first eval.
MLX then orders 30 independent two-op chains breadth first (one barrier
stage) where the default width orders them depth first (several). A width
in the environment wins, and another arch keeps the default. Each probe
arm is its own process, since MLX reads the width once. The three load
paths set it when the header names the arch, before any tensor is read."""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import mlx.core as mx
import pytest

import gmlx.load.loader as loader
import gmlx.load.vlm as vlm
import gmlx.spec.mtp_load as mtp_load
from gmlx.load import loadlog

_PROBE = """
import os
import mlx.core as mx
import mlx_kquant as kq
from gmlx.load.preflight import widen_eval_tape
widen_eval_tape({arch!r})
xs = [mx.arange(1024, dtype=mx.float32) + float(i) for i in range(30)]
bs = [mx.sin(x * 2.0) + 1.0 for x in xs]
kq.encoder_trace_begin()
mx.eval(bs)
calls = kq.encoder_trace_end()
print("BARRIERS", sum(c.startswith("barrier") for c in calls),
      "WIDTH", os.environ.get("MLX_BFS_MAX_WIDTH"))
"""


def _barriers(arch, width: str | None):
    env = {k: v for k, v in os.environ.items() if k != "MLX_BFS_MAX_WIDTH"}
    if width is not None:
        env["MLX_BFS_MAX_WIDTH"] = width
    r = subprocess.run([sys.executable, "-c", _PROBE.format(arch=arch)],
                       capture_output=True, text=True, env=env, timeout=300)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("BARRIERS")]
    assert line, r.stderr[-2000:]
    p = line[0].split()
    return int(p[1]), p[3]


@pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="the encoder trace needs a real GPU")
def test_a_qwen4_arch_widens_the_tape_before_the_first_eval():
    plain, w0 = _barriers("qwen3", None)
    wide, w1 = _barriers("qwen4exp", None)
    assert (w0, w1) == ("None", "64")
    # the default tape splits the chains; the wide one runs them abreast
    assert wide < plain
    # the lever: the default width in the environment stays
    kept, w2 = _barriers("qwen4exp", "20")
    assert w2 == "20" and kept == plain
    # and the probe reads the width, not the call: 64 with no arch named
    assert _barriers(None, "64")[0] == wide


class _Stop(Exception):
    pass


@pytest.mark.parametrize("mod,load", [
    (loader, lambda: loader.load_model("x.gguf")),
    (vlm, lambda: vlm.load_vlm_model("x.gguf", "mmproj.gguf")),
    (mtp_load, lambda: mtp_load.load_mtp_model("x.gguf")),
])
@pytest.mark.parametrize("arch,want", [("qwen4exp", "64"), ("qwen3", None)])
def test_every_load_path_sets_it_when_the_header_names_the_arch(
        monkeypatch, mod, load, arch, want):
    """The step after the header read sees the width: nothing has been
    read or evaluated by then."""
    # set, then delete: the fixture then restores what the process had
    monkeypatch.setenv("MLX_BFS_MAX_WIDTH", "0")
    monkeypatch.delenv("MLX_BFS_MAX_WIDTH")
    seen = []
    pf = SimpleNamespace(arch=arch, shards=[],
                         refuse_decision=lambda *a, **k: None)
    monkeypatch.setattr(mod, "preflight", lambda *a, **k: pf)

    def stop(*a, **k):
        seen.append(os.environ.get("MLX_BFS_MAX_WIDTH"))
        raise _Stop

    monkeypatch.setattr(loadlog, "fact_file_size", stop)
    with pytest.raises(_Stop):
        load()
    assert seen == [want]
    # a width the user set stays
    monkeypatch.setenv("MLX_BFS_MAX_WIDTH", "20")
    seen.clear()
    with pytest.raises(_Stop):
        load()
    assert seen == ["20"]
