"""The footprint of a whole FLUX.1 VAE decode at 512x512 in bf16 stays
under the memfit peak, which is fitted to measured whole decodes, and the
MLX cache ends at or under its bound with the previous limit restored.
The weights are random at the official shapes, so no file is needed.
The footprint is the kernel's peak since a reset, so a short peak is
never missed, and the baseline is the peak over a quiet moment after the
cache is cleared, in a process of its own. Metal only."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys

import pytest

import mlx.core as mx

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="measures a Metal decode")

_LIBC = ctypes.CDLL(None)


def _peak_footprint() -> int:
    """This process's peak physical footprint since _reset_peak:
    rusage_info_v4 ri_interval_max_phys_footprint, bytes 280:288."""
    buf = ctypes.create_string_buffer(512)
    assert _LIBC.proc_pid_rusage(os.getpid(), 4, buf) == 0
    return int.from_bytes(buf.raw[280:288], "little")


def _reset_peak() -> None:
    assert _LIBC.proc_reset_footprint_interval(os.getpid()) == 0


def _limit_now() -> int:
    lim = mx.set_cache_limit(0)
    mx.set_cache_limit(lim)
    return lim


_MEASURE = """
import gc, json, sys, time

import numpy as np

import mlx.core as mx
from mlx.utils import tree_map

sys.path.insert(0, sys.argv[1])
from test_image_vae_memory import _limit_now, _peak_footprint, _reset_peak
from gmlx.image import memfit
from gmlx.image.vae import flux1_ae, tiling

cfg = flux1_ae.Flux1AEConfig(
    in_channels=3, out_channels=3, latent_channels=16,
    block_out_channels=(128, 256, 512, 512), layers_per_block=2,
    norm_num_groups=32, eps=1e-6, scaling_factor=0.3611,
    shift_factor=0.1159)
vae = flux1_ae.Flux1AE(cfg)
vae.update(tree_map(lambda a: a.astype(mx.bfloat16), vae.parameters()))
lat = mx.array(np.random.default_rng(0).standard_normal(
    (1, 16, 64, 64)).astype(np.float32))
mx.eval(vae.parameters(), lat)
tiling.decode(vae, lat, tiled=False, free=1e12)     # compile kernels
gc.collect()
mx.synchronize()
mx.clear_cache()
before = _limit_now()
time.sleep(1.0)
_reset_peak()
time.sleep(0.2)
start = _peak_footprint()
_reset_peak()
out = tiling.decode(vae, lat, tiled=False, free=1e12)
mx.synchronize()
peak = _peak_footprint()
print(json.dumps({
    "shape": list(out.shape), "finite": bool(mx.all(mx.isfinite(out))),
    "grew": peak - start,
    "bound": memfit.vae_peak("decode", 512, 512, family="z_image",
                             itemsize=2),
    "cache": mx.get_cache_memory(), "cache_bound": memfit.CACHE_BOUND,
    "limit_kept": _limit_now() == before}))
"""


def test_a_512_decode_stays_under_the_fitted_footprint():
    # A fresh process: the footprint is the whole process's, and Metal
    # memory an earlier test freed stays owned but uncounted until a
    # later allocation takes it back, inside the measurement.
    r = subprocess.run(
        [sys.executable, "-c", _MEASURE, os.path.dirname(__file__)],
        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["shape"] == [1, 512, 512, 3]
    assert got["finite"]
    grew, bound = got["grew"], got["bound"]
    assert 0 < grew <= bound, (grew / 2**30, bound / 2**30)
    # A free that finds the cache under its limit keeps the buffer, so
    # the cache may end one buffer over the bound.
    assert got["cache"] <= got["cache_bound"] + (256 << 20)
    assert got["limit_kept"]
