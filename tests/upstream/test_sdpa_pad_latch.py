"""Head dim 72 and 80 attention on mlx 0.32.5 keeps its kernel whatever
call came first in the process.

mlx 0.32.5 reads MLX_SDPA_PAD_HEAD_DIM once, with the default of the first
call that reaches it, so the padding of every later call follows the
process's first call. Each arm runs in a fresh child process. The shapes
are vision towers: SigLIP's 16 heads of 72 (gemma3, paligemma, idefics3)
and the Qwen2.5-VL tower's 16 heads of 80, over 1024 patches."""
from __future__ import annotations

import os
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import gmlx.upstream.attn_hd512 as attn_hd512

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the padded kernel runs on the Metal device",
                allow_module_level=True)
if not attn_hd512._nax():
    pytest.skip("mlx pads head dims 72 and 80 only on a NAX GPU",
                allow_module_level=True)
if not attn_hd512._pad_latches():
    pytest.skip("this mlx reads MLX_SDPA_PAD_HEAD_DIM at each call",
                allow_module_level=True)

_KEY = "MLX_SDPA_PAD_HEAD_DIM"

_CHILD = r"""
import sys

import mlx.core as mx
import numpy as np

arm, d, first, path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
if arm == "seam":
    import gmlx.upstream.attn_hd512 as a

    assert a.install_hd512_sdpa() and a._pad_pinned
elif arm == "off":
    import gmlx.upstream.attn_hd512 as a

    # GMLX_HD512=0: SDPA stays stock and the key is still pinned.
    assert not a.install_hd512_sdpa() and a._pad_pinned


def qkv(rows):
    keys = mx.random.split(mx.random.key(d * 1000 + rows), 3)
    return [mx.random.normal((1, 16, rows, d), key=k).astype(mx.bfloat16)
            for k in keys]


sdpa = mx.fast.scaled_dot_product_attention
scale = d ** -0.5
if first == "short":
    # 64 patches first, where the default is off; then 1024, where it is on.
    first_call, mask = 64, None
elif first == "long":
    # 1024 unmasked patches first, where it is on; then a causal 1024.
    first_call, mask = 1024, "causal"
else:
    # 1024 unmasked patches first, then 1024 unmasked again.
    first_call, mask = 1024, None
if arm in ("seam", "off"):
    mx.eval(sdpa(*qkv(first_call), scale=scale))
out = sdpa(*qkv(1024), scale=scale, mask=mask)
np.save(path, np.array(out.view(mx.uint16)))
"""


def _arm(arm, d, first, tmp_path, **extra):
    path = tmp_path / f"{arm}-{d}-{first}.npy"
    env = {k: v for k, v in os.environ.items() if k not in (_KEY, "GMLX_HD512")}
    env.update(extra)
    r = subprocess.run(
        [sys.executable, "-c", _CHILD, arm, str(d), first, str(path)],
        capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, (r.stdout + r.stderr)[-6000:]
    return np.load(path)


@pytest.mark.parametrize("d", [72, 80])
def test_a_call_after_a_short_first_call_gets_the_padded_kernel(d, tmp_path):
    """Through the seam, a 1024-patch call after a 64-patch first call
    gives the bits of a fresh process whose first call is the 1024-patch
    one, which mlx pads to 96. Without the pin, the 64-patch call fixes the
    key at 0 and the later call runs unpadded."""
    fresh = _arm("fresh", d, "short", tmp_path)
    seam = _arm("seam", d, "short", tmp_path)
    differ = int((fresh != seam).sum())
    assert differ == 0, f"{differ} of {fresh.size} bf16 outputs differ"


@pytest.mark.parametrize("d", [72, 80])
def test_a_causal_call_after_a_long_first_call_stays_unpadded(d, tmp_path):
    """Through the seam, a causal call after a long unmasked first call
    gives the bits of a fresh process whose first call is the causal one,
    which mlx runs unpadded. Without the pin, the long call fixes the key
    at 1 and the causal call runs padded."""
    fresh = _arm("fresh", d, "long", tmp_path)
    seam = _arm("seam", d, "long", tmp_path)
    differ = int((fresh != seam).sum())
    assert differ == 0, f"{differ} of {fresh.size} bf16 outputs differ"


@pytest.mark.parametrize("d", [72, 80])
def test_with_the_seam_off_a_long_call_stays_unpadded(d, tmp_path):
    """With GMLX_HD512=0, a long unmasked call after a long unmasked first
    call gives the bits of a process that set the key to 0: the pin holds
    without the seam, so no call pads. Without the pin, the first call
    fixes the key at 1 and both run padded."""
    zero = _arm("fresh", d, "long-plain", tmp_path, **{_KEY: "0"})
    off = _arm("off", d, "long-plain", tmp_path, GMLX_HD512="0")
    differ = int((zero != off).sum())
    assert differ == 0, f"{differ} of {zero.size} bf16 outputs differ"
