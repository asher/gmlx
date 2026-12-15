"""The SDPA seam's pin of MLX_SDPA_PAD_HEAD_DIM, and the calls it pads.

mlx 0.32.5 keeps the first value it reads for the key, for the whole
process, so each case installs the seam in a child process of its own.
The device checks of the pad rule are stood in, so this runs on any
machine; tests/upstream/test_sdpa_pad_latch.py runs the padded calls on a
NAX GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import gmlx.upstream.attn_hd512 as attn_hd512

pytestmark = pytest.mark.skipif(
    not attn_hd512._pad_latches(),
    reason="this mlx reads MLX_SDPA_PAD_HEAD_DIM at each call")

_KEY = "MLX_SDPA_PAD_HEAD_DIM"

_CHILD = r"""
import json
import os
import sys

import mlx.core as mx

if os.environ.get("KQUANT_FORCE_CPU"):
    mx.set_default_device(mx.cpu)
KEY = "MLX_SDPA_PAD_HEAD_DIM"
before = sys.argv[1]
if before != "none":
    mx.config.update(KEY, int(before))

import gmlx.upstream.attn_hd512 as a

installed = a.install_hd512_sdpa()
if sys.argv[2] == "reload":
    import importlib

    # A reload resets the module's flag; mx.config still holds the pin.
    a = importlib.reload(a)
    assert not a._pad_pinned
    installed = a.install_hd512_sdpa()
out = {"installed": installed, "pinned": a._pad_pinned,
       "value": mx.config.get(KEY, -7)}
# The rule's GPU and NAX reads stand in for a NAX GPU stream.
a._on_gpu = lambda kw: True
a._nax = lambda: True


def arr(rows, d=72, dtype=mx.bfloat16):
    return mx.zeros((1, 16, rows, d), dtype=dtype)


def pads(q_rows=512, k_rows=512, d=72, dv=None, dtype=mx.bfloat16,
         kv_dtype=None, mask=None, **kw):
    kv = dtype if kv_dtype is None else kv_dtype
    q, k = arr(q_rows, d, dtype), arr(k_rows, d, kv)
    v = arr(k_rows, d if dv is None else dv, kv)
    return a._pads_as_0323(q, k, v, mask, kw)


out["rule"] = {
    "72 bf16 512 rows": pads(),
    "80 f16 4096 rows": pads(4096, 4096, d=80, dtype=mx.float16),
    "64": pads(d=64),
    "96": pads(d=96),
    "v of 64": pads(dv=64),
    "float32": pads(dtype=mx.float32),
    # bfloat16 with float16 keys and values attends in float32.
    "float16 keys": pads(kv_dtype=mx.float16),
    "511 query rows": pads(q_rows=511),
    "511 key rows": pads(k_rows=511),
    "causal": pads(mask="causal"),
    "array mask": pads(mask=mx.zeros((512, 512), dtype=mx.bool_)),
    "sinks": pads(sinks=mx.zeros((16,))),
}
with mx.config.scoped_update(MLX_SDPA_PAD_HEAD_DIM=1):
    out["under a scoped 1"] = pads()
out["after the scope"] = pads()
mx.config.update(KEY, 0)
out["after an update to 0"] = pads()
print(json.dumps(out))
"""


def _child(before="none", env=None, mode="once"):
    e = {k: v for k, v in os.environ.items() if k not in (_KEY, "GMLX_HD512")}
    e.update(env or {})
    r = subprocess.run([sys.executable, "-c", _CHILD, before, mode],
                       capture_output=True, text=True, timeout=600, env=e)
    assert r.returncode == 0, (r.stdout + r.stderr)[-6000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_install_pins_an_unset_key_and_pads_as_032_3():
    """No one set the key: the install pins it, and a call pads where mlx
    0.32.3 padded by default. A value the user sets later, scoped or
    global, takes the call back to mlx."""
    out = _child()
    assert out["installed"]
    assert out["pinned"] and out["value"] == attn_hd512._PAD_PIN
    rule = out.pop("rule")
    assert rule.pop("72 bf16 512 rows") and rule.pop("80 f16 4096 rows")
    assert not any(rule.values()), rule
    assert not out["under a scoped 1"] and out["after the scope"]
    assert not out["after an update to 0"]


@pytest.mark.parametrize("value", ["0", "1"])
def test_a_key_the_user_set_goes_to_mlx(value):
    """A key in the environment or in mx.config before the install stays
    the user's: nothing is pinned, and no call pads in gmlx."""
    for out in (_child(env={_KEY: value}), _child(before=value)):
        assert not out["pinned"] and out["value"] == int(value)
        assert not any(out["rule"].values()), out["rule"]


def test_a_reload_of_the_module_keeps_the_pin():
    """A reload resets the module's flag while mx.config holds the pin. The
    next install takes the held pin as its own, and calls pad as before;
    reading it as the user's key left every call unpadded."""
    out = _child(mode="reload")
    assert out["installed"]
    assert out["pinned"] and out["value"] == attn_hd512._PAD_PIN
    rule = out.pop("rule")
    assert rule.pop("72 bf16 512 rows") and rule.pop("80 f16 4096 rows")
    assert not any(rule.values()), rule


def test_with_the_seam_off_the_key_is_still_pinned():
    """GMLX_HD512=0 leaves SDPA stock and still pins the key, so mlx never
    pads and the first call of the process fixes nothing."""
    out = _child(env={"GMLX_HD512": "0"})
    assert not out["installed"]
    assert out["pinned"] and out["value"] == attn_hd512._PAD_PIN
