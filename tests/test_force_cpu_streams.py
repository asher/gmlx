"""Under KQUANT_FORCE_CPU every generation stream is on the CPU.

The copied mlx-lm and mlx-vlm generate modules and gmlx.spec.helpers make
their generation stream at import, on the default device of that moment.
A run that names a test path under tests/serve imports tests/serve/
conftest.py, and with it gmlx.serve and the copied mlx-lm generate, before
pytest_configure runs; host_box.install imports the copied mlx-vlm. So the
conftest moves the default device to the CPU when it is imported, before
either."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_STREAMS = ("gmlx._vendor.mlx_lm.generate",
            "gmlx._vendor.mlx_vlm.generate.common",
            "gmlx._vendor.mlx_vlm.speculative.common",
            "gmlx.spec.helpers")


@pytest.mark.skipif(not os.environ.get("KQUANT_FORCE_CPU"),
                    reason="the CPU is the forced device only under KQUANT_FORCE_CPU")
def test_every_generation_stream_is_on_the_cpu():
    import mlx.core as mx

    assert mx.default_device() == mx.cpu
    devices = {m: importlib.import_module(m).generation_stream.device
               for m in _STREAMS}
    assert all(d == mx.cpu for d in devices.values()), devices


def test_a_serve_path_on_the_command_line_keeps_the_streams_on_the_cpu():
    """A forced CPU run that also names a test file under tests/serve, as
    a run of a few files does. Only the serve file's collection matters,
    so its tests are deselected."""
    serve = "tests/serve/test_cb_phase.py"
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"{Path(__file__).relative_to(_ROOT)}"
         "::test_every_generation_stream_is_on_the_cpu",
         serve, "--deselect", serve],
        cwd=_ROOT, env=dict(os.environ, KQUANT_FORCE_CPU="1"),
        capture_output=True, text=True, check=False, timeout=600)
    assert r.returncode == 0 and "1 passed" in r.stdout, \
        r.stdout[-4000:] + r.stderr[-2000:]
