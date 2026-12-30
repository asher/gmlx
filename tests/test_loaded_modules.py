"""Lookups of a module that another thread may still be importing."""

import importlib
import sys
import threading
import types

import mlx.core as mx
import pytest

from gmlx.loaded_modules import loaded


def test_a_module_another_thread_is_importing_is_not_loaded(
        tmp_path, monkeypatch):
    """Decode polls modules by name while the disk writer or another
    model's load may be part way through importing them."""
    name = "slow_import_probe"
    (tmp_path / f"{name}.py").write_text(
        "import threading\n"
        "gate = threading.gate_for_probe\n"
        "gate.entered.set()\n"
        "gate.finish.wait()\n"
        "def poll():\n"
        "    return 1\n")

    class Gate:
        entered = threading.Event()
        finish = threading.Event()

    monkeypatch.setattr(threading, "gate_for_probe", Gate, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    assert loaded(name) is None
    t = threading.Thread(target=importlib.import_module, args=(name,))
    t.start()
    try:
        Gate.entered.wait()
        assert not hasattr(sys.modules[name], "poll")
        assert loaded(name) is None
    finally:
        Gate.finish.set()
        t.join()
    try:
        assert loaded(name).poll() == 1
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("name", ["gmlx.cache.kvarn_cache",
                                  "gmlx.cache.paged_sdpa"])
@pytest.mark.parametrize("sdpa", ["gmlx.cache.attention",
                                  "gmlx.models.gemma4.dispatch"])
def test_attention_runs_while_a_view_module_is_importing(
        monkeypatch, sdpa, name):
    """One model's load imports the module while another decodes."""
    attend = importlib.import_module(sdpa).scaled_dot_product_attention
    x = mx.random.normal((1, 2, 3, 8))
    want = attend(x, x, x, cache=None, scale=0.5, mask=None)
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    got = attend(x, x, x, cache=None, scale=0.5, mask=None)
    assert mx.array_equal(got, want).item()
