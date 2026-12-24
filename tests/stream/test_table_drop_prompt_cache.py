"""Prompt-cache copies beside a model holding a per-layer table in memory.

Prompt-cache copies use same-cache coldest-first replacement and never drop
another model's held tables directly. Held tables are dropped only by Step c
of the memory owner.
"""
from __future__ import annotations

import gc
import threading

import pytest

import mlx.core as mx

import gmlx.memory.reclaim as mem_reclaim
import gmlx.serve.capacity as capacity
import gmlx.stream.table_hold as th
import gmlx.stream.table_stream as ts
from gmlx._vendor.mlx_vlm import apc
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.cache.kv_cache import KVCache
from helpers import _real_apple_gpu
from test_table_drop_in_flight import _Model, _fresh, _load, q4_gguf  # noqa: F401

pytestmark = pytest.mark.skipif(not _real_apple_gpu(),
                                reason="the table maps need the Metal backend")

MB = 1 << 20
# A stored prompt: 256 tokens of 4 layers, 32 MB.
TOKENS, LAYERS, HEADS, DIM = 256, 4, 8, 1024


@pytest.fixture
def held(q4_gguf, monkeypatch):  # noqa: F811
    """Qwen4's model, its per-layer table held in memory, and its bytes."""
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    nbytes = ts.hold_gathered_tables(model, path)
    assert nbytes == table
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: None)
    return model, nbytes


class _Qwen4:
    """Qwen4's worker holding the table, mid-step."""

    def __init__(self, model, nbytes):
        self._go, self._stepped = threading.Semaphore(0), threading.Semaphore(0)
        self._stop = False

        def run():
            th.hold(model, nbytes, early=True)
            th.at_step_boundary()
            self._stepped.release()
            while True:
                self._go.acquire()
                if self._stop:
                    return
                th.at_step_boundary()
                self._stepped.release()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert self._stepped.acquire(timeout=10)
        self.holder = th._HOLDERS[id(model)]

    def step(self):
        self._go.release()
        assert self._stepped.acquire(timeout=30)

    def stop(self):
        self._stop = True
        self._go.release()
        self.thread.join(30)


def _ids(seed):
    return tuple(1 + (i * 7 + seed) % 50 for i in range(TOKENS))


def _prompt(seed):
    ids = _ids(seed)
    cache = []
    for i in range(LAYERS):
        c = KVCache()
        c.state = tuple(mx.random.normal((1, HEADS, TOKENS, DIM),
                                         key=mx.random.key(seed * 16 + i + j)
                                         ).astype(mx.float16)
                        for j in (0, 8))
        cache.append(c)
    mx.eval([c.keys for c in cache] + [c.values for c in cache])
    return ids, cache


def _manager():
    """A prompt cache holding four 32 MB entries."""
    m = GmlxAPCManager(num_blocks=8, block_size=16)
    m._exact_cache_max = 64
    m._disk_min_free_ram_bytes = 0
    m.memory_max_bytes = 1 << 40
    m.memory_reserve_bytes = 0
    m._gmlx_no_prefill_reserve = True
    m._prefill_reserve_bytes = 0
    m._working_set_bytes = 1 << 40
    for seed in range(4):
        assert m.store_exact_cache(*_prompt(seed))
    assert len(m._exact_cache) == 4 and not m.stats.memory_evictions
    return m


def _short_by(m, nbytes):
    gc.collect()
    mx.clear_cache()
    m._working_set_bytes = int(mx.get_active_memory() - nbytes)


@pytest.mark.parametrize("call", ["store", "restore", "prefill"])
def test_prompt_cache_copy_never_drops_held_tables(held, call):
    """Store, restore, and prefill use same-cache eviction and never drop a
    held table directly."""
    model, nbytes = held
    m = _manager()
    stored = _prompt(9)
    warm = list(_ids(0)) + [3]
    short, run = {
        "store": (16 * MB, lambda: m.store_exact_cache(*stored)),
        "restore": (-16 * MB, lambda: m.lookup_exact_cache(warm)[1]),
        "prefill": (64 * MB, lambda: m.prepare_prefill(0) or True),
    }[call]
    q4 = _Qwen4(model, nbytes)
    try:
        _short_by(m, short)
        run()
        assert not q4.holder.asked
        assert not q4.holder.done.is_set()
    finally:
        q4.stop()


def test_step_c_drops_held_table_on_worker_step(held):
    """Only Step c of the memory owner asks a worker to drop its held table."""
    model, nbytes = held
    q4 = _Qwen4(model, nbytes)
    try:
        freed, pending = mem_reclaim.run_step_c(nbytes, wait_tables=False)
        assert q4.holder.asked
        assert freed + pending >= nbytes
        q4.step()
        assert q4.holder.done.is_set() and q4.holder.freed
    finally:
        q4.stop()
