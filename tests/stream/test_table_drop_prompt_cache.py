"""The prompt cache of a model beside Qwen4, whose per-layer table is held
in memory. A store, a restore or a prefill whose need the table's drop
covers waits for Qwen4's worker to reach its next step boundary, where the
drop runs, and evicts no entry that it keeps with the table read from the
file. It waits at most ``_WAIT_S``, then evicts what is still short: a
need past the table's room evicts only what main evicts. On Qwen4's own
worker the drop runs inline."""
from __future__ import annotations

import gc
import threading
import time

import pytest

import mlx.core as mx

import gmlx.serve.capacity as capacity
import gmlx.stream.table_hold as th
import gmlx.stream.table_stream as ts
from gmlx._vendor.mlx_vlm import apc
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.cache.kv_cache import KVCache
from helpers import _real_apple_gpu, blocked_waits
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
    # The working set the test sets binds, not the box's free memory.
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: None)
    return model, nbytes


class _Qwen4:
    """Qwen4's worker holding the table, mid-step: it reaches its next
    step boundary, where an asked drop runs, only on ``step``."""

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
    """A prompt cache autosize set up, holding four 32 MB entries."""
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
    """The working set leaves ``-nbytes`` of headroom beside the table:
    its memory is ``nbytes`` over the working set. The arrays of the
    tests before are collected first, so none leaves memory after the
    read."""
    gc.collect()
    mx.clear_cache()
    m._working_set_bytes = int(mx.get_active_memory() - nbytes)


def _in_thread(call):
    out: dict = {}

    def run():
        t0 = time.monotonic()
        out["value"] = call()
        out["took"] = time.monotonic() - t0

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


def _calls(m):
    stored = _prompt(9)
    warm = list(_ids(0)) + [3]
    return {
        # A 32 MB store, the memory 16 MB over the working set.
        "store": (16 * MB, lambda: m.store_exact_cache(*stored)),
        # A restore of a stored entry, 32 MB or more, 16 MB under it.
        "restore": (-16 * MB, lambda: m.lookup_exact_cache(warm)[1]),
        # The next prefill chunk, the memory 64 MB over the working set.
        "prefill": (64 * MB, lambda: m.prepare_prefill(0) or True),
    }


@pytest.mark.parametrize("call", ["store", "restore", "prefill"])
def test_another_worker_s_cache_waits_for_the_drop_and_evicts_nothing(
        held, call):
    model, nbytes = held
    m = _manager()
    short, run = _calls(m)[call]
    q4 = _Qwen4(model, nbytes)
    try:
        _short_by(m, short)
        t, out = _in_thread(run)
        t.join(0.5)
        # Waiting for Qwen4's step, with nothing evicted.
        assert t.is_alive()
        assert not m.stats.memory_evictions and q4.holder.asked
        q4.step()
        t.join(30)
        assert not t.is_alive() and out["value"]
        # The table left memory before the cache allocates, and the cache
        # kept what it keeps with the table read from the file.
        assert q4.holder.done.is_set() and q4.holder.freed
        assert not m.stats.memory_evictions
        kept = {e.token_ids for e in m._exact_cache.values()}
        assert {_ids(seed) for seed in range(4)} <= kept
    finally:
        q4.stop()


def test_a_need_past_the_table_s_room_waits_and_evicts_only_the_rest(held):
    # The prefill is 48 MB more short than the table frees. It waits for
    # Qwen4's step, then evicts what main evicts with the table read from
    # the file: the 48 MB, within one entry.
    from gmlx._vendor.mlx_vlm.models.cache import cache_nbytes

    model, nbytes = held
    m = _manager()
    sizes = {e.token_ids: cache_nbytes(e.prompt_cache)
             for e in m._exact_cache.values()}
    q4 = _Qwen4(model, nbytes)
    try:
        _short_by(m, nbytes + 48 * MB)
        t, out = _in_thread(lambda: m.prepare_prefill(0))
        t.join(0.5)
        assert t.is_alive() and q4.holder.asked
        assert not m.stats.memory_evictions
        q4.step()
        t.join(30)
        assert not t.is_alive()
        assert q4.holder.done.is_set() and q4.holder.freed
        kept = {e.token_ids for e in m._exact_cache.values()}
        evicted = sum(n for ids, n in sizes.items() if ids not in kept)
        entry = max(sizes.values())
        assert 48 * MB <= evicted < 48 * MB + entry, evicted
    finally:
        q4.stop()


def test_a_store_waits_for_a_drop_its_worker_asked_for(held):
    model, nbytes = held
    m = _manager()
    q4 = _Qwen4(model, nbytes)
    stored = _prompt(9)

    def store():
        # The worker's governor asked for the drop and did not wait.
        assert th.reclaim_held_tables(nbytes, wait=False) == 0
        assert q4.holder.prep[0].wait(10)
        _short_by(m, 16 * MB)
        return m.store_exact_cache(*stored)

    try:
        t, out = _in_thread(store)
        t.join(0.5)
        assert t.is_alive() and q4.holder.asked
        assert not m.stats.memory_evictions
        q4.step()
        t.join(30)
        assert not t.is_alive() and out["value"]
        assert not m.stats.memory_evictions
    finally:
        q4.stop()


def test_a_wait_for_a_worker_that_never_steps_ends_after_wait_s(
        held, monkeypatch):
    model, nbytes = held
    monkeypatch.setattr(th, "_WAIT_S", 1.5)
    m = _manager()
    stored = _prompt(9)
    _short_by(m, 16 * MB)
    q4 = _Qwen4(model, nbytes)
    t, out = _in_thread(lambda: m.store_exact_cache(*stored))
    try:
        t.join(th._WAIT_S + 5)
        assert not t.is_alive()
        assert th._WAIT_S - 0.1 <= out["took"] < th._WAIT_S + 2
        # Then as main: the table is in memory and room no more, and the
        # store evicts the 48 MB it is short, two entries.
        assert out["value"] and m.stats.memory_evictions == 2
    finally:
        q4.step()
        t.join(30)
        q4.stop()


def test_on_qwen4_s_own_worker_the_cache_drops_the_table_inline(
        held, monkeypatch):
    model, nbytes = held
    monkeypatch.setattr(th, "_WAIT_S", 5.0)
    m = _manager()
    th.hold(model, nbytes, early=True)
    th.at_step_boundary()
    (h,) = th._HOLDERS.values()
    stored = _prompt(9)
    _short_by(m, 16 * MB)
    waited = blocked_waits(h.done)
    assert m.store_exact_cache(*stored)
    assert waited == []
    assert h.done.is_set() and h.freed
    assert not m.stats.memory_evictions
