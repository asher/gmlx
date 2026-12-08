"""A held table's drop at a step boundary while the worker still has work
that reads the held map: the next decode step a double-buffered loop
submits before its boundary, a speculative round's verify on the round's
own stream, or the rows the verifies built ahead keep unevaluated. The drop
tells its waiter only once the map's bytes left MLX's active memory, so a
load that waited for it and measures the memory then is not refused for
them, and the other threads run while it waits."""
from __future__ import annotations

import contextlib
import threading
import time

import numpy as np
import pytest

import mlx.core as mx
import mlx.nn as nn

import gmlx.device as device
import gmlx.gen.prefill_decay as pd
import gmlx.serve.capacity as capacity
import gmlx.serve.idle_release as idle_release
import gmlx.serve.residency_keepalive as keepalive
import gmlx.spec.helpers as spec_helpers
import gmlx.stream.table_hold as th
import gmlx.stream.table_stream as ts
import gmlx.stream.wired_limit as wired_limit
from helpers import _real_apple_gpu

gguf = pytest.importorskip("gguf")

TABLE = "per_layer_token_embd.weight"
# 302 MB of iq4_nl: well above the noise of MLX's active memory.
ROWS, DIMS = 1 << 20, 512
IDS = [[0, 7, 2048], [4095, 7, 1]]
# The GPU time of the step in flight at the boundary.
STEP_S = 0.3

pytestmark = pytest.mark.skipif(not _real_apple_gpu(),
                                reason="the table maps need the Metal backend")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name, value in (("_UNTRACKED", {}), ("_FOR_MEMORY", set()),
                        ("_HOLD_ALLOWED", set()), ("_FORCED", False),
                        ("_GUARDED", {}), ("_EXPERTS_FOR_MEMORY", {}),
                        ("_INSTALL_FOLLOWS", set())):
        monkeypatch.setattr(ts, name, value)
    monkeypatch.setattr(th, "_HOLDERS", {})
    monkeypatch.setattr(th, "_REPLAYS", {})
    monkeypatch.setattr(th, "_PASSES", threading.local())
    monkeypatch.setattr(th, "_BLOCKED", {})
    for name in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(pd, name, {})
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(mx, "set_wired_limit", mx.set_wired_limit)
    monkeypatch.setattr(capacity, "_CAP", None)
    monkeypatch.setattr(wired_limit, "_CAP_MEMORY_LIMIT", None)
    limit = mx.get_memory_limit()
    yield
    mx.set_memory_limit(limit)


@pytest.fixture
def q4_gguf(tmp_path, monkeypatch):
    from gmlx.load.discovery import text_tensor_bytes

    rng = np.random.default_rng(7)
    blocks = DIMS // 32
    wire = np.zeros((ROWS, blocks, 18), dtype=np.uint8)
    wire[:, :, 1] = 0x3C          # fp16 1.0 scale, little-endian
    wire[:, :, 2:] = rng.integers(0, 256, (ROWS, blocks, 16), dtype=np.uint8)
    wire = wire.reshape(ROWS, blocks * 18)
    path = str(tmp_path / "Qwen4-IQ4_NL.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor(TABLE, wire, raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    w.add_tensor("token_embd.weight", np.zeros((64, 64), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    return path, wire.nbytes


class _Block(nn.Module):
    """Where Qwen4's per-layer block keeps a verify's rows."""


class _Model(nn.Module):
    def __init__(self, arrays):
        from mlx_kquant.nn import KQuantEmbedding

        super().__init__()
        self.model_type = "qwen4_exp"
        self.model = nn.Module()
        emb = KQuantEmbedding(ROWS, DIMS, "iq4_nl")
        emb.weight = arrays[TABLE]
        emb.scales = arrays["per_layer_token_embd.scales"]
        self.model.ple_embed = emb
        self.model.block = _Block()
        object.__setattr__(self, "_kq_weights_key", "q4-in-flight")


def _load(path):
    from gmlx.load.wire import load_gguf_wire_bytes

    ts.table_install_follows(path)
    return load_gguf_wire_bytes(path, zero_copy=True, shards=[path])[0]


_SPIN = None


def _spin(x, iters: int):
    """One thread running ``iters`` dependent fmas on ``x``."""
    global _SPIN
    if _SPIN is None:
        _SPIN = mx.fast.metal_kernel(
            name="drop_in_flight_spin", input_names=["x", "n"],
            output_names=["out"],
            source="""
                float acc = x[0];
                uint m = n[0];
                for (uint i = 0; i < m; ++i) { acc = fma(acc, 0.999999f, 1e-7f); }
                out[0] = acc;
            """)
    n = mx.array([iters], dtype=mx.uint32)
    return _SPIN(inputs=[x, n], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                 output_shapes=[(1,)], output_dtypes=[mx.float32])[0]


def _busy(launches: int, iters: int):
    """GPU work of ``launches`` dependent spins, its value 0: the part of
    a step that keeps it on the GPU. Each launch is a few ms, as a
    step's kernels are; one long launch is taken for a GPU hang."""
    x = mx.array([1.0], dtype=mx.float32)
    for _ in range(launches):
        x = _spin(x, iters)
    return x * 0


def _launches_for(seconds: float) -> tuple[int, int]:
    """(launches, iters) of a ``_busy`` that runs about ``seconds``."""
    mx.eval(_busy(1, 1))
    iters = 1 << 12
    while True:
        t0 = time.perf_counter()
        mx.eval(_busy(1, iters))
        dt = time.perf_counter() - t0
        if dt > 0.004 or iters >= (1 << 26):
            break
        iters *= 2
    return max(1, round(seconds / dt)), iters


@pytest.mark.parametrize("step", ["decode", "verify", "kept", "replaced",
                                  "evaluated"])
def test_a_load_that_waits_for_the_drop_measures_the_table_gone(
        q4_gguf, monkeypatch, step):
    """The load is short by half the table beside it. The pool asked for
    the drop without waiting; the gate waits for it, measures, and passes:
    at the boundary the worker has a decode step in flight that gathers
    from the held map, a verify forward in flight on the speculative
    round's stream, the rows a verify built ahead keeps unevaluated, those
    of the verify the walk took among several built ahead, which the next
    one's replaced on the layer, or nothing (each step evaluated before
    the boundary). Another thread, as another model's worker, runs
    throughout."""
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    held = ts.hold_gathered_tables(model, path)
    assert held == table
    launches, iters = _launches_for(STEP_S)
    monkeypatch.setattr(idle_release, "before_load_gate", lambda: 0)
    monkeypatch.setattr(keepalive, "yield_for_load", lambda *a, **k: 0.0)
    monkeypatch.setattr(capacity, "working_budget_bytes", lambda: 1e15)
    monkeypatch.setattr(capacity, "_kernel_gate", lambda *a, **k: None)

    ready, go, done = threading.Event(), threading.Event(), threading.Event()
    measured = threading.Event()

    def worker():
        th.hold(model, held, early=True)
        th.at_step_boundary()
        ready.set()
        go.wait(30)
        ids = mx.array(IDS, dtype=mx.int32)
        if step == "evaluated":
            mx.eval(model.model.ple_embed(ids))
            out = None
        elif step == "kept":
            # A verify built ahead keeps its rows unevaluated, on the
            # stream of its own a speculative round uses.
            with mx.stream(spec_helpers.generation_stream):
                rows = model.model.ple_embed(ids)
            object.__setattr__(model.model.block, "_kept_rows",
                               (None, rows))
            out = None
        elif step == "replaced":
            # Verifies built ahead for two counts, their rows held: the
            # block keeps the last one's and those of each build. The walk
            # took the first, which the next round evaluates after the
            # boundary.
            block = model.model.block
            built = ()
            with mx.stream(spec_helpers.generation_stream):
                for cols in (3, 2):
                    rows = model.model.ple_embed(ids[:, :cols])
                    built += (rows,)
                    object.__setattr__(block, "_kept_rows", (None, rows))
                    object.__setattr__(block, "_built_rows", built)
                    if cols == 3:
                        out = rows * 2
            del rows, built
        else:
            # A plain decode step runs on the worker's default stream, a
            # speculative round's verify on the stream of its own.
            with (mx.stream(spec_helpers.generation_stream)
                  if step == "verify" else contextlib.nullcontext()):
                ids = ids + _busy(launches, iters).astype(mx.int32)
                out = model.model.ple_embed(ids)
                # Submitted before the boundary, as the loop submits its
                # next step before it reads the last one.
                mx.async_eval(out)
        th.at_step_boundary()
        if step == "replaced":
            # The next round, once the load measured.
            measured.wait(30)
        if out is not None:
            mx.eval(out)
        done.set()

    gaps: list = []
    ticking = threading.Event()

    def other_worker():
        last = time.perf_counter()
        while ticking.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    ticker = threading.Thread(target=other_worker, daemon=True)
    try:
        assert ready.wait(10)
        # The pool's ask, without a wait; its prep runs before the boundary.
        assert th.reclaim_held_tables(held, wait=False) == 0
        (h,) = th._HOLDERS.values()
        assert h.prep[0].wait(10)
        head = pd.headroom_bytes()
        ticking.set()
        ticker.start()
        go.set()
        # Fits once the table is gone, and not beside it.
        capacity.preload_gate(head + held / 2, "B")
        measured.set()
        assert done.wait(30)
        ticking.clear()
        ticker.join(5)
        assert max(gaps) < STEP_S / 3, max(gaps)
        assert h.done.is_set() and h.freed
        assert pd.headroom_bytes() - head >= 0.9 * held
        rows = vars(model.model.block).get("_kept_rows")
        if rows is not None:
            # The kept rows are those of the table, read from the file.
            want = model.model.ple_embed(mx.array(IDS, dtype=mx.int32))
            assert mx.array_equal(
                rows[1], want[:, :rows[1].shape[1]]).item()
    finally:
        ticking.clear()
        measured.set()
        go.set()
        t.join(30)



def test_a_drop_in_a_speculative_round_waits_for_the_default_stream_step(
        q4_gguf):
    """The worker drops its table inline from inside a speculative round's
    stream context, with the decode step it submitted on its default
    stream still gathering from the held map. The drop returns once that
    step left the GPU and the map's bytes left MLX's active memory."""
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    held = ts.hold_gathered_tables(model, path)
    assert held == table
    launches, iters = _launches_for(STEP_S)
    out: dict = {}

    def worker():
        th.hold(model, held, early=True)
        th.at_step_boundary()
        ids = mx.array(IDS, dtype=mx.int32)
        ids = ids + _busy(launches, iters).astype(mx.int32)
        rows = model.model.ple_embed(ids)
        mx.async_eval(rows)
        before = mx.get_active_memory()
        with mx.stream(spec_helpers.generation_stream):
            out["freed"] = th.reclaim_held_tables(held)
        out["left"] = before - mx.get_active_memory()
        mx.eval(rows)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive()
    assert out["freed"] == held
    assert out["left"] >= 0.9 * held, (out["left"], held)


@pytest.mark.parametrize("step", ["evaluated", "decode"])
def test_a_drop_a_watch_lists_is_in_the_memory_measured_before_it(
        q4_gguf, step):
    """At the boundary where a pool's ask drops its table, the worker has
    GPU work in flight: work after its step's rows, evaluated already,
    or a decode step that gathers from the held map. Another
    thread, as the governor's tick does, measures MLX's active memory and
    then watches the drops (``watch_drops``): each time it lists the
    table before the drop marked it gone, the table's bytes were in the
    memory it measured, also while the drop waits for the worker's steps.
    Once the drop is done it lists it no more, and the bytes are out of
    memory."""
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    held = ts.hold_gathered_tables(model, path)
    assert held == table
    launches, iters = _launches_for(STEP_S)
    ready, go, boundary = (threading.Event(), threading.Event(),
                           threading.Event())
    done = threading.Event()

    def worker():
        th.hold(model, held, early=True)
        th.at_step_boundary()
        ready.set()
        go.wait(30)
        ids = mx.array(IDS, dtype=mx.int32)
        if step == "evaluated":
            mx.eval(model.model.ple_embed(ids))
            busy = _busy(launches, iters)
        else:
            ids = ids + _busy(launches, iters).astype(mx.int32)
            busy = model.model.ple_embed(ids)
        mx.async_eval(busy)
        boundary.set()
        th.at_step_boundary()
        mx.eval(busy)
        done.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        assert ready.wait(10)
        assert th.reclaim_held_tables(held, wait=False) == 0
        (h,) = th._HOLDERS.values()
        assert h.prep[0].wait(10)
        full = mx.get_active_memory()
        go.set()
        assert boundary.wait(30)
        listed = 0
        while not done.is_set():
            m = mx.get_active_memory()
            # A table gone and not yet released is watched while its
            # bytes leave: the measure may hold a part of them.
            if h in th.watch_drops() and not h.gone:
                listed += 1
                assert m >= full - held / 2, (listed, full - m, held)
            time.sleep(0.001)
        assert listed >= 10, listed
        assert h not in th.watch_drops()
        assert h.done.is_set() and h.freed
        assert full - mx.get_active_memory() >= 0.9 * held
    finally:
        go.set()
        t.join(30)


@pytest.mark.parametrize("cap", ["decided", "undecided"])
def test_a_watch_reads_back_as_dropped_only_what_left_the_memory(
        q4_gguf, cap):
    """A pool's ask drops the table at the worker's boundary. With the
    wired cap decided, the drop maps the table again outside MLX's
    tracker and the held map's bytes leave MLX's active memory. With none
    decided, as in a serve whose start judged no cap, the held map stays
    MLX-tracked and its bytes stay in memory. A shed that measured the
    memory and watched the drops before reads back as dropped the bytes
    that left the memory, and none that stayed."""
    path, table = q4_gguf
    if cap == "decided":
        assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    held = ts.hold_gathered_tables(model, path)
    assert held == table
    ready, go, done = threading.Event(), threading.Event(), threading.Event()

    def worker():
        th.hold(model, held, early=True)
        th.at_step_boundary()
        ready.set()
        go.wait(30)
        mx.eval(model.model.ple_embed(mx.array(IDS, dtype=mx.int32)))
        th.at_step_boundary()
        done.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        assert ready.wait(10)
        assert th.reclaim_held_tables(held, wait=False) == 0
        (h,) = th._HOLDERS.values()
        assert h.prep[0].wait(10)
        before = mx.get_active_memory()
        watched = th.watch_drops()
        assert h in watched
        go.set()
        assert done.wait(30)
        left = before - mx.get_active_memory()
        back = th.dropped_for_others(watched, None)
        assert h.done.is_set() and h.freed
        if cap == "decided":
            assert left >= 0.9 * held and back == held, (left, back)
        else:
            assert abs(left) < held / 10 and back == 0, (left, back)
    finally:
        go.set()
        t.join(30)


def test_a_drop_lets_go_of_the_map_once_gone_with_the_holders_lock_free(
        q4_gguf, monkeypatch):
    """The worker's drop lets go of the held map, a Metal buffer the
    table's size, after it marked the holder gone, and with the holders'
    lock free: the step boundaries, ticks and asks of the other workers,
    which take that lock, never wait on the release."""
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    held = ts.hold_gathered_tables(model, path)
    assert held == table
    seen: list = []

    class _Beside:
        # Let go of with the table's arrays.
        def __del__(self):
            h = th._HOLDERS.get(id(model))
            seen.append((th._LOCK.locked(), h is None or h.gone))

    kept = th._held_arrays

    def keep(m):
        return kept(m) + [_Beside()]

    monkeypatch.setattr(th, "_held_arrays", keep)
    out: dict = {}

    def worker():
        th.hold(model, held, early=True)
        th.at_step_boundary()
        mx.eval(model.model.ple_embed(mx.array(IDS, dtype=mx.int32)))
        out["freed"] = th.reclaim_held_tables(held)

    before = mx.get_active_memory()
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive()
    assert out["freed"] == held
    assert seen == [(False, True)], seen
    assert before - mx.get_active_memory() >= 0.9 * held


def test_a_dropped_map_leaves_the_mlx_cache_other_models_allocate_from(
        q4_gguf):
    """Qwen4's per-layer map is no MLX allocation, so its drop gives
    nothing to MLX's cache: the buffers there, which the other models
    allocate from, stay."""
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    held = ts.hold_gathered_tables(model, path)
    assert held == table
    out: dict = {}

    def worker():
        th.hold(model, held, early=True)
        th.at_step_boundary()
        # 64 MB another model freed into MLX's cache, once the step that
        # wrote it is done.
        x = mx.arange(1 << 24, dtype=mx.float32)
        mx.eval(x)
        del x
        mx.synchronize()
        out["before"] = mx.get_cache_memory()
        out["freed"] = th.reclaim_held_tables(held)
        out["after"] = mx.get_cache_memory()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive()
    assert out["freed"] == held and out["before"] >= 1 << 26
    assert out["after"] >= out["before"], out


# 128 MiB of F8_E4M3 rows: well above the noise of MLX's cache.
HY_ROWS, HY_DIMS = 1 << 17, 1024


@pytest.fixture
def hy_gguf(tmp_path, monkeypatch):
    """Hy4-flash's engram table as F8_E4M3 bytes, which a load that fits
    holds in memory as an MLX array of them."""
    from helpers import mint_type43_gguf

    from gmlx.load.discovery import text_tensor_bytes

    raw = np.random.default_rng(5).integers(0, 64, size=(HY_ROWS, HY_DIMS),
                                            dtype=np.uint8)
    path = str(tmp_path / "hy.gguf")
    mint_type43_gguf(path, [("blk.0.ffn_up.weight", (1024,), "STQ1_0", None),
                            (TABLE, (HY_DIMS, HY_ROWS), "F8_E4M3",
                             raw.tobytes())], arch="hy_v4_flash")
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    monkeypatch.setattr(th, "_WAIT_S", 20.0)
    ts.allow_table_hold(path)
    return path


class _HyModel:
    """Where hy_v4_flash keeps its engram table."""
    model_type = "hy_v4_flash"

    def __init__(self):
        import types

        from gmlx.models.deepseek_v41.model import EngramTable

        self.model = types.SimpleNamespace(
            engram_embed=EngramTable(HY_ROWS, HY_DIMS))


def test_a_dropped_array_of_file_bytes_left_the_mlx_cache_for_its_waiter(
        hy_gguf):
    """Hy4-flash's engram table, an MLX array of the file's bytes, while
    the decode step submitted before the boundary still gathers from it.
    That step frees the array into MLX's cache when it ends; the waiter
    goes on once the cache gave the bytes back."""
    import gmlx.stream.table_pread as tpr

    model = _HyModel()
    table = model.model.engram_embed
    launches, iters = _launches_for(STEP_S)
    ready, go = threading.Event(), threading.Event()

    def worker():
        # The load holds the table on its worker, as a serve load does.
        sources = tpr.load_table_sources([hy_gguf], "hy_v4_flash")
        assert [s.in_ram for s in sources.values()] == [True]
        tpr.install_deferred_tables(model, sources)
        th.at_step_boundary()
        ready.set()
        go.wait(30)
        ids = mx.array(IDS, dtype=mx.int32)
        ids = ids + _busy(launches, iters).astype(mx.int32)
        rows = table(ids % HY_ROWS)
        mx.async_eval(rows)
        th.at_step_boundary()
        mx.eval(rows)

    got: dict = {}

    def waiter():
        got["freed"] = th.reclaim_held_tables(1)
        got["cache"] = mx.get_cache_memory()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    w = threading.Thread(target=waiter, daemon=True)
    try:
        assert ready.wait(30)
        (h,) = th._HOLDERS.values()
        nbytes = h.nbytes
        assert nbytes >= HY_ROWS * HY_DIMS
        mx.clear_cache()
        w.start()
        until = time.monotonic() + 10
        while not h.asked and time.monotonic() < until:
            time.sleep(0.001)
        assert h.asked
        go.set()
        w.join(60)
        assert not w.is_alive()
        assert got["freed"] == nbytes
        assert got["cache"] < nbytes / 2, (got["cache"], nbytes)
    finally:
        go.set()
        t.join(60)
        w.join(60)
        src = getattr(table, "_kq_table_source", None)
        if src is not None:
            src.close()


def test_a_load_s_drop_of_an_array_of_file_bytes_is_gone_before_it_leaves(
        hy_gguf, monkeypatch):
    """A load holds Hy4-flash's engram table as an MLX array of the
    file's bytes, then its wire stops and it drops the table on its own
    thread (``expert_streaming``), outside any worker's drop. A shed on
    another worker that measures the memory and watches the drops as the
    drop tells the holder finds the table in the memory it measured while
    the watch lists it; after the drop the table is out of both."""
    import gmlx.stream.table_pread as tpr

    model = _HyModel()
    table = model.model.engram_embed
    try:
        sources = tpr.load_table_sources([hy_gguf], "hy_v4_flash")
        tpr.install_deferred_tables(model, sources)
        (h,) = th._HOLDERS.values()
        nbytes = h.nbytes
        assert nbytes >= HY_ROWS * HY_DIMS
        mx.clear_cache()
        full = mx.get_active_memory()
        seen: list = []
        released = th.released

        def told(m):
            seen.append((mx.get_active_memory(), h in th.watch_drops()))
            released(m)

        monkeypatch.setattr(th, "released", told)
        assert tpr.drop_held_tables(model) == nbytes
        assert len(seen) == 1
        measured, listed = seen[0]
        assert listed and measured >= full - nbytes / 2, (
            listed, full - measured, nbytes)
        assert h not in th.watch_drops() and h.left == nbytes
        assert full - mx.get_active_memory() >= 0.9 * nbytes
    finally:
        src = getattr(table, "_kq_table_source", None)
        if src is not None:
            src.close()


def test_a_load_s_drop_is_watched_until_its_array_of_file_bytes_leaves(
        hy_gguf, monkeypatch):
    """The load's own drop of Hy4-flash's table told the holder gone and
    still holds the array of the file's bytes: a shed that measures the
    memory then finds the table in it, and its watch lists the table, so
    its bytes read back as the load's drop. After the drop the watch
    lists it no more."""
    import gmlx.stream.table_pread as tpr

    monkeypatch.setattr(th, "_LETTING_GO", [], raising=False)
    model = _HyModel()
    table = model.model.engram_embed
    try:
        sources = tpr.load_table_sources([hy_gguf], "hy_v4_flash")
        tpr.install_deferred_tables(model, sources)
        (h,) = th._HOLDERS.values()
        nbytes = h.nbytes
        mx.clear_cache()
        full = mx.get_active_memory()
        seen: list = []
        released = th.released

        def told(m):
            released(m)
            seen.append((h.gone, mx.get_active_memory(), th.watch_drops()))

        monkeypatch.setattr(th, "released", told)
        assert tpr.drop_held_tables(model) == nbytes
        (gone, measured, watched), = seen
        assert gone and measured >= full - nbytes / 2
        assert any(h is w for w in watched)
        assert th.dropped_for_others(watched, None) == nbytes
        assert th.watch_drops() == [] and th._LETTING_GO == []
        assert full - mx.get_active_memory() >= 0.9 * nbytes
    finally:
        src = getattr(table, "_kq_table_source", None)
        if src is not None:
            src.close()


def test_a_read_of_hy4_flash_s_held_table_ends_the_time_between_passes(
        hy_gguf):
    """Hy4-flash's engram table held in memory as an array of the file's
    bytes: the gather that reads it for a graph ends its worker's time
    between passes, and its next step boundary starts it again."""
    import gmlx.stream.table_pread as tpr

    model = _HyModel()
    table = model.model.engram_embed
    try:
        sources = tpr.load_table_sources([hy_gguf], "hy_v4_flash")
        tpr.install_deferred_tables(model, sources)
        assert getattr(table, "_kq_table_in_ram", False)
        th.at_step_boundary()
        assert th.between_passes()
        rows = table(mx.array(IDS, dtype=mx.int32))
        assert not th.between_passes()
        mx.eval(rows)
        th.at_step_boundary()
        assert th.between_passes()
    finally:
        src = getattr(table, "_kq_table_source", None)
        if src is not None:
            src.close()
