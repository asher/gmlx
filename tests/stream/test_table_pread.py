"""File-backed gather for a table past the device buffer ceiling."""
from __future__ import annotations

import gc
import threading
from concurrent.futures import CancelledError
from concurrent.futures import wait as futures_wait

import mlx.core as mx
import numpy as np
import pytest

from gmlx.stream.table_pread import (
    deferred_tables,
    install_deferred_tables,
    max_buffer_bytes,
    oversize_tables,
)
import gmlx.stream.table_stream as ts

gguf = pytest.importorskip("gguf")

ROWS, ROW_BYTES = 1000, 33


@pytest.fixture(autouse=True)
def _host_reads(monkeypatch):
    # The reader on the host thread is under test here; the lazy read
    # through kq.file_rows has its own tests at the end.
    monkeypatch.setenv("GMLX_TABLE_LAZY", "0")


@pytest.fixture
def table_gguf(tmp_path):
    """A deepseek41 GGUF whose one engram table is raw I8 rows."""
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(ROWS, ROW_BYTES), dtype=np.uint8)
    # E4M3 / E8M0 NaN codes are a decode error; keep them out of the fixture.
    raw[raw & 127 == 127] = 1
    raw[:, 32][raw[:, 32] == 255] = 127
    path = str(tmp_path / "t.gguf")
    w = gguf.GGUFWriter(path, "deepseek41")
    w.add_tensor("blk.1.engram_embd.weight", raw.view(np.int8),
                 raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_tensor("token_embd.weight", np.zeros((4, 8), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, raw


def _sources(path, monkeypatch, cap="1000"):
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", cap)
    return oversize_tables([path], "deepseek41")


def test_max_buffer_env_override(monkeypatch):
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", "123")
    assert max_buffer_bytes() == 123


def test_only_tables_past_the_ceiling(table_gguf, monkeypatch):
    path, _raw = table_gguf
    src = _sources(path, monkeypatch)
    assert list(src) == ["blk.1.engram_embd.weight"]
    s = src["blk.1.engram_embd.weight"]
    assert (s.rows, s.row_bytes, s.nbytes) == (ROWS, ROW_BYTES, ROWS * ROW_BYTES)

    # Under the ceiling nothing defers; an arch with no table registry never
    # scans at all.
    assert _sources(path, monkeypatch, cap="100000") == {}
    assert oversize_tables([path], "llama") == {}


def test_a_table_is_read_from_the_file_when_the_rest_fits_the_budget(
        table_gguf, monkeypatch):
    """A load whose other tensors fit the stream budget reads its tables
    from the file, so its experts stay resident, whether or not the whole
    load fits. A load that stays over without them holds them, unless the
    check before the load latched the step for the memory free now; a
    stream flag leaves them to the install's ladder, and
    GMLX_STREAM_PLE=0 keeps them."""
    import gmlx.stream.table_stream as ts

    path, _raw = table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    table, rest = ROWS * ROW_BYTES, 4 * 8 * 4

    def defer(budget, latched=False):
        return deferred_tables([path], "deepseek41", budget=budget,
                               latched=latched)

    assert list(defer(table + rest - 1)) == ["blk.1.engram_embd.weight"]
    assert list(defer(rest)) == ["blk.1.engram_embd.weight"]
    assert list(defer(table + rest)) == ["blk.1.engram_embd.weight"]
    assert list(defer(2 * (table + rest))) == ["blk.1.engram_embd.weight"]
    assert defer(rest - 1) == {}
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    ts.stream_tables_for_memory(path)
    assert list(defer(rest - 1)) == ["blk.1.engram_embd.weight"]
    ts.stream_tables_for_memory(path, False)
    assert defer(rest - 1) == {}
    assert defer(rest, latched=True) == {}
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    assert defer(rest) == {}
    assert defer(2 * (table + rest)) == {}
    # A table past the ceiling is read from the file whatever the budget.
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", "1000")
    assert list(defer(rest - 1, latched=True)) == ["blk.1.engram_embd.weight"]


def test_a_table_read_layer_by_layer_stays_for_the_install(tmp_path,
                                                           monkeypatch):
    """qwen4exp gathers its PLE rows in each layer, with no read ahead, so
    a load without a stream flag keeps the table, and the install's
    ladder streams it on the CPU stream under --stream-experts."""
    path = str(tmp_path / "q.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("per_layer_token_embd.weight",
                 np.ones((ROWS, ROW_BYTES), np.int8),
                 raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_tensor("token_embd.weight", np.zeros((4, 8), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    assert deferred_tables([path], "qwen4exp", budget=4 * 8 * 4,
                           latched=False) == {}


def test_read_rows_matches_the_file(table_gguf, monkeypatch):
    path, raw = table_gguf
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    try:
        ids = np.array([0, ROWS - 1, 17, 17, 4])
        got = s.read(ids)
        assert got.dtype == np.uint8 and got.shape == (5, ROW_BYTES)
        assert np.array_equal(got, raw[ids])
        # A whole-table read exercises every page boundary.
        assert np.array_equal(s.read(np.arange(ROWS)), raw)
        with pytest.raises(IndexError):
            s.read(np.array([ROWS]))
    finally:
        s.close()


def test_read_is_worker_count_independent(table_gguf, monkeypatch):
    path, raw = table_gguf
    monkeypatch.setenv("GMLX_TABLE_PREAD_WORKERS", "1")
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    try:
        ids = np.arange(0, ROWS, 7)
        assert np.array_equal(s.read(ids), raw[ids])
    finally:
        s.close()


def _engram_table():
    from gmlx.models.deepseek_v41.model import EngramTable

    return EngramTable(ROWS, 32, f"e4m3_e8m0_32_row{ROW_BYTES}")


def test_install_swaps_the_table_onto_the_file(table_gguf, monkeypatch):
    path, raw = table_gguf
    src = _sources(path, monkeypatch)
    table = _engram_table()
    want = table.decode_gathered(mx.array(raw[[3, 900, 3]]))

    model = _FakeModel(table)
    assert install_deferred_tables(model, src) == ["blk.1.engram_embd.weight"]
    try:
        assert getattr(table, "weight", None) is None, "placeholder still held"
        # No array, so no budget seam counts it; the file size lives on
        # the source.
        assert ts.table_bytes(model) == 0
        assert ts.streamed_table_bytes(model) == 0
        assert table._kq_table_source.nbytes == ROWS * ROW_BYTES
        assert table._kq_table_streamed
        got = table(mx.array([[3, 900, 3]]))
        assert got.shape == (1, 3, 32)
        assert mx.array_equal(got, want.reshape(1, 3, 32))
        repr(table)  # the placeholder is gone; _extra_repr must not read it
        assert install_deferred_tables(model, src) == []  # idempotent
    finally:
        table._kq_table_source.close()


def test_prefetch_joins_the_same_ids_and_rereads_others(table_gguf, monkeypatch):
    path, raw = table_gguf
    src = _sources(path, monkeypatch)
    table = _engram_table()
    model = _FakeModel(table)
    install_deferred_tables(model, src)
    s = table._kq_table_source
    try:
        ids = mx.array([[3, 900, 3]])
        table.prefetch(ids)
        assert table._kq_ahead is not None
        got = table(ids)
        assert table._kq_ahead is None
        assert s.gathers == 1, "the call must join the read, not repeat it"
        want = table.decode_gathered(mx.array(raw[[3, 900, 3]])).reshape(1, 3, 32)
        assert mx.array_equal(got, want)
        # Other ids than the prefetched ones: the call reads for itself.
        table.prefetch(ids)
        other = mx.array([[5, 6]])
        got = table(other)
        assert s.gathers == 3
        assert mx.array_equal(
            got, table.decode_gathered(mx.array(raw[[5, 6]])).reshape(1, 2, 32))
        assert table(other).shape == (1, 2, 32)  # no prefetch pending
    finally:
        s.close()


def test_install_refuses_a_source_with_no_module(table_gguf, monkeypatch):
    path, _raw = table_gguf
    src = _sources(path, monkeypatch)
    with pytest.raises(ValueError, match="no module to attach"):
        install_deferred_tables(_FakeModel(None), src)
    assert install_deferred_tables(_FakeModel(None), {}) == []


class _Layer:
    def __init__(self, engram):
        self.engram = engram


class _Inner:
    def __init__(self, table):
        self.layers = [_Layer(None), _Layer(_Engram(table))] if table else []


class _Engram:
    def __init__(self, table):
        self.embed = table


class _FakeModel:
    """The shape ``streamable_tables_for`` walks: model.layers[i].engram."""
    model_type = "deepseek_v41"

    def __init__(self, table):
        self.model = _Inner(table)


def test_a_dropped_module_closes_its_source(table_gguf, monkeypatch):
    """The fd and the reader pool must not outlive the table."""
    path, _raw = table_gguf
    src = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    model = _FakeModel(_engram_table())
    install_deferred_tables(model, {"blk.1.engram_embd.weight": src})
    src.read(np.array([0]))               # open the fd and the pool
    assert src._fd is not None and src._pool is not None

    del model
    gc.collect()   # a loaded model sits in reference cycles; see installs.py
    assert src._fd is None and src._pool is None


def test_a_kquant_table_past_the_ceiling_is_refused(table_gguf, monkeypatch):
    """Skipped tensors bring no scales, so there is nothing to dequantize
    against."""
    path, _raw = table_gguf
    src = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    table = _engram_table()
    table.kquant_type = "q2_k"
    model = _FakeModel(table)
    install_deferred_tables(model, {"blk.1.engram_embd.weight": src})
    try:
        with pytest.raises(NotImplementedError, match="q2_k table past"):
            table(mx.array([[1]]))
    finally:
        src.close()


def test_gather_stats_totals_the_row_reads(table_gguf, monkeypatch):
    from gmlx.stream.table_pread import gather_stats

    path, _raw = table_gguf
    src = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    model = _FakeModel(_engram_table())
    install_deferred_tables(model, {"blk.1.engram_embd.weight": src})
    try:
        assert gather_stats(model) == {"tables": 1, "gathers": 0, "rows": 0,
                                       "ahead": 0, "seconds": 0.0}
        model.model.layers[1].engram.embed(mx.array([[3, 900, 3]]))
        got = gather_stats(model)
        # Duplicate ids read once.
        assert (got["tables"], got["gathers"], got["rows"]) == (1, 1, 2)
        assert got["seconds"] > 0
    finally:
        src.close()


def test_close_returns_while_a_read_ahead_is_queued(table_gguf, monkeypatch):
    """A read-ahead takes the source lock when it starts. A close that
    waits for it while holding that lock never returns."""
    path, raw = table_gguf
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    s.read(np.array([0]))                # open the fd and the pools
    gate = threading.Event()
    s._ahead.submit(gate.wait)           # holds the one read-ahead thread
    try:
        queued = s.read_ahead(np.array([1, 2]))
        closer = threading.Thread(target=s.close, daemon=True)
        closer.start()
        closer.join(0.5)
    finally:
        gate.set()
    closer.join(5)
    if closer.is_alive():
        # Free the read-ahead worker, or the interpreter hangs at exit
        # joining it.
        s._lock.release()
        closer.join(5)
        pytest.fail("close deadlocked against the read-ahead")
    assert queued.cancelled() or queued.exception() is not None
    assert s._fd is None and s._pool is None and s._ahead is None


def test_a_read_after_close_raises(table_gguf, monkeypatch):
    path, _raw = table_gguf
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    s.read(np.array([0]))
    s.close()
    s.close()                            # idempotent
    with pytest.raises(RuntimeError, match="is closed"):
        s.read(np.array([0]))
    with pytest.raises(RuntimeError, match="is closed"):
        s.read_ahead(np.array([0]))
    assert s._fd is None


def test_close_leaves_the_fd_to_the_read_in_flight(table_gguf, monkeypatch):
    """A read in flight keeps its fd until it ends, so a close never hands
    its preads a closed or reused descriptor."""
    import gmlx.stream.table_pread as tp

    path, raw = table_gguf
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    started, gate = threading.Event(), threading.Event()
    real = tp.read_range_aligned

    def slow(fd, mv, off, size):
        started.set()
        gate.wait()
        real(fd, mv, off, size)

    monkeypatch.setattr(tp, "read_range_aligned", slow)
    fut = s.read_ahead(np.array([7]))
    try:
        assert started.wait(5)
        s.close(wait=False)
        assert s._fd is not None, "fd closed under a read in flight"
    finally:
        gate.set()
    assert np.array_equal(fut.result(timeout=5), raw[[7]])
    assert s._fd is None


def test_a_refused_submit_waits_for_the_reads_already_queued(
        table_gguf, monkeypatch):
    """A close between the row-pool submits of one read refuses the rest.
    The read raises, and the fd stays open until the fills already
    submitted end, so no pread runs on a closed or reused fd."""
    import os

    import gmlx.stream.table_pread as tp

    monkeypatch.setenv("GMLX_TABLE_PREAD_WORKERS", "4")
    path, _raw = table_gguf
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    fd, pool, _ = s._ready()
    s._release()
    closed, late = threading.Event(), []
    running, close_called = threading.Semaphore(0), threading.Event()
    real_read, real_close = tp.read_range_aligned, os.close

    def read(rfd, mv, off, size):
        if rfd == fd and not close_called.is_set():
            # A fill holds here until the close: its reads straddle it.
            running.release()
            close_called.wait(30)
        if rfd == fd and closed.is_set():
            late.append(off)
        return real_read(rfd, mv, off, size)

    def close(cfd):
        if cfd == fd:
            closed.set()
        return real_close(cfd)

    monkeypatch.setattr(tp, "read_range_aligned", read)
    monkeypatch.setattr(tp.os, "close", close)
    real_submit, submitted = pool.submit, []

    def submit(fn, *args):
        if len(submitted) == 2:
            for _ in range(2):           # the first two fills are running
                assert running.acquire(timeout=30)
            closer = threading.Thread(target=s.close, kwargs={"wait": False})
            closer.start()
            closer.join()
            close_called.set()
        submitted.append(real_submit(fn, *args))
        return submitted[-1]

    monkeypatch.setattr(pool, "submit", submit)
    with pytest.raises(RuntimeError):
        s.read(np.arange(40))
    futures_wait(submitted, timeout=30)
    assert len(submitted) == 2
    assert closed.is_set() and s._fd is None
    assert late == [], f"{len(late)} preads ran on the closed fd"


def test_the_finalizer_closes_without_joining_the_readers(
        table_gguf, monkeypatch):
    """A dropped module closes its source from whatever thread collects
    it, a reader thread included, which must not join itself or the
    read-ahead that waits on it."""
    import types
    import weakref

    import gmlx.stream.table_pread as tp

    monkeypatch.setenv("GMLX_TABLE_PREAD_WORKERS", "4")
    path, raw = table_gguf
    src = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    finalizers = []

    def finalize(obj, fn, *args):
        finalizers.append(weakref.finalize(obj, fn, *args))
        return finalizers[-1]

    monkeypatch.setattr(tp, "weakref", types.SimpleNamespace(finalize=finalize))
    model = _FakeModel(_engram_table())
    install_deferred_tables(model, {"blk.1.engram_embd.weight": src})
    (fin,) = finalizers
    # A close that joins would deadlock the reader below. Fail first.
    assert fin.peek()[2] == (False,), "the finalizer's close joins the readers"
    real, errors = tp.read_range_aligned, []

    def read(fd, mv, off, size):
        if threading.current_thread().name.startswith("gmlx-table_") \
                and fin.alive:
            try:
                fin()                    # as a collection on this thread
            except Exception as e:       # noqa: BLE001
                errors.append(e)
        return real(fd, mv, off, size)

    _, pool, _ = src._ready()
    src._release()
    real_submit, fills = pool.submit, []

    def submit(fn, *args):
        fills.append(real_submit(fn, *args))
        return fills[-1]

    monkeypatch.setattr(pool, "submit", submit)
    monkeypatch.setattr(tp, "read_range_aligned", read)
    fut = src.read_ahead(np.arange(40))
    done, _ = futures_wait([fut], timeout=5)
    if not done:
        # A read-ahead left waiting on the fills the close cancelled would
        # hang interpreter exit, which joins its worker. Wake it first.
        for f in fills:
            if f.cancelled():
                f.set_running_or_notify_cancel()
        pytest.fail("the read-ahead never ended after the finalizer's close")
    assert errors == []
    try:
        assert np.array_equal(fut.result(), raw[:40])
    except (CancelledError, RuntimeError):
        pass              # the close cancelled a queued fill or refused one
    assert src._fd is None
    del model


def test_a_close_that_cancels_queued_fills_ends_the_read(
        table_gguf, monkeypatch):
    """A close cancels the row fills no worker has started. The read they
    belong to raises rather than wait on them forever."""
    monkeypatch.setenv("GMLX_TABLE_PREAD_WORKERS", "4")
    path, _raw = table_gguf
    s = _sources(path, monkeypatch)["blk.1.engram_embd.weight"]
    _, pool, _ = s._ready()
    s._release()
    gate, busy = threading.Event(), threading.Semaphore(0)

    def hold():
        busy.release()
        gate.wait()

    for _ in range(4):                   # every row worker is busy
        pool.submit(hold)
    for _ in range(4):
        assert busy.acquire(timeout=5)
    real_submit, submitted, queued = pool.submit, [], threading.Event()

    def submit(fn, *args):
        submitted.append(real_submit(fn, *args))
        if len(submitted) == 4:
            queued.set()
        return submitted[-1]

    monkeypatch.setattr(pool, "submit", submit)
    raised = []

    def read():
        try:
            s.read(np.arange(40))
        except BaseException as e:       # noqa: BLE001
            raised.append(e)

    reader = threading.Thread(target=read, daemon=True)
    try:
        reader.start()
        assert queued.wait(5)
        s.close(wait=False)
    finally:
        gate.set()
    reader.join(5)
    assert not reader.is_alive(), "the read waits on a cancelled fill"
    assert all(f.cancelled() for f in submitted)
    assert len(raised) == 1 and isinstance(raised[0], CancelledError)
    assert s._fd is None


# The PLE-keyed conversion stores one shared table in a GGUF quant (Q5_K
# on the 1017 UD-IQ2_XXS file).
Q5K_ROWS, Q5K_DIMS, Q5K_BYTES = 40, 256, 176


@pytest.fixture
def q5k_table_gguf(tmp_path):
    rng = np.random.default_rng(11)
    raw = rng.integers(0, 256, size=(Q5K_ROWS, Q5K_BYTES), dtype=np.uint8)
    # Each block opens with its f16 scale and min; keep them finite.
    dd = rng.uniform(0.01, 0.1, size=(Q5K_ROWS, 2)).astype(np.float16)
    raw[:, :4] = dd.view(np.uint8).reshape(Q5K_ROWS, 4)
    path = str(tmp_path / "q5k.gguf")
    w = gguf.GGUFWriter(path, "deepseek41")
    w.add_tensor("per_layer_token_embd.weight", raw,
                 raw_dtype=gguf.GGMLQuantizationType.Q5_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, raw


class _SharedInner:
    def __init__(self, table):
        self.engram_embed = table
        self.layers = []


class _SharedModel:
    model_type = "deepseek_v41"

    def __init__(self, table):
        self.model = _SharedInner(table)


def test_a_kquant_table_past_the_ceiling_decodes_from_the_file(
        q5k_table_gguf, monkeypatch):
    from gguf.quants import dequantize as gguf_dequantize
    from mlx_kquant.nn import KQuantEmbedding

    from gmlx.load.dtypes import activation_dtype
    from gmlx.models.deepseek_v41.model import EngramTable

    path, raw = q5k_table_gguf
    src = _sources(path, monkeypatch)
    s = src["per_layer_token_embd.weight"]
    assert (s.codec, s.dims, s.row_bytes) == ("q5_k", Q5K_DIMS, Q5K_BYTES)

    table = EngramTable(Q5K_ROWS, Q5K_DIMS)
    model = _SharedModel(table)
    assert install_deferred_tables(model, src) == ["per_layer_token_embd.weight"]
    try:
        ids = [[3, 39, 3], [0, 17, 8]]
        got = table(mx.array(ids))
        # The same bytes held in an array, through the resident gather.
        resident = KQuantEmbedding(Q5K_ROWS, Q5K_DIMS, "q5_k",
                                   out_dtype=activation_dtype("deepseek_v41"))
        resident.weight = mx.array(raw)
        want = resident(mx.array(ids))
        assert got.shape == (2, 3, Q5K_DIMS) and got.dtype == want.dtype
        assert mx.array_equal(got, want)
        # And against gguf-py's decode of the format.
        ref = gguf_dequantize(raw, gguf.GGMLQuantizationType.Q5_K)[np.array(ids)]
        assert np.allclose(np.array(got.astype(mx.float32)), ref,
                           rtol=1e-2, atol=1e-3)
    finally:
        s.close()


def test_a_table_codec_the_build_lacks_is_refused(q5k_table_gguf, monkeypatch):
    import mlx_kquant as kq

    from gmlx.models.deepseek_v41.model import EngramTable

    path, _raw = q5k_table_gguf
    src = _sources(path, monkeypatch)
    monkeypatch.setattr(kq, "codecs", lambda: ["q8_0"])
    try:
        with pytest.raises(RuntimeError, match="q5_k codec"):
            install_deferred_tables(
                _SharedModel(EngramTable(Q5K_ROWS, Q5K_DIMS)), src)
    finally:
        src["per_layer_token_embd.weight"].close()


# The larger unsloth quants store the shared table as MXFP8 on GGML type
# id 43: per 32 values, one E8M0 scale byte, then 32 E4M3 bytes.
MX_ROWS, MX_DIMS = 24, 256


def _mxfp8_reference(raw: np.ndarray) -> np.ndarray:
    """A numpy port of the format's reference row decode."""
    code = np.arange(256)
    exp, man = (code >> 3) & 15, code & 7
    e4m3 = np.where(exp > 0, (8 + man) * 2.0 ** (exp - 10), man * 2.0 ** -9)
    e4m3 = np.where(code & 128, -e4m3, e4m3)
    e4m3[(code & 127) == 127] = np.nan
    blocks = raw.reshape(raw.shape[0], -1, 33)
    scale = 2.0 ** (blocks[..., :1].astype(np.float64) - 127)
    scale[blocks[..., :1] == 255] = np.nan
    return (e4m3[blocks[..., 1:]] * scale).reshape(raw.shape[0], -1)


@pytest.fixture
def mxfp8_table_gguf(tmp_path):
    from helpers import mint_type43_gguf

    rng = np.random.default_rng(13)
    raw = rng.integers(0, 256, size=(MX_ROWS, MX_DIMS // 32, 33),
                       dtype=np.uint8)
    # Every E4M3 code, both NaN codes among them, and scales across the
    # range, up to the NaN code. Scales at the bottom of the range give
    # subnormal values, which the GPU flushes to zero.
    raw[:8, :, 1:] = np.arange(256, dtype=np.uint8).reshape(8, 1, 32)
    raw[:, :, 0] = rng.integers(100, 140, size=(MX_ROWS, MX_DIMS // 32))
    raw[8, :, 0] = [16, 64, 126, 127, 128, 200, 254, 255]
    raw = raw.reshape(MX_ROWS, -1)
    path = str(tmp_path / "mxfp8.gguf")
    mint_type43_gguf(path, [("per_layer_token_embd.weight",
                             (MX_DIMS, MX_ROWS), "MXFP8", raw.tobytes())])
    return path, raw


def test_an_mxfp8_table_past_the_ceiling_decodes_from_the_file(
        mxfp8_table_gguf, monkeypatch):
    from gmlx.models.deepseek_v41.model import EngramTable

    path, raw = mxfp8_table_gguf
    src = _sources(path, monkeypatch)
    s = src["per_layer_token_embd.weight"]
    assert (s.codec, s.dims, s.row_bytes) == ("mxfp8", MX_DIMS, 264)

    # Read without a kquant mxfp8 codec.
    import mlx_kquant as kq
    monkeypatch.setattr(kq, "codecs", lambda: ["q8_0"])
    table = EngramTable(MX_ROWS, MX_DIMS)
    install_deferred_tables(_SharedModel(table), src)
    try:
        ids = np.array([[0, 7, 8, 23, 8]])
        got = np.array(table(mx.array(ids)).astype(mx.float32))[0]
        want = _mxfp8_reference(raw)[ids[0]]
        # The engram path rounds rows to bfloat16, as the reference does.
        # The largest scales overflow float32, on both sides.
        with np.errstate(over="ignore"):
            want = want.astype(np.float32)
        want = np.array(mx.array(want).astype(mx.bfloat16).astype(mx.float32))
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.array_equal(np.nan_to_num(got), np.nan_to_num(want))
    finally:
        s.close()


def test_an_mxfp8_table_is_read_from_the_file_when_kquant_cannot_hold_it(
        mxfp8_table_gguf, monkeypatch):
    """Under the ceiling too: without an mxfp8 codec, mlx-kquant would load
    the table as STQ1_0 weights, which share its type id."""
    import mlx_kquant as kq

    path, _raw = mxfp8_table_gguf
    monkeypatch.setattr(kq, "codecs", lambda: ["q8_0", "stq1_0"])
    src = _sources(path, monkeypatch, cap=str(1 << 40))
    assert list(src) == ["per_layer_token_embd.weight"]
    src["per_layer_token_embd.weight"].close()
    monkeypatch.setattr(kq, "codecs", lambda: ["q8_0", "stq1_0", "mxfp8"])
    assert _sources(path, monkeypatch, cap=str(1 << 40)) == {}


def test_a_bf16_table_past_the_ceiling_decodes_from_the_file(tmp_path,
                                                            monkeypatch):
    """The converter can also write the table unquantized."""
    from gmlx.models.deepseek_v41.model import EngramTable

    rows, dims = 16, 64
    vals = np.random.default_rng(17).standard_normal((rows, dims)).astype(
        np.float32)
    bf16 = mx.array(vals).astype(mx.bfloat16)
    path = str(tmp_path / "bf16.gguf")
    w = gguf.GGUFWriter(path, "deepseek41")
    w.add_tensor("per_layer_token_embd.weight", np.array(bf16.view(mx.uint16)),
                 raw_dtype=gguf.GGMLQuantizationType.BF16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    src = _sources(path, monkeypatch)
    s = src["per_layer_token_embd.weight"]
    assert (s.codec, s.dims, s.row_bytes) == ("bf16", dims, 2 * dims)
    table = EngramTable(rows, dims)
    install_deferred_tables(_SharedModel(table), src)
    try:
        ids = [[0, 15, 3]]
        got = table(mx.array(ids))
        assert mx.array_equal(got.astype(mx.bfloat16), bf16[mx.array(ids)])
    finally:
        s.close()


def _lazy(monkeypatch):
    import mlx_kquant as kq

    if not hasattr(kq, "file_rows"):
        pytest.skip("this mlx-kquant has no file_rows")
    monkeypatch.setenv("GMLX_TABLE_LAZY", "1")


def test_a_lazy_read_returns_the_file_rows_without_a_host_sync(
        table_gguf, monkeypatch):
    path, raw = table_gguf
    src = _sources(path, monkeypatch)
    _lazy(monkeypatch)
    table = _engram_table()
    install_deferred_tables(_FakeModel(table), src)
    s = table._kq_table_source
    try:
        # Ids that are still a graph: the host reader would evaluate them.
        ids = mx.array([[3, 900, 3], [0, 999, 500]]) + mx.array(0)
        table.prefetch(ids)
        out = table(ids)
        assert s._fd is None  # the host reader never opened the file
        want = table.decode_gathered(mx.array(raw[np.array(ids)]))
        assert mx.array_equal(out, want)
        assert s.gathers == 1 and s.gathered_rows == 6
    finally:
        s.close()
    with pytest.raises(RuntimeError, match="closed"):
        table(mx.array([[1]]))


def test_rows_by_slot_reads_each_slot_alone_and_matches_one_read(
        table_gguf, monkeypatch):
    path, raw = table_gguf
    src = _sources(path, monkeypatch)
    _lazy(monkeypatch)
    table = _engram_table()
    install_deferred_tables(_FakeModel(table), src)
    s = table._kq_table_source
    try:
        # [B, L, slots, cols], still a graph.
        ids = mx.array([[[[3, 900], [0, 999], [500, 3]],
                         [[7, 7], [1, 2], [998, 0]]]]) + mx.array(0)
        rows = table.rows_by_slot(ids)
        assert s._fd is None  # the host reader never opened the file
        assert len(rows) == 3 and s.gathers == 3 and s.gathered_rows == 12
        want = table.decode_gathered(mx.array(raw[np.array(ids)]))
        for slot, got in enumerate(rows):
            assert mx.array_equal(got, want[:, :, slot])
    finally:
        s.close()


def test_rows_held_ahead_serve_the_call_they_were_read_for(
        table_gguf, monkeypatch):
    path, raw = table_gguf
    src = _sources(path, monkeypatch)
    _lazy(monkeypatch)
    table = _engram_table()
    install_deferred_tables(_FakeModel(table), src)
    s = table._kq_table_source
    rng = np.random.default_rng(5)
    try:
        # [B, L, slots, cols] of the chunk to come, still a graph.
        ahead = mx.array(rng.integers(0, ROWS, (2, 6, 3, 2))) + mx.array(0)
        want = table.decode_gathered(mx.array(raw[np.array(ahead)]))

        # The whole chunk: no second read.
        table.hold_ahead(ahead)
        assert s.gathers == 3 and s.gathered_rows == 72
        rows = table.rows_by_slot(ahead + mx.array(0))
        assert s.gathers == 3 and s.ahead_rows == 72
        for slot, got in enumerate(rows):
            assert mx.array_equal(got, want[:, :, slot])

        # A shorter chunk takes the rows it opens with.
        table.hold_ahead(ahead)
        rows = table.rows_by_slot(ahead[:, :4])
        assert s.gathers == 6
        for slot, got in enumerate(rows):
            assert mx.array_equal(got, want[:, :4, slot])

        # Held once: the same ids read again.
        rows = table.rows_by_slot(ahead)
        assert s.gathers == 9

        # Other ids, a longer chunk and another batch read for themselves
        # and drop what was held.
        other = mx.array(rng.integers(0, ROWS, (2, 6, 3, 2)))
        for ids in (other, mx.concatenate([ahead, other], axis=1), ahead[:1]):
            table.hold_ahead(ahead)
            before = s.gathers
            rows = table.rows_by_slot(ids)
            assert s.gathers == before + 3
            assert "_kq_rows_ahead" not in table.__dict__
            assert s.ahead_rows == 72 + 48
            want_ids = table.decode_gathered(mx.array(raw[np.array(ids)]))
            for slot, got in enumerate(rows):
                assert mx.array_equal(got, want_ids[:, :, slot])
    finally:
        s.close()


def test_rows_by_slot_leaves_a_host_read_to_the_call(table_gguf, monkeypatch):
    path, _raw = table_gguf
    src = _sources(path, monkeypatch)
    table = _engram_table()
    install_deferred_tables(_FakeModel(table), src)
    try:
        ids = mx.zeros((1, 2, 3, 2), dtype=mx.int64)
        assert table.rows_by_slot(ids) is None
    finally:
        table._kq_table_source.close()


def test_a_lazy_mxfp8_table_decodes_as_the_host_read_does(
        mxfp8_table_gguf, monkeypatch):
    from gmlx.models.deepseek_v41.model import EngramTable

    path, _raw = mxfp8_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", "1000")
    ids = mx.array([[0, 7, 23, 7]])
    outs = []
    for lazy in ("0", "1"):
        if lazy == "1":
            _lazy(monkeypatch)
        src = oversize_tables([path], "deepseek41")
        table = EngramTable(MX_ROWS, MX_DIMS)
        install_deferred_tables(_SharedModel(table), src)
        try:
            outs.append(np.array(table(ids).astype(mx.float32)))
        finally:
            table._kq_table_source.close()
    assert np.array_equal(outs[0], outs[1], equal_nan=True)


def test_a_lazy_q5k_table_decodes_and_splits_by_slot(
        q5k_table_gguf, monkeypatch):
    from gmlx.models.deepseek_v41.model import EngramTable

    path, _raw = q5k_table_gguf
    ids = mx.array([[[[3, 39], [0, 17]], [[8, 3], [12, 1]]]])
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", "1000")
    src0 = oversize_tables([path], "deepseek41")
    t0 = EngramTable(Q5K_ROWS, Q5K_DIMS)
    install_deferred_tables(_SharedModel(t0), src0)
    try:
        want = t0(ids)
        mx.eval(want)
    finally:
        t0._kq_table_source.close()

    _lazy(monkeypatch)
    src1 = oversize_tables([path], "deepseek41")
    t1 = EngramTable(Q5K_ROWS, Q5K_DIMS)
    install_deferred_tables(_SharedModel(t1), src1)
    try:
        slots = t1.rows_by_slot(ids)
        assert slots is not None and len(slots) == 2
        assert t1._kq_table_source._fd is None
        for s_idx, got in enumerate(slots):
            assert mx.array_equal(got, want[:, :, s_idx])
    finally:
        t1._kq_table_source.close()


def test_a_lazy_read_of_a_row_past_the_table_raises_on_the_next_call(
        table_gguf, monkeypatch):
    import mlx_kquant as kq

    path, _raw = table_gguf
    src = _sources(path, monkeypatch)
    _lazy(monkeypatch)
    table = _engram_table()
    install_deferred_tables(_FakeModel(table), src)
    s = table._kq_table_source
    before = kq.file_rows_failures()
    try:
        mx.eval(table(mx.array([[ROWS + 5]])))
        with pytest.raises(OSError, match="could not be read"):
            table(mx.array([[1]]))
        mx.eval(table(mx.array([[1]])))  # the count is settled
    finally:
        s.close()
        # mlx-kquant's count is process-wide and never resets: the table
        # stream reads it too, and this test's failed row is none of its.
        ts._FILE_ROWS_FAILED += kq.file_rows_failures() - before


# --- a table held in memory as its bytes (hy_v4_flash F8_E4M3) ------------

HY_ROWS, HY_DIMS = 64, 96
HY_TABLE = "per_layer_token_embd.weight"


@pytest.fixture
def hy_table_gguf(tmp_path):
    """Hy4-flash's layout in small: an STQ1_0 weight, then the engram
    table as plain F8_E4M3, which starts off a page boundary."""
    from helpers import mint_type43_gguf

    rng = np.random.default_rng(11)
    raw = rng.integers(0, 256, size=(HY_ROWS, HY_DIMS), dtype=np.uint8)
    raw[raw & 127 == 127] = 1          # E4M3 NaN codes
    path = str(tmp_path / "hy.gguf")
    mint_type43_gguf(path, [("blk.0.ffn_up.weight", (1024,), "STQ1_0", None),
                            (HY_TABLE, (HY_DIMS, HY_ROWS), "F8_E4M3",
                             raw.tobytes())], arch="hy_v4_flash")
    return path, raw


class _HyModel:
    """The shape the hy_v4_flash tiers walk: model.engram_embed."""
    model_type = "hy_v4_flash"

    def __init__(self, table):
        import types

        self.model = types.SimpleNamespace(engram_embed=table)


def _hy_table():
    from gmlx.models.deepseek_v41.model import EngramTable

    return EngramTable(HY_ROWS, HY_DIMS)


def _allow_hold(monkeypatch, path):
    """The check before the load passed with the table held
    (``table_stream.allow_table_hold``)."""
    monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
    ts.allow_table_hold(path)


def _placed(path, arch, budget, latched=False, env=None):
    """(read from the file, held in memory) for a load under ``budget``."""
    from gmlx.stream.table_pread import ram_tables

    kw = dict(budget=budget, latched=latched, env=env)
    return (list(deferred_tables([path], arch, **kw)),
            list(ram_tables([path], arch, **kw)))


def test_an_f8_table_is_held_when_the_whole_load_fits(hy_table_gguf,
                                                      monkeypatch):
    """Hy4-flash holds its F8_E4M3 table as its bytes when the whole load
    fits the budget, and reads it from the file when it is over, when a
    stream flag or the check before the load asks, when no buffer holds
    it, or under GMLX_STREAM_PLE=1. Another arch reads it from the file
    unless its model is set to ``tables: memory``."""
    from gmlx.load.discovery import text_tensor_bytes

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    text = text_tensor_bytes(path)
    held, drive = ([], [HY_TABLE]), ([HY_TABLE], [])
    assert _placed(path, "hy_v4_flash", text) == held
    assert _placed(path, "hy_v4_flash", text - 1) == drive
    assert _placed(path, "hy_v4_flash", text, latched=True) == drive
    ts.stream_tables_for_memory(path)
    assert _placed(path, "hy_v4_flash", text) == drive
    ts.stream_tables_for_memory(path, False)
    for ple in ("1", "disk"):
        monkeypatch.setenv("GMLX_STREAM_PLE", ple)
        assert _placed(path, "hy_v4_flash", text) == drive
    for ple in ("auto", "memory", "0"):
        monkeypatch.setenv("GMLX_STREAM_PLE", ple)
        assert _placed(path, "hy_v4_flash", text) == held
        assert _placed(path, "hy_v4_flash", text - 1) == drive
    monkeypatch.delenv("GMLX_STREAM_PLE")
    assert _placed(path, "deepseek41", text) == drive
    assert _placed(path, "deepseek41", text,
                   env={"GMLX_STREAM_PLE": "memory"}) == held
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(HY_ROWS * HY_DIMS - 1))
    assert _placed(path, "hy_v4_flash", text) == drive


def test_the_tables_key_reaches_the_load_through_its_env_window(
        hy_table_gguf, monkeypatch):
    """Each word of a model's ``tables`` key, from the config through
    ``env_for``, places the table, and wins over GMLX_STREAM_PLE."""
    from gmlx.config import build_config, env_for, resolve_model
    from gmlx.load.discovery import text_tensor_bytes

    import gmlx.config as cfgmod

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.setenv("GMLX_STREAM_PLE", "1")
    monkeypatch.setattr(cfgmod, "SHELL_STREAM_PLE", "1")
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    text = text_tensor_bytes(path)
    cfg = build_config({"models": {
        w: {"path": path, "tables": w} for w in ("auto", "memory", "disk")}})
    env = {w: env_for(resolve_model(w, cfg)) for w in cfg.models}
    for arch, word, held in (("hy_v4_flash", "auto", True),
                             ("hy_v4_flash", "memory", True),
                             ("hy_v4_flash", "disk", False),
                             ("deepseek41", "auto", False),
                             ("deepseek41", "memory", True)):
        assert _placed(path, arch, text, env=env[word]) == (
            ([], [HY_TABLE]) if held else ([HY_TABLE], [])), (arch, word)
    # Without the key the shell's variable decides.
    cfg = build_config({"models": {"m": {"path": path}}})
    bare = env_for(resolve_model("m", cfg))
    assert bare["GMLX_STREAM_PLE"] == "1"
    assert _placed(path, "hy_v4_flash", text, env=bare) == ([HY_TABLE], [])


def test_a_held_table_gathers_what_the_file_read_gives(hy_table_gguf,
                                                        monkeypatch):
    """The held table's bytes come in by chunked reads off the page
    boundary, into a buffer that is rows by row_bytes (an MLX dimension
    stops at 2**31, and the real table is 63 GB) with the table at its
    file page phase; a gather from them decodes as a row read from the
    file does. The held table is a weight: no ladder sees it."""
    import mmap

    import gmlx.device as device
    import gmlx.stream.table_pread as tpr
    from gmlx.load.discovery import text_tensor_bytes

    path, raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(tpr, "_HOLD_CHUNK", 1000)
    monkeypatch.setattr(tpr, "_HOLD_READERS", 3)
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    shapes, zeros = [], mx.zeros
    monkeypatch.setattr(mx, "zeros", lambda shape, *a, **k: (
        shapes.append(tuple(shape)), zeros(shape, *a, **k))[1])
    _allow_hold(monkeypatch, path)
    sources = tpr.load_table_sources([path], "hy_v4_flash")
    assert [(n, s.in_ram) for n, s in sources.items()] == [(HY_TABLE, True)]
    src = sources[HY_TABLE]
    assert src.offset % 4096
    table = _hy_table()
    model = _HyModel(table)
    shapes.clear()
    attached = install_deferred_tables(model, sources)
    assert attached == [HY_TABLE]
    # On the GPU the buffer is not written before the reads fill it.
    gpu = mx.default_device() == mx.gpu and mx.metal.is_available()
    assert [s[1:] for s in shapes] == ([] if gpu else [(HY_DIMS,)])
    host = np.array(table.weight, copy=False)
    assert (host.ctypes.data - src.offset) % mmap.PAGESIZE == 0
    assert tpr.install_lines(sources, attached) == [
        f"[install] 1 table(s) held in memory, 0.0 GB: {HY_TABLE}"]
    assert table.weight.dtype == mx.uint8
    assert np.array_equal(np.array(table.weight), raw)
    assert ts.streamable_tables_for(model) == []
    assert ts.table_bytes(model) == 0
    assert [m for _, m in ts.streamable_tables_for(
        model, include_in_ram=True)] == [table]
    assert install_deferred_tables(model, sources) == []

    file_src = oversize_tables([path], "hy_v4_flash")
    file_table = _hy_table()
    install_deferred_tables(_HyModel(file_table), file_src)
    try:
        ids = mx.array([[3, HY_ROWS - 1, 3, 0]])
        got, want = table(ids), file_table(ids)
        assert got.shape == (1, 4, HY_DIMS) and got.dtype == want.dtype
        assert mx.array_equal(got, want)
    finally:
        file_table._kq_table_source.close()


def test_a_held_table_loads_with_no_tensor_of_its_own(hy_table_gguf,
                                                       monkeypatch):
    """The load's check that every parameter has a tensor leaves out a
    table held in memory: its bytes came from the file at the install."""
    import mlx.nn as nn

    import gmlx.device as device
    import gmlx.stream.table_pread as tpr
    from gmlx.load.discovery import text_tensor_bytes
    from gmlx.load.loader import _install_and_load

    path, raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_type = "hy_v4_flash"
            self.model = nn.Module()
            self.model.engram_embed = _hy_table()
            self.model.proj = nn.Linear(4, 4, bias=False)

    net = Net()
    _allow_hold(monkeypatch, path)
    sources = tpr.load_table_sources([path], "hy_v4_flash")
    _install_and_load(net, {"model.proj.weight": mx.ones((4, 4))}, {},
                      log=lambda *_a: None, deferred_tables=sources,
                      text_patches=False)
    assert tpr.held_table_params(net) == {"model.engram_embed.weight"}
    assert np.array_equal(np.array(net.model.engram_embed.weight), raw)
    assert mx.array_equal(net.model.proj.weight, mx.ones((4, 4)))


class _Stop(Exception):
    pass


def test_the_text_load_holds_a_table_with_no_tensor_of_its_own(
        hy_table_gguf, monkeypatch):
    """``load_model``'s own check that every parameter has a tensor
    leaves out the table it holds in memory, as the install path's does.
    Only the config synthesis and the model build, which read no tensor,
    stand in; the load stops at the tokenizer, after the check."""
    import mlx.nn as nn

    import gmlx.device as device
    import gmlx.load.loader as loader
    import gmlx.stream.table_pread as tpr
    from gmlx.load.discovery import text_tensor_bytes

    path, raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_type = "hy_v4_flash"
            self.model = nn.Module()
            self.model.engram_embed = _hy_table()

    net = Net()

    def stop(*_a, **_k):
        raise _Stop

    monkeypatch.setattr("gmlx.load.config_synth.synthesize_config",
                        lambda *a, **k: {"model_type": "hy_v4_flash"})
    monkeypatch.setattr(loader, "build_model",
                        lambda cfg, **k: (net, dict(cfg)))
    monkeypatch.setattr("gmlx.load.tokenizer.load_tokenizer_from_gguf", stop)
    _allow_hold(monkeypatch, path)
    with pytest.raises(_Stop):
        loader.load_model(path)
    assert tpr.held_table_params(net) == {"model.engram_embed.weight"}
    assert np.array_equal(np.array(net.model.engram_embed.weight), raw)


def test_a_load_no_check_passed_reads_its_table_from_the_file(
        hy_table_gguf, monkeypatch):
    """A load holds its table only after the check before it judged the
    live memory and passed (``table_stream.allow_table_hold``). A command
    that runs no such check, as ``gmlx kld`` or ``train``, reads the table
    from the file as before, and a model set to ``tables: memory`` says
    why."""
    import gmlx.device as device
    import gmlx.stream.table_pread as tpr
    from gmlx.load.discovery import text_tensor_bytes

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    sources = tpr.load_table_sources([path], "hy_v4_flash")
    assert [(n, s.in_ram) for n, s in sources.items()] == [(HY_TABLE, False)]
    lines = tpr.install_lines(sources, [HY_TABLE],
                              {"GMLX_STREAM_PLE": "memory"})
    assert lines[1] == (f"[install] tables: memory reads {HY_TABLE} from "
                        "the file: no check of the live memory ran before "
                        "this load")
    ts.allow_table_hold(path)
    sources = tpr.load_table_sources([path], "hy_v4_flash")
    assert [(n, s.in_ram) for n, s in sources.items()] == [(HY_TABLE, True)]
    # The pricing before the check prices the hold.
    assert list(tpr.ram_tables([path], "hy_v4_flash")) == [HY_TABLE]
    ts.allow_table_hold(path, False)
    assert list(tpr.ram_tables([path], "hy_v4_flash")) == [HY_TABLE]


def test_a_held_table_is_never_predicted_to_map(hy_table_gguf, monkeypatch):
    """The prediction the wired cap is decided on before the first load
    counts a table the load reads from the file or holds as its bytes as
    mapped by neither: under ``stream: experts`` (whose latch is not set
    yet when the cap is decided) the table is read from the file, and in
    a plain load it is held."""
    import gmlx.device as device
    from gmlx.load.discovery import text_tensor_bytes

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(ts, "untracked_tables_supported", lambda: True)
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    for allowed in (False, True):
        monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
        ts.allow_table_hold(path, allowed)
        assert ts._mapped_tables(path) == []
        assert ts._mapped_tables(path, forced=True) == []
        assert not ts.predicts_untracked(path, "experts")
        assert not ts.predicts_untracked(path)


def test_a_table_with_other_rows_than_the_file_is_refused(hy_table_gguf,
                                                          monkeypatch):
    """The install checks the model's table rows against the file's, as
    it checks the row width: a held table indexes its own buffer, and a
    row past the file would read another tensor's bytes."""
    from gmlx.models.deepseek_v41.model import EngramTable

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    for in_ram in (False, True):
        src = oversize_tables([path], "hy_v4_flash")
        src[HY_TABLE].in_ram = in_ram
        with pytest.raises(ValueError, match="model rows 63 != file 64"):
            install_deferred_tables(
                _HyModel(EngramTable(HY_ROWS - 1, HY_DIMS)), src)


def test_a_wire_that_stops_reads_the_held_table_from_the_file(
        hy_table_gguf, monkeypatch):
    """A plain load whose chunked wire stops streams its experts, and the
    table it held drops to the file before the stream installs: the
    memory the wire found short holds no table either. A gather reads
    the same rows as before, and a serve build reprices its entry with
    the table read from the file. The streaming pin, here and on any
    load, leaves a held table's file range unpinned."""
    import gmlx.device as device
    import gmlx.serve.capacity as capacity
    import gmlx.stream.expert_streaming as es
    import gmlx.stream.pin_weights as pw
    import gmlx.stream.table_pread as tpr
    from gmlx.load.discovery import text_tensor_bytes

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(ts, "_GUARDED", {})
    monkeypatch.setattr(ts, "_EXPERTS_FOR_MEMORY", {})
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    _allow_hold(monkeypatch, path)
    table = _hy_table()
    model = _HyModel(table)
    sources = tpr.load_table_sources([path], "hy_v4_flash")
    install_deferred_tables(model, sources)
    ids = mx.array([[3, HY_ROWS - 1, 0]])
    want = table(ids)
    assert HY_TABLE in pw.pin_exclusions(model, path).names

    ts.guard_resident_wire(path)
    monkeypatch.setattr(capacity, "gathered_table_bytes", lambda p: 0)
    monkeypatch.setattr(es, "_wire_plain_resident", lambda *a, **k: False)
    seen = []

    def streams(m, **kw):
        seen.append((kw["fallback"], ts.table_bytes(m), [
            getattr(t, "_kq_table_in_ram", False)
            for _, t in ts.streamable_tables_for(m, include_in_ram=True)]))
        m._kq_streaming = True

    monkeypatch.setattr(es, "install_expert_streaming", streams)
    assert es.install_unflagged_tables(model, path)
    assert seen == [("unwired", 0, [False])]
    # The build priced the table held (no shares); what it reprices with
    # after the load counts the table as read from the file.
    from gmlx.serve.residency_footprint import _streamed_shares

    held = sum(s.nbytes for s in sources.values())
    assert _streamed_shares(model, (0, 0), path)[0] == held > 0
    assert not getattr(table, "_kq_table_in_ram", False)
    assert "weight" not in table
    try:
        assert mx.array_equal(table(ids), want)
    finally:
        table._kq_table_source.close()


def test_tables_memory_says_why_it_reads_a_table_from_the_file(
        hy_table_gguf, monkeypatch):
    import gmlx.stream.table_pread as tpr

    path, _raw = hy_table_gguf
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.setattr(ts, "_FORCED", False)
    sources = oversize_tables([path], "hy_v4_flash")
    name = [HY_TABLE]
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    assert len(tpr.install_lines(sources, name)) == 1
    why = f"[install] tables: memory reads {HY_TABLE} from the file: "
    env = {"GMLX_STREAM_PLE": "memory"}
    assert tpr.install_lines(sources, name, env)[1] == (
        why + "the model does not fit in memory with it")
    monkeypatch.setattr(ts, "_FORCED", True)
    assert tpr.install_lines(sources, name, env)[1] == (
        why + "a stream placement reads the tables from the file")
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", "1000")
    assert tpr.install_lines(sources, name, env)[1] == (
        why + "past 0.0 GB, the largest buffer this Mac holds")
