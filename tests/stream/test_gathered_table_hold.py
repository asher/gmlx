"""The per-layer table of Qwen4 and Qwen3.8-Flash-Next, held in memory on a
load whose whole fits and that the check before it cleared, and read from
the file once a reclaim drops it: under the wired cap it maps again
outside MLX's tracker and its memory goes, elsewhere it stays MLX-tracked
and streams as a tracked table streams on main. A load no check cleared,
as gmlx kld or train, reads it from the file as on main."""
from __future__ import annotations

import numpy as np
import pytest

import mlx.core as mx
import mlx.nn as nn

import gmlx.device as device
import gmlx.gen.prefill_decay as pd
import gmlx.serve.capacity as capacity
import gmlx.stream.table_hold as th
import gmlx.stream.table_pread as tpr
import gmlx.stream.table_stream as ts
import gmlx.stream.wired_limit as wired_limit
from gmlx.upstream.patching import wrapped_with
from helpers import _real_apple_gpu

gguf = pytest.importorskip("gguf")

TABLE = "per_layer_token_embd.weight"
ROWS, DIMS = 4096, 512

gpu_only = pytest.mark.skipif(not _real_apple_gpu(),
                              reason="the table maps need the Metal backend")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """No latch, no held table, no credit; the wired cap, the clamp on
    mx.set_wired_limit and the MLX memory limit go when the test ends."""
    for name, value in (("_UNTRACKED", {}), ("_FOR_MEMORY", set()),
                        ("_HOLD_ALLOWED", set()), ("_FORCED", False),
                        ("_GUARDED", {}), ("_EXPERTS_FOR_MEMORY", {}),
                        ("_INSTALL_FOLLOWS", set())):
        monkeypatch.setattr(ts, name, value)
    monkeypatch.setattr(th, "_HOLDERS", {})
    for name in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(pd, name, {})
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.delenv("GMLX_STREAM_PLE_COMPOSE", raising=False)
    monkeypatch.setattr(mx, "set_wired_limit", mx.set_wired_limit)
    monkeypatch.setattr(capacity, "_CAP", None)
    monkeypatch.setattr(wired_limit, "_CAP_MEMORY_LIMIT", None)
    limit = mx.get_memory_limit()
    yield
    mx.set_memory_limit(limit)


@pytest.fixture
def q4_gguf(tmp_path, monkeypatch):
    """A qwen4exp GGUF whose iq4_nl table (4096 rows of 512, 1.2 MB) and
    the rest fit the stream budget whole. Returns its path and table
    bytes."""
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


class _Model(nn.Module):
    """A qwen4exp model as its load builds it, with only the table."""

    def __init__(self, arrays):
        from mlx_kquant.nn import KQuantEmbedding

        super().__init__()
        self.model_type = "qwen4_exp"
        self.model = nn.Module()
        emb = KQuantEmbedding(ROWS, DIMS, "iq4_nl")
        emb.weight = arrays[TABLE]
        emb.scales = arrays["per_layer_token_embd.scales"]
        self.model.ple_embed = emb
        object.__setattr__(self, "_kq_weights_key", "q4-table-hold")


def _load(path):
    """The wire load of a serve build, which installs the table stream."""
    from gmlx.load.wire import load_gguf_wire_bytes

    ts.table_install_follows(path)
    return load_gguf_wire_bytes(path, zero_copy=True, shards=[path])[0]


def _settled():
    mx.synchronize()
    return mx.get_active_memory()


IDS = [[0, 7, 2048], [4095, 7, 1]]


def test_only_a_load_the_check_cleared_holds_the_table(q4_gguf, monkeypatch):
    """With no check, the load reads the table from the file as on main:
    it is gathered, streams for sure, is left out of the warm touch and
    the populate, and nothing holds it. The check's latch holds it, and
    the pricing counts it reclaimable either way. ``tables: memory``
    holds it on any load, pinned."""
    from mlx.utils import tree_flatten

    path, table = q4_gguf
    total = capacity.streamed_table_bytes(path) + 64 * 64 * 4
    budget = device.stream_budget_bytes()
    model = _Model(_load(path))
    ids = {id(a) for _, a in tree_flatten(model.parameters())}
    weight = id(model.model.ple_embed.weight)

    def reads_from_the_file(yes):
        assert capacity.gathered_table_bytes(path) == (table if yes else 0)
        assert ts.tables_stream_for_sure(path) == yes
        assert (weight in ts.warm_touch_exclusions(model, total, budget,
                                                   [path])) == yes
        assert bool(ts.streamed_table_ranges([path], budget)) == yes
        assert ts.hold_gathered_tables(model, path) == (0 if yes else table)
        assert capacity.deferred_table_bytes(path) == 0
        assert capacity.reclaimable_table_bytes(path) == table

    reads_from_the_file(True)
    ts.allow_table_hold(path)
    reads_from_the_file(False)
    assert weight in ids
    memory = {"GMLX_STREAM_PLE": "memory"}
    ts.allow_table_hold(path, False)
    assert capacity.gathered_table_bytes(path, env=memory) == 0
    assert capacity.reclaimable_table_bytes(path, env=memory) == 0


@gpu_only
@pytest.mark.skipif(not ts.untracked_tables_supported(),
                    reason="mlx-kquant has no load_gguf(untracked=...)")
def test_a_held_table_drops_to_an_untracked_map_under_the_cap(
        q4_gguf, monkeypatch):
    """A serve process decides the wired cap on its models before any
    check latches a hold, as on main. The held table loads MLX-tracked;
    its drop maps it again outside MLX's tracker and frees the held map,
    pins no wired limit, and gathers the same rows. The hold read the
    header the drop needs, so the drop, which a load waits on, reads
    none. The held map kept the table's pages in the page cache, so its
    read-ahead, a drop's, starts no warm of them. The held map is none of
    MLX's cached buffers: the drop frees it with no clear of the cache,
    whose buffers it leaves for the clears that free them while the GPU
    runs."""
    import mlx_kquant as kq

    import gmlx.load.headerscan as hs
    import gmlx.stream.table_readahead as tra

    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    ref = _Model(kq.load_gguf(path, zero_copy=False)[0])
    ids = mx.array(IDS, dtype=mx.int32)
    want = ref.model.ple_embed(ids)
    mx.eval(want)
    before = _settled()
    arrays = _load(path)
    model = _Model(arrays)
    del arrays
    mx.eval(model.parameters())
    assert _settled() - before >= table
    assert ts.hold_gathered_tables(model, path) == table
    held = _settled()
    stock = mx.set_wired_limit
    reads: list = []
    scan = hs.scan_gguf
    monkeypatch.setattr(hs, "scan_gguf",
                        lambda p, *a, **k: reads.append(p) or scan(p, *a, **k))
    warms: list = []
    attach = tra.attach_table_readahead
    monkeypatch.setattr(
        tra, "attach_table_readahead",
        lambda m, p, **k: warms.append((k.get("warm"), k.get("for_drop")))
        or attach(m, p, **k))
    cached = mx.get_cache_memory()
    clears: list = []
    clear = mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache",
                        lambda: clears.append(1) or clear())
    assert tpr.drop_held_tables(model) == table
    assert clears == []
    assert reads == []
    assert warms == [(False, True)]
    emb = model.model.ple_embed
    assert emb._kq_table_untracked and emb._kq_table_streamed
    assert held - _settled() >= table
    assert mx.get_cache_memory() < cached + table
    assert mx.set_wired_limit is stock
    assert not wrapped_with(mx.set_wired_limit, "_kq_no_sweep")
    assert pd.streamed_tracked_bytes() == 0
    assert bool(mx.all(emb(ids) == want))
    # A second drop finds nothing held.
    assert ts.drop_gathered_tables(model) == 0


class _RowHash:
    """A host row hash: each token reads its own row."""

    context_len = 0
    eos_token_id = 0

    def __call__(self, ids):
        return np.asarray(ids, dtype=np.int64)[..., None]


class _HashedModel(_Model):
    """A qwen4exp model whose table is read ahead once it streams."""

    def table_row_hashes(self):
        return {"model.ple_embed": _RowHash()}


@gpu_only
@pytest.mark.skipif(not ts.untracked_tables_supported(),
                    reason="mlx-kquant has no load_gguf(untracked=...)")
def test_a_drop_a_load_asks_for_is_made_off_the_worker(q4_gguf, monkeypatch):
    """A reclaim from another thread, as a load beside the model asks,
    maps the table again and makes its read-ahead on a thread of its own
    while the worker steps on with the held map. At its next boundary the
    worker only swaps them in: it maps nothing and starts no thread, so a
    request on it waits for no lock or thread start the load holds up,
    and the rows it gathers are the same."""
    import threading

    import mlx_kquant as kq

    import gmlx.stream.table_readahead as tra

    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    ref = _Model(kq.load_gguf(path, zero_copy=False)[0])
    ids = mx.array(IDS, dtype=mx.int32)
    want = ref.model.ple_embed(ids)
    mx.eval(want)
    model = _HashedModel(_load(path))
    mx.eval(model.parameters())
    assert ts.hold_gathered_tables(model, path) == table
    maps: list = []
    mapped = ts._map_untracked
    monkeypatch.setattr(ts, "_map_untracked", lambda held, old: (
        maps.append(threading.get_ident()) or mapped(held, old)))
    starts: list = []
    start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, "start", lambda self: (
        starts.append(threading.get_ident()) or start(self)))
    ready, go, done = threading.Event(), threading.Event(), threading.Event()
    box: dict = {}

    def worker():
        box["me"] = threading.get_ident()
        th.hold(model, table)
        th.at_step_boundary()
        ready.set()
        go.wait(10)
        th.at_step_boundary()
        done.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        assert ready.wait(5)
        assert th.reclaim_held_tables(table, wait=False) == 0
        (h,) = th._HOLDERS.values()
        assert h.prep[0].wait(10)
        go.set()
        assert done.wait(10)
        assert maps and box["me"] not in maps
        assert box["me"] not in starts
        emb = model.model.ple_embed
        assert emb._kq_table_untracked and emb._kq_table_streamed
        assert tra.readahead_of(model).for_drop
        assert th.dropping() == 0 and h.done.is_set() and h.freed
        assert bool(mx.all(emb(ids) == want))
    finally:
        go.set()
        t.join(5)


@gpu_only
@pytest.mark.skipif(not ts.untracked_tables_supported(),
                    reason="mlx-kquant cannot map a tensor untracked")
@pytest.mark.parametrize("readahead", ["0", "1"])
def test_a_worker_that_waits_on_the_drops_maps_gathers_on_its_own_thread(
        q4_gguf, monkeypatch, readahead):
    """The worker reaches its boundary while the reclaim's thread still
    maps the table, as in serve, where a step ends long before the map
    is made, and waits for it there. Then each request on that worker
    gathers the same rows, with the read-ahead on or off: the map it gets
    holds no work of the other thread's stream."""
    import threading

    import mlx_kquant as kq

    monkeypatch.setenv("GMLX_TABLE_READAHEAD", readahead)
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    ref = _Model(kq.load_gguf(path, zero_copy=False)[0])
    ids = mx.array(IDS, dtype=mx.int32)
    want = ref.model.ple_embed(ids)
    mx.eval(want)
    model = _HashedModel(_load(path))
    mx.eval(model.parameters())
    assert ts.hold_gathered_tables(model, path) == table
    in_drop = threading.Event()
    mapped = ts._map_untracked

    def late_map(held, old):
        # The worker is in the drop, waiting on this map.
        assert in_drop.wait(10)
        return mapped(held, old)

    monkeypatch.setattr(ts, "_map_untracked", late_map)
    drop = th._drop

    def entered(h):
        # The drop's wait for the map tells the map's thread it began.
        made, wait = h.prep[0], h.prep[0].wait

        def waiting(timeout=None):
            waited.append(made.is_set())
            in_drop.set()
            return wait(timeout)

        made.wait = waiting
        return drop(h)

    monkeypatch.setattr(th, "_drop", entered)
    ready, go, done = threading.Event(), threading.Event(), threading.Event()
    box: dict = {"rows": [], "errors": []}
    waited: list = []

    def worker():
        th.hold(model, table)
        th.at_step_boundary()
        ready.set()
        go.wait(10)
        th.at_step_boundary()
        for _ in range(3):
            try:
                got = model.model.ple_embed(ids)
                mx.eval(got)
                box["rows"].append(bool(mx.all(got == want)))
            except Exception as exc:
                box["errors"].append(repr(exc))
        done.set()

    h_box: list = []
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        assert ready.wait(5)
        assert th.reclaim_held_tables(table, wait=False) == 0
        h_box.extend(th._HOLDERS.values())
        go.set()
        assert done.wait(20)
        assert box["errors"] == []
        assert box["rows"] == [True, True, True]
        # The worker began its wait before the map was made.
        assert waited == [False]
        emb = model.model.ple_embed
        assert emb._kq_table_untracked and emb._kq_table_streamed
        assert h_box[0].done.is_set() and h_box[0].freed
    finally:
        in_drop.set()
        go.set()
        t.join(5)


@gpu_only
@pytest.mark.skipif(not ts.untracked_tables_supported(),
                    reason="mlx-kquant cannot map a tensor untracked")
def test_a_drop_that_raises_after_its_swap_counts_its_memory_freed(
        q4_gguf, monkeypatch, caplog):
    """The table's map is swapped in and the held memory freed, then the
    install of its stream raises: the drop counts what left memory, so
    the table is no weight of the model, and its rows gather the same."""
    import mlx_kquant as kq

    monkeypatch.setattr(th, "_FAILED", {})
    monkeypatch.setattr(th, "_ON_FAILED", [])
    path, table = q4_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    ref = _Model(kq.load_gguf(path, zero_copy=False)[0])
    ids = mx.array(IDS, dtype=mx.int32)
    want = ref.model.ple_embed(ids)
    mx.eval(want)
    model = _Model(_load(path))
    mx.eval(model.parameters())
    assert ts.hold_gathered_tables(model, path) == table

    def install(host):
        raise RuntimeError("injected: the table stream does not install")

    monkeypatch.setattr(ts, "install_table_streaming", install)
    th.hold(model, table, early=True)
    th.at_step_boundary()
    # On the holder's own worker the drop runs inline.
    assert th.reclaim_held_tables(table) == table
    assert th.failed_bytes(model) == 0 and th._HOLDERS == {}
    assert "raised after its memory went" in caplog.text
    emb = model.model.ple_embed
    assert emb._kq_table_untracked
    assert bool(mx.all(emb(ids) == want))


@gpu_only
def test_a_held_table_outside_the_cap_streams_tracked_as_on_main(
        q4_gguf, monkeypatch):
    """A process not under the wired cap keeps the held map, MLX-tracked:
    the drop streams it as main streams a tracked table, the wired limit
    pinned and its bytes credited as reclaimable, and the rows are the
    same."""
    path, table = q4_gguf
    ts.allow_table_hold(path)
    model = _Model(_load(path))
    ids = mx.array(IDS, dtype=mx.int32)
    want = model.model.ple_embed(ids)
    mx.eval(want)
    assert ts.hold_gathered_tables(model, path) == table
    assert ts.drop_gathered_tables(model) == table
    emb = model.model.ple_embed
    assert emb._kq_table_streamed
    assert not getattr(emb, "_kq_table_untracked", False)
    assert wrapped_with(mx.set_wired_limit, "_kq_no_sweep")
    assert pd.streamed_tracked_bytes() == table
    assert bool(mx.all(emb(ids) == want))


@gpu_only
def test_a_tracked_drop_leaves_the_build_credit_of_another_model(
        q4_gguf, monkeypatch):
    """The drop runs while another model builds, its ownership window
    open: the held table's credit is the held model's own, and the other
    build's credit stays whole and open."""
    for name in ("_UNTRACKED_OWNERS", "_UNTRACKED_WEIGHTS"):
        monkeypatch.setattr(pd, name, {})
    monkeypatch.setattr(pd, "_WEIGHTS_OWNER", None)
    path, table = q4_gguf
    ts.allow_table_hold(path)
    model = _Model(_load(path))
    assert ts.hold_gathered_tables(model, path) == table
    other = object()
    pd.note_build_credit(other, 8 * table)
    pd.set_untracked_weights_owner(other)
    before = pd._BUILD_CREDIT[other]
    assert ts.drop_gathered_tables(model) == table
    assert pd._BUILD_CREDIT.get(other) == before
    assert not any(other in owners
                   for owners in pd._UNTRACKED_OWNERS.values())
    assert pd.streamed_tracked_bytes() == table


def _unflagged(model, path, monkeypatch, wire):
    """``install_unflagged_tables`` with a chunked wire that passes or
    stops (``wire``); returns the install the stop falls to."""
    import gmlx.stream.expert_streaming as es

    ts.guard_resident_wire(path)
    monkeypatch.setattr(es, "_wire_plain_resident", lambda *a, **k: wire)
    seen = []

    def streams(m, **kw):
        seen.append((kw["force_stream"], bool(kw["fallback"]),
                     ts.table_streaming_active(m)))
        m._kq_streaming = False

    monkeypatch.setattr(es, "install_expert_streaming", streams)
    return es.install_unflagged_tables(model, path), seen


@gpu_only
def test_the_install_holds_the_table_its_wire_holds(q4_gguf, monkeypatch):
    """The wire passes: the table stays in memory, registered as
    reclaimable, and no stream installs."""
    path, table = q4_gguf
    ts.allow_table_hold(path)
    model = _Model(_load(path))
    installed, seen = _unflagged(model, path, monkeypatch, True)
    assert not installed and seen == []
    assert not ts.table_streaming_active(model)
    th.at_step_boundary()
    assert th.reclaimable_bytes() == table
    th.released(model)


@gpu_only
def test_a_wire_that_stops_reads_the_held_table_from_the_file(
        q4_gguf, monkeypatch):
    """The wire stops: the table is read from the file and the install
    that follows judges the experts as a load that read it from the file
    from the start, with no fallback forced on them, as on main."""
    path, table = q4_gguf
    ts.allow_table_hold(path)
    model = _Model(_load(path))
    ids = mx.array(IDS, dtype=mx.int32)
    want = model.model.ple_embed(ids)
    mx.eval(want)
    installed, seen = _unflagged(model, path, monkeypatch, False)
    assert installed and seen == [(False, False, True)]
    assert th.reclaimable_bytes() == 0 and not th._HOLDERS
    assert bool(mx.all(model.model.ple_embed(ids) == want))
