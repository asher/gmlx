"""Qwen4's per-layer table held in memory, reclaimed while a request
decodes: the serve's generation worker, which loaded the model, drops the
table between two steps, and the decode reads the same rows from the file
from then on. Every step's logits are the bits of a decode that read the
table from the file from the start, in a process under the wired cap
(the table maps again outside MLX's tracker, its rows read ahead) and in
one that is not (the held map streams MLX-tracked, as on main)."""
from __future__ import annotations

import importlib
import os
import queue
import subprocess
import sys
import threading
import time
import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from helpers import _real_apple_gpu
from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta

import gmlx.device as device
import gmlx.gen.prefill_decay as pd
import gmlx.load.headerscan as hs
import gmlx.serve.capacity as capacity
import gmlx.stream.table_hold as th
import gmlx.stream.table_pread as tpr
import gmlx.stream.table_stream as ts
import gmlx.stream.wired_limit as wired_limit
from gmlx.load.config_synth import synthesize_config

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the hc kernels and table maps are Metal only")

_GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")

TABLE = "per_layer_token_embd.weight"
ROWS, DIMS = 800, 32
PROMPT = [5, 17, 3, 24, 11, 8, 29, 30, 12, 23]
FORCED = [7, 21, 4, 28, 19, 16, 23, 10]
# The step after which the reclaim asks for the table.
ASKED_AT = 3


@pytest.fixture
def table_gguf(tmp_path, monkeypatch):
    """The model's per-layer table as iq4_nl bytes in a GGUF whose whole
    fits the stream budget, with the hold the check before the load
    latched."""
    from gmlx.load.discovery import text_tensor_bytes
    from gmlx.load.wire import load_gguf_wire_bytes

    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(5)
    wire = np.zeros((ROWS, 18), dtype=np.uint8)
    wire[:, 1] = 0x30             # fp16 0.125 scale, little-endian
    wire[:, 2:] = rng.integers(0, 256, (ROWS, 16), dtype=np.uint8)
    path = str(tmp_path / "Qwen4-IQ4_NL.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor(TABLE, wire, raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    w.add_tensor("token_embd.weight", np.zeros((64, 64), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    for name, value in (("_UNTRACKED", {}), ("_FOR_MEMORY", set()),
                        ("_HOLD_ALLOWED", set()), ("_FORCED", False),
                        ("_GUARDED", {}), ("_EXPERTS_FOR_MEMORY", {}),
                        ("_INSTALL_FOLLOWS", set())):
        monkeypatch.setattr(ts, name, value)
    for name in ("_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(pd, name, {})
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    monkeypatch.setattr(th, "_HOLDERS", {})
    monkeypatch.setattr(th, "_REPLAYS", {})
    monkeypatch.setattr(th, "_WAIT_S", 20.0)
    # Row reads another test failed on purpose are not this test's.
    monkeypatch.setattr(ts, "_FILE_ROWS_MAX", None)
    monkeypatch.setattr(mx, "set_wired_limit", mx.set_wired_limit)
    monkeypatch.setattr(capacity, "_CAP", None)
    monkeypatch.setattr(wired_limit, "_CAP_MEMORY_LIMIT", None)
    limit = mx.get_memory_limit()
    ts.table_install_follows(path)

    def load():
        return load_gguf_wire_bytes(path, zero_copy=True, shards=[path])[0]

    yield path, load
    mx.set_memory_limit(limit)


def _model(arrays):
    """Tiny qwen4exp, its per-layer table the load's iq4_nl map."""
    from mlx_kquant.nn import KQuantEmbedding

    from gmlx.models.qwen4_exp.model import Model, ModelArgs, ensure_registered

    ensure_registered()
    meta = _qwen4exp_meta(True, True)
    meta["qwen4exp.embedding_length_per_layer_input"] = DIMS
    shapes = dict(_QWEN4EXP_SHAPES)
    shapes[TABLE] = [DIMS, ROWS]
    m = Model(ModelArgs.from_dict(synthesize_config(meta, shapes)))
    mx.random.seed(0)
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    m.set_dtype(mx.bfloat16)
    for layer in m.layers:
        for hc in (layer.hc_attn, layer.hc_ffn):
            hc.inject.weight = hc.inject.weight.astype(mx.float32)
    emb = KQuantEmbedding(ROWS, DIMS, "iq4_nl")
    emb.weight = arrays[TABLE]
    emb.scales = arrays["per_layer_token_embd.scales"]
    m.model.ple_embed = emb
    m.eval()
    mx.eval(m.parameters())
    object.__setattr__(m, "_kq_weights_key", "q4-table-hold")
    return m


def _prefill(m):
    cache = m.make_cache()
    mx.eval(m(mx.array([PROMPT]), cache=cache), [c.state for c in cache])
    return cache


def _logits(m, token, cache):
    out = m(mx.array([[token]]), cache=cache)[0, -1].astype(mx.float32)
    mx.eval(out, [c.state for c in cache])
    return np.array(out)


def _read_from_the_file(path, load):
    """The decode of a load no check cleared: the table read from the
    file from the start, as on main."""
    from gmlx.stream.table_readahead import attach_table_readahead

    assert not ts.table_hold_allowed(path)
    m = _model(load())
    ts.mark_untracked_tables(m, [path])
    ts.install_table_streaming(m)
    attach_table_readahead(m, path, warm=True)
    assert ts.table_streaming_active(m)
    cache = _prefill(m)
    return [_logits(m, t, cache) for t in FORCED]


def _worker(path, load, steps):
    """A serve generation worker (tests/serve/test_generation_loop.py's
    harness) whose load builds the model and holds its table through the
    install a serve load runs, on the worker (MLX streams are the
    thread's), and whose step decodes one forced token of the request.
    At ``ASKED_AT`` steps it waits for the reclaim's ask before it
    returns, so the drop comes mid-request."""
    from gmlx.stream.expert_streaming import install_unflagged_tables

    rg = object.__new__(_GEN.ResponseGenerator)
    rg._stop = False
    rg.requests = queue.Queue()
    rg._cancel_lock = threading.Lock()
    rg._cancelled = set()
    rg._ready = threading.Event()
    rg._load_error = None
    rg.model = types.SimpleNamespace(language_model=None)
    rg.processor = rg.tokenizer = rg.config = None
    rg.stop_tokens = rg.apc_manager = rg.draft_model = rg.draft_kind = None
    rg.kv_bits = rg.kv_group_size = rg.kv_quant_scheme = None
    rg.quantized_kv_start = rg.top_logprobs_k = None
    rg._make_sampler = lambda args: None
    rg._make_logits_processors = lambda args, ids: []
    rg._effective_prefill_step_size = lambda: 2048
    rg._gpu_embed = lambda raw, images, apc_semantic_hash=None, \
        row_settings=None: (mx.array([PROMPT]), {})
    state = {}

    def init():
        ts.allow_table_hold(path)
        m = state["m"] = _model(load())
        assert not install_unflagged_tables(m, path)
        state["cache"] = _prefill(m)

    def step(batch_gen, active):
        steps.append(_logits(state["m"], FORCED[len(steps)], state["cache"]))
        if len(steps) == ASKED_AT:
            # Busy: the request has steps to go when the reclaim asks.
            until = time.monotonic() + 20
            while (not any(h.asked for h in th._HOLDERS.values())
                   and time.monotonic() < until):
                time.sleep(0.005)
        if len(steps) == len(FORCED):
            for uid in list(active):
                active.pop(uid)["rqueue"].put(None)

    rg._initialize_model = init
    rg._step = step
    return rg, state


@pytest.mark.parametrize("capped", [False, True])
def test_a_busy_qwen4_drops_its_table_between_two_steps(
        table_gguf, monkeypatch, capped):
    class _Batch:
        has_work = False

        def __init__(self, *a, **kw):
            pass

        def insert(self, prompts, **kw):
            return [1]

        def close(self):
            pass

    monkeypatch.setattr(_GEN, "BatchGenerator", _Batch)
    monkeypatch.setattr(_GEN, "is_diffusion_model", lambda m: False)
    monkeypatch.setattr(_GEN, "_ServerTokenStreamer", lambda *a: None)
    monkeypatch.setattr(_GEN, "make_streaming_detokenizer", lambda p: None)
    path, load = table_gguf
    # The drop's first row read sets mlx-kquant's row cache bound for the
    # process: here it sets a copy, and the process keeps its own.
    monkeypatch.setattr(ts, "_KQ_ENV", dict(os.environ))
    monkeypatch.setattr(ts, "_ROWS_CACHE_SET", ts._ROWS_CACHE_SET)
    if capped:
        if not ts.untracked_tables_supported():
            pytest.skip("mlx-kquant has no load_gguf(untracked=...)")
        # A serve process decides the cap on its models before any check.
        assert capacity.decide_cap([(path, None)])
    want = _read_from_the_file(path, load)

    steps, drops, reads = [], [], []
    rg, state = _worker(path, load, steps)
    real = tpr.drop_held_tables
    scan = hs.scan_gguf

    def drop(model, **made):
        drops.append((threading.get_ident(), len(steps)))
        # The hold read the headers the drop needs, the read-ahead's too.
        monkeypatch.setattr(hs, "scan_gguf",
                            lambda p, *a, **k: reads.append(p)
                            or scan(p, *a, **k))
        try:
            return real(model, **made)
        finally:
            monkeypatch.setattr(hs, "scan_gguf", scan)

    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    thread = threading.Thread(target=rg._run, daemon=True)
    thread.start()
    try:
        assert rg._ready.wait(60) and rg._load_error is None
        table = state["m"].model.ple_embed
        assert not ts.table_streaming_active(state["m"])
        held = int(table.weight.nbytes)
        rq: queue.Queue = queue.Queue()
        rg.requests.put(_GEN.QueuedGenerationRequest(
            rqueue=rq, raw_inputs={"input_ids": None}, prompt_tokens=1,
            args=_GEN.GenerationArguments(max_tokens=len(FORCED))))
        assert isinstance(rq.get(timeout=60), _GEN.GenerationContext)
        # The worker has stepped: its table is room a reclaim drops.
        until = time.monotonic() + 20
        while len(steps) < ASKED_AT and time.monotonic() < until:
            time.sleep(0.005)
        assert th.reclaimable_bytes() == held
        # A load that cannot hold it reads it from the file: it gives way
        # before any other table, and before the memory settles.
        assert th.reclaimable_bytes(early=True) == held
        # From this thread, as a load or a cache asks: it waits for the
        # worker's drop at its next step boundary.
        assert th.reclaim_held_tables(1) == held
        assert drops == [(thread.ident, ASKED_AT)] and reads == []
        assert th.reclaimable_bytes() == 0
        assert ts.table_streaming_active(state["m"])
        assert bool(getattr(table, "_kq_table_untracked", False)) == capped
        assert (getattr(state["m"], "_kq_table_readahead", None)
                is not None) == capped
        assert rq.get(timeout=60) is None
    finally:
        rg._stop = True
        rg.requests.put(None)
        thread.join(timeout=30)
    assert len(steps) == len(FORCED) > ASKED_AT
    # Before and after the drop, the bits of the read from the file.
    for i, (got, ref) in enumerate(zip(steps, want)):
        assert np.array_equal(got, ref), i


# Set in the process the row cache test runs itself in.
_CHILD = "GMLX_TEST_ROW_CACHE_CHILD"


def test_after_the_drop_the_row_cache_holds_the_rows_the_held_table_read(
        request, monkeypatch):
    """A request decodes with the table held, as the serve worker records
    it; a reclaim drops the table, and the idle worker reads the rows that
    request read into mlx-kquant's row cache. The same request decoded
    again reads every one of its rows there, as on a load that read the
    table from the file from the start and served the request first.
    mlx-kquant reads its cache bound once a process, at its first row
    read, so the test runs in a process of its own with the cache on."""
    if os.environ.get(_CHILD):
        _row_cache_holds_the_rows(request.getfixturevalue("table_gguf"),
                                  monkeypatch)
        return
    env = {**os.environ, _CHILD: "1", "KQ_FILE_ROWS_CACHE_BYTES": str(1 << 20)}
    env.pop("KQ_FILE_ROWS_CACHE", None)
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"{__file__}::{request.node.name}"],
        env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
    assert "1 passed" in run.stdout, run.stdout[-4000:]


def _row_cache_holds_the_rows(table_gguf, monkeypatch):
    import mlx_kquant as kq

    from gmlx.stream.expert_streaming import install_unflagged_tables

    if not ts.untracked_tables_supported():
        pytest.skip("mlx-kquant has no load_gguf(untracked=...)")
    path, load = table_gguf
    assert capacity.decide_cap([(path, None)])
    ts.allow_table_hold(path)
    m = _model(load())
    assert not install_unflagged_tables(m, path)
    assert not ts.table_streaming_active(m)
    # The worker's first boundary, then a request.
    th.at_step_boundary()
    rec = th.row_record(PROMPT)
    cache = _prefill(m)
    for t in FORCED:
        _logits(m, t, cache)
        rec.append(t)
    # The last token a request generates, which no step reads.
    rec.append(FORCED[0])
    th.row_record_done(rec)
    held = th.reclaimable_bytes()
    assert held and th.reclaim_held_tables(1) == held
    assert ts.table_streaming_active(m)

    reads: list = []
    real = kq.file_rows

    def spy(ids, *a, **k):
        reads.append(np.array(ids).reshape(-1))
        return real(ids, *a, **k)

    monkeypatch.setattr(kq, "file_rows", spy)
    before = kq.file_rows_cache_stats()
    th.at_step_boundary(idle=True)
    assert th._REPLAYS == {}
    # The replay read its rows from the file into the cache.
    assert kq.file_rows_cache_stats()[1] > before[1]
    replayed = set(np.concatenate(reads).tolist())
    cache = _prefill(m)
    reads.clear()
    read = kq.file_rows_cache_stats()
    for t in FORCED:
        _logits(m, t, cache)
    decoded = set(np.concatenate(reads).tolist())
    assert decoded and decoded <= replayed
    # No row of the decode missed the cache.
    assert kq.file_rows_cache_stats()[1] == read[1]
