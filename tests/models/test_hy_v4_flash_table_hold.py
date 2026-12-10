"""Hy4-flash's engram table held in memory, reclaimed while a request
decodes: the serve's generation worker, which loaded the model, drops the
table between two steps, and the decode reads the same rows from the file
from then on. Every step's logits are the bits of a decode that read the
table from the file from the start."""
from __future__ import annotations

import importlib
import queue
import threading
import time
import types

import mlx.core as mx
import numpy as np
import pytest
from test_hy_v4_flash_records import VOCAB, _args, _model

import gmlx.device as device
import gmlx.stream.table_hold as th
import gmlx.stream.table_pread as tpr
import gmlx.stream.table_stream as ts

_GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")

TABLE = "per_layer_token_embd.weight"
PROMPT = [5, 17, 3, 44, 61, 8, 29, 90, 12, 33]
FORCED = [7, 41, 2, 88, 19, 56, 23, 70]
# The step after which the reclaim asks for the table.
ASKED_AT = 3


@pytest.fixture
def table_gguf(tmp_path, monkeypatch):
    """The model's engram table as F8_E4M3 bytes in a GGUF a load that
    fits holds in memory."""
    from helpers import mint_type43_gguf

    from gmlx.load.discovery import text_tensor_bytes

    rows, dims = _args().engram_table_rows, _args().engram_head_dim
    rng = np.random.default_rng(5)
    # Small E4M3 values of either sign: exponent field 0 to 7.
    raw = (rng.integers(0, 64, size=(rows, dims), dtype=np.uint8)
           | (rng.integers(0, 2, size=(rows, dims), dtype=np.uint8) << 7))
    path = str(tmp_path / "hy.gguf")
    mint_type43_gguf(path, [("blk.0.ffn_up.weight", (1024,), "STQ1_0", None),
                            (TABLE, (dims, rows), "F8_E4M3", raw.tobytes())],
                     arch="hy_v4_flash")
    monkeypatch.setenv("GMLX_TABLE_MAX_BUFFER", str(1 << 40))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(ts, "_HOLD_ALLOWED", set())
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text_tensor_bytes(path))
    monkeypatch.setattr(th, "_HOLDERS", {})
    monkeypatch.setattr(th, "_WAIT_S", 20.0)
    ts.allow_table_hold(path)
    return path


def _prefill(m):
    cache = m.make_cache()
    mx.eval(m(mx.array([PROMPT]), cache=cache), [c.state for c in cache])
    return cache


def _logits(m, token, cache):
    out = m(mx.array([[token]]), cache=cache)[0, -1].astype(mx.float32)
    mx.eval(out, [c.state for c in cache])
    return np.array(out)


def _read_from_the_file(path):
    m = _model()
    tpr.install_deferred_tables(m, tpr.oversize_tables([path], "hy_v4_flash"))
    table = m.model.engram_embed
    assert not getattr(table, "_kq_table_in_ram", False)
    cache = _prefill(m)
    try:
        return [_logits(m, t, cache) for t in FORCED]
    finally:
        table._kq_table_source.close()


def _worker(path, steps, drops):
    """A serve generation worker (tests/serve/test_generation_loop.py's
    harness) whose load builds the model and holds its table, as a serve
    load on the worker does (MLX streams are the thread's), and whose
    step decodes one
    forced token of the request. At ``ASKED_AT`` steps it waits for the
    reclaim's ask before it returns, so the drop comes mid-request."""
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

    def load():
        m = state["m"] = _model()
        sources = tpr.load_table_sources([path], "hy_v4_flash")
        assert [s.in_ram for s in sources.values()] == [True]
        tpr.install_deferred_tables(m, sources)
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

    real = tpr.drop_held_tables

    def drop(model):
        drops.append((threading.get_ident(), len(steps)))
        return real(model)

    rg._initialize_model = load
    rg._step = step
    return rg, drop, state


def test_a_busy_hy4_flash_drops_its_table_between_two_steps(
        table_gguf, monkeypatch):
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
    path = table_gguf
    want = _read_from_the_file(path)

    steps, drops = [], []
    rg, drop, state = _worker(path, steps, drops)
    monkeypatch.setattr(tpr, "drop_held_tables", drop)
    thread = threading.Thread(target=rg._run, daemon=True)
    thread.start()
    try:
        assert rg._ready.wait(60) and rg._load_error is None
        table = state["m"].model.engram_embed
        assert getattr(table, "_kq_table_in_ram", False)
        held = int(np.prod(table.weight.shape))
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
        # Any load holds it: it gives way as on main, once the settled
        # memory is short.
        assert th.reclaimable_bytes(early=False) == held
        # From this thread, as a load or a cache asks: it waits for the
        # worker's drop at its next step boundary.
        assert th.reclaim_held_tables(1) == held
        assert drops == [(thread.ident, ASKED_AT)]
        assert th.reclaimable_bytes() == 0
        assert not getattr(table, "_kq_table_in_ram", False)
        assert "weight" not in table
        assert rq.get(timeout=60) is None
    finally:
        rg._stop = True
        rg.requests.put(None)
        thread.join(timeout=30)
    assert len(steps) == len(FORCED) > ASKED_AT
    # Before and after the drop, the bits of the read from the file.
    for i, (got, ref) in enumerate(zip(steps, want)):
        assert np.array_equal(got, ref), i
    table._kq_table_source.close()
    assert VOCAB == want[0].shape[-1]
