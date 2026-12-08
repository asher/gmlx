"""A checkpoint store between prefill chunks, beside a table the worker
holds.

Each chunk's forward reads the held table. The prefill loops evaluate the
chunk, or submit it for evaluation, before the prompt cache stores its
checkpoint, so the store's room making runs between the worker's passes:
short into the worker's own table, it drops the table inline and evicts
only what is still short, as with the table read from its file.
"""

import threading
from types import SimpleNamespace

import mlx.core as mx
import pytest

import gmlx.cache.snapshot as snapshot
import gmlx.spec.mtp_prefill as mtp_prefill
import gmlx.stream.table_hold as th
import gmlx.stream.table_pread as tpr
from gmlx._vendor.mlx_vlm.generate import ar
from helpers import blocked_waits
from prefill_loop import Model, install, run

GB = 1024**3
ROT = ("rot:2048:0", "kv")
# The forward widths of a plain prefill and its MTP and folding twins.
LOOPS = {"plain": (False, False), "fold": (True, False), "mtp": (False, True)}
# A prompt of N tokens past a restored prefix of R, its next turn at P.
N, R, P = 15565, 7299, 15551


class _Reading(Model):
    """The stub model, whose forward reads a held table."""

    def __init__(self, log, folds):
        super().__init__(ROT, folds=folds)
        self.log = log

    def __call__(self, *a, **kw):
        th.reading()
        self.log.append("read")
        return super().__call__(*a, **kw)


class _Generating(_Reading):
    """The stub model with the logits a first token and a decode step
    sample, and the drafter's hidden, its forward's last layer."""

    def __call__(self, *a, **kw):
        out = super().__call__(*a, **kw)
        self.hidden = mx.zeros((1, 1, 4)) + 1
        out.logits = mx.zeros((1, 1, 8))
        out.hidden_states = [self.hidden]
        out.shared_kv_states = None
        return out


def _logged(monkeypatch, log):
    """Log each evaluation and each mark of a pass submitted."""
    for name in ("eval", "async_eval"):
        real = getattr(mx, name)
        monkeypatch.setattr(
            mx, name, lambda *a, _r=real, **k: (log.append("eval"),
                                                _r(*a, **k))[1])
    for mod, name in ((ar, "_pass_submitted"),
                      (mtp_prefill, "pass_submitted")):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda _r=real: (log.append("mark"),
                                                        _r())[1])


def _in_order(log):
    """Whether each mark follows an evaluation since the last read, and
    each store a mark since it."""
    since: set = set()
    for e in log:
        if e == "read":
            since = set()
        elif e in ("eval", "mark"):
            if e == "mark" and "eval" not in since:
                return False
            since.add(e)
        elif e == "store" and "mark" not in since:
            return False
    return True


@pytest.fixture
def held(monkeypatch):
    """The serve prefill chain on the stub loops, its checkpoint store
    recording whether it runs between passes and making ``room["need"]``
    bytes of room in a prompt cache beside the held tables, whose memory
    free is ``free["b"]``."""
    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_manager import GmlxAPCManager

    monkeypatch.setattr(th, "_HOLDERS", {})
    monkeypatch.setattr(th, "_REPLAYS", {})
    monkeypatch.setattr(th, "_FAILED", {})
    monkeypatch.setattr(th, "_ON_FAILED", [])
    monkeypatch.setattr(th, "_WAIT_S", 3.0)
    monkeypatch.setattr(th, "_PASSES", threading.local())
    monkeypatch.setattr(th, "_BLOCKED", {})
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "1000")
    install(monkeypatch, {"p": P, "sys": None}, [])
    log: list = []
    _logged(monkeypatch, log)
    free = {"b": 10 * GB}
    room = {"need": None}
    at, seen, made = [], [], []
    mgr = GmlxAPCManager(num_blocks=8, block_size=16)
    mgr.memory_reserve_bytes = 0
    monkeypatch.setattr(mgr, "_memory_headroom", lambda: int(free["b"] + (
        th.reclaimable_bytes()
        if getattr(mgr, "_gmlx_tables_room", True) else 0)))
    monkeypatch.setattr(apc.APCManager, "_make_room",
                        lambda self, n, retain_bytes=0: seen.append(
                            (n, self._memory_headroom(), free["b"])) or True)

    def store(manager, ids, cache, **kw):
        log.append("store")
        at.append(th.between_passes())
        if room["need"] is not None:
            with mgr.lock:
                made.append(mgr._make_room(room["need"]))
        return True

    monkeypatch.setattr(snapshot, "ckpt_store", store)
    monkeypatch.setattr(snapshot, "retirement_store",
                        lambda manager, mode, seq, cache, **kw: store(
                            manager, seq, cache))
    drops: list = []
    sizes: dict = {}

    def drop(m, prepared=None):
        free["b"] += sizes[id(m)]
        drops.append(threading.get_ident())
        th.released(m)
        return sizes[id(m)]

    monkeypatch.setattr(tpr, "drop_held_tables", drop)

    def prefill(loop, cls=None):
        folds, mtp = LOOPS[loop]
        return run(monkeypatch, (cls or _Reading)(log, folds), N, R,
                   mtp=mtp)["batch"]

    def hold(nbytes):
        model = type("Model", (), {})()
        sizes[id(model)] = nbytes
        th.hold(model, nbytes)
        th.at_step_boundary()
        return model

    return SimpleNamespace(prefill=prefill, hold=hold, log=log, at=at,
                           seen=seen, made=made, drops=drops, free=free,
                           room=room)


@pytest.mark.parametrize("loop", sorted(LOOPS))
def test_each_store_between_chunks_runs_after_its_chunk_s_evaluation(
        held, loop):
    # The chunk's forward reads the held table, the loop evaluates the
    # chunk or submits it, and only then does the checkpoint store run:
    # between the worker's passes.
    held.prefill(loop)
    assert len(held.at) >= 2 and all(held.at), (held.at, held.log)
    assert _in_order(held.log), held.log


@pytest.mark.parametrize("loop", sorted(LOOPS))
def test_a_holder_between_chunks_drops_its_own_table_at_the_store(
        held, loop):
    # Hy4-flash's worker (this thread) holds its 63 GB table beside 10 GB
    # free and prefills a prompt whose every chunk reads it. The first
    # checkpoint store's prompt cache, 10 GB short with no table as room,
    # drops the table inline, as on main, and its stock make_room reads
    # 73 GB free: it evicts nothing for 20 GB, nor does any later store.
    model = held.hold(63 * GB)
    held.room["need"] = 20 * GB
    try:
        held.prefill(loop)
        assert held.drops == [threading.get_ident()]
        assert held.made and all(held.made)
        assert held.seen == [(20 * GB, 73 * GB, 73 * GB)] * len(held.at)
    finally:
        th.released(model)


def test_a_store_on_a_chunk_not_yet_evaluated_keeps_the_table(
        held, monkeypatch):
    # A loop that stores a checkpoint of a chunk it has not evaluated
    # marks no pass submitted: the chunk may still read the table. Its
    # store's prompt cache neither drops the table nor waits for its
    # worker, which is this thread: it evicts what is short of the 10 GB
    # free.
    monkeypatch.setattr(ar, "_pass_submitted", lambda: None)
    model = held.hold(63 * GB)
    held.room["need"] = 20 * GB
    waited = blocked_waits(th._HOLDERS[id(model)].done)
    try:
        held.prefill("plain")
        assert waited == []
        assert held.drops == [] and held.at and not any(held.at)
        assert held.seen == [(20 * GB, 10 * GB, 10 * GB)] * len(held.at)
    finally:
        th.released(model)


def test_the_generate_step_chunk_loop_stores_after_the_chunk_s_evaluation(
        held):
    # The single prompt loop (stream_generate) evaluates each chunk's cache
    # before its checkpoint callback: the callback runs between passes.
    from gmlx.upstream.patching import root

    log = held.log
    caches = [SimpleNamespace(state=mx.array(0.0), offset=0)]

    def lm(inputs=None, inputs_embeds=None, cache=None, **kw):
        th.reading()
        log.append("read")
        n = (inputs if inputs_embeds is None else inputs_embeds).shape[1]
        return SimpleNamespace(logits=mx.zeros((1, n, 4)),
                               cross_attention_states=None,
                               encoder_outputs=None)

    def embed(ids, pixel_values, mask=None, **kw):
        return SimpleNamespace(
            inputs_embeds=mx.zeros((1, ids.shape[1], 2)),
            to_dict=lambda: {})

    def stored(n, cache):
        log.append("store")
        held.at.append(th.between_passes())

    model = SimpleNamespace(language_model=lm, get_input_embeddings=embed)
    gen = root(ar.generate_step)(
        mx.array([list(range(13))]), model, None, None, max_tokens=1,
        sampler=lambda x: mx.argmax(x, axis=-1), prompt_cache=caches,
        prefill_step_size=4, prompt_cache_checkpoint=stored,
        prompt_cache_checkpoint_lengths=[4, 8])
    next(gen)
    gen.close()
    assert held.at == [True, True], log
    assert _in_order(log), log


def _greedy(x):
    return mx.argmax(x, axis=-1)


def _retiring(monkeypatch, batch):
    """The stash the plain checkpoint arm leaves on the batch's first
    cache: generate() stores the whole prompt from it, and the decode's
    filter the retiring row."""
    import gmlx.cache.retire_key as rk

    monkeypatch.setattr(snapshot, "ckpt_replay_stands_in",
                        lambda *a, **k: False)
    monkeypatch.setattr(snapshot, "ckpt_full_store_redundant",
                        lambda m: False)
    monkeypatch.setattr(snapshot, "ckpt_supported", lambda *a, **k: True)
    monkeypatch.setattr(snapshot, "decode_ckpt_tick", lambda *a, **k: None)
    monkeypatch.setattr(rk, "next_turn_lcp", lambda *a, **k: None)
    batch.prompt_cache[0]._kq_apc_retire = {
        "full_ids": list(range(N)), "extra_hash": 0, "mode": "ckpt",
        "apc_meta": batch._apc_meta[0], "render_ctx": None,
        "manager": batch._apc_manager, "gen": []}


@pytest.mark.parametrize("loop", ["plain", "fold"])
def test_a_holder_drops_its_own_table_at_the_whole_prompt_store(
        held, monkeypatch, loop):
    # generate() forwards the prompt's last column, which reads the held
    # table, and evaluates it with the first token before the whole-prompt
    # store a continuation restores from. Hy4-flash's worker (this thread)
    # holds its 63 GB table beside 10 GB free: the store, 10 GB short with
    # no table as room, drops the table inline, as on main, and its stock
    # make_room reads 73 GB free.
    batch = held.prefill(loop, _Generating)
    _retiring(monkeypatch, batch)
    model = held.hold(63 * GB)
    held.room["need"] = 20 * GB
    stores = len(held.at)
    try:
        batch.generate(_greedy, lambda tok: False)
        assert held.at[stores:] == [True], held.log
        assert held.drops == [threading.get_ident()]
        assert held.seen == [(20 * GB, 73 * GB, 73 * GB)]
    finally:
        th.released(model)


def test_a_holder_drops_its_own_table_at_a_row_s_retirement_store(
        held, monkeypatch):
    # A row decodes a step, whose forward reads the held table, and ends
    # on the next emit, which forwards nothing. The batch's filter runs the
    # row's retirement store, which the next turn restores from: 10 GB
    # short with no table as room, it drops the worker's own table inline,
    # as on main, and its stock make_room reads 73 GB free.
    batch = held.prefill("plain", _Generating)
    _retiring(monkeypatch, batch)
    batch.max_tokens = [2]
    gen = batch.generate(_greedy, lambda tok: False)
    model = held.hold(63 * GB)
    held.room["need"] = 20 * GB
    stores = len(held.at)
    try:
        assert [r.finish_reason for r in gen.next()] == [None]
        assert [r.finish_reason for r in gen.next()] == ["length"]
        assert held.at[stores:] == [True], held.log
        assert held.drops == [threading.get_ident()]
        assert held.seen == [(20 * GB, 73 * GB, 73 * GB)]
    finally:
        th.released(model)


def test_generate_evaluates_the_drafter_s_hidden_before_the_stores(
        held, monkeypatch):
    # On a speculative batch the drafter's hidden is the last column's
    # forward too, which reads the held table. generate() evaluates it
    # with the first token and the cache, in the one evaluation it runs,
    # before it marks the pass for the stores after it.
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch
    from gmlx.upstream.patching import root
    from prefill_loop import make_batch

    model = _Generating(held.log, False)
    batch = make_batch(model, 1, mtp=True)
    batch._apc_harvest_enabled = False
    real = mx.eval

    def evaluated(*a, **k):
        if any(x is getattr(model, "hidden", None) for x in a):
            held.log.append("hidden")
        return real(*a, **k)

    monkeypatch.setattr(mx, "eval", evaluated)
    gen = root(PromptProcessingBatch.generate)(batch, _greedy,
                                               lambda tok: False)
    log = held.log
    assert gen.hidden is model.hidden
    assert "hidden" in log and log.index("hidden") < log.index("mark"), log
