"""The owned MTP prompt step keeps the stock prompt-step contract.

Runs the stock PromptProcessingBatch with the gmlx MTP prefill installed and
a stub model that records every forward. A right-padded mixed batch ends a
chunk at each shorter row's last real column and keeps that row's logits,
mrope position ids are sliced on their sequence axis, and the APC
coordinator sees the cache after every chunk. CPU only: the stub runs no
kernel beyond array ops.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from gmlx._vendor.mlx_vlm.models.cache import BatchKVCache
from mlx.utils import tree_flatten

from gmlx.models.gemma4.language import LanguageModel as Gemma4LanguageModel

_V = 32
_D = 4


class _Out:
    def __init__(self, logits, hidden):
        self.logits = logits
        self.hidden_states = [hidden]
        self.shared_kv_states = None


class _Model:
    """Each column's logits are the one-hot of that column's token, so a
    greedy first token is the last real prompt token of its row."""

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, cache=None, inputs_embeds=None, **kw):
        b, n = input_ids.shape
        self.calls.append({"n": n, **kw})
        kv = mx.zeros((b, 1, n, _D))
        for c in cache:
            c.update_and_fetch(kv, kv)
        logits = (mx.arange(_V)[None, None, :]
                  == input_ids[..., None]).astype(mx.float32)
        keep = kw.get("logits_to_keep")
        if keep:
            logits = logits[:, -int(keep):]
        return _Out(logits, inputs_embeds)


class _Coordinator:
    is_checkpoint = False

    def __init__(self):
        self.observed = []

    def prepare_prefill(self, *args, **kwargs):
        pass

    def observe_cache(self, prompt_cache, token_count, *, batch_size=1):
        self.observed.append((token_count, batch_size))


class _SpecBatch:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.fixture
def ar(monkeypatch):
    from gmlx._vendor.mlx_vlm.generate import ar

    import gmlx.spec.engine as engine
    import gmlx.spec.mtp_prefill as mtp_prefill

    mtp_prefill.install_full_prompt_mtp_prefill()
    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", True)
    monkeypatch.setattr(mtp_prefill, "_SPEC_APC_DISABLED", True)
    monkeypatch.setattr(ar, "SpeculativeGenerationBatch", _SpecBatch)
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    return ar


def _embeds(rows, width):
    out = []
    for ids in rows:
        e = mx.array(ids + [0] * (width - len(ids)), dtype=mx.float32)
        out.append(mx.broadcast_to(e[:, None], (width, _D)))
    return mx.stack(out)


def _run(batch):
    steps = []
    while batch.needs_processing():
        steps.append(batch.prompt_step())
    gen = batch.generate(lambda x: mx.argmax(x, axis=-1), None)
    return steps, gen


def test_right_padded_rows_keep_their_last_real_logits(ar, monkeypatch):
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    rows = [[5, 6, 7], [11, 12, 13, 14, 15, 16, 17]]
    model, coordinator = _Model(), _Coordinator()
    batch = ar.PromptProcessingBatch(
        model, [0, 1], rows, [4, 4], _embeds(rows, 7), {},
        warm_cache=[BatchKVCache(left_padding=[0, 0])],
        apc_coordinator=coordinator,
        right_pad_per_row=[4, 0], suffix_lens=[3, 7],
        draft_model=object(), draft_kind="mtp")

    steps, gen = _run(batch)

    # The first chunk stops at row 0's end; the final forward is one column.
    assert steps == [3, 3]
    assert [c["n"] for c in model.calls] == [3, 3, 1]
    assert gen.first_tokens.tolist() == [7, 17]
    assert coordinator.observed == [(3, 2), (6, 2)]


def test_an_mtp_chunk_books_what_it_held_before_its_clear(ar, monkeypatch):
    # The owned MTP body ends each chunk with its own clear of MLX's cache.
    # Under the wired cap it books what the process holds just before the
    # clear, the most the chunk held, as the stock prompt step does.
    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.capacity as cap

    order = []
    monkeypatch.setattr(cap, "_CAP", True)
    monkeypatch.setattr(cap, "_OWN_PEAK", None)
    monkeypatch.setattr(pd, "own_wired_bytes",
                        lambda: order.append("own") or 99.6e9)
    monkeypatch.setattr(mx, "clear_cache", lambda: order.append("clear"))
    rows = [list(range(1, 9))]
    batch = ar.PromptProcessingBatch(
        _Model(), [0], rows, [4], _embeds(rows, 8), {},
        warm_cache=[BatchKVCache(left_padding=[0])],
        apc_coordinator=_Coordinator(), suffix_lens=[8],
        draft_model=object(), draft_kind="mtp")
    assert batch.prompt_step() > 0
    # The clear runs at the chunk's end or at the next submit; it books
    # first either way.
    from gmlx.gen import deferred_clear

    deferred_clear.run()
    assert order[-2:] == ["own", "clear"] and cap._OWN_PEAK == 99.6e9


def test_an_mtp_chunk_queues_its_rows_before_its_forward(ar, monkeypatch):
    # The owned MTP body runs its own forward, so it feeds a streamed
    # table's read-ahead itself, after its restore and before the forward.
    import gmlx.stream.table_readahead as tra

    order = []

    class _Recorder:
        def submit(self, spans):
            order.append(("submit", [(s, e) for _, s, e in spans]))

    class _OrderModel(_Model):
        def __call__(self, *a, **kw):
            order.append("forward")
            return super().__call__(*a, **kw)

    model = _OrderModel()
    setattr(model, tra._ATTR, _Recorder())
    rows = [list(range(1, 9))]
    batch = ar.PromptProcessingBatch(
        model, [0], rows, [4], _embeds(rows, 8), {},
        warm_cache=[BatchKVCache(left_padding=[0])],
        apc_coordinator=_Coordinator(), suffix_lens=[8],
        draft_model=object(), draft_kind="mtp")
    batch._apc_meta = [{"full_input_ids": rows[0]}]
    n = batch.prompt_step()
    assert n > 0
    assert order[0] == ("submit", [(0, n)]) and order[-1] == "forward"


@pytest.mark.parametrize("on, want", [
    (True, ["one", "submit", "end", ("store", True)]),
    (False, ["eval", ("store", False)])])
def test_an_async_checkpoint_store_runs_before_the_chunk_wait(
        ar, monkeypatch, on, want):
    # GMLX_SPEC_CKPT_ASYNC: the store builds its copies while the GPU
    # still runs the chunk's forward, not after the wait for it, and the
    # chunk's hidden is submitted before the store, as one command buffer.
    # A chunk with prompt columns after it does not wait at all.
    from contextlib import contextmanager

    import gmlx.serve.cb_phase as cb_phase
    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setattr(mtp_prefill, "_CKPT_ASYNC", on)
    # Off, the chunk waits as one that ends at a checkpoint does.
    monkeypatch.setattr(mtp_prefill, "_QUIET_CHUNKS", False)
    order = []

    @contextmanager
    def one_buffer():
        order.append("one")
        yield
        order.append("end")

    monkeypatch.setattr(cb_phase, "one_buffer", one_buffer)
    real_eval, real_submit = mx.eval, mx.async_eval
    monkeypatch.setattr(
        mx, "eval", lambda *a, **k: order.append("eval") or real_eval(*a, **k))
    monkeypatch.setattr(
        mx, "async_eval",
        lambda *a, **k: order.append("submit") or real_submit(*a, **k))
    rows = [list(range(1, 9))]
    batch = ar.PromptProcessingBatch(
        _Model(), [0], rows, [4], _embeds(rows, 8), {},
        warm_cache=[BatchKVCache(left_padding=[0])],
        apc_coordinator=_Coordinator(), suffix_lens=[8],
        draft_model=object(), draft_kind="mtp")
    batch._store_apc_exact_checkpoints = (
        lambda: order.append(("store", batch._kq_ckpt_async)))
    assert batch.prompt_step() > 0
    at = order.index(("store", on)) - want.index(("store", on))
    assert order[at:at + len(want)] == want
    if on:
        assert "eval" not in order[at + len(want):]


@pytest.mark.parametrize("quiet,checkpoint,want", [
    (True, None, "submit"), (False, None, "eval"), (True, 2, "eval")])
def test_a_chunk_nothing_reads_back_goes_without_a_wait(
        ar, monkeypatch, quiet, checkpoint, want):
    # A chunk with prompt columns after it, no checkpoint at its end and no
    # row ending in it is submitted as the stock prompt step submits it, so
    # the host builds the next chunk while the GPU runs this one. A chunk
    # that ends at a checkpoint still waits for its forward before the
    # store, and GMLX_SPEC_QUIET_CHUNKS=0 makes every chunk wait.
    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setattr(mtp_prefill, "_CKPT_ASYNC", False)
    monkeypatch.setattr(mtp_prefill, "_QUIET_CHUNKS", quiet)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "4")
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    order = []
    real_eval, real_submit = mx.eval, mx.async_eval
    monkeypatch.setattr(
        mx, "eval", lambda *a, **k: order.append("eval") or real_eval(*a, **k))
    monkeypatch.setattr(
        mx, "async_eval",
        lambda *a, **k: order.append("submit") or real_submit(*a, **k))
    rows = [list(range(1, 9))]
    batch = ar.PromptProcessingBatch(
        _Model(), [0], rows, [4], _embeds(rows, 8), {},
        warm_cache=[BatchKVCache(left_padding=[0])],
        apc_coordinator=_Coordinator(), suffix_lens=[8],
        draft_model=object(), draft_kind="mtp")
    batch._next_apc_checkpoint_column = lambda: checkpoint
    batch._store_apc_exact_checkpoints = lambda: order.append("store")
    assert batch.prompt_step() == (checkpoint or 4)
    at = order.index("store")
    assert order[at - 1] == want
    if want == "submit":
        assert "eval" not in order


def _clear_batch(ar, monkeypatch, quiet, ckpt_async, rows, **kw):
    """A batch of ``rows`` whose clears land in the returned list, with the
    deferred clear on and nothing left waiting."""
    import gmlx.spec.mtp_prefill as mtp_prefill
    from gmlx.gen import deferred_clear

    monkeypatch.setattr(mtp_prefill, "_CKPT_ASYNC", ckpt_async)
    monkeypatch.setattr(mtp_prefill, "_QUIET_CHUNKS", quiet)
    monkeypatch.setattr(deferred_clear, "_ENABLED", True)
    monkeypatch.setattr(deferred_clear, "_pending", False)
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    order = []
    monkeypatch.setattr(mx, "clear_cache", lambda: order.append("clear"))
    width = max(len(r) for r in rows)
    batch = ar.PromptProcessingBatch(
        _Model(), list(range(len(rows))), rows, [4] * len(rows),
        _embeds(rows, width), {},
        warm_cache=[BatchKVCache(left_padding=[0] * len(rows))],
        apc_coordinator=_Coordinator(), draft_model=object(),
        draft_kind="mtp", **kw)
    batch._store_apc_exact_checkpoints = lambda: None
    return batch, order


@pytest.mark.parametrize("quiet,ckpt_async,checkpoint,cleared", [
    (True, False, None, True), (False, False, None, False),
    (True, False, 2, False), (False, True, None, True),
    (True, True, 2, True)])
def test_a_chunk_the_gpu_still_runs_clears_at_its_end(
        ar, monkeypatch, quiet, ckpt_async, checkpoint, cleared):
    # A chunk submitted without a wait clears at its end, under its own
    # work, as the stock prompt step does. Held for the next chunk's first
    # submit, the clear runs with the GPU idle where a forward submits
    # nothing as it is built. A chunk that waited holds its clear. With
    # the async store a chunk at a checkpoint does not wait.
    from gmlx.gen import deferred_clear

    monkeypatch.setenv("PREFILL_STEP_SIZE", "4")
    batch, order = _clear_batch(ar, monkeypatch, quiet, ckpt_async,
                                [list(range(1, 9))], suffix_lens=[8])
    batch._next_apc_checkpoint_column = lambda: checkpoint
    assert batch.prompt_step() == (checkpoint or 4)
    assert order == (["clear"] if cleared else [])
    # Either way a clear is held for what the chunk frees after it.
    assert deferred_clear.pending()


def test_an_async_store_chunk_that_reads_back_holds_its_clear(
        ar, monkeypatch):
    # With the async store, a chunk that ends a row waits for its forward
    # before it returns, so its clear is held for the next submit.
    from gmlx.gen import deferred_clear

    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    rows = [[5, 6, 7], [11, 12, 13, 14, 15, 16, 17]]
    batch, order = _clear_batch(
        ar, monkeypatch, True, True, rows,
        right_pad_per_row=[4, 0], suffix_lens=[3, 7])
    assert batch.prompt_step() == 3
    assert order == [] and deferred_clear.pending()


def test_a_chunk_that_clears_at_its_end_still_holds_one(ar, monkeypatch):
    # A chunk that clears under its own work also leaves a clear held: the
    # scratch its tail frees after that clear is cleared ahead of the next
    # chunk's evaluation, not kept in the cache through it. The last chunk
    # leaves one for the whole-prompt store and the first decode round.
    from gmlx.gen import deferred_clear

    monkeypatch.setenv("PREFILL_STEP_SIZE", "4")
    batch, order = _clear_batch(ar, monkeypatch, True, False,
                                [list(range(1, 9))], suffix_lens=[8])
    at_eval = []
    real_submit = mx.async_eval
    monkeypatch.setattr(
        mx, "async_eval",
        lambda *a, **k: at_eval.append(len(order)) or real_submit(*a, **k))
    assert batch.prompt_step() == 4
    assert order == ["clear"] and deferred_clear.pending()
    assert batch.prompt_step() == 3
    assert not batch.needs_processing()
    # The held clear ran before the second chunk's submit, then its own.
    assert at_eval == [0, 2]
    assert order == ["clear"] * 3 and deferred_clear.pending()
    deferred_clear.run()
    assert order == ["clear"] * 4 and not deferred_clear.pending()


def test_mrope_position_ids_slice_on_the_sequence_axis(ar, monkeypatch):
    monkeypatch.setenv("PREFILL_STEP_SIZE", "2")
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    ids = [1, 2, 3, 4, 5, 6]
    pos = mx.stack([mx.arange(6) + 10 * k for k in (1, 2, 3)])[:, None, :]
    model = _Model()
    batch = ar.PromptProcessingBatch(
        model, [0], [ids], [4], _embeds([ids], 6), {"position_ids": pos},
        warm_cache=[BatchKVCache(left_padding=[0])],
        draft_model=object(), draft_kind="mtp")

    _run(batch)

    seen = [c["position_ids"] for c in model.calls]
    assert [c["n"] for c in model.calls] == [2, 2, 1, 1]
    assert [p.shape for p in seen] == [(3, 1, 2), (3, 1, 2), (3, 1, 1),
                                       (3, 1, 1)]
    assert mx.concatenate(seen, axis=2).tolist() == pos.tolist()


class _BidirModel(_Model):
    """The owned gemma-4 chunking policy, on a bidirectional image
    config."""

    config = SimpleNamespace(use_bidirectional_attention="vision")

    def chunked_prefill_policy(self, **kwargs):
        return Gemma4LanguageModel.chunked_prefill_policy(self, **kwargs)


@pytest.mark.parametrize("types,calls", [
    ([0, 1, 1, 1, 0, 0, 0, 0], [1, 3, 2, 1, 1]),
    ([0] * 8, [2, 2, 2, 1, 1]),
])
def test_mtp_chunks_an_image_prompt_at_block_edges(
        ar, monkeypatch, types, calls):
    """Under bidirectional image attention an MTP batch built the way
    serve builds it chunks at the MTP step, with the boundaries at the
    image edges: a boundary inside the image moves to its start, and the
    image, longer than the step, prefills in one chunk."""
    monkeypatch.setenv("PREFILL_STEP_SIZE", "2")
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    ids = [1, 5, 5, 5, 2, 3, 4, 6]
    model = _BidirModel()
    batch = ar.PromptProcessingBatch(
        model, [0], [ids], [4], _embeds([ids], 8),
        {"mm_token_type_ids": mx.array([types])},
        warm_cache=[BatchKVCache(left_padding=[0])], prefill_step_size=None,
        draft_model=object(), draft_kind="mtp")

    _run(batch)

    assert [c["n"] for c in model.calls] == calls


@pytest.mark.parametrize("mtp", [False, True], ids=["plain", "mtp"])
def test_a_row_ending_inside_another_rows_image_keeps_its_logits(
        ar, monkeypatch, mtp):
    """A right-padded batch whose shorter row ends inside the longer row's
    image. The chunk keeps the image whole, runs past that row end, and
    the row keeps the logits of its last real column."""
    from gmlx.gen import media_spans

    assert media_spans.install_span_aware_prompt_step()
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    rows = [[5, 6, 7], [11, 12, 13, 14, 15, 16, 17]]
    types = [[0] * 7, [0, 1, 1, 1, 1, 1, 0]]
    model = _BidirModel()
    kw = dict(draft_model=object(), draft_kind="mtp") if mtp else dict(
        prefill_step_size=16)
    batch = ar.PromptProcessingBatch(
        model, [0, 1], rows, [4, 4], _embeds(rows, 7),
        {"mm_token_type_ids": mx.array(types)},
        warm_cache=[BatchKVCache(left_padding=[0, 0])],
        right_pad_per_row=[4, 0], suffix_lens=[3, 7], **kw)

    steps = []
    while batch.needs_processing():
        steps.append(batch.prompt_step())

    # The first chunk stops at the image start, the second takes the
    # whole image past row 0's end at column 3.
    assert steps == [1, 5]
    assert int(mx.argmax(batch._finished_prompt_logits[0]).item()) == 7
    assert batch._suffix_lens == [3, 7]


def test_l0_restore_trims_mrope_position_ids(ar, monkeypatch):
    import gmlx.spec.engine as engine
    import gmlx.spec.mtp_prefill as mtp_prefill
    from gmlx.cache.prefix_cache import SpecPrefixCache

    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(mtp_prefill, "_SPEC_APC_DISABLED", False)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "2")
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    pos = mx.stack([mx.arange(9) + 10 * k for k in (1, 2, 3)])[:, None, :]
    model = _Model()
    model._spec_prefix_cache = SpecPrefixCache(min_prefix=2)
    # The first prompt stores an L0 entry that the second one extends.
    for ids in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8, 9]):
        model.calls.clear()
        batch = ar.PromptProcessingBatch(
            model, [0], [ids], [4], _embeds([ids], len(ids)),
            {"position_ids": pos[:, :, :len(ids)]},
            warm_cache=[BatchKVCache(left_padding=[0])],
            draft_model=object(), draft_kind="mtp")
        _run(batch)

    # The entry ends one token before the first prompt.
    assert batch._mtp_apc_prefix_len == 5
    seen = [c["position_ids"] for c in model.calls]
    assert [c["n"] for c in model.calls] == [2, 1, 1]
    assert mx.concatenate(seen, axis=2).tolist() == pos[:, :, 5:].tolist()


class _HeadModel(_Model):
    """A target that projects logits from the hidden it returns. The stub's
    hidden is the embedding, each element the token id."""

    def speculative_logits_from_hidden(self, hidden):
        return (mx.arange(_V)[None, None, :]
                == hidden[..., :1].astype(mx.int32)).astype(mx.float32)


class _OwnKVDrafter:
    uses_shared_kv = False

    def __init__(self, limit=None):
        self.hidden_capture_limit = limit

    def prefill_from_target_hidden(self, *args, **kwargs):
        pass


def _one_row(ar, model, ids, limit=None):
    return ar.PromptProcessingBatch(
        model, [0], [ids], [4], _embeds([ids], len(ids)), {},
        warm_cache=[BatchKVCache(left_padding=[0])], suffix_lens=[len(ids)],
        draft_model=_OwnKVDrafter(limit), draft_kind="mtp")


def _handed(gen):
    """What the rounds get from a prefill: first token, drafter hidden
    rows, prompt tokens, cache depth."""
    return (gen.first_tokens.tolist(), gen.hidden[..., 0].tolist(),
            gen.prompt_tokens.tolist(), int(gen.prompt_cache[0]._idx))


@pytest.mark.parametrize("step,on,off", [
    ("16", [8], [7, 1]), ("3", [3, 3, 2], [3, 3, 1, 1])])
def test_the_last_chunk_runs_the_last_token(ar, monkeypatch, step, on, off):
    # GMLX_SPEC_LAST_IN_CHUNK: the chunk that ends one column short of the
    # prompt runs that column too, and no one-column forward follows. The
    # rounds get the same first token, hidden, tokens and cache depth.
    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setenv("PREFILL_STEP_SIZE", step)
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    ids = list(range(1, 9))
    got = {}
    for lever, calls in ((False, off), (True, on)):
        monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", lever)
        model = _HeadModel()
        batch = _one_row(ar, model, ids)
        _, gen = _run(batch)
        assert [c["n"] for c in model.calls] == calls
        assert "_kq_last_out" not in vars(batch)
        got[lever] = _handed(gen)
    assert got[True] == got[False]
    assert got[True] == ([8], [[float(t) for t in ids]], [ids], 8)


def test_a_checkpoint_one_token_short_keeps_the_last_token_alone(
        ar, monkeypatch):
    # A checkpoint due at N-1 stores the cache as it stands there, so the
    # chunk still ends at it.
    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", True)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    monkeypatch.setattr(
        ar.PromptProcessingBatch, "_next_apc_checkpoint_column",
        lambda self: 7 if self._processed_prompt_columns < 7 else None)
    model = _HeadModel()
    _, gen = _run(_one_row(ar, model, list(range(1, 9))))
    assert [c["n"] for c in model.calls] == [7, 1]
    assert gen.first_tokens.tolist() == [8]


class _NewestRowDrafter:
    """A drafter with no prefill_from_target_hidden: it reads the target's
    cache and the newest hidden row (DFly2, the gemma-4 assistant)."""


class _RecordingModel(_HeadModel):
    def __init__(self):
        super().__init__()
        self.hiddens = []

    def __call__(self, *args, **kwargs):
        out = super().__call__(*args, **kwargs)
        self.hiddens.append(out.hidden_states[-1])
        return out


@pytest.mark.parametrize("last_in", [False, True])
def test_a_chunk_ahead_of_the_last_leaves_its_hidden_unevaluated(
        ar, monkeypatch, last_in):
    # A drafter that keeps only the newest chunk's hidden never reads an
    # earlier chunk's: the next chunk replaces it. Such a chunk evaluates
    # the cache alone, as a plain prefill chunk does, so the forward's
    # last layer skips the work only the hidden needs. The rounds get the
    # same first token, hidden, tokens and cache depth as when every
    # chunk's hidden is computed (GMLX_SPEC_SKIP_UNREAD_HIDDEN=0).
    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setenv("PREFILL_STEP_SIZE", "3")
    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", last_in)
    monkeypatch.setattr(mtp_prefill, "_CKPT_ASYNC", False)
    # The arrays themselves, not their ids: a cache's state is a fresh
    # slice freed after its evaluation, and a freed id can come back.
    seen = []
    real_eval, real_submit = mx.eval, mx.async_eval

    def spy(real):
        def call(*args, **kwargs):
            seen.extend(v for _, v in tree_flatten(list(args)))
            return real(*args, **kwargs)
        return call

    monkeypatch.setattr(mx, "eval", spy(real_eval))
    monkeypatch.setattr(mx, "async_eval", spy(real_submit))
    ids = list(range(1, 9))
    got = {}
    for unread in (True, False):
        monkeypatch.setattr(mtp_prefill, "_SKIP_UNREAD_HIDDEN", not unread)
        seen.clear()
        model = _RecordingModel()
        batch = ar.PromptProcessingBatch(
            model, [0], [ids], [4], _embeds([ids], 8), {},
            warm_cache=[BatchKVCache(left_padding=[0])], suffix_lens=[8],
            draft_model=_NewestRowDrafter(), draft_kind="mtp")
        _, gen = _run(batch)
        assert [c["n"] for c in model.calls][:2] == [3, 3]
        early = [any(h is v for v in seen) for h in model.hiddens[:2]]
        assert early == [unread, unread]
        got[unread] = _handed(gen)
    assert got[False] == got[True]


@pytest.mark.parametrize("draft", ["shared_kv", "no_head", "two_rows"])
def test_the_last_token_stays_alone_where_the_chunk_cannot_run_it(
        ar, monkeypatch, draft):
    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", True)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    ids = list(range(1, 9))
    model = _Model() if draft == "no_head" else _HeadModel()
    if draft == "two_rows":
        rows = [ids, [t + 10 for t in ids]]
        batch = ar.PromptProcessingBatch(
            model, [0, 1], rows, [4, 4], _embeds(rows, 8), {},
            warm_cache=[BatchKVCache(left_padding=[0, 0])],
            suffix_lens=[8, 8], draft_model=_OwnKVDrafter(),
            draft_kind="mtp")
    else:
        batch = _one_row(ar, model, ids)
        if draft == "shared_kv":
            batch.draft_model.uses_shared_kv = True
    _, gen = _run(batch)
    assert [c["n"] for c in model.calls] == [7, 1]
    assert gen.first_tokens.tolist()[0] == 8


@pytest.mark.parametrize("after_first", [False, True])
@pytest.mark.parametrize("limit", [None, 3])
def test_a_whole_prompt_entry_serves_a_resend_with_no_forward(
        ar, monkeypatch, limit, after_first):
    # With the last token in the chunk the first cache level holds the
    # whole prompt and its first token's logits. The same prompt sent again
    # forwards nothing, and a longer prompt forwards only what it adds.
    # GMLX_SPEC_L0_AFTER_FIRST stores the same entry at the end of the
    # serve step that hands out the first token.
    import gmlx.spec.engine as engine
    import gmlx.spec.mtp_prefill as mtp_prefill
    import gmlx.spec.speculative as spec
    from gmlx.cache.prefix_cache import SpecPrefixCache

    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(mtp_prefill, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", True)
    monkeypatch.setattr(mtp_prefill, "_L0_AFTER_FIRST", after_first)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    ids = list(range(1, 9))
    longer = ids + [9, 10, 11]

    def cold(prompt):
        m = _HeadModel()
        m._spec_prefix_cache = SpecPrefixCache(min_prefix=2)
        return _handed(_run(_one_row(ar, m, prompt, limit))[1])

    model = _HeadModel()
    model._spec_prefix_cache = SpecPrefixCache(min_prefix=2)
    spec.begin_step()
    try:
        first = _handed(_run(_one_row(ar, model, ids, limit))[1])
        assert len(model._spec_prefix_cache) == (0 if after_first else 1)
    finally:
        spec.run_step_end()
    assert [c["n"] for c in model.calls] == [8]

    model.calls.clear()
    batch = _one_row(ar, model, ids, limit)
    again = _handed(_run(batch)[1])
    assert model.calls == []
    assert again == first == cold(ids)
    assert len(model._spec_prefix_cache) == 1

    model.calls.clear()
    batch = _one_row(ar, model, longer, limit)
    nxt = _handed(_run(batch)[1])
    assert [c["n"] for c in model.calls] == [3]
    assert batch._mtp_apc_prefix_len == 8
    assert nxt == cold(longer)
    assert nxt[0] == [11]


@pytest.mark.parametrize("after_first", [False, True])
def test_the_whole_prompt_store_runs_after_the_last_chunks_clear(
        ar, monkeypatch, after_first):
    # The last chunk leaves its clear for later. The entry copies the
    # prompt's KV, so the clear runs first and the copy takes the memory
    # the chunk's buffers gave back; after the first token is out when
    # the entry waits for the end of the serve step. One clear at most
    # lands before the first token: the step that prefilled the batch
    # leaves the rest to the first round's end.
    import gmlx.spec.engine as engine
    import gmlx.spec.mtp_prefill as mtp_prefill
    import gmlx.spec.speculative as spec
    from gmlx.cache.prefix_cache import SpecPrefixCache
    from gmlx.gen import deferred_clear

    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(mtp_prefill, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(mtp_prefill, "_LAST_IN_CHUNK", True)
    monkeypatch.setattr(mtp_prefill, "_L0_AFTER_FIRST", after_first)
    monkeypatch.setattr(spec, "_KEEP_BUFFERS", False)
    monkeypatch.setattr(deferred_clear, "_ENABLED", True)
    monkeypatch.setattr(deferred_clear, "_pending", False)
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16")
    order = []
    monkeypatch.setattr(mx, "clear_cache", lambda: order.append("clear"))
    store = SpecPrefixCache.store

    def recording_store(self, *args, **kwargs):
        order.append("store")
        return store(self, *args, **kwargs)

    monkeypatch.setattr(SpecPrefixCache, "store", recording_store)
    model = _HeadModel()
    model._spec_prefix_cache = SpecPrefixCache(min_prefix=2)
    spec.begin_step()
    try:
        _run(_one_row(ar, model, list(range(1, 9))))
        # The clear of the step that gave the batch its first token.
        ar._kq_clear_after_prompt(True)
        assert order == ([] if after_first else ["clear", "store"])
    finally:
        spec.run_step_end()
    assert order == ["clear", "store"]
    assert deferred_clear.pending() == (not after_first)


def test_a_whole_prompt_lookup_needs_the_first_token_logits():
    from gmlx.cache.prefix_cache import SpecPrefixCache

    ids = mx.array([[1, 2, 3, 4]])
    cache = [BatchKVCache(left_padding=[0])]
    kv = mx.zeros((1, 1, 4, _D))
    cache[0].update_and_fetch(kv, kv)
    hidden = mx.zeros((1, 4, _D))
    l0 = SpecPrefixCache(min_prefix=2)
    l0.store(ids, cache, hidden)
    # An entry without logits needs a column to forward.
    assert l0.lookup(ids) is None and l0.lookup(ids, whole=True) is None
    logits = mx.ones((1, 1, _V))
    l0.store(ids, cache, hidden, first_logits=logits)
    assert l0.lookup(ids) is None
    n, entry = l0.lookup(ids, whole=True)
    assert n == 4 and entry.first_logits is logits
    assert entry.nbytes >= logits.nbytes + hidden.nbytes
    # A longer prompt takes the entry either way.
    more = mx.array([[1, 2, 3, 4, 5]])
    assert l0.lookup(more)[0] == 4 and l0.lookup(more, whole=True)[0] == 4


def test_a_multi_row_batch_logs_the_skipped_owned_lookup(monkeypatch, caplog):
    """A multi-row prompt batch skips the owned prefix lookup only. Its rows
    keep what the stock prefix cache restored, so the log does not say the
    APC was skipped."""
    import logging

    import gmlx.spec.mtp_prefill as mtp_prefill

    monkeypatch.setattr(mtp_prefill, "_SPEC_APC_DISABLED", False)
    batch = SimpleNamespace(
        model=_Model(), _input_ids=mx.array([[1, 2, 3], [4, 5, 6]]),
        _inputs_embeds=mx.zeros((2, 3, _D)), _prompt_kwargs={},
        _apc_meta=None, prompt_cache=[])
    with caplog.at_level(logging.WARNING, logger="gmlx.spec.mtp_prefill"):
        mtp_prefill._mtp_prefill_init(batch)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "owned MTP prefix lookup skipped" in text
    assert "APC skipped" not in text


def test_prefill_step_env_override(monkeypatch):
    """Stock nulls prefill_step_size for speculative batches; the MTP
    re-enable must resolve None from the serve-side PREFILL_STEP_SIZE env
    override rather than pin the stock default. Exercised directly on the
    patched prompt_step (no model needed): the resolution runs before the
    needs_processing gate."""
    import types

    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    import gmlx.spec.mtp_prefill as mtp_prefill

    mtp_prefill.install_full_prompt_mtp_prefill()
    monkeypatch.setattr(mtp_prefill, "_mtp_prefill_init", lambda s: None)

    def fake_batch():
        # _inputs_embeds: the span-aware wrapper (media_spans) reads it
        # when a serve test has layered it over prompt_step.
        return types.SimpleNamespace(
            draft_kind="mtp",
            prefill_step_size=None,
            needs_processing=lambda: False,
            _inputs_embeds=None,
        )

    monkeypatch.setenv("PREFILL_STEP_SIZE", "97")
    fake = fake_batch()
    assert PromptProcessingBatch.prompt_step(fake) == 0
    assert fake.prefill_step_size == 97

    monkeypatch.delenv("PREFILL_STEP_SIZE")
    fake = fake_batch()
    PromptProcessingBatch.prompt_step(fake)
    assert fake.prefill_step_size == 2048

    # A streamed model takes the step serve adopted for it.
    fake = fake_batch()
    fake.model = types.SimpleNamespace(_gmlx_adopted_prefill_step=8192)
    PromptProcessingBatch.prompt_step(fake)
    assert fake.prefill_step_size == 8192
