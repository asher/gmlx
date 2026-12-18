"""The DeepSeek-V4.1 prefill tail: with the prompt end armed on the first
cache entry, a layer past the last kv-source layer runs only the rows the
layers after it can still reach, and the chunked pass matches the one
that runs every row (last-row logits, the decode steps after it)."""
from __future__ import annotations

import importlib.util
import pathlib

import mlx.core as mx
import pytest

from gmlx.gen import prefill_tail

_SIBLING = pathlib.Path(__file__).with_name("test_deepseek_v41_model.py")
_PROMPT = mx.array([[(i * 7 + 5) % 60 for i in range(30)]])


def _model_module():
    spec = importlib.util.spec_from_file_location("_v41_model_tests_tail", _SIBLING)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(model, prompt, chunks, ends=()):
    """Feed ``chunks`` rows then the last token alone, as the generation
    loop does; ``ends`` = {chunk index: prompt end to arm before it}."""
    cache = model.make_cache()
    outs, pos = [], 0
    ends = dict(ends)
    for i, n in enumerate(chunks):
        if i in ends:
            cache[0]._gmlx_prefill_end = ends[i]
        outs.append(model(prompt[:, pos:pos + n], cache=cache))
        mx.eval([c.state for c in cache])
        pos += n
    logits = model(prompt[:, pos:], cache=cache)
    steps = [model(mx.array([[33]]), cache=cache), model(mx.array([[41]]), cache=cache)]
    mx.eval(logits, steps)
    return outs, logits, steps, cache


def _same(a, b):
    return mx.allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("over", [
    {},
    dict(candidate_source_layer=4, candidate_topk_blocks=1, candidate_block_size=2),
])
def test_armed_chunks_match_the_full_pass(over):
    # Seeded, as the short chunk test is: on the GPU the rows the tail
    # runs apart round off the full pass's, and on some weights a QAT
    # round-trip takes that past the bound.
    tm = _model_module()
    mx.random.seed(0)
    model = tm._randomized(tm.Model(tm._args(**over)))
    chunks = (8, 8, 8, 5)
    full = _run(model, _PROMPT, chunks)
    tail = _run(model, _PROMPT, chunks, ends={0: 30})
    # window 4, six layers, kv sources at 2 and 4: layers 4 and 5 keep
    # rows 23+ and 26+, so the last layer has nothing before the end.
    assert [o.shape[1] for o in tail[0]] == [0, 0, 0, 0]
    assert [o.shape[1] for o in full[0]] == list(chunks)
    assert _same(full[1][:, -1], tail[1][:, -1])
    for a, b in zip(full[2], tail[2]):
        assert _same(a, b)
    assert tail[3][0]._gmlx_prefill_end is None
    # The last layer saw its 3 prep rows, the last token and 2 steps.
    assert tail[3][-1].offset == 6


def test_rearming_at_a_checkpoint_stays_exact():
    """An end at a checkpoint column mid-prompt (serve path) then the
    real end: every row up to the checkpoint is exact, so the run after
    it matches the plain chunked pass. Seeded, as above."""
    tm = _model_module()
    mx.random.seed(0)
    model = tm._randomized(tm.Model(tm._args()))
    chunks = (8, 8, 8, 5)
    full = _run(model, _PROMPT, chunks)
    tail = _run(model, _PROMPT, chunks, ends={0: 16, 2: 30})
    assert tail[0][1].shape[1] > 0
    assert _same(full[1][:, -1], tail[1][:, -1])
    for a, b in zip(full[2], tail[2]):
        assert _same(a, b)


_EVERY_CHUNK = {0: 30, 1: 30, 2: 30, 3: 30}


@pytest.mark.parametrize("chunks,ends", [
    ((8, 8, 11, 2), _EVERY_CHUNK),
    ((8, 8, 10, 3), _EVERY_CHUNK),
    ((8, 8, 12, 1), _EVERY_CHUNK),
    ((12, 4, 10, 3), {0: 16, 1: 16, 2: 30, 3: 30}),
    ((8, 8, 10, 1, 2), {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}),
    ((8, 8, 9, 1, 3), {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}),
], ids=["last-2", "last-3", "last-1", "checkpoint-4", "one-row-then-2",
        "one-row-then-3"])
def test_a_short_chunk_after_the_tail_ran_matches_the_full_pass(chunks, ends):
    """The serve path arms the end before every chunk. A chunk that starts
    in the last window (4 rows here) after one that ran the tail meets
    layers that hold only the rows the end needs, so it runs the tail
    too, and the result matches the full pass. Seeded: a row the tail
    runs alone rounds apart from the full pass's, and on some weights
    that moves a routing choice."""
    tm = _model_module()
    mx.random.seed(0)
    model = tm._randomized(tm.Model(tm._args()))
    full = _run(model, _PROMPT, chunks)
    tail = _run(model, _PROMPT, chunks, ends=ends)
    assert _same(full[1][:, -1], tail[1][:, -1])
    for a, b in zip(full[2], tail[2]):
        assert _same(a, b)
    assert tail[3][0]._gmlx_prefill_end is None
    assert getattr(tail[3][0], "_gmlx_prefill_tail_ran", None) is None


@pytest.mark.skipif(mx.default_device() != mx.gpu,
                    reason="the fused hyper-connection kernels are Metal-only")
@pytest.mark.parametrize("chunks,ends", [
    ((16, 11, 2), {0: 30, 1: 30, 2: 30}),
    ((16, 10, 3), {0: 30, 1: 30, 2: 30}),
    ((16, 6, 7), {0: 30, 1: 30, 2: 30}),
    ((12, 4, 10, 3), {0: 16, 1: 16, 2: 30, 3: 30}),
    ((16, 9, 1, 3), {0: 30, 1: 30, 2: 30, 3: 30}),
    ((16, 10, 1, 2), {0: 30, 1: 30, 2: 30, 3: 30}),
    ((16, 12, 1), {0: 30, 1: 30, 2: 30}),
], ids=["last-2", "last-3", "mid-6", "checkpoint-4", "one-row-then-3",
        "one-row-then-2", "one-row-then-last"])
def test_a_fused_width_chunk_after_the_tail_ran_runs_the_tail(chunks, ends,
                                                            monkeypatch):
    """On the GPU a bf16 chunk of 8 rows or fewer, 1024 wide, takes the
    fused route. After a chunk that ran the tail it runs the tail on the
    ops route, and matches a full pass that runs those chunks on the ops
    route, to one bf16 step at the logits' scale."""
    tm = _model_module()
    model = tm._wide_bf16_model()
    assert model.model.layers[0].attn_hc.m1_fused_ok(
        mx.zeros((1, 2, 4, 1024), dtype=mx.bfloat16))
    narrow = {i for i, n in enumerate(chunks) if i and n <= 8}

    def run(ends, ops):
        cache = model.make_cache()
        pos = 0
        for i, n in enumerate(chunks):
            if i in ends:
                cache[0]._gmlx_prefill_end = ends[i]
            if i in ops:
                monkeypatch.setenv("GMLX_DS41_HC_FUSED", "0")
            mx.eval(model(_PROMPT[:, pos:pos + n], cache=cache),
                    [c.state for c in cache])
            monkeypatch.delenv("GMLX_DS41_HC_FUSED", raising=False)
            pos += n
        outs = [model(_PROMPT[:, pos:], cache=cache),
                model(mx.array([[33]]), cache=cache),
                model(mx.array([[41]]), cache=cache)]
        mx.eval(outs)
        return [o[:, -1].astype(mx.float32) for o in outs], cache

    full, _ = run({}, narrow)
    tail, cache = run(ends, set())
    step = mx.abs(full[0]).max().item() * 2.0 ** -6
    for a, b in zip(full, tail):
        assert mx.abs(a - b).max().item() <= step
    assert cache[0]._gmlx_prefill_end is None


def test_armed_chunks_on_a_row_fused_model_match_the_full_pass(monkeypatch):
    """The tail's prep rows reach the fused attention projections: the
    layers past the last kv source run them through a fused model, and the
    result still matches the full pass."""
    from gmlx.models.deepseek_v4.model import install_gemv_row_fusion
    from gmlx.models.deepseek_v41 import model as v41

    tm = _model_module()
    mx.random.seed(0)
    model = tm._randomized(tm.Model(tm._args()))
    chunks = (8, 8, 8, 5)
    full = _run(model, _PROMPT, chunks)
    assert install_gemv_row_fusion(model) == 7
    seen = []
    orig = v41.DeepseekV41Attention.__call__

    def spy(self, *a, **k):
        seen.append(bool(k.get("n_prep", a[5] if len(a) > 5 else 0))
                    and self._qa_kv_fused is not None)
        return orig(self, *a, **k)

    monkeypatch.setattr(v41.DeepseekV41Attention, "__call__", spy)
    tail = _run(model, _PROMPT, chunks, ends={0: 30})
    assert any(seen)
    assert [o.shape[1] for o in tail[0]] == [0, 0, 0, 0]
    assert _same(full[1][:, -1], tail[1][:, -1])
    for a, b in zip(full[2], tail[2]):
        assert _same(a, b)


def test_tail_is_off_for_batches_and_by_env(monkeypatch):
    tm = _model_module()
    model = tm._randomized(tm.Model(tm._args()))
    prompt = mx.concatenate([_PROMPT, _PROMPT[:, ::-1]], axis=0)
    cache = model.make_cache()
    cache[0]._gmlx_prefill_end = 30
    out = model(prompt[:, :8], cache=cache)
    assert out.shape[:2] == (2, 8)
    monkeypatch.setenv("GMLX_DS41_PREFILL_TAIL", "0")
    outs, _, _, _ = _run(model, _PROMPT, (8, 8, 8, 5), ends={0: 30})
    assert [o.shape[1] for o in outs] == [8, 8, 8, 5]


class _Batch:
    def __init__(self, rows, cols, depth, col=None, done=0, draft=None):
        self._inputs_embeds = mx.zeros((rows, cols, 4))
        self.prompt_cache = [_Cache(depth), _Cache(depth)]
        self._col = col
        self._processed_prompt_columns = done
        self.draft_model = draft

    def _next_apc_checkpoint_column(self):
        return self._col


class _Cache:
    def __init__(self, offset):
        self.offset = offset


def test_arm_batch_ends_at_the_prompt_or_the_next_checkpoint():
    b = _Batch(1, 10, depth=5)
    assert prefill_tail.arm_batch(b) == 15
    assert b.prompt_cache[0]._gmlx_prefill_end == 15
    assert prefill_tail.arm_batch(_Batch(1, 10, depth=5, col=8, done=2)) == 11
    assert prefill_tail.arm_batch(_Batch(2, 10, depth=5)) is None
    assert prefill_tail.arm_batch(_Batch(1, 10, depth=5, draft=object())) is None
    win_draft = type("_WinDraft", (), {"hidden_capture_limit": 4})()
    b_win = _Batch(1, 10, depth=5, draft=win_draft)
    assert prefill_tail.arm_batch(b_win) == 15
    assert b_win.prompt_cache[0]._gmlx_prefill_keep == 5
    assert prefill_tail.arm_prefill_tail([], 4) is None


def test_armed_chunks_with_capture_layers_match_full_pass():
    """A window-limited drafter (keep > 1 with capture_layers in the tail)
    skips early tail layers on leading chunks and matches the full pass on
    every captured trailing row and the final logits."""
    tm = _model_module()
    mx.random.seed(0)
    model = tm._randomized(tm.Model(tm._args()))
    chunks = (8, 8, 8, 6)
    cap_layers = (4, 5)
    keep = 5

    def run(arm):
        cache = model.make_cache()
        outs, caps_all, pos = [], [], 0
        for i, n in enumerate(chunks):
            if arm and i == 0:
                prefill_tail.arm_prefill_tail(cache, _PROMPT.shape[1], keep=keep)
            out, caps = model.model(
                _PROMPT[:, pos:pos + n], cache=cache, capture_layers=cap_layers
            )
            mx.eval(out, caps, [c.state for c in cache])
            outs.append(out)
            caps_all.append(caps)
            pos += n
        full_out = mx.concatenate(outs, axis=1)
        full_caps = [
            mx.concatenate([c[k] for c in caps_all], axis=1)
            for k in range(len(cap_layers))
        ]
        step = model(mx.array([[33]]), cache=cache)
        mx.eval(full_out, full_caps, step)
        return outs, full_out, full_caps, step

    _, full_out, full_caps, full_step = run(False)
    tail_outs, tail_out, tail_caps, tail_step = run(True)
    # Leading chunks emit zero rows at the last layer; trailing keep rows match.
    assert tail_outs[0].shape[1] == 0
    assert tail_out.shape[1] >= keep
    assert _same(full_out[:, -keep:], tail_out[:, -keep:])
    for a, b in zip(full_caps, tail_caps):
        assert _same(a[:, -keep:], b[:, -keep:])
    assert _same(full_step, tail_step)


def test_a_prefill_left_after_a_tail_chunk_passes_nothing_to_the_next():
    """A prefill left after a chunk that ran the tail: the next prefill to
    the same end plans its chunks as a first prefill does, and within one
    prefill a chunk after a tail chunk still runs the tail. Window 4, so
    the last window starts at column 26."""
    tm = _model_module()
    model = tm.Model(tm._args())
    entry = _Cache(0)

    def plan(offset, rows, fused):
        entry._gmlx_prefill_end = 30
        return model.model._tail_plan(entry, offset, rows, 1, fused)

    assert plan(0, 16, False) is not None
    # Left there. The next prefill to column 30: a fused-width chunk, then
    # one in the last window, take no tail.
    assert plan(0, 16, True) is None
    assert plan(16, 11, True) is None
    assert plan(27, 3, True) is None
    # One prefill: after a tail chunk, the chunks up to the end run it.
    assert plan(0, 16, False) is not None
    assert plan(16, 11, True) is not None
    assert plan(27, 3, True) is not None
    assert getattr(entry, "_gmlx_prefill_tail_ran", None) is None
    assert entry._gmlx_prefill_end is None
