"""Batched verifies past 8 rows after decode steps, tiny qwen4exp in bf16
with the hc inject kept float32 as the GGUF ships it and the kernel
routes a load arms.

Decode runs the hc residual float32 and leaves the GDN conv states
float32. A verify of more than 8 rows runs its streams bf16 from the
embedding, and the hc prefill kernels take only 16-bit streams. The fused
verify reads the conv state in its rows' dtype, as the plain call does
(_conv_state_in), so the GDN output and every stream after it stay bf16.

A prompt of 8 tokens or fewer prefills float32 too, and its QSA keys keep
that dtype. A verify reads them in its 16-bit query's dtype.

The MTP head: a parked batch re-arms it off the float32 rows its plain
decode steps captured, and a parked row's context opens and ingests off
them. A batch row's head KV takes the 16-bit dtype a prompt seed leaves,
so its batched accept past 8 rows keeps bf16 streams too. One row alone
keeps the dtype it was captured in.

The hc prefill kernels and the fused GDN verify are Metal only."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from helpers import _real_apple_gpu
from test_qwen4exp_mtp import _args, _served_batch

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.mtp import (
    Qwen4ExpMTPConfig,
    Qwen4ExpMTPDrafter,
    Qwen4ExpSpecLM,
)

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the hc prefill kernels are Metal only")


def _bf16(m, layers, seed):
    mx.random.seed(seed)
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    m.set_dtype(mx.bfloat16)
    for layer in layers:
        for hc in (layer.hc_attn, layer.hc_ffn):
            hc.inject.weight = hc.inject.weight.astype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    return m


@pytest.fixture(scope="module")
def lm():
    m = Qwen4ExpSpecLM(_args())
    _bf16(m, m.model.layers, 0)
    # The kernel routes a load arms: the fused GDN verify, and the bf16
    # projections that return float32 rows for float32 rows.
    q4.prepare_runtime(m)
    return m


def _decoded_batch(lm, lengths):
    V = lm.args.vocab_size
    mx.random.seed(5)
    cache = _served_batch(
        lm, [mx.random.randint(3, V, (1, n)) for n in lengths])
    for _ in range(2):
        out = lm(mx.random.randint(3, V, (len(lengths), 1)), cache=cache)
        mx.eval(out.logits, [c.state for c in cache])
    return cache


# The served batched MTP shapes past 8 rows: 4 rows of 3 and 8 rows of 2.
@pytest.mark.parametrize("rows, block", [(4, 3), (8, 2)])
def test_a_wide_verify_after_decode_keeps_its_streams_bf16(lm, rows, block):
    cache = _decoded_batch(lm, (40, 33, 28, 36, 31, 25, 38, 29)[:rows])
    gdn = [c for layer, c in zip(lm.model.layers, cache) if layer.is_linear]
    assert any(c[0].dtype == mx.float32 for c in gdn)

    hidden, _, _ = lm.speculative_verify_hidden(
        mx.random.randint(3, lm.args.vocab_size, (rows, block)), cache)
    mx.eval(hidden)
    assert hidden.dtype == mx.bfloat16


def test_a_wide_verify_reads_the_float32_keys_of_a_short_prompt(lm):
    cache = _decoded_batch(lm, (9, 5, 7, 6))
    qsa = [c for layer, c in zip(lm.model.layers, cache) if not layer.is_linear]
    assert any(r._kb.dtype == mx.float32 for c in qsa for r in c.rows)

    for _ in range(2):
        hidden, _, sink = lm.speculative_verify_hidden(
            mx.random.randint(3, lm.args.vocab_size, (4, 3)), cache)
        mx.eval(hidden)
        assert mx.isfinite(hidden).all().item()
        lm.rollback_speculative_cache(cache, sink, 2, 3)


def _dtypes(cache):
    """The key dtype of each row of a head KV."""
    rows = getattr(cache, "rows", None)
    return [r._kb.dtype for r in rows] if rows is not None else [cache._kb.dtype]


class _Wrap(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.language_model = inner


def _head(lm):
    head = Qwen4ExpMTPDrafter(Qwen4ExpMTPConfig(text=lm.args, block_size=3))
    _bf16(head, head.layers, 3)
    head.prepare_runtime()
    head.reset(_Wrap(lm))
    return head


def test_a_rearmed_head_accepts_a_wide_verify_in_bf16(lm):
    head = _head(lm)
    V = lm.args.vocab_size
    cache = _decoded_batch(lm, (40, 33, 28, 36))
    # The park ring: the hiddens of plain decode steps, float32.
    toks, hids = [], []
    for _ in range(6):
        t = mx.random.randint(3, V, (4, 1))
        out = lm(t, cache=cache, return_hidden=True)
        toks.append(t)
        hids.append(out.hidden_states[-1][:, -1:])
    seed_h = mx.concatenate(hids, axis=1)
    assert seed_h.dtype == mx.float32
    bonus = mx.random.randint(3, V, (4,)).astype(mx.int32)
    head.prefill_from_target_hidden(mx.concatenate(toks, axis=1), seed_h,
                                    bonus, None, greedy=True)
    assert {r._kb.dtype for r in head._cache[0].rows} == {mx.bfloat16}

    draft = mx.random.randint(3, V, (4, 2)).astype(mx.int32)
    block = mx.concatenate([bonus[:, None], draft], axis=1)
    hidden, _, sink = lm.speculative_verify_hidden(block, cache)
    assert hidden.dtype == mx.bfloat16
    lm.rollback_speculative_cache(cache, sink, 2, 3)
    head.accept_verified_tokens_batch(
        hidden, draft, [2] * 4, [[int(x) for x in draft[r].tolist()] + [5]
                                 for r in range(4)], None, greedy=True)
    mx.eval(head._seed_hidden)
    assert head._seed_hidden.dtype == mx.bfloat16


@pytest.mark.parametrize("n", [5, 8, 12])
def test_a_one_row_seed_keeps_its_captured_dtype(lm, n):
    """A prompt of 8 tokens or fewer prefills float32: one row alone seeds
    the head off it in float32, as it seeded before the batch cast."""
    head = _head(lm)
    mx.random.seed(7)
    prompt = mx.random.randint(3, lm.args.vocab_size, (1, n))
    cache = lm.make_cache()
    out = lm(prompt, cache=cache, return_hidden=True)
    h = out.hidden_states[-1]
    bonus = mx.argmax(out.logits[:, -1], axis=-1).astype(mx.int32)
    head.prefill_from_target_hidden(prompt, h, bonus, None, greedy=True)
    mx.eval(head._seed_hidden)
    assert h.dtype == (mx.float32 if n <= 8 else mx.bfloat16)
    assert _dtypes(head._cache[0]) == [h.dtype]
    assert head._seed_hidden.dtype == h.dtype


def test_parked_rows_join_the_batch_in_bf16(lm):
    """A mixed re-arm: a capture round of 4 rows, two seeded live and two
    parked on contexts of their own, one opened off the capture and one
    empty, which a plain round's hidden then writes first. Both join the
    live batch. A one-row head forward runs float32 streams, so the seeds
    stay float32 as the live rows' do; the KV takes the batch's dtype."""
    head = _head(lm)
    V = lm.args.vocab_size
    cache = _decoded_batch(lm, (40, 33, 28, 36))
    b = mx.random.randint(3, V, (4, 1)).astype(mx.int32)
    hid = lm(b, cache=cache, return_hidden=True).hidden_states[-1]
    assert hid.dtype == mx.float32
    nb = mx.random.randint(3, V, (4,)).astype(mx.int32)
    head.prefill_from_target_hidden(b[:2], hid[:2], nb[:2], None, greedy=True)
    opened = head.row_context_open(b[2:3], hid[2:3], nb[2:3])
    empty = head.row_context_open(b[3:4], hid[3:4, :0], nb[3:4])
    assert empty["h"] is None

    t = mx.random.randint(3, V, (4, 1))
    step = lm(t, cache=cache, return_hidden=True).hidden_states[-1]
    assert step.dtype == mx.float32
    for r, ctx in ((2, opened), (3, empty)):
        head.row_context_ingest(ctx, step[r:r + 1], [int(t[r, 0])], 0)
        mx.eval(ctx["h"])
        assert _dtypes(ctx["kv"][0]) == [mx.bfloat16]
    for ctx in (opened, empty):
        head.row_context_extend(ctx, None, greedy=True)
    assert _dtypes(head._cache[0]) == [mx.bfloat16] * 4
