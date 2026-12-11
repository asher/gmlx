"""mlx-vlm's minimax_m3_vl with several rows in one batch cache: each row
writes the text it writes alone. A shorter row is left padded, and its
sparse blocks start at its first token, as they do when it runs alone."""

from __future__ import annotations

import mlx.core as mx
import pytest
from test_kv_bits_batch_build import _build, _vendored_minimax


def _prompt(row, n):
    return [(row * 7 + 3 * j) % 98 + 1 for j in range(n)]


def _alone(lm, prompt, steps=6):
    cache = lm.make_cache()
    logits = lm(mx.array([prompt]), cache=cache).logits
    out = []
    for _ in range(steps):
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        out.append(int(tok.item()))
        logits = lm(tok[:, None], cache=cache).logits
    return out


def _batch_cache(lm, left_padding, scheme):
    cache = _build(lm.make_cache(), left_padding, kv_bits=None)
    if scheme == "kvarn":
        from gmlx.cache.kvarn_cache import ensure_registered
        from gmlx.cache.kvarn_serve import (_serve_widths_and_tail,
                                            kvarn_batch_policy,
                                            kvarn_convert_batch_stack)

        ensure_registered()
        k_bits, v_bits, tail = _serve_widths_and_tail(lm)
        policy = kvarn_batch_policy(lm, cache, k_bits, v_bits, tail)
        assert kvarn_convert_batch_stack(cache, policy, left_padding, k_bits,
                                         v_bits, tail) == 1
        assert type(cache[0]).__name__ == "BatchKVarNKVCache"
    return cache


def _together(lm, cache, prompts, chunk=None, steps=6):
    width = max(len(p) for p in prompts)
    x = mx.array([[0] * (width - len(p)) + p for p in prompts])
    chunk = chunk or width
    for start in range(0, width, chunk):
        logits = lm(x[:, start:start + chunk], cache=cache).logits
    out = []
    for _ in range(steps):
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        out.append(tok)
        logits = lm(tok[:, None], cache=cache).logits
    return mx.stack(out, axis=1).tolist()


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("length", [12, 16])
def test_a_short_prompt_batch_attends_causally(head_dim, length):
    """At most block_size * topk keys (16 here, 2048 in MiniMax-M3) the
    sparse layers select no blocks and attend densely. A batch passes its
    positions, so their mask took no causal part, and each row attended
    to the later tokens of its own prompt."""
    lm = _vendored_minimax(head_dim=head_dim)
    prompts = [_prompt(0, length), _prompt(1, length)]
    alone = [_alone(lm, p) for p in prompts]
    cache = _build(lm.make_cache(), [0, 0], kv_bits=None)
    assert _together(lm, cache, prompts) == alone


_SCHEMES = [
    pytest.param(64, "fp16", id="hd64-fp16"),
    pytest.param(128, "fp16", id="hd128-fp16"),
    pytest.param(128, "kvarn", id="hd128-kvarn",
                 marks=pytest.mark.needs_kvarn_ops),
]


@pytest.mark.parametrize("head_dim,scheme", _SCHEMES)
@pytest.mark.parametrize("lengths", [(45, 48), (40, 48), (48, 48)],
                         ids=["pad3", "pad8", "pad0"])
@pytest.mark.parametrize("chunk", [None, 13], ids=["whole", "chunk13"])
def test_padded_rows_decode_as_each_row_alone(head_dim, scheme, lengths,
                                              chunk, monkeypatch):
    """A padding of 3 splits an index block of 8, which moved every block
    of the row and changed its text from the first token. Chunks of 13 end
    inside a block of both rows. kvarn takes head dim 128 only."""
    monkeypatch.setenv("KV_BITS", "6")
    lm = _vendored_minimax(head_dim=head_dim)
    prompts = [_prompt(0, lengths[0]), _prompt(1, lengths[1])]
    alone = [_alone(lm, p) for p in prompts]
    pad = [max(lengths) - n for n in lengths]
    cache = _batch_cache(lm, pad, scheme)
    assert _together(lm, cache, prompts, chunk) == alone


def test_a_padded_row_on_the_compact_sparse_route(monkeypatch):
    """Past 256 keys a masked decode gathers the selected blocks' keys
    (selected 16 keys, the gather route of _sparse_decode_attention), and
    a padded row's blocks start past its padding there too."""
    from gmlx._vendor.mlx_vlm.models.minimax_m3_vl import language as vl

    lm = _vendored_minimax(head_dim=128)
    prompts = [_prompt(0, 297), _prompt(1, 300)]
    alone = [_alone(lm, p, steps=4) for p in prompts]
    gathered = []
    orig = vl.MiniMaxAttention._sparse_decode_attention

    def spy(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        gathered.append(out is not None)
        return out

    monkeypatch.setattr(vl.MiniMaxAttention, "_sparse_decode_attention", spy)
    got = _together(lm, _batch_cache(lm, [3, 0], "fp16"), prompts, steps=4)
    assert any(gathered)
    assert got == alone
