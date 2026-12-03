"""mlx-vlm's minimax_m3_vl with several rows in one batch cache: each row
writes the text it writes alone."""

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
