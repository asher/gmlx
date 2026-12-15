"""Qwen3-VL deepstack features on the serve engine's prompt batches.

The container hands one [N, D] array per deepstack layer for the N image
tokens of the prompt, and the decoder adds a row's next features at the
image columns of each forward. The prompt batch must keep the features
with their columns: a chunk after an earlier image, a second image row,
and a row past a prefix cache each read their own features. A tiny copied
qwen3_vl language model with random features; every request is compared
with the same request alone, or with its whole prompt in one forward.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import mlx.core as mx
import pytest

_HIDDEN = 64
_IMAGE = 97


def _lm():
    from gmlx._vendor.mlx_vlm.models.qwen3_vl import language as ql
    from gmlx._vendor.mlx_vlm.models.qwen3_vl.config import TextConfig

    mx.random.seed(0)
    args = TextConfig(
        model_type="qwen3_vl", num_hidden_layers=3, hidden_size=_HIDDEN,
        intermediate_size=96, num_attention_heads=4, rms_norm_eps=1e-6,
        vocab_size=100, num_key_value_heads=2, head_dim=16,
        rope_theta=10000.0, max_position_embeddings=512,
        rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]})
    config = SimpleNamespace(
        image_token_id=_IMAGE, video_token_id=98, vision_start_token_id=96,
        vision_config=SimpleNamespace(spatial_merge_size=2))
    lm = ql.LanguageModel(args, config)
    mx.eval(lm.parameters())
    return lm


def _request(lm, seed, length, spans=()):
    """Token ids and the prompt kwargs the server builds: embeddings, and
    for images at the column ``spans`` their mask and two deepstack
    layers. Image columns hold the image token."""
    marked = [any(a <= j < b for a, b in spans) for j in range(length)]
    ids = [_IMAGE if m else (seed * 7 + 3 * j) % 90 + 1
           for j, m in enumerate(marked)]
    kw = {"inputs_embeds": lm.model.embed_tokens(mx.array([ids])),
          "_apc_semantic_hash": 0}
    if spans:
        kw["visual_pos_masks"] = mx.array([marked])
        mx.random.seed(seed)
        kw["deepstack_visual_embeds"] = [
            mx.random.normal((sum(marked), _HIDDEN)) for _ in range(2)]
    return ids, kw


def _generator(lm, rows, step=None, apc=None):
    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    return ar.BatchGenerator(
        lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
        completion_batch_size=8, prefill_batch_size=rows,
        prefill_step_size=step, apc_manager=apc)


def _serve(gen, requests, steps=5):
    uids = list(gen.insert([r[0] for r in requests], [steps] * len(requests),
                           prompt_kwargs=[dict(r[1]) for r in requests]))
    out = {u: [] for u in uids}
    for _ in range(100):
        if not gen.has_work:
            break
        _p, resp = gen.next()
        for r in resp:
            out[r.uid].append(int(r.token))
    return [out[u] for u in uids]


def _alone(lm, request, step=None):
    gen = _generator(lm, 1, step)
    try:
        return _serve(gen, [request])[0]
    finally:
        gen.close()


def _whole(lm, request, steps=5):
    """The whole prompt in one forward, then greedy decode."""
    from gmlx._vendor.mlx_vlm.models.cache import make_prompt_cache

    ids, kw = request
    cache = make_prompt_cache(lm)
    logits = lm(mx.array([ids]), cache=cache,
                **{k: v for k, v in kw.items() if not k.startswith("_")}).logits
    out = []
    for _ in range(steps):
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
        logits = lm(mx.array([[tok]]), cache=cache).logits
    return out


@pytest.mark.parametrize("step", [8, 13])
def test_a_chunk_after_an_image_adds_its_own_features(step):
    """Two images, at columns 4..12 and 20..30, and chunks of 8 or 13. A
    chunk took the features from the first image token on, so the
    second chunk added the first image's features to the second's
    tokens."""
    lm = _lm()
    request = _request(lm, 1, 40, spans=[(4, 12), (20, 30)])
    assert _alone(lm, request, step) == _whole(lm, request)


_ROWS = {
    "two-images": [(1, 40, [(10, 30)]), (2, 34, [(5, 20)])],
    "text-then-image": [(3, 36), (2, 34, [(5, 20)])],
    "image-then-text": [(2, 34, [(5, 20)]), (3, 36)],
}


@pytest.mark.parametrize("step", [None, 8], ids=["whole", "chunk8"])
@pytest.mark.parametrize("rows", list(_ROWS), ids=list(_ROWS))
def test_rows_in_one_prompt_batch_decode_as_each_alone(rows, step):
    """The batch took the first row's features for every row, and a text
    row has no mask, so the image row's mask fell on the text row."""
    lm = _lm()
    requests = [_request(lm, *spec) for spec in _ROWS[rows]]
    alone = [_alone(lm, r) for r in requests]
    gen = _generator(lm, len(requests), step)
    try:
        assert _serve(gen, requests) == alone
    finally:
        gen.close()


def test_a_row_past_a_prefix_cache_reads_no_prefix_features():
    """A prefix cache holds the first turn, image included, so the second
    turn prefills its text alone, in one prompt batch with a cold image
    row. The batch handed the warm row's prefix features to both."""
    from gmlx._vendor.mlx_vlm import apc as _apc

    lm = _lm()
    first = _request(lm, 1, 40, spans=[(10, 30)])
    second = _request(lm, 1, 52, spans=[(10, 30)])
    assert second[0][:40] == first[0]
    cold = _request(lm, 2, 34, spans=[(5, 20)])
    want = [_alone(lm, second), _alone(lm, cold)]

    manager = _apc.from_env(overrides={
        "enabled": True, "disk_enabled": False, "block_size": 8,
        "num_blocks": 64})
    gen = _generator(lm, 2, apc=manager)
    try:
        _serve(gen, [first])
        got = _serve(gen, [second, cold])
        hits = manager.stats_snapshot()
    finally:
        gen.close()
    assert hits["lookups_hit"] >= 1
    assert got == want
