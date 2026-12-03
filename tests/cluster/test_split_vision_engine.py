"""The serve engine over a split that keeps its vision: rows with and
without an image in one batch, left padded, a row that joins while the
others decode and rows that end early, give the whole model's tokens,
log probabilities and top log probabilities. CPU only: the link is
loopback and every GGUF is minted for the test."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
from gmlx.load.vlm import load_vlm_model
from split_macs import Mac, Spec, pair_both, wont_fit
from test_loader_api import _keep_vlm_render_bindings
from test_qwen3vl import _MARKERS, _tower_inputs
from test_split_vision import _qwen3vl

pytestmark = pytest.mark.host_gb(64)

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")


@pytest.fixture
def serve_env(monkeypatch):
    """The loader's installs, then the server's, with chunk sizes taken
    as given."""
    import gmlx.spec.mtp_prefill as mtp_prefill
    from gmlx.cache.apc_media import install_causal_serve_media, install_media_token_ids
    from gmlx.cache.media_salt import install_media_salt
    from gmlx.gen import media_spans

    monkeypatch.setenv("GMLX_PREFILL_MIN_TAIL", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    mtp_prefill.install_full_prompt_mtp_prefill()
    media_spans.install_span_aware_prompt_step()
    install_media_token_ids()
    install_media_salt()
    install_causal_serve_media()


def _rows(container):
    """An image row and a text row to start, and an image row that joins:
    each ``(ids, prompt kwargs)`` as the server builds them."""
    from test_media_salt import serve_request

    pixels, grid = _tower_inputs()
    vs, pad, ve = (_MARKERS.index(t) for t in ("<|vision_start|>", "<|image_pad|>",
                                               "<|vision_end|>"))
    img = [vs] + [pad] * 6 + [ve]

    def req(ids, with_image):
        raw = {"input_ids": mx.array([ids])}
        if with_image:
            raw.update(pixel_values=pixels, image_grid_thw=grid)
        return ids, serve_request(container, raw)[1]
    first = [req([10 + i % 40 for i in range(5)] + img + [60 + i % 30 for i in range(20)],
                 True),
             req([70 + i % 50 for i in range(12)], False)]
    return first, [req([20, 21, 22] + img + [30, 31, 32], True)]


def _engine(lm, first, late):
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            completion_batch_size=8, top_logprobs_k=8)
    out: dict = {}
    try:
        uids = list(gen.insert([r[0] for r in first], [6, 2],
                               prompt_kwargs=[r[1] for r in first]))
        steps, joined = 0, False
        while gen.has_work or not joined:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append(
                    (int(r.token), r.token_logprob, tuple(r.top_logprobs or ())))
            steps += 1
            if not joined and steps >= 3:
                uids += list(gen.insert([r[0] for r in late], [5],
                                        prompt_kwargs=[r[1] for r in late]))
                joined = True
            assert steps < 200
    finally:
        gen.close()
    return [out.get(u, []) for u in uids]


@pytest.mark.parametrize("step", [None, "4"], ids=["whole-prefill", "chunks-of-4"])
def test_a_batch_over_a_vision_split_runs_as_over_the_whole_model(
        make_node, tmp_path, monkeypatch, serve_env, step):
    if step:
        monkeypatch.setenv("PREFILL_STEP_SIZE", step)
    _keep_vlm_render_bindings(monkeypatch)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    alpha, beta = Mac(a, [str(tmp_path / "models")]), Mac(b, [str(tmp_path / "models")])
    wont_fit(monkeypatch, alpha)
    try:
        text, mmproj, *_ = _qwen3vl(tmp_path)
        entry = alpha.acquire(text, Spec(mmproj=mmproj, mmproj_paired=True))
        assert entry.split is not None
        container = alpha.loads[-1].model
        whole, _cfg, _proc = load_vlm_model(text, mmproj)
        want = _engine(whole.language_model, *_rows(whole))
        got = _engine(container.language_model, *_rows(container))
        assert [len(r) for r in want] == [6, 2, 5]
        assert got == want
    finally:
        alpha.close()
        beta.close()
