"""longcat_flash_sparse (the copied mlx-vlm model) in the serve's decode batch."""
from __future__ import annotations

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from gmlx._vendor.mlx_vlm.models.longcat_flash_sparse.config import ModelConfig
from gmlx._vendor.mlx_vlm.models.longcat_flash_sparse.language import LanguageModel


class _LM(LanguageModel):
    def input_embeds(self, ids):
        m = self.model
        if m.use_ngram:
            return m.ngram_embeddings.word_embeddings(ids)
        return m.embed_tokens(ids)


def _tiny_model(ngram):
    # The sparse indexer keeps 6 keys, two sink tokens and a local window
    # of 3 always among them; the prompts run past the 6.
    cfg = ModelConfig(
        hidden_size=64, ffn_hidden_size=64, expert_ffn_hidden_size=16,
        moe_topk=2, n_routed_experts=4, num_layers=2, vocab_size=97,
        num_attention_heads=2, kv_lora_rank=16, q_lora_rank=32,
        qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8,
        index_n_heads=2, index_head_dim=16, index_topk=6,
        index_init_tokens=2, index_local_tokens=3,
        oe_vocab_size_ratio=2 if ngram else 0)
    lm = _LM(cfg)
    mx.random.seed(0)
    # A checkpoint's weights are bf16 on the GPU; the CPU keeps float32.
    dt = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
    lm.update(tree_unflatten([
        (k, (mx.random.normal(v.shape) * 0.2).astype(dt))
        for k, v in tree_flatten(lm.parameters())]))
    mx.eval(lm.parameters())
    return lm


@pytest.mark.parametrize("ngram", [False, True])
def test_a_batched_request_decodes_as_it_does_alone(monkeypatch, ngram):
    # A decode batch's offset is an mx.array per row: the indexer's forced
    # sink and local keys took it as one position, failed to broadcast at
    # the first batched step, and read the offset after the update and the
    # columns without the rows' left padding. Each row now forces its own.
    from helpers import batched_gap

    lm = _tiny_model(ngram)
    a = [(7 * i + 3) % 90 + 3 for i in range(20)]
    b = [(5 * i + 11) % 90 + 3 for i in range(9)]
    gaps, widest = batched_gap(monkeypatch, lm, [a, b], 8)
    assert widest == 2
    assert max(gaps) < 1e-4, gaps
