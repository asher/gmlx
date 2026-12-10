"""limite (the copied mlx-vlm model) in the serve's decode batch."""
from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from gmlx._vendor.mlx_vlm.models.limite.config import ModelConfig
from gmlx._vendor.mlx_vlm.models.limite.language import LanguageModel


class _LM(LanguageModel):
    def input_embeds(self, ids):
        return self.model.embed_tokens(ids)


def _tiny_model():
    # Sliding layers of window 6 and a global one, value embeddings and
    # XSA: the prompts run past the window.
    cfg = ModelConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=97, attn_gate_channels=8, ve_dim=16, ve_gate_channels=4,
        ve_stored_heads=2, ve_layers=[1], xsa_layers=[2], global_layers=[3],
        sliding_window=6, rope_n_pairs=4, mudd=False, mudd_tap_idx={},
        mudd_layers=[],
        # The head is a * sigmoid((x + b) / c); a of 0 makes every logit 0.
        softcap_logits={"kind": "sigmoid", "a": 30.0, "b": 0.0, "c": 4.0})
    lm = _LM(cfg)
    mx.random.seed(0)
    # A checkpoint's weights are bf16 on the GPU; the CPU keeps float32.
    dt = mx.float32 if mx.default_device() == mx.cpu else mx.bfloat16
    lm.update(tree_unflatten([
        (k, (mx.random.normal(v.shape) * 0.2).astype(dt))
        for k, v in tree_flatten(lm.parameters())]))
    mx.eval(lm.parameters())
    return lm


def test_a_batched_request_decodes_as_it_does_alone(monkeypatch):
    # A decode batch's offset is an mx.array per row: the model's positions
    # and the attention mask took it to mx.arange and failed at the first
    # batched step, and the mask ignored the rows' left padding. Each row
    # now takes its own positions and its own causal window.
    from helpers import batched_gap

    lm = _tiny_model()
    a = [(7 * i + 3) % 90 + 3 for i in range(20)]
    b = [(5 * i + 11) % 90 + 3 for i in range(9)]
    gaps, widest = batched_gap(monkeypatch, lm, [a, b], 8)
    assert widest == 2
    assert max(gaps) < 1e-4, gaps
