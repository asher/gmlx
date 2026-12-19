#!/usr/bin/env python3
"""Config synthesis: per-arch field correctness, real mlx-lm instantiation, and
the dual-mode (GGUFReader vs decoded-dict) equality.

The instantiation tests are the strongest regression guard: a synthesized
config that's missing or mis-naming a field that mlx-lm's ``ModelArgs`` /
``Model.__init__`` needs fails here, on tiny dims, with no GPU and no model
download. Hybrid/MoE arches (gemma4, qwen35*, mistral3, nemotron) need
intricate tensor-shape fixtures to drive their derivations and are covered by
the integration tests instead.
"""

from __future__ import annotations

import math

import pytest

import mlx.core as mx  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from gmlx._vendor.mlx_lm.utils import _get_classes  # noqa: E402

from gmlx.load.config_synth import synthesize_config  # noqa: E402

VOCAB = 32


def _base_meta(arch: str) -> dict:
    """Minimal universal-field KV metadata for a tiny dense model."""
    return {
        "general.architecture": arch,
        f"{arch}.embedding_length": 64,
        f"{arch}.block_count": 2,
        f"{arch}.attention.head_count": 4,
        f"{arch}.attention.head_count_kv": 2,
        f"{arch}.feed_forward_length": 128,
        f"{arch}.context_length": 1024,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-6,
        f"{arch}.attention.key_length": 16,
        f"{arch}.rope.freq_base": 10000.0,
        "tokenizer.ggml.tokens": ["t"] * VOCAB,
    }


def _meta_for(arch: str) -> dict:
    m = _base_meta(arch)
    if arch == "gemma2":
        m[f"{arch}.attn_logit_softcapping"] = 50.0
        m[f"{arch}.final_logit_softcapping"] = 30.0
        m[f"{arch}.attention.sliding_window"] = 4096
    elif arch == "gemma3":
        m[f"{arch}.attention.sliding_window"] = 512
        m[f"{arch}.attention.sliding_window_pattern"] = 6
        # mlx-lm's gemma3 forward indexes cache[pattern-1], so the tiny model
        # needs at least `pattern` layers to exercise a real forward.
        m[f"{arch}.block_count"] = 6
    elif arch == "llama":
        m[f"{arch}.rope.dimension_count"] = 16
    elif arch == "glm4":
        # partial rotary: rotate 8 of head_dim=16 (key_length) -> factor 0.5.
        m[f"{arch}.rope.dimension_count"] = 8
    elif arch == "granite":
        # the four runtime multipliers granite.ModelArgs requires (no defaults).
        m[f"{arch}.embedding_scale"] = 12.0
        m[f"{arch}.residual_scale"] = 1.0
        m[f"{arch}.attention.scale"] = 0.015625
        m[f"{arch}.logit_scale"] = 6.0
    return m


# model_type each arch must resolve to, for the instantiation sweep.
DENSE_ARCHES = ["qwen2", "qwen3", "qwen3vl", "gemma", "gemma2", "gemma3", "phi3",
                "glm4", "llama", "seed_oss", "smollm3", "granite"]


@pytest.mark.parametrize("arch", DENSE_ARCHES)
def test_synth_config_instantiates_in_mlx_lm(arch):
    config = synthesize_config(_meta_for(arch), tensor_shapes={})
    Model, ModelArgs = _get_classes(config)
    model = Model(ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    # a tiny forward proves the synthesized dims (head_dim, kv heads, sliding
    # window, softcaps, rope) are mutually consistent end to end.
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[0] == 1 and out.shape[-1] == VOCAB


def _gemma3_without_pattern():
    m = _meta_for("gemma3")
    del m["gemma3.attention.sliding_window_pattern"]
    m["gemma3.block_count"] = 12
    return m


def _llama_with_window():
    m = _meta_for("llama")
    m["llama.attention.sliding_window"] = 64
    return m


WINDOW_METAS = {
    **{arch: (lambda arch=arch: _meta_for(arch)) for arch in DENSE_ARCHES},
    "gemma3 without a pattern key": _gemma3_without_pattern,
    "llama with a sliding window": _llama_with_window,
}


@pytest.mark.parametrize("name", sorted(WINDOW_METAS))
def test_priced_windows_are_the_caches_the_model_builds(name):
    """The boot table, the tool preflight, the prefix pool's block costs
    and the prefill budget price each layer's KV from the synth config;
    live admission reads the caches the model builds. A gemma3 GGUF with
    no sliding_window_pattern priced its full layers at the window, and
    gemma2 and a llama with a sliding window priced every layer at it,
    while the model keeps their KV to the full depth."""
    from types import SimpleNamespace

    from gmlx._vendor.mlx_lm.models.cache import make_prompt_cache
    from gmlx.serve import mem_preflight as mp

    config = synthesize_config(WINDOW_METAS[name](), tensor_shapes={})
    Model, ModelArgs = _get_classes(config)
    model = Model(ModelArgs.from_dict(config))
    priced = mp.config_geometry(config)
    built = mp.stack_geometry(SimpleNamespace(config=config),
                              make_prompt_cache(model))
    assert priced == built
    if name == "gemma3 without a pattern key":
        assert config["sliding_window_pattern"] == 6
        assert [g.window for g in priced] == ([512] * 5 + [None]) * 2


def test_qwen2_universal_fields():
    c = synthesize_config(_meta_for("qwen2"), tensor_shapes={})
    assert c["model_type"] == "qwen2"
    assert c["hidden_size"] == 64
    assert c["num_hidden_layers"] == 2
    assert c["num_attention_heads"] == 4
    assert c["num_key_value_heads"] == 2
    assert c["intermediate_size"] == 128
    assert c["head_dim"] == 16
    assert c["vocab_size"] == VOCAB
    # no output.weight in the (empty) inventory => tied.
    assert c["tie_word_embeddings"] is True


def test_untied_when_output_weight_present():
    c = synthesize_config(_meta_for("qwen2"),
                          tensor_shapes={"output.weight": [64, VOCAB]})
    assert c["tie_word_embeddings"] is False


def test_header_scan_vocab_is_the_token_count(tmp_path):
    # A header scan seeks past a token array over its limit. The header-only
    # synth (tool preflight, APC block size, serve capacity) then takes the
    # token_embd rows.
    from test_loader_api import _TOKENS, _mint_tiny_llama

    from gmlx.commands.tool_preflight import synth_config_from_scans
    from gmlx.load.headerscan import scan_gguf

    p = str(tmp_path / "tiny-llama.gguf")
    _mint_tiny_llama(p)
    scan = scan_gguf(p, include_tensors=True, array_limit=8)
    assert scan.skipped["tokenizer.ggml.tokens"] == len(_TOKENS)
    assert synth_config_from_scans([scan])["vocab_size"] == len(_TOKENS)


def test_seed_oss_head_dim_from_key_length():
    # Seed-OSS head_dim rides in GGUF as attention.key_length and is *not*
    # hidden//heads on the real model; the synth must surface the key_length value
    # (16 in the base meta), not derive 64//4=16-by-coincidence - so use a
    # key_length that differs from hidden//heads to pin the source.
    m = _base_meta("seed_oss")
    m["seed_oss.attention.key_length"] = 24
    c = synthesize_config(m, tensor_shapes={})
    assert c["model_type"] == "seed_oss"
    assert c["head_dim"] == 24
    # no rope scaling KV => no rope_scaling key.
    assert "rope_scaling" not in c


def test_seed_oss_head_dim_fallback_without_key_length():
    m = _base_meta("seed_oss")
    del m["seed_oss.attention.key_length"]
    c = synthesize_config(m, tensor_shapes={})
    assert c["head_dim"] == 64 // 4  # hidden//heads fallback


def test_seed_oss_attention_bias_from_tensor_presence():
    # Seed-OSS-36B carries q/k/v biases but no output bias; GGUF has no KV
    # flag for them, so both flags derive from tensor presence. Without the
    # flags the mlx-lm class builds bias-less Linears and strict-load fails
    # (or, pre-remap-fix, the bias overwrote the quant weight slot).
    m = _base_meta("seed_oss")
    c = synthesize_config(m, tensor_shapes={"blk.0.attn_q.bias": [16]})
    assert c["attention_bias"] is True
    assert c["attention_out_bias"] is False
    c = synthesize_config(m, tensor_shapes={})
    assert c["attention_bias"] is False
    assert c["attention_out_bias"] is False


def test_smollm3_nope_default_interval_4():
    # llama.cpp hardcodes n_no_rope_layer_step=4 (no GGUF KV); mlx-lm's default
    # no_rope_layer_interval=4 + formula must match: use_rope = (i+1)%4 != 0, so
    # over 4 layers only the last (index 3) is NoPE.
    m = _base_meta("smollm3")
    m["smollm3.block_count"] = 4
    c = synthesize_config(m, tensor_shapes={})
    assert c["model_type"] == "smollm3"
    _Model, ModelArgs = _get_classes(c)
    args = ModelArgs.from_dict(c)
    assert args.no_rope_layers == [1, 1, 1, 0]


def test_smollm3_nope_interval_override():
    m = _base_meta("smollm3")
    m["smollm3.block_count"] = 4
    m["smollm3.attention.n_no_rope_layer_step"] = 2
    c = synthesize_config(m, tensor_shapes={})
    assert c["no_rope_layer_interval"] == 2
    _Model, ModelArgs = _get_classes(c)
    args = ModelArgs.from_dict(c)
    assert args.no_rope_layers == [1, 0, 1, 0]


def test_granite_multipliers_and_bias_inference():
    # The four runtime multipliers must reach the config exactly (mlx-lm applies
    # them at runtime; a wrong/missing value silently mis-scales the model).
    c = synthesize_config(_meta_for("granite"), tensor_shapes={})
    assert c["model_type"] == "granite"
    assert c["embedding_multiplier"] == 12.0
    assert c["residual_multiplier"] == 1.0
    assert c["attention_multiplier"] == 0.015625
    assert c["logits_scaling"] == 6.0
    assert c["attention_bias"] is False and c["mlp_bias"] is False
    # bias inferred from tensor presence
    c2 = synthesize_config(_meta_for("granite"),
                           tensor_shapes={"blk.0.attn_q.bias": [64]})
    assert c2["attention_bias"] is True


def test_granite_missing_multiplier_raises():
    m = _meta_for("granite")
    del m["granite.logit_scale"]
    with pytest.raises(ValueError, match="logit_scale"):
        synthesize_config(m, tensor_shapes={})


def test_gemma2_specific_fields():
    c = synthesize_config(_meta_for("gemma2"), tensor_shapes={})
    # query_pre_attn_scalar == head_dim for non-27B sizes (27B uses hidden//heads).
    assert c["query_pre_attn_scalar"] == c["head_dim"] == 16
    assert c["attn_logit_softcapping"] == 50.0
    assert c["final_logit_softcapping"] == 30.0
    # The model attends in full on every layer, so the header's window
    # stays out of the config the memory pricing reads.
    assert "sliding_window" not in c


def _meta_gemma_size(arch: str, *, hidden, heads, kv_heads, head_dim, layers):
    """Real published gemma-2/3 geometry over the base meta (query_pre_attn_scalar
    is derived from these dims, so the tiny defaults won't do)."""
    m = _meta_for(arch)
    m[f"{arch}.embedding_length"] = hidden
    m[f"{arch}.attention.head_count"] = heads
    m[f"{arch}.attention.head_count_kv"] = kv_heads
    m[f"{arch}.attention.key_length"] = head_dim
    m[f"{arch}.block_count"] = layers
    return m


def test_gemma2_27b_query_pre_attn_scalar_is_hidden_over_heads():
    # gemma-2-27b: 46 layers, hidden 4608 / 32 heads = 144 != head_dim 128
    # (gemma_pytorch get_config_for_27b; llama.cpp gemma2.cpp LLM_TYPE_27B).
    m = _meta_gemma_size("gemma2", hidden=4608, heads=32, kv_heads=16,
                         head_dim=128, layers=46)
    c = synthesize_config(m, tensor_shapes={})
    assert c["query_pre_attn_scalar"] == 144
    assert c["head_dim"] == 128


def test_gemma3_27b_query_pre_attn_scalar_is_hidden_over_heads():
    # gemma-3-27b: 62 layers, hidden 5376 / 32 heads = 168 != head_dim 128
    # (gemma_pytorch get_config_for_27b_v3; llama.cpp gemma3.cpp LLM_TYPE_27B).
    m = _meta_gemma_size("gemma3", hidden=5376, heads=32, kv_heads=16,
                         head_dim=128, layers=62)
    c = synthesize_config(m, tensor_shapes={})
    assert c["query_pre_attn_scalar"] == 168
    assert c["head_dim"] == 128


def test_gemma3_12b_query_pre_attn_scalar_stays_head_dim():
    # gemma-3-12b: 48 layers, head_dim 256 (hidden 3840 / 16 heads = 240 must
    # NOT be used - only the 27B scales by hidden//heads).
    m = _meta_gemma_size("gemma3", hidden=3840, heads=16, kv_heads=8,
                         head_dim=256, layers=48)
    c = synthesize_config(m, tensor_shapes={})
    assert c["query_pre_attn_scalar"] == 256


def _meta_gemma_embedding() -> dict:
    """EmbeddingGemma metadata: the gemma3 backbone fields plus the two
    encoder-specific keys (pooling type + bidirectional attention)."""
    a = "gemma-embedding"
    m = _base_meta(a)
    m[f"{a}.attention.sliding_window"] = 512
    m[f"{a}.attention.sliding_window_pattern"] = 6
    m[f"{a}.block_count"] = 6
    m[f"{a}.pooling_type"] = 1            # MEAN
    m[f"{a}.attention.causal"] = False    # bidirectional sentence encoder
    return m


def test_gemma_embedding_synth_fields_and_pooling():
    c = synthesize_config(_meta_gemma_embedding(), tensor_shapes={})
    assert c["model_type"] == "gemma_embedding"     # distinct from the decoder tag
    # backbone fields come straight from the reused gemma3 synth.
    assert c["hidden_size"] == 64
    assert c["num_hidden_layers"] == 6
    assert c["sliding_window"] == 512
    # encoder-specific fields surfaced from the embedding metadata.
    assert c["pooling_type"] == 1
    assert c["attention_causal"] is False


def test_gemma_embedding_synth_omits_absent_encoder_fields():
    m = _meta_gemma_embedding()
    del m["gemma-embedding.pooling_type"]
    del m["gemma-embedding.attention.causal"]
    c = synthesize_config(m, tensor_shapes={})
    assert "pooling_type" not in c
    assert "attention_causal" not in c


def test_gemma_embedding_synth_builds_the_gmlx_encoder():
    # The strongest guard: the synthesized config must instantiate the gmlx
    # encoder and run a tiny forward (dims mutually consistent), mirroring
    # the loader's build_model gemma_embedding branch.
    from gmlx.models.embedders import gemma_embedding as ge

    c = synthesize_config(_meta_gemma_embedding(), tensor_shapes={})
    model = ge.Model(ge.ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]), attention_mask=mx.ones((1, 3)))
    mx.eval(out.text_embeds)
    assert out.text_embeds.shape == (1, c["hidden_size"])
    assert len(model.dense) == 2                    # the 2-layer projection head


def test_gemma_embedding_synth_dense_dims_from_shapes_or_keys():
    # GGUF shapes are [in, out]: dense_2 widens the pooled vector to 4x,
    # dense_3 narrows it back. The feat_out keys give the same widths when
    # the shapes are absent.
    shapes = {"dense_2.weight": (64, 256), "dense_3.weight": (256, 64)}
    c = synthesize_config(_meta_gemma_embedding(), tensor_shapes=shapes)
    assert c["dense_dims"] == [256, 64]
    m = _meta_gemma_embedding()
    m["gemma-embedding.dense_2_feat_out"] = 128
    m["gemma-embedding.dense_3_feat_out"] = 32
    c = synthesize_config(m, tensor_shapes={})
    assert c["dense_dims"] == [128, 32]
    assert "dense_dims" not in synthesize_config(
        _meta_gemma_embedding(), tensor_shapes={})


def _meta_gemma4_size(arch: str, *, layers, hidden, experts) -> dict:
    """Gemma-4 metadata at a published checkpoint's layer count, width and
    expert count, over tiny attention dims. Layer 5 is the first full one."""
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = layers
    m[f"{arch}.embedding_length"] = hidden
    m[f"{arch}.attention.key_length_swa"] = 16
    m[f"{arch}.attention.shared_kv_layers"] = 0
    m[f"{arch}.attention.sliding_window"] = 512
    m[f"{arch}.attention.sliding_window_pattern"] = [
        i % 6 != 5 for i in range(layers)]
    if experts is not None:
        m[f"{arch}.expert_count"] = experts
        m[f"{arch}.expert_used_count"] = 8
        m[f"{arch}.expert_feed_forward_length"] = 64
    return m


_GEMMA4_SIZES = [
    # projector, layers, width, experts, HF use_bidirectional_attention
    ("gemma4v", 30, 2816, 128, "vision"),    # 26B-A4B
    ("gemma4v", 60, 5376, None, "vision"),   # 31B
    ("gemma4v", 35, 1536, None, None),       # E2B
    ("gemma4v", 42, 2560, None, None),       # E4B
    ("gemma4uv", 48, 3840, None, "vision"),  # 12B
    ("gemma4v", 30, 2048, None, "vision"),   # a gemma4v model at a new width
]


@pytest.mark.parametrize("proj, layers, hidden, experts, want", _GEMMA4_SIZES)
def test_gemma4_image_attention_follows_the_projector_and_width(
        proj, layers, hidden, experts, want):
    # The VLM load sets use_bidirectional_attention as llama.cpp's mtmd
    # does, which matches each published checkpoint's HF config.json.
    from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig as Gemma4Text
    from gmlx._vendor.mlx_vlm.models.gemma4_unified.config import TextConfig as UnifiedText

    from gmlx.load.vlm import resolve_vlm_model_type, synthesize_vlm_config

    m = _meta_gemma4_size("gemma4", layers=layers, hidden=hidden,
                          experts=experts)
    clip = {
        "clip.vision.projector_type": proj,
        "clip.vision.block_count": 1,
        "clip.vision.embedding_length": 32,
        "clip.vision.feed_forward_length": 64,
        "clip.vision.attention.head_count": 2,
        "clip.vision.patch_size": 16,
        "clip.vision.image_size": 224,
    }
    model_type = resolve_vlm_model_type("gemma4", clip)
    cfg = synthesize_vlm_config(model_type, m,
                                {"blk.5.attn_v.weight": [16, 64]}, clip)
    text = {"gemma4": Gemma4Text, "gemma4_unified": UnifiedText}[model_type]
    built = text.from_dict(cfg["text_config"])
    assert built.use_bidirectional_attention == want


@pytest.mark.parametrize("proj, layers, hidden, experts, want", _GEMMA4_SIZES)
def test_gemma4_text_only_load_sets_no_image_attention(
        proj, layers, hidden, experts, want):
    m = _meta_gemma4_size("gemma4", layers=layers, hidden=hidden,
                          experts=experts)
    c = synthesize_config(m, tensor_shapes={"blk.5.attn_v.weight": [16, 64]})
    assert "use_bidirectional_attention" not in c


def test_diffusion_gemma_image_attention_is_its_text_config_default():
    # DiffusionGemma shares the Gemma-4 synth, which sets no key. The
    # TextConfig it loads defaults to "vision".
    from gmlx._vendor.mlx_vlm.models.diffusion_gemma.config import TextConfig

    m = _meta_gemma4_size("diffusion-gemma", layers=30, hidden=2816,
                          experts=128)
    c = synthesize_config(m, tensor_shapes={"blk.5.attn_v.weight": [16, 64]})
    assert "use_bidirectional_attention" not in c["text_config"]
    built = TextConfig.from_dict(c["text_config"])
    assert built.use_bidirectional_attention == "vision"


def test_glm4_partial_rotary_and_attention_bias():
    m = _meta_for("glm4")
    # attention_bias is inferred from the presence of a q-proj bias tensor.
    c = synthesize_config(m, tensor_shapes={"blk.0.attn_q.bias": [64]})
    assert c["model_type"] == "glm4"
    assert c["partial_rotary_factor"] == 0.5   # rope.dimension_count 8 / head_dim 16
    assert c["attention_bias"] is True
    c2 = synthesize_config(m, tensor_shapes={})
    assert c2["attention_bias"] is False


def test_qwen3moe_synth_instantiates():
    m = _base_meta("qwen3moe")
    m["qwen3moe.expert_count"] = 4
    m["qwen3moe.expert_used_count"] = 2
    m["qwen3moe.expert_feed_forward_length"] = 64
    c = synthesize_config(m, tensor_shapes={})
    assert c["model_type"] == "qwen3_moe"
    assert c["num_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 64
    assert c["decoder_sparse_step"] == 1 and c["mlp_only_layers"] == []
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_qwen2moe_synth_instantiates():
    # The public Qwen1.5-MoE GGUFs omit expert_feed_forward_length, so
    # moe_intermediate_size is derived from the stacked ffn_gate_exps shape
    # ([hidden, moe_intermediate, n_experts]); shared_expert_intermediate_size
    # falls back to feed_forward_length. Exercise both derivations here.
    m = _base_meta("qwen2moe")
    m["qwen2moe.expert_count"] = 4
    m["qwen2moe.expert_used_count"] = 2
    c = synthesize_config(
        m, tensor_shapes={"blk.0.ffn_gate_exps.weight": [64, 48, 4]})
    assert c["model_type"] == "qwen2_moe"
    assert c["num_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 48          # ffn_gate_exps[1]
    assert c["shared_expert_intermediate_size"] == 128  # feed_forward_length
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_qwen2moe_prefers_expert_ffn_kv_when_present():
    # If a conversion *does* write expert_feed_forward_length, trust it over the
    # tensor shape (and shared length over feed_forward_length).
    m = _base_meta("qwen2moe")
    m["qwen2moe.expert_count"] = 4
    m["qwen2moe.expert_used_count"] = 2
    m["qwen2moe.expert_feed_forward_length"] = 80
    m["qwen2moe.expert_shared_feed_forward_length"] = 96
    c = synthesize_config(
        m, tensor_shapes={"blk.0.ffn_gate_exps.weight": [64, 48, 4]})
    assert c["moe_intermediate_size"] == 80
    assert c["shared_expert_intermediate_size"] == 96


def _ernie_meta() -> dict:
    arch = "ernie4_5-moe"
    m = _base_meta(arch)
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 48
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.leading_dense_block_count"] = 1   # layer 0 dense, layer 1 MoE
    m[f"{arch}.interleave_moe_layer_step"] = 1
    return m


def test_ernie4_5_moe_synth_instantiates():
    # ERNIE-4.5-MoE: stacked routed experts (SwitchGLU) + a shared expert behind
    # `leading_dense_block_count` dense layers. With block_count=2 / start=1 the
    # tiny model has one dense decoder layer and one MoE layer, exercising both.
    c = synthesize_config(_ernie_meta(), tensor_shapes={})
    assert c["model_type"] == "ernie4_5_moe"
    assert c["moe_num_experts"] == 4 and c["moe_k"] == 2
    assert c["moe_intermediate_size"] == 48
    assert c["moe_num_shared_experts"] == 1
    assert c["moe_layer_start_index"] == 1 and c["moe_layer_interval"] == 1
    assert c["moe_gate_act"] == "softmax"      # no expert_gating_func KV => default
    assert c["use_bias"] is False              # no attn_q.bias tensor
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_ernie4_5_moe_intermediate_from_stacked_tensor():
    # Without expert_feed_forward_length, moe_intermediate_size derives from the
    # stacked ffn_gate_exps shape ([hidden, moe_intermediate, n_experts]).
    m = _ernie_meta()
    del m["ernie4_5-moe.expert_feed_forward_length"]
    c = synthesize_config(
        m, tensor_shapes={"blk.0.ffn_gate_exps.weight": [64, 40, 4]})
    assert c["moe_intermediate_size"] == 40


def test_ernie4_5_moe_sigmoid_gating():
    # expert_gating_func == 2 selects the aux-free sigmoid gate.
    m = _ernie_meta()
    m["ernie4_5-moe.expert_gating_func"] = 2
    c = synthesize_config(m, tensor_shapes={})
    assert c["moe_gate_act"] == "sigmoid" and c["moe_use_aux_free"] is True


def _minimax_meta() -> dict:
    arch = "minimax-m2"
    m = _base_meta(arch)
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 48
    m[f"{arch}.rope.dimension_count"] = 8    # partial rotary (< head_dim 16)
    return m


# untied (minimax always ships output.weight) + the full-width qk-norm present.
_MINIMAX_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_norm.weight": [64],
}


def test_minimax_synth_instantiates():
    # Every-layer fine-grained sigmoid MoE (no dense, no shared expert); the
    # expert FFN width IS intermediate_size, the router/experts nest under
    # block_sparse_moe, partial rotary, full-width qk-norm.
    c = synthesize_config(_minimax_meta(), tensor_shapes=_MINIMAX_SHAPES)
    assert c["model_type"] == "minimax"
    assert c["num_local_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["intermediate_size"] == 48        # expert FFN width (no dense layers)
    assert c["shared_intermediate_size"] == 0  # required-but-unused
    assert c["scoring_func"] == "sigmoid"
    assert c["rotary_dim"] == 8                 # partial rotary
    assert c["use_qk_norm"] is True
    assert c["tie_word_embeddings"] is False
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_minimax_head_dim_from_key_length_not_hidden_over_heads():
    # head_dim must come from attention.key_length (!= hidden//heads for
    # MiniMax-M2); the full-width qk-norm shape depends on getting it right.
    m = _minimax_meta()
    m["minimax-m2.attention.key_length"] = 32   # hidden//heads would be 16
    c = synthesize_config(m, tensor_shapes=_MINIMAX_SHAPES)
    assert c["head_dim"] == 32


def test_minimax_expert_ffn_from_stacked_tensor():
    # Without expert_feed_forward_length, the expert width (-> intermediate_size)
    # derives from the stacked ffn_gate_exps middle dim.
    m = _minimax_meta()
    del m["minimax-m2.expert_feed_forward_length"]
    shapes = dict(_MINIMAX_SHAPES)
    shapes["blk.0.ffn_gate_exps.weight"] = [64, 40, 4]
    c = synthesize_config(m, tensor_shapes=shapes)
    assert c["intermediate_size"] == 40


def test_minimax_qk_norm_flag_from_tensor_presence():
    # use_qk_norm follows whether the GGUF carries attn_q_norm.
    c = synthesize_config(_minimax_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})
    assert c["use_qk_norm"] is False


def _minimax_m3_meta() -> dict:
    arch = "minimax-m3"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 3                  # 1 dense + 2 MoE
    m[f"{arch}.leading_dense_block_count"] = 1
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 48
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.expert_weights_scale"] = 2.0
    m[f"{arch}.rope.dimension_count"] = 8         # partial rotary (< head_dim 16)
    return m


# untied + per-head qk-norm ([head_dim]) + a shared expert on the first MoE
# layer (its width has no GGUF KV - read off the tensor shape).
_MINIMAX_M3_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_norm.weight": [16],
    "blk.1.ffn_gate_shexp.weight": [64, 24],
}


def test_minimax_m3_synth_instantiates():
    # DeepSeek-V3-shaped MoE on the M2 GQA base: leading dense layers, shared
    # expert, sigmoid + correction bias, routed scaling; SwiGLU-OAI activation.
    # The model class is the gmlx-vendored mlx-lm PR #1401 module,
    # registered into mlx_lm.models exactly as the loader does it.
    import gmlx.models.minimax_m3 as minimax_m3_model
    minimax_m3_model.ensure_registered()

    c = synthesize_config(_minimax_m3_meta(), tensor_shapes=_MINIMAX_M3_SHAPES)
    assert c["model_type"] == "minimax_m3"
    assert c["num_local_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["intermediate_size"] == 48           # expert FFN width
    assert c["dense_intermediate_size"] == 128    # the arch feed_forward_length
    assert c["shared_intermediate_size"] == 24    # from the shexp tensor shape
    assert c["scoring_func"] == "sigmoid"
    assert c["routed_scaling_factor"] == 2.0
    assert c["mlp_layer_types"] == ["dense", "sparse", "sparse"]
    assert c["rotary_dim"] == 8
    assert c["use_qk_norm"] is True
    assert c["tie_word_embeddings"] is False
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB
    # The dispatch list must have built 1 dense + 2 MoE layers.
    assert hasattr(model.model.layers[0], "mlp")
    assert hasattr(model.model.layers[1], "block_sparse_moe")


def test_minimax_m3_head_dim_from_key_length_not_hidden_over_heads():
    m = _minimax_m3_meta()
    m["minimax-m3.attention.key_length"] = 32   # hidden//heads would be 16
    c = synthesize_config(m, tensor_shapes=_MINIMAX_M3_SHAPES)
    assert c["head_dim"] == 32


def test_minimax_m3_shared_expert_width_required_when_declared():
    # expert_shared_count > 0 with no shexp tensor to size it must fail loudly.
    with pytest.raises(ValueError, match="ffn_gate_shexp"):
        synthesize_config(_minimax_m3_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})


def test_minimax_m3_all_sparse_without_leading_dense_kv():
    # leading_dense_block_count absent -> every layer is MoE.
    m = _minimax_m3_meta()
    del m["minimax-m3.leading_dense_block_count"]
    c = synthesize_config(m, tensor_shapes=_MINIMAX_M3_SHAPES)
    assert c["mlp_layer_types"] == ["sparse"] * 3


def _hunyuan_meta() -> dict:
    arch = "hunyuan-moe"
    m = _base_meta(arch)
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 48
    m[f"{arch}.expert_shared_feed_forward_length"] = 32
    return m


# Per-head qk-norm (head_dim=16) + shared expert present; tied output (Hunyuan
# ties - no output.weight, and mlx-lm always uses embed_tokens.as_linear).
_HUNYUAN_SHAPES = {
    "blk.0.attn_q_norm.weight": [16],
    "blk.0.ffn_gate_shexp.weight": [64, 32],
}


def test_hunyuan_synth_instantiates():
    c = synthesize_config(_hunyuan_meta(), tensor_shapes=_HUNYUAN_SHAPES)
    assert c["model_type"] == "hunyuan"
    assert c["num_experts"] == 4 and c["moe_topk"] == 2
    assert c["moe_intermediate_size"] == 48     # routed-expert FFN width
    assert c["intermediate_size"] == 32         # shared width (num_shared = 1)
    assert c["num_shared_expert"] == 1
    assert c["use_mixed_mlp_moe"] is True
    assert c["use_qk_norm"] is True
    assert c["attention_bias"] is False
    assert c["use_cla"] is False
    assert c["rope_scaling"]["alpha"] == 1.0
    assert {"factor", "type"} <= set(c["rope_scaling"])  # __post_init__ requires
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_hunyuan_rope_alpha_override_from_gguf():
    # A GGUF that carries an explicit NTK alpha overrides the 1.0 default.
    m = _hunyuan_meta()
    m["hunyuan-moe.rope.scaling.alpha"] = 1000.0
    c = synthesize_config(m, tensor_shapes=_HUNYUAN_SHAPES)
    assert c["rope_scaling"]["alpha"] == 1000.0


def test_hunyuan_shared_width_from_tensor_when_kv_absent():
    # Without expert_shared_feed_forward_length, the shared width (->
    # intermediate_size) derives from the ffn_gate_shexp tensor's middle dim.
    m = _hunyuan_meta()
    del m["hunyuan-moe.expert_shared_feed_forward_length"]
    c = synthesize_config(m, tensor_shapes=_HUNYUAN_SHAPES)
    assert c["intermediate_size"] == 32


def _hy_v3_meta() -> dict:
    arch = "hy_v3"
    m = _base_meta(arch)
    # 3 trunk layers + 1 NextN/MTP block appended past the trunk.
    m[f"{arch}.block_count"] = 4
    m[f"{arch}.nextn_predict_layers"] = 1
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 48
    m[f"{arch}.expert_shared_feed_forward_length"] = 48   # 1 shared expert
    m[f"{arch}.expert_weights_scale"] = 2.826
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_gating_func"] = 2                   # sigmoid
    return m


# Layer 0 dense (no router tensor), layers 1-2 MoE, block 3 = the MTP block
# (also MoE - it must not end the leading-dense derivation early). Untied
# output head; per-head qk-norm; suffix-less expert bias (Hy3 wire quirk).
_HY_V3_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_norm.weight": [16],
    "blk.1.ffn_gate_inp.weight": [64, 4],
    "blk.1.exp_probs_b": [4],
    "blk.2.ffn_gate_inp.weight": [64, 4],
    "blk.2.exp_probs_b": [4],
    "blk.3.ffn_gate_inp.weight": [64, 4],
    "blk.3.exp_probs_b": [4],
}


def test_hy_v3_synth_instantiates():
    # Sigmoid-gated MoE + selection-only expert bias + ungated shared expert
    # behind one leading dense layer; NextN block excluded from the trunk.
    # The model class is the gmlx-vendored mlx-lm PR #1485 module, which
    # the vendored loader resolves through gmlx.models.owned.

    c = synthesize_config(_hy_v3_meta(), tensor_shapes=_HY_V3_SHAPES)
    assert c["model_type"] == "hy_v3"
    assert c["num_hidden_layers"] == 3            # block_count 4 - nextn 1
    assert c["num_nextn_predict_layers"] == 1
    assert c["num_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["expert_hidden_dim"] == 48           # routed-expert FFN width
    assert c["intermediate_size"] == 128          # dense-layer width
    assert c["num_shared_experts"] == 1
    assert c["first_k_dense_replace"] == 1        # from tensor presence
    assert c["router_scaling_factor"] == 2.826
    assert c["route_norm"] is True
    assert c["moe_router_use_sigmoid"] is True
    assert c["moe_router_enable_expert_bias"] is True
    assert c["qk_norm"] is True
    assert c["head_dim"] == 16                    # from key_length, not h//heads
    assert c["tie_word_embeddings"] is False
    assert c["enable_lm_head_fp32"] is False      # pinned off (parity oracle)
    assert c["rope_parameters"] == {"rope_theta": 10000.0,
                                    "rope_type": "default"}
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB
    # Layer 0 dense MLP, layer 1 MoE (router + switch_mlp + shared_mlp).
    assert hasattr(model.model.layers[0].mlp, "gate_proj")
    assert hasattr(model.model.layers[1].mlp, "switch_mlp")
    assert hasattr(model.model.layers[1].mlp, "router")
    assert model.model.layers[1].mlp.shared_mlp is not None


def test_hy_v3_sanitize_strips_nextn_block():
    c = synthesize_config(_hy_v3_meta(), tensor_shapes=_HY_V3_SHAPES)
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    weights = {
        "model.layers.2.self_attn.q_proj.weight": mx.zeros((64, 64)),
        "model.layers.3.self_attn.q_proj.weight": mx.zeros((64, 64)),
        "model.layers.3.nextn.eh_proj.weight": mx.zeros((64, 128)),
    }
    out = model.sanitize(weights)
    assert "model.layers.2.self_attn.q_proj.weight" in out
    assert not any(k.startswith("model.layers.3.") for k in out)


def test_hy_v3_head_dim_required():
    m = _hy_v3_meta()
    del m["hy_v3.attention.key_length"]
    with pytest.raises(ValueError, match="key_length"):
        synthesize_config(m, tensor_shapes=_HY_V3_SHAPES)


def test_hy_v3_yarn_rope_scaling_translated():
    # Long-context (1M) conversions may carry yarn scaling in the KV.
    m = _hy_v3_meta()
    m["hy_v3.rope.scaling.type"] = "yarn"
    m["hy_v3.rope.scaling.factor"] = 4.0
    m["hy_v3.rope.scaling.original_context_length"] = 262144
    c = synthesize_config(m, tensor_shapes=_HY_V3_SHAPES)
    assert c["rope_parameters"] == {
        "rope_theta": 10000.0,
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
    }


def test_hy_v3_no_shared_expert_when_absent():
    m = _hy_v3_meta()
    del m["hy_v3.expert_shared_feed_forward_length"]
    c = synthesize_config(m, tensor_shapes=_HY_V3_SHAPES)
    assert c["num_shared_experts"] == 0


def _kimi_k3_meta() -> dict:
    arch = "kimi-k3"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 4
    # Per-layer schedule: 0 marks a KDA layer (layers 0,2), else MLA (1,3).
    m[f"{arch}.attention.head_count_kv"] = [0, 1, 0, 1]
    m[f"{arch}.attention.key_length"] = 40          # kv_lora + qk_rope
    # KDA
    m[f"{arch}.kda.head_dim"] = 16
    m[f"{arch}.kda.gate_lower_bound"] = -5.0
    m[f"{arch}.ssm.conv_kernel"] = 4
    # MLA (nope-only)
    m[f"{arch}.attention.q_lora_rank"] = 32
    m[f"{arch}.attention.kv_lora_rank"] = 32
    m[f"{arch}.rope.dimension_count"] = 8
    # MoE (latent, sigmoid)
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_weights_scale"] = 1.0
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.expert_latent_length"] = 32
    m[f"{arch}.leading_dense_block_count"] = 1
    # situ + cross-layer attention residuals
    m[f"{arch}.activation.situ_beta"] = 4.0
    m[f"{arch}.activation.situ_linear_beta"] = 25.0
    m[f"{arch}.attn_res.block_size"] = 2
    m[f"{arch}.vocab_size"] = VOCAB
    return m


# MLA head-dim shapes live on the first MLA layer (blk.1) - blk.0 is KDA and
# has none (the probe must walk, not read blk.0 like deepseek2 does).
# GGUF-native order: attn_q_b [q_lora, heads*q_head_dim], attn_v_b
# [kv_lora, v_head_dim, heads]. q_head_dim = nope 16 + rope 8 = 24.
_KIMI_K3_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.1.attn_q_b.weight": [32, 96],
    "blk.1.attn_v_b.weight": [32, 16, 4],
    "blk.1.ffn_routed_norm.weight": [32],
}


def test_kimi_k3_synth_fields():
    c = synthesize_config(_kimi_k3_meta(), tensor_shapes=_KIMI_K3_SHAPES)
    assert c["model_type"] == "kimi_k3"
    assert c["layer_types"] == ["linear_attention", "full_attention",
                                "linear_attention", "full_attention"]
    assert c["num_key_value_heads"] == 1          # first MLA layer, not arr[0]
    assert "head_dim" not in c                    # key_length is not a head dim
    assert c["kda_head_dim"] == 16
    assert c["ssm_conv_kernel"] == 4
    assert c["kda_gate_lower_bound"] == -5.0
    assert c["q_lora_rank"] == 32
    assert c["kv_lora_rank"] == 32
    assert c["qk_rope_head_dim"] == 8
    assert c["qk_nope_head_dim"] == 16            # from blk.1 shapes
    assert c["v_head_dim"] == 16
    assert c["num_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 24
    assert c["num_shared_experts"] == 1
    assert c["first_k_dense_replace"] == 1
    assert c["routed_scaling_factor"] == 1.0
    assert c["moe_renormalize"] is True
    assert c["routed_expert_hidden_size"] == 32
    assert c["has_routed_norm"] is True           # blk.1 ffn_routed_norm
    assert c["situ_beta"] == 4.0
    assert c["situ_linear_beta"] == 25.0
    assert c["attn_res_block_size"] == 2
    assert c["tie_word_embeddings"] is False
    assert "rope_scaling" not in c                # nope-only: no rope block


@pytest.mark.parametrize("key", [
    "kimi-k3.expert_latent_length",
    "kimi-k3.attn_res.block_size",
    "kimi-k3.activation.situ_beta",
    "kimi-k3.activation.situ_linear_beta",
    "kimi-k3.kda.head_dim",
    "kimi-k3.ssm.conv_kernel",
])
def test_kimi_k3_required_keys_fail_loud(key):
    # unsloth PR 48 semantics: these keys silently defaulting produces a model
    # that loads cleanly and generates garbage - they must be required.
    m = _kimi_k3_meta()
    del m[key]
    with pytest.raises(ValueError, match=key.rsplit(".", 1)[-1]):
        synthesize_config(m, tensor_shapes=_KIMI_K3_SHAPES)


def test_kimi_k3_scalar_head_count_kv_rejected():
    # A scalar head_count_kv loses the KDA/MLA schedule - mis-converted file.
    m = _kimi_k3_meta()
    m["kimi-k3.attention.head_count_kv"] = 1
    with pytest.raises(ValueError, match="per-layer array"):
        synthesize_config(m, tensor_shapes=_KIMI_K3_SHAPES)


def test_kimi_k3_mla_shapes_probe_walks_past_kda_layers():
    # Shapes only on blk.3 (the other MLA layer): the probe must find them.
    shapes = {
        "output.weight": [64, VOCAB],
        "blk.3.attn_q_b.weight": [32, 96],
        "blk.3.attn_v_b.weight": [32, 16, 4],
    }
    c = synthesize_config(_kimi_k3_meta(), tensor_shapes=shapes)
    assert c["qk_nope_head_dim"] == 16 and c["v_head_dim"] == 16
    assert c["has_routed_norm"] is False
    # No MLA-layer shapes at all -> actionable error, not a KeyError.
    with pytest.raises(ValueError, match="MLA"):
        synthesize_config(_kimi_k3_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})


def test_kimi_k3_optional_gate_lower_bound():
    # Absent gate_lower_bound = kimi-linear softplus decay form; the key must
    # simply not be emitted (the model treats None/absent as softplus).
    m = _kimi_k3_meta()
    del m["kimi-k3.kda.gate_lower_bound"]
    c = synthesize_config(m, tensor_shapes=_KIMI_K3_SHAPES)
    assert "kda_gate_lower_bound" not in c


def _glm5next_meta(arch: str = "glm5next") -> dict:
    """GLM-5.3-Flash metadata under ``arch``: 'glm5-next' (llama.cpp) or
    'glm5next' (the closed PR 27754 the first uploads carry)."""
    m = _base_meta(arch)
    # 5 GGUF blocks = 4 trunk + 1 MTP tail (the universal nextn subtraction).
    m[f"{arch}.block_count"] = 5
    m[f"{arch}.nextn_predict_layers"] = 1
    # Per-layer schedule incl. the MTP tail entry (an MLA layer, truncated).
    m[f"{arch}.attention.head_count_kv"] = [0, 1, 0, 1, 1]
    m[f"{arch}.attention.key_length"] = 32           # kv_lora (not a head dim)
    # KDA
    m[f"{arch}.kda.head_dim"] = 16
    m[f"{arch}.kda.gate_lower_bound"] = -5.0
    m[f"{arch}.ssm.conv_kernel"] = 4
    # MLA (nope-only: rope.dimension_count written explicitly as 0)
    m[f"{arch}.attention.q_lora_rank"] = 32
    m[f"{arch}.attention.kv_lora_rank"] = 32
    m[f"{arch}.rope.dimension_count"] = 0
    # Pooled lightning indexer
    m[f"{arch}.attention.indexer.head_count"] = 2
    m[f"{arch}.attention.indexer.key_length"] = 8
    m[f"{arch}.attention.indexer.top_k"] = 8
    m[f"{arch}.attention.indexer.kpool"] = 4
    m[f"{arch}.attention.layer_norm_epsilon"] = 1e-6
    # MoE (sigmoid + selection-only correction bias)
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_weights_scale"] = 2.5
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.leading_dense_block_count"] = 1
    # Clamped SwiGLU arrays (sized for all blocks incl. dense and MTP)
    m[f"{arch}.swiglu_clamp_exp"] = [10.0] * 5
    m[f"{arch}.swiglu_clamp_shexp"] = [10.0] * 5
    # Hyper-connections (float32(1e-6) as the wire stores it)
    m[f"{arch}.hyper_connection.count"] = 4
    m[f"{arch}.hyper_connection.sinkhorn_iterations"] = 20
    m[f"{arch}.hyper_connection.epsilon"] = 9.9999999747e-07
    m[f"{arch}.vocab_size"] = VOCAB
    return m


# MLA head-dim shapes live on the first MLA layer (blk.1) - blk.0 is KDA.
# GGUF-native order: attn_q_b [q_lora, heads*q_head_dim] (q_head_dim = nope
# 16 + rope 0), attn_v_b [kv_lora, v_head_dim, heads].
_GLM5NEXT_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.1.attn_q_b.weight": [32, 64],
    "blk.1.attn_v_b.weight": [32, 16, 4],
}


@pytest.mark.parametrize("arch", ["glm5-next", "glm5next"])
def test_glm5next_synth_fields(arch):
    c = synthesize_config(_glm5next_meta(arch), tensor_shapes=_GLM5NEXT_SHAPES)
    assert c["model_type"] == "glm5_next"
    assert c["num_hidden_layers"] == 4            # nextn tail subtracted
    assert c["mtp_num_hidden_layers"] == 1
    assert c["layer_types"] == ["linear_attention", "full_attention",
                                "linear_attention", "full_attention"]
    assert c["num_key_value_heads"] == 1          # first MLA layer, not arr[0]
    assert "head_dim" not in c                    # key_length is not a head dim
    assert c["kda_head_dim"] == 16
    assert c["ssm_conv_kernel"] == 4
    assert c["kda_gate_lower_bound"] == -5.0
    assert c["q_lora_rank"] == 32
    assert c["kv_lora_rank"] == 32
    assert c["qk_rope_head_dim"] == 0
    assert c["qk_nope_head_dim"] == 16            # from blk.1 shapes
    assert c["v_head_dim"] == 16
    assert c["index_n_heads"] == 2
    assert c["index_head_dim"] == 8
    assert c["index_topk"] == 8
    assert c["index_kpool"] == 4
    assert c["index_knorm_eps"] == 1e-6
    assert c["scoring_func"] == "sigmoid"
    assert c["n_routed_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 24
    assert c["n_shared_experts"] == 1
    assert c["first_k_dense_replace"] == 1
    assert c["routed_scaling_factor"] == 2.5
    assert c["norm_topk_prob"] is True
    assert c["swiglu_limit"] == 10.0
    assert c["hc_mult"] == 4
    assert c["hc_sinkhorn_iters"] == 20
    assert abs(c["hc_eps"] - 1e-6) < 1e-12        # float32(1e-6), never 1e-7
    assert c["vocab_size"] == VOCAB
    assert "rope_scaling" not in c                # nope-only: no rope block


@pytest.mark.parametrize("key", [
    "glm5next.kda.head_dim",
    "glm5next.kda.gate_lower_bound",
    "glm5next.ssm.conv_kernel",
    "glm5next.attention.q_lora_rank",
    "glm5next.attention.kv_lora_rank",
    "glm5next.rope.dimension_count",
    "glm5next.attention.indexer.head_count",
    "glm5next.attention.indexer.key_length",
    "glm5next.attention.indexer.top_k",
    "glm5next.attention.indexer.kpool",
    "glm5next.hyper_connection.count",
])
def test_glm5next_required_keys_fail_loud(key):
    # A silent default here loads cleanly and generates garbage (wrong decay
    # form, wrong indexer widths, wrong stream count) - all required.
    m = _glm5next_meta()
    del m[key]
    with pytest.raises(ValueError, match=key.rsplit(".", 1)[-1]):
        synthesize_config(m, tensor_shapes=_GLM5NEXT_SHAPES)


def test_glm5next_both_arch_names_synthesize_one_config():
    # The newer uploads rename the arch to llama.cpp's 'glm5-next' and add
    # index_share_mtp; every other key is the same under the new prefix.
    new = _glm5next_meta("glm5-next")
    new["glm5-next.attention.indexer.index_share_mtp"] = True
    a = synthesize_config(new, tensor_shapes=_GLM5NEXT_SHAPES)
    b = synthesize_config(_glm5next_meta("glm5next"),
                          tensor_shapes=_GLM5NEXT_SHAPES)
    assert a.pop("index_share_mtp") is True
    assert "index_share_mtp" not in b
    assert a == b


@pytest.mark.parametrize("arch", ["glm5-next", "glm5next"])
def test_glm5next_header_path_both_names(tmp_path, arch):
    # A real GGUF header through the header scan the loader reads, under
    # each arch name: the keys resolve under the file's own prefix.
    from gmlx.load.headerscan import scan_gguf

    meta = _glm5next_meta(arch)
    meta[f"{arch}.attention.indexer.index_share_mtp"] = True
    path = tmp_path / f"{arch}.gguf"
    _write_meta_gguf(path, arch, meta)
    kv = scan_gguf(str(path), include_tensors=False).kv
    assert kv["general.architecture"] == arch
    got = synthesize_config(kv, tensor_shapes=_GLM5NEXT_SHAPES)
    want = synthesize_config(meta, tensor_shapes=_GLM5NEXT_SHAPES)
    _assert_configs_equal(got, want)
    assert got["model_type"] == "glm5_next"
    assert got["index_share_mtp"] is True


@pytest.mark.parametrize("key, value, match", [
    ("attention.indexer.kpool_select_tail", False, "kpool_select_tail"),
    ("attention.indexer.types", [True, False, True, True, True],
     "indexer.types"),
])
def test_glm5next_unsupported_indexer_variants_refused(key, value, match):
    # llama.cpp reads both keys; gmlx implements only the default shape.
    m = _glm5next_meta("glm5-next")
    m[f"glm5-next.{key}"] = value
    with pytest.raises(NotImplementedError, match=match):
        synthesize_config(m, tensor_shapes=_GLM5NEXT_SHAPES)


def test_glm5next_default_indexer_keys_accepted():
    m = _glm5next_meta("glm5-next")
    m["glm5-next.attention.indexer.kpool_select_tail"] = True
    m["glm5-next.attention.indexer.types"] = [True] * 5
    c = synthesize_config(m, tensor_shapes=_GLM5NEXT_SHAPES)
    assert c["index_kpool"] == 4


def test_glm5next_scalar_head_count_kv_rejected():
    # A scalar head_count_kv loses the KDA/MLA schedule - mis-converted file.
    m = _glm5next_meta()
    m["glm5next.attention.head_count_kv"] = 1
    with pytest.raises(ValueError, match="per-layer array"):
        synthesize_config(m, tensor_shapes=_GLM5NEXT_SHAPES)


def test_glm5next_nonuniform_swiglu_clamp_rejected():
    m = _glm5next_meta()
    m["glm5next.swiglu_clamp_exp"] = [10.0, 10.0, 8.0, 10.0, 10.0]
    with pytest.raises(ValueError, match="non-uniform"):
        synthesize_config(m, tensor_shapes=_GLM5NEXT_SHAPES)


def test_glm5next_softmax_gating_rejected():
    m = _glm5next_meta()
    m["glm5next.expert_gating_func"] = 1
    with pytest.raises(NotImplementedError, match="sigmoid"):
        synthesize_config(m, tensor_shapes=_GLM5NEXT_SHAPES)


def test_glm5next_mla_shapes_probe_walks_past_kda_layers():
    # Shapes only on blk.3 (the other MLA layer): the probe must find them.
    shapes = {
        "output.weight": [64, VOCAB],
        "blk.3.attn_q_b.weight": [32, 64],
        "blk.3.attn_v_b.weight": [32, 16, 4],
    }
    c = synthesize_config(_glm5next_meta(), tensor_shapes=shapes)
    assert c["qk_nope_head_dim"] == 16 and c["v_head_dim"] == 16
    # No MLA-layer shapes at all -> actionable error, not a KeyError.
    with pytest.raises(ValueError, match="MLA"):
        synthesize_config(_glm5next_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})


def _hyv4_meta(arch: str = "hyv4") -> dict:
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 4
    # Absorbed MLA: one latent "head" on the wire.
    m[f"{arch}.attention.head_count_kv"] = 1
    m[f"{arch}.attention.key_length"] = 40        # kv_lora 32 + rope 8
    m[f"{arch}.attention.q_lora_rank"] = 32
    m[f"{arch}.attention.kv_lora_rank"] = 32
    m[f"{arch}.attention.key_length_mla"] = 24    # nope 16 + rope 8
    m[f"{arch}.attention.value_length_mla"] = 24
    m[f"{arch}.rope.dimension_count"] = 8
    m[f"{arch}.rope.freq_base"] = 1e7
    # Per-token DSA lightning indexer. is_full: layer 2 shares layer 1's pick.
    m[f"{arch}.attention.indexer.head_count"] = 2
    m[f"{arch}.attention.indexer.key_length"] = 16
    m[f"{arch}.attention.indexer.top_k"] = 8
    m[f"{arch}.attention.indexer.is_full"] = [1, 1, 0, 1]
    # MoE (sigmoid + selection-only correction bias)
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_weights_scale"] = 2.827
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.leading_dense_block_count"] = 1
    # Routed experts only: the converter leaves swiglu_clamp_shexp unwritten.
    m[f"{arch}.swiglu_clamp_exp"] = [10.0] * 4
    # iHC: 4 streams, no sinkhorn term (float32(1e-6) as the wire stores it).
    m[f"{arch}.hyper_connection.count"] = 4
    m[f"{arch}.hyper_connection.epsilon"] = 9.9999999747e-07
    m[f"{arch}.hyper_connection.magnitude"] = 2.0
    m[f"{arch}.vocab_size"] = VOCAB
    return m


# GGUF-native order: attn_q_b [q_lora, heads*q_head_dim] (q_head_dim = nope
# 16 + rope 8), attn_v_b [kv_lora, v_head_dim, heads].
_HYV4_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_b.weight": [32, 96],
    "blk.0.attn_v_b.weight": [32, 24, 4],
    "blk.0.ffn_gate_exps.weight": [64, 24, 4],
}


def test_hyv4_synth_fields():
    c = synthesize_config(_hyv4_meta(), tensor_shapes=_HYV4_SHAPES)
    assert c["model_type"] == "hy_v4"
    assert c["num_hidden_layers"] == 4             # no nextn tail: HY4 has none
    assert "head_dim" not in c                     # key_length is the latent
    assert c["q_lora_rank"] == 32
    assert c["kv_lora_rank"] == 32
    assert c["qk_rope_head_dim"] == 8
    assert c["qk_nope_head_dim"] == 16             # 96 // 4 - 8
    assert c["v_head_dim"] == 24
    assert c["index_n_heads"] == 2
    assert c["index_head_dim"] == 16
    assert c["index_topk"] == 8
    assert c["index_is_full"] == [1, 1, 0, 1]
    assert c["scoring_func"] == "sigmoid"
    assert c["n_routed_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 24
    assert c["n_shared_experts"] == 1
    assert c["first_k_dense_replace"] == 1
    assert c["routed_scaling_factor"] == 2.827
    assert c["norm_topk_prob"] is True
    assert c["swiglu_limit"] == 10.0
    assert c["hc_mult"] == 4
    assert abs(c["hc_eps"] - 1e-6) < 1e-12         # float32(1e-6), never 1e-7
    assert c["hc_magnitude"] == 2.0
    assert c["rope_theta"] == 1e7
    assert c["vocab_size"] == VOCAB
    assert "hc_sinkhorn_iters" not in c            # iHC has no comb term


def _hy_v4_meta() -> dict:
    """Hy4 under the name llama.cpp merged: indexer ownership as a bool
    array, and the VL conversion's rope sections."""
    m = _hyv4_meta("hy_v4")
    del m["hy_v4.attention.indexer.is_full"]
    m["hy_v4.attention.indexer.types"] = [True, True, False, True]
    m["hy_v4.rope.dimension_sections"] = [2, 1, 1, 0]
    return m


def test_hy_v4_synth_reads_indexer_types_and_rope_sections():
    c = synthesize_config(_hy_v4_meta(), tensor_shapes=_HYV4_SHAPES)
    assert c["model_type"] == "hy_v4"
    assert c["index_is_full"] == [1, 1, 0, 1]
    # NeoX-order rope rows: the rope runs non-traditional.
    assert c["rope_sections"] == [2, 1, 1]
    assert c["rope_traditional"] is False
    preview = synthesize_config(_hyv4_meta(), tensor_shapes=_HYV4_SHAPES)
    assert "rope_sections" not in preview
    assert "rope_traditional" not in preview


def test_hy_v4_rope_sections_must_fill_the_rope():
    m = _hy_v4_meta()
    m["hy_v4.rope.dimension_sections"] = [2, 1, 0, 0]
    with pytest.raises(ValueError, match="dimension_sections"):
        synthesize_config(m, tensor_shapes=_HYV4_SHAPES)


def test_hyv4_synth_instantiates():
    # The model class is gmlx-vendored, registered into mlx_lm.models exactly
    # as the loader does it.
    import gmlx.models.hy_v4.model as hy_v4_model
    hy_v4_model.ensure_registered()

    c = synthesize_config(_hyv4_meta(), tensor_shapes=_HYV4_SHAPES)
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3, 4]]))
    mx.eval(out)
    assert out.shape == (1, 4, VOCAB)
    assert bool(mx.all(mx.isfinite(out)))
    # Layer 0 dense MLP, layer 1 MoE (gate + switch_mlp + shared expert).
    assert hasattr(model.model.layers[0].mlp, "gate_proj")
    assert hasattr(model.model.layers[1].mlp, "switch_mlp")
    assert hasattr(model.model.layers[1].mlp, "gate")
    assert model.model.layers[1].mlp.shared_experts is not None


@pytest.mark.parametrize("key", [
    "hyv4.attention.q_lora_rank",
    "hyv4.attention.kv_lora_rank",
    "hyv4.rope.dimension_count",
    "hyv4.attention.indexer.head_count",
    "hyv4.attention.indexer.key_length",
    "hyv4.hyper_connection.count",
    "hyv4.hyper_connection.epsilon",
    "hyv4.hyper_connection.magnitude",
])
def test_hyv4_required_keys_fail_loud(key):
    # A silent default here loads cleanly and generates garbage (wrong rope
    # split, wrong indexer widths, wrong stream count) - all required.
    m = _hyv4_meta()
    del m[key]
    with pytest.raises(ValueError, match=key.rsplit(".", 1)[-1]):
        synthesize_config(m, tensor_shapes=_HYV4_SHAPES)


def test_hyv4_softmax_gating_rejected():
    m = _hyv4_meta()
    m["hyv4.expert_gating_func"] = 1
    with pytest.raises(NotImplementedError, match="sigmoid"):
        synthesize_config(m, tensor_shapes=_HYV4_SHAPES)


def test_hyv4_nonuniform_swiglu_clamp_rejected():
    m = _hyv4_meta()
    m["hyv4.swiglu_clamp_exp"] = [10.0, 10.0, 8.0, 10.0]
    with pytest.raises(ValueError, match="non-uniform"):
        synthesize_config(m, tensor_shapes=_HYV4_SHAPES)


def test_hyv4_shared_first_layer_rejected():
    # Layer 0 has no preceding layer to share a top-k selection from.
    m = _hyv4_meta()
    m["hyv4.attention.indexer.is_full"] = [0, 1, 0, 1]
    with pytest.raises(ValueError, match="layer 0"):
        synthesize_config(m, tensor_shapes=_HYV4_SHAPES)


def test_hyv4_short_is_full_rejected():
    # A truncated schedule would silently make the tail layers dense.
    m = _hyv4_meta()
    m["hyv4.attention.indexer.is_full"] = [1, 1, 0]
    with pytest.raises(ValueError, match="is_full"):
        synthesize_config(m, tensor_shapes=_HYV4_SHAPES)


def test_hyv4_missing_mla_shapes_rejected():
    # The nope/value widths come from the tensor shapes, not the metadata.
    with pytest.raises(ValueError, match="MLA head dims"):
        synthesize_config(_hyv4_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})


def _granitehybrid_meta() -> dict:
    arch = "granitehybrid"
    m = _base_meta(arch)
    # Per-layer head_count_kv: 0 => recurrent (Mamba2). Layer 0 mamba, layer 1
    # attention - exercises both block types in a 2-layer model.
    m[f"{arch}.attention.head_count_kv"] = [0, 2]
    m[f"{arch}.ssm.conv_kernel"] = 4
    m[f"{arch}.ssm.inner_size"] = 128       # 2*hidden
    m[f"{arch}.ssm.state_size"] = 16
    m[f"{arch}.ssm.time_step_rank"] = 4     # mamba_n_heads -> d_head = 32
    m[f"{arch}.ssm.group_count"] = 1
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_shared_feed_forward_length"] = 96
    m[f"{arch}.embedding_scale"] = 12.0
    m[f"{arch}.residual_scale"] = 0.22
    m[f"{arch}.attention.scale"] = 0.0078125
    m[f"{arch}.logit_scale"] = 8.0
    return m


def test_granitehybrid_synth_instantiates():
    c = synthesize_config(_granitehybrid_meta(), tensor_shapes={})
    assert c["model_type"] == "granitemoehybrid"
    assert c["layer_types"] == ["mamba", "attention"]
    # element 0 of the per-layer kv array is 0 (mamba) - must NOT become the
    # model-wide num_key_value_heads.
    assert c["num_key_value_heads"] == 2
    assert c["embedding_multiplier"] == 12.0
    assert c["residual_multiplier"] == 0.22
    assert c["attention_multiplier"] == 0.0078125
    assert c["logits_scaling"] == 8.0
    assert c["mamba_n_heads"] == 4 and c["mamba_d_head"] == 32
    assert c["mamba_d_state"] == 16 and c["mamba_d_conv"] == 4
    assert c["mamba_n_groups"] == 1 and c["mamba_conv_bias"] is False
    assert c["num_local_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["shared_intermediate_size"] == 96
    assert c["position_embedding_type"] == "rope"
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_granitehybrid_nope_and_neutral_multiplier_defaults():
    # rope.scaling.finetuned=false => NoPE; absent multipliers default neutral
    # (attention_multiplier falls back to 1/sqrt(head_dim)).
    m = _granitehybrid_meta()
    for k in ("embedding_scale", "residual_scale", "attention.scale",
              "logit_scale"):
        del m[f"granitehybrid.{k}"]
    m["granitehybrid.rope.scaling.finetuned"] = False
    c = synthesize_config(m, tensor_shapes={})
    assert c["position_embedding_type"] == "nope"
    assert c["embedding_multiplier"] == 1.0
    assert c["residual_multiplier"] == 1.0
    assert c["logits_scaling"] == 1.0
    assert c["attention_multiplier"] == (64 // 4) ** -0.5
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_granitehybrid_dense_variant_without_experts():
    # No expert_count => dense-MLP hybrid: MoE fields stay unset and mlx-lm
    # builds GraniteMoeHybridMLP (use_moe False).
    m = _granitehybrid_meta()
    for k in ("expert_count", "expert_used_count",
              "expert_shared_feed_forward_length"):
        del m[f"granitehybrid.{k}"]
    c = synthesize_config(m, tensor_shapes={})
    assert "num_local_experts" not in c
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def _falcon_h1_meta() -> dict:
    arch = "falcon-h1"
    m = _base_meta(arch)
    m[f"{arch}.ssm.conv_kernel"] = 4
    m[f"{arch}.ssm.inner_size"] = 128       # 2*hidden
    m[f"{arch}.ssm.state_size"] = 16
    m[f"{arch}.ssm.time_step_rank"] = 4     # mamba_n_heads -> d_head = 32
    m[f"{arch}.ssm.group_count"] = 1
    return m


# conv_dim = inner + 2*groups*state = 128 + 32 = 160
_FALCON_H1_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.ssm_norm.weight": [128],
    "blk.0.ssm_conv1d.bias": [160],
}


def test_falcon_h1_synth_instantiates():
    c = synthesize_config(_falcon_h1_meta(), tensor_shapes=_FALCON_H1_SHAPES)
    assert c["model_type"] == "falcon_h1"
    assert c["head_dim"] == 16                       # key_length, not hidden//heads
    assert c["mamba_d_ssm"] == 128
    assert c["mamba_n_heads"] == 4 and c["mamba_d_head"] == 32
    assert c["mamba_d_state"] == 16 and c["mamba_d_conv"] == 4
    assert c["mamba_n_groups"] == 1
    assert c["mamba_rms_norm"] is True               # ssm_norm tensor present
    assert c["mamba_conv_bias"] is True              # conv bias tensor present
    assert c["mamba_norm_before_gate"] is False      # llama.cpp gates THEN norms
    assert c["tie_word_embeddings"] is False         # output.weight present
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    # Forward with a real cache: every falcon-h1 layer runs attention AND the
    # Mamba2 mixer in parallel, so this exercises both block types per layer.
    out = model(mx.array([[1, 2, 3]]), cache=model.make_cache())
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_falcon_h1_neutral_multipliers_and_tied_variant():
    # The muP multiplier zoo is folded into the wire weights at convert; the
    # synth must pin every ModelArgs multiplier neutral (the class defaults are
    # NON-neutral, and the tied-embed lm_head path applies
    # lm_head_multiplier/embedding_multiplier at runtime).
    c = synthesize_config(_falcon_h1_meta(), tensor_shapes={})
    for k in ("embedding_multiplier", "attention_in_multiplier",
              "attention_out_multiplier", "key_multiplier",
              "lm_head_multiplier", "ssm_in_multiplier", "ssm_out_multiplier"):
        assert c[k] == 1.0, f"{k}: {c[k]}"
    assert c["mlp_multipliers"] == [1.0, 1.0]
    assert c["ssm_multipliers"] == [1.0] * 5
    # No tensors => tied embeddings, no gated norm, no conv bias.
    assert c["tie_word_embeddings"] is True
    assert c["mamba_rms_norm"] is False
    assert c["mamba_conv_bias"] is False
    assert c["attention_bias"] is False and c["mlp_bias"] is False
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]), cache=model.make_cache())
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def _qwen3next_meta() -> dict:
    arch = "qwen3next"
    m = _base_meta(arch)
    # 4 layers so the interval-4 schedule exercises BOTH block types:
    # idx 0-2 gated-DeltaNet, idx 3 full attention.
    m[f"{arch}.block_count"] = 4
    m[f"{arch}.full_attention_interval"] = 4
    m[f"{arch}.rope.dimension_count"] = 4    # head_dim 16 * 0.25
    m[f"{arch}.ssm.conv_kernel"] = 4
    m[f"{arch}.ssm.inner_size"] = 64         # head_v 16 * num_v 4
    m[f"{arch}.ssm.state_size"] = 16         # linear_key_head_dim
    m[f"{arch}.ssm.time_step_rank"] = 4      # linear_num_value_heads
    m[f"{arch}.ssm.group_count"] = 2         # linear_num_key_heads
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 32
    m[f"{arch}.expert_shared_feed_forward_length"] = 48
    return m


def test_qwen3next_synth_instantiates():
    c = synthesize_config(_qwen3next_meta(), tensor_shapes={})
    assert c["model_type"] == "qwen3_next"
    assert c["head_dim"] == 16
    assert c["partial_rotary_factor"] == 0.25
    assert c["linear_num_value_heads"] == 4
    assert c["linear_num_key_heads"] == 2
    assert c["linear_key_head_dim"] == 16
    assert c["linear_value_head_dim"] == 16  # inner // num_v
    assert c["linear_conv_kernel_dim"] == 4
    assert c["kv_head_layout"] == "grouped"
    assert c["full_attention_interval"] == 4
    assert c["num_experts"] == 4 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 32
    assert c["shared_expert_intermediate_size"] == 48
    assert c["norm_topk_prob"] is True
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]), cache=model.make_cache())
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_qwen3next_split_layout_flagged():
    # The newer split GDN layout (attn_qkv/attn_gate) sets gdn_split_layout so
    # the loader restructures the GDN modules; the legacy fused layout leaves
    # the flag unset (stock in_proj_qkvz path).
    c = synthesize_config(_qwen3next_meta(),
                          tensor_shapes={"blk.0.attn_qkv.weight": [64, 96]})
    assert c["gdn_split_layout"] is True
    c = synthesize_config(_qwen3next_meta(),
                          tensor_shapes={"blk.0.ssm_in.weight": [128, 64]})
    assert "gdn_split_layout" not in c


def test_qwen3next_recurrent_layers_array_mismatch_rejected():
    # An explicit attention.recurrent_layers array that contradicts the
    # interval pattern is unrepresentable in mlx-lm's qwen3_next.
    m = _qwen3next_meta()
    m["qwen3next.attention.recurrent_layers"] = [True, True, True, True]
    with pytest.raises(ValueError, match="recurrent_layers"):
        synthesize_config(m, tensor_shapes={})
    # ...while a matching array is accepted.
    m["qwen3next.attention.recurrent_layers"] = [True, True, True, False]
    c = synthesize_config(m, tensor_shapes={})
    assert c["full_attention_interval"] == 4


def test_qwen3next_v_heads_are_not_tiled():
    # qwen3next has asymmetric linear K/V heads, which the tiled-V predicate
    # looks for, but its wire V order is grouped. The qwen3.5 tiled order
    # must not apply to it.
    from gmlx.upstream.gdn_patches import gguf_v_heads_tiled
    c = synthesize_config(_qwen3next_meta(), tensor_shapes={})
    assert c["linear_num_key_heads"] != c["linear_num_value_heads"]
    assert gguf_v_heads_tiled(c) is False
    assert c["kv_head_layout"] == "grouped"
    # The qwen3.5 shape of the same config is tiled.
    assert gguf_v_heads_tiled({"model_type": "qwen3_5_moe",
                               "linear_num_key_heads": 2,
                               "linear_num_value_heads": 4}) is True


def test_qwen3next_split_gdn_patch_forward_parity():
    # The split-GDN loader patch must be numerically equivalent to the stock
    # fused path. Build a stock tiny model, split each in_proj_qkvz exactly
    # the way llama.cpp's converter does (per-k-head de-interleave: q|k|v
    # flattened head-major -> attn_qkv, z -> attn_gate), load the halves into a
    # patched copy, and compare logits - prefill and a cached decode step.
    from gmlx.upstream.gdn_patches import _patch_qwen3next_split_gdn
    c = synthesize_config(_qwen3next_meta(), tensor_shapes={})
    Model, ModelArgs = _get_classes(c)
    mx.random.seed(0)
    stock = Model(ModelArgs.from_dict(c))
    mx.eval(stock.parameters())

    split = Model(ModelArgs.from_dict(c))
    split.update(stock.parameters())
    _patch_qwen3next_split_gdn(split)

    nk = c["linear_num_key_heads"]
    dn = c["linear_key_head_dim"]
    vg = (c["linear_num_value_heads"] // nk) * c["linear_value_head_dim"]
    n_gdn = 0
    for s_layer, p_layer in zip(stock.layers, split.layers):
        if not hasattr(s_layer, "linear_attn"):
            continue
        W = s_layer.linear_attn.in_proj_qkvz.weight
        h = W.shape[-1]
        w = W.reshape(nk, -1, h)        # per-k-head interleaved [q|k|v|z]
        q, k = w[:, :dn], w[:, dn:2 * dn]
        v, z = w[:, 2 * dn:2 * dn + vg], w[:, 2 * dn + vg:]
        gdn = p_layer.linear_attn
        gdn.in_proj_qkv.weight = mx.concatenate(
            [q.reshape(-1, h), k.reshape(-1, h), v.reshape(-1, h)], axis=0)
        gdn.in_proj_z.weight = z.reshape(-1, h)
        # structural: fused module gone, split shapes correct
        assert not hasattr(gdn, "in_proj_qkvz")
        kd, vd = gdn.key_dim, gdn.value_dim
        assert gdn.in_proj_qkv.weight.shape == (2 * kd + vd, h)
        assert gdn.in_proj_z.weight.shape == (vd, h)
        n_gdn += 1
    assert n_gdn == 3                    # interval-4 schedule: layers 0-2 GDN
    mx.eval(split.parameters())
    assert not any("in_proj_qkvz" in name
                   for name, _ in tree_flatten(split.parameters()))

    toks = mx.array([[1, 2, 3, 4, 5]])
    cache_s, cache_p = stock.make_cache(), split.make_cache()
    out_s = stock(toks, cache=cache_s)
    out_p = split(toks, cache=cache_p)
    mx.eval(out_s, out_p)
    assert mx.allclose(out_s, out_p, atol=1e-5, rtol=1e-5)
    # one cached decode step (exercises conv_state + recurrent state reuse)
    step = mx.array([[7]])
    out_s = stock(step, cache=cache_s)
    out_p = split(step, cache=cache_p)
    mx.eval(out_s, out_p)
    assert mx.allclose(out_s, out_p, atol=1e-5, rtol=1e-5)


def test_mixtral_synth_instantiates():
    # Mixtral ships as general.architecture='llama' + an expert count; the llama
    # synth must switch model_type to mixtral and add the MoE fields, then the
    # rest of the (shared) llama backbone instantiates + forwards.
    m = _meta_for("llama")
    m["llama.expert_count"] = 4
    m["llama.expert_used_count"] = 2
    c = synthesize_config(m, tensor_shapes={"output.weight": [64, VOCAB]})
    assert c["model_type"] == "mixtral"
    assert c["num_local_experts"] == 4
    assert c["num_experts_per_tok"] == 2
    assert c["tie_word_embeddings"] is False     # output.weight present => untied
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_llama_without_experts_stays_dense():
    # No expert count => plain dense llama (regression guard for the discriminator).
    c = synthesize_config(_meta_for("llama"), tensor_shapes={})
    assert c["model_type"] == "llama"
    assert "num_local_experts" not in c


def _deepseek2_meta() -> dict:
    arch = "deepseek2"
    m = _base_meta(arch)
    m[f"{arch}.attention.head_count_kv"] = 1          # MLA: single absorbed kv
    m[f"{arch}.expert_gating_func"] = 2               # V3 sigmoid gating
    m[f"{arch}.attention.q_lora_rank"] = 32
    m[f"{arch}.attention.kv_lora_rank"] = 16
    m[f"{arch}.rope.dimension_count"] = 4             # qk_rope_head_dim
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 32
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.leading_dense_block_count"] = 1        # layer 0 dense, layer 1 MoE
    m[f"{arch}.expert_group_count"] = 2
    m[f"{arch}.expert_group_used_count"] = 2
    m[f"{arch}.expert_weights_scale"] = 2.5
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.vocab_size"] = VOCAB
    return m


# attn_q_b: [q_lora, num_heads * q_head_dim] (q_head_dim = nope+rope = 4+4);
# attn_v_b: [kv_lora, v_head_dim, num_heads] (per-head stacked up-projection).
_DEEPSEEK2_SHAPES = {
    "blk.0.attn_q_b.weight": [32, 32],
    "blk.0.attn_v_b.weight": [16, 8, 4],
}


def test_deepseek2_synth_instantiates():
    # deepseek_v3: MLA head-dim decomposition derived from the per-head up-proj
    # tensor shapes, plus the V3 fine-grained MoE block (group routing, sigmoid
    # gating, leading dense block). A tiny forward proves they're consistent.
    c = synthesize_config(_deepseek2_meta(), tensor_shapes=_DEEPSEEK2_SHAPES)
    assert c["model_type"] == "deepseek_v3"
    assert "head_dim" not in c                        # MLA has no single head_dim
    assert c["q_lora_rank"] == 32 and c["kv_lora_rank"] == 16
    assert c["qk_rope_head_dim"] == 4
    assert c["qk_nope_head_dim"] == 4                 # q_head_dim 8 - rope 4
    assert c["v_head_dim"] == 8                        # attn_v_b[1]
    assert c["n_routed_experts"] == 8 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 32
    assert c["first_k_dense_replace"] == 1
    assert c["n_group"] == 2 and c["topk_group"] == 2
    assert c["routed_scaling_factor"] == 2.5
    assert c["scoring_func"] == "sigmoid" and c["topk_method"] == "noaux_tc"
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_deepseek2_v2_softmax_gating_rejected():
    # A softmax-gated V2 GGUF (no correction bias) isn't the deepseek_v3 mlx-lm
    # model; the synth must refuse rather than emit a half-built V3 config.
    m = _deepseek2_meta()
    m["deepseek2.expert_gating_func"] = 1             # softmax (V2)
    with pytest.raises(NotImplementedError):
        synthesize_config(m, tensor_shapes=_DEEPSEEK2_SHAPES)


def _deepseek2_yarn_meta() -> dict:
    # Kimi-K2.7's yarn block: 256k context off a 4k-trained base.
    m = _deepseek2_meta()
    arch = "deepseek2"
    m[f"{arch}.rope.scaling.type"] = "yarn"
    m[f"{arch}.rope.scaling.factor"] = 64.0
    m[f"{arch}.rope.scaling.original_context_length"] = 4096
    m[f"{arch}.rope.scaling.yarn_beta_fast"] = 32.0
    m[f"{arch}.rope.scaling.yarn_beta_slow"] = 1.0
    m[f"{arch}.rope.scaling.yarn_log_multiplier"] = 0.1   # = 0.1 * 1.0
    return m


def test_deepseek2_yarn_log_mul_decodes_to_mscale_all_dim():
    # The converter writes `0.1 * mscale_all_dim`, so a card value of 1.0
    # arrives as 0.1. Reading it raw hands deepseek_v3 a 10x-too-small
    # mscale_all_dim, which squares into the attention scale.
    c = synthesize_config(_deepseek2_yarn_meta(),
                          tensor_shapes=_DEEPSEEK2_SHAPES)
    rs = c["rope_scaling"]
    assert rs["mscale_all_dim"] == pytest.approx(1.0)
    assert rs["factor"] == 64.0
    assert rs["original_max_position_embeddings"] == 4096
    assert rs["beta_fast"] == 32.0 and rs["beta_slow"] == 1.0
    # Guard the consequence, not just the field: deepseek_v3 multiplies the
    # attention scale by (0.1 * mscale_all_dim * log(factor) + 1) ** 2.
    s = 0.1 * rs["mscale_all_dim"] * math.log(rs["factor"]) + 1.0
    assert s * s == pytest.approx(2.0047, abs=1e-3)


def test_deepseek2_without_yarn_has_no_rope_scaling():
    # Non-yarn conversions carry no scaling block; the synth must not invent
    # one (a bare `mscale_all_dim` would rescale attention on a model that
    # never asked for it).
    c = synthesize_config(_deepseek2_meta(), tensor_shapes=_DEEPSEEK2_SHAPES)
    assert "rope_scaling" not in c


def test_glm_dsa_shares_the_deepseek_yarn_log_mul_convention():
    # glm-dsa's converter subclasses DeepseekV2Model, so it inherits the same
    # `0.1 *` encoding and must be decoded the same way.
    from gmlx.load.config_synth import _deepseek_mscale_all_dim
    meta = {"glm-dsa.rope.scaling.yarn_log_multiplier": 0.1}
    assert _deepseek_mscale_all_dim(meta, "glm-dsa") == pytest.approx(1.0)
    assert _deepseek_mscale_all_dim({}, "glm-dsa") is None


def _deepseek4_meta() -> dict:
    arch = "deepseek4"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 3
    m[f"{arch}.attention.head_count_kv"] = 1      # single shared KV latent
    m[f"{arch}.expert_gating_func"] = 4           # sqrt-softplus (V4 Flash)
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 32
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_weights_scale"] = 1.5
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.hash_layer_count"] = 1
    m[f"{arch}.attention.q_lora_rank"] = 32
    m[f"{arch}.attention.output_lora_rank"] = 16
    m[f"{arch}.attention.output_group_count"] = 2
    m[f"{arch}.rope.dimension_count"] = 8         # tail rope on 8 of 16 dims
    m[f"{arch}.attention.sliding_window"] = 16
    m[f"{arch}.attention.indexer.head_count"] = 2
    m[f"{arch}.attention.indexer.key_length"] = 16
    m[f"{arch}.attention.indexer.top_k"] = 8
    # block_count + nextn entries; the tail one belongs to the MTP layer that
    # ships in a SEPARATE GGUF.
    m[f"{arch}.attention.compress_ratios"] = [0, 128, 4, 0]
    m[f"{arch}.attention.compress_rope_freq_base"] = 160000.0
    m[f"{arch}.rope.scaling.type"] = "yarn"
    m[f"{arch}.rope.scaling.factor"] = 16.0
    m[f"{arch}.rope.scaling.original_context_length"] = 512
    m[f"{arch}.rope.scaling.yarn_beta_fast"] = 32.0
    m[f"{arch}.rope.scaling.yarn_beta_slow"] = 1.0
    m[f"{arch}.hyper_connection.count"] = 4
    m[f"{arch}.hyper_connection.sinkhorn_iterations"] = 5
    m[f"{arch}.hyper_connection.epsilon"] = 1e-5
    m[f"{arch}.swiglu_clamp_exp"] = [10.0, 10.0, 10.0, 10.0]
    m[f"{arch}.nextn_predict_layers"] = 1
    m[f"{arch}.vocab_size"] = VOCAB
    return m


_DEEPSEEK4_SHAPES = {"output.weight": [64, VOCAB]}


def test_deepseek4_synth_instantiates():
    # DeepSeek V4 Flash: MLA-lite low-rank attention in three per-layer
    # variants (local / compressed / sparse-indexed via compress_ratios),
    # hyper-connections, sqrt-softplus MoE with hash routing. A tiny forward
    # over one layer of each attention variant proves config/model agree.
    # Model class = gmlx-vendored mlx-lm PR #1192, registered into
    # mlx_lm.models exactly as the loader does it.
    import gmlx.models.deepseek_v4.model as deepseek_v4_model
    deepseek_v4_model.ensure_registered()

    c = synthesize_config(_deepseek4_meta(), tensor_shapes=_DEEPSEEK4_SHAPES)
    assert c["model_type"] == "deepseek_v4"
    assert c["scoring_func"] == "sqrtsoftplus"
    assert c["n_routed_experts"] == 8 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 32 and c["n_shared_experts"] == 1
    assert c["routed_scaling_factor"] == 1.5 and c["norm_topk_prob"] is True
    assert c["num_hash_layers"] == 1
    assert c["q_lora_rank"] == 32
    assert c["o_lora_rank"] == 16 and c["o_groups"] == 2
    assert c["qk_rope_head_dim"] == 8 and c["sliding_window"] == 16
    assert c["index_n_heads"] == 2 and c["index_head_dim"] == 16
    assert c["index_topk"] == 8
    assert c["compress_rope_theta"] == 160000.0
    assert c["rope_scaling"]["type"] == "yarn"
    assert c["rope_scaling"]["factor"] == 16.0
    assert c["rope_scaling"]["original_max_position_embeddings"] == 512
    assert c["hc_mult"] == 4 and c["hc_sinkhorn_iters"] == 5
    assert c["swiglu_limit"] == 10.0
    assert c["tie_word_embeddings"] is False
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    cache = model.make_cache()
    out = model(mx.array([[1, 2, 3]]), cache=cache)
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def _deepseek41_meta() -> dict:
    arch = "deepseek41"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 4
    m[f"{arch}.attention.head_count_kv"] = 1
    m[f"{arch}.attention.value_length"] = 16
    m[f"{arch}.expert_gating_func"] = 4
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 32
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_weights_scale"] = 1.5
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.hash_layer_count"] = 0
    m[f"{arch}.attention.q_lora_rank"] = 32
    m[f"{arch}.attention.output_lora_rank"] = 16
    m[f"{arch}.attention.output_group_count"] = 2
    m[f"{arch}.rope.dimension_count"] = 8
    m[f"{arch}.attention.sliding_window"] = 16
    m[f"{arch}.attention.indexer.head_count"] = 2
    m[f"{arch}.attention.indexer.key_length"] = 16
    m[f"{arch}.attention.indexer.top_k"] = 4
    # One entry per DSpark stage past the trunk; the synth truncates.
    m[f"{arch}.attention.compress_ratios"] = [0, 0, 2, 1, 0, 0]
    m[f"{arch}.attention.compress_rope_freq_base"] = 160000.0
    m[f"{arch}.rope.scaling.type"] = "yarn"
    m[f"{arch}.rope.scaling.factor"] = 16.0
    m[f"{arch}.rope.scaling.original_context_length"] = 512
    m[f"{arch}.rope.scaling.yarn_beta_fast"] = 32.0
    m[f"{arch}.rope.scaling.yarn_beta_slow"] = 1.0
    m[f"{arch}.hyper_connection.count"] = 4
    m[f"{arch}.hyper_connection.sinkhorn_iterations"] = 5
    m[f"{arch}.hyper_connection.epsilon"] = 1e-5
    m[f"{arch}.swiglu_clamp_exp"] = [10.0] * 4
    m[f"{arch}.vocab_size"] = VOCAB
    m[f"{arch}.engram.layer_ids"] = [1, 3]
    m[f"{arch}.engram.max_ngram_size"] = 4
    m[f"{arch}.engram.head_count"] = 2
    m[f"{arch}.engram.key_length"] = 8
    m[f"{arch}.engram.pad_id"] = 2
    m[f"{arch}.engram.multipliers"] = [3, 5, 7, 11, 13, 17, 19, 23]
    m[f"{arch}.engram.primes"] = _ENGRAM_PRIMES
    m[f"{arch}.engram.offsets"] = _ENGRAM_OFFSETS
    m[f"{arch}.engram.token_map"] = [(i * 7) % 11 for i in range(VOCAB)]
    return m


# Bucket ranges tile each table end to end, so the offsets are the running
# sum of the primes and the last one reaches the table's row count.
_ENGRAM_PRIMES = [7, 11, 13, 5, 17, 19, 23, 29, 31, 37, 41, 43]
_ENGRAM_OFFSETS = [0, 7, 18, 31, 36, 53, 0, 23, 52, 83, 120, 161]
_ENGRAM_ROWS = [72, 204]

_DEEPSEEK41_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.1.engram_embd.weight": [8, _ENGRAM_ROWS[0]],
    "blk.3.engram_embd.weight": [8, _ENGRAM_ROWS[1]],
    # Roles come from tensor presence: layer 2 owns the compressed KV and
    # the index keys, layers 2 and 3 compute their own top-k.
    "blk.2.attn_compressor_kv.weight": [64, 16],
    "blk.2.indexer.attn_k.weight": [16, 16],
    "blk.2.indexer.attn_q_b.weight": [32, 32],
    "blk.3.indexer.attn_q_b.weight": [32, 32],
}


def test_deepseek41_synth_instantiates():
    # DeepSeek-V4.1-Flash: the V4 skeleton plus engram n-gram memory on two
    # layers, roles derived from tensor presence, and compress_ratios cut to
    # the trunk. A forward proves config and model agree.
    import gmlx.models.deepseek_v41.model as deepseek_v41_model
    deepseek_v41_model.ensure_registered()

    c = synthesize_config(_deepseek41_meta(), tensor_shapes=_DEEPSEEK41_SHAPES)
    assert c["model_type"] == "deepseek_v41"
    assert c["num_hidden_layers"] == 4
    assert c["compress_ratios"] == [0, 0, 2, 1]
    assert c["kv_source_layers"] == [2]
    assert c["index_key_layers"] == [2]
    assert c["index_source_layers"] == [2, 3]
    assert c["num_hash_layers"] == 0
    assert c["scoring_func"] == "sqrtsoftplus"
    assert c["sliding_window"] == 16
    assert c["engram_layer_ids"] == [1, 3]
    assert c["engram_table_rows"] == _ENGRAM_ROWS
    assert c["engram_pad_id"] == 2
    assert c["engram_multipliers"] == [3, 5, 7, 11, 13, 17, 19, 23]
    assert c["engram_primes"] == _ENGRAM_PRIMES
    assert c["engram_offsets"] == _ENGRAM_OFFSETS
    assert len(c["engram_token_map"]) == VOCAB
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    cache = model.make_cache()
    out = model(mx.array([[1, 2, 3]]), cache=cache)
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_deepseek41_synth_rejects_buckets_that_miss_the_table():
    # The offsets and primes tile the table exactly; a table one row short
    # means the constants and the tensor disagree and every gather is wrong.
    shapes = dict(_DEEPSEEK41_SHAPES)
    shapes["blk.3.engram_embd.weight"] = [8, _ENGRAM_ROWS[1] - 1]
    with pytest.raises(ValueError, match="buckets reach row"):
        synthesize_config(_deepseek41_meta(), tensor_shapes=shapes)


def test_deepseek41_synth_needs_a_compressed_kv_owner():
    shapes = {k: v for k, v in _DEEPSEEK41_SHAPES.items()
              if "attn_compressor_kv" not in k}
    with pytest.raises(ValueError, match="no layer"):
        synthesize_config(_deepseek41_meta(), tensor_shapes=shapes)


# --- the ds4 conversion of the same model ---------------------------------

# key_length 8 values plus one E8M0 scale byte per block of 32.
_DS4_ENCODING = "e4m3_e8m0_32_row9"

# Same tables, raw bytes instead of a GGUF quant, plus the engram_kv shape
# the key_length derivation reads.
_DS4_SHAPES = dict(
    _DEEPSEEK41_SHAPES,
    **{"blk.1.engram_embd.weight": [9, _ENGRAM_ROWS[0]],
       "blk.3.engram_embd.weight": [9, _ENGRAM_ROWS[1]],
       "blk.1.engram_kv.weight": [48, 64]})   # in = cols x key_length


def _deepseek41_ds4_meta() -> dict:
    """The same header as ds4 writes it: HF-style key names, the engram
    dims and offsets left to be derived, and ds4's own encoding marker."""
    from gmlx.load.config_synth import _DEEPSEEK41_DS4_KEYS

    arch = "deepseek41"
    m = _deepseek41_meta()
    for src, dst in _DEEPSEEK41_DS4_KEYS.items():
        if f"{arch}.{dst}" in m:
            m[f"{arch}.{src}"] = m.pop(f"{arch}.{dst}")
    for derived in ("attention.value_length", "expert_gating_func",
                    "rope.scaling.type", "engram.max_ngram_size",
                    "engram.head_count", "engram.key_length",
                    "engram.offsets"):
        m.pop(f"{arch}.{derived}", None)
    m[f"{arch}.scoring_func"] = "sqrtsoftplus"
    m[f"{arch}.engram.encoding"] = _DS4_ENCODING
    return m


def test_deepseek41_ds4_dialect_matches_the_llamacpp_header():
    # Two conversions of one model. Only the row encoding differs; every
    # other field, including the offsets ds4 does not write, must agree.
    want = synthesize_config(_deepseek41_meta(),
                             tensor_shapes=_DEEPSEEK41_SHAPES)
    got = synthesize_config(_deepseek41_ds4_meta(), tensor_shapes=_DS4_SHAPES)
    assert got["engram_row_encoding"] == _DS4_ENCODING
    assert want["engram_row_encoding"] is None
    assert got["engram_offsets"] == _ENGRAM_OFFSETS
    del got["engram_row_encoding"], want["engram_row_encoding"]
    assert got == want


def test_deepseek41_ds4_dialect_reads_a_ggufreader(tmp_path):
    """The shim rewrites keys, so a gguf-py reader must be decoded to a
    dict first: every caller shape of the dual-mode API synthesizes."""
    from gguf import GGUFReader, GGUFWriter

    meta = _deepseek41_ds4_meta()
    path = tmp_path / "ds4.gguf"
    w = GGUFWriter(str(path), meta["general.architecture"])
    for k, v in meta.items():
        if k == "general.architecture":
            continue
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            (w.add_int32 if v < 0 else w.add_uint32)(k, v)
        elif isinstance(v, float):
            w.add_float64(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        else:
            w.add_array(k, list(v))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    want = synthesize_config(meta, tensor_shapes=_DS4_SHAPES)
    got = synthesize_config(GGUFReader(str(path)), tensor_shapes=_DS4_SHAPES)
    assert got.keys() == want.keys()
    for k, v in want.items():
        if isinstance(v, float) or (
                isinstance(v, list) and v and isinstance(v[0], float)):
            assert got[k] == pytest.approx(v), k
        else:
            assert got[k] == v, k


def test_deepseek41_ds4_dialect_leaves_a_llamacpp_header_alone():
    # Detection keys on ds4's own markers, so a rename on the llama.cpp
    # side cannot make this misfire.
    from gmlx.load.config_synth import _deepseek41_dialect

    meta = _deepseek41_meta()
    assert _deepseek41_dialect(meta, _DEEPSEEK41_SHAPES) is meta


def test_deepseek41_ds4_row_encoding_must_match_the_table():
    shapes = dict(_DS4_SHAPES)
    shapes["blk.1.engram_embd.weight"] = [8, _ENGRAM_ROWS[0]]
    with pytest.raises(ValueError, match="row"):
        synthesize_config(_deepseek41_ds4_meta(), tensor_shapes=shapes)


def test_deepseek41_ds4_rejects_an_unknown_gate():
    meta = _deepseek41_ds4_meta()
    meta["deepseek41.scoring_func"] = "softmax"
    with pytest.raises(ValueError, match="sqrt-softplus"):
        synthesize_config(meta, tensor_shapes=_DS4_SHAPES)


def _qwen4exp_meta(with_indexer: bool = True, with_ple: bool = True) -> dict:
    arch = "qwen4exp"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 4
    m[f"{arch}.attention.head_count"] = 4
    m[f"{arch}.attention.head_count_kv"] = 2
    m[f"{arch}.attention.key_length"] = 16
    m[f"{arch}.attention.value_length"] = 16
    m[f"{arch}.rope.freq_base"] = 10000000.0
    m[f"{arch}.rope.dimension_count"] = 8      # partial rotary 8 of 16
    m[f"{arch}.rope.dimension_sections"] = [3, 3, 2, 0]
    m[f"{arch}.full_attention_interval"] = 4
    m[f"{arch}.ssm.conv_kernel"] = 4
    m[f"{arch}.ssm.state_size"] = 32
    m[f"{arch}.ssm.group_count"] = 2           # k heads
    m[f"{arch}.ssm.time_step_rank"] = 4        # v heads
    m[f"{arch}.ssm.inner_size"] = 128          # 4 v heads x 32
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 16
    m[f"{arch}.expert_shared_feed_forward_length"] = 16
    m[f"{arch}.hyper_connection.count"] = 4
    m[f"{arch}.hyper_connection.low_rank"] = 8
    if with_indexer:
        m[f"{arch}.attention.indexer.head_count"] = 2
        m[f"{arch}.attention.indexer.key_length"] = 32
        m[f"{arch}.attention.indexer.top_k"] = 8     # 2 blocks of 4
        m[f"{arch}.attention.compress_ratios"] = [0, 0, 0, 4]
    if with_ple:
        m[f"{arch}.ple.layers"] = [1]
        m[f"{arch}.ple.ngram_size"] = 3
        m[f"{arch}.ple.heads_per_ngram"] = 8
        m[f"{arch}.ple.conv_kernel"] = 4
        m[f"{arch}.ple.eos_token_id"] = 1
        m[f"{arch}.ple.image_token_id"] = 2
        m[f"{arch}.embedding_length_per_layer_input"] = 8
        # the real 45-bit multipliers: the hash must survive the KV round trip
        m[f"{arch}.ple.layer_multipliers"] = [
            23703573157769, 20109073645365, 8052911324071]
        m[f"{arch}.ple.head_offsets"] = [50 * i for i in range(16)]
        m[f"{arch}.ple.head_vocab_sizes"] = [50] * 16
    return m


# conv_dim = 2 * (2 k heads x 32) + 128 = 256; shapes in GGUF native order.
_QWEN4EXP_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.ssm_conv1d.weight": [4, 256],
    "blk.0.ssm_norm.weight": [32],
    "blk.0.ssm_a": [4],
    "per_layer_token_embd.weight": [8, 800],
}


def _qwen4exp_trace(monkeypatch, m) -> dict:
    """Record the last position of each decoder layer's output, each MoE
    router's gates, and each QSA indexer's block scores and selection."""
    rec: dict = {"layer": [], "gates": [], "qsa": []}
    layer_call, moe_call, select = (m.DecoderLayer.__call__,
                                    m.SparseMoeBlock.__call__,
                                    m.QSAIndexer.select)

    def layer(self, h, *a, **k):
        y = layer_call(self, h, *a, **k)
        rec["layer"].append(y[0, -1])
        return y

    def moe(self, x):
        rec["gates"].append(
            mx.softmax(self.gate(x), axis=-1, precise=True)[0, -1])
        return moe_call(self, x)

    def sel(self, x, ik_all, cache, offset, **k):
        r = select(self, x, ik_all, cache, offset, **k)
        if r is not None:
            # A cached call passes the stream length and no raw keys.
            key_len = k.get("key_len")
            n = (ik_all.shape[1] if key_len is None else key_len) // self.ratio
            blocks = (cache.finished_blocks(n, self.finish_blocks)
                      if cache is not None
                      else self.finish_blocks(ik_all[:, :n * self.ratio], 0))
            rec["qsa"].append((self.scores(x, blocks, offset)[0, -1],
                               r[0][0, -1]))
        return r

    monkeypatch.setattr(m.DecoderLayer, "__call__", layer)
    monkeypatch.setattr(m.SparseMoeBlock, "__call__", moe)
    monkeypatch.setattr(m.QSAIndexer, "select", sel)
    return rec


def test_qwen4exp_synth_instantiates(monkeypatch):
    # Qwen3.8-Flash-Next: qwen35 GDN hybrid + hyper-connections + QSA sparse
    # attention + PLE n-gram hash embeddings. A tiny prefill + decode through
    # all four mechanisms (the 12-token prefill crosses the 2-block sparse
    # budget) proves config/model agree, and that the cached step matches a
    # full recompute.
    import gmlx.models.qwen4_exp.model as qwen4_exp_model
    qwen4_exp_model.ensure_registered()
    # On M5 the full forward's f32 GEMMs run at TF32 and the step's GEMVs
    # are exact, so a router gate differs ~5e-5 between the two forwards.
    # Random weights can put two experts that close at the top-k edge, and
    # the step then routes to the other expert and the logits drift ~3e-2.
    # This seed routes every layer by 1.4e-2 or more and scores the QSA
    # blocks 1.6 apart, on the GPU and the CPU; 21 of the seeds 0 to 79 route
    # some layer by less than 1e-3. The test asserts both margins before it
    # compares the paths.
    mx.random.seed(61)

    c = synthesize_config(_qwen4exp_meta(), tensor_shapes=_QWEN4EXP_SHAPES)
    assert c["model_type"] == "qwen4_exp"
    assert c["linear_num_value_heads"] == 4 and c["linear_num_key_heads"] == 2
    assert c["linear_key_head_dim"] == 32 and c["linear_value_head_dim"] == 32
    assert c["kv_head_layout"] == "tiled"
    assert c["partial_rotary_factor"] == pytest.approx(0.5)
    assert c["mrope_section"] == [3, 3, 2]
    assert c["num_experts"] == 8 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 16
    assert c["shared_expert_intermediate_size"] == 16
    assert c["hc_count"] == 4 and c["hc_lowrank"] == 8
    assert c["compress_ratios"] == [0, 0, 0, 4]
    assert c["indexer_n_heads"] == 2 and c["indexer_head_dim"] == 32
    assert c["indexer_budget"] == 8
    assert c["ple_layer_ids"] == [1] and c["ple_ngram_size"] == 3
    assert c["ple_heads_per_ngram"] == 8 and c["ple_conv_kernel"] == 4
    assert c["ple_eos_token_id"] == 1 and c["ple_image_token_id"] == 2
    assert c["ple_layer_multipliers"] == [
        23703573157769, 20109073645365, 8052911324071]
    assert len(c["ple_head_offsets"]) == 16
    assert c["ple_embed_dim"] == 8 and c["ple_table_rows"] == 800
    assert c["tie_word_embeddings"] is False
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    assert [layer.is_linear for layer in model.layers] == [True, True, True, False]
    assert "ple" in model.layers[1] and "ple_embed" in model.model
    cache = model.make_cache()
    ids = mx.array([[3, 5, 7, 1, 9, 2, 4, 6, 8, 10, 11, 12]])
    out = model(ids, cache=cache)
    mx.eval(out)
    assert out.shape == (1, 12, VOCAB)
    trace = _qwen4exp_trace(monkeypatch, qwen4_exp_model)
    step = mx.array([[13]])
    out = model(step, cache=cache)
    mx.eval(out)
    at_step = {k: list(v) for k, v in trace.items()}
    for v in trace.values():
        v.clear()
    full = model(mx.concatenate([ids, step], axis=1))
    mx.eval(full)
    k = c["num_experts_per_tok"]
    for g_step, g_full in zip(at_step["gates"], trace["gates"], strict=True):
        top = mx.sort(g_step)[::-1]
        assert (top[k - 1] - top[k]).item() > 1e-3, "near-tie router"
        assert (sorted(mx.argsort(-g_step)[:k].tolist())
                == sorted(mx.argsort(-g_full)[:k].tolist()))
    (s_step, sel_step), (_s, sel_full) = at_step["qsa"] + trace["qsa"]
    top = sorted(s_step.tolist(), reverse=True)
    assert top[1] - top[2] > 0.05, "near-tie QSA blocks"
    assert sorted(sel_step.tolist()) == sorted(sel_full.tolist())
    # Not 1e-4: the TF32 full forward against the exact step drifts 1.1e-3
    # across the 4 layers at this seed (7e-7 on the CPU).
    for h_step, h_full in zip(at_step["layer"], trace["layer"], strict=True):
        assert mx.abs(h_full - h_step).max().item() < 2e-3
    assert mx.abs(full[0, -1] - out[0, -1]).max().item() < 2e-3
    assert cache[3].offset == 13 and cache[3].n_blocks == 3


def test_qwen4exp_synth_dense_without_indexer_and_ple():
    # No indexer keys and no ple.layers: every attention layer is dense and no
    # PLE block is built (llama.cpp builds the same dense graph).
    import gmlx.models.qwen4_exp.model as qwen4_exp_model
    qwen4_exp_model.ensure_registered()
    shapes = {k: v for k, v in _QWEN4EXP_SHAPES.items()
              if k != "per_layer_token_embd.weight"}
    c = synthesize_config(_qwen4exp_meta(with_indexer=False, with_ple=False),
                          tensor_shapes=shapes)
    assert c["compress_ratios"] == [0, 0, 0, 0] and c["ple_layer_ids"] == []
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    assert "ple" not in model.layers[1] and "ple_embed" not in model.model
    assert "indexer" not in model.layers[3].self_attn


def test_qwen4exp_requires_hyper_connection_keys():
    m = _qwen4exp_meta()
    del m["qwen4exp.hyper_connection.count"]
    with pytest.raises(ValueError, match="hyper_connection.count"):
        synthesize_config(m, tensor_shapes=_QWEN4EXP_SHAPES)


def test_qwen4exp_ple_needs_table_and_hash_constants():
    m = _qwen4exp_meta()
    shapes = {k: v for k, v in _QWEN4EXP_SHAPES.items()
              if k != "per_layer_token_embd.weight"}
    with pytest.raises(ValueError, match="per_layer_token_embd"):
        synthesize_config(m, tensor_shapes=shapes)
    del m["qwen4exp.ple.layer_multipliers"]
    with pytest.raises(ValueError, match="layer_multipliers"):
        synthesize_config(m, tensor_shapes=_QWEN4EXP_SHAPES)


def _qwen4_dense_meta(ff) -> dict:
    m = _qwen4exp_meta(with_ple=False)
    for key in ("expert_count", "expert_used_count",
                "expert_feed_forward_length",
                "expert_shared_feed_forward_length"):
        del m[f"qwen4exp.{key}"]
    m["qwen4exp.feed_forward_length"] = ff
    return m


@pytest.mark.parametrize("ff,widths", [(48, [48] * 4),
                                       ([32, 48, 64, 80], [32, 48, 64, 80])])
def test_qwen4_dense_runs_a_glu_per_layer(ff, widths):
    # Qwen4 dense GGUFs (Qwen4ForCausalLM) carry no expert keys: every
    # layer is a SiLU GLU, its width per layer when feed_forward_length is
    # an array. The cached step must match a full recompute.
    import gmlx.models.qwen4_exp.model as qwen4_exp_model
    qwen4_exp_model.ensure_registered()
    mx.random.seed(3)
    shapes = {k: v for k, v in _QWEN4EXP_SHAPES.items()
              if k != "per_layer_token_embd.weight"}
    c = synthesize_config(_qwen4_dense_meta(ff), tensor_shapes=shapes)
    assert c["num_experts"] == 0 and c["intermediate_size"] == widths
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    for layer, width in zip(model.layers, widths, strict=True):
        assert isinstance(layer.mlp, qwen4_exp_model.MLP)
        assert layer.mlp.gate_proj.weight.shape == (width, 64)
    ids = mx.array([[3, 5, 7, 1, 9, 2, 4, 6, 8, 10, 11, 12]])
    cache = model.make_cache()
    mx.eval(model(ids, cache=cache))
    step = model(mx.array([[13]]), cache=cache)
    full = model(mx.concatenate([ids, mx.array([[13]])], axis=1))
    assert mx.abs(full[0, -1] - step[0, -1]).max().item() < 2e-3


def test_qwen4_dense_needs_a_ffn_width():
    m = _qwen4_dense_meta(48)
    del m["qwen4exp.feed_forward_length"]
    with pytest.raises(ValueError, match="feed_forward_length"):
        synthesize_config(m, tensor_shapes=_QWEN4EXP_SHAPES)


def test_a_qwen4_file_keeps_mapped_experts_and_drafts_two(monkeypatch):
    # A Qwen4 GGUF has Flash-Next's arch. Its tokenizer pre-type keeps the
    # expert store off by default, for the model, its vision wrapper and
    # its MTP head, and picks the two-draft ladder.
    from types import SimpleNamespace

    import gmlx.models.qwen4_exp.model as qwen4_exp_model
    from gmlx.load import expert_store as es
    from gmlx.models.qwen4_exp import mtp

    monkeypatch.delenv("GMLX_MOE_EXPERT_STORE", raising=False)
    monkeypatch.delenv("GMLX_Q4_MTP_LADDER", raising=False)
    models = {}
    for pre, mode, ladder in (("qwen4", None, ((0.9, 3), (0.5, 2), (0.0, 1))),
                              ("qwen35", ("full", 0), mtp.draft_ladder())):
        m = _qwen4exp_meta()
        m["tokenizer.ggml.pre"] = pre
        c = synthesize_config(m, tensor_shapes=_QWEN4EXP_SHAPES)
        args = qwen4_exp_model.ModelArgs.from_dict(c)
        model = SimpleNamespace(model_type=args.model_type, args=args)
        head = SimpleNamespace(config=SimpleNamespace(text=args))
        for holder in (model, SimpleNamespace(language_model=model), head):
            assert es.store_mode(es.default_type_of(holder)) == mode
        assert mtp.draft_ladder(args.tokenizer_pre) == ladder
        models[pre] = model
    assert mtp.default_block_size("qwen4") == mtp.BLOCK_FIXED
    monkeypatch.setenv("GMLX_MOE_EXPERT_STORE", "full")
    monkeypatch.setenv("GMLX_Q4_MTP_LADDER", "0:3")
    assert es.store_mode(es.default_type_of(models["qwen4"])) == ("full", 0)
    assert mtp.draft_ladder("qwen4") == ((0.0, 3),)


def test_qwen4_recurrent_layers_set_the_layer_types():
    # Qwen4 files write the layer schedule as recurrent_layers, which need
    # not follow full_attention_interval. The list wins, as in llama.cpp.
    import gmlx.models.qwen4_exp.model as qwen4_exp_model
    qwen4_exp_model.ensure_registered()
    m = _qwen4exp_meta(with_ple=False)
    m["qwen4exp.attention.recurrent_layers"] = [True, False, True, False]
    m["qwen4exp.attention.compress_ratios"] = [0, 4, 0, 4]
    shapes = {k: v for k, v in _QWEN4EXP_SHAPES.items()
              if k != "per_layer_token_embd.weight"}
    c = synthesize_config(m, tensor_shapes=shapes)
    assert c["layer_types"] == ["linear_attention", "full_attention",
                                "linear_attention", "full_attention"]
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    assert [layer.is_linear for layer in model.layers] == [True, False,
                                                           True, False]
    # The list stands alone: no interval needed.
    del m["qwen4exp.full_attention_interval"]
    assert synthesize_config(m, tensor_shapes=shapes)["layer_types"] == \
        c["layer_types"]
    # One value covers every layer, as llama.cpp reads it.
    m["qwen4exp.attention.recurrent_layers"] = True
    assert synthesize_config(m, tensor_shapes=shapes)["layer_types"] == \
        ["linear_attention"] * 4
    m["qwen4exp.attention.recurrent_layers"] = [True, False]
    with pytest.raises(ValueError, match="recurrent_layers"):
        synthesize_config(m, tensor_shapes=shapes)


def test_deepseek4_layer_count_not_nextn_subtracted():
    # nextn_predict_layers=1 is in the metadata but the MTP layer ships in a
    # separate GGUF - block_count already excludes it. The universal
    # `num_hidden_layers = block_count - nextn` cut (right for glm4moe/glm-dsa,
    # whose MTP layer is IN the file) must be undone, and compress_ratios
    # (block_count + nextn entries; tail = the MTP layer's) truncated.
    c = synthesize_config(_deepseek4_meta(), tensor_shapes=_DEEPSEEK4_SHAPES)
    assert c["num_hidden_layers"] == 3            # not 2
    assert c["compress_ratios"] == [0, 128, 4]    # MTP tail entry dropped
    assert c["num_nextn_predict_layers"] == 1


def test_deepseek4_non_sqrtsoftplus_gating_rejected():
    # The vendored model implements gating func 4 (sqrt-softplus) only; a
    # sigmoid-gated GGUF must refuse loudly, not mis-gate silently.
    m = _deepseek4_meta()
    m["deepseek4.expert_gating_func"] = 2
    with pytest.raises(ValueError, match="expert_gating_func"):
        synthesize_config(m, tensor_shapes=_DEEPSEEK4_SHAPES)


def test_deepseek4_nonuniform_swiglu_clamp_rejected():
    # swiglu_clamp_exp is a per-layer GGUF array but the model class takes one
    # scalar; a non-uniform array would silently mis-clamp -> hard error.
    m = _deepseek4_meta()
    m["deepseek4.swiglu_clamp_exp"] = [10.0, 8.0, 10.0, 10.0]
    with pytest.raises(ValueError, match="swiglu_clamp_exp"):
        synthesize_config(m, tensor_shapes=_DEEPSEEK4_SHAPES)


def test_deepseek4_short_compress_ratios_rejected():
    # Fewer ratio entries than layers means the GGUF is malformed (every layer
    # needs an attention variant); building anyway would mis-shape the stack.
    m = _deepseek4_meta()
    m["deepseek4.attention.compress_ratios"] = [0, 128]
    with pytest.raises(ValueError, match="compress_ratios"):
        synthesize_config(m, tensor_shapes=_DEEPSEEK4_SHAPES)


def _glm4moe_meta() -> dict:
    arch = "glm4moe"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 3                  # 2 real + 1 MTP
    m[f"{arch}.nextn_predict_layers"] = 1         # -> num_hidden_layers = 2
    m[f"{arch}.rope.dimension_count"] = 8         # partial rotary 8/16 = 0.5
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 32
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.leading_dense_block_count"] = 1    # layer 0 dense, layer 1 MoE
    m[f"{arch}.expert_group_count"] = 2
    m[f"{arch}.expert_group_used_count"] = 2
    m[f"{arch}.expert_weights_scale"] = 2.5
    m[f"{arch}.expert_weights_norm"] = True
    return m


def test_glm4moe_synth_instantiates():
    # GLM-4.5/4.6: standard MHA (partial rotary, qk-norm from tensor inventory)
    # + V3-style fine-grained MoE; the MTP layer is excluded from num_hidden_layers.
    c = synthesize_config(
        _glm4moe_meta(),
        tensor_shapes={"output.weight": [64, VOCAB],
                       "blk.0.attn_q_norm.weight": [16]})
    assert c["model_type"] == "glm4_moe"
    assert c["num_hidden_layers"] == 2            # 3 blocks - 1 nextn
    assert c["partial_rotary_factor"] == 0.5      # rope_dim 8 / head_dim 16
    assert c["use_qk_norm"] is True               # attn_q_norm tensor present
    assert c["n_routed_experts"] == 8 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 32 and c["first_k_dense_replace"] == 1
    assert c["n_group"] == 2 and c["topk_group"] == 2
    assert c["scoring_func"] == "sigmoid" and c["topk_method"] == "noaux_tc"
    assert c["rope_scaling"] is None              # no yarn => explicit None (required field)
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_glm4moe_qk_norm_absent_when_no_tensor():
    # use_qk_norm is inventory-driven: no attn_q_norm tensor => False.
    c = synthesize_config(_glm4moe_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})
    assert c["use_qk_norm"] is False


def _gpt_oss_meta() -> dict:
    arch = "gpt-oss"
    m = _base_meta(arch)
    # gpt-oss has no dense MLP; the SwitchGLU hidden dim is the *expert* width.
    m[f"{arch}.expert_count"] = 4
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 32
    m[f"{arch}.attention.sliding_window"] = 8
    # YaRN rope (as shipped): type + factor + original context length.
    m[f"{arch}.rope.scaling.type"] = "yarn"
    m[f"{arch}.rope.scaling.factor"] = 32.0
    m[f"{arch}.rope.scaling.original_context_length"] = 4096
    return m


def test_gpt_oss_synth_instantiates():
    # gpt-oss: MoE (no dense MLP) with per-head sinks, alternating sliding/full
    # attention, and YaRN rope. The MXFP4 experts are a load-time concern; here
    # the unquantized model must build + forward from the synthesized config.
    c = synthesize_config(_gpt_oss_meta(),
                          tensor_shapes={"output.weight": [64, VOCAB]})
    assert c["model_type"] == "gpt_oss"
    assert c["num_local_experts"] == 4 and c["num_experts_per_tok"] == 2
    # intermediate_size is the EXPERT width (expert_feed_forward_length), not the
    # universal feed_forward_length - gpt-oss has no dense MLP.
    assert c["intermediate_size"] == 32
    assert c["sliding_window"] == 8
    assert c["head_dim"] == 16                    # key_length
    assert c["rope_theta"] == 10000.0
    assert c["rope_scaling"]["type"] == "yarn"
    assert c["rope_scaling"]["factor"] == 32.0
    assert c["rope_scaling"]["original_max_position_embeddings"] == 4096
    # Per-layer pattern: sliding (even) / full (odd), starting sliding.
    assert c["layer_types"] == ["sliding_attention", "full_attention"]
    # vocab from the lm_head rows (untied: output.weight present).
    assert c["vocab_size"] == VOCAB and c["tie_word_embeddings"] is False
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_unsupported_but_mapped_arch_raises_not_implemented(monkeypatch):
    # An arch can be mapped to an mlx-lm model_type before its synthesizer
    # lands; that interim state must hard-fail with NotImplementedError, not
    # silently emit a half-built config. Every shipped arch currently has a
    # synthesizer, so inject a fake mapping to exercise the branch.
    import gmlx.load.config_synth as cs
    monkeypatch.setitem(cs.GGUF_ARCH_TO_MODEL_TYPE, "_fake_pending", "llama")
    with pytest.raises(NotImplementedError):
        synthesize_config({"general.architecture": "_fake_pending"},
                          tensor_shapes={})


def test_unmapped_arch_raises_value_error():
    with pytest.raises(ValueError):
        synthesize_config({"general.architecture": "not-a-real-arch"},
                          tensor_shapes={})


# dual-mode: GGUFReader path == decoded-dict path
def test_reader_and_dict_paths_agree(tmp_path):
    """The KV-access helpers must yield an identical config whether ``meta`` is
    a gguf-py GGUFReader or the decoded dict from ``kq.load_gguf``."""
    from gguf import GGUFWriter, GGUFReader, GGMLQuantizationType as GT
    import numpy as np

    arch = "qwen2"
    meta = _meta_for(arch)

    # Write the same scalar values into a real GGUF (+ a token_embd tensor so
    # the file is well-formed and the tie probe has an inventory to look at).
    p = tmp_path / "dual.gguf"
    w = GGUFWriter(str(p), arch)  # sets general.architecture
    w.add_uint32(f"{arch}.embedding_length", 64)
    w.add_uint32(f"{arch}.block_count", 2)
    w.add_uint32(f"{arch}.attention.head_count", 4)
    w.add_uint32(f"{arch}.attention.head_count_kv", 2)
    w.add_uint32(f"{arch}.feed_forward_length", 128)
    w.add_uint32(f"{arch}.context_length", 1024)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32(f"{arch}.attention.key_length", 16)
    w.add_float32(f"{arch}.rope.freq_base", 10000.0)
    w.add_array("tokenizer.ggml.tokens", ["t"] * VOCAB)
    w.add_tensor("token_embd.weight",
                 np.zeros((VOCAB, 64), dtype=np.float32), raw_dtype=GT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    reader = GGUFReader(str(p), "r")
    from_reader = synthesize_config(reader)  # shapes derived from reader.tensors
    from_dict = synthesize_config(meta, tensor_shapes={"token_embd.weight": [64, VOCAB]})

    assert set(from_reader) == set(from_dict)
    for k in from_reader:
        a, b = from_reader[k], from_dict[k]
        if isinstance(a, float) or isinstance(b, float):
            # GGUF stores eps as float32; the decoded dict carries a Python
            # float - compare numerically, not bit-for-bit.
            assert a == pytest.approx(b, rel=1e-6), k
        else:
            assert a == b, k


def _write_meta_gguf(path, arch: str, meta: dict) -> None:
    """Write a decoded-dict fixture into a real GGUF, typed KV by KV, so the
    GGUFReader path sees genuine BOOL / array-typed fields."""
    from gguf import GGUFWriter
    import numpy as np

    w = GGUFWriter(str(path), arch)  # sets general.architecture
    for k, v in meta.items():
        if k == "general.architecture":
            continue
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, str):
            w.add_string(k, v)
        else:
            w.add_array(k, v)
    w.add_tensor("token_embd.weight",
                 np.zeros((VOCAB, 64), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _assert_configs_equal(a: dict, b: dict) -> None:
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], float) or isinstance(b[k], float):
            # GGUF stores floats as float32; the decoded dict carries Python
            # floats - compare numerically, not bit-for-bit.
            assert a[k] == pytest.approx(b[k], rel=1e-6), k
        else:
            assert a[k] == b[k], k


def test_reader_and_dict_paths_agree_bool_and_array_kvs(tmp_path):
    """Same dual-mode contract for the typed KVs the qwen2 case never touches:
    a real GGUF BOOL (expert_weights_norm), an int array (per-layer
    head_count_kv), and a bool array (recurrent_layers)."""
    from gguf import GGUFReader

    # bool KV: qwen3moe expert_weights_norm=False (False so the read value is
    # distinguishable from the absent-KV default of True).
    m = _base_meta("qwen3moe")
    m["qwen3moe.expert_count"] = 4
    m["qwen3moe.expert_used_count"] = 2
    m["qwen3moe.expert_feed_forward_length"] = 64
    m["qwen3moe.expert_weights_norm"] = False

    # int-array KV: granitehybrid per-layer head_count_kv (0 => mamba layer).
    gh = _granitehybrid_meta()
    assert gh["granitehybrid.attention.head_count_kv"] == [0, 2]

    # bool-array KV: qwen3next explicit recurrent_layers schedule.
    qn = _qwen3next_meta()
    qn["qwen3next.attention.recurrent_layers"] = [True, True, True, False]

    for arch, meta in [("qwen3moe", m), ("granitehybrid", gh),
                       ("qwen3next", qn)]:
        p = tmp_path / f"{arch}.gguf"
        _write_meta_gguf(p, arch, meta)
        from_reader = synthesize_config(GGUFReader(str(p), "r"))
        from_dict = synthesize_config(
            meta, tensor_shapes={"token_embd.weight": [64, VOCAB]})
        _assert_configs_equal(from_reader, from_dict)

    # The typed KVs were actually read (not defaulted) on the reader path.
    m_cfg = synthesize_config(
        GGUFReader(str(tmp_path / "qwen3moe.gguf"), "r"))
    assert m_cfg["norm_topk_prob"] is False
    gh_cfg = synthesize_config(
        GGUFReader(str(tmp_path / "granitehybrid.gguf"), "r"))
    assert gh_cfg["layer_types"] == ["mamba", "attention"]
    assert gh_cfg["num_key_value_heads"] == 2
    qn_cfg = synthesize_config(
        GGUFReader(str(tmp_path / "qwen3next.gguf"), "r"))
    assert qn_cfg["full_attention_interval"] == 4


def test_hunyuan_norm_topk_patch():
    # mlx-lm's hunyuan.MoeBlock omits the norm_topk_prob rescale that the HF
    # reference and llama.cpp's hunyuan-moe graph both apply; the loader patch
    # adds it. On real A13B the missing rescale degenerates generation from
    # the first token, so pin the patch's exact semantics: stock output with
    # scores renormalized to sum to 1 over the selected top-k.
    from gmlx.load.loader import _patch_hunyuan_norm_topk
    from gmlx._vendor.mlx_lm.models.hunyuan import MoeBlock

    c = synthesize_config(_hunyuan_meta(), tensor_shapes=_HUNYUAN_SHAPES)
    Model, ModelArgs = _get_classes(c)
    mx.random.seed(0)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())

    blocks = [m for m in model.modules() if type(m) is MoeBlock]
    assert blocks, "fixture has no MoeBlock"
    blk = blocks[0]
    x = mx.random.normal((1, 3, c["hidden_size"]))

    # manual reference: stock routing math + the renormalization
    gates = mx.softmax(blk.gate(x), axis=-1, precise=True)
    k = blk.top_k
    inds = mx.argpartition(-gates, kth=k - 1, axis=-1)[..., :k]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    ref = (blk.switch_mlp(x, inds)
           * scores[..., None].astype(mx.float32)).sum(axis=-2)
    if blk.use_shared_mlp:
        ref = ref + blk.shared_mlp(x)

    _patch_hunyuan_norm_topk(model)
    assert type(blk).__name__ == "_NormTopKMoE"
    assert all(type(m).__name__ == "_NormTopKMoE"
               for m in model.modules() if isinstance(m, MoeBlock))
    out = blk(x)
    mx.eval(ref, out)
    assert mx.allclose(ref.astype(mx.float32), out.astype(mx.float32),
                       atol=1e-5, rtol=1e-5)


def test_zero_count_guard_is_a_named_refusal():
    # A corrupt GGUF declaring head_count=0 reaches a division somewhere in
    # per-arch synthesis; the entry points must surface a ValueError (clean
    # CLI error), not a ZeroDivisionError traceback.
    from gmlx.load.config_synth import _zero_count_guard

    @_zero_count_guard
    def synth():
        return 1 // 0

    with pytest.raises(ValueError, match="zero head/expert"):
        synth()


def test_mistral3_without_yarn_factor_is_plain_rope():
    """A mistral3 GGUF with no rope.scaling.factor KV must not emit
    type=yarn (mlx-lm's yarn init KeyErrors on the missing factor)."""
    m = _base_meta("mistral3")
    c = synthesize_config(m, tensor_shapes={})
    rp = c["rope_parameters"]
    assert rp["type"] == "default" and rp["rope_type"] == "default"
    assert "factor" not in rp
    assert rp["rope_theta"] == 10000.0
    assert rp["llama_4_scaling_beta"] == 0.0
    assert rp["original_max_position_embeddings"] == 1024


def test_mistral3_with_yarn_factor_keeps_yarn():
    m = _base_meta("mistral3")
    m["mistral3.rope.scaling.type"] = "yarn"
    m["mistral3.rope.scaling.factor"] = 4.0
    m["mistral3.rope.scaling.original_context_length"] = 256
    c = synthesize_config(m, tensor_shapes={})
    rp = c["rope_parameters"]
    assert rp["type"] == "yarn" and rp["factor"] == 4.0
    assert rp["original_max_position_embeddings"] == 256


@pytest.mark.parametrize("scaling_type", [None, "linear"])
def test_mistral3_factor_under_a_linear_type_is_linear(scaling_type):
    """llama.cpp reads a missing type as linear; a factor alone is not yarn."""
    m = _base_meta("mistral3")
    if scaling_type:
        m["mistral3.rope.scaling.type"] = scaling_type
    m["mistral3.rope.scaling.factor"] = 4.0
    c = synthesize_config(m, tensor_shapes={})
    rp = c["rope_parameters"]
    assert rp["type"] == "linear" and rp["factor"] == 4.0


def test_qwen3_rope_scaling_none_omitted():
    m = _base_meta("qwen3")
    m["qwen3.rope.scaling.type"] = "none"
    c = synthesize_config(m, tensor_shapes={})
    assert "rope_scaling" not in c


def _qwen3vl_meta() -> dict:
    """A Qwen3-VL text header, shrunk: the qwen3vl key prefix, a rope base
    that is not the qwen3 one, the four rotary axis widths, the deepstack
    count, and no rope.dimension_count key."""
    m = _base_meta("qwen3vl")
    m["qwen3vl.rope.freq_base"] = 5000000.0
    m["qwen3vl.rope.dimension_sections"] = [4, 2, 2, 0]
    m["qwen3vl.n_deepstack_layers"] = 3
    return m


# Untied head and per-head qk-norms, as the Qwen3 dense layout has them.
_QWEN3VL_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_norm.weight": [16],
    "blk.0.attn_k_norm.weight": [16],
}


def test_qwen3vl_text_synth_reads_its_own_prefix():
    c = synthesize_config(_qwen3vl_meta(), tensor_shapes=_QWEN3VL_SHAPES)
    assert c["model_type"] == "qwen3"
    assert c["hidden_size"] == 64
    assert c["num_hidden_layers"] == 2
    assert c["num_attention_heads"] == 4
    assert c["num_key_value_heads"] == 2
    assert c["intermediate_size"] == 128
    assert c["head_dim"] == 16
    assert c["max_position_embeddings"] == 1024
    assert c["rms_norm_eps"] == 1e-6
    assert c["vocab_size"] == VOCAB
    assert c["tie_word_embeddings"] is False
    # the base is the file's, not the qwen3 class default.
    assert c["rope_theta"] == 5000000.0
    # the text class has one rotary axis: the sections stay out of its
    # config, and so does the deepstack count.
    assert "rope_scaling" not in c
    assert "mrope_section" not in c
    assert "n_deepstack_layers" not in c


def test_qwen3vl_text_synth_builds_the_qwen3_class():
    from gmlx._vendor.mlx_lm.models import qwen3

    config = synthesize_config(_qwen3vl_meta(), tensor_shapes=_QWEN3VL_SHAPES)
    Model, ModelArgs = _get_classes(config)
    assert Model is qwen3.Model
    model = Model(ModelArgs.from_dict(config))
    names = {k for k, _ in tree_flatten(model.parameters())}
    assert "lm_head.weight" in names
    assert "model.layers.0.self_attn.q_norm.weight" in names
    out = model(mx.array([[1, 2, 3]]))
    mx.eval(out)
    assert out.shape == (1, 3, VOCAB)


def test_qwen3vl_text_synth_does_not_read_the_qwen3_prefix():
    # A header that carries its fields under qwen3.* is not a qwen3vl header.
    m = {k.replace("qwen3vl.", "qwen3."): v for k, v in _qwen3vl_meta().items()}
    m["general.architecture"] = "qwen3vl"
    with pytest.raises(ValueError, match="qwen3vl.embedding_length"):
        synthesize_config(m, tensor_shapes=_QWEN3VL_SHAPES)


def test_qwen3vl_rope_scaling_none_omitted():
    m = _qwen3vl_meta()
    m["qwen3vl.rope.scaling.type"] = "none"
    c = synthesize_config(m, tensor_shapes=_QWEN3VL_SHAPES)
    assert "rope_scaling" not in c


def _muse_glimmer_meta() -> dict:
    arch = "muse-glimmer"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 4
    m[f"{arch}.attention.sliding_window"] = 512
    # 3-of-4 sliding, matching the shipped [T,T,T,F] schedule.
    m[f"{arch}.attention.sliding_window_pattern"] = [True, True, True, False]
    m[f"{arch}.logit_scale"] = 0.19611613
    m[f"{arch}.final_logit_softcapping"] = 20.0
    return m


# Untied head, per-head qk-norms, and the attention output gate.
_MUSE_GLIMMER_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_norm.weight": [16],
    "blk.0.attn_k_norm.weight": [16],
    "blk.0.attn_gate.weight": [64, 64],
}


def test_muse_glimmer_synth_instantiates():
    c = synthesize_config(_muse_glimmer_meta(), tensor_shapes=_MUSE_GLIMMER_SHAPES)
    assert c["model_type"] == "muse_glimmer"
    assert c["num_hidden_layers"] == 4
    assert c["sliding_window"] == 512
    assert c["layer_types"] == [
        "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention"]
    assert c["output_multiplier"] == pytest.approx(0.19611613)
    assert c["final_logit_softcapping"] == 20.0
    # Not a GGUF field: pinned from llama.cpp + the HF text_config.
    assert c["post_norm_eps"] == 1e-8
    assert c["rms_norm_eps"] == pytest.approx(1e-6)
    assert c["rope_parameters"]["rope_type"] == "default"
    assert not c["tie_word_embeddings"]

    from gmlx.models.muse_glimmer.model import Model, ModelArgs

    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]))
    logits = getattr(out, "logits", out)
    assert logits.shape == (1, 3, VOCAB)
    # The softcap bounds every logit, which is what makes it observable.
    assert float(mx.abs(logits).max().item()) <= 20.0


def test_muse_glimmer_synth_scalar_pattern_period():
    """llama.cpp also accepts a scalar period: full every ``period``-th layer."""
    m = _muse_glimmer_meta()
    m["muse-glimmer.attention.sliding_window_pattern"] = 4
    c = synthesize_config(m, tensor_shapes=_MUSE_GLIMMER_SHAPES)
    assert c["layer_types"] == [
        "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention"]


def test_muse_glimmer_synth_absent_pattern_defaults_to_period_4():
    m = _muse_glimmer_meta()
    del m["muse-glimmer.attention.sliding_window_pattern"]
    c = synthesize_config(m, tensor_shapes=_MUSE_GLIMMER_SHAPES)
    assert c["layer_types"][3] == "full_attention"
    assert c["layer_types"][:3] == ["sliding_attention"] * 3


def test_muse_glimmer_synth_pattern_length_must_match_layers():
    m = _muse_glimmer_meta()
    m["muse-glimmer.attention.sliding_window_pattern"] = [True, False]
    with pytest.raises(ValueError, match="entries for"):
        synthesize_config(m, tensor_shapes=_MUSE_GLIMMER_SHAPES)


def test_muse_glimmer_synth_requires_logit_scale():
    m = _muse_glimmer_meta()
    del m["muse-glimmer.logit_scale"]
    with pytest.raises(Exception):
        synthesize_config(m, tensor_shapes=_MUSE_GLIMMER_SHAPES)


def test_muse_glimmer_synth_softcap_defaults_off_when_absent():
    m = _muse_glimmer_meta()
    del m["muse-glimmer.final_logit_softcapping"]
    c = synthesize_config(m, tensor_shapes=_MUSE_GLIMMER_SHAPES)
    assert c["final_logit_softcapping"] == 0.0


def _muse_spark_meta() -> dict:
    arch = "muse-spark"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 4
    m[f"{arch}.feed_forward_length"] = 256
    m[f"{arch}.attention.layer_norm_rms_epsilon"] = 1e-5
    m[f"{arch}.post_norm_epsilon"] = 1e-8
    m[f"{arch}.attention.sliding_window"] = 8
    # The shipped schedule starts [T, F, T, T]: layer 1 is the first global.
    m[f"{arch}.attention.sliding_window_pattern"] = [True, False, True, True]
    m[f"{arch}.rope.freq_base"] = 500000.0
    m[f"{arch}.rope.freq_base_swa"] = 250000.0
    m[f"{arch}.logit_scale"] = 0.1767766922712326
    m[f"{arch}.final_logit_softcapping"] = 20.0
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.moe_latent_size"] = 32
    m[f"{arch}.expert_weights_scale"] = 1.0
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_gating_func"] = 2
    return m


_MUSE_SPARK_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_gate.weight": [64, 64],
    "blk.0.ffn_latent_down.weight": [64, 32],
    "blk.0.ffn_gate_exps.weight": [32, 24, 8],
}


def test_muse_spark_synth_fields():
    c = synthesize_config(_muse_spark_meta(), tensor_shapes=_MUSE_SPARK_SHAPES)
    assert c["model_type"] == "muse_spark"
    assert c["layer_types"] == [
        "sliding_attention", "full_attention", "sliding_attention",
        "sliding_attention"]
    assert c["sliding_window"] == 8
    assert c["rms_norm_eps"] == pytest.approx(1e-5)
    assert c["post_norm_eps"] == pytest.approx(1e-8)
    # Only the sliding layers rotate, so their base is the rope base.
    assert c["rope_theta"] == 250000.0
    assert c["rope_parameters"] == {"rope_theta": 250000.0,
                                    "rope_type": "default"}
    assert c["output_multiplier"] == pytest.approx(0.1767766922712326)
    assert c["final_logit_softcapping"] == 20.0
    assert (c["num_experts"], c["num_experts_per_tok"]) == (8, 2)
    assert c["moe_intermediate_size"] == 24
    assert c["moe_latent_size"] == 32
    assert c["routed_scaling_factor"] == 1.0
    assert c["norm_topk_prob"] is True
    assert c["head_dim"] == 16
    assert not c["tie_word_embeddings"]


def test_muse_spark_synth_instantiates():
    from gmlx.models.muse_spark.model import Model, ModelArgs

    c = synthesize_config(_muse_spark_meta(), tensor_shapes=_MUSE_SPARK_SHAPES)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    logits = m(mx.array([[1, 2, 3]]))
    assert logits.shape == (1, 3, VOCAB)
    assert float(mx.abs(logits).max().item()) <= 20.0
    assert m.layers[0].self_attn.rope is not None
    assert m.layers[1].self_attn.rope is None


@pytest.mark.parametrize("key", [
    "post_norm_epsilon", "attention.sliding_window",
    "attention.sliding_window_pattern", "rope.freq_base_swa", "logit_scale",
    "final_logit_softcapping", "moe_latent_size", "expert_weights_scale",
    "expert_weights_norm",
])
def test_muse_spark_required_keys_fail_loud(key):
    m = _muse_spark_meta()
    del m[f"muse-spark.{key}"]
    with pytest.raises(ValueError, match=f"muse-spark.{key}"):
        synthesize_config(m, tensor_shapes=_MUSE_SPARK_SHAPES)


def test_muse_spark_synth_pattern_length_must_match_layers():
    m = _muse_spark_meta()
    m["muse-spark.attention.sliding_window_pattern"] = [True, False]
    with pytest.raises(ValueError, match="entries for"):
        synthesize_config(m, tensor_shapes=_MUSE_SPARK_SHAPES)


def test_muse_spark_synth_refuses_softmax_gating_and_shared_experts():
    m = _muse_spark_meta()
    m["muse-spark.expert_gating_func"] = 1
    with pytest.raises(NotImplementedError, match="sigmoid"):
        synthesize_config(m, tensor_shapes=_MUSE_SPARK_SHAPES)
    m = _muse_spark_meta()
    m["muse-spark.expert_shared_count"] = 1
    with pytest.raises(NotImplementedError, match="shared experts"):
        synthesize_config(m, tensor_shapes=_MUSE_SPARK_SHAPES)


# beam


def _beam_meta() -> dict:
    arch = "beam"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 6
    m[f"{arch}.feed_forward_length"] = 96
    # The shipped schedule repeats five sliding layers and one full layer.
    m[f"{arch}.attention.sliding_window"] = 8
    m[f"{arch}.attention.sliding_window_pattern"] = [True] * 5 + [False]
    m[f"{arch}.rope.freq_base_swa"] = 20000.0
    m[f"{arch}.attention.temperature_scale"] = 0.1
    m[f"{arch}.attention.temperature_length"] = 2048
    m[f"{arch}.leading_dense_block_count"] = 2
    m[f"{arch}.expert_count"] = 16
    m[f"{arch}.expert_used_count"] = 4
    m[f"{arch}.expert_group_count"] = 4
    m[f"{arch}.expert_group_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.expert_weights_scale"] = 2.5
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.final_logit_softcapping"] = 30.0
    return m


_BEAM_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_gate.weight": [64, 64],
    "blk.2.ffn_gate_exps.weight": [64, 24, 16],
}


def test_beam_synth_fields():
    c = synthesize_config(_beam_meta(), tensor_shapes=_BEAM_SHAPES)
    assert c["model_type"] == "beam"
    assert c["layer_types"] == ["sliding_attention"] * 5 + ["full_attention"]
    assert c["sliding_window"] == 8
    assert c["rope_theta"] == 20000.0
    assert c["rope_parameters"] == {"rope_theta": 20000.0,
                                    "rope_type": "default"}
    assert c["attn_temperature_scale"] == pytest.approx(0.1)
    assert c["attn_temperature_length"] == 2048
    assert c["first_k_dense_replace"] == 2
    assert c["intermediate_size"] == 96
    assert (c["num_experts"], c["num_experts_per_tok"]) == (16, 4)
    assert (c["n_group"], c["topk_group"]) == (4, 2)
    assert c["moe_intermediate_size"] == 24
    assert c["routed_scaling_factor"] == 2.5
    assert c["norm_topk_prob"] is True
    assert c["final_logit_softcapping"] == 30.0
    assert c["head_dim"] == 16
    assert not c["tie_word_embeddings"]


def test_beam_synth_instantiates():
    from gmlx.models.beam.model import BeamMLP, BeamMoE, Model, ModelArgs

    c = synthesize_config(_beam_meta(), tensor_shapes=_BEAM_SHAPES)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    logits = m(mx.array([[1, 2, 3]]))
    assert logits.shape == (1, 3, VOCAB)
    assert float(mx.abs(logits).max().item()) <= 30.0
    assert [type(ly.mlp) for ly in m.layers[1:3]] == [BeamMLP, BeamMoE]
    assert m.layers[0].self_attn.rope is not None
    assert m.layers[5].self_attn.rope is None


def test_beam_synth_defaults_when_optional_keys_are_absent():
    m = _beam_meta()
    for key in ("rope.freq_base_swa", "attention.temperature_scale",
                "attention.temperature_length", "expert_group_count",
                "expert_group_used_count", "final_logit_softcapping",
                "expert_gating_func"):
        del m[f"beam.{key}"]
    c = synthesize_config(m, tensor_shapes=_BEAM_SHAPES)
    assert c["rope_theta"] == 10000.0
    assert c["attn_temperature_scale"] == pytest.approx(0.1)
    assert c["attn_temperature_length"] == 2048
    assert (c["n_group"], c["topk_group"]) == (1, 1)
    assert c["final_logit_softcapping"] == 0.0


def test_beam_synth_reads_a_per_layer_expert_width():
    """A per-layer width array may carry 0 on the dense layers."""
    m = _beam_meta()
    m["beam.expert_feed_forward_length"] = [0, 0, 24, 24, 24, 24]
    c = synthesize_config(m, tensor_shapes=_BEAM_SHAPES)
    assert c["moe_intermediate_size"] == 24
    m["beam.expert_feed_forward_length"] = [0, 0, 24, 32, 24, 24]
    with pytest.raises(ValueError, match="non-uniform"):
        synthesize_config(m, tensor_shapes=_BEAM_SHAPES)


@pytest.mark.parametrize("key", [
    "attention.sliding_window", "attention.sliding_window_pattern",
    "leading_dense_block_count", "expert_feed_forward_length",
    "expert_weights_scale", "expert_weights_norm",
])
def test_beam_required_keys_fail_loud(key):
    m = _beam_meta()
    del m[f"beam.{key}"]
    with pytest.raises(ValueError, match=f"beam.{key}"):
        synthesize_config(m, tensor_shapes=_BEAM_SHAPES)


@pytest.mark.parametrize("key,value,match", [
    ("attention.sliding_window", 0, "must be positive"),
    ("attention.sliding_window_pattern", [True, False], "entries for"),
    ("attention.sliding_window_pattern", [False] * 6, "no sliding layer"),
    ("attention.temperature_scale", 0.0, "must be nonzero"),
    ("attention.temperature_length", 0, "must be positive"),
    ("leading_dense_block_count", 7, "exceeds"),
    ("expert_group_count", 3, "do not split"),
    ("expert_group_used_count", 4, "must be in"),
])
def test_beam_synth_refuses_what_llama_cpp_refuses(key, value, match):
    m = _beam_meta()
    m[f"beam.{key}"] = value
    with pytest.raises(ValueError, match=match):
        synthesize_config(m, tensor_shapes=_BEAM_SHAPES)


def test_beam_synth_refuses_softmax_gating_and_shared_experts():
    m = _beam_meta()
    m["beam.expert_gating_func"] = 1
    with pytest.raises(NotImplementedError, match="sigmoid"):
        synthesize_config(m, tensor_shapes=_BEAM_SHAPES)
    m = _beam_meta()
    m["beam.expert_shared_count"] = 1
    with pytest.raises(NotImplementedError, match="shared experts"):
        synthesize_config(m, tensor_shapes=_BEAM_SHAPES)


# flint

_FLINT_PATTERN = [False, False, True, True, True, False]


def _flint_meta() -> dict:
    arch = "flint"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 6
    m[f"{arch}.feed_forward_length"] = 96
    m[f"{arch}.attention.value_length"] = 16
    # The shipped schedule: two full dense layers, then three sliding layers
    # for every full one.
    m[f"{arch}.attention.sliding_window"] = 5
    m[f"{arch}.attention.sliding_window_pattern"] = list(_FLINT_PATTERN)
    m[f"{arch}.attention.rope_pattern"] = list(_FLINT_PATTERN)
    m[f"{arch}.leading_dense_block_count"] = 2
    m[f"{arch}.expert_count"] = 16
    m[f"{arch}.expert_used_count"] = 3
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.expert_shared_count"] = 2
    m[f"{arch}.expert_shared_feed_forward_length"] = 48
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.expert_weights_scale"] = 1.0
    m[f"{arch}.expert_weights_norm"] = True
    return m


_FLINT_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_sinks.weight": [4],
    "blk.2.ffn_gate_exps.weight": [64, 24, 16],
}


def test_flint_synth_fields():
    c = synthesize_config(_flint_meta(), tensor_shapes=_FLINT_SHAPES)
    assert c["model_type"] == "flint"
    assert c["layer_types"] == [
        "sliding_attention" if v else "full_attention" for v in _FLINT_PATTERN]
    assert c["sliding_window"] == 5
    assert c["rope_parameters"] == {"rope_theta": 10000.0,
                                    "rope_type": "default"}
    assert c["first_k_dense_replace"] == 2
    assert c["intermediate_size"] == 96
    assert (c["num_experts"], c["num_experts_per_tok"]) == (16, 3)
    assert c["moe_intermediate_size"] == 24
    assert c["shared_expert_intermediate_size"] == 48
    assert c["routed_scaling_factor"] == 1.0
    assert c["norm_topk_prob"] is True
    assert c["router_bias"] is False
    assert c["head_dim"] == 16
    assert not c["tie_word_embeddings"]


def test_flint_synth_instantiates():
    from gmlx.models.flint.model import MLP, FlintMoE, Model, ModelArgs

    c = synthesize_config(_flint_meta(), tensor_shapes=_FLINT_SHAPES)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    assert m(mx.array([[1, 2, 3]])).shape == (1, 3, VOCAB)
    assert [type(ly.mlp) for ly in m.layers[1:3]] == [MLP, FlintMoE]
    assert [ly.self_attn.rope is not None for ly in m.layers] == _FLINT_PATTERN
    assert m.layers[2].mlp.shared_experts.gate_proj.weight.shape == (48, 64)
    assert "e_score_correction_bias" not in m.layers[2].mlp.gate


def test_flint_synth_reads_the_optional_router_bias_and_shared_width():
    shapes = dict(_FLINT_SHAPES)
    shapes["blk.2.exp_probs_b.bias"] = [16]
    m = _flint_meta()
    del m["flint.expert_shared_feed_forward_length"]
    del m["flint.expert_weights_scale"]
    c = synthesize_config(m, tensor_shapes=shapes)
    assert c["router_bias"] is True
    # llama.cpp's default shared width is n_ff_exp times the shared count.
    assert c["shared_expert_intermediate_size"] == 48
    assert c["routed_scaling_factor"] == 0.0


@pytest.mark.parametrize("key", [
    "attention.sliding_window", "attention.sliding_window_pattern",
    "attention.rope_pattern", "leading_dense_block_count",
    "expert_feed_forward_length", "expert_shared_count",
    "expert_weights_norm",
])
def test_flint_required_keys_fail_loud(key):
    m = _flint_meta()
    del m[f"flint.{key}"]
    with pytest.raises(ValueError, match=f"flint.{key}"):
        synthesize_config(m, tensor_shapes=_FLINT_SHAPES)


@pytest.mark.parametrize("key,value,exc,match", [
    ("attention.sliding_window", 0, ValueError, "must be positive"),
    ("attention.sliding_window_pattern", [True, False], ValueError,
     "entries for"),
    ("attention.rope_pattern", [True] * 6, NotImplementedError,
     "differs from"),
    ("leading_dense_block_count", 7, ValueError, "exceeds"),
    ("expert_gating_func", 1, NotImplementedError, "sigmoid"),
    ("attention.value_length", 32, NotImplementedError, "value_length"),
])
def test_flint_synth_refuses_what_the_model_cannot_run(key, value, exc, match):
    m = _flint_meta()
    m[f"flint.{key}"] = value
    with pytest.raises(exc, match=match):
        synthesize_config(m, tensor_shapes=_FLINT_SHAPES)


# ricursive

def _ricursive_meta() -> dict:
    """The shipped header shape: no sliding_window_pattern or rope_pattern
    key (period 5), a scalar swiglu_clamp and an embedding scale."""
    arch = "ricursive"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 5
    m[f"{arch}.attention.head_count"] = 8
    m[f"{arch}.feed_forward_length"] = 96
    m[f"{arch}.attention.value_length"] = 16
    m[f"{arch}.attention.sliding_window"] = 4
    m[f"{arch}.embedding_scale"] = 8.0
    m[f"{arch}.swiglu_clamp"] = 20.0
    return m


_RICURSIVE_SHAPES = {
    "output.weight": [64, VOCAB],
    **{f"blk.{i}.attn_gate.weight": [64, 128] for i in range(5)},
    **{f"blk.{i}.attn_vres_lambda.weight": [1] for i in range(5)},
}


def test_ricursive_synth_fields():
    c = synthesize_config(_ricursive_meta(), tensor_shapes=_RICURSIVE_SHAPES)
    assert c["model_type"] == "ricursive"
    # llama.cpp's default when the pattern key is absent: every fifth full.
    assert c["layer_types"] == ["sliding_attention"] * 4 + ["full_attention"]
    assert c["sliding_window"] == 4
    assert c["rope_parameters"] == {"rope_theta": 10000.0,
                                    "rope_type": "default"}
    assert c["embedding_scale"] == 8.0
    assert c["swiglu_limits"] == [20.0] * 5
    assert c["use_gated_attention"] is True
    assert c["use_valres"] is True
    assert c["head_dim"] == 16
    assert not c["tie_word_embeddings"]


def test_ricursive_synth_instantiates():
    from gmlx.models.ricursive.model import Model, ModelArgs

    c = synthesize_config(_ricursive_meta(), tensor_shapes=_RICURSIVE_SHAPES)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    assert m(mx.array([[1, 2, 3]])).shape == (1, 3, VOCAB)
    assert [ly.self_attn.rope is not None for ly in m.layers] == [
        True, True, True, True, False]


def test_ricursive_synth_reads_every_pattern_and_clamp_form():
    m = _ricursive_meta()
    m["ricursive.attention.sliding_window_pattern"] = [True, False] * 2 + [True]
    m["ricursive.attention.rope_pattern"] = [True, False] * 2 + [True]
    m["ricursive.swiglu_clamp"] = [0.0, 5.0, 0.0, 5.0, 7.0]
    m["ricursive.rope.freq_base_swa"] = 500.0
    c = synthesize_config(m, tensor_shapes=_RICURSIVE_SHAPES)
    assert [t == "sliding_attention" for t in c["layer_types"]] == [
        True, False, True, False, True]
    assert c["swiglu_limits"] == [0.0, 5.0, 0.0, 5.0, 7.0]
    assert c["rope_theta"] == 500.0
    # A scalar pattern is a period: the last layer of each period is full.
    m = _ricursive_meta()
    m["ricursive.attention.sliding_window_pattern"] = 2
    del m["ricursive.swiglu_clamp"]
    del m["ricursive.embedding_scale"]
    c = synthesize_config(m, tensor_shapes={"output.weight": [64, VOCAB]})
    assert [t == "sliding_attention" for t in c["layer_types"]] == [
        True, False, True, False, True]
    assert c["swiglu_limits"] == [0.0] * 5
    assert c["embedding_scale"] == 1.0
    assert c["use_gated_attention"] is False and c["use_valres"] is False


@pytest.mark.parametrize("key", [
    "attention.sliding_window", "attention.key_length",
])
def test_ricursive_required_keys_fail_loud(key):
    m = _ricursive_meta()
    del m[f"ricursive.{key}"]
    with pytest.raises(ValueError, match=f"ricursive.{key}"):
        synthesize_config(m, tensor_shapes=_RICURSIVE_SHAPES)


@pytest.mark.parametrize("key,value,exc,match", [
    ("attention.sliding_window", 0, ValueError, "must be positive"),
    ("attention.sliding_window_pattern", [True, False], ValueError,
     "entries for"),
    ("attention.sliding_window_pattern", [False] * 5, NotImplementedError,
     "no sliding-window layer"),
    ("attention.rope_pattern", [True] * 5, NotImplementedError,
     "differs from"),
    ("attention.value_length", 32, NotImplementedError, "value_length"),
    ("swiglu_clamp", -1.0, ValueError, "non-negative"),
    ("swiglu_clamp", [1.0, 2.0], ValueError, "entries for"),
])
def test_ricursive_synth_refuses_what_llama_cpp_refuses(key, value, exc, match):
    m = _ricursive_meta()
    m[f"ricursive.{key}"] = value
    with pytest.raises(exc, match=match):
        synthesize_config(m, tensor_shapes=_RICURSIVE_SHAPES)


@pytest.mark.parametrize("tensor", ["attn_gate.weight",
                                    "attn_vres_lambda.weight"])
def test_ricursive_synth_refuses_a_switch_in_some_layers_only(tensor):
    shapes = dict(_RICURSIVE_SHAPES)
    del shapes[f"blk.3.{tensor}"]
    with pytest.raises(ValueError, match="all layers or in none"):
        synthesize_config(_ricursive_meta(), tensor_shapes=shapes)


# graniteswitch

# The embedding has three rows past the tokenizer's list, as in IBM's
# GGUF: two control tokens and <|audio|>.
_GRANITESWITCH_ROWS = VOCAB + 3


def _graniteswitch_meta() -> dict:
    arch = "graniteswitch"
    m = _base_meta(arch)
    m[f"{arch}.embedding_scale"] = 12.0
    m[f"{arch}.residual_scale"] = 0.22
    m[f"{arch}.attention.scale"] = 0.0078125
    m[f"{arch}.logit_scale"] = 16.0
    m[f"{arch}.adapters.count"] = 2
    m[f"{arch}.adapters.lora_rank"] = 8
    m[f"{arch}.adapters.token_ids_activate"] = [VOCAB, VOCAB + 1]
    m[f"{arch}.adapters.token_ids_substitute"] = [3, 7]
    return m


_GRANITESWITCH_SHAPES = {"token_embd.weight": [64, _GRANITESWITCH_ROWS]}


def test_graniteswitch_synth_fields():
    c = synthesize_config(_graniteswitch_meta(),
                          tensor_shapes=_GRANITESWITCH_SHAPES)
    assert c["model_type"] == "granite_switch"
    assert c["vocab_size"] == _GRANITESWITCH_ROWS
    assert (c["embedding_multiplier"], c["residual_multiplier"]) == (12.0, 0.22)
    assert (c["attention_multiplier"], c["logits_scaling"]) == (0.0078125, 16.0)
    assert (c["num_adapters"], c["max_lora_rank"]) == (2, 8)
    assert c["adapter_token_ids"] == [VOCAB, VOCAB + 1]
    assert c["adapter_substitute_ids"] == [3, 7]
    assert c["router_gain"] == 15.0


def test_graniteswitch_synth_instantiates():
    from gmlx.models.granite_switch.model import (Model, ModelArgs,
                                                   SwitchRouterCache)

    c = synthesize_config(_graniteswitch_meta(),
                          tensor_shapes=_GRANITESWITCH_SHAPES)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    assert m(mx.array([[1, VOCAB, 3]])).shape == (1, 3, _GRANITESWITCH_ROWS)
    # Packed stacks: slot 0 dropped, q/k/v ranks joined on qkv.
    assert m.layers[0].switch_lora.qkv_a.shape == (2, 64, 24)
    assert m.layers[0].switch_lora.qkv_b.shape == (2, 24, 128)
    cache = m.make_cache()
    assert len(cache) == 3 and type(cache[-1]) is SwitchRouterCache


@pytest.mark.parametrize("key", [
    "embedding_scale", "residual_scale", "attention.scale", "logit_scale",
    "adapters.count", "adapters.lora_rank", "adapters.token_ids_activate",
    "adapters.token_ids_substitute",
])
def test_graniteswitch_required_keys_fail_loud(key):
    m = _graniteswitch_meta()
    del m[f"graniteswitch.{key}"]
    with pytest.raises(ValueError, match=f"graniteswitch.{key}"):
        synthesize_config(m, tensor_shapes=_GRANITESWITCH_SHAPES)


@pytest.mark.parametrize("key,value,match", [
    ("adapters.count", 3, "for 3 adapters"),
    ("adapters.token_ids_activate", [VOCAB, _GRANITESWITCH_ROWS],
     "outside the"),
])
def test_graniteswitch_synth_refuses_bad_adapter_keys(key, value, match):
    m = _graniteswitch_meta()
    m[f"graniteswitch.{key}"] = value
    with pytest.raises(ValueError, match=match):
        synthesize_config(m, tensor_shapes=_GRANITESWITCH_SHAPES)


def test_graniteswitch_synth_refuses_biases():
    shapes = dict(_GRANITESWITCH_SHAPES)
    shapes["blk.0.attn_qkv.bias"] = [128]
    with pytest.raises(NotImplementedError, match="biased"):
        synthesize_config(_graniteswitch_meta(), tensor_shapes=shapes)


# k2-horizon


def _k2_horizon_dense_meta() -> dict:
    arch = "k2-horizon"
    m = _base_meta(arch)
    m[f"{arch}.attention.value_length"] = 16
    m[f"{arch}.attention.group_norm_groups"] = 4
    m[f"{arch}.rope.dimension_count"] = 16
    m[f"{arch}.rope.freq_base"] = 1e7
    # The dense 7B ships an expert count of 0 and a gating func anyway.
    m[f"{arch}.expert_count"] = 0
    m[f"{arch}.expert_used_count"] = 0
    m[f"{arch}.expert_gating_func"] = 2
    return m


def _k2_horizon_mova_meta() -> dict:
    arch = "k2-horizon"
    m = _k2_horizon_dense_meta()
    m[f"{arch}.block_count"] = 3
    m[f"{arch}.attention.group_norm_groups"] = 2
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 24
    m[f"{arch}.leading_dense_block_count"] = 1
    m[f"{arch}.moe_every_n_layers"] = 1
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_shared_feed_forward_length"] = 24
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_weights_scale"] = 2.5
    m[f"{arch}.attention.value_expert_count"] = 6
    m[f"{arch}.attention.value_expert_used_count"] = 2
    return m


_K2_HORIZON_DENSE_SHAPES = {"output.weight": [64, VOCAB]}

_K2_HORIZON_MOVA_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_gate.weight": [64, 64],
    "blk.1.attn_v_exps.weight": [64, 32, 6],
    "blk.1.ffn_gate_exps.weight": [64, 24, 8],
}


def test_k2_horizon_dense_synth_fields():
    c = synthesize_config(_k2_horizon_dense_meta(),
                          tensor_shapes=_K2_HORIZON_DENSE_SHAPES)
    assert c["model_type"] == "k2_horizon"
    assert c["norm_groups"] == 4
    assert c["head_dim"] == 16
    assert c["rope_theta"] == 1e7
    assert "rope_dim" not in c
    assert c["intermediate_size"] == 128
    assert c["attn_output_gate"] is False
    assert c["qk_norm"] is False
    assert "num_experts" not in c and "num_value_experts" not in c
    assert "scoring_func" not in c
    assert not c["tie_word_embeddings"]


def test_k2_horizon_mova_synth_fields():
    c = synthesize_config(_k2_horizon_mova_meta(),
                          tensor_shapes=_K2_HORIZON_MOVA_SHAPES)
    assert c["norm_groups"] == 2
    assert c["attn_output_gate"] is True
    assert (c["num_experts"], c["num_experts_per_tok"]) == (8, 2)
    assert c["moe_intermediate_size"] == 24
    assert c["shared_expert_intermediate_size"] == 24
    assert c["first_k_dense_replace"] == 1
    assert c["routed_scaling_factor"] == 2.5
    assert c["norm_topk_prob"] is True
    assert (c["num_value_experts"], c["num_value_experts_per_tok"]) == (6, 2)
    assert c["scoring_func"] == "sigmoid"


def test_k2_horizon_synth_applies_llama_cpp_defaults():
    arch = "k2-horizon"
    m = _k2_horizon_mova_meta()
    for key in ("attention.group_norm_groups", "expert_gating_func",
                "expert_shared_feed_forward_length", "expert_weights_scale",
                "expert_weights_norm", "leading_dense_block_count"):
        del m[f"{arch}.{key}"]
    c = synthesize_config(m, tensor_shapes=_K2_HORIZON_MOVA_SHAPES)
    assert c["norm_groups"] == 1
    assert c["scoring_func"] == "sigmoid"
    # A shared width of 0 means n_ff_exp * n_shared.
    assert c["shared_expert_intermediate_size"] == 24
    assert c["routed_scaling_factor"] == 0.0
    assert c["norm_topk_prob"] is False
    assert c["first_k_dense_replace"] == 0


def test_k2_horizon_synth_reads_partial_rope_and_qk_norm():
    m = _k2_horizon_dense_meta()
    m["k2-horizon.rope.dimension_count"] = 8
    shapes = dict(_K2_HORIZON_DENSE_SHAPES)
    shapes["blk.0.attn_q_norm.weight"] = [64]
    c = synthesize_config(m, tensor_shapes=shapes)
    assert c["rope_dim"] == 8
    assert c["qk_norm"] is True


@pytest.mark.parametrize("key", [
    "expert_feed_forward_length", "expert_used_count",
    "attention.key_length",
])
def test_k2_horizon_required_keys_fail_loud(key):
    m = _k2_horizon_mova_meta()
    del m[f"k2-horizon.{key}"]
    with pytest.raises(ValueError, match=f"k2-horizon.{key}"):
        synthesize_config(m, tensor_shapes=_K2_HORIZON_MOVA_SHAPES)


def test_k2_horizon_synth_refuses_bad_value_routing():
    m = _k2_horizon_mova_meta()
    m["k2-horizon.attention.value_expert_used_count"] = 7
    with pytest.raises(ValueError, match="value experts used"):
        synthesize_config(m, tensor_shapes=_K2_HORIZON_MOVA_SHAPES)
    m = _k2_horizon_mova_meta()
    m["k2-horizon.expert_gating_func"] = 3
    with pytest.raises(NotImplementedError, match="gating_func 3"):
        synthesize_config(m, tensor_shapes=_K2_HORIZON_MOVA_SHAPES)


@pytest.mark.parametrize("meta_fn, shapes", [
    (_k2_horizon_dense_meta, _K2_HORIZON_DENSE_SHAPES),
    (_k2_horizon_mova_meta, _K2_HORIZON_MOVA_SHAPES),
])
def test_k2_horizon_synth_instantiates(meta_fn, shapes):
    from gmlx.models.k2_horizon.model import Model, ModelArgs

    c = synthesize_config(meta_fn(), tensor_shapes=shapes)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    logits = m(mx.array([[1, 2, 3]]))
    assert logits.shape == (1, 3, VOCAB)


# --- the llama.cpp conversion with one shared table -----------------------

# One table holds both engram layers' rows, so the second layer's offsets
# start where the first layer's rows end.
_PLE_OFFSETS = _ENGRAM_OFFSETS[:6] + [o + _ENGRAM_ROWS[0]
                                      for o in _ENGRAM_OFFSETS[6:]]

_PLE_SHAPES = {k: v for k, v in _DEEPSEEK41_SHAPES.items()
               if "engram_embd" not in k}
_PLE_SHAPES["per_layer_token_embd.weight"] = [8, sum(_ENGRAM_ROWS)]
_PLE_SHAPES.update({f"blk.{i}.engram_gate.weight": [64, 4] for i in (1, 3)})


def _deepseek41_ple_meta() -> dict:
    """The same model under the PLE keys this conversion writes."""
    from gmlx.load.config_synth import _DEEPSEEK41_PLE_KEYS

    arch = "deepseek41"
    m = _deepseek41_meta()
    for src, dst in _DEEPSEEK41_PLE_KEYS.items():
        m[f"{arch}.{src}"] = m.pop(f"{arch}.{dst}")
    m[f"{arch}.ple.head_offsets"] = _PLE_OFFSETS
    return m


def test_deepseek41_shared_table_header_synthesizes():
    import gmlx.models.deepseek_v41.model as deepseek_v41_model
    deepseek_v41_model.ensure_registered()

    want = synthesize_config(_deepseek41_meta(),
                             tensor_shapes=_DEEPSEEK41_SHAPES)
    got = synthesize_config(_deepseek41_ple_meta(), tensor_shapes=_PLE_SHAPES)
    assert got["engram_shared_table"] and got["engram_folded_gate"]
    assert got["engram_table_rows"] == [sum(_ENGRAM_ROWS)]
    assert got["engram_offsets"] == _PLE_OFFSETS
    assert "hidden_size_per_layer_input" not in got
    for k in ("engram_shared_table", "engram_folded_gate",
              "engram_table_rows", "engram_offsets"):
        got.pop(k), want.pop(k, None)
    assert got == want

    c = synthesize_config(_deepseek41_ple_meta(), tensor_shapes=_PLE_SHAPES)
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3]]), cache=model.make_cache())
    mx.eval(out)
    assert out.shape[-1] == VOCAB


def test_deepseek41_shared_table_must_hold_every_bucket():
    shapes = dict(_PLE_SHAPES)
    shapes["per_layer_token_embd.weight"] = [8, sum(_ENGRAM_ROWS) - 1]
    with pytest.raises(ValueError, match="buckets reach row"):
        synthesize_config(_deepseek41_ple_meta(), tensor_shapes=shapes)


def test_deepseek41_engram_tensors_without_constants_are_refused():
    # Without the keys the model builds no engram layers and the loader
    # drops the engram weights without a word.
    meta = {k: v for k, v in _deepseek41_ple_meta().items()
            if ".ple." not in k}
    with pytest.raises(ValueError, match="engram tensors"):
        synthesize_config(meta, tensor_shapes=_PLE_SHAPES)


def test_deepseek41_reads_the_indexer_candidate_keys():
    # The llama.cpp conversion names the two-level selection constants
    # under the indexer; values off the reference defaults prove the read.
    arch = "deepseek41"
    meta = _deepseek41_ple_meta()
    meta[f"{arch}.attention.indexer.candidate_source_layer"] = 3
    meta[f"{arch}.attention.indexer.candidate_top_k_blocks"] = 64
    meta[f"{arch}.attention.indexer.candidate_block_size"] = 4
    c = synthesize_config(meta, tensor_shapes=_PLE_SHAPES)
    assert (c["candidate_source_layer"], c["candidate_topk_blocks"],
            c["candidate_block_size"]) == (3, 64, 4)


def test_deepseek41_llamacpp_header_without_candidate_keys_has_none():
    # The conversion leaves the keys out when the model has no candidate
    # layer; an older file without them gets the reference defaults.
    arch = "deepseek41"
    meta = _deepseek41_ple_meta()
    meta[f"{arch}.attention.kv_source_layers"] = [2]
    c = synthesize_config(meta, tensor_shapes=_PLE_SHAPES)
    assert c["candidate_source_layer"] == -1
    c = synthesize_config(_deepseek41_ple_meta(), tensor_shapes=_PLE_SHAPES)
    assert c["candidate_source_layer"] == 20


def test_the_checks_before_a_load_print_no_synthesized_config(capsys):
    # A chat with a drafter prices its config from the header twice before
    # the load; the load itself prints the line, under --verbose.
    from types import SimpleNamespace

    from gmlx.commands.tool_preflight import synth_config_from_scans

    cfg = synth_config_from_scans([SimpleNamespace(kv=_meta_for("llama"),
                                                   tensors=[])])
    assert cfg["model_type"] == "llama"
    assert "[config] synthesized" not in capsys.readouterr().out


# lfm3

# A short schedule in the shipped order: conv, conv, full, conv, sliding.
_LFM3_KV_HEADS = [0, 0, 2, 0, 2]
_LFM3_SLIDING = [False, False, False, False, True]
_LFM3_TYPES = ["conv", "conv", "full_attention", "conv", "sliding_attention"]


def _lfm3_meta() -> dict:
    arch = "lfm3"
    m = _base_meta(arch)
    m[f"{arch}.block_count"] = 5
    m[f"{arch}.attention.head_count_kv"] = list(_LFM3_KV_HEADS)
    m[f"{arch}.attention.value_length"] = 16
    m[f"{arch}.attention.sliding_window"] = 3
    m[f"{arch}.attention.sliding_window_pattern"] = list(_LFM3_SLIDING)
    m[f"{arch}.rope.freq_base"] = 1000000.0
    m[f"{arch}.rope.freq_base_swa"] = 10000.0
    m[f"{arch}.shortconv.l_cache"] = 7
    m[f"{arch}.context_length"] = 128000
    return m


_LFM3_SHAPES = {
    "rope_freqs.weight": [8],
    "blk.0.post_attention_norm.weight": [64],
    "blk.0.post_ffw_norm.weight": [64],
}


def test_lfm3_synth_fields():
    c = synthesize_config(_lfm3_meta(), tensor_shapes=_LFM3_SHAPES)
    assert c["model_type"] == "lfm3"
    assert c["layer_types"] == _LFM3_TYPES
    # The first layer has no KV heads; the count comes from the attention
    # layers.
    assert c["num_key_value_heads"] == 2
    assert c["sliding_window"] == 3
    assert (c["rope_theta"], c["rope_theta_swa"]) == (1000000.0, 10000.0)
    assert c["conv_L_cache"] == 7
    assert c["head_dim"] == 16
    assert c["use_sandwich_norm"] is True
    assert c["tie_word_embeddings"]
    assert c["max_position_embeddings"] == 128000


def test_lfm3_synth_instantiates():
    from gmlx.models.lfm3.model import Model, ModelArgs

    c = synthesize_config(_lfm3_meta(), tensor_shapes=_LFM3_SHAPES)
    model, args = _get_classes(c)
    assert model is Model and args is ModelArgs
    m = Model(ModelArgs.from_dict(c))
    mx.eval(m.parameters())
    assert m(mx.array([[1, 2, 3]])).shape == (1, 3, VOCAB)
    assert [ly.layer_type for ly in m.layers] == _LFM3_TYPES
    assert m.layers[0].conv.kernel.shape == (64, 7)
    assert m.layers[2].self_attn.gate_proj.weight.shape == (4, 64)


def test_lfm3_synth_without_post_norms():
    c = synthesize_config(_lfm3_meta(), tensor_shapes={})
    assert c["use_sandwich_norm"] is False
    with pytest.raises(ValueError, match="both post norms or neither"):
        synthesize_config(_lfm3_meta(), tensor_shapes={
            "blk.0.post_ffw_norm.weight": [64]})


def test_lfm3_speaking_file_is_capped_at_its_trained_context():
    from gmlx.load.config_synth import LFM3_SPEECH_CONTEXT, lfm3_context_cap

    m = _lfm3_meta()
    assert lfm3_context_cap(m) is None
    m["tokenizer.chat_templates"] = ["tts", "asr"]
    assert lfm3_context_cap(m) == LFM3_SPEECH_CONTEXT == 32768
    c = synthesize_config(m, tensor_shapes=_LFM3_SHAPES)
    assert c["max_position_embeddings"] == 32768
    # A context under the cap stays.
    m["lfm3.context_length"] = 4096
    c = synthesize_config(m, tensor_shapes=_LFM3_SHAPES)
    assert c["max_position_embeddings"] == 4096


def test_lfm3_decision_file_is_marked_and_capped():
    """A d1 header synthesizes, marked as a decision model, with its
    context at the state cap. The loaders refuse it unless the caller runs
    the decision forward (tests/load/test_decision_model_refusals.py)."""
    from gmlx.load.decision import DECISION_STATE_CAP

    m = _lfm3_meta()
    m["lfm3.attention.causal"] = False
    c = synthesize_config(m, tensor_shapes=_LFM3_SHAPES)
    assert c["decision"] is True
    assert c["max_position_embeddings"] == DECISION_STATE_CAP
    m["lfm3.attention.causal"] = True
    c = synthesize_config(m, tensor_shapes=_LFM3_SHAPES)
    assert c["model_type"] == "lfm3" and "decision" not in c


@pytest.mark.parametrize("key, value, match", [
    ("attention.head_count_kv", [0, 0, 2, 0], "entries for 5 layers"),
    ("attention.head_count_kv", [0, 0, 2, 0, 4], "one KV head count"),
    ("attention.sliding_window_pattern", [False] * 5, "requires sliding"),
    ("attention.sliding_window_pattern", [True, False, False, False, True],
     "short convolution"),
    ("attention.sliding_window", 0, "must be positive"),
    ("attention.value_length", 8, "value_length"),
    ("shortconv.l_cache", 1, "at least 2"),
])
def test_lfm3_synth_refusals(key, value, match):
    m = _lfm3_meta()
    m[f"lfm3.{key}"] = value
    with pytest.raises((ValueError, NotImplementedError), match=match):
        synthesize_config(m, tensor_shapes=_LFM3_SHAPES)


@pytest.mark.parametrize("key", [
    "attention.sliding_window", "attention.sliding_window_pattern",
    "rope.freq_base_swa", "shortconv.l_cache", "attention.key_length",
])
def test_lfm3_synth_requires(key):
    m = _lfm3_meta()
    del m[f"lfm3.{key}"]
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        synthesize_config(m, tensor_shapes=_LFM3_SHAPES)


# hy_v4_flash (Hy4-flash): per-layer head counts over a hybrid sparse and
# sliding-window stack, a pooled indexer, latent routed experts, engram
# layers on one shared table, and an in-file draft block after the trunk.

_HYF_SWA = [False, False, True, True, False, True]
_HYF_PRIMES = [11, 13, 17, 19, 23, 29, 31, 37]
_HYF_OFFSETS = [0, 11, 24, 41, 60, 83, 112, 143]
_HYF_ROWS = 180


def _hy_v4_flash_meta() -> dict:
    arch = "hy_v4_flash"
    m = _base_meta(arch)
    # Six trunk blocks and the draft block, which has its own head count
    # and pattern entry but no indexer type entry.
    m[f"{arch}.block_count"] = 7
    m[f"{arch}.nextn_predict_layers"] = 1
    m[f"{arch}.attention.head_count"] = [4 if s else 2 for s in _HYF_SWA] + [2]
    m[f"{arch}.attention.head_count_kv"] = 1
    m[f"{arch}.attention.q_lora_rank"] = 16
    m[f"{arch}.attention.kv_lora_rank"] = 16
    m[f"{arch}.rope.dimension_count"] = 8
    m[f"{arch}.rope.freq_base"] = 1e7
    m[f"{arch}.rope.freq_base_swa"] = 1e4
    m[f"{arch}.attention.sliding_window"] = 6
    m[f"{arch}.attention.sliding_window_pattern"] = _HYF_SWA + [False]
    m[f"{arch}.attention.indexer.head_count"] = 2
    m[f"{arch}.attention.indexer.key_length"] = 16
    m[f"{arch}.attention.indexer.top_k"] = 8
    m[f"{arch}.attention.indexer.kpool"] = 4
    m[f"{arch}.attention.indexer.kpool_select_tail"] = True
    m[f"{arch}.attention.indexer.types"] = [not s for s in _HYF_SWA]
    m[f"{arch}.expert_count"] = 8
    m[f"{arch}.expert_used_count"] = 2
    m[f"{arch}.expert_feed_forward_length"] = 16
    m[f"{arch}.expert_latent_length"] = 16
    m[f"{arch}.expert_shared_count"] = 1
    m[f"{arch}.expert_weights_scale"] = 3.998
    m[f"{arch}.expert_weights_norm"] = True
    m[f"{arch}.expert_gating_func"] = 2
    m[f"{arch}.leading_dense_block_count"] = 1
    m[f"{arch}.swiglu_clamp_exp"] = [10.0] * 7
    m[f"{arch}.hyper_connection.count"] = 4
    m[f"{arch}.hyper_connection.epsilon"] = 9.9999999747e-07
    m[f"{arch}.hyper_connection.magnitude"] = 2.0
    m[f"{arch}.vocab_size"] = VOCAB
    # Engram: 2 layers, trigrams, 2 heads an n-gram, 8 columns in all.
    m[f"{arch}.ple.layers"] = [1, 4]
    m[f"{arch}.ple.ngram_size"] = 3
    m[f"{arch}.ple.heads_per_ngram"] = 2
    m[f"{arch}.embedding_length_per_layer_input"] = 8
    m[f"{arch}.ple.layer_multipliers"] = [
        (1 << 62) + 12345, 39690085502883, 24229915018165,
        19457948045719, (1 << 63) + 99, 84779352922315]
    m[f"{arch}.ple.head_vocab_sizes"] = _HYF_PRIMES
    m[f"{arch}.ple.head_offsets"] = _HYF_OFFSETS
    m[f"{arch}.engram.pad_token_id"] = VOCAB - 1
    m[f"{arch}.engram.token_map"] = [(7 * i + 3) % VOCAB for i in range(VOCAB)]
    return m


# GGUF-native order: attn_q_b [q_lora, heads * (nope 8 + rope 8)], attn_v_b
# [kv_lora, v_head_dim, heads], the engram table [head_dim, rows].
_HYF_SHAPES = {
    "output.weight": [64, VOCAB],
    "blk.0.attn_q_b.weight": [16, 32],
    "blk.0.attn_v_b.weight": [16, 8, 2],
    "per_layer_token_embd.weight": [8, _HYF_ROWS],
}


def test_hy_v4_flash_synth_fields():
    c = synthesize_config(_hy_v4_flash_meta(), tensor_shapes=_HYF_SHAPES)
    assert c["model_type"] == "hy_v4_flash"
    # The draft block is not a trunk layer, and keeps its own head count.
    assert c["num_hidden_layers"] == 6
    assert c["mtp_num_hidden_layers"] == 1
    assert c["num_attention_heads"] == [2, 2, 4, 4, 2, 4]
    assert c["mtp_num_attention_heads"] == 2
    assert "head_dim" not in c
    assert c["q_lora_rank"] == 16 and c["kv_lora_rank"] == 16
    assert c["qk_rope_head_dim"] == 8
    assert c["qk_nope_head_dim"] == 8              # 32 // 2 - 8
    assert c["v_head_dim"] == 8
    assert c["sliding_window"] == 6
    assert c["sliding_window_pattern"] == _HYF_SWA
    assert c["rope_theta"] == 1e7 and c["rope_theta_swa"] == 1e4
    assert c["index_topk"] == 8 and c["index_kpool"] == 4
    assert c["index_n_heads"] == 2 and c["index_head_dim"] == 16
    assert c["index_select_tail"] is True
    assert c["index_types"] == [not s for s in _HYF_SWA]
    assert c["scoring_func"] == "sigmoid"
    assert c["n_routed_experts"] == 8 and c["num_experts_per_tok"] == 2
    assert c["moe_intermediate_size"] == 16 and c["moe_latent_size"] == 16
    assert c["n_shared_experts"] == 1 and c["first_k_dense_replace"] == 1
    assert c["routed_scaling_factor"] == 3.998
    assert c["swiglu_limit"] == 10.0
    assert c["hc_mult"] == 4
    assert abs(c["hc_eps"] - 1e-6) < 1e-12
    assert c["engram_layer_ids"] == [1, 4]
    assert c["engram_max_ngram_size"] == 3 and c["engram_n_heads"] == 2
    assert c["engram_head_dim"] == 8
    assert c["engram_primes"] == _HYF_PRIMES
    assert c["engram_offsets"] == _HYF_OFFSETS
    assert c["engram_table_rows"] == _HYF_ROWS
    assert c["engram_pad_id"] == VOCAB - 1
    assert c["engram_token_map"][:3] == [3, 10, 17]
    # A multiplier past 2**63 stays an exact integer.
    assert c["engram_multipliers"][4] == (1 << 63) + 99


def test_hy_v4_flash_synth_instantiates():
    import gmlx.models.hy_v4_flash.model as hy_v4_flash_model
    hy_v4_flash_model.ensure_registered()

    c = synthesize_config(_hy_v4_flash_meta(), tensor_shapes=_HYF_SHAPES)
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9]]))
    mx.eval(out)
    assert out.shape == (1, 9, VOCAB)
    assert bool(mx.all(mx.isfinite(out)))
    layers = model.model.layers
    assert len(layers) == 6
    # Head counts and the indexer follow the layer type.
    assert [layer.self_attn.num_heads for layer in layers] == [2, 2, 4, 4, 2, 4]
    assert [layer.self_attn.indexer is not None for layer in layers] == [
        not s for s in _HYF_SWA]


@pytest.mark.parametrize("key", [
    "attention.q_lora_rank", "attention.kv_lora_rank",
    "rope.dimension_count", "rope.freq_base_swa",
    "attention.sliding_window", "attention.indexer.head_count",
    "attention.indexer.key_length", "attention.indexer.kpool",
    "hyper_connection.count", "hyper_connection.epsilon",
    "hyper_connection.magnitude", "ple.ngram_size", "ple.heads_per_ngram",
    "embedding_length_per_layer_input", "engram.pad_token_id",
])
def test_hy_v4_flash_synth_requires(key):
    # A default for any of these loads cleanly and generates garbage.
    m = _hy_v4_flash_meta()
    del m[f"hy_v4_flash.{key}"]
    with pytest.raises(ValueError, match=key.rsplit(".", 1)[-1]):
        synthesize_config(m, tensor_shapes=_HYF_SHAPES)


@pytest.mark.parametrize("key, value, match", [
    # A per-layer list shorter than the trunk.
    ("attention.head_count", [2, 2, 4], "need 6"),
    ("attention.sliding_window_pattern", [False] * 5, "need 6"),
    ("attention.indexer.types", [True] * 4, "need 6"),
    ("expert_gating_func", 1, "sigmoid"),
    ("swiglu_clamp_exp", [10.0, 7.0] + [10.0] * 5, "non-uniform"),
    # Engram metadata that does not describe one table.
    ("ple.head_offsets", _HYF_OFFSETS[:-1], "inconsistent"),
    ("ple.layers", [4, 1], "out of order"),
    ("ple.layers", [1, 6], "out of range"),
])
def test_hy_v4_flash_synth_refusals(key, value, match):
    m = _hy_v4_flash_meta()
    m[f"hy_v4_flash.{key}"] = value
    with pytest.raises((ValueError, NotImplementedError), match=match):
        synthesize_config(m, tensor_shapes=_HYF_SHAPES)


def test_hy_v4_flash_synth_refuses_a_table_of_another_size():
    # The hash addresses rows by the metadata's offsets: a table with other
    # dimensions would be read at the wrong rows.
    shapes = dict(_HYF_SHAPES)
    shapes["per_layer_token_embd.weight"] = [8, _HYF_ROWS - 1]
    with pytest.raises(ValueError, match="engram table is 8 x 179"):
        synthesize_config(_hy_v4_flash_meta(), tensor_shapes=shapes)


# nemochonk (Mistral NemoChonk-Nano-95B-A7B)

def _nemochonk_meta() -> dict:
    # 4 trunk blocks (M-, M, ME, *E) + 1 trailing NextN/MTP block = 5 blocks.
    arch = "nemochonk"
    return {
        "general.architecture": arch,
        f"{arch}.vocab_size": VOCAB,
        f"{arch}.context_length": 4096,
        f"{arch}.embedding_length": 32,
        f"{arch}.block_count": 5,
        f"{arch}.nextn_predict_layers": 1,
        f"{arch}.feed_forward_length": [64, 0, 0, 0, 0],
        f"{arch}.attention.head_count": 4,
        f"{arch}.attention.head_count_kv": [0, 0, 0, 1, 1],
        f"{arch}.attention.key_length": 16,
        f"{arch}.attention.value_length": 16,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
        f"{arch}.attention.layer_norm_epsilon": 1e-6,
        f"{arch}.attention.indexer.head_count": 2,
        f"{arch}.attention.indexer.key_length": 16,
        f"{arch}.attention.indexer.top_k": 8,
        f"{arch}.expert_count": 8,
        f"{arch}.expert_used_count": 2,
        f"{arch}.expert_shared_count": 1,
        f"{arch}.expert_feed_forward_length": [0, 0, 24, 24, 24],
        f"{arch}.expert_gating_func": 2,
        f"{arch}.expert_weights_norm": True,
        f"{arch}.expert_weights_scale": 5.0,
        f"{arch}.moe_latent_size": 16,
        f"{arch}.router_bias_space": "score",
        f"{arch}.ssm.conv_kernel": 4,
        f"{arch}.ssm.group_count": 2,
        f"{arch}.ssm.state_size": 8,
        f"{arch}.ssm.time_step_rank": 2,
        f"{arch}.ssm.inner_size": 32,
        f"{arch}.ssm.decay_min": -20.0,
        f"{arch}.hyper_connection.count": 3,
        "tokenizer.ggml.tokens": ["t"] * VOCAB,
    }


_NC_SHAPES = {
    "token_embd.weight": [32, VOCAB],
    "output.weight": [32, VOCAB],
    "blk.0.attn_k.weight": [32, 3 * 2 * 8],
    "blk.4.ffn_pre_exp_norm.weight": [32],
}


def test_nemochonk_synth_fields():
    c = synthesize_config(_nemochonk_meta(), tensor_shapes=_NC_SHAPES)
    assert c["model_type"] == "nemochonk"
    assert c["num_hidden_layers"] == 4
    assert c["mtp_num_hidden_layers"] == 1
    assert c["num_key_value_heads"] == [0, 0, 0, 1]
    assert c["intermediate_size"] == [64, 0, 0, 0]
    assert c["moe_intermediate_size"] == [0, 0, 24, 24]
    assert c["layer_types"] == ["mamba", "mamba", "mamba", "full_attention"]
    assert c["mtp_num_key_value_heads"] == 1
    assert c["mtp_intermediate_size"] == 0
    assert c["mtp_moe_intermediate_size"] == 24
    assert c["mtp_has_pre_exp_norm"] is True
    assert c["num_experts"] == 8 and c["num_experts_per_tok"] == 2
    assert c["num_shared_experts"] == 1 and c["moe_latent_size"] == 16
    assert c["routed_scaling_factor"] == 5.0
    assert c["norm_topk_prob"] is True
    assert c["router_bias_space"] == "score"
    assert c["indexer_n_heads"] == 2 and c["indexer_head_dim"] == 16
    assert c["indexer_top_k"] == 8
    assert c["ssm_conv_kernel"] == 4 and c["ssm_n_group"] == 2
    assert c["ssm_state_size"] == 8 and c["ssm_time_step_rank"] == 2
    assert c["ssm_inner_size"] == 32 and c["ssm_householder_count"] == 3
    assert abs(c["ssm_decay_min"] - (-20.0)) < 1e-9
    assert c["hyper_connection_count"] == 3
    assert c["tie_word_embeddings"] is False

    # 4-D GGML-padded tensor shapes (Unsloth header-only scan) still resolve
    # ssm_householder_count and vocab_size from output.weight.
    m_4d = _nemochonk_meta()
    del m_4d["nemochonk.vocab_size"]
    del m_4d["tokenizer.ggml.tokens"]
    shapes_4d = {
        "token_embd.weight": [32, VOCAB, 1, 1],
        "output.weight": [32, VOCAB, 1, 1],
        "blk.0.attn_k.weight": [32, 2 * 2 * 8, 1, 1],
        "blk.4.ffn_pre_exp_norm.weight": [32, 1, 1, 1],
    }
    c_4d = synthesize_config(m_4d, tensor_shapes=shapes_4d)
    assert c_4d["ssm_householder_count"] == 2
    assert c_4d["vocab_size"] == VOCAB


def test_nemochonk_synth_instantiates():
    import gmlx.models.nemochonk.model as nemochonk_model

    nemochonk_model.ensure_registered()
    c = synthesize_config(_nemochonk_meta(), tensor_shapes=_NC_SHAPES)
    Model, ModelArgs = _get_classes(c)
    model = Model(ModelArgs.from_dict(c))
    mx.eval(model.parameters())
    out = model(mx.array([[1, 2, 3, 4, 5]]))
    mx.eval(out)
    assert out.shape == (1, 5, VOCAB)
    assert bool(mx.all(mx.isfinite(out)))


@pytest.mark.parametrize("key", [
    "attention.key_length",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "expert_used_count",
    "moe_latent_size",
    "ssm.conv_kernel",
    "ssm.group_count",
    "ssm.state_size",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "hyper_connection.count",
])
def test_nemochonk_synth_requires(key):
    m = _nemochonk_meta()
    del m[f"nemochonk.{key}"]
    with pytest.raises(ValueError, match=key.rsplit(".", 1)[-1]):
        synthesize_config(m, tensor_shapes=_NC_SHAPES)


@pytest.mark.parametrize("key, value, match", [
    ("attention.head_count_kv", [0, 0, 1], "entries for 4 trunk layers"),
    ("expert_gating_func", 1, "sigmoid"),
    ("router_bias_space", "prob", "router_bias_space"),
    ("hyper_connection.count", 4, "expected 3"),
])
def test_nemochonk_synth_refusals(key, value, match):
    m = _nemochonk_meta()
    m[f"nemochonk.{key}"] = value
    with pytest.raises((ValueError, NotImplementedError), match=match):
        synthesize_config(m, tensor_shapes=_NC_SHAPES)
