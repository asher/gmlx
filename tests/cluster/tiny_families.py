"""Tiny random-weight configs of every family with a cluster adapter,
shared by the cluster tests."""
from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_flatten

from gmlx.load.loader import build_model

_BASE = {"hidden_size": 32, "num_hidden_layers": 4, "intermediate_size": 64,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
         "rms_norm_eps": 1e-5, "vocab_size": 64, "max_position_embeddings": 128,
         "rope_theta": 10000.0, "tie_word_embeddings": False}
_MIXED = ["sliding_attention", "full_attention", "full_attention", "sliding_attention"]
_GDN = {"linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "full_attention_interval": 2}


def _cfg(model_type, **kw):
    return {**_BASE, "model_type": model_type, **kw}


CONFIGS = {
    "qwen3": _cfg("qwen3"),
    "qwen2": _cfg("qwen2"),
    "qwen3_moe": _cfg("qwen3_moe", num_experts=4, num_experts_per_tok=2,
                      decoder_sparse_step=1, mlp_only_layers=[0], moe_intermediate_size=16,
                      norm_topk_prob=True),
    "phi3": _cfg("phi3"),
    "seed_oss": _cfg("seed_oss"),
    "ernie4_5_moe": _cfg("ernie4_5_moe", use_bias=False, moe_num_experts=4, moe_k=2,
                         moe_intermediate_size=16, moe_layer_start_index=1),
    "minimax": _cfg("minimax", num_experts_per_tok=2, num_local_experts=4,
                    shared_intermediate_size=16, rotary_dim=4, intermediate_size=16),
    # Layers 1 and 3 run MiniMax sparse attention. Blocks of 2 tokens and a
    # top 2 make a 7-token prompt select blocks, so the sparse prefill and
    # decode run, not the dense form a short cache takes.
    "minimax_m3": _cfg("minimax_m3", num_experts_per_tok=2, num_local_experts=4,
                       dense_intermediate_size=64, shared_intermediate_size=16,
                       rotary_dim=4, intermediate_size=16,
                       mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
                       use_sparse_attention=True, msa_layers=[1, 3], sparse_index_dim=8,
                       sparse_num_index_heads=2, sparse_topk_blocks=2,
                       sparse_block_size=2),
    "granite": _cfg("granite", logits_scaling=2.0, attention_multiplier=0.125,
                    embedding_multiplier=4.0, residual_multiplier=0.5,
                    attention_bias=False, mlp_bias=False),
    "hunyuan": _cfg("hunyuan", attention_bias=False, moe_topk=2, num_experts=4,
                    num_shared_expert=1, use_mixed_mlp_moe=True, use_qk_norm=True,
                    use_cla=True, cla_share_factor=2, moe_intermediate_size=16,
                    rope_scaling={"type": "dynamic", "factor": 1.0, "alpha": 1000.0}),
    "deepseek_v3": _cfg("deepseek_v3", moe_intermediate_size=16, num_key_value_heads=4,
                        n_shared_experts=1, n_routed_experts=4, kv_lora_rank=16,
                        q_lora_rank=16, qk_rope_head_dim=4, v_head_dim=8,
                        qk_nope_head_dim=8, num_experts_per_tok=2, first_k_dense_replace=1),
    "glm4_moe": _cfg("glm4_moe", moe_intermediate_size=16, norm_topk_prob=True, n_group=1,
                     topk_group=1, n_shared_experts=1, n_routed_experts=4,
                     routed_scaling_factor=1.0, num_experts_per_tok=2,
                     first_k_dense_replace=1, rope_scaling=None, use_qk_norm=True,
                     attention_bias=False, partial_rotary_factor=0.5),
    "llama": _cfg("llama", layer_types=_MIXED, sliding_window=4),
    "smollm3": _cfg("smollm3"),
    "ministral3": _cfg("ministral3", layer_types=_MIXED, sliding_window=4,
                       rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                        "llama_4_scaling_beta": 0.1,
                                        "original_max_position_embeddings": 4}),
    "gemma3_text": _cfg("gemma3_text", num_hidden_layers=6, sliding_window=4,
                        sliding_window_pattern=3, query_pre_attn_scalar=8),
    "gemma2": _cfg("gemma2", query_pre_attn_scalar=8.0),
    "gemma": _cfg("gemma"),
    "gpt_oss": _cfg("gpt_oss", num_local_experts=4, num_experts_per_tok=2,
                    sliding_window=4),
    "glm4": _cfg("glm4", attention_bias=False, partial_rotary_factor=0.5),
    "qwen2_moe": _cfg("qwen2_moe", num_experts_per_tok=2, num_experts=4,
                      moe_intermediate_size=16, shared_expert_intermediate_size=16),
    "hy_v3": _cfg("hy_v3", num_experts=4, num_experts_per_tok=2, num_shared_experts=1,
                  expert_hidden_dim=16, first_k_dense_replace=1,
                  rope_parameters={"rope_type": "default", "rope_theta": 10000.0}),
    # Gated delta layers 0 and 2, full attention layers 1 and 3.
    "qwen3_5": _cfg("qwen3_5", **_GDN),
    "qwen3_5_moe": _cfg("qwen3_5_moe", **_GDN, num_experts=4, num_experts_per_tok=2,
                        moe_intermediate_size=16, shared_expert_intermediate_size=16),
    "qwen3_next": _cfg("qwen3_next", **_GDN, num_experts=4, num_experts_per_tok=2,
                       decoder_sparse_step=1, shared_expert_intermediate_size=16,
                       mlp_only_layers=[0], moe_intermediate_size=16,
                       partial_rotary_factor=0.5),
    # Two Mamba layers, attention, Mamba: some segments hold no attention.
    "granitemoehybrid": _cfg("granitemoehybrid", attention_bias=False,
                             embedding_multiplier=4.0, attention_multiplier=0.125,
                             logits_scaling=2.0, residual_multiplier=0.5,
                             layer_types=["mamba", "mamba", "attention", "mamba"],
                             num_local_experts=4, num_experts_per_tok=2,
                             shared_intermediate_size=16, mamba_n_heads=4, mamba_d_head=8,
                             mamba_proj_bias=False, mamba_d_state=8, mamba_d_conv=4,
                             mamba_n_groups=1, mamba_conv_bias=True),
    "falcon_h1": _cfg("falcon_h1", mamba_d_ssm=32, mamba_n_heads=4, mamba_d_head=8,
                      mamba_d_state=8, mamba_chunk_size=4, mamba_d_conv=4),
    # Mamba, attention, a dense MLP and a MoE layer (neither holds a cache),
    # Mamba, attention.
    "nemotron_h": _cfg("nemotron_h", attention_bias=False, mamba_num_heads=4,
                       mamba_head_dim=8, mamba_proj_bias=False, ssm_state_size=8,
                       conv_kernel=4, n_groups=1, mlp_bias=False, layer_norm_epsilon=1e-5,
                       use_bias=False, use_conv_bias=True,
                       hybrid_override_pattern=list("M*-EM*"), moe_intermediate_size=16,
                       moe_shared_expert_intermediate_size=16, n_group=1,
                       n_routed_experts=4, n_shared_experts=1, topk_group=1,
                       num_experts_per_tok=2, norm_topk_prob=True,
                       routed_scaling_factor=1.0),
    "lfm3": _cfg("lfm3", layer_types=["conv", "sliding_attention", "full_attention", "conv"],
                 sliding_window=4, conv_L_cache=3),
}

# GatherMM runs float32 only on the CPU, so the MoE families run float32;
# the dense ones run bfloat16, the served activation dtype.
F32 = {"deepseek_v3", "ernie4_5_moe", "glm4_moe", "gpt_oss", "hunyuan", "minimax",
       "minimax_m3", "qwen3_moe", "qwen2_moe", "hy_v3", "qwen3_5_moe", "qwen3_next",
       "granitemoehybrid", "nemotron_h"}


def dtype(model_type):
    return mx.float32 if model_type in F32 else mx.bfloat16


def build(model_type):
    mx.random.seed(7)
    model, _ = build_model(CONFIGS[model_type])
    model.set_dtype(dtype(model_type))
    mx.eval(model.parameters())
    return model


def copy(ref, model_type):
    model, _ = build_model(CONFIGS[model_type])
    model.set_dtype(dtype(model_type))
    model.load_weights(tree_flatten(ref.parameters()))
    mx.eval(model.parameters())
    return model
