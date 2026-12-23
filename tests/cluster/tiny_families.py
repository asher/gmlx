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
# Engram buckets of two tables of four columns each, tiling one table.
_PRIMES = [11, 13, 17, 19, 23, 29, 31, 37]
_OFFSETS = [sum(_PRIMES[:i]) for i in range(len(_PRIMES))]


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
    # Sliding, sliding, full, sliding, then two KV-shared layers: 4 reads
    # layer 3's KV and 5 reads layer 2's, so the cuts are 1 and 2. Per-layer
    # inputs on every layer.
    "gemma4_text": _cfg("gemma4_text", num_hidden_layers=6, global_head_dim=16,
                        num_kv_shared_layers=2, sliding_window=4, sliding_window_pattern=3,
                        hidden_size_per_layer_input=8, vocab_size_per_layer_input=64,
                        tie_word_embeddings=True),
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
                       num_hidden_layers=6, hybrid_override_pattern=list("M*-EM*"),
                       moe_intermediate_size=16,
                       moe_shared_expert_intermediate_size=16, n_group=1,
                       n_routed_experts=4, n_shared_experts=1, topk_group=1,
                       num_experts_per_tok=2, norm_topk_prob=True,
                       routed_scaling_factor=1.0),
    # KDA, MLA, KDA, MLA; layers 0 and 2 bank their inputs.
    "kimi_k3": _cfg("kimi_k3", num_key_value_heads=1,
                    layer_types=["linear_attention", "full_attention"] * 2, kda_head_dim=8,
                    ssm_conv_kernel=4, kda_gate_lower_bound=-5.0, q_lora_rank=16,
                    kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8,
                    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                    num_shared_experts=1, first_k_dense_replace=1, routed_expert_hidden_size=16,
                    has_routed_norm=True, attn_res_block_size=2),
    "lfm3": _cfg("lfm3", layer_types=["conv", "sliding_attention", "full_attention", "conv"],
                 sliding_window=4, conv_L_cache=3),
    # Wide residuals of four streams. A window of 4 rotates in the prompt; a
    # top-k of 1 over pools of 4 tokens takes the sparse path by the prompt's
    # end. Layers 0 to 2 route by token id.
    "deepseek_v4": _cfg("deepseek_v4", num_key_value_heads=1, head_dim=16, q_lora_rank=16,
                        o_lora_rank=8, o_groups=2, qk_rope_head_dim=8, sliding_window=4,
                        index_n_heads=2, index_head_dim=16, index_topk=1,
                        compress_ratios=[0, 4, 128, 4], compress_rope_theta=160000.0,
                        hc_mult=4, hc_sinkhorn_iters=5, hc_eps=1e-5, swiglu_limit=10.0,
                        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                        n_shared_experts=1, routed_scaling_factor=1.5, norm_topk_prob=True,
                        num_hash_layers=3, scoring_func="sqrtsoftplus"),
    # Layer 2 has no indexer and reuses layer 1's picks.
    "hy_v4": _cfg("hy_v4", num_key_value_heads=1, q_lora_rank=16, kv_lora_rank=16,
                  qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, index_n_heads=2,
                  index_head_dim=16, index_topk=4, index_is_full=[1, 1, 0, 1],
                  n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                  n_shared_experts=1, first_k_dense_replace=1, routed_scaling_factor=2.0,
                  swiglu_limit=10.0, hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0,
                  rope_theta=1e7),
    # Sliding layers 1 and 3; engram layers 1 and 3, the history on 1.
    "hy_v4_flash": _cfg("hy_v4_flash", num_attention_heads=[2, 4, 2, 4], q_lora_rank=16,
                        kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8,
                        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                        n_shared_experts=1, first_k_dense_replace=1, hc_mult=4, hc_eps=1e-6,
                        hc_magnitude=2.0, sliding_window=4,
                        sliding_window_pattern=[False, True, False, True], rope_theta=1e7,
                        rope_theta_swa=1e4, moe_latent_size=16, index_n_heads=2,
                        index_head_dim=16, index_topk=2, index_kpool=2,
                        index_types=[True, False, True, False], routed_scaling_factor=2.0,
                        swiglu_limit=10.0, engram_layer_ids=[1, 3], engram_max_ngram_size=3,
                        engram_n_heads=2, engram_head_dim=8,
                        engram_multipliers=[(1 << 62) + 12345, 39690085502883, 24229915018165,
                                            19457948045719, (1 << 63) + 99, 84779352922315],
                        engram_primes=_PRIMES, engram_offsets=_OFFSETS, engram_pad_id=63,
                        engram_token_map=[(7 * i + 3) % 64 for i in range(64)],
                        engram_table_rows=sum(_PRIMES)),
    # Gated delta, two MLA layers, gated delta: some segments hold no MLA.
    "glm5_next": _cfg("glm5_next", num_key_value_heads=1,
                      layer_types=["linear_attention", "full_attention", "full_attention",
                                   "linear_attention"],
                      kda_head_dim=8, q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8,
                      v_head_dim=8, index_n_heads=2, index_head_dim=8, index_topk=2,
                      index_kpool=2, n_routed_experts=4, num_experts_per_tok=2,
                      moe_intermediate_size=16, n_shared_experts=1, first_k_dense_replace=1,
                      routed_scaling_factor=2.5, hc_mult=4, hc_sinkhorn_iters=5),
    # Sources 2 and 4 publish the streams; engram layers 1 (the history) and
    # 3. Cuts 2 and 4: layer 3 reads layer 2's streams, layer 5 layer 4's.
    "deepseek_v41": _cfg("deepseek_v41", num_hidden_layers=6, head_dim=16, q_lora_rank=8,
                         qk_rope_head_dim=4, o_groups=2, o_lora_rank=4, n_routed_experts=4,
                         num_experts_per_tok=2, n_shared_experts=1, moe_intermediate_size=16,
                         index_n_heads=2, index_head_dim=8, index_topk=4, sliding_window=4,
                         hc_mult=4, compress_ratios=[0, 0, 2, 2, 1, 1],
                         kv_source_layers=[2, 4], index_key_layers=[2, 4],
                         index_source_layers=[2, 4, 5], engram_layer_ids=[1, 3],
                         engram_table_rows=[42, 42], engram_max_ngram_size=4,
                         engram_n_heads=2, engram_head_dim=8, engram_pad_id=2,
                         engram_multipliers=[3, 5, 7, 11, 13, 17, 19, 23],
                         engram_primes=[7] * 12, engram_offsets=[0, 7, 14, 21, 28, 35] * 2,
                         engram_token_map=[(i * 7) % 11 for i in range(64)]),
    # GDP+dense, GDP+MoE, Sparse MQA (no FFN, matching NemoChonk Nano; top_k=4
    # triggers sparse on 7-tok prompt and dense on 3-tok prompt), GDP+MoE;
    # 3-stream fp32 wide residual.
    "nemochonk": _cfg("nemochonk", num_key_value_heads=[0, 0, 1, 0], head_dim=8,
                      v_head_dim=8, intermediate_size=[64, 0, 0, 0],
                      moe_intermediate_size=[0, 16, 0, 16], moe_latent_size=16,
                      num_experts=4, num_experts_per_tok=2, num_shared_experts=1,
                      indexer_n_heads=2, indexer_head_dim=8, indexer_top_k=4,
                      ssm_n_group=2, ssm_state_size=8, ssm_time_step_rank=2,
                      ssm_inner_size=16, ssm_householder_count=3, ssm_conv_kernel=4,
                      hyper_connection_count=3),
}

# Gemma 4 E2B and E4B shaped: 35 layers whose last 20 share KV, a full
# attention layer every fifth (cuts 1-13), and 42 whose last 18 do, one
# every sixth (cuts 1-22).
GEMMA4_SHAPES = {
    "e2b": dict(num_hidden_layers=35, num_kv_shared_layers=20, sliding_window_pattern=5),
    "e4b": dict(num_hidden_layers=42, num_kv_shared_layers=18, sliding_window_pattern=6),
}

# GatherMM runs float32 only on the CPU, so the MoE families run float32;
# the dense ones run bfloat16, the served activation dtype.
F32 = {"deepseek_v3", "ernie4_5_moe", "glm4_moe", "gpt_oss", "hunyuan", "minimax",
       "minimax_m3", "qwen3_moe", "qwen2_moe", "hy_v3", "qwen3_5_moe", "qwen3_next",
       "granitemoehybrid", "nemotron_h", "deepseek_v4", "hy_v4", "hy_v4_flash", "glm5_next",
       "deepseek_v41", "kimi_k3", "nemochonk"}
# The families whose residual is several streams.
WIDE = {"deepseek_v4", "hy_v4", "hy_v4_flash", "glm5_next", "deepseek_v41", "nemochonk"}
# Families whose hyper-connection, routing or residual-score tables start
# at zero: random values make every stream, expert and banked layer differ.
ZEROS = WIDE | {"kimi_k3"}


def dtype(model_type):
    return mx.float32 if model_type in F32 else mx.bfloat16


def _fill_zeros(model):
    new = []
    for k, v in tree_flatten(model.parameters()):
        if v.dtype == mx.float32 and not mx.any(v).item():
            v = mx.random.normal(v.shape) * 0.02
        elif v.dtype == mx.float32 and (".hc." in k or k.endswith("hc_head_read")):
            v = v + mx.random.normal(v.shape) * 0.05
        elif k.endswith("tid2eid"):
            v = mx.random.randint(0, 4, v.shape).astype(v.dtype)
        new.append((k, v))
    model.load_weights(new)


def build(model_type):
    mx.random.seed(7)
    model, _ = build_model(CONFIGS[model_type])
    model.set_dtype(dtype(model_type))
    if model_type in ZEROS:
        _fill_zeros(model)
    mx.eval(model.parameters())
    return model


def copy(ref, model_type):
    model, _ = build_model(CONFIGS[model_type])
    model.set_dtype(dtype(model_type))
    model.load_weights(tree_flatten(ref.parameters()))
    mx.eval(model.parameters())
    return model
