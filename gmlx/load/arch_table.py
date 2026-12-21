"""GGUF architecture -> mlx-lm model mapping, and the load gate.

A GGUF is loadable iff:
  (a) its ``general.architecture`` maps to a ``model_type`` (this table),
  (b) the *installed* backend package defines ``class Model`` for that
      ``model_type`` - usually mlx-lm (``mlx_lm/models/<model_type>.py``), but a
      few archs are backed by mlx-vlm (``_MLX_VLM_BACKED``; e.g. DiffusionGemma) or
      by gmlx itself (``_GMLX_BACKED``; encoder embedders) instead, and
  (c) a config synthesizer exists for the arch
      (``config_synth.supported_arches()``) or an ``hf_source`` config override
      is supplied.

A few archs are implemented but *disabled* (``config_synth.DISABLED_ARCHES``):
the synth/remap/loader code is complete, but no correctly-converted GGUF is
known to exist, so the gate refuses them regardless of ``hf_source``.

``model_type`` and ``remap_alias`` are pulled from ``config_synth`` and ``remap``
so this module never becomes a second source for them - it only adds the
``family`` grouping and free-text ``notes``. "Has a synthesizer" is likewise
derived from ``config_synth.supported_arches()``, never hand-kept here, to avoid
the split-brain that overcounts coverage.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass

from gmlx.models.owned import OWNED_LM_MODELS, OWNED_VLM_MODELS

from . import config_synth
from .remap import ARCH_ALIAS


@dataclass(frozen=True)
class ArchEntry:
    gguf_arch: str       # general.architecture, e.g. "qwen35moe"
    model_type: str      # model_type, e.g. "qwen3_5_moe"
    family: str          # config-synth family that owns it
    remap_alias: str     # remap.ARCH_ALIAS target, e.g. "QWEN35MOE" ("" if none)
    notes: str = ""
    backend: str = "mlx-lm"   # which package ships `class Model` (mlx-lm | mlx-vlm | gmlx)
    caveat: str = ""          # one user-facing limit, rendered in docs/arch-coverage.md


# Archs whose model class lives in mlx-vlm rather than mlx-lm. Almost every text
# GGUF builds an mlx-lm class; the exception is a model that is fundamentally not
# a plain autoregressive LM (e.g. DiffusionGemma's block-diffusion encoder-decoder
# is implemented only in mlx-vlm), so the gate checks the right package for it.
_MLX_VLM_BACKED = {"diffusion-gemma"}

# Archs whose model class gmlx ships itself (bidirectional encoder embedders,
# not autoregressive LMs): gguf_arch -> the gmlx module defining ``class Model``.
_GMLX_BACKED = {
    "gemma-embedding": "gmlx.models.embedders.gemma_embedding",
    "gemma-embedding2": "gmlx.models.embedders.gemma_embedding2",
}


# gguf_arch -> (family, notes). family/notes are this module's contribution;
# model_type + remap_alias are filled from config_synth/remap below.
_FAMILY_NOTES = {
    "gemma4":         ("gemma",    "gemma-4 text tower (incl. the E2B/E4B omni and 12B unified-embedder LLMs); norm +1 bake undone on load; tied embeddings. Pairs with the gemma-4 mmprojs (--mmproj) for vision/audio, and with the gemma-4 assistant drafter (--draft-gguf) for MTP speculative decoding"),
    "gemma3":         ("gemma",    "gemma-3 1B/4B/12B; norm +1 bake undone on load; pass hf_source for 27B (query_pre_attn_scalar differs)"),
    "gemma3n":        ("gemma",    "gemma-3n E2B/E4B text tower (MatFormer); built as a standalone LanguageModel with a text_config-nested config (no wrapper prefix). AltUp (4 streams, predict/correct, coef clip 120) + LAuReL low-rank residual + per-layer input embeddings; alternating sliding(512)/full attention with separate sliding/global rope bases; KV-sharing on the last layers; tied embeddings; final logit softcap 30. Plain RMSNorm (no +1 bake). The stacked altup (un)projections are split per-stream on load"),
    "gemma2":         ("gemma",    "gemma-2 2B/9B; norm +1 bake undone; logit softcaps; pass hf_source for 27B (query_pre_attn_scalar differs). Note: mlx-lm's gemma2 has no sliding-window attention, so output is exact vs the GGUF reference only up to the 4096 window, and diverges above it (upstream mlx-lm limitation, not a loader issue)"),
    "gemma":          ("gemma",    "Gemma-1 2B/7B; norm +1 bake undone; head_dim (256) from key_length, not hidden//heads; tied embeddings"),
    "phi3":           ("phi3",     "Phi-3 mini/small/medium; fused qkv + gate_up; pass hf_source for 128K long-context (su/longrope) variants"),
    "glm4":           ("glm",      "GLM-4 9B/32B 0414 dense; 4 norms/layer (input/post-self-attn/pre-MLP/post-MLP); fused gate_up; partial rotary 0.5; QKV bias; untied lm_head"),
    "qwen2":          ("qwen2",    "Qwen2 / Qwen2.5 dense; QKV biases, tied embeddings on 0.5B/1.5B"),
    "qwen2moe":       ("qwen2",    "Qwen1.5-MoE-A2.7B; routed switch_mlp experts + shared expert + sigmoid shared gate; QKV biases; moe_intermediate from ffn_gate_exps shape (GGUF omits the KV key)"),
    "qwen3":          ("qwen3",    "Qwen3 dense (0.6B-32B); per-head qk-norm, NEOX rope (no qk-permute)"),
    "qwen35":         ("qwen3",    "Qwen3.5/3.6/3.8 dense hybrid: gated-DeltaNet linear attention with a full-attention layer every full_attention_interval; fused-GDN Metal kernels at runtime (GMLX_FUSED_GDN=0 disables); native-head MTP (nextn) -> --speculative needs no companion GGUF; a DFlash 2 drafter GGUF (--draft-gguf, z-lab Qwen3.8-27B-DFlash2) wins over the head when configured; Hadamard-folded files (PrismML Ternary Bonsai, PTQ1_0/PQ2_0) rotate activations at run time; the MiniCPM-V 4.6/4.7 text tower (minicpmv mmprojs, DSpark drafter)"),
    "qwen35moe":      ("qwen3",    "Qwen3.5/3.6 MoE (e.g. Qwen3.6-27B): the qwen35 gated-DeltaNet hybrid + fine-grained MoE with shared expert; fused-GDN kernels + native-head MTP as on qwen35; the MiniCPM-V 4.7 35B-A3B text tower (minicpmv4_7 mmproj, DSpark drafter via dflash_dspark)"),
    "qwen3moe":       ("qwen3",    "Qwen3-MoE (30B-A3B / 235B-A22B); all-MoE switch_mlp, no shared expert"),
    "qwen4exp":       ("qwen3",    "Qwen3.8-Flash-Next (llama.cpp PR 27742): the qwen35 gated-DeltaNet hybrid (sigmoid output gate, tiled V heads) + every-layer 512-expert MoE with shared expert, plus hyper-connections (4 residual streams, low-rank sigmoid mixers replacing every norm), QSA sparse attention (4-head indexer over mean-pooled blocks of 4 keys, top 512 blocks + the incomplete tail; dense below 2052 cached tokens) and PLE n-gram hash embeddings on layer 1 (320M-row IQ4_NL table kept as wire bytes, rows gathered per token). Vendored gmlx.models.qwen4_exp.model; all norms arrive +1 baked (passthrough). Qwen4 rides the same arch: dense files (no expert_count) run a SiLU GLU per layer at feed_forward_length (per layer when an array), PLE is optional, the layer schedule comes from attention.recurrent_layers, the tokenizer pre is qwen4 (qwen35 split, ignore_merges), and the default llama.cpp conversion keeps the MTP head in the model file, which drafts when present. Flash-Next's head is not in its shards: speculative decoding reads a companion GGUF, either the qwen4exp-mtp one built from the HF mtp.* tensors or the llama.cpp mtp-*.gguf NextN sidecar (arch qwen4exp, block num_hidden_layers, one joined eh_proj), autodetected beside the target or in an MTP/ folder, or named by --draft-gguf. Pairs with the Qwen3-VL mmproj (--mmproj) via a vendored wrapper on the qwen3_5 vision tower; mmproj and the companion MTP compose, so a --mmproj load speculates on text turns"),
    "sensenova_loop": ("qwen3",    "SenseNova-Loop-9B (OpenSenseNova llama.cpp 'sensenova_loop'): the qwen35 dense hybrid with a layer loop (physical layers [loop.start, loop.end) run loop.count times, each visit with its own KV or recurrent cache) and two-stream mHC routers (Sinkhorn-mixed residual streams) on the looped layers; the file stores each looped layer once and is folded to physical indices on read. Native-head MTP as on qwen35; pairs with its Qwen3.5 mmproj (--mmproj) for image input"),
    "qwen3vlmoe":     ("qwen3",    "Qwen3-Omni thinker text tower (MoE, qwen3moe layout); pairs with the Qwen3-Omni mmproj (--mmproj) for vision + audio input"),
    "qwen3vl":        ("qwen3",    "Qwen3-VL dense text tower (run on the 8B; Qwen3 dense layout, rope base from the file); the rotary position has three axes (time, height, width), and a text-only prompt puts the same position on all three, which reduces it to the one-axis rope of the qwen3 class; pairs with the Qwen3-VL mmproj (--mmproj) for image input, where the vision tower's deepstack features join the first decoder layers"),
    "llama":          ("llama",    "Llama-2/3, Mistral-7B-as-llama, Vicuna; SPM merges reconstructed from scores. Sparse-MoE variants (Mixtral-8x7B/8x22B) ship under this arch with an expert count -> routed to model_type=mixtral (block_sparse_moe + SwitchGLU); legacy per-expert split weights are coalesced to the stacked form on load"),
    "mistral3":       ("llama",    "llama.cpp 'mistral3' = Ministral-3 / Mistral-Small-3.1, Llama layout"),
    "nemotron_h_moe": ("nemotron", "NVIDIA Nemotron-H MoE hybrid (Nemotron-3-Super, Nemotron-3.5-Lightning, Nemotron-3.5-Bolt): Mamba2 SSM layers + NoPE attention layers + MoE MLPs; layer_norm_epsilon (not rms_norm_eps). Bolt (Puzzle) varies the expert count, width and top-k per layer and ships dense NVFP4 Mamba projections with per-tensor .scale tensors. Lightning appends an in-file NextN/MTP block (blk.{block_count-1}: combined attention+MoE + nextn.* fusion, excluded from the trunk) wired for --speculative; llama.cpp also ships it as a same-arch mtp-*.gguf sidecar usable via --draft-gguf"),
    "nemochonk":      ("nemochonk", "Mistral NemoChonk-Nano-95B-A7B-Preview (llama.cpp 'nemochonk'): 40-layer hybrid decoder combining Gated DeltaProduct (GDP) recurrent layers (3 Householder delta updates per token over [64, 128] state across ssm.group_count heads, depthwise causal conv1d width 4, softplus decay, post-gate per-head RMSNorm) and NoPE Multi-Query Attention layers (16 query heads, 1 KV head, head_dim 256) with a 4-head x 128-dim DSA Lightning indexer (LayerNorm Q/K, ReLU scoring, top-2048 causal selection, dense up to 2048 tokens). 3-stream static hyper-connections run across every trunk block in float32 (separate stream read, stream mix and stream write scalars, collapsed by hc_head_read before final RMSNorm). Dense layers and Shortcut Latent MoE layers (512 MXFP4 experts behind latent_down and latent_up + routed_norm, fp32 sigmoid routing with score- or logit-space selection bias, routed from a pre-mixer stream collapse while 1 shared expert runs on the post-mixer stream collapse) all use tanh-clamped squared ReLU relu(16 * tanh(x / 16))^2. Single-stream NextN/MTP block at blk.40 (Sparse MQA + Shortcut Latent MoE + nextn.* fusion, post-final-norm target hidden states) wired for --speculative from in-file blk.40 or a companion mtp-*.gguf sidecar. Pairs with its BF16 Pixtral vision mmproj (--mmproj, 30-layer 2D-RoPE ViT + 2x2 patch merger + 2-layer GELU MLP, OpenCV bicubic resize). Tekken tokenizer with [THINK]...[/THINK] reasoning and Mistral [TOOL_CALLS]name[ARGS]{...} tool calls. Model class owned by gmlx"),
    "deepseek2":       ("deepseek", "DeepSeek-V3/R1, Moonshot Kimi-K2.5/K2.7, + GLM-4.x MLA conversions (GLM-4.7-Flash); MLA attention (absorbed embed_q/unembed_out via KQuantMultiLinear, native Q8_0), fine-grained sigmoid-gated MoE + shared expert + group routing, leading dense block. The converter writes rope yarn_log_multiplier as 0.1 * mscale_all_dim, and the synth undoes the 0.1 factor (a raw read flattens attention ~1.85x). Kimi K2.x is ungrouped (384 experts, one group), and gmlx selects its own sampling family (t=1.0) from general.name. Its <|im_user|>/<|im_middle|> chat format leaves <think> open at the generation prompt, and the stock kimi_k2 tool parser reads its tool calls. K2.x pairs with its MoonViT mmproj (--mmproj, projector 'kimik25') for vision. V2 (softmax gating) not yet supported"),
    "deepseek4":      ("deepseek", "DeepSeek V4 Flash (256x8.4B, dwarfstar 'deepseek4' arch, not a llama.cpp conversion; parity reference is the ds4 engine). MLA-lite attention (low-rank q, single shared 512-dim KV latent K=V, grouped low-rank output proj, per-head fp32 sinks, tail-64 NEOX rope with inverse-rope'd output) in three per-layer variants from compress_ratios: sliding-window(128), +compressed pool, +lightning-indexer top-512 sparse. Manifold-constrained hyper-connections (4-stream 4D hidden, Sinkhorn mixing). Every-layer 256-expert MoE, sqrt-softplus gating + selection-only correction bias, first 3 layers hash-routed (tid2eid), shared expert, clamped SwiGLU. QAT round-trips (fp8-E4M3 KV, Hadamard+fp4-E2M1 indexer) reproduced on-path for logit parity. Model class vendored from mlx-lm PR #1192; separate MTP drafter GGUF (--draft-gguf, or autodetected next to the target) for speculative decoding - the DSpark sidecar in either container (gmlx deepseek4-dspark or llama.cpp dflash, e.g. the unsloth dspark release), or the legacy deepseek4_mtp_support nextn file. The Vision-Exp checkpoint (per-layer exp_probs_b_vl image router bias, embedding_length_out) pairs with its mmproj (--mmproj, projector deepseek4v): a native-resolution DeepSeek ViT (2-D rope, bidirectional per image) + 3x3 unfold aligner; each image becomes a block of sentinel ids past the vocab (lead pads, START, grid rows, END) with the reference's in-block bidirectional sliding-window attention and the image router bias on the text side; image turns run single-row with unquantized KV and blocks are prefilled whole"),
    "glm-dsa":        ("deepseek", "GLM-5.2 (DeepSeek-V3.2): deepseek2 MLA + fine-grained sigmoid-gated MoE plus a per-layer DSA 'lightning indexer' (top-k sparse-attention key selection) + an MTP/nextn layer (dropped on load). Reuses the DEEPSEEK2 remap (indexer.* patterns appended) -> mlx-lm model_type glm_moe_dsa (subclasses deepseek_v32)"),
    "glm4moe":        ("glm",      "GLM-4.5 / 4.6 (incl. GLM-4.5-Air); standard MHA (qk-norm, partial rotary) + DeepSeek-V3-style fine-grained sigmoid-gated MoE (shared expert, group routing, leading dense block). NextN/MTP layer dropped on load"),
    "deepseek41":     ("deepseek", "DeepSeek-V4.1-Flash (384x8.4B; the llama.cpp conversion, unsloth's 1017 quants among them, or the ds4 converter). The V4 skeleton with every block changed: engram conditional memory on layers 1 and 14 (a 384M-row x 256 hash-keyed n-gram table each, or one table holding both in the 1017 conversion, 24 rows per token from the last 4 token ids, gated into the 4 residual streams by a normalized stream-key dot product), hyper-connections whose collapse lags one sublayer (attention collapses with the previous FFN's pre-mix; no final-collapse head), and CSA2 attention: a 128 sliding window on every layer plus compressed-KV and lightning-index streams that 4 kv-source layers own and the layers after them read, pooling ratios 0/1/2, no post-projection q norm, no compressor positional table. Every-layer 384-expert MoE, sqrt-softplus gating, selection-only correction bias (with an image-token variant), 1 shared expert, clamped SwiGLU, no hash routing. Engram tables and routed experts both stream from SSD; the tables go through the table-streaming tier, the experts through the arena. DSML tool calls with leading-space tag names and a numeric 1-100 reasoning-effort budget; gmlx ships the V4.1 chat template because the GGUF embeds the V4 one. The vision encoder (--mmproj) comes in two forms: the ds4 encoder GGUF (arch deepseek4-vision), with raw HF tensor names, fused qkv and gate/up rows and its own keys rather than clip.* ones, and the llama.cpp clip conversion (projector deepseek41v, unsloth's 1017 mmproj), with clip names, fused attn_qkv, and the token budget, width cap and rope base fixed by clip.cpp rather than stored. Both hold the same DeepSeek ViT (2-D rope) + 3x3 unfold aligner as V4, with an image budget of 1024 tokens and no width cap. Each image becomes a block of sentinel ids past the vocab (START, grid rows each closed by a NEWLINE, END) in plain reading order with no lead pads and no pooling, so the text side attends causally and a block may be split across prefill chunks; the image router bias and the engram gate mask cover every block position. Model class owned by gmlx and installed over any upstream class of the same name"),
    "glm5-next":      ("glm",      "GLM-5.3-Flash (320B-A18B, llama.cpp glm5-next; the first uploads carry 'glm5next' from the closed PR #27754, the same model under another name, see that row); hybrid KDA linear attention (kimi-k3's per-key-channel-decay delta rule with a -5.0 lower-bound sigmoid decay gate and a low-rank g_a/g_b output gate, short conv1d Q/K/V) 3 of every 4 layers + nope-only MLA on the rest (per-layer head_count_kv, 0 = KDA; absorbed embed_q/unembed_out, head dim 256, NO rope anywhere). MLA layers carry a pooled DSA lightning indexer: keys+gates pooled 4:1 through an additive-positional-table compressor, top-512 pools expanded x4 + partial tail = 2051 sparse keys (dense below that). Fine-grained sigmoid MoE (288 experts top-8, selection-only correction bias, x2.5 renorm, 1 shared expert, 3 leading dense layers) with clamped SwiGLU (limit 10) everywhere. 4-stream sinkhorn hyper-connections (deepseek4's parameterization; final collapse = unweighted mean). Native MTP/NextN block past the trunk. glm4 BPE pretokenizer (ignore_merges), [gMASK]<sop> chat format, reasoning_effort template control. Hybrid cache is non-trimmable -> chat re-prefills on trim. Pairs with its mmproj (--mmproj) for vision. Model class owned by gmlx and installed over any upstream class of the same name"),
    "glm5next":       ("glm",      "GLM-5.3-Flash under the arch name of llama.cpp PR #27754, closed unmerged, which the first GGUF uploads carry. Same model, keys and tensors as glm5-next; metadata is read under the file's own prefix"),
    "gpt-oss":        ("gpt-oss",  "OpenAI gpt-oss 20B/120B; MoE (no dense MLP) with per-head attention sinks, alternating sliding/full attention, YaRN rope, and native MXFP4 experts (packed-repacked in RAM, or zero-copy GGUF wire bytes for streaming/over-RAM - never dequantized). Attn/embed/output Q8_0; router/norms/biases F32"),
    "seed_oss":       ("seed_oss", "ByteDance Seed-OSS 36B dense; plain Llama layout, explicit head_dim from attention.key_length (!= hidden//heads), NEOX rope (no qk-permute); F32 q/k/v attention biases claimed explicitly (attention_bias derived from tensor presence); tie_word_embeddings derived from output.weight presence"),
    "smollm3":        ("llama",    "HuggingFace SmolLM3-3B; Llama backbone (reuses the LLAMA remap alias incl. qk-permute, NORM rope) with NoPE on every 4th layer - llama.cpp hardcodes the step to 4, matching mlx-lm's no_rope_layer_interval default, so no GGUF KV drives it"),
    "granite":        ("granite",  "IBM Granite 3.x/4.x dense; Llama layout (reuses the LLAMA remap alias incl. qk-permute, NORM rope) + four runtime scalar multipliers (embedding_scale/residual_scale/attention.scale/logit_scale) applied at runtime, not folded into weights"),
    "ernie4_5-moe":   ("ernie",    "Baidu ERNIE-4.5-MoE (21B-A3B); fine-grained MoE (stacked routed experts -> SwitchGLU) + shared expert behind leading dense layers, softmax or aux-free sigmoid gating. NORM rope but mlx-lm uses traditional=True => Q/K pass through un-permuted (HF-native); the e_score_correction_bias is dropped on load (mlx-lm gates without it)"),
    "minimax-m2":     ("minimax",  "MiniMax-M2 (230B-A10B); every-layer fine-grained sigmoid-gated MoE (no dense layers, no shared expert) with full attention, full-width qk-norm (RMSNorm over head_dim*n_heads), and partial rotary (rotary_dim < head_dim). NEOX rope (no qk-permute); router/experts/correction-bias nested under block_sparse_moe.*; head_dim != hidden//heads (from key_length)"),
    "minimax-m3":     ("minimax_m3", "MiniMax-M3 and M3.1-Flash (428B-A23B); M2's GQA base (partial rotary, head_dim from key_length, NEOX rope) plus gemma-style +1 RMSNorms (unbaked on load), per-head qk-norm, and a DeepSeek-V3-shaped MoE: leading dense layers, sigmoid gating + correction bias, routed weights renormalized x expert_weights_scale, per-layer shared expert (block_sparse_moe.shared_experts). SwiGLU-OAI activation. MSA sparse attention (llama.cpp PR #24908 semantics): a per-GQA-group indexer max-pools scores into 128-token blocks and top-16 blocks (local block forced) bound attention to 2048 KV per query - the form the model is trained with; runs on each layer that carries the indexer (the MoE layers on M3, every layer on M3.1-Flash), whenever the GGUF carries the blk.N.indexer.* tensors or a `*indexer*.gguf` sidecar sits next to the model (GMLX_INDEXER_SIDECAR overrides discovery, GMLX_MSA_DISABLE=1 forces dense for A/B). Indexless GGUFs fall back to dense with a one-time warning (exact to 2048 tokens, degrades beyond - reasoning loops). Thinking tags are `<mm:think>`/`</mm:think>` (template-detected; the vocab's legacy `</think>` entries are decoys). Model class vendored from mlx-lm PR #1401 (+ gmlx MSA extension) until upstream ships models/minimax_m3.py"),
    "hunyuan-moe":    ("hunyuan",  "Tencent Hunyuan-A13B; softmax-gated fine-grained MoE + per-layer shared expert, per-head qk-norm (named query/key_layernorm), NTK-alpha rope. NEOX rope (no qk-permute); router -> mlp.gate.wg, shared expert -> mlp.shared_mlp; the GGUF materializes k/v on every layer so use_cla=False; rope alpha defaults to 1.0 (folded into freq_base); top-k router scores renormalized at load (norm_topk_prob - upstream mlx-lm omits it and degenerates)"),
    "hy_v3":          ("hunyuan",  "Tencent Hy3 (299B-A21B, llama.cpp PR #25395); sigmoid-gated fine-grained MoE (192 experts top-8) with selection-only expert bias (exp_probs_b, stored suffix-less) + top-k renorm x expert_weights_scale + one ungated shared expert, single leading dense layer (derived from tensor presence - no KV), per-head qk-norm, plain NEOX rope theta 11.16M (no qk-permute). Native MTP/NextN block past the trunk (stripped from the trunk on load; drafts via HyV3MTPDrafter - single-depth head, block_size 2, GMLX_HY3_MTP_BLOCK raises it). Router gate + expert bias pinned fp32 (llama.cpp routes fp32). HF enable_lm_head_fp32 pinned off (llama.cpp, the parity oracle, also computes the head in compute dtype). Early community GGUFs with arch 'hy-v3' (dash) are not mapped - reconvert. Model class vendored from mlx-lm PR #1485 with the MTP hidden-state wiring fixed to the vLLM-verified post-final-norm form"),
    "hy_v4":          ("hunyuan",  "Tencent Hy4 (256x29B, llama.cpp hy_v4, the HY4-preview architecture under the name llama.cpp merged). The hyv4 block: gated absorbed MLA with per-head sinks, a DSA lightning indexer on the layers the GGUF's indexer.types marks, 4-stream independent hyper-connections and a sigmoid MoE (256 experts top-8). The VL conversion stores each head's rope rows in NeoX order and writes rope.dimension_sections, so the rope runs non-traditional on those files. STQ1_0 experts are GGML type 44 in these files. Drafts with Tencent's DFly2 companion (arch hy_v4_dfly2): five dense MLA layers over the target's own cached keys at layers 61-77, the selections their indexers made, and a corrected head. Model class owned by gmlx"),
    "hyv4":           ("hunyuan",  "Tencent HY4-preview (256x29B, llama.cpp LLM_ARCH_HYV4); absorbed MLA in the DeepSeek-V3.2 shape (q_lora 2048, kv_lora 512, MLA head 256 = nope 192 + rope 64, head_count_kv 1, scale 256**-0.5) with three additions: per-head learnable attention sinks folded into the softmax normalizer, a sigmoid gate on the decompressed attention output before o_proj, and a per-token DSA lightning indexer (32 heads x 128 dims, top-k 2048, rope on the last 64 dims - the reverse of deepseek_v32) on the 21 layers marked full by attention.indexer.is_full; the other 57 layers reuse the most recent preceding full layer's selection and carry no indexer weights. Below 2048 cached keys the selection is the identity and attention is dense. iHC (independent hyper-connections): 4 parallel residual streams, one [4*hidden -> 8] mixer per sublayer producing 4 pre gates that collapse the streams and 4 post gates (magnitude 2.0) that redistribute the sublayer output, all fp32, with no sinkhorn/comb term - the delta from deepseek4 - and a learned collapse head before the final norm. Sigmoid MoE (256 experts top-8, selection-only correction bias, renorm x 2.827, 1 shared expert, 1 leading dense layer) with clamped SwiGLU (limit 10) on the routed experts only - the shared and dense MLPs are plain. Interleaved rope (LLAMA_ROPE_TYPE_NORM, matching vLLM is_neox_style=False; transformers 5.15 switched to rotate_half and llama.cpp deliberately did not follow) at theta 1e7, no scaling. gpt2 byte-level BPE on the deepseek3-llm 3-regex pretokenizer; every control tag carries a :6124c78e suffix. No MTP: the converter drops the nextn layers; the DFly2 companion (arch hy_v4_dfly2) drafts for it. --kv-bits has no effect and KV stays fp16 (quantized SDPA has no sinks argument). Model class owned by gmlx and installed over any upstream class of the same name"),
    "hy_v4_flash":    ("hunyuan",  "Tencent Hy4-flash (512x71B, llama.cpp hy_v4_flash from the AngelSlim patch, not in llama.cpp master). The HY4-preview skeleton (gated absorbed MLA with per-head sinks, q_lora 1024, kv_lora 512, MLA head 256 = nope 192 + rope 64; 4-stream independent hyper-connections with a learned collapse head) as a hybrid stack over one latent geometry: sparse layers (32 heads, rope theta 1e7) attend the whole context through a pooled lightning indexer, sliding-window layers (64 heads, window 512, rope theta 1e4) attend the last 512 tokens. The indexer (16 heads x 128 dims, rope on the last 64 dims) stores a value and a gate per token, both projections of the RMS-normed key, pools each group of 4 to one normed key rotated at the group's first position, scores the pools that end before the query's own group, keeps the top 511 and always attends the own group: 2048 keys at most, dense up to 2048 cached keys. RMSNorm after the attention output and after the FFN. Sigmoid MoE (512 experts top-16, selection-only correction bias, renorm x 3.998, 1 shared expert, 1 leading dense layer) whose routed experts run at a 1536 latent width between a down and an up projection, with clamped SwiGLU (limit 10) on the routed experts only. Engram on 4 layers: one 660M-row x 96 n-gram hash table for all of them (GGML type 43 as plain F8_E4M3, one byte per value, alone in the second shard), 16 rows per token from the last 3 token ids hashed in uint64, each row RMS-normed, a fused key/value projection with a bias, gated into the 4 streams by a normalized stream-key dot product with a per-stream offset. The table is held in memory as its bytes when the whole model fits the budget and the memory free at load, else read from the file through the table tier, so the experts stay in memory. Interleaved rope, no scaling. gpt2 byte-level BPE on the hy_v4 pretokenizer; every control tag carries a :6124c78e suffix. Model class owned by gmlx"),
    "kimi-k3":        ("kimi",   "Moonshot Kimi-K3 (2.8T-A50B, llama.cpp PR #26185); hybrid KDA linear attention (per-key-channel-decay delta rule via the fused gated_delta kernels, short conv1d Q/K/V, full-rank sigmoid output gate) + nope-only MLA every attn_res-th-ish layer (per-layer head_count_kv array, 0 = KDA; absorbed embed_q/unembed_out, sigmoid output gate, NO rope anywhere), cross-layer residual attention (softmax-scored convex mix over banked residual checkpoints, restart on bank layers), latent MoE (896 experts top-16 at routed_expert_hidden_size behind routed_down/routed_up, sigmoid gating + correction bias, shared experts at full width), and situ activation replacing SwiGLU everywhere. ssm_a arrives folded (-exp(A_log)) and stays folded. Native MXFP4 experts (gpt-oss codec). XTML chat format (<|open|>tag<|sep|>), tiktoken kimi-k2 pretokenizer, EOS 163586 <|end_of_msg|>. Hybrid cache is non-trimmable -> chat re-prefills on trim. Model class owned by gmlx and installed over any upstream class of the same name (kimi_linear is the nearest relative)"),
    "muse-glimmer":   ("muse",     "Meta Muse Glimmer 30B and 1.5 30B (llama.cpp 'muse-glimmer'); dense 52-layer sandwich-norm decoder - pre/post norms around both attention and FFN, at two epsilons (1e-5 pre/final, 1e-8 post) - with an afmoe-shaped attention output gate (sigmoid(x_norm @ W_gate) applied before o_proj), per-head qk-norm whose weights are synthesized at conversion to absorb qk_scale_factor (q_norm a uniform 3.87, k_norm ones), an unweighted RMSNorm on the token embeddings before layer 0, and a logit scale (output_multiplier 0.196) + gemma-style tanh softcap at 20. Attention runs a 3-of-4 sliding window (2048) with RoPE, and full attention with NoPE on every 4th layer - the inverse of the usual arrangement, and the reason the model card says '131072+': the largest positional offset ever resolved is the 2048 window, so there is no rope extrapolation ceiling and past 131k the only limit is KV memory at ~13 KB/token (just the 13 global layers grow; the 39 sliding ones are pinned by their rotating cache). The four per-layer norms carry a baked +1 that a plain RMSNorm consumes as-is (no gemma unbake). NORM rope with Q/K un-permuted at conversion => traditional=True, no qk_permute. Model class owned by gmlx and installed over any upstream class of the same name (afmoe is the nearest relative). Pairs with the Muse Glimmer mmproj (--mmproj, projector 'muse-glimmer' or 'muse-glimmer-1.5') for vision and video, and with the DFlash / DFlash2 drafter GGUF for speculative decoding (autodetected next to the target, or --draft-gguf); the two compose, so a --mmproj load speculates on text, image and video turns"),
    "muse-spark":     ("muse",     "Meta Muse Spark Open 816B-A42B (llama.cpp 'muse-spark'); 62 layers at d=8192 with Muse Glimmer's attention (sigmoid output gate from the normed input, per-head qk-norm whose q weight carries the MetaP scale, RoPE theta 5e5 on the 2048-window sliding layers and NoPE on every 4th global layer, an unweighted RMSNorm on the token embeddings, logit scale 0.177 and a tanh softcap at 20) plus a weightless per-head RMSNorm on the attention output, weightless post-attention and post-FFN norms at post_norm_eps 1e-8, and norm-preserving residuals (x*alpha + branch*beta, per-channel alpha/beta resolved at conversion, kept fp32). Every layer routes a latent MoE: the router reads the full-width FFN input (fp32 sigmoid, selection-only exp_probs_b bias, top-8 of 256, renormalized), the experts run SwiGLU at moe_latent_size 4096 between latent_down and latent_up, and each expert output is scaled by post_exp_norm and normalized before the router weights apply. No shared expert, no MTP. The folded +1 norms load as plain gains. NORM rope with Q/K un-permuted at conversion => traditional=True, no qk_permute. Tool calls use Muse Glimmer's ATEM parser. Model class owned by gmlx (muse_glimmer is the nearest relative)"),
    "k2-horizon":     ("k2-horizon", "IFM K2 Horizon (llama.cpp 'k2-horizon'), dense 7B and MoVA 36B-A4B; GQA with NeoX rope at theta 1e7 and 512K native context. Every norm is a group RMSNorm: one RMS statistic per equal slice of the width (attention.group_norm_groups, 4 on the 7B, 2 on MoVA) and one full-width gain. MoVA adds an output gate on every layer (log2(1 + 2^g) of a projection of the normed input, applied before o_proj), 3 leading dense layers, then a sigmoid MoE (100 experts top-8, selection-only bias, renorm x 2.5, 1 shared expert) and mixture-of-value-attention: V is the weighted sum of silu(W_k x) over the top-4 of 64 value experts, routed with the FFN router's gating, renorm and scale and a selection-only bias. The value router weight is quantized on the wire. The value experts stay resident under expert streaming. Optional per-head Q/K norm before rope, absent in the public files. gpt2 byte-level BPE on the k2-horizon pre (llama3 split with marks, ZWNJ and ZWJ in letter runs); <|ifm|im_end|> ends a turn. Reasoning effort high/medium/low selects <ifm|think>, <ifm|think_fast> or <ifm|think_faster>; tool calls ride <ifm|tool_calls>."),
    "beam":           ("beam",     "Reflection Beam-1.0 501B-A23B (llama.cpp 'beam'); 52 layers at d=5120, GQA 48/8 at head_dim 128 with per-head qk-norm and a sigmoid output gate (W_g over every head plus one bias per head, from the normed input) before o_proj. Five sliding-window layers (512) with NeoX rope at theta 1e4 for every full layer; the full layers are NoPE and scale q by (1 + (pos + 1) / 2048)^0.1. Sandwich norms (post-attention and post-FFN) and depth-scaled residuals: h/sqrt(i) + r*sqrt((i-1)/i) with i = 2(l+1) after attention and 2(l+1)+1 after the FFN. Three dense SwiGLU layers, then a sigmoid MoE (256 experts top-8, 8 groups top-4 by the sum of each group's top-2 biased scores, selection-only exp_probs_b, renorm x 2.5, no shared expert). Router and gate bias fp32. Tanh softcap 30 on the head. Modified Harmony chat format (analysis and final channels) with XML tool-call bodies. The 134 GB UD-IQ2_XXS file streams its experts on a 128 GB Mac. Model class owned by gmlx (no mlx-lm class)"),
    "ricursive":      ("ripple",   "Ricursive Ripple (llama.cpp 'ricursive'); 80 layers at d=5120, GQA 80/8 at head_dim 128 with per-head qk-norm and four norms per layer. 64 sliding-window layers (1024 tokens including the query) with NeoX rope at theta 1e4, and every fifth layer full attention with NoPE, from attention.sliding_window_pattern (period 5 when absent), which must equal attention.rope_pattern when present. Token embeddings scaled by embedding_scale; that scaled embedding is x0, and each layer's V input is lerp(x0, attn_norm(x), sigmoid(attn_vres_lambda)). A sigmoid output gate (attn_gate) from the attention input multiplies the attention output before o_proj. Dense SwiGLU at ff 40960 with a per-layer clamp (swiglu_clamp: gate capped above, up clipped both ways, before the activation). The gate and the value residual are in every layer or in none. dbrx pre; ChatML with <think> reasoning and <tool_call> JSON tool calls. Model class owned by gmlx (no mlx-lm class)"),
    "inkling2":       ("inkling",  "Thinking Machines Inkling 2 (llama.cpp 'inkling2' and 'inkling2_loop'); 24 layers at d=2304 whose core (layers 6-17) runs three times with shared weights, so a token makes 48 layer visits. The Unsloth layout ('inkling2') writes one block per visit and packs the loop message queries; the mainline layout ('inkling2_loop') writes the 24 physical layers. Both load to the same model. No rope: attention adds a learned relative-position bias (16-dim projection over 1024 distances, minus a per-head sink, with a zero sink logit), L2 row clips on Q, K and the bias projection, and a log-length query scale on the 4 full layers; the other 20 use a 1024-token window. Each sublayer input is a softmax depth mix over block residual checkpoints (block size 6). Short convolutions (width 4) on K, V and both sublayer outputs; the full layers add per-head dynamic taps. Loop passes restart from the prelude output and gate a message from the previous pass into Q, K, V and the FFN input through low-rank controllers. Sigmoid MoE (128 experts top-8, selection-only bias, renorm x 8) with SITU activation and a per-expert scale on the fused gate_up. Tanh softcap 30; vocab padded to 201024, logits sliced to 200058. GPT4O pre, no BOS. Model class owned by gmlx"),
    "inkling2_loop":  ("inkling",  "The llama.cpp mainline layout of Thinking Machines Inkling 2: the 24 physical layers, with the loop core in loop.start, loop.end and loop.count. Files with loop.varying set are refused. See inkling2"),
    "flint":          ("flint",    "RecursiveSI Flint (llama.cpp 'flint'); 49 layers at d=2048, GQA 32/4 at head_dim 128 with per-head qk-norm and per-head attention sinks on every layer. 35 sliding-window layers (513 tokens including the query) with NeoX rope at theta 1e4, and 14 full-attention layers with NoPE, from attention.sliding_window_pattern, which must equal attention.rope_pattern. Two dense SwiGLU layers (ff 6144), then a sigmoid MoE (256 experts top-6 at ff 512, optional selection-only exp_probs_b, renormalized, no scale) plus one ungated shared expert at ff 1024 (two experts merged at conversion). Router fp32. A float16 graph holds the residual stream in float32 and runs the MoE in bfloat16, because number tokens drive the last layers past 65504. gpt2 byte-level BPE on the flint pre (three sequential splits, no normalizer); <|user|>, <|observation|> and <|developer|> also end a turn. GLM-style <think> reasoning and <arg_key>/<arg_value> tool calls. The release is all Q4_1. Model class owned by gmlx (no mlx-lm class)"),
    "lfm3":           ("lfm",      "Liquid AI LFM3 (llama.cpp 'lfm3'): LFM3-1.7B and the text towers of LFM3-Omni-2B, LFM3-VL-2B and LFM3-Audio-2B; 24 layers at d=2048. 13 gated short convolutions (in_proj gives B, C and x; a depthwise causal convolution of width 7 over B*x; out_proj reads C*conv), 5 sliding-window attention layers (256) and 6 full-attention layers, from the per-layer head_count_kv and attention.sliding_window_pattern. GQA 16/4 at head_dim 128 with per-head qk-norm and a sigmoid output gate of one value per head, projected from the normed input. NeoX rope in float32: theta 1e4 on the sliding layers, and theta 1e6 over the first 64 dims on the full layers, with the split read from the rope_freqs tensor. Sandwich norms after the operator and the FFN, SwiGLU, tied head. The conv taps stay fp32. Files with a named tts chat template are capped at 32,768 tokens of context. d1 decision files (attention.causal false) read their full layers both ways and answer /v1/systemone only. Model class owned by gmlx (the mlx-lm lfm2 class has none of the sliding layers, the gate, the sandwich norms or the partial rotation)"),
    "graniteswitch":  ("granite",  "IBM Granite Switch 4.1 (llama.cpp 'graniteswitch'); Granite 4.x dense (runtime embedding/residual/attention/logit multipliers, tied embeddings) with a fused attn_qkv whose Q/K rows are permuted for NORM rope, so rope runs traditional on the wire layout. Every layer carries stacked BF16 LoRA pairs on q/k/v/o/gate/up/down, one slot per embedded adapter plus an all-zero slot 0, rank padded to adapters.lora_rank. A control token (adapters.token_ids_activate) embeds as its substitute token and switches every later token of its sequence to its adapter: the slot is the rounded mean of the visible control slots, llama.cpp's router head without the softmax, kept per position in a float32 router cache after the trunk caches. The LoRA deltas reach the cached K/V. The router cache puts the prompt cache on whole-prefix snapshots (exact mode), not KV blocks, and the KV policy skips it, so --kv-bits keeps the last trunk layer fp16. The GGUF also carries tokenizer.chat_template.systemone for the decision adapter. Model class owned by gmlx (the HF class has separate projections and a learned switch layer)"),
    "granitehybrid":  ("granite",  "IBM Granite 4.x hybrid (H-Micro/H-Tiny/H-Small); alternating Mamba2 + attention (layer_types from per-layer head_count_kv==0), softmax MoE + fused-input shared MLP (loader pre-fuses ffn_{gate,up}_shexp -> input_linear), granite runtime multipliers, NoPE via rope.scaling.finetuned=false. NORM rope => qk_permute on attention layers"),
    "falcon-h1":      ("falcon",   "TII Falcon-H1 (0.5B-34B); parallel attention + Mamba2 in every layer (one input_layernorm feeds both, outputs summed), dense gated MLP under feed_forward.*, explicit head_dim from key_length. NEOX rope (no qk-permute). The muP multiplier zoo is folded into the wire weights at convert => synth pins every multiplier neutral; ffn_norm/ssm_a/ssm_d stored with no .weight suffix"),
    "qwen3next":      ("qwen",     "Qwen3-Next-80B-A3B; gated-DeltaNet linear attention (3 of every 4 layers) + gated full attention (gate fused in attn_q), every-layer 512-expert MoE + shared expert. NEOX rope (no qk-permute, not qwen35's packing). Both GDN wire layouts load: legacy fused ssm_in -> in_proj_qkvz; the newer split attn_qkv/attn_gate via a load-time module split (loader swaps in_proj_qkvz for in_proj_qkv/in_proj_z, skipping the runtime de-interleave). V heads HF-grouped (kv_head_layout grouped, not qwen3.5's tiled order); +1 norm bake is what mlx-lm expects (passthrough)"),
    "gemma-embedding": ("gemma",   "EmbeddingGemma 300M; a gemma3 text backbone run as a bidirectional sentence encoder (mean pool + a 2-layer dense head), built into gmlx's own encoder (gmlx.models.embedders.gemma_embedding, on mlx-lm gemma3_text blocks). Reuses the GEMMA3 remap/synth; norm +1 bake undone; dense_2/dense_3 -> the Model's dense.0/dense.1; tied embeddings"),
    "gemma-embedding2": ("gemma",  "EmbeddingGemma 2 (270M text, plus vision and audio towers in an mmproj); a Gemma 4-style bidirectional encoder, 24 layers at d=512 with 4 query heads. Sliding layers at head_dim 256 with 2 KV heads and a symmetric window of 512 on each side (the GGUF stores the full 1024), full layers every sixth at head_dim 512 with 1 KV head; default rope at theta 1e4 / 1e6 on the full head width, attention scale 1, q/k norms and a scale-free v norm. Projection-only per-layer inputs: one 512-wide slice per layer of a projection of the input embeddings, gated in after the MLP. Mean pool, then output.weight projects 512 -> 768, L2 norm, Matryoshka to 512/256/128. The mmproj carries the Gemma 4 vision (gemma4v) and audio (gemma4a) towers; media soft tokens replace the placeholder embeddings unscaled. Complete fail-closed remap (GEMMA_EMBEDDING2); gmlx's own encoder (gmlx.models.embedders.gemma_embedding2); never float16"),
    "diffusion-gemma": ("gemma",   "DiffusionGemma 26B-A4B; a non-autoregressive encoder-decoder block-diffusion model on the gemma-4 MoE backbone (each decoder layer runs a dense MLP + routed experts in parallel; encoder and decoder share weights bar a per-layer scalar). The decoder denoises a fixed-length canvas over reverse-diffusion steps with an entropy-bound sampler. Model class + denoising engine live in mlx-vlm (model_type diffusion_gemma); the backbone homes under model.decoder.* with the expert gate_up kept fused, plus the self-conditioning gated MLP. Single text-only GGUF (vision tower dropped at convert). Also answers structured decisions on POST /v1/systemone through gmlx/systemone/"),
}


# gguf_arch -> the one limit a user hits with this arch, in one sentence. Rendered
# as the caveat column of docs/arch-coverage.md; `notes` above is the
# implementation record and is not rendered.
_CAVEATS = {
    "deepseek2": "DeepSeek-V2, with softmax gating, is not supported.",
    "deepseek4": "The GGUF is not a llama.cpp conversion.",
    "deepseek41": "Drafts with DSpark (`--draft-gguf`). An engram table too large for one GPU buffer, or of a model that fits the budget without it, is read from the file.",
    "gemma2": "Pass hf_source for 27B. Output matches llama.cpp only up to 4096 tokens, the size of the model's sliding attention window.",
    "gemma3": "Pass hf_source for 27B.",
    "phi3": "Pass hf_source for the 128K long-context variants.",
    "hy_v3": "Early GGUFs whose arch is hy-v3 with a dash are not mapped. Reconvert them.",
    "hy_v4_flash": "Drafts with MTP or DFly2; batched rows decode without it. Holds its engram table if the model fits its memory budget. Ignores `--kv-bits`; refuses rope options.",
    "hy_v4": "Drafts with DFly2 (arch hy_v4_dfly2) beside it or from `--draft-gguf`, one sequence at a time. `--kv-bits` has no effect. STQ1_0 needs mlx-kquant 0.5.15.",
    "hyv4": "Drafts with DFly2 (arch hy_v4_dfly2) beside it or from `--draft-gguf`. `--kv-bits` has no effect, and the KV cache stays fp16.",
    "muse-spark": "The GGUF has no MTP head, so speculative decoding is not available.",
    "k2-horizon": "The GGUF has no MTP head, so speculative decoding is not available.",
    "flint": "The GGUF has no MTP head, so speculative decoding is not available. `--kv-bits` has no effect, and the KV cache stays fp16.",
    "graniteswitch": "The GGUF has no MTP head, so speculative decoding is not available.",
    "lfm3": "No MTP head. The hybrid cache cannot go back in place, so `/retry` and `/undo` read the conversation again. d1 files answer `/v1/systemone` only.",
    "beam": "Speculative decoding is not available: the DFlash2 drafter ships only as safetensors.",
    "inkling2": "The hybrid cache cannot rewind, so after `/retry` or `/undo` chat reads the earlier conversation again with the next message. `--kv-bits` has no effect.",
    "inkling2_loop": "The hybrid cache cannot rewind, so after `/retry` or `/undo` chat reads the earlier conversation again with the next message. `--kv-bits` has no effect.",
    "ricursive": "Speculative decoding needs the DFlash2 drafter GGUF: `gmlx pull ripple-65b` pairs it; otherwise name it with `--draft-gguf`.",
    "qwen4exp": "Qwen3.8-Flash-Next and Qwen4. Drafts from the file's MTP head, else an MTP GGUF beside it, in `MTP`, or `--draft-gguf`. Holds its per-layer table if it fits.",
    "kimi-k3": "The hybrid cache cannot go back in place, so after `/retry` or `/undo`, chat reads the earlier conversation again with the next message.",
    "glm5-next": "The hybrid cache cannot go back in place, so after `/retry` or `/undo`, chat reads the earlier conversation again with the next message.",
    "glm5next": "The earlier name of `glm5-next`, which the first GLM-5.3-Flash uploads carry. Both load the same way.",
    "minimax-m3": "Without indexer tensors or an indexer sidecar file, a GGUF runs dense. Its output is exact to 2048 tokens and degrades beyond that.",
    "nemochonk": "Drafts from the file's MTP head or a companion GGUF. Hybrid cache cannot rewind, so `/retry` and `/undo` re-read earlier turns. `--kv-bits` has no effect.",
}


def _build_table() -> dict[str, ArchEntry]:
    table: dict[str, ArchEntry] = {}
    for arch, model_type in config_synth.GGUF_ARCH_TO_MODEL_TYPE.items():
        family, notes = _FAMILY_NOTES.get(arch, (arch, ""))
        table[arch] = ArchEntry(
            gguf_arch=arch,
            model_type=model_type,
            family=family,
            remap_alias=ARCH_ALIAS.get(arch, ""),
            notes=notes,
            caveat=_CAVEATS.get(arch, ""),
            backend=("mlx-vlm" if arch in _MLX_VLM_BACKED
                     else "gmlx" if arch in _GMLX_BACKED
                     else "mlx-lm"),
        )
    return table


ARCH_TABLE = _build_table()


class UnsupportedArchError(Exception):
    """A GGUF architecture the runtime loader can't build a model for."""


# model_types with a wired native-head MTP target class - the rows
# ``loader._mtp_target_classes`` dispatches on. A GGUF can carry an MTP head
# (``<arch>.nextn_predict_layers > 0``) on an arch outside this set (e.g.
# glm-dsa -> glm_moe_dsa); such a model loads plain but ``speculative: true``
# fails at build. Extend together with the loader dispatch.
MTP_WIRED_MODEL_TYPES = frozenset({
    "qwen3_5", "qwen3_5_moe", "gemma4_text", "deepseek_v4", "deepseek_v41",
    "hy_v3", "muse_glimmer", "qwen4_exp", "glm5_next", "nemotron_h",
    "ricursive", "hy_v4_flash", "inkling2", "sensenova_loop", "hy_v4",
    "nemochonk",
})


# model_types whose MTP drafter ships as a companion GGUF, and the arches that
# companion can carry, best container first. The loader reads a row to find the
# sidecar of a target; discovery reads it backwards to pair a drafter it found.
# Extend it together with the loader dispatch.
MTP_DRAFTER_ARCHES = {
    # `dflash` is llama.cpp's DSpark container, `deepseek4_mtp_support` the
    # legacy nextn one.
    "deepseek_v4": ("deepseek4-dspark", "dflash", "deepseek4_mtp_support"),
    "deepseek_v41": ("dflash", "deepseek4-dspark"),
    "muse_glimmer": ("dflash",),
    # DFlash 2 drafters (z-lab) for Qwen3.5/3.6/3.8 dense targets.
    "qwen3_5": ("dflash",),
    # DSpark drafters on the DFlash backbone (MiniCPM-V 4.7 35B-A3B).
    "qwen3_5_moe": ("dflash",),
    # Google's assistant drafters, and plain DFlash ones (Nemotron-3.5-Bolt-E4B).
    "gemma4_text": ("gemma4_assistant", "gemma4-assistant", "gemma4_mtp", "dflash"),
    # Qwen3.8-Flash-Next MTP head: gmlx's qwen4exp-mtp companion built from
    # the HF mtp.* tensors, or the llama.cpp mtp-*.gguf NextN sidecar, which
    # keeps the target's arch. Inco AI's DFlash 2 drafter comes last, so
    # the head stays the one found beside the model.
    "qwen4_exp": ("qwen4exp-mtp", "qwen4exp", "dflash"),
    # LiLiCorr DFlash drafters (Nemotron-3.5-Bolt) and the llama.cpp mtp-*.gguf
    # NextN sidecar (Nemotron-3.5-Super-VL), which keeps the target's arch.
    "nemotron_h": ("dflash", "nemotron_h_moe"),
    # The llama.cpp mtp-*.gguf NextN sidecar (Unsloth NemoChonk), which keeps
    # the target's arch when the trunk shards omit nextn_predict_layers, and
    # DFlash2 drafters in the dflash container.
    "nemochonk": ("nemochonk", "dflash"),
    # The Ripple DFlash2 drafter, converted by scripts/convert_dflash2.py.
    "ricursive": ("dflash",),
    # The Inkling 2 DSpark drafter.
    "inkling2": ("dflash",),
    # Tencent's DFly2 drafter for full Hy4.
    "hy_v4": ("hy_v4_dfly2",),
    # The DFly2 MoE drafter for Hy4-flash, in llama.cpp's dflash container.
    "hy_v4_flash": ("dflash",),
}


# Drafter arches whose pair with a MoE target is held past the stream
# budget when it fits the free RAM (budget.check_wire_beside_drafter):
# each round verifies a block of rows, and streamed experts are read once
# a row, so streaming loses the drafter's gain. Measured on Hy4 DFly2.
HELD_EXPERT_DRAFTER_ARCHES = ("hy_v4_dfly2",)


# model_types whose drafter ONLY ever ships as a companion GGUF, so the
# loaders (and the cli speculative-auto gates) autodetect one next to the
# target instead of requiring --draft-gguf. Deliberately narrower than
# MTP_DRAFTER_ARCHES: qwen3_5 has a dflash row there but is excluded here
# because its native in-GGUF head must win over a sidecar - a DFlash2
# companion stays explicit --draft-gguf, matching the text path's auto.
MTP_COMPANION_AUTO_MODEL_TYPES = ("deepseek_v4", "deepseek_v41", "qwen4_exp",
                                  "muse_glimmer", "hy_v4")

# Companion-auto model_types whose model file may carry its own MTP head
# (Qwen4). Where the file carries it, the head drafts and no companion is
# searched for; serve pairs a DFlash 2 drafter over it, as over a companion.
IN_FILE_HEAD_MODEL_TYPES = ("qwen4_exp",)

# model_types whose image rows take plain sequential positions and need no
# layout kwargs, so a drafted ``gmlx run`` prefills an image prompt as
# prompt rows. Families with multimodal rope or image attention masks keep
# their image prompts on the plain VLM path there.
IMAGE_ROW_DRAFT_MODEL_TYPES = ("inkling2", "nemochonk", "muse_glimmer")


# Speech companions: GGUF arches that transcribe audio for a text model, and
# the text arches that pair with one, by the repo name of the companion's
# Hugging Face repo (any org). Discovery pairs a companion found in the model's
# own folder or in a sibling repo folder of that name.
ASR_ARCHES = frozenset({"granite-speech5-ctc"})
ASR_COMPANION_REPOS = {
    "graniteswitch": "granite-speech-5.0-470m-turboctc-GGUF",
}

# Speech encoders that feed a text model's own embeddings, as an mmproj
# does: the model hears the audio itself. Nemotron 3.5 Transcribe's
# encoder (NeMo-Speech.cpp writes it as ``pee``) names its decoder by
# ``nemo_speech.checkpoint_id``.
NATIVE_ASR_ENCODER_ARCHES = frozenset({"pee"})


# llama.cpp packs six drafters under the ``dflash`` arch and tells them
# apart by tensor names. The container decides which targets a drafter
# can drive. The loader refuses any other target, and discovery does not
# pair one.
DFLASH_CONTAINER_TARGETS = {
    "dflash2": ("qwen3_5", "qwen3_5_text", "muse_glimmer", "ricursive",
                "qwen4_exp", "inkling2", "nemochonk"),
    "dflash_dspark": ("qwen3_5", "qwen3_5_text", "qwen3_5_moe",
                      "qwen3_5_moe_text"),
    "dflash": ("muse_glimmer", "gemma4_text"),
    "lilicorr": ("nemotron_h",),
    "dspark": ("deepseek_v4", "deepseek_v41"),
    "dflash_dspark_inkling2": ("inkling2",),
    "dfly2": ("hy_v4_flash",),
}


def dflash_container(names) -> str | None:
    """Which drafter a ``dflash`` GGUF holds, from its tensor names, or
    None when they match no known container.

    The Hy4-flash DFly2 carries MLA's ``attn_q_a`` and its hidden
    correction under ``corr.*``, the DeepSeek-V4 DSpark MLA's ``attn_q_a``
    or the hyper-connection head, LiLiCorr its ``lilicorr.*`` lattice head, the
    DFlash-backbone DSpark the markov head on plain ``attn_q`` layers,
    DFlash 2 the candidate selector, plain DFlash ``attn_q`` with per-head
    QK-norms and no hyper-connections. The Inkling 2 DSpark adds a
    recurrent head whose correction runs through the target's head
    (``dspark_hidden_out``), or in llama.cpp's mainline layout through its
    own ``markov_w2`` beside the head's context mix (``markov_ctx_mix``)."""
    names = list(names)
    if (any(n.startswith("corr.") for n in names)
            and any(".attn_q_a" in n for n in names)):
        return "dfly2"
    if any(n.startswith("output_hc_") or ".attn_q_a" in n for n in names):
        return "dspark"
    if any(n.startswith("lilicorr.") for n in names):
        return "lilicorr"
    if any(n.startswith(("dspark_hidden_out", "markov_ctx_mix"))
           for n in names):
        return "dflash_dspark_inkling2"
    if any(n.startswith("markov_w1") for n in names):
        return "dflash_dspark"
    if any(n.startswith("selector_hidden") for n in names):
        return "dflash2"
    if any(".attn_q_norm" in n for n in names):
        return "dflash"
    return None


def container_serves_type(container: str | None,
                          model_type: str | None) -> bool:
    """Whether a ``dflash`` drafter of ``container`` can drive a target of
    ``model_type``. An unknown container has no opinion."""
    allowed = DFLASH_CONTAINER_TARGETS.get(container or "")
    if allowed is None:
        return True
    return model_type in allowed


def container_serves(container: str | None, gguf_arch: str | None) -> bool:
    """Whether a ``dflash`` drafter of ``container`` can drive a
    ``gguf_arch`` target. An unknown container has no opinion."""
    return container_serves_type(
        container, config_synth.GGUF_ARCH_TO_MODEL_TYPE.get(gguf_arch or ""))


def mtp_wired(gguf_arch: str | None) -> bool:
    """True iff a native-head MTP GGUF of this arch has a wired target class."""
    model_type = config_synth.GGUF_ARCH_TO_MODEL_TYPE.get(gguf_arch or "")
    return model_type in MTP_WIRED_MODEL_TYPES


def drafter_arches(model_type: str) -> tuple:
    """The companion-GGUF arches that can draft for ``model_type``, best
    container first. ``()`` if the type has no companion drafter."""
    return MTP_DRAFTER_ARCHES.get(model_type, ())


def drafter_serves_type(drafter_arch: str | None,
                        model_type: str | None) -> bool | None:
    """Whether a ``drafter_arch`` drafter can serve a target of
    ``model_type``. ``None`` when no row lists ``drafter_arch``: the table
    has no opinion."""
    rows = [t for t, arches in MTP_DRAFTER_ARCHES.items()
            if drafter_arch in arches]
    if not rows:
        return None
    return model_type in rows


def drafter_serves(drafter_arch: str | None, gguf_arch: str | None) -> bool | None:
    """Whether a ``drafter_arch`` drafter can serve a ``gguf_arch`` target.
    ``None`` when no row lists ``drafter_arch``: the table has no opinion."""
    return drafter_serves_type(
        drafter_arch, config_synth.GGUF_ARCH_TO_MODEL_TYPE.get(gguf_arch or ""))


def has_synth(gguf_arch: str) -> bool:
    """True iff ``config_synth`` produces a complete config for this arch."""
    return gguf_arch in config_synth.supported_arches()


# model_types whose text model gmlx builds from its own classes: the
# copied mlx-lm path is an alias of the module. Value: the module that
# holds the class.
_OWNED_TEXT_MODULES = {
    "gemma4_text": "gmlx.models.gemma4.text",
}


def _has_model_class(module: str) -> bool:
    """True iff ``module`` resolves to a source file (or a package with a
    source file) that defines ``class Model``. Source-scanned, no import."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError, ModuleNotFoundError):
        return False
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        return False
    if os.path.basename(spec.origin) == "__init__.py":
        pkg_dir = os.path.dirname(spec.origin)
        for fn in sorted(os.listdir(pkg_dir)):
            if fn.endswith(".py"):
                with open(os.path.join(pkg_dir, fn), encoding="utf-8") as f:
                    if "class Model" in f.read():
                        return True
        return False
    with open(spec.origin, encoding="utf-8") as f:
        return "class Model" in f.read()


def mlx_lm_has_model(model_type: str) -> bool:
    """True iff a gmlx text build finds ``class Model`` for ``model_type``:
    in the module of a text model gmlx builds from its own classes
    (``_OWNED_TEXT_MODULES``), in the gmlx module of a type gmlx owns
    (``gmlx.models.owned.OWNED_LM_MODELS``), else in
    ``mlx_lm/models/<model_type>.py``. Source-scanned (no import) so it has
    no side effects and tolerates a model whose import needs args the bare
    check can't supply.
    """
    owned = _OWNED_TEXT_MODULES.get(model_type) or OWNED_LM_MODELS.get(model_type)
    if owned is not None:
        return _has_model_class(owned)
    return _has_model_class(f"gmlx._vendor.mlx_lm.models.{model_type}")


def mlx_vlm_has_model(model_type: str) -> bool:
    """True iff the vendored mlx-vlm's ``get_model_and_args`` finds
    ``class Model`` for ``model_type``: in the gmlx module of a type gmlx owns
    (``gmlx.models.owned.OWNED_VLM_MODELS``), else in the model package
    ``mlx_vlm/models/<model_type>/``, whose submodules are scanned.
    Source-scanned (no import) to stay side-effect-free, like
    :func:`mlx_lm_has_model`.
    """
    owned = OWNED_VLM_MODELS.get(model_type)
    if owned is not None:
        return _has_model_class(owned)
    return _has_model_class(f"gmlx._vendor.mlx_vlm.models.{model_type}")


def gmlx_has_model(gguf_arch: str) -> bool:
    """True iff gmlx's own module for ``gguf_arch`` (``_GMLX_BACKED``) defines
    ``class Model``. Source-scanned (no import), like :func:`mlx_lm_has_model`.
    """
    module = _GMLX_BACKED.get(gguf_arch)
    return module is not None and _has_model_class(module)


def gate(gguf_arch: str, *, hf_source: str | None = None) -> ArchEntry:
    """Resolve a GGUF arch to its ``ArchEntry`` or raise ``UnsupportedArchError``
    with an actionable message. The (a)/(b)/(c) failure modes, plus an explicit
    "implemented but disabled" refusal for archs with no known-good GGUF
    (``config_synth.DISABLED_ARCHES``) - unconditional, since the defect is in
    the weights and an ``hf_source`` config override can't fix it."""
    entry = ARCH_TABLE.get(gguf_arch)
    if entry is None and gguf_arch in ASR_ARCHES:
        raise UnsupportedArchError(
            f"this GGUF ({gguf_arch!r}) is a speech companion, not a chat "
            f"model. Pass it to the text model it pairs with: --asr PATH on "
            f"run, chat or serve, or `asr:` in the model's config entry.")
    if entry is None and gguf_arch in NATIVE_ASR_ENCODER_ARCHES:
        raise UnsupportedArchError(
            f"this GGUF ({gguf_arch!r}) is a speech encoder, not a chat "
            f"model. Load the text model it belongs to, with this file as "
            f"its --mmproj.")
    if entry is None:
        from gmlx.image.preflight import arch_hint

        mapped = ", ".join(sorted(ARCH_TABLE))
        image = arch_hint(gguf_arch)
        raise UnsupportedArchError(
            f"GGUF architecture {gguf_arch!r} is not supported: it has no mapping "
            f"to an mlx-lm model_type. Mapped architectures: {mapped}. "
            f"See docs/arch-coverage.md." + (f" {image}" if image else ""))
    disabled = config_synth.DISABLED_ARCHES.get(gguf_arch)
    if disabled is not None:
        raise UnsupportedArchError(
            f"GGUF architecture {gguf_arch!r} is implemented but disabled: "
            f"{disabled}")
    if entry.backend == "gmlx":
        if not gmlx_has_model(gguf_arch):
            raise UnsupportedArchError(
                f"GGUF architecture {gguf_arch!r} maps to gmlx model_type "
                f"{entry.model_type!r}, but {_GMLX_BACKED.get(gguf_arch)} "
                f"defines no `class Model`. Reinstall gmlx.")
    else:
        if entry.backend == "mlx-vlm":
            has_model, where = (
                mlx_vlm_has_model,
                f"gmlx/_vendor/mlx_vlm/models/{entry.model_type}/")
        else:
            has_model, where = (
                mlx_lm_has_model,
                f"gmlx/_vendor/mlx_lm/models/{entry.model_type}.py")
        if not has_model(entry.model_type):
            # gmlx carries mlx-vlm and mlx-lm, so a missing model there is
            # fixed by a gmlx release.
            raise UnsupportedArchError(
                f"GGUF architecture {gguf_arch!r} maps to {entry.backend} "
                f"model_type {entry.model_type!r}, but there is no {where} "
                f"defining `class Model`. Upgrade gmlx to a release that "
                f"ships it.")
    if hf_source is None and not has_synth(gguf_arch):
        raise UnsupportedArchError(
            f"GGUF architecture {gguf_arch!r} (model_type {entry.model_type!r}) "
            f"has no config synthesizer yet. Pass hf_source=<hf-id-or-dir> to "
            f"supply a config.json, or see docs/arch-coverage.md.")
    return entry
