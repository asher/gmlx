# SPDX-License-Identifier: MIT
"""Vendored model package for HY4-preview (GGUF arch ``hyv4``)."""

import gmlx.gen.prefill_decay as _prefill_decay

# On kq's kernels a prefill chunk holds the indexer's one 16-bit score per
# query and key, its heads reduced in the kernel, beside the chunk's bool
# mask, priced as fp32. Attention holds no scores.
SCORE_PROFILE = _prefill_decay.ScoreTransientProfile(
    heads=1, bytes_per_elem=4)


def _kernel_route(cfg) -> bool:
    """Whether prefill runs the indexer and attention of ``cfg`` on kq's
    kernels on this device. HyV4KVCache refuses batching and kv-bits, so
    no other cache disarms them."""
    from .idx_kernels import chunk_route
    from .model import sparse_kq_ready

    def value(name):
        return _prefill_decay._config_value(cfg, name)

    return (chunk_route(value("index_n_heads"), value("index_head_dim"),
                        value("index_topk"))
            and sparse_kq_ready(value("kv_lora_rank"),
                                value("qk_rope_head_dim")))


def _score_profile(model, prompt_cache):
    cfg = getattr(model, "config", None) or getattr(model, "args", model)
    return SCORE_PROFILE if _kernel_route(cfg) else None


def _declaration(config):
    if not _kernel_route(config):
        return None
    return _prefill_decay.TransientDeclaration(profile=SCORE_PROFILE)


for _mt in ("hy_v4", "hy_v4_vl"):
    _prefill_decay.register_score_profile(_mt, _score_profile)
    _prefill_decay.register_transient_declaration(_mt, _declaration)
