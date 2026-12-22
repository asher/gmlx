# SPDX-License-Identifier: MIT
"""Model package for IBM Granite Switch (GGUF arch ``graniteswitch``)."""

import gmlx.gen.prefill_decay as _prefill_decay


def _score_profile(model, prompt_cache):
    # Prefill attention is stock SDPA at head dim 128 with a causal or array
    # mask, which MLX runs fused. The router cache holds no attention keys.
    trunk = [c for c in prompt_cache or ()
             if not getattr(c, "kv_policy_exempt", False)]
    return _prefill_decay.fused_attention_profile(model, trunk)


def _transient_declaration(config):
    dim = _prefill_decay._config_value(config, "head_dim")
    if not dim:
        hidden = _prefill_decay._config_value(config, "hidden_size")
        heads = _prefill_decay._config_value(config, "num_attention_heads")
        if hidden and heads:
            dim = int(hidden) // int(heads)
    return _prefill_decay.TransientDeclaration(int(dim)) if dim else None


_prefill_decay.register_score_profile("granite_switch", _score_profile)
_prefill_decay.register_transient_declaration(
    "granite_switch", _transient_declaration)
