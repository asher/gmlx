"""Serve-side KV policy resolve at model load."""

from types import SimpleNamespace

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

from gmlx._vendor.mlx_vlm.models.cache import KVCache  # noqa: E402

import gmlx.serve.kv_policy as skv  # noqa: E402
from gmlx.cache.kv_policy import kv_line  # noqa: E402


def _model(layers=4):
    lm = SimpleNamespace(
        layers=[None] * layers,
        make_cache=lambda: [KVCache() for _ in range(layers)],
        config=SimpleNamespace(num_hidden_layers=layers,
                               num_attention_heads=8,
                               num_key_value_heads=8, head_dim=64),
    )
    lm.language_model = lm
    return lm


def _rg(**over):
    kw = dict(model=_model(), kv_bits=8.0, kv_group_size=64,
              quantized_kv_start=0, kv_quant_scheme="uniform",
              kv_key_bits=None, kv_value_bits=None, kv_key_scheme=None,
              kv_value_scheme=None, draft_model_path=None)
    kw.update(over)
    return SimpleNamespace(**kw)


def test_resolve_stamps_both_modes(monkeypatch):
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    rg = _rg()
    pol = skv.resolve_for_load(rg, "m")
    assert getattr(rg, skv.RG_ATTR) is pol
    assert pol.single.verdict == "full" and pol.batched.verdict == "full"
    assert pol.pricing_vector() == [1.0625] * 3 + [2.0]


def test_auto_kvarn_only_width_under_float32_loads_fp16(kvarn_ops_ok,
                                                        monkeypatch):
    """KV_BITS=5 under float32 activations loaded before kvarn declined
    float32. auto still picks kvarn and the decline keeps the KV fp16,
    where residency failed."""
    monkeypatch.setenv("KV_BITS", "5")
    monkeypatch.setenv("GMLX_ACTIVATION_DTYPE", "float32")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    model = _model()
    model.config.head_dim = 128
    rg = _rg(model=model, kv_bits=5.0)
    pol = skv.resolve_for_load(rg, "m")
    assert rg.kv_quant_scheme == "kvarn" and "no 5-bit" in pol.auto
    for p in (pol.single, pol.batched):
        assert p.verdict == "dropped" and "float32 activations" in p.reason


def test_kvarn_resolve_prices_record_and_regions(kvarn_ops_ok, monkeypatch):
    from gmlx.cache.kv_policy import kvarn_fixed_tokens

    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.setenv("KV_TAIL_TOKENS", "1024")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    model = _model()
    model.config.head_dim = 128
    pol = skv.resolve_for_load(_rg(model=model, kv_bits=6.0,
                                   kv_quant_scheme="kvarn"), "m")
    assert pol.single.verdict == "full"
    assert pol.pricing_vector() == [0.796875] * 3 + [2.0]
    rows = kvarn_fixed_tokens(1024)
    assert pol.region_vector() == [((rows, 2.0),)] * 3 + [()]
    assert pol.step_vector() == [4096] * 3 + [0]
    j = pol.to_json()
    assert j["scheme"] == "kvarn" and j["value_bits"] == 6
    assert j["tail_tokens"] == 1024


def test_kvarn_notes_only_an_explicit_start_offset(kvarn_ops_ok, monkeypatch):
    from gmlx.cache.kv_policy import kv_line

    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.delenv("QUANTIZED_KV_START", raising=False)
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    model = _model()
    model.config.head_dim = 128
    # upstream's default rides on rg whether or not anyone asked
    rg = _rg(model=model, kv_bits=None, kv_quant_scheme="kvarn",
             quantized_kv_start=5000)
    pol = skv.resolve_for_load(rg, "m")
    assert pol.single.verdict == "full" and pol.single.start_honored
    assert "not honored" not in kv_line("m", pol.single)
    monkeypatch.setenv("QUANTIZED_KV_START", "512")
    pol = skv.resolve_for_load(_rg(model=model, kv_bits=None,
                                   kv_quant_scheme="kvarn",
                                   quantized_kv_start=512), "m")
    assert not pol.single.start_honored
    assert "quantized_kv_start=512 not honored" in kv_line("m", pol.single)


def test_malformed_tail_fails_the_boot(kvarn_ops_ok, monkeypatch):

    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.setenv("KV_TAIL_TOKENS", "lots")
    model = _model()
    model.config.head_dim = 128
    rg = _rg(model=model, kv_bits=None, kv_quant_scheme="kvarn")
    with pytest.raises(skv.KvPolicyError, match="KV_TAIL_TOKENS='lots'"):
        skv.resolve_for_load(rg, "m")


def test_affine_start_reads_the_load_window(monkeypatch):
    # upstream froze rg.quantized_kv_start from the process env at server
    # start; the per-model window must reach the generator.
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.setenv("QUANTIZED_KV_START", "512")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    rg = _rg(quantized_kv_start=5000)
    pol = skv.resolve_for_load(rg, "m")
    assert rg.quantized_kv_start == 512
    assert pol.single.quantized_kv_start == 512
    monkeypatch.setenv("QUANTIZED_KV_START", "soon")
    with pytest.raises(skv.KvPolicyError, match="QUANTIZED_KV_START"):
        skv.resolve_for_load(_rg(), "m")


def test_affine_start_defaults_to_zero_not_upstream(monkeypatch):
    # upstream's 5000 rides on rg; unset means 0, as on run and chat.
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.delenv("QUANTIZED_KV_START", raising=False)
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    rg = _rg(quantized_kv_start=5000)
    pol = skv.resolve_for_load(rg, "m")
    assert rg.quantized_kv_start == 0
    assert pol.single.quantized_kv_start == 0


def test_kvarn_split_widths_follow_the_key_value_config(kvarn_ops_ok, monkeypatch):

    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.setenv("GMLX_KVARN_BITS", "k4v4")
    model = _model()
    model.config.head_dim = 128
    rg = _rg(model=model, kv_bits=None, kv_quant_scheme="kvarn",
             kv_key_bits=8.0, kv_value_bits=5.0)
    pol = skv.resolve_for_load(rg, "m")
    assert (pol.single.bits, pol.single.value_bits) == (8, 5)
    assert "kvarn k8 v5" in skv.kv_line("m", pol.single)


def test_kvarn_admission_charges_the_fp16_buffers(kvarn_ops_ok, monkeypatch):
    """The record bpe alone underprices a kvarn layer: the fp16 sink,
    horizon and tail are resident from the first token."""
    import gmlx.serve.mem_preflight as mp
    from gmlx.cache.kv_policy import kvarn_fixed_tokens

    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.setenv("KV_TAIL_TOKENS", "1024")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    model = _model()
    model.config.head_dim = 128
    rg = _rg(model=model, kv_bits=6.0, kv_quant_scheme="kvarn")
    skv.resolve_for_load(rg, "m")
    costs = mp._policy_costs(rg, model)
    elems = 2 * 8 * 128
    rows = kvarn_fixed_tokens(1024)
    assert costs[:4] == [(4096, elems * 0.796875)] * 3 + [(None, elems * 2.0)]
    assert all(isinstance(w, mp.StepTokens) for w, _ in costs[:3])
    assert costs[4:] == [(rows, elems * 2.0)] * 3
    assert all(isinstance(w, mp.FixedRows) for w, _ in costs[4:])
    # One token allocates a full code slab per layer plus the fp16 rows.
    assert mp.prompt_kv_bytes(costs, 1) == (
        3 * elems * 0.796875 * 4096 + elems * 2.0 + 3 * elems * 2.0 * rows)
    assert mp.prompt_kv_bytes(costs, 8192) > mp.prompt_kv_bytes(costs[:4], 8192)


def test_mtp_batched_dropped(monkeypatch):
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.setenv("MLX_VLM_GGUF_SPECULATIVE", "1")
    pol = skv.resolve_for_load(_rg(), "m")
    assert pol.single.verdict == "full"
    assert pol.batched.verdict == "dropped"
    assert pol.pricing_vector() == [2.0] * 4


def test_error_verdict_raises(monkeypatch):
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    monkeypatch.setenv("KV_QUANT_SCHEME", "turboquant")
    with pytest.raises(skv.KvPolicyError, match="turboquant"):
        skv.resolve_for_load(_rg(), "m")
    monkeypatch.setenv("KV_QUANT_SCHEME", "uniform")
    with pytest.raises(skv.KvPolicyError, match="split"):
        skv.resolve_for_load(_rg(kv_key_bits=8.0), "m")


def test_a_generator_built_without_kv_bits_surfaces_the_drop(monkeypatch):
    # The window asks for KV_BITS but the generator runs fp16 caches. The
    # policy reports the drop, and a qat-marked id is not the cause.
    monkeypatch.setenv("KV_BITS", "8")
    pol = skv.resolve_for_load(_rg(kv_bits=None), "m")
    assert pol.single.verdict == "dropped"
    assert "without kv_bits" in pol.single.reason
    assert "qat" not in pol.single.reason


def test_kv_off_returns_none(monkeypatch):
    monkeypatch.delenv("KV_BITS", raising=False)
    rg = _rg(kv_bits=None)
    assert skv.resolve_for_load(rg, "m") is None
    # /v1/models reports no policy, but the model carries an explicit
    # off stamp so request-time readers never inherit another model's
    # boot env.
    assert not hasattr(rg, skv.RG_ATTR)
    stamped = getattr(rg.model, skv.RG_ATTR)
    assert stamped.single.verdict == "off" and stamped.single.bits is None
    assert "-> off" in kv_line("m", stamped.single)


def test_to_json_shapes(monkeypatch):
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.setenv("KV_QUANT_SCHEME", "uniform")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    j = skv.resolve_for_load(_rg(), "m").to_json()
    assert j == {"scheme": "uniform", "bits": 8, "group_size": 64,
                 "layers_quantized": 3,
                 "layers_fp16": 1, "verdict": "full",
                 "verdict_batched": "full"}
    monkeypatch.setenv("MLX_VLM_GGUF_SPECULATIVE", "1")
    j = skv.resolve_for_load(_rg(), "m").to_json()
    assert j["verdict"] == "full"
    assert j["verdict_batched"] == "dropped"
    assert "batched_reason" in j


def test_load_window_scheme_wins_over_the_frozen_generator(kvarn_ops_ok, monkeypatch):
    """Upstream freezes the scheme from the process env at server start,
    so a per-model load: key reaches only the env window. Reading it here
    is what makes kv_quant_scheme work per model -- and rg must be
    corrected, since upstream's batch build gates on the attribute."""

    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    model = _model()
    model.config.head_dim = 128
    rg = _rg(model=model, kv_bits=6.0, kv_quant_scheme="uniform")
    pol = skv.resolve_for_load(rg, "m")
    assert pol.single.scheme == "kvarn"
    assert rg.kv_quant_scheme == "kvarn"
    assert pol.to_json()["scheme"] == "kvarn"


def test_kvarn_engages_without_kv_bits(kvarn_ops_ok, monkeypatch):
    # The scheme alone requests kvarn at its default width; upstream's
    # kv_bits parse does not gate it.

    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.delenv("KV_BITS", raising=False)
    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    model = _model()
    model.config.head_dim = 128
    rg = _rg(model=model, kv_bits=None, kv_quant_scheme="kvarn")
    pol = skv.resolve_for_load(rg, "m-qat")
    assert pol is not None and getattr(rg, skv.RG_ATTR) is pol
    assert pol.single.scheme == "kvarn" and pol.single.bits == 6
    assert pol.single.verdict in ("full", "partial")
    # affine keeps the off-when-unset contract
    monkeypatch.delenv("KV_QUANT_SCHEME")
    assert skv.resolve_for_load(_rg(kv_bits=None), "m") is None


def test_unset_scheme_picks_affine_on_full_attention(monkeypatch):
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    rg = _rg(kv_quant_scheme="kvarn")
    pol = skv.resolve_for_load(rg, "m")
    assert pol.single.scheme == "uniform"
    assert rg.kv_quant_scheme == "uniform"
    assert pol.to_json()["auto"] == ("full attention, where affine "
                                     "decodes faster")


def _hybrid(head_dim=128):
    """Three growing attention layers and one recurrent layer."""
    from gmlx.cache.kv_cache import ArraysCache

    model = _model()
    model.config.head_dim = head_dim
    model.make_cache = lambda: [KVCache() for _ in range(3)] + [ArraysCache(2)]
    return model


@pytest.mark.parametrize("env", [None, "auto"])
def test_auto_picks_kvarn_on_a_recurrent_hybrid(kvarn_ops_ok, monkeypatch, env):
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.delenv("GMLX_KVARN_BITS", raising=False)
    monkeypatch.delenv("KV_TAIL_TOKENS", raising=False)
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    if env is None:
        monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    else:
        monkeypatch.setenv("KV_QUANT_SCHEME", env)
    monkeypatch.setenv("KV_BITS", "6")
    rg = _rg(model=_hybrid(), kv_bits=6.0)
    pol = skv.resolve_for_load(rg, "m")
    assert pol.single.scheme == "kvarn" and rg.kv_quant_scheme == "kvarn"
    assert pol.single.verdict in ("full", "partial")
    assert "recurrent" in pol.to_json()["auto"]


def test_auto_keeps_affine_where_kvarn_cannot_quantize(kvarn_ops_ok, monkeypatch):
    # head_dim 64 (gpt-oss) has no kvarn kernel: the asked width stays
    # affine rather than dropping to fp16.
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.delenv("GMLX_KVARN_BITS", raising=False)
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    monkeypatch.setenv("KV_BITS", "8")
    pol = skv.resolve_for_load(_rg(model=_hybrid(head_dim=64)), "m")
    assert pol.single.scheme == "uniform"
    assert pol.single.verdict in ("full", "partial")
    assert "head_dim 64" in pol.to_json()["auto"]


def test_auto_respects_an_affine_only_flag(kvarn_ops_ok, monkeypatch):
    monkeypatch.delenv("GMLX_KVARN", raising=False)
    monkeypatch.delenv("GMLX_KVARN_BITS", raising=False)
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.setenv("QUANTIZED_KV_START", "512")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    pol = skv.resolve_for_load(_rg(model=_hybrid()), "m")
    assert pol.single.scheme == "uniform"
    assert pol.to_json()["auto"] == "--quantized-kv-start is set"


def test_auto_fails_the_load_on_a_width_only_kvarn_has(kvarn_ops_ok,
                                                      monkeypatch):
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.setenv("KV_BITS", "5")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    with pytest.raises(skv.KvPolicyError,
                       match="m: --kv-bits 5 needs kvarn.*head_dim 64"):
        skv.resolve_for_load(_rg(model=_hybrid(head_dim=64), kv_bits=5.0),
                             "m")


def test_auto_stays_off_and_respects_a_generator_without_kv_bits(
        monkeypatch):
    monkeypatch.delenv("KV_QUANT_SCHEME", raising=False)
    monkeypatch.delenv("KV_BITS", raising=False)
    assert skv.resolve_for_load(_rg(model=_hybrid(), kv_bits=None), "m") is None
    monkeypatch.setenv("KV_BITS", "8")
    pol = skv.resolve_for_load(_rg(model=_hybrid(), kv_bits=None), "m-qat")
    assert pol.single.verdict == "dropped" and pol.single.scheme == "uniform"


def test_config_head_dim_prefers_the_cache_dims():
    """An explicit head_dim wins; an MLA config yields the dim a group
    must divide for both keys (nope + rope) and values; a plain config
    falls back to hidden // heads."""
    def cfg(**kw):
        return SimpleNamespace(config=SimpleNamespace(**kw))

    assert skv._config_head_dim(cfg(head_dim=64, hidden_size=7168,
                                    num_attention_heads=64)) == 64
    # Kimi-K2.7 / DeepSeek-V3: hidden // heads is 112, the cache is not.
    assert skv._config_head_dim(cfg(hidden_size=7168, num_attention_heads=64,
                                    qk_nope_head_dim=128, qk_rope_head_dim=64,
                                    v_head_dim=128)) == 64
    assert skv._config_head_dim(cfg(hidden_size=4096,
                                    num_attention_heads=32)) == 128
    assert skv._config_head_dim(cfg()) is None


def test_mla_attention_declines_to_fp16(monkeypatch):
    """mlx-lm MLA attention (DeepSeek-V3, Kimi-K2) reads the latent cache
    by matmul, so a kv_bits profile drops to fp16 with the reason, not a
    head_dim refusal."""
    monkeypatch.setenv("KV_BITS", "8")
    rg = _rg()
    rg.model.config = SimpleNamespace(
        model_type="deepseek_v3", num_hidden_layers=4, hidden_size=7168,
        num_attention_heads=64, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128)
    rg.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(
        kv_a_proj_with_mqa=object())) for _ in range(4)]
    pol = skv.resolve_for_load(rg, "kimi")
    assert pol.single.verdict == "dropped" and pol.batched.verdict == "dropped"
    assert "deepseek_v3 attention reads the latent cache" in pol.single.reason
    # Upstream builds batch caches from rg.kv_bits, so the drop clears it.
    assert rg.kv_bits is None


def test_attention_sinks_decline_to_fp16(monkeypatch):
    """gpt-oss attention adds per-head sinks, which the quantized SDPA
    raises on: kv_bits drops to fp16 with the reason, instead of every
    request failing at its first quantized step."""
    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.setenv("KV_QUANT_SCHEME", "uniform")
    rg = _rg()
    rg.model.model_type = "gpt_oss"
    rg.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(sinks=object()))
                       for _ in range(4)]
    pol = skv.resolve_for_load(rg, "gpt-oss")
    assert pol.single.verdict == "dropped" and pol.batched.verdict == "dropped"
    assert "gpt_oss attention has sinks" in pol.single.reason
    assert rg.kv_bits is None


def test_gemma2_declines_kvarn_at_the_load(kvarn_ops_ok, monkeypatch):
    """Gemma 2 caps its attention scores by hand, which the kvarn route
    cannot read: an explicit kvarn scheme drops to fp16 at the load with
    the reason, where its first step raised."""
    from gmlx._vendor.mlx_lm.models import gemma2
    from gmlx.models.vlm_text_only import Model as TextModel

    monkeypatch.setenv("KV_QUANT_SCHEME", "kvarn")
    monkeypatch.setenv("KV_BITS", "6")
    monkeypatch.delenv("MLX_VLM_GGUF_SPECULATIVE", raising=False)
    cfg = dict(model_type="gemma2", hidden_size=64, num_hidden_layers=2,
               intermediate_size=128, num_attention_heads=4, head_dim=128,
               rms_norm_eps=1e-6, vocab_size=97, num_key_value_heads=2)
    model = TextModel(gemma2.Model(gemma2.ModelArgs(**cfg)), cfg)
    pol = skv.resolve_for_load(_rg(model=model, kv_bits=6.0,
                                   kv_quant_scheme="kvarn"), "gemma2")
    assert pol.single.verdict == "dropped" and pol.batched.verdict == "dropped"
    assert "not kvarn-capable" in kv_line("gemma2", pol.single)
    assert "softcap" in pol.single.reason


def test_mla_decline_checks_every_layer(monkeypatch):
    """Kimi-K3 opens on linear-attention layers, so the MLA layers behind
    them decline too, instead of quantizing a cache the attention reads
    by matmul."""
    monkeypatch.setenv("KV_BITS", "8")
    rg = _rg()
    rg.model.model_type = "kimi_k3"
    rg.model.layers = [
        SimpleNamespace(self_attn=SimpleNamespace()),
        SimpleNamespace(self_attn=SimpleNamespace(kv_a_proj_with_mqa=object())),
        SimpleNamespace(self_attn=SimpleNamespace()),
        SimpleNamespace(self_attn=SimpleNamespace(kv_a_proj_with_mqa=object())),
    ]
    pol = skv.resolve_for_load(rg, "k3")
    assert pol.single.verdict == "dropped" and pol.batched.verdict == "dropped"
    assert "kimi_k3 attention reads the latent cache" in pol.single.reason


def test_mla_decline_sees_a_layer_list_of_attentions(monkeypatch):
    """LongCat-Flash holds two MLA attentions per layer in a list. The
    decline walk missed them, so --kv-bits packed their caches and every
    forward raised; KV now stays fp16 with the reason."""
    import mlx.core as mx

    from gmlx._vendor.mlx_lm.models import longcat_flash as lc
    from gmlx._vendor.mlx_vlm.generate import ar

    monkeypatch.setenv("KV_BITS", "8")
    monkeypatch.setenv("KV_QUANT_SCHEME", "uniform")
    mx.random.seed(0)
    model = lc.Model(lc.ModelArgs(
        model_type="longcat_flash", attention_method="MLA",
        zero_expert_type="identity", hidden_size=64, ffn_hidden_size=64,
        moe_topk=2, expert_ffn_hidden_size=32, n_routed_experts=4,
        zero_expert_num=1, num_layers=3, vocab_size=64,
        max_position_embeddings=512, num_attention_heads=2, kv_lora_rank=64,
        q_lora_rank=32, qk_rope_head_dim=64, qk_nope_head_dim=64,
        v_head_dim=64, routed_scaling_factor=1.0, rms_norm_eps=1e-6,
        rope_theta=10000.0, mla_scale_q_lora=True, mla_scale_kv_lora=True,
        attention_bias=False))
    rg = _rg(model=model)
    pol = skv.resolve_for_load(rg, "longcat")
    assert pol.single.verdict == "dropped" and pol.batched.verdict == "dropped"
    assert "longcat_flash attention reads the latent cache" in pol.single.reason
    assert rg.kv_bits is None
    cache = ar._make_cache(model, [0], kv_bits=rg.kv_bits, kv_group_size=64)
    y = model(mx.array([[1, 2, 3, 4]]), cache=cache)
    mx.eval(y)
    assert y.shape == (1, 4, 64)


def test_mla_that_reads_quantized_kv_quantizes(monkeypatch):
    """An MLA attention that dequantizes its fetch (GLM-5.3) keeps its
    affine KV."""
    monkeypatch.setenv("KV_BITS", "8")
    rg = _rg()
    rg.model.layers = [SimpleNamespace(self_attn=SimpleNamespace(
        kv_a_proj_with_mqa=object(), reads_quantized_kv=True))
        for _ in range(4)]
    pol = skv.resolve_for_load(rg, "glm")
    assert pol.single.verdict in ("full", "partial")
