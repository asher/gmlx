"""Memory preflight: geometry estimator and the decision table."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

import gmlx.serve.mem_preflight as mp  # noqa: E402
from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError  # noqa: E402


def _model(**cfg):
    return SimpleNamespace(config=SimpleNamespace(**cfg))


DENSE = _model(num_hidden_layers=4, num_attention_heads=8,
               num_key_value_heads=8, head_dim=64)
GQA = _model(num_hidden_layers=4, num_attention_heads=8,
             num_key_value_heads=2, head_dim=64)
MLA = _model(num_hidden_layers=4, kv_lora_rank=512, qk_rope_head_dim=64)
SWA = _model(num_hidden_layers=6, num_attention_heads=8,
             num_key_value_heads=2, head_dim=64, sliding_window=128,
             sliding_window_pattern=3)
TYPED = _model(num_hidden_layers=2, num_attention_heads=8,
               num_key_value_heads=2, head_dim=64, sliding_window=128,
               layer_types=["sliding_attention", "full_attention"])


def test_dense_cost():
    costs = mp.kv_layer_costs(DENSE)
    # 2 (K+V) x 8 heads x 64 dim x 2 bytes = 2048 B/token/layer
    assert costs == [(None, 2048.0)] * 4
    assert mp.prompt_kv_bytes(costs, 1000) == 4 * 2048.0 * 1000


def test_gqa_cost_scales_with_kv_heads():
    assert mp.kv_layer_costs(GQA) == [(None, 512.0)] * 4


def test_head_dim_derived_from_hidden_size():
    m = _model(num_hidden_layers=1, num_attention_heads=8,
               hidden_size=512)
    assert mp.kv_layer_costs(m) == [(None, 2 * 8 * 64 * 2.0)]


def test_mla_prices_the_latent():
    costs = mp.kv_layer_costs(MLA)
    assert costs == [(None, (512 + 64) * 2.0)] * 4


def test_sliding_pattern_caps_layers():
    costs = mp.kv_layer_costs(SWA)
    # pattern 3: layers 3 and 6 are global, the rest cap at the window
    assert [w for w, _ in costs] == [128, 128, None, 128, 128, None]
    per = 512.0
    assert mp.prompt_kv_bytes(costs, 1000) == per * (4 * 128 + 2 * 1000)


def test_layer_types_win_over_pattern():
    assert [w for w, _ in mp.kv_layer_costs(TYPED)] == [128, None]


def test_kv_bits_lower_the_cost():
    assert mp.kv_layer_costs(DENSE, bytes_per_elem=1.0)[0][1] == 1024.0


def test_regions_price_fixed_fp16_buffers():
    """kvarn allocates its fp16 sink, horizon and tail buffers at the
    first token, so they are charged in full at any context length."""
    costs = mp.kv_layer_costs(DENSE, per_layer_bpe=[1.0] * 4,
                              per_layer_regions=[((1664, 2.0),)] * 4)
    assert costs[:4] == [(None, 1024.0)] * 4
    assert costs[4:] == [(1664, 2048.0)] * 4
    assert all(isinstance(w, mp.FixedRows) for w, _ in costs[4:])
    fixed = 4 * 2048.0 * 1664
    assert mp.prompt_kv_bytes(costs, 100_000) == 4 * 1024.0 * 100_000 + fixed
    assert mp.prompt_kv_bytes(costs, 10) == 4 * 1024.0 * 10 + fixed
    assert mp.prompt_kv_bytes(costs, 0) == 0
    assert mp.per_token_bytes(costs) == 4 * 1024.0


def test_regions_ignore_the_layer_window():
    # A windowed layer's fixed buffers are still allocated in full.
    costs = mp.kv_layer_costs(TYPED, per_layer_regions=[((1664, 2.0),)] * 2)
    assert [w for w, _ in costs] == [128, None, 1664, 1664]


def test_steps_charge_the_slab_ceiling():
    """kvarn record codes are allocated in 4096-token slabs: one token
    pays for a slab, token 4097 for two. Windowed layers keep their cap."""
    costs = mp.kv_layer_costs(TYPED, per_layer_bpe=[1.0, 1.0],
                              per_layer_steps=[4096, 4096])
    assert [w for w, _ in costs] == [128, 4096]
    assert isinstance(costs[1][0], mp.StepTokens)
    assert not isinstance(costs[0][0], mp.StepTokens)
    assert mp.prompt_kv_bytes(costs[1:], 1) == 256.0 * 4096
    assert mp.prompt_kv_bytes(costs[1:], 4096) == 256.0 * 4096
    assert mp.prompt_kv_bytes(costs[1:], 4097) == 256.0 * 8192
    assert mp.per_token_bytes(costs) == 512.0
    assert (mp.kv_layer_costs(DENSE, per_layer_steps=[4096])
            == mp.kv_layer_costs(DENSE))


def test_region_length_mismatch_is_ignored():
    assert (mp.kv_layer_costs(DENSE, per_layer_regions=[((16, 2.0),)])
            == mp.kv_layer_costs(DENSE))


def test_unprobeable_geometry_is_none():
    assert mp.kv_layer_costs(SimpleNamespace(config=None)) is None
    assert mp.kv_layer_costs(_model(num_hidden_layers=4)) is None


def _rg(model, kv_bits=None, tokens=None):
    rg = SimpleNamespace(model=model, kv_bits=kv_bits)
    calls = []

    def _pre(prompt, *a, **k):
        calls.append(prompt)
        return {"input_ids": [0] * (tokens or len(prompt))}
    rg._preprocess_request = _pre
    rg._pre_calls = calls
    return rg


@pytest.fixture
def tight(monkeypatch):
    """A box where 100k tokens of DENSE KV (0.8 GB) does not fit."""
    monkeypatch.setattr(mp, "available_drained_bytes", lambda: 0.5e9)
    monkeypatch.setattr(
        "gmlx.gen.prefill_decay.score_transient_bytes",
        lambda model, pc, depth: 0.0)


def test_prompt_impossible_rejects(tight):
    rg = _rg(DENSE, tokens=100_000)
    with pytest.raises(PromptTooLongError) as e:
        mp.preflight_prompt_memory(rg, "x" * 200_000)
    # pi-ai's overflow pattern, so agent clients compact and retry
    assert re.search(r"prompt is too long", str(e.value), re.I)
    assert "prompt_tokens=100000" in str(e.value)


def test_big_but_possible_admits(tight):
    rg = _rg(DENSE, tokens=50_000)  # 0.4 GB < 0.5 GB
    mp.preflight_prompt_memory(rg, "x" * 200_000)
    assert rg._pre_calls  # char bound failed, token count decided


def test_small_prompt_never_tokenizes(tight):
    rg = _rg(DENSE)
    mp.preflight_prompt_memory(rg, "short prompt")
    assert not rg._pre_calls


def test_pinned_max_impossible_rejects(tight, monkeypatch):
    monkeypatch.setattr(
        "gmlx._vendor.mlx_vlm.server.generation.get_server_max_tokens", lambda: 512)
    rg = _rg(DENSE, tokens=30_000)  # 0.24 GB prompt
    args = SimpleNamespace(max_tokens=40_000)  # +0.32 GB pinned
    with pytest.raises(PromptTooLongError) as e:
        mp.preflight_prompt_memory(rg, "x" * 60_000, args=args)
    assert "max_tokens" in str(e.value)


def test_default_max_never_generation_rejects(tight, monkeypatch):
    monkeypatch.setattr(
        "gmlx._vendor.mlx_vlm.server.generation.get_server_max_tokens", lambda: 40_000)
    rg = _rg(DENSE, tokens=30_000)
    args = SimpleNamespace(max_tokens=40_000)  # equals server default
    mp.preflight_prompt_memory(rg, "x" * 60_000, args=args)


def test_kill_switch(tight, monkeypatch):
    monkeypatch.setenv("GMLX_PREFLIGHT_MEM", "0")
    rg = _rg(DENSE, tokens=100_000)
    mp.preflight_prompt_memory(rg, "x" * 200_000)


def test_media_requests_skip(tight):
    rg = _rg(DENSE, tokens=100_000)
    mp.preflight_prompt_memory(rg, "x" * 200_000, images=["img"])


def test_a_drafter_capture_counts_toward_the_prompt(tight):
    # 30k tokens of KV is 0.24 GB; a drafter holding 0.3 GB of the prompt
    # tips it past the 0.5 GB room.
    rg = _rg(DENSE, tokens=30_000)
    mp.preflight_prompt_memory(rg, "x" * 60_000)
    model = SimpleNamespace(config=DENSE.config,
                            drafter_held_bytes=lambda n: 10_000 * n)
    rg = _rg(model, tokens=30_000)
    with pytest.raises(PromptTooLongError):
        mp.preflight_prompt_memory(rg, "x" * 60_000)


def _hearing(tokens_per_clip=10_000, encoder_bytes=0):
    """DENSE with a model hook that prices its audio."""
    calls = []

    def audio_preflight(clips):
        calls.append(clips)
        return tokens_per_clip * len(clips), encoder_bytes
    model = SimpleNamespace(config=DENSE.config, audio_preflight=audio_preflight)
    rg = _rg(model)
    rg.tokenizer = SimpleNamespace(encode=lambda text: [0] * len(text))
    return rg, calls


def test_audio_counts_on_a_model_that_prices_it(tight):
    import numpy as np

    rg, calls = _hearing(tokens_per_clip=30_000)       # 0.24 GB
    mp.preflight_prompt_memory(rg, "x" * 100, audio=[np.zeros(4)])
    assert calls and not rg._pre_calls
    with pytest.raises(PromptTooLongError) as e:
        mp.preflight_prompt_memory(rg, "x" * 100, audio=[np.zeros(4)] * 3)
    assert "prompt_tokens=90100" in str(e.value) and "audio" in str(e.value)


def test_audio_encoder_and_held_bytes_shrink_the_room(tight):
    import numpy as np

    rg, _ = _hearing(tokens_per_clip=30_000, encoder_bytes=int(0.3e9))
    with pytest.raises(PromptTooLongError):
        mp.preflight_prompt_memory(rg, "x", audio=[np.zeros(4)])
    rg, _ = _hearing(tokens_per_clip=30_000)
    with pytest.raises(PromptTooLongError):
        mp.preflight_prompt_memory(rg, "x", audio=[np.zeros(4)],
                                   held_bytes=int(0.3e9))


def test_audio_skips_without_the_hook_or_before_decoding(tight):
    import io

    import numpy as np

    rg = _rg(DENSE, tokens=100_000)
    mp.preflight_prompt_memory(rg, "x" * 200_000, audio=[np.zeros(4)])
    rg, calls = _hearing(tokens_per_clip=100_000)
    mp.preflight_prompt_memory(rg, "x", audio=[io.BytesIO(b"wav")])
    assert not calls


def test_no_model_skips(tight):
    rg = _rg(None)
    mp.preflight_prompt_memory(rg, "x" * 200_000)


def test_probe_failure_admits(tight, monkeypatch):
    rg = _rg(DENSE)

    def _boom(prompt, *a, **k):
        raise RuntimeError("tokenizer broke")

    rg._preprocess_request = _boom
    mp.preflight_prompt_memory(rg, "x" * 200_000)


def _stamp_policy(rg, layers=4, mtp=False):
    from gmlx._vendor.mlx_vlm.models.cache import KVCache

    from gmlx.cache.kv_policy import resolve_kv_quant_policy
    from gmlx.serve.kv_policy import RG_ATTR, ServeKvPolicy

    kw = dict(kv_bits=8, kv_group_size=64, mtp=mtp)
    setattr(rg, RG_ATTR, ServeKvPolicy(
        resolve_kv_quant_policy(
            [KVCache() for _ in range(layers)], mode="single", **kw),
        resolve_kv_quant_policy(
            [KVCache() for _ in range(layers)], mode="batched", **kw)))
    return rg


def test_kv_policy_shrinks_the_estimate(tight):
    # 75k dense tokens: fp16 pricing rejects, the resolved 8-bit
    # policy admits.
    rg = _rg(DENSE, kv_bits=8.0, tokens=75_000)
    with pytest.raises(PromptTooLongError):
        mp.preflight_prompt_memory(rg, "x" * 200_000)
    mp.preflight_prompt_memory(_stamp_policy(rg), "x" * 200_000)


def test_kv_bits_without_policy_prices_fp16():
    # rg.kv_bits is a float upstream. Without a resolved policy the
    # pricing must not guess a packed rate.
    costs = mp._policy_costs(_rg(DENSE, kv_bits=8.0), DENSE)
    assert costs == [(None, 2048.0)] * 4


def test_policy_costs_price_per_layer():
    rg = _stamp_policy(_rg(DENSE, kv_bits=8.0))
    costs = mp._policy_costs(rg, DENSE)
    packed = 2 * 8 * 64 * 1.0625
    assert costs == [(None, packed)] * 3 + [(None, 2048.0)]


def test_mtp_policy_batched_prices_fp16():
    # Engagement is batch-dependent: MTP quantizes at B=1 and swaps to
    # fp16 when batched, so admission prices the batched mode.
    rg = _stamp_policy(_rg(DENSE, kv_bits=8.0), mtp=True)
    assert mp._policy_costs(rg, DENSE) == [(None, 2048.0)] * 4


def test_mtp_kvarn_policy_charges_the_b1_residue():
    # Without per-row ends (the resolver's default) batching drops kvarn
    # under MTP, so growth prices fp16; the B=1 stack still holds each
    # converted layer's fp16 rows and one code slab from the first token.
    from gmlx._vendor.mlx_vlm.models.cache import KVCache

    from gmlx.cache.kv_policy import (kvarn_bytes_per_element,
                                      kvarn_fixed_tokens,
                                      resolve_kv_quant_policy)
    from gmlx.serve.kv_policy import RG_ATTR, ServeKvPolicy

    model = _model(num_hidden_layers=4, num_attention_heads=8,
                   num_key_value_heads=8, head_dim=128)
    rg = _rg(model, kv_bits=6.0)
    kw = dict(scheme="kvarn", kv_bits=6, mtp=True, head_dim=128)
    pol = ServeKvPolicy(
        resolve_kv_quant_policy([KVCache() for _ in range(4)],
                                mode="single", **kw),
        resolve_kv_quant_policy([KVCache() for _ in range(4)],
                                mode="batched", **kw))
    assert pol.single.verdict == "full" and pol.batched.verdict == "dropped"
    setattr(rg, RG_ATTR, pol)
    costs = mp._policy_costs(rg, model)
    elems = 2 * 8 * 128
    assert costs[:4] == [(None, elems * 2.0)] * 4
    rows = (kvarn_fixed_tokens(1024), elems * 2.0)
    slab = (4096, elems * kvarn_bytes_per_element(6))
    assert costs[4:] == [rows, slab] * 3
    assert all(isinstance(w, mp.FixedRows) for w, _ in costs[4:])


def test_mtp_kvarn_policy_with_row_ends_prices_records():
    """With per-row ends the batched MTP arm engages, so the MTP policy
    prices exactly what the plain kvarn policy prices."""
    from gmlx._vendor.mlx_vlm.models.cache import KVCache

    from gmlx.cache.kv_policy import resolve_kv_quant_policy
    from gmlx.serve.kv_policy import RG_ATTR, ServeKvPolicy

    model = _model(num_hidden_layers=4, num_attention_heads=8,
                   num_key_value_heads=8, head_dim=128)

    def _costs(mtp):
        rg = _rg(model, kv_bits=6.0)
        kw = dict(scheme="kvarn", kv_bits=6, mtp=mtp, head_dim=128,
                  row_ends_ok=True)
        pol = ServeKvPolicy(
            resolve_kv_quant_policy([KVCache() for _ in range(4)],
                                    mode="single", **kw),
            resolve_kv_quant_policy([KVCache() for _ in range(4)],
                                    mode="batched", **kw))
        assert pol.single.verdict == "full" and pol.batched.verdict == "full"
        setattr(rg, RG_ATTR, pol)
        return mp._policy_costs(rg, model)

    with_mtp, plain = _costs(True), _costs(False)
    assert with_mtp == plain
    elems = 2 * 8 * 128
    assert all(b < elems * 2.0 for w, b in with_mtp[:3])


def test_policy_layer_count_mismatch_falls_back():
    rg = _stamp_policy(_rg(DENSE, kv_bits=8.0), layers=6)
    assert mp._policy_costs(rg, DENSE) == [(None, 2048.0)] * 4


def test_install_wraps_both_and_is_idempotent(monkeypatch):
    from gmlx._vendor.mlx_vlm.server.generation import ResponseGenerator as RG

    saved_gen, saved_val = RG.generate, RG.validate_context_budget
    try:
        mp.install_memory_preflight()
        g1, v1 = RG.generate, RG.validate_context_budget
        assert g1 is not saved_gen and v1 is not saved_val
        mp.install_memory_preflight()
        assert RG.generate is g1 and RG.validate_context_budget is v1
    finally:
        RG.generate, RG.validate_context_budget = saved_gen, saved_val


# Recurrent-state geometry. The three byte figures are the cache arrays
# measured on the loaded models (fp32 state, bf16 conv tails).
GDN_CFG = dict(model_type="qwen3_5", num_hidden_layers=32,
               num_attention_heads=16, num_key_value_heads=4, head_dim=256,
               full_attention_interval=4, linear_num_value_heads=32,
               linear_num_key_heads=16, linear_key_head_dim=128,
               linear_value_head_dim=128, linear_conv_kernel_dim=4)
GDN_STATE = 2097152 + 49152          # Qwen3.5-9B
FALCON_CFG = dict(model_type="falcon_h1", num_hidden_layers=36,
                  num_attention_heads=8, num_key_value_heads=2, head_dim=64,
                  mamba_n_heads=24, mamba_d_head=64, mamba_d_state=128,
                  mamba_d_conv=4, mamba_n_groups=1)
FALCON_STATE = 786432 + 10752        # Falcon-H1-0.5B
NEMO_PATTERN = list("MEME*EMEM*EE")
NEMO_CFG = dict(model_type="nemotron_h", num_hidden_layers=12,
                num_attention_heads=32, num_key_value_heads=2, head_dim=128,
                mamba_num_heads=64, mamba_head_dim=64, ssm_state_size=128,
                conv_kernel=4, n_groups=8, hybrid_override_pattern=NEMO_PATTERN)
NEMO_STATE = 2097152 + 36864         # Nemotron-3.5-Lightning
KDA_CFG = dict(model_type="kimi_k3", num_hidden_layers=4,
               num_attention_heads=4, kv_lora_rank=512, qk_rope_head_dim=64,
               kda_head_dim=128, ssm_conv_kernel=4,
               layer_types=["linear_attention", "linear_attention",
                            "linear_attention", "full_attention"])
KDA_STATE = 3 * 3 * 512 * 2 + 4 * 128 * 128 * 4
LFM3_TYPES = ["conv", "conv"] + [
    t for i in range(2, 24)
    for t in [("conv" if i % 2 else
               "sliding_attention" if i % 4 == 0 else "full_attention")]]
LFM3_CFG = dict(model_type="lfm3", num_hidden_layers=24, hidden_size=2048,
                num_attention_heads=16, num_key_value_heads=4, head_dim=128,
                sliding_window=256, conv_L_cache=7, layer_types=LFM3_TYPES)
LFM3_STATE = 6 * 2048 * 2            # LFM3-Omni-2B
INKLING2_VISITS = (list(range(18)) + list(range(6, 18)) * 2
                   + list(range(18, 24)))
INKLING2_CFG = dict(
    model_type="inkling2", num_hidden_layers=24, hidden_size=2304,
    num_attention_heads=24, num_key_value_heads=8, head_dim=128,
    sliding_window=1024, conv_L_cache=4, layer_visits=INKLING2_VISITS,
    layer_types=["full_attention" if i % 6 == 5 else "sliding_attention"
                 for i in range(24)])
# K, V, attention output and FFN output tails, 3 rows each, float32.
INKLING2_STATE = 3 * (2 * 1024 + 2 * 2304) * 4    # Inkling-2-Mini


def test_fixed_rows_charge_once():
    assert mp.span_tokens(mp.FixedRows(1), 0) == 0
    assert mp.span_tokens(mp.FixedRows(1), 1) == 1
    assert mp.span_tokens(mp.FixedRows(1), 100_000) == 1
    costs = [(None, 8.0), (mp.FixedRows(1), 1e6), (128, 2.0)]
    assert mp.per_token_bytes(costs) == 10.0
    assert mp.prompt_kv_bytes(costs, 1000) == 8000.0 + 1e6 + 256.0


def test_recurrent_state_bytes_per_family():
    assert mp.recurrent_state_bytes(SimpleNamespace(**GDN_CFG)) == GDN_STATE
    assert mp.recurrent_state_bytes(SimpleNamespace(**FALCON_CFG)) == FALCON_STATE
    assert mp.recurrent_state_bytes(SimpleNamespace(**NEMO_CFG)) == NEMO_STATE
    assert mp.recurrent_state_bytes(SimpleNamespace(**KDA_CFG)) == KDA_STATE
    assert mp.recurrent_state_bytes(SimpleNamespace(**LFM3_CFG)) == LFM3_STATE
    assert (mp.recurrent_state_bytes(SimpleNamespace(**INKLING2_CFG))
            == INKLING2_STATE)
    assert mp.recurrent_state_bytes(DENSE.config) is None


def test_gdn_layers_hold_state_and_only_attention_grows():
    costs = mp.kv_layer_costs(_model(**GDN_CFG))
    attn = [c for c in costs if c[0] is None]
    state = [c for c in costs if isinstance(c[0], mp.FixedRows)]
    assert len(attn) == 8 and attn[0] == (None, 2 * 4 * 256 * 2.0)
    assert len(state) == 24 and state[0] == (mp.FixedRows(1), GDN_STATE)
    # 32k of context: 1.05 GiB, where uniform growth said 4 GiB
    assert mp.prompt_kv_bytes(costs, 32768) == (
        8 * 4096 * 32768 + 24 * GDN_STATE)
    assert mp.per_token_bytes(costs) == 8 * 4096


def test_nemotron_pattern_skips_mlp_blocks():
    geo = mp.config_geometry(SimpleNamespace(**NEMO_CFG))
    # M and * blocks own a cache; E blocks own none
    assert len(geo) == 6
    assert [g.attn for g in geo] == [False, False, True, False, False, True]
    assert all(g.state == NEMO_STATE for g in geo if not g.attn)
    costs = mp.kv_layer_costs(_model(**NEMO_CFG))
    assert mp.per_token_bytes(costs) == 2 * (2 * 2 * 128 * 2.0)


def test_falcon_layers_grow_and_hold_state():
    costs = mp.kv_layer_costs(_model(**FALCON_CFG))
    assert len(costs) == 72
    assert costs[0] == (None, 2 * 2 * 64 * 2.0)
    assert costs[1] == (mp.FixedRows(1), FALCON_STATE)


def test_kda_layer_types_with_mla_latent():
    costs = mp.kv_layer_costs(_model(**KDA_CFG))
    assert costs == [(mp.FixedRows(1), KDA_STATE)] * 3 + [(None, 576 * 2.0)]


def test_lfm3_conv_layers_hold_a_tail_and_sliding_layers_cap():
    assert LFM3_TYPES.count("conv") == 13
    costs = mp.kv_layer_costs(_model(**LFM3_CFG))
    full = [c for c in costs if c[0] is None]
    state = [c for c in costs if isinstance(c[0], mp.FixedRows)]
    sliding = [c for c in costs
               if c[0] == 256 and not isinstance(c[0], mp.FixedRows)]
    per = 2 * 4 * 128 * 2.0
    assert full == [(None, per)] * 6
    assert sliding == [(256, per)] * 5
    assert state == [(mp.FixedRows(1), LFM3_STATE)] * 13
    # Past the window a token costs 12 KiB. Priced as growing KV, the
    # conv layers made it 38 KiB.
    fixed = 5 * 256 * per + 13 * LFM3_STATE
    assert mp.prompt_kv_bytes(costs, 32768) == 12288 * 32768 + fixed
    without = dict(LFM3_CFG)
    del without["conv_L_cache"]
    dense = mp.kv_layer_costs(_model(**without))
    assert mp.prompt_kv_bytes(dense, 32768) == 38912 * 32768 + 5 * 256 * per


def test_inkling2_prices_every_layer_visit():
    # 48 visits: the 12 core layers run three times, each visit with its
    # own convolution state and attention cache.
    costs = mp.kv_layer_costs(_model(**INKLING2_CFG))
    per = 2 * 8 * 128 * 2.0
    state = [c for c in costs if isinstance(c[0], mp.FixedRows)]
    full = [c for c in costs if c[0] is None]
    sliding = [c for c in costs
               if c[0] == 1024 and not isinstance(c[0], mp.FixedRows)]
    assert state == [(mp.FixedRows(1), INKLING2_STATE)] * 48
    assert full == [(None, per)] * 8
    assert sliding == [(1024, per)] * 40
    # Past the window a token costs 32 KiB: the 8 full visits.
    fixed = 40 * 1024 * per + 48 * INKLING2_STATE
    assert mp.prompt_kv_bytes(costs, 32768) == 8 * per * 32768 + fixed


def test_inkling2_config_geometry_matches_the_cache_stack():
    from gmlx.models.inkling2.model import Model, ModelArgs

    cfg = dict(INKLING2_CFG, hidden_size=64, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, vocab_size=64,
               unpadded_vocab_size=60, sliding_window=16, num_experts=4,
               num_experts_per_tok=2, moe_intermediate_size=32,
               loop={"start": 6, "end": 18, "passes": 3, "gate_rank": 4})
    model = Model(ModelArgs.from_dict(cfg))
    wrapped = SimpleNamespace(config=SimpleNamespace(**cfg))
    assert (mp.stack_geometry(wrapped, model.make_cache())
            == mp.config_geometry(wrapped.config))


def test_unsized_recurrent_family_prices_growth():
    # layer_types names recurrent blocks but no family key sizes them
    m = _model(num_hidden_layers=2, num_attention_heads=8,
               num_key_value_heads=2, head_dim=64,
               layer_types=["mamba", "attention"])
    assert mp.kv_layer_costs(m) == [(None, 512.0)] * 2


# DeepSeek V4.1 Flash and V4 Flash as their GGUF headers synthesize.
DS41_CFG = dict(model_type="deepseek_v41", num_hidden_layers=40,
                num_attention_heads=64, num_key_value_heads=1, head_dim=512,
                sliding_window=128, index_head_dim=128,
                compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
                kv_source_layers=[2, 8, 14, 20],
                index_key_layers=[2, 8, 14, 20])
DS4_CFG = dict(model_type="deepseek_v4", num_hidden_layers=43,
               num_attention_heads=64, num_key_value_heads=1, head_dim=512,
               sliding_window=128, index_head_dim=128,
               compress_ratios=[0, 0] + [4, 128] * 20 + [4])


def test_compressed_pools_grow_beside_the_window():
    """The 128-token window is a V4 layer's local cache only: the
    compressed pools hold one row per ratio tokens to the full depth.
    V4.1 keeps a 512-wide latent and a 128-wide indexer pool on each of
    its four source layers, 640 B per token at ratio 2 and 1280 at
    ratio 1, so 32k of context holds 105 MB beside the 10.5 MB of
    windows. V4 keeps a latent pool on every compressed layer and an
    indexer pool on the sparse ratio-4 ones."""
    costs = mp.kv_layer_costs(_model(**DS41_CFG))
    assert [b for w, b in costs if w is None] == [640.0] * 3 + [1280.0]
    window = 40 * 128 * 2 * 512 * 2.0
    for depth in (32768, 1 << 20):
        assert mp.prompt_kv_bytes(costs, depth) == window + 3200 * depth
    costs = mp.kv_layer_costs(_model(**DS4_CFG))
    pools = [b for w, b in costs if w is None]
    assert pools == [(512 + 128) * 2 / 4, 512 * 2 / 128] * 20 + [320.0]


def test_the_stack_prices_the_pools_as_the_config_does():
    """The per-request preflight reads the cache stack the model builds,
    the boot table its config. On V4.1 and V4 both cap each layer's
    local cache at the 128-token window and price its pools at their
    ratio, 3200 B per token on V4.1."""
    from gmlx.cache.kv_cache import CacheList, RotatingKVCache
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    def layer(ratio, index):
        local = RotatingKVCache(max_size=128)
        if not ratio:
            return local
        pools = [DS4PoolingCache(ratio)]
        if index:
            pools.append(DS4PoolingCache(ratio))
            pools[-1].quantizable = False
        return CacheList(local, *pools)

    model = _model(**DS41_CFG)
    c = model.config
    stack = [layer(c.compress_ratios[i] if i in c.kv_source_layers else 0,
                   True) for i in range(40)]
    geo = mp.stack_geometry(model, stack)
    assert geo == mp.config_geometry(c)
    window = 40 * 128 * 2 * 512 * 2.0
    costs = mp.kv_layer_costs(model, geometry=geo)
    assert mp.prompt_kv_bytes(costs, 1 << 20) == window + 3200 * (1 << 20)
    model = _model(**DS4_CFG)
    stack = [layer(r, r == 4) for r in model.config.compress_ratios]
    assert mp.stack_geometry(model, stack) == mp.config_geometry(model.config)


# DeepSeek V3.2 as its config sets it; GLM-5.x (glm_moe_dsa) and HY4
# (hy_v4) build the same MLA latent and indexer.
DSV32_CFG = dict(model_type="deepseek_v32", num_hidden_layers=61,
                 num_attention_heads=128, kv_lora_rank=512,
                 qk_rope_head_dim=64, index_head_dim=128, index_topk=2048)


def test_dsa_indexer_keys_grow_beside_the_latent():
    """A DSA layer keeps its indexer keys, 128 wide, to the full depth
    beside the 576-wide MLA latent: 256 more bytes per token on each
    layer that owns an indexer. GLM-5.x from a GGUF owns one on every
    layer; HY4 only on the layers its header marks full. The stack each
    model builds prices the same keys as its config."""
    from gmlx.cache.kv_cache import CacheList, KVCache
    from gmlx.models.hy_v4.model import HyV4KVCache

    model = _model(**DSV32_CFG)
    assert mp.per_token_bytes(mp.kv_layer_costs(model)) == 61 * 1408.0
    stack = [CacheList(KVCache(), KVCache()) for _ in range(61)]
    assert mp.stack_geometry(model, stack) == mp.config_geometry(model.config)
    glm = _model(**dict(DSV32_CFG, model_type="glm_moe_dsa",
                        num_hidden_layers=78))
    assert mp.per_token_bytes(mp.kv_layer_costs(glm)) == 78 * 1408.0
    full = [int(i % 4 == 0) for i in range(78)]
    hy = _model(**dict(DSV32_CFG, model_type="hy_v4", num_hidden_layers=78,
                       index_is_full=full))
    assert mp.per_token_bytes(mp.kv_layer_costs(hy)) == (
        78 * 1152.0 + 20 * 256.0)
    stack = [CacheList(HyV4KVCache(), KVCache()) if f else HyV4KVCache()
             for f in full]
    assert mp.stack_geometry(hy, stack) == mp.config_geometry(hy.config)


def test_stack_geometry_reads_the_caches():
    from gmlx._vendor.mlx_vlm.models.cache import (ArraysCache, CacheList, KVCache,
                                      RotatingKVCache)

    stack = [ArraysCache(size=2), KVCache(), RotatingKVCache(max_size=128),
             CacheList(ArraysCache(size=2), KVCache())]
    geo = mp.stack_geometry(_model(**GDN_CFG), stack)
    assert geo == [mp.LayerGeometry(False, None, GDN_STATE),
                   mp.LayerGeometry(True, None, 0.0),
                   mp.LayerGeometry(True, 128, 0.0),
                   mp.LayerGeometry(True, None, GDN_STATE)]


def test_policy_costs_follow_the_stack_not_the_config():
    # nemotron_h: 12 config layers, a 4-entry stack. The policy's
    # per-layer vector is stack-indexed and must price by stack index.
    from gmlx._vendor.mlx_vlm.models.cache import ArraysCache, KVCache

    from gmlx.cache.kv_policy import resolve_kv_quant_policy
    from gmlx.serve.kv_policy import RG_ATTR, ServeKvPolicy

    def make():
        return [ArraysCache(size=2), KVCache(), KVCache(), KVCache()]

    model = SimpleNamespace(config=SimpleNamespace(**NEMO_CFG), make_cache=make)
    rg = _rg(model, kv_bits=8.0)
    kw = dict(kv_bits=8, kv_group_size=64)
    setattr(rg, RG_ATTR, ServeKvPolicy(
        resolve_kv_quant_policy(make(), mode="single", **kw),
        resolve_kv_quant_policy(make(), mode="batched", **kw)))
    costs = mp._policy_costs(rg, model)
    per_tok = 2 * 2 * 128
    assert costs == [(mp.FixedRows(1), NEMO_STATE),
                     (None, per_tok * 1.0625), (None, per_tok * 1.0625),
                     (None, per_tok * 2.0)]
    # no policy: the stack still decides what grows
    assert mp._policy_costs(_rg(model), model) == [
        (mp.FixedRows(1), NEMO_STATE)] + [(None, per_tok * 2.0)] * 3


class _Arena:
    def __init__(self, nbytes):
        self.arena_bytes = nbytes


@pytest.mark.parametrize("engaged", [False, True])
def test_available_drained_charges_live_arena(monkeypatch, engaged):
    """The working set (100 GB) less the zero-copy weights, the admission
    reserve and a live decode arena. In a process under the wired cap,
    the cap (95 GB of it) takes the working set's place;
    the buffer cache yields at the cap, so its limit takes no share."""
    import mlx.core as mx

    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.capacity as capacity
    import gmlx.serve.memory as sm
    from gmlx.stream import installs

    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 100e9})
    monkeypatch.setattr(pd, "untracked_weight_bytes", lambda: 10e9)
    monkeypatch.setattr(pd, "_NOTED_CACHE_LIMIT", int(4e9))
    monkeypatch.setattr(sm, "admit_reserve_bytes", lambda ws, gen=None: 2e9)
    monkeypatch.setattr(installs, "_ARENAS", [])
    monkeypatch.setattr(capacity, "_CAP", engaged)
    base = 83e9 if engaged else 88e9
    assert mp.available_drained_bytes() == pytest.approx(base)
    arena = _Arena(30e9)
    installs.record_arena(arena)
    assert mp.available_drained_bytes() == pytest.approx(base - 30e9)


def test_an_id_prompt_is_priced_by_its_length(tight):
    rg = _rg(DENSE)
    with pytest.raises(PromptTooLongError) as e:
        mp.preflight_prompt_memory(rg, [5] * 100_000)
    assert "prompt_tokens=100000" in str(e.value)
    mp.preflight_prompt_memory(rg, [5] * 50_000)
    assert not rg._pre_calls


# A Qwen3.5-9B-sized dense stack: 128 KiB of fp16 KV per token.
SCORED = _model(num_hidden_layers=32, num_attention_heads=16,
                num_key_value_heads=4, head_dim=256, vocab_size=248_320)


@pytest.fixture
def small_mac(monkeypatch):
    """A 5.7 GB working set with 2.5 GB of weights: 1.2 GB of room."""
    import mlx.core as mx

    import gmlx.gen.prefill_decay as pd
    from gmlx.stream import installs

    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_PREFLIGHT_MEM", raising=False)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 5.7e9})
    monkeypatch.setattr(pd, "untracked_weight_bytes", lambda: 2.5e9)
    monkeypatch.setattr(installs, "_ARENAS", [])
    monkeypatch.setattr("gmlx.stream.expert_streaming.experts_streamed",
                        lambda m: False)
    assert mp.available_drained_bytes() == pytest.approx(1.2e9)


def test_a_scoring_job_is_priced_at_real_values(small_mac):
    rg = _rg(SCORED)
    mp.preflight_scoring(rg, 10)
    mp.preflight_scoring(rg, 2048)
    with pytest.raises(PromptTooLongError) as e:
        mp.preflight_scoring(rg, 8192)
    assert "prompt_tokens=8192" in str(e.value)


def test_a_scoring_job_prices_fp16_kv_under_a_quantized_policy(
        small_mac, monkeypatch):
    def quarter(rg, model):
        return [(w, b / 4) for w, b in mp.kv_layer_costs(model)]

    monkeypatch.setattr(mp, "_policy_costs", quarter)
    rg = _rg(SCORED)
    # 6,000 tokens fit at 4-bit KV and not at fp16.
    assert mp.prompt_kv_bytes(quarter(rg, SCORED), 6000) < 0.3e9
    with pytest.raises(PromptTooLongError):
        mp.preflight_scoring(rg, 6000)


def test_qwen4exp_prices_the_indexer_and_block_keys_it_holds():
    """A qwen4exp attention layer with a compress ratio holds, per token,
    its K and V, one raw indexer key, and one finished block key per
    ratio tokens. Flash-Next's 12 such layers hold 28,416 B a token where
    K and V alone are 24,576 B. The price read off the config and the one
    read off the cache stack both cover all of it."""
    import mlx.core as mx

    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.models.qwen4_exp.model import ModelArgs, QSAKVCache

    args = ModelArgs(num_hidden_layers=4, full_attention_interval=2,
                     num_key_value_heads=2, head_dim=16,
                     indexer_head_dim=8, compress_ratios=[0, 4, 0, 4])
    model = SimpleNamespace(config=args)
    stack = [ArraysCache(size=2), QSAKVCache(4), ArraysCache(size=2),
             QSAKVCache(4)]
    tokens, held = 64, 0
    for c in stack[1::2]:
        rows = mx.zeros((1, 2, tokens, 16), mx.bfloat16)
        c.append_qsa(rows, rows, mx.zeros((1, tokens, 8), mx.bfloat16))
        c.finished_blocks(tokens // 4,
                          lambda raw, start: raw.reshape(1, -1, 4, 8).mean(2))
        held += sum(a.nbytes for a in c.state) + c.blocks.nbytes
    per_token = held / tokens

    def growing(costs):
        return sum(b for w, b in costs if w is None)

    assert growing(mp.kv_layer_costs(model)) == per_token
    geometry = mp.stack_geometry(model, stack)
    assert growing(mp.kv_layer_costs(model, geometry=geometry)) == per_token


def _gemma4(**over):
    """A tiny owned Gemma 4 text model in bf16: sliding layers at head_dim
    16, full layers at global_head_dim 32, the last two layers KV-shared."""
    import mlx.core as mx
    from gmlx.models.gemma4 import text

    cfg = dict(model_type="gemma4_text", hidden_size=32, num_hidden_layers=6,
               intermediate_size=64, num_attention_heads=4, head_dim=16,
               global_head_dim=32, num_key_value_heads=2, vocab_size=64,
               vocab_size_per_layer_input=64, hidden_size_per_layer_input=0,
               num_kv_shared_layers=2, sliding_window=8,
               sliding_window_pattern=3)
    cfg.update(over)
    mx.random.seed(0)
    model = text.Model(text.ModelArgs.from_dict(cfg))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("over", [
    {},
    {"num_kv_shared_layers": 0, "num_key_value_heads": 4,
     "attention_k_eq_v": True, "num_global_key_value_heads": 1},
], ids=["kv-shared", "k-eq-v"])
def test_gemma4_is_priced_at_the_cache_it_builds(over):
    """Gemma 4 runs its full-attention layers at global_head_dim, at the
    global KV head count under attention_k_eq_v, and builds no cache for
    its KV-shared layers. Priced from the config or from the built stack,
    a prompt costs the bytes its cache holds after it."""
    import mlx.core as mx

    model = _gemma4(**over)
    cache = model.make_cache()
    tokens = 40
    ids = mx.arange(1, tokens + 1)[None] % 64
    model(ids[:, :-1], cache=cache)
    model(ids[:, -1:], cache=cache)
    held = sum(a.nbytes for c in cache for a in c.state)
    for geometry in (None, mp.stack_geometry(model, model.make_cache())):
        costs = mp.kv_layer_costs(model, 2.0, geometry=geometry)
        assert mp.prompt_kv_bytes(costs, tokens) == held


@pytest.mark.parametrize("pattern", [True, False], ids=["pattern", "no-pattern"])
def test_a_gemma4_gguf_config_prices_its_layers_from_layer_types_alone(pattern):
    """The GGUF synth writes Gemma 4's layer_types from the per-layer
    pattern array and never an int sliding_window_pattern, so its layer
    sizes read layer_types as they always did; with no pattern array no
    layer is sized apart. A pattern without layer_types, which only a
    hand-written config gives, prices the layers the model builds."""
    from test_config_synth import _meta_gemma4_size

    from gmlx.load.config_synth import synthesize_config

    m = _meta_gemma4_size("gemma4", layers=12, hidden=64, experts=None)
    m["gemma4.attention.key_length"] = 32
    if not pattern:
        del m["gemma4.attention.sliding_window_pattern"]
    c = synthesize_config(m, tensor_shapes={"blk.5.attn_v.weight": [32, 64]})
    assert not isinstance(c.get("sliding_window_pattern"), int)
    if not pattern:
        assert "layer_types" not in c and mp._layer_kv_elems(c, 12) is None
        return
    want = [2 * 2 * (32 if t == "full_attention" else 16) for t in c["layer_types"]]
    assert mp._layer_kv_elems(c, 12) == want
    assert want.count(128) == 2


def test_diffusion_gemma_is_priced_at_the_cache_it_builds():
    """DiffusionGemma's full layers run at the global KV head count whether
    or not its config keeps attention_k_eq_v."""
    import mlx.core as mx
    from gmlx._vendor.mlx_vlm.models.diffusion_gemma import diffusion_gemma as dg
    from gmlx._vendor.mlx_vlm.models.diffusion_gemma.config import ModelConfig

    text = dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                moe_intermediate_size=16, num_hidden_layers=6,
                num_attention_heads=4, num_key_value_heads=4,
                num_global_key_value_heads=1, head_dim=16, global_head_dim=32,
                sliding_window=8, num_experts=4, top_k_experts=2,
                attention_k_eq_v=True, num_kv_shared_layers=0)
    mx.random.seed(0)
    model = dg.Model(ModelConfig.from_dict({"text_config": text}))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    cache = model.make_cache()
    tokens = 40
    ids = mx.arange(1, tokens + 1)[None] % 64
    model.model.encoder(ids[:, :-1], cache=cache)
    model.model.encoder(ids[:, -1:], cache=cache)
    held = sum(a.nbytes for c in cache for a in c.state)
    for geometry in (None, mp.stack_geometry(model, model.make_cache())):
        costs = mp.kv_layer_costs(model, 2.0, geometry=geometry)
        assert mp.prompt_kv_bytes(costs, tokens) == held


_G4 = dict(num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
           head_dim=16, global_head_dim=32, sliding_window=8,
           num_kv_shared_layers=2,
           layer_types=["sliding_attention", "sliding_attention",
                        "full_attention"] * 2)


def test_gemma4_geometry_edges():
    """A drafter whose every layer reads the target's KV keeps its layers
    priced; a built stack that does not line up with the config prices
    every entry at the widest layer; a scheme's fixed rows on a full
    layer are priced at that layer's width."""
    from gmlx.cache.kv_cache import KVCache

    drafter = _model(**dict(_G4, num_kv_shared_layers=6))
    assert len(mp.config_geometry(drafter.config)) == 6
    model = _model(**_G4)
    stack = mp.stack_geometry(model, [KVCache() for _ in range(3)])
    assert [g.elems for g in stack] == [128] * 3
    geometry = mp.config_geometry(model.config)
    assert [g.elems for g in geometry] == [64, 64, 128, 64]
    costs = mp.kv_layer_costs(model, 2.0, geometry=geometry,
                              per_layer_regions=[((4, 2.0),)] * 4)
    assert [b for w, b in costs if isinstance(w, mp.FixedRows)] == [
        128.0, 128.0, 256.0, 128.0]
