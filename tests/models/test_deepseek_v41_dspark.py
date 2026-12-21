"""DeepSeek-V4.1 DSpark drafter, speculative target hooks, and VLM readahead."""

from __future__ import annotations

import mlx.core as mx
import pytest
from f32_exact import f32_exact

from gmlx.models.deepseek_v41.dspark import (
    DeepseekV41DSparkConfig,
    DeepseekV41DSparkDrafter,
)
from gmlx.models.deepseek_v41.model import ModelArgs
from gmlx.models.deepseek_v41.mtp import DeepseekV41SpecLM
from gmlx.models.deepseek_v41.vlm_model import LanguageModel

_TABLE_ROWS = 3 * 2 * 7


def _target_args(**over) -> ModelArgs:
    base = dict(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=6,
        num_attention_heads=4,
        head_dim=16,
        q_lora_rank=8,
        qk_rope_head_dim=4,
        o_groups=2,
        o_lora_rank=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        sliding_window=8,
        hc_mult=4,
        rms_norm_eps=1e-6,
        compress_ratios=[0, 0, 2, 2, 1, 1],
        kv_source_layers=[2, 4],
        index_key_layers=[2, 4],
        index_source_layers=[2, 4, 5],
        engram_layer_ids=[1, 3],
        engram_table_rows=[_TABLE_ROWS, _TABLE_ROWS],
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=8,
        engram_pad_id=2,
        engram_multipliers=[3, 5, 7, 11, 13, 17, 19, 23],
        engram_primes=[7] * 12,
        engram_offsets=[0, 7, 14, 21, 28, 35] * 2,
        engram_token_map=[(i * 7) % 11 for i in range(64)],
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    )
    base.update(over)
    return ModelArgs(**base)


def _drafter_cfg(target_args: ModelArgs) -> DeepseekV41DSparkConfig:
    d_args = ModelArgs(
        vocab_size=target_args.vocab_size,
        hidden_size=target_args.hidden_size,
        moe_intermediate_size=target_args.moe_intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=target_args.num_attention_heads,
        head_dim=target_args.head_dim,
        q_lora_rank=target_args.q_lora_rank,
        qk_rope_head_dim=target_args.qk_rope_head_dim,
        o_groups=target_args.o_groups,
        o_lora_rank=target_args.o_lora_rank,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        sliding_window=target_args.sliding_window,
        hc_mult=target_args.hc_mult,
        rms_norm_eps=target_args.rms_norm_eps,
        compress_ratios=[0, 0],
        kv_source_layers=[],
        index_key_layers=[],
        index_source_layers=[],
    )
    return DeepseekV41DSparkConfig(
        text=d_args,
        n_stages=2,
        draft_len=4,
        noise_token_id=63,
        target_layer_ids=(4, 5),
        markov_rank=8,
        block_size=5,
        native_block_size=5,
    )


def _randomize(mod):
    from mlx.utils import tree_map

    mod.update(
        tree_map(
            lambda a: mx.random.normal(a.shape, dtype=a.dtype) * 0.1
            if a.dtype in (mx.float32, mx.float16, mx.bfloat16)
            else a,
            mod.parameters(),
        )
    )
    mod.eval()
    return mod


def test_dspark_drafter_prefill_draft_verify_and_rollback(monkeypatch):
    """DSpark drafter binds, seeds from packed captures, drafts a block,
    verifies through DeepseekV41SpecLM, and rolls back KV and engram history
    to match a clean single-token step."""
    monkeypatch.setenv("GMLX_DSPARK_CONF", "0")
    mx.random.seed(17)
    args = _target_args()
    target = _randomize(DeepseekV41SpecLM(args))
    target._dspark_capture = (4, 5)
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    drafter.reset(target)

    prompt = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
    cache = target.make_cache()
    out = target(prompt, cache=cache, return_hidden=True)
    hid = out.hidden_states[-1]
    assert hid.shape == (1, 6, args.hidden_size * 3)
    bonus = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)

    drafts = drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True)
    mx.eval(drafts)
    assert drafts.shape == (1, 4)

    verify_in = mx.concatenate([bonus, drafts], axis=1)
    v_hid, _, gdn = target.speculative_verify_hidden(verify_in, cache)
    mx.eval(v_hid)
    assert v_hid.shape == (1, 5, args.hidden_size * 3)

    # Reject 3 of 4 drafts (accepted=1) and verify rollback restores cache offset
    # and engram history identically to a clean run on prompt + verify_in[:, :2].
    target.rollback_speculative_cache(cache, gdn, accepted=1, block_size=5)
    drafter.accept_verified_tokens(
        v_hid, drafts, 1, [int(bonus.item()), int(drafts[0, 0].item())], None, greedy=True
    )

    clean_cache = target.make_cache()
    clean_in = mx.concatenate([prompt, verify_in[:, :2]], axis=1)
    target(clean_in, cache=clean_cache)

    next_tok = mx.array([[29]], dtype=mx.int32)
    out_rb = target(next_tok, cache=cache).logits
    out_cl = target(next_tok, cache=clean_cache).logits
    mx.eval(out_rb, out_cl)
    assert mx.abs(out_rb - out_cl).max().item() < 1e-4


def test_dspark_bind_handles_tied_embeddings():
    args = _target_args(tie_word_embeddings=True)
    target = DeepseekV41SpecLM(args)
    drafter = DeepseekV41DSparkDrafter(_drafter_cfg(args))
    drafter.bind(target)
    assert drafter._lm_head_fn is not None
    y = drafter._lm_head_fn(mx.zeros((1, 2, args.hidden_size)))
    assert y.shape == (1, 2, args.vocab_size)


def test_vlm_language_model_clamps_media_ids_on_1tok_and_readahead():
    """1-token image prefill chunks still compute image_mask, and
    LanguageModel.table_rows_ahead clamps media sentinel ids >= vocab_size."""
    args = _target_args(vision_router_bias=True)
    lm = _randomize(LanguageModel(args))
    sentinel = args.vocab_size + 2
    ids = mx.array([[sentinel]], dtype=mx.int32)
    embeds = mx.zeros((1, 1, args.hidden_size), dtype=mx.float32)

    out = lm(ids, cache=lm.make_cache(), inputs_embeds=embeds)
    mx.eval(out.logits)
    assert out.logits.shape == (1, 1, args.vocab_size)

    seen = []
    orig_plan = lm.model.plan_rows_ahead

    def spy(next_ids, n, token_mask=None):
        seen.append((next_ids, n, token_mask))
        return orig_plan(next_ids, n, token_mask)

    lm.model.plan_rows_ahead = spy
    ahead = mx.array([[5, sentinel, 9]], dtype=mx.int32)
    lm.table_rows_ahead(ahead, 4)
    assert len(seen) == 1
    clean, n, mask = seen[0]
    assert n == 4
    assert clean.tolist() == [[5, 0, 9]]
    assert mask.tolist() == [[True, False, True]]


def test_mtp_load_dspark_rejects_bad_metadata(monkeypatch):
    from gmlx.spec import mtp_load

    args = _target_args()
    cfg = args.__dict__.copy()

    def _fake_load_raw(path, arrays, meta):
        monkeypatch.setattr(
            mtp_load,
            "load_gguf_wire_bytes",
            lambda *a, **k: (arrays, {}, "deepseek4-dspark", meta, {}),
        )

    # Empty mtp.* tensors rejected cleanly.
    _fake_load_raw(
        "bad.gguf",
        {"fc.weight": mx.zeros((1,))},
        {
            "general.architecture": "deepseek4-dspark",
            "dflash.target_layers": [4, 5],
            "dflash.noise_token_id": 63,
        },
    )
    with pytest.raises(ValueError, match="expected mtp\\.\\* stage tensors"):
        mtp_load._load_deepseek41_dspark_drafter("bad.gguf", object(), cfg)

    # Missing target_layer_ids / noise_token_id names the real GGUF keys.
    _fake_load_raw(
        "missing.gguf",
        {"mtp.0.attn_norm.weight": mx.zeros((1,))},
        {"general.architecture": "deepseek4-dspark"},
    )
    with pytest.raises(
        ValueError,
        match=(
            r"dspark\.target_layer_ids.*dspark\.noise_token_id"
            r".*dflash\.target_layers.*tokenizer\.ggml\.mask_token_id"
            r".*--no-mtp"
        ),
    ):
        mtp_load._load_deepseek41_dspark_drafter("missing.gguf", object(), cfg)

    # Oversized block_size rejected at load (target undo window is 6 rows).
    _fake_load_raw(
        "wide.gguf",
        {"mtp.0.attn_norm.weight": mx.zeros((1,))},
        {
            "general.architecture": "deepseek4-dspark",
            "dspark.block_size": 6,
            "dspark.target_layer_ids": [4, 5],
            "dspark.noise_token_id": 63,
        },
    )
    with pytest.raises(
        ValueError,
        match=r"dflash\.block_size or dspark\.block_size.*1\.\.5.*--no-mtp",
    ):
        mtp_load._load_deepseek41_dspark_drafter("wide.gguf", object(), cfg)

    # Direct constructor also refuses block_size outside 2..MTP_UNDO_WIDTH.
    from dataclasses import replace

    with pytest.raises(ValueError, match="2 to 6"):
        DeepseekV41DSparkDrafter(
            replace(_drafter_cfg(args), draft_len=6, block_size=7, native_block_size=7)
        )
    with pytest.raises(ValueError, match="2 to 6"):
        DeepseekV41DSparkDrafter(
            replace(_drafter_cfg(args), block_size=1, native_block_size=5)
        )

    # Negative target_layers rejected cleanly.
    _fake_load_raw(
        "neg.gguf",
        {"mtp.0.attn_norm.weight": mx.zeros((1,))},
        {
            "general.architecture": "deepseek4-dspark",
            "dspark.target_layer_ids": [-1, 5],
            "dspark.noise_token_id": 63,
        },
    )
    with pytest.raises(
        ValueError,
        match=r"dspark\.target_layer_ids.*dflash\.target_layers.*strictly increasing.*--no-mtp",
    ):
        mtp_load._load_deepseek41_dspark_drafter("neg.gguf", object(), cfg)


def test_dspark_confidence_cutoff_and_defer_cut(monkeypatch):
    """Confidence floor trims uncertain draft tails identically under eager and
    deferred row cuts, and verify_ahead defaults to 1."""
    monkeypatch.setenv("GMLX_DSPARK_CONF", "0.22")
    mx.random.seed(17)
    args = _target_args()
    target = _randomize(DeepseekV41SpecLM(args))
    target._dspark_capture = (4, 5)
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    assert drafter.verify_ahead == 1
    drafter.reset(target)

    prompt = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
    cache = target.make_cache()
    out = target(prompt, cache=cache, return_hidden=True)
    hid = out.hidden_states[-1]
    bonus = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)

    eager = drafter.draft_block(
        bonus, hid[:, -1:], None, 5, None, greedy=True, defer_cut=False
    )
    deferred = drafter.draft_block(
        bonus, hid[:, -1:], None, 5, None, greedy=True, defer_cut=True
    )
    assert drafter.row_cut_pending
    n_keep = drafter.pending_row_cut()
    drafter.apply_row_cut(n_keep)
    assert not drafter.row_cut_pending
    mx.eval(eager, deferred)
    assert 1 <= n_keep <= 4
    assert eager.shape == (1, n_keep)
    assert mx.array_equal(eager, deferred[:, :n_keep]).item()


def test_fused_markov_topk_draw_exactness_and_sparse_qrow(monkeypatch):
    """Exact 2-stage fused Markov top-K + full-vocab LSE + sharpened draw
    matches reference across random, monotonic, all-equal, small-vocab,
    mostly -inf, NaN, and min_p inputs, and SparseQRow matches dense indexing."""
    import mlx.nn as nn
    import numpy as np

    from gmlx.models.deepseek_v41 import dspark as ds
    from gmlx.spec.dflash_drafter import SparseQRow

    # CPU/env fallback gate check runs on every device.
    w2_mod = nn.Linear(256, 4096, bias=False)
    w2_mod.weight = mx.zeros((4096, 256), dtype=mx.bfloat16)
    base_z = mx.zeros((1, 4096), dtype=mx.bfloat16)
    m_z = mx.zeros((1, 256), dtype=mx.bfloat16)
    monkeypatch.setenv("GMLX_DSPARK_FUSED_MARKOV", "0")
    assert not ds._fused_markov_ok(w2_mod, base_z, m_z)
    monkeypatch.delenv("GMLX_DSPARK_FUSED_MARKOV", raising=False)

    # SparseQRow contract runs on CPU and GPU.
    sp = SparseQRow(
        mx.array([0.6, 0.4], dtype=mx.float32),
        mx.array([3, 7], dtype=mx.int32),
        16,
    )
    assert sp.shape == (16,)
    assert sp.dtype == mx.float32
    dense = sp.to_dense()
    mx.eval(dense)
    assert float(sp[3].item()) == pytest.approx(0.6)
    assert float(sp[5].item()) == 0.0
    assert float(dense[7].item()) == pytest.approx(0.4)

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required for fused Markov Metal kernel")

    mx.random.seed(42)
    m = (mx.random.normal((256,)) * 0.5).astype(mx.bfloat16)
    w2_r = (mx.random.normal((16384, 256)) * 0.1).astype(mx.bfloat16)
    base_r = (mx.random.normal((16384,)) * 3.0).astype(mx.bfloat16)
    w2_z = mx.zeros((8192, 256), dtype=mx.bfloat16)
    base_inc = mx.arange(8192, dtype=mx.float32) * 1e-3
    base_eq = mx.full((8192,), 1.5, dtype=mx.float32)
    b_ninf = np.full((8192,), -np.inf, dtype=np.float32)
    b_ninf[[17, 500, 4095, 7777, 8191]] = [2.0, 5.0, 1.0, 5.0, 3.0]

    cases = [
        ("random", w2_r, base_r, 64, [0.7, 0.95, 0.0]),
        ("random_minp", w2_r, base_r, 20, [0.6, 0.95, 0.05]),
        ("monotonic_inc", w2_z, base_inc, 64, [0.7, 0.95, 0.0]),
        ("all_equal", w2_z, base_eq, 64, [0.7, 0.95, 0.0]),
        ("small_vocab", w2_r[:4096], base_r[:4096], 64, [0.7, 0.95, 0.0]),
        ("mostly_ninf", w2_z, mx.array(b_ninf), 16, [0.7, 0.95, 0.0]),
    ]
    u_in = mx.array([0.37], dtype=mx.float32)
    for name, w, b, k, cfg_vals in cases:
        cfg_arr = mx.array(cfg_vals, dtype=mx.float32)
        mx.eval(w, b, m, cfg_arr)
        tok, qc, ti, tv, lse = ds._fused_markov_topk_draw(w, b, m, k, cfg_arr, u_in)
        ref_li = ds._fused_markov_add(w, b, m)
        ref_lse = mx.logsumexp(ref_li, axis=-1, keepdims=True)
        mx.eval(tok, qc, ti, tv, lse, ref_li, ref_lse)

        ref_np = np.array(ref_li)[0]
        order = np.lexsort((np.arange(len(ref_np)), -ref_np))[:k]
        got_i = np.array(ti)[0]
        got_v = np.array(tv)[0]
        got_qc = np.array(qc)[0]
        ref_v = ref_np[order]
        n_fin = int(np.isfinite(ref_v).sum())
        assert np.array_equal(got_i, order), name
        assert np.allclose(got_v[:n_fin], ref_v[:n_fin], atol=1e-6, rtol=0), name
        assert abs(float(lse.item()) - float(ref_lse.item())) < 1e-4, name
        temp, top_p, min_p = cfg_vals
        ref_lp = ref_v - float(ref_lse.item())
        ref_pr = np.where(np.isfinite(ref_lp), np.exp(ref_lp), 0.0)
        keep = (np.cumsum(ref_pr) - ref_pr) < top_p
        if min_p > 0.0:
            keep = keep & (ref_lp >= ref_lp[0] + np.log(min_p))
        sc = np.where(keep & np.isfinite(ref_lp), ref_lp / temp, -np.inf)
        sc = sc - np.max(sc)
        ex = np.where(np.isfinite(sc), np.exp(sc), 0.0)
        ref_qc = ex / np.sum(ex)
        assert np.allclose(got_qc, ref_qc, atol=1e-5, rtol=0), name
        exp_pos = int(np.searchsorted(np.cumsum(ref_qc), 0.37, side="right"))
        assert int(tok.item()) == int(order[min(exp_pos, k - 1)]), name

    # Sentinel-index and tie checks on _fused_markov_argmax.
    all_ninf = mx.full((8192,), -float("inf"), dtype=mx.float32)
    nan0_ninf = np.full((8192,), -np.inf, dtype=np.float32)
    nan0_ninf[0] = np.nan
    nan0_ninf[5] = -np.inf
    ties_mid = np.full((8192,), -10.0, dtype=np.float32)
    ties_mid[[77, 513]] = 4.5
    tok_ninf = ds._fused_markov_argmax(w2_z, all_ninf, m)
    tok_nan0 = ds._fused_markov_argmax(w2_z, mx.array(nan0_ninf), m)
    tok_tie = ds._fused_markov_argmax(w2_z, mx.array(ties_mid), m)
    mx.eval(tok_ninf, tok_nan0, tok_tie)
    assert int(tok_ninf.item()) == 0
    assert int(tok_nan0.item()) == 1
    assert int(tok_tie.item()) == 77

    # NaN sanitization and input validation on _fused_markov_topk_draw.
    cfg_arr = mx.array([0.7, 0.95, 0.0], dtype=mx.float32)
    mix_nan = np.full((8192,), np.nan, dtype=np.float32)
    mix_nan[[10, 200, 7000]] = [1.0, 4.0, 2.5]
    all_nan = mx.full((8192,), float("nan"), dtype=mx.float32)
    for tag, b_in, exp_top in (("mix_nan", mx.array(mix_nan), [200, 7000, 10]),
                               ("all_nan", all_nan, [0, 1, 2])):
        tok_n, qc_n, ti_n, tv_n, lse_n = ds._fused_markov_topk_draw(
            w2_z, b_in, m, 16, cfg_arr, u_in
        )
        mx.eval(tok_n, qc_n, ti_n, tv_n, lse_n)
        assert not np.isnan(np.array(qc_n)).any(), tag
        assert not np.isnan(np.array(tv_n)).any(), tag
        assert np.array(ti_n)[0, :3].tolist() == exp_top, tag
        assert 0 <= int(tok_n.item()) < 8192, tag
    with pytest.raises(ValueError, match="V >= k"):
        ds._fused_markov_topk_draw(w2_z[:8], all_nan[:8], m, 16, cfg_arr, u_in)
    with pytest.raises(ValueError, match="1 <= k"):
        ds._fused_markov_topk_draw(w2_z, all_nan, m, 0, cfg_arr, u_in)
    with pytest.raises(ValueError, match="1 <= k"):
        ds._fused_markov_topk_draw(w2_z, all_nan, m, 65, cfg_arr, u_in)


def test_dspark_stage_direct_replay_counted_and_fused_append(monkeypatch):
    """K-quant DSpark stages record 4/4 direct-replay tapes matching unrecorded
    bits on both plain and counted overlap, keep tapes warm across reset(),
    release on target rebind / invalidate(), and match per-stage append_main_rows."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required for DSpark direct replay")
    import mlx.nn as nn
    import mlx_kquant as kq
    from mlx.utils import tree_flatten

    from gmlx.load.modules import (
        install_fused_moe_glu,
        install_hyv3_shexp_fold,
        install_kquant_modules,
    )
    from gmlx.models.deepseek_v4.model import install_gemv_row_fusion
    from gmlx.models.deepseek_v41 import records
    from gmlx._vendor.mlx_lm.models.mla import MultiLinear
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear

    if not (hasattr(kq, "fuse_graph") and hasattr(kq, "hc_sinkhorn_collapse_lag")):
        pytest.skip("mlx-kquant lacks direct graph or lagged HC primitives")

    monkeypatch.setenv("GMLX_DSPARK_CONF", "0")
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    monkeypatch.setattr(records, "_ON", [True])
    records.invalidate()

    mx.random.seed(23)
    t_args = _target_args(
        hidden_size=1024,
        moe_intermediate_size=256,
        head_dim=512,
        q_lora_rank=256,
        qk_rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        n_routed_experts=8,
        index_n_heads=4,
        index_head_dim=128,
        num_hidden_layers=3,
        compress_ratios=[0, 0, 2],
        kv_source_layers=[2],
        index_key_layers=[2],
        index_source_layers=[2],
        engram_layer_ids=[1],
        engram_table_rows=[_TABLE_ROWS],
        engram_multipliers=[3, 5, 7, 11],
        engram_primes=[7] * 6,
        engram_offsets=[0, 7, 14, 21, 28, 35],
    )
    d_args = ModelArgs(
        vocab_size=t_args.vocab_size,
        hidden_size=t_args.hidden_size,
        moe_intermediate_size=t_args.moe_intermediate_size,
        num_hidden_layers=3,
        num_attention_heads=t_args.num_attention_heads,
        head_dim=t_args.head_dim,
        q_lora_rank=t_args.q_lora_rank,
        qk_rope_head_dim=t_args.qk_rope_head_dim,
        o_groups=t_args.o_groups,
        o_lora_rank=t_args.o_lora_rank,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        sliding_window=t_args.sliding_window,
        hc_mult=4,
        rms_norm_eps=1e-6,
        compress_ratios=[0, 0, 0],
        kv_source_layers=[],
        index_key_layers=[],
        index_source_layers=[],
    )
    d_cfg = DeepseekV41DSparkConfig(
        text=d_args,
        n_stages=3,
        draft_len=4,
        noise_token_id=63,
        target_layer_ids=(1, 2),
        markov_rank=16,
        block_size=5,
        native_block_size=5,
    )
    target = _randomize(DeepseekV41SpecLM(t_args))
    target._dspark_capture = (1, 2)
    drafter = _randomize(DeepseekV41DSparkDrafter(d_cfg))
    for mod in (target, drafter):
        for _, m in mod.named_modules():
            if isinstance(
                m, (nn.Linear, nn.RMSNorm, nn.Embedding, MultiLinear, SwitchLinear)
            ):
                m.update({
                    k: v.astype(mx.bfloat16)
                    for k, v in m.items()
                    if isinstance(v, mx.array)
                })
    # Quantize drafter stages to q8_0 dense + q6_k experts (matching production).
    old = {
        p: m
        for p, m in tree_flatten(
            drafter.leaf_modules(), is_leaf=nn.Module.is_module
        )
        if p.startswith("stages.")
        and isinstance(m, (nn.Linear, MultiLinear, SwitchLinear))
    }
    meta = {
        f"{p}.weight": "q6_k" if isinstance(m, SwitchLinear) else "q8_0"
        for p, m in old.items()
    }
    assert install_kquant_modules(drafter, meta, act_dtype=mx.bfloat16) == len(old)
    install_fused_moe_glu(drafter)
    install_hyv3_shexp_fold(drafter)
    ws = []
    for p, m in old.items():
        w = m.weight
        wire = kq.quantize(w.astype(mx.float32).reshape(-1, w.shape[-1]), meta[f"{p}.weight"])
        wire = wire[0] if isinstance(wire, (list, tuple)) else wire
        ws.append((f"{p}.weight", wire.reshape(*w.shape[:-1], -1)))
    drafter.load_weights(ws, strict=False)
    for stg in drafter.stages:
        install_gemv_row_fusion(stg.block)
    mx.eval(target.parameters(), drafter.parameters())
    target.eval()
    drafter.eval()

    prompt = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
    cache = target.make_cache()
    out = target(prompt, cache=cache, return_hidden=True)
    hid = out.hidden_states[-1]
    bonus = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)

    # Verify _append_rows matches per-stage append_main_rows bit-exact.
    drafter.reset(target)
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)
    fused_ks = [c.keys[..., : c._idx, :] for c in drafter._cache]
    mx.eval(*fused_ks)
    ref_caches = drafter.make_cache()
    main_x = drafter.main_norm(drafter.main_proj(drafter._captures(hid)))
    for stg, rc in zip(drafter.stages, ref_caches):
        stg.append_main_rows(main_x, rc)
    ref_ks = [c.keys[..., : c._idx, :] for c in ref_caches]
    mx.eval(*ref_ks)
    for fk, rk in zip(fused_ks, ref_ks):
        assert mx.array_equal(fk, rk).item()

    # Plain unrecorded reference.
    records._ON[0] = False
    d_plain = drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True)
    d_plain_cnt = drafter.draft_block(
        bonus, hid[:, -1:], None, 5, None, greedy=True,
        counted=(mx.array(1, dtype=mx.int32), 2),
    )
    mx.eval(d_plain, d_plain_cnt)

    # Recorded direct replay (call 1 settles, call 2 records, calls 3-4 replay).
    records._ON[0] = True
    for _ in range(4):
        d_rec = drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True)
        mx.eval(d_rec)
    d_rec_cnt = drafter.draft_block(
        bonus, hid[:, -1:], None, 5, None, greedy=True,
        counted=(mx.array([1], dtype=mx.int32), 2),
    )
    mx.eval(d_rec_cnt)
    assert mx.array_equal(d_plain, d_rec).item()
    assert mx.array_equal(d_plain_cnt, d_rec_cnt).item()

    st = vars(drafter).get("_stage_records")
    assert st is not None
    assert len(st[1]) == 1
    segs = next(iter(st[1].values()))
    states = {
        k: kq.fused_direct_info(v[0]).get("state")
        for k, v in segs.items()
        if isinstance(v, tuple)
    }
    from gmlx.models.deepseek_v41 import model as v41

    raw_grp = v41._nax_sparse_decode_enabled()
    b1_key = ("boundary", 1) if raw_grp else ("boundary", 1, False)
    b2_key = ("boundary", 2) if raw_grp else ("boundary", 2, False)
    ch_key = "close_head" if raw_grp else ("close_head", False)
    assert states == {
        "front_0": "replay",
        b1_key: "replay",
        b2_key: "replay",
        ch_key: "replay",
    }, states

    # reset() on same target keeps stage records warm.
    drafter.reset(target)
    assert vars(drafter).get("_stage_records") is st

    # training=True declines cleanly.
    drafter.train(True)
    assert drafter._run_stages_recorded(mx.zeros((1, 4, 1024), dtype=mx.bfloat16), None) is None
    drafter.train(False)

    # Rebinding to a different target releases stage records.
    other = _randomize(DeepseekV41SpecLM(t_args))
    drafter.bind(other)
    assert vars(drafter).get("_stage_records") is None

    # Tied target keeps records warm across reset() and invalidates on embed_tokens swap.
    tied_args = _target_args(
        hidden_size=1024,
        moe_intermediate_size=256,
        head_dim=512,
        q_lora_rank=256,
        qk_rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        n_routed_experts=8,
        index_n_heads=4,
        index_head_dim=128,
        num_hidden_layers=3,
        compress_ratios=[0, 0, 2],
        kv_source_layers=[2],
        index_key_layers=[2],
        index_source_layers=[2],
        engram_layer_ids=[1],
        engram_table_rows=[_TABLE_ROWS],
        engram_multipliers=[3, 5, 7, 11],
        engram_primes=[7] * 6,
        engram_offsets=[0, 7, 14, 21, 28, 35],
        tie_word_embeddings=True,
    )
    tied = _randomize(DeepseekV41SpecLM(tied_args))
    tied._dspark_capture = (1, 2)
    for _, m in tied.named_modules():
        if isinstance(m, (nn.Linear, nn.RMSNorm, nn.Embedding, MultiLinear, SwitchLinear)):
            m.update({k: v.astype(mx.bfloat16) for k, v in m.items() if isinstance(v, mx.array)})
    mx.eval(tied.parameters())
    tied.eval()
    drafter.reset(tied)
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)
    for _ in range(3):
        mx.eval(drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True))
    st_tied = vars(drafter).get("_stage_records")
    assert st_tied is not None
    drafter.reset(tied)
    assert vars(drafter).get("_stage_records") is st_tied
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)
    tied.model.embed_tokens.weight = tied.model.embed_tokens.weight * 1.01
    mx.eval(tied.model.embed_tokens.weight)
    mx.eval(drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True))
    assert vars(drafter).get("_stage_records") is not st_tied

    # Weight swap on a stage's switch_mlp releases held stage records on next call.
    for _ in range(3):
        mx.eval(drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True))
    assert vars(drafter).get("_stage_records") is not None
    stage_sw = drafter.stages[0].block.ffn.switch_mlp
    stage_sw._kq_weights_swapped = True
    mx.eval(drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True))
    assert vars(drafter).get("_stage_records") is None
    stage_sw._kq_weights_swapped = False


def test_deepseek_v41_repeatable_rollback_past_sliding_window():
    """DeepseekV41SpecHooks advertises repeatable rollback; calling
    rollback_speculative_cache twice on the same verify past sliding_window
    must succeed and match a single rollback of the combined trim."""
    mx.random.seed(31)
    args = _target_args(sliding_window=8)
    target = _randomize(DeepseekV41SpecLM(args))
    target.eval()

    prompt = mx.array([[1 + (i * 5) % (args.vocab_size - 2) for i in range(12)]], dtype=mx.int32)
    verify = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
    follow = mx.array([[29]], dtype=mx.int32)

    cache_twice = target.make_cache()
    mx.eval(target(prompt, cache=cache_twice).logits)
    _, _, sink = target.speculative_verify_hidden(verify, cache_twice)
    # First rollback keeps 4 of 6 (accepted=3), second trims to 2 of 4 (accepted=1).
    target.rollback_speculative_cache(cache_twice, sink, 3, 6)
    target.rollback_speculative_cache(cache_twice, sink, 1, 4)
    logits_twice = target(follow, cache=cache_twice).logits

    cache_once = target.make_cache()
    mx.eval(target(prompt, cache=cache_once).logits)
    _, _, sink_once = target.speculative_verify_hidden(verify, cache_once)
    target.rollback_speculative_cache(cache_once, sink_once, 1, 6)
    logits_once = target(follow, cache=cache_once).logits

    mx.eval(logits_twice, logits_once)
    assert mx.abs(logits_twice - logits_once).max().item() < 1e-5


def test_dspark_append_main_rows_applies_stage_attn_norm():
    """Each stage applies its own attn_norm to main_x before wkv."""
    mx.random.seed(41)
    args = _target_args()
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    drafter.eval()
    target = _randomize(DeepseekV41SpecLM(args))
    target._dspark_capture = (4, 5)
    target.eval()
    drafter.reset(target)

    caps = mx.random.normal((1, 4, args.hidden_size * 2), dtype=mx.float32)
    mx.eval(caps)
    drafter._append_rows(caps)
    k0 = mx.array(drafter._cache[0].keys)
    mx.eval(k0)

    # Non-uniform channel scaling on stage 0's attn_norm must change the KV ring.
    w = drafter.stages[0].block.attn_norm.weight
    scale = mx.linspace(0.5, 2.5, int(w.shape[0]), dtype=w.dtype)
    drafter.stages[0].block.attn_norm.weight = w * scale
    drafter.reset(target)
    drafter._append_rows(caps)
    k1 = mx.array(drafter._cache[0].keys)
    mx.eval(k1)
    assert float(mx.abs(k1 - k0).max().item()) > 1e-3


def test_dspark_adaptive_stochastic_proposal_sharpness(monkeypatch):
    """Under stochastic drafting without GMLX_MTP_DRAFT_SHARP, draft temperature
    adapts to the target sampler's temperature rather than staying fixed at 0.6."""
    from gmlx.models.deepseek_v41 import dspark as dsp_mod
    from gmlx.spec.drafter_protocol import DraftStash

    mx.random.seed(43)
    args = _target_args()
    target = _randomize(DeepseekV41SpecLM(args))
    target._dspark_capture = (4, 5)
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    target.eval()
    drafter.eval()

    prompt = mx.array([[3, 7, 11, 15]], dtype=mx.int32)
    cache = target.make_cache()
    out = target(prompt, cache=cache, return_hidden=True)
    hid = out.hidden_states[-1]
    bonus = mx.array([[5]], dtype=mx.int32)
    drafter.reset(target)
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=False)
    drafter._confidence_tau = 0.0

    seen_temps = []
    seen_ks = []
    orig_sharp = dsp_mod._sharp_draw_sparse

    def spy_sharp(row, temp, top_k, top_p, min_p=0.0):
        seen_temps.append(temp)
        seen_ks.append(top_k)
        return orig_sharp(row, temp, top_k, top_p, min_p)

    class _DummySampler:
        def __init__(self, temperature, top_k=0):
            self.temperature = temperature
            self.top_k = top_k

        def __call__(self, logits):
            return mx.argmax(logits, axis=-1)

    monkeypatch.setattr(dsp_mod, "_sharp_draw_sparse", spy_sharp)
    monkeypatch.delenv("GMLX_MTP_DRAFT_SHARP", raising=False)

    seen_temps.clear()
    seen_ks.clear()
    drafter.draft_block(
        bonus, hid[:, -1:], None, 3, _DummySampler(1.0), greedy=False,
        stash=DraftStash(q=[]),
    )
    assert seen_temps and abs(seen_temps[0] - 0.85) < 1e-6
    assert seen_ks and seen_ks[0] == 64

    seen_temps.clear()
    seen_ks.clear()
    drafter.draft_block(
        bonus, hid[:, -1:], None, 3, _DummySampler(0.3), greedy=False,
        stash=DraftStash(q=[]),
    )
    assert seen_temps and abs(seen_temps[0] - 0.3) < 1e-6
    assert seen_ks and seen_ks[0] == 20

    # Explicit env override wins over adaptive scaling.
    monkeypatch.setenv("GMLX_MTP_DRAFT_SHARP", "0.55:16:0.95")
    seen_temps.clear()
    seen_ks.clear()
    drafter.draft_block(
        bonus, hid[:, -1:], None, 3, _DummySampler(0.3), greedy=False,
        stash=DraftStash(q=[]),
    )
    assert seen_temps and abs(seen_temps[0] - 0.55) < 1e-6
    assert seen_ks and seen_ks[0] == 16


@pytest.mark.parametrize("ratio,lookback", [(1, False), (2, False), (4, True)])
def test_ds4_batch_pooling_left_padding_matches_b1(ratio, lookback):
    """DS4BatchPoolingCache with ragged left_padding matches B=1 scalar caches
    across multi-chunk updates (windows, bases, remainders, masks, extract)."""
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    mx.random.seed(51 + ratio)
    D1, D2 = 8, 4
    lens = [19, 12, 5]
    max_len = max(lens)
    lp = [max_len - n for n in lens]

    # Build individual sequences and left-padded batch tensor.
    seqs_kv = [mx.random.normal((1, n, D1), dtype=mx.float32) for n in lens]
    seqs_g = [mx.random.normal((1, n, D2), dtype=mx.float32) for n in lens]
    pad_kv = mx.concatenate(
        [
            mx.concatenate([mx.zeros((1, p, D1)), s], axis=1) if p else s
            for p, s in zip(lp, seqs_kv)
        ],
        axis=0,
    )
    pad_g = mx.concatenate(
        [
            mx.concatenate([mx.zeros((1, p, D2)), s], axis=1) if p else s
            for p, s in zip(lp, seqs_g)
        ],
        axis=0,
    )

    with pytest.raises(ValueError, match="batching"):
        DS4PoolingCache(ratio, lookback=lookback).to_batch(lp)

    src_pool = DS4PoolingCache(ratio, lookback=lookback, batch_prefill=True)
    src_pool.quantizable = False
    bc = src_pool.to_batch(lp)
    assert isinstance(bc, DS4BatchPoolingCache)
    assert bc.left_padding == lp
    with pytest.raises(ValueError, match="left_padding length mismatch"):
        bc.prepare(left_padding=[0])
    assert bc.extract(0).quantizable is False
    scalars = [DS4PoolingCache(ratio, lookback=lookback) for _ in lens]

    # Feed in ragged chunks (crossing left-pad boundaries).
    chunks = [6, 7, 6]
    pos = 0
    for c_len in chunks:
        off = mx.array([pos - p for p in lp], dtype=mx.int32)
        r_kv, r_g, r_base = bc.accumulate_windows(
            pad_kv[:, pos : pos + c_len], pad_g[:, pos : pos + c_len], off
        )
        if r_kv.shape[1] > 0:
            n_win = r_kv.shape[1] // ratio - (1 if lookback else 0)
            px = r_kv[:, (ratio if lookback else 0) :].reshape(
                len(lens), n_win, ratio, D1
            ).mean(axis=2)
            bc.update_and_fetch(px)
        # Check make_mask on this chunk matches scalar visibility on valid rows.
        b_mask = bc.make_mask(c_len, off)
        for i, sc in enumerate(scalars):
            s0 = max(0, pos - lp[i])
            s1 = max(0, pos + c_len - lp[i])
            if s1 > s0:
                sk, sg, _ = sc.accumulate_windows(
                    seqs_kv[i][:, s0:s1], seqs_g[i][:, s0:s1], s0
                )
                if sk.shape[1] > 0:
                    nw = sk.shape[1] // ratio - (1 if lookback else 0)
                    spx = sk[:, (ratio if lookback else 0) :].reshape(
                        1, nw, ratio, D1
                    ).mean(axis=2)
                    sc.update_and_fetch(spx)
            if b_mask is not None:
                # Left-pad query rows must see zero pooled tokens.
                pad_in_chunk = max(0, min(c_len, lp[i] - pos))
                if pad_in_chunk > 0:
                    assert not bool(mx.any(b_mask[i, :pad_in_chunk]).item())
        pos += c_len
    bc.finalize()

    for i, sc in enumerate(scalars):
        ext = bc.extract(i)
        assert ext.size() == sc.size()
        assert ext.remainder == sc.remainder
        if sc.size() > 0:
            mx.eval(ext.pooled, sc.pooled)
            assert float(mx.abs(ext.pooled - sc.pooled).max().item()) < 1e-5


@pytest.mark.parametrize("ratio,lookback", [(1, False), (2, False), (4, True)])
def test_ds4_batch_pooling_trim_rows_repeatable(ratio, lookback):
    """DS4BatchPoolingCache.trim_rows rolls back uneven per-row counts and
    stays repeatable within a stashed update."""
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    mx.random.seed(61 + ratio)
    B, D1, D2 = 3, 6, 3
    pre_lens = [5, 7, 4]
    ver_len = 5
    rej1 = [0, 2, 4]
    rej2 = [1, 1, 1]

    pre_kv = [mx.random.normal((1, n, D1)) for n in pre_lens]
    pre_g = [mx.random.normal((1, n, D2)) for n in pre_lens]
    ver_kv = mx.random.normal((B, ver_len, D1))
    ver_g = mx.random.normal((B, ver_len, D2))

    def _run_pool(c, kv, g, off):
        rk, rg, _ = c.accumulate_windows(kv, g, off)
        if rk.shape[1] > 0:
            nw = rk.shape[1] // ratio - (1 if lookback else 0)
            px = rk[:, (ratio if lookback else 0) :].reshape(
                kv.shape[0], nw, ratio, D1
            ).mean(axis=2)
            c.update_and_fetch(px)

    scalars = [DS4PoolingCache(ratio, lookback=lookback) for _ in range(B)]
    for i, sc in enumerate(scalars):
        _run_pool(sc, pre_kv[i], pre_g[i], 0)
    bc = DS4BatchPoolingCache.merge(scalars)

    # Verify update on batch, then two sequential uneven trims.
    _run_pool(bc, ver_kv, ver_g, mx.array(pre_lens, dtype=mx.int32))
    assert bc._can_trim_rows(rej1)
    assert bc.trim_rows(rej1) == rej1
    assert bc._can_trim_rows(rej2)
    assert bc.trim_rows(rej2) == rej2

    # Compare against fresh scalars fed only the final kept prefix.
    for i in range(B):
        kept = ver_len - rej1[i] - rej2[i]
        ref = DS4PoolingCache(ratio, lookback=lookback)
        _run_pool(ref, pre_kv[i], pre_g[i], 0)
        if kept > 0:
            _run_pool(ref, ver_kv[i : i + 1, :kept], ver_g[i : i + 1, :kept], pre_lens[i])
        ext = bc.extract(i)
        assert ext.size() == ref.size()
        assert ext.remainder == ref.remainder
        if ref.size() > 0:
            mx.eval(ext.pooled, ref.pooled)
            assert float(mx.abs(ext.pooled - ref.pooled).max().item()) < 1e-5
        if ref.remainder > 0:
            mx.eval(ext.buf_kv, ref.buf_kv)
            assert float(mx.abs(
                ext.buf_kv[:, :ref.remainder] - ref.buf_kv[:, :ref.remainder]
            ).max().item()) < 1e-5


@pytest.mark.parametrize("pre_lens", [(4, 3), (7, 5), (12, 10)])
def test_batch_rotating_kv_trim_rows_matches_b1(pre_lens):
    """BatchRotatingKVCache.trim_rows preserves every row's full sliding window
    (before fill, across wrap, and after wrap) and supports repeatable trims."""
    from gmlx.cache.kv_cache import (
        BatchRotatingKVCache,
        RotatingKVCache,
        set_undo_armed,
    )

    mx.random.seed(71 + pre_lens[0])
    W, H, D = 8, 1, 6
    ver_len = 4
    rej1 = [0, 2]
    rej2 = [1, 1]

    pre_k = [mx.random.normal((1, H, n, D)) for n in pre_lens]
    pre_v = [mx.random.normal((1, H, n, D)) for n in pre_lens]
    ver_k = mx.random.normal((2, H, ver_len, D))
    ver_v = mx.random.normal((2, H, ver_len, D))
    follow_k = mx.random.normal((2, H, 1, D))
    follow_v = mx.random.normal((2, H, 1, D))
    q = mx.random.normal((2, H, 1, D))

    sc_pre = [RotatingKVCache(W) for _ in pre_lens]
    for i, sc in enumerate(sc_pre):
        sc.update_and_fetch(pre_k[i], pre_v[i])
    bc = BatchRotatingKVCache.merge(sc_pre)

    set_undo_armed(True)
    try:
        bc.update_and_fetch(ver_k, ver_v)
    finally:
        set_undo_armed(False)
    assert bc._can_trim_rows(rej1)
    assert bc.trim_rows(rej1) == rej1
    assert bc._can_trim_rows(rej2)
    assert bc.trim_rows(rej2) == rej2

    b_mask = bc.make_mask(1, window_size=W, return_array=True)
    bk, bv = bc.update_and_fetch(follow_k, follow_v)
    out_b = mx.fast.scaled_dot_product_attention(q, bk, bv, scale=D**-0.5, mask=b_mask)

    for i in range(2):
        kept = ver_len - rej1[i] - rej2[i]
        ref = RotatingKVCache(W)
        ref.update_and_fetch(pre_k[i], pre_v[i])
        if kept > 0:
            ref.update_and_fetch(ver_k[i : i + 1, :, :kept], ver_v[i : i + 1, :, :kept])
        assert int(bc.offset[i].item()) == ref.offset + 1
        r_mask = ref.make_mask(1, window_size=W, return_array=True)
        rk, rv = ref.update_and_fetch(follow_k[i : i + 1], follow_v[i : i + 1])
        out_r = mx.fast.scaled_dot_product_attention(
            q[i : i + 1], rk, rv, scale=D**-0.5, mask=r_mask
        )
        mx.eval(out_b, out_r)
        assert float(mx.abs(out_b[i : i + 1] - out_r).max().item()) < 1e-5


def test_buffered_rotating_merge_after_compaction():
    """Merging a BufferedRotatingKVCache after compaction must keep its live
    temporal window rather than trailing unused buffer slack."""
    from gmlx.cache.kv_cache import BatchRotatingKVCache, BufferedRotatingKVCache

    mx.random.seed(81)
    W, H, D = 8, 1, 4
    c = BufferedRotatingKVCache(max_size=W, buffer_size=4)
    all_k = mx.random.normal((1, H, 18, D))
    all_v = mx.random.normal((1, H, 18, D))
    for t in range(18):
        c.update_and_fetch(all_k[:, :, t : t + 1], all_v[:, :, t : t + 1])
    assert c.offset == 18 and c._idx < c.keys.shape[2]
    bc = BatchRotatingKVCache.merge([c])
    mx.eval(bc.keys, all_k)
    assert float(mx.abs(bc.keys - all_k[:, :, -W:]).max().item()) == 0.0


def test_v41_batched_left_padded_prefill_matches_b1():
    """Batched ragged left-padded cold prefill on DeepseekV41Model (with Engram,
    pooling, and sliding windows) matches independent B=1 prefills + decode."""
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.cache.kv_cache import CacheList

    mx.random.seed(83)
    args = _target_args()
    # Include Engram layers so ArraysCache left_padding + EngramHash are exercised.
    args.engram_layer_ids = [1]
    args.engram_table_rows = [64]
    args.engram_max_ngram_size = 4
    args.engram_n_heads = 2
    args.engram_head_dim = 16
    args.engram_pad_id = 2
    args.engram_multipliers = [3, 5, 7, 11]
    args.engram_primes = [7, 11, 13, 17, 19, 23]
    args.engram_offsets = [0, 7, 18, 31, 48, 67]
    args.engram_token_map = list(range(args.vocab_size))
    args.engram_table_rows = [128]
    args.__post_init__()

    model = _randomize(DeepseekV41SpecLM(args))
    model.eval()

    seqs = [
        [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43],
        [5, 9, 13, 17, 21, 25, 29],
        [4, 8],  # shorter than context_len=3: tests pad_id vs DEAD in slot[0]
    ]
    max_l = max(len(s) for s in seqs)
    lp = [max_l - len(s) for s in seqs]
    batch_ids = mx.array([[0] * p + s for p, s in zip(lp, seqs)], dtype=mx.int32)
    follow = mx.array([[6], [10], [14]], dtype=mx.int32)

    # Multi-chunk batched prefill (chunks 4, 4, 3) then 1 decode step.
    b_cache = ar._make_cache(model, lp)
    pos = 0
    for cl in (4, 4, 3):
        b_out = model(batch_ids[:, pos : pos + cl], cache=b_cache)
        pos += cl
    for c in b_cache:
        for leaf in getattr(c, "caches", None) or (c,):
            if hasattr(leaf, "finalize"):
                leaf.finalize()
    b_slot = model.model._history_slot(b_cache, CacheList)
    b_hist = mx.array(b_slot[0])
    b_dec = model(follow, cache=b_cache).logits

    for i, s in enumerate(seqs):
        s_cache = model.make_cache()
        s_ids = mx.array([s], dtype=mx.int32)
        s_out = model(s_ids, cache=s_cache)
        s_slot = model.model._history_slot(s_cache, CacheList)
        s_hist = mx.array(s_slot[0])
        s_dec = model(follow[i : i + 1], cache=s_cache).logits
        mx.eval(b_out.logits, s_out.logits, b_dec, s_dec, b_hist, s_hist)
        assert b_hist[i : i + 1].tolist() == s_hist.tolist()
        assert float(mx.abs(b_out.logits[i : i + 1, -1:] - s_out.logits[:, -1:]).max().item()) < 5e-4
        assert float(mx.abs(b_dec[i : i + 1] - s_dec).max().item()) < 5e-4

    # Also verify EngramHash with simultaneous image_mask and left_pad_mask.
    im = mx.zeros_like(batch_ids, dtype=mx.bool_)
    im[0, 1] = True
    b_cache2 = ar._make_cache(model, lp)
    b_out2 = model(batch_ids, cache=b_cache2, image_mask=im)
    b_hist2 = model.model._history_slot(b_cache2, CacheList)[0]
    s_cache2 = model.make_cache()
    s_out2 = model(
        mx.array([seqs[2]], dtype=mx.int32),
        cache=s_cache2,
        image_mask=mx.zeros((1, len(seqs[2])), dtype=mx.bool_),
    )
    s_hist2 = model.model._history_slot(s_cache2, CacheList)[0]
    mx.eval(b_out2.logits, s_out2.logits, b_hist2, s_hist2)
    assert b_hist2[2:3].tolist() == s_hist2.tolist()
    assert float(mx.abs(b_out2.logits[2:3, -1:] - s_out2.logits[:, -1:]).max().item()) < 5e-4


def test_dspark_batched_inject_draft_uneven_rollback_and_filter():
    """DeepseekV41DSparkDrafter + DeepseekV41SpecLM batched lifecycle:
    B=1 start -> inject_rows (different prompt lengths) -> batched draft_block
    matches B=1 -> uneven rollback_speculative_cache + accept_verified_tokens_batch
    -> follow-up logits match B=1 -> filter_batch back to B=1 -> row_context_*."""
    from gmlx.cache.kv_cache import BatchRotatingKVCache
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache
    from gmlx.spec.speculative import _join_injected_caches

    mx.random.seed(97)
    args = _target_args()
    args.sliding_window = 8
    target = _randomize(DeepseekV41SpecLM(args))
    target._dspark_capture = (4, 5)
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    target.eval()
    drafter.eval()
    drafter._confidence_tau = 0.0

    # Non-zero left_padding must be rejected (keeps_rows_apart).
    with pytest.raises(NotImplementedError):
        drafter.reset(target, left_padding=[0, 2])
    # Zero left_padding initializes batched ring caches.
    drafter.reset(target, left_padding=[0, 0])
    assert drafter._is_batched() and drafter._cache[0].batch_size == 2

    p0 = mx.array([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]], dtype=mx.int32)
    p1 = mx.array([[5, 9, 13, 17, 21]], dtype=mx.int32)
    b0 = mx.array([[41]], dtype=mx.int32)
    b1 = mx.array([[43]], dtype=mx.int32)

    # Row 0 prefills at B=1, row 1 joins via inject_rows.
    c0 = target.make_cache()
    out0 = target(p0, cache=c0, return_hidden=True)
    drafter.reset(target)
    drafter.prefill_from_target_hidden(p0, out0.hidden_states[-1], b0, None, greedy=True)

    c1 = target.make_cache()
    out1 = target(p1, cache=c1, return_hidden=True)
    _join_injected_caches(c0, c1)
    kv_src = args.kv_source_layers[0]
    assert isinstance(c0[kv_src].caches[0], BatchRotatingKVCache)
    assert isinstance(c0[kv_src].caches[1], DS4BatchPoolingCache)
    drafter.inject_rows(p1, out1.hidden_states[-1], b1, None, greedy=True)
    assert drafter._is_batched() and drafter._cache[0].batch_size == 2

    # Batched draft_block at B=2 (budget=8 -> block_size=4 -> 3 drafts/row)
    # must match independent B=1 drafts bit-for-bit.
    bonus_b = mx.array([41, 43], dtype=mx.int32)
    draft_b = drafter.draft_block(bonus_b, None, None, 5, None, greedy=True)
    assert draft_b.shape == (2, 3)

    d_ref = []
    for p_i, b_i in ((p0, b0), (p1, b1)):
        ci = target.make_cache()
        oi = target(p_i, cache=ci, return_hidden=True)
        drafter_s = DeepseekV41DSparkDrafter(_drafter_cfg(args))
        drafter_s.update(drafter.parameters())
        drafter_s.eval()
        drafter_s._confidence_tau = 0.0
        drafter_s.reset(target)
        drafter_s.prefill_from_target_hidden(p_i, oi.hidden_states[-1], b_i, None, greedy=True)
        di = drafter_s.draft_block(b_i, None, None, 4, None, greedy=True)
        d_ref.append((di, ci, drafter_s))
    mx.eval(draft_b, d_ref[0][0], d_ref[1][0])
    assert draft_b[0].tolist() == d_ref[0][0][0].tolist()
    assert draft_b[1].tolist() == d_ref[1][0][0].tolist()

    # Verify block [bonus, d0, d1, d2] (L=4), then uneven rollback:
    # row 0 accepts 2 (keeps 3), row 1 accepts 0 (keeps 1).
    ver_in = mx.concatenate([bonus_b[:, None], draft_b], axis=1)
    vh_b, _, sink_b = target.speculative_verify_hidden(ver_in, c0)
    acc = [2, 0]
    target.rollback_speculative_cache(c0, sink_b, acc, block_size=4)
    drafter.accept_verified_tokens_batch(
        vh_b, draft_b, acc, [[1, 2, 3], [4]], None, greedy=True
    )

    # Next step on both target AND drafter must match independent B=1 runs!
    next_b = mx.array([[12], [18]], dtype=mx.int32)
    next_logits_b = target(next_b, cache=c0).logits
    next_draft_b = drafter.draft_block(next_b[:, 0], None, None, 4, None, greedy=True)

    for r, (di, ci, dr_s) in enumerate(d_ref):
        vi = ver_in[r : r + 1]
        vhi, _, sinki = target.speculative_verify_hidden(vi, ci)
        target.rollback_speculative_cache(ci, sinki, acc[r], block_size=4)
        dr_s.accept_verified_tokens(vhi, di, acc[r], [0], None, greedy=True)
        nli = target(next_b[r : r + 1], cache=ci).logits
        ndi = dr_s.draft_block(next_b[r : r + 1], None, None, 4, None, greedy=True)
        mx.eval(next_logits_b, nli, next_draft_b, ndi)
        assert float(mx.abs(next_logits_b[r : r + 1] - nli).max().item()) < 5e-4
        assert next_draft_b[r].tolist() == ndi[0].tolist()

    # filter_batch back to B=1 unwraps to scalar ring caches.
    drafter.filter_batch([1])
    assert not drafter._is_batched()
    d_after_filter = drafter.draft_block(next_b[1:2], None, None, 4, None, greedy=True)
    mx.eval(d_after_filter)
    assert d_after_filter[0].tolist() == next_draft_b[1].tolist()

    # row_context_open / state / ingest / extend / adopt smoke parity.
    ctx = drafter.row_context_open(p0, out0.hidden_states[-1], b0)
    assert len(drafter.row_context_state(ctx)) == len(drafter.stages)
    drafter.row_context_ingest(ctx, vh_b[0:1], [1], 0)
    drafter.row_context_extend(ctx, None, greedy=True)
    assert drafter._is_batched() and drafter._cache[0].batch_size == 2
    drafter.row_context_adopt(ctx, None, greedy=True)
    assert not drafter._is_batched()

    # Empty accepted list is a safe no-op; 1-row inject/extend from empty unwraps.
    drafter.accept_verified_tokens_batch(vh_b, None, [], [], None)
    drafter._cache = []
    drafter.inject_rows(p0, out0.hidden_states[-1], b0, None)
    assert not drafter._is_batched()
    drafter._cache = []
    drafter.row_context_extend(ctx, None, greedy=True)
    assert not drafter._is_batched()


def test_ds4_batch_pooling_trim_to_zero_then_extend_and_complete():
    """Rolling DS4BatchPoolingCache back to 0 pools clears stale _buf before extend."""
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    mx.random.seed(131)
    ratio, D1, D2 = 4, 8, 4
    sc = [DS4PoolingCache(ratio, lookback=False) for _ in range(2)]
    bc = DS4BatchPoolingCache.merge(sc)
    # Complete exactly 1 pool on both rows, then trim_rows back to 0 pools.
    kv = mx.random.normal((2, 4, D1))
    g = mx.random.normal((2, 4, D2))
    r_kv, _, _ = bc.accumulate_windows(kv, g, mx.array([0, 0], dtype=mx.int32))
    bc.update_and_fetch(r_kv.reshape(2, 1, ratio, D1).mean(axis=2))
    assert bc.size() == 1
    assert bc.trim_rows([4, 4]) == [4, 4]
    assert bc.pooled is None

    # Extend with an empty 1-row batch cache, then complete a window for all 3 rows.
    other = DS4BatchPoolingCache.merge([DS4PoolingCache(ratio, lookback=False)])
    bc.extend(other)
    assert len(bc.remainder) == 3
    kv3 = mx.random.normal((3, 4, D1))
    g3 = mx.random.normal((3, 4, D2))
    r_kv3, _, _ = bc.accumulate_windows(kv3, g3, mx.array([0, 0, 0], dtype=mx.int32))
    p3 = bc.update_and_fetch(r_kv3.reshape(3, 1, ratio, D1).mean(axis=2))
    mx.eval(p3)
    assert p3.shape == (3, 1, D1)


def test_batch_rotating_kv_non_undo_offset_guard_and_zero_width_v():
    """Non-undo trim_rows declines trims past a left-padded row's offset and
    handles zero-width values (MLA/DS4.1)."""
    from gmlx.cache.kv_cache import BatchRotatingKVCache

    bc = BatchRotatingKVCache(max_size=16, left_padding=[3, 0])
    k = mx.random.normal((2, 1, 5, 6))
    v = mx.zeros((2, 1, 5, 0), dtype=k.dtype)
    bc.update_and_fetch(k, v)
    # Row 0 has offset 2 (5 - 3), row 1 has offset 5; trimming 3 from row 0 must fail
    # on both ragged and uniform trim_rows calls.
    assert bc._can_trim_rows([3, 1]) is False
    assert bc.trim_rows([3, 1]) == [0, 0]
    assert bc._can_trim_rows([3, 3]) is False
    assert bc.trim_rows([3, 3]) == [0, 0]
    assert bc._can_trim_rows([2, 1]) is True
    assert bc.trim_rows([2, 1]) == [2, 1]
    mx.eval(bc.keys, bc.values)
    assert bc.values.shape == (2, 1, 4, 0)
    assert bc.offset.tolist() == [0, 4]

    # Once past max_size without an armed undo, uniform trim_rows refuses cleanly.
    bc_rot = BatchRotatingKVCache(max_size=4, left_padding=[0, 0])
    bc_rot.update_and_fetch(
        mx.random.normal((2, 1, 5, 6)), mx.zeros((2, 1, 5, 0))
    )
    assert bc_rot._can_trim_rows([1, 1]) is False
    assert bc_rot.trim_rows([1, 1]) == [0, 0]


def test_dspark_quant_head_patch_preserves_stage_records(monkeypatch):
    """_patch_draft_head_quantized caches the quantized callable so reset(target)
    retains compiled DSpark stage records while bind(other) still invalidates."""
    import mlx.nn as nn

    from gmlx._vendor.mlx_lm.models.deepseek_v3 import MultiLinear
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear
    from gmlx.models.deepseek_v41 import records
    from gmlx.spec.mtp_load import _patch_draft_head_quantized

    kq = pytest.importorskip("mlx_kquant")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    if not hasattr(kq, "fuse_graph"):
        pytest.skip("fuse_graph required")

    mx.random.seed(137)
    t_args = _target_args(
        hidden_size=1024,
        moe_intermediate_size=256,
        head_dim=512,
        q_lora_rank=256,
        qk_rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        n_routed_experts=8,
        index_n_heads=4,
        index_head_dim=128,
        num_hidden_layers=3,
        compress_ratios=[0, 0, 2],
        kv_source_layers=[2],
        index_key_layers=[2],
        index_source_layers=[2],
        engram_layer_ids=[1],
        engram_table_rows=[_TABLE_ROWS],
        engram_multipliers=[3, 5, 7, 11],
        engram_primes=[7] * 6,
        engram_offsets=[0, 7, 14, 21, 28, 35],
    )
    target = _randomize(DeepseekV41SpecLM(t_args))
    target._dspark_capture = (1, 2)
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(t_args)))
    for mod in (target, drafter):
        for _, m in mod.named_modules():
            if isinstance(m, (nn.Linear, nn.RMSNorm, nn.Embedding, MultiLinear, SwitchLinear)):
                m.update({k: v.astype(mx.bfloat16) for k, v in m.items() if isinstance(v, mx.array)})
    mx.eval(target.parameters(), drafter.parameters())
    target.eval()
    drafter.eval()

    monkeypatch.setenv("GMLX_DRAFT_HEAD", "q8")
    monkeypatch.setenv("GMLX_DSPARK_CONF", "0")
    _patch_draft_head_quantized(drafter, "_lm_head_fn")
    monkeypatch.setattr(records, "DIRECT_ONLY", [True])
    monkeypatch.setattr(records, "_ON", [True])
    records.invalidate()

    prompt = mx.array([[3, 7, 11, 15]], dtype=mx.int32)
    out = target(prompt, cache=target.make_cache(), return_hidden=True)
    hid = out.hidden_states[-1]
    bonus = mx.argmax(out.logits[:, -1:], axis=-1).astype(mx.int32)
    drafter.reset(target)
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)
    for _ in range(3):
        mx.eval(drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True))
    st = vars(drafter).get("_stage_records")
    assert st is not None
    head_fn = drafter._lm_head_fn

    drafter.reset(target)
    assert drafter._lm_head_fn is head_fn
    assert vars(drafter).get("_stage_records") is st
    drafter.prefill_from_target_hidden(prompt, hid, bonus, None, greedy=True)
    mx.eval(drafter.draft_block(bonus, hid[:, -1:], None, 5, None, greedy=True))
    assert vars(drafter).get("_stage_records") is st

    other = _randomize(DeepseekV41SpecLM(t_args))
    drafter.bind(other)
    assert vars(drafter).get("_stage_records") is None


@pytest.mark.parametrize("B", [2, 3, 4])
def test_fused_markov_argmax_batch_matches_reference(B):
    """Batched fused Markov argmax kernel matches float32 dense reference across
    regular, tie-breaking, sentinel, and multi-stride V, and guards bad shapes."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required for batched fused Markov kernel")
    from gmlx.models.deepseek_v41.dspark import _fused_markov_argmax_batch

    mx.random.seed(123 + B)
    for V in (1029, 24576):
        w2 = (mx.random.normal((V, 256)) * 0.2).astype(mx.bfloat16)
        base = (mx.random.normal((B, V)) * 1.5).astype(mx.bfloat16)
        m = (mx.random.normal((B, 256)) * 0.5).astype(mx.bfloat16)
        mx.eval(w2, base, m)

        got = _fused_markov_argmax_batch(w2, base, m)
        ref_logits = (
            base.astype(mx.float32)
            + m.astype(mx.float32) @ w2.astype(mx.float32).T
        )
        ref = mx.argmax(ref_logits, axis=-1, keepdims=True).astype(mx.int32)
        mx.eval(got, ref)
        assert got.shape == (B, 1)
        assert got.tolist() == ref.tolist()

    # Exact ties pick the lowest index; all -inf falls back to index 0.
    w_zero = mx.zeros((64, 256), dtype=mx.bfloat16)
    m_zero = mx.zeros((B, 256), dtype=mx.bfloat16)
    base_tie = mx.zeros((B, 64), dtype=mx.bfloat16)
    base_tie[:, 7] = 5.0
    base_tie[:, 39] = 5.0
    got_tie = _fused_markov_argmax_batch(w_zero, base_tie, m_zero)
    mx.eval(got_tie)
    assert got_tie.tolist() == [[7]] * B

    base_ninf = mx.full((B, 64), -mx.inf, dtype=mx.bfloat16)
    got_ninf = _fused_markov_argmax_batch(w_zero, base_ninf, m_zero)
    mx.eval(got_ninf)
    assert got_ninf.tolist() == [[0]] * B

    if B == 2:
        for bad_b in (1, 5):
            with pytest.raises(ValueError, match="2 <= B <= 4"):
                _fused_markov_argmax_batch(
                    w_zero,
                    mx.zeros((bad_b, 64), dtype=mx.bfloat16),
                    mx.zeros((bad_b, 256), dtype=mx.bfloat16),
                )
        with pytest.raises(ValueError, match="V >= 1"):
            _fused_markov_argmax_batch(
                mx.zeros((0, 256), dtype=mx.bfloat16),
                mx.zeros((2, 0), dtype=mx.bfloat16),
                m_zero,
            )


@pytest.mark.parametrize("B", [2, 3, 4])
def test_fused_markov_topk_draw_batch_matches_reference(B):
    """Batched fused Markov top-k draw kernel matches float32 dense _pq_probs
    across multi-stride V and exact ties, and guards invalid B/K/V."""
    import numpy as np

    from gmlx.models.deepseek_v41.dspark import _fused_markov_topk_draw_batch
    from gmlx.spec.speculative import _pq_probs

    mx.random.seed(211 + B)
    for V, top_k, temp, top_p, min_p in (
        (1029, 20, 0.85, 0.95, 0.0),
        (24576, 64, 1.0, 0.9, 0.02),
    ):
        w2 = (mx.random.normal((V, 256)) * 0.2).astype(mx.bfloat16)
        base = (mx.random.normal((B, V)) * 2.0).astype(mx.bfloat16)
        m = (mx.random.normal((B, 256)) * 0.5).astype(mx.bfloat16)
        cfg = mx.array([temp, top_p, min_p], dtype=mx.float32)
        u = mx.random.uniform(shape=(B,), dtype=mx.float32)
        mx.eval(w2, base, m, cfg, u)

        toks, out_qc, out_i, out_v, out_lse = _fused_markov_topk_draw_batch(
            w2, base, m, top_k, cfg, u
        )
        ref_logits = (
            base.astype(mx.float32)
            + m.astype(mx.float32) @ w2.astype(mx.float32).T
        )
        ref_q = np.array(_pq_probs(ref_logits, temp, top_k, top_p, min_p=min_p))
        ref_lse = np.array(mx.logsumexp(ref_logits, axis=-1, keepdims=True))
        mx.eval(toks, out_qc, out_i, out_v, out_lse)
        assert toks.shape == (B, 1)
        assert out_qc.shape == (B, top_k)
        assert out_i.shape == (B, top_k)
        np.testing.assert_allclose(np.array(out_lse), ref_lse, atol=2e-3)
        for b in range(B):
            dense = np.zeros(V, dtype=np.float32)
            idx_b = np.array(out_i[b])
            qc_b = np.array(out_qc[b])
            dense[idx_b] = qc_b
            np.testing.assert_allclose(dense, ref_q[b], atol=2e-4)
            t = int(toks[b, 0].item())
            assert ref_q[b, t] > 0.0

    # Adversarial all-tie case hits the 4-pass radix fallback cleanly.
    w_zero = mx.zeros((128, 256), dtype=mx.bfloat16)
    m_zero = mx.zeros((B, 256), dtype=mx.bfloat16)
    base_tie = mx.full((B, 128), 3.0, dtype=mx.bfloat16)
    cfg_tie = mx.array([1.0, 1.0, 0.0], dtype=mx.float32)
    u_tie = mx.full((B,), 0.25, dtype=mx.float32)
    toks_tie, qc_tie, i_tie, _, _ = _fused_markov_topk_draw_batch(
        w_zero, base_tie, m_zero, 16, cfg_tie, u_tie
    )
    mx.eval(toks_tie, qc_tie, i_tie)
    for b in range(B):
        assert np.array(i_tie[b]).tolist() == list(range(16))
        np.testing.assert_allclose(np.array(qc_tie[b]), np.full(16, 1.0 / 16.0), atol=1e-5)

    if B == 2:
        with pytest.raises(ValueError, match="2 <= B <= 4"):
            _fused_markov_topk_draw_batch(
                w_zero,
                mx.zeros((1, 128), dtype=mx.bfloat16),
                mx.zeros((1, 256), dtype=mx.bfloat16),
                16,
                cfg_tie,
                mx.zeros((1,), dtype=mx.float32),
            )


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("zero_payload", [True, False])
def test_ds4_batch_pooling_trim_rows_fast_paths_match_scalar(ratio, zero_payload):
    """Vectorized DS4BatchPoolingCache.trim_rows (ratio=1, ratio=2, zero-width
    idx_pool) matches per-row scalar DS4PoolingCache.trim on ragged rollbacks."""
    import numpy as np

    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    mx.random.seed(307 + ratio * 10 + int(zero_payload))
    D1 = 0 if zero_payload else 8
    D2 = 0 if zero_payload else 4
    lens = [15, 11]
    max_len = max(lens)
    lp = [max_len - n for n in lens]
    seqs_kv = [mx.random.normal((1, n, D1), dtype=mx.float32) for n in lens]
    seqs_g = [mx.random.normal((1, n, D2), dtype=mx.float32) for n in lens]
    pad_kv = mx.concatenate(
        [mx.concatenate([mx.zeros((1, p, D1)), s], axis=1) if p else s for p, s in zip(lp, seqs_kv)],
        axis=0,
    )
    pad_g = mx.concatenate(
        [mx.concatenate([mx.zeros((1, p, D2)), s], axis=1) if p else s for p, s in zip(lp, seqs_g)],
        axis=0,
    )
    bc = DS4BatchPoolingCache(ratio, lookback=False, left_padding=lp)
    scalars = [DS4PoolingCache(ratio, lookback=False) for _ in lens]

    def _feed(cache, kv, g, off):
        r_kv, _, _ = cache.accumulate_windows(kv, g, off)
        if r_kv.shape[1] > 0:
            n_win = r_kv.shape[1] // ratio
            px = r_kv.reshape(kv.shape[0], n_win, ratio, D1).mean(axis=2)
            cache.update_and_fetch(px)

    _feed(bc, pad_kv, pad_g, mx.array([-p for p in lp], dtype=mx.int32))
    for sc, kv, g in zip(scalars, seqs_kv, seqs_g):
        _feed(sc, kv, g, 0)

    # Append 4 verify tokens (stashing undo), then ragged trim [3, 1], then [1, 2].
    for step_l, trims in ((4, [3, 1]), (2, [1, 2])):
        step_kv = mx.random.normal((2, step_l, D1), dtype=mx.float32)
        step_g = mx.random.normal((2, step_l, D2), dtype=mx.float32)
        bc._arm_mtp_undo = True
        _feed(bc, step_kv, step_g, mx.array(bc._processed, dtype=mx.int32))
        for i, sc in enumerate(scalars):
            sc._arm_mtp_undo = True
            sc_proc = sc.size() * ratio + sc.remainder
            _feed(sc, step_kv[i : i + 1], step_g[i : i + 1], sc_proc)
        got_t = bc.trim_rows(trims)
        ref_t = [sc.trim(n) for sc, n in zip(scalars, trims)]
        assert got_t == ref_t
        assert bc._processed == [sc.size() * ratio + sc.remainder for sc in scalars]
        assert bc.remainder == [sc.remainder for sc in scalars]
        for i, sc in enumerate(scalars):
            ex = bc.extract(i)
            assert ex.size() == sc.size()
            assert ex.remainder == sc.remainder
            if sc.size() > 0 and D1 > 0:
                np.testing.assert_allclose(
                    np.array(ex.pooled), np.array(sc.pooled), atol=1e-5
                )
            if sc.remainder > 0 and D1 > 0:
                np.testing.assert_allclose(
                    np.array(ex.buf_kv[:, : ex.remainder]),
                    np.array(sc.buf_kv[:, : sc.remainder]),
                    atol=1e-5,
                )


def test_batch_rotating_trim_rows_preserves_host_rows(monkeypatch):
    """BatchRotatingKVCache.trim_rows keeps HostRow metadata intact (no GPU
    .tolist() sync) and skips mx.roll on zero-width V."""
    from gmlx.cache.host_rows import _HELD
    from gmlx.cache.kv_cache import BatchRotatingKVCache, set_undo_armed

    mx.random.seed(401)
    bc = BatchRotatingKVCache(max_size=8, left_padding=[2, 0])
    bc.update_and_fetch(
        mx.random.normal((2, 1, 10, 6)), mx.zeros((2, 1, 10, 0))
    )
    held = _HELD.get(bc)
    assert held is not None
    assert held["offset"][0] is bc.__dict__["offset"]
    assert held["left_padding"][0] is bc.__dict__["left_padding"]

    roll_calls = []
    orig_roll = mx.roll

    def spy_roll(x, *a, **k):
        roll_calls.append(tuple(x.shape))
        return orig_roll(x, *a, **k)

    monkeypatch.setattr(mx, "roll", spy_roll)

    # Append 3 verify tokens while armed for undo, then ragged trim [2, 1].
    k_step = mx.random.normal((2, 1, 3, 6))
    v_step = mx.zeros((2, 1, 3, 0))
    set_undo_armed(True)
    try:
        bc.update_and_fetch(k_step, v_step)
    finally:
        set_undo_armed(False)
    assert bc.trim_rows([2, 1]) == [2, 1]
    held = _HELD.get(bc)
    assert held is not None
    assert held["offset"][0] is bc.__dict__["offset"]
    assert held["left_padding"][0] is bc.__dict__["left_padding"]
    assert held["offset"][1] == (9, 12)
    assert held["left_padding"][1] == (-1, -4)
    assert bc.offset.tolist() == [9, 12]
    assert bc.left_padding.tolist() == [-1, -4]
    # Zero-width V must never enter mx.roll.
    assert all(s[-1] != 0 for s in roll_calls)


def test_dspark_owned_server_rounds_batch_stochastic_sampling():
    """End-to-end B=2 owned_server_rounds_batch with greedy_sampling=False
    exercises batched Leviathan stochastic drafting, DraftStash, and rollback."""
    from gmlx._vendor.mlx_lm.sample_utils import make_sampler
    from gmlx.spec.speculative import (
        _join_injected_caches,
        annotate_sampling_params,
        owned_server_rounds_batch,
    )

    mx.random.seed(509)
    args = _target_args()
    args.sliding_window = 8
    target = _randomize(DeepseekV41SpecLM(args))
    target._dspark_capture = (4, 5)
    drafter = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    drafter.mtp_width_cap = 2
    drafter.mtp_width_limit = 0
    drafter.batch_park = False
    target.eval()
    drafter.eval()
    drafter._confidence_tau = 0.0

    p0 = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
    p1 = mx.array([[5, 9, 13, 17, 21, 25]], dtype=mx.int32)
    c0, c1 = target.make_cache(), target.make_cache()
    o0 = target(p0, cache=c0, return_hidden=True)
    o1 = target(p1, cache=c1, return_hidden=True)
    _join_injected_caches(c0, c1)
    hidden = mx.concatenate([o0.hidden_states[-1], o1.hidden_states[-1]], axis=0)
    prompts = mx.concatenate([p0, p1], axis=0)
    first_bonus = mx.array([41, 43], dtype=mx.int32)
    sampler = make_sampler(temp=1.0, top_p=0.95)
    annotate_sampling_params(sampler, temp=1.0, top_p=0.95, top_k=0, min_p=0.0)

    emitted = [[], []]
    for toks_out, _ in owned_server_rounds_batch(
        target,
        drafter,
        c0,
        hidden,
        first_bonus=first_bonus,
        max_tokens=8,
        sampler=sampler,
        shared_kv_states=None,
        prompt_tokens=prompts,
        draft_block_size=4,
        greedy_sampling=False,
    ):
        for r, tok in enumerate(toks_out):
            if tok is not None:
                emitted[r].append(tok)

    assert len(emitted[0]) == 7 and len(emitted[1]) == 7
    assert drafter.accept_lens  # actually ran speculative rounds, not plain fallback


def test_deepseek_v41_ragged_batch_prefill_uses_sparse_prefill_kernel(monkeypatch):
    """Ragged B=3 left-padded batched prefill on DeepSeek-V4.1 passes
    per-row left_padding to kq.sdpa_sparse_prefill on Metal and matches
    solo B=1 prefills on every row."""
    import functools
    import mlx_kquant as kq
    import numpy as np
    from mlx.utils import tree_map
    from gmlx.cache.kv_cache import BatchRotatingKVCache, CacheList
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache
    from gmlx.models.deepseek_v41.model import (
        Model as DS41LM,
        ModelArgs as DS41Args,
    )

    mx.random.seed(613)
    args = DS41Args(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=64,
        o_lora_rank=64,
        o_groups=2,
        qk_rope_head_dim=16,
        head_dim=128,
        index_n_heads=4,
        index_head_dim=32,
        index_topk=8,
        sliding_window=16,
        compress_ratios=[0, 2, 2, 2],
        kv_source_layers=[1],
        index_key_layers=[1],
        index_source_layers=[1],
        hc_mult=2,
        hc_sinkhorn_iters=2,
    )
    model = _randomize(DS41LM(args))
    if mx.metal.is_available() and mx.default_device() == mx.Device(mx.gpu):
        model.update(
            tree_map(
                lambda a: a.astype(mx.bfloat16) if isinstance(a, mx.array) else a,
                model.parameters(),
            )
        )
    model.eval()

    seqs = [
        list(range(1, 37)),  # len 36, lp=0
        list(range(10, 39)),  # len 29, lp=7
        list(range(20, 37)),  # len 17, lp=19
    ]
    max_len = max(len(s) for s in seqs)
    lps = [max_len - len(s) for s in seqs]
    batch_ids = mx.array([[0] * lp + s for lp, s in zip(lps, seqs)], dtype=mx.int32)

    # Solo references
    solo_last = []
    for s in seqs:
        c = model.make_cache()
        out = model(mx.array([s], dtype=mx.int32), cache=c)
        mx.eval(out)
        solo_last.append(np.array(out[0, -1].astype(mx.float32)))

    # Ragged batched cache (left-padded)
    bcache = []
    for i in range(args.num_hidden_layers):
        local = BatchRotatingKVCache(max_size=args.sliding_window, left_padding=lps)
        if i in args.kv_source_layers:
            ratio = args.compress_ratios[i]
            pool = DS4BatchPoolingCache(ratio=ratio, left_padding=lps)
            idx_c = DS4BatchPoolingCache(ratio=ratio, left_padding=lps)
            bcache.append(CacheList(local, pool, idx_c))
        else:
            bcache.append(local)

    lp_calls = []
    orig_prefill = getattr(kq, "sdpa_sparse_prefill", None)
    if orig_prefill is not None:
        @functools.wraps(orig_prefill)
        def _spy(*a, **kw):
            if kw.get("left_padding") is not None:
                lp_calls.append(kw["left_padding"].tolist())
            return orig_prefill(*a, **kw)

        monkeypatch.setattr(kq, "sdpa_sparse_prefill", _spy)

    bout = model(batch_ids, cache=bcache)
    mx.eval(bout)
    for r in range(len(seqs)):
        got = np.array(bout[r, -1].astype(mx.float32))
        diff = float(np.abs(got - solo_last[r]).max())
        assert diff < 0.25, f"row {r} (lp={lps[r]}): max diff {diff}"

    from gmlx.models.deepseek_v4 import model as _v4

    if (
        mx.metal.is_available()
        and mx.default_device() == mx.Device(mx.gpu)
        and _v4._sparse_prefill_ok()
        and _v4._sparse_prefill_takes_left_padding()
    ):
        assert lp_calls, "expected kq.sdpa_sparse_prefill to be called with left_padding"
        assert lp_calls[0] == lps


def test_dspark_live_ring_filters_to_its_row_or_to_none():
    """One row on the live ring: keeping it is a no-op, an empty keep drops
    it into empty batch rings, and a row that joins next opens the batch alone."""
    mx.random.seed(701)
    t_args = _target_args()
    lm = _randomize(DeepseekV41SpecLM(t_args))
    lm._dspark_capture = (4, 5)
    d = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(t_args)))
    d._confidence_tau = 0.0
    d.reset(lm)

    def _packed(length, seed):
        mx.random.seed(seed)
        return mx.random.normal((1, length, t_args.hidden_size * 3)) * 0.1

    ids0 = mx.array([[3, 7, 11, 15, 19, 23, 27, 31, 35]], dtype=mx.int32)
    ids1 = mx.array([[5, 9, 13, 17, 21, 25, 29]], dtype=mx.int32)
    d.prefill_from_target_hidden(ids0, _packed(9, 40), mx.array([[3]]), None, greedy=True)
    ring = list(d._cache)
    assert not d._is_batched()

    d.filter_batch(mx.array([0], dtype=mx.int32))
    assert not d._is_batched() and d._cache == ring

    d.filter_batch(mx.array([], dtype=mx.int32))
    assert d._is_batched() and all(c.batch_size == 0 for c in d._cache)

    d.inject_rows(ids1, _packed(7, 41), mx.array([5], dtype=mx.int32), None)
    assert not d._is_batched() and d._cache[0] is not ring[0]
    out = d.draft_block(
        mx.array([[5]], dtype=mx.int32), None, None, d._native_block_size, None, greedy=True
    )
    assert out.shape == (1, d._native_block_size - 1)


@f32_exact
def test_dspark_lone_row_that_finishes_hands_drafter_to_joining_row():
    """A lone V4.1 DSpark row finishing in the same round a new request is
    queued empties the drafter before inject_rows, and both requests match
    plain greedy decoding."""
    from types import SimpleNamespace
    import gmlx.spec.speculative as spec

    mx.random.seed(702)
    t_args = _target_args()
    lm = _randomize(DeepseekV41SpecLM(t_args))
    lm._dspark_capture = (4, 5)
    d = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(t_args)))
    d._confidence_tau = 0.0
    d.mtp_width_cap = 3
    d.mtp_width_limit = 3

    def _alone(prompt, n_tokens):
        c = lm.make_cache()
        t = int(mx.argmax(lm(mx.array([prompt]), cache=c).logits[0, -1]).item())
        out = [t]
        while len(out) < n_tokens:
            t = int(mx.argmax(lm(mx.array([[t]]), cache=c).logits[0, -1]).item())
            out.append(t)
        return out

    prompts = [[3, 7, 11, 15, 19, 23, 27, 31, 35, 39], [5, 9, 13, 17, 21]]
    budget = (6, 10)
    refs = [_alone(p, n) for p, n in zip(prompts, budget)]

    c0 = lm.make_cache()
    out0 = lm(mx.array([prompts[0]]), cache=c0, return_hidden=True)
    b0 = refs[0][0]
    cache = [layer.merge([layer]) for layer in c0]

    cj = lm.make_cache()
    outj = lm(mx.array([prompts[1]]), cache=cj, return_hidden=True)
    jb = refs[1][0]

    model = SimpleNamespace(language_model=lm)
    hist = [[b0], []]
    gen = spec._owned_decode_rounds_batch(
        model, d, lm, cache, hidden=out0.hidden_states[-1], b=[b0],
        shared_kv=None, seed_tokens=mx.array([prompts[0]]), emitted=[1],
        max_tokens=budget[0], sampler=None, draft_block_size=None,
    )
    for toks, _ in gen:
        for o, t in enumerate(toks):
            if t is not None:
                hist[o].append(int(t))
        if not hist[1] and len(hist[0]) >= budget[0]:
            model._generator_injections = [{
                "uids": [None], "prompt_cache": cj,
                "prompt_tokens": mx.array([prompts[1]]),
                "hidden": outj.hidden_states[-1],
                "first_tokens": mx.array([jb]), "first_tokens_list": [jb],
                "max_tokens": [budget[1]],
            }]
            hist[1].append(jb)
    assert hist[0] == refs[0]
    assert hist[1] == refs[1]


def test_dspark_ring_attends_full_sliding_window_past_wrap():
    """Each DSpark stage ring holds sliding_window + 1 rows so block queries
    attend to all sliding_window main rows (matching llama.cpp n_swa + 1)
    rather than dropping the oldest row to sliding_window - 1."""
    from gmlx.cache.attention import scaled_dot_product_attention

    mx.random.seed(131)
    W = 8
    args = _target_args(sliding_window=W)
    d = _randomize(DeepseekV41DSparkDrafter(_drafter_cfg(args)))
    d.eval()
    caches = d.make_cache()
    assert all(c.max_size == W + 1 for c in caches)
    assert d.hidden_capture_limit == W

    stage = d.stages[0]
    attn = stage.block.attn
    # Append W + 5 main rows so the ring wraps past W.
    main_x = mx.random.normal((1, W + 5, args.hidden_size)) * 0.2
    stage.append_main_rows(main_x, caches[0])
    # Compute reference K for all W + 5 rows and slice the newest W rows.
    x_in = stage.block.attn_norm(main_x)
    kv_full = attn.rope(
        attn.kv_norm(attn.wkv(x_in)).reshape(1, 1, W + 5, attn.head_dim), 0
    )
    ref_ring = kv_full[:, :, -W:, :]

    # Query a 4-token block at offset W + 5.
    bx = mx.random.normal((1, 4, args.hidden_size)) * 0.2
    q, kv_blk = attn.front_dspark(bx, W + 5)
    got = attn.middle_dspark(q, kv_blk, caches[0])
    kv_ref_all = mx.concatenate([ref_ring, kv_blk], axis=2)
    ref_w = scaled_dot_product_attention(
        q, kv_ref_all, kv_ref_all, cache=None, scale=attn.scale,
        mask=None, sinks=attn.attn_sink.astype(q.dtype),
    )
    kv_w_minus_1 = mx.concatenate([ref_ring[:, :, 1:, :], kv_blk], axis=2)
    ref_short = scaled_dot_product_attention(
        q, kv_w_minus_1, kv_w_minus_1, cache=None, scale=attn.scale,
        mask=None, sinks=attn.attn_sink.astype(q.dtype),
    )
    mx.eval(got, ref_w, ref_short)
    diff_w = float(mx.abs(got.astype(mx.float32) - ref_w.astype(mx.float32)).max().item())
    diff_short = float(
        mx.abs(got.astype(mx.float32) - ref_short.astype(mx.float32)).max().item()
    )
    assert diff_w < 1e-4, diff_w
    assert diff_short > 1e-3, diff_short
