"""Regression tests for ``gmlx capture`` across the 5 families whose trunk
loops or recorded paths previously bypassed ``layer.__call__``:

- ``muse_glimmer`` (forward_handoff + records.run on L <= 16)
- ``hy_v4_flash`` (layer.body + records.run with GMLX_HY4_RECORDS=1 on L <= 8)
- ``hy_v4`` (layer.body)
- ``nemochonk`` (inlined trunk loop -> unweighted 3-stream float32 mean)
- ``deepseek_v41`` (records.run + fused_step + _wide_step + tail_step)
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from gmlx.tune.capture import block_outputs, capture_layers, layer_capture


def _run_capture_prompts(model, prompt_list: list[list[int]]) -> list[mx.array]:
    layers = capture_layers(model)
    outs = []
    with layer_capture(layers, positions=1) as rec:
        for ids in prompt_list:
            out = block_outputs(model, ids, rec)
            mx.eval(out)
            assert out.shape[0] == len(layers)
            assert bool(mx.all(mx.isfinite(out)).item())
            outs.append(out)
    return outs


def test_capture_muse_glimmer_short_prompt_replay():
    """Run 3+ short prompts (L <= 16) so muse_glimmer's records.run warm ->
    record -> replay path would trigger if unguarded."""
    from tests.tune import tiny_train_archs as ta

    model, _cfg, _case = ta.build("muse_glimmer")
    model.eval()
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [2, 4, 6, 8]]
    outs = _run_capture_prompts(model, prompts)
    assert len(outs) == 4


def test_capture_hy_v4():
    from tests.tune import tiny_train_archs as ta

    model, _cfg, _case = ta.build("hy_v4")
    model.eval()
    outs = _run_capture_prompts(model, [[1, 2, 3, 4], [4, 3, 2, 1]])
    assert len(outs) == 2


def test_capture_hy_v4_flash_records_enabled_short_prompts(monkeypatch):
    """hy_v4_flash's recorded path is off by default and handles at most 8
    tokens; enable GMLX_HY4_RECORDS=1, prove records.run actually runs
    without capture, and verify capture bypasses it cleanly."""
    import gc
    from gmlx.models.hy_v4_flash import records as hy_rec
    from tests.tune import tiny_train_archs as ta

    if mx.default_device() == mx.gpu:
        from tests.models.test_hy_v4_flash_records import _model as _hy4_flash_rec_model

        gc.collect()
        model = _hy4_flash_rec_model()
        monkeypatch.setattr(hy_rec, "DIRECT_ONLY", [False])
        monkeypatch.setattr(hy_rec, "_BLOCKED", [False])
        monkeypatch.setattr(hy_rec, "_ON", [True])
        monkeypatch.setattr(hy_rec, "_HELD", [0])
        monkeypatch.setattr(hy_rec, "_CHECKED", set())
        monkeypatch.setattr(hy_rec, "STATS", dict.fromkeys(hy_rec.STATS, 0))
        hy_rec.invalidate()

        try:
            # First confirm records.run actually takes over on short prompts when
            # capture is NOT active (warm -> record -> replay).
            for step_ids in ([1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]):
                cache = model.make_cache()
                y = model(mx.array([step_ids], dtype=mx.int32), cache=cache)
                mx.eval(y)
            assert hy_rec.STATS["recorded"] > 0 and hy_rec.STATS["replayed"] > 0, (
                f"hy_v4_flash records.run did not activate without capture: {hy_rec.STATS}"
            )
            replayed_before = hy_rec.STATS["replayed"]

            prompts = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]]
            outs = _run_capture_prompts(model, prompts)
            assert len(outs) == 4
            assert hy_rec.STATS["replayed"] == replayed_before
        finally:
            hy_rec.invalidate()
            gc.collect()
    else:
        monkeypatch.setenv("GMLX_HY4_RECORDS", "1")
        monkeypatch.setattr(hy_rec, "_ON", [None])
        model, _cfg, _case = ta.build("hy_v4_flash")
        model.eval()
        prompts = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]]
        outs = _run_capture_prompts(model, prompts)
        assert len(outs) == 4


def test_capture_nemochonk_unweighted_stream_mean():
    from tests.models.test_nemochonk_model import _randomize_model, _tiny_args
    from gmlx.models.nemochonk.model import Model

    model = Model(_tiny_args())
    _randomize_model(model, seed=13)
    model.eval()
    outs = _run_capture_prompts(model, [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    assert outs[0].shape == (4, 32)
    assert not np.allclose(np.asarray(outs[0]), np.asarray(outs[1]))


def test_capture_deepseek_v41_multiple_lengths_and_width():
    """Exercise deepseek_v41 across short/medium/longer prompts at the wide
    bf16 width where fused_step / _wide_step / records.run engage."""
    if mx.default_device() == mx.gpu:
        from tests.models.test_deepseek_v41_model import _wide_bf16_model

        model = _wide_bf16_model()
        # Confirm the fast fused hyper-connection route is genuinely active at
        # this width when capture is NOT active.
        h_probe = mx.zeros((1, 1, 4, 1024), dtype=mx.bfloat16)
        assert model.model.layers[0].attn_hc.m1_fused_ok(h_probe)
        expected_shape = (len(model.model.layers), 1024)
    else:
        from tests.models.test_deepseek_v41_model import _args, _randomized
        from gmlx.models.deepseek_v41.model import Model

        args = _args(
            hidden_size=256,
            moe_intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            head_dim=32,
            q_lora_rank=32,
            qk_rope_head_dim=8,
            o_groups=2,
            o_lora_rank=16,
            index_n_heads=2,
            index_head_dim=16,
            compress_ratios=[0, 0, 2, 1],
            kv_source_layers=[2],
            index_key_layers=[2],
            index_source_layers=[2, 3],
            engram_layer_ids=[1],
            engram_table_rows=[42],
            engram_n_heads=2,
            engram_head_dim=16,
            engram_multipliers=[3, 5, 7, 11],
            engram_primes=[7] * 6,
            engram_offsets=[0, 7, 14, 21, 28, 35],
        )
        model = _randomized(Model(args))
        mx.eval(model.parameters())
        model.eval()
        expected_shape = (4, 256)

    prompts = [
        [i % 60 + 1 for i in range(6)],    # 6 tokens
        [i % 60 + 1 for i in range(20)],   # 20 tokens
        [i % 60 + 1 for i in range(64)],   # 64 tokens
        [i % 60 + 1 for i in range(6)],    # repeat 6 tokens
    ]
    outs = _run_capture_prompts(model, prompts)
    assert len(outs) == 4
    for out in outs:
        assert out.shape == expected_shape
