# SPDX-License-Identifier: MIT
"""Tests for Part A memory pricing, weight-only split refusal, shared budget
room, transient declarations, measurement-based prompt refusal, and the macOS
GPU wired limit ceiling."""

from __future__ import annotations

from gmlx.memory import policy as _mem_policy
from gmlx.memory import reclaim as _mem_reclaim
import os
from types import SimpleNamespace

import mlx.core as mx
import pytest

from gmlx.cluster import placement
from gmlx.cluster.errors import ClusterNoRoomError
from gmlx.cluster.segment import ClusterSpec
from gmlx.gen import prefill_decay as pd
from gmlx.serve import capacity, governor, mem_preflight, memory, tick_guard

from tests.helpers import _real_apple_gpu

GB = 10**9
GiB = 1 << 30
GPU = pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not _real_apple_gpu(),
    reason="requires real Apple GPU",
)


def _v41_costs(layer_gb: float = 7.4, head_gb: float = 2.0,
               kv_bpt: float = 12_000.0, overhead_bytes: int = 0):
    return placement.LayerCosts(
        weights=tuple([int(layer_gb * GB)] * 40),
        kv=tuple([((None, kv_bpt),)] * 40),
        head_bytes=int(head_gb * GB),
        overhead_bytes=int(overhead_bytes),
    )


V41_SPEC = ClusterSpec(n_layers=40, cuts=(2, 8, 14, 20))


# -- A2: weight-only refusal and fit_ctx reporting ---------------------------


@pytest.mark.parametrize("ctx", [32768, 131072, 262144])
@pytest.mark.parametrize("pinned", [False, True])
def test_v41_macbook_coordinating_splits_at_14(ctx, pinned):
    """V4.1 Q4 (7.4 GB/layer, 40 layers): MacBook (108.2 GB) coordinating and
    Studio (216 GB) following splits at layer 14 across 32k, 131k, and full
    context, pinned or unpinned. When context exceeds room, fit_ctx reports
    the smaller context that fits."""
    costs = _v41_costs(layer_gb=7.4, head_gb=2.0, kv_bpt=64_000.0)
    offers = [
        placement.Offer("macbook", int(108.2 * GB), local=True),
        placement.Offer("studio", int(216.0 * GB)),
    ]
    pins = placement.Pins(("macbook", "studio"), (14,)) if pinned else None
    plan = placement.plan_split(costs, V41_SPEC, offers, ctx=ctx, pins=pins)
    assert plan.kind == placement.KIND_SPLIT
    assert plan.fits is True
    assert plan.nodes == ("macbook", "studio")
    assert plan.cuts == (14,)
    if ctx == 262144:
        assert plan.fit_ctx is not None and 0 < plan.fit_ctx < ctx
        assert any("up to" in r for r in plan.reasons)


def test_v41_185gb_studio_refused_and_overcommit_allows(monkeypatch):
    """When Studio offers only 185.5 GB (below 26 * 7.4 = 192.4 GB), weights
    cannot fit and the refusal names GMLX_OVERCOMMIT=1; setting it allows the
    split."""
    costs = _v41_costs(layer_gb=7.4, head_gb=2.0, kv_bpt=10_000.0)
    offers = [
        placement.Offer("macbook", int(108.2 * GB), local=True),
        placement.Offer("studio", int(185.5 * GB)),
    ]
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    refused = placement.plan_split(costs, V41_SPEC, offers, ctx=32768)
    assert refused.kind == placement.KIND_LOCAL
    assert not refused.fits
    assert "GMLX_OVERCOMMIT=1" in refused.reasons[-1]

    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    allowed = placement.plan_split(costs, V41_SPEC, offers, ctx=32768)
    assert allowed.kind == placement.KIND_SPLIT
    assert allowed.fits is True


def test_weights_fit_one_mac_stays_whole_under_auto():
    """Under auto, a model whose weights fit this Mac stays whole even when
    KV + prefill transient overflow the room at full context."""
    costs = placement.LayerCosts(
        weights=(5 * GB,) * 10,
        kv=(((None, 100_000.0),),) * 10,
        head_bytes=2 * GB,
        overhead_bytes=10 * GB,
    )
    spec = ClusterSpec(n_layers=10, cuts=(2, 5, 8))
    offers = [
        placement.Offer("alpha", 60 * GB, local=True),
        placement.Offer("beta", 120 * GB),
    ]
    plan = placement.plan_split(costs, spec, offers, ctx=131072, policy="auto")
    assert plan.kind == placement.KIND_LOCAL
    assert plan.fits is True
    assert plan.fit_ctx is not None and plan.fit_ctx < 131072


# -- A3: server.budget_gb matches between plan and load ----------------------


def test_budget_gb_matches_plan_and_load(monkeypatch, tmp_path):
    """cli.plan_doc and residency_pool.local_offer_bytes share the exact same
    room cap when server.budget_gb is configured."""
    from gmlx.cluster import cli, pairing
    from gmlx.config import ClusterCfg
    from gmlx.serve.residency import _ResidencyPool

    monkeypatch.setattr(placement, "local_room_bytes",
                        lambda budget=None: min(100 * GB, budget) if budget else 100 * GB)
    seen_offers = []
    orig_plan_priced = placement.plan_priced

    def spy_plan_priced(priced, offers, **kw):
        seen_offers.extend(offers)
        return orig_plan_priced(priced, offers, **kw)

    monkeypatch.setattr(placement, "plan_priced", spy_plan_priced)
    monkeypatch.setattr(
        placement, "price_for",
        lambda *a, **k: placement.Priced(
            {"path": "/m.gguf", "model_type": "llama", "n_layers": 4, "cuts": [1, 2, 3]},
            ClusterSpec(4, (1, 2, 3)),
            placement.LayerCosts(weights=(GB,) * 4, kv=((),) * 4),
            4096, 1,
        ),
    )
    monkeypatch.setattr("gmlx.cluster.profile.load", lambda *a, **k: None)
    monkeypatch.setattr("gmlx.cluster.profile.planner_profile", lambda *a, **k: None)
    home = pairing.ClusterHome(tmp_path)
    budget = 40 * GiB
    cli.plan_doc("m", str(tmp_path / "m.gguf"), None, ClusterCfg(), home,
                 budget_bytes=budget)
    assert seen_offers and seen_offers[0].room_bytes == budget

    pool = _ResidencyPool(None, None, None, budget, ())
    assert pool.local_offer_bytes() == budget


# -- A1 + A4: planning price equals runtime price across models --------------


def _stub_model(cfg: dict):
    return SimpleNamespace(config=SimpleNamespace(**cfg))


@GPU
@pytest.mark.parametrize("model_type, cfg_extra, cache_factory", [
    ("llama", {"head_dim": 128}, lambda: [SimpleNamespace(offset=0)]),
    ("muse_spark", {"head_dim": 64}, lambda: [SimpleNamespace(offset=0)]),
    ("granite_switch", {"hidden_size": 2048, "num_attention_heads": 16},
     lambda: [SimpleNamespace(offset=0)]),
    ("nemotron_h", {"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 128},
     lambda: [SimpleNamespace(offset=0)]),
    ("nemotron_h_transcribe", {"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 128},
     lambda: [SimpleNamespace(offset=0)]),
])
def test_planning_price_matches_runtime_fused_and_stock(monkeypatch, model_type,
                                                        cfg_extra, cache_factory):
    monkeypatch.setattr(pd, "cpu_default_device", lambda: False)
    monkeypatch.setattr(pd, "_body_cap_bytes", lambda: 6e9)
    cfg = {"model_type": model_type, "num_attention_heads": 16, **cfg_extra}
    decl = pd.transient_declaration(cfg)
    model = _stub_model(cfg)
    caches = cache_factory()
    # Fused models take a 1-row batch cache (mask bytes = 2); llama is dense.
    if model_type != "llama":
        from gmlx.cache.kv_cache import BatchKVCache

        caches = [BatchKVCache([0])]
    for ctx in (8192, 32768, 131072, 262144):
        plan_tr = capacity._transient_bytes(
            16, ctx, decl=decl, kv_fp16=True, rows=1, cap=6e9,
            scale_dense_rows=True, hold_at_cap=False)
        rt_tr = pd.score_transient_bytes(
            model, caches, ctx, prefill_rows=1, base_step=2048)
        assert plan_tr == pytest.approx(rt_tr, rel=1e-6)


@GPU
def test_deepseek_v41_and_v4_and_hy4f_and_qwen4_declarations(monkeypatch):
    import gmlx.models.deepseek_v4.model as dsv4
    import gmlx.models.deepseek_v41.model as dsv41
    import gmlx.models.hy_v4_flash.model as hy4f
    import gmlx.models.qwen4_exp.model as q4
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    monkeypatch.setattr(pd, "cpu_default_device", lambda: False)
    monkeypatch.setattr(pd, "_body_cap_bytes", lambda: 6e9)
    monkeypatch.setitem(dsv4._dsa_state, "indexer", True)
    monkeypatch.setitem(dsv4._dsa_state, "window", True)
    monkeypatch.setitem(dsv4._dsa_state, "sparse", True)
    monkeypatch.setitem(dsv4._SPARSE_KERNEL, "on", True)
    monkeypatch.delenv("GMLX_DS41_PREFILL_STEP", raising=False)
    monkeypatch.delenv("GMLX_V4_PREFILL_STEP", raising=False)
    monkeypatch.delenv("GMLX_Q4_PREFILL_STEP", raising=False)

    # deepseek_v41 and deepseek_v41_vl
    for mt in ("deepseek_v41", "deepseek_v41_vl"):
        cfg = {"model_type": mt, "num_attention_heads": 64, "head_dim": 128}
        decl = pd.transient_declaration(cfg)
        assert decl is not None and decl.profile is not None
        model = _stub_model(cfg)
        caches = [SimpleNamespace(caches=[SimpleNamespace(offset=0), DS4PoolingCache(1)])]
        for ctx in (8192, 32768, 131072, 262144):
            plan_tr = capacity._transient_bytes(
                64, ctx, decl=decl, kv_fp16=True, rows=1, cap=6e9,
                hold_at_cap=False)
            idle_tr = pd.score_transient_bytes(model, None, ctx, prefill_rows=1)
            rt_tr = pd.score_transient_bytes(model, caches, ctx, prefill_rows=1)
            assert plan_tr == pytest.approx(idle_tr, rel=1e-6)
            assert plan_tr == pytest.approx(rt_tr, rel=1e-6)
        # 32k V4.1 price is ~0.30 GB, not > 4 GB.
        assert pd.score_transient_bytes(model, None, 32768, prefill_rows=1) < 0.5e9
        # Quantized KV and multi-row prefill keep dense price.
        dense_32k = pd._transient_price(None, 32768, 64, 2048, cap=6e9)
        assert pd.declared_transient_bytes(decl, 64, False, 32768, 1, 6e9, 2048) is None
        assert pd.declared_transient_bytes(decl, 64, True, 32768, 2, 6e9, 2048) is None
        assert capacity._transient_bytes(
            64, 32768, decl=decl, kv_fp16=False, rows=1, cap=6e9,
            hold_at_cap=False) == pytest.approx(dense_32k)
    # Kernels off disarms declaration.
    monkeypatch.setitem(dsv4._SPARSE_KERNEL, "on", False)
    assert pd.transient_declaration({"model_type": "deepseek_v41"}) is None
    monkeypatch.setitem(dsv4._SPARSE_KERNEL, "on", True)

    # deepseek_v4
    v4_cfg = {"model_type": "deepseek_v4", "num_attention_heads": 64, "head_dim": 128}
    v4_decl = pd.transient_declaration(v4_cfg)
    assert v4_decl is not None and v4_decl.profile is not None
    v4_model = _stub_model(v4_cfg)
    v4_caches = [SimpleNamespace(caches=[SimpleNamespace(offset=0), DS4PoolingCache(4)])]
    for ctx in (8192, 32768, 131072, 262144):
        assert capacity._transient_bytes(
            64, ctx, decl=v4_decl, kv_fp16=True, rows=1, cap=6e9,
            hold_at_cap=False) == pytest.approx(
            pd.score_transient_bytes(v4_model, v4_caches, ctx, prefill_rows=1))

    # hy_v4_flash
    hy_cfg = {"model_type": "hy_v4_flash", "num_attention_heads": 32,
              "index_kpool": 4, "index_n_heads": 16}
    hy_decl = pd.transient_declaration(hy_cfg)
    assert hy_decl is not None and hy_decl.profile is not None
    hy_model = _stub_model(hy_cfg)
    for ctx in (8192, 32768, 131072, 262144):
        assert capacity._transient_bytes(
            32, ctx, decl=hy_decl, kv_fp16=True, rows=1, cap=6e9,
            hold_at_cap=False) == pytest.approx(
            pd.score_transient_bytes(hy_model, [SimpleNamespace(offset=0)],
                                     ctx, prefill_rows=1, base_step=2048))

    # qwen4_exp
    if q4._kq_bs_prefill() is not None:
        q4_cfg = {"model_type": "qwen4_exp", "num_attention_heads": 16}
        q4_decl = pd.transient_declaration(q4_cfg)
        assert q4_decl is not None and q4_decl.profile is not None
        assert capacity._transient_bytes(
            16, 131072, decl=q4_decl, kv_fp16=True, rows=1, cap=6e9,
            hold_at_cap=False) == pytest.approx(
            pd.score_transient_bytes(_stub_model(q4_cfg), None, 131072,
                                     prefill_rows=1))
    # Verify import used for module registration.
    assert dsv41 is not None and hy4f is not None


# -- A5: measurement-based prompt refusal ------------------------------------


def test_a5_upfront_refusal_uses_kv_only_and_names_override(monkeypatch):
    """Up-front preflight ignores prefill estimates (even 100x high) and
    max_tokens; refuses only when prompt KV alone exceeds drained room, and
    names GMLX_PREFLIGHT_MEM=0."""
    from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError

    monkeypatch.delenv("GMLX_PREFLIGHT_MEM", raising=False)
    monkeypatch.setattr(_mem_policy, "available_drained_bytes", lambda: 1.0e9)
    monkeypatch.setattr(pd, "score_transient_bytes", lambda *a, **k: 100e9)
    cfg = SimpleNamespace(
        model_type="llama", num_hidden_layers=10, num_attention_heads=8,
        num_key_value_heads=4, head_dim=128, hidden_size=1024,
    )
    rg = SimpleNamespace(
        model=SimpleNamespace(config=cfg),
        _preprocess_request=lambda p: p,
        tokenizer=SimpleNamespace(encode=lambda p: [1] * len(p)),
    )
    # 10k tokens KV (~0.2 GB) << 1 GB room, even with huge max_tokens and 100x transient.
    mem_preflight.preflight_prompt_memory(
        rg, [1] * 10_000, args=SimpleNamespace(max_tokens=500_000))
    # 100k tokens KV (~2.0 GB) > 1 GB room -> refused naming GMLX_PREFLIGHT_MEM=0.
    with pytest.raises(PromptTooLongError) as exc:
        mem_preflight.preflight_prompt_memory(rg, [1] * 100_000)
    assert "GMLX_PREFLIGHT_MEM=0" in str(exc.value)


def test_a5_chunk_guard_does_not_fail_on_100x_estimate_and_shrinks_on_real_pressure(
        monkeypatch):
    """With estimate forced 100x too high and plenty of real free memory,
    the chunk runs (halved to min_step), does not evict on the estimate
    alone, and never fails. When real free memory actually runs out, it
    evicts only the deficit and fails this prompt alone with measured
    numbers."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    evicted = []
    monkeypatch.setattr(
        _mem_policy, "_evict_registered",
        lambda fraction=None, *, want=None, shed=None: evicted.append((fraction, want)) or 0.0,
    )
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (10e9, 100e9))
    monkeypatch.setattr(pd, "_transient_price", lambda *a, **k: 1000e9)
    batch = SimpleNamespace(
        uids=[1], model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[], prefill_step_size=2048,
    )
    # Huge unmeasured estimate alone halves the chunk without evicting or failing.
    step = pd._prefill_chunk_guard(batch, 2048)
    assert step == 256 and evicted == []

    # Real free memory exhausted (<= 0) evicts deficit only and fails this prompt alone.
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (-5e8, 100e9))
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, m: ws)
    with pytest.raises(pd.PrefillMemoryError) as exc:
        pd._prefill_chunk_guard(batch, 2048)
    assert evicted == [(None, pytest.approx(5e8))]
    assert "-0.50 GB" in str(exc.value) and "256-token" in str(exc.value)
    assert exc.value._kq_prefill_fail is True
    assert exc.value._kq_prefill_broken == [1]


def test_a5_tick_guard_retries_follower_e_no_room_with_smaller_chunks_then_fails_alone():
    """Follower E_NO_ROOM during prefill halves the prompt's step cap down to
    GMLX_PREFILL_MIN_STEP, then fails only that prompt when exhausted."""
    failed = []
    tick_guard._row_failed_callbacks.append(lambda uid, info: failed.append((uid, info)))
    try:
        gen = SimpleNamespace(
            _generation_batch=SimpleNamespace(uids=[10]),
            _prompt_batch=SimpleNamespace(uids=[20], prefill_step_size=1024,
                                          _apc_harvest_enabled=True,
                                          _release_apc_meta_blocks=lambda: None,
                                          _apc_meta=[]),
            _unprocessed_sequences=[],
        )
        st = tick_guard._state(gen)
        st.ledger[20] = tick_guard._Row([1, 2, 3], 10, {}, [], None)

        err = ClusterNoRoomError(7, "peer full")
        err._kq_prefill_broken = [20]
        assert tick_guard._rebuild_broken(gen, st, err) is True
        assert st.prefill_step_caps[20] == 512
        assert not failed

        # Push down to min_step (256), then fail permanently on next refusal.
        st.prefill_step_caps[20] = 256
        gen._prompt_batch = SimpleNamespace(uids=[20], prefill_step_size=256,
                                            _apc_harvest_enabled=True,
                                            _release_apc_meta_blocks=lambda: None,
                                            _apc_meta=[])
        err2 = ClusterNoRoomError(7, "peer full at 256")
        err2._kq_prefill_broken = [20]
        assert tick_guard._rebuild_broken(gen, st, err2) is True
        assert len(failed) == 1 and failed[0][0] == 20
        assert "256-token" in failed[0][1]["error"]
    finally:
        tick_guard._row_failed_callbacks.pop()


def test_a5_full_halving_ladder_and_prefill_fail_through_tick_guard(monkeypatch):
    """Follower E_NO_ROOM halves 2048 -> 1024 -> 512 -> 256 -> fail without
    tripping _rebuild_group's rebuild limit, and PrefillMemoryError routes
    through tick_guard.is_memory_error without dropping live decode rows."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    failed = []
    tick_guard._row_failed_callbacks.append(lambda uid, info: failed.append((uid, info)))
    try:
        model = SimpleNamespace(config=SimpleNamespace(num_attention_heads=8))
        gen = SimpleNamespace(
            model=model,
            _generation_batch=SimpleNamespace(uids=[10]),
            _prompt_batch=None,
            _unprocessed_sequences=[],
        )
        st = tick_guard._state(gen)
        st.ledger[20] = tick_guard._Row([1, 2, 3], 10, {}, [], None)
        expected = [1024, 512, 256]
        for cur, nxt in zip([2048, 1024, 512], expected):
            gen._prompt_batch = SimpleNamespace(
                uids=[20], prefill_step_size=cur,
                _apc_harvest_enabled=True,
                _release_apc_meta_blocks=lambda: None, _apc_meta=[])
            err = ClusterNoRoomError(7, f"peer full at {cur}")
            err._kq_prefill_broken = [20]
            assert tick_guard._rebuild_broken(gen, st, err) is True
            assert st.prefill_step_caps[20] == nxt
            assert tick_guard.prefill_step_cap_for(model, [20]) == nxt
            assert not failed
            assert 20 not in st.rebuilt
        gen._prompt_batch = SimpleNamespace(
            uids=[20], prefill_step_size=256,
            _apc_harvest_enabled=True,
            _release_apc_meta_blocks=lambda: None, _apc_meta=[])
        err_last = ClusterNoRoomError(7, "peer full at 256")
        err_last._kq_prefill_broken = [20]
        assert tick_guard._rebuild_broken(gen, st, err_last) is True
        assert len(failed) == 1 and failed[0][0] == 20
        assert tick_guard.prefill_step_cap_for(model, [20]) is None

        # PrefillMemoryError is classified as allocator refusal (not CB fault)
        # and fails only its prompt row while keeping decode rows untouched.
        pm_err = pd.PrefillMemoryError("prompt stopped mid-prefill: -0.50 GB")
        pm_err._kq_prefill_broken = [30]
        pm_err._kq_prefill_fail = True
        assert tick_guard.is_memory_error(pm_err) is True
        assert tick_guard.is_command_buffer_failure(pm_err) is False
        assert tick_guard.is_allocator_refusal(pm_err) is True
        st.ledger[30] = tick_guard._Row([1, 2], 10, {}, [], None)
        gen._prompt_batch = SimpleNamespace(
            uids=[30], prefill_step_size=256,
            _apc_harvest_enabled=True,
            _release_apc_meta_blocks=lambda: None, _apc_meta=[])
        tick_guard._contain(gen, st, pm_err)
        assert failed[-1][0] == 30
        assert gen._generation_batch.uids == [10]

        # _harvest_responses clears model._kq_prefill_step_caps on finish_reason.
        st.ledger[40] = tick_guard._Row([1], 5, {}, [], None)
        st.prefill_step_caps[40] = 512
        model._kq_prefill_step_caps = {40: 512}
        tick_guard._harvest_responses(
            st, [SimpleNamespace(uid=40, token=7, finish_reason="stop")], gen)
        assert 40 not in st.ledger and 40 not in st.prefill_step_caps
        assert 40 not in model._kq_prefill_step_caps
    finally:
        tick_guard._row_failed_callbacks.pop()


def test_a6_stock_macos26_84pct_ws_with_default_limit_has_zero_margin(monkeypatch):
    """On stock macOS 26 (iogpu.wired_limit_mb == 0) Metal can report 84% of
    RAM as working set; ceiling_bytes must still use 0% margin."""
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    mem = 128 * GiB
    ws = int(mem * 0.84)
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 0)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": ws, "memory_size": mem})
    assert capacity.margin(ws, mem) == 0.0
    assert capacity.ceiling_bytes(ws) == pytest.approx(ws)


def test_a2_overcommit_small_peer_pinned_cuts_and_min_overflow(monkeypatch):
    """GMLX_OVERCOMMIT=1 allows a peer smaller than one cut range, pinned
    --cuts without --nodes, and picks minimum-overflow cut 14 (not 20)."""
    costs = _v41_costs(layer_gb=7.4, head_gb=2.0, kv_bpt=10_000.0)
    offers = [
        placement.Offer("macbook", int(108.2 * GB), local=True),
        placement.Offer("studio", int(185.5 * GB)),
    ]
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    unpinned = placement.plan_split(costs, V41_SPEC, offers, ctx=32768)
    assert unpinned.kind == placement.KIND_SPLIT and unpinned.fits
    assert unpinned.cuts == (14,)
    assert any("GMLX_OVERCOMMIT=1" in r for r in unpinned.reasons)

    pinned_cut = placement.plan_split(
        costs, V41_SPEC, offers, ctx=32768,
        pins=placement.Pins((), (14,)))
    assert pinned_cut.kind == placement.KIND_SPLIT and pinned_cut.fits
    assert pinned_cut.cuts == (14,)

    pinned_both = placement.plan_split(
        costs, V41_SPEC, offers, ctx=32768,
        pins=placement.Pins(("macbook", "studio"), (14,)))
    assert pinned_both.kind == placement.KIND_SPLIT and pinned_both.fits
    assert any("GMLX_OVERCOMMIT=1" in r for r in pinned_both.reasons)

    # Peer smaller than the smallest cut range (6 * 7.4 = 44.4 GB) still splits.
    tiny_peer = [
        placement.Offer("macbook", int(108.2 * GB), local=True),
        placement.Offer("studio", int(10.0 * GB)),
    ]
    tiny_plan = placement.plan_split(costs, V41_SPEC, tiny_peer, ctx=32768)
    assert tiny_plan.kind == placement.KIND_SPLIT and tiny_plan.fits


def test_a2_follower_segment_price_and_resize_ignore_kv_estimate():
    """Follower LOAD prices weights alone and segment_kv_bytes updates kv_bytes
    without refusing on an estimate."""
    from gmlx.cluster.host import SegmentSpec
    from gmlx.cluster.segment import Segment
    from gmlx.serve.residency import _ResidencyPool
    from gmlx.serve.residency_types import SEGMENT_KIND

    seg = Segment(start=14, end=40, n_layers=40)
    spec = SegmentSpec(path="/m.gguf", identity="a" * 64, segment=seg,
                       model_type="deepseek_v41", weight_bytes=100 * GB,
                       kv_bytes=500 * GB)
    pool = _ResidencyPool(None, None, None, 120 * GB, ())
    assert pool._price("/m.gguf", SEGMENT_KIND, spec, None) == (100 * GB, 100 * GB)
    entry = pool._new_entry(("k",), "/m.gguf", 100 * GB, None, kind=SEGMENT_KIND,
                            segment=SimpleNamespace(spec=spec, links=1))
    pool._entries[("k",)] = entry
    pool.segment_kv_bytes(entry, 900 * GB)
    assert spec.kv_bytes == 900 * GB
    assert entry.footprint == 100 * GB


def test_a3_default_unconfigured_budget_keeps_full_local_room(monkeypatch):
    """When server.budget_gb is unset (pool._explicit_budget=False),
    local_offer_bytes, peer_offer_bytes, _segment_room, _evict_for_room, and
    book_snapshot all use local_room_bytes() rather than the 0.8x default."""
    from gmlx.serve.residency import _ResidencyPool
    from gmlx.serve.residency_types import SEGMENT_KIND

    monkeypatch.setattr(placement, "local_room_bytes",
                        lambda budget=None: min(100 * GB, budget) if budget else 100 * GB)
    pool = _ResidencyPool(None, None, None, 80 * GB, ())
    pool._explicit_budget = False
    assert pool.local_offer_bytes() == 100 * GB
    assert pool.peer_offer_bytes() == 100 * GB
    with pool._lock:
        pool._segment_room(90 * GB, "/seg.gguf")
        torn: list = []
        assert pool._evict_for_room(90 * GB, model_path="/seg.gguf",
                                    torn=torn, segment=True) is True
    class _FakeSeg:
        def __init__(self):
            self.spec = SimpleNamespace(weight_bytes=10 * GB, kv_bytes=0)
            self.links = 1
            self.stop = lambda: None

    entry = pool._new_entry(("s",), "/seg.gguf", 10 * GB, None,
                            kind=SEGMENT_KIND, segment=_FakeSeg())
    with pool._lock:
        pool._entries[("s",)] = entry
        pool._publish()
    pool._headroom_fn = lambda: None
    pool.book_snapshot(entry, 1, 80 * GB)
    pool._explicit_budget = True
    assert pool.local_offer_bytes() == 80 * GB


def test_a5_measured_kv_bytes_reads_model_rates():
    """mem_preflight._measured_kv_bytes reads rates mirrored onto rg.model."""
    model = SimpleNamespace(
        _kq_admit_kv_rates={"full": {"rate": 1000.0, "window": None}},
    )
    rg = SimpleNamespace(model=model)
    assert mem_preflight._measured_kv_bytes(rg, 1024) == pytest.approx(1024 * 1000.0)


def test_a5_governor_red_fails_prefill_when_no_decode_rows(monkeypatch):
    """Governor red band with no decode rows stops the in-flight prompt batch
    instead of doing nothing."""
    failed = []
    tick_guard._row_failed_callbacks.append(lambda uid, info: failed.append((uid, info)))
    try:
        gen = SimpleNamespace(
            _generation_batch=SimpleNamespace(uids=[]),
            _prompt_batch=SimpleNamespace(uids=[99], _apc_harvest_enabled=True,
                                          _release_apc_meta_blocks=lambda: None,
                                          _apc_meta=[]),
        )
        st = governor._GovState()
        tg_st = tick_guard._state(gen)
        tg_st.ledger[99] = tick_guard._Row([1, 2], 10, {}, [], None)
        assert governor._fail_prefill_batch(gen, st, "governor red: out of memory")
        assert gen._prompt_batch is None
        assert len(failed) == 1 and failed[0][0] == 99
    finally:
        tick_guard._row_failed_callbacks.pop()


def test_a5_32k_v41_prompt_admitted_on_macbook_share(monkeypatch):
    """A 32k V4.1 prompt's KV + declared transient fits comfortably beside
    14 layers of Q4 weights (105.6 GB) on a 108.2 GB MacBook share."""
    import gmlx.models.deepseek_v4.model as dsv4
    import gmlx.models.deepseek_v41.model as dsv41

    monkeypatch.delenv("GMLX_PREFLIGHT_MEM", raising=False)
    monkeypatch.setattr(pd, "cpu_default_device", lambda: False)
    monkeypatch.setitem(dsv4._dsa_state, "indexer", True)
    monkeypatch.setitem(dsv4._SPARSE_KERNEL, "on", True)
    monkeypatch.setattr(_mem_policy, "available_drained_bytes",
                        lambda: (108.2 - 105.6) * GB)
    # 14 layers, ~1 KB/token KV latent (V4.1 MLA compressed) = 0.033 GB at 32k.
    v41_cfg = SimpleNamespace(
        model_type="deepseek_v41", num_hidden_layers=14,
        num_attention_heads=64, head_dim=128,
        kv_lora_rank=512, qk_rope_head_dim=64,
    )
    rg = SimpleNamespace(
        model=SimpleNamespace(config=v41_cfg),
        _preprocess_request=lambda p: p,
        tokenizer=SimpleNamespace(encode=lambda p: [1] * len(p)),
    )
    mem_preflight.preflight_prompt_memory(rg, [1] * 32768)
    assert dsv41 is not None


# -- A6: macOS GPU wired limit ceiling and zero load reserve -----------------


@pytest.mark.parametrize("gib", [16, 32, 64, 128, 256, 512])
def test_a6_default_limit_uses_full_gpu_limit_and_zero_load_reserve(monkeypatch, gib):
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    mem = gib * GiB
    ws = capacity.working_set_for_ram(mem)
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 0)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": ws, "memory_size": mem})
    assert capacity.margin(ws, mem) == 0.0
    assert capacity.ceiling_bytes(ws) == pytest.approx(ws)
    assert memory.admit_reserve_bytes(ws) == 0.0
    assert placement.local_room_bytes() == pytest.approx(ws)


def test_a6_raised_limits_128gb_vs_256gb(monkeypatch):
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)

    import gmlx.memory.ceiling as mem_ceiling

    # 128 GiB at 114688 MB (112 GiB): 16 GiB outside (< 32 GB) -> keeps 5% + reserve.
    mem128 = 128 * GiB
    ws128 = 114688 * (1 << 20)
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 114688)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": ws128, "memory_size": mem128})
    assert capacity.margin() == 0.05
    assert capacity.ceiling_bytes(ws128) == pytest.approx(ws128 * 0.95)
    assert memory.admit_reserve_bytes(ws128) == pytest.approx(0.05 * ws128)

    # 256 GiB at 229376 MB (224 GiB): 32 GiB outside (>= 32 GB) -> 0 margin + 0 load reserve.
    mem256 = 256 * GiB
    ws256 = 229376 * (1 << 20)
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 229376)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": ws256, "memory_size": mem256})
    assert capacity.margin() == 0.0
    assert capacity.ceiling_bytes(ws256) == pytest.approx(ws256)
    assert memory.admit_reserve_bytes(ws256) == 0.0


def test_step_growth_tracks_own_batch_decays_and_tight_keeps_legacy_reserve(
        monkeypatch):
    """Another model allocating 40 GB does not inflate _kq_step_growth_bytes;
    steady-state decode refreshes live cache bytes, uid swaps do not pollute
    the window, spikes decay after 16 quiet ticks, and tight raised limits
    keep the pre-A6 geometry reserve."""
    monkeypatch.delenv("GMLX_ADMIT_RESERVE_GB", raising=False)
    monkeypatch.setattr(_mem_policy, "_read_outside_wired", lambda: None)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (50e9, 100e9))
    monkeypatch.setattr(_mem_policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_apc", lambda gen: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_arena", lambda gen: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_snaps", lambda: None)

    class _FakeCache:
        def __init__(self, bpt: float, offset: int = 10):
            self.bpt = bpt
            self.offset = offset

        def admit_bytes(self):
            return (self.bpt, self.offset, 0.0)

    class _Batch:
        def __init__(self, uids, cache):
            self.uids = uids
            self.prompt_cache = [cache]

        def __len__(self):
            return len(self.uids)

    active = [10e9]
    monkeypatch.setattr(mx, "get_active_memory", lambda: active[0])
    cache = _FakeCache(1e8, offset=10)
    gen = SimpleNamespace(
        _generation_batch=_Batch([1], cache),
        _prompt_batch=None,
        _unprocessed_sequences=[],
        _kq_admit_live_bytes=0.0,
        _kq_admit_max_cache_bytes=0.0,
        _kq_admit_n_caches=1,
        _kq_admit_kv_rates={"KVCache": {"rate": 1000.0, "window": None}},
        _kq_admit_last_projection=None,
    )
    # Seed baseline tick, then simulate an unrelated 40 GB allocation and free.
    governor._governor_tick(gen)
    active[0] = 50e9
    governor._governor_tick(gen)
    active[0] = 10e9
    governor._governor_tick(gen)
    assert getattr(gen, "_kq_step_growth_bytes", 0.0) == 0.0

    # A 1 GB KV growth on the same uids with active growth > 1 MB refreshes
    # live_cache_bytes immediately without repeating update_kv_rates.
    cache.offset = 20
    active[0] = 11e9
    governor._governor_tick(gen)
    assert gen._kq_step_growth_bytes == pytest.approx(1e9)

    # Swapping uid at the same row count does not record a join delta as growth.
    gen._generation_batch.uids = [2]
    cache.offset = 50
    active[0] = 14e9
    governor._governor_tick(gen)
    assert gen._kq_step_growth_bytes == pytest.approx(1e9)

    # Sixteen quiet ticks decay the 1 GB spike back to zero without polling
    # live_cache_bytes on every tick.
    calls = []
    orig_live = _mem_policy.live_cache_bytes
    monkeypatch.setattr(
        _mem_policy, "live_cache_bytes", lambda g: calls.append(1) or orig_live(g)
    )
    for _ in range(16):
        governor._governor_tick(gen)
    assert gen._kq_step_growth_bytes == 0.0
    assert len(calls) == 1

    # Tight raised limits ignore _kq_step_growth_bytes and keep legacy reserve.
    gen._kq_step_growth_bytes = 40e9
    legacy = max(1e9, gen._kq_admit_max_cache_bytes + gen._kq_admit_live_bytes)
    assert memory.admit_reserve_bytes(100e9, gen, tight=True) == pytest.approx(legacy)
    assert memory.admit_reserve_bytes(100e9, gen, tight=False) == pytest.approx(40e9)


def test_governor_does_not_fail_prompt_only_batch_on_estimate(monkeypatch):
    """With no decoding rows, orange_failed and a 24 GB join projection against
    20 GB free must not stop an in-flight prompt, and band recovery still runs.
    Measured headroom <= 0 under the macOS limit shrinks and then stops it."""
    import time

    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setitem(_mem_policy._STATS, "band", "green")
    monkeypatch.setattr(_mem_policy, "_read_outside_wired", lambda: None)
    monkeypatch.setattr(_mem_policy, "_kernel_sample", lambda *a, **k: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_apc", lambda gen: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_arena", lambda gen: None)
    monkeypatch.setattr(_mem_reclaim, "_maybe_register_snaps", lambda: None)
    monkeypatch.setattr(_mem_policy, "_evict_registered", lambda *a, **k: 0.0)
    monkeypatch.setattr(_mem_policy, "_clear_cache", lambda: None)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (20e9, 100e9))
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, m: ws)
    monkeypatch.setattr(_mem_policy, "walk_changed_batch", lambda gen: None)

    pb = SimpleNamespace(uids=[42], prefill_step_size=1024, prompt_cache=[])
    gen = SimpleNamespace(
        _generation_batch=None,
        _prompt_batch=pb,
        _unprocessed_sequences=[],
        _kq_admit_live_bytes=0.0,
        _kq_admit_max_cache_bytes=0.0,
        _kq_admit_n_caches=1,
        _kq_admit_kv_rates={"KVCache": {"rate": 1000.0, "window": None}},
        _kq_admit_last_projection=(time.perf_counter(), 24e9, (42,)),
    )
    st = governor._state(gen)
    st.orange_failed = True
    st.band = governor.RED
    st.band_entered = 0.0
    failed = []
    monkeypatch.setattr(_mem_policy, "_fail_prefill_batch",
                        lambda g, s, why: failed.append(why) or True)

    governor._governor_tick(gen)
    assert failed == []
    assert gen._prompt_batch is pb
    assert st.orange_failed is False
    # Fell through to yellow maintenance rather than returning early in RED.
    assert st.band == governor.YELLOW

    # With stale orange_failed cleared and no oversized join, green recovery runs.
    gen._kq_admit_last_projection = None
    st.orange_failed = True
    st.band_entered = 0.0
    st.green_streak = 10
    governor._governor_tick(gen)
    assert failed == []
    assert st.orange_failed is False
    assert st.band == governor.GREEN

    # Exact 0.0 headroom still triggers a positive eviction target before shrinking.
    evicted = []
    monkeypatch.setattr(
        _mem_policy, "_evict_registered",
        lambda fraction=None, *, want=None, shed=None: evicted.append(want) or 0.0,
    )
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (0.0, 100e9))
    st.orange_failed = True
    governor._governor_tick(gen)
    assert evicted and evicted[0] > 0
    assert failed == [] and pb._kq_prefill_step_cap == 512

    # Momentary <= 0 dip at min_step recovers during the bounded wait.
    head = [-1e8]
    slept = []

    def fake_sleep(dt):
        slept.append(dt)
        head[0] = 2e9

    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "2.0")
    monkeypatch.setattr(_mem_policy, "_poll_sleep", fake_sleep)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (head[0], 100e9))
    pb._kq_prefill_step_cap = 256
    governor._governor_tick(gen)
    assert slept and failed == []

    # Measured headroom <= 0 that persists stops at min_step.
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (-1e8, 100e9))
    pb._kq_prefill_step_cap = 256
    governor._governor_tick(gen)
    assert len(failed) == 1 and "-0.10 GB" in failed[0]


def test_chunk_guard_measures_working_peak_and_evicts_deficit_only(monkeypatch):
    """Peaks are recorded per chunk size (never scaled up from a smaller tier),
    chunks grow one doubling at a time, eviction happens only at the smallest
    chunk or non-positive headroom, and outer peaks stay preserved."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    evicted = []
    monkeypatch.setattr(
        _mem_policy, "_evict_registered",
        lambda fraction=None, *, want=None, shed=None: evicted.append((fraction, want)) or 0.0,
    )
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (0.6e9, 100e9))
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, m: 100e9)
    monkeypatch.setattr(
        pd, "_transient_price",
        lambda profile, depth, heads, s, *a, **k: 1.0e9 * (s / 1024.0),
    )
    monkeypatch.setattr(_mem_policy, "_chunk_cache_bytes", lambda batch: 0.0)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)

    peak = [5e9]
    active = [1e9]
    monkeypatch.setattr(mx, "get_active_memory", lambda: active[0])
    monkeypatch.setattr(mx, "get_peak_memory", lambda: peak[0])
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: peak.__setitem__(0, active[0]))
    _mem_policy._PEAK_HIGH = 0.0

    batch = SimpleNamespace(
        uids=[7], model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[], prefill_step_size=1024,
    )
    seen_steps = []

    def fn(b):
        seen_steps.append(b.prefill_step_size)
        peak[0] = active[0] + 1.0e9
        return b.prefill_step_size

    # Chunk 1: unmeasured 1.0 GB estimate vs 0.6 GB free -> halves to 512 without evicting.
    pd.with_decayed_step(batch, fn, guard=True)
    assert seen_steps == [512]
    assert evicted == []
    assert batch._kq_chunk_peaks == {512: pytest.approx(1.0e9)}
    assert _mem_policy._PEAK_HIGH == pytest.approx(5e9)

    # Chunk 2: 512 is measured over 0.6 GB and 256 is unmeasured -> tries 256 without evicting.
    assert pd._prefill_chunk_guard(batch, 1024) == 256
    assert evicted == []

    # Smallest chunk (256) measured over 0.6 GB -> evicts only the deficit (0.2 GB).
    batch._kq_chunk_peaks[256] = 0.8e9
    assert pd._prefill_chunk_guard(batch, 1024) == 256
    assert evicted == [(None, pytest.approx(0.8e9 - 0.6e9))]

    # E4B doubling: a 256-token peak of 0.24 GB with 1.5 GB free grows one
    # doubling at a time (256 -> 512 -> 1024 -> 2048) with zero eviction.
    evicted.clear()
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (1.5e9, 100e9))
    e4b = SimpleNamespace(
        uids=[11], model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[], prefill_step_size=2048,
        _kq_chunk_peaks={256: 0.24e9},
    )
    assert pd._prefill_chunk_guard(e4b, 2048) == 512
    e4b._kq_chunk_peaks[512] = 0.35e9
    assert pd._prefill_chunk_guard(e4b, 2048) == 1024
    e4b._kq_chunk_peaks[1024] = 0.55e9
    assert pd._prefill_chunk_guard(e4b, 2048) == 2048
    e4b._kq_chunk_peaks[2048] = 0.85e9
    assert pd._prefill_chunk_guard(e4b, 2048) == 2048
    assert evicted == []

    # Exact head == 0.0 on an unmeasured chunk still triggers a positive evict.
    evicted.clear()
    cleared = []
    monkeypatch.setattr(_mem_policy, "_clear_cache", lambda: cleared.append(1))
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (0.0, 100e9))
    with pytest.raises(pd.PrefillMemoryError):
        pd._prefill_chunk_guard(batch, 1024)
    assert evicted and evicted[0][1] > 0 and cleared

    # Short cut chunk does not record under a larger tier, and bool return
    # from fn does not record cols=1.
    batch_short = SimpleNamespace(
        uids=[10], model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[], prefill_step_size=1024,
    )
    pd._record_chunk_growth(batch_short, 8, 0.0, active[0], 0.0, step_ran=1024)
    assert getattr(batch_short, "_kq_chunk_peaks", None) is None
    assert pd._chunk_cols(True) == 0


def test_chunk_guard_never_stops_on_foreign_peak_and_waits_out_dip(monkeypatch):
    """Other work taking 4 GB during a 256-token chunk with 3 GB free must not
    stop the prompt. A momentary dip to <= 0 recovers via the bounded wait."""
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "2.0")
    monkeypatch.setattr(_mem_policy, "_evict_registered", lambda *a, **k: 0.0)
    monkeypatch.setattr(_mem_policy, "_clear_cache", lambda: None)
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, m: ws)

    # Foreign 4 GB peak attributed to the 256-token chunk while 3 GB is free:
    # peak never stops the prompt; it runs 256.
    batch = SimpleNamespace(
        uids=[12], model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[], prefill_step_size=2048,
        _kq_chunk_peaks={256: 4.0e9},
    )
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (3.0e9, 100e9))
    assert pd._prefill_chunk_guard(batch, 2048) == 256

    # Free memory dips to 0.0 for a moment and comes back during the wait.
    head = [0.0]
    slept = []

    def fake_sleep(dt):
        slept.append(dt)
        head[0] = 1.5e9

    monkeypatch.setattr(_mem_policy, "_poll_sleep", fake_sleep)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (head[0], 100e9))
    assert pd._prefill_chunk_guard(batch, 2048) == 256
    assert slept

    # Persistent <= 0 stops only after the wait, without citing chunk peak.
    monkeypatch.setattr(_mem_policy, "_poll_sleep", lambda dt: None)
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws", lambda m: (-0.2e9, 100e9))
    with pytest.raises(pd.PrefillMemoryError) as exc:
        pd._prefill_chunk_guard(batch, 2048)
    assert "-0.20 GB" in str(exc.value)
    assert "measured chunk need" not in str(exc.value)


def test_chunk_guard_shrinks_at_governed_stops_at_macos_limit(monkeypatch):
    """On a tight MacBook (114.2 GB governed, 120.3 GB macOS limit), pressure
    between the two shrinks chunks to min_step without stopping the prompt.
    Stopping happens only when free memory drops past the 120.3 GB limit."""
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    monkeypatch.setattr(mem_ceiling, "margin", lambda *a, **k: 0.05)
    monkeypatch.setattr(_mem_policy, "_evict_registered", lambda *a, **k: 0.0)
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, m: ws * (1.0 - m))
    monkeypatch.setattr(mx, "clear_cache", lambda: None)

    ws = 120.3e9
    batch = SimpleNamespace(
        uids=[9], model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[], prefill_step_size=1024,
    )
    monkeypatch.setattr(
        _mem_policy, "_headroom_and_ws",
        lambda m: (ws * (1.0 - m) - 115.2e9, ws),
    )
    assert pd._prefill_chunk_guard(batch, 1024) == 256

    monkeypatch.setattr(
        _mem_policy, "_headroom_and_ws",
        lambda m: (ws * (1.0 - m) - 120.4e9, ws),
    )
    with pytest.raises(pd.PrefillMemoryError) as exc:
        pd._prefill_chunk_guard(batch, 1024)
    assert "-0.10 GB" in str(exc.value)
    assert "120.30 GB" in str(exc.value)
    assert "114.28 GB" not in str(exc.value)


def test_chunk_guard_flushes_pending_deferred_clear_before_shrinking(
    monkeypatch,
):
    """A held deferred prompt clear counts against headroom under the wired
    cap. _prefill_chunk_guard must flush it and re-read headroom before
    shrinking a chunk or evicting, while leaving comfortable chunks deferred."""
    from gmlx.gen import deferred_clear

    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    evicted = []
    monkeypatch.setattr(
        _mem_policy, "_evict_registered",
        lambda fraction=None, *, want=None, shed=None: evicted.append(want) or 0.0,
    )
    monkeypatch.setattr(
        pd, "_transient_price",
        lambda profile, depth, heads, s, *a, **k: 2.0e9 * (s / 2048.0),
    )
    monkeypatch.setattr(_mem_policy, "_chunk_cache_bytes", lambda batch: 0.0)

    state = {"head": 10.0e9, "held": 4.0e9}

    def clear_cache():
        state["head"] += state["held"]
        state["held"] = 0.0

    monkeypatch.setattr(mx, "clear_cache", clear_cache)
    monkeypatch.setattr(_mem_policy, "_headroom_and_ws",
                        lambda m: (state["head"], 100e9))
    monkeypatch.setattr(_mem_policy, "_ceiling_bytes", lambda ws, m: 100e9)

    batch = SimpleNamespace(
        uids=[13],
        model=SimpleNamespace(config=SimpleNamespace(num_attention_heads=8)),
        prompt_cache=[],
        prefill_step_size=2048,
    )

    # 1. Comfortable headroom: 2048 fits without flushing the deferred clear.
    monkeypatch.setattr(deferred_clear, "_pending", True)
    assert pd._prefill_chunk_guard(batch, 2048) == 2048
    assert deferred_clear.pending() is True
    assert evicted == []

    # 2. Tight headroom (1.2 GB free + 4.0 GB held scratch): without flushing,
    #    the 2.0 GB 2048-token chunk shrinks to 1024; with the fix, the guard
    #    flushes deferred_clear, re-reads 5.2 GB, and keeps 2048.
    state["head"] = 1.2e9
    state["held"] = 4.0e9
    monkeypatch.setattr(deferred_clear, "_pending", True)
    assert pd._prefill_chunk_guard(batch, 2048) == 2048
    assert deferred_clear.pending() is False
    assert evicted == []
