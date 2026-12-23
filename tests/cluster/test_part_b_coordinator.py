"""Tests for Part B: a split model's coordinator may hold any allowed
contiguous layer range while keeping request handling, embedding, head
and early-layer state."""
from __future__ import annotations

import logging
import os
import re
from types import SimpleNamespace

import pytest

import mlx.core as mx
from mlx.utils import tree_flatten

from gmlx.cache import kv_cache
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.cache.snapshot import row_snapshot
from gmlx.cluster import cli, contract, coordinator, hop, profile, routes
from gmlx.cluster import host as host_mod
from gmlx.cluster.cache import RemoteSegmentCache
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.host import Hosting, SegmentOpError, SegmentSpec
from gmlx.cluster.placement import (
    KIND_LOCAL,
    KIND_SPLIT,
    LayerCosts,
    Offer,
    Pins,
    Placement,
    Plan,
    Profile,
    plan_split,
)
from gmlx.cluster.segment import Segment
from gmlx.config import ModelClusterCfg
from gmlx.serve.capacity import DrainDeferred
from split_macs import Mac, Spec, drive, pair_both, whole_logits, wont_fit
from test_loader_api import _mint_tiny_llama
from test_residency import make_pool
from tiny_families import CONFIGS, F32, WIDE, build, copy

pytestmark = pytest.mark.host_gb(64)

IDENT = "cd" * 32
PROMPT = [[5, 9, 30, 41, 7, 60, 12], [3, 8, 22, 17, 50, 2, 33]]
DECODE = [[[11], [19]], [[40], [6]]]
LEFT_PAD = [2, 0]
GB = 10**9


def _v41_q4_costs(overhead_bytes: int = 0) -> LayerCosts:
    """Synthetic DeepSeek-V4.1-Flash UD-Q4_K_XL costs: 40 layers, ~7.4 GB each,
    0.12 GB total KV at 32k tokens (~92 bytes/tok/layer)."""
    return LayerCosts(
        weights=(int(7.4 * GB),) * 40,
        kv=(((None, 92),),) * 40,
        head_bytes=2 * GB,
        overhead_bytes=overhead_bytes,
        step_bytes=(int(1.0 * GB),) * 40,
        head_step_bytes=int(1.5 * GB),
    )


def _v41_spec(cuts=(2, 8, 14, 20), **kw) -> contract.ClusterSpec:
    return contract.ClusterSpec(n_layers=40, cuts=tuple(cuts), **kw)


def test_v41_q4_studio_coordinating_places_macbook_first_and_studio_last():
    costs = _v41_q4_costs()
    spec = _v41_spec()
    offers = [
        Offer("studio", int(216.0 * GB), local=True),
        Offer("macbook", int(108.2 * GB)),
    ]
    plan = plan_split(costs, spec, offers, ctx=32768, width=1)
    assert plan.kind == KIND_SPLIT and plan.fits
    assert plan.nodes == ("macbook", "studio")
    assert plan.cuts == (14,)
    assert plan.coordinator_index == 1
    assert plan.coordinator.node == "studio"
    assert (plan.placements[0].start, plan.placements[0].end) == (0, 14)
    assert (plan.placements[1].start, plan.placements[1].end) == (14, 40)
    assert plan.remote_nodes == ("macbook",)
    doc = plan.to_json()
    assert doc["coordinator_index"] == 1 and doc["coordinator"] == "studio"
    assert [p["coordinator"] for p in doc["placements"]] == [False, True]
    segs = plan.segments(spec)
    assert [s.on_coordinator for s in segs] == [False, True]
    # head_layers supports both [start, end) and single-end forms.
    assert profile.head_layers(costs, 14, 40) == pytest.approx(1.5)
    assert profile.head_layers(costs, 26) == pytest.approx(1.5)


def test_v41_q4_phase2_weights_fit_chooses_coordinator_last():
    costs = _v41_q4_costs(overhead_bytes=0)

    def ov(offer, *, ctx=None, hold_at_cap=False):
        eff = 32768 if ctx is None else int(ctx)
        return int(eff * 1_000_000)

    costs_ov = LayerCosts(
        weights=costs.weights,
        kv=costs.kv,
        head_bytes=costs.head_bytes,
        overhead_bytes=0,
        overhead_for=ov,
    )
    offers = [
        Offer("studio", int(216.0 * GB), local=True),
        Offer("macbook", int(108.2 * GB)),
    ]
    plan = plan_split(costs_ov, _v41_spec(), offers, ctx=32768, width=1)
    assert plan.kind == KIND_SPLIT and plan.fits
    assert plan.coordinator_index == 1
    assert plan.nodes == ("macbook", "studio")
    assert plan.cuts == (14,)
    assert plan.fit_ctx is not None and 0 < plan.fit_ctx < 32768


def test_phase2_overhead_uses_tried_context_not_full_ctx():
    """Phase 2 context search passes the tried context d (not ctx=None) to
    overhead_for, avoiding both false fit_ctx=0 and worse layout choices."""
    from gmlx.cluster.placement import _Pricer

    costs_v41 = _v41_q4_costs()

    def ov_v41(offer, *, ctx=None, hold_at_cap=False):
        eff = 32768 if ctx is None else int(ctx)
        # Exceeds 108.2 - 103.6 = 4.6 GB slack at full 32k, fits smaller ctx.
        return int(eff * 200_000)

    costs_v41_ov = LayerCosts(
        weights=costs_v41.weights, kv=costs_v41.kv,
        head_bytes=costs_v41.head_bytes, overhead_bytes=0,
        overhead_for=ov_v41,
    )
    offers = [
        Offer("studio", int(216.0 * GB), local=True),
        Offer("macbook", int(108.2 * GB)),
    ]
    plan = plan_split(costs_v41_ov, _v41_spec(), offers, ctx=32768, width=1)
    assert plan.kind == KIND_SPLIT and plan.fits
    # MacBook slack is 4.6 GB, so ~22,500 tokens fit (not 0).
    assert plan.fit_ctx is not None and 20_000 < plan.fit_ctx < 24_000

    # Direct _Pricer check: hold_at_cap=True with ctx=None still passes self.ctx.
    seen = []

    def spy_ov(offer, *, ctx=None, hold_at_cap=False):
        seen.append((ctx, hold_at_cap))
        return 0

    pr = _Pricer(
        LayerCosts(weights=(GB,) * 2, kv=((),) * 2, overhead_for=spy_ov),
        1234, 1, None, "decode", 0.5, 512,
        weights_only=False, hold_at_cap=True, overcommit=False,
    )
    pr.overhead(offers[0])
    assert seen == [(1234, True)]

    # Layout selection: with buggy ctx=None (20 GB overhead on a), cut 3 gives
    # fit_ctx=0 so cut 2 (2500) wins. With tried ctx, cut 3 fits 3000 > 2500.
    spec2 = contract.ClusterSpec(n_layers=4, cuts=(1, 2, 3))
    w_costs = LayerCosts(
        weights=(10 * GB,) * 4,
        kv=(((None, 1_000_000),),) * 4,
        head_bytes=0,
        overhead_for=lambda o, *, ctx=None, hold_at_cap=False: (
            int((10000 if ctx is None else ctx) * (2_000_000 if o.name == "a" else 0))
        ),
    )
    o_layout = [Offer("a", 45 * GB, local=True), Offer("b", 25 * GB)]
    best = plan_split(w_costs, spec2, o_layout, ctx=10000, width=1, policy="always")
    assert best.kind == KIND_SPLIT and best.cuts == (3,)
    assert best.fit_ctx == 3000


def test_planner_tie_breaks_coordinator_first_and_allows_pins_at_any_index():
    costs = LayerCosts(weights=(10 * GB,) * 6, kv=((),) * 6, head_bytes=0)
    spec = contract.ClusterSpec(n_layers=6, cuts=(1, 2, 3, 4, 5))
    offers = [
        Offer("alpha", 40 * GB, local=True),
        Offer("beta", 40 * GB),
        Offer("gamma", 40 * GB),
    ]
    tied = plan_split(costs, spec, offers[:2], ctx=64, width=1)
    assert tied.kind == KIND_SPLIT and tied.coordinator_index == 0
    assert tied.nodes == ("alpha", "beta")

    pinned_last = plan_split(
        costs, spec, offers[:2], ctx=64, width=1,
        pins=Pins(nodes=("beta", "alpha"), cuts=(2,)),
    )
    assert pinned_last.kind == KIND_SPLIT and pinned_last.coordinator_index == 1
    assert pinned_last.nodes == ("beta", "alpha") and pinned_last.cuts == (2,)

    pinned_mid = plan_split(
        costs, spec, offers, ctx=64, width=1,
        pins=Pins(nodes=("beta", "alpha", "gamma"), cuts=(2, 4)),
    )
    assert pinned_mid.kind == KIND_SPLIT and pinned_mid.coordinator_index == 1
    assert pinned_mid.nodes == ("beta", "alpha", "gamma") and pinned_mid.cuts == (2, 4)

    missing_me = plan_split(
        costs, spec, offers, ctx=64, width=1,
        pins=Pins(nodes=("beta", "gamma"), cuts=(3,)),
    )
    assert missing_me.kind == KIND_LOCAL
    assert "do not include this Mac, alpha" in " ".join(missing_me.reasons)

    # CLI pin validator allows this Mac at any position and rejects missing/unpaired.
    peers = [SimpleNamespace(name="beta"), SimpleNamespace(name="gamma")]
    assert [p.name for p in cli.check_pinned_nodes(
        Pins(nodes=("beta", "alpha")), "alpha", peers)] == ["beta"]
    with pytest.raises(cli.PinError, match="must be among the pinned nodes"):
        cli.check_pinned_nodes(Pins(nodes=("beta", "gamma")), "alpha", peers)
    with pytest.raises(cli.PinError, match="zeta is not a paired Mac"):
        cli.check_pinned_nodes(Pins(nodes=("zeta", "alpha")), "alpha", peers)


def test_thin_coordinator_last_when_peer_fits_whole_model():
    spec = contract.ClusterSpec(n_layers=6, cuts=(2, 4))
    # alpha fits [4, 6) + head (25 GB) but not [0, 2) + head (35 GB).
    asym = LayerCosts(
        weights=(20 * GB, 10 * GB, 10 * GB, 10 * GB, 10 * GB, 10 * GB),
        kv=((),) * 6,
        head_bytes=5 * GB,
    )
    offers = [Offer("alpha", 25 * GB, local=True), Offer("beta", 100 * GB)]
    plan = plan_split(asym, spec, offers, ctx=64, width=1)
    assert plan.kind == KIND_SPLIT and plan.fits and plan.thin
    assert plan.coordinator_index == 1
    assert plan.nodes == ("beta", "alpha")
    assert plan.cuts == (4,)
    assert any("thin coordinator" in r and "layers 4-5" in r for r in plan.reasons)


def test_balanced_profile_scales_against_coordinator_at_index_1():
    costs = LayerCosts(weights=(10 * GB,) * 4, kv=((),) * 4, head_bytes=0)
    spec = contract.ClusterSpec(n_layers=4, cuts=(1, 2, 3))
    offers = [Offer("alpha", 25 * GB, local=True), Offer("beta", 35 * GB)]
    prof = Profile(
        layer_s={"alpha": 0.01, "beta": 0.02},
        prefill_s={"alpha": 0.001, "beta": 0.002},
        hop_s={"alpha": 0.0, "beta": 0.001},
    )
    plan = plan_split(
        costs, spec, offers, ctx=64, width=1,
        pins=Pins(nodes=("beta", "alpha"), cuts=(2,)),
        profile=prof, objective="balanced",
    )
    assert plan.kind == KIND_SPLIT and plan.coordinator_index == 1
    assert plan.est_token_s == pytest.approx(2 * 0.02 + 0.001 + 2 * 0.01)


def test_coordinator_constraints_and_reasons_for_vision_and_hy_v4_flash(monkeypatch):
    from gmlx.cluster import vision

    # Qwen3-VL / Qwen3-Omni-MoE declare coordinator_first_only with a reason.
    vl = vision._Qwen3VLLoop("qwen3_vl.text.TextModel", "qwen3_vl.text.TextModel")
    fake_trunk = SimpleNamespace(layers=[None] * 6)
    vl_spec = vl.spec(fake_trunk)
    assert vl_spec.coordinator_first_only is True
    assert "deepstack" in vl_spec.coordinator_reason

    costs = LayerCosts(weights=(10 * GB,) * 6, kv=((),) * 6, head_bytes=0)
    offers = [Offer("alpha", 40 * GB, local=True), Offer("beta", 40 * GB)]
    refused_vl = plan_split(
        costs, vl_spec, offers, ctx=64, width=1,
        pins=Pins(nodes=("beta", "alpha"), cuts=(3,)),
    )
    assert refused_vl.kind == KIND_LOCAL
    assert "deepstack" in " ".join(refused_vl.reasons)

    # Follower refuses start=0 on a coordinator_first_only model.
    from gmlx.cluster import placement

    monkeypatch.setattr(placement, "model_spec", lambda path: ("qwen3_vl", vl_spec))
    with pytest.raises(SegmentOpError) as err:
        host_mod._spec("/fake.gguf", IDENT, 0, 3, 0)
    assert err.value.status == Status.E_REFUSED
    assert "deepstack" in err.value.message

    # HY4-Flash refuses a coordinator range with only SWA layers.
    flash_ref = build("hy_v4_flash")
    flash_ad = contract.adapter_for("hy_v4_flash")
    flash_spec = flash_ad.spec(flash_ad.trunk_of(flash_ref))
    assert flash_spec.coordinator_needs_any
    assert "full-attention" in flash_spec.coordinator_reason
    swa_only_cut = next(
        (c for c in flash_spec.cuts
         if not any(c <= i < flash_spec.n_layers for i in flash_spec.coordinator_needs_any)),
        None,
    )
    if swa_only_cut is not None:
        fc = LayerCosts(
            weights=(10 * GB,) * flash_spec.n_layers,
            kv=((),) * flash_spec.n_layers,
        )
        res = plan_split(
            fc, flash_spec, offers, ctx=64, width=1, policy="always",
            pins=Pins(nodes=("beta", "alpha"), cuts=(swa_only_cut,)),
        )
        assert res.kind == KIND_LOCAL
        assert "full-attention" in " ".join(res.reasons)
    else:
        # Synthetic SWA-tail spec still enforces coordinator_needs_any.
        syn_spec = contract.ClusterSpec(
            n_layers=6, cuts=(2, 4), coordinator_needs_any=(0, 2),
            coordinator_reason="needs full-attention layer",
        )
        res = plan_split(
            costs, syn_spec, offers, ctx=64, width=1,
            pins=Pins(nodes=("beta", "alpha"), cuts=(4,)),
        )
        assert res.kind == KIND_LOCAL
        assert "needs full-attention layer" in " ".join(res.reasons)


def _to_batch(c, left_pad=LEFT_PAD):
    if isinstance(c, kv_cache.CacheList):
        return kv_cache.CacheList(*(_to_batch(x, left_pad) for x in c.caches))
    if isinstance(c, kv_cache.ArraysCache):
        c.left_padding = mx.array(left_pad)
        return c
    if isinstance(c, kv_cache.RotatingKVCache):
        return kv_cache.BatchRotatingKVCache(c.max_size, left_pad)
    return kv_cache.BatchKVCache(left_pad)


def _same_caches(a, b, what: str):
    assert [type(c) for c in a] == [type(c) for c in b], what
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.meta_state == y.meta_state, f"{what} layer {i} meta"
        xs, ys = tree_flatten(x.state), tree_flatten(y.state)
        assert [k for k, _ in xs] == [k for k, _ in ys], f"{what} layer {i} keys"
        for (k, u), (_, v) in zip(xs, ys):
            if u is None or v is None:
                assert u is None and v is None, f"{what} layer {i} state {k}"
                continue
            assert u.dtype == v.dtype and mx.array_equal(u, v), f"{what} layer {i} state {k}"


def _install_positioned(nodes, make_node, monkeypatch, ref, fam, cuts, coord_idx):
    a, b = nodes
    dt = mx.float32 if fam in F32 else mx.bfloat16
    adapter = contract.adapter_for(fam)
    spec = adapter.spec(adapter.trunk_of(ref))
    n = spec.n_layers
    bounds = list(zip((0, *cuts), (*cuts, n)))
    segs = [Segment.of(spec, s, e, coordinator=(i == coord_idx))
            for i, (s, e) in enumerate(bounds)]
    parts = []
    hops = []
    node_names = []
    remote_j = 0
    for i, (seg, (s, e)) in enumerate(zip(segs, bounds)):
        if i == coord_idx:
            node_names.append(a.name)
            continue
        f = b if remote_j == 0 else make_node(f"beta{remote_j}")
        if remote_j:
            f.listen()
            a.pair_to(f)
        node_names.append(f.name)
        remote_j += 1

        def _make_spec(path, identity, start, end, kv, *, vlm=None, rope=None,
                       tables=None, dtype=None, _seg=seg):
            def load(_s):
                t = copy(ref, fam)
                t.set_dtype(dt)
                mx.eval(t.parameters())
                adapter.prune(t, _seg)
                return t, adapter
            return SegmentSpec(
                path=path, identity=identity, segment=_seg, model_type=fam,
                weight_bytes=1 << 20, kv_bytes=kv, loader=load,
                tables=tables, dtype=dtype,
            )
        monkeypatch.setattr(host_mod, "_spec", _make_spec)
        _, pool, _ = make_pool(64, {})
        hosting = Hosting(f.listener, pool, lambda ident, name: "/nonexistent/fake.gguf")
        link = a.link_to(f)
        h = hop.load(link, identity=IDENT, file="fake.gguf", start=s, end=e,
                     kv_bytes=1 << 20, settings=adapter.settings())
        hops.append(h)
        parts.append(SimpleNamespace(link=link, pool=pool, hosting=hosting, node=f, seg=seg))

    head = copy(ref, fam)
    head.set_dtype(dt)
    mx.eval(head.parameters())
    adapter.prune(head, segs[coord_idx])
    placements = tuple(
        Placement(nm, s, e, 1, 1000, 1, 1)
        for nm, (s, e) in zip(node_names, bounds)
    )
    plan = Plan(KIND_SPLIT, placements, ctx=64, width=1, fits=True,
                coordinator_index=coord_idx)
    sp = coordinator.install(head, adapter, plan, hops)
    return head, sp, parts


def _cleanup(parts):
    for p in parts:
        p.link.bye()
        p.node.settle()
        p.pool.clear()
        p.hosting.close()


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_every_family_coordinator_first_and_last_matches_unsplit(
        nodes, make_node, monkeypatch, model_type, batch):
    dt = mx.float32 if model_type in F32 else mx.bfloat16
    ref = build(model_type)
    ref.set_dtype(dt)
    mx.eval(ref.parameters())
    adapter = contract.adapter_for(model_type)
    spec = adapter.spec(adapter.trunk_of(ref))
    assert spec.cuts
    for cut in spec.cuts:
        positions = [0]
        if not spec.coordinator_first_only and (
                not spec.coordinator_needs_any
                or any(cut <= i < spec.n_layers for i in spec.coordinator_needs_any)):
            positions.append(1)
        for coord_idx in positions:
            base = copy(ref, model_type)
            base.set_dtype(dt)
            mx.eval(base.parameters())
            want_c = kv_cache.make_prompt_cache(base)
            head, sp, parts = _install_positioned(
                nodes, make_node, monkeypatch, ref, model_type, (cut,), coord_idx
            )
            try:
                rows = slice(None) if batch else slice(0, 1)
                merged_mode = batch and (model_type in WIDE or model_type == "minimax_m3")
                if merged_mode:
                    from gmlx._vendor.mlx_vlm.generate import ar

                    def _prefill_merge(model):
                        c0 = model.make_cache()
                        c1 = model.make_cache()
                        o0 = model(mx.array([PROMPT[0]]), cache=c0)
                        o1 = model(mx.array([PROMPT[1]]), cache=c1)
                        mx.eval(o0, o1)
                        mc = ar._extend_cache(c0, c1)
                        outs = [o0, o1]
                        for step in DECODE:
                            o = model(mx.array(step), cache=mc)
                            mx.eval(o)
                            outs.append(o)
                        return mc, outs

                    want_c, w_outs = _prefill_merge(base)
                    got_c, g_outs = _prefill_merge(head)
                else:
                    got_c = head.make_cache()
                    if batch:
                        want_c = [_to_batch(c) for c in want_c]
                        got_c = [
                            c.to_batch(LEFT_PAD) if isinstance(c, RemoteSegmentCache)
                            else _to_batch(c)
                            for c in got_c
                        ]
                    # Compare prefill + 2 decode steps bit for bit.
                    w_outs = [base(mx.array(PROMPT)[rows], cache=want_c)]
                    mx.eval(w_outs[-1], [c.state for c in want_c])
                    g_outs = [head(mx.array(PROMPT)[rows], cache=got_c)]
                    mx.eval(g_outs[-1])
                    for step in DECODE:
                        w_outs.append(base(mx.array(step)[rows], cache=want_c))
                        mx.eval(w_outs[-1], [c.state for c in want_c])
                        g_outs.append(head(mx.array(step)[rows], cache=got_c))
                        mx.eval(g_outs[-1])
                for si, (u, v) in enumerate(zip(w_outs, g_outs)):
                    assert u.dtype == v.dtype and mx.array_equal(u, v), (
                        f"{model_type} cut={cut} coord={coord_idx} batch={batch} step={si}"
                    )
                # Compare every layer's cache state (local + follower).
                pre_n = len(sp.pre_hops)
                local_n = sp.local_caches
                post_n = len(sp.post_hops)
                extra_c = got_c[pre_n + local_n + post_n:]
                rebuilt = []
                for p, rc in zip(parts[:pre_n], got_c[:pre_n]):
                    (entry,) = [e for e in p.pool._entries.values() if e.segment is not None]
                    h_id = rc.handle
                    rebuilt.extend(entry.segment.call(lambda _h=h_id: entry.segment.held[_h].caches))
                rebuilt.extend(got_c[pre_n:pre_n + local_n])
                for p, rc in zip(parts[pre_n:], got_c[pre_n + local_n:pre_n + local_n + post_n]):
                    (entry,) = [e for e in p.pool._entries.values() if e.segment is not None]
                    h_id = rc.handle
                    rebuilt.extend(entry.segment.call(lambda _h=h_id: entry.segment.held[_h].caches))
                # When engram history lives in coordinator extra_caches, compare
                # want_c[ids[0]][-1] against extra_c[0] and verify the follower's
                # unused history slot stayed empty.
                if extra_c:
                    ids = adapter.trunk_of(base).args.engram_layer_ids
                    layer_i = ids[0]
                    assert isinstance(rebuilt[layer_i], kv_cache.CacheList)
                    holder = rebuilt[layer_i].caches[-1]
                    assert isinstance(holder, kv_cache.ArraysCache)
                    assert all(a is None for a in holder.state)
                    assert mx.array_equal(want_c[layer_i].caches[-1].state[0], extra_c[0].state[0])
                    want_cmp = list(want_c)
                    got_cmp = list(rebuilt)
                    want_cmp[layer_i] = kv_cache.CacheList(*want_c[layer_i].caches[:-1])
                    got_cmp[layer_i] = kv_cache.CacheList(*rebuilt[layer_i].caches[:-1])
                    _same_caches(want_cmp, got_cmp, f"{model_type} cut={cut} coord={coord_idx}")
                else:
                    _same_caches(want_c, rebuilt, f"{model_type} cut={cut} coord={coord_idx}")
                # Check profile.measure records coordinator under its own node/layers.
                if coord_idx == 1:
                    assert sp.local_ledger is not None
                    got_prof = profile.measure(sp)
                    assert nodes[0].name in got_prof["nodes"]
                    assert got_prof["nodes"][nodes[0].name]["decode_samples"] >= 2
                # Drop handles before tearing down follower pools.
                del got_c, rebuilt, extra_c
                for p in parts:
                    p.link.flush_frees()
                    p.link.ping()
            finally:
                _cleanup(parts)


@pytest.mark.parametrize("model_type,cuts", [
    ("llama", (1, 3)),
    ("deepseek_v41", (2, 4)),
])
def test_middle_coordinator_three_mac_split_matches_unsplit(
        nodes, make_node, monkeypatch, model_type, cuts):
    ref = build(model_type)
    base = copy(ref, model_type)
    want_c = kv_cache.make_prompt_cache(base)
    head, sp, parts = _install_positioned(
        nodes, make_node, monkeypatch, ref, model_type, cuts, coord_idx=1
    )
    try:
        assert len(sp.pre_hops) == 1 and len(sp.post_hops) == 1
        got_c = head.make_cache()
        rows = slice(0, 1)
        w = base(mx.array(PROMPT)[rows], cache=want_c)
        g = head(mx.array(PROMPT)[rows], cache=got_c)
        mx.eval(w, g)
        assert mx.array_equal(w, g)
        for step in DECODE:
            w = base(mx.array(step)[rows], cache=want_c)
            g = head(mx.array(step)[rows], cache=got_c)
            mx.eval(w, g)
            assert mx.array_equal(w, g)
        del got_c
        for p in parts:
            p.link.flush_frees()
            p.link.ping()
    finally:
        _cleanup(parts)


def test_coordinator_last_prefix_reuse_peer_loss_and_recovery(
        make_node, tmp_path, monkeypatch, caplog):
    path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(path, q8_0=True, untied=True, layers=4)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(path)
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    wont_fit(monkeypatch, alpha)
    pin_last = ModelClusterCfg(nodes=("beta", "alpha"), cuts=(2,))
    try:
        caplog.set_level(logging.INFO)
        entry = alpha.acquire(path, Spec(cluster=pin_last))
        assert entry.split is not None
        sp = entry.split
        assert sp.plan.coordinator_index == 1
        assert sp.plan.nodes == ("beta", "alpha")
        assert sp.local_ledger is not None

        # Prefix cache reuse with coordinator last ([RemoteSegmentCache, KVCache, KVCache]).
        ref_model = whole_logits(path)
        caches = sp.owner.make_cache()
        assert [type(c).__name__ for c in caches] == [
            "RemoteSegmentCache", "KVCache", "KVCache"
        ]
        prompt = [5, 9, 30, 41, 7, 60, 12, 3, 8, 22, 17, 50, 2, 33, 14, 27, 4, 55, 9]
        out = sp.owner(mx.array([prompt]), cache=caches)
        mx.eval(out)
        snap = row_snapshot(caches, 0)
        assert snap is not None
        man = GmlxAPCManager(num_blocks=8, block_size=16)
        assert man.store_exact_cache(prompt, snap)
        restored, n = man.lookup_exact_cache(prompt + [11])
        assert n == len(prompt)
        live_out = sp.owner(mx.array([[11]]), cache=caches)
        rest_out = sp.owner(mx.array([[11]]), cache=restored)
        mx.eval(live_out, rest_out)
        assert mx.array_equal(live_out, rest_out)

        # Peer lost mid-answer -> torn down, then next acquire recovers cleanly.
        lst = beta.node.listener
        with lst._conns_lock:
            conns = list(lst._conns)
        for conn in conns:
            conn.close()
        with pytest.raises((ClusterLinkError, ClusterRemoteError)):
            drive(sp.owner, sp.owner.make_cache())
        assert sp.broken.startswith("beta: ")
        with pytest.raises(DrainDeferred, match=re.escape(
                f"model load deferred: tiny.gguf is torn down: a hop of its split broke "
                f"({sp.broken}). Retry: the next load plans the split again.")):
            alpha.pool.acquire(path, None, "auto", build_spec=Spec(cluster=pin_last))
        assert entry.gone.wait(60)
        again = alpha.acquire(path, Spec(cluster=pin_last))
        assert again is not entry and again.split is not None
        assert again.split.plan.coordinator_index == 1
        got = drive(again.split.owner, again.split.owner.make_cache())
        for g, w in zip(got, ref_model):
            assert mx.array_equal(g, w)
    finally:
        alpha.close()
        beta.close()


def test_coordinator_first_generates_same_text_as_before(make_node, tmp_path, monkeypatch):
    path = str(tmp_path / "tiny.gguf")
    _mint_tiny_llama(path, q8_0=True, untied=True, layers=4)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(path)
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    wont_fit(monkeypatch, alpha)
    pin_first = ModelClusterCfg(nodes=("alpha", "beta"), cuts=(2,))
    try:
        entry = alpha.acquire(path, Spec(cluster=pin_first))
        sp = entry.split
        assert sp is not None and sp.plan.coordinator_index == 0
        assert sp.local_ledger is None
        got = drive(sp.owner, sp.owner.make_cache())
        for g, w in zip(got, whole_logits(path)):
            assert mx.array_equal(g, w)
        want_toks = [int(mx.argmax(w[0, -1])) for w in whole_logits(path)]
        got_toks = [int(mx.argmax(g[0, -1])) for g in got]
        assert got_toks == want_toks
    finally:
        alpha.close()
        beta.close()


def test_cli_plan_and_status_show_coordinator_and_ranges(capsys, monkeypatch):
    plan = Plan(
        KIND_SPLIT,
        (
            Placement("macbook", 0, 14, int(103.6 * GB), 0, int(103.6 * GB), int(108.2 * GB)),
            Placement("studio", 14, 40, int(194.4 * GB), 0, int(194.4 * GB), int(216.0 * GB)),
        ),
        ctx=32768, width=1, fits=True, coordinator_index=1,
    )
    doc = {
        "path": "/models/v41.gguf",
        "model_type": "deepseek_v41",
        "n_layers": 40,
        "cuts": [2, 8, 14, 20],
        "plan": plan.to_json(),
        "skipped": [],
    }
    cli._print_plan(doc)
    out = capsys.readouterr().out
    lines = out.splitlines()
    studio_line = next(ln for ln in lines if ln.strip().startswith("studio"))
    mb_line = next(ln for ln in lines if ln.strip().startswith("macbook"))
    assert "layers 14-39" in studio_line and "(requests, embed/head)" in studio_line
    assert "layers 0-13" in mb_line and "(requests, embed/head)" not in mb_line

    # split_view reports coordinator, coordinator_index, coordinator_range.
    hop_stub = SimpleNamespace(
        peer="macbook", start=0, end=14, transport="tcp", cache_bytes=123,
        headroom_bytes=456, broken=None, draining=False,
        ledger=SimpleNamespace(summary=lambda since=0: {}),
    )
    entry_stub = SimpleNamespace(
        loaded_as="v41", model_path="/models/v41.gguf", draining=False,
        split=SimpleNamespace(
            plan=plan, broken=None, draining=False,
            remote_bytes=lambda: 123, hops=[hop_stub],
        ),
    )
    sv = routes.split_view(entry_stub, ledger=False)
    assert sv["coordinator"] == "studio"
    assert sv["coordinator_index"] == 1
    assert sv["coordinator_range"] == [14, 40]

    # _cmd_status prints active splits in layer order and singular "layer N".
    single_plan = Plan(
        KIND_SPLIT,
        (
            Placement("macbook", 0, 39, int(100 * GB), 0, int(100 * GB), int(120 * GB)),
            Placement("studio", 39, 40, int(10 * GB), 0, int(10 * GB), int(20 * GB)),
        ),
        ctx=32768, width=1, fits=True, coordinator_index=1,
    )
    single_sv = {
        "model": "v41",
        "file": "v41.gguf",
        "nodes": list(single_plan.nodes),
        "cuts": list(single_plan.cuts),
        "coordinator": "studio",
        "coordinator_index": 1,
        "coordinator_range": [39, 40],
        "hops": [{"peer": "macbook", "start": 0, "end": 39}],
    }
    monkeypatch.setattr(cli, "_settings", lambda cfg: (None, SimpleNamespace(
        name="studio", port=8790, bind="thunderbolt", coordinate="auto",
    )))
    monkeypatch.setattr(cli, "status_doc", lambda *a, **kw: {
        "name": "studio",
        "node_id": "a" * 32,
        "enabled": True,
        "reason": "a peer is paired",
        "peers": [],
        "bridge": None,
        "bridge_addresses": [],
        "bridge_up": False,
        "unfinished_pushes": [],
    })
    monkeypatch.setattr(cli, "_server_state", lambda *a, **kw: {
        "url": "127.0.0.1:8080",
        "enabled": True,
        "reason": None,
        "splits": [single_sv],
    })
    assert cli._cmd_status([], "gmlx cluster status") == 0
    st_out = capsys.readouterr().out
    assert "v41: macbook layers 0-38, studio layer 39 (requests)" in st_out


@pytest.mark.parametrize("model_type", ["deepseek_v41", "hy_v4_flash"])
def test_engram_coordinator_last_apc_snapshot_and_extract(
        nodes, make_node, monkeypatch, model_type):
    """Follower's unused engram ArraysCache(1) stays [None]; batched
    CACHE_EXTRACT / row_snapshot must not crash on None slots."""
    from gmlx._vendor.mlx_vlm.generate import ar

    ref = build(model_type)
    base = copy(ref, model_type)
    adapter = contract.adapter_for(model_type)
    spec = adapter.spec(adapter.trunk_of(ref))
    cut = next(
        c for c in spec.cuts
        if not spec.coordinator_needs_any
        or any(c <= i < spec.n_layers for i in spec.coordinator_needs_any)
    )
    head, sp, parts = _install_positioned(
        nodes, make_node, monkeypatch, ref, model_type, (cut,), coord_idx=1
    )
    try:
        prompt = [5, 9, 30, 41, 7, 60, 12, 3, 8, 22, 17, 50, 2, 33, 14, 27, 4, 55, 9]
        if model_type == "hy_v4_flash":
            # HY4-Flash prefills single-row caches and batches at decode via merge.
            c0, c1 = head.make_cache(), head.make_cache()
            w0, w1 = base.make_cache(), base.make_cache()
            mx.eval(
                base(mx.array([prompt]), cache=w0),
                base(mx.array([prompt[:10]]), cache=w1),
                head(mx.array([prompt]), cache=c0),
                head(mx.array([prompt[:10]]), cache=c1),
            )
            want_c = ar._extend_cache(w0, w1)
            caches = ar._extend_cache(c0, c1)
            w_snap = row_snapshot(want_c, 0)
            snap = row_snapshot(caches, 0)
            assert w_snap is not None and snap is not None
            w_man = GmlxAPCManager(num_blocks=8, block_size=16)
            man = GmlxAPCManager(num_blocks=8, block_size=16)
            assert w_man.store_exact_cache(prompt, w_snap)
            assert man.store_exact_cache(prompt, snap)
            w_restored, wn = w_man.lookup_exact_cache(prompt + [11])
            restored, n = man.lookup_exact_cache(prompt + [11])
            assert wn == n == len(prompt)
            w_d = base(mx.array([[11], [12]]), cache=want_c)
            g_live = head(mx.array([[11], [12]]), cache=caches)
            w_rest = base(mx.array([[11]]), cache=w_restored)
            g_rest = head(mx.array([[11]]), cache=restored)
            mx.eval(w_d, g_live, w_rest, g_rest)
            assert mx.array_equal(w_d, g_live)
            assert mx.array_equal(w_rest, g_rest)
            del c0, c1, w0, w1, caches, restored, snap, w_restored, w_snap
        else:
            caches = ar._make_cache(head, [0])
            want_c = ar._make_cache(base, [0])
            w_p = base(mx.array([prompt]), cache=want_c)
            g_p = head(mx.array([prompt]), cache=caches)
            mx.eval(w_p, g_p)
            assert mx.array_equal(w_p, g_p)
            snap = row_snapshot(caches, 0)
            assert snap is not None
            man = GmlxAPCManager(num_blocks=8, block_size=16)
            assert man.store_exact_cache(prompt, snap)
            restored, n = man.lookup_exact_cache(prompt + [11])
            assert n == len(prompt)
            w_d = base(mx.array([[11]]), cache=want_c)
            g_live = head(mx.array([[11]]), cache=caches)
            g_rest = head(mx.array([[11]]), cache=restored)
            mx.eval(w_d, g_live, g_rest)
            assert mx.array_equal(w_d, g_live) and mx.array_equal(w_d, g_rest)
            del caches, restored, snap
        for p in parts:
            p.link.flush_frees()
            p.link.ping()
    finally:
        _cleanup(parts)


def test_profile_measure_local_ledger_excludes_head_layers_and_non_array_carry(
        nodes, make_node, monkeypatch):
    from gmlx.cluster import ledger as L

    led = L.HopLedger("alpha", 14, 16)
    for _ in range(3):
        led.record("decode", L.Stage(
            local_us=2000.0, serialize_us=0.0, rtt_us=0.0,
            follower_queue_us=0.0, follower_compute_us=0.0,
            wire_us=0.0, deserialize_us=0.0, bytes_out=0, bytes_in=0, tokens=1,
        ))
    hop_stub = SimpleNamespace(
        ledger=L.HopLedger("beta", 0, 14), peer="beta", start=0, end=14, transport="tcp",
    )
    sp_stub = SimpleNamespace(
        hops=[hop_stub],
        plan=SimpleNamespace(coordinator=SimpleNamespace(node="alpha", start=14, end=16)),
        head_layers=5.0,
        local_ledger=led,
    )
    got = profile.measure(sp_stub)
    assert got["nodes"]["alpha"]["decode_layer_s"] == pytest.approx(2000.0 / 2 / 1e6)

    # Non-array carry values (such as None) must not crash local_ledger mx.eval.
    ref = build("llama")
    head, sp, parts = _install_positioned(
        nodes, make_node, monkeypatch, ref, "llama", (2,), coord_idx=1
    )
    try:
        orig_layers = type(sp.adapter).layers

        def layers_with_none(self, trunk, h, cache_seg, start, end, aux, carry):
            out_h, back = orig_layers(self, trunk, h, cache_seg, start, end, aux, carry)
            return out_h, {**back, "input_ids": None}

        monkeypatch.setattr(type(sp.adapter), "layers", layers_with_none)
        out = head(mx.array([PROMPT[0]]), cache=head.make_cache())
        mx.eval(out)
        assert sp.local_ledger is not None
        del out
    finally:
        _cleanup(parts)


def test_routes_check_pin_enforces_coordinator_constraints(monkeypatch):
    from gmlx.cluster import cli, placement, prepare, vision

    vl_spec = vision._Qwen3VLLoop(
        "qwen3_vl.text.TextModel", "qwen3_vl.text.TextModel"
    ).spec(SimpleNamespace(layers=[None] * 6))
    text_spec = contract.ClusterSpec(n_layers=6, cuts=(1, 2, 3, 4, 5))
    swa_spec = contract.ClusterSpec(
        n_layers=6, cuts=(2, 4), coordinator_needs_any=(0, 1, 2),
        coordinator_reason="needs a full-attention layer",
    )
    monkeypatch.setattr(prepare, "kept_here", lambda *a, **kw: (None, False))
    monkeypatch.setattr("gmlx.config.env_for", lambda rm: {})

    # coordinator_first_only rejects non-first pin.
    rm_plain = SimpleNamespace(mmproj=None, mmproj_paired=False, rope_scaling=None)
    monkeypatch.setattr(placement, "model_spec", lambda path: ("qwen3_vl", vl_spec))
    with pytest.raises(cli.PinError, match="deepstack"):
        routes._check_pin("vl", "/vl.gguf", rm_plain, Pins(("beta", "alpha"), (3,)), me="alpha")

    # coordinator_needs_any rejects pinned cut giving coordinator only SWA layers.
    monkeypatch.setattr(placement, "model_spec", lambda path: ("hy_v4_flash", swa_spec))
    with pytest.raises(cli.PinError, match="full-attention"):
        routes._check_pin("fl", "/fl.gguf", rm_plain, Pins(("beta", "alpha"), (4,)), me="alpha")

    # cuts-only pin passes when at least one position works, fails when none do.
    routes._check_pin("fl", "/fl.gguf", rm_plain, Pins((), (4,)), me="alpha")
    # Force a spec where no range satisfies coordinator_needs_any (layer 99 absent).
    impossible_spec = contract.ClusterSpec(
        n_layers=6, cuts=(2, 4), coordinator_needs_any=(99,),
        coordinator_reason="no segment holds layer 99",
    )
    monkeypatch.setattr(placement, "model_spec", lambda path: ("x", impossible_spec))
    with pytest.raises(cli.PinError, match="no segment holds layer 99"):
        routes._check_pin("x", "/x.gguf", rm_plain, Pins((), (2,)), me="alpha")

    # mmproj_paired falls back to text_spec when vision is coordinator_first_only
    # and text allows coordinator last.
    rm_paired = SimpleNamespace(mmproj="/mm.gguf", mmproj_paired=True, rope_scaling=None)
    monkeypatch.setattr(routes, "_vision_spec", lambda *a, **kw: vl_spec)
    monkeypatch.setattr(placement, "model_spec", lambda path: ("llama", text_spec))
    routes._check_pin("pv", "/pv.gguf", rm_paired, Pins(("beta", "alpha"), (3,)), me="alpha")

    # Non-paired mmproj refuses instead of falling back.
    rm_explicit = SimpleNamespace(mmproj="/mm.gguf", mmproj_paired=False, rope_scaling=None)
    with pytest.raises(cli.PinError, match="deepstack"):
        routes._check_pin("ev", "/ev.gguf", rm_explicit, Pins(("beta", "alpha"), (3,)), me="alpha")


def test_placement_reason_when_coordinator_not_first_says_most_layers_early():
    costs = LayerCosts(weights=(10 * GB,) * 6, kv=((),) * 6, head_bytes=0)
    spec = contract.ClusterSpec(n_layers=6, cuts=(2, 3, 4))
    # Force coord_idx == 1 by giving alpha room for 2 layers and beta for 4.
    offers = [Offer("alpha", 25 * GB, local=True), Offer("beta", 45 * GB)]
    plan = plan_split(costs, spec, offers, ctx=64, width=1)
    assert plan.kind == KIND_SPLIT and plan.coordinator_index == 0
    # Use coordinator-last pin with no cuts and no profile to hit the tie reason.
    asym = LayerCosts(
        weights=(15 * GB, 15 * GB, 10 * GB, 10 * GB, 10 * GB, 10 * GB),
        kv=((),) * 6,
        head_bytes=0,
    )
    offers2 = [Offer("alpha", 25 * GB, local=True), Offer("beta", 55 * GB)]
    plan2 = plan_split(asym, spec, offers2, ctx=64, width=1)
    assert plan2.kind == KIND_SPLIT and plan2.coordinator_index == 1
    assert "the most layers early" in " ".join(plan2.reasons)
    assert "the most layers on this Mac" not in " ".join(plan2.reasons)


def test_split_samples_local_ledger_during_decode(nodes, make_node, monkeypatch):
    """When a hop precedes the coordinator, local_ledger records prefill and
    only decode steps 0, 1, 32, ... instead of calling mx.eval on every token."""
    ref = build("llama")
    head, sp, parts = _install_positioned(
        nodes, make_node, monkeypatch, ref, "llama", (2,), coord_idx=1
    )
    try:
        cache = head.make_cache()
        out = head(mx.array([PROMPT[0]]), cache=cache)
        mx.eval(out)
        for step in range(40):
            tok = head(mx.array([[5 + (step % 7)]]), cache=cache)
            mx.eval(tok)
        assert sp.local_ledger is not None
        assert len(sp.local_ledger.stages("prefill")) == 1
        assert len(sp.local_ledger.stages("decode")) == 3
        # A new prefill triggers one post-prefill decode sample even when fewer
        # than 32 tokens follow (short bench runs).
        from gmlx.cluster import ledger

        since = ledger.seq()
        cache2 = head.make_cache()
        out2 = head(mx.array([PROMPT[0]]), cache=cache2)
        mx.eval(out2)
        for step in range(5):
            tok = head(mx.array([[5 + (step % 7)]]), cache=cache2)
            mx.eval(tok)
        assert len(sp.local_ledger.stages("decode", since)) == 1
    finally:
        _cleanup(parts)
