"""The two memory hooks of a split model. On its engine thread the
prefill caps read the least headroom of this Mac and its followers, and
an admission is judged on the Mac with the least room left; the governor
reads this Mac's own. On every other thread, and with no split, both
give the numbers they give without a cluster."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
import threading
from types import SimpleNamespace

import pytest

from gmlx.memory import reclaim as memory
from gmlx.gen import prefill_decay as pd


class _Split:
    def __init__(self, peers, closed=False):
        self.peers = peers                     # (name, share, headroom)
        self.closed = closed

    def peer_headrooms(self):
        return [(n, h) for n, _s, h in self.peers]

    def peer_shares(self):
        return list(self.peers)


@pytest.fixture
def bound():
    """Bind a split to this thread for the test, and unbind it after."""
    def bind(split):
        memory.bind_thread(split)
        return split
    yield bind
    memory._tl.__dict__.clear()


def _on_other_thread(fn):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("v", fn()))
    t.start()
    t.join(30)
    return out["v"]


def test_the_floor_is_the_least_headroom_on_the_split_engine_thread_only(bound):
    split = bound(_Split([("beta", 1.0, 300), ("gamma", 0.5, None)]))
    assert memory.floor(1000) == 300 and memory.floor(200) == 200
    assert memory.floor(None) is None
    assert _on_other_thread(lambda: memory.floor(1000)) == 1000
    split.closed = True
    assert memory.floor(1000) == 1000
    del split
    assert memory.floor(1000) == 1000                 # the split is gone


def test_a_short_follower_moves_the_prefill_and_admission_reads_and_not_the_governors(
        bound, monkeypatch):
    """On the split engine thread the prefill caps and the admission
    projection read the least headroom of the split's Macs. The governor
    sheds and evicts on this Mac only, so it reads this Mac's own."""
    import mlx.core as mx

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.governor as gov
    import gmlx.serve.memory as sm
    from gmlx.stream import budget
    from test_admit_gate import FakeGen, _pending

    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 64e9)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 4e9)
    monkeypatch.delenv("GMLX_MTP_SEED_SCORE_CAP_GB", raising=False)
    g = FakeGen(rows=1)
    sm.update_kv_rates(g)

    def reads():
        verdict = sm.project_admission(g, [_pending(2, 300, 200)])
        return {"split": pd.split_headroom_bytes(), "seed cap": pd._seed_cap_bytes(),
                "admission": verdict[1:], "follower": verdict.peer,
                "governor": gov._headroom_and_ws(0.05),
                "governor tick": budget.governor_headroom_bytes(),
                "local": pd.headroom_bytes()}
    alone = reads()
    assert alone["split"] == alone["local"] > 1e9
    monkeypatch.setattr(g.model, "_gmlx_split", bound(_Split([("beta", 1.0, 1e6)])),
                        raising=False)
    short = reads()
    for k in ("governor", "governor tick", "local"):
        assert short[k] == alone[k], k
    assert short["split"] == 1e6 and short["seed cap"] < alone["seed cap"]
    # The admission keeps this Mac's pair and carries the follower's apart.
    assert alone["follower"] is None and short["admission"] == alone["admission"]
    assert short["follower"][1] == 1e6 and short["follower"][2].endswith(" on beta")
    assert _on_other_thread(pd.split_headroom_bytes) == alone["local"]


def test_an_admission_names_the_follower_with_the_least_room(bound):
    # No split: today's numbers.
    model = SimpleNamespace()
    assert memory.split_admission(model, 10.0, 2.0, 100.0) == (100.0, None)
    split = _Split([("beta", 2.0, 40.0), ("gamma", 0.5, 30.0), ("delta", 1.0, None)])
    model = SimpleNamespace(language_model=SimpleNamespace(model=None, _gmlx_split=split))
    memory.floor(100.0)                               # what this thread last read
    # beta: 2 x 10 + 2 = 22 against 40 leaves 18; gamma: 7 against 30 leaves
    # 23; delta has not reported. This Mac keeps its own headroom, not the
    # floored one.
    assert memory.split_admission(model, 10.0, 2.0, 30.0) == (
        100.0, (22.0, 40.0, "beta", 20.0))
    roomy = _Split([("beta", 1.0, 1000.0)])
    model = SimpleNamespace(_gmlx_split=roomy)
    assert memory.split_admission(model, 10.0, 2.0, 30.0) == (
        100.0, (12.0, 1000.0, "beta", 10.0))
    roomy.closed = True
    assert memory.split_admission(model, 10.0, 2.0, 30.0) == (30.0, None)


def test_the_gate_projects_a_split_models_join_here_and_on_its_tightest_follower(
        bound, monkeypatch):
    """The admit gate's projection of a split model's join: this Mac's
    pair as without a split, and the follower with the least room left
    priced at its share of the new KV and the transient, with no reserve
    of this Mac's, named in its parts."""
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.memory as sm
    from test_admit_gate import FakeGen, _pending

    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 10e9)
    g = FakeGen(rows=1)
    sm.update_kv_rates(g)
    alone = sm.project_admission(g, [_pending(2, 300, 200)])
    projected, head, parts = alone
    assert head == 10e9 and " on " not in parts and alone.peer is None
    monkeypatch.setattr(g.model, "_gmlx_split", _Split([("beta", 1.0, 1e6)]),
                        raising=False)
    split = sm.project_admission(g, [_pending(2, 300, 200)])
    assert tuple(split) == (projected, head, parts)
    theirs, room, named = split.peer
    assert room == 1e6 and named.endswith(" on beta") and "reserve" not in named
    words = parts.split()                    # kv K + transient T + reserve R
    assert named == f"kv {words[1]} + transient {words[4]} on beta"
    assert 0 < theirs <= projected


def test_a_node_reports_its_own_headroom_whatever_split_its_thread_runs(bound, monkeypatch):
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 64e9)
    bound(_Split([("beta", 1.0, 5)]))
    report = _on_other_thread(memory.node_memory_report)
    assert report["headroom_bytes"] > 1e9 and set(report) == {"headroom_bytes", "wired_bytes"}


def test_a_split_models_prefill_sizing_reads_its_followers_and_lets_go_after(monkeypatch):
    """A prefill chunk of a split model runs on every Mac of the split, so
    its sizing reads the followers' headroom; the thread is bound to the
    split only while it sizes the chunk."""
    split = _Split([("beta", 1.0, 1e6)])
    seen = []

    def size_chunk(model, profile, base, depth, cols, cut, rows, request=None):
        seen.append((memory.bound_split(), pd.split_headroom_bytes()))
        return base, base, False
    monkeypatch.setattr(pd, "size_chunk", size_chunk)
    monkeypatch.setattr(pd, "_enabled", lambda: True)
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, cache: None)
    batch = SimpleNamespace(prefill_step_size=512, prompt_cache=[], _inputs_embeds=None,
                            model=SimpleNamespace(_model=SimpleNamespace(_gmlx_split=split)))
    assert pd.decayed_for_batch(batch) == 512
    batch.model = SimpleNamespace()
    assert pd.decayed_for_batch(batch) == 512
    assert seen == [(split, 1e6), (None, 10e9)] and memory.bound_split() is None


class _SpyLock:
    """A lock that names each thread that comes to take it."""

    def __init__(self, on_enter):
        self._lock = threading.Lock()
        self._on_enter = on_enter

    def locked(self):
        return self._lock.locked()

    def __enter__(self):
        self._on_enter(threading.current_thread().name)
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False


def test_a_measure_that_finds_a_clear_running_waits_for_it(monkeypatch):
    """A take landed. One measure clears MLX's cache for it; another that
    comes while that clear runs waits for it to end, under the clear's own
    lock, and clears nothing again: it never reads the landed buffers as
    used. With nothing landed since, a measure clears nothing."""
    import mlx.core as mx

    inside, release, second_waits = (threading.Event() for _ in range(3))
    done: list = []

    def clear():
        inside.set()
        assert release.wait(30)
        done.append("cleared")
    monkeypatch.setattr(mx, "clear_cache", clear)
    monkeypatch.setattr(memory, "_dirty", False)
    monkeypatch.setattr(memory, "_CLEAR_LOCK", _SpyLock(
        lambda name: second_waits.set() if name == "second" else None))
    memory.note_landed()
    got: dict = {}

    def measure(name):
        cleared = memory.clear_if_dirty()
        got[name] = (cleared, list(done))
    first = threading.Thread(target=measure, args=("first",), name="first")
    first.start()
    assert inside.wait(30)
    second = threading.Thread(target=measure, args=("second",), name="second")
    second.start()
    assert second_waits.wait(30)
    release.set()
    first.join(30)
    second.join(30)
    assert got == {"first": (True, ["cleared"]), "second": (False, ["cleared"])}
    assert memory.clear_if_dirty() is False and done == ["cleared"]


# H4: Hybrid state-only coordinators and window-skewed splits price each
# follower directly from its own layers' KV costs.

def test_split_admission_prices_state_only_coordinator_and_deep_window_skew(
        bound, monkeypatch):
    import mlx.core as mx

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.memory as sm
    from gmlx.cache.kv_cache import ArraysCache, BatchRotatingKVCache
    from gmlx.serve.mem_preflight import FixedRows
    from test_admit_gate import FakeBatch, FakeGen, _pending

    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 10e9)

    # Part 1: State-only coordinator (ArraysCache only, no KV layers) + full-attention follower.
    state_cache = ArraysCache(size=2)
    state_cache[0] = mx.zeros((1, 8, 64), mx.float16)
    remote = SimpleNamespace(cluster_remote=True)
    g = FakeGen(rows=1)
    g._generation_batch = FakeBatch([100], [state_cache, remote])

    class _PricedSplit(_Split):
        def __init__(self, peers, kv_costs):
            super().__init__(peers)
            self._kv_costs = kv_costs

        def peer_kv_costs(self):
            return list(self._kv_costs)

    split = _PricedSplit(
        [("beta", 1.0, 50e6)],
        [("beta", ((None, 4096.0), (FixedRows(1), 1024.0)), 500_000, 50e6)],
    )
    monkeypatch.setattr(g.model, "_gmlx_split", split, raising=False)
    verdict = sm.project_admission(g, [_pending(2, 300, 200)])
    assert verdict is not None
    assert g._kq_admit_kv_rates == {} and g._kq_admit_state_only is True
    assert verdict.peer is not None
    theirs, room, named = verdict.peer
    # width=2, tokens=500 -> beta total = 2 * (4096 * 500 + 1024 * 1) = 4,098,048 - 500,000 live
    assert room == 50e6 and named.endswith(" on beta")
    assert theirs >= 3_598_048.0

    # Part 2: Sliding-only coordinator (window=128) + full-attention follower across deep context.
    monkeypatch.setattr(pd, "score_transient_bytes", lambda *a, **k: 0.0)
    rot = BatchRotatingKVCache(max_size=128, left_padding=[0])
    k = mx.zeros((1, 2, 128, 16), mx.float16)
    rot.update_and_fetch(k, k)
    g2 = FakeGen(rows=1)
    g2._generation_batch = FakeBatch([128], [rot, remote])
    split2 = _PricedSplit(
        [("beta", 1.0, 500e6)],
        [("beta", ((None, 2048.0),), 0, 500e6)],
    )
    monkeypatch.setattr(g2.model, "_gmlx_split", split2, raising=False)
    short_v = sm.project_admission(g2, [_pending(2, 64, 64)])
    deep_v = sm.project_admission(g2, [_pending(2, 2000, 2000)])
    assert short_v is not None and deep_v is not None
    assert short_v.peer is not None and deep_v.peer is not None
    from gmlx.cache.kv_append import grid_capacity

    # Coordinator is sliding-window capped at 128, while follower scales on
    # kv_append.grid_capacity.
    assert deep_v[0] == pytest.approx(short_v[0])
    assert deep_v.peer[0] - short_v.peer[0] == pytest.approx(
        2 * 2048.0 * (grid_capacity(4000, 256) - grid_capacity(128, 256))
    )
    # Unaligned token count (100) rounds up to 256-token step matching live_kv.
    split_step = _PricedSplit(
        [("beta", 1.0, 500e6)],
        [("beta", ((None, 2048.0),), 256 * 2048.0, 500e6)],
    )
    _, peer_step = memory.split_admission(
        SimpleNamespace(_gmlx_split=split_step), 0.0, 0.0, 1e9,
        width=2, tokens=100, live_rows=1,
    )
    assert peer_step is not None and peer_step[3] == pytest.approx(256 * 2048.0)


# M8 & M9: fused_attention_profile skips cluster_remote entries (requiring >= 1
# local cache), and fit_cut / prefill_plan bind cluster_split_of(model).

def test_fused_attention_profile_skips_remote_and_fit_cut_and_prefill_plan_bind_split(
        monkeypatch):
    from gmlx.cache.kv_cache import KVCache
    from gmlx.gen import prefill_plan as pp

    # M8: RemoteSegmentCache stand-in alongside local KVCache still resolves profile.
    monkeypatch.setattr(pd, "cpu_default_device", lambda: False)
    monkeypatch.setattr(pd, "_attention_head_dims", lambda model: [128])
    monkeypatch.setattr(pd, "fused_min_rows", lambda d: 128)
    monkeypatch.setattr(pd, "score_heads", lambda model: 8)
    remote = SimpleNamespace(cluster_remote=True)
    prof = pd.fused_attention_profile(SimpleNamespace(), [KVCache(), remote])
    assert prof is not None and prof.fused_min_step == 128
    # Only remote caches -> None (at least one local cache required).
    assert pd.fused_attention_profile(SimpleNamespace(), [remote]) is None

    # M9: fit_cut and prefill_plan bind cluster_split_of(model) around headroom reads.
    split = _Split([("beta", 1.0, 1e6)])
    model = SimpleNamespace(_gmlx_split=split, args=SimpleNamespace(num_attention_heads=8))
    seen_fit: list = []
    monkeypatch.setattr(pd, "_enabled", lambda: True)
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 64e9)
    monkeypatch.setattr(
        pd, "resolve_score_profile",
        lambda m, c: pd.ScoreTransientProfile(heads=8, bytes_per_elem=2, fused_min_step=128),
    )

    def spy_decayed(base, depth, heads, profile=None):
        seen_fit.append((memory.bound_split(), pd.split_headroom_bytes()))
        return base

    monkeypatch.setattr(pd, "decayed_step", spy_decayed)
    batch = SimpleNamespace(model=model, prompt_cache=[KVCache()])
    assert pd.fit_cut(batch, 64) == 64
    assert seen_fit == [(split, 1e6)] and memory.bound_split() is None

    seen_fit.clear()
    import mlx.core as mx
    monkeypatch.setattr(mx, "clear_cache", lambda: None)
    plan = pp.prefill_plan(model, V=32000, streaming=False)
    assert plan["headroom_gb"] == pytest.approx(1e6 / 1e9)
    assert seen_fit == [(split, 1e6)] and memory.bound_split() is None


# split_admission subtracts follower live_bytes (excluding peer APC snapshots),
# and update_kv_rates tracks live_depth from cluster_remote caches on state-only
# coordinators.

def test_split_admission_uses_live_bytes_not_snapshots_and_tracks_remote_live_depth(
        monkeypatch):
    import mlx.core as mx
    import gmlx.serve.memory as sm
    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.cluster.coordinator import Split
    from gmlx.cluster.hop import Hop
    from test_admit_gate import FakeBatch, FakeGen, _pending

    # (a) Split.peer_kv_costs reports hop.live_bytes, never hop.cache_bytes
    # (which includes APC snapshots on the follower).
    fake_link = SimpleNamespace(peer="beta", on_evicted=None)
    hop = Hop(fake_link, 1, 2, 4)
    hop.headroom_bytes = int(500e6)
    hop.cache_bytes = 10_000_000   # 9.5 MB snapshots + 0.5 MB live
    hop.live_bytes = 500_000       # only 0.5 MB live batch KV
    sp = object.__new__(Split)
    sp.hops = [hop]
    sp._peer_kv_costs = [((None, 2048.0),)]
    sp.closed = False
    sp._shares = [1.0]
    costs = sp.peer_kv_costs()
    assert costs == [("beta", ((None, 2048.0),), 500_000.0, int(500e6))]

    # (b) State-only coordinator (ArraysCache local + RemoteSegmentCache remote at
    # depth 16384): update_kv_rates must record live_depth=16384 so joining a short
    # 100-token candidate prices the 16384-token batch padding expansion on the follower.
    import gmlx.gen.prefill_decay as prefill_decay
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.setattr(mem_ceiling, "split_headroom_bytes", lambda: 1e12)
    monkeypatch.setattr(prefill_decay, "score_transient_bytes", lambda *a, **k: 0.0)
    ac = ArraysCache(1)
    ac[0] = mx.zeros((1, 4, 8), mx.float16)
    mx.eval(ac[0])
    remote = SimpleNamespace(
        cluster_remote=True,
        admit_bytes=lambda: (0, 0, 0),
        size=lambda: 16384,
    )
    g = FakeGen(rows=1)
    g._generation_batch = FakeBatch([16384], [ac, remote])
    monkeypatch.setattr(g.model, "_gmlx_split", sp, raising=False)
    sm.update_kv_rates(g)
    assert g._kq_admit_live_depth == 16384
    v = sm.project_admission(g, [_pending(2, 50, 50)])
    assert v is not None and v.peer is not None
    from gmlx.cache.kv_append import grid_capacity

    # width=2, tokens=max(16384, 100)=16384 -> total = 2 * 2048 * grid_capacity(16384, 256) - 500_000.
    assert v.peer[0] == pytest.approx(2 * 2048.0 * grid_capacity(16384, 256) - 500_000.0)


def test_fixed_rows_boot_rates_and_state_only_slack_and_governor_demand(monkeypatch):
    import gmlx.gen.prefill_decay as prefill_decay
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as cap
    import gmlx.serve.governor as gov
    import gmlx.serve.memory as sm
    from gmlx.serve.mem_preflight import FixedRows
    from test_admit_gate import FakeGen, _pending

    monkeypatch.setattr(mem_ceiling, "split_headroom_bytes", lambda: 1e12)
    monkeypatch.setattr(prefill_decay, "score_transient_bytes", lambda *a, **k: 0.0)
    monkeypatch.setattr(_mem_policy, "join_reserve_bytes", lambda *a, **k: 0.0)
    monkeypatch.setattr(
        cap, "boot_kv_rates",
        lambda model: {
            "state": {"rate": 50_000_000.0, "window": FixedRows(1)},
            "kv": {"rate": 1024.0, "window": None},
        },
    )

    # Cold boot_kv_rates with FixedRows(1): project_admission prices FixedRows(1)
    # per row (not times tokens), and admission_slack_bytes / _demand_bytes
    # exclude FixedRows(1) from per-token rate sums.
    from test_admit_gate import FakeBatch

    g_cold = FakeGen(rows=1)
    g_cold._generation_batch = FakeBatch([100], [])
    verdict = sm.project_admission(g_cold, [_pending(2, 500, 500)])
    assert verdict is not None
    # width=2, tokens=1000 rounded up to 256-token step block (1024):
    # 2 * (50_000_000 * 1 + 1024 * 1024) = 102_097_152 (FixedRows(1) stays 1).
    assert verdict[0] == pytest.approx(2 * (50_000_000.0 + 1024.0 * 1024))
    # Also verify model_now self-consistency rescale does not blow up FixedRows(1).
    g_cold._kq_admit_live_bytes = 50_000_000.0 + 1024.0 * 500
    g_cold._kq_admit_live_depth = 500
    verdict2 = sm.project_admission(g_cold, [_pending(2, 500, 500)])
    assert verdict2 is not None
    assert verdict2[0] == pytest.approx(
        2 * (50_000_000.0 + 1024.0 * 1024) - (50_000_000.0 + 1024.0 * 500)
    )
    assert sm.admission_slack_bytes(g_cold, 1) == pytest.approx(1024.0 * 2 * sm._STEP_BLOCK)
    st_cold = gov._state(g_cold)
    st_cold.tok_ema = 10.0
    rate_cold, _ = gov._demand_bytes(g_cold, st_cold)
    assert rate_cold == pytest.approx(1024.0 * 1 * 10.0)

    # State-only coordinator (_kq_admit_state_only=True, _kq_admit_kv_rates={}):
    # neither admission_slack_bytes nor _demand_bytes falls back to boot_kv_rates.
    g_state = FakeGen(rows=2)
    g_state._kq_admit_kv_rates = {}
    g_state._kq_admit_state_only = True
    assert sm.admission_slack_bytes(g_state, 1) == 0.0
    st_state = gov._state(g_state)
    st_state.tok_ema = 10.0
    rate_state, _ = gov._demand_bytes(g_state, st_state)
    assert rate_state == 0.0


def test_preflight_and_prefill_room_credit_idle_peer_segments_and_split_request_held(
        monkeypatch):
    import mlx.core as mx

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.mem_preflight as mp
    from gmlx.cache.kv_cache import KVCache
    from gmlx.serve.residency_types import SEGMENT_KIND
    from test_residency import GB, make_pool

    _, pool, _ = make_pool(64, {})
    local_m = SimpleNamespace(parameters=lambda: {})
    seg_m = SimpleNamespace(parameters=lambda: {})
    seg_entry = pool._new_entry(
        ("seg", "/peer.gguf"), "/peer.gguf", 25 * GB, None, kind=SEGMENT_KIND,
        segment=SimpleNamespace(model=seg_m, live=0, cache_bytes=0, stopped=False),
    )
    with pool._lock:
        pool._entries[seg_entry.cache_key] = seg_entry
        pool._publish()
    monkeypatch.setattr(memory, "_pool", lambda: pool)
    monkeypatch.setattr(mem_ceiling, "cap_applies", lambda: True)
    monkeypatch.setattr(mem_ceiling, "wired_cap_bytes", lambda *a, **k: float(48 * GB))
    monkeypatch.setattr(mem_ceiling, "_UNTRACKED_WEIGHTS", {})
    monkeypatch.setattr(pd, "_RESIDENT", {})
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)

    # Register zero-copy weights for both local (20 GB) and idle peer segment (25 GB),
    # plus resident model weights in prefill_decay._RESIDENT.
    pd.set_untracked_weights_owner("local_owner")
    pd.note_untracked_weights(float(20 * GB), "local_key")
    pd.set_untracked_weights_owner(seg_entry.cache_key)
    pd.note_untracked_weights(float(25 * GB), "peer_key")
    pd.set_untracked_weights_owner(None)
    pd.note_resident_model(local_m, nbytes=float(20 * GB))
    pd.note_resident_model(seg_m, nbytes=float(25 * GB))
    try:
        # Idle peer segment's 25 GB is credited back to available_drained_bytes and prefill_room_bytes.
        avail_idle = mp.available_drained_bytes()
        room_idle = pd.prefill_room_bytes()
        assert avail_idle is not None and avail_idle > 20 * GB
        assert room_idle == pytest.approx(float(48 * GB - 20 * GB))

        # Once the peer segment becomes busy (busy > 0), it is no longer sheddable/credited.
        seg_entry.busy = 1
        seg_entry.segment.live = 1
        avail_busy = mp.available_drained_bytes()
        room_busy = pd.prefill_room_bytes()
        assert avail_busy is not None and avail_idle - avail_busy == pytest.approx(float(25 * GB))
        assert room_busy == pytest.approx(float(48 * GB - 45 * GB))

        # Excluding an idle segment owner or model id that is not yet/no longer in
        # _UNTRACKED_WEIGHTS or _RESIDENT must never over-credit or go negative.
        assert pd.untracked_weight_bytes_excluding({("missing", "owner")}) == pytest.approx(
            float(45 * GB)
        )
        assert pd.untracked_weight_bytes_excluding(
            {seg_entry.cache_key, ("missing", "owner")}
        ) == pytest.approx(float(20 * GB))
        seg_entry.busy = 0
        seg_entry.segment.live = 0
        pd.forget_resident_model(id(seg_m))
        assert pd.prefill_room_bytes() == pytest.approx(float(48 * GB - 20 * GB))
    finally:
        pd.forget_untracked_weights("local_owner")
        pd.forget_untracked_weights(seg_entry.cache_key)
        pd.forget_resident_model(id(local_m))
        pd.forget_resident_model(id(seg_m))

    # Split request_held_bytes probes local stack geometry and skips remote stand-ins.
    cfg = SimpleNamespace(
        model_type="llama",
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        hidden_size=128,
    )
    remote = SimpleNamespace(kv_policy_exempt=True, cluster_remote=True)
    whole_m = SimpleNamespace(config=cfg, make_cache=lambda: [KVCache() for _ in range(4)])
    split_m = SimpleNamespace(
        config=cfg,
        _gmlx_split=SimpleNamespace(closed=False),
        make_cache=lambda: [KVCache(), remote],
    )
    whole_held = pd.request_held_bytes(whole_m, 256, 0)
    split_held = pd.request_held_bytes(split_m, 256, 0)
    assert whole_held > 0 and split_held == pytest.approx(whole_held / 4)


def test_project_admission_binds_cluster_split_for_score_transient_only(monkeypatch):
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.memory as sm
    from test_admit_gate import FakeGen, _pending

    local_head = 40e9
    peer_head = 10e9
    split = _Split([("beta", 1.0, peer_head)])
    seen_bound: list = []

    def spy_transient(model, cache, depth, **kw):
        seen_bound.append((memory.bound_split(), pd.split_headroom_bytes()))
        return 1e9

    monkeypatch.setattr(pd, "headroom_bytes", lambda: local_head)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: local_head)
    monkeypatch.setattr(pd, "score_transient_bytes", spy_transient)
    monkeypatch.setattr(_mem_policy, "join_reserve_bytes", lambda *a, **k: 0.0)
    g = FakeGen(rows=1)
    monkeypatch.setattr(g.model, "_gmlx_split", split, raising=False)
    verdict = sm.project_admission(g, [_pending(2, 500, 500)])
    assert verdict is not None
    # score_transient_bytes saw the bound split and floored headroom (peer_head).
    assert seen_bound == [(split, peer_head)]
    # verdict[1] remains THIS Mac's local headroom, not the tighter follower's.
    assert verdict[1] == pytest.approx(local_head)
    assert memory.bound_split() is None

    # A5: mem_preflight._need_bytes checks KV bytes alone up front and does not
    # invoke score_transient_bytes.
    import gmlx.serve.mem_preflight as mp

    seen_bound.clear()
    monkeypatch.setattr(pd, "drafter_held_bytes", lambda model, n_toks: 0.0)
    assert mp._need_bytes(g.model, [], 500) == 0.0
    assert seen_bound == []
    assert memory.bound_split() is None


def test_split_admission_zeroes_state_only_peer_transient_and_caps_stale_live_bytes():
    """A state-only follower (FixedRows only) gets 0 attention transient, a
    stale hop.live_bytes from a wider prior batch is capped at live_rows *
    per_row, and Hop.cache_op refreshes hop.live_bytes from reply meta."""
    from gmlx.cluster.hop import Hop
    from gmlx.cluster.protocol import Op
    from gmlx.serve.mem_preflight import FixedRows

    class _StateSplit:
        closed = False

        @staticmethod
        def peer_kv_costs():
            return [("beta", ((FixedRows(1), 1024.0),), 10_000_000.0, 50e6)]

        @staticmethod
        def peer_shares():
            return []

    model = SimpleNamespace(_gmlx_split=_StateSplit())
    # live_rows=1, width=2, per_row=1024 -> total=2048, capped already=1024 (not 10 MB),
    # state-only follower transient=0 (not coordinator's 5 GB).
    _, best = memory.split_admission(
        model, 0.0, 5e9, 40e9, width=2, tokens=100, live_rows=1
    )
    assert best is not None
    projected, room, name, kv = best
    assert name == "beta" and room == 50e6
    assert kv == pytest.approx(1024.0)
    assert projected == pytest.approx(1024.0)

    # Hop.cache_op updates hop.live_bytes when reply meta carries live_bytes.
    fake_link = SimpleNamespace(
        peer="beta",
        on_evicted=None,
        request=lambda op, **kw: SimpleNamespace(meta={"handle": 1, "live_bytes": 123456}),
    )
    hop = Hop(fake_link, 1, 2, 4)
    hop.cache_op(Op.CACHE_MAKE)
    assert hop.live_bytes == 123456


def test_follower_snapshot_bytes_report_and_count_in_split_admission_only(bound, monkeypatch):
    """Followers report snapshots_ready_bytes beside headroom_bytes on cache ops
    and FORWARD; split_admission counts them as room on both peer_kv_costs and
    peer_shares paths while memory.floor keeps raw headroom_bytes."""
    import mlx.core as mx

    from gmlx.cluster import host as H, protocol
    from gmlx.cluster.coordinator import Split
    from gmlx.cluster.hop import Hop
    from gmlx.cluster.protocol import Op

    # Hosting._snapshot_bytes reads pool.snapshot_bytes() safely.
    hosting = object.__new__(H.Hosting)
    hosting.pool = SimpleNamespace(snapshot_bytes=lambda: 700_000_000)
    assert hosting._snapshot_bytes() == 700_000_000

    # Hosting._cache emits snapshots_ready_bytes beside raw headroom_bytes.
    monkeypatch.setattr(H, "_headroom", lambda: 100_000_000)
    fake_host = SimpleNamespace(
        stopped=False, live_bytes=50_000_000,
        call=lambda fn, **_k: fn(),
        op=lambda *_a, **_k: {"handle": 1},
    )
    fake_link = SimpleNamespace(models={1: SimpleNamespace(segment=fake_host)}, handles={})
    hosting._link = lambda _s: fake_link
    hosting._lock = threading.Lock()
    hosting._ids = iter(range(1, 100))
    hosting.pool.snapshot_bytes = lambda: 700_000_000
    hosting.pool.segment_rows = lambda _e, _d: True
    sess = SimpleNamespace(epoch=1)
    req = protocol.Frame(op=Op.CACHE_MAKE, seq=1, model=1, handle=0, meta={})
    rep = hosting._cache(sess, req)
    assert rep.meta["headroom_bytes"] == 100_000_000
    assert rep.meta["snapshots_ready_bytes"] == 700_000_000

    # Hosting._forward emits snapshots_ready_bytes beside raw headroom_bytes.
    monkeypatch.setattr(
        memory, "node_memory_report",
        lambda: {"headroom_bytes": 100_000_000, "wired_bytes": 200_000_000},
    )
    fwd_host = SimpleNamespace(
        stopped=False, live_bytes=50_000_000, cache_bytes=750_000_000,
        forward=lambda *_a: ([protocol.Tensor.from_mx(mx.zeros((1, 1, 4), mx.float32),
                                                      protocol.ROLE_HIDDEN)], {}),
        run=lambda fn, **_k: SimpleNamespace(
            result=fn(), queued_ns=0, started_ns=1, ended_ns=2),
    )
    fake_link.models[1] = SimpleNamespace(segment=fwd_host)
    hosting.listener = SimpleNamespace(timeouts=SimpleNamespace(timeout_s=5.0))
    fwd_req = protocol.Frame(
        op=Op.FORWARD, seq=2, model=1, handle=0,
        tensors=[protocol.Tensor.from_mx(mx.zeros((1, 1, 4), mx.float32),
                                         protocol.ROLE_HIDDEN)],
        meta={},
    )
    fwd_rep = hosting._forward(sess, fwd_req)
    assert fwd_rep.meta["headroom_bytes"] == 100_000_000
    assert fwd_rep.meta["snapshots_ready_bytes"] == 700_000_000

    # Hop tracks snapshots_ready_bytes and ignores invalid values / resets on FORWARD.
    replies = [
        SimpleNamespace(meta={"headroom_bytes": 100, "snapshots_ready_bytes": 700,
                              "live_bytes": 10}),
        SimpleNamespace(meta={"headroom_bytes": 100, "snapshots_ready_bytes": True}),
        SimpleNamespace(meta={"headroom_bytes": 100, "live_bytes": 10},
                        stats=None,
                        tensors=[protocol.Tensor.from_mx(mx.zeros((1, 1, 4), mx.float32),
                                                         protocol.ROLE_HIDDEN)]),
    ]
    idx = [0]
    hop_link = SimpleNamespace(
        peer="beta", on_evicted=None,
        request=lambda op, **kw: replies[idx.__setitem__(0, idx[0] + 1) or (idx[0] - 1)],
    )
    hop = Hop(hop_link, 1, 2, 4)
    hop.cache_op(Op.CACHE_MAKE)
    assert hop.headroom_bytes == 100 and hop.snapshots_ready_bytes == 700
    hop.cache_op(Op.CACHE_RESERVE)
    assert hop.snapshots_ready_bytes == 700
    hop.run(mx.zeros((1, 1, 4), mx.float32), {}, None)
    assert hop.headroom_bytes == 100 and hop.snapshots_ready_bytes == 0

    # Split.peer_snapshot_bytes feeds split_admission (peer_shares and
    # peer_kv_costs), while memory.floor keeps raw headroom_bytes.
    split = object.__new__(Split)
    split.hops = [hop]
    split._shares = [1.0]
    split._peer_kv_costs = None
    split.closed = False
    hop.headroom_bytes = 100
    hop.snapshots_ready_bytes = 700
    hop.live_bytes = 0
    assert split.peer_snapshot_bytes() == {"beta": 700}
    model = SimpleNamespace(_gmlx_split=split)
    bound(split)
    assert memory.floor(1000) == 100
    assert hop.headroom_bytes == 100
    local, best = memory.split_admission(model, 300.0, 50.0, 1000.0)
    assert local == 1000.0 and best == (350.0, 800.0, "beta", 300.0)

    # Same on the peer_kv_costs path.
    split._peer_kv_costs = [[(None, 2.0)]]
    local2, best2 = memory.split_admission(
        model, 0.0, 50.0, 1000.0, width=1, tokens=100, live_rows=0
    )
    assert local2 == 1000.0 and best2 is not None
    assert best2[1] == 800.0 and best2[2] == "beta"


def test_moe_prefill_chunk_stays_stock_when_follower_raw_headroom_is_under_floor(
        bound, monkeypatch):
    """A follower under the MoE wide-chunk floor stays on the stock 2048 chunk
    even when it holds 40 GiB of evictable snapshots."""
    from gmlx.cluster.coordinator import Split
    from gmlx.cluster.hop import Hop

    hop = Hop(SimpleNamespace(peer="beta", on_evicted=None), 1, 2, 4)
    hop.headroom_bytes = 8 << 30
    hop.snapshots_ready_bytes = 40 << 30
    split = object.__new__(Split)
    split.hops = [hop]
    split._shares = [1.0]
    split._peer_kv_costs = None
    split.closed = False
    model = SimpleNamespace(_gmlx_split=split)
    bound(split)

    monkeypatch.setattr(pd, "_wide_step", lambda: 4096)
    monkeypatch.setattr(pd, "_enabled", lambda: True)
    monkeypatch.setattr(pd, "_moe_widths", lambda _m: (64, 2))
    monkeypatch.setattr(pd, "_headroom_bytes", lambda: 64 << 30)
    monkeypatch.setattr("gmlx.stream.expert_streaming.experts_streamed", lambda _m: False)

    assert pd.moe_base_step(model, rows=1) is None
    hop.headroom_bytes = 25 << 30
    assert pd.moe_base_step(model, rows=1) == 4096
