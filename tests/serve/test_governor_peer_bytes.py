"""Cluster peer memory reclaim: snapshots, idle segments, teardown accounting,
and kernel-floor interaction.

CPU only: each segment is a real pool entry with its own thread, the snapshot
store is a stand-in, and the headroom/kernel counters are scripted from what
each holder gave back."""
from __future__ import annotations

import contextlib
import importlib
import threading
from types import SimpleNamespace

import mlx.core as mx
import pytest

import gmlx.gen.prefill_decay as pd
import gmlx.memory.ceiling as mem_ceiling
import gmlx.memory.policy as gov
import gmlx.memory.reclaim as cm
from gmlx.serve.residency import SEGMENT_KIND
from test_residency import GB, acquire, make_pool
from test_residency_segment import _segment, _spec

pytestmark = pytest.mark.host_gb(64)


class _Snapshots:
    """Snapshots held for peers, oldest first, each freed whole."""

    def __init__(self, *sizes_gb):
        self.held = [int(g * GB) for g in sizes_gb]
        self.evicted: list = []

    def nbytes(self):
        return sum(self.held)

    def pending(self, owner=cm.ANY):
        return 0

    def evict(self, want, owner=None):
        freed = 0
        while self.held and freed < want:
            n = self.held.pop(0)
            self.evicted.append(n)
            freed += n
        return freed, 0


class _Registered:
    """A registered local cache: its bytes, and each fraction asked of it."""

    def __init__(self, gb):
        self.held = float(gb * GB)
        self.asked: list = []

    def nbytes(self):
        return self.held

    def evict(self, fraction):
        self.asked.append(fraction)
        n = fraction * self.held
        self.held -= n
        return n


@pytest.fixture
def rig(monkeypatch):
    """A residency pool to host peer segments in, and an empty reclaim state."""
    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    monkeypatch.setattr(cm, "_REG", {})
    monkeypatch.setattr(cm, "_PARTICIPANTS", {})
    monkeypatch.setattr(cm, "_dirty", False)
    for name in ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS",
                 "_STREAMED_TRACKED", "_STREAMED_CAP", "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "_WEIGHTS_OWNER", None)
    _, pool, _ = make_pool(64, {"/own.gguf": 1})
    monkeypatch.setattr(cm, "_pool", lambda: pool)
    monkeypatch.setattr(cm, "_snapshots", None)
    cm.reset_reclaim_stats()
    gov.reset_pressure_state()
    yield SimpleNamespace(pool=pool, mp=monkeypatch)
    _landed()


def _landed():
    """Wait for the teardowns of the segments reclaim took."""
    for t in threading.enumerate():
        if t.name == "gmlx-segment-shed":
            t.join(30)
            assert not t.is_alive()


@contextlib.contextmanager
def _teardowns_held(pool):
    """Hold segment teardowns at their start, as a slow stop would."""
    go = threading.Event()

    def seam(name):
        if (name == "teardown"
                and threading.current_thread().name == "gmlx-segment-shed"):
            assert go.wait(30)
    pool._seam = seam
    try:
        yield
    finally:
        go.set()
        _landed()
        pool._seam = None


def _peers(rig, snaps=(), segs=()):
    """Snapshots held for peers and their idle segments, LRU first."""
    store = _Snapshots(*snaps) if snaps else None
    cm.set_snapshot_store(store)
    entries = [_segment(rig.pool, f"/peer{i}.gguf", gb)
               for i, gb in enumerate(segs)]
    return store, entries


def _peer_segment(rig, path, weight_gb, kv_gb=0.0, zero_copy=True):
    """An idle peer segment priced at ``weight_gb`` of layers and ``kv_gb``
    of KV room, zero-copy or copied."""
    def load(spec):
        if zero_copy:
            pd.note_untracked_weights(spec.weight_bytes, key=("layers", path))
    spec, _ = _spec(path, weight_gb, kv_gb, load=load)
    entry = rig.pool.acquire(path, None, SEGMENT_KIND, cache_key_extra=(2, 4),
                             build_spec=spec)
    entry.segment.count_rows = lambda d: rig.pool.segment_rows(entry, d)
    rig.pool.release(entry)
    return entry


def _governed(rig, segs=(), head_gb=28.0, kernel_gb=40.0, floor_gb=0.0,
              raised=True):
    """Script tick counters for a 2-row decode from what ``segs`` hold."""
    import gmlx.serve.tick_guard as tg
    from test_governor import FakeGen as DecodeGen

    box = SimpleNamespace(head=head_gb * GB, active=20e9, kernel=kernel_gb * GB,
                          mem=0, cache=7)
    copies = {}
    for e in segs:
        _, held = pd.untracked_weight_bytes_of(e.cache_key)
        copies[id(e)] = e.segment.spec.weight_bytes - held

    def active():
        return box.active + sum(copies[id(e)] + e.segment.cache_bytes
                                for e in segs if e.segment.model is not None)
    a0, u0 = active(), pd.untracked_weight_bytes()

    def left():
        return (u0 - pd.untracked_weight_bytes()) + (a0 - active())

    rig.mp.setattr(mem_ceiling, "macos_headroom_bytes",
                   lambda: box.head + left())
    rig.mp.setattr(mem_ceiling, "macos_gpu_limit_bytes", lambda: 120e9)
    rig.mp.setattr(mx, "get_active_memory", active)
    rig.mp.setattr(mx, "get_peak_memory", active)
    rig.mp.setattr(mx, "reset_peak_memory", lambda: None)
    rig.mp.setattr(mx, "clear_cache", lambda: None)
    rig.mp.setattr(mx, "device_info", lambda *a, **k: {
        "max_recommended_working_set_size": 120e9, "memory_size": 120e9 / 0.875})
    rig.mp.setattr(mx, "set_memory_limit",
                   lambda v: (box.mem, setattr(box, "mem", v))[0])
    rig.mp.setattr(mx, "set_cache_limit",
                   lambda v: (box.cache, setattr(box, "cache", v))[0])
    rig.mp.setattr(mx, "get_memory_limit", lambda: box.mem)
    rig.mp.setattr(gov, "_wired_limit_raised", lambda: raised)
    rig.mp.setattr(cm, "_maybe_register_apc", lambda g: None)
    rig.mp.setattr(cm, "_maybe_register_arena", lambda g: None)
    rig.mp.setattr(cm, "_maybe_register_snaps", lambda: None)
    rig.mp.setattr(gov, "_kernel_unwired", lambda: box.kernel + left())
    rig.mp.setenv("GMLX_GOV_KERNEL_FLOOR_GB", str(floor_gb))
    rig.mp.delenv("GMLX_OOM_INJECT", raising=False)
    rig.mp.setattr(gov, "_STATS", {k: (0 if isinstance(v, int) else v)
                                   for k, v in gov._STATS.items()})
    failed: list = []
    rig.mp.setattr(tg, "_row_failed_callbacks",
                   [lambda uid, info: failed.append(uid)])
    g = DecodeGen(rows=2, rate=1e9, live=21e9)
    gov._state(g)
    tg_st = tg._state(g)
    tg_st.ledger[0] = tg._Row([1] * 8, 64, {}, None, None)
    tg_st.ledger[1] = tg._Row([1] * 4, 64, {}, None, None)
    return g, box, failed


def test_step_a_and_c_reclaim_peer_bytes_before_step_d_caches(rig):
    """Step a drops peer snapshots, Step c sheds idle peer segments LRU first,
    and local caches in Step d stay untouched when peer bytes cover the need."""
    rig.mp.setattr(mx, "get_cache_memory", lambda: 0)
    rig.mp.setattr(mx, "clear_cache", lambda: None)
    store, segs = _peers(rig, snaps=(1,), segs=(2, 1))
    reg = _Registered(8)
    cm.register_cache("apc:local", reg.nbytes, reg.evict)
    fa, pa = cm.run_step_a(3 * GB, include_arena=False, set_cache_cap=False)
    assert fa == 1 * GB and pa == 0 and store.held == []
    with _teardowns_held(rig.pool):
        fc, pc = cm.run_step_c(2 * GB, wait_tables=False)
        assert fc == 0 and pc == 2 * GB
        assert cm.peer_pending_bytes() == 2 * GB
    assert [rig.pool._in_pool(e) for e in segs] == [False, True]
    assert reg.asked == []


@pytest.mark.parametrize("raised", [True, False], ids=["raised", "limit-0"])
def test_a_first_floor_dip_frees_its_deficit_from_peer_bytes(rig, raised):
    """The tick's first sample under the kernel floor reclaims peer snapshots
    in Step a before touching local prompt caches in Step d."""
    from test_governor import FakeGen

    rig.mp.setattr(gov, "_wired_limit_raised", lambda: raised)
    rig.mp.setattr(gov, "_ARMED_FLOOR", gov._ARMED_FLOOR)
    rig.mp.setitem(gov._STATS, "kernel_floor", gov._STATS.get("kernel_floor"))
    rig.mp.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "4")
    store, _ = _peers(rig, snaps=(3, 1))
    reg = _Registered(1)
    cm.register_cache("apc:local", reg.nbytes, reg.evict)
    held0 = store.nbytes() + reg.held

    def kernel_unwired():
        return 3.5e9 + held0 - store.nbytes() - reg.held

    rig.mp.setattr(gov, "_kernel_unwired", kernel_unwired)
    rig.mp.setattr(mem_ceiling, "macos_headroom_bytes", lambda: 50 * GB)
    rig.mp.setattr(mx, "clear_cache", lambda: None)
    rig.mp.setattr(mx, "get_cache_memory", lambda: 0)
    g = FakeGen(rows=1)
    st = gov._state(g)
    gov._governor_tick(g)
    assert reg.asked == [] and store.held == [1 * GB]
    assert st.kernel_last == 3.5e9 + 3 * GB
    assert gov._STATS["last_action"] == (
        f"kernel floor reclaim freed {3 * GB / 1e9:.2f} GB")
    assert st.band == gov.ORANGE


def test_a_segment_with_a_live_request_cache_is_no_peer_byte(rig):
    """A segment whose link holds a live request cache is in use between two
    tokens: reclaim neither counts it nor takes it."""
    _, segs = _peers(rig, segs=(2, 2))
    assert rig.pool.segment_rows(segs[0], 1)
    assert cm.peer_reclaimable_bytes() == 2 * GB
    assert cm.evict_peer_bytes(4 * GB) == (0, 2 * GB)
    assert rig.pool._in_pool(segs[0]) and not rig.pool._in_pool(segs[1])
    rig.pool.segment_rows(segs[0], -1)


@pytest.mark.parametrize("server", ["none", "own-models-only"])
def test_no_cluster_means_zero_peer_bytes(monkeypatch, server):
    """With no segment hosted and no snapshot store, peer figures are 0."""
    monkeypatch.delenv("GMLX_GOVERNOR", raising=False)
    monkeypatch.setattr(cm, "_snapshots", None)
    pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
    if server == "none":
        monkeypatch.delattr(pkg, "_kq_residency_pool", raising=False)
    else:
        _, pool, _ = make_pool(64, {"/own.gguf": 4})
        acquire(pool, "/own.gguf")
        monkeypatch.setattr(pkg, "_kq_residency_pool", pool, raising=False)
    assert cm.peer_reclaimable_bytes() == cm.peer_pending_bytes() == 0
    assert cm.evict_peer_bytes(4 * GB) == (0, 0)


@pytest.mark.parametrize("zero_copy", [True, False], ids=["zero-copy", "copies"])
def test_a_teardown_never_counts_a_segments_bytes_twice(rig, zero_copy):
    """A shed segment's take counts its copies and caches only until its host
    drops them, and has landed before its zero-copy weights leave the weight
    estimate."""
    _peer_segment(rig, "/peer0.gguf", 1, zero_copy=zero_copy)
    seen = []
    forget, snaps = pd.forget_untracked_weights, rig.pool._forget_snapshots

    def at_forget(owner):
        seen.append(("weights", pd.untracked_weight_bytes(),
                     cm.peer_pending_bytes()))
        forget(owner)

    def at_snaps(entry):
        seen.append(("dropped", pd.untracked_weight_bytes(),
                     cm.peer_pending_bytes()))
        snaps(entry)

    rig.mp.setattr(pd, "forget_untracked_weights", at_forget)
    rig.mp.setattr(rig.pool, "_forget_snapshots", at_snaps)
    assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 1 * GB)
    _landed()
    w = 1 * GB if zero_copy else 0
    assert seen == [("dropped", w, w), ("weights", w, 0)]


def test_a_segment_whose_teardown_would_free_nothing_is_not_taken(rig):
    """An idle peer segment whose zero-copy layers a model of this Mac's own
    maps too, and which holds no cache, is not shed."""
    seg = _peer_segment(rig, "/peer0.gguf", 1)
    pd.set_untracked_weights_owner("local")
    pd.note_untracked_weights(1 * GB, key=("layers", "/peer0.gguf"))
    pd.set_untracked_weights_owner(None)
    assert cm.peer_reclaimable_bytes() == 0
    assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 0)
    assert rig.pool._in_pool(seg)


def test_a_shed_segments_copies_count_until_its_host_cleared_mlxs_cache(rig):
    """A shed segment's layers held as copies count as pending until its host
    drops them and clears MLX's cache."""
    import gmlx.cluster.host as host_mod

    _peer_segment(rig, "/peer0.gguf", 1, zero_copy=False)
    seen = []
    clear = host_mod._clear_cache

    def at_clear():
        seen.append(rig.pool.shed_segment_bytes())
        clear()

    rig.mp.setattr(host_mod, "_clear_cache", at_clear)
    assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 1 * GB)
    _landed()
    assert seen == [1 * GB] and cm.peer_pending_bytes() == 0


def test_the_kernel_floor_counts_a_teardown_coming_back_as_freed(rig):
    """Under the 4 GB kernel floor, Step c sheds the LRU idle 5 GB peer
    segment and counts its pending teardown as freed when wired limit is
    raised."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 5) for i in range(2)]
    cm.set_snapshot_store(_Snapshots())
    g, _, failed = _governed(rig, segs, head_gb=100, kernel_gb=1.9,
                             floor_gb=4.0)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert "kernel floor reclaim" in gov._STATS["last_action"]
        assert st.floor_prev is None and not rig.pool._in_pool(segs[0])
        gov._governor_tick(g)
        assert failed == [] and rig.pool._in_pool(segs[1])
        assert st.floor_prev is None


def test_at_wired_limit_0_a_teardown_coming_back_is_no_floor_reclaim(rig):
    """At wired limit 0 a peer segment's bytes read as unwired already, so
    its pending teardown does not raise unwired memory on the kernel floor."""
    segs = [_peer_segment(rig, f"/peer{i}.gguf", 5) for i in range(2)]
    cm.set_snapshot_store(_Snapshots())
    g, _, failed = _governed(rig, segs, head_gb=100, kernel_gb=1.9,
                             floor_gb=4.0, raised=False)
    st = gov._state(g)
    with _teardowns_held(rig.pool):
        gov._governor_tick(g)
        assert "kernel floor reclaim" not in gov._STATS["last_action"]
        assert cm.peer_pending_bytes() == 5 * GB
        assert not rig.pool._in_pool(segs[0]) and rig.pool._in_pool(segs[1])
        assert st.floor_prev is not None and failed == []


def test_a_segment_taken_after_its_snapshot_counts_the_snapshot_once(rig):
    """An idle peer segment holding a prefix snapshot counts the snapshot
    once and the segment's own weights once."""
    from gmlx.cluster.host import PeerSnapshots
    from test_residency_segment import _snapshots_only

    seg = _peer_segment(rig, "/peer0.gguf", 1, kv_gb=7)
    _snapshots_only(seg)
    snap = seg.segment.cache_bytes
    assert snap > 0 and seg.snapshot_bytes == snap
    rig.mp.setattr(cm, "_snapshots", PeerSnapshots(rig.pool))
    assert cm.peer_reclaimable_bytes() == snap + 1 * GB
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(30))
    try:
        assert cm.evict_peer_bytes(1, owner=cm.Shed()) == (0, snap)
        assert cm.evict_peer_bytes(4 * GB, owner=cm.Shed()) == (0, 1 * GB)
        assert cm.peer_pending_bytes() == snap + 1 * GB
    finally:
        go.set()
        _landed()
    assert cm.peer_pending_bytes() == 0


def test_governor_records_kernel_unwired_bytes_including_pending_shed(rig):
    """_STATS['kernel_unwired_bytes'] records the effective unwired memory
    after adding _shed_pending_wired()."""
    g, box, _failed = _governed(rig, floor_gb=4.0)
    box.kernel = 3 * GB
    rig.mp.setattr(gov, "_shed_pending_wired", lambda: 2 * GB)
    gov._governor_tick(g)
    assert gov._STATS["kernel_unwired_bytes"] == int(5 * GB)
