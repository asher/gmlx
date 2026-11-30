"""The stand-in for a remote segment's caches meets each engine probe on
the branch meant for it: the KV, quantization and memory probes leave it
alone, the batch helpers and the prefix cache send one cache op each, and
a snapshot the other Mac declined or dropped is a store declined or a
lookup missed. A fake segment records the ops and holds token counts in
place of caches."""
from __future__ import annotations

import copy
import gc
import importlib
import pickle

import pytest

import mlx.core as mx

from gmlx._vendor.mlx_vlm import apc, apc_adapters
from gmlx._vendor.mlx_vlm.apc_adapters import Capability
from gmlx.cache import kv_cache
from gmlx.cluster.cache import RemoteSegmentCache, RemoteSnapshot, SegmentRef
from gmlx.cluster.errors import ClusterCacheMiss, ClusterRemoteError, Status
from gmlx.cluster.protocol import Op

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
common = importlib.import_module("gmlx._vendor.mlx_vlm.generate.common")
# The engine's own batch extend, before a serve patch replaces it.
_STOCK_EXTEND = ar._extend_cache


class FakeSegment(SegmentRef):
    """A follower that holds a token count per handle."""

    def __init__(self, start=2, end=4, peer="beta"):
        self.start, self.end, self.peer = start, end, peer
        self.ops: list = []
        self.held: dict[int, int] = {}
        self.freed: list[int] = []
        self.fail: dict = {}
        self._next = 100

    def _new(self, size: int) -> dict:
        h = self._next
        self._next += 1
        self.held[h] = size
        return {"handle": h, "size": size, "bytes": 64 * size}

    def cache_op(self, op, handles=(), meta=None):
        op, handles, meta = Op(op), list(handles), dict(meta or {})
        self.ops.append((op.name, handles, meta))
        status = self.fail.pop(op, None)
        if status is not None:
            raise ClusterRemoteError(status, "refused", peer=self.peer)
        gone = [h for h in handles if h not in self.held]
        if gone:
            raise ClusterRemoteError(Status.E_NOT_FOUND, f"no cache {gone[0]}", peer=self.peer)
        if op == Op.CACHE_MAKE:
            return self._new(0)
        if op in (Op.CACHE_CLONE, Op.CACHE_EXTRACT):
            return self._new(self.held[handles[0]])
        if op == Op.CACHE_MERGE:
            return self._new(max(self.held[h] for h in handles))
        if op == Op.CACHE_EXTEND:
            self.held[handles[0]] = max(self.held[handles[0]], self.held[handles[1]])
        size = self.held[handles[0]]
        return {"size": size, "bytes": 64 * size}

    def queue_free(self, handle):
        self.freed.append(handle)
        self.held.pop(handle, None)

    def forward(self, cache: RemoteSegmentCache, tokens: int) -> None:
        """What a FORWARD through the segment leaves: ``tokens`` more."""
        h = cache.ensure()
        self.held[h] += tokens
        cache._note({"size": self.held[h], "bytes": 64 * self.held[h]})

    def names(self) -> list[str]:
        return [name for name, _h, _m in self.ops]


class _SplitModel:
    """A model whose make_cache is a split stack: two local layers, then
    the remote segment."""

    def __init__(self, seg):
        self.seg = seg

    def make_cache(self):
        return [kv_cache.KVCache(), kv_cache.KVCache(), RemoteSegmentCache(self.seg)]


def _kv(tokens: int) -> kv_cache.KVCache:
    c = kv_cache.KVCache()
    k = mx.random.normal((1, 2, tokens, 8), key=mx.random.key(0))
    c.update_and_fetch(k, k + 1)
    mx.eval(c.state)
    return c


def _live(seg, tokens: int) -> list:
    """A single-row prompt cache after a prompt of ``tokens``."""
    remote = RemoteSegmentCache(seg)
    seg.forward(remote, tokens)
    return [_kv(tokens), _kv(tokens), remote]


# The probes that must leave it alone.

def test_the_kv_quantization_and_memory_probes_leave_it_alone():
    seg = FakeSegment()
    c = RemoteSegmentCache(seg)
    for name in ("keys", "values", "offset", "caches", "bits", "is_single_row", "from_state"):
        assert not hasattr(c, name), name
    assert c.state == []
    with pytest.raises(ValueError, match="no local state"):
        c.state = [mx.zeros(1)]
    assert c.nbytes == 0 and kv_cache.cache_nbytes(c) == 0
    assert c.admit_bytes() == (0, 0, 0) and c.memory_profile(8) is None
    assert not c.is_trimmable() and c.trim(3) == 0
    stack = [kv_cache.KVCache(), kv_cache.KVCache(), c]
    assert kv_cache.kv_policy_flags(stack) == [
        kv_cache.should_quantize_kv_layer(0, 2), kv_cache.should_quantize_kv_layer(1, 2), False]
    common.maybe_quantize_kv_cache(stack, 0, 64, 8)
    assert stack[2] is c
    assert apc_adapters.resolve_capability(c) is Capability.CHECKPOINT
    assert not apc_adapters.apc_block_eligible(c) and apc_adapters.apc_exact_eligible(c)
    assert apc_adapters.cache_spec(c).type_name == "RemoteSegmentCache"
    assert ar._is_batch_cache_entry(c)
    assert seg.ops == []


def test_probing_a_split_stack_sends_nothing():
    """The prefix-cache plan and the startup clone check build fresh
    stacks; a fresh stand-in snapshots as empty, with no op."""
    seg = FakeSegment()
    model = _SplitModel(seg)
    plan = apc_adapters.build_prefix_cache_plan(model)
    assert plan.strategy == "checkpoint" and plan.legacy_mode == "exact"
    clones = apc._clone_prompt_cache_for_apc(model.make_cache())
    assert clones is not None and isinstance(clones[2], RemoteSegmentCache)
    assert clones[2].segment is seg and clones[2].handle is None and clones[2].empty()
    assert seg.ops == []


# Batching: each engine helper becomes one op.

@pytest.mark.parametrize("extend", ["stock", "serve"])
def test_the_batch_helpers_send_one_op_each(monkeypatch, extend):
    """Under the engine's batch extend and the one serve installs in its
    place, which merges a cache it reads as a single row first."""
    from gmlx.cache.apc_pooling import install_batched_cachelist_admission

    monkeypatch.setattr(ar, "_extend_cache", _STOCK_EXTEND)
    if extend == "serve":
        monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
        install_batched_cachelist_admission()
        assert ar._extend_cache is not _STOCK_EXTEND
    seg = FakeSegment()
    model = _SplitModel(seg)
    batch = ar._make_cache(model, [1, 0])
    assert isinstance(batch[0], kv_cache.BatchKVCache)
    remote = batch[2]
    assert isinstance(remote, RemoteSegmentCache) and remote.batch and seg.ops == []

    remote.prepare(right_padding=[0, 2], lengths=[5, 3])
    assert seg.ops[:2] == [("CACHE_MAKE", [], {"batch": True, "left_padding": [1, 0]}),
                           ("CACHE_PREPARE", [remote.handle],
                            {"right_padding": [0, 2], "lengths": [5, 3]})]
    seg.forward(remote, 6)
    remote.finalize()
    assert seg.ops[-1] == ("CACHE_FINALIZE", [remote.handle], {})

    other = ar._make_cache(model, [0])[2]
    seg.forward(other, 2)
    (joined,) = ar._extend_cache([remote], [other])
    assert joined is remote and seg.ops[-1] == ("CACHE_EXTEND", [remote.handle, other.handle], {})
    assert "CACHE_MERGE" not in [op for op, _, _ in seg.ops]

    remote.filter(mx.array([0, 2], mx.int32))
    assert seg.ops[-1] == ("CACHE_FILTER", [remote.handle], {"rows": [0, 2]})
    row = remote.extract(1)
    assert seg.ops[-1] == ("CACHE_EXTRACT", [remote.handle], {"row": 1})
    assert not row.batch and row.handle not in (remote.handle, other.handle)
    assert row.size() == 6 and not row.empty() and remote.size() == 6
    with pytest.raises(ValueError, match="fresh"):
        remote.to_batch([0])


# The prefix cache.

def test_a_store_and_a_lookup_clone_the_remote_segment():
    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    live = _live(seg, 32)
    n_ops = len(seg.ops)
    assert man.store_exact_cache(tokens, live)
    clone_snap, restore = seg.ops[n_ops:n_ops + 2]
    assert clone_snap == ("CACHE_CLONE", [live[2].handle], {"snapshot": True})
    assert restore[0] == "CACHE_CLONE" and restore[2] == {"snapshot": False}
    gc.collect()
    assert restore[1][0] in seg.freed          # the snapshot between them is freed
    (entry,) = man._exact_cache.values()
    stored = entry.prompt_cache[2]
    assert isinstance(stored, RemoteSegmentCache) and stored.segment is seg
    assert stored.handle in seg.held and stored.handle != live[2].handle
    assert stored.size() == 32

    got, n = man.lookup_exact_cache(tokens + [40, 41])
    assert n == 32 and isinstance(got[2], RemoteSegmentCache)
    assert got[2].segment is seg and got[2].handle not in (stored.handle, live[2].handle)
    assert got[2].size() == 32 and mx.array_equal(got[0].state[0], live[0].state[0])
    assert ("CACHE_RESERVE", [got[2].handle], {"tokens": 34}) in seg.ops


def test_a_declined_snapshot_declines_the_store():
    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    live = _live(seg, 32)
    for status in (Status.E_NO_ROOM, Status.E_REFUSED):
        seg.fail[Op.CACHE_CLONE] = status
        assert live[2].prefix_cache_snapshot() == {"remote": None}
        seg.fail[Op.CACHE_CLONE] = status
        assert not man.store_exact_cache(list(range(32)), live)
    assert not man._exact_cache and man.stats.rejects_by_reason["unclonable"] == 2
    with pytest.raises(ClusterCacheMiss, match="no remote snapshot"):
        RemoteSegmentCache(seg).prefix_cache_restore({"remote": None})


def test_a_dropped_snapshot_is_a_miss_that_drops_the_entry():
    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    assert man.store_exact_cache(tokens, _live(seg, 32))
    (entry,) = man._exact_cache.values()
    seg.held.pop(entry.prompt_cache[2].handle)     # evicted on the follower
    assert man.lookup_exact_cache(tokens + [40]) == (None, 0)
    assert not man._exact_cache
    n_ops = len(seg.ops)
    assert man.lookup_exact_cache(tokens + [40]) == (None, 0)
    assert len(seg.ops) == n_ops


def test_a_restore_meets_a_gone_or_foreign_snapshot_as_a_miss():
    seg, other = FakeSegment(), FakeSegment(4, 6, "gamma")
    snap = _live(seg, 8)[2].prefix_cache_snapshot()
    with pytest.raises(ClusterCacheMiss, match="another segment"):
        RemoteSegmentCache(other).prefix_cache_restore(snap)
    for status in (Status.E_NOT_FOUND, Status.E_STALE, Status.E_EVICTED):
        seg.fail[Op.CACHE_CLONE] = status
        with pytest.raises(ClusterCacheMiss, match=status.name):
            RemoteSegmentCache(seg).prefix_cache_restore(snap)
    seg.fail[Op.CACHE_CLONE] = Status.E_BUSY
    with pytest.raises(ClusterRemoteError):
        RemoteSegmentCache(seg).prefix_cache_restore(snap)
    fresh = RemoteSegmentCache()
    fresh.prefix_cache_restore(snap)
    assert fresh.segment is seg and fresh.size() == 8


def test_warm_admission_merges_restored_and_cold_rows_in_one_op():
    seg = FakeSegment()
    warm = RemoteSegmentCache()
    warm.prefix_cache_restore(_live(seg, 16)[2].prefix_cache_snapshot())
    cold = RemoteSegmentCache(seg)
    merged = apc_adapters.merge_cache_entries([warm, cold], [16, 0])
    assert isinstance(merged, RemoteSegmentCache) and merged.batch and merged.size() == 16
    assert seg.ops[-2][0] == "CACHE_MAKE"
    assert seg.ops[-1] == ("CACHE_MERGE", [warm.handle, cold.handle], {"prefix_lens": [16, 0]})
    assert RemoteSegmentCache(seg).prefix_cache_merge([warm, kv_cache.KVCache()], [16, 0]) is None
    seg.held.pop(warm.handle)
    with pytest.raises(ClusterCacheMiss, match="row to merge"):
        RemoteSegmentCache.merge([warm, cold], [16, 0])


# Copies and lifetime.

def test_copies_clone_on_the_follower_and_nothing_pickles():
    seg = FakeSegment()
    c = _live(seg, 4)[2]
    twin = copy.deepcopy(c)
    assert seg.ops[-1] == ("CACHE_CLONE", [c.handle], {"snapshot": False})
    assert twin.handle != c.handle and twin.size() == 4 and twin.segment is seg
    n_ops = len(seg.ops)
    fresh = copy.deepcopy(RemoteSegmentCache(seg))
    assert fresh.handle is None and len(seg.ops) == n_ops
    snap = c.prefix_cache_snapshot()
    for obj in (c, snap["remote"]):
        with pytest.raises(TypeError, match="another Mac"):
            pickle.dumps(obj)
    assert copy.deepcopy(snap)["remote"] is snap["remote"]
    assert isinstance(snap["remote"], RemoteSnapshot)

    handles = (c.handle, twin.handle, snap["remote"].handle)
    n_ops = len(seg.ops)
    del c, twin, snap, obj
    gc.collect()
    assert set(handles) <= set(seg.freed) and len(seg.ops) == n_ops   # queued, never sent


def test_a_snapshot_bound_to_no_segment_is_a_miss():
    """A stand-in never bound to a segment snapshots as empty; restoring
    that into another unbound one, or reserving on one, is a miss, never
    an attribute error."""
    snap = RemoteSegmentCache().prefix_cache_snapshot()
    fresh = RemoteSegmentCache()
    with pytest.raises(ClusterCacheMiss, match="bound to no segment"):
        fresh.prefix_cache_restore(snap)
    with pytest.raises(ClusterCacheMiss, match="bound to no segment"):
        fresh.prefix_cache_reserve(8)


def _restored(seg, tokens: int) -> list:
    """A prompt cache as a prefix lookup hands it back."""
    row = [_kv(tokens), _kv(tokens), RemoteSegmentCache()]
    row[2].prefix_cache_restore(_live(seg, tokens)[2].prefix_cache_snapshot())
    return row


def test_a_warm_batch_with_a_row_the_follower_dropped_prefills_cold():
    seg = FakeSegment()
    rows = [_restored(seg, 16), _restored(seg, 8)]
    out, n = apc.make_warm_batch_exact_cache_multi(rows, [16, 8])
    assert n == 16 and isinstance(out[2], RemoteSegmentCache) and out[2].batch
    seg.held.pop(rows[0][2].handle)              # evicted on the follower
    assert apc.make_warm_batch_exact_cache_multi(rows, [16, 8]) == (None, 0)
