"""The stand-in for a remote segment's caches meets each engine probe on
the branch meant for it: the KV, quantization and memory probes leave it
alone, the batch helpers and the prefix cache send one cache op each, and
a copy the other Mac declined or a handle it dropped is a store declined or
a lookup missed. A fake segment records the ops and holds token counts in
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
from gmlx.cluster.cache import RemoteSegmentCache, SegmentRef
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
        self.watched: list = []
        self._next = 100

    def watch_prefix_cache(self, manager) -> None:
        self.watched.append(manager)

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


def _store(c):
    """The prefix cache's copy of ``c`` for a store, or None."""
    return apc._clone_cache_entry_for_apc(c, min_capacity_tokens=None, eval_targets=[])


def _restore(c, tokens: int):
    """The prefix cache's copy of ``c`` for a lookup of ``tokens``, or None."""
    return apc._clone_cache_entry_for_apc(c, min_capacity_tokens=tokens, eval_targets=[])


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

def test_a_store_and_a_lookup_each_send_one_clone():
    """A store's copy is a snapshot, a lookup's a copy reserved in the
    same op: one CLONE each, and no RESERVE."""
    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    live = _live(seg, 32)
    n_ops = len(seg.ops)
    assert man.store_exact_cache(tokens, live)
    assert seg.ops[n_ops:] == [("CACHE_CLONE", [live[2].handle], {"snapshot": True})]
    (entry,) = man._exact_cache.values()
    stored = entry.prompt_cache[2]
    assert isinstance(stored, RemoteSegmentCache) and stored.segment is seg
    assert stored.handle in seg.held and stored.handle != live[2].handle
    assert stored.size() == 32 and not stored.batch

    n_ops = len(seg.ops)
    got, n = man.lookup_exact_cache(tokens + [40, 41])
    assert n == 32 and isinstance(got[2], RemoteSegmentCache)
    assert seg.ops[n_ops:] == [("CACHE_CLONE", [stored.handle],
                                {"snapshot": False, "reserve": 34})]
    assert got[2].segment is seg and got[2].handle not in (stored.handle, live[2].handle)
    assert got[2].size() == 32 and mx.array_equal(got[0].state[0], live[0].state[0])


def test_a_declined_or_dropped_copy_declines_the_store_or_misses():
    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    live = _live(seg, 32)
    for status in (Status.E_NO_ROOM, Status.E_REFUSED, Status.E_MEMORY):
        seg.fail[Op.CACHE_CLONE] = status
        assert not man.store_exact_cache(list(range(32)), live)
    assert not man._exact_cache and man.stats.rejects_by_reason["remote_unavailable"] == 3
    assert "unclonable" not in man.stats.rejects_by_reason
    stored = _store(live[2])
    for status in (Status.E_NOT_FOUND, Status.E_STALE, Status.E_EVICTED, Status.E_MEMORY):
        seg.fail[Op.CACHE_CLONE] = status
        with pytest.raises(ClusterCacheMiss, match=status.name):
            stored.prefix_cache_clone(min_capacity_tokens=40)
    seg.fail[Op.CACHE_CLONE] = Status.E_BUSY
    with pytest.raises(ClusterRemoteError):
        stored.prefix_cache_clone(min_capacity_tokens=40)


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


def test_warm_admission_merges_restored_and_cold_rows_in_one_op():
    seg = FakeSegment()
    warm = _restore(_store(_live(seg, 16)[2]), 16)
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
    stored = _store(c)
    with pytest.raises(TypeError, match="another Mac"):
        pickle.dumps(c)
    handles = (c.handle, twin.handle, stored.handle)
    n_ops = len(seg.ops)
    del c, twin, stored
    gc.collect()
    assert set(handles) <= set(seg.freed) and len(seg.ops) == n_ops   # queued, never sent


def test_the_snapshot_contract_and_a_stand_in_bound_to_no_segment_send_nothing():
    """The prefix cache copies a stand-in whole: its snapshot and restore,
    which the disk tier would write and read, are refused with no op, and
    so is any copy or reserve of one bound to no segment."""
    seg = FakeSegment()
    live = _live(seg, 8)[2]
    n_ops = len(seg.ops)
    for miss in (live.prefix_cache_snapshot, lambda: live.prefix_cache_restore({}),
                 lambda: RemoteSegmentCache().prefix_cache_clone(),
                 lambda: RemoteSegmentCache().prefix_cache_reserve(8)):
        with pytest.raises(ClusterCacheMiss):
            miss()
    assert len(seg.ops) == n_ops
    empty = _restore(RemoteSegmentCache(seg), 8)
    assert empty.segment is seg and empty.handle is None and len(seg.ops) == n_ops


def _restored(seg, tokens: int) -> list:
    """A prompt cache as a prefix lookup hands it back."""
    return [_kv(tokens), _kv(tokens), _restore(_store(_live(seg, tokens)[2]), tokens)]


def test_a_warm_batch_with_a_row_the_follower_dropped_prefills_cold():
    seg = FakeSegment()
    rows = [_restored(seg, 16), _restored(seg, 8)]
    out, n = apc.make_warm_batch_exact_cache_multi(rows, [16, 8])
    assert n == 16 and isinstance(out[2], RemoteSegmentCache) and out[2].batch
    seg.held.pop(rows[0][2].handle)              # evicted on the follower
    assert apc.make_warm_batch_exact_cache_multi(rows, [16, 8]) == (None, 0)


def test_a_segment_is_keyed_by_identity_whatever_its_fields():
    """A dataclass ref does not hash, and two frozen ones of equal fields
    hash alike: each is still one segment of its own."""
    import dataclasses

    from gmlx.cluster.cache import mark_evicted

    @dataclasses.dataclass
    class Plain(SegmentRef):
        start: int = 2
        end: int = 4
        peer: str = "beta"

        def queue_free(self, handle):
            pass

    @dataclasses.dataclass(frozen=True)
    class Frozen(SegmentRef):
        start: int = 2
        end: int = 4
        peer: str = "beta"

        def queue_free(self, handle):
            pass

    plain = Plain()
    a, b = Frozen(), Frozen()
    assert a == b and hash(a) == hash(b)
    held = [RemoteSegmentCache(s, handle=7) for s in (plain, a, b)]
    assert mark_evicted(b, [7]) == 1 and held[2].evicted
    assert not held[0].evicted and not held[1].evicted
    assert mark_evicted(plain, [7]) == 1 and held[0].evicted
    assert mark_evicted(a, [7]) == 1 and held[1].evicted


# A finished row's retirement store.

def _batch_kv(rows: int, tokens: int) -> kv_cache.BatchKVCache:
    c = kv_cache.BatchKVCache([0] * rows)
    k = mx.random.normal((rows, 2, tokens, 8), key=mx.random.key(1))
    c.update_and_fetch(k, k + 1)
    mx.eval(c.state)
    return c


def test_a_retiring_row_is_one_snapshot_clone_on_the_follower():
    """A lone row stored whole sends one CLONE of its row, booked there as
    a snapshot; a key capped short of the row sends nothing, as no remote
    copy truncates."""
    from gmlx.cache.snapshot import retirement_store

    seg = FakeSegment()
    live = _live(seg, 32)
    man = apc.APCManager(num_blocks=8, block_size=16)
    n_ops = len(seg.ops)
    ids = list(range(32))
    assert retirement_store(man, "exact", ids, live, max_len=20) == 0
    assert seg.ops[n_ops:] == [] and not man._exact_cache
    assert retirement_store(man, "exact", ids, live) == 32
    assert seg.ops[n_ops:] == [("CACHE_CLONE", [live[2].handle],
                                {"snapshot": True, "row": 0})]
    (entry,) = man._exact_cache.values()
    stored = entry.prompt_cache[2]
    assert type(stored) is RemoteSegmentCache and stored.handle in seg.held
    assert stored.handle != live[2].handle and not stored.batch


def test_a_row_leaving_a_batch_is_stored_in_one_op_before_the_filter():
    """The filter hook stores a finished row of a two-row batch: one CLONE
    of that row, then the FILTER, and no extracted copy."""
    from gmlx._vendor.mlx_vlm.generate.ar import GenerationBatch
    from gmlx.spec import ckpt

    ckpt._install_plain_ckpt_decode()
    seg = FakeSegment()
    remote = RemoteSegmentCache(seg, batch=True, left_padding=[0, 0])
    seg.forward(remote, 24)
    man = apc.APCManager(num_blocks=8, block_size=16)
    stash = {"full_ids": list(range(16)), "gen": list(range(100, 108)), "extra_hash": 0,
             "mode": "exact", "manager": man, "render_ctx": None, "snap_ok": True}
    gb = GenerationBatch.empty(model=None, sampler=None, stop_criteria=None)
    gb.uids, gb.max_tokens, gb._num_tokens = [7, 8], [64, 64], [0, 0]
    gb.prompt_cache = [_batch_kv(2, 24), remote]
    gb._kq_apc_retire_rows = {8: stash}
    n_ops = len(seg.ops)
    gb.filter([0])
    assert seg.names()[n_ops:] == ["CACHE_CLONE", "CACHE_FILTER"]
    assert seg.ops[n_ops][2] == {"snapshot": True, "row": 1}
    (entry,) = man._exact_cache.values()
    assert entry.prompt_cache[0].offset == 24
    assert type(entry.prompt_cache[1]) is RemoteSegmentCache


def test_a_row_view_makes_no_cache_and_copies_only_as_a_snapshot():
    seg = FakeSegment()
    live = _live(seg, 8)
    n_ops = len(seg.ops)
    view = live[2]._row_view(0)
    assert view.extract(0) is view and view.size() == 8 and not view.empty()
    with pytest.raises(TypeError):
        view.ensure()
    with pytest.raises(TypeError):
        copy.deepcopy(view)
    with pytest.raises(ClusterCacheMiss):
        view.prefix_cache_clone(min_capacity_tokens=10)
    assert seg.names()[n_ops:] == []
    del view
    gc.collect()
    assert seg.freed == []


def test_an_anchor_whose_follower_half_was_dropped_leaves_the_index():
    """A split model's anchors register with the segment, so an eviction
    notice drops the anchor that holds the dropped snapshot; an anchor
    whose copy fails at a lookup is dropped there, not kept fresh."""
    from gmlx.cache.snapshot import anchor_exact_lookup, anchor_exact_store
    from gmlx.cluster.cache import drop_evicted_prefix_entries, mark_evicted

    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    a, b = list(range(32)), list(range(100, 132))
    assert anchor_exact_store(man, a, _live(seg, 32))
    assert anchor_exact_store(man, b, _live(seg, 32))
    assert seg.watched == [man, man]
    idx = man._kq_anchor_cache
    held_a = idx[next(k for k in idx if list(k[0]) == a)][0][2]
    assert mark_evicted(seg, [held_a.handle]) == 1
    assert drop_evicted_prefix_entries(man, seg) == 1
    assert [list(k[0]) for k in idx] == [b]
    seg.held.pop(idx[next(iter(idx))][0][2].handle)     # dropped, no notice yet
    assert anchor_exact_lookup(man, b + [7]) == (None, 0)
    assert not idx


def test_a_stand_in_alive_at_interpreter_exit_is_collected_quietly():
    """A stand-in still held by a module at exit is collected after the
    module's globals are cleared: its finalizer prints nothing."""
    import subprocess
    import sys

    code = (
        "from gmlx.cluster.cache import RemoteSegmentCache, SegmentRef\n"
        "class S(SegmentRef):\n"
        "    def queue_free(self, handle):\n"
        "        pass\n"
        "import gmlx.cluster.cache as m\n"
        "m.KEEP = RemoteSegmentCache(S(), handle=7)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    assert "Exception ignored" not in out.stderr, out.stderr


# C2: Prefill APC checkpointing sends one row snapshot CLONE, never EXTRACT,
# and skips gracefully when the follower declines with E_NO_ROOM / E_MEMORY.

def test_prefill_checkpoint_store_uses_single_row_clone_and_survives_no_room(caplog):
    import logging
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.apc_coordinator import APCCoordinator
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    seg = FakeSegment()
    man = apc.APCManager(num_blocks=8, block_size=16)
    coord = APCCoordinator(man, _SplitModel(seg))

    b_kv = kv_cache.BatchKVCache([0, 0])
    k = mx.zeros((2, 1, 24, 4), mx.float16)
    b_kv.update_and_fetch(k, k)
    remote = RemoteSegmentCache(seg, batch=True, left_padding=[0, 0])
    seg.forward(remote, 24)

    n_ops = len(seg.ops)
    stored = coord.store_checkpoint(list(range(24)), [b_kv, remote], batch_idx=1)
    assert stored is True
    assert seg.ops[n_ops:] == [
        ("CACHE_CLONE", [remote.handle], {"snapshot": True, "row": 1})
    ]
    assert "CACHE_EXTRACT" not in [op for op, _, _ in seg.ops[n_ops:]]

    # When follower declines with E_NO_ROOM or E_MEMORY, live prefill checkpointing
    # skips the checkpoint without raising and does not log "unclonable".
    caplog.set_level(logging.WARNING)
    for status in (Status.E_NO_ROOM, Status.E_MEMORY):
        seg.fail[Op.CACHE_CLONE] = status
        n_ops = len(seg.ops)
        meta = {
            "full_input_ids": list(range(32)),
            "checkpoint_len": 24,
            "extra_hash": 0,
        }
        batch = SimpleNamespace(
            _apc_manager=man,
            _apc_coordinator=coord,
            _apc_meta=[meta],
            prompt_cache=[b_kv, remote],
            _apc_uses_checkpoints=lambda: True,
            _apc_pending_checkpoint=lambda m: 0 if m.get("checkpoint_stored") else m["checkpoint_len"],
            _row_real_tokens_processed=lambda idx: 24,
            _apc_prompt_cache_for_store=lambda idx: apc.snapshot_prompt_cache_row(
                [b_kv, remote], idx, clone=False
            ),
        )
        PromptProcessingBatch._store_apc_exact_checkpoints(batch)
        assert meta["checkpoint_stored"] == 24
        assert meta["checkpoint_saved"] is False
        assert meta["checkpoint_done"] is True
        assert "CACHE_EXTRACT" not in [op for op, _, _ in seg.ops[n_ops:]]
    assert not any("unclonable" in r.getMessage() for r in caplog.records)
    assert man.stats.rejects_by_reason.get("unclonable", 0) == 0
    assert man.stats.rejects_by_reason.get("remote_unavailable", 0) == 2
    seg.fail.pop(Op.CACHE_CLONE, None)


# C3: CACHE_MERGE and CACHE_RESERVE map _DECLINED to ClusterCacheMiss,
# including warm B=1 split MiniMax-M3 prefix lookup fallback.

def test_merge_and_reserve_map_declined_statuses_to_cache_miss():
    seg = FakeSegment()
    warm = _restore(_store(_live(seg, 16)[2]), 16)
    cold = RemoteSegmentCache(seg)

    for status in (Status.E_REFUSED, Status.E_NO_ROOM, Status.E_MEMORY):
        seg.fail[Op.CACHE_MERGE] = status
        with pytest.raises(ClusterCacheMiss, match=status.name):
            RemoteSegmentCache.merge([warm, cold], [16, 0])
        # Warm batch exact merge converts ClusterCacheMiss to (None, 0) for cold fallback.
        seg.fail[Op.CACHE_MERGE] = status
        merged, n = apc.make_warm_batch_exact_cache_multi(
            [[warm], [cold]], prefix_lens=[16, 0]
        )
        assert merged is None and n == 0

        seg.fail[Op.CACHE_RESERVE] = status
        with pytest.raises(ClusterCacheMiss, match=status.name):
            warm.prefix_cache_reserve(32)

    seg.fail.pop(Op.CACHE_MERGE, None)
    seg.fail.pop(Op.CACHE_RESERVE, None)


def test_warm_b1_split_minimax_m3_merge_refusal_falls_back_cleanly():
    """B=1 warm lookup where follower holds MSAKVCache (which returns None on
    merge(..., prefix_lens) -> follower E_REFUSED) falls back to cold prefill."""
    from gmlx.models.minimax_m3 import MSAKVCache

    assert MSAKVCache.merge([MSAKVCache()], prefix_lens=[16]) is None
    seg = FakeSegment()
    warm = _restore(_store(_live(seg, 16)[2]), 16)
    seg.fail[Op.CACHE_MERGE] = Status.E_REFUSED
    merged, n = apc.make_warm_batch_exact_cache_multi([[warm]], prefix_lens=[16])
    assert merged is None and n == 0


# H11: _exact_retirement skips remote clones for short sequences or disabled
# exact cache, and clones each follower at most once when another follower declines.

def test_exact_retirement_skips_short_sequences_and_avoids_double_clone_on_decline(caplog):
    import logging

    from gmlx.cache.snapshot import retirement_store

    # (a) Short sequence (< exact_cache_min_tokens=16) and _exact_cache_max=0 send 0 CLONE RPCs.
    seg = FakeSegment()
    live = _live(seg, 8)
    man = apc.APCManager(num_blocks=8, block_size=16)
    n_ops = len(seg.ops)
    assert retirement_store(man, "exact", list(range(8)), live) == 0
    assert seg.ops[n_ops:] == []

    man_off = apc.APCManager(num_blocks=8, block_size=16)
    man_off._exact_cache_max = 0
    live32 = _live(seg, 32)
    n_ops = len(seg.ops)
    assert retirement_store(man_off, "exact", list(range(32)), live32) == 0
    assert seg.ops[n_ops:] == []

    # (b) 3-node split: seg1 accepts, seg2 declines with E_NO_ROOM.
    # Expects exactly one CACHE_CLONE on seg1, cleanup of seg1's clone, and no "unclonable" log.
    seg1 = FakeSegment()
    seg2 = FakeSegment()
    r1 = RemoteSegmentCache(seg1, batch=True, left_padding=[0])
    r2 = RemoteSegmentCache(seg2, batch=True, left_padding=[0])
    seg1.forward(r1, 32)
    seg2.forward(r2, 32)
    seg2.fail[Op.CACHE_CLONE] = Status.E_NO_ROOM
    caplog.set_level(logging.WARNING)
    n1 = len(seg1.ops)
    n2 = len(seg2.ops)
    assert retirement_store(man, "exact", list(range(32)), [_batch_kv(1, 32), r1, r2]) == 0
    gc.collect()
    clones1 = [op for op, _, _ in seg1.ops[n1:] if op == "CACHE_CLONE"]
    clones2 = [op for op, _, _ in seg2.ops[n2:] if op == "CACHE_CLONE"]
    assert clones1 == ["CACHE_CLONE"]
    assert clones2 == ["CACHE_CLONE"]
    assert not any("unclonable" in r.getMessage() for r in caplog.records)



# L5: RemoteSegmentCache.extend promotes the follower cache to batch and must
# mark self.batch = True on the coordinator stand-in.

def test_remote_segment_cache_extend_sets_batch_true():
    seg = FakeSegment()
    a = RemoteSegmentCache(seg)
    b = RemoteSegmentCache(seg)
    seg.forward(a, 4)
    seg.forward(b, 4)
    assert a.batch is False
    a.extend(b)
    assert a.batch is True


def test_same_reply_evicted_clone_raises_cache_miss_and_does_not_pin_apc():
    from gmlx.cluster import cache as cache_mod

    seg = FakeSegment()
    live = _live(seg, 32)
    real_cache_op = seg.cache_op
    evicted_handles: list[int] = []

    def evict_in_same_reply(op, handles=(), meta=None):
        rep = real_cache_op(op, handles, meta)
        if op == Op.CACHE_CLONE:
            evicted_handles.append(rep["handle"])
            rep = {**rep, "evicted": [rep["handle"]]}
        return rep

    seg.cache_op = evict_in_same_reply
    with pytest.raises(ClusterCacheMiss, match="evicted"):
        live[2].prefix_cache_clone()
    assert evicted_handles
    # The evicted handle must not be registered in _HOLDERS.
    with cache_mod._HOLDERS_LOCK:
        assert (cache_mod._Same(seg), evicted_handles[-1]) not in cache_mod._HOLDERS
    man = apc.APCManager(num_blocks=8, block_size=16)
    assert man.store_exact_cache(list(range(32)), live) is False
    assert not man._exact_cache


def test_gmlx_apc_store_exact_cache_rejects_evicted_snapshot_without_displacing_lru():
    from gmlx.cache.apc_manager import GmlxAPCManager

    seg = FakeSegment()
    man = GmlxAPCManager(num_blocks=8, block_size=16)
    man._exact_cache_max = 1
    live_a = _live(seg, 16)
    assert man.store_exact_cache(list(range(16)), live_a) is True
    assert len(man._exact_cache) == 1
    existing_keys = list(man._exact_cache.keys())

    # A pre-evicted remote snapshot (materialize path) must return False and keep entry A.
    evicted_remote = RemoteSegmentCache(seg, handle=None)
    evicted_remote.evicted = True
    assert man.store_exact_cache(
        list(range(100, 116)), [_kv(16), _kv(16), evicted_remote], materialize=[]
    ) is False
    assert list(man._exact_cache.keys()) == existing_keys

    # A snapshot evicted between clone and lock acquisition must also return False
    # without displacing entry A from _exact_cache.
    live_b = _live(seg, 16)
    real_clone = live_b[2].prefix_cache_clone

    def clone_then_evict(*a, **kw):
        child = real_clone(*a, **kw)
        child.evicted = True
        return child

    live_b[2].prefix_cache_clone = clone_then_evict
    assert man.store_exact_cache(list(range(200, 216)), live_b) is False
    assert list(man._exact_cache.keys()) == existing_keys


def test_evicted_stand_in_with_none_handle_never_revives_and_deepcopy_guards_same_reply_evict():
    from gmlx.cluster import cache as cache_mod
    from gmlx.cluster.cache import RemoteSegmentRow

    seg = FakeSegment()
    evicted = RemoteSegmentCache(seg, handle=None)
    evicted.evicted = True
    n_ops = len(seg.ops)
    with pytest.raises(ClusterCacheMiss, match="dropped"):
        evicted.ensure()
    with pytest.raises(ClusterCacheMiss, match="dropped"):
        evicted.to_batch([0])
    with pytest.raises(ClusterCacheMiss, match="dropped"):
        evicted.prefix_cache_clone()
    with pytest.raises(ClusterCacheMiss, match="dropped"):
        copy.deepcopy(evicted)
    with pytest.raises(ClusterCacheMiss, match="dropped"):
        RemoteSegmentRow(evicted, 0).prefix_cache_clone()
    assert seg.ops[n_ops:] == []
    assert evicted.handle is None and evicted.evicted is True

    # __deepcopy__ uses CACHE_CLONE(snapshot=False), which can still be evicted in
    # the same reply when booked in snapshot room; it must raise ClusterCacheMiss
    # instead of returning an evicted (handle=None, evicted=True) stand-in.
    live = _live(seg, 16)
    real_cache_op = seg.cache_op
    evicted_handles: list[int] = []

    def evict_clone(op, handles=(), meta=None):
        rep = real_cache_op(op, handles, meta)
        if op == Op.CACHE_CLONE:
            evicted_handles.append(rep["handle"])
            rep = {**rep, "evicted": [rep["handle"]]}
        return rep

    seg.cache_op = evict_clone
    with pytest.raises(ClusterCacheMiss, match="evicted"):
        copy.deepcopy(live[2])
    assert evicted_handles
    with cache_mod._HOLDERS_LOCK:
        assert (cache_mod._Same(seg), evicted_handles[-1]) not in cache_mod._HOLDERS


def test_remote_segment_row_blocks_internal_ensure_and_batch_ops():
    """RemoteSegmentRow must refuse _ensure(sync=False) as well as ensure() so
    extend/filter/merge cannot silently issue CACHE_MAKE on a row view."""
    from gmlx.cluster.cache import RemoteSegmentRow

    seg = FakeSegment()
    live = _live(seg, 16)
    row = RemoteSegmentRow(live[2], 0)
    n_ops = len(seg.ops)
    with pytest.raises(TypeError, match="makes no cache"):
        row._ensure(sync=False)
    with pytest.raises(TypeError, match="makes no cache"):
        row.extend(live[2])
    with pytest.raises(TypeError, match="makes no cache"):
        row.filter([0])
    with pytest.raises(TypeError, match="makes no cache"):
        RemoteSegmentCache.merge([row])
    assert seg.ops[n_ops:] == []
