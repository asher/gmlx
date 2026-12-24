"""The prefix-cache snapshots a follower holds for its peer are its own
bytes: its pool counts each in the segment's entry from before its clone,
refuses one it has no room for, which declines the coordinator's store,
and frees the oldest for a newer one or for its memory governor. The
replies on the link that made one name it once it is dropped, and the
coordinator's stand-in then meets it as a prefix miss with no op. Frees
queued on an idle link go out on a timer. CPU only, but for one check of
MLX's buffer cache on the GPU: the link is loopback, the GGUF is minted
for the test, and the coordinator's end of the segment is a stand-in
over the link."""
from __future__ import annotations

from gmlx.memory import policy as _mem_policy
import gc
import importlib
import threading
import time
from types import SimpleNamespace

import pytest

from helpers import _real_apple_gpu
from gmlx._vendor.mlx_vlm import apc
from gmlx.cluster import link as link_mod
from gmlx.memory import reclaim as cm
from gmlx.cluster.cache import RemoteSegmentCache, SegmentRef, mark_evicted
from gmlx.cluster.errors import ClusterCacheMiss, ClusterProtocolError, ClusterRemoteError, \
    Status
from gmlx.cluster.host import Hosting, PeerSnapshots, SegmentHost, _clone_bytes, _nbytes
from gmlx.cluster.link import Link
from gmlx.cluster.protocol import Op
from gmlx.cluster.transport import Conn
from gmlx.serve.residency import SegmentNoRoom
from test_remote_cache_surface import FakeSegment, _kv
from test_residency import GB, acquire, make_pool
from test_residency_segment import _fill as _fill_direct
from test_residency_segment import _op, _segment
import test_lora_turn as _lora
import test_segment_entry as _entry_tests
from test_segment_entry import _fill, _load, _segments

pytestmark = pytest.mark.host_gb(64)

gguf = _entry_tests.gguf
follower = _entry_tests.follower

_SERVER = "gmlx._vendor.mlx_vlm.server"


class _LinkSegment(SegmentRef):
    """The coordinator's end of the segment over the link: each cache op
    one request, each free queued on the link, and the handles a reply
    names evicted marked on the stand-ins that hold them."""

    def __init__(self, f, mid):
        self.f, self.mid = f, mid
        self.start, self.end, self.peer = 2, 4, "beta"
        self.ops: list = []
        self.frees: list = []
        f.link.on_evicted = lambda hs: mark_evicted(self, hs)

    def cache_op(self, op, handles=(), meta=None):
        meta = dict(meta or {})
        if handles:
            meta["handles"] = list(handles)
        self.ops.append((Op(op).name, list(handles)))
        return self.f.link.request(op, model=self.mid, meta=meta).meta or {}

    def queue_free(self, handle):
        self.frees.append(handle)
        self.f.link.queue_free(handle)


def _ref(f) -> tuple[_LinkSegment, object]:
    """Load the segment and return its coordinator end and its entry."""
    seg = _LinkSegment(f, _load(f).model)
    (entry,) = _segments(f.pool)
    return seg, entry


def _live(seg, entry, tokens=32) -> list:
    """A finished single-row prompt cache: two local layers, then the
    remote segment holding ``tokens`` on the follower."""
    remote = RemoteSegmentCache(seg)
    _fill(entry, remote.ensure(), tokens=tokens)
    remote._note({"size": tokens})
    return [_kv(tokens), _kv(tokens), remote]


def _after_frees(f) -> None:
    """Send the queued frees and wait until the follower has run them."""
    gc.collect()
    f.link.flush_frees()
    f.link.ping()


def _snap(f, handle) -> int:
    return f.link.request(Op.CACHE_CLONE, handle=handle,
                          meta={"snapshot": True}).meta["handle"]


def _priced(entry) -> dict:
    host = entry.segment
    return host.call(lambda: {h: host.held[h].nbytes for h in host.priced})


def _estimate(entry, handle) -> int:
    """What a prefix clone of ``handle`` is counted at before it is made."""
    host = entry.segment
    return host.call(lambda: _clone_bytes(host.held[handle].caches))


# Priced by the follower.

def test_a_stored_prefix_counts_in_the_segments_entry_until_it_runs_or_is_freed(follower):
    f = follower
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    live = _live(seg, entry)
    n = len(seg.ops)
    assert man.store_exact_cache(tokens, live)
    assert seg.ops[n:] == [("CACHE_CLONE", [live[2].handle])]     # one clone, a snapshot
    stored = man._exact_cache[next(iter(man._exact_cache))].prompt_cache[2]
    priced = _priced(entry)
    assert list(priced) == [stored.handle] and priced[stored.handle] > 0
    nb = priced[stored.handle]
    assert entry.snapshot_bytes == nb == f.pool.figures.snapshots
    assert f.pool.stats()["resident_bytes"] == entry.footprint + nb
    assert f.hosting.snapshots.nbytes() == nb and cm.snapshot_store() is f.hosting.snapshots

    n_ops = len(seg.ops)
    got, n = man.lookup_exact_cache(tokens + [40])   # restored and reserved: a request's
    assert n == 32 and seg.ops[n_ops:] == [("CACHE_CLONE", [stored.handle])]
    _after_frees(f)
    assert _priced(entry) == {stored.handle: nb} and entry.snapshot_bytes == nb
    del got
    live[2] = None
    man._exact_cache.clear()
    del stored
    _after_frees(f)
    assert _priced(entry) == {} and entry.snapshot_bytes == 0 == f.pool.figures.snapshots
    assert entry.segment.call(lambda: len(entry.segment.held)) == 0


def test_a_snapshot_with_no_room_is_refused_and_declines_the_store(follower):
    """No room beside what the pool holds, and no older snapshot to take:
    the CLONE is E_NO_ROOM, nothing is counted, and the coordinator's
    store is declined. A lookup's copy runs as a request's cache, so it
    needs no snapshot room: it hits at a full budget."""
    f = follower
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=8, block_size=16)
    live = _live(seg, entry)
    held = f.pool._resident_bytes()
    f.pool._budget = held
    with pytest.raises(ClusterRemoteError) as e:
        _snap(f, live[2].handle)
    assert e.value.status == Status.E_NO_ROOM and "no room for a prefix snapshot" in e.value.message
    with pytest.raises(ClusterCacheMiss, match="E_NO_ROOM"):
        live[2].prefix_cache_clone()
    assert not man.store_exact_cache(list(range(32)), live)
    assert man.stats.rejects_by_reason["remote_unavailable"] == 1 and not man._exact_cache
    assert "unclonable" not in man.stats.rejects_by_reason
    assert entry.snapshot_bytes == 0 and _priced(entry) == {}
    assert f.pool._resident_bytes() == held

    f.pool._budget = 64 * GB
    assert man.store_exact_cache(list(range(32)), live)
    f.pool._budget = f.pool._resident_bytes()
    got, n = man.lookup_exact_cache(list(range(32)) + [40])
    assert n == 32 and len(man._exact_cache) == 1 and f.pool.snapshot_pending() == 0


def test_a_new_snapshot_takes_the_oldest_unused_one_and_its_reply_names_it(follower):
    f = follower
    seg, entry = _ref(f)
    row = _live(seg, entry)
    live = row[2].handle
    s1, s2, s3 = (_snap(f, live) for _ in range(3))
    est = _estimate(entry, live)
    copy = f.link.request(Op.CACHE_CLONE, handle=s1,
                          meta={"snapshot": False}).meta["handle"]   # s1 is used
    f.pool._budget = f.pool._resident_bytes() + est - 1
    reply = f.link.request(Op.CACHE_CLONE, handle=live, meta={"snapshot": True})
    s4 = reply.meta["handle"]
    assert reply.meta["evicted"] == [s2]
    assert set(_priced(entry)) == {s1, s3, copy, s4}
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.CACHE_CLONE, handle=s2, meta={"snapshot": False})
    assert e.value.status == Status.E_NOT_FOUND and "evicted" not in (e.value.meta or {})

    # The source of a clone is never taken for its room, though oldest.
    f.pool._budget = f.pool._resident_bytes() + _estimate(entry, s3) - 1
    reply = f.link.request(Op.CACHE_CLONE, handle=s3, meta={"snapshot": True})
    assert reply.meta["evicted"] == [copy] and set(_priced(entry)) == {
        s1, s3, s4, reply.meta["handle"]}

    # A clone the snapshots cannot make room for takes none of them.
    before = _priced(entry)
    f.pool._budget = f.pool._resident_bytes() + est - sum(before.values()) - 1
    with pytest.raises(ClusterRemoteError) as e:
        _snap(f, live)
    assert e.value.status == Status.E_NO_ROOM and _priced(entry) == before
    assert entry.snapshot_bytes == sum(before.values())


def test_a_copy_of_a_restored_copy_counts_until_it_runs(follower):
    """A copy of a restored copy that no request has run on yet, as a
    deepcopy of a restored cache makes, is no request's cache either: it
    counts from its clone, and leaves the count once it is reserved."""
    f = follower
    seg, entry = _ref(f)
    row = _live(seg, entry)                  # held: its stand-in frees it at its end
    snap = _snap(f, row[2].handle)
    copy = f.link.request(Op.CACHE_CLONE, handle=snap,
                          meta={"snapshot": False}).meta["handle"]
    again = f.link.request(Op.CACHE_CLONE, handle=copy,
                           meta={"snapshot": False}).meta["handle"]
    priced = _priced(entry)
    assert set(priced) == {snap, copy, again} and priced[again] > 0
    assert entry.snapshot_bytes == sum(priced.values())
    f.link.request(Op.CACHE_RESERVE, handle=again, meta={"tokens": 8})
    assert set(_priced(entry)) == {snap, copy}
    assert entry.snapshot_bytes == priced[snap] + priced[copy]


def test_a_batch_snapshot_is_refused_before_its_room_is_counted(follower):
    """The prefix cache's clone helper takes one row, so a snapshot of a
    batch of two is refused before any room is counted: nothing is
    priced, and no older snapshot is taken for it."""
    f = follower
    seg, entry = _ref(f)
    row = _live(seg, entry)
    snap = _snap(f, row[2].handle)
    hb = f.link.request(Op.CACHE_MAKE, model=seg.mid,
                        meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    _fill(entry, hb, rows=2, tokens=5)
    before = _priced(entry)
    f.pool._budget = f.pool._resident_bytes()   # room only by taking the older one
    with pytest.raises(ClusterRemoteError) as e:
        _snap(f, hb)
    assert e.value.status == Status.E_REFUSED and "evicted" not in (e.value.meta or {})
    assert _priced(entry) == before == {snap: before[snap]}
    assert entry.snapshot_bytes == before[snap] and f.pool.snapshot_pending() == 0


def test_a_snapshot_taken_that_runs_before_its_drop_is_kept_and_not_named(follower,
                                                                         monkeypatch):
    """The governor takes a restored copy that is no request's cache yet,
    and a request reserves it before the segment's thread drops it: the
    drop keeps it, names only the snapshot it dropped, and none of the
    bytes taken stay pending."""
    f = follower
    seg, entry = _ref(f)
    row = _live(seg, entry)
    snap = _snap(f, row[2].handle)
    copy = f.link.request(Op.CACHE_CLONE, handle=snap,
                          meta={"snapshot": False}).meta["handle"]
    host = entry.segment
    taken: list = []
    monkeypatch.setattr(host, "drop_snapshots", taken.append)
    assert f.pool.evict_snapshots(1 << 40) == sum(_priced(entry).values())
    assert entry.snapshot_bytes == 0 and f.pool.snapshot_pending() > 0
    f.link.request(Op.CACHE_RESERVE, handle=copy, meta={"tokens": 8})
    (victims,) = taken
    assert sorted(h for h, _n in victims) == sorted([snap, copy])
    type(host).drop_snapshots(host, victims)           # the drop it queued runs now
    host.call(lambda: None)
    assert f.link.stat().meta["evicted"] == [snap]
    assert host.call(lambda: copy in host.held and host.held[copy].live)
    assert f.pool.snapshot_pending() == 0 and entry.snapshot_bytes == 0
    f.link.request(Op.CACHE_RESERVE, handle=copy, meta={"tokens": 16})   # still held


def test_the_pool_books_snapshots_oldest_first_all_or_none():
    """Two segments' snapshots in one book: the oldest landed ones of
    either go, the source and one whose clone runs never do, and a booking
    they cannot cover takes nothing."""
    _, pool, _ = make_pool(64, {})
    a, b = _segment(pool, "/a.gguf", 1), _segment(pool, "/b.gguf", 1)
    base = pool._resident_bytes()
    for e, h in ((a, 1), (b, 2), (a, 3)):
        assert pool.book_snapshot(e, h, GB) == []
        pool.snapshots_changed(e, {h: GB})
    assert pool.book_snapshot(b, 4, GB) == []                # its clone runs
    assert (a.snapshot_bytes, b.snapshot_bytes) == (2 * GB, 2 * GB)
    assert pool.figures.snapshots == 4 * GB and pool._resident_bytes() == base + 4 * GB
    pool._budget = base + 4 * GB
    with pytest.raises(SegmentNoRoom):
        pool.book_snapshot(a, 5, 4 * GB)                    # only three have landed
    assert pool.figures.snapshots == 4 * GB and pool.snapshot_pending() == 0
    taken = pool.book_snapshot(a, 5, 2 * GB, source=1)
    assert taken == [(b.segment, 2, GB), (a.segment, 3, GB)]
    assert (a.snapshot_bytes, b.snapshot_bytes) == (3 * GB, GB)
    assert pool.snapshot_pending() == 2 * GB
    pool.snapshots_dropped(b.segment, [2])
    pool.snapshots_dropped(a.segment, [3])
    pool.snapshots_changed(a, {5: None})                     # its clone failed
    assert a.snapshot_bytes == GB and pool.figures.snapshots == 2 * GB
    assert pool.clear() and pool.figures.snapshots == 0 and not pool._snaps


def test_the_governor_frees_peer_snapshots_oldest_first_before_an_idle_segment(monkeypatch):
    """Real hosts: the store counts the snapshots once beside the idle
    segment, frees them oldest first as pending bytes until each host has
    dropped them, and takes the segment only for what they cannot
    cover."""
    _, pool, _ = make_pool(64, {})
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", pool,
                        raising=False)
    monkeypatch.setattr(cm, "_snapshots", PeerSnapshots(pool))
    entry = _segment(pool, "/s.gguf", 1)
    live = _op(entry, Op.CACHE_MAKE)["handle"]
    _fill_direct(entry, live)
    snaps = [_op(entry, Op.CACHE_CLONE, [live], {"snapshot": True})["handle"]
             for _ in range(2)]
    _op(entry, Op.CACHE_FREE, [live])
    host = entry.segment
    sizes = host.call(lambda: [host.held[h].nbytes for h in snaps])
    assert entry.busy == 0 and entry.snapshot_bytes == sum(sizes)
    assert cm.peer_reclaimable_bytes() == entry.footprint + sum(sizes)

    gate = threading.Event()
    host.post(gate.wait)                     # the host is busy: the drop waits
    assert cm.evict_peer_bytes(1) == (0, sizes[0])
    assert cm.peer_pending_bytes() == sizes[0] and entry.snapshot_bytes == sizes[1]
    assert cm.peer_reclaimable_bytes() == entry.footprint + sizes[1]
    gate.set()
    host.call(lambda: None)
    assert cm.peer_pending_bytes() == 0 and host.call(lambda: list(host.held)) == snaps[1:]

    assert cm.evict_peer_bytes(sizes[1] + 1) == (0, sizes[1] + entry.footprint)
    assert entry.gone.wait(60)
    for t in threading.enumerate():
        if t.name == "gmlx-segment-shed":
            t.join(60)
    assert cm.peer_pending_bytes() == 0
    assert cm.peer_reclaimable_bytes() == 0 and not pool._snaps


# The coordinator meets a dropped snapshot as a miss.

def test_a_stored_prefix_the_governor_drops_is_named_and_is_a_miss_with_no_op(follower,
                                                                            monkeypatch):
    f = follower
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", f.pool,
                        raising=False)
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    live = _live(seg, entry)
    assert man.store_exact_cache(tokens, live)
    _after_frees(f)
    stored = man._exact_cache[next(iter(man._exact_cache))].prompt_cache[2]
    nb = _priced(entry)[stored.handle]
    assert entry.busy == 1                    # the live row: no idle segment to take
    assert cm.peer_reclaimable_bytes() == nb
    assert cm.evict_peer_bytes(1) == (0, nb)
    entry.segment.call(lambda: None)
    assert cm.peer_pending_bytes() == 0 and entry.snapshot_bytes == 0
    assert not stored.evicted
    other = f.a.link_to(f.b)                  # a link that made none hears of none
    assert "evicted" not in other.stat().meta
    other.bye()
    assert f.link.stat().meta["evicted"] == [stored.handle] and stored.evicted
    assert "evicted" not in f.link.stat().meta

    n = len(seg.ops)
    assert man.lookup_exact_cache(tokens + [40]) == (None, 0) and not man._exact_cache
    assert seg.ops[n:] == []
    handle = stored.handle
    del stored
    gc.collect()
    assert handle not in seg.frees


def test_a_restore_that_meets_a_dropped_handle_before_its_name_is_a_miss(follower):
    """The reply of the restore itself names the handle: the stand-in is
    marked and the restore is a miss."""
    f = follower
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    assert man.store_exact_cache(tokens, _live(seg, entry))
    _after_frees(f)
    stored = man._exact_cache[next(iter(man._exact_cache))].prompt_cache[2]
    assert f.pool.evict_snapshots(1) > 0
    entry.segment.call(lambda: None)
    assert man.lookup_exact_cache(tokens + [40]) == (None, 0) and not man._exact_cache
    assert seg.ops[-1] == ("CACHE_CLONE", [stored.handle]) and stored.evicted


def test_a_handle_of_an_earlier_link_is_a_miss_and_that_links_end_freed_it(follower):
    f = follower
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    assert man.store_exact_cache(tokens, _live(seg, entry))
    _after_frees(f)
    assert entry.snapshot_bytes > 0
    f.link.bye()
    f.b.settle()
    assert entry.snapshot_bytes == 0 and _priced(entry) == {}
    f.link = f.a.link_to(f.b)
    seg.mid = _load(f).model
    assert man.lookup_exact_cache(tokens + [40]) == (None, 0) and not man._exact_cache


# Frees on an idle link.

def _on_free(monkeypatch) -> threading.Event:
    freed = threading.Event()
    real = SegmentHost.op

    def op(self, op, handles, meta, new):
        out = real(self, op, handles, meta, new)
        if Op(op) == Op.CACHE_FREE:
            freed.set()
        return out
    monkeypatch.setattr(SegmentHost, "op", op)
    return freed


def test_a_snapshot_dropped_on_an_idle_link_is_freed_on_the_timer(follower, monkeypatch):
    f = follower
    seg, entry = _ref(f)
    remote = _live(seg, entry)[2]
    snap = remote.prefix_cache_clone()
    handle = snap.handle
    assert handle in _priced(entry)
    freed = _on_free(monkeypatch)
    n = len(seg.ops)
    del snap
    gc.collect()
    assert seg.frees == [handle]
    assert freed.wait(30)                     # no request since: the timer sent it
    assert seg.ops[n:] == [] and f.link.pending_frees() == 0
    assert handle not in _priced(entry) and link_mod.FREE_FLUSH_S < 1


def test_frees_queued_while_a_request_holds_the_link_go_once_it_lets_go(follower,
                                                                       monkeypatch):
    f = follower
    _seg, entry = _ref(f)
    h = f.link.request(Op.CACHE_MAKE, model=1, meta={}).meta["handle"]
    freed = _on_free(monkeypatch)
    busy = threading.Event()
    flusher = link_mod._FLUSHER
    real = flusher._dispatch

    def dispatch(due):
        if f.link in due and f.link._lock.locked():
            busy.set()                        # the flusher found it held
        return real(due)
    monkeypatch.setattr(flusher, "_dispatch", dispatch)
    with f.link._lock:                        # a request in flight
        f.link.queue_free(h)
        assert busy.wait(30) and not freed.is_set()
    assert freed.wait(30) and entry.segment.call(lambda: h not in entry.segment.held)


# The stand-in's side.

class _Script(Conn):
    """A connection that answers each request with the next scripted
    frame and takes NO_REPLY frames silently."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent: list = []
        self._closed = False

    def send(self, frame, *, deadline, stall_s=None):
        self.sent.append(frame)

    def recv(self, *, deadline, preauth=False, stall_s=None, drain_oversize=False):
        return self.replies.pop(0)(self.sent[-1])

    def close(self):
        self._closed = True

    @property
    def closed(self):
        return self._closed


def test_a_replys_evicted_reaches_the_link_whatever_its_status():
    got: list = []
    conn = _Script([lambda r: r.reply(meta={"evicted": [7, 9]}),
                    lambda r: r.reply(status=Status.E_NOT_FOUND,
                                      meta={"error": "gone", "evicted": [11]}),
                    lambda r: r.reply(meta={"evicted": ["7"]})])
    link = Link(conn, peer="beta")
    link.on_evicted = got.append
    link.ping()
    with pytest.raises(ClusterRemoteError):
        link.request(Op.CACHE_CLONE, handle=11)
    assert got == [[7, 9], [11]] and not link.closed
    with pytest.raises(ClusterProtocolError, match="evicted"):
        link.ping()
    assert link.closed and got == [[7, 9], [11]]


def test_a_marked_stand_in_is_a_miss_with_no_op_and_frees_nothing():
    seg = FakeSegment()
    remote = RemoteSegmentCache(seg)
    seg.forward(remote, 8)
    stored = remote.prefix_cache_clone()
    restored = stored.prefix_cache_clone(min_capacity_tokens=8)
    assert mark_evicted(seg, [stored.handle, restored.handle, 999]) == 2
    assert stored.evicted and restored.evicted and not remote.evicted
    n = len(seg.ops)
    for miss in (lambda: stored.prefix_cache_clone(min_capacity_tokens=8),
                 lambda: restored.prefix_cache_clone(),
                 lambda: restored.prefix_cache_reserve(16),
                 lambda: RemoteSegmentCache.merge([remote, restored])):
        with pytest.raises(ClusterCacheMiss, match="dropped"):
            miss()
    assert len(seg.ops) == n
    handles = (stored.handle, restored.handle)
    stored = restored = None
    gc.collect()
    assert not set(handles) & set(seg.freed)
    other = FakeSegment(4, 6, "gamma")
    assert mark_evicted(other, [remote.handle]) == 0 and not remote.evicted
    assert mark_evicted(seg, [remote.handle]) == 1 and remote.evicted


def test_a_reserve_on_a_dropped_copy_is_a_miss():
    seg = FakeSegment()
    remote = RemoteSegmentCache(seg)
    seg.forward(remote, 8)
    fresh = remote.prefix_cache_clone().prefix_cache_clone(min_capacity_tokens=8)
    for status in (Status.E_NOT_FOUND, Status.E_STALE, Status.E_EVICTED):
        seg.fail[Op.CACHE_RESERVE] = status
        with pytest.raises(ClusterCacheMiss, match=status.name):
            fresh.prefix_cache_reserve(16)
    seg.fail[Op.CACHE_RESERVE] = Status.E_BUSY
    with pytest.raises(ClusterRemoteError):
        fresh.prefix_cache_reserve(16)


def test_hosting_installs_its_store_until_it_closes(nodes):
    _a, b = nodes
    _, pool, _ = make_pool(64, {})
    first = Hosting(b.listener, pool, lambda i, n: None)
    second = Hosting(b.listener, pool, lambda i, n: None)
    assert cm.snapshot_store() is second.snapshots
    first.close()
    assert cm.snapshot_store() is second.snapshots
    second.close()
    assert cm.snapshot_store() is None


# A hit takes no snapshot's room.

@pytest.mark.parametrize("slack", [0, 1])
def test_a_hit_keeps_the_entry_it_hit_and_its_neighbour(follower, slack):
    """Two stored prefixes, the budget full or with one entry of slack. A
    lookup's copy is one CLONE that runs as a request's cache, so it takes
    no snapshot's room: both entries outlive any number of hits. The entry
    hit last is the newest, so a store that needs one entry's room takes
    the other."""
    f = follower
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=8, block_size=16,
                         overrides={"checkpoint_entries": 3})
    t1, t2, t3 = list(range(32)), list(range(100, 132)), list(range(200, 232))
    assert man.store_exact_cache(t1, _live(seg, entry))
    assert man.store_exact_cache(t2, _live(seg, entry))
    _after_frees(f)
    stored = {i: e.prompt_cache[2] for i, e in enumerate(man._exact_cache.values())}
    one = max(_priced(entry).values())
    f.pool._budget = f.pool._resident_bytes() + slack * one
    for tokens in (t1, t2, t1, t2, t1):
        got, n = man.lookup_exact_cache(tokens + [40])
        assert n == 32
        del got
        _after_frees(f)
    assert not any(s.evicted for s in stored.values())
    assert set(_priced(entry)) == {s.handle for s in stored.values()}
    assert f.pool.snapshot_pending() == 0

    live = _live(seg, entry)
    est = _estimate(entry, live[2].handle)
    f.pool._budget = f.pool._resident_bytes() + est - (1 - slack) * one
    assert man.store_exact_cache(t3, live)
    _after_frees(f)
    f.link.ping()
    assert not stored[0].evicted and stored[1].evicted is (slack == 0)
    assert man.lookup_exact_cache(t1 + [40])[1] == 32
    assert man.lookup_exact_cache(t2 + [40])[1] == (0 if slack == 0 else 32)


# Every room check takes peer snapshots first.

def _busy_segment_with_snapshots(pool, *sizes, weight_gb=1):
    """A segment with a live request cache and landed peer snapshots of
    ``sizes`` bytes."""
    seg = _segment(pool, "/s.gguf", weight_gb)
    pool.segment_rows(seg, 1)
    for h, n in enumerate(sizes, 1):
        pool.book_snapshot(seg, h, n)
        pool.snapshots_changed(seg, {h: n})
    return seg


def _dropped(pool, seg) -> None:
    """Wait until the segment's thread ran the drops posted to it."""
    seg.segment.call(lambda: None)
    assert pool.snapshot_pending() == 0


def test_a_local_load_takes_peer_snapshots_before_its_own_idle_model():
    _, pool, _ = make_pool(10, {"/m.gguf": 3, "/new.gguf": 3})
    acquire(pool, "/m.gguf")
    seg = _busy_segment_with_snapshots(pool, 4 * GB)
    acquire(pool, "/new.gguf")
    _dropped(pool, seg)
    assert pool.resident_entry("/m.gguf") is not None and not seg.draining
    assert pool.figures.snapshots == 0 and seg.snapshot_bytes == 0


def test_a_local_load_takes_a_busy_segments_snapshots_and_does_not_drain_it():
    """This Mac's model is busy too: the snapshots make the room, so the
    segment is not drained."""
    _, pool, _ = make_pool(10, {"/m.gguf": 3, "/new.gguf": 3})
    pool.drain_wait_s = 0
    pool.acquire("/m.gguf", None, "auto")
    seg = _busy_segment_with_snapshots(pool, 2 * GB, 2 * GB)
    acquire(pool, "/new.gguf")
    _dropped(pool, seg)
    assert not seg.draining and not seg.gone.is_set()
    assert seg.snapshot_bytes == 2 * GB             # one was enough
    assert pool.resident_entry("/m.gguf") is not None


def test_a_peer_load_counts_landed_snapshots_as_room():
    """A segment's LOAD that fits once the landed snapshots go is placed,
    and takes them; this Mac's model stays."""
    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    pool.acquire("/m.gguf", None, "auto")
    seg = _busy_segment_with_snapshots(pool, 4 * GB)
    other = _segment(pool, "/t.gguf", 4)
    _dropped(pool, seg)
    assert other.segment is not None and seg.snapshot_bytes == 0
    assert pool.resident_entry("/m.gguf") is not None


def test_a_lora_turn_takes_peer_snapshots_before_an_idle_model():
    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    acquire(pool, "/m.gguf")
    seg = _busy_segment_with_snapshots(pool, 4 * GB)
    torn: list = []
    with pool._lock:
        assert pool._evict_for_room(4 * GB, torn=torn, strict=True)
    assert torn == [] and seg.snapshot_bytes == 0
    _dropped(pool, seg)
    pool.book_snapshot(seg, 5, GB)
    pool.snapshots_changed(seg, {5: GB})
    with pool._lock:          # all or none: the snapshot and the model fall short
        assert not pool._evict_for_room(10 * GB, torn=torn, strict=True)
    assert torn == [] and seg.snapshot_bytes == GB
    assert pool.resident_entry("/m.gguf") is not None


def test_plans_and_upload_intake_count_landed_snapshots_as_free(monkeypatch):
    """A plan beside the pool, a streamed model's price and the upload
    intake read the landed peer snapshots as free, as every room check
    takes them first; one whose clone runs counts as held. With none, the
    figures are what they were."""
    from gmlx.serve.patches import body_intake

    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", pool,
                        raising=False)
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    owner = acquire(pool, "/m.gguf")
    seg = _segment(pool, "/s.gguf", 1)
    pool.segment_rows(seg, 1)
    before = (body_intake.free_bytes(), pool.plan_beside(owner))
    assert before == (6 * GB, GB) and pool.figures.snapshots_ready == 0
    pool.book_snapshot(seg, 1, GB)                       # its clone runs: held
    assert body_intake.free_bytes() == 5 * GB and pool.plan_beside(owner) == 2 * GB
    room = pool._budget - pool._resident_bytes()
    pool.book_snapshot(seg, 2, room)
    pool.snapshots_changed(seg, {2: room})
    assert body_intake.free_bytes() == 5 * GB and pool.plan_beside(owner) == 2 * GB


def test_an_upload_the_measured_room_refuses_takes_no_peer_snapshot(monkeypatch):
    """The budget is 1 GB short of an upload and the landed snapshots
    cover it, but the measured room, with them read as coming free, still
    cannot hold it: none is taken, all or none. With room enough beside
    them they go, and the upload is admitted."""
    _, pool, _ = make_pool(10, {"/m.gguf": 5})
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    pool._store_live = lambda: 0
    acquire(pool, "/m.gguf")
    seg = _segment(pool, "/s.gguf", 1)
    pool.segment_rows(seg, 1)
    pool.book_snapshot(seg, 1, 3 * GB)
    pool.snapshots_changed(seg, {1: 3 * GB})
    assert not pool.upload_admit(2 * GB, GB // 2)
    assert seg.snapshot_bytes == 3 * GB and pool._incoming == 0
    assert pool.upload_admit(2 * GB, 3 * GB // 2)
    assert seg.snapshot_bytes == 0 and pool._incoming == 2 * GB
    pool.upload_done(2 * GB)
    pool.segment_rows(seg, -1)


def test_reclaimable_peer_bytes_count_only_landed_snapshots(monkeypatch):
    """A busy segment holds one landed snapshot and one whose clone runs:
    the governor counts what it can take, and takes all of it."""
    _, pool, _ = make_pool(64, {})
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", pool,
                        raising=False)
    monkeypatch.setattr(cm, "_snapshots", PeerSnapshots(pool))
    seg = _busy_segment_with_snapshots(pool, GB)
    pool.book_snapshot(seg, 2, GB)                       # its clone runs
    room = cm.peer_reclaimable_bytes()
    assert room == GB and cm.evict_peer_bytes(room) == (0, room)
    _dropped(pool, seg)


def test_a_snapshot_asked_for_during_a_drain_is_no_room():
    """This Mac's load needs more than the landed snapshot, so the busy
    segment drains; a snapshot asked for on it then is refused, and takes
    no older one."""
    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    pool.acquire("/m.gguf", None, "auto")
    seg = _busy_segment_with_snapshots(pool, GB // 2)
    with pool._lock:                       # what _drain_wait does under the lock
        assert pool._drain_for(7 * GB) == [seg] and seg.draining
        pool._drain_held += 7 * GB
        pool._publish()
    with pytest.raises(SegmentNoRoom, match="drains"):
        pool.book_snapshot(seg, 2, GB // 4)
    assert seg.snapshot_bytes == GB // 2 and pool.snapshot_pending() == 0


# A drop frees with no lock held and clears nothing; a measure reads its
# own drops in flight as free, and clears MLX's cache under the wired cap.

def _wired_cap(monkeypatch):
    """A measure reads MLX's buffer cache as used, as under the wired cap,
    so one clears it first once a take of this Mac's landed. Clears are
    counted, each with whether the pool's lock was held."""
    import mlx.core as mx

    real = cm.clear_if_dirty
    monkeypatch.setattr(cm, "clear_if_dirty", lambda applies=None: real(None))
    monkeypatch.setattr(cm, "_dirty", False)
    clears: list = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append(
        threading.current_thread().name))
    return clears


def test_a_drop_lets_go_of_its_caches_with_no_lock_held_and_clears_nothing(
        follower, monkeypatch):
    """A stored prefix's snapshot that a room check takes is dropped on
    its segment's thread: it leaves the measures' coming bytes before its
    caches are let go, which runs with the pool's lock free, and its bytes
    are back after. The drop clears no cache; the next measure under the
    wired cap clears it once, with no lock held, and the one after it
    clears nothing."""
    import weakref

    f = follower
    clears = _wired_cap(monkeypatch)
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=64, block_size=16)
    assert man.store_exact_cache(list(range(512)), _live(seg, entry, tokens=512))
    _after_frees(f)
    host = entry.segment
    (h,) = _priced(entry)
    ref = host.call(lambda: weakref.ref(host.held[h]))
    seen: list = []
    unhold = host._unhold

    def spy(victims):
        seen.append(("before", f.pool._lock._is_owned(),
                     f.pool._coming_bytes(owner), f.pool.snapshot_pending()))
        out = unhold(victims)
        seen.append(("after", ref() is None, f.pool.snapshot_pending()))
        return out
    monkeypatch.setattr(host, "_unhold", spy)
    with f.pool._deadline_scope():
        from gmlx.serve.residency_segment import _OWNER

        owner = _OWNER.get()
        with f.pool._lock:
            taken = f.pool._free_snaps(1, "for the test")
        host.call(lambda: None)
        assert taken > 0 and clears == []
        assert seen == [("before", False, 0, taken), ("after", True, taken)]
        assert f.pool.snapshot_pending() == 0
        got: list = []
        f.pool._coming_free(lambda coming: got.append(coming()))
        f.pool._coming_free(lambda coming: got.append(coming()))
    assert got == [0, 0] and clears == ["MainThread"]


def test_a_store_at_a_full_budget_clears_at_the_next_measure_alone(follower,
                                                                    monkeypatch):
    """One stored prefix and the budget full but for a byte short of the
    next one: its store takes the first snapshot for its room, which its
    segment's thread drops at once. The new clone need not reuse those
    buffers, so the landing marks MLX's cache dirty, as any does: no clear
    at the store, one at the measure after it, and none at the next."""
    f = follower
    clears = _wired_cap(monkeypatch)
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=64, block_size=16)
    assert man.store_exact_cache(list(range(32)), _live(seg, entry))
    _after_frees(f)
    (first,) = _priced(entry)
    live = _live(seg, entry)
    f.pool._budget = f.pool._resident_bytes() + _estimate(entry, live[2].handle) - 1
    assert man.store_exact_cache(list(range(100, 132)), live)
    _after_frees(f)
    assert first not in _priced(entry) and len(_priced(entry)) == 1
    assert clears == [] and cm._dirty
    f.pool._coming_free(lambda coming: coming())
    f.pool._coming_free(lambda coming: coming())
    assert clears == ["MainThread"]


def test_a_snapshot_is_counted_at_the_bytes_its_clone_holds(follower, monkeypatch):
    """A 32-token row's cache grows in steps, so its buffers hold room for
    more tokens than it has. The snapshot of it copies the 32 tokens: the
    pool counts it at those bytes before the clone, the bytes it holds once
    landed, and not at its source's buffers."""
    f = follower
    seg, entry = _ref(f)
    live = _live(seg, entry)
    source = entry.segment.call(lambda: _nbytes(entry.segment.held[live[2].handle].caches))
    booked: list = []
    real = f.pool.book_snapshot
    monkeypatch.setattr(f.pool, "book_snapshot", lambda e, h, n, src=None: (
        booked.append(n), real(e, h, n, src))[1])
    snap = _snap(f, live[2].handle)
    landed = _priced(entry)[snap]
    assert booked == [landed] and landed < source


def _feed(c, *chunks):
    """Append chunks of float16 keys and values of these many tokens."""
    import mlx.core as mx

    for n in chunks:
        k, v = (mx.random.normal((1, 2, n, 64)).astype(mx.float16) for _ in range(2))
        c.update_and_fetch(k, v)
    return c


def _msa(*chunks):
    """minimax_m3's segment cache, its keys, values and indexer keys fed
    in step."""
    import mlx.core as mx

    from gmlx.models.minimax_m3 import MSAKVCache

    c = MSAKVCache()
    for n in chunks:
        k, v = (mx.random.normal((1, 2, n, 64)).astype(mx.float16) for _ in range(2))
        c.update_and_fetch_msa(k, v, mx.random.normal((1, 1, n, 32)).astype(mx.float16))
    return c


def _arrays():
    import mlx.core as mx

    from gmlx.cache import kv_cache as kc

    c = kc.ArraysCache(2)
    c[0] = mx.random.normal((1, 3, 64)).astype(mx.float16)
    c[1] = mx.random.normal((1, 2, 16, 16))
    return c


def _clone_cases():
    from gmlx.cache import kv_cache as kc

    return {
        "plain": lambda: _feed(kc.KVCache(), 40, 1, 1, 1),
        "plain empty": kc.KVCache,
        "batch": lambda: _feed(kc.BatchKVCache([0]), 40, 1, 1),
        "batch left padded": lambda: _feed(kc.BatchKVCache([3]), 40, 1, 1),
        "rotating in its window": lambda: _feed(kc.RotatingKVCache(64), 20, 1, 1, 1),
        "rotating past its window": lambda: _feed(kc.RotatingKVCache(32), 20, 30),
        "rotating wrapped": lambda: _feed(kc.RotatingKVCache(32), 40, *[1] * 40),
        "batch rotating": lambda: _feed(kc.BatchRotatingKVCache(32, [0]), 20, 30),
        "buffered rotating": lambda: _feed(kc.BufferedRotatingKVCache(32), 20, 30),
        "chunked": lambda: _feed(kc.ChunkedKVCache(64), 40),
        "chunked past a step": lambda: _feed(kc.ChunkedKVCache(512), 300),
        "quantized": lambda: _feed(kc.QuantizedKVCache(64, 8), 40, 1, 1),
        "msa": lambda: _msa(40, 1, 1),
        "arrays": _arrays,
        "composite": lambda: kc.CacheList(_feed(kc.KVCache(), 40),
                                          _feed(kc.RotatingKVCache(32), 20, 30)),
    }


@pytest.mark.parametrize("name", list(_clone_cases()))
def test_a_snapshot_is_booked_at_the_bytes_its_clone_lands_at_for_each_cache(name):
    """For each cache a segment can hold, the booking made before a
    snapshot's clone is the bytes the prefix cache's clone helper lands
    at: a plain cache's tokens and not its grown buffer, a window's or a
    chunk's whole buffer, a quantized cache's packed state, minimax_m3's
    indexer keys with its keys and values, an SSM's arrays, each part of a
    composite. Never below them, so a store never
    runs the pool over its budget until the clone lands."""
    from gmlx._vendor.mlx_vlm.apc import _clone_prompt_cache_for_apc

    src = [_clone_cases()[name]()]
    booked = _clone_bytes(src)
    clone = _clone_prompt_cache_for_apc(src, min_capacity_tokens=None)
    assert clone is not None
    landed = _nbytes(clone)
    assert booked >= landed and booked == landed, (booked, landed, _nbytes(src))


def _under_the_cap(monkeypatch):
    """A measure reads MLX's buffer cache as used, as under the wired cap."""
    import gmlx.serve.capacity as capmod

    monkeypatch.setattr(capmod, "cap_applies", lambda: True)
    monkeypatch.setattr(cm, "_dirty", False)


def test_a_drop_that_lands_inside_a_measure_reads_as_free_under_the_cap(
        follower, monkeypatch):
    """Under the cap a load's measure clears MLX's cache first, then reads
    memory, then its coming bytes. Its own take's drop lands after that
    clear and before the reads, as one can while the load gate waits for
    the keep-alive: the measure reads once more, after a clear, and the
    bytes read as free."""
    import mlx.core as mx

    f = follower
    _under_the_cap(monkeypatch)
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=64, block_size=16)
    assert man.store_exact_cache(list(range(512)), _live(seg, entry, tokens=512))
    _after_frees(f)
    snap = sum(_priced(entry).values())
    host = entry.segment
    host.call(lambda: mx.clear_cache())
    monkeypatch.setattr(cm, "_dirty", False)
    go = threading.Event()
    assert host.post(lambda: go.wait(30))
    reads: list = []
    with f.pool._deadline_scope():
        with f.pool._lock:
            taken = f.pool._free_snaps(snap, "for the test")
        base = mx.get_cache_memory()

        def measure(coming):
            if not go.is_set():
                go.set()
                host.call(lambda: None)          # the drop lands mid-measure
            reads.append((mx.get_cache_memory() - base, coming()))
            return reads[-1]
        cache, coming = f.pool._coming_free(measure)
    assert taken == snap and len(reads) == 2
    assert reads[0][0] - reads[0][1] >= snap // 2      # the first read short
    assert cache - coming < snap // 2


def test_a_stores_victims_leave_mlx_cache_before_the_next_measure_under_the_cap(
        follower, monkeypatch):
    """Under the cap, a peer's store at a full budget takes an older
    snapshot whose buffers its larger clone cannot reuse. The next
    measure reads none of them as used in MLX's cache, as with a store
    that had room and took nothing."""
    import mlx.core as mx

    f = follower
    _under_the_cap(monkeypatch)
    seg, entry = _ref(f)
    host = entry.segment
    man = apc.APCManager(num_blocks=256, block_size=16)
    assert man.store_exact_cache(list(range(256)), _live(seg, entry, tokens=256))
    _after_frees(f)
    first = sum(_priced(entry).values())

    def store(start, room):
        live = _live(seg, entry, tokens=512)
        est = _estimate(entry, live[2].handle)
        f.pool._budget = f.pool._resident_bytes() + est - (0 if room else first)
        host.call(lambda: mx.clear_cache())
        monkeypatch.setattr(cm, "_dirty", False)
        before = mx.get_cache_memory()
        assert man.store_exact_cache(list(range(start, start + 512)), live)
        _after_frees(f)
        with f.pool._deadline_scope():
            after = f.pool._coming_free(lambda coming: mx.get_cache_memory())
        return after - before, sum(1 for n in _priced(entry).values() if n == first)

    grew, kept = store(1000, room=True)
    assert kept == 1
    grew_victim, kept = store(2000, room=False)
    assert kept == 0
    assert grew_victim - grew < first // 2


def test_a_measure_reads_only_its_own_drops_in_flight_as_free():
    """Two scopes, a load's and a LoRA turn's, and request bodies, each take
    a peer snapshot whose drop waits behind a peer's op. Each measure reads
    its own scope's bytes as coming free and no other's; the body's count
    for no measure."""
    _, pool, _ = make_pool(10, {})
    seg = _busy_segment_with_snapshots(pool, GB, GB, GB)
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(60))
    got: dict = {}
    try:
        for name in ("load", "turn"):
            with pool._deadline_scope():
                with pool._lock:
                    assert pool._free_snaps(GB, "for the test") == GB
                got[name] = pool._coming_free(lambda coming: coming())
        body = pool._budget - pool._resident_bytes() + 1     # one byte into its room
        assert pool.take_body_room(body, "for the test")
        with pool._deadline_scope():
            got["other"] = pool._coming_free(lambda coming: coming())
        got["none"] = pool._coming_free(lambda coming: coming())
        assert pool.snapshot_pending() == 3 * GB
    finally:
        go.set()
    _dropped(pool, seg)
    assert got == {"load": GB, "turn": GB, "other": 0, "none": 0}


def test_a_drop_stuck_past_the_drain_wait_counts_as_used(monkeypatch, caplog):
    """A peer's op holds the segment's thread past drain_wait_s, so the
    drop of a snapshot a load took never runs. Until then the load's
    measure reads its bytes as free; from then on as used, with one log
    line, and the governor counts them pending no more."""
    from gmlx.serve import residency_segment

    _, pool, _ = make_pool(10, {})
    pool.drain_wait_s = 30.0
    clock = [1000.0]
    monkeypatch.setattr(residency_segment, "time",
                        SimpleNamespace(monotonic=lambda: clock[0]))
    seg = _busy_segment_with_snapshots(pool, GB)
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(60))
    seen: list = []
    try:
        with pool._deadline_scope(clock[0] + 3600):
            with pool._lock:
                assert pool._free_snaps(GB, "for the test") == GB
            for step in (29.0, 1.0, 5.0):
                clock[0] += step
                seen.append((pool._coming_free(lambda coming: coming()),
                             pool.snapshot_pending()))
    finally:
        go.set()
    _dropped(pool, seg)
    assert seen == [(GB, GB), (0, 0), (0, 0)]
    lines = [r for r in caplog.records if "is not back yet" in r.getMessage()]
    assert len(lines) == 1


def test_a_body_holds_its_room_against_the_next_peer_snapshot(monkeypatch):
    """Peer snapshots fill a 10 GB budget beside an idle 3 GB model. A 2 GB
    request body takes a 3 GB snapshot's room. While it holds that room, a
    peer's next 3 GB snapshot books beside it: it takes the other landed
    snapshot, and what the pool holds and the body together stay in the
    budget. Once the body is released its room is anyone's."""
    from gmlx.serve.patches import body_intake

    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", pool,
                        raising=False)
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    acquire(pool, "/m.gguf")
    seg = _busy_segment_with_snapshots(pool, 3 * GB, 3 * GB)
    hold = body_intake.BodyHold()
    try:
        hold.admit(2 * GB, body_intake.free_beside(hold), lambda: RuntimeError("413"))
        _dropped(pool, seg)
        assert pool.book_snapshot(seg, 9, 3 * GB) == [(seg.segment, 2, 3 * GB)]
        seg.segment.drop_snapshots([(2, 3 * GB)])       # as its host does
        pool.snapshots_changed(seg, {9: 3 * GB})
        _dropped(pool, seg)
        assert pool._resident_bytes() + body_intake.held_bytes() <= pool._budget
    finally:
        hold.release()
    assert pool._body_bytes == 0
    assert pool.book_snapshot(seg, 10, 3 * GB) == []


@pytest.mark.skipif(not _real_apple_gpu(),
                    reason="needs a real Apple GPU")
def test_a_dropped_snapshot_is_not_left_in_mlx_cache(follower, monkeypatch):
    """On the GPU, the buffers of a snapshot a room check took leave MLX's
    cache at the first measure under the wired cap after its segment's
    thread drops it, so that measure, which counts the cache as used,
    reads them free."""
    import mlx.core as mx

    f = follower
    real = cm.clear_if_dirty
    monkeypatch.setattr(cm, "clear_if_dirty", lambda applies=None: real(None))
    seg, entry = _ref(f)
    man = apc.APCManager(num_blocks=64, block_size=16)
    assert man.store_exact_cache(list(range(512)), _live(seg, entry, tokens=512))
    _after_frees(f)
    snap = sum(_priced(entry).values())
    host = entry.segment
    host.call(lambda: mx.clear_cache())
    before = mx.get_cache_memory()
    with f.pool._lock:
        taken = f.pool._free_snaps(snap, "for the test")
    host.call(lambda: None)
    after = f.pool._coming_free(lambda coming: mx.get_cache_memory())
    assert taken == snap and f.pool.snapshot_pending() == 0
    assert after - before < snap // 2, (before, after, snap)


def test_a_measure_reads_a_drop_in_flight_as_free_and_waits_for_none():
    """A peer's long op holds the segment's thread, so the drop of the
    snapshot a room check took waits behind it. The measure returns at
    once and reads its bytes as free; once the drop lands it reads them
    in the headroom instead."""
    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    pool.drain_wait_s = 1.0
    seg = _busy_segment_with_snapshots(pool, GB)
    freed = {"head": 2 * GB}
    pool._headroom_fn = lambda: freed["head"]
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(60))
    hits: list = []
    pool._seam = hits.append
    with pool._deadline_scope():
        with pool._lock:
            assert pool._free_snaps(GB, "for the test") == GB
        assert pool._measured_lora_room() == 3 * GB and pool.snapshot_pending() == GB
        assert "shed-wait" not in hits
        go.set()
        _dropped(pool, seg)
        freed["head"] = 3 * GB
        assert pool._measured_lora_room() == 3 * GB


def test_the_load_gate_and_the_keep_check_read_a_drop_in_flight_as_free(
        monkeypatch):
    """With the drop of a taken snapshot held behind a peer's op, a load's
    gate reads its bytes as free headroom, and a MoE's keep check reads
    them as unwired, in the check and in its settle wait."""
    import gmlx.serve.capacity as cap
    import gmlx.stream.budget as bmod

    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    seg = _busy_segment_with_snapshots(pool, GB)
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(60))
    seen: list = []
    monkeypatch.setattr(_mem_policy, "preload_gate", lambda w, m, **k: seen.append(
        ("gate", cap.freeing_now(k["freeing_bytes"]))))
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: 1)
    monkeypatch.setattr("gmlx.load.discovery.text_tensor_bytes", lambda p: 5 * GB)
    monkeypatch.setattr(cap, "deferred_table_bytes", lambda p, env=None: 0)
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: 0)
    monkeypatch.setattr(bmod, "kv_room_bytes",
                        lambda p, env=None, resident=True: SimpleNamespace(bytes=0))

    def check(*a, freeing_bytes=0, **k):
        seen.append(("check", cap.freeing_now(freeing_bytes)))
        return SimpleNamespace(fits=True)

    def settled(judge, freeing_bytes=0):
        seen.append(("settle", cap.freeing_now(freeing_bytes)))
        return judge()
    monkeypatch.setattr(bmod, "check_wire_with_tables", check)
    monkeypatch.setattr(bmod, "settled_wire_check", settled)
    try:
        with pool._deadline_scope():
            with pool._lock:
                assert pool._free_snaps(GB, "for the test") == GB
            pool._gate(2 * GB, "/x.gguf")
            pool._keep_check("/x.gguf")
    finally:
        go.set()
    _dropped(pool, seg)
    assert seen == [("gate", GB), ("settle", GB), ("check", GB)]


def test_a_measure_a_drop_lands_in_reads_once_more_and_each_byte_once():
    """A drop lands while a measure runs, before it reads memory: the
    memory it reads holds the bytes as free, and the coming bytes it reads
    after hold them no more, so it reads them once. As a take landed while
    it ran, the measure reads once more, the bytes back in memory and none
    coming; with no landing it reads once."""
    _, pool, _ = make_pool(10, {})
    seg = _busy_segment_with_snapshots(pool, GB)
    go = threading.Event()
    assert seg.segment.post(lambda: go.wait(60))
    free = {"head": 2 * GB}
    runs: list = []

    def measure(coming):
        runs.append(coming())
        go.set()
        _dropped(pool, seg)
        free["head"] = 3 * GB             # the memory read after the drop
        return free["head"] + coming()
    with pool._deadline_scope():
        with pool._lock:
            assert pool._free_snaps(GB, "for the test") == GB
        assert pool._coming_free(measure) == 3 * GB
        assert runs == [GB, 0]
        assert pool._coming_free(measure) == 3 * GB
    assert runs == [GB, 0, 0]


def test_a_landing_counts_its_bytes_until_the_next_clear(monkeypatch):
    """The drop of a 1 GB snapshot taken for a load lands its bytes: they
    count as landed in MLX's cache until the next clear."""
    import mlx.core as mx

    _, pool, _ = make_pool(10, {})
    seg = _busy_segment_with_snapshots(pool, GB)
    monkeypatch.setattr(cm, "_dirty", False)
    monkeypatch.setattr(cm, "_landed_bytes", 0)
    # FakeSegment allocates no Metal buffers; stand in for MLX's cache holding the dropped GB.
    monkeypatch.setattr(mx, "get_cache_memory", lambda: GB)
    with pool._deadline_scope():
        with pool._lock:
            assert pool._free_snaps(GB, "for the test") == GB
        _dropped(pool, seg)
    assert cm._dirty and cm._landed_bytes == GB
    cm.clear_if_dirty()
    assert not cm._dirty and cm._landed_bytes == 0


@pytest.mark.parametrize("second", ["passes", "defers"])
def test_a_gate_logs_the_deferral_of_its_last_read_alone(second, monkeypatch, caplog):
    """A take lands while the load gate's first read defers, so the gate
    reads once more. The line of the first read is not logged: a second
    read that passes logs none, and one that defers logs its own, once."""
    import gmlx.serve.capacity as cap

    _, pool, _ = make_pool(10, {})
    monkeypatch.setattr(_mem_policy, "_defer_warned_at", 0.0)
    reads: list = []

    def gate(w, m, *, quiet, **k):
        reads.append(quiet)
        if len(reads) == 1:
            cm.note_landed()               # a take lands while it runs
            cap._defer(f"model load deferred: read {len(reads)}", quiet=quiet, short=1)
        if second == "defers":
            cap._defer(f"model load deferred: read {len(reads)}", quiet=quiet, short=1)
    monkeypatch.setattr(_mem_policy, "preload_gate", gate)
    with caplog.at_level("WARNING", logger="gmlx.serve.capacity"):
        if second == "defers":
            with pytest.raises(cap.LoadDeferred):
                pool._gate(GB, "/x.gguf")
        else:
            pool._gate(GB, "/x.gguf")
    lines = [r.getMessage() for r in caplog.records if "load deferred" in r.getMessage()]
    assert len(reads) == 2
    assert lines == ([] if second == "passes" else ["[capacity] model load deferred: read 2"])


@pytest.mark.parametrize("cluster", [True, False], ids=["cluster", "no cluster"])
def test_a_streamed_load_that_defers_takes_no_snapshot_and_evicts_as_without_a_cluster(
        cluster):
    """A busy 7 GB model and an idle 1 GB model in a 10 GB budget, with a
    busy 1 GB segment holding 1 GB of landed snapshots beside them in a
    cluster. A 4 GB streamed load cannot fit even once the snapshots and
    the idle model go. It evicts the idle model and defers, as it does with
    no cluster, and takes no snapshot."""
    from gmlx.serve.capacity import LoadDeferred

    _, pool, teardowns = make_pool(10, {"/idle.gguf": 1, "/m.gguf": 7,
                                        "/x.gguf": 4})
    acquire(pool, "/idle.gguf")
    pool.acquire("/m.gguf", None, "auto")
    seg = _busy_segment_with_snapshots(pool, GB) if cluster else None
    with pytest.raises(LoadDeferred, match="pinned or busy"):
        pool.acquire("/x.gguf", None, "auto",
                     build_spec=SimpleNamespace(stream="experts"))
    assert teardowns == ["/idle.gguf"] and pool.resident_entry("/idle.gguf") is None
    assert pool.resident_entry("/m.gguf") is not None
    if seg is not None:
        assert seg.snapshot_bytes == GB and pool.snapshot_pending() == 0


class _StandInHost:
    """A segment's host that drops what the pool takes at once."""

    def __init__(self, pool):
        self.pool = pool
        self.dropped: list = []

    def drop_snapshots(self, victims):
        self.dropped += victims
        self.pool.snapshots_dropped(self, [h for h, _n in victims])


def _busy_stand_in(pool, path, nbytes, host, *snaps):
    """A busy segment entry on ``host`` of ``nbytes``, with landed peer
    snapshots of ``snaps`` bytes."""
    from gmlx.serve.residency_types import SEGMENT_KIND, _Entry

    seg = _Entry(cache_key=(path, None, SEGMENT_KIND, 2, 4), model_path=path,
                 footprint=int(nbytes), busy=1, kind=SEGMENT_KIND,
                 segment=host)
    with pool._lock:
        pool._entries[seg.cache_key] = seg
        pool._touch(seg)
        pool._publish()
    for h, n in enumerate(snaps, 1):
        pool.book_snapshot(seg, h, n)
        pool.snapshots_changed(seg, {h: n})
    return seg


def test_a_lora_turn_refused_at_once_takes_no_snapshot(monkeypatch):
    """A 10 GB budget: the turn's owner, a busy 4 GB video entry; a busy
    4 GB image entry on the other worker; a busy 0.5 GB segment with 1 GB
    of landed snapshots. A 3 GB turn is 2.5 GB short, which the snapshots
    and no idle entry or busy segment can cover: it is refused at once,
    and the snapshots stay. One the snapshots cover alone takes them."""
    pool = _lora.make_pool(monkeypatch, 10)
    v = _lora.video(pool, "v", 4, busy=True)
    _lora.image(pool, "x", 4, busy=True)
    host = _StandInHost(pool)
    seg = _busy_stand_in(pool, "/s.gguf", _lora.GB // 2, host, _lora.GB)
    with pytest.raises(_lora.LoraRefused) as e:
        _lora.turn(pool, v, 3 * _lora.GB)
    assert e.value.status == 503
    assert seg.snapshot_bytes == _lora.GB and host.dropped == []
    assert not seg.draining
    _lora.turn(pool, v, _lora.GB)
    assert seg.snapshot_bytes == 0 and host.dropped == [(1, _lora.GB)]


def test_a_lora_turn_short_of_the_measure_drains_past_the_landed_snapshots(
        monkeypatch):
    """A turn the budget fits and the measured room is 3 GB short of. The
    landed 1 GB snapshot makes part of it, so two busy 1 GB segments drain
    for the rest, and the turn waits for them; nothing releases by its
    deadline, so it is refused, with the snapshot still there."""
    pool = _lora.make_pool(monkeypatch, 64)
    v = _lora.video(pool, "v", 4, busy=True)
    host = _StandInHost(pool)
    a = _busy_stand_in(pool, "/a.gguf", _lora.GB, host, _lora.GB)
    b = _busy_stand_in(pool, "/b.gguf", _lora.GB, host)
    pool.head = 0
    with pytest.raises(_lora.LoraRefused) as e:
        _lora.turn(pool, v, 3 * _lora.GB)
    assert e.value.status == 503 and a.draining and b.draining
    assert a.snapshot_bytes == _lora.GB and host.dropped == []


@pytest.mark.parametrize("late", [False, True], ids=["in time", "past the deadline"])
def test_a_keep_step_past_its_deadline_takes_and_marks_nothing(late):
    """A plain MoE build's keep check is short by more than the landed
    snapshot, which a busy segment covers. In time it takes the snapshot,
    marks the segment and waits; past the load's deadline it goes on in
    the check's mode, so it takes nothing and marks nothing, as it never
    comes back for the room."""
    from gmlx.serve.residency_types import _DrainWait

    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    seg = _busy_segment_with_snapshots(pool, GB, weight_gb=2)
    keep = SimpleNamespace(unwired_bytes=GB, fits=False, table_bytes=0,
                           reason="unwired", settle_bytes=3 * GB)
    with pool._deadline_scope(time.monotonic() - 1 if late else None):
        if late:
            pool._keep_room(keep, "/m.gguf")
        else:
            with pytest.raises(_DrainWait):
                pool._keep_room(keep, "/m.gguf")
    if late:
        assert seg.snapshot_bytes == GB and not seg.draining
        assert pool.snapshot_pending() == 0
    else:
        assert seg.snapshot_bytes == 0 and seg.draining
        _dropped(pool, seg)


def test_bodies_that_reach_into_the_snapshots_room_take_them_all_or_none(
        monkeypatch):
    """Body intake counts the landed snapshots as free. A body that fits
    beside them takes none; bodies that reach into their room take the
    oldest for what they reach into. When they cannot cover it, the
    body is a 503 and takes none."""
    from gmlx.serve.patches import body_intake as bi

    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", pool,
                        raising=False)
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    acquire(pool, "/m.gguf")
    seg = _busy_segment_with_snapshots(pool, GB, GB)
    free = bi._pool_free()
    assert free == 6 * GB

    def over():
        return AssertionError("refused as too large")
    a, b = bi.BodyHold(), bi.BodyHold()
    try:
        a.admit(3 * GB, free, over)
        assert seg.snapshot_bytes == 2 * GB
        b.admit(2 * GB, free, over)
        assert seg.snapshot_bytes == GB and pool.snapshot_pending() == GB
    finally:
        a.release()
        b.release()
    _dropped(pool, seg)
    # A snapshot whose clone runs takes the room the landed one was to
    # cover: the figure read before it is stale, and the body takes none.
    free = bi._pool_free()
    pool.book_snapshot(seg, 3, 2 * GB)
    c = bi.BodyHold()
    with pytest.raises(bi.BodyRefused) as e:
        c.admit(free, free, over)
    assert e.value.status == 503 and seg.snapshot_bytes == 3 * GB
    assert bi.held_bytes() == 0 and pool.snapshot_pending() == 0


# H12: book_snapshot bounds live headroom, _tearing, _incoming, and _budget == 0.

def test_book_snapshot_enforces_headroom_tearing_incoming_and_unbudgeted():
    _, pool, _ = make_pool(20, {})
    seg = _segment(pool, "/s.gguf", 2)

    head = [5 * GB]
    pool._headroom_fn = lambda: head[0]
    assert pool.book_snapshot(seg, 1, 2 * GB) == []
    pool.snapshots_changed(seg, {1: 2 * GB})
    head[0] = 1 * GB
    taken = pool.book_snapshot(seg, 2, 2 * GB)
    assert taken == [(seg.segment, 1, 2 * GB)]
    pool.snapshots_dropped(seg.segment, [1])
    pool.snapshots_changed(seg, {2: 2 * GB})
    head[0] = 0
    with pytest.raises(SegmentNoRoom, match="live headroom"):
        pool.book_snapshot(seg, 3, 3 * GB)

    head[0] = 50 * GB
    pool._budget = 10 * GB
    pool._tearing = 4 * GB
    pool._incoming = 3 * GB
    with pytest.raises(SegmentNoRoom):
        pool.book_snapshot(seg, 4, 2 * GB)
    pool._tearing = 0
    pool._incoming = 0

    pool._budget = 0
    head[0] = 1 * GB
    with pytest.raises(SegmentNoRoom, match="live headroom"):
        pool.book_snapshot(seg, 5, 4 * GB)
    taken = pool.book_snapshot(seg, 6, 2 * GB)
    assert taken == [(seg.segment, 2, 2 * GB)]


# L6: BodyHold.admit releases _HELD_LOCK before _busy() calls readiness().

def test_body_intake_releases_held_lock_before_busy(monkeypatch):
    from gmlx.serve.patches import body_intake as bi

    _, pool, _ = make_pool(10, {"/m.gguf": 3})
    monkeypatch.setattr(importlib.import_module(_SERVER), "_kq_residency_pool", pool,
                        raising=False)
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    acquire(pool, "/m.gguf")
    seg = _busy_segment_with_snapshots(pool, GB, GB)
    monkeypatch.setattr(bi, "_held", 0)
    lock_held_in_busy = []
    real_busy = bi._busy

    def spy_busy(need, free, others):
        lock_held_in_busy.append(bi._HELD_LOCK.locked())
        return real_busy(need, free, others)

    monkeypatch.setattr(bi, "_busy", spy_busy)
    # Book a snapshot so _snapshot_room returns False on admit().
    free = bi._pool_free()
    pool.book_snapshot(seg, 3, 2 * GB)
    hold = bi.BodyHold()
    with pytest.raises(bi.BodyRefused) as exc:
        hold.admit(free, free, lambda: bi.BodyRefused(413, "too big"))
    assert exc.value.status == 503
    assert lock_held_in_busy == [False]


# L13: anchor_exact_store and GmlxAPCManager.store_exact_cache register
# watch_prefix_cache before insertion and do not retain already-evicted clones.

def test_anchor_and_exact_store_register_watch_before_insert_and_drop_evicted(monkeypatch):
    from gmlx.cache.apc_manager import GmlxAPCManager
    from gmlx.cache.snapshot import anchor_exact_store
    from gmlx.cluster import cache as ccache

    seg = FakeSegment()
    man = GmlxAPCManager(num_blocks=8, block_size=16)
    remote = RemoteSegmentCache(seg)
    seg.forward(remote, 32)
    live = [_kv(32), remote]

    events: list[str] = []
    real_watch = ccache.watch_prefix_cache
    real_clone = RemoteSegmentCache.prefix_cache_clone

    def spy_watch(mgr, prompt_cache):
        events.append("watch")
        real_watch(mgr, prompt_cache)

    def evicting_clone(self, *a, **kw):
        cloned = real_clone(self, *a, **kw)
        events.append("clone")
        # Simulate eviction arriving right after prefix_cache_clone, before insert.
        ccache.mark_evicted(seg, [cloned.handle])
        return cloned

    monkeypatch.setattr(ccache, "watch_prefix_cache", spy_watch)
    monkeypatch.setattr(RemoteSegmentCache, "prefix_cache_clone", evicting_clone)

    assert anchor_exact_store(man, list(range(32)), live) is False
    assert not getattr(man, "_kq_anchor_cache", {})
    assert "watch" in events

    events.clear()
    man.store_exact_cache(list(range(32)), live)
    assert events[0] == "watch"
    assert not man._exact_cache


def test_non_snapshot_cache_clone_releases_ring_ownership():
    """CACHE_CLONE with snapshot=False aliases MLX ring buffers via deepcopy,
    so it must release exclusive ring ownership on top-level, CacheList,
    RowBatchCache and tuple-composite rotating caches before cloning."""
    import mlx.core as mx

    from gmlx.cache import kv_cache as kc
    from gmlx.cache.kv_append import ring_owned, seal_ring_own
    from gmlx.cache.row_batch import RowBatchCache
    from gmlx.cluster.host import SegmentHost, _Held

    top = _feed(kc.RotatingKVCache(32), 20, 1)
    nested = _feed(kc.RotatingKVCache(32), 20, 1)
    row_c = _feed(kc.RotatingKVCache(32), 20, 1)
    tup_c = _feed(kc.RotatingKVCache(32), 20, 1)
    dep = mx.zeros((1,), dtype=mx.float32)
    for c in (top, nested, row_c, tup_c):
        seal_ring_own(c, dep)
        assert ring_owned(c, c.keys, c.values)

    host = SegmentHost.__new__(SegmentHost)
    host.held = {
        1: _Held(
            [
                top,
                kc.CacheList(kc.KVCache(), nested),
                RowBatchCache([row_c]),
                (kc.KVCache(), tup_c),
            ],
            live=True,
            rows=1,
        )
    }
    cloned = host._clone(host.held[1], False, new=None)
    assert cloned.live is True
    assert cloned.snapshot is False
    for c in (top, nested, row_c, tup_c):
        assert not ring_owned(c, c.keys, c.values)


def test_non_snapshot_cache_clone_unpools_arrays_releases_kv_own_and_buffered_trim():
    """CACHE_CLONE(snapshot=False) must unpool pooled ArraysCache buffers so
    later slot_write cannot alias the clone, release linear KVCache _kv_own,
    and BufferedRotatingKVCache.trim must preserve ring ownership."""
    import mlx.core as mx

    from gmlx.cache import kv_cache as kc
    from gmlx.cache.kv_append import mark_fresh, mark_ring_own, ring_owned, seal_ring_own
    from gmlx.cluster.host import SegmentHost, _Held

    arr = kc.ArraysCache(2, left_padding=[0, 0])
    arr._init_pool(4)
    arr[0] = mx.ones((2, 3, 4), dtype=mx.float16)
    arr[1] = mx.full((2, 4, 4), 2.0, dtype=mx.float16)
    mx.eval(*arr.pool_eval_arrays())
    assert arr._slots is not None

    lin = kc.KVCache()
    lin.update_and_fetch(mx.zeros((1, 2, 4, 8), dtype=mx.float16),
                         mx.zeros((1, 2, 4, 8), dtype=mx.float16))
    mark_fresh(lin, lin.offset)
    assert hasattr(lin, "_kv_own")

    host = SegmentHost.__new__(SegmentHost)
    host.held = {1: _Held([arr, lin], batch=True, live=True, rows=2)}
    cloned = host._clone(host.held[1], False, new=None)
    assert arr._slots is None
    assert cloned.caches[0]._slots is None
    assert not hasattr(lin, "_kv_own")
    assert not hasattr(cloned.caches[1], "_kv_own")
    arr[0] = mx.zeros((2, 3, 4), dtype=mx.float16)
    assert mx.all(cloned.caches[0][0] == 1.0).item()

    brc = kc.BufferedRotatingKVCache(32, keep=0)
    brc.update_and_fetch(mx.zeros((1, 1, 8, 4), dtype=mx.float16),
                         mx.zeros((1, 1, 8, 4), dtype=mx.float16))
    mark_ring_own(brc)
    seal_ring_own(brc, mx.zeros((1,), dtype=mx.float32))
    assert ring_owned(brc, brc.keys, brc.values)
    brc.trim(2)
    # trim() preserves ring ownership so MTP rejected-draft rollback stays on its fast path.
    assert ring_owned(brc, brc.keys, brc.values)


def test_disk_apc_skips_remote_standins_and_retirement_catches_miss(follower, caplog):
    """When disk APC is enabled on a split model, store_exact_cache must not
    schedule disk saves or log warnings on remote stand-ins, and
    _exact_retirement must absorb a TOCTOU ClusterCacheMiss cleanly."""
    import logging

    from gmlx.cache import snapshot as snap_mod

    f = follower
    seg, entry = _ref(f)
    disk_calls: list = []

    class _FakeDisk:
        def flush(self):
            pass

        def save_exact_cache(self, *a, **kw):
            disk_calls.append((a, kw))
            raise RuntimeError("disk cannot serialize remote stand-ins")

    man = apc.APCManager(num_blocks=8, block_size=16)
    man.disk = _FakeDisk()
    live = _live(seg, entry)
    with caplog.at_level(logging.WARNING):
        assert man.store_exact_cache(list(range(32)), live) is True
    assert disk_calls == []
    assert "disk save scheduling failed" not in caplog.text

    # When memory cannot retain, disk spill must also skip remote caches.
    man.memory_max_bytes = 0
    assert man.store_exact_cache(list(range(32, 64)), live) is False
    assert disk_calls == []

    # _exact_retirement absorbs a TOCTOU ClusterCacheMiss from store_exact_cache.
    class _MissManager:
        _exact_cache_max = 4
        disk = None
        exact_cache_min_tokens = 1

        def store_exact_cache(self, *a, **kw):
            raise ClusterCacheMiss("evicted in flight")

    assert snap_mod._exact_retirement(
        _MissManager(), list(range(32)), live, row=0, extra_hash=0, max_len=None
    ) == 0
