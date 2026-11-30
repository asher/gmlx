"""The prefix-cache snapshots a follower holds for its peer are its own
bytes: its pool counts each in the segment's entry from before its clone,
refuses one it has no room for, which declines the coordinator's store,
and frees the oldest for a newer one or for its memory governor. The
replies on the link that made one name it once it is dropped, and the
coordinator's stand-in then meets it as a prefix miss with no op. Frees
queued on an idle link go out on a timer. CPU only: the link is
loopback, the GGUF is minted for the test, and the coordinator's end of
the segment is a stand-in over the link."""
from __future__ import annotations

import gc
import importlib
import threading

import pytest

from gmlx._vendor.mlx_vlm import apc
from gmlx.cluster import link as link_mod
from gmlx.cluster import memory as cm
from gmlx.cluster.cache import RemoteSegmentCache, SegmentRef, mark_evicted
from gmlx.cluster.errors import ClusterCacheMiss, ClusterProtocolError, ClusterRemoteError, \
    Status
from gmlx.cluster.host import Hosting, PeerSnapshots, SegmentHost, _nbytes
from gmlx.cluster.link import Link
from gmlx.cluster.protocol import Op
from gmlx.cluster.transport import Conn
from gmlx.serve.residency import SegmentNoRoom
from test_remote_cache_surface import FakeSegment, _kv
from test_residency import GB, acquire, make_pool
from test_residency_segment import _fill as _fill_direct
from test_residency_segment import _op, _segment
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
    """What a clone of ``handle`` is counted at before it is made."""
    host = entry.segment
    return host.call(lambda: _nbytes(host.held[handle].caches))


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
    assert man.stats.rejects_by_reason["unclonable"] == 1 and not man._exact_cache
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
    pool.snapshots_dropped(2 * GB)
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
    real = Link.flush_if_idle

    def flush_if_idle(self):
        sent = real(self)
        if not sent:
            busy.set()
        return sent
    monkeypatch.setattr(Link, "flush_if_idle", flush_if_idle)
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
