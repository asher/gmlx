"""A split model over a real link: the coordinator loads its own segment of
a tiny GGUF, the follower loads the rest as a segment of its pool, and the
split's forward gives the whole model's logits bit for bit, at one row and
at two. A follower that answers for a cache it does not hold breaks the
split; a prefix snapshot it drops leaves the coordinator's prefix cache as
the drop is named. CPU only: the link is loopback and the GGUF is minted
for the test."""
from __future__ import annotations

import gc
import inspect
import logging
import threading
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx.cache import kv_cache
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.cluster import contract, coordinator, hop
from gmlx.memory import reclaim as memory
from gmlx.cluster import protocol as P
from gmlx.cluster.cache import RemoteSegmentCache
from gmlx.cluster.errors import ClusterCacheMiss, ClusterLinkError, ClusterProtocolError, \
    ClusterRemoteError, Status
from gmlx.cluster.link import Timeouts
from gmlx.cluster.placement import KIND_LOCAL, KIND_SPLIT, Placement, Plan
from gmlx.cluster.protocol import Op
from gmlx.cluster.segment import Segment
from gmlx.load.loader import load_model
import test_segment_entry as _entry_tests
from test_residency import GB, acquire, resident
from test_segment_entry import _fill, _segments

pytestmark = pytest.mark.host_gb(64)

gguf = _entry_tests.gguf
follower = _entry_tests.follower

PROMPT = [[5, 9, 30, 41, 7, 60, 12], [3, 8, 22, 17, 50, 2, 33]]
DECODE = [[[11], [19]], [[40], [6]]]
LEFT_PAD = [2, 0]


def _plan(kv0=1000, kv1=1000) -> Plan:
    return Plan(KIND_SPLIT, (Placement("alpha", 0, 2, 1, kv0, 1, 1),
                             Placement("beta", 2, 4, 1, kv1, 1, 1)),
                ctx=64, width=1, fits=True)


def _split(f, plan=None):
    """The coordinator's model of layers 0-2, run with layers 2-4 on the
    follower: ``(model, split, hop)``."""
    model, config, _ = load_model(f.path, segment=Segment(0, 2, 4))
    adapter = contract.adapter_for(config["model_type"])
    h = hop.load(f.link, identity=f.ident, file="tiny.gguf", start=2, end=4, kv_bytes=1 << 20)
    return model, coordinator.install(model, adapter, plan or _plan(), [h]), h


def _drive(model, caches, rows):
    out = [model(mx.array(PROMPT)[rows], cache=caches)]
    mx.eval(out)
    for step in DECODE:
        out.append(model(mx.array(step)[rows], cache=caches))
        mx.eval(out[-1])
    return out


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
def test_a_split_over_a_link_runs_as_the_whole_model(follower, batch):
    f = follower
    whole, _, _ = load_model(f.path)
    model, split, h = _split(f)
    want_c = kv_cache.make_prompt_cache(whole)
    got_c = model.make_cache()
    assert [type(c).__name__ for c in got_c] == ["KVCache", "KVCache", "RemoteSegmentCache"]
    assert got_c[2].segment is h and got_c[2].handle is None      # made on its first op
    rows = slice(None) if batch else slice(0, 1)
    if batch:
        want_c = [kv_cache.BatchKVCache(LEFT_PAD) for _ in want_c]
        got_c = [kv_cache.BatchKVCache(LEFT_PAD), kv_cache.BatchKVCache(LEFT_PAD),
                 got_c[2].to_batch(LEFT_PAD)]

    want = _drive(whole, want_c, rows)
    got = _drive(model, got_c, rows)
    for step, (u, v) in enumerate(zip(want, got)):
        assert u.dtype == v.dtype and mx.array_equal(u, v), f"step {step} logits"
    remote = got_c[2]
    assert remote.size() == len(PROMPT[0]) + len(DECODE)
    (entry,) = _segments(f.pool)
    host = entry.segment
    assert entry.busy == 1 and host.live == 1          # the request's cache runs there
    handle = remote.handle
    assert host.call(lambda: host.held[handle].rows) == (2 if batch else 1)
    assert h.cache_bytes == host.cache_bytes > 0 == remote.nbytes
    assert split.remote_bytes() == h.cache_bytes and remote.remote_bytes > 0
    assert memory.bound_split() is None and not split.broken and not split.draining

    del got_c, remote
    gc.collect()
    f.link.flush_frees()
    f.link.ping()
    assert entry.busy == 0 and host.live == 0


def test_the_trunk_keeps_its_name_and_signature(follower):
    f = follower
    model, split, h = _split(f)
    trunk = model.model
    base = type(trunk)._gmlx_split_base
    assert type(trunk).__name__ == base.__name__ and type(trunk).__module__ == base.__module__
    assert (list(inspect.signature(trunk).parameters)
            == list(inspect.signature(base.__call__).parameters)[1:])

    owner = type(model)._gmlx_split_base
    split.uninstall()
    assert type(trunk) is base and type(model) is owner
    assert "_gmlx_split" not in trunk.__dict__ and "_gmlx_split" not in model.__dict__


def test_a_split_is_bound_to_its_thread_only_while_its_forward_runs(follower, monkeypatch):
    """The followers' headroom feeds this thread's reads while the split's
    forward runs, and the binding is given back when the forward ends, or
    raises."""
    f = follower
    model, split, h = _split(f)
    seen = []
    run = hop.Hop.run

    def spy(self, *a, **kw):
        seen.append(memory.bound_split())
        return run(self, *a, **kw)
    monkeypatch.setattr(hop.Hop, "run", spy)
    mx.eval(model(mx.array(PROMPT[:1]), cache=model.make_cache()))
    assert seen == [split] and memory.bound_split() is None

    def fails(self, *a, **kw):
        seen.append(memory.bound_split())
        raise RuntimeError("the hop failed")
    monkeypatch.setattr(hop.Hop, "run", fails)
    with pytest.raises(RuntimeError, match="the hop failed"):
        model(mx.array(PROMPT[:1]), cache=model.make_cache())
    assert seen == [split, split] and memory.bound_split() is None


def test_install_takes_only_a_split_whose_hops_match_its_plan(follower):
    f = follower
    model, config, _ = load_model(f.path, segment=Segment(0, 2, 4))
    adapter = contract.adapter_for(config["model_type"])
    h = hop.load(f.link, identity=f.ident, file="tiny.gguf", start=2, end=4, kv_bytes=1 << 20)
    local = Plan(KIND_LOCAL, (Placement("alpha", 0, 4, 1, 1, 1, 1),), ctx=64, width=1,
                 fits=True)
    with pytest.raises(ValueError, match="split plan"):
        coordinator.install(model, adapter, local, [h])
    with pytest.raises(ValueError, match="1 remote segments, got 0 hops"):
        coordinator.install(model, adapter, _plan(), [])
    other = Plan(KIND_SPLIT, (Placement("alpha", 0, 1, 1, 1, 1, 1),
                              Placement("beta", 1, 4, 1, 1, 1, 1)), ctx=64, width=1, fits=True)
    with pytest.raises(ValueError, match="a hop of layers 2-4 where the plan has 1-4"):
        coordinator.install(model, adapter, other, [h])
    coordinator.install(model, adapter, _plan(), [h])
    with pytest.raises(ValueError, match="already split"):
        coordinator.install(model, adapter, _plan(), [h])


def test_a_forward_or_a_request_cache_op_the_follower_cannot_place_breaks_the_split(follower):
    f = follower
    model, split, h = _split(f)
    ghost = P.make_handle(f.link.epoch, 999)
    snap = RemoteSegmentCache(h, handle=ghost)
    # A prefix copy of a handle the follower dropped is a miss; the split stands.
    with pytest.raises(ClusterCacheMiss):
        snap.prefix_cache_clone()
    assert h.broken is None
    # A request's cache it does not hold: the two Macs disagree.
    row = RemoteSegmentCache(h, handle=ghost)
    with pytest.raises(ClusterRemoteError) as e:
        row.filter([0])
    assert e.value.status == Status.E_NOT_FOUND and "E_NOT_FOUND" in h.broken
    assert split.broken == h.broken and split.broken.count("beta") == 1

    model2, split2, h2 = _split(SimpleNamespace(**{**vars(f), "link": f.a.link_to(f.b)}))
    caches = model2.make_cache()
    caches[2]._bind(P.make_handle(h2.link.epoch, 998))
    with pytest.raises(ClusterRemoteError) as e:
        model2(mx.array(PROMPT[:1]), cache=caches)
    assert e.value.status == Status.E_NOT_FOUND and split2.broken and not h2.link.closed
    for c in (snap, row, caches[2]):
        c.evicted = True                         # nothing to free for these
    h2.link.bye()


@pytest.mark.parametrize("why", ["dead", "timeout", "evicted"])
def test_a_broken_split_names_its_mac_once(follower, why):
    """A follower that closes its end, one that answers no FORWARD before
    its cap, and one that evicted the segment and so hung its link up:
    each reason leads with the Mac's name and names it once."""
    f = follower
    link = f.a.link_to(f.b, timeouts=Timeouts(forward_timeout_s=1.0))
    model, split, h = _split(SimpleNamespace(**{**vars(f), "link": link}))
    caches = model.make_cache()
    (seg,) = _segments(f.pool)
    release = threading.Event()
    blocker = None
    if why == "dead":
        with f.b.listener._conns_lock:
            conns = list(f.b.listener._conns)
        for conn in conns:
            conn.close()
    elif why == "timeout":
        caches[2].ensure()
        blocker = threading.Thread(target=lambda: seg.segment.call(release.wait))
        blocker.start()                 # the FORWARD queues behind it
    else:
        f.pool._budget = 4 * GB
        acquire(f.pool, "/own.gguf")
        assert seg.gone.is_set() and resident(f.pool) == {"/own.gguf"}
    try:
        with pytest.raises((ClusterLinkError, ClusterRemoteError)):
            model(mx.array(PROMPT[:1]), cache=caches)
    finally:
        release.set()
        if blocker is not None:
            blocker.join(30)
    reason = split.broken
    assert reason.startswith("beta: ") and reason.count("beta") == 1, reason
    # A closed end reads as the peer's close or as a reset, by timing:
    # "the peer closed the connection" or "Connection reset by peer".
    want = {"dead": "connection", "timeout": "FORWARD", "evicted": "connection"}[why]
    assert want in (reason if why == "timeout" else reason.lower()), reason
    caches[2].evicted = True                    # nothing to free on a closed link
    link.close()


class _Reply:
    """A link that answers a FORWARD with ``tensors``."""

    def __init__(self, tensors, meta=None):
        self.tensors = tensors
        self.meta = meta or {}
        self.peer, self.draining, self.on_evicted = "beta", False, None
        self.closed_with = None

    def request(self, op, **kw):
        return P.Frame(op=op | P.REPLY, tensors=self.tensors, meta=self.meta)

    def close(self, reason=None):
        self.closed_with = reason


@pytest.mark.parametrize("what", ["shape", "dtype", "carry"])
def test_a_forward_reply_that_is_not_the_segments_output_closes_the_link(what):
    h = mx.zeros((1, 3, 8), mx.float16)
    good = P.Tensor.from_mx(h, P.ROLE_HIDDEN)
    bad = {"shape": [P.Tensor.from_mx(mx.zeros((1, 2, 8), mx.float16), P.ROLE_HIDDEN)],
           "dtype": [P.Tensor.from_mx(mx.zeros((1, 3, 8), mx.int32), P.ROLE_HIDDEN)],
           "carry": [good, P.Tensor.from_mx(h, P.ROLE_CARRY)]}[what]
    link = _Reply(bad)
    seg = hop.Hop(link, 1, 2, 4)
    with pytest.raises(ClusterProtocolError):
        seg.run(h, {}, None)
    assert link.closed_with and seg.broken == f"beta: {link.closed_with}"
    ok = hop.Hop(_Reply([good]), 1, 2, 4)
    out, carry = ok.run(h, {}, None)
    assert out.shape == h.shape and carry == {} and ok.broken is None


@pytest.mark.parametrize("head, kept", [(-3 * GB, -3 * GB), (10 ** 400, None),
                                        (-(10 ** 400), None), (1.5e9, None), (True, None)],
                         ids=["below-zero", "huge", "huge-below-zero", "float", "bool"])
def test_a_followers_headroom_is_a_byte_count_or_unknown(head, kept):
    """A follower short of memory reports headroom below zero, which the
    admission reads; one past any Mac's bytes reads as not reported, so
    the admission never fails on it."""
    h = mx.zeros((1, 3, 8), mx.float16)
    seg = hop.Hop(_Reply([P.Tensor.from_mx(h, P.ROLE_HIDDEN)], {"headroom_bytes": head}),
                  1, 2, 4)
    seg.run(h, {}, None)
    assert seg.headroom_bytes == kept
    split = SimpleNamespace(closed=False,
                            peer_shares=lambda: [(seg.peer, 0.5, seg.headroom_bytes)])
    model = SimpleNamespace(_gmlx_split=split)
    _head, follower = memory.split_admission(model, 10.0, 2.0, 30.0)
    assert follower == (None if kept is None else (7.0, kept, "beta", 5.0))


def test_a_forward_reply_carries_token_ids_and_a_mask_of_its_roles():
    """A wide-residual family's carry holds integers and bools; a byte
    tensor is no carry."""
    h = mx.zeros((1, 3, 4, 8), mx.float16)
    good = P.Tensor.from_mx(h, P.ROLE_HIDDEN)
    ids, live = mx.array([[1, 2, 3]], mx.int32), mx.array([[True, False, True]])
    seg = hop.Hop(_Reply([good, P.Tensor.from_mx(ids, P.ROLE_CARRY),
                          P.Tensor.from_mx(live, P.ROLE_CARRY + 1)]), 1, 2, 4)
    out, carry = seg.run(h, {"ids": ids, "live": live}, None, carry_roles=("ids", "live"))
    assert out.shape == h.shape and carry["ids"].dtype == mx.int32
    assert mx.array_equal(carry["ids"], ids) and mx.array_equal(carry["live"], live)
    link = _Reply([good, P.Tensor.from_mx(ids.astype(mx.uint8), P.ROLE_CARRY)])
    with pytest.raises(ClusterProtocolError):
        hop.Hop(link, 1, 2, 4).run(h, {}, None, carry_roles=("ids",))
    assert link.closed_with


def test_a_snapshot_the_follower_drops_leaves_the_prefix_cache_as_the_drop_is_named(
        follower):
    f = follower
    _model, _split_, h = _split(f)
    (entry,) = _segments(f.pool)
    remote = RemoteSegmentCache(h)
    _fill(entry, remote.ensure(), tokens=32)
    remote._note({"size": 32})
    k = mx.random.normal((1, 2, 32, 8), key=mx.random.key(0))
    local = [kv_cache.KVCache(), kv_cache.KVCache()]
    for c in local:
        c.update_and_fetch(k, k + 1)
    mx.eval([c.state for c in local])
    man = GmlxAPCManager(num_blocks=8, block_size=16)
    tokens = list(range(32))
    assert man.store_exact_cache(tokens, [*local, remote])
    (stored,) = [e.prompt_cache[2] for e in man._exact_cache.values()]
    assert stored.segment is h and stored.handle != remote.handle

    assert f.pool.evict_snapshots(1) > 0             # the governor takes it
    entry.segment.call(lambda: None)                 # its thread dropped it
    assert len(man._exact_cache) == 1                # no reply has named it yet
    f.link.ping()
    assert len(man._exact_cache) == 0 and stored.evicted
    assert man.lookup_exact_cache(tokens + [40]) == (None, 0)


# The follower's side of a FORWARD.

def _hidden(shape, dtype=mx.float16, role=P.ROLE_HIDDEN):
    return P.Tensor.from_mx(mx.zeros(shape, dtype), role)


@pytest.mark.parametrize("case", ["two hidden", "rank", "width", "rows", "int", "carry"])
def test_a_forward_the_segment_cannot_take_is_a_protocol_error(follower, case):
    f = follower
    mid = _entry_tests._load(f).model
    handle = f.link.request(Op.CACHE_MAKE, model=mid, meta={}).meta["handle"]
    tensors = {"two hidden": [_hidden((1, 3, 64)), _hidden((1, 3, 64))],
               "rank": [_hidden((3, 64))],
               "width": [_hidden((1, 3, 32))],
               "rows": [_hidden((2, 3, 64))],
               "int": [_hidden((1, 3, 64), mx.int32)],
               "carry": [_hidden((1, 3, 64)), _hidden((1, 3, 64), role=P.ROLE_CARRY)]}[case]
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.FORWARD, model=mid, handle=handle, tensors=tensors)
    assert e.value.status == Status.E_PROTO and f.link.closed


def test_a_forward_names_a_cache_of_its_own_link_and_segment(follower):
    f = follower
    mid = _entry_tests._load(f).model
    handle = f.link.request(Op.CACHE_MAKE, model=mid, meta={}).meta["handle"]
    for bad, model, status in ((P.make_handle(f.link.epoch + 1, handle & 0xFFFF), mid,
                                Status.E_STALE),
                               (P.make_handle(f.link.epoch, (handle & 0xFFFF) + 99), mid,
                                Status.E_NOT_FOUND),
                               (handle, mid + 1, Status.E_NOT_FOUND)):
        with pytest.raises(ClusterRemoteError) as e:
            f.link.request(Op.FORWARD, model=model, handle=bad,
                           tensors=[_hidden((1, 3, 64))])
        assert e.value.status == status and not f.link.closed
    # No cache: the layers run with none, and the reply says how the
    # follower stands.
    reply = f.link.request(Op.FORWARD, model=mid, tensors=[_hidden((1, 3, 64))], aux=1)
    (out,) = reply.tensors
    assert out.role == P.ROLE_HIDDEN and tuple(out.shape) == (1, 1, 64)
    assert "headroom_bytes" in reply.meta and reply.stats.rows == 1 == reply.stats.tokens
    assert reply.stats.t_send_ns >= reply.stats.t_recv_ns


def test_a_forward_that_runs_long_sends_continue_frames(follower, monkeypatch):
    from gmlx.cluster import host as host_mod

    f = follower
    mid = _entry_tests._load(f).model
    (entry,) = _segments(f.pool)
    seen = threading.Event()
    real = host_mod.SegmentHost.forward

    def held(self, *a, **kw):
        assert seen.wait(60)
        return real(self, *a, **kw)
    monkeypatch.setattr(host_mod.SegmentHost, "forward", held)
    monkeypatch.setattr(host_mod, "CONTINUE_EVERY_S", 0.05)
    states: list = []

    def on_continue(state, nbytes):
        states.append(state)
        seen.set()
    reply = f.link.request(Op.FORWARD, model=mid, tensors=[_hidden((1, 3, 64))],
                           on_continue=on_continue)
    assert states and set(states) == {P.STATE_RUNNING} and len(reply.tensors) == 1
    assert entry.busy == 0


def test_a_link_that_drops_mid_forward_ends_in_one_line_with_no_traceback(
        follower, monkeypatch, caplog):
    """The coordinator leaves while the follower runs a FORWARD: the
    follower's next CONTINUE fails, and its session ends with one line."""
    from gmlx.cluster import host as host_mod

    f = follower
    mid = _entry_tests._load(f).model
    (entry,) = _segments(f.pool)
    failed = threading.Event()
    run, forward = host_mod.SegmentHost.run, host_mod.SegmentHost.forward

    def spied(self, fn, *, phase=None, tick=None):
        def t():
            try:
                return tick()
            except BaseException:
                failed.set()
                raise
        return run(self, fn, phase=phase, tick=t if tick is not None else None)

    def held(self, *a, **kw):
        assert failed.wait(60)
        return forward(self, *a, **kw)
    monkeypatch.setattr(host_mod.SegmentHost, "run", spied)
    monkeypatch.setattr(host_mod.SegmentHost, "forward", held)
    monkeypatch.setattr(host_mod, "CONTINUE_EVERY_S", 0.05)

    def leave(state, nbytes):
        raise RuntimeError("the caller left")
    with caplog.at_level(logging.INFO, logger="gmlx.cluster"):
        with pytest.raises(RuntimeError, match="the caller left"):
            f.link.request(Op.FORWARD, model=mid, tensors=[_hidden((1, 3, 64))],
                           on_continue=leave)
        f.b.settle()
    assert failed.is_set() and entry.busy == 0
    lines = [r for r in caplog.records if r.name.startswith("gmlx.cluster")]
    assert [r.exc_info for r in lines] == [None] * len(lines)
    about = [r.getMessage() for r in lines
             if "ended" in r.getMessage() or "failed" in r.getMessage()]
    assert len(about) == 1 and "ended" in about[0], about
