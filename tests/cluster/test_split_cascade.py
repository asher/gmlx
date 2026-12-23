"""A split model's follower layers take the shared-prefix cascade decode
route exactly when the whole model's layers would: the engine's stamp on
the coordinator's stand-in reaches the follower's caches, follows filter
and extend as on one Mac, and is cleared when the coordinator's is. A
follower's cache reply the stand-in cannot read is a link error. CPU only:
the link is loopback, the GGUF is minted for the test, and the fused
kernel is a stub that says the route claimed the call."""
from __future__ import annotations

import importlib

import pytest

import mlx.core as mx

from gmlx.cache import kv_cache
from gmlx.cluster.cache import RemoteSegmentCache
from gmlx.cluster.errors import ClusterLinkError, ClusterProtocolError, ClusterRemoteError, \
    Status
from gmlx.cluster.protocol import Op
from gmlx.upstream import cascade_sdpa
from test_remote_cache_surface import FakeSegment
from test_segment_entry import _fill, _load, _segments
from test_snapshot_ownership import _LinkSegment
import test_segment_entry as _entry_tests

pytestmark = pytest.mark.host_gb(64)

gguf = _entry_tests.gguf
follower = _entry_tests.follower

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
_STOCK_EXTEND = ar._extend_cache

_SHARED = list(range(100, 140))


def _rows(*suffixes) -> list[bytes]:
    """Packed prompt rows that share ``_SHARED``, then each its suffix."""
    return [cascade_sdpa._row_bytes(_SHARED + list(s)) for s in suffixes]


def _ref(f):
    seg = _LinkSegment(f, _load(f).model)
    (entry,) = _segments(f.pool)
    return seg, entry


def _held(entry, remote):
    return entry.segment.held[remote.handle]


def _stamps(entry, remote) -> list:
    """The stamp on each of the follower's layer caches under ``remote``."""
    return [c.__dict__.get("_gmlx_cascade") for c in _held(entry, remote).caches]


def _prefix(entry, remote):
    """The prefix length the follower's caches claim on, None for none;
    every layer holds the same."""
    got = {None if s is None else (s["P"], len(s["tok"])) for s in _stamps(entry, remote)}
    assert len(got) == 1, got
    (one,) = got
    return one


def _batch(seg, rows: int):
    """A fresh batch: one local layer and the stand-in, as the engine
    makes them before a batch prefill."""
    return [kv_cache.BatchKVCache([0] * rows),
            RemoteSegmentCache(seg).to_batch([0] * rows)]


@pytest.fixture(autouse=True)
def _min_p(monkeypatch):
    """A shared prefix of ``_SHARED`` meets the route's threshold."""
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "16")


@pytest.fixture
def stub_kernel(monkeypatch):
    """The fused op as a stub, with the route's GPU and size gates open:
    ``_claim`` returns the stub's output when it claims."""
    import mlx_kquant

    calls: list = []

    def fused(q, *a, **kw):
        calls.append(q.shape)
        return mx.zeros_like(q)

    monkeypatch.setattr(mlx_kquant, "sdpa_decode_gqa_cascade", fused, raising=False)
    monkeypatch.setattr(cascade_sdpa, "cpu_default_device", lambda: False)
    return calls


def _claims(cache, rows: int, kL: int) -> bool:
    """Whether the route claims one decode step against ``cache``."""
    q = mx.zeros((rows, 2, 1, 64), dtype=mx.float16)
    k = mx.zeros((rows, 1, kL, 64), dtype=mx.float16)
    return cascade_sdpa._claim(q, k, k, cache, 1.0, None, None) is not None


def test_a_follower_cache_claims_the_route_after_a_stamped_batch_and_not_otherwise(
        follower, stub_kernel):
    f = follower
    seg, entry = _ref(f)
    plain = _batch(seg, 2)
    plain[1].ensure()
    _fill(entry, plain[1].handle, rows=2, tokens=48)
    assert _prefix(entry, plain[1]) is None
    assert not _claims(_held(entry, plain[1]).caches[0], 2, 48) and stub_kernel == []

    stamped = _batch(seg, 2)
    assert cascade_sdpa._stamp_caches(stamped, _rows([1, 2], [3]))
    n = len(seg.ops)
    stamped[1].ensure()
    assert seg.ops[n:] == [("CACHE_MAKE", [])]        # the stamp rides the make
    _fill(entry, stamped[1].handle, rows=2, tokens=48)
    assert _prefix(entry, stamped[1]) == (len(_SHARED), 2)
    assert stamped[0]._gmlx_cascade["P"] == len(_SHARED)
    for c in _held(entry, stamped[1]).caches:
        assert _claims(c, 2, 48)
    assert len(stub_kernel) == 2
    n = len(seg.ops)
    stamped[1].ensure()
    assert seg.ops[n:] == []                           # nothing new to send


def test_the_follower_takes_the_coordinators_threshold(follower, stub_kernel, monkeypatch):
    """The coordinator's GMLX_CASCADE_MIN_P decides for both Macs: a
    prefix below it sends no stamp, and one that meets it claims on the
    follower whatever threshold the follower's own env names."""
    f = follower
    seg, entry = _ref(f)
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", str(len(_SHARED) + 1))
    below = _batch(seg, 2)
    cascade_sdpa._stamp_caches(below, _rows([1, 2], [3]))
    below[1].ensure()
    _fill(entry, below[1].handle, rows=2, tokens=48)
    assert _prefix(entry, below[1]) is None
    assert not _claims(below[0], 2, 48)                # nor the coordinator's
    assert not _claims(_held(entry, below[1]).caches[0], 2, 48)

    monkeypatch.setenv("GMLX_CASCADE_MIN_P", str(len(_SHARED)))
    meets = _batch(seg, 2)
    cascade_sdpa._stamp_caches(meets, _rows([1, 2], [3]))
    meets[1].ensure()
    _fill(entry, meets[1].handle, rows=2, tokens=48)
    assert _prefix(entry, meets[1]) == (len(_SHARED), 2)
    monkeypatch.setenv("GMLX_CASCADE_MIN_P", "4096")   # the follower's own env
    assert all(_claims(c, 2, 48) for c in _held(entry, meets[1]).caches)

    monkeypatch.setenv("GMLX_CASCADE_MIN_P", str(len(_SHARED) + 1))
    for c in meets:
        c.filter([0, 1])
    assert _prefix(entry, meets[1]) is None            # raised: the next op clears


@pytest.fixture
def follower_env_off(monkeypatch):
    """This Mac's GMLX_CASCADE_SDPA is 0 while the coordinator's is on: the
    route state and the seam symbols come back after the test."""
    from gmlx.models.gemma4 import dispatch

    monkeypatch.setattr(dispatch, "_CASCADE", False)   # as configure() leaves it
    for pkg, name in cascade_sdpa._MODULES:
        mod = importlib.import_module(f"{pkg}.{name}")
        monkeypatch.setattr(mod, "scaled_dot_product_attention",
                            mod.scaled_dot_product_attention)
    monkeypatch.setattr(cascade_sdpa, "_installed_route", False)
    monkeypatch.setattr(cascade_sdpa, "_follower_only", False)
    monkeypatch.setenv("GMLX_CASCADE_SDPA", "0")
    yield


def test_a_follower_with_the_route_off_claims_after_a_stamped_batch_and_not_otherwise(
        follower, stub_kernel, follower_env_off, monkeypatch):
    """The coordinator's flag decides for both Macs: a follower whose own
    GMLX_CASCADE_SDPA is 0 claims at each route gate (the SDPA seams, the
    owned Qwen 3.5 and Gemma 4 attention) on caches the coordinator
    stamped, and on no other cache of that Mac, its local models'
    included."""
    from gmlx.models.gemma4 import dispatch
    from gmlx.models.qwen35 import attn as qwen35_attn

    llama = importlib.import_module("gmlx._vendor.mlx_lm.models.llama")
    monkeypatch.setattr(qwen35_attn, "ragged_decode_attention",
                        lambda q, *a: mx.ones_like(q))
    f = follower
    seg, entry = _ref(f)
    plain = _batch(seg, 2)
    plain[1].ensure()
    _fill(entry, plain[1].handle, rows=2, tokens=48)
    cold = _held(entry, plain[1]).caches[0]

    stamped = _batch(seg, 2)
    assert cascade_sdpa._stamp_caches(stamped, _rows([1, 2], [3]))
    stamped[1].ensure()
    _fill(entry, stamped[1].handle, rows=2, tokens=48)
    warm = _held(entry, stamped[1]).caches[0]
    local = stamped[0]                       # an engine stamp, as a local model's
    local.update_and_fetch(*(mx.zeros((2, 1, 48, 64), dtype=mx.float16),) * 2)
    assert _claims(local, 2, 48)             # only a gate can decline it
    assert not cascade_sdpa._installed_route  # local loads still read it off
    assert dispatch.gates()["cascade"] is False

    q = mx.zeros((2, 2, 1, 64), dtype=mx.float16)
    k = mx.zeros((2, 1, 48, 64), dtype=mx.float16)

    def qwen35(c):
        c._qwen3_5_decode_left_padding = [1, 0]
        return qwen35_attn._left_padded_attention(q, k, k, cache=c, scale=1.0, mask=None)

    for call in (
        lambda c: llama.scaled_dot_product_attention(q, k, k, cache=c, scale=1.0, mask=None),
        lambda c: dispatch.scaled_dot_product_attention(q, k, k, cache=c, scale=1.0),
        qwen35,
    ):
        stub_kernel.clear()
        mx.eval(call(cold), call(local))
        assert stub_kernel == []
        call(warm)
        assert len(stub_kernel) == 1


def test_a_stamp_set_after_the_caches_are_made_reaches_them_before_the_next_forward(follower):
    """A warm batch is stamped after its merge, and a restore after its
    clone: the FORWARD's ensure sends it first, as a filter that names no
    rows, once. A stamp the coordinator drops is dropped there too."""
    f = follower
    seg, entry = _ref(f)
    rows = [RemoteSegmentCache(seg) for _ in range(2)]
    for r in rows:
        r.ensure()
        _fill(entry, r.handle, tokens=48)
    warm = RemoteSegmentCache.merge(rows)
    local = kv_cache.BatchKVCache([0, 0])
    assert _prefix(entry, warm) is None
    cascade_sdpa._stamp_caches([local, warm], _rows([1], [2]))
    n = len(seg.ops)
    assert warm.ensure() == warm.handle
    assert seg.ops[n:] == [("CACHE_FILTER", [warm.handle])]
    assert _held(entry, warm).rows == 2                # no rows filtered
    assert _prefix(entry, warm) == (len(_SHARED), 2)
    warm.ensure()
    assert len(seg.ops) == n + 1
    del warm.__dict__["_gmlx_cascade"]
    warm.ensure()
    assert len(seg.ops) == n + 2 and _prefix(entry, warm) is None


def test_the_stamp_follows_filter_and_join_as_on_one_mac(follower, monkeypatch):
    """The engine's filter and its extend (wrapped by the stamp carry, as
    serving installs it) leave the stand-in the stamp they leave a local
    batch cache, and the follower's caches its prefix length. A joining
    row that diverges inside the shared prefix shortens it; one that shares
    none clears it everywhere."""
    f = follower
    seg, entry = _ref(f)
    monkeypatch.setattr(ar, "_extend_cache",
                        cascade_sdpa._make_stamped_extend_cache(_STOCK_EXTEND))

    def made(rows, tok):
        b = _batch(seg, rows)
        cascade_sdpa._stamp_caches(b, tok)
        b[1].ensure()
        _fill(entry, b[1].handle, rows=rows, tokens=48)
        b[0].update_and_fetch(*(mx.zeros((rows, 2, 48, 8)),) * 2)
        return b

    live = made(3, _rows([1], [2], [3]))
    for c in live:
        c.filter([0, 2])
    assert live[1]._gmlx_cascade == live[0]._gmlx_cascade
    assert len(live[0]._gmlx_cascade["tok"]) == 2
    assert _prefix(entry, live[1]) == (len(_SHARED), 2) and _held(entry, live[1]).rows == 2

    short = _SHARED[:30] + [7] * 20
    joining = made(1, [cascade_sdpa._row_bytes(short)])
    live = ar._extend_cache(live, joining)
    assert live[1]._gmlx_cascade == live[0]._gmlx_cascade
    assert live[0]._gmlx_cascade["P"] == 30
    n = len(seg.ops)
    live[1].ensure()
    assert seg.ops[n:] == []                           # the extend carried it
    assert _prefix(entry, live[1]) == (30, 3)

    other = made(1, [cascade_sdpa._row_bytes([9] * 50)])
    live = ar._extend_cache(live, other)
    assert "_gmlx_cascade" not in live[0].__dict__ and "_gmlx_cascade" not in live[1].__dict__
    assert _prefix(entry, live[1]) is None


def test_a_merge_sends_no_rows_stamp_first(follower):
    """The merged caches start unstamped, so a row's unsent stamp costs
    no op before the merge."""
    f = follower
    seg, entry = _ref(f)
    rows = [RemoteSegmentCache(seg) for _ in range(2)]
    for r in rows:
        r.ensure()
        _fill(entry, r.handle, tokens=48)
        cascade_sdpa._stamp_caches([r], _rows([1]))
    n = len(seg.ops)
    merged = RemoteSegmentCache.merge(rows)
    assert [op for op, _ in seg.ops[n:]] == ["CACHE_MERGE"]
    assert _prefix(entry, merged) is None


@pytest.mark.parametrize("bad", ["x", 0, -4, True, 1 << 31])
def test_a_cascade_that_is_not_a_prefix_length_is_a_protocol_error(follower, bad):
    f = follower
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True,
                                                        "left_padding": [0, 0]}).meta["handle"]
    (entry,) = _segments(f.pool)
    held = entry.segment.held[hb]
    with pytest.raises(ClusterRemoteError) as e:
        f.link.request(Op.CACHE_FILTER, handle=hb, meta={"cascade": bad})
    assert e.value.status == Status.E_PROTO and "not a prefix length" in e.value.message
    assert all("_gmlx_cascade" not in c.__dict__ for c in held.caches)
    f.b.settle()


# Replies the stand-in cannot read.

class _BadSegment(FakeSegment):
    """A follower whose next reply is replaced, and a link that closes on
    a bad reply as a hop's does."""

    def __init__(self):
        super().__init__()
        self.next = None
        self.closed: list = []

    def cache_op(self, op, handles=(), meta=None):
        reply = super().cache_op(op, handles, meta)
        if self.next is not None:
            reply, self.next = self.next(reply), None
        return reply

    def bad_reply(self, why):
        self.closed.append(why)
        return ClusterProtocolError(f"{self.peer}: {why}", peer=self.peer)


@pytest.mark.parametrize("bad, words", [
    (lambda r: {**r, "handle": "7"}, "names handle '7'"),
    (lambda r: {k: v for k, v in r.items() if k != "handle"}, "names handle None"),
    (lambda r: {**r, "handle": True}, "names handle True"),
    (lambda r: {**r, "size": "3"}, "size is '3'"),
    (lambda r: {**r, "bytes": -1}, "bytes is -1"),
    (lambda r: {**r, "empty": 1}, "empty is 1"),
    (lambda r: [r], "not a map"),
])
def test_a_cache_reply_the_stand_in_cannot_read_is_a_link_error(bad, words):
    seg = _BadSegment()
    c = RemoteSegmentCache(seg)
    seg.next = bad
    with pytest.raises(ClusterLinkError) as e:
        c.ensure()
    assert isinstance(e.value, ClusterProtocolError) and words in str(e.value)
    assert len(seg.closed) == 1 and words in seg.closed[0]

    ok = RemoteSegmentCache(seg)
    ok.ensure()
    seg.next = bad
    with pytest.raises(ClusterLinkError):
        ok.extract(0) if "handle" in words else ok.filter([0])
