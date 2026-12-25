"""A follower trusts a paired coordinator with neither its memory nor its
indices: a cache op or a FORWARD that would grow the caches past the room
this Mac has for them is refused E_NO_ROOM, a LOAD's KV room is bounded by
this Mac's memory, a carried vision config builds no tower of the peer's
depth, integer lists are checked against the rows they name, and an
integer carry outside the range its family declares is refused at both
ends. CPU only: the link is loopback and the GGUF is minted for the
test."""
from __future__ import annotations

import threading

import pytest

import mlx.core as mx
import numpy as np

from gmlx.cluster import contract, identity
from gmlx.cluster import host as host_mod
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterRemoteError, Status
from gmlx.cluster.protocol import Op
import test_segment_entry as _entry_tests
from test_segment_entry import _fill, _load, _segments
import test_split_conformance as _split_tests
from test_split_conformance import merged_rows

pytestmark = pytest.mark.host_gb(64)

gguf = _entry_tests.gguf
follower = _entry_tests.follower
split_env = _split_tests.split_env


def _refused(link, op, **kw):
    with pytest.raises(ClusterRemoteError) as e:
        link.request(op, **kw)
    return e.value


def _cache(f, kv, tokens=4, headroom=0):
    """A loaded segment whose LOAD named ``kv`` bytes of KV room, with one
    live cache of ``tokens`` tokens; this Mac reports ``headroom``."""
    mid = _load(f, kv=kv).model
    (seg,) = _segments(f.pool)
    seg.segment.headroom = lambda: headroom
    h = f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"]
    _fill(seg, h, tokens=tokens)
    host = seg.segment

    def counted():
        host.held[h].nbytes = host_mod._nbytes(host.held[h].caches)
        host._recount()
    host.call(counted)
    return mid, host, h


def _bytes(host, h):
    return host.call(lambda: host._kv_for(1, host.held[h]))


# Memory.

def test_a_reserve_past_the_room_is_refused_and_one_inside_it_is_made(follower):
    """A reserve is priced before it is made: inside the KV room its LOAD
    booked it runs, and one past that room and this Mac's headroom is
    E_NO_ROOM with the cache as it was and the link open."""
    f = follower
    _mid, host, h = _cache(f, kv=1 << 20)
    per = _bytes(host, h)
    assert per > 0
    f.link.request(Op.CACHE_RESERVE, handle=h, meta={"tokens": (1 << 19) // per})
    before = host.held[h].nbytes
    e = _refused(f.link, Op.CACHE_RESERVE, handle=h, meta={"tokens": 4 * (1 << 20) // per})
    assert e.status == Status.E_NO_ROOM and "past the" in e.message
    assert host.held[h].nbytes == before and not f.link.closed
    e = _refused(f.link, Op.CACHE_RESERVE, handle=h, meta={"tokens": 1 << 62})
    assert e.status == Status.E_NO_ROOM and host.held[h].nbytes == before


def test_a_reserve_this_macs_headroom_holds_runs_past_the_loads_room(follower):
    """Never stricter than the coordinator's admission, which reads this
    Mac's headroom: past the LOAD's room, a reserve inside it runs."""
    f = follower
    _mid, host, h = _cache(f, kv=0, headroom=64 << 20)
    per = _bytes(host, h)
    f.link.request(Op.CACHE_RESERVE, handle=h, meta={"tokens": 4 * (1 << 20) // per})
    assert host.held[h].nbytes >= 4 << 20


def test_a_prefix_restore_past_the_room_is_refused(follower):
    f = follower
    _mid, host, h = _cache(f, kv=1 << 20)
    snap = f.link.request(Op.CACHE_CLONE, handle=h, meta={"snapshot": True}).meta["handle"]
    per = _bytes(host, h)
    e = _refused(f.link, Op.CACHE_CLONE, handle=snap,
                 meta={"reserve": 4 * (1 << 20) // per})
    assert e.status == Status.E_NO_ROOM and not f.link.closed


def test_a_copy_of_a_live_cache_counts_against_the_room(follower):
    """A copy of a live cache runs as a request's cache: with no room left
    for it, it is refused, and inside the room it is made."""
    f = follower
    _mid, host, h = _cache(f, kv=0, tokens=64)
    e = _refused(f.link, Op.CACHE_CLONE, handle=h, meta={})
    assert e.status == Status.E_NO_ROOM and len(host.held) == 1
    host.headroom = lambda: 64 << 20
    copy = f.link.request(Op.CACHE_CLONE, handle=h, meta={}).meta["handle"]
    assert host.held[copy].live


def test_a_forward_past_the_room_is_refused_before_it_runs(follower, monkeypatch):
    f = follower
    mid, host, h = _cache(f, kv=0)
    width = host.dims[0]
    ran = []
    real = host.adapter.layers
    monkeypatch.setattr(host.adapter, "layers", lambda *a: ran.append(1) or real(*a),
                        raising=False)
    t = P.Tensor.from_mx(mx.zeros((1, 64, width), mx.float16), P.ROLE_HIDDEN)
    e = _refused(f.link, Op.FORWARD, model=mid, handle=h, tensors=[t])
    assert e.status == Status.E_NO_ROOM and "FORWARD" in e.message and ran == []
    host.headroom = lambda: 64 << 20
    f.link.request(Op.FORWARD, model=mid, handle=h, tensors=[t])
    assert ran == [1]


def test_a_decode_step_is_priced_by_what_grows_not_by_a_new_cache(follower):
    """A hybrid or kvarn segment's rates hold buffers made in full at the
    first token, slabs and windows. A decode step past the LOAD's room,
    inside a headroom smaller than those, runs: it grows only the
    unbounded KV. A step that opens a new slab is still priced."""
    from gmlx.serve.mem_preflight import FixedRows, StepTokens

    f = follower
    mid, host, h = _cache(f, kv=0, headroom=4096)
    host.spec.kv_rates = ((FixedRows(1), float(1 << 20)), (StepTokens(256), 4096.0),
                          (4, float(1 << 16)), (None, 64.0))
    width = host.dims[0]
    step = P.Tensor.from_mx(mx.zeros((1, 1, width), mx.float16), P.ROLE_HIDDEN)
    f.link.request(Op.FORWARD, model=mid, handle=h, tensors=[step])
    long = P.Tensor.from_mx(mx.zeros((1, 300, width), mx.float16), P.ROLE_HIDDEN)
    e = _refused(f.link, Op.FORWARD, model=mid, handle=h, tensors=[long])
    assert e.status == Status.E_NO_ROOM and "FORWARD" in e.message
    fresh = f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"]
    assert host.call(lambda: host._grow_for(host.held[fresh], 1)) >= 1 << 20


def test_a_first_forward_with_no_kv_rates_is_priced_by_the_models_width(follower):
    """With no KV rates from the header and no bytes yet in the cache, the
    first FORWARD is priced at a float16 key and value of the model's
    width a layer, not at nothing: past the room it is refused, inside
    this Mac's headroom it runs."""
    f = follower
    mid = _load(f, kv=0).model
    (seg,) = _segments(f.pool)
    host = seg.segment
    host.spec.kv_rates = None
    host.headroom = lambda: 0
    h = f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"]
    width = host.dims[0]
    t = P.Tensor.from_mx(mx.zeros((1, 64, width), mx.float16), P.ROLE_HIDDEN)
    e = _refused(f.link, Op.FORWARD, model=mid, handle=h, tensors=[t])
    assert e.status == Status.E_NO_ROOM and "FORWARD" in e.message
    rate = host.call(host._unmeasured_rate)
    assert rate == 4 * width * (host.spec.end - host.spec.start)
    transient = host.call(
        lambda: host._forward_transient(mx.zeros((1, 64, width), mx.float16), None)
    )
    host.headroom = lambda: 64 * rate + transient
    f.link.request(Op.FORWARD, model=mid, handle=h, tensors=[t])


def test_a_short_cache_with_no_kv_rates_is_never_priced_past_the_width(follower):
    """A cache allocates in steps, so after a 4-token chunk its bytes a
    token are far above the real cost. With no KV rates, a reserve after
    it is priced at no more than the width price: one this Mac's headroom
    holds at that price runs."""
    f = follower
    _mid, host, h = _cache(f, kv=0, tokens=4)
    host.spec.kv_rates = None
    rate = host.call(host._unmeasured_rate)
    held = host.held[h]
    assert held.nbytes > 4 * held.rows * rate
    assert _bytes(host, h) <= rate
    tokens = 64
    host.headroom = lambda: held.rows * tokens * rate
    f.link.request(Op.CACHE_RESERVE, handle=h, meta={"tokens": tokens})


def test_the_width_price_takes_kv_heads_wider_than_the_hidden_state():
    """A model whose KV heads hold more values a token than its hidden
    state (16 heads of 256 against a width of 3072) is priced at the KV
    width, so a measured long cache is not capped under its real cost."""
    from types import SimpleNamespace

    cfg = {"hidden_size": 3072, "num_attention_heads": 16,
           "num_key_value_heads": 16, "head_dim": 256}
    wide = SimpleNamespace(args=cfg)
    adapter = SimpleNamespace(trunk_of=lambda m: m)
    assert host_mod._kv_width(adapter, wide) == 4096
    gqa = SimpleNamespace(args={"hidden_size": 2048, "num_attention_heads": 16,
                                "num_key_value_heads": 4})
    assert host_mod._kv_width(adapter, gqa) == 512
    assert host_mod._kv_width(adapter, SimpleNamespace(args={})) == 0
    seg = host_mod.SegmentHost.__new__(host_mod.SegmentHost)
    seg.dims, seg.kv_width = (3072, None), 4096
    seg.spec = SimpleNamespace(start=2, end=4)
    assert seg._unmeasured_rate() == 4 * 4096 * 2


def test_a_load_that_names_more_kv_room_than_this_mac_has_is_refused(follower,
                                                                    monkeypatch):
    f = follower
    monkeypatch.setattr(identity, "ram_bytes", lambda: 1 << 30)
    e = _refused(f.link, Op.LOAD, meta={"identity": f.ident, "file": "tiny.gguf",
                                         "start": 2, "end": 4, "kv_bytes": 8 << 30})
    assert e.status == Status.E_NO_ROOM and "more than this Mac" in e.message
    assert _segments(f.pool) == []


# Integer lists.

@pytest.mark.parametrize("bad", ["make", "prepare", "merge"])
def test_integer_lists_name_one_count_a_row_inside_int32(follower, bad):
    f = follower
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True,
                                                        "left_padding": [0, 0]}).meta["handle"]
    if bad == "make":
        e = _refused(f.link, Op.CACHE_MAKE, model=mid,
                     meta={"batch": True, "left_padding": [0, -1]})
        words = "left_padding holds a value outside"
    elif bad == "prepare":
        e = _refused(f.link, Op.CACHE_PREPARE, handle=hb, meta={"lengths": [3, 3, 3]})
        words = "lengths names 3 values for 2 rows"
    else:
        e = _refused(f.link, Op.CACHE_MERGE, meta={"handles": [hb], "prefix_lens": [1 << 40]})
        words = "prefix_lens holds a value outside"
    assert e.status == Status.E_PROTO and words in e.message
    f.b.settle()


# Integer carries.

def _t(a, dtype=np.int32):
    return P.Tensor.from_numpy(np.asarray(a, dtype=dtype), P.ROLE_CARRY)


def test_a_carry_outside_its_range_or_shape_is_named():
    from gmlx.cluster.hop import CarryRange, carry_problem

    ids = CarryRange(0, 8, ((1, 3),))
    assert carry_problem("input_ids", _t([[0, 7, 3]]), ids) is None
    assert "outside 0 to 7" in carry_problem("input_ids", _t([[0, 8, 3]]), ids)
    assert "outside" in carry_problem("input_ids", _t([[0, -1, 3]]), ids)
    assert "shape (1, 2)" in carry_problem("input_ids", _t([[0, 1]]), ids)
    assert "takes no integer" in carry_problem("bank", _t([[1]]), None)
    assert "is an integer" in carry_problem("input_ids", _t([[1.0]], np.float32), ids)
    assert carry_problem("bank", _t([[1.0]], np.float32), None) is None


def test_a_row_of_no_picks_passes_and_a_mixed_one_does_not():
    from gmlx.cluster.hop import CarryRange, carry_problem

    picks = CarryRange(0, 5, None, -1)
    assert carry_problem("top_k", _t([[-1, -1], [0, 4]]), picks) is None
    assert carry_problem("top_k", _t([[-1, 2], [0, 4]]), picks) is not None
    assert carry_problem("top_k", _t([[-1, 2]]), CarryRange(0, 5)) is not None


def test_row_ids_are_checked_against_each_slots_table():
    from gmlx.cluster.hop import CarryRange, carry_problem

    rows = CarryRange(0, (4, 9), ((1, 1, 2, None),))
    assert carry_problem("engram_ids", _t([[[[3, 0], [8, 1]]]]), rows) is None
    assert carry_problem("engram_ids", _t([[[[4, 0], [8, 1]]]]), rows) is not None
    assert "shape" in carry_problem("engram_ids", _t([[[[3, 0]]]]), rows)


def test_a_follower_refuses_a_forward_whose_carry_is_out_of_range():
    from gmlx.cluster.hop import CarryRange

    spec = type("S", (), {"carry_roles": ("input_ids",)})()
    hidden = P.Tensor.from_mx(mx.zeros((1, 2, 4)), P.ROLE_HIDDEN)
    carry = P.Tensor.from_numpy(np.array([[1, 99]], np.int32), P.ROLE_CARRY)
    ranges = {"input_ids": CarryRange(0, 32, ((1, 2),))}
    with pytest.raises(host_mod.SegmentOpError) as e:
        host_mod._forward_inputs([hidden, carry], spec, ranges)
    assert e.value.status == Status.E_PROTO and "outside 0 to 31" in e.value.message
    host_mod._forward_inputs([hidden, P.Tensor.from_numpy(np.array([[1, 31]], np.int32),
                                                          P.ROLE_CARRY)], spec, ranges)


# The carried vision config.

def _vl_config(depth, deep=(1,)):
    return {
        "model_type": "qwen3_vl",
        "text_config": {"model_type": "qwen3", "num_hidden_layers": 4, "hidden_size": 16},
        "vision_config": {"model_type": "qwen3_vl", "depth": depth,
                          "deepstack_visual_indexes": list(deep)},
    }


def test_a_follower_builds_each_tower_at_one_layer_and_keeps_the_text_config():
    cfg = _vl_config(10 ** 9)
    built = host_mod._follower_config("qwen3_vl", cfg)
    assert built["vision_config"]["depth"] == 1
    assert built["text_config"] == cfg["text_config"]
    assert built["vision_config"]["deepstack_visual_indexes"] == [1]
    assert cfg["vision_config"]["depth"] == 10 ** 9


def test_deepstack_layers_past_the_language_model_are_refused():
    with pytest.raises(ValueError, match="4 deepstack layers"):
        host_mod._follower_config("qwen3_vl", _vl_config(2, deep=range(4)))


def test_a_load_of_a_deep_tower_config_builds_one_tower_layer(tmp_path, monkeypatch):
    """The LOAD's spec builds the container from the cut config, and keys
    the segment by the carried one."""
    from gmlx.cluster import vision
    from gmlx.load import vlm as vlm_mod
    from test_split_vision import _qwen3vl

    text, mmproj, kind, _least, _turn = _qwen3vl(tmp_path)
    cfg = vision.vision_split(text, mmproj).config
    cfg["vision_config"]["depth"] = 3000
    depths = []
    real = vlm_mod.build_vlm_model

    def build(config):
        depths.append(config["vision_config"]["depth"])
        return real(config)
    monkeypatch.setattr(vlm_mod, "build_vlm_model", build)
    spec = host_mod._spec(text, "ab" * 32, 2, 4, 0, vlm={"model_type": kind, "config": cfg})
    assert depths == [1] and spec.vlm["config"] is cfg
    assert spec.variant == host_mod._variant({"model_type": kind, "config": cfg}, None)


def _bad_reply_carry(monkeypatch, fam, role, past):
    """The follower's layers send back ``role`` at ``past`` (the row past
    its range) in each of its values; the coordinator's thread runs as it
    is."""
    cls = type(contract.adapter_for(fam))
    main = threading.main_thread()
    layers = cls.layers

    def wild(self, trunk, h, cache_seg, start, end, aux, carry):
        h, back = layers(self, trunk, h, cache_seg, start, end, aux, carry)
        like = back.get(role, carry.get(role))
        if threading.current_thread() is main or like is None:
            return h, back
        # Out-only carries are not sent back by an honest follower; a
        # hostile one may still send them.
        return h, {**back, role: mx.full(like.shape, past(trunk), like.dtype)}
    monkeypatch.setattr(cls, "layers", wild)


@pytest.mark.parametrize("fam,role,past", [
    ("deepseek_v41", "engram_ids", lambda t: max(t.args.engram_table_rows)),
    ("deepseek_v4", "input_ids", lambda t: t.args.vocab_size),
], ids=["ds41-engram", "ds4-ids"])
def test_a_reply_whose_integer_carry_is_out_of_range_closes_the_link(
        split_env, monkeypatch, fam, role, past):
    """A follower that sends back a table row or a token id past its table
    is refused by the coordinator, which closes that link, before the next
    hop or the head indexes with it."""
    from gmlx.cluster.errors import ClusterProtocolError

    env = split_env(fam, 2, mx.float32)
    _bad_reply_carry(monkeypatch, fam, role, past)
    with pytest.raises(ClusterProtocolError, match="carry is out of range"):
        merged_rows(env.head)
    assert env.split.hops[0].link.closed


def test_a_hy4_flash_last_segment_whose_ffn_output_is_not_the_stream_type_runs_whole(
        split_env, monkeypatch):
    """The FFNs and their norms are float32 on a bfloat16 model (the
    expert matmuls run on the CPU too): the last segment sends back
    ``head_ops``, a scalar the coordinator takes inside its declared
    range, and the split runs as the whole model."""
    from mlx.utils import tree_flatten

    fam = "hy_v4_flash"
    ad = contract.adapter_for(fam)
    real = _split_tests._as

    def as_(model, dt):
        model = real(model, dt)
        model.load_weights([(k, v.astype(mx.float32) if ".mlp." in k or "ffn_post_norm" in k
                             else v) for k, v in tree_flatten(model.parameters())])
        mx.eval(model.parameters())
        return model
    monkeypatch.setattr(_split_tests, "_as", as_)
    env = split_env(fam, _split_tests._cuts(fam)[0], mx.bfloat16)
    heads = []
    end = type(ad).end

    def spy(self, trunk, h, carry, kw):
        heads.append("head_ops" in carry)
        return end(self, trunk, h, carry, kw)
    monkeypatch.setattr(type(ad), "end", spy)
    want = merged_rows(env.ref)
    got = merged_rows(env.head)
    assert heads and all(heads)
    assert not env.split.hops[0].link.closed
    _split_tests._same(want, got, "f32 ffn norm")


# C1: Hosting._gone / link.models locking and lost-stop attach race.

def test_load_refuses_evicted_when_segment_stops_before_attach(follower, monkeypatch):
    """If a segment stops between pool.acquire returning and Hosting._load
    attaching it to link.models, _load returns E_EVICTED without leaking
    link.models or host.links."""
    f = follower
    real_acquire = f.hosting._acquire
    stopped_entry = []

    def acquire_then_stop(s, req, spec):
        entry = real_acquire(s, req, spec)
        entry.segment.stop()
        stopped_entry.append(entry)
        return entry

    monkeypatch.setattr(f.hosting, "_acquire", acquire_then_stop)
    e = _refused(f.link, Op.LOAD, meta={"identity": f.ident, "file": "tiny.gguf",
                                        "start": 2, "end": 4, "kv_bytes": 0})
    assert e.status == Status.E_EVICTED
    assert len(stopped_entry) == 1
    assert stopped_entry[0].segment.links == 0
    with f.hosting._lock:
        assert all(not link.models for link in f.hosting._links.values())


def test_gone_synchronizes_with_concurrent_link_models_mutations(follower):
    """Real Hosting._gone, _reply_flags, _load, _unload and _end must always
    touch link.models under Hosting._lock, even under concurrent load/unload."""
    f = follower
    mid = _load(f).model
    (entry,) = _segments(f.pool)
    with f.hosting._lock:
        (s, link) = next(iter(f.hosting._links.items()))

    class _LockCheckedDict(dict):
        def _check(self):
            assert f.hosting._lock.locked(), "link.models accessed without Hosting._lock"

        def __setitem__(self, k, v):
            self._check()
            return super().__setitem__(k, v)

        def pop(self, *a):
            self._check()
            return super().pop(*a)

        def values(self):
            self._check()
            return super().values()

        def items(self):
            self._check()
            return super().items()

        def clear(self):
            self._check()
            return super().clear()

    with f.hosting._lock:
        link.models = _LockCheckedDict(link.models)

    # Exercise real Hosting._gone and _reply_flags against concurrent real LOAD/UNLOAD.
    stop = threading.Event()
    errors: list[BaseException] = []
    other_host = object()

    def reader_loop():
        try:
            for _ in range(100):
                f.hosting._gone(other_host)
                f.hosting._reply_flags(s)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop.set()

    def load_unload_loop():
        try:
            cur = mid
            while not stop.is_set():
                f.link.request(Op.UNLOAD, model=cur)
                cur = _load(f).model
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=reader_loop)
    t2 = threading.Thread(target=load_unload_loop)
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)
    assert not errors
    # Also exercise real Hosting._end on a synthetic session holding a lock-checked dict.
    class _DummySession:
        epoch = 9999

        @staticmethod
        def hang_up():
            pass

    dummy_s = _DummySession()
    with f.hosting._lock:
        dummy_link = host_mod._Link()
        dummy_link.models = _LockCheckedDict()
        f.hosting._links[dummy_s] = dummy_link
    f.hosting._end(dummy_s)
    assert dummy_s not in f.hosting._links


# C4: Follower cache-op bounds, caps, batch CACHE_FREE, and evicted chunking.

def test_filter_bounds_and_atomic_check(follower):
    """CACHE_FILTER refuses non-batch caches, duplicate rows, oversized row
    lists, and partial stacks lacking .filter() without mutating earlier
    layers."""
    f = follower
    mid = _load(f).model
    h1 = f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"]
    e = _refused(f.link, Op.CACHE_FILTER, handle=h1, meta={"rows": [0]})
    assert e.status == Status.E_REFUSED and not f.link.closed

    hb = f.link.request(Op.CACHE_MAKE, model=mid,
                        meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    (seg,) = _segments(f.pool)
    _fill(seg, hb, rows=2, tokens=4)

    # Duplicate row indices -> E_PROTO.
    e = _refused(f.link, Op.CACHE_FILTER, handle=hb, meta={"rows": [0, 0]})
    assert e.status == Status.E_PROTO and "more than once" in e.message
    f.b.settle()

    # More rows than target.rows -> E_PROTO.
    f.link = f.a.link_to(f.b)
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid,
                        meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    (seg,) = _segments(f.pool)
    _fill(seg, hb, rows=2, tokens=4)
    e = _refused(f.link, Op.CACHE_FILTER, handle=hb, meta={"rows": [0, 1, 0]})
    assert e.status == Status.E_PROTO
    f.b.settle()

    # Layer missing .filter() must refuse before mutating earlier layers.
    f.link = f.a.link_to(f.b)
    mid = _load(f).model
    hb = f.link.request(Op.CACHE_MAKE, model=mid,
                        meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    (seg,) = _segments(f.pool)
    _fill(seg, hb, rows=2, tokens=4)
    host = seg.segment

    class _NoFilter:
        offset = 0
        def size(self):
            return 0
        def empty(self):
            return True

    def poison():
        host.held[hb].caches[-1] = _NoFilter()
    host.call(poison)
    e = _refused(f.link, Op.CACHE_FILTER, handle=hb, meta={"rows": [0]})
    assert e.status == Status.E_REFUSED and "no filter()" in e.message
    assert host.held[hb].caches[0].batch_size == 2 and host.held[hb].rows == 2


def test_extend_merge_make_row_caps_and_duplicate_checks(follower, monkeypatch):
    """CACHE_EXTEND rejects duplicate handles and row overflow; CACHE_MAKE and
    CACHE_MERGE enforce MAX_BATCH_ROWS; CACHE_MERGE rejects multi-row handles."""
    f = follower
    monkeypatch.setattr(host_mod, "MAX_BATCH_ROWS", 4)
    mid = _load(f).model

    # Oversized CACHE_MAKE(batch=True).
    e = _refused(f.link, Op.CACHE_MAKE, model=mid,
                 meta={"batch": True, "left_padding": [0] * 5})
    assert e.status == Status.E_REFUSED and "limit" in e.message

    # Duplicate handles in CACHE_EXTEND -> E_PROTO.
    h = f.link.request(Op.CACHE_MAKE, model=mid,
                       meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    e = _refused(f.link, Op.CACHE_EXTEND, meta={"handles": [h, h]})
    assert e.status == Status.E_PROTO and "distinct" in e.message
    f.b.settle()

    # Row cap in CACHE_EXTEND and CACHE_MERGE, and multi-row handle in CACHE_MERGE.
    f.link = f.a.link_to(f.b)
    mid = _load(f).model
    h3 = f.link.request(Op.CACHE_MAKE, model=mid,
                        meta={"batch": True, "left_padding": [0, 0, 0]}).meta["handle"]
    h2 = f.link.request(Op.CACHE_MAKE, model=mid,
                        meta={"batch": True, "left_padding": [0, 0]}).meta["handle"]
    e = _refused(f.link, Op.CACHE_EXTEND, meta={"handles": [h3, h2]})
    assert e.status == Status.E_REFUSED and "limit" in e.message

    singles = [f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"] for _ in range(5)]
    e = _refused(f.link, Op.CACHE_MERGE, meta={"handles": singles})
    assert e.status == Status.E_REFUSED and "limit" in e.message

    e = _refused(f.link, Op.CACHE_MERGE, meta={"handles": [h2]})
    assert e.status == Status.E_PROTO and "single-row" in e.message
    f.b.settle()


def test_handle_caps_snapshot_cap_batched_free_and_evicted_chunking(follower, monkeypatch):
    """Per-link and per-segment handle caps, pool snapshot cap, batched
    CACHE_FREE per segment, and chunked evicted reply metadata."""
    from gmlx.serve import residency_segment as rseg

    f = follower
    monkeypatch.setattr(host_mod, "MAX_HANDLES_PER_LINK", 4)
    monkeypatch.setattr(host_mod, "MAX_HANDLES_PER_SEGMENT", 4)
    monkeypatch.setattr(host_mod, "MAX_EVICTED_PER_REPLY", 2)
    monkeypatch.setattr(rseg, "MAX_PEER_SNAPSHOTS", 2)

    mid = _load(f).model
    (seg,) = _segments(f.pool)
    host = seg.segment

    hs = [f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"] for _ in range(4)]
    e = _refused(f.link, Op.CACHE_MAKE, model=mid)
    assert e.status == Status.E_NO_ROOM

    # CACHE_FREE with multiple handles runs in one host.call per segment.
    calls = []
    real_call = host.call

    def spy_call(fn, **kw):
        calls.append(1)
        return real_call(fn, **kw)

    monkeypatch.setattr(host, "call", spy_call)
    f.link.send_no_reply(Op.CACHE_FREE, meta={"handles": hs[:3]})
    f.link.ping()
    assert len(calls) == 1
    assert host.handles == 1
    monkeypatch.setattr(host, "call", real_call)

    # Snapshot cap evicts oldest ready snapshots even when 0-byte.
    base = hs[3]
    s1 = f.link.request(Op.CACHE_CLONE, handle=base, meta={"snapshot": True}).meta["handle"]
    s2 = f.link.request(Op.CACHE_CLONE, handle=base, meta={"snapshot": True}).meta["handle"]
    s3 = f.link.request(Op.CACHE_CLONE, handle=base, meta={"snapshot": True}).meta["handle"]
    assert len(f.pool._snap_book()) <= 2
    assert s1 not in host.held and s2 in host.held and s3 in host.held

    # _reply_meta chunks evicted lists to MAX_EVICTED_PER_REPLY.
    with f.hosting._lock:
        (sess, link) = next(iter(f.hosting._links.items()))
        link.evicted = [10, 20, 30, 40, 50]
    c1 = f.hosting._reply_meta(sess)["evicted"]
    c2 = f.hosting._reply_meta(sess)["evicted"]
    c3 = f.hosting._reply_meta(sess)["evicted"]
    assert c1 == [10, 20] and c2 == [30, 40] and c3 == [50]
    assert f.hosting._reply_meta(sess) == {}


# H2: STAT reports live offer_bytes and cluster.reserve_gb is enforced.

def test_stat_reports_live_offer_bytes_and_enforces_cluster_reserve(follower, monkeypatch):
    """STAT returns non-None offer_bytes reflecting budget, pinned/busy models,
    and cluster.reserve_gb; peer_offer uses it without estimated=True; and
    _segment_room refuses segments that breach reserve_gb."""
    from gmlx.cluster import placement
    from gmlx.serve.residency_types import SegmentNoRoom
    from test_residency import GB, make_pool

    monkeypatch.setattr(placement, "local_room_bytes", lambda: 100 * GB)
    f = follower
    f.pool._budget = 20 * GB
    f.pool.cluster_reserve_bytes = 6 * GB
    stat = f.link.stat().meta
    assert stat["offer_bytes"] == 14 * GB
    offer = placement.peer_offer("beta", stat)
    assert offer is not None and not offer.estimated and offer.room_bytes == 14 * GB

    # Reserve is enforced by _segment_room and reduces peer_offer_bytes when busy/pinned.
    _, pool, _ = make_pool(20, {"/pin.gguf": 5, "/idle.gguf": 4}, pinned={"/pin.gguf"})
    pool.cluster_reserve_bytes = 6 * GB
    e_pin = pool.acquire("/pin.gguf", None, "auto")
    pool.release(e_pin)
    e_idle = pool.acquire("/idle.gguf", None, "auto")
    pool.release(e_idle)
    # 20 GB budget - 6 GB reserve - 5 GB pinned = 9 GB offered (4 GB idle is evictable).
    assert pool.peer_offer_bytes() == 9 * GB
    with pool._lock:
        pool._segment_room(9 * GB, "/seg.gguf")
        with pytest.raises(SegmentNoRoom, match="reserved"):
            pool._segment_room(10 * GB, "/seg.gguf")


# H3: Activation dtype carried in LOAD prevents float32 promotion on heterogeneous Macs.

def test_load_carries_activation_dtype_so_follower_matches_coordinator(follower, monkeypatch):
    """Coordinator sending dtype='bfloat16' causes a follower whose default is
    float16 (Apple7/8) to load its layers in bfloat16 with no float32 promotion."""
    from gmlx.cluster import hop
    from gmlx.load import dtypes as dtypes_mod

    f = follower
    monkeypatch.setattr(dtypes_mod, "has_native_bfloat16", lambda: False)
    monkeypatch.delenv("GMLX_ACTIVATION_DTYPE", raising=False)
    assert hop.dtype_block("qwen3", {}) == "float16"
    assert hop.dtype_block("qwen3", {"GMLX_ACTIVATION_DTYPE": "bfloat16"}) == "bfloat16"

    # Follower defaults to float16, coordinator explicitly requests bfloat16.
    h = hop.load(f.link, identity=f.ident, file="tiny.gguf", start=2, end=4,
                 kv_bytes=1 << 20, dtype="bfloat16")
    (seg,) = _segments(f.pool)
    assert seg.segment.spec.dtype == "bfloat16"
    assert seg.segment.spec.env["GMLX_ACTIVATION_DTYPE"] == "bfloat16"
    # Forward bfloat16 hidden state: output and KV caches must remain bfloat16, not float32.
    width = seg.segment.dims[0]
    cache_h = f.link.request(Op.CACHE_MAKE, model=h.model_id).meta["handle"]
    inp = P.Tensor.from_mx(mx.zeros((1, 4, width), mx.bfloat16), P.ROLE_HIDDEN)
    rep = f.link.request(Op.FORWARD, model=h.model_id, handle=cache_h, tensors=[inp])
    out = rep.tensors[0].to_mx()
    assert out.dtype == mx.bfloat16
    kv_dtypes = seg.segment.call(lambda: [c.keys.dtype for c in seg.segment.held[cache_h].caches])
    assert all(dt == mx.bfloat16 for dt in kv_dtypes)


# H10: VLM splits validate SegmentAdapter.settings() (minimax_m3_vision).

def test_vlm_split_validates_settings_for_minimax_m3_vision(monkeypatch):
    from types import SimpleNamespace

    from gmlx.cluster import hop as hop_mod
    from gmlx.cluster import prepare, vision

    cfg = {
        "model_type": vision.MINIMAX_M3,
        "text_config": {"model_type": "minimax_m3", "num_hidden_layers": 4},
        "vision_config": {"model_type": "siglip", "num_hidden_layers": 2},
    }
    vlm = {"model_type": vision.MINIMAX_M3, "config": cfg}
    monkeypatch.delenv("GMLX_MSA_F32_SCORES", raising=False)
    # Matching settings pass.
    ad = vision.vision_adapter(vision.MINIMAX_M3, cfg)
    mine = ad.settings()
    host_mod._check_settings(mine, vision.MINIMAX_M3, vlm=vlm)
    # Mismatched GMLX_MSA_F32_SCORES is refused.
    with pytest.raises(host_mod.SegmentOpError) as e:
        host_mod._check_settings({"GMLX_MSA_F32_SCORES": "1"}, vision.MINIMAX_M3, vlm=vlm)
    assert e.value.status == Status.E_REFUSED and "GMLX_MSA_F32_SCORES" in e.value.message

    # Coordinator Splits._load emits vision_adapter settings in hop.load().
    monkeypatch.setenv("GMLX_MSA_F32_SCORES", "1")
    captured: list = []

    def fake_hop_load(link, **kw):
        captured.append(kw)
        return SimpleNamespace(unload=lambda: None)

    monkeypatch.setattr(hop_mod, "load", fake_hop_load)
    monkeypatch.setattr(hop_mod, "msa_block", lambda path, env=None: None)
    monkeypatch.setattr(hop_mod, "dtype_block", lambda mt, env=None: "float16")
    prep = SimpleNamespace(
        model_path="/fake/minimax.gguf",
        identity="a" * 64,
        vision=vision.VisionSplit("/fake/mmproj.gguf", vision.MINIMAX_M3, cfg),
        priced=SimpleNamespace(facts={"model_type": vision.MINIMAX_M3}),
        env={},
        rope=None,
        hops=None,
    )
    remote = SimpleNamespace(node="beta", start=2, end=4, kv_bytes=1 << 20)
    plan = SimpleNamespace(
        placements=[
            SimpleNamespace(node="alpha", start=0, end=2, kv_bytes=1 << 20),
            remote,
        ],
        remote_placements=(remote,),
    )
    splits = object.__new__(prepare.Splits)
    assert splits._load(prep, plan, {"beta": SimpleNamespace(bye=lambda: None)}) is None
    assert len(captured) == 1
    assert captured[0]["settings"] == {"GMLX_MSA_F32_SCORES": "1"}


# H13: Partial-failure nbytes accounting, snapshot mutation refusal, live transition admit.

def test_snapshot_handle_refuses_in_place_mutations_and_partial_failure_updates_nbytes(
        follower, monkeypatch):
    f = follower
    mid, host, h = _cache(f, kv=1 << 20, tokens=8, headroom=64 << 20)
    snap = f.link.request(Op.CACHE_CLONE, handle=h, meta={"snapshot": True}).meta["handle"]
    width = host.dims[0]
    t = P.Tensor.from_mx(mx.zeros((1, 2, width), mx.float16), P.ROLE_HIDDEN)

    # All in-place mutations on a snapshot handle must be refused E_REFUSED.
    for op, kw in (
        (Op.FORWARD, {"model": mid, "handle": snap, "tensors": [t]}),
        (Op.CACHE_TRIM, {"handle": snap}),
        (Op.CACHE_PREPARE, {"handle": snap, "meta": {"lengths": [2]}}),
        (Op.CACHE_FINALIZE, {"handle": snap}),
        (Op.CACHE_FILTER, {"handle": snap, "meta": {"rows": [0]}}),
        (Op.CACHE_RESERVE, {"handle": snap, "meta": {"tokens": 32}}),
        (Op.CACHE_EXTEND, {"meta": {"handles": [snap, h]}}),
        (Op.CACHE_EXTEND, {"meta": {"handles": [h, snap]}}),
        (Op.CACHE_MERGE, {"meta": {"handles": [snap, h]}}),
        (Op.CACHE_MERGE, {"meta": {"handles": [h, snap]}}),
    ):
        e = _refused(f.link, op, **kw)
        assert e.status == Status.E_REFUSED and not f.link.closed
    assert host.held[snap].snapshot and not host.held[snap].live

    # Non-live restored copy is already resident in memory: growing past its
    # resident bytes with headroom=0 is refused E_NO_ROOM, while a reserve
    # requiring 0 new bytes transitions it to live without double-counting it.
    copy_h = f.link.request(Op.CACHE_CLONE, handle=snap,
                            meta={"snapshot": False}).meta["handle"]
    assert not host.held[copy_h].live and host.held[copy_h].nbytes > 0
    per = _bytes(host, copy_h)
    host.spec.kv_bytes = host.live_bytes
    host.headroom = lambda: 0
    e = _refused(f.link, Op.CACHE_RESERVE, handle=copy_h,
                 meta={"tokens": (host.held[copy_h].nbytes + (1 << 20)) // max(1, per)})
    assert e.status == Status.E_NO_ROOM
    f.link.request(Op.CACHE_RESERVE, handle=copy_h, meta={"tokens": 1})
    assert host.held[copy_h].live is True

    # Partial failure mid-FORWARD still updates held.nbytes and host.cache_bytes.
    host.headroom = lambda: 64 << 20
    fresh = f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"]
    real_layers = host.adapter.layers

    def oom_after_layer0(trunk, hidden, caches, start, end, aux, carry):
        # Allocate into layer 0's cache then raise an OOM error mid-loop.
        k = mx.zeros((1, 1, 16, width), mx.float16)
        caches[0].update_and_fetch(k, k)
        mx.eval(caches[0].keys, caches[0].values)
        raise RuntimeError("metal::malloc: Insufficient Memory")

    monkeypatch.setattr(host.adapter, "layers", oom_after_layer0, raising=False)
    e = _refused(f.link, Op.FORWARD, model=mid, handle=fresh, tensors=[t])
    assert e.status == Status.E_MEMORY
    monkeypatch.setattr(host.adapter, "layers", real_layers, raising=False)
    assert host.held[fresh].nbytes > 0
    assert host.cache_bytes >= host.held[fresh].nbytes

    # CACHE_MERGE rejects duplicate handles with E_PROTO (closing the link).
    e_dup = _refused(f.link, Op.CACHE_MERGE, meta={"handles": [h, h]})
    assert e_dup.status == Status.E_PROTO and "distinct" in e_dup.message


# H14: Qwen3-Omni Talker/tower pins and _check_carried model_type / empty config checks.

def test_follower_config_disables_omni_talker_pins_omitted_towers_and_checks_type(
        tmp_path, monkeypatch):
    from gmlx.cluster import vision

    # Omitting enable_audio_output and tower depth keys must still disable Talker,
    # pin vision/audio towers to 1 layer, and produce a config that ModelConfig /
    # build_vlm_model / vision.spec_of actually parse without instantiating talker.
    from gmlx.load.vlm import build_vlm_model

    omni_text = {
        "model_type": "qwen3_omni_moe_text_encoder",
        "num_hidden_layers": 4,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "moe_intermediate_size": 32,
        "rms_norm_eps": 1e-6,
        "vocab_size": 64,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
    }
    omni_cfg = {
        "model_type": vision.QWEN3_OMNI,
        "talker_config": {"num_code_groups": 10 ** 9, "text_config": omni_text},
        "thinker_config": {
            "text_config": omni_text,
            "vision_config": {
                "model_type": "qwen3_omni_moe_vision_encoder",
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 32,
                "num_heads": 2,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 4,
                "in_channels": 3,
                "image_size": 32,
                "deepstack_visual_indexes": [],
            },
            "audio_config": {
                "model_type": "qwen3_omni_moe_audio_encoder",
                "d_model": 10 ** 9,
                "max_source_positions": 10 ** 9,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 64,
                "num_mel_bins": 16,
                "output_dim": 32,
            },
        },
    }
    built = host_mod._follower_config(vision.QWEN3_OMNI, omni_cfg)
    assert built["enable_audio_output"] is False
    assert built["talker_config"]["num_code_groups"] == 1
    assert built["code2wav_config"] == {}
    assert built["thinker_config"]["vision_config"]["depth"] == 1
    assert built["thinker_config"]["audio_config"]["encoder_layers"] == 1
    assert built["thinker_config"]["audio_config"]["num_hidden_layers"] == 1
    assert built["thinker_config"]["audio_config"]["max_source_positions"] == 4
    assert built["thinker_config"]["audio_config"]["d_model"] == 4
    model, _ = build_vlm_model(built)
    assert not hasattr(model, "talker") or model.talker is None
    mt, cspec = vision.spec_of(vision.VisionSplit("", vision.QWEN3_OMNI, built))
    assert mt == vision.QWEN3_OMNI and cspec.n_layers == 4

    # Non-omni VLM carrying a decoy thinker_config must read top-level text_config.
    decoy_vl = {
        "model_type": vision.QWEN3_VL,
        "thinker_config": {
            "text_config": {"model_type": "qwen3", "num_hidden_layers": 4, "hidden_size": 16},
        },
        "text_config": {"model_type": "qwen3", "num_hidden_layers": 99, "hidden_size": 16},
    }
    assert vision.text_config_of(decoy_vl)["num_hidden_layers"] == 99
    from gmlx.commands import tool_preflight

    monkeypatch.setattr(
        tool_preflight, "_synth_config",
        lambda path: {"model_type": "qwen3", "num_hidden_layers": 4, "hidden_size": 16},
    )
    with pytest.raises(ValueError, match="num_hidden_layers"):
        host_mod._check_carried("/fake.gguf", {"model_type": vision.QWEN3_VL, "config": decoy_vl}, None)

    # Omitting vision_config entirely on qwen3_vl still pins depth=1.
    vl_minimal = {
        "model_type": vision.QWEN3_VL,
        "text_config": {"model_type": "qwen3", "num_hidden_layers": 4, "hidden_size": 16},
    }
    built_vl = host_mod._follower_config(vision.QWEN3_VL, vl_minimal)
    assert built_vl["vision_config"]["depth"] == 1

    # _check_carried refuses empty _synth_config and mismatched GGUF model_type.
    vlm = {"model_type": vision.QWEN3_VL, "config": vl_minimal}
    monkeypatch.setattr(tool_preflight, "_synth_config", lambda path: None)
    with pytest.raises(ValueError, match="no config"):
        host_mod._check_carried("/fake.gguf", vlm, None)

    monkeypatch.setattr(tool_preflight, "_synth_config",
                        lambda path: {"model_type": "llama", "num_hidden_layers": 4})
    with pytest.raises(ValueError, match="does not match"):
        host_mod._check_carried("/fake.gguf", vlm, None)


# M7: _Gemma4Loop.begin emits carry["keep_last"] only when 0 < keep < h.shape[1].

def test_gemma4_loop_begin_gates_keep_last_to_strict_interior():
    from types import SimpleNamespace

    from gmlx.cluster.families import _Gemma4Loop

    loop = _Gemma4Loop()
    trunk = SimpleNamespace(
        hidden_size_per_layer_input=0,
        embed_tokens=lambda x: x,
        embed_scale=1.0,
    )
    emb = mx.zeros((1, 4, 8), mx.float16)
    for bad in (0, -2, 4, 10):
        _, carry = loop.begin(trunk, None, None, {"inputs_embeds": emb, "keep_last": bad})
        assert "keep_last" not in carry
    _, carry = loop.begin(trunk, None, None, {"inputs_embeds": emb, "keep_last": 2})
    assert carry["keep_last"].tolist() == [2]


# M10: Idempotent re-LOAD checks msa/settings and cleans up stopped entries.

def test_re_load_validates_msa_and_settings_and_cleans_stopped_entries(follower, monkeypatch):
    from gmlx.cluster import host as host_mod

    f = follower
    mid = _load(f).model
    (seg,) = _segments(f.pool)
    # Re-LOAD validates settings via _check_settings.
    checked: list = []
    real_check = host_mod._check_settings
    monkeypatch.setattr(
        host_mod, "_check_settings",
        lambda settings, mt, *, vlm=None: checked.append((settings, mt, vlm)) or real_check(
            settings, mt, vlm=vlm),
    )
    rep = _load(f)
    assert rep.model == mid and len(checked) == 1

    # When the existing segment stopped before hanging up the link, re-LOAD
    # cleans up the dead entry via _leave and replaces it.
    seg.segment.on_stopped = None
    seg.segment.stop()
    f.pool.evict(seg.cache_key)
    rep2 = _load(f)
    assert rep2.model != mid
    with f.hosting._lock:
        (link_state,) = f.hosting._links.values()
        assert list(link_state.models.keys()) == [rep2.model]

    # Re-LOAD with a mismatched msa block on the same link is rejected with E_PROTO.
    e = _refused(f.link, Op.LOAD, meta={
        "identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
        "kv_bytes": 1 << 20, "msa": {"dense": True, "sidecar": None, "file": None},
    })
    assert e.status == Status.E_PROTO and "segment configuration" in e.message
    link2 = f.a.link_to(f.b)
    try:
        link2.request(Op.LOAD, meta={
            "identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
            "kv_bytes": 1 << 20,
        })
        e_range = _refused(link2, Op.LOAD, meta={
            "identity": f.ident, "file": "tiny.gguf", "start": 1, "end": 4,
            "kv_bytes": 1 << 20,
        })
        assert e_range.status == Status.E_PROTO and "one range" in e_range.message
    finally:
        link2.bye()


# Unmeasured prefill transient estimates do not refuse FORWARD on the follower.

def test_stateless_and_zero_growth_forward_do_not_refuse_on_transient_estimate(
    follower, monkeypatch
):
    from gmlx.gen import prefill_decay as pd

    f = follower
    mid, host, h = _cache(f, kv=0, tokens=4, headroom=1024)
    width = host.dims[0]
    # Zero-growth sliding-window rates: _grow_for == 0; transient estimate alone never refuses.
    host.spec.kv_rates = ((4, 64.0),)
    big = P.Tensor.from_mx(mx.zeros((1, 64, width), mx.float16), P.ROLE_HIDDEN)
    rep = f.link.request(Op.FORWARD, model=mid, handle=h, tensors=[big])
    assert rep.status == Status.OK

    # Stateless FORWARD (handle=0) also runs without an estimate refusal.
    rep0 = f.link.request(Op.FORWARD, model=mid, handle=0, tensors=[big])
    assert rep0.status == Status.OK

    # _forward_transient helper still computes fused mask estimate for diagnostics.
    fused_prof = pd.ScoreTransientProfile(
        heads=4, bytes_per_elem=2, fused_min_step=9, fused_mask_bytes=5,
    )
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, caches: fused_prof)
    h_batch = mx.zeros((4, 32, width), mx.float16)
    held = host.held[h]
    depth = host_mod._size(held.caches)
    want_mask = 5 * 32 * (depth + 32)
    assert host._forward_transient(h_batch, held) == max(int(h_batch.nbytes), want_mask)
    host.headroom = lambda: want_mask - 1
    rep_fused = f.link.request(
        Op.FORWARD, model=mid, handle=h,
        tensors=[P.Tensor.from_mx(mx.zeros((1, 32, width), mx.float16), P.ROLE_HIDDEN)],
    )
    assert rep_fused.status == Status.OK


# M12: 1-row RowBatchCache snapshot clone and empty BatchKVCache extract succeed.

def test_one_row_row_batch_cache_clone_and_empty_batch_kv_extract(follower):
    from gmlx.cache.kv_cache import BatchKVCache
    from gmlx.cache.row_batch import RowBatchCache
    from gmlx.models.minimax_m3 import BatchMSAKVCache, MSAKVCache

    # Empty BatchKVCache _row_view and extract return empty KVCache cleanly.
    empty_b = BatchKVCache([0, 0])
    v = empty_b._row_view(0)
    assert v.keys is None and v.offset == 0
    ex = empty_b.extract(0)
    assert ex.keys is None and ex.offset == 0

    # RowBatchCache defines is_single_row() and 1-row BatchMSAKVCache snapshots cleanly.
    rb1 = BatchMSAKVCache([MSAKVCache()])
    rb2 = BatchMSAKVCache([MSAKVCache(), MSAKVCache()])
    assert isinstance(rb1, RowBatchCache)
    assert rb1.is_single_row() is True and rb2.is_single_row() is False

    f = follower
    mid = _load(f, kv=64 << 20).model
    (seg,) = _segments(f.pool)
    host = seg.segment
    h_empty = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True, "left_padding": [0]}).meta["handle"]
    ex_rep = f.link.request(Op.CACHE_EXTRACT, model=mid, handle=h_empty, meta={"row": 0})
    assert ex_rep.meta["empty"] is True
    # Inject a 1-row BatchMSAKVCache and snapshot-clone it without "row".
    host.call(lambda: setattr(host.held[h_empty], "caches", [BatchMSAKVCache([MSAKVCache()])]))
    cl_rep = f.link.request(Op.CACHE_CLONE, model=mid, handle=h_empty, meta={"snapshot": True})
    assert cl_rep.meta["handle"] != h_empty


# M13: SegmentHost._drop calls mx.synchronize() before gc.collect() and clear_cache().

def test_segment_host_drop_synchronizes_before_gc_and_clear_cache(monkeypatch):
    from gmlx.cluster import host as host_mod

    order: list = []
    monkeypatch.setattr(host_mod, "_synchronize", lambda: order.append("sync"))
    monkeypatch.setattr(host_mod.gc, "collect", lambda *a, **k: order.append("gc") or 0)
    monkeypatch.setattr(host_mod, "_clear_cache", lambda: order.append("clear"))

    h = object.__new__(host_mod.SegmentHost)
    h.held = {}
    h.priced = set()
    h.model = h.adapter = h._spec_cache = None
    h.live = h.handles = h.cache_bytes = 0
    h.dropped = False
    h._exiting = False
    h._drop()
    assert order == ["sync", "gc", "clear"]
    assert h.dropped is True


# Snapshot LRU rotation works when live plus snapshots reach the handle caps,
# and budget_gb=0 enforces cluster.reserve_gb on eviction, worker reservation
# and snapshot booking.

def test_snapshot_lru_rotation_works_when_live_plus_snaps_hits_handle_cap(
        follower, monkeypatch):
    from gmlx.serve import residency_segment as rseg

    f = follower
    monkeypatch.setattr(host_mod, "MAX_HANDLES_PER_SEGMENT", 3)
    monkeypatch.setattr(host_mod, "MAX_HANDLES_PER_LINK", 3)
    monkeypatch.setattr(rseg, "MAX_PEER_SNAPSHOTS", 3)

    mid, host, live_h = _cache(f, kv=64 << 20, tokens=4, headroom=64 << 20)
    # 1 live + 2 snapshots == 3 handles (equal to segment and link handle caps).
    s1 = f.link.request(Op.CACHE_CLONE, handle=live_h, meta={"snapshot": True}).meta["handle"]
    s2 = f.link.request(Op.CACHE_CLONE, handle=live_h, meta={"snapshot": True}).meta["handle"]
    assert len(host.held) == 3
    # Next snapshot must still succeed by rotating out s1 (oldest snapshot), not E_NO_ROOM.
    s3 = f.link.request(Op.CACHE_CLONE, handle=live_h, meta={"snapshot": True}).meta["handle"]
    assert s3 not in (s1, s2) and s1 not in host.held and s2 in host.held and s3 in host.held
    assert len(host.held) == 3


def test_zero_budget_enforces_cluster_reserve_on_eviction_and_snapshot_booking(monkeypatch):
    from gmlx.cluster import placement
    from gmlx.serve.residency_types import SegmentNoRoom
    from test_residency import GB, make_pool

    _, pool, _ = make_pool(0, {"/idle.gguf": 4, "/seg.gguf": 3})
    pool.cluster_reserve_bytes = 6 * GB
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 12 * GB)
    e_idle = pool.acquire("/idle.gguf", None, "auto")
    pool.release(e_idle)

    # _evict_for_room with budget=0 and extra=reserve (6 GB) must evict the 4 GB
    # idle model so 3 GB incoming + 6 GB reserve <= 12 GB local_room_bytes.
    # _victim_kinds must report an idle image entry under the same fallback so
    # acquire reserves the image worker before taking _build_lock.
    from gmlx.serve.residency_types import IMAGE_KIND

    img = pool._new_entry(("img", "/img.gguf"), "/img.gguf", 4 * GB, None, kind=IMAGE_KIND)
    with pool._lock:
        pool._entries[img.cache_key] = img
        assert IMAGE_KIND in pool._victim_kinds(3 * GB, extra=6 * GB)
        del pool._entries[img.cache_key]
    torn = []
    with pool._lock:
        assert pool._evict_for_room(3 * GB, model_path="/seg.gguf", torn=torn, extra=6 * GB)
    assert torn == [e_idle]

    # book_snapshot with budget=0 and live headroom subtracts cluster_reserve_bytes.
    _, pool2, _ = make_pool(0, {})
    pool2.cluster_reserve_bytes = 6 * GB
    pool2._headroom_fn = lambda: 8 * GB
    seg = pool2._new_entry(("seg", "/s.gguf"), "/s.gguf", 1 * GB, None, kind="segment",
                           segment=object())
    with pool2._lock:
        pool2._entries[seg.cache_key] = seg
    # 8 GB live headroom - 6 GB reserve = 2 GB available -> 3 GB snapshot refused, 2 GB allowed.
    with pytest.raises(SegmentNoRoom, match="live headroom"):
        pool2.book_snapshot(seg, 1, 3 * GB)
    assert pool2.book_snapshot(seg, 2, 2 * GB) == []

    # book_snapshot also deducts reclaimable tables, _building, _drains_hold,
    # _reserved_room_bytes and pending LoRA bookings from head_room and reports
    # head_room in the refusal message.
    from types import SimpleNamespace

    from gmlx.memory import reclaim as cm
    from gmlx.gen import prefill_decay as pd
    from gmlx.stream import table_hold as th

    _, pool3, _ = make_pool(0, {})
    pool3._headroom_fn = lambda: 10 * GB
    seg3 = pool3._new_entry(("seg", "/s3.gguf"), "/s3.gguf", 1 * GB, None, kind="segment",
                            segment=object())
    lora_owner = pool3._new_entry(("img", "/i3.gguf"), "/i3.gguf", 1 * GB, None, kind=IMAGE_KIND)
    lora_owner.lora = SimpleNamespace(held=0, pending=1 * GB)
    with pool3._lock:
        pool3._entries[seg3.cache_key] = seg3
        pool3._entries[lora_owner.cache_key] = lora_owner
        pool3._building = 2 * GB
        pool3._drain_held = 1 * GB
    monkeypatch.setattr(pool3, "_reserved_room_bytes", lambda: 1 * GB)
    monkeypatch.setattr(th, "reclaimable_bytes", lambda *a, **k: 2 * GB)
    # 10 GiB - 2 - 2 - 1 - 1 - 1 = 3 GiB (~3.22 GB), not 10 GiB (~10.74 GB).
    with pytest.raises(SegmentNoRoom, match=rf"in {3 * GB / 1e9:.2f} GB of live headroom"):
        pool3.book_snapshot(seg3, 1, 4 * GB)
    assert pool3.book_snapshot(seg3, 2, 3 * GB) == []

    # When _headroom_fn is None and cap_applies() is True, landed_in_cache() is added.
    _, pool4, _ = make_pool(0, {})
    pool4._headroom_fn = None
    seg4 = pool4._new_entry(("seg", "/s4.gguf"), "/s4.gguf", 1 * GB, None, kind="segment",
                            segment=object())
    with pool4._lock:
        pool4._entries[seg4.cache_key] = seg4
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 1 * GB)
    from gmlx.memory import ceiling as _mc
    monkeypatch.setattr(_mc, "cap_applies", lambda: True)
    monkeypatch.setattr(cm, "landed_in_cache", lambda: 3 * GB)
    monkeypatch.setattr(th, "reclaimable_bytes", lambda *a, **k: 0)
    assert pool4.book_snapshot(seg4, 1, 3 * GB) == []


def test_segment_eviction_and_victim_kinds_include_drains_hold(monkeypatch):
    from types import SimpleNamespace

    from gmlx.serve.residency_types import IMAGE_KIND, SEGMENT_KIND
    from test_residency import GB, make_pool

    # Budget 100 GB, reserve 0, idle image M=40 GB, busy draining segment S1=10 GB,
    # waiting local load _drain_held=30 GB, incoming segment S2=40 GB.
    # Driving real pool.acquire(..., SEGMENT_KIND) must pass _drains_hold() into
    # _worker_for (reserving the image worker on attempt 1) AND evict M so total
    # resident + drain hold stays within 100 GB.
    _, pool, _ = make_pool(100, {"/s2.gguf": 40})
    m_idle = pool._new_entry(("img", "/m.gguf"), "/m.gguf", 40 * GB, None, kind=IMAGE_KIND)
    s1 = pool._new_entry(("seg", "/s1.gguf"), "/s1.gguf", 10 * GB, None, kind=SEGMENT_KIND,
                         segment=object())
    s1.busy = 1
    s1.draining = True
    worker_calls: list[tuple] = []
    real_worker_for = pool._worker_for

    def spy_worker_for(kind, *, incoming=0, force=frozenset(), extra=0):
        worker_calls.append((kind, incoming, force, extra))
        return real_worker_for(kind, incoming=incoming, force=force, extra=extra)

    monkeypatch.setattr(pool, "_worker_for", spy_worker_for)
    monkeypatch.setattr(
        pool, "_build_segment",
        lambda cache_key, model_path, footprint, *, ttl=None, build_spec=None: pool._new_entry(
            cache_key, model_path, footprint, ttl, kind=SEGMENT_KIND,
            segment=SimpleNamespace(
                model=object(), cache_bytes=0, live=0, stopped=False, stop=lambda: None,
            ),
        ),
    )
    with pool._lock:
        pool._entries[m_idle.cache_key] = m_idle
        pool._entries[s1.cache_key] = s1
        pool._drain_held = 30 * GB
        pool._publish()

    seg_spec = SimpleNamespace(footprint=40 * GB, weight_bytes=40 * GB, kv_bytes=0)
    entry = pool.acquire("/s2.gguf", None, SEGMENT_KIND, build_spec=seg_spec)
    try:
        assert worker_calls and worker_calls[0][3] == 30 * GB
        with pool._lock:
            assert m_idle.cache_key not in pool._entries
            assert entry.cache_key in pool._entries
    finally:
        pool.release(entry)


def test_hyv4_top_k_per_row_bounds_shape_and_untrusted_reply_size():
    from types import SimpleNamespace

    from gmlx.cluster import contract, families, hop as hop_mod
    from gmlx.memory import reclaim as cm
    from gmlx.cluster.errors import ClusterProtocolError

    loop = contract.adapter_for("hy_v4")
    trunk = SimpleNamespace(args=SimpleNamespace(index_topk=2))

    class _Row:
        def __init__(self, n: int):
            self._n = n

        def size(self) -> int:
            return self._n

    class _RowBatch:
        def __init__(self, sizes):
            self.rows = [_Row(n) for n in sizes]

        def size(self) -> int:
            return max(r.size() for r in self.rows)

    host = object.__new__(host_mod.SegmentHost)
    host.adapter = loop
    held = SimpleNamespace(caches=[_RowBatch([500, 10])], batch=True)
    hidden = P.Tensor.from_mx(mx.zeros((2, 1, 1, 4), dtype=mx.float16), P.ROLE_HIDDEN)
    ranges = host._carry_ranges(trunk, [hidden], held)
    rng = ranges["top_k"]
    assert rng.row_hi == (501, 11)
    assert rng.shapes == ((2, 1, 1, 2),)

    # Row 1 exceeds its own length (11) even though max length is 501.
    oob = _t([[[[0, 500]]], [[[0, 50]]]])
    assert hop_mod.carry_problem("top_k", oob, rng) is not None
    # Within each row's own bound passes, as does a blank (-1) short row.
    ok = _t([[[[0, 500]]], [[[0, 10]]]])
    assert hop_mod.carry_problem("top_k", ok, rng) is None
    blank_row = _t([[[[0, 500]]], [[[-1, -1]]]])
    assert hop_mod.carry_problem("top_k", blank_row, rng) is None
    # 0D and 1D top_k are rejected by shape check and _picks_by_row raises ClusterProtocolError.
    assert hop_mod.carry_problem("top_k", _t(0), rng) is not None
    assert hop_mod.carry_problem("top_k", _t([0, 1]), rng) is not None
    with pytest.raises(ClusterProtocolError):
        families._picks_by_row(mx.array(0, dtype=mx.int32), 2)

    # Coordinator Hop._outputs refuses poisoned reply.meta["size"] > held + cols
    # and never widens carry_problem bounds from meta["size"].
    closed: list[str] = []
    fake_link = SimpleNamespace(close=lambda why="": closed.append(why), ended=lambda: False)
    hop = object.__new__(hop_mod.Hop)
    hop.link = fake_link
    hop.peer = "beta"
    hop.broken = None
    class _FakeSplit:
        def __init__(self, adapter, owner, hops):
            self.adapter = adapter
            self.owner = owner
            self.hops = hops

    fake_split = _FakeSplit(
        SimpleNamespace(trunk_of=lambda o: o, carry_ranges=loop.carry_ranges),
        trunk,
        (hop,),
    )
    fake_cache = SimpleNamespace(size=lambda: 10)
    h = mx.zeros((1, 1, 1, 4), dtype=mx.float16)
    with cm.bound(fake_split):
        ranges_out = hop._ranges(h, fake_cache, {"size": 10 ** 9})
        assert ranges_out is not None and ranges_out["top_k"].hi == 11
        bad_reply = SimpleNamespace(
            meta={"size": 10 ** 9},
            tensors=[P.Tensor.from_mx(h, P.ROLE_HIDDEN)],
        )
        with pytest.raises(ClusterProtocolError, match="cache size"):
            hop._outputs(bad_reply, h, ("top_k",), fake_cache)
    assert closed


def test_gemma4_merge_carry_rejects_unsolicited_or_modified_keep_last():
    from types import SimpleNamespace

    from gmlx.cluster import contract, hop as hop_mod
    from gmlx.cluster.errors import ClusterProtocolError

    loop = contract.adapter_for("gemma4_text")
    trunk = SimpleNamespace(layers=[object()] * 4)

    # carry_ranges allows only 1 <= keep_last < cols, and rejects any when cols <= 1.
    r4 = loop.carry_ranges(trunk, rows=1, cols=4, keys=4, batch=False)["keep_last"]
    assert hop_mod.carry_problem("keep_last", _t([0]), r4) is not None
    assert hop_mod.carry_problem("keep_last", _t([4]), r4) is not None
    assert hop_mod.carry_problem("keep_last", _t([1]), r4) is None
    assert hop_mod.carry_problem("keep_last", _t([3]), r4) is None
    r1 = loop.carry_ranges(trunk, rows=1, cols=1, keys=1, batch=False)["keep_last"]
    assert hop_mod.carry_problem("keep_last", _t([1]), r1) is not None

    # Unsolicited keep_last raises ClusterProtocolError (closing the link in Split._run).
    with pytest.raises(ClusterProtocolError, match="unsolicited keep_last"):
        loop.merge_carry(trunk, {}, {"keep_last": mx.array([1], mx.int32)}, 2, 4)
    # Non-last segment dropping or altering keep_last raises ClusterProtocolError.
    want = {"keep_last": mx.array([2], mx.int32)}
    with pytest.raises(ClusterProtocolError, match="dropped keep_last"):
        loop.merge_carry(trunk, want, {}, 1, 3)
    with pytest.raises(ClusterProtocolError, match="changed keep_last"):
        loop.merge_carry(trunk, want, {"keep_last": mx.array([1], mx.int32)}, 1, 3)
    # Last segment may drop keep_last (kept_from is None) or echo it unchanged, never alter it.
    assert loop.merge_carry(trunk, want, {}, 2, 4) == {}
    assert "keep_last" in loop.merge_carry(
        trunk, want, {"keep_last": mx.array([2], mx.int32)}, 2, 4)
    with pytest.raises(ClusterProtocolError, match="changed keep_last"):
        loop.merge_carry(trunk, want, {"keep_last": mx.array([3], mx.int32)}, 2, 4)
    # 1D per_layer_inputs echo raises ClusterProtocolError cleanly (no IndexError).
    with pytest.raises(ClusterProtocolError, match="per_layer_inputs"):
        loop.merge_carry(trunk, {}, {"per_layer_inputs": mx.array([1.0], mx.float32)}, 2, 4)


def test_float_bool_and_required_carries_raise_protocol_error(monkeypatch):
    from types import SimpleNamespace

    from gmlx.cluster import contract
    from gmlx.cluster.errors import ClusterProtocolError

    # _KimiK3Loop: 0D or wrong-dtype bank fails merge_carry and _mixer cleanly.
    kimi = contract.adapter_for("kimi_k3")
    monkeypatch.setattr(kimi, "_banked", lambda t, s, e: 1)
    kimi_trunk = SimpleNamespace(
        args=SimpleNamespace(rms_norm_eps=1e-6, attn_res_block_size=1),
        layers=[SimpleNamespace(banked=True)] * 4,
    )
    with pytest.raises(ClusterProtocolError, match="bank"):
        kimi.merge_carry(kimi_trunk, {}, {"bank": mx.array(1.0, mx.float32)}, 1, 2)
    with pytest.raises(ClusterProtocolError, match="bank"):
        kimi.merge_carry(kimi_trunk, {}, {"bank": mx.zeros((1, 1, 1, 4), mx.int32)}, 1, 2)

    # _Gemma4Loop: <4D per_layer_inputs raises ClusterProtocolError instead of IndexError.
    g4 = contract.adapter_for("gemma4_text")
    g4_trunk = SimpleNamespace(
        first_kv_shared_layer_idx=2,
        hidden_size_per_layer_input=4,
        layers=[object()] * 4,
        config=SimpleNamespace(layer_types=["full_attention"] * 4),
    )
    with pytest.raises(ClusterProtocolError, match="per_layer_inputs"):
        g4.layers(g4_trunk, mx.zeros((1, 2, 8)), None, 2, 4, {},
                  {"per_layer_inputs": mx.zeros((1, 2), mx.float32)})

    # _HyV4FlashLoop: engram_live without engram_ids and non-last head_ops rejected.
    hyf = contract.adapter_for("hy_v4_flash")
    hyf_trunk = SimpleNamespace(
        layers=[SimpleNamespace(engram=object(), engram_slot=0)] * 4,
    )
    with pytest.raises(ClusterProtocolError, match="engram_live"):
        hyf.local_aux(hyf_trunk, mx.zeros((1, 2, 1, 8)), None, 1, 3,
                      {"engram_live": mx.ones((1, 2), mx.bool_)})
    with pytest.raises(ClusterProtocolError, match="engram_live"):
        hyf.local_aux(hyf_trunk, mx.zeros((1, 2, 1, 8)), None, 1, 3,
                      {"engram_live": mx.ones((1, 2), mx.float32)})
    with pytest.raises(ClusterProtocolError, match="head_ops"):
        hyf.merge_carry(hyf_trunk, {}, {"head_ops": mx.array(1, mx.int32)}, 1, 3)

    # _DeepseekV4Loop and _DeepseekV41Loop: missing required carries and bad pre_mix.
    ds4 = contract.adapter_for("deepseek_v4")
    ds4_trunk = SimpleNamespace(layers=[object()] * 4)
    with pytest.raises(ClusterProtocolError, match="input_ids"):
        ds4.layers(ds4_trunk, mx.zeros((1, 2, 1, 8)), None, 1, 3, None, {})

    ds41 = contract.adapter_for("deepseek_v41")
    ds41_trunk = SimpleNamespace(layers=[object()] * 4)
    with pytest.raises(ClusterProtocolError, match="pre_mix"):
        ds41.layers(ds41_trunk, mx.zeros((1, 2, 2, 8)), None, 1, 3, {},
                    {"input_ids": mx.zeros((1, 2), mx.int32)})
    with pytest.raises(ClusterProtocolError, match="pre_mix"):
        ds41.layers(ds41_trunk, mx.zeros((1, 2, 2, 8)), None, 1, 3, {},
                    {"input_ids": mx.zeros((1, 2), mx.int32),
                     "pre_mix": mx.zeros((1, 2, 9), mx.float32)})
    with pytest.raises(ClusterProtocolError, match="engram_mask"):
        ds41.layers(ds41_trunk, mx.zeros((1, 2, 2, 8)), None, 1, 3, {},
                    {"input_ids": mx.zeros((1, 2), mx.int32),
                     "pre_mix": mx.zeros((1, 2, 2), mx.float32),
                     "engram_mask": mx.ones((1, 2), mx.float32)})
    with pytest.raises(ClusterProtocolError, match="engram_mask"):
        ds41.layers(ds41_trunk, mx.zeros((1, 2, 2, 8)), None, 1, 3, {},
                    {"input_ids": mx.zeros((1, 2), mx.int32),
                     "pre_mix": mx.zeros((1, 2, 2), mx.float32),
                     "engram_mask": mx.ones((1, 3), mx.bool_)})
    with pytest.raises(ClusterProtocolError, match="omitted pre_mix"):
        ds41.merge_carry(ds41_trunk, {"pre_mix": mx.zeros((1, 2, 2), mx.float32)}, {}, 1, 3)


def test_vlm_check_carried_rejects_omitted_geometry_mrope_and_structural_drift(monkeypatch):
    from gmlx.commands import tool_preflight
    from gmlx.load import rope_scaling as rs

    own = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        "head_dim": 16,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "intermediate_size": 128,
    }
    monkeypatch.setattr(tool_preflight, "_synth_config", lambda path: dict(own))
    monkeypatch.setattr(host_mod, "_own_mrope", lambda path, mt: [24, 20, 20])
    monkeypatch.setattr(rs, "resolve_file", lambda path, ov: rs.from_config(own))

    def good_vlm():
        tc = {**own, "rope_scaling": {"mrope_section": [24, 20, 20]}}
        return {"model_type": "qwen3_vl", "config": {"model_type": "qwen3_vl", "text_config": tc}}

    host_mod._check_carried("/fake.gguf", good_vlm(), None)

    # Omitted rope_theta must be rejected.
    bad_theta = good_vlm()
    del bad_theta["config"]["text_config"]["rope_theta"]
    with pytest.raises(ValueError, match="rope_theta"):
        host_mod._check_carried("/fake.gguf", bad_theta, None)

    # Omitted mrope_section when GGUF declares one must be rejected.
    bad_mrope = good_vlm()
    del bad_mrope["config"]["text_config"]["rope_scaling"]
    with pytest.raises(ValueError, match="mrope_section"):
        host_mod._check_carried("/fake.gguf", bad_mrope, None)

    # Drifted rms_norm_eps and intermediate_size must be rejected.
    bad_eps = good_vlm()
    bad_eps["config"]["text_config"]["rms_norm_eps"] = 1e-5
    with pytest.raises(ValueError, match="rms_norm_eps"):
        host_mod._check_carried("/fake.gguf", bad_eps, None)

    bad_inter = good_vlm()
    bad_inter["config"]["text_config"]["intermediate_size"] = 256
    with pytest.raises(ValueError, match="intermediate_size"):
        host_mod._check_carried("/fake.gguf", bad_inter, None)


# CACHE_MERGE rejects mixed batched + unbatched single-row handles with E_PROTO;
# _copied_bytes sizes pooled ArraysCache without calling _unpool();
# _Ministral3Loop.cut_ok constrains cuts if sliding and full layers are mixed.

def test_merge_rejects_mixed_batch_scalar_copied_bytes_keeps_pool_and_ministral3_cut_ok(
        follower):
    from types import SimpleNamespace

    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.cluster import contract

    f = follower
    mid = _load(f).model
    h_scalar = f.link.request(Op.CACHE_MAKE, model=mid).meta["handle"]
    h_batch = f.link.request(Op.CACHE_MAKE, model=mid, meta={"batch": True, "left_padding": [0]}).meta["handle"]
    e = _refused(f.link, Op.CACHE_MERGE, meta={"handles": [h_batch, h_scalar]})
    assert e.status == Status.E_PROTO

    # Pooled ArraysCache sized by _copied_bytes without calling _unpool().
    ac = ArraysCache(size=2)
    ac._pool = [mx.zeros((4, 8), dtype=mx.float32), mx.zeros((4, 4, 8), dtype=mx.float32)]
    ac._slots = [0, 2]
    ac._pool_cap = 4
    ac.left_padding = mx.zeros((2,), dtype=mx.int32)
    ac.lengths = mx.zeros((2,), dtype=mx.int32)
    want_bytes = (
        2 * 8 * 4 + 2 * 4 * 8 * 4 + ac.left_padding.nbytes + ac.lengths.nbytes
    )
    got_bytes = host_mod._copied_bytes(ac)
    assert got_bytes == want_bytes
    assert ac._slots == [0, 2] and ac._pool is not None

    # _Ministral3Loop.cut_ok allows cuts whose tail [c, n) still holds a layer
    # of layer 0's kind, and rejects cuts whose tail lacks layer 0's kind.
    m3 = contract.adapter_for("ministral3")
    uniform = SimpleNamespace(layers=[None] * 4, layer_types=["full_attention"] * 4)
    assert [c for c in range(1, 4) if m3.cut_ok(uniform, c)] == [1, 2, 3]
    mixed = SimpleNamespace(layers=[None] * 4, layer_types=[
        "full_attention", "sliding_attention", "full_attention", "sliding_attention",
    ])
    assert [c for c in range(1, 4) if m3.cut_ok(mixed, c)] == [1, 2]
    all_tail_sliding = SimpleNamespace(layers=[None] * 4, layer_types=[
        "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    ])
    assert [c for c in range(1, 4) if m3.cut_ok(all_tail_sliding, c)] == []


def test_forward_transient_uses_score_profile_fixed_bytes_rows_and_declaration(
        follower, monkeypatch):
    from types import SimpleNamespace

    from gmlx.gen import prefill_decay as pd

    f = follower
    mid, host, h = _cache(f, kv=0, tokens=4, headroom=500 << 20)
    width = host.dims[0]
    held = host.held[h]

    # DeepSeek-V4 style profile (heads=1, bytes_per_elem=4, depth_divisor=4, no
    # fused_min_step) on a 128-head model at 64k depth, cols=2048: priced at
    # 1 * 2048 * (65536 + 2048) * 4 // 4 = 138.4 MB, NOT 35 GB.
    monkeypatch.setattr(
        host.model, "args", SimpleNamespace(num_attention_heads=128), raising=False
    )
    monkeypatch.setattr(host_mod, "_size", lambda caches: 65536)
    ds4_prof = pd.ScoreTransientProfile(heads=1, bytes_per_elem=4, depth_divisor=4)
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, caches: ds4_prof)
    h_chunk = mx.zeros((1, 2048, width), mx.float16)
    want_ds4 = 2048 * (65536 + 2048) * 4 // 4
    assert host._forward_transient(h_chunk, held) == max(int(h_chunk.nbytes), want_ds4)

    # Profile with fixed_bytes (Qwen4-Exp NAX style) scales with rows.
    fixed_prof = pd.ScoreTransientProfile(
        heads=1, bytes_per_elem=2, depth_divisor=4, fixed_bytes=128 << 20,
    )
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, caches: fixed_prof)
    assert host._forward_transient(h_chunk, held) == 128 << 20
    assert host._forward_transient(mx.zeros((2, 2048, width), mx.float16), held) == 256 << 20

    # Profile with rows cap (DeepSeek-V4.1 style).
    rows_prof = pd.ScoreTransientProfile(
        heads=1, bytes_per_elem=4, depth_divisor=1, rows=512,
    )
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, caches: rows_prof)
    want_rows = 512 * (65536 + 2048) * 4
    assert host._forward_transient(h_chunk, held) == max(int(h_chunk.nbytes), want_rows)

    # Stateless FORWARD (handle == 0, held=None) falls back to transient_declaration
    # only for rows == 1 and when GMLX_PREFILL_SCORE_PROFILE is enabled.
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, caches: None)
    monkeypatch.setattr(
        pd, "transient_declaration",
        lambda model: pd.TransientDeclaration(profile=ds4_prof),
    )
    want_stateless = 2048 * 2048 * 4 // 4
    assert host._forward_transient(h_chunk, None) == max(int(h_chunk.nbytes), want_stateless)
    h_batch2 = mx.zeros((2, 2048, width), mx.float16)
    want_dense2 = 2 * 128 * 2048 * 2048 * 2
    assert host._forward_transient(h_batch2, None) == want_dense2
    monkeypatch.setenv("GMLX_PREFILL_SCORE_PROFILE", "0")
    assert host._forward_transient(h_chunk, None) == 128 * 2048 * 2048 * 2


def test_row_batch_join_and_non_live_promotion_do_not_overprice_against_headroom(follower):
    from gmlx.models.hy_v4.model import BatchHyV4KVCache, HyV4KVCache
    from gmlx.models.minimax_m3 import BatchMSAKVCache, MSAKVCache

    f = follower
    mid, host, h_live = _cache(f, kv=0, tokens=16, headroom=0)

    # H2: Zero-copy RowBatchCache joins (BatchHyV4KVCache, BatchMSAKVCache, and
    # single-row HyV4KVCache / MSAKVCache) incur 0 copy bytes in CACHE_EXTEND
    # and CACHE_MERGE, so joining a large row succeeds even with headroom=0.
    big_k = mx.zeros((1, 1, 256, 64), mx.float16)
    small_k = mx.zeros((1, 1, 4, 64), mx.float16)
    r1 = HyV4KVCache()
    r1.update_and_fetch(big_k, big_k)
    r2 = HyV4KVCache()
    r2.update_and_fetch(small_k, small_k)
    b1 = BatchHyV4KVCache([r1])
    b2 = BatchHyV4KVCache([r2])
    m1 = MSAKVCache()
    m1.update_and_fetch(big_k, big_k)
    m2 = MSAKVCache()
    m2.update_and_fetch(small_k, small_k)
    bm1 = BatchMSAKVCache([m1])
    bm2 = BatchMSAKVCache([m2])

    h_big = host_mod._Held([b1, bm1], batch=True, live=True, nbytes=10 << 20, rows=1)
    h_small = host_mod._Held([b2, bm2], batch=True, live=True, nbytes=1 << 20, rows=1)
    assert host_mod._join_copy_bytes([h_big, h_small], replace_first=True, prefix_lens=False) == 0
    assert host_mod._join_copy_bytes([h_big, h_small], replace_first=False, prefix_lens=False) == 0
    hs_single = [
        host_mod._Held([r1, m1], batch=False, live=True, nbytes=10 << 20, rows=1),
        host_mod._Held([r2, m2], batch=False, live=True, nbytes=1 << 20, rows=1),
    ]
    assert host_mod._join_copy_bytes(hs_single, replace_first=False, prefix_lens=False) == 0
    # Copying BatchKVCache (plain segment caches), HyV4FlashKVCache (which
    # subclasses HyV4KVCache but copies into BatchKVCache), and QSAKVCache when
    # any input has dense_lift=True all price padding growth (non-zero).
    from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache
    from gmlx.models.qwen4_exp.model import QSAKVCache

    assert host_mod._row_join_layer(HyV4FlashKVCache()) is False
    q0 = QSAKVCache()
    q1 = QSAKVCache()
    q1.dense_lift = True
    assert host_mod._join_copy_bytes(
        [
            host_mod._Held([q0], batch=False, live=True, nbytes=4 << 20, rows=1),
            host_mod._Held([q1], batch=False, live=True, nbytes=1 << 20, rows=1),
        ],
        replace_first=False, prefix_lens=False,
    ) == 8 << 20
    assert host_mod._join_copy_bytes(
        [host.held[h_live], host.held[h_live]], replace_first=False, prefix_lens=False
    ) == 2 * host.held[h_live].nbytes

    # M1: Restored non-live prefix clone is already in memory, so headroom covers
    # only incremental growth (not clone.nbytes + growth).
    host.headroom = lambda: 64 << 20
    snap = f.link.request(Op.CACHE_CLONE, handle=h_live, meta={"snapshot": True}).meta["handle"]
    restored = f.link.request(Op.CACHE_CLONE, handle=snap, meta={}).meta["handle"]
    assert host.held[restored].live is False
    clone_bytes = host.held[restored].nbytes
    assert clone_bytes > 0
    # Set headroom to 0 for a zero-allocation reserve promotion (tokens=1 <= held).
    host.spec.kv_bytes = 0
    host.headroom = lambda: 0
    f.link.request(Op.CACHE_RESERVE, handle=restored, meta={"tokens": 1})
    assert host.held[restored].live is True

    restored2 = f.link.request(Op.CACHE_CLONE, handle=snap, meta={}).meta["handle"]
    assert host.held[restored2].live is False
    width = host.dims[0]
    host.spec.kv_rates = ((None, 64.0),)
    # Single-token FORWARD adds 64 bytes; headroom=1024 < clone_bytes must admit it.
    assert clone_bytes > 1024
    host.headroom = lambda: 1024
    step = P.Tensor.from_mx(mx.zeros((1, 1, width), mx.float16), P.ROLE_HIDDEN)
    f.link.request(Op.FORWARD, model=mid, handle=restored2, tensors=[step])
    assert host.held[restored2].live is True

    # CACHE_RESERVE on non-live clone: headroom covers want - clone_bytes (< clone_bytes),
    # admitted; headroom below want - clone_bytes is still refused.
    host.headroom = lambda: 64 << 20
    restored3 = f.link.request(Op.CACHE_CLONE, handle=snap, meta={}).meta["handle"]
    assert host.held[restored3].live is False
    c3 = host.held[restored3].nbytes
    per = _bytes(host, restored3)
    target_tokens = (c3 + 4096) // per + 1
    need_extra = max(0, target_tokens * per - c3)
    assert 0 < need_extra < c3
    host.headroom = lambda: need_extra - 1
    e_short = _refused(f.link, Op.CACHE_RESERVE, handle=restored3, meta={"tokens": target_tokens})
    assert e_short.status == Status.E_NO_ROOM
    host.headroom = lambda: need_extra
    f.link.request(Op.CACHE_RESERVE, handle=restored3, meta={"tokens": target_tokens})
    assert host.held[restored3].live is True

    # M3 (follower): _grow_for catches 256-token KVCache step boundary crossings.
    host.spec.kv_rates = ((None, 64.0),)
    at_edge = host_mod._Held([type("C", (), {"size": lambda self: 256})()], nbytes=16384, rows=1)
    assert host._grow_for(at_edge, 1) == 256 * 64


def test_kept_segment_reuses_and_updates_kv_bytes_and_skips_redundant_forward_walks(
        follower, monkeypatch):
    f = follower
    rep1 = _load(f, kv=1 << 20)
    mid = rep1.model
    (seg,) = _segments(f.pool)
    host = seg.segment
    w = host.spec.weight_bytes
    assert rep1.meta["kv_bytes"] == 1 << 20
    assert seg.footprint == w

    # M4: Re-LOAD on the same link with a larger kv_bytes grows spec.kv_bytes
    # while keeping entry.footprint at weight_bytes (A2).
    rep2 = _load(f, kv=4 << 20)
    assert rep2.model == mid and rep2.meta["kv_bytes"] == 4 << 20
    assert host.spec.kv_bytes == 4 << 20 and seg.footprint == w

    # Shrinking on an unshared link updates spec.kv_bytes down.
    rep3 = _load(f, kv=2 << 20)
    assert rep3.model == mid and rep3.meta["kv_bytes"] == 2 << 20
    assert host.spec.kv_bytes == 2 << 20 and seg.footprint == w

    # Growing estimated kv_bytes past pool budget is allowed when weights fit (A2).
    with f.pool._lock:
        saved_budget = f.pool._budget
        f.pool._budget = w + (3 << 20)
    try:
        rep_over = _load(f, kv=8 << 20)
        assert rep_over.model == mid and rep_over.meta["kv_bytes"] == 8 << 20
        assert host.spec.kv_bytes == 8 << 20 and seg.footprint == w
        rep_reset = _load(f, kv=2 << 20)
        assert rep_reset.model == mid and host.spec.kv_bytes == 2 << 20
    finally:
        with f.pool._lock:
            f.pool._budget = saved_budget

    # Path B: Kept idle segment reused across a new link also updates kv_bytes
    # (growing on larger LOAD, and keeping max(old, new) when shared across links).
    link2 = f.a.link_to(f.b)
    try:
        rep_shared = link2.request(Op.LOAD, meta={
            "identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
            "kv_bytes": 1 << 20,
        })
        # Shared with f.link (2 MB): must keep max(2 MB, 1 MB) = 2 MB.
        assert rep_shared.meta["kv_bytes"] == 2 << 20
        assert host.spec.kv_bytes == 2 << 20
    finally:
        link2.bye()
    f.link.bye()
    f.b.settle()
    link3 = f.a.link_to(f.b)
    try:
        rep_reused = link3.request(Op.LOAD, meta={
            "identity": f.ident, "file": "tiny.gguf", "start": 2, "end": 4,
            "kv_bytes": 6 << 20,
        })
        assert rep_reused.meta["kv_bytes"] == 6 << 20
        assert host.spec.kv_bytes == 6 << 20 and seg.footprint == w
        # L6 & L7: Plain Llama FORWARD skips _row_sizes (empty carry_roles) and walks
        # _nbytes only once per successful FORWARD.
        h = link3.request(Op.CACHE_MAKE, model=rep_reused.model).meta["handle"]
        row_size_calls = [0]
        nbytes_calls = [0]
        real_row_sizes = host_mod._row_sizes
        real_nbytes = host_mod._nbytes
        monkeypatch.setattr(
            host_mod, "_row_sizes",
            lambda *a, **k: row_size_calls.__setitem__(0, row_size_calls[0] + 1) or real_row_sizes(*a, **k),
        )
        monkeypatch.setattr(
            host_mod, "_nbytes",
            lambda *a, **k: nbytes_calls.__setitem__(0, nbytes_calls[0] + 1) or real_nbytes(*a, **k),
        )
        step = P.Tensor.from_mx(mx.zeros((1, 1, host.dims[0]), mx.float16), P.ROLE_HIDDEN)
        link3.request(Op.FORWARD, model=rep_reused.model, handle=h, tensors=[step])
        assert row_size_calls == [0]
        assert nbytes_calls == [1]
    finally:
        link3.bye()

    # segment_kv_bytes evicts idle IMAGE_KIND models (not LoRA-strict), books
    # _building across _gate, and enforces cluster.reserve_gb under budget=0.
    from types import SimpleNamespace

    from gmlx.cluster import placement
    from gmlx.serve.residency_types import IMAGE_KIND, SEGMENT_KIND
    from test_residency import GB, make_pool

    _, p2, _ = make_pool(50, {})
    img = p2._new_entry(("img", "/img.gguf"), "/img.gguf", 30 * GB, None, kind=IMAGE_KIND)
    seg_h = SimpleNamespace(spec=SimpleNamespace(weight_bytes=10 * GB, kv_bytes=5 * GB),
                            cache_bytes=0, live=0, stopped=False, stop=lambda: None)
    seg2 = p2._new_entry(
        ("/s.gguf", None, SEGMENT_KIND, 0, 2, "fp16"), "/s.gguf", 15 * GB, None,
        kind=SEGMENT_KIND, segment=seg_h,
    )
    with p2._lock:
        p2._entries[img.cache_key] = img
        p2._entries[seg2.cache_key] = seg2
        p2._publish()
    seen_building: list[int] = []
    real_gate = p2._gate

    def spy_gate(nbytes, path):
        seen_building.append(p2._building)
        return real_gate(nbytes, path)

    monkeypatch.setattr(p2, "_gate", spy_gate)
    # Updating estimated kv_bytes never gates or evicts resident models (A2).
    p2.segment_kv_bytes(seg2, 25 * GB)
    assert seen_building == []
    assert p2._building == 0
    assert seg_h.spec.kv_bytes == 25 * GB and seg2.footprint == 10 * GB
    with p2._lock:
        assert img.cache_key in p2._entries

    # Under budget=0 with cluster.reserve_gb=10 GB and local_room=50 GB,
    # updating kv_bytes still does not evict resident models on an estimate.
    img2 = p2._new_entry(("img", "/img2.gguf"), "/img2.gguf", 10 * GB, None, kind=IMAGE_KIND)
    with p2._lock:
        p2._budget = 0
        p2._entries[img2.cache_key] = img2
        p2._publish()
    monkeypatch.setattr(p2, "_segment_reserve", lambda: 10 * GB)
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 50 * GB)
    p2.segment_kv_bytes(seg2, 30 * GB)
    assert seg_h.spec.kv_bytes == 30 * GB and seg2.footprint == 10 * GB
    with p2._lock:
        assert img2.cache_key in p2._entries


def test_concurrent_attaching_loads_cannot_shrink_segment_kv_bytes():
    """Two concurrent LOADs attaching to a kept idle segment (links == 0) must
    treat the segment as shared inside segment_kv_bytes so neither shrinks
    spec.kv_bytes under the other."""
    from types import SimpleNamespace

    from gmlx.serve.residency_types import SEGMENT_KIND
    from test_residency import GB, make_pool

    _, pool, _ = make_pool(64, {})
    seg_h = SimpleNamespace(
        spec=SimpleNamespace(weight_bytes=4 * GB, kv_bytes=2 * GB),
        cache_bytes=0, live=0, links=0, stopped=False, stop=lambda: None,
    )
    entry = pool._new_entry(
        ("/shared.gguf", None, SEGMENT_KIND, 0, 2, "fp16"), "/shared.gguf", 6 * GB,
        None, kind=SEGMENT_KIND, segment=seg_h,
    )
    with pool._lock:
        pool._entries[entry.cache_key] = entry
        pool._publish()

    # Single unshared attach on idle segment (attaching == 1, links == 0) may shrink.
    with pool.segment_attaching(entry):
        pool.segment_kv_bytes(entry, 1 * GB)
    assert seg_h.spec.kv_bytes == 1 * GB and entry.attaching == 0

    # Concurrent attaching links (attaching == 2, links == 0): link A grows to
    # 10 GB, link B asks for 1 GB and must not shrink under link A.
    with pool.segment_attaching(entry):
        with pool.segment_attaching(entry):
            assert entry.attaching == 2
            pool.segment_kv_bytes(entry, 10 * GB)
            pool.segment_kv_bytes(entry, 1 * GB)
            assert seg_h.spec.kv_bytes == 10 * GB
            assert entry.footprint == 4 * GB
    assert entry.attaching == 0


def test_cache_extend_and_merge_refuse_non_live_non_snapshot_clones(follower):
    """A non-live copy (snapshot=False, reserve=None) lives in snapshot_room
    with live=False and must be refused as a CACHE_EXTEND source or CACHE_MERGE
    input so row caches cannot alias between live and non-live handles."""
    f = follower
    rep = _load(f)
    h_live = f.link.request(Op.CACHE_MAKE, model=rep.model).meta["handle"]
    h_dst = f.link.request(Op.CACHE_MAKE, model=rep.model,
                           meta={"batch": True, "left_padding": [0]}).meta["handle"]
    (entry,) = _segments(f.pool)
    _fill(entry, h_live, tokens=8)
    _fill(entry, h_dst, rows=1, tokens=8)
    snap = f.link.request(Op.CACHE_CLONE, handle=h_live,
                          meta={"snapshot": True}).meta["handle"]
    non_live = f.link.request(Op.CACHE_CLONE, handle=snap,
                              meta={"snapshot": False}).meta["handle"]
    assert entry.segment.call(lambda: not entry.segment.held[non_live].live
                              and not entry.segment.held[non_live].snapshot)
    with pytest.raises(ClusterRemoteError) as e_ext:
        f.link.request(Op.CACHE_EXTEND, model=rep.model,
                       meta={"handles": [h_dst, non_live]})
    assert e_ext.value.status == Status.E_REFUSED
    with pytest.raises(ClusterRemoteError) as e_mrg:
        f.link.request(Op.CACHE_MERGE, model=rep.model,
                       meta={"handles": [h_live, non_live]})
    assert e_mrg.value.status == Status.E_REFUSED


def test_segment_enforces_drain_hold_when_budget_and_reserve_are_zero(monkeypatch):
    """When both budget_gb and reserve_gb are 0, an active _drain_held must
    still engage the local_room_bytes() fallback so incoming segments evict
    idle models or get refused instead of bypassing the drain reservation."""
    from types import SimpleNamespace

    from gmlx.cluster import placement
    from gmlx.serve.residency import SegmentNoRoom
    from gmlx.serve.residency_types import IMAGE_KIND, SEGMENT_KIND
    from test_residency import GB, make_pool

    _, pool, _ = make_pool(0, {})
    monkeypatch.setattr(pool, "_segment_reserve", lambda: 0)
    monkeypatch.setattr(placement, "local_room_bytes", lambda: 50 * GB)
    monkeypatch.setattr(
        pool, "_build_segment",
        lambda cache_key, model_path, footprint, *, ttl=None, build_spec=None: pool._new_entry(
            cache_key, model_path, footprint, ttl, kind=SEGMENT_KIND,
            segment=SimpleNamespace(
                model=object(), cache_bytes=0, live=0, stopped=False, stop=lambda: None,
            ),
        ),
    )
    img = pool._new_entry(("img", "/m.gguf"), "/m.gguf", 25 * GB, None, kind=IMAGE_KIND)
    with pool._lock:
        pool._entries[img.cache_key] = img
        pool._drain_held = 30 * GB
        pool._publish()

    # 25 GB idle image + 20 GB segment + 30 GB drain hold > 50 GB local_room:
    # must evict the idle image so 20 + 30 <= 50 fits.
    spec_ok = SimpleNamespace(footprint=20 * GB, weight_bytes=20 * GB, kv_bytes=0)
    got = pool.acquire("/s1.gguf", None, SEGMENT_KIND, build_spec=spec_ok)
    try:
        with pool._lock:
            assert img.cache_key not in pool._entries
            assert got.cache_key in pool._entries
    finally:
        pool.release(got)

    # A 25 GB segment beside 30 GB drain hold (55 > 50) must be refused even
    # after evicting the 20 GB idle segment.
    spec_big = SimpleNamespace(footprint=25 * GB, weight_bytes=25 * GB, kv_bytes=0)
    with pytest.raises(SegmentNoRoom):
        pool.acquire("/s2.gguf", None, SEGMENT_KIND, build_spec=spec_big)


def test_hop_ranges_enforces_per_row_bounds_and_missing_carries_fail_protocol():
    """Hop._outputs forwards per-row bounds to carry_ranges, and missing
    required family carries raise ClusterProtocolError instead of skipping."""
    from types import SimpleNamespace

    from gmlx.cluster import contract, hop as hop_mod
    from gmlx.memory import reclaim as cm
    from gmlx.cluster.errors import ClusterProtocolError

    # 1. Hop._outputs enforces per-row bounds on HyV4 top_k replies.
    loop = contract.adapter_for("hy_v4")
    trunk = SimpleNamespace(args=SimpleNamespace(index_topk=2))
    closed: list[str] = []
    hop = object.__new__(hop_mod.Hop)
    hop.link = SimpleNamespace(close=lambda why="": closed.append(why), ended=lambda: False)
    hop.peer = "beta"
    hop.broken = None
    class _FakeSplit:
        def __init__(self, adapter, owner, hops):
            self.adapter = adapter
            self.owner = owner
            self.hops = hops

    fake_split = _FakeSplit(
        SimpleNamespace(trunk_of=lambda o: o, carry_ranges=loop.carry_ranges),
        trunk,
        (hop,),
    )
    h = mx.zeros((2, 1, 1, 4), dtype=mx.float16)
    hidden = P.Tensor.from_mx(h, P.ROLE_HIDDEN)
    oob = P.Tensor.from_mx(mx.array([[[[0, 100]]], [[[0, 20]]]], dtype=mx.int32), P.ROLE_CARRY)
    rep = P.Frame(op=Op.FORWARD | P.REPLY, seq=1, tensors=[hidden, oob], meta={"size": 100})
    with cm.bound(fake_split):
        # Row 1 length is 11; index 20 exceeds row 1's bound even though max is 101.
        with pytest.raises(ClusterProtocolError, match="out of range"):
            hop._outputs(rep, h, ("top_k",), cache=SimpleNamespace(size=lambda: 100),
                         row_keys=(101, 11))
    assert closed

    # 2. Gemma 4 allows omitted per_layer_inputs (valid for inputs_embeds with
    # inputs=None and per_layer_inputs=None), while rejecting malformed shapes.
    g4 = contract.adapter_for("gemma4_text")
    seen_pli: list = []

    def _g4_layer(x, _mask, _cache, per_layer_input=None, shared_kv=None,
                  offset=None, window=None, **_kw):
        seen_pli.append(per_layer_input)
        return x, shared_kv, offset

    g4_trunk = SimpleNamespace(
        hidden_size_per_layer_input=16,
        first_kv_shared_layer_idx=1,
        window_size=None,
        config=SimpleNamespace(layer_types=["full_attention"]),
        layers=[_g4_layer],
        previous_kvs=[None],
    )
    h_g4 = mx.zeros((1, 2, 8), dtype=mx.float16)
    g4.layers(g4_trunk, h_g4, None, 0, 1, {"full_attention": None}, {})
    assert seen_pli == [None]
    with pytest.raises(ClusterProtocolError, match="per_layer_inputs"):
        g4.layers(g4_trunk, h_g4, None, 0, 1, {"full_attention": None},
                  {"per_layer_inputs": mx.zeros((1, 2, 1, 8), dtype=mx.float16)})

    # 3. Missing HY4-Flash engram_ids/engram_live and rows_at raise ClusterProtocolError.
    hyf = contract.adapter_for("hy_v4_flash")
    hyf_trunk = SimpleNamespace(
        layers=[SimpleNamespace(engram=object(), engram_slot=0)],
        engram_embed=object(),
    )
    with pytest.raises(ClusterProtocolError, match="engram_ids"):
        hyf.local_aux(hyf_trunk, mx.zeros((1, 2, 1, 8), dtype=mx.float16), None, 0, 1, {})

    from gmlx.cache import kv_cache as kc
    from gmlx.models.hy_v4_flash import model as hyf_mod

    rot = kc.BatchRotatingKVCache(8, [0, 0])
    hyf_trunk2 = hyf_mod.HyV4FlashModel.__new__(hyf_mod.HyV4FlashModel)
    hyf_trunk2["layers"] = [SimpleNamespace(engram=None)]
    with pytest.raises(ClusterProtocolError, match="rows_at"):
        hyf.layers(hyf_trunk2, mx.zeros((2, 1, 1, 8), dtype=mx.float16), [rot], 0, 1, None, {})

    # 4. Missing DeepSeek-V4.1 engram_ids raises ClusterProtocolError when
    # engram_hash is present, and is allowed when engram_hash is None
    # (engram_token_map=None).
    dsv41 = contract.adapter_for("deepseek_v41")
    dsv_trunk = SimpleNamespace(
        layers=[SimpleNamespace(engram=SimpleNamespace(embed=object()), engram_slot=0)],
        engram_embed=None,
        engram_hash=object(),
    )
    with pytest.raises(ClusterProtocolError, match="engram_ids"):
        dsv41.layers(
            dsv_trunk, mx.zeros((1, 2, 4, 8), dtype=mx.float16), None, 0, 1,
            {"mask": None, "offset": 0},
            {"input_ids": mx.zeros((1, 2), dtype=mx.int32),
             "pre_mix": mx.zeros((1, 2, 4), dtype=mx.float32)},
        )

    from gmlx.models.deepseek_v41 import model as dsv_mod

    dsv_no_hash = dsv_mod.DeepseekV41Model.__new__(dsv_mod.DeepseekV41Model)
    dsv_called: list[bool] = []

    class _DsvLayer:
        engram = SimpleNamespace(embed=object())
        engram_slot = 0
        attn_hc = SimpleNamespace(m1_fused_ok=lambda _h: False, wide_fused_ok=lambda _h: False)

        def __call__(self, h, pre_mix, *_a, **_kw):
            dsv_called.append(True)
            return h, pre_mix

    dsv_no_hash["layers"] = [_DsvLayer()]
    dsv_no_hash.engram_embed = None
    dsv_no_hash.engram_hash = None
    dsv41.layers(
        dsv_no_hash, mx.zeros((1, 2, 4, 8), dtype=mx.float16), None, 0, 1,
        {"mask": None, "offset": 0},
        {"input_ids": mx.zeros((1, 2), dtype=mx.int32),
         "pre_mix": mx.zeros((1, 2, 4), dtype=mx.float32)},
    )
    assert dsv_called == [True]


def test_host_admit_promote_live_before_layers_reply_meta_grid_copied_bytes_and_variant():
    """Verify host.py Medium fixes: _admit negative headroom on promote,
    held.live set before layers() mutation, _reply_meta handle prioritization
    past MAX_EVICTED_PER_REPLY, grid_capacity growth, side-effect-free
    _copied_bytes, and _variant distinguishing tables=None vs ''."""
    from types import SimpleNamespace

    from gmlx.cache import kv_cache as kc
    from gmlx.cache.kv_append import grid_capacity, mark_ring_own, ring_owned, seal_ring_own
    from gmlx.cluster import host as hm
    from gmlx.memory import reclaim as cm
    from gmlx.cluster.host import Hosting, SegmentHost, _Held, _Link, _copied_bytes, _variant

    # 1. _admit refuses promote past kv_bytes when live headroom is negative.
    h = object.__new__(SegmentHost)
    h.spec = SimpleNamespace(start=0, end=2, kv_bytes=100, kv_rates=[(None, 1024)])
    h.live_bytes = 90
    h.cache_bytes = 200
    h.headroom = lambda: -10
    with pytest.raises(hm.SegmentOpError) as err:
        h._admit(0, "a FORWARD", promote=50)
    assert err.value.status == Status.E_NO_ROOM

    # 2. _forward marks held.live = True before layers() runs so a mid-forward
    # exception cannot leave a partially mutated cache marked live=False.
    held = _Held([kc.KVCache()], live=False, rows=1)
    h2 = object.__new__(SegmentHost)
    h2.spec = SimpleNamespace(start=0, end=1, kv_bytes=1 << 30, kv_rates=None)
    h2.model = object()
    h2.dims = (8, None)
    h2.kv_width = 8
    h2.live_bytes = 0
    h2.cache_bytes = 0
    h2.headroom = lambda: 1 << 30
    h2._forward_transient = lambda _h, _held: 0
    h2._cluster_spec = lambda _t: SimpleNamespace(hidden_rank=3, carry_roles=())
    h2.held = {1: held}

    def boom_layers(*_a, **_kw):
        assert held.live is True
        raise RuntimeError("mid-forward boom")

    h2.adapter = SimpleNamespace(
        trunk_of=lambda m: m,
        local_aux=lambda *a, **k: None,
        layers=boom_layers,
    )
    step = P.Tensor.from_mx(mx.zeros((1, 1, 8), dtype=mx.float16), P.ROLE_HIDDEN)
    with pytest.raises(RuntimeError, match="mid-forward boom"):
        h2._forward(1, [step], 0)
    assert held.live is True

    # 3. _reply_meta prioritizes the newly created handle past MAX_EVICTED_PER_REPLY.
    hosting = object.__new__(Hosting)
    hosting._lock = threading.Lock()
    s = object()
    link_state = _Link()
    new_h = 99999
    link_state.evicted = list(range(1, hm.MAX_EVICTED_PER_REPLY + 50)) + [new_h]
    hosting._links = {s: link_state}
    rep = P.Frame(op=Op.CACHE_CLONE | P.REPLY, seq=1, meta={"handle": new_h})
    extra = hosting._reply_meta(s, rep)
    assert len(extra["evicted"]) == hm.MAX_EVICTED_PER_REPLY
    assert extra["evicted"][0] == new_h

    # 4. _grow_for and split_admission._peer_span use kv_append.grid_capacity.
    kv_at_3840 = SimpleNamespace(size=lambda: 3840)
    held_3840 = _Held([kv_at_3840], live=True, rows=1, nbytes=100)
    want_delta = grid_capacity(3841, 256) - grid_capacity(3840, 256)
    assert want_delta > 256  # grid step widens above 2048
    assert h._grow_for(held_3840, 1) == want_delta * 1024

    class _CostSplit:
        closed = False

        @staticmethod
        def peer_kv_costs():
            return [("beta", [(None, 1024.0)], 0.0, 1 << 40)]

        @staticmethod
        def peer_shares():
            return []

    split = _CostSplit()
    model = SimpleNamespace(_gmlx_split=split)
    _, best = cm.split_admission(model, 0, 0, 1 << 40, width=1, tokens=3841, live_rows=0)
    assert best is not None and best[3] == pytest.approx(grid_capacity(3841, 256) * 1024.0)

    # 5. _copied_bytes does not call extract(0), prefix_cache_snapshot(), or
    # dequantize_for_apc(), and preserves RotatingKVCache ring ownership.
    rot = kc.RotatingKVCache(32)
    rot.update_and_fetch(mx.zeros((1, 2, 16, 8), dtype=mx.float16),
                         mx.zeros((1, 2, 16, 8), dtype=mx.float16))
    mark_ring_own(rot)
    seal_ring_own(rot, mx.zeros((1,), dtype=mx.float32))
    assert ring_owned(rot, rot.keys, rot.values)
    assert _copied_bytes(rot) == rot.keys.nbytes + rot.values.nbytes
    assert ring_owned(rot, rot.keys, rot.values)

    bk = kc.BatchKVCache([2])
    bk.update_and_fetch(mx.zeros((1, 2, 10, 8), dtype=mx.float16),
                        mx.zeros((1, 2, 10, 8), dtype=mx.float16))
    orig_extract = bk.extract
    bk.extract = lambda _i: (_ for _ in ()).throw(AssertionError("extract called"))
    assert _copied_bytes(bk) == orig_extract(0).keys.nbytes + orig_extract(0).values.nbytes

    # 6. _variant distinguishes tables=None from tables="".
    assert _variant(None, None, None) is None
    assert _variant(None, None, "") is not None
    assert _variant(None, None, "") != _variant(None, None, "memory")


def test_copied_bytes_pooled_size4_subclasses_local_aux_live_pairing_overflow_ledger_bench_and_apc(
        tmp_path, monkeypatch):
    """Verify follow-up fixes: _copied_bytes pooled ArraysCache(size=4) extra
    slots and subclass guards, held.live after local_aux, pairing 10**400
    OverflowError handling, ledger _csv_cell / fdopen safety, bench shared wait
    deadline, and disk-APC flushing pending local writes while skipping
    save_exact_cache for remote stand-ins."""
    import json
    import os
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.apc import APCManager
    from gmlx.cache import kv_cache as kc
    from gmlx.cluster import bench as B, ledger as L, pairing as pair_mod
    from gmlx.cluster.host import SegmentHost, _Held, _copied_bytes

    # 1. _copied_bytes includes unpooled tail slots on pooled ArraysCache(size=4)
    # and returns None for subclasses overriding extract / prefix_cache_snapshot.
    ac4 = kc.ArraysCache(size=4, left_padding=[0])
    ac4[0] = mx.zeros((1, 4, 8), dtype=mx.float16)
    ac4[1] = mx.zeros((1, 4, 8), dtype=mx.float16)
    extra2 = mx.zeros((1, 2, 8), dtype=mx.float16)
    extra3 = mx.zeros((1, 3, 8), dtype=mx.float16)
    ac4.cache[2] = extra2
    ac4.cache[3] = extra3
    ac4._pool = [mx.zeros((4, 4, 8), dtype=mx.float16),
                 mx.zeros((4, 4, 8), dtype=mx.float16)]
    ac4._slots = [0]
    expected_ac4 = (2 * (4 * 8 * 2) + extra2.nbytes + extra3.nbytes
                    + ac4.left_padding.nbytes)
    assert _copied_bytes(ac4) == expected_ac4

    class _SubKV(kc.KVCache):
        def prefix_cache_snapshot(self):
            return super().prefix_cache_snapshot()

    sub_kv = _SubKV()
    assert _copied_bytes(sub_kv) is None

    class _SubBatchKV(kc.BatchKVCache):
        def extract(self, idx):
            return super().extract(idx)

    sub_bk = _SubBatchKV([0])
    sub_bk.update_and_fetch(mx.zeros((1, 2, 4, 8), dtype=mx.float16),
                            mx.zeros((1, 2, 4, 8), dtype=mx.float16))
    assert _copied_bytes(sub_bk) is None

    # 2. _forward leaves held.live False if local_aux raises before layers().
    held = _Held([kc.KVCache()], live=False, rows=1)
    h = object.__new__(SegmentHost)
    h.spec = SimpleNamespace(start=0, end=1, kv_bytes=1 << 30, kv_rates=None)
    h.model = object()
    h.dims = (8, None)
    h.kv_width = 8
    h.live_bytes = 0
    h.cache_bytes = 0
    h.headroom = lambda: 1 << 30
    h._forward_transient = lambda _h, _held: 0
    h._cluster_spec = lambda _t: SimpleNamespace(hidden_rank=3, carry_roles=())
    h.held = {1: held}
    h.adapter = SimpleNamespace(
        trunk_of=lambda m: m,
        local_aux=lambda *a, **k: (_ for _ in ()).throw(ValueError("bad aux")),
        layers=lambda *a, **k: (_ for _ in ()).throw(AssertionError("layers ran")),
    )
    step = P.Tensor.from_mx(mx.zeros((1, 1, 8), dtype=mx.float16), P.ROLE_HIDDEN)
    with pytest.raises(ValueError, match="bad aux"):
        h._forward(1, [step], 0)
    assert held.live is False

    # 3. pairing.py rejects huge JSON integers (10**400) without OverflowError.
    home = pair_mod.ClusterHome(tmp_path / "pair_overflow")
    with pytest.raises(pair_mod.PairingError, match="invalid field types"):
        home._parse_peers({"peers": [{
            "node_id": "a" * 32, "name": "beta", "key": "0" * 64,
            "paired_at": 10**400,
        }]})
    hold_p = home.port_hold_file(9123)
    hold_p.parent.mkdir(parents=True, exist_ok=True)
    hold_p.write_text(json.dumps({"port": 9123, "pid": os.getpid(), "expires": 10**400}))
    assert home.pairing_holds(9123) is None
    assert pair_mod._pending_doc({"key": "a" * 64, "expires": 10**400}) is None
    assert pair_mod._pending_doc({"key": "a" * 64, "expires": 1.0,
                                  "claimed": 10**400}) is None

    # 4. ledger._csv_cell quotes leading space/newline formulas, keeps plain -42.
    assert L._csv_cell(" =CMD()") == "' =CMD()"
    assert L._csv_cell("\n=CMD()") == "'\n=CMD()"
    assert L._csv_cell("-cmd") == "'-cmd"
    assert L._csv_cell("-42") == "-42"
    assert L._csv_cell(" -42") == "' -42"

    # 5. bench.run_arm shares one deadline across initial send and post-settle re-confirm.
    seen_deadlines: list = []

    class _SpyPinner(B._Pinner):
        def send(self, pin, extra=None, *, deadline=None):
            seen_deadlines.append(deadline)
            if len(seen_deadlines) == 1:
                self.unsure = True
                self.sent_state = B._pin_state(pin, extra)
                raise B.BenchError("lost reply")
            return {"pin": pin, "busy": False}

        def settle(self):
            self.unsure = False
            self.last_state = self.sent_state
            return None

    fake_api = SimpleNamespace(
        complete=lambda *a, **k: {"ttft_s": 0.01, "prompt_tokens": 4,
                                  "completion_tokens": 2, "prefill_tok_s": 100.0,
                                  "decode_tok_s": 50.0},
        get=lambda path: {"seq": 1, "entries": []} if "ledger" in path else {},
    )
    pinner = _SpyPinner(fake_api, "m", None, wait=15.0, say=lambda _s: None)
    arm = B.Arm("cut2", nodes=("alpha", "beta"), cuts=(2,), prompt_tokens=16)
    B.run_arm(fake_api, "m", "m.gguf", arm, max_tokens=2, repeat=1, pinner=pinner)
    assert len(seen_deadlines) == 2
    assert seen_deadlines[0] is not None and seen_deadlines[0] == seen_deadlines[1]

    # 6. APCManager.store_exact_cache still flushes pending local disk writes
    # before headroom checks, while skipping save_exact_cache for remote caches.
    flushed: list[bool] = []
    saved: list[bool] = []
    mgr = APCManager(num_blocks=0)
    mgr._exact_cache_max = 0
    mgr.exact_cache_min_tokens = 1
    mgr.disk = SimpleNamespace(
        flush=lambda: flushed.append(True),
        save_exact_cache=lambda *a, **k: saved.append(True) or True,
    )
    remote = SimpleNamespace(cluster_remote=True, nbytes=1024)
    assert mgr.store_exact_cache([1, 2, 3], [remote]) is False
    assert flushed == [True]
    assert saved == []


def test_cluster_startup_rollback_and_splits_closed_fences(monkeypatch):
    from types import SimpleNamespace

    from gmlx.memory.policy import LoadDeferred
    from gmlx.serve.patches import cluster as pc
    from test_residency import GB, make_pool

    _, pool, _ = make_pool(100, {"/m.gguf": 10})
    monkeypatch.setattr(
        pc, "_bind",
        lambda _node, _retry: (_ for _ in ()).throw(RuntimeError("bind boom")),
    )
    cfg = SimpleNamespace(
        cluster=SimpleNamespace(
            enabled=True, name="alpha", port=0, bind="loopback", transport="tcp",
            discover=False, coordinate="auto", reserve_gb=0.0,
            push_reserve_gb=0.0, push_dir=None, drain_wait_s=5.0,
            timeout_s=5.0, forward_timeout_s=5.0, load_queue_timeout_s=5.0,
            load_timeout_s=5.0,
        ),
        model_dirs=[],
    )
    with pytest.raises(RuntimeError, match="bind boom"):
        pc.start_cluster(cfg, pool, addresses=("127.0.0.1",), live=False)
    assert pool._splits_closed is False

    # _splits_closed blocks prep.splits.make inside pool.acquire.
    made: list[bool] = []
    prep = SimpleNamespace(
        policy="always", tried=False, ready=False, yielded=None,
        offer_room=0,
        splits=SimpleNamespace(make=lambda *_a, **_k: made.append(True)),
        close=lambda: None,
    )
    monkeypatch.setattr(pool, "_prepare_split", lambda *_a, **_k: prep)
    with pool._lock:
        pool._splits_closed = True
    with pytest.raises(LoadDeferred, match="shutting down"):
        pool.acquire("/m.gguf", None, "auto")
    assert made == []
    assert pool._building == 0

    # ServeNode.listening() acquires pool._lock when resetting _splits_closed.
    class _SpyLock:
        def __init__(self):
            self.depth = 0
            self.seen_held = False

        def __enter__(self):
            self.depth += 1
            return self

        def __exit__(self, *_a):
            self.depth -= 1

    spy_lock = _SpyLock()

    class _LockPool:
        def __init__(self):
            self._lock = spy_lock
            self._splits_closed_val = True
            self.splits = None
            self.drain_wait_s = 0.0

        @property
        def _splits_closed(self):
            return self._splits_closed_val

        @_splits_closed.setter
        def _splits_closed(self, v):
            if v is False:
                spy_lock.seen_held = spy_lock.depth > 0
            self._splits_closed_val = v

    lp = _LockPool()
    node = pc.ServeNode(
        SimpleNamespace(
            port=9000, addresses=("127.0.0.1",), stop=lambda **_k: None,
        ),
        SimpleNamespace(close=lambda **_k: None),
        pool=lp, home=SimpleNamespace(node_id=lambda: "n1"),
        ccfg=cfg.cluster, name="alpha",
    )
    node.listening()
    assert spy_lock.seen_held is True
    assert lp._splits_closed is False
    assert pool._budget == 100 * GB


def test_payload_lease_reserves_concurrent_room_and_releases():
    import gc
    import io

    from gmlx.cluster import protocol, transport

    need = protocol.ROOM_FREE_MAX + 1024
    raw_hdr = protocol.encode(
        protocol.Frame(op=protocol.Op.FORWARD, seq=1, meta={"x": 1},
                       tensors=[protocol.Tensor(0, protocol.Dtype.UINT8, (need,),
                                                bytes(need))])
    )
    wire = b"".join(raw_hdr)

    def make_reader(data: bytes):
        buf = io.BytesIO(data)
        return lambda n: buf.read(n)

    room = need + 512
    assert transport._RECV_RESERVED == 0
    frame = protocol.read_frame(
        make_reader(wire), payload_room=lambda: room,
        reserve_payload=transport._reserve_payload,
    )
    assert transport._RECV_RESERVED == need
    with pytest.raises(transport.ClusterFrameTooLarge) as exc_info:
        protocol.read_frame(
            make_reader(wire), payload_room=lambda: room,
            reserve_payload=transport._reserve_payload,
        )
    assert exc_info.value.header.op == protocol.Op.FORWARD
    assert exc_info.value.header.payload_len == need
    assert exc_info.value.header.meta_len > 0
    del frame
    gc.collect()
    assert transport._RECV_RESERVED == 0

    # Failure mid-body releases the lease immediately.
    with pytest.raises(Exception):
        protocol.read_frame(
            make_reader(wire[:protocol.HEADER.size]),
            payload_room=lambda: room,
            reserve_payload=transport._reserve_payload,
        )
    assert transport._RECV_RESERVED == 0


def test_bench_restore_changed_flag_busy_reconfirm_and_routes_expect(monkeypatch):
    from types import SimpleNamespace

    from gmlx.cluster import bench as B, routes as R

    # settle() seeing a learn/bench change sets changed=True and _restore skips POST.
    posted: list[dict] = []
    before = {"nodes": ["a", "b"], "cuts": [2], "learn": True, "bench": False}
    api = SimpleNamespace(
        get=lambda _path: {"pin": {"nodes": ["a", "b"], "cuts": [2],
                                   "learn": False, "bench": False}},
        post=lambda path, body: (posted.append(body) if path == "/v1/cluster/pin" else None)
        or {"pin": body, "busy": False},
    )
    pinner = B._Pinner(api, "m", before, wait=5.0, say=lambda _s: None)
    pinner.moved = True
    pinner.unsure = True
    pinner.sent_state = B._pin_state({"nodes": ["a", "b"], "cuts": [2]},
                                     {"learn": False, "bench": True})
    assert B._restore(pinner, before, lambda _s: None) == "changed"
    assert pinner.changed is True
    assert posted == []

    # _restore re-confirms after lost reply settles to before, returning busy.
    calls: list[tuple] = []

    class _BusySpy(B._Pinner):
        def send(self, pin, extra=None, *, deadline=None):
            calls.append(deadline)
            if len(calls) == 1:
                self.unsure = True
                self.sent_state = B._pin_state(pin, extra)
                raise B.BenchError("lost")
            return {"pin": pin, "busy": True}

        def settle(self):
            self.unsure = False
            self.last_state = self.sent_state
            return None

    bp = _BusySpy(api, "m", {"nodes": ["a", "b"], "cuts": [4]}, wait=10.0,
                  say=lambda _s: None)
    bp.moved = True
    assert B._restore(bp, before, lambda _s: None) == "busy"
    assert len(calls) == 2 and calls[0] == calls[1]

    # routes._expected parses learn/bench when present, and routes.pin enforces them.
    ok, pins, flags = R._expected(
        {"expect": {"nodes": ["a", "b"], "cuts": [2], "learn": True, "bench": False}}
    )
    assert ok and pins is not None and flags == (True, False)


def test_host_partial_mutation_made_rollback_forward_admit_and_transient(monkeypatch):
    import mlx.core as mx
    from types import SimpleNamespace

    from gmlx.cluster import host as H
    from gmlx.cluster.errors import Status
    from gmlx.serve.mem_preflight import FixedRows

    # _made does not insert into held when _reply raises.
    h = object.__new__(H.SegmentHost)
    h.held = {}
    monkeypatch.setattr(H, "_reply", lambda *_a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        h._made(7, H._Held([]))
    assert 7 not in h.held

    # _filter marks live before mutation and drops the handle on mid-loop failure.
    h2 = object.__new__(H.SegmentHost)
    seen_live: list[bool] = []

    class _BadFilter:
        def __init__(self, fail: bool):
            self.fail = fail

        def filter(self, _keep):
            seen_live.append(held.live)
            if self.fail:
                raise RuntimeError("mid-filter")

    held = H._Held([_BadFilter(False), _BadFilter(True)], batch=True, live=False, rows=2)
    h2.held = {11: held}
    with pytest.raises(RuntimeError, match="mid-filter"):
        h2._filter(held, {"rows": [0]}, handle=11)
    assert seen_live == [True, True]
    assert 11 not in h2.held

    # _forward_transient returns only h.nbytes for state-only and MLP-only segments.
    h3 = object.__new__(H.SegmentHost)
    h3.spec = SimpleNamespace(kv_rates=((FixedRows(1), 1024.0),))
    x = mx.zeros((2, 64, 16), dtype=mx.float16)
    assert h3._forward_transient(x, None) == int(x.nbytes)
    h3.spec = SimpleNamespace(kv_rates=())
    assert h3._forward_transient(x, None) == int(x.nbytes)

    # _check_kv_bytes handles huge ints without OverflowError.
    with pytest.raises(H.SegmentOpError) as exc_info:
        H._check_kv_bytes(10**4299)
    assert exc_info.value.status == Status.E_NO_ROOM


def test_hop_cache_op_headroom_splits_learn_ids_and_evictable_clone(monkeypatch):
    from types import SimpleNamespace

    from gmlx.cluster import (
        cache as C,
        hop as hop_mod,
        identity,
        ledger as L,
        pairing,
        placement,
        prepare,
        profile,
        protocol,
        push,
    )
    from gmlx.cluster.errors import ClusterCacheMiss, ClusterRemoteError, Status
    from gmlx.stream import table_stream

    # Hop.cache_op updates live_bytes and headroom_bytes together.
    link = SimpleNamespace(
        peer="beta", on_evicted=None,
        request=lambda *_a, **_k: SimpleNamespace(
            meta={"live_bytes": 4096, "headroom_bytes": 8192}
        ),
    )
    hop = hop_mod.Hop(link, 1, 0, 2)
    hop.cache_op(protocol.Op.CACHE_RESERVE, (1,), {"tokens": 8})
    assert hop.live_bytes == 4096 and hop.headroom_bytes == 8192

    # Hop.clone_evictable converts E_NOT_FOUND to ClusterCacheMiss without breaking hop.
    def _gone_req(*_a, **_k):
        raise ClusterRemoteError(Status.E_NOT_FOUND, "dropped")

    hop.link = SimpleNamespace(peer="beta", on_evicted=None, request=_gone_req)
    snap = C.RemoteSegmentCache(hop, handle=5)
    snap._evictable = True
    import copy

    with pytest.raises(ClusterCacheMiss):
        copy.deepcopy(snap)
    assert hop.broken is None

    # Splits.learn prefers prep.offers node_id over live home.find().
    seen_ids: dict = {}
    splits = object.__new__(prepare.Splits)
    splits.name = "alpha"
    splits.node_id = "id-alpha"
    splits.ccfg = SimpleNamespace(learn=True)
    splits.home = SimpleNamespace(
        find=lambda _n: SimpleNamespace(node_id="new-beta-id")
    )
    monkeypatch.setattr(
        profile, "measure",
        lambda _s: {"nodes": {"alpha": {}, "beta": {}}, "links": {}},
    )
    monkeypatch.setattr(
        profile, "learn",
        lambda _h, _ident, _got, *, ids, **_k: seen_ids.update(ids),
    )
    prep = SimpleNamespace(
        learn=True, identity="x" * 64, model_path="/m.gguf",
        priced=SimpleNamespace(facts={}),
        offers=(SimpleNamespace(name="beta", node_id="old-beta-id", chip="M4"),),
    )
    splits.learn(prep, object())
    assert seen_ids["beta"] == "old-beta-id"

    # profile.save_bench preserves calibrated 2-param prefill fit.
    home = pairing.ClusterHome(Path_tmp := __import__("tempfile").mkdtemp())
    try:
        ident = "a" * 64
        profile.save(home, ident, {
            "nodes": {"alpha": {"node_id": "n1", "decode_layer_s": 0.01,
                                "decode_samples": 4, "prefill_layer_s": 0.002,
                                "prefill_fixed_s": 0.05, "prefill_samples": 3}},
            "links": {},
        })
        profile.save_bench(home, ident, {
            "nodes": {"alpha": {"node_id": "n1", "decode_layer_s": 0.009,
                                "decode_samples": 2, "prefill_layer_s": 0.008,
                                "prefill_fixed_s": None, "prefill_samples": 1}},
            "links": {},
        })
        saved = profile.load(home, ident)
        assert saved["nodes"]["alpha"]["prefill_fixed_s"] == 0.05
        assert saved["nodes"]["alpha"]["prefill_layer_s"] == 0.002

        # ledger._own_file skips a file starting with a blank line.
        from pathlib import Path

        led = Path(Path_tmp) / "stages.csv"
        led.write_text("\nold\n", encoding="utf-8")
        assert L._own_file(str(led), ("a", "b")) == f"{led}.1"

        # push.Receiver._sweep protects symlinked .push.part files.
        import os

        pdir = Path(Path_tmp) / "push"
        pdir.mkdir()
        part = pdir / "m.gguf.push.part"
        part.write_bytes(b"data")
        old_ts = __import__("time").time() - push.PART_MAX_AGE_S - 100
        os.utime(part, (old_ts, old_ts))
        (pdir / "m.gguf").symlink_to(part.name)
        recv = push.Receiver(
            SimpleNamespace(name="a", handle=lambda *_a: None,
                            on_session_end=lambda *_a: None),
            str(pdir), 0,
        )
        recv._sweep(str(pdir))
        assert part.exists()
    finally:
        __import__("shutil").rmtree(Path_tmp, ignore_errors=True)

    # Bound checks in protocol.continue_state, identity.peer_node_fields, pairing.key_bytes.
    bad_cont = protocol.Frame(op=protocol.Op.LOAD,
                              meta={"state": protocol.STATE_LOADING, "bytes": 1 << 70})
    with pytest.raises(protocol.ClusterProtocolError):
        protocol.continue_state(bad_cont)
    assert identity.peer_node_fields({"node": {"ram": 1 << 70}})["ram"] == 0
    with pytest.raises(ValueError, match="32"):
        pairing.PeerRecord(node_id="n", name="b", key="aa" * 16, host="127.0.0.1",
                           port=8790).key_bytes()

    # table_stream.segment_table_context propagates tables="memory" over ambient env.
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    with table_stream.segment_table_context(tables="memory"):
        assert table_stream.holds_tables("nonexistent_arch") is True
    with table_stream.segment_table_context(tables="disk"):
        assert table_stream.holds_tables("nonexistent_arch") is False

    # placement._chip_nax returns None for unknown chip (treated as False in _node_overhead).
    assert placement._chip_nax("UnknownChip") is None

    # Huge ints in CACHE_RESERVE / CACHE_CLONE return E_PROTO, and Hop caps live_bytes.
    from gmlx.cluster import host as H, transport

    h_big = object.__new__(H.SegmentHost)
    h_big.spec = SimpleNamespace(kv_rates=None)
    h_big.held = {1: H._Held([], live=True, nbytes=0, rows=1)}
    with pytest.raises(H.SegmentOpError) as e_res:
        h_big._admit_op(protocol.Op.CACHE_RESERVE, [h_big.held[1]], {"tokens": 10**400})
    assert e_res.value.status == Status.E_PROTO
    with pytest.raises(H.SegmentOpError) as e_cl:
        h_big._admit_op(protocol.Op.CACHE_CLONE, [h_big.held[1]], {"reserve": 10**400})
    assert e_cl.value.status == Status.E_PROTO
    hop.live_bytes = 123
    hop.link = SimpleNamespace(
        peer="beta", on_evicted=None,
        request=lambda *_a, **_k: SimpleNamespace(meta={"live_bytes": 10**400}),
    )
    hop.cache_op(protocol.Op.CACHE_RESERVE, (1,), {"tokens": 1})
    assert hop.live_bytes == 123

    # _reserve_payload clamps negative remaining room to 0.
    hdr = protocol.Header(
        op=protocol.Op.FORWARD, seq=1, flags=0, model=0, status=0,
        handle=0, aux=0, n_tensors=1, meta_len=0,
        payload_len=protocol.ROOM_FREE_MAX + 1024,
    )
    lease = transport._reserve_payload(hdr, lambda: protocol.ROOM_FREE_MAX + 2048)
    try:
        with pytest.raises(transport.ClusterFrameTooLarge) as neg_exc:
            transport._reserve_payload(hdr, lambda: 0)
        assert neg_exc.value.room == 0
    finally:
        lease.release()
    assert transport._RECV_RESERVED == 0

    # Hop.clone_evictable treats Status.E_MEMORY as ClusterCacheMiss without breaking hop.
    def _oom_req(*_a, **_k):
        raise ClusterRemoteError(Status.E_MEMORY, "oom")

    hop.link = SimpleNamespace(peer="beta", on_evicted=None, request=_oom_req)
    with pytest.raises(ClusterCacheMiss):
        hop.clone_evictable(5)
    assert hop.broken is None

    # _rehome rollback unloads Hop objects (which have unload(), not close()).
    from gmlx.serve import residency_teardown as rt
    from test_residency import GB, make_pool

    unloaded: list[str] = []

    class _FakeHop:
        def __init__(self, label: str):
            self.label = label
            self.link = SimpleNamespace(hang_up=lambda: None)

        def unload(self) -> None:
            unloaded.append(self.label)

    _, rpool, _ = make_pool(100, {"/m.gguf": 10})
    entry = rpool._new_entry(("chat", "/m.gguf"), "/m.gguf", 10 * GB, None)
    entry.split = SimpleNamespace(hops=[_FakeHop("h1"), _FakeHop("h2")], closed=False, on_close=None)
    entry.rebuild = SimpleNamespace(
        adapter_path=None, model_kind="auto", extra=(), env=None,
        build_spec=None, loaded_as=None,
        prep=SimpleNamespace(again=lambda _hs: (_ for _ in ()).throw(RuntimeError("again fail"))),
    )
    with rpool._lock:
        rpool._entries[entry.cache_key] = entry
    monkeypatch.setattr(rpool, "_rehome_fits", lambda _e: True)
    monkeypatch.setattr(rpool, "_live_spec", lambda _e: object())
    monkeypatch.setattr(rpool, "_rehome_policy", lambda *_a: True)
    monkeypatch.setattr(rpool, "_server_in_flight", lambda: 0)
    with pytest.raises(RuntimeError, match="again fail"):
        rpool._rehome(entry, SimpleNamespace())
    assert rt.wait_split_closes(5.0) is True
    assert unloaded == ["h1", "h2"]


def test_offer_handed_stale_non_lo_chained_symlink_sweep_and_stop_typeerror(
        tmp_path, monkeypatch, capsys):
    import os
    import time
    from types import SimpleNamespace

    from gmlx.cluster import cli, push
    from gmlx.serve.patches import cluster as pc

    # 1. _offer_handed warns when wanted is loopback-only while server holds a stale bridge IP.
    monkeypatch.setattr(cli, "_running_listener_addresses", lambda _p: ["127.0.0.1", "169.254.1.2"])
    lst = SimpleNamespace(looked_up=lambda: [("127.0.0.1", None)])
    ccfg = SimpleNamespace(bind="loopback", discover=False)
    assert cli._offer_handed(lst, SimpleNamespace(node_id=lambda: "n1"), ccfg, "a", 8790) is None
    assert "loopback only" in capsys.readouterr().err

    # 2. _sweep protects .push.part reached via chained relative symlinks.
    part = tmp_path / "m.gguf.push.part"
    part.write_bytes(b"data")
    old_ts = time.time() - push.PART_MAX_AGE_S - 100
    os.utime(part, (old_ts, old_ts))
    mid = tmp_path / "mid.gguf"
    mid.symlink_to(part.name)
    (tmp_path / "m.gguf").symlink_to(mid.name)
    recv = push.Receiver(
        SimpleNamespace(name="a", handle=lambda *_a: None, on_session_end=lambda *_a: None),
        str(tmp_path), 0,
    )
    recv._sweep(str(tmp_path))
    assert part.exists()

    # 3. ServeNode.stop propagates TypeError raised inside close_splits(timeout_s, shutdown=...).
    class _BoomPool:
        splits = None

        def close_splits(self, _timeout_s, *, shutdown=True):
            raise TypeError("internal bug")

    node = pc.ServeNode(
        SimpleNamespace(port=9000, addresses=("127.0.0.1",), stop=lambda **_k: None),
        SimpleNamespace(close=lambda **_k: None),
        pool=_BoomPool(), home=SimpleNamespace(node_id=lambda: "n1"),
        ccfg=ccfg, name="a",
    )
    with pytest.raises(TypeError, match="internal bug"):
        node.stop(shutdown=False)


def test_push_release_bumps_gen_each_drops_handle_evictable_clears_expect_and_ledger(
        tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from gmlx.cluster import bench as B, cache as C, host as H, ledger as L, push, routes as R
    from gmlx.cluster.protocol import Op

    # 1. push._release, _drop, and _expire bump _push_gen so an overlapping
    # _sweep aborts stale unlinks.
    recv = push.Receiver(
        SimpleNamespace(
            name="a", handle=lambda *_a: None, on_session_end=lambda *_a: None,
            timeouts=SimpleNamespace(timeout_s=0.0),
        ),
        str(tmp_path), 0,
    )
    sess = object()
    keys = ((str(tmp_path), "m.gguf"),)
    recv._busy[keys[0]] = sess
    before_gen = recv._push_gen
    recv._release(sess, keys)
    assert recv._push_gen > before_gen
    before_drop = recv._push_gen
    recv._pushes[sess] = SimpleNamespace(keys=keys, close=lambda: None)
    recv._busy[keys[0]] = sess
    recv._drop(sess)
    assert recv._push_gen > before_drop
    before_exp = recv._push_gen
    class _FakeSess:
        name = "b"
        conn = SimpleNamespace(hang_up=lambda: None)

    sess2 = _FakeSess()
    recv._pushes[sess2] = SimpleNamespace(files=[SimpleNamespace(name="m.gguf")], close=lambda: None)
    recv._last[sess2] = -10.0
    recv._busy[keys[0]] = sess2
    recv._expire(lambda *_a: True)
    assert recv._push_gen > before_exp

    # 2. SegmentHost._each pops handle on mid-loop failure after marking live=True.
    h = object.__new__(H.SegmentHost)
    seen_live: list[bool] = []

    class _BadPrep:
        def __init__(self, fail: bool):
            self.fail = fail

        def prepare(self):
            seen_live.append(held.live)
            if self.fail:
                raise RuntimeError("mid-prepare")

    held = H._Held([_BadPrep(False), _BadPrep(True)], live=False, rows=1)
    h.held = {9: held}
    with pytest.raises(RuntimeError, match="mid-prepare"):
        h._each(held, Op.CACHE_PREPARE, {}, handle=9)
    assert seen_live == [True, True]
    assert 9 not in h.held

    # 3. RemoteSegmentCache._evictable clears when a snapshot clone turns live.
    seg = SimpleNamespace(cache_op=lambda *_a, **_k: {}, peer="b", one_row_prefill=False)
    stand = C.RemoteSegmentCache(seg, handle=3)
    stand._evictable = True
    stand.prefix_cache_reserve(16)
    assert stand._evictable is False

    # 4. routes._expected defaults learn to False when expect sets bench=True only.
    ok, _pins, flags = R._expected({"expect": {"nodes": ["a", "b"], "cuts": [2], "bench": True}})
    assert ok and flags == (False, True)

    # 5. bench._restore post-settle re-confirm failure reports busy-state message.
    said: list[str] = []
    before = {"nodes": ["a", "b"], "cuts": [2], "learn": True, "bench": False}
    api = SimpleNamespace(get=lambda _p: {}, post=lambda _p, _b: {})
    calls: list[int] = []

    class _ReconfirmFail(B._Pinner):
        def send(self, pin, extra=None, *, deadline=None):
            calls.append(1)
            self.unsure = len(calls) == 1
            self.sent_state = B._pin_state(pin, extra)
            raise B.BenchError("timeout")

        def settle(self):
            self.unsure = False
            self.last_state = self.sent_state
            return None

    bp = _ReconfirmFail(api, "m", {"nodes": ["a", "b"], "cuts": [4]}, wait=5.0, say=said.append)
    bp.moved = True
    with pytest.raises(B.BenchError, match="timeout"):
        B._restore(bp, before, said.append)
    assert any("busy state could not be confirmed" in line for line in said), said

    # 6. ledger._open_own_file rotates past a read-only file with a different header.
    ro = tmp_path / "stages.csv"
    ro.write_text("other,header\n", encoding="utf-8")
    os.chmod(ro, 0o400)
    try:
        target, fd, new = L._open_own_file(str(ro), ("a", "b"))
        os.close(fd)
        assert target == f"{ro}.1" and new is True
    finally:
        os.chmod(ro, 0o600)


def test_split_blank_env_capacity_width_noroom_snapshots_cycle_and_pair_port(
        tmp_path, monkeypatch, capsys):
    import gc
    import queue
    import threading
    import weakref
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.server import generation as srv_gen
    from gmlx.cluster import cli, errors, host as H, listener as lst_mod, pairing, prepare
    from gmlx.serve import capacity, tick_guard

    # 1 & 2. Blank KV_BITS / MAX_KV_SIZE (from split_env) do not crash generation.py.
    senv = prepare.split_env({"KV_BITS": "4", "KV_QUANT_SCHEME": "turbo"}, None)
    assert senv["KV_BITS"] == "" and senv["MAX_KV_SIZE"] == ""
    monkeypatch.setenv("KV_BITS", senv["KV_BITS"])
    monkeypatch.setenv("KV_QUANT_SCHEME", senv["KV_QUANT_SCHEME"])
    monkeypatch.setenv("MAX_KV_SIZE", senv["MAX_KV_SIZE"])
    monkeypatch.setattr(srv_gen.runtime.config, "max_kv_size", None)
    assert srv_gen.get_quantized_kv_bits() is None
    assert srv_gen.get_kv_quant_scheme() == srv_gen.DEFAULT_KV_QUANT_SCHEME
    assert srv_gen.get_max_kv_size("m") is None
    assert srv_gen.get_configured_context_limit() is None

    # 3. capacity._transient_bytes scales dense fallback by rows only when requested.
    one = capacity._transient_bytes(32, 4096, rows=1)
    eight = capacity._transient_bytes(32, 4096, rows=8)
    eight_place = capacity._transient_bytes(32, 4096, rows=8, scale_dense_rows=True)
    assert eight == one
    assert eight_place == 8 * one

    # 4. E_NO_ROOM maps to ClusterNoRoomError (RuntimeError, caught by tick_guard).
    err = errors.remote_error(errors.Status.E_NO_ROOM, "short", peer="b")
    assert isinstance(err, errors.ClusterNoRoomError)
    assert isinstance(err, RuntimeError)
    assert tick_guard.is_memory_error(err)

    # 5. SegmentHost._admit evicts oldest peer snapshots before refusing E_NO_ROOM.
    h = object.__new__(H.SegmentHost)
    h.spec = SimpleNamespace(start=0, end=2, kv_bytes=0)
    h.live_bytes = 0
    h.cache_bytes = 0
    h.held = {}
    h.priced = {}
    h.on_evicted = None
    h.model = None
    freed_state = [False]
    h.headroom = lambda: 2048 if freed_state[0] else 0
    h.snapshot_room = SimpleNamespace(
        take=lambda short, keep=None: [(h, 1, short)],
        freeing=lambda _hs: None,
        dropped=lambda _hs, **_k: None,
    )
    h._drop_snapshots = lambda _v: freed_state.__setitem__(0, True)
    h._admit(1024, "a FORWARD")
    assert freed_state[0] is True

    # 6. SegmentHost.call clears job.error so failed job objects break reference cycles.
    h2 = H.SegmentHost.__new__(H.SegmentHost)
    h2._lock = threading.Lock()
    h2.stopped = False
    h2._exiting = True
    h2.died = False
    h2.on_died = None
    h2.dropped = False
    h2.spec = SimpleNamespace(start=0, end=2)
    h2.live = 0
    h2.model = None
    h2.adapter = None
    h2._spec_cache = None
    h2.on_stopped = None
    h2.held = {}
    h2.priced = {}
    h2.cache_bytes = 0
    h2.live_bytes = 0
    h2.handles = 0
    h2._jobs = queue.Queue()
    captured = []

    class _Payload:
        pass

    def _boom():
        payload = _Payload()
        captured.append(weakref.ref(payload))
        raise ValueError("fail 16")

    t = threading.Thread(target=h2._run, daemon=True)
    t.start()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        try:
            h2.call(_boom)
            raise AssertionError("expected ValueError")
        except ValueError as got:
            assert "fail 16" in str(got)
        # Wait for _run to finish job = None and loop back to _jobs.get().
        err_idle = threading.Event()
        assert h2.post(err_idle.set) is True
        assert err_idle.wait(5)
        # No gc.collect(): breaking job/frame <-> traceback releases payload immediately
        # while h2._run stays alive waiting on _jobs.get().
        assert captured[0]() is None

        # A failing posted job clears job.error immediately while _run stays idle.
        # Stub warning so pytest's LogCaptureHandler does not pin record.exc_info.
        logged_posted: list = []
        monkeypatch.setattr(H._log, "warning", lambda *_a, **_k: logged_posted.append(1))
        posted_ref = []
        posted_done = threading.Event()

        def _posted_boom():
            payload = _Payload()
            posted_ref.append(weakref.ref(payload))
            try:
                raise ValueError("posted fail")
            finally:
                posted_done.set()

        assert h2.post(_posted_boom) is True
        assert posted_done.wait(5)
        # Wait for _run to finish logging and loop back to _jobs.get().
        sync_done = threading.Event()
        assert h2.post(sync_done.set) is True
        assert sync_done.wait(5)
        assert logged_posted == [1]
        assert posted_ref[0]() is None

        # A completed job's result is released while _run blocks in _jobs.get().
        res_ref = []

        def _return_payload():
            payload = _Payload()
            res_ref.append(weakref.ref(payload))
            return payload

        job = h2.call(_return_payload)
        del job
        # Post a barrier so _run has looped back to _jobs.get() after job = None.
        idle_done = threading.Event()
        assert h2.post(idle_done.set) is True
        assert idle_done.wait(5)
        assert res_ref[0]() is None
    finally:
        if was_enabled:
            gc.enable()
        h2._jobs.put(None)
        t.join(5)

    # 8. Listener(port=8791, advertise_port=8790).mine() advertises 8790.
    home = pairing.ClusterHome(tmp_path)
    lst = lst_mod.Listener(home, name="alpha", port=8791, advertise_port=8790)
    assert lst.mine()["port"] == 8790

    # 9. _wait warns when bind is thunderbolt and only loopback addresses exist.
    class _LoListener:
        port = 8790
        port_taken = False
        addresses = ["127.0.0.1"]
        refusal = None
        pair_error = None
        paired_record = None

        def __init__(self, *a, **k):
            self.paired = threading.Event()

        def expect_pairing(self, *a, **k):
            pass

        def stop(self):
            pass

        def start(self, **_k):
            return True

        def paired_wait(self):
            return False

    monkeypatch.setattr(lst_mod, "Listener", _LoListener)
    monkeypatch.setattr(cli, "_bind", lambda *_a, **_k: True)
    monkeypatch.setattr(cli, "_wait_loop", None, raising=False)
    # Smoke-check warning helper condition directly via cli._wait with immediate KeyboardInterrupt.
    monkeypatch.setattr(cli, "_offer", lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()))
    ccfg = SimpleNamespace(
        name="alpha", port=8790, bind="thunderbolt", discover=False,
        timeout_s=5.0, forward_timeout_s=5.0, load_queue_timeout_s=5.0,
        load_timeout_s=5.0,
    )
    args = SimpleNamespace(name=None, port=None)
    assert cli._wait(args, home, ccfg) == 130
    assert "no Thunderbolt Bridge address" in capsys.readouterr().out


def test_tick_guard_prefill_no_room_keeps_decode_batch_and_decode_no_room_drops(monkeypatch):
    """Prefill-arm ClusterNoRoomError preserves the live decode batch and its
    salvaged token, rebuilds only the joining row, and on repeat fails only
    the joining row even when the decoding row is longer. A decode-step or
    _kq_broken ClusterNoRoomError still drops the engine."""
    from types import SimpleNamespace

    from gmlx.cluster import errors
    from gmlx.serve import tick_guard as tg

    # Prefill-arm E_NO_ROOM: memory error, NOT command-buffer failure, allocator refusal.
    err = errors.remote_error(errors.Status.E_NO_ROOM, "short", peer="b")
    err._kq_prefill_broken = [2]
    err._kq_salvage = [SimpleNamespace(uid=1, token=99, finish_reason=None)]
    assert tg.is_memory_error(err)
    assert not tg.is_command_buffer_failure(err)
    assert tg.is_allocator_refusal(err)

    # Decode-step (no _kq_prefill_broken) or mid-extend (_kq_broken) drops engine.
    dec_err = errors.remote_error(errors.Status.E_NO_ROOM, "short", peer="b")
    assert tg.is_command_buffer_failure(dec_err)
    assert not tg.is_allocator_refusal(dec_err)
    ext_err = errors.remote_error(errors.Status.E_NO_ROOM, "short", peer="b")
    ext_err._kq_prefill_broken = [2]
    ext_err._kq_broken = [1]
    assert tg.is_command_buffer_failure(ext_err)

    # Drive _contain directly: row 1 is longer (prompt 50 + committed 5) and decoding;
    # row 2 is shorter (prompt 10) and joining via _prompt_batch.
    st = tg._TickState()
    row1 = tg._Row([1] * 50, 10, {}, None, None)
    row1.committed = [2] * 5
    st.ledger[1] = row1
    st.ledger[2] = tg._Row([3] * 10, 10, {}, None, None)
    dropped_engines: list = []
    dropped_prompts: list = []
    failed_uids: list = []
    requeued_uids: list = []
    gb = SimpleNamespace(uids=[1], _kq_extending=False, _kq_torn=False)
    gen = SimpleNamespace(_generation_batch=gb, _prompt_batch=object())
    monkeypatch.setattr(tg, "_drop_engine", lambda *_a, **_k: dropped_engines.append(1))
    monkeypatch.setattr(tg, "_drop_prompt_batch", lambda *_a, **_k: dropped_prompts.append(1))
    monkeypatch.setattr(
        tg, "_fail_row_permanently",
        lambda _g, _s, uid, _m, remove=False: failed_uids.append(uid),
    )

    def _requeue(_g, s, uids, *, mark_rebuilt=True):
        if mark_rebuilt:
            s.rebuilt.update(uids)
        requeued_uids.extend(uids)
        return list(uids)

    monkeypatch.setattr(tg, "_requeue", _requeue)

    # First strike (2048): only row 2 is dropped and requeued with 1024-token chunks.
    tg._contain(gen, st, err)
    assert dropped_engines == []
    assert dropped_prompts == [1]
    assert requeued_uids == [2]
    assert failed_uids == []
    assert st.prefill_step_caps[2] == 1024
    assert gb.uids == [1]

    # Once at min_step (256), row 2 fails permanently even though row 1 is longer.
    st.prefill_step_caps[2] = 256
    tg._contain(gen, st, err)
    assert dropped_engines == []
    assert failed_uids == [2]

    # Decode-step ClusterNoRoomError still routes to _drop_engine.
    tg._contain(gen, st, dec_err)
    assert dropped_engines == [1]


def test_admit_snapshot_take_keeps_self_all_or_none_prefers_local_and_credits_posted(monkeypatch):
    """Real SnapshotRoom + take_snapshots + SegmentHost._forward/_admit checks:
    _forward keeps its own non-live handle, take_snapshots is all-or-none and
    prefers the caller's segment first, and _admit credits cross-segment
    posted drops."""
    from types import SimpleNamespace

    import mlx.core as mx

    from gmlx.cluster import host as H
    from gmlx.serve.residency import _ResidencyPool
    from gmlx.serve.residency_segment import SnapshotRoom
    from gmlx.serve.residency_types import SEGMENT_KIND, _Entry

    pool = _ResidencyPool(
        SimpleNamespace(model_cache=None, response_generator=None, apc_manager=None),
        lambda *_a, **_k: None, lambda: True, 10000, (),
    )

    def _make_seg(key, start, end):
        h = object.__new__(H.SegmentHost)
        h.spec = SimpleNamespace(start=start, end=end, kv_bytes=0, kv_rates=None)
        h.held = {}
        h.priced = {}
        h.live = 0
        h.handles = 0
        h.cache_bytes = 0
        h.live_bytes = 0
        h.on_evicted = None
        h.model = SimpleNamespace()
        h.posted = []
        h.post = lambda fn: (h.posted.append(fn), True)[1]
        e = _Entry(
            cache_key=key, model_path=f"/m{start}.gguf",
            model_cache=None, response_generator=None, apc_manager=None,
            footprint=0, last_access=0.0, kind=SEGMENT_KIND, segment=h,
        )
        h.snapshot_room = SnapshotRoom(pool, e)
        pool._entries[key] = e
        return h, e

    h_a, _e_a = _make_seg(("seg", 0), 0, 2)
    h_b, _e_b = _make_seg(("seg", 1), 2, 4)

    # Book older snapshot on B (300 B) and newer snapshot on A (500 B).
    assert h_b.snapshot_room.book(10, 300, None) == []
    h_b.snapshot_room.changed({10: 300})
    h_b.held[10] = H._Held([], batch=False, live=False, rows=1, nbytes=300)
    h_b.priced[10] = 300

    assert h_a.snapshot_room.book(1, 500, None) == []
    h_a.snapshot_room.changed({1: 500})
    h_a.held[1] = H._Held([], batch=False, live=False, rows=1, nbytes=500)
    h_a.priced[1] = 500

    # All-or-none: requesting more than total (800 B) takes nothing.
    assert h_a.snapshot_room.take(900) == []
    assert 10 in h_b.held and 1 in h_a.held

    # Prefer caller's segment (A) even though B's snapshot is older.
    taken_local = h_a.snapshot_room.take(400)
    assert [(host, handle, n) for host, handle, n in taken_local] == [(h_a, 1, 500)]
    h_a._drop_taken(taken_local)
    assert 1 not in h_a.held and 10 in h_b.held

    # _forward on a non-live booked handle passes keep=handle so it never self-evicts.
    h_a.held[2] = H._Held([], batch=False, live=False, rows=1, nbytes=200)
    h_a.priced[2] = 200
    assert h_a.snapshot_room.book(2, 200, None) == []
    h_a.snapshot_room.changed({2: 200})
    h_a.headroom = lambda: 0
    h_a.dims = (4, None)
    h_a.adapter = SimpleNamespace(
        trunk_of=lambda m: m,
        local_aux=lambda *a: None,
        layers=lambda _t, x, *_a: (x, {}),
    )
    h_a._cluster_spec = lambda _t: SimpleNamespace(hidden_rank=3, carry_roles=())
    h_a._carry_ranges = lambda *_a: {}
    h_a._forward_transient = lambda *_a: 0
    h_a._grow_for = lambda *_a: 100
    monkeypatch.setattr(H, "_clear_idle_cache", lambda: None)
    # _admit keeps handle 2, posts B's 300 B snapshot drop asynchronously, and
    # credits only takes not yet freeing so the forward succeeds without
    # self-eviction.
    x = mx.zeros((1, 1, 4), dtype=mx.float32)
    h_a._forward(2, [H.protocol.Tensor.from_mx(x, H.protocol.ROLE_HIDDEN)], 0)
    assert 2 in h_a.held and h_a.held[2].live is True
    # Mirror SegmentHost._restamp removing promoted handle 2 from SnapshotRoom.
    h_a.snapshot_room.changed({2: None})
    h_a.priced.pop(2, None)
    assert len(h_b.posted) == 1
    # Execute B's posted drop and verify B's snapshot is gone.
    h_b.posted[0]()
    assert 10 not in h_b.held

    # Once B's drop has already run (or B is stopped), pending is 0 and _admit
    # does not double-count B's bytes against headroom.
    h_b.held[11] = H._Held([], batch=False, live=False, rows=1, nbytes=300)
    h_b.priced[11] = 300
    assert h_b.snapshot_room.book(11, 300, None) == []
    h_b.snapshot_room.changed({11: 300})
    orig_post = h_b.post
    h_b.post = lambda fn: (fn(), True)[1]
    try:
        with pytest.raises(H.SegmentOpError) as exc:
            h_a._admit(100, "a FORWARD")
        assert exc.value.status == H.Status.E_NO_ROOM
        assert 11 not in h_b.held
    finally:
        h_b.post = orig_post


def test_lifespan_teardown_cancelled_during_contended_recheck_lock_still_stops_cluster(monkeypatch):
    """When shutdown cancels await asyncio.to_thread(_mark_stopping) while
    _RECHECK_LOCK is held by a reload, lifespan still runs stop_cluster()."""
    import asyncio
    import contextlib
    import importlib
    import threading
    from types import SimpleNamespace

    from gmlx.serve.patches import cluster as pc

    app_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
    saved_lifespan = app_mod.app.router.lifespan_context
    saved_state = (pc._CFG, pc._FOLLOW, pc._OFF, pc._LIVE, pc._RECHECK, pc._NODE)
    stopped: list = []
    release_lock = threading.Event()
    lock_held = threading.Event()

    @contextlib.asynccontextmanager
    async def _noop_lifespan(_app):
        yield {}

    app_mod.app.router.lifespan_context = _noop_lifespan
    monkeypatch.setattr(pc, "_enabled", lambda _cfg: True)
    monkeypatch.setattr(pc, "_start_lifespan", lambda *_a, **_k: None)
    monkeypatch.setattr(pc, "stop_cluster", lambda: stopped.append(1))
    cfg = SimpleNamespace(cluster=SimpleNamespace())

    def _hold_lock():
        with pc._RECHECK_LOCK:
            lock_held.set()
            release_lock.wait(5)

    try:
        pc.prepare_cluster(cfg)
        pc._NODE = SimpleNamespace(reason=lambda: "test")

        async def _run():
            cm = app_mod.app.router.lifespan_context(app_mod.app)
            await cm.__aenter__()
            t = threading.Thread(target=_hold_lock, daemon=True)
            t.start()
            assert lock_held.wait(5)
            exiting = asyncio.create_task(cm.__aexit__(None, None, None))
            await asyncio.sleep(0)
            exiting.cancel()
            release_lock.set()
            try:
                await exiting
            except asyncio.CancelledError:
                pass
            t.join(5)

        asyncio.run(_run())
        assert stopped == [1]
    finally:
        release_lock.set()
        app_mod.app.router.lifespan_context = saved_lifespan
        pc._CFG, pc._FOLLOW, pc._OFF, pc._LIVE, pc._RECHECK, pc._NODE = saved_state


def test_derive_table_width_join_port_and_serve_session_clears_payload(tmp_path, monkeypatch):
    """Covers derive_table decode width, cli._join storing the listener's
    advertised port, and _serve_session dropping payloads before blocking
    on recv."""
    import gc
    import weakref
    from types import SimpleNamespace

    from gmlx.cluster import cli, listener as lst_mod, pairing, protocol
    from gmlx.serve import capacity

    # 3. derive_table uses scale_dense_rows=False (same width as rows=1 transient).
    monkeypatch.setattr(
        capacity, "boot_costs",
        lambda *_a, **_k: ({}, [(None, 1024.0)], 32, True),
    )
    from gmlx.memory import ceiling as _mc
    monkeypatch.setattr(_mc, "working_set_bytes", lambda: 16 * (1 << 30))
    monkeypatch.setattr(_mc, "wired_cap_bytes", lambda ws: float(ws) * 0.75)
    from gmlx.commands import tool_preflight
    from gmlx import device
    from gmlx.gen import prefill_decay

    monkeypatch.setattr(tool_preflight, "_shards", lambda p: [p])
    monkeypatch.setattr(device, "metal_info", lambda: {"max_buffer_length": 0, "resource_limit": 0})
    monkeypatch.setattr(prefill_decay, "transient_declaration", lambda _cfg: None)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\x00" * 16)
    seen_scale: list[bool] = []
    real_tr = capacity._transient_bytes

    def _spy_tr(*a, **kw):
        seen_scale.append(bool(kw.get("scale_dense_rows", False)))
        return real_tr(*a, **kw)

    monkeypatch.setattr(capacity, "_transient_bytes", _spy_tr)
    tbl = capacity.derive_table(str(f), weight_bytes=4e9)
    assert tbl is not None and seen_scale and not any(seen_scale)

    # 8. cli._join stores theirs["port"] instead of the temporary --port.
    home = pairing.ClusterHome(tmp_path / "join-home")
    ccfg = SimpleNamespace(
        name="beta", port=8790, bind="thunderbolt", discover=False,
        timeout_s=5.0, forward_timeout_s=5.0, load_queue_timeout_s=5.0,
        load_timeout_s=5.0,
    )
    from gmlx.cluster import link

    monkeypatch.setattr(
        link, "pair_with",
        lambda *_a, **_k: (
            b"\x11" * 32,
            {"node_id": "a" * 32, "name": "alpha", "port": 8790, "chip": "M4", "ram": 64e9},
        ),
    )
    join_args = SimpleNamespace(host="127.0.0.1", port=8791, code=pairing.new_code(), name=None)
    assert cli._join(join_args, home, ccfg) == 0
    assert home.find("alpha").port == 8790

    # 10. _serve_session drops previous request/reply payloads before blocking on recv.
    class _Obj:
        pass

    lst = lst_mod.Listener(home, name="beta", port=0)
    payload_ref: list = []

    class _FakeConn:
        closed = False

        def __init__(self):
            self.calls = 0

        def recv(self, **_k):
            self.calls += 1
            if self.calls == 1:
                req = protocol.Frame(op=protocol.Op.PING, seq=1)
                obj = _Obj()
                payload_ref.append(weakref.ref(obj))
                req._payload_lease = obj
                return req
            gc.collect()
            assert payload_ref[0]() is None
            return protocol.Frame(op=protocol.Op.BYE, seq=2)

        def send(self, _reply, **_k):
            return None

    sess = SimpleNamespace(conn=_FakeConn(), name="alpha", key=b"\x00" * 32, peer=None, kind="data")
    lst._unpaired = lambda _s: None
    lst._dispatch = lambda _s, r: protocol.Frame(op=r.op, seq=r.seq)
    lst._serve_session(sess)
    assert sess.conn.calls == 2
