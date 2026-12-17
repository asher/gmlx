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
    host.headroom = lambda: 64 * rate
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
