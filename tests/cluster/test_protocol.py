"""The cluster frame format: round trips, the byte layout, bfloat16 bits
and the frames a node refuses. CPU only."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterProtocolError


def _frame(**kw) -> P.Frame:
    base = dict(op=P.Op.FORWARD, seq=7, flags=P.Flag.HAS_META | P.Flag.HAS_STATS,
                model=3, status=0, handle=P.make_handle(5, 1234), aux=9,
                meta={"rows": [0, 2], "name": "beta"},
                stats=P.Stats(t_recv_ns=1, t_send_ns=2, compute_ns=3, queue_ns=4,
                              headroom_bytes=5, cache_bytes=6, wired_bytes=7, tokens=8,
                              rows=9))
    base.update(kw)
    return P.Frame(**base)


def test_a_frame_round_trips_with_every_dtype():
    rng = np.random.default_rng(0)
    arrays = [
        rng.standard_normal((2, 3, 4)).astype(np.float32),
        rng.standard_normal((5,)).astype(np.float16),
        rng.standard_normal((1, 2)).astype(np.float64),
        rng.integers(-9, 9, (3, 3)).astype(np.int32),
        rng.integers(0, 9, (4,)).astype(np.int64),
        rng.integers(0, 2, (2, 2)).astype(np.bool_),
        rng.integers(0, 255, (7,)).astype(np.uint8),
        np.zeros((0, 4), np.float32),
        np.array(3.5, np.float32),
    ]
    tensors = [P.Tensor.from_numpy(a, P.ROLE_HIDDEN + i) for i, a in enumerate(arrays)]
    sent = _frame(tensors=tensors)
    got = P.decode(P.to_bytes(sent))
    assert (got.op, got.seq, got.model, got.handle, got.aux) == (
        sent.op, sent.seq, sent.model, sent.handle, sent.aux)
    assert got.meta == sent.meta and got.stats == sent.stats
    for i, (a, t) in enumerate(zip(arrays, got.tensors)):
        assert t.role == P.ROLE_HIDDEN + i
        b = t.numpy()
        assert b.dtype == a.dtype and b.shape == a.shape
        assert np.array_equal(a, b)


def test_bfloat16_crosses_as_its_bits():
    mx = pytest.importorskip("mlx.core")
    a = mx.random.normal((3, 17), key=mx.random.key(1)).astype(mx.bfloat16)
    a = mx.concatenate([a, mx.array([[float("inf"), -0.0, 1e-38] + [0.0] * 14],
                                    dtype=mx.bfloat16)])
    t = P.decode(P.to_bytes(P.Frame(op=P.Op.FORWARD, tensors=[P.Tensor.from_mx(a)])))
    assert t.tensors[0].dtype == P.Dtype.BFLOAT16
    b = t.tensors[0].to_mx()
    assert b.dtype == mx.bfloat16 and b.shape == a.shape
    assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


def test_the_header_layout_is_the_wire_contract():
    raw = P.to_bytes(_frame(meta=None, stats=None, flags=0,
                            tensors=[P.Tensor.from_numpy(np.zeros((2, 3), np.float32), 1)]))
    (magic, proto, op, flags, n, seq, model, status, handle, meta_len, aux,
     payload_len) = struct.unpack_from("<4sHHHHIIiQIIQ", raw)
    assert (magic, proto, op, n, seq, model, aux) == (b"GMXC", 1, 48, 1, 7, 3, 9)
    assert (flags, status, meta_len, payload_len) == (0, 0, 0, 24)
    assert P.handle_epoch(handle) == 5
    dtype, ndim, role, *dims = struct.unpack_from("<BBH6II", raw, 48)
    assert (dtype, ndim, role, dims[:3]) == (int(P.Dtype.FLOAT32), 2, 1, [2, 3, 0])
    assert len(raw) == 48 + 32 + 24


def test_a_reply_echoes_op_seq_and_model():
    req = _frame()
    rep = req.reply(meta={"ok": True})
    assert rep.is_reply and rep.base_op == P.Op.FORWARD
    assert (rep.op, rep.seq, rep.model, rep.handle) == (
        P.Op.FORWARD | P.REPLY, 7, 3, req.handle)
    assert P.op_name(rep.op) == "FORWARD reply"
    assert P.op_name(999) == "op 999"


def test_continue_frames_carry_a_state_and_a_count():
    rep = P.continue_frame(_frame(), P.STATE_LOADING, 4096)
    got = P.decode(P.to_bytes(rep))
    assert got.has(P.Flag.CONTINUE)
    assert P.continue_state(got) == ("loading", 4096)
    with pytest.raises(ValueError):
        P.continue_frame(_frame(), "sleeping", 0)
    with pytest.raises(ClusterProtocolError):
        P.continue_state(P.Frame(op=P.Op.LOAD, meta={"state": "loading", "bytes": -1}))


def test_stats_clamp_to_their_fields():
    s = P.Stats(t_recv_ns=-5, tokens=1 << 40)
    back = P.Stats.unpack(s.pack())
    assert back.t_recv_ns == 0 and back.tokens == 0xFFFFFFFF


def _raw(**kw) -> bytearray:
    return bytearray(P.to_bytes(_frame(**kw)))


@pytest.mark.parametrize("damage, match", [
    (lambda b: b.__setitem__(slice(0, 4), b"XXXX"), "magic"),
    (lambda b: struct.pack_into("<H", b, 4, 2), "protocol 2"),
    (lambda b: b.extend(b"\0"), "after the frame"),
    (lambda b: b.__delitem__(slice(len(b) - 1, None)), "truncated"),
    (lambda b: struct.pack_into("<Q", b, 40, 1), "payload bytes"),
    (lambda b: struct.pack_into("<H", b, 8, 0), "HAS_META"),
])
def test_a_damaged_frame_is_refused(damage, match):
    raw = _raw()
    damage(raw)
    with pytest.raises(ClusterProtocolError, match=match):
        P.decode(raw)


def test_a_handshake_frame_carries_meta_only():
    with_tensor = P.to_bytes(P.Frame(op=P.Op.HELLO, meta={"a": 1},
                                     tensors=[P.Tensor.from_numpy(np.zeros(2, np.uint8))]))
    big = P.to_bytes(P.Frame(op=P.Op.HELLO, meta={"pad": "x" * P.PREAUTH_META_MAX}))
    for raw in (with_tensor, big):
        mv, pos = memoryview(raw), [0]

        def take(n, mv=mv, pos=pos):
            out = mv[pos[0]:pos[0] + n]
            pos[0] += n
            return out
        with pytest.raises(ClusterProtocolError, match="handshake"):
            P.read_frame(take, preauth=True)


def test_meta_must_be_a_json_object():
    raw = bytearray(P.to_bytes(P.Frame(op=P.Op.STAT, meta={"a": 1})))
    raw[-7:] = b"[1, 2] "
    with pytest.raises(ClusterProtocolError, match="JSON"):
        P.decode(raw)


def test_a_tensor_past_six_dims_or_without_a_code_is_refused():
    with pytest.raises(ValueError, match="6 dims"):
        P.Tensor.from_numpy(np.zeros((1,) * 7, np.float32))
    with pytest.raises(ValueError, match="no wire code"):
        P.Tensor.from_numpy(np.zeros(2, np.complex64))
    with pytest.raises(ValueError, match="uint16 bits"):
        P.Tensor.from_numpy(np.zeros(2, np.float32), bfloat16=True)
