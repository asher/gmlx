"""Bound decode sessions, pipelined poll(), call_chain(), and width routing."""

from __future__ import annotations

import threading

import mlx.core as mx
import mlx_kquant as kq
import numpy as np
import pytest

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp import verify_bound as vb
from gmlx.upstream import gdn_patches

from helpers import _real_apple_gpu
from test_qwen4exp_qsa_whole import _lm


class _FakeBoundKq:
    """In-memory stand-in for kq bound session calls (works on CPU or GPU)."""

    def __init__(self):
        self.commits = 0
        self.waits = 0
        self.closed = 0
        self.chain_calls = 0
        self.in_flight = 1
        self.fail_on_commit = False
        self.fail_on_wait = False
        self.lazy_once_at = None
        self.always_lazy_at = None
        self.refuse_at = None
        self._did_lazy = set()

    def bound_session(self):
        return 7

    def bound_session_close(self, sid):
        self.closed += 1

    def bound_session_info(self, sid):
        return {"open_calls": 0, "in_flight": self.in_flight}

    def bound_commit(self, sid):
        self.commits += 1
        if self.fail_on_commit:
            raise RuntimeError("[METAL] Command buffer execution failed: synthetic.")
        return True

    def bound_wait(self, sid):
        self.waits += 1
        if self.fail_on_wait:
            raise RuntimeError("[METAL] Command buffer execution failed: synthetic.")

    def bound_call(self, sid, handle, ins):
        return [ins[0] + 1]

    def bound_call_chain(
        self, sid, handles, init_carry, step_extras, out_carry_counts, commit_before
    ):
        self.chain_calls += 1
        carry = list(init_carry)
        extras = []
        for i, h in enumerate(handles):
            if i < len(commit_before) and commit_before[i]:
                self.commits += 1
            if self.always_lazy_at is not None and h == self.always_lazy_at:
                return i, 3, carry, extras
            if (
                self.lazy_once_at is not None
                and h == self.lazy_once_at
                and h not in self._did_lazy
            ):
                self._did_lazy.add(h)
                return i, 3, carry, extras
            if self.refuse_at is not None and h == self.refuse_at:
                return i, 4, carry, extras
            carry = [carry[0] + h]
            extras.append([mx.array([h], dtype=mx.int32)])
        return len(handles), 0, carry, extras


@pytest.fixture(autouse=True)
def _reset_bound(monkeypatch):
    monkeypatch.setattr(vb, "_local", threading.local())
    monkeypatch.setattr(vb, "_kq_mod", [None])
    monkeypatch.setattr(vb, "_DECODE_MODE", 1)
    monkeypatch.setattr(vb, "_MODE", 1)
    monkeypatch.setattr(gdn_patches, "_host_steps", threading.local())
    for k in vb.stats:
        monkeypatch.setitem(vb.stats, k, {} if isinstance(vb.stats[k], dict) else 0)
    yield


def test_pipelined_session_skips_marks_and_poll_does_not_wait(monkeypatch):
    shim = _FakeBoundKq()
    monkeypatch.setattr(vb, "_kq_mod", [shim])

    s = vb.Session(shim, 7, pipelined=True)
    s.open = True
    # Pipelined session does not split on _MARKS.
    for m in vb._MARKS:
        s.layer(m)
    assert s.open and shim.commits == 0

    # Non-pipelined verify session still splits on _MARKS.
    sv = vb.Session(shim, 7, pipelined=False)
    sv.open = True
    sv.layer(next(iter(vb._MARKS)))
    assert not sv.open and shim.commits == 1

    # end() on pipelined session arms poll() (non-blocking bound_commit), not wait.
    held = vb._Held(shim, 7)
    vb._local.sid = held
    s.sent = True
    vb.end(s)
    assert getattr(vb._local, "unchecked", None) is None
    assert getattr(vb._local, "unchecked_decode", None) is held
    before_commits = shim.commits
    vb.poll()
    assert shim.commits == before_commits + 1
    assert shim.waits == 0
    assert getattr(vb._local, "unchecked_decode", None) is held

    # Once in-flight buffers drain, poll() clears unchecked_decode.
    shim.in_flight = 0
    vb.poll()
    assert getattr(vb._local, "unchecked_decode", None) is None

    # Re-arm and verify failure in poll() raises and drops session.
    vb._local.unchecked_decode = held
    shim.fail_on_commit = True
    with pytest.raises(RuntimeError, match="Command buffer execution failed"):
        vb.poll()
    assert getattr(vb._local, "sid", None) is None
    assert shim.closed == 1


def test_begin_after_begin_decode_arms_host_steps_and_submit_error_drops(monkeypatch):
    shim = _FakeBoundKq()
    monkeypatch.setattr(vb, "_kq_mod", [shim])
    monkeypatch.setattr(vb, "wanted", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

    # Decode creates _local.sid without arming host_steps; verify begin(1) must still arm it.
    sd = vb.begin_decode(12)
    assert sd is not None
    vb.end(sd)
    assert not getattr(gdn_patches._host_steps, "on", False)
    sv = vb.begin(1)
    assert sv is not None
    assert getattr(gdn_patches._host_steps, "on", False)
    vb.end(sv)

    # RuntimeError from mx.async_eval inside call_chain's lazy retry drops the session.
    s = vb.Session(shim, 7, pipelined=False)
    shim.lazy_once_at = 20

    def _boom(*_args, **_kw):
        raise RuntimeError("[METAL] Command buffer execution failed: submit.")

    monkeypatch.setattr(mx, "async_eval", _boom)
    with pytest.raises(RuntimeError, match="submit"):
        s.call_chain(
            [10, 20], [mx.array([1.0], dtype=mx.float32)], [[], []], [1, 1], [False, False]
        )
    assert not s.live
    assert getattr(vb._local, "sid", None) is None
    assert shim.closed == 1


def test_slotted_docstring_gate_and_bmask_cpu_probe(monkeypatch):
    # Older kq without state_out_buf in docstring must be declined cleanly.
    class _OldKq:
        def gdn_decode_slotted(self):
            """Old signature without ping-pong output buffer."""

    monkeypatch.setattr(gdn_patches, "_kq_gdn_slotted_cached", gdn_patches._KQ_GDN_SLOTTED_UNSET)
    import sys

    monkeypatch.setitem(sys.modules, "mlx_kquant", _OldKq())
    assert gdn_patches._kq_gdn_decode_slotted() is None
    monkeypatch.setattr(gdn_patches, "_kq_gdn_slotted_cached", gdn_patches._KQ_GDN_SLOTTED_UNSET)

    # Calling _kq_rows_has_bmask under CPU default device must not latch False.
    monkeypatch.setattr(q4, "_kq_rows_bmask_ok", None)
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert q4._kq_rows_has_bmask() is False
    assert q4._kq_rows_bmask_ok is None


def test_call_chain_handles_lazy_retry_once_and_commit_before_accounting(monkeypatch):
    shim = _FakeBoundKq()
    monkeypatch.setattr(vb, "_kq_mod", [shim])
    s = vb.Session(shim, 7, pipelined=False)

    # Lazy input on handle 20 submits once and finishes the chain.
    shim.lazy_once_at = 20
    x0 = mx.array([1.0], dtype=mx.float32)
    done, rc, carry, extras = s.call_chain(
        [10, 20, 30], [x0], [[], [], []], [1, 1, 1], [False, True, False]
    )
    assert done == 3 and rc == 0 and len(extras) == 3
    mx.eval(carry[0])
    assert float(carry[0].item()) == 61.0
    assert s.open is True

    # Persistent rc == 3 stops after one retry instead of looping forever.
    shim.always_lazy_at = 20
    done2, rc2, _, _ = s.call_chain(
        [10, 20, 30], [x0], [[], [], []], [1, 1, 1], [False, True, False]
    )
    assert done2 == 1 and rc2 == 3
    # commit_before[1] ran inside C++ before step 1 returned rc == 3.
    assert s.open is False


def test_decode_fused_width_routing(monkeypatch):
    monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(q4, "_DECODE_FUSED", None)
    monkeypatch.delenv("GMLX_Q4_DECODE_FUSED", raising=False)
    monkeypatch.delenv("GMLX_Q4_DECODE_FUSED_MIN_B", raising=False)
    monkeypatch.setattr(vb, "_kq_mod", [_FakeBoundKq()])

    # Unset defaults to B >= 12 when bound decode is available (B<=8 stay plain).
    assert q4._decode_fused(1) is False
    assert q4._decode_fused(4) is False
    assert q4._decode_fused(8) is False
    assert q4._decode_fused(12) is True
    assert q4._decode_fused(16) is True

    # Explicit 0 turns all widths off.
    monkeypatch.setattr(q4, "_DECODE_FUSED", None)
    monkeypatch.setenv("GMLX_Q4_DECODE_FUSED", "0")
    assert q4._decode_fused(16) is False

    # Explicit 1 turns on from B=1.
    monkeypatch.setattr(q4, "_DECODE_FUSED", None)
    monkeypatch.setenv("GMLX_Q4_DECODE_FUSED", "1")
    assert q4._decode_fused(1) is True


@pytest.mark.skipif(
    not (
        hasattr(kq, "bound_call_chain")
        and hasattr(kq, "slot_write")
        and hasattr(kq, "gdn_decode_slotted")
        and _real_apple_gpu()
    ),
    reason="needs kq build with bound_call_chain/slot_write/gdn_decode_slotted and a real Apple GPU",
)
def test_tiny_qwen4_pooled_and_bound_decode_matches_plain(monkeypatch):
    """End-to-end B=2 -> filter(B=1) -> extend(B=2, slot recycle) decode parity
    between unpooled plain decode and pooled bound decode."""
    from gmlx.cache import kv_cache as kvc

    lm, args = _lm(mx.bfloat16)
    lm.eval()

    def run(pooled: bool, fused: bool):
        monkeypatch.setenv("GMLX_ARRAYS_CACHE_POOL", "1" if pooled else "0")
        monkeypatch.setattr(kvc, "_ARRAYS_POOL_OK", None)
        monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
        monkeypatch.setattr(q4, "_DECODE_FUSED", fused)
        monkeypatch.setattr(vb, "_DECODE_MODE", 1 if fused else 0)
        if fused:
            monkeypatch.setenv("KQ_FUSED_DIRECT_ANY", "1")
        else:
            monkeypatch.delenv("KQ_FUSED_DIRECT_ANY", raising=False)
        kq.env_cache(fused)
        try:
            mx.random.seed(99)
            p0 = mx.random.randint(0, args.vocab_size, (1, 10))
            p1 = mx.random.randint(0, args.vocab_size, (1, 10))
            p2 = mx.random.randint(0, args.vocab_size, (1, 10))
            c0, c1, c2 = lm.make_cache(), lm.make_cache(), lm.make_cache()
            for p, c in ((p0, c0), (p1, c1), (p2, c2)):
                mx.eval(lm(p, cache=c).logits, [ci.state for ci in c])
            for i, e in enumerate(c0):
                if hasattr(e, "to_batch"):
                    c0[i] = e.to_batch([0])
            for i in range(len(c0)):
                c0[i].extend(c1[i])
            if pooled:
                assert any(getattr(ci, "is_pooled", False) for ci in c0)
            mx.eval([
                ci.pool_eval_arrays() if getattr(ci, "is_pooled", False) else ci.state
                for ci in c0
            ])
            outs = []
            toks = mx.array([[3], [5]], dtype=mx.int32)
            for _ in range(5):
                y = lm(toks, cache=c0, logits_to_keep=1).logits
                mx.eval(y)
                vb.check()
                outs.append(np.array(y.astype(mx.float32)))
                toks = mx.argmax(y[:, -1, :].astype(mx.float32), axis=-1)[:, None].astype(mx.int32)
            # Filter to row 1, then extend with c2 (recycles slot 0).
            keep = mx.array([1], dtype=mx.int32)
            for ci in c0:
                ci.filter(keep)
            for i in range(len(c0)):
                c0[i].extend(c2[i])
            mx.eval([
                ci.pool_eval_arrays() if getattr(ci, "is_pooled", False) else ci.state
                for ci in c0
            ])
            toks2 = mx.array([[7], [9]], dtype=mx.int32)
            for _ in range(4):
                y = lm(toks2, cache=c0, logits_to_keep=1).logits
                mx.eval(y)
                vb.check()
                outs.append(np.array(y.astype(mx.float32)))
                toks2 = mx.argmax(y[:, -1, :].astype(mx.float32), axis=-1)[:, None].astype(mx.int32)
            if fused:
                assert vb.stats["bound_calls"] > 0
            return outs
        finally:
            monkeypatch.delenv("KQ_FUSED_DIRECT_ANY", raising=False)
            kq.env_cache(False)

    ref = run(pooled=False, fused=False)
    got = run(pooled=True, fused=True)
    assert len(ref) == len(got)
    for a, b in zip(ref, got):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=2e-3)


@pytest.mark.skipif(
    not (
        hasattr(kq, "bound_call_chain")
        and hasattr(kq, "slot_write")
        and hasattr(kq, "gdn_decode_slotted")
        and _real_apple_gpu()
    ),
    reason="needs kq build with bound_call_chain/slot_write/gdn_decode_slotted and a real Apple GPU",
)
@pytest.mark.parametrize("mode", ["unpool_f32_conv", "decline_slotted"])
def test_fused_gdn_decode_unpool_and_decline_fallback(mode, monkeypatch):
    """If kq.gdn_decode_slotted unpools (f32 conv_state) or declines without
    swapping ping-pong buffers, _fused_gdn_decode must not crash or alias
    _pool with _conv_alt/_state_alt."""
    from gmlx.cache import kv_cache as kvc

    lm, args = _lm(mx.bfloat16)
    lm.eval()

    def build_pair(pooled: bool):
        monkeypatch.setenv("GMLX_ARRAYS_CACHE_POOL", "1" if pooled else "0")
        monkeypatch.setattr(kvc, "_ARRAYS_POOL_OK", None)
        mx.random.seed(123)
        p0 = mx.random.randint(0, args.vocab_size, (1, 10))
        p1 = mx.random.randint(0, args.vocab_size, (1, 10))
        c0, c1 = lm.make_cache(), lm.make_cache()
        for p, c in ((p0, c0), (p1, c1)):
            mx.eval(lm(p, cache=c).logits, [ci.state for ci in c])
        for i, e in enumerate(c0):
            if hasattr(e, "to_batch"):
                c0[i] = e.to_batch([0])
        for i in range(len(c0)):
            c0[i].extend(c1[i])
        if mode == "unpool_f32_conv":
            for ci in c0:
                if getattr(ci, "is_pooled", False):
                    ci._pool[0] = ci._pool[0].astype(mx.float32)
                    ci._conv_alt = ci._conv_alt.astype(mx.float32)
                elif isinstance(ci, kvc.ArraysCache) and ci[0] is not None:
                    ci[0] = ci[0].astype(mx.float32)
        mx.eval([
            ci.pool_eval_arrays() if getattr(ci, "is_pooled", False) else ci.state
            for ci in c0
        ])
        return c0

    # Plain reference
    monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(q4, "_DECODE_FUSED", False)
    monkeypatch.setattr(vb, "_DECODE_MODE", 0)
    c_ref = build_pair(pooled=False)
    toks = mx.array([[4], [6]], dtype=mx.int32)
    refs = []
    for _ in range(4):
        y = lm(toks, cache=c_ref, logits_to_keep=1).logits
        mx.eval(y)
        refs.append(np.array(y.astype(mx.float32)))

    # Fused + pooled under unpool or declined slotted op
    if mode == "decline_slotted":
        monkeypatch.setattr(gdn_patches, "_kq_gdn_slotted_cached", None)
    monkeypatch.setattr(q4, "_DECODE_FUSED", True)
    monkeypatch.setattr(vb, "_DECODE_MODE", 1)
    c_got = build_pair(pooled=True)
    kq.env_cache(True)
    try:
        gots = []
        for _ in range(4):
            y = lm(toks, cache=c_got, logits_to_keep=1).logits
            mx.eval(y)
            vb.check()
            gots.append(np.array(y.astype(mx.float32)))
            for ci in c_got:
                if getattr(ci, "is_pooled", False):
                    assert ci._pool[0] is not ci._conv_alt
                    assert ci._pool[1] is not ci._state_alt
    finally:
        kq.env_cache(False)
        monkeypatch.setattr(
            gdn_patches, "_kq_gdn_slotted_cached", gdn_patches._KQ_GDN_SLOTTED_UNSET
        )

    for a, b in zip(refs, gots):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=2e-3)
