"""cb_phase caps on real threads, counted in real command buffer commits.

Each count is of a fixed graph: twelve one-dispatch adds, each followed by
mlx-kquant's cb_probe, which logs the command buffer its thread encodes
into. Under an ops cap of k a buffer holds k + 1 dispatches, so probe i
(from 1) sits in buffer i // (k + 1). The phase caps are set to small
distinct values, so each count names the caps that thread encoded with.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading

import mlx.core as mx
import pytest

kq = pytest.importorskip("mlx_kquant")

pytestmark = pytest.mark.skipif(
    bool(os.environ.get("KQUANT_FORCE_CPU")) or not mx.metal.is_available(),
    reason="command buffer caps live on the Metal device")

HIGH = 1 << 20
N_ADDS = 12
ONE_BUFFER = [0] * N_ADDS
# The test's phase caps, by ops cap: each splits the graph its own way.
GLOBAL, PREFILL, LIFT = (5, HIGH), (3, HIGH), (7, HIGH)


def split(caps):
    return [i // (caps[0] + 1) for i in range(1, N_ADDS + 1)]


def commits():
    """The buffer of each probe of the fixed graph, evaluated here."""
    x = mx.zeros((256,), dtype=mx.float32)
    mx.eval(x)
    mx.synchronize()
    kq.cb_probe_log()
    h = x
    for _ in range(N_ADDS):
        h = kq.cb_probe(h + 1.0)
    mx.eval(h)
    log = kq.cb_probe_log()
    assert len(log) == N_ADDS and mx.all(h == N_ADDS).item()
    return log


class _Marked:
    """A model the streaming install marked, in RAM or streamed."""

    def __init__(self, streamed):
        self._kq_streaming = streamed


@pytest.fixture
def phases(monkeypatch):
    """cb_phase live on the real caps: global caps of GLOBAL, prefill on
    PREFILL, a model in RAM decoding in one buffer, the lift on LIFT. The
    global table goes back as the fixture found it."""
    import gmlx.serve.cb_phase as cb_phase

    for k in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER",
              "GMLX_CB_PHASE", "GMLX_CB_FINE_DECODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(cb_phase._state, "kq", None)
    monkeypatch.setitem(cb_phase._state, "lifted", False)
    monkeypatch.setitem(cb_phase._state, "pre_lift", None)
    monkeypatch.setattr(cb_phase, "FINE", PREFILL)
    monkeypatch.setattr(cb_phase, "STREAMED_PREFILL", PREFILL)
    monkeypatch.setattr(cb_phase, "RAM_DECODE", (HIGH, HIGH))
    monkeypatch.setattr(cb_phase, "COARSE", LIFT)
    cb_phase.clear_thread()
    table = kq.set_cb_caps(*GLOBAL)
    yield cb_phase
    cb_phase.clear_thread()
    kq.set_cb_caps(*table)


def _threads(*bodies):
    """Run each body on its own thread, all at once, each ending as an
    engine thread does. Returns each body's result."""
    from gmlx.serve.cb_phase import clear_thread

    start = threading.Barrier(len(bodies))
    out: list = [None] * len(bodies)
    errors: list = []

    def run(i, body):
        try:
            start.wait(timeout=60)
            out[i] = body()
        except BaseException as e:  # noqa: BLE001 - to the caller
            errors.append(e)
            start.abort()
        finally:
            clear_thread()

    threads = [threading.Thread(target=run, args=(i, b))
               for i, b in enumerate(bodies)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    return out


def test_two_engines_in_different_phases_keep_their_own_caps(phases):
    held = threading.Barrier(2)

    def prefill():
        phases.flip("prefill", _Marked(False))
        held.wait(timeout=60)
        return commits()

    def decode():
        phases.flip("decode", _Marked(False))
        held.wait(timeout=60)
        return commits()

    assert _threads(prefill, decode) == [split(PREFILL), ONE_BUFFER]
    # A thread that flipped nothing encodes on the global caps.
    assert commits() == split(GLOBAL)


def test_a_segment_decoding_leaves_a_local_engines_prefill_caps(phases):
    """A segment another Mac placed here runs its ops on its own thread,
    which flips its caps per op: its decode leaves this Mac's engine on
    the prefill caps, during the op and after it."""
    from gmlx.cluster.host import SegmentHost, SegmentSpec
    from gmlx.cluster.segment import Segment

    host = SegmentHost(SegmentSpec(
        path="/m.gguf", identity="ab" * 32, segment=Segment(2, 4, 4),
        model_type="llama", weight_bytes=0, kv_bytes=0,
        loader=lambda spec: (_Marked(False), None)))
    held, done = threading.Barrier(2), threading.Barrier(2)

    def in_segment():
        held.wait(timeout=60)
        seen = commits()
        done.wait(timeout=60)
        return seen

    def segment():
        return host.call(in_segment, phase="decode")

    def engine():
        phases.flip("prefill", _Marked(False))
        held.wait(timeout=60)
        seen = commits()
        done.wait(timeout=60)
        return seen, commits()

    try:
        host.load()
        seg_seen, (engine_seen, engine_after) = _threads(segment, engine)
    finally:
        host.stop()
    assert seg_seen == ONE_BUFFER
    assert engine_seen == engine_after == split(PREFILL)
    assert commits() == split(GLOBAL)


def test_one_buffer_and_the_verify_lift_reach_a_phased_thread(phases):
    from gmlx.spec import verify_submit

    def body():
        phases.flip("prefill")
        seen = [commits()]
        with phases.one_buffer():
            seen.append(commits())
        seen.append(commits())
        x = mx.zeros((256,), dtype=mx.float32)
        mx.eval(x)
        mx.synchronize()
        kq.cb_probe_log()
        h = x
        for _ in range(N_ADDS):
            h = kq.cb_probe(h + 1.0)
        verify_submit.submit(h)
        mx.eval(h)
        seen.append(kq.cb_probe_log())
        seen.append(commits())
        return seen

    [seen] = _threads(body)
    assert seen == [split(PREFILL), ONE_BUFFER, split(PREFILL), ONE_BUFFER,
                    split(PREFILL)]


def test_a_media_hold_changes_only_its_own_thread(phases):
    held, done = threading.Barrier(2), threading.Barrier(2)

    def media_job():
        phases.flip("decode", _Marked(False))
        with phases.hold():
            phases.flip("decode", _Marked(False))
            held.wait(timeout=60)
            seen = commits()
            done.wait(timeout=60)
        return seen, commits()

    def engine():
        phases.flip("decode", _Marked(False))
        held.wait(timeout=60)
        seen = commits()
        done.wait(timeout=60)
        return seen

    (in_hold, after), engine_seen = _threads(media_job, engine)
    assert in_hold == split(PREFILL)
    assert after == ONE_BUFFER
    assert engine_seen == ONE_BUFFER


def test_a_flip_after_clear_thread_sets_the_caps_again(phases):
    def body():
        phases.flip("prefill")
        seen = [commits()]
        phases.clear_thread()
        seen.append(commits())
        phases.flip("prefill")
        seen.append(commits())
        return seen

    [seen] = _threads(body)
    assert seen == [split(PREFILL), split(GLOBAL), split(PREFILL)]


def test_a_streamed_load_after_a_fine_flip_runs_on_the_lift(phases):
    """The thread that loads a streamed placement had flipped to the
    prefill caps; the load reads the lift's caps, and once the streamed
    install ends the lift every thread is back on the global caps."""

    def body():
        phases.flip("prefill")
        phases.lift()
        seen = [commits()]
        phases.end_lift()
        seen.append(commits())
        return seen

    [seen] = _threads(body)
    assert seen == [split(LIFT), split(GLOBAL)]
    assert commits() == split(GLOBAL)


_CLI_LIFT = textwrap.dedent(
    """
    import json
    import mlx.core as mx
    import mlx_kquant as kq
    import gmlx.serve.cb_phase as cb_phase

    N_ADDS, PREFILL = 12, (3, 1 << 20)

    def commits():
        x = mx.zeros((256,), dtype=mx.float32)
        mx.eval(x)
        mx.synchronize()
        kq.cb_probe_log()
        h = x
        for _ in range(N_ADDS):
            h = kq.cb_probe(h + 1.0)
        mx.eval(h)
        return kq.cb_probe_log()

    class Streamed:
        _kq_streaming = True

    cb_phase.FINE = cb_phase.STREAMED_PREFILL = PREFILL
    cb_phase.note_lift()              # the CLI's argv lift
    seen = {"load": commits()}
    cb_phase.end_lift()               # the streamed install
    seen["after"] = commits()
    cb_phase.flip("prefill", Streamed())
    seen["prefill"] = commits()
    print(json.dumps(seen))
    """
)


def test_end_lift_puts_a_streamed_prefill_on_fine_caps_under_the_cli_env():
    """The CLI sets the env caps for a streamed load before MLX reads them.
    MLX reads the env once into its global caps, so the end of the lift
    and the phase caps still apply with the env set."""
    import json

    env = {**os.environ, "MLX_MAX_OPS_PER_BUFFER": "400",
           "MLX_MAX_MB_PER_BUFFER": "100000"}
    env.pop("GMLX_CB_PHASE", None)
    out = subprocess.run([sys.executable, "-c", _CLI_LIFT], env=env,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen == {"load": ONE_BUFFER, "after": split(PREFILL),
                    "prefill": split(PREFILL)}
