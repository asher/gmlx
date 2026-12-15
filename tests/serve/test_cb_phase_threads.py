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
# A prefill beside a decode: the decode ops count with buffers capped in
# size. The fixed graph's arrays sit far under the size cap: one buffer.
BESIDE = ONE_BUFFER
# The test's phase caps, by ops cap: each splits the graph its own way.
GLOBAL, PREFILL, LIFT, STREAMED = (5, HIGH), (3, HIGH), (7, HIGH), (2, HIGH)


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


def large_commits(n=1 << 20):
    """The buffer of each probe of a graph whose every add reads a fresh
    4 MB array, as a prefill chunk reads its layers' weights, evaluated
    here."""
    xs = [mx.ones((n,), dtype=mx.float32) for _ in range(N_ADDS)]
    h = mx.zeros((n,), dtype=mx.float32)
    mx.eval(h, *xs)
    mx.synchronize()
    kq.cb_probe_log()
    for x in xs:
        h = kq.cb_probe(h + x)
    mx.eval(h)
    log = kq.cb_probe_log()
    assert len(log) == N_ADDS and mx.all(h == N_ADDS).item()
    return log


class _Marked:
    """A model the streaming install marked, in RAM or streamed."""

    def __init__(self, streamed):
        self._kq_streaming = streamed


class _Width:
    """A segment adapter that gives only the hidden state's dims."""

    @staticmethod
    def hidden_dims(owner):
        return 32, None


@pytest.fixture
def phases(monkeypatch):
    """cb_phase live on the real caps: global caps of GLOBAL, prefill on
    PREFILL, a model in RAM decoding in one buffer, a streamed one on
    STREAMED, the lift on LIFT, and no thread in its decode phase. The
    global table goes back as the fixture found it."""
    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.cb_phase as cb_phase

    for k in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER",
              "GMLX_CB_PHASE", "GMLX_CB_FINE_DECODE", "GMLX_CB_BESIDE_MB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(cb_phase._state, "kq", None)
    monkeypatch.setitem(cb_phase._state, "lifted", False)
    monkeypatch.setitem(cb_phase._state, "pre_lift", None)
    monkeypatch.setitem(cb_phase._state, "decoders", {})
    monkeypatch.setitem(cb_phase._state, "ended", [])
    monkeypatch.setattr(cb_phase, "FINE", PREFILL)
    monkeypatch.setattr(cb_phase, "STREAMED_PREFILL", PREFILL)
    monkeypatch.setattr(cb_phase, "RAM_DECODE", (HIGH, HIGH))
    monkeypatch.setattr(cb_phase, "STREAMED_DECODE", STREAMED)
    monkeypatch.setattr(cb_phase, "COARSE", LIFT)
    # Free memory enough for any size cap of a prefill beside a decode.
    monkeypatch.setattr(pd, "_headroom_bytes", lambda: float(1 << 40))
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


def test_a_prefill_beside_a_decoding_engine_commits_at_decode_granularity(phases):
    """Two engines of one server: a streamed model decodes on its own caps
    while a model in RAM prefills. The prefill takes its own model's
    decode caps: on FINE its buffers starve the decode."""
    held = threading.Barrier(2)

    def prefill():
        held.wait(timeout=60)
        phases.flip("prefill", _Marked(False))
        seen = commits()
        held.wait(timeout=60)
        return seen

    def decode():
        phases.flip("decode", _Marked(True))
        held.wait(timeout=60)
        seen = commits()
        held.wait(timeout=60)
        return seen

    assert _threads(prefill, decode) == [BESIDE, split(STREAMED)]
    # A thread that flipped nothing encodes on the global caps.
    assert commits() == split(GLOBAL)


def test_a_segment_with_a_row_in_flight_is_a_decode_beside_a_local_prefill(phases):
    """A segment another Mac placed here runs its ops on its own thread,
    which flips its caps per op. While a row of that Mac's request is in
    flight on it, a prefill here takes the caps beside a decode, during
    the segment's decode op and after it. Once the row's cache is freed,
    the segment leaves its decode phase, and the prefill's next step is
    on its own caps. Each thread evaluates while the other waits."""
    from gmlx.cluster.host import SegmentHost, SegmentSpec
    from gmlx.cluster.segment import Segment

    host = SegmentHost(SegmentSpec(
        path="/m.gguf", identity="ab" * 32, segment=Segment(2, 4, 4),
        model_type="llama", weight_bytes=0, kv_bytes=0,
        loader=lambda spec: (_Marked(False), _Width())))
    in_op, flipped, op_done, checked, freed = (threading.Event() for _ in range(5))

    def decode():
        host.live = 1               # the row's cache, which an earlier op made
        in_op.set()
        assert flipped.wait(timeout=60)
        return commits()

    def free():
        host.live = 0               # the request ended and freed its cache

    def segment():
        seen = host.call(decode, phase="decode")
        op_done.set()
        assert checked.wait(timeout=60)
        host.call(free)
        freed.set()
        return seen

    def engine():
        model, seen = _Marked(False), []
        for wait, then in ((in_op, flipped), (op_done, checked), (freed, None)):
            assert wait.wait(timeout=60)
            phases.flip("prefill", model)
            seen.append(commits())
            if then is not None:
                then.set()
        return seen

    try:
        host.load()
        seg_seen, engine_seen = _threads(segment, engine)
    finally:
        host.stop()
    assert seg_seen == ONE_BUFFER
    assert engine_seen == [BESIDE, BESIDE, split(PREFILL)]
    assert commits() == split(GLOBAL)


def test_a_large_prefill_beside_a_decode_splits_its_buffers_by_size(
        phases, monkeypatch):
    """Beside a decode, a prefill whose adds read large arrays commits
    more than one buffer at the size cap, where the decode caps of the
    engine beside it hold the same graph in one. Each thread evaluates
    while the other waits, so no commit of one lands in the other's
    count."""
    monkeypatch.setattr(phases, "BESIDE_DECODE_MB", 1)
    decoded, done = threading.Event(), threading.Event()

    def prefill():
        try:
            assert decoded.wait(timeout=60)
            phases.flip("prefill", _Marked(False))
            return large_commits()
        finally:
            done.set()

    def decode():
        try:
            phases.flip("decode", _Marked(False))
            return large_commits()
        finally:
            decoded.set()
            done.wait(timeout=60)

    beside, decoding = _threads(prefill, decode)
    assert decoding == ONE_BUFFER
    assert len(set(beside)) > 1


def test_a_prefill_alone_commits_at_fine_granularity(phases):
    """Beside engines in no decode phase, a prefill keeps FINE: one that
    decoded and went idle, one that left its decode for a prefill of its
    own, and one whose `gmlx run` reply ended."""
    ready, done = threading.Barrier(4), threading.Event()

    def went_idle():
        phases.flip("decode", _Marked(False))
        phases.idle()
        ready.wait(timeout=60)
        done.wait(timeout=60)

    def own_prefill():
        phases.flip("decode", _Marked(False))
        phases.flip("prefill", _Marked(False))
        ready.wait(timeout=60)
        done.wait(timeout=60)

    def reply_ended():
        assert list(phases.phased_steps(iter(range(3)), _Marked(False))) == [0, 1, 2]
        ready.wait(timeout=60)
        done.wait(timeout=60)

    def prefill():
        ready.wait(timeout=60)
        phases.flip("prefill", _Marked(False))
        seen = commits()
        done.set()
        return seen

    assert _threads(went_idle, own_prefill, reply_ended, prefill)[3] == split(PREFILL)


def test_a_prefill_moves_as_its_neighbor_starts_and_stops_decoding(phases):
    """Each prefill step checks again. A prefill that started alone moves
    to the decode caps when the engine beside it starts to decode, back to
    FINE when that engine goes idle, to the decode caps when it decodes
    again, and back once that engine drops its caps."""
    step = threading.Barrier(2)
    model = _Marked(False)

    def prefill():
        seen = []
        for i in range(5):
            if i:                       # the neighbor changes in between
                step.wait(timeout=60)
                step.wait(timeout=60)
            phases.flip("prefill", model)
            seen.append(commits())
        return seen

    def neighbor():
        for change in (lambda: phases.flip("decode", _Marked(False)), phases.idle,
                       lambda: phases.flip("decode", _Marked(False)),
                       phases.clear_thread):
            step.wait(timeout=60)
            change()
            step.wait(timeout=60)

    seen, _ = _threads(prefill, neighbor)
    assert seen == [split(PREFILL), BESIDE, split(PREFILL), BESIDE,
                    split(PREFILL)]


def test_an_engine_back_from_a_step_job_counts_as_decoding_again(phases):
    """A step job runs between an engine's decode steps on its thread, on
    the prefill caps. When the job's step ends the engine is back in its
    decode phase, so a prefill beside it takes the beside caps."""
    from gmlx.serve.engine_jobs import _step_scope

    step = threading.Barrier(2)

    def engine():
        phases.flip("decode", _Marked(False))
        with _step_scope(None):
            job = commits()
        step.wait(timeout=60)
        step.wait(timeout=60)
        return job, commits()

    def prefill():
        step.wait(timeout=60)
        phases.flip("prefill", _Marked(False))
        seen = commits()
        step.wait(timeout=60)
        return seen

    assert _threads(engine, prefill) == [(split(PREFILL), ONE_BUFFER),
                                         BESIDE]


def test_an_idle_engine_back_from_a_step_job_stays_out_of_decode(phases):
    """An engine that decoded and went idle runs a step job. When the job
    ends the engine is still idle, so a prefill beside it keeps FINE."""
    from gmlx.serve.engine_jobs import _step_scope

    step = threading.Barrier(2)

    def engine():
        phases.flip("decode", _Marked(False))
        phases.idle()
        with _step_scope(None):
            pass
        step.wait(timeout=60)
        step.wait(timeout=60)

    def prefill():
        step.wait(timeout=60)
        phases.flip("prefill", _Marked(False))
        seen = commits()
        step.wait(timeout=60)
        return seen

    assert _threads(engine, prefill)[1] == split(PREFILL)


def test_a_prefill_drops_a_neighbor_whose_thread_ended_in_decode(phases):
    """The engine beside a prefill ends its thread in its decode phase,
    without leaving it. The prefill's next step is back on FINE."""
    decoding, end = threading.Event(), threading.Event()

    def neighbor():
        phases.flip("decode", _Marked(False))
        decoding.set()
        end.wait(timeout=60)

    gone = threading.Thread(target=neighbor)
    gone.start()

    def prefill():
        try:
            assert decoding.wait(timeout=60)
            model = _Marked(False)
            phases.flip("prefill", model)
            seen = [commits()]
        finally:
            end.set()
            gone.join(timeout=60)
        phases.flip("prefill", model)
        seen.append(commits())
        return seen

    assert _threads(prefill) == [[BESIDE, split(PREFILL)]]


def test_a_reply_closed_on_another_thread_takes_its_own_thread_out(phases):
    """A `gmlx run` reply decodes on one thread and its generator is closed
    on another, itself decoding. The close takes the reply's thread out of
    its decode phase and leaves the closing thread's as it was."""
    handed, closed, done = threading.Event(), threading.Event(), threading.Event()
    box: dict = {}

    def reply():
        gen = phases.phased_steps(iter(range(3)), _Marked(False))
        assert next(gen) == 0
        box["gen"] = gen
        handed.set()
        done.wait(timeout=60)

    def closer():
        phases.flip("decode", _Marked(False))
        assert handed.wait(timeout=60)
        box["gen"].close()
        kept = threading.current_thread() in phases._state["decoders"]
        phases.idle()
        closed.set()
        return kept

    def prefill():
        assert closed.wait(timeout=60)
        phases.flip("prefill", _Marked(False))
        seen = commits()
        done.set()
        return seen

    assert _threads(reply, closer, prefill)[1:] == [True, split(PREFILL)]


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
