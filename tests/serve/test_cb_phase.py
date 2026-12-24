"""cb_phase flip dedupe, per-model caps, the user's pin, engine install
marking and per-thread caps, on a fake of mlx-kquant's caps.
test_cb_phase_threads.py counts real command buffer commits."""

import importlib
import json
import os
import subprocess
import sys
import textwrap
import threading
from types import SimpleNamespace

import pytest

import cb_fake

_HOLDS = ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER", "GMLX_CB_PHASE")


@pytest.fixture
def fake_kq(monkeypatch):
    """Global caps of (50, 50) and no thread caps. Returns the fake."""
    import gmlx.serve.cb_phase as cb_phase
    for k in _HOLDS:
        # setenv first, so teardown also drops a key the test sets.
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    for k in ("GMLX_CB_FINE_DECODE", "GMLX_SPEC_CB_FINE", "GMLX_CB_BESIDE_MB"):
        monkeypatch.delenv(k, raising=False)
    _room(monkeypatch, ROOMY)
    return cb_fake.install(monkeypatch, cb_phase)


GIB = 1 << 30
# Free memory enough for any size cap of a prefill beside a decode.
ROOMY = 1 << 40


def _room(monkeypatch, nbytes):
    """This Mac's free working set reads ``nbytes``, or cannot be read for
    None. A score transient cap of 2 GB."""
    import gmlx.gen.prefill_decay as pd

    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "2")
    monkeypatch.setattr(pd, "_headroom_bytes", lambda: nbytes)


@pytest.fixture(params=_HOLDS)
def held(request, monkeypatch, fake_kq):
    """The user's pin of either cap, or GMLX_CB_PHASE=0. Returns the key
    and the fake."""
    key = request.param
    monkeypatch.setenv(key, "0" if key == "GMLX_CB_PHASE" else "200")
    return key, fake_kq


class _Marked:
    """A model the streaming install marked, in RAM or streamed. A class,
    not a SimpleNamespace: the flip keeps a weak reference to the model."""

    def __init__(self, streamed):
        self._kq_streaming = streamed


def _model(streamed):
    return _Marked(streamed)


class _Width:
    """A segment adapter that gives only the hidden state's dims."""

    @staticmethod
    def hidden_dims(owner):
        return 32, None


@pytest.fixture
def distinct_prefill(monkeypatch):
    """STREAMED_PREFILL as caps no other phase sets. The shipped value is
    FINE, so a routing test sets its own to show which verdict a step
    read."""
    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.setattr(cb_phase, "STREAMED_PREFILL", (100, 100))


def _stub_engine_steps(monkeypatch):
    """The engine's step entrypoints as no-ops, restored at teardown."""
    from gmlx._vendor.mlx_vlm.generate import ar

    for cls, name in ((ar.GenerationBatch, "_step"),
                      (ar.SpeculativeGenerationBatch, "next"),
                      (ar.PromptProcessingBatch, "prompt_step"),
                      (ar.PromptProcessingBatch, "generate")):
        monkeypatch.setattr(cls, name, lambda self, *a, **k: None)
    return ar


def _lm(ids, cache=None, n_to_process=0):
    """A language model forward for _chunked_prefill_cache."""


def _keep_step_targets(monkeypatch):
    """Restore at teardown the generate_step functions an install wraps."""
    for modname, name in (("gmlx._vendor.mlx_lm.generate", "generate_step"),
                          ("gmlx._vendor.mlx_lm.generate",
                           "speculative_generate_step"),
                          ("gmlx._vendor.mlx_vlm.generate.ar", "generate_step"),
                          ("gmlx._vendor.mlx_vlm.generate.dispatch",
                           "generate_step"),
                          ("gmlx.spec.speculative", "stream_speculative")):
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        monkeypatch.setattr(mod, name, getattr(mod, name))


def test_flip_dedupes(fake_kq):
    import gmlx.serve.cb_phase as cb_phase

    cb_phase.flip("decode")
    cb_phase.flip("decode")
    cb_phase.flip("prefill")
    cb_phase.flip("decode")
    assert fake_kq.writes == [cb_phase.RAM_DECODE, cb_phase.FINE, cb_phase.RAM_DECODE]


def test_one_buffer_lifts_the_caps_for_its_block(fake_kq):
    """The block's submissions run on caps none reaches. The phase caps
    come back at the end, on an error too, and the phase record stays."""
    import gmlx.serve.cb_phase as cb_phase

    cb_phase.flip("prefill")
    with cb_phase.one_buffer():
        assert fake_kq.writes[-1] == cb_phase._WHOLE
    with pytest.raises(RuntimeError), cb_phase.one_buffer():
        raise RuntimeError
    cb_phase.flip("prefill")
    assert fake_kq.writes == [cb_phase.FINE, cb_phase._WHOLE, cb_phase.FINE,
                       cb_phase._WHOLE, cb_phase.FINE]


def test_one_buffer_keeps_a_hold_a_pin_or_the_switch(held):
    import gmlx.serve.cb_phase as cb_phase

    key, fake = held
    with cb_phase.one_buffer():
        pass
    assert fake.log == []
    value = os.environ.pop(key)
    with cb_phase.hold():
        with cb_phase.one_buffer():
            pass
    os.environ[key] = value
    assert fake.writes == [cb_phase.FINE]


def test_spec_rounds_decode_fine_and_plain_decode_keeps_its_caps(
        fake_kq, monkeypatch):
    import gmlx.serve.cb_phase as cb_phase

    model = _model(False)
    cb_phase.flip("decode", model)
    cb_phase.spec_rounds(True, model)
    cb_phase.flip("decode", model)      # the engine flips at every step
    cb_phase.spec_rounds(False, model)
    assert fake_kq.writes == [cb_phase.RAM_DECODE, cb_phase.FINE_DECODE,
                       cb_phase.RAM_DECODE]

    del fake_kq.writes[:]
    monkeypatch.setenv("GMLX_SPEC_CB_FINE", "0")
    cb_phase.spec_rounds(True, model)
    cb_phase.spec_rounds(False, model)
    assert fake_kq.writes == []

    monkeypatch.delenv("GMLX_SPEC_CB_FINE")
    streamed = _model(True)
    cb_phase.flip("decode", streamed)
    del fake_kq.writes[:]
    cb_phase.spec_rounds(True, streamed)
    cb_phase.spec_rounds(False, streamed)
    assert fake_kq.writes == []


def test_flip_noop_without_kq(monkeypatch):
    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.setitem(cb_phase._state, "kq", False)
    monkeypatch.setattr(cb_phase._tl, "phase", None)
    cb_phase.flip("decode")  # must not raise


def test_install_disabled_by_env(monkeypatch, fake_kq):
    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    assert cb_phase.install_cb_phase_flips() is False


def test_install_wraps_engine_once(monkeypatch, fake_kq):
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    from gmlx._vendor.mlx_vlm.generate import ar

    import gmlx.serve.cb_phase as cb_phase

    from gmlx.upstream.patching import root

    saved = (ar.GenerationBatch._step, ar.SpeculativeGenerationBatch.next,
             ar.PromptProcessingBatch.prompt_step,
             ar.PromptProcessingBatch.generate)
    try:
        # The copy's own methods, without what an earlier install left.
        (ar.GenerationBatch._step, ar.SpeculativeGenerationBatch.next,
         ar.PromptProcessingBatch.prompt_step,
         ar.PromptProcessingBatch.generate) = map(root, saved)
        assert cb_phase.install_cb_phase_flips() is True
        assert ar.GenerationBatch._step._gmlx_cb_phase
        assert ar.SpeculativeGenerationBatch.next._gmlx_cb_phase
        assert ar.PromptProcessingBatch.prompt_step._gmlx_cb_phase
        # short prompts skip prompt_step; generate() is their only prefill
        assert ar.PromptProcessingBatch.generate._gmlx_cb_phase
        first = ar.GenerationBatch._step
        assert cb_phase.install_cb_phase_flips() is True
        assert ar.GenerationBatch._step is first
    finally:
        (ar.GenerationBatch._step, ar.SpeculativeGenerationBatch.next,
         ar.PromptProcessingBatch.prompt_step,
         ar.PromptProcessingBatch.generate) = saved


def test_phase_invariant_across_request_sequences(monkeypatch, fake_kq):
    """Every engine entry point sees its own phase at entry, in the call
    orders the scheduler actually produces. The short-prompt case is the
    regression: a prompt at or under the chunk size skips prompt_step, so
    generate() is its entire prefill and must flip fine itself."""
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    from gmlx._vendor.mlx_vlm.generate import ar

    import gmlx.serve.cb_phase as cb_phase

    seen = []

    def rec(name):
        def stub(self, *args, **kwargs):
            seen.append((name, cb_phase._tl.phase))
        return stub

    monkeypatch.setattr(ar.GenerationBatch, "_step", rec("step"))
    monkeypatch.setattr(ar.SpeculativeGenerationBatch, "next", rec("next"))
    monkeypatch.setattr(ar.PromptProcessingBatch, "prompt_step",
                        rec("prompt_step"))
    monkeypatch.setattr(ar.PromptProcessingBatch, "generate", rec("generate"))
    assert cb_phase.install_cb_phase_flips() is True

    obj = object.__new__(ar.PromptProcessingBatch)
    gen = object.__new__(ar.GenerationBatch)

    # chunked prompt: prompt_step chunks, generate finishes, decode follows
    ar.PromptProcessingBatch.prompt_step(obj)
    ar.PromptProcessingBatch.generate(obj)
    ar.GenerationBatch._step(gen)
    # short prompt after a decode: generate() is the only prefill call
    ar.PromptProcessingBatch.generate(obj)
    ar.GenerationBatch._step(gen)

    assert seen == [
        ("prompt_step", "prefill"),
        ("generate", "prefill"),
        ("step", "decode"),
        ("generate", "prefill"),
        ("step", "decode"),
    ]


def test_phased_steps_flips_at_first_token(fake_kq):
    import gmlx.serve.cb_phase as cb_phase

    def steps():
        yield "t0"
        yield "t1"
        yield "t2"

    gen = cb_phase.phased_steps(steps())
    assert fake_kq.writes == []  # nothing until iteration starts
    assert next(gen) == "t0"
    assert fake_kq.writes == [cb_phase.FINE, cb_phase.RAM_DECODE]
    assert list(gen) == ["t1", "t2"]
    assert fake_kq.writes == [cb_phase.FINE, cb_phase.RAM_DECODE]
    # the next prompt's prefill flips fine again
    list(cb_phase.phased_steps(steps()))
    assert fake_kq.writes == [cb_phase.FINE, cb_phase.RAM_DECODE] * 2


def test_phased_steps_close_closes_wrapped_generator(fake_kq):
    # A consumer that stops mid-stream closes the wrapper, and the wrapped
    # generator's cleanup (a speculative loop's cache rollback) runs then.
    import gmlx.serve.cb_phase as cb_phase

    events = []

    def steps():
        try:
            yield "t0"
            yield "t1"
        finally:
            events.append("inner closed")

    gen = cb_phase.phased_steps(steps())
    assert next(gen) == "t0"
    gen.close()
    assert events == ["inner closed"]


def _prefill_elsewhere(fake):
    """The caps a prefill of a model in RAM takes on a thread of its own."""
    import gmlx.serve.cb_phase as cb_phase

    def prefill():
        cb_phase.flip("prefill", _model(False))
        caps = fake.get_cb_caps()
        cb_phase.clear_thread()
        return caps

    return _on_thread(prefill)


@pytest.mark.parametrize("ended_on", ["the same thread", "another thread"])
def test_an_older_reply_that_ends_late_leaves_a_newer_reply_in_decode(
        fake_kq, ended_on):
    """A reply is left mid-decode and the next one starts on the same
    thread; the old reply's generator is finalized (closed) only after the
    new one's first token, on the thread that runs them or on another. A
    prefill elsewhere stays beside the new reply's decode until it ends."""
    import gmlx.serve.cb_phase as cb_phase

    old = cb_phase.phased_steps(iter(range(3)), _model(False))
    assert next(old) == 0
    new = cb_phase.phased_steps(iter(range(3)), _model(False))
    assert next(new) == 0
    if ended_on == "the same thread":
        old.close()
    else:
        _on_thread(old.close)
    assert _prefill_elsewhere(fake_kq) == cb_phase.beside_caps(_model(False))
    new.close()
    assert _prefill_elsewhere(fake_kq) == cb_phase.FINE


# The cycle collector finalizes an abandoned reply on whichever thread it
# runs on. Each scenario runs it on a thread that holds the decode lock, in
# a process of its own, so a thread that waits on itself there hangs only
# that process. A collection can start at any allocation; the scenarios
# start one at a fixed point inside the locked section.
_COLLECTED_IN_THE_LOCK = textwrap.dedent(
    """
    import gc
    import json
    import sys
    import threading

    import cb_fake
    import gmlx.gen.prefill_decay as pd
    import gmlx.serve.cb_phase as cb_phase

    cb_phase._state["kq"] = cb_fake.FakeCaps()
    pd._headroom_bytes = lambda: float(1 << 40)
    gc.disable()
    finalized = []


    def steps():
        try:
            yield from range(3)
        finally:
            finalized.append(True)


    class Cycle:
        def __init__(self, gen):
            self.me, self.gen = self, gen


    def beside():
        # Another thread's reply is garbage in a cycle when a prefill's
        # check for threads in decode runs the collector.
        box, decoding, end = {}, threading.Event(), threading.Event()

        def reply():
            gen = cb_phase.phased_steps(steps())
            next(gen)
            box["cycle"] = Cycle(gen)
            del gen
            decoding.set()
            end.wait(60)

        threading.Thread(target=reply, daemon=True).start()
        decoding.wait(60)
        del box["cycle"]

        class Collects:
            def is_alive(self):
                gc.collect()
                return False

        cb_phase._state["decoders"][Collects()] = 0
        cb_phase.flip("prefill")
        cb_phase.flip("prefill")       # its next step is alone
        end.set()
        return cb_phase._tl.caps == cb_phase.FINE


    def own():
        # One thread: reply 1 is garbage in a cycle when reply 2's first
        # token enters decode and runs the collector.
        class Collecting(dict):
            armed = False

            def __setitem__(self, key, value):
                super().__setitem__(key, value)
                if self.armed:
                    self.armed = False
                    gc.collect()

        cb_phase._state["decoders"] = decoders = Collecting()
        old = cb_phase.phased_steps(steps())
        next(old)
        Cycle(old)
        del old
        new = cb_phase.phased_steps(iter(range(3)))
        decoders.armed = True
        next(new)
        seen = []

        def prefill():
            cb_phase.flip("prefill")
            seen.append(cb_phase._tl.caps)

        t = threading.Thread(target=prefill)
        t.start()
        t.join(30)
        new.close()
        return seen == [cb_phase.beside_caps(None)]   # reply 2 decodes on


    after = {"beside": beside, "own": own}[sys.argv[1]]()
    print(json.dumps({"finalized": finalized == [True], "after": after}))
    """
)


@pytest.mark.parametrize("where", ["beside", "own"])
def test_a_reply_the_collector_ends_inside_the_decode_lock_hangs_nothing(where):
    """A reply finalized on a thread that holds the decode lock: a prefill
    checking for threads in decode beside the reply's thread, or the
    reply's own thread entering decode for its next reply. The flip
    returns, and the reply's end holds at the next check: the prefill's
    next step is alone, and the next reply stays in decode."""
    import gmlx.serve.cb_phase as cb_phase

    roots = [os.path.dirname(cb_fake.__file__),
             os.path.dirname(os.path.dirname(os.path.dirname(cb_phase.__file__)))]
    env = {k: v for k, v in os.environ.items() if k not in _HOLDS
           and k not in ("GMLX_CB_FINE_DECODE", "GMLX_SPEC_CB_FINE",
                         "GMLX_CB_BESIDE_MB")}
    env["PYTHONPATH"] = os.pathsep.join(
        roots + [p for p in [env.get("PYTHONPATH")] if p])
    try:
        out = subprocess.run(
            [sys.executable, "-c", _COLLECTED_IN_THE_LOCK, where], env=env,
            capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        pytest.fail(f"{where}: the flip waited on the decode lock its own "
                    "thread held")
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == {
        "finalized": True, "after": True}


def test_a_prefill_beside_a_decode_keeps_its_buffers_bounded(fake_kq):
    """Beside another engine's decode, a prefill of a model in RAM takes
    the decode ops count with buffers of at most BESIDE_DECODE_MB; with no
    size cap a deep prefill's transients grow far past FINE's."""
    import gmlx.serve.cb_phase as cb_phase

    decoding, done = threading.Event(), threading.Event()

    def engine():
        cb_phase.flip("decode", _model(False))
        decoding.set()
        done.wait(timeout=60)
        cb_phase.clear_thread()

    other = threading.Thread(target=engine)
    other.start()
    try:
        assert decoding.wait(timeout=60)
        cb_phase.flip("prefill", _model(False))
        assert fake_kq.writes == [cb_phase.RAM_DECODE,
                                  (cb_phase.RAM_DECODE[0],
                                   cb_phase.BESIDE_DECODE_MB)]
    finally:
        done.set()
        other.join(timeout=60)
        cb_phase.clear_thread()


def test_a_streamed_prefill_beside_a_decode_keeps_its_prefill_caps(
        fake_kq, distinct_prefill):
    """Beside another engine's decode, a streamed model prefills on
    STREAMED_PREFILL, as it does alone, not on its decode caps."""
    import gmlx.serve.cb_phase as cb_phase

    decoding, done = threading.Event(), threading.Event()

    def engine():
        cb_phase.flip("decode", _model(False))
        decoding.set()
        done.wait(timeout=60)
        cb_phase.clear_thread()

    other = threading.Thread(target=engine)
    other.start()
    try:
        assert decoding.wait(timeout=60)
        cb_phase.flip("prefill", _model(True))
        assert fake_kq.writes[-1] == cb_phase.STREAMED_PREFILL == (100, 100)
    finally:
        done.set()
        other.join(timeout=60)
        cb_phase.clear_thread()


def test_the_beside_switch_sets_the_size_cap_at_each_prefill_step(
        monkeypatch, fake_kq):
    """GMLX_CB_BESIDE_MB sets the size cap of a prefill beside a decode,
    read at each step, so a change between steps holds at the next one. A
    value that is not a positive whole number keeps BESIDE_DECODE_MB."""
    import gmlx.serve.cb_phase as cb_phase

    decoding, done = threading.Event(), threading.Event()

    def engine():
        cb_phase.flip("decode", _model(False))
        decoding.set()
        done.wait(timeout=60)
        cb_phase.clear_thread()

    other = threading.Thread(target=engine)
    other.start()
    try:
        assert decoding.wait(timeout=60)
        model, seen = _model(False), []
        for value in ("512", "4096", "0", "big", None):
            if value is None:
                monkeypatch.delenv("GMLX_CB_BESIDE_MB")
            else:
                monkeypatch.setenv("GMLX_CB_BESIDE_MB", value)
            cb_phase.flip("prefill", model)
            seen.append(fake_kq.get_cb_caps())
        ops, mb = cb_phase.RAM_DECODE[0], cb_phase.BESIDE_DECODE_MB
        assert mb not in (512, 4096)
        assert seen == [(ops, 512), (ops, 4096), (ops, mb), (ops, mb),
                        (ops, mb)]
    finally:
        done.set()
        other.join(timeout=60)
        cb_phase.clear_thread()


def test_a_prefill_beside_a_decode_takes_the_size_cap_its_free_memory_prices(
        monkeypatch, fake_kq):
    """Beside a decode, a prefill of a model in RAM takes the largest size
    cap, from its top down by halves to 128 MB, whose transient, twelve
    times the cap, fits half the free working set less the score transient
    cap, so two such prefills fit it together, and FINE when none fits.
    It is read at each step: the cap steps down as the free memory falls
    and back up as memory frees. A headroom that cannot be read keeps the
    top, and GMLX_CB_BESIDE_MB sets the top."""
    import gmlx.serve.cb_phase as cb_phase

    decoding, done = threading.Event(), threading.Event()

    def engine():
        cb_phase.flip("decode", _model(False))
        decoding.set()
        done.wait(timeout=60)
        cb_phase.clear_thread()

    ops = cb_phase.RAM_DECODE[0]
    # (GMLX_CB_BESIDE_MB, free GiB, caps). Half the free less the 2 GB
    # score cap holds 30.1 GiB at 64 free, 13.1 at 30, 3.14 at 10, 2.14 at
    # 8 and 0.14 at 4; 2048 MB takes 24 GiB, 1024 12, 300 3.52, 256 3 and
    # 128 1.5.
    steps = [(None, 64, (ops, 2048)), (None, 30, (ops, 1024)),
             (None, 10, (ops, 256)), (None, 8, (ops, 128)),
             (None, 4, cb_phase.FINE), (None, 30, (ops, 1024)),
             (None, None, (ops, 2048)), ("4096", 120, (ops, 4096)),
             ("300", 10, (ops, 256))]
    other = threading.Thread(target=engine)
    other.start()
    try:
        assert decoding.wait(timeout=60)
        model, seen = _model(False), []
        for top, free, _caps in steps:
            if top is None:
                monkeypatch.delenv("GMLX_CB_BESIDE_MB", raising=False)
            else:
                monkeypatch.setenv("GMLX_CB_BESIDE_MB", top)
            _room(monkeypatch, None if free is None else free * GIB)
            cb_phase.flip("prefill", model)
            seen.append(fake_kq.get_cb_caps())
        assert seen == [caps for _top, _free, caps in steps]
    finally:
        done.set()
        other.join(timeout=60)
        cb_phase.clear_thread()


def test_a_segment_prefill_beside_a_decode_takes_the_cap_this_macs_memory_prices(
        monkeypatch, fake_kq):
    """A follower runs the prefill ops of another Mac's request on the
    thread of the segment it hosts. Beside a decode on the follower, each
    op takes the size cap the follower's own free memory prices, as a
    local prefill does."""
    import gmlx.serve.cb_phase as cb_phase
    from gmlx.cluster.host import SegmentHost, SegmentSpec
    from gmlx.cluster.segment import Segment

    host = SegmentHost(SegmentSpec(
        path="/m.gguf", identity="ab" * 32, segment=Segment(2, 4, 4),
        model_type="llama", weight_bytes=0, kv_bytes=0,
        loader=lambda spec: (_model(False), _Width())))
    ops = cb_phase.RAM_DECODE[0]
    cb_phase.flip("decode", _model(False))
    try:
        host.load()
        seen = []
        for free in (64, 10, 4):
            _room(monkeypatch, free * GIB)
            seen.append(host.call(fake_kq.get_cb_caps, phase="prefill"))
        assert seen == [(ops, 2048), (ops, 256), cb_phase.FINE]
    finally:
        host.stop()
        cb_phase.clear_thread()


def test_install_steps_wraps_generate_step_once(monkeypatch, fake_kq):
    lmgen = importlib.import_module("gmlx._vendor.mlx_lm.generate")
    spec = importlib.import_module("gmlx.spec.speculative")

    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    saved = (lmgen.generate_step, lmgen.speculative_generate_step)
    monkeypatch.setattr(spec, "stream_speculative", spec.stream_speculative)
    try:
        assert cb_phase.install_cb_phase_steps() is True
        assert lmgen.generate_step._gmlx_cb_phase
        assert lmgen.speculative_generate_step._gmlx_cb_phase
        # gmlx run's own speculative loop decodes on the decode caps too
        assert spec.stream_speculative._gmlx_cb_phase
        first = lmgen.generate_step
        assert cb_phase.install_cb_phase_steps() is True
        assert lmgen.generate_step is first
        # the wrapper drives the original through phased_steps
        monkeypatch.setattr(lmgen.generate_step, "__wrapped__",
                            lambda *a, **k: iter(["a", "b"]))
    finally:
        lmgen.generate_step, lmgen.speculative_generate_step = saved


def test_install_steps_skips_a_user_pin_and_the_env_switch(monkeypatch,
                                                          fake_kq):
    """A user's MLX_MAX_OPS_PER_BUFFER keeps its caps for the whole run, as
    does GMLX_CB_PHASE=0. The env the streaming lift wrote is no pin."""
    from gmlx.commands.cli import _lift_stream_cb_caps

    lmgen = importlib.import_module("gmlx._vendor.mlx_lm.generate")

    import gmlx.serve.cb_phase as cb_phase

    _keep_step_targets(monkeypatch)
    saved = lmgen.generate_step
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "100")
    _lift_stream_cb_caps(["run", "m.gguf", "--stream-experts"])
    assert cb_phase.install_cb_phase_steps() is False
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    assert cb_phase.install_cb_phase_steps() is False
    assert lmgen.generate_step is saved
    monkeypatch.delenv("GMLX_CB_PHASE")
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER")
    _lift_stream_cb_caps(["run", "m.gguf", "--stream-experts"])
    assert cb_phase.install_cb_phase_steps() is True
    assert lmgen.generate_step._gmlx_cb_phase


@pytest.mark.parametrize("flags", [[], ["--stream-experts"]])
def test_chat_installs_the_phased_steps_as_run_does(monkeypatch, tmp_path,
                                                    flags):
    """gmlx chat sets the caps per phase as run does, so a model decodes at
    the same speed in both, in RAM and streamed."""
    import gmlx.commands.cli as cli
    import gmlx.serve.cb_phase as cb_phase
    from gmlx.tui import chat

    seen = []
    monkeypatch.setattr(cli, "maybe_load_from_config", lambda *a: None)
    monkeypatch.setattr(cli, "preload_wire_check", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_ensure_stream_cb_caps", lambda args: None)
    monkeypatch.setattr(cb_phase, "install_cb_phase_steps",
                        lambda: seen.append("installed") or True)
    missing = str(tmp_path / "missing.gguf")
    assert chat.cmd_chat([missing, *flags]) == 2
    assert seen == ["installed"]


def test_decode_caps_follow_the_streaming_verdict(monkeypatch):
    """A streamed decode syncs on the host at every layer, so it decodes on
    the streamed caps; a model in RAM decodes on RAM_DECODE, the coarse
    caps on every chip."""
    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.delenv("GMLX_CB_FINE_DECODE", raising=False)
    assert cb_phase.STREAMED_DECODE != cb_phase.RAM_DECODE
    assert cb_phase.RAM_DECODE == cb_phase.COARSE
    assert cb_phase.decode_caps(_model(True)) == cb_phase.STREAMED_DECODE
    assert cb_phase.decode_caps(_model(False)) == cb_phase.RAM_DECODE
    assert cb_phase.decode_caps(None) == cb_phase.RAM_DECODE


@pytest.mark.parametrize("value", ["1", "0"])
def test_the_fine_decode_switch_moves_decode_only(monkeypatch, fake_kq, value):
    """GMLX_CB_FINE_DECODE=1 decodes a model in RAM on FINE_DECODE. A
    streamed decode and every prefill keep their caps, and any other value
    keeps RAM_DECODE."""
    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.setenv("GMLX_CB_FINE_DECODE", value)
    want = cb_phase.FINE_DECODE if value == "1" else cb_phase.RAM_DECODE
    assert cb_phase.FINE_DECODE != cb_phase.RAM_DECODE
    assert cb_phase.decode_caps(_model(False)) == want
    assert cb_phase.decode_caps(_model(True)) == cb_phase.STREAMED_DECODE
    assert cb_phase.prefill_caps(_model(False)) == cb_phase.FINE
    cb_phase.flip("prefill", _model(False))
    cb_phase.flip("decode", _model(False))
    assert fake_kq.writes == [cb_phase.FINE, want]


def test_prefill_caps_follow_the_streaming_verdict(fake_kq, distinct_prefill):
    """A streamed model prefills on the streamed prefill caps and a model
    in RAM on the fine caps, in a chunked prefill as in a step."""
    import mlx.core as mx

    import gmlx.serve.cb_phase as cb_phase
    from gmlx.gen.generation import _chunked_prefill_cache

    assert cb_phase.prefill_caps(_model(True)) == cb_phase.STREAMED_PREFILL
    assert cb_phase.prefill_caps(_model(False)) == cb_phase.FINE
    assert cb_phase.prefill_caps(None) == cb_phase.FINE
    ids = mx.array([[1, 2, 3, 4]])
    _chunked_prefill_cache(_lm, ids, 2, cache=[], owner=_model(True))
    _chunked_prefill_cache(_lm, ids, 2, cache=[], owner=_model(False))
    assert fake_kq.writes == [cb_phase.STREAMED_PREFILL, cb_phase.FINE]


def test_engine_steps_set_each_models_caps(monkeypatch, fake_kq,
                                           distinct_prefill):
    """One server, a model in RAM and a streamed one: each step sets its
    own model's caps for its phase, and a step that keeps the caps sets
    nothing."""
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    import gmlx.serve.cb_phase as cb_phase

    ar = _stub_engine_steps(monkeypatch)
    assert cb_phase.install_cb_phase_flips() is True
    resident = object.__new__(ar.GenerationBatch)
    resident.model = _model(False)
    streamed = object.__new__(ar.GenerationBatch)
    streamed.model = _model(True)
    prompt = object.__new__(ar.PromptProcessingBatch)
    prompt.model = streamed.model
    prompt_ram = object.__new__(ar.PromptProcessingBatch)
    prompt_ram.model = resident.model
    for batch in (resident, resident, streamed, resident):
        ar.GenerationBatch._step(batch)
    ar.PromptProcessingBatch.generate(prompt_ram)
    ar.PromptProcessingBatch.prompt_step(prompt)
    ar.GenerationBatch._step(streamed)
    wanted = [cb_phase.RAM_DECODE, cb_phase.RAM_DECODE, cb_phase.STREAMED_DECODE,
              cb_phase.RAM_DECODE, cb_phase.FINE, cb_phase.STREAMED_PREFILL,
              cb_phase.STREAMED_DECODE]
    assert fake_kq.writes == [c for i, c in enumerate(wanted)
                       if i == 0 or c != wanted[i - 1]]


def test_a_streamed_run_prefills_and_decodes_on_the_streamed_caps(
        monkeypatch, fake_kq, distinct_prefill):
    """gmlx run on a streamed model prefills on the streamed prefill caps
    and decodes on the streamed decode caps from the first token, with
    --stream-experts or with experts that stream for want of memory."""
    import mlx.nn as nn

    import gmlx.serve.cb_phase as cb_phase

    lmgen = importlib.import_module("gmlx._vendor.mlx_lm.generate")
    _keep_step_targets(monkeypatch)
    monkeypatch.setattr(lmgen, "generate_step",
                        lambda prompt, model, **kwargs: iter(["t0", "t1"]))
    assert cb_phase.install_cb_phase_steps() is True
    model = nn.Module()
    model._kq_streaming = True
    assert list(lmgen.generate_step([1, 2], model)) == ["t0", "t1"]
    assert fake_kq.writes == [cb_phase.STREAMED_PREFILL, cb_phase.STREAMED_DECODE]


def test_a_streamed_prefill_runs_on_the_fine_caps(monkeypatch, fake_kq):
    """A streamed model prefills on (50, 50) in a serve prompt step, the
    last prompt columns, a run and a chunked prefill. A coarse buffer keeps
    a finished layer's buffers in flight while the next layer allocates:
    on DeepSeek V4.1 Flash served streamed, an 8k prompt on (400, 100000)
    left 5.4 GB of pages free."""
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    import mlx.core as mx
    import mlx.nn as nn

    import gmlx.serve.cb_phase as cb_phase
    from gmlx.gen.generation import _chunked_prefill_cache

    ar = _stub_engine_steps(monkeypatch)
    lmgen = importlib.import_module("gmlx._vendor.mlx_lm.generate")
    _keep_step_targets(monkeypatch)
    monkeypatch.setattr(lmgen, "generate_step",
                        lambda prompt, model, **kwargs: iter(["t0"]))
    assert cb_phase.install_cb_phase_flips() is True
    assert cb_phase.install_cb_phase_steps() is True
    model = nn.Module()
    model._kq_streaming = True
    prompt = object.__new__(ar.PromptProcessingBatch)
    prompt.model = model
    ids = mx.array([[1, 2, 3, 4]])
    prefills = (
        lambda: ar.PromptProcessingBatch.prompt_step(prompt),
        lambda: ar.PromptProcessingBatch.generate(prompt),
        lambda: list(lmgen.generate_step([1, 2], model)),
        lambda: _chunked_prefill_cache(_lm, ids, 2, cache=[], owner=model))
    for prefill in prefills:
        # A model in RAM decodes in between, so each prefill writes its caps.
        cb_phase.flip("decode", _model(False))
        prefill()
    assert fake_kq.writes == [cb_phase.RAM_DECODE, (50, 50)] * len(prefills)


def _caps_forward(seen):
    """A language model forward that records the caps each call runs on."""
    import gmlx.serve.cb_phase as cb_phase

    def forward(ids, cache=None, n_to_process=0, **kwargs):
        seen.append(cb_phase._tl.caps)

    forward.make_cache = lambda: []
    return forward


def _tokenizer():
    detok = SimpleNamespace(reset=lambda: None, finalize=lambda: None,
                            add_token=lambda tok: None, text="",
                            last_segment="")
    return SimpleNamespace(eos_token_ids=[0], eos_token_id=0,
                           detokenizer=detok)


def _stock_round(monkeypatch):
    """The stock MTP round on 2-token chunks, its generate_step a no-op.
    Returns the drafter."""
    import gmlx.gen.generation as generation

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    monkeypatch.setenv("GMLX_OWNED_ROUND", "0")
    monkeypatch.setattr(generation, "_PREFILL_CHUNK", 2)
    monkeypatch.setattr(ar, "generate_step", lambda *a, **k: iter(()))
    return SimpleNamespace(config=SimpleNamespace(block_size=3))


def _job_step(model, monkeypatch):
    from gmlx.serve import engine_jobs

    with engine_jobs._step_scope(model):
        model.language_model(None)


def _mtp_chunk(model, monkeypatch):
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch
    from gmlx.spec.mtp_prefill import install_full_prompt_mtp_prefill
    from gmlx.upstream.patching import _walk

    install_full_prompt_mtp_prefill()
    # The MTP body itself, under whatever wraps prompt_step in this process.
    step = next(f for f in _walk(PromptProcessingBatch.prompt_step)
                if getattr(f, "__name__", "") == "_mtp_prompt_step")
    batch = object.__new__(PromptProcessingBatch)
    batch.draft_kind = "mtp"
    batch.model = model
    batch.prefill_step_size = batch._gmlx_pinned_step = 2
    batch._mtp_full_input_ids = None
    # Called after the flip; None ends the chunk before any forward.
    batch.needs_processing = lambda: model.language_model(None)
    assert step(batch) == 0


def _spec_round(model, monkeypatch):
    import gmlx.gen.generation as generation

    drafter = _stock_round(monkeypatch)
    generation._generate_speculative(
        model, drafter, _tokenizer(), [1, 2, 3, 4, 5], draft_block_size=3,
        apply_chat_template=False)


def _cross_turn(model, monkeypatch):
    import gmlx.gen.generation as generation

    drafter = _stock_round(monkeypatch)
    list(generation._stream_generate_speculative(
        model, drafter, _tokenizer(), [1, 2, 3, 4, 5], prompt_cache=[],
        draft_block_size=3))


def _ar_bench(model, monkeypatch):
    from gmlx.gen import benchmarks

    _stock_round(monkeypatch)
    benchmarks._bench_ar_tps(model, _tokenizer(), [1, 2, 3, 4, 5],
                             decode_tokens=1, prefill_chunk=2)


@pytest.mark.parametrize("site", [_job_step, _mtp_chunk, _spec_round,
                                  _cross_turn, _ar_bench],
                         ids=["job step", "mtp chunk", "stock round",
                              "stock round next turn", "depth bench plain arm"])
def test_each_prefill_site_takes_the_caps_of_the_model_it_drives(
        monkeypatch, fake_kq, distinct_prefill, site):
    """A serve job step, an MTP prompt chunk, the chunked prefills of the
    stock MTP round (a first turn and a chat's next turn) and the plain arm
    of the depth bench each prefill on the caps of the model they drive.
    The verdict sits on that model only, so a site that reads its language
    model, or no model, runs on FINE."""
    import gmlx.serve.cb_phase as cb_phase

    seen = []
    model = SimpleNamespace(_kq_streaming=True,
                            language_model=_caps_forward(seen))
    cb_phase.flip("decode", _model(False))
    site(model, monkeypatch)
    assert seen and set(seen) == {cb_phase.STREAMED_PREFILL}


@pytest.mark.parametrize("media_first", [True, False],
                         ids=["media_spans first", "cb_phase first"])
def test_the_binding_stream_generate_calls_is_phased(monkeypatch, fake_kq,
                                                     media_first):
    """run --mmproj and chat's media turns drive mlx-vlm's stream_generate,
    which calls the generate_step its module bound at import. That binding
    runs in phased_steps, under or over media_spans' block-aware step."""
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    import gmlx.gen.media_spans as media_spans
    import gmlx.serve.cb_phase as cb_phase
    from gmlx.upstream.patching import root, wrapped_with

    dispatch = importlib.import_module("gmlx._vendor.mlx_vlm.generate.dispatch")
    _keep_step_targets(monkeypatch)
    monkeypatch.setattr(dispatch, "generate_step", root(dispatch.generate_step))
    if media_first:
        media_spans.install_block_aware_generate_step()
    assert cb_phase.install_cb_phase_steps() is True
    media_spans.install_block_aware_generate_step()
    called = dispatch.stream_generate.__globals__["generate_step"]
    assert called is dispatch.generate_step
    assert wrapped_with(called, cb_phase._FLAG)
    assert wrapped_with(called, media_spans._GEN_FLAG)


def test_a_placement_lift_goes_through_the_caps_record(monkeypatch, fake_kq):
    """A config placement lifts the global caps for its load (a chat model
    switch, say). The loading thread drops its own caps first, so the load
    runs on the lift, and a decode step after it sets the model's decode
    caps again."""
    from gmlx.commands.cli import _lift_live_cb_caps

    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    streamed = _model(True)
    cb_phase.flip("decode", streamed)
    _lift_live_cb_caps()
    cb_phase.flip("decode", streamed)
    assert fake_kq.log == [("thread", cb_phase.STREAMED_DECODE),
                           ("clear", None), ("global", cb_phase.COARSE),
                           ("thread", cb_phase.STREAMED_DECODE)]


def test_relift_lifts_a_second_streamed_load_after_the_cli_lift(fake_kq):
    """The CLI lift covers the first streamed load, and its install ends
    it. A second streamed load in the process (gmlx kld) lifts again, and
    its install ends that lift too."""
    import gmlx.serve.cb_phase as cb_phase

    cb_phase.note_lift()
    cb_phase.relift()                 # the CLI lift still holds
    cb_phase.end_lift()
    cb_phase.relift()
    cb_phase.end_lift()
    assert fake_kq.globals == [(50, 50), cb_phase.FINE, cb_phase.COARSE,
                               cb_phase.FINE]


def test_relift_keeps_the_user_pin(monkeypatch, fake_kq):
    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "200")
    cb_phase.relift()
    assert fake_kq.log == []


@pytest.mark.parametrize("on_language_model", [True, False])
@pytest.mark.parametrize("streamed", [True, False])
def test_the_depth_bench_plain_arm_decodes_on_the_caps_of_the_mtp_arm(
        on_language_model, streamed):
    """bench_tg_depth runs the plain arm of an owned drafter on a view of
    the target's language model and the MTP arm on the target: both decode
    on the target's caps, or the speedup it reports is off by the gap."""
    import mlx.nn as nn

    import gmlx.serve.cb_phase as cb_phase
    from gmlx.gen.benchmarks import _RawLogitsLM

    target = nn.Module()
    target.language_model = nn.Module()
    marked = target.language_model if on_language_model else target
    marked._kq_streaming = streamed
    plain = _RawLogitsLM(target)
    assert plain.lm is target.language_model
    assert cb_phase.decode_caps(plain) == cb_phase.decode_caps(target)


def test_serve_steps_keep_a_pin_or_the_switch(monkeypatch, held):
    """The user's pin of either cap, or GMLX_CB_PHASE=0, holds through
    every serve step: the flips do not install, and flips installed before
    write nothing."""
    pytest.importorskip("gmlx._vendor.mlx_vlm")
    import gmlx.serve.cb_phase as cb_phase

    key, fake = held
    ar = _stub_engine_steps(monkeypatch)
    assert cb_phase.install_cb_phase_flips() is False
    value = os.environ.pop(key)
    assert cb_phase.install_cb_phase_flips() is True
    monkeypatch.setenv(key, value)
    batch = object.__new__(ar.GenerationBatch)
    batch.model = _model(False)
    prompt = object.__new__(ar.PromptProcessingBatch)
    prompt.model = _model(True)
    ar.PromptProcessingBatch.prompt_step(prompt)
    ar.PromptProcessingBatch.generate(prompt)
    ar.GenerationBatch._step(batch)
    assert fake.log == []


def test_run_steps_keep_a_pin_or_the_switch(held):
    """The pin or the switch holds through each phase of run and chat."""
    import gmlx.serve.cb_phase as cb_phase

    _, fake = held
    assert cb_phase.install_cb_phase_steps() is False
    for model in (_model(True), _model(False)):
        assert list(cb_phase.phased_steps(iter(["t0", "t1"]), model)) == [
            "t0", "t1"]
    assert fake.log == []


def test_a_job_step_keeps_a_pin_or_the_switch(held):
    """A serve job step between decode steps writes no prefill caps under
    the pin or the switch."""
    from gmlx.serve import engine_jobs

    _, fake = held
    with engine_jobs._step_scope(None):
        pass
    assert fake.log == []


def test_a_chunked_prefill_keeps_a_pin_or_the_switch(held):
    """The chunked prefill of the speculative round and the depth bench's
    baseline writes no caps under the pin or the switch."""
    import mlx.core as mx

    from gmlx.gen.generation import _chunked_prefill_cache

    _, fake = held
    _chunked_prefill_cache(_lm, mx.array([[1, 2, 3, 4]]), 2, cache=[],
                           owner=_model(True))
    assert fake.log == []


def test_a_buffer_size_pin_holds_with_stream_experts(monkeypatch, fake_kq):
    """MLX_MAX_MB_PER_BUFFER alone is the user's pin too: the streaming
    lift fills in the ops cap beside it, and neither the end of the
    streamed install nor any phase writes over it."""
    from gmlx.commands.cli import _lift_live_cb_caps, _lift_stream_cb_caps

    import gmlx.serve.cb_phase as cb_phase

    monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "200")
    _lift_stream_cb_caps(["run", "m.gguf", "--stream-experts"])
    assert os.environ["MLX_MAX_OPS_PER_BUFFER"] == "400"
    assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "200"
    assert cb_phase.install_cb_phase_steps() is False
    _lift_live_cb_caps()
    cb_phase.end_lift()
    cb_phase.flip("prefill", _model(True))
    cb_phase.flip("decode", _model(True))
    assert fake_kq.log == []


def test_engine_threads_keep_their_own_caps(fake_kq):
    """Engines of a residency pool step on their own threads, and each
    runs on its own model's caps while the other holds its own. A thread
    that never flipped runs on the global caps."""
    import gmlx.serve.cb_phase as cb_phase

    both = threading.Barrier(2, timeout=5)
    seen = {}

    def engine(name, phase, model):
        cb_phase.flip(phase, model)
        both.wait()
        seen[name] = fake_kq.get_cb_caps()
        both.wait()

    threads = [threading.Thread(target=engine, args=a) for a in (
        ("resident", "decode", _model(False)),
        ("streamed", "decode", _model(True)))]
    for th in threads:
        th.start()
    for th in threads:
        th.join(10)
    assert seen == {"resident": cb_phase.RAM_DECODE,
                    "streamed": cb_phase.STREAMED_DECODE}
    assert fake_kq.get_cb_caps() == (50, 50)
    assert cb_phase._tl.caps is None


def test_a_repeat_flip_for_the_same_model_reads_nothing(monkeypatch, fake_kq):
    """The engine flips at every step. A repeat of the last phase for the
    last model returns before the caps are recomputed; a phase change or
    another model recomputes them."""
    import gmlx.serve.cb_phase as cb_phase

    picks = []
    monkeypatch.setattr(cb_phase, "decode_caps",
                        lambda m: (picks.append(("decode", id(m))), cb_phase.RAM_DECODE)[1])
    monkeypatch.setattr(cb_phase, "prefill_caps",
                        lambda m: (picks.append(("prefill", id(m))), cb_phase.FINE)[1])
    a, b = _model(False), _model(False)
    cb_phase.flip("decode", a)
    cb_phase.flip("decode", a)
    cb_phase.flip("decode", a)
    assert picks == [("decode", id(a))]
    cb_phase.flip("decode", b)
    assert picks == [("decode", id(a)), ("decode", id(b))]
    cb_phase.flip("prefill", b)
    cb_phase.flip("prefill", b)
    assert picks[-1] == ("prefill", id(b)) and len(picks) == 3
    cb_phase.lift()
    cb_phase.flip("prefill", b)
    assert len(picks) == 4
    # A model that died and a new one at its address are not the same.
    cb_phase.flip("decode", _model(False))
    cb_phase.flip("decode", _model(False))
    assert len(picks) == 6
    cb_phase.flip("decode", None)
    cb_phase.flip("decode", None)
    assert len(picks) == 7


def test_a_hold_keeps_the_fine_caps_through_the_threads_flips(fake_kq):
    """A hold puts FINE on a thread that holds decode caps. A decode or
    prefill flip on that thread and a restore of caps taken before the
    hold all keep FINE until the hold ends. Then the thread is back on its
    decode caps and record, so its next decode step sets nothing."""
    import gmlx.serve.cb_phase as cb_phase

    model = _model(False)
    cb_phase.flip("decode", model)
    before = cb_phase.snapshot()
    assert fake_kq.writes == [cb_phase.RAM_DECODE]
    with cb_phase.hold():
        assert fake_kq.writes == [cb_phase.RAM_DECODE, cb_phase.FINE]
        cb_phase.flip("prefill", model)
        cb_phase.flip("decode", model)
        cb_phase.restore(before)
        assert fake_kq.writes == [cb_phase.RAM_DECODE, cb_phase.FINE]
    assert cb_phase._tl.holds == 0
    assert fake_kq.writes == [cb_phase.RAM_DECODE, cb_phase.FINE,
                              cb_phase.RAM_DECODE]
    cb_phase.flip("decode", model)
    assert len(fake_kq.writes) == 3


def test_holds_nest_and_the_last_one_out_ends_them(fake_kq):
    """Holds nest on one thread; its own caps come back only when the
    outermost ends."""
    import gmlx.serve.cb_phase as cb_phase

    model = _model(False)
    cb_phase.flip("decode", model)
    with cb_phase.hold():
        with cb_phase.hold():
            pass
        cb_phase.flip("decode", model)
        assert cb_phase._tl.caps == cb_phase.FINE
    cb_phase.flip("decode", model)
    assert cb_phase._tl.caps == cb_phase.RAM_DECODE


def test_a_hold_keeps_a_pin_or_the_switch(held):
    """A hold writes no caps under the pin or the switch, and the flips in
    it write none either."""
    import gmlx.serve.cb_phase as cb_phase

    _, fake = held
    with cb_phase.hold():
        cb_phase.flip("decode", _model(False))
    assert fake.log == []
    assert cb_phase._tl.holds == 0


@pytest.mark.parametrize("service", ["image_service", "video_service"])
def test_a_served_media_job_after_a_chat_turn_runs_unwired_on_the_fine_caps(
        fake_kq, monkeypatch, service):
    """A chat turn's generator leaves the working set as the wired limit,
    and its engine decodes on (400, 100000), under which a MiniMax-H3-Image
    edit's encode held 43 GB more than on FINE and wired all it loaded.
    Each job on the image or video worker, a reserved block's included,
    runs with the wired limit at 0 on FINE however the chat engine flips
    and asks meanwhile, and the engine keeps its own decode caps. After
    the job the limit is the one the engine last asked for, and the worker
    thread holds no caps of its own."""
    import mlx.core as mx

    import gmlx.serve.cb_phase as cb_phase

    device = [0]

    def set_wired_limit(n, *_a, **_k):
        prev, device[0] = device[0], int(n)
        return prev

    monkeypatch.setattr(mx, "set_wired_limit", set_wired_limit)
    worker = importlib.import_module(f"gmlx.serve.{service}").WORKER
    model = _model(False)
    ws = 120_259_084_288
    mx.set_wired_limit(ws)
    cb_phase.flip("decode", model)

    engine_caps = []

    def engine_step():
        cb_phase.flip("decode", model)
        mx.set_wired_limit(ws)
        engine_caps.append(fake_kq.get_cb_caps())

    workers = set()

    def job():
        workers.add(threading.get_ident())
        seen = [(device[0], fake_kq.get_cb_caps())]
        engine = threading.Thread(target=engine_step)
        engine.start()
        engine.join(5)
        seen.append((device[0], fake_kq.get_cb_caps()))
        return seen

    from gmlx.memory import limits as mem_limits

    assert worker.submit(job).result(10) == [(0, cb_phase.FINE)] * 2
    assert device[0] == ws
    with worker.reserved():
        assert worker.run(job) == [(0, cb_phase.FINE)] * 2
    assert device[0] == ws and mem_limits._wired_down() is set_wired_limit
    assert engine_caps == [cb_phase.RAM_DECODE] * 2
    assert workers and not workers & fake_kq._own.keys()
    assert fake_kq.get_cb_caps() == cb_phase.RAM_DECODE
    assert cb_phase._tl.holds == 0


def _on_thread(fn):
    """``fn()`` on a new thread; returns its result or raises its error."""
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - to the caller
            out["error"] = e

    th = threading.Thread(target=run)
    th.start()
    th.join(10)
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_clear_thread_drops_the_caps_and_the_record(fake_kq):
    """A thread back on the global caps sets its caps again at its next
    flip, even to the caps it held before."""
    import gmlx.serve.cb_phase as cb_phase

    model = _model(False)
    cb_phase.flip("decode", model)
    cb_phase.clear_thread()
    assert fake_kq.get_cb_caps() == (50, 50)
    assert cb_phase.snapshot() == (None, None, False)
    cb_phase.flip("decode", model)
    assert fake_kq.writes == [cb_phase.RAM_DECODE] * 2
    assert fake_kq.get_cb_caps() == cb_phase.RAM_DECODE


def test_a_block_puts_back_the_threads_caps_or_none(fake_kq):
    """one_buffer and the verify lift run on their caps and then put back
    the thread's own caps; a thread with none goes back to the global
    caps. Another thread's hold changes neither."""
    import gmlx.serve.cb_phase as cb_phase

    me = threading.get_ident()
    with cb_phase.one_buffer():
        assert fake_kq.get_cb_caps() == cb_phase._WHOLE
    assert fake_kq.get_cb_caps() == (50, 50) and cb_phase._tl.caps is None
    # The table equals FINE, so the thread record tells the two apart.
    assert me not in fake_kq._own
    cb_phase.flip("prefill")
    entered, done = threading.Event(), threading.Event()

    def media_job():
        with cb_phase.hold():
            entered.set()
            done.wait(10)

    job = threading.Thread(target=media_job)
    job.start()
    assert entered.wait(10)
    try:
        with cb_phase.thread_caps((7, 7)) as lifted:
            assert lifted and fake_kq.get_cb_caps() == (7, 7)
    finally:
        done.set()
        job.join(10)
    assert fake_kq._own[me] == cb_phase.FINE
    assert cb_phase.snapshot() == ("prefill", cb_phase.FINE, False)


def test_a_block_in_a_hold_keeps_the_fine_caps(fake_kq):
    """The table equals FINE, so the thread record shows the hold set FINE
    as the thread's own caps and its end dropped them."""
    import gmlx.serve.cb_phase as cb_phase

    me = threading.get_ident()
    with cb_phase.hold():
        assert fake_kq._own[me] == cb_phase.FINE
        with cb_phase.thread_caps((7, 7)) as lifted:
            assert not lifted and fake_kq._own[me] == cb_phase.FINE
        with cb_phase.one_buffer():
            assert fake_kq._own[me] == cb_phase.FINE
    assert me not in fake_kq._own
    assert fake_kq.get_cb_caps() == (50, 50)


def test_speculative_rounds_move_only_their_threads_decode_caps(fake_kq):
    import gmlx.serve.cb_phase as cb_phase

    model = _model(False)
    cb_phase.flip("decode", model)

    def rounds():
        cb_phase.flip("decode", model)
        cb_phase.spec_rounds(True, model)
        return fake_kq.get_cb_caps()

    assert _on_thread(rounds) == cb_phase.FINE_DECODE
    assert fake_kq.get_cb_caps() == cb_phase.RAM_DECODE
    assert cb_phase.decode_caps(model) == cb_phase.RAM_DECODE


def _server_rounds(monkeypatch, fake_kq, model, tokens, seen, **kw):
    """owned_server_rounds of ``model`` over one fake round of ``tokens``;
    ``seen`` gets the caps each token was drafted on."""
    import mlx.core as mx

    import gmlx.spec.speculative as spec
    from test_mtp_preempt_resume import _EchoDrafter
    from test_mtp_width_cap import _FakeCache

    def fake_rounds(model, drafter, lm, prompt_cache, *, round_pos, **_):
        for i, t in enumerate(tokens):
            round_pos[:] = [i, len(tokens)]
            seen.append(fake_kq.get_cb_caps())
            yield t

    monkeypatch.setattr(spec, "_owned_decode_rounds", fake_rounds)
    return spec.owned_server_rounds(
        model, _EchoDrafter(cap=0), [_FakeCache(width=1)],
        mx.zeros((1, 4, 8)), first_bonus=5, sampler=None,
        shared_kv_states=None, prompt_tokens=None, greedy_sampling=True,
        max_tokens=20, **kw)


def test_an_abandoned_requests_rounds_leave_no_caps_on_the_engine_thread(
        monkeypatch, fake_kq):
    """The server abandons a finished request's generator at its last
    yield, and a dropped one mid-stream; either is finalized on whatever
    thread collects it. The engine thread's plain decode after each runs
    on the plain decode caps, and the finalizing thread keeps its own."""
    import gmlx.serve.cb_phase as cb_phase

    model = _model(False)
    seen: list = []
    cb_phase.flip("decode", model)
    done = _server_rounds(monkeypatch, fake_kq, model, [6, 7, 8], seen,
                          eos_token_ids={7})
    assert next(done)[0] == [6] and next(done)[0] == [7]
    cb_phase.flip("decode", model)
    assert fake_kq.get_cb_caps() == cb_phase.RAM_DECODE
    dropped = _server_rounds(monkeypatch, fake_kq, model, [9, 10, 11], seen)
    assert next(dropped)[0] == [9]
    cb_phase.flip("decode", model)
    assert fake_kq.get_cb_caps() == cb_phase.RAM_DECODE

    def finalize():
        dropped.close()
        done.close()
        return fake_kq.get_cb_caps()

    assert _on_thread(finalize) == (50, 50)
    cb_phase.flip("decode", model)
    assert fake_kq.get_cb_caps() == cb_phase.RAM_DECODE
    assert seen == [cb_phase.FINE_DECODE] * 3


def test_a_restore_of_no_caps_puts_the_thread_back_on_the_global_caps(
        fake_kq):
    """A job step on an engine thread that has not flipped yet prefills on
    FINE and then runs on the global caps again."""
    import gmlx.serve.cb_phase as cb_phase
    from gmlx.serve import engine_jobs

    with engine_jobs._step_scope(None):
        assert fake_kq.get_cb_caps() == cb_phase.FINE
    assert fake_kq.writes == [cb_phase.FINE]
    assert fake_kq.log[-1] == ("clear", None)
    assert fake_kq.get_cb_caps() == (50, 50)


@pytest.mark.parametrize("load", ["lift", "relift", "build"])
def test_a_load_on_a_thread_that_flipped_runs_on_the_global_caps(
        monkeypatch, fake_kq, load):
    """lift, relift and a pool's chat build drop the calling thread's own
    caps first, so a load after a fine-caps flip reads the lift's coarse
    caps, which reach only threads with none."""
    import gmlx.serve.cb_phase as cb_phase
    import gmlx.serve.residency_build as rb
    import gmlx.stream.table_stream as table_stream

    cb_phase.flip("prefill")
    seen = []
    if load == "lift":
        cb_phase.lift()
    elif load == "relift":
        cb_phase.note_lift()
        cb_phase.end_lift()
        cb_phase.relift()
    else:
        cb_phase.lift()
        cb_phase.flip("prefill")

        def stop(*_a, **_k):
            seen.append(fake_kq.get_cb_caps())
            raise LookupError

        monkeypatch.setattr(table_stream, "force_table_stream", stop)
        with pytest.raises(LookupError):
            rb._ChatBuild._build_chat(SimpleNamespace(), "k", "m.gguf", None,
                                      "chat", 0)
    seen.append(fake_kq.get_cb_caps())
    assert seen[0] == cb_phase.COARSE and cb_phase.snapshot() == (None, None, False)


def test_an_engine_thread_drops_its_caps_on_exit(monkeypatch, fake_kq):
    import gmlx.serve.cb_phase as cb_phase

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    rg = object.__new__(gen.ResponseGenerator)
    idents = []

    def run_impl():
        idents.append(threading.get_ident())
        cb_phase.flip("decode", _model(False))

    rg._run_impl = run_impl
    _on_thread(rg._run)
    assert fake_kq.writes == [cb_phase.RAM_DECODE]
    assert idents and idents[0] not in fake_kq._own
