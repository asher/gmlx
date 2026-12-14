"""Per-phase MLX command-buffer split caps, held per thread.

Decode on a model in RAM runs on RAM_DECODE, 400 ops per buffer with no
size cap: at the device's 50 MB cap a step's encode splits into enough
command buffers that submission blocks on in-flight drain, so the engine's
async lookahead hides nothing. GMLX_CB_FINE_DECODE=1 decodes on
FINE_DECODE, 50 ops with no size cap, instead. Deep prefill in RAM needs
fine buffers: a giant buffer keeps every layer's transients live at once
and can exhaust GPU memory on multi-thousand-token chunks. A streamed
model decodes the other way round. Its decode syncs on
the host at every layer to read the routing, so a layer's buffers all
commit before the sync whatever the caps, and finer buffers let the GPU
start each layer while the host still encodes it. It prefills on the fine
caps too: a coarse buffer keeps a finished layer's buffers in flight
while the next layer allocates.

MLX reads the caps on the thread that encodes, and kq.set_thread_cb_caps
gives one thread caps of its own, which win over the global table that
kq.set_cb_caps writes. The serve engine flips its own thread at prompt
steps (the prefill caps of the batch's model, below) and decode steps
(decode_caps),
and `gmlx run` (its bench too) and `gmlx chat` wrap the token-step
generators the same way. The engines of a residency pool each step on
their own thread, so a model in RAM and a streamed one decoding at once
keep their own caps. GMLX_CB_PHASE=0, or the user's own
MLX_MAX_OPS_PER_BUFFER or MLX_MAX_MB_PER_BUFFER, sets no thread caps in
any phase.

A prefill on FINE starves a decode on another engine of the process, so
while another thread is in its decode phase, a thread's prefill flips to
beside_caps(model): for a model in RAM the decode ops count of its model,
with buffers of at most BESIDE_DECODE_MB or the MB that GMLX_CB_BESIDE_MB
sets, and for a streamed model its prefill caps. The size cap is priced
against this Mac's free memory (``gmlx.gen.prefill_decay.beside_cap_mb``):
when its transient does not fit, the prefill takes a smaller cap, down to
128 MB, and below that FINE. Each prefill step checks again: a prefill
that started alone moves to them when a neighbor starts to decode, and
back to FINE when the last one stops, and the cap follows the memory
free at each step. A prefill alone keeps FINE.

The size cap trades the decode beside a prefill against the prefill's
transient memory. Dolphin 8B, which decoded at about 75 tokens per
second alone, decoded at these while Qwen3.8-27B prefilled 8192 tokens
beside it, two rounds a cap: 3.11 and 3.41 at 256 MB, 4.43 and 4.43 at
512, 5.90 and 6.00 at 1024, 8.64 and 8.72 at 2048, and 7.65 and 7.66
with no size cap. The prefill took 11.6 to 13.1 s at each. A 32768-token
Qwen3.8-27B prefill in 2048-token chunks peaked over FINE by 0.79 GiB at
128 MB, 1.78 at 256, 4.18 at 512, 8.82 at 1024, 19.06 at 2048 and 48.46
with no size cap. At 2048 the decode is fastest, with less than half the
transients of no size cap. Over 8192 and 32768-token prompts in 512 and
2048-token chunks, the transient over FINE was at most 10.18 times the
cap on Gemma 4 26B-A4B Q6_K (a MoE), 9.8 on Qwen3.8-27B Q4_K_S, 8.19 on
Qwen3.5-9B Q8_0 (a hybrid) and 6.95 on Qwen3-8B Q8_0, and the pricing
takes 12. Smaller chunks shrank it far less than smaller caps on the 27B
at 32768 tokens (15.08 GiB at 2048 MB in 512-token chunks), so the
pricing steps the cap down and leaves the chunk be.

A thread is in its decode phase from its decode flip until it flips to
prefill, its engine goes idle (idle), its `gmlx run` or `gmlx chat` reply
ends, it enters a hold, it drops its caps (clear_thread), or its thread
ends.

What sets a thread's caps, and how each meets the threads in decode:

  flip("decode")      decode_caps(model); the thread is in decode
  flip("prefill")     prefill_caps(model) alone, beside_caps(model) beside
                      a thread in decode, its size cap priced against the
                      free memory; checked again at each step
  idle                an engine with no request in flight leaves decode
  phased_steps        flips as the engine does; its end takes out the
                      decode entry its first token made
  hold                FINE for the block; the thread leaves decode
  spec_rounds         FINE_DECODE for a decoding thread's rounds
  thread_caps         a block's own caps (one_buffer, the verify lift)
  snapshot, restore   a job's flips, then the caps from before
  clear_thread        no caps of its own; the thread leaves decode
  lift, end_lift      the global table, for a streamed load

GMLX_CB_PHASE=0 and the user's pin set no thread caps in any of them.

The CLI lifts the global caps to COARSE for the load of a streamed model,
and the streamed install ends the lift (end_lift), so no phase of a
streamed model runs on the lift, with GMLX_CB_PHASE=0 too. A lift reaches
only threads with no caps of their own, so a thread drops its own
(clear_thread) before it loads.

A served image or video job runs its forwards on its own worker thread,
beside the engines, on thousands of rows at once: an encode, a DiT step,
a VAE pass. A MiniMax-H3-Image edit's encode on the decode caps held
43 GB more than on FINE. The job runs under hold, which keeps FINE on its
thread until it ends.
"""

from __future__ import annotations

import contextlib
import os
import threading
import weakref

from gmlx.envflags import env_int

COARSE = (400, 100000)
FINE = (50, 50)  # the MLX device defaults on a Max or Ultra chip
# Decode caps of a model in RAM. FINE_DECODE, 50 ops with no size cap,
# decodes within spread of COARSE on M3 Max and M5 Max and 4 to 8 pct
# slower on M1 Ultra, so every chip decodes on COARSE.
RAM_DECODE = COARSE
FINE_DECODE = (50, 100000)
# Decode caps of a model whose experts stream from the drive. On DeepSeek
# V4.1 Flash served streamed, (50, 50) decoded 0.63 ms per token faster
# than (400, 100000), output identical.
STREAMED_DECODE = FINE
# Prefill caps of a model whose experts stream from the drive. On DeepSeek
# V4.1 Flash served streamed, an 8k prompt on (400, 100000) wired 13 GiB
# within a quarter second and left 5.4 GB of pages free.
STREAMED_PREFILL = FINE
# The buffer size cap, in MB, of a prefill of a model in RAM beside a
# decode, unless GMLX_CB_BESIDE_MB sets another. The module docstring has
# the decode beside a prefill and the prefill's transients by cap. A
# 32768-token prefill of Qwen3.8-27B in RAM, in 2048-token chunks, peaked
# at 19.77 GiB on FINE, 38.83 on (400, 2048) and 68.23 on RAM_DECODE.
BESIDE_DECODE_MB = 2048

_FLAG = "_gmlx_cb_phase"
_STREAMED_ATTR = "_gmlx_cb_streamed"
_ENV_CAPS = ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
# The kq calls the caps take. An older kq has no thread caps, and the
# phase caps stay off with it.
_KQ_CALLS = ("set_cb_caps", "set_thread_cb_caps", "clear_thread_cb_caps")
_UNSET = object()
# Process-wide: the kq module, the CLI's lift, pre_lift, the global caps
# end_lift sets back while a lift holds, decoders, each thread in its
# decode phase with the generation of its entry, gen, the last generation
# given, epoch, a count of the changes to decoders, and ended, the decode
# entries of the replies that ended, for the next holder of _DECODE_LOCK
# to take out.
_state: dict = {"kq": None, "lifted": False, "pre_lift": None,
                "decoders": {}, "gen": 0, "epoch": 0, "ended": []}
# The phase a hold records, which no engine flips to.
_HOLD = "hold"
# lift and end_lift on separate threads: the global write and pre_lift go
# together.
_LOCK = threading.Lock()
# Guards decoders, gen and epoch: every change to them, and every read of
# decoders, holds it. A reply's end takes no lock. The cycle collector
# finalizes an abandoned reply on whichever thread it runs on, which can
# be one inside a locked section, and a thread that waited on the lock
# there would wait on itself. The end appends to ended, and the next
# holder takes it out.
_DECODE_LOCK = threading.Lock()


class _Thread(threading.local):
    """One thread's record. caps: the caps kq holds for the thread, None
    when it has none and reads the global table. model: a weak reference
    to the model the caps were last set for, None for a flip without a
    model, _UNSET when the last set had no model. holds: the hold blocks
    the thread is in. spec: its speculative rounds are on. epoch: the
    epoch its last prefill flip read alone, None when the flip found a
    thread in decode or its caps were set otherwise."""

    phase: str | None
    caps: tuple[int, int] | None
    model: object
    holds: int
    spec: bool
    epoch: int | None

    def __init__(self):
        self.phase = None
        self.caps = None
        self.model = _UNSET
        self.holds = 0
        self.spec = False
        self.epoch = None


_tl = _Thread()


def _kq():
    if _state["kq"] is None:
        try:
            import mlx_kquant as kq
            ok = all(hasattr(kq, name) for name in _KQ_CALLS)
            _state["kq"] = kq if ok else False
        except ImportError:
            _state["kq"] = False
    return _state["kq"]


def _put(kq, caps) -> None:
    """Give this thread ``caps``, or for None none of its own."""
    if caps is None:
        kq.clear_thread_cb_caps()
    else:
        kq.set_thread_cb_caps(*caps)
    _tl.caps = caps


def _in_decode(on: bool) -> None:
    """Put this thread in its decode phase, under a new generation, or
    take it out."""
    me = threading.current_thread()
    with _DECODE_LOCK:
        _drain()
        decoders = _state["decoders"]
        if (me in decoders) == on:
            return
        if on:
            _state["gen"] += 1
            decoders[me] = _state["gen"]
        else:
            del decoders[me]
        _state["epoch"] += 1


def _entry() -> tuple[threading.Thread, int] | None:
    """This thread's decode entry, the thread and the generation it
    entered its decode phase under, or None out of it."""
    me = threading.current_thread()
    with _DECODE_LOCK:
        gen = _state["decoders"].get(me)
    return None if gen is None else (me, gen)


def _end_decode(entry: tuple[threading.Thread, int]) -> None:
    """A reply's decode entry ended: record it for the next holder of
    _DECODE_LOCK to take out. Takes no lock, so a collection inside a
    locked section can run it."""
    _state["ended"].append(entry)


def _drain() -> None:
    """Take each ended entry's thread out of its decode phase, unless the
    thread entered it again since, under a newer generation. The caller
    holds _DECODE_LOCK."""
    ended, decoders = _state["ended"], _state["decoders"]
    while ended:
        thread, gen = ended.pop()
        if decoders.get(thread) == gen:
            del decoders[thread]
            _state["epoch"] += 1


def _beside_decode() -> tuple[bool, int]:
    """Whether another live thread is in its decode phase, and the epoch
    the answer holds for. A thread that ended in its decode phase is
    dropped."""
    me = threading.current_thread()
    with _DECODE_LOCK:
        _drain()
        decoders = _state["decoders"]
        dead = [t for t in decoders if not t.is_alive()]
        for t in dead:
            del decoders[t]
        if dead:
            _state["epoch"] += 1
        return any(t is not me for t in decoders), _state["epoch"]


def idle() -> None:
    """This thread's engine has no request in flight, so it is in no
    decode phase. Its caps stay. The serve engine calls it each time it
    waits for a request with none in flight."""
    _in_decode(False)


def snapshot() -> tuple:
    """This thread's phase and caps, and whether it is in its decode
    phase, for :func:`restore`. An engine that went idle keeps the decode
    phase and caps of its last step but is in no decode phase."""
    me = threading.current_thread()
    with _DECODE_LOCK:
        _drain()
        decoding = me in _state["decoders"]
    return _tl.phase, _tl.caps, decoding


def restore(saved: tuple) -> None:
    """Put back on this thread the phase and caps a :func:`snapshot`
    recorded, or no caps of its own when it recorded none, and the thread
    in or out of its decode phase as it was then. A hold keeps FINE."""
    ph, caps, decoding = saved
    if caps is not None:
        _in_decode(decoding and not _tl.holds)
        _set(caps, ph)
    elif not _tl.holds:
        clear_thread()


def clear_thread() -> None:
    """Drop this thread's caps, so it runs on the global caps, and its
    record, so its next flip sets its caps again. A thread calls it before
    a load, and an engine thread on exit."""
    _in_decode(False)
    if _tl.caps is not None:
        kq = _kq()
        if kq:
            _put(kq, None)
    _tl.phase, _tl.caps, _tl.model, _tl.epoch = None, None, _UNSET, None


def _streamed(model) -> bool:
    """The install's streaming verdict for ``model``, read once per model."""
    if model is None:
        return False
    streamed = getattr(model, _STREAMED_ATTR, None)
    if streamed is not None:
        return streamed
    from gmlx.stream.expert_streaming import experts_streamed

    streamed = bool(experts_streamed(model))
    try:
        object.__setattr__(model, _STREAMED_ATTR, streamed)
    except (AttributeError, TypeError):
        pass
    return streamed


def decode_caps(model) -> tuple[int, int]:
    """The decode caps for ``model``: STREAMED_DECODE when its experts
    stream from the drive, RAM_DECODE otherwise (FINE_DECODE under
    GMLX_CB_FINE_DECODE=1, or in this thread's speculative rounds)."""
    if _streamed(model):
        return STREAMED_DECODE
    if os.environ.get("GMLX_CB_FINE_DECODE") == "1" or _tl.spec:
        return FINE_DECODE
    return RAM_DECODE


def spec_rounds(on: bool, model=None) -> None:
    """Speculative rounds of ``model`` start or end on this thread. They
    decode on FINE_DECODE: a round's host work is one large graph, and the
    GPU starts on its first 50 ops while the host encodes the rest. Plain
    decode keeps RAM_DECODE, as the rounds do under GMLX_SPEC_CB_FINE=0."""
    on = bool(on) and os.environ.get("GMLX_SPEC_CB_FINE", "1") != "0"
    if _tl.spec == on:
        return
    _tl.spec = on
    if _tl.phase == "decode" and _live():
        _set(decode_caps(model), "decode", model)


def beside_top_caps(model) -> tuple[int, int]:
    """The most a prefill of ``model`` beside a decode takes: for a model
    in RAM the ops count of decode_caps(model), with buffers of at most
    BESIDE_DECODE_MB, or GMLX_CB_BESIDE_MB when that is a positive whole
    number of MB, and for a streamed model prefill_caps(model)."""
    if _streamed(model):
        return prefill_caps(model)
    ops, mb = decode_caps(model)
    cap = env_int("GMLX_CB_BESIDE_MB", BESIDE_DECODE_MB)
    return ops, min(mb, cap if cap > 0 else BESIDE_DECODE_MB)


def beside_caps(model) -> tuple[int, int]:
    """The caps of a prefill of ``model`` beside a decode: beside_top_caps
    with the size cap this Mac's free memory prices
    (``gmlx.gen.prefill_decay.beside_cap_mb``), or prefill_caps(model)
    when it prices none."""
    if _streamed(model):
        return prefill_caps(model)
    from gmlx.gen.prefill_decay import beside_cap_mb

    ops, top = beside_top_caps(model)
    mb = beside_cap_mb(top)
    return prefill_caps(model) if mb is None else (ops, mb)


def prefill_caps(model) -> tuple[int, int]:
    """The prefill caps for ``model``: STREAMED_PREFILL when its experts
    stream from the drive, FINE otherwise."""
    return STREAMED_PREFILL if _streamed(model) else FINE


def _ref(model):
    """A weak reference to ``model``, None for no model, _UNSET for an
    object that takes no weak reference (no repeat shortcut for it)."""
    if model is None:
        return None
    try:
        return weakref.ref(model)
    except TypeError:
        return _UNSET


def _same_model(model) -> bool:
    """``model`` is the model this thread's caps were last set for."""
    ref = _tl.model
    if ref is None:
        return model is None
    if not isinstance(ref, weakref.ref):
        return False                    # _UNSET: no repeat shortcut
    return model is not None and ref() is model


def _set(caps: tuple[int, int], ph: str | None, model=_UNSET,
         epoch: int | None = None) -> None:
    """Give this thread ``caps``. Dedupes on the caps it holds, so a phase
    change that keeps the caps costs nothing and a model change that moves
    them under one phase still applies. Records the phase, the model it
    was set for and the epoch a prefill flip read alone. While the thread
    is in a hold block, every set is of FINE and records the hold's
    phase."""
    if _tl.holds:
        caps, ph = FINE, _HOLD
    if _tl.caps != caps:
        kq = _kq()
        if not kq:
            return
        _put(kq, caps)
    _tl.phase = ph
    _tl.model = _UNSET if model is _UNSET else _ref(model)
    _tl.epoch = epoch


def _set_global(caps: tuple[int, int]) -> tuple[int, int] | None:
    """Write ``caps`` to the global table, which every thread with no caps
    of its own reads. Returns the global caps before, None when not known.
    The caller holds _LOCK."""
    kq = _kq()
    if not kq:
        return None
    held = kq.set_cb_caps(*caps)
    return None if held is None else (int(held[0]), int(held[1]))


def env_caps_set() -> bool:
    """MLX_MAX_OPS_PER_BUFFER or MLX_MAX_MB_PER_BUFFER is set, by the
    user or by the CLI's streaming lift."""
    return any(os.environ.get(k) for k in _ENV_CAPS)


def _user_pinned() -> bool:
    return env_caps_set() and not _state["lifted"]


def _live() -> bool:
    """The phase caps apply: GMLX_CB_PHASE is not 0 and the user pinned
    no caps."""
    return os.environ.get("GMLX_CB_PHASE", "1") != "0" and not _user_pinned()


def flip(phase: str, model=None) -> None:
    """Set this thread's caps for ``phase``: decode_caps(model) for
    decode, and for prefill prefill_caps(model), or beside_caps(model)
    while another thread is in its decode phase. A decode flip puts the
    thread in its decode phase, outside a hold, and a prefill flip takes
    it out. A repeat of the last phase for the last model returns at once,
    a prefill's only when it ran alone and no thread has entered or left
    its decode phase since: the engine flips at every step. A prefill
    beside a decode checks again at each step, so a neighbor whose thread
    ended in its decode phase is dropped."""
    decode = phase == "decode"
    _in_decode(decode and not _tl.holds)
    if _tl.phase == phase and _same_model(model) and (
            decode or _tl.epoch == _state["epoch"]):
        return
    if not _live():
        return
    if decode:
        _set(decode_caps(model), phase, model)
        return
    beside, epoch = _beside_decode()
    if beside:
        _set(beside_caps(model), phase, model)
    else:
        _set(prefill_caps(model), phase, model, epoch)


@contextlib.contextmanager
def hold():
    """Keep FINE on this thread for the block, whatever phase it flips to
    meanwhile, for a served image or video job's forwards on its worker
    thread. Blocks nest. Other threads keep their own caps. When the
    outermost block ends, the thread is back on its caps and record from
    before it, or on none of its own. Nothing under the user's pin or
    GMLX_CB_PHASE=0, or without kq."""
    kq = _kq()
    if not _live() or not kq:
        yield
        return
    outer = _tl.holds == 0
    saved = (_tl.phase, _tl.caps, _tl.model)
    _in_decode(False)
    _tl.holds += 1
    try:
        _set(FINE, _HOLD)
        yield
    finally:
        _tl.holds -= 1
        if outer:
            phase, caps, model = saved
            if _tl.caps != caps:
                _put(kq, caps)
            _tl.phase, _tl.model, _tl.epoch = phase, model, None


@contextlib.contextmanager
def thread_caps(caps: tuple[int, int]):
    """Run the block on ``caps`` on this thread, then put back the
    thread's caps from before it, or none of its own. Yields True when it
    set them, and False when the caps stay: in a hold, under the user's
    pin or GMLX_CB_PHASE=0, or without kq. Nothing inside may flip a
    phase."""
    kq = _kq()
    if _tl.holds or not _live() or not kq:
        yield False
        return
    saved = _tl.caps
    if saved != caps:
        _put(kq, caps)
    try:
        yield True
    finally:
        if _tl.caps != saved:
            _put(kq, saved)


# Caps no single submission reaches.
_WHOLE = (1 << 20, 1 << 20)


@contextlib.contextmanager
def one_buffer():
    """Each submission this thread makes inside goes to the GPU as one
    command buffer. MLX holds the host while ten buffers are in flight, so
    a submission the phase caps would cut into many waits once, not once
    a buffer. The thread's caps are put back at the end. The caps stay in
    a hold, under the user's pin, GMLX_CB_PHASE=0 or without kq. Nothing
    inside may flip a phase."""
    with thread_caps(_WHOLE):
        yield


def lift() -> None:
    """Set the coarse caps in the global table for the load of a
    streaming placement from config, which the argv lift does not cover.
    The calling thread drops its own caps first, so its load runs on the
    lift; other threads keep theirs. The global caps from before are the
    ones end_lift sets back."""
    clear_thread()
    with _LOCK:
        prev = _set_global(COARSE)
        if _state["pre_lift"] is None:
            _state["pre_lift"] = prev


def note_lift() -> None:
    """The CLI entry lifted the env caps for a streaming placement, with
    neither cap set before it. A cap set before that lift is the user's
    pin. MLX reads the env once, into the global table, so no caps from
    before the lift exist: end_lift sets FINE, the caps of every phase of
    a streamed model and the device defaults on a Max or Ultra chip."""
    _state["lifted"] = True
    _state["pre_lift"] = FINE


def end_lift() -> None:
    """End the lift at the end of a streamed install: set back the global
    caps from before it. Nothing when no lift holds, as under the user's
    pin."""
    with _LOCK:
        pre, _state["pre_lift"] = _state["pre_lift"], None
        if pre is not None:
            _set_global(pre)


def relift() -> None:
    """Lift again for a later streamed load in one process: the CLI entry
    lifted for the first load, and that install ended the lift. The
    calling thread drops its own caps either way. No lift while one holds,
    and none without a CLI lift (the user's pin, or a placement from
    config, which lifts through ``lift``)."""
    clear_thread()
    if _state["lifted"] and _state["pre_lift"] is None:
        lift()


def lift_load() -> None:
    """Lift for the load of a streamed build in a running server, on the
    thread that runs it, as the CLI lifts for its loads: again after the
    CLI's lift ended (``relift``), or for a placement from config
    (``lift``). The install, or the end of the load, ends it. Nothing
    under the user's pin or GMLX_CB_PHASE=0."""
    if not _live():
        return
    if _state["lifted"]:
        relift()
    else:
        lift()


# The engine step methods install_cb_phase_flips wraps, as (class in the
# copied mlx-vlm ar module, method, phase).
FLIP_MODULE = "gmlx._vendor.mlx_vlm.generate.ar"
FLIP_TARGETS = (("GenerationBatch", "_step", "decode"),
                ("SpeculativeGenerationBatch", "next", "decode"),
                ("PromptProcessingBatch", "prompt_step", "prefill"),
                # generate() runs the last prompt columns, and the whole
                # prefill of a prompt that never reaches prompt_step.
                ("PromptProcessingBatch", "generate", "prefill"))
# The generate_step functions install_cb_phase_steps wraps, as (module,
# name): mlx-lm's plain and speculative loops, mlx-vlm's ar loop and the
# binding of it that stream_generate calls, and gmlx's speculative loop.
STEP_TARGETS = (("gmlx._vendor.mlx_lm.generate", "generate_step"),
                ("gmlx._vendor.mlx_lm.generate", "speculative_generate_step"),
                ("gmlx._vendor.mlx_vlm.generate.ar", "generate_step"),
                ("gmlx._vendor.mlx_vlm.generate.dispatch", "generate_step"),
                ("gmlx.spec.speculative", "stream_speculative"))


def install_cb_phase_flips() -> bool:
    """Wrap the mlx-vlm engine's step entrypoints with phase flips."""
    if not _live():
        return False
    if not _kq():
        return False
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.upstream.patching import link, wrapped_with

    if wrapped_with(ar.GenerationBatch._step, _FLAG):
        return True

    def _wrap(cls, name, phase):
        orig = getattr(cls, name)

        def wrapped(self, *args, **kwargs):
            flip(phase, getattr(self, "model", None))
            return orig(self, *args, **kwargs)

        wrapped.__name__ = orig.__name__
        setattr(cls, name, link(wrapped, orig, _FLAG))

    for cls, name, phase in FLIP_TARGETS:
        _wrap(getattr(ar, cls), name, phase)
    return True


def phased_steps(gen, model=None):
    """Iterate a token-step generator on flip's prefill caps for ``model``
    through its prefill and decode_caps(model) from the first token on. The generator
    body runs on the first next(), so the prefill flip happens here, not
    at call. Closing this generator closes the wrapped one at once, so its
    own cleanup, such as a speculative loop's mid-round cache rollback,
    runs before the caller goes on. Its end takes the thread out of the
    decode phase its first token put it in, whichever thread ends it. A
    thread that has entered its decode phase again since, for a newer
    reply, stays in. The end records the entry without a lock, and the
    next flip, idle, hold or clear_thread on any thread takes it out."""
    flip("prefill", model)
    entry, first = None, True
    try:
        for item in gen:
            if first:
                first = False
                flip("decode", model)
                entry = _entry()
            yield item
    finally:
        if entry is not None:
            _end_decode(entry)
        # The collector can run this on a thread that holds _DECODE_LOCK,
        # so no cleanup of the wrapped generator may take it.
        close = getattr(gen, "close", None)
        if close is not None:
            close()


def _model_arg(args, kwargs):
    """The model a generate_step call drives: its first module argument
    (mlx-lm and mlx-vlm take the prompt first, gmlx's loop the model)."""
    import mlx.nn as nn

    for a in args:
        if isinstance(a, nn.Module):
            return a
    return kwargs.get("model")


def install_cb_phase_steps() -> bool:
    """Wrap the generate_step functions the CLI generate path drives
    (mlx-lm's plain and speculative loops, mlx-vlm's ar loop and the
    binding of it that stream_generate calls, and gmlx's own speculative
    loop, stream_speculative) in phased_steps."""
    if not _live():
        return False
    if not _kq():
        return False
    import importlib

    from gmlx.upstream.patching import wrapped_with

    for modname, name in STEP_TARGETS:
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        orig = getattr(mod, name, None)
        if orig is None or wrapped_with(orig, _FLAG):
            continue

        def wrapped(*args, _orig=orig, **kwargs):
            return phased_steps(_orig(*args, **kwargs),
                                _model_arg(args, kwargs))

        setattr(wrapped, _FLAG, True)
        wrapped.__name__ = orig.__name__
        wrapped.__doc__ = orig.__doc__
        setattr(wrapped, "__wrapped__", orig)
        setattr(mod, name, wrapped)
    return True
