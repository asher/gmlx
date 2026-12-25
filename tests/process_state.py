"""Process-wide state each test hands back as it found it.

CLI and library entry points that tests run change the whole process:
``gmlx distill`` and ``gmlx train`` turn MLX_ENABLE_TF32 off for their own
run, ``gmlx serve`` exports its settings, ``--stream-cpu`` lifts the MLX
command buffer caps, the umbrella replaces ``warnings.formatwarning``, and
library entry points set the MLX default device, seed the RNG, set the
memory, cache and wired limits and the mlx-kquant command buffer caps,
global and the test thread's own, and rebind ``mx.set_wired_limit``,
over the recorder of the limit MLX holds, which goes on at session start.
The caps come back with the test thread's phase and caps in
``gmlx.serve.cb_phase``, since a flip to the caps a thread already holds
sets nothing, with its record of the CLI's caps lift, and with the
threads it counts in their decode phase, which set a prefill's caps.

Python-side copies of those settings come back with them: the
``wired_limit`` context in ``mlx_lm.generate`` and ``mlx_lm.utils``, which
the streaming and CPU device setups rebind, ``mx.device_info``, which
``--stream-cpu`` rebinds to the GPU's answer, the free-RAM read of the
copied ``apc``, which the APC manager build rebinds to the mach counters
(the simulated host reports those, the stock read sees the real one),
the render functions and input builders of the copied mlx-vlm, which
``load_vlm_model`` and the serve patches wrap (each test module hands
these back too, for the module fixtures that load a VLM), the phase
flip layers ``gmlx.serve.cb_phase`` puts on the generate step functions
and engine step methods, which a CLI run installs for the rest of the
process (only those layers come off: a layer another installer added
stays with its class flag, since that installer runs once per process
and would not wrap again), the limits the
serve governor saved when it armed its throttle, the cache limit the
server noted for the prefill decay, the table stream's latch and its
declared installs, the reading of the memory wired outside the process
that the first load takes for the wired cap, the MLX memory limit the
cap replaced, the wired limit its recorder last saw reach MLX, and the
prefill decay's weight registries (untracked and
streamed bytes, their owners, the open build credits), which a build
leaves keyed to a model the next test never holds. A governor state
that outlives the test goes back to the saved limits it held when the
test started, and one the test created goes back to unarmed, as the MLX
limits go back to their values from before the test.

Known exclusion: the rest of a governor state (its band, the halved
prefill step and the clamped width) stays as the test left it. The next
tick in a band that throttles arms the limits again, and the next tick in
the green band undoes the rest.

``capture`` and ``restore`` bracket every test (tests/conftest.py), and
a wider fixture that brackets its own setup with them calls ``hold``
after it. MLX reads MLX_ENABLE_TF32 and the command buffer caps once, at
the first matmul and the first command buffer, so ``start_session`` also
runs one small GPU matmul: the process keeps the session's settings even
when a test changes the environment before its own first matmul.

mlx-kquant reads most of its KQ_* keys once too, each at the first call
of the kernel route that reads it, and there is no one call that reaches
them all. ``note_kq_env`` records instead each such key a test sets,
changes or removes, and the end-of-run check fails on any: that test
decided the key for the rest of the run, or found it already decided.
A class, module or session fixture sets up before the capture of any
test that uses it, so its setup and its teardown are recorded under the
fixture's name, and ``note_kq_env_left`` compares the end of the run with
the session start.
"""

from __future__ import annotations

import importlib
import os
import queue
import sys
import threading
import warnings
import weakref

import mlx.core as mx

SESSION: dict = {}

# First value each setter replaced in the current test, and the RNG key
# before the test's first seed.
_prior: dict = {}
_setters: dict = {}

_LIMITS = ("set_memory_limit", "set_cache_limit", "set_wired_limit")
# pytest sets it per phase and removes it after each one.
_ENV_SKIP = ("PYTEST_CURRENT_TEST",)
# The modules whose wired_limit context gmlx rebinds. Imported at session
# start, so restore holds the stock context even when the test that first
# imports one also rebinds it.
_WIRED_LIMIT_MODULES = ("gmlx._vendor.mlx_lm.generate", "gmlx._vendor.mlx_lm.utils")
# The module whose _free_ram_bytes the APC manager build rebinds, imported
# at session start for the same reason.
_APC_MODULE = "gmlx._vendor.mlx_vlm.apc"
# The copied mlx-vlm functions load_vlm_model and the serve patches wrap,
# as (module, name): the render functions, then the input builders the
# single-BOS fix wraps, in the modules of its _BINDINGS and
# _COUNT_BINDINGS. Their modules are imported at session start for the
# same reason.
_VLM_BINDINGS = (
    ("gmlx._vendor.mlx_vlm.prompt_utils", "get_chat_template"),
    ("gmlx._vendor.mlx_vlm.prompt_utils", "apply_chat_template"),
    ("gmlx._vendor.mlx_vlm.utils", "process_inputs"),
    ("gmlx._vendor.mlx_vlm.server.generation", "prepare_inputs"),
    ("gmlx._vendor.mlx_vlm.generate.dispatch", "prepare_inputs"),
    ("gmlx._vendor.mlx_vlm.server.anthropic", "prepare_inputs"),
    ("gmlx._vendor.mlx_vlm.server.openai", "prepare_inputs"),
)
_MISSING = object()
# The module that names the step functions and methods its installs wrap.
_CB_PHASE_MODULE = "gmlx.serve.cb_phase"
# Every serve governor state the session creates.
_governor_states: weakref.WeakSet = weakref.WeakSet()
# KQ_* keys mlx-kquant reads at each call. A key it reads once and keeps
# is any other, so a key a new test sets fails the end-of-run check until
# the kq source shows it is read at each call and it joins this set.
# KQ_FUSED_DIRECT_ANY: kq_env_flag at each direct_reset of a fused record
# (src/kquant_fused_graph.cpp), live while kq's env cache is off, which
# conftest's _kq_env_reads_live sets after each test.
# KQ_HC_MIX_FN, KQ_HC_EPI_LPR, KQ_HC_EPI_MMA, KQ_HC_FRONT_MMA,
# KQ_HC_FRONT_FN_NO, KQ_HC_FRONT_FN_SPS: kq_env_lever_from at each
# hc_lowrank_mix dispatch (src/kquant_hc_lowrank.cpp), live the same way.
# KQ_SKINNY_MMA: kq_env_flag at each skinny matmul
# (src/kquant_skinny_mv.cpp), live the same way.
_KQ_READ_EACH_CALL = frozenset({"KQ_GQA_NAX", "KQ_SWITCH_GEMM_MIN_ROWS",
                                "KQ_FUSED_DIRECT_ANY", "KQ_HC_MIX_FN",
                                "KQ_HC_EPI_LPR", "KQ_HC_EPI_MMA",
                                "KQ_HC_FRONT_MMA", "KQ_HC_FRONT_FN_NO",
                                "KQ_HC_FRONT_FN_SPS", "KQ_SKINNY_MMA"})
# (test node id, key) for each other KQ_* key a test set, changed or
# removed.
KQ_TOUCHED: list = []


def _gpu() -> bool:
    return not os.environ.get("KQUANT_FORCE_CPU") and mx.metal.is_available()


def _record(name: str, fn):
    def setter(*args, **kwargs):
        prev = fn(*args, **kwargs)
        _prior.setdefault(name, prev)
        return prev

    setter._gmlx_test_recorder = fn
    return setter


def _record_seed(fn):
    def seed(*args, **kwargs):
        _prior.setdefault("rng", mx.random.state[0])
        return fn(*args, **kwargs)

    seed._gmlx_test_recorder = fn
    return seed


def _track_governor_states() -> None:
    from gmlx.memory import policy

    cls = policy._GovState
    init = cls.__init__
    if getattr(init, "_gmlx_test_recorder", None) is not None:
        return

    def tracked(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _governor_states.add(self)

    tracked._gmlx_test_recorder = init
    cls.__init__ = tracked


def start_session() -> None:
    """Record the session-start environment and default device, wrap the
    MLX limit setters and the RNG seed so a test's changes can be undone,
    and pin MLX's once-per-process reads to the session environment."""
    SESSION["env"] = dict(os.environ)
    SESSION["device"] = str(mx.default_device())
    from gmlx.upstream.patching import root

    for name in _LIMITS:
        fn = getattr(mx, name)
        if name == "set_wired_limit":
            fn = root(fn)
        _setters[name] = fn
        setattr(mx, name, _record(name, fn))
    # The single front door on ``mx.set_wired_limit`` goes on over the
    # session recorder, so every capture holds it and ``_setters`` keeps the
    # underlying MLX setter even if a directory conftest imported limits first.
    lim = importlib.import_module("gmlx.memory.limits")
    lim.cover_outside_asks()
    _setters["seed"] = mx.random.seed
    mx.random.seed = _record_seed(mx.random.seed)
    # Held here, since a test may stand a stub in for mlx_kquant.
    try:
        import mlx_kquant as kq

        _setters.update({name: getattr(kq, name) for name in (
            "get_cb_caps", "set_cb_caps", "set_thread_cb_caps",
            "clear_thread_cb_caps")})
    except (ImportError, AttributeError):
        pass
    vlm = tuple(dict.fromkeys(m for m, _ in _VLM_BINDINGS))
    for name in _WIRED_LIMIT_MODULES + (_APC_MODULE,) + vlm:
        try:
            importlib.import_module(name)
        except ImportError:
            pass
    # cb_phase and the modules its installs wrap, for the same reason.
    try:
        cbp = importlib.import_module(_CB_PHASE_MODULE)
        for name in dict.fromkeys([m for m, _ in cbp.STEP_TARGETS]
                                  + [cbp.FLIP_MODULE]):
            try:
                importlib.import_module(name)
            except ImportError:
                pass
    except ImportError:
        pass
    _track_governor_states()
    # The run keeps the session's MLX_ENABLE_TF32, TF32 on unless the
    # session sets it to 0. An in-process ``gmlx train`` or ``gmlx distill``
    # test runs under it too: the CLI sets MLX_ENABLE_TF32=0 after this
    # read, which changes nothing. Such a test checks numerics TF32 keeps,
    # and a test that needs exact float32 runs the CLI in a child process.
    if _gpu():
        x = mx.ones((32, 32))
        mx.eval(mx.matmul(x, x, stream=mx.gpu))


def cb_caps():
    """The MLX command buffer caps the calling thread runs on, which
    mlx-kquant sets, or None without them."""
    get = _setters.get("get_cb_caps")
    if get is None or not _gpu():
        return None
    return tuple(get())


# The reader global_cb_caps asks: one thread that never takes caps of its
# own, started at the first read in each process, with its request queue.
_CB_READER: dict = {"pid": None, "ask": None}
_CB_READER_LOCK = threading.Lock()


def _cb_reader_loop(ask: queue.SimpleQueue) -> None:
    while True:
        get, reply = ask.get()
        try:
            reply.put(tuple(get()))
        except BaseException as e:  # noqa: BLE001
            reply.put(e)


def global_cb_caps():
    """The global command buffer caps table, which a thread with no caps
    of its own runs on, or None without the caps. Read on a thread that
    holds none: get_cb_caps answers with the calling thread's caps when it
    holds some, and a write to read it would reach every other thread."""
    get = _setters.get("get_cb_caps")
    if get is None or not _gpu():
        return None
    with _CB_READER_LOCK:
        if _CB_READER["pid"] != os.getpid():
            ask: queue.SimpleQueue = queue.SimpleQueue()
            threading.Thread(target=_cb_reader_loop, args=(ask,),
                             name="cb-caps-reader", daemon=True).start()
            _CB_READER.update(pid=os.getpid(), ask=ask)
        reply: queue.SimpleQueue = queue.SimpleQueue()
        _CB_READER["ask"].put((get, reply))
        out = reply.get()
    if isinstance(out, BaseException):
        raise out
    return out


# The cb_phase fields this module hands back, as its import leaves them:
# the test thread's record, then the process-wide lift and the threads in
# their decode phase, each with the generation of its entry.
_CB_PHASE_THREAD = {"phase": None, "caps": None, "holds": 0, "spec": False}
_CB_PHASE_FRESH = {**_CB_PHASE_THREAD, "lifted": False, "pre_lift": None,
                   "decoders": frozenset()}


def _cb_phase():
    return sys.modules.get("gmlx.serve.cb_phase")


def _cb_phase_state():
    """cb_phase's fields, the calling thread's record and the lift, or None
    before the module is imported."""
    mod = _cb_phase()
    if mod is None:
        return None
    return {**{k: getattr(mod._tl, k) for k in _CB_PHASE_THREAD},
            "lifted": mod._state["lifted"], "pre_lift": mod._state["pre_lift"],
            "decoders": frozenset(mod._state["decoders"].items())}


def _put_back_cb_phase(fields: dict) -> bool:
    """Hand back cb_phase's fields as ``fields`` holds them. True when
    any had changed."""
    mod = _cb_phase()
    if mod is None or _cb_phase_state() == fields:
        return False
    for k in _CB_PHASE_THREAD:
        setattr(mod._tl, k, fields[k])
    mod._tl.model, mod._tl.epoch = mod._UNSET, None
    mod._state["lifted"], mod._state["pre_lift"] = (fields["lifted"],
                                                    fields["pre_lift"])
    mod._state["decoders"] = dict(fields["decoders"])
    mod._state["epoch"] += 1
    return True


def _put_back_cb_caps(table, own) -> bool:
    """Put back the global table ``table`` and give the test thread
    ``own`` as its caps (none of its own for None). True when either had
    changed."""
    if table is None:
        return False
    before = cb_caps()
    changed = tuple(_setters["set_cb_caps"](*table)) != table
    if own is None:
        _setters["clear_thread_cb_caps"]()
    else:
        _setters["set_thread_cb_caps"](*own)
    return changed or cb_caps() != before


def _mem_kernel():
    """gmlx.memory.kernel, or None before it is imported."""
    return sys.modules.get("gmlx.memory.kernel")


def _mem_ceiling():
    """gmlx.memory.ceiling, or None before it is imported."""
    return sys.modules.get("gmlx.memory.ceiling")


def _mem_limits():
    """gmlx.memory.limits, or None before it is imported."""
    return sys.modules.get("gmlx.memory.limits")


def _routes_mod():
    """gmlx.serve.patches.routes, or None before it is imported."""
    return sys.modules.get("gmlx.serve.patches.routes")


def _table_readahead():
    """gmlx.stream.table_readahead, or None before it is imported."""
    return sys.modules.get("gmlx.stream.table_readahead")


def _table_stream():
    """gmlx.stream.table_stream, or None before it is imported."""
    return sys.modules.get("gmlx.stream.table_stream")


def _governor():
    """gmlx.memory.policy, or None before it is imported."""
    return sys.modules.get("gmlx.memory.policy")


def _mem_reclaim():
    """gmlx.memory.reclaim, or None before it is imported."""
    return sys.modules.get("gmlx.memory.reclaim")


def _subservice():
    """gmlx.serve.subservice, or None before it is imported."""
    return sys.modules.get("gmlx.serve.subservice")


def _exit_join():
    """gmlx.serve.exit_join, or None before it is imported."""
    return sys.modules.get("gmlx.serve.exit_join")


# The weight registries in gmlx.memory.ceiling: dicts handed back in place,
# so a reference a module took stays live.
_DECAY_REGISTRIES = ("_UNTRACKED_WEIGHTS", "_UNTRACKED_OWNERS",
                     "_TRACKED_WEIGHTS", "_STREAMED_TRACKED", "_STREAMED_CAP",
                     "_BUILD_CREDIT")
_LIMIT_SCALARS = {
    "_PINNED": False,
    "_CAPPED": False,
    "_HOLDS": 0,
    "_CLAMP_LOGGED": False,
    "_ANNOUNCE": False,
    "_LIMIT_NOW": 0,
    "_WIRED_HOLDER_NOW": None,
    "_WIRED_BASE": 0,
    "_WANT": 0,
    "_WANT_BY": None,
}


# A governor state's throttle fields: the limits it saved and the ones it
# set in their place.
_THROTTLE_FIELDS = ("saved_mem_limit", "saved_cache_limit",
                    "throttle_mem_limit", "throttle_cache_limit")


def _throttle_fields(st) -> tuple:
    return tuple(getattr(st, name, None) for name in _THROTTLE_FIELDS)


def _decay_registries(ceil) -> dict | None:
    """A copy of the weight registries, one level deep, and the weights
    owner, or None before the module is imported."""
    if ceil is None:
        return None
    out = {name: {k: (set(v) if isinstance(v, set) else
                      dict(v) if isinstance(v, dict) else v)
                  for k, v in getattr(ceil, name).items()}
           for name in _DECAY_REGISTRIES}
    out["_WEIGHTS_OWNER"] = ceil._WEIGHTS_OWNER
    out["_THREAD_OWNER"] = getattr(ceil._THREAD_WEIGHTS_OWNER, "owner", None)
    return out


def _put_back_decay_registries(ceil, saved: dict | None) -> bool:
    """Hand the weight registries back as ``saved`` holds them (empty
    when the module was imported during the test). True when any had
    changed."""
    if ceil is None:
        return False
    if saved is None:
        saved = {name: {} for name in _DECAY_REGISTRIES}
        saved["_WEIGHTS_OWNER"] = None
        saved["_THREAD_OWNER"] = None
    changed = False
    with ceil._UNTRACKED_LOCK:
        for name in _DECAY_REGISTRIES:
            reg = getattr(ceil, name)
            if reg != saved[name]:
                changed = True
                reg.clear()
                reg.update(saved[name])
        if ceil._WEIGHTS_OWNER is not saved["_WEIGHTS_OWNER"]:
            changed = True
            ceil._WEIGHTS_OWNER = saved["_WEIGHTS_OWNER"]
        if getattr(ceil._THREAD_WEIGHTS_OWNER, "owner", None) is not saved["_THREAD_OWNER"]:
            changed = True
            ceil._THREAD_WEIGHTS_OWNER.owner = saved["_THREAD_OWNER"]
    return changed


def _limits_state(lim) -> dict | None:
    if lim is None:
        return None
    return {
        "scalars": {k: getattr(lim, k) for k in _LIMIT_SCALARS},
        "wired_raises": list(lim._WIRED_RAISES),
        "outside_stacks": {k: list(v) for k, v in lim._OUTSIDE_STACKS.items()},
        "held": {k: list(v) for k, v in lim._HELD.items()},
        "base": dict(lim._BASE),
        "given": dict(lim._GIVEN),
        "holder_now": dict(lim._HOLDER_NOW),
        "settling": dict(lim._SETTLING),
    }


def _put_back_limits_state(lim, saved: dict | None) -> bool:
    if lim is None:
        return False
    if saved is None:
        saved = {
            "scalars": dict(_LIMIT_SCALARS),
            "wired_raises": [],
            "outside_stacks": {},
            "held": {"memory": [], "cache": []},
            "base": {"memory": None, "cache": None},
            "given": {"memory": None, "cache": None},
            "holder_now": {"memory": None, "cache": None},
            "settling": {"memory": 0, "cache": 0},
        }
    changed = False
    with lim._HOLD_LOCK:
        for k, want in saved["scalars"].items():
            if getattr(lim, k) != want:
                changed = True
                setattr(lim, k, want)
        if lim._WIRED_RAISES != saved["wired_raises"]:
            changed = True
            lim._WIRED_RAISES[:] = list(saved["wired_raises"])
        if lim._OUTSIDE_STACKS != saved["outside_stacks"]:
            changed = True
            lim._OUTSIDE_STACKS.clear()
            lim._OUTSIDE_STACKS.update(
                {k: list(v) for k, v in saved["outside_stacks"].items()}
            )
        door = mx.set_wired_limit
        if hasattr(door, "__dict__"):
            for flag, on in (("_kq_no_sweep", lim._PINNED),
                             ("_kq_wired_cap", lim._CAPPED)):
                if bool(door.__dict__.get(flag, False)) != on:
                    if on:
                        door.__dict__[flag] = True
                    else:
                        door.__dict__.pop(flag, None)
    with lim.LIMIT_LOCK:
        if lim._HELD != saved["held"]:
            changed = True
            for k in ("memory", "cache"):
                lim._HELD[k][:] = list(saved["held"][k])
        for attr, key in (("_BASE", "base"), ("_GIVEN", "given"),
                          ("_HOLDER_NOW", "holder_now"), ("_SETTLING", "settling")):
            cur = getattr(lim, attr)
            if cur != saved[key]:
                changed = True
                cur.clear()
                cur.update(saved[key])
    return changed


def vlm_bindings() -> list:
    """(module, name, function) for each of _VLM_BINDINGS in an imported
    module."""
    return [(mod, name, getattr(mod, name, _MISSING))
            for mod, name in ((sys.modules.get(m), n) for m, n in _VLM_BINDINGS)
            if mod is not None]


def put_back(bindings: list) -> list:
    """Rebind or remove each binding of ``bindings`` that changed. Returns
    the name of each."""
    changed = []
    for mod, name, fn in bindings:
        if getattr(mod, name, _MISSING) is fn:
            continue
        changed.append(f"{mod.__name__}.{name}")
        if fn is _MISSING:
            delattr(mod, name)
        else:
            setattr(mod, name, fn)
    return changed


def cb_phase_bindings() -> list:
    """(module, name, function) for each generate step function
    cb_phase's step install wraps, and (class, name, method) for each
    engine method its flip install wraps, taken from the class's own
    dict, in an imported module."""
    cbp = sys.modules.get(_CB_PHASE_MODULE)
    if cbp is None:
        return []
    out = [(mod, name, getattr(mod, name, _MISSING))
           for mod, name in ((sys.modules.get(m), n)
                             for m, n in cbp.STEP_TARGETS)
           if mod is not None]
    ar = sys.modules.get(cbp.FLIP_MODULE)
    if ar is not None:
        for cls_name, name, _ in cbp.FLIP_TARGETS:
            cls = getattr(ar, cls_name)
            out.append((cls, name, cls.__dict__.get(name, _MISSING)))
    return out


def _phase_layer(fn, cbp) -> bool:
    """Whether ``fn`` is a wrapper cb_phase's installs made. A wrapper
    built with ``functools.wraps`` over one copies its flag, not its
    code."""
    code = getattr(fn, "__code__", None)
    return (code is not None and code.co_filename == cbp.__file__
            and getattr(fn, "__dict__", {}).get(cbp._FLAG, False))


def _repoint(fn, old, new, flag: str, seen: set) -> bool:
    """Make ``fn`` call ``new`` where it called ``old``: the closure
    cells and defaults of ``fn``, and of the functions its cells hold,
    that hold ``old`` now hold ``new``. Its links follow, and a flag of
    ``old`` that ``functools.wraps`` copied onto it goes."""
    if id(fn) in seen or not callable(fn):
        return False
    seen.add(id(fn))
    hit = False
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            held = cell.cell_contents
        except ValueError:
            continue
        if held is old:
            cell.cell_contents = new
            hit = True
        elif callable(held) and hasattr(held, "__code__") and len(seen) < 64:
            hit = _repoint(held, old, new, flag, seen) or hit
    kw = getattr(fn, "__kwdefaults__", None) or {}
    for key, held in list(kw.items()):
        if held is old:
            kw[key] = new
            hit = True
    pos = getattr(fn, "__defaults__", None)
    if pos and any(d is old for d in pos):
        fn.__defaults__ = tuple(new if d is old else d for d in pos)
        hit = True
    own = getattr(fn, "__dict__", {})
    if hit:
        for key in ("__wrapped__", "_gmlx_orig"):
            if own.get(key) is old:
                own[key] = new
        if fn.__code__.co_filename != old.__code__.co_filename:
            own.pop(flag, None)
    return hit


def peel_cb_phase(bindings: list) -> list:
    """Unlink each layer cb_phase's installs added since ``bindings``
    were taken, at the top of a binding or under a layer another
    installer added since. Every other layer stays, with its installer's
    class flag, since such an installer runs once per process and never
    wraps again. A layer that cannot be unlinked stays and is named."""
    from gmlx.upstream.patching import _inner, _walk

    cbp = sys.modules.get(_CB_PHASE_MODULE)
    if cbp is None:
        return []
    changed = []
    for owner, name, fn in bindings:
        is_cls = isinstance(owner, type)
        now = (owner.__dict__.get(name, _MISSING) if is_cls
               else getattr(owner, name, _MISSING))
        if now is fn or now is _MISSING:
            continue
        found = set() if fn is _MISSING else {id(f) for f in _walk(fn)}
        top, upper, cur = now, None, now
        peeled = kept = False
        for _ in range(256):
            if cur is None or id(cur) in found:
                break
            nxt = _inner(cur)
            if nxt is not None and _phase_layer(cur, cbp):
                if upper is None:
                    top = nxt
                    peeled = True
                elif _repoint(upper, cur, nxt, cbp._FLAG, set()):
                    peeled = True
                else:
                    kept = True
                    upper = cur
            else:
                upper = cur
            cur = nxt
        where = (f"{owner.__module__}.{owner.__name__}"
                 if is_cls else owner.__name__)
        if top is not now:
            inherited = (next((c.__dict__[name] for c in owner.__mro__[1:]
                               if name in c.__dict__), _MISSING)
                         if is_cls else _MISSING)
            if fn is _MISSING and top is inherited:
                delattr(owner, name)
            else:
                setattr(owner, name, top)
        if peeled:
            changed.append(f"{where}.{name}")
        if kept:
            changed.append(f"{where}.{name} (a cb_phase layer kept)")
    return changed


def capture() -> dict:
    _prior.clear()
    ceil = _mem_ceiling()
    kern = _mem_kernel()
    lim = _mem_limits()
    gov = _governor()
    rec = _mem_reclaim()
    routes = _routes_mod()
    ra = _table_readahead()
    peaks = sys.modules.get("gmlx.memory.peaks")
    tg = sys.modules.get("gmlx.serve.tick_guard")
    state = {
        "env": dict(os.environ),
        "formatwarning": warnings.formatwarning,
        "showwarning": warnings.showwarning,
        "device": mx.default_device(),
        "streams": {},
        "set_wired_limit": mx.set_wired_limit,
        "device_info": mx.device_info,
        "cb_global": global_cb_caps(),
        # Before the module is imported, the fields its first flip finds.
        "cb_phase": {k: (_cb_phase_state() or _CB_PHASE_FRESH)[k]
                     for k in _CB_PHASE_FRESH},
        "wired_limit": [
            (mod, getattr(mod, "wired_limit", _MISSING))
            for mod in map(sys.modules.get, _WIRED_LIMIT_MODULES) if mod],
        "free_ram_read": [
            (mod, getattr(mod, "_free_ram_bytes", _MISSING))
            for mod in [sys.modules.get(_APC_MODULE)] if mod],
        "vlm_bindings": vlm_bindings(),
        "cb_phase_bindings": cb_phase_bindings(),
        "governor": {st: _throttle_fields(st) for st in _governor_states},
        "throttle_holders": list(getattr(gov, "_HOLDERS", ())),
        "governor_evicted": ({k: list(v) for k, v in rec._EVICTED.items()}
                             if rec is not None else None),
        "reclaim_reg": (dict(rec._REG) if rec is not None else None),
        "reclaim_participants": (dict(rec._PARTICIPANTS)
                                 if rec is not None else None),
        "governor_live_kv": (dict(gov._LIVE_KV) if gov is not None else None),
        "governor_floor_stats": (
            (gov._STATS["kernel_floor_bytes"],
             gov._STATS["kernel_floor_actions_total"],
             gov._STATS["kernel_floor_released_bytes_total"],
             dict(gov._STATS["kernel_floor_last"])
             if isinstance(gov._STATS["kernel_floor_last"], dict) else None)
            if gov is not None else None
        ),
        "noted_cache_limit": getattr(ceil, "_NOTED_CACHE_LIMIT", None),
        "table_stream_latch": getattr(_table_stream(), "_FORCED", False),
        "table_install_follows": set(getattr(_table_stream(),
                                             "_INSTALL_FOLLOWS", ())),
        "armed_floor": getattr(gov, "_ARMED_FLOOR", 0.0),
        "kernel_state": (
            (kern._disabled, kern._ARMED_FLOOR, kern._FLOOR_DISABLED_REASON)
            if kern is not None else None
        ),
        "outside_wired": getattr(ceil, "_OUTSIDE_WIRED", None),
        "outside_live": (getattr(ceil, "_OUTSIDE_LIVE", None),
                         getattr(ceil, "_WIRED_SEEN", None),
                         getattr(ceil, "_OWN_PEAK", None),
                         tuple(getattr(ceil, "_LIVE_READS", ()))),
        "cap_decision": getattr(ceil, "_CAP", None),
        "serving_ended": getattr(_subservice(), "_SERVING_ENDED", False),
        "exit_join_also": list(getattr(_exit_join(), "_also", ())),
        "limits_state": _limits_state(lim),
        "decay_registries": _decay_registries(ceil),
        "routes_errors": (
            (routes._SECTION_ERRORS[0], set(routes._SECTION_WARNED))
            if routes is not None else None
        ),
        "table_sample": (dict(ra._SAMPLE) if ra is not None else None),
        "server_reserve_gb": getattr(ceil, "_SERVER_RESERVE_GB", 0.0),
        "reserve_env_warned": getattr(ceil, "_RESERVE_ENV_WARNED", False),
        "preflight_env_warned": getattr(gov, "_PREFLIGHT_ENV_WARNED", False),
        "admit_reserve_warned": getattr(gov, "_ADMIT_RESERVE_WARNED", False),
        "governor_band_stats": (
            (gov._STATS.get("band", "green"), gov._STATS.get("band_changed_at", 0.0))
            if gov is not None else ("green", 0.0)
        ),
        "pressure_state": (
            (gov._PRESSURE_STAGE, gov._PRESSURE_AT, gov._PRESSURE_NEED,
             gov._KERNEL_COLLAPSING)
            if gov is not None else ("none", 0.0, 0.0, False)
        ),
        "reclaim_stats": (
            (dict(rec._RECLAIM_STATS), dict(rec._PEER_RECLAIM_STATS),
             rec._STEP_A_CAP_HELD, rec._STEP_A_CLEAN_STREAK)
            if rec is not None else None
        ),
        "peaks_stats": (dict(peaks._STATS) if peaks is not None else None),
        "paused_state": (
            (
                {gid: (ref, set(uids)) for gid, (ref, uids) in tg._PAUSED_BY_GEN.items()},
                dict(tg._PAUSED_STATS),
            )
            if tg is not None and hasattr(tg, "_PAUSED_BY_GEN") else None
        ),
    }
    devices = [mx.cpu] + ([mx.gpu] if _gpu() else [])
    for d in devices:
        state["streams"][d] = mx.default_stream(d)
    return state


def hold(state: dict) -> None:
    """Keep in ``state`` the first value each MLX limit setter and the RNG
    seed replaced since its capture. Each test's capture starts that record
    afresh, so a class, module or session fixture that captures before its
    setup holds after it, and its restore puts those values back."""
    state["prior"] = dict(_prior)


def note_kq_env(state: dict, nodeid: str) -> None:
    """Record each KQ_* key outside _KQ_READ_EACH_CALL whose value now
    differs from the one ``state`` captured."""
    saved = state["env"]
    for k in sorted(set(saved) | set(os.environ)):
        if (k.startswith("KQ_") and k not in _KQ_READ_EACH_CALL
                and saved.get(k) != os.environ.get(k)
                and (nodeid, k) not in KQ_TOUCHED):
            KQ_TOUCHED.append((nodeid, k))


def note_kq_env_left() -> None:
    """Record each KQ_* key outside _KQ_READ_EACH_CALL that differs from
    the session start at the end of the run, when no test or fixture has
    been named for it."""
    named = {k for _, k in KQ_TOUCHED}
    before = len(KQ_TOUCHED)
    note_kq_env(SESSION, "the end of the run")
    KQ_TOUCHED[before:] = [t for t in KQ_TOUCHED[before:]
                           if t[1] not in named]


def _restore_env(saved: dict, changed: list) -> None:
    for k in list(os.environ):
        if k not in saved and k not in _ENV_SKIP:
            changed.append(f"env {k}")
            del os.environ[k]
    for k, v in saved.items():
        if k not in _ENV_SKIP and os.environ.get(k) != v:
            changed.append(f"env {k}")
            os.environ[k] = v


def restore(state: dict) -> list:
    """Put back what ``state`` captured. Returns the name of each field
    that had changed."""
    changed: list = []
    _restore_env(state["env"], changed)
    for name, owner in (("formatwarning", warnings),
                        ("showwarning", warnings),
                        ("set_wired_limit", mx), ("device_info", mx)):
        if getattr(owner, name) is not state[name]:
            changed.append(f"{owner.__name__}.{name}")
            setattr(owner, name, state[name])
    # What hold kept predates any value recorded since.
    _prior.update(state.get("prior", {}))
    for name in _LIMITS:
        if name in _prior and _setters[name](_prior[name]) != _prior[name]:
            changed.append(name.removeprefix("set_").replace("_", " "))
    if "rng" in _prior:
        changed.append("rng")
        hi, lo = _prior["rng"].tolist()
        _setters["seed"]((int(hi) << 32) | int(lo))
    if _put_back_cb_phase(state["cb_phase"]):
        changed.append("cb_phase")
    if _put_back_cb_caps(state["cb_global"], state["cb_phase"]["caps"]):
        changed.append("cb_caps")
    for mod, fn in state["wired_limit"]:
        if getattr(mod, "wired_limit", _MISSING) is fn:
            continue
        changed.append(f"{mod.__name__}.wired_limit")
        if fn is _MISSING:
            del mod.wired_limit
        else:
            mod.wired_limit = fn
    for mod, fn in state["free_ram_read"]:
        if getattr(mod, "_free_ram_bytes", _MISSING) is not fn:
            changed.append(f"{mod.__name__}._free_ram_bytes")
            mod._free_ram_bytes = fn
    changed += put_back(state["vlm_bindings"])
    changed += peel_cb_phase(state["cb_phase_bindings"])
    governor = False
    for st in list(_governor_states):
        saved = state["governor"].get(st, (None,) * len(_THROTTLE_FIELDS))
        if _throttle_fields(st) != saved:
            governor = True
            for name, value in zip(_THROTTLE_FIELDS, saved):
                setattr(st, name, value)
    if governor:
        changed.append("governor saved limits")
    gov = _governor()
    if gov is not None and gov._HOLDERS != state["throttle_holders"]:
        changed.append("governor throttle holders")
        gov._HOLDERS[:] = state["throttle_holders"]
    if gov is not None and gov._ARMED_FLOOR != state["armed_floor"]:
        changed.append("governor armed floor")
        gov._ARMED_FLOOR = state["armed_floor"]
    rec = _mem_reclaim()
    if rec is not None:
        want_ev = state["governor_evicted"] or {}
        if rec._EVICTED != want_ev:
            changed.append("governor evicted")
            rec._EVICTED.clear()
            rec._EVICTED.update({k: list(v) for k, v in want_ev.items()})
        want_reg = state["reclaim_reg"] or {}
        if rec._REG != want_reg:
            changed.append("reclaim reg")
            with rec._REG_LOCK:
                rec._REG.clear()
                rec._REG.update(want_reg)
        want_part = state["reclaim_participants"] or {}
        if rec._PARTICIPANTS != want_part:
            changed.append("reclaim participants")
            with rec._REG_LOCK:
                rec._PARTICIPANTS.clear()
                rec._PARTICIPANTS.update(want_part)
    if gov is not None:
        want_kv = state["governor_live_kv"] or {}
        if gov._LIVE_KV != want_kv:
            changed.append("governor live kv")
            gov._LIVE_KV.clear()
            gov._LIVE_KV.update(want_kv)
        want_fs = state["governor_floor_stats"] or (0, 0, 0, None)
        cur_fs = (
            gov._STATS["kernel_floor_bytes"],
            gov._STATS["kernel_floor_actions_total"],
            gov._STATS["kernel_floor_released_bytes_total"],
            gov._STATS["kernel_floor_last"],
        )
        if cur_fs != want_fs:
            changed.append("governor floor stats")
            (gov._STATS["kernel_floor_bytes"],
             gov._STATS["kernel_floor_actions_total"],
             gov._STATS["kernel_floor_released_bytes_total"],
             gov._STATS["kernel_floor_last"]) = (
                want_fs[0], want_fs[1], want_fs[2],
                dict(want_fs[3]) if isinstance(want_fs[3], dict) else None,
            )
    kern = _mem_kernel()
    if kern is not None:
        want_ks = state["kernel_state"]
        if want_ks is None:
            want_ks = (None if sys.platform == "darwin" else "not darwin", 0.0, None)
        if (kern._disabled, kern._ARMED_FLOOR, kern._FLOOR_DISABLED_REASON) != want_ks:
            changed.append("memory.kernel state")
            kern._disabled, kern._ARMED_FLOOR, kern._FLOOR_DISABLED_REASON = want_ks
    ceil = _mem_ceiling()
    if ceil is not None and \
            ceil._NOTED_CACHE_LIMIT != state["noted_cache_limit"]:
        changed.append("noted_cache_limit")
        ceil._NOTED_CACHE_LIMIT = state["noted_cache_limit"]
    if mx.default_device() != state["device"]:
        changed.append("device")
        mx.set_default_device(state["device"])
    tables = _table_stream()
    if tables is not None and tables._FORCED != state["table_stream_latch"]:
        changed.append("table stream latch")
        tables._FORCED = state["table_stream_latch"]
    if tables is not None and \
            tables._INSTALL_FOLLOWS != state["table_install_follows"]:
        changed.append("table install declarations")
        tables._INSTALL_FOLLOWS.clear()
        tables._INSTALL_FOLLOWS.update(state["table_install_follows"])
    if ceil is not None and \
            ceil._OUTSIDE_WIRED != state["outside_wired"]:
        changed.append("outside wired reading")
        ceil._OUTSIDE_WIRED = state["outside_wired"]
    if ceil is not None and (
            ceil._OUTSIDE_LIVE, ceil._WIRED_SEEN,
            ceil._OWN_PEAK, tuple(ceil._LIVE_READS)) \
            != state["outside_live"]:
        changed.append("live outside wired reading")
        (ceil._OUTSIDE_LIVE, ceil._WIRED_SEEN,
         ceil._OWN_PEAK, reads) = state["outside_live"]
        ceil._LIVE_READS.clear()
        ceil._LIVE_READS.extend(reads)
    if ceil is not None and ceil._CAP != state["cap_decision"]:
        changed.append("wired cap decision")
        ceil._CAP = state["cap_decision"]
    subservice = _subservice()
    if subservice is not None and \
            subservice._SERVING_ENDED != state["serving_ended"]:
        changed.append("serving ended")
        subservice._SERVING_ENDED = state["serving_ended"]
    ej = _exit_join()
    if ej is not None and ej._also != state["exit_join_also"]:
        changed.append("exit_join at_exit hooks")
        ej._also[:] = state["exit_join_also"]
    lim = _mem_limits()
    if _put_back_limits_state(lim, state["limits_state"]):
        changed.append("memory.limits state")
    if _put_back_decay_registries(ceil, state["decay_registries"]):
        changed.append("prefill decay weight registries")
    routes = _routes_mod()
    if routes is not None:
        want_err = state["routes_errors"] or (0, set())
        if routes._SECTION_ERRORS[0] != want_err[0] or routes._SECTION_WARNED != want_err[1]:
            changed.append("metrics section errors")
            routes._SECTION_ERRORS[0] = want_err[0]
            routes._SECTION_WARNED.clear()
            routes._SECTION_WARNED.update(want_err[1])
    ra = _table_readahead()
    if ra is not None:
        want_sample = state["table_sample"] or {"bytes": None, "at": None, "busy": False}
        with ra._SAMPLE_LOCK:
            if ra._SAMPLE != want_sample:
                changed.append("table_readahead sample")
                ra._SAMPLE.clear()
                ra._SAMPLE.update(want_sample)
    if ceil is not None:
        if ceil._SERVER_RESERVE_GB != state["server_reserve_gb"]:
            changed.append("server_reserve_gb")
            ceil._SERVER_RESERVE_GB = state["server_reserve_gb"]
        if ceil._RESERVE_ENV_WARNED != state["reserve_env_warned"]:
            ceil._RESERVE_ENV_WARNED = state["reserve_env_warned"]
    if gov is not None:
        if gov._PREFLIGHT_ENV_WARNED != state["preflight_env_warned"]:
            gov._PREFLIGHT_ENV_WARNED = state["preflight_env_warned"]
        if gov._ADMIT_RESERVE_WARNED != state["admit_reserve_warned"]:
            gov._ADMIT_RESERVE_WARNED = state["admit_reserve_warned"]
        want_band, want_band_at = state["governor_band_stats"]
        if (
            gov._STATS.get("band") != want_band
            or gov._STATS.get("band_changed_at") != want_band_at
        ):
            gov._STATS["band"] = want_band
            gov._STATS["band_changed_at"] = want_band_at
        cur_ps = (gov._PRESSURE_STAGE, gov._PRESSURE_AT, gov._PRESSURE_NEED,
                  gov._KERNEL_COLLAPSING)
        if cur_ps != state["pressure_state"]:
            changed.append("memory pressure state")
            (gov._PRESSURE_STAGE, gov._PRESSURE_AT, gov._PRESSURE_NEED,
             gov._KERNEL_COLLAPSING) = state["pressure_state"]
    if rec is not None:
        want_rs = state["reclaim_stats"]
        if want_rs is None:
            want_rs = ({k: 0 for k in rec._RECLAIM_STATS},
                       {k: 0 for k in rec._PEER_RECLAIM_STATS}, False, 0)
        cur_rs = (rec._RECLAIM_STATS, rec._PEER_RECLAIM_STATS,
                  rec._STEP_A_CAP_HELD, rec._STEP_A_CLEAN_STREAK)
        if cur_rs != want_rs:
            changed.append("reclaim stats")
            with rec._REG_LOCK:
                rec._RECLAIM_STATS.clear()
                rec._RECLAIM_STATS.update(want_rs[0])
                rec._PEER_RECLAIM_STATS.clear()
                rec._PEER_RECLAIM_STATS.update(want_rs[1])
                rec._STEP_A_CAP_HELD = want_rs[2]
                rec._STEP_A_CLEAN_STREAK = want_rs[3]
    peaks = sys.modules.get("gmlx.memory.peaks")
    if peaks is not None:
        want_pk = state["peaks_stats"] or {k: 0 for k in peaks._STATS}
        if (peaks._STATS != want_pk or peaks._ACTIVE_WORK
                or peaks._ACTIVE_CHUNKS
                or len(peaks._MODEL_PEAKS) or peaks._NON_WEAKREF_PEAKS):
            changed.append("memory.peaks state")
            peaks.reset_for_tests()
            peaks._STATS.update(want_pk)
    tg = sys.modules.get("gmlx.serve.tick_guard")
    if tg is not None and hasattr(tg, "_PAUSED_BY_GEN"):
        want_tg = state["paused_state"] or (
            {}, {k: (0.0 if isinstance(v, float) else 0)
                 for k, v in tg._PAUSED_STATS.items()}
        )
        cur_paused = {
            gid: (ref, set(uids))
            for gid, (ref, uids) in tg._PAUSED_BY_GEN.items()
        }
        if cur_paused != want_tg[0] or tg._PAUSED_STATS != want_tg[1]:
            changed.append("tick_guard paused state")
            with tg._PAUSED_LOCK:
                tg._PAUSED_BY_GEN.clear()
                for gid, (ref, uids) in want_tg[0].items():
                    tg._PAUSED_BY_GEN[gid] = (ref, set(uids))
                tg._PAUSED_STATS.clear()
                tg._PAUSED_STATS.update(want_tg[1])
    for d, stream in state["streams"].items():
        if mx.default_stream(d) != stream:
            changed.append(f"stream {getattr(d, 'name', d)}")
            mx.set_default_stream(stream)
    _prior.clear()
    return changed
