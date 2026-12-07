"""One submission for the verify of a speculative round.

``GMLX_SPEC_VERIFY_ONE_SUBMIT`` (on by default, 0 turns it off) shapes the command
buffers of a B=1 verify by hand. The stock caps end a buffer every 50 ops,
about one per layer, and mlx holds the host once ten are in flight: the
verify's submit then returns only when the GPU is most of the way through
it. Under the lever the verify graph carries its own boundaries (kq
``cb_commit_mark`` on the stream ahead of the layers listed in
``GMLX_SPEC_VERIFY_MARKS``), the caps are lifted for the one async_eval
that submits it, and the caps are put back. The first buffers are short,
so the GPU starts while the host encodes; the rest of the verify is one
buffer, so the submit returns as soon as it is encoded.

Only the boundaries move: the primitives, their order and their bits are
those of the stock caps. Needs a kq build with ``cb_commit_mark`` and a
model module with a ``_VERIFY_LAYER_HOOK`` slot (qwen4_exp, hy_v4_flash).
A module that also sets ``_VERIFY_ON_REQUEST`` (hy_v4_flash) takes the
lever only where the drafter asks for it (``verify_one_submit`` in its
round levers). Where ``GMLX_SPEC_VERIFY_MARKS`` is unset the marks are the
drafter's ``verify_marks``, else 1 and 12.

A verify its caller submits at once (``now``) may also go to the GPU as it
is built (``now(stream=True)``, the round loop's
``GMLX_SPEC_VERIFY_STREAM``): each mark submits the layers built before it
as one buffer, so the GPU runs them while the host builds the rest. A
model calls the hook only where its verify may be evaluated there
(qwen4_exp not while a bound session takes its records).
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading

import mlx.core as mx

from gmlx.envflags import env_bool

_ON = env_bool("GMLX_SPEC_VERIFY_ONE_SUBMIT", True)
# Caps no verify reaches: the marks are then the only boundaries.
_HIGH = (1 << 20, 1 << 20)


def _parse_marks(text: str) -> frozenset[int]:
    out = set()
    for part in text.split(","):
        part = part.strip()
        if part.isdigit():
            out.add(int(part))
    return frozenset(out)


# A layer runs about 15 times longer on the GPU than its encode takes on
# the host, so one layer in the first buffer and eleven in the second keep
# committed work ahead of the GPU while the last buffer is encoded.
_DEFAULT_MARKS = frozenset({1, 12})
# GMLX_SPEC_VERIFY_MARKS, or None where it is unset.
_MARKS = (None if os.environ.get("GMLX_SPEC_VERIFY_MARKS") is None
          else _parse_marks(os.environ["GMLX_SPEC_VERIFY_MARKS"]))

_state = {"kq": None, "made": 0, "submits": 0, "plain": 0, "streamed": 0}
_tl = threading.local()


def _kq():
    if _state["kq"] is None:
        try:
            import mlx_kquant as kq
            ok = hasattr(kq, "cb_commit_mark") and hasattr(kq, "set_cb_caps")
            _state["kq"] = kq if ok else False
        except ImportError:
            _state["kq"] = False
    return _state["kq"]


def _module(lm):
    """The model module of ``lm`` that has the layer hook slot, or None."""
    seen = lm
    for _ in range(3):
        mod = sys.modules.get(type(seen).__module__)
        if mod is not None and hasattr(mod, "_VERIFY_LAYER_HOOK"):
            return mod
        nxt = getattr(seen, "model", None)
        if nxt is None or nxt is seen:
            return None
        seen = nxt
    return None


def enabled(lm, asked: bool = False) -> bool:
    """The lever is on and this build and model can take it. ``asked``:
    the drafter asks for it, which a module with ``_VERIFY_ON_REQUEST``
    needs."""
    mod = _module(lm)
    return bool(_ON and (_MARKS is None or _MARKS) and _kq()
                and mod is not None
                and (asked or not getattr(mod, "_VERIFY_ON_REQUEST", False))
                and mx.default_device() == mx.gpu)


def marks_for(asked: frozenset | None = None) -> frozenset:
    """The marks: GMLX_SPEC_VERIFY_MARKS, else the drafter's (``asked``),
    else 1 and 12."""
    if _MARKS is not None:
        return _MARKS
    return frozenset(asked) if asked else _DEFAULT_MARKS


def _hook_for(which: frozenset):
    def hook(li: int, h: mx.array) -> mx.array:
        if li not in which:
            return h
        _state["made"] += 1
        if getattr(_tl, "stream", False):
            # The layers built so far go to the GPU now, as one buffer.
            _state["streamed"] += 1
            submit(h)
            return h
        return _state["kq"].cb_commit_mark(h)
    return hook


# Per model module: the verifies building inside ``marks`` and the hook
# found before the first. Engines of one module on two threads overlap:
# the last one out puts the hook back.
_marks_lock = threading.Lock()
_marks_users: dict = {}


@contextlib.contextmanager
def marks(lm, which: frozenset | None = None):
    """Verify graphs built inside carry the boundaries ahead of the layers
    in ``which`` (marks_for's when None). Overlapping users of one module
    share the first one's."""
    mod = _module(lm)
    with _marks_lock:
        n, prev = _marks_users.get(mod, (0, None))
        if n == 0:
            prev = mod._VERIFY_LAYER_HOOK
            mod._VERIFY_LAYER_HOOK = _hook_for(
                marks_for() if which is None else which)
        _marks_users[mod] = (n + 1, prev)
    try:
        yield
    finally:
        with _marks_lock:
            n, prev = _marks_users.pop(mod)
            if n > 1:
                _marks_users[mod] = (n - 1, prev)
            else:
                mod._VERIFY_LAYER_HOOK = prev


def submit(*arrays) -> None:
    """async_eval ``arrays`` with the marks as the only boundaries. While an
    image or video job holds the device on fine caps, or the phase caps are
    off, the stock caps stay and the marks only add boundaries."""
    from gmlx.serve import cb_phase
    kq = _state["kq"]
    with cb_phase._LOCK:
        lift = not cb_phase._state["holds"] and cb_phase._live()
        if not lift:
            _state["plain"] += 1
            mx.async_eval(*arrays)
            return
        prev = kq.set_cb_caps(*_HIGH)
        try:
            mx.async_eval(*arrays)
        finally:
            kq.set_cb_caps(int(prev[0]), int(prev[1]))
        _state["submits"] += 1


class now:
    """The verify built inside is submitted by its caller at once and is
    never dropped unevaluated. A model may then run parts of it as they
    are built (qwen4_exp ``GMLX_SPEC_VERIFY_BOUND``). ``stream``: inside
    ``marks``, each mark submits the layers built before it."""

    def __init__(self, stream: bool = False):
        self.stream = bool(stream)

    def __enter__(self):
        self.prev = (getattr(_tl, "now", False),
                     getattr(_tl, "stream", False))
        _tl.now, _tl.stream = True, self.stream
        return self

    def __exit__(self, *exc):
        _tl.now, _tl.stream = self.prev
        return False


def is_now() -> bool:
    return getattr(_tl, "now", False)


def stats() -> dict:
    return {k: v for k, v in _state.items() if k != "kq"}
