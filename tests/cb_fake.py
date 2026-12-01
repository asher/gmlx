"""A stand-in for mlx-kquant's command buffer caps, as mlx 0.32.5 keeps
them: a global table, and caps of a thread's own that win over it."""

from __future__ import annotations

import threading


class FakeCaps:
    """``writes`` holds the caps each set_thread_cb_caps call set, from any
    thread, in order; ``globals`` each value the global table held, the
    first included; ``log`` every call as ("thread", caps),
    ("clear", None) or ("global", caps)."""

    def __init__(self, table=(50, 50)):
        self.globals: list = [table]
        self.writes: list = []
        self.log: list = []
        self._own: dict = {}
        self._lock = threading.Lock()

    def get_cb_caps(self):
        return self._own.get(threading.get_ident(), self.globals[-1])

    def set_cb_caps(self, ops, mb):
        with self._lock:
            prev = self.globals[-1]
            self.globals.append((ops, mb))
            self.log.append(("global", (ops, mb)))
        return prev

    def set_thread_cb_caps(self, ops, mb):
        with self._lock:
            prev = self.get_cb_caps()
            self._own[threading.get_ident()] = (ops, mb)
            self.writes.append((ops, mb))
            self.log.append(("thread", (ops, mb)))
        return prev

    def clear_thread_cb_caps(self):
        with self._lock:
            self._own.pop(threading.get_ident(), None)
            self.log.append(("clear", None))


def install(monkeypatch, cb_phase, table=(50, 50)) -> FakeCaps:
    """cb_phase on a FakeCaps holding ``table``, with a fresh record on the
    calling thread, no lift and no thread in its decode phase. Returns the
    fake."""
    fake = FakeCaps(table)
    monkeypatch.setitem(cb_phase._state, "kq", fake)
    monkeypatch.setitem(cb_phase._state, "lifted", False)
    monkeypatch.setitem(cb_phase._state, "pre_lift", None)
    monkeypatch.setitem(cb_phase._state, "decoders", {})
    monkeypatch.setitem(cb_phase._state, "ended", [])
    for name, value in (("phase", None), ("caps", None),
                        ("model", cb_phase._UNSET), ("holds", 0),
                        ("spec", False), ("epoch", None)):
        monkeypatch.setattr(cb_phase._tl, name, value)
    return fake
