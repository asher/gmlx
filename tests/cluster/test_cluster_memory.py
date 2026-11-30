"""The two memory hooks of a split model. On its engine thread the
headroom is the least of this Mac's and its followers', and an admission
is judged on the Mac with the least room left; on every other thread, and
with no split, both give the numbers they give without a cluster."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from gmlx.cluster import memory
from gmlx.gen import prefill_decay as pd
from gmlx.serve import capacity


class _Split:
    def __init__(self, peers, closed=False):
        self.peers = peers                     # (name, share, headroom)
        self.closed = closed

    def peer_headrooms(self):
        return [(n, h) for n, _s, h in self.peers]

    def peer_shares(self):
        return list(self.peers)


@pytest.fixture
def bound():
    """Bind a split to this thread for the test, and unbind it after."""
    def bind(split):
        memory.bind_thread(split)
        return split
    yield bind
    memory._tl.__dict__.clear()


def _on_other_thread(fn):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("v", fn()))
    t.start()
    t.join(30)
    return out["v"]


def test_the_floor_is_the_least_headroom_on_the_split_engine_thread_only(bound):
    split = bound(_Split([("beta", 1.0, 300), ("gamma", 0.5, None)]))
    assert memory.floor(1000) == 300 and memory.floor(200) == 200
    assert memory.floor(None) is None
    assert _on_other_thread(lambda: memory.floor(1000)) == 1000
    split.closed = True
    assert memory.floor(1000) == 1000
    del split
    assert memory.floor(1000) == 1000                 # the split is gone


def test_headroom_bytes_runs_through_the_floor(bound, monkeypatch):
    monkeypatch.setattr(capacity, "cap_applies", lambda: False)
    monkeypatch.setattr(pd, "metal_value", lambda key: 64e9)
    local = pd.headroom_bytes()
    assert local is not None and local > 1e9
    split = bound(_Split([("beta", 1.0, 1e9)]))
    assert pd.headroom_bytes() == 1e9
    assert _on_other_thread(pd.headroom_bytes) == pytest.approx(local, rel=0.01)
    del split


def test_an_admission_is_judged_on_the_mac_with_the_least_room(bound):
    # No split: today's numbers.
    model = SimpleNamespace()
    assert memory.worst_node(model, 10.0, 2.0, 15.0, 100.0) == (15.0, 100.0, None)
    split = _Split([("beta", 2.0, 40.0), ("gamma", 0.5, 30.0), ("delta", 1.0, None)])
    model = SimpleNamespace(language_model=SimpleNamespace(model=None, _gmlx_split=split))
    memory.floor(100.0)                               # what this thread last read
    # beta: 2 x 10 + 2 = 22 against 40 leaves 18; gamma: 7 against 30 leaves
    # 23; here 15 against 100 leaves 85; delta has not reported.
    assert memory.worst_node(model, 10.0, 2.0, 15.0, 30.0) == (22.0, 40.0, "beta")
    roomy = _Split([("beta", 1.0, 1000.0)])
    model = SimpleNamespace(_gmlx_split=roomy)
    # This Mac is the tightest: its own headroom, not the floored one.
    assert memory.worst_node(model, 10.0, 2.0, 15.0, 30.0) == (15.0, 100.0, None)
    roomy.closed = True
    assert memory.worst_node(model, 10.0, 2.0, 15.0, 30.0) == (15.0, 30.0, None)


def test_the_gate_projects_a_split_models_join_on_the_mac_with_the_least_room(
        bound, monkeypatch):
    """The admit gate's projection of a split model's join: priced on the
    follower with the least room left, which its reason names. With no
    split it is this Mac's."""
    import gmlx.serve.memory as sm
    from test_admit_gate import FakeGen, _pending

    monkeypatch.setattr(pd, "headroom_bytes", lambda: memory.floor(10e9))
    g = FakeGen(rows=1)
    sm.update_kv_rates(g)
    projected, head, parts = sm.project_admission(g, [_pending(2, 300, 200)])
    assert head == 10e9 and " on " not in parts
    monkeypatch.setattr(g.model, "_gmlx_split", _Split([("beta", 1.0, 1e6)]),
                        raising=False)
    theirs, room, named = sm.project_admission(g, [_pending(2, 300, 200)])
    assert room == 1e6 and named == f"{parts} on beta"
    assert 0 < theirs <= projected


def test_a_node_reports_its_own_headroom_whatever_split_its_thread_runs(bound, monkeypatch):
    monkeypatch.setattr(capacity, "cap_applies", lambda: False)
    monkeypatch.setattr(pd, "metal_value", lambda key: 64e9)
    bound(_Split([("beta", 1.0, 5)]))
    report = _on_other_thread(memory.node_memory_report)
    assert report["headroom_bytes"] > 1e9 and set(report) == {"headroom_bytes", "wired_bytes"}
