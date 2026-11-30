"""The two memory hooks of a split model. On its engine thread the
prefill caps read the least headroom of this Mac and its followers, and
an admission is judged on the Mac with the least room left; the governor
reads this Mac's own. On every other thread, and with no split, both
give the numbers they give without a cluster."""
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


def test_a_short_follower_moves_the_prefill_and_admission_reads_and_not_the_governors(
        bound, monkeypatch):
    """On the split engine thread the prefill caps and the admission
    projection read the least headroom of the split's Macs. The governor
    sheds and evicts on this Mac only, so it reads this Mac's own."""
    import mlx.core as mx

    import gmlx.serve.governor as gov
    import gmlx.serve.memory as sm
    from gmlx.stream import budget
    from test_admit_gate import FakeGen, _pending

    monkeypatch.setattr(capacity, "cap_applies", lambda: False)
    monkeypatch.setattr(capacity, "working_set_bytes", lambda: 64e9)
    monkeypatch.setattr(pd, "metal_value", lambda key: 64e9)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 4e9)
    monkeypatch.delenv("GMLX_MTP_SEED_SCORE_CAP_GB", raising=False)
    g = FakeGen(rows=1)
    sm.update_kv_rates(g)

    def reads():
        return {"split": pd.split_headroom_bytes(), "seed cap": pd._seed_cap_bytes(),
                "admission": sm.project_admission(g, [_pending(2, 300, 200)])[1:],
                "governor": gov._headroom_and_ws(0.05),
                "governor tick": budget.governor_headroom_bytes(),
                "local": pd.headroom_bytes()}
    alone = reads()
    assert alone["split"] == alone["local"] > 1e9
    monkeypatch.setattr(g.model, "_gmlx_split", bound(_Split([("beta", 1.0, 1e6)])),
                        raising=False)
    short = reads()
    for k in ("governor", "governor tick", "local"):
        assert short[k] == alone[k], k
    assert short["split"] == 1e6 and short["seed cap"] < alone["seed cap"]
    assert short["admission"][0] == 1e6 and short["admission"][1].endswith(" on beta")
    assert _on_other_thread(pd.split_headroom_bytes) == alone["local"]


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

    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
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


def test_a_split_models_prefill_sizing_reads_its_followers_and_lets_go_after(monkeypatch):
    """A prefill chunk of a split model runs on every Mac of the split, so
    its sizing reads the followers' headroom; the thread is bound to the
    split only while it sizes the chunk."""
    split = _Split([("beta", 1.0, 1e6)])
    seen = []

    def size_chunk(model, profile, base, depth, cols, cut, rows, request=None):
        seen.append((memory.bound_split(), pd.split_headroom_bytes()))
        return base, base, False
    monkeypatch.setattr(pd, "size_chunk", size_chunk)
    monkeypatch.setattr(pd, "_enabled", lambda: True)
    monkeypatch.setattr(pd, "headroom_bytes", lambda: 10e9)
    monkeypatch.setattr(pd, "resolve_score_profile", lambda model, cache: None)
    batch = SimpleNamespace(prefill_step_size=512, prompt_cache=[], _inputs_embeds=None,
                            model=SimpleNamespace(_model=SimpleNamespace(_gmlx_split=split)))
    assert pd.decayed_for_batch(batch) == 512
    batch.model = SimpleNamespace()
    assert pd.decayed_for_batch(batch) == 512
    assert seen == [(split, 1e6), (None, 10e9)] and memory.bound_split() is None


class _SpyLock:
    """A lock that names each thread that comes to take it."""

    def __init__(self, on_enter):
        self._lock = threading.Lock()
        self._on_enter = on_enter

    def locked(self):
        return self._lock.locked()

    def __enter__(self):
        self._on_enter(threading.current_thread().name)
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False


def test_a_measure_that_finds_a_clear_running_waits_for_it(monkeypatch):
    """A take landed. One measure clears MLX's cache for it; another that
    comes while that clear runs waits for it to end, under the clear's own
    lock, and clears nothing again: it never reads the landed buffers as
    used. With nothing landed since, a measure clears nothing."""
    import mlx.core as mx

    inside, release, second_waits = (threading.Event() for _ in range(3))
    done: list = []

    def clear():
        inside.set()
        assert release.wait(30)
        done.append("cleared")
    monkeypatch.setattr(mx, "clear_cache", clear)
    monkeypatch.setattr(memory, "_dirty", False)
    monkeypatch.setattr(memory, "_CLEAR_LOCK", _SpyLock(
        lambda name: second_waits.set() if name == "second" else None))
    memory.note_landed()
    got: dict = {}

    def measure(name):
        cleared = memory.clear_if_dirty()
        got[name] = (cleared, list(done))
    first = threading.Thread(target=measure, args=("first",), name="first")
    first.start()
    assert inside.wait(30)
    second = threading.Thread(target=measure, args=("second",), name="second")
    second.start()
    assert second_waits.wait(30)
    release.set()
    first.join(30)
    second.join(30)
    assert got == {"first": (True, ["cleared"]), "second": (False, ["cleared"])}
    assert memory.clear_if_dirty() is False and done == ["cleared"]
