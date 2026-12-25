"""A split model loads whole on its coordinator once it fits there again:
two Macs on loopback, alpha coordinating, the reaper's tick called with a
test clock and no request in flight. CPU only: the GGUFs are minted for
the test."""
from __future__ import annotations

from gmlx.memory import policy as _mp
from gmlx.memory import policy as _mem_policy
import contextlib
import dataclasses
import logging
import os
import threading
from types import SimpleNamespace

import mlx.core as mx
import pytest

from gmlx.cluster import profile
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.placement import Pins
from gmlx.config import ModelClusterCfg
from gmlx.serve import capacity, residency_keepalive, residency_rehome
from gmlx.serve.residency_teardown import wait_split_closes
from gmlx.serve.residency_types import SEGMENT_KIND, SegmentNoRoom, building_split, rehoming
from split_macs import WONT, Mac, Spec, drive, pair_both, segments, split_entry, whole_logits
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
IDLE = 300.0
CLOSED = "cluster: tiny.gguf fits this Mac whole now: its split is closed and it loads here whole"
REAL_GATE = _mem_policy.preload_gate


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    """The model that splits, with its identity, and beside it two more:
    one beta splits onto alpha, and a small one alpha loads whole."""
    d = tmp_path_factory.mktemp("rehome")
    path = str(d / "tiny.gguf")
    _mint_tiny_llama(path, q8_0=True, untied=True, layers=4)
    _mint_tiny_llama(str(d / "other.gguf"), q8_0=True, untied=True, layers=6)
    _mint_tiny_llama(str(d / "zed.gguf"), q8_0=False, untied=False, layers=2)
    return path, gguf_identity(path)


def _macs(make_node, gguf, monkeypatch, **alpha_kw):
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder], **alpha_kw), Mac(b, [folder])
    short = {"now": True}
    monkeypatch.setattr(alpha.pool, "_wont_fit",
                        lambda p, *a, **k: WONT if short["now"] and p == gguf[0] else None)
    clock = [1000.0]
    alpha.pool._time_fn = lambda: clock[0]
    alpha.pool._in_flight_fn = lambda: 0
    return SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0], short=short, clock=clock,
                           other=os.path.join(folder, "other.gguf"),
                           zed=os.path.join(folder, "zed.gguf"))


@pytest.fixture
def macs(make_node, gguf, monkeypatch):
    """Alpha coordinates and beta holds a copy of the file. The whole model
    does not fit alpha while ``short['now']``; alpha's clock is ``clock``,
    and its server has no request in flight."""
    m = _macs(make_node, gguf, monkeypatch)
    yield m
    m.alpha.close()
    m.beta.close()


def _split(m, spec=None):
    """Alpha's split of the model, made while it does not fit, and beta's
    segment of it."""
    entry = m.alpha.acquire(m.path, spec or Spec(cluster=PINNED))
    assert entry.split is not None
    (seg,) = segments(m.beta)
    return entry, seg


@pytest.fixture
def gate(monkeypatch):
    """The measured gate of alpha's own whole build or question: it defers
    (``short_bytes`` short, 3 GB unless set) while ``gate['short']`` and
    records the bytes each read took as freeing. A split's build of
    alpha's share defers so while ``gate['share']``, and the segment loads
    on their own threads pass. ``gate['then']`` runs a call once at the
    measure of a build, before it is judged: by the model's path, or
    ``whole`` for the re-home's whole build."""
    state = {"short": False, "share": False, "short_bytes": 3e9, "freeing": [], "then": {}}

    def check(weight_bytes, model_id, **kw):
        prep = building_split.get()
        if threading.current_thread().name.startswith("gmlx-segment-load"):
            return
        if not kw.get("ask"):
            run = rehoming.get()
            then = state["then"].pop(
                "whole" if run is not None and not run.forming else model_id, None)
            if then is not None:
                then()
        if prep is not None and prep.ready:
            if state["share"]:
                e = _mp.LoadDeferred("model load deferred: short")
                e.short_bytes = state["short_bytes"]
                raise e
            return
        state["freeing"].append(_mp.freeing_now(kw.get("freeing_bytes", 0)))
        if state["short"]:
            e = _mp.LoadDeferred("model load deferred: short")
            e.short_bytes = state["short_bytes"]
            raise e

    monkeypatch.setattr(_mem_policy, "preload_gate", check)
    return state


def test_an_idle_split_loads_whole_once_the_model_fits_this_mac(macs, gate, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry, seg = _split(m)
    m.clock[0] += 10 * IDLE
    # Still too big for this Mac: it stays split, and its next try waits
    # twice rehome_idle_s.
    assert m.alpha.pool.rehome_idle() == []
    assert split_entry(m.alpha, m.path) is entry
    assert ("cluster: tiny.gguf does not fit this Mac whole yet; it stays split, and the "
            "next try waits 600 s idle") in caplog.text
    m.short["now"] = False
    # A request touches it; the split waits from there.
    m.alpha.acquire(m.path, Spec(cluster=PINNED))
    m.clock[0] += 2 * IDLE - 1
    assert m.alpha.pool.rehome_idle() == []
    m.clock[0] += 1
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert entry.gone.wait(60) and seg.gone.wait(60)
    whole = split_entry(m.alpha, m.path)
    assert whole is not entry and whole.split is None and whole.rebuild is None
    assert m.alpha.loads[-1].split is None and segments(m.beta) == []
    # Its question read the split's own bytes as freed.
    assert gate["freeing"][0] >= entry.footprint > 0
    assert CLOSED in caplog.text and "cluster: tiny.gguf is loaded here whole" in caplog.text


def _always(m):
    return _split(m, Spec(cluster=ModelClusterCfg(split="always")))


def _pinned(m):
    m.alpha.splits.pin(m.path, Pins(nodes=("alpha", "beta"), cuts=(2,)))
    return _split(m)


def _busy(m):
    entry, seg = _split(m)
    m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
    return entry, seg


def _in_flight(m):
    m.alpha.pool._in_flight_fn = lambda: 1
    return _split(m)


def _off(m):
    m.alpha.splits.ccfg = dataclasses.replace(m.alpha.splits.ccfg, rehome_idle_s=0)
    return _split(m)


def _measured(m, gate):
    gate["short"] = True
    return _split(m)


def _moe(m, monkeypatch):
    seen = []
    no_room = SimpleNamespace(fits=False)
    monkeypatch.setattr(m.alpha.pool, "_keep_check",
                        lambda *a, **k: seen.append(k) or (no_room, 0, 0))
    entry, seg = _split(m)
    return entry, seg, seen


@pytest.mark.parametrize("why", ["always", "pinned", "busy", "in flight", "off",
                                 "measured", "moe"])
def test_a_split_stays_split(macs, gate, monkeypatch, why):
    """Under cluster: always, with a pin set at run time, while a request
    holds it or any request is in flight, with rehome_idle_s 0, or when
    the whole model is short of the room free now (the measured gate, or
    a MoE's keep check), the split stays as today."""
    m = macs
    seen = None
    if why == "always":
        entry, seg = _always(m)
    elif why == "pinned":
        entry, seg = _pinned(m)
    elif why == "busy":
        entry, seg = _busy(m)
    elif why == "in flight":
        entry, seg = _in_flight(m)
    elif why == "off":
        entry, seg = _off(m)
    elif why == "measured":
        entry, seg = _measured(m, gate)
    else:
        entry, seg, seen = _moe(m, monkeypatch)
    m.short["now"] = False
    m.clock[0] += 100 * IDLE
    assert m.alpha.pool.rehome_idle() == []
    assert split_entry(m.alpha, m.path) is entry and entry.split is not None
    assert segments(m.beta) == [seg]
    # The next request takes the split.
    assert m.alpha.acquire(m.path, Spec(cluster=PINNED)) is entry
    if why == "measured":
        assert gate["freeing"][-1] >= entry.footprint > 0
    if seen is not None:
        assert seen[-1] == {"freeing": entry.footprint, "ask": True}


def test_a_whole_load_short_at_its_gate_splits_again_and_waits_longer(macs, gate, caplog):
    """The question finds room and the split closes, but the whole build's
    measure defers: the model splits again rather than defer, so it stays
    served, and its next try waits twice as long. One that ends whole
    resets the wait."""
    m = macs
    caplog.set_level(logging.INFO)
    entry, _seg = _split(m)
    m.short["now"] = False
    real = m.alpha.pool._rehome_fits

    def fits(e):
        got = real(e)
        gate["short"] = True           # memory taken between question and load
        return got

    m.alpha.pool._rehome_fits = fits
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    again = split_entry(m.alpha, m.path)
    assert again is not entry and again.split is not None and len(segments(m.beta)) == 1
    assert ("cluster: tiny.gguf is split again: the whole model did not fit at its load; "
            "the next try waits 600 s idle") in caplog.text
    del m.alpha.pool._rehome_fits
    gate["short"] = False
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == []
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert again.gone.wait(60)
    assert split_entry(m.alpha, m.path).split is None
    assert m.alpha.pool._rehome_misses == {}


@pytest.mark.parametrize("when", ["at the question", "after the question"])
def test_a_rehome_drops_no_table_another_model_holds(make_node, gguf, monkeypatch, gate,
                                                     when):
    """A model of alpha's holds a lookup table in memory whose room the
    whole model would need under the byte budget. Held at the question,
    the split stays; held from after the question, the whole load splits
    again over beta's segment. The table is never asked to drop."""
    from gmlx.stream import table_hold as th
    from test_residency import GB
    from test_residency_segment import _held_table

    monkeypatch.setattr(th, "_WAIT_S", 2.0)
    m = _macs(make_node, gguf, monkeypatch, budget_gb=1.6, footprints={gguf[0]: 1.0})
    tables = contextlib.ExitStack()
    try:
        entry, seg = _split(m)
        m.short["now"] = False

        def hold():
            tables.enter_context(_held_table(int(0.8 * GB)))

        if when == "at the question":
            hold()
        else:
            _before_the_whole_load(m, hold)
        m.clock[0] += IDLE
        got = m.alpha.pool.rehome_idle()
        assert not any(h.asked for h in th._HOLDERS.values())
        if when == "at the question":
            assert got == [] and split_entry(m.alpha, m.path) is entry
        else:
            assert got == [m.path]
            (again,) = _chat(m.alpha, m.path)
            assert again is not entry and again.split is not None
            assert segments(m.beta) == [seg]
    finally:
        tables.close()
        m.alpha.close()
        m.beta.close()


def test_a_table_the_split_holds_leaves_with_it_at_the_question(make_node, gguf,
                                                                 monkeypatch, gate):
    """The split's own share holds a lookup table in memory, a weight of
    the share: the question reads it as freed with the split, not as a
    table another model holds, and the whole model re-homes."""
    from gmlx.serve.residency_pool import _table_models
    from gmlx.stream import table_hold as th
    from test_residency import GB

    m = _macs(make_node, gguf, monkeypatch, budget_gb=1.6, footprints={gguf[0]: 1.0})
    tables = contextlib.ExitStack()
    try:
        entry, _seg = _split(m)
        # The test's generator stands in for the split's loaded share.
        model = type("Model", (), {})()
        entry.response_generator = SimpleNamespace(model=model)
        assert _table_models(entry)[0] is model
        tables.enter_context(_held_by(model, int(0.8 * GB)))
        assert th.reclaimable_bytes() == int(0.8 * GB)
        m.short["now"] = False
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert not any(h.asked for h in th._HOLDERS.values())
    finally:
        tables.close()
        m.alpha.close()
        m.beta.close()


@contextlib.contextmanager
def _held_by(model, nbytes):
    """A worker that holds ``model``'s ``nbytes`` table in memory and has
    stepped once."""
    from gmlx.stream import table_hold as th

    ready, stop = threading.Event(), threading.Event()

    def run():
        th.hold(model, nbytes)
        th.at_step_boundary()
        ready.set()
        stop.wait(30)
        th.worker_exited()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(10)
    try:
        yield
    finally:
        stop.set()
        t.join(10)
        th.released(model)


def test_a_split_s_failed_table_drop_counts_its_table_once(macs, gate, monkeypatch):
    """A split's footprint, its share's layer costs, carries a table its
    share holds in memory. When that table's drop fails, the entry's bytes
    count it once: in the pool's ledger and in the re-home's detach."""
    from gmlx.serve import residency_pool
    from gmlx.stream import table_hold as th
    from test_residency import GB

    m = macs
    entry, _seg = _split(m)
    model = type("Model", (), {})()
    entry.response_generator = SimpleNamespace(model=model)
    table = int(0.3 * GB)
    monkeypatch.setattr(th, "failed_bytes",
                        lambda *ms: table if any(x is model for x in ms) else 0)
    pool = m.alpha.pool
    assert residency_pool._failed_table_bytes(entry) == table
    assert pool._entry_bytes(entry) == entry.footprint + entry.snapshot_bytes
    tearing: list = []
    inner = pool._detach

    def detach(e, torn):
        inner(e, torn)
        if e is entry:
            tearing.append(e.tearing)

    monkeypatch.setattr(pool, "_detach", detach)
    m.short["now"] = False
    m.clock[0] += IDLE
    assert pool.rehome_idle() == [m.path]
    assert tearing == [entry.footprint + entry.snapshot_bytes]


def test_a_rehome_s_whole_load_and_its_question_may_drop_no_table(macs, gate, monkeypatch):
    """The re-home's question and its whole load reach the measured gate
    with no leave to drop a table another model holds in memory."""
    m = macs
    _split(m)
    m.short["now"] = False
    seen: list = []
    inner = _mem_policy.preload_gate

    def gate_of(weight_bytes, model_id, **kw):
        run = rehoming.get()
        if model_id == m.path and (kw.get("ask") or (run is not None and not run.forming)):
            seen.append((bool(kw.get("ask")), kw.get("reclaim", True)))
        return inner(weight_bytes, model_id, **kw)

    monkeypatch.setattr(_mem_policy, "preload_gate", gate_of)
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert {ask for ask, _ in seen} == {True, False}
    assert all(reclaim is False for _, reclaim in seen), seen


def test_a_kept_model_stays_kept_through_its_rehome(macs, gate):
    m = macs
    entry, _seg = _split(m)
    m.alpha.pool.set_keep(m.path, True)
    m.short["now"] = False
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    whole = split_entry(m.alpha, m.path)
    assert whole.split is None and m.path in m.alpha.pool._keep_paths
    m.clock[0] += 100 * IDLE
    assert m.alpha.pool.reap_idle() == [] and split_entry(m.alpha, m.path) is whole


def _short_after_question(m, gate):
    """The question finds room; the memory is taken before the load."""
    real = m.alpha.pool._rehome_fits

    def fits(e):
        got = real(e)
        gate["short"] = True
        return got

    m.alpha.pool._rehome_fits = fits


def _chat(mac, path):
    return [e for e in mac.pool._entries.values() if e.model_path == path and e.is_chat]


def _taken_at_close(m, entry, then):
    """The question finds room; ``then()`` runs as the re-home takes
    ``entry`` out of the pool, before the whole load."""
    pool = m.alpha.pool
    real = pool._detach

    def detach(e, torn):
        real(e, torn)
        if e is entry:
            then()

    pool._detach = detach


def _before_the_whole_load(m, then):
    """``then()`` runs once the split has closed, before the whole load,
    on a thread of its own, as another request's load would."""
    pool = m.alpha.pool
    real = pool.acquire
    ran: list = []

    def acquire(*a, **k):
        if rehoming.get() is not None and not ran:
            ran.append(1)
            t = threading.Thread(target=then)
            t.start()
            t.join(60)
        return real(*a, **k)

    pool.acquire = acquire


def _beta_full(m, monkeypatch):
    """Beta has no room for a segment it does not hold now."""
    real = m.beta.pool.acquire

    def acquire(path, adapter_path, model_kind, **kw):
        if model_kind == SEGMENT_KIND:
            raise SegmentNoRoom("beta's room was taken")
        return real(path, adapter_path, model_kind, **kw)

    monkeypatch.setattr(m.beta.pool, "acquire", acquire)


def _serves(m, entry):
    """``entry``'s split runs the whole model's forward."""
    split = entry.split
    got = drive(split.owner, split.owner.make_cache())
    for g, w in zip(got, whole_logits(m.path)):
        assert mx.array_equal(g, w)


def test_a_rehome_drains_no_segment_another_mac_placed_here(macs, gate, monkeypatch,
                                                            caplog):
    """The whole load after the question is short at its measure, and a
    busy segment beta placed on alpha would cover it: the model splits
    again, and the segment serves on."""
    m = macs
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(m.beta.pool, "_wont_fit", lambda *a, **k: WONT)
    assert m.beta.acquire(m.other, Spec(cluster=PINNED)).split is not None
    (theirs,) = [s for s in segments(m.alpha) if s.model_path == m.other]
    held = m.alpha.pool.acquire(m.other, None, SEGMENT_KIND,
                                cache_key_extra=theirs.cache_key[3:],
                                build_spec=theirs.segment.spec)
    try:
        entry, _seg = _split(m)
        m.short["now"] = False
        m.alpha.pool.drain_wait_s = 1.0
        gate["short_bytes"] = 1.0
        _short_after_question(m, gate)
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        (again,) = _chat(m.alpha, m.path)
        assert again is not entry and again.split is not None
        assert not theirs.draining and "draining" not in caplog.text
        assert "cluster: tiny.gguf is split again" in caplog.text
    finally:
        m.alpha.pool.release(held)


@pytest.mark.parametrize("beta", ["up", "down"])
def test_a_rehome_unloads_no_other_model(make_node, gguf, monkeypatch, gate, caplog, beta):
    """An idle model loaded between the question and the load leaves no
    room for the whole model: the model splits again over beta's segment,
    or with beta gone since the close it unloads and its next request
    loads it. The idle model stays."""
    caplog.set_level(logging.INFO)
    m = _macs(make_node, gguf, monkeypatch, budget_gb=1.6,
              footprints={gguf[0]: 1.0, os.path.join(os.path.dirname(gguf[0]), "zed.gguf"): 0.8})
    try:
        entry, seg = _split(m)
        hops = list(entry.split.hops)
        m.short["now"] = False

        def taken():
            m.alpha.acquire(m.zed, Spec())
            if beta == "down":
                for h in hops:
                    h.link.close("beta went down")

        _before_the_whole_load(m, taken)
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        (zed,) = _chat(m.alpha, m.zed)
        assert zed.split is None and "evicting" not in caplog.text
        if beta == "up":
            (again,) = _chat(m.alpha, m.path)
            assert again is not entry and again.split is not None
            assert segments(m.beta) == [seg]
        else:
            assert _chat(m.alpha, m.path) == []
            assert ("cluster: tiny.gguf did not load whole: the whole model does not fit beside "
                    "the models resident here; its split did not form again: its segment on "
                    "beta: its link closed; it unloads, and its next request loads it"
                    ) in caplog.text
    finally:
        m.alpha.close()
        m.beta.close()


@pytest.mark.parametrize("since", ["a request", "a pin"])
def test_a_request_or_pin_after_the_question_keeps_the_split(macs, gate, caplog, since):
    """A request in flight, or a pin set at run time, between the question
    and the close: the split stays, with no miss."""
    m = macs
    caplog.set_level(logging.INFO)
    entry, seg = _split(m)
    m.short["now"] = False
    real = m.alpha.pool._rehome_fits

    def fits(e):
        got = real(e)
        if since == "a request":
            m.alpha.pool._in_flight_fn = lambda: 1
        else:
            m.alpha.splits.pin(m.path, Pins(nodes=("alpha", "beta"), cuts=(2,)))
        return got

    m.alpha.pool._rehome_fits = fits
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == []
    assert split_entry(m.alpha, m.path) is entry and entry.split is not None
    assert segments(m.beta) == [seg]
    assert m.alpha.pool._rehome_misses == {} and "split again" not in caplog.text


def test_the_question_leaves_the_keepalive_beating(macs, gate, monkeypatch, caplog):
    """The question measures without yielding the residency keep-alive:
    after one that finds the whole model short, the next idle tick still
    beats. The short question doubles the model's wait."""
    m = macs
    caplog.set_level(logging.INFO)
    _split(m)
    m.short["now"] = False
    asked = []

    def measured(*a, **k):
        asked.append(k.get("ask", False))
        return REAL_GATE(*a, **k)

    monkeypatch.setattr(_mem_policy, "preload_gate", measured)
    from gmlx.memory import ceiling as _mem_ceiling

    monkeypatch.setattr(_mem_ceiling, "headroom_bytes", lambda *a, **k: 1.0)
    beats = []
    monkeypatch.setenv("GMLX_RESIDENCY_KEEPALIVE_S", "600")
    monkeypatch.setattr(residency_keepalive, "_last_active", 100.0)
    monkeypatch.setattr(residency_keepalive, "_last_beat", 101.0)
    monkeypatch.setattr(residency_keepalive, "_yielded", False)
    monkeypatch.setattr(residency_keepalive, "_pressure", lambda: False)
    monkeypatch.setattr(residency_keepalive, "_squeeze", lambda: "")
    monkeypatch.setattr(residency_keepalive, "_beat", lambda: beats.append(1))
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == []
    assert asked and set(asked) == {True}
    assert residency_keepalive.idle_tick(now=102.5) and beats == [1]
    assert ("cluster: tiny.gguf does not fit this Mac whole yet; it stays split, and the "
            "next try waits 600 s idle") in caplog.text
    tries = len(asked)
    m.clock[0] += 2 * IDLE - 1
    assert m.alpha.pool.rehome_idle() == [] and len(asked) == tries
    m.clock[0] += 1
    assert m.alpha.pool.rehome_idle() == [] and len(asked) > tries


@pytest.mark.parametrize("ends", ["whole", "split again"])
def test_a_rehome_keeps_the_ttl_running(macs, gate, ends):
    """A re-home is no use of the model: the entry it loads keeps the
    split's last access, so the idle TTL unloads it on time."""
    m = macs
    t0 = m.clock[0]
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED), ttl=900)
    assert entry.split is not None
    m.short["now"] = False
    if ends == "split again":
        _short_after_question(m, gate)
    m.clock[0] = t0 + IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    (got,) = _chat(m.alpha, m.path)
    assert got is not entry and (got.split is None) == (ends == "whole")
    assert got.last_access == entry.last_access and got.seq == entry.seq
    m.clock[0] = t0 + 899
    assert m.alpha.pool.reap_idle() == []
    m.clock[0] = t0 + 900
    assert m.alpha.pool.reap_idle() == [m.path]


@pytest.mark.parametrize("reload", ["always", "other cuts"])
def test_a_split_a_config_reload_changed_stays_until_it_unloads(macs, gate, reload):
    """A reload gives the model another load signature: its old split is
    no longer the configured model and stays until it unloads. The new
    one re-homes by its own setting."""
    from gmlx.config import build_config
    from gmlx.serve import bridge_vlm as serving

    m = macs
    pool = m.alpha.pool

    def load(cluster):
        serving.register_resolved_models(
            build_config({"models": {"tiny": {"path": m.path, "cluster": cluster}}}))
        _path, spec = serving.resolve_request_model("tiny")
        entry = pool.acquire(m.path, None, "auto", cache_key_extra=spec.load_signature(),
                             build_spec=spec, loaded_as="tiny")
        pool.release(entry)
        assert entry.split is not None
        return entry

    try:
        stale = load({"cuts": [2]})
        new = load({"split": "always", "cuts": [2]} if reload == "always" else {"cuts": [1]})
        m.short["now"] = False
        m.clock[0] += IDLE
        got = pool.rehome_idle()
        entries = _chat(m.alpha, m.path)
        assert stale in entries and stale.split is not None
        if reload == "always":
            assert got == [] and new in entries and new.split is not None
        else:
            (whole,) = [e for e in entries if e is not stale]
            assert got == [m.path] and whole is not new and whole.split is None
    finally:
        serving.clear_resolved_models()


def test_an_unload_resets_the_wait(macs, gate):
    """A split that unloads takes its misses with it: the model's next
    split tries a re-home after rehome_idle_s again."""
    m = macs
    t0 = m.clock[0]
    m.alpha.acquire(m.path, Spec(cluster=PINNED), ttl=900)
    m.short["now"] = False
    _short_after_question(m, gate)
    m.clock[0] = t0 + IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert len(m.alpha.pool._rehome_misses) == 1
    del m.alpha.pool._rehome_fits
    gate["short"] = False
    m.clock[0] = t0 + 900
    assert m.alpha.pool.reap_idle() == [m.path]
    assert m.alpha.pool._rehome_misses == {}
    m.short["now"] = True
    m.alpha.acquire(m.path, Spec(cluster=PINNED))
    m.short["now"] = False
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert split_entry(m.alpha, m.path).split is None


@pytest.mark.parametrize("pinned", [False, True], ids=["plain", "pinned"])
def test_a_rehome_whose_whole_load_is_short_forms_the_split_again_over_its_segments(
        macs, gate, monkeypatch, caplog, pinned):
    """Memory is taken as the split closes: the whole load is short at its
    measure, and beta has no room for a segment it does not hold. The
    split forms again with its old plan over the segment kept loaded on
    beta, with no new LOAD, and serves the model's next request, a pinned
    model's too."""
    m = macs
    caplog.set_level(logging.INFO)
    if pinned:
        m.alpha.pool._pinned_paths.add(m.path)
    entry, seg = _split(m)
    m.short["now"] = False

    def taken():
        gate["short"] = True
        _beta_full(m, monkeypatch)

    _taken_at_close(m, entry, taken)
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    (again,) = _chat(m.alpha, m.path)
    assert again is not entry and again.split is not None
    assert segments(m.beta) == [seg] and not seg.gone.is_set()
    assert m.alpha.acquire(m.path, Spec(cluster=PINNED)) is again
    _serves(m, again)
    assert ("cluster: tiny.gguf is split again: the whole model did not fit at its load; "
            "the next try waits 600 s idle") in caplog.text


def test_a_rehome_whose_share_no_longer_fits_unloads_the_model_and_drains_nothing(
        macs, gate, caplog):
    """As the split closes, memory is taken past this Mac's share too, and
    a busy segment beta placed on alpha would cover it: nothing drains.
    The model unloads with one line naming both, the segment kept on beta
    unloads, and the model's next request loads it as a cold load does."""
    m = macs
    caplog.set_level(logging.INFO)
    m.beta.pool._wont_fit = lambda *a, **k: WONT
    assert m.beta.acquire(m.other, Spec(cluster=PINNED)).split is not None
    (theirs,) = [s for s in segments(m.alpha) if s.model_path == m.other]
    held = m.alpha.pool.acquire(m.other, None, SEGMENT_KIND,
                                cache_key_extra=theirs.cache_key[3:],
                                build_spec=theirs.segment.spec)
    try:
        entry, seg = _split(m)
        share = entry.rebuild.prep.local.weight_bytes
        assert 0 < share < 1e8
        m.short["now"] = False
        m.alpha.pool.drain_wait_s = 1.0
        gate["short_bytes"] = 1.0
        _taken_at_close(m, entry, lambda: gate.update(short=True, share=True))
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert _chat(m.alpha, m.path) == []
        assert not theirs.draining and "draining" not in caplog.text
        assert seg.gone.wait(60)
        (line,) = [r.getMessage() for r in caplog.records
                   if "did not load whole" in r.getMessage()]
        assert line == (
            "cluster: tiny.gguf did not load whole: the whole model is short of the room free "
            "now: model load deferred: short; its split did not form again: this Mac's share "
            f"of {round(share / 1e6)} MB is 1 MB short of the room free now; it unloads, "
            "and its next request loads it")
        gate.update(short=False, share=False)
        assert m.alpha.acquire(m.path, Spec(cluster=PINNED)).split is None
    finally:
        m.alpha.pool.release(held)


def test_a_moe_rehome_whose_experts_no_longer_fit_forms_the_split_again(macs, gate,
                                                                       monkeypatch):
    """As the split closes, a MoE's keep check finds its resident set no
    longer fits, and beta has no room for a segment it does not hold: the
    split forms again over the segment kept, and no expert streams."""
    from gmlx.stream import table_stream

    m = macs
    entry, seg = _split(m)
    m.short["now"] = False
    streamed: list = []
    monkeypatch.setattr(table_stream, "stream_experts_for_memory",
                        lambda path, why=None: streamed.append(why))
    no_room = SimpleNamespace(fits=False, reason="the experts do not fit", unwired_bytes=None,
                              table_bytes=0, mtp_off=False, settle_bytes=0)

    def taken():
        monkeypatch.setattr(m.alpha.pool, "_keep_check", lambda *a, **k: (no_room, 0, 0))
        _beta_full(m, monkeypatch)

    _taken_at_close(m, entry, taken)
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    (again,) = _chat(m.alpha, m.path)
    assert again.split is not None and segments(m.beta) == [seg]
    assert [w for w in streamed if w] == []
    _serves(m, again)


def test_a_whole_build_that_fails_after_its_gate_forms_the_split_again(macs, gate,
                                                                      monkeypatch):
    """The whole build fails past its gate (its capacity table refuses
    width 1): the split forms again over the segment kept and serves."""
    m = macs
    real = capacity.install_boot_table
    refuse = {"on": False}

    def table(gguf_path, weight_bytes, model_id, env=None, kv_costs=None):
        if refuse["on"] and kv_costs is None and gguf_path == m.path:
            raise RuntimeError(f"model cannot fit at width 1: {model_id}")
        return real(gguf_path, weight_bytes, model_id, env=env, kv_costs=kv_costs)

    monkeypatch.setattr(capacity, "install_boot_table", table)
    entry, seg = _split(m)
    m.short["now"] = False
    _taken_at_close(m, entry, lambda: refuse.update(on=True))
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    (again,) = _chat(m.alpha, m.path)
    assert again.split is not None and segments(m.beta) == [seg]
    _serves(m, again)


def test_the_peers_segments_unload_only_once_the_whole_entry_is_in_place(macs, gate,
                                                                         monkeypatch):
    """While the whole model builds, the split's segment on beta stays
    loaded and its link open; once the whole entry is in place it
    unloads."""
    m = macs
    real = capacity.install_boot_table
    entry, seg = _split(m)
    hops = list(entry.split.hops)
    m.short["now"] = False
    seen: list = []

    def table(gguf_path, weight_bytes, model_id, env=None, kv_costs=None):
        if kv_costs is None and gguf_path == m.path:
            assert wait_split_closes(30)
            seen.append([h.link.closed for h in hops])
        return real(gguf_path, weight_bytes, model_id, env=env, kv_costs=kv_costs)

    monkeypatch.setattr(capacity, "install_boot_table", table)
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert seen == [[False]]
    assert split_entry(m.alpha, m.path).split is None
    assert wait_split_closes(30) and all(h.link.closed for h in hops)
    assert seg.gone.wait(60) and segments(m.beta) == []


# What a split learns at its re-home.

def _served(m):
    """Alpha's split after a prompt and two decode steps, its identity and
    what its ledgers measured; no profile is saved yet."""
    entry, seg = _split(m)
    split = entry.split
    drive(split.owner, split.owner.make_cache())
    ident = entry.rebuild.prep.identity
    assert profile.load(m.alpha.node.home, ident) is None
    return entry, seg, ident, _decodes(profile.measure(split))


def _decodes(doc):
    return {name: n["decode_samples"] for name, n in doc["nodes"].items()}


def test_a_split_its_rehome_closes_learns_what_it_served(macs, gate):
    """A split that served requests and loads whole at its re-home folds
    their times into its profile, as its unload does."""
    m = macs
    entry, seg, ident, measured = _served(m)
    assert measured == {"alpha": 2, "beta": 2}
    m.short["now"] = False
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert split_entry(m.alpha, m.path).split is None
    assert seg.gone.wait(60) and wait_split_closes(60)
    doc = profile.load(m.alpha.node.home, ident)
    assert doc is not None and doc["source"] == "served" and _decodes(doc) == measured


def test_a_split_formed_again_at_its_rehome_learns_each_stage_once(macs, gate):
    """The whole load is short at its measure, and the split forms again
    over its kept segment: the re-home learns nothing. Once the split
    formed again serves and unloads, its profile holds each stage once,
    those before the re-home and those after."""
    m = macs
    entry, seg, ident, before = _served(m)
    m.short["now"] = False
    _taken_at_close(m, entry, lambda: gate.update(short=True))
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    (again,) = _chat(m.alpha, m.path)
    assert again is not entry and again.split is not None and segments(m.beta) == [seg]
    assert wait_split_closes(60) and profile.load(m.alpha.node.home, ident) is None
    drive(again.split.owner, again.split.owner.make_cache())
    both = _decodes(profile.measure(again.split))
    assert both == {name: 2 * n for name, n in before.items()}
    assert m.alpha.pool.evict(m.path) and again.gone.wait(60) and seg.gone.wait(60)
    assert wait_split_closes(60)
    doc = profile.load(m.alpha.node.home, ident)
    assert doc is not None and _decodes(doc) == both


@pytest.mark.parametrize("bench", [False, True], ids=["learn-false", "bench"])
def test_a_split_made_at_a_pin_without_learning_learns_nothing_at_its_rehome(macs, gate,
                                                                            bench):
    """A split made at a pin set with learn false, a bench arm's too,
    learns nothing when it loads whole once the pin is dropped."""
    m = macs
    m.alpha.splits.pin(m.path, Pins(nodes=("alpha", "beta"), cuts=(2,)), learn=False,
                       bench=bench)
    entry, seg, ident, _measured = _served(m)
    assert not entry.rebuild.prep.learn
    m.alpha.splits.pin(m.path, None)
    m.short["now"] = False
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert split_entry(m.alpha, m.path).split is None
    assert seg.gone.wait(60) and wait_split_closes(60)
    assert profile.load(m.alpha.node.home, ident) is None


def test_the_rehomed_entry_takes_the_ttl_its_last_request_set(macs, gate):
    m = macs
    t0 = m.clock[0]
    entry = m.alpha.acquire(m.path, Spec(cluster=PINNED), ttl=900)
    m.short["now"] = False
    m.clock[0] = t0 + 10
    assert m.alpha.acquire(m.path, Spec(cluster=PINNED), ttl=3600) is entry
    m.clock[0] = t0 + 10 + IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    (now,) = _chat(m.alpha, m.path)
    assert now.split is None and now.ttl == 3600
    m.clock[0] = t0 + 10 + 3599
    assert m.alpha.pool.reap_idle() == []
    m.clock[0] = t0 + 10 + 3600
    assert m.alpha.pool.reap_idle() == [m.path]


def test_the_question_waits_for_no_segment_the_governor_took(macs, gate, monkeypatch, caplog):
    """While segments the memory governor took still tear down, the
    question waits for none of them and reads the whole model short: the
    split stays, and its next try waits longer."""
    m = macs
    caplog.set_level(logging.INFO)
    entry, _seg = _split(m)
    m.short["now"] = False
    m.alpha.pool.drain_wait_s = 1.0
    pool = m.alpha.pool
    monkeypatch.setattr(pool, "shed_segment_bytes", lambda: int(2e9))
    waits: list = []
    real = pool._shed_settled
    monkeypatch.setattr(pool, "_shed_settled", lambda: waits.append(1) or real())
    m.clock[0] += IDLE
    assert pool.rehome_idle() == [] and waits == []
    assert split_entry(m.alpha, m.path) is entry
    assert ("cluster: tiny.gguf does not fit this Mac whole yet; it stays split, and the "
            "next try waits 600 s idle") in caplog.text


def test_the_question_runs_with_the_build_lock_held_to_the_close(macs, gate):
    """No build of this process lands between the question's measure and
    the close."""
    m = macs
    pool = m.alpha.pool
    _split(m)
    m.short["now"] = False
    held: list = []
    real = pool._rehome_fits
    pool._rehome_fits = lambda e: held.append(pool._build_lock.locked()) or real(e)
    m.clock[0] += IDLE
    assert pool.rehome_idle() == [m.path] and held == [True]


def test_a_split_rehomes_when_a_reload_removes_the_id_that_built_it(macs, gate):
    """Two ids load the file under one signature and share the split; a
    reload removes the id that built it. The other still names it, so it
    re-homes."""
    from gmlx.config import build_config
    from gmlx.serve import bridge_vlm as serving

    m = macs
    pool = m.alpha.pool
    cl = {"cuts": [2]}

    def load(mid):
        _path, spec = serving.resolve_request_model(mid)
        entry = pool.acquire(m.path, None, "auto", cache_key_extra=spec.load_signature(),
                             build_spec=spec, loaded_as=mid)
        pool.release(entry)
        return entry

    try:
        serving.register_resolved_models(build_config(
            {"models": {"a": {"path": m.path, "cluster": cl},
                        "b": {"path": m.path, "cluster": cl}}}))
        entry = load("a")
        assert load("b") is entry and entry.split is not None
        serving.register_resolved_models(build_config(
            {"models": {"b": {"path": m.path, "cluster": cl}}}))
        assert load("b") is entry
        m.short["now"] = False
        m.clock[0] += IDLE
        assert pool.rehome_idle() == [m.path]
        assert split_entry(m.alpha, m.path).split is None
    finally:
        serving.clear_resolved_models()


class _Request:
    """A request for ``path`` on a thread of its own. :meth:`start`
    returns once it waits for a re-home, reaches the build lock or ends;
    ``parked`` is set once it waits for a re-home or ends."""

    def __init__(self, m, path=None, spec=None):
        self.m, self.path, self.spec = m, path or m.path, spec or Spec(cluster=PINNED)
        self.got = self.error = None
        self.there, self.parked = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._run, name="request", daemon=True)
        pool = m.alpha.pool
        real = pool._worker_for

        def worker_for(*a, **k):
            if threading.current_thread() is self.thread:
                self.there.set()
            return real(*a, **k)

        def seam(name):
            if name == "rehome-wait" and threading.current_thread() is self.thread:
                self.there.set()
                self.parked.set()

        pool._worker_for = worker_for
        pool._seam = seam

    def _run(self):
        try:
            self.got = self.m.alpha.acquire(self.path, self.spec)
        except Exception as e:  # noqa: BLE001 - the test reads it
            self.error = e
        finally:
            self.there.set()
            self.parked.set()

    def start(self):
        self.thread.start()
        assert self.there.wait(60)

    def served(self):
        self.thread.join(60)
        assert not self.thread.is_alive(), "the request still waits"
        assert self.error is None, f"the request got {self.error!r}"
        return self.got


def _forms_again_once_parked(m, req, first=None):
    """The split forms again only once ``req`` waits for the re-home or
    has ended; ``first`` runs before that."""
    pool = m.alpha.pool
    real = pool._rehome_again

    def again(*a, **k):
        if first is not None:
            first()
        assert req.parked.wait(60)
        return real(*a, **k)

    pool._rehome_again = again


def _theirs_busy(m, monkeypatch):
    """A busy segment beta placed on alpha (other.gguf's), and its hold."""
    monkeypatch.setattr(m.beta.pool, "_wont_fit", lambda *a, **k: WONT)
    assert m.beta.acquire(m.other, Spec(cluster=PINNED)).split is not None
    (theirs,) = [s for s in segments(m.alpha) if s.model_path == m.other]
    held = m.alpha.pool.acquire(m.other, None, SEGMENT_KIND,
                                cache_key_extra=theirs.cache_key[3:],
                                build_spec=theirs.segment.spec)
    return theirs, held


@pytest.mark.parametrize("segment", ["none", "busy"])
def test_a_request_while_the_whole_load_fails_takes_the_split_formed_again(
        macs, gate, monkeypatch, caplog, segment):
    """A request arrives while the re-home's whole build runs, and that
    build is short at its measure. The request waits for the re-home and
    takes the split formed again: it loads nothing of its own and drains
    no busy segment beta placed on alpha."""
    m = macs
    caplog.set_level(logging.INFO)
    theirs, held = _theirs_busy(m, monkeypatch) if segment == "busy" else (None, None)
    try:
        entry, seg = _split(m)
        m.short["now"] = False
        m.alpha.pool.drain_wait_s = 1.0
        gate["short_bytes"] = 1.0
        _short_after_question(m, gate)
        req = _Request(m)
        gate["then"]["whole"] = req.start
        _forms_again_once_parked(m, req)
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        got = req.served()
        (again,) = _chat(m.alpha, m.path)
        assert got is again and again is not entry and again.split is not None
        assert segments(m.beta) == [seg]
        assert "draining" not in caplog.text
        if theirs is not None:
            assert not theirs.draining
    finally:
        if held is not None:
            m.alpha.pool.release(held)


@pytest.mark.parametrize("when", ["before the split forms again", "behind another load"])
def test_a_request_while_the_rehome_runs_evicts_no_model(make_node, gguf, monkeypatch, gate,
                                                         caplog, when):
    """An idle model loaded after the close leaves no room for the whole
    model. A request for the model that arrives before its split forms
    again, or that queues behind that idle model's load, waits for the
    re-home and takes the split formed again: the idle model stays."""
    caplog.set_level(logging.INFO)
    m = _macs(make_node, gguf, monkeypatch, budget_gb=1.6,
              footprints={gguf[0]: 1.0, os.path.join(os.path.dirname(gguf[0]), "zed.gguf"): 0.8})
    try:
        entry, seg = _split(m)
        m.short["now"] = False
        req = _Request(m)
        if when == "behind another load":
            gate["then"][m.zed] = req.start
            _forms_again_once_parked(m, req)
        else:
            _forms_again_once_parked(m, req, first=req.start)
        _before_the_whole_load(m, lambda: m.alpha.acquire(m.zed, Spec()))
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        got = req.served()
        (again,) = _chat(m.alpha, m.path)
        assert got is again and again.split is not None and segments(m.beta) == [seg]
        assert _chat(m.alpha, m.zed) and "evicting" not in caplog.text
    finally:
        m.alpha.close()
        m.beta.close()


def _beside_a_segment(make_node, gguf, monkeypatch, zed=None):
    """Alpha's budget holds the whole model and beta's 1 GB segment of
    other.gguf, held busy, but not a second copy of the model. ``zed``
    is zed.gguf's footprint in GB, when it has one."""
    folder = os.path.dirname(gguf[0])
    m = _macs(make_node, gguf, monkeypatch, budget_gb=2.5,
              footprints={gguf[0]: 1.0, os.path.join(folder, "other.gguf"): 1.0,
                          **({os.path.join(folder, "zed.gguf"): zed} if zed else {})})
    theirs, held = _theirs_busy(m, monkeypatch)
    pool = m.alpha.pool
    with pool._lock:
        theirs.footprint = int(1e9)
        pool._publish()
    pool.drain_wait_s = 1.0
    return m, theirs, held


def test_a_request_while_the_whole_load_succeeds_takes_it_and_drains_nothing(
        make_node, gguf, monkeypatch, gate, caplog):
    """A request arrives while the re-home's whole build runs, and the
    build succeeds: the request takes the whole entry, no second load
    runs, and no busy segment beta placed on alpha drains."""
    caplog.set_level(logging.INFO)
    m, theirs, held = _beside_a_segment(make_node, gguf, monkeypatch)
    try:
        _split(m)
        m.short["now"] = False
        req = _Request(m)
        gate["then"]["whole"] = req.start
        loads = len(m.alpha.loads)
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        got = req.served()
        (whole,) = _chat(m.alpha, m.path)
        assert got is whole and whole.split is None and len(m.alpha.loads) == loads + 1
        assert not theirs.draining and "draining" not in caplog.text
    finally:
        m.alpha.pool.release(held)
        m.alpha.close()
        m.beta.close()


def test_a_request_behind_another_load_drains_no_segment_while_the_rehome_runs(
        make_node, gguf, monkeypatch, gate, caplog):
    """An idle model loads after the close, beside a busy segment beta
    placed on alpha, and leaves no room for the whole model. A request
    for the model that queues behind that load waits for the re-home
    before it takes any room: it drains no segment and takes the split
    formed again."""
    caplog.set_level(logging.INFO)
    m, theirs, held = _beside_a_segment(make_node, gguf, monkeypatch, zed=0.8)
    try:
        _entry, seg = _split(m)
        m.short["now"] = False
        req = _Request(m)
        gate["then"][m.zed] = req.start
        _forms_again_once_parked(m, req)
        _before_the_whole_load(m, lambda: m.alpha.acquire(m.zed, Spec()))
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        got = req.served()
        (again,) = _chat(m.alpha, m.path)
        assert got is again and again.split is not None and segments(m.beta) == [seg]
        assert _chat(m.alpha, m.zed)
        assert not theirs.draining and "draining" not in caplog.text
    finally:
        m.alpha.pool.release(held)
        m.alpha.close()
        m.beta.close()


def test_two_requests_for_one_model_drain_nothing_for_a_second_copy(make_node, gguf,
                                                                    monkeypatch, gate, caplog):
    """A second request for a model whose cold load is in flight counts
    that build once, as the copy it takes: no busy segment beta placed on
    alpha drains, and one load serves both."""
    caplog.set_level(logging.INFO)
    m, theirs, held = _beside_a_segment(make_node, gguf, monkeypatch)
    try:
        m.short["now"] = False
        req = _Request(m)
        gate["then"][m.path] = req.start
        loads = len(m.alpha.loads)
        first = m.alpha.acquire(m.path, Spec(cluster=PINNED))
        assert req.served() is first and first.split is None
        assert len(m.alpha.loads) == loads + 1
        assert not theirs.draining and "draining" not in caplog.text
    finally:
        m.alpha.pool.release(held)
        m.alpha.close()
        m.beta.close()


def test_a_load_beside_a_build_that_lands_idle_drains_no_segment(make_node, gguf, monkeypatch,
                                                                gate, caplog):
    """A load of another model that ends at once, as a warm-up's, builds
    when a request for the model walks the room beside a busy segment
    beta placed on alpha. The walk counts no build in flight: the other
    model lands idle, the eviction can take it, and no segment drains."""
    caplog.set_level(logging.INFO)
    m, theirs, held = _beside_a_segment(make_node, gguf, monkeypatch, zed=1.0)
    try:
        m.short["now"] = False
        req = _Request(m)
        gate["then"][m.zed] = req.start
        m.alpha.acquire(m.zed, Spec())
        got = req.served()
        assert got.model_path == m.path and got.split is None
        assert not theirs.draining and "draining" not in caplog.text
    finally:
        m.alpha.pool.release(held)
        m.alpha.close()
        m.beta.close()


def test_a_load_that_passed_the_first_lookup_before_the_split_waits_for_its_rehome(macs,
                                                                                   gate):
    """A load not counted in flight, as a warm-up's, passes the first
    lookup before the model is loaded and stalls before the build lock.
    A request loads the model split meanwhile, which goes idle and
    re-homes. The stalled load finds the re-home at the build lock: it
    waits for it, builds no copy of its own and takes the whole model."""
    m = macs
    pool = m.alpha.pool
    builds: list = []
    real_build = pool._build

    def build(*a, **k):
        builds.append(threading.current_thread().name)
        return real_build(*a, **k)

    pool._build = build
    go, past, parked = threading.Event(), threading.Event(), threading.Event()
    real_prepare = pool._prepare_split

    def prepare(*a, **k):
        if threading.current_thread().name == "warm":
            past.set()
            assert go.wait(60)
        return real_prepare(*a, **k)

    def seam(name):
        if name == "rehome-wait" and threading.current_thread().name == "warm":
            parked.set()

    pool._prepare_split = prepare
    pool._seam = seam
    box: dict = {}

    def warm_up():
        try:
            box["got"] = m.alpha.acquire(m.path, Spec(cluster=PINNED))
        except Exception as e:  # noqa: BLE001 - the test reads it
            box["error"] = e
        finally:
            parked.set()

    warm = threading.Thread(target=warm_up, name="warm", daemon=True)
    warm.start()
    assert past.wait(60)
    _split(m)
    m.short["now"] = False

    def let_it_go():
        go.set()
        assert parked.wait(60)

    _before_the_whole_load(m, let_it_go)
    m.clock[0] += IDLE
    assert pool.rehome_idle() == [m.path]
    warm.join(60)
    assert not warm.is_alive() and "error" not in box
    (whole,) = _chat(m.alpha, m.path)
    assert box["got"] is whole and whole.split is None and "warm" not in builds


def test_a_close_that_raises_still_lets_go_of_the_rehomes_hold(macs, gate, monkeypatch):
    """The close of the peers' segments raises at the re-home's end: the
    whole entry is in place, the re-home holds it no more, and the model
    is no longer re-homing."""
    m = macs
    _split(m)
    m.short["now"] = False
    real = residency_rehome.close_split_soon

    def close_soon(kept):
        real(kept)
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(residency_rehome, "close_split_soon", close_soon)
    m.clock[0] += IDLE
    with pytest.raises(RuntimeError):
        m.alpha.pool.rehome_idle()
    (whole,) = _chat(m.alpha, m.path)
    assert whole.split is None and (whole.busy, whole.retained) == (0, 0)
    assert m.alpha.pool._rehomes == {}


def test_a_request_for_another_model_does_not_wait_for_the_rehome(macs, gate, monkeypatch):
    """While a re-home runs, past its whole load, a request for another
    model loads it and is served."""
    m = macs
    _split(m)
    m.short["now"] = False
    seen: dict = {}
    real = residency_rehome.close_split_soon

    def close_soon(kept):
        seen["running"] = [k[0] for k in m.alpha.pool._rehomes]
        req = _Request(m, m.zed, Spec())
        req.start()
        seen["got"] = req.served()
        return real(kept)

    monkeypatch.setattr(residency_rehome, "close_split_soon", close_soon)
    m.clock[0] += IDLE
    assert m.alpha.pool.rehome_idle() == [m.path]
    assert seen["running"] == [m.path] and seen["got"].model_path == m.zed
    assert split_entry(m.alpha, m.path).split is None


# M20, M21, M22: end_split_closes hangs up snapshotted hops of a closing
# Prepared; _rehome_again aborts when splits is None during shutdown; and
# concurrent pin or evict cancels / overrides an in-flight re-home.

def test_end_split_closes_hangs_up_stuck_prepared_hops():
    from gmlx.cluster.prepare import Prepared
    from gmlx.serve.residency_teardown import close_split_soon, end_split_closes

    entered = threading.Event()
    unblocked = threading.Event()
    closed: list = []

    class _StuckLink:
        def close(self, why):
            closed.append(why)
            unblocked.set()

    class _StuckHop:
        def __init__(self):
            self.link = _StuckLink()

        def unload(self):
            entered.set()
            assert unblocked.wait(10)

    hop = _StuckHop()
    splits = SimpleNamespace(_end=lambda p: None)
    prep = Prepared(splits, "/stuck.gguf", "auto", None)
    prep.hops = [hop]
    t = close_split_soon(prep)
    assert entered.wait(10)
    assert end_split_closes(timeout_s=0.05) is False
    t.join(10)
    assert not t.is_alive() and closed


def test_rehome_aborts_on_shutdown_and_respects_concurrent_pin_or_evict(
        make_node, gguf, monkeypatch):
    m = _macs(make_node, gguf, monkeypatch)
    try:
        entry = m.alpha.acquire(m.path, Spec())
        assert entry.split is not None
        m.short["now"] = False
        m.clock[0] += IDLE + 1.0

        # M21: _rehome_again aborts and returns None when pool.splits is None.
        run = residency_rehome._Run(entry)
        run.kept = SimpleNamespace(
            model_path=m.path, local=SimpleNamespace(weight_bytes=1 << 20), hops=[],
        )
        saved_splits = m.alpha.pool.splits
        m.alpha.pool.splits = None
        try:
            got = m.alpha.pool._rehome_again(
                run, entry.rebuild, {}, "tiny.gguf", RuntimeError("whole failed"),
            )
            assert got is None
        finally:
            m.alpha.pool.splits = saved_splits

        # M22 (evict): explicit evict while whole load is in flight cancels re-home.
        evicted_mid = [False]
        real_acquire = m.alpha.pool.acquire

        def spy_acquire(path, *a, **kw):
            if not evicted_mid[0] and rehoming.get() is not None:
                evicted_mid[0] = True
                assert m.alpha.pool.evict(m.path) is True
            return real_acquire(path, *a, **kw)

        monkeypatch.setattr(m.alpha.pool, "acquire", spy_acquire)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert evicted_mid[0]
        assert m.alpha.pool.resident_entry(m.path) is None
        assert wait_split_closes(10)

        # M22 (pin): concurrent matching pin during re-home whole load raises
        # NeedsPeers and re-forms the split instead of loading whole.
        monkeypatch.setattr(m.alpha.pool, "acquire", real_acquire)
        m.short["now"] = True
        entry2 = m.alpha.acquire(m.path, Spec())
        assert entry2.split is not None
        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        pinned_mid = [False]

        def pin_mid(path, *a, **kw):
            if not pinned_mid[0] and rehoming.get() is not None:
                pinned_mid[0] = True
                m.alpha.splits.pin(
                    m.path,
                    Pins(nodes=entry2.split.plan.nodes, cuts=entry2.split.plan.cuts),
                )
            return real_acquire(path, *a, **kw)

        monkeypatch.setattr(m.alpha.pool, "acquire", pin_mid)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert pinned_mid[0]
        res = m.alpha.pool.resident_entry(m.path)
        assert res is not None and res.split is not None
    finally:
        m.alpha.close()
        m.beta.close()


# When a concurrent pin installs different cuts or nodes while a re-home runs
# (either during the whole load or while re-forming), re-homing unloads instead
# of installing the stale split.

def test_rehome_unloads_when_concurrent_pin_changes_cuts(make_node, gguf, monkeypatch):
    m = _macs(make_node, gguf, monkeypatch)
    try:
        entry = m.alpha.acquire(m.path, Spec())
        assert entry.split is not None
        old_cuts = entry.split.plan.cuts
        new_cuts = (1,) if old_cuts != (1,) else (3,)
        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        pinned_mid = [False]
        real_acquire = m.alpha.pool.acquire

        def pin_new_cuts(path, *a, **kw):
            if not pinned_mid[0] and rehoming.get() is not None:
                pinned_mid[0] = True
                m.alpha.splits.pin(m.path, Pins(nodes=("alpha", "beta"), cuts=new_cuts))
            return real_acquire(path, *a, **kw)

        monkeypatch.setattr(m.alpha.pool, "acquire", pin_new_cuts)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert pinned_mid[0]
        # Must unload (not re-install the old cuts) so the next request loads at new_cuts.
        assert m.alpha.pool.resident_entry(m.path) is None
        assert wait_split_closes(10)

        # If a differing pin arrives after the whole load fails while run.forming
        # is rebuilding this Mac's share, _rehome_insert_check cancels insertion.
        run = residency_rehome._Run(entry)
        run.forming = True
        run.kept = SimpleNamespace(
            model_path=m.path,
            plan=SimpleNamespace(nodes=("alpha", "beta"), cuts=old_cuts),
        )
        tok = rehoming.set(run)
        try:
            with pytest.raises(residency_rehome._RehomeCancelled):
                m.alpha.pool._rehome_insert_check(m.path)
            # If splits becomes None while run.forming, _rehome_insert_check also cancels.
            saved_splits = m.alpha.pool.splits
            m.alpha.pool.splits = None
            try:
                with pytest.raises(residency_rehome._RehomeCancelled):
                    m.alpha.pool._rehome_insert_check(m.path)
            finally:
                m.alpha.pool.splits = saved_splits
        finally:
            rehoming.reset(tok)

        # close_splits() cancels any active re-home runs and closes run.kept hops.
        closed_hops: list[str] = []
        active = residency_rehome._Run(entry)
        active.kept = SimpleNamespace(
            taken=False,
            hops=(),
            close=lambda: closed_hops.append("closed"),
        )
        with m.alpha.pool._lock:
            m.alpha.pool._rehome_runs[entry.cache_key] = active
        try:
            assert m.alpha.pool.close_splits() is True
            assert active.cancelled is True
            assert active.kept is None
            assert closed_hops == ["closed"]
        finally:
            with m.alpha.pool._lock:
                m.alpha.pool._rehome_runs.pop(entry.cache_key, None)
    finally:
        m.alpha.close()
        m.beta.close()


def test_retained_preload_hold_transfers_across_rehome_and_prunes_on_forced_evict(
        make_node, gguf, monkeypatch):
    from gmlx.serve.patches import routes as patch_routes
    from gmlx.serve.residency import _BusyHold

    m = _macs(make_node, gguf, monkeypatch)
    saved_holds = list(patch_routes._PRELOAD_HOLDS)
    patch_routes._PRELOAD_HOLDS.clear()
    try:
        entry = m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
        assert entry.split is not None
        hold = _BusyHold(m.alpha.pool, entry)
        patch_routes._PRELOAD_HOLDS.append(hold)
        m.alpha.pool.mark_retained(hold)
        assert entry.busy == 1 and entry.retained == 1

        # Re-home to whole: the retained hold transfers onto the replacement entry.
        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        assert m.alpha.pool.rehome_idle() == [m.path]
        whole = split_entry(m.alpha, m.path)
        assert whole is not None and whole is not entry and whole.split is None
        assert whole.busy == 1 and whole.retained == 1
        assert hold._entry is whole
        assert hold in patch_routes._PRELOAD_HOLDS
        # Preload remains eviction-proof against clear(ignore_retained=False).
        assert m.alpha.pool.clear(ignore_retained=False) is False
        assert split_entry(m.alpha, m.path) is whole

        # Forced evict (as POST /v1/cluster/pin uses) evicts whole and prunes _PRELOAD_HOLDS.
        assert m.alpha.pool.evict(m.path, ignore_retained=True, keep_mark=True) is True
        assert m.alpha.pool.resident_entry(m.path) is None
        assert hold not in patch_routes._PRELOAD_HOLDS
        assert hold._entry is None

        # Broken split reaped by reap_idle also drops retained holds and prunes _PRELOAD_HOLDS.
        m.short["now"] = True
        entry2 = m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
        assert entry2.split is not None
        hold2 = _BusyHold(m.alpha.pool, entry2)
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS.append(hold2)
        m.alpha.pool.mark_retained(hold2)
        entry2.split.hops[0].link.close("peer disconnected")
        assert entry2.split.check_links() and entry2.split.broken
        assert m.alpha.pool.reap_idle() == [m.path]
        assert hold2 not in patch_routes._PRELOAD_HOLDS
        assert hold2._entry is None
        with m.alpha.pool._lock:
            assert not m.alpha.pool._retained_holds

        # Concurrent _prune_preload_holds during _release_preload_holds must not
        # raise ValueError or lose a newly appended hold.
        fresh_entry = SimpleNamespace(model_path=m.path)
        h_a = SimpleNamespace(_entry=fresh_entry)
        h_b = SimpleNamespace(_entry=SimpleNamespace(model_path="/other.gguf"))

        def prune_mid_release():
            patch_routes._prune_preload_holds([h_a])
            with patch_routes._PRELOAD_HOLDS_LOCK:
                patch_routes._PRELOAD_HOLDS.append(h_b)

        h_a.release = prune_mid_release
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS.append(h_a)
        assert patch_routes._release_preload_holds(m.alpha.pool, m.path) == 1
        with patch_routes._PRELOAD_HOLDS_LOCK:
            assert h_a not in patch_routes._PRELOAD_HOLDS
            assert h_b in patch_routes._PRELOAD_HOLDS
    finally:
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS[:] = saved_holds
        m.alpha.close()
        m.beta.close()


def test_prepared_close_serializes_and_waits_for_inflight_unload():
    from gmlx.cluster.prepare import Prepared

    entered = threading.Event()
    release = threading.Event()
    unloads: list[str] = []

    class _SlowHop:
        def unload(self):
            unloads.append("start")
            entered.set()
            assert release.wait(10)
            unloads.append("done")

    splits = SimpleNamespace(_end=lambda p: None)
    prep = Prepared(splits=splits, model_path="/m.gguf", identity="a" * 64,
                    policy="always", pins=None, priced=None, plan=None,
                    hops=[_SlowHop()])
    second_waiting = threading.Event()
    second_done = threading.Event()
    real_wait = prep._closed.wait

    def spy_wait(timeout=None):
        second_waiting.set()
        return real_wait(timeout)

    prep._closed.wait = spy_wait
    t1 = threading.Thread(target=prep.close)
    t2 = threading.Thread(target=lambda: (prep.close(), second_done.set()))
    t1.start()
    assert entered.wait(10)
    t2.start()
    # Second caller must enter _closed.wait() rather than returning early.
    assert second_waiting.wait(10)
    assert not second_done.is_set()
    assert unloads == ["start"]
    release.set()
    t1.join(10)
    t2.join(10)
    assert second_done.is_set()
    assert unloads == ["start", "done"]
    assert prep.hops == []


def test_rehome_retained_hold_races_with_release_preload_holds(make_node, gguf, monkeypatch):
    from gmlx.serve.patches import routes as patch_routes
    from gmlx.serve.residency import _BusyHold

    m = _macs(make_node, gguf, monkeypatch)
    with patch_routes._PRELOAD_HOLDS_LOCK:
        saved_holds = list(patch_routes._PRELOAD_HOLDS)
        patch_routes._PRELOAD_HOLDS.clear()
    try:
        # Direction B: _release_preload_holds(only_evicted=True) running while
        # a re-home is actively building the replacement entry must not release
        # the retained hold or strip the pin from the replacement entry.
        entry = m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
        assert entry.split is not None
        hold = _BusyHold(m.alpha.pool, entry)
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS.append(hold)
        m.alpha.pool.mark_retained(hold)

        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        real_acquire = m.alpha.pool.acquire
        released_mid: list[int] = []

        def release_during_build(path, *a, **kw):
            if rehoming.get() is not None and not released_mid:
                released_mid.append(
                    patch_routes._release_preload_holds(
                        m.alpha.pool, None, only_evicted=True
                    )
                )
            return real_acquire(path, *a, **kw)

        monkeypatch.setattr(m.alpha.pool, "acquire", release_during_build)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert released_mid == [0]
        whole = split_entry(m.alpha, m.path)
        assert whole is not None and whole.split is None
        assert whole.busy == 1 and whole.retained == 1
        assert hold._entry is whole and hold._pool is m.alpha.pool
        assert hold in patch_routes._PRELOAD_HOLDS

        # Clean up whole before Direction A.
        assert patch_routes._release_preload_holds(m.alpha.pool, m.path) == 1
        assert m.alpha.pool.evict(m.path) is True

        # Direction A: POST /unload (clear(ignore_retained=True) +
        # _release_preload_holds(only_evicted=True)) landing right after
        # acquire() returns got and before _rehome re-acquires _lock must not
        # resurrect an orphan retained pin onto got.
        monkeypatch.setattr(m.alpha.pool, "acquire", real_acquire)
        m.short["now"] = True
        entry2 = m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
        assert entry2.split is not None
        hold2 = _BusyHold(m.alpha.pool, entry2)
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS.append(hold2)
        m.alpha.pool.mark_retained(hold2)

        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        got_box: list = []

        def unload_after_acquire(path, *a, **kw):
            got = real_acquire(path, *a, **kw)
            if rehoming.get() is not None and not got_box:
                got_box.append(got)
                m.alpha.pool.clear(ignore_retained=True)
                patch_routes._release_preload_holds(
                    m.alpha.pool, None, only_evicted=True
                )
            return got

        monkeypatch.setattr(m.alpha.pool, "acquire", unload_after_acquire)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert len(got_box) == 1
        assert got_box[0].busy == 0 and got_box[0].retained == 0
        assert hold2._pool is None and hold2._entry is None
        assert hold2 not in patch_routes._PRELOAD_HOLDS
        with m.alpha.pool._lock:
            assert not m.alpha.pool._retained_holds
        # Because got was not pinned by an orphan retained hold, clear evicts it cleanly.
        assert m.alpha.pool.clear(ignore_retained=False) is True
        assert m.alpha.pool.resident_entry(m.path) is None
    finally:
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS[:] = saved_holds
        m.alpha.close()
        m.beta.close()


def test_busy_hold_release_handles_cleared_entry_without_calling_pool_release_none():
    from gmlx.serve.residency import _BusyHold

    released: list = []
    pool = SimpleNamespace(release=lambda e: released.append(e))
    entry = SimpleNamespace(model_path="/m.gguf")
    hold = _BusyHold(pool, entry)
    # Simulate concurrent neutering that cleared _entry before release() finished.
    hold._entry = None
    hold.release()
    assert released == []
    assert hold._pool is None and hold._entry is None

    # Normal release still delivers entry once and clears both fields.
    hold2 = _BusyHold(pool, entry)
    hold2.release()
    hold2.release()
    assert released == [entry]
    assert hold2._pool is None and hold2._entry is None

    # mark_retained ignores a hold already neutered (_pool is None or _entry is None)
    # and unmark_retained decrements the entry currently bound to the hold under _lock.
    from test_residency import GB, make_pool

    _, real_pool, _ = make_pool(32, {"/a.gguf": 4, "/b.gguf": 4})
    e1 = real_pool._new_entry(("a", "/a.gguf"), "/a.gguf", 4 * GB, None)
    e2 = real_pool._new_entry(("b", "/b.gguf"), "/b.gguf", 4 * GB, None)
    neutered = _BusyHold(real_pool, e1)
    neutered._pool = None
    real_pool.mark_retained(neutered)
    assert e1.retained == 0
    with real_pool._lock:
        assert neutered not in real_pool._retained_holds

    live_hold = _BusyHold(real_pool, e1)
    real_pool.mark_retained(live_hold)
    assert e1.retained == 1
    with real_pool._lock:
        real_pool._pop_retained_holds(e1)
        real_pool._transfer_retained_holds([live_hold], e2)
    assert e1.retained == 0 and e2.retained == 1 and live_hold._entry is e2
    real_pool.unmark_retained(live_hold)
    assert e2.retained == 0
    with real_pool._lock:
        assert live_hold not in real_pool._retained_holds


def test_close_splits_during_rehome_learn_claims_and_closes_kept_split(
        make_node, gguf, monkeypatch):
    m = _macs(make_node, gguf, monkeypatch)
    try:
        entry, seg = _split(m)
        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        real_learn = m.alpha.pool._rehome_learn
        seen: list[tuple[bool, bool, bool]] = []

        def close_during_learn(run):
            had_kept = run.kept is not None
            closed = m.alpha.pool.close_splits()
            cleared = run.kept is None
            seen.append((had_kept, closed, cleared))
            return real_learn(run)

        monkeypatch.setattr(m.alpha.pool, "_rehome_learn", close_during_learn)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert seen == [(True, True, True)]
        assert seg.gone.wait(60) and wait_split_closes(60)
    finally:
        m.alpha.close()
        m.beta.close()


def test_entry_membership_checks_use_identity_not_value_equality():
    """take_retained_hold and re-home residency checks must use object identity
    so two _Entry records with identical keys and MLX arrays never raise
    ValueError on dataclass __eq__."""
    import mlx.core as mx

    from gmlx.serve.residency import _BusyHold
    from test_residency import GB, make_pool

    _, pool, _ = make_pool(32, {"/a.gguf": 4})
    arr = mx.zeros((2, 2))
    e1 = pool._new_entry(("a", "/a.gguf"), "/a.gguf", 4 * GB, None)
    e2 = pool._new_entry(("a", "/a.gguf"), "/a.gguf", 4 * GB, None)
    e1.model_cache = [arr]
    e2.model_cache = [arr]
    hold = _BusyHold(pool, e1)
    pool.mark_retained(hold)
    with pool._lock:
        pool._entries[e2.cache_key] = e2
    # e1 is evicted (e2 replaced it at the same cache_key); identity check must
    # recognize e1 as not resident without invoking dataclass value equality.
    action, taken_entry, _end = pool.take_retained_hold(hold, only_evicted=True)
    assert action == "release" and taken_entry is e1


def test_clear_keeps_rehome_active_when_replacement_entry_is_busy(
        make_node, gguf, monkeypatch):
    """If pool.clear(ignore_retained=False) runs after re-home acquire inserts
    the busy replacement entry got, clear skips got and must not cancel got's
    re-home run or drop its preload holds."""
    from gmlx.serve.patches import routes as patch_routes
    from gmlx.serve.residency import _BusyHold

    m = _macs(make_node, gguf, monkeypatch)
    saved_holds = list(patch_routes._PRELOAD_HOLDS)
    patch_routes._PRELOAD_HOLDS.clear()
    try:
        entry = m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
        assert entry.split is not None
        hold = _BusyHold(m.alpha.pool, entry)
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS.append(hold)
        m.alpha.pool.mark_retained(hold)

        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        real_acquire = m.alpha.pool.acquire
        cleared = [False]

        def clear_after_acquire(path, *a, **kw):
            got = real_acquire(path, *a, **kw)
            if not cleared[0] and rehoming.get() is not None:
                cleared[0] = True
                assert m.alpha.pool.clear(ignore_retained=False) is False
            return got

        monkeypatch.setattr(m.alpha.pool, "acquire", clear_after_acquire)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert cleared[0]
        whole = split_entry(m.alpha, m.path)
        assert whole is not None and whole is not entry and whole.split is None
        assert whole.busy == 1 and whole.retained == 1
        assert hold._entry is whole
        assert hold in patch_routes._PRELOAD_HOLDS
    finally:
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS[:] = saved_holds
        m.alpha.close()
        m.beta.close()


def test_warm_resident_stops_after_close_splits_and_rehome_rechecks_live_policy(
        make_node, gguf, monkeypatch):
    """_warm_resident must not loop/reload after close_splits() sets
    _splits_closed during shutdown, and _rehome must re-check _live_spec /
    _rehome_policy after _rehome_fits() returns."""
    import asyncio

    from gmlx.memory.policy import LoadDeferred
    from gmlx.serve.patches import request_flow, routes as patch_routes

    m = _macs(make_node, gguf, monkeypatch)
    try:
        # 1. _rehome aborts if config reload flips policy to "always" during _rehome_fits.
        entry = m.alpha.acquire(m.path, Spec())
        assert entry.split is not None
        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        real_fits = m.alpha.pool._rehome_fits
        live_policy = ["auto"]

        def fits_then_reload(e):
            ok = real_fits(e)
            live_policy[0] = "always"
            return ok

        monkeypatch.setattr(m.alpha.pool, "_rehome_fits", fits_then_reload)
        monkeypatch.setattr(
            m.alpha.pool, "_live_spec",
            lambda e: Spec(cluster=SimpleNamespace(split=live_policy[0])),
        )
        assert m.alpha.pool.rehome_idle() == []
        still = split_entry(m.alpha, m.path)
        assert still is entry and still.split is not None

        # 2. _warm_resident raises LoadDeferred instead of reloading once
        # close_splits() marks the pool shutting down.
        loads = [0]
        monkeypatch.setattr(patch_routes, "_get_pool", lambda: m.alpha.pool)
        monkeypatch.setattr(
            patch_routes, "_load_resident",
            lambda mid, adapter: loads.__setitem__(0, loads[0] + 1) or None,
        )
        assert m.alpha.pool.close_splits() is True
        assert m.alpha.pool._splits_closed is True
        with pytest.raises(LoadDeferred, match="shutting down"):
            asyncio.run(request_flow._warm_resident("tiny", None))
        assert loads == [0]
    finally:
        m.alpha.close()
        m.beta.close()


def test_clear_non_ignored_preserves_retained_rehome_during_phase2_cold_load(
        make_node, gguf, monkeypatch):
    """If pool.clear(ignore_retained=False) runs during Phase 2 of _rehome
    (after old entry was detached with its retained hold popped, before the
    replacement whole model is inserted), clear must keep the re-home active
    so the retained preload hold transfers intact."""
    from gmlx.serve.patches import routes as patch_routes
    from gmlx.serve.residency import _BusyHold

    m = _macs(make_node, gguf, monkeypatch)
    saved_holds = list(patch_routes._PRELOAD_HOLDS)
    patch_routes._PRELOAD_HOLDS.clear()
    try:
        entry = m.alpha.pool.acquire(m.path, None, "auto", build_spec=Spec(cluster=PINNED))
        assert entry.split is not None
        hold = _BusyHold(m.alpha.pool, entry)
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS.append(hold)
        m.alpha.pool.mark_retained(hold)

        m.short["now"] = False
        m.clock[0] += IDLE + 1.0
        real_acquire = m.alpha.pool.acquire
        cleared = [False]

        def clear_before_insert(path, *a, **kw):
            if not cleared[0] and rehoming.get() is not None:
                cleared[0] = True
                # Phase 2: entry is detached from _entries and got is not yet inserted.
                assert not m.alpha.pool._in_pool(entry)
                assert m.alpha.pool.clear(ignore_retained=False) is False
                assert not rehoming.get().cancelled
            return real_acquire(path, *a, **kw)

        monkeypatch.setattr(m.alpha.pool, "acquire", clear_before_insert)
        assert m.alpha.pool.rehome_idle() == [m.path]
        assert cleared[0]
        whole = split_entry(m.alpha, m.path)
        assert whole is not None and whole is not entry and whole.split is None
        assert whole.busy == 1 and whole.retained == 1
        assert hold._entry is whole
        assert hold in patch_routes._PRELOAD_HOLDS
    finally:
        with patch_routes._PRELOAD_HOLDS_LOCK:
            patch_routes._PRELOAD_HOLDS[:] = saved_holds
        m.alpha.close()
        m.beta.close()
