"""A split model loads whole on its coordinator once it fits there again:
two Macs on loopback, alpha coordinating, the reaper's tick called with a
test clock and no request in flight. CPU only: the GGUFs are minted for
the test."""
from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
from types import SimpleNamespace

import pytest

from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.placement import Pins
from gmlx.config import ModelClusterCfg
from gmlx.serve import capacity, residency_keepalive
from gmlx.serve.residency_types import SEGMENT_KIND, building_split
from split_macs import WONT, Mac, Spec, pair_both, segments, split_entry
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
IDLE = 300.0
CLOSED = "cluster: tiny.gguf fits this Mac whole now: its split is closed and it loads here whole"
REAL_GATE = capacity.preload_gate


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
    records the bytes each read took as freeing. A split's build, and the
    segment loads on their own threads, pass."""
    state = {"short": False, "short_bytes": 3e9, "freeing": []}

    def check(weight_bytes, model_id, **kw):
        prep = building_split.get()
        if threading.current_thread().name.startswith("gmlx-segment-load"):
            return
        if prep is not None and prep.ready:
            return
        state["freeing"].append(capacity.freeing_now(kw.get("freeing_bytes", 0)))
        if state["short"]:
            e = capacity.LoadDeferred("model load deferred: short")
            e.short_bytes = state["short_bytes"]
            raise e

    monkeypatch.setattr(capacity, "preload_gate", check)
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
    room for the whole model: the model splits again, or with beta down
    its load defers and its next request loads it. The idle model stays."""
    caplog.set_level(logging.INFO)
    m = _macs(make_node, gguf, monkeypatch, budget_gb=1.6,
              footprints={gguf[0]: 1.0, os.path.join(os.path.dirname(gguf[0]), "zed.gguf"): 0.8})
    try:
        entry, _seg = _split(m)
        m.short["now"] = False
        real = m.alpha.pool._rehome_fits

        def fits(e):
            got = real(e)
            m.alpha.acquire(m.zed, Spec())
            if beta == "down":
                m.alpha.splits._down["beta"] = (time.monotonic() + 600, "down", 1.0)
            return got

        m.alpha.pool._rehome_fits = fits
        m.clock[0] += IDLE
        assert m.alpha.pool.rehome_idle() == [m.path]
        (zed,) = _chat(m.alpha, m.zed)
        assert zed.split is None and "evicting" not in caplog.text
        if beta == "up":
            (again,) = _chat(m.alpha, m.path)
            assert again is not entry and again.split is not None
        else:
            assert _chat(m.alpha, m.path) == []
            assert ("cluster: tiny.gguf did not load after its split closed (model load "
                    "deferred: tiny.gguf does not fit beside the models resident here") in caplog.text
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

    monkeypatch.setattr(capacity, "preload_gate", measured)
    from gmlx.gen import prefill_decay

    monkeypatch.setattr(prefill_decay, "headroom_bytes", lambda *a, **k: 1.0)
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
