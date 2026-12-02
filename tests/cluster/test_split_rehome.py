"""A split model loads whole on its coordinator once it fits there again:
two Macs on loopback, alpha coordinating, the reaper's tick called with a
test clock and no request in flight. CPU only: the GGUF is minted for the
test."""
from __future__ import annotations

import dataclasses
import logging
import os
import threading
from types import SimpleNamespace

import pytest

from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.placement import Pins
from gmlx.config import ModelClusterCfg
from gmlx.serve import capacity
from gmlx.serve.residency_types import building_split
from split_macs import WONT, Mac, Spec, pair_both, segments, split_entry
from test_loader_api import _mint_tiny_llama

pytestmark = pytest.mark.host_gb(64)

PINNED = ModelClusterCfg(cuts=(2,))
IDLE = 300.0
CLOSED = "cluster: tiny.gguf fits this Mac whole now: its split is closed and it loads here whole"


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("rehome") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


@pytest.fixture
def macs(make_node, gguf, monkeypatch):
    """Alpha coordinates and beta holds a copy of the file. The whole model
    does not fit alpha while ``short['now']``; alpha's clock is ``clock``,
    and its server has no request in flight."""
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(gguf[0])
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    short = {"now": True}
    monkeypatch.setattr(alpha.pool, "_wont_fit",
                        lambda *a, **k: WONT if short["now"] else None)
    clock = [1000.0]
    alpha.pool._time_fn = lambda: clock[0]
    alpha.pool._in_flight_fn = lambda: 0
    yield SimpleNamespace(alpha=alpha, beta=beta, path=gguf[0], short=short, clock=clock)
    alpha.close()
    beta.close()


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
    (3 GB short) while ``gate['short']`` and records the bytes each read
    took as freeing. A split's build, and beta's segment loads on their
    own threads, pass."""
    state = {"short": False, "freeing": []}

    def check(weight_bytes, model_id, **kw):
        prep = building_split.get()
        if threading.current_thread().name.startswith("gmlx-segment-load"):
            return
        if prep is not None and prep.ready:
            return
        state["freeing"].append(capacity.freeing_now(kw.get("freeing_bytes", 0)))
        if state["short"]:
            e = capacity.LoadDeferred("model load deferred: 3.0 GB short")
            e.short_bytes = 3e9
            raise e

    monkeypatch.setattr(capacity, "preload_gate", check)
    return state


def test_an_idle_split_loads_whole_once_the_model_fits_this_mac(macs, gate, caplog):
    m = macs
    caplog.set_level(logging.INFO)
    entry, seg = _split(m)
    m.clock[0] += 10 * IDLE
    # Still too big for this Mac: it stays split.
    assert m.alpha.pool.rehome_idle() == []
    assert split_entry(m.alpha, m.path) is entry
    m.short["now"] = False
    # A request touches it; the split waits rehome_idle_s from there.
    m.alpha.acquire(m.path, Spec(cluster=PINNED))
    m.clock[0] += IDLE - 1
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
