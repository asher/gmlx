"""Hy4-flash head starts (``HyV4FlashModel.head_start``): a verify's top
and layer 0's front built ahead, at several widths, and taken up by the
call on the matching input. The call gives the plain call's bits and
leaves the plain call's cache and engram history; a head start the cache
moved past is dropped and the call builds plain.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx.models.hy_v4_flash import model as hm
from gmlx.models.hy_v4_flash import records

from test_hy_v4_flash_records import (
    _KQ_ARGS,
    _bits,
    _ids,
    _kquant,
    _model,
    _start,
)


@pytest.fixture(autouse=True)
def _records_off(monkeypatch):
    monkeypatch.setattr(records, "_ON", [False])
    monkeypatch.setattr(hm, "_VERIFY_LAYER_HOOK", None)


def _stack(kind: str):
    if kind == "bf16":
        return _model()
    model = _model(**_KQ_ARGS)
    _kquant(model)
    return model


def _projects(monkeypatch) -> list:
    """Counts HyV4FlashAttention.project calls."""
    calls = []
    orig = hm.HyV4FlashAttention.project

    def project(self, x):
        calls.append(1)
        return orig(self, x)

    monkeypatch.setattr(hm.HyV4FlashAttention, "project", project)
    return calls


def _state(model, cache) -> list:
    return [_bits(a) for c in cache for a in tree_flatten(c.state)
            if isinstance(a, mx.array)]


def _run(model, ids, rows: int, heads: bool, projects: list):
    """Prompt, a call of ``rows`` rows (on its head start when ``heads``,
    built at widths 1 to 6 first), then a call of 2 rows: both calls'
    logits, the projections the first call ran and the cache's state."""
    cache = _start(model, ids, 20)
    inputs = {w: mx.array([ids[20:20 + w]]) for w in range(1, 7)}
    if heads:
        for w in range(1, 7):
            assert model.model.head_start(inputs[w], cache)
    n = len(projects)
    out = model(inputs[rows], cache)
    mx.eval(out, [c.state for c in cache])
    ran = len(projects) - n
    assert "_head_starts" not in vars(model.model)
    nxt = model(mx.array([ids[20 + rows:22 + rows]]), cache)
    mx.eval(nxt, [c.state for c in cache])
    return [_bits(out), _bits(nxt)], ran, _state(model, cache)


@pytest.mark.parametrize("stack", ["bf16", "kquant"])
@pytest.mark.parametrize("rows", range(1, 7))
def test_a_call_on_its_head_start_gives_the_plain_bits(monkeypatch, rows,
                                                       stack):
    model = _stack(stack)
    projects = _projects(monkeypatch)
    ids = _ids(12, 30)
    plain = _run(model, ids, rows, False, projects)
    got = _run(model, ids, rows, True, projects)
    n_layers = len(model.model.layers)
    assert plain[1] == n_layers
    # Layer 0's projections ran in its head start.
    assert got[1] == n_layers - 1
    for p, g in zip(plain[0] + plain[2], got[0] + got[2]):
        np.testing.assert_array_equal(p, g)


def test_the_request_s_end_releases_the_head_starts_no_call_took():
    from gmlx.models.hy_v4_flash.mtp import HyV4FlashSpecHooks

    model = _model()
    ids = _ids(13, 30)
    cache = _start(model, ids, 20)
    for w in (2, 3):
        assert model.model.head_start(mx.array([ids[20:20 + w]]), cache)
    assert len(vars(model.model)["_head_starts"]) == 2
    HyV4FlashSpecHooks.speculative_drop_head_starts(model)
    assert "_head_starts" not in vars(model.model)


def test_a_head_start_the_cache_moved_past_is_dropped(monkeypatch):
    model = _model()
    inner = model.model
    ids = _ids(13, 30)
    cache = _start(model, ids, 20)
    stale = mx.array([ids[20:23]])
    assert inner.head_start(stale, cache)
    # Another call first: it drops the head start it does not take.
    mx.eval(model(mx.array([ids[20:21]]), cache))
    assert "_head_starts" not in vars(inner)
    assert inner.head_start(stale, cache)
    head = vars(inner)["_head_starts"][0]
    # The cache offset or the engram history moved since (a rollback):
    # the head start is not taken.
    kv0, _ = hm.split_cache(cache[0])
    kv0.offset += 1
    assert inner._take_head(head, cache) is None
    kv0.offset -= 1
    slot = inner._history_slot(cache)
    kept = slot[0]
    slot[0] = mx.array(kept)
    assert inner._take_head(head, cache) is None
    slot[0] = kept
    assert inner._take_head(head, cache) is not None


def test_no_head_start_with_records_on(monkeypatch):
    model = _model()
    cache = _start(model, _ids(14, 24), 20)
    monkeypatch.setattr(records, "_ON", [True])
    assert not model.model.head_start(mx.array([[1, 2]]), cache)
    assert "_head_starts" not in vars(model.model)
