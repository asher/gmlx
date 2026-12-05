"""QSAKVCache.pos holds a row's mrope position for every row the cache
holds, once any append has passed positions.

A text-only turn prefills with ``pos=None`` (scalar-offset rope), while its
decode and speculative verify pass positions built from a zero
``rope_deltas``. An APC restore slices ``pos`` to ``offset``, and the suffix
prefill again appends without positions. The positions stream then fell
behind ``offset`` and the next verify's write took an empty slice:
``[broadcast_shapes] Shapes (3,1,10) and (3,1,0)`` (qwen4-35b-a3b, v0.5.10).

A row written without positions was roped at its cache index on all three
mrope axes, so that is the position the stream holds for it."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from gmlx.cache import prefix_cache
from gmlx.models.qwen4_exp.model import QSAKVCache

H, D, DI = 2, 16, 8


def _rows(n, seed=0):
    mx.random.seed(seed)
    return (mx.random.normal((1, H, n, D)), mx.random.normal((1, H, n, D)),
            mx.random.normal((1, n, DI)))


def _text_pos(start, n):
    """The ``[3, 1, n]`` block a zero-delta decode or verify passes."""
    return mx.broadcast_to(
        mx.arange(start, start + n, dtype=mx.int32)[None, None], (3, 1, n))


def _covered(c):
    """``pos`` spans ``offset``; returns the covered rows as NumPy."""
    assert c.pos is not None
    assert c.pos.shape[2] >= c.offset
    return np.asarray(c.pos[:, :, :c.offset])


def _arange3(start, stop):
    return np.broadcast_to(np.arange(start, stop, dtype=np.int32),
                           (3, 1, stop - start))


def _restored(c, p):
    """The cache an APC hit hands back: ``state`` sliced to ``p``."""
    st = c.state
    st = (st[0][..., :p, :], st[1][..., :p, :], st[2][:, :p],
          st[3][:, :, :p])
    return QSAKVCache.from_state(st, c.meta_state)


def _agent_turn(prompt, decoded):
    """A text prefill, then ``decoded`` decode steps that pass positions."""
    c = QSAKVCache(4)
    c.append_qsa(*_rows(prompt))
    for i in range(decoded):
        c.append_qsa(*_rows(1, 100 + i), pos=_text_pos(prompt + i, 1))
    return c


@pytest.mark.parametrize("suffix", [200, 600, 5072])
def test_verify_after_restore_and_text_suffix_writes_its_positions(suffix):
    """The failing request shape: restore, text suffix past the spare
    capacity, then a 10-row verify (9 drafts + 1)."""
    prompt, decoded = 1000, 20
    c = _restored(_agent_turn(prompt, decoded), prompt + decoded)
    c.append_qsa(*_rows(suffix, 1))
    off = c.offset
    c.append_qsa(*_rows(10, 2), pos=_text_pos(off, 10))
    mx.eval(c.pos)
    assert c.offset == off + 10
    assert np.array_equal(_covered(c), _arange3(0, off + 10))


def test_the_logged_request_lengths():
    """Prefix 28715 (28600 prompt + 115 decode rows), suffix 5072."""
    c = _restored(_agent_turn(28600, 115), 28715)
    c.append_qsa(*_rows(5072, 1))
    c.append_qsa(*_rows(10, 2), pos=_text_pos(c.offset, 10))
    mx.eval(c.pos)
    assert np.array_equal(_covered(c), _arange3(0, c.offset))


def test_positions_created_mid_stream_cover_the_text_prefill():
    """The first positioned append after a text prefill: rows before it
    hold their cache index, not zeros the indexer would rope at 0."""
    c = QSAKVCache(4)
    c.append_qsa(*_rows(37))
    c.append_qsa(*_rows(1, 1), pos=_text_pos(37, 1))
    assert np.array_equal(_covered(c), _arange3(0, 38))


def test_a_text_append_inside_spare_capacity_overwrites_stale_rows():
    """After a verify rollback ``pos`` keeps rejected rows past ``offset``;
    a text append that lands on them must not leave their values."""
    c = QSAKVCache(4)
    c.append_qsa(*_rows(16))
    c.append_qsa(*_rows(1, 1), pos=_text_pos(16, 1))
    c.append_qsa(*_rows(4, 2), pos=_text_pos(500, 4))  # rejected drafts
    c.trim(4)
    assert c.pos.shape[2] >= c.offset + 4
    c.append_qsa(*_rows(4, 3))
    assert np.array_equal(_covered(c), _arange3(0, 21))


def test_vision_positions_survive_a_restore_and_text_suffix():
    """Rows written with real mrope positions keep them; only rows written
    without positions take their cache index."""
    c = QSAKVCache(4)
    img = np.stack([np.full(12, 3), np.repeat(np.arange(3), 4),
                    np.tile(np.arange(4), 3)]).astype(np.int32)[:, None]
    c.append_qsa(*_rows(12), pos=mx.array(img))
    c = _restored(c, 12)
    c.append_qsa(*_rows(700, 1))
    got = _covered(c)
    assert np.array_equal(got[:, :, :12], img)
    assert np.array_equal(got[:, :, 12:], _arange3(12, 712))


def test_a_prefix_snapshot_round_trip_keeps_coverage():
    c = _agent_turn(300, 5)
    snap = prefix_cache._snapshot_entry(c)
    mx.eval(snap[1])
    fresh = QSAKVCache(4)
    prefix_cache._restore_entry(fresh, snap)
    fresh.append_qsa(*_rows(400, 1))
    fresh.append_qsa(*_rows(10, 2), pos=_text_pos(fresh.offset, 10))
    assert np.array_equal(_covered(fresh), _arange3(0, 715))


def test_a_restored_entry_with_short_positions_is_repaired():
    """APC entries stored before the fix hold pos narrower than offset
    (disk skeletons on a running server's cache dir). The next positioned
    write fills the missing rows with their index, not an empty slice."""
    c = _agent_turn(1000, 20)
    st = c.state
    short = st[:3] + (st[3][:, :, :1020],)
    r = QSAKVCache.from_state(short, c.meta_state)
    r.offset = 1620  # a skeleton stamps offset past the stored pos width
    r.append_qsa(*_rows(10, 2), pos=_text_pos(1620, 10))
    assert np.array_equal(_covered(r), _arange3(0, 1630))


def test_a_text_only_cache_never_allocates_positions():
    """The pure-text fast path keeps ``pos`` None: no stream to grow."""
    c = QSAKVCache(4)
    c.append_qsa(*_rows(64))
    for i in range(3):
        c.append_qsa(*_rows(1, 10 + i))
    assert c.pos is None
    assert len(c.state) == 3
