"""The row batch of gmlx.cache.row_batch, and the guard that keeps a cache
class with row state of its own off the padded merge.

A KVCache subclass that carries the refusal members (gmlx.cache.refusals)
keeps state a padded BatchKVCache row drops. A decode join used to merge
MSAKVCache and HyV4KVCache through KVCache's inherited merge into a plain
BatchKVCache, so MSA ran dense attention on every joined row. Every such
class now merges by a merge of its own, and the inherited one raises.
"""

from __future__ import annotations

import types

import mlx.core as mx
import pytest

from gmlx.cache import refusals
from gmlx.cache.kv_cache import (BatchKVCache, CacheList, KVCache,
                                 RotatingKVCache, refuses_padded_merge)
from gmlx.cache.row_batch import RowBatchCache


def _filled(c, n=4, d=8):
    k = mx.arange(n * d, dtype=mx.float32).reshape(1, 1, n, d)
    c.update_and_fetch(k, k + 1)
    return c


def _subclasses(cls):
    out, stack = set(), [cls]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in out:
                out.add(sub)
                stack.append(sub)
    return out


def _inherits_padded_merge(cls) -> bool:
    merge = getattr(cls.merge, "__func__", cls.merge)
    return merge in (KVCache.merge.__func__, RotatingKVCache.merge.__func__)


def test_every_class_with_row_state_merges_its_own_way():
    """Every KVCache or RotatingKVCache subclass in the tree that carries
    the refusal members has a merge of its own, or meets the guard. The
    model modules and the fp16 holds are loaded first, so a class added
    there later is checked without a change here."""
    import gmlx.models.granite_switch.model  # noqa: F401
    import gmlx.models.hy_v4.model  # noqa: F401
    import gmlx.models.hy_v4_flash.model  # noqa: F401
    import gmlx.models.minimax_m3  # noqa: F401
    import gmlx.models.qwen4_exp.model  # noqa: F401
    from gmlx.cache.kv_policy import hold_fp16

    hold_fp16(KVCache())
    hold_fp16(RotatingKVCache(64))
    seen = {}
    for cls in _subclasses(KVCache) | _subclasses(RotatingKVCache):
        if not refuses_padded_merge(cls):
            continue
        if _inherits_padded_merge(cls):
            c = cls.__new__(cls)
            with pytest.raises(TypeError, match="merge of its own"):
                cls.merge([c])
            seen[cls.__name__] = "guard"
        else:
            seen[cls.__name__] = "own"
    assert {k: seen.get(k) for k in (
        "MSAKVCache", "HyV4KVCache", "HyV4FlashKVCache", "QSAKVCache",
        "SwitchRouterCache", "Fp16HeldKVCache", "Fp16HeldRotatingKVCache",
    )} == {
        "MSAKVCache": "own", "HyV4KVCache": "own", "HyV4FlashKVCache": "own",
        "QSAKVCache": "own", "SwitchRouterCache": "own",
        "Fp16HeldKVCache": "guard", "Fp16HeldRotatingKVCache": "guard",
    }


def test_the_guard_takes_a_new_class_or_instance():
    class Rows(KVCache):
        to_batch = refusals.refuse_batch

    class Plain(KVCache):
        pass

    with pytest.raises(TypeError, match="Rows"):
        Rows.merge([_filled(Rows())])
    # Reached through the base class with the entry alone.
    with pytest.raises(TypeError, match="Rows"):
        KVCache.merge([_filled(KVCache()), _filled(Rows())])
    # A to_batch bound on the instance.
    held = _filled(KVCache())
    held.to_batch = types.MethodType(refusals.refuse_batch, held)
    with pytest.raises(TypeError):
        KVCache.merge([held])
    merged = Plain.merge([_filled(Plain()), _filled(Plain(), n=2)])
    assert type(merged) is BatchKVCache
    assert merged.left_padding.tolist() == [0, 2]


class _Rows(RowBatchCache):
    pass


def test_rows_join_leave_and_extract_without_padding():
    a, b, c = _filled(KVCache(), 4), _filled(KVCache(), 2), _filled(KVCache(), 3)
    batch = _Rows.merge([a, _Rows([b])])
    assert batch.rows == [a, b]
    batch.extend(c)
    batch.extend(_Rows([a]))
    assert batch.rows == [a, b, c, a]
    assert batch.left_padding.tolist() == [0, 0, 0, 0]
    assert batch.offset.tolist() == [4, 2, 3, 4]
    assert batch.size() == 4 and not batch.empty()
    batch.filter(mx.array([2, 0]))
    assert batch.rows == [c, a]
    batch.filter([1])
    assert batch.rows == [a]

    out = batch.extract(0)
    assert type(out) is KVCache and out is not a and out.offset == 4
    assert mx.array_equal(out.state[0], a.state[0]).item()
    # A write on the live row leaves the copy as it was.
    a.update_and_fetch(mx.ones((1, 1, 1, 8)), mx.ones((1, 1, 1, 8)))
    assert out.offset == 4 and a.offset == 5
    assert mx.array_equal(out.state[0], a.state[0][..., :4, :]).item()
    assert batch.nbytes == a.nbytes


def test_rows_trim_together_and_refuse_right_padding():
    a, b = _filled(KVCache(), 4), _filled(KVCache(), 2)
    batch = _Rows([a, b])
    assert batch.is_trimmable()
    assert batch.trim(3) == 2
    assert batch.offset.tolist() == [2, 0]
    batch.prepare(lengths=[4, 4], right_padding=[0, 0])
    with pytest.raises(ValueError, match="right-pad"):
        batch.prepare(lengths=[4, 3], right_padding=[0, 1])
    assert batch.make_mask(1) is None
    assert batch.make_mask(5) == "causal"
    with pytest.raises(NotImplementedError):
        batch.to_quantized()


def test_a_cache_list_entry_joins_whole():
    """hy_v4's full layer: the latent leads, the indexer keys sit beside
    it, and the row keeps both (``merge_entries``)."""
    from gmlx.models.hy_v4.model import BatchHyV4KVCache, HyV4KVCache

    entries = [CacheList(_filled(HyV4KVCache(), n), _filled(KVCache(), n))
               for n in (4, 2)]
    batch = CacheList.merge(entries)
    assert type(batch) is BatchHyV4KVCache
    assert batch.rows == entries
    assert batch.offset.tolist() == [4, 2]
    # Every member's arrays, unsliced.
    held = batch.state[1]
    for m in entries[1].caches:
        assert any(a is m.keys for a in held)
        assert any(a is m.values for a in held)
    out = batch.extract(1)
    assert [type(m) for m in out.caches] == [HyV4KVCache, KVCache]
    assert [m.offset for m in out.caches] == [2, 2]
    # A list led by a class without merge_entries merges member by member.
    plain = CacheList.merge([CacheList(_filled(KVCache()))] * 2)
    assert type(plain) is CacheList
    assert type(plain.caches[0]) is BatchKVCache


def test_msa_merge_keeps_each_row_and_declines_the_prefix_arm():
    from gmlx.models.minimax_m3 import BatchMSAKVCache, MSAKVCache

    rows = [MSAKVCache(), MSAKVCache()]
    batch = type(rows[0]).merge(rows)
    assert type(batch) is BatchMSAKVCache and batch.rows == rows
    # mlx-vlm's prefix cache calls merge(entries, prefix_lens): None, as
    # before the class defined a merge.
    assert MSAKVCache.merge(rows, [0, 0]) is None


def test_a_join_collects_the_arrays_of_list_rows_for_its_eval():
    """The join's one eval of the no-copy layers takes the arrays of a row
    that is a cache list (Hy4), as it does a plain row's."""
    from gmlx._vendor.mlx_vlm.generate import ar

    k = mx.zeros((1, 2, 4, 8))
    row = CacheList(KVCache(), KVCache())
    row.caches[0].update_and_fetch(k, k)
    out = []
    assert ar._collect_no_copy_eval(RowBatchCache([row]), out)
    held = {id(v) for v in vars(row.caches[0]).values()
            if isinstance(v, mx.array)}
    assert held and held <= {id(a) for a in out}


def test_the_admission_join_collects_the_arrays_of_list_rows(monkeypatch):
    """The installed admission join takes the arrays of a row that is a
    cache list (Hy4) into its one eval, as the copied join does."""
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.cache.apc_pooling import install_batched_cachelist_admission
    from gmlx.upstream.patching import wrapped_with

    monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    install_batched_cachelist_admission()
    join = ar._extend_cache
    # A load earlier in the process may have put the cascade stamp's wrap
    # over it: the join is somewhere in the chain.
    assert wrapped_with(join, "_kq_batched_cachelist")

    k = mx.zeros((1, 2, 4, 8))
    rows = []
    for _ in range(2):
        row = CacheList(KVCache(), KVCache())
        row.caches[0].update_and_fetch(k, k)
        rows.append(row)
    seen: list = []
    real = mx.eval

    def spy(*args):
        for a in args:
            seen.extend(a if isinstance(a, (list, tuple)) else [a])
        return real(*args)

    monkeypatch.setattr(mx, "eval", spy)
    join([RowBatchCache([rows[0]])], [RowBatchCache([rows[1]])])
    held = {id(v) for row in rows for v in vars(row.caches[0]).values()
            if isinstance(v, mx.array)}
    assert held and held <= {id(a) for a in seen}
