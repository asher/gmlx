"""APC participation for DS4PoolingCache stacks + the rotating-safe KV
quantizer (serve KV_BITS).

Gates the merge blockers: a deepseek4 row snapshot must clone (in-memory
exact store), round-trip through a disk shard bit-identically (packed pools
stored packed), and the per-step maybe_quantize_kv_cache replacement must
pack pools / skip rotating caches instead of raising the upstream
NotImplementedError mid-generation."""

import os

import mlx.core as mx
import pytest

from gmlx.cache.apc_pooling import (
    install_pooling_apc_support,
    install_safe_kv_quantization,
)
from gmlx.models.deepseek_v4.cache import DS4PoolingCache

D = 64
MODES = ["fp16", "q8", "fp4"]


@pytest.fixture(scope="module", autouse=True)
def _installed():
    install_pooling_apc_support()
    install_safe_kv_quantization()


def _fp4_available() -> bool:
    if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
        return False
    try:
        import mlx_kquant as kq
    except ImportError:
        return False
    return hasattr(kq, "latent_fp4_pack")


def _mode_pool(mode, **kw):
    if mode == "fp4" and not _fp4_available():
        pytest.skip("latent_fp4_pack is a Metal kernel")
    return _pool(quantized=mode == "q8", packed=mode == "fp4", **kw)


def _pool(quantized=False, rows=9, remainder=2, packed=False, lookback=True):
    c = DS4PoolingCache(4, lookback=lookback)
    if quantized:
        c.quantize_storage(group_size=32, bits=8)
    if packed:
        c.pack_fp4()
    if rows:
        c.update_and_fetch(mx.random.normal((1, rows, D)).astype(mx.float16))
    if remainder:
        c.accumulate_windows(
            mx.random.normal((1, remainder, D)).astype(mx.float16),
            mx.random.normal((1, remainder, 2)).astype(mx.float16),
            0,
        )
        c._undo = None
    if rows and lookback:
        # Ratio-4 overlap lookback: the last completed window's raw rows.
        c._prev_kv = mx.random.normal((1, 4, D)).astype(mx.float16)
        c._prev_gate = mx.random.normal((1, 4, 2)).astype(mx.float16)
    return c


def _same_pool(a, b):
    assert a.ratio == b.ratio
    assert a.lookback == b.lookback
    assert a.remainder == b.remainder
    assert a.size() == b.size()
    assert a._qbits == b._qbits
    assert a.is_packed == b.is_packed
    if a.remainder:
        assert mx.array_equal(
            a.buf_kv[:, : a.remainder], b.buf_kv[:, : b.remainder]
        )
        assert mx.array_equal(
            a.buf_gate[:, : a.remainder], b.buf_gate[:, : b.remainder]
        )
    if a.size():
        assert mx.array_equal(a.pooled_rows, b.pooled_rows)
    assert (a._prev_kv is None) == (b._prev_kv is None)
    if a._prev_kv is not None:
        assert mx.array_equal(a._prev_kv, b._prev_kv)
        assert mx.array_equal(a._prev_gate, b._prev_gate)


@pytest.mark.parametrize("mode", MODES)
def test_clone_roundtrip(mode):
    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(2)
    src = _mode_pool(mode)
    targets = []
    clone = apc._clone_cache_entry_for_apc(
        src, min_capacity_tokens=None, eval_targets=targets
    )
    if targets:
        mx.eval(*targets)
    _same_pool(src, clone)
    assert clone.is_quantized == (mode == "q8")  # packed entries stay packed
    assert clone.is_packed == (mode == "fp4")
    # Decoupled: appending to the source must not leak into the clone.
    n = clone.size()
    src.update_and_fetch(mx.random.normal((1, 1, D)).astype(mx.float16))
    assert clone.size() == n


def test_model_apc_mode_resolves_exact_for_pooling_stack():
    # Gate ahead of every other arm: if the prefix-cache plan finds no
    # capability for DS4PoolingCache, model_apc_mode is None and serve-side
    # APC never engages.
    from gmlx.cache.kv_cache import CacheList, RotatingKVCache

    from gmlx._vendor.mlx_vlm import apc

    stack = [CacheList(RotatingKVCache(max_size=8), _pool(rows=0, remainder=0),
                       _pool(rows=0, remainder=0))]

    class _LM:
        def make_cache(self):
            return stack

    assert apc.model_apc_plan(_LM()).restorable
    assert apc.model_apc_mode(_LM()) == "exact"


def test_apc_engages_for_mlx_lm_origin_model():
    """The serve engagement gate: BatchGenerator drops the APC manager
    outright when model_apc_mode(model) is None. mlx-lm-arch text models
    build their caches from the mlx_lm cache names, which are the owned
    classes the mlx-vlm APC gates take, so the mode resolves with no
    wrapper on make_cache."""
    from gmlx._vendor.mlx_lm.models.cache import KVCache, RotatingKVCache
    from gmlx._vendor.mlx_vlm import apc

    from gmlx.cache import kv_cache

    class _GemmaLike:  # sliding-window + global attention mix
        def make_cache(self):
            return [RotatingKVCache(max_size=8), KVCache()]

    class _DenseLike:
        def make_cache(self):
            return [KVCache(), KVCache()]

    assert apc.model_apc_mode(_GemmaLike()) == "exact"
    assert apc.model_apc_mode(_DenseLike()) == "block"
    assert all(type(c) is kv_cache.KVCache for c in _DenseLike().make_cache())


def test_spec_apc_kill_switch_strips_manager_from_stock(monkeypatch):
    """GMLX_SPEC_APC=0 must keep the manager away from stock ar.py too:
    since mlx-vlm 0.6.4 its post-prefill exact store handles B=1 MTP caches
    (earlier versions silently declined them), so a stashed-but-disabled
    manager still collects stores. Found live by test_l1_kill_switch (which
    needs the real MTP model); this pins the stash wrapper's behavior
    model-free by wrapping a probe class."""
    import importlib
    from types import SimpleNamespace

    import gmlx.spec.engine as engine

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    seen = {}

    class _ProbeBG:
        def __init__(self, model, processor, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(ar, "BatchGenerator", _ProbeBG)
    engine._install_apc_manager_stash()
    mgr = object()

    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", True)
    model = SimpleNamespace()
    ar.BatchGenerator(model, None, draft_model=object(), apc_manager=mgr)
    assert seen["apc_manager"] is None
    assert model._kq_apc_manager is None

    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", False)
    seen.clear()
    model = SimpleNamespace()
    ar.BatchGenerator(model, None, draft_model=object(), apc_manager=mgr)
    assert seen["apc_manager"] is mgr
    assert model._kq_apc_manager is mgr

    # Non-speculative batches are outside the spec kill switch's scope.
    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", True)
    seen.clear()
    ar.BatchGenerator(SimpleNamespace(), None, apc_manager=mgr)
    assert seen["apc_manager"] is mgr


def test_kv_bits_adds_no_apc_off_warning_at_boot(monkeypatch, caplog):
    """mlx-vlm 0.7.3 keeps the APC manager when kv_bits is set. It drops the
    manager only when no APC tier serves the cache stack, which _resolve_l1
    reports on its own. The stash wrapper adds no KV quantization warning,
    whether the constructor keeps the manager or drops it."""
    import importlib
    import logging
    from types import SimpleNamespace

    import gmlx.spec.engine as engine

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")

    class _UpstreamLikeBG:
        drop = False

        def __init__(self, model, processor, **kwargs):
            self.apc_manager = None if self.drop else kwargs.get("apc_manager")

    monkeypatch.setattr(ar, "BatchGenerator", _UpstreamLikeBG)
    monkeypatch.setattr(engine, "_SPEC_APC_DISABLED", False)
    engine._install_apc_manager_stash()
    mgr = object()

    with caplog.at_level(logging.WARNING, logger="gmlx.spec.engine"):
        for drop in (False, True):
            _UpstreamLikeBG.drop = drop
            ar.BatchGenerator(SimpleNamespace(), None, apc_manager=mgr, kv_bits=8)
            ar.BatchGenerator(SimpleNamespace(), None, apc_manager=mgr,
                              kv_bits=8, draft_model=object())
    # The dead-stack probe may warn separately on these bare fakes.
    assert not any("KV quantization" in r.message for r in caplog.records)


def test_warm_batch_adoption_merges_pooling_stack():
    # After an exact hit the engine merges the restored row into batch
    # caches via _merge_exact_cache_entries; a None there silently falls
    # back to cold prefill, so the hit must survive the merge.
    from gmlx.cache.kv_cache import CacheList, RotatingKVCache

    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(7)
    warm = [
        RotatingKVCache(max_size=8),
        CacheList(RotatingKVCache(max_size=8), _pool(rows=8, remainder=0),
                  _pool(rows=8, remainder=0)),
    ]
    for _ in range(6):
        warm[0].update_and_fetch(
            mx.random.normal((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0))
        )
        warm[1].caches[0].update_and_fetch(
            mx.random.normal((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0))
        )
    batch, prefix = apc.make_warm_batch_exact_cache_multi([warm], [6])
    assert batch is not None
    assert prefix == 6
    merged_pool = batch[1].caches[1]
    assert mx.array_equal(
        merged_pool.pooled[0][: warm[1].caches[1].size()],
        warm[1].caches[1].pooled[0],
    )


def test_row_snapshot_v4_stack():
    # The merge blocker: a deepseek4-shaped cache row must snapshot whole.
    from gmlx.cache.kv_cache import CacheList, RotatingKVCache

    from gmlx.cache.snapshot import row_snapshot

    mx.random.seed(3)
    rot = RotatingKVCache(max_size=8)
    for _ in range(3):
        rot.update_and_fetch(
            mx.random.normal((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0))
        )
    idx_pool = _pool(rows=5, remainder=1)
    idx_pool.quantizable = False
    stack = [rot, CacheList(rot, _pool(rows=5, remainder=1), idx_pool)]
    snaps = row_snapshot(stack)
    assert snaps is not None and len(snaps) == 2
    _same_pool(stack[1].caches[1], snaps[1].caches[1])


@pytest.mark.parametrize("mode", MODES)
def test_disk_exact_roundtrip(tmp_path, mode):
    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(4)
    store = apc.DiskBlockStore(tmp_path, namespace="t")
    try:
        src = _mode_pool(mode)
        snapshot = apc._DiskExactCacheSnapshot(
            cache_hash=42,
            token_ids=(1, 2, 3),
            extra_hash=0,
            prompt_cache=[src],
        )
        path = store.dir / f"exact_{42:032x}{store.SUFFIX}"
        store._write_exact_cache_snapshot(path, snapshot)
        loaded = store.load_exact_cache(42)
        assert loaded is not None
        token_ids, _extra, caches = loaded
        assert token_ids == (1, 2, 3)
        _same_pool(src, caches[0])
        assert caches[0].is_quantized == (mode == "q8")
        assert caches[0].is_packed == (mode == "fp4")
    finally:
        stop = getattr(store, "close", None) or getattr(store, "stop", None)
        if callable(stop):
            stop()


@pytest.mark.parametrize("lookback", [True, False])
def test_a_restored_pool_keeps_its_lookback(tmp_path, lookback):
    # The disjoint-window pools of hy_v4_flash and glm5_next take no
    # lookback. A restore that turned it on would prepend the last window
    # to each completion and keep its row, so both tiers carry the flag,
    # and the restored pool pools the next windows as the source does.
    from helpers import apc_disk_restore

    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(6)
    src = _pool(lookback=lookback)
    targets = []
    memory = apc._clone_cache_entry_for_apc(
        src, min_capacity_tokens=None, eval_targets=targets)
    mx.eval(*targets)
    (disk,) = apc_disk_restore(tmp_path, [src], [1, 2, 3])
    for c in (memory, disk):
        _same_pool(src, c)
    kv = mx.random.normal((1, 9, D)).astype(mx.float16)
    gate = mx.random.normal((1, 9, 2)).astype(mx.float16)
    want = src.accumulate_windows(kv, gate, 0)
    for c in (memory, disk):
        got = c.accumulate_windows(kv, gate, 0)
        assert len(got) == len(want)
        for x, y in zip(got, want):
            if isinstance(x, mx.array):
                assert x.shape == y.shape and mx.array_equal(x, y)
            else:
                assert x == y


@pytest.mark.parametrize("remainder, saved", [
    (lambda: mx.array(2), True),
    (lambda: mx.array(2, dtype=mx.int64), True),
    (lambda: None, False),
    (lambda: mx.array([2]), False),
    (lambda: mx.array(2.0), False),
])
def test_a_pool_saves_with_a_remainder_that_is_a_row_count(
        tmp_path, remainder, saved):
    """The remainder a shard records is the open group's row count: a
    host int or a 0-d integer array, as int() took it. Anything else is
    no state a shard can restore, and the save is refused."""
    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(5)
    store = apc.DiskBlockStore(tmp_path, namespace="t")
    try:
        src = _pool()
        src.remainder = remainder()
        snapshot = apc._DiskExactCacheSnapshot(
            cache_hash=7, token_ids=(1, 2), extra_hash=0, prompt_cache=[src])
        path = store.dir / f"exact_{7:032x}{store.SUFFIX}"
        if not saved:
            with pytest.raises(ValueError):
                store._write_exact_cache_snapshot(path, snapshot)
            return
        store._write_exact_cache_snapshot(path, snapshot)
        _, _, caches = store.load_exact_cache(7)
        assert caches[0].remainder == 2
        assert mx.array_equal(caches[0].buf_kv[:, :2], src.buf_kv[:, :2])
    finally:
        stop = getattr(store, "close", None) or getattr(store, "stop", None)
        if callable(stop):
            stop()


def test_a_clone_reads_a_0d_remainder_on_its_own_thread(tmp_path):
    """A remainder that is a 0-d integer array, not evaluated yet, is read
    when the entry is cloned: the disk writer saves the clone on its own
    thread, where an array made on this one cannot be evaluated."""
    import threading

    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(5)
    src = _pool()
    src.remainder = mx.array(1) + 1
    targets: list = []
    clone = apc._clone_cache_entry_for_apc(
        src, min_capacity_tokens=None, eval_targets=targets)
    mx.eval(*targets)
    assert type(clone.remainder) is int and clone.remainder == 2
    store = apc.DiskBlockStore(tmp_path, namespace="t")
    try:
        snapshot = apc._DiskExactCacheSnapshot(
            cache_hash=7, token_ids=(1, 2), extra_hash=0,
            prompt_cache=[clone])
        path = store.dir / f"exact_{7:032x}{store.SUFFIX}"
        errors: list = []

        def write():
            try:
                store._write_exact_cache_snapshot(path, snapshot)
            except Exception as e:
                errors.append(e)

        t = threading.Thread(target=write)
        t.start()
        t.join()
        assert errors == []
        _, _, caches = store.load_exact_cache(7)
        assert caches[0].remainder == 2
    finally:
        stop = getattr(store, "close", None) or getattr(store, "stop", None)
        if callable(stop):
            stop()


def test_a_ratio_4_shard_without_the_lookback_flag_loads_as_a_miss(
        tmp_path):
    # A shard written before the flag does not say whether its ratio-4
    # pool took lookback, so it is not restored; other ratios take none
    # and load as before.
    from helpers import apc_disk_restore

    def unflagged(prefix, metadata):
        metadata.pop(f"{prefix}_lookback", None)

    mx.random.seed(7)
    assert apc_disk_restore(tmp_path / "a", [_pool(lookback=False)],
                            [1, 2, 3], unflagged) is None
    wide = DS4PoolingCache(128)
    wide.update_and_fetch(mx.random.normal((1, 3, D)).astype(mx.float16))
    loaded = apc_disk_restore(tmp_path / "b", [wide], [1, 2, 3], unflagged)
    assert loaded is not None
    _same_pool(wide, loaded[0])


def test_disk_roundtrip_zero_width_values(tmp_path):
    # deepseek4's DSA local caches store keys with zero-width values;
    # mx.save_safetensors rejects zero-size arrays, so the shard writer
    # spills them to metadata and the reader synthesizes zeros.
    from gmlx.cache.kv_cache import CacheList, RotatingKVCache

    from gmlx._vendor.mlx_vlm import apc

    mx.random.seed(8)
    rot = RotatingKVCache(max_size=8)
    for _ in range(5):
        rot.update_and_fetch(
            mx.random.normal((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0))
        )
    stack = [rot, CacheList(RotatingKVCache(max_size=8), _pool(), _pool())]
    for _ in range(5):
        stack[1].caches[0].update_and_fetch(
            mx.random.normal((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0))
        )
    store = apc.DiskBlockStore(tmp_path, namespace="t")
    try:
        snapshot = apc._DiskExactCacheSnapshot(
            cache_hash=7, token_ids=(1, 2, 3), extra_hash=0,
            prompt_cache=stack,
        )
        path = store.dir / f"exact_{7:032x}{store.SUFFIX}"
        store._write_exact_cache_snapshot(path, snapshot)
        assert path.stat().st_size > 0
        loaded = store.load_exact_cache(7)
        assert loaded is not None
        _ids, _extra, caches = loaded
        assert mx.array_equal(caches[0].keys[..., :5, :], rot.keys[..., :5, :])
        assert caches[0].values.shape[-1] == 0
        assert caches[1].caches[0].values.shape[-1] == 0
        _same_pool(stack[1].caches[1], caches[1].caches[1])
    finally:
        stop = getattr(store, "close", None) or getattr(store, "stop", None)
        if callable(stop):
            stop()


def test_safe_kv_quantization_packs_pools_and_skips_rotating():
    from gmlx._vendor.mlx_lm.generate import maybe_quantize_kv_cache
    from gmlx.cache.kv_cache import CacheList, KVCache, RotatingKVCache

    mx.random.seed(5)
    rot = RotatingKVCache(max_size=4)
    for _ in range(6):  # rotated: stock to_quantized would raise NYI
        rot.update_and_fetch(
            mx.random.normal((1, 1, 1, 4)), mx.zeros((1, 1, 1, 0))
        )
    kv = KVCache()
    kv.update_and_fetch(
        mx.random.normal((1, 1, 3, 32)), mx.random.normal((1, 1, 3, 32))
    )
    comp, idx = _pool(rows=5, remainder=0), _pool(rows=5, remainder=0)
    idx.quantizable = False
    pc = [rot, kv, CacheList(RotatingKVCache(max_size=4), comp, idx)]

    maybe_quantize_kv_cache(pc, 0, 32, 8)

    assert pc[0] is rot  # rotating: skipped, not crashed
    assert type(pc[1]).__name__ == "QuantizedKVCache"  # stock conversion kept
    assert comp.is_quantized  # pool packed in place (had rows already)
    assert not idx.is_quantized  # indexer pool opted out
    assert comp.size() == 5


def test_quantize_storage_converts_existing_rows():
    mx.random.seed(6)
    rows = mx.random.normal((1, 9, D)).astype(mx.float16)
    ref = DS4PoolingCache(4)
    ref.update_and_fetch(rows)
    conv = DS4PoolingCache(4)
    conv.update_and_fetch(rows)
    conv.quantize_storage(group_size=32, bits=8)
    assert conv.is_quantized and conv.size() == 9
    err = mx.abs(conv.pooled - ref.pooled).max().item()
    assert err < 0.05
    conv.quantize_storage(group_size=32, bits=8)  # idempotent
    assert conv.size() == 9


# --- pooled kv_bits at prompt-batch construction (serve) --------------------
#
# install_pooled_prompt_kv_quant wraps PromptProcessingBatch.__init__; the
# tests swap in a minimal stand-in class so the wrap is exercised without a
# real model/engine, and monkeypatch restores the module attr afterwards.

from types import SimpleNamespace  # noqa: E402


class _V4ish:
    def __init__(self):
        self.comp = _pool(rows=0, remainder=0)
        self.idx = _pool(rows=0, remainder=0)
        self.idx.quantizable = False
        self._caches = [SimpleNamespace(caches=[self.comp, self.idx])]

    def make_cache(self):
        return self._caches


def _install_on_fake(monkeypatch):
    from gmlx._vendor.mlx_vlm.generate import ar

    class _FakePPB:
        def __init__(self, *a, **k):
            self.init_kv_bits = k.get("kv_bits")
            self.prompt_cache = k["model"].make_cache()

    monkeypatch.setattr(ar, "PromptProcessingBatch", _FakePPB)
    from gmlx.cache.apc_pooling import install_pooled_prompt_kv_quant

    install_pooled_prompt_kv_quant()
    return _FakePPB


def test_pooled_prompt_kv_quant_arms_b1(monkeypatch, capsys):
    ppb = _install_on_fake(monkeypatch)
    m = _V4ish()
    b = ppb(model=m, input_ids=[[1, 2, 3]], kv_bits=8, kv_group_size=32)
    assert b.init_kv_bits is None  # stripped before the stock init
    assert m.comp.is_quantized and m.comp._qgroup == 32
    assert not m.idx.is_quantized  # indexer pool opted out
    # canonical policy line, same wording as serve/run/chat
    out = capsys.readouterr().out
    assert "[kv] kv_bits=8 group=32" in out and "pooled at rest" in out


def test_pooled_prompt_kv_quant_kvarn_follows_the_shape_decline(
        monkeypatch, capsys, caplog):
    # The load verdict declines kvarn by model shape (MLA, head dim);
    # the pooled path must not pack under a kvarn label what it declined.
    import gmlx.cache.kvarn_cache as kc

    ppb = _install_on_fake(monkeypatch)
    monkeypatch.setattr(kc, "kvarn_unsupported",
                        lambda model: "MLA latent KV cache")
    m = _V4ish()
    with caplog.at_level("WARNING", logger="gmlx.cache.apc_pooling"):
        ppb(model=m, input_ids=[[1]], kv_bits=6, kv_group_size=32,
            kv_quant_scheme="kvarn")
    assert not m.comp.is_quantized
    assert "[kv]" not in capsys.readouterr().out
    assert "MLA latent KV cache" in caplog.text


def test_pooled_prompt_kv_quant_kvarn_packs_pools_at_the_group(
        monkeypatch, capsys):
    import gmlx.cache.kvarn_cache as kc

    ppb = _install_on_fake(monkeypatch)
    monkeypatch.setattr(kc, "kvarn_unsupported", lambda model: None)
    m = _V4ish()
    ppb(model=m, input_ids=[[1]], kv_bits=6, kv_group_size=32,
        kv_quant_scheme="kvarn")
    assert m.comp.is_quantized and m.comp._qgroup == 32
    assert not m.idx.is_quantized
    out = capsys.readouterr().out
    assert "[kv] kvarn6" in out and "pooled at rest" in out


def test_pooled_prompt_kv_quant_batch_and_mtp_stay_fp16(monkeypatch):
    ppb = _install_on_fake(monkeypatch)
    m = _V4ish()
    b = ppb(model=m, input_ids=[[1], [2]], kv_bits=8)
    assert b.init_kv_bits is None  # still stripped: batch init must not crash
    assert not m.comp.is_quantized
    m2 = _V4ish()
    ppb(model=m2, input_ids=[[1]], kv_bits=8, draft_kind="mtp")
    assert not m2.comp.is_quantized


def test_pooled_prompt_kv_quant_non_pooled_untouched(monkeypatch):
    ppb = _install_on_fake(monkeypatch)
    m = SimpleNamespace(make_cache=lambda: [SimpleNamespace(offset=0)])
    b = ppb(model=m, input_ids=[[1]], kv_bits=8)
    assert b.init_kv_bits == 8  # passes through to the stock path


def test_pooled_prompt_kv_quant_kill_switch(monkeypatch):
    monkeypatch.setenv("GMLX_POOLED_KV_QUANT", "0")
    ppb = _install_on_fake(monkeypatch)
    assert not getattr(ppb, "_kq_pooled_prompt_kv", False)
    m = _V4ish()
    b = ppb(model=m, input_ids=[[1]], kv_bits=8)
    assert b.init_kv_bits == 8 and not m.comp.is_quantized


def test_pooled_prompt_kv_quant_idempotent(monkeypatch):
    ppb = _install_on_fake(monkeypatch)
    wrapped = ppb.__init__
    from gmlx.cache.apc_pooling import install_pooled_prompt_kv_quant

    install_pooled_prompt_kv_quant()
    assert ppb.__init__ is wrapped


# install_pooled_prefill_batch_gate wraps BatchGenerator.__init__; the tests
# swap in a stand-in class so the wrap is exercised without a real engine.
DEFAULT_PREFILL_B = 8


def _install_gate_on_fake(monkeypatch):
    from gmlx._vendor.mlx_vlm.generate import ar

    class _FakeBG:
        def __init__(self, model, processor, **kw):
            self.model = model
            self.prefill_batch_size = kw.get(
                "prefill_batch_size", DEFAULT_PREFILL_B)

    monkeypatch.setattr(ar, "BatchGenerator", _FakeBG)
    from gmlx.cache.apc_pooling import install_pooled_prefill_batch_gate

    install_pooled_prefill_batch_gate()
    return _FakeBG


def test_prefill_gate_forces_b1_on_refusing_stack(monkeypatch):
    from gmlx.models.minimax_m3 import MSAKVCache

    bg = _install_gate_on_fake(monkeypatch)
    m = SimpleNamespace(make_cache=lambda: [MSAKVCache()])
    g = bg(m, None)
    assert g.prefill_batch_size == 1


def test_prefill_gate_allows_ds4_pooling_batch(monkeypatch):
    from gmlx.cache.apc_pooling import refuses_prompt_batch
    from gmlx.cache.kv_cache import CacheList, RotatingKVCache

    bg = _install_gate_on_fake(monkeypatch)
    # Default DS4PoolingCache refuses multi-row prompt batches (glm5_next,
    # deepseek_v4, hy_v4_flash); opt-in batch_prefill=True (deepseek_v41) allows.
    m_def = SimpleNamespace(
        make_cache=lambda: [
            CacheList(RotatingKVCache(64), DS4PoolingCache(4), DS4PoolingCache(4))
        ]
    )
    assert refuses_prompt_batch(m_def.make_cache()) is True
    assert bg(m_def, None).prefill_batch_size == 1

    m_opt = SimpleNamespace(
        make_cache=lambda: [
            CacheList(
                RotatingKVCache(64),
                DS4PoolingCache(4, batch_prefill=True),
                DS4PoolingCache(4, batch_prefill=True),
            )
        ]
    )
    assert refuses_prompt_batch(m_opt.make_cache()) is False
    assert bg(m_opt, None).prefill_batch_size == DEFAULT_PREFILL_B


def test_prefill_gate_leaves_non_pooled_alone(monkeypatch):
    from gmlx.cache.kv_cache import KVCache

    bg = _install_gate_on_fake(monkeypatch)
    m = SimpleNamespace(make_cache=lambda: [KVCache()])
    g = bg(m, None)
    assert g.prefill_batch_size == DEFAULT_PREFILL_B


def test_a_stack_that_fails_to_build_is_built_again_for_the_next_engine():
    """A make_cache that raises gates nothing for that batch engine, and the
    next engine builds the stack again, so a stack that refuses prompt
    batches still gets one row at a time."""
    from gmlx.cache.apc_pooling import _model_refuses_prompt_batch
    from gmlx.cache.kv_cache import KVCache
    from gmlx.models.minimax_m3 import MSAKVCache

    calls = []

    def make():
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("not ready")
        return [KVCache(), MSAKVCache()]

    model = SimpleNamespace(make_cache=make)
    assert _model_refuses_prompt_batch(model) is False
    assert _model_refuses_prompt_batch(model) is True
    assert _model_refuses_prompt_batch(model) is True
    assert len(calls) == 2


def _stacks():
    """Cache stacks as the model families build them, and entries that
    reach the constructor's last arm."""
    import types

    from gmlx._vendor.mlx_vlm.models.minimax_m3_vl.language import \
        MiniMaxM3KVCache
    from gmlx.cache.kv_cache import (ArraysCache, CacheList,
                                     ConcatenateKVCache, KVCache,
                                     QuantizedKVCache, RotatingKVCache,
                                     SimpleKVCache, StaticPrefixKVCache)
    from gmlx.cache.kv_policy import hold_fp16
    from gmlx.cache.refusals import refuse_batch
    from gmlx.models.granite_switch.model import SwitchRouterCache
    from gmlx.models.hy_v4.model import HyV4KVCache
    from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache
    from gmlx.models.minimax_m3 import MSAKVCache
    from gmlx.models.qwen4_exp.model import QSAKVCache

    def dense_qsa():
        c = QSAKVCache(4)
        c.dense_lift = True
        return c

    def instance_refusal():
        c = KVCache()
        c.to_batch = types.MethodType(refuse_batch, c)
        return [c]

    return {
        "plain": (False, lambda: [KVCache(), KVCache()]),
        "recurrent": (False, lambda: [ArraysCache(2), KVCache()]),
        "sliding": (False, lambda: [RotatingKVCache(64), KVCache()]),
        "router": (False, lambda: [KVCache(), SwitchRouterCache()]),
        # Falcon-H1: a list of members that all batch.
        "falcon": (False, lambda: [CacheList(ArraysCache(2), KVCache())]),
        "msa": (True, lambda: [KVCache(), MSAKVCache()]),
        "hy4": (True, lambda: [CacheList(HyV4KVCache(), KVCache()),
                               HyV4KVCache()]),
        # QSA batches its rows (BatchQSAKVCache) unless they join the
        # padded batch class, which takes no prompt batch.
        "qsa": (False, lambda: [ArraysCache(2), QSAKVCache(4)]),
        "qsa dense lift": (True, lambda: [ArraysCache(2), dense_qsa()]),
        "pools": (True, lambda: [CacheList(RotatingKVCache(64),
                                           DS4PoolingCache(4))]),
        "pools opt-in": (False, lambda: [CacheList(
            RotatingKVCache(64), DS4PoolingCache(4, batch_prefill=True))]),
        "fp16 hold": (True, lambda: [hold_fp16(KVCache()), KVCache()]),
        "keep": (True, lambda: [RotatingKVCache(64, keep=4)]),
        "hy4 flash": (True, lambda: [HyV4FlashKVCache()]),
        "hy4 flash indexer": (True, lambda: [CacheList(
            HyV4FlashKVCache(), DS4PoolingCache(4, lookback=False),
            ArraysCache(1))]),
        # Florence-2 builds tuples of members that batch.
        "tuple": (False, lambda: [(SimpleKVCache(), SimpleKVCache())]),
        "tuple msa": (True, lambda: [(KVCache(), MSAKVCache())]),
        # The copied minimax_m3_vl cache brings its own batch form.
        "copied minimax": (False, lambda: [KVCache(), MiniMaxM3KVCache()]),
        "instance refusal": (True, instance_refusal),
        # Default DS4PoolingCache refuses prompt batches; batch_prefill=True opts in.
        "bare pools": (True, lambda: [DS4PoolingCache(4), KVCache()]),
        "bare pools opt-in": (
            False, lambda: [DS4PoolingCache(4, batch_prefill=True), KVCache()]
        ),
        "concatenate": (True, lambda: [ConcatenateKVCache()]),
        "static prefix": (True, lambda: [StaticPrefixKVCache(64)]),
        "quantized": (True, lambda: [QuantizedKVCache()]),
        "none": (True, lambda: [None, KVCache()]),
    }


@pytest.mark.parametrize("name", sorted(_stacks()))
def test_refuses_prompt_batch_agrees_with_the_batch_constructor(name):
    """The predicate answers what mlx-vlm's batch constructor does with a
    two-row prompt batch of the stack: refuse exactly when it raises."""
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.cache.apc_pooling import refuses_prompt_batch

    want, make = _stacks()[name]
    assert refuses_prompt_batch(make()) is want
    try:
        ar._make_cache(SimpleNamespace(make_cache=make), [0, 0])
        raised = False
    except ValueError:
        raised = True
    assert raised is want


def test_prefill_gate_kill_switch(monkeypatch):
    from gmlx.models.minimax_m3 import MSAKVCache

    monkeypatch.setenv("GMLX_POOLED_PREFILL_B1", "0")
    bg = _install_gate_on_fake(monkeypatch)
    assert not getattr(bg.__init__, "_kq_pooled_prefill_b1", False)
    m = SimpleNamespace(make_cache=lambda: [MSAKVCache()])
    assert bg(m, None).prefill_batch_size == DEFAULT_PREFILL_B


def test_prefill_gate_idempotent(monkeypatch):
    bg = _install_gate_on_fake(monkeypatch)
    wrapped = bg.__init__
    from gmlx.cache.apc_pooling import install_pooled_prefill_batch_gate

    install_pooled_prefill_batch_gate()
    assert bg.__init__ is wrapped


def test_model_has_pools_memoizes(monkeypatch):
    from gmlx.cache.apc_pooling import model_has_pools

    m = _V4ish()
    calls = []
    orig = m.make_cache
    m.make_cache = lambda: (calls.append(1), orig())[1]
    assert model_has_pools(m) is True
    assert model_has_pools(m) is True
    assert len(calls) == 1  # walked once, memoized on the model


def test_is_batched_cache_sees_through_cachelist():
    from gmlx.cache.apc_pooling import _is_batched_cache
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    scalar = SimpleNamespace(caches=[_pool(rows=0, remainder=0)])
    batched = SimpleNamespace(caches=[DS4BatchPoolingCache(4, [0, 0])])
    assert not _is_batched_cache(scalar)
    assert _is_batched_cache(batched)


def test_batched_pool_carries_left_padding():
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache

    b = DS4BatchPoolingCache(4, [0, 0, 0])
    # The admission path lifts only caches missing this attribute.
    assert b.left_padding == [0, 0, 0]
    assert not hasattr(_pool(rows=0, remainder=0), "left_padding")


def test_admission_does_not_remerge_batched_cachelist(monkeypatch):
    from gmlx._vendor.mlx_vlm.generate import ar

    calls = []

    class _Sub:
        def __init__(self, batched):
            if batched:
                self.left_padding = [0]

        @classmethod
        def merge(cls, caches):
            calls.append("merge")
            return cls(batched=True)

        def extend(self, other):
            calls.append("extend")

    class _List:
        def __init__(self, batched):
            self.caches = [_Sub(batched)]

        @classmethod
        def merge(cls, caches):
            calls.append("list-merge")
            return cls(batched=True)

        def extend(self, other):
            calls.append("list-extend")

    monkeypatch.setattr(ar, "_extend_cache", lambda a, b: None, raising=False)
    from gmlx.cache.apc_pooling import install_batched_cachelist_admission

    install_batched_cachelist_admission()
    # Already-batched left side: extend only, no second merge.
    ar._extend_cache([_List(batched=True)], [_List(batched=True)])
    assert calls == ["list-extend"]
    # Scalar side still gets lifted.
    calls.clear()
    ar._extend_cache([_List(batched=False)], [_List(batched=True)])
    assert calls == ["list-merge", "list-extend"]


# Two requests that overlap in decode, through the engine with the serve
# admission. Each model's caches hold a CacheList with an ArraysCache in it.

_FALCON_H1 = {
    "model_type": "falcon_h1", "hidden_size": 32, "num_hidden_layers": 4,
    "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 8, "rms_norm_eps": 1e-5, "vocab_size": 64,
    "max_position_embeddings": 128, "rope_theta": 10000.0,
    "tie_word_embeddings": False, "mamba_d_ssm": 32, "mamba_n_heads": 4,
    "mamba_d_head": 8, "mamba_d_state": 8, "mamba_chunk_size": 4,
    "mamba_d_conv": 4}


def _falcon_h1():
    """Falcon-H1 as the server wraps a text model: every layer's cache is
    the Mamba state beside the attention keys."""
    from gmlx.load.loader import build_model
    from gmlx.models.vlm_text_only import Model as TextModel
    from gmlx.serve.bridge_vlm import _ensure_text_embedding_probe

    mx.random.seed(7)
    model, _ = build_model(dict(_FALCON_H1))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    wrapped = TextModel(model, {})
    _ensure_text_embedding_probe(wrapped, model)
    lm = wrapped.language_model
    return lm, lm.input_embeds


def _hy_v4_vision():
    """Hy4 with its vision model: layer 0's cache ends with the image
    position walk."""
    from test_hy_v4_vl import _container

    vl = _container()
    return vl.language_model, lambda ids: vl.get_input_embeddings(ids).inputs_embeds


def _serve(lm, embed, first, second=None):
    """Greedy (token, logprob) per request; ``second`` joins once the first
    has decoded two steps."""
    import importlib
    from types import SimpleNamespace

    from gmlx._vendor.mlx_vlm.utils import StoppingCriteria

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    proc = SimpleNamespace(tokenizer=SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    # Prompt batches of one row, as the serve engine sets them, so a request
    # joins while another decodes.
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            completion_batch_size=8, prefill_batch_size=1)

    def insert(prompt, n):
        kw = [{"inputs_embeds": embed(mx.array([prompt]))}]
        return list(gen.insert([prompt], [n], prompt_kwargs=kw))

    out = {}
    try:
        uids = insert(*first)
        steps = 0
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append((int(r.token), float(r.token_logprob)))
            steps += 1
            if second is not None and steps == 2:
                uids += insert(*second)
            assert steps < 100
    finally:
        gen.close()
    return [out.get(u, []) for u in uids]


@pytest.mark.parametrize("make", [_falcon_h1, _hy_v4_vision], ids=["falcon_h1", "hy_v4_vision"])
def test_requests_that_overlap_in_decode_decode_as_each_alone(monkeypatch, make):
    """The second request joins the batch by a merge of its single-row
    caches. An ArraysCache has left_padding as one row too, so a list
    that holds one read as batched, was never merged, and the join
    failed every request in flight."""
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx.cache.apc_pooling import install_batched_cachelist_admission

    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
    install_batched_cachelist_admission()
    lm, embed = make()
    first, second = ([5, 9, 3, 11, 7, 2, 12, 3, 8], 6), ([14, 27, 4, 25, 9], 4)
    got = _serve(lm, embed, first, second)
    want = _serve(lm, embed, first) + _serve(lm, embed, second)
    assert [len(r) for r in got] == [6, 4]
    for g, w in zip(got, want):
        assert [t for t, _ in g] == [t for t, _ in w]
        # Two rows and one take different GPU kernels, so the logprobs
        # differ by rounding.
        assert all(abs(a - b) < 5e-2 for (_, a), (_, b) in zip(g, w))
