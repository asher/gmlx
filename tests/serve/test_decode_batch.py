"""Decode concurrency control: env resolution + serve-path injection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

import gmlx.serve.decode_batch as db  # noqa: E402


def test_default(monkeypatch):
    monkeypatch.delenv("GMLX_DECODE_BATCH", raising=False)
    assert db.DEFAULT_DECODE_BATCH == 16
    assert db.decode_batch() == db.DEFAULT_DECODE_BATCH


def test_env_override(monkeypatch):
    monkeypatch.setenv("GMLX_DECODE_BATCH", "4")
    assert db.decode_batch() == 4


def test_zero_restores_upstream(monkeypatch):
    from gmlx._vendor.mlx_vlm.generate.ar import DEFAULT_COMPLETION_BATCH_SIZE

    monkeypatch.setenv("GMLX_DECODE_BATCH", "0")
    assert db.decode_batch() == int(DEFAULT_COMPLETION_BATCH_SIZE)


def test_garbage_falls_back(monkeypatch):
    monkeypatch.setenv("GMLX_DECODE_BATCH", "lots")
    assert db.decode_batch() == db.DEFAULT_DECODE_BATCH
    monkeypatch.setenv("GMLX_DECODE_BATCH", "-3")
    assert db.decode_batch() == db.DEFAULT_DECODE_BATCH


def test_stash_wrapper_injects(monkeypatch):
    from gmlx._vendor.mlx_vlm.generate import ar

    import gmlx.spec.engine as engine

    seen = {}

    class _BG:
        def __init__(self, model, processor, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(ar, "BatchGenerator", _BG)
    engine._install_apc_manager_stash()

    monkeypatch.setenv("GMLX_DECODE_BATCH", "5")
    ar.BatchGenerator(SimpleNamespace(), None)
    assert seen["completion_batch_size"] == 5

    seen.clear()
    ar.BatchGenerator(SimpleNamespace(), None, completion_batch_size=3)
    assert seen["completion_batch_size"] == 3


def test_stash_wrapper_clamps_served_prefill_group_at_every_width(monkeypatch):
    # Served engines omit completion_batch_size and prefill_batch_size; keep
    # prefill_batch_size at 1 across decode widths (8, 16, 32) so plain and
    # block-tier models do not switch to left-padded multi-row prefill while
    # direct BatchGenerator callers keep explicit prefill_batch_size.
    from gmlx._vendor.mlx_vlm.generate import ar

    import gmlx.spec.engine as engine

    class _BG:
        def __init__(self, model, processor, **kwargs):
            self.completion_batch_size = kwargs.get(
                "completion_batch_size", 32)
            self.prefill_batch_size = kwargs.get("prefill_batch_size", 8)

    monkeypatch.setattr(ar, "BatchGenerator", _BG)
    engine._install_apc_manager_stash()

    for width in ("8", "16", "32"):
        monkeypatch.setenv("GMLX_DECODE_BATCH", width)
        gen = ar.BatchGenerator(SimpleNamespace(), None)
        assert gen.completion_batch_size == int(width)
        assert gen.prefill_batch_size == 1

    # Explicit prefill_batch_size on a wide decode batch is preserved.
    monkeypatch.setenv("GMLX_DECODE_BATCH", "16")
    gen = ar.BatchGenerator(SimpleNamespace(), None, prefill_batch_size=4)
    assert gen.completion_batch_size == 16
    assert gen.prefill_batch_size == 4

    # Direct callers passing completion_batch_size keep upstream pbs when pbs < cbs.
    gen = ar.BatchGenerator(SimpleNamespace(), None,
                            completion_batch_size=32)
    assert gen.prefill_batch_size == 8


def test_stash_wrapper_prefills_one_row_for_rows_apart_drafter(monkeypatch):
    # A drafter that keeps rows apart (Qwen4ExpMTPDrafter, DFlash2Drafter)
    # refuses a left-padded multi-row prefill capture, so BatchGenerator must
    # prefill one request at a time even when completion_batch_size >
    # prefill_batch_size and APC is disabled.
    from gmlx._vendor.mlx_vlm.generate import ar

    import gmlx.spec.engine as engine

    class _BG:
        def __init__(self, model, processor, **kwargs):
            self.completion_batch_size = kwargs.get(
                "completion_batch_size", 16)
            self.prefill_batch_size = kwargs.get("prefill_batch_size", 8)
            self.draft_model = kwargs.get("draft_model")

    monkeypatch.setattr(ar, "BatchGenerator", _BG)
    engine._install_apc_manager_stash()

    apart = SimpleNamespace(keeps_rows_apart=True)
    gen_apart = ar.BatchGenerator(
        SimpleNamespace(), None, completion_batch_size=16, draft_model=apart)
    assert gen_apart.prefill_batch_size == 1

    shared = SimpleNamespace(keeps_rows_apart=False)
    gen_shared = ar.BatchGenerator(
        SimpleNamespace(), None, completion_batch_size=16, draft_model=shared)
    assert gen_shared.prefill_batch_size == 8
