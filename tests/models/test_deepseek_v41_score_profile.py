"""deepseek_v41 prefill score profile: arming conditions, base step, decay."""

from types import SimpleNamespace

import pytest

import gmlx.gen.prefill_decay as pd
import gmlx.models.deepseek_v4.model as dsv4
import gmlx.models.deepseek_v41.model as dsv41
from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setitem(dsv4._dsa_state, "indexer", True)
    monkeypatch.setitem(dsv4._SPARSE_KERNEL, "on", True)
    monkeypatch.delenv("GMLX_DS41_PREFILL_STEP", raising=False)


def _sparse_layer(ratio=1):
    # make_cache shape on a kv source layer: rotating window, latent pool,
    # indexer pool
    local = SimpleNamespace(offset=1000)
    return SimpleNamespace(
        caches=[local, DS4PoolingCache(ratio), DS4PoolingCache(ratio)])


def _resident(streamed: bool):
    """A model whose residency moe_streaming_active reports as `streamed`."""
    inner = SimpleNamespace(modules=lambda: [
        SimpleNamespace(_kq_cpu_only=streamed)])
    return SimpleNamespace(layers=[inner])


def test_registered_on_import():
    assert pd._SCORE_PROFILES["deepseek_v41"] is dsv41._prefill_score_profile


def test_armed_in_ram_profile(armed):
    prof = dsv41._prefill_score_profile(_resident(False), [_sparse_layer()])
    assert prof == pd.ScoreTransientProfile(
        heads=1, bytes_per_elem=4, depth_divisor=1, base_step=4096, rows=2048)


def test_live_rows_follow_the_query_block(armed, monkeypatch):
    monkeypatch.setattr(dsv4, "_PREFILL_BLOCK", 1024)
    prof = dsv41._prefill_score_profile(_resident(False), [_sparse_layer()])
    assert prof.rows == 4096
    # a disabled block loop scores the whole chunk at once: rows = the chunk
    monkeypatch.setattr(dsv4, "_PREFILL_BLOCK", 0)
    prof = dsv41._prefill_score_profile(_resident(False), [_sparse_layer()])
    assert prof.rows == 0


def test_streamed_chunk_holds_through_the_trained_context(armed, monkeypatch):
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "6")
    prof = dsv41._prefill_score_profile(_resident(True), [_sparse_layer()])
    for depth in (180_224, 384_000, 700_000):
        assert pd.decayed_step(prof.base_step, depth, 64, profile=prof) == 8192


def test_streamed_model_takes_the_wider_base(armed):
    prof = dsv41._prefill_score_profile(_resident(True), [_sparse_layer()])
    assert prof.base_step == 8192
    # only the base step moves; the transient shape is residency-independent
    assert (prof.heads, prof.bytes_per_elem, prof.depth_divisor, prof.rows) == (
        1, 4, 1, 2048)


def test_indexer_disarmed_returns_none(armed, monkeypatch):
    monkeypatch.setitem(dsv4._dsa_state, "indexer", False)
    assert dsv41._prefill_score_profile(
        _resident(True), [_sparse_layer()]) is None


def test_sparse_kernel_disarmed_returns_none(armed, monkeypatch):
    monkeypatch.setitem(dsv4._SPARSE_KERNEL, "on", False)
    assert dsv41._prefill_score_profile(
        _resident(True), [_sparse_layer()]) is None


def test_batched_caches_return_none(armed):
    batched = SimpleNamespace(
        caches=[SimpleNamespace(offset=0), DS4BatchPoolingCache(1, [0, 0])])
    assert dsv41._prefill_score_profile(_resident(True), [batched]) is None


def test_quantized_pool_keeps_profile(armed):
    pool = DS4PoolingCache(1)
    pool.quantize_storage(64, 8)
    layer = SimpleNamespace(caches=[SimpleNamespace(offset=0), pool])
    assert dsv41._prefill_score_profile(
        _resident(False), [layer]).base_step == 4096


def test_quantized_local_window_returns_none(armed):
    layer = SimpleNamespace(
        caches=[SimpleNamespace(offset=0, bits=8), DS4PoolingCache(1)])
    assert dsv41._prefill_score_profile(_resident(True), [layer]) is None


def test_no_pools_returns_none(armed):
    assert dsv41._prefill_score_profile(
        _resident(True), [SimpleNamespace(offset=1000)]) is None
    assert dsv41._prefill_score_profile(_resident(True), None) is None


def test_base_step_env_override(armed, monkeypatch):
    caches = [_sparse_layer()]
    monkeypatch.setenv("GMLX_DS41_PREFILL_STEP", "2048")
    assert dsv41._prefill_score_profile(
        _resident(True), caches).base_step == 2048
    monkeypatch.setenv("GMLX_DS41_PREFILL_STEP", "0")
    assert dsv41._prefill_score_profile(
        _resident(True), caches).base_step is None
    monkeypatch.setenv("GMLX_DS41_PREFILL_STEP", "banana")
    assert dsv41._prefill_score_profile(
        _resident(True), caches).base_step is None


def _batch(depth, streamed=True, pinned=None):
    """The batch serve builds: a streamed model adopts the streamed step
    unless PREFILL_STEP_SIZE pinned one."""
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41",
                               num_attention_heads=64),
        layers=_resident(streamed).layers)
    step = pinned or 2048
    if streamed and pinned is None:
        step = model._gmlx_adopted_prefill_step = 8192
    return SimpleNamespace(
        prefill_step_size=step,
        prompt_cache=[SimpleNamespace(offset=depth), _sparse_layer()],
        model=model,
    )


def test_streamed_base_reaches_the_batch(armed, monkeypatch):
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "6.0")
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    # dense modeling at 64 heads would floor this chunk; the armed profile
    # holds the streaming base at ladder depths
    assert pd.decayed_for_batch(_batch(8192)) == 8192
    assert pd.decayed_for_batch(_batch(67_000)) == 8192


def test_deep_prompt_keeps_the_streamed_base(armed, monkeypatch):
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "6.0")
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    # the indexer retires its query blocks in turn, so the live rows are
    # priced, not the chunk: 2048 x (depth + 8192) x 4 B fits 6 GB to ~724k
    assert pd.decayed_for_batch(_batch(200_000)) == 8192
    assert pd.decayed_for_batch(_batch(384_000)) == 8192
    assert pd.decayed_for_batch(_batch(700_000)) == 8192
    # past that the guard still halves rather than the box running out
    assert pd.decayed_for_batch(_batch(1_000_000)) < 8192


def test_explicit_step_stays_authoritative(armed, monkeypatch):
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "6.0")
    monkeypatch.setenv("PREFILL_STEP_SIZE", "2048")
    assert pd.decayed_for_batch(_batch(8192, pinned=2048)) == 2048


def test_arch_step_wins_over_the_adopted_streamed_step(armed, monkeypatch):
    monkeypatch.setenv("GMLX_PREFILL_SCORE_CAP_GB", "6.0")
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    monkeypatch.setenv("GMLX_DS41_PREFILL_STEP", "2048")
    assert pd.decayed_for_batch(_batch(8192)) == 2048


def test_cli_spec_rows_chunk_honors_prefill_step_and_arch_override(
        armed, monkeypatch):
    """CLI speculative prefill (_rows_chunk) honors --prefill-step-size,
    PREFILL_STEP_SIZE, and GMLX_DS41_PREFILL_STEP (including <= 2048) and
    caps to min(requested, profile.base_step)."""
    import mlx.core as mx

    from gmlx.gen.generation import _rows_chunk

    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    monkeypatch.delenv("GMLX_DS41_PREFILL_STEP", raising=False)

    def _v41_model(streamed: bool):
        m = dsv41.Model.__new__(dsv41.Model)
        dict.__init__(m)
        m["model"] = _resident(streamed)
        m["config"] = SimpleNamespace(
            model_type="deepseek_v41", num_attention_heads=64
        )
        return m

    cache = [_sparse_layer()]
    ids = mx.zeros((1, 4096), dtype=mx.int32)

    # Streamed default 8192 is narrowed by --prefill-step-size 1024
    assert _rows_chunk(_v41_model(True), cache, ids, 128, None) == {
        "prefill_chunk": 8192}
    assert _rows_chunk(
        _v41_model(True), cache, ids, 128, None, prefill_step_size=1024
    ) == {"prefill_chunk": 1024}
    # Resident 4096 is also capped by min(requested, base)
    assert _rows_chunk(
        _v41_model(False), cache, ids, 128, None, prefill_step_size=8192
    ) == {"prefill_chunk": 4096}
    # GMLX_DS41_PREFILL_STEP <= 2048 is no longer dropped to 2048
    monkeypatch.setenv("GMLX_DS41_PREFILL_STEP", "1024")
    assert _rows_chunk(_v41_model(True), cache, ids, 128, None) == {
        "prefill_chunk": 1024}
    monkeypatch.setenv("GMLX_DS41_PREFILL_STEP", "2048")
    assert _rows_chunk(_v41_model(True), cache, ids, 128, None) == {
        "prefill_chunk": 2048}
    monkeypatch.delenv("GMLX_DS41_PREFILL_STEP", raising=False)
    # PREFILL_STEP_SIZE env var caps streamed base too
    monkeypatch.setenv("PREFILL_STEP_SIZE", "512")
    assert _rows_chunk(_v41_model(True), cache, ids, 128, None) == {
        "prefill_chunk": 512}
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    # Non-V4.1 model honors prefill_step_size and PREFILL_STEP_SIZE up to
    # generation._PREFILL_CHUNK (4096) and stays default when unset.
    plain = SimpleNamespace(config=SimpleNamespace(model_type="llama"))
    assert _rows_chunk(plain, cache, ids, 128, None) == {}
    assert _rows_chunk(
        plain, cache, ids, 128, None, prefill_step_size=512
    ) == {"prefill_chunk": 512}
    assert _rows_chunk(
        plain, cache, ids, 128, None, prefill_step_size=3072
    ) == {"prefill_chunk": 3072}
    assert _rows_chunk(
        plain, cache, ids, 128, None, prefill_step_size=16384
    ) == {"prefill_chunk": 4096}
    monkeypatch.setenv("PREFILL_STEP_SIZE", "16384")
    assert _rows_chunk(plain, cache, ids, 128, None) == {"prefill_chunk": 4096}
    monkeypatch.delenv("PREFILL_STEP_SIZE", raising=False)
    # Multimodal prompt_rows stays capped at speculative._PREFILL_CHUNK (2048).
    assert _rows_chunk(
        plain, cache, ids, 128, object(), prefill_step_size=16384
    ) == {"prefill_chunk": 2048}
    # A row-cost model with no requested step starts from speculative's 2048.
    monkeypatch.setattr(pd, "row_bytes", lambda m: 1024 if m is plain else 0)
    monkeypatch.setattr(pd, "run_request_step", lambda m, c, n, mt, step, **kw: step)
    assert _rows_chunk(plain, cache, ids, 128, None) == {"prefill_chunk": 2048}
