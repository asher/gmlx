"""Milestone 0 prep tests for paged KV lifecycle, keepers, types, and plumbing.

Covers every serve cache release exit, paged-only disk chunk copies with the
writer thread paused, gemma-4 assistant _shared_kv cleanup and post-reject
re-read, L0 SpecPrefixCache span seam protocol, is_plain_kv_cache and audited
attribute setters, and explicit target-only kv_pool plumbing.
"""

from __future__ import annotations

import threading
import types
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn

from gmlx._vendor.mlx_vlm import apc as _apc
from gmlx._vendor.mlx_vlm import apc_adapters as _apc_adapters
from gmlx._vendor.mlx_vlm.generate import ar as _ar
from gmlx._vendor.mlx_vlm.server import generation as _server_gen
from gmlx._vendor.mlx_vlm.speculative import utils as _su
from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.config import (
    Gemma4AssistantConfig,
)
from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant import (
    Gemma4AssistantDraftModel,
)
from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig as Gemma4TextConfig
from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchKVCache,
    CacheList,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    is_plain_kv_cache,
    make_prompt_cache,
    release_prompt_cache,
)
from gmlx.cache.prefix_cache import SpecPrefixCache
from gmlx.cache.snapshot import (
    _first_rows,
    _snap_assemble,
    _truncate_kv_snapshot,
)


class _StrictPagedStub(KVCache):
    """Test double behaving like a future PagedKVCache: plain KV capability,
    explicit lease release, admission hints, L0 span capture/restore, and
    setters that raise TypeError on any direct foreign assignment."""

    is_plain_kv = True
    is_paged = True

    def __init__(self, keys: mx.array | None = None, values: mx.array | None = None):
        object.__setattr__(self, "_keys", keys)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_offset", 0 if keys is None else int(keys.shape[2]))
        object.__setattr__(self, "releases", 0)
        object.__setattr__(self, "hints", [])
        object.__setattr__(self, "restored_spans", [])

    @property
    def keys(self):
        k = object.__getattribute__(self, "_keys")
        off = object.__getattribute__(self, "_offset")
        return None if k is None else k[..., :off, :]

    @keys.setter
    def keys(self, value):
        raise TypeError("foreign keys assignment is forbidden on paged cache")

    @property
    def values(self):
        v = object.__getattribute__(self, "_values")
        off = object.__getattribute__(self, "_offset")
        return None if v is None else v[..., :off, :]

    @values.setter
    def values(self, value):
        raise TypeError("foreign values assignment is forbidden on paged cache")

    @property
    def offset(self):
        return object.__getattribute__(self, "_offset")

    @offset.setter
    def offset(self, value):
        raise TypeError("direct offset assignment is forbidden on paged cache")

    @property
    def state(self):
        return self.keys, self.values

    @state.setter
    def state(self, value):
        raise TypeError("direct state assignment is forbidden on paged cache")

    def trim(self, n):
        cur = object.__getattribute__(self, "_offset")
        drop = min(cur, int(n))
        object.__setattr__(self, "_offset", cur - drop)
        return drop

    def release(self) -> None:
        object.__setattr__(self, "releases", self.releases + 1)

    def set_admission_hint(self, prompt_tokens: int, max_tokens: int) -> None:
        self.hints.append((int(prompt_tokens), int(max_tokens)))

    def _row_view(self, idx):
        cache = KVCache()
        k = self.keys
        v = self.values
        if k is None:
            return cache
        cache.keys = k[idx : idx + 1]
        cache.values = v[idx : idx + 1]
        cache.offset = int(self.offset)
        return cache

    def capture_l0_span(self):
        return _FakeSpan(nbytes=1024, tag=id(self))

    def restore_l0_span(self, span) -> None:
        self.restored_spans.append(span)

    def restore_dense_kv(
        self, keys: mx.array, values: mx.array, offset: int
    ) -> None:
        object.__setattr__(self, "_keys", mx.contiguous(keys))
        object.__setattr__(self, "_values", mx.contiguous(values))
        object.__setattr__(self, "_offset", int(offset))


class _FakeSpan:
    def __init__(self, nbytes: int = 512, tag: int = 0):
        self.nbytes = nbytes
        self.tag = tag
        self.releases = 0

    def release(self) -> None:
        self.releases += 1


def _kv_tensors(length: int = 8, value: float = 1.0):
    k = mx.full((1, 2, length, 4), value, dtype=mx.float16)
    v = mx.full((1, 2, length, 4), value + 10.0, dtype=mx.float16)
    mx.eval(k, v)
    return k, v


class TestReleasePromptCacheExits:
    def test_idempotent_and_noop_on_dense(self):
        dense = [KVCache(), RotatingKVCache(max_size=8), ArraysCache(size=2)]
        release_prompt_cache(None)
        release_prompt_cache([])
        release_prompt_cache(dense)

        s1 = _StrictPagedStub()
        s2 = _StrictPagedStub()
        nested = [s1, CacheList(s2, KVCache()), (s1, None)]
        release_prompt_cache(nested)
        assert s1.releases == 1
        assert s2.releases == 1

        # exclude skips objects still live in the replacement (including inside
        # CacheList) while releasing genuinely displaced objects once.
        kept = _StrictPagedStub()
        displaced = _StrictPagedStub()
        release_prompt_cache(
            [CacheList(kept, displaced)], exclude=[CacheList(kept, KVCache())]
        )
        assert kept.releases == 0
        assert displaced.releases == 1
        release_prompt_cache(nested)
        assert s1.releases == 2
        assert s2.releases == 2

    def test_generation_batch_filter_not_keep_releases(self):
        stub = _StrictPagedStub()
        gb = _ar.GenerationBatch.empty(
            model=MagicMock(),
            sampler=lambda x: mx.argmax(x, axis=-1),
            stop_criteria=lambda t: False,
        )
        gb.uids = [1]
        gb.max_tokens = [4]
        gb._num_tokens = [0]
        gb.prompt_cache = [stub]
        gb.filter([])
        assert stub.releases == 1
        assert gb.prompt_cache == []

    def test_extend_cache_releases_replaced_and_consumed(self):
        from gmlx.cache import apc_pooling

        k1, v1 = _kv_tensors(4, 1.0)
        k2, v2 = _kv_tensors(4, 2.0)
        s1 = _StrictPagedStub(k1, v1)
        s2 = _StrictPagedStub(k2, v2)
        out = _ar._extend_cache([s1], [s2])
        assert len(out) == 1
        assert isinstance(out[0], BatchKVCache)
        assert s1.releases == 1
        assert s2.releases == 1

        # Also verify after apc_pooling installs its replacement _extend_cache.
        apc_pooling.install_batched_cachelist_admission()
        s3 = _StrictPagedStub(k1, v1)
        s4 = _StrictPagedStub(k2, v2)
        out2 = _ar._extend_cache([s3], [s4])
        assert len(out2) == 1
        assert isinstance(out2[0], BatchKVCache)
        assert s3.releases == 1
        assert s4.releases == 1

    def test_join_injected_caches_releases_host_and_injected(self):
        from gmlx.spec.speculative import _join_injected_caches

        k1, v1 = _kv_tensors(4, 1.0)
        k2, v2 = _kv_tensors(4, 2.0)
        host = _StrictPagedStub(k1, v1)
        inj = _StrictPagedStub(k2, v2)
        prompt_cache = [host]
        _join_injected_caches(prompt_cache, [inj])
        assert isinstance(prompt_cache[0], BatchKVCache)
        assert host.releases == 1
        assert inj.releases == 1

    def test_ppb_set_prompt_cache_releases_old_and_stamps_hint(self):
        old = _StrictPagedStub()
        new = _StrictPagedStub()
        ppb = _ar.PromptProcessingBatch.__new__(_ar.PromptProcessingBatch)
        ppb.prompt_cache = [old]
        ppb._prompt_tokens_per_row = [128]
        ppb.max_tokens = [64]
        ppb.set_prompt_cache([new])
        assert old.releases == 1
        assert new.releases == 0
        assert ppb.prompt_cache == [new]
        assert new.hints == [(128, 64)]

    def test_batch_generator_remove_empty_and_close_release(self):
        bg = _ar.BatchGenerator.__new__(_ar.BatchGenerator)
        bg._stream = mx.default_stream(mx.default_device())
        bg._unprocessed_sequences = []
        bg._wire_stack = None
        bg.model = MagicMock()
        bg.sampler = lambda x: mx.argmax(x, axis=-1)
        bg.tokenizer = types.SimpleNamespace(stopping_criteria=lambda t: False)
        bg.compute_logprobs = False
        bg.top_logprobs_k = 0
        bg.greedy_sampling = True
        bg._row_settings = {}
        bg._default_row = None
        bg.logprobs_cap = 0

        pb_stub = _StrictPagedStub()
        pb = types.SimpleNamespace(
            uids=[7],
            prompt_cache=[pb_stub],
            _apc_harvest_enabled=True,
            _release_apc_meta_blocks=lambda: None,
        )
        bg._prompt_batch = pb
        bg._generation_batch = types.SimpleNamespace(uids=[], prompt_cache=[])
        assert bg._kq_remove(7) is True
        assert pb_stub.releases == 1
        assert bg._prompt_batch is None

        gb_stub = _StrictPagedStub()
        bg._generation_batch = types.SimpleNamespace(uids=[8], prompt_cache=[gb_stub])
        bg._kq_empty_generation_batch()
        assert gb_stub.releases == 1

        pb_stub2 = _StrictPagedStub()
        gb_stub2 = _StrictPagedStub()
        bg._prompt_batch = types.SimpleNamespace(prompt_cache=[pb_stub2])
        bg._generation_batch = types.SimpleNamespace(prompt_cache=[gb_stub2])
        bg.close()
        assert pb_stub2.releases == 1
        assert gb_stub2.releases == 1

    def test_tick_guard_drops_and_drop_engine_drain(self):
        from gmlx.serve import tick_guard

        pb_stub = _StrictPagedStub()
        gb_stub = _StrictPagedStub()
        pend_stub = _StrictPagedStub()
        inj_stub = _StrictPagedStub()
        drained = []
        model = types.SimpleNamespace(
            _generator_injections=[{"prompt_cache": [inj_stub]}]
        )
        gb = types.SimpleNamespace(
            model=model,
            uids=[1],
            _all_uids=[1],
            _finished=[False],
            _rounds_iter=None,
            prompt_cache=[gb_stub],
            _pending_injections=[
                types.SimpleNamespace(_all_uids=[2], prompt_cache=[pend_stub])
            ],
            _refresh_uids=lambda: None,
        )
        pb = types.SimpleNamespace(
            uids=[3],
            prompt_cache=[pb_stub],
            _apc_harvest_enabled=True,
            _apc_meta=[],
            _release_apc_meta_blocks=lambda: None,
        )
        emptied = []

        def _empty():
            emptied.append(True)
            gen._generation_batch = types.SimpleNamespace(uids=[], prompt_cache=[])

        gen = types.SimpleNamespace(
            model=model,
            _prompt_batch=pb,
            _generation_batch=gb,
            _kq_empty_generation_batch=_empty,
            apc_manager=None,
            kv_pool=types.SimpleNamespace(drain=lambda: drained.append(True)),
            _unprocessed_sequences=[],
        )
        st = tick_guard._TickState()
        tick_guard._drop_engine(gen, st, RuntimeError("cb failure"))
        assert gb_stub.releases == 1
        assert pend_stub.releases == 1
        assert inj_stub.releases == 1
        assert pb_stub.releases == 1
        assert emptied == [True]
        assert drained == [True]

    def test_server_generation_batch_failure_closes_batch_gen(self):
        rg = _server_gen.ResponseGenerator.__new__(_server_gen.ResponseGenerator)
        rg._stop = False
        rg._ready = threading.Event()
        rg._initialize_model = lambda: None
        rg.draft_model = None
        rg.model = types.SimpleNamespace(
            language_model=types.SimpleNamespace()
        )
        closed = []
        stub = _StrictPagedStub()

        class _FakeBG:
            def __init__(self):
                self._prompt_batch = types.SimpleNamespace(prompt_cache=[stub])
                self._generation_batch = types.SimpleNamespace(prompt_cache=[])

            def close(self):
                closed.append(True)
                release_prompt_cache(self._prompt_batch.prompt_cache)

        fake_bg = _FakeBG()
        q = _server_gen.Queue()
        req = types.SimpleNamespace(
            rqueue=q,
            raw_inputs={"input_ids": mx.array([[1, 2]])},
            prompt_tokens=2,
            images=None,
            videos=None,
            audio=None,
            thinking_budget_criteria=None,
            args=types.SimpleNamespace(
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=None,
                logprobs=False,
                top_logprobs=None,
                enable_thinking=None,
                thinking_budget=None,
            ),
            apc_semantic_hash=0,
        )
        calls = [0]

        def _collect_one(active=False, **_kw):
            calls[0] += 1
            if calls[0] == 1:
                return [req], False
            rg._stop = True
            return [], True

        rg._collect_pending_requests = _collect_one
        rg._drain_cancellations = lambda: set()
        rg._remove_cancelled = lambda bg, active, cancelled, unremoved: bg
        rg._step = lambda bg, active: (_ for _ in ()).throw(RuntimeError("boom"))
        rg._new_batch_gen = lambda args, stream: fake_bg
        rg._log_prefill_started = lambda request, backend="ar": {}
        rg._row_settings = lambda args: None
        rg._gpu_embed = lambda raw, images, **kw: (
            mx.array([[1, 2]]),
            {"inputs_embeds": mx.zeros((1, 2, 4))},
        )
        rg._make_logits_processors = lambda args, ids: None
        rg.tokenizer = MagicMock()
        rg.processor = MagicMock()
        fake_bg.insert = lambda *a, **k: [1]
        fake_bg.uid_count = 2
        fake_bg.unprocessed_prompts = []

        # Run in a worker thread so _run()'s clear_mlx_streams() does not
        # tear down the test thread's default MLX stream.
        err: list[BaseException] = []

        def _worker():
            try:
                rg._run()
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=10.0)
        assert not t.is_alive()
        assert err == []
        assert closed == [True]
        assert stub.releases == 1

    def test_spec_deferred_retire_and_held_store_release(self):
        from gmlx.spec import speculative as _spec

        stub = _StrictPagedStub()
        _spec._set_deferred_retire([stub], True)
        assert getattr(stub, "_kq_deferred_retire", False) is True

        closed_rounds = []
        rounds = types.SimpleNamespace(close=lambda: closed_rounds.append(True))
        _spec._close_and_retire(
            rounds, MagicMock(), [stub], [1], None, None, None
        )
        assert closed_rounds == [True]
        assert getattr(stub, "_kq_deferred_retire", False) is False
        assert stub.releases == 1

        # Held store release on governor drop and on run_held_stores.
        stub_drop = _StrictPagedStub()
        stub_run = _StrictPagedStub()
        ran = []
        with _spec._held_lock:
            saved = list(_spec._held_stores)
            _spec._held_stores.clear()
            _spec._held_stores.append(
                _spec._HeldStore(
                    lambda: ran.append("drop"), [1], 100, prompt_cache=[stub_drop]
                )
            )
        try:
            _spec._drop_held_stores(1.0)
            assert stub_drop.releases == 1
            assert ran == []

            with _spec._held_lock:
                _spec._held_stores.append(
                    _spec._HeldStore(
                        lambda: ran.append("run"), [1], 100, prompt_cache=[stub_run]
                    )
                )
            _spec.run_held_stores("test")
            assert ran == ["run"]
            assert stub_run.releases == 1
        finally:
            with _spec._held_lock:
                _spec._held_stores[:] = saved

    def test_close_and_retire_held_preserves_deferred_flag_until_run(
        self, monkeypatch
    ):
        from gmlx.spec import speculative as _spec
        from gmlx.spec.admission import install_continuous_batch_admission

        install_continuous_batch_admission()
        SpecBatch = _ar.SpeculativeGenerationBatch

        stub = _StrictPagedStub()
        rounds = types.SimpleNamespace(close=lambda: None)
        held_ran = []

        def _fake_hold(model, prompt_cache, generated, retire, drafter, sctx):
            with _spec._held_lock:
                _spec._held_stores.append(
                    _spec._HeldStore(
                        lambda: held_ran.append(True),
                        [1],
                        64,
                        prompt_cache=prompt_cache,
                    )
                )
            return True

        monkeypatch.setattr(_spec, "_STORE_WHEN_IDLE", True)
        monkeypatch.setattr(_spec, "_RETIRE_AFTER_FINAL", True)
        monkeypatch.setattr(_spec, "_hold_store", _fake_hold)

        with _spec._held_lock:
            saved = list(_spec._held_stores)
            _spec._held_stores.clear()
        try:
            _spec._close_and_retire(
                rounds, MagicMock(), [stub], [1], {"mode": "ckpt"}, None, None
            )
            assert getattr(stub, "_kq_deferred_retire", False) is True
            assert stub.releases == 0

            # _release_heavy_state must NOT prematurely release while held.
            b = SpecBatch.__new__(SpecBatch)
            b._rounds_iter = None
            b.prompt_cache = [stub]
            b.draft_kind = "other"
            b.draft_model = None
            b.model = None
            assert b._kq_release_heavy_state() is True
            assert stub.releases == 0

            # Running held stores clears the flag and releases once.
            _spec.run_held_stores("test-held")
            assert held_ran == [True]
            assert getattr(stub, "_kq_deferred_retire", False) is False
            assert stub.releases == 1
        finally:
            with _spec._held_lock:
                _spec._held_stores[:] = saved

    def test_preempt_scalar_tail_finish_releases_before_promotion(self):
        from gmlx.spec.admission import install_continuous_batch_admission

        install_continuous_batch_admission()
        SpecBatch = _ar.SpeculativeGenerationBatch

        k, v = _kv_tensors(4, 1.0)
        stub = _StrictPagedStub(k, v)
        next_stub = _StrictPagedStub(k, v)
        model = types.SimpleNamespace()

        def _capturing_rounds():
            try:
                yield ([5], None)
            finally:
                cap = getattr(model, "_kq_preempt_capture", None)
                if cap is not None:
                    cap.append(99)  # EOS token finishes row 0

        it = _capturing_rounds()
        next(it)

        b = SpecBatch.__new__(SpecBatch)
        b._sent_first = True
        b._finished = [False]
        b._all_uids = [1]
        b.uids = [1]
        b._num_tokens = [1]
        b.max_tokens = [10]
        b._kq_last_tokens = {1: 5}
        b.prompt_cache = [stub]
        b.token_dtype = mx.int32
        b._rounds_iter = it
        b.model = model
        b.draft_model = None
        b.draft_kind = "other"
        b.stop_criteria = lambda t: t == 99
        b._row_settings = None
        b._default_row = None
        b.logprobs_cap = None

        other = SpecBatch.__new__(SpecBatch)
        other._sent_first = False
        other._finished = [False]
        other._all_uids = [2]
        other.uids = [2]
        other._num_tokens = [0]
        other.max_tokens = [10]
        other.prompt_cache = [next_stub]
        other.first_tokens = mx.array([6], dtype=mx.int32)
        other._first_lps = None
        other._first_top_idx = None
        other._first_top_lp = None
        other._rounds_iter = None
        other.model = model
        other.draft_model = None
        other.draft_kind = "other"
        other.stop_criteria = lambda t: False
        other._row_settings = None
        other._default_row = None
        other.logprobs_cap = None
        b._pending_injections = [other]

        b.next()
        # Finished scalar row's cache must be released before promotion.
        assert stub.releases == 1
        assert next_stub.releases == 0
        assert b.uids == [2]

    def test_spec_batch_release_heavy_state_respects_deferred_retire(self):
        from gmlx.spec.admission import install_continuous_batch_admission

        install_continuous_batch_admission()
        SpecBatch = _ar.SpeculativeGenerationBatch

        stub_deferred = _StrictPagedStub()
        stub_deferred._kq_deferred_retire = True
        b1 = SpecBatch.__new__(SpecBatch)
        b1._rounds_iter = None
        b1.prompt_cache = [stub_deferred]
        b1.draft_kind = "other"
        b1.draft_model = None
        b1.model = None
        assert b1._kq_release_heavy_state() is True
        assert stub_deferred.releases == 0

        stub_normal = _StrictPagedStub()
        b2 = SpecBatch.__new__(SpecBatch)
        b2._rounds_iter = None
        b2.prompt_cache = [stub_normal]
        b2.draft_kind = "other"
        b2.draft_model = None
        b2.model = None
        assert b2._kq_release_heavy_state() is True
        assert stub_normal.releases == 1

    def test_preempt_scalar_releases_lifted_cache_and_shared_kv(self):
        from gmlx.spec.admission import install_continuous_batch_admission

        install_continuous_batch_admission()
        SpecBatch = _ar.SpeculativeGenerationBatch

        k, v = _kv_tensors(4, 1.0)
        stub = _StrictPagedStub(k, v)
        released_shared = []

        b = SpecBatch.__new__(SpecBatch)
        b._sent_first = True
        b._finished = [False]
        b._all_uids = [1]
        b.uids = [1]
        b._num_tokens = [1]
        b.max_tokens = [10]
        b._kq_last_tokens = {1: 5}
        b.prompt_cache = [stub]
        b.token_dtype = mx.int32
        b._rounds_iter = None
        b.model = types.SimpleNamespace()
        b.draft_model = types.SimpleNamespace(
            release_shared_kv=lambda: released_shared.append(True)
        )
        b.stop_criteria = lambda t: False
        b._row_settings = None
        b._default_row = None
        b.logprobs_cap = None

        # Drive _preempt_scalar via _next_with_injection's inner helper by
        # accessing the closure or triggering pending injection on a stubbed
        # _orig_next. Easiest: call _compact_prestart_rows via filter() and
        # directly trigger preemption via pending injection.
        b._pending_injections = [
            types.SimpleNamespace(
                _all_uids=[2],
                first_tokens=mx.array([6], dtype=mx.int32),
                _first_entries=lambda: [None],
                max_tokens=[10],
                prompt_cache=[KVCache()],
                hidden=None,
                shared_kv_states=None,
                prompt_tokens=None,
                _logprob_fields=lambda uid, entry: (None, None),
            )
        ]
        # Intercept _start_rounds so we only test preemption + lift + release.
        orig_start = b._start_rounds
        b._start_rounds = lambda: setattr(
            b, "_rounds_iter", iter([([7, 8], None)])
        )
        b._rounds_iter = (x for x in ())
        try:
            b.next()
        finally:
            b._start_rounds = orig_start
        assert stub.releases == 1
        assert released_shared == [True]
        assert isinstance(b.prompt_cache[0], BatchKVCache)

    def test_warm_swap_helpers_release_displaced_cache(self, monkeypatch):
        from gmlx.cache import snapshot as _snap
        from gmlx.spec import ckpt as _ckpt

        old_stub = _StrictPagedStub()
        new_stub = _StrictPagedStub()
        swapped = []

        class _FakePPB:
            def __init__(self):
                self.model = types.SimpleNamespace(config=None)
                self.uids = [1]
                self._right_pad_per_row = None
                self._inputs_embeds = mx.zeros((1, 8, 4), dtype=mx.float16)
                self._input_ids = mx.arange(1, 9, dtype=mx.int32)[None]
                self._prompt_kwargs = {}
                self._prompt_length_aware_keys = []
                self._processed_prompt_columns = 0
                self._apc_manager = types.SimpleNamespace(block_size=4)
                self._apc_mode = "exact"
                self._apc_meta = [
                    {
                        "full_input_ids": list(range(1, 9)),
                        "prefix_len": 0,
                        "extra_hash": 0,
                        "checkpoint_len": 0,
                    }
                ]
                self._apc_harvest_enabled = True
                self.prompt_cache = [old_stub]
                self._prompt_tokens_per_row = [8]
                self.max_tokens = [16]
                self._suffix_lens = [8]
                self._token_context = []

            def set_prompt_cache(self, new_caches):
                swapped.append(True)
                release_prompt_cache(self.prompt_cache)
                self.prompt_cache = new_caches

        monkeypatch.setattr(_ckpt, "_ckpt_active", lambda m, mode, bs: True)
        monkeypatch.setattr(_ckpt, "_ckpt_live_ok", lambda b, bs: True)
        monkeypatch.setattr(_ckpt, "_ckpt_layout_live", lambda b, bs: ("kv",))
        monkeypatch.setattr(_ckpt, "_snap_fields", lambda b, mgr: {})
        monkeypatch.setattr(_ckpt, "_ckpt_arm_schedule", lambda *a, **k: None)
        monkeypatch.setattr(_snap, "ckpt_note_armed", lambda mgr: None)
        monkeypatch.setattr(
            _snap, "ckpt_lookup", lambda *a, **k: ([new_stub], 4)
        )
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_safe_prefix_lookup_min",
            lambda self, ids: 0,
            raising=False,
        )
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_suffix_is_text_only",
            lambda self, ids, cp: True,
            raising=False,
        )

        batch = _FakePPB()
        _ckpt._plain_ckpt_init(batch)
        assert swapped == [True]
        assert old_stub.releases == 1
        assert batch.prompt_cache == [new_stub]

        # Also exercise _l1_lookup_and_arm_store on an accepted L1 hit
        # (old cache released, _kq_apc_restored set) and on a rejected warm
        # (warm released, _kq_apc_restored not set).
        old_l1 = _StrictPagedStub()
        warm_hit = _StrictPagedStub()
        warm_reject = _StrictPagedStub()
        l1_swaps = []

        class _FakeL1Batch:
            def __init__(self, cache_list):
                self.model = types.SimpleNamespace(config=None)
                self._mtp_full_input_ids = mx.arange(1, 9, dtype=mx.int32)[None]
                self._prompt_kwargs = {}
                self._apc_meta = [{"extra_hash": 0}]
                self.prompt_cache = list(cache_list)

            def set_prompt_cache(self, new_caches):
                l1_swaps.append(True)
                release_prompt_cache(self.prompt_cache)
                self.prompt_cache = new_caches

        monkeypatch.setattr(_ckpt, "_ckpt_active", lambda m, mode, bs: False)
        monkeypatch.setattr(
            _ckpt, "_live_kv_quant_config", lambda m: None
        )
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_exact_checkpoint_len",
            lambda self, ids: 0,
            raising=False,
        )
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_exact_checkpoint_lengths",
            lambda self, ids: [],
            raising=False,
        )
        monkeypatch.setattr(
            _snap, "anchor_exact_lookup", lambda *a, **k: (None, 0)
        )
        monkeypatch.setattr(
            _snap, "drafter_sidecar_lookup", lambda *a, **k: None
        )

        # Accepted hit on a single-stream (non-batch-shaped) batch:
        # dequantize_exact_row returns a new list containing warm_hit, which
        # must NOT be prematurely released.
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_pick_for",
            lambda self, seq: {
                "warm_cache": [warm_hit],
                "prefix_len": 4,
                "matched_blocks": [],
                "extra_hash": 0,
            },
            raising=False,
        )
        mgr = types.SimpleNamespace(block_size=4)
        with monkeypatch.context() as mp:
            mp.setattr(_apc, "_prompt_cache_is_batch_shaped", lambda c: False)
            b_hit = _FakeL1Batch([old_l1])
            got_len = _ckpt._l1_lookup_and_arm_store(b_hit, mgr, "exact", 0)
        assert got_len == 4
        assert l1_swaps == [True]
        assert old_l1.releases == 1
        assert warm_hit.releases == 0
        assert b_hit.prompt_cache == [warm_hit]
        assert getattr(b_hit, "_kq_apc_restored", None) == (4, "exact")

        # Accepted hit on a batch-shaped batch: make_warm_batch_exact_cache_multi
        # replaces warm_batch_hit with a BatchKVCache and releases the consumed
        # warm stub exactly once (not twice via dequantize_exact_row).
        old_l1_batch = _StrictPagedStub()
        warm_batch_hit = _StrictPagedStub()
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_pick_for",
            lambda self, seq: {
                "warm_cache": [warm_batch_hit],
                "prefix_len": 4,
                "matched_blocks": [],
                "extra_hash": 0,
            },
            raising=False,
        )
        b_batch_hit = _FakeL1Batch([old_l1_batch])
        with monkeypatch.context() as mp:
            mp.setattr(_apc, "_prompt_cache_is_batch_shaped", lambda c: True)
            got_batch_len = _ckpt._l1_lookup_and_arm_store(
                b_batch_hit, mgr, "exact", 0
            )
        assert got_batch_len == 4
        assert old_l1_batch.releases == 1
        assert warm_batch_hit.releases == 1
        assert isinstance(b_batch_hit.prompt_cache[0], BatchKVCache)
        assert getattr(b_batch_hit, "_kq_apc_restored", None) == (4, "exact")

        # Rejected warm: prefix_len == len(ids_list) == 8 (not strictly shorter).
        old_l1_2 = _StrictPagedStub()
        monkeypatch.setattr(
            _ckpt._L1View,
            "_apc_pick_for",
            lambda self, seq: {
                "warm_cache": [warm_reject],
                "prefix_len": 8,
                "matched_blocks": [],
                "extra_hash": 0,
            },
            raising=False,
        )
        b_rej = _FakeL1Batch([old_l1_2])
        got_rej = _ckpt._l1_lookup_and_arm_store(b_rej, mgr, "exact", 0)
        assert got_rej == 0
        assert warm_reject.releases == 1
        assert old_l1_2.releases == 0
        assert b_rej.prompt_cache == [old_l1_2]
        assert not hasattr(b_rej, "_kq_apc_restored")

    def test_owned_server_rounds_abort_releases_and_preempt_skips_release(
        self, monkeypatch
    ):
        from gmlx.spec import speculative as _spec

        stub_abort = _StrictPagedStub()
        stub_preempt = _StrictPagedStub()

        def _fake_decode(*a, **k):
            yield 10
            yield 11

        monkeypatch.setattr(_spec, "_owned_decode_rounds", _fake_decode)
        monkeypatch.setattr(_spec, "_buffer_mtp_target_cache", lambda *a, **k: None)

        model = types.SimpleNamespace()
        drafter = types.SimpleNamespace(accept_lens=[], draft_lens=[])

        # Abort mid-stream: releases prompt_cache.
        g1 = _spec.owned_server_rounds(
            model,
            drafter,
            [stub_abort],
            mx.zeros((1, 1, 4), dtype=mx.float16),
            first_bonus=mx.array([1]),
            max_tokens=10,
            sampler=None,
            shared_kv_states=None,
            prompt_tokens=mx.array([[1, 2]]),
            greedy_sampling=True,
        )
        assert next(g1)[0] == [10]
        g1.close()
        assert stub_abort.releases == 1

        # Preempt close: must NOT release prompt_cache (admission lifts it).
        model._kq_preempt_capture = []
        g2 = _spec.owned_server_rounds(
            model,
            drafter,
            [stub_preempt],
            mx.zeros((1, 1, 4), dtype=mx.float16),
            first_bonus=mx.array([1]),
            max_tokens=10,
            sampler=None,
            shared_kv_states=None,
            prompt_tokens=mx.array([[1, 2]]),
            greedy_sampling=True,
        )
        assert next(g2)[0] == [10]
        g2.close()
        assert stub_preempt.releases == 0

    def test_failed_spec_round_releases_queued_injections_before_clear(self):
        """When SpeculativeGenerationBatch._advance catches a failed decode
        round, it releases every queued injection's prompt_cache before
        clearing model._generator_injections, and dropping the batch releases
        the live row once."""
        live = _StrictPagedStub()
        q1 = _StrictPagedStub()
        q2 = _StrictPagedStub()

        def _failing_rounds():
            raise RuntimeError("simulated out-of-memory")
            yield  # pragma: no cover

        model = types.SimpleNamespace(
            _generator_injections=[
                {"uids": [2], "prompt_cache": [q1]},
                {"uids": [3], "prompt_cache": [q2]},
            ]
        )
        sb = object.__new__(_ar.SpeculativeGenerationBatch)
        sb.model = model
        sb._rounds_iter = _failing_rounds()
        sb._all_uids = [1, 2, 3]
        sb._finished = [False, False, False]
        sb.uids = [1]
        sb.prompt_cache = [live]
        sb._pending_injections = []

        try:
            sb._advance()
            raise AssertionError("expected RuntimeError")
        except RuntimeError as exc:
            assert "out-of-memory" in str(exc)

        assert model._generator_injections == []
        assert q1.releases == 1
        assert q2.releases == 1
        assert live.releases == 0

        _ar.BatchGenerator._release_generation_batch(sb)
        assert live.releases == 1
        assert q1.releases == 1
        assert q2.releases == 1


class TestDiskWriterPagedGuard:
    def test_paged_copies_chunks_while_writer_paused_dense_zero_copy(self, tmp_path):
        disk = _apc.DiskBlockStore(tmp_path, max_bytes=64 << 20)
        disk._shard_max_blocks = 2
        gate = threading.Event()
        entered = threading.Event()
        orig_write = disk._write_layer_major_snapshot
        enqueued_dense: list[_apc._DiskLayerMajorSnapshot] = []
        enqueued_paged: list[_apc._DiskLayerMajorSnapshot] = []

        def _gated_write(path, snapshot):
            entered.set()
            gate.wait(timeout=10.0)
            return orig_write(path, snapshot)

        disk._write_layer_major_snapshot = _gated_write

        # 1. Dense path (paged=False): zero extra copies; snapshot references
        # the exact input mx.array objects.
        k_dense = mx.arange(32, dtype=mx.float16).reshape(1, 1, 8, 4)
        v_dense = k_dense + 100.0
        mx.eval(k_dense, v_dense)
        dense_blocks = [
            _apc._DiskLayerMajorBlock(
                block_hash=1001,
                parent_hash=0,
                extra_hash=0,
                token_ids=(1, 2, 3, 4),
                source_block_idx=0,
            ),
            _apc._DiskLayerMajorBlock(
                block_hash=1002,
                parent_hash=1001,
                extra_hash=0,
                token_ids=(5, 6, 7, 8),
                source_block_idx=1,
            ),
        ]
        orig_enqueue = disk._enqueue_shard

        def _spy_dense(shard_id, hashes, payload, **kw):
            enqueued_dense.append(payload)
            return orig_enqueue(shard_id, hashes, payload, **kw)

        disk._enqueue_shard = _spy_dense
        gate.set()
        disk.save_layer_major_blocks(
            dense_blocks, [k_dense], [v_dense], block_size=4
        )
        disk.flush()
        assert len(enqueued_dense) == 1
        assert enqueued_dense[0].layer_keys[0] is k_dense
        assert enqueued_dense[0].layer_values[0] is v_dense

        # 2. Paged path (paged=True): pause writer thread, enqueue shard, then
        # mutate source buffer in place before unpausing writer.
        gate.clear()
        entered.clear()
        k_src = mx.arange(32, dtype=mx.float16).reshape(1, 1, 8, 4)
        v_src = k_src + 200.0
        mx.eval(k_src, v_src)
        expected_k = k_src.tolist()
        expected_v = v_src.tolist()

        paged_blocks = [
            _apc._DiskLayerMajorBlock(
                block_hash=2001,
                parent_hash=0,
                extra_hash=0,
                token_ids=(11, 12, 13, 14),
                source_block_idx=0,
            ),
            _apc._DiskLayerMajorBlock(
                block_hash=2002,
                parent_hash=2001,
                extra_hash=0,
                token_ids=(15, 16, 17, 18),
                source_block_idx=1,
            ),
        ]

        def _spy_paged(shard_id, hashes, payload, **kw):
            enqueued_paged.append(payload)
            return orig_enqueue(shard_id, hashes, payload, **kw)

        disk._enqueue_shard = _spy_paged
        try:
            disk.save_layer_major_blocks(
                paged_blocks, [k_src], [v_src], block_size=4, paged=True
            )
            assert len(enqueued_paged) == 1
            assert enqueued_paged[0].layer_keys[0] is not k_src
            assert enqueued_paged[0].layer_values[0] is not v_src
            assert entered.wait(timeout=10.0)

            # Overwrite k_src and v_src while the writer thread is paused.
            import mlx_kquant as kq

            poison = mx.full((1, 1, 8, 4), float("nan"), dtype=mx.float16)
            mx.eval(poison)
            k_mut = kq.kv_append(k_src, poison, 0)
            v_mut = kq.kv_append(v_src, poison, 0)
            mx.eval(k_mut, v_mut)

            gate.set()
            disk.flush()

            loaded = disk.load_layer_major_prefix(
                [2001, 2002], preserve_capacity=False
            )
            assert loaded is not None
            lk, lv, _meta = loaded
            assert lk[0][..., :8, :].tolist() == expected_k
            assert lv[0][..., :8, :].tolist() == expected_v

            # 3. Non-contiguous source_block_idx spanning multiple segments.
            k_multi = mx.arange(5 * 4 * 4, dtype=mx.float16).reshape(
                1, 1, 20, 4
            )
            v_multi = k_multi + 300.0
            mx.eval(k_multi, v_multi)
            non_contig = [
                _apc._DiskLayerMajorBlock(
                    block_hash=3001,
                    parent_hash=0,
                    extra_hash=0,
                    token_ids=(1, 2, 3, 4),
                    source_block_idx=0,
                ),
                _apc._DiskLayerMajorBlock(
                    block_hash=3002,
                    parent_hash=3001,
                    extra_hash=0,
                    token_ids=(5, 6, 7, 8),
                    source_block_idx=2,
                ),
                _apc._DiskLayerMajorBlock(
                    block_hash=3003,
                    parent_hash=3002,
                    extra_hash=0,
                    token_ids=(9, 10, 11, 12),
                    source_block_idx=4,
                ),
            ]
            disk.save_layer_major_blocks(
                non_contig, [k_multi], [v_multi], block_size=4, paged=True
            )
            disk.flush()
            loaded_nc = disk.load_layer_major_prefix(
                [3001, 3002, 3003], preserve_capacity=False
            )
            assert loaded_nc is not None
            lk_nc, lv_nc, _ = loaded_nc
            want_k = mx.concatenate(
                [
                    k_multi[..., 0:4, :],
                    k_multi[..., 8:12, :],
                    k_multi[..., 16:20, :],
                ],
                axis=2,
            )
            want_v = mx.concatenate(
                [
                    v_multi[..., 0:4, :],
                    v_multi[..., 8:12, :],
                    v_multi[..., 16:20, :],
                ],
                axis=2,
            )
            assert lk_nc[0][..., :12, :].tolist() == want_k.tolist()
            assert lv_nc[0][..., :12, :].tolist() == want_v.tolist()

            # Dense disk-tier write + restore round-trip (paged=False): verifies
            # bit-exact K/V restoration on dense layers with zero extra copies.
            k_dense = mx.arange(1 * 2 * 8 * 4, dtype=mx.float16).reshape(1, 2, 8, 4)
            v_dense = (
                mx.arange(1 * 2 * 8 * 4, dtype=mx.float16).reshape(1, 2, 8, 4) + 100.0
            )
            mx.eval(k_dense, v_dense)
            dense_blocks = [
                _apc._DiskLayerMajorBlock(
                    block_hash=4001,
                    parent_hash=0,
                    extra_hash=0,
                    token_ids=(1, 2, 3, 4),
                    source_block_idx=0,
                ),
                _apc._DiskLayerMajorBlock(
                    block_hash=4002,
                    parent_hash=4001,
                    extra_hash=0,
                    token_ids=(5, 6, 7, 8),
                    source_block_idx=1,
                ),
            ]
            disk.save_layer_major_blocks(
                dense_blocks, [k_dense], [v_dense], block_size=4, paged=False
            )
            disk.flush()
            loaded_dense = disk.load_layer_major_prefix(
                [4001, 4002], preserve_capacity=False
            )
            assert loaded_dense is not None
            lk_d, lv_d, _ = loaded_dense
            assert lk_d[0][..., :8, :].tolist() == k_dense.tolist()
            assert lv_d[0][..., :8, :].tolist() == v_dense.tolist()
        finally:
            gate.set()
            disk.close()

    def test_harvest_and_store_ckpt_blocks_forward_paged(self):
        from gmlx.cache.apc_manager import GmlxAPCManager

        calls = []

        class _SpyMgr:
            def store_kv_blocks(self, ids, ks, vs, **kw):
                calls.append(kw)
                return []

        k, v = _kv_tensors(8, 1.0)
        _apc.harvest_blocks_from_batch_cache(
            _SpyMgr(), [_StrictPagedStub(k, v)], list(range(8))
        )
        assert calls == [{"extra_hash": 0, "skip_first_n_tokens": 0, "paged": True}]

        calls.clear()
        _apc.harvest_blocks_from_batch_cache(
            _SpyMgr(), [KVCache()], list(range(8))
        )
        assert calls == []

        mgr = GmlxAPCManager.__new__(GmlxAPCManager)
        seen = []
        mgr.store_kv_blocks = lambda *a, **kw: seen.append(kw) or []
        mgr.store_ckpt_blocks([1, 2, 3, 4], [k], [v], paged=True)
        assert seen == [
            {"extra_hash": 0, "_ckpt_disk": True, "_eval_async": False, "paged": True}
        ]


class TestGemma4SharedKVCleanupAndReread:
    def test_release_shared_kv_clears_only_shared_kv(self):
        tcfg = Gemma4TextConfig(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=16,
            global_head_dim=16,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            num_kv_shared_layers=0,
            vocab_size=64,
            sliding_window=16,
            layer_types=["sliding_attention", "full_attention"],
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
        )
        cfg = Gemma4AssistantConfig(
            backbone_hidden_size=32,
            text_config=tcfg,
            tie_word_embeddings=True,
        )
        drafter = Gemma4AssistantDraftModel(cfg)
        k, v = _kv_tensors(4, 1.0)
        drafter.set_shared_kv({"full_attention": (k, v)}, kv_offset=4)
        drafter.accept_lens = [2]
        assert drafter._shared_kv is not None
        drafter.release_shared_kv()
        assert drafter._shared_kv is None
        assert drafter.accept_lens == [2]

    def test_post_reject_rereads_from_cache_and_releases_on_close(self):
        from gmlx.spec import speculative as _spec

        k_init, v_init = _kv_tensors(4, 1.0)
        cache = KVCache()
        cache.update_and_fetch(k_init, v_init)

        class _FakeLayer:
            layer_type = "full_attention"

        class _FakeLM:
            def __init__(self):
                self.model = types.SimpleNamespace(layers=[_FakeLayer()])

            def __call__(self, x, cache=None, return_hidden=True,
                         return_shared_kv=True, **kw):
                bs = int(x.shape[1])
                k_new, v_new = _kv_tensors(bs, 5.0)
                ks, vs = cache[0].update_and_fetch(k_new, v_new)
                # Logits reject draft token at position 0 (prefer token 7).
                logits = mx.zeros((1, bs, 16), dtype=mx.float32)
                logits[:, :, 7] = 10.0
                return types.SimpleNamespace(
                    logits=logits,
                    hidden_states=[mx.zeros((1, bs, 8), dtype=mx.float16)],
                    gdn_states=None,
                    # Deliberately return a distinct sentinel in shared_kv_states
                    # so slicing it would NOT match cache.state after rollback.
                    shared_kv_states={
                        "full_attention": (
                            mx.full(ks.shape, 99.0, dtype=mx.float16),
                            mx.full(vs.shape, 99.0, dtype=mx.float16),
                        )
                    },
                )

            def rollback_speculative_cache(self, caches, gdn_states, accepted, bs):
                del gdn_states
                trim = bs - (int(accepted) + 1)
                if trim > 0:
                    caches[0].trim(trim)

        class _FakeDrafter:
            uses_shared_kv = True
            config = types.SimpleNamespace(block_size=3)

            def __init__(self):
                self._shared_kv = None
                self.shared_history = []
                self.released = 0
                self.accept_lens = []
                self.draft_lens = []

            def reset(self, model):
                return []

            def set_shared_kv(self, shared_kv, kv_offset, **kw):
                self._shared_kv = shared_kv
                self.shared_history.append((shared_kv, int(kv_offset)))

            def release_shared_kv(self):
                self._shared_kv = None
                self.released += 1

            def draft_block(self, b, hidden, cache, block_size, sampler,
                            token_dtype=mx.int32, greedy=False):
                return mx.full((1, block_size - 1), 3, dtype=token_dtype)

        lm = _FakeLM()
        drafter = _FakeDrafter()
        hidden = mx.zeros((1, 1, 8), dtype=mx.float16)
        gen = _spec._owned_decode_rounds(
            lm,
            drafter,
            lm,
            [cache],
            hidden=hidden,
            b=1,
            shared_kv={"full_attention": (k_init, v_init)},
            seed_tokens=mx.array([[1, 2, 3, 4]], dtype=mx.int32),
            emitted=1,
            max_tokens=4,
            sampler=None,
            draft_block_size=3,
        )
        tok1 = next(gen)
        assert tok1 == 7
        # Advancing to round 2 completes round 1's rollback and post-reject
        # cache re-read ([0, 5)), dropping the 99.0 verify sentinel.
        tok2 = next(gen)
        assert tok2 == 7
        assert len(drafter.shared_history) >= 2
        post_kv, post_off = drafter.shared_history[1]
        assert post_off == 5
        assert post_kv["full_attention"][0].shape[2] == 5
        assert float(post_kv["full_attention"][0][0, 0, 0, 0].item()) == 1.0
        gen.close()
        assert drafter._shared_kv is None
        assert drafter.released >= 1

    def test_shared_kv_reread_supports_kv_shared_tail_and_rotated_batch(self):
        from gmlx.cache.kv_cache import BatchRotatingKVCache, BufferedRotatingKVCache
        from gmlx.spec.helpers import _mtp_shared_kv_from_prompt_cache

        # 1. KV-shared tail layers: len(prompt_cache) == first_kv_shared_layer_idx
        # < len(lm.model.layers), mixing BufferedRotatingKVCache + KVCache.
        class _Layer:
            def __init__(self, lt):
                self.layer_type = lt

        lm = types.SimpleNamespace(
            model=types.SimpleNamespace(
                first_kv_shared_layer_idx=2,
                layers=[
                    _Layer("sliding_attention"),
                    _Layer("full_attention"),
                    _Layer("sliding_attention"),
                    _Layer("full_attention"),
                ],
            )
        )
        rot = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=8)
        full = KVCache()
        for t in range(5):
            kt = mx.full((1, 1, 1, 4), float(t), dtype=mx.float16)
            rot.update_and_fetch(kt, kt + 10.0)
            full.update_and_fetch(kt, kt + 20.0)
        rot.trim(2)
        full.trim(2)
        out = _mtp_shared_kv_from_prompt_cache(lm, [rot, full])
        assert set(out.keys()) == {"sliding_attention", "full_attention"}
        assert out["sliding_attention"][0][0, 0, :, 0].tolist() == [0.0, 1.0, 2.0]
        assert out["full_attention"][0][0, 0, :, 0].tolist() == [0.0, 1.0, 2.0]

        # 2. Rotated BatchRotatingKVCache (wrapped past max_size): must return
        # temporally ordered keys/values without mutating the live ring.
        brot = BatchRotatingKVCache(max_size=4, left_padding=[0])
        for t in range(6):
            kt = mx.full((1, 1, 1, 2), float(t), dtype=mx.float16)
            brot.update_and_fetch(kt, kt + 100.0)
        assert brot.rotated is True
        lm_rot = types.SimpleNamespace(
            model=types.SimpleNamespace(layers=[_Layer("sliding_attention")])
        )
        out_rot = _mtp_shared_kv_from_prompt_cache(lm_rot, [brot])
        assert out_rot["sliding_attention"][0][0, 0, :, 0].tolist() == [
            2.0,
            3.0,
            4.0,
            5.0,
        ]
        assert out_rot["sliding_attention"][1][0, 0, :, 0].tolist() == [
            102.0,
            103.0,
            104.0,
            105.0,
        ]


class TestL0SpecPrefixCacheSpanSeam:
    def test_span_capture_restore_nbytes_and_all_release_paths(self):
        cache = SpecPrefixCache(max_entries=2, min_prefix=4, max_bytes=4096)
        stub = _StrictPagedStub()
        ids1 = mx.arange(1, 9, dtype=mx.int32)[None]
        hid = mx.zeros((1, 8, 4), dtype=mx.float16)
        mx.eval(ids1, hid)

        cache.store(ids1, [stub], hid)
        assert len(cache) == 1
        entry = next(iter(cache._entries.values()))
        tag, span1 = entry.kv_snaps[0]
        assert tag == "_SpanRef"
        assert span1.nbytes == 1024
        assert entry.nbytes == 1024 + hid.nbytes
        assert cache.total_bytes == entry.nbytes

        # Restore into another paged stub routes through restore_l0_span.
        dst = _StrictPagedStub()
        hit = cache.lookup(mx.arange(1, 12, dtype=mx.int32)[None])
        assert hit is not None
        cache.restore(hit[1], [dst])
        assert dst.restored_spans == [span1]

        # Re-storing same key releases displaced span1.
        cache.store(ids1, [stub], hid)
        assert span1.releases == 1
        span1_new = next(iter(cache._entries.values())).kv_snaps[0][1]

        # LRU eviction when max_entries=2 is exceeded releases oldest span.
        ids2 = mx.arange(20, 28, dtype=mx.int32)[None]
        ids3 = mx.arange(40, 48, dtype=mx.int32)[None]
        cache.store(ids2, [stub], hid)
        cache.store(ids3, [stub], hid)
        assert span1_new.releases == 1
        assert len(cache) == 2

        # Budget refusal releases the captured span immediately.
        tiny_cache = SpecPrefixCache(max_entries=2, min_prefix=4, max_bytes=100)
        captured: list[_FakeSpan] = []

        class _SpyStub(_StrictPagedStub):
            def capture_l0_span(self):
                sp = _FakeSpan(nbytes=1024)
                captured.append(sp)
                return sp

        tiny_cache.store(ids1, [_SpyStub()], hid)
        assert len(tiny_cache) == 0
        assert len(captured) == 1 and captured[0].releases == 1

        # evict_bytes and clear release remaining spans.
        spans_live = [e.kv_snaps[0][1] for e in cache._entries.values()]
        freed = cache.evict_bytes(1)
        assert freed > 0
        assert spans_live[0].releases == 1
        cache.clear()
        assert spans_live[1].releases == 1
        assert len(cache) == 0

    def test_span_mid_snapshot_error_shared_dedup_and_lock_free_release(self):
        cache = SpecPrefixCache(max_entries=2, min_prefix=4, max_bytes=8192)
        ids1 = mx.arange(1, 9, dtype=mx.int32)[None]
        hid = mx.zeros((1, 8, 4), dtype=mx.float16)
        mx.eval(ids1, hid)

        # 1. Shared span across two layers: nbytes counted once, released once.
        shared = _FakeSpan(nbytes=1024)

        class _SharedStub(_StrictPagedStub):
            def capture_l0_span(self):
                return shared

        cache.store(ids1, [_SharedStub(), _SharedStub()], hid)
        assert cache.total_bytes == 1024 + hid.nbytes

        # 2. Release runs outside cache._lock (no lock-order inversion).
        lock_acquired_in_release = []

        def _check_unlocked():
            shared.releases += 1
            got = []

            def _try():
                acquired = cache._lock.acquire(blocking=False)
                got.append(acquired)
                if acquired:
                    cache._lock.release()

            t = threading.Thread(target=_try)
            t.start()
            t.join(timeout=5.0)
            lock_acquired_in_release.extend(got)

        shared.release = _check_unlocked
        cache.evict_bytes(1)
        assert shared.releases == 1
        assert lock_acquired_in_release == [True]

        # 3. Mid-snapshot failure releases spans already captured for layer 0.
        captured = []

        class _OkLayer(_StrictPagedStub):
            def capture_l0_span(self):
                sp = _FakeSpan(nbytes=512)
                captured.append(sp)
                return sp

        class _FailLayer:
            def capture_l0_span(self):
                raise RuntimeError("boom")

        try:
            cache.store(ids1, [_OkLayer(), _FailLayer()], hid)
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert len(captured) == 1 and captured[0].releases == 1

    def test_dense_l0_and_span_materialize_restore_into_strict_paged_stub(self):
        """Restoring either a dense L0 entry (from capture_l0_span() -> None)
        or a span via span.materialize() into a strict paged stub routes
        through restore_dense_kv() instead of forbidden direct attribute
        assignments."""
        cache = SpecPrefixCache(
            max_entries=4, min_prefix=4, max_bytes=16 * 1024 * 1024
        )
        ids_dense = mx.array([[10, 11, 12, 13]], dtype=mx.int32)
        ids_dense_q = mx.array([[10, 11, 12, 13, 14]], dtype=mx.int32)
        ids_span = mx.array([[20, 21, 22, 23]], dtype=mx.int32)
        ids_span_q = mx.array([[20, 21, 22, 23, 24]], dtype=mx.int32)
        hid = mx.zeros((1, 4, 8), dtype=mx.float16)
        k_src, v_src = _kv_tensors(4, 3.5)
        mx.eval(ids_dense, ids_dense_q, ids_span, ids_span_q, hid, k_src, v_src)

        class _NoneSpanStub(_StrictPagedStub):
            def capture_l0_span(self):
                return None

        src_none = _NoneSpanStub(k_src, v_src)
        cache.store(ids_dense, [src_none], hid)

        # Restore dense L0 entry into strict paged stub (forbids .keys=/.values=/.offset=)
        dst_paged = _StrictPagedStub()
        hit = cache.lookup(ids_dense_q)
        assert hit is not None
        cache.restore(hit[1], [dst_paged])
        assert dst_paged.offset == 4
        assert dst_paged.keys.tolist() == k_src.tolist()
        assert dst_paged.values.tolist() == v_src.tolist()

        # Restore _SPAN_TAG via span.materialize() into a strict paged stub
        # without restore_l0_span (e.g. cross-pool or fallback restore).
        class _MatSpan(_FakeSpan):
            def materialize(self):
                return k_src, v_src, 4

        class _MatSrcStub(_StrictPagedStub):
            def capture_l0_span(self):
                return _MatSpan(nbytes=256)

        class _DenseOnlyPagedStub(_StrictPagedStub):
            restore_l0_span = None  # type: ignore[assignment]

        cache.store(ids_span, [_MatSrcStub(k_src, v_src)], hid)
        dst_mat = _DenseOnlyPagedStub()
        hit2 = cache.lookup(ids_span_q)
        assert hit2 is not None
        cache.restore(hit2[1], [dst_mat])
        assert dst_mat.offset == 4
        assert dst_mat.keys.tolist() == k_src.tolist()
        assert dst_mat.values.tolist() == v_src.tolist()

    def test_row_batch_extend_and_join_preserve_owned_rows(self):
        """RowBatchCache.merge/extend move single-row caches into self.rows;
        _extend_cache and _join_injected_caches must exclude rows still owned
        by the merged cache, and release them when the merged cache drops."""
        from gmlx.cache.row_batch import RowBatchCache
        from gmlx.spec.speculative import _join_injected_caches

        class _Row(_StrictPagedStub):
            @classmethod
            def merge(cls, caches):
                return RowBatchCache.merge(caches)

        r1, r2 = _Row(), _Row()
        merged = _ar._extend_cache([r1], [r2])
        assert isinstance(merged[0], RowBatchCache)
        assert merged[0].rows == [r1, r2]
        assert r1.releases == 0 and r2.releases == 0
        release_prompt_cache(merged)
        assert r1.releases == 1 and r2.releases == 1

        # Same for _join_injected_caches with RowBatchCache
        r3, r4 = _Row(), _Row()
        live = [RowBatchCache([r3])]
        _join_injected_caches(live, [r4])
        assert live[0].rows == [r3, r4]
        assert r3.releases == 0 and r4.releases == 0
        release_prompt_cache(live)
        assert r3.releases == 1 and r4.releases == 1

        # Cycle safety in release_prompt_cache
        cyc: list = []
        r5 = _Row()
        cyc.append(r5)
        cyc.append(cyc)
        release_prompt_cache(cyc)
        assert r5.releases == 1

    def test_muse_glimmer_plan_layer_skips_paged_without_reading_keys(self):
        """_plan_layer checks _kv_own before reading .keys/.values so a paged
        cache does not materialize dense tensors just to be rejected."""
        from gmlx.models.muse_glimmer.records import _plan_layer

        class _NoReadPagedStub(_StrictPagedStub):
            @property
            def keys(self):
                raise AssertionError("keys property should not be read")

            @property
            def values(self):
                raise AssertionError("values property should not be read")

        layer = types.SimpleNamespace(use_sliding=False)
        stub = _NoReadPagedStub()
        assert _plan_layer(layer, stub, 1, 1, mx.float16, {}) is None


class TestPlainKVHelpersAndAuditedSetters:
    def test_is_plain_kv_cache_and_apc_capabilities(self):
        from gmlx.models.granite_switch.model import SwitchRouterCache
        from gmlx.models.hy_v4.model import HyV4KVCache

        stub = _StrictPagedStub()
        assert is_plain_kv_cache(KVCache()) is True
        assert is_plain_kv_cache(stub) is True
        assert is_plain_kv_cache(RotatingKVCache(max_size=8)) is False
        assert is_plain_kv_cache(BatchKVCache([0])) is False
        assert is_plain_kv_cache(QuantizedKVCache()) is False
        assert is_plain_kv_cache(SwitchRouterCache()) is False
        assert is_plain_kv_cache(HyV4KVCache()) is False

        assert _apc_adapters.apc_block_eligible(stub) is True
        assert (
            _apc_adapters.resolve_capability(stub)
            == _apc_adapters.Capability.PAGEABLE
        )

    def test_audited_setters_do_not_assign_foreign_arrays_to_paged_stub(self):
        k, v = _kv_tensors(8, 2.0)
        stub = _StrictPagedStub(k, v)

        assert _apc._dense_checkpoint_trimmable([stub], 8) is True
        pref = _apc._dense_checkpoint_prefix([stub], 4)
        assert len(pref) == 1 and pref[0].offset == 4 and pref[0].keys.shape[2] == 4

        first = _first_rows(stub, 8, 5)
        assert first is not None and first.offset == 5

        trunc = _truncate_kv_snapshot([stub], 5)
        assert trunc is not None and trunc[0].offset == 5 and stub.offset == 8

        assembled = _snap_assemble([stub], [], 6)
        assert assembled is not None and assembled[0].offset == 6

        filled = _apc._fill_stream_layer_cache(
            k, v, 8, quantize=False, kv_quant_config=None, reuse_cache=stub
        )
        assert type(filled) is KVCache and filled is not stub

        merged = stub.prefix_cache_merge([stub], [8])
        assert isinstance(merged, BatchKVCache)

    def test_inkling2_and_muse_glimmer_accept_plain_kv_subclass(self):
        from gmlx.models.inkling2.model import _key_distances
        from gmlx.models.muse_glimmer.model import _cache_claims_fa_verify_pre

        k, v = _kv_tensors(8, 1.0)
        stub = _StrictPagedStub(k, v)
        dist = _key_distances(stub, 2, 8)
        assert dist.shape == (2, 8)
        # Should not raise or reject due to exact type check.
        assert isinstance(
            _cache_claims_fa_verify_pre(
                stub, 1, 2, mx.float16, 4, 2, 64, None
            ),
            bool,
        )


class TestTargetOnlyKVPoolPlumbing:
    def test_make_prompt_cache_and_ppb_wiring(self):
        wrapped_calls = []

        class _FakePool:
            def wrap_prompt_cache(self, caches):
                wrapped_calls.append(len(caches))
                return [_StrictPagedStub() for _ in caches]

        class _NoMakeCacheModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [nn.Identity(), nn.Identity()]

        pool = _FakePool()
        m = _NoMakeCacheModel()

        dense = make_prompt_cache(m)
        assert all(type(c) is KVCache for c in dense)
        assert wrapped_calls == []

        paged = make_prompt_cache(m, kv_pool=pool)
        assert all(isinstance(c, _StrictPagedStub) for c in paged)
        assert wrapped_calls == [2]

        # B=1 plain PPB with kv_pool pages even a model without make_cache
        # and stamps admission hints; kv_bits disables kv_pool (Q15a).
        ppb = _ar.PromptProcessingBatch(
            model=m,
            uids=[1],
            input_ids=[[1, 2, 3, 4]],
            max_tokens=[32],
            inputs_embeds=mx.zeros((1, 4, 8), dtype=mx.float16),
            prompt_kwargs={},
            kv_pool=pool,
        )
        assert all(isinstance(c, _StrictPagedStub) for c in ppb.prompt_cache)
        assert ppb.prompt_cache[0].hints == [(4, 32)]

        ppb_quant = _ar.PromptProcessingBatch(
            model=m,
            uids=[2],
            input_ids=[[1, 2, 3, 4]],
            max_tokens=[32],
            inputs_embeds=mx.zeros((1, 4, 8), dtype=mx.float16),
            prompt_kwargs={},
            kv_bits=4,
            kv_pool=pool,
        )
        assert not any(
            isinstance(c, _StrictPagedStub) for c in ppb_quant.prompt_cache
        )

    def test_owned_spec_cache_passes_kv_pool_to_target_only(self):
        from gmlx.spec.engine import install_owned_b1_spec_cache
        from gmlx.spec.kv_quant import install_spec_kv_quant

        install_owned_b1_spec_cache()
        install_spec_kv_quant()

        wrapped_models = []

        class _FakePool:
            def wrap_prompt_cache(self, caches):
                wrapped_models.append(len(caches))
                return [_StrictPagedStub() for _ in caches]

        class _Target(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [nn.Identity(), nn.Identity()]

        class _Drafter(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [nn.Identity()]

            def make_cache(self):
                return [KVCache() for _ in self.layers]

        pool = _FakePool()
        target = _Target()
        drafter = _Drafter()

        target_cache = _su.make_speculative_prompt_cache(
            target,
            draft_kind="mtp",
            batch_size=1,
            left_padding=[0],
            make_cache=lambda lm, lp: [BatchKVCache(lp)],
            kv_pool=pool,
        )
        drafter_cache = drafter.make_cache()

        assert all(isinstance(c, _StrictPagedStub) for c in target_cache)
        assert wrapped_models == [2]
        assert all(type(c) is KVCache for c in drafter_cache)

        # When spec KV quantization is stamped on target, _quantizing_spec_cache
        # must suppress kv_pool (Q15a).
        from gmlx.cache.kv_policy import KvQuantPolicy

        target._gmlx_kv_policy = types.SimpleNamespace(
            single=KvQuantPolicy(
                verdict="full",
                reason=None,
                bits=8,
                group_size=64,
                mode="single",
                per_layer=(),
                scheme="uniform",
                value_bits=8,
                tail_tokens=0,
            )
        )
        wrapped_models.clear()
        quant_target_cache = _su.make_speculative_prompt_cache(
            target,
            draft_kind="mtp",
            batch_size=1,
            left_padding=[0],
            make_cache=lambda lm, lp: [BatchKVCache(lp)],
            kv_pool=pool,
        )
        assert wrapped_models == []
        assert not any(
            isinstance(c, _StrictPagedStub) for c in quant_target_cache
        )
