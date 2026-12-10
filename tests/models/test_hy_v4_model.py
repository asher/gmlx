"""HY4 model-level seams: fp32 pins, the kv-bits refusal, and the levers.

Nothing here loads the 229 GB GGUF. A tiny real HY4 stack stands in, which is
enough for every claim below because each is structural: which parameter names
are pinned fp32, which cache classes refuse quantization, and which streaming
levers find their gate submodule.

Two facts are maintained in two places by hand and are cross-checked here:
``Model.cast_predicate`` and ``loader._FP32_KEEP_BY_MODEL_TYPE["hy_v4"]``
encode the same fp32 set, and serve's admission path has to reach the same
kv-bits verdict the CLI path does.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import generation_streams_on_cpu

import mlx.core as mx

import gmlx.models.hy_v4.model as hy_v4_model
from gmlx.cache.kv_policy import FP16_BPE, resolve_kv_quant_policy
from gmlx.models.hy_v4.model import HyV4KVCache, Model, ModelArgs

DIM = 16


def _args(**over):
    base = dict(
        model_type="hy_v4", vocab_size=32, hidden_size=DIM, intermediate_size=32,
        moe_intermediate_size=16, num_hidden_layers=3, num_attention_heads=4,
        q_lora_rank=16, kv_lora_rank=12, qk_nope_head_dim=8, qk_rope_head_dim=4,
        v_head_dim=8, n_routed_experts=4, num_experts_per_tok=2,
        n_shared_experts=1, first_k_dense_replace=1, rms_norm_eps=1e-6,
        hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0, index_n_heads=2,
        index_head_dim=8, index_topk=4, index_is_full=[1, 0, 1],
        swiglu_limit=10.0, routed_scaling_factor=2.827,
    )
    base.update(over)
    return ModelArgs(**base)


def _model(**over):
    m = Model(_args(**over))
    mx.eval(m.parameters())
    return m


# --- fp32 pins ---------------------------------------------------------------

_FP32_PATHS = [
    "model.layers.0.attn_hc.fn",
    "model.layers.0.attn_hc.base",
    "model.layers.0.attn_hc.scale",
    "model.layers.0.ffn_hc.fn",
    "model.hc_head.fn",
    "model.layers.0.self_attn.sinks",
    "model.layers.1.mlp.gate.weight",
    "model.layers.1.mlp.gate.e_score_correction_bias",
    "model.layers.0.self_attn.indexer.weights_proj.weight",
]

_CASTABLE_PATHS = [
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_a_proj.weight",
    "model.layers.0.self_attn.embed_q.weight",
    "model.layers.0.self_attn.attn_gate.weight",
    "model.layers.1.mlp.switch_mlp.gate_proj.weight",
    "model.layers.0.self_attn.indexer.wq_b.weight",
    "lm_head.weight",
]


@pytest.mark.parametrize("path", _FP32_PATHS)
def test_cast_predicate_pins_fp32_params(path):
    assert _model().cast_predicate(path) is False


@pytest.mark.parametrize("path", _CASTABLE_PATHS)
def test_cast_predicate_allows_the_rest(path):
    assert _model().cast_predicate(path) is True


def test_fp32_pins_are_exactly_this_set_in_a_real_stack():
    # Walk the real parameter tree rather than trusting the lists above: this
    # catches an over-pin (a whole projection kept fp32 by a loose substring)
    # as well as a missed one. 3 layers, indexers on layers 0 and 2, MoE on
    # layers 1 and 2.
    from mlx.utils import tree_flatten

    model = _model()
    predicate = model.cast_predicate
    pinned = {p for p, _ in tree_flatten(model.parameters())
              if not predicate(p)}

    want = {f"model.hc_head.{n}" for n in ("fn", "base", "scale")}
    for i in range(3):
        want |= {f"model.layers.{i}.{sub}_hc.{n}"
                 for sub in ("attn", "ffn")
                 for n in ("fn", "base", "scale")}
        want.add(f"model.layers.{i}.self_attn.sinks")
    for i in (1, 2):
        want.add(f"model.layers.{i}.mlp.gate.weight")
        want.add(f"model.layers.{i}.mlp.gate.e_score_correction_bias")
    for i in (0, 2):
        want.add(f"model.layers.{i}.self_attn.indexer.weights_proj.weight")

    assert pinned == want


def test_cast_predicate_agrees_with_the_loader_fp32_list():
    # Two hand-maintained copies of one fact. The loader keys on substrings,
    # the class on a predicate; they must classify the same paths.
    from gmlx.load.loader import _FP32_KEEP_BY_MODEL_TYPE

    keeps = _FP32_KEEP_BY_MODEL_TYPE["hy_v4"]
    predicate = _model().cast_predicate
    for path in _FP32_PATHS:
        assert any(k in path for k in keeps), path
    for path in _CASTABLE_PATHS:
        assert not any(k in path for k in keeps), path
        assert predicate(path) is True


def test_quant_predicate_protects_the_indexer():
    predicate = _model().quant_predicate
    # The head-weights GEMM decides near-tied key rankings: never quantized.
    assert predicate("model.layers.0.self_attn.indexer.weights_proj", None) is False
    # The indexer projections take 8-bit, not the model default.
    for name in ("wq_b", "wk"):
        cfg = predicate(f"model.layers.0.self_attn.indexer.{name}", None)
        assert cfg == {"group_size": 64, "bits": 8}
    assert predicate("model.layers.0.self_attn.q_b_proj", None) is True


# --- the kv-bits refusal -----------------------------------------------------


def test_cache_declares_kv_quantization_unsupported():
    assert HyV4KVCache.kv_quant_unsupported is True


def test_kv_policy_drops_the_whole_stack():
    # The declaration has to reach the resolver every entry point shares,
    # not just sit on the class. A full layer's entry is a CacheList whose
    # second slot is a plain KVCache, so this also pins that one opted-out
    # member rules the layer - classify the layer on the quantizable slot
    # and the indexer keys would pack behind the model's back.
    policy = resolve_kv_quant_policy(_model().make_cache(), kv_bits=4)
    assert policy.verdict == "dropped"
    assert policy.reason
    assert policy.n_quant == 0
    assert {p.kind for p in policy.per_layer} == {"optout"}


def test_make_cache_carries_an_indexer_slot_only_on_full_layers():
    # index_is_full [1, 0, 1]: layer 1 owns no indexer, so it gets the latent
    # cache alone. An unwritten second slot is not inert - CacheList.state
    # reads keys.shape on every entry, and the generation loop evals it.
    model = _model()
    caches = model.make_cache()
    assert len(caches) == 3
    assert [getattr(c, "caches", None) is not None for c in caches] == [
        True, False, True]
    for c, layer in zip(caches, model.layers):
        latent, idx = hy_v4_model.split_cache(c)
        assert isinstance(latent, HyV4KVCache)
        assert (idx is not None) == (layer.self_attn.indexer is not None)


def test_cache_state_evaluates_after_a_prefill():
    # The crash signature this cache shape exists to avoid: mlx-lm's
    # generate_step runs mx.eval([c.state for c in prompt_cache]) after the
    # prefill. Stock KVCache.state dereferences self.keys unguarded, so an
    # indexer slot on a shared layer - written by nothing - takes the whole
    # decode loop down on its first step.
    model = _model()
    cache = model.make_cache()
    mx.eval(model(mx.array(np.arange(6).reshape(1, 6)), cache=cache))
    mx.eval([c.state for c in cache])


def test_forced_dense_still_writes_the_indexer_cache(monkeypatch):
    # GMLX_HY4_SPARSE_DISABLE drops the selection but must not skip the
    # indexer: an unwritten slot 1 on a full layer takes CacheList.state
    # down the same way an unwritten shared-layer slot would.
    monkeypatch.setenv("GMLX_HY4_SPARSE_DISABLE", "1")
    model = _model()
    cache = model.make_cache()
    mx.eval(model(mx.array(np.arange(6).reshape(1, 6)), cache=cache))
    mx.eval([c.state for c in cache])
    for c, layer in zip(cache, model.layers):
        _, idx = hy_v4_model.split_cache(c)
        if layer.self_attn.indexer is not None:
            assert idx is not None and idx.offset == 6


def _pending_nodes(arrays) -> int:
    """Primitive nodes not yet evaluated behind ``arrays``."""
    import io

    f = io.StringIO()
    mx.export_to_dot(f, *arrays)
    return f.getvalue().count("shape=rectangle")


def _decode_pending(model, rows):
    """A prefill, then steps of ``rows`` tokens with only the logits
    evaluated, as a decode loop does. Returns each step's logits, the
    pending nodes behind the indexer keys and behind every value slot after
    each step, and the cache state at the end."""
    from mlx.utils import tree_flatten

    ids = [int(v) for v in np.random.default_rng(5).integers(0, 32, 64)]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:5]]), cache=cache), [c.state for c in cache])
    logits, idx, values, a = [], [], [], 5
    for _ in range(24 // rows):
        out = model(mx.array([ids[a:a + rows]]), cache=cache)
        mx.eval(out)
        logits.append(np.array(out))
        a += rows
        parts = [hy_v4_model.split_cache(c) for c in cache]
        idx.append(_pending_nodes([i.keys for _, i in parts if i is not None]))
        values.append(_pending_nodes(
            [c.values for part in parts for c in part if c is not None]))
    state = [np.array(x) for _, x in tree_flatten([c.state for c in cache])
             if isinstance(x, mx.array)]
    return logits, idx, values, state


@pytest.mark.parametrize("rows", [1, 3])
def test_a_step_leaves_no_cache_write_to_grow_unevaluated(monkeypatch, rows):
    # No step reads a value slot, nor the indexer keys below the selection
    # width. Evaluating only each step's logits, as a decode loop does,
    # must leave neither write's graph growing with every step until the
    # next full eval: the value slots drop their write, and the indexer
    # keys are evaluated a step later. A step of 3 rows is a verify block's
    # form. On the CPU, for exact fp32.
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3)
        model = _model(index_topk=64)
        logits, idx, values, state = _decode_pending(model, rows)
        half = len(idx) // 2
        assert max(idx[half:]) <= max(idx[:half]), idx
        assert set(values) == {0}, values
        # The path that leaves the indexer keys to the full eval: same
        # logits, same cache state, bit for bit, and a growing graph.
        monkeypatch.setattr(hy_v4_model, "_keep_writes", lambda *a: None)
        logits0, idx0, values0, state0 = _decode_pending(model, rows)
    finally:
        mx.set_default_device(prev)
    assert len(logits0) == len(logits) and len(state0) == len(state)
    for x, y in zip(logits + state, logits0 + state0):
        assert x.shape == y.shape and np.array_equal(x, y)
    assert idx0[-1] > max(idx0[:half]), idx0


def _leaves(entry):
    """The caches of ``entry``: a list's members, and each row of a decode
    batch that keeps a cache per row (gmlx.cache.row_batch)."""
    if getattr(entry, "holds_row_caches", False):
        return [c for row in entry.rows for c in _leaves(row)]
    inner = getattr(entry, "caches", None)
    if inner:
        return [c for m in inner for c in _leaves(m)]
    return [entry]


def _held(cache):
    """The keys of every cache, as numpy arrays, and the widths of the
    value slots."""
    keys, widths = [], set()
    for entry in cache:
        for c in _leaves(entry):
            keys.append(np.array(c.state[0]))
            widths.add(c.values.shape[-1])
    return keys, widths


def _resume(model, cache, ids, rows=1):
    """The logits of steps of ``rows`` tokens over ``ids`` from ``cache``,
    then what the caches hold (``_held``)."""
    logits = [np.array(model(mx.array([ids[a:a + rows]]), cache=cache))
              for a in range(0, len(ids), rows)]
    keys, widths = _held(cache)
    return logits + keys, widths


@pytest.mark.parametrize("rows", [1, 3])
def test_empty_value_slots_give_the_logits_and_keys_of_a_zero_column(
        monkeypatch, rows):
    # Nothing reads a value slot. Zero width gives the logits and keys the
    # one zero column the slots held before gave, bit for bit, through a
    # prefill chunk wider than a verify block and steps past the selection
    # width. On the CPU, for exact fp32.
    ids = [int(v) for v in np.random.default_rng(7).integers(0, 32, 40)]

    def run(model):
        cache = model.make_cache()
        first = np.array(model(mx.array([ids[:12]]), cache=cache))
        got, widths = _resume(model, cache, ids[12:12 + 8 * rows], rows)
        return [first] + got, widths

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3)
        model = _model()
        got, widths = run(model)
        monkeypatch.setattr(
            hy_v4_model, "_zero_values",
            lambda B, L, dtype: mx.zeros((B, 1, L, 1), dtype=dtype))
        want, widths1 = run(model)
    finally:
        mx.set_default_device(prev)
    assert widths == {0} and widths1 == {1}
    assert len(got) == len(want)
    for x, y in zip(got, want):
        assert x.shape == y.shape and np.array_equal(x, y)


@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_an_apc_round_trip_decodes_as_the_cache_it_stored(tmp_path, tier):
    # The memory store clones the empty value slots and the disk store
    # spills them to its metadata; the restore decodes as the cache it
    # stored, bit for bit. On the CPU, for exact fp32.
    from helpers import apc_disk_restore

    from gmlx._vendor.mlx_vlm import apc
    from gmlx.cache.apc_pooling import install_pooling_apc_support

    install_pooling_apc_support()
    ids = [int(v) for v in np.random.default_rng(8).integers(0, 32, 20)]
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3)
        model = _model()
        cache = model.make_cache()
        mx.eval(model(mx.array([ids[:12]]), cache=cache))
        restored = (apc._clone_prompt_cache_for_apc(cache) if tier == "memory"
                    else apc_disk_restore(tmp_path, cache, ids[:12]))
        got, got_widths = _resume(model, restored, ids[12:])
        want, widths = _resume(model, cache, ids[12:])
    finally:
        mx.set_default_device(prev)
    assert widths == {0} and got_widths == {0} and len(got) == len(want)
    for x, y in zip(got, want):
        assert x.shape == y.shape and np.array_equal(x, y)


@pytest.mark.parametrize("module,qualname", [
    ("collections", "OrderedDict"),
    ("gmlx.models.hy_v4.model", "ModelArgs"),
])
def test_a_disk_shard_naming_another_class_is_a_miss(tmp_path, module,
                                                      qualname):
    # A shard names the class each entry loads as. One that names a class
    # outside gmlx, or a gmlx class that is not a cache, loads nothing.
    from helpers import apc_disk_restore

    from gmlx.cache.apc_pooling import install_pooling_apc_support

    install_pooling_apc_support()

    def rename(prefix, metadata):
        if metadata.get(f"{prefix}_qualname") == "HyV4KVCache":
            metadata[f"{prefix}_module"] = module
            metadata[f"{prefix}_qualname"] = qualname

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3)
        model = _model()
        cache = model.make_cache()
        mx.eval(model(mx.array([[1, 2, 3, 4, 5]]), cache=cache))
        assert apc_disk_restore(tmp_path / "a", cache, [1, 2, 3, 4, 5])
        assert apc_disk_restore(tmp_path / "b", cache, [1, 2, 3, 4, 5],
                                rename) is None
    finally:
        mx.set_default_device(prev)


def test_a_joined_decode_batch_keeps_each_rows_value_slots_empty():
    # A request joins the running decode batch through each cache's merge
    # and extend, which read the row's value slots; they stay zero wide in
    # the batch. On the CPU.
    import importlib

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3)
        model = _model()
        rows = []
        for p in ([3, 9, 4, 7, 1], [5, 2, 8]):
            c = model.make_cache()
            mx.eval(model(mx.array([p]), cache=c))
            rows.append(c)
        _, widths = _held(ar._extend_cache(rows[0], rows[1]))
    finally:
        mx.set_default_device(prev)
    assert widths == {0}


def test_a_joined_decode_batch_still_decodes_each_row_as_alone(monkeypatch):
    # A guard, which holds with the one-column value slots too: Hy4 merges
    # a request into the running decode batch, and each row decodes as it
    # does alone. On the CPU, for exact fp32.
    import importlib

    from gmlx.models.vlm_text_only import TextOnlyModel
    from gmlx.spec import engine
    from tests.models.test_hy_v4_flash_model import _requests

    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    monkeypatch.delenv("GMLX_DECODE_BATCH", raising=False)
    monkeypatch.setattr(ar.BatchGenerator, "__init__",
                        ar.BatchGenerator.__init__)
    engine._install_apc_manager_stash()
    generation_streams_on_cpu(monkeypatch)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(3)
        lm = TextOnlyModel(_model()).language_model
        a, b = [3, 9, 4, 7, 1], [5, 2, 8]
        (alone_a,), _ = _requests(lm, [a], 8)
        (alone_b,), _ = _requests(lm, [b], 8)
        both, widest = _requests(lm, [a, b], 8)
    finally:
        mx.set_default_device(prev)
    assert both == [alone_a, alone_b] and widest == 2


def test_split_cache_handles_every_entry_shape():
    from gmlx._vendor.mlx_lm.models.cache import CacheList, KVCache

    latent, idx = hy_v4_model.split_cache(None)
    assert latent is None and idx is None

    plain = HyV4KVCache()
    assert hy_v4_model.split_cache(plain) == (plain, None)

    a, b = HyV4KVCache(), KVCache()
    assert hy_v4_model.split_cache(CacheList(a, b)) == (a, b)
    assert hy_v4_model.split_cache(CacheList(a)) == (a, None)


def test_admission_prices_every_layer_at_fp16():
    # The reason the verdict has to be honest: serve admission prices from
    # this vector. A dropped stack priced at kv_bits/8 would be admitted
    # against a KV budget four times too small - an under-provision, wrong
    # in the unsafe direction, where the CLI's version of the same mismatch
    # is only a silent no-op.
    policy = resolve_kv_quant_policy(_model().make_cache(), kv_bits=4)
    vec = policy.bytes_per_element_vector()
    assert vec == [FP16_BPE] * _args().num_hidden_layers
    assert sum(vec) == pytest.approx(4 * 0.5 * len(vec))


def test_a_quantizable_stack_still_quantizes():
    # The control. Without it the test above passes on a resolver that
    # dropped everything.
    from gmlx._vendor.mlx_lm.models.cache import KVCache

    policy = resolve_kv_quant_policy([KVCache() for _ in range(4)],
                                     kv_bits=4)
    assert policy.verdict in ("full", "partial")
    assert policy.n_quant > 0


# --- streaming levers --------------------------------------------------------


def test_moe_gate_submodule_is_duck_typed_for_the_streaming_levers():
    # --moe-expert-mass / --moe-miss-shed / --moe-layer-shed and lookahead all
    # find the router through this shape. No per-arch table entry is needed.
    from gmlx.stream.moe_experts import _gate_submodule

    moe = _model().model.layers[1].mlp
    gate = _gate_submodule(moe)
    assert gate is moe.gate
    assert isinstance(gate.top_k, int)

    x = mx.zeros((1, 2, DIM))
    inds, scores = gate(x)
    mx.eval(inds, scores)
    assert inds.shape[-1] == gate.top_k
    assert scores.shape == inds.shape


def test_experts_are_a_switch_glu_so_they_stream():
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

    from gmlx.stream.prefetch import _EXPS_RE

    moe = _model().model.layers[1].mlp
    assert isinstance(moe.switch_mlp, SwitchGLU)
    # The wire names the streaming tier matches on.
    for name in ("blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight",
                 "blk.1.ffn_down_exps.weight"):
        assert _EXPS_RE.match(name), name


def test_streaming_prefill_step_is_narrowed_for_hy_v4():
    # 4 fp32 residual streams at hidden 6144 make an 8192-token chunk cost
    # ~805 MB per iHC tensor, several per layer.
    from gmlx.load.loader import (
        _STREAMING_PREFILL_STEP,
        _STREAMING_PREFILL_STEP_BY_MODEL_TYPE,
    )

    assert _STREAMING_PREFILL_STEP_BY_MODEL_TYPE["hy_v4"] < _STREAMING_PREFILL_STEP


def test_prefill_step_resolves_from_the_model_type(monkeypatch):
    from gmlx.load import loader
    from gmlx.stream import expert_streaming

    monkeypatch.setattr(expert_streaming, "moe_streaming_active", lambda _m: True)
    model = _model()
    step, defaulted = expert_streaming._resolve_prefill_step(model, None)
    assert defaulted is True
    assert step == loader._STREAMING_PREFILL_STEP_BY_MODEL_TYPE["hy_v4"]
    # An explicit request always wins.
    assert expert_streaming._resolve_prefill_step(model, 1024) == (1024, False)


# --- forward integrity -------------------------------------------------------


def test_prefill_then_decode_stays_finite_past_the_selection_boundary():
    model = _model(index_topk=4)
    cache = model.make_cache()
    ids = mx.array(np.arange(6).reshape(1, 6))
    out = model(ids, cache=cache)
    mx.eval(out)
    assert bool(mx.all(mx.isfinite(out)))
    # Decode past index_topk cached keys, where the selection starts to bite.
    for t in range(6):
        out = model(mx.array([[t % 32]]), cache=cache)
        mx.eval(out)
        assert bool(mx.all(mx.isfinite(out))), t
    assert cache[0].caches[0].offset == 12


def test_sparse_and_dense_agree_while_the_selection_is_the_identity(monkeypatch):
    # Below index_topk cached keys the top-k selection covers every key, so
    # the sparse and forced-dense paths must produce identical logits. This
    # is the oracle-free anchor for the selection chain: it isolates a
    # gather/mask bug from a genuine sparsity difference.
    model = _model(index_topk=8)
    ids = mx.array(np.arange(6).reshape(1, 6))

    sparse = np.array(model(ids, cache=model.make_cache()))
    monkeypatch.setenv("GMLX_HY4_SPARSE_DISABLE", "1")
    dense = np.array(model(ids, cache=model.make_cache()))
    assert np.allclose(sparse, dense, atol=1e-5), np.abs(sparse - dense).max()


def test_sparse_disable_changes_logits_once_the_selection_bites():
    # The complement of the test above: with more keys than index_topk the
    # two paths must differ, or GMLX_HY4_SPARSE_DISABLE proves nothing.
    import os

    model = _model(index_topk=3)
    ids = mx.array(np.arange(12).reshape(1, 12))
    sparse = np.array(model(ids, cache=model.make_cache()))
    os.environ["GMLX_HY4_SPARSE_DISABLE"] = "1"
    try:
        dense = np.array(model(ids, cache=model.make_cache()))
    finally:
        del os.environ["GMLX_HY4_SPARSE_DISABLE"]
    assert not np.allclose(sparse, dense)


def test_no_cache_forward_matches_the_cached_one():
    model = _model()
    ids = mx.array(np.arange(6).reshape(1, 6))
    cached = np.array(model(ids, cache=model.make_cache()))
    plain = np.array(model(ids))
    assert np.allclose(cached, plain, atol=1e-5)


def test_residual_streams_start_as_exact_copies():
    # hc_mult copies of the embedding, no scaling and no one-hot seeding: a
    # scaled or zeroed stream is a silent depth-only failure.
    model = _model()
    h = model.model.embed_tokens(mx.array([[1, 2]]))
    broadcast = mx.broadcast_to(
        h[:, :, None, :], (1, 2, model.args.hc_mult, DIM))
    mx.eval(h, broadcast)
    for i in range(model.args.hc_mult):
        assert np.array_equal(np.array(broadcast)[:, :, i], np.array(h))


def test_sanitize_drops_tensors_past_the_trunk():
    model = _model()
    n = model.args.num_hidden_layers
    weights = {
        "model.layers.0.self_attn.q_a_proj.weight": mx.zeros((1,)),
        f"model.layers.{n}.self_attn.q_a_proj.weight": mx.zeros((1,)),
        "model.hc_head.fn": mx.zeros((1,)),
    }
    kept = model.sanitize(weights)
    assert set(kept) == {"model.layers.0.self_attn.q_a_proj.weight",
                         "model.hc_head.fn"}


def test_mlx_lm_loader_resolves_hy_v4_to_the_gmlx_module():
    import sys

    from gmlx._vendor.mlx_lm.utils import _get_classes

    Model_cls, Args_cls = _get_classes({"model_type": "hy_v4"})
    assert Model_cls is Model
    assert Args_cls is ModelArgs
    assert "gmlx._vendor.mlx_lm.models.hy_v4" not in sys.modules


def test_short_prompts_and_verify_blocks_keep_the_decode_expert_route():
    """An 8-row verify block at 8 experts a token is 64 (row, expert)
    pairs, where other models' expert kernels start sorting by expert.
    HY4 keeps the decode kernels up to the segment GEMM's floor of 1.75
    pairs an expert, the first width at which the sorted route is faster
    on its routed codecs."""
    moe = hy_v4_model.HyV4MoE(_args(n_routed_experts=256, num_experts_per_tok=8))
    cut = moe.switch_mlp._kq_fused_pairs
    assert cut > 8 * 8
    assert 4 * cut >= 7 * 256 > 4 * (cut - 1)


# Hy4's attention and indexer widths, which kq's kernels take.
HY4_WIDTHS = dict(num_attention_heads=64, kv_lora_rank=512,
                  qk_rope_head_dim=64, index_n_heads=32, index_head_dim=128,
                  index_topk=2048)


def test_hy4_prefill_on_kq_prices_the_indexer_scores_and_keeps_a_wide_chunk(
        monkeypatch):
    """On kq's kernels a Hy4 prefill chunk holds the indexer's one score per
    query and key and no attention scores, so the decay keeps a 4096-row
    chunk at 32k keys, where the dense model at 64 heads halves it. Off
    either kernel the dense model stands."""
    from types import SimpleNamespace

    import gmlx.gen.prefill_decay as pd
    import gmlx.models.hy_v4 as hy
    from gmlx.models.hy_v4 import idx_kernels

    for k in ("GMLX_HY4_IDX_KERNEL", "GMLX_HY4_SPARSE_KQ",
              "GMLX_PREFILL_SCORE_PROFILE", "GMLX_PREFILL_MIN_STEP"):
        monkeypatch.delenv(k, raising=False)
    if not (idx_kernels.chunk_route(32, 128, 2048)
            and hy_v4_model.sparse_kq_ready(512, 64)):
        pytest.skip("kq's Hy4 prefill kernels are unavailable on this device")
    model = SimpleNamespace(model_type="hy_v4",
                            args=SimpleNamespace(**HY4_WIDTHS))
    cache = [hy_v4_model.HyV4KVCache()]
    profile = pd.resolve_score_profile(model, cache)
    assert profile == hy.SCORE_PROFILE
    cap = 12.93e9
    assert pd.decayed_step(4096, 32768, 64, cap=cap, profile=profile) == 4096
    assert pd.decayed_step(4096, 32768, 64, cap=cap) == 2048
    for env in ("GMLX_HY4_IDX_KERNEL", "GMLX_HY4_SPARSE_KQ"):
        monkeypatch.setenv(env, "0")
        assert pd.resolve_score_profile(model, cache) is None
        monkeypatch.delenv(env)
