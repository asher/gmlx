"""For every registered family and every legal cut, a split forward equals
the unsplit one bit for bit, caches included, on tiny models with random
weights. Each segment runs on its own pruned copy of the model, and the
hidden state crosses the wire codec at every cut, as it does between two
Macs."""
from __future__ import annotations

import pytest

import mlx.core as mx
from mlx.utils import tree_flatten

from helpers import _real_apple_gpu
from gmlx.cache import kv_cache
from gmlx.cluster import contract, protocol
from gmlx.cluster.cache import RemoteSegmentCache
from gmlx.cluster.contract import PrunedLayer, PrunedModule
from gmlx.cluster.hop import carry_problem, carry_ranges
from gmlx.cluster.segment import Segment
from tiny_families import CONFIGS, GEMMA4_SHAPES, WIDE, build, copy

PROMPT = [[5, 9, 30, 41, 7, 60, 12], [3, 8, 22, 17, 50, 2, 33]]
DECODE = [[[11], [19]], [[40], [6]]]
LEFT_PAD = [2, 0]


def _wire(h, carry, roles):
    """The hidden state and the carry through the frame codec, as a
    FORWARD carries them."""
    tensors = [protocol.Tensor.from_mx(h, protocol.ROLE_HIDDEN)]
    tensors += [protocol.Tensor.from_mx(carry[r], protocol.ROLE_CARRY + i)
                for i, r in enumerate(roles) if r in carry]
    assert set(carry) <= set(roles)
    frame = protocol.Frame(op=protocol.Op.FORWARD, tensors=tensors)
    got = protocol.decode(protocol.to_bytes(frame)).tensors
    return got[0].to_mx(), {roles[t.role - protocol.ROLE_CARRY]: t.to_mx() for t in got[1:]}


def _check_back(adapter, head, h, back, roles):
    """Each carry ``back`` holds passes the coordinator's check of an
    honest reply: an integer one has a declared range and is inside it."""
    rows, cols = (int(h.shape[0]), int(h.shape[1])) if h.ndim > 1 else (1, 0)
    keys = len(PROMPT[0]) + len(DECODE)
    ranges = carry_ranges(adapter, head, rows=rows, cols=cols, keys=keys, batch=rows > 1)
    for role, v in back.items():
        assert role in roles, role
        t = protocol.Tensor.from_mx(v, protocol.ROLE_CARRY)
        why = carry_problem(role, t, ranges.get(role))
        assert why is None, why


def _install(adapter, owners, bounds):
    """Swap the coordinator's trunk for one that runs ``begin``, each
    segment on its own owner's trunk with the hidden state and the carry
    for its range crossing the codec, then ``end``, as the coordinator
    runs them. ``begin`` sees the cache list the coordinator holds: its own
    segment's caches and a stand-in for each later segment. The model's
    own ``__call__`` runs the head."""
    head = adapter.trunk_of(owners[0])
    base = type(head)
    roles = adapter.spec(head).carry_roles
    # Where each segment's caches sit in the cache list: a family whose
    # list skips the layers that hold none counts only the others.
    at = [adapter.cache_count(head, 0, b) for b in (0, *(e for _, e in bounds))]

    def __call__(self, *args, **kwargs):
        inputs, cache, kw = adapter.bind(self, args, kwargs)
        held = None if cache is None else [*cache[:at[1]],
                                           *(RemoteSegmentCache() for _ in bounds[1:])]
        h, carry = adapter.begin(self, inputs, held, kw)
        for j, (owner, (s, e)) in enumerate(zip(owners, bounds)):
            trunk = adapter.trunk_of(owner)
            seg = None if cache is None else cache[at[j]:at[j + 1]]
            given = adapter.carry_for(self, carry, s, e)
            if s:
                h, given = _wire(h, given, roles)
                sent = h.shape
            aux = adapter.local_aux(trunk, h, seg, s, e, given)
            h, back = adapter.layers(trunk, h, seg, s, e, aux, given)
            mx.eval(h)
            if s:
                # Hop.run takes only a reply of the shape it sent, and an
                # integer carry only inside the range its role declares.
                assert h.shape == sent, (h.shape, sent)
                _check_back(adapter, self, h, back, roles)
                h, back = _wire(h, back, roles)
            carry = adapter.merge_carry(self, carry, back, s, e)
        return adapter.end(self, h, carry, kw)

    head.__class__ = type(base.__name__, (base,), {"__call__": __call__})


def _to_batch(c, left_pad=LEFT_PAD):
    """The batch cache the engine makes for ``c`` (``_make_cache``). The
    engine never batches a MiniMax sparse-attention cache (its to_batch
    refuses), so the B=2 run of that family takes plain batch caches and
    the dense attention they fall back to; B=1 runs the sparse path. A
    recurrent cache takes the padding in place."""
    if isinstance(c, kv_cache.CacheList):
        return kv_cache.CacheList(*(_to_batch(x, left_pad) for x in c.caches))
    if isinstance(c, kv_cache.ArraysCache):
        c.left_padding = mx.array(left_pad)
        return c
    if isinstance(c, kv_cache.RotatingKVCache):
        return kv_cache.BatchRotatingKVCache(c.max_size, left_pad)
    assert isinstance(c, kv_cache.KVCache)
    return kv_cache.BatchKVCache(left_pad)


def _drive(model, caches, batch: bool):
    rows = slice(None) if batch else slice(0, 1)
    out = [model(mx.array(PROMPT)[rows], cache=caches)]
    mx.eval(out, [c.state for c in caches])
    for step in DECODE:
        out.append(model(mx.array(step)[rows], cache=caches))
        mx.eval(out[-1], [c.state for c in caches])
    return out


def _same_caches(a, b):
    assert [type(c) for c in a] == [type(c) for c in b]
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.meta_state == y.meta_state, f"layer {i} meta"
        xs, ys = tree_flatten(x.state), tree_flatten(y.state)
        assert [k for k, _ in xs] == [k for k, _ in ys]
        for (k, u), (_, v) in zip(xs, ys):
            if u is None or v is None:      # a cache that holds nothing yet
                assert u is None and v is None, f"layer {i} state {k}"
                continue
            assert u.dtype == v.dtype and mx.array_equal(u, v), f"layer {i} state {k}"


def _plans(spec):
    """Every legal single cut, and the first and last legal cut together."""
    plans = [(c,) for c in spec.cuts]
    if len(spec.cuts) > 1:
        plans.append((spec.cuts[0], spec.cuts[-1]))
    return plans


def test_every_tiny_config_is_a_registered_family():
    assert set(CONFIGS) == set(contract.registered())


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_split_forward_equals_unsplit(model_type, batch):
    ref = build(model_type)
    adapter = contract.adapter_for(model_type)
    adapter.check(ref)
    spec = adapter.spec(adapter.trunk_of(ref))
    assert spec.cuts
    for cuts in _plans(spec):
        _check_split(ref, adapter, model_type, cuts, spec.n_layers, batch)


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
def test_a_hy_v4_flash_split_whose_last_ffn_output_is_not_the_stream_type_equals_unsplit(
        batch):
    """A bfloat16 model whose FFNs and their norms are float32 (the expert
    matmuls run on the CPU too): the last segment sends back
    ``head_ops``, which passes the honest reply's check, and the split
    equals the whole model."""
    mt = "hy_v4_flash"
    ref = build(mt)
    ref.set_dtype(mx.bfloat16)
    ref.load_weights([(k, v.astype(mx.float32) if ".mlp." in k or "ffn_post_norm" in k
                       else v) for k, v in tree_flatten(ref.parameters())])
    mx.eval(ref.parameters())
    adapter = contract.adapter_for(mt)
    sent = []
    layers = type(adapter).layers

    def spy(self, *a, **kw):
        h, back = layers(self, *a, **kw)
        sent.append("head_ops" in back)
        return h, back
    spec = adapter.spec(adapter.trunk_of(ref))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(adapter), "layers", spy)
        for cuts in _plans(spec):
            _check_split(ref, adapter, mt, cuts, spec.n_layers, batch)
    assert any(sent)


def _segments(ref, adapter, model_type, cuts, n):
    bounds = list(zip((0,) + cuts, cuts + (n,)))
    owners = []
    for s, e in bounds:
        owner = copy(ref, model_type)
        adapter.prune(owner, Segment(s, e, n))
        owners.append(owner)
    caches = [c for owner, (s, e) in zip(owners, bounds)
              for c in adapter.make_cache(owner, s, e)]
    return owners, bounds, caches


@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_split_forward_without_caches_equals_unsplit(model_type):
    """A forward with no caches, as a scoring pass runs one."""
    ref = build(model_type)
    adapter = contract.adapter_for(model_type)
    spec = adapter.spec(adapter.trunk_of(ref))
    want = copy(ref, model_type)(mx.array(PROMPT))
    for cuts in _plans(spec):
        owners, bounds, _ = _segments(ref, adapter, model_type, cuts, spec.n_layers)
        _install(adapter, owners, bounds)
        got = owners[0](mx.array(PROMPT))
        assert got.dtype == want.dtype and mx.array_equal(got, want), f"cuts {cuts}"


def _check_split(ref, adapter, model_type, cuts, n, batch):
    base = copy(ref, model_type)
    want_caches = kv_cache.make_prompt_cache(base)
    owners, bounds, got_caches = _segments(ref, adapter, model_type, cuts, n)
    _same_caches(want_caches, got_caches)
    # The engine never makes batch caches of a wide family: it prefills
    # one row at a time and merges. Two rows of one length run on the
    # model's own caches.
    if batch and model_type not in WIDE:
        want_caches = [_to_batch(c) for c in want_caches]
        got_caches = [_to_batch(c) for c in got_caches]
    elif batch and model_type == "nemochonk":
        from gmlx.models.nemochonk.cache import BatchNemochonkAttnCache, NemochonkAttnCache

        want_caches = [
            BatchNemochonkAttnCache([NemochonkAttnCache(), NemochonkAttnCache()])
            if isinstance(c, NemochonkAttnCache) else c
            for c in want_caches
        ]
        got_caches = [
            BatchNemochonkAttnCache([NemochonkAttnCache(), NemochonkAttnCache()])
            if isinstance(c, NemochonkAttnCache) else c
            for c in got_caches
        ]

    want = _drive(base, want_caches, batch)
    _install(adapter, owners, bounds)
    got = _drive(owners[0], got_caches, batch)
    for step, (u, v) in enumerate(zip(want, got)):
        assert u.dtype == v.dtype and mx.array_equal(u, v), f"cuts {cuts} step {step} logits"
    _same_caches(want_caches, got_caches)


def test_minimax_m3_runs_sparse_attention_on_both_sides(monkeypatch):
    """The tiny config takes the sparse prefill and decode, so the split is
    held to them, not to the dense form."""
    from gmlx.models import minimax_m3

    calls = []
    for name in ("_msa_prefill", "_msa_decode"):
        real = getattr(minimax_m3.MiniMaxM3Attention, name)

        def spy(self, *a, _real=real, _name=name, **kw):
            calls.append(_name)
            return _real(self, *a, **kw)
        monkeypatch.setattr(minimax_m3.MiniMaxM3Attention, name, spy)
    ref = build("minimax_m3")
    adapter = contract.adapter_for("minimax_m3")
    spec = adapter.spec(adapter.trunk_of(ref))
    _check_split(ref, adapter, "minimax_m3", (spec.cuts[0],), spec.n_layers, False)
    # Two sparse layers, each run unsplit and split: a prefill and two decodes.
    assert calls.count("_msa_prefill") == 4 and calls.count("_msa_decode") == 8


def test_ministral3_takes_the_scale_offset_from_a_cache_of_layer_0s_kind():
    """In a right-padded batch prefill a sliding cache rolls a row's padding
    out of its window at the next chunk, so its offset falls behind a full
    cache's until finalize. The trunk reads layer 0's cache, a sliding one;
    the segment after cut 1 starts on full layers and must read its
    sliding layer's cache. The third chunk's scale shows which it read:
    row 1's positions start at 3 or at 4, either side of a step of the
    scale (original_max_position_embeddings 4)."""
    model_type = "ministral3"
    ref = build(model_type)
    adapter = contract.adapter_for(model_type)
    n = adapter.spec(adapter.trunk_of(ref)).n_layers
    assert adapter.trunk_of(ref).layer_types[:2] == ["sliding_attention", "full_attention"]
    prompt = mx.array(PROMPT)
    lengths, right = [7, 1], [0, 6]

    def drive(model, caches):
        for c in caches:
            c.prepare(lengths=lengths, right_padding=right)
        out, offsets = [], None
        for a, b in ((0, 2), (2, 4), (4, 7)):
            if a == 4:
                offsets = [c.offset.tolist() for c in caches]
            out.append(model(prompt[:, a:b], cache=caches))
            mx.eval(out, [c.state for c in caches])
        for c in caches:
            c.finalize()
        for step in DECODE:
            out.append(model(mx.array(step), cache=caches))
            mx.eval(out[-1], [c.state for c in caches])
        return out, offsets

    base = copy(ref, model_type)
    want, _ = drive(base, [_to_batch(c, [0, 0]) for c in kv_cache.make_prompt_cache(base)])
    owners, bounds, caches = _segments(ref, adapter, model_type, (1,), n)
    _install(adapter, owners, bounds)
    got, offsets = drive(owners[0], [_to_batch(c, [0, 0]) for c in caches])
    # Before the third chunk: sliding layers 0 and 3 at row 1's length plus
    # the chunk, full layer 1 counting the padding too.
    assert offsets[0] == offsets[3] == [4, 3] and offsets[1] == [4, 4]
    for step, (u, v) in enumerate(zip(want, got)):
        assert mx.array_equal(u, v), f"step {step} logits"


def test_prune_keeps_only_the_segment():
    """A pruned follower holds its layers and nothing of the head; the
    coordinator keeps the embedding, the norm and the head."""
    ref = build("qwen3")
    adapter = contract.adapter_for("qwen3")
    head, tail = copy(ref, "qwen3"), copy(ref, "qwen3")
    adapter.prune(head, Segment(0, 1, 4))
    adapter.prune(tail, Segment(1, 4, 4))
    layers = [type(m) for m in tail.model.layers]
    assert layers[0] is PrunedLayer and PrunedLayer not in layers[1:]
    assert isinstance(tail.model.embed_tokens, PrunedModule)
    assert isinstance(tail.model.norm, PrunedModule) and isinstance(tail.lm_head, PrunedModule)
    assert not any(k.startswith(("model.embed_tokens", "model.norm", "lm_head", "model.layers.0."))
                   for k, _ in tree_flatten(tail.parameters()))
    keys = {k for k, _ in tree_flatten(head.parameters())}
    assert "model.embed_tokens.weight" in keys and "lm_head.weight" in keys
    assert not any(k.startswith(("model.layers.1.", "model.layers.3.")) for k in keys)
    whole = {k for k, _ in tree_flatten(ref.parameters())}
    assert keys | {k for k, _ in tree_flatten(tail.parameters())} == whole
    with pytest.raises(RuntimeError, match="layer 0 is held by another node"):
        tail.model.layers[0](mx.zeros((1, 1, 32)))
    with pytest.raises(ValueError, match="outside"):
        adapter.prune(copy(ref, "qwen3"), Segment(2, 9, 9))


def test_prune_unlinks_a_kept_layer_from_the_pruned_layer_after_it():
    """A fused Gemma 4 layer points at the next one for its norm handoff.
    After the prune the coordinator's last layer points at no layer past
    the cut, and the follower's layers still point at each other."""
    from gmlx.load.modules import _link_gemma_layers

    mt = "gemma4_text"
    ref = build(mt)
    adapter = contract.adapter_for(mt)
    head, tail = copy(ref, mt), copy(ref, mt)
    for model in (head, tail):
        for layer in adapter.trunk_of(model).layers:
            object.__setattr__(layer, "_kq_fused_gemma_layer", True)
        _link_gemma_layers(model)
    adapter.prune(head, Segment(0, 2, 6))
    adapter.prune(tail, Segment(2, 6, 6))
    kept, rest = adapter.trunk_of(head).layers, adapter.trunk_of(tail).layers
    assert kept[0].__dict__.get("_kq_next") is kept[1]
    assert "_kq_next" not in kept[1].__dict__
    assert all(rest[i].__dict__.get("_kq_next") is rest[i + 1] for i in (2, 3, 4))


def test_hunyuan_cuts_only_at_a_shared_kv_group():
    adapter = contract.adapter_for("hunyuan")
    spec = adapter.spec(adapter.trunk_of(build("hunyuan")))
    assert spec.cuts == (2,) and spec.n_layers == 4 and spec.min_head_layers == 1


def test_a_cut_lands_on_a_layer_that_holds_a_cache():
    """Nemotron-H's cache list skips its MLP and MoE layers: no segment
    starts on one, so every segment's caches are its own run of the
    list."""
    adapter = contract.adapter_for("nemotron_h")
    trunk = adapter.trunk_of(build("nemotron_h"))
    assert "".join(layer.block_type for layer in trunk.layers) == "M*-EM*"
    assert adapter.spec(trunk).cuts == (1, 4, 5)
    assert [adapter.cache_count(trunk, s, e) for s, e in ((0, 1), (1, 4), (4, 6))] == [1, 1, 2]


def test_the_qwen3_5_vision_trunk_is_refused():
    """The vision path's trunk runs a row at a time through the whole
    trunk; a split runs the text trunk only."""
    from types import SimpleNamespace

    from gmlx.cluster.errors import ClusterRefusal
    from gmlx.models.qwen35.language import Qwen3_5Model
    from gmlx.models.qwen35.moe_language import Qwen3_5MoeModel

    for cls in (Qwen3_5Model, Qwen3_5MoeModel):
        owner = SimpleNamespace(language_model=SimpleNamespace(model=cls.__new__(cls)))
        for model_type in ("qwen3_5", "qwen3_5_moe"):
            with pytest.raises(ClusterRefusal, match="per-row fallback"):
                contract.adapter_for(model_type).check(owner)


def test_an_adapter_refuses_a_trunk_it_was_not_written_for():
    from gmlx.cluster.errors import ClusterRefusal

    with pytest.raises(ClusterRefusal, match="Qwen2Model is not the trunk"):
        contract.adapter_for("qwen3").check(build("qwen2"))


def test_a_split_minimax_m3_refuses_a_caller_mask():
    ref = build("minimax_m3")
    adapter = contract.adapter_for("minimax_m3")
    with pytest.raises(ValueError, match="builds its own mask"):
        adapter.begin(adapter.trunk_of(ref), mx.array([[1, 2]]), None,
                      {"mask": mx.zeros((2, 2)), "input_embeddings": None})


def test_hy_v4_flash_cuts_after_the_layer_that_holds_the_engram_history():
    """The n-gram hash reads a history held on the first engram layer's
    cache, which the coordinator reads at the start of each forward."""
    adapter = contract.adapter_for("hy_v4_flash")
    trunk = adapter.trunk_of(build("hy_v4_flash"))
    assert trunk.args.engram_layer_ids == [1, 3]
    assert adapter.spec(trunk).cuts == (2, 3)


class _ReadAheadTable:
    """Keeps the file-backed table's read-ahead contract on ``table``: one
    held set, which the next rows_by_slot takes or drops. Counts the reads
    that find their rows held, and the slots each read asks for."""

    def __init__(self, table):
        self.table, self.held, self.hits, self.widths = table, None, 0, []
        object.__setattr__(table, "rows_by_slot", self.rows_by_slot)
        object.__setattr__(table, "hold_ahead", self.hold_ahead)

    def rows_by_slot(self, x):
        held, self.held = self.held, None
        if held is not None and held.shape == x.shape and mx.array_equal(held, x).item():
            self.hits += 1
        self.widths.append(x.shape[2])
        every = self.table(x)
        return [every[:, :, s] for s in range(x.shape[2])]

    def hold_ahead(self, x):
        self.held = x


def test_a_split_hy_v4_flash_reads_its_own_table_rows_held_by_the_chunk_before():
    """In a chunked prefill each segment reads its own engram layers' rows,
    which the chunk before held for it, as the whole model reads them."""
    fam = "hy_v4_flash"
    ref = build(fam)
    adapter = contract.adapter_for(fam)
    n = adapter.spec(adapter.trunk_of(ref)).n_layers
    chunks = [[5, 9, 30, 41], [7, 60, 12, 3], [8, 22, 17, 50]]

    def prefill(model, caches):
        out = []
        for i, chunk in enumerate(chunks):
            if i + 1 < len(chunks):
                model.table_rows_ahead(mx.array([chunks[i + 1]]), len(chunk))
            out.append(model(mx.array([chunk]), cache=caches))
            mx.eval(out[-1])
        return out

    whole = copy(ref, fam)
    whole_table = _ReadAheadTable(whole.model.engram_embed)
    want = prefill(whole, kv_cache.make_prompt_cache(whole))
    owners, bounds, caches = _segments(ref, adapter, fam, (2,), n)
    tables = [_ReadAheadTable(owner.model.engram_embed) for owner in owners]
    _install(adapter, owners, bounds)
    got = prefill(owners[0], caches)
    assert all(u.dtype == v.dtype and mx.array_equal(u, v) for u, v in zip(want, got))
    assert (whole_table.hits, whole_table.widths) == (2, [2, 2, 2])
    # Layer 1 reads slot 0 on the coordinator, layer 3 slot 1 after the cut.
    assert [(t.hits, t.widths) for t in tables] == [(2, [1, 1, 1])] * 2


def test_hy_v4_reuses_the_key_picks_of_the_indexer_layer_across_a_cut():
    """Layer 2 has no indexer: at cut 2 its picks come from layer 1 over
    the wire."""
    ref = build("hy_v4")
    adapter = contract.adapter_for("hy_v4")
    trunk = adapter.trunk_of(ref)
    assert [layer.self_attn.indexer is None for layer in trunk.layers] == \
        [False, False, True, False]
    spec = adapter.spec(trunk)
    assert spec.cuts == (1, 2, 3) and spec.carry_roles == ("top_k",)
    assert spec.hidden_rank == 4


@pytest.mark.parametrize("model_type", ["deepseek_v4", "glm5_next"])
def test_a_split_trunk_returns_the_raw_hidden_state_as_the_whole_trunk(model_type):
    ref = build(model_type)
    adapter = contract.adapter_for(model_type)
    spec = adapter.spec(adapter.trunk_of(ref))
    want = adapter.trunk_of(copy(ref, model_type))(mx.array(PROMPT), return_raw_hidden=True)
    owners, bounds, _ = _segments(ref, adapter, model_type, (2,), spec.n_layers)
    _install(adapter, owners, bounds)
    got = adapter.trunk_of(owners[0])(mx.array(PROMPT), return_raw_hidden=True)
    for u, v in zip(want, got):
        assert u.dtype == v.dtype and mx.array_equal(u, v)


@pytest.mark.parametrize("model_type,kw,what", [
    ("deepseek_v4", {"image_spans": [(0, 2)]}, "text only"),
    ("deepseek_v4", {"capture_layers": (1,)}, "captures no layer outputs"),
    ("hy_v4", {"slot_kinds": [0, 0]}, "text only"),
    ("hy_v4_flash", {"slot_kinds": [0, 0]}, "text only"),
    ("glm5_next", {"gdn_sink": []}, "rollback"),
    ("deepseek_v41", {"image_mask": mx.array([[False, True]])}, "text only"),
    ("deepseek_v41", {"capture_layers": (1,)}, "captures no layer outputs"),
])
def test_a_split_wide_trunk_refuses_what_does_not_cross_a_cut(model_type, kw, what):
    ref = build(model_type)
    adapter = contract.adapter_for(model_type)
    trunk = adapter.trunk_of(ref)
    inputs, cache, bound = adapter.bind(trunk, (mx.array([[1, 2]]),), kw)
    with pytest.raises(ValueError, match=what):
        adapter.begin(trunk, inputs, cache, bound)


def test_gemma4_cuts_where_every_kv_shared_layer_runs_with_its_source():
    """Layers 4 and 5 write no KV: 4 reads layer 3's and 5 layer 2's, in
    the same forward. A cut lands at or before layer 2, so the last
    segment holds both sources and every KV-shared layer, and caches for
    its layers up to 3 only."""
    ref = build("gemma4_text")
    adapter = contract.adapter_for("gemma4_text")
    trunk = adapter.trunk_of(ref)
    assert list(trunk.previous_kvs[4:]) == [3, 2]
    assert adapter.spec(trunk).cuts == (1, 2)
    assert [adapter.cache_count(trunk, s, 6) for s in (1, 2)] == [3, 2]
    assert len(adapter.make_cache(ref, 2, 6)) == 2


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
@pytest.mark.parametrize("shape", sorted(GEMMA4_SHAPES))
def test_a_split_gemma4_of_e2b_or_e4b_shape_runs_as_the_whole_model_at_every_cut(
        monkeypatch, shape, batch):
    """Each segment is given only its own layers' per-layer inputs."""
    mt = "gemma4_text"
    monkeypatch.setitem(CONFIGS, mt, {**CONFIGS[mt], **GEMMA4_SHAPES[shape]})
    ref = build(mt)
    adapter = contract.adapter_for(mt)
    spec = adapter.spec(adapter.trunk_of(ref))
    assert spec.cuts == tuple(range(1, 14 if shape == "e2b" else 23))
    for cuts in [*_plans(spec), (4, 9)]:
        _check_split(ref, adapter, mt, cuts, spec.n_layers, batch)


@pytest.mark.parametrize("kw,what", [
    ({"mask": mx.zeros((2, 2))}, "builds its own masks"),
    ({"mm_token_type_ids": mx.zeros((1, 2), mx.int32)}, "text only"),
    ({"hidden_sink": []}, "captures no hidden states"),
    ({"shared_kv_sink": {}}, "captures no hidden states"),
    ({"skip_final_norm": True}, "captures no hidden states"),
    ({"logits_to_keep": 1}, "keep_last only"),
])
def test_a_split_gemma4_trunk_refuses_what_does_not_cross_a_cut(kw, what):
    ref = build("gemma4_text")
    adapter = contract.adapter_for("gemma4_text")
    trunk = adapter.trunk_of(ref)
    inputs, cache, bound = adapter.bind(trunk, (mx.array([[1, 2]]),), kw)
    with pytest.raises(ValueError, match=what):
        adapter.begin(trunk, inputs, cache, bound)


def test_deepseek_v41_cuts_where_every_stream_read_after_the_cut_is_published_after_it():
    """Layers 3 and 5 read the streams of sources 2 and 4, and layer 1
    holds the engram history. On DeepSeek-V4.1 Flash's 40 layers
    (sources 2, 8, 14 and 20, engram layers 1 and 14) the cuts are the
    sources."""
    from types import SimpleNamespace

    adapter = contract.adapter_for("deepseek_v41")
    spec = adapter.spec(adapter.trunk_of(build("deepseek_v41")))
    assert spec.cuts == (2, 4)
    assert spec.carry_roles == ("input_ids", "pre_mix", "engram_ids", "engram_mask") and spec.hidden_rank == 4
    sources = [2, 8, 14, 20]
    args = SimpleNamespace(engram_layer_ids=[1, 14], kv_source_layers=sources,
                           index_key_layers=sources, index_source_layers=sources,
                           candidate_source_layer=20,
                           compress_ratios=[0, 0] + [2] * 18 + [1] * 20)
    released = SimpleNamespace(args=args, layers=[None] * 40)
    assert adapter.spec(released).cuts == (2, 8, 14, 20)


def test_deepseek_v41_counts_index_keys_only_where_a_source_publishes_them():
    """A kv source publishes index keys from its own indexer. Layer 3 is
    listed as an index-key layer but publishes nothing, so layer 4's
    indexer reads layer 2's keys and cut 3 is refused."""
    from types import SimpleNamespace

    adapter = contract.adapter_for("deepseek_v41")
    args = SimpleNamespace(engram_layer_ids=[1], kv_source_layers=[2, 4],
                           index_key_layers=[2, 3], index_source_layers=[2, 4],
                           candidate_source_layer=None,
                           compress_ratios=[0, 0, 2, 0, 2, 2])
    assert adapter.spec(SimpleNamespace(args=args, layers=[None] * 6)).cuts == (2,)


# Layouts where a layer after a cut reads the carried ids: hash routing on
# layers 0-2 reads the token ids after cut 2, an engram layer on cut 4 its
# row ids, and engram layers on both sides of cut 2 one shared table.
V41_LAYOUTS = {"hash3": dict(num_hash_layers=3), "engram_on_cut": dict(engram_layer_ids=[1, 4]),
               "shared_table": dict(engram_shared_table=True, engram_table_rows=[42])}


@pytest.mark.parametrize("batch", [False, True], ids=["b1", "b2"])
@pytest.mark.parametrize("layout", sorted(V41_LAYOUTS))
def test_a_split_deepseek_v41_carries_the_ids_a_later_layer_reads(monkeypatch, layout, batch):
    mt = "deepseek_v41"
    monkeypatch.setitem(CONFIGS, mt, {**CONFIGS[mt], **V41_LAYOUTS[layout]})
    ref = build(mt)
    adapter = contract.adapter_for(mt)
    spec = adapter.spec(adapter.trunk_of(ref))
    assert spec.cuts == (2, 4)
    for cuts in _plans(spec):
        _check_split(ref, adapter, mt, cuts, spec.n_layers, batch)


_GPU = _real_apple_gpu()


@pytest.mark.parametrize("served", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        not _GPU, reason="bfloat16 expert matmuls run only on the GPU")),
], ids=["float32", "bfloat16"])
def test_a_deepseek_v41_split_prefill_runs_every_row_as_the_unarmed_whole(served):
    """An armed prompt end runs fewer rows in the layers after the last
    source. A split disarms it and runs every row, so its prefill, caches
    and next step equal the unarmed whole's, in float32 and in the served
    bfloat16 with the model's float32 pins. The armed whole's narrower
    matmuls round apart from both."""
    mt = "deepseek_v41"
    ref = build(mt)
    if served:
        cast = ref.cast_predicate
        ref.load_weights([(k, v.astype(mx.bfloat16)
                           if cast(k) and mx.issubdtype(v.dtype, mx.floating) else v)
                          for k, v in tree_flatten(ref.parameters())])
    adapter = contract.adapter_for(mt)
    n = adapter.spec(adapter.trunk_of(ref)).n_layers
    prompt = mx.array([[5, 9, 30, 41, 7, 60, 12, 3, 8, 22, 17, 50]])
    whole = copy(ref, mt)
    plain_caches = whole.make_cache()
    plain = whole(prompt, cache=plain_caches)
    armed = whole.make_cache()
    armed[0]._gmlx_prefill_end = prompt.shape[1]
    kept = whole(prompt, cache=armed)
    assert 0 < kept.shape[1] < prompt.shape[1]
    owners, bounds, got_caches = _segments(ref, adapter, mt, (2,), n)
    got_caches[0]._gmlx_prefill_end = prompt.shape[1]
    _install(adapter, owners, bounds)
    got = owners[0](prompt, cache=got_caches)
    assert got_caches[0]._gmlx_prefill_end is None
    assert got.dtype == plain.dtype and mx.array_equal(got, plain)
    mx.eval([c.state for c in plain_caches], [c.state for c in got_caches])
    _same_caches(plain_caches, got_caches)
    step = mx.array([[11]])
    assert mx.array_equal(owners[0](step, cache=got_caches), whole(step, cache=plain_caches))


def test_a_hy_v4_flash_cut_lands_after_a_full_layer():
    """The coordinator stamps a decode batch's row positions from its own
    full layers. With layers 0 and 1 sliding, cut 2 would leave it none,
    so the first cut is 3."""
    mt = "hy_v4_flash"
    cfg = {**CONFIGS[mt], "sliding_window_pattern": [True, True, False, True],
           "index_types": [False, False, True, False], "num_attention_heads": [4, 4, 2, 4]}
    from gmlx.load.loader import build_model

    model, _ = build_model(cfg)
    adapter = contract.adapter_for(mt)
    assert adapter.spec(adapter.trunk_of(model)).cuts == (3,)


def test_a_split_hy_v4_flash_ends_on_the_heads_kernel_where_the_whole_model_does(
        monkeypatch):
    """Where the iHC kernels apply, the whole trunk runs its last expand,
    the head's mix and the final norm in one dispatch, whose norm rounds
    as the collapse kernel's. A split's end takes that collapse kernel on
    the streams the last segment returns; with the head kernel off, the
    ops."""
    from gmlx.models.hy_v4 import ihc_kernels

    mt = "hy_v4_flash"
    trunk = contract.adapter_for(mt).trunk_of(build(mt))
    trunk.eval()
    calls = []

    def front_collapse(x, fn_t, scale, base, w, hc_eps, norm_eps, magnitude):
        calls.append((fn_t.shape, w is trunk.norm.weight, magnitude))
        return mx.zeros(x.shape[:2] + x.shape[3:], x.dtype), None
    monkeypatch.setattr(ihc_kernels, "eligible", lambda *a, **k: True)
    monkeypatch.setattr(ihc_kernels, "front_collapse", front_collapse)
    h = mx.ones((1, 2, 4, 32), mx.float32)
    adapter = contract.adapter_for(mt)
    out = adapter.end(trunk, h, {}, {})
    hc = trunk.args.hc_mult
    assert calls == [((hc * 32, 2 * hc), True, 1.0)] and not mx.any(out).item()
    monkeypatch.setenv("GMLX_HY4_HEAD_KERNEL", "0")
    assert mx.array_equal(adapter.end(trunk, h, {}, {}), trunk.norm(trunk.hc_head(h)))
    assert len(calls) == 1


def test_a_split_hy_v4_flash_ends_on_the_ops_where_the_last_ffn_is_not_the_stream_type(
        monkeypatch):
    """expand_head takes the ops where the last FFN's output is not the
    stream type, though the streams and the final norm match. The last
    segment says so (head_ops) and the split's end takes the ops too, not
    the head's kernel on the streams."""
    from gmlx.models.hy_v4 import ihc_kernels

    mt = "hy_v4_flash"
    # Dense layers only: the CPU gathers experts in float32 alone.
    monkeypatch.setitem(CONFIGS, mt, {**CONFIGS[mt], "first_k_dense_replace": 99})
    adapter = contract.adapter_for(mt)
    trunk = adapter.trunk_of(build(mt))
    trunk.set_dtype(mx.bfloat16)
    trunk.eval()
    spec = adapter.spec(trunk)
    start, n = spec.cuts[-1], spec.n_layers
    h = mx.random.normal((1, 2, trunk.args.hc_mult, trunk.args.hidden_size)).astype(mx.bfloat16)
    # The last FFN in the stream type: nothing back.
    assert adapter.layers(trunk, h, None, start, n, None, {})[1] == {}
    trunk.layers[-1].ffn_post_norm.weight = trunk.layers[-1].ffn_post_norm.weight.astype(
        mx.float32)
    out, back = adapter.layers(trunk, h, None, start, n, None, {})
    assert set(back) == {"head_ops"} and out.dtype == mx.bfloat16
    assert adapter.merge_carry(trunk, {}, back, start, n) == back
    # Not the last segment: nothing back.
    assert adapter.layers(trunk, h, None, 0, start, None, {})[1] == {}

    def front_collapse(*a, **k):
        raise AssertionError("the head's kernel where expand_head takes the ops")
    monkeypatch.setattr(ihc_kernels, "eligible", lambda *a, **k: True)
    monkeypatch.setattr(ihc_kernels, "front_collapse", front_collapse)
    assert mx.array_equal(adapter.end(trunk, out, back, {}), trunk.norm(trunk.hc_head(out)))


def test_a_split_kimi_k3_keeps_the_output_score_on_the_coordinator():
    """Only the coordinator's end mixes with output_res_score: a follower
    neither loads it nor holds it."""
    mt = "kimi_k3"
    adapter = contract.adapter_for(mt)
    ref = build(mt)
    spec = adapter.spec(adapter.trunk_of(ref))
    tail = copy(ref, mt)
    adapter.prune(tail, Segment(spec.cuts[0], spec.n_layers, spec.n_layers))
    assert isinstance(adapter.trunk_of(tail).output_res_score, PrunedModule)
    seg = Segment.of(spec, spec.cuts[0], spec.n_layers)
    assert not seg.holds("output_res_score.weight")
    assert Segment.of(spec, 0, spec.cuts[0]).holds("output_res_score.weight")


def test_a_split_deepseek_v41_segment_reads_only_its_own_engram_rows(monkeypatch):
    """Layers 1 and 3 read a shared table. The whole model gathers both
    slots once; each segment gathers its own layer's slot, and the split
    equals the whole model."""
    mt = "deepseek_v41"
    monkeypatch.setitem(CONFIGS, mt, {**CONFIGS[mt], **V41_LAYOUTS["shared_table"]})
    ref = build(mt)
    adapter = contract.adapter_for(mt)
    n = adapter.spec(adapter.trunk_of(ref)).n_layers
    widths: list = []
    cls = type(adapter.trunk_of(ref).engram_embed)
    real = cls.__call__

    def counted(self, x):
        widths.append(x.shape[2])
        return real(self, x)
    monkeypatch.setattr(cls, "__call__", counted)
    whole = copy(ref, mt)
    want = whole(mx.array(PROMPT[:1]), cache=whole.make_cache())
    mx.eval(want)
    assert widths == [2]
    widths.clear()
    owners, bounds, caches = _segments(ref, adapter, mt, (2,), n)
    _install(adapter, owners, bounds)
    got = owners[0](mx.array(PROMPT[:1]), cache=caches)
    mx.eval(got)
    assert widths == [1, 1]
    assert got.dtype == want.dtype and mx.array_equal(got, want)


# Each family's settings that change its forward beyond rounding, as
# (variable, value on the coordinator, value on the follower).
_SETTINGS = [
    ("llama", "GMLX_SPARSE_ATTN", {"GMLX_SPARSE_ATTN": "1"}, {}),
    ("smollm3", "GMLX_SPARSE_K", {"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_K": "512"},
     {"GMLX_SPARSE_ATTN": "1"}),
    ("llama", "GMLX_SPARSE_MIN_S", {"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_MIN_S": "64"},
     {"GMLX_SPARSE_ATTN": "1"}),
    ("gemma4_text", "GMLX_SPARSE_ATTN with gemma4_text in GMLX_SPARSE_ARCHS",
     {"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_ARCHS": "gemma4_text"}, {"GMLX_SPARSE_ATTN": "1"}),
    ("hy_v4", "GMLX_HY4_SPARSE_DISABLE", {"GMLX_HY4_SPARSE_DISABLE": "1"}, {}),
    ("hy_v4_flash", "GMLX_HY4_SPARSE_DISABLE", {}, {"GMLX_HY4_SPARSE_DISABLE": "1"}),
    ("deepseek_v41", "GMLX_DS41_QAT", {"GMLX_DS41_QAT": "0"}, {}),
    ("deepseek_v41", "GMLX_DS41_INDEXER_KV_Q8", {"GMLX_DS41_INDEXER_KV_Q8": "1"}, {}),
    ("minimax_m3", "GMLX_MSA_F32_SCORES", {"GMLX_MSA_F32_SCORES": "1"}, {}),
]
_LEVERS = {"GMLX_SPARSE_ATTN", "GMLX_SPARSE_K", "GMLX_SPARSE_MIN_S", "GMLX_SPARSE_ARCHS",
           "GMLX_HY4_SPARSE_DISABLE", "GMLX_DS41_QAT", "GMLX_DS41_INDEXER_KV_Q8",
           "GMLX_MSA_F32_SCORES"}


def _setenv(monkeypatch, env):
    for k in _LEVERS:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


@pytest.mark.parametrize("model_type,name,theirs,mine", _SETTINGS,
                         ids=[f"{m}-{n.split()[0]}" for m, n, _, _ in _SETTINGS])
def test_a_follower_whose_value_changing_setting_differs_refuses_the_load(
        monkeypatch, model_type, name, theirs, mine):
    """The coordinator's LOAD carries its settings; a follower started with
    another value refuses it, naming the variable. Alike, it loads."""
    from gmlx.cluster.host import SegmentOpError, _check_settings
    from gmlx.upstream import sparse_sdpa

    monkeypatch.setattr(sparse_sdpa, "_installed", False)
    adapter = contract.adapter_for(model_type)
    _setenv(monkeypatch, theirs)
    sent = adapter.settings()
    _setenv(monkeypatch, mine)
    with pytest.raises(SegmentOpError, match=f"^{name} is "):
        _check_settings(sent, model_type)
    _check_settings(adapter.settings(), model_type)
    _setenv(monkeypatch, theirs)
    _check_settings(sent, model_type)


def test_the_sparse_attention_budget_counts_only_while_the_route_is_on(monkeypatch):
    """Two Macs with the route off load alike whatever budget each names,
    as does a LOAD that names no setting, and a llama load that installed
    the route in this process runs it."""
    from gmlx.upstream import sparse_sdpa

    monkeypatch.setattr(sparse_sdpa, "_installed", False)
    adapter = contract.adapter_for("llama")
    _setenv(monkeypatch, {"GMLX_SPARSE_K": "512"})
    assert adapter.settings() == {}
    monkeypatch.setattr(sparse_sdpa, "_installed", True)
    assert adapter.settings()["GMLX_SPARSE_ATTN"] == "1"
    # The budget is read at each call, outside the build's env window.
    assert adapter.settings({"GMLX_SPARSE_K": "256"})["GMLX_SPARSE_K"] == "512"


# A flag each family's model reads at each call, from os.environ, as
# (model type, the window's value, the setting the process runs).
_CALL_TIME = [
    ("llama", {"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_K": "256", "GMLX_SPARSE_MIN_S": "64"},
     {"GMLX_SPARSE_ATTN": "1", "GMLX_SPARSE_K": "2048", "GMLX_SPARSE_MIN_S": "8192"}),
    ("hy_v4", {"GMLX_HY4_SPARSE_DISABLE": "1"}, {}),
    ("hy_v4_flash", {"GMLX_HY4_SPARSE_DISABLE": "1"}, {}),
    ("deepseek_v41", {"GMLX_DS41_QAT": "0"}, {}),
    ("minimax_m3", {"GMLX_MSA_F32_SCORES": "1"}, {}),
]


@pytest.mark.parametrize("model_type,window,want", _CALL_TIME,
                         ids=[m for m, _, _ in _CALL_TIME])
def test_a_call_time_flag_set_only_in_the_models_env_window_reports_the_process_value(
        monkeypatch, model_type, window, want):
    """The model reads these at each call, outside the build's env window,
    so the LOAD carries what this process runs: a build-time flag, as
    GMLX_SPARSE_ATTN, still comes from the window."""
    from gmlx.upstream import sparse_sdpa

    monkeypatch.setattr(sparse_sdpa, "_installed", False)
    _setenv(monkeypatch, {})
    assert contract.adapter_for(model_type).settings(window) == want


def test_glm5_next_carries_its_sparse_attention_switch(monkeypatch):
    """GMLX_GLM5_SPARSE_DISABLE is read once at import, in each process."""
    from gmlx.models.glm5_next import model as glm5

    adapter = contract.adapter_for("glm5_next")
    monkeypatch.setattr(glm5, "_SPARSE_DISABLE", True)
    assert adapter.settings() == {"GMLX_GLM5_SPARSE_DISABLE": "1"}
    monkeypatch.setattr(glm5, "_SPARSE_DISABLE", False)
    assert adapter.settings() == {}


def test_a_mac_at_the_defaults_sends_no_setting_but_kimi_k3s(monkeypatch):
    """A LOAD from a coordinator at the defaults matches a follower at the
    defaults, a build that sends no settings included."""
    from gmlx.models.glm5_next import model as glm5
    from gmlx.upstream import sparse_sdpa

    monkeypatch.setattr(sparse_sdpa, "_installed", False)
    monkeypatch.setattr(glm5, "_SPARSE_DISABLE", False)
    _setenv(monkeypatch, {})
    sent = {mt: a.settings() for mt, a in contract.registered().items() if a.settings()}
    assert list(sent) == ["kimi_k3"]


def test_a_planned_chunk_with_no_prefill_step_is_priced_on_its_own_tokens():
    """A batch with no prefill step size plans no tokens past its own, as
    plan_rows_ahead reads None: the price is the chunk's, not an error."""
    wire = contract.HopWire(out_planned=3)
    assert wire.sent_planned(5, None) == 15 and wire.sent_planned(5, 8) == 24


def test_a_split_nemochonk_keeps_hc_head_read_on_the_coordinator():
    """Only the coordinator holds hc_head_read.weight, and hop_wire prices
    the 3-stream residual in float32 regardless of activation dtype."""
    mt = "nemochonk"
    adapter = contract.adapter_for(mt)
    ref = build(mt)
    spec = adapter.spec(adapter.trunk_of(ref))
    assert spec.cuts == (1, 2, 3)
    assert spec.hidden_rank == 4
    assert adapter.hidden_dims(ref) == (32, 3)
    assert adapter.hop_wire(ref, 2).each == 32 * 3 * 4
    tail = copy(ref, mt)
    adapter.prune(tail, Segment(spec.cuts[0], spec.n_layers, spec.n_layers))
    assert isinstance(adapter.trunk_of(tail).hc_head_read, PrunedModule)
    seg = Segment.of(spec, spec.cuts[0], spec.n_layers)
    assert not seg.holds("hc_head_read.weight")
    assert Segment.of(spec, 0, spec.cuts[0]).holds("hc_head_read.weight")


def test_a_split_nemochonk_refuses_unsupported_kwargs_and_bad_carry():
    """Unsupported trunk kwargs raise ValueError in begin; malformed
    act_dtype carry or non-float32 stream tensors raise ClusterProtocolError."""
    from gmlx.cluster.errors import ClusterProtocolError

    mt = "nemochonk"
    adapter = contract.adapter_for(mt)
    ref = build(mt)
    trunk = adapter.trunk_of(ref)
    ids = mx.array([[1, 2]])
    for kw, msg in [
        ({"ssm_verify_sink": []}, "recurrent verify"),
        ({"capture_layers": (0,)}, "captures no layer outputs"),
        ({"tree_parents": mx.array([-1, 0], mx.int32)}, "tree verify"),
        ({"tree_anc_mask": mx.ones((1, 1, 2, 2), mx.bool_)}, "tree verify"),
        ({"capture_tap_mode": "bogus"}, "unsupported capture_tap_mode"),
    ]:
        with pytest.raises(ValueError, match=msg):
            adapter.begin(trunk, ids, None, kw)
    h_f32 = mx.zeros((1, 2, 3, 32), mx.float32)
    h_bf16 = mx.zeros((1, 2, 3, 32), mx.bfloat16)
    aux = adapter.local_aux(trunk, h_f32, None, 1, 2, {})
    with pytest.raises(ClusterProtocolError, match="float32"):
        adapter.layers(trunk, h_bf16, None, 1, 2, aux,
                       {"act_dtype": mx.array(0, mx.int32)})
    for bad_carry in [
        {"act_dtype": mx.array([0], mx.int32)},
        {"act_dtype": mx.array(0, mx.int64)},
        {"act_dtype": mx.array(9, mx.int32)},
    ]:
        with pytest.raises(ClusterProtocolError, match="act_dtype"):
            adapter.layers(trunk, h_f32, None, 1, 2, aux, bad_carry)
    with pytest.raises(ClusterProtocolError, match="float32"):
        adapter.end(trunk, h_bf16, {}, {})


def test_a_nemochonk_split_carries_act_dtype_when_embeddings_differ_and_recovers_fp32_norm_tag(
        monkeypatch):
    """Normally act_dtype is inferred on each segment with zero carry,
    including quantized followers with GMLX_NORM_DTYPE=fp32 via the _act_dtype
    tag set by cast_fp32_norm_outputs; when input_embeddings differs, act_dtype
    travels as carry so follower layers and end match unsplit bit for bit."""
    from gmlx.cluster.host import _kv_width
    from gmlx.load.loader import cast_fp32_norm_outputs
    from gmlx.models.nemochonk.model import _sparse_prefill_half_precision

    mt = "nemochonk"
    # Dense-only so bf16 runs on both CPU and GPU without GatherMM dtype limits.
    dense_cfg = {
        **CONFIGS[mt],
        "intermediate_size": [64, 64, 0, 64],
        "moe_intermediate_size": [0, 0, 0, 0],
    }
    monkeypatch.setitem(CONFIGS, mt, dense_cfg)
    ref = build(mt)
    adapter = contract.adapter_for(mt)
    trunk = adapter.trunk_of(ref)
    spec = adapter.spec(trunk)
    # Per-layer num_key_value_heads=[0, 0, 1, 0] gives kv_width=1*8, not 4*8.
    assert _kv_width(adapter, ref) == 8
    # Normal fp32 forward sends no carry.
    _, carry_plain = adapter.begin(trunk, mx.array(PROMPT[:1]), None, {})
    assert carry_plain == {}
    # input_embeddings in bfloat16 on a float32 model emits act_dtype carry
    # and matches unsplit bit for bit.
    emb_bf16 = trunk.embed_tokens(mx.array(PROMPT[:1])).astype(mx.bfloat16)
    _, carry_emb = adapter.begin(trunk, None, None, {"input_embeddings": emb_bf16})
    assert set(carry_emb) == {"act_dtype"}
    want = copy(ref, mt)(None, input_embeddings=emb_bf16)
    owners, bounds, _ = _segments(ref, adapter, mt, (2,), spec.n_layers)
    _install(adapter, owners, bounds)
    got = owners[0](None, input_embeddings=emb_bf16)
    assert got.dtype == want.dtype and mx.array_equal(got, want)

    # Pruned quantized follower (uint8 q_proj weights, fp32 norms):
    # - loaded at fp32 (no _act_dtype tag): _layer_act_dtype is fp32 and
    #   _sparse_prefill_half_precision returns False.
    # - loaded at bf16 with GMLX_NORM_DTYPE=fp32 (cast_fp32_norm_outputs tags
    #   _act_dtype=bfloat16): _layer_act_dtype recovers bfloat16 with zero carry
    #   and _sparse_prefill_half_precision returns True.
    tail = copy(ref, mt)
    adapter.prune(tail, Segment(2, spec.n_layers, spec.n_layers))
    tail_trunk = adapter.trunk_of(tail)
    for i in range(2, spec.n_layers):
        attn = tail_trunk.layers[i].self_attn
        for pname in ("q_proj", "k_proj", "v_proj"):
            proj = getattr(attn, pname)
            proj.weight = mx.zeros((1, 1), dtype=mx.uint8)
        idx = getattr(attn, "indexer", None)
        if idx is not None:
            idx.wq_b.weight = mx.zeros((1, 1), dtype=mx.uint8)
            idx.wk.weight = mx.zeros((1, 1), dtype=mx.uint8)
    assert adapter._layer_act_dtype(tail_trunk) == mx.float32
    assert _sparse_prefill_half_precision(tail, None) is False
    assert cast_fp32_norm_outputs(tail, mx.bfloat16) > 0
    assert adapter._layer_act_dtype(tail_trunk) == mx.bfloat16
    assert _sparse_prefill_half_precision(tail, None) is True


def test_nemochonk_prepare_clone_drops_tail_ownership_and_clones_single_row_batch():
    """host._prepare_clone clears NemochonkAttnCache._tail_own (also inside
    BatchNemochonkAttnCache), and a 1-row BatchNemochonkAttnCache clones via
    APC after filter."""
    from gmlx._vendor.mlx_vlm.apc import _clone_prompt_cache_for_apc
    from gmlx.cluster.host import _prepare_clone, _row_join_layer
    from gmlx.models.nemochonk.cache import BatchNemochonkAttnCache, NemochonkAttnCache

    c0 = NemochonkAttnCache()
    c1 = NemochonkAttnCache()
    assert _row_join_layer(c0) is True
    for c in (c0, c1):
        k = mx.ones((1, 1, 4, 8), mx.float32)
        v = mx.ones((1, 1, 4, 8), mx.float32)
        ik = mx.ones((1, 4, 8), mx.float32)
        c.append(k, v, ik)
        c.append(mx.ones((1, 1, 1, 8), mx.float32),
                 mx.ones((1, 1, 1, 8), mx.float32),
                 mx.ones((1, 1, 8), mx.float32))
        assert c._tail_own is not None
    batch = BatchNemochonkAttnCache.merge([c0, c1])
    _prepare_clone([batch])
    assert all(r._tail_own is None for r in batch.rows)
    assert not batch.is_single_row()
    batch.filter(mx.array([0], mx.int32))
    assert batch.is_single_row()
    cloned = _clone_prompt_cache_for_apc([batch])
    assert cloned is not None and isinstance(cloned[0], NemochonkAttnCache)
    assert cloned[0].offset == 5
