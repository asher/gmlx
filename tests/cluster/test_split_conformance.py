"""A split model gives the whole model's logits bit for bit, in every
family with an adapter, at the batch shapes the serve engine makes: a
left-padded batch, a row joined into it, rows filtered out of it, a
prefill that keeps only its last columns at three rows, and the engine
itself (rows of different lengths, rows that finish early, a row that
joins mid-decode). Dense families run in bfloat16 and float32; the MoE
families run float32 only, as GatherMM does on the CPU. The follower holds
its segment in this process, behind a loopback link."""
from __future__ import annotations

import importlib
import threading
import types
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
from gmlx.cluster import contract, coordinator, hop, memory, protocol
from gmlx.cluster import host as host_mod
from gmlx.cluster.host import Hosting, SegmentSpec
from gmlx.cluster.placement import KIND_SPLIT, Placement, Plan
from gmlx.cluster.segment import Segment
from gmlx.models.vlm_text_only import Model as TextModel
from test_residency import make_pool
from tiny_families import CONFIGS, F32, GEMMA4_SHAPES, WIDE, build, copy

pytestmark = pytest.mark.host_gb(64)

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
IDENT = "ab" * 32
P1 = [5, 9, 30, 41, 7, 60, 12]
P2 = [3, 8, 22, 17, 50, 2, 33]
P3 = [14, 27, 4, 55, 9]
# MiniMax M3's sparse attention layers and the wide families' caches have
# no batch form: the engine prefills their rows one at a time and merges
# them (MERGED). HY4-Flash's rows decode in one batch, each at its own
# position (FLASH_CUTS).
BATCHED = sorted(set(CONFIGS) - {"minimax_m3"} - WIDE)
MERGED = ["deepseek_v4", "deepseek_v41", "glm5_next", "hy_v4", "minimax_m3",
          "nemochonk"]
# Families whose merged rows decode on a cache per row (BatchHyV4KVCache,
# BatchMSAKVCache, BatchNemochonkAttnCache), each with its own mask and key
# picks: a segment may open on such a layer, so they run at every cut.
ROWS = ["hy_v4", "minimax_m3", "nemochonk"]
# Families whose trunk takes keep_last itself and whose adapter cuts the
# columns in the trunk's own order.
TRUNK_ORDER = frozenset({"gemma4_text"})


def _dtypes(fam):
    return [mx.float32] if fam in F32 else [mx.bfloat16, mx.float32]


def _cuts(fam):
    ref = build(fam)
    ad = contract.adapter_for(fam)
    return list(ad.spec(ad.trunk_of(ref)).cuts)


def _keeps(fam) -> bool:
    """True when the text wrapper hands the head only the kept columns;
    the engine runs every other model's prefill at full width."""
    return TextModel(build(fam), {}).language_model.supports_logits_to_keep


def _cases(every_cut: bool, keeps: bool = False):
    out = []
    for fam in BATCHED:
        if keeps and not _keeps(fam):
            continue
        cuts = _cuts(fam)
        for cut in (cuts if every_cut else cuts[len(cuts) // 2:][:1]):
            for dt in _dtypes(fam):
                out.append(pytest.param(fam, cut, dt,
                                        id=f"{fam}-cut{cut}-{str(dt).split('.')[-1]}"))
    return out


def _as(model, dt):
    model.set_dtype(dt)
    mx.eval(model.parameters())
    return model


@pytest.fixture
def split_env(nodes, make_node, monkeypatch):
    """``make(fam, cut, dt)``: the whole model and its split at ``cut``, or
    at each cut of a tuple, one follower per segment after the first."""
    made = []

    def make(fam, cut, dt):
        a, b = nodes
        cuts = (cut,) if isinstance(cut, int) else tuple(cut)
        ref = _as(build(fam), dt)
        adapter = contract.adapter_for(fam)
        n = adapter.spec(adapter.trunk_of(ref)).n_layers
        bounds = list(zip(cuts, cuts[1:] + (n,)))

        def spec(path, identity, start, end, kv, *, vlm=None, rope=None, tables=None,
                 dtype=None):
            assert vlm is None and rope is None

            def load(s):
                t = _as(copy(ref, fam), dt)
                adapter.prune(t, Segment(start, end, n))
                return t, adapter
            return SegmentSpec(path=path, identity=identity, segment=Segment(start, end, n),
                               model_type=fam, weight_bytes=1 << 20, kv_bytes=kv, loader=load,
                               tables=tables, dtype=dtype)
        monkeypatch.setattr(host_mod, "_spec", spec)
        hops, parts = [], []
        for j, (s, e) in enumerate(bounds):
            f = b if j == 0 else make_node(f"beta{j}")
            if j:
                f.listen()
                a.pair_to(f)
            _, pool, _ = make_pool(64, {})
            hosting = Hosting(f.listener, pool, lambda ident, name: "/nonexistent/fake.gguf")
            link = a.link_to(f)
            hops.append(hop.load(link, identity=IDENT, file="fake.gguf", start=s, end=e,
                                 kv_bytes=1 << 20, settings=adapter.settings()))
            parts.append(SimpleNamespace(link=link, pool=pool, hosting=hosting, b=f))
        head = _as(copy(ref, fam), dt)
        adapter.prune(head, Segment(0, cuts[0], n))
        plan = Plan(KIND_SPLIT, (Placement("alpha", 0, cuts[0], 1, 1000, 1, 1),
                                 *(Placement(p.b.name, s, e, 1, 1000, 1, 1)
                                   for p, (s, e) in zip(parts, bounds))),
                    ctx=64, width=1, fits=True)
        split = coordinator.install(head, adapter, plan, hops)
        made.extend(parts)
        return SimpleNamespace(ref=ref, head=head, split=split, **vars(parts[0]))
    yield make
    for p in made:
        p.link.bye()
        p.b.settle()
        p.pool.clear()
        p.hosting.close()


def _step(model, toks, caches, **kw):
    out = model(mx.array(toks), cache=caches, **kw)
    out = getattr(out, "logits", out)
    mx.eval(out)
    return out


def _same(want, got, what):
    assert len(want) == len(got), what
    for i, (u, v) in enumerate(zip(want, got)):
        assert u.dtype == v.dtype and u.shape == v.shape and mx.array_equal(u, v), \
            f"{what} step {i}"


def _join_filter(model):
    """A left-padded batch, a row joined into it, rows filtered out."""
    main = ar._make_cache(model, [0, 2])
    outs = [_step(model, [P1, [0, 0] + P3], main)]
    for toks in ([[11], [19]], [[40], [6]]):
        outs.append(_step(model, toks, main))
    new = ar._make_cache(model, [0])
    outs.append(_step(model, [P2], new))
    main = ar._extend_cache(main, new)
    for toks in ([[7], [8], [9]], [[21], [22], [23]]):
        outs.append(_step(model, toks, main))
    keep = mx.array([0, 2], mx.int32)
    for c in main:
        c.filter(keep)
    for toks in ([[31], [32]], [[41], [42]]):
        outs.append(_step(model, toks, main))
    return outs


@pytest.mark.parametrize("fam,cut,dt", _cases(every_cut=True))
def test_a_batch_with_a_join_and_a_filter_runs_as_the_whole_model(split_env, fam, cut, dt):
    env = split_env(fam, cut, dt)
    _same(_join_filter(env.ref), _join_filter(env.head), "batch")
    assert memory.bound_split() is None


def _token_bytes(env):
    """``(sent, got back)`` tensor bytes of each hop for one decode token
    of a one-row prompt."""
    caches = env.head.make_cache()
    _step(env.head, [P1], caches)
    _step(env.head, [[11]], caches)
    out = []
    for h in env.split.hops:
        stage = h.ledger.summary()["decode"]
        assert stage["count"] == 1
        out.append((stage["bytes_out"]["p50"], stage["bytes_in"]["p50"]))
    return out


# Kimi-K3 on eight layers, layers 0, 3 and 6 banking their inputs.
KIMI8 = dict(num_hidden_layers=8, layer_types=["linear_attention", "full_attention"] * 4,
             attn_res_block_size=3)


def test_a_kimi_k3_follower_sends_back_only_the_bank_entries_it_made(split_env, monkeypatch):
    """Cuts 2 and 5: the first follower is sent layer 0's entry and sends
    back layer 3's, the last is sent both and sends back layer 6's. The
    split runs as the whole model through a join and a filter."""
    monkeypatch.setitem(CONFIGS, "kimi_k3", {**CONFIGS["kimi_k3"], **KIMI8})
    env = split_env("kimi_k3", (2, 5), mx.float32)
    row = CONFIGS["kimi_k3"]["hidden_size"] * 4
    assert _token_bytes(env) == [(2 * row, 2 * row), (3 * row, 2 * row)]
    _same(_join_filter(env.ref), _join_filter(env.head), "batch")


# What a token crosses a hop as at two bytes a value, the served dtype
# (the hop test below runs these families at float32 only): the hidden
# state at the dtype, the carry's ids, pre_mix and row ids at their own
# widths.
_WIRE_AT_2 = {
    "gemma4_text": contract.HopWire(each=32 * 2, out_layer=(8 * 2,) * 6),
    "kimi_k3": contract.HopWire(each=32 * 2, out_before=(64, 0, 64, 0),
                                back_layer=(64, 0, 64, 0)),
    # The token ids and the engram rows go out only; pre_mix out and back.
    "deepseek_v4": contract.HopWire(each=32 * 4 * 2, out_each=4),
    "deepseek_v41": contract.HopWire(each=32 * 4 * 2 + 4 * 4, out_each=4 + 12 * 8),
    # Picks out to layer 2 (no indexer), back from every hop but the last.
    "hy_v4": contract.HopWire(each=32 * 4 * 2 + 4 * 4, out_each=-4 * 4,
                              out_before=(0, 16, -16, 0), back_layer=(0, 0, 0, -16)),
    # A planned prefill chunk also sends the next chunk's row ids.
    "hy_v4_flash": contract.HopWire(each=32 * 4 * 2, out_each=8 * 8 + 1, out_planned=8 * 8),
    # 3-stream fp32 wide residual crosses cuts at 4 bytes per value regardless of act_dtype.
    "nemochonk": contract.HopWire(each=32 * 3 * 4),
}


@pytest.mark.parametrize("fam", sorted(_WIRE_AT_2))
def test_a_hop_at_two_bytes_a_value_carries_each_part_at_its_own_width(fam):
    assert contract.adapter_for(fam).hop_wire(build(fam), 2) == _WIRE_AT_2[fam]


def _priced_cases():
    out = [pytest.param(fam, cut, dt, id=f"{fam}-cut{cut}-{str(dt).split('.')[-1]}")
           for fam in sorted(CONFIGS) for cut in _cuts(fam) for dt in _dtypes(fam)]
    return out + [pytest.param("kimi8", cuts, mx.float32, id=f"kimi8-cuts{cuts}")
                  for cuts in ((2, 5), (3,), (4, 6))]


@pytest.mark.parametrize("fam,cut,dt", _priced_cases())
def test_each_hop_carries_per_token_what_its_adapter_prices(split_env, monkeypatch, fam,
                                                            cut, dt):
    """A seven-token prefill, then a decode token: each hop is sent and
    sends back, per token, what the adapter's HopWire prices for its
    layers, the planner's charge at a link's rate, and nothing per
    frame."""
    if fam == "kimi8":
        monkeypatch.setitem(CONFIGS, "kimi_k3", {**CONFIGS["kimi_k3"], **KIMI8})
        fam = "kimi_k3"
    env = split_env(fam, cut, dt)
    wire = contract.adapter_for(fam).hop_wire(env.ref, dt.size)
    caches = env.head.make_cache()
    _step(env.head, [P1], caches)
    _step(env.head, [[11]], caches)
    for h in env.split.hops:
        stage = h.ledger.summary()
        priced = (wire.sent(h.start, h.end), wire.returned(h.start, h.end))
        for phase, tokens in (("prefill", len(P1)), ("decode", 1)):
            got = (stage[phase]["bytes_out"]["p50"], stage[phase]["bytes_in"]["p50"])
            assert got == (tokens * priced[0], tokens * priced[1]), (phase, h.start, h.end)


@pytest.mark.parametrize("cut", _cuts("hy_v4_flash"))
@pytest.mark.parametrize("first", [[5, 9, 30, 41], [5, 9]])
def test_a_planned_hy_v4_flash_chunk_sends_what_its_adapter_prices(split_env, cut, first):
    """A prefill chunk told the next chunk's tokens sends each hop their
    row ids on top, a full step's even when the chunk itself is shorter,
    which ``sent_planned`` prices; the next chunk, told nothing, sends
    what ``sent`` prices."""
    fam, dt, step = "hy_v4_flash", mx.float32, 4
    env = split_env(fam, cut, dt)
    wire = contract.adapter_for(fam).hop_wire(env.ref, dt.size)
    assert wire.out_planned > 0
    caches = env.head.make_cache()
    chunks = [first, [7, 60, 12, 3]]
    env.head.table_rows_ahead(mx.array([chunks[1]]), len(first))
    for chunk in chunks:
        _step(env.head, [chunk], caches)
    for h in env.split.hops:
        assert [s.bytes_out for s in h.ledger.stages("prefill")] == [
            len(first) * wire.sent(h.start, h.end) + wire.sent_planned(len(first), step),
            4 * wire.sent(h.start, h.end)], (h.start, h.end)


def test_a_kimi_k3_follower_whose_attnres_setting_differs_refuses_the_load(
        split_env, nodes, monkeypatch):
    """The coordinator mixes the residual bank and the follower was started
    with GMLX_KIMI_ATTNRES=0: its LOAD is refused, naming both values."""
    from gmlx.cluster.errors import ClusterRemoteError, Status
    from gmlx.models import kimi_k3

    env = split_env("kimi_k3", _cuts("kimi_k3")[0], mx.float32)
    theirs = contract.adapter_for("kimi_k3").settings()
    monkeypatch.setattr(kimi_k3, "_ATTNRES", False)
    seg = env.split.hops[0]
    link = nodes[0].link_to(env.b)
    try:
        with pytest.raises(ClusterRemoteError) as e:
            hop.load(link, identity=IDENT, file="fake.gguf", start=seg.start, end=seg.end,
                     kv_bytes=1 << 20, settings=theirs)
        assert e.value.status == Status.E_REFUSED
        assert "GMLX_KIMI_ATTNRES is 1 on the coordinator and 0 on this Mac" in str(e.value)
    finally:
        link.bye()


def test_a_kimi_k3_reply_with_the_whole_bank_closes_the_link(split_env, monkeypatch):
    """A follower of an earlier build sends back the whole bank, here
    under GMLX_CLUSTER_ALLOW_SKEW: the coordinator closes that link and
    names both counts, where it would mix the held entries in twice."""
    from gmlx.cluster.errors import ClusterProtocolError

    monkeypatch.setitem(CONFIGS, "kimi_k3", {**CONFIGS["kimi_k3"], **KIMI8})
    env = split_env("kimi_k3", (4,), mx.float32)
    cls = type(contract.adapter_for("kimi_k3"))
    main = threading.main_thread()
    layers = cls.layers

    def earlier(self, trunk, h, cache_seg, start, end, aux, carry):
        if threading.current_thread() is main:
            return layers(self, trunk, h, cache_seg, start, end, aux, carry)
        mixer = self._mixer(trunk, carry)
        for i, c in self.pairs(trunk, cache_seg, start, end):
            h = trunk.layers[i](h, mixer, mask=aux[self.kind(trunk, i)], cache=c)
        return h, {**carry, "bank": mx.stack(mixer.raw)}
    monkeypatch.setattr(cls, "layers", earlier)
    with pytest.raises(ClusterProtocolError,
                       match="a reply for layers 4-8 carries 3 bank entries, not 1"):
        _join_filter(env.head)
    assert env.split.hops[0].link.closed


@pytest.mark.parametrize("shape", sorted(GEMMA4_SHAPES))
def test_a_gemma4_segment_is_sent_only_its_own_per_layer_inputs(split_env, monkeypatch, shape):
    """Cuts 4 and 9: each follower is sent the per-layer inputs of its own
    layers and sends none back. The split runs as the whole model through
    a join and a filter."""
    cfg = {**CONFIGS["gemma4_text"], **GEMMA4_SHAPES[shape]}
    monkeypatch.setitem(CONFIGS, "gemma4_text", cfg)
    env = split_env("gemma4_text", (4, 9), mx.float32)
    row, per = cfg["hidden_size"] * 4, cfg["hidden_size_per_layer_input"] * 4
    n = cfg["num_hidden_layers"]
    assert _token_bytes(env) == [(row + 5 * per, row), (row + (n - 9) * per, row)]
    _same(_join_filter(env.ref), _join_filter(env.head), "batch")


def test_a_gemma4_request_with_every_layers_inputs_closes_the_link(
        split_env, monkeypatch, caplog):
    """A coordinator of an earlier build sends every layer's per-layer
    inputs: the follower closes the link and names both counts, where its
    layers would read other layers' inputs."""
    from gmlx.cluster.errors import ClusterLinkError

    cfg = {**CONFIGS["gemma4_text"], **GEMMA4_SHAPES["e2b"]}
    monkeypatch.setitem(CONFIGS, "gemma4_text", cfg)
    env = split_env("gemma4_text", (9,), mx.float32)
    cls = type(contract.adapter_for("gemma4_text"))
    carry_for = cls.carry_for
    monkeypatch.setattr(cls, "carry_for", lambda self, trunk, carry, start, end: (
        carry if start else carry_for(self, trunk, carry, start, end)))
    with pytest.raises(ClusterLinkError):
        _join_filter(env.head)
    assert ("a request for layers 9-35 carries the per-layer inputs of 35 layers, "
            "not 26") in caplog.text


def test_a_gemma4_reply_with_per_layer_inputs_closes_the_link(split_env, monkeypatch):
    """A follower of an earlier build sends its per-layer inputs back: the
    coordinator closes that link and names the count, where that follower
    would have read other layers' inputs."""
    from gmlx.cluster.errors import ClusterProtocolError

    cfg = {**CONFIGS["gemma4_text"], **GEMMA4_SHAPES["e2b"]}
    monkeypatch.setitem(CONFIGS, "gemma4_text", cfg)
    env = split_env("gemma4_text", (9,), mx.float32)
    cls = type(contract.adapter_for("gemma4_text"))
    main = threading.main_thread()
    layers = cls.layers

    def earlier(self, trunk, h, cache_seg, start, end, aux, carry):
        h, back = layers(self, trunk, h, cache_seg, start, end, aux, carry)
        if threading.current_thread() is main:
            return h, back
        return h, {**back, "per_layer_inputs": carry["per_layer_inputs"]}
    monkeypatch.setattr(cls, "layers", earlier)
    with pytest.raises(ClusterProtocolError, match="a reply for layers 9-35 carries the "
                       "per-layer inputs of 26 layers, not 0"):
        _join_filter(env.head)
    assert env.split.hops[0].link.closed


def merged_rows(model, step=_step):
    """Rows prefilled one at a time and merged into a batch, as the engine
    runs a model whose caches have no batch form, then a row joined and
    rows filtered out."""
    def prefill(p):
        c = model.make_cache()
        return c, step(model, [p], c)

    main, first = prefill(P1)
    second, out = prefill(P3)
    outs = [first, out]
    main = ar._extend_cache(main, second)
    for toks in ([[11], [19]], [[40], [6]]):
        outs.append(step(model, toks, main))
    new, out = prefill(P2)
    outs.append(out)
    main = ar._extend_cache(main, new)
    for toks in ([[7], [8], [9]], [[21], [22], [23]]):
        outs.append(step(model, toks, main))
    keep = mx.array([0, 2], mx.int32)
    for c in main:
        c.filter(keep)
    for toks in ([[31], [32]], [[41], [42]]):
        outs.append(step(model, toks, main))
    return outs


# Cut 2 puts pooled layers on both sides; ROWS run at every cut.
MERGED_CUTS = [(f, c) for f in MERGED for c in (_cuts(f) if f in ROWS else [2])]


@pytest.mark.parametrize("fam,cut", MERGED_CUTS, ids=[f"{f}-cut{c}" for f, c in MERGED_CUTS])
def test_rows_prefilled_one_at_a_time_and_merged_run_as_the_whole_model(split_env, fam, cut):
    env = split_env(fam, cut, mx.float32)
    _same(merged_rows(env.ref), merged_rows(env.head), "merged")


@pytest.mark.parametrize("fam,cut,dt", _cases(every_cut=False, keeps=True))
def test_a_prefill_that_keeps_its_last_column_at_three_rows_runs_as_the_whole_model(
        split_env, fam, cut, dt):
    env = split_env(fam, cut, dt)

    def run(model):
        lm = TextModel(model, {}).language_model
        assert lm.supports_logits_to_keep
        main = ar._make_cache(model, [0, 2, 0])
        outs = [_step(lm, [P1, [0, 0] + P3, P2], main, logits_to_keep=1)]
        for toks in ([[11], [19], [4]], [[40], [6], [8]]):
            outs.append(_step(lm, toks, main, logits_to_keep=1))
        return outs

    want, got = run(env.ref), run(env.head)
    assert want[0].shape[:2] == (3, 1)
    _same(want, got, "kept")


@pytest.mark.parametrize("fam", sorted(CONFIGS))
def test_a_family_whose_trunk_cuts_its_own_columns_is_split_only_in_that_order(fam):
    """A trunk that takes keep_last cuts where it chooses (the Gemma 4 text
    trunk cuts before its norm). The split cuts after ``end``, which at more
    than one row is not bit for bit the same. Such a family registers only
    with an adapter that cuts in the trunk's order, listed in TRUNK_ORDER,
    and with the kept-column cases at three rows."""
    from gmlx.models.vlm_text_only import _takes_keep_last

    ad = contract.adapter_for(fam)
    if not _takes_keep_last(ad.trunk_of(build(fam))):
        return
    assert fam in TRUNK_ORDER and ad.trunk_order, (
        f"{fam}'s trunk takes keep_last: its adapter must cut the columns in the "
        "trunk's order, then list it in TRUNK_ORDER")
    assert fam in BATCHED, f"{fam} needs the kept-column cases at three rows"


def _engine(lm):
    """Greedy tokens and logprobs of the serve engine: three rows of
    different lengths, two finishing early, and a fourth joining after
    three steps."""
    prompts = [P1 + [3, 8], P3[:3], P2[:6]]
    late = [33, 2, 50, 17, 22]
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            completion_batch_size=8, top_logprobs_k=5)

    def kw(ps):
        return [{"inputs_embeds": lm.input_embeds(mx.array([p]))} for p in ps]
    out: dict = {}
    try:
        uids = list(gen.insert(prompts, [6, 2, 4], prompt_kwargs=kw(prompts)))
        steps = 0
        while gen.has_work or len(uids) == 3:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append(
                    (int(r.token), r.token_logprob, tuple(r.top_logprobs or ())))
            steps += 1
            if len(uids) == 3 and steps >= 3:
                uids += list(gen.insert([late], [5], prompt_kwargs=kw([late])))
            assert steps < 200
    finally:
        gen.close()
    return [out.get(u, []) for u in uids]


def _served(model):
    """The text wrapper the server makes, which finds an embedding nested
    deeper than the wrapper looks (Qwen3.5 dense, Nemotron-H)."""
    from gmlx.serve.bridge_vlm import _ensure_text_embedding_probe

    wrapped = TextModel(model, {})
    _ensure_text_embedding_probe(wrapped, model)
    return wrapped.language_model


@pytest.mark.parametrize("fam,cut,dt", _cases(every_cut=False))
def test_the_serve_engine_over_a_split_decodes_as_the_whole_model(split_env, fam, cut, dt):
    env = split_env(fam, cut, dt)
    want = _engine(_served(env.ref))
    got = _engine(_served(env.head))
    assert [len(r) for r in got] == [6, 2, 4, 5]
    assert got == want


def _serve_join(lm, first, **widths):
    """``((completion width, prefill width), outputs)`` of the serve
    engine: greedy tokens and logprobs of the ``(prompt, n)`` pairs of
    ``first``, admitted together, and of P3 joining the decode after two
    steps. ``widths`` go to the engine; it sets those not given."""
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1), **widths)
    size = (gen.completion_batch_size, gen.prefill_batch_size)

    def insert(pairs):
        prompts = [p for p, _ in pairs]
        kw = [{"inputs_embeds": lm.input_embeds(mx.array([p]))} for p in prompts]
        return list(gen.insert(prompts, [n for _, n in pairs], prompt_kwargs=kw))
    out: dict = {}
    try:
        uids = insert(first)
        steps = 0
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append((int(r.token), r.token_logprob))
            steps += 1
            if steps == 2:
                uids += insert([(P3, 4)])
            assert steps < 100
    finally:
        gen.close()
    return size, [out.get(u, []) for u in uids]


# Layer caches that list a state slot (an ArraysCache) beside attention
# keys on this Mac's side of the cut: every layer of Falcon-H1 (the Mamba
# state) and DS-V4.1's layer 1, whose list holds its sliding keys.
SLOT_LISTS = [("falcon_h1", _cuts("falcon_h1")[0]), ("deepseek_v41", 2), ("deepseek_v41", 4)]


@pytest.mark.parametrize("fam,cut", SLOT_LISTS, ids=[f"{f}-cut{c}" for f, c in SLOT_LISTS])
def test_a_request_joining_a_split_through_a_state_slot_list_decodes_as_the_whole_model(
        split_env, monkeypatch, fam, cut):
    """Under the serve admission, with prompt batches of one row as serve
    sets them, a second request joins the decode by a merge of its
    single-row caches, on this Mac's layers and on the follower's. A
    state slot carries left_padding at one row as well, so a list holding
    one is single-row by its other members: the join merges it rather
    than extending its keys, and both requests decode as on the whole
    model."""
    from gmlx.cache.apc_pooling import install_batched_cachelist_admission

    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    monkeypatch.delenv("GMLX_BATCHED_CACHELIST_ADMISSION", raising=False)
    # A GGUF load earlier in the session installs the DS-V4.1 prefill
    # tail, and the armed whole runs fewer rows in its last layers; a
    # split runs every row, so it is compared with the unarmed whole.
    monkeypatch.setenv("GMLX_DS41_PREFILL_TAIL", "0")
    install_batched_cachelist_admission()
    env = split_env(fam, cut, mx.float32)
    first = [(P1 + P2, 6)]
    want = _serve_join(_served(env.ref), first, completion_batch_size=8, prefill_batch_size=1)
    got = _serve_join(_served(env.head), first, completion_batch_size=8, prefill_batch_size=1)
    assert [len(r) for r in got[1]] == [6, 4]
    assert got == want


def _serve_gates(monkeypatch):
    """The serve admission at a decode width of 16, its gates installed in
    the order serve installs them."""
    from gmlx.cache.apc_pooling import (install_batched_cachelist_admission,
                                        install_pooled_prefill_batch_gate)
    from gmlx.spec import engine as spec_engine

    monkeypatch.setattr(ar, "_extend_cache", ar._extend_cache)
    monkeypatch.setattr(ar.BatchGenerator, "__init__", ar.BatchGenerator.__init__)
    for k in ("GMLX_BATCHED_CACHELIST_ADMISSION", "GMLX_POOLED_PREFILL_B1"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GMLX_DECODE_BATCH", "16")
    # A GGUF load earlier in the session installs the DS-V4.1 prefill
    # tail, and the armed whole runs fewer rows in its last layers; a
    # split runs every row, so it is compared with the unarmed whole.
    monkeypatch.setenv("GMLX_DS41_PREFILL_TAIL", "0")
    spec_engine._install_apc_manager_stash()
    install_pooled_prefill_batch_gate()
    install_batched_cachelist_admission()


def _wide_join_as_whole(env):
    """Two requests arriving together and a third joining their decode,
    under :func:`_serve_gates`: prompt batches of one row, and the split's
    tokens and logprobs the whole model's."""
    first = [(P1 + P2, 6), (P3[:3], 3)]
    want = _serve_join(_served(env.ref), first)
    got = _serve_join(_served(env.head), first)
    assert want[0] == got[0] == (16, 1)
    assert [len(r) for r in got[1]] == [6, 3, 4]
    assert got == want


# Splits whose layers with no batch form (pooled, MSA) all sit on the
# follower: the coordinator's own layers hold none.
POOLS_THERE = [("deepseek_v4", 1), ("glm5_next", 1), ("minimax_m3", 1), ("nemochonk", 1)]


@pytest.mark.parametrize("fam,cut", POOLS_THERE, ids=[f"{f}-cut{c}" for f, c in POOLS_THERE])
def test_a_split_whose_layers_with_no_batch_form_are_all_on_the_follower_prefills_one_row(
        split_env, monkeypatch, fam, cut):
    """A pooled or MSA cache has no batch form, so the serve admission
    forms the prompt batches of a model that holds one a row at a time. At
    a decode width of 16 two requests arriving together would share a
    prompt batch; the follower's answer for its own caches, which the
    LOAD's reply carries, keeps the split at one row, and it serves as the
    whole model."""
    from gmlx.cache.apc_pooling import refuses_prompt_batch

    _serve_gates(monkeypatch)
    env = split_env(fam, cut, mx.float32)
    assert not refuses_prompt_batch(env.head.make_cache())
    _wide_join_as_whole(env)


DS41_CUTS = [("deepseek_v41", c) for c in _cuts("deepseek_v41")]


@pytest.mark.parametrize("fam,cut", DS41_CUTS, ids=[f"{f}-cut{c}" for f, c in DS41_CUTS])
def test_deepseek_v41_batched_prefill_with_unequal_prompts_matches_whole_model(
        split_env, monkeypatch, fam, cut):
    """DeepSeek-V4.1 supports multi-row prompt batching (left-padded engram
    history + engram_mask carry). Two unequal prompts prefetched in one batch
    and joined by a third during decode match the unsplit model bit-for-bit,
    and capture_layers is refused on the split trunk."""
    _serve_gates(monkeypatch)
    env = split_env(fam, cut, mx.float32)
    first = [(P1 + P2, 6), (P3[:3], 3)]
    want = _serve_join(_served(env.ref), first, prefill_batch_size=8)
    got = _serve_join(_served(env.head), first, prefill_batch_size=8)
    assert want[0][0] == got[0][0] == 16
    assert want[0][1] == got[0][1] > 1
    assert [len(r) for r in got[1]] == [6, 3, 4]
    assert got == want
    # Split trunk refuses capture_layers (DSpark target-layer capture).
    with pytest.raises(ValueError, match="captures no layer outputs"):
        env.head.model(mx.array([[1, 2]]), cache=env.head.make_cache(), capture_layers=(0,))


# ROWS at every cut that POOLS_THERE does not run.
ROW_CUTS = [(f, c) for f in ROWS for c in _cuts(f) if (f, c) not in POOLS_THERE]


@pytest.mark.parametrize("fam,cut", ROW_CUTS, ids=[f"{f}-cut{c}" for f, c in ROW_CUTS])
def test_requests_decoding_on_a_cache_per_row_across_a_split_decode_as_the_whole_model(
        split_env, monkeypatch, fam, cut):
    """Under the serve admission at a decode width of 16, the rows of Hy4
    and of MiniMax-M3's MSA layers join the decode batch as a cache per
    row, and a short row reaches Hy4's index_topk keys later than a long
    one. Each segment builds the masks and passes the key picks the whole
    model does, at every cut."""
    _serve_gates(monkeypatch)
    _wide_join_as_whole(split_env(fam, cut, mx.float32))


# Every cut of HY4-Flash, past its first engram layer.
FLASH_CUTS = [("hy_v4_flash", c) for c in _cuts("hy_v4_flash")]


@pytest.mark.parametrize("fam,cut", FLASH_CUTS, ids=[f"{f}-cut{c}" for f, c in FLASH_CUTS])
def test_hy4_flash_requests_decoding_together_across_a_split_decode_as_the_whole_model(
        split_env, monkeypatch, fam, cut):
    """Under the serve admission at a decode width of 16, two HY4-Flash
    requests decode in one batch and a third joins it, each row at its
    own position on the full and the sliding layers. Each segment reads
    the rows' positions as the whole model does, at every cut: off a full
    layer's host counters, never off a sliding cache's offsets, which
    waits on the step before."""
    from gmlx.models.hy_v4_flash import model as flash

    _serve_gates(monkeypatch)
    env = split_env(fam, cut, mx.float32)
    real, read = flash.batch_rows, []

    def counted(kv_cache):
        if (isinstance(kv_cache, flash.BatchRotatingKVCache)
                and kv_cache.__dict__.get("_hy4_at") is None):
            read.append(kv_cache)
        return real(kv_cache)
    monkeypatch.setattr(flash, "batch_rows", counted)
    first = [(P1 + P2, 6), (P3[:3], 3)]
    want = _serve_join(_served(env.ref), first)
    assert read == []
    got = _serve_join(_served(env.head), first)
    assert want[0][0] == got[0][0] == 16
    assert [len(r) for r in got[1]] == [6, 3, 4]
    assert got == want
    assert read == []


def test_hy4_flash_split_refuses_a_batch_of_several_tokens_a_row_as_the_trunk(split_env):
    """Two tokens a row on a decode batch: the split raises the trunk's
    BatchWidthError before the engram history moves, and the rows then
    decode as the whole model's."""
    from gmlx.models.hy_v4_flash import model as flash

    env = split_env("hy_v4_flash", _cuts("hy_v4_flash")[0], mx.float32)

    def run(model):
        trunk = contract.adapter_for("hy_v4_flash").trunk_of(model)
        a, b = model.make_cache(), model.make_cache()
        outs = [_step(model, [P1], a), _step(model, [P2], b)]
        main = ar._extend_cache(a, b)
        slot = trunk._history_slot(main)
        before = None if slot is None else mx.array(slot[0])
        with pytest.raises(flash.BatchWidthError, match="one token a row, not 2"):
            model(mx.array([[11, 12], [19, 20]]), cache=main)
        if slot is not None:
            assert mx.array_equal(trunk._history_slot(main)[0], before)
        outs.append(_step(model, [[11], [19]], main))
        return outs

    _same(run(env.ref), run(env.head), "refused")


def test_hy4_flash_row_positions_go_only_to_a_segment_of_sliding_layers_and_stay():
    """Layer 2 is a full layer and layer 3 a sliding one: the coordinator's
    row positions go to a segment of layer 3 alone. The coordinator keeps
    the carry it sent, and a reply that sends any of it back is a protocol
    error."""
    from gmlx.cluster.errors import ClusterProtocolError

    ad = contract.adapter_for("hy_v4_flash")
    trunk = ad.trunk_of(build("hy_v4_flash"))
    ids = mx.zeros((2, 1, 2), mx.int64)
    carry = {"engram_ids": ids, "rows_at": mx.array([3, 5], mx.int32)}
    assert set(ad.carry_for(trunk, carry, 2, 4)) == {"engram_ids"}
    assert set(ad.carry_for(trunk, carry, 3, 4)) == {"engram_ids", "rows_at"}
    kept = ad.merge_carry(trunk, carry, {}, 3, 4)
    assert kept["rows_at"] is carry["rows_at"] and kept["engram_ids"] is ids
    for back in ({"rows_at": carry["rows_at"]}, {"engram_ids": ids}):
        with pytest.raises(ClusterProtocolError, match=next(iter(back))):
            ad.merge_carry(trunk, carry, back, 3, 4)


def test_a_prefix_copy_of_a_segment_of_recurrent_layers_only_restores_as_the_whole_model(
        split_env):
    """The follower holds layer 3 alone, a Mamba layer: its caches hold
    state and no tokens. The serve path's row snapshot takes it, the exact
    prefix cache stores it, and a lookup restores it, as the whole
    model's."""
    from gmlx.cache.apc_manager import GmlxAPCManager
    from gmlx.cache.snapshot import row_snapshot

    env = split_env("granitemoehybrid", 3, mx.float32)
    assert env.split.adapter.kind(env.split.trunk, 3) == "ssm"
    prompt = P1 + P2 + P3

    def run(model):
        caches = model.make_cache()
        outs = [_step(model, [prompt], caches)]
        snap = row_snapshot(caches, 0)
        assert snap is not None and not snap[-1].empty()
        man = GmlxAPCManager(num_blocks=8, block_size=16)
        assert man.store_exact_cache(prompt, snap)
        restored, n = man.lookup_exact_cache(prompt + [11])
        assert n == len(prompt)
        for tok in (11, 19, 40):
            outs.append(_step(model, [[tok]], restored))
        return outs

    _same(run(env.ref), run(env.head), "restored")


# A cut that puts single-row layers of each kind on the follower: plain,
# sliding and wide caches, and a wide family's token ids, key picks,
# masks, collapse weights and engram row ids crossing the link as carry.
RESTORED = [("llama", 2), ("ministral3", 2), ("gemma3_text", 2), ("gpt_oss", 2),
            ("deepseek_v4", 1), ("deepseek_v4", 2), ("glm5_next", 2), ("hy_v4", 1),
            ("hy_v4", 2), ("hy_v4_flash", 2), ("deepseek_v41", 2), ("deepseek_v41", 4),
            ("nemochonk", 1), ("nemochonk", 2)]


@pytest.mark.parametrize("fam,cut", RESTORED, ids=[f"{f}-cut{c}" for f, c in RESTORED])
def test_a_prefix_copy_of_one_row_restores_as_the_whole_model(split_env, fam, cut):
    """The follower's CACHE_EXTRACT takes row 0 of its single-row layers as
    the whole model's row snapshot takes it; the restored copy and the live
    caches decode on as the whole model's."""
    from gmlx.cache.apc_manager import GmlxAPCManager
    from gmlx.cache.snapshot import row_snapshot

    env = split_env(fam, cut, mx.float32 if fam in F32 else mx.bfloat16)
    prompt = P1 + P2 + P3

    def run(model):
        caches = model.make_cache()
        outs = [_step(model, [prompt], caches)]
        snap = row_snapshot(caches, 0)
        assert snap is not None
        man = GmlxAPCManager(num_blocks=8, block_size=16)
        assert man.store_exact_cache(prompt, snap)
        restored, n = man.lookup_exact_cache(prompt + [11])
        assert n == len(prompt)
        for live in (restored, caches):
            for tok in (11, 19, 40):
                outs.append(_step(model, [[tok]], live))
        return outs

    _same(run(env.ref), run(env.head), "restored")


def test_a_hidden_state_with_another_stream_count_is_a_protocol_error(split_env):
    from gmlx.cluster import protocol
    from gmlx.cluster.errors import ClusterRemoteError, Status

    env = split_env("hy_v4", 2, mx.bfloat16)
    args = contract.adapter_for("hy_v4").trunk_of(env.ref).args
    h = mx.zeros((1, 3, args.hc_mult - 1, args.hidden_size), mx.bfloat16)
    with pytest.raises(ClusterRemoteError) as e:
        env.link.request(protocol.Op.FORWARD, model=env.split.hops[0].model_id,
                         tensors=[protocol.Tensor.from_mx(h, protocol.ROLE_HIDDEN)])
    assert e.value.status == Status.E_PROTO and "4 streams" in str(e.value)


def _follower(fam, edit=lambda model: None):
    """The host of a tiny model's layers from its first cut, ``edit``
    applied to the model it loads."""
    from gmlx.cluster.host import SegmentHost

    ref = build(fam)
    adapter = contract.adapter_for(fam)
    spec = adapter.spec(adapter.trunk_of(ref))
    seg = Segment(spec.cuts[0], spec.n_layers, spec.n_layers)

    def load(s):
        t = copy(ref, fam)
        adapter.prune(t, seg)
        edit(t)
        return t, adapter
    return SegmentHost(SegmentSpec(path="/m.gguf", identity=IDENT, segment=seg, model_type=fam,
                                   weight_bytes=0, kv_bytes=0, loader=load))


@pytest.mark.parametrize("fam", sorted(CONFIGS))
def test_a_follower_refuses_a_hidden_state_of_another_width(fam):
    """Every family's follower reads the width from the model's config,
    and a wide one its stream count."""
    from gmlx.cluster import protocol
    from gmlx.cluster.errors import Status
    from gmlx.cluster.host import SegmentOpError

    host = _follower(fam)
    try:
        host.load()
        width = CONFIGS[fam]["hidden_size"]
        streams = CONFIGS[fam].get("hc_mult") or CONFIGS[fam].get("hyper_connection_count")
        shape = (1, 2, width + 1) if streams is None else (1, 2, streams, width + 1)
        h = protocol.Tensor.from_mx(mx.zeros(shape, mx.float32), protocol.ROLE_HIDDEN)
        with pytest.raises(SegmentOpError) as e:
            host.call(lambda: host.forward(0, [h]))
        assert e.value.status == Status.E_PROTO and f"width {width}" in e.value.message
    finally:
        host.stop()


def test_a_model_whose_config_gives_no_width_is_refused_at_its_load():
    from gmlx.cluster.errors import ClusterRefusal

    host = _follower("llama", lambda model: setattr(model.args, "hidden_size", None))
    try:
        with pytest.raises(ClusterRefusal, match="gives no hidden width"):
            host.load()
    finally:
        host.stop()


def _guarded_tokens(wrapped, prompts, n):
    """Greedy tokens of the serve engine under the tick guard: ``prompts``
    admitted together, ``n`` tokens each."""
    from gmlx.serve.replay_prompt import embed_text

    lm = wrapped.language_model
    proc = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    gen = ar.BatchGenerator(lm, proc, sampler=lambda x: mx.argmax(x, axis=-1),
                            completion_batch_size=8, prefill_step_size=None)
    gen._kq_embed_text = lambda ids, rs: embed_text(wrapped, ids, rs)
    kw = [{"inputs_embeds": lm.input_embeds(mx.array([p]))} for p in prompts]
    out: dict = {}
    try:
        uids = list(gen.insert(prompts, [n] * len(prompts), prompt_kwargs=kw))
        steps = 0
        while gen.has_work:
            _p, resp = gen.next()
            for r in resp:
                out.setdefault(r.uid, []).append(int(r.token))
            steps += 1
            assert steps < 200
    finally:
        gen.close()
    return [out.get(u, []) for u in uids]


_FOLLOWER_FAULTS = {
    "out-of-memory": "[metal::malloc] Attempting to allocate 103918075904 bytes",
    "gpu-fault": ("[METAL] Command buffer execution failed: Caused GPU Page Fault Error "
                  "(00000006:kIOGPUCommandBufferCallbackErrorPageFault)"),
}


@pytest.mark.parametrize("fault", sorted(_FOLLOWER_FAULTS))
def test_a_follower_fault_replays_the_rows_on_the_same_split(split_env, monkeypatch,
                                                             fault):
    """The follower runs out of memory, or meets a GPU fault, once, on a
    decode step, under the serve engine with the tick guard: the engine is
    dropped and the rows replay on the same split, each to the whole
    model's tokens. The follower's caches of the first attempt are freed
    before the replay makes its own, so it never holds both."""
    from gmlx import eval_guard as eg
    from gmlx.serve import tick_guard as tg
    from gmlx.serve.residency import SEGMENT_KIND
    from gmlx.upstream.patching import root

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    monkeypatch.delenv("GMLX_TICK_GUARD", raising=False)
    monkeypatch.delenv("GMLX_OOM_INJECT", raising=False)
    monkeypatch.setattr(eg, "drain_for", lambda site: None)
    monkeypatch.setattr(ar.BatchGenerator, "_next", root(ar.BatchGenerator._next))
    assert tg.install_tick_guard()
    fam = "qwen3"
    env = split_env(fam, _cuts(fam)[len(_cuts(fam)) // 2], mx.float32)
    prompts, n = [P1, P2[:5]], 6
    want = _guarded_tokens(TextModel(env.ref, {}), prompts, n)
    (seg,) = [e for e in env.pool._entries.values() if e.kind == SEGMENT_KIND]
    host = seg.segment
    forwards = {"n": 0}
    failed: dict = {}
    makes: list = []
    real_forward, real_op = host._forward, host.op

    def forward(handle, tensors, keep):
        forwards["n"] += 1
        if forwards["n"] == 3 and not failed:
            # The live caches of the first attempt, as the fault meets them.
            failed["held"] = {h for h, c in host.held.items() if c.live}
            raise RuntimeError(_FOLLOWER_FAULTS[fault])
        return real_forward(handle, tensors, keep)

    def op(code, handles, meta, new):
        if code == protocol.Op.CACHE_MAKE and failed:
            makes.append(set(host.held))
        return real_op(code, handles, meta, new)

    monkeypatch.setattr(host, "_forward", forward)
    monkeypatch.setattr(host, "op", op)
    got = _guarded_tokens(TextModel(env.head, {}), prompts, n)
    assert failed and failed["held"] and makes
    assert not (failed["held"] & makes[0])
    assert got == want
    assert env.split.broken is None


def _mask_spy(monkeypatch, fam):
    """Records ``(kind, mask)`` of each create_attention_mask call the
    family's trunk module makes, on either end of the split."""
    ad = contract.adapter_for(fam)
    mod = contract.trunk_module(ad.trunk_of(build(fam)), ad.trunk_classes)
    real = mod.create_attention_mask
    seen = []

    def spy(*a, **kw):
        m = real(*a, **kw)
        seen.append((kw.get("window_size"), m))
        return m
    monkeypatch.setattr(mod, "create_attention_mask", spy)
    return seen


def _same_masks(want, got, what):
    """Every mask a segment built is the whole model's of that kind."""
    whole = dict(want)
    assert len(whole) == len(want), what
    assert got and {k for k, _ in got} <= set(whole), what
    for kind, m in got:
        ref = whole[kind]
        assert (m is None) == (ref is None), f"{what}: kind {kind}"
        if m is not None:
            assert isinstance(m, mx.array) and mx.array_equal(m, ref), f"{what}: kind {kind}"


def _unpadded_gemma4(model, seen, masks):
    """A batch of two rows of one length, then the row left alone after
    the other is filtered out: each decode step's masks."""
    main = ar._make_cache(model, [0, 0])
    _step(model, [P1, P2], main)
    for toks in ([[11], [19]], [[40], [6]]):
        seen.clear()
        _step(model, toks, main)
        masks.append(list(seen))
    for c in main:
        c.filter(mx.array([0], mx.int32))
    for toks in ([[31]], [[41]]):
        seen.clear()
        _step(model, toks, main)
        masks.append(list(seen))


@pytest.mark.parametrize("cut", _cuts("gemma4_text"))
def test_a_gemma4_decode_on_unpadded_batch_caches_builds_the_trunks_masks(
        split_env, monkeypatch, cut):
    """Unpadded rows decode with no full-attention mask array, as the
    trunk's own decode does, so a one-row batch keeps the kernels a
    request alone runs."""
    env = split_env("gemma4_text", cut, mx.float32)
    seen = _mask_spy(monkeypatch, "gemma4_text")
    want, got = [], []
    _unpadded_gemma4(env.ref, seen, want)
    _unpadded_gemma4(env.head, seen, got)
    assert any(k is None and m is None for step in want for k, m in step)
    for i, (w, g) in enumerate(zip(want, got, strict=True)):
        _same_masks(w, g, f"step {i}")


def _ragged_pools(model, seen, masks):
    """Rows longer than the window, prefilled alone and merged: the batch
    has no window padding, and the shorter row holds fewer pooled
    entries. Each decode step's masks and logits."""
    def prefill(p):
        c = model.make_cache()
        _step(model, [p], c)
        return c

    long = (P1 + P2 + P3) * 2
    main = ar._extend_cache(prefill(long), prefill(P1))
    outs = []
    for toks in ([[11], [19]], [[40], [6]]):
        seen.clear()
        outs.append(_step(model, toks, main))
        masks.append(list(seen))
    return outs


def test_a_deepseek_v4_decode_on_merged_rows_of_different_pooled_lengths_runs_as_the_trunk(
        split_env, monkeypatch):
    env = split_env("deepseek_v4", 2, mx.float32)
    seen = _mask_spy(monkeypatch, "deepseek_v4")
    want, got = [], []
    w = _ragged_pools(env.ref, seen, want)
    g = _ragged_pools(env.head, seen, got)
    assert all(m is None for step in want for _, m in step)
    for i, (a, b) in enumerate(zip(want, got, strict=True)):
        _same_masks(a, b, f"step {i}")
    _same(w, g, "ragged pools")
