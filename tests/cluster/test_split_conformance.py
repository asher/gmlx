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
import types
from types import SimpleNamespace

import pytest

import mlx.core as mx

from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
from gmlx.cluster import contract, coordinator, hop, memory
from gmlx.cluster import host as host_mod
from gmlx.cluster.host import Hosting, SegmentSpec
from gmlx.cluster.placement import KIND_SPLIT, Placement, Plan
from gmlx.cluster.segment import Segment
from gmlx.models.vlm_text_only import Model as TextModel
from test_residency import make_pool
from tiny_families import CONFIGS, F32, WIDE, build, copy

pytestmark = pytest.mark.host_gb(64)

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
IDENT = "ab" * 32
P1 = [5, 9, 30, 41, 7, 60, 12]
P2 = [3, 8, 22, 17, 50, 2, 33]
P3 = [14, 27, 4, 55, 9]
# MiniMax M3's sparse attention selects blocks per row from its own cache
# state and takes one row at a time. The wide families' caches have no
# batch form: the engine prefills their rows one at a time and merges
# them (MERGED), or decodes one request at a time (HY4-Flash, whose
# attention takes one row's positions).
BATCHED = sorted(set(CONFIGS) - {"minimax_m3"} - WIDE)
MERGED = ["deepseek_v4", "deepseek_v41", "glm5_next", "hy_v4"]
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
def split_env(nodes, monkeypatch):
    made = []

    def make(fam, cut, dt):
        a, b = nodes
        ref = _as(build(fam), dt)
        adapter = contract.adapter_for(fam)
        n = adapter.spec(adapter.trunk_of(ref)).n_layers

        def tail():
            t = _as(copy(ref, fam), dt)
            adapter.prune(t, Segment(cut, n, n))
            return t

        def spec(path, identity, start, end, kv):
            return SegmentSpec(path=path, identity=identity, segment=Segment(start, end, n),
                               model_type=fam, weight_bytes=1 << 20, kv_bytes=kv,
                               loader=lambda s: (tail(), adapter))
        monkeypatch.setattr(host_mod, "_spec", spec)
        _, pool, _ = make_pool(64, {})
        hosting = Hosting(b.listener, pool, lambda ident, name: "/nonexistent/fake.gguf")
        link = a.link_to(b)
        h = hop.load(link, identity=IDENT, file="fake.gguf", start=cut, end=n,
                     kv_bytes=1 << 20)
        head = _as(copy(ref, fam), dt)
        adapter.prune(head, Segment(0, cut, n))
        plan = Plan(KIND_SPLIT, (Placement("alpha", 0, cut, 1, 1000, 1, 1),
                                 Placement("beta", cut, n, 1, 1000, 1, 1)),
                    ctx=64, width=1, fits=True)
        split = coordinator.install(head, adapter, plan, [h])
        env = SimpleNamespace(ref=ref, head=head, split=split, link=link, pool=pool,
                              hosting=hosting, b=b)
        made.append(env)
        return env
    yield make
    for env in made:
        env.link.bye()
        env.b.settle()
        env.pool.clear()
        env.hosting.close()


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


@pytest.mark.parametrize("fam,cut,dt", _cases(every_cut=True))
def test_a_batch_with_a_join_and_a_filter_runs_as_the_whole_model(split_env, fam, cut, dt):
    env = split_env(fam, cut, dt)

    def run(model):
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

    _same(run(env.ref), run(env.head), "batch")
    assert memory.bound_split() is None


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


@pytest.mark.parametrize("fam", MERGED)
def test_rows_prefilled_one_at_a_time_and_merged_run_as_the_whole_model(split_env, fam):
    # Cut 2 puts pooled layers on both sides.
    env = split_env(fam, 2, mx.float32)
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
            ("hy_v4", 2), ("hy_v4_flash", 2), ("deepseek_v41", 2), ("deepseek_v41", 4)]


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
