"""A request that joins a decode batch on MiniMax-M3 with MSA or on Hy4
decodes the tokens it decodes alone.

Both models keep state per row beside the keys and values: MSA layers an
indexer key stream, Hy4 layers an indexer cache beside the latent. The
join used to merge each layer into a padded BatchKVCache. MSA lost its
stream there and ran dense attention on every joined row. Hy4's indexer
then read the padded batch, and on the GPU the kq selection route, which
takes one row's offset, raised on the batch's offsets once the context
passed its key budget, failing every request in flight. The join now keeps
one cache per row (gmlx.cache.row_batch), and each row runs the
single-row attention.

With KV bits on, the batch constructor builds even one request's cache
(the single-row build is skipped), and it raised on these layers. The
KV policy holds them fp16 while the plain layers pack, and one row of
them is now the cache itself.

A child installs the server's patches as ``gmlx serve`` does and drives
the server's ``ResponseGenerator._new_batch_gen`` on a ResponseGenerator
shell (test_prompt_batch_refusal). The token comparison runs on the CPU
device: a batched float32 matmul on the GPU rounds differently from a
one-row one, and a top-k key selection can turn that into another token.
The kq route runs on the GPU at the route's shapes, in float16, and there
too the joined rows decode their solo tokens.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("gmlx._vendor.mlx_vlm")

CHILD = r'''
import importlib
import json
import os
import sys
import threading
import types

tests, mode = sys.argv[1], sys.argv[2]
# The tests folder too: the model test modules import its helpers.
sys.path.insert(0, tests)
for sub in ("models", "load"):
    sys.path.insert(0, os.path.join(tests, sub))
os.environ["GMLX_PREFILL_DECAY"] = "0"
os.environ["GMLX_CB_PHASE"] = "0"
os.environ.pop("GMLX_POOLED_PREFILL_B1", None)

import gmlx  # noqa: F401
import mlx.core as mx

if mode in ("exact", "kv"):
    # Before anything makes a stream on the default device.
    mx.set_default_device(mx.cpu)

import gmlx.serve.patches as sp
from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
from gmlx.config import build_config
from gmlx.models.vlm_text_only import TextOnlyModel

sp.install_server_patches(build_config({"server": {}}),
                          reload_fn=lambda *a, **k: None)
GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")

import gmlx.models.hy_v4.model as hy
import gmlx.models.minimax_m3 as m3
from gmlx.models.hy_v4 import idx_kernels

# MSA decode steps that select blocks, and kq selections, while two rows
# share the batch. getattr: the batch classes are what the fix adds.
MSA_ROWS = getattr(m3, "BatchMSAKVCache", ())
HY_ROWS = getattr(hy, "BatchHyV4KVCache", ())
SEEN = {"msa_joined": 0, "kq_joined": 0}
_JOINED = [False]
_call = m3.MiniMaxM3Attention.__call__
_decode = m3.MiniMaxM3Attention._msa_decode
_select = idx_kernels.select


def _m3_call(self, x, mask=None, cache=None):
    _JOINED[0] = isinstance(cache, MSA_ROWS) and len(cache.rows) == 2
    return _call(self, x, mask=mask, cache=cache)


def _m3_decode(self, *a, **k):
    if _JOINED[0]:
        SEEN["msa_joined"] += 1
    return _decode(self, *a, **k)


def _hy_select(q, k, w, topk, offset, mask):
    got = _select(q, k, w, topk, offset, mask)
    if got is not None and _JOINED[0]:
        SEEN["kq_joined"] += 1
    return got


_hy_call = hy.HyV4Attention.__call__


def _hy_attn(self, x, mask=None, cache=None, top_k=None, pos=None):
    _JOINED[0] = isinstance(cache, HY_ROWS) and len(cache.rows) == 2
    return _hy_call(self, x, mask=mask, cache=cache, top_k=top_k, pos=pos)


m3.MiniMaxM3Attention.__call__ = _m3_call
m3.MiniMaxM3Attention._msa_decode = _m3_decode
hy.HyV4Attention.__call__ = _hy_attn
idx_kernels.select = _hy_select


def minimax_m3():
    from test_minimax_m3_msa import _model
    return _model(0), 100


def hy_v4():
    from test_hy_v4_model import _model
    mx.random.seed(0)
    return _model(), 32


def minimax_m3_hd64():
    """Head dim 64, so the plain layer packs at the default group of 64."""
    from test_minimax_m3_msa import _model
    return _model(0, head_dim=64), 100


def minimax_m31():
    """M3.1: every layer carries the indexer."""
    from test_minimax_m3_msa import _model
    return _model(0, head_dim=64, msa_layers=[0, 1, 2]), 100


def qwen4_exp():
    """Flash-Next's layout: linear layers and a QSA layer, no plain one."""
    import mlx.nn as nn
    from test_config_synth import _QWEN4EXP_SHAPES, _qwen4exp_meta

    import gmlx.models.qwen4_exp.model as q4
    from gmlx.load.config_synth import synthesize_config
    q4.ensure_registered()
    cfg = synthesize_config(_qwen4exp_meta(True, True), _QWEN4EXP_SHAPES)
    mx.random.seed(0)
    m = q4.Model(q4.ModelArgs.from_dict(cfg))
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    m.eval()
    mx.eval(m.parameters())
    return m, int(cfg.get("vocab_size", 64))


def hy_v4_kq():
    """Hy4 at the kq selection route's shapes: 32 indexer heads of 128,
    a key budget of 512, float16."""
    from test_hy_v4_model import _model
    mx.random.seed(0)
    m = _model(index_n_heads=32, index_head_dim=128, index_topk=512)
    m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    return m, 32


def shell(model, step):
    rg = object.__new__(GEN.ResponseGenerator)
    rg._cancel_lock = threading.Lock()
    rg._cancelled = set()
    rg.model = TextOnlyModel(model)
    rg.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
        stopping_criteria=StoppingCriteria([], None)))
    rg.stop_tokens = None
    rg.kv_bits = None
    rg.kv_group_size = 64
    rg.kv_quant_scheme = "uniform"
    rg.quantized_kv_start = 5000
    rg.top_logprobs_k = 0
    rg.apc_manager = None
    rg.draft_model = rg.draft_kind = None
    rg.prefill_step_size = step
    return rg


def layer_types(gen):
    names = []
    for c in getattr(gen._generation_batch, "prompt_cache", None) or []:
        subs = getattr(c, "caches", None)
        names.append(type(c).__name__ if subs is None else
                     "CacheList(" + ",".join(type(s).__name__ for s in subs)
                     + ")")
    return names


def quantized(gen):
    """Indices of the layers whose keys are packed."""
    pc = getattr(gen._generation_batch, "prompt_cache", None) or []
    return [i for i, c in enumerate(pc)
            if isinstance(getattr(c, "keys", None), tuple)
            and c.keys[0].dtype == mx.uint32]


def serve(build, width, scenario, lengths, max_tokens, step, kv=None):
    """``solo``: each request alone, one after the other. ``join``: the
    second inserted once the first decodes. ``together``: both inserted
    before the first step. ``kv``: (KV_BITS, KV_QUANT_SCHEME or None for
    auto), resolved as serve resolves a model's load window."""
    if width is None:
        os.environ.pop("GMLX_DECODE_BATCH", None)
    else:
        os.environ["GMLX_DECODE_BATCH"] = str(width)
    model, vocab = build()
    rg = shell(model, step)
    got, out = {}, {"error": None, "after_join": None, "rows": 0}
    for key in ("KV_BITS", "KV_QUANT_SCHEME"):
        os.environ.pop(key, None)
    if kv is not None:
        from gmlx.serve import kv_policy as serve_kv

        bits, scheme = kv
        os.environ["KV_BITS"] = str(bits)
        if scheme:
            os.environ["KV_QUANT_SCHEME"] = scheme
        rg.kv_bits = float(bits)  # upstream's parse of KV_BITS
        pol = serve_kv.resolve_for_load(rg, "kv-test")
        out["policy"] = [pol.single.verdict, pol.batched.verdict]
        out["kv_bits"] = rg.kv_bits
    gen = rg._new_batch_gen(GEN.GenerationArguments(temperature=0.0),
                            mx.default_stream(mx.default_device()))
    order = []

    def insert(seed, n):
        prompt = [(seed * 7 + 3 * j) % (vocab - 2) + 1 for j in range(n)]
        feats = rg.model.get_input_embeddings(
            mx.array([prompt]), None).to_dict()
        kw = {k: v for k, v in feats.items() if v is not None}
        (uid,) = gen.insert([prompt], max_tokens, prompt_kwargs=[kw])
        order.append(uid)

    def tick():
        for r in gen.next()[1]:
            got.setdefault(r.uid, []).append(int(r.token))
        rows = len(gen._generation_batch)
        if rows and f"quantized_{rows}" not in out:
            out[f"quantized_{rows}"] = quantized(gen)
            if rows == 1:
                out["one_row"] = layer_types(gen)
        if rows == 2 and out["after_join"] is None:
            out["after_join"] = layer_types(gen)
        out["rows"] = max(out["rows"], rows)

    try:
        if scenario == "solo":
            for seed, n in zip((1, 2), lengths):
                insert(seed, n)
                while gen.has_work:
                    tick()
        elif scenario == "together":
            for seed, n in zip((1, 2), lengths):
                insert(seed, n)
            while gen.has_work:
                tick()
        else:
            insert(1, lengths[0])
            while len(gen._generation_batch) == 0:
                tick()
            insert(2, lengths[1])
            while gen.has_work:
                tick()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        gen.close()
        for key in ("KV_BITS", "KV_QUANT_SCHEME"):
            os.environ.pop(key, None)
    out["tokens"] = [got.get(uid, []) for uid in order]
    return out


KQ_TOKENS = 16
res = {}
if mode == "exact":
    # MSA selects past topk * block = 16 keys on the tiny config, Hy4 past
    # 4: both select on every decode step of a 48-token prompt.
    for name, build in (("minimax_m3", minimax_m3), ("hy_v4", hy_v4)):
        for width in (None, 16):
            for scenario in ("solo", "join", "together"):
                SEEN.update(msa_joined=0, kq_joined=0)
                got = serve(build, width, scenario, (48, 48), 16, 16)
                got.update(SEEN)
                res[f"{name} {width or 'default'} {scenario}"] = got
elif mode == "kv":
    # plain: no KV bits. kv8: KV_BITS=8 under auto, which picks affine for
    # these stacks. kvarn6: KV_QUANT_SCHEME=kvarn, which keeps kv_bits on
    # the generator, so even one request builds through the batch
    # constructor; every stack here declines kvarn (no kvarn layer on the
    # CPU, a head dim of 64, or no plain layer) and serves fp16.
    runs = {
        "minimax_m3": (minimax_m3_hd64, ("plain", "kv8", "kvarn6")),
        "minimax_m31": (minimax_m31, ("plain", "kv8", "kvarn6")),
        "hy_v4": (hy_v4, ("plain", "kvarn6")),
        "qwen4_exp": (qwen4_exp, ("plain", "kvarn6")),
    }
    kvs = {"plain": None, "kv8": (8, None), "kvarn6": (6, "kvarn")}
    for name, (build, labels) in runs.items():
        for label in labels:
            for scenario in ("solo", "together"):
                if label == "plain" and scenario == "together":
                    continue
                SEEN.update(msa_joined=0, kq_joined=0)
                got = serve(build, None, scenario, (48, 48), 16, 16,
                            kv=kvs[label])
                got.update(SEEN)
                res[f"{name} {label} {scenario}"] = got
else:
    # Past the key budget of 512 on both rows, with different offsets.
    for scenario in ("solo", "join"):
        SEEN.update(msa_joined=0, kq_joined=0)
        got = serve(hy_v4_kq, None, scenario, (560, 600), KQ_TOKENS, 256)
        got.update(SEEN)
        res[f"hy_v4 kq {scenario}"] = got
print(json.dumps(res))
'''

MAX_TOKENS = 16
KQ_TOKENS = 16
AFTER_JOIN = {
    "minimax_m3": ["BatchKVCache", "BatchMSAKVCache", "BatchMSAKVCache"],
    "hy_v4": ["BatchHyV4KVCache"] * 3,
}


def _run(mode):
    tests = str(Path(__file__).resolve().parents[1])
    r = subprocess.run([sys.executable, "-c", CHILD, tests, mode],
                       capture_output=True, text=True, env=dict(os.environ),
                       timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), r.stderr


@pytest.fixture(scope="module")
def exact():
    return _run("exact")


@pytest.mark.parametrize("width", ["default", 16])
@pytest.mark.parametrize("family", sorted(AFTER_JOIN))
def test_a_joined_row_decodes_its_solo_tokens(exact, family, width):
    res, stderr = exact
    solo = res[f"{family} {width} solo"]
    assert solo["error"] is None
    assert [len(t) for t in solo["tokens"]] == [MAX_TOKENS] * 2
    for scenario in ("join", "together"):
        got = res[f"{family} {width} {scenario}"]
        assert got["error"] is None, scenario
        assert got["rows"] == 2, scenario
        assert got["tokens"] == solo["tokens"], scenario
        assert got["after_join"] == AFTER_JOIN[family], scenario
    if family == "minimax_m3":
        # The joined rows select blocks from their own index streams; none
        # falls back to dense attention.
        assert res[f"{family} {width} join"]["msa_joined"] > 0
        assert "running DENSE attention" not in stderr


@pytest.fixture(scope="module")
def kv():
    return _run("kv")


def test_m3_kv_bits_packs_the_plain_layers_and_keeps_the_msa_rows(kv):
    """MiniMax-M3 with KV bits on: the policy holds the MSA layers fp16
    and packs the plain one. The batch constructor raised on the MSA layers
    for every request, one alone included, since KV bits skip the
    single-row build."""
    res, stderr = kv
    solo, both = (res[f"minimax_m3 kv8 {sc}"] for sc in ("solo", "together"))
    for got in (solo, both):
        assert got["error"] is None
        assert got["policy"] == ["partial", "partial"]
        assert got["kv_bits"] == 8
        assert got["one_row"] == ["BatchQuantizedKVCache", "MSAKVCache",
                                  "MSAKVCache"]
        assert got["quantized_1"] == [0]
    assert [len(t) for t in solo["tokens"]] == [MAX_TOKENS] * 2
    assert both["rows"] == 2
    assert both["tokens"] == solo["tokens"]
    assert both["after_join"] == ["BatchQuantizedKVCache", "BatchMSAKVCache",
                                  "BatchMSAKVCache"]
    assert both["quantized_2"] == [0]
    assert both["msa_joined"] > 0
    assert "running DENSE attention" not in stderr


def test_m31_kv_bits_drops_to_fp16(kv):
    """MiniMax-M3.1 carries MSA on every layer: nothing packs, so the
    policy drops KV bits and the model serves as with them off."""
    res, _ = kv
    plain = res["minimax_m31 plain solo"]
    for sc in ("solo", "together"):
        got = res[f"minimax_m31 kv8 {sc}"]
        assert got["error"] is None, sc
        assert got["policy"] == ["dropped", "dropped"], sc
        assert got["kv_bits"] is None, sc
        assert got["tokens"] == plain["tokens"], sc


@pytest.mark.parametrize("family", ["hy_v4", "minimax_m3", "minimax_m31",
                                    "qwen4_exp"])
def test_kvarn_on_a_model_with_row_state_serves(kv, family):
    """KV_QUANT_SCHEME=kvarn keeps kv_bits on the generator, so a request
    alone builds its cache through the batch constructor, which raised on
    MSA, QSA and Hy4 layers. One row of them is now the cache itself."""
    res, _ = kv
    plain = res[f"{family} plain solo"]
    assert plain["error"] is None
    for sc in ("solo", "together"):
        got = res[f"{family} kvarn6 {sc}"]
        assert got["error"] is None, sc
        assert got["kv_bits"] == 6, sc
        assert got["tokens"] == plain["tokens"], sc
    assert res[f"{family} kvarn6 together"]["rows"] == 2


def _kq_route():
    import mlx.core as mx

    try:
        import mlx_kquant as kq
    except ImportError:
        return False
    return (mx.metal.is_available()
            and not os.environ.get("KQUANT_FORCE_CPU")
            and hasattr(kq, "dsa_indexer_score_decode"))


@pytest.mark.skipif(not _kq_route(), reason="needs the GPU kq selection route")
def test_hy4_join_on_the_kq_selection_route():
    """The padded batch handed the route an array of row offsets, which it
    refuses with a TypeError, at the first joined step past the budget."""
    res, _ = _run("kq")
    solo, got = res["hy_v4 kq solo"], res["hy_v4 kq join"]
    assert solo["error"] is None
    assert [len(t) for t in solo["tokens"]] == [KQ_TOKENS] * 2
    assert got["error"] is None
    assert got["rows"] == 2
    assert got["after_join"] == AFTER_JOIN["hy_v4"]
    assert got["tokens"] == solo["tokens"]
    assert got["kq_joined"] > 0
