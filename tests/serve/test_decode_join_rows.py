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

A child installs the server's patches as ``gmlx serve`` does and drives
the server's ``ResponseGenerator._new_batch_gen`` on a ResponseGenerator
shell (test_prompt_batch_refusal). The token comparison runs on the CPU
device: a batched float32 matmul on the GPU rounds differently from a
one-row one, and a top-k key selection can turn that into another token.
The kq route runs on the GPU at the route's shapes, where a solo run does
not repeat its own tokens exactly, so that run checks that every request
finishes on the row forms.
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
for sub in ("models", "load"):
    sys.path.insert(0, os.path.join(tests, sub))
os.environ["GMLX_PREFILL_DECAY"] = "0"
os.environ["GMLX_CB_PHASE"] = "0"
os.environ.pop("GMLX_POOLED_PREFILL_B1", None)

import gmlx  # noqa: F401
import mlx.core as mx

if mode == "exact":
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


def serve(build, width, scenario, lengths, max_tokens, step):
    """``solo``: each request alone, one after the other. ``join``: the
    second inserted once the first decodes. ``together``: both inserted
    before the first step."""
    if width is None:
        os.environ.pop("GMLX_DECODE_BATCH", None)
    else:
        os.environ["GMLX_DECODE_BATCH"] = str(width)
    model, vocab = build()
    rg = shell(model, step)
    gen = rg._new_batch_gen(GEN.GenerationArguments(temperature=0.0),
                            mx.default_stream(mx.default_device()))
    got, out = {}, {"error": None, "after_join": None, "rows": 0}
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
else:
    # Past the key budget of 512 on both rows, with different offsets.
    got = serve(hy_v4_kq, None, "join", (560, 600), KQ_TOKENS, 256)
    got.update(SEEN)
    res["hy_v4 kq join"] = got
print(json.dumps(res))
'''

MAX_TOKENS = 16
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
    got = res["hy_v4 kq join"]
    assert got["error"] is None
    assert got["rows"] == 2
    assert got["after_join"] == AFTER_JOIN["hy_v4"]
    assert [len(t) for t in got["tokens"]] == [16, 16]
    assert got["kq_joined"] > 0
