"""Requests admitted together on a model whose cache stack has no batch
form prefill one at a time, then decode together.

MiniMax-M3 with MSA (MSAKVCache) and Hy4 (HyV4KVCache) build caches that
refuse mlx-vlm's batch constructor, so a prompt batch of two rows raised
and every request in flight failed. Two settings formed one: a decode
batch above the prefill width of 8 (GMLX_DECODE_BATCH=16 here), and on the
checkpoint tier a group of short-lived rows, at any width.
Qwen3.8-Flash-Next (QSAKVCache) has a batch form (BatchQSAKVCache): served
engines keep its normal prompt batches at 1 row, while short-lived rows on
the checkpoint tier still prefill as one batch.

A child installs the server's patches as ``gmlx serve`` does, builds each
engine with the server's ``ResponseGenerator._new_batch_gen`` on a
ResponseGenerator shell, and inserts and steps as the serve loop does
(test_cancel_cleanup). A child, because the engines run under every serve
patch and the process keeps what they leave.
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

tests = sys.argv[1]
# The tests folder too: the model test modules import its helpers.
sys.path.insert(0, tests)
for sub in ("models", "load"):
    sys.path.insert(0, os.path.join(tests, sub))
os.environ["GMLX_PREFILL_DECAY"] = "0"
os.environ["GMLX_CB_PHASE"] = "0"
os.environ.pop("GMLX_POOLED_PREFILL_B1", None)

import mlx.core as mx
import mlx.nn as nn

import gmlx.serve.patches as sp
import gmlx.spec.engine as engine
from gmlx._vendor.mlx_vlm.utils import StoppingCriteria
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.config import build_config
from gmlx.models.vlm_text_only import TextOnlyModel
from gmlx.serve.row_sampling import RowSettings

sp.install_server_patches(build_config({"server": {}}),
                          reload_fn=lambda *a, **k: None)
engine._SPEC_APC_CKPT_DISABLED = False
GEN = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")

WIDTHS = []
_init = ar.PromptProcessingBatch.__init__


def _spy(batch, *a, **k):
    WIDTHS.append(len(k.get("uids", a[1] if len(a) > 1 else ())))
    _init(batch, *a, **k)


ar.PromptProcessingBatch.__init__ = _spy
# Long enough that the first request still decodes when the second,
# prefilled after it in chunks of 16, joins.
MAX_TOKENS = 12


def minimax_m3():
    from test_minimax_m3_msa import _model
    return _model(), 100


def hy_v4():
    from test_hy_v4_model import _model
    return _model(), 32


def qwen4_exp():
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
    return m, 50


def shell(model, manager):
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
    rg.apc_manager = manager
    rg.draft_model = rg.draft_kind = None
    rg.prefill_step_size = 16
    return rg


def serve_together(build, width, apc, short):
    """Two requests inserted before the first step, as two that arrive
    together, stepped until both finish."""
    if width is None:
        os.environ.pop("GMLX_DECODE_BATCH", None)
    else:
        os.environ["GMLX_DECODE_BATCH"] = str(width)
    model, vocab = build()
    members = set()
    for c in model.make_cache():
        members.update(type(m).__name__ for m in getattr(c, "caches", (c,)))
    manager = None
    if apc:
        manager = GmlxAPCManager(num_blocks=256, block_size=16)
        manager._disk_min_free_ram_bytes = 0
    rg = shell(model, manager)
    WIDTHS.clear()
    gen = rg._new_batch_gen(GEN.GenerationArguments(temperature=0.0),
                            mx.default_stream(mx.default_device()))
    out = {"members": sorted(members), "ckpt": bool(
        getattr(gen, "_kq_ckpt_tier", False)), "error": None}
    got, most = {}, 0
    try:
        for seed in (1, 2):
            prompt = [(seed * 7 + 3 * j) % (vocab - 2) + 1 for j in range(40)]
            feats = rg.model.get_input_embeddings(
                mx.array([prompt]), None).to_dict()
            kw = {k: v for k, v in feats.items() if v is not None}
            if manager is not None:
                kw["_apc_semantic_hash"] = 0
            gen.insert([prompt], MAX_TOKENS, prompt_kwargs=[kw],
                       row_settings=[RowSettings(short_lived=short)])
        while gen.has_work:
            for r in gen.next()[1]:
                got.setdefault(r.uid, []).append(int(r.token))
            most = max(most, len(gen._generation_batch))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        gen.close()
    out.update(tokens=sorted(len(t) for t in got.values()), most=most,
               prompt_rows=list(WIDTHS))
    return out


builds = {"minimax_m3": minimax_m3, "hy_v4": hy_v4, "qwen4_exp": qwen4_exp}
res = {f"wide {name}": serve_together(b, 16, False, False)
       for name, b in builds.items()}
res["short qwen4_exp"] = serve_together(qwen4_exp, None, True, True)
print(json.dumps(res))
'''

MAX_TOKENS = 12
REFUSING = {"minimax_m3": "MSAKVCache", "hy_v4": "HyV4KVCache"}


@pytest.fixture(scope="module")
def child():
    tests = str(Path(__file__).resolve().parents[1])
    r = subprocess.run([sys.executable, "-c", CHILD, tests],
                       capture_output=True, text=True, env=dict(os.environ),
                       timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("family", sorted(REFUSING))
def test_requests_admitted_together_under_a_wide_decode_batch(child, family):
    got = child[f"wide {family}"]
    assert REFUSING[family] in got["members"]
    assert got["error"] is None
    assert got["tokens"] == [MAX_TOKENS] * 2
    assert got["prompt_rows"] == [1, 1]
    # The decode side is unchanged: the rows join one batch.
    assert got["most"] == 2


def test_qsa_requests_admitted_together_stay_one_row_when_served(child):
    """On a default served engine at GMLX_DECODE_BATCH=16, decoupled
    prefill clamping keeps prompt batches at 1 row while decoding both
    rows together."""
    got = child["wide qwen4_exp"]
    assert "QSAKVCache" in got["members"]
    assert got["error"] is None
    assert got["tokens"] == [MAX_TOKENS] * 2
    assert got["prompt_rows"] == [1, 1]
    assert got["most"] == 2


def test_short_lived_rows_on_the_checkpoint_tier(child):
    """Two short-lived rows on Qwen3.8-Flash-Next with the prompt cache on,
    at the default decode width: the checkpoint tier groups them into one
    prompt batch."""
    got = child["short qwen4_exp"]
    assert got["ckpt"]
    assert got["error"] is None
    assert got["tokens"] == [MAX_TOKENS] * 2
    assert got["prompt_rows"] == [2]
    assert got["most"] == 2
