"""A split over a follower in a process of its own: a child node on
loopback (``gmlx.cluster._testnode``) loads its segment of a minted GGUF
from the file, and the split's logits equal the whole model's through
prefill and decode at one row and at three, with a row joined and rows
filtered. A Qwen3.5 file, gated delta layers beside attention, does the
same, and an exact prefix copy of a prefill restores and decodes as the
whole model's. Killing the child fails the next forward with a link error of
the link's own, not a deadline that ran out, and breaks the split. A
GGUF pushed to a child with no copy of it lands in its push folder, and
the split then loads the child's layers from that copy. The
child's load line says how long the count its LOAD reports stood still at
the end of the load, with the populate and without it. A Mac whose split
has started to build coordinates it whatever the node ids: the other
Mac, a child of its own, is answered E_COORDINATOR and loads the model
as it does without a cluster. A build publishes its split to the
engine's thread through a process global, which two pools in one
process would share. CPU only."""
from __future__ import annotations

import importlib
import os
import re
import select
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import mlx.core as mx

import gmlx
from gmlx.cluster.cache import RemoteSegmentCache
from gmlx.cluster.errors import ClusterLinkError
from gmlx.cluster import push
from gmlx.cluster.identity import gguf_identity
from gmlx.cluster.link import open_link
from gmlx.cluster.listener import LOOPBACK
from gmlx.cluster.transport import TcpTransport
from gmlx.config import ModelClusterCfg
from gmlx.load.loader import load_model
from split_macs import Mac, Spec, pair_both, segments, wont_fit
from test_loader_api import _mint_tiny_llama
from test_split_conformance import merged_rows

pytestmark = pytest.mark.host_gb(64)

ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
ALWAYS = ModelClusterCfg(split="always", cuts=(2,))
PINNED = ModelClusterCfg(cuts=(2,))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(gmlx.__file__)))
P1 = [5, 9, 30, 41, 7, 60, 12]
P2 = [3, 8, 22, 17, 50, 2, 33]
P3 = [14, 27, 4, 55, 9]
LOAD_LINE = re.compile(r"cluster: layers 2-4 of tiny\.gguf loaded in ([0-9.]+) s; the populate "
                       r"counted (\d+) tensor bytes, and the count stood still for the last "
                       r"([0-9.]+) s")


@pytest.fixture(scope="module")
def gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("two") / "tiny.gguf"
    _mint_tiny_llama(str(path), q8_0=True, untied=True, layers=4)
    return str(path), gguf_identity(str(path))


def _mint_qwen35(path, layers=4):
    """A Qwen3.5 GGUF of float32 tensors: gated delta layers, then full
    attention on every fourth."""
    from gguf import GGUFWriter
    from tokenizers import pre_tokenizers

    hid, ffn, heads, kv, hd = 64, 128, 4, 2, 32
    hk, hv, dk, dv, conv = 2, 4, 16, 16, 4
    inner, qkv = hv * dv, 2 * hk * dk + hv * dv
    arch = "qwen35"
    toks = ["<s>", "</s>", "<pad>", *sorted(pre_tokenizers.ByteLevel.alphabet()), "He", "wo"]
    w = GGUFWriter(path, arch)
    for key, value in (("embedding_length", hid), ("block_count", layers),
                       ("attention.head_count", heads), ("attention.head_count_kv", kv),
                       ("attention.key_length", hd), ("attention.value_length", hd),
                       ("feed_forward_length", ffn), ("context_length", 1024),
                       ("full_attention_interval", 4), ("rope.dimension_count", hd // 4),
                       ("ssm.conv_kernel", conv), ("ssm.group_count", hk),
                       ("ssm.inner_size", inner), ("ssm.state_size", dk),
                       ("ssm.time_step_rank", hv)):
        w.add_uint32(f"{arch}.{key}", value)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_array(f"{arch}.rope.dimension_sections", [2, 1, 1, 0])
    w.add_float32(f"{arch}.rope.freq_base", 10000000.0)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen35")
    w.add_array("tokenizer.ggml.tokens", toks)
    w.add_array("tokenizer.ggml.merges", ["H e", "w o"])
    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (len(toks) - 3))
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    rng = np.random.default_rng(0)

    def t(name, *shape, scale=0.1):
        a = rng.standard_normal(shape).astype(np.float32) * scale
        if name.endswith("norm.weight"):
            a = 1.0 + a
        if name.endswith("ssm_a"):
            a = -np.exp(a)
        w.add_tensor(name, a)

    t("token_embd.weight", len(toks), hid)
    t("output_norm.weight", hid)
    t("output.weight", len(toks), hid)
    for i in range(layers):
        t(f"blk.{i}.attn_norm.weight", hid)
        t(f"blk.{i}.post_attention_norm.weight", hid)
        if (i + 1) % 4:
            t(f"blk.{i}.attn_qkv.weight", qkv, hid)
            t(f"blk.{i}.attn_gate.weight", inner, hid)
            t(f"blk.{i}.ssm_a", hv)
            t(f"blk.{i}.ssm_alpha.weight", hv, hid)
            t(f"blk.{i}.ssm_beta.weight", hv, hid)
            t(f"blk.{i}.ssm_conv1d.weight", qkv, conv, scale=0.5)
            t(f"blk.{i}.ssm_dt.bias", hv)
            t(f"blk.{i}.ssm_norm.weight", dv)
            t(f"blk.{i}.ssm_out.weight", hid, inner)
        else:
            t(f"blk.{i}.attn_q.weight", heads * hd * 2, hid)
            t(f"blk.{i}.attn_k.weight", kv * hd, hid)
            t(f"blk.{i}.attn_v.weight", kv * hd, hid)
            t(f"blk.{i}.attn_output.weight", hid, heads * hd)
            t(f"blk.{i}.attn_q_norm.weight", hd)
            t(f"blk.{i}.attn_k_norm.weight", hd)
        t(f"blk.{i}.ffn_gate.weight", ffn, hid)
        t(f"blk.{i}.ffn_up.weight", ffn, hid)
        t(f"blk.{i}.ffn_down.weight", hid, ffn)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _mint_deepseek4(path):
    """A DeepSeek-V4 GGUF of float32 tensors, four layers of a residual of
    four streams: a window layer, two pooled layers between which the
    sparse path engages, and token-id routing in layers 0 to 2. Each
    tensor's name is its parameter's under the loader's own name map."""
    import re

    from gguf import GGUFWriter
    from mlx.utils import tree_flatten
    from tokenizers import pre_tokenizers

    from gmlx.load import remap
    from gmlx.load.config_synth import synthesize_config
    from gmlx.load.loader import build_model
    from test_config_synth import _deepseek4_meta

    toks = ["<s>", "</s>", "<pad>", *sorted(pre_tokenizers.ByteLevel.alphabet()), "He", "wo"]
    arch = "deepseek4"
    meta = {k: v for k, v in _deepseek4_meta().items() if not k.startswith("tokenizer.")}
    meta.update({f"{arch}.block_count": 4, f"{arch}.attention.compress_ratios": [0, 4, 128, 4, 0],
                 f"{arch}.attention.sliding_window": 4, f"{arch}.attention.indexer.top_k": 1,
                 f"{arch}.hash_layer_count": 3, f"{arch}.vocab_size": len(toks),
                 f"{arch}.swiglu_clamp_exp": [10.0] * 5})
    cfg = synthesize_config(meta, tensor_shapes={"output.weight": [64, len(toks)]})
    mx.random.seed(3)
    model, _ = build_model(cfg)
    names = {"model.embed_tokens.weight": "token_embd.weight",
             "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
    rules = []
    for pat, target, how in remap.ARCH_PRIORITY_OVERRIDES["DEEPSEEK4"]:
        name = pat.pattern[1:-1].replace(r"(\d+)", "{bid}").replace("\\.", ".")
        if target and how == "passthrough" and not set(name) & set("()[]|?*+\\^$"):
            rules.append((re.compile(re.escape(target).replace(r"\{bid\}", r"(?P<bid>\d+)")
                                     + "$"), name))
    w = GGUFWriter(path, arch)
    for k, v in meta.items():
        if k == "general.architecture":
            continue
        add = (w.add_bool if isinstance(v, bool) else w.add_uint32 if isinstance(v, int)
               else w.add_float32 if isinstance(v, float)
               else w.add_string if isinstance(v, str) else w.add_array)
        add(k, v)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_array("tokenizer.ggml.tokens", toks)
    w.add_array("tokenizer.ggml.merges", ["H e", "w o"])
    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (len(toks) - 3))
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    for k, v in tree_flatten(model.parameters()):
        # Random hyper-connection, router and sink tables, which start at 0.
        if k.endswith("tid2eid"):
            v = mx.random.randint(0, cfg["n_routed_experts"], v.shape).astype(v.dtype)
        elif v.dtype == mx.float32 and not mx.any(v).item():
            v = mx.random.normal(v.shape) * 0.02
        name = names.get(k) or next(n.format(**m.groupdict()) for rx, n in rules
                                    if (m := rx.match(k)))
        w.add_tensor(name, np.array(v))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.fixture(scope="module")
def deepseek4_gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("two-ds4") / "tiny.gguf"
    _mint_deepseek4(str(path))
    return str(path)


_NEMOCHONK_LAYERS = 6
_NEMOCHONK_LONG = [(i * 37 + 11) % 300 for i in range(2300)]


def _mint_nemochonk(path):
    """A quantized Q8_0 NemoChonk GGUF (D=256, 6 trunk layers + blk.6 MTP):
    dense GDP, attention-only GDP, attention-only Sparse MQA, MoE GDP,
    MoE Sparse MQA and MoE GDP, with indexer top_k=512 so long prompts
    exercise the sparse attention path through the real loader."""
    from gguf import GGUFWriter, GGMLQuantizationType, quants
    from mlx.utils import tree_flatten
    from tokenizers import pre_tokenizers

    from gmlx.load import remap
    from gmlx.load.config_synth import synthesize_config
    from gmlx.load.loader import build_model
    from test_config_synth import _nemochonk_meta

    toks = ["<s>", "</s>", "<pad>", *sorted(pre_tokenizers.ByteLevel.alphabet()), "He", "wo"]
    toks += [f"zz{i}" for i in range(320 - len(toks))]
    arch = "nemochonk"
    dim = 256
    n_layers = _NEMOCHONK_LAYERS
    meta = {k: v for k, v in _nemochonk_meta().items() if not k.startswith("tokenizer.")}
    meta.update({
        f"{arch}.vocab_size": len(toks),
        f"{arch}.embedding_length": dim,
        f"{arch}.block_count": n_layers + 1,
        f"{arch}.feed_forward_length": [512, 0, 0, 0, 0, 0, 0],
        f"{arch}.attention.head_count_kv": [0, 0, 1, 0, 1, 0, 1],
        f"{arch}.expert_feed_forward_length": [0, 0, 0, 96, 96, 96, 96],
        f"{arch}.attention.key_length": 32,
        f"{arch}.attention.value_length": 32,
        f"{arch}.attention.indexer.key_length": 128,
        f"{arch}.attention.indexer.head_count": 4,
        f"{arch}.attention.indexer.top_k": 512,
        f"{arch}.moe_latent_size": 64,
        f"{arch}.ssm.state_size": 16,
        f"{arch}.ssm.inner_size": 64,
    })
    cfg = synthesize_config(
        meta,
        tensor_shapes={
            "output.weight": [dim, len(toks)],
            "blk.0.attn_k.weight": [dim, 3 * 2 * 16],
            f"blk.{n_layers}.ffn_pre_exp_norm.weight": [dim],
        },
    )
    mx.random.seed(3)
    model, _ = build_model(cfg)
    rules = []
    for pat, target, _how in remap.ARCH_PRIORITY_OVERRIDES["NEMOCHONK"]:
        if not target:
            continue
        name = pat.pattern[1:-1].replace(r"(\d+)", "{bid}").replace(r"(?:\.weight)?", "")
        name = (
            name.replace("(?:attn_q_b|wq_b)", "attn_q_b")
            .replace("(?:attn_k|wk)", "attn_k")
            .replace("\\.", ".")
        )
        rules.append((
            re.compile(re.escape(target).replace(r"\{bid\}", r"(?P<bid>\d+)") + "$"),
            name,
        ))
    w = GGUFWriter(path, arch)
    for k, v in meta.items():
        if k == "general.architecture":
            continue
        add = (w.add_bool if isinstance(v, bool) else w.add_uint32 if isinstance(v, int)
               else w.add_float32 if isinstance(v, float)
               else w.add_string if isinstance(v, str) else w.add_array)
        add(k, v)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_array("tokenizer.ggml.tokens", toks)
    w.add_array("tokenizer.ggml.merges", ["H e", "w o"])
    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (len(toks) - 3))
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    qt = GGMLQuantizationType.Q8_0

    def put(name, arr):
        if (arr.ndim >= 2 and arr.shape[-1] % 32 == 0
                and ".hc_" not in name and "conv1d" not in name):
            w.add_tensor(name, quants.quantize(arr, qt), raw_dtype=qt)
        else:
            w.add_tensor(name, arr)

    for k, v in tree_flatten(model.parameters()):
        if not mx.any(v).item():
            v = mx.random.normal(v.shape) * 0.02
        elif ".hc." in k or k.endswith("hc_head_read"):
            v = v + mx.random.normal(v.shape) * 0.05
        name = next(x.format(**m.groupdict()) for rx, x in rules if (m := rx.match(k)))
        arr = np.array(v).astype(np.float32)
        if "conv1d" in name:
            arr = arr[..., 0]
        put(name, arr)
        # MTP block at blk.{n_layers} shares layer 4's shape (Sparse MQA + MoE).
        if k.startswith("model.layers.4."):
            put(name.replace("blk.4.", f"blk.{n_layers}."), arr)
    rng = np.random.default_rng(1)
    for x, shape in (
        ("eh_proj", (dim, 2 * dim)),
        ("enorm", (dim,)),
        ("hnorm", (dim,)),
        ("shared_head_norm", (dim,)),
    ):
        put(f"blk.{n_layers}.nextn.{x}.weight", rng.normal(size=shape).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@pytest.fixture(scope="module")
def nemochonk_gguf(tmp_path_factory):
    import process_state

    path = tmp_path_factory.mktemp("two-nemo") / "tiny.gguf"
    state = process_state.capture()
    try:
        _mint_nemochonk(str(path))
    finally:
        process_state.hold(state)
        process_state.restore(state)
    return str(path)


def _long_nemochonk_row(model):
    """Chunked prefill past indexer_top_k=512, decode steps, a second chunk
    and a final decode."""
    c = model.make_cache()
    outs = []
    for a in range(0, len(_NEMOCHONK_LONG), 512):
        outs.append(_step(model, [_NEMOCHONK_LONG[a:a + 512]], c))
    for tok in (11, 19, 40, 7, 8):
        outs.append(_step(model, [[tok]], c))
    outs.append(_step(model, [_NEMOCHONK_LONG[:130]], c))
    outs.append(_step(model, [[3]], c))
    return outs


@pytest.fixture(scope="module")
def nemochonk_whole_ref(nemochonk_gguf):
    """Whole-model reference outputs for the minted NemoChonk GGUF, computed
    once for the module."""
    import process_state

    state = process_state.capture()
    try:
        whole, _, _ = load_model(nemochonk_gguf)
        ref = (
            whole.args,
            _long_nemochonk_row(whole),
            merged_rows(whole, _step),
            _restored(whole),
        )
        del whole
    finally:
        process_state.hold(state)
        process_state.restore(state)
    return ref


@pytest.fixture(scope="module")
def qwen35_gguf(tmp_path_factory):
    path = tmp_path_factory.mktemp("two-q35") / "tiny.gguf"
    _mint_qwen35(str(path))
    return str(path)


def _child(tmp_path, home, folder, warm, *, name="beta", coordinate=False, takes_push=False):
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path / "child-data"),
               PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH"))
                                          if p))
    env.pop("GMLX_CLUSTER_LOG", None)
    if warm is not None:
        env["GMLX_RESIDENCY_WARM"] = warm
    else:
        env.pop("GMLX_RESIDENCY_WARM", None)
    err = open(tmp_path / "child.log", "wb")
    # The minted file is in the page cache, which the populate skips.
    populate = ["--read-resident"] if warm is None else []
    makes = ["--coordinate", "--cut", "2"] if coordinate else []
    if takes_push:
        makes += ["--push-dir", folder, "--push-reserve-gb", "0"]
    proc = subprocess.Popen(
        [sys.executable, "-m", "gmlx.cluster._testnode", "--home", str(home.path),
         "--name", name, "--dir", folder, *populate, *makes],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env)
    err.close()
    ready, _, _ = select.select([proc.stdout], [], [], 120)
    line = proc.stdout.readline().decode() if ready else ""
    if not line.startswith("port "):
        proc.kill()
        proc.wait(30)
        pytest.fail(f"the child node did not start: {line!r}\n"
                    f"{(tmp_path / 'child.log').read_text()[-2000:]}")
    return proc, int(line.split()[1])


def _step(model, toks, caches):
    out = model(mx.array(toks), cache=caches)
    out = getattr(out, "logits", out)
    mx.eval(out)
    return out


def _one_row(model):
    caches = model.make_cache()
    outs = [_step(model, [P1], caches)]
    for tok in (11, 19, 40):
        outs.append(_step(model, [[tok]], caches))
    return outs


def _three_rows(model):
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


def _restored(model):
    """One row's prefill, its row snapshot stored as an exact prefix, and
    decode steps on the copy a lookup restores, as the serve path runs
    them. On a split the copy's remote segment is a clone on the
    follower."""
    from gmlx.cache.apc_manager import GmlxAPCManager
    from gmlx.cache.snapshot import row_snapshot

    prompt = P1 + P2 + P3
    caches = model.make_cache()
    outs = [_step(model, [prompt], caches)]
    snap = row_snapshot(caches, 0)
    assert snap is not None
    man = GmlxAPCManager(num_blocks=8, block_size=16)
    assert man.store_exact_cache(prompt, snap)
    restored, n = man.lookup_exact_cache(prompt + [11])
    assert n == len(prompt)
    for c, r, s in zip(caches, restored, snap):
        if isinstance(c, RemoteSegmentCache):
            assert r.handle not in (None, c.handle, s.handle)
    for tok in (11, 19, 40):
        outs.append(_step(model, [[tok]], restored))
    return outs


def _same(want, got, what):
    assert len(want) == len(got), what
    for i, (u, v) in enumerate(zip(want, got)):
        assert u.shape == v.shape and u.dtype == v.dtype and mx.array_equal(u, v), (
            f"{what} step {i}"
        )


def test_a_follower_in_its_own_process_runs_a_hybrid_split_as_the_whole_model(
        make_node, qwen35_gguf, tmp_path):
    """Layers 2-4 on the follower: a gated delta layer and an attention
    layer, so its segment holds recurrent and KV caches."""
    path = qwen35_gguf
    folder = os.path.dirname(path)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, folder, "0")
    alpha = None
    try:
        a.home.update_address(a.home.find("beta").node_id, LOOPBACK, port)
        alpha = Mac(a, [folder])
        split = alpha.acquire(path, Spec(cluster=ALWAYS)).split
        assert split is not None and split.plan.nodes == ("alpha", "beta")
        assert type(split.trunk).__name__ == "Qwen3_5TextModel"
        assert [split.adapter.kind(split.trunk, i) for i in range(4)] == \
            ["ssm", "ssm", "ssm", "full"]
        whole, _, _ = load_model(path)
        _same(_one_row(whole), _one_row(split.owner), "one row")
        _same(_three_rows(whole), _three_rows(split.owner), "three rows")
        _same(_restored(whole), _restored(split.owner), "restored")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
        proc.stdin.close()
        if alpha is not None:
            alpha.close()


def test_a_follower_in_its_own_process_runs_a_wide_residual_split_as_the_whole_model(
        make_node, deepseek4_gguf, tmp_path, monkeypatch):
    """Layers 2-4 on the follower: the hidden state crosses as four
    streams, and the token ids ride with it for the layer that routes by
    them. Three rows prefill one at a time and merge, as the engine runs
    a model with pooled caches."""
    # Both processes run float32: the expert matmul on the CPU takes no other.
    monkeypatch.setenv("GMLX_ACTIVATION_DTYPE", "float32")
    path = deepseek4_gguf
    folder = os.path.dirname(path)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, folder, "0")
    alpha = None
    try:
        a.home.update_address(a.home.find("beta").node_id, LOOPBACK, port)
        alpha = Mac(a, [folder])
        split = alpha.acquire(path, Spec(cluster=ALWAYS)).split
        assert split is not None and split.plan.nodes == ("alpha", "beta")
        assert type(split.trunk).__name__ == "DeepseekV4Model"
        assert split.spec.hidden_rank == 4 and split.spec.carry_roles == ("input_ids",)
        assert split.trunk.args.num_hash_layers == 3
        whole, _, _ = load_model(path)
        _same(_one_row(whole), _one_row(split.owner), "one row")
        _same(merged_rows(whole, _step), merged_rows(split.owner, _step), "three rows")
        _same(_restored(whole), _restored(split.owner), "restored")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
        proc.stdin.close()
        if alpha is not None:
            alpha.close()


_NEMOCHONK_CASES = (
    [((c,), ("alpha", "beta")) for c in range(1, _NEMOCHONK_LAYERS)]
    + [((2,), ("beta", "alpha")), ((4,), ("beta", "alpha"))]
)


@pytest.mark.parametrize(
    "cuts,nodes",
    _NEMOCHONK_CASES,
    ids=[f"{n[0]}-cut{c[0]}" for c, n in _NEMOCHONK_CASES],
)
def test_a_nemochonk_gguf_split_matches_the_whole_model_across_cuts_and_coordinator_positions(
        make_node, nemochonk_gguf, nemochonk_whole_ref, cuts, nodes):
    """A quantized Q8_0 NemoChonk GGUF (with an MTP block that splits skip)
    loaded across two nodes matches the whole model bit for bit at every cut
    and with coordinator first or last: chunked sparse prefill past top_k=512,
    merged multi-row decode, and exact prefix restore."""
    from helpers import _real_apple_gpu
    from gmlx.models.nemochonk import model as nm

    whole_args, want_long, want_merged, want_restored = nemochonk_whole_ref
    if _real_apple_gpu():
        assert nm._sparse_prefill_ready(whole_args)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    folder = os.path.dirname(nemochonk_gguf)
    alpha, beta = Mac(a, [folder]), Mac(b, [folder])
    try:
        split = alpha.acquire(
            nemochonk_gguf,
            Spec(cluster=ModelClusterCfg(split="always", cuts=cuts, nodes=nodes)),
        ).split
        assert split is not None
        assert split.plan.nodes == nodes and split.plan.cuts == cuts
        assert type(split.trunk).__name__ == "NemochonkModel"
        assert split.spec.n_layers == _NEMOCHONK_LAYERS
        assert split.spec.hidden_rank == 4
        _same(want_long, _long_nemochonk_row(split.owner), "long row")
        _same(want_merged, merged_rows(split.owner, _step), "merged rows")
        _same(want_restored, _restored(split.owner), "restored")
    finally:
        alpha.close()
        beta.close()


def test_a_follower_in_its_own_process_runs_a_nemochonk_gguf_split_as_the_whole_model(
        make_node, nemochonk_gguf, nemochonk_whole_ref, tmp_path):
    """Quantized Q8_0 NemoChonk GGUF across two OS processes: layers 2-6 on
    the child follower, verifying 3-stream fp32 hops, merged rows and exact
    prefix restore."""
    _, _, want_merged, want_restored = nemochonk_whole_ref
    path = nemochonk_gguf
    folder = os.path.dirname(path)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, folder, "0")
    alpha = None
    try:
        a.home.update_address(a.home.find("beta").node_id, LOOPBACK, port)
        alpha = Mac(a, [folder])
        split = alpha.acquire(path, Spec(cluster=ALWAYS)).split
        assert split is not None and split.plan.nodes == ("alpha", "beta")
        assert type(split.trunk).__name__ == "NemochonkModel"
        assert split.spec.hidden_rank == 4 and split.spec.carry_roles == ("act_dtype",)
        _same(want_merged, merged_rows(split.owner, _step), "merged rows")
        _same(want_restored, _restored(split.owner), "restored")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
        proc.stdin.close()
        if alpha is not None:
            alpha.close()


@pytest.mark.parametrize("warm", [None, "0"], ids=["populate", "no-populate"])
def test_a_follower_in_its_own_process_runs_the_split_as_the_whole_model(
        make_node, gguf, tmp_path, warm):
    path = gguf[0]
    folder = os.path.dirname(path)
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, folder, warm)
    alpha = None
    try:
        beta = a.home.find("beta")
        a.home.update_address(beta.node_id, LOOPBACK, port)
        alpha = Mac(a, [folder])
        entry = alpha.acquire(path, Spec(cluster=ALWAYS))
        split = entry.split
        assert split is not None and split.plan.nodes == ("alpha", "beta")
        whole, _, _ = load_model(path)
        _same(_one_row(whole), _one_row(split.owner), "one row")
        _same(_three_rows(whole), _three_rows(split.owner), "three rows")
        proc.kill()
        proc.wait(30)
        t0 = time.monotonic()
        with pytest.raises(ClusterLinkError) as e:
            _one_row(split.owner)
        took = time.monotonic() - t0
        # The link's own error: no deadline ran out, the link's
        # (timed_out) or the transport's (transport.py).
        assert not e.value.timed_out, str(e.value)
        assert "deadline passed" not in str(e.value) and "no answer in" not in str(e.value)
        assert split.broken is not None and split.broken.startswith("beta: ")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
        proc.stdin.close()
        if alpha is not None:
            alpha.close()
    log = (tmp_path / "child.log").read_text()
    (got,) = LOAD_LINE.findall(log)
    loaded_s, nbytes, still_s = float(got[0]), int(got[1]), float(got[2])
    assert (nbytes > 0) is (warm is None)
    assert loaded_s >= 0 and still_s >= 0
    print(f"segment load, {'populate' if warm is None else 'GMLX_RESIDENCY_WARM=0'}: "
          f"{loaded_s:.2f} s, {nbytes} bytes counted, still for the last {still_s:.2f} s; "
          f"the forward after the kill failed in {took:.2f} s")


def test_a_gguf_pushed_to_a_follower_in_its_own_process_serves_its_split(
        make_node, gguf, tmp_path):
    """The child has no copy of the file and an empty push folder. The
    push lands the file there under its name, a second push sends
    nothing, and the split loads the child's layers from the pushed copy
    and runs as the whole model."""
    path = gguf[0]
    pushed = tmp_path / "pushed"
    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, str(pushed), "0", takes_push=True)
    alpha = None
    try:
        beta = a.home.find("beta")
        a.home.update_address(beta.node_id, LOOPBACK, port)
        sent = []
        for _ in range(2):
            link = open_link(TcpTransport(), LOOPBACK, port, peer=a.home.find("beta"),
                             mine=a.mine())
            try:
                sent.append(push.send(link, path))
            finally:
                link.bye()
        assert [g["sent"] for g in sent] == [os.path.getsize(path), 0]
        assert [g["have"] for g in sent] == [False, True]
        assert os.listdir(pushed) == ["tiny.gguf"]
        with open(path, "rb") as f, open(pushed / "tiny.gguf", "rb") as g:
            assert f.read() == g.read()
        alpha = Mac(a, [os.path.dirname(path)])
        split = alpha.acquire(path, Spec(cluster=ALWAYS)).split
        assert split is not None and split.plan.nodes == ("alpha", "beta")
        whole, _, _ = load_model(path)
        _same(_one_row(whole), _one_row(split.owner), "one row")
    finally:
        if alpha is not None:
            alpha.close()
        proc.stdin.close()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()


def _hold_in_build(mac, monkeypatch):
    """Hold ``mac``'s build of its split inside the stock load, after the
    build started, until ``go`` is set."""
    started, go = threading.Event(), threading.Event()
    real = mac.pool._stock_get

    def held(*a, **k):
        started.set()
        assert go.wait(60)
        return real(*a, **k)

    monkeypatch.setattr(mac.pool, "_stock_get", held)
    return started, go


def test_a_mac_whose_split_started_to_build_coordinates_it_whatever_the_ids(
        make_node, gguf, tmp_path, monkeypatch):
    """The higher node id's split has started to build, held inside its
    stock load, when the Mac of the lower id, in a process of its own,
    loads the file under always: its LOAD is answered E_COORDINATOR, and
    it loads the model as it does without a cluster. The held build then
    ends with its split, and holds no segment of the other Mac's."""
    path = gguf[0]
    folder = os.path.dirname(path)
    hi, lo = sorted([make_node("alpha"), make_node("beta")],
                    key=lambda n: n.home.node_id(), reverse=True)
    pair_both(hi, lo)
    lo.listener.stop()
    lo.listener = None
    proc, port = _child(tmp_path, lo.home, folder, "0", name=lo.name, coordinate=True)
    mac, go, box = None, threading.Event(), {}
    t = None
    try:
        hi.home.update_address(hi.home.find(lo.name).node_id, LOOPBACK, port)
        mac = Mac(hi, [folder])
        wont_fit(monkeypatch, mac)
        started, go = _hold_in_build(mac, monkeypatch)

        def build():
            try:
                box["entry"] = mac.acquire(path, Spec(cluster=PINNED))
            except BaseException as err:  # noqa: BLE001 - the test reads it
                box["error"] = err

        t = threading.Thread(target=build, daemon=True)
        t.start()
        assert started.wait(60)
        proc.stdin.write(f"load {path}\n".encode())
        proc.stdin.flush()
        ready, _, _ = select.select([proc.stdout], [], [], 120)
        reply = proc.stdout.readline().decode().strip() if ready else ""
        go.set()
        t.join(60)
        assert reply == "loaded whole"
        assert "error" not in box, box.get("error")
        assert box["entry"].split.plan.nodes == (hi.name, lo.name)
        assert segments(mac) == []
    finally:
        go.set()
        if t is not None:
            t.join(60)
        if mac is not None:
            mac.close()
        proc.stdin.close()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
    log = (tmp_path / "child.log").read_text()
    assert (f"cluster: {hi.name} coordinates a split of tiny.gguf; this Mac loads "
            "tiny.gguf as it does without a cluster") in log, log[-2000:]


_MID_LOAD_PROBE = """
import importlib, os, sys, threading
from pathlib import Path

import mlx.core as mx
from fastapi.testclient import TestClient

if os.environ.get("KQUANT_FORCE_CPU"):
    mx.set_default_device(mx.cpu)

from gmlx.cluster.pairing import ClusterHome
from gmlx.cluster.prepare import Splits
from gmlx.config import ClusterCfg, build_config
from gmlx.serve import bridge_vlm, residency
from gmlx.serve.patches import routes as sp_routes

home_dir, whole_path, split_path = sys.argv[1], sys.argv[2], sys.argv[3]
pkg = importlib.import_module("gmlx._vendor.mlx_vlm.server")
app = importlib.import_module("gmlx._vendor.mlx_vlm.server.app")
bridge_vlm.install_gguf_server_bridge()
residency.install_gguf_residency_pool(budget_bytes=64 * (1 << 30))
sp_routes.install_runtime_snapshot_enrichment()

cfg = build_config({
    "cluster": {"name": "alpha"},
    "models": {
        "whole": {"path": whole_path, "cluster": {"split": "never"}},
        "split": {"path": split_path, "cluster": {"split": "always", "cuts": [2]}},
    },
})
bridge_vlm.register_resolved_models(cfg)
pool = pkg._kq_residency_pool
pool.splits = Splits(ClusterHome(Path(home_dir)), ClusterCfg(name="alpha", port=0),
                     name="alpha")
client = TestClient(app.app)
entered, release = threading.Event(), threading.Event()
orig_stock_get = pool._stock_get
seen_env = {}
box = {}


def held_stock_get(model_path, adapter_path, *, model_kind="auto"):
    if model_path == split_path:
        seen_env["KV_BITS"] = os.environ.get("KV_BITS")
        seen_env["MAX_KV_SIZE"] = os.environ.get("MAX_KV_SIZE")
        entered.set()
        assert release.wait(60), "timed out waiting to release split load"
    return orig_stock_get(model_path, adapter_path, model_kind=model_kind)


pool._stock_get = held_stock_get


def load_split():
    try:
        app.get_cached_model("split")
    except BaseException as err:  # noqa: BLE001 - reported to parent test
        box["error"] = repr(err)
    finally:
        hold = residency._active_hold.get()
        if hold is not None:
            hold.release()
            residency._active_hold.set(None)


t = None
try:
    r0 = client.post(
        "/v1/chat/completions",
        json={"model": "whole", "messages": [{"role": "user", "content": "He"}],
              "max_tokens": 2, "temperature": 0.0},
    )
    assert r0.status_code == 200, r0.text

    t = threading.Thread(target=load_split, daemon=True)
    t.start()
    assert entered.wait(60), "split load never reached _stock_get"
    assert seen_env == {"KV_BITS": "", "MAX_KV_SIZE": ""}, seen_env

    for ep in ("/health", "/metrics", "/v1/metrics"):
        r = client.get(ep)
        assert r.status_code == 200, f"{ep}: {r.status_code} {r.text}"
        if ep == "/health":
            assert r.json()["status"] == "healthy", r.json()

    r_chat = client.post(
        "/v1/chat/completions",
        json={"model": "whole", "messages": [{"role": "user", "content": "He"}],
              "max_tokens": 2, "temperature": 0.0},
    )
    assert r_chat.status_code == 200, r_chat.text
    assert r_chat.json()["choices"][0]["message"]["content"] is not None

    release.set()
    t.join(60)
    assert not t.is_alive(), "split load thread did not finish"
    assert "error" not in box, box["error"]
    assert any(e.model_path == split_path and e.split is not None
               for e in pool._entries.values()), "split entry was not loaded"
finally:
    release.set()
    if t is not None:
        t.join(60)
    hold = residency._active_hold.get()
    if hold is not None:
        hold.release()
        residency._active_hold.set(None)
    pool.splits = None
    pool.clear(ignore_retained=True)
print("ok", flush=True)
"""


def test_health_metrics_and_loaded_model_serve_while_a_split_loads(
        make_node, gguf, tmp_path):
    """While a real split load holds the build window with split_env applied
    in os.environ, /health, /metrics, /v1/metrics, and a request to a model
    already in memory all succeed with 200."""
    import shutil

    whole_path = str(tmp_path / "whole.gguf")
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    split_path = str(split_dir / "tiny.gguf")
    shutil.copy2(gguf[0], whole_path)
    shutil.copy2(gguf[0], split_path)

    a, b = make_node("alpha"), make_node("beta")
    pair_both(a, b)
    b.listener.stop()
    b.listener = None
    proc, port = _child(tmp_path, b.home, str(split_dir), "0")
    try:
        a.home.update_address(a.home.find("beta").node_id, LOOPBACK, port)
        env = dict(
            os.environ,
            XDG_DATA_HOME=str(tmp_path / "coord-data"),
            MLX_VLM_RESIDENT_TTL_DISABLE="1",
            PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH"))
                                       if p),
        )
        env.pop("GMLX_CLUSTER_LOG", None)
        res = subprocess.run(
            [sys.executable, "-c", _MID_LOAD_PROBE, str(a.home.path),
             whole_path, split_path],
            env=env, capture_output=True, text=True, timeout=180,
        )
        assert res.returncode == 0, (
            f"probe failed ({res.returncode})\n"
            f"stdout:\n{res.stdout[-2000:]}\nstderr:\n{res.stderr[-2000:]}\n"
            f"follower:\n{(tmp_path / 'child.log').read_text()[-2000:]}"
        )
        assert res.stdout.strip().splitlines()[-1] == "ok"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        proc.stdout.close()
        proc.stdin.close()
