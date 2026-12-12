"""A segment load reads only the tensors of its layers, and two segments'
parameters union to the whole model with the same values.

Three tiny GGUFs go through the real loader: a llama file with Q8_0
projections, a gemma3 file with a sliding and a global layer, and a
qwen3moe file with Q8_0 experts. Every registered family also goes
through its sanitize and prune on a partial weight set, as a segment
load gives it."""
from __future__ import annotations

import re

import numpy as np
import pytest

import mlx.core as mx
from mlx.utils import tree_flatten

from gmlx.cluster import contract
from gmlx.cluster.contract import ClusterSpec
from gmlx.cluster.errors import ClusterRefusal
from gmlx.cluster.segment import Segment, block_of, split, wire_skip
from gmlx.load import wire
from gmlx.load.loader import build_model, load_model
from tiny_families import CONFIGS, build


# The segment's tensor rules.

def test_a_segment_holds_its_blocks_and_the_coordinator_the_head():
    head, tail = Segment(0, 2, 4), Segment(2, 4, 4)
    names = ["token_embd.weight", "output_norm.weight", "output.weight", "rope_freqs.weight",
             "blk.0.attn_q.weight", "blk.1.ffn_up.weight", "blk.2.attn_q.weight",
             "blk.3.ffn_down_exps.weight", "blk.4.nextn.eh_proj.weight"]
    assert head.skip(names) == ["blk.2.attn_q.weight", "blk.3.ffn_down_exps.weight",
                                "blk.4.nextn.eh_proj.weight"]
    assert tail.skip(names) == ["blk.0.attn_q.weight", "blk.1.ffn_up.weight",
                                "blk.4.nextn.eh_proj.weight", "output.weight",
                                "output_norm.weight", "token_embd.weight"]
    assert head.holds("rope_freqs.weight") and tail.holds("rope_freqs.weight")
    assert block_of("blk.12.attn_q.weight") == 12 and block_of("output.weight") is None
    extra = Segment(2, 4, 4, extra_tensors=("blk.0.attn_k.*",))
    assert extra.holds("blk.0.attn_k.weight") and not extra.holds("blk.0.attn_v.weight")


def test_planar_int8_scales_go_where_their_weights_go():
    head, tail = Segment(0, 2, 4), Segment(2, 4, 4)
    names = ["token_embd.weight", "token_embd.qscale", "output.weight", "output.qscale",
             "blk.1.ffn_up.qscale", "blk.2.ffn_up.qscale"]
    assert head.skip(names) == ["blk.2.ffn_up.qscale"]
    assert tail.skip(names) == ["blk.1.ffn_up.qscale", "output.qscale", "output.weight",
                                "token_embd.qscale", "token_embd.weight"]
    extra = Segment(2, 4, 4, extra_tensors=("blk.0.attn_k.weight",))
    assert extra.holds("blk.0.attn_k.qscale") and not extra.holds("blk.0.attn_v.qscale")


def test_split_takes_only_legal_rising_cuts():
    spec = ClusterSpec(n_layers=6, cuts=(2, 4))
    segs = split(spec, [2, 4])
    assert [(s.start, s.end) for s in segs] == [(0, 2), (2, 4), (4, 6)]
    assert segs[0].on_coordinator and not segs[1].on_coordinator
    with pytest.raises(ValueError, match=r"cut 3 is not a legal cut of this model \(legal: 2, 4\)"):
        split(spec, [3])
    with pytest.raises(ValueError, match="must rise"):
        split(spec, [4, 2])
    with pytest.raises(ValueError, match="legal: 1-5"):
        split(ClusterSpec(n_layers=6, cuts=(1, 2, 3, 4, 5)), [6])
    with pytest.raises(ValueError, match="not a range"):
        Segment(3, 3, 4)


# Every registered family: sanitize and prune on a segment's weights.

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Tensors outside the blocks that every segment reads: the n-gram table
# each segment's engram layers read their rows from, and Kimi-K3's final
# mix scores (a GGUF tensor outside the blocks and the edge).
_EVERY = {"hy_v4_flash": ("model.engram_embed.",), "kimi_k3": ("model.output_res_score",)}


def _in(seg, key, model_type=""):
    m = _LAYER.search(key)
    if m:
        return seg.start <= int(m.group(1)) < seg.end
    return seg.on_coordinator or key.startswith(_EVERY.get(model_type, ()))


@pytest.mark.parametrize("model_type", sorted(CONFIGS))
def test_segment_skeletons_union_to_the_model(model_type):
    """Each segment's model, given only the weights that segment reads,
    sanitizes them, prunes, and takes them with nothing missing and
    nothing left over."""
    ref = build(model_type)
    adapter = contract.adapter_for(model_type)
    spec = adapter.spec(adapter.trunk_of(ref))
    full = dict(tree_flatten(ref.parameters()))
    cuts = (spec.cuts[0], spec.cuts[-1]) if len(spec.cuts) > 1 else spec.cuts
    # What the unsplit load takes: the model's own sanitize of every weight.
    whole, _ = build_model(CONFIGS[model_type])
    want = whole.sanitize(dict(full)) if hasattr(whole, "sanitize") else full
    seen: dict = {}
    for seg in split(spec, cuts):
        owner, _ = build_model(CONFIGS[model_type])
        weights = {k: v for k, v in full.items() if _in(seg, k, model_type)}
        if hasattr(owner, "sanitize"):
            weights = owner.sanitize(weights)
        adapter.prune(owner, seg)
        owner.load_weights(list(weights.items()), strict=True)
        got = dict(tree_flatten(owner.parameters()))
        every = {k for k in got if k.startswith(_EVERY.get(model_type, ()))}
        assert not (got.keys() - every) & seen.keys()
        seen.update(got)
    assert seen.keys() == full.keys() == want.keys()
    assert all(seen[k].dtype == want[k].dtype and mx.array_equal(seen[k], want[k])
               for k in want)


# Real loads of tiny GGUFs.

def _mint_qwen3moe(path, layers=4):
    from gguf import GGMLQuantizationType, GGUFWriter, quants
    from test_loader_api import _MERGES, _TOKENS

    hid, heads, kv, hd, experts, ffn = 64, 4, 2, 16, 4, 32
    w = GGUFWriter(path, "qwen3moe")
    for key, value in (("embedding_length", hid), ("block_count", layers),
                       ("attention.head_count", heads), ("attention.head_count_kv", kv),
                       ("attention.key_length", hd), ("attention.value_length", hd),
                       ("feed_forward_length", 128), ("context_length", 1024),
                       ("expert_count", experts), ("expert_used_count", 2),
                       ("expert_feed_forward_length", ffn)):
        w.add_uint32(f"qwen3moe.{key}", value)
    w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_float32("qwen3moe.rope.freq_base", 10000.0)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_array("tokenizer.ggml.tokens", _TOKENS)
    w.add_array("tokenizer.ggml.merges", _MERGES)
    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (len(_TOKENS) - 3))
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    rng = np.random.default_rng(0)

    def t(name, *shape, q8=False):
        a = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        if q8:
            w.add_tensor(name, quants.quantize(a, GGMLQuantizationType.Q8_0),
                         raw_dtype=GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, a)

    t("token_embd.weight", len(_TOKENS), hid)
    t("output_norm.weight", hid)
    t("output.weight", len(_TOKENS), hid)
    for i in range(layers):
        t(f"blk.{i}.attn_norm.weight", hid)
        t(f"blk.{i}.ffn_norm.weight", hid)
        t(f"blk.{i}.attn_q_norm.weight", hd)
        t(f"blk.{i}.attn_k_norm.weight", hd)
        t(f"blk.{i}.attn_q.weight", heads * hd, hid, q8=True)
        t(f"blk.{i}.attn_k.weight", kv * hd, hid, q8=True)
        t(f"blk.{i}.attn_v.weight", kv * hd, hid, q8=True)
        t(f"blk.{i}.attn_output.weight", hid, heads * hd, q8=True)
        t(f"blk.{i}.ffn_gate_inp.weight", experts, hid)
        t(f"blk.{i}.ffn_gate_exps.weight", experts, ffn, hid, q8=True)
        t(f"blk.{i}.ffn_up_exps.weight", experts, ffn, hid, q8=True)
        t(f"blk.{i}.ffn_down_exps.weight", experts, hid, ffn, q8=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _mint(kind, path):
    if kind == "llama":
        from test_loader_api import _mint_tiny_llama

        _mint_tiny_llama(path, q8_0=True, untied=True, layers=4)
    elif kind == "gemma3":
        from test_hf_source_container import _mint_tiny_gemma3

        _mint_tiny_gemma3(path)
    else:
        _mint_qwen3moe(path)


@pytest.fixture(scope="module", params=["llama", "gemma3", "qwen3moe"])
def gguf(request, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("segment") / f"{request.param}.gguf")
    _mint(request.param, path)
    return path


def _spy_skips(monkeypatch) -> list:
    seen: list = []
    real = wire.kq.load_gguf

    def spy(*args, **kwargs):
        seen.append(set(args[2]) if len(args) > 2 else set(kwargs.get("skip", ())))
        return real(*args, **kwargs)

    monkeypatch.setattr(wire.kq, "load_gguf", spy)
    return seen


def test_segments_read_their_tensors_and_union_to_the_model(gguf, monkeypatch):
    whole, config, _ = load_model(gguf)
    model_type = config["model_type"]
    adapter = contract.adapter_for(model_type)
    spec = adapter.spec(adapter.trunk_of(whole))
    names = [n for n, _ in _header(gguf)]
    cut = spec.cuts[len(spec.cuts) // 2]
    head_seg, tail_seg = split(spec, [cut])

    skips = _spy_skips(monkeypatch)
    head, _, _ = load_model(gguf, segment=head_seg)
    tail, _, _ = load_model(gguf, segment=tail_seg)
    for seg, skipped in zip((head_seg, tail_seg), skips):
        assert skipped == set(wire_skip([gguf], seg))
        for n in names:
            b = block_of(n)
            if b is not None:
                assert (n in skipped) == (not seg.start <= b < seg.end), n
        assert ("token_embd.weight" in skipped) == (not seg.on_coordinator)

    full = dict(tree_flatten(whole.parameters()))
    a, b = dict(tree_flatten(head.parameters())), dict(tree_flatten(tail.parameters()))
    assert not a.keys() & b.keys()
    assert a.keys() | b.keys() == full.keys()
    for k, v in {**a, **b}.items():
        assert v.dtype == full[k].dtype and mx.array_equal(v, full[k]), k
    if model_type != "gemma3_text":     # the Q8_0 projections load as wire bytes
        assert any(v.dtype == mx.uint8 for v in b.values())

    ids = mx.array([[0, 5, 6, 7, 8, 9]])
    inputs, cache, kw = adapter.bind(whole.model, (ids,), {})
    got = adapter.run(head.model, inputs, cache, kw,
                      [(head.model, None, 0, cut), (tail.model, None, cut, spec.n_layers)])
    assert mx.array_equal(got, whole.model(ids))


def _header(path):
    from gmlx.load.headerscan import scan_gguf

    return [(t.name, t.shape) for t in scan_gguf(path, array_limit=0).tensors]


def test_a_segment_of_an_unsplit_model_type_is_refused(tmp_path, monkeypatch):
    import gmlx.cluster.contract as c

    path = str(tmp_path / "llama.gguf")
    _mint("llama", path)
    monkeypatch.setattr(c, "registered", lambda: {})
    with pytest.raises(ClusterRefusal, match="llama is not split"):
        load_model(path, segment=Segment(0, 2, 4))


def test_a_segment_planned_for_another_layer_count_is_refused(tmp_path):
    path = str(tmp_path / "llama.gguf")
    _mint("llama", path)
    with pytest.raises(ClusterRefusal, match="planned for 6 layers, and this model has 4"):
        load_model(path, segment=Segment(0, 2, 6))
