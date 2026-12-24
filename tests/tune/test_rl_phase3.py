"""Phase 3 tests: MoE ffn_down_exps LoRA, Stacked Mode, VeRA, and TinyLoRA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_flatten

from gmlx import lora_rows
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU, SwitchLinear, SwitchMLP
from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
from gmlx.load.adapter import apply_gguf_adapter, load_lora_adapter
from gmlx.load.modules import (
    KQuantInt8SwitchLinear,
    LoRAKQuantEmbedding,
    NativeFPSwitchLinear,
    _FusedMoeCaps,
    _make_fused_gemma_experts,
    _make_fused_kquant,
)
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt
from gmlx.tune.init_adapter import prepare_lora_student_from_init
from gmlx.tune.kquant_lora import (
    KQuantLoRASwitchLinear,
    StackedLoRALinear,
    StackedLoRASwitchLinear,
)
from gmlx.tune.lora import (
    LORA_KEYS,
    lora_modules_to_gguf,
    prepare_lora_student,
    save_trained_adapter,
)
from gmlx.tune.session import TrainingSession
from gmlx.tune.tiny_lora import (
    TinyLoRALinear,
    VeRALinear,
    _randomized_top_svd,
    frozen_adapter_nbytes,
    prepare_tinylora_student,
    prepare_vera_student,
    sync_tied_tinylora_grads,
    tinylora_tie_groups,
)

try:
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear, KQuantSwitchLinear
except ImportError:  # pragma: no cover
    kq = None
    KQuantLinear = None
    KQuantSwitchLinear = None


def _is_gpu() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


# ---------------------------------------------------------------------------
# Tiny deterministic fixtures (dense + MoE)
# ---------------------------------------------------------------------------


@dataclass
class _TinyDenseArgs:
    model_type: str = "llama"
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 8
    vocab_size: int = 48
    tie_word_embeddings: bool = False


class _TinyAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d // 2, bias=False)
        self.v_proj = nn.Linear(d, d // 2, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def __call__(self, x):
        return self.o_proj(self.q_proj(x))


class _TinyMLP(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDenseLayer(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.self_attn = _TinyAttn(d)
        self.mlp = _TinyMLP(d, inter)
        self.norm = nn.RMSNorm(d)

    def __call__(self, x, mask=None, cache=None):
        del mask, cache
        x = x + self.self_attn(self.norm(x))
        x = x + self.mlp(self.norm(x))
        return x


class _TinyInner(nn.Module):
    def __init__(self, args: _TinyDenseArgs, layers: list[nn.Module]):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = layers
        self.norm = nn.RMSNorm(args.hidden_size)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        for layer in self.layers:
            h = layer(h, cache=None)
        return self.norm(h)


class _TinyLM(nn.Module):
    def __init__(self, args: _TinyDenseArgs, layers: list[nn.Module], *, tied: bool = False):
        super().__init__()
        self.args = args
        self.model = _TinyInner(args, layers)
        if not tied:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.model(inputs, cache=cache, input_embeddings=input_embeddings)
        if hasattr(self, "lm_head"):
            return self.lm_head(h)
        return self.model.embed_tokens.as_linear(h)


@dataclass
class _TinyMoEArgs(_TinyDenseArgs):
    model_type: str = "qwen3_moe"
    num_experts: int = 4
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 16


class _TinyMoEMLP(nn.Module):
    def __init__(self, d: int, inter: int, n_exp: int, top_k: int):
        super().__init__()
        self.gate = nn.Linear(d, n_exp, bias=False)
        self.switch_mlp = SwitchGLU(d, inter, n_exp)
        self.top_k = top_k

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2)


class _TinyMoELayer(nn.Module):
    def __init__(self, args: _TinyMoEArgs):
        super().__init__()
        self.self_attn = _TinyAttn(args.hidden_size)
        self.mlp = _TinyMoEMLP(
            args.hidden_size,
            args.moe_intermediate_size,
            args.num_experts,
            args.num_experts_per_tok,
        )
        self.norm = nn.RMSNorm(args.hidden_size)

    def __call__(self, x, mask=None, cache=None):
        del mask, cache
        x = x + self.self_attn(self.norm(x))
        x = x + self.mlp(self.norm(x))
        return x


def _tiny_dense(seed: int = 0, *, tied: bool = False) -> tuple[_TinyLM, _TinyDenseArgs]:
    mx.random.seed(seed)
    args = _TinyDenseArgs(tie_word_embeddings=tied)
    m = _TinyLM(
        args,
        [_TinyDenseLayer(args.hidden_size, args.intermediate_size) for _ in range(args.num_hidden_layers)],
        tied=tied,
    )
    mx.eval(m.parameters())
    return m, args


def _tiny_moe(seed: int = 0, *, inter: int = 16) -> tuple[_TinyLM, _TinyMoEArgs]:
    mx.random.seed(seed)
    args = _TinyMoEArgs(moe_intermediate_size=inter)
    m = _TinyLM(args, [_TinyMoELayer(args) for _ in range(args.num_hidden_layers)])
    mx.eval(m.parameters())
    return m, args


def _cfg_dict(args: Any) -> dict[str, Any]:
    return {
        "model_type": args.model_type,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers,
        "num_attention_heads": args.num_attention_heads,
        "num_key_value_heads": args.num_key_value_heads,
        "vocab_size": args.vocab_size,
        "tie_word_embeddings": args.tie_word_embeddings,
    }


def _moe_base_names(n_layers: int = 2) -> list[str]:
    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for i in range(n_layers):
        names.extend(
            [
                f"blk.{i}.attn_q.weight",
                f"blk.{i}.attn_k.weight",
                f"blk.{i}.attn_v.weight",
                f"blk.{i}.attn_output.weight",
                f"blk.{i}.ffn_gate_inp.weight",
                f"blk.{i}.ffn_gate_exps.weight",
                f"blk.{i}.ffn_up_exps.weight",
                f"blk.{i}.ffn_down_exps.weight",
            ]
        )
    return names


def _dense_base_names(n_layers: int = 2) -> list[str]:
    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for i in range(n_layers):
        names.extend(
            [
                f"blk.{i}.attn_q.weight",
                f"blk.{i}.attn_k.weight",
                f"blk.{i}.attn_v.weight",
                f"blk.{i}.attn_output.weight",
                f"blk.{i}.ffn_gate.weight",
                f"blk.{i}.ffn_up.weight",
                f"blk.{i}.ffn_down.weight",
            ]
        )
    return names


def _write_raw_adapter(
    path: Path, arch: str, alpha: float, tensors: dict[str, np.ndarray]
) -> str:
    w = gguf.GGUFWriter(str(path), arch)
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    for name, arr in tensors.items():
        w.add_tensor(name, arr.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


class _SimpleTok:
    def __init__(self, eos_id: int = 2):
        self.eos_token_id = eos_id
        self.eos_token_ids = {eos_id}
        self.bos_token_id = 1
        self.chat_template = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        del tokenize, add_generation_prompt
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (ord(c) % 40) for c in text]
        return ([1] + ids) if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


# ---------------------------------------------------------------------------
# 1. KQuantLoRASwitchLinear: attributes, sorted_indices, CPU/GPU, eval gates
# ---------------------------------------------------------------------------


@f32_exact
def test_kquant_lora_switch_linear_attributes_sorted_and_grads():
    mx.random.seed(0)
    E, d_in, d_out, r = 4, 16, 24, 4
    base = SwitchLinear(d_in, d_out, E, bias=False)
    wrapped = KQuantLoRASwitchLinear.from_base(base, r=r, scale=1.5)
    wrapped.lora_b = mx.random.normal(wrapped.lora_b.shape) * 0.1
    mx.eval(base.parameters(), wrapped.parameters())

    # Must not expose weight, kquant_type, or takes_tile_maps.
    for forbidden in ("weight", "kquant_type", "takes_tile_maps"):
        assert not hasattr(wrapped, forbidden)
        assert forbidden not in wrapped

    # Unsorted forward parity against explicit reference.
    x = mx.random.normal((2, 3, 1, 1, d_in))
    inds = mx.array([[[0, 2], [1, 3], [2, 0]], [[3, 1], [0, 1], [2, 3]]], dtype=mx.uint32)
    y_got = wrapped(x, inds, sorted_indices=False)
    y_base = base(x, inds, sorted_indices=False)
    z_ref = mx.gather_mm(
        mx.gather_mm(x, wrapped.lora_a, rhs_indices=inds, sorted_indices=False),
        wrapped.lora_b,
        rhs_indices=inds,
        sorted_indices=False,
    )
    y_ref = y_base + 1.5 * z_ref
    mx.eval(y_got, y_ref)
    assert float(mx.abs(y_got - y_ref).max().item()) < 1e-5

    # Sorted forward parity (sorted_indices=True, as used by wide prefill).
    order = mx.argsort(inds.reshape(-1))
    inds_s = inds.reshape(-1)[order]
    x_s = mx.random.normal((inds_s.size, 1, d_in))
    y_s = wrapped(x_s, inds_s, sorted_indices=True)
    y_s_ref = base(x_s, inds_s, sorted_indices=True) + 1.5 * mx.gather_mm(
        mx.gather_mm(x_s, wrapped.lora_a, rhs_indices=inds_s, sorted_indices=True),
        wrapped.lora_b,
        rhs_indices=inds_s,
        sorted_indices=True,
    )
    mx.eval(y_s, y_s_ref)
    assert float(mx.abs(y_s - y_s_ref).max().item()) < 1e-5

    # Inline cast (never cached): perturbing lora_b changes output immediately and grads flow.
    wrapped.freeze()
    wrapped.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    def _loss(m):
        return mx.mean(m(x_s, inds_s, sorted_indices=True) ** 2)

    _, grads = nn.value_and_grad(wrapped, _loss)(wrapped)
    mx.eval(grads)
    assert float(mx.abs(grads["lora_a"]).max().item()) > 0.0
    assert float(mx.abs(grads["lora_b"]).max().item()) > 0.0

    # Square in == r orientation check in to_gguf_pair.
    sq_base = SwitchLinear(4, 16, E, bias=False)
    sq_wrap = KQuantLoRASwitchLinear.from_base(sq_base, r=4, scale=2.0)
    a_g, b_g, r_g, s_g = sq_wrap.to_gguf_pair()
    assert a_g.shape == (E, 4, 4)
    assert b_g.shape == (E, 16, 4)
    assert r_g == 4 and s_g == 2.0
    assert mx.allclose(a_g, mx.swapaxes(sq_wrap.lora_a, 1, 2)).item()
    assert mx.allclose(b_g, mx.swapaxes(sq_wrap.lora_b, 1, 2)).item()


@pytest.mark.skipif(not _is_gpu(), reason="KQuantSwitchLinear fused eval gates require Metal GPU")
def test_moe_fused_eval_gates_and_kquant_decode_prefill_backward():
    assert kq is not None and KQuantSwitchLinear is not None
    mx.random.seed(1)
    E, d, inter, k = 4, 64, 64, 2
    glu = SwitchGLU(d, inter, E)
    for name, o, i in (("gate_proj", inter, d), ("up_proj", inter, d), ("down_proj", d, inter)):
        leaf = KQuantSwitchLinear(E, o, i, False, "q8_0")
        w = mx.random.normal((E * o, i)) * 0.05
        leaf.weight = kq.quantize(w, "q8_0")[0].reshape(E, o, -1)
        setattr(glu, name, leaf)
    caps = _FusedMoeCaps()
    fused_cls = _make_fused_kquant(SwitchGLU, caps)
    glu.__class__ = fused_cls
    glu.eval()
    mx.eval(glu.parameters())

    # Before wrapping down_proj, fused decode is eligible.
    x_dec = mx.random.normal((1, 1, d)).astype(mx.bfloat16)
    idx_dec = mx.array([[[0, 2]]], dtype=mx.uint32)
    assert glu._fused_ok(x_dec, idx_dec) is True

    # Also check Gemma experts container gate.
    class _FakeGemmaExp(nn.Module):
        def __init__(self, sw):
            super().__init__()
            self.switch_glu = sw

        def __call__(self, x, inds, weights):
            y = self.switch_glu(x, inds)
            return (y * weights[..., None].astype(y.dtype)).sum(axis=-2)

    gemma_exp = _FakeGemmaExp(glu)
    gemma_exp.__class__ = _make_fused_gemma_experts(_FakeGemmaExp, caps)
    assert gemma_exp._kq_lora_on() is False

    # Wrap down_proj in KQuantLoRASwitchLinear: all fused gates must drop to unfused.
    down_wrap = KQuantLoRASwitchLinear.from_base(glu.down_proj, r=4, scale=2.0)
    down_wrap.lora_b = mx.random.normal(down_wrap.lora_b.shape) * 0.1
    glu.down_proj = down_wrap
    mx.eval(glu.parameters())

    assert glu._fused_ok(x_dec, idx_dec) is False
    assert glu.absent_ready(idx_dec.size) is False
    assert glu.dedupes_rows(2, 4) is False
    assert gemma_exp._kq_lora_on() is True

    # Eval decode (T=1) and wide prefill (T=40, pairs=80 >= 64 -> sorted_indices=True)
    # must match manual unfused SwitchGLU math (including LoRA delta).
    glu.eval()
    gemma_exp.eval()
    for t_len in (1, 40):
        x = mx.random.normal((1, t_len, d)).astype(mx.bfloat16)
        inds = mx.array(np.arange(t_len * k).reshape(1, t_len, k) % E, dtype=mx.uint32)
        scores = mx.full((1, t_len, k), 0.5, dtype=mx.bfloat16)
        y_glu = glu(x, inds)
        y_gem = gemma_exp(x, inds, scores)
        xe = mx.expand_dims(x, (-2, -3))
        h_ref = glu.activation(glu.up_proj(xe, inds), glu.gate_proj(xe, inds))
        y_ref = down_wrap(h_ref, inds, sorted_indices=False).squeeze(-2)
        y_gem_ref = (y_ref * scores[..., None].astype(y_ref.dtype)).sum(axis=-2)
        mx.eval(y_glu, y_ref, y_gem, y_gem_ref)
        assert float(mx.abs(y_glu - y_ref).max().item()) < 2e-2
        assert float(mx.abs(y_gem - y_gem_ref).max().item()) < 2e-2

    # Training backward on K-quant expert stack.
    glu.train()
    glu.freeze()
    down_wrap.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
    x_tr = mx.random.normal((1, 6, d)).astype(mx.bfloat16)
    inds_tr = mx.array(np.arange(12).reshape(1, 6, k) % E, dtype=mx.uint32)

    def _loss(m):
        return mx.mean(m(x_tr, inds_tr).astype(mx.float32) ** 2)

    _, grads = nn.value_and_grad(glu, _loss)(glu)
    mx.eval(grads)
    assert float(mx.abs(grads["down_proj"]["lora_a"]).max().item()) > 0.0
    assert float(mx.abs(grads["down_proj"]["lora_b"]).max().item()) > 0.0


def test_expert_lora_refusals():
    # 1. Dense model refused when expert_lora=True.
    dense, _ = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="--expert-lora requires a MoE model"):
        prepare_lora_student(dense, rank=2, scale=2.0, keys=LORA_KEYS, expert_lora=True)

    # 2. NativeFPSwitchLinear (gpt-oss) refused.
    class _GptOssLayer(nn.Module):
        def __init__(self):
            super().__init__()
            sw = SwitchGLU(16, 16, 2)
            sw.down_proj = NativeFPSwitchLinear.__new__(NativeFPSwitchLinear)
            nn.Module.__init__(sw.down_proj)
            self.switch_mlp = sw

    class _Wrap(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers

    with pytest.raises(ValueError, match="NativeFPSwitchLinear"):
        prepare_lora_student(_Wrap([_GptOssLayer()]), rank=2, scale=2.0, expert_lora=True)

    # 3. KQuantInt8SwitchLinear (planar_int8) refused.
    class _Pi8Layer(nn.Module):
        def __init__(self):
            super().__init__()
            sw = SwitchGLU(16, 16, 2)
            sw.down_proj = KQuantInt8SwitchLinear.__new__(KQuantInt8SwitchLinear)
            nn.Module.__init__(sw.down_proj)
            self.switch_mlp = sw

    with pytest.raises(ValueError, match="KQuantInt8SwitchLinear"):
        prepare_lora_student(_Wrap([_Pi8Layer()]), rank=2, scale=2.0, expert_lora=True)

    # 4. Non-SwitchGLU SwitchMLP / fc2 container (nemochonk / nemotron_h) refused.
    class _Fc2Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.switch_mlp = SwitchMLP(16, 16, 2)

    with pytest.raises(ValueError, match="SwitchGLU down_proj"):
        prepare_lora_student(_Wrap([_Fc2Layer()]), rank=2, scale=2.0, expert_lora=True)

    # 5. expert_rank without expert_lora=True refused.
    with pytest.raises(ValueError, match="--expert-rank requires --expert-lora"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(expert_rank=4))


# ---------------------------------------------------------------------------
# 2. 3D expert export (including in == r), mixed dense+expert ranks, reload
# ---------------------------------------------------------------------------


@f32_exact
def test_3d_expert_square_export_mixed_rank_and_reload_parity(tmp_path):
    # Use inter == expert_rank == 4 so 3D lora_a has shape (E, 4, 4) (square in == r!).
    model, args = _tiny_moe(seed=4, inter=4)
    n = prepare_lora_student(
        model,
        rank=2,
        scale=2.0,
        keys=LORA_KEYS,
        expert_lora=True,
        expert_rank=4,
        expert_scale=1.5,
    )
    # 2 layers * (4 attn dense + 1 switch_mlp.down_proj) = 10 modules.
    assert n == 10
    # gate_proj and up_proj must stay bare SwitchLinear!
    for layer in model.model.layers:
        assert isinstance(layer.mlp.switch_mlp.gate_proj, SwitchLinear)
        assert isinstance(layer.mlp.switch_mlp.up_proj, SwitchLinear)
        assert isinstance(layer.mlp.switch_mlp.down_proj, KQuantLoRASwitchLinear)

    # Populate non-zero lora_b on both dense and 3D expert layers.
    mx.random.seed(11)
    for _mp, m in model.named_modules():
        if isinstance(m, (LoRALinear, KQuantLoRASwitchLinear)):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.1
    mx.eval(model.parameters())

    ids = mx.array([[1, 5, 9, 13, 17]], dtype=mx.int32)
    model.eval()
    expected = model(ids)
    mx.eval(expected)

    out_path = str(tmp_path / "moe_mixed.gguf")
    n_saved = save_trained_adapter(
        model,
        _cfg_dict(args),
        base_arch="qwen3moe",
        out_path=out_path,
        scale=None,
        rank=None,
        keys=None,
        base_names=_moe_base_names(args.num_hidden_layers),
    )
    assert n_saved == 10

    plan = load_lora_adapter(out_path, base_arch="qwen3moe")
    exp_mods = {p: lm for p, lm in plan.modules.items() if lm.experts}
    assert len(exp_mods) == 2
    for lm in exp_mods.values():
        assert lm.a.shape == (4, 4, 4)
        assert lm.b.shape == (4, 32, 4)

    clean, _ = _tiny_moe(seed=4, inter=4)
    apply_gguf_adapter(clean, _cfg_dict(args), out_path, base_arch="qwen3moe")
    clean.eval()
    reloaded = clean(ids)
    mx.eval(reloaded)
    assert float(mx.abs(reloaded - expected).max().item()) < 1e-4


@f32_exact
def test_moe_expert_lora_end_to_end_dpo_and_continue_mode(tmp_path):
    model, args = _tiny_moe(seed=7, inter=8)
    sft_path = str(tmp_path / "moe_sft.gguf")
    pairs = [
        {"prompt": "hi", "chosen": "yes ok", "rejected": "no bad"},
        {"prompt": "hey", "chosen": "good", "rejected": "worse"},
    ]
    res1 = rl_mod.train_rl_model(
        model,
        _SimpleTok(),
        _cfg_dict(args),
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            steps=2,
            prompts_per_step=2,
            micro_batch=1,
            rank=2,
            expert_lora=True,
            expert_rank=2,
            learning_rate=1e-2,
            grad_checkpoint=True,
            seed=0,
        ),
        out_path=sft_path,
        base_arch="qwen3moe",
        base_names=_moe_base_names(args.num_hidden_layers),
    )
    assert res1["n_modules"] == 10
    # Verify Continue Mode loads and continues from the 3D expert GGUF adapter!
    m2, _ = _tiny_moe(seed=7, inter=8)
    ids = mx.array([[1, 4, 8, 12]], dtype=mx.int32)
    ref_m, _ = _tiny_moe(seed=7, inter=8)
    apply_gguf_adapter(ref_m, _cfg_dict(args), sft_path, base_arch="qwen3moe")
    ref_m.eval()
    ref_logits = ref_m(ids)
    mx.eval(ref_logits)

    info = prepare_lora_student_from_init(
        m2,
        _cfg_dict(args),
        sft_path,
        base_arch="qwen3moe",
        keys=LORA_KEYS,
        expert_lora=True,
    )
    assert info.n_sft_modules == 10
    assert info.stacked is False
    with TrainingSession(m2, grad_checkpoint=False, rollout_batch_size=0, ref_factors=info.ref_factors) as sess:
        with sess.reference():
            got_ref = m2(ids)
            mx.eval(got_ref)
    assert float(mx.abs(got_ref - ref_logits).max().item()) < 1e-4


# ---------------------------------------------------------------------------
# 3. Stacked Mode: SFT reference parity, grad parity, combined + delta-only export
# ---------------------------------------------------------------------------


@f32_exact
def test_stacked_mode_dense_and_expert_parity_and_both_exports(tmp_path):
    # Create an SFT adapter on MoE with rank 3, scale 6.0 (alpha=18), covering
    # layer 0+1 dense + 3D down_proj.
    sft_src, args = _tiny_moe(seed=2, inter=8)
    prepare_lora_student(
        sft_src, rank=3, scale=6.0, keys=LORA_KEYS, expert_lora=True, expert_rank=3, expert_scale=6.0
    )
    mx.random.seed(21)
    for _mp, m in sft_src.named_modules():
        if isinstance(m, (LoRALinear, KQuantLoRASwitchLinear)):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
    mx.eval(sft_src.parameters())
    sft_path = str(tmp_path / "sft_moe.gguf")
    save_trained_adapter(
        sft_src,
        _cfg_dict(args),
        base_arch="qwen3moe",
        out_path=sft_path,
        scale=6.0,
        rank=3,
        keys=None,
        base_names=_moe_base_names(args.num_hidden_layers),
    )

    ids = mx.array([[1, 3, 6, 10, 14]], dtype=mx.int32)
    clean_sft, _ = _tiny_moe(seed=2, inter=8)
    apply_gguf_adapter(clean_sft, _cfg_dict(args), sft_path, base_arch="qwen3moe")
    clean_sft.eval()
    sft_logits = clean_sft(ids)
    mx.eval(sft_logits)

    # Load in Stacked Mode with DIFFERENT RL rank=2, expert_rank=2, scale=2.0,
    # targeting only top 1 layer (so layer 0 is SFT-only, layer 1 is stacked!).
    stacked, _ = _tiny_moe(seed=2, inter=8)
    info = prepare_lora_student_from_init(
        stacked,
        _cfg_dict(args),
        sft_path,
        base_arch="qwen3moe",
        rank=2,
        scale=2.0,
        num_layers=1,
        keys=LORA_KEYS,
        expert_lora=True,
        expert_rank=2,
        stack_init_adapter=True,
        export_delta_only=False,
    )
    assert info.stacked is True
    assert info.n_modules == 5  # top layer: 4 dense + 1 expert
    assert isinstance(stacked.model.layers[0].mlp.switch_mlp.down_proj, StackedLoRASwitchLinear)
    assert stacked.model.layers[0].mlp.switch_mlp.down_proj._has_rl is False
    assert isinstance(stacked.model.layers[1].mlp.switch_mlp.down_proj, StackedLoRASwitchLinear)
    assert stacked.model.layers[1].mlp.switch_mlp.down_proj._has_rl is True
    for forbidden in ("weight", "kquant_type", "takes_tile_maps"):
        assert not hasattr(stacked.model.layers[1].mlp.switch_mlp.down_proj, forbidden)

    # Before perturbation: logits match SFT.
    stacked.eval()
    mx.eval(stacked(ids))
    assert float(mx.abs(stacked(ids) - sft_logits).max().item()) < 1e-4

    # Perturb RL weights on layer 1: output moves, while sess.reference() still matches SFT!
    mx.random.seed(99)
    for _mp, m in stacked.named_modules():
        if isinstance(m, (StackedLoRALinear, StackedLoRASwitchLinear)) and m._has_rl:
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.1
    mx.eval(stacked.parameters())
    stacked.eval()
    combined_logits = stacked(ids)
    mx.eval(combined_logits)
    assert float(mx.abs(combined_logits - sft_logits).max().item()) > 1e-3

    with TrainingSession(stacked, grad_checkpoint=False, rollout_batch_size=0, stacked_init=True) as sess:
        with sess.reference():
            ref_logits = stacked(ids)
            mx.eval(ref_logits)
        assert float(mx.abs(ref_logits - sft_logits).max().item()) < 1e-4

        # Float-equivalent gradient parity on StackedLoRALinear + StackedLoRASwitchLinear.
        def _loss(m):
            return mx.mean(m(ids) ** 2)

        with sess.train_step():
            _, grads = nn.value_and_grad(stacked, _loss)(stacked)
            mx.eval(grads)
        flat_g = dict(tree_flatten(grads))
        assert any("layers.1.mlp.switch_mlp.down_proj.lora_b" in k for k in flat_g)
        assert not any("layers.0." in k for k in flat_g)
        # Finite-difference check on one entry of StackedLoRASwitchLinear.lora_b.
        sw1 = stacked.model.layers[1].mlp.switch_mlp.down_proj
        g_entry = float(flat_g["model.layers.1.mlp.switch_mlp.down_proj.lora_b"][0, 0, 0].item())
        eps = 1e-3
        orig_b = mx.array(sw1.lora_b)
        bump = np.zeros(orig_b.shape, dtype=np.float32)
        bump[0, 0, 0] = eps
        sw1.lora_b = orig_b + mx.array(bump)
        lp = float(_loss(stacked).item())
        sw1.lora_b = orig_b - mx.array(bump)
        lm_v = float(_loss(stacked).item())
        sw1.lora_b = orig_b
        fd = (lp - lm_v) / (2.0 * eps)
        assert abs(g_entry - fd) < 1e-3

    # 1) Combined single-file export -> reload matches combined_logits!
    comb_path = str(tmp_path / "combined.gguf")
    n_comb = save_trained_adapter(
        stacked,
        _cfg_dict(args),
        base_arch="qwen3moe",
        out_path=comb_path,
        scale=None,
        rank=None,
        keys=None,
        base_names=_moe_base_names(args.num_hidden_layers),
        export_delta_only=False,
    )
    assert n_comb == 10
    clean_comb, _ = _tiny_moe(seed=2, inter=8)
    apply_gguf_adapter(clean_comb, _cfg_dict(args), comb_path, base_arch="qwen3moe")
    clean_comb.eval()
    got_comb = clean_comb(ids)
    mx.eval(got_comb)
    assert float(mx.abs(got_comb - combined_logits).max().item()) < 1e-4

    # 2) Delta-only export -> contains ONLY layer 1 (5 modules), and applying
    #    both sft_path + delta_path on a clean base matches combined_logits!
    delta_path = str(tmp_path / "delta_only.gguf")
    n_delta = save_trained_adapter(
        stacked,
        _cfg_dict(args),
        base_arch="qwen3moe",
        out_path=delta_path,
        scale=None,
        rank=None,
        keys=None,
        base_names=_moe_base_names(args.num_hidden_layers),
        export_delta_only=True,
    )
    assert n_delta == 5
    clean_dual, _ = _tiny_moe(seed=2, inter=8)
    apply_gguf_adapter(clean_dual, _cfg_dict(args), sft_path, base_arch="qwen3moe", slot=0)
    apply_gguf_adapter(clean_dual, _cfg_dict(args), delta_path, base_arch="qwen3moe", slot=1)
    clean_dual.eval()
    got_dual = clean_dual(ids)
    mx.eval(got_dual)
    assert float(mx.abs(got_dual - combined_logits).max().item()) < 1e-4


@f32_exact
def test_stacked_mode_merged_pair_sibling_zero_padding(tmp_path):
    from gmlx.load.adapter import save_lora_adapter
    from gmlx.tune.lora import _pad_merged_siblings

    # Build a merged attn_qkv_gate / ssm_beta_alpha dict matching base_tensor_names()
    # where part 0 has rank 5 (stacked) and part 1 has rank 3 (SFT-only).
    merged_names = {
        "blk.0.ssm_beta_alpha.weight": (
            ("blk.0.ssm_beta.weight", 4),
            ("blk.0.ssm_alpha.weight", 4),
        )
    }
    a0 = mx.ones((5, 8), dtype=mx.float32) * 0.2
    b0 = mx.ones((4, 5), dtype=mx.float32) * 0.3
    a1 = mx.ones((3, 8), dtype=mx.float32) * 0.4
    b1 = mx.ones((4, 3), dtype=mx.float32) * 0.5
    meta_mods = [
        ("model.layers.0.linear_attn.in_proj_b", a0, b0, 5, 1.0),
        ("model.layers.0.linear_attn.in_proj_a", a1, b1, 3, 2.0),
    ]
    padded = _pad_merged_siblings(meta_mods, base_arch="qwen35", base_names=merged_names)
    assert padded[0][3] == 5 and padded[1][3] == 5
    assert padded[1][1].shape == (5, 8)
    assert padded[1][2].shape == (4, 5)
    assert float(mx.abs(padded[1][2] @ padded[1][1] - b1 @ a1).max().item()) < 1e-6

    # Verify save_lora_adapter merges the padded pair cleanly and preserves exact deltas!
    alpha_file = 5.0
    mods_scaled = [
        (mp, a, b.astype(mx.float32) * (s * r / alpha_file))
        for mp, a, b, r, s in padded
    ]
    out_p = str(tmp_path / "merged_padded.gguf")
    n = save_lora_adapter(
        out_p,
        mods_scaled,
        alpha=alpha_file,
        base_arch="qwen35",
        n_head=4,
        n_head_kv=2,
        n_layers=1,
        base_names=merged_names,
    )
    assert n == 2
    plan = load_lora_adapter(out_p, base_arch="qwen35")
    # Reloaded merged tensor has stacked rank 2 * 5 = 10; split slices recover exact deltas.
    lm = next(iter(plan.modules.values()))
    delta_full = lm.scale * (lm.b @ lm.a)
    assert float(mx.abs(delta_full[:4] - 1.0 * (b0 @ a0)).max().item()) < 1e-5
    assert float(mx.abs(delta_full[4:] - 2.0 * (b1 @ a1)).max().item()) < 1e-5


@f32_exact
def test_stacked_mode_token_embd_and_lora_rows_static_guard(tmp_path):
    rng = np.random.default_rng(5)
    emb_sft = _write_raw_adapter(
        tmp_path / "sft_with_emb.gguf",
        "llama",
        4.0,
        {
            "token_embd.weight.lora_a": rng.normal(0, 0.1, (48, 2)).astype(np.float32),
            "token_embd.weight.lora_b": rng.normal(0, 0.1, (32, 2)).astype(np.float32),
            "blk.0.attn_q.weight.lora_a": rng.normal(0, 0.1, (2, 32)).astype(np.float32),
            "blk.0.attn_q.weight.lora_b": rng.normal(0, 0.1, (32, 2)).astype(np.float32),
        },
    )

    # 1. Continue mode refuses token_embd pointing to --stack-init-adapter --export-delta-only.
    m0, args = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="stack-init-adapter"):
        prepare_lora_student_from_init(m0, _cfg_dict(args), emb_sft, base_arch="llama")

    # 2. Stacked mode without export_delta_only refuses token_embd.
    m1, _ = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="export-delta-only"):
        prepare_lora_student_from_init(
            m1, _cfg_dict(args), emb_sft, base_arch="llama", stack_init_adapter=True
        )

    # 3. Tied model refuses token_embd even in Stacked Mode + export_delta_only.
    m_tied, args_tied = _tiny_dense(seed=0, tied=True)
    with pytest.raises(ValueError, match="tied embedding"):
        prepare_lora_student_from_init(
            m_tied,
            _cfg_dict(args_tied),
            emb_sft,
            base_arch="llama",
            stack_init_adapter=True,
            export_delta_only=True,
        )

    # 4. lora_rows non-static mode triggers RuntimeError guard.
    m_rows, _ = _tiny_dense(seed=0)
    prev_mode, prev_slots = lora_rows.mode(), lora_rows.n_slots()
    try:
        lora_rows.configure("rows", 1)
        with pytest.raises(RuntimeError, match="static mode"):
            prepare_lora_student_from_init(
                m_rows,
                _cfg_dict(args),
                emb_sft,
                base_arch="llama",
                stack_init_adapter=True,
                export_delta_only=True,
            )
    finally:
        lora_rows.configure(prev_mode, prev_slots)

    # 5. Untied model in static mode succeeds: sess.reference() matches SFT (incl. token_embd),
    #    and delta-only export omits token_embd and stacks cleanly!
    m_ok, _ = _tiny_dense(seed=0)
    info = prepare_lora_student_from_init(
        m_ok,
        _cfg_dict(args),
        emb_sft,
        base_arch="llama",
        rank=2,
        scale=2.0,
        keys=LORA_KEYS,
        stack_init_adapter=True,
        export_delta_only=True,
    )
    assert info.has_token_embd is True
    assert isinstance(m_ok.model.embed_tokens, LoRAKQuantEmbedding)

    ids = mx.array([[1, 5, 9, 13]], dtype=mx.int32)
    ref_m, _ = _tiny_dense(seed=0)
    apply_gguf_adapter(ref_m, _cfg_dict(args), emb_sft, base_arch="llama")
    ref_m.eval()
    ref_logits = ref_m(ids)
    mx.eval(ref_logits)

    with TrainingSession(m_ok, grad_checkpoint=False, rollout_batch_size=0, stacked_init=True) as sess:
        with sess.reference():
            got_ref = m_ok(ids)
            mx.eval(got_ref)
    assert float(mx.abs(got_ref - ref_logits).max().item()) < 1e-4

    # Export delta-only omits token_embd.
    delta_out = str(tmp_path / "emb_delta.gguf")
    exported_paths = [p for p, _a, _b in lora_modules_to_gguf(m_ok, export_delta_only=True)]
    assert not any("embed_tokens" in p for p in exported_paths)
    n_saved = save_trained_adapter(
        m_ok,
        _cfg_dict(args),
        base_arch="llama",
        out_path=delta_out,
        scale=None,
        rank=None,
        keys=None,
        base_names=_dense_base_names(args.num_hidden_layers),
        export_delta_only=True,
    )
    assert n_saved == len(exported_paths) > 0


# ---------------------------------------------------------------------------
# 4. VeRA and TinyLoRA: SVD, zero init, grad parity, tying, and GGUF export
# ---------------------------------------------------------------------------


@f32_exact
def test_vera_zero_init_grad_parity_reference_and_gguf_reload(tmp_path):
    base, args = _tiny_dense(seed=3)
    ids = mx.array([[1, 4, 8, 12, 16]], dtype=mx.int32)
    base.eval()
    base_logits = base(ids)
    mx.eval(base_logits)

    model, _ = _tiny_dense(seed=3)
    n = prepare_vera_student(model, rank=16, d_init=0.1, scale=1.0, keys=LORA_KEYS, seed=7)
    assert n == 14
    # Exact zero delta at step 0!
    model.eval()
    assert float(mx.abs(model(ids) - base_logits).max().item()) == 0.0

    # Train 2 offline DPO steps with grad_checkpoint=True and export standard GGUF LoRA.
    pairs = [
        {"prompt": "hi", "chosen": "ok yes", "rejected": "no bad"},
        {"prompt": "hey", "chosen": "good", "rejected": "worse"},
    ]
    out_path = str(tmp_path / "vera_export.gguf")
    res = rl_mod.train_rl_model(
        model,
        _SimpleTok(),
        _cfg_dict(args),
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            steps=2,
            prompts_per_step=2,
            micro_batch=1,
            adapter_type="vera",
            rank=16,
            vera_d_init=0.1,
            learning_rate=5e-2,
            grad_checkpoint=True,
            seed=7,
        ),
        out_path=out_path,
        base_arch="llama",
        base_names=_dense_base_names(args.num_hidden_layers),
        prepare_lora=False,
    )
    assert res["n_modules"] == 14
    model.eval()
    adapted_logits = model(ids)
    mx.eval(adapted_logits)
    assert float(mx.abs(adapted_logits - base_logits).max().item()) > 1e-4

    # sess.reference() must zero VeRA scale and reproduce exact base_logits.
    with TrainingSession(model, grad_checkpoint=False, rollout_batch_size=0) as sess:
        with sess.reference():
            ref_logits = model(ids)
            mx.eval(ref_logits)
    assert float(mx.abs(ref_logits - base_logits).max().item()) < 1e-5

    # Reload standard GGUF LoRA on clean base -> exact match!
    clean, _ = _tiny_dense(seed=3)
    apply_gguf_adapter(clean, _cfg_dict(args), out_path, base_arch="llama")
    clean.eval()
    reloaded = clean(ids)
    mx.eval(reloaded)
    assert float(mx.abs(reloaded - adapted_logits).max().item()) < 1e-4


@f32_exact
def test_tinylora_svd_tied_grads_checkpoint_and_gguf_reload(tmp_path):
    # Verify randomized SVD matches exact top-r SVD on a rank-2-dominant matrix.
    mx.random.seed(5)
    u_true = mx.random.normal((24, 2))
    v_true = mx.random.normal((2, 32))
    lin = nn.Linear(32, 24, bias=False)
    lin.weight = u_true @ v_true + 0.05 * mx.random.normal((24, 32))
    mx.eval(lin.parameters())
    v_mat, u_s_t = _randomized_top_svd(lin, in_dims=32, out_dims=24, rank=2, key=mx.random.key(0))
    u_exact, s_exact, vt_exact = mx.linalg.svd(lin.weight, stream=mx.cpu)
    approx_r = (u_s_t.T @ v_mat.T)
    exact_r = (u_exact[:, :2] * s_exact[:2][None, :]) @ vt_exact[:2, :]
    mx.eval(approx_r, exact_r)
    rel_err = float(mx.linalg.norm(approx_r - exact_r, stream=mx.cpu).item()) / float(
        mx.linalg.norm(exact_r, stream=mx.cpu).item()
    )
    assert rel_err < 1e-3

    # Fully tied TinyLoRA (tie=0, u=13 -> 13 effective trainable params!)
    base, args = _tiny_dense(seed=9)
    ids = mx.array([[1, 3, 7, 11, 15]], dtype=mx.int32)
    base.eval()
    base_logits = base(ids)
    mx.eval(base_logits)

    m_tied, _ = _tiny_dense(seed=9)
    n_mods, eff_params = prepare_tinylora_student(
        m_tied, rank=2, u_dim=13, tie=0, scale=1.0, keys=LORA_KEYS, seed=11
    )
    assert n_mods == 14
    assert eff_params == 13
    groups = tinylora_tie_groups(m_tied)
    assert len(groups) == 1 and len(groups[0]) == 14

    # Exact zero delta at step 0.
    m_tied.eval()
    assert float(mx.abs(m_tied(ids) - base_logits).max().item()) == 0.0

    # Verify tied grad sync produces identical gradients under grad_checkpoint=True vs False.
    def _loss(m):
        return mx.mean(m(ids) ** 2)

    _, g_nockpt = nn.value_and_grad(m_tied, _loss)(m_tied)
    g_nockpt = sync_tied_tinylora_grads(g_nockpt, groups)
    mx.eval(g_nockpt)
    flat_nockpt = dict(tree_flatten(g_nockpt))
    g0 = flat_nockpt[groups[0][0]]
    for p in groups[0][1:]:
        assert mx.allclose(flat_nockpt[p], g0).item()

    # Verify tied training through train_rl_model with grad_checkpoint=True keeps all
    # 14 modules' v vectors bit-for-bit identical and exports cleanly to standard GGUF LoRA!
    out_path = str(tmp_path / "tinylora_13p.gguf")
    pairs = [
        {"prompt": "hi", "chosen": "ok yes", "rejected": "no bad"},
        {"prompt": "hey", "chosen": "good", "rejected": "worse"},
    ]
    res = rl_mod.train_rl_model(
        m_tied,
        _SimpleTok(),
        _cfg_dict(args),
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            steps=2,
            prompts_per_step=2,
            micro_batch=1,
            adapter_type="tinylora",
            rank=2,
            tinylora_u=13,
            tinylora_tie=0,
            learning_rate=5e-2,
            grad_checkpoint=True,
            seed=11,
        ),
        out_path=out_path,
        base_arch="llama",
        base_names=_dense_base_names(args.num_hidden_layers),
        prepare_lora=False,
    )
    assert res["n_modules"] == 14

    vs = [m.v for _p, m in m_tied.named_modules() if isinstance(m, TinyLoRALinear)]
    assert len(vs) == 14
    assert float(mx.abs(vs[0]).max().item()) > 0.0
    for v_arr in vs[1:]:
        assert mx.array_equal(v_arr, vs[0]).item()

    m_tied.eval()
    adapted = m_tied(ids)
    mx.eval(adapted)
    assert float(mx.abs(adapted - base_logits).max().item()) > 1e-4

    clean, _ = _tiny_dense(seed=9)
    apply_gguf_adapter(clean, _cfg_dict(args), out_path, base_arch="llama")
    clean.eval()
    reloaded = clean(ids)
    mx.eval(reloaded)
    assert float(mx.abs(reloaded - adapted).max().item()) < 1e-4


@pytest.mark.skipif(not _is_gpu(), reason="KQuantLinear SVD test requires Metal GPU")
def test_tinylora_svd_on_kquant_linear():
    assert kq is not None and KQuantLinear is not None
    mx.random.seed(12)
    u_true = mx.random.normal((64, 2))
    v_true = mx.random.normal((2, 64))
    w = u_true @ v_true + 0.05 * mx.random.normal((64, 64))
    ql = KQuantLinear(64, 64, False, "q8_0")
    w_q, w_s = kq.quantize(w, "q8_0")
    ql.weight = w_q
    mx.eval(ql.weight)
    v_mat, u_s_t = _randomized_top_svd(ql, in_dims=64, out_dims=64, rank=2, key=mx.random.key(0))
    assert v_mat.shape == (64, 2)
    assert u_s_t.shape == (2, 64)
    assert bool(mx.all(mx.isfinite(v_mat)).item())
    assert bool(mx.all(mx.isfinite(u_s_t)).item())
    # Numerical parity against dequantized exact top-2 SVD.
    w_deq = kq.dequantize(w_q, w_s, "q8_0").astype(mx.float32)
    u_ex, s_ex, vt_ex = mx.linalg.svd(w_deq, stream=mx.cpu)
    approx_r = u_s_t.T @ v_mat.T
    exact_r = (u_ex[:, :2] * s_ex[:2][None, :]) @ vt_ex[:2, :]
    mx.eval(approx_r, exact_r)
    rel_err = float(mx.linalg.norm(approx_r - exact_r, stream=mx.cpu).item()) / float(
        mx.linalg.norm(exact_r, stream=mx.cpu).item()
    )
    assert rel_err < 1e-2
    # Sign canonicalization: max-abs entry of each column of u_s_t.T is >= 0.
    u_scaled = u_s_t.T
    for c in range(2):
        col = u_scaled[:, c]
        idx = int(mx.argmax(mx.abs(col)).item())
        assert float(col[idx].item()) >= 0.0


def test_vera_shared_basis_dedup_and_frozen_bytes():
    m, _args = _tiny_dense(seed=15)
    n_mods = prepare_vera_student(m, rank=16, keys=LORA_KEYS, seed=3)
    assert n_mods == 14
    vera_mods = [mod for _p, mod in m.named_modules() if isinstance(mod, VeRALinear)]
    assert len(vera_mods) == 14
    unique_a = {id(mod._a_rand_t) for mod in vera_mods}
    unique_b = {id(mod._b_rand_t) for mod in vera_mods}
    # 14 modules across 2 layers share only the unique input/output dims (<= 3 each).
    assert len(unique_a) <= 3
    assert len(unique_b) <= 3
    per_layer_naive = sum(float(mod._a_rand_t.nbytes + mod._b_rand_t.nbytes) for mod in vera_mods)
    dedup = frozen_adapter_nbytes(m)
    assert dedup > 0.0 and dedup < per_layer_naive * 0.5


def test_switch_lora_cpu_half_precision_gather_mm_guard():
    """Verify KQuantLoRASwitchLinear and StackedLoRASwitchLinear run cleanly on
    CPU with bfloat16/float16 activations via the float32 gather_mm guard."""
    assert kq is not None and KQuantSwitchLinear is not None
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(77)
        sw = KQuantSwitchLinear(4, 32, 32, False, "q8_0")
        w_f = mx.random.normal((4 * 32, 32)) * 0.05
        sw.weight = kq.quantize(w_f, "q8_0")[0].reshape(4, 32, -1)
        mx.eval(sw.weight)
        for dt in (mx.bfloat16, mx.float16):
            w_lora = KQuantLoRASwitchLinear.from_base(sw, r=2, scale=2.0)
            w_lora.lora_b = mx.ones_like(w_lora.lora_b) * 0.05
            x = mx.ones((3, 1, 32), dtype=dt)
            idx = mx.array([[0], [2], [1]], dtype=mx.uint32)
            out = w_lora(x, idx)
            mx.eval(out)
            assert out.dtype == dt and bool(mx.all(mx.isfinite(out)).item())

            w_stack = StackedLoRASwitchLinear(
                sw,
                sft_a_t=mx.ones((4, 32, 2), dtype=mx.float32) * 0.02,
                sft_b_t=mx.ones((4, 2, 32), dtype=mx.float32) * 0.02,
                sft_scale=20.0,
                r_rl=2,
                scale_rl=2.0,
            )
            w_stack.lora_b = mx.ones_like(w_stack.lora_b) * 0.05
            out_s = w_stack(x, idx)
            mx.eval(out_s)
            assert out_s.dtype == dt and bool(mx.all(mx.isfinite(out_s)).item())
    finally:
        mx.set_default_device(prev)


def test_stacked_token_embd_shape_mismatch_refused(tmp_path):
    """Stacked Mode token_embd must run _embedding_refusal and reject bad shapes."""
    m, args = _tiny_dense(seed=55)
    bad_path = str(tmp_path / "bad_embd.gguf")
    w = gguf.GGUFWriter(bad_path, "llama")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", 4.0)
    # Wrong vocab dim (vocab_size is 48, write 32 instead) with valid rank=2 orientation.
    w.add_tensor("token_embd.weight.lora_a", np.ones((32, 2), dtype=np.float32))
    w.add_tensor("token_embd.weight.lora_b", np.ones((args.hidden_size, 2), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    with pytest.raises(ValueError, match="token_embd rejected"):
        prepare_lora_student_from_init(
            m,
            _cfg_dict(args),
            bad_path,
            base_arch="llama",
            keys=LORA_KEYS,
            stack_init_adapter=True,
            export_delta_only=True,
        )


# ---------------------------------------------------------------------------
# 5. CLI validation, config refusals, and checkpoint fingerprints
# ---------------------------------------------------------------------------


def test_phase3_config_refusals_and_fingerprints(tmp_path):
    dummy_sft = tmp_path / "dummy.gguf"
    dummy_sft.write_bytes(b"GGUF")

    # Stacked / delta-only validation.
    with pytest.raises(ValueError, match="--stack-init-adapter requires --init-adapter"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(stack_init_adapter=True))
    with pytest.raises(ValueError, match="--export-delta-only requires --stack-init-adapter"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(init_adapter=str(dummy_sft), export_delta_only=True)
        )
    with pytest.raises(ValueError, match="--rescale-init-scale cannot be combined"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(
                init_adapter=str(dummy_sft),
                stack_init_adapter=True,
                rescale_init_scale=True,
            )
        )

    # VeRA / TinyLoRA refusals.
    with pytest.raises(ValueError, match="unsupported --adapter-type"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="dora"))
    with pytest.raises(ValueError, match="--vera-d-init requires --adapter-type vera"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(vera_d_init=0.5))
    with pytest.raises(ValueError, match="--tinylora-u and --tinylora-tie require"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(tinylora_u=4))

    # Default learning rates by (adapter_type, algo).
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="dr_grpo", adapter_type="lora")) == 1e-4
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="dpo", adapter_type="lora")) == 1e-5
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="simpo", adapter_type="lora")) == 1e-5
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="dr_grpo", adapter_type="vera")) == 1e-2
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="dpo", adapter_type="vera")) == 1e-3
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="simpo", adapter_type="vera")) == 1e-3
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="dr_grpo", adapter_type="tinylora")) == 1e-2
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="dpo", adapter_type="tinylora")) == 1e-2
    assert rl_ckpt.effective_learning_rate(rl_mod.RLConfig(algo="simpo", adapter_type="tinylora")) == 1e-2
    with pytest.raises(ValueError, match="--init-adapter is not supported"):
        rl_mod.validate_rl_config(
            rl_mod.RLConfig(adapter_type="vera", init_adapter=str(dummy_sft))
        )
    with pytest.raises(ValueError, match="--expert-lora is not supported"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="tinylora", expert_lora=True))
    with pytest.raises(ValueError, match="--lora-alpha and --rslora apply only"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="vera", rslora=True))
    with pytest.raises(ValueError, match="--lora-plus-ratio applies only"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="tinylora", lora_plus_ratio=4.0))

    # Fingerprint distinguishes adapter_type, expert_lora, stack_init_adapter, etc.
    def _fp(cfg):
        return rl_ckpt.rl_fingerprint(
            cfg,
            lora_mult=rl_mod._fingerprint_lora_mult(cfg),
            model_ident={"arch": "llama"},
            prompts_hash="abc",
        )

    fp_lora = _fp(rl_mod.RLConfig())
    fp_vera = _fp(rl_mod.RLConfig(adapter_type="vera"))
    fp_tiny = _fp(rl_mod.RLConfig(adapter_type="tinylora", tinylora_u=4, tinylora_tie=0))
    fp_exp = _fp(rl_mod.RLConfig(expert_lora=True, expert_rank=4))
    assert fp_vera["rank"] == 64 and fp_tiny["rank"] == 2 and fp_lora["rank"] == 8
    assert fp_lora != fp_vera != fp_tiny != fp_exp

    # export_delta_only is an export-only choice and stays outside the fingerprint.
    fp_stack = _fp(
        rl_mod.RLConfig(init_adapter=str(dummy_sft), stack_init_adapter=True)
    )
    fp_delta = _fp(
        rl_mod.RLConfig(
            init_adapter=str(dummy_sft),
            stack_init_adapter=True,
            export_delta_only=True,
        )
    )
    assert fp_stack == fp_delta


@f32_exact
@pytest.mark.parametrize("mode", ["expert_lora", "stacked", "vera", "tinylora_tied"])
def test_phase3_checkpoint_resume_equivalence(tmp_path, mode):
    """Two continuous steps must match 1 step + checkpoint save + --resume 1 step
    across expert LoRA, Stacked Mode, VeRA, and tied TinyLoRA."""
    pairs = [
        {"prompt": "hi", "chosen": "ok yes", "rejected": "no bad"},
        {"prompt": "hey", "chosen": "good", "rejected": "worse"},
        {"prompt": "yo", "chosen": "fine", "rejected": "nope"},
        {"prompt": "sup", "chosen": "great", "rejected": "terrible"},
    ]
    ids = mx.array([[1, 3, 7, 11]], dtype=mx.int32)
    is_moe = mode == "expert_lora"

    init_path = None
    if mode == "stacked":
        sft_m, sft_args = _tiny_dense(seed=40)
        prepare_lora_student(sft_m, rank=2, scale=4.0, keys=LORA_KEYS)
        mx.random.seed(41)
        for _p, mod in sft_m.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_b = mx.random.normal(mod.lora_b.shape) * 0.05
        mx.eval(sft_m.parameters())
        init_path = str(tmp_path / "sft.gguf")
        save_trained_adapter(
            sft_m,
            _cfg_dict(sft_args),
            out_path=init_path,
            base_arch="llama",
            base_names=_dense_base_names(sft_args.num_hidden_layers),
        )

    def _build():
        if is_moe:
            m, args = _tiny_moe(seed=42)
            return m, args, "qwen3moe", _moe_base_names(args.num_hidden_layers)
        m, args = _tiny_dense(seed=40)
        return m, args, "llama", _dense_base_names(args.num_hidden_layers)

    def _cfg(steps, ckpt_dir=None, resume=False, save_every=1):
        kw = dict(
            algo="dpo",
            steps=steps,
            prompts_per_step=2,
            micro_batch=1,
            learning_rate=2e-2,
            grad_checkpoint=(mode == "tinylora_tied"),
            seed=7,
            ckpt_dir=ckpt_dir,
            resume=resume,
            save_every=save_every,
        )
        if mode == "expert_lora":
            kw.update(rank=2, expert_lora=True, expert_rank=2)
        elif mode == "stacked":
            kw.update(rank=4, scale=2.0, init_adapter=init_path, stack_init_adapter=True)
        elif mode == "vera":
            kw.update(adapter_type="vera", rank=8, vera_d_init=0.2)
        elif mode == "tinylora_tied":
            kw.update(adapter_type="tinylora", rank=2, tinylora_u=4, tinylora_tie=0)
        return rl_mod.RLConfig(**kw)

    # Continuous 2-step run.
    m_full, args, arch, bnames = _build()
    out_full = str(tmp_path / f"{mode}_full.gguf")
    rl_mod.train_rl_model(
        m_full,
        _SimpleTok(),
        _cfg_dict(args),
        dpo_pairs=pairs,
        config=_cfg(steps=2),
        out_path=out_full,
        base_arch=arch,
        base_names=bnames,
        prepare_lora=True,
    )
    m_full.eval()
    logits_full = m_full(ids)
    mx.eval(logits_full)

    # Split run: stop after step 1, then resume to step 2.
    ckpt_dir = str(tmp_path / f"{mode}_ckpt")
    m_part1, _, _, _ = _build()
    seen_steps = 0

    def _log_step(msg: str) -> None:
        nonlocal seen_steps
        if msg.startswith("[rl] step "):
            seen_steps += 1

    rl_mod.train_rl_model(
        m_part1,
        _SimpleTok(),
        _cfg_dict(args),
        dpo_pairs=pairs,
        config=_cfg(steps=2, ckpt_dir=ckpt_dir, resume=False, save_every=1),
        out_path=None,
        base_arch=arch,
        base_names=bnames,
        prepare_lora=True,
        should_stop=lambda: seen_steps >= 1,
        log_fn=_log_step,
    )
    assert seen_steps == 1
    m_part2, _, _, _ = _build()
    out_resumed = str(tmp_path / f"{mode}_resumed.gguf")
    rl_mod.train_rl_model(
        m_part2,
        _SimpleTok(),
        _cfg_dict(args),
        dpo_pairs=pairs,
        config=_cfg(steps=2, ckpt_dir=ckpt_dir, resume=True, save_every=1),
        out_path=out_resumed,
        base_arch=arch,
        base_names=bnames,
        prepare_lora=True,
    )
    m_part2.eval()
    logits_resumed = m_part2(ids)
    mx.eval(logits_resumed)

    assert float(mx.abs(logits_full - logits_resumed).max().item()) < 1e-5
    if mode == "tinylora_tied":
        vs = [m.v for _p, m in m_part2.named_modules() if isinstance(m, TinyLoRALinear)]
        assert len(vs) > 1
        for v_arr in vs[1:]:
            assert mx.array_equal(v_arr, vs[0]).item()

    # Reloaded GGUF adapters from continuous vs resumed runs also match.
    c1, _, _, _ = _build()
    c2, _, _, _ = _build()
    apply_gguf_adapter(c1, _cfg_dict(args), out_full, base_arch=arch)
    apply_gguf_adapter(c2, _cfg_dict(args), out_resumed, base_arch=arch)
    c1.eval()
    c2.eval()
    r1, r2 = c1(ids), c2(ids)
    mx.eval(r1, r2)
    assert float(mx.abs(r1 - r2).max().item()) < 1e-5


def test_phase3_cli_flags_parsed():
    from gmlx.commands.rl import _build_parser

    p = _build_parser("gmlx rl")
    ns = p.parse_args(
        [
            "model.gguf",
            "--adapter-out",
            "out.gguf",
            "--adapter-type",
            "tinylora",
            "--vera-d-init",
            "0.25",
            "--tinylora-u",
            "13",
            "--tinylora-tie",
            "0",
            "--init-adapter",
            "sft.gguf",
            "--stack-init-adapter",
            "--export-delta-only",
            "--expert-lora",
            "--expert-rank",
            "4",
        ]
    )
    assert ns.adapter_type == "tinylora"
    assert ns.vera_d_init == 0.25
    assert ns.tinylora_u == 13
    assert ns.tinylora_tie == 0
    assert ns.stack_init_adapter is True
    assert ns.export_delta_only is True
    assert ns.expert_lora is True
    assert ns.expert_rank == 4


@pytest.mark.skipif(
    not _is_gpu(), reason="K-quant Qwen3-MoE expert LoRA test requires Metal GPU"
)
def test_kquant_qwen3_moe_expert_lora_eval_train_export_reload(tmp_path):
    """End-to-end GPU test on a real K-quant Qwen3-MoE model: eval decode,
    wide prefill, Stage 2 backward, GGUF export, and reload parity."""
    import tiny_train_archs as tta

    model, cfg, case = tta.build("qwen3_moe")
    bnames = tta.base_names(model, case.gguf_arch, tta.num_layers(cfg))
    ids = mx.array([[1, 5, 9, 13, 17, 21]], dtype=mx.int32)

    # Zero-init matches base logits within bf16 fused-vs-unfused tolerance.
    with tta.Selections() as sel:
        base_full, base_dec = tta.eval_logits(model, ids, sel, "record")
        n_adapted = prepare_lora_student(
            model,
            rank=2,
            scale=2.0,
            keys=LORA_KEYS,
            expert_lora=True,
            expert_rank=2,
        )
        n_sw = sum(
            1 for _p, m in model.named_modules() if isinstance(m, KQuantLoRASwitchLinear)
        )
        assert n_sw == tta.num_layers(cfg)
        assert n_adapted > n_sw
        z_full, z_dec = tta.eval_logits(model, ids, sel, "replay")
    assert tta.rel(base_full, z_full) < 2e-2
    assert tta.rel(base_dec, z_dec) < 2e-2

    # Train 1 step inside TrainingSession (with Stage 2 grad checkpointing).
    with TrainingSession(
        model,
        grad_checkpoint=True,
        rollout_batch_size=0,
        max_total_tokens=16,
        micro_batch=1,
        base_arch=case.gguf_arch,
        force=True,
    ) as sess:
        with sess.train_step():
            def _loss(m):
                out = tta.logits_of(m(ids))
                return mx.mean(out.astype(mx.float32) ** 2)

            loss_val, grads = nn.value_and_grad(model, _loss)(model)
            mx.eval(loss_val, grads)
            flat_g = dict(tree_flatten(grads))
            exp_grads = [
                g for k, g in flat_g.items()
                if "down_proj.lora_b" in k and g.ndim == 3
            ]
            assert len(exp_grads) == n_sw
            assert any(float(mx.abs(g).max().item()) > 0.0 for g in exp_grads)

            # Apply a deterministic non-zero update to all lora_b weights.
            mx.random.seed(19)
            for _p, mod in model.named_modules():
                if isinstance(mod, (LoRALinear, KQuantLoRASwitchLinear)):
                    mod.lora_b = mx.random.normal(mod.lora_b.shape) * 0.02
            mx.eval(model.parameters())

    adapted_full, adapted_dec = tta.eval_logits(model, ids)
    assert tta.rel(base_full, adapted_full) > 1e-3

    out_path = str(tmp_path / "qwen3_moe_expert.gguf")
    save_trained_adapter(
        model, cfg, out_path=out_path, base_arch=case.gguf_arch, base_names=bnames
    )

    clean, cfg2, _ = tta.build("qwen3_moe")
    apply_gguf_adapter(clean, cfg2, out_path, base_arch=case.gguf_arch)
    with tta.Selections() as sel2:
        adapted_full, adapted_dec = tta.eval_logits(model, ids, sel2, "record")
        rel_full, rel_dec = tta.eval_logits(clean, ids, sel2, "replay")
    assert tta.rel(adapted_full, rel_full) < 2e-2
    assert tta.rel(adapted_dec, rel_dec) < 2e-2


@pytest.mark.skipif(
    not _is_gpu(), reason="Hadamard-folded TinyLoRA SVD test requires Metal GPU"
)
def test_tinylora_hadamard_model_eval_mode_svd_and_train(tmp_path):
    """TinyLoRA SVD must work on a Hadamard-folded model left in eval mode by
    load_model() (KQuantHadamard lacks a VJP in eval mode) and restore eval mode."""
    import tiny_train_archs as tta

    model, cfg, case = tta.build("qwen3_5_hadamard")
    model.eval()
    assert not model.training

    n_mods, eff_params = prepare_tinylora_student(
        model,
        rank=2,
        u_dim=4,
        tie=0,
        scale=1.0,
        keys=LORA_KEYS,
        seed=3,
    )
    assert n_mods > 0
    assert eff_params == 4
    # Must restore caller's eval mode after SVD completes.
    assert not model.training

    ids = mx.array([[1, 5, 9, 13, 17, 21]], dtype=mx.int32)
    with TrainingSession(
        model,
        grad_checkpoint=True,
        rollout_batch_size=0,
        max_total_tokens=16,
        micro_batch=1,
        base_arch=case.gguf_arch,
        force=True,
    ) as sess:
        with sess.train_step():
            def _loss(m):
                out = tta.logits_of(m(ids))
                return mx.mean(out.astype(mx.float32) ** 2)

            loss_val, grads = nn.value_and_grad(model, _loss)(model)
            mx.eval(loss_val, grads)
            flat_g = dict(tree_flatten(grads))
            assert flat_g and any(float(mx.abs(g).max().item()) > 0.0 for g in flat_g.values())
