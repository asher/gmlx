"""Leaf-swap installer + the GGUF-runtime-specific kquant / native-fp / LoRA modules.

The canonical kquant ``nn.Module`` subclasses (``KQuantLinear`` /
``KQuantEmbedding`` / ``KQuantSwitchLinear`` / ``KQuantMultiLinear``) live in
``mlx_kquant.nn`` and are imported here. Each stores the GGUF wire bytes directly
as a ``uint8`` ``weight`` and dispatches through the standalone ``mlx_kquant``
extension (``kq.dequantize`` / ``kq.quantized_matmul`` / ``kq.gather_qmm``) on a
stock, unmodified ``mlx`` wheel. This module keeps the pieces specific to the GGUF
runtime: the micro-scaling float experts (``NativeFPSwitchLinear``), the live
GGUF-LoRA wrapper (``LoRAKQuantLinear`` / ``install_lora_adapter``), and the
leaf-swap installer.

``install_kquant_modules`` is the module-swap seam: it walks the constructed
mlx-lm model's leaf modules and replaces each ``Linear`` / ``Embedding`` /
``SwitchLinear`` whose ``<path>.weight`` carries a codec with the matching kquant
(or native-fp) equivalent. It is arch-generic - driven entirely by codec strings -
so generalizing architecture coverage never touches this file.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import os
import re

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map, tree_map_with_path

from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear

try:  # absorbed-MLA module (deepseek_v3 family); absent on older mlx-lm.
    from gmlx._vendor.mlx_lm.models.mla import MultiLinear
except Exception:  # pragma: no cover - depends on installed mlx-lm version
    MultiLinear = None

from mlx_kquant.nn import (
    KQuantEmbedding,
    KQuantLinear,
    KQuantMultiLinear,
    KQuantSwitchLinear,
)

from .native_fp import NATIVE_FP_CODECS, NATIVE_FP_GEOMETRY
from .out_scale import has_out_scale, wrapped_scale
from .planar_int8 import (
    PLANAR_INT8_CODEC,
    KQuantInt8Embedding,
    KQuantInt8Linear,
    KQuantInt8SwitchLinear,
    _require_kq_planar_int8,
    install_planar_int8_moe_fusion,
)
from . import expert_store
import gmlx.lora_rows as lora_rows
from gmlx import mlx_guards
from .dtypes import activation_dtype
from gmlx.envflags import (env_auto_bool, env_bool, env_choice, env_float,
                           env_int)
from gmlx.loaded_modules import loaded
from .transforms import qk_permute_wire
from . import router_one as _router_one

_SWITCH_TYPES = None


def switch_layer_types() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """(SwitchLinear origins, SwitchGLU origins) for identity checks.

    mlx-vlm vendors mlx-lm's switch_layers module, so models built from
    mlx-vlm instantiate its copies of these classes - functionally
    identical but distinct types. Every isinstance/type check on MoE expert
    layers must accept either origin. Lazy: importing mlx_vlm here would pull
    the whole VLM stack into plain text-model loads.
    """
    global _SWITCH_TYPES
    if _SWITCH_TYPES is None:
        from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
        from gmlx._vendor.mlx_vlm.models import switch_layers as _vlm_sl

        _SWITCH_TYPES = ((SwitchLinear, _vlm_sl.SwitchLinear),
                         (SwitchGLU, _vlm_sl.SwitchGLU))
    return _SWITCH_TYPES


def _glu_block_call(glu, x, indices):
    """``SwitchGLU`` forward through the mlx-lm body, which is also the
    mlx-vlm 0.6 body: a block of positions takes one gather per projection.
    The mlx-vlm 0.7 body sends 1 < T <= 8 positions through a per-position
    loop when its exact kernels decline, and they decline on every gmlx
    switch linear. The fused subclasses fall back here, never to
    ``super().__call__``."""
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

    return SwitchGLU.__call__(glu, x, indices)


_SWITCH_MLP_TYPES = None


def switch_mlp_types() -> tuple[type, ...]:
    """SwitchMLP origins (mlx-lm and mlx-vlm): the two-projection
    ``fc1 -> act -> fc2`` expert stacks of nemotron_h and phixtral. Expert
    streaming treats them as up/down stacks with no gate."""
    global _SWITCH_MLP_TYPES
    if _SWITCH_MLP_TYPES is None:
        from gmlx._vendor.mlx_lm.models.switch_layers import SwitchMLP
        from gmlx._vendor.mlx_vlm.models import switch_layers as _vlm_sl

        _SWITCH_MLP_TYPES = (SwitchMLP, _vlm_sl.SwitchMLP)
    return _SWITCH_MLP_TYPES


def switch_cpu_kinds() -> tuple:
    """The vendored expert-layer types and forwards that expert streaming's
    CPU-stream forwards have a form of: (SwiGLU types, the affine
    QuantizedSwitchLinear types, SwitchLinear types, mlx-lm SwitchGLU
    forward, mlx-vlm SwitchGLU forward, SwitchMLP forwards, the widest
    mlx-vlm per-position decode). Each forward is the stock one under any
    wrap a capture holds on the class while this runs."""
    from gmlx._vendor.mlx_lm.models import switch_layers as lm_sl
    from gmlx._vendor.mlx_vlm.models import switch_layers as vlm_sl
    from gmlx._vendor.mlx_vlm.models.linear import DECODE_BLOCK_SIZE
    from gmlx.upstream.patching import root

    return ((lm_sl.SwiGLU, vlm_sl.SwiGLU),
            (lm_sl.QuantizedSwitchLinear, vlm_sl.QuantizedSwitchLinear),
            (lm_sl.SwitchLinear, vlm_sl.SwitchLinear),
            root(lm_sl.SwitchGLU.__call__), root(vlm_sl.SwitchGLU.__call__),
            (root(lm_sl.SwitchMLP.__call__), root(vlm_sl.SwitchMLP.__call__)),
            DECODE_BLOCK_SIZE)


def stock_glu_calls() -> tuple:
    """The SwitchGLU forwards that ``glu_unsorted_call`` reproduces."""
    from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU

    return (SwitchGLU.__call__,)


def glu_unsorted_call(glu, x, indices):
    """The mlx-lm ``SwitchGLU`` body without the sort. Each row takes its
    own gathered matvec at every width, so a row's result does not depend
    on the other rows or on the expert count of the stack."""
    x = mx.expand_dims(x, (-2, -3))
    x_up = glu.up_proj(x, indices)
    x_gate = glu.gate_proj(x, indices)
    y = glu.down_proj(glu.activation(x_up, x_gate), indices)
    return y.squeeze(-2)


class NativeFPSwitchLinear(nn.Module):
    """MoE expert linear backed by an MLX native-fp codec (mxfp4 / nvfp4).

    Counterpart to ``KQuantSwitchLinear`` but for the micro-scaling float
    formats: stores MLX's native packed ``weight`` (uint32) + ``scales`` (uint8)
    and dispatches through the stock ``mx.gather_qmm(..., mode=<codec>)`` kernel
    - no kquant extension call. The GGUF wire bytes are de-interleaved into this
    layout at load (see ``native_fp.repack_native_fp_weights``).
    """

    def __init__(self, num_experts: int, output_dims: int, input_dims: int,
                 bias: bool, codec: str):
        super().__init__()
        gs, bits, _, _ = NATIVE_FP_GEOMETRY[codec]
        self.group_size = gs
        self.bits = bits
        self.mode = codec
        packed_per_row = input_dims * bits // 32       # uint32 words per row
        scales_per_row = input_dims // gs              # one scale per group
        self.weight = mx.zeros((num_experts, output_dims, packed_per_row),
                               dtype=mx.uint32)
        self.scales = mx.zeros((num_experts, output_dims, scales_per_row),
                               dtype=mx.uint8)
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        self.freeze()

    def __call__(self, x, indices, sorted_indices=False):
        x = mx.gather_qmm(
            x, self["weight"], self["scales"],
            rhs_indices=indices, transpose=True,
            group_size=self.group_size, bits=self.bits, mode=self.mode,
            sorted_indices=sorted_indices)
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x

    def _extra_repr(self):
        n, m, w = self.weight.shape
        return (f"num_experts={n}, output_dims={m}, packed_per_row={w}, "
                f"mode={self.mode}")


# Decode routes through kq.moe_glu_gather / kq.gather_qmv_bias when True (see
# install_fused_moe_glu); module-level so A/B tools can flip it per call.
_FUSED_MOE_ENABLED = True

# Block-level fusion (shared expert folded into the gather + routing mix
# folded into the down projection) on top of _FUSED_MOE_ENABLED; separate so
# A/B tools can isolate the block-level win from the plain fused gathers.
_FUSED_MOE_BLOCK_ENABLED = True

# Router fusion (one matvec on the concatenated router + shared-gate weight,
# then kq.moe_router_topk for softmax/top-k/norm/sigmoid in one dispatch) on
# top of _FUSED_MOE_BLOCK_ENABLED; separate for A/B attribution.
_FUSED_MOE_ROUTER_ENABLED = True

# The router matvec at token widths 2..16 takes kq.skinny_matmul: MLX's
# f32 GEMM leaves the exact GEMV path at width 2 and runs the router
# weight 3-5x under its bytes as TF32, so a speculative verify spent
# more on the router than on the experts' bytes per token. The kernel
# accumulates in f32, like width 1. GMLX_KQ_SKINNY=0 keeps the matmul.
_FUSED_MOE_SKINNY_ROUTER = env_bool("GMLX_KQ_SKINNY", True)

# The half dtype the fused block computes in when its input is float32.
_FUSED_MOE_F32_ACT = mx.bfloat16

# An expert id that names no expert, in a fused switch call with
# absent=True (absent_ok): its pairs read no weights and add nothing.
ABSENT_ID = 0x80000000


# Rows up to which the float32 router runs as 16-row skinny chunks; past
# it the chunks' weight rereads cost more than the TF32 GEMM.
_ROUTER_F32_MAX_ROWS = 64


def _router_logits(kq, xf: mx.array, rc: mx.array) -> mx.array:
    """``xf @ rc.T`` in float32 for the fused router, ``xf`` [t, D]. Past
    16 rows, up to _ROUTER_F32_MAX_ROWS, the skinny kernel runs a 16-row
    chunk at a time: the f32 matmul there is TF32, and a row in a wide
    decode batch picked other experts than it does alone."""
    t = xf.shape[0]
    if (
        _FUSED_MOE_SKINNY_ROUTER
        and 2 <= t <= _ROUTER_F32_MAX_ROWS
        and xf.shape[-1] % 4 == 0
        and rc.dtype == mx.float32
        and xf.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and hasattr(kq, "skinny_matmul")
    ):
        if t <= 16:
            return kq.skinny_matmul(xf, rc)
        return mx.concatenate([kq.skinny_matmul(xf[i:i + 16], rc)
                               for i in range(0, t, 16)], axis=0)
    return xf.astype(rc.dtype) @ rc.T

# The fused router at token widths up to 16 as one op
# (kq.moe_router_matmul_topk: the skinny_matmul kernels and the router
# epilogue, with no logits array), for a block class that opts in
# (kq_router_mm). At 2..16 rows its outputs are those of the two ops it
# replaces. At one row the logits leave MLX's matvec for the kernel that
# wider calls already run, a rounding-level change that saves a cast and
# a matmul launch a layer. GMLX_KQ_ROUTER_MM=0 keeps the two ops.
_FUSED_MOE_ROUTER_MM = env_bool("GMLX_KQ_ROUTER_MM", True)


def _router_topk(kq, xf: mx.array, rc: mx.array, top_k: int, norm: bool,
                 mm: bool = False, rc16=None):
    """The fused router's picks and scores for ``xf`` [t, D]: experts
    ``[t, top_k]`` and scores ``[t, top_k + 1]``, the shared gate last.
    Uses kq.moe_router_matmul_topk directly (including half-float lane rows
    ``rc16`` up to 32 rows with direct replay counter safety)."""
    t = xf.shape[0]
    if (
        mm
        and rc16 is not None
        and _FUSED_MOE_ROUTER_MM
        and _FUSED_MOE_SKINNY_ROUTER
        and 1 <= t <= 32
        and xf.shape[-1] % 128 == 0
        and rc16.ndim == 2
        and rc16.shape[1] == xf.shape[-1]
        and rc16.dtype in (mx.float16, mx.bfloat16)
        and xf.dtype in (mx.float16, mx.bfloat16)
        and 1 <= top_k <= min(rc16.shape[0] - 1, 16)
        and rc16.shape[0] <= 1025
    ):
        return kq.moe_router_matmul_topk(xf, rc16, top_k, norm)
    if (
        mm
        and _FUSED_MOE_ROUTER_MM
        and _FUSED_MOE_SKINNY_ROUTER
        and 1 <= t <= 16
        and xf.shape[-1] % 4 == 0
        and rc.dtype == mx.float32
        and rc.shape[0] <= 1025
        and xf.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and hasattr(kq, "moe_router_matmul_topk")
    ):
        return kq.moe_router_matmul_topk(xf, rc, top_k, norm)
    return kq.moe_router_topk(_router_logits(kq, xf, rc), top_k, norm)


router_lane_rows = _router_one.lane_rows

# Decoder-layer glue fusion (fused residual+rmsnorm dispatch cuts around the
# gemma-4 layer body) on top of _FUSED_MOE_ENABLED; separate for A/B
# attribution.
_FUSED_MOE_GLUE_ENABLED = True

# Norm handoff in the fused gemma-4 layer body. Each residual add also
# produces the norm that reads it, in one bit-identical kq.add_rmsnorm_norm
# dispatch. After attention that is the pre-feedforward norm, and at the
# close it is the next layer's input norm. Separate for A/B attribution.
_NORM_HANDOFF_ENABLED = True

# Prefill gate+up concat: sorted-prefill expert calls run one gather on the
# concatenated [E, 2*inter] gate+up wire bytes instead of two, halving the
# gather launches (and tile-map builds on the seg path) per MoE layer. Costs
# one extra resident copy of the gate+up expert bytes, so the install caps
# the model-wide copy at GMLX_MOE_GATEUP_CONCAT_MAX_MB (expert-heavy MoE
# models would double most of their weight bytes and blow the wired limit).
# GMLX_MOE_GATEUP_CONCAT=0 disables (skips the install-time concat too).
_GATEUP_CONCAT_ENABLED = env_bool("GMLX_MOE_GATEUP_CONCAT", True)
# Sorted-prefill MoE: the gather back to token order, the score multiply
# and the sum over the routed slots as one mlx-kquant dispatch
# (gather_mix) after the down gather. GMLX_MOE_MIX_PREFILL=0 keeps the
# eager unsort and mix.
_MIX_PREFILL_ENABLED = env_bool("GMLX_MOE_MIX_PREFILL", True)
# Sorted-prefill MoE of a block that mixes in the activation dtype: the
# same three steps as one kernel with the op chain's bits
# (kq_prefill_mixed). GMLX_MOE_MIX_BITS=0 keeps the ops.
_MIX_BITS_ENABLED = env_bool("GMLX_MOE_MIX_BITS", True)
# Sorted-prefill MoE: the gate and up gathers read each token's row through
# the sort's row map, where the installed mlx-kquant takes x_rows, or a
# sorted copy of the activations. The copy measured faster on q4_k and q6_k
# experts (gemma-4-26B-A4B UD-Q4_K_XL by 1%, Hy4-flash Q6_K by 3.5%) and
# slower on q4_1 (flint, by 3.6%), so unset, those two codecs take the copy
# and every other codec the map. GMLX_MOE_ROW_MAP=1 maps every codec, 0
# copies for every codec.
_ROW_MAP_ENABLED = env_auto_bool("GMLX_MOE_ROW_MAP")
_ROW_COPY_CODECS = frozenset({"q4_k", "q6_k"})
_GATEUP_CONCAT_MAX_MB = env_int("GMLX_MOE_GATEUP_CONCAT_MAX_MB", 2048)
# The copy is built at the first sorted-prefill call, when the weights are
# resident and the live memory is known. It must leave this much room under
# the memory ceiling (the serve governor's ceiling, see gmlx.serve.capacity)
# for prefill transients; a model that already sits near the ceiling keeps
# that room instead of a second copy of one layer's experts. 0 disables the
# check (the install budget alone decides).
_GATEUP_CONCAT_HEADROOM_GB = env_float("GMLX_MOE_GATEUP_CONCAT_HEADROOM_GB", 8.0)
_GATEUP_SKIP_LOGGED = False


def _kq_fused_device_ok(*mods) -> bool:
    """The fused kq decode kernels are Metal-only. A fused branch must fall
    back to the stock path (which has CPU implementations) when the call has
    to honor a CPU placement: any of ``mods`` is pinned to the CPU stream by
    the streaming offload (``_kq_cpu_only``), or the call is already running
    with a CPU default device (``--stream-cpu``, or inside the offload
    wrapper's ``mx.stream(mx.cpu)`` scope). Without this, ``--stream-cpu``
    decode on an over-RAM model dies at the first token with "[mlx_kquant.*] has no
    CPU implementation" and in-RAM placement overrides silently run on the
    GPU."""
    for m in mods:
        if getattr(m, "_kq_cpu_only", False):
            return False
    return mx.default_device() != mx.cpu


# mlx-kquant picks the GLU gather kernel by call size, and each kernel
# rounds differently. Under 2**16 output rows (N * k * t) at K >= 512 it
# splits K over 16 lanes instead of 8. For q6_k and q8_0 the dedupe kernels
# of t = 2..8 use the generic code, not the tuned code.
_KQ_GLU_WIDE_ROWS = 1 << 16
_KQ_GLU_WIDE_MIN_K = 512
_KQ_DEDUP_MAX_T = 8
_KQ_TUNED_CODECS = ("q6_k", "q8_0")


def _kq_row_floor(glu, k: int, d_in: int, caps=None) -> int:
    """Fewest rows at which the fused GLU and down gathers of ``glu`` run
    the same kernels as at every larger width. A gate codec on kq's qf
    kernels gives each row the same GLU bits at every width, and one row is
    enough when the down codec is on them too."""
    gate = glu.gate_proj.kquant_type
    # A gate and up pair in two codecs never runs the qf kernels.
    if (caps is not None and caps.qf_codec(gate)
            and glu.up_proj.kquant_type == gate):
        return 1 if caps.qf_codec(glu.down_proj.kquant_type) else 2
    floor = 2
    n = glu.gate_proj.weight.shape[1]
    if d_in >= _KQ_GLU_WIDE_MIN_K:
        floor = max(floor, -(-_KQ_GLU_WIDE_ROWS // (n * k)))
    if gate in _KQ_TUNED_CODECS:
        floor = max(floor, _KQ_DEDUP_MAX_T + 1)
    return floor


# Fused-MoE decode: capability probe


class _FusedMoeCaps:
    """One install_fused_moe_glu run's view of the fused kq ops: which ops
    the installed mlx-kquant build ships, which codecs they cover, and the
    install-time env gates. Factories bake a probe into each fused subclass,
    so a subclass never outlives the capabilities it was built against."""

    def __init__(self):
        import mlx_kquant as kq

        self.kq = kq
        self.enabled = os.environ.get("GMLX_FUSED_MOE", "1") != "0"
        self.has_base = (hasattr(kq, "moe_glu_gather")
                         and hasattr(kq, "gather_qmv_bias"))
        self.has_kq_fused = hasattr(kq, "moe_glu_gather_kq")
        _, self.glu_types = switch_layer_types()
        # Gate and up stacks in different codecs: kq builds that list the
        # pair run them in one fused gather (up_kquant_type).
        self._glu_pair = getattr(kq, "moe_glu_pair_has_kernel", None)

        codecs = (
            "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0",
            "q4_0", "q4_1", "q5_0", "q5_1",
            "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs",
            "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m",
        )
        # Codecs that joined the fused family after the capability query
        # itself; sniff it so older kq builds keep them unfused.
        kq_has_glu = getattr(kq, "codec_has_moe_glu", None)
        if kq_has_glu is not None:
            codecs += tuple(
                c for c in ("mxfp4", "nvfp4", "stq1_0", "q2_0")
                if kq_has_glu(c))
        self.kq_fused_codecs = codecs
        # Codecs whose fused gathers run on kq's qf kernels, which give each
        # row the same bits at every call width; absent on older kq builds.
        self._moe_qf = getattr(kq, "moe_qf_kernels", None)
        # Shared-expert codecs allowed to differ from the expert stacks (the
        # only mixed combos with kernels); needs the shexp_kquant_type-aware
        # ops.
        mix_doc = getattr(
            getattr(kq, "gather_qmv_mix_kq", None), "__doc__", "") or ""
        self.shexp_upcast = (
            ("q6_k", "q8_0") if "shexp_kquant_type" in mix_doc else ())
        # q5_k shared experts (UD builds) joined later; same docstring sniff.
        if "q5_k" in mix_doc:
            self.shexp_upcast += ("q5_k",)
        # Per-triple queries for shared experts outside the upcast set
        # (low-bit files that give the shared gate and up tensors their own
        # codecs); absent on older kq builds. GMLX_FUSED_MOE_SHEXP_SPLIT=0
        # keeps such blocks on the fused router alone.
        split_on = os.environ.get("GMLX_FUSED_MOE_SHEXP_SPLIT", "1") != "0"
        self._shexp_glu_fn = getattr(kq, "shexp_glu_combo_has_kernel", None)
        self._shexp_mix_fn = getattr(kq, "shexp_mix_combo_has_kernel", None)
        self.shexp_glu_combo = self._shexp_glu_fn if split_on else None
        self.shexp_mix_combo = self._shexp_mix_fn if split_on else None
        # Whether the folded down gather of a codec pair runs slot-parallel
        # at verify widths; absent on older kq builds.
        self.shexp_mix_sp = getattr(kq, "shexp_mix_slot_parallel", None)
        # [T, S - 1] scores with the shared slot at an implicit weight of 1
        # (saves the per-layer ones-column concat on the fold).
        self.mix_implicit = "implicit weight" in mix_doc
        # Same-release proxy for the K % 256 dispatch fallback (kq routes
        # tuned q8_0 with K % 256 != 0 to the generic q8_0_ext kernels);
        # older kq builds need the strict 256 geometry.
        self.has_mix_ns = hasattr(kq, "gather_qmv_mix_ns_kq")
        # Fused residual+rmsnorm glue kernels (gemma-4 decoder-layer seam).
        self.has_norm_fused = (
            hasattr(kq, "add_rmsnorm")
            and hasattr(kq, "rmsnorm_multi3")
            and hasattr(kq, "rmsnorm2_add")
        )
        # Packed-mxfp4 down gather with the routing mix + bias folded in
        # (gpt-oss MLPBlock-level fusion).
        self.has_mix_bias = (
            self.has_base and hasattr(kq, "gather_qmv_mix_bias"))
        # silu_limit (deepseek-v4 LimitedSwiGLU) shipped with a `limit` kwarg
        # on moe_glu_gather_kq; the docstring mention is the same-release
        # sniff the mixed-shexp combos use (older kq builds simply keep V4
        # unfused). swiglu_clamp (gpt-oss clamped SwiGLU) shipped with the
        # biased kernels (gate_bias/up_bias/alpha kwargs); same sniff.
        glu_doc = (getattr(kq.moe_glu_gather_kq, "__doc__", "") or ""
                   if self.has_kq_fused else "")
        self.has_silu_limit = self.has_kq_fused and "silu_limit" in glu_doc
        self.has_swiglu_clamp = (
            self.has_kq_fused and "swiglu_clamp" in glu_doc)
        # the shared-expert fold learned silu_limit later; same sniff
        shexp_doc = (getattr(getattr(kq, "moe_glu_gather_shexp_kq", None),
                             "__doc__", "") or "")
        self.has_shexp_limit = self.has_silu_limit and "silu_limit" in shexp_doc
        # swiglu_oai (minimax-m3 clamped SwiGLU, no biases) on the routed
        # gathers and on the shared-expert fold; same sniff
        self.has_swiglu_oai = self.has_kq_fused and "swiglu_oai" in glu_doc
        self.has_shexp_oai = self.has_swiglu_oai and "swiglu_oai" in shexp_doc
        # situ (Kimi K3, Inkling 2) on the routed gathers only; same sniff
        self.has_situ = self.has_kq_fused and re.search(
            r"\bsitu\b", glu_doc) is not None
        # Expert ids with bit 31 set name no expert (absent=True on the
        # routed GLU and the score-mixed down); same sniff.
        mix_ns_doc = (getattr(getattr(kq, "gather_qmv_mix_ns_kq", None),
                              "__doc__", "") or "")
        self.has_absent = ("absent (bool)" in glu_doc
                           and "absent (bool)" in mix_ns_doc)
        self.router_ok = (
            os.environ.get("GMLX_FUSED_MOE_ROUTER", "1") != "0"
            and hasattr(kq, "moe_router_topk")
        )
        self.router_pes_ok = self.router_ok and "per_expert_scale" in (
            getattr(getattr(kq, "moe_router_topk", None), "__doc__", "") or "")
        self.block_env_on = (
            os.environ.get("GMLX_FUSED_MOE_BLOCK", "1") != "0")
        self.glue_env_on = (
            os.environ.get("GMLX_FUSED_MOE_GLUE", "1") != "0")
        # Glue-kernel bitmask: bit0 = post-attn add_rmsnorm, bit1 =
        # rmsnorm_multi3, bit2 = rmsnorm2_add, bit3 = final
        # add_rmsnorm(+scale). Unset bits use the stock composition of that
        # pattern, or the norm handoff where it applies, inside the
        # otherwise-fused layer body. The mask defaults to 0 because these
        # kernels reduce in f32 with one rounding per tensor, so they can
        # flip token ties against stock. A set bit replaces the handoff at
        # its seam, which is bit0 (or bit1 on MoE layers) after attention
        # and bit3 at the layer's close.
        self.glue_parts = env_int("GMLX_FUSED_MOE_GLUE_PARTS", 0)
        # Bit-identical add + two norms in one dispatch (norm handoff).
        self.has_norm_handoff = hasattr(kq, "add_rmsnorm_norm")
        arnn_doc = (getattr(getattr(kq, "add_rmsnorm_norm", None),
                            "__doc__", "") or "")
        self.has_norm_plain = (
            self.has_norm_handoff and "weight is None" in arnn_doc)
        qknr_doc = (getattr(getattr(kq, "qk_norm_rope", None),
                            "__doc__", "") or "")
        self.has_qknr_neox = (
            hasattr(kq, "qk_norm_rope") and "traditional (bool)" in qknr_doc)
        self.has_qmm_glu = hasattr(kq, "quantized_matmul_glu")
        self.dense_env_on = env_bool("GMLX_FUSED_DENSE", True)

    def glu_pair_ok(self, gate, up, shexp_gate="", shexp_up="",
                    shared_slots=1) -> bool:
        """Whether the kq build fuses a gate stack in ``gate`` with an up
        stack in ``up`` (and the shared expert's codecs, when given)."""
        if self._glu_pair is None:
            return False
        try:
            return bool(self._glu_pair(gate, up, shexp_gate, shexp_up,
                                       shared_slots=shared_slots))
        except (TypeError, ValueError):
            return False

    def qf_codec(self, codec) -> bool:
        """Whether kq runs ``codec``'s fused gathers on its qf kernels;
        False for a projection with no codec (float experts)."""
        return (self._moe_qf is not None and isinstance(codec, str)
                and bool(self._moe_qf(codec)))

    @functools.cached_property
    def shexp_float(self) -> tuple[str, ...]:
        """Half-float shared-expert codecs supported by this kq build
        (``("bf16", "f16")`` or empty on older builds). Probed lazily so
        models with K-quant shared experts never invoke the combo probes."""
        if self._shexp_glu_fn is None or self._shexp_mix_fn is None:
            return ()
        out = []
        for st in ("bf16", "f16"):
            try:
                if (self._shexp_glu_fn("q8_0", st, st)
                        and self._shexp_mix_fn("q8_0", st)):
                    out.append(st)
            except (TypeError, ValueError):
                continue
        return tuple(out)

    def shexp_float_ok(self, ec, dc, sg, sd=None, shared_slots=1,
                       slot_width=0) -> bool:
        """Whether the kq build folds a half-float shared expert (``sg`` for
        gate/up and ``sd`` for down) over routed codecs ``ec`` and ``dc``."""
        sd = sg if sd is None else sd
        if (not self.shexp_float or sg not in self.shexp_float
                or sd not in self.shexp_float):
            return False
        if self._shexp_glu_fn is None or self._shexp_mix_fn is None:
            return False
        try:
            if shared_slots > 1:
                return bool(
                    self._shexp_glu_fn(ec, sg, sg, shared_slots=shared_slots)
                    and self._shexp_mix_fn(
                        dc, sd, shared_slots=shared_slots,
                        slot_width=slot_width))
            return bool(
                self._shexp_glu_fn(ec, sg, sg)
                and self._shexp_mix_fn(dc, sd))
        except (TypeError, ValueError):
            return False


def _swap_class(m, cache, factory, caps) -> None:
    """Swap ``m`` onto the fused subclass of its class, creating it on first
    sight. ``cache`` is per install call: each subclass bakes in that
    install's capability probe, and class identity stays one layer deep
    (``type(m)`` of an already-swapped instance is never a fusable base)."""
    base = type(m)
    sub = cache.get(base)
    if sub is None:
        sub = factory(base, caps)
        cache[base] = sub
    m.__class__ = sub


def _kq_wire_k(w, codec):
    """Logical K of a wire-byte tensor's last dim under `codec`
    (-1 when the byte width is not a whole number of blocks)."""
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    name = codec.upper()
    try:
        wpb, bpb = GGML_QUANT_SIZES[GGMLQuantizationType[name]]
    except KeyError:
        # Codecs newer than the installed gguf-py; headerscan owns the table.
        from .headerscan import FALLBACK_SIZES_BY_NAME as sizes

        if name not in sizes:
            return -1
        wpb, bpb = sizes[name]
    return (w.shape[-1] // bpb) * wpb if w.shape[-1] % bpb == 0 else -1


def _kq_dense(proj, codecs):
    return (isinstance(proj, KQuantLinear)
            and proj.kquant_type in codecs and "bias" not in proj
            and not wrapped_scale(proj))


# Gate/up codecs where the swiglu_oai fused gathers beat or tie the stock
# path at every decode width and at streamed prefill, at the MiniMax-M3 shape
# on an M5 Max. The others fuse where kq runs them on its qf kernels, which
# beat the stock path there too; on older kq they lose (q4_k up to 1.27x).
_SWIGLU_OAI_FAST_CODECS = frozenset((
    "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
    "stq1_0", "q5_k", "q6_k", "q8_0"))


def _kq_act_kind(m, caps):
    """Fused-kernel act string for a SwitchGLU's activation, else None.
    Only plain act(gate) * up semantics map onto the kernel epilogue."""
    _has_silu_limit = caps.has_silu_limit
    _has_swiglu_clamp = caps.has_swiglu_clamp
    act = getattr(m, "activation", None)
    if act is None:
        return None
    name, mod = type(act).__name__, type(act).__module__
    if name == "SwiGLU" and "switch_layers" in mod:
        return "silu"
    if name == "SwiGLU" and "gpt_oss" in mod:
        # clamped SwiGLU: biases fold into the kernel, so it needs the
        # biased fused family (mxfp4/nvfp4 only, checked in _eligible_kq)
        if _has_swiglu_clamp and os.environ.get(
                "GMLX_FUSED_MOE_SWIGLU_CLAMP", "1") != "0":
            return "swiglu_clamp"
        return None
    if name == "GeGLU" and "gemma4" in mod:
        return "gelu"  # nn.gelu_approx == the kernel's tanh-approx gelu
    if name == "SwiGLUOAI" and "minimax_m3" in mod:
        # clamped SwiGLU without biases; the kernel needs limit and alpha
        # both positive. Unset: fused on the fast gate/up codecs and on
        # kq's qf codecs.
        # GMLX_FUSED_MOE_SWIGLU_OAI=0 keeps the stock path, any other value
        # fuses every codec.
        lever = os.environ.get("GMLX_FUSED_MOE_SWIGLU_OAI", "")
        alpha = float(getattr(act, "alpha", 0.0) or 0.0)
        limit = float(getattr(act, "limit", 0.0) or 0.0)
        codec = getattr(getattr(m, "gate_proj", None), "kquant_type", None)
        if (caps.has_swiglu_oai and alpha > 0.0 and limit > 0.0
                and lever != "0"
                and (lever != "" or codec in _SWIGLU_OAI_FAST_CODECS
                     or caps.qf_codec(codec))):
            return "swiglu_oai"
        return None
    if name == "SituActivation" and "kimi_k3" in mod:
        # GMLX_FUSED_MOE_SITU=0 keeps the stock path
        if caps.has_situ and os.environ.get(
                "GMLX_FUSED_MOE_SITU", "1") != "0" and act._beta > 0.0:
            return "situ"
        return None
    if name == "LimitedSwiGLU" and "deepseek_v4" in mod:
        limit = float(getattr(act, "limit", 0.0) or 0.0)
        if limit <= 0.0:
            return "silu"  # limit<=0 degenerates to plain SwiGLU
        if _has_silu_limit and os.environ.get(
                "GMLX_FUSED_MOE_SILU_LIMIT", "1") != "0":
            return "silu_limit"
        return None
    return None


def _build_router_cat(m):
    """One [E + 1, D] float weight = router rows + the shared-gate row,
    so routing is a single matvec + kq.moe_router_topk. Built lazily on
    the block's first fused call (install time still has load_weights
    placeholders) and kept out of the parameter tree (raw attribute) --
    it duplicates two tiny weights. Returns False when ineligible."""
    gw = getattr(getattr(m, "gate", None), "weight", None)
    sgw = getattr(getattr(m, "shared_expert_gate", None), "weight", None)
    if (
        not isinstance(gw, mx.array) or not isinstance(sgw, mx.array)
        or gw.ndim != 2 or sgw.ndim != 2 or sgw.shape[0] != 1
        or gw.shape[1] != sgw.shape[1]
        or not mx.issubdtype(gw.dtype, mx.floating)
        or not mx.issubdtype(sgw.dtype, mx.floating)
        or gw.shape[0] > 1024 or m.top_k > 16
    ):
        return False
    cat = mx.concatenate([gw, sgw.astype(gw.dtype)], axis=0)
    mx.eval(cat)
    return cat


def _kq_cached(owner, slot, srcs, build):
    """``build()``, kept on ``owner`` while ``srcs`` are the same arrays, so
    a load that replaces one of them rebuilds it."""
    hit = owner.__dict__.get(slot)
    if hit is not None and all(a is b for a, b in zip(hit[0], srcs)):
        return hit[1]
    val = build()
    object.__setattr__(owner, slot, (srcs, val))
    return val


def _pair_scales(owner, slot, a, b):
    """The weight scales of ``a`` and ``b`` in one shape, for a kq op that
    takes both or neither: None when neither has one, ones for a missing
    one."""
    sa, sb = getattr(a, "out_scale", None), getattr(b, "out_scale", None)
    if sa is None and sb is None:
        return None
    if sa is not None and sb is not None and sa.shape == sb.shape:
        return sa, sb

    def build():
        shape = max((s.shape for s in (sa, sb) if s is not None), key=len)
        return tuple(mx.ones(shape, dtype=mx.float32) if s is None
                     else mx.contiguous(mx.broadcast_to(s, shape))
                     for s in (sa, sb))
    return _kq_cached(owner, slot, (sa, sb), build)


def _glu_scale_kw(owner, gate, up, shexp=None):
    """The scale kwargs of a fused GLU gather over ``gate`` and ``up`` and,
    with ``shexp`` (its gate and up), a shared expert."""
    kw = {}
    p = _pair_scales(owner, "_kq_os_gu", gate, up)
    if p is not None:
        kw["gate_scale"], kw["up_scale"] = p
    if shexp is not None:
        p = _pair_scales(owner, "_kq_os_sgu", *shexp)
        if p is not None:
            kw["shexp_gate_scale"], kw["shexp_up_scale"] = p
    return kw


def _down_scale_kw(down, shexp_down=None):
    """The scale kwargs of a down gather over ``down`` and, with
    ``shexp_down``, a shared expert."""
    kw = {}
    s = getattr(down, "out_scale", None)
    if s is not None:
        kw["out_scale"] = s
    if shexp_down is not None:
        s = getattr(shexp_down, "out_scale", None)
        if s is not None:
            kw["shexp_scale"] = s
    return kw


def _shexp_float_linear(p, *, off: bool = False) -> bool:
    """Whether ``p`` is a plain bias-free nn.Linear (or _F32RowLinear)
    without an output scale or active LoRA wrapper."""
    return ((type(p) is nn.Linear
             or (isinstance(p, nn.Linear)
                 and type(p).__name__ == "_F32RowLinear"))
            and "bias" not in p
            and not has_out_scale(p)
            and not wrapped_scale(p)
            and (off or getattr(p, "_kq_lora", None) is None))


def _shexp_codec(p, allow_float: bool = False, *, off: bool = False):
    """The kq codec string for a shared-expert projection leaf: its
    ``kquant_type`` for a KQuantLinear, or ``"bf16"`` / ``"f16"`` for a
    plain half-float nn.Linear when ``allow_float`` is True."""
    c = getattr(p, "kquant_type", None)
    if c is not None:
        return c
    if not allow_float or not _shexp_float_linear(p, off=off):
        return None
    w = getattr(p, "weight", None)
    if not isinstance(w, mx.array) or w.ndim != 2:
        return None
    if w.dtype == mx.bfloat16:
        return "bf16"
    if w.dtype == mx.float16:
        return "f16"
    return None


def _kq_shexp_float_projs(sw, se, caps, *, multi: bool = False,
                          off: bool = False):
    """Live half-float shared-expert projections ``(sg, su, sd)`` verified
    against ``sw``'s routed codecs and geometry, or None."""
    projs = []
    for attr in ("gate_proj", "up_proj", "down_proj"):
        p = getattr(se, attr, None)
        if isinstance(p, LoRAKQuantLinear) and off:
            p = p.base
        projs.append(p)
    sg, su, sd = projs
    if not (_shexp_float_linear(sg, off=off)
            and _shexp_float_linear(su, off=off)
            and _shexp_float_linear(sd, off=off)):
        return None
    # Fast path: reuse verified tuple while modules and weights are unchanged.
    hit = sw.__dict__.get("_kq_float_shexp_hit")
    if (hit is not None
            and hit[0] is sg and hit[1] is su and hit[2] is sd
            and hit[3] is sg.weight and hit[4] is su.weight
            and hit[5] is sd.weight
            and hit[6] is sw.gate_proj.weight and hit[7] is sw.up_proj.weight
            and hit[8] is sw.down_proj.weight
            and hit[9] == multi):
        return sg, su, sd
    if not caps.shexp_float:
        return None
    gc = _shexp_codec(sg, True, off=off)
    uc = _shexp_codec(su, True, off=off)
    sdc = _shexp_codec(sd, True, off=off)
    if gc is None or gc != uc or sdc is None:
        return None
    if gc not in caps.shexp_float or sdc not in caps.shexp_float:
        return None
    ec = getattr(sw.gate_proj, "kquant_type", None)
    dc = getattr(sw.down_proj, "kquant_type", None)
    if (ec is None or dc is None
            or ec != getattr(sw.up_proj, "kquant_type", None)
            or sw.up_proj.weight.shape != sw.gate_proj.weight.shape):
        return None
    d_in = _kq_wire_k(sw.gate_proj.weight, ec)
    inter = sw.gate_proj.weight.shape[1]
    d_out = sw.down_proj.weight.shape[1]
    if d_in <= 0 or d_in % 32 or inter % 32 or d_out % 8:
        return None
    k = sg.weight.shape[0] // inter
    if k < 1 or (not multi and k != 1):
        return None
    if (sg.weight.shape != (k * inter, d_in)
            or su.weight.shape != (k * inter, d_in)
            or sd.weight.shape != (d_out, k * inter)):
        return None
    if not caps.shexp_float_ok(ec, dc, gc, sdc, shared_slots=k,
                               slot_width=inter):
        return None
    object.__setattr__(
        sw, "_kq_float_shexp_hit",
        (sg, su, sd, sg.weight, su.weight, sd.weight,
         sw.gate_proj.weight, sw.up_proj.weight, sw.down_proj.weight, multi))
    return sg, su, sd


def _kq_member_projs(*owners, off=False):
    """The gate, up and down projections of ``owners`` that a fused path
    reads in place of calling them, or None when any is not a quantized
    leaf. An adapter wraps a member in a module without ``kquant_type``,
    or stamps an expert leaf with ``_kq_lora``, and that member has to run
    its own forward to apply the adapter. With ``off`` every adapter slot
    is off for this forward: a wrapper hands over its base, and a stamped
    leaf its own bytes."""
    projs = []
    for o in owners:
        for n in ("gate_proj", "up_proj", "down_proj"):
            p = getattr(o, n, None)
            if isinstance(p, LoRAKQuantLinear) and off:
                p = p.base
            elif getattr(p, "_kq_lora", None) is not None and not off:
                return None
            if getattr(p, "kquant_type", None) is None:
                return None
            projs.append(p)
    return tuple(projs)


# Regime 1: gpt-oss packed-mxfp4 SwitchGLU (biased NativeFPSwitchLinear)


def _eligible_nativefp(m, caps):
    _GLU_TYPES = caps.glu_types
    if type(m) not in _GLU_TYPES:  # skip already-wrapped instances
        return False
    act = getattr(m, "activation", None)
    if act is None or type(act).__name__ != "SwiGLU":
        return False
    if "gpt_oss" not in type(act).__module__:
        return False  # only the clamped-SwiGLU semantics are fused
    for proj in (m.gate_proj, m.up_proj, m.down_proj):
        if not isinstance(proj, NativeFPSwitchLinear):
            return False
        if proj.mode != "mxfp4" or "bias" not in proj:
            return False
        if wrapped_scale(proj):
            return False
    return True


def _make_fused_nativefp(base_cls, caps):
    kq = caps.kq

    class _FusedNativeFPSwitchGLU(base_cls):
        def __call__(self, x, indices):
            if (
                _FUSED_MOE_ENABLED
                and indices.size < 64
                and x.dtype in (mx.bfloat16, mx.float16)
                and not self.training
                and _kq_fused_device_ok(self)
            ):
                d_in = x.shape[-1]
                t = x.size // d_in
                k = indices.shape[-1]
                gate, up, down = (
                    self.gate_proj, self.up_proj, self.down_proj)
                idx = indices.reshape(t, k)
                h = kq.moe_glu_gather(
                    x.reshape(t, d_in),
                    gate.weight, gate.scales, gate.bias,
                    up.weight, up.scales, up.bias,
                    idx, self._kq_glu_alpha, self._kq_glu_limit)
                y = kq.gather_qmv_bias(
                    h, down.weight, down.scales, down.bias, idx)
                return y.reshape(*indices.shape, y.shape[-1])
            return _glu_block_call(self, x, indices)

        # Off the GPU this forward is mlx-lm's SwitchGLU body: expert
        # streaming builds that on the CPU stream op by op.
        setattr(__call__, "_kq_glu_body_on_cpu", True)

    _FusedNativeFPSwitchGLU.__name__ = "_FusedNativeFPSwitchGLU"
    return _FusedNativeFPSwitchGLU


def _install_nativefp_fusion(model, caps) -> int:
    classes: dict = {}
    n = 0
    for _, m in model.named_modules():
        if not _eligible_nativefp(m, caps):
            continue
        # gpt-oss clamped-SwiGLU constants (swiglu() defaults in mlx-lm).
        object.__setattr__(m, "_kq_glu_alpha", 1.702)
        object.__setattr__(m, "_kq_glu_limit", 7.0)
        _swap_class(m, classes, _make_fused_nativefp, caps)
        n += 1
    return n


# Regime 1b: gpt-oss MLPBlock (router + packed-mxfp4 SwitchGLU + mix)


def _eligible_gptoss_mlp(m, caps):
    """gpt-oss ``MLPBlock``: router Linear + packed-mxfp4 SwitchGLU +
    softmax-weighted (y * w).sum(-2) mix. The mix and expert bias fold into
    the down gather (kq.gather_qmv_mix_bias) and the top-k/softmax epilogue
    into kq.moe_router_topk; gate/up ride kq.moe_glu_gather as in the plain
    SwitchGLU swap. Already-swapped instances fail the module check (the
    fused subclass lives in gmlx.load.modules)."""
    if not caps.has_mix_bias or not caps.router_ok:
        return False
    if type(m).__name__ != "MLPBlock" or "gpt_oss" not in type(m).__module__:
        return False
    sw = getattr(m, "experts", None)
    if sw is None or not isinstance(sw, caps.glu_types):  # subclasses OK
        return False
    act = getattr(sw, "activation", None)
    if act is None or type(act).__name__ != "SwiGLU":
        return False
    if "gpt_oss" not in type(act).__module__:
        return False
    for proj in (sw.gate_proj, sw.up_proj, sw.down_proj):
        if not isinstance(proj, NativeFPSwitchLinear):
            return False
        if proj.mode != "mxfp4" or "bias" not in proj:
            return False
        if wrapped_scale(proj):
            return False
    if not isinstance(getattr(m, "router", None), nn.Linear):
        return False
    k = getattr(m, "num_experts_per_tok", 0)
    e = getattr(m, "num_local_experts", 0)
    return 0 < k <= 16 and k <= e <= 1024


def _make_fused_gptoss_mlp(base_cls, caps):
    kq = caps.kq

    class _FusedGptOssMLPBlock(base_cls):
        """gpt-oss fused MLPBlock decode: router matvec stays stock; the
        top-k + softmax epilogue collapses into kq.moe_router_topk
        (norm_topk_prob softmax over the selected raw logits == the model's
        softmax(mlx_topk(g))), and the routing mix + expert bias fold into
        the down gather in f32 (kq.gather_qmv_mix_bias). The f32 mix sits
        closer to the f32 reference than stock's bf16 per-slot rounding, so
        token tie-flips are possible."""

        def __call__(self, x):
            sw = self.experts
            d = x.shape[-1]
            t = x.size // d
            k = self.num_experts_per_tok
            from gmlx.stream.moe_experts import expert_controls_active

            if expert_controls_active(self):
                # Every control (mass, probe, route record and replay)
                # lives at the eager forward's selection seam.
                from gmlx.stream.moe_experts import gptoss_moe_forward

                return gptoss_moe_forward(self, x)
            if not (
                _FUSED_MOE_ENABLED
                and _FUSED_MOE_BLOCK_ENABLED
                and _FUSED_MOE_ROUTER_ENABLED
                and t * k < 64
                and x.dtype in (mx.bfloat16, mx.float16)
                and not self.training
                and self.sharding_group is None
                and "_gmlx_site_name" not in sw.down_proj.__dict__
                and _kq_fused_device_ok(self, sw)
            ):
                return super().__call__(x)
            xt = x.reshape(t, d)
            g = self.router(xt)
            idx, scores = kq.moe_router_topk(
                g, k, norm_topk_prob=True, shared_gate=False)
            h = kq.moe_glu_gather(
                xt,
                sw.gate_proj.weight, sw.gate_proj.scales, sw.gate_proj.bias,
                sw.up_proj.weight, sw.up_proj.scales, sw.up_proj.bias,
                idx,
                getattr(sw, "_kq_glu_alpha", 1.702),
                getattr(sw, "_kq_glu_limit", 7.0))
            y = kq.gather_qmv_mix_bias(
                h, sw.down_proj.weight, sw.down_proj.scales,
                sw.down_proj.bias, idx, scores)
            return y.reshape(*x.shape[:-1], y.shape[-1])

    _FusedGptOssMLPBlock.__name__ = "_FusedGptOssMLPBlock"
    return _FusedGptOssMLPBlock


def _install_gptoss_block_fusion(model, caps) -> int:
    if not caps.block_env_on:
        return 0
    classes: dict = {}
    n = 0
    for _, m in model.named_modules():
        if not _eligible_gptoss_mlp(m, caps):
            continue
        _swap_class(m, classes, _make_fused_gptoss_mlp, caps)
        n += 1
    return n


# Regime 2: K-quant SwitchGLU (per-codec fused act(gate) * up)


def _eligible_kquant_glu(m, caps):
    _has_kq_fused = caps.has_kq_fused
    _GLU_TYPES = caps.glu_types
    _KQ_FUSED_CODECS = caps.kq_fused_codecs
    _has_mix_ns = caps.has_mix_ns
    if not _has_kq_fused or type(m) not in _GLU_TYPES:
        return False
    act_kind = _kq_act_kind(m, caps)
    if act_kind is None:
        return False
    # swiglu_clamp folds the expert biases into the kernels (all three
    # projections biased, gpt-oss shape); every other act is bias-free.
    want_bias = act_kind == "swiglu_clamp"
    for proj in (m.gate_proj, m.up_proj, m.down_proj):
        if not isinstance(proj, KQuantSwitchLinear):
            return False
        if proj.kquant_type not in _KQ_FUSED_CODECS:
            return False
        if ("bias" in proj) != want_bias or wrapped_scale(proj):
            return False
        if want_bias and proj.kquant_type not in ("mxfp4", "nvfp4"):
            return False  # biased kernels exist for the fp4 codecs only
        # wire bytes must be whole blocks (any K % block, e.g. gemma's
        # inter=704 down; the q8_0 K % 256 gap dispatches q8_0_ext) and
        # the kernel grid needs N % 8
        k_wire = _kq_wire_k(proj.weight, proj.kquant_type)
        if k_wire <= 0 or (not _has_mix_ns and k_wire % 256):
            return False
        if proj.weight.shape[1] % 8:
            return False
    # one dispatch fuses gate+up: one codec, or a pair the build lists
    # (kq takes biases and output scales in one codec only)
    gate, up = m.gate_proj.kquant_type, m.up_proj.kquant_type
    return gate == up or (not want_bias and caps.glu_pair_ok(gate, up))


def _make_fused_kquant(base_cls, caps):
    kq = caps.kq
    _has_mix_ns = caps.has_mix_ns
    _mix_implicit = caps.mix_implicit

    class _FusedKQuantSwitchGLU(base_cls):
        """K-quant fused decode path: act(gate) * up SwitchGLU whose
        projections are un-biased KQuantSwitchLinear wire-byte stacks
        (silu = qwen-style SwiGLU, gelu = gemma-style GeGLU). The fused
        epilogue runs in f32 (the stock path rounds gate/up to the
        activation dtype first), so outputs sit closer to the f32
        reference than stock; down projection is bit-exact vs the stock
        gather. Geometry (wire-K / N % 8) is validated at install time.

        With `scores`, the routed weighted sum folds into the down gather
        (gather_qmv_mix_ns_kq, f32 accumulate) and the output comes back
        already mixed over the expert axis; the ineligible path applies
        the same sum python-side.

        With `scores` and a `_kq_shexp_mod` stamp (install_hyv3_shexp_fold),
        the shared expert rides the gathers as one extra slot with mix
        weight 1, and the sorted-prefill mix adds it after the sum.
        Contract with the stamping caller: a mixed return consumed the
        shared expert; the stamped fallback returns unmixed (skipping the
        epilogue below) and the caller mixes + adds it.

        ``_kq_arena_rows`` (set by the streaming wrapper on multi-token
        arena calls) selects the per-row kernels at every width, see
        ``_fused_rows``.

        ``_kq_fused_pairs`` (set by a model whose MTP verify reaches 64
        (row, expert) pairs) is the pair count from which a call sorts by
        expert instead."""

        _kq_mix_scores = _has_mix_ns

        def absent_ok(self, x, indices) -> bool:
            """Whether ``__call__(x, indices, scores, absent=True)`` takes
            this call: the fused gate/up and score-mixed down kernels,
            where an id with bit 31 set (ABSENT_ID) reads no expert."""
            return (self.absent_ready(indices.size)
                    and self._fused_ok(x, indices))

        def absent_ready(self, pairs: int) -> bool:
            """``absent_ok`` for a call of ``pairs`` (row, expert) pairs,
            short of the input's dtype. Not for a subclass with its own
            forward (LoRA), a shared-expert fold, streamed or arena
            weights."""
            down = self.down_proj
            return (caps.has_absent and _has_mix_ns
                    and type(self).__call__ is _FusedKQuantSwitchGLU.__call__
                    and _FUSED_MOE_ENABLED
                    and pairs < getattr(self, "_kq_fused_pairs", 64)
                    and not self.training
                    and _kq_fused_device_ok(self)
                    and not getattr(self, "_kq_arena_rows", False)
                    and not getattr(self, "_kq_weights_swapped", False)
                    and getattr(self, "_kq_shexp_mod", None) is None
                    and getattr(self, "_kq_glu_act", "silu") != "swiglu_clamp"
                    and isinstance(down, KQuantSwitchLinear)
                    and "bias" not in down)

        def dedupes_rows(self, rows: int, pairs: int) -> bool:
            """Whether a call of ``rows`` rows and ``pairs`` (row, expert)
            pairs reads an expert named by several rows once: kq's generic
            (non-qf) gate/up kernels dedupe from 2 to 8 rows."""
            return (_has_mix_ns
                    and type(self).__call__ is _FusedKQuantSwitchGLU.__call__
                    and _FUSED_MOE_ENABLED and 2 <= rows <= 8
                    and pairs < getattr(self, "_kq_fused_pairs", 64)
                    and not self.training
                    and _kq_fused_device_ok(self)
                    and isinstance(self.down_proj, KQuantSwitchLinear)
                    and isinstance(self.gate_proj.kquant_type, str)
                    and not caps.qf_codec(self.gate_proj.kquant_type))

        def _fused_ok(self, x, indices) -> bool:
            """The fused-vs-stock gate, one source of truth for this class
            and any subclass that owns its own forward (the LoRA wrap)."""
            return (
                _FUSED_MOE_ENABLED
                and isinstance(self.down_proj, KQuantSwitchLinear)
                and (indices.size < getattr(self, "_kq_fused_pairs", 64)
                     or getattr(self, "_kq_arena_rows", False))
                and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
                and not self.training
                and _kq_fused_device_ok(self)
            )

        def _kq_shexp_projs(self):
            """The stamped shared expert's projections, or None without a
            stamp. A stamp whose shared expert holds an adapted or
            unsupported projection is dropped here, so this call and every
            later one leave the shared expert to the caller, which calls it
            with its adapter."""
            se = getattr(self, "_kq_shexp_mod", None)
            if se is None:
                return None
            projs = _kq_member_projs(se)
            if projs is None:
                projs = _kq_shexp_float_projs(self, se, caps, multi=True)
            if projs is None:
                object.__setattr__(self, "_kq_shexp_mod", None)
            return projs

        def _kq_bias32(self, slot, proj):
            """``proj``'s bias in float32, as the swiglu_clamp kernels take
            it, copied once instead of on every call. The copy is kept
            while the bias is the same array, so a load that replaces the
            bias replaces the copy too. A copy made at install would hold
            the constructor's zeros: the weights load after the install."""
            bias = proj.bias
            hit = self.__dict__.get(slot)
            if hit is not None and hit[0] is bias:
                return hit[1]
            b32 = bias.astype(mx.float32)
            object.__setattr__(self, slot, (bias, b32))
            return b32

        def _fused_h(self, x, idx, scores=None, absent=False):
            """The gate/up gather: ``[t, k, I]`` activated hidden (``k`` plus
            the shared expert's slots when the shexp fold rides along with
            scores).
            ``idx`` is ``(t, k)``."""
            t, k = idx.shape
            d_in = x.shape[-1]
            gate, up = self.gate_proj, self.up_proj
            act = getattr(self, "_kq_glu_act", "silu")
            # extra kwargs only where the act needs them so silu/gelu
            # calls stay byte-identical against older kq builds.
            akw = {"act": act, "absent": True} if absent else {"act": act}
            if act == "silu_limit":
                akw["limit"] = self._kq_glu_limit
            elif act in ("swiglu_oai", "situ"):
                akw["limit"] = self._kq_glu_limit
                akw["alpha"] = self._kq_glu_alpha
            elif act == "swiglu_clamp":
                akw["limit"] = self._kq_glu_limit
                akw["alpha"] = self._kq_glu_alpha
                akw["gate_bias"] = self._kq_bias32("_kq_gb32", gate)
                akw["up_bias"] = self._kq_bias32("_kq_ub32", up)
            ukw = ({"up_kquant_type": up.kquant_type}
                   if up.kquant_type != gate.kquant_type else {})
            se = self._kq_shexp_projs() if scores is not None else None
            if se is not None:
                sg, su, _ = se
                sgc = _shexp_codec(sg, True, off=True)
                skw = ({"shexp_kquant_type": sgc}
                       if sgc != gate.kquant_type else {})
                return kq.moe_glu_gather_shexp_kq(
                    x.reshape(t, d_in), gate.weight, up.weight,
                    sg.weight, su.weight,
                    gate.kquant_type, idx, **akw, **skw, **ukw,
                    **_glu_scale_kw(self, gate, up, (sg, su)))
            return kq.moe_glu_gather_kq(
                x.reshape(t, d_in),
                gate.weight, up.weight,
                gate.kquant_type, idx, **akw, **ukw,
                **_glu_scale_kw(self, gate, up))

        def _fused_down(self, h, idx, scores=None, lora=None, absent=False):
            """The down gather, three exits, all flat: shexp fold (mixed,
            shexp slot weight 1) and score mix in the kernel (mixed) return
            ``(t, N)``; the plain gather returns unmixed ``(t, k, N)``. The
            caller tells them apart by rank and reshapes to the batched
            layout, where the epilogue's ``y.ndim == scores.ndim + 1`` is
            the same unmixed test. ``lora`` (the kq ``lora_*`` kwargs) rides
            the mix and plain exits' in-op epilogue."""
            t, k = idx.shape
            down = self.down_proj
            se = self._kq_shexp_projs() if scores is not None else None
            lkw = lora or {}
            if se is not None:
                if lkw:
                    raise NotImplementedError(
                        "LoRA epilogue on the shared-expert fold exit")
                sc = scores.reshape(t, k)
                if not _mix_implicit:
                    sc = mx.concatenate(
                        [sc, mx.ones((t, h.shape[1] - k), dtype=sc.dtype)],
                        axis=-1)
                sd = se[2]
                sdc = _shexp_codec(sd, True, off=True)
                skw = ({"shexp_kquant_type": sdc}
                       if sdc != down.kquant_type else {})
                y = kq.gather_qmv_mix_kq(
                    h, down.weight, sd.weight,
                    down.kquant_type, idx, sc, **skw,
                    **_down_scale_kw(down, sd))
                return y.reshape(t, y.shape[-1])
            if (scores is not None and _has_mix_ns
                    and "bias" not in down):
                akw = {"absent": True} if absent else {}
                y = kq.gather_qmv_mix_ns_kq(
                    h, down.weight, down.kquant_type, idx,
                    scores.reshape(t, k), **lkw, **akw,
                    **_down_scale_kw(down))
                return y.reshape(t, y.shape[-1])
            dkw = ({"bias": self._kq_bias32("_kq_db32", down)}
                   if "bias" in down else {})
            y = kq.gather_qmv_kq(
                h, down.weight, down.kquant_type, idx, **dkw, **lkw,
                **_down_scale_kw(down))
            return y.reshape(t, k, y.shape[-1])

        def kq_h_down(self, x, indices):
            """``(h, down weight, idx, ydown)`` of a call ``__call__`` runs
            as the GLU gather and the plain q8_0 down gather: the GLU rows
            ``h`` [t, k, I] and their ids ``idx`` [t, k], for a caller that
            runs the down gather in a kernel of its own, and ``ydown()``,
            the call's result. None for any other call."""
            down = self.down_proj
            k = indices.shape[-1]
            if (not self._kq_fused_forward(indices.size // k)
                    or not self._fused_ok(x, indices)
                    or down.kquant_type != "q8_0" or "bias" in down
                    or getattr(down, "out_scale", None) is not None
                    or getattr(down, "_kq_lora", None) is not None
                    or getattr(self, "_kq_arena_rows", False)
                    or getattr(self, "_kq_weights_swapped", False)):
                return None
            if x.dtype == mx.float32:
                x = x.astype(_FUSED_MOE_F32_ACT)
            idx = indices.reshape(indices.size // k, k)
            hx = self._fused_h(x.reshape(idx.shape[0], x.shape[-1]), idx)

            def ydown():
                y = self._fused_down(hx, idx)
                return y.reshape(*indices.shape, y.shape[-1])

            return hx, down.weight, idx, ydown

        def _fused_rows(self, x, idx):
            """Unmixed ``(t, k, N)`` through kernels that give each row
            the same result at every call width. The GLU and down gathers
            change their kernels below a row count (_kq_row_floor), so
            short calls get copies of row 0 up to that count. The
            score-mixed down gather has no such count, so the mix stays
            outside."""
            t, k = idx.shape
            xf = x.reshape(t, x.shape[-1])
            pad = _kq_row_floor(self, k, xf.shape[-1], caps) - t
            if pad > 0:
                xf = mx.concatenate(
                    [xf, mx.broadcast_to(xf[:1], (pad, xf.shape[-1]))])
                idx = mx.concatenate(
                    [idx, mx.broadcast_to(idx[:1], (pad, k))])
            y = self._fused_down(self._fused_h(xf, idx), idx)
            return y[:t] if pad > 0 else y

        def __call__(self, x, indices, scores=None, absent=False):
            """``absent=True`` (where ``absent_ok``) takes ids with bit 31
            set as naming no expert: their pairs add nothing to the mix."""
            if absent:
                if scores is None:
                    raise ValueError("absent=True needs the routing scores")
                k = indices.shape[-1]
                idx = indices.reshape(indices.size // k, k)
                xa = (x.astype(_FUSED_MOE_F32_ACT) if x.dtype == mx.float32
                      else x)
                y = self._fused_down(self._fused_h(xa, idx, absent=True),
                                     idx, scores, absent=True)
                return y.reshape(*indices.shape[:-1], y.shape[-1])
            rows = getattr(self, "_kq_arena_rows", False)
            if self._fused_ok(x, indices):
                if x.dtype == mx.float32:  # the hc models' residual dtype
                    x = x.astype(_FUSED_MOE_F32_ACT)
                k = indices.shape[-1]
                idx = indices.reshape(indices.size // k, k)
                if rows:
                    y = self._fused_rows(x, idx)
                else:
                    # A token-split leaf of a folded stack returns unmixed,
                    # as its stock-path sibling leaves do, so they concatenate.
                    sc = scores
                    if (getattr(self, "_kq_in_split", False)
                            and getattr(self, "_kq_shexp_mod", None) is not None):
                        sc = None
                    y = self._fused_down(self._fused_h(x, idx, sc), idx, sc)
                if y.ndim == 2:      # mixed in the kernel: (t, N)
                    return y.reshape(*indices.shape[:-1], y.shape[-1])
                y = y.reshape(*indices.shape, y.shape[-1])
            elif rows:
                y = glu_unsorted_call(self, x, indices)
            else:
                # A full expert store has no mapped stacks: its wide form
                # reads the planes.
                y = expert_store.wide_glu(self, x, indices)
                if y is None:
                    y = self._kq_prefill_gate_up(x, indices, scores)
                if y is None:
                    y = self._kq_prefill_sorted(x, indices, scores)
                if y is None:
                    y = _glu_block_call(self, x, indices)
            if scores is not None and y.ndim == scores.ndim + 1:
                if getattr(self, "_kq_shexp_mod", None) is not None:
                    return y  # unmixed: caller mixes + adds its shexp
                y = (y * scores[..., None].astype(y.dtype)).sum(-2)
            return y

        # Off the GPU, at widths under the sort and with no absent ids,
        # this forward is mlx-lm's SwitchGLU body and the score mix after
        # it: expert streaming builds that on the CPU stream op by op.
        setattr(__call__, "_kq_stock_on_cpu", True)

        def _kq_prefill_gate_up(self, x, indices, scores=None):
            """Sorted-prefill widths: one gather over the concatenated
            gate+up wire bytes (built here on the first eligible call,
            from the pending stamp _install_gateup_concat left), then the
            stock activation + down gather. Mirrors mlx-lm
            SwitchGLU.__call__ exactly apart from the single fused
            projection; returns None when ineligible so the caller falls
            back to the stock two-gather path. With `scores` and
            GMLX_MOE_MIX_PREFILL the unsort and the score-weighted sum
            run as one dispatch (kq.gather_mix) and the result comes back
            mixed, [..., N]."""
            gu = self._kq_gate_up_concat(indices)
            if gu is None:
                return None
            from gmlx._vendor.mlx_lm.models.switch_layers import (
                _scatter_unsort)
            xs, idx, inv_order, rkw = _sorted_rows(x, indices, (gu,))
            tmaps = {}
            gkw = {**rkw, "tile_maps": tmaps} if getattr(gu, "takes_tile_maps", False) else rkw
            dkw = {"tile_maps": tmaps} if getattr(self.down_proj, "takes_tile_maps", False) else {}
            h = gu(xs, idx, sorted_indices=True, **gkw)
            half = h.shape[-1] // 2
            x_gate, x_up = h[..., :half], h[..., half:]
            y = self.down_proj(
                self.activation(x_up, x_gate), idx, sorted_indices=True, **dkw)
            if self._kq_mix_prefill_ok(indices, scores):
                return self._kq_mix_sorted(x, y, inv_order, indices, scores)
            y = _scatter_unsort(y, inv_order, indices.shape)
            return y.squeeze(-2)

        def _kq_gate_up_concat(self, indices):
            """The concatenated gate+up stack a sorted-prefill call of
            ``indices`` gathers once, built on the first eligible call,
            or None (two gathers)."""
            if (not _GATEUP_CONCAT_ENABLED or indices.size < 64
                    or self.training
                    or getattr(self, "_kq_weights_swapped", False)):
                # A feeder swap binds a staging slot's bytes (ring: expert
                # order, arena: slot order with slot ids): the concat is a
                # copy of the resident bytes and would gather the wrong
                # experts, and one built here would freeze the slot's
                # bytes. The stock two-gather path reads what is bound.
                return None
            gu = getattr(self, "_kq_gate_up", None)
            if gu is None:
                if not getattr(self, "_kq_gate_up_pending", False):
                    return None
                if not _gateup_concat_fits(self):
                    object.__setattr__(self, "_kq_gate_up_pending", False)
                    return None
                gu = _build_gateup_concat(self)
                object.__setattr__(self, "_kq_gate_up", gu)
                object.__setattr__(self, "_kq_gate_up_pending", False)
            return gu

        def _kq_fused_forward(self, n_tokens: int) -> bool:
            """Whether ``__call__`` of ``n_tokens`` runs this class's
            forward and nothing else: its own, or a streaming wrapper's
            that hands such a call on as it is (``_kq_plain_call``: the
            experts in memory, the width on the GPU). Not another
            subclass's forward, and not a wrapper that stages, sheds or
            counts."""
            if ("_gmlx_expert_site_name" in self.__dict__
                    or "_gmlx_site_name" in self.down_proj.__dict__):
                return False
            cls = type(self)
            if cls.__call__ is _FusedKQuantSwitchGLU.__call__:
                return not getattr(self, "_kq_scores_sink", False)
            base = vars(cls).get("_kq_offload_base")
            return (base is not None
                    and base.__call__ is _FusedKQuantSwitchGLU.__call__
                    and self._kq_plain_call(n_tokens))

        def kq_prefill_mixed(self, x, indices, scores):
            """A sorted-prefill forward with the unsort, the score product
            and the sum over the routed slots as one kernel that has the
            op chain's bits (expert_store.wide_combine):
            ``(self(x, indices) * scores[..., None]).sum(-2)``, for a
            block that mixes in the activation dtype. The gathers read
            each token's row through the sort's row map where they take
            one and the map is on for their codec (_ROW_MAP_ENABLED). None
            where ``__call__`` runs another form (a fused
            width, the arena rows, a store, a token split, a stamped
            shared expert, a subclass with its own forward) or the kernel
            does not take the inputs. GMLX_MOE_MIX_BITS=0 turns it off."""
            k = indices.shape[-1]
            if (not _MIX_BITS_ENABLED or indices.size < 64 or self.training
                    or not self._kq_fused_forward(indices.size // k)
                    or self._fused_ok(x, indices)
                    or getattr(self, "_kq_arena_rows", False)
                    or getattr(self, "_kq_in_split", False)
                    or getattr(self, "_kq_shexp_mod", None) is not None
                    or self.__dict__.get("_kq_wide_store") is not None
                    or scores.dtype not in (mx.bfloat16, mx.float16)
                    or x.dtype != scores.dtype
                    or scores.shape != indices.shape
                    or mx.default_device() != mx.gpu):
                return None
            gu = self._kq_gate_up_concat(indices)
            projs = (gu,) if gu is not None else (self.up_proj, self.gate_proj)
            xs, idx, order, rkw = _sorted_rows_order(x, indices, projs)
            tmaps = {}
            if gu is not None:
                gkw = {**rkw, "tile_maps": tmaps} if getattr(gu, "takes_tile_maps", False) else rkw
                h = gu(xs, idx, sorted_indices=True, **gkw)
                half = h.shape[-1] // 2
                x_gate, x_up = h[..., :half], h[..., half:]
            else:
                ukw = {**rkw, "tile_maps": tmaps} if getattr(self.up_proj, "takes_tile_maps", False) else rkw
                gkw = {**rkw, "tile_maps": tmaps} if getattr(self.gate_proj, "takes_tile_maps", False) else rkw
                x_up = self.up_proj(xs, idx, sorted_indices=True, **ukw)
                x_gate = self.gate_proj(xs, idx, sorted_indices=True, **gkw)
            dkw = {"tile_maps": tmaps} if getattr(self.down_proj, "takes_tile_maps", False) else {}
            y = self.down_proj(
                self.activation(x_up, x_gate), idx, sorted_indices=True, **dkw)
            if y.dtype != scores.dtype:
                return None
            t = indices.size // k
            out = expert_store.wide_combine(
                y.reshape(idx.size, y.shape[-1]), order, scores.reshape(t, k))
            return out.reshape(*indices.shape[:-1], y.shape[-1])

        def _kq_mix_prefill_ok(self, indices, scores) -> bool:
            """Whether a sorted-prefill call returns mixed through
            kq.gather_mix: scores given, the route on, the op present,
            sorting widths. A shexp-fold stamp also needs the GPU, where
            its caller runs the shared expert, and no streaming wrapper,
            whose token split joins leaves that must all be unmixed."""
            if (scores is None or not _MIX_PREFILL_ENABLED
                    or not hasattr(kq, "gather_mix") or indices.size < 64
                    or self.training):
                return False
            if getattr(self, "_kq_shexp_mod", None) is None:
                return True
            return (not getattr(self, "_kq_scores_sink", False)
                    and mx.default_device() == mx.gpu)

        def _kq_mix_sorted(self, x, y, inv_order, indices, scores):
            """The unsort and the score-weighted sum over the routed
            slots as one dispatch: y is the sorted down output
            [rows, 1, N], inv_order the sorted row of each (token, slot)
            pair; returns [..., N] in the batched layout, with a stamped
            shared expert of x added."""
            k = indices.shape[-1]
            rows = y.shape[0]
            y = kq.gather_mix(
                y.reshape(rows, -1), inv_order, scores.reshape(rows // k, k))
            y = y.reshape(*indices.shape[:-1], -1)
            se = getattr(self, "_kq_shexp_mod", None)
            return y if se is None else y + se(x)

        def _kq_prefill_sorted(self, x, indices, scores):
            """The stock two-gather sorted prefill (mlx-lm
            SwitchGLU.__call__ at sorting widths) with the unsort and mix
            as one dispatch; the path taken when the gate+up concat is
            off or does not fit. None when ineligible."""
            if not self._kq_mix_prefill_ok(indices, scores):
                return None
            xs, idx, inv_order, rkw = _sorted_rows(
                x, indices, (self.up_proj, self.gate_proj))
            tmaps = {}
            ukw = {**rkw, "tile_maps": tmaps} if getattr(self.up_proj, "takes_tile_maps", False) else rkw
            gkw = {**rkw, "tile_maps": tmaps} if getattr(self.gate_proj, "takes_tile_maps", False) else rkw
            dkw = {"tile_maps": tmaps} if getattr(self.down_proj, "takes_tile_maps", False) else {}
            x_up = self.up_proj(xs, idx, sorted_indices=True, **ukw)
            x_gate = self.gate_proj(xs, idx, sorted_indices=True, **gkw)
            y = self.down_proj(
                self.activation(x_up, x_gate), idx, sorted_indices=True, **dkw)
            return self._kq_mix_sorted(x, y, inv_order, indices, scores)

    _FusedKQuantSwitchGLU.__name__ = "_FusedKQuantSwitchGLU"
    return _FusedKQuantSwitchGLU


def _sorted_rows(x, indices, projs):
    """mlx-lm's _gather_sort for sorted-prefill expert gathers: (input,
    sorted ids, inverse order, call kwargs). Where every one of ``projs``
    takes x_rows and the map is on for their codecs (_ROW_MAP_ENABLED), the
    input is x unsorted and the kwargs carry the row map; else it is the
    sorted copy of x."""
    xs, idx, order, rkw = _sorted_rows_order(x, indices, projs)
    n = int(order.size)
    inv_order = mx.put_along_axis(
        mx.zeros((n,), dtype=mx.uint32),
        order.astype(mx.uint32),
        mx.arange(n, dtype=mx.uint32),
        axis=0,
    )
    return xs, idx, inv_order, rkw


def _sorted_rows_order(x, indices, projs):
    """``_sorted_rows`` with the sort order in place of its inverse."""
    k = indices.shape[-1]
    flat = indices.flatten()
    order = mx.argsort(flat)
    rows = mlx_guards.floor_divide(order, k)
    mapped = (_ROW_MAP_ENABLED if _ROW_MAP_ENABLED is not None
              else not all(getattr(p, "kquant_type", None) in _ROW_COPY_CODECS
                           for p in projs))
    if mapped and all(getattr(p, "takes_x_rows", False) for p in projs):
        return x, flat[order], order, {"x_rows": rows}
    xs = mx.expand_dims(x, (-2, -3)).flatten(0, -3)[rows]
    return xs, flat[order], order, {}


def _install_kquant_glu_fusion(model, caps) -> int:
    classes: dict = {}
    n = 0
    budget = _GATEUP_CONCAT_MAX_MB * (1 << 20)
    for _, m in model.named_modules():
        if not _eligible_kquant_glu(m, caps):
            continue
        act_kind = _kq_act_kind(m, caps)
        object.__setattr__(m, "_kq_glu_act", act_kind)
        if act_kind == "silu_limit":
            object.__setattr__(
                m, "_kq_glu_limit", float(m.activation.limit))
        elif act_kind == "swiglu_oai":
            object.__setattr__(
                m, "_kq_glu_limit", float(m.activation.limit))
            object.__setattr__(
                m, "_kq_glu_alpha", float(m.activation.alpha))
        elif act_kind == "situ":
            # kq reads alpha 0 as an unbounded up branch, as lb <= 0 does
            object.__setattr__(
                m, "_kq_glu_limit", float(m.activation._beta))
            object.__setattr__(
                m, "_kq_glu_alpha", max(float(m.activation._lb), 0.0))
        elif act_kind == "swiglu_clamp":
            # gpt-oss constants (swiglu() defaults in mlx-lm). The float32
            # bias copies are made on the first fused call, after the
            # weights load (_kq_bias32).
            object.__setattr__(m, "_kq_glu_alpha", 1.702)
            object.__setattr__(m, "_kq_glu_limit", 7.0)
        _swap_class(m, classes, _make_fused_kquant, caps)
        if _GATEUP_CONCAT_ENABLED:
            budget = _install_gateup_concat(m, budget)
        n += 1
    return n


def _install_gateup_concat(m, budget_bytes) -> int:
    """Stamp ``_kq_gate_up_pending``: the module builds its concatenated
    gate+up KQuantSwitchLinear on the first sorted-prefill call
    (_kq_prefill_gate_up). Install time only decides eligibility and the
    model-wide byte budget -- the wire-byte SHAPES are final at install,
    but the VALUES are not: module install runs before the load pipeline
    writes the real weights, so an install-time concat freezes the ctor
    placeholders (live bug: the fused path multiplied against zeros).
    Eligibility beyond _eligible_kquant_glu: gate/up must share one
    codec and one shape, and the copy must
    fit the remaining budget (returned decremented) -- expert-heavy
    models would otherwise double most of their resident weight bytes."""
    gate, up = m.gate_proj, m.up_proj
    if (gate.kquant_type != up.kquant_type
            or gate.weight.shape != up.weight.shape):
        return budget_bytes
    cost = gate.weight.nbytes + up.weight.nbytes
    if cost > budget_bytes:
        return budget_bytes
    object.__setattr__(m, "_kq_gate_up_pending", True)
    return budget_bytes - cost


def _memory_ceiling_bytes():
    """The memory ceiling the concat copy is judged against: the serve
    governor's (Metal's recommended working set less the margin, never
    closer to physical RAM than the kernel reserve). None when unreadable."""
    try:
        from gmlx.memory.ceiling import working_budget_bytes
        return working_budget_bytes()
    except Exception:
        return None


def _gateup_concat_fits(m) -> bool:
    """Build-time check for the concat copy: live memory plus the copy must
    leave _GATEUP_CONCAT_HEADROOM_GB under the ceiling. Logged once per
    process when it refuses, with the numbers."""
    global _GATEUP_SKIP_LOGGED
    if _GATEUP_CONCAT_HEADROOM_GB <= 0:
        return True
    ceiling = _memory_ceiling_bytes()
    if ceiling is None:
        return True
    cost = m.gate_proj.weight.nbytes + m.up_proj.weight.nbytes
    active = mx.get_active_memory()
    room = _GATEUP_CONCAT_HEADROOM_GB * 1e9
    if active + cost + room <= ceiling:
        return True
    if not _GATEUP_SKIP_LOGGED:
        _GATEUP_SKIP_LOGGED = True
        import logging
        logging.getLogger(__name__).info(
            "[moe] gate+up concat skipped: %.1f GB live + %.2f GB copy leaves "
            "less than %.1f GB under the %.1f GB ceiling "
            "(GMLX_MOE_GATEUP_CONCAT_HEADROOM_GB)",
            active / 1e9, cost / 1e9, _GATEUP_CONCAT_HEADROOM_GB, ceiling / 1e9)
    return False


def _build_gateup_concat(m):
    """The concatenated [E, 2*inter] gate+up KQuantSwitchLinear ([gate; up]
    row order, matching the ``h[..., :half]`` split in
    _kq_prefill_gate_up), built from the live wire bytes. The originals
    stay live for the fused decode kernels, so this holds a second
    resident copy of those bytes."""
    gate, up = m.gate_proj, m.up_proj
    e, out, _ = gate.weight.shape
    gu = KQuantSwitchLinear(
        e, 2 * out, 256, bias="bias" in gate, codec=gate.kquant_type)
    gu.weight = mx.concatenate([gate.weight, up.weight], axis=1)
    if "bias" in gate:
        gu.bias = mx.concatenate([gate.bias, up.bias], axis=1)
    p = _pair_scales(m, "_kq_os_gu", gate, up)
    if p is not None:
        # Each half's scale over its columns: (E, 2N) when per expert,
        # else (2N,).
        rows = p[0].shape[0] if p[0].ndim == 2 else 1
        gu.out_scale = mx.concatenate(
            [mx.broadcast_to(s.reshape(rows, 1), (rows, out)) for s in p],
            axis=1)
        if rows == 1:
            gu.out_scale = gu.out_scale.reshape(-1)
        gu.freeze(recurse=False, keys=["out_scale"])
    mx.eval(gu.parameters())
    return gu


# Regime 3: qwen3-next-shaped MoE block (router + SwitchGLU + shared expert)


def _kq_block_shape_ok(m, caps):
    """The qwen3-next MoE block shape, not yet swapped: softmax router,
    SwitchGLU with the stock SwiGLU, plain silu(gate) * up shared expert
    behind a sigmoid gate."""
    if type(m).__name__ == "_FusedKQuantMoeBlock":
        return False  # already swapped; keep class identity one layer deep
    if not caps.has_kq_fused:
        return False
    for attr in ("gate", "switch_mlp", "shared_expert",
                 "shared_expert_gate", "top_k", "norm_topk_prob"):
        if not hasattr(m, attr):
            return False
    sw = m.switch_mlp
    if not isinstance(sw, caps.glu_types):  # subclasses (incl. fused) OK
        return False
    act = getattr(sw, "activation", None)
    if act is None or type(act).__name__ != "SwiGLU":
        return False
    if "switch_layers" not in type(act).__module__:
        return False
    se = m.shared_expert
    for attr in ("gate_proj", "up_proj", "down_proj"):
        if not hasattr(se, attr):
            return False
    # plain silu(gate) * up shared expert only (qwen3-next MLP shape)
    return not hasattr(se, "activation")


# Widths at which a split-codec fold loses to the fused router with the
# members' own gathers on a kq build with no slot-parallel folded down
# gather: its GLU gather has no form that shares an expert between two rows
# of a verify block, and the down gather does not win that back.
_KQ_SPLIT_FOLD_SKIP_T = (2, 3)


def _kq_shexp_glu_split(m, caps):
    """Whether a foldable block's shared gate and up tensors need the
    split-codec GLU gather (codecs outside the experts' own and the
    upcast set)."""
    gc = getattr(m.shared_expert.gate_proj, "kquant_type", None)
    uc = getattr(m.shared_expert.up_proj, "kquant_type", None)
    if gc is None or uc is None:
        return False
    return not (gc == uc and gc in (
        m.switch_mlp.gate_proj.kquant_type,) + caps.shexp_upcast)


def _kq_split_fold_skips(m, caps):
    """Whether a foldable block skips the fold at the widths of
    _KQ_SPLIT_FOLD_SKIP_T: a split-codec block, unless kq runs its folded
    down gather slot-parallel."""
    if not _kq_shexp_glu_split(m, caps):
        return False
    sp = caps.shexp_mix_sp
    return sp is None or not sp(
        m.switch_mlp.down_proj.kquant_type,
        m.shared_expert.down_proj.kquant_type)


def _eligible_kq_block(m, caps):
    """qwen3-next-shaped MoE block: router + SwitchGLU + shared expert
    with a sigmoid gate. Fusable when the shared expert's projections are
    K-quant rows shape-matched to the expert stacks, in codecs kq pairs
    with the experts' (the same codec, an upcast, or a gate and up pair
    the build lists), so it rides the gather as one extra slot and the
    routing mix folds into the down projection (kq.moe_glu_gather_shexp_kq
    + kq.gather_qmv_mix_kq)."""
    kq = caps.kq
    _KQ_FUSED_CODECS = caps.kq_fused_codecs
    _KQ_SHEXP_UPCAST = caps.shexp_upcast
    if not _kq_block_shape_ok(m, caps):
        return False
    if not hasattr(kq, "moe_glu_gather_shexp_kq"):
        return False
    sw = m.switch_mlp
    for proj in (sw.gate_proj, sw.up_proj, sw.down_proj):
        if not isinstance(proj, KQuantSwitchLinear):
            return False
        if (proj.kquant_type not in _KQ_FUSED_CODECS or "bias" in proj
                or wrapped_scale(proj)):
            return False
    if sw.gate_proj.kquant_type != sw.up_proj.kquant_type:
        return False
    # kernel geometry: whole codec blocks on both matvec K dims (the kq
    # kernels stride K in block-width chunks; q8_0 off 256 takes the
    # generic q8_0_ext instantiation) and N % 8 for the grid. Inter is
    # the down matvec's K, checked in the down codec's own block width
    # (qwen4exp's 640-wide experts: IQ4_NL blocks of 32).
    d_in = _kq_wire_k(sw.gate_proj.weight, sw.gate_proj.kquant_type)
    inter = sw.gate_proj.weight.shape[1]
    if d_in <= 0 or inter % 8:
        return False
    if _kq_wire_k(sw.down_proj.weight, sw.down_proj.kquant_type) != inter:
        return False
    se = m.shared_expert
    ec, dc = sw.gate_proj.kquant_type, sw.down_proj.kquant_type
    if all(hasattr(getattr(se, a), "kquant_type")
           for a in ("gate_proj", "up_proj", "down_proj")):
        gc, uc = se.gate_proj.kquant_type, se.up_proj.kquant_type
        sdc = se.down_proj.kquant_type
        if not (gc == uc and gc in (ec,) + _KQ_SHEXP_UPCAST):
            if caps.shexp_glu_combo is None or not caps.shexp_glu_combo(ec, gc, uc):
                return False
        if sdc not in (dc,) + _KQ_SHEXP_UPCAST:
            if caps.shexp_mix_combo is None or not caps.shexp_mix_combo(dc, sdc):
                return False
        for proj, stack in ((se.gate_proj, sw.gate_proj),
                            (se.up_proj, sw.up_proj),
                            (se.down_proj, sw.down_proj)):
            if not _kq_dense(proj, (proj.kquant_type,)):
                return False
            # shape-matched in each side's own codec wire bytes
            if proj.weight.shape[0] != stack.weight.shape[1]:
                return False
            if (_kq_wire_k(proj.weight, proj.kquant_type)
                    != _kq_wire_k(stack.weight, stack.kquant_type)):
                return False
        return True
    # Half-float shared expert (bf16 / f16): install runs before load_weights
    # when the projections hold float32 placeholders, so geometry and kernel
    # availability are checked here and live dtypes are checked at forward.
    if not caps.shexp_float or d_in % 32 or inter % 32:
        return False
    if sw.up_proj.weight.shape != sw.gate_proj.weight.shape:
        return False
    if not any(caps.shexp_float_ok(ec, dc, st) for st in caps.shexp_float):
        return False
    if not all(_shexp_float_linear(getattr(se, a))
               for a in ("gate_proj", "up_proj", "down_proj")):
        return False
    d_out = sw.down_proj.weight.shape[1]
    return (se.gate_proj.weight.shape == (inter, d_in)
            and se.up_proj.weight.shape == (inter, d_in)
            and se.down_proj.weight.shape == (d_out, inter))


def _eligible_kq_router_block(m, caps):
    """A qwen3-next-shaped block on K-quant expert stacks whose shared
    expert cannot ride the gathers (unquantized, gate and up in two codecs,
    or a codec with no kernel pairing). It fuses the router alone: one
    matvec on the router + shared-gate weight, then kq.moe_router_topk."""
    if not caps.router_ok or not _kq_block_shape_ok(m, caps):
        return False
    sw = m.switch_mlp
    return all(isinstance(p, KQuantSwitchLinear)
               for p in (sw.gate_proj, sw.up_proj, sw.down_proj))


def _make_fused_block(base_cls, caps):
    kq = caps.kq

    class _FusedKQuantMoeBlock(base_cls):
        """Whole-MoE-block fused decode: router glue stays stock; the
        shared expert rides the GLU gather as slot R and the routing mix
        (scores-weighted sum + sigmoid-gated shared add) runs inside the
        down gather in f32 -- closer to the f32 reference than stock's
        bf16 per-slot rounding, so token tie-flips are possible.

        With ``_kq_shexp_fold`` False, or at a width in
        ``_kq_fold_skip_t``, the block fuses the router only: the expert
        gathers and the shared expert run as the members' own forwards and
        the mix stays in the activation dtype."""

        # The children whose projections the fold reads in place of
        # calling them. An adapter install records its slots on the block.
        _kq_lora_gate = ("switch_mlp", "shared_expert")
        # The dtype the block computes a float32 input in: a mixer may
        # hand it that row (qwen4_exp _mixed_row_readers_cast).
        kq_f32_act = _FUSED_MOE_F32_ACT

        def _kq_fold_projs(self):
            """The six projections the fold reads, or None when an adapted
            member has a slot on in this forward or a float shared expert's
            live weight dtype is not half-float."""
            slots = self.__dict__.get("_kq_lora_slots")
            off = False
            if slots is not None:
                if not lora_rows.all_off(slots):
                    return None
                off = True
            sw_projs = _kq_member_projs(self.switch_mlp, off=off)
            if sw_projs is None:
                return None
            se_projs = _kq_member_projs(self.shared_expert, off=off)
            if se_projs is not None:
                return sw_projs + se_projs
            se_projs = _kq_shexp_float_projs(
                self.switch_mlp, self.shared_expert, caps, off=off)
            return None if se_projs is None else sw_projs + se_projs

        def _kq_router(self):
            """The router + shared-gate weight for the one-dispatch router,
            or None when it is off or the block's router does not qualify.
            Built on first use: at install time the router weights are
            still load_weights placeholders."""
            if not _FUSED_MOE_ROUTER_ENABLED:
                return None
            rc = getattr(self, "_kq_router_cat", None)
            if rc is None and getattr(self, "_kq_router_want", False):
                rc = _build_router_cat(self)
                object.__setattr__(self, "_kq_router_cat", rc)
            return None if rc is None or rc is False else rc

        def _kq_router_lane(self, rc):
            """The lane rows of ``rc`` (router_one.lane_rows) for a block
            that opts in (kq_router_lane), or None."""
            if not getattr(self, "kq_router_lane", False):
                return None
            got = getattr(self, "_kq_router_cat16", None)
            if got is None or got[0] is not rc:
                got = (rc, _router_one.lane_rows(rc))
                object.__setattr__(self, "_kq_router_cat16", got)
            return got[1]

        def __call__(self, x):
            return self._kq_forward(x)

        def kq_tail_parts(self, x):
            """The forward with the router-only tail left to the caller:
            ``(y, sc, sh)``, the routed outputs ``[*rows, k, d]``, the mix
            weights with the shared gate last, and the shared expert's
            output, for a caller that folds the mix into its epilogue.
            Any other path gives the block's output."""
            return self._kq_forward(x, parts=True)

        def kq_down_tail_parts(self, x):
            """``kq_tail_parts`` with the down gather left to the caller
            too where the member can hand it over (kq_h_down): ``(h, down
            weight, idx, ydown, sc, sh)``. ``ydown()`` gives the routed
            outputs for a caller that turns the gather down."""
            return self._kq_forward(x, parts="down")

        def _kq_forward(self, x, parts: bool | str = False):
            d = x.shape[-1]
            t = x.size // d
            from gmlx.stream.moe_experts import expert_controls_active

            expert_ctl = expert_controls_active(self)
            store_only = self.__dict__.get("_kq_store_only")
            # A down store: gate and up are the mapped stacks, the down
            # stack is in the store.
            down_only = store_only and self.__dict__.get("_kq_store_down")
            if expert_ctl and store_only:
                raise RuntimeError(
                    "GMLX_MOE_EXPERT_STORE=full dropped this block's mapped "
                    "experts; expert controls need a bounded store or none")
            if getattr(self, "_kq_route_replay", None) is not None:
                # Replay recomputes the mixing weights at the replayed ids
                # on the eager path; the fused router epilogue has no seam
                # for that.
                from gmlx.stream.moe_experts import qwen3_next_moe_forward

                return qwen3_next_moe_forward(self, x)
            # False: the shared expert cannot ride the gathers (its codec
            # has no kernel pairing with the experts'). The block then
            # fuses the router only and calls its members.
            fold = getattr(self, "_kq_shexp_fold", True)
            if t in getattr(self, "_kq_fold_skip_t", ()):
                fold = False
            projs = None
            router_only = False
            fused_ok = (
                _FUSED_MOE_ENABLED
                and _FUSED_MOE_BLOCK_ENABLED
                and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
                and not self.training
                and getattr(self, "sharding_group", None) is None
                and _kq_fused_device_ok(self, self.switch_mlp)
            )
            # A full store's wide forward (prefill) is the stock block with
            # the members' sorted path reading the planes.
            wide = (store_only and fused_ok and expert_store.wide(self, t)
                    and self.switch_mlp.__dict__.get("_kq_wide_store")
                    is not None)
            if wide:
                return super().__call__(x)
            narrow = fused_ok and (
                t * self.top_k < 64
                or t <= getattr(self, "kq_block_rows", 0)
                or (store_only and not down_only))
            if narrow:
                if fold:
                    projs = self._kq_fold_projs()
                if projs is None:
                    # An adapted member with a slot on runs its own
                    # forward behind the fused router.
                    router_only = self._kq_router() is not None
            # A down store's wider forward is the stock block: the members'
            # sorted path in place for gate and up, and the down leaf
            # reading the store planes.
            if projs is None and store_only and not (
                    down_only and fused_ok and not narrow):
                # Every in-place form below reads the mapped stacks, which
                # a full store let go.
                raise RuntimeError(
                    "GMLX_MOE_EXPERT_STORE=full holds this block's experts "
                    "in the store only; this forward (an adapter slot on, "
                    "training, a sharded or CPU run) needs the mapped "
                    "stacks: load without the store")
            if projs is None and not router_only:
                if expert_ctl:
                    # Stock forward with the fan-out hook at the selection
                    # seam (the eligibility check asserted this shape).
                    from gmlx.stream.moe_experts import qwen3_next_moe_forward

                    return qwen3_next_moe_forward(self, x)
                return super().__call__(x)
            if x.dtype == mx.float32:
                # A float32 residual stream (the hyper-connection models)
                # hands the block float32; the kernels take the model's
                # half activations and give back half, which the combine
                # after the block promotes exactly. The stock path ran
                # these decode widths as prefill gathers, at about twice
                # the time.
                x = x.astype(_FUSED_MOE_F32_ACT)
            xf = x.reshape(t, d)
            rc = self._kq_router()
            if rc is not None:
                inds, sc = _router_topk(
                    kq, xf, rc, self.top_k, bool(self.norm_topk_prob),
                    getattr(self, "kq_router_mm", False),
                    rc16=self._kq_router_lane(rc)
                    if t <= _router_one.LANE_ROWS else None)
            else:
                gates = mx.softmax(
                    self.gate(xf), axis=-1, precise=True)
                k = self.top_k
                inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
                scores = mx.take_along_axis(gates, inds, axis=-1)
                if self.norm_topk_prob:
                    scores = scores / scores.sum(axis=-1, keepdims=True)
                shared_g = mx.sigmoid(self.shared_expert_gate(xf))
                sc = mx.concatenate(
                    [scores, shared_g.astype(scores.dtype)], axis=-1)
            if expert_ctl:
                # Adaptive fan-out on the routed slots only; the trailing
                # shared-gate mix weight rides along untouched. Replay
                # returned above, so no reweight callable is needed here.
                # The seam sees the batch shape, so a recorder keeps the
                # rows apart instead of reading the flat ids as one row.
                from gmlx.stream.moe_experts import _apply_expert_controls

                k = self.top_k
                rows = x.shape[:-1]
                inds3, routed = _apply_expert_controls(
                    self, inds.reshape(*rows, k), sc[..., :k].reshape(*rows, k))
                inds = inds3.reshape(t, k)
                sc = mx.concatenate([routed.reshape(t, k), sc[..., k:]], axis=-1)
            if projs is None:
                k = self.top_k
                rows = x.shape[:-1]
                if parts == "down":
                    hd = getattr(self.switch_mlp, "kq_h_down", None)
                    hd = hd(x, inds.reshape(*rows, k)) if hd else None
                    if hd is not None:
                        return (*hd, sc, self.shared_expert(x))
                y = self.switch_mlp(x, inds.reshape(*rows, k))
                if parts:
                    return y, sc, self.shared_expert(x)
                w = sc.astype(x.dtype)
                y = (y * w[..., :k].reshape(*rows, k, 1)).sum(axis=-2)
                return y + w[..., k:].reshape(*rows, 1) * self.shared_expert(x)
            wg, wu, wd, sg, su, sd = projs
            store = None if expert_ctl else expert_store.lookup(self, t)
            if store is None and store_only:
                raise RuntimeError(
                    "GMLX_MOE_EXPERT_STORE=full: the block's store does not "
                    "serve this forward")
            if store is not None:
                # GMLX_MOE_EXPERT_STORE: routed experts from the store's
                # planes; an expert with no slot and the shared expert from
                # their GGUF blocks. Below the store GLU's width the
                # in-place GLU feeds the store down.
                if store.serves_glu(t):
                    h = kq.moe_store_glu(
                        xf, store.gw, store.uw, sg.weight, su.weight,
                        wg.kquant_type, inds, store.slots, store.g, store.u,
                        shexp_kquant_type=sg.kquant_type)
                else:
                    h = kq.moe_glu_gather_shexp_kq(
                        xf, wg.weight, wu.weight, sg.weight, su.weight,
                        wg.kquant_type, inds, act="silu",
                        **({} if sg.kquant_type == wg.kquant_type
                           else {"shexp_kquant_type": sg.kquant_type}))
                y = kq.moe_store_down(
                    h, store.dw, sd.weight, wd.kquant_type, inds, sc,
                    store.slots, store.d, shexp_kquant_type=sd.kquant_type)
                return y.reshape(x.shape)
            sgc = _shexp_codec(sg, True, off=True)
            suc = _shexp_codec(su, True, off=True)
            sdc = _shexp_codec(sd, True, off=True)
            skw = {}
            if sgc != wg.kquant_type:
                skw = {"shexp_kquant_type": sgc}
            if suc != sgc:
                skw = {"shexp_kquant_type": sgc,
                       "shexp_up_kquant_type": suc}
            h = kq.moe_glu_gather_shexp_kq(
                xf, wg.weight, wu.weight, sg.weight, su.weight,
                wg.kquant_type, inds, act="silu", **skw,
                **_glu_scale_kw(self, wg, wu, (sg, su)))
            skw = {}
            if sdc != wd.kquant_type:
                skw = {"shexp_kquant_type": sdc}
            y = kq.gather_qmv_mix_kq(
                h, wd.weight, sd.weight, wd.kquant_type, inds, sc, **skw,
                **_down_scale_kw(wd, sd))
            return y.reshape(x.shape)

    _FusedKQuantMoeBlock.__name__ = "_FusedKQuantMoeBlock"
    return _FusedKQuantMoeBlock


def _make_f32_router_gate(base_cls, caps):
    kq = caps.kq

    class _F32RouterGate(base_cls):
        """A fused block's softmax router, a bias-free nn.Linear on a
        float32 weight, through _router_logits at 2 to
        _ROUTER_F32_MAX_ROWS rows, on the input the fused route gives its
        router: a float32 input rounded to _FUSED_MOE_F32_ACT. The
        block's stock forward, at the widths the fused route leaves to
        it, ran the router as one GEMM, TF32 on an M5, on the float32
        input, where a row alone runs a float32 GEMV on the rounded one,
        so a row in a decode batch picked other experts than it does
        alone."""

        def __call__(self, x):
            w = self["weight"]
            d = x.shape[-1]
            t = x.size // d
            if (2 <= t <= _ROUTER_F32_MAX_ROWS and w.dtype == mx.float32
                    and "bias" not in self and not self.training
                    and _kq_fused_device_ok(self)):
                xf = x.reshape(t, d)
                if xf.dtype == mx.float32:
                    xf = xf.astype(_FUSED_MOE_F32_ACT)
                y = _router_logits(kq, xf, w)
                return y.reshape(*x.shape[:-1], w.shape[0])
            return super().__call__(x)

    _F32RouterGate.__name__ = "_F32RouterGate"
    return _F32RouterGate


def _install_kq_block_fusion(model, caps) -> int:
    if not caps.block_env_on:
        return 0
    classes: dict = {}
    gates: dict = {}
    n = 0
    for _, m in model.named_modules():
        fold = _eligible_kq_block(m, caps)
        if not fold and not _eligible_kq_router_block(m, caps):
            continue
        _swap_class(m, classes, _make_fused_block, caps)
        if type(m.gate) is nn.Linear and hasattr(caps.kq, "skinny_matmul"):
            _swap_class(m.gate, gates, _make_f32_router_gate, caps)
        object.__setattr__(m, "_kq_router_want", caps.router_ok)
        if fold and hasattr(m.shared_expert.gate_proj, "kquant_type"):
            expert_store.register(m, expert_store.default_type_of(model))
        if not fold:
            object.__setattr__(m, "_kq_shexp_fold", False)
        elif _kq_split_fold_skips(m, caps):
            object.__setattr__(m, "_kq_fold_skip_t", _KQ_SPLIT_FOLD_SKIP_T)
        n += 1
    return n


# Regime 3b: hy_v3 MoE (sigmoid+bias router, ungated shared expert).
# Stamps the fused SwitchGLU instead of swapping the block class, so the
# expert-streaming offload wrapper stays in the call path.


def _shexp_fold_ok(sw, se, caps):
    """Whether ``se`` (an ungated gate/up/down shared expert) can ride
    ``sw``'s fused SwitchGLU gathers as extra slots with mix weight 1
    (moe_glu_gather_shexp_kq + gather_qmv_mix_kq): K-quant projections
    shape-matched to the expert stacks (same codec, or a q5_k/q6_k/q8_0
    upcast), SwitchGLU already swapped to the scores-taking fused class."""
    kq = caps.kq
    _KQ_SHEXP_UPCAST = caps.shexp_upcast
    if not hasattr(kq, "moe_glu_gather_shexp_kq"):
        return False
    if not hasattr(kq, "gather_qmv_mix_kq"):
        return False
    if not getattr(sw, "_kq_mix_scores", False):
        return False
    # kernel geometry: whole codec blocks on both matvec K dims (the kq
    # kernels stride K in block-width chunks; q8_0 off 256 takes the
    # generic q8_0_ext instantiation) and N % 8 for the grid. Inter is
    # the down matvec's K, checked in the down codec's own block width
    # (qwen4exp's 640-wide experts: IQ4_NL blocks of 32).
    d_in = _kq_wire_k(sw.gate_proj.weight, sw.gate_proj.kquant_type)
    inter = sw.gate_proj.weight.shape[1]
    if d_in <= 0 or inter % 8:
        return False
    if _kq_wire_k(sw.down_proj.weight, sw.down_proj.kquant_type) != inter:
        return False
    for attr in ("gate_proj", "up_proj", "down_proj"):
        if not hasattr(se, attr):
            return False
    # act(gate) * up with the kernel epilogue's own activation only
    if hasattr(se, "activation"):
        return False
    # A shared expert k routed experts wide (Flint: 1024 next to 512) rides
    # the gathers as k slots, where the kq build has those kernels.
    k = se.gate_proj.weight.shape[0] // inter
    if k < 1 or se.gate_proj.weight.shape[0] != k * inter:
        return False
    if not all(hasattr(getattr(se, a), "kquant_type")
               for a in ("gate_proj", "up_proj", "down_proj")):
        ec, dc = sw.gate_proj.kquant_type, sw.down_proj.kquant_type
        if (not caps.shexp_float or ec != sw.up_proj.kquant_type
                or sw.up_proj.weight.shape != sw.gate_proj.weight.shape
                or d_in % 32 or inter % 32):
            return False
        if not all(_shexp_float_linear(getattr(se, a))
                   for a in ("gate_proj", "up_proj", "down_proj")):
            return False
        d_out = sw.down_proj.weight.shape[1]
        if (se.gate_proj.weight.shape != (k * inter, d_in)
                or se.up_proj.weight.shape != (k * inter, d_in)
                or se.down_proj.weight.shape != (d_out, k * inter)):
            return False
        return any(caps.shexp_float_ok(ec, dc, st, shared_slots=k,
                                       slot_width=inter)
                   for st in caps.shexp_float)
    # the GLU gather runs both shexp slots with one codec
    if se.gate_proj.kquant_type != se.up_proj.kquant_type:
        return False
    # Routed gate and up in different codecs: the build lists the pair
    # with this shared expert.
    if (sw.gate_proj.kquant_type != sw.up_proj.kquant_type
            and not caps.glu_pair_ok(
                sw.gate_proj.kquant_type, sw.up_proj.kquant_type,
                se.gate_proj.kquant_type, se.up_proj.kquant_type, k)):
        return False
    for proj, stack in ((se.gate_proj, sw.gate_proj),
                        (se.up_proj, sw.up_proj),
                        (se.down_proj, sw.down_proj)):
        if not _kq_dense(proj, (stack.kquant_type,) + _KQ_SHEXP_UPCAST):
            return False
    # shape-matched in each side's own codec wire bytes
    for proj, stack in ((se.gate_proj, sw.gate_proj),
                        (se.up_proj, sw.up_proj)):
        if proj.weight.shape[0] != k * stack.weight.shape[1]:
            return False
        if (_kq_wire_k(proj.weight, proj.kquant_type)
                != _kq_wire_k(stack.weight, stack.kquant_type)):
            return False
    if se.down_proj.weight.shape[0] != sw.down_proj.weight.shape[1]:
        return False
    if _kq_wire_k(se.down_proj.weight, se.down_proj.kquant_type) != k * inter:
        return False
    return k == 1 or _shexp_multi_ok(caps, sw, se, k, inter)


def _shexp_multi_ok(caps, sw, se, k, inter):
    """Whether the kq build folds a shared expert ``k`` routed experts
    wide: kernels for the codecs, and each slot on whole blocks of the
    shared down codec. Builds whose probes take no slot count say no."""
    kq = caps.kq
    try:
        return bool(
            kq.shexp_glu_combo_has_kernel(
                sw.gate_proj.kquant_type, se.gate_proj.kquant_type,
                se.up_proj.kquant_type, shared_slots=k)
            and kq.shexp_mix_combo_has_kernel(
                sw.down_proj.kquant_type, se.down_proj.kquant_type,
                shared_slots=k, slot_width=inter))
    except (AttributeError, TypeError):
        return False


def _eligible_hyv3_shexp(m, caps):
    """hy_v3 MoE: plain SwiGLU shared expert next to a plain-silu stack."""
    for attr in ("router", "switch_mlp", "shared_mlp", "fp32_combine"):
        if not hasattr(m, attr):
            return False
    if hasattr(m, "shared_expert_gate"):  # qwen3-next shape: regime 3
        return False
    se = m.shared_mlp
    if se is None:
        return False
    if getattr(m.switch_mlp, "_kq_glu_act", None) != "silu":
        return False
    return _shexp_fold_ok(m.switch_mlp, se, caps)


def _eligible_dsv4_shexp(m, caps):
    """deepseek-v4 MoE: the LimitedSwiGLU shared expert rides the stack's
    ``silu_limit`` gathers (the kernel clamps every slot with one limit),
    so its limit must equal the stack's; a zero limit is plain silu."""
    for attr in ("gate", "switch_mlp", "shared_experts"):
        if not hasattr(m, attr):
            return False
    se = m.shared_experts
    sw = m.switch_mlp
    if se is None or not hasattr(se, "swiglu_limit"):
        return False
    limit = float(se.swiglu_limit or 0.0)
    act = getattr(sw, "_kq_glu_act", None)
    if act == "silu":
        if limit > 0.0:
            return False
    elif act == "silu_limit":
        if not caps.has_shexp_limit:
            return False
        if limit != float(getattr(sw, "_kq_glu_limit", 0.0)):
            return False
    else:
        return False
    return _shexp_fold_ok(sw, se, caps)


def _eligible_m3_shexp(m, caps):
    """minimax-m3 MoE: the ungated SwiGLU-OAI shared expert rides the
    stack's ``swiglu_oai`` gathers (one limit and alpha for every slot), so
    its constants must equal the stack's. GMLX_FUSED_MOE_SHEXP_OAI=0 turns
    it off."""
    if os.environ.get("GMLX_FUSED_MOE_SHEXP_OAI", "1") == "0":
        return False
    if "minimax_m3" not in type(m).__module__:
        return False
    for attr in ("gate", "switch_mlp", "shared_experts"):
        if not hasattr(m, attr):
            return False
    se, sw = m.shared_experts, m.switch_mlp
    if se is None or not caps.has_shexp_oai:
        return False
    if getattr(sw, "_kq_glu_act", None) != "swiglu_oai":
        return False
    if (float(getattr(se, "alpha", 0.0)) != getattr(sw, "_kq_glu_alpha", None)
            or float(getattr(se, "limit", 0.0))
            != getattr(sw, "_kq_glu_limit", None)):
        return False
    return _shexp_fold_ok(sw, se, caps)


def _shexp_fold_target(m, caps):
    """The shared-expert module an eligible MoE block folds, else None."""
    if _eligible_hyv3_shexp(m, caps):
        return m.shared_mlp
    if _eligible_dsv4_shexp(m, caps):
        return m.shared_experts
    if _eligible_m3_shexp(m, caps):
        return m.shared_experts
    return None


def install_hyv3_shexp_fold(model) -> int:
    """Stamp eligible MoE blocks' fused SwitchGLUs with their shared
    expert (``_kq_shexp_mod``, a module ref: install runs before
    load_weights): hy_v3's plain SwiGLU one, deepseek-v4's LimitedSwiGLU
    one and minimax-m3's SwiGLU-OAI one. Call after install_fused_moe_glu. Disable with
    GMLX_FUSED_MOE_BLOCK=0. Returns the number of blocks stamped."""
    caps = _FusedMoeCaps()
    if not caps.enabled or not caps.has_base or not caps.block_env_on:
        return 0
    n = 0
    for _, m in model.named_modules():
        se = _shexp_fold_target(m, caps)
        if se is None:
            continue
        object.__setattr__(m.switch_mlp, "_kq_shexp_mod", se)
        n += 1
    return n


# Regime 4: gemma-4 MoE (Router + Experts modules, GeGLU, no shared expert)


def _eligible_gemma_experts(m, caps):
    """gemma4 ``Experts``: a GeGLU SwitchGLU plus a score-weighted sum,
    no shared expert. The routing mix folds into the down gather
    (kq.gather_qmv_mix_ns_kq); gate/up stay stock, so only the down
    projection needs a fused-codec stack."""
    _has_kq_fused = caps.has_kq_fused
    _GLU_TYPES = caps.glu_types
    _KQ_FUSED_CODECS = caps.kq_fused_codecs
    _has_mix_ns = caps.has_mix_ns
    if not _has_kq_fused or not _has_mix_ns:
        return False
    if type(m).__name__ != "Experts" or "gemma4" not in type(m).__module__:
        return False
    sw = getattr(m, "switch_glu", None)
    if not isinstance(sw, _GLU_TYPES):  # subclasses (incl. fused) OK
        return False
    if _kq_act_kind(sw, caps) != "gelu":
        return False
    down = sw.down_proj
    if not isinstance(down, KQuantSwitchLinear):
        return False
    if (down.kquant_type not in _KQ_FUSED_CODECS or "bias" in down
            or wrapped_scale(down)):
        return False
    if _kq_wire_k(down.weight, down.kquant_type) <= 0:
        return False
    return down.weight.shape[1] % 8 == 0


def _make_fused_gemma_experts(base_cls, caps):
    kq = caps.kq
    _KQ_FUSED_CODECS = caps.kq_fused_codecs

    class _FusedKQuantGemmaExperts(base_cls):
        """gemma4 fused Experts decode: the score-weighted (w * y).sum(-2) mix
        folds into the down gather in f32 (kq.gather_qmv_mix_ns_kq). The f32
        mix sits closer to the f32 reference than stock's bf16 per-slot
        rounding, so token tie-flips are possible.

        Inside the wide-NX window (t * k * N / 8 < 2048 threadgroups),
        gate/up/geglu route through kq.moe_glu_gather_kq for every eligible
        codec (with qf and tuned kernels eliminating 6 dispatches per layer).
        GMLX_GEMMA_FUSED_GLU=0 keeps stock gate/up gathers; unset or =1
        enables them inside the window. Outside the window (MTP verify t >= 3)
        gate/up stay stock. The variable is read per call so A/B harnesses
        can flip arms in-process."""

        def _kq_glu_ok(self, d):
            ok = getattr(self, "_kq_glu_ok_cached", None)
            if ok is None:
                sw = self.switch_glu
                g, u = sw.gate_proj, sw.up_proj
                ok = (
                    isinstance(g, KQuantSwitchLinear)
                    and isinstance(u, KQuantSwitchLinear)
                    and g.kquant_type == u.kquant_type
                    and g.kquant_type in _KQ_FUSED_CODECS
                    and "bias" not in g and "bias" not in u
                    and not wrapped_scale(g) and not wrapped_scale(u)
                    and g.weight.shape == u.weight.shape
                    and g.weight.shape[1] % 8 == 0
                    and d >= 512  # wide kernels want K/16 >= 32 chunks
                    and _kq_wire_k(g.weight, g.kquant_type) == d
                )
                object.__setattr__(self, "_kq_glu_ok_cached", ok)
            return ok

        _kq_lora_gate = ("switch_glu",)

        def _kq_lora_on(self):
            """Whether an adapted ``switch_glu`` has a slot on in this
            forward. A training LoRA wrapper or stamped down leaf with no
            slots on record counts as on."""
            if not isinstance(self.switch_glu.down_proj, KQuantSwitchLinear):
                return True
            slots = self.__dict__.get("_kq_lora_slots")
            if slots is None:
                return getattr(self.switch_glu.down_proj, "_kq_lora",
                               None) is not None
            return not lora_rows.all_off(slots)

        def __call__(self, x, top_k_indices, top_k_weights):
            d = x.shape[-1]
            t = x.size // d
            k = top_k_indices.shape[-1]
            if (self._kq_lora_on()
                    or "_gmlx_site_name" in self.switch_glu.down_proj.__dict__
                    or "_gmlx_site_name" in self.switch_glu.gate_proj.__dict__
                    or "_gmlx_site_name" in self.switch_glu.up_proj.__dict__):
                return super().__call__(x, top_k_indices, top_k_weights)
            if not (
                _FUSED_MOE_ENABLED
                and _FUSED_MOE_BLOCK_ENABLED
                and t * k < 64
                and x.dtype in (mx.bfloat16, mx.float16)
                and not self.training
                and _kq_fused_device_ok(self, self.switch_glu)
            ):
                return super().__call__(x, top_k_indices, top_k_weights)
            sw = self.switch_glu
            idx = top_k_indices.reshape(t, k)
            env = os.environ.get("GMLX_GEMMA_FUSED_GLU", "")
            if (
                env != "0"
                and t * k * sw.gate_proj.weight.shape[1] // 8 < 2048
                and self._kq_glu_ok(d)
            ):
                h = kq.moe_glu_gather_kq(
                    x.reshape(t, d),
                    sw.gate_proj.weight, sw.up_proj.weight,
                    sw.gate_proj.kquant_type, idx, act="gelu",
                    **_glu_scale_kw(self, sw.gate_proj, sw.up_proj))
            else:
                xe = mx.expand_dims(x.reshape(t, d), (-2, -3))
                up = sw.up_proj(xe, idx)
                gate = sw.gate_proj(xe, idx)
                h = sw.activation(up, gate).squeeze(-2)
            y = kq.gather_qmv_mix_ns_kq(
                h, sw.down_proj.weight, sw.down_proj.kquant_type,
                idx, top_k_weights.reshape(t, k),
                **_down_scale_kw(sw.down_proj))
            return y.reshape(*x.shape[:-1], y.shape[-1])

    _FusedKQuantGemmaExperts.__name__ = "_FusedKQuantGemmaExperts"
    return _FusedKQuantGemmaExperts


def _eligible_gemma_router(m, caps):
    """gemma4 ``Router``: rms_norm + proj stay stock; the argpartition /
    take_along_axis / softmax / per-expert-scale epilogue collapses into
    kq.moe_router_topk(shared_gate=False, per_expert_scale=...)."""
    _router_pes_ok = caps.router_pes_ok
    if not _router_pes_ok:
        return False
    if type(m).__name__ != "Router" or "gemma4" not in type(m).__module__:
        return False
    cfg = getattr(m, "config", None)
    if cfg is None:
        return False
    for attr in ("proj", "scale", "eps", "_root_size"):
        if not hasattr(m, attr):
            return False
    if "per_expert_scale" not in m:
        return False
    e = getattr(cfg, "num_experts", None) or 0
    k = getattr(cfg, "top_k_experts", None) or 0
    return 0 < k <= 16 and k <= e <= 1024


def _gemma_router_pes_f32(r):
    """Return ``r.per_expert_scale`` as contiguous float32, cached against
    the weight object so weight reloads invalidate automatically."""
    raw = r.per_expert_scale
    if raw.dtype == mx.float32:
        return raw
    cached = r.__dict__.get("_kq_pes_f32")
    if cached is not None and cached[0] is raw:
        return cached[1]
    pes = raw.astype(mx.float32)
    object.__setattr__(r, "_kq_pes_f32", (raw, pes))
    return pes


def _gemma_router_topk(kq, r, xn: mx.array, t: int, k: int):
    """Run gemma4's router projection and top-k, fusing the bfloat16/float16
    projection into kq.moe_router_matmul_topk."""
    proj = r.proj
    pes = _gemma_router_pes_f32(r)
    if (
        _FUSED_MOE_ROUTER_MM
        and 1 <= t <= 32
        and type(proj) is nn.Linear
        and "bias" not in proj
        and proj.weight.ndim == 2
        and proj.weight.dtype in (mx.bfloat16, mx.float16)
        and xn.dtype in (mx.bfloat16, mx.float16)
        and xn.shape[-1] % 128 == 0
        and proj.weight.shape[1] == xn.shape[-1]
    ):
        return kq.moe_router_matmul_topk(
            xn.reshape(t, -1), proj.weight, k, True,
            shared_gate=False, per_expert_scale=pes)
    return kq.moe_router_topk(
        proj(xn).reshape(t, -1), k, True,
        shared_gate=False, per_expert_scale=pes)


def _make_fused_gemma_router(base_cls, caps):
    kq = caps.kq

    class _FusedKQuantGemmaRouter(base_cls):
        """gemma4 fused Router decode: gemma's softmax over the selected
        raw logits equals the full softmax renormalized over the picked
        experts, so norm_topk_prob=True reproduces it exactly; the
        per-expert scale applies to the picked scores in-kernel."""

        def __call__(self, x):
            k = self.config.top_k_experts
            d = x.shape[-1]
            t = x.size // d
            if not (
                _FUSED_MOE_ENABLED
                and _FUSED_MOE_ROUTER_ENABLED
                and t * k < 64
                and not self.training
                and _kq_fused_device_ok(self)
            ):
                return super().__call__(x)
            xn = mx.fast.rms_norm(
                x, self.scale * self._root_size, self.eps)
            inds, sc = _gemma_router_topk(kq, self, xn, t, k)
            shp = x.shape[:-1]
            return inds.reshape(*shp, k), sc.reshape(*shp, k)

    _FusedKQuantGemmaRouter.__name__ = "_FusedKQuantGemmaRouter"
    return _FusedKQuantGemmaRouter


def _eligible_gemma_layer(m, caps):
    """gemma4 ``DecoderLayer``: swap the layer body for the restructured
    form (cached premultiplied router norm weight + in-layer
    kq.moe_router_topk epilogue; optional kq glue kernels via
    _glue_parts). MoE layers need the fused router epilogue -- the
    router's norm runs on the cached weight in the layer body."""
    _has_norm_fused = caps.has_norm_fused
    _router_pes_ok = caps.router_pes_ok
    if not _has_norm_fused:
        return False
    if (type(m).__name__ != "DecoderLayer"
            or "gemma4" not in type(m).__module__):
        return False
    for attr in ("self_attn", "mlp", "input_layernorm"):
        if getattr(m, attr, None) is None:
            return False
    for nm in ("post_attention_layernorm", "pre_feedforward_layernorm",
               "post_feedforward_layernorm"):
        norm = getattr(m, nm, None)
        if (norm is None or getattr(norm, "weight", None) is None
                or not hasattr(norm, "eps")):
            return False
    if not getattr(m, "enable_moe", False):
        return True
    if not _router_pes_ok:
        return False
    for nm in ("post_feedforward_layernorm_1",
               "post_feedforward_layernorm_2",
               "pre_feedforward_layernorm_2"):
        norm = getattr(m, nm, None)
        if (norm is None or getattr(norm, "weight", None) is None
                or not hasattr(norm, "eps")):
            return False
    r = getattr(m, "router", None)
    if r is None or getattr(m, "experts", None) is None:
        return False
    for attr in ("proj", "scale", "eps", "_root_size"):
        if not hasattr(r, attr):
            return False
    if "per_expert_scale" not in r:
        return False
    cfg = getattr(r, "config", None)
    k = getattr(cfg, "top_k_experts", None) or 0
    e = getattr(cfg, "num_experts", None) or 0
    if not (0 < k <= 16 and k <= e <= 1024):
        return False
    # Shared-reduction kernels need matching epsilons.
    if (m.pre_feedforward_layernorm.eps != r.eps
            or m.pre_feedforward_layernorm.eps
            != m.pre_feedforward_layernorm_2.eps):
        return False
    return (m.post_feedforward_layernorm_1.eps
            == m.post_feedforward_layernorm_2.eps)


def _plain_rmsnorm(norm, dt) -> bool:
    """``norm`` computes ``mx.fast.rms_norm(x, norm.weight, norm.eps)`` on a
    1-D weight of dtype ``dt``."""
    return (isinstance(norm, nn.RMSNorm)
            and type(norm).__call__ is nn.RMSNorm.__call__
            and norm.weight.ndim == 1 and norm.weight.dtype == dt)


def _make_fused_gemma_layer(base_cls, caps):
    kq = caps.kq
    _glue_parts = caps.glue_parts
    _has_handoff = caps.has_norm_handoff

    class _FusedKQuantGemmaDecoderLayer(base_cls):
        """gemma4 fused decoder-layer body. The router's rms_norm weight is
        premultiplied by root_size once and cached (kills a per-call scale
        mul), and the router epilogue runs in-layer via kq.moe_router_topk
        on that cached weight.

        The norm handoff (_NORM_HANDOFF_ENABLED) runs a residual add and
        the norm that reads it as one kq.add_rmsnorm_norm dispatch, with
        stock rounding. After attention it yields the pre-feedforward norm.
        At the close it yields the input norm of ``_kq_next``, the next
        fused layer linked at install, and stores the pair on that layer.
        That layer uses the pair only when its input is the same array
        object, so a caller must not update a layer's output in place
        before the next layer reads it. Both seams run only when the
        activations keep the dtype the norm weights were checked against.

        The kq glue kernels (_glue_parts bits) are optional and default off.
        Their math runs in f32 with one round per tensor, so token tie-flips
        vs stock are possible. The router weight is cached on first fused
        call, since install time is before load_weights, when tensors are
        placeholders."""

        _kq_fused_gemma_layer = True

        def _kq_glue_setup(self, dt):
            norms = [
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
                self.post_feedforward_layernorm,
            ]
            moe = getattr(self, "enable_moe", False)
            if moe:
                norms += [
                    self.post_feedforward_layernorm_1,
                    self.post_feedforward_layernorm_2,
                    self.pre_feedforward_layernorm_2,
                ]
            for norm in norms:
                w = norm.weight
                if w.ndim != 1 or w.dtype != dt:
                    return False
            ls = getattr(self, "layer_scalar", None)
            if ls is not None and (ls.size != 1 or ls.dtype != dt):
                return False
            glue = {"scale": ls, "handoff": False, "next": None, "dt": dt}
            if moe:
                r = self.router
                rw = (r.scale * r._root_size).astype(dt)
                if rw.ndim != 1:
                    return False
                mx.eval(rw)
                glue["router_w"] = rw
            if (_has_handoff
                    and _plain_rmsnorm(self.post_attention_layernorm, dt)
                    and _plain_rmsnorm(self.pre_feedforward_layernorm, dt)
                    and _plain_rmsnorm(self.post_feedforward_layernorm, dt)):
                glue["handoff"] = True
                nxt = self.__dict__.get("_kq_next")
                if (nxt is not None
                        and _plain_rmsnorm(nxt.input_layernorm, dt)):
                    glue["next"] = nxt
            return glue

        def __call__(self, x, mask=None, cache=None,
                     per_layer_input=None, shared_kv=None, offset=None,
                     keep_last=None, window=None, shared_kv_cache=None):
            d = x.shape[-1]
            t = x.size // d
            # Only the owned model's forward passes window or shared_kv_cache,
            # which the copied gemma4_text layer does not take.
            wkw = {}
            if window is not None:
                wkw["window"] = window
            if shared_kv_cache is not None:
                wkw["shared_kv_cache"] = shared_kv_cache
            # Popped on every call, so no later call can use a stale pair.
            ho = self.__dict__.pop("_kq_handoff", None)
            glue = getattr(self, "_kq_glue", None)
            if keep_last is not None:
                # A forward that keeps its last columns takes the stock
                # body, which writes the cache from all of them.
                return super().__call__(
                    x, mask, cache, per_layer_input=per_layer_input,
                    shared_kv=shared_kv, offset=offset, keep_last=keep_last,
                    **wkw)
            if (
                glue is False
                or not _FUSED_MOE_ENABLED
                or not _FUSED_MOE_GLUE_ENABLED
                or per_layer_input is not None
                or t >= 64
                or x.dtype not in (mx.bfloat16, mx.float16)
                or self.training
                or not _kq_fused_device_ok(self)
            ):
                return super().__call__(
                    x, mask, cache, per_layer_input=per_layer_input,
                    shared_kv=shared_kv, offset=offset, **wkw)
            if glue is None:
                glue = self._kq_glue_setup(x.dtype)
                object.__setattr__(self, "_kq_glue", glue)
                if glue is False:
                    return super().__call__(
                        x, mask, cache, per_layer_input=per_layer_input,
                        shared_kv=shared_kv, offset=offset, **wkw)

            if ho is not None and ho[0] is x:
                x_in = ho[1]
            else:
                x_in = self.input_layernorm(x)
            h, shared_kv, offset = self.self_attn(
                x_in, mask, cache, shared_kv=shared_kv, offset=offset, **wkw)
            moe = getattr(self, "enable_moe", False)
            dt = glue["dt"]
            handoff = (_NORM_HANDOFF_ENABLED and glue["handoff"]
                       and x.dtype == dt)
            pan = self.post_attention_layernorm
            pre = self.pre_feedforward_layernorm
            h1_in = None
            if _glue_parts & 1:
                res = kq.add_rmsnorm(h, x, pan.weight, pan.eps)
            elif (handoff and h.dtype == dt
                  and not (moe and _glue_parts & 2)):
                res, h1_in = kq.add_rmsnorm_norm(
                    h, x, pan.weight, pre.weight, pan.eps,
                    next_eps=pre.eps)
            else:
                res = x + pan(h)

            if moe:
                if _glue_parts & 2:
                    h1_in, xn, h2_in = kq.rmsnorm_multi3(
                        res,
                        self.pre_feedforward_layernorm.weight,
                        glue["router_w"],
                        self.pre_feedforward_layernorm_2.weight,
                        self.pre_feedforward_layernorm.eps)
                else:
                    if h1_in is None:
                        h1_in = pre(res)
                    xn = mx.fast.rms_norm(res, glue["router_w"], pre.eps)
                    h2_in = self.pre_feedforward_layernorm_2(res)
                h1 = self.mlp(h1_in)
                r = self.router
                k = r.config.top_k_experts
                inds, sc = _gemma_router_topk(kq, r, xn, t, k)
                shp = x.shape[:-1]
                h2 = self.experts(
                    h2_in, inds.reshape(*shp, k), sc.reshape(*shp, k))
                if h2.dtype != x.dtype:  # stock-experts arm mixes in f32
                    h2 = h2.astype(x.dtype)
                if _glue_parts & 4:
                    h = kq.rmsnorm2_add(
                        h1, self.post_feedforward_layernorm_1.weight,
                        h2, self.post_feedforward_layernorm_2.weight,
                        self.post_feedforward_layernorm_1.eps)
                else:
                    h = (self.post_feedforward_layernorm_1(h1)
                         + self.post_feedforward_layernorm_2(h2))
            else:
                h = self.mlp(pre(res) if h1_in is None else h1_in)

            pfn = self.post_feedforward_layernorm
            nxt = glue["next"]
            if _glue_parts & 8:
                out = kq.add_rmsnorm(
                    h, res, pfn.weight, pfn.eps, scale=glue["scale"])
            elif (handoff and nxt is not None
                  and h.dtype == dt and res.dtype == dt):
                nin = nxt.input_layernorm
                out, xn_next = kq.add_rmsnorm_norm(
                    h, res, pfn.weight, nin.weight, pfn.eps,
                    scale=glue["scale"], next_eps=nin.eps)
                object.__setattr__(nxt, "_kq_handoff", (out, xn_next))
            else:
                out = res + pfn(h)
                if glue["scale"] is not None:
                    out = out * glue["scale"]
            return out, shared_kv, offset

    _FusedKQuantGemmaDecoderLayer.__name__ = "_FusedKQuantGemmaDecoderLayer"
    return _FusedKQuantGemmaDecoderLayer


def _link_gemma_layers(model) -> None:
    """Point each fused gemma4 layer at the fused layer after it in its
    model's layer list (``_kq_next``), the target of its norm handoff."""
    for _, m in model.named_modules():
        layers = m.get("layers")
        if not isinstance(layers, list):
            continue
        for a, b in zip(layers, layers[1:]):
            if (getattr(a, "_kq_fused_gemma_layer", False)
                    and getattr(b, "_kq_fused_gemma_layer", False)):
                object.__setattr__(a, "_kq_next", b)


def _eligible_gemma_mlp(m, caps):
    """gemma4 dense ``MLP``: KQuantLinear gate_proj + up_proj with the same
    codec, no bias/out_scale/hadamard, routed through kq.quantized_matmul_glu
    (gelu_tanh) at prefill widths (>= 2048 rows) to fuse gate+up+gelu."""
    if not caps.has_qmm_glu or not caps.dense_env_on:
        return False
    if type(m).__name__ != "MLP" or "gemma4" not in type(m).__module__:
        return False
    g = getattr(m, "gate_proj", None)
    u = getattr(m, "up_proj", None)
    d = getattr(m, "down_proj", None)
    if (not isinstance(g, KQuantLinear) or not isinstance(u, KQuantLinear)
            or d is None):
        return False
    if (g.kquant_type != u.kquant_type
            or "bias" in g or "bias" in u
            or has_out_scale(g) or has_out_scale(u)
            or getattr(g, "_hadamard", None) is not None
            or getattr(u, "_hadamard", None) is not None):
        return False
    return g.weight.shape == u.weight.shape


def _make_fused_gemma_mlp(base_cls, caps):
    kq = caps.kq

    class _FusedKQuantGemmaMLP(base_cls):
        def __call__(self, x):
            g, u = self.gate_proj, self.up_proj
            if (
                not self.training
                and type(g) is KQuantLinear
                and type(u) is KQuantLinear
                and g.kquant_type == u.kquant_type
                and "bias" not in g and "bias" not in u
                and not has_out_scale(g) and not has_out_scale(u)
                and getattr(g, "_hadamard", None) is None
                and getattr(u, "_hadamard", None) is None
                and x.dtype in (mx.bfloat16, mx.float16)
                and (x.size // x.shape[-1]) >= 2048
                and _kq_fused_device_ok(self)
                and "_gmlx_site_name" not in g.__dict__
                and "_gmlx_site_name" not in u.__dict__
            ):
                h = kq.quantized_matmul_glu(
                    x, g.weight, u.weight, g.kquant_type,
                    activation="gelu_tanh")
                return self.down_proj(h)
            return super().__call__(x)

    _FusedKQuantGemmaMLP.__name__ = "_FusedKQuantGemmaMLP"
    return _FusedKQuantGemmaMLP


def _rope_offset_arg(offset, b: int):
    """Normalize a RoPE offset (int or 0-D/1-D int array) to int32 array for
    kq.qk_norm_rope, or None when incompatible."""
    if offset is None:
        return mx.array(0, dtype=mx.int32)
    if isinstance(offset, int):
        return mx.array(offset, dtype=mx.int32)
    if isinstance(offset, mx.array):
        if offset.ndim == 0 or (offset.ndim == 1 and offset.shape[0] in (1, b)):
            return (offset if offset.dtype == mx.int32
                    else offset.astype(mx.int32))
    return None


def _eligible_gemma_attn(m, caps):
    """gemma4 sliding-window ``Attention``: fuse q_norm + k_norm + NeoX RoPE
    into one kq.qk_norm_rope dispatch and seal rotating-ring ownership."""
    if not caps.has_qknr_neox or not caps.dense_env_on:
        return False
    if type(m).__name__ != "Attention" or "gemma4" not in type(m).__module__:
        return False
    if (not getattr(m, "is_sliding", False)
            or getattr(m, "kv_shared_only", False)
            or getattr(m, "use_k_eq_v", False)):
        return False
    if not (hasattr(m, "k_proj") and hasattr(m, "v_proj")
            and hasattr(m, "v_norm")):
        return False
    rope = getattr(m, "rope", None)
    if (type(rope) is not nn.RoPE or rope.traditional
            or rope.base is None
            or getattr(m, "head_dim", 0) not in (64, 96, 128, 256)):
        return False
    qn = getattr(m, "q_norm", None)
    kn = getattr(m, "k_norm", None)
    if (not isinstance(qn, nn.RMSNorm) or not isinstance(kn, nn.RMSNorm)
            or qn.eps != kn.eps):
        return False
    return True


def _make_fused_gemma_attn(base_cls, caps):
    import sys

    kq = caps.kq
    from gmlx.cache import window_sdpa
    from gmlx.cache.host_rows import HostRow
    from gmlx.cache.kv_append import seal_ring_own

    base_mod = base_cls.__module__

    from gmlx.cache.paged_kv import attn_class_supports_paged_view

    class _FusedKQuantGemmaAttention(base_cls):
        reads_paged_kv = attn_class_supports_paged_view(base_cls)

        def __call__(self, x, mask=None, cache=None, shared_kv=None,
                     offset=None, keep_last=None, window=None,
                     shared_kv_cache=None):
            B, L, _ = x.shape
            wkw = {}
            if window is not None:
                wkw["window"] = window
            if shared_kv_cache is not None:
                wkw["shared_kv_cache"] = shared_kv_cache
            if (
                shared_kv is not None
                or keep_last is not None
                or self.training
                or x.dtype not in (mx.bfloat16, mx.float16)
                or not _kq_fused_device_ok(self)
                or type(self.q_norm) is not nn.RMSNorm
                or type(self.k_norm) is not nn.RMSNorm
            ):
                return super().__call__(
                    x, mask=mask, cache=cache, shared_kv=shared_kv,
                    offset=offset, keep_last=keep_last, **wkw)
            off = cache.offset if cache is not None else 0
            if isinstance(off, mx.array) and not isinstance(
                    getattr(type(cache), "offset", None), HostRow):
                off = mx.array(off)
            off_arr = _rope_offset_arg(off, B)
            if off_arr is None:
                return super().__call__(
                    x, mask=mask, cache=cache, shared_kv=shared_kv,
                    offset=offset, keep_last=keep_last, **wkw)
            queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
            keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
            values = self.v_proj(x).reshape(
                B, L, self.n_kv_heads, self.head_dim)
            if (queries.dtype in (mx.bfloat16, mx.float16)
                    and keys.dtype == queries.dtype):
                queries, keys = kq.qk_norm_rope(
                    queries, keys, self.q_norm.weight, self.k_norm.weight,
                    eps=self.q_norm.eps, offsets=off_arr,
                    base=self.rope.base, scale=self.rope.scale,
                    traditional=False, rotary_dims=self.rope.dims)
            else:
                queries = self.rope(
                    self.q_norm(queries).transpose(0, 2, 1, 3), offset=off)
                keys = self.rope(
                    self.k_norm(keys).transpose(0, 2, 1, 3), offset=off)
            values = self.v_norm(values).transpose(0, 2, 1, 3)
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
            output = window_sdpa.claim(
                queries, keys, values, cache, self.scale,
                window if self.is_sliding else None)
            if output is None:
                sdpa = sys.modules[base_mod].scaled_dot_product_attention
                output = sdpa(
                    queries, keys, values, cache=cache, scale=self.scale,
                    mask=mask)
            if (cache is not None
                    and getattr(self.config, "num_kv_shared_layers", 0) == 0):
                seal_ring_own(cache, output)
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(output), (keys, values), off

    _FusedKQuantGemmaAttention.__name__ = "_FusedKQuantGemmaAttention"
    return _FusedKQuantGemmaAttention


def _install_gemma_fusion(model, caps) -> int:
    classes: dict = {}
    n = 0
    for _, m in model.named_modules():
        if caps.block_env_on and _eligible_gemma_experts(m, caps):
            _swap_class(m, classes, _make_fused_gemma_experts, caps)
        elif _eligible_gemma_router(m, caps):
            _swap_class(m, classes, _make_fused_gemma_router, caps)
        elif caps.glue_env_on and _eligible_gemma_layer(m, caps):
            _swap_class(m, classes, _make_fused_gemma_layer, caps)
        elif _eligible_gemma_mlp(m, caps):
            _swap_class(m, classes, _make_fused_gemma_mlp, caps)
        elif _eligible_gemma_attn(m, caps):
            _swap_class(m, classes, _make_fused_gemma_attn, caps)
        else:
            continue
        n += 1
    if n:
        _link_gemma_layers(model)
    return n


# Regime 5: qwen3 dense layers (bit-exact plain residual norm handoff)


def _eligible_qwen3_block(m, caps):
    if not caps.has_norm_plain or not caps.dense_env_on:
        return False
    if type(m).__name__ != "TransformerBlock":
        return False
    mod = type(m).__module__
    if not (mod.endswith(".qwen3") or mod.endswith(".qwen3.language")):
        return False
    for attr in ("self_attn", "mlp", "input_layernorm",
                 "post_attention_layernorm"):
        if getattr(m, attr, None) is None:
            return False
    return True


def _make_fused_qwen3_block(base_cls, caps):
    kq = caps.kq

    class _FusedKQuantQwen3Block(base_cls):
        _kq_fused_qwen3_block = True

        def __call__(self, x, mask=None, cache=None):
            ho = self.__dict__.pop("_kq_handoff", None)
            t = x.size // x.shape[-1]
            if (
                self.training
                or not _NORM_HANDOFF_ENABLED
                or t >= 64
                or x.dtype not in (mx.bfloat16, mx.float16)
                or not _kq_fused_device_ok(self)
                or not _plain_rmsnorm(self.input_layernorm, x.dtype)
                or not _plain_rmsnorm(self.post_attention_layernorm, x.dtype)
            ):
                return super().__call__(x, mask=mask, cache=cache)
            if ho is not None and ho[0] is x:
                x_in = ho[1]
            else:
                x_in = self.input_layernorm(x)
            r = self.self_attn(x_in, mask, cache)
            pan = self.post_attention_layernorm
            if r.dtype == x.dtype:
                h, h_in = kq.add_rmsnorm_norm(
                    r, x, None, pan.weight, pan.eps)
            else:
                h = x + r
                h_in = pan(h)
            r2 = self.mlp(h_in)
            nxt = self.__dict__.get("_kq_next")
            if (nxt is not None
                    and r2.dtype == h.dtype
                    and _plain_rmsnorm(nxt.input_layernorm, h.dtype)):
                nin = nxt.input_layernorm
                out, next_in = kq.add_rmsnorm_norm(
                    r2, h, None, nin.weight, nin.eps)
                object.__setattr__(nxt, "_kq_handoff", (out, next_in))
                return out
            return h + r2

    _FusedKQuantQwen3Block.__name__ = "_FusedKQuantQwen3Block"
    return _FusedKQuantQwen3Block


def _link_qwen3_layers(model) -> None:
    for _, m in model.named_modules():
        layers = m.get("layers")
        if not isinstance(layers, list):
            continue
        for a, b in zip(layers, layers[1:]):
            if (getattr(a, "_kq_fused_qwen3_block", False)
                    and getattr(b, "_kq_fused_qwen3_block", False)):
                object.__setattr__(a, "_kq_next", b)


def _install_qwen3_fusion(model, caps) -> int:
    classes: dict = {}
    n = 0
    for _, m in model.named_modules():
        if _eligible_qwen3_block(m, caps):
            _swap_class(m, classes, _make_fused_qwen3_block, caps)
        else:
            continue
        n += 1
    if n:
        _link_qwen3_layers(model)
    return n


def install_fused_moe_glu(model) -> int:
    """Fuse the mxfp4 MoE decode path: class-swap each ``SwitchGLU`` whose
    three projections are packed-mxfp4 ``NativeFPSwitchLinear`` with bias and
    whose activation is the clamped SwiGLU (gpt-oss), so decode runs
    ``kq.moe_glu_gather`` (gate + up + biases + activation, one dispatch) +
    ``kq.gather_qmv_bias`` (down + bias) instead of three stock gathers plus
    ~9 elementwise kernels per MoE layer. Beyond the kernel-count win, the kq
    matvecs run any K % 32 == 0 at full speed -- stock's fast gather needs
    K % 512 == 0, which e.g. gpt-oss's K=2880 fails, so its every expert
    gather takes the guarded-slow variant.

    gpt-oss ``MLPBlock`` additionally gets block-level fusion when the kq
    build ships gather_qmv_mix_bias: the top-k/softmax router epilogue
    collapses into kq.moe_router_topk (gated by GMLX_FUSED_MOE_ROUTER) and
    the softmax-weighted mix + expert bias fold into the down gather
    (kq.gather_qmv_mix_bias, f32 accumulate; gated by
    GMLX_FUSED_MOE_BLOCK).

    K-quant SwitchGLUs (plain silu(gate) * up on un-biased KQuantSwitchLinear
    stacks, e.g. qwen3.6-MoE) get the same treatment via kq.moe_glu_gather_kq
    + kq.gather_qmv_kq, per-codec (full GGUF codec matrix; gate and up must
    share a codec, down may differ). gpt-oss under native-fp wire mode
    (biased mxfp4/nvfp4 KQuantSwitchLinear stacks) rides the same ops with
    act "swiglu_clamp" -- the expert biases fold into the kernels.

    qwen3-next-shaped MoE blocks (router + SwitchGLU + sigmoid-gated shared
    expert) additionally get whole-block fusion when the shared expert is
    shape-matched to the expert stacks -- same codec, or a q6_k/q8_0 upcast
    (UD-style): the shared expert rides the GLU gather as one extra slot and
    the routing mix folds into the down gather (kq.moe_glu_gather_shexp_kq +
    kq.gather_qmv_mix_kq). A block whose shared expert does not qualify
    (qwen4exp files that give each shared-expert tensor its own codec)
    still gets the one-dispatch router. Disable just this level with
    GMLX_FUSED_MOE_BLOCK=0.

    hy_v3 MoE blocks (sigmoid+bias router, ungated shared expert) get the
    same shared-expert ride-along via install_hyv3_shexp_fold, a separate
    call that stamps the fused SwitchGLU instead of swapping the block.

    gemma-4 MoE layers (separate Router + Experts modules, GeGLU, no shared
    expert): the score-weighted (w * y).sum(-2) mix folds into the down
    gather (kq.gather_qmv_mix_ns_kq; gate/up stay stock -- the fused GLU
    gather loses E2E to in-step scheduling at this small-expert geometry;
    gated by GMLX_FUSED_MOE_BLOCK), and the router epilogue collapses
    into kq.moe_router_topk(shared_gate=False, per_expert_scale=...) (gated
    by GMLX_FUSED_MOE_ROUTER). The whole DecoderLayer body additionally
    swaps to a restructured form that caches the router's premultiplied
    norm weight and runs the router epilogue in-layer (gated by
    GMLX_FUSED_MOE_GLUE). Dense gemma-4 layers get the same body. In it,
    each residual add also produces the norm that reads it, the next
    layer's input norm included, via the bit-identical
    kq.add_rmsnorm_norm (the norm handoff). The older kq glue kernels
    stay opt-in via GMLX_FUSED_MOE_GLUE_PARTS.

    Prefill / sorted calls (indices.size >= 64, mirroring SwitchGLU's own sort
    gate) fall through to the stock path. Disable with GMLX_FUSED_MOE=0.
    Returns the number of instances swapped."""
    caps = _FusedMoeCaps()
    if not caps.enabled or not caps.has_base:
        return 0
    return (
        _install_nativefp_fusion(model, caps)
        + _install_gptoss_block_fusion(model, caps)
        + _install_kquant_glu_fusion(model, caps)
        + _install_kq_block_fusion(model, caps)
        + _install_gemma_fusion(model, caps)
        + _install_qwen3_fusion(model, caps)
        + install_planar_int8_moe_fusion(model)
    )


_BLOCK_ROUTED_CLASSES: dict = {}


def install_switch_glu_block_routing(model) -> int:
    """Class-swap each mlx-vlm ``SwitchGLU`` whose gate or up projection is
    not an mlx-vlm ``QuantizedSwitchLinear`` onto a subclass that runs
    ``_glu_block_call``, then applies the mlx-vlm weight, shared-expert and
    residual combine as the stock call does.

    Those are the SwitchGLUs on which the mlx-vlm 0.7 exact kernels always
    decline: every stack over gmlx's K-quant, native-fp or plain switch
    linears. Their stock call runs 1 < T <= 8 positions (the MoE verify
    block) one position at a time; the swap restores the mlx-vlm 0.6
    routing, one gather over the block. Other widths route as before.

    Call after ``install_fused_moe_glu``: the fused classes already fall
    back to ``_glu_block_call``, and the fused eligibility checks match the
    stock classes by exact type. No-op when mlx-vlm's switch_layers is not
    loaded. Returns the number of instances swapped."""
    import sys

    vsl = sys.modules.get("gmlx._vendor.mlx_vlm.models.switch_layers")
    if vsl is None:
        return 0
    base, qsl = vsl.SwitchGLU, vsl.QuantizedSwitchLinear
    routed = _BLOCK_ROUTED_CLASSES.get(base)
    if routed is None:
        class _BlockRoutedSwitchGLU(base):
            def __call__(self, x, indices, weights=None, shared=None,
                         residual=None):
                return self._combine(_glu_block_call(self, x, indices),
                                     weights, shared, residual)

            # With no weights, shared or residual this forward is mlx-lm's
            # SwitchGLU body: expert streaming builds that on the CPU
            # stream op by op.
            setattr(__call__, "_kq_glu_body_on_cpu", True)

        routed = _BLOCK_ROUTED_CLASSES[base] = _BlockRoutedSwitchGLU
    n = 0
    for _, m in model.named_modules():
        if type(m) is base and not (isinstance(m.up_proj, qsl)
                                    and isinstance(m.gate_proj, qsl)):
            m.__class__ = routed
            n += 1
    return n


class LoRAKQuantLinear(nn.Module):
    """A base Linear (kquant or float) with a LoRA delta applied live.

    Forward: ``base(x) + scale * (x @ A.T) @ B.T``, where ``A`` is ``(rank, in)``
    and ``B`` is ``(out, rank)`` - the PEFT / llama.cpp GGUF orientation, so
    ``delta_W = scale * B @ A`` has the base weight's ``(out, in)`` shape. The base
    weight is left untouched (no merge, no requantization): the served model is the
    base's existing K-quant error plus the adapter's *exact* full-precision delta.

    The delta is computed at the activation dtype: the factors are cast once
    to ``x.dtype`` (cached per dtype, the PEFT scale folded into ``B``) so the
    two matmuls and the residual add (``mx.addmm``) are three plain ops with
    no casts and nothing promoted to f32. On a ds4-flash decode step the cost
    is dispatch count, not bytes: every extra op per target is ~1% of the
    step across 60 targets.

    Under batching the delta is scaled per row by the vector ``lora_rows``
    publishes for the forward in flight (``slot`` picks this adapter's column);
    with nothing published the static ``scale`` applies to every row.
    """

    _kq_tables: dict
    _kq_extra: list

    def __init__(self, base: nn.Module, a: mx.array, b: mx.array, scale: float,
                 slot: int = 0):
        super().__init__()
        self.base = base
        self.lora_a = a            # (rank, in)
        self.lora_b = b            # (out, rank)
        self.scale = float(scale)
        self.slot = int(slot)
        # (in, r) / (r, out) tables per activation dtype, scale folded into
        # B; outside the parameter tree (the wrapper never retrains them).
        object.__setattr__(self, "_kq_tables", {})
        # Further adapters on the same target (one resident base serving
        # several adapted ids): (a, b, scale, slot) each, applied with plain
        # ops after the first; each row's factor for the slot picks it.
        object.__setattr__(self, "_kq_extra", [])
        self.freeze()

    def add_slot(self, a: mx.array, b: mx.array, scale: float, slot: int) -> None:
        """Install another adapter (``a (rank, in)``, ``b (out, rank)``) on
        this target under row-channel ``slot``."""
        if slot == self.slot or any(e[3] == slot for e in self._kq_extra):
            raise ValueError(f"LoRA slot {slot} already installed on this target")
        a_c, b_c = mx.contiguous(a), mx.contiguous(b)
        mx.eval(a_c, b_c)
        self._kq_extra.append((a_c, b_c, float(scale), int(slot)))

    def replace_slot(self, a: mx.array, b: mx.array, scale: float,
                     slot: int, *, prebuilt: bool = False) -> None:
        """Replace an already-installed adapter slot in place and drop cached
        transposed tables."""
        slot = int(slot)
        if prebuilt:
            a_c, b_c = a, b
        else:
            a_c, b_c = mx.contiguous(a), mx.contiguous(b)
            mx.eval(a_c, b_c)
        if slot == self.slot:
            self.lora_a = a_c
            self.lora_b = b_c
            self.scale = float(scale)
            self._kq_tables.clear()
            return
        for i, entry in enumerate(self._kq_extra):
            if entry[3] == slot:
                self._kq_extra[i] = (a_c, b_c, float(scale), slot)
                self._kq_tables.clear()
                return
        raise ValueError(f"LoRA slot {slot} is not installed on this target")

    @property
    def slots(self) -> tuple:
        return (self.slot,) + tuple(e[3] for e in self._kq_extra)

    def _tables(self, dtype):
        t = self._kq_tables.get(dtype)
        if t is None:
            a_t = mx.contiguous(self["lora_a"].T).astype(dtype)
            b_t = (mx.contiguous(self["lora_b"].T) * self.scale).astype(dtype)
            mx.eval(a_t, b_t)
            t = self._kq_tables[dtype] = (a_t, b_t)
        return t

    def _extra_tables(self, i, dtype):
        key = (i, dtype)
        t = self._kq_tables.get(key)
        if t is None:
            a, b, scale, _slot = self._kq_extra[i]
            a_t = mx.contiguous(a.T).astype(dtype)
            b_t = (mx.contiguous(b.T) * scale).astype(dtype)
            mx.eval(a_t, b_t)
            t = self._kq_tables[key] = (a_t, b_t)
        return t

    def _add_extra(self, x, y):
        for i, (_a, _b, _scale, slot) in enumerate(self._kq_extra):
            if lora_rows.slot_off(slot):
                continue
            a_t, b_t = self._extra_tables(i, x.dtype)
            z = x @ a_t
            f = lora_rows.dense_row_factor(slot, z.shape[:-1], z.dtype)
            if f is not None:
                z = z * f
            if y.dtype == b_t.dtype:
                y = mlx_guards.addmm(y, z, b_t)
            else:
                y = y + (z @ b_t).astype(y.dtype)
        return y

    def __call__(self, x, *args, **kwargs):
        if lora_rows.slot_off(self.slot):
            # Every row of this forward has scale 0 here.
            y = self.base(x, *args, **kwargs)
            return self._add_extra(x, y) if self._kq_extra else y
        if (_KQ_LORA_EPILOGUE and not args and not kwargs
                and x.dtype in (mx.float16, mx.bfloat16)
                and isinstance(self.base, KQuantLinear)
                # A wrapped base scales its whole output, so the delta
                # stays outside it.
                and not wrapped_scale(self.base)
                # A folded base rotates x before its matmul; the delta
                # multiplies the unrotated x, so it stays outside the op.
                and getattr(self.base, "_hadamard", None) is None
                # Past a few rows or ranks the stock ops are faster.
                and lora_epilogue_wins(x.size // x.shape[-1],
                                       self["lora_a"].shape[0])):
            # In-op epilogue: the delta rides the base matmul's primitive
            # (zero extra graph ops); the row factor goes in as f32 rows.
            a_t, b_t = self._tables(x.dtype)
            rows = lora_rows.dense_input_rows(self.slot, x.shape[:-1])
            y = self.base(x, lora=(a_t, b_t, rows))
            return self._add_extra(x, y) if self._kq_extra else y
        y = self.base(x, *args, **kwargs)
        a_t, b_t = self._tables(x.dtype)
        z = x @ a_t                                   # (..., r)
        # The published row factor rides the rank-r intermediate, cast to
        # its dtype (an f32 factor would promote the delta to f32); the
        # cast/reshaped vector is cached per publish. A flat (rows, D)
        # input gets one value per row, as the epilogue's rows do.
        f = lora_rows.dense_row_factor(self.slot, z.shape[:-1], z.dtype)
        if f is not None:
            z = z * f
        if y.dtype == b_t.dtype:
            y = mlx_guards.addmm(y, z, b_t)
        else:
            y = y + (z @ b_t).astype(y.dtype)
        return self._add_extra(x, y) if self._kq_extra else y

    def _extra_repr(self):
        rank = self.lora_b.shape[-1]
        r = f"rank={rank}, scale={self.scale:g}, base={type(self.base).__name__}"
        if self._kq_extra:
            r += f", slots={self.slots}"
        return r


def _owned_f32(x: mx.array) -> mx.array:
    """An f32 copy of ``x`` in fresh memory: never a view of a loaded
    array or of the adapter file."""
    return mx.array(np.array(x.astype(mx.float32), dtype=np.float32))


class LoRAKQuantEmbedding(nn.Module):
    """A token embedding (kquant, float or MLX quantized) with a LoRA delta
    applied live, where llama.cpp adds it: after the lookup and before any
    embedding multiplier the model applies.

    Forward: ``base(ids) + scale * A[ids] @ B.T``, where ``A`` is
    ``(n_vocab, rank)`` and ``B`` is ``(n_embd, rank)``, the GGUF layout of
    a ``token_embd`` pair. ``A`` is held as an f32 copy, so the gather is
    exact and a rewrite of the adapter file cannot reach it. ``B`` is kept
    only as its transposed table at the base's output dtype, with no scale
    in it: the static scale and the published row factor multiply the f32
    rank-r gather, which is cast once before the ``addmm``. The output
    dtype is the base's, so the graph's dtype is unchanged.

    Attributes the wrapper does not own read through to the base
    (``weight``, ``scales``, ``as_linear`` and the rest), so ``hasattr``
    answers as it does on the base.
    """

    _lora_bt: dict
    _kq_extra: list
    _out_dtype: mx.Dtype

    def __init__(self, base: nn.Module, a: mx.array, b: mx.array, scale: float,
                 slot: int = 0):
        super().__init__()
        self.base = base
        self.lora_a = _owned_f32(a)                 # (n_vocab, rank)
        self.scale = float(scale)
        self.slot = int(slot)
        dtype = base(mx.array([0], dtype=mx.uint32)).dtype
        object.__setattr__(self, "_out_dtype", dtype)
        # (rank, n_embd) per slot; outside the parameter tree, and not
        # _kq_tables, which distill clears: no B is kept to rebuild it.
        object.__setattr__(self, "_lora_bt", {self.slot: self._bt(b)})
        # Further adapters on the same table: (a, scale, slot) each.
        object.__setattr__(self, "_kq_extra", [])
        mx.eval(self.lora_a, self._lora_bt[self.slot])
        self.freeze()

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            pass
        base = self.get("base")
        if base is None:
            raise AttributeError(key)
        return getattr(base, key)

    def _bt(self, b: mx.array) -> mx.array:
        return mx.array(np.ascontiguousarray(
            np.array(b.astype(mx.float32), dtype=np.float32).T)).astype(self._out_dtype)

    def add_slot(self, a: mx.array, b: mx.array, scale: float, slot: int) -> None:
        """Install another adapter (``a (n_vocab, rank)``, ``b (n_embd,
        rank)``) on this table under row-channel ``slot``."""
        if slot in self.slots:
            raise ValueError(f"LoRA slot {slot} already installed on this target")
        a_c, t = _owned_f32(a), self._bt(b)
        mx.eval(a_c, t)
        self._lora_bt[int(slot)] = t
        self._kq_extra.append((a_c, float(scale), int(slot)))

    def replace_slot(self, a: mx.array, b: mx.array, scale: float,
                     slot: int, *, prebuilt: bool = False) -> None:
        """Replace an already-installed embedding LoRA slot in place and
        rebuild ``_lora_bt[slot]``."""
        slot = int(slot)
        if prebuilt:
            a_c, t = a, b
        else:
            a_c, t = _owned_f32(a), self._bt(b)
            mx.eval(a_c, t)
        if slot == self.slot:
            self.lora_a = a_c
            self.scale = float(scale)
            self._lora_bt[slot] = t
            return
        for i, entry in enumerate(self._kq_extra):
            if entry[2] == slot:
                self._kq_extra[i] = (a_c, float(scale), slot)
                self._lora_bt[slot] = t
                return
        raise ValueError(f"LoRA slot {slot} is not installed on this target")

    @property
    def slots(self) -> tuple:
        return (self.slot,) + tuple(e[2] for e in self._kq_extra)

    def _delta(self, y, ids, a, scale, slot):
        t = self._lora_bt[slot]
        if t.dtype != y.dtype:
            t = t.astype(y.dtype)
        z = a[ids]                                   # (..., rank) f32
        f = lora_rows.dense_row_factor(slot, z.shape[:-1], mx.float32)
        z = z * scale
        if f is not None:
            z = z * f
        z = z.astype(y.dtype)
        if z.ndim < 2:
            return y + z @ t
        return mlx_guards.addmm(y, z, t)

    def __call__(self, ids):
        y = self.base(ids)
        if not lora_rows.slot_off(self.slot):
            y = self._delta(y, ids, self["lora_a"], self.scale, self.slot)
        for a, scale, slot in self._kq_extra:
            if not lora_rows.slot_off(slot):
                y = self._delta(y, ids, a, scale, slot)
        return y

    def _extra_repr(self):
        r = (f"rank={self['lora_a'].shape[-1]}, scale={self.scale:g}, "
             f"base={type(self['base']).__name__}")
        if self._kq_extra:
            r += f", slots={self.slots}"
        return r


def lora_base(m):
    """The base module of a LoRA-wrapped linear or embedding, else ``m``
    itself. A drafter binds the target's head and embedding through it:
    its draft calls publish no row vector."""
    return m.base if isinstance(m, (LoRAKQuantLinear, LoRAKQuantEmbedding)) else m


class ExpertLoRA:
    """Stamped on an expert-stack leaf (``object.__setattr__``, outside the
    parameter tree): the per-expert factors in gather_mm orientation,
    ``a_t (E, in, r)`` / ``b_t (E, r, out)`` at the adapter's wire dtype, the
    PEFT scale and the adapter slot; :meth:`tables` hands out the per
    activation-dtype copies the delta computes with (scale folded into
    ``b``), cached. ``owner`` (set by the decode feeder
    under ``swapped_weights``) is a callable returning the arena's slot ->
    expert table for the call in flight: the container then receives slot
    ids and :func:`lora_expert_ids` maps them back to expert ids (full
    tables, identical precision to the in-RAM path) and masks the rows of
    empty or zeroed slots."""

    __slots__ = ("a_t", "b_t", "scale", "slot", "owner", "_tables")

    def __init__(self, a_t, b_t, scale, slot=0):
        self.a_t, self.b_t = a_t, b_t
        self.scale, self.slot = float(scale), int(slot)
        self.owner = None
        self._tables = {}

    def tables(self, dtype, stream=None):
        t = self._tables.get(dtype)
        if t is None:
            t = (self.a_t.astype(dtype, stream=stream),
                 mx.multiply(self.b_t, self.scale, stream=stream).astype(
                     dtype, stream=stream))
            mx.eval(t)
            self._tables[dtype] = t
        return t

    def replace(self, a_t: mx.array, b_t: mx.array, scale: float) -> None:
        """Replace expert LoRA tensors and scale in place, preserving slot and
        streaming owner while clearing cached activation-dtype tables."""
        self.a_t = a_t
        self.b_t = b_t
        self.scale = float(scale)
        self._tables.clear()

    @property
    def nbytes(self) -> int:
        return self.a_t.nbytes + self.b_t.nbytes


try:
    import mlx_kquant as _kq_mod
    _KQ_LORA_EPILOGUE = bool(getattr(_kq_mod, "HAS_LORA_EPILOGUE", False))
except ImportError:                          # pragma: no cover
    _kq_mod = None
    _KQ_LORA_EPILOGUE = False

# GMLX_LORA_EPILOGUE: how a dense adapter layer picks between the in-op
# epilogue and the stock-op delta. ``auto`` reads the table below, and
# ``always`` and ``never`` force one path wherever the kernel takes it.
_LORA_EPILOGUE_MODES = ("auto", "always", "never")
_LORA_EPILOGUE_MODE = env_choice("GMLX_LORA_EPILOGUE", "auto",
                                 _LORA_EPILOGUE_MODES)
# NAX flag -> rows of (largest rank, largest activation rows). The epilogue
# runs when the first row whose rank bound holds also holds for the rows,
# and the stock ops run otherwise. A GPU class with no entry has no sweep,
# and keeps the epilogue for every rank and row count. The NAX row is the
# rule with the smallest worst loss over the three swept layer shapes
# (3840 to 11520, 4096 to 4096, 10240 to 3840): the row bound that suits a
# narrow output is higher than the one that suits a wide output, and one
# bound per rank serves both. The non-NAX row comes from the same sweep on
# an M3 Max, ranks 8 to 64 and 1 to 64 rows; ranks up to 8 lose at 2 to 16
# rows on the square shape, so they take the epilogue at one row only.
_LORA_EPILOGUE_GATE = {
    True: ((8, 32), (16, 16), (32, 8)),
    False: ((8, 1), (64, 16)),
}
_NAX: bool | None = None


def _nax() -> bool:
    global _NAX
    if _NAX is None:
        _NAX = bool(getattr(_kq_mod, "nax_available", lambda: False)())
    return _NAX


def lora_epilogue_wins(rows: int, rank: int) -> bool:
    """Whether a dense adapter layer of ``rank`` runs ``rows`` activation
    rows through the in-op epilogue, by GMLX_LORA_EPILOGUE and the sweep
    table of this GPU class."""
    if _LORA_EPILOGUE_MODE != "auto":
        return _LORA_EPILOGUE_MODE == "always"
    table = _LORA_EPILOGUE_GATE.get(_nax())
    if table is None:
        return True
    for max_rank, max_rows in table:
        if rank <= max_rank:
            return rows <= max_rows
    return False


def _lora_epilogue_kwargs(lo, idx, dtype):
    """The kq ``lora_*`` kwargs for an expert target's fused down exit, or
    ``None`` when the in-op epilogue cannot take this call (older kq build,
    CPU device, a rank x k intermediate past the kernel's bound, or a
    streaming swap), in which case the caller computes the delta with plain
    ops. Under a swap the stack is the arena, and kq rejects ``lora_a``
    whose leading dim differs from the stack's row count, with
    ``lora_table`` or without, so the slot-to-expert table cannot ride."""
    if not _KQ_LORA_EPILOGUE or _lora_on_cpu() or lo.owner is not None:
        return None
    t, k = idx.shape
    a_t, b_t = lo.tables(dtype)
    if a_t.shape[-1] * k > 512:
        return None
    kw = {"lora_a": a_t, "lora_b": b_t}
    rows = lora_rows.flat_rows(lo.slot, t, k)
    if rows is not None:
        kw["lora_rows"] = rows
    return kw


def _lora_on_cpu() -> bool:
    return "cpu" in str(mx.default_device()).lower()


def lora_expert_ids(lo: ExpertLoRA, ids, stream=None):
    """The expert ids behind ``ids`` and a per-row float32 mask. In-RAM the
    ids are expert ids already (mask ``None``). Under a streaming swap
    (``lo.owner`` set) they are arena slot ids: map each through the owner
    table, and mask the rows whose slot is empty or zeroed (negative owner:
    the slot's weights are zeros, so its delta must be too). ``stream``,
    here and in the helpers below, is the stream each op names: the CPU
    one for a streamed model's CPU forward."""
    if lo.owner is None:
        return ids, None
    own = np.asarray(lo.owner())
    valid = own >= 0
    table = mx.array(np.where(valid, own, 0).astype(np.uint32))
    mask = mx.array(valid.astype(np.float32))
    return (mx.take(table, ids, axis=0, stream=stream),
            mx.take(mask, ids, axis=0, stream=stream))


def _mask_rows(s_rows, mask, stream=None):
    if mask is None:
        return s_rows
    mask = mask.reshape(-1, 1, 1, stream=stream)
    return mask if s_rows is None else mx.multiply(s_rows, mask, stream=stream)


def expert_delta(lo: ExpertLoRA, h_rows, idx_flat, s_rows=None, stream=None):
    """The routed LoRA delta on flat rows: ``h_rows (R, 1, in)`` against the
    expert each row routed to (``idx_flat (R,)``, expert ids), scaled per
    row by ``lo.scale`` (folded into the tables) times ``s_rows`` (a ``(R,)``
    float32 vector, or ``None`` for 1.0). Returns ``(R, 1, out)`` at the
    activation dtype. ``gather_mm`` never materialises ``a_t[idx]``; the
    factor rides the rank-r intermediate, cast to its dtype, so nothing
    promotes to f32. The CPU GatherMM is float32-only (``--stream-cpu``
    placement, CI): that device computes at f32, as does a call on the
    CPU ``stream``."""
    cpu = (mx.default_device() == mx.cpu if stream is None
           else stream == mx.cpu or getattr(stream, "device", None) == mx.cpu)
    dt = mx.float32 if cpu else h_rows.dtype
    a_t, b_t = lo.tables(dt, stream)
    r = h_rows.shape[0]
    lhs = _rows_arange(r, stream)
    idx = (idx_flat if idx_flat.dtype == mx.uint32
           else idx_flat.astype(mx.uint32, stream=stream))
    if h_rows.dtype != dt:
        h_rows = h_rows.astype(dt, stream=stream)
    z = mx.gather_mm(h_rows, a_t, lhs, idx, stream=stream)  # (R, 1, r)
    if s_rows is not None:
        if s_rows.dtype != dt:
            s_rows = s_rows.astype(dt, stream=stream)
        z = mx.multiply(z, s_rows.reshape(r, 1, 1, stream=stream), stream=stream)
    return mx.gather_mm(z, b_t, lhs, idx, stream=stream)    # (R, 1, out)


def _extra_expert_delta(extra, h_rows, idx, indices, dtype, order=None):
    """The summed plain-op delta of the further adapters stamped on an
    expert leaf (``_kq_lora_extra``), each under its own row-channel slot
    and owner table; ``None`` when there are none."""
    d = None
    for lo2 in extra:
        if lora_rows.slot_off(lo2.slot):
            continue
        ef, mask = lora_expert_ids(lo2, idx.reshape(-1))
        s_rows = _mask_rows(
            _lora_flat_row_scales(lo2.slot, indices, dtype, order), mask)
        d2 = expert_delta(lo2, h_rows, ef, s_rows)
        d = d2 if d is None else d + d2
    return d


def expert_lora_delta(down, h, idx, indices, order=None, stream=None):
    """The summed delta of every expert stamp on ``down`` whose slot is
    on, as ``(R, 1, out)`` at ``h``'s dtype, or None when there is none.
    ``h`` holds one row per routed id in ``idx``, in ``idx``'s order;
    ``indices`` are the ``(B, ..., k)`` ids the published row factor
    follows, and ``order`` the sort that took them to ``idx``."""
    lo = getattr(down, "_kq_lora", None)
    if lo is None:
        return None
    h_rows = h.reshape(idx.size, 1, h.shape[-1], stream=stream)
    d = None
    for e in (lo,) + tuple(getattr(down, "_kq_lora_extra", None) or ()):
        if lora_rows.slot_off(e.slot):
            continue
        ef, mask = lora_expert_ids(e, idx.reshape(-1, stream=stream), stream)
        s_rows = _mask_rows(
            _lora_flat_row_scales(e.slot, indices, h.dtype, order, stream), mask,
            stream)
        d2 = expert_delta(e, h_rows, ef, s_rows, stream)
        d = d2 if d is None else mx.add(d, d2, stream=stream)
    return d


def _lora_flat_row_scales(slot: int, indices, dtype, order=None, stream=None):
    """Per-flat-row factor ``(R, 1, 1)`` for ``indices (B, ..., k)``: the
    published (B,) row vector expanded over the token axis and ``k``
    (``order`` from the sorted stock path permutes it the way
    ``_gather_sort`` permuted the rows), cast to ``dtype``. ``None`` when
    nothing is published (static mode: scale 1.0)."""
    if lora_rows.row_scales(slot, stream) is None:
        return None
    lora_rows.check_rows(indices.shape[0])
    k = indices.shape[-1]
    return lora_rows.flat_row_factor(slot, indices.size // k, k, dtype, order,
                                     stream)


_ARANGE_CACHE: dict = {}


def _rows_arange(n: int, stream=None) -> mx.array:
    a = _ARANGE_CACHE.get(n)
    if a is None:
        a = _ARANGE_CACHE[n] = mx.arange(n, dtype=mx.uint32, stream=stream)
        mx.eval(a)
    return a


def _lora_gather_sort(x, indices):
    """Vendored mlx-lm ``_gather_sort``, returning ``order`` too so the row
    scale can follow the permutation."""
    *_, m = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], indices[order], inv_order, order


def _lora_scatter_unsort(x, inv_order, shape=None):
    x = x[inv_order]
    if shape is not None:
        x = mx.unflatten(x, 0, shape)
    return x


def _make_lora_switch_glu(base_cls, caps=None):
    class _LoRASwitchGLU(base_cls):
        """A SwitchGLU (stock, or the fused K-quant subclass) whose
        ``down_proj`` carries an ``ExpertLoRA`` stamp. Owns the whole
        forward: the fused branch adds the delta on the materialised ``h``;
        the stock branch is inlined (with the sort) so the delta and the
        per-row scale see the same rows the down gather saw. Never
        delegates to the base ``__call__``."""

        def __call__(self, x, indices, scores=None):
            lo = getattr(self.down_proj, "_kq_lora", None)
            extra = getattr(self.down_proj, "_kq_lora_extra", None) or ()
            # Only the slots some row of this forward has on do work; the
            # first of them is the primary the epilogue serves. Stamp
            # removed, or every slot off: plain base behaviour.
            stamps = (lo,) + tuple(extra) if lo is not None else ()
            on = [e for e in stamps if not lora_rows.slot_off(e.slot)]
            if not on:
                return super().__call__(x, indices, scores) \
                    if scores is not None and hasattr(self, "_fused_ok") \
                    else super().__call__(x, indices)
            lo, extra = on[0], on[1:]
            k = indices.shape[-1]
            fused = hasattr(self, "_fused_ok") and self._fused_ok(x, indices)
            if fused:
                if x.dtype == mx.float32:
                    x = x.astype(_FUSED_MOE_F32_ACT)
                idx = indices.reshape(indices.size // k, k)
                t = idx.shape[0]
                h = self._fused_h(x, idx, scores)              # (t, k, I)
                h_rows = h.reshape(t * k, 1, h.shape[-1])
                lkw = _lora_epilogue_kwargs(lo, idx, h.dtype)
                if lkw is not None:
                    # In-op epilogue: the mix/plain down exits add the
                    # delta inside the kq primitive (zero extra graph
                    # ops); owner table and row factor ride as operands.
                    y = self._fused_down(h, idx, scores, lora=lkw)
                    d = _extra_expert_delta(extra, h_rows, idx, indices, h.dtype)
                    if d is None:
                        N = y.shape[-1]
                        if y.ndim == 2:
                            return y.reshape(*indices.shape[:-1], N)
                        y = y.reshape(*indices.shape, N)
                        if scores is not None and y.ndim == scores.ndim + 1:
                            y = (y * scores[..., None].astype(y.dtype)).sum(-2)
                        return y
                else:
                    y = self._fused_down(h, idx, scores)
                    ef, mask = lora_expert_ids(lo, idx.reshape(-1))
                    s_rows = _mask_rows(
                        _lora_flat_row_scales(lo.slot, indices, h.dtype), mask)
                    d = expert_delta(lo, h_rows, ef, s_rows)
                    d2 = _extra_expert_delta(extra, h_rows, idx, indices, h.dtype)
                    if d2 is not None:
                        d = d + d2
                N = d.shape[-1]
                d = d.reshape(t, k, N)
                if y.ndim == 2:      # mixed in the kernel: mix the delta too
                    sc = scores.reshape(t, 1, k)
                    if y.dtype == d.dtype and sc.dtype == d.dtype:
                        # one op: y + scores @ d (mix, sum over k, add)
                        y = mx.addmm(y.reshape(t, 1, N), sc, d).reshape(t, N)
                    else:
                        y = y + (sc.astype(d.dtype) @ d).reshape(t, N).astype(y.dtype)
                    return y.reshape(*indices.shape[:-1], N)
                y = (y + d.astype(y.dtype)).reshape(*indices.shape, N)
            else:
                xe = mx.expand_dims(x, (-2, -3))
                # A sorted call's kernel depends on the expert count, so
                # arena calls (_kq_arena_rows) stay unsorted.
                do_sort = (indices.size >= 64
                           and not getattr(self, "_kq_arena_rows", False))
                idx, inv_order, order = indices, None, None
                if do_sort:
                    xe, idx, inv_order, order = _lora_gather_sort(xe, indices)
                x_up = self.up_proj(xe, idx, sorted_indices=do_sort)
                x_gate = self.gate_proj(xe, idx, sorted_indices=do_sort)
                h = self.activation(x_up, x_gate)
                y = self.down_proj(h, idx, sorted_indices=do_sort)
                d = expert_lora_delta(self.down_proj, h, idx, indices, order)
                y = y + d.reshape(y.shape).astype(y.dtype)
                if do_sort:
                    y = _lora_scatter_unsort(y, inv_order, indices.shape)
                y = y.squeeze(-2)
            if scores is not None and y.ndim == scores.ndim + 1:
                y = (y * scores[..., None].astype(y.dtype)).sum(-2)
            return y

    # Expert streaming builds this forward on the CPU stream op by op off
    # the GPU: the base forward with no slot on, else the stock branch.
    setattr(_LoRASwitchGLU.__call__, "_kq_lora_forward", True)
    _LoRASwitchGLU._kq_lora_base = base_cls
    _LoRASwitchGLU.__name__ = "_LoRASwitchGLU"
    return _LoRASwitchGLU


_LORA_BLOCKED_CONTAINER_NAMES = (
    "_CPUOffload", "_FusedGptOss", "_FusedNativeFPSwitchGLU",
)


def _lora_container_blocked(*mods) -> str | None:
    for m in mods:
        for cls in type(m).__mro__:
            for name in _LORA_BLOCKED_CONTAINER_NAMES:
                if name in cls.__name__:
                    return cls.__name__
    return None


def _gate_owners(by_path: dict, paths) -> list:
    """The nearest ancestor of each path whose class names the child the
    path runs through in ``_kq_lora_gate``, once each."""
    out: dict = {}
    for path in paths:
        parts = path.split(".")
        for i in range(len(parts) - 1, -1, -1):
            owner = by_path.get(".".join(parts[:i]))
            gate = getattr(type(owner), "_kq_lora_gate", None)
            if gate is None:
                continue
            if parts[i] in gate:
                out[id(owner)] = owner
            break
    return list(out.values())


def _release_stores(by_path: dict, paths) -> None:
    """Map the expert stacks back on the store-only blocks ``paths`` run
    through, in one release: an adapted member needs them, and one release
    maps each shard once."""
    owners = [o for o in _gate_owners(by_path, paths)
              if o.__dict__.get("_kq_store_only")]
    if owners:
        expert_store.release_blocks(
            owners, "an adapter is attached to this block")


def _stamp_gate_slots(by_path: dict, paths, slot: int) -> None:
    """Record ``slot`` on the nearest ancestor of each path whose class
    names the child the path runs through in ``_kq_lora_gate``, so its
    fused path can tell when an adapted member has a slot on."""
    _release_stores(by_path, paths)
    for owner in _gate_owners(by_path, paths):
        slots = set(owner.__dict__.get("_kq_lora_slots", ()))
        slots.add(int(slot))
        object.__setattr__(owner, "_kq_lora_slots", tuple(sorted(slots)))


def _install_expert_lora(model: nn.Module, targets: dict, *, slot: int) -> int:
    """Stamp each expert-stack ``down_proj`` target with its ``ExpertLoRA``
    and swap the owning SwitchGLU onto ``_LoRASwitchGLU``. The leaf keeps its
    class, ``.weight`` and place in the tree (the feeders and fusion checks
    key on those). Loud on every shape this program does not cover."""
    lin_types, glu_types = switch_layer_types()
    by_path = dict(model.named_modules())
    classes: dict = {}
    _release_stores(by_path, list(targets))
    for path, lm in targets.items():
        leaf = by_path.get(path)
        if leaf is None:
            raise ValueError(
                f"LoRA adapter target {path!r} has no matching module in the "
                f"loaded model - adapter/base mismatch (never silently skipped)")
        if not isinstance(leaf, lin_types + (KQuantSwitchLinear, NativeFPSwitchLinear)):
            raise NotImplementedError(
                f"expert LoRA target {path!r} is a {type(leaf).__name__}, not "
                f"an expert-stack SwitchLinear")
        cpath, _, proj = path.rpartition(".")
        if proj != "down_proj":
            raise NotImplementedError(
                f"expert LoRA target {path!r}: only down_proj expert targets "
                f"are supported (the fused kernel consumes the gate/up input)")
        container = by_path.get(cpath)
        if container is None or not isinstance(container, glu_types):
            raise NotImplementedError(
                f"expert LoRA target {path!r}: owner {type(container).__name__} "
                f"is not a SwitchGLU")
        parent = by_path.get(cpath.rpartition(".")[0])
        blocked = _lora_container_blocked(container, parent) if parent is not None \
            else _lora_container_blocked(container)
        if blocked and "_CPUOffload" in blocked:
            raise NotImplementedError(
                f"expert LoRA target {path!r}: expert streaming or table "
                f"placement wrapped the experts before the adapter installed "
                f"({blocked}); install the adapter before placement")
        if blocked:
            raise NotImplementedError(
                f"expert LoRA target {path!r}: owner path runs through "
                f"{blocked}, which bypasses the SwitchGLU forward (the "
                f"packed native-FP expert fusions that GMLX_NATIVE_FP=packed "
                f"builds are not supported; the default GMLX_NATIVE_FP=auto "
                f"load, or GMLX_FUSED_MOE=0, takes the adapter)")
        if lm.transform != "passthrough":
            raise NotImplementedError(
                f"expert LoRA target {path!r} has unsupported transform "
                f"{lm.transform!r}")
        if getattr(container, "_kq_shexp_mod", None) is not None:
            # The fold exit has no LoRA epilogue. Without the stamp the
            # block runs its shared expert itself.
            object.__setattr__(container, "_kq_shexp_mod", None)
        a_t = mx.contiguous(mx.swapaxes(lm.a, 1, 2))     # (E, in, r)
        b_t = mx.contiguous(mx.swapaxes(lm.b, 1, 2))     # (E, r, out)
        mx.eval(a_t, b_t)
        lo = ExpertLoRA(a_t, b_t, lm.scale, slot)
        first = getattr(leaf, "_kq_lora", None)
        if first is None:
            object.__setattr__(leaf, "_kq_lora", lo)
            object.__setattr__(leaf, "_kq_lora_extra", [])
        else:
            # A further adapter on an adapted leaf: rides the plain-op
            # delta after the first, under its own row-channel slot.
            if slot in [first.slot] + [e.slot for e in leaf._kq_lora_extra]:
                raise ValueError(
                    f"expert LoRA target {path!r}: slot {slot} already installed")
            leaf._kq_lora_extra.append(lo)
        if not isinstance(container, tuple(classes.values())) \
                and type(container).__name__ != "_LoRASwitchGLU":
            _swap_class(container, classes, _make_lora_switch_glu, None)
        _stamp_gate_slots(by_path, (path,), slot)
    return len(targets)


def _hadamard_qembedding(module) -> bool:
    return any(c.__name__ == "HadamardQuantizedEmbedding" for c in type(module).__mro__)


def _embedding_refusal(module, lm, config) -> str | None:
    """Why ``module`` cannot take the token embedding pair ``lm``, or None:
    the install's backstop for the header check of
    :func:`adapter.embedding_refusal`."""
    from . import adapter as _adapter
    from .hadamard_modules import is_folded

    if is_folded(module) or _hadamard_qembedding(module):
        return _adapter._EMBD_FOLDED
    if isinstance(module, nn.Embedding):
        n_vocab, n_embd = module.weight.shape
    else:
        n_vocab, n_embd = int(module.num_embeddings), int(module.dims)
    if lm.a.ndim != 2 or lm.b.ndim != 2 or lm.a.shape[0] != n_vocab \
            or lm.b.shape[0] != n_embd:
        return _adapter.embd_shape_message(lm.a.shape, lm.b.shape, n_vocab, n_embd)
    cfg = config or {}
    text_cfg = cfg.get("text_config") or {}
    if cfg.get("tie_word_embeddings") or text_cfg.get("tie_word_embeddings"):
        return _adapter._EMBD_TIED
    if "granite_switch" in (cfg.get("model_type"), text_cfg.get("model_type")):
        return _adapter._EMBD_GRANITE_SWITCH
    return None


_EMBEDDING_LEAVES = (KQuantEmbedding, nn.Embedding, nn.QuantizedEmbedding)


class AdapterTargetMismatchError(ValueError):
    """A hot-reloaded LoRA adapter changed its set of target modules."""


@dataclass
class PreparedLoraSlot:
    """Validated, transformed, and evaluated replacement tensors for one LoRA
    slot, ready to apply under a request fence."""

    slot: int
    linear_updates: list[tuple[LoRAKQuantLinear, mx.array, mx.array, float]]
    embedding_updates: list[tuple[LoRAKQuantEmbedding, mx.array, mx.array, float]]
    expert_updates: list[tuple[ExpertLoRA, mx.array, mx.array, float]]
    nbytes: int = 0


def invalidate_recorded_graphs() -> None:
    """Drop cached recorded and compiled decode/verify graphs without blocking
    future recording."""
    q4 = loaded("gmlx.models.qwen4_exp.model")
    if q4 is not None:
        # Recorded verify graphs were taken over the previous module weights.
        q4.invalidate_verify_compile()
    for name in ("gmlx.models.inkling2.records",
                 "gmlx.models.hy_v4_flash.records",
                 "gmlx.models.deepseek_v41.records",
                 "gmlx.models.muse_glimmer.records"):
        recs = loaded(name)
        if recs is not None:
            recs.invalidate()


def _linear_slot_pair(wrap: LoRAKQuantLinear,
                      slot: int) -> tuple[mx.array, mx.array]:
    if slot == wrap.slot:
        return wrap["lora_a"], wrap["lora_b"]
    for a, b, _scale, s in wrap._kq_extra:
        if s == slot:
            return a, b
    raise ValueError(f"LoRA slot {slot} is not installed on this target")


def prepare_lora_slot(model: nn.Module, plan,
                      *, n_head: int | None = None,
                      n_head_kv: int | None = None,
                      slot: int = 0,
                      config: dict | None = None) -> PreparedLoraSlot:
    """Validate, transform, and evaluate replacement weights for an existing
    LoRA ``slot`` off-fence without mutating ``model``.

    Matches installed wrappers by ``.slot`` across ``LoRAKQuantLinear``,
    ``LoRAKQuantEmbedding``, and ``ExpertLoRA``. Allows weight, rank, and
    alpha changes; raises :class:`AdapterTargetMismatchError` if target
    modules were added or removed.
    """
    slot = int(slot)
    installed_linear: dict[str, LoRAKQuantLinear] = {}
    installed_embedding: dict[str, LoRAKQuantEmbedding] = {}
    installed_expert: dict[str, ExpertLoRA] = {}

    for path, mod in model.named_modules():
        if isinstance(mod, LoRAKQuantLinear) and slot in mod.slots:
            installed_linear[path] = mod
        elif isinstance(mod, LoRAKQuantEmbedding) and slot in mod.slots:
            installed_embedding[path] = mod
        else:
            first = getattr(mod, "_kq_lora", None)
            if isinstance(first, ExpertLoRA):
                for lo in (first, *(getattr(mod, "_kq_lora_extra", None) or ())):
                    if lo.slot == slot:
                        installed_expert[path] = lo
                        break

    installed_paths = (set(installed_linear) | set(installed_embedding)
                       | set(installed_expert))
    new_paths = set(plan.modules)
    if new_paths != installed_paths:
        added = sorted(new_paths - installed_paths)
        removed = sorted(installed_paths - new_paths)
        parts = []
        if added:
            sample = ", ".join(added[:3])
            more = f" (+{len(added) - 3} more)" if len(added) > 3 else ""
            parts.append(f"added {len(added)} target(s): {sample}{more}")
        if removed:
            sample = ", ".join(removed[:3])
            more = f" (+{len(removed) - 3} more)" if len(removed) > 3 else ""
            parts.append(f"removed {len(removed)} target(s): {sample}{more}")
        detail = "; ".join(parts)
        raise AdapterTargetMismatchError(
            f"adapter target module set changed for slot {slot} ({detail}); "
            "in-place reload requires the same target modules; use POST "
            "/unload to reload the model")

    linear_updates: list[tuple[LoRAKQuantLinear, mx.array, mx.array, float]] = []
    embedding_updates: list[tuple[LoRAKQuantEmbedding, mx.array, mx.array, float]] = []
    expert_updates: list[tuple[ExpertLoRA, mx.array, mx.array, float]] = []
    to_eval: list[mx.array] = []

    for path, lm in sorted(plan.modules.items()):
        if path in installed_linear:
            if lm.experts or lm.embedding:
                raise ValueError(
                    f"LoRA target {path!r} kind changed from linear")
            wrap = installed_linear[path]
            old_a, old_b = _linear_slot_pair(wrap, slot)
            if lm.transform == "qk_permute":
                nh = n_head_kv if path.endswith("k_proj") else n_head
                if nh is None:
                    raise ValueError(
                        f"LoRA target {path!r} needs a qk_permute but the base "
                        f"head counts (n_head / n_head_kv) were not provided")
                b = qk_permute_wire(lm.b, nh)
            elif lm.transform == "passthrough":
                b = lm.b
            else:
                raise NotImplementedError(
                    f"LoRA target {path!r} has unsupported transform "
                    f"{lm.transform!r}")
            if (lm.a.ndim != 2 or b.ndim != 2
                    or lm.a.shape[1] != old_a.shape[1]
                    or b.shape[0] != old_b.shape[0]
                    or lm.a.shape[0] != b.shape[1]):
                raise ValueError(
                    f"LoRA target {path!r}: replacement shapes "
                    f"lora_a {tuple(lm.a.shape)} / lora_b {tuple(b.shape)} "
                    f"do not fit base dims ({old_b.shape[0]}, {old_a.shape[1]})")
            a_c, b_c = mx.contiguous(lm.a), mx.contiguous(b)
            linear_updates.append((wrap, a_c, b_c, float(lm.scale)))
            to_eval.extend((a_c, b_c))
        elif path in installed_embedding:
            if not lm.embedding:
                raise ValueError(
                    f"LoRA target {path!r} kind changed from embedding")
            wrap = installed_embedding[path]
            why = _embedding_refusal(wrap.base, lm, config)
            if why is not None:
                raise ValueError(why)
            if lm.a.shape[1] != lm.b.shape[1]:
                raise ValueError(
                    f"LoRA target {path!r}: embedding pair lora_a "
                    f"{tuple(lm.a.shape)} and lora_b {tuple(lm.b.shape)} "
                    "have mismatched ranks")
            a_c = _owned_f32(lm.a)
            bt = wrap._bt(lm.b)
            embedding_updates.append((wrap, a_c, bt, float(lm.scale)))
            to_eval.extend((a_c, bt))
        else:
            if not lm.experts:
                raise ValueError(
                    f"LoRA target {path!r} kind changed from expert")
            if lm.transform != "passthrough":
                raise NotImplementedError(
                    f"expert LoRA target {path!r} has unsupported transform "
                    f"{lm.transform!r}")
            lo = installed_expert[path]
            if lm.a.ndim != 3 or lm.b.ndim != 3:
                raise ValueError(
                    f"expert LoRA target {path!r}: expected 3D tensors, got "
                    f"lora_a {tuple(lm.a.shape)} / lora_b {tuple(lm.b.shape)}")
            a_t = mx.contiguous(mx.swapaxes(lm.a, 1, 2))
            b_t = mx.contiguous(mx.swapaxes(lm.b, 1, 2))
            if (a_t.shape[0] != lo.a_t.shape[0]
                    or a_t.shape[1] != lo.a_t.shape[1]
                    or b_t.shape[0] != lo.b_t.shape[0]
                    or b_t.shape[2] != lo.b_t.shape[2]
                    or a_t.shape[2] != b_t.shape[1]):
                raise ValueError(
                    f"expert LoRA target {path!r}: replacement shapes "
                    f"a_t {tuple(a_t.shape)} / b_t {tuple(b_t.shape)} do not "
                    f"fit existing expert dims "
                    f"({lo.a_t.shape[0]}, {lo.a_t.shape[1]}, {lo.b_t.shape[2]})")
            expert_updates.append((lo, a_t, b_t, float(lm.scale)))
            to_eval.extend((a_t, b_t))

    if to_eval:
        mx.eval(*to_eval)
    return PreparedLoraSlot(
        slot=slot,
        linear_updates=linear_updates,
        embedding_updates=embedding_updates,
        expert_updates=expert_updates,
        nbytes=int(getattr(plan, "nbytes", 0) or 0),
    )


def apply_prepared_lora_slot(prepared: PreparedLoraSlot, *,
                             invalidate: bool = True) -> int:
    """Swap a prepared LoRA slot's tensors into its target wrappers in place."""
    slot = prepared.slot
    for wrap, a_c, b_c, scale in prepared.linear_updates:
        wrap.replace_slot(a_c, b_c, scale, slot, prebuilt=True)
    for wrap, a_c, bt, scale in prepared.embedding_updates:
        wrap.replace_slot(a_c, bt, scale, slot, prebuilt=True)
    for lo, a_t, b_t, scale in prepared.expert_updates:
        lo.replace(a_t, b_t, scale)
    if invalidate:
        invalidate_recorded_graphs()
    return (len(prepared.linear_updates) + len(prepared.embedding_updates)
            + len(prepared.expert_updates))


def replace_lora_slot(model: nn.Module, plan,
                      *, n_head: int | None = None,
                      n_head_kv: int | None = None,
                      slot: int = 0,
                      config: dict | None = None) -> int:
    """Validate, transform, and swap an already-installed LoRA ``slot`` in
    place. Returns the number of target modules updated."""
    prepared = prepare_lora_slot(
        model, plan, n_head=n_head, n_head_kv=n_head_kv, slot=slot,
        config=config)
    return apply_prepared_lora_slot(prepared, invalidate=True)


def install_lora_adapter(model: nn.Module, plan,
                         *, n_head: int | None = None,
                         n_head_kv: int | None = None,
                         slot: int = 0, config: dict | None = None) -> int:
    """Wrap each Linear named by a LoRA ``plan`` with its live adapter delta.

    A second leaf-swap pass (mirrors :func:`install_kquant_modules`): walks
    ``model.leaf_modules()`` and replaces each targeted ``KQuantLinear`` / float
    ``nn.Linear`` with a :class:`LoRAKQuantLinear`. Returns the count wrapped.

    ``qk_permute`` targets (llama-family q/k) need the base head counts to bring
    the adapter delta into mlx-lm's de-permuted attention layout: the permute
    reorders the output rows of ``B`` (``n_head`` for ``q_proj``, ``n_head_kv``
    for ``k_proj``). Missing head counts on such a target raise rather than apply
    an un-permuted delta onto a de-permuted base (which would corrupt attention).

    A ``token_embd`` pair wraps the token embedding in a
    :class:`LoRAKQuantEmbedding`. ``config`` (the model's config dict) says
    whether the embedding is also the output head, which refuses the pair.

    Two loud failures, never a silent drop (a dropped adapter weight serves a
    subtly wrong model): a target that names an unwrappable module and a
    target with no matching module at all.
    """
    invalidate_recorded_graphs()

    targets = dict(plan.modules)   # module_path -> LoraModule
    wrapped: set[str] = set()
    expert_targets = {p: lm for p, lm in targets.items() if lm.experts}
    if expert_targets:
        _install_expert_lora(model, expert_targets, slot=slot)
        wrapped.update(expert_targets)

    # Targets already wrapped by an earlier adapter take this one as a
    # further slot (they are no longer leaves: the wrapper owns the leaf).
    by_path = dict(model.named_modules())
    for path, lm in list(targets.items()):
        if lm.experts:
            continue
        existing = by_path.get(path)
        if lm.embedding and isinstance(existing, LoRAKQuantEmbedding):
            why = _embedding_refusal(existing.base, lm, config)
            if why is not None:
                raise ValueError(why)
            existing.add_slot(lm.a, lm.b, lm.scale, slot)
            wrapped.add(path)
            del targets[path]
            continue
        if isinstance(existing, LoRAKQuantLinear):
            if lm.transform == "qk_permute":
                nh = n_head_kv if path.endswith("k_proj") else n_head
                if nh is None:
                    raise ValueError(
                        f"LoRA target {path!r} needs a qk_permute but the base "
                        f"head counts (n_head / n_head_kv) were not provided")
                b = qk_permute_wire(lm.b, nh)
            elif lm.transform == "passthrough":
                b = lm.b
            else:
                raise NotImplementedError(
                    f"LoRA target {path!r} has unsupported transform "
                    f"{lm.transform!r}")
            existing.add_slot(lm.a, b, lm.scale, slot)
            wrapped.add(path)
            del targets[path]

    def _wrap(path: str, module):
        lm = targets.get(path)
        if lm is None or lm.experts:
            return module
        if lm.embedding and (isinstance(module, _EMBEDDING_LEAVES)
                             or _hadamard_qembedding(module)):
            why = _embedding_refusal(module, lm, config)
            if why is not None:
                raise ValueError(why)
            wrapped.add(path)
            return LoRAKQuantEmbedding(module, lm.a, lm.b, lm.scale, slot=slot)
        if lm.embedding:
            raise NotImplementedError(
                f"token_embd LoRA: the token embedding {path!r} is a "
                f"{type(module).__name__}, which gmlx cannot wrap")
        if not isinstance(module, (KQuantLinear, nn.Linear)):
            raise NotImplementedError(
                f"LoRA target {path!r} is a {type(module).__name__}, not a "
                f"wrappable Linear (only the token embedding takes a LoRA pair)")
        b = lm.b
        if lm.transform == "qk_permute":
            nh = n_head_kv if path.endswith("k_proj") else n_head
            if nh is None:
                # Never fall back to n_head for a k_proj: on a GQA base the
                # wrong head count permutes the delta into garbage attention.
                raise ValueError(
                    f"LoRA target {path!r} needs a qk_permute but the base head "
                    f"counts (n_head / n_head_kv) were not provided")
            b = qk_permute_wire(b, nh)
        elif lm.transform != "passthrough":
            raise NotImplementedError(
                f"LoRA target {path!r} has unsupported transform "
                f"{lm.transform!r}")
        wrapped.add(path)
        return LoRAKQuantLinear(module, lm.a, b, lm.scale, slot=slot)

    leaves = model.leaf_modules()
    leaves = tree_map_with_path(_wrap, leaves, is_leaf=nn.Module.is_module)
    model.update_modules(leaves)

    missing = set(targets) - wrapped
    if missing:
        raise ValueError(
            f"LoRA adapter targets {sorted(missing)} have no matching module in "
            f"the loaded model - adapter/base mismatch (never silently skipped)")
    _stamp_gate_slots(by_path, sorted(wrapped - set(expert_targets)), slot)
    _drop_fused_wires(by_path, wrapped)
    return len(wrapped)


def next_free_lora_slot(model: nn.Module) -> int:
    """Return the lowest non-negative LoRA slot index not installed on ``model``."""
    used: set[int] = set()
    for _path, mod in model.named_modules():
        if isinstance(mod, (LoRAKQuantLinear, LoRAKQuantEmbedding)):
            used.update(int(s) for s in mod.slots)
        else:
            first = getattr(mod, "_kq_lora", None)
            if isinstance(first, ExpertLoRA):
                used.add(int(first.slot))
                for extra in getattr(mod, "_kq_lora_extra", None) or ():
                    used.add(int(extra.slot))
        if "_kq_lora_slots" in mod.__dict__:
            used.update(int(s) for s in mod.__dict__["_kq_lora_slots"])
    return (max(used) + 1) if used else 0


def remove_lora_slot(model: nn.Module, *, slot: int = 0) -> int:
    """Detach LoRA adapter ``slot`` installed by :func:`install_lora_adapter`.

    Unwraps ``LoRAKQuantLinear`` and ``LoRAKQuantEmbedding`` modules whose only
    installed slot is ``slot`` back to their underlying ``.base``, removes
    ``slot`` from multi-slot wrappers and ``ExpertLoRA`` stamps, and clears
    gate-slot annotations and cached fused wires. Returns the count updated.
    """
    invalidate_recorded_graphs()
    slot = int(slot)
    removed = 0
    unwrap_updates: list[tuple[str, nn.Module]] = []

    for path, mod in model.named_modules():
        if isinstance(mod, LoRAKQuantLinear) and slot in mod.slots:
            if not mod._kq_extra:
                unwrap_updates.append((path, mod.base))
            elif mod.slot == slot:
                a_n, b_n, sc_n, sl_n = mod._kq_extra.pop(0)
                mod.lora_a = a_n
                mod.lora_b = b_n
                mod.scale = float(sc_n)
                mod.slot = int(sl_n)
                mod._kq_tables.clear()
            else:
                mod._kq_extra[:] = [e for e in mod._kq_extra if e[3] != slot]
                mod._kq_tables.clear()
            removed += 1
        elif isinstance(mod, LoRAKQuantEmbedding) and slot in mod.slots:
            if not mod._kq_extra:
                unwrap_updates.append((path, mod.base))
            elif mod.slot == slot:
                a_n, sc_n, sl_n = mod._kq_extra.pop(0)
                mod._lora_bt.pop(slot, None)
                mod.lora_a = a_n
                mod.scale = float(sc_n)
                mod.slot = int(sl_n)
            else:
                mod._kq_extra[:] = [e for e in mod._kq_extra if e[2] != slot]
                mod._lora_bt.pop(slot, None)
            removed += 1
        else:
            first = getattr(mod, "_kq_lora", None)
            if isinstance(first, ExpertLoRA):
                all_lo = [first, *(getattr(mod, "_kq_lora_extra", None) or ())]
                kept = [lo for lo in all_lo if lo.slot != slot]
                if len(kept) != len(all_lo):
                    if not kept:
                        object.__setattr__(mod, "_kq_lora", None)
                        object.__setattr__(mod, "_kq_lora_extra", [])
                    else:
                        object.__setattr__(mod, "_kq_lora", kept[0])
                        object.__setattr__(mod, "_kq_lora_extra", kept[1:])
                    removed += 1
        if "_kq_lora_slots" in mod.__dict__:
            cur = tuple(s for s in mod.__dict__["_kq_lora_slots"] if int(s) != slot)
            if cur:
                object.__setattr__(mod, "_kq_lora_slots", cur)
            else:
                del mod.__dict__["_kq_lora_slots"]

    if unwrap_updates:
        from mlx.utils import tree_unflatten

        model.update_modules(tree_unflatten(unwrap_updates))
    if removed:
        clear_lora_lut_caches(model)
    return removed


# Fused decode wires the upstream patches cache on the module that owns the
# projections (occupancy_fuse.py, qkv_fuse.py), and the router concat a
# fused MoE block caches beside its router. A wire is built on first use
# and checks for an adapter only then, so one built before the install would
# keep serving the base weights alone. The gated-delta z, b and a weights
# (gdn_patches.py) are concatenated at load, before any install, and only a
# wrapped member invalidates them. Their builders and readers refuse a
# wrapped member, so a cleared cat stays cleared.
_FUSED_WIRE_SLOTS = ("_kq_wqkv", "_kq_bqkv", "_kq_wgu", "_kq_wdn",
                     "_kq_router_cat", "_kq_router_cat16")
_FUSED_CAT_SLOTS = {
    "_gdn_zba_weight": ("in_proj_z", "in_proj_b", "in_proj_a"),
    "_gdn_ba_weight": ("in_proj_b", "in_proj_a"),
    "_gdn_ba_kq": ("in_proj_b", "in_proj_a"),
}
# Row-fused projection pairs the model holds as child modules and calls in
# place of their members (deepseek_v4 install_gemv_row_fusion and inkling2
# install_row_fusion, run at every
# load). A cleared slot sends the forward back to the members, which then
# serve their adapters. Nothing rebuilds a slot once cleared.
_FUSED_CHILD_SLOTS = {
    "_qa_kv_fused": ("wq_a", "wkv"),
    "_kv_gate_fused": ("wkv", "wgate"),
    # inkling2 install_row_fusion.
    "_q_fused": ("q_proj", "gate_proj", "rel_proj", "sink_proj"),
    "_kv_fused": ("k_proj", "v_proj"),
    "_kc_fused": ("k_proj", "k_conv_proj"),
    "_vc_fused": ("v_proj", "v_conv_proj"),
    # nemochonk install_row_fusion.
    "_ab_fused": ("alpha_proj", "beta_proj"),
    "_qkv_fused": ("q_proj", "k_proj", "v_proj"),
    "_kvi_fused": ("k_proj", "v_proj", "indexer.wk"),
}


def _clear_fused_child(owner, slot: str) -> bool:
    """Drop the fused module ``owner`` holds in ``slot`` and leave the
    slot None. The module sits in the module dict, not in ``vars``.
    Returns whether there was one."""
    if not isinstance(owner.get(slot), nn.Module):
        return False
    del owner[slot]
    object.__setattr__(owner, slot, None)
    return True


def drop_fused_children(model: nn.Module) -> int:
    """Clear every row-fused child slot under ``model``, so each forward
    calls the member projections. Returns the number of slots cleared."""
    n = 0
    for _, m in model.named_modules():
        for slot in _FUSED_CHILD_SLOTS:
            n += _clear_fused_child(m, slot)
    return n


def clear_lora_lut_caches(model: nn.Module) -> int:
    """Clear every fused child module, cached fused decode wire, router concat,
    and GDN concat cache under ``model`` so newly attached LoRA / VeRA /
    TinyLoRA wrappers are never bypassed in ``model.eval()`` forward passes.
    Returns the number of slots cleared."""
    n = drop_fused_children(model)
    wire_and_cat = _FUSED_WIRE_SLOTS + tuple(_FUSED_CAT_SLOTS)
    for _, m in model.named_modules():
        mv = vars(m)
        for slot in wire_and_cat:
            if mv.get(slot) is not None:
                object.__setattr__(m, slot, None)
                n += 1
    return n


def _drop_fused_wires(by_path: dict, wrapped: set[str]) -> int:
    """Clear cached fused wires and fused child modules on every module
    that owns a wrapped leaf, so the next forward rebuilds the wires or
    calls the members, and sees the adapter. Returns the number of wires
    cleared."""
    n = 0
    for path in wrapped:
        owner = by_path.get(path.rsplit(".", 1)[0]) if "." in path else None
        if owner is None:
            continue
        leaf = path.rsplit(".", 1)[1]
        slots = _FUSED_WIRE_SLOTS + tuple(
            k for k, members in _FUSED_CAT_SLOTS.items() if leaf in members)
        for slot in slots:
            if vars(owner).get(slot) is not None:
                object.__setattr__(owner, slot, None)
                n += 1
        for slot, members in _FUSED_CHILD_SLOTS.items():
            if leaf in members:
                n += _clear_fused_child(owner, slot)
        owner_path = path.rsplit(".", 1)[0]
        if "." in owner_path:
            grand_path, mid = owner_path.rsplit(".", 1)
            grand = by_path.get(grand_path)
            if grand is not None:
                for slot in _FUSED_WIRE_SLOTS:
                    if vars(grand).get(slot) is not None:
                        object.__setattr__(grand, slot, None)
                        n += 1
                dotted = f"{mid}.{leaf}"
                for slot, members in _FUSED_CHILD_SLOTS.items():
                    if dotted in members:
                        n += _clear_fused_child(grand, slot)
    return n


def dequantize_unattachable_leaves(model: nn.Module,
                                   hf_weights: dict,
                                   hf_kquant_meta: dict[str, str],
                                   max_bytes: int = 64 * 1024 * 1024) -> list[str]:
    """Dequantize codec'd weights on modules the installer cannot swap.

    Some modules hold their weight as a raw array used inline in the
    forward (deepseek-family MoEGate routers), so there is no leaf to
    swap a kquant module into. Others hold raw arrays under names other
    than ``weight`` (hyper-connection ``fn`` matrices, Q8_0 in some
    GGUFs). Both dequantize to f32 at load and drop the codec entry.
    The installer never visits raw leaves, so a packed array left in
    place would load silently into the float slot and poison the
    forward; a codec'd raw leaf over ``max_bytes`` (f32 size) raises
    for the same reason - there is no loud downstream failure.

    Every module is visited, not only the leaves, because deepseek41's
    ``Engram`` holds its q/k gate weights as raw arrays beside two
    sub-modules.

    llama.cpp's quantize never codecs router gates, so its GGUFs never
    hit this path; so far only an antirez DeepSeek-V4-Flash dspark
    drafter GGUF does. If quantized routers become a pattern in model
    GGUFs, this approach should change to quantized execution.

    Returns the handled ``path (codec)`` strings for load logging.
    """
    import mlx_kquant as kq

    _switch_linear_types, _ = switch_layer_types()
    attachable = [nn.Linear, nn.Embedding, KQuantLinear, KQuantEmbedding,
                  KQuantSwitchLinear, KQuantMultiLinear, NativeFPSwitchLinear,
                  KQuantInt8Linear, KQuantInt8Embedding, KQuantInt8SwitchLinear]
    attachable.extend(_switch_linear_types)
    if MultiLinear is not None:
        attachable.append(MultiLinear)
    attachable = tuple(attachable)
    known_codecs = set(kq.codecs())
    handled: list[str] = []

    def _visit(path: str, module):
        if isinstance(module, attachable):
            return
        for attr, target in list(module.items()):
            if not isinstance(target, mx.array):
                continue
            weight_key = f"{path}.{attr}" if path else attr
            codec = hf_kquant_meta.get(weight_key)
            if codec is None or (codec != PLANAR_INT8_CODEC
                                 and codec not in known_codecs):
                continue
            if target.size * 4 > max_bytes:
                raise ValueError(
                    f"quantized wire tensor {weight_key} ({codec}) lands on a "
                    f"raw array leaf too large to dequantize "
                    f"({target.size * 4} bytes f32 > {max_bytes})")
            if codec == PLANAR_INT8_CODEC:
                pi8_kq = _require_kq_planar_int8()
                qs_key = (f"{path}.qscale" if attr == "weight" and path
                          else f"{weight_key}.qscale")
                qs = hf_weights.pop(qs_key)
                deq = getattr(pi8_kq, "planar_int8_dequantize")(
                    hf_weights[weight_key], qs, dtype=mx.float32)
            else:
                # Wire scales for ``X.weight`` live at ``X.scales``; for any
                # other leaf name at ``<key>.scales`` (loader _strip_weight).
                scales_key = (f"{path}.scales" if attr == "weight" and path
                              else f"{weight_key}.scales")
                scales = hf_weights.get(scales_key)
                if scales is None:
                    scales = mx.zeros((1,), dtype=mx.uint8)
                else:
                    del hf_weights[scales_key]
                deq = kq.dequantize(
                    hf_weights[weight_key], scales, codec, mx.float32)
            del hf_weights[weight_key]
            hf_weights[weight_key] = deq.reshape(target.shape)
            del hf_kquant_meta[weight_key]
            handled.append(f"{weight_key} ({codec})")

    for path, module in model.named_modules():
        _visit(path, module)
    return handled


def install_kquant_modules(model: nn.Module,
                           hf_kquant_meta: dict[str, str],
                           native_fp_wire: bool = False,
                           act_dtype: mx.Dtype | None = None,
                           hf_weights: dict | None = None) -> int:
    """Swap leaf modules for kquant equivalents.

    Walks ``model.leaf_modules()``; replaces each ``Linear`` / ``Embedding`` /
    ``SwitchLinear`` whose ``<path>.weight`` is in ``hf_kquant_meta`` with the
    matching ``KQuant*`` module (codec from the meta). Returns the count of
    replacements made.

    ``native_fp_wire`` routes mxfp4/nvfp4 experts to ``KQuantSwitchLinear``
    (zero-copy GGUF wire bytes, streamable) instead of ``NativeFPSwitchLinear``
    (MLX packed layout, needs the eager repack).

    ``act_dtype`` is the embedding's output dtype, which seeds the graph.
    None reads :func:`activation_dtype`.

    A codec'd leaf whose module class matches no branch raises: the packed
    wire bytes would otherwise be loaded into a stock float module and fail
    later as an opaque shape error inside its matmul. The usual cause is an
    upstream release moving/renaming a module class (e.g. mlx-vlm 0.6.4
    vendoring mlx-lm's switch_layers).
    """
    _switch_linear_types, _ = switch_layer_types()
    n_replaced = 0
    unmatched: list[str] = []

    def _replace(path: str, module):
        nonlocal n_replaced
        weight_key = f"{path}.weight"
        codec = hf_kquant_meta.get(weight_key)
        if codec is None:
            return module
        if codec == PLANAR_INT8_CODEC:
            _require_kq_planar_int8()
            qs = (hf_weights.get(f"{path}.qscale")
                  if hf_weights is not None else None)
            qs_shape = tuple(qs.shape) if isinstance(qs, mx.array) else None
            qs_dtype = qs.dtype if isinstance(qs, mx.array) else mx.float32
            if isinstance(module, nn.Linear):
                out_dims, in_dims = module.weight.shape
                n_replaced += 1
                return KQuantInt8Linear(
                    in_dims, out_dims, "bias" in module, qs_shape, qs_dtype)
            if isinstance(module, nn.Embedding):
                num_emb, dims = module.weight.shape
                n_replaced += 1
                return KQuantInt8Embedding(
                    num_emb, dims, qs_shape, qs_dtype,
                    out_dtype=act_dtype or activation_dtype())
            if isinstance(module, _switch_linear_types):
                n_experts, out_dims, in_dims = module.weight.shape
                n_replaced += 1
                return KQuantInt8SwitchLinear(
                    n_experts, out_dims, in_dims, "bias" in module,
                    qs_shape, qs_dtype)
            if isinstance(module, (KQuantInt8Linear, KQuantInt8Embedding,
                                   KQuantInt8SwitchLinear)):
                return module
            unmatched.append(
                f"{path} ({type(module).__module__}.{type(module).__name__}, "
                f"codec {codec!r})")
            return module
        if codec in NATIVE_FP_CODECS:
            # Micro-scaling float codec. The SwitchGLU expert path (gpt-oss,
            # DS-V4) and the absorbed-MLA MultiLinear (Kimi-K3, whose
            # MXFP4_MOE ftype also quantizes attn_k_b/attn_v_b) are wired,
            # and so is a dense Linear. An Embedding has no native-fp module;
            # fail loud rather than mis-dispatch onto the kquant path.
            if isinstance(module, _switch_linear_types):
                n_experts, out_dims, in_dims = module.weight.shape
                bias = "bias" in module
                n_replaced += 1
                if native_fp_wire:
                    return KQuantSwitchLinear(n_experts, out_dims, in_dims,
                                              bias, codec)
                return NativeFPSwitchLinear(n_experts, out_dims, in_dims, bias,
                                            codec)
            wire_only = isinstance(module, nn.Linear) or (
                MultiLinear is not None and isinstance(module, MultiLinear))
            if wire_only:
                # No packed dense or MultiLinear module exists; both modes
                # dispatch the ggml wire bytes through the kq kernels (the
                # loader exempts these tensors from the packed repack).
                import mlx_kquant as kq
                if codec not in set(kq.codecs()):
                    raise NotImplementedError(
                        f"native-fp codec {codec!r} on "
                        f"{type(module).__name__} at {path!r} needs an "
                        f"mlx-kquant build with that codec")
            if isinstance(module, nn.Linear):
                out_dims, in_dims = module.weight.shape
                n_replaced += 1
                return KQuantLinear(in_dims, out_dims, "bias" in module, codec)
            if MultiLinear is not None and isinstance(module, MultiLinear):
                num_heads, out_dims, in_dims = module.weight.shape
                n_replaced += 1
                return KQuantMultiLinear(in_dims, out_dims, num_heads, codec)
            raise NotImplementedError(
                f"native-fp codec {codec!r} on {type(module).__name__} at "
                f"{path!r} - only Linear, SwitchLinear (MoE experts) and "
                f"MultiLinear (absorbed MLA) are wired so far")
        if isinstance(module, nn.Linear):
            out_dims, in_dims = module.weight.shape
            bias = "bias" in module
            n_replaced += 1
            return KQuantLinear(in_dims, out_dims, bias, codec)
        if isinstance(module, nn.Embedding):
            num_emb, dims = module.weight.shape
            n_replaced += 1
            # The embedding's output dtype seeds the whole graph: every
            # downstream kquant matmul returns its activation dtype.
            return KQuantEmbedding(
                num_emb, dims, codec, out_dtype=act_dtype or activation_dtype()
            )
        if isinstance(module, _switch_linear_types):
            n_experts, out_dims, in_dims = module.weight.shape
            bias = "bias" in module
            n_replaced += 1
            return KQuantSwitchLinear(n_experts, out_dims, in_dims, bias, codec)
        if MultiLinear is not None and isinstance(module, MultiLinear):
            num_heads, out_dims, in_dims = module.weight.shape
            n_replaced += 1
            return KQuantMultiLinear(in_dims, out_dims, num_heads, codec)
        if isinstance(module, (KQuantLinear, KQuantEmbedding,
                               KQuantSwitchLinear, KQuantMultiLinear,
                               NativeFPSwitchLinear, KQuantInt8Linear,
                               KQuantInt8Embedding, KQuantInt8SwitchLinear)):
            return module  # already swapped (repeat install)
        unmatched.append(
            f"{path} ({type(module).__module__}.{type(module).__name__}, "
            f"codec {codec!r})")
        return module

    # id -> (old, new); holding old keeps its id from being reused.
    swapped: dict[int, tuple[nn.Module, nn.Module]] = {}

    def _replace_once(path: str, module):
        new = _replace(path, module)
        if new is not module:
            swapped[id(module)] = (module, new)
        return new

    leaves = model.leaf_modules()
    leaves = tree_map_with_path(_replace_once, leaves,
                                is_leaf=nn.Module.is_module)
    # A module held at two paths, such as gemma4 audio's _rel_pos.pos_proj
    # beside relative_k_proj, has a codec at one path only. The other path
    # takes the same swapped module, or it keeps its init weights.
    leaves = tree_map(lambda m: swapped.get(id(m), (m, m))[1], leaves,
                      is_leaf=nn.Module.is_module)
    if unmatched:
        head = ", ".join(unmatched[:3])
        more = f" (+{len(unmatched) - 3} more)" if len(unmatched) > 3 else ""
        raise ValueError(
            f"{len(unmatched)} quantized weights have no recognized module "
            f"class to attach to: {head}{more} - upstream module class not "
            f"recognized (mlx-lm/mlx-vlm version change?)")
    model.update_modules(leaves)
    return n_replaced
